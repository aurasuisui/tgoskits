//! VirtualAllocator——实现 VbMemOps 的 vmalloc 风格内核页分配器。
//!
//! 对齐 Linux `vb2_vmalloc`：**虚拟连续、物理离散**——在内核地址空间
//! （`axmm::kernel_aspace`）分配连续虚拟段，逐页从 axalloc 堆分配物理
//! 帧并 `map_linear` 建立映射（不要求物理连续大块，长时运行系统不易
//! 碎片失败）。
//!
//! 物理页快照由分配器自管（`alloc` 时逐页分配并记录）——不需要页表
//! 查询。注意 `virt_to_phys` 只对**线性映射区**有效（ax-plat mem 契约），
//! 不能翻译 vmalloc 段任意虚拟地址——所以物理页从 axalloc 堆分配
//! （其 vaddr 在线性映射区，换算有效），再映射到 vmalloc 段。
//!
//! 布局完全内聚：`alloc` 时计算 UAPI mmap 偏移（stride）；[`MemPlane`] 的
//! 私有句柄即虚拟段基址（`as_ptr()` 暴露 CPU 直写地址）。供 vivid 及 CPU 搬运
//! 场景（uvc 拼帧）。

use alloc::{borrow::Cow, collections::btree_map::BTreeMap, sync::Arc, vec, vec::Vec};
use core::{any::Any, ptr::NonNull};

use ax_alloc::{UsageKind, global_allocator};
use ax_media::{
    V4l2Error,
    videobuffer::{MemPlane, VbMemOps},
};
use ax_memory_addr::{PAGE_SIZE_4K, PhysAddr, PhysAddrRange, VirtAddr, VirtAddrRange, align_up_4k};
use ax_mm::kernel_aspace;
use ax_runtime::hal::{
    mem::{phys_to_virt, virt_to_phys},
    paging::MappingFlags,
};
use axpoll::{IoEvents, Pollable};
use dma_api::{ContiguousArray, DeviceDma, DmaDirection};
use linux_raw_sys::general::{O_ACCMODE, O_CLOEXEC, O_RDWR, O_WRONLY};

use crate::{
    StarryError, StarryResult,
    file::{
        FileLike, Kstat, PreparedFileDescriptor, dma_buf_seek,
        dmabuf::{
            ContiguousArraySync, ContiguousDmaBuf, DMA_BUF_IOCTL_SYNC, DMA_BUF_SET_NAME_A,
            DMA_BUF_SET_NAME_B, DmaBufName, DmaCacheSync, DmaCoherencyKind, dma32_device,
            file_as_contiguous_dmabuf, validate_and_sync_dmabuf,
        },
        get_file_like, prepare_file_like,
    },
    mm::UserConstPtr,
    pseudofs::DeviceMmap,
    task::UserTaskRef,
};

/// 跟踪一个已分配 buffer 的虚拟段与物理页（自管，release 时归还）。
struct AllocEntry {
    /// 虚拟段基址（与 [`MemPlane::as_ptr`] 一致——CPU 直写地址）。
    vaddr: usize,
    size: usize,
    /// 逐页物理地址（axalloc 堆分配；unmap/归还前不变）。
    pages: Vec<usize>,
}

impl Drop for AllocEntry {
    fn drop(&mut self) {
        let _ = kernel_aspace()
            .lock()
            .unmap(VirtAddr::from(self.vaddr), self.size);
        free_frames(&self.pages);
    }
}

/// 用于 V4L2 buffer 内存的 vmalloc 风格 allocator。
///
/// 分配流程（每次 `alloc`）：在内核地址空间中找空闲虚拟段
/// （4K 对齐）→ 逐页 `global_allocator().alloc_pages(1, 4K)` 分配物理
/// 帧（vaddr 在线性映射区，`virt_to_phys` 换算有效）→ `map_linear`
/// 逐页映射到虚拟段（虚拟连续、物理离散）。`mmap` 偏移按 stride
/// （页对齐 plane 大小）在 alloc 时计算，buffer 间不重叠。
pub struct VirtualAllocator {
    entries: ax_sync::Mutex<Vec<Arc<AllocEntry>>>,
}

impl VirtualAllocator {
    pub fn new() -> Self {
        Self {
            entries: ax_sync::Mutex::new(Vec::new()),
        }
    }
}

impl Default for VirtualAllocator {
    fn default() -> Self {
        Self::new()
    }
}

/// 逐页分配 `size`（页对齐）字节的物理帧，返回物理地址列表。
///
/// 必须在可睡上下文调用：全局分配失败路径会触发页缓存回收。
/// 中途失败时已分配的帧随回收逻辑一起归还，不泄漏。
fn alloc_frames(size: usize) -> Option<Vec<usize>> {
    let mut pages = Vec::with_capacity(size / PAGE_SIZE_4K);
    for _ in 0..size / PAGE_SIZE_4K {
        let vaddr = match global_allocator().alloc_pages(1, PAGE_SIZE_4K, UsageKind::VirtMem) {
            Ok(vaddr) => vaddr,
            Err(_) => {
                free_frames(&pages);
                return None;
            }
        };
        let pa = virt_to_phys(VirtAddr::from(vaddr)).as_usize();
        pages.push(pa);
    }
    Some(pages)
}

/// 归还物理帧（无锁；不触发回收）。
fn free_frames(pages: &[usize]) {
    for &pa in pages {
        let vaddr = phys_to_virt(PhysAddr::from_usize(pa));
        global_allocator().dealloc_pages(vaddr.as_usize(), 1, UsageKind::VirtMem);
    }
}

/// 在内核地址空间查找空闲虚拟段并逐页映射已分配的物理帧。
fn map_frames(pages: &[usize]) -> Option<usize> {
    let size = pages.len() * PAGE_SIZE_4K;
    let mut aspace = kernel_aspace().lock();
    let limit = VirtAddrRange::new(aspace.base(), aspace.end());
    let start = aspace.find_free_area(aspace.base(), size, limit)?;
    for (i, &pa) in pages.iter().enumerate() {
        if aspace
            .map_linear(
                start + i * PAGE_SIZE_4K,
                PhysAddr::from_usize(pa),
                PAGE_SIZE_4K,
                MappingFlags::READ | MappingFlags::WRITE,
            )
            .is_err()
        {
            for j in 0..i {
                let _ = aspace.unmap(start + j * PAGE_SIZE_4K, PAGE_SIZE_4K);
            }
            return None;
        }
    }
    Some(start.as_usize())
}

impl VbMemOps for VirtualAllocator {
    fn alloc(&self, sizes: &[u32]) -> Result<Vec<MemPlane>, V4l2Error> {
        if sizes.len() != 1 || sizes[0] == 0 {
            return Err(V4l2Error::InvalidArgument);
        }
        let aligned = align_up_4k(sizes[0] as usize);
        // 仅取登记数量用于 UAPI 偏移编码，不跨锁持有。
        let buf_index = self.entries.lock().len();
        // 物理帧在可睡上下文（无锁）分配：分配失败路径的页缓存回收
        // 需要睡锁，不得在 entries/kernel_aspace 自旋锁内进行。
        let Some(pages) = alloc_frames(aligned) else {
            return Err(V4l2Error::NoMemory);
        };
        // find→map 原子窗口（aspace 自旋锁；页表扩展分配失败时
        // 回收回调在原子上下文跳过，仅返回 ENOMEM，不 panic）。
        let Some(vaddr) = map_frames(&pages) else {
            free_frames(&pages);
            return Err(V4l2Error::NoMemory);
        };
        self.entries.lock().push(Arc::new(AllocEntry {
            vaddr,
            size: aligned,
            pages,
        }));
        // 记录页对齐后的实际大小：用户态 mmap 的 length 是页对齐的，
        // 若记录未对齐的 size 会导致 mmap 越界检查（offset+length>end）
        // 误拒绝（Linux vb2 的 plane.length 同样是页对齐值）。
        let ptr = NonNull::new(vaddr as *mut u8).ok_or(V4l2Error::NoMemory)?;
        Ok(vec![MemPlane::new(
            ptr,
            buf_index * aligned,
            aligned as u32,
        )])
    }

    fn release(&self, planes: &[MemPlane]) {
        for plane in planes {
            let entry = {
                let mut entries = self.entries.lock();
                let Some(pos) = entries.iter().position(|entry| entry.vaddr == plane.addr()) else {
                    continue;
                };
                entries.swap_remove(pos)
            };
            // The VMA can retain another Arc; pages are freed by AllocEntry::drop.
            drop(entry);
        }
    }

    fn mmap(&self, plane: &MemPlane) -> Option<(Vec<usize>, Arc<dyn Any + Send + Sync>)> {
        let entry = self
            .entries
            .lock()
            .iter()
            .find(|entry| entry.vaddr == plane.addr())?
            .clone();
        Some((entry.pages.clone(), entry))
    }
}

// The portable V4L2 dispatcher only returns an integer fd. Hand its
// unpublished slot to the calling thread across the synchronous dispatcher.
// A generation-bearing thread id (not a process or fd number) isolates
// concurrent exports. Neither copy_to_user nor fd-table work holds this lock.
static PREPARED_EXPORTS: ax_sync::Mutex<BTreeMap<u64, PreparedFileDescriptor>> =
    ax_sync::Mutex::new(BTreeMap::new());

pub(super) fn take_prepared_export() -> Option<PreparedFileDescriptor> {
    let thread = crate::task::current_user_task().id().as_u64();
    PREPARED_EXPORTS.lock().remove(&thread)
}

/// A V4L2-exported DMA-BUF file backed by a DMA32 cacheable contiguous buffer.
///
/// Implements [`ContiguousDmaBuf`] so `/dev/rga` and `/dev/dri/card1`
/// (`DRM_IOCTL_PRIME_FD_TO_HANDLE`) can consume UVC frames zero-copy without
/// userspace frame copies.
pub(crate) struct V4l2DmaBufFile {
    name: DmaBufName,
    pages: Arc<ContiguousArray<u8>>,
    access_mode: u32,
}

impl V4l2DmaBufFile {
    pub(crate) fn new(pages: Arc<ContiguousArray<u8>>, flags: u32) -> Self {
        Self {
            pages,
            name: DmaBufName::new(),
            access_mode: flags & O_ACCMODE,
        }
    }

    pub(crate) fn phys_range(&self) -> PhysAddrRange {
        PhysAddrRange::from_start_size(
            PhysAddr::from(self.pages.dma_addr().as_u64() as usize),
            self.pages.len(),
        )
    }

    pub(crate) fn sync(&self, flags: u64) -> StarryResult<()> {
        let sync_ops = ContiguousArraySync(self.pages.clone());
        validate_and_sync_dmabuf(flags, self.pages.len(), Some(&sync_ops))
    }
}

impl ContiguousDmaBuf for V4l2DmaBufFile {
    fn dma_phys_base(&self) -> usize {
        self.pages.dma_addr().as_u64() as usize
    }

    fn dma_size(&self) -> usize {
        self.pages.len()
    }

    fn dma_cpu_base(&self) -> Option<usize> {
        Some(self.pages.as_ptr().as_ptr() as usize)
    }

    fn dma_coherency(&self) -> DmaCoherencyKind {
        DmaCoherencyKind::Cached
    }

    fn dma_sync_ops(&self) -> Option<Arc<dyn DmaCacheSync>> {
        Some(Arc::new(ContiguousArraySync(self.pages.clone())))
    }

    fn dma_retainer(&self) -> Arc<dyn Any + Send + Sync> {
        self.pages.clone()
    }
}

impl Pollable for V4l2DmaBufFile {
    fn poll(&self) -> IoEvents {
        IoEvents::IN | IoEvents::OUT
    }

    unsafe fn register_shared(
        &self,
        _sink: &mut dyn axpoll::SharedRegistrationSink,
        _events: IoEvents,
    ) {
    }
}

impl FileLike for V4l2DmaBufFile {
    fn seek(&self, pos: ax_io::SeekFrom) -> StarryResult<u64> {
        dma_buf_seek(self.pages.len() as u64, pos)
    }

    fn validate_write_access(&self) -> StarryResult {
        Err(StarryError::InvalidInput)
    }

    fn stat(&self) -> StarryResult<Kstat> {
        Ok(Kstat {
            size: self.pages.len() as u64,
            ..Default::default()
        })
    }

    fn path(&self) -> Cow<'_, str> {
        Cow::Borrowed("/dev/video-dmabuf")
    }

    fn open_flags(&self) -> u32 {
        self.access_mode
    }

    fn device_mmap(&self, _offset: u64, _length: u64) -> StarryResult<DeviceMmap> {
        Ok(DeviceMmap::PhysicalCached(
            self.phys_range(),
            Some(self.pages.clone()),
        ))
    }

    fn ioctl(&self, current: &UserTaskRef, cmd: u32, arg: usize) -> StarryResult<usize> {
        match cmd {
            DMA_BUF_IOCTL_SYNC => {
                let flags = UserConstPtr::<u64>::from(arg).read(current)?;
                self.sync(flags)?;
                Ok(0)
            }
            DMA_BUF_SET_NAME_A | DMA_BUF_SET_NAME_B => self.name.set(current, arg),
            _ => Err(StarryError::NotATty),
        }
    }
}

struct ContiguousEntry {
    vaddr: usize,
    size: usize,
    pages: Arc<ContiguousArray<u8>>,
    page_addrs: Vec<usize>,
}

struct AttachedDmaBuf {
    size: usize,
    sync_ops: Option<Arc<dyn DmaCacheSync>>,
    /// One retained backing reference per live `QBUF(DMABUF)` attachment at this
    /// `cpu_base`. Keeping all retainers in a stack refcounts duplicate or racing
    /// attaches of the same DMA-BUF so a single `detach_dmabuf` never frees pages
    /// still pinned by another queued/active slot.
    retainers: Vec<Arc<dyn Any + Send + Sync>>,
}

struct OffsetSlot {
    vaddr: usize,
    offset: usize,
    size: usize,
}

fn checked_align_up_4k_u32(size: u32) -> Result<(usize, u32), V4l2Error> {
    if size == 0 {
        return Err(V4l2Error::InvalidArgument);
    }
    let aligned = (size as usize)
        .checked_add(PAGE_SIZE_4K - 1)
        .map(|n| n & !(PAGE_SIZE_4K - 1))
        .ok_or(V4l2Error::InvalidArgument)?;
    let aligned_u32 = u32::try_from(aligned).map_err(|_| V4l2Error::InvalidArgument)?;
    Ok((aligned, aligned_u32))
}

/// DMA32 cacheable contiguous V4L2 buffer allocator enabling zero-copy
/// `UVC -> RGA2 -> NPU` via both `VIDIOC_EXPBUF` and `V4L2_MEMORY_DMABUF`.
///
/// Falls back to [`VirtualAllocator`] if DMA32 contiguous allocation is
/// exhausted so legacy `V4L2_MEMORY_MMAP` capture remains resilient under
/// memory fragmentation (`VIDIOC_EXPBUF` returns `ENOTSUP` for fallback planes).
pub struct ContiguousVideoAllocator {
    dma: Option<DeviceDma>,
    entries: ax_sync::Mutex<Vec<Arc<ContiguousEntry>>>,
    attached: ax_sync::Mutex<BTreeMap<usize, AttachedDmaBuf>>,
    allocated_offsets: ax_sync::Mutex<Vec<OffsetSlot>>,
    fallback: VirtualAllocator,
}

impl ContiguousVideoAllocator {
    pub fn new() -> Self {
        Self {
            dma: None,
            entries: ax_sync::Mutex::new(Vec::new()),
            attached: ax_sync::Mutex::new(BTreeMap::new()),
            allocated_offsets: ax_sync::Mutex::new(Vec::new()),
            fallback: VirtualAllocator::new(),
        }
    }

    #[cfg(all(test, not(axtest)))]
    fn with_device(dma: DeviceDma) -> Self {
        Self {
            dma: Some(dma),
            entries: ax_sync::Mutex::new(Vec::new()),
            attached: ax_sync::Mutex::new(BTreeMap::new()),
            allocated_offsets: ax_sync::Mutex::new(Vec::new()),
            fallback: VirtualAllocator::new(),
        }
    }

    fn device(&self) -> DeviceDma {
        self.dma.clone().unwrap_or_else(dma32_device)
    }

    fn lookup_contiguous(&self, vaddr: usize) -> Option<Arc<ContiguousEntry>> {
        self.entries
            .lock()
            .iter()
            .find(|entry| entry.vaddr == vaddr)
            .cloned()
    }

    /// Reserve the lowest non-overlapping page-aligned `mmap` offset range
    /// `[offset, offset + size)` that fits entirely within V4L2's `u32` offset
    /// ABI, shared across both contiguous and fallback planes.
    fn reserve_mmap_offset(&self, vaddr: usize, size: usize) -> Result<usize, V4l2Error> {
        let mut slots = self.allocated_offsets.lock();
        let mut candidate = 0usize;
        for slot in slots.iter() {
            let cand_end = candidate.checked_add(size).ok_or(V4l2Error::NoMemory)?;
            if cand_end <= slot.offset {
                break;
            }
            let slot_end = slot.offset.saturating_add(slot.size);
            if slot_end > candidate {
                candidate = slot_end;
            }
        }
        let cand_end = candidate.checked_add(size).ok_or(V4l2Error::NoMemory)?;
        if u32::try_from(candidate).is_err() || u32::try_from(cand_end).is_err() {
            return Err(V4l2Error::NoMemory);
        }
        slots.push(OffsetSlot {
            vaddr,
            offset: candidate,
            size,
        });
        slots.sort_by_key(|s| s.offset);
        Ok(candidate)
    }

    fn release_mmap_offset(&self, vaddr: usize) {
        let mut slots = self.allocated_offsets.lock();
        if let Some(pos) = slots.iter().position(|slot| slot.vaddr == vaddr) {
            slots.remove(pos);
        }
    }

    fn assign_fallback_plane_offsets(
        &self,
        planes: &[MemPlane],
    ) -> Result<Vec<MemPlane>, V4l2Error> {
        let mut remapped: Vec<MemPlane> = Vec::with_capacity(planes.len());
        for plane in planes {
            let Some(ptr) = NonNull::new(plane.as_ptr()) else {
                for prev in &remapped {
                    self.release_mmap_offset(prev.addr());
                }
                return Err(V4l2Error::NoMemory);
            };
            let offset = match self.reserve_mmap_offset(plane.addr(), plane.length as usize) {
                Ok(off) => off,
                Err(e) => {
                    for prev in &remapped {
                        self.release_mmap_offset(prev.addr());
                    }
                    return Err(e);
                }
            };
            remapped.push(MemPlane::new(ptr, offset, plane.length));
        }
        Ok(remapped)
    }

    fn attach_file_dmabuf(
        &self,
        file: Arc<dyn FileLike>,
        min_size: u32,
    ) -> Result<MemPlane, V4l2Error> {
        // Capture writes frames into the imported DMA-BUF; reject read-only fds.
        let accmode = file.open_flags() & O_ACCMODE;
        if accmode != O_WRONLY && accmode != O_RDWR {
            return Err(V4l2Error::AccessDenied);
        }
        let buf = file_as_contiguous_dmabuf(file).ok_or(V4l2Error::InvalidArgument)?;
        self.attach_resolved_dmabuf(buf, min_size)
    }

    fn attach_resolved_dmabuf(
        &self,
        buf: Arc<dyn ContiguousDmaBuf>,
        min_size: u32,
    ) -> Result<MemPlane, V4l2Error> {
        let size = buf.dma_size();
        if size < min_size as usize {
            return Err(V4l2Error::InvalidArgument);
        }
        let cpu_base = buf.dma_cpu_base().ok_or(V4l2Error::InvalidArgument)?;
        let ptr = NonNull::new(cpu_base as *mut u8).ok_or(V4l2Error::InvalidArgument)?;
        let len_u32 = u32::try_from(size).map_err(|_| V4l2Error::InvalidArgument)?;
        let mut attached = self.attached.lock();
        match attached.get_mut(&cpu_base) {
            Some(existing) => {
                existing.retainers.push(buf.dma_retainer());
                if size > existing.size {
                    existing.size = size;
                }
                if existing.sync_ops.is_none() {
                    existing.sync_ops = buf.dma_sync_ops();
                }
            }
            None => {
                attached.insert(
                    cpu_base,
                    AttachedDmaBuf {
                        size,
                        sync_ops: buf.dma_sync_ops(),
                        retainers: vec![buf.dma_retainer()],
                    },
                );
            }
        }
        Ok(MemPlane::new(ptr, 0, len_u32))
    }

    fn build_exported_file(
        &self,
        plane: &MemPlane,
        flags: u32,
    ) -> Result<Arc<V4l2DmaBufFile>, V4l2Error> {
        let entry = self
            .lookup_contiguous(plane.addr())
            .ok_or(V4l2Error::NotSupported)?;
        Ok(Arc::new(V4l2DmaBufFile::new(entry.pages.clone(), flags)))
    }
}

impl Default for ContiguousVideoAllocator {
    fn default() -> Self {
        Self::new()
    }
}

impl VbMemOps for ContiguousVideoAllocator {
    fn alloc(&self, sizes: &[u32]) -> Result<Vec<MemPlane>, V4l2Error> {
        if sizes.len() != 1 {
            return Err(V4l2Error::InvalidArgument);
        }
        let (aligned, aligned_u32) = checked_align_up_4k_u32(sizes[0])?;
        let dma = self.device();
        if let Ok(pages) = dma.contiguous_array_zero_with_align::<u8>(
            aligned,
            PAGE_SIZE_4K,
            DmaDirection::Bidirectional,
        ) {
            // Clean initial zero-fill before any non-coherent DMA reads.
            pages.prepare_for_device(0..aligned);
            let vaddr = pages.as_ptr().as_ptr() as usize;
            let phys_base = pages.dma_addr().as_u64() as usize;
            let page_count = aligned / PAGE_SIZE_4K;
            let page_addrs = (0..page_count)
                .map(|idx| phys_base + idx * PAGE_SIZE_4K)
                .collect();
            let offset = self.reserve_mmap_offset(vaddr, aligned)?;
            let ptr = match NonNull::new(vaddr as *mut u8) {
                Some(ptr) => ptr,
                None => {
                    self.release_mmap_offset(vaddr);
                    return Err(V4l2Error::NoMemory);
                }
            };
            let entry = Arc::new(ContiguousEntry {
                vaddr,
                size: aligned,
                pages: Arc::new(pages),
                page_addrs,
            });
            self.entries.lock().push(entry);
            return Ok(vec![MemPlane::new(ptr, offset, aligned_u32)]);
        }

        // Fall back to physically discontiguous vmalloc pages if DMA32 contiguous
        // memory is fragmented; MMAP capture still succeeds while EXPBUF returns ENOTSUP.
        let fallback_planes = self.fallback.alloc(sizes)?;
        match self.assign_fallback_plane_offsets(&fallback_planes) {
            Ok(remapped) => Ok(remapped),
            Err(e) => {
                self.fallback.release(&fallback_planes);
                Err(e)
            }
        }
    }

    fn release(&self, planes: &[MemPlane]) {
        for plane in planes {
            self.release_mmap_offset(plane.addr());
            let removed = {
                let mut entries = self.entries.lock();
                entries
                    .iter()
                    .position(|entry| entry.vaddr == plane.addr())
                    .map(|pos| entries.swap_remove(pos))
            };
            if let Some(entry) = removed {
                drop(entry);
            } else {
                self.fallback.release(&[*plane]);
            }
        }
    }

    fn mmap(&self, plane: &MemPlane) -> Option<(Vec<usize>, Arc<dyn Any + Send + Sync>)> {
        if let Some(entry) = self.lookup_contiguous(plane.addr()) {
            return Some((entry.page_addrs.clone(), entry));
        }
        self.fallback.mmap(plane)
    }

    fn prepare_for_device(&self, plane: &MemPlane, bytesused: usize) {
        if bytesused == 0 {
            return;
        }
        if let Some(entry) = self.lookup_contiguous(plane.addr()) {
            let len = bytesused.min(entry.size);
            entry.pages.prepare_for_device(0..len);
            return;
        }
        let attached_sync = self
            .attached
            .lock()
            .get(&plane.addr())
            .and_then(|att| att.sync_ops.clone().map(|ops| (ops, att.size)));
        if let Some((ops, size)) = attached_sync {
            ops.sync_for_device(0, bytesused.min(size));
        }
    }

    fn supports_dmabuf(&self) -> bool {
        true
    }

    fn export_dmabuf_fd(&self, plane: &MemPlane, flags: u32) -> Result<i32, V4l2Error> {
        let exported: Arc<dyn FileLike> = self.build_exported_file(plane, flags)?;
        let cloexec = (flags & O_CLOEXEC) != 0;
        let pending =
            prepare_file_like(|| Ok(exported), cloexec).map_err(|_| V4l2Error::NoMemory)?;
        let fd = pending.fd();
        let thread = crate::task::current_user_task().id().as_u64();
        let mut exports = PREPARED_EXPORTS.lock();
        let alloc::collections::btree_map::Entry::Vacant(slot) = exports.entry(thread) else {
            return Err(V4l2Error::Busy);
        };
        slot.insert(pending);
        Ok(fd)
    }

    fn attach_dmabuf(&self, fd: i32, min_size: u32) -> Result<MemPlane, V4l2Error> {
        let file = get_file_like(fd).map_err(|_| V4l2Error::InvalidArgument)?;
        self.attach_file_dmabuf(file, min_size)
    }

    fn detach_dmabuf(&self, plane: &MemPlane) {
        let (popped, removed_entry) = {
            let mut attached = self.attached.lock();
            if let Some(entry) = attached.get_mut(&plane.addr()) {
                let popped = entry.retainers.pop();
                let removed = if entry.retainers.is_empty() {
                    attached.remove(&plane.addr())
                } else {
                    None
                };
                (popped, removed)
            } else {
                (None, None)
            }
        };
        drop(popped);
        drop(removed_entry);
    }
}

#[cfg(all(test, not(axtest)))]
mod tests {
    extern crate std;

    use alloc::boxed::Box;
    use core::{
        alloc::Layout,
        num::NonZeroUsize,
        sync::atomic::{AtomicBool, AtomicUsize, Ordering},
    };

    use dma_api::{DmaAllocHandle, DmaConstraints, DmaError, DmaMapHandle, DmaOp};

    use self::std::alloc::{alloc_zeroed, dealloc};
    use super::*;
    use crate::file::dmabuf::{
        DMA_BUF_SYNC_END, DMA_BUF_SYNC_READ, DMA_BUF_SYNC_WRITE, file_as_contiguous_dmabuf,
    };

    struct VideoTestDma {
        cleaned: AtomicUsize,
        invalidated: AtomicUsize,
        deallocs: AtomicUsize,
    }

    impl DmaOp for VideoTestDma {
        fn page_size(&self) -> usize {
            PAGE_SIZE_4K
        }
        unsafe fn alloc_contiguous(
            &self,
            _constraints: DmaConstraints,
            layout: Layout,
        ) -> Option<DmaAllocHandle> {
            let ptr = NonNull::new(unsafe { alloc_zeroed(layout) })?;
            Some(unsafe { DmaAllocHandle::new(ptr, ptr, 0x5000_0000_u64.into(), layout) })
        }
        unsafe fn dealloc_contiguous(&self, handle: DmaAllocHandle) {
            self.deallocs.fetch_add(1, Ordering::SeqCst);
            unsafe { dealloc(handle.as_ptr().as_ptr(), handle.layout()) };
        }
        fn flush(&self, _addr: NonNull<u8>, size: usize) {
            self.cleaned.fetch_add(size, Ordering::SeqCst);
        }
        fn invalidate(&self, _addr: NonNull<u8>, size: usize) {
            self.invalidated.fetch_add(size, Ordering::SeqCst);
        }
        unsafe fn alloc_coherent(
            &self,
            _constraints: DmaConstraints,
            _layout: Layout,
        ) -> Option<DmaAllocHandle> {
            None
        }
        unsafe fn dealloc_coherent(&self, _handle: DmaAllocHandle) -> Result<(), DmaError> {
            Ok(())
        }
        unsafe fn map_streaming(
            &self,
            _constraints: DmaConstraints,
            _addr: NonNull<u8>,
            _size: NonZeroUsize,
            _direction: DmaDirection,
        ) -> Result<DmaMapHandle, DmaError> {
            Err(DmaError::NoMemory)
        }
        unsafe fn unmap_streaming(&self, _handle: DmaMapHandle) {}
    }

    #[test]
    fn contiguous_video_allocator_exports_cached_dmabuf_flushes_on_commit_and_attaches_external() {
        let op = Box::leak(Box::new(VideoTestDma {
            cleaned: AtomicUsize::new(0),
            invalidated: AtomicUsize::new(0),
            deallocs: AtomicUsize::new(0),
        }));
        let device = DeviceDma::new(
            dma_api::DmaDeviceInfo::new(
                dma_api::DmaDomainId::Direct,
                dma_api::DmaCoherency::NonCoherent,
                dma_api::DmaConstraints::new(u32::MAX as u64),
            ),
            op,
        );
        let alloc = ContiguousVideoAllocator::with_device(device);
        assert!(alloc.supports_dmabuf());

        // 1. Allocate DMA32 contiguous buffer -> initial zero-fill cleaned.
        let planes = alloc.alloc(&[5000]).unwrap();
        assert_eq!(planes.len(), 1);
        assert_eq!(planes[0].length, 8192);
        assert_eq!(op.cleaned.load(Ordering::SeqCst), 8192);

        // 2. mmap returns contiguous page list and retainer.
        let (pages, _retain) = alloc.mmap(&planes[0]).unwrap();
        assert_eq!(pages, vec![0x5000_0000, 0x5000_1000]);

        // 3. Export as V4l2DmaBufFile -> preserves access_mode, resolves through
        // unified ContiguousDmaBuf, maps PhysicalCached, supports DMA_BUF_IOCTL_SYNC,
        // and survives pool release.
        let exported = alloc
            .build_exported_file(&planes[0], O_RDWR | O_CLOEXEC)
            .unwrap();
        assert_eq!(exported.open_flags(), O_RDWR);
        assert_eq!(exported.stat().unwrap().size, 8192);
        assert!(matches!(
            exported.device_mmap(0, 8192).unwrap(),
            DeviceMmap::PhysicalCached(range, Some(_))
                if range.start.as_usize() == 0x5000_0000 && range.size() == 8192
        ));
        exported.sync(DMA_BUF_SYNC_READ).unwrap();
        exported
            .sync(DMA_BUF_SYNC_WRITE | DMA_BUF_SYNC_END)
            .unwrap();
        assert_eq!(op.invalidated.load(Ordering::SeqCst), 8192);
        assert_eq!(op.cleaned.load(Ordering::SeqCst), 16384);

        let as_file: Arc<dyn FileLike> = exported.clone();
        // A failed copy drops only the unpublished export. Neither a different
        // video buffer nor a new descriptor for the same object is removed.
        {
            use axfs_ng_vfs::VfsError;

            use super::super::video::publish_after_copy;
            use crate::file::{FileDescriptor, FileTable};
            let other: Arc<dyn FileLike> = alloc.build_exported_file(&planes[0], O_RDWR).unwrap();
            assert!(!Arc::ptr_eq(&other, &as_file));
            for replacement in [None, Some(other), Some(as_file.clone())] {
                let mut table = FileTable::new();
                if let Some(file) = &replacement {
                    assert!(
                        table
                            .add_at(
                                7,
                                FileDescriptor {
                                    inner: file.clone(),
                                    cloexec: false
                                }
                            )
                            .is_ok()
                    );
                }
                let before = Arc::strong_count(&as_file);
                let pending = as_file.clone();
                let result = publish_after_copy(
                    || Err(VfsError::BadAddress),
                    move || {
                        drop(pending);
                        panic!("copy failure must cancel the export")
                    },
                );
                assert_eq!(result, Err(VfsError::BadAddress));
                assert_eq!(Arc::strong_count(&as_file), before);
                match replacement {
                    Some(file) => assert!(Arc::ptr_eq(&table.get(7).unwrap().inner, &file)),
                    None => assert!(table.get(7).is_none()),
                }
            }
            let mut table = FileTable::new();
            publish_after_copy(
                || Ok(()),
                || {
                    assert!(
                        table
                            .add_at(
                                7,
                                FileDescriptor {
                                    inner: as_file.clone(),
                                    cloexec: true
                                }
                            )
                            .is_ok()
                    );
                },
            )
            .unwrap();
            assert!(Arc::ptr_eq(&table.get(7).unwrap().inner, &as_file));
        }
        let resolved = file_as_contiguous_dmabuf(as_file)
            .expect("V4l2DmaBufFile must resolve through unified ContiguousDmaBuf");
        assert_eq!(resolved.dma_phys_base(), 0x5000_0000);
        assert_eq!(resolved.dma_size(), 8192);
        assert_eq!(resolved.dma_coherency(), DmaCoherencyKind::Cached);
        assert!(resolved.dma_sync_ops().is_some());

        // Read-only exported fd preserves O_RDONLY and is rejected by capture attach_file_dmabuf,
        // while O_WRONLY and O_RDWR exports are accepted.
        let ro_exported = alloc
            .build_exported_file(&planes[0], linux_raw_sys::general::O_RDONLY | O_CLOEXEC)
            .unwrap();
        assert_eq!(ro_exported.open_flags(), linux_raw_sys::general::O_RDONLY);
        assert_eq!(
            alloc.attach_file_dmabuf(ro_exported.clone(), 4096).err(),
            Some(V4l2Error::AccessDenied)
        );
        let wo_exported = alloc.build_exported_file(&planes[0], O_WRONLY).unwrap();
        assert_eq!(wo_exported.open_flags(), O_WRONLY);
        let wo_plane = alloc.attach_file_dmabuf(wo_exported, 4096).unwrap();
        alloc.detach_dmabuf(&wo_plane);
        drop(ro_exported);

        // 4. Commit flush cleans exactly bytesused.
        let before_commit = op.cleaned.load(Ordering::SeqCst);
        alloc.prepare_for_device(&planes[0], 1234);
        assert_eq!(op.cleaned.load(Ordering::SeqCst), before_commit + 1234);

        // 5. External DMABUF attach + refcounted double-attach + commit flush + detach.
        let ext_dropped = Arc::new(AtomicBool::new(false));
        let ext_flushed = Arc::new(AtomicUsize::new(0));
        let ext_backing = Box::leak(vec![0u8; 8192].into_boxed_slice());

        struct ExtSync(Arc<AtomicUsize>);
        impl DmaCacheSync for ExtSync {
            fn sync_for_device(&self, _offset: usize, len: usize) {
                self.0.fetch_add(len, Ordering::SeqCst);
            }
            fn sync_for_cpu(&self, _offset: usize, _len: usize) {}
        }
        struct ExtRetainer(Arc<AtomicBool>);
        impl Drop for ExtRetainer {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }
        struct ExtBuf {
            cpu: usize,
            flushed: Arc<AtomicUsize>,
            shared_retainer: Arc<ExtRetainer>,
        }
        impl ContiguousDmaBuf for ExtBuf {
            fn dma_phys_base(&self) -> usize {
                0x6000_0000
            }
            fn dma_size(&self) -> usize {
                8192
            }
            fn dma_cpu_base(&self) -> Option<usize> {
                Some(self.cpu)
            }
            fn dma_coherency(&self) -> DmaCoherencyKind {
                DmaCoherencyKind::Cached
            }
            fn dma_sync_ops(&self) -> Option<Arc<dyn DmaCacheSync>> {
                Some(Arc::new(ExtSync(self.flushed.clone())))
            }
            fn dma_retainer(&self) -> Arc<dyn Any + Send + Sync> {
                self.shared_retainer.clone()
            }
        }

        let ext: Arc<dyn ContiguousDmaBuf> = Arc::new(ExtBuf {
            cpu: ext_backing.as_mut_ptr() as usize,
            flushed: ext_flushed.clone(),
            shared_retainer: Arc::new(ExtRetainer(ext_dropped.clone())),
        });
        assert!(alloc.attach_resolved_dmabuf(ext.clone(), 9000).is_err());
        let ext_plane_a = alloc.attach_resolved_dmabuf(ext.clone(), 4096).unwrap();
        let ext_plane_b = alloc.attach_resolved_dmabuf(ext, 4096).unwrap();
        assert_eq!(ext_plane_a.length, 8192);
        assert_eq!(ext_plane_b.length, 8192);
        // Simulate closing the user fd while both slots (or a racing failed qbuf) hold attachments.
        assert!(!ext_dropped.load(Ordering::SeqCst));
        // Detaching slot A (or rolling back a racing failed qbuf_dmabuf) must NOT evict slot B.
        alloc.detach_dmabuf(&ext_plane_a);
        assert!(!ext_dropped.load(Ordering::SeqCst));
        alloc.prepare_for_device(&ext_plane_b, 3000);
        assert_eq!(ext_flushed.load(Ordering::SeqCst), 3000);
        // Detaching the final reference releases the retainer.
        alloc.detach_dmabuf(&ext_plane_b);
        assert!(ext_dropped.load(Ordering::SeqCst));

        // 6. Releasing allocator plane does not free backing while exported fd/mmap live.
        alloc.release(&planes);
        assert_eq!(op.deallocs.load(Ordering::SeqCst), 0);
        drop(_retain);
        drop(resolved);
        drop(exported);
        assert_eq!(op.deallocs.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn contiguous_video_allocator_assigns_disjoint_reclaimable_u32_checked_offsets() {
        let op = Box::leak(Box::new(VideoTestDma {
            cleaned: AtomicUsize::new(0),
            invalidated: AtomicUsize::new(0),
            deallocs: AtomicUsize::new(0),
        }));
        let device = DeviceDma::new(
            dma_api::DmaDeviceInfo::new(
                dma_api::DmaDomainId::Direct,
                dma_api::DmaCoherency::NonCoherent,
                dma_api::DmaConstraints::new(u32::MAX as u64),
            ),
            op,
        );
        let alloc = ContiguousVideoAllocator::with_device(device);

        // Oversized u32 size that would wrap on 4K align is rejected cleanly.
        assert_eq!(alloc.alloc(&[0]).err(), Some(V4l2Error::InvalidArgument));
        assert_eq!(
            alloc.alloc(&[u32::MAX]).err(),
            Some(V4l2Error::InvalidArgument)
        );
        assert_eq!(
            checked_align_up_4k_u32(u32::MAX - 4094),
            Err(V4l2Error::InvalidArgument)
        );

        // Mixed contiguous + fallback pool must never collide on offset 0.
        let c0 = alloc.alloc(&[8192]).unwrap();
        let c1 = alloc.alloc(&[8192]).unwrap();
        assert_eq!(c0[0].offset, 0);
        assert_eq!(c1[0].offset, 8192);

        let fake_fb_backing = Box::leak(vec![0u8; 8192].into_boxed_slice());
        let raw_fb = vec![MemPlane::new(
            NonNull::new(fake_fb_backing.as_mut_ptr()).unwrap(),
            0,
            8192,
        )];
        let fb = alloc.assign_fallback_plane_offsets(&raw_fb).unwrap();
        assert_eq!(fb[0].offset, 16384);

        // Releasing the middle slot and allocating again reclaims the exact freed gap.
        alloc.release(&c1);
        let c2 = alloc.alloc(&[8192]).unwrap();
        assert_eq!(c2[0].offset, 8192);

        // Releasing all buffers resets offsets back to 0 across REQBUFS cycles.
        alloc.release(&c0);
        alloc.release(&c2);
        alloc.release_mmap_offset(fb[0].addr());
        let cycle2 = alloc.alloc(&[8192]).unwrap();
        assert_eq!(cycle2[0].offset, 0);

        // Exhausting the u32 offset space fails cleanly with NoMemory (no u32 truncation).
        assert_eq!(
            alloc.reserve_mmap_offset(0xdead_beef, (u32::MAX as usize) & !0xfff),
            Err(V4l2Error::NoMemory)
        );
        alloc.release(&cycle2);
    }
}
