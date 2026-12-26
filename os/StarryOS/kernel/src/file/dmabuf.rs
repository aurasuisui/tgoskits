//! A minimal contiguous dma-buf file backing the `/dev/dma_heap` allocator.
//!
//! Each [`DmaBufFile`] owns one physically-contiguous, DMA-coherent allocation
//! (via `dma-api`). It is handed to userspace as a file descriptor; `mmap` maps
//! the buffer's physical pages, and the physical base is what the
//! `/dev/mpp_service` node programs into the JPEG decoder. The allocation lives
//! in an inner `Arc` so that an active `mmap` keeps the pages alive even if the
//! fd is closed first; it is freed only when both the fd and every mmap drop.

use alloc::{borrow::Cow, boxed::Box, sync::Arc};
use core::{
    any::Any,
    ffi::{c_int, c_void},
    mem::size_of,
    ptr,
};

use ax_memory_addr::{PAGE_SIZE_4K, PhysAddr, PhysAddrRange};
use axpoll::{IoEvents, Pollable};
use dma_api::{CoherentArray, ContiguousArray, DmaError};
use drm_kapi::{
    config::{GFP_KERNEL, err_ptr, is_err},
    memory::{kfree, kmalloc},
    shmem::{self, File as LinuxKpiFile},
    types::{Scatterlist, SgTable},
};
use kdrm_core::{
    drm_dma_buf_upstream::dma_buf_export,
    drm_prime_upstream::{DmaBuf, DmaBufAttachment, DmaBufExportInfo, DmaBufOps},
};
use linux_raw_sys::general::O_RDWR;

use super::{FileLike, Kstat, dma_buf_seek};
use crate::{StarryError, StarryResult, mm::UserConstPtr, pseudofs::DeviceMmap, sync::Mutex};

const DMA_BUF_MASK: u64 = u32::MAX as u64;

/// Linux `DMA_BUF_IOCTL_SYNC` (`_IOW('b', 0, __u64)`).
pub const DMA_BUF_IOCTL_SYNC: u32 = 0x4008_6200;
/// Linux `DMA_BUF_SET_NAME_A` (`_IOW('b', 1, __u32)`).
pub const DMA_BUF_SET_NAME_A: u32 = 0x4004_6201;
/// Linux `DMA_BUF_SET_NAME_B` (`_IOW('b', 1, __u64)`).
pub const DMA_BUF_SET_NAME_B: u32 = 0x4008_6201;
/// Linux `DMA_BUF_SYNC_READ`.
pub const DMA_BUF_SYNC_READ: u64 = 1 << 0;
/// Linux `DMA_BUF_SYNC_WRITE`.
pub const DMA_BUF_SYNC_WRITE: u64 = 1 << 1;
/// Linux `DMA_BUF_SYNC_END` (clear for `DMA_BUF_SYNC_START`).
pub const DMA_BUF_SYNC_END: u64 = 1 << 2;
const DMA_BUF_SYNC_VALID_MASK: u64 = DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE | DMA_BUF_SYNC_END;

/// UAPI byte limit including the terminating NUL.
const DMA_BUF_NAME_LEN: usize = 32;

/// Per-export label shared by duplicated descriptors. Names are byte strings,
/// and a failed user copy must leave the previous label intact.
pub(crate) struct DmaBufName(ax_sync::Mutex<Option<[u8; DMA_BUF_NAME_LEN]>>);

impl DmaBufName {
    pub(crate) fn new() -> Self {
        Self(ax_sync::Mutex::new(None))
    }

    pub(crate) fn set(
        &self,
        current: &crate::task::UserTaskRef,
        arg: usize,
    ) -> StarryResult<usize> {
        if arg == 0 {
            return Err(StarryError::BadAddress);
        }
        self.set_with(|offset| {
            let address = arg.checked_add(offset).ok_or(StarryError::BadAddress)?;
            UserConstPtr::<u8>::from(address)
                .read(current)
                .map_err(|_| StarryError::BadAddress)
        })
    }

    fn set_with(&self, mut read: impl FnMut(usize) -> StarryResult<u8>) -> StarryResult<usize> {
        // Stop at the first NUL, even if the next page is inaccessible.
        // Never fault on a userspace address while holding the name lock.
        let mut name = [0; DMA_BUF_NAME_LEN];
        for (offset, byte) in name.iter_mut().enumerate() {
            *byte = read(offset)?;
            if *byte == 0 {
                *self.0.lock() = Some(name);
                return Ok(0);
            }
        }
        Err(StarryError::InvalidInput)
    }
}

/// Cache coherency class of a shareable contiguous DMA-BUF.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DmaCoherencyKind {
    /// Backing pages are DMA-coherent / uncached; CPU/device cache sync is a no-op.
    Coherent,
    /// Backing pages use normal cacheable RAM; explicit CPU/device cache maintenance
    /// is required across CPU <-> non-coherent DMA boundaries.
    Cached,
}

/// Cache-maintenance callbacks for a [`DmaCoherencyKind::Cached`] DMA-BUF.
///
/// Implementations must retain the underlying DMA allocation for their lifetime
/// so importers (e.g., NPU `GemSyncOp`) can execute maintenance outside locks
/// even after the exporting fd is closed.
pub trait DmaCacheSync: Send + Sync {
    /// Clean CPU caches for `[offset, offset + len)` so non-coherent DMA reads see CPU writes.
    fn sync_for_device(&self, offset: usize, len: usize);
    /// Invalidate CPU caches for `[offset, offset + len)` so CPU reads see non-coherent DMA writes.
    fn sync_for_cpu(&self, offset: usize, len: usize);
}

/// Reusable [`DmaCacheSync`] wrapper around a shared `ContiguousArray<u8>`.
#[allow(dead_code)]
pub(crate) struct ContiguousArraySync(pub(crate) Arc<ContiguousArray<u8>>);

impl DmaCacheSync for ContiguousArraySync {
    fn sync_for_device(&self, offset: usize, len: usize) {
        let end = offset.saturating_add(len).min(self.0.bytes_len());
        if offset < end {
            self.0.prepare_for_device(offset..end);
        }
    }

    fn sync_for_cpu(&self, offset: usize, len: usize) {
        let end = offset.saturating_add(len).min(self.0.bytes_len());
        if offset < end {
            self.0.complete_for_cpu(offset..end);
        }
    }
}

/// Validates Linux `DMA_BUF_IOCTL_SYNC` flags and runs cache maintenance when
/// `sync_ops` is `Some`.
pub fn validate_and_sync_dmabuf(
    flags: u64,
    len: usize,
    sync_ops: Option<&dyn DmaCacheSync>,
) -> StarryResult<()> {
    if (flags & !DMA_BUF_SYNC_VALID_MASK) != 0
        || (flags & (DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE)) == 0
    {
        return Err(StarryError::InvalidInput);
    }
    if let Some(ops) = sync_ops {
        if flags & DMA_BUF_SYNC_END == 0 {
            ops.sync_for_cpu(0, len);
        } else if flags & DMA_BUF_SYNC_WRITE != 0 {
            ops.sync_for_device(0, len);
        }
    }
    Ok(())
}

#[cfg(feature = "vdpu383")]
mod vdpu_frame;
#[cfg(feature = "vdpu383")]
pub(crate) use vdpu_frame::VdpuFrame;

pub(crate) fn dma32_device() -> dma_api::DeviceDma {
    axklib::dma::device(dma_api::DmaDeviceInfo::new(
        dma_api::DmaDomainId::Direct,
        dma_api::DmaCoherency::NonCoherent,
        dma_api::DmaConstraints::new(DMA_BUF_MASK),
    ))
}

/// The owned contiguous allocation. Freed when the last reference (the fd's
/// `DmaBufFile` and any mmap retainer) drops.
struct DmaBufAlloc {
    dma: CoherentArray<u8>,
    size: usize,
}

/// A contiguous, DMA-coherent buffer exposed as a dma-buf file.
pub struct DmaBufFile {
    name: DmaBufName,
    alloc: Arc<DmaBufAlloc>,
    /// Root LinuxKPI file reference for the common DRM DMA-BUF identity.
    /// The exported private owner retains the allocation, never this wrapper,
    /// so the VFS fd and the DMA-BUF file do not form an ownership cycle.
    drm_file: Mutex<usize>,
}

impl DmaBufFile {
    /// Allocate a page-aligned contiguous buffer of at least `len` bytes.
    pub fn alloc(len: usize) -> StarryResult<Self> {
        Self::alloc_with_device(len, &dma32_device())
    }

    fn alloc_with_device(len: usize, dma: &dma_api::DeviceDma) -> StarryResult<Self> {
        let align = PAGE_SIZE_4K;
        let size = len
            .checked_next_multiple_of(align)
            .ok_or(StarryError::InvalidInput)?
            .max(align);
        // The accelerators that consume these buffers (JPU/RGA/NPU) run with the
        // IOMMU bypassed and program raw 32-bit physical DMA addresses, so the
        // backing pages must live below 4 GiB. Plain `alloc_coherent_pages` draws
        // from anywhere in RAM and returns >4 GiB pages on large-memory boards,
        // which the 32-bit address registers cannot reach.
        let dma = dma
            .coherent_array_zero_with_align::<u8>(size, align)
            .map_err(|err| match err {
                DmaError::LayoutError(_) => StarryError::InvalidInput,
                _ => StarryError::NoMemory,
            })?;
        Ok(Self {
            name: DmaBufName::new(),
            alloc: Arc::new(DmaBufAlloc { dma, size }),
            drm_file: Mutex::new(0),
        })
    }

    /// Returns a new reference to the shared LinuxKPI DMA-BUF file.
    ///
    /// The cached reference is one per Starry DmaBufFile object, so repeated
    /// PRIME imports of the same heap fd see the same dma_buf identity.
    pub(crate) fn get_drm_file(&self) -> *mut LinuxKpiFile {
        let mut cached = self.drm_file.lock();
        if *cached == 0 {
            let Ok(owner) = Box::try_new(StarryDmaBufExport {
                alloc: self.alloc.clone(),
            }) else {
                return ptr::null_mut();
            };
            let owner = Box::into_raw(owner);
            let info = DmaBufExportInfo {
                exp_name: c"starry-dma-heap".as_ptr(),
                owner: ptr::null_mut(),
                ops: &STARRY_DMABUF_OPS,
                size: self.alloc.size,
                flags: 0,
                resv: ptr::null_mut(),
                r#priv: owner.cast::<c_void>(),
            };
            // SAFETY: `info` points to a stack-allocated `DmaBufExportInfo` whose fields and ops are initialized and live.
            let dma_buf = unsafe { dma_buf_export(&info) };
            if dma_buf.is_null() || is_err(dma_buf) {
                // Export did not take ownership unless it returned a live
                // dma_buf; its release callback therefore has not run.
                // SAFETY: `dma_buf_export` failed and did not take ownership; restoring `Box` frees the allocated owner.
                unsafe { drop(Box::from_raw(owner)) };
                return ptr::null_mut();
            }
            // SAFETY: `dma_buf` is a valid, live `DmaBuf` pointer returned by `dma_buf_export`.
            let file = unsafe { (*dma_buf).file.cast::<LinuxKpiFile>() };
            if file.is_null() || is_err(file) {
                // SAFETY: `dma_buf` is valid; drops our reference since `file` extraction failed.
                unsafe { kdrm_core::drm_dma_buf_upstream::dma_buf_put(dma_buf) };
                return ptr::null_mut();
            }
            *cached = file as usize;
        }
        // SAFETY: `cached` stores a valid, non-null pointer to a live `LinuxKpiFile`; increments file reference count.
        unsafe { shmem::get_file_file(*cached as *mut LinuxKpiFile) }
    }

    /// Physical address range of the buffer.
    pub fn phys_range(&self) -> PhysAddrRange {
        PhysAddrRange::from_start_size(
            PhysAddr::from(self.alloc.dma.dma_addr().as_u64() as usize),
            self.alloc.size,
        )
    }

    /// Physical base address.
    pub fn phys_base(&self) -> usize {
        self.alloc.dma.dma_addr().as_u64() as usize
    }

    /// Size of the allocation in bytes (page-rounded up from the request).
    ///
    /// Accelerator import paths use this to bound-check every imported buffer before
    /// an MMU-off DMA (a plane must not address past its buffer).
    pub fn size(&self) -> usize {
        self.alloc.size
    }
}

struct StarryDmaBufExport {
    alloc: Arc<DmaBufAlloc>,
}

static STARRY_DMABUF_OPS: DmaBufOps = DmaBufOps {
    attach: None,
    detach: None,
    pin: None,
    unpin: None,
    map_dma_buf: Some(starry_dmabuf_map),
    unmap_dma_buf: Some(starry_dmabuf_unmap),
    release: Some(starry_dmabuf_release),
    // CoherentArray uses the DMA API coherent-allocation contract. No
    // streaming synchronization is required for this exporter.
    begin_cpu_access: None,
    end_cpu_access: None,
    mmap: None,
    vmap: None,
    vunmap: None,
};

/// # Safety
/// If non-null, `attachment` must point to a live `DmaBufAttachment` initialized by the DMA-BUF subsystem.
unsafe extern "C" fn starry_dmabuf_map(
    attachment: *mut DmaBufAttachment,
    _direction: i32,
) -> *mut SgTable {
    if attachment.is_null() {
        return err_ptr(-drm_kapi::config::EINVAL);
    }
    // SAFETY: dma_buf_map_attachment invokes this callback with a live
    // DmaBufAttachment owned by the DMA-BUF core.
    let dma_buf = unsafe { (*attachment).dmabuf };
    // SAFETY: `dma_buf` is non-null and valid, accessing `r#priv` field.
    if dma_buf.is_null() || unsafe { (*dma_buf).r#priv.is_null() } {
        return err_ptr(-drm_kapi::config::EINVAL);
    }
    // SAFETY: `r#priv` was verified non-null and points to the live `StarryDmaBufExport` installed during export.
    let owner = unsafe { &*(*dma_buf).r#priv.cast::<StarryDmaBufExport>() };
    let Ok(length) = u32::try_from(owner.alloc.size) else {
        return err_ptr(-drm_kapi::config::EOPNOTSUPP);
    };
    let Some(total) = size_of::<SgTable>().checked_add(size_of::<Scatterlist>()) else {
        return err_ptr(-drm_kapi::config::ENOMEM);
    };
    let allocation = kmalloc(total, GFP_KERNEL);
    if allocation.is_null() {
        return err_ptr(-drm_kapi::config::ENOMEM);
    }
    let table = allocation.cast::<SgTable>();
    // SAFETY: `allocation` was checked non-null with size >= size_of::<SgTable>() + size_of::<Scatterlist>();
    // pointer arithmetic stays strictly within the allocated bounds.
    let scatterlist = unsafe {
        allocation
            .cast::<u8>()
            .add(size_of::<SgTable>())
            .cast::<Scatterlist>()
    };
    let dma_address = owner.alloc.dma.dma_addr().as_u64();
    // SAFETY: `table` and `scatterlist` point to properly aligned, non-overlapping allocated memory within `allocation`.
    unsafe {
        table.write(SgTable {
            sgl: scatterlist,
            nents: 1,
            orig_nents: 1,
        });
        scatterlist.write(Scatterlist {
            // This exporter is one physically-contiguous DMA segment.
            // Importers must consume DMA-address semantics, not page_link.
            page_link: 0,
            offset: 0,
            length,
            dma_address,
            dma_length: length,
            _dma_flags_or_padding: 0,
        });
    }
    table
}

/// # Safety
/// If non-null, `table` must point to an `SgTable` previously returned by `starry_dmabuf_map`.
unsafe extern "C" fn starry_dmabuf_unmap(
    _attachment: *mut kdrm_core::drm_prime_upstream::DmaBufAttachment,
    table: *mut SgTable,
    _direction: i32,
) {
    if !table.is_null() && !is_err(table) {
        // SAFETY: `table` was allocated via `kmalloc` in `starry_dmabuf_map` and has not been freed.
        unsafe { kfree(table.cast::<c_void>()) };
    }
}

/// # Safety
/// If non-null, `dma_buf` must point to a live `DmaBuf` whose exporter is `STARRY_DMABUF_OPS`.
unsafe extern "C" fn starry_dmabuf_release(dma_buf: *mut DmaBuf) {
    // SAFETY: `dma_buf` is verified non-null before dereferencing `r#priv`.
    if dma_buf.is_null() || unsafe { (*dma_buf).r#priv.is_null() } {
        return;
    }
    // SAFETY: `r#priv` is non-null and was created via `Box::into_raw` during `dma_buf_export`.
    let owner = unsafe { Box::from_raw((*dma_buf).r#priv.cast::<StarryDmaBufExport>()) };
    // SAFETY: `dma_buf` is valid; clears private pointer to prevent double-free.
    unsafe { (*dma_buf).r#priv = ptr::null_mut() };
    drop(owner);
}

impl Drop for DmaBufFile {
    fn drop(&mut self) {
        // Drop already has exclusive access, so do not acquire the sleepable
        // mutex here. A buffer that was never PRIME-exported may be destroyed
        // before the task runtime (and its mutex provider) is initialized.
        let raw = core::mem::replace(self.drm_file.get_mut(), 0);
        if raw != 0 {
            // SAFETY: `raw` was stored from a valid `LinuxKpiFile` reference and is dropped here.
            unsafe { shmem::fput_file(raw as *mut LinuxKpiFile) };
        }
    }
}

/// A physically-contiguous, device-reachable DMA buffer that accelerator and
/// media dev-nodes (JPU / VDPU383 / RGA / NPU / UVC) can share by fd for
/// zero-copy across IOMMU-bypassed engines.
#[allow(dead_code)]
pub trait ContiguousDmaBuf: Send + Sync {
    /// Device-reachable physical/bus base address.
    fn dma_phys_base(&self) -> usize;
    /// Allocation length in bytes.
    fn dma_size(&self) -> usize;
    /// Kernel CPU virtual base, if the buffer is CPU-mapped.
    fn dma_cpu_base(&self) -> Option<usize>;
    /// Cache coherency model of the backing allocation.
    fn dma_coherency(&self) -> DmaCoherencyKind;
    /// Cache-maintenance hooks for [`DmaCoherencyKind::Cached`] buffers (`None` if coherent).
    fn dma_sync_ops(&self) -> Option<Arc<dyn DmaCacheSync>>;
    /// A type-erased owner whose lifetime keeps the pages alive; an importer
    /// stores it so the buffer cannot be freed while another engine references it.
    fn dma_retainer(&self) -> Arc<dyn Any + Send + Sync>;
}

impl ContiguousDmaBuf for DmaBufFile {
    fn dma_phys_base(&self) -> usize {
        self.phys_base()
    }

    fn dma_size(&self) -> usize {
        self.size()
    }

    fn dma_cpu_base(&self) -> Option<usize> {
        Some(self.alloc.dma.as_ptr().as_ptr() as usize)
    }

    fn dma_coherency(&self) -> DmaCoherencyKind {
        DmaCoherencyKind::Coherent
    }

    fn dma_sync_ops(&self) -> Option<Arc<dyn DmaCacheSync>> {
        None
    }

    fn dma_retainer(&self) -> Arc<dyn Any + Send + Sync> {
        self.alloc.clone()
    }
}

/// Resolve a coherent-only `/dev/dma_heap` [`DmaBufFile`] from a userspace fd.
/// Kept for legacy coherent-only importers (e.g. RK3588 JPEG decode).
#[cfg(feature = "jpeg")]
pub fn resolve_contiguous_dmabuf(fd: c_int) -> Option<Arc<DmaBufFile>> {
    let file = super::get_file_like(fd).ok()?;
    file.downcast_arc::<DmaBufFile>().ok()
}

/// Convert any Starry [`FileLike`] backed by a contiguous DMA-BUF (`DmaBufFile`,
/// `VdpuFrame`, exported NPU GEM, or V4L2 exported buffer) into its unified
/// cache-aware [`ContiguousDmaBuf`] interface.
pub fn file_as_contiguous_dmabuf(file: Arc<dyn FileLike>) -> Option<Arc<dyn ContiguousDmaBuf>> {
    if let Ok(buf) = file.clone().downcast_arc::<DmaBufFile>() {
        return Some(buf);
    }
    #[cfg(feature = "vdpu383")]
    if let Ok(frame) = file.clone().downcast_arc::<VdpuFrame>() {
        return Some(frame);
    }
    #[cfg(feature = "rknpu")]
    if let Ok(gem) = file
        .clone()
        .downcast_arc::<crate::pseudofs::dev::card1::ExportedGemBuffer>()
    {
        return Some(gem);
    }
    #[cfg(feature = "uvc")]
    if let Ok(v4l2) = file
        .clone()
        .downcast_arc::<crate::pseudofs::dev::video::V4l2DmaBufFile>()
    {
        return Some(v4l2);
    }
    None
}

/// Resolve any cache-aware shareable contiguous DMA-BUF fd (`DmaBufFile`,
/// `VdpuFrame`, exported NPU GEM, or V4L2 exported buffer).
#[allow(dead_code)]
pub fn resolve_any_contiguous_dmabuf(fd: c_int) -> Option<Arc<dyn ContiguousDmaBuf>> {
    let file = super::get_file_like(fd).ok()?;
    file_as_contiguous_dmabuf(file)
}

impl Pollable for DmaBufFile {
    fn poll(&self) -> IoEvents {
        IoEvents::IN | IoEvents::OUT
    }

    /// # Safety
    /// Implementation is a no-op; caller must provide a valid sink reference.
    unsafe fn register_shared(
        &self,
        _sink: &mut dyn axpoll::SharedRegistrationSink,
        _events: IoEvents,
    ) {
    }
}

impl FileLike for DmaBufFile {
    fn seek(&self, pos: ax_io::SeekFrom) -> StarryResult<u64> {
        dma_buf_seek(self.alloc.size as u64, pos)
    }

    fn validate_write_access(&self) -> StarryResult {
        Err(StarryError::InvalidInput)
    }

    fn stat(&self) -> StarryResult<Kstat> {
        Ok(Kstat {
            size: self.alloc.size as u64,
            ..Default::default()
        })
    }

    fn path(&self) -> Cow<'_, str> {
        Cow::Borrowed("/dev/dma_heap_buffer")
    }

    /// The buffer is read-write: `librockchip_mpp` gates `mmap` `PROT_WRITE` on
    /// `fcntl(fd, F_GETFL) & O_RDWR`, and it writes the stream and table buffers
    /// through the mapping, so the dma-buf fd must report read-write access.
    fn open_flags(&self) -> u32 {
        O_RDWR
    }

    fn device_mmap(&self, _offset: u64, _length: u64) -> StarryResult<DeviceMmap> {
        // Retain the allocation for the lifetime of the mapping so the pages are
        // not freed if userspace closes the fd while it is still mapped.
        let retainer: Arc<dyn Any + Send + Sync> = self.alloc.clone();
        Ok(DeviceMmap::Physical(self.phys_range(), Some(retainer)))
    }

    fn ioctl(
        &self,
        current: &crate::task::UserTaskRef,
        cmd: u32,
        arg: usize,
    ) -> StarryResult<usize> {
        // `CoherentArray` already provides uncached/coherent access, so Linux
        // `DMA_BUF_IOCTL_SYNC` validates flags and returns without cache ops.
        match cmd {
            DMA_BUF_IOCTL_SYNC => {
                let flags = UserConstPtr::<u64>::from(arg).read(current)?;
                validate_and_sync_dmabuf(flags, self.alloc.size, None)?;
                Ok(0)
            }
            DMA_BUF_SET_NAME_A | DMA_BUF_SET_NAME_B => self.name.set(current, arg),
            _ => Err(StarryError::NotATty),
        }
    }
}

#[cfg(all(test, not(axtest)))]
mod tests {
    extern crate std;

    use core::{
        alloc::Layout,
        num::NonZeroUsize,
        ptr::NonNull,
        sync::atomic::{AtomicU64, AtomicUsize, Ordering},
    };

    use dma_api::{
        DeviceDma, DmaAllocHandle, DmaConstraints, DmaDirection, DmaError, DmaMapHandle, DmaOp,
    };

    use self::std::alloc::{alloc_zeroed, dealloc};
    use super::*;

    #[test]
    fn dmabuf_set_name_matches_both_abi_widths_and_commits_only_terminated_names() {
        assert_eq!(DMA_BUF_SET_NAME_A, 0x4004_6201);
        assert_eq!(DMA_BUF_SET_NAME_B, 0x4008_6201);
        let name = Arc::new(DmaBufName::new());
        let dup = name.clone();
        assert!(name.0.lock().is_none());
        assert_eq!(dup.set_with(|i| Ok(b"frame\0"[i])).unwrap(), 0);
        assert_eq!(&name.0.lock().unwrap()[..6], b"frame\0");
        assert_eq!(name.set_with(|i| Ok([0][i])).unwrap(), 0);
        assert_eq!(*dup.0.lock(), Some([0; 32]));
        let mut limit = [0xff; 32];
        limit[31] = 0;
        assert_eq!(dup.set_with(|i| Ok(limit[i])).unwrap(), 0);
        assert_eq!(*name.0.lock(), Some(limit));
        assert!(matches!(
            name.set_with(|i| Ok([b'x'; 32][i])),
            Err(StarryError::InvalidInput)
        ));
        assert!(matches!(
            dup.set_with(|i| b"bad".get(i).copied().ok_or(StarryError::BadAddress)),
            Err(StarryError::BadAddress)
        ));
        assert_eq!(*name.0.lock(), Some(limit));
    }

    struct TestDma;

    static TEST_DMA: TestDma = TestDma;
    static ALLOC_MASK: AtomicU64 = AtomicU64::new(0);
    static RELEASES: AtomicUsize = AtomicUsize::new(0);
    static CLEANED: AtomicUsize = AtomicUsize::new(0);
    static INVALIDATED: AtomicUsize = AtomicUsize::new(0);
    static FRAME_RELEASES: AtomicUsize = AtomicUsize::new(0);

    impl DmaOp for TestDma {
        fn page_size(&self) -> usize {
            PAGE_SIZE_4K
        }

        /// # Safety
        /// The caller supplies a nonempty layout for a test allocation.
        unsafe fn alloc_contiguous(
            &self,
            constraints: DmaConstraints,
            layout: Layout,
        ) -> Option<DmaAllocHandle> {
            assert_eq!(constraints.addr_mask, DMA_BUF_MASK);
            assert_eq!(layout.align(), PAGE_SIZE_4K);
            // SAFETY: the DMA API passed a non-zero, validated layout.
            let ptr = NonNull::new(unsafe { alloc_zeroed(layout) })?;
            // SAFETY: both aliases refer to the same live allocation. The
            // synthetic DMA address is never dereferenced by a device.
            Some(unsafe { DmaAllocHandle::new(ptr, ptr, 0x4000_u64.into(), layout) })
        }

        /// # Safety
        /// The handle must come from alloc_contiguous on this test backend.
        unsafe fn dealloc_contiguous(&self, handle: DmaAllocHandle) {
            FRAME_RELEASES.fetch_add(1, Ordering::SeqCst);
            // SAFETY: the final owner returns the original pointer and layout once.
            unsafe { dealloc(handle.as_ptr().as_ptr(), handle.layout()) };
        }

        fn flush(&self, _addr: NonNull<u8>, size: usize) {
            CLEANED.fetch_add(size, Ordering::SeqCst);
        }

        fn invalidate(&self, _addr: NonNull<u8>, size: usize) {
            INVALIDATED.fetch_add(size, Ordering::SeqCst);
        }

        /// # Safety
        /// Caller must ensure `layout` has non-zero size.
        unsafe fn alloc_coherent(
            &self,
            constraints: DmaConstraints,
            layout: Layout,
        ) -> Option<DmaAllocHandle> {
            ALLOC_MASK.store(constraints.addr_mask, Ordering::SeqCst);
            // SAFETY: `layout` has non-zero size per test configuration.
            let ptr = NonNull::new(unsafe { alloc_zeroed(layout) })?;
            // SAFETY: `ptr` is non-null and points to `layout`-sized zeroed memory.
            Some(unsafe { DmaAllocHandle::new(ptr, ptr, 0x2000_u64.into(), layout) })
        }

        /// # Safety
        /// `handle` must be an allocation returned by `alloc_coherent`.
        unsafe fn dealloc_coherent(&self, handle: DmaAllocHandle) -> Result<(), DmaError> {
            RELEASES.fetch_add(1, Ordering::SeqCst);
            // SAFETY: `handle` was allocated with `alloc_zeroed(layout)` and is freed with matching layout.
            unsafe { dealloc(handle.as_ptr().as_ptr(), handle.layout()) };
            Ok(())
        }

        /// # Safety
        /// Test stub implementation.
        unsafe fn map_streaming(
            &self,
            _constraints: DmaConstraints,
            _addr: NonNull<u8>,
            _size: NonZeroUsize,
            _direction: DmaDirection,
        ) -> Result<DmaMapHandle, DmaError> {
            Err(DmaError::NoMemory)
        }

        /// # Safety
        /// Test stub implementation.
        unsafe fn unmap_streaming(&self, _handle: DmaMapHandle) {}
    }

    #[cfg(feature = "vdpu383")]
    #[test]
    fn vdpu_frame_transfers_full_pages_and_keeps_mapped_memory_alive() {
        let device = DeviceDma::new(
            dma_api::DmaDeviceInfo::new(
                dma_api::DmaDomainId::Direct,
                dma_api::DmaCoherency::NonCoherent,
                dma_api::DmaConstraints::new(DMA_BUF_MASK),
            ),
            &TEST_DMA,
        );
        for len in [0, usize::MAX, u32::MAX as usize] {
            assert!(VdpuFrame::alloc_with_device(len, &device).is_err());
        }
        let file = VdpuFrame::alloc_with_device(PAGE_SIZE_4K + 1, &device).unwrap();
        let size = 2 * PAGE_SIZE_4K;
        let DeviceMmap::PhysicalCached(range, Some(owner)) = file.device_mmap(0, 1).unwrap() else {
            panic!("frame must use a cached mapping with an owner");
        };
        assert_eq!(range.start.as_usize(), 0x4000);
        assert_eq!(range.size(), size);
        for flags in [0, 4, 9, u64::MAX] {
            assert!(file.sync(flags).is_err());
        }
        assert_eq!(CLEANED.load(Ordering::SeqCst), size);
        assert_eq!(INVALIDATED.load(Ordering::SeqCst), 0);
        for access in [1, 2, 3] {
            file.sync(access).unwrap();
            file.sync(access | 4).unwrap();
            assert_eq!(INVALIDATED.load(Ordering::SeqCst), access as usize * size);
            assert_eq!(CLEANED.load(Ordering::SeqCst), access as usize * size);
        }
        drop(file);
        assert_eq!(FRAME_RELEASES.load(Ordering::SeqCst), 0);
        drop(owner);
        assert_eq!(FRAME_RELEASES.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn dma_buf_preserves_dma32_size_address_and_arc_lifetime() {
        RELEASES.store(0, Ordering::SeqCst);
        ALLOC_MASK.store(0, Ordering::SeqCst);
        let device = DeviceDma::new(
            dma_api::DmaDeviceInfo::new(
                dma_api::DmaDomainId::Direct,
                dma_api::DmaCoherency::NonCoherent,
                dma_api::DmaConstraints::new(DMA_BUF_MASK),
            ),
            &TEST_DMA,
        );
        let file = DmaBufFile::alloc_with_device(1, &device).unwrap();

        assert_eq!(file.alloc.size, PAGE_SIZE_4K);
        assert_eq!(file.phys_base(), 0x2000);
        assert_eq!(ALLOC_MASK.load(Ordering::SeqCst), DMA_BUF_MASK);
        assert_eq!(file.seek(ax_io::SeekFrom::Start(0)).unwrap(), 0);
        assert_eq!(
            file.seek(ax_io::SeekFrom::End(0)).unwrap(),
            PAGE_SIZE_4K as u64
        );
        assert!(file.seek(ax_io::SeekFrom::Current(0)).is_err());

        let mmap_owner = file.alloc.clone();
        drop(file);
        assert_eq!(RELEASES.load(Ordering::SeqCst), 0);
        drop(mmap_owner);
        assert_eq!(RELEASES.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn unified_dmabuf_resolver_distinguishes_coherent_and_cached_exporters() {
        struct LocalTestDma {
            cleaned: AtomicUsize,
            invalidated: AtomicUsize,
        }
        impl DmaOp for LocalTestDma {
            fn page_size(&self) -> usize {
                PAGE_SIZE_4K
            }
            unsafe fn alloc_contiguous(
                &self,
                _constraints: DmaConstraints,
                layout: Layout,
            ) -> Option<DmaAllocHandle> {
                let ptr = NonNull::new(unsafe { alloc_zeroed(layout) })?;
                Some(unsafe { DmaAllocHandle::new(ptr, ptr, 0x4000_u64.into(), layout) })
            }
            unsafe fn dealloc_contiguous(&self, handle: DmaAllocHandle) {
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
                layout: Layout,
            ) -> Option<DmaAllocHandle> {
                let ptr = NonNull::new(unsafe { alloc_zeroed(layout) })?;
                Some(unsafe { DmaAllocHandle::new(ptr, ptr, 0x2000_u64.into(), layout) })
            }
            unsafe fn dealloc_coherent(&self, handle: DmaAllocHandle) -> Result<(), DmaError> {
                unsafe { dealloc(handle.as_ptr().as_ptr(), handle.layout()) };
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

        let local_dma = Box::leak(Box::new(LocalTestDma {
            cleaned: AtomicUsize::new(0),
            invalidated: AtomicUsize::new(0),
        }));
        let device = DeviceDma::new(
            dma_api::DmaDeviceInfo::new(
                dma_api::DmaDomainId::Direct,
                dma_api::DmaCoherency::NonCoherent,
                dma_api::DmaConstraints::new(DMA_BUF_MASK),
            ),
            local_dma,
        );

        let heap: Arc<dyn FileLike> =
            Arc::new(DmaBufFile::alloc_with_device(PAGE_SIZE_4K, &device).unwrap());
        let resolved_heap = file_as_contiguous_dmabuf(heap).expect("DmaBufFile must resolve");
        assert_eq!(resolved_heap.dma_phys_base(), 0x2000);
        assert_eq!(resolved_heap.dma_size(), PAGE_SIZE_4K);
        assert!(resolved_heap.dma_cpu_base().is_some());
        assert_eq!(resolved_heap.dma_coherency(), DmaCoherencyKind::Coherent);
        assert!(resolved_heap.dma_sync_ops().is_none());

        #[cfg(feature = "vdpu383")]
        {
            let frame: Arc<dyn FileLike> =
                Arc::new(VdpuFrame::alloc_with_device(PAGE_SIZE_4K, &device).unwrap());
            let resolved_frame = file_as_contiguous_dmabuf(frame).expect("VdpuFrame must resolve");
            assert_eq!(resolved_frame.dma_phys_base(), 0x4000);
            assert_eq!(resolved_frame.dma_size(), PAGE_SIZE_4K);
            assert!(resolved_frame.dma_cpu_base().is_some());
            assert_eq!(resolved_frame.dma_coherency(), DmaCoherencyKind::Cached);
            let ops = resolved_frame
                .dma_sync_ops()
                .expect("VdpuFrame must expose cache sync ops");
            ops.sync_for_cpu(0, PAGE_SIZE_4K);
            ops.sync_for_device(0, PAGE_SIZE_4K);
            assert_eq!(local_dma.invalidated.load(Ordering::SeqCst), PAGE_SIZE_4K);
            // Initial zero-fill clean + explicit sync_for_device.
            assert_eq!(local_dma.cleaned.load(Ordering::SeqCst), 2 * PAGE_SIZE_4K);
        }

        // Flag validator rejects invalid bits and empty direction masks.
        for bad in [0, DMA_BUF_SYNC_END, 1 << 3, u64::MAX] {
            assert!(validate_and_sync_dmabuf(bad, PAGE_SIZE_4K, None).is_err());
        }
        for good in [
            DMA_BUF_SYNC_READ,
            DMA_BUF_SYNC_WRITE,
            DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE,
            DMA_BUF_SYNC_READ | DMA_BUF_SYNC_END,
            DMA_BUF_SYNC_WRITE | DMA_BUF_SYNC_END,
            DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE | DMA_BUF_SYNC_END,
        ] {
            assert!(validate_and_sync_dmabuf(good, PAGE_SIZE_4K, None).is_ok());
        }
    }
}
