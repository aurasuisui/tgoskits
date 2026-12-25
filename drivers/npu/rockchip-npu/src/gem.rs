use alloc::{collections::btree_map::BTreeMap, sync::Arc};
use core::{
    any::Any,
    sync::atomic::{AtomicUsize, Ordering},
};

use dma_api::{ContiguousArray, DeviceDma, DmaDirection};

use crate::{
    RknpuError,
    ioctrl::{RknpuMemCreate, RknpuMemSync},
};

pub const RKNPU_MEM_CACHEABLE: u32 = 1 << 1;
pub const RKNPU_MEM_WRITE_COMBINE: u32 = 1 << 2;
pub const RKNPU_MEM_SYNC_TO_DEVICE: u32 = 1 << 0;
pub const RKNPU_MEM_SYNC_FROM_DEVICE: u32 = 1 << 1;
const RKNPU_MEM_SYNC_DIR_MASK: u32 = RKNPU_MEM_SYNC_TO_DEVICE | RKNPU_MEM_SYNC_FROM_DEVICE;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemCachePolicy {
    NonCacheable,
    Cacheable,
    WriteCombine,
}

impl GemCachePolicy {
    fn from_flags(flags: u32) -> Self {
        if flags & RKNPU_MEM_CACHEABLE != 0 {
            Self::Cacheable
        } else if flags & RKNPU_MEM_WRITE_COMBINE != 0 {
            Self::WriteCombine
        } else {
            Self::NonCacheable
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GemBufferInfo {
    pub obj_addr: usize,
    pub dma_addr: u64,
    pub size: usize,
    pub flags: u32,
    pub cache_policy: GemCachePolicy,
}

// These are resource policy limits, not RK3588 hardware limits. Charge full
// pages, and leave room for other users of the shared contiguous DMA allocator.
// magic_detect event FP16 graph requests a 75,366,400-byte contiguous buffer.
const MAX_ALLOCATION_BYTES: usize = 128 * 1024 * 1024;
const MAX_OWNER_BYTES: usize = 256 * 1024 * 1024;
const MAX_OWNER_OBJECTS: usize = 1024;
const MAX_DEVICE_BYTES: usize = 512 * 1024 * 1024;
const MAX_DEVICE_OBJECTS: usize = 4096;

/// Allocation account for one open file description. Share this account across
/// dup/fork; create a new account for each independent open. Outstanding GEM
/// backing retains the account even after its file or handle has been closed.
/// Imported buffers retain their exporter's allocation account unchanged.
pub struct GemOwner {
    usage: Arc<GemUsage>,
}

impl Default for GemOwner {
    fn default() -> Self {
        Self {
            usage: Arc::new(GemUsage::new(MAX_OWNER_BYTES, MAX_OWNER_OBJECTS)),
        }
    }
}

struct GemUsage {
    bytes: AtomicUsize,
    objects: AtomicUsize,
    max_bytes: usize,
    max_objects: usize,
}

impl GemUsage {
    fn new(max_bytes: usize, max_objects: usize) -> Self {
        Self {
            bytes: AtomicUsize::new(0),
            objects: AtomicUsize::new(0),
            max_bytes,
            max_objects,
        }
    }

    fn reserve(self: &Arc<Self>, bytes: usize) -> Result<GemCharge, RknpuError> {
        // These atomics only account resources; Arc and the pool's exclusive
        // borrow publish buffers. Reserve each independent limit before DMA
        // allocation. A partial reservation is conservative and rolls back on
        // failure; it can never admit usage beyond either limit.
        self.objects
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                used.checked_add(1).filter(|next| *next <= self.max_objects)
            })
            .map_err(|_| RknpuError::OutOfMemory)?;
        if self
            .bytes
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                used.checked_add(bytes)
                    .filter(|next| *next <= self.max_bytes)
            })
            .is_err()
        {
            self.objects.fetch_sub(1, Ordering::Relaxed);
            return Err(RknpuError::OutOfMemory);
        }
        Ok(GemCharge {
            usage: self.clone(),
            bytes,
        })
    }
}

struct GemCharge {
    usage: Arc<GemUsage>,
    bytes: usize,
}

impl Drop for GemCharge {
    fn drop(&mut self) {
        self.usage.bytes.fetch_sub(self.bytes, Ordering::Relaxed);
        self.usage.objects.fetch_sub(1, Ordering::Relaxed);
    }
}

struct OwnedGem {
    // Declaration order matters: release the DMA allocation before making its
    // quota available again. Mappings and PRIME exports retain this entire
    // object, so removing a handle cannot hide still-pinned DMA memory.
    data: ContiguousArray<u8>,
    _owner_charge: GemCharge,
    _device_charge: GemCharge,
}

impl core::ops::Deref for OwnedGem {
    type Target = ContiguousArray<u8>;

    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

/// Cache-maintenance hooks for a cacheable (non-coherent) externally imported
/// DMA buffer (such as a `VdpuFrame`, exported NPU GEM, or cached V4L2 buffer).
///
/// Implementations must retain the underlying DMA allocation for their own
/// lifetime so [`GemSyncOp::execute`] can run outside the [`GemPool`] lock even
/// if the handle or exporting fd is closed concurrently.
pub trait ImportedSyncOps: Send + Sync {
    fn prepare_for_device(&self, offset: usize, len: usize);
    fn complete_for_cpu(&self, offset: usize, len: usize);
}

impl ImportedSyncOps for OwnedGem {
    fn prepare_for_device(&self, offset: usize, len: usize) {
        let end = offset.saturating_add(len).min(self.data.bytes_len());
        if offset < end {
            self.data.prepare_for_device(offset..end);
        }
    }

    fn complete_for_cpu(&self, offset: usize, len: usize) {
        let end = offset.saturating_add(len).min(self.data.bytes_len());
        if offset < end {
            self.data.complete_for_cpu(offset..end);
        }
    }
}

/// An externally-owned buffer imported by dma-buf fd (e.g. from `/dev/dma_heap`,
/// `VdpuFrame`, exported NPU GEM, or V4L2 DMA-BUF). The NPU runs IOMMU-bypassed,
/// so `dma_addr` is the device-reachable physical base; `obj_addr` is the
/// exporter's kernel CPU virtual base (for `mmap` / `MEM_SYNC`). `retainer`
/// keeps the exporting allocation alive for as long as this handle exists.
/// `sync_ops` is `Some` for cacheable exporters and `None` for DMA-coherent ones.
struct ImportedBuffer {
    obj_addr: usize,
    dma_addr: u64,
    size: usize,
    flags: u32,
    retainer: Arc<dyn Any + Send + Sync>,
    sync_ops: Option<Arc<dyn ImportedSyncOps>>,
}

/// A GEM handle's backing: either allocated by this pool, or imported by fd.
///
/// Owned allocations live behind an `Arc` so a live mapping (card1 `mmap` /
/// PRIME export) can pin them past a `destroy`, avoiding a use-after-free.
enum GemBuffer {
    Owned { data: Arc<OwnedGem>, flags: u32 },
    Imported(ImportedBuffer),
}

impl GemBuffer {
    fn cpu_range(&self) -> (u64, usize) {
        match self {
            GemBuffer::Owned { data, .. } => (data.as_ptr().as_ptr() as u64, data.bytes_len()),
            GemBuffer::Imported(buffer) => (buffer.obj_addr as u64, buffer.size),
        }
    }
}

enum SyncBacking {
    Owned(Arc<OwnedGem>),
    Imported(Arc<dyn ImportedSyncOps>),
}

struct GemSyncTarget {
    backing: SyncBacking,
    offset: usize,
    size: usize,
    flags: u32,
}

/// A validated cache-maintenance operation pinned to its underlying GEM backing.
///
/// Created while briefly holding the [`GemPool`] lock via [`GemPool::prepare_sync`]
/// or [`GemPool::prepare_sync_handle`], then executed outside that lock via
/// [`GemSyncOp::execute`]. Retaining the [`Arc`] keeps the backing DMA pages and
/// resource charges alive if a concurrent [`GemPool::destroy`] removes the handle
/// before cache maintenance completes.
#[must_use = "prepared GEM cache maintenance does not run until execute() is called"]
pub struct GemSyncOp {
    target: Option<GemSyncTarget>,
}

impl GemSyncOp {
    const fn noop() -> Self {
        Self { target: None }
    }

    /// Executes the prepared cache maintenance outside the [`GemPool`] lock.
    ///
    /// Owned buffers with `NonCacheable` or `WriteCombine` flags are still
    /// synchronized because `ContiguousArray` allocates from normal cached
    /// linear RAM and StarryOS currently maps `PhysicalResolvedPageCapped`
    /// without `MappingFlags::UNCACHED`; skipping maintenance would risk stale
    /// DMA data on non-coherent hardware such as RK3576. Imported buffers
    /// backed by a cacheable exporter (e.g. `VdpuFrame`, exported NPU GEM, or
    /// cached V4L2 buffer) carry `sync_ops` and execute the same maintenance;
    /// coherent dma-heap imports (`sync_ops: None`) remain validated no-ops.
    pub fn execute(self) {
        let Some(target) = self.target else {
            return;
        };
        if target.flags & RKNPU_MEM_SYNC_TO_DEVICE != 0 {
            match &target.backing {
                SyncBacking::Owned(data) => {
                    data.prepare_for_device(target.offset, target.size);
                }
                SyncBacking::Imported(ops) => {
                    ops.prepare_for_device(target.offset, target.size);
                }
            }
        }
        if target.flags & RKNPU_MEM_SYNC_FROM_DEVICE != 0 {
            match &target.backing {
                SyncBacking::Owned(data) => {
                    data.complete_for_cpu(target.offset, target.size);
                }
                SyncBacking::Imported(ops) => {
                    ops.complete_for_cpu(target.offset, target.size);
                }
            }
        }
    }
}

fn validate_sync_range(
    base: u64,
    buf_len: usize,
    args: &RknpuMemSync,
) -> Result<(usize, usize), RknpuError> {
    let end = base
        .checked_add(buf_len as u64)
        .ok_or(RknpuError::InvalidHandle)?;
    if args.obj_addr < base || args.obj_addr >= end {
        return Err(RknpuError::InvalidHandle);
    }
    let base_offset = args.obj_addr - base;
    let offset = args
        .offset
        .checked_add(base_offset)
        .and_then(|value| usize::try_from(value).ok())
        .ok_or(RknpuError::InvalidParameter)?;
    let requested_size = usize::try_from(args.size).map_err(|_| RknpuError::InvalidParameter)?;
    let size = if requested_size == 0 {
        buf_len.saturating_sub(offset)
    } else {
        requested_size
    };
    if offset > buf_len || size > buf_len.saturating_sub(offset) {
        return Err(RknpuError::InvalidParameter);
    }
    Ok((offset, size))
}

fn prepare_sync_buffer(buffer: &GemBuffer, args: &RknpuMemSync) -> Result<GemSyncOp, RknpuError> {
    let (base, buf_len) = buffer.cpu_range();
    let (offset, size) = validate_sync_range(base, buf_len, args)?;
    let dir_flags = args.flags & RKNPU_MEM_SYNC_DIR_MASK;
    if dir_flags == 0 || size == 0 {
        return Ok(GemSyncOp::noop());
    }
    match buffer {
        GemBuffer::Owned { data, .. } => Ok(GemSyncOp {
            target: Some(GemSyncTarget {
                backing: SyncBacking::Owned(data.clone()),
                offset,
                size,
                flags: dir_flags,
            }),
        }),
        GemBuffer::Imported(imported) => match &imported.sync_ops {
            Some(ops) => Ok(GemSyncOp {
                target: Some(GemSyncTarget {
                    backing: SyncBacking::Imported(ops.clone()),
                    offset,
                    size,
                    flags: dir_flags,
                }),
            }),
            None => Ok(GemSyncOp::noop()),
        },
    }
}

pub struct GemPool {
    dma: DeviceDma,
    pool: BTreeMap<u32, GemBuffer>,
    /// Secondary index keyed by `(cpu_base_addr, handle)` storing buffer length
    /// so address-based sync lookup avoids scanning the entire GEM pool.
    cpu_ranges: BTreeMap<(u64, u32), usize>,
    max_buffer_size: usize,
    handle_counter: u32,
    usage: Arc<GemUsage>,
}

impl GemPool {
    pub fn new(dma: DeviceDma) -> Self {
        GemPool {
            dma,
            pool: BTreeMap::new(),
            cpu_ranges: BTreeMap::new(),
            max_buffer_size: 0,
            handle_counter: 1,
            usage: Arc::new(GemUsage::new(MAX_DEVICE_BYTES, MAX_DEVICE_OBJECTS)),
        }
    }

    fn insert_buffer(&mut self, handle: u32, buffer: GemBuffer) {
        let (base, size) = buffer.cpu_range();
        let mut recompute_max = false;
        if let Some(old) = self.pool.insert(handle, buffer) {
            let (old_base, old_size) = old.cpu_range();
            self.cpu_ranges.remove(&(old_base, handle));
            if old_size == self.max_buffer_size {
                recompute_max = true;
            }
        }
        self.cpu_ranges.insert((base, handle), size);
        if recompute_max {
            self.max_buffer_size = self.cpu_ranges.values().copied().max().unwrap_or(0);
        } else {
            self.max_buffer_size = self.max_buffer_size.max(size);
        }
    }

    fn next_handle(&mut self) -> u32 {
        for _ in 0..=u32::MAX {
            let handle = self.handle_counter;
            self.handle_counter = handle.wrapping_add(1);
            if handle != 0 && !self.pool.contains_key(&handle) {
                return handle;
            }
        }
        // Unreachable without 2^32 - 1 live handles; keep signature infallible
        // while `insert_buffer` maintains `cpu_ranges` consistency on overwrite.
        let handle = self.handle_counter.max(1);
        self.handle_counter = handle.wrapping_add(1);
        handle
    }

    /// Allocate page-rounded DMA backing charged to the file and device until
    /// the last handle, mapping, or PRIME retainer drops. Zero/overflowing sizes
    /// are invalid; allocation and quota exhaustion return `OutOfMemory`.
    pub fn create(
        &mut self,
        owner: &GemOwner,
        args: &mut RknpuMemCreate,
    ) -> Result<(), RknpuError> {
        let requested_size =
            usize::try_from(args.size).map_err(|_| RknpuError::InvalidParameter)?;
        // Owned GEMs are exposed through mmap as device mappings. Allocate and
        // zero the complete final page so that mmap never publishes bytes past
        // the initialized DMA backing. Imported buffers keep their exact size
        // and are capped to complete pages by the mmap path.
        let allocation_size = page_align_size(requested_size, self.dma.page_size())?;
        if allocation_size == 0 {
            return Err(RknpuError::InvalidParameter);
        }
        if allocation_size > MAX_ALLOCATION_BYTES {
            return Err(RknpuError::OutOfMemory);
        }
        let owner_charge = owner.usage.reserve(allocation_size)?;
        let device_charge = self.usage.reserve(allocation_size)?;
        let data = self
            .dma
            .contiguous_array_zero_with_align::<u8>(
                allocation_size,
                0x1000,
                DmaDirection::Bidirectional,
            )
            .map_err(|error| match error {
                dma_api::DmaError::NoMemory => RknpuError::OutOfMemory,
                _ => RknpuError::DmaError,
            })?;

        let handle = self.next_handle();

        args.handle = handle;
        args.sram_size = data.len() as _;
        args.dma_addr = data.dma_addr().as_u64();
        args.obj_addr = data.as_ptr().as_ptr() as _;
        self.insert_buffer(
            args.handle,
            GemBuffer::Owned {
                data: Arc::new(OwnedGem {
                    data,
                    _owner_charge: owner_charge,
                    _device_charge: device_charge,
                }),
                flags: args.flags,
            },
        );
        Ok(())
    }

    /// Allocates an owned GEM buffer via [`Self::create`] and returns a
    /// lock-free [`GemSyncOp`] that cleans the initial zero-fill to DRAM once
    /// the caller drops the [`GemPool`] lock.
    pub fn create_and_prepare_init_sync(
        &mut self,
        owner: &GemOwner,
        args: &mut RknpuMemCreate,
    ) -> Result<GemSyncOp, RknpuError> {
        self.create(owner, args)?;
        let init_args = RknpuMemSync {
            flags: RKNPU_MEM_SYNC_TO_DEVICE,
            reserved: 0,
            obj_addr: args.obj_addr,
            offset: 0,
            size: args.sram_size,
        };
        self.prepare_sync_handle(args.handle, &init_args)
    }

    /// Register an externally-owned, physically-contiguous buffer (imported by
    /// dma-buf fd) as a GEM handle, so the existing `MemMap`/`mmap`/submit
    /// resolution chain (all of which funnel through [`Self::get_buffer_info`])
    /// works for it. `retainer` is held until the handle is destroyed, keeping
    /// the exporter's pages alive. Returns the new handle.
    pub fn import(
        &mut self,
        dma_addr: u64,
        obj_addr: usize,
        size: usize,
        flags: u32,
        retainer: Arc<dyn Any + Send + Sync>,
    ) -> u32 {
        self.import_with_sync(dma_addr, obj_addr, size, flags, retainer, None)
    }

    /// Register an externally-owned, physically-contiguous buffer with optional
    /// cache-maintenance hooks for cacheable exporters (`VdpuFrame`, exported
    /// NPU GEM, cached V4L2 buffers).
    pub fn import_with_sync(
        &mut self,
        dma_addr: u64,
        obj_addr: usize,
        size: usize,
        flags: u32,
        retainer: Arc<dyn Any + Send + Sync>,
        sync_ops: Option<Arc<dyn ImportedSyncOps>>,
    ) -> u32 {
        let handle = self.next_handle();
        self.insert_buffer(
            handle,
            GemBuffer::Imported(ImportedBuffer {
                obj_addr,
                dma_addr,
                size,
                flags,
                retainer,
                sync_ops,
            }),
        );
        handle
    }

    pub fn get_buffer_info(&self, handle: u32) -> Option<GemBufferInfo> {
        self.pool.get(&handle).map(|buffer| match buffer {
            GemBuffer::Owned { data, flags } => GemBufferInfo {
                obj_addr: data.as_ptr().as_ptr() as usize,
                dma_addr: data.dma_addr().as_u64(),
                size: data.len(),
                flags: *flags,
                cache_policy: GemCachePolicy::from_flags(*flags),
            },
            GemBuffer::Imported(buffer) => GemBufferInfo {
                obj_addr: buffer.obj_addr,
                dma_addr: buffer.dma_addr,
                size: buffer.size,
                flags: buffer.flags,
                cache_policy: GemCachePolicy::from_flags(buffer.flags),
            },
        })
    }

    /// A lifetime retainer for the buffer backing `handle`. Cloning the returned
    /// `Arc` keeps the physical pages alive independent of the pool, so a mapping
    /// (card1 `mmap` / PRIME export) can outlive a `destroy` without dangling.
    pub fn buffer_retainer(&self, handle: u32) -> Option<Arc<dyn Any + Send + Sync>> {
        self.pool.get(&handle).map(|buffer| match buffer {
            GemBuffer::Owned { data, .. } => data.clone() as Arc<dyn Any + Send + Sync>,
            GemBuffer::Imported(buffer) => buffer.retainer.clone(),
        })
    }

    /// Returns cache-maintenance hooks for `handle` when its backing memory is
    /// cacheable (`Owned` GEMs and cacheable `Imported` buffers), or `None` for
    /// DMA-coherent imports or unknown handles.
    pub fn buffer_sync_ops(&self, handle: u32) -> Option<Arc<dyn ImportedSyncOps>> {
        self.pool.get(&handle).and_then(|buffer| match buffer {
            GemBuffer::Owned { data, .. } => Some(data.clone() as Arc<dyn ImportedSyncOps>),
            GemBuffer::Imported(buffer) => buffer.sync_ops.clone(),
        })
    }

    /// Get the physical address and size of the memory object.
    pub fn get_phys_addr_and_size(&self, handle: u32) -> Option<(u64, usize)> {
        self.get_buffer_info(handle)
            .map(|info| (info.dma_addr, info.size))
    }

    /// Get the CPU-visible virtual address and size of the memory object.
    pub fn get_obj_addr_and_size(&self, handle: u32) -> Option<(usize, usize)> {
        self.get_buffer_info(handle)
            .map(|info| (info.obj_addr, info.size))
    }

    /// Validates and prepares a cache-maintenance operation for a known GEM
    /// handle in O(log N) time so the caller can release the pool lock before
    /// executing [`GemSyncOp::execute`].
    pub fn prepare_sync_handle(
        &self,
        handle: u32,
        args: &RknpuMemSync,
    ) -> Result<GemSyncOp, RknpuError> {
        let buffer = self.pool.get(&handle).ok_or(RknpuError::InvalidHandle)?;
        prepare_sync_buffer(buffer, args)
    }

    /// Validates and prepares a cache-maintenance operation by CPU address
    /// using the secondary range index so the caller can release the pool lock
    /// before executing [`GemSyncOp::execute`].
    pub fn prepare_sync(&self, args: &RknpuMemSync) -> Result<GemSyncOp, RknpuError> {
        if self.max_buffer_size == 0 {
            return Err(RknpuError::InvalidHandle);
        }
        let mut range_err = None;
        for (&(base, handle), &size) in self.cpu_ranges.range(..=(args.obj_addr, u32::MAX)).rev() {
            let address_offset = args.obj_addr - base;
            if address_offset >= self.max_buffer_size as u64 {
                break;
            }
            if base.checked_add(size as u64).is_none() || address_offset >= size as u64 {
                continue;
            }
            let Some(buffer) = self.pool.get(&handle) else {
                continue;
            };
            match prepare_sync_buffer(buffer, args) {
                Ok(op) => return Ok(op),
                Err(RknpuError::InvalidParameter) => {
                    range_err = Some(RknpuError::InvalidParameter);
                }
                Err(_) => {}
            }
        }
        Err(range_err.unwrap_or(RknpuError::InvalidHandle))
    }

    pub fn sync(&mut self, args: &mut RknpuMemSync) -> Result<(), RknpuError> {
        self.prepare_sync(args)?.execute();
        Ok(())
    }

    pub fn destroy(&mut self, handle: u32) {
        if let Some(old) = self.pool.remove(&handle) {
            let (old_base, old_size) = old.cpu_range();
            self.cpu_ranges.remove(&(old_base, handle));
            if old_size == self.max_buffer_size {
                self.max_buffer_size = self.cpu_ranges.values().copied().max().unwrap_or(0);
            }
        }
    }

    pub fn comfirm_write_all(&mut self) -> Result<(), RknpuError> {
        for buffer in self.pool.values_mut() {
            match buffer {
                GemBuffer::Owned { data, .. } => data.prepare_for_device(0, data.bytes_len()),
                GemBuffer::Imported(buf) => {
                    if let Some(ops) = &buf.sync_ops {
                        ops.prepare_for_device(0, buf.size);
                    }
                }
            }
        }
        Ok(())
    }

    pub fn prepare_read_all(&mut self) -> Result<(), RknpuError> {
        for buffer in self.pool.values_mut() {
            match buffer {
                GemBuffer::Owned { data, .. } => data.complete_for_cpu(0, data.bytes_len()),
                GemBuffer::Imported(buf) => {
                    if let Some(ops) = &buf.sync_ops {
                        ops.complete_for_cpu(0, buf.size);
                    }
                }
            }
        }
        Ok(())
    }
}

fn page_align_size(size: usize, page_size: usize) -> Result<usize, RknpuError> {
    if page_size == 0 || !page_size.is_power_of_two() {
        return Err(RknpuError::InvalidParameter);
    }
    size.checked_add(page_size - 1)
        .map(|size| size & !(page_size - 1))
        .ok_or(RknpuError::InvalidParameter)
}

#[cfg(test)]
mod tests {
    use core::{
        alloc::Layout,
        num::NonZeroUsize,
        ptr::NonNull,
        sync::atomic::{AtomicBool, Ordering},
    };

    use dma_api::{DmaAllocHandle, DmaConstraints, DmaError, DmaMapHandle, DmaOp};

    use super::*;

    /// A device-DMA backend that must never allocate. The imported-buffer path
    /// stores a caller-supplied retainer and never touches the allocator, so any
    /// call here means the code under test regressed into allocating — a loud
    /// failure is exactly what we want.
    struct NoAllocOp;

    impl DmaOp for NoAllocOp {
        fn page_size(&self) -> usize {
            4096
        }
        unsafe fn alloc_contiguous(&self, _: DmaConstraints, _: Layout) -> Option<DmaAllocHandle> {
            panic!("imported-buffer path must not allocate")
        }
        unsafe fn dealloc_contiguous(&self, _: DmaAllocHandle) {
            panic!("imported-buffer path must not deallocate")
        }
        unsafe fn alloc_coherent(&self, _: DmaConstraints, _: Layout) -> Option<DmaAllocHandle> {
            panic!("imported-buffer path must not allocate")
        }
        unsafe fn dealloc_coherent(&self, _: DmaAllocHandle) -> Result<(), DmaError> {
            panic!("imported-buffer path must not deallocate")
        }
        unsafe fn map_streaming(
            &self,
            _: DmaConstraints,
            _: NonNull<u8>,
            _: NonZeroUsize,
            _: DmaDirection,
        ) -> Result<DmaMapHandle, DmaError> {
            panic!("imported-buffer path must not map streaming")
        }
        unsafe fn unmap_streaming(&self, _: DmaMapHandle) {
            panic!("imported-buffer path must not unmap streaming")
        }
    }

    fn import_only_pool() -> GemPool {
        static OP: NoAllocOp = NoAllocOp;
        GemPool::new(DeviceDma::new(
            dma_api::DmaDeviceInfo::new(
                dma_api::DmaDomainId::Direct,
                dma_api::DmaCoherency::NonCoherent,
                dma_api::DmaConstraints::new(u32::MAX as u64),
            ),
            &OP,
        ))
    }

    /// A retainer whose drop is observable, standing in for an exporter's backing
    /// allocation (e.g. a `/dev/dma_heap` buffer shared into the NPU).
    struct DropSpy(Arc<AtomicBool>);

    impl Drop for DropSpy {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    #[test]
    fn imported_retainer_pins_backing_until_last_drop() {
        let mut pool = import_only_pool();
        let freed = Arc::new(AtomicBool::new(false));
        let retainer: Arc<dyn Any + Send + Sync> = Arc::new(DropSpy(freed.clone()));

        let handle = pool.import(0x4000_0000, 0xffff_0000, 0x1000, 0, retainer);

        // A mapping (card1 mmap / PRIME export) clones the retainer as its anchor.
        let anchor = pool
            .buffer_retainer(handle)
            .expect("imported handle must expose a retainer");

        // Destroying the handle drops the pool's reference, but the live anchor
        // must keep the exporter's backing alive — this is the use-after-free guard.
        pool.destroy(handle);
        assert!(
            !freed.load(Ordering::SeqCst),
            "backing freed while a mapping anchor is still live (use-after-free)"
        );
        assert!(
            pool.buffer_retainer(handle).is_none(),
            "a destroyed handle must no longer resolve"
        );

        // The backing is freed only once the last reference (the anchor) is gone.
        drop(anchor);
        assert!(
            freed.load(Ordering::SeqCst),
            "backing not freed after the last retainer dropped"
        );
    }

    #[test]
    fn imported_buffer_info_roundtrips() {
        let mut pool = import_only_pool();
        let retainer: Arc<dyn Any + Send + Sync> = Arc::new(());
        let handle = pool.import(0x8000_0000, 0x1234_0000, 0x2000, 0, retainer);

        let info = pool
            .get_buffer_info(handle)
            .expect("imported handle resolves");
        assert_eq!(info.dma_addr, 0x8000_0000);
        assert_eq!(info.obj_addr, 0x1234_0000);
        assert_eq!(info.size, 0x2000);
    }

    #[test]
    fn owned_gem_backing_is_page_aligned_before_mmap_export() {
        assert_eq!(page_align_size(0x1000, 0x1000), Ok(0x1000));
        assert_eq!(page_align_size(0x1001, 0x1000), Ok(0x2000));
        assert_eq!(page_align_size(0, 0x1000), Ok(0));
        assert_eq!(
            page_align_size(usize::MAX, 0x1000),
            Err(RknpuError::InvalidParameter)
        );
        assert_eq!(
            page_align_size(0x1001, 0),
            Err(RknpuError::InvalidParameter)
        );
    }

    #[test]
    fn buffer_retainer_is_none_for_unknown_handle() {
        let pool = import_only_pool();
        assert!(pool.buffer_retainer(0xdead_beef).is_none());
    }
    #[derive(Default)]
    struct AllocOp {
        live_bytes: AtomicUsize,
        calls: AtomicUsize,
        fail: AtomicBool,
    }

    impl DmaOp for AllocOp {
        fn page_size(&self) -> usize {
            4096
        }

        unsafe fn alloc_contiguous(
            &self,
            _: DmaConstraints,
            layout: Layout,
        ) -> Option<DmaAllocHandle> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            if self.fail.load(Ordering::Relaxed) {
                return None;
            }
            // SAFETY: layout comes from DeviceDma; this backend owns the new
            // allocation until the matching dealloc_contiguous call. There is
            // no hardware; the CPU allocation is also the test DMA address.
            let ptr = NonNull::new(unsafe { alloc::alloc::alloc_zeroed(layout) })?;
            self.live_bytes.fetch_add(layout.size(), Ordering::Relaxed);
            Some(unsafe { DmaAllocHandle::new(ptr, ptr, (ptr.as_ptr() as u64).into(), layout) })
        }

        unsafe fn dealloc_contiguous(&self, handle: DmaAllocHandle) {
            // SAFETY: DeviceDma returns the unique handle produced above,
            // with the same pointer and layout and no remaining buffer users.
            unsafe { alloc::alloc::dealloc(handle.allocation_ptr().as_ptr(), handle.layout()) };
            self.live_bytes.fetch_sub(handle.size(), Ordering::Relaxed);
        }

        unsafe fn alloc_coherent(&self, _: DmaConstraints, _: Layout) -> Option<DmaAllocHandle> {
            panic!("test DMA device is coherent")
        }
        unsafe fn dealloc_coherent(&self, _: DmaAllocHandle) -> Result<(), DmaError> {
            panic!("test DMA device is coherent")
        }
        unsafe fn map_streaming(
            &self,
            _: DmaConstraints,
            _: NonNull<u8>,
            _: NonZeroUsize,
            _: DmaDirection,
        ) -> Result<DmaMapHandle, DmaError> {
            panic!("GEM uses contiguous allocations")
        }
        unsafe fn unmap_streaming(&self, _: DmaMapHandle) {
            panic!("GEM uses contiguous allocations")
        }
    }

    fn allocation_pool(bytes: usize, objects: usize) -> (GemPool, &'static AllocOp) {
        let op = alloc::boxed::Box::leak(alloc::boxed::Box::new(AllocOp::default()));
        let mut pool = GemPool::new(DeviceDma::new(
            dma_api::DmaDeviceInfo::new(
                dma_api::DmaDomainId::Direct,
                dma_api::DmaCoherency::Coherent,
                DmaConstraints::new(u64::MAX),
            ),
            op,
        ));
        pool.usage = Arc::new(GemUsage::new(bytes, objects));
        (pool, op)
    }

    fn owner(bytes: usize, objects: usize) -> GemOwner {
        GemOwner {
            usage: Arc::new(GemUsage::new(bytes, objects)),
        }
    }

    fn create(pool: &mut GemPool, owner: &GemOwner, size: usize) -> Result<u32, RknpuError> {
        let mut args = RknpuMemCreate {
            size: size as u64,
            ..Default::default()
        };
        pool.create(owner, &mut args)?;
        Ok(args.handle)
    }

    #[test]
    fn allocation_limits_reject_before_dma_and_recover_after_release() {
        let (mut pool, op) = allocation_pool(4 * 4096, 16);
        let first = owner(2 * 4096, 16);
        let second = owner(2 * 4096, 16);
        for size in [0, usize::MAX] {
            assert_eq!(
                create(&mut pool, &first, size),
                Err(RknpuError::InvalidParameter)
            );
        }
        assert_eq!(
            create(&mut pool, &first, MAX_ALLOCATION_BYTES + 1),
            Err(RknpuError::OutOfMemory)
        );
        assert_eq!(op.calls.load(Ordering::Relaxed), 0);
        // A byte past the page boundary consumes the whole second page.
        let a = create(&mut pool, &first, 4097).unwrap();
        let calls = op.calls.load(Ordering::Relaxed);
        assert_eq!(create(&mut pool, &first, 1), Err(RknpuError::OutOfMemory));
        assert_eq!(op.calls.load(Ordering::Relaxed), calls);
        assert_eq!(op.live_bytes.load(Ordering::Relaxed), 8192);
        create(&mut pool, &second, 8192).unwrap();
        let third = owner(8192, 16);
        assert_eq!(create(&mut pool, &third, 1), Err(RknpuError::OutOfMemory));
        assert_eq!(op.calls.load(Ordering::Relaxed), calls + 1);
        assert_eq!(op.live_bytes.load(Ordering::Relaxed), 16384);
        pool.destroy(a);
        pool.destroy(a); // Repeated destroy must not return quota twice.
        let recovered = create(&mut pool, &third, 8192).unwrap();
        pool.destroy(recovered);
        create(&mut pool, &first, 8192).unwrap();
        drop(pool);
        assert_eq!(op.live_bytes.load(Ordering::Relaxed), 0);
        // A failed DMA allocation must return both owner and device quota.
        let (mut pool, op) = allocation_pool(8192, 1);
        op.fail.store(true, Ordering::Relaxed);
        assert_eq!(
            create(&mut pool, &first, 8192),
            Err(RknpuError::OutOfMemory)
        );
        op.fail.store(false, Ordering::Relaxed);
        create(&mut pool, &first, 8192).unwrap();
        drop(pool);
        assert_eq!(op.live_bytes.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn object_limits_remain_charged_through_export_and_import() {
        let (mut pool, op) = allocation_pool(16 * 4096, 2);
        let first = owner(16 * 4096, 1);
        let second = owner(16 * 4096, 1);
        let a = create(&mut pool, &first, 1).unwrap();
        let info = pool.get_buffer_info(a).unwrap();
        let anchor = pool.buffer_retainer(a).unwrap();
        let imported = pool.import(info.dma_addr, info.obj_addr, info.size, 0, anchor.clone());
        pool.destroy(a);
        assert_eq!(create(&mut pool, &first, 1), Err(RknpuError::OutOfMemory));
        let b = create(&mut pool, &second, 1).unwrap();
        let third = owner(16 * 4096, 1);
        assert_eq!(create(&mut pool, &third, 1), Err(RknpuError::OutOfMemory));
        assert_eq!(op.calls.load(Ordering::Relaxed), 2);
        drop(anchor);
        assert_eq!(create(&mut pool, &first, 1), Err(RknpuError::OutOfMemory));
        pool.destroy(imported);
        assert_eq!(op.live_bytes.load(Ordering::Relaxed), 4096);
        create(&mut pool, &first, 1).unwrap();
        let anchor = pool.buffer_retainer(b).unwrap();
        drop(second);
        drop(pool);
        assert_eq!(op.live_bytes.load(Ordering::Relaxed), 4096);
        drop(anchor);
        assert_eq!(op.live_bytes.load(Ordering::Relaxed), 0);
    }

    #[derive(Default)]
    struct SyncSpyOp {
        live_bytes: AtomicUsize,
        dealloc_calls: AtomicUsize,
        flush_calls: AtomicUsize,
        invalidate_calls: AtomicUsize,
        last_flush_addr: AtomicUsize,
        last_flush_size: AtomicUsize,
        last_invalidate_addr: AtomicUsize,
        last_invalidate_size: AtomicUsize,
        order_log: AtomicUsize,
    }

    impl DmaOp for SyncSpyOp {
        fn page_size(&self) -> usize {
            4096
        }

        unsafe fn alloc_contiguous(
            &self,
            _: DmaConstraints,
            layout: Layout,
        ) -> Option<DmaAllocHandle> {
            let ptr = NonNull::new(unsafe { alloc::alloc::alloc_zeroed(layout) })?;
            self.live_bytes.fetch_add(layout.size(), Ordering::SeqCst);
            Some(unsafe { DmaAllocHandle::new(ptr, ptr, (ptr.as_ptr() as u64).into(), layout) })
        }

        unsafe fn dealloc_contiguous(&self, handle: DmaAllocHandle) {
            unsafe { alloc::alloc::dealloc(handle.allocation_ptr().as_ptr(), handle.layout()) };
            self.live_bytes.fetch_sub(handle.size(), Ordering::SeqCst);
            self.dealloc_calls.fetch_add(1, Ordering::SeqCst);
        }

        unsafe fn alloc_coherent(&self, _: DmaConstraints, _: Layout) -> Option<DmaAllocHandle> {
            panic!("GEM uses contiguous allocations")
        }

        unsafe fn dealloc_coherent(&self, _: DmaAllocHandle) -> Result<(), DmaError> {
            panic!("GEM uses contiguous allocations")
        }

        unsafe fn map_streaming(
            &self,
            _: DmaConstraints,
            _: NonNull<u8>,
            _: NonZeroUsize,
            _: DmaDirection,
        ) -> Result<DmaMapHandle, DmaError> {
            panic!("GEM uses contiguous allocations")
        }

        unsafe fn unmap_streaming(&self, _: DmaMapHandle) {
            panic!("GEM uses contiguous allocations")
        }

        fn flush(&self, addr: NonNull<u8>, size: usize) {
            self.flush_calls.fetch_add(1, Ordering::SeqCst);
            self.last_flush_addr
                .store(addr.as_ptr() as usize, Ordering::SeqCst);
            self.last_flush_size.store(size, Ordering::SeqCst);
            self.order_log
                .try_update(Ordering::SeqCst, Ordering::SeqCst, |v| Some(v * 10 + 1))
                .unwrap();
        }

        fn invalidate(&self, addr: NonNull<u8>, size: usize) {
            self.invalidate_calls.fetch_add(1, Ordering::SeqCst);
            self.last_invalidate_addr
                .store(addr.as_ptr() as usize, Ordering::SeqCst);
            self.last_invalidate_size.store(size, Ordering::SeqCst);
            self.order_log
                .try_update(Ordering::SeqCst, Ordering::SeqCst, |v| Some(v * 10 + 2))
                .unwrap();
        }
    }

    fn noncoherent_sync_pool(bytes: usize, objects: usize) -> (GemPool, &'static SyncSpyOp) {
        let op = alloc::boxed::Box::leak(alloc::boxed::Box::new(SyncSpyOp::default()));
        let mut pool = GemPool::new(DeviceDma::new(
            dma_api::DmaDeviceInfo::new(
                dma_api::DmaDomainId::Direct,
                dma_api::DmaCoherency::NonCoherent,
                DmaConstraints::new(u64::MAX),
            ),
            op,
        ));
        pool.usage = Arc::new(GemUsage::new(bytes, objects));
        (pool, op)
    }

    #[test]
    fn prepare_sync_and_handle_cover_cache_policies_and_directions() {
        let (mut pool, op) = noncoherent_sync_pool(64 * 4096, 16);
        let owner = owner(64 * 4096, 16);

        // NonCacheable, Cacheable, and WriteCombine owned buffers must all stay
        // synchronized because ContiguousArray is normal cached RAM and card1
        // maps PhysicalResolvedPageCapped without MappingFlags::UNCACHED.
        for (idx, flags) in [0, RKNPU_MEM_CACHEABLE, RKNPU_MEM_WRITE_COMBINE]
            .into_iter()
            .enumerate()
        {
            let mut create_args = RknpuMemCreate {
                flags,
                size: 8192,
                ..Default::default()
            };
            pool.create(&owner, &mut create_args).unwrap();
            let info = pool.get_buffer_info(create_args.handle).unwrap();
            assert_eq!(create_args.sram_size as usize, info.size);
            assert_eq!(create_args.obj_addr as usize, info.obj_addr);
            let base = create_args.obj_addr;

            // Interior obj_addr + non-zero offset + explicit size via handle.
            let sync_to_dev = RknpuMemSync {
                flags: RKNPU_MEM_SYNC_TO_DEVICE,
                reserved: 0,
                obj_addr: base + 128,
                offset: 64,
                size: 512,
            };
            pool.prepare_sync_handle(create_args.handle, &sync_to_dev)
                .unwrap()
                .execute();
            assert_eq!(op.flush_calls.load(Ordering::SeqCst), idx + 1);
            assert_eq!(
                op.last_flush_addr.load(Ordering::SeqCst),
                (base + 192) as usize
            );
            assert_eq!(op.last_flush_size.load(Ordering::SeqCst), 512);

            // size == 0 synchronizes the remainder from offset to end via address index.
            let sync_from_dev = RknpuMemSync {
                flags: RKNPU_MEM_SYNC_FROM_DEVICE,
                reserved: 0,
                obj_addr: base,
                offset: 1024,
                size: 0,
            };
            pool.prepare_sync(&sync_from_dev).unwrap().execute();
            assert_eq!(op.invalidate_calls.load(Ordering::SeqCst), idx + 1);
            assert_eq!(
                op.last_invalidate_addr.load(Ordering::SeqCst),
                (base + 1024) as usize
            );
            assert_eq!(op.last_invalidate_size.load(Ordering::SeqCst), 8192 - 1024);
        }

        // Combined TO_DEVICE | FROM_DEVICE preserves flush-then-invalidate order.
        let mut both_buf = RknpuMemCreate {
            size: 4096,
            ..Default::default()
        };
        pool.create(&owner, &mut both_buf).unwrap();
        op.order_log.store(0, Ordering::SeqCst);
        let both_sync = RknpuMemSync {
            flags: RKNPU_MEM_SYNC_TO_DEVICE | RKNPU_MEM_SYNC_FROM_DEVICE,
            reserved: 0,
            obj_addr: both_buf.obj_addr,
            offset: 0,
            size: 256,
        };
        pool.prepare_sync_handle(both_buf.handle, &both_sync)
            .unwrap()
            .execute();
        assert_eq!(op.order_log.load(Ordering::SeqCst), 12);

        // Neither direction bit and exact-end 0-byte tail are validated no-ops.
        let flush_before = op.flush_calls.load(Ordering::SeqCst);
        let inv_before = op.invalidate_calls.load(Ordering::SeqCst);
        for noop_sync in [
            RknpuMemSync {
                flags: 0,
                reserved: 0,
                obj_addr: both_buf.obj_addr,
                offset: 0,
                size: 4096,
            },
            RknpuMemSync {
                flags: RKNPU_MEM_SYNC_TO_DEVICE | RKNPU_MEM_SYNC_FROM_DEVICE,
                reserved: 0,
                obj_addr: both_buf.obj_addr + 4095,
                offset: 1,
                size: 0,
            },
        ] {
            pool.prepare_sync_handle(both_buf.handle, &noop_sync)
                .unwrap()
                .execute();
        }
        assert_eq!(op.flush_calls.load(Ordering::SeqCst), flush_before);
        assert_eq!(op.invalidate_calls.load(Ordering::SeqCst), inv_before);
    }

    #[test]
    fn prepare_sync_rejects_out_of_bounds_overflow_and_mismatched_handle() {
        let (mut pool, _op) = noncoherent_sync_pool(32 * 4096, 8);
        let owner = owner(32 * 4096, 8);

        let mut a = RknpuMemCreate {
            size: 4096,
            ..Default::default()
        };
        let mut b = RknpuMemCreate {
            size: 4096,
            ..Default::default()
        };
        pool.create(&owner, &mut a).unwrap();
        pool.create(&owner, &mut b).unwrap();

        // Unknown handle and handle/address mismatch must fail with InvalidHandle.
        let args_a = RknpuMemSync {
            flags: RKNPU_MEM_SYNC_TO_DEVICE,
            reserved: 0,
            obj_addr: a.obj_addr,
            offset: 0,
            size: 64,
        };
        assert_eq!(
            pool.prepare_sync_handle(0xdead_beef, &args_a).err(),
            Some(RknpuError::InvalidHandle)
        );
        assert_eq!(
            pool.prepare_sync_handle(b.handle, &args_a).err(),
            Some(RknpuError::InvalidHandle)
        );

        // One byte past end of buffer is not owned by the handle.
        let past_end_addr = RknpuMemSync {
            flags: RKNPU_MEM_SYNC_TO_DEVICE,
            reserved: 0,
            obj_addr: a.obj_addr + 4096,
            offset: 0,
            size: 0,
        };
        assert_eq!(
            pool.prepare_sync_handle(a.handle, &past_end_addr).err(),
            Some(RknpuError::InvalidHandle)
        );

        // Out-of-bounds offset, size, and u64 overflow fail with InvalidParameter.
        for bad in [
            RknpuMemSync {
                flags: RKNPU_MEM_SYNC_TO_DEVICE,
                reserved: 0,
                obj_addr: a.obj_addr,
                offset: 4097,
                size: 0,
            },
            RknpuMemSync {
                flags: RKNPU_MEM_SYNC_TO_DEVICE,
                reserved: 0,
                obj_addr: a.obj_addr,
                offset: 4000,
                size: 97,
            },
            RknpuMemSync {
                flags: RKNPU_MEM_SYNC_TO_DEVICE,
                reserved: 0,
                obj_addr: a.obj_addr + 1,
                offset: u64::MAX,
                size: 1,
            },
            RknpuMemSync {
                flags: RKNPU_MEM_SYNC_TO_DEVICE,
                reserved: 0,
                obj_addr: a.obj_addr,
                offset: 0,
                size: u64::MAX,
            },
        ] {
            assert_eq!(
                pool.prepare_sync_handle(a.handle, &bad).err(),
                Some(RknpuError::InvalidParameter)
            );
            assert_eq!(
                pool.prepare_sync(&bad).err(),
                Some(RknpuError::InvalidParameter)
            );
        }
    }

    #[test]
    fn prepare_sync_imported_is_validated_noop_and_survives_duplicate_destroy() {
        let (mut pool, op) = noncoherent_sync_pool(16 * 4096, 8);
        let retainer: Arc<dyn Any + Send + Sync> = Arc::new(());

        // Two distinct imported handles sharing the exact same CPU range.
        let h1 = pool.import(0x4000_0000, 0x2000_0000, 0x2000, 0, retainer.clone());
        let h2 = pool.import(0x4000_0000, 0x2000_0000, 0x2000, 0, retainer.clone());
        // A larger enclosing range plus an inner sub-range to test max_buffer_size pruning.
        let outer = pool.import(0x5000_0000, 0x3000_0000, 0x8000, 0, retainer.clone());
        let inner = pool.import(0x5000_2000, 0x3000_2000, 0x1000, 0, retainer);

        let valid = RknpuMemSync {
            flags: RKNPU_MEM_SYNC_TO_DEVICE | RKNPU_MEM_SYNC_FROM_DEVICE,
            reserved: 0,
            obj_addr: 0x2000_0100,
            offset: 0x100,
            size: 0x200,
        };
        pool.prepare_sync_handle(h1, &valid).unwrap().execute();
        pool.prepare_sync(&valid).unwrap().execute();
        assert_eq!(op.flush_calls.load(Ordering::SeqCst), 0);
        assert_eq!(op.invalidate_calls.load(Ordering::SeqCst), 0);

        // Out-of-bounds sync on an imported buffer is still rejected.
        let oob = RknpuMemSync {
            flags: RKNPU_MEM_SYNC_TO_DEVICE,
            reserved: 0,
            obj_addr: 0x2000_1000,
            offset: 0x1000,
            size: 1,
        };
        assert_eq!(
            pool.prepare_sync_handle(h1, &oob).err(),
            Some(RknpuError::InvalidParameter)
        );
        assert_eq!(
            pool.prepare_sync(&oob).err(),
            Some(RknpuError::InvalidParameter)
        );

        // Destroying one duplicate handle must leave the surviving handle resolvable.
        pool.destroy(h1);
        assert_eq!(
            pool.prepare_sync_handle(h1, &valid).err(),
            Some(RknpuError::InvalidHandle)
        );
        pool.prepare_sync_handle(h2, &valid).unwrap().execute();
        pool.prepare_sync(&valid).unwrap().execute();

        // Address past `inner` still resolves to enclosing `outer` before `outer` is destroyed.
        let outer_tail = RknpuMemSync {
            flags: RKNPU_MEM_SYNC_TO_DEVICE,
            reserved: 0,
            obj_addr: 0x3000_4000,
            offset: 0,
            size: 0x100,
        };
        pool.prepare_sync(&outer_tail).unwrap().execute();
        pool.destroy(outer);
        assert_eq!(
            pool.prepare_sync(&outer_tail).err(),
            Some(RknpuError::InvalidHandle)
        );
        assert_eq!(pool.max_buffer_size, 0x2000);
        pool.destroy(inner);
        pool.destroy(h2);
        assert_eq!(pool.max_buffer_size, 0);
        assert_eq!(
            pool.prepare_sync(&valid).err(),
            Some(RknpuError::InvalidHandle)
        );
    }

    #[test]
    fn prepared_sync_op_pins_owned_backing_across_destroy() {
        let (mut pool, op) = noncoherent_sync_pool(4096, 1);
        let owner = owner(4096, 1);
        let mut args = RknpuMemCreate {
            size: 4096,
            ..Default::default()
        };
        pool.create(&owner, &mut args).unwrap();
        let sync_args = RknpuMemSync {
            flags: RKNPU_MEM_SYNC_TO_DEVICE,
            reserved: 0,
            obj_addr: args.obj_addr,
            offset: 0,
            size: 4096,
        };

        // Prepare sync while holding the pool, then destroy the handle before executing.
        let sync_op = pool.prepare_sync_handle(args.handle, &sync_args).unwrap();
        pool.destroy(args.handle);
        assert!(pool.get_buffer_info(args.handle).is_none());
        assert_eq!(op.live_bytes.load(Ordering::SeqCst), 4096);
        assert_eq!(op.dealloc_calls.load(Ordering::SeqCst), 0);
        // Quota stays charged while the in-flight sync retains the backing Arc.
        let mut second = RknpuMemCreate {
            size: 4096,
            ..Default::default()
        };
        assert_eq!(
            pool.create(&owner, &mut second),
            Err(RknpuError::OutOfMemory)
        );

        sync_op.execute();
        assert_eq!(op.flush_calls.load(Ordering::SeqCst), 1);
        assert_eq!(op.dealloc_calls.load(Ordering::SeqCst), 1);
        assert_eq!(op.live_bytes.load(Ordering::SeqCst), 0);
        // Quota is immediately available once the in-flight sync drops.
        pool.create(&owner, &mut second).unwrap();
    }

    #[test]
    fn prepare_sync_resolves_enclosing_and_same_base_overlapping_ranges() {
        let (mut pool, _op) = noncoherent_sync_pool(16 * 4096, 8);
        let retainer: Arc<dyn Any + Send + Sync> = Arc::new(());

        // Case A: enclosing outer buffer + smaller inner sub-range.
        let outer = pool.import(0x5000_0000, 0x3000_0000, 0x8000, 0, retainer.clone());
        let _inner = pool.import(0x5000_2000, 0x3000_2000, 0x1000, 0, retainer.clone());
        let span_exceeds_inner = RknpuMemSync {
            flags: RKNPU_MEM_SYNC_TO_DEVICE,
            reserved: 0,
            obj_addr: 0x3000_2000,
            offset: 0,
            size: 0x2000,
        };
        // Explicit handle on outer succeeds; address lookup must match outer too.
        pool.prepare_sync_handle(outer, &span_exceeds_inner)
            .unwrap()
            .execute();
        pool.prepare_sync(&span_exceeds_inner).unwrap().execute();

        // Zero-length remainder with offset past inner but inside outer must match outer.
        let offset_exceeds_inner = RknpuMemSync {
            flags: RKNPU_MEM_SYNC_TO_DEVICE,
            reserved: 0,
            obj_addr: 0x3000_2000,
            offset: 0x1001,
            size: 0,
        };
        pool.prepare_sync_handle(outer, &offset_exceeds_inner)
            .unwrap()
            .execute();
        pool.prepare_sync(&offset_exceeds_inner).unwrap().execute();

        // Span exceeding both inner and outer must still return InvalidParameter (not InvalidHandle).
        let exceeds_both = RknpuMemSync {
            flags: RKNPU_MEM_SYNC_TO_DEVICE,
            reserved: 0,
            obj_addr: 0x3000_2000,
            offset: 0,
            size: 0x7000,
        };
        assert_eq!(
            pool.prepare_sync(&exceeds_both).err(),
            Some(RknpuError::InvalidParameter)
        );

        // Case B: same base address with a smaller handle imported later (higher handle ID).
        let full = pool.import(0x4000_0000, 0x2000_0000, 0x4000, 0, retainer.clone());
        let _head = pool.import(0x4000_0000, 0x2000_0000, 0x1000, 0, retainer);
        let full_span = RknpuMemSync {
            flags: RKNPU_MEM_SYNC_TO_DEVICE,
            reserved: 0,
            obj_addr: 0x2000_0000,
            offset: 0,
            size: 0x2000,
        };
        pool.prepare_sync_handle(full, &full_span)
            .unwrap()
            .execute();
        pool.prepare_sync(&full_span).unwrap().execute();
    }

    #[test]
    fn next_handle_wraparound_skips_zero_and_live_handles_and_overwrite_recomputes_max() {
        let (mut pool, _op) = noncoherent_sync_pool(16 * 4096, 8);
        let retainer: Arc<dyn Any + Send + Sync> = Arc::new(());

        let first = pool.import(0x1000_0000, 0x1000_0000, 0x8000, 0, retainer.clone());
        assert_eq!(first, 1);
        pool.handle_counter = u32::MAX;
        let max_h = pool.import(0x2000_0000, 0x2000_0000, 0x2000, 0, retainer.clone());
        assert_eq!(max_h, u32::MAX);
        // Next handle must skip reserved handle 0 and occupied handle 1.
        let wrapped = pool.import(0x3000_0000, 0x3000_0000, 0x1000, 0, retainer.clone());
        assert_eq!(wrapped, 2);
        assert!(pool.get_buffer_info(first).is_some());

        // Direct insert_buffer overwrite of the max-sized entry must clean old cpu_ranges
        // and shrink max_buffer_size accurately.
        pool.insert_buffer(
            first,
            GemBuffer::Imported(ImportedBuffer {
                obj_addr: 0x4000_0000,
                dma_addr: 0x4000_0000,
                size: 0x1000,
                flags: 0,
                retainer,
                sync_ops: None,
            }),
        );
        assert_eq!(pool.max_buffer_size, 0x2000);
        let old_range = RknpuMemSync {
            flags: RKNPU_MEM_SYNC_TO_DEVICE,
            reserved: 0,
            obj_addr: 0x1000_0000,
            offset: 0,
            size: 0x100,
        };
        assert_eq!(
            pool.prepare_sync(&old_range).err(),
            Some(RknpuError::InvalidHandle)
        );
        let new_range = RknpuMemSync {
            flags: RKNPU_MEM_SYNC_TO_DEVICE,
            reserved: 0,
            obj_addr: 0x4000_0000,
            offset: 0,
            size: 0x100,
        };
        pool.prepare_sync(&new_range).unwrap().execute();
    }

    #[derive(Default)]
    struct MockImportedSync {
        to_device_calls: AtomicUsize,
        from_device_calls: AtomicUsize,
        last_offset: AtomicUsize,
        last_len: AtomicUsize,
        dropped: Arc<AtomicBool>,
    }

    impl ImportedSyncOps for MockImportedSync {
        fn prepare_for_device(&self, offset: usize, len: usize) {
            self.to_device_calls.fetch_add(1, Ordering::SeqCst);
            self.last_offset.store(offset, Ordering::SeqCst);
            self.last_len.store(len, Ordering::SeqCst);
        }

        fn complete_for_cpu(&self, offset: usize, len: usize) {
            self.from_device_calls.fetch_add(1, Ordering::SeqCst);
            self.last_offset.store(offset, Ordering::SeqCst);
            self.last_len.store(len, Ordering::SeqCst);
        }
    }

    impl Drop for MockImportedSync {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::SeqCst);
        }
    }

    #[test]
    fn cached_imported_buffer_executes_sync_outside_lock_and_pins_backing() {
        let (mut pool, _op) = noncoherent_sync_pool(16 * 4096, 8);
        let dropped = Arc::new(AtomicBool::new(false));
        let mock_sync = Arc::new(MockImportedSync {
            to_device_calls: AtomicUsize::new(0),
            from_device_calls: AtomicUsize::new(0),
            last_offset: AtomicUsize::new(0),
            last_len: AtomicUsize::new(0),
            dropped: dropped.clone(),
        });
        let handle = pool.import_with_sync(
            0x4000_0000,
            0x2000_0000,
            0x4000,
            RKNPU_MEM_CACHEABLE,
            mock_sync.clone(),
            Some(mock_sync.clone()),
        );
        assert!(pool.buffer_sync_ops(handle).is_some());

        let sync_args = RknpuMemSync {
            flags: RKNPU_MEM_SYNC_TO_DEVICE | RKNPU_MEM_SYNC_FROM_DEVICE,
            reserved: 0,
            obj_addr: 0x2000_0200,
            offset: 0x100,
            size: 0x400,
        };
        let prepared = pool.prepare_sync_handle(handle, &sync_args).unwrap();
        // Destroy handle before running execute(): sync_ops Arc keeps mock alive.
        pool.destroy(handle);
        assert!(!dropped.load(Ordering::SeqCst));
        drop(mock_sync);
        assert!(!dropped.load(Ordering::SeqCst));

        // Re-check via a second live handle that offsets/counts run accurately.
        let live_sync = Arc::new(MockImportedSync::default());
        let h2 = pool.import_with_sync(
            0x4100_0000,
            0x2100_0000,
            0x4000,
            RKNPU_MEM_CACHEABLE,
            live_sync.clone(),
            Some(live_sync.clone()),
        );
        let op2 = pool
            .prepare_sync(&RknpuMemSync {
                flags: RKNPU_MEM_SYNC_TO_DEVICE | RKNPU_MEM_SYNC_FROM_DEVICE,
                reserved: 0,
                obj_addr: 0x2100_0200,
                offset: 0x100,
                size: 0x400,
            })
            .unwrap();
        op2.execute();
        assert_eq!(live_sync.to_device_calls.load(Ordering::SeqCst), 1);
        assert_eq!(live_sync.from_device_calls.load(Ordering::SeqCst), 1);
        assert_eq!(live_sync.last_offset.load(Ordering::SeqCst), 0x300);
        assert_eq!(live_sync.last_len.load(Ordering::SeqCst), 0x400);
        pool.destroy(h2);

        // Execute and drop the first prepared op -> backing finally drops.
        prepared.execute();
        assert!(dropped.load(Ordering::SeqCst));
    }

    #[test]
    fn reimported_exported_gem_at_same_cpu_base_never_shadows_cache_sync() {
        // Regression test for P3 review §5: when an OwnedGem is exported via PRIME
        // and re-imported at the exact same cpu_base (higher handle ID), descending
        // handle scans in `cpu_ranges` hit the newer Imported entry first. Because
        // the re-imported entry carries the OwnedGem's sync_ops, both address-based
        // and handle-based MEM_SYNC perform real cache maintenance (zero silent skip).
        let (mut pool, op) = noncoherent_sync_pool(16 * 4096, 8);
        let owner = owner(16 * 4096, 8);
        let mut owned_args = RknpuMemCreate {
            flags: RKNPU_MEM_CACHEABLE,
            size: 8192,
            ..Default::default()
        };
        pool.create(&owner, &mut owned_args).unwrap();
        let info = pool.get_buffer_info(owned_args.handle).unwrap();
        let retainer = pool.buffer_retainer(owned_args.handle).unwrap();
        let sync_ops = pool
            .buffer_sync_ops(owned_args.handle)
            .expect("OwnedGem must export sync_ops");

        let reimported = pool.import_with_sync(
            info.dma_addr,
            info.obj_addr,
            info.size,
            info.flags,
            retainer,
            Some(sync_ops),
        );
        assert!(reimported > owned_args.handle);

        let flush_before = op.flush_calls.load(Ordering::SeqCst);
        let inv_before = op.invalidate_calls.load(Ordering::SeqCst);
        let sync_req = RknpuMemSync {
            flags: RKNPU_MEM_SYNC_TO_DEVICE | RKNPU_MEM_SYNC_FROM_DEVICE,
            reserved: 0,
            obj_addr: owned_args.obj_addr,
            offset: 256,
            size: 1024,
        };
        // Address scan hits `reimported` first — must STILL flush & invalidate!
        pool.prepare_sync(&sync_req).unwrap().execute();
        assert_eq!(op.flush_calls.load(Ordering::SeqCst), flush_before + 1);
        assert_eq!(op.invalidate_calls.load(Ordering::SeqCst), inv_before + 1);
        assert_eq!(
            op.last_flush_addr.load(Ordering::SeqCst),
            info.obj_addr + 256
        );
        assert_eq!(op.last_flush_size.load(Ordering::SeqCst), 1024);

        // Explicit handle sync on the re-imported handle also executes real cache ops.
        pool.prepare_sync_handle(reimported, &sync_req)
            .unwrap()
            .execute();
        assert_eq!(op.flush_calls.load(Ordering::SeqCst), flush_before + 2);
        assert_eq!(op.invalidate_calls.load(Ordering::SeqCst), inv_before + 2);

        // Even after destroying the original owned handle, the re-imported handle
        // retains the backing and continues executing real cache maintenance.
        pool.destroy(owned_args.handle);
        pool.prepare_sync_handle(reimported, &sync_req)
            .unwrap()
            .execute();
        assert_eq!(op.flush_calls.load(Ordering::SeqCst), flush_before + 3);
        assert_eq!(op.invalidate_calls.load(Ordering::SeqCst), inv_before + 3);
    }

    #[test]
    fn create_and_prepare_init_sync_cleans_zero_fill_outside_pool_lock() {
        let (mut pool, op) = noncoherent_sync_pool(16 * 4096, 8);
        let owner = owner(16 * 4096, 8);
        let mut args = RknpuMemCreate {
            flags: RKNPU_MEM_CACHEABLE,
            size: 5000,
            ..Default::default()
        };
        let init_sync = pool
            .create_and_prepare_init_sync(&owner, &mut args)
            .unwrap();
        // No flush runs while the pool is mutably borrowed.
        assert_eq!(op.flush_calls.load(Ordering::SeqCst), 0);
        init_sync.execute();
        assert_eq!(op.flush_calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            op.last_flush_addr.load(Ordering::SeqCst),
            args.obj_addr as usize
        );
        assert_eq!(op.last_flush_size.load(Ordering::SeqCst), 8192);
    }

    #[test]
    fn owned_gem_imported_sync_ops_clamps_overflow_and_oob_ranges() {
        let (mut pool, op) = noncoherent_sync_pool(8 * 4096, 4);
        let owner = owner(8 * 4096, 4);
        let mut args = RknpuMemCreate {
            flags: RKNPU_MEM_CACHEABLE,
            size: 4096,
            ..Default::default()
        };
        pool.create(&owner, &mut args).unwrap();
        let sync_ops = pool
            .buffer_sync_ops(args.handle)
            .expect("owned GEM must expose ImportedSyncOps");

        // Overflowing `offset + len` clamps cleanly to the buffer tail instead of wrapping/panicking.
        sync_ops.prepare_for_device(256, usize::MAX);
        assert_eq!(op.flush_calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            op.last_flush_addr.load(Ordering::SeqCst),
            args.obj_addr as usize + 256
        );
        assert_eq!(op.last_flush_size.load(Ordering::SeqCst), 4096 - 256);

        sync_ops.complete_for_cpu(512, usize::MAX);
        assert_eq!(op.invalidate_calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            op.last_invalidate_addr.load(Ordering::SeqCst),
            args.obj_addr as usize + 512
        );
        assert_eq!(op.last_invalidate_size.load(Ordering::SeqCst), 4096 - 512);

        // Out-of-bounds offset or zero length is a safe no-op.
        sync_ops.prepare_for_device(4096, 64);
        sync_ops.prepare_for_device(usize::MAX, 64);
        sync_ops.complete_for_cpu(4096, 64);
        sync_ops.complete_for_cpu(0, 0);
        assert_eq!(op.flush_calls.load(Ordering::SeqCst), 1);
        assert_eq!(op.invalidate_calls.load(Ordering::SeqCst), 1);
    }
}
