//! Cacheable, page-exclusive VDPU output exposed through the cache-aware
//! [`ContiguousDmaBuf`] interface so RGA2 and NPU PRIME imports execute proper
//! cache maintenance while coherent-only legacy importers (`resolve_contiguous_dmabuf`)
//! continue rejecting it.

use alloc::{borrow::Cow, sync::Arc};
use core::any::Any;

use ax_memory_addr::{PAGE_SIZE_4K, PhysAddr, PhysAddrRange};
use axpoll::{IoEvents, Pollable, SharedRegistrationSink};
use dma_api::{ContiguousArray, DmaDirection};
use linux_raw_sys::general::O_RDWR;

use super::{
    ContiguousArraySync, ContiguousDmaBuf, DMA_BUF_IOCTL_SYNC, DMA_BUF_MASK, DMA_BUF_SET_NAME_A,
    DMA_BUF_SET_NAME_B, DmaBufName, DmaCacheSync, DmaCoherencyKind, FileLike, Kstat, dma_buf_seek,
    dma32_device, validate_and_sync_dmabuf,
};
use crate::{StarryError, StarryResult, mm::UserConstPtr, pseudofs::DeviceMmap, task::UserTaskRef};

/// Contiguous DMA32 pages with normal cacheable kernel and userspace mappings.
/// Each mmap pins the allocation independently of the fd and queued VDPU jobs.
pub(crate) struct VdpuFrame {
    name: DmaBufName,
    pages: Arc<ContiguousArray<u8>>,
}

impl VdpuFrame {
    pub(crate) fn alloc(len: usize) -> StarryResult<Self> {
        Self::alloc_with_device(len, &dma32_device())
    }

    pub(super) fn alloc_with_device(len: usize, device: &dma_api::DeviceDma) -> StarryResult<Self> {
        let size = len
            .checked_next_multiple_of(PAGE_SIZE_4K)
            .filter(|&size| size != 0 && size as u64 <= DMA_BUF_MASK)
            .ok_or(StarryError::InvalidInput)?;
        let pages = device
            .contiguous_array_zero_with_align::<u8>(size, PAGE_SIZE_4K, DmaDirection::Bidirectional)
            .map_err(|_| StarryError::NoMemory)?;
        // Clean even the initial zero fill. A later dirty eviction must never
        // overwrite pixels produced by the first DMA on a recycled page.
        pages.prepare_for_device(0..size);
        Ok(Self {
            name: DmaBufName::new(),
            pages: Arc::new(pages),
        })
    }

    pub(crate) fn phys_range(&self) -> PhysAddrRange {
        PhysAddrRange::from_start_size(
            PhysAddr::from(self.pages.dma_addr().as_u64() as usize),
            self.pages.len(),
        )
    }

    // SYNC transfers cache ownership only. As with Linux dma-buf, userspace
    // waits for decode completion and keeps the frame until END. No cache
    // lines are shared with other allocations, including the padded tail.
    pub(super) fn sync(&self, flags: u64) -> StarryResult<()> {
        let sync_ops = ContiguousArraySync(self.pages.clone());
        validate_and_sync_dmabuf(flags, self.pages.len(), Some(&sync_ops))
    }
}

impl ContiguousDmaBuf for VdpuFrame {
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

impl Pollable for VdpuFrame {
    fn poll(&self) -> IoEvents {
        IoEvents::IN | IoEvents::OUT
    }

    /// # Safety
    /// Call in task context. Readiness never changes and no sink is retained.
    unsafe fn register_shared(&self, _sink: &mut dyn SharedRegistrationSink, _events: IoEvents) {}
}

impl FileLike for VdpuFrame {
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
        Cow::Borrowed("/dev/dma_heap/vdpu383-frame")
    }

    fn open_flags(&self) -> u32 {
        O_RDWR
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
                self.sync(UserConstPtr::<u64>::from(arg).read(current)?)?;
                Ok(0)
            }
            DMA_BUF_SET_NAME_A | DMA_BUF_SET_NAME_B => self.name.set(current, arg),
            _ => Err(StarryError::NotATty),
        }
    }
}
