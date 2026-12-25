//! 内存分配策略——[`VbMemOps`]（对应 Linux 的 `struct vb2_mem_ops`）及其后端。

use alloc::{sync::Arc, vec::Vec};
use core::any::Any;

use crate::{V4l2Error, videobuffer::buf::MemPlane};

/// 内存分配策略：VbPool 通过它分配/释放缓冲平面，不依赖具体后端。
pub trait VbMemOps: Send + Sync {
    fn alloc(&self, sizes: &[u32]) -> Result<Vec<MemPlane>, V4l2Error>;
    fn release(&self, planes: &[MemPlane]);
    fn mmap(&self, plane: &MemPlane) -> Option<(Vec<usize>, Arc<dyn Any + Send + Sync>)>;

    /// Clean CPU caches for `[0..bytesused)` right after the producer commits a
    /// frame and before `DQBUF` exposes the buffer to non-coherent DMA consumers.
    fn prepare_for_device(&self, _plane: &MemPlane, _bytesused: usize) {}

    /// Whether this allocator supports `VIDIOC_EXPBUF` and `V4L2_MEMORY_DMABUF`.
    fn supports_dmabuf(&self) -> bool {
        false
    }

    /// Export an `MMAP`-allocated plane as a DMA-BUF file descriptor (`VIDIOC_EXPBUF`).
    fn export_dmabuf_fd(&self, _plane: &MemPlane, _flags: u32) -> Result<i32, V4l2Error> {
        Err(V4l2Error::NotSupported)
    }

    /// Attach an externally owned DMA-BUF fd (`V4L2_MEMORY_DMABUF`) with at least
    /// `min_size` bytes for capture into a `QBUF` slot.
    fn attach_dmabuf(&self, _fd: i32, _min_size: u32) -> Result<MemPlane, V4l2Error> {
        Err(V4l2Error::NotSupported)
    }

    /// Detach an externally attached DMA-BUF when dequeued, stopped, or freed.
    fn detach_dmabuf(&self, _plane: &MemPlane) {}
}
