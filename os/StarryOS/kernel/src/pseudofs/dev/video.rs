//! V4L2 视频设备 — 将 v4l2 与 StarryOS pseudofs 的 DeviceOps 桥接起来。
//!
//! 这是 `/dev/videoX` 的实现。它包装了一个 `ax_media::device::VideoDevice`，
//! 并处理 ioctl ABI：从用户空间指针读取 C 结构体、
//! 分发到 V4L2 ioctl 引擎，再写回结果。

use alloc::{borrow::Cow, sync::Arc, vec, vec::Vec};
use core::{any::Any, mem::MaybeUninit};

use ax_fs_ng::vfs::{FileBackend, FileFlags};
use ax_media::{
    IoctlCmd, V4l2Error, VideoDevice, VideoFile, VideoIoctl,
    interface::{
        buffer::Exportbuffer,
        ctrl::{ExtControl, ExtControls},
        event::Event,
    },
};
use ax_memory_addr::PhysAddr;
use axfs_ng_vfs::{NodeFlags, VfsError, VfsResult};
use axpoll::{ExclusiveRegistrationSink, IoEvents, Pollable, SharedRegistrationSink};
use axpoll_set::PollSet;
use linux_raw_sys::general::O_EXCL;
use starry_vm::VmError;

pub(crate) use super::video_allocator::V4l2DmaBufFile;
use crate::{
    StarryError, StarryResult,
    file::{File as KernelFile, FileLike, Kstat},
    mm::{vm_read_slice, vm_write_slice},
    pseudofs::{DeviceMmap, DeviceOps},
    task::{
        UserTaskRef,
        future::{block_on_user, poll_io},
    },
};

/// 将用户内存访问错误映射为 VFS 错误（经 StarryError 桥接）。
fn vm_to_vfs(e: VmError) -> VfsError {
    VfsError::from(StarryError::from(e))
}

/// V4L2 视频设备节点 — 将 `VideoDevice` 包装为 `DeviceOps`。
pub struct V4l2DevNode {
    inner: Arc<VideoDevice>,
    event_source: Option<Arc<ax_sync::Mutex<Vec<Event>>>>,
    poll_rx: Option<Arc<PollSet>>,
}

impl V4l2DevNode {
    fn new(device: VideoDevice, event_source: Option<Arc<ax_sync::Mutex<Vec<Event>>>>) -> Self {
        // 完成唤醒由驱动（vb2 队列）内建：构造时取一次 vb_poll_set，
        // 之后 register 无需设备锁。事件唤醒源同理（设备构造时内建）。
        let inner = Arc::new(device);
        let poll_rx = inner.vb_poll_set();
        Self {
            inner,
            event_source,
            poll_rx,
        }
    }

    /// 从输入（采集）设备创建设备节点。
    pub fn from_input(device: VideoDevice, event_source: Arc<ax_sync::Mutex<Vec<Event>>>) -> Self {
        Self::new(device, Some(event_source))
    }
}

impl DeviceOps for V4l2DevNode {
    fn read_at(&self, _buf: &mut [u8], _offset: u64) -> VfsResult<usize> {
        Err(VfsError::from(StarryError::InvalidInput))
    }

    fn write_at(&self, _buf: &[u8], _offset: u64) -> VfsResult<usize> {
        Err(VfsError::from(StarryError::InvalidInput))
    }

    fn ioctl(&self, _current: &UserTaskRef, _cmd: u32, _arg: usize) -> VfsResult<usize> {
        Err(VfsError::NotATty)
    }

    fn mmap(&self, offset: u64, length: u64) -> DeviceMmap {
        if let Some((pages, retain)) = self.inner.mmap(offset, length) {
            DeviceMmap::PhysicalPages(
                pages.into_iter().map(PhysAddr::from_usize).collect(),
                Some(retain),
            )
        } else {
            DeviceMmap::None
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn flags(&self) -> NodeFlags {
        NodeFlags::NON_CACHEABLE
    }
}

pub(crate) fn is_video_device(inner: &dyn Any) -> bool {
    inner.is::<V4l2DevNode>()
}

pub(crate) fn open_video_file(
    inner: &dyn Any,
    file: ax_fs_ng::File,
    flags: u32,
) -> StarryResult<Arc<dyn FileLike>> {
    let node = inner
        .downcast_ref::<V4l2DevNode>()
        .ok_or(StarryError::NoSuchDevice)?;
    let session = node
        .inner
        .open_fh(flags & O_EXCL != 0)
        .map_err(map_v4l2_error)?;
    Ok(Arc::new(V4l2File {
        base: KernelFile::new(file, flags),
        inner: Arc::clone(&node.inner),
        session,
        event_source: node.event_source.clone(),
        poll_rx: node.poll_rx.clone(),
    }))
}

/// A V4L2 file description; dup and fork share this session.
struct V4l2File {
    base: KernelFile,
    inner: Arc<VideoDevice>,
    session: Arc<VideoFile>,
    event_source: Option<Arc<ax_sync::Mutex<Vec<Event>>>>,
    poll_rx: Option<Arc<PollSet>>,
}

impl V4l2File {
    fn drain_events(&self) {
        if let Some(src) = &self.event_source {
            for event in core::mem::take(&mut *src.lock()) {
                self.inner.queue_event(&event);
            }
        }
    }

    fn ioctl_once(
        &self,
        current: &UserTaskRef,
        cmd: u32,
        arg: usize,
        wait_for_event: bool,
    ) -> VfsResult<usize> {
        let Some(ioctl) = VideoIoctl::try_from_u32(cmd) else {
            return Err(VfsError::from(StarryError::NotATty));
        };

        // LOG_STATUS 为 _IO 无参，arg==0 合法；其余需要指针的 ioctl 在 arg==0 时应 EFAULT
        let is_log_status = matches!(ioctl, VideoIoctl::Modern(IoctlCmd::LogStatus));
        let size = if is_log_status {
            0
        } else {
            ioctl_arg_size(cmd)
        };
        if size > 0 && arg == 0 {
            return Err(VfsError::BadAddress);
        }

        // 堆分配 ioctl 缓冲：结构体大小可能超过栈安全阈值（如
        // v4l2_query_ext_ctrl ≈ 236B，ext_ctrls payload 可达 KB 级），
        // 栈上 1024B 数组在单核内核小栈下危险，且会截断大结构体。
        let mut buf_uninit: Vec<MaybeUninit<u8>> = vec![MaybeUninit::uninit(); size];
        if size > 0 && arg != 0 {
            vm_read_slice(current, arg as *const u8, &mut buf_uninit).map_err(vm_to_vfs)?;
        }
        // MaybeUninit<u8> → u8：u8 无 drop，assume_init 安全。
        let mut buf: Vec<u8> = buf_uninit
            .into_iter()
            .map(|v| unsafe { v.assume_init() })
            .collect();

        // ── 扩展控件：需要从用户空间读取 payload ──
        if let VideoIoctl::Modern(ioctl_cmd) = ioctl {
            match ioctl_cmd {
                IoctlCmd::GExtCtrls | IoctlCmd::SExtCtrls | IoctlCmd::TryExtCtrls => {
                    if ioctl_cmd == IoctlCmd::SExtCtrls {
                        self.inner
                            .check_priority(&self.session)
                            .map_err(map_v4l2_error)
                            .map_err(VfsError::from)?;
                    }
                    // 从已复制的参数缓冲中读取头
                    let mut header: ExtControls =
                        unsafe { core::ptr::read_unaligned(buf.as_ptr() as *const ExtControls) };
                    let ec_count = header.count as usize;
                    // Bound user controlled allocation before reading the pointed to array.
                    if ec_count > 1024 {
                        return Err(VfsError::InvalidInput);
                    }
                    let ec_size = core::mem::size_of::<ExtControl>();
                    let payload_size = ec_count
                        .checked_mul(ec_size)
                        .ok_or(VfsError::InvalidInput)?;
                    if payload_size > 0 {
                        // 从用户空间将控件数组读入堆缓冲。
                        let mut payload_uninit: Vec<MaybeUninit<u8>> =
                            vec![MaybeUninit::uninit(); payload_size];
                        vm_read_slice(current, header.controls as *const u8, &mut payload_uninit)
                            .map_err(vm_to_vfs)?;
                        let mut payload: Vec<u8> = payload_uninit
                            .into_iter()
                            .map(|v| unsafe { v.assume_init() })
                            .collect();

                        let result = match ioctl_cmd {
                            IoctlCmd::GExtCtrls => {
                                self.inner.handle_g_ext_ctrls(&mut header, &mut payload)
                            }
                            IoctlCmd::SExtCtrls => {
                                self.inner.handle_s_ext_ctrls(&mut header, &mut payload)
                            }
                            IoctlCmd::TryExtCtrls => {
                                self.inner.handle_try_ext_ctrls(&mut header, &mut payload)
                            }
                            _ => unreachable!(),
                        };

                        match result {
                            Ok(()) => {
                                // G/S/TRY 均回写控件数组（值可能被取整 / clamp）。
                                vm_write_slice(current, header.controls as *mut u8, &payload)
                                    .map_err(vm_to_vfs)?;
                                // 同时回写头（error_idx / which 可能被设置）
                                let header_bytes = unsafe {
                                    core::slice::from_raw_parts(
                                        &header as *const ExtControls as *const u8,
                                        core::mem::size_of::<ExtControls>(),
                                    )
                                };
                                vm_write_slice(current, arg as *mut u8, header_bytes)
                                    .map_err(vm_to_vfs)?;
                                self.drain_events();
                                return Ok(0);
                            }
                            Err(err) => {
                                // 即使失败也需回写 header 的 error_idx，对齐 Linux 语义
                                let header_bytes = unsafe {
                                    core::slice::from_raw_parts(
                                        &header as *const ExtControls as *const u8,
                                        core::mem::size_of::<ExtControls>(),
                                    )
                                };
                                let _ = vm_write_slice(current, arg as *mut u8, header_bytes);
                                let _ =
                                    vm_write_slice(current, header.controls as *mut u8, &payload);
                                return Err(VfsError::from(map_v4l2_error(err)));
                            }
                        }
                    } else {
                        // count==0：无 payload，直接校验 which（类探测）
                        let mut empty_payload = Vec::new();
                        let result = match ioctl_cmd {
                            IoctlCmd::GExtCtrls => self
                                .inner
                                .handle_g_ext_ctrls(&mut header, &mut empty_payload),
                            IoctlCmd::SExtCtrls => self
                                .inner
                                .handle_s_ext_ctrls(&mut header, &mut empty_payload),
                            IoctlCmd::TryExtCtrls => self
                                .inner
                                .handle_try_ext_ctrls(&mut header, &mut empty_payload),
                            _ => unreachable!(),
                        };
                        match result {
                            Ok(()) => {
                                let header_bytes = unsafe {
                                    core::slice::from_raw_parts(
                                        &header as *const ExtControls as *const u8,
                                        core::mem::size_of::<ExtControls>(),
                                    )
                                };
                                vm_write_slice(current, arg as *mut u8, header_bytes)
                                    .map_err(vm_to_vfs)?;
                                self.drain_events();
                                return Ok(0);
                            }
                            Err(err) => {
                                let header_bytes = unsafe {
                                    core::slice::from_raw_parts(
                                        &header as *const ExtControls as *const u8,
                                        core::mem::size_of::<ExtControls>(),
                                    )
                                };
                                let _ = vm_write_slice(current, arg as *mut u8, header_bytes);
                                return Err(VfsError::from(map_v4l2_error(err)));
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        let is_export = matches!(ioctl, VideoIoctl::Modern(IoctlCmd::ExpBuf));
        let result = self
            .inner
            .handle_ioctl(&self.session, ioctl, &mut buf[..size]);
        // Extract the reservation on *both* success and error, before any
        // faultable copy. Dropping it only releases our unpublished slot.
        let pending = if is_export {
            super::video_allocator::take_prepared_export()
        } else {
            None
        };
        match result {
            Ok(()) => {
                let copy_out =
                    || vm_write_slice(current, arg as *mut u8, &buf[..size]).map_err(vm_to_vfs);
                if is_export {
                    let pending = pending.ok_or(VfsError::Io)?;
                    if extract_expbuf_fd(&buf[..size]) != Some(pending.fd()) {
                        return Err(VfsError::Io);
                    }
                    publish_after_copy(copy_out, || pending.install())?;
                } else if size > 0 && arg != 0 {
                    copy_out()?;
                }
                self.drain_events();
                Ok(0)
            }
            Err(V4l2Error::NoEntry) if wait_for_event => {
                Err(VfsError::from(StarryError::WouldBlock))
            }
            Err(err) => Err(VfsError::from(map_v4l2_error(err))),
        }
    }
}

fn extract_expbuf_fd(buf: &[u8]) -> Option<i32> {
    if buf.len() < core::mem::size_of::<Exportbuffer>() {
        return None;
    }
    // SAFETY: `Exportbuffer` is a `#[repr(C)]` plain integer struct and length was checked above.
    let exp: Exportbuffer = unsafe { core::ptr::read_unaligned(buf.as_ptr().cast()) };
    (exp.fd >= 0).then_some(exp.fd)
}

/// The fd is still reserved while user memory can fault. The closure owns
/// the reservation, so an error cannot remove any installed descriptor.
pub(super) fn publish_after_copy(
    copy_out: impl FnOnce() -> VfsResult<()>,
    install: impl FnOnce(),
) -> VfsResult<()> {
    copy_out()?;
    install();
    Ok(())
}

impl Drop for V4l2File {
    fn drop(&mut self) {
        self.inner.close_fh(&self.session);
    }
}

impl FileLike for V4l2File {
    fn validate_write_access(&self) -> StarryResult {
        self.base.validate_write_access()
    }

    fn stat(&self) -> StarryResult<Kstat> {
        self.base.stat()
    }

    fn path(&self) -> Cow<'_, str> {
        self.base.path()
    }

    fn file_mmap(&self) -> StarryResult<(FileBackend, FileFlags)> {
        self.base.file_mmap()
    }

    fn device_mmap(&self, offset: u64, length: u64) -> StarryResult<DeviceMmap> {
        Ok(self
            .inner
            .mmap(offset, length)
            .map(|(pages, retain)| {
                DeviceMmap::PhysicalPages(
                    pages.into_iter().map(PhysAddr::from_usize).collect(),
                    Some(retain),
                )
            })
            .unwrap_or(DeviceMmap::None))
    }

    fn ioctl(&self, current: &UserTaskRef, cmd: u32, arg: usize) -> StarryResult<usize> {
        let is_dqbuf = matches!(
            VideoIoctl::try_from_u32(cmd),
            Some(VideoIoctl::Modern(IoctlCmd::DQBuf))
        );
        let is_dqevent = matches!(
            VideoIoctl::try_from_u32(cmd),
            Some(VideoIoctl::Modern(IoctlCmd::DQEvent))
        );
        if is_dqbuf {
            block_on_user(
                current,
                poll_io(
                    self,
                    IoEvents::IN | IoEvents::ERR,
                    self.nonblocking(),
                    || {
                        self.ioctl_once(current, cmd, arg, false)
                            .map_err(StarryError::from)
                    },
                ),
            )
            .into_result()?
        } else if is_dqevent && !self.nonblocking() {
            block_on_user(
                current,
                poll_io(self, IoEvents::PRI, false, || {
                    self.ioctl_once(current, cmd, arg, true)
                        .map_err(StarryError::from)
                }),
            )
            .into_result()?
        } else {
            Ok(self.ioctl_once(current, cmd, arg, false)?)
        }
    }

    fn open_flags(&self) -> u32 {
        self.base.open_flags()
    }
    fn nonblocking(&self) -> bool {
        self.base.nonblocking()
    }
    fn set_nonblocking(&self, value: bool) -> StarryResult {
        self.base.set_nonblocking(value)
    }
}

impl Pollable for V4l2File {
    fn poll(&self) -> IoEvents {
        let mut events = IoEvents::empty();
        if self.inner.is_readable() {
            events |= IoEvents::IN;
        }
        if self.inner.is_error() {
            events |= IoEvents::ERR;
        }
        if self.session.has_pending_events() {
            events |= IoEvents::PRI;
        }
        events
    }

    unsafe fn register_shared(&self, sink: &mut dyn SharedRegistrationSink, events: IoEvents) {
        if let Some(poll_rx) = &self.poll_rx {
            let interests = events & (IoEvents::IN | IoEvents::ERR);
            if !interests.is_empty() {
                unsafe { sink.register_shared(poll_rx, interests) };
            }
        }
        if events.contains(IoEvents::PRI) {
            unsafe { sink.register_shared(self.session.event_poll_set(), IoEvents::PRI) };
        }
    }

    unsafe fn register_exclusive(
        &self,
        sink: &mut dyn ExclusiveRegistrationSink,
        events: IoEvents,
    ) {
        if let Some(poll_rx) = &self.poll_rx {
            let interests = events & (IoEvents::IN | IoEvents::ERR);
            if !interests.is_empty() {
                unsafe { sink.register_exclusive(poll_rx, interests) };
            }
        }
        if events.contains(IoEvents::PRI) {
            unsafe {
                sink.as_shared()
                    .register_shared(self.session.event_poll_set(), IoEvents::PRI)
            };
        }
    }
}

/// 估算给定 ioctl 命令对应的 C 结构体大小。
fn ioctl_arg_size(cmd: u32) -> usize {
    let encoded = ((cmd >> 16) & 0x3FFF) as usize;
    if encoded == 0 { 256 } else { encoded }
}

/// 将 V4L2 驱动错误映射为 [`StarryError`]。
fn map_v4l2_error(err: V4l2Error) -> StarryError {
    match err {
        V4l2Error::InvalidArgument => StarryError::InvalidInput,
        V4l2Error::NoSuchDevice => StarryError::NoSuchDevice,
        V4l2Error::Io => StarryError::Io,
        V4l2Error::NotSupported => StarryError::NotATty,
        V4l2Error::Busy => StarryError::ResourceBusy,
        V4l2Error::Timeout => StarryError::TimedOut,
        V4l2Error::NoMemory => StarryError::NoMemory,
        V4l2Error::AccessDenied => StarryError::PermissionDenied,
        V4l2Error::BadFileDescriptor => StarryError::BadFileDescriptor,
        V4l2Error::WouldBlock => StarryError::WouldBlock,
        V4l2Error::NoEntry => StarryError::NotFound,
        V4l2Error::NoSuchDeviceOrAddress => StarryError::NoSuchDeviceOrAddress,
        V4l2Error::OperationNotPermitted => StarryError::OperationNotPermitted,
        V4l2Error::Interrupted => StarryError::Interrupted,
        V4l2Error::NotATty => StarryError::NotATty,
        V4l2Error::StorageFull => StarryError::StorageFull,
        V4l2Error::OutOfRange => StarryError::OutOfRange,
        V4l2Error::MessageTooLong => StarryError::Io,
    }
}

#[cfg(all(test, not(axtest)))]
mod tests {
    use super::*;

    #[test]
    fn expbuf_fd_extraction_handles_valid_negative_and_truncated_buffers() {
        let mut exp = Exportbuffer {
            ty: ax_media::interface::BufType::VIDEO_CAPTURE,
            index: 0,
            plane: 0,
            flags: 0,
            fd: 11,
            reserved: [0; 11],
        };
        let bytes = unsafe {
            core::slice::from_raw_parts(
                (&exp as *const Exportbuffer).cast::<u8>(),
                core::mem::size_of::<Exportbuffer>(),
            )
        };
        assert_eq!(extract_expbuf_fd(bytes), Some(11));
        assert_eq!(extract_expbuf_fd(&bytes[..8]), None);

        exp.fd = -1;
        let neg_bytes = unsafe {
            core::slice::from_raw_parts(
                (&exp as *const Exportbuffer).cast::<u8>(),
                core::mem::size_of::<Exportbuffer>(),
            )
        };
        assert_eq!(extract_expbuf_fd(neg_bytes), None);
    }

    #[test]
    fn vbpool_supports_expbuf_and_dmabuf_lifecycle_with_commit_cache_flush() {
        extern crate std;
        use alloc::boxed::Box;
        use core::{
            ptr::NonNull,
            sync::atomic::{AtomicUsize, Ordering},
        };
        use std::sync::Mutex as StdMutex;

        use ax_media::{
            interface::buffer::Memory,
            videobuffer::{MemPlane, VbMemOps, VbPool},
        };

        struct MockDmaAlloc {
            prepared_bytes: Arc<AtomicUsize>,
            exported_flags: Arc<StdMutex<Vec<u32>>>,
            detached: Arc<AtomicUsize>,
            backing: StdMutex<Vec<Box<[u8]>>>,
            external: Box<[u8]>,
        }

        impl VbMemOps for MockDmaAlloc {
            fn alloc(&self, sizes: &[u32]) -> Result<Vec<MemPlane>, V4l2Error> {
                let mut storage = vec![0u8; sizes[0] as usize].into_boxed_slice();
                let ptr = NonNull::new(storage.as_mut_ptr()).unwrap();
                let mut backing = self.backing.lock().unwrap();
                let offset = backing.len() * sizes[0] as usize;
                backing.push(storage);
                Ok(vec![MemPlane::new(ptr, offset, sizes[0])])
            }
            fn release(&self, _planes: &[MemPlane]) {}
            fn mmap(&self, _plane: &MemPlane) -> Option<(Vec<usize>, Arc<dyn Any + Send + Sync>)> {
                None
            }
            fn prepare_for_device(&self, _plane: &MemPlane, bytesused: usize) {
                self.prepared_bytes.fetch_add(bytesused, Ordering::SeqCst);
            }
            fn supports_dmabuf(&self) -> bool {
                true
            }
            fn export_dmabuf_fd(&self, _plane: &MemPlane, flags: u32) -> Result<i32, V4l2Error> {
                self.exported_flags.lock().unwrap().push(flags);
                Ok(17)
            }
            fn attach_dmabuf(&self, fd: i32, min_size: u32) -> Result<MemPlane, V4l2Error> {
                if fd < 0 || self.external.len() < min_size as usize {
                    return Err(V4l2Error::InvalidArgument);
                }
                let ptr = NonNull::new(self.external.as_ptr() as *mut u8).unwrap();
                Ok(MemPlane::new(ptr, 0, self.external.len() as u32))
            }
            fn detach_dmabuf(&self, _plane: &MemPlane) {
                self.detached.fetch_add(1, Ordering::SeqCst);
            }
        }

        fn mock_clock() -> u64 {
            123_456_789
        }

        let prepared = Arc::new(AtomicUsize::new(0));
        let exported_flags = Arc::new(StdMutex::new(Vec::new()));
        let detached = Arc::new(AtomicUsize::new(0));
        let alloc = MockDmaAlloc {
            prepared_bytes: prepared.clone(),
            exported_flags: exported_flags.clone(),
            detached: detached.clone(),
            backing: StdMutex::new(Vec::new()),
            external: vec![0u8; 8192].into_boxed_slice(),
        };
        let pool = Arc::new(VbPool::new(alloc, 1, 4, mock_clock));
        assert!(pool.supports_dmabuf());

        // 1. MMAP mode -> EXPBUF succeeds and commit flushes bytesused to device.
        pool.reqbufs(2, &[4096]).unwrap();
        assert_eq!(pool.memory(), Memory::MMAP);
        assert_eq!(pool.expbuf(0, 0, 0x80002), Ok(17));
        assert_eq!(*exported_flags.lock().unwrap(), [0x80002]);
        assert_eq!(pool.expbuf(0, 1, 0), Err(V4l2Error::InvalidArgument));
        assert_eq!(pool.expbuf(9, 0, 0), Err(V4l2Error::InvalidArgument));
        pool.qbuf(0).unwrap();
        pool.streamon().unwrap();
        {
            let mut lease = pool.acquire();
            let mut guard = lease.try_acquire().unwrap();
            guard.as_mut_slice()[..4].copy_from_slice(&[1, 2, 3, 4]);
            guard.commit(1024);
        }
        assert_eq!(prepared.load(Ordering::SeqCst), 1024);
        assert_eq!(pool.dqbuf(), Ok(0));
        assert_eq!(pool.buffer_snapshot(0).unwrap().bytesused, 1024);
        pool.streamoff();

        // 2. DMABUF mode -> QUERYBUF reports min image length before first QBUF;
        // EXPBUF rejected; QBUF attaches external fd; commit flushes;
        // DQBUF detaches cleanly while preserving fd/length metadata in snapshot.
        pool.reqbufs_dmabuf(2, &[4096]).unwrap();
        assert_eq!(pool.memory(), Memory::DMABUF);
        assert_eq!(pool.buffer_snapshot(0).unwrap().dmabuf_length, 4096);
        assert_eq!(pool.buffer_snapshot(1).unwrap().dmabuf_length, 4096);
        assert_eq!(pool.expbuf(0, 0, 0), Err(V4l2Error::InvalidArgument));
        assert_eq!(pool.qbuf(0), Err(V4l2Error::InvalidArgument));
        assert_eq!(pool.qbuf_dmabuf(0, -1), Err(V4l2Error::InvalidArgument));
        assert_eq!(pool.qbuf_dmabuf(0, 99), Ok(8192));
        pool.streamon().unwrap();
        {
            let mut lease = pool.acquire();
            let mut guard = lease.try_acquire().unwrap();
            guard.as_mut_slice()[..4].copy_from_slice(&[9, 8, 7, 6]);
            guard.commit(2048);
        }
        assert_eq!(prepared.load(Ordering::SeqCst), 1024 + 2048);
        assert_eq!(pool.dqbuf(), Ok(0));
        assert_eq!(detached.load(Ordering::SeqCst), 1);
        let snap = pool.buffer_snapshot(0).unwrap();
        assert_eq!(snap.bytesused, 2048);
        assert_eq!(snap.dmabuf_fd, Some(99));
        assert_eq!(snap.dmabuf_length, 8192);
        assert!(snap.planes.is_empty(), "DMABUF must detach on DQBUF");

        // A bad length must not attach, consume a slot, or replace its metadata.
        for invalid in [1024, 8193] {
            assert_eq!(
                pool.qbuf_dmabuf_with_length(1, 100, invalid),
                Err(V4l2Error::InvalidArgument)
            );
            let empty = pool.buffer_snapshot(1).unwrap();
            assert!(empty.planes.is_empty());
            assert_eq!(empty.dmabuf_fd, None);
            assert_eq!(empty.dmabuf_length, 4096);
            assert_eq!(detached.load(Ordering::SeqCst), 1);
        }
        for (declared, expected) in [(0, 8192), (4096, 4096), (8192, 8192)] {
            assert_eq!(pool.qbuf_dmabuf_with_length(1, 100, declared), Ok(expected));
            assert_eq!(pool.buffer_snapshot(1).unwrap().dmabuf_length, expected);
            let mut lease = pool.acquire();
            let mut frame = lease.try_acquire().unwrap();
            assert_eq!(frame.as_mut_slice().len(), expected as usize);
            frame.commit(expected);
            assert_eq!(pool.dqbuf(), Ok(1));
            let done = pool.buffer_snapshot(1).unwrap();
            assert_eq!(done.dmabuf_length, expected);
            assert_eq!(done.bytesused, expected);
            assert!(done.planes.is_empty());
        }
        assert_eq!(detached.load(Ordering::SeqCst), 4);

        // Re-queueing and calling streamoff must also detach pending DMABUF cleanly
        // and restore `dmabuf_length` to `plane_size` for subsequent QUERYBUF calls.
        assert_eq!(pool.qbuf_dmabuf(1, 100), Ok(8192));
        pool.streamoff();
        assert_eq!(detached.load(Ordering::SeqCst), 5);
        let post_stop = pool.buffer_snapshot(1).unwrap();
        assert_eq!(post_stop.dmabuf_fd, None);
        assert_eq!(post_stop.dmabuf_length, 4096);
    }

    #[test]
    fn expbuf_copy_fault_cannot_remove_an_unrelated_descriptor() {
        struct DummyFile;
        impl Pollable for DummyFile {
            fn poll(&self) -> IoEvents {
                IoEvents::empty()
            }
            unsafe fn register_shared(
                &self,
                _sink: &mut dyn SharedRegistrationSink,
                _events: IoEvents,
            ) {
            }
        }
        impl FileLike for DummyFile {
            fn validate_write_access(&self) -> StarryResult {
                Ok(())
            }
            fn stat(&self) -> StarryResult<Kstat> {
                Ok(Kstat::default())
            }
            fn path(&self) -> Cow<'_, str> {
                Cow::Borrowed("/dummy")
            }
        }
        let unrelated: Arc<dyn FileLike> = Arc::new(DummyFile);
        let mut table = crate::file::FileTable::new();
        let fd = table
            .add(crate::file::FileDescriptor {
                inner: unrelated.clone(),
                cloexec: false,
            })
            .ok()
            .unwrap();
        assert_eq!(
            publish_after_copy(
                || Err(VfsError::BadAddress),
                || panic!("installed on fault")
            ),
            Err(VfsError::BadAddress)
        );
        assert!(Arc::ptr_eq(&table.get(fd).unwrap().inner, &unrelated));
    }
}
