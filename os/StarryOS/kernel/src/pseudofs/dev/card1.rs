use alloc::{
    borrow::Cow,
    collections::btree_map::BTreeMap,
    sync::{Arc, Weak},
    vec::Vec,
};
use core::{
    any::Any,
    convert::TryFrom,
    ffi::CStr,
    mem,
    sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
    time::Duration,
};

use ax_driver::rknpu::{
    self, CoreCompletionWaiter, GemBufferInfo, GemCachePolicy, GemOwner, ImportedSyncOps,
    RKNPU_CORE0_MASK, RKNPU_CORE1_MASK, RKNPU_CORE2_MASK, RKNPU_MAX_CORES, RKNPU_MEM_CACHEABLE,
    RknpuAction, RknpuMemCreate, RknpuMemDestroy, RknpuMemMap, RknpuMemSync, RknpuSubmit,
    RknpuTask, SubmitDeadline, SubmitWaiter,
};
use ax_memory_addr::{PhysAddr, PhysAddrRange};
use ax_std::os::arceos::task::{
    self as scheduler,
    sync::{
        WaitQueue,
        irq::{IrqRegisterResult, IrqWaitCell, IrqWaitRegistration, IrqWaitToken},
    },
    thread::current::{CurrentParkDisposition, CurrentParkStart, begin_current_park},
    time::MonotonicDeadline,
};
use axfs_ng_vfs::{DeviceId, NodeFlags, VfsError, VfsResult};
use axpoll::{IoEvents, Pollable};
use bytemuck::{AnyBitPattern, NoUninit};
use linux_raw_sys::general::{O_CLOEXEC, O_RDWR};

use super::drm::{DrmUnique, DrmVersion};
use crate::{
    StarryError, StarryResult,
    file::{
        File as KernelFile, FileLike, IoDst, IoSrc, Kstat, add_file_like, current_fd_table,
        dma_buf_seek,
        dmabuf::{
            ContiguousDmaBuf, DMA_BUF_IOCTL_SYNC, DMA_BUF_SET_NAME_A, DMA_BUF_SET_NAME_B,
            DmaBufName, DmaCacheSync, DmaCoherencyKind, resolve_any_contiguous_dmabuf,
            validate_and_sync_dmabuf,
        },
        release_locks_on_close,
    },
    mm::{UserConstPtr, vm_load, vm_write_slice},
    pseudofs::{
        DeviceOps,
        dev::{
            IrqRegistration,
            drm::{io_size, ioctl_nr, is_driver_ioctl},
            request_shared_disabled,
        },
        device::DeviceMmap,
    },
    sync::Mutex,
    task::UserTaskRef,
};

/// Driver name for DRM device
const DRM1_NAME: &CStr = c"rknpu";
/// Driver date for DRM device
const DRM1_DATE: &CStr = c"20240828";
/// Driver description for DRM device
const DRM1_DESC: &CStr = c"RKNPU driver";

/// Device ID for /dev/dri/card1
pub const CARD1_SYSTEM_DEVICE_ID: DeviceId = DeviceId::new(0xe2, 1);

/// Page shift constant (4KB pages)
const PAGE_SHIFT: u32 = 12;
/// Maximum ioctl command number
const MAX_IOCTL_NR: u32 = 0xcf;
/// Stack data buffer size
const STACK_DATA_SIZE: usize = 128;

/// Storage for DRM ioctl arguments whose ABI contains 64-bit fields or pointers.
#[repr(align(8))]
struct AlignedIoctlData([u8; STACK_DATA_SIZE]);

/// DRM ioctl version command number
const DRM_IOCTL_VERSION_NR: u32 = 0;
/// DRM ioctl get unique command number
const DRM_IOCTL_GET_UNIQUE_NR: u32 = 1;
/// DRM ioctl gem close command number
const DRM_IOCTL_GEM_CLOSE_NR: u32 = 0x09;
/// DRM ioctl gem flink command number
const DRM_IOCTL_GEM_FLINK_NR: u32 = 10;
/// DRM ioctl prime handle to fd command number
const DRM_IOCTL_PRIME_HANDLE_TO_FD_NR: u32 = 0x2d;
/// DRM ioctl prime fd to handle command number (import an external dma-buf)
const DRM_IOCTL_PRIME_FD_TO_HANDLE_NR: u32 = 0x2e;

/// GEM handles whose destruction could not acquire the global NPU lock yet.
/// The backing allocations remain owned by the driver until a later card1
/// operation retries these handles.
static DEFERRED_GEM_DESTROYS: Mutex<Vec<u32>> = Mutex::new(Vec::new());

/// RKNPU command types
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RknpuCmd {
    /// Action command
    Action     = 0x00,
    /// Submit command
    Submit     = 0x01,
    /// Memory create command
    MemCreate  = 0x02,
    /// Memory map command
    MemMap     = 0x03,
    /// Memory destroy command
    MemDestroy = 0x04,
    /// Memory sync command
    MemSync    = 0x05,
}

impl TryFrom<u32> for RknpuCmd {
    type Error = ();

    /// Tries to convert a u32 value to an RknpuCmd
    fn try_from(nr: u32) -> Result<Self, Self::Error> {
        match nr {
            0x00 | 0x40 => Ok(RknpuCmd::Action),
            0x01 | 0x41 => Ok(RknpuCmd::Submit),
            0x02 | 0x42 => Ok(RknpuCmd::MemCreate),
            0x03 | 0x43 => Ok(RknpuCmd::MemMap),
            0x04 | 0x44 => Ok(RknpuCmd::MemDestroy),
            0x05 | 0x45 => Ok(RknpuCmd::MemSync),
            _ => {
                warn!("Unknown ioctl nr: {nr:#x}",);
                Err(())
            }
        }
    }
}

/// Represents an RKNPU user action with flags and value
#[repr(C)]
#[derive(Debug, Copy, Clone, AnyBitPattern, NoUninit)]
struct RknpuUserAction {
    /// Action flags
    pub flags: u32,
    /// Action value
    pub value: u32,
}

fn decode_rknpu_action(raw: u32) -> VfsResult<RknpuAction> {
    let action = match raw {
        0 => RknpuAction::GetHwVersion,
        1 => RknpuAction::GetDrvVersion,
        2 => RknpuAction::GetFreq,
        3 => RknpuAction::SetFreq,
        4 => RknpuAction::GetVolt,
        5 => RknpuAction::SetVolt,
        6 => RknpuAction::ActReset,
        7 => RknpuAction::GetBwPriority,
        8 => RknpuAction::SetBwPriority,
        9 => RknpuAction::GetBwExpect,
        10 => RknpuAction::SetBwExpect,
        11 => RknpuAction::GetBwTw,
        12 => RknpuAction::SetBwTw,
        13 => RknpuAction::ActClrTotalRwAmount,
        14 => RknpuAction::GetDtWrAmount,
        15 => RknpuAction::GetDtRdAmount,
        16 => RknpuAction::GetWtRdAmount,
        17 => RknpuAction::GetTotalRwAmount,
        18 => RknpuAction::GetIommuEn,
        19 => RknpuAction::SetProcNice,
        20 => RknpuAction::PowerOn,
        21 => RknpuAction::PowerOff,
        22 => RknpuAction::GetTotalSramSize,
        23 => RknpuAction::GetFreeSramSize,
        24 => RknpuAction::GetIommuDomainId,
        25 => RknpuAction::SetIommuDomainId,
        _ => return Err(VfsError::InvalidInput),
    };
    Ok(action)
}

/// Per-core hard-IRQ notification cells woken directly by `rknpu_irq_handler`.
static NPU_IRQ_NOTIFY: [IrqWaitCell; RKNPU_MAX_CORES] =
    [IrqWaitCell::new(), IrqWaitCell::new(), IrqWaitCell::new()];
/// Latched raw `PC_INTERRUPT_STATUS` bits captured in hard-IRQ context before
/// clearing hardware `PC_INTERRUPT_CLEAR`.
static NPU_IRQ_STATUS: [AtomicU32; RKNPU_MAX_CORES] =
    [AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0)];
/// Whether hard-IRQ completion handling is active for each hardware core.
static NPU_IRQ_ENABLED: [AtomicBool; RKNPU_MAX_CORES] = [
    AtomicBool::new(false),
    AtomicBool::new(false),
    AtomicBool::new(false),
];
/// Cumulative interrupts acknowledged by the RKNPU ISR per core.
static NPU_IRQ_COUNT: [AtomicU64; RKNPU_MAX_CORES] =
    [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
/// Whether the scheduler WaitQueue wakeup hook has been registered on `rknpu`.
static NPU_SCHED_WAKER_REGISTERED: AtomicBool = AtomicBool::new(false);
/// Per-bucket task-context wait queues for contending streams waiting to
/// acquire NPU cores (`0..RKNPU_MAX_CORES` per fixed core, last bucket for
/// `AUTO` / multi-core requests).
static NPU_SCHED_WQ: [WaitQueue; rknpu::SCHED_WAIT_BUCKETS] = [
    WaitQueue::new(),
    WaitQueue::new(),
    WaitQueue::new(),
    WaitQueue::new(),
];

// Diagnostics only. Counters do not participate in wakeup or admission.
#[repr(align(64))]
struct WaitCounters {
    hits: AtomicU64,
    misses: AtomicU64,
    parks: AtomicU64,
    samples: AtomicU64,
    delay_ns: AtomicU64,
}

impl WaitCounters {
    const fn new() -> Self {
        Self {
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            parks: AtomicU64::new(0),
            samples: AtomicU64::new(0),
            delay_ns: AtomicU64::new(0),
        }
    }

    fn record_parks(&self, count: u64) {
        if count != 0 {
            self.parks.fetch_add(count, Ordering::Relaxed);
        }
    }

    fn record_delay(&self, elapsed: u64) {
        self.delay_ns.fetch_add(elapsed, Ordering::Relaxed);
        self.samples.fetch_add(1, Ordering::Relaxed);
    }

    fn append(&self, out: &mut alloc::string::String, name: &str) {
        use core::fmt::Write;
        let _ = writeln!(
            out,
            "{name}_probe_hits: {}\n{name}_probe_misses: {}\n{name}_parks: \
             {}\n{name}_delay_samples: {}\n{name}_delay_ns_total: {}",
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
            self.parks.load(Ordering::Relaxed),
            self.samples.load(Ordering::Relaxed),
            self.delay_ns.load(Ordering::Relaxed)
        );
    }
}

static IRQ_WAITS: WaitCounters = WaitCounters::new();
static FIFO_WAITS: WaitCounters = WaitCounters::new();
static IRQ_PUBLISHED_NS: [AtomicU64; RKNPU_MAX_CORES] =
    [const { AtomicU64::new(0) }; RKNPU_MAX_CORES];

/// Lock-free IRQ and WaitQueue registration snapshot exported via `/proc/rknpu`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct RknpuIrqStats {
    pub irq_enabled: [bool; RKNPU_MAX_CORES],
    pub irq_count: [u64; RKNPU_MAX_CORES],
    pub sched_waker_registered: bool,
}

/// Returns the current lock-free RKNPU IRQ and scheduler waker status.
pub(crate) fn rknpu_irq_stats() -> RknpuIrqStats {
    RknpuIrqStats {
        irq_enabled: core::array::from_fn(|idx| NPU_IRQ_ENABLED[idx].load(Ordering::Acquire)),
        irq_count: core::array::from_fn(|idx| NPU_IRQ_COUNT[idx].load(Ordering::Relaxed)),
        sched_waker_registered: NPU_SCHED_WAKER_REGISTERED.load(Ordering::Acquire),
    }
}

/// Formats IRQ counters, scheduler status, telemetry and cached OPP data.
/// Gathering the inputs uses short locks and does not read I2C or SCMI.
pub(crate) fn format_rknpu_proc_status(
    available: bool,
    irq_stats: RknpuIrqStats,
    telemetry: Option<rknpu::TelemetrySnapshot>,
    opp: Option<rknpu::OppSnapshot>,
) -> alloc::string::String {
    let snap = telemetry.unwrap_or_default();
    let mut out = alloc::format!(
        "available: {}\nquarantined: {}\nsched_waker_registered: {}\ncore0_irq_enabled: \
         {}\ncore0_irq_count: {}\ncore1_irq_enabled: {}\ncore1_irq_count: {}\ncore2_irq_enabled: \
         {}\ncore2_irq_count: {}\nsubmit_total: {}\nsubmit_ok: {}\nwait_contentions: \
         {}\nwait_ns_total: {}\ntimeout_recoveries: {}\n",
        available,
        snap.quarantined,
        irq_stats.sched_waker_registered,
        irq_stats.irq_enabled[0],
        irq_stats.irq_count[0],
        irq_stats.irq_enabled[1],
        irq_stats.irq_count[1],
        irq_stats.irq_enabled[2],
        irq_stats.irq_count[2],
        snap.submit_total,
        snap.submit_ok,
        snap.wait_contentions,
        snap.wait_ns_total,
        snap.timeout_recoveries,
    );
    if let Some(opp) = opp {
        let suspended = (opp.flags & rknpu::OPP_FLAG_SUSPENDED) != 0;
        let _ = core::fmt::write(
            &mut out,
            format_args!(
                "opp_available: true\nopp_hz: {}\nopp_uv: {}\nopp_sram_rm: {}\nopp_max_hz: \
                 {}\nopp_seq: {}\nopp_flags: {:#x}\npower_suspended: {}\n",
                opp.hz, opp.uv, opp.read_margin, opp.max_hz, opp.seq, opp.flags, suspended
            ),
        );
    } else {
        out.push_str("opp_available: false\n");
    }
    IRQ_WAITS.append(&mut out, "irq");
    FIFO_WAITS.append(&mut out, "fifo");
    out
}

/// Renders `/proc/rknpu` without live I2C/SCMI hardware queries. IRQ stats use
/// lock-free atomics; telemetry and cached OPP snapshots take short runtime
/// lookup locks (and cached OPP also takes the activity lock).
pub(crate) fn render_rknpu_proc_status() -> alloc::string::String {
    format_rknpu_proc_status(
        rknpu::is_available(),
        rknpu_irq_stats(),
        rknpu::telemetry_snapshot(),
        rknpu::cached_opp_snapshot(),
    )
}

fn wake_npu_scheduler_buckets(bucket_mask: u32) {
    for (idx, wq) in NPU_SCHED_WQ.iter().enumerate() {
        if bucket_mask & (1u32 << idx) != 0 {
            wq.notify_all();
        }
    }
}

fn handle_rknpu_irq_event_with(
    raw_status: Option<u32>,
    count_slot: &AtomicU64,
    status_slot: &AtomicU32,
    notify_cell: &IrqWaitCell,
) -> ax_runtime::hal::irq::IrqReturn {
    let Some(raw_status) = raw_status else {
        return ax_runtime::hal::irq::IrqReturn::Unhandled;
    };
    count_slot.fetch_add(1, Ordering::Relaxed);
    status_slot.fetch_or(raw_status, Ordering::Release);
    let _ = notify_cell.notify();
    ax_runtime::hal::irq::IrqReturn::Wake
}

fn handle_rknpu_irq_event(
    core_idx: usize,
    raw_status: Option<u32>,
) -> ax_runtime::hal::irq::IrqReturn {
    if core_idx >= RKNPU_MAX_CORES {
        return ax_runtime::hal::irq::IrqReturn::Unhandled;
    }
    handle_rknpu_irq_event_with(
        raw_status,
        &NPU_IRQ_COUNT[core_idx],
        &NPU_IRQ_STATUS[core_idx],
        &NPU_IRQ_NOTIFY[core_idx],
    )
}

fn rknpu_irq_handler(core_idx: usize) -> ax_runtime::hal::irq::IrqReturn {
    let status = rknpu::ack_irq_from_isr(core_idx);
    if status.is_some()
        && let Some(stamp) = IRQ_PUBLISHED_NS.get(core_idx)
    {
        // The status Release below publishes this diagnostic timestamp.
        // There is no per-IRQ generation linking the two atomics.
        stamp.store(
            ax_runtime::hal::time::monotonic_time_nanos(),
            Ordering::Relaxed,
        );
    }
    handle_rknpu_irq_event(core_idx, status)
}

// A failed fixed request has already been detached by the IRQ registry.
// Retry with the existing platform route, never register a second action
// after a successful request.
fn request_completion_irq<T, E>(
    preferred: Option<usize>,
    mut request: impl FnMut(Option<usize>) -> Result<T, E>,
) -> Result<T, E> {
    if let Some(cpu) = preferred
        && let Ok(reg) = request(Some(cpu))
    {
        return Ok(reg);
    }
    request(None)
}

fn register_rknpu_irqs() -> [Option<IrqRegistration>; RKNPU_MAX_CORES] {
    let bindings = rknpu::binding_irqs();
    let mut registrations: [Option<IrqRegistration>; RKNPU_MAX_CORES] = [None, None, None];
    for (core_idx, binding) in bindings.into_iter().enumerate() {
        let Some(binding) = binding else {
            continue;
        };
        let irq = match ax_runtime::irq::resolve_binding_irq(binding) {
            Ok(irq) => irq,
            Err(err) => {
                warn!("card1: failed to resolve RKNPU core {core_idx} IRQ: {err:?}");
                continue;
            }
        };
        let registration = match request_completion_irq(rknpu::preferred_irq_cpu(core_idx), |cpu| {
            use ax_runtime::hal::irq::{
                self, AutoEnable, CpuId, IrqAffinity, IrqRequest, ShareMode,
            };
            let handler = move |_ctx| rknpu_irq_handler(core_idx);
            let Some(cpu) = cpu else {
                return request_shared_disabled(irq, handler);
            };
            let request = IrqRequest::new(handler)
                .share_mode(ShareMode::Shared)
                .auto_enable(AutoEnable::No)
                .affinity(IrqAffinity::Fixed(CpuId(cpu)));
            match irq::request_irq(irq, request) {
                Ok(handle) => {
                    info!("card1: RKNPU core {core_idx} IRQ {irq:?} routed to CPU {cpu}");
                    Ok(IrqRegistration::new(handle))
                }
                Err(err) => {
                    warn!(
                        "card1: RKNPU IRQ {irq:?} CPU {cpu} unavailable: {err:?}, trying default"
                    );
                    Err(err)
                }
            }
        }) {
            Ok(reg) => reg,
            Err(err) => {
                warn!("card1: failed to request RKNPU core {core_idx} IRQ {irq:?}: {err:?}");
                continue;
            }
        };
        if let Err(err) = registration.enable() {
            warn!("card1: failed to enable RKNPU core {core_idx} IRQ {irq:?}: {err:?}");
            continue;
        }
        NPU_IRQ_ENABLED[core_idx].store(true, Ordering::Release);
        info!("card1: RKNPU core {core_idx} IRQ {irq:?} enabled");
        registrations[core_idx] = Some(registration);
    }
    registrations
}

/// The operation mutex serializes submitters. Only the probe history
/// survives a submit; IRQ registrations stay bound to the current thread.
#[derive(Default)]
struct SubmitWaitState {
    prefer_short_wait: bool,
    completion_skip: AtomicU32,
    handoff_skip: AtomicU32,
}

// Probe again every 16th eligible job after a miss. A hit keeps the fast
// path enabled. These counters are advisory, not synchronization primitives.
fn short_probe(
    counters: &WaitCounters,
    skip: &AtomicU32,
    now: u64,
    deadline: u64,
    budget: u64,
    mut clock: impl FnMut() -> u64,
    ready: impl Fn() -> bool,
) -> bool {
    let remaining = skip.load(Ordering::Relaxed);
    if remaining != 0 {
        skip.store(remaining - 1, Ordering::Relaxed);
        return false;
    }
    let end = now.saturating_add(budget).min(deadline);
    // Also bound the number of iterations if a clock is stalled.
    for _ in 0..64 {
        if clock() >= end {
            break;
        }
        if ready() {
            counters.hits.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        core::hint::spin_loop();
    }
    counters.misses.fetch_add(1, Ordering::Relaxed);
    skip.store(15, Ordering::Relaxed);
    false
}

// An IRQ cell already wakes the submitting thread directly. A pending
// notification either prevents preparation or cancels schedule-out. Recheck
// the software latch after preparation to avoid arming an unnecessary timer.
fn park_for_irq(
    deadline: MonotonicDeadline,
    ready: &dyn Fn() -> bool,
) -> Result<Option<CurrentParkDisposition>, scheduler::thread::TaskError> {
    let CurrentParkStart::Prepared(mut park) = begin_current_park()? else {
        return Ok(None);
    };
    if ready() {
        park.cancel()?;
        return Ok(None);
    }
    if let Err(error) = park.arm_deadline(deadline) {
        park.cancel()?;
        return Err(error);
    }
    Ok(Some(park.commit()?.disposition()))
}

// Recheck a monotonic publication before starting another wait attempt.
// In particular, a successful FIFO wake needs no second blocking permit,
// active-attempt RMW pair or queue generation read. Only a real switch counts.
fn wait_for_publication(
    deadline: MonotonicDeadline,
    ready: &dyn Fn() -> bool,
    mut now: impl FnMut() -> u64,
    mut attempt: impl FnMut(
        MonotonicDeadline,
        &dyn Fn() -> bool,
    ) -> Result<Option<CurrentParkDisposition>, scheduler::thread::TaskError>,
) -> Result<u64, scheduler::thread::TaskError> {
    let mut parks = 0;
    while !ready() && now() < deadline.as_nanos() {
        if attempt(deadline, ready)? == Some(CurrentParkDisposition::BlockedAndResumed) {
            parks += 1;
        }
    }
    Ok(parks)
}

struct Card1SubmitWaiter<'a> {
    state: &'a SubmitWaitState,
    handoff_available: bool,

    irq_regs: [Option<IrqWaitRegistration>; RKNPU_MAX_CORES],
}

impl<'a> Card1SubmitWaiter<'a> {
    fn new(state: &'a SubmitWaitState) -> Self {
        Self {
            state,
            handoff_available: true,
            irq_regs: [None, None, None],
        }
    }

    fn ensure_irq_reg(&mut self, core_idx: usize) -> Option<&IrqWaitRegistration> {
        if core_idx >= RKNPU_MAX_CORES {
            return None;
        }
        if self.irq_regs[core_idx].is_none() {
            let thread = scheduler::thread::current::current_thread_handle().ok()?;
            self.irq_regs[core_idx] = Some(IrqWaitRegistration::new(thread.wake_handle()));
        }
        self.irq_regs[core_idx].as_ref()
    }
}

impl CoreCompletionWaiter for Card1SubmitWaiter<'_> {
    fn core_irq_enabled(&self, core_idx: usize) -> bool {
        NPU_IRQ_ENABLED
            .get(core_idx)
            .is_some_and(|enabled| enabled.load(Ordering::Acquire))
    }

    fn before_core_launch(&mut self, core_idx: usize) {
        if !self.core_irq_enabled(core_idx) {
            return;
        }
        // Drain any stale pending notification before zeroing the latched
        // status so a late ISR in between cannot leave corrupted status bits.
        if NPU_IRQ_NOTIFY[core_idx].is_pending()
            && let Some(reg) = self.ensure_irq_reg(core_idx)
        {
            match NPU_IRQ_NOTIFY[core_idx].register(reg) {
                IrqRegisterResult::ConsumedPending | IrqRegisterResult::Occupied => {}
                IrqRegisterResult::Registered(token)
                | IrqRegisterResult::NotificationInFlight(token) => {
                    let _ = scheduler::sync::irq::quiesce_irq_wait(token);
                }
            }
        }
        IRQ_PUBLISHED_NS[core_idx].store(0, Ordering::Relaxed);
        NPU_IRQ_STATUS[core_idx].store(0, Ordering::Release);
    }

    fn take_irq_status(&mut self, core_idx: usize) -> u32 {
        let status = NPU_IRQ_STATUS
            .get(core_idx)
            .map_or(0, |slot| slot.swap(0, Ordering::AcqRel));
        if status != 0 {
            // irq_delay_* is approximate for dense or spurious same-core IRQs:
            // after we consume A, B can overwrite the stamp before publishing
            // its status. Both samples may use B's time. Diagnostics only.
            let published = IRQ_PUBLISHED_NS[core_idx].load(Ordering::Relaxed);
            if published != 0
                && let Some(elapsed) =
                    ax_runtime::hal::time::monotonic_time_nanos().checked_sub(published)
            {
                IRQ_WAITS.record_delay(elapsed);
            }
        }
        status
    }

    fn wait_for_cores(
        &mut self,
        inflight_mask: u32,
        deadline: SubmitDeadline,
        now_ns: u64,
        wait_iters: u64,
    ) {
        let mut active_cores = [0usize; RKNPU_MAX_CORES];
        let mut active_count = 0usize;
        let mut all_irq_enabled = true;
        for (core_idx, core_bit) in RKNPU_CORE_MASKS.into_iter().enumerate() {
            if inflight_mask & core_bit != 0 {
                if !self.core_irq_enabled(core_idx) {
                    all_irq_enabled = false;
                    break;
                }
                active_cores[active_count] = core_idx;
                active_count += 1;
            }
        }

        if !all_irq_enabled || active_count == 0 {
            if wait_iters <= 64 {
                core::hint::spin_loop();
            } else {
                crate::task::yield_now();
            }
            return;
        }

        // Never read or clear the MMIO latch here. An IRQ racing a miss
        // is still consumed by the pending/token handshake below.
        if wait_iters == 1
            && active_count == 1
            && self.state.prefer_short_wait
            && short_probe(
                &IRQ_WAITS,
                &self.state.completion_skip,
                now_ns,
                deadline.expires_at_ns(),
                4_000,
                ax_runtime::hal::time::monotonic_time_nanos,
                || NPU_IRQ_STATUS[active_cores[0]].load(Ordering::Acquire) != 0,
            )
        {
            return;
        }

        for &core_idx in &active_cores[..active_count] {
            if self.ensure_irq_reg(core_idx).is_none() {
                crate::task::yield_now();
                return;
            }
        }

        let mut tokens: [Option<IrqWaitToken<'static>>; RKNPU_MAX_CORES] = [None, None, None];
        let mut immediate = false;
        let mut occupied = false;
        for (slot, &core_idx) in active_cores[..active_count].iter().enumerate() {
            let reg = self.irq_regs[core_idx]
                .as_ref()
                .expect("IRQ wait registration initialized above");
            match NPU_IRQ_NOTIFY[core_idx].register(reg) {
                IrqRegisterResult::Registered(token) => {
                    tokens[slot] = Some(token);
                }
                IrqRegisterResult::NotificationInFlight(token) => {
                    tokens[slot] = Some(token);
                    immediate = true;
                    break;
                }
                IrqRegisterResult::ConsumedPending => {
                    immediate = true;
                    break;
                }
                IrqRegisterResult::Occupied => {
                    occupied = true;
                    break;
                }
            }
        }

        let result = if !immediate && !occupied {
            let wake_deadline =
                MonotonicDeadline::from_duration(Duration::from_nanos(deadline.expires_at_ns()));
            wait_for_publication(
                wake_deadline,
                &|| {
                    tokens[..active_count]
                        .iter()
                        .any(|token| token.as_ref().is_some_and(|tok| !tok.is_attached()))
                        || active_cores[..active_count]
                            .iter()
                            .any(|&c| NPU_IRQ_STATUS[c].load(Ordering::Acquire) != 0)
                },
                ax_runtime::hal::time::monotonic_time_nanos,
                park_for_irq,
            )
        } else {
            Ok(0)
        };

        for token in tokens.into_iter().flatten() {
            let _ = scheduler::sync::irq::quiesce_irq_wait(token);
        }
        IRQ_WAITS.record_parks(result.expect("IRQ wait must satisfy scheduler invariants"));

        if occupied {
            crate::task::yield_now();
        }
    }

    fn wait_clear(&mut self, wait_iters: u64) {
        if wait_iters <= 64 {
            core::hint::spin_loop();
        } else {
            crate::task::yield_now();
        }
    }
}

impl SubmitWaiter for Card1SubmitWaiter<'_> {
    fn try_short_handoff(
        &mut self,
        deadline_ns: u64,
        now_ns: u64,
        ready: &dyn Fn() -> bool,
    ) -> bool {
        self.state.prefer_short_wait
            && core::mem::take(&mut self.handoff_available)
            && short_probe(
                &FIFO_WAITS,
                &self.state.handoff_skip,
                now_ns,
                deadline_ns,
                2_000,
                ax_runtime::hal::time::monotonic_time_nanos,
                ready,
            )
    }

    fn wait_scheduler(
        &mut self,
        bucket: usize,
        deadline_ns: u64,
        _now_ns: u64,
        ready: &dyn Fn() -> bool,
    ) {
        let Some(wq) = NPU_SCHED_WQ.get(bucket) else {
            crate::task::yield_now();
            return;
        };
        let wake_deadline = MonotonicDeadline::from_duration(Duration::from_nanos(deadline_ns));
        let parks = wait_for_publication(
            wake_deadline,
            ready,
            ax_runtime::hal::time::monotonic_time_nanos,
            |deadline, predicate| wq.wait_once_until_deadline(deadline, predicate),
        )
        .expect("FIFO wait must satisfy scheduler invariants");
        FIFO_WAITS.record_parks(parks);
    }

    fn wait_scheduler_fallback(&mut self, spin_iters: u64, elapsed_ns: u64) {
        if spin_iters <= 64 && elapsed_ns < 50_000 {
            core::hint::spin_loop();
        } else {
            crate::task::yield_now();
        }
    }
}

/// DRM card1 device implementation
pub struct Card1 {
    irqs: [Option<IrqRegistration>; RKNPU_MAX_CORES],
}

impl Card1 {
    /// Creates a new /dev/dri/card1 device and binds per-core NPU IRQs and
    /// scheduler wait-queue wakeup hooks when hardware is present.
    pub fn new() -> Card1 {
        let irqs = register_rknpu_irqs();
        match rknpu::register_scheduler_waker(wake_npu_scheduler_buckets) {
            Ok(()) => {
                NPU_SCHED_WAKER_REGISTERED.store(true, Ordering::Release);
                info!("card1: RKNPU scheduler WaitQueue waker registered");
            }
            Err(rknpu::Error::NotFound) => {
                NPU_SCHED_WAKER_REGISTERED.store(false, Ordering::Release);
            }
            Err(err) => {
                NPU_SCHED_WAKER_REGISTERED.store(false, Ordering::Release);
                warn!("card1: failed to register RKNPU scheduler WaitQueue waker: {err:?}");
            }
        }
        Self { irqs }
    }
}

impl Drop for Card1 {
    fn drop(&mut self) {
        NPU_SCHED_WAKER_REGISTERED.store(false, Ordering::Release);
        for (core_idx, slot) in self.irqs.iter_mut().enumerate() {
            if let Some(reg) = slot.take() {
                NPU_IRQ_ENABLED[core_idx].store(false, Ordering::Release);
                drop(reg);
            }
        }
    }
}

impl Default for Card1 {
    fn default() -> Self {
        Self::new()
    }
}

impl DeviceOps for Card1 {
    /// Reads data from the device (not supported for card1)
    fn read_at(&self, _buf: &mut [u8], _offset: u64) -> VfsResult<usize> {
        trace!("dri: read_at called");
        // card1 heap devices are not meant to be read directly
        Err(VfsError::InvalidInput)
    }

    /// Writes data to the device (not supported for card1)
    fn write_at(&self, _buf: &[u8], _offset: u64) -> VfsResult<usize> {
        trace!("dri: write_at called");
        // card1 heap devices are not meant to be written directly
        Err(VfsError::InvalidInput)
    }

    /// Handles ioctl commands for the device
    fn ioctl(&self, _current: &UserTaskRef, _cmd: u32, _arg: usize) -> VfsResult<usize> {
        // A bare device node has no per-open GEM namespace. Opens are wrapped
        // by `Card1File` below, which supplies the Linux `file->private_data`
        // equivalent and owns all handles visible to that open.
        Err(VfsError::NotATty)
    }

    /// Returns a reference to the object as Any for dynamic type checking
    fn as_any(&self) -> &dyn Any {
        self
    }

    /// Returns the node flags for the device
    fn flags(&self) -> NodeFlags {
        NodeFlags::NON_CACHEABLE
    }

    /// The node itself is not mappable because it has no open-file handle
    /// namespace. `Card1File::device_mmap` performs the owned lookup.
    fn mmap(&self, _offset: u64, _length: u64) -> DeviceMmap {
        DeviceMmap::None
    }
}

/// True if `inner` is the `/dev/dri/card1` node.
pub(crate) fn is_card1_device(inner: &dyn Any) -> bool {
    inner.is::<Card1>()
}

/// Build the per-open card1 file. The returned `Arc` is shared by `dup` and
/// `fork`, so its GEM namespace has the same lifetime as the open file
/// description rather than a process id.
pub(crate) fn open_card1_file(
    file: ax_fs_ng::File,
    open_flags: u32,
) -> StarryResult<Arc<dyn FileLike>> {
    retry_deferred_gem_destroys();
    Ok(Arc::new(Card1File::new(KernelFile::new(file, open_flags))))
}

// Private read-only diagnostic ioctl: _IOR('N', 0x71, __u64[29]).
// One independent monitor fd per process. Its lifetime bounds registration;
// no driver lock is acquired by the reader, even on the single-lock baseline.
const READ_NPU_STATS: u32 = 0x80e8_4e71;
type NpuStats = [u64; 29];

// Private read-only device-level telemetry ioctl: _IOR('N', 0x72, __u64[18]).
// Atomic counters outside `Card1File::operation`, `MONITORS`, and
// deferred GEM cleanup; remains readable when the device is quarantined.
const READ_NPU_DEVICE_STATS: u32 = 0x8090_4e72;
type NpuDeviceStats = [u64; 18];

// Private read-only atomic OPP snapshot ioctl: _IOR('N', 0x73, __u64[6]).
// Serialized against transitions by `POWER_CONTROL` (outside `Card1File::operation`,
// `MONITORS`, and deferred GEM cleanup); unprivileged read-only matching
// `GetFreq`/`GetVolt` so callers can query `(hz, uv, read_margin)` atomically
// without tearing across concurrent governor transitions.
const READ_NPU_OPP: u32 = 0x8030_4e73;
type NpuOppState = [u64; 6];

fn encode_opp_state(s: rknpu::OppSnapshot) -> NpuOppState {
    [
        u64::from(s.hz),
        u64::from(s.uv),
        u64::from(s.read_margin),
        u64::from(s.max_hz),
        s.seq,
        u64::from(s.flags),
    ]
}

fn fetch_live_opp_snapshot() -> Result<rknpu::OppSnapshot, rknpu::Error> {
    #[cfg(target_arch = "aarch64")]
    let _guard = POWER_CONTROL.lock();
    rknpu::opp_snapshot()
}

fn encode_device_stats(s: rknpu::TelemetrySnapshot) -> NpuDeviceStats {
    [
        s.submit_total,
        s.submit_ok,
        s.busy_rejects,
        s.wait_contentions,
        s.wait_ns_total,
        s.timeout_recoveries,
        s.shared_reset_skips,
        u64::from(s.max_concurrent_cores),
        s.per_core_jobs[0],
        s.per_core_jobs[1],
        s.per_core_jobs[2],
        s.per_core_completed[0],
        s.per_core_completed[1],
        s.per_core_completed[2],
        s.per_core_busy_ns[0],
        s.per_core_busy_ns[1],
        s.per_core_busy_ns[2],
        u64::from(s.quarantined),
    ]
}

#[allow(clippy::too_many_arguments)]
fn dispatch_card1_ioctl<F, G, O, H, LLock, GGuard, L>(
    cmd: u32,
    arg: usize,
    has_cap_rawio: F,
    fetch_snapshot: G,
    fetch_opp: O,
    copy_out: H,
    acquire_operation_lock: LLock,
    legacy_locked: L,
) -> StarryResult<usize>
where
    F: FnOnce() -> bool,
    G: FnOnce() -> Option<rknpu::TelemetrySnapshot>,
    O: FnOnce() -> Result<rknpu::OppSnapshot, rknpu::Error>,
    H: FnOnce(&[u8]) -> Result<(), VfsError>,
    LLock: FnOnce() -> GGuard,
    L: FnOnce() -> StarryResult<usize>,
{
    if arg == 0 {
        return Err(StarryError::BadAddress);
    }
    if cmd == READ_NPU_DEVICE_STATS {
        if !has_cap_rawio() {
            return Err(VfsError::OperationNotPermitted.into());
        }
        let snapshot = fetch_snapshot().ok_or(VfsError::NotFound)?;
        let encoded = encode_device_stats(snapshot);
        copy_out(bytemuck::bytes_of(&encoded))?;
        return Ok(0);
    }
    if cmd == READ_NPU_OPP {
        let opp = fetch_opp().map_err(map_rknpu_err)?;
        let encoded = encode_opp_state(opp);
        copy_out(bytemuck::bytes_of(&encoded))?;
        return Ok(0);
    }
    let _operation = acquire_operation_lock();
    legacy_locked()
}
static MONITORS: Mutex<BTreeMap<usize, NpuStats>> = Mutex::new(BTreeMap::new());
static ACTIVE_MONITORS: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

#[derive(Clone, Copy)]
#[repr(usize)]
enum Call {
    Layout  = 0,
    Lookup  = 2,
    Submit  = 4,
    Gem     = 6,
    Cleanup = 8,
}

fn record_request(s: &mut NpuStats, args: &RknpuSubmit) {
    let timeout = u64::from(args.timeout);
    s[24] |= u64::from(args.flags);
    s[25] |= u64::from(args.core_mask);
    s[26] = if s[28] == 0 {
        timeout
    } else {
        s[26].min(timeout)
    };
    s[27] = s[27].max(timeout);
    s[28] += 1;
}

fn account(
    stats: &mut NpuStats,
    op: Call,
    err: Option<rknpu::Error>,
    mask: u32,
    wait: Option<u64>,
) {
    stats[op as usize] += 1;
    if err == Some(rknpu::Error::Busy) {
        stats[op as usize + 1] += 1;
    }
    if matches!(op, Call::Submit) {
        if err.is_none() {
            stats[10] += 1;
            stats[11] |= u64::from(mask);
        }
        if let Some(ns) = wait {
            stats[12] += 1;
            stats[13] = stats[13].saturating_add(ns);
        }
        stats[14] += u64::from(err == Some(rknpu::Error::TimedOut));
        stats[15] += u64::from(err == Some(rknpu::Error::Quarantined));
    }
}

// Count at the first driver return, before card1 filters lookup failures
// or maps errno. Never hold MONITORS across device operations or user copies.
fn observed<T>(
    op: Call,
    result: Result<T, rknpu::Error>,
    mask: u32,
    wait: Option<u64>,
) -> Result<T, rknpu::Error> {
    if ACTIVE_MONITORS.load(core::sync::atomic::Ordering::Acquire) != 0
        && let Ok(Some(task)) = crate::task::try_current_user_task()
    {
        let pid = task.as_thread().proc_data.proc.pid().get() as usize;
        if let Some(stats) = MONITORS.lock().get_mut(&pid) {
            account(stats, op, result.as_ref().err().copied(), mask, wait);
        }
    }
    result
}

// Only the power endpoint uses this sleepable lock. No GEM, submit, or
// descriptor teardown path waits for the governor's I2C transactions.
#[cfg(target_arch = "aarch64")]
static POWER_CONTROL: Mutex<()> = Mutex::new(());

#[cfg(target_arch = "aarch64")]
fn start_governor(worker: rknpu::GovernorWorker) -> Result<(), rknpu::Error> {
    crate::task::kernel_thread_builder("rknpu-governor".into())
        .spawn(move || {
            loop {
                crate::task::sleep(core::time::Duration::from_millis(100));
                let result = {
                    let _guard = POWER_CONTROL.lock();
                    rknpu::poll_power(&worker)
                };
                if let Err(error) = result {
                    warn!("rknpu governor stopped: {error:?}");
                    break;
                }
            }
        })
        .map(|handle| handle.detach())
        .map_err(|_| rknpu::Error::NoMemory)
}

fn dispatch_action(kind: RknpuAction, value: u32) -> Result<u32, rknpu::Error> {
    #[cfg(target_arch = "aarch64")]
    if matches!(
        kind,
        RknpuAction::SetFreq | RknpuAction::GetFreq | RknpuAction::GetVolt
    ) {
        let _guard = POWER_CONTROL.lock();
        if kind == RknpuAction::SetFreq {
            return rknpu::request_power(value, start_governor);
        }
        return rknpu::action(kind);
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = value;
    rknpu::action(kind)
}

type PrimeBacking = dyn Any + Send + Sync;

struct HandleEntry {
    // The global GEM owns one strong reference. This weak identity shares its
    // lifetime with the local handle and is removed by close, rollback or drain.
    prime: Option<Weak<PrimeBacking>>,
    global_handle: u32,
    cpu_base: u64,
    size: usize,
}

/// Per-open GEM handle namespace with an allocation-free CPU-range index.
///
/// Each owned or imported GEM buffer has an immutable `(cpu_base, size)` over
/// its lifetime. Indexing those ranges locally lets `MEM_SYNC` and `load_tasks`
/// verify ownership and resolve the target global handle in O(log N) time
/// without allocating a handle `Vec` or repeatedly locking the global GEM pool.
struct HandleTable {
    entries: BTreeMap<u32, HandleEntry>,
    /// Distinct allocations can share an address. PRIME verifies backing identity
    /// within the exact-base range instead of using the address as a unique key.
    cpu_ranges: BTreeMap<(u64, u32), (usize, u32)>,
    max_size: usize,
    next_handle: u32,
}

impl HandleTable {
    fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
            cpu_ranges: BTreeMap::new(),
            max_size: 0,
            next_handle: 1,
        }
    }

    fn insert(&mut self, global_handle: u32, cpu_base: u64, size: usize) -> VfsResult<u32> {
        for _ in 0..=u32::MAX {
            let handle = self.next_handle;
            self.next_handle = handle.wrapping_add(1);
            if handle == 0 || self.entries.contains_key(&handle) {
                continue;
            }
            self.entries.insert(
                handle,
                HandleEntry {
                    prime: None,
                    global_handle,
                    cpu_base,
                    size,
                },
            );
            self.cpu_ranges
                .insert((cpu_base, handle), (size, global_handle));
            self.max_size = self.max_size.max(size);
            return Ok(handle);
        }
        Err(VfsError::NoMemory)
    }

    fn prime_handle(&self, base: u64, size: usize, backing: &Weak<PrimeBacking>) -> Option<u32> {
        self.cpu_ranges
            .range((base, 0)..=(base, u32::MAX))
            .find_map(|(&(_, local), &(len, _))| {
                (len == size && self.entries.get(&local)?.prime.as_ref()?.ptr_eq(backing))
                    .then_some(local)
            })
    }

    fn global_handle(&self, handle: u32) -> VfsResult<u32> {
        self.entries
            .get(&handle)
            .map(|entry| entry.global_handle)
            .ok_or(VfsError::InvalidInput)
    }

    fn remove(&mut self, handle: u32) -> VfsResult<u32> {
        let entry = self.entries.remove(&handle).ok_or(VfsError::InvalidInput)?;
        self.cpu_ranges.remove(&(entry.cpu_base, handle));
        if entry.size == self.max_size {
            self.max_size = self
                .entries
                .values()
                .map(|item| item.size)
                .max()
                .unwrap_or(0);
        }
        Ok(entry.global_handle)
    }

    fn global_handles(&self) -> Vec<u32> {
        self.entries
            .values()
            .map(|entry| entry.global_handle)
            .collect()
    }

    fn drain_global_handles(&mut self) -> Vec<u32> {
        self.cpu_ranges.clear();
        self.max_size = 0;
        core::mem::take(&mut self.entries)
            .into_values()
            .map(|entry| entry.global_handle)
            .collect()
    }

    fn find_cpu_range(&self, address: u64, offset: u64, length: u64) -> Option<u32> {
        if self.max_size == 0 {
            return None;
        }
        for (&(base, _local), &(size, global_handle)) in
            self.cpu_ranges.range(..=(address, u32::MAX)).rev()
        {
            let address_offset = address - base;
            if address_offset >= self.max_size as u64 {
                break;
            }
            if base.checked_add(size as u64).is_none() || address_offset >= size as u64 {
                continue;
            }
            let Some(total_offset) = address_offset.checked_add(offset) else {
                continue;
            };
            if range_contains(0, size, total_offset, length) {
                return Some(global_handle);
            }
        }
        None
    }
}

struct Card1File {
    monitor_pid: Mutex<Option<usize>>,
    base: KernelFile,
    owner: GemOwner,
    /// Local handles are translated to global driver handles. This prevents a
    /// handle obtained from another card1 open from reaching the NPU GEM pool.
    handles: Mutex<HandleTable>,
    /// Serializes operations that validate and then use a GEM buffer. In
    /// particular, `MemDestroy` cannot free a buffer between submit validation
    /// and programming its DMA address.
    operation: Mutex<()>,
    waits: SubmitWaitState,
}

const RKNPU_CORE_MASKS: [u32; 3] = [RKNPU_CORE0_MASK, RKNPU_CORE1_MASK, RKNPU_CORE2_MASK];

impl Card1File {
    fn new(base: KernelFile) -> Self {
        Self {
            monitor_pid: Mutex::new(None),
            base,
            owner: GemOwner::default(),
            handles: Mutex::new(HandleTable::new()),
            operation: Mutex::new(()),
            waits: SubmitWaitState {
                prefer_short_wait: NPU_IRQ_ENABLED[0].load(Ordering::Acquire)
                    && rknpu::preferred_irq_cpu(0).is_some(),
                ..Default::default()
            },
        }
    }

    fn add_handle(&self, global_handle: u32, cpu_base: u64, size: usize) -> VfsResult<u32> {
        self.handles.lock().insert(global_handle, cpu_base, size)
    }

    fn global_handle(&self, handle: u32) -> VfsResult<u32> {
        self.handles.lock().global_handle(handle)
    }

    fn remove_handle(&self, handle: u32) -> VfsResult<u32> {
        self.handles.lock().remove(handle)
    }

    fn exported_gem_buffer(&self, handle: u32) -> StarryResult<ExportedGemBuffer> {
        let global_handle = self.global_handle(handle)?;
        exported_gem_buffer(global_handle)
    }

    fn find_cpu_range(&self, address: u64, offset: u64, length: u64) -> Option<u32> {
        self.handles.lock().find_cpu_range(address, offset, length)
    }

    fn submit_task_span(
        args: &RknpuSubmit,
        core_mask: u32,
        max_tasks: usize,
    ) -> VfsResult<(usize, usize)> {
        let mut first = usize::MAX;
        let mut end = 0usize;
        let mut add_range = |start: u32, number: u32| -> VfsResult<()> {
            if number == 0 {
                return Ok(());
            }
            let start = start as usize;
            let range_end = start
                .checked_add(number as usize)
                .ok_or(VfsError::InvalidData)?;
            first = first.min(start);
            end = end.max(range_end);
            Ok(())
        };

        let active_core_count = Self::active_core_count(core_mask);
        for subcore_idx in Self::active_subcore_task_indices(core_mask) {
            let subcore = args
                .subcore_task
                .get(subcore_idx)
                .ok_or(VfsError::InvalidData)?;
            if subcore.task_number != 0 {
                add_range(subcore.task_start, subcore.task_number)?;
            } else if active_core_count == 1 && args.task_number != 0 {
                add_range(args.task_start, args.task_number)?;
            } else {
                return Err(VfsError::InvalidData);
            }
        }
        if first == usize::MAX || end.checked_sub(first).is_none_or(|len| len > max_tasks) {
            return Err(VfsError::InvalidData);
        }
        Ok((first, end))
    }

    fn active_core_count(core_mask: u32) -> usize {
        RKNPU_CORE_MASKS
            .into_iter()
            .filter(|core_bit| core_mask & core_bit != 0)
            .count()
    }

    fn active_subcore_task_indices(core_mask: u32) -> impl Iterator<Item = usize> {
        let active_core_count = Self::active_core_count(core_mask);
        RKNPU_CORE_MASKS
            .into_iter()
            .enumerate()
            .filter_map(move |(core_idx, core_bit)| {
                (core_mask & core_bit != 0).then_some(if active_core_count == 3 {
                    // This is the layout consumed by rockchip-npu::submit_ioctrl:
                    // three-core submissions use slots 2..=4, while one- and
                    // two-core submissions use the corresponding core slots.
                    core_idx + 2
                } else {
                    core_idx
                })
            })
    }

    fn load_tasks(
        &self,
        args: &RknpuSubmit,
        core_mask: u32,
        max_tasks: usize,
    ) -> VfsResult<(usize, Vec<RknpuTask>)> {
        let (first, end) = Self::submit_task_span(args, core_mask, max_tasks)?;
        let task_size = mem::size_of::<RknpuTask>();
        let byte_offset = first.checked_mul(task_size).ok_or(VfsError::BadAddress)?;
        let byte_len = (end - first)
            .checked_mul(task_size)
            .ok_or(VfsError::BadAddress)?;
        let task_addr = (args.task_obj_addr as usize)
            .checked_add(byte_offset)
            .ok_or(VfsError::BadAddress)?;
        if task_addr == 0 {
            return Err(VfsError::BadAddress);
        }

        if self
            .find_cpu_range(args.task_obj_addr, byte_offset as u64, byte_len as u64)
            .is_none()
        {
            return Err(VfsError::BadAddress);
        }
        // SAFETY: task_addr is within a GEM owned by this open description;
        // the ioctl operation mutex prevents its destruction for this call.
        // Snapshot bytewise without creating a reference to userspace-shared
        // storage. Descriptor fields are decoded and validated from the copy.
        let bytes: Vec<u8> = (0..byte_len)
            .map(|offset| unsafe { core::ptr::read_volatile((task_addr as *const u8).add(offset)) })
            .collect();
        let mut tasks = Vec::with_capacity(end - first);
        for bytes in bytes.chunks_exact(task_size) {
            // `RknpuTask` is `repr(C, packed)` and contains integer fields only.
            // The source is an initialized kernel-owned byte vector, so an
            // unaligned read is the exact operation needed to decode the ABI.
            let task = unsafe { core::ptr::read_unaligned(bytes.as_ptr().cast::<RknpuTask>()) };
            tasks.push(task);
        }
        Ok((first, tasks))
    }

    fn validate_submit_dma(
        &self,
        args: &RknpuSubmit,
        tasks: &[RknpuTask],
        task_bytes: u64,
    ) -> VfsResult<()> {
        // The per-open operation mutex pins this handle set throughout submit.
        // Resolve its immutable DMA extents once; every command still receives
        // the same checked containment test against buffers owned by this file.
        let handles = self.handles.lock().global_handles();
        let mut buffers = Vec::with_capacity(handles.len());
        for handle in handles {
            match observed(Call::Lookup, rknpu::buffer_info(handle), 0, None) {
                Ok(info) => buffers.push(info),
                Err(rknpu::Error::NotFound) => continue,
                Err(err) => return Err(map_rknpu_err(err)),
            }
        }
        let contains = |address, length| {
            buffers
                .iter()
                .any(|info| range_contains(info.dma_addr, info.size, address, length))
        };
        if args.task_base_addr != 0
            && !task_base_addr_is_valid(
                args.task_base_addr,
                contains(args.task_base_addr, task_bytes),
            )
        {
            return Err(VfsError::InvalidData);
        }
        for task in tasks {
            let command_bytes = (task.regcfg_amount as u64)
                .checked_mul(mem::size_of::<u64>() as u64)
                .ok_or(VfsError::InvalidData)?;
            if command_bytes == 0
                || task.regcmd_addr > u32::MAX as u64
                || !contains(task.regcmd_addr, command_bytes)
            {
                return Err(VfsError::InvalidData);
            }
        }
        Ok(())
    }

    fn handle_submit(&self, current: &UserTaskRef, args: &mut RknpuSubmit) -> VfsResult<()> {
        // Raw vendor command streams carry arbitrary DMA addresses. Match the
        // existing RGA raw-address boundary: authorize the current caller on
        // every ioctl, including descriptors inherited before dropping caps.
        if !current.as_thread().cred().has_cap_sys_rawio() {
            return Err(VfsError::OperationNotPermitted);
        }
        let (core_mask, max_tasks) =
            observed(Call::Layout, rknpu::submit_layout(args.core_mask), 0, None)
                .map_err(map_rknpu_err)?;
        let (first, mut tasks) = self.load_tasks(args, core_mask, max_tasks)?;
        let task_bytes = (tasks.len() as u64)
            .checked_mul(mem::size_of::<RknpuTask>() as u64)
            .ok_or(VfsError::BadAddress)?;
        self.validate_submit_dma(args, &tasks, task_bytes)?;

        let mut driver_args = *args;
        driver_args.core_mask = core_mask;
        let active_core_count = Self::active_core_count(core_mask);
        let mut active_subcore_indices = Self::active_subcore_task_indices(core_mask).peekable();
        let only_active_subcore_idx = active_subcore_indices
            .peek()
            .copied()
            .ok_or(VfsError::InvalidData)?;
        if active_core_count == 1
            && driver_args.task_number != 0
            && driver_args.subcore_task[only_active_subcore_idx].task_number == 0
        {
            driver_args.task_start = driver_args
                .task_start
                .checked_sub(first as u32)
                .ok_or(VfsError::InvalidData)?;
        }
        for subcore_idx in active_subcore_indices {
            let subcore = &mut driver_args.subcore_task[subcore_idx];
            if subcore.task_number != 0 {
                subcore.task_start = subcore
                    .task_start
                    .checked_sub(first as u32)
                    .ok_or(VfsError::InvalidData)?;
            }
        }
        let mut admission = rknpu::Admission::default();
        let mut waiter = Card1SubmitWaiter::new(&self.waits);
        // SAFETY: CAP_SYS_RAWIO above authorizes physical-memory access. The
        // per-open operation mutex pins all owned GEM handles across validation,
        // submission and synchronous completion/recovery; tasks is a snapshot.
        let result = unsafe {
            rknpu::submit_rawio_blocking(&mut driver_args, &mut tasks, &mut waiter, &mut admission)
        };
        if let Some(delay) = admission.handoff_ns {
            FIFO_WAITS.record_delay(delay);
        }
        if (admission.queue_timeout || admission.fault)
            && ACTIVE_MONITORS.load(core::sync::atomic::Ordering::Acquire) != 0
        {
            let pid = current.as_thread().proc_data.proc.pid().get() as usize;
            if let Some(s) = MONITORS.lock().get_mut(&pid) {
                s[21] += u64::from(admission.queue_timeout);
                if admission.fault {
                    s[22] += 1;
                    s[23] |= u64::from(core_mask);
                }
            }
        }
        observed(
            Call::Submit,
            result,
            core_mask,
            admission.queued.then_some(admission.wait_ns),
        )
        .map_err(map_rknpu_err)?;
        args.task_counter = driver_args.task_counter;
        args.hw_elapse_time = driver_args.hw_elapse_time;

        let task_addr = (args.task_obj_addr as usize)
            .checked_add(
                first
                    .checked_mul(mem::size_of::<RknpuTask>())
                    .ok_or(VfsError::BadAddress)?,
            )
            .ok_or(VfsError::BadAddress)?;
        // Only interrupt feedback changes. Do not overwrite shared command
        // descriptors with the earlier snapshot after hardware completion.
        for (index, task) in tasks.iter().enumerate() {
            let offset =
                index * mem::size_of::<RknpuTask>() + core::mem::offset_of!(RknpuTask, int_status);
            for (byte, value) in task.int_status.to_ne_bytes().into_iter().enumerate() {
                // SAFETY: load_tasks validated this complete owned GEM span,
                // and the same operation mutex is still held. Volatile byte
                // stores do not require aligned/shared Rust references.
                unsafe {
                    core::ptr::write_volatile((task_addr as *mut u8).add(offset + byte), value)
                };
            }
        }
        Ok(())
    }

    fn ioctl_locked(&self, current: &UserTaskRef, cmd: u32, arg: usize) -> StarryResult<usize> {
        if cmd == READ_NPU_STATS {
            if !current.as_thread().cred().has_cap_sys_rawio() {
                return Err(VfsError::OperationNotPermitted.into());
            }
            let pid = current.as_thread().proc_data.proc.pid().get() as usize;
            let snapshot = {
                let mut owner = self.monitor_pid.lock();
                let mut table = MONITORS.lock();
                if owner.is_none() && !table.contains_key(&pid) {
                    table.insert(pid, [0; 29]);
                    *owner = Some(pid);
                    ACTIVE_MONITORS.fetch_add(1, core::sync::atomic::Ordering::Release);
                }
                if *owner != Some(pid) {
                    return Err(VfsError::ResourceBusy.into());
                }
                table[&pid]
            };
            copy_to_user(current, arg, bytemuck::bytes_of(&snapshot))?;
            return Ok(0);
        }
        retry_deferred_gem_destroys();
        let nr = ioctl_nr(cmd);
        debug!("card1: cmd {cmd:#x}, nr {nr:#x}, arg {arg:#x}");
        if is_driver_ioctl(nr) {
            let op = RknpuCmd::try_from(nr).map_err(|_| StarryError::NotATty)?;
            let is_submit = matches!(op, RknpuCmd::Submit);
            let result = self.rknpu_driver_ioctl(current, op, arg);
            if is_submit && ACTIVE_MONITORS.load(core::sync::atomic::Ordering::Acquire) != 0 {
                let pid = current.as_thread().proc_data.proc.pid().get() as usize;
                if let Some(s) = MONITORS.lock().get_mut(&pid) {
                    s[16] += 1;
                    match &result {
                        Ok(_) => s[17] += 1,
                        Err(VfsError::ResourceBusy) => s[18] += 1,
                        Err(VfsError::AlreadyExists) => s[19] += 1,
                        Err(VfsError::TimedOut) => s[20] += 1,
                        _ => {}
                    }
                }
            }
            return Ok(result?);
        }

        if nr > MAX_IOCTL_NR {
            return Err(StarryError::NotATty);
        }
        let mut stack_data = AlignedIoctlData([0u8; STACK_DATA_SIZE]);
        let in_size = io_size(cmd) as usize;
        if in_size > stack_data.0.len() {
            return Err(StarryError::InvalidInput);
        }
        copy_from_user(current, &mut stack_data.0[..in_size], arg)?;
        let mut prime_rollback = None;
        match nr {
            DRM_IOCTL_VERSION_NR => drm_version(current, &mut stack_data.0)?,
            DRM_IOCTL_GET_UNIQUE_NR => drm_get_unique(&mut stack_data.0)?,
            DRM_IOCTL_GEM_CLOSE_NR => {
                if in_size < mem::size_of::<DrmGemClose>() {
                    return Err(VfsError::InvalidInput.into());
                }
                self.drm_gem_close_ioctl(&stack_data.0)?;
                // `DRM_IOCTL_GEM_CLOSE` is `_IOW` (write-only input); never
                // write back to userspace after destroying the handle.
                return Ok(0);
            }
            DRM_IOCTL_GEM_FLINK_NR => {
                drm_gem_flink_ioctl(&mut stack_data.0)?;
            }
            DRM_IOCTL_PRIME_HANDLE_TO_FD_NR => {
                prime_rollback = Some(self.drm_prime_handle_to_fd_ioctl(&mut stack_data.0)?);
            }
            DRM_IOCTL_PRIME_FD_TO_HANDLE_NR => {
                prime_rollback = self.drm_prime_fd_to_handle_ioctl(&mut stack_data.0)?;
            }
            _ => return Err(VfsError::NotATty.into()),
        }
        // PRIME handlers publish an fd or local GEM handle before this common
        // copy-back. The guard remains armed until the user-visible result has
        // been copied successfully, so a bad output pointer cannot commit a
        // resource that userspace never received.
        if drm_ioctl_reads_back(cmd) {
            copy_to_user(current, arg, &stack_data.0[..in_size])?;
        }
        if let Some(rollback) = prime_rollback {
            rollback.commit();
        }
        Ok(0)
    }
}

/// Return whether a DRM ioctl command carries `_IOC_READ` (bit 31) and therefore
/// expects kernel-to-user copy-back of its argument struct.
const fn drm_ioctl_reads_back(cmd: u32) -> bool {
    ((cmd >> 30) & 2) != 0
}

/// Return whether `[address, address + length)` is fully contained in a GEM
/// buffer. All arithmetic is checked because both values originate in ioctl
/// data and are later programmed into a device-visible address register.
fn range_contains(base: u64, size: usize, address: u64, length: u64) -> bool {
    let Some(buffer_end) = base.checked_add(size as u64) else {
        return false;
    };
    let Some(end) = address.checked_add(length) else {
        return false;
    };
    address >= base && end <= buffer_end
}

fn task_base_addr_is_valid(address: u64, dma_range_valid: bool) -> bool {
    address == 0 || (address <= u32::MAX as u64 && dma_range_valid)
}

impl FileLike for Card1File {
    fn validate_write_access(&self) -> StarryResult {
        self.base.validate_write_access()
    }

    fn read(&self, dst: &mut IoDst) -> StarryResult<usize> {
        self.base.read(dst)
    }

    fn write(&self, src: &mut IoSrc) -> StarryResult<usize> {
        self.base.write(src)
    }

    fn stat(&self) -> StarryResult<Kstat> {
        self.base.stat()
    }

    fn path(&self) -> Cow<'_, str> {
        self.base.path()
    }

    fn ioctl(&self, current: &UserTaskRef, cmd: u32, arg: usize) -> StarryResult<usize> {
        dispatch_card1_ioctl(
            cmd,
            arg,
            || current.as_thread().cred().has_cap_sys_rawio(),
            rknpu::telemetry_snapshot,
            fetch_live_opp_snapshot,
            |bytes| copy_to_user(current, arg, bytes),
            || self.operation.lock(),
            || self.ioctl_locked(current, cmd, arg),
        )
    }

    fn device_mmap(&self, offset: u64, _length: u64) -> StarryResult<DeviceMmap> {
        let _operation = self.operation.lock();
        retry_deferred_gem_destroys();
        let handle = map_handle_from_offset(offset).ok_or(StarryError::InvalidInput)?;
        Ok(self
            .exported_gem_buffer(handle)?
            .device_mmap_kind_resolved())
    }

    fn open_flags(&self) -> u32 {
        self.base.open_flags()
    }

    fn nonblocking(&self) -> bool {
        self.base.nonblocking()
    }

    fn set_nonblocking(&self, nonblocking: bool) -> StarryResult {
        self.base.set_nonblocking(nonblocking)
    }
}

impl Pollable for Card1File {
    /// The engine is driven synchronously inside `ioctl`, so the fd is always ready.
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

impl Card1File {
    fn rknpu_driver_ioctl(
        &self,
        current: &UserTaskRef,
        op: RknpuCmd,
        arg: usize,
    ) -> VfsResult<usize> {
        debug!("rknpu_driver_ioctl: op = {:?}", op);
        match op {
            RknpuCmd::Submit => {
                let mut submit_args = RknpuSubmit::default();
                copy_from_user(current, bytemuck::bytes_of_mut(&mut submit_args), arg)?;
                // Observe caller values before layout normalization or error mapping.
                if ACTIVE_MONITORS.load(core::sync::atomic::Ordering::Acquire) != 0 {
                    let pid = current.as_thread().proc_data.proc.pid().get() as usize;
                    if let Some(s) = MONITORS.lock().get_mut(&pid) {
                        record_request(s, &submit_args);
                    }
                }
                let submit_result = self.handle_submit(current, &mut submit_args);
                copy_to_user(current, arg, bytemuck::bytes_of(&submit_args))?;
                submit_result?;
            }
            RknpuCmd::MemCreate => {
                let mut mem_create_args = RknpuMemCreate::default();
                copy_from_user(current, bytemuck::bytes_of_mut(&mut mem_create_args), arg)?;
                if mem_create_args.handle != 0 {
                    // `librknnrt.so` (`rknn_create_mem_from_fd` -> `rknn_set_io_mem`)
                    // follows `DRM_IOCTL_PRIME_FD_TO_HANDLE` with `RKNPU_MEM_CREATE`
                    // passing the imported handle (often with `size == 0`) to query
                    // `(size, obj_addr, dma_addr)` without allocating a new GEM.
                    resolve_existing_mem_create(
                        &self.handles.lock(),
                        &mut mem_create_args,
                        |global_handle| {
                            observed(Call::Lookup, rknpu::buffer_info(global_handle), 0, None)
                        },
                    )?;
                    copy_to_user(current, arg, bytemuck::bytes_of(&mem_create_args))?;
                    return Ok(0);
                }
                observed(
                    Call::Gem,
                    rknpu::mem_create(&self.owner, &mut mem_create_args),
                    0,
                    None,
                )
                .map_err(map_rknpu_err)?;
                let global_handle = mem_create_args.handle;
                let Ok(size) = usize::try_from(mem_create_args.sram_size) else {
                    destroy_gem_or_defer(global_handle);
                    return Err(VfsError::InvalidData);
                };
                let local_handle =
                    match self.add_handle(global_handle, mem_create_args.obj_addr, size) {
                        Ok(handle) => handle,
                        Err(error) => {
                            destroy_gem_or_defer(global_handle);
                            return Err(error);
                        }
                    };
                mem_create_args.handle = local_handle;
                if let Err(error) = copy_to_user(current, arg, bytemuck::bytes_of(&mem_create_args))
                {
                    let global_handle = self.remove_handle(local_handle)?;
                    destroy_gem_or_defer(global_handle);
                    return Err(error);
                }
            }
            RknpuCmd::MemMap => {
                let mut mem_map = RknpuMemMap::default();
                copy_from_user(current, bytemuck::bytes_of_mut(&mut mem_map), arg)?;
                self.global_handle(mem_map.handle)?;
                mem_map.offset = (mem_map.handle as u64) << PAGE_SHIFT;
                copy_to_user(current, arg, bytemuck::bytes_of(&mem_map))?;
            }
            RknpuCmd::MemDestroy => {
                let mut mem_destroy = RknpuMemDestroy::default();
                copy_from_user(current, bytemuck::bytes_of_mut(&mut mem_destroy), arg)?;
                self.destroy_local_handle(mem_destroy.handle)?;
            }
            RknpuCmd::MemSync => {
                let mut mem_sync = RknpuMemSync::default();
                copy_from_user(current, bytemuck::bytes_of_mut(&mut mem_sync), arg)?;
                let Some(global_handle) =
                    self.find_cpu_range(mem_sync.obj_addr, mem_sync.offset, mem_sync.size)
                else {
                    return Err(VfsError::InvalidData);
                };
                observed(
                    Call::Gem,
                    rknpu::mem_sync_handle(global_handle, &mut mem_sync),
                    0,
                    None,
                )
                .map_err(map_rknpu_err)?;
                copy_to_user(current, arg, bytemuck::bytes_of(&mem_sync))?;
            }
            RknpuCmd::Action => {
                let mut action = RknpuUserAction { flags: 0, value: 0 };
                copy_from_user(current, bytemuck::bytes_of_mut(&mut action), arg)?;
                let action_kind = decode_rknpu_action(action.flags)?;
                if matches!(action_kind, RknpuAction::SetFreq | RknpuAction::SetVolt)
                    && !current.as_thread().cred().has_cap_sys_rawio()
                {
                    return Err(VfsError::OperationNotPermitted);
                }
                action.value = observed(
                    Call::Gem,
                    dispatch_action(action_kind, action.value),
                    0,
                    None,
                )
                .map_err(map_rknpu_err)?;
                copy_to_user(current, arg, bytemuck::bytes_of(&action))?;
            }
        }
        Ok(0)
    }

    fn destroy_local_handle(&self, local_handle: u32) -> VfsResult<()> {
        destroy_local_handle_in(&mut self.handles.lock(), local_handle, |global_handle| {
            observed(Call::Gem, rknpu::mem_destroy(global_handle), 0, None)
        })
    }

    fn drm_gem_close_ioctl(&self, data: &[u8]) -> VfsResult<()> {
        let req = unsafe { *(data.as_ptr() as *const DrmGemClose) };
        self.destroy_local_handle(req.handle)
    }

    fn drm_prime_handle_to_fd_ioctl(&self, data: &mut [u8]) -> VfsResult<PrimeRollback<'_>> {
        let data = unsafe { &mut *(data.as_mut_ptr() as *mut DrmPrimeHande) };
        let exported = self
            .exported_gem_buffer(data.handle)
            .map_err(|_| VfsError::NotFound)?;
        // Importing an fd exported by this same DRM open must also round-trip
        // to its original local handle, including for native GEM allocations.
        self.handles
            .lock()
            .entries
            .get_mut(&data.handle)
            .ok_or(VfsError::NotFound)?
            .prime = Some(Arc::downgrade(&exported.retainer));
        let exported: Arc<dyn FileLike> = Arc::new(exported);
        data.fd = add_file_like(exported.clone(), prime_fd_cloexec(data.flags))
            .map_err(|_| VfsError::NoMemory)?;
        Ok(PrimeRollback::new_fd(data.fd, exported))
    }

    fn drm_prime_fd_to_handle_ioctl(
        &self,
        data: &mut [u8],
    ) -> VfsResult<Option<PrimeRollback<'_>>> {
        let req = unsafe { &mut *(data.as_mut_ptr() as *mut DrmPrimeHande) };
        let buf = resolve_any_contiguous_dmabuf(req.fd).ok_or(VfsError::InvalidInput)?;
        let (local, created) = import_prime(
            || self.handles.lock(),
            &*buf,
            |cpu_base, size, backing| {
                let flags = match buf.dma_coherency() {
                    DmaCoherencyKind::Cached => RKNPU_MEM_CACHEABLE,
                    DmaCoherencyKind::Coherent => 0,
                };
                let sync_ops = buf
                    .dma_sync_ops()
                    .map(|ops| Arc::new(DmaBufSyncAdapter(ops)) as Arc<dyn ImportedSyncOps>);
                observed(
                    Call::Gem,
                    rknpu::mem_import_with_sync(
                        buf.dma_phys_base() as u64,
                        cpu_base,
                        size,
                        flags,
                        backing,
                        sync_ops,
                    ),
                    0,
                    None,
                )
                .map_err(map_rknpu_err)
            },
            destroy_gem_or_defer,
        )?;
        req.handle = local;
        // A failed copyout may undo only a newly imported handle.
        Ok(created.map(|global| PrimeRollback::new_import(self, local, global)))
    }
}

/// The caller holds Card1File::operation from lookup through copyout, so
/// concurrent dup users cannot publish duplicate handles or race GEM_CLOSE.
/// As in DRM, repeated imports share a single close obligation.
fn import_prime<G: core::ops::DerefMut<Target = HandleTable>>(
    lock_handles: impl Fn() -> G,
    buf: &dyn ContiguousDmaBuf,
    create: impl FnOnce(usize, usize, Arc<PrimeBacking>) -> VfsResult<u32>,
    rollback: impl FnOnce(u32),
) -> VfsResult<(u32, Option<u32>)> {
    let base = buf.dma_cpu_base().ok_or(VfsError::InvalidInput)?;
    let size = buf.dma_size();
    let backing = buf.dma_retainer();
    let identity = Arc::downgrade(&backing);
    if let Some(local) = lock_handles().prime_handle(base as u64, size, &identity) {
        return Ok((local, None));
    }
    let global = create(base, size, backing)?;
    let mut table = lock_handles();
    let local = match table.insert(global, base as u64, size) {
        Ok(local) => local,
        Err(error) => {
            drop(table);
            rollback(global);
            return Err(error);
        }
    };
    table
        .entries
        .get_mut(&local)
        .expect("fresh GEM handle")
        .prime = Some(identity);
    Ok((local, Some(global)))
}

fn resolve_existing_mem_create(
    handles: &HandleTable,
    args: &mut RknpuMemCreate,
    lookup: impl FnOnce(u32) -> Result<GemBufferInfo, rknpu::Error>,
) -> VfsResult<()> {
    let global_handle = handles.global_handle(args.handle)?;
    let info = lookup(global_handle).map_err(map_rknpu_err)?;
    if args.size > info.size as u64 {
        return Err(VfsError::InvalidInput);
    }
    args.size = info.size as u64;
    args.obj_addr = info.obj_addr as u64;
    args.dma_addr = info.dma_addr;
    args.sram_size = 0;
    Ok(())
}

fn destroy_local_handle_in(
    handles: &mut HandleTable,
    local_handle: u32,
    destroy: impl FnOnce(u32) -> Result<(), rknpu::Error>,
) -> VfsResult<()> {
    let global_handle = handles.global_handle(local_handle)?;
    destroy(global_handle).map_err(map_rknpu_err)?;
    handles.remove(local_handle)?;
    Ok(())
}

struct DmaBufSyncAdapter(Arc<dyn DmaCacheSync>);

impl ImportedSyncOps for DmaBufSyncAdapter {
    fn prepare_for_device(&self, offset: usize, len: usize) {
        self.0.sync_for_device(offset, len);
    }

    fn complete_for_cpu(&self, offset: usize, len: usize) {
        self.0.sync_for_cpu(offset, len);
    }
}

struct GemSyncAdapter(Arc<dyn ImportedSyncOps>);

impl DmaCacheSync for GemSyncAdapter {
    fn sync_for_device(&self, offset: usize, len: usize) {
        self.0.prepare_for_device(offset, len);
    }

    fn sync_for_cpu(&self, offset: usize, len: usize) {
        self.0.complete_for_cpu(offset, len);
    }
}

enum PrimeRollbackAction<'a> {
    CloseFd {
        fd: i32,
        file: Arc<dyn FileLike>,
    },
    DestroyImportedGem {
        file: &'a Card1File,
        local_handle: u32,
        global_handle: u32,
    },
}

struct PrimeRollback<'a> {
    action: PrimeRollbackAction<'a>,
    committed: bool,
}

impl<'a> PrimeRollback<'a> {
    fn new_fd(fd: i32, file: Arc<dyn FileLike>) -> Self {
        Self {
            action: PrimeRollbackAction::CloseFd { fd, file },
            committed: false,
        }
    }

    fn new_import(file: &'a Card1File, local_handle: u32, global_handle: u32) -> Self {
        Self {
            action: PrimeRollbackAction::DestroyImportedGem {
                file,
                local_handle,
                global_handle,
            },
            committed: false,
        }
    }

    fn commit(mut self) {
        self.committed = true;
    }
}

impl Drop for PrimeRollback<'_> {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        match &self.action {
            PrimeRollbackAction::CloseFd { fd, file } => close_exported_fd(*fd, file),
            PrimeRollbackAction::DestroyImportedGem {
                file,
                local_handle,
                global_handle,
            } => match file.remove_handle(*local_handle) {
                Ok(removed) if removed == *global_handle => destroy_gem_or_defer(*global_handle),
                Ok(removed) => {
                    warn!(
                        "rknpu: PRIME rollback handle mismatch: local={local_handle}, \
                         expected={global_handle}, actual={removed}"
                    );
                    destroy_gem_or_defer(removed);
                    destroy_gem_or_defer(*global_handle);
                }
                Err(error) => {
                    // Keep the global allocation recoverable even if local
                    // bookkeeping has already been changed unexpectedly.
                    warn!(
                        "rknpu: PRIME rollback could not remove local handle {local_handle}: \
                         {error:?}"
                    );
                    defer_gem_destroy(*global_handle);
                }
            },
        }
    }
}

fn close_exported_fd(fd: i32, expected: &Arc<dyn FileLike>) {
    let removed = {
        let table = current_fd_table();
        let mut table = table.write();
        let matches = table
            .get(fd as usize)
            .is_some_and(|descriptor| Arc::ptr_eq(&descriptor.inner, expected));
        matches.then(|| table.remove(fd as usize)).flatten()
    };
    if let Some(descriptor) = removed {
        release_locks_on_close(descriptor);
    } else {
        // Another thread may have closed or reused the freshly exported fd;
        // its normal close path then owns the descriptor cleanup.
        warn!("rknpu: PRIME fd rollback skipped fd {fd} after descriptor changed");
    }
}

impl Drop for Card1File {
    fn drop(&mut self) {
        if let Some(pid) = self.monitor_pid.lock().take() {
            MONITORS.lock().remove(&pid);
            ACTIVE_MONITORS.fetch_sub(1, core::sync::atomic::Ordering::Release);
        }
        let handles = self.handles.lock().drain_global_handles();
        destroy_batch(handles, destroy_observed, defer_gem_destroy);
    }
}

fn enqueue_deferred_gem_destroy(pending: &mut Vec<u32>, handle: u32) {
    if !pending.contains(&handle) {
        pending.push(handle);
    }
}

fn defer_gem_destroy(handle: u32) {
    enqueue_deferred_gem_destroy(&mut DEFERRED_GEM_DESTROYS.lock(), handle);
}

fn destroy_observed(handle: u32) -> Result<(), rknpu::Error> {
    observed(Call::Cleanup, rknpu::mem_destroy(handle), 0, None)
}

fn destroy_gem_or_defer(handle: u32) {
    destroy_batch([handle], destroy_observed, defer_gem_destroy);
}

fn destroy_batch(
    handles: impl IntoIterator<Item = u32>,
    mut destroy: impl FnMut(u32) -> Result<(), rknpu::Error>,
    mut defer: impl FnMut(u32),
) {
    for handle in handles {
        match destroy(handle) {
            Ok(()) => {}
            Err(error @ (rknpu::Error::Busy | rknpu::Error::Quarantined)) => {
                warn!(
                    "rknpu: GEM destroy for handle {} deferred after {:?}",
                    handle, error
                );
                defer(handle);
            }
            Err(error) => warn!(
                "rknpu: GEM destroy for handle {} failed: {:?}",
                handle, error
            ),
        }
    }
}

fn retry_deferred_gem_destroys() {
    // Retry only the snapshot. Never hold the queue lock across the driver call.
    let pending = core::mem::take(&mut *DEFERRED_GEM_DESTROYS.lock());
    destroy_batch(pending, destroy_observed, defer_gem_destroy);
}

pub(crate) struct ExportedGemBuffer {
    name: DmaBufName,
    range: PhysAddrRange,
    cpu_base: usize,
    cache_policy: GemCachePolicy,
    sync_ops: Option<Arc<dyn ImportedSyncOps>>,
    /// Keeps the backing GEM allocation alive for as long as a mapping derived
    /// from this buffer exists, so a `MemDestroy` (or a closed source dma-buf fd)
    /// cannot free pages that are still mapped (use-after-free guard).
    retainer: Arc<dyn Any + Send + Sync>,
}

impl ExportedGemBuffer {
    #[cfg(all(test, not(axtest)))]
    fn new(
        range: PhysAddrRange,
        cache_policy: GemCachePolicy,
        retainer: Arc<dyn Any + Send + Sync>,
    ) -> Self {
        Self::with_sync(range, range.start.as_usize(), cache_policy, None, retainer)
    }

    fn with_sync(
        range: PhysAddrRange,
        cpu_base: usize,
        cache_policy: GemCachePolicy,
        sync_ops: Option<Arc<dyn ImportedSyncOps>>,
        retainer: Arc<dyn Any + Send + Sync>,
    ) -> Self {
        Self {
            name: DmaBufName::new(),
            range,
            cpu_base,
            cache_policy,
            sync_ops,
            retainer,
        }
    }

    pub(crate) fn sync(&self, flags: u64) -> StarryResult<()> {
        let adapter = self
            .sync_ops
            .as_ref()
            .map(|ops| GemSyncAdapter(ops.clone()));
        let sync_ref: Option<&dyn DmaCacheSync> = adapter.as_ref().map(|a| a as &dyn DmaCacheSync);
        validate_and_sync_dmabuf(flags, self.range.size(), sync_ref)
    }

    fn device_mmap_kind(&self) -> DeviceMmap {
        // Anchor the mapping to the backing allocation so it cannot be freed while
        // still mapped. Select `PhysicalCached` whenever the backing memory is
        // cacheable (`sync_ops.is_some()`, which covers all `OwnedGem`s backed by
        // cached `ContiguousArray` RAM — even with `NonCacheable`/`WriteCombine`
        // flags — as well as re-exported cached DMA-BUFs) to prevent ARM64
        // mismatched Normal-WB vs Uncached PTE aliases on the same physical pages.
        // Only truly DMA-coherent / uncached backings (`sync_ops.is_none()`, e.g.
        // a re-exported `DmaBufFile`) use `DeviceMmap::Physical`.
        let anchor = Some(self.retainer.clone());
        if self.dma_coherency() == DmaCoherencyKind::Cached {
            DeviceMmap::PhysicalCached(self.range, anchor)
        } else {
            DeviceMmap::Physical(self.range, anchor)
        }
    }

    /// Returns a mapping whose physical range has already been selected by the
    /// GEM handle encoded in the file offset. The mmap layer must not add that
    /// selector offset to the physical address a second time.
    fn device_mmap_kind_resolved(&self) -> DeviceMmap {
        let anchor = Some(self.retainer.clone());
        match self.dma_coherency() {
            DmaCoherencyKind::Cached => {
                DeviceMmap::PhysicalCachedResolvedPageCapped(self.range, anchor)
            }
            DmaCoherencyKind::Coherent => {
                DeviceMmap::PhysicalResolvedPageCapped(self.range, anchor)
            }
        }
    }
}

impl ContiguousDmaBuf for ExportedGemBuffer {
    fn dma_phys_base(&self) -> usize {
        self.range.start.as_usize()
    }

    fn dma_size(&self) -> usize {
        self.range.size()
    }

    fn dma_cpu_base(&self) -> Option<usize> {
        Some(self.cpu_base)
    }

    fn dma_coherency(&self) -> DmaCoherencyKind {
        if self.sync_ops.is_some() || matches!(self.cache_policy, GemCachePolicy::Cacheable) {
            DmaCoherencyKind::Cached
        } else {
            DmaCoherencyKind::Coherent
        }
    }

    fn dma_sync_ops(&self) -> Option<Arc<dyn DmaCacheSync>> {
        self.sync_ops
            .as_ref()
            .map(|ops| Arc::new(GemSyncAdapter(ops.clone())) as Arc<dyn DmaCacheSync>)
    }

    fn dma_retainer(&self) -> Arc<dyn Any + Send + Sync> {
        self.retainer.clone()
    }
}

impl FileLike for ExportedGemBuffer {
    fn seek(&self, pos: ax_io::SeekFrom) -> StarryResult<u64> {
        dma_buf_seek(self.range.size() as u64, pos)
    }

    fn validate_write_access(&self) -> StarryResult {
        Err(StarryError::InvalidInput)
    }

    fn stat(&self) -> StarryResult<Kstat> {
        Ok(Kstat {
            size: self.range.size() as u64,
            ..Default::default()
        })
    }

    fn path(&self) -> Cow<'_, str> {
        "anon_inode:[rknpu-gem]".into()
    }

    fn open_flags(&self) -> u32 {
        O_RDWR
    }

    fn device_mmap(&self, _offset: u64, _length: u64) -> StarryResult<DeviceMmap> {
        Ok(self.device_mmap_kind())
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

impl Pollable for ExportedGemBuffer {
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

fn prime_fd_cloexec(flags: u32) -> bool {
    flags & O_CLOEXEC != 0
}

fn map_handle_from_offset(offset: u64) -> Option<u32> {
    if offset & ((1 << PAGE_SHIFT) - 1) != 0 {
        return None;
    }
    let handle = u32::try_from(offset >> PAGE_SHIFT).ok()?;
    (handle != 0).then_some(handle)
}

fn exported_gem_buffer(handle: u32) -> StarryResult<ExportedGemBuffer> {
    let info = observed(Call::Lookup, rknpu::buffer_info(handle), 0, None)
        .map_err(map_rknpu_err)
        .map_err(StarryError::from)?;
    // The NPU runs IOMMU-bypassed, so the GEM buffer's `dma_addr` is its physical
    // base. Use it directly instead of `virt_to_phys(obj_addr)` so imported
    // buffers (whose CPU va is not necessarily in the linear map) map correctly;
    // for owned coherent buffers `dma_addr == phys(obj_addr)`, so this is
    // equivalent.
    // Hold a retainer for the backing allocation so a mapping of this handle
    // survives a concurrent MemDestroy / source-fd close without dangling.
    let retainer = observed(Call::Lookup, rknpu::buffer_retainer(handle), 0, None)
        .map_err(map_rknpu_err)
        .map_err(StarryError::from)?;
    let sync_ops = observed(Call::Lookup, rknpu::buffer_sync_ops(handle), 0, None)
        .map_err(map_rknpu_err)
        .map_err(StarryError::from)?;
    let paddr = PhysAddr::from(info.dma_addr as usize);
    Ok(ExportedGemBuffer::with_sync(
        PhysAddrRange::from_start_size(paddr, info.size),
        info.obj_addr,
        info.cache_policy,
        sync_ops,
        retainer,
    ))
}

fn map_rknpu_err(err: rknpu::Error) -> VfsError {
    match err {
        rknpu::Error::NotFound => VfsError::NotFound,
        rknpu::Error::Busy => VfsError::ResourceBusy,
        rknpu::Error::TimedOut => VfsError::TimedOut,
        rknpu::Error::Quarantined | rknpu::Error::PowerSuspended | rknpu::Error::PowerRead => {
            VfsError::Io
        }
        rknpu::Error::NoMemory => VfsError::NoMemory,
        rknpu::Error::InvalidData => VfsError::InvalidData,
        rknpu::Error::NotSupported => VfsError::OperationNotSupported,
    }
}

/// Copies data from user space to a kernel-owned byte slice.
fn copy_from_user(current: &UserTaskRef, dst: &mut [u8], src: usize) -> Result<(), VfsError> {
    let bytes = vm_load(current, src as *const u8, dst.len()).map_err(|err| {
        warn!("[rknpu]: copy_from_user failed: {err:?}");
        VfsError::BadAddress
    })?;
    dst.copy_from_slice(&bytes);
    Ok(())
}

/// Copies a kernel-owned byte slice to user space.
fn copy_to_user(current: &UserTaskRef, dst: usize, src: &[u8]) -> Result<(), VfsError> {
    vm_write_slice(current, dst as *mut u8, src).map_err(|err| {
        warn!("[rknpu]: copy_to_user failed: {err:?}");
        VfsError::BadAddress
    })
}

/// DRM_IOCTL_GEM_CLOSE ioctl argument type
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, AnyBitPattern, NoUninit)]
struct DrmGemClose {
    /// GEM handle to close
    handle: u32,
    /// Padding
    pad: u32,
}

/// DRM_IOCTL_GEM_FLINK ioctl argument type
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct DrmGemFlink {
    /// GEM handle
    handle: u32,
    /// GEM name
    name: u32,
}

/// Handles DRM GEM flink ioctl command
fn drm_gem_flink_ioctl(data: &mut [u8]) -> VfsResult<usize> {
    let data = unsafe { &mut *(data.as_mut_ptr() as *mut DrmGemFlink) };
    info!("drm_gem_flink_ioctl called: {:#?}", data);
    Err(VfsError::NotFound)
}

/// DRM prime handle structure
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct DrmPrimeHande {
    /// Handle
    handle: u32,
    /// Flags
    flags: u32,
    /// File descriptor
    fd: i32,
}

/// Rust implementation of Linux kernel's drm_copy_field function
///
/// This function safely copies a string value to user space buffer,
/// similar to the Linux kernel implementation with proper error handling.
///
/// # Safety
///
/// The caller must provide a valid mutable kernel reference for `buf_len` and
/// a valid, initialized, NUL-terminated kernel string at `value`. `buf` is a
/// user address and is only passed to the checked user-memory writer.
unsafe fn drm_copy_field(
    current: &UserTaskRef,
    buf: *mut u8,
    buf_len: &mut usize,
    value: *const u8,
) -> Result<(), VfsError> {
    // Handle NULL value case - same as kernel's WARN_ONCE check
    if value.is_null() {
        warn!("[drm_copy_field] BUG: the value to copy was not set!");
        *buf_len = 0;
        return Ok(());
    }

    // Calculate actual string length using C string semantics
    let mut len = 0;
    unsafe {
        let mut ptr = value;
        while *ptr != 0 {
            len += 1;
            ptr = ptr.add(1);
        }
    }

    // Get the original buffer size
    let original_buf_len = *buf_len;

    // Update user's buffer length with actual string length (same as kernel)
    *buf_len = len;

    // Don't overflow user buffer - limit copy to available space
    let copy_len = if len > original_buf_len {
        original_buf_len
    } else {
        len
    };

    // Finally, try filling in the userbuf (same logic as kernel)
    if copy_len > 0 && !buf.is_null() {
        // SAFETY: `value` points to a NUL-terminated kernel string and the scan
        // above established that `copy_len` bytes are within that string.
        let value = unsafe { core::slice::from_raw_parts(value, copy_len) };
        copy_to_user(current, buf as usize, value)?;
    }

    Ok(())
}

/// Sets the DRM version information for the device
pub fn drm_version(current: &UserTaskRef, data: &mut [u8]) -> VfsResult<()> {
    let data = unsafe { &mut *(data.as_mut_ptr() as *mut DrmVersion) };
    info!("drm_version called: {:?}", data);

    // Set version information
    data.version_major = 0;
    data.version_minor = 9;
    data.version_patchlevel = 8;

    // Use drm_copy_field to handle string copying properly
    unsafe {
        // Copy driver name
        let ret = drm_copy_field(
            current,
            data.name as *mut u8,
            &mut data.name_len,
            DRM1_NAME.as_ptr().cast(),
        );
        if let Err(e) = ret {
            warn!("[drm_version] Failed to copy driver name: {:?}", e);
            return Err(VfsError::InvalidData);
        }

        // Copy driver date
        let ret = drm_copy_field(
            current,
            data.date as *mut u8,
            &mut data.date_len,
            DRM1_DATE.as_ptr().cast(),
        );
        if let Err(e) = ret {
            warn!("[drm_version] Failed to copy driver date: {:?}", e);
            return Err(VfsError::InvalidData);
        }

        // Copy driver description
        let ret = drm_copy_field(
            current,
            data.desc as *mut u8,
            &mut data.desc_len,
            DRM1_DESC.as_ptr().cast(),
        );
        if let Err(e) = ret {
            warn!("[drm_version] Failed to copy driver description: {:?}", e);
            return Err(VfsError::InvalidData);
        }
    }

    info!(
        "[drm_version] Set driver info: name_len={}, date_len={}, desc_len={}",
        data.name_len, data.date_len, data.desc_len
    );

    Ok(())
}

/// DRM_GET_UNIQUE ioctl handler
///
/// This function handles DRM_IOCTL_GET_UNIQUE requests, returning the unique
/// identifier for the DRM device (typically a bus ID or similar identifier).
pub fn drm_get_unique(data: &mut [u8]) -> VfsResult<()> {
    let unique_data = unsafe { &mut *(data.as_mut_ptr() as *mut DrmUnique) };
    info!("drm_get_unique called: {:?}", unique_data);

    unique_data.unique_len = 0;

    Ok(())
}

#[cfg(all(test, not(axtest)))]
mod tests {
    use ax_memory_addr::PhysAddrRange;

    use super::*;

    #[test]
    fn prime_export_honors_cloexec_flag() {
        assert!(prime_fd_cloexec(linux_raw_sys::general::O_CLOEXEC as u32));
        assert!(!prime_fd_cloexec(0));
    }

    #[test]
    fn mem_map_offset_decodes_to_handle() {
        assert_eq!(map_handle_from_offset(0x1000), Some(1));
        assert_eq!(map_handle_from_offset(0x2000), Some(2));
        assert_eq!(map_handle_from_offset(0), None);
        assert_eq!(map_handle_from_offset(0x1001), None);
    }

    #[test]
    fn exported_buffer_reports_physical_device_mmap() {
        let range = PhysAddrRange::from_start_size(0x1234_5000.into(), 0x4000);
        let exported = ExportedGemBuffer::new(range, GemCachePolicy::Cacheable, Arc::new(()));

        assert!(
            matches!(exported.device_mmap(0, 0).unwrap(), DeviceMmap::PhysicalCached(actual, Some(_)) if actual == range)
        );
    }

    #[test]
    fn exported_buffer_supports_dma_buf_size_probe() {
        let range = PhysAddrRange::from_start_size(0x1234_5000.into(), 0x4000);
        let exported = ExportedGemBuffer::new(range, GemCachePolicy::Cacheable, Arc::new(()));

        assert_eq!(exported.seek(ax_io::SeekFrom::Start(0)).unwrap(), 0);
        assert_eq!(exported.seek(ax_io::SeekFrom::End(0)).unwrap(), 0x4000);
        assert!(exported.seek(ax_io::SeekFrom::Current(0)).is_err());
    }

    #[test]
    fn exported_buffer_defaults_to_uncached_device_mmap() {
        let range = PhysAddrRange::from_start_size(0x1234_5000.into(), 0x4000);
        let exported = ExportedGemBuffer::new(range, GemCachePolicy::NonCacheable, Arc::new(()));

        assert!(
            matches!(exported.device_mmap(0, 0).unwrap(), DeviceMmap::Physical(actual, Some(_)) if actual == range)
        );
    }

    #[test]
    fn exported_buffer_maps_write_combine_as_uncached_without_wc_pte_support() {
        let range = PhysAddrRange::from_start_size(0x1234_5000.into(), 0x4000);
        let exported = ExportedGemBuffer::new(range, GemCachePolicy::WriteCombine, Arc::new(()));

        assert!(
            matches!(exported.device_mmap(0, 0).unwrap(), DeviceMmap::Physical(actual, Some(_)) if actual == range)
        );
    }

    #[test]
    fn card1_selector_mmap_resolves_the_range_without_shifting_it() {
        let range = PhysAddrRange::from_start_size(0x1234_5000.into(), 0x4000);
        let exported = ExportedGemBuffer::new(range, GemCachePolicy::Cacheable, Arc::new(()));

        assert!(matches!(
            exported.device_mmap_kind_resolved(),
            DeviceMmap::PhysicalCachedResolvedPageCapped(actual, Some(_)) if actual == range
        ));
    }

    #[test]
    fn dma_range_requires_full_containment() {
        assert!(range_contains(0x1000, 0x1000, 0x1800, 0x800));
        assert!(!range_contains(0x1000, 0x1000, 0x2000, 1));
        assert!(!range_contains(0x1000, 0x1000, 0x3000, 1));
    }

    #[test]
    fn dma_range_rejects_integer_wraparound() {
        assert!(!range_contains(u64::MAX - 1, 4, u64::MAX - 1, 4));
        assert!(!range_contains(0x1000, 0x1000, u64::MAX - 1, 4));
    }

    #[test]
    fn diagnostic_requests_include_zero_timeout_and_original_mask() {
        let mut stats = [0; 29];
        for (flags, timeout, core_mask) in [(1, 15, 2), (4, 0, 1), (1, 10, 2)] {
            record_request(
                &mut stats,
                &RknpuSubmit {
                    flags,
                    timeout,
                    core_mask,
                    ..Default::default()
                },
            );
        }
        assert_eq!(&stats[24..], &[5, 3, 0, 15, 3]);
    }

    #[test]
    fn diagnostic_counts_driver_results_before_errno_mapping() {
        let mut stats = [0; 29];
        account(&mut stats, Call::Lookup, Some(rknpu::Error::Busy), 0, None);
        account(
            &mut stats,
            Call::Submit,
            Some(rknpu::Error::TimedOut),
            1,
            Some(13),
        );
        account(&mut stats, Call::Submit, None, 2, None);
        assert_eq!(
            &stats[..16],
            &[0, 0, 1, 1, 2, 0, 0, 0, 0, 0, 1, 2, 1, 13, 1, 0]
        );
    }

    #[test]
    fn peek_keeps_the_first_selected_task_slot_for_validation() {
        for (mask, expected) in [
            (0, &[][..]),
            (1, &[0]),
            (2, &[1]),
            (3, &[0, 1]),
            (4, &[2]),
            (5, &[0, 2]),
            (6, &[1, 2]),
            (7, &[2, 3, 4]),
        ] {
            let mut slots = Card1File::active_subcore_task_indices(mask).peekable();
            assert_eq!(slots.peek().copied(), expected.first().copied());
            assert!(slots.eq(expected.iter().copied()));
        }
    }

    #[test]
    fn submit_task_span_rejects_empty_and_unbounded_ranges() {
        assert!(
            Card1File::submit_task_span(&RknpuSubmit::default(), RKNPU_CORE0_MASK, 0xfff).is_err()
        );

        let mut args = RknpuSubmit {
            task_start: u32::MAX,
            task_number: u32::MAX,
            ..RknpuSubmit::default()
        };
        assert!(Card1File::submit_task_span(&args, RKNPU_CORE0_MASK, 0xfff).is_err());

        args.task_start = 0;
        args.task_number = 4096;
        assert!(Card1File::submit_task_span(&args, RKNPU_CORE0_MASK, 0xfff).is_err());
    }

    #[test]
    fn submit_task_span_uses_the_chips_16_bit_limit() {
        let mut args = RknpuSubmit {
            task_start: 380,
            task_number: 6956,
            ..RknpuSubmit::default()
        };
        assert!(Card1File::submit_task_span(&args, RKNPU_CORE0_MASK, 0xfff).is_err());
        assert_eq!(
            Card1File::submit_task_span(&args, RKNPU_CORE0_MASK, 0xffff).unwrap(),
            (380, 7336)
        );

        args.task_number = 0xffff;
        assert!(Card1File::submit_task_span(&args, RKNPU_CORE0_MASK, 0xffff).is_ok());
        args.task_number += 1;
        assert!(Card1File::submit_task_span(&args, RKNPU_CORE0_MASK, 0xffff).is_err());
    }

    #[test]
    fn submit_task_span_ignores_unselected_subcore_slots() {
        let mut args = RknpuSubmit {
            task_start: 17,
            task_number: 1,
            core_mask: RKNPU_CORE0_MASK,
            ..RknpuSubmit::default()
        };
        args.subcore_task[1].task_start = u32::MAX;
        args.subcore_task[1].task_number = u32::MAX;
        args.subcore_task[4].task_start = u32::MAX;
        args.subcore_task[4].task_number = u32::MAX;

        assert_eq!(
            Card1File::submit_task_span(&args, RKNPU_CORE0_MASK, 0xfff).unwrap(),
            (17, 18)
        );
    }

    #[test]
    fn zero_task_base_addr_is_valid_abi_input() {
        assert!(task_base_addr_is_valid(0, false));
        assert!(!task_base_addr_is_valid(1, false));
        assert!(task_base_addr_is_valid(1, true));
    }

    #[test]
    fn close_during_retry_keeps_quarantined_handles_pending() {
        extern crate std;
        use std::{sync::Barrier, thread};

        // Host tests cannot acquire the kernel's sleeping lock without a task.
        let handles = BTreeMap::from([(1, 9)]);
        let queue = std::sync::Mutex::new(Vec::from([7]));
        let snapshot = || core::mem::take(&mut *queue.lock().unwrap());
        let defer = |handle| enqueue_deferred_gem_destroy(&mut queue.lock().unwrap(), handle);
        let in_driver = Barrier::new(2);
        let closed = Barrier::new(2);
        thread::scope(|scope| {
            scope.spawn(|| {
                destroy_batch(
                    snapshot(),
                    |handle| {
                        in_driver.wait();
                        closed.wait();
                        assert_eq!(handle, 7);
                        Err(rknpu::Error::Quarantined)
                    },
                    defer,
                );
            });
            in_driver.wait();
            destroy_batch(handles.into_values(), |_| Err(rknpu::Error::Busy), defer);
            closed.wait();
        });
        for _ in 0..2 {
            assert_eq!(&*queue.lock().unwrap(), &[9, 7]);
            destroy_batch(snapshot(), |_| Err(rknpu::Error::Quarantined), defer);
        }
        assert_eq!(snapshot(), [9, 7]);
    }

    #[test]
    fn deferred_destroy_queue_keeps_each_handle_once() {
        let mut pending = Vec::new();
        enqueue_deferred_gem_destroy(&mut pending, 7);
        enqueue_deferred_gem_destroy(&mut pending, 7);
        enqueue_deferred_gem_destroy(&mut pending, 9);

        assert_eq!(pending.as_slice(), &[7, 9]);
    }

    #[test]
    fn map_rknpu_busy_maps_to_resource_busy() {
        assert_eq!(map_rknpu_err(rknpu::Error::Busy), VfsError::ResourceBusy);
        assert_eq!(map_rknpu_err(rknpu::Error::NotFound), VfsError::NotFound);
        assert_eq!(map_rknpu_err(rknpu::Error::TimedOut), VfsError::TimedOut);
        assert_eq!(map_rknpu_err(rknpu::Error::Quarantined), VfsError::Io);
        assert_eq!(map_rknpu_err(rknpu::Error::PowerSuspended), VfsError::Io);
        assert_eq!(map_rknpu_err(rknpu::Error::PowerRead), VfsError::Io);
        assert_eq!(map_rknpu_err(rknpu::Error::NoMemory), VfsError::NoMemory);
        assert_eq!(
            map_rknpu_err(rknpu::Error::InvalidData),
            VfsError::InvalidData
        );
        assert_eq!(
            map_rknpu_err(rknpu::Error::NotSupported),
            VfsError::OperationNotSupported
        );
    }

    #[test]
    fn encode_device_stats_maps_all_18_slots() {
        let base = rknpu::TelemetrySnapshot {
            submit_total: 101,
            submit_ok: 97,
            busy_rejects: 13,
            wait_contentions: 7,
            wait_ns_total: 123_456_789,
            timeout_recoveries: 2,
            shared_reset_skips: 1,
            per_core_jobs: [41, 35, 25],
            per_core_completed: [40, 33, 24],
            per_core_busy_ns: [11_000, 22_000, 33_000],
            max_concurrent_cores: 3,
            quarantined: false,
        };
        assert_eq!(
            encode_device_stats(base),
            [
                101,
                97,
                13,
                7,
                123_456_789,
                2,
                1,
                3,
                41,
                35,
                25,
                40,
                33,
                24,
                11_000,
                22_000,
                33_000,
                0,
            ]
        );

        let quarantined = rknpu::TelemetrySnapshot {
            quarantined: true,
            ..base
        };
        assert_eq!(encode_device_stats(quarantined)[17], 1);
    }

    #[test]
    fn read_npu_device_stats_ioctl_encoding() {
        let expected_ior = (2u32 << 30)
            | ((mem::size_of::<NpuDeviceStats>() as u32) << 16)
            | ((b'N' as u32) << 8)
            | 0x72;
        assert_eq!(mem::size_of::<NpuDeviceStats>(), 144);
        assert_eq!(READ_NPU_DEVICE_STATS, 0x8090_4e72);
        assert_eq!(READ_NPU_DEVICE_STATS, expected_ior);
        assert_ne!(READ_NPU_DEVICE_STATS, READ_NPU_STATS);
    }

    #[test]
    fn device_stats_ioctl_dispatch_guards_and_isolation() {
        extern crate std;
        use std::{
            sync::{Arc as StdArc, Mutex as StdMutex, mpsc},
            thread,
            time::Duration,
        };

        let op = StdArc::new(StdMutex::new(()));
        let active_before = ACTIVE_MONITORS.load(core::sync::atomic::Ordering::Acquire);

        // 1. arg == 0 returns BadAddress before cap check, snapshot, or operation lock.
        let held_for_null = op.lock().unwrap();
        let res_null = dispatch_card1_ioctl(
            READ_NPU_DEVICE_STATS,
            0,
            || panic!("cap check must not run for arg == 0"),
            || panic!("snapshot must not run for arg == 0"),
            || panic!("opp fetch must not run for arg == 0"),
            |_| panic!("copy_out must not run for arg == 0"),
            || panic!("operation lock must not run for arg == 0"),
            || panic!("legacy path must not run for arg == 0"),
        );
        assert!(matches!(res_null, Err(StarryError::BadAddress)));
        drop(held_for_null);

        // 2. Missing CAP_SYS_RAWIO returns OperationNotPermitted without snapshot or legacy lock.
        let res_perm = dispatch_card1_ioctl(
            READ_NPU_DEVICE_STATS,
            0x1000,
            || false,
            || panic!("snapshot must not run without CAP_SYS_RAWIO"),
            || panic!("opp fetch must not run for READ_NPU_DEVICE_STATS"),
            |_| panic!("copy_out must not run without CAP_SYS_RAWIO"),
            || panic!("operation lock must not run for READ_NPU_DEVICE_STATS"),
            || panic!("legacy path must not run for READ_NPU_DEVICE_STATS"),
        );
        assert!(matches!(
            res_perm,
            Err(StarryError::Vfs(VfsError::OperationNotPermitted))
        ));

        // 3. Uninitialized / missing NPU device returns NotFound.
        let res_missing = dispatch_card1_ioctl(
            READ_NPU_DEVICE_STATS,
            0x1000,
            || true,
            || None,
            || panic!("opp fetch must not run for READ_NPU_DEVICE_STATS"),
            |_| panic!("copy_out must not run when device is missing"),
            || panic!("operation lock must not run for READ_NPU_DEVICE_STATS"),
            || panic!("legacy path must not run for READ_NPU_DEVICE_STATS"),
        );
        assert!(matches!(
            res_missing,
            Err(StarryError::Vfs(VfsError::NotFound))
        ));

        // 4. Quarantined device remains readable with d[17] == 1 and skips legacy path.
        let q_snap = rknpu::TelemetrySnapshot {
            submit_total: 9,
            submit_ok: 7,
            busy_rejects: 2,
            wait_contentions: 3,
            wait_ns_total: 444,
            timeout_recoveries: 1,
            shared_reset_skips: 1,
            per_core_jobs: [4, 3, 2],
            per_core_completed: [3, 2, 2],
            per_core_busy_ns: [100, 200, 300],
            max_concurrent_cores: 2,
            quarantined: true,
        };
        let mut copied = Vec::new();
        let res_quarantined = dispatch_card1_ioctl(
            READ_NPU_DEVICE_STATS,
            0x1000,
            || true,
            || Some(q_snap),
            || panic!("opp fetch must not run for READ_NPU_DEVICE_STATS"),
            |bytes| {
                copied.extend_from_slice(bytes);
                Ok(())
            },
            || panic!("operation lock must not run for READ_NPU_DEVICE_STATS"),
            || panic!("legacy path must not run for READ_NPU_DEVICE_STATS"),
        );
        assert!(matches!(res_quarantined, Ok(0)));
        assert_eq!(copied.len(), 144);
        assert_eq!(
            copied.as_slice(),
            bytemuck::bytes_of(&encode_device_stats(q_snap))
        );

        // 5. copy_to_user error propagates unchanged.
        let res_copy_err = dispatch_card1_ioctl(
            READ_NPU_DEVICE_STATS,
            0x1000,
            || true,
            || Some(q_snap),
            || panic!("opp fetch must not run for READ_NPU_DEVICE_STATS"),
            |_| Err(VfsError::BadAddress),
            || panic!("operation lock must not run for READ_NPU_DEVICE_STATS"),
            || panic!("legacy path must not run for READ_NPU_DEVICE_STATS"),
        );
        assert!(matches!(
            res_copy_err,
            Err(StarryError::Vfs(VfsError::BadAddress))
        ));

        // 6. Held operation lock never blocks READ_NPU_DEVICE_STATS (timeout-guarded).
        let held = op.lock().unwrap();
        let op_worker = op.clone();
        let (tx, rx) = mpsc::channel();
        let worker = thread::spawn(move || {
            let res = dispatch_card1_ioctl(
                READ_NPU_DEVICE_STATS,
                0x1000,
                || true,
                || Some(q_snap),
                || panic!("opp fetch must not run for READ_NPU_DEVICE_STATS"),
                |_| Ok(()),
                || op_worker.lock().unwrap(),
                || panic!("legacy path must not run for READ_NPU_DEVICE_STATS"),
            );
            let _ = tx.send(res);
        });
        let worker_res = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("READ_NPU_DEVICE_STATS blocked on held operation lock");
        assert!(matches!(worker_res, Ok(0)));
        drop(held);
        worker.join().unwrap();

        // 7. Legacy READ_NPU_STATS and wrong-sized same-nr ioctls fall through to locked legacy path.
        for other_cmd in [READ_NPU_STATS, 0x8088_4e72, 0x8098_4e72, 0x8028_4e73] {
            let res_legacy = dispatch_card1_ioctl(
                other_cmd,
                0x1000,
                || panic!("new branch cap check must not run for {other_cmd:#x}"),
                || panic!("new branch snapshot must not run for {other_cmd:#x}"),
                || panic!("new branch opp fetch must not run for {other_cmd:#x}"),
                |_| panic!("new branch copy_out must not run for {other_cmd:#x}"),
                || op.lock().unwrap(),
                || {
                    assert!(matches!(
                        op.try_lock(),
                        Err(std::sync::TryLockError::WouldBlock)
                    ));
                    Ok(42)
                },
            );
            assert!(matches!(res_legacy, Ok(42)));
            assert!(op.try_lock().is_ok());
        }

        // 8. No side effects on ACTIVE_MONITORS (and panicking legacy_locked proves MONITORS/cleanup are untouched).
        assert_eq!(
            ACTIVE_MONITORS.load(core::sync::atomic::Ordering::Acquire),
            active_before
        );
    }

    #[test]
    fn handle_table_resolves_owned_cpu_ranges_and_isolates_opens() {
        let mut file_a = HandleTable::new();
        let file_b = HandleTable::new();

        assert_eq!(file_a.find_cpu_range(0x1000, 0, 16), None);

        let local_1 = file_a.insert(101, 0x1000_0000, 0x4000).unwrap();
        let local_2 = file_a.insert(102, 0x2000_0000, 0x2000).unwrap();
        assert_ne!(local_1, local_2);
        assert_eq!(file_a.global_handle(local_1), Ok(101));
        assert_eq!(file_a.global_handle(local_2), Ok(102));

        assert_eq!(file_a.find_cpu_range(0x1000_0000, 0, 0x4000), Some(101));
        assert_eq!(file_a.find_cpu_range(0x1000_0100, 0x200, 0x3d00), Some(101));
        assert_eq!(file_a.find_cpu_range(0x1000_3fff, 1, 0), Some(101));
        assert_eq!(file_a.find_cpu_range(0x2000_0000, 0, 0), Some(102));

        assert_eq!(file_b.find_cpu_range(0x1000_0000, 0, 64), None);

        assert_eq!(file_a.find_cpu_range(0x1000_4000, 0, 0), None);
        assert_eq!(file_a.find_cpu_range(0x1000_0000, 0x4000, 1), None);
        assert_eq!(file_a.find_cpu_range(0x1000_0001, u64::MAX, 1), None);
        assert_eq!(file_a.find_cpu_range(0x1000_0000, 0, u64::MAX), None);
        assert_eq!(file_a.find_cpu_range(u64::MAX, 0, 1), None);

        assert_eq!(file_a.remove(local_1), Ok(101));
        assert_eq!(file_a.find_cpu_range(0x1000_0000, 0, 64), None);
        assert_eq!(file_a.max_size, 0x2000);
        assert_eq!(file_a.find_cpu_range(0x2000_0000, 0, 0x2000), Some(102));
    }

    #[test]
    fn prime_duplicates_share_one_handle_and_one_close_per_drm_open() {
        use core::cell::RefCell;

        use crate::file::dmabuf::file_as_contiguous_dmabuf;
        let range = PhysAddrRange::from_start_size(0x4000_0000.into(), 0x2000);
        let page = Arc::new(());
        let lifetime = Arc::downgrade(&page);
        let file: Arc<dyn FileLike> = Arc::new(ExportedGemBuffer::new(
            range,
            GemCachePolicy::NonCacheable,
            page,
        ));
        let dup = file.clone();
        let a = RefCell::new(HandleTable::new());
        let b = RefCell::new(HandleTable::new());
        let mut global_pins = BTreeMap::new();
        let mut import = |table: &RefCell<HandleTable>, fd: Arc<dyn FileLike>, global| {
            let buf = file_as_contiguous_dmabuf(fd).unwrap();
            import_prime(
                || table.borrow_mut(),
                &*buf,
                |_, _, backing| {
                    assert!(global_pins.insert(global, backing).is_none());
                    Ok(global)
                },
                |_| panic!("rollback"),
            )
            .unwrap()
        };
        let (local, first) = import(&a, file.clone(), 77);
        assert_eq!(first, Some(77));
        assert_eq!(import(&a, dup.clone(), 78), (local, None));
        let (other, second) = import(&b, dup, 79);
        assert_eq!(second, Some(79));
        assert_eq!(a.borrow().global_handle(local), Ok(77));
        assert_eq!(b.borrow().global_handle(other), Ok(79));
        let unrelated: Arc<dyn FileLike> = Arc::new(ExportedGemBuffer::new(
            range,
            GemCachePolicy::NonCacheable,
            Arc::new(()),
        ));
        let (distinct, fresh) = import(&a, unrelated, 80);
        assert_ne!(local, distinct);
        assert_eq!(fresh, Some(80));
        assert_eq!(global_pins.len(), 3);
        let mut query = RknpuMemCreate {
            handle: local,
            ..Default::default()
        };
        resolve_existing_mem_create(&a.borrow(), &mut query, |global| {
            assert_eq!(global, 77);
            Ok(GemBufferInfo {
                obj_addr: 0x4000_0000,
                dma_addr: 0x4000_0000,
                size: 0x2000,
                flags: 0,
                cache_policy: GemCachePolicy::NonCacheable,
            })
        })
        .unwrap();
        assert_eq!(query.size, 0x2000);
        drop(file);
        assert_eq!(lifetime.strong_count(), 2);
        destroy_local_handle_in(&mut a.borrow_mut(), local, |global| {
            global_pins.remove(&global).unwrap();
            Ok(())
        })
        .unwrap();
        assert_eq!(a.borrow().global_handle(local), Err(VfsError::InvalidInput));
        assert_eq!(lifetime.strong_count(), 1);
        for global in b.borrow_mut().drain_global_handles() {
            global_pins.remove(&global).unwrap();
        }
        assert!(lifetime.upgrade().is_none());
        assert_eq!(a.borrow_mut().drain_global_handles(), [80]);
    }

    #[test]
    fn handle_table_handles_duplicate_imports_overlapping_ranges_and_drain() {
        let mut table = HandleTable::new();

        let dup_1 = table.insert(201, 0x4000_0000, 0x2000).unwrap();
        let dup_2 = table.insert(202, 0x4000_0000, 0x2000).unwrap();
        assert_ne!(dup_1, dup_2);
        assert_eq!(table.global_handle(dup_2), Ok(202));
        assert!(matches!(
            table.find_cpu_range(0x4000_0100, 0x100, 0x400),
            Some(201 | 202)
        ));
        assert_eq!(table.remove(dup_1), Ok(201));
        assert_eq!(table.find_cpu_range(0x4000_0100, 0x100, 0x400), Some(202));

        let outer = table.insert(301, 0x5000_0000, 0x8000).unwrap();
        let _inner = table.insert(302, 0x5000_2000, 0x1000).unwrap();
        assert_eq!(table.find_cpu_range(0x5000_4000, 0, 0x1000), Some(301));
        assert_eq!(table.remove(outer), Ok(301));
        assert_eq!(table.find_cpu_range(0x5000_4000, 0, 0x1000), None);
        assert_eq!(table.max_size, 0x2000);

        let mut drained = table.drain_global_handles();
        drained.sort_unstable();
        assert_eq!(drained, alloc::vec![202, 302]);
        assert_eq!(table.max_size, 0);
        assert_eq!(table.find_cpu_range(0x4000_0000, 0, 16), None);
        assert_eq!(table.find_cpu_range(0x5000_2000, 0, 16), None);

        // Zero-sized entry never matches; wrap-around skips 0 and occupied local handles.
        let mut wrap = HandleTable::new();
        let first = wrap.insert(401, 0x6000_0000, 0).unwrap();
        assert_eq!(first, 1);
        assert_eq!(wrap.find_cpu_range(0x6000_0000, 0, 0), None);
        wrap.next_handle = u32::MAX;
        assert_eq!(wrap.insert(402, 0x7000_0000, 0x1000), Ok(u32::MAX));
        assert_eq!(wrap.insert(403, 0x8000_0000, 0x1000), Ok(2));
        assert_eq!(wrap.find_cpu_range(0x8000_0000, 0, 0x1000), Some(403));

        // Same-base smaller handle imported after larger handle must not shadow larger span;
        // tied max_size entries keep max_size until the last max entry is removed;
        // overflowing synthetic (base + size > u64::MAX) entry is safely skipped.
        let mut edge = HandleTable::new();
        let full = edge.insert(501, 0x2000_0000, 0x4000).unwrap();
        let _head = edge.insert(502, 0x2000_0000, 0x1000).unwrap();
        let tie = edge.insert(503, 0x3000_0000, 0x4000).unwrap();
        let overflow = edge.insert(504, u64::MAX - 0x100, 0x1000).unwrap();
        assert_eq!(edge.find_cpu_range(0x2000_0000, 0, 0x2000), Some(501));
        assert_eq!(edge.find_cpu_range(u64::MAX - 0x80, 0, 0x10), None);
        assert_eq!(edge.remove(overflow), Ok(504));
        assert_eq!(edge.remove(full), Ok(501));
        assert_eq!(edge.max_size, 0x4000);
        assert_eq!(edge.remove(tie), Ok(503));
        assert_eq!(edge.max_size, 0x1000);
    }

    #[test]
    fn bounded_probe_limits_time_and_iterations_and_rearms() {
        let skip = AtomicU32::new(0);
        let counters = WaitCounters::new();
        let mut polls = 0;
        assert!(!short_probe(
            &counters,
            &skip,
            20,
            24,
            100,
            || {
                polls += 1;
                20 + polls
            },
            || false
        ));
        assert_eq!(polls, 4);
        for _ in 0..15 {
            assert!(!short_probe(
                &counters,
                &skip,
                0,
                5,
                2,
                || panic!(),
                || panic!()
            ));
        }
        assert!(short_probe(&counters, &skip, 0, 5, 2, || 1, || true));
        assert_eq!(skip.load(Ordering::Relaxed), 0);
        polls = 0;
        assert!(!short_probe(
            &counters,
            &skip,
            0,
            100,
            4,
            || {
                polls += 1;
                0
            },
            || false
        ));
        assert_eq!(polls, 64);
        skip.store(0, Ordering::Relaxed);
        assert!(!short_probe(&counters, &skip, 0, 100, 4, || 4, || panic!()));
        counters.record_parks(2);
        counters.record_parks(0);
        counters.record_delay(42);
        let mut status = alloc::string::String::new();
        counters.append(&mut status, "irq");
        assert_eq!(
            status,
            "irq_probe_hits: 1\nirq_probe_misses: 3\nirq_parks: 2\nirq_delay_samples: \
             1\nirq_delay_ns_total: 42\n"
        );
    }

    #[test]
    fn irq_during_probe_or_between_miss_and_registration_is_retained() {
        extern crate std;
        use std::{sync::Barrier, thread};
        for race in [true, false] {
            let count = AtomicU64::new(0);
            let status = AtomicU32::new(0);
            let cell = IrqWaitCell::new();
            let barrier = Barrier::new(2);
            let ready = || status.load(Ordering::Acquire) != 0;
            thread::scope(|scope| {
                scope.spawn(|| {
                    barrier.wait();
                    let _ = handle_rknpu_irq_event_with(Some(1), &count, &status, &cell);
                    barrier.wait();
                });
                let publish = || {
                    barrier.wait();
                    barrier.wait();
                };
                let hit = short_probe(
                    &WaitCounters::new(),
                    &AtomicU32::new(0),
                    0,
                    8,
                    4,
                    || {
                        if race {
                            publish();
                        }
                        1
                    },
                    ready,
                );
                assert_eq!(hit, race);
                if !hit {
                    publish();
                }
                assert!(cell.is_pending());
                assert_eq!(status.swap(0, Ordering::AcqRel), 1);
                assert_eq!(count.load(Ordering::Relaxed), 1);
            });
        }
    }

    #[test]
    fn publication_wait_keeps_deadline_and_counts_only_real_parks() {
        use core::cell::Cell;
        let deadline = MonotonicDeadline::from_duration(Duration::from_nanos(10));
        for complete in [false, true] {
            let ready = Cell::new(false);
            let attempts = Cell::new(0);
            let parks = wait_for_publication(
                deadline,
                &|| ready.get(),
                || 6 + attempts.get(),
                |limit, predicate| {
                    assert_eq!(limit, deadline);
                    assert!(!predicate());
                    let i = attempts.get();
                    attempts.set(i + 1);
                    Ok(match i {
                        0 => None, // sticky notification
                        1 => Some(CurrentParkDisposition::NotifiedBeforeBlock),
                        2 => Some(CurrentParkDisposition::BlockedAndResumed), // unrelated wake
                        3 => {
                            ready.set(complete);
                            Some(CurrentParkDisposition::BlockedAndResumed)
                        }
                        _ => panic!("deadline extended"),
                    })
                },
            )
            .unwrap();
            assert_eq!((parks, attempts.get()), (2, 4));
        }
        assert_eq!(
            wait_for_publication(deadline, &|| true, || panic!(), |_, _| panic!()).unwrap(),
            0
        );
    }

    #[test]
    fn handoff_probe_is_once_per_submit_even_on_spurious_wake() {
        let state = SubmitWaitState {
            prefer_short_wait: true,
            ..Default::default()
        };
        let mut waiter = Card1SubmitWaiter::new(&state);
        // Skip this attempt, simulating a prior miss, without a HAL clock.
        state.handoff_skip.store(2, Ordering::Relaxed);
        for _ in 0..3 {
            assert!(!waiter.try_short_handoff(2, 0, &|| panic!()));
        }
        assert_eq!(state.handoff_skip.load(Ordering::Relaxed), 1);
        assert_eq!(state.completion_skip.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn irq_affinity_retries_only_failed_fixed_requests() {
        for (preferred, fail_fixed, fail_any, expected) in [
            (Some(4), false, false, alloc::vec![Some(4)]),
            (Some(5), true, false, alloc::vec![Some(5), None]),
            (None, false, false, alloc::vec![None]),
            (Some(4), true, true, alloc::vec![Some(4), None]),
        ] {
            let mut calls = Vec::new();
            let result = request_completion_irq(preferred, |cpu| {
                calls.push(cpu);
                if cpu.is_some() && fail_fixed || cpu.is_none() && fail_any {
                    Err(())
                } else {
                    Ok(cpu)
                }
            });
            assert_eq!(calls, expected);
            assert_eq!(result.is_err(), fail_any);
        }
    }

    #[test]
    fn rknpu_irq_event_handles_unhandled_accumulation_and_drain() {
        // Out-of-bounds and None events on global table must return Unhandled
        // without touching global state.
        assert_eq!(
            handle_rknpu_irq_event(2, None),
            ax_runtime::hal::irq::IrqReturn::Unhandled
        );
        assert_eq!(
            handle_rknpu_irq_event(RKNPU_MAX_CORES, Some(0x3)),
            ax_runtime::hal::irq::IrqReturn::Unhandled
        );

        // Run twice on isolated per-test cells to confirm idempotency and zero
        // global IrqWaitCell pending pollution.
        for _ in 0..2 {
            let count = AtomicU64::new(0);
            let status = AtomicU32::new(0);
            let cell = IrqWaitCell::new();

            assert_eq!(
                handle_rknpu_irq_event_with(None, &count, &status, &cell),
                ax_runtime::hal::irq::IrqReturn::Unhandled
            );
            assert_eq!(count.load(Ordering::Relaxed), 0);
            assert_eq!(status.load(Ordering::Acquire), 0);
            assert!(!cell.is_pending());

            assert_eq!(
                handle_rknpu_irq_event_with(Some(0x1), &count, &status, &cell),
                ax_runtime::hal::irq::IrqReturn::Wake
            );
            assert_eq!(
                handle_rknpu_irq_event_with(Some(0x2), &count, &status, &cell),
                ax_runtime::hal::irq::IrqReturn::Wake
            );
            assert_eq!(count.load(Ordering::Relaxed), 2);
            assert_eq!(status.swap(0, Ordering::AcqRel), 0x3);
            assert_eq!(status.swap(0, Ordering::AcqRel), 0);
            assert!(cell.is_pending());
        }

        // Verify Card1SubmitWaiter::take_irq_status atomic swap and bounds.
        NPU_IRQ_STATUS[2].store(0x300, Ordering::Release);
        let state = SubmitWaitState::default();
        let mut waiter = Card1SubmitWaiter::new(&state);
        assert_eq!(waiter.take_irq_status(2), 0x300);
        assert_eq!(waiter.take_irq_status(2), 0);
        assert_eq!(waiter.take_irq_status(RKNPU_MAX_CORES), 0);
    }

    #[test]
    fn rknpu_proc_status_formats_irq_waker_and_telemetry_fields() {
        let stats = RknpuIrqStats {
            irq_enabled: [true, true, false],
            irq_count: [120, 118, 0],
            sched_waker_registered: true,
        };
        let snap = rknpu::TelemetrySnapshot {
            submit_total: 238,
            submit_ok: 238,
            wait_contentions: 42,
            wait_ns_total: 12_345,
            timeout_recoveries: 0,
            quarantined: false,
            ..Default::default()
        };
        let rendered = format_rknpu_proc_status(
            true,
            stats,
            Some(snap),
            Some(rknpu::OppSnapshot {
                hz: 950_000_000,
                uv: 875_000,
                read_margin: 1,
                max_hz: 950_000_000,
                seq: 7,
                flags: rknpu::OPP_FLAG_GOVERNOR_ACTIVE,
            }),
        );
        assert!(rendered.contains("available: true\n"));
        assert!(rendered.contains("irq_parks: "));
        assert!(rendered.contains("fifo_delay_samples: "));
        assert!(rendered.contains("quarantined: false\n"));
        assert!(rendered.contains("sched_waker_registered: true\n"));
        assert!(rendered.contains("core0_irq_enabled: true\n"));
        assert!(rendered.contains("core0_irq_count: 120\n"));
        assert!(rendered.contains("core1_irq_enabled: true\n"));
        assert!(rendered.contains("core1_irq_count: 118\n"));
        assert!(rendered.contains("core2_irq_enabled: false\n"));
        assert!(rendered.contains("core2_irq_count: 0\n"));
        assert!(rendered.contains("submit_total: 238\n"));
        assert!(rendered.contains("submit_ok: 238\n"));
        assert!(rendered.contains("wait_contentions: 42\n"));
        assert!(rendered.contains("wait_ns_total: 12345\n"));
        assert!(rendered.contains("timeout_recoveries: 0\n"));
        assert!(rendered.contains("opp_available: true\n"));
        assert!(rendered.contains("opp_hz: 950000000\n"));
        assert!(rendered.contains("opp_uv: 875000\n"));
        assert!(rendered.contains("opp_sram_rm: 1\n"));
        assert!(rendered.contains("opp_max_hz: 950000000\n"));
        assert!(rendered.contains("opp_seq: 7\n"));
        assert!(rendered.contains("opp_flags: 0x8\n"));
        assert!(rendered.contains("power_suspended: false\n"));

        let no_opp = format_rknpu_proc_status(true, stats, Some(snap), None);
        assert!(no_opp.contains("opp_available: false\n"));
    }

    #[test]
    fn read_npu_opp_ioctl_encoding_and_dispatch() {
        extern crate std;
        use std::{
            sync::{Arc as StdArc, Mutex as StdMutex, mpsc},
            thread,
            time::Duration,
        };

        let expected_ior = (2u32 << 30)
            | ((mem::size_of::<NpuOppState>() as u32) << 16)
            | ((b'N' as u32) << 8)
            | 0x73;
        assert_eq!(mem::size_of::<NpuOppState>(), 48);
        assert_eq!(READ_NPU_OPP, 0x8030_4e73);
        assert_eq!(READ_NPU_OPP, expected_ior);
        assert_ne!(READ_NPU_OPP, READ_NPU_STATS);
        assert_ne!(READ_NPU_OPP, READ_NPU_DEVICE_STATS);

        let sample = rknpu::OppSnapshot {
            hz: 950_000_000,
            uv: 875_000,
            read_margin: 1,
            max_hz: 950_000_000,
            seq: 42,
            flags: rknpu::OPP_FLAG_LIVE_HW | rknpu::OPP_FLAG_GOVERNOR_ACTIVE,
        };
        assert_eq!(
            encode_opp_state(sample),
            [950_000_000, 875_000, 1, 950_000_000, 42, 0x9]
        );

        // Unprivileged read-only (does not call cap check) and bypasses operation lock.
        let op = StdArc::new(StdMutex::new(()));
        let held = op.lock().unwrap();
        let op_worker = op.clone();
        let (tx, rx) = mpsc::channel();
        let worker = thread::spawn(move || {
            let mut copied = Vec::new();
            let res = dispatch_card1_ioctl(
                READ_NPU_OPP,
                0x1000,
                || panic!("READ_NPU_OPP is unprivileged and must not check CAP_SYS_RAWIO"),
                || panic!("READ_NPU_OPP must not query telemetry snapshot"),
                || Ok(sample),
                |bytes| {
                    copied.extend_from_slice(bytes);
                    Ok(())
                },
                || op_worker.lock().unwrap(),
                || panic!("READ_NPU_OPP must not enter legacy locked path"),
            );
            let _ = tx.send((res, copied));
        });
        let (res, copied) = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("READ_NPU_OPP blocked on held operation lock");
        assert!(matches!(res, Ok(0)));
        assert_eq!(
            copied.as_slice(),
            bytemuck::bytes_of(&encode_opp_state(sample))
        );
        drop(held);
        worker.join().unwrap();

        // Fixed-clock board without power endpoint returns OperationNotSupported.
        let res_nosup = dispatch_card1_ioctl(
            READ_NPU_OPP,
            0x1000,
            || panic!("no cap check"),
            || panic!("no telemetry"),
            || Err(rknpu::Error::NotSupported),
            |_| panic!("no copy on error"),
            || panic!("no op lock"),
            || panic!("no legacy"),
        );
        assert!(matches!(
            res_nosup,
            Err(StarryError::Vfs(VfsError::OperationNotSupported))
        ));
    }

    #[test]
    fn card1_submit_waiter_reports_irq_enabled_and_clears_status_before_launch() {
        let core_idx = 1;
        let prev = NPU_IRQ_ENABLED[core_idx].swap(true, Ordering::AcqRel);
        NPU_IRQ_STATUS[core_idx].store(0xc, Ordering::Release);

        let state = SubmitWaitState::default();
        let mut waiter = Card1SubmitWaiter::new(&state);
        assert!(waiter.core_irq_enabled(core_idx));
        assert!(!waiter.core_irq_enabled(RKNPU_MAX_CORES));

        waiter.before_core_launch(core_idx);
        assert_eq!(NPU_IRQ_STATUS[core_idx].load(Ordering::Acquire), 0);

        NPU_IRQ_ENABLED[core_idx].store(prev, Ordering::Release);
    }

    #[test]
    fn mem_create_with_nonzero_handle_resolves_imported_gem_without_reallocation() {
        let mut table = HandleTable::new();
        let local = table.insert(77, 0xffff_1000_0000, 0x8000).unwrap();
        let info = GemBufferInfo {
            obj_addr: 0xffff_1000_0000,
            dma_addr: 0x4000_0000,
            size: 0x8000,
            flags: RKNPU_MEM_CACHEABLE,
            cache_policy: GemCachePolicy::Cacheable,
        };

        // `librknnrt.so` passes `handle = prime.handle` and `size = 0`.
        let mut args = RknpuMemCreate {
            handle: local,
            size: 0,
            ..Default::default()
        };
        resolve_existing_mem_create(&table, &mut args, |global| {
            assert_eq!(global, 77);
            Ok(info)
        })
        .unwrap();
        assert_eq!(args.handle, local);
        assert_eq!(args.size, 0x8000);
        assert_eq!(args.obj_addr, 0xffff_1000_0000);
        assert_eq!(args.dma_addr, 0x4000_0000);
        assert_eq!(args.sram_size, 0);

        // Requesting a sub-size <= backing size also succeeds and reports full backing size.
        let mut sub_args = RknpuMemCreate {
            handle: local,
            size: 0x4000,
            ..Default::default()
        };
        resolve_existing_mem_create(&table, &mut sub_args, |_| Ok(info)).unwrap();
        assert_eq!(sub_args.size, 0x8000);

        // Oversized request is rejected with InvalidInput.
        let mut oversized = RknpuMemCreate {
            handle: local,
            size: 0x8001,
            ..Default::default()
        };
        assert_eq!(
            resolve_existing_mem_create(&table, &mut oversized, |_| Ok(info)),
            Err(VfsError::InvalidInput)
        );

        // Foreign / unknown local handle is rejected without calling the driver.
        let mut foreign = RknpuMemCreate {
            handle: local + 1,
            size: 0,
            ..Default::default()
        };
        assert_eq!(
            resolve_existing_mem_create(&table, &mut foreign, |_| {
                panic!("foreign handle must fail before driver lookup")
            }),
            Err(VfsError::InvalidInput)
        );
    }

    #[test]
    fn gem_close_and_destroy_share_quarantine_safe_handle_removal() {
        let mut table = HandleTable::new();
        let local = table.insert(55, 0x1000_0000, 0x2000).unwrap();

        // Quarantined device must keep the handle tracked in HandleTable.
        assert_eq!(
            destroy_local_handle_in(&mut table, local, |global| {
                assert_eq!(global, 55);
                Err(rknpu::Error::Quarantined)
            }),
            Err(VfsError::Io)
        );
        assert_eq!(table.global_handle(local), Ok(55));

        // Successful destroy removes the local handle.
        assert_eq!(
            destroy_local_handle_in(&mut table, local, |global| {
                assert_eq!(global, 55);
                Ok(())
            }),
            Ok(())
        );
        assert_eq!(table.global_handle(local), Err(VfsError::InvalidInput));
    }

    #[test]
    fn exported_gem_buffer_implements_dmabuf_sync_stat_open_flags_and_unified_resolver() {
        use core::sync::atomic::AtomicUsize;

        use crate::file::dmabuf::{
            DMA_BUF_SYNC_END, DMA_BUF_SYNC_READ, DMA_BUF_SYNC_WRITE, file_as_contiguous_dmabuf,
        };

        #[derive(Default)]
        struct SpySync {
            to_dev: AtomicUsize,
            from_dev: AtomicUsize,
        }
        impl ImportedSyncOps for SpySync {
            fn prepare_for_device(&self, _offset: usize, len: usize) {
                self.to_dev.fetch_add(len, Ordering::SeqCst);
            }
            fn complete_for_cpu(&self, _offset: usize, len: usize) {
                self.from_dev.fetch_add(len, Ordering::SeqCst);
            }
        }

        let spy = Arc::new(SpySync::default());
        let range = PhysAddrRange::from_start_size(0x4000_0000.into(), 0x4000);
        let exported = Arc::new(ExportedGemBuffer::with_sync(
            range,
            0xffff_8000_0000,
            GemCachePolicy::Cacheable,
            Some(spy.clone()),
            spy.clone(),
        ));

        assert_eq!(exported.open_flags(), O_RDWR);
        assert_eq!(exported.stat().unwrap().size, 0x4000);
        assert!(exported.sync(0).is_err());
        assert!(exported.sync(DMA_BUF_SYNC_END).is_err());
        exported.sync(DMA_BUF_SYNC_READ).unwrap();
        exported.sync(DMA_BUF_SYNC_READ | DMA_BUF_SYNC_END).unwrap();
        exported.sync(DMA_BUF_SYNC_WRITE).unwrap();
        exported
            .sync(DMA_BUF_SYNC_WRITE | DMA_BUF_SYNC_END)
            .unwrap();
        assert_eq!(spy.from_dev.load(Ordering::SeqCst), 0x8000);
        assert_eq!(spy.to_dev.load(Ordering::SeqCst), 0x4000);

        let as_file: Arc<dyn FileLike> = exported;
        let resolved = file_as_contiguous_dmabuf(as_file)
            .expect("ExportedGemBuffer must resolve via unified ContiguousDmaBuf");
        assert_eq!(resolved.dma_phys_base(), 0x4000_0000);
        assert_eq!(resolved.dma_size(), 0x4000);
        assert_eq!(resolved.dma_cpu_base(), Some(0xffff_8000_0000));
        assert_eq!(resolved.dma_coherency(), DmaCoherencyKind::Cached);
        let ops = resolved
            .dma_sync_ops()
            .expect("cached ExportedGemBuffer must expose DmaCacheSync");
        ops.sync_for_device(0, 0x1000);
        ops.sync_for_cpu(0, 0x1000);
        assert_eq!(spy.to_dev.load(Ordering::SeqCst), 0x5000);
        assert_eq!(spy.from_dev.load(Ordering::SeqCst), 0x9000);

        // Any backing with `sync_ops: Some(_)` (including NonCacheable / WriteCombine
        // OwnedGems backed by cached ContiguousArray RAM) must map PhysicalCached to
        // prevent ARM64 mismatched memory-attribute aliasing. Only coherent backings
        // (`sync_ops: None`) map Physical.
        for policy in [
            GemCachePolicy::Cacheable,
            GemCachePolicy::NonCacheable,
            GemCachePolicy::WriteCombine,
        ] {
            let owned_like = ExportedGemBuffer::with_sync(
                range,
                0xffff_8000_0000,
                policy,
                Some(spy.clone()),
                spy.clone(),
            );
            assert!(matches!(
                owned_like.device_mmap_kind(),
                DeviceMmap::PhysicalCached(actual, Some(_)) if actual == range
            ));
            assert!(
                matches!(owned_like.device_mmap_kind_resolved(), DeviceMmap::PhysicalCachedResolvedPageCapped(actual, Some(_)) if actual == range)
            );
        }

        let coherent_export = ExportedGemBuffer::with_sync(
            range,
            0xffff_9000_0000,
            GemCachePolicy::NonCacheable,
            None,
            Arc::new(()),
        );
        assert!(matches!(
            coherent_export.device_mmap_kind_resolved(),
            DeviceMmap::PhysicalResolvedPageCapped(actual, Some(_)) if actual == range
        ));
        assert!(matches!(
            coherent_export.device_mmap_kind(),
            DeviceMmap::Physical(actual, Some(_)) if actual == range
        ));
    }

    #[test]
    fn drm_gem_close_is_write_only_and_never_copies_back() {
        // `_IOW('d', 0x09, struct drm_gem_close)` -> dir = 1 (`_IOC_WRITE`), no `_IOC_READ`.
        let gem_close_cmd = (1u32 << 30)
            | ((mem::size_of::<DrmGemClose>() as u32) << 16)
            | ((b'd' as u32) << 8)
            | DRM_IOCTL_GEM_CLOSE_NR;
        assert_eq!(gem_close_cmd, 0x4008_6409);
        assert!(!drm_ioctl_reads_back(gem_close_cmd));

        // `_IOWR('d', 0x2e, struct drm_prime_handle)` -> dir = 3 (`_IOC_READ | _IOC_WRITE`).
        let prime_fd_to_handle_cmd = (3u32 << 30)
            | ((mem::size_of::<DrmPrimeHande>() as u32) << 16)
            | ((b'd' as u32) << 8)
            | DRM_IOCTL_PRIME_FD_TO_HANDLE_NR;
        assert!(drm_ioctl_reads_back(prime_fd_to_handle_cmd));
    }
}
