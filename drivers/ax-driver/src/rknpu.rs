use alloc::{boxed::Box, collections::VecDeque, format, sync::Arc, vec::Vec};
use core::{
    any::Any,
    cell::UnsafeCell,
    hint::spin_loop,
    ptr::NonNull,
    sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering},
};

use ax_sync::RawSpinLock;
use log::{info, warn};
use rdrive::{
    DriverGeneric,
    probe::{
        OnProbeError,
        fdt::{FdtInfo, ResetLine, ResourcePrepareConfig},
    },
    register::ProbeFdt,
};
pub use rockchip_npu::{
    CoreCompletionWaiter, GemBufferInfo, GemCachePolicy, GemOwner, ImportedSyncOps,
    RKNPU_CORE_AUTO_MASK, RKNPU_CORE0_MASK, RKNPU_CORE1_MASK, RKNPU_CORE2_MASK, RKNPU_JOB_NONBLOCK,
    RKNPU_MAX_CORES, RKNPU_MEM_CACHEABLE, RknpuAction, RknpuTask, SubmitDeadline,
    ioctrl::{RknpuMemCreate, RknpuMemDestroy, RknpuMemMap, RknpuMemSync, RknpuSubmit},
};
use rockchip_npu::{
    GemPool, GemSyncOp, Rknpu, RknpuConfig, RknpuData, RknpuError, RknpuType, core_mask_for_index,
    normalize_core_mask_with_busy, registers::RknpuCore, run_action, submit_with_waiter,
    supported_core_count,
};

use crate::{BindingIrq, binding_irq_from_named_fdt_interrupt, mmio::iomap};

#[cfg(any(target_arch = "aarch64", test))]
mod power;
#[cfg(target_arch = "aarch64")]
pub use power::GovernorWorker;
#[cfg(any(target_arch = "aarch64", test))]
mod rock4d;

const NPU_CLOCK_NAME: &str = "clk_npu";
// Highest RK3588 NPU OPP that needs no more than the firmware-provided 750 mV.
const RK3588_NPU_FIXED_RATE_HZ: u64 = 800_000_000;
const NPU_SUPPLY: &str = "rknpu-supply";
const RK3588_NPU_MEM_SUPPLY: &str = "mem-supply";

const DEVICE_OPERATIONAL: u8 = 0;
const DEVICE_QUARANTINED: u8 = 1;

const SHORT_SPIN_ITERS: u64 = 64;
const SHORT_SPIN_WINDOW_NS: u64 = 50_000;
const NANOS_PER_MILLISECOND: u64 = 1_000_000;

/// Number of scheduler wait buckets: one per hardware core (`0..RKNPU_MAX_CORES`)
/// plus one shared bucket for `RKNPU_CORE_AUTO_MASK` and multi-core requests.
pub const SCHED_WAIT_BUCKETS: usize = RKNPU_MAX_CORES + 1;
/// Bucket index for `RKNPU_CORE_AUTO_MASK` and multi-core requests.
pub const SCHED_BUCKET_MULTI: usize = RKNPU_MAX_CORES;
/// Bitmask addressing every scheduler wait bucket.
pub const SCHED_ALL_BUCKETS_MASK: u32 = (1u32 << SCHED_WAIT_BUCKETS) - 1;

/// Lock-free per-core MMIO virtual bases published once at probe for hard-IRQ ACK.
static ACK_CORE_VADDR: [AtomicUsize; RKNPU_MAX_CORES] = [
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
];

const fn sched_bucket_for_mask(normalized_req: u32) -> usize {
    match normalized_req {
        RKNPU_CORE0_MASK => 0,
        RKNPU_CORE1_MASK => 1,
        RKNPU_CORE2_MASK => 2,
        _ => SCHED_BUCKET_MULTI,
    }
}

const fn sched_wake_buckets_for_mask(core_mask: u32) -> u32 {
    if core_mask == RKNPU_CORE_AUTO_MASK {
        return SCHED_ALL_BUCKETS_MASK;
    }
    let mut buckets = 1u32 << SCHED_BUCKET_MULTI;
    if core_mask & RKNPU_CORE0_MASK != 0 {
        buckets |= 1u32 << 0;
    }
    if core_mask & RKNPU_CORE1_MASK != 0 {
        buckets |= 1u32 << 1;
    }
    if core_mask & RKNPU_CORE2_MASK != 0 {
        buckets |= 1u32 << 2;
    }
    buckets
}

/// OS-supplied blocking wait hooks for both scheduler queue contention and
/// per-core hardware completion interrupts.
pub trait SubmitWaiter: CoreCompletionWaiter {
    /// Blocks the current task until either `ready()` returns `true` or the
    /// monotonic clock reaches `deadline_ns`.
    fn wait_scheduler(
        &mut self,
        bucket: usize,
        deadline_ns: u64,
        now_ns: u64,
        ready: &dyn Fn() -> bool,
    );

    /// Optional, bounded head-of-line probe outside the scheduler lock.
    /// A hit only retries admission; it never grants or removes a reservation.
    fn try_short_handoff(
        &mut self,
        _deadline_ns: u64,
        _now_ns: u64,
        _ready: &dyn Fn() -> bool,
    ) -> bool {
        false
    }

    /// Fallback wait invoked only when no scheduler waker is registered on the
    /// runtime (for polling callers or tests without a wait queue backend).
    fn wait_scheduler_fallback(&mut self, spin_iters: u64, elapsed_ns: u64) {
        let _ = (spin_iters, elapsed_ns);
        spin_loop();
    }
}

struct PollingSubmitWaiter<'a, F: FnMut()> {
    on_yield: &'a mut F,
}

impl<F: FnMut()> CoreCompletionWaiter for PollingSubmitWaiter<'_, F> {
    fn wait_for_cores(
        &mut self,
        _inflight_mask: u32,
        _deadline: SubmitDeadline,
        _now_ns: u64,
        wait_iters: u64,
    ) {
        if wait_iters <= SHORT_SPIN_ITERS {
            spin_loop();
        } else {
            (self.on_yield)();
        }
    }

    fn wait_clear(&mut self, wait_iters: u64) {
        if wait_iters <= SHORT_SPIN_ITERS {
            spin_loop();
        } else {
            (self.on_yield)();
        }
    }
}

impl<F: FnMut()> SubmitWaiter for PollingSubmitWaiter<'_, F> {
    fn wait_scheduler(
        &mut self,
        _bucket: usize,
        _deadline_ns: u64,
        _now_ns: u64,
        _ready: &dyn Fn() -> bool,
    ) {
        (self.on_yield)();
    }

    fn wait_scheduler_fallback(&mut self, spin_iters: u64, elapsed_ns: u64) {
        if spin_iters <= SHORT_SPIN_ITERS && elapsed_ns < SHORT_SPIN_WINDOW_NS {
            spin_loop();
        } else {
            (self.on_yield)();
        }
    }
}

#[derive(Clone)]
enum SchedWaker {
    Static(fn(u32)),
    #[cfg(test)]
    Dynamic(Arc<dyn Fn(u32) + Send + Sync>),
}

impl SchedWaker {
    fn wake(&self, bucket_mask: u32) {
        if bucket_mask == 0 {
            return;
        }
        match self {
            Self::Static(f) => f(bucket_mask),
            #[cfg(test)]
            Self::Dynamic(f) => f(bucket_mask),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    #[error("Rockchip NPU is unavailable or the requested object was not found")]
    NotFound,
    #[error("Rockchip NPU is busy")]
    Busy,
    #[error("Rockchip NPU request timed out")]
    TimedOut,
    #[error("Rockchip NPU execution could not be stopped safely; the device is quarantined")]
    Quarantined,
    #[error("Rockchip NPU power fault interrupted admission; resubmit after recovery")]
    PowerSuspended,
    #[error("Rockchip NPU power regulator read failed")]
    PowerRead,
    #[error("Rockchip NPU request contains invalid data")]
    InvalidData,
    #[error("Rockchip NPU allocation or quota exhausted")]
    NoMemory,
    #[error("Rockchip NPU operation is not supported by this device")]
    NotSupported,
}

/// Bitmask flags reported in [`OppSnapshot::flags`].
/// Hardware registers were read directly to construct this snapshot.
pub const OPP_FLAG_LIVE_HW: u32 = 1 << 0;
/// Power transitions are paused after a regulator/clock fault until a validated restart.
pub const OPP_FLAG_SUSPENDED: u32 = 1 << 1;
/// The NPU device is fault-quarantined; hardware rail access is disabled.
pub const OPP_FLAG_QUARANTINED: u32 = 1 << 2;
/// The background OPP governor worker is currently registered and active.
pub const OPP_FLAG_GOVERNOR_ACTIVE: u32 = 1 << 3;

/// Atomic operating-point snapshot combining frequency, voltage, SRAM read
/// margin, ceiling, transition generation, and state flags.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OppSnapshot {
    pub hz: u32,
    pub uv: u32,
    pub read_margin: u32,
    pub max_hz: u32,
    /// Publication generation (wrapping). Repeated reads can share a value.
    pub seq: u64,
    pub flags: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TelemetrySnapshot {
    pub submit_total: u64,
    pub submit_ok: u64,
    pub busy_rejects: u64,
    pub wait_contentions: u64,
    pub wait_ns_total: u64,
    pub timeout_recoveries: u64,
    pub shared_reset_skips: u64,
    pub per_core_jobs: [u64; RKNPU_MAX_CORES],
    pub per_core_completed: [u64; RKNPU_MAX_CORES],
    pub per_core_busy_ns: [u64; RKNPU_MAX_CORES],
    pub max_concurrent_cores: u32,
    pub quarantined: bool,
}

struct TelemetryCounters {
    submit_total: AtomicU64,
    submit_ok: AtomicU64,
    busy_rejects: AtomicU64,
    wait_contentions: AtomicU64,
    wait_ns_total: AtomicU64,
    timeout_recoveries: AtomicU64,
    shared_reset_skips: AtomicU64,
    per_core_jobs: [AtomicU64; RKNPU_MAX_CORES],
    per_core_completed: [AtomicU64; RKNPU_MAX_CORES],
    per_core_busy_ns: [AtomicU64; RKNPU_MAX_CORES],
    max_concurrent_cores: AtomicU32,
}

impl TelemetryCounters {
    const fn new() -> Self {
        Self {
            submit_total: AtomicU64::new(0),
            submit_ok: AtomicU64::new(0),
            busy_rejects: AtomicU64::new(0),
            wait_contentions: AtomicU64::new(0),
            wait_ns_total: AtomicU64::new(0),
            timeout_recoveries: AtomicU64::new(0),
            shared_reset_skips: AtomicU64::new(0),
            per_core_jobs: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            per_core_completed: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            per_core_busy_ns: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            max_concurrent_cores: AtomicU32::new(0),
        }
    }

    fn record_acquire(&self, acquired_mask: u32, total_busy_mask: u32) {
        self.submit_total.fetch_add(1, Ordering::Relaxed);
        for (core_idx, counter) in self.per_core_jobs.iter().enumerate() {
            if acquired_mask & core_mask_for_index(core_idx) != 0 {
                counter.fetch_add(1, Ordering::Relaxed);
            }
        }
        let concurrent = total_busy_mask.count_ones();
        self.max_concurrent_cores
            .fetch_max(concurrent, Ordering::Relaxed);
    }

    fn record_wait(&self, wait_ns: u64) {
        self.wait_ns_total.fetch_add(wait_ns, Ordering::Relaxed);
    }

    fn record_completion(&self, acquired_mask: u32) {
        self.submit_ok.fetch_add(1, Ordering::Relaxed);
        for (core_idx, counter) in self.per_core_completed.iter().enumerate() {
            if acquired_mask & core_mask_for_index(core_idx) != 0 {
                counter.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn record_release(&self, acquired_mask: u32, elapsed_ns: u64) {
        for (core_idx, counter) in self.per_core_busy_ns.iter().enumerate() {
            if acquired_mask & core_mask_for_index(core_idx) != 0 {
                counter.fetch_add(elapsed_ns, Ordering::Relaxed);
            }
        }
    }

    fn snapshot(&self, quarantined: bool) -> TelemetrySnapshot {
        TelemetrySnapshot {
            submit_total: self.submit_total.load(Ordering::Relaxed),
            submit_ok: self.submit_ok.load(Ordering::Relaxed),
            busy_rejects: self.busy_rejects.load(Ordering::Relaxed),
            wait_contentions: self.wait_contentions.load(Ordering::Relaxed),
            wait_ns_total: self.wait_ns_total.load(Ordering::Relaxed),
            timeout_recoveries: self.timeout_recoveries.load(Ordering::Relaxed),
            shared_reset_skips: self.shared_reset_skips.load(Ordering::Relaxed),
            per_core_jobs: [
                self.per_core_jobs[0].load(Ordering::Relaxed),
                self.per_core_jobs[1].load(Ordering::Relaxed),
                self.per_core_jobs[2].load(Ordering::Relaxed),
            ],
            per_core_completed: [
                self.per_core_completed[0].load(Ordering::Relaxed),
                self.per_core_completed[1].load(Ordering::Relaxed),
                self.per_core_completed[2].load(Ordering::Relaxed),
            ],
            per_core_busy_ns: [
                self.per_core_busy_ns[0].load(Ordering::Relaxed),
                self.per_core_busy_ns[1].load(Ordering::Relaxed),
                self.per_core_busy_ns[2].load(Ordering::Relaxed),
            ],
            max_concurrent_cores: self.max_concurrent_cores.load(Ordering::Relaxed),
            quarantined,
        }
    }
}

crate::model_register!(
    name: "Rockchip NPU",
    level: ProbeLevel::PostKernel,
    priority: ProbePriority::DEFAULT,
    probe_kinds: &[
        ProbeKind::Fdt {
            compatibles: &["rockchip,rk3576-rknpu", "rockchip,rk3588-rknpu"],
            on_probe: probe
        }
    ],
);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DeviceState {
    Operational,
    Quarantined,
}

impl DeviceState {
    fn ensure_operational(self) -> Result<(), Error> {
        if matches!(self, Self::Quarantined) {
            Err(Error::Quarantined)
        } else {
            Ok(())
        }
    }
}

trait ResetControl: Send + Sync {
    fn name(&self) -> Option<&str>;
    fn raw_id(&self) -> u64;
    fn reset(&self) -> Result<(), Error>;
}

impl ResetControl for ResetLine {
    fn name(&self) -> Option<&str> {
        ResetLine::name(self)
    }

    fn raw_id(&self) -> u64 {
        ResetLine::id(self).raw()
    }

    fn reset(&self) -> Result<(), Error> {
        ResetLine::reset(self).map_err(|err| {
            log::error!(
                "RKNPU reset {:?} ({:#x}) failed after timeout: {err}",
                ResetLine::name(self),
                ResetLine::id(self).raw()
            );
            Error::Quarantined
        })
    }
}

// ROCK 4D CRU reset IDs from the RK3576 NPU node. Do not infer reset
// ownership from a suffix or accept an unrecognized line as a shared reset.
const RK3576_RESETS: [(&str, u64); 4] = [
    ("srst_a0", 0x1c9),
    ("srst_a1", 0x1d0),
    ("srst_a_cbuf", 0x200),
    ("srst_h_cbuf", 0x20c),
];

struct CoreSlot {
    core: UnsafeCell<RknpuCore>,
    in_use: AtomicBool,
}

// SAFETY: mutable access to `core` is strictly gated by `CoreSchedulerState::busy_mask`
// and verified by `in_use` compare_exchange before creating any `&mut RknpuCore`.
unsafe impl Send for CoreSlot {}
unsafe impl Sync for CoreSlot {}

#[derive(Debug, Clone, Copy)]
struct WaiterEntry {
    id: u64,
    requested_mask: u32,
    suspension_epoch: u64,
}

struct CoreSchedulerState {
    busy_mask: u32,
    auto_core_cursor: usize,
    next_waiter_id: u64,
    waiters: VecDeque<WaiterEntry>,
    reservation_epochs: [Option<u64>; RKNPU_MAX_CORES],
    released_ns: [u64; RKNPU_MAX_CORES],
    waker: Option<SchedWaker>,
}

impl CoreSchedulerState {
    const fn new() -> Self {
        Self {
            busy_mask: 0,
            auto_core_cursor: 0,
            next_waiter_id: 1,
            waiters: VecDeque::new(),
            reservation_epochs: [None; RKNPU_MAX_CORES],
            released_ns: [0; RKNPU_MAX_CORES],
            waker: None,
        }
    }

    fn reserve(&mut self, mask: u32, epoch: u64) {
        for (core_idx, reservation) in self.reservation_epochs.iter_mut().enumerate() {
            if mask & core_mask_for_index(core_idx) != 0 {
                *reservation = Some(epoch);
            }
        }
    }

    fn drop_stale_reservations(&mut self, epoch: u64) -> u32 {
        let mut cleared = 0u32;
        for (core_idx, reservation) in self.reservation_epochs.iter_mut().enumerate() {
            let bit = core_mask_for_index(core_idx);
            if reservation.is_some_and(|old| old != epoch) {
                self.busy_mask &= !bit;
                *reservation = None;
                cleared |= bit;
            }
        }
        cleared
    }

    fn finish_reservation(&mut self, mask: u32, epoch: u64) {
        for (core_idx, reservation) in self.reservation_epochs.iter_mut().enumerate() {
            if mask & core_mask_for_index(core_idx) != 0 && *reservation == Some(epoch) {
                *reservation = None;
            }
        }
    }

    #[cfg(any(target_arch = "aarch64", test))]
    fn release_reservation(&mut self, mask: u32, epoch: u64) {
        for (core_idx, reservation) in self.reservation_epochs.iter_mut().enumerate() {
            let bit = core_mask_for_index(core_idx);
            if mask & bit != 0 && *reservation == Some(epoch) {
                self.busy_mask &= !bit;
                *reservation = None;
            }
        }
    }
}

/// Admission metrics for one synchronous submit, including queued timeouts.
#[derive(Default, Debug)]
pub struct Admission {
    pub queued: bool,
    pub wait_ns: u64,
    /// Drop entry to queued single-core claim, when release fell inside the wait.
    pub handoff_ns: Option<u64>,
    pub queue_timeout: bool,
    pub fault: bool,
}

struct RknpuRuntime {
    #[cfg(any(target_arch = "aarch64", test))]
    meter: Option<Arc<power::Meter>>,
    name: &'static str,
    rknpu_type: RknpuType,
    hw_version: u32,
    data: RknpuData,
    user_submit_supported: bool,
    iommu_enabled: bool,
    supported_mask: u32,
    binding_irqs: [Option<BindingIrq>; RKNPU_MAX_CORES],
    state: AtomicU8,
    gem: RawSpinLock<GemPool>,
    scheduler: RawSpinLock<CoreSchedulerState>,
    #[cfg(test)]
    busy_at_core0_publish: AtomicU64,
    #[cfg(test)]
    after_execution: Option<fn(&RknpuRuntime)>,
    sched_seq: [AtomicU64; SCHED_WAIT_BUCKETS],
    core_slots: Vec<CoreSlot>,
    resets: Vec<Box<dyn ResetControl>>,
    telemetry: TelemetryCounters,
}

struct RknpuDevice {
    runtime: Arc<RknpuRuntime>,
}

impl DriverGeneric for RknpuDevice {
    fn name(&self) -> &str {
        self.runtime.name
    }
}

struct WaiterGuard<'a> {
    runtime: &'a RknpuRuntime,
    waiter_id: u64,
    requested_mask: u32,
    armed: bool,
}

impl<'a> WaiterGuard<'a> {
    fn new(runtime: &'a RknpuRuntime, waiter_id: u64, requested_mask: u32) -> Self {
        Self {
            runtime,
            waiter_id,
            requested_mask,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for WaiterGuard<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let wake = {
            let mut sched = self.runtime.scheduler.lock();
            if let Some(pos) = sched.waiters.iter().position(|w| w.id == self.waiter_id) {
                sched.waiters.remove(pos);
                if !sched.waiters.is_empty() {
                    let buckets = sched_wake_buckets_for_mask(self.requested_mask);
                    self.runtime.bump_sched_seq(buckets);
                    sched.waker.clone().map(|w| (w, buckets))
                } else {
                    None
                }
            } else {
                None
            }
        };
        if let Some((waker, buckets)) = wake {
            waker.wake(buckets);
        }
    }
}

struct CoreLease<'a> {
    #[cfg(test)]
    after_publish: Option<fn()>,
    runtime: &'a RknpuRuntime,
    #[cfg(any(target_arch = "aarch64", test))]
    execution: Option<power::Execution>,
    acquired_mask: u32,
    acquired_at_ns: u64,
    clock: fn() -> u64,
}

impl<'a> CoreLease<'a> {
    fn cores_mut(&mut self) -> heapless::Vec<(usize, &mut RknpuCore), RKNPU_MAX_CORES> {
        let mut refs = heapless::Vec::new();
        for (core_idx, slot) in self.runtime.core_slots.iter().enumerate() {
            if self.acquired_mask & core_mask_for_index(core_idx) != 0 {
                // SAFETY: `CoreLease` holds exclusive ownership of every `core_idx` bit
                // in `acquired_mask`, enforced by `scheduler.busy_mask` and `slot.in_use`.
                let core = unsafe { &mut *slot.core.get() };
                // Each distinct hardware mask bit contributes at most one slot.
                assert!(refs.push((core_idx, core)).is_ok());
            }
        }
        refs
    }
}

impl Drop for CoreLease<'_> {
    fn drop(&mut self) {
        let released = (self.clock)();
        let elapsed_ns = released.saturating_sub(self.acquired_at_ns);
        // End metering before a successor can take over the same core.
        #[cfg(any(target_arch = "aarch64", test))]
        drop(self.execution.take());
        #[cfg(test)]
        if let Some(hook) = self.runtime.after_execution {
            hook(self.runtime);
        }
        // A probing head can claim immediately after the Release sequence
        // update, before the explicit wake. Publish busy time to both paths.
        self.runtime
            .telemetry
            .record_release(self.acquired_mask, elapsed_ns);
        for (core_idx, slot) in self.runtime.core_slots.iter().enumerate() {
            if self.acquired_mask & core_mask_for_index(core_idx) != 0 {
                slot.in_use.store(false, Ordering::Release);
            }
        }
        let buckets = sched_wake_buckets_for_mask(self.acquired_mask);
        let waker = {
            let mut sched = self.runtime.scheduler.lock();
            sched.busy_mask &= !self.acquired_mask;
            for (idx, stamp) in sched.released_ns.iter_mut().enumerate() {
                if self.acquired_mask & core_mask_for_index(idx) != 0 {
                    *stamp = released;
                }
            }
            self.runtime.bump_sched_seq(buckets);
            sched.waker.clone()
        };
        #[cfg(test)]
        if let Some(hook) = self.after_publish {
            hook();
        }
        if let Some(waker) = waker {
            waker.wake(buckets);
        }
    }
}

impl RknpuRuntime {
    #[cfg(test)]
    fn from_rknpu(npu: Rknpu, resets: Vec<Box<dyn ResetControl>>) -> Result<Self, Error> {
        Self::from_rknpu_with_irqs(npu, resets, [None, None, None])
    }

    fn from_rknpu_with_irqs(
        npu: Rknpu,
        resets: Vec<Box<dyn ResetControl>>,
        binding_irqs: [Option<BindingIrq>; RKNPU_MAX_CORES],
    ) -> Result<Self, Error> {
        let hw_version = npu.get_hw_version();
        let user_submit_supported = npu.user_submit_supported();
        let parts = npu.into_parts();
        let core_count = parts.cores.len();
        let required_cores = supported_core_count(parts.data.core_mask);
        if core_count < required_cores {
            return Err(Error::InvalidData);
        }

        let core_slots = parts
            .cores
            .into_iter()
            .map(|core| CoreSlot {
                core: UnsafeCell::new(core),
                in_use: AtomicBool::new(false),
            })
            .collect();

        Ok(Self {
            name: "rockchip-npu",
            rknpu_type: parts.config.rknpu_type,
            hw_version,
            supported_mask: parts.data.core_mask,
            binding_irqs,
            data: parts.data,
            user_submit_supported,
            iommu_enabled: parts.iommu_enabled,
            state: AtomicU8::new(DEVICE_OPERATIONAL),
            gem: RawSpinLock::new(parts.gem),
            scheduler: RawSpinLock::new(CoreSchedulerState::new()),
            #[cfg(test)]
            busy_at_core0_publish: AtomicU64::new(u64::MAX),
            #[cfg(test)]
            after_execution: None,
            sched_seq: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
            core_slots,
            resets,
            #[cfg(any(target_arch = "aarch64", test))]
            meter: None,
            telemetry: TelemetryCounters::new(),
        })
    }

    fn bump_sched_seq(&self, bucket_mask: u32) {
        for (idx, seq) in self.sched_seq.iter().enumerate() {
            if bucket_mask & (1u32 << idx) != 0 {
                // Capture at the publication itself, even if the releaser
                // is preempted before it leaves the scheduler lock.
                #[cfg(test)]
                if idx == 0 {
                    self.busy_at_core0_publish.store(
                        self.telemetry_snapshot().per_core_busy_ns[0],
                        Ordering::Relaxed,
                    );
                }
                seq.fetch_add(1, Ordering::Release);
            }
        }
    }

    fn set_sched_waker(&self, waker: SchedWaker) {
        {
            let mut sched = self.scheduler.lock();
            sched.waker = Some(waker.clone());
            self.bump_sched_seq(SCHED_ALL_BUCKETS_MASK);
        }
        waker.wake(SCHED_ALL_BUCKETS_MASK);
    }

    #[cfg(any(target_arch = "aarch64", test))]
    fn notify_all_waiters(&self) {
        let waker = {
            let sched = self.scheduler.lock();
            self.bump_sched_seq(SCHED_ALL_BUCKETS_MASK);
            sched.waker.clone()
        };
        if let Some(waker) = waker {
            waker.wake(SCHED_ALL_BUCKETS_MASK);
        }
    }

    #[cfg(any(target_arch = "aarch64", test))]
    fn attach_meter(self: &Arc<Self>, meter: &Arc<power::Meter>) {
        let weak = Arc::downgrade(self);
        meter.set_state_change_hook(Arc::new(move || {
            if let Some(runtime) = weak.upgrade() {
                runtime.notify_all_waiters();
            }
        }));
    }

    fn device_state(&self) -> DeviceState {
        if self.state.load(Ordering::Acquire) == DEVICE_QUARANTINED {
            DeviceState::Quarantined
        } else {
            DeviceState::Operational
        }
    }

    fn ensure_operational(&self) -> Result<(), Error> {
        self.device_state().ensure_operational()
    }

    fn quarantine_locked(&self, sched: &CoreSchedulerState) -> Option<SchedWaker> {
        self.state.store(DEVICE_QUARANTINED, Ordering::Release);
        #[cfg(any(target_arch = "aarch64", test))]
        if let Some(meter) = &self.meter {
            meter.quarantine();
        }
        self.bump_sched_seq(SCHED_ALL_BUCKETS_MASK);
        sched.waker.clone()
    }

    #[cfg(test)]
    fn quarantine(&self) {
        let waker = {
            let sched = self.scheduler.lock();
            self.quarantine_locked(&sched)
        };
        if let Some(waker) = waker {
            waker.wake(SCHED_ALL_BUCKETS_MASK);
        }
    }

    fn telemetry_snapshot(&self) -> TelemetrySnapshot {
        self.telemetry
            .snapshot(self.device_state() == DeviceState::Quarantined)
    }

    #[cfg(any(target_arch = "aarch64", test))]
    fn cached_opp_snapshot(&self) -> Option<OppSnapshot> {
        self.meter
            .as_ref()
            .and_then(|meter| meter.cached_opp_snapshot())
    }

    fn normalize_requested_mask(&self, requested_mask: u32) -> Result<u32, Error> {
        if requested_mask == RKNPU_CORE_AUTO_MASK {
            return Ok(RKNPU_CORE_AUTO_MASK);
        }
        let mut dummy_cursor = 0;
        normalize_core_mask_with_busy(self.supported_mask, requested_mask, 0, &mut dummy_cursor)
            .map_err(|_| Error::InvalidData)
    }

    // Lock order: scheduler -> meter activity. No rail access under either lock.
    fn admission_epoch(&self) -> Result<u64, Error> {
        self.ensure_operational()?;
        #[cfg(any(target_arch = "aarch64", test))]
        if let Some(meter) = &self.meter {
            return meter.admission_epoch();
        }
        Ok(0)
    }

    #[cfg(test)]
    fn try_claim_locked(
        &self,
        sched: &mut CoreSchedulerState,
        normalized_req: u32,
        my_waiter_id: Option<u64>,
        epoch: u64,
    ) -> Option<u32> {
        let mut ignored = 0u32;
        self.try_claim_locked_with_wake(sched, normalized_req, my_waiter_id, epoch, &mut ignored)
    }

    fn try_claim_locked_with_wake(
        &self,
        sched: &mut CoreSchedulerState,
        normalized_req: u32,
        my_waiter_id: Option<u64>,
        epoch: u64,
        extra_wake_buckets: &mut u32,
    ) -> Option<u32> {
        // All enqueues pass here first, so obsolete entries form a prefix.
        // A stalled waiter must not reserve a fixed mask or an AUTO slot.
        let mut popped_stale = false;
        while sched
            .waiters
            .front()
            .is_some_and(|w| w.suspension_epoch != epoch)
        {
            sched.waiters.pop_front();
            popped_stale = true;
        }
        if popped_stale && !sched.waiters.is_empty() {
            *extra_wake_buckets |= SCHED_ALL_BUCKETS_MASK;
        }
        // A thread may have reserved cores and been preempted before
        // build_lease(). Power failure and recovery advance the epoch: such a
        // reservation is stale and must not block fresh requests. Do not touch
        // active leases (which have no reservation_epochs entry).
        let cleared = sched.drop_stale_reservations(epoch);
        if cleared != 0 {
            *extra_wake_buckets |= sched_wake_buckets_for_mask(cleared);
        }
        let mut ahead_fixed_mask = 0u32;
        let mut ahead_auto_count = 0usize;
        for waiter in &sched.waiters {
            if Some(waiter.id) == my_waiter_id {
                break;
            }
            if waiter.requested_mask == RKNPU_CORE_AUTO_MASK {
                ahead_auto_count += 1;
            } else {
                ahead_fixed_mask |= waiter.requested_mask;
            }
        }

        let free_mask = self.supported_mask & !sched.busy_mask;
        if normalized_req == RKNPU_CORE_AUTO_MASK {
            let avail = free_mask & !ahead_fixed_mask;
            if avail == 0 || (avail.count_ones() as usize) <= ahead_auto_count {
                return None;
            }
            let mut chosen = None;
            let mut supported_indices = [0usize; RKNPU_MAX_CORES];
            let mut count = 0usize;
            for core_idx in 0..RKNPU_MAX_CORES {
                let mask = core_mask_for_index(core_idx);
                if self.supported_mask & mask != 0 {
                    supported_indices[count] = core_idx;
                    count += 1;
                }
            }
            if count == 0 {
                return None;
            }
            let base_pos = sched.auto_core_cursor % count;
            for offset in 0..count {
                let pos = (base_pos + offset) % count;
                let mask = core_mask_for_index(supported_indices[pos]);
                if avail & mask != 0 {
                    sched.auto_core_cursor = (pos + 1) % count;
                    chosen = Some(mask);
                    break;
                }
            }
            let chosen_mask = chosen?;
            sched.busy_mask |= chosen_mask;
            sched.reserve(chosen_mask, epoch);
            return Some(chosen_mask);
        }

        if (sched.busy_mask & normalized_req) != 0 {
            return None;
        }
        if (ahead_fixed_mask & normalized_req) != 0 {
            return None;
        }
        if ahead_auto_count > 0
            && (free_mask & !normalized_req).count_ones() < ahead_auto_count as u32
        {
            return None;
        }
        sched.busy_mask |= normalized_req;
        sched.reserve(normalized_req, epoch);
        Some(normalized_req)
    }

    fn build_lease<'a>(
        &'a self,
        mut sched: ax_sync::RawSpinLockGuard<'a, CoreSchedulerState>,
        acquired_mask: u32,
        extra_wake_buckets: u32,
        epoch: u64,
        clock: fn() -> u64,
    ) -> Result<CoreLease<'a>, Error> {
        let total_busy_mask = sched.busy_mask;
        // Promote under the claim lock unless a callback must run first.
        // Revalidate the epoch even without a callback: the power worker
        // publishes suspension under the activity lock independently.
        if extra_wake_buckets != 0 {
            self.bump_sched_seq(extra_wake_buckets);
            if let Some(waker) = sched.waker.clone() {
                drop(sched);
                waker.wake(extra_wake_buckets);
                sched = self.scheduler.lock();
            }
        }
        #[cfg(any(target_arch = "aarch64", test))]
        let execution = match &self.meter {
            Some(meter) => match meter.begin(acquired_mask, epoch) {
                Ok(execution) => Some(execution),
                Err(error) => {
                    sched.release_reservation(acquired_mask, epoch);
                    let buckets = sched_wake_buckets_for_mask(acquired_mask);
                    self.bump_sched_seq(buckets);
                    let waker = sched.waker.clone();
                    drop(sched);
                    if let Some(waker) = waker {
                        waker.wake(buckets);
                    }
                    return Err(error);
                }
            },
            None => None,
        };
        #[cfg(not(any(target_arch = "aarch64", test)))]
        let _ = epoch;
        sched.finish_reservation(acquired_mask, epoch);
        drop(sched);
        for (core_idx, slot) in self.core_slots.iter().enumerate() {
            if acquired_mask & core_mask_for_index(core_idx) != 0 {
                let claimed = slot
                    .in_use
                    .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok();
                assert!(claimed, "RKNPU core {} double-claimed", core_idx);
            }
        }
        self.telemetry
            .record_acquire(acquired_mask, total_busy_mask);
        Ok(CoreLease {
            #[cfg(test)]
            after_publish: None,
            runtime: self,
            #[cfg(any(target_arch = "aarch64", test))]
            execution,
            acquired_mask,
            acquired_at_ns: clock(),
            clock,
        })
    }

    #[cfg(test)]
    fn acquire_cores(
        &self,
        mask: u32,
        nonblock: bool,
        timeout: u32,
        clock: fn() -> u64,
        on_yield: &mut impl FnMut(),
    ) -> Result<CoreLease<'_>, Error> {
        self.acquire_measured(
            mask,
            nonblock,
            timeout,
            clock,
            on_yield,
            &mut Admission::default(),
        )
    }

    #[cfg(test)]
    fn acquire_measured<'a>(
        &'a self,
        requested_mask: u32,
        nonblock: bool,
        timeout_ms: u32,
        clock: fn() -> u64,
        on_yield: &mut impl FnMut(),
        metrics: &mut Admission,
    ) -> Result<CoreLease<'a>, Error> {
        let mut waiter = PollingSubmitWaiter { on_yield };
        self.acquire_measured_with_waiter(
            requested_mask,
            nonblock,
            timeout_ms,
            clock,
            &mut waiter,
            metrics,
        )
    }

    fn acquire_measured_with_waiter<'a>(
        &'a self,
        requested_mask: u32,
        nonblock: bool,
        timeout_ms: u32,
        clock: fn() -> u64,
        waiter: &mut impl SubmitWaiter,
        metrics: &mut Admission,
    ) -> Result<CoreLease<'a>, Error> {
        self.ensure_operational()?;
        let normalized_req = self.normalize_requested_mask(requested_mask)?;

        let (waiter_id, epoch, fast_extra_wake) = {
            let mut sched = self.scheduler.lock();
            let epoch = self.admission_epoch()?;
            let mut extra_wake_buckets = 0u32;
            if let Some(acquired) = self.try_claim_locked_with_wake(
                &mut sched,
                normalized_req,
                None,
                epoch,
                &mut extra_wake_buckets,
            ) {
                return self.build_lease(sched, acquired, extra_wake_buckets, epoch, clock);
            }
            let extra_wake = if extra_wake_buckets != 0 {
                self.bump_sched_seq(extra_wake_buckets);
                sched.waker.clone().map(|w| (w, extra_wake_buckets))
            } else {
                None
            };
            if nonblock {
                self.telemetry.busy_rejects.fetch_add(1, Ordering::Relaxed);
                drop(sched);
                if let Some((waker, buckets)) = extra_wake {
                    waker.wake(buckets);
                }
                return Err(Error::Busy);
            }
            self.telemetry
                .wait_contentions
                .fetch_add(1, Ordering::Relaxed);
            let id = sched.next_waiter_id;
            sched.next_waiter_id = sched.next_waiter_id.wrapping_add(1).max(1);
            sched.waiters.push_back(WaiterEntry {
                id,
                requested_mask: normalized_req,
                suspension_epoch: epoch,
            });
            (id, epoch, extra_wake)
        };
        if let Some((waker, buckets)) = fast_extra_wake {
            waker.wake(buckets);
        }

        metrics.queued = true;
        let mut guard = WaiterGuard::new(self, waiter_id, normalized_req);
        let bucket = sched_bucket_for_mask(normalized_req);
        let wait_start_ns = clock();
        let deadline_ns = wait_start_ns
            .saturating_add(u64::from(timeout_ms).saturating_mul(NANOS_PER_MILLISECOND));
        let mut spin_iters: u64 = 0;

        let result = (|| -> Result<CoreLease<'a>, Error> {
            loop {
                let (observed_seq, has_waker, at_head, now_ns, extra_wake) = {
                    let mut sched = self.scheduler.lock();
                    let now = clock();
                    metrics.wait_ns = now.saturating_sub(wait_start_ns);
                    if self.admission_epoch()? != epoch {
                        return Err(Error::PowerSuspended);
                    }
                    if now >= deadline_ns {
                        metrics.queue_timeout = true;
                        return Err(Error::TimedOut);
                    }
                    let mut extra_wake_buckets = 0u32;
                    if let Some(acquired) = self.try_claim_locked_with_wake(
                        &mut sched,
                        normalized_req,
                        Some(waiter_id),
                        epoch,
                        &mut extra_wake_buckets,
                    ) {
                        if let Some(pos) = sched.waiters.iter().position(|w| w.id == waiter_id) {
                            sched.waiters.remove(pos);
                        }
                        if normalized_req == RKNPU_CORE_AUTO_MASK && !sched.waiters.is_empty() {
                            extra_wake_buckets |= SCHED_ALL_BUCKETS_MASK;
                        }
                        guard.disarm();
                        let handoff = if acquired.is_power_of_two() {
                            let released = sched.released_ns[acquired.trailing_zeros() as usize];
                            (released != 0 && released >= wait_start_ns)
                                .then(|| now.checked_sub(released))
                                .flatten()
                        } else {
                            None
                        };
                        let lease =
                            self.build_lease(sched, acquired, extra_wake_buckets, epoch, clock)?;
                        metrics.handoff_ns = handoff;
                        return Ok(lease);
                    }
                    let extra_wake = if extra_wake_buckets != 0 {
                        self.bump_sched_seq(extra_wake_buckets);
                        sched.waker.clone().map(|w| (w, extra_wake_buckets))
                    } else {
                        None
                    };
                    (
                        self.sched_seq[bucket].load(Ordering::Acquire),
                        sched.waker.is_some(),
                        bucket != SCHED_BUCKET_MULTI
                            && sched.waiters.front().is_some_and(|w| w.id == waiter_id),
                        now,
                        extra_wake,
                    )
                };
                if let Some((waker, buckets)) = extra_wake {
                    waker.wake(buckets);
                }
                if has_waker {
                    let ready = || self.sched_seq[bucket].load(Ordering::Acquire) != observed_seq;
                    if at_head && waiter.try_short_handoff(deadline_ns, now_ns, &ready) {
                        continue;
                    }
                    waiter.wait_scheduler(bucket, deadline_ns, now_ns, &ready);
                } else {
                    spin_iters = spin_iters.saturating_add(1);
                    waiter
                        .wait_scheduler_fallback(spin_iters, now_ns.saturating_sub(wait_start_ns));
                }
            }
        })();
        self.telemetry.record_wait(metrics.wait_ns);
        result
    }

    fn start_guard(&self) -> Result<ax_sync::RawSpinLockGuard<'_, CoreSchedulerState>, RknpuError> {
        let guard = self.scheduler.lock();
        self.ensure_operational()
            .map_err(|_| RknpuError::DeviceNotReady)?;
        Ok(guard)
    }

    // Fence under the same lock that grants cores and protects MMIO launch.
    // Quarantine is terminal for this runtime, including after successful
    // reset writes: CRU acknowledgements cannot prove that DMA has stopped.
    fn recover_fault(&self, lease: &CoreLease<'_>) -> Result<(), Error> {
        let (shared_busy, waker) = {
            let sched = self.scheduler.lock();
            self.ensure_operational()?;
            let waker = self.quarantine_locked(&sched);
            let shared_busy = sched.busy_mask != lease.acquired_mask;
            if shared_busy {
                self.telemetry
                    .shared_reset_skips
                    .fetch_add(1, Ordering::Relaxed);
            }
            (shared_busy, waker)
        };
        if let Some(waker) = waker {
            waker.wake(SCHED_ALL_BUCKETS_MASK);
        }
        if shared_busy {
            return Err(Error::Quarantined);
        }

        // Best-effort containment only. Validate the complete set before
        // pulsing any line, and never reset a peer or an unknown topology.
        if self.rknpu_type == RknpuType::Rk3576 && self.resets.len() == RK3576_RESETS.len() {
            let ordered = RK3576_RESETS.map(|(name, id)| {
                self.resets
                    .iter()
                    .find(|line| line.name() == Some(name) && line.raw_id() == id)
            });
            // Four distinct required pairs in four slots also excludes duplicates.
            if ordered.iter().all(Option::is_some) {
                for line in ordered.into_iter().flatten() {
                    if line.reset().is_err() {
                        warn!(
                            "RKNPU reset {:?} ({:#x}) failed",
                            line.name(),
                            line.raw_id()
                        );
                        break;
                    }
                }
            }
        }
        Err(Error::Quarantined)
    }

    fn destroy_gem(&self, handle: u32) -> Result<(), Error> {
        let mut gem = self.gem.lock();
        cleanup_gem_if_safe(self.device_state(), || gem.destroy(handle))
    }

    fn prepare_mem_sync(&self, args: &RknpuMemSync) -> Result<GemSyncOp, Error> {
        let gem = self.gem.lock();
        self.ensure_operational()?;
        gem.prepare_sync(args).map_err(|_| Error::InvalidData)
    }

    fn prepare_mem_sync_handle(
        &self,
        handle: u32,
        args: &RknpuMemSync,
    ) -> Result<GemSyncOp, Error> {
        let gem = self.gem.lock();
        self.ensure_operational()?;
        gem.prepare_sync_handle(handle, args)
            .map_err(|_| Error::InvalidData)
    }

    fn mem_sync(&self, args: &mut RknpuMemSync) -> Result<(), Error> {
        let sync_op = self.prepare_mem_sync(args)?;
        sync_op.execute();
        Ok(())
    }

    fn mem_sync_handle(&self, handle: u32, args: &mut RknpuMemSync) -> Result<(), Error> {
        let sync_op = self.prepare_mem_sync_handle(handle, args)?;
        sync_op.execute();
        Ok(())
    }

    fn submit_with_clock(
        &self,
        args: &mut RknpuSubmit,
        tasks: &mut [RknpuTask],
        require_user_submit: bool,
        clock: fn() -> u64,
        on_yield: &mut impl FnMut(),
    ) -> Result<(), Error> {
        self.submit_measured(
            args,
            tasks,
            require_user_submit,
            clock,
            on_yield,
            &mut Admission::default(),
        )
    }

    fn submit_measured(
        &self,
        args: &mut RknpuSubmit,
        tasks: &mut [RknpuTask],
        require_user_submit: bool,
        clock: fn() -> u64,
        on_yield: &mut impl FnMut(),
        metrics: &mut Admission,
    ) -> Result<(), Error> {
        let mut waiter = PollingSubmitWaiter { on_yield };
        self.submit_measured_with_waiter(
            args,
            tasks,
            require_user_submit,
            clock,
            &mut waiter,
            metrics,
        )
    }

    fn submit_measured_with_waiter(
        &self,
        args: &mut RknpuSubmit,
        tasks: &mut [RknpuTask],
        require_user_submit: bool,
        clock: fn() -> u64,
        waiter: &mut impl SubmitWaiter,
        metrics: &mut Admission,
    ) -> Result<(), Error> {
        self.ensure_operational()?;
        if require_user_submit && !self.user_submit_supported {
            return Err(Error::NotSupported);
        }

        let nonblock = (args.flags & RKNPU_JOB_NONBLOCK) != 0;
        let mut lease = self.acquire_measured_with_waiter(
            args.core_mask,
            nonblock,
            args.timeout,
            clock,
            waiter,
            metrics,
        )?;
        let acquired_mask = lease.acquired_mask;
        let mut core_refs = lease.cores_mut();
        let mut clock_fn = clock;

        match submit_with_waiter(
            &self.data,
            acquired_mask,
            &mut core_refs,
            args,
            tasks,
            &mut clock_fn,
            waiter,
            || self.start_guard(),
        ) {
            Ok(()) => {
                drop(core_refs);
                self.telemetry.record_completion(acquired_mask);
                #[cfg(any(target_arch = "aarch64", test))]
                if let Some(execution) = &mut lease.execution {
                    // Commit with final occupancy under the existing drop lock.
                    execution.completed = true;
                }
                Ok(())
            }
            Err(RknpuError::DeviceNotReady) => Err(Error::Quarantined),
            Err(RknpuError::InvalidParameter) => Err(Error::InvalidData),
            Err(err) => {
                metrics.fault = true;
                drop(core_refs);
                if err == RknpuError::Timeout {
                    self.telemetry
                        .timeout_recoveries
                        .fetch_add(1, Ordering::Relaxed);
                }
                warn!("RKNPU submit fault {err:?}, leased mask={acquired_mask:#x}");
                self.recover_fault(&lease)
            }
        }
    }
}

fn cleanup_gem_if_safe<T>(state: DeviceState, cleanup: impl FnOnce() -> T) -> Result<T, Error> {
    state.ensure_operational()?;
    Ok(cleanup())
}

fn detect_rknpu_type(info: &FdtInfo<'_>) -> Result<RknpuType, OnProbeError> {
    info.node
        .as_node()
        .compatibles()
        .find_map(|compatible| match compatible {
            "rockchip,rk3576-rknpu" => Some(RknpuType::Rk3576),
            "rockchip,rk3588-rknpu" => Some(RknpuType::Rk3588),
            _ => None,
        })
        .ok_or_else(|| {
            OnProbeError::other(format!(
                "[{}] has no supported Rockchip NPU compatible",
                info.node.name()
            ))
        })
}

fn probe(probe: ProbeFdt<'_>) -> Result<(), OnProbeError> {
    let (info, plat_dev) = probe.into_parts();
    let rknpu_type = detect_rknpu_type(&info)?;
    #[cfg(target_arch = "aarch64")]
    let mut power = None;
    let resets = match rknpu_type {
        RknpuType::Rk3576 => prepare_rk3576(
            &info,
            #[cfg(target_arch = "aarch64")]
            &mut power,
        )?,
        RknpuType::Rk3588 => {
            prepare_resources(&info)?;
            configure_fixed_clock(&info)?;
            info.reset_lines()?
        }
    };
    if resets.is_empty() {
        return Err(OnProbeError::other("RKNPU node has no reset line"));
    }
    let regs = info.node.regs();

    let config = RknpuConfig { rknpu_type };
    let rknpu_data = RknpuData::new(rknpu_type);
    let expected_cores = supported_core_count(rknpu_data.core_mask);

    let mut binding_irqs: [Option<BindingIrq>; RKNPU_MAX_CORES] = [None, None, None];
    for (core_idx, irq_spec) in rknpu_data.irqs.iter().enumerate().take(RKNPU_MAX_CORES) {
        match binding_irq_from_named_fdt_interrupt(&info.node, irq_spec.name) {
            Ok(irq) => binding_irqs[core_idx] = irq,
            Err(err) => {
                warn!(
                    "RKNPU ({rknpu_type:?}) core {core_idx} IRQ {} unavailable ({err}); falling \
                     back to polling",
                    irq_spec.name
                );
            }
        }
    }

    let mut base_regs = Vec::new();
    let page_size = 0x1000;
    for reg in &regs {
        let start_raw = reg.address as usize;
        let end = start_raw + reg.size.unwrap_or(0x1000) as usize;

        let start = start_raw & !(page_size - 1);
        let offset = start_raw - start;
        let end = (end + page_size - 1) & !(page_size - 1);
        let size = end - start;

        base_regs.push(unsafe { iomap(start, size)?.add(offset) });
    }
    if base_regs.len() < expected_cores {
        return Err(OnProbeError::other(format!(
            "RKNPU ({rknpu_type:?}) expects {expected_cores} MMIO windows, got {}",
            base_regs.len()
        )));
    }

    let dma = axklib::dma::device(dma_api::DmaDeviceInfo::new(
        dma_api::DmaDomainId::Direct,
        crate::binding_resolver::dma_coherency_from_fdt(&info),
        dma_api::DmaConstraints::new(u32::MAX as u64),
    ));
    let reset_controls: Vec<Box<dyn ResetControl>> = resets
        .into_iter()
        .map(|line| Box::new(line) as Box<dyn ResetControl>)
        .collect();

    let mut core = Rknpu::new(&base_regs, config, dma).map_err(|error| {
        OnProbeError::other(format!("failed to initialize {rknpu_type:?} NPU: {error}"))
    })?;
    core.restore_register_state();
    if rknpu_type == RknpuType::Rk3576 {
        let version = core.get_hw_version();
        if version == 0 || version == u32::MAX {
            return Err(OnProbeError::other(format!(
                "unexpected RK3576 NPU version {version:#x}"
            )));
        }
        info!("RK3576 NPU hardware version {version:#x}");
    }
    let runtime = RknpuRuntime::from_rknpu_with_irqs(core, reset_controls, binding_irqs).map_err(
        |error| {
            OnProbeError::other(format!(
                "failed to build {rknpu_type:?} NPU runtime: {error}"
            ))
        },
    )?;
    #[cfg(target_arch = "aarch64")]
    let runtime = {
        let mut runtime = runtime;
        if let Some(control) = power {
            runtime.meter = Some(Arc::clone(&control.meter));
            plat_dev.register(control);
        }
        runtime
    };
    let runtime = Arc::new(runtime);
    #[cfg(target_arch = "aarch64")]
    if let Some(meter) = &runtime.meter {
        runtime.attach_meter(meter);
    }
    for (core_idx, slot) in ACK_CORE_VADDR.iter().enumerate() {
        let addr = if core_idx < expected_cores {
            base_regs[core_idx].as_ptr() as usize
        } else {
            0
        };
        slot.store(addr, Ordering::Release);
    }
    plat_dev.register(RknpuDevice { runtime });
    info!("NPU ({rknpu_type:?}, {expected_cores} cores) registered successfully");
    Ok(())
}

fn prepare_rk3576(
    info: &FdtInfo<'_>,
    #[cfg(target_arch = "aarch64")] power: &mut Option<rock4d::Power>,
) -> Result<Vec<ResetLine>, OnProbeError> {
    // The firmware supplies the boot-on rail. Apply the DT's DSU clock and
    // enable the bus clocks before releasing the power domains and resets.
    info.prepare_resources(
        ResourcePrepareConfig::default()
            .with_assigned_clocks()
            .with_supply(NPU_SUPPLY)
            .without_clock_enable()
            .without_reset_deassert(),
    )?;
    let clocks = info.clock_lines()?;
    for clock in &clocks {
        clock.enable()?;
    }
    let clock = clocks
        .iter()
        .find(|clock| clock.name() == Some(NPU_CLOCK_NAME))
        .ok_or_else(|| OnProbeError::other("RK3576 NPU firmware clock missing"))?;
    let rate = clock.rate()?;
    if rate == 0 {
        return Err(OnProbeError::other("RK3576 NPU clock rate unavailable"));
    }
    for domain in info.power_domain_lines()? {
        domain.power_on()?;
    }
    let resets = info.reset_lines()?;
    for reset in &resets {
        reset.deassert()?;
    }
    info!("RK3576 NPU startup clock: {rate} Hz ({NPU_CLOCK_NAME})");
    #[cfg(target_arch = "aarch64")]
    {
        *power = rock4d::configure_fixed_rate(info.node, clock, rate)?;
    }
    Ok(resets)
}

/// Powers the NPU on before the first register access.
///
/// The OrangePi-5-Plus node declares three NPU power domains, eight clocks, six CRU
/// resets and two regulators in the DT.
fn prepare_resources(info: &FdtInfo<'_>) -> Result<(), OnProbeError> {
    info.prepare_resources(
        ResourcePrepareConfig::default()
            .with_assigned_clocks()
            .with_power_domains()
            .with_optional_clock_providers()
            .with_supply(NPU_SUPPLY)
            .with_supply(RK3588_NPU_MEM_SUPPLY),
    )?;
    Ok(())
}

fn configure_fixed_clock(info: &FdtInfo<'_>) -> Result<(), OnProbeError> {
    // The firmware-owned SCMI clock cannot be retuned without its driver, so keep the
    // rate the firmware set before handoff instead of failing the whole probe.
    let Some(clock) = info.find_optional_clock_line_by_name(NPU_CLOCK_NAME)? else {
        warn!(
            "RK3588 NPU {NPU_CLOCK_NAME} has no rdrive clock provider; keeping the rate \
             configured before handoff"
        );
        return Ok(());
    };
    clock.set_rate(RK3588_NPU_FIXED_RATE_HZ)?;
    let actual_rate = clock.rate()?;
    if actual_rate != RK3588_NPU_FIXED_RATE_HZ {
        return Err(OnProbeError::other(format!(
            "RK3588 NPU clock rate mismatch: requested {} Hz, got {actual_rate} Hz",
            RK3588_NPU_FIXED_RATE_HZ
        )));
    }
    info!("RK3588 NPU fixed clock rate: {actual_rate} Hz");
    Ok(())
}

fn get_runtime() -> Result<Arc<RknpuRuntime>, Error> {
    let dev = rdrive::get_one::<RknpuDevice>().ok_or(Error::NotFound)?;
    let guard = dev.lock().map_err(|_| Error::NotFound)?;
    Ok(guard.runtime.clone())
}

pub fn is_available() -> bool {
    rdrive::get_one::<RknpuDevice>().is_some()
}

// RK3576 CPU nodes use Aff1=1 for the four A72s. Never interpret a
// firmware id as a logical index (the boot CPU can change enumeration).
fn completion_cpu(
    chip: RknpuType,
    core: usize,
    resolve: impl FnOnce(usize) -> Option<usize>,
) -> Option<usize> {
    if chip != RknpuType::Rk3576 || core >= 2 {
        return None;
    }
    resolve(0x100 + core)
}

#[cfg(all(feature = "rk3576-cpufreq", target_arch = "aarch64"))]
pub(crate) fn policy_activity() -> Option<crate::NpuActivity> {
    let runtime = get_runtime().ok()?;
    let cpu = completion_cpu(runtime.rknpu_type, 0, axklib::cpu::resolve_logical_index)?;
    sample_policy_activity(
        &runtime,
        cpu,
        #[cfg(test)]
        || {},
    )
}

#[cfg(any(test, all(feature = "rk3576-cpufreq", target_arch = "aarch64")))]
fn sample_policy_activity(
    runtime: &RknpuRuntime,
    cpu: usize,
    #[cfg(test)] before_sample: impl FnOnce(),
) -> Option<crate::NpuActivity> {
    let epoch = runtime.admission_epoch().ok()?;
    #[cfg(test)]
    before_sample();
    let sample = runtime.meter.as_ref()?.policy_sample(cpu)?;
    // Quarantine publishes the runtime flag before taking the meter lock.
    runtime.ensure_operational().ok()?;
    (sample.epoch == epoch).then_some(sample)
}

/// Preferred online CPU for a fixed NPU SPI. Other SoCs retain platform routing.
pub fn preferred_irq_cpu(core: usize) -> Option<usize> {
    completion_cpu(
        get_runtime().ok()?.rknpu_type,
        core,
        axklib::cpu::resolve_logical_index,
    )
}

/// Returns the discovered per-core FDT interrupt bindings for the registered
/// RKNPU device (`[None; RKNPU_MAX_CORES]` when absent or polling-only).
pub fn binding_irqs() -> [Option<BindingIrq>; RKNPU_MAX_CORES] {
    let Ok(runtime) = get_runtime() else {
        return [None, None, None];
    };
    runtime.binding_irqs.clone()
}

/// Acknowledges and clears pending completion interrupts for `core_idx` in
/// lock-free hard-IRQ context.
///
/// Returns `Some(raw_status)` when hardware asserted `PC_INTERRUPT_STATUS`, or
/// `None` when no interrupt bit is pending (shared-IRQ safe).
pub fn ack_irq_from_isr(core_idx: usize) -> Option<u32> {
    let vaddr = ACK_CORE_VADDR.get(core_idx)?.load(Ordering::Acquire);
    let base = NonNull::new(vaddr as *mut u8)?;
    // SAFETY: `vaddr` is published once at probe from a permanently mapped core
    // MMIO aperture; `RknpuCore::ack_interrupt` performs only volatile MMIO
    // reads/writes with barriers and takes no locks.
    let core = unsafe { RknpuCore::new(base) };
    core.ack_interrupt()
}

/// Registers the OS scheduler bucket waker invoked (outside all driver spin
/// locks) whenever leased cores release, queued waiters exit, quarantine
/// triggers, or power admission state changes.
pub fn register_scheduler_waker(waker: fn(u32)) -> Result<(), Error> {
    let runtime = get_runtime()?;
    runtime.set_sched_waker(SchedWaker::Static(waker));
    Ok(())
}

pub fn telemetry_snapshot() -> Option<TelemetrySnapshot> {
    get_runtime()
        .ok()
        .map(|runtime| runtime.telemetry_snapshot())
}

/// Returns the last published operating point without I2C or SCMI access.
/// Runtime lookup and the activity snapshot take short locks. Unlike the live
/// ioctl, this path does not serialize a new hardware read with transitions.
pub fn cached_opp_snapshot() -> Option<OppSnapshot> {
    #[cfg(any(target_arch = "aarch64", test))]
    {
        get_runtime()
            .ok()
            .and_then(|runtime| runtime.cached_opp_snapshot())
    }
    #[cfg(not(any(target_arch = "aarch64", test)))]
    {
        None
    }
}

/// Reads the live `(hz, uv, read_margin)` operating point in one serialized
/// hardware readback. Callers must serialize against power-control transitions
/// (e.g., `POWER_CONTROL`) to prevent tearing against concurrent governor polls.
pub fn opp_snapshot() -> Result<OppSnapshot, Error> {
    #[cfg(target_arch = "aarch64")]
    {
        let _runtime = get_runtime()?;
        rdrive::get_one::<rock4d::Power>()
            .ok_or(Error::NotSupported)?
            .lock()
            .map_err(|_| Error::NotFound)?
            .snapshot()
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _runtime = get_runtime()?;
        Err(Error::NotSupported)
    }
}

pub fn obj_addr_and_size(handle: u32) -> Result<(usize, usize), Error> {
    with_gem(|gem| gem.get_obj_addr_and_size(handle).ok_or(Error::NotFound))
}

pub fn buffer_info(handle: u32) -> Result<GemBufferInfo, Error> {
    with_gem(|gem| gem.get_buffer_info(handle).ok_or(Error::NotFound))
}

/// A lifetime retainer for the buffer backing `handle`. Holding the returned
/// `Arc` keeps the backing allocation alive independent of the GEM pool, so a
/// mapping can outlive a `MemDestroy` without dangling.
pub fn buffer_retainer(handle: u32) -> Result<Arc<dyn Any + Send + Sync>, Error> {
    with_gem(|gem| gem.buffer_retainer(handle).ok_or(Error::NotFound))
}

/// Returns cache-maintenance hooks for `handle` if its backing memory is
/// cacheable, or `None` when backed by a DMA-coherent import.
pub fn buffer_sync_ops(handle: u32) -> Result<Option<Arc<dyn ImportedSyncOps>>, Error> {
    with_gem(|gem| {
        if gem.get_buffer_info(handle).is_none() {
            return Err(Error::NotFound);
        }
        Ok(gem.buffer_sync_ops(handle))
    })
}

pub fn submit(args: &mut RknpuSubmit, tasks: &mut [RknpuTask]) -> Result<(), Error> {
    let runtime = get_runtime()?;
    runtime.submit_with_clock(
        args,
        tasks,
        true,
        axklib::time::monotonic_nanos,
        &mut || spin_loop(),
    )
}

/// Submit a task snapshot for a producer authorized to issue raw DMA commands.
///
/// # Safety
/// The caller must check raw-I/O authority for the current submitting process
/// and keep its command/data buffers pinned until this synchronous operation
/// returns. The producer is trusted to access physical memory on Direct DMA.
pub unsafe fn submit_rawio(args: &mut RknpuSubmit, tasks: &mut [RknpuTask]) -> Result<(), Error> {
    // SAFETY: caller upholds raw-I/O contract documented above.
    unsafe { submit_rawio_with_yield(args, tasks, &mut || spin_loop()) }
}

/// Submit a task snapshot for raw DMA execution, invoking `on_yield` while waiting
/// on a busy core or long-running hardware completion.
///
/// # Safety
/// Same safety contract as [`submit_rawio`].
pub unsafe fn submit_rawio_with_yield(
    args: &mut RknpuSubmit,
    tasks: &mut [RknpuTask],
    on_yield: &mut impl FnMut(),
) -> Result<(), Error> {
    let runtime = get_runtime()?;
    runtime.submit_with_clock(args, tasks, false, axklib::time::monotonic_nanos, on_yield)
}

/// Submit with per-request admission metrics for the caller's diagnostic snapshot.
///
/// # Safety
/// Same permissions and buffer lifetime requirements as submit_rawio.
pub unsafe fn submit_rawio_measured(
    args: &mut RknpuSubmit,
    tasks: &mut [RknpuTask],
    on_yield: &mut impl FnMut(),
    metrics: &mut Admission,
) -> Result<(), Error> {
    *metrics = Admission::default();
    get_runtime()?.submit_measured(
        args,
        tasks,
        false,
        axklib::time::monotonic_nanos,
        on_yield,
        metrics,
    )
}

/// Submit a task snapshot for raw DMA execution using blocking scheduler and
/// hardware-IRQ completion wait hooks so contending and in-flight streams sleep
/// without CPU spin-waiting.
///
/// # Safety
/// Same permissions and buffer lifetime requirements as [`submit_rawio`].
pub unsafe fn submit_rawio_blocking(
    args: &mut RknpuSubmit,
    tasks: &mut [RknpuTask],
    waiter: &mut impl SubmitWaiter,
    metrics: &mut Admission,
) -> Result<(), Error> {
    *metrics = Admission::default();
    get_runtime()?.submit_measured_with_waiter(
        args,
        tasks,
        false,
        axklib::time::monotonic_nanos,
        waiter,
        metrics,
    )
}

/// Reports whether the current RKNPU instance can safely accept user tasks.
pub fn submit_available() -> Result<bool, Error> {
    let runtime = get_runtime()?;
    runtime.ensure_operational()?;
    Ok(runtime.user_submit_supported)
}

/// Resolve the core mask using the current device state as a later submission.
pub fn normalize_core_mask(requested_mask: u32) -> Result<u32, Error> {
    submit_layout(requested_mask).map(|(core_mask, _)| core_mask)
}

/// Resolve the active cores and descriptor limit from one device lookup.
pub fn submit_layout(requested_mask: u32) -> Result<(u32, usize), Error> {
    let runtime = get_runtime()?;
    runtime.ensure_operational()?;
    let mut sched = runtime.scheduler.lock();
    let busy_mask = sched.busy_mask;
    let core_mask = normalize_core_mask_with_busy(
        runtime.supported_mask,
        requested_mask,
        busy_mask,
        &mut sched.auto_core_cursor,
    )
    .map_err(|_| Error::InvalidData)?;
    Ok((core_mask, runtime.data.max_submit_number as usize))
}

pub fn mem_create(owner: &GemOwner, args: &mut RknpuMemCreate) -> Result<(), Error> {
    let init_sync = with_gem(|gem| {
        gem.create_and_prepare_init_sync(owner, args)
            .map_err(|error| match error {
                RknpuError::OutOfMemory => Error::NoMemory,
                _ => Error::InvalidData,
            })
    })?;
    // Clean the initial zero-fill outside `runtime.gem` lock so a later dirty
    // cache eviction cannot overwrite DMA writes into a PRIME-exported buffer,
    // without holding the GEM spinlock across cache maintenance.
    init_sync.execute();
    Ok(())
}

/// Import an externally-owned, physically-contiguous buffer (resolved from a
/// dma-buf fd) into the GEM pool, returning a handle the rest of the NPU ABI
/// (`MemMap`/`mmap`/submit) resolves like any other. `retainer` keeps the
/// exporter's allocation alive for the handle's lifetime.
pub fn mem_import(
    dma_addr: u64,
    obj_addr: usize,
    size: usize,
    flags: u32,
    retainer: Arc<dyn Any + Send + Sync>,
) -> Result<u32, Error> {
    mem_import_with_sync(dma_addr, obj_addr, size, flags, retainer, None)
}

/// Import an externally-owned, physically-contiguous buffer with optional
/// cache-maintenance hooks for cacheable exporters (`VdpuFrame`, exported NPU
/// GEM, or cached V4L2 buffers).
pub fn mem_import_with_sync(
    dma_addr: u64,
    obj_addr: usize,
    size: usize,
    flags: u32,
    retainer: Arc<dyn Any + Send + Sync>,
    sync_ops: Option<Arc<dyn ImportedSyncOps>>,
) -> Result<u32, Error> {
    with_gem(|gem| Ok(gem.import_with_sync(dma_addr, obj_addr, size, flags, retainer, sync_ops)))
}

pub fn mem_sync(args: &mut RknpuMemSync) -> Result<(), Error> {
    get_runtime()?.mem_sync(args)
}

/// Synchronize CPU/device cache visibility for a known GEM handle without
/// holding the global GEM pool spinlock across cache maintenance.
pub fn mem_sync_handle(handle: u32, args: &mut RknpuMemSync) -> Result<(), Error> {
    get_runtime()?.mem_sync_handle(handle, args)
}

/// Release a GEM handle, freeing an owned allocation or dropping the retainer of
/// an imported buffer. A missing handle is a no-op. If the device is quarantined,
/// this returns [`Error::Quarantined`] and keeps the handle because the device may
/// still be accessing its backing allocation.
pub fn mem_destroy(handle: u32) -> Result<(), Error> {
    get_runtime()?.destroy_gem(handle)
}

pub fn mem_map_offset(handle: u32) -> Result<u64, Error> {
    with_gem(|gem| {
        gem.get_phys_addr_and_size(handle)
            .map(|_| (handle as u64) << 12)
            .ok_or(Error::InvalidData)
    })
}

/// Dispatch an action without bypassing paired frequency and voltage checks.
pub fn action(flags: RknpuAction) -> Result<u32, Error> {
    let runtime = get_runtime()?;
    runtime_action(&runtime, flags)
}

fn runtime_action(runtime: &RknpuRuntime, flags: RknpuAction) -> Result<u32, Error> {
    runtime.ensure_operational()?;
    #[cfg(target_arch = "aarch64")]
    if matches!(flags, RknpuAction::GetFreq | RknpuAction::GetVolt)
        && let Some(control) = rdrive::get_one::<rock4d::Power>()
    {
        let point = control.lock().map_err(|_| Error::NotFound)?.read()?;
        return Ok(if flags == RknpuAction::GetFreq {
            point.hz
        } else {
            point.uv
        });
    }
    // The generic action stub uses zero as a placeholder. Fixed-clock
    // inference remains available, but it cannot provide a measured OPP.
    if matches!(
        flags,
        RknpuAction::GetFreq | RknpuAction::GetVolt | RknpuAction::SetFreq | RknpuAction::SetVolt
    ) {
        return Err(Error::NotSupported);
    }
    run_action(
        runtime.hw_version,
        &runtime.data,
        runtime.iommu_enabled,
        flags,
    )
    .map_err(|_| Error::InvalidData)
}

/// Enable or reconfigure paired voltage and frequency scaling in task context.
/// The authorized caller must start an asynchronous worker that owns the token
/// until it exits. A failed spawn must not leave a runnable task.
#[cfg(target_arch = "aarch64")]
pub fn request_power(
    hz: u32,
    spawn: impl FnOnce(GovernorWorker) -> Result<(), Error>,
) -> Result<u32, Error> {
    rdrive::get_one::<rock4d::Power>()
        .ok_or(Error::NotSupported)?
        .lock()
        .map_err(|_| Error::NotFound)?
        .request(hz, spawn)
}

/// Sample in task context. Stop and drop the worker token on any error.
#[cfg(target_arch = "aarch64")]
pub fn poll_power(worker: &GovernorWorker) -> Result<(), Error> {
    rdrive::get_one::<rock4d::Power>()
        .ok_or(Error::NotFound)?
        .lock()
        .map_err(|_| Error::NotFound)?
        .poll(worker)
}

fn with_gem<F, R>(f: F) -> Result<R, Error>
where
    F: FnOnce(&mut GemPool) -> Result<R, Error>,
{
    let runtime = get_runtime()?;
    let mut gem = runtime.gem.lock();
    runtime.ensure_operational()?;
    f(&mut gem)
}

#[cfg(test)]
mod tests {
    extern crate std;

    use core::{alloc::Layout, num::NonZeroUsize, ptr::NonNull};
    use std::{
        sync::{Arc as StdArc, Barrier},
        thread,
        time::{Duration, Instant},
    };

    use dma_api::{
        DeviceDma, DmaAllocHandle, DmaConstraints, DmaDeviceInfo, DmaDirection, DmaError,
        DmaMapHandle, DmaOp,
    };
    use rockchip_npu::ioctrl::RknpuSubcoreTask;

    use super::*;

    struct NoopDmaOp;

    impl DmaOp for NoopDmaOp {
        fn page_size(&self) -> usize {
            4096
        }

        unsafe fn alloc_contiguous(
            &self,
            _constraints: DmaConstraints,
            _layout: Layout,
        ) -> Option<DmaAllocHandle> {
            None
        }

        unsafe fn dealloc_contiguous(&self, _handle: DmaAllocHandle) {}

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

    static NOOP_DMA_OP: NoopDmaOp = NoopDmaOp;

    fn direct_dma() -> DeviceDma {
        DeviceDma::new(
            DmaDeviceInfo::new(
                dma_api::DmaDomainId::Direct,
                dma_api::DmaCoherency::Coherent,
                DmaConstraints::new(u32::MAX as u64),
            ),
            &NOOP_DMA_OP,
        )
    }

    pub(super) fn test_clock_nanos() -> u64 {
        static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
        let start = START.get_or_init(Instant::now);
        start.elapsed().as_nanos() as u64
    }

    #[repr(align(4096))]
    pub(super) struct MockMmioPage([AtomicU32; 0x10000 / 4]);

    impl MockMmioPage {
        fn new() -> Box<Self> {
            let layout = Layout::new::<Self>();
            // SAFETY: `AtomicU32` is zero-initializable.
            let ptr = unsafe { alloc::alloc::alloc_zeroed(layout) as *mut Self };
            assert!(!ptr.is_null());
            // SAFETY: the allocation above has the exact size and alignment of Self.
            unsafe { Box::from_raw(ptr) }
        }

        fn base_ptr(&self) -> NonNull<u8> {
            NonNull::new(self.0.as_ptr() as *mut u8).unwrap()
        }

        pub(super) fn set_interrupt_status(&self, val: u32) {
            // Offset 0x28 = PC_INTERRUPT_STATUS (word index 10).
            self.0[0x28 / 4].store(val, Ordering::Release);
        }

        fn interrupt_mask(&self) -> u32 {
            // Offset 0x20 = PC_INTERRUPT_MASK (word index 8).
            self.0[0x20 / 4].load(Ordering::Acquire)
        }
    }

    struct MockReset {
        name: &'static str,
        id: u64,
        calls: StdArc<AtomicU64>,
        fail: StdArc<AtomicBool>,
    }

    impl MockReset {
        fn new(
            name: &'static str,
            id: u64,
        ) -> (Box<dyn ResetControl>, StdArc<AtomicU64>, StdArc<AtomicBool>) {
            let calls = StdArc::new(AtomicU64::new(0));
            let fail = StdArc::new(AtomicBool::new(false));
            let ctrl = Box::new(Self {
                name,
                id,
                calls: calls.clone(),
                fail: fail.clone(),
            });
            (ctrl, calls, fail)
        }
    }

    impl ResetControl for MockReset {
        fn name(&self) -> Option<&str> {
            Some(self.name)
        }

        fn raw_id(&self) -> u64 {
            self.id
        }

        fn reset(&self) -> Result<(), Error> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.fail.load(Ordering::SeqCst) {
                Err(Error::Quarantined)
            } else {
                Ok(())
            }
        }
    }

    pub(super) fn build_mock_runtime(
        rknpu_type: RknpuType,
        resets: Vec<Box<dyn ResetControl>>,
    ) -> (StdArc<RknpuRuntime>, Vec<Box<MockMmioPage>>) {
        let core_count = match rknpu_type {
            RknpuType::Rk3576 => 2,
            RknpuType::Rk3588 => 3,
        };
        let pages: Vec<Box<MockMmioPage>> = (0..core_count).map(|_| MockMmioPage::new()).collect();
        let addrs: Vec<NonNull<u8>> = pages.iter().map(|p| p.base_ptr()).collect();
        let npu = Rknpu::new(&addrs, RknpuConfig { rknpu_type }, direct_dma())
            .expect("mock Rknpu construction should succeed");
        let runtime = StdArc::new(
            RknpuRuntime::from_rknpu(npu, resets).expect("mock RknpuRuntime should succeed"),
        );
        (runtime, pages)
    }

    #[test]
    fn completion_affinity_uses_firmware_mapping_and_fails_open() {
        let mapping = |id| match id {
            0x100 => Some(6),
            0x101 => Some(2),
            _ => panic!(),
        };
        assert_eq!(completion_cpu(RknpuType::Rk3576, 0, mapping), Some(6));
        assert_eq!(completion_cpu(RknpuType::Rk3576, 1, mapping), Some(2));
        assert_eq!(completion_cpu(RknpuType::Rk3576, 2, mapping), None);
        assert_eq!(completion_cpu(RknpuType::Rk3576, 1, |_| None), None);
        assert_eq!(completion_cpu(RknpuType::Rk3588, 0, |_| panic!()), None);
    }

    #[test]
    fn fixed_clock_without_power_endpoint_rejects_readbacks_but_admits_work() {
        let (rt, _pages) = build_mock_runtime(RknpuType::Rk3576, Vec::new());
        for action in [RknpuAction::GetFreq, RknpuAction::GetVolt] {
            assert_eq!(runtime_action(&rt, action), Err(Error::NotSupported));
        }
        drop(
            rt.acquire_cores(1, true, 0, test_clock_nanos, &mut || {})
                .unwrap(),
        );
    }

    pub(super) fn single_core_submit(
        core_mask: u32,
        timeout_ms: u32,
        flags: u32,
    ) -> (RknpuSubmit, [RknpuTask; 1]) {
        let args = RknpuSubmit {
            flags,
            timeout: timeout_ms,
            task_number: 1,
            core_mask,
            ..RknpuSubmit::default()
        };
        let tasks = [RknpuTask {
            regcfg_amount: 4,
            regcmd_addr: 0x1000_0000,
            int_mask: 0x3,
            ..Default::default()
        }];
        (args, tasks)
    }

    fn multi_core_submit(
        core_mask: u32,
        timeout_ms: u32,
        flags: u32,
    ) -> (RknpuSubmit, [RknpuTask; 2]) {
        let mut args = RknpuSubmit {
            flags,
            timeout: timeout_ms,
            task_number: 2,
            core_mask,
            ..RknpuSubmit::default()
        };
        args.subcore_task[0] = RknpuSubcoreTask {
            task_start: 0,
            task_number: 1,
        };
        args.subcore_task[1] = RknpuSubcoreTask {
            task_start: 1,
            task_number: 1,
        };
        let tasks = [
            RknpuTask {
                regcfg_amount: 4,
                regcmd_addr: 0x1000_0000,
                int_mask: 0x3,
                ..Default::default()
            },
            RknpuTask {
                regcfg_amount: 4,
                regcmd_addr: 0x2000_0000,
                int_mask: 0x3,
                ..Default::default()
            },
        ];
        (args, tasks)
    }

    #[test]
    fn close_and_retry_cannot_reclaim_import_during_peer_fault() {
        let (rt, _pages) = build_mock_runtime(RknpuType::Rk3576, Vec::new());
        let owner = Arc::new(());
        let handle = rt
            .gem
            .lock()
            .import(0x8000_0000, 0x1000_0000, 4096, 0, owner.clone());
        let peer = rt
            .acquire_cores(2, true, 0, test_clock_nanos, &mut || {})
            .unwrap();
        let fault = rt
            .acquire_cores(1, true, 0, test_clock_nanos, &mut || {})
            .unwrap();
        let fenced = Barrier::new(2);
        let closed = Barrier::new(2);
        let retry = Barrier::new(2);
        thread::scope(|scope| {
            scope.spawn(|| {
                fenced.wait();
                let first = rt.destroy_gem(handle);
                closed.wait();
                retry.wait();
                assert_eq!(first, Err(Error::Quarantined));
                assert_eq!(rt.destroy_gem(handle), Err(Error::Quarantined));
            });
            let result = rt.recover_fault(&fault);
            drop(fault);
            fenced.wait();
            closed.wait();
            drop(peer);
            retry.wait();
            assert_eq!(result, Err(Error::Quarantined));
        });
        assert!(rt.gem.lock().get_buffer_info(handle).is_some());
        assert!(Arc::strong_count(&owner) > 1);
        drop(rt);
        assert_eq!(Arc::strong_count(&owner), 1);
    }

    #[test]
    fn unverified_platform_never_resets_or_reopens() {
        let (line, calls, _) = MockReset::new("srst_a0", 0x1c9);
        let (rt, _pages) = build_mock_runtime(RknpuType::Rk3588, alloc::vec![line]);
        let lease = rt
            .acquire_cores(1, true, 0, test_clock_nanos, &mut || {})
            .unwrap();
        assert_eq!(rt.recover_fault(&lease), Err(Error::Quarantined));
        drop(lease);
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert_eq!(rt.ensure_operational(), Err(Error::Quarantined));
    }

    #[test]
    fn lease_promotion_runs_extra_wake_outside_claim_lock() {
        let (rt, _pages) = build_mock_runtime(RknpuType::Rk3576, Vec::new());
        let weak = Arc::downgrade(&rt);
        let observed = Arc::new(AtomicU32::new(0));
        let copy = observed.clone();
        rt.set_sched_waker(SchedWaker::Dynamic(Arc::new(move |mask| {
            let rt = weak.upgrade().unwrap();
            let sched = rt
                .scheduler
                .try_lock()
                .expect("waker must be outside the claim lock");
            if sched.busy_mask == 1 {
                assert_eq!(sched.reservation_epochs[0], Some(0));
                copy.store(mask, Ordering::Relaxed);
            }
        })));
        let mut sched = rt.scheduler.lock();
        let acquired = rt.try_claim_locked(&mut sched, 1, None, 0).unwrap();
        let lease = rt
            .build_lease(sched, acquired, 2, 0, test_clock_nanos)
            .unwrap();
        assert_eq!(observed.load(Ordering::Relaxed), 2);
        assert_eq!(rt.scheduler.lock().reservation_epochs[0], None);
        drop(lease);
        assert_eq!(rt.scheduler.lock().busy_mask, 0);
    }

    #[test]
    fn inline_submit_storage_maps_high_core_and_full_rk3588_mask() {
        let (rt, pages) = build_mock_runtime(RknpuType::Rk3588, Vec::new());
        for mask in [4, 7] {
            let (mut args, [task]) = single_core_submit(mask, 100, 0);
            let mut tasks = [task; 3];
            if mask == 7 {
                args.task_number = 3;
                for i in 0..3 {
                    args.subcore_task[2 + i].task_start = i as u32;
                    args.subcore_task[2 + i].task_number = 1;
                }
            }
            let mut launched = 0;
            rt.submit_with_clock(&mut args, &mut tasks, false, test_clock_nanos, &mut || {
                for (idx, page) in pages.iter().enumerate() {
                    if page.interrupt_mask() != 0 {
                        launched |= 1u32 << idx;
                        page.set_interrupt_status(1);
                    }
                }
            })
            .unwrap();
            assert_eq!(launched, mask);
            // Mock pages do not implement the hardware write-to-clear effect.
            for page in &pages {
                page.set_interrupt_status(0);
            }
            assert!(
                tasks[..mask.count_ones() as usize]
                    .iter()
                    .all(|task| task.int_status == 3)
            );
        }
        assert_eq!(rt.telemetry_snapshot().per_core_completed, [1, 1, 2]);
    }

    #[test]
    fn disjoint_cores_execute_concurrently_on_rk3576_and_rk3588() {
        for rknpu_type in [RknpuType::Rk3576, RknpuType::Rk3588] {
            let (runtime, pages) = build_mock_runtime(rknpu_type, Vec::new());
            let page0_ptr = &*pages[0] as *const MockMmioPage as usize;
            let page1_ptr = &*pages[1] as *const MockMmioPage as usize;
            let barrier = StdArc::new(Barrier::new(3));

            let rt0 = runtime.clone();
            let b0 = barrier.clone();
            let h0 = thread::spawn(move || {
                let (mut args, mut tasks) = single_core_submit(RKNPU_CORE0_MASK, 1000, 0);
                let mut notified = false;
                rt0.submit_with_clock(&mut args, &mut tasks, false, test_clock_nanos, &mut || {
                    if !notified {
                        notified = true;
                        b0.wait();
                    }
                    thread::yield_now();
                })
            });

            let rt1 = runtime.clone();
            let b1 = barrier.clone();
            let h1 = thread::spawn(move || {
                let (mut args, mut tasks) = single_core_submit(RKNPU_CORE1_MASK, 1000, 0);
                let mut notified = false;
                rt1.submit_with_clock(&mut args, &mut tasks, false, test_clock_nanos, &mut || {
                    if !notified {
                        notified = true;
                        b1.wait();
                    }
                    thread::yield_now();
                })
            });

            // Both threads reach their polling loop simultaneously before either completes.
            barrier.wait();
            unsafe {
                (&*(page0_ptr as *const MockMmioPage)).set_interrupt_status(0x3);
                (&*(page1_ptr as *const MockMmioPage)).set_interrupt_status(0x3);
            }

            assert_eq!(h0.join().unwrap(), Ok(()));
            assert_eq!(h1.join().unwrap(), Ok(()));

            let stats = runtime.telemetry_snapshot();
            assert!(stats.max_concurrent_cores >= 2);
            assert_eq!(stats.busy_rejects, 0);
            assert_eq!(stats.per_core_jobs[0], 1);
            assert_eq!(stats.per_core_jobs[1], 1);
        }
    }

    #[test]
    fn gem_operations_never_return_busy_while_core0_is_running() {
        let (runtime, pages) = build_mock_runtime(RknpuType::Rk3576, Vec::new());
        let page0_ptr = &*pages[0] as *const MockMmioPage as usize;
        let inflight_barrier = StdArc::new(Barrier::new(2));

        let rt_job = runtime.clone();
        let b_job = inflight_barrier.clone();
        let job_thread = thread::spawn(move || {
            let (mut args, mut tasks) = single_core_submit(RKNPU_CORE0_MASK, 1000, 0);
            let mut signalled = false;
            rt_job.submit_with_clock(&mut args, &mut tasks, false, test_clock_nanos, &mut || {
                if !signalled {
                    signalled = true;
                    b_job.wait();
                }
                thread::yield_now();
            })
        });

        inflight_barrier.wait();

        let handle = {
            let mut gem = runtime.gem.lock();
            gem.import(0x8000_0000, 0x1000_0000, 4096, 0, Arc::new(()))
        };
        assert_eq!(
            runtime.gem.lock().get_obj_addr_and_size(handle),
            Some((0x1000_0000, 4096))
        );
        assert!(runtime.gem.lock().get_buffer_info(handle).is_some());
        assert!(runtime.gem.lock().buffer_retainer(handle).is_some());
        assert_eq!(
            run_action(
                runtime.hw_version,
                &runtime.data,
                runtime.iommu_enabled,
                RknpuAction::GetDrvVersion,
            ),
            Ok(908)
        );
        runtime.gem.lock().destroy(handle);

        unsafe {
            (&*(page0_ptr as *const MockMmioPage)).set_interrupt_status(0x3);
        }
        assert_eq!(job_thread.join().unwrap(), Ok(()));
    }

    #[test]
    fn same_core_contention_honors_nonblock_and_blocking_fifo() {
        let (runtime, pages) = build_mock_runtime(RknpuType::Rk3576, Vec::new());
        let page0_ptr = &*pages[0] as *const MockMmioPage as usize;
        let lease0 = runtime
            .acquire_cores(RKNPU_CORE0_MASK, false, 100, test_clock_nanos, &mut || {})
            .expect("initial CORE0 lease must succeed");

        let (mut nb_args, mut nb_tasks) =
            single_core_submit(RKNPU_CORE0_MASK, 100, RKNPU_JOB_NONBLOCK);
        assert_eq!(
            runtime.submit_with_clock(
                &mut nb_args,
                &mut nb_tasks,
                false,
                test_clock_nanos,
                &mut || {}
            ),
            Err(Error::Busy)
        );
        assert_eq!(runtime.telemetry_snapshot().busy_rejects, 1);

        let (mut short_args, mut short_tasks) = single_core_submit(RKNPU_CORE0_MASK, 5, 0);
        assert_eq!(
            runtime.submit_with_clock(
                &mut short_args,
                &mut short_tasks,
                false,
                test_clock_nanos,
                &mut || thread::sleep(Duration::from_millis(2)),
            ),
            Err(Error::TimedOut)
        );
        assert!(runtime.scheduler.lock().waiters.is_empty());

        let rt_waiter = runtime.clone();
        let waiter_handle = thread::spawn(move || {
            let (mut args, mut tasks) = single_core_submit(RKNPU_CORE0_MASK, 1000, 0);
            rt_waiter.submit_with_clock(&mut args, &mut tasks, false, test_clock_nanos, &mut || {
                if unsafe { (&*(page0_ptr as *const MockMmioPage)).interrupt_mask() } != 0 {
                    unsafe {
                        (&*(page0_ptr as *const MockMmioPage)).set_interrupt_status(0x3);
                    }
                }
                thread::yield_now();
            })
        });

        let deadline = Instant::now() + Duration::from_secs(1);
        while runtime.scheduler.lock().waiters.is_empty() {
            assert!(Instant::now() < deadline);
            thread::yield_now();
        }
        drop(lease0);

        assert_eq!(waiter_handle.join().unwrap(), Ok(()));
        assert!(runtime.telemetry_snapshot().wait_contentions >= 1);
    }

    #[test]
    fn mixed_single_and_multicore_requests_are_deadlock_and_starvation_free() {
        let (runtime, pages) = build_mock_runtime(RknpuType::Rk3576, Vec::new());
        let page0_ptr = &*pages[0] as *const MockMmioPage as usize;
        let page1_ptr = &*pages[1] as *const MockMmioPage as usize;

        // Hold CORE0; AUTO must pick idle CORE1 without blocking.
        let lease0 = runtime
            .acquire_cores(RKNPU_CORE0_MASK, false, 100, test_clock_nanos, &mut || {})
            .unwrap();
        let lease_auto = runtime
            .acquire_cores(
                RKNPU_CORE_AUTO_MASK,
                true,
                100,
                test_clock_nanos,
                &mut || {},
            )
            .expect("AUTO must immediately route to idle CORE1");
        assert_eq!(lease_auto.acquired_mask, RKNPU_CORE1_MASK);
        drop(lease_auto);

        // Queue a CORE0|CORE1 waiter while CORE0 is still held.
        let rt_multi = runtime.clone();
        let multi_handle = thread::spawn(move || {
            let (mut args, mut tasks) =
                multi_core_submit(RKNPU_CORE0_MASK | RKNPU_CORE1_MASK, 1000, 0);
            rt_multi.submit_with_clock(&mut args, &mut tasks, false, test_clock_nanos, &mut || {
                let p0 = unsafe { &*(page0_ptr as *const MockMmioPage) };
                let p1 = unsafe { &*(page1_ptr as *const MockMmioPage) };
                if p0.interrupt_mask() != 0 && p1.interrupt_mask() != 0 {
                    p0.set_interrupt_status(0x3);
                    p1.set_interrupt_status(0x3);
                }
                thread::yield_now();
            })
        });

        let deadline = Instant::now() + Duration::from_secs(1);
        while runtime.scheduler.lock().waiters.is_empty() {
            assert!(Instant::now() < deadline);
            thread::yield_now();
        }

        // Late-arriving NONBLOCK CORE1 must not starve the queued CORE0|CORE1 waiter.
        let (mut cut_args, mut cut_tasks) =
            single_core_submit(RKNPU_CORE1_MASK, 100, RKNPU_JOB_NONBLOCK);
        assert_eq!(
            runtime.submit_with_clock(
                &mut cut_args,
                &mut cut_tasks,
                false,
                test_clock_nanos,
                &mut || {},
            ),
            Err(Error::Busy)
        );

        drop(lease0);
        assert_eq!(multi_handle.join().unwrap(), Ok(()));
    }

    #[test]
    fn queued_requests_expire_before_reclaim_at_the_deadline() {
        static NOW: AtomicU64 = AtomicU64::new(0);
        fn clock() -> u64 {
            NOW.load(Ordering::Relaxed)
        }
        let (rt, _pages) = build_mock_runtime(RknpuType::Rk3576, Vec::new());
        // The fast path may acquire a free core with a zero wait budget.
        let mut holder = Some(rt.acquire_cores(1, false, 0, clock, &mut || {}).unwrap());
        let mut zero = Admission::default();
        assert!(matches!(
            rt.acquire_measured(1, false, 0, clock, &mut || panic!(), &mut zero),
            Err(Error::TimedOut)
        ));
        assert!(zero.queue_timeout && zero.queued && zero.wait_ns == 0);
        let mut queued = Admission::default();
        let mut release = || {
            drop(holder.take());
            NOW.store(NANOS_PER_MILLISECOND, Ordering::Relaxed);
        };
        assert!(matches!(
            rt.acquire_measured(1, false, 1, clock, &mut release, &mut queued),
            Err(Error::TimedOut)
        ));
        assert!(queued.queue_timeout && queued.wait_ns == NANOS_PER_MILLISECOND);
        assert!(rt.scheduler.lock().waiters.is_empty());
        assert!(rt.acquire_cores(1, true, 0, clock, &mut || {}).is_ok());
    }

    #[test]
    fn partial_start_then_stuck_clear_retains_dma_through_cleanup() {
        let (runtime, pages) = build_mock_runtime(RknpuType::Rk3576, Vec::new());
        let owner = Arc::new(());
        let handle = runtime
            .gem
            .lock()
            .import(0x8000_0000, 0x1000_0000, 4096, 0, owner.clone());
        pages[1].set_interrupt_status(3);
        let (mut args, mut tasks) = multi_core_submit(3, 5, 0);
        let mut metrics = Admission::default();
        assert_eq!(
            runtime.submit_measured(
                &mut args,
                &mut tasks,
                false,
                test_clock_nanos,
                &mut thread::yield_now,
                &mut metrics
            ),
            Err(Error::Quarantined)
        );
        assert!(metrics.fault && !metrics.queue_timeout);
        assert_ne!(pages[0].interrupt_mask(), 0);
        assert_eq!(pages[1].interrupt_mask(), 0);
        for _ in 0..2 {
            let mut pool = runtime.gem.lock();
            assert_eq!(
                cleanup_gem_if_safe(runtime.device_state(), || pool.destroy(handle)),
                Err(Error::Quarantined)
            );
            assert!(Arc::strong_count(&owner) > 1);
        }
    }

    #[test]
    fn concurrent_hardware_timeouts_fence_both_jobs() {
        std::thread_local! {
            static TIME: core::cell::Cell<u64> = const { core::cell::Cell::new(0) };
        }
        fn clock() -> u64 {
            TIME.with(|t| t.get())
        }
        let (rt, pages) = build_mock_runtime(RknpuType::Rk3576, Vec::new());
        let started = StdArc::new(AtomicU32::new(0));
        let mut workers = Vec::new();
        for mask in [1, 2] {
            let rt = rt.clone();
            let started = started.clone();
            workers.push(thread::spawn(move || {
                let mut hook = || {
                    started.fetch_or(mask, Ordering::SeqCst);
                    let until = Instant::now() + Duration::from_secs(2);
                    while started.load(Ordering::SeqCst) != 3 {
                        assert!(Instant::now() < until);
                        thread::yield_now();
                    }
                    TIME.with(|t| t.set(NANOS_PER_MILLISECOND));
                };
                let (mut args, mut tasks) = single_core_submit(mask, 1, 0);
                assert_eq!(
                    rt.submit_with_clock(&mut args, &mut tasks, false, clock, &mut hook),
                    Err(Error::Quarantined)
                );
            }));
        }
        for worker in workers {
            worker.join().unwrap();
        }
        assert!(pages.iter().take(2).all(|page| page.interrupt_mask() != 0));
        assert_eq!(rt.telemetry_snapshot().timeout_recoveries, 2);
        assert_eq!(rt.telemetry_snapshot().shared_reset_skips, 1);
        assert_eq!(rt.device_state(), DeviceState::Quarantined);
    }

    #[test]
    fn conflicting_waiters_are_granted_in_order() {
        let (runtime, _pages) = build_mock_runtime(RknpuType::Rk3576, Vec::new());
        let first = runtime
            .acquire_cores(1, false, 100, test_clock_nanos, &mut || {})
            .unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let mut workers = Vec::new();
        for index in 0..2 {
            let rt = runtime.clone();
            let tx = tx.clone();
            workers.push(thread::spawn(move || {
                let mut metrics = Admission::default();
                let _lease = rt
                    .acquire_measured(
                        1,
                        false,
                        2000,
                        test_clock_nanos,
                        &mut thread::yield_now,
                        &mut metrics,
                    )
                    .unwrap();
                assert!(metrics.queued);
                tx.send(index).unwrap();
            }));
            let deadline = Instant::now() + Duration::from_secs(1);
            while runtime.scheduler.lock().waiters.len() != index + 1 {
                assert!(Instant::now() < deadline);
                thread::yield_now();
            }
        }
        drop(first);
        for worker in workers {
            worker.join().unwrap();
        }
        assert_eq!(rx.try_iter().collect::<Vec<_>>(), [0, 1]);
    }

    #[test]
    fn simultaneous_faults_cannot_restore_or_reclaim_a_peer() {
        let (r0, calls, _) = MockReset::new("srst_a0", 0x1c9);
        let (runtime, _pages) = build_mock_runtime(RknpuType::Rk3576, alloc::vec![r0]);
        let both = StdArc::new(Barrier::new(2));
        let mut workers = Vec::new();
        for mask in [1, 2] {
            let rt = runtime.clone();
            let barrier = both.clone();
            workers.push(thread::spawn(move || {
                let lease = rt
                    .acquire_cores(mask, true, 0, test_clock_nanos, &mut || {})
                    .unwrap();
                barrier.wait();
                assert_eq!(rt.recover_fault(&lease), Err(Error::Quarantined));
                assert!(matches!(rt.start_guard(), Err(RknpuError::DeviceNotReady)));
            }));
        }
        for worker in workers {
            worker.join().unwrap();
        }
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert_eq!(runtime.device_state(), DeviceState::Quarantined);
    }

    #[test]
    fn incomplete_dual_submit_fences_device_on_unexpected_status() {
        let (runtime, pages) = build_mock_runtime(RknpuType::Rk3576, Vec::new());
        let (mut args, mut tasks) = multi_core_submit(3, 1000, 0);
        let result =
            runtime.submit_with_clock(&mut args, &mut tasks, false, test_clock_nanos, &mut || {
                pages[0].set_interrupt_status(0xc);
            });
        assert_eq!(result, Err(Error::Quarantined));
        assert!(matches!(
            runtime.acquire_cores(2, true, 1, test_clock_nanos, &mut || {}),
            Err(Error::Quarantined)
        ));
    }

    #[test]
    fn zero_completion_mask_does_not_start_either_core() {
        let (runtime, pages) = build_mock_runtime(RknpuType::Rk3576, Vec::new());
        let (mut args, mut tasks) = multi_core_submit(3, 20, 0);
        tasks[1].int_mask = 0;
        assert_eq!(
            runtime.submit_with_clock(&mut args, &mut tasks, false, test_clock_nanos, &mut || {}),
            Err(Error::InvalidData)
        );
        assert_eq!(pages[0].interrupt_mask(), 0);
        assert_eq!(runtime.device_state(), DeviceState::Operational);
    }

    #[test]
    fn rk3576_timeout_reset_isolates_shared_cbuf_while_other_core_active() {
        let (r0, c0, _) = MockReset::new("srst_a0", 0x1c9);
        let (r1, c1, _f1) = MockReset::new("srst_a1", 0x1d0);
        let (rc0, cc0, _fc0) = MockReset::new("srst_a_cbuf", 0x200);
        let (rc1, cc1, _fc1) = MockReset::new("srst_h_cbuf", 0x20c);

        let (runtime, pages) = build_mock_runtime(RknpuType::Rk3576, alloc::vec![r0, r1, rc0, rc1]);

        // The second lease precludes safe reset. Fence without touching either core.
        let lease1 = runtime
            .acquire_cores(RKNPU_CORE1_MASK, false, 100, test_clock_nanos, &mut || {})
            .unwrap();
        let (mut args0, mut tasks0) = single_core_submit(RKNPU_CORE0_MASK, 5, 0);
        assert_eq!(
            runtime.submit_with_clock(
                &mut args0,
                &mut tasks0,
                false,
                test_clock_nanos,
                &mut || thread::sleep(Duration::from_millis(2)),
            ),
            Err(Error::Quarantined)
        );
        assert_eq!(c0.load(Ordering::SeqCst), 0);
        assert_eq!(c1.load(Ordering::SeqCst), 0);
        assert_eq!(cc0.load(Ordering::SeqCst), 0);
        assert_eq!(cc1.load(Ordering::SeqCst), 0);
        assert_eq!(runtime.telemetry_snapshot().shared_reset_skips, 1);
        assert_eq!(runtime.recover_fault(&lease1), Err(Error::Quarantined));
        drop(lease1);
        assert_eq!(runtime.ensure_operational(), Err(Error::Quarantined));
        drop(runtime);
        drop(pages);
    }

    #[test]
    fn rk3576_fault_never_reopens_or_releases_backing() {
        let required = [
            ("srst_a0", 0x1c9),
            ("srst_a1", 0x1d0),
            ("srst_a_cbuf", 0x200),
            ("srst_h_cbuf", 0x20c),
        ];
        // Missing either CBUF, duplicate, wrong ID, unknown, extra, complete and failing reset.
        for case in 0..8 {
            let mut config = required.to_vec();
            match case {
                0 | 1 => {
                    config.remove(3 - case);
                }
                2 => config[3] = config[2],
                3 => config[3].1 = 0x200,
                4 => config[3].0 = "unknown",
                5 => config.push(required[0]),
                _ => config.reverse(),
            }
            let mut lines = Vec::new();
            let mut counts = Vec::new();
            for (name, id) in config {
                let (line, count, fail) = MockReset::new(name, id);
                fail.store(case == 7 && name == "srst_a0", Ordering::SeqCst);
                lines.push(line);
                counts.push(count);
            }
            let (rt, _pages) = build_mock_runtime(RknpuType::Rk3576, lines);
            let owner = Arc::new(());
            let handle = rt
                .gem
                .lock()
                .import(0x8000_0000, 0x1000_0000, 4096, 0, owner.clone());
            std::thread_local! {
                static TIME: core::cell::Cell<u64> = const { core::cell::Cell::new(0) };
            }
            fn now() -> u64 {
                TIME.with(|time| time.get())
            }
            TIME.with(|time| time.set(0));
            let (mut args, mut tasks) = single_core_submit(1, 1, 0);
            let result = rt.submit_with_clock(&mut args, &mut tasks, false, now, &mut || {
                TIME.with(|time| time.set(NANOS_PER_MILLISECOND));
            });
            assert_eq!(result, Err(Error::Quarantined), "case {case}");
            assert_eq!(rt.telemetry_snapshot().timeout_recoveries, 1);
            assert_eq!(rt.scheduler.lock().busy_mask, 0);
            assert!(matches!(
                rt.acquire_cores(2, true, 0, test_clock_nanos, &mut || {}),
                Err(Error::Quarantined)
            ));
            for _ in 0..2 {
                assert_eq!(rt.destroy_gem(handle), Err(Error::Quarantined));
                assert!(Arc::strong_count(&owner) > 1);
            }
            let writes: u64 = counts.iter().map(|c| c.load(Ordering::SeqCst)).sum();
            assert_eq!(
                writes,
                match case {
                    6 => 4,
                    7 => 1,
                    _ => 0,
                },
                "case {case}"
            );
        }
    }

    #[test]
    fn telemetry_records_wait_completion_and_busy_ns() {
        static NOW: AtomicU64 = AtomicU64::new(1_000);
        fn clock() -> u64 {
            NOW.load(Ordering::Relaxed)
        }

        let (rt, pages) = build_mock_runtime(RknpuType::Rk3576, Vec::new());

        // 1. Fast-path single-core submit on CORE0.
        let (mut fast_args, mut fast_tasks) = single_core_submit(RKNPU_CORE0_MASK, 10, 0);
        let mut fast_metrics = Admission::default();
        assert_eq!(
            rt.submit_measured(
                &mut fast_args,
                &mut fast_tasks,
                false,
                clock,
                &mut || {
                    if pages[0].interrupt_mask() != 0 {
                        pages[0].set_interrupt_status(0x3);
                    }
                    NOW.fetch_add(100, Ordering::Relaxed);
                },
                &mut fast_metrics,
            ),
            Ok(())
        );
        let snap1 = rt.telemetry_snapshot();
        assert!(!fast_metrics.queued && fast_metrics.wait_ns == 0);
        assert_eq!(snap1.submit_total, 1);
        assert_eq!(snap1.submit_ok, 1);
        assert_eq!(snap1.wait_contentions, 0);
        assert_eq!(snap1.wait_ns_total, 0);
        assert_eq!(snap1.per_core_jobs, [1, 0, 0]);
        assert_eq!(snap1.per_core_completed, [1, 0, 0]);
        assert_eq!(snap1.per_core_busy_ns, [100, 0, 0]);
        assert_eq!(snap1.max_concurrent_cores, 1);
        assert!(!snap1.quarantined);
        pages[0].set_interrupt_status(0);

        // 2. Hold CORE0 and verify NONBLOCK Busy + queued same-core submit.
        let mut holder = Some(
            rt.acquire_cores(RKNPU_CORE0_MASK, false, 10, clock, &mut || {})
                .unwrap(),
        );
        let (mut nb_args, mut nb_tasks) =
            single_core_submit(RKNPU_CORE0_MASK, 10, RKNPU_JOB_NONBLOCK);
        assert_eq!(
            rt.submit_with_clock(&mut nb_args, &mut nb_tasks, false, clock, &mut || {}),
            Err(Error::Busy)
        );
        let snap_nb = rt.telemetry_snapshot();
        assert_eq!(snap_nb.busy_rejects, 1);
        assert_eq!(snap_nb.wait_contentions, 0);
        assert_eq!(snap_nb.wait_ns_total, 0);
        assert_eq!(snap_nb.submit_total, 2); // fast submit + holder
        assert_eq!(snap_nb.submit_ok, 1);

        let (mut q_args, mut q_tasks) = single_core_submit(RKNPU_CORE0_MASK, 10, 0);
        let mut q_metrics = Admission::default();
        let mut released = false;
        assert_eq!(
            rt.submit_measured(
                &mut q_args,
                &mut q_tasks,
                false,
                clock,
                &mut || {
                    if !released {
                        released = true;
                        NOW.fetch_add(250, Ordering::Relaxed);
                        drop(holder.take());
                    } else {
                        if pages[0].interrupt_mask() != 0 {
                            pages[0].set_interrupt_status(0x3);
                        }
                        NOW.fetch_add(400, Ordering::Relaxed);
                    }
                },
                &mut q_metrics,
            ),
            Ok(())
        );
        let snap2 = rt.telemetry_snapshot();
        assert!(q_metrics.queued && q_metrics.wait_ns == 250);
        assert_eq!(snap2.wait_contentions, 1);
        assert_eq!(snap2.wait_ns_total, 250);
        assert_eq!(snap2.submit_total, 3);
        assert_eq!(snap2.submit_ok, 2);
        assert_eq!(snap2.per_core_jobs, [3, 0, 0]);
        assert_eq!(snap2.per_core_completed, [2, 0, 0]);
        assert_eq!(snap2.per_core_busy_ns, [100 + 250 + 400, 0, 0]);
        pages[0].set_interrupt_status(0);
        pages[1].set_interrupt_status(0);

        // 3. Cross-core parallel leases record max_concurrent_cores == 2 and per-core deltas.
        let lease0 = rt
            .acquire_cores(RKNPU_CORE0_MASK, false, 10, clock, &mut || {})
            .unwrap();
        let lease1 = rt
            .acquire_cores(RKNPU_CORE1_MASK, false, 10, clock, &mut || {})
            .unwrap();
        NOW.fetch_add(300, Ordering::Relaxed);
        drop(lease0);
        NOW.fetch_add(150, Ordering::Relaxed);
        drop(lease1);
        let snap3 = rt.telemetry_snapshot();
        assert_eq!(snap3.max_concurrent_cores, 2);
        assert_eq!(snap3.per_core_busy_ns, [750 + 300, 450, 0]);

        // 4. Multi-core successful submit increments submit_ok by 1 and each participating core by 1.
        let (mut multi_args, mut multi_tasks) =
            multi_core_submit(RKNPU_CORE0_MASK | RKNPU_CORE1_MASK, 10, 0);
        assert_eq!(
            rt.submit_with_clock(&mut multi_args, &mut multi_tasks, false, clock, &mut || {
                if pages[0].interrupt_mask() != 0 {
                    pages[0].set_interrupt_status(0x3);
                }
                if pages[1].interrupt_mask() != 0 {
                    pages[1].set_interrupt_status(0x3);
                }
                NOW.fetch_add(500, Ordering::Relaxed);
            }),
            Ok(())
        );
        let snap4 = rt.telemetry_snapshot();
        assert_eq!(snap4.submit_total, snap3.submit_total + 1);
        assert_eq!(snap4.submit_ok, snap3.submit_ok + 1);
        assert_eq!(
            snap4.per_core_jobs,
            [snap3.per_core_jobs[0] + 1, snap3.per_core_jobs[1] + 1, 0]
        );
        assert_eq!(
            snap4.per_core_completed,
            [
                snap3.per_core_completed[0] + 1,
                snap3.per_core_completed[1] + 1,
                0
            ]
        );
        assert_eq!(
            snap4.per_core_busy_ns,
            [
                snap3.per_core_busy_ns[0] + 500,
                snap3.per_core_busy_ns[1] + 500,
                0
            ]
        );
        assert!(!snap4.quarantined);
    }

    #[test]
    fn telemetry_fault_does_not_increment_completion() {
        static NOW: AtomicU64 = AtomicU64::new(0);
        fn clock() -> u64 {
            NOW.load(Ordering::Relaxed)
        }

        let (rt, pages) = build_mock_runtime(RknpuType::Rk3576, Vec::new());
        // Partial completion: both cores launch, CORE1 finishes while CORE0 times out.
        let mut sent = false;
        let (mut args, mut tasks) = multi_core_submit(RKNPU_CORE0_MASK | RKNPU_CORE1_MASK, 1, 0);
        let res = rt.submit_with_clock(&mut args, &mut tasks, false, clock, &mut || {
            if !sent {
                assert_eq!(
                    [pages[0].interrupt_mask(), pages[1].interrupt_mask()],
                    [3, 3]
                );
                pages[1].set_interrupt_status(0x3);
                sent = true;
            } else {
                NOW.fetch_add(NANOS_PER_MILLISECOND, Ordering::Relaxed);
            }
        });
        assert_eq!(res, Err(Error::Quarantined));
        let snap = rt.telemetry_snapshot();
        assert_eq!(snap.submit_total, 1);
        assert_eq!(snap.per_core_jobs, [1, 1, 0]);
        assert_eq!(snap.submit_ok, 0);
        assert_eq!(snap.per_core_completed, [0, 0, 0]);
        assert_eq!(snap.timeout_recoveries, 1);
        assert!(snap.quarantined);
        let masks = [pages[0].interrupt_mask(), pages[1].interrupt_mask()];
        let status = [tasks[0].int_status, tasks[1].int_status];
        assert_eq!((masks, status), ([3, 3], [0, 3]));
    }

    #[test]
    fn telemetry_queue_timeout_records_wait_without_submit() {
        static NOW: AtomicU64 = AtomicU64::new(5_000);
        fn clock() -> u64 {
            NOW.load(Ordering::Relaxed)
        }

        let (rt, _pages) = build_mock_runtime(RknpuType::Rk3576, Vec::new());
        let _holder = rt
            .acquire_cores(RKNPU_CORE0_MASK, false, 10, clock, &mut || {})
            .unwrap();
        let before = rt.telemetry_snapshot();

        let mut metrics = Admission::default();
        let expected_wait_ns = NANOS_PER_MILLISECOND;
        let res = rt.acquire_measured(
            RKNPU_CORE0_MASK,
            false,
            1,
            clock,
            &mut || {
                NOW.fetch_add(expected_wait_ns, Ordering::Relaxed);
            },
            &mut metrics,
        );
        assert!(matches!(res, Err(Error::TimedOut)));
        assert!(metrics.queued && metrics.queue_timeout && metrics.wait_ns == expected_wait_ns);
        assert!(rt.scheduler.lock().waiters.is_empty());

        let after = rt.telemetry_snapshot();
        assert_eq!(after.wait_contentions - before.wait_contentions, 1);
        assert_eq!(after.wait_ns_total - before.wait_ns_total, expected_wait_ns);
        assert_eq!(after.submit_total - before.submit_total, 0);
        assert_eq!(after.per_core_jobs, before.per_core_jobs);
        assert_eq!(after.submit_ok - before.submit_ok, 0);
        assert_eq!(after.per_core_completed, before.per_core_completed);
        assert!(!after.quarantined);
    }

    #[test]
    fn telemetry_queue_quarantine_records_wait_once_without_submit() {
        static NOW: AtomicU64 = AtomicU64::new(10_000);
        fn clock() -> u64 {
            NOW.load(Ordering::Relaxed)
        }

        let (rt, _pages) = build_mock_runtime(RknpuType::Rk3576, Vec::new());
        let _holder = rt
            .acquire_cores(RKNPU_CORE0_MASK, false, 10, clock, &mut || {})
            .unwrap();
        let before = rt.telemetry_snapshot();

        let mut metrics = Admission::default();
        let expected_wait_ns = 250_000;
        let res = rt.acquire_measured(
            RKNPU_CORE0_MASK,
            false,
            10,
            clock,
            &mut || {
                NOW.fetch_add(expected_wait_ns, Ordering::Relaxed);
                rt.quarantine();
            },
            &mut metrics,
        );
        assert!(matches!(res, Err(Error::Quarantined)));
        assert!(metrics.queued && !metrics.queue_timeout && metrics.wait_ns == expected_wait_ns);
        assert!(rt.scheduler.lock().waiters.is_empty());

        let after = rt.telemetry_snapshot();
        assert_eq!(after.wait_contentions - before.wait_contentions, 1);
        assert_eq!(after.wait_ns_total - before.wait_ns_total, expected_wait_ns);
        assert_eq!(after.submit_total - before.submit_total, 0);
        assert_eq!(after.per_core_jobs, before.per_core_jobs);
        assert_eq!(after.submit_ok - before.submit_ok, 0);
        assert_eq!(after.per_core_completed, before.per_core_completed);
        assert!(after.quarantined);
    }

    #[test]
    fn telemetry_same_core_handoff_does_not_double_count_busy_ns() {
        static NOW: AtomicU64 = AtomicU64::new(0);
        static PAUSE: Barrier = Barrier::new(2);

        NOW.store(0, Ordering::SeqCst);

        fn clock() -> u64 {
            NOW.load(Ordering::SeqCst)
        }

        fn first_clock() -> u64 {
            if clock() == 100 {
                PAUSE.wait();
                PAUSE.wait();
            }
            clock()
        }

        let (rt, _pages) = build_mock_runtime(RknpuType::Rk3576, Vec::new());
        let first_rt = rt.clone();
        let holder = thread::spawn(move || {
            let first = first_rt
                .acquire_cores(RKNPU_CORE0_MASK, true, 10, first_clock, &mut || {
                    panic!("nonblocking first acquire should not yield");
                })
                .unwrap();
            NOW.store(100, Ordering::SeqCst);
            drop(first);
        });

        PAUSE.wait();
        let probe_err = rt
            .acquire_cores(RKNPU_CORE0_MASK, true, 10, clock, &mut || {
                panic!("nonblocking handoff probe should not yield");
            })
            .err();
        PAUSE.wait();
        holder.join().unwrap();
        assert_eq!(probe_err, Some(Error::Busy));

        let second = rt
            .acquire_cores(RKNPU_CORE0_MASK, true, 10, clock, &mut || {
                panic!("nonblocking second acquire should not yield");
            })
            .unwrap();
        NOW.store(200, Ordering::SeqCst);
        drop(second);

        let snap = rt.telemetry_snapshot();
        assert_eq!(snap.per_core_busy_ns, [200, 0, 0]);
        assert_eq!(snap.per_core_jobs, [2, 0, 0]);
        assert_eq!(snap.busy_rejects, 1);
        assert_eq!(snap.max_concurrent_cores, 1);
        assert_eq!(clock(), 200);
    }

    struct SyncTestDmaOp {
        live_bytes: core::sync::atomic::AtomicUsize,
        dealloc_calls: core::sync::atomic::AtomicUsize,
        flush_calls: core::sync::atomic::AtomicUsize,
        invalidate_calls: core::sync::atomic::AtomicUsize,
        on_sync: Option<Box<dyn Fn() + Send + Sync>>,
    }

    impl SyncTestDmaOp {
        fn new(on_sync: Option<Box<dyn Fn() + Send + Sync>>) -> Self {
            Self {
                live_bytes: core::sync::atomic::AtomicUsize::new(0),
                dealloc_calls: core::sync::atomic::AtomicUsize::new(0),
                flush_calls: core::sync::atomic::AtomicUsize::new(0),
                invalidate_calls: core::sync::atomic::AtomicUsize::new(0),
                on_sync,
            }
        }
    }

    impl DmaOp for SyncTestDmaOp {
        fn page_size(&self) -> usize {
            4096
        }

        unsafe fn alloc_contiguous(
            &self,
            _constraints: DmaConstraints,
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

        fn flush(&self, _addr: NonNull<u8>, _size: usize) {
            self.flush_calls.fetch_add(1, Ordering::SeqCst);
            if let Some(hook) = &self.on_sync {
                hook();
            }
        }

        fn invalidate(&self, _addr: NonNull<u8>, _size: usize) {
            self.invalidate_calls.fetch_add(1, Ordering::SeqCst);
            if let Some(hook) = &self.on_sync {
                hook();
            }
        }
    }

    fn build_noncoherent_sync_runtime(
        on_sync: Option<Box<dyn Fn() + Send + Sync>>,
    ) -> (
        StdArc<RknpuRuntime>,
        Vec<Box<MockMmioPage>>,
        &'static SyncTestDmaOp,
    ) {
        let op: &'static SyncTestDmaOp = Box::leak(Box::new(SyncTestDmaOp::new(on_sync)));
        let dma = DeviceDma::new(
            DmaDeviceInfo::new(
                dma_api::DmaDomainId::Direct,
                dma_api::DmaCoherency::NonCoherent,
                DmaConstraints::new(u64::MAX),
            ),
            op,
        );
        let pages: Vec<Box<MockMmioPage>> = (0..2).map(|_| MockMmioPage::new()).collect();
        let addrs: Vec<NonNull<u8>> = pages.iter().map(|p| p.base_ptr()).collect();
        let npu = Rknpu::new(
            &addrs,
            RknpuConfig {
                rknpu_type: RknpuType::Rk3576,
            },
            dma,
        )
        .expect("noncoherent mock Rknpu construction should succeed");
        let rt = StdArc::new(
            RknpuRuntime::from_rknpu(npu, Vec::new())
                .expect("noncoherent mock RknpuRuntime construction should succeed"),
        );
        (rt, pages, op)
    }

    #[test]
    fn mem_sync_runs_concurrent_cache_maintenance_outside_gem_lock() {
        use std::sync::{Condvar, Mutex};

        let gate = StdArc::new((Mutex::new(0usize), Condvar::new()));
        let gate_hook = gate.clone();
        let (rt, _pages, op) = build_noncoherent_sync_runtime(Some(Box::new(move || {
            let (lock, cv) = &*gate_hook;
            let mut entered = lock.lock().unwrap();
            *entered += 1;
            cv.notify_all();
            let (entered, _) = cv
                .wait_timeout_while(entered, Duration::from_secs(2), |count| *count < 2)
                .unwrap();
            assert!(
                *entered >= 2,
                "concurrent MEM_SYNC blocked on GemPool lock (entered={})",
                *entered
            );
        })));

        let owner = GemOwner::default();
        let mut a = RknpuMemCreate {
            size: 4096,
            ..Default::default()
        };
        let mut b = RknpuMemCreate {
            size: 4096,
            ..Default::default()
        };
        rt.gem.lock().create(&owner, &mut a).unwrap();
        rt.gem.lock().create(&owner, &mut b).unwrap();

        let rt1 = rt.clone();
        let t1 = thread::spawn(move || {
            let mut s = RknpuMemSync {
                flags: 1,
                reserved: 0,
                obj_addr: a.obj_addr,
                offset: 0,
                size: 4096,
            };
            rt1.mem_sync_handle(a.handle, &mut s)
        });
        let rt2 = rt.clone();
        let t2 = thread::spawn(move || {
            let mut s = RknpuMemSync {
                flags: 1,
                reserved: 0,
                obj_addr: b.obj_addr,
                offset: 0,
                size: 4096,
            };
            rt2.mem_sync_handle(b.handle, &mut s)
        });
        assert_eq!(t1.join().unwrap(), Ok(()));
        assert_eq!(t2.join().unwrap(), Ok(()));
        assert_eq!(op.flush_calls.load(Ordering::SeqCst), 2);

        *gate.0.lock().unwrap() = 0;
        let rt3 = rt.clone();
        let t3 = thread::spawn(move || {
            let mut s = RknpuMemSync {
                flags: 2,
                reserved: 0,
                obj_addr: a.obj_addr,
                offset: 0,
                size: 4096,
            };
            rt3.mem_sync(&mut s)
        });
        let rt4 = rt.clone();
        let t4 = thread::spawn(move || {
            let mut s = RknpuMemSync {
                flags: 2,
                reserved: 0,
                obj_addr: b.obj_addr,
                offset: 0,
                size: 4096,
            };
            rt4.mem_sync(&mut s)
        });
        assert_eq!(t3.join().unwrap(), Ok(()));
        assert_eq!(t4.join().unwrap(), Ok(()));
        assert_eq!(op.invalidate_calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn mem_destroy_during_inflight_mem_sync_pins_backing_until_sync_finishes() {
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let release_rx = std::sync::Mutex::new(release_rx);
        let (rt, _pages, op) = build_noncoherent_sync_runtime(Some(Box::new(move || {
            let _ = entered_tx.send(());
            release_rx
                .lock()
                .unwrap()
                .recv_timeout(Duration::from_secs(2))
                .expect("test controller must release in-flight sync");
        })));

        let owner = GemOwner::default();
        let mut buf = RknpuMemCreate {
            size: 4096,
            ..Default::default()
        };
        rt.gem.lock().create(&owner, &mut buf).unwrap();
        assert_eq!(op.live_bytes.load(Ordering::SeqCst), 4096);

        let rt_worker = rt.clone();
        let worker = thread::spawn(move || {
            let mut sync = RknpuMemSync {
                flags: 1,
                reserved: 0,
                obj_addr: buf.obj_addr,
                offset: 0,
                size: 4096,
            };
            rt_worker.mem_sync_handle(buf.handle, &mut sync)
        });

        entered_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("worker must enter DmaOp::flush");

        assert!(
            rt.gem.try_lock().is_some(),
            "GemPool spinlock must not be held during cache maintenance"
        );
        assert_eq!(rt.destroy_gem(buf.handle), Ok(()));
        assert!(rt.gem.lock().get_buffer_info(buf.handle).is_none());

        assert_eq!(op.dealloc_calls.load(Ordering::SeqCst), 0);
        assert_eq!(op.live_bytes.load(Ordering::SeqCst), 4096);

        release_tx.send(()).unwrap();
        assert_eq!(worker.join().unwrap(), Ok(()));
        assert_eq!(op.flush_calls.load(Ordering::SeqCst), 1);
        assert_eq!(op.dealloc_calls.load(Ordering::SeqCst), 1);
        assert_eq!(op.live_bytes.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn mem_sync_rejects_quarantined_and_invalid_ranges_without_cache_ops() {
        let (rt, _pages, op) = build_noncoherent_sync_runtime(None);
        let owner = GemOwner::default();
        let mut a = RknpuMemCreate {
            size: 4096,
            ..Default::default()
        };
        let mut b = RknpuMemCreate {
            size: 4096,
            ..Default::default()
        };
        rt.gem.lock().create(&owner, &mut a).unwrap();
        rt.gem.lock().create(&owner, &mut b).unwrap();

        let mut mismatch = RknpuMemSync {
            flags: 3,
            reserved: 0,
            obj_addr: a.obj_addr,
            offset: 0,
            size: 64,
        };
        assert_eq!(
            rt.mem_sync_handle(b.handle, &mut mismatch),
            Err(Error::InvalidData)
        );
        let mut oob = RknpuMemSync {
            flags: 3,
            reserved: 0,
            obj_addr: a.obj_addr,
            offset: 4096,
            size: 1,
        };
        assert_eq!(
            rt.mem_sync_handle(a.handle, &mut oob),
            Err(Error::InvalidData)
        );
        assert_eq!(rt.mem_sync(&mut oob), Err(Error::InvalidData));
        assert_eq!(op.flush_calls.load(Ordering::SeqCst), 0);
        assert_eq!(op.invalidate_calls.load(Ordering::SeqCst), 0);

        rt.quarantine();
        let mut valid = RknpuMemSync {
            flags: 3,
            reserved: 0,
            obj_addr: a.obj_addr,
            offset: 0,
            size: 4096,
        };
        assert_eq!(
            rt.mem_sync_handle(a.handle, &mut valid),
            Err(Error::Quarantined)
        );
        assert_eq!(rt.mem_sync(&mut valid), Err(Error::Quarantined));
        assert_eq!(op.flush_calls.load(Ordering::SeqCst), 0);
        assert_eq!(op.invalidate_calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn quarantine_during_inflight_mem_sync_pins_backing_and_blocks_destroy() {
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let release_rx = std::sync::Mutex::new(release_rx);
        let (rt, _pages, op) = build_noncoherent_sync_runtime(Some(Box::new(move || {
            let _ = entered_tx.send(());
            release_rx
                .lock()
                .unwrap()
                .recv_timeout(Duration::from_secs(2))
                .expect("test controller must release in-flight sync");
        })));

        let owner = GemOwner::default();
        let mut buf = RknpuMemCreate {
            size: 4096,
            ..Default::default()
        };
        rt.gem.lock().create(&owner, &mut buf).unwrap();

        let rt_worker = rt.clone();
        let worker = thread::spawn(move || {
            let mut sync = RknpuMemSync {
                flags: 1,
                reserved: 0,
                obj_addr: buf.obj_addr,
                offset: 0,
                size: 4096,
            };
            rt_worker.mem_sync_handle(buf.handle, &mut sync)
        });

        entered_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("worker must enter DmaOp::flush");
        assert!(rt.gem.try_lock().is_some());

        // Quarantine while sync is already executing outside the GEM lock.
        rt.quarantine();
        assert_eq!(rt.destroy_gem(buf.handle), Err(Error::Quarantined));
        let mut blocked = RknpuMemSync {
            flags: 3,
            reserved: 0,
            obj_addr: buf.obj_addr,
            offset: 0,
            size: 4096,
        };
        assert_eq!(
            rt.mem_sync_handle(buf.handle, &mut blocked),
            Err(Error::Quarantined)
        );
        assert_eq!(rt.mem_sync(&mut blocked), Err(Error::Quarantined));

        release_tx.send(()).unwrap();
        assert_eq!(worker.join().unwrap(), Ok(()));
        // Because quarantine kept the handle in GemPool, dropping GemSyncOp must
        // not deallocate DMA backing while hardware may still reference it.
        assert_eq!(op.flush_calls.load(Ordering::SeqCst), 1);
        assert_eq!(op.invalidate_calls.load(Ordering::SeqCst), 0);
        assert_eq!(op.dealloc_calls.load(Ordering::SeqCst), 0);
        assert_eq!(op.live_bytes.load(Ordering::SeqCst), 4096);
    }

    #[test]
    fn mem_destroy_between_flush_and_invalidate_keeps_backing_alive_for_both_ops() {
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let release_rx = std::sync::Mutex::new(release_rx);
        let call_idx = StdArc::new(core::sync::atomic::AtomicUsize::new(0));
        let call_idx_hook = call_idx.clone();
        let (rt, _pages, op) = build_noncoherent_sync_runtime(Some(Box::new(move || {
            if call_idx_hook.fetch_add(1, Ordering::SeqCst) == 0 {
                let _ = entered_tx.send(());
                release_rx
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(2))
                    .expect("test controller must release flush phase");
            }
        })));

        let owner = GemOwner::default();
        let mut buf = RknpuMemCreate {
            size: 4096,
            ..Default::default()
        };
        rt.gem.lock().create(&owner, &mut buf).unwrap();

        let rt_worker = rt.clone();
        let worker = thread::spawn(move || {
            let mut sync = RknpuMemSync {
                flags: 3, // TO_DEVICE | FROM_DEVICE
                reserved: 0,
                obj_addr: buf.obj_addr,
                offset: 0,
                size: 4096,
            };
            rt_worker.mem_sync_handle(buf.handle, &mut sync)
        });

        entered_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("worker must enter flush before invalidate");
        assert_eq!(rt.destroy_gem(buf.handle), Ok(()));
        assert_eq!(op.dealloc_calls.load(Ordering::SeqCst), 0);
        assert_eq!(op.live_bytes.load(Ordering::SeqCst), 4096);

        release_tx.send(()).unwrap();
        assert_eq!(worker.join().unwrap(), Ok(()));
        assert_eq!(op.flush_calls.load(Ordering::SeqCst), 1);
        assert_eq!(op.invalidate_calls.load(Ordering::SeqCst), 1);
        assert_eq!(op.dealloc_calls.load(Ordering::SeqCst), 1);
        assert_eq!(op.live_bytes.load(Ordering::SeqCst), 0);
    }

    pub(super) struct MockBlockingEnv {
        sched_buckets: [(std::sync::Mutex<u64>, std::sync::Condvar); SCHED_WAIT_BUCKETS],
        sched_wake_counts: [AtomicU64; SCHED_WAIT_BUCKETS],
        irq_cells: [(std::sync::Mutex<u32>, std::sync::Condvar); RKNPU_MAX_CORES],
        irq_enabled: [AtomicBool; RKNPU_MAX_CORES],
        irq_events: [AtomicU64; RKNPU_MAX_CORES],
        sched_wait_calls: AtomicU64,
        irq_wait_calls: AtomicU64,
        fallback_calls: AtomicU64,
    }

    impl MockBlockingEnv {
        pub(super) fn new(irq_enabled: [bool; RKNPU_MAX_CORES]) -> StdArc<Self> {
            StdArc::new(Self {
                sched_buckets: core::array::from_fn(|_| {
                    (std::sync::Mutex::new(0u64), std::sync::Condvar::new())
                }),
                sched_wake_counts: core::array::from_fn(|_| AtomicU64::new(0)),
                irq_cells: core::array::from_fn(|_| {
                    (std::sync::Mutex::new(0u32), std::sync::Condvar::new())
                }),
                irq_enabled: irq_enabled.map(AtomicBool::new),
                irq_events: core::array::from_fn(|_| AtomicU64::new(0)),
                sched_wait_calls: AtomicU64::new(0),
                irq_wait_calls: AtomicU64::new(0),
                fallback_calls: AtomicU64::new(0),
            })
        }

        pub(super) fn install_waker(self: &StdArc<Self>, rt: &RknpuRuntime) {
            let env = self.clone();
            rt.set_sched_waker(SchedWaker::Dynamic(Arc::new(move |bucket_mask| {
                env.wake_buckets(bucket_mask);
            })));
        }

        fn wake_buckets(&self, bucket_mask: u32) {
            for (idx, (mu, cv)) in self.sched_buckets.iter().enumerate() {
                if bucket_mask & (1u32 << idx) != 0 {
                    let mut generation = mu.lock().unwrap();
                    *generation = generation.wrapping_add(1);
                    self.sched_wake_counts[idx].fetch_add(1, Ordering::Relaxed);
                    cv.notify_all();
                }
            }
        }

        fn deliver_irq(&self, core_idx: usize, raw_status: u32) {
            let (mu, cv) = &self.irq_cells[core_idx];
            let mut status = mu.lock().unwrap();
            *status |= raw_status;
            self.irq_events[core_idx].fetch_add(1, Ordering::Relaxed);
            cv.notify_all();
        }

        pub(super) fn waiter(self: &StdArc<Self>) -> MockBlockingWaiter {
            MockBlockingWaiter { env: self.clone() }
        }
    }

    pub(super) struct MockBlockingWaiter {
        env: StdArc<MockBlockingEnv>,
    }

    impl CoreCompletionWaiter for MockBlockingWaiter {
        fn core_irq_enabled(&self, core_idx: usize) -> bool {
            self.env
                .irq_enabled
                .get(core_idx)
                .is_some_and(|enabled| enabled.load(Ordering::Acquire))
        }

        fn before_core_launch(&mut self, core_idx: usize) {
            if let Some((mu, _)) = self.env.irq_cells.get(core_idx) {
                *mu.lock().unwrap() = 0;
            }
        }

        fn take_irq_status(&mut self, core_idx: usize) -> u32 {
            self.env
                .irq_cells
                .get(core_idx)
                .map_or(0, |(mu, _)| core::mem::replace(&mut *mu.lock().unwrap(), 0))
        }

        fn wait_for_cores(
            &mut self,
            inflight_mask: u32,
            deadline: SubmitDeadline,
            _now_ns: u64,
            _wait_iters: u64,
        ) {
            self.env.irq_wait_calls.fetch_add(1, Ordering::Relaxed);
            // Pick first inflight core's condvar or wait in small bounded slices
            // across multiple cores if more than one core is inflight.
            let active: Vec<usize> = (0..RKNPU_MAX_CORES)
                .filter(|&c| inflight_mask & core_mask_for_index(c) != 0)
                .collect();
            if active.is_empty() {
                return;
            }
            let now = test_clock_nanos();
            let remaining_ns = deadline.expires_at_ns().saturating_sub(now);
            if remaining_ns == 0 {
                return;
            }
            if active.len() == 1 {
                let (mu, cv) = &self.env.irq_cells[active[0]];
                let guard = mu.lock().unwrap();
                if *guard == 0 {
                    let _ = cv
                        .wait_timeout(guard, Duration::from_nanos(remaining_ns))
                        .unwrap();
                }
            } else {
                // Multi-core wait: check all active cores, then block briefly on
                // the first active core until any core delivers or deadline hits.
                let slice = Duration::from_nanos(remaining_ns).min(Duration::from_millis(2));
                let (mu, cv) = &self.env.irq_cells[active[0]];
                let guard = mu.lock().unwrap();
                let any_ready = *guard != 0
                    || active[1..]
                        .iter()
                        .any(|&c| *self.env.irq_cells[c].0.lock().unwrap() != 0);
                if !any_ready {
                    let _ = cv.wait_timeout(guard, slice).unwrap();
                }
            }
        }

        fn wait_clear(&mut self, _wait_iters: u64) {
            self.env.fallback_calls.fetch_add(1, Ordering::Relaxed);
            thread::yield_now();
        }
    }

    impl SubmitWaiter for MockBlockingWaiter {
        fn wait_scheduler(
            &mut self,
            bucket: usize,
            deadline_ns: u64,
            _now_ns: u64,
            ready: &dyn Fn() -> bool,
        ) {
            self.env.sched_wait_calls.fetch_add(1, Ordering::Relaxed);
            let (mu, cv) = &self.env.sched_buckets[bucket];
            let mut guard = mu.lock().unwrap();
            loop {
                if ready() {
                    return;
                }
                let now = test_clock_nanos();
                let remaining_ns = deadline_ns.saturating_sub(now);
                if remaining_ns == 0 {
                    return;
                }
                let (next_guard, timeout) = cv
                    .wait_timeout(guard, Duration::from_nanos(remaining_ns))
                    .unwrap();
                guard = next_guard;
                if timeout.timed_out() {
                    return;
                }
            }
        }

        fn wait_scheduler_fallback(&mut self, _spin_iters: u64, _elapsed_ns: u64) {
            self.env.fallback_calls.fetch_add(1, Ordering::Relaxed);
            thread::yield_now();
        }
    }

    #[test]
    fn blocking_multistream_concurrency_eliminates_spin_waiting_and_isolates_core_buckets() {
        let (rt, pages) = build_mock_runtime(RknpuType::Rk3576, Vec::new());
        let env = MockBlockingEnv::new([true, true, false]);
        env.install_waker(&rt);

        let page0_ptr = &*pages[0] as *const MockMmioPage as usize;
        let page1_ptr = &*pages[1] as *const MockMmioPage as usize;
        let stop = StdArc::new(AtomicBool::new(false));

        // Background simulated hardware + ISR thread for both cores: detects
        // launched jobs via `PC_INTERRUPT_MASK != 0`, delays 2 ms, clears mock
        // mask and delivers the completion IRQ via `env.deliver_irq`.
        let isr_stop = stop.clone();
        let isr_env = env.clone();
        let isr_thread = thread::spawn(move || {
            let mut armed_at: [Option<Instant>; 2] = [None, None];
            while !isr_stop.load(Ordering::Acquire) {
                for (core_idx, ptr) in [(0usize, page0_ptr), (1usize, page1_ptr)] {
                    let page = unsafe { &*(ptr as *const MockMmioPage) };
                    if page.interrupt_mask() != 0 {
                        let since = *armed_at[core_idx].get_or_insert_with(Instant::now);
                        if since.elapsed() >= Duration::from_millis(2) {
                            // Clear mock interrupt_mask so next job re-arms cleanly.
                            page.0[0x20 / 4].store(0, Ordering::Release);
                            armed_at[core_idx] = None;
                            isr_env.deliver_irq(core_idx, 0x1);
                        }
                    } else {
                        armed_at[core_idx] = None;
                    }
                }
                thread::sleep(Duration::from_micros(200));
            }
        });

        // Launch 4 concurrent streams (2 pinned to CORE0, 2 pinned to CORE1),
        // 6 frames each = 24 total submits.
        let start_barrier = StdArc::new(Barrier::new(4));
        let mut workers = Vec::new();
        for stream_idx in 0..4usize {
            let rt = rt.clone();
            let env = env.clone();
            let barrier = start_barrier.clone();
            let mask = if stream_idx % 2 == 0 {
                RKNPU_CORE0_MASK
            } else {
                RKNPU_CORE1_MASK
            };
            workers.push(thread::spawn(move || {
                let mut waiter = env.waiter();
                barrier.wait();
                for _ in 0..6 {
                    let (mut args, mut tasks) = single_core_submit(mask, 2000, 0);
                    let mut metrics = Admission::default();
                    let res = rt.submit_measured_with_waiter(
                        &mut args,
                        &mut tasks,
                        false,
                        test_clock_nanos,
                        &mut waiter,
                        &mut metrics,
                    );
                    assert_eq!(res, Ok(()));
                    let int_status = tasks[0].int_status;
                    assert_eq!(int_status, 0x3);
                }
            }));
        }

        for worker in workers {
            worker.join().unwrap();
        }
        stop.store(true, Ordering::Release);
        isr_thread.join().unwrap();

        let snap = rt.telemetry_snapshot();
        assert_eq!(snap.submit_total, 24);
        assert_eq!(snap.submit_ok, 24);
        assert_eq!(snap.per_core_jobs, [12, 12, 0]);
        assert_eq!(snap.per_core_completed, [12, 12, 0]);
        assert_eq!(snap.busy_rejects, 0);
        assert!(snap.max_concurrent_cores >= 2);
        assert!(snap.wait_contentions > 0);
        assert!(snap.wait_ns_total > 0);

        // Verify zero polling fallbacks and strictly event-driven wake counts:
        // 12 releases per core wake only that core's bucket (12 times each),
        // never cross-waking the peer core.
        assert_eq!(env.fallback_calls.load(Ordering::Relaxed), 0);
        assert_eq!(env.irq_events[0].load(Ordering::Relaxed), 12);
        assert_eq!(env.irq_events[1].load(Ordering::Relaxed), 12);
        // Each core had 12 releases (+1 initial install_waker broadcast).
        assert_eq!(env.sched_wake_counts[0].load(Ordering::Relaxed), 13);
        assert_eq!(env.sched_wake_counts[1].load(Ordering::Relaxed), 13);
        assert_eq!(env.sched_wake_counts[2].load(Ordering::Relaxed), 1);
        assert!(
            env.sched_wait_calls.load(Ordering::Relaxed) <= 48,
            "expected event-driven queue sleeps, got {} waits",
            env.sched_wait_calls.load(Ordering::Relaxed)
        );
        assert!(
            env.irq_wait_calls.load(Ordering::Relaxed) <= 48,
            "expected event-driven IRQ sleeps, got {} waits",
            env.irq_wait_calls.load(Ordering::Relaxed)
        );
    }

    #[test]
    fn blocking_head_waiter_timeout_wakes_blocked_core1_waiter_immediately() {
        let (rt, _pages) = build_mock_runtime(RknpuType::Rk3576, Vec::new());
        let env = MockBlockingEnv::new([true, true, false]);
        env.install_waker(&rt);

        // Hold CORE0 while CORE1 stays free.
        let _lease0 = rt
            .acquire_cores(RKNPU_CORE0_MASK, true, 0, test_clock_nanos, &mut || {})
            .unwrap();

        // Head waiter wants CORE0|CORE1 with a short 25 ms timeout.
        let rt_head = rt.clone();
        let env_head = env.clone();
        let head = thread::spawn(move || {
            let mut waiter = env_head.waiter();
            let mut metrics = Admission::default();
            let res = rt_head.acquire_measured_with_waiter(
                RKNPU_CORE0_MASK | RKNPU_CORE1_MASK,
                false,
                25,
                test_clock_nanos,
                &mut waiter,
                &mut metrics,
            );
            assert!(matches!(res, Err(Error::TimedOut)));
            assert!(metrics.queue_timeout);
        });

        let wait_limit = Instant::now() + Duration::from_secs(1);
        while rt.scheduler.lock().waiters.len() != 1 {
            assert!(Instant::now() < wait_limit);
            thread::yield_now();
        }

        // Second waiter wants free CORE1 with a long 5000 ms timeout; it must
        // sleep behind head and wake immediately when head times out and drops.
        let rt_tail = rt.clone();
        let env_tail = env.clone();
        let tail_start = Instant::now();
        let tail = thread::spawn(move || {
            let mut waiter = env_tail.waiter();
            let mut metrics = Admission::default();
            let lease = rt_tail
                .acquire_measured_with_waiter(
                    RKNPU_CORE1_MASK,
                    false,
                    5000,
                    test_clock_nanos,
                    &mut waiter,
                    &mut metrics,
                )
                .expect("CORE1 waiter must wake as soon as head waiter expires");
            assert_eq!(lease.acquired_mask, RKNPU_CORE1_MASK);
            assert!(metrics.queued);
        });

        head.join().unwrap();
        tail.join().unwrap();
        assert!(
            tail_start.elapsed() < Duration::from_millis(500),
            "CORE1 waiter was not woken promptly on head WaiterGuard drop ({:?})",
            tail_start.elapsed()
        );
        assert_eq!(env.fallback_calls.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn blocking_auto_waiter_claim_wakes_blocked_fixed_waiter_on_other_core() {
        let (rt, _pages) = build_mock_runtime(RknpuType::Rk3576, Vec::new());
        let env = MockBlockingEnv::new([true, true, false]);
        env.install_waker(&rt);

        // Hold both cores so AUTO and CORE1 waiters both enqueue in FIFO order.
        let lease0 = rt
            .acquire_cores(RKNPU_CORE0_MASK, true, 0, test_clock_nanos, &mut || {})
            .unwrap();
        let lease1 = rt
            .acquire_cores(RKNPU_CORE1_MASK, true, 0, test_clock_nanos, &mut || {})
            .unwrap();

        // Gate W1 (AUTO) so W2 (CORE1) observes free CORE1 while W1 is still
        // ahead, re-sleeps on bucket 1, and then W1 claims CORE0 (leaving CORE1
        // free). Without W1's claim waking bucket 1, W2 would strand until timeout.
        struct GatedWaiter {
            inner: MockBlockingWaiter,
            release_gate: StdArc<Barrier>,
            gated: bool,
        }
        impl CoreCompletionWaiter for GatedWaiter {
            fn wait_for_cores(
                &mut self,
                inflight_mask: u32,
                deadline: SubmitDeadline,
                now_ns: u64,
                wait_iters: u64,
            ) {
                self.inner
                    .wait_for_cores(inflight_mask, deadline, now_ns, wait_iters);
            }
        }
        impl SubmitWaiter for GatedWaiter {
            fn wait_scheduler(
                &mut self,
                bucket: usize,
                deadline_ns: u64,
                now_ns: u64,
                ready: &dyn Fn() -> bool,
            ) {
                if !self.gated {
                    self.gated = true;
                    self.release_gate.wait();
                }
                self.inner
                    .wait_scheduler(bucket, deadline_ns, now_ns, ready);
            }
        }

        let w1_gate = StdArc::new(Barrier::new(2));
        let w1_done = StdArc::new(Barrier::new(2));
        let rt_auto = rt.clone();
        let env_auto = env.clone();
        let w1_gate_worker = w1_gate.clone();
        let w1_done_worker = w1_done.clone();
        let w_auto = thread::spawn(move || {
            let mut waiter = GatedWaiter {
                inner: env_auto.waiter(),
                release_gate: w1_gate_worker,
                gated: false,
            };
            let mut metrics = Admission::default();
            let lease = rt_auto
                .acquire_measured_with_waiter(
                    RKNPU_CORE_AUTO_MASK,
                    false,
                    5000,
                    test_clock_nanos,
                    &mut waiter,
                    &mut metrics,
                )
                .unwrap();
            assert_eq!(lease.acquired_mask, RKNPU_CORE0_MASK);
            // Keep CORE0 held until W2 proves it acquired CORE1 independently.
            w1_done_worker.wait();
        });

        let wait_limit = Instant::now() + Duration::from_secs(1);
        while rt.scheduler.lock().waiters.len() != 1 {
            assert!(Instant::now() < wait_limit);
            thread::yield_now();
        }

        let rt_c1 = rt.clone();
        let env_c1 = env.clone();
        let w2_done = w1_done.clone();
        let w_c1 = thread::spawn(move || {
            let mut waiter = env_c1.waiter();
            let mut metrics = Admission::default();
            let lease = rt_c1
                .acquire_measured_with_waiter(
                    RKNPU_CORE1_MASK,
                    false,
                    5000,
                    test_clock_nanos,
                    &mut waiter,
                    &mut metrics,
                )
                .expect("CORE1 waiter must wake immediately after AUTO claims CORE0");
            assert_eq!(lease.acquired_mask, RKNPU_CORE1_MASK);
            w2_done.wait();
        });

        while rt.scheduler.lock().waiters.len() != 2 {
            assert!(Instant::now() < wait_limit);
            thread::yield_now();
        }
        // Wait until W2 has entered its first wait_scheduler call.
        while env.sched_wait_calls.load(Ordering::Relaxed) < 1 {
            assert!(Instant::now() < wait_limit);
            thread::yield_now();
        }

        // Release CORE1 first while W1 is still paused before claiming: W2 wakes,
        // sees W1(AUTO) ahead, and goes back to sleep on bucket 1 (2nd wait call).
        drop(lease1);
        while env.sched_wait_calls.load(Ordering::Relaxed) < 2 {
            assert!(Instant::now() < wait_limit);
            thread::yield_now();
        }
        // Give W2 a brief moment to settle in wait_timeout on bucket 1.
        thread::sleep(Duration::from_millis(10));

        // Now free CORE0 (resetting cursor to 0 so AUTO picks CORE0) and unblock W1.
        rt.scheduler.lock().auto_core_cursor = 0;
        let handoff_start = Instant::now();
        drop(lease0);
        w1_gate.wait();

        w_c1.join().unwrap();
        w_auto.join().unwrap();
        assert!(
            handoff_start.elapsed() < Duration::from_millis(500),
            "CORE1 waiter stranded after AUTO claimed CORE0 ({:?})",
            handoff_start.elapsed()
        );
        assert_eq!(env.fallback_calls.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn blocking_quarantine_wakes_sleeping_queue_waiters_immediately() {
        let (rt, _pages) = build_mock_runtime(RknpuType::Rk3576, Vec::new());
        let env = MockBlockingEnv::new([true, true, false]);
        env.install_waker(&rt);

        let _lease0 = rt
            .acquire_cores(RKNPU_CORE0_MASK, true, 0, test_clock_nanos, &mut || {})
            .unwrap();

        let mut waiters = Vec::new();
        for mask in [RKNPU_CORE0_MASK, RKNPU_CORE0_MASK | RKNPU_CORE1_MASK] {
            let rt = rt.clone();
            let env = env.clone();
            waiters.push(thread::spawn(move || {
                let mut waiter = env.waiter();
                let mut metrics = Admission::default();
                let res = rt.acquire_measured_with_waiter(
                    mask,
                    false,
                    5000,
                    test_clock_nanos,
                    &mut waiter,
                    &mut metrics,
                );
                assert!(matches!(res, Err(Error::Quarantined)));
                assert!(metrics.queued && !metrics.queue_timeout);
            }));
        }

        let wait_limit = Instant::now() + Duration::from_secs(1);
        while rt.scheduler.lock().waiters.len() != 2 {
            assert!(Instant::now() < wait_limit);
            thread::yield_now();
        }

        let start = Instant::now();
        rt.quarantine();
        for w in waiters {
            w.join().unwrap();
        }
        assert!(
            start.elapsed() < Duration::from_millis(500),
            "quarantine failed to wake sleeping queue waiters promptly ({:?})",
            start.elapsed()
        );
        assert_eq!(env.fallback_calls.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn blocking_irq_submit_supports_multicore_staggered_irqs_and_timeout_quarantine() {
        let (rt, pages) = build_mock_runtime(RknpuType::Rk3576, Vec::new());
        let env = MockBlockingEnv::new([true, true, false]);
        env.install_waker(&rt);

        let page0_ptr = &*pages[0] as *const MockMmioPage as usize;
        let page1_ptr = &*pages[1] as *const MockMmioPage as usize;

        // 1. Staggered multi-core completion: CORE0 finishes at +5 ms, CORE1 at +15 ms.
        let env_isr = env.clone();
        let isr = thread::spawn(move || {
            let p0 = unsafe { &*(page0_ptr as *const MockMmioPage) };
            let p1 = unsafe { &*(page1_ptr as *const MockMmioPage) };
            let limit = Instant::now() + Duration::from_secs(2);
            while p0.interrupt_mask() == 0 || p1.interrupt_mask() == 0 {
                assert!(Instant::now() < limit);
                thread::yield_now();
            }
            thread::sleep(Duration::from_millis(5));
            env_isr.deliver_irq(0, 0x2);
            thread::sleep(Duration::from_millis(10));
            env_isr.deliver_irq(1, 0x1);
        });

        let (mut multi_args, mut multi_tasks) =
            multi_core_submit(RKNPU_CORE0_MASK | RKNPU_CORE1_MASK, 2000, 0);
        let mut waiter = env.waiter();
        let mut metrics = Admission::default();
        assert_eq!(
            rt.submit_measured_with_waiter(
                &mut multi_args,
                &mut multi_tasks,
                false,
                test_clock_nanos,
                &mut waiter,
                &mut metrics,
            ),
            Ok(())
        );
        isr.join().unwrap();
        let st0 = multi_tasks[0].int_status;
        let st1 = multi_tasks[1].int_status;
        assert_eq!((st0, st1), (0x3, 0x3));
        assert_eq!(rt.telemetry_snapshot().per_core_completed, [1, 1, 0]);

        // 2. Missing IRQ triggers deadline timeout and permanent quarantine.
        let (mut to_args, mut to_tasks) = single_core_submit(RKNPU_CORE0_MASK, 25, 0);
        let mut to_metrics = Admission::default();
        let to_start = Instant::now();
        assert_eq!(
            rt.submit_measured_with_waiter(
                &mut to_args,
                &mut to_tasks,
                false,
                test_clock_nanos,
                &mut waiter,
                &mut to_metrics,
            ),
            Err(Error::Quarantined)
        );
        assert!(to_start.elapsed() >= Duration::from_millis(20));
        assert!(to_start.elapsed() < Duration::from_millis(500));
        assert!(to_metrics.fault && !to_metrics.queue_timeout);
        assert_eq!(rt.telemetry_snapshot().timeout_recoveries, 1);
        assert!(rt.telemetry_snapshot().quarantined);
        assert_eq!(env.fallback_calls.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn ack_irq_from_isr_returns_none_for_invalid_or_unmapped_core() {
        assert_eq!(ack_irq_from_isr(RKNPU_MAX_CORES), None);
        assert_eq!(ack_irq_from_isr(usize::MAX), None);
    }

    #[test]
    fn scheduler_bucket_mapping_covers_fixed_auto_and_multicore_masks() {
        assert_eq!(sched_bucket_for_mask(RKNPU_CORE0_MASK), 0);
        assert_eq!(sched_bucket_for_mask(RKNPU_CORE1_MASK), 1);
        assert_eq!(sched_bucket_for_mask(RKNPU_CORE2_MASK), 2);
        assert_eq!(
            sched_bucket_for_mask(RKNPU_CORE_AUTO_MASK),
            SCHED_BUCKET_MULTI
        );
        assert_eq!(
            sched_bucket_for_mask(RKNPU_CORE0_MASK | RKNPU_CORE1_MASK),
            SCHED_BUCKET_MULTI
        );
        assert_eq!(
            sched_wake_buckets_for_mask(RKNPU_CORE0_MASK),
            (1 << 0) | (1 << SCHED_BUCKET_MULTI)
        );
        assert_eq!(
            sched_wake_buckets_for_mask(RKNPU_CORE1_MASK),
            (1 << 1) | (1 << SCHED_BUCKET_MULTI)
        );
        assert_eq!(
            sched_wake_buckets_for_mask(RKNPU_CORE_AUTO_MASK),
            SCHED_ALL_BUCKETS_MASK
        );
    }

    #[test]
    fn head_probe_release_and_registration_race_retry_admission_once() {
        struct Probe<'a> {
            held: Option<CoreLease<'a>>,
            hit: bool,
            probes: usize,
            parks: usize,
        }
        impl CoreCompletionWaiter for Probe<'_> {
            fn wait_for_cores(&mut self, _: u32, _: SubmitDeadline, _: u64, _: u64) {
                unreachable!()
            }
        }
        impl SubmitWaiter for Probe<'_> {
            fn try_short_handoff(&mut self, _: u64, _: u64, ready: &dyn Fn() -> bool) -> bool {
                self.probes += 1;
                assert!(!ready());
                if self.hit {
                    drop(self.held.take());
                    assert!(ready());
                }
                ready()
            }
            fn wait_scheduler(&mut self, bucket: usize, _: u64, _: u64, ready: &dyn Fn() -> bool) {
                self.parks += 1;
                assert!(self.parks <= 1);
                assert_eq!(bucket, 0);
                drop(self.held.take());
                assert!(ready());
            }
        }
        for hit in [false, true] {
            let (rt, _pages) = build_mock_runtime(RknpuType::Rk3576, Vec::new());
            rt.set_sched_waker(SchedWaker::Static(|_| {}));
            let held = rt
                .acquire_cores(RKNPU_CORE0_MASK, true, 0, || 1, &mut || {})
                .unwrap();
            let mut waiter = Probe {
                held: Some(held),
                hit,
                probes: 0,
                parks: 0,
            };
            let mut metrics = Admission::default();
            let next = rt
                .acquire_measured_with_waiter(
                    RKNPU_CORE0_MASK,
                    false,
                    10,
                    || 2,
                    &mut waiter,
                    &mut metrics,
                )
                .unwrap();
            assert!(metrics.queued);
            assert_eq!((waiter.probes, waiter.parks), (1, usize::from(!hit)));
            assert_eq!(rt.telemetry_snapshot().per_core_busy_ns[0], 0);
            drop(next);
            let sched = rt.scheduler.lock();
            assert!(sched.waiters.is_empty());
            assert_eq!(sched.busy_mask, 0);
        }
    }

    #[test]
    fn release_preempted_after_publish_preserves_probe_progress_and_totals() {
        static STEP: Barrier = Barrier::new(2);
        static NOW: AtomicU64 = AtomicU64::new(0);
        fn clock() -> u64 {
            NOW.load(Ordering::Relaxed)
        }
        struct Head;
        impl CoreCompletionWaiter for Head {
            fn wait_for_cores(&mut self, _: u32, _: SubmitDeadline, _: u64, _: u64) {
                unreachable!()
            }
        }
        impl SubmitWaiter for Head {
            fn try_short_handoff(&mut self, _: u64, _: u64, ready: &dyn Fn() -> bool) -> bool {
                assert!(!ready());
                STEP.wait(); // release the holder
                STEP.wait(); // sequence visible, explicit wake paused
                assert!(ready());
                NOW.store(120, Ordering::Relaxed);
                true
            }
            fn wait_scheduler(&mut self, _: usize, _: u64, _: u64, _: &dyn Fn() -> bool) {
                panic!("published release must be visible to the FIFO head")
            }
        }
        let (rt, _pages) = build_mock_runtime(RknpuType::Rk3576, Vec::new());
        let env = MockBlockingEnv::new([true, true, false]);
        env.install_waker(&rt);
        let wakes = || env.sched_wake_counts[0].load(Ordering::Relaxed);
        let initial = wakes();
        NOW.store(0, Ordering::Relaxed);
        let first_rt = rt.clone();
        let holder = thread::spawn(move || {
            let mut first = first_rt
                .acquire_cores(1, true, 0, clock, &mut || {})
                .unwrap();
            first.after_publish = Some(|| {
                STEP.wait();
                STEP.wait();
            });
            STEP.wait(); // acquired
            STEP.wait(); // head observing the sequence
            NOW.store(100, Ordering::Relaxed);
            drop(first);
        });
        STEP.wait();
        let mut metrics = Admission::default();
        let second = rt
            .acquire_measured_with_waiter(1, false, 10, clock, &mut Head, &mut metrics)
            .unwrap();
        let first_busy = rt.busy_at_core0_publish.load(Ordering::Relaxed);
        NOW.store(320, Ordering::Relaxed);
        drop(second);
        let both_busy = rt.busy_at_core0_publish.load(Ordering::Relaxed);
        let partial = rt.telemetry_snapshot();
        let early_wakes = wakes();
        STEP.wait();
        holder.join().unwrap();
        assert_eq!(metrics.handoff_ns, Some(20));
        assert_eq!((first_busy, both_busy), (100, 300));
        assert_eq!(partial.per_core_busy_ns[0], 300);
        assert_eq!(early_wakes, initial + 1);
        assert_eq!(wakes(), initial + 2);
        let end = rt.telemetry_snapshot();
        assert_eq!(end.per_core_busy_ns, [300, 0, 0]);
        assert_eq!(end.per_core_jobs, [2, 0, 0]);
        assert_eq!(end.wait_contentions, 1);
        let sched = rt.scheduler.lock();
        assert!(sched.waiters.is_empty());
        assert_eq!(sched.busy_mask, 0);
    }

    #[test]
    fn blocking_core_lease_drop_records_busy_ns_before_waking_successor() {
        let (rt, _pages) = build_mock_runtime(RknpuType::Rk3576, Vec::new());
        let observed_busy_in_waker = StdArc::new(AtomicU64::new(u64::MAX));
        let waker_rt = rt.clone();
        let observed_copy = observed_busy_in_waker.clone();
        rt.set_sched_waker(SchedWaker::Dynamic(Arc::new(move |mask| {
            if mask & (1 << 0) != 0 {
                observed_copy.store(
                    waker_rt.telemetry_snapshot().per_core_busy_ns[0],
                    Ordering::Release,
                );
            }
        })));
        observed_busy_in_waker.store(u64::MAX, Ordering::Release);

        static CLOCK: AtomicU64 = AtomicU64::new(100);
        fn fixed_clock() -> u64 {
            CLOCK.load(Ordering::Relaxed)
        }
        CLOCK.store(100, Ordering::Relaxed);
        let lease = rt
            .acquire_cores(RKNPU_CORE0_MASK, true, 0, fixed_clock, &mut || {})
            .unwrap();
        CLOCK.store(350, Ordering::Relaxed);
        drop(lease);

        assert_eq!(
            observed_busy_in_waker.load(Ordering::Acquire),
            250,
            "per_core_busy_ns must be recorded before waking waiting successors"
        );
    }

    #[test]
    fn blocking_mixed_auto_fixed_and_multicore_3core_rk3588_has_zero_fallbacks_and_no_stranding() {
        let (rt, pages) = build_mock_runtime(RknpuType::Rk3588, Vec::new());
        let env = MockBlockingEnv::new([true, true, true]);
        env.install_waker(&rt);

        let page_ptrs = [
            &*pages[0] as *const MockMmioPage as usize,
            &*pages[1] as *const MockMmioPage as usize,
            &*pages[2] as *const MockMmioPage as usize,
        ];
        let stop = StdArc::new(AtomicBool::new(false));
        let isr_stop = stop.clone();
        let isr_env = env.clone();
        let isr_thread = thread::spawn(move || {
            let mut armed_at: [Option<Instant>; 3] = [None, None, None];
            while !isr_stop.load(Ordering::Acquire) {
                for (core_idx, &ptr) in page_ptrs.iter().enumerate() {
                    let page = unsafe { &*(ptr as *const MockMmioPage) };
                    if page.interrupt_mask() != 0 {
                        let since = *armed_at[core_idx].get_or_insert_with(Instant::now);
                        if since.elapsed() >= Duration::from_millis(2) {
                            page.0[0x20 / 4].store(0, Ordering::Release);
                            armed_at[core_idx] = None;
                            isr_env.deliver_irq(core_idx, 0x1);
                        }
                    } else {
                        armed_at[core_idx] = None;
                    }
                }
                thread::sleep(Duration::from_micros(200));
            }
        });

        let masks = [
            RKNPU_CORE0_MASK,
            RKNPU_CORE1_MASK,
            RKNPU_CORE2_MASK,
            RKNPU_CORE_AUTO_MASK,
            RKNPU_CORE_AUTO_MASK,
            RKNPU_CORE0_MASK | RKNPU_CORE1_MASK,
        ];
        let start_barrier = StdArc::new(Barrier::new(masks.len()));
        let mut workers = Vec::new();
        for &mask in &masks {
            let rt = rt.clone();
            let env = env.clone();
            let barrier = start_barrier.clone();
            workers.push(thread::spawn(move || {
                let mut waiter = env.waiter();
                barrier.wait();
                for _ in 0..4 {
                    let (mut args, mut tasks) = if mask == (RKNPU_CORE0_MASK | RKNPU_CORE1_MASK) {
                        let (a, t) = multi_core_submit(mask, 3000, 0);
                        (a, t.to_vec())
                    } else {
                        let (a, t) = single_core_submit(mask, 3000, 0);
                        (a, t.to_vec())
                    };
                    let mut metrics = Admission::default();
                    let res = rt.submit_measured_with_waiter(
                        &mut args,
                        &mut tasks,
                        false,
                        test_clock_nanos,
                        &mut waiter,
                        &mut metrics,
                    );
                    assert_eq!(res, Ok(()), "mask={mask:#x}");
                }
            }));
        }

        for worker in workers {
            worker.join().unwrap();
        }
        stop.store(true, Ordering::Release);
        isr_thread.join().unwrap();

        let snap = rt.telemetry_snapshot();
        assert_eq!(snap.submit_total, 24);
        assert_eq!(snap.submit_ok, 24);
        assert_eq!(snap.per_core_jobs, snap.per_core_completed);
        // 20 single-core jobs + 4 dual-core jobs = 28 total core-job completions.
        assert_eq!(snap.per_core_completed.iter().sum::<u64>(), 28);
        assert!(snap.max_concurrent_cores >= 2);
        assert_eq!(env.fallback_calls.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn blocking_irq_submit_handles_reverse_staggered_multicore_and_partial_irq_fallback() {
        // 1. Reverse staggered completion: CORE1 finishes before CORE0.
        let (rt, pages) = build_mock_runtime(RknpuType::Rk3576, Vec::new());
        let env = MockBlockingEnv::new([true, true, false]);
        env.install_waker(&rt);

        let page0_ptr = &*pages[0] as *const MockMmioPage as usize;
        let page1_ptr = &*pages[1] as *const MockMmioPage as usize;
        let env_isr = env.clone();
        let isr = thread::spawn(move || {
            let p0 = unsafe { &*(page0_ptr as *const MockMmioPage) };
            let p1 = unsafe { &*(page1_ptr as *const MockMmioPage) };
            let limit = Instant::now() + Duration::from_secs(2);
            while p0.interrupt_mask() == 0 || p1.interrupt_mask() == 0 {
                assert!(Instant::now() < limit);
                thread::yield_now();
            }
            thread::sleep(Duration::from_millis(5));
            env_isr.deliver_irq(1, 0x2);
            thread::sleep(Duration::from_millis(10));
            env_isr.deliver_irq(0, 0x1);
        });

        let (mut multi_args, mut multi_tasks) =
            multi_core_submit(RKNPU_CORE0_MASK | RKNPU_CORE1_MASK, 2000, 0);
        let mut waiter = env.waiter();
        let mut metrics = Admission::default();
        assert_eq!(
            rt.submit_measured_with_waiter(
                &mut multi_args,
                &mut multi_tasks,
                false,
                test_clock_nanos,
                &mut waiter,
                &mut metrics,
            ),
            Ok(())
        );
        isr.join().unwrap();
        let st0 = multi_tasks[0].int_status;
        let st1 = multi_tasks[1].int_status;
        assert_eq!((st0, st1), (0x3, 0x3));
        assert_eq!(env.fallback_calls.load(Ordering::Relaxed), 0);

        // 2. Partial IRQ availability: CORE0 uses IRQ, CORE1 polls MMIO status.
        let (rt_partial, pages_partial) = build_mock_runtime(RknpuType::Rk3576, Vec::new());
        let env_partial = MockBlockingEnv::new([true, false, false]);
        env_partial.install_waker(&rt_partial);

        let p0_ptr = &*pages_partial[0] as *const MockMmioPage as usize;
        let p1_ptr = &*pages_partial[1] as *const MockMmioPage as usize;
        let env_partial_isr = env_partial.clone();
        let partial_worker = thread::spawn(move || {
            let p0 = unsafe { &*(p0_ptr as *const MockMmioPage) };
            let p1 = unsafe { &*(p1_ptr as *const MockMmioPage) };
            let limit = Instant::now() + Duration::from_secs(2);
            while p0.interrupt_mask() == 0 || p1.interrupt_mask() == 0 {
                assert!(Instant::now() < limit);
                thread::yield_now();
            }
            thread::sleep(Duration::from_millis(5));
            // Core 0 completes via IRQ delivery; Core 1 completes via raw MMIO status.
            env_partial_isr.deliver_irq(0, 0x1);
            thread::sleep(Duration::from_millis(5));
            p1.set_interrupt_status(0x2);
        });

        let (mut p_args, mut p_tasks) =
            multi_core_submit(RKNPU_CORE0_MASK | RKNPU_CORE1_MASK, 2000, 0);
        let mut p_waiter = env_partial.waiter();
        let mut p_metrics = Admission::default();
        assert_eq!(
            rt_partial.submit_measured_with_waiter(
                &mut p_args,
                &mut p_tasks,
                false,
                test_clock_nanos,
                &mut p_waiter,
                &mut p_metrics,
            ),
            Ok(())
        );
        partial_worker.join().unwrap();
        let pst0 = p_tasks[0].int_status;
        let pst1 = p_tasks[1].int_status;
        assert_eq!((pst0, pst1), (0x3, 0x3));
        assert_eq!(
            rt_partial.telemetry_snapshot().per_core_completed,
            [1, 1, 0]
        );
    }
}
