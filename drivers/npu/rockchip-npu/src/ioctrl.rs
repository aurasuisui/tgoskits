use alloc::vec::Vec;
use core::{
    hint::spin_loop,
    sync::atomic::{AtomicBool, Ordering},
};

use tock_registers::interfaces::Readable;

use crate::{
    JobMode, RKNPU_CORE_AUTO_MASK, RKNPU_CORE0_MASK, RKNPU_CORE1_MASK, RKNPU_CORE2_MASK, Rknpu,
    RknpuError, RknpuTask, SubmitBase, SubmitRef,
    data::RknpuData,
    registers::{PC_INT_DMA_ERR_MASK, RknpuCore, rknpu_fuzz_status},
};

pub const RKNN_NPU_CORE_ALL: u32 = 0xffff;
pub const RKNPU_JOB_NONBLOCK: u32 = 1 << 1;
pub const RKNPU_MAX_CORES: usize = 3;
const RKNPU_SYNC_POLL_LOG_INTERVAL: u64 = 1_000_000;
const NANOS_PER_MILLISECOND: u64 = 1_000_000;
static LOGGED_SUBMIT_CORE_LAYOUT: AtomicBool = AtomicBool::new(false);

/// 子核心任务索引结构体
///
/// 对应 C 结构体 `rknpu_subcore_task`
/// 用于表示子核心任务的起始索引和任务数量
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RknpuSubcoreTask {
    /// 任务起始索引
    pub task_start: u32,
    /// 任务数量
    pub task_number: u32,
}

/// A structure for getting a fake-offset that can be used with mmap.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, bytemuck::AnyBitPattern, bytemuck::NoUninit)]
pub struct RknpuMemMap {
    /// handle of gem object.
    pub handle: u32,
    /// just padding to be 64-bit aligned.
    pub reserved: u32,
    /// a fake-offset of gem object.
    pub offset: u64,
}

/// Arguments for destroying a GEM object (releasing its handle).
///
/// Corresponds to C `struct rknpu_mem_destroy`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, bytemuck::AnyBitPattern, bytemuck::NoUninit)]
pub struct RknpuMemDestroy {
    /// handle of the gem object to destroy.
    pub handle: u32,
    /// just padding to be 64-bit aligned.
    pub reserved: u32,
    /// address of the RKNPU memory object (informational; the handle identifies it).
    pub obj_addr: u64,
}

/// 任务提交结构体
///
/// 对应 C 结构体 `rknpu_submit`
/// 用于向 RKNPU 提交作业任务
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, bytemuck::AnyBitPattern, bytemuck::NoUninit)]
pub struct RknpuSubmit {
    /// 作业提交标志
    pub flags: u32,
    /// Submission timeout in milliseconds, matching Linux rknpu_job_wait.
    pub timeout: u32,
    /// 任务起始索引
    pub task_start: u32,
    /// 任务数量
    pub task_number: u32,
    /// 任务计数器
    pub task_counter: u32,
    /// 提交优先级
    pub priority: i32,
    /// 任务对象地址
    pub task_obj_addr: u64,
    /// IOMMU 域 ID
    pub iommu_domain_id: u32,
    /// 保留字段（64位对齐）
    pub reserved: u32,
    /// 任务基地址
    pub task_base_addr: u64,
    /// 硬件运行时间
    pub hw_elapse_time: i64,
    /// RKNPU 核心掩码
    pub core_mask: u32,
    /// DMA 信号量文件描述符
    pub fence_fd: i32,
    /// 子核心任务数组（固定大小为5）
    pub subcore_task: [RknpuSubcoreTask; 5],
}

/// User-desired buffer creation information structure.
///
/// Fields correspond to the original C layout. Use `#[repr(C)]` so this type
/// can be used across the FFI boundary or when mirroring kernel structs.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, bytemuck::AnyBitPattern, bytemuck::NoUninit)]
pub struct RknpuMemCreate {
    /// The handle of the created GEM object.
    pub handle: u32,
    /// User request for setting memory type or cache attributes.
    pub flags: u32,
    /// User-desired memory allocation size (page-aligned by caller).
    pub size: u64,
    /// Address of RKNPU memory object.
    pub obj_addr: u64,
    /// DMA address that is accessible by the RKNPU.
    pub dma_addr: u64,
    /// User-desired SRAM memory allocation size (page-aligned by caller).
    pub sram_size: u64,
    /// IOMMU domain id.
    pub iommu_domain_id: i32,
    /// Core mask (reserved/padding in original structure).
    pub core_mask: u32,
}

/// For synchronizing DMA buffer
///
/// Fields correspond to the original C layout. Use `#[repr(C)]` so this type
/// can be used across FFI boundaries if needed.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, bytemuck::AnyBitPattern, bytemuck::NoUninit)]
pub struct RknpuMemSync {
    /// User request for setting memory type or cache attributes.
    pub flags: u32,
    /// Reserved for padding.
    pub reserved: u32,
    /// Address of RKNPU memory object.
    pub obj_addr: u64,
    /// Offset in bytes from start address of buffer.
    pub offset: u64,
    /// Size of memory region.
    pub size: u64,
}

#[derive(Debug)]
struct CoreSubmitState {
    core_idx: usize,
    slot_pos: usize,
    task_iter: usize,
    task_end: usize,
    current_start: usize,
    current_number: usize,
    current_int_mask: u32,
    inflight: bool,
}

/// A monotonic deadline shared by all polling phases of one submission.
#[derive(Debug, Clone, Copy)]
pub struct SubmitDeadline {
    expires_at_ns: u64,
}

impl SubmitDeadline {
    fn from_timeout(start_ns: u64, timeout_ms: u32) -> Self {
        Self {
            expires_at_ns: start_ns.saturating_add(u64::from(timeout_ms) * NANOS_PER_MILLISECOND),
        }
    }

    /// Returns the absolute monotonic expiration timestamp in nanoseconds.
    pub const fn expires_at_ns(self) -> u64 {
        self.expires_at_ns
    }

    fn expired(self, now_ns: u64) -> bool {
        now_ns >= self.expires_at_ns
    }

    // Every launch, including a relaunch, shares this absolute budget.
    // The scheduler lock itself may consume the remaining time.
    fn launch_guard<G>(
        self,
        clock: &mut impl FnMut() -> u64,
        gate: &mut impl FnMut() -> Result<G, RknpuError>,
    ) -> Result<G, RknpuError> {
        if self.expired(clock()) {
            return Err(RknpuError::Timeout);
        }
        let permit = gate()?;
        if self.expired(clock()) {
            return Err(RknpuError::Timeout);
        }
        Ok(permit)
    }
}

/// OS-supplied completion and blocking-wait hooks for [`submit_with_waiter`].
///
/// Implementations may either poll MMIO status registers (the default) or
/// receive per-core completion status captured by hard-IRQ handlers while
/// parking the submitting thread on a wait queue.
pub trait CoreCompletionWaiter {
    /// Returns whether completion interrupts on `core_idx` are acknowledged
    /// exclusively by an ISR rather than direct task-context MMIO reads.
    ///
    /// When `true`, task context consumes completion status solely via
    /// [`take_irq_status`](Self::take_irq_status) and never races with the ISR
    /// on `PC_INTERRUPT_STATUS` / `PC_INTERRUPT_CLEAR` while a chunk is active.
    fn core_irq_enabled(&self, _core_idx: usize) -> bool {
        false
    }

    /// True while an ISR may still publish a status read before the
    /// pre-launch hardware clear. Polling backends have no such producer.
    fn irq_ack_in_flight(&self, _core_idx: usize) -> bool {
        false
    }

    /// Invoked immediately before programming and starting a chunk on
    /// `core_idx` (while the core is idle and exclusively leased).
    ///
    /// IRQ-backed implementations clear any stale latched status and drain any
    /// stale pending wakeup for `core_idx` before hardware execution starts.
    fn before_core_launch(&mut self, _core_idx: usize) {}

    /// Consumes masked completion status plus raw DMA errors captured by the ISR.
    fn take_irq_status(&mut self, _core_idx: usize) -> u32 {
        0
    }

    /// Waits until any core in `inflight_mask` signals completion or `deadline`
    /// expires (or spins/yields in polling fallback mode).
    fn wait_for_cores(
        &mut self,
        inflight_mask: u32,
        deadline: SubmitDeadline,
        now_ns: u64,
        wait_iters: u64,
    );

    /// Waits between iterations while clearing stuck pre-launch interrupts.
    fn wait_clear(&mut self, _wait_iters: u64) {
        spin_loop();
    }
}

struct PollingCompletionWaiter<'a, F: FnMut(u64)>(&'a mut F);

impl<F: FnMut(u64)> CoreCompletionWaiter for PollingCompletionWaiter<'_, F> {
    fn wait_for_cores(
        &mut self,
        _inflight_mask: u32,
        _deadline: SubmitDeadline,
        _now_ns: u64,
        wait_iters: u64,
    ) {
        (self.0)(wait_iters);
    }

    fn wait_clear(&mut self, wait_iters: u64) {
        (self.0)(wait_iters);
    }
}

/// Polls an MMIO condition until it becomes ready or the submission expires,
/// invoking `on_wait(wait_iters)` between non-ready iterations.
pub fn poll_until_ready_with<T>(
    deadline: SubmitDeadline,
    clock: &mut impl FnMut() -> u64,
    on_wait: &mut impl FnMut(u64),
    mut poll: impl FnMut() -> Result<Option<T>, RknpuError>,
) -> Result<T, RknpuError> {
    let mut wait_iters: u64 = 0;
    loop {
        if let Some(value) = poll()? {
            return Ok(value);
        }
        if deadline.expired(clock()) {
            return Err(RknpuError::Timeout);
        }
        wait_iters = wait_iters.saturating_add(1);
        on_wait(wait_iters);
    }
}

/// Polls an MMIO condition until it becomes ready or the submission expires.
///
/// The clock is supplied by OS glue so this portable driver core does not depend
/// on a particular runtime timer implementation.
#[cfg(test)]
fn poll_until_ready<T>(
    deadline: SubmitDeadline,
    clock: &mut impl FnMut() -> u64,
    poll: impl FnMut() -> Result<Option<T>, RknpuError>,
) -> Result<T, RknpuError> {
    poll_until_ready_with(deadline, clock, &mut |_| spin_loop(), poll)
}

pub fn core_mask_for_index(core_idx: usize) -> u32 {
    match core_idx {
        0 => RKNPU_CORE0_MASK,
        1 => RKNPU_CORE1_MASK,
        2 => RKNPU_CORE2_MASK,
        _ => 0,
    }
}

pub fn active_core_count(core_mask: u32) -> usize {
    ((core_mask & RKNPU_CORE0_MASK != 0) as usize)
        + ((core_mask & RKNPU_CORE1_MASK != 0) as usize)
        + ((core_mask & RKNPU_CORE2_MASK != 0) as usize)
}

pub fn supported_core_count(supported_mask: u32) -> usize {
    active_core_count(supported_mask)
}

pub fn is_supported_core_mask(core_mask: u32) -> bool {
    match core_mask {
        RKNPU_CORE0_MASK | RKNPU_CORE1_MASK | RKNPU_CORE2_MASK => true,
        mask if mask == RKNPU_CORE0_MASK | RKNPU_CORE1_MASK => true,
        mask if mask == RKNPU_CORE0_MASK | RKNPU_CORE1_MASK | RKNPU_CORE2_MASK => true,
        _ => false,
    }
}

/// Selects a single core mask for `RKNPU_CORE_AUTO_MASK`, preferring idle cores
/// (`busy_mask & mask == 0`) before falling back to round-robin across all
/// supported cores.
pub fn pick_auto_core_mask(
    supported_mask: u32,
    busy_mask: u32,
    cursor: &mut usize,
) -> Result<u32, RknpuError> {
    let mut supported_indices = [0usize; RKNPU_MAX_CORES];
    let mut count = 0usize;
    for core_idx in 0..RKNPU_MAX_CORES {
        let mask = core_mask_for_index(core_idx);
        if supported_mask & mask != 0 {
            supported_indices[count] = core_idx;
            count += 1;
        }
    }
    if count == 0 {
        return Err(RknpuError::InvalidParameter);
    }

    let base_pos = *cursor % count;
    for offset in 0..count {
        let pos = (base_pos + offset) % count;
        let mask = core_mask_for_index(supported_indices[pos]);
        if busy_mask & mask == 0 {
            *cursor = (pos + 1) % count;
            return Ok(mask);
        }
    }

    let mask = core_mask_for_index(supported_indices[base_pos]);
    *cursor = (base_pos + 1) % count;
    Ok(mask)
}

/// Normalizes and validates a requested core mask against `supported_mask` and
/// the currently active `busy_mask`.
pub fn normalize_core_mask_with_busy(
    supported_mask: u32,
    requested_mask: u32,
    busy_mask: u32,
    cursor: &mut usize,
) -> Result<u32, RknpuError> {
    let core_mask = match requested_mask {
        RKNPU_CORE_AUTO_MASK => pick_auto_core_mask(supported_mask, busy_mask, cursor),
        RKNN_NPU_CORE_ALL => Ok(supported_mask),
        mask if (mask & !supported_mask) != 0 => Err(RknpuError::InvalidParameter),
        mask => Ok(mask),
    }?;
    if !is_supported_core_mask(core_mask) || (core_mask & !supported_mask) != 0 {
        warn!(
            "rknpu submit: invalid core_mask={:#x}, supported_mask={:#x}",
            requested_mask, supported_mask
        );
        return Err(RknpuError::InvalidParameter);
    }
    Ok(core_mask)
}

fn subcore_task_index(use_core_num: usize, core_idx: usize) -> usize {
    if use_core_num == 3 {
        core_idx + 2
    } else {
        core_idx
    }
}

impl Rknpu {
    /// Submits an RKNPU job and bounds all synchronous polling by `args.timeout`.
    ///
    /// `clock` must return monotonically nondecreasing nanoseconds. The timeout
    /// encoded in [`RknpuSubmit`] is measured in milliseconds by the RKNPU ABI.
    pub fn submit_ioctrl(
        &mut self,
        args: &mut RknpuSubmit,
        tasks: &mut [RknpuTask],
        clock: &mut impl FnMut() -> u64,
    ) -> Result<(), RknpuError> {
        if !self.user_submit_supported() {
            return Err(RknpuError::IommuError);
        }
        self.submit_validated_tasks(args, tasks, clock)
    }

    /// Submit commands from a caller authorized for raw DMA access.
    ///
    /// # Safety
    ///
    /// The caller must authorize the command producer to access physical memory
    /// (for example CAP_SYS_RAWIO). On a direct domain, command-stream addresses
    /// are not confined by an IOMMU. All referenced allocations must remain
    /// alive until completion or successful recovery. This does not enable the
    /// ordinary unprivileged submit path or claim IOMMU isolation.
    pub unsafe fn submit_rawio(
        &mut self,
        args: &mut RknpuSubmit,
        tasks: &mut [RknpuTask],
        clock: &mut impl FnMut() -> u64,
    ) -> Result<(), RknpuError> {
        self.submit_validated_tasks(args, tasks, clock)
    }

    fn submit_validated_tasks(
        &mut self,
        args: &mut RknpuSubmit,
        tasks: &mut [RknpuTask],
        clock: &mut impl FnMut() -> u64,
    ) -> Result<(), RknpuError> {
        let core_mask = self.normalize_core_mask(args.core_mask)?;
        let mut core_refs: Vec<(usize, &mut RknpuCore)> = self
            .base
            .iter_mut()
            .enumerate()
            .filter(|(core_idx, _)| core_mask & core_mask_for_index(*core_idx) != 0)
            .collect();
        submit_on_cores(
            &self.data,
            core_mask,
            &mut core_refs,
            args,
            tasks,
            clock,
            &mut |_| spin_loop(),
        )
    }

    /// Normalizes and validates the core mask before a submission is read.
    ///
    /// Callers that need to inspect the per-core task layout must use the
    /// returned mask, because automatic and all-core masks are resolved here.
    pub fn normalize_core_mask(&mut self, requested_mask: u32) -> Result<u32, RknpuError> {
        normalize_core_mask_with_busy(
            self.data.core_mask,
            requested_mask,
            0,
            &mut self.auto_core_cursor,
        )
    }
}

/// Submits and waits for tasks on an explicit set of `(core_idx, &mut RknpuCore)`
/// handles without borrowing `GemPool` or unrelated cores.
pub fn submit_on_cores(
    data: &RknpuData,
    core_mask: u32,
    cores: &mut [(usize, &mut RknpuCore)],
    args: &mut RknpuSubmit,
    tasks: &mut [RknpuTask],
    clock: &mut impl FnMut() -> u64,
    on_wait: &mut impl FnMut(u64),
) -> Result<(), RknpuError> {
    submit_with_gate(
        data,
        core_mask,
        cores,
        args,
        tasks,
        clock,
        (on_wait, || Ok(())),
    )
}

/// As in `submit_on_cores`, with a short-lived admission guard for each MMIO
/// launch. The guard is never held while polling, yielding or recovering.
pub fn submit_with_gate<G>(
    data: &RknpuData,
    core_mask: u32,
    cores: &mut [(usize, &mut RknpuCore)],
    args: &mut RknpuSubmit,
    tasks: &mut [RknpuTask],
    clock: &mut impl FnMut() -> u64,
    (on_wait, gate): (&mut impl FnMut(u64), impl FnMut() -> Result<G, RknpuError>),
) -> Result<(), RknpuError> {
    let mut waiter = PollingCompletionWaiter(on_wait);
    submit_with_waiter(
        data,
        core_mask,
        cores,
        args,
        tasks,
        clock,
        (&mut waiter, gate),
    )
}

/// Submits and waits for tasks on an explicit set of leased cores using
/// [`CoreCompletionWaiter`] for per-core IRQ status handoff and blocking waits.
///
/// The admission guard returned by `gate` is held only across each individual
/// MMIO launch (`submit_pc`), never while waiting, sleeping, or recovering.
pub fn submit_with_waiter<G>(
    data: &RknpuData,
    core_mask: u32,
    cores: &mut [(usize, &mut RknpuCore)],
    args: &mut RknpuSubmit,
    tasks: &mut [RknpuTask],
    clock: &mut impl FnMut() -> u64,
    (waiter, gate): (
        &mut impl CoreCompletionWaiter,
        impl FnMut() -> Result<G, RknpuError>,
    ),
) -> Result<(), RknpuError> {
    submit_with_launch_tracking(
        data,
        core_mask,
        cores,
        args,
        tasks,
        clock,
        (waiter, gate, &mut false),
    )
}

/// Like [`submit_with_waiter`], reporting whether any core has started DMA.
/// A timeout before the first launch does not require hardware recovery.
pub fn submit_with_launch_tracking<G>(
    data: &RknpuData,
    core_mask: u32,
    cores: &mut [(usize, &mut RknpuCore)],
    args: &mut RknpuSubmit,
    tasks: &mut [RknpuTask],
    clock: &mut impl FnMut() -> u64,
    (waiter, mut gate, launched): (
        &mut impl CoreCompletionWaiter,
        impl FnMut() -> Result<G, RknpuError>,
        &mut bool,
    ),
) -> Result<(), RknpuError> {
    *launched = false;
    if args.flags & RKNPU_JOB_NONBLOCK != 0 {
        debug!("Nonblock task");
    }

    if !is_supported_core_mask(core_mask) || (core_mask & !data.core_mask) != 0 {
        warn!(
            "rknpu submit: invalid core_mask={:#x}, supported_mask={:#x}",
            core_mask, data.core_mask
        );
        return Err(RknpuError::InvalidParameter);
    }

    let use_core_num = active_core_count(core_mask);
    let mut states = Vec::new();
    for core_idx in 0..RKNPU_MAX_CORES {
        if core_mask & core_mask_for_index(core_idx) == 0 {
            continue;
        }
        let Some(slot_pos) = cores.iter().position(|(idx, _)| *idx == core_idx) else {
            warn!(
                "rknpu submit: core {} requested by mask {:#x}, but missing from supplied core \
                 slots",
                core_idx, core_mask
            );
            return Err(RknpuError::InvalidParameter);
        };
        let subcore_idx = subcore_task_index(use_core_num, core_idx);
        let subcore = args
            .subcore_task
            .get(subcore_idx)
            .ok_or(RknpuError::InvalidParameter)?;
        let (task_start, task_number) = if subcore.task_number != 0 {
            (subcore.task_start, subcore.task_number)
        } else if use_core_num == 1 && args.task_number != 0 {
            (args.task_start, args.task_number)
        } else {
            warn!(
                "rknpu submit: core {} requested by mask {:#x}, but subcore_task[{}] is empty",
                core_idx, core_mask, subcore_idx
            );
            return Err(RknpuError::InvalidParameter);
        };
        let task_start = usize::try_from(task_start).map_err(|_| RknpuError::InvalidParameter)?;
        let task_number = usize::try_from(task_number).map_err(|_| RknpuError::InvalidParameter)?;
        let task_end = task_start
            .checked_add(task_number)
            .ok_or(RknpuError::InvalidParameter)?;
        states.push(CoreSubmitState {
            core_idx,
            slot_pos,
            task_iter: task_start,
            task_end,
            current_start: 0,
            current_number: 0,
            current_int_mask: 0,
            inflight: false,
        });
    }

    if states.is_empty() {
        warn!(
            "rknpu submit: no active cores for core_mask={:#x}",
            args.core_mask
        );
        return Err(RknpuError::InvalidParameter);
    }

    let required_tasks = states
        .iter()
        .map(|state| state.task_end)
        .max()
        .ok_or(RknpuError::InvalidParameter)?;
    if required_tasks > tasks.len() {
        warn!(
            "rknpu submit: task array too short: need {}, got {}",
            required_tasks,
            tasks.len()
        );
        return Err(RknpuError::InvalidParameter);
    }

    // Check every chunk before launching the first one. A zero completion
    // mask would make an idle status indistinguishable from completion.
    let limit = data.max_submit_number as usize;
    if limit == 0
        || states.iter().any(|state| {
            tasks[state.task_iter..state.task_end]
                .chunks(limit)
                .any(|chunk| chunk.last().is_none_or(|task| task.int_mask == 0))
        })
    {
        return Err(RknpuError::InvalidParameter);
    }

    if !LOGGED_SUBMIT_CORE_LAYOUT.swap(true, Ordering::Relaxed) {
        warn!(
            "rknpu submit: core_mask={:#x} active_cores={} subcore_layout={:?}",
            core_mask, use_core_num, states
        );
    }

    let start_ns = clock();
    let deadline = SubmitDeadline::from_timeout(start_ns, args.timeout);
    for state in states.iter_mut() {
        clear_pending_interrupts_on_core(
            cores[state.slot_pos].1,
            state.core_idx,
            deadline,
            clock,
            &mut |iters| waiter.wait_clear(iters),
        )?;
        // A zero MMIO status may mean an old ISR has already acknowledged
        // the interrupt but has not yet latched it. Drain that producer
        // before resetting the latch for this lease.
        let mut drain_iters = 0u64;
        while waiter.irq_ack_in_flight(state.core_idx) {
            if deadline.expired(clock()) {
                return Err(RknpuError::Timeout);
            }
            drain_iters = drain_iters.saturating_add(1);
            waiter.wait_clear(drain_iters);
        }
        submit_next_chunk_on_core(
            cores[state.slot_pos].1,
            data,
            state,
            args,
            tasks,
            &mut || deadline.launch_guard(clock, &mut gate),
            waiter,
        )?;
        *launched = true;
    }

    let mut wait_count: u64 = 0;
    let mut wait_iters: u64 = 0;
    let result = loop {
        let mut progressed = false;
        let mut step_err = None;
        for state in states.iter_mut().filter(|state| state.inflight) {
            match poll_core_completion_on_core(
                cores[state.slot_pos].1,
                data,
                state,
                args,
                tasks,
                &mut || deadline.launch_guard(clock, &mut gate),
                waiter,
            ) {
                Ok(done) => progressed |= done,
                Err(err) => {
                    step_err = Some(err);
                    break;
                }
            }
        }
        if let Some(err) = step_err {
            break Err(err);
        }
        let inflight_mask = states
            .iter()
            .filter(|state| state.inflight)
            .fold(0u32, |mask, state| {
                mask | core_mask_for_index(state.core_idx)
            });
        if inflight_mask == 0 {
            break Ok(());
        }
        let now_ns = clock();
        if deadline.expired(now_ns) {
            break Err(RknpuError::Timeout);
        }
        if progressed {
            wait_count = 0;
        } else {
            wait_count += 1;
            if wait_count.is_multiple_of(RKNPU_SYNC_POLL_LOG_INTERVAL) {
                warn!(
                    "rknpu submit: still waiting for core_mask={:#x}, polled {} times",
                    core_mask, wait_count
                );
            }
        }
        wait_iters = wait_iters.saturating_add(1);
        waiter.wait_for_cores(inflight_mask, deadline, now_ns, wait_iters);
    };
    if let Err(RknpuError::Timeout) = result {
        for state in states.iter().filter(|state| state.inflight) {
            let core = &cores[state.slot_pos].1;
            warn!(
                "rknpu submit: core {} timed out, irq={:#x}, raw_irq={:#x}, mask={:#x}, counter={}",
                state.core_idx,
                core.pc().interrupt_status.get(),
                core.pc().interrupt_raw_status.get(),
                state.current_int_mask,
                core.completed_tasks(data),
            );
        }
    }
    result?;

    args.task_counter = args.task_number;
    args.hw_elapse_time = (clock().saturating_sub(start_ns) / 1_000) as _;

    Ok(())
}

fn clear_pending_interrupts_on_core(
    core: &RknpuCore,
    core_idx: usize,
    deadline: SubmitDeadline,
    clock: &mut impl FnMut() -> u64,
    on_wait: &mut impl FnMut(u64),
) -> Result<(), RknpuError> {
    let mut clear_count: u64 = 0;
    poll_until_ready_with(deadline, clock, on_wait, || {
        if core.clear_interrupts_raw() == 0 {
            return Ok(Some(()));
        }
        clear_count += 1;
        if clear_count.is_multiple_of(RKNPU_SYNC_POLL_LOG_INTERVAL) {
            warn!(
                "rknpu submit: stuck clearing core {} interrupts, cleared {} times",
                core_idx, clear_count
            );
        }
        Ok(None)
    })
}

fn submit_next_chunk_on_core<G>(
    core: &mut RknpuCore,
    data: &RknpuData,
    state: &mut CoreSubmitState,
    args: &mut RknpuSubmit,
    tasks: &mut [RknpuTask],
    gate: &mut impl FnMut() -> Result<G, RknpuError>,
    waiter: &mut impl CoreCompletionWaiter,
) -> Result<(), RknpuError> {
    let max_submit_number = data.max_submit_number as usize;

    // Once the launch loop starts, an invariant failure may leave another
    // core in flight. Only preflight may return InvalidParameter.
    let task_number = state
        .task_end
        .checked_sub(state.task_iter)
        .ok_or(RknpuError::TaskError)?
        .min(max_submit_number);
    if task_number == 0 {
        return Err(RknpuError::TaskError);
    }
    let submit_tasks = tasks
        .get_mut(state.task_iter..state.task_iter + task_number)
        .ok_or(RknpuError::TaskError)?;

    let job = SubmitRef {
        base: SubmitBase {
            flags: JobMode::from_bits_retain(args.flags),
            task_base_addr: args.task_base_addr as _,
            core_idx: state.core_idx,
            int_mask: submit_tasks.last().unwrap().int_mask,
            int_clear: submit_tasks[0].int_mask,
            regcfg_amount: submit_tasks[0].regcfg_amount,
        },
        task_number,
        regcmd_base_addr: submit_tasks[0].regcmd_addr as _,
    };
    debug!(
        "Submit {task_number} jobs on core {}: {job:#x?}",
        state.core_idx
    );
    // Clear any stale latched IRQ state before hardware execution starts on
    // this exclusively leased, idle core.
    waiter.before_core_launch(state.core_idx);
    {
        let _permit = gate()?;
        core.submit_pc(data, &job)
            .map_err(|_| RknpuError::TaskError)?;
    }

    state.current_start = state.task_iter;
    state.current_number = task_number;
    state.current_int_mask = job.base.int_mask;
    state.task_iter += task_number;
    state.inflight = true;

    Ok(())
}

fn poll_core_completion_on_core<G>(
    core: &mut RknpuCore,
    data: &RknpuData,
    state: &mut CoreSubmitState,
    args: &mut RknpuSubmit,
    tasks: &mut [RknpuTask],
    gate: &mut impl FnMut() -> Result<G, RknpuError>,
    waiter: &mut impl CoreCompletionWaiter,
) -> Result<bool, RknpuError> {
    let irq_driven = waiter.core_irq_enabled(state.core_idx);
    let raw_status = if irq_driven {
        // A masked DMA error alone may not generate a wake. Sample it
        // on each recheck without touching the ISR-owned completion bits.
        waiter.take_irq_status(state.core_idx) | core.raw_dma_errors()
    } else {
        core.ack_interrupt().unwrap_or(0)
    };
    if raw_status == 0 {
        return Ok(false);
    }

    let status = rknpu_fuzz_status(raw_status);
    if status != state.current_int_mask || (raw_status & PC_INT_DMA_ERR_MASK) != 0 {
        warn!(
            "rknpu submit: core {} unexpected interrupt raw={:#x}, fuzz={:#x}, int_mask={:#x}",
            state.core_idx, raw_status, status, state.current_int_mask
        );
        return Err(RknpuError::TaskError);
    }

    let int_status = status;
    if state.current_number == 0 {
        return Err(RknpuError::TaskError);
    }
    let last_task_index = state.current_start + state.current_number - 1;
    tasks
        .get_mut(last_task_index)
        .ok_or(RknpuError::TaskError)?
        .int_status = int_status;

    if state.task_iter < state.task_end {
        submit_next_chunk_on_core(core, data, state, args, tasks, gate, waiter)?;
    } else {
        state.inflight = false;
    }

    Ok(true)
}

#[cfg(test)]
mod tests {
    use core::{alloc::Layout, num::NonZeroUsize, ptr::NonNull};

    use dma_api::{
        DeviceDma, DmaAllocHandle, DmaConstraints, DmaDeviceInfo, DmaDirection, DmaError,
        DmaMapHandle, DmaOp,
    };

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

    #[test]
    fn direct_dma_submit_is_rejected_before_hardware_access() {
        let mut npu = Rknpu::new(
            &[NonNull::dangling()],
            crate::RknpuConfig {
                rknpu_type: crate::RknpuType::Rk3588,
            },
            direct_dma(),
        )
        .expect("direct DMA is valid for non-submit GEM operations");
        npu.set_iommu_enabled(true);
        assert!(!npu.user_submit_supported());

        let mut args = RknpuSubmit::default();
        let mut tasks = [];
        let result = npu.submit_ioctrl(&mut args, &mut tasks, &mut || 0);

        assert_eq!(result, Err(RknpuError::IommuError));
    }

    #[test]
    fn completion_within_abi_millisecond_timeout_is_not_rejected() {
        // Linux rknpu_job_wait passes timeout directly to msecs_to_jiffies.
        // A 6000 ms request must still accept completion after seven ms.
        let deadline = SubmitDeadline::from_timeout(0, 6000);
        let mut polls = 0;
        let result = poll_until_ready(deadline, &mut || 7_000_000, || {
            polls += 1;
            Ok((polls == 2).then_some(()))
        });
        assert_eq!(result, Ok(()));
    }

    #[test]
    fn polling_never_ready_returns_timeout_at_deadline() {
        let deadline = SubmitDeadline::from_timeout(0, 1);
        let mut now_ns = 0;
        let mut poll_count = 0;

        let result: Result<(), RknpuError> = poll_until_ready(
            deadline,
            &mut || {
                now_ns += NANOS_PER_MILLISECOND;
                now_ns
            },
            || {
                poll_count += 1;
                Ok(None)
            },
        );

        assert_eq!(result, Err(RknpuError::Timeout));
        assert_eq!(poll_count, 1);
    }

    #[test]
    fn polling_accepts_completion_observed_at_deadline() {
        let deadline = SubmitDeadline::from_timeout(0, 1);
        let now_ns = NANOS_PER_MILLISECOND;

        let result = poll_until_ready(deadline, &mut || now_ns, || Ok(Some(())));

        assert_eq!(result, Ok(()));
    }

    #[test]
    fn rk3576_config_supports_two_cores_and_rejects_core2() {
        let data = RknpuData::new(crate::RknpuType::Rk3576);
        assert_eq!(data.core_mask, RKNPU_CORE0_MASK | RKNPU_CORE1_MASK);
        assert_eq!(supported_core_count(data.core_mask), 2);
        assert_eq!(data.irqs.len(), 2);

        let mut cursor = 0;
        assert_eq!(
            normalize_core_mask_with_busy(data.core_mask, RKNN_NPU_CORE_ALL, 0, &mut cursor),
            Ok(RKNPU_CORE0_MASK | RKNPU_CORE1_MASK)
        );
        assert_eq!(
            normalize_core_mask_with_busy(data.core_mask, RKNPU_CORE2_MASK, 0, &mut cursor),
            Err(RknpuError::InvalidParameter)
        );
        assert_eq!(
            normalize_core_mask_with_busy(
                data.core_mask,
                RKNPU_CORE0_MASK | RKNPU_CORE1_MASK | RKNPU_CORE2_MASK,
                0,
                &mut cursor,
            ),
            Err(RknpuError::InvalidParameter)
        );
    }

    #[test]
    fn rk3588_config_supports_three_cores() {
        let data = RknpuData::new(crate::RknpuType::Rk3588);
        assert_eq!(
            data.core_mask,
            RKNPU_CORE0_MASK | RKNPU_CORE1_MASK | RKNPU_CORE2_MASK
        );
        assert_eq!(supported_core_count(data.core_mask), 3);

        let mut cursor = 0;
        assert_eq!(
            normalize_core_mask_with_busy(data.core_mask, RKNN_NPU_CORE_ALL, 0, &mut cursor),
            Ok(RKNPU_CORE0_MASK | RKNPU_CORE1_MASK | RKNPU_CORE2_MASK)
        );
        assert_eq!(
            normalize_core_mask_with_busy(data.core_mask, RKNPU_CORE2_MASK, 0, &mut cursor),
            Ok(RKNPU_CORE2_MASK)
        );
    }

    #[test]
    fn pick_auto_core_mask_prefers_idle_cores() {
        let mask_3576 = RKNPU_CORE0_MASK | RKNPU_CORE1_MASK;
        let mut cursor = 0;
        assert_eq!(
            pick_auto_core_mask(mask_3576, RKNPU_CORE0_MASK, &mut cursor),
            Ok(RKNPU_CORE1_MASK)
        );
        cursor = 0;
        assert_eq!(
            pick_auto_core_mask(mask_3576, mask_3576, &mut cursor),
            Ok(RKNPU_CORE0_MASK)
        );
        assert_eq!(
            pick_auto_core_mask(mask_3576, mask_3576, &mut cursor),
            Ok(RKNPU_CORE1_MASK)
        );

        let mask_3588 = RKNPU_CORE0_MASK | RKNPU_CORE1_MASK | RKNPU_CORE2_MASK;
        cursor = 0;
        assert_eq!(
            pick_auto_core_mask(mask_3588, RKNPU_CORE0_MASK | RKNPU_CORE1_MASK, &mut cursor),
            Ok(RKNPU_CORE2_MASK)
        );
    }

    #[test]
    fn submit_on_cores_completes_on_two_independent_mock_cores_and_invokes_wait_hook() {
        #[repr(align(4096))]
        struct MockMmioPage([u32; 0x10000 / 4]);

        let mut page0 = alloc::boxed::Box::new(MockMmioPage([0; 0x10000 / 4]));
        let mut page1 = alloc::boxed::Box::new(MockMmioPage([0; 0x10000 / 4]));
        let ptr0 = NonNull::new(page0.0.as_mut_ptr().cast::<u8>()).unwrap();
        let ptr1 = NonNull::new(page1.0.as_mut_ptr().cast::<u8>()).unwrap();

        let mut core0 = unsafe { RknpuCore::new(ptr0) };
        let mut core1 = unsafe { RknpuCore::new(ptr1) };
        let data = RknpuData::new(crate::RknpuType::Rk3576);

        let mut args = RknpuSubmit {
            timeout: 100,
            task_number: 2,
            core_mask: RKNPU_CORE0_MASK | RKNPU_CORE1_MASK,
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

        let mut tasks = [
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

        let mut now_ns = 0u64;
        let mut wait_calls = 0u64;
        let mut core_refs = [(0usize, &mut core0), (1usize, &mut core1)];
        let result = submit_on_cores(
            &data,
            RKNPU_CORE0_MASK | RKNPU_CORE1_MASK,
            &mut core_refs,
            &mut args,
            &mut tasks,
            &mut || {
                now_ns += 1_000;
                now_ns
            },
            &mut |iters| {
                wait_calls += 1;
                if iters == 2 {
                    // Offset 0x28 = PC_INTERRUPT_STATUS (u32 index 10).
                    unsafe {
                        core::ptr::write_volatile(page0.0.as_mut_ptr().add(0x28 / 4), 0x3);
                        core::ptr::write_volatile(page1.0.as_mut_ptr().add(0x28 / 4), 0x3);
                    }
                }
            },
        );

        assert_eq!(result, Ok(()));
        assert!(wait_calls >= 2);
        let int_status_0 = tasks[0].int_status;
        let int_status_1 = tasks[1].int_status;
        assert_eq!(int_status_0, 0x3);
        assert_eq!(int_status_1, 0x3);
        assert_eq!(args.task_counter, 2);
    }

    #[repr(align(4096))]
    struct MockMmioPage([u32; 0x10000 / 4]);

    impl MockMmioPage {
        fn new() -> alloc::boxed::Box<Self> {
            alloc::boxed::Box::new(Self([0; 0x10000 / 4]))
        }

        fn core(&mut self) -> RknpuCore {
            let ptr = NonNull::new(self.0.as_mut_ptr().cast::<u8>()).unwrap();
            unsafe { RknpuCore::new(ptr) }
        }

        fn set_interrupt_status(&mut self, val: u32) {
            unsafe {
                core::ptr::write_volatile(self.0.as_mut_ptr().add(0x28 / 4), val);
            }
        }

        fn interrupt_clear(&self) -> u32 {
            unsafe { core::ptr::read_volatile(self.0.as_ptr().add(0x24 / 4)) }
        }
    }

    struct MockIrqWaiter<F: FnMut(u32, SubmitDeadline, u64, u64, &mut [u32; RKNPU_MAX_CORES])> {
        enabled: [bool; RKNPU_MAX_CORES],
        latched: [u32; RKNPU_MAX_CORES],
        before_launch_calls: [usize; RKNPU_MAX_CORES],
        observed_masks: Vec<u32>,
        on_wait: F,
    }

    impl<F: FnMut(u32, SubmitDeadline, u64, u64, &mut [u32; RKNPU_MAX_CORES])> CoreCompletionWaiter
        for MockIrqWaiter<F>
    {
        fn core_irq_enabled(&self, core_idx: usize) -> bool {
            self.enabled.get(core_idx).copied().unwrap_or(false)
        }

        fn before_core_launch(&mut self, core_idx: usize) {
            self.before_launch_calls[core_idx] += 1;
            self.latched[core_idx] = 0;
        }

        fn take_irq_status(&mut self, core_idx: usize) -> u32 {
            core::mem::replace(&mut self.latched[core_idx], 0)
        }

        fn wait_for_cores(
            &mut self,
            inflight_mask: u32,
            deadline: SubmitDeadline,
            now_ns: u64,
            wait_iters: u64,
        ) {
            self.observed_masks.push(inflight_mask);
            (self.on_wait)(
                inflight_mask,
                deadline,
                now_ns,
                wait_iters,
                &mut self.latched,
            );
        }
    }

    #[test]
    fn ack_interrupt_returns_none_when_idle_and_clears_when_pending() {
        let mut page = MockMmioPage::new();
        let core = page.core();
        assert_eq!(core.ack_interrupt(), None);
        assert_eq!(page.interrupt_clear(), 0);

        page.set_interrupt_status(0x1000);
        assert_eq!(core.ack_interrupt(), Some(0x1000));
        assert_eq!(
            page.interrupt_clear(),
            crate::registers::consts::INT_CLEAR_ALL
        );
    }

    #[test]
    fn irq_waiter_clears_stale_status_handles_multichunk_and_avoids_mmio_clear_race() {
        let mut page0 = MockMmioPage::new();
        let mut core0 = page0.core();
        let mut data = RknpuData::new(crate::RknpuType::Rk3576);
        data.max_submit_number = 1; // Force two sequential chunks on core 0.

        let mut args = RknpuSubmit {
            timeout: 100,
            task_number: 2,
            core_mask: RKNPU_CORE0_MASK,
            ..RknpuSubmit::default()
        };
        let mut tasks = [
            RknpuTask {
                regcfg_amount: 4,
                regcmd_addr: 0x1000_0000,
                int_mask: 0x3,
                ..Default::default()
            },
            RknpuTask {
                regcfg_amount: 4,
                regcmd_addr: 0x2000_0000,
                int_mask: 0x300,
                ..Default::default()
            },
        ];

        let mut now_ns = 0u64;
        let mut waiter = MockIrqWaiter {
            enabled: [true, false, false],
            // Stale unexpected status present before launch must be cleared by before_core_launch.
            latched: [0xc, 0, 0],
            before_launch_calls: [0; RKNPU_MAX_CORES],
            observed_masks: Vec::new(),
            on_wait: |mask, _deadline, _now, iters, latched| {
                assert_eq!(mask, RKNPU_CORE0_MASK);
                // First wait completes chunk 1 with raw bit 0x1 (fuzzed to 0x3);
                // second wait completes chunk 2 with raw bit 0x100 (fuzzed to 0x300).
                latched[0] = if iters == 1 { 0x1 } else { 0x100 };
            },
        };
        let mut core_refs = [(0usize, &mut core0)];
        let result = submit_with_waiter(
            &data,
            RKNPU_CORE0_MASK,
            &mut core_refs,
            &mut args,
            &mut tasks,
            &mut || {
                now_ns += 1_000;
                now_ns
            },
            (&mut waiter, || Ok(())),
        );
        assert_eq!(result, Ok(()));
        assert_eq!(waiter.before_launch_calls[0], 2);
        assert_eq!(
            waiter.observed_masks,
            alloc::vec![RKNPU_CORE0_MASK, RKNPU_CORE0_MASK]
        );
        let int_status_0 = tasks[0].int_status;
        let int_status_1 = tasks[1].int_status;
        assert_eq!(int_status_0, 0x3);
        assert_eq!(int_status_1, 0x300);
        // Task-context completion did not overwrite PC_INTERRUPT_CLEAR with INT_CLEAR_ALL
        // after submit_pc wrote task.int_mask (0x300) into interrupt_clear.
        assert_eq!(page0.interrupt_clear(), 0x300);
    }

    #[test]
    fn irq_waiter_narrows_multicore_inflight_mask_as_cores_finish() {
        let mut page0 = MockMmioPage::new();
        let mut page1 = MockMmioPage::new();
        let mut core0 = page0.core();
        let mut core1 = page1.core();
        let data = RknpuData::new(crate::RknpuType::Rk3576);

        let mut args = RknpuSubmit {
            timeout: 100,
            task_number: 2,
            core_mask: RKNPU_CORE0_MASK | RKNPU_CORE1_MASK,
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
        let mut tasks = [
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

        let mut now_ns = 0u64;
        let mut waiter = MockIrqWaiter {
            enabled: [true, true, false],
            latched: [0; RKNPU_MAX_CORES],
            before_launch_calls: [0; RKNPU_MAX_CORES],
            observed_masks: Vec::new(),
            on_wait: |mask, _deadline, _now, iters, latched| {
                if iters == 1 {
                    assert_eq!(mask, RKNPU_CORE0_MASK | RKNPU_CORE1_MASK);
                    latched[0] = 0x2;
                } else {
                    assert_eq!(mask, RKNPU_CORE1_MASK);
                    latched[1] = 0x1;
                }
            },
        };
        let mut core_refs = [(0usize, &mut core0), (1usize, &mut core1)];
        let result = submit_with_waiter(
            &data,
            RKNPU_CORE0_MASK | RKNPU_CORE1_MASK,
            &mut core_refs,
            &mut args,
            &mut tasks,
            &mut || {
                now_ns += 1_000;
                now_ns
            },
            (&mut waiter, || Ok(())),
        );
        assert_eq!(result, Ok(()));
        assert_eq!(
            waiter.observed_masks,
            alloc::vec![RKNPU_CORE0_MASK | RKNPU_CORE1_MASK, RKNPU_CORE1_MASK]
        );
        let int_status_0 = tasks[0].int_status;
        let int_status_1 = tasks[1].int_status;
        assert_eq!((int_status_0, int_status_1), (0x3, 0x3));
    }

    #[test]
    fn irq_waiter_handles_reverse_and_spurious_wakes_with_a_polled_third_core() {
        let data = RknpuData::new(crate::RknpuType::Rk3588);
        let mut args = RknpuSubmit {
            timeout: 10,
            task_number: 3,
            core_mask: 7,
            ..Default::default()
        };
        let mut tasks = [RknpuTask::default(); 3];
        for (idx, task) in tasks.iter_mut().enumerate() {
            args.subcore_task[idx + 2] = RknpuSubcoreTask {
                task_start: idx as u32,
                task_number: 1,
            };
            task.regcfg_amount = 4;
            task.regcmd_addr = 0x1000_0000 + idx as u64 * 0x1000;
            task.int_mask = 3;
        }
        let mut p0 = MockMmioPage::new();
        let mut p1 = MockMmioPage::new();
        let mut p2 = MockMmioPage::new();
        let mut c0 = p0.core();
        let mut c1 = p1.core();
        let mut c2 = p2.core();
        let mut refs = [(0, &mut c0), (1, &mut c1), (2, &mut c2)];
        let mut waiter = MockIrqWaiter {
            enabled: [true, true, false],
            latched: [0; RKNPU_MAX_CORES],
            before_launch_calls: [0; RKNPU_MAX_CORES],
            observed_masks: Vec::new(),
            on_wait: |_, _, _, iters, latched| match iters {
                1 => (), // Spurious wake.
                2 => latched[1] = 1,
                3 => p2.set_interrupt_status(2),
                4 => latched[0] = 2,
                _ => panic!("unexpected extra wait"),
            },
        };
        submit_with_waiter(
            &data,
            7,
            &mut refs,
            &mut args,
            &mut tasks,
            &mut || 0,
            (&mut waiter, || Ok(())),
        )
        .unwrap();
        assert_eq!(waiter.observed_masks, [7, 7, 5, 1]);
        assert_eq!(tasks.map(|t| t.int_status), [3; 3]);
        assert_eq!(
            p2.interrupt_clear(),
            crate::registers::consts::INT_CLEAR_ALL
        );
    }

    #[test]
    fn irq_waiter_fences_a_delayed_ack_before_reusing_the_core() {
        struct DelayedAck {
            busy: bool,
            stale: u32,
            launches: usize,
        }
        impl CoreCompletionWaiter for DelayedAck {
            fn core_irq_enabled(&self, _: usize) -> bool {
                true
            }
            fn irq_ack_in_flight(&self, _: usize) -> bool {
                self.busy
            }
            fn wait_clear(&mut self, _: u64) {
                // The previous ISR finishes publishing after its MMIO clear.
                self.stale = 1;
                self.busy = false;
            }
            fn before_core_launch(&mut self, _: usize) {
                self.stale = 0;
                self.launches += 1;
            }
            fn take_irq_status(&mut self, _: usize) -> u32 {
                core::mem::take(&mut self.stale)
            }
            fn wait_for_cores(&mut self, _: u32, _: SubmitDeadline, _: u64, _: u64) {
                if self.busy {
                    self.wait_clear(0);
                }
            }
        }
        let data = RknpuData::new(crate::RknpuType::Rk3576);
        let mut page = MockMmioPage::new();
        let mut core = page.core();
        let mut args = RknpuSubmit {
            timeout: 1,
            task_number: 1,
            core_mask: 1,
            ..Default::default()
        };
        let mut tasks = [RknpuTask {
            regcfg_amount: 4,
            regcmd_addr: 0x1000_0000,
            int_mask: 3,
            ..Default::default()
        }];
        let mut waiter = DelayedAck {
            busy: true,
            stale: 0,
            launches: 0,
        };
        let mut now = 0;
        let result = submit_with_waiter(
            &data,
            1,
            &mut [(0, &mut core)],
            &mut args,
            &mut tasks,
            &mut || {
                now += 200_000;
                now
            },
            (&mut waiter, || Ok(())),
        );
        // The new job never completes. A stale matching IRQ must not succeed.
        assert_eq!(result, Err(RknpuError::Timeout));
        assert_eq!(waiter.launches, 1);
    }

    #[test]
    fn irq_waiter_does_not_launch_a_second_chunk_after_deadline() {
        let mut data = RknpuData::new(crate::RknpuType::Rk3576);
        data.max_submit_number = 1;
        let mut page = MockMmioPage::new();
        let mut core = page.core();
        let mut args = RknpuSubmit {
            timeout: 1,
            task_number: 2,
            core_mask: 1,
            ..Default::default()
        };
        let mut tasks = [RknpuTask {
            regcfg_amount: 4,
            regcmd_addr: 0x1000_0000,
            int_mask: 3,
            ..Default::default()
        }; 2];
        let now = core::cell::Cell::new(0);
        let mut launches = 0;
        let mut waiter = MockIrqWaiter {
            enabled: [true, false, false],
            latched: [0; RKNPU_MAX_CORES],
            before_launch_calls: [0; RKNPU_MAX_CORES],
            observed_masks: Vec::new(),
            on_wait: |_, deadline, _, _, latched| {
                latched[0] = 1;
                now.set(deadline.expires_at_ns());
            },
        };
        let res = submit_with_waiter(
            &data,
            1,
            &mut [(0, &mut core)],
            &mut args,
            &mut tasks,
            &mut || now.get(),
            (&mut waiter, || {
                launches += 1;
                Ok(())
            }),
        );
        assert_eq!(res, Err(RknpuError::Timeout));
        assert_eq!(launches, 1);
    }

    #[test]
    fn irq_waiter_rejects_dma_error_bits_and_respects_deadline_timeout() {
        let data = RknpuData::new(crate::RknpuType::Rk3576);
        for bad_raw in [0xc_u32, 1 << 12, (1 << 13) | 0x3] {
            let mut page0 = MockMmioPage::new();
            let mut core0 = page0.core();
            let mut args = RknpuSubmit {
                timeout: 100,
                task_number: 1,
                core_mask: RKNPU_CORE0_MASK,
                ..RknpuSubmit::default()
            };
            let mut tasks = [RknpuTask {
                regcfg_amount: 4,
                regcmd_addr: 0x1000_0000,
                int_mask: 0x3,
                ..Default::default()
            }];
            let mut now_ns = 0u64;
            let mut waiter = MockIrqWaiter {
                enabled: [true, false, false],
                latched: [0; RKNPU_MAX_CORES],
                before_launch_calls: [0; RKNPU_MAX_CORES],
                observed_masks: Vec::new(),
                on_wait: |_mask, _deadline, _now, _iters, latched| {
                    latched[0] = bad_raw;
                },
            };
            let mut core_refs = [(0usize, &mut core0)];
            assert_eq!(
                submit_with_waiter(
                    &data,
                    RKNPU_CORE0_MASK,
                    &mut core_refs,
                    &mut args,
                    &mut tasks,
                    &mut || {
                        now_ns += 1_000;
                        now_ns
                    },
                    (&mut waiter, || Ok(())),
                ),
                Err(RknpuError::TaskError),
                "raw={bad_raw:#x}"
            );
        }

        // Timeout when no IRQ arrives before deadline.
        let mut page0 = MockMmioPage::new();
        let mut core0 = page0.core();
        let mut args = RknpuSubmit {
            timeout: 1,
            task_number: 1,
            core_mask: RKNPU_CORE0_MASK,
            ..RknpuSubmit::default()
        };
        let mut tasks = [RknpuTask {
            regcfg_amount: 4,
            regcmd_addr: 0x1000_0000,
            int_mask: 0x3,
            ..Default::default()
        }];
        let mut now_ns = 0u64;
        let mut waiter = MockIrqWaiter {
            enabled: [true, false, false],
            latched: [0; RKNPU_MAX_CORES],
            before_launch_calls: [0; RKNPU_MAX_CORES],
            observed_masks: Vec::new(),
            on_wait: |_mask, deadline, _now, _iters, _latched| {
                assert_eq!(deadline.expires_at_ns(), NANOS_PER_MILLISECOND);
            },
        };
        let mut core_refs = [(0usize, &mut core0)];
        let result = submit_with_waiter(
            &data,
            RKNPU_CORE0_MASK,
            &mut core_refs,
            &mut args,
            &mut tasks,
            &mut || {
                let current = now_ns;
                now_ns = now_ns.saturating_add(NANOS_PER_MILLISECOND);
                current
            },
            (&mut waiter, || Ok(())),
        );
        assert_eq!(result, Err(RknpuError::Timeout));
    }

    #[test]
    fn clear_pending_interrupts_rejects_stuck_dma_error_bits() {
        let data = RknpuData::new(crate::RknpuType::Rk3576);
        for stuck_raw in [1u32 << 12, 1u32 << 13] {
            let mut page0 = MockMmioPage::new();
            page0.set_interrupt_status(stuck_raw);
            let mut core0 = page0.core();
            let mut args = RknpuSubmit {
                timeout: 1,
                task_number: 1,
                core_mask: RKNPU_CORE0_MASK,
                ..RknpuSubmit::default()
            };
            let mut tasks = [RknpuTask {
                regcfg_amount: 4,
                regcmd_addr: 0x1000_0000,
                int_mask: 0x3,
                ..Default::default()
            }];
            let mut now_ns = 0u64;
            let mut waiter = MockIrqWaiter {
                enabled: [true, false, false],
                latched: [0; RKNPU_MAX_CORES],
                before_launch_calls: [0; RKNPU_MAX_CORES],
                observed_masks: Vec::new(),
                on_wait: |_mask, _deadline, _now, _iters, latched| {
                    // If submit erroneously launches past stuck clear, complete immediately
                    // so the assertion below catches the bug instead of timing out later.
                    latched[0] = 0x1;
                },
            };
            let mut core_refs = [(0usize, &mut core0)];
            let result = submit_with_waiter(
                &data,
                RKNPU_CORE0_MASK,
                &mut core_refs,
                &mut args,
                &mut tasks,
                &mut || {
                    let current = now_ns;
                    now_ns = now_ns.saturating_add(NANOS_PER_MILLISECOND);
                    current
                },
                (&mut waiter, || Ok(())),
            );
            assert_eq!(
                result,
                Err(RknpuError::Timeout),
                "stuck raw={stuck_raw:#x} must time out in pre-launch clear"
            );
            assert_eq!(
                waiter.before_launch_calls[0], 0,
                "stuck raw={stuck_raw:#x} must not launch a chunk"
            );
            assert_eq!(
                page0.interrupt_clear(),
                crate::registers::consts::INT_CLEAR_ALL
            );
        }
    }

    #[test]
    fn clear_pending_interrupts_succeeds_after_transient_dma_error_clears() {
        let mut page0 = MockMmioPage::new();
        page0.set_interrupt_status(1u32 << 12);
        let core0 = page0.core();
        let page0_ptr = &mut *page0 as *mut MockMmioPage;

        let mut now_ns = 0u64;
        let mut clear_waits = 0u64;
        let deadline = SubmitDeadline::from_timeout(0, 10);
        let res = clear_pending_interrupts_on_core(
            &core0,
            0,
            deadline,
            &mut || {
                now_ns += 1_000;
                now_ns
            },
            &mut |_| {
                clear_waits += 1;
                // Simulate hardware clearing status after the first INT_CLEAR_ALL write.
                unsafe {
                    (*page0_ptr).set_interrupt_status(0);
                }
            },
        );
        assert_eq!(res, Ok(()));
        assert_eq!(clear_waits, 1);
        assert_eq!(
            page0.interrupt_clear(),
            crate::registers::consts::INT_CLEAR_ALL
        );
    }

    #[test]
    fn rev_gate_expiry() {
        let mut data = RknpuData::new(crate::RknpuType::Rk3576);
        data.max_submit_number = 1;
        for (expire_at_gate, expected_mask) in [(1, 0), (2, 3)] {
            let mut p = MockMmioPage::new();
            let mut c = p.core();
            let mut a = RknpuSubmit {
                timeout: 1,
                task_number: 2,
                core_mask: 1,
                ..Default::default()
            };
            let mut t = [RknpuTask {
                int_mask: 3,
                regcfg_amount: 4,
                regcmd_addr: 0x10000000,
                ..Default::default()
            }; 2];
            t[1].int_mask = 0x300;
            let now = core::cell::Cell::new(0u64);
            let mut w = MockIrqWaiter {
                enabled: [true, false, false],
                latched: [0; 3],
                before_launch_calls: [0; 3],
                observed_masks: Vec::new(),
                on_wait: |_, _, _, i, l| {
                    assert_eq!(i, 1);
                    l[0] = 1;
                    now.set(999_999);
                },
            };
            let mut gates = 0;
            let r = submit_with_waiter(
                &data,
                1,
                &mut [(0, &mut c)],
                &mut a,
                &mut t,
                &mut || now.get(),
                (&mut w, || {
                    gates += 1;
                    if gates == expire_at_gate {
                        now.set(1_000_000);
                    }
                    Ok(())
                }),
            );
            assert_eq!(r, Err(RknpuError::Timeout));
            assert_eq!(gates, expire_at_gate);
            assert_eq!(p.0[0x20 / 4], expected_mask);
        }
    }

    #[test]
    fn rev_dma() {
        let data = RknpuData::new(crate::RknpuType::Rk3576);
        let mut results = Vec::new();
        for bit in [1 << 12, 1 << 13] {
            for irq in [false, true] {
                let mut p = MockMmioPage::new();
                let mut core = p.core();
                let ack = p.core();
                let mut a = RknpuSubmit {
                    timeout: 1,
                    task_number: 1,
                    core_mask: 1,
                    ..Default::default()
                };
                let mut t = [RknpuTask {
                    int_mask: 0x300,
                    regcfg_amount: 4,
                    regcmd_addr: 0x10000000,
                    ..Default::default()
                }];
                let mut w = MockIrqWaiter {
                    enabled: [irq, false, false],
                    latched: [0; 3],
                    before_launch_calls: [0; 3],
                    observed_masks: Vec::new(),
                    on_wait: |_, _, _, i, l| {
                        assert_eq!(i, 1);
                        assert_eq!(p.0[0x20 / 4], 0x300);
                        p.0[0x2c / 4] = 0x100 | bit;
                        p.set_interrupt_status(0x100);
                        if irq {
                            l[0] = ack.ack_interrupt().unwrap();
                            // Emulate W1C so the IRQ path must preserve both error bits.
                            p.set_interrupt_status(0);
                            p.0[0x2c / 4] = 0;
                        }
                    },
                };
                let r = submit_with_waiter(
                    &data,
                    1,
                    &mut [(0, &mut core)],
                    &mut a,
                    &mut t,
                    &mut || 0,
                    (&mut w, || Ok(())),
                );
                results.push((r, p.interrupt_clear()));
            }
        }
        assert_eq!(
            results,
            alloc::vec![(Err(RknpuError::TaskError), crate::registers::consts::INT_CLEAR_ALL); 4]
        );
    }

    #[test]
    fn rev_preclear() {
        let mut out = Vec::new();
        for bit in [1 << 12, 1 << 13] {
            for masked in [true, false] {
                let mut p = MockMmioPage::new();
                let c = p.core();
                p.0[0x2c / 4] = bit;
                if masked {
                    p.set_interrupt_status(bit);
                }
                let now = core::cell::Cell::new(0);
                out.push(clear_pending_interrupts_on_core(
                    &c,
                    0,
                    SubmitDeadline::from_timeout(0, 1),
                    &mut || now.get(),
                    &mut |_| now.set(NANOS_PER_MILLISECOND),
                ));
                assert_eq!(p.interrupt_clear(), 0x1ffff);
            }
        }
        assert_eq!(out, alloc::vec![Err(RknpuError::Timeout); 4]);
    }

    #[test]
    fn rev_dma_error_only_and_shared_irq() {
        let mut page = MockMmioPage::new();
        let core = page.core();
        page.0[0x2c / 4] = 0x100;
        assert_eq!(core.ack_interrupt(), None);
        assert_eq!(page.interrupt_clear(), 0);
        for bit in [1 << 12, 1 << 13] {
            page.0[0x2c / 4] = bit | 0x100;
            assert_eq!(core.ack_interrupt(), Some(bit));
            assert_eq!(
                page.interrupt_clear(),
                crate::registers::consts::INT_CLEAR_ALL
            );
        }
    }

    #[test]
    fn rev_final_completion_at_deadline_and_raw_error_without_irq() {
        let data = RknpuData::new(crate::RknpuType::Rk3576);
        for irq in [false, true] {
            for error in [0, 1 << 12, 1 << 13] {
                let mut page = MockMmioPage::new();
                let mut core = page.core();
                let mut args = RknpuSubmit {
                    timeout: 1,
                    task_number: 1,
                    core_mask: 1,
                    ..Default::default()
                };
                let mut tasks = [RknpuTask {
                    int_mask: 0x300,
                    regcfg_amount: 4,
                    regcmd_addr: 0x1000_0000,
                    ..Default::default()
                }];
                let now = core::cell::Cell::new(0);
                let mut waiter = MockIrqWaiter {
                    enabled: [irq, false, false],
                    latched: [0; 3],
                    before_launch_calls: [0; 3],
                    observed_masks: Vec::new(),
                    on_wait: |_, deadline, _, _, latched| {
                        if error != 0 {
                            // No completion and no ISR delivery, recheck on timeout.
                            page.0[0x2c / 4] = error;
                        } else if irq {
                            latched[0] = 0x100;
                        } else {
                            page.set_interrupt_status(0x100);
                        }
                        now.set(deadline.expires_at_ns());
                    },
                };
                let result = submit_with_waiter(
                    &data,
                    1,
                    &mut [(0, &mut core)],
                    &mut args,
                    &mut tasks,
                    &mut || now.get(),
                    (&mut waiter, || Ok(())),
                );
                if error == 0 {
                    assert_eq!(result, Ok(()));
                    let status = tasks[0].int_status;
                    assert_eq!(status, 0x300);
                } else {
                    assert_eq!(result, Err(RknpuError::TaskError));
                }
            }
        }
    }
}
