//! Operating points qualified for the ROCK 4D NPU. All cores share a rail.

use alloc::sync::{Arc, Weak};

use ax_sync::RawSpinLock;

use super::{
    Error, OPP_FLAG_GOVERNOR_ACTIVE, OPP_FLAG_LIVE_HW, OPP_FLAG_QUARANTINED, OPP_FLAG_SUSPENDED,
    OppSnapshot,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Point {
    pub hz: u32,
    pub uv: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct State {
    pub hz: u32,
    pub uv: u32,
    pub read_margin: u32,
}

impl State {
    pub(super) const fn point(self) -> Point {
        Point {
            hz: self.hz,
            uv: self.uv,
        }
    }
}

// DT intermediate-threshold-freq (300 MHz): GRF SRAM read margin must only
// change while the NPU clock is confirmed at or below this threshold.
pub(super) const INTERMEDIATE_HZ: u32 = 300_000_000;
pub(super) const IDLE: Point = Point {
    hz: 700_000_000,
    uv: 775_000,
};
pub(super) const ACTIVE: Point = Point {
    hz: 800_000_000,
    uv: 800_000,
};
pub(super) const HIGH: Point = Point {
    hz: 900_000_000,
    uv: 850_000,
};
pub(super) const PEAK: Point = Point {
    hz: 950_000_000,
    uv: 875_000,
};
pub(super) const OPPS: [Point; 4] = [IDLE, ACTIVE, HIGH, PEAK];
// RK3576 rock-4d.dtb volt-mem-read-margin selects margin 1 at >= 855 mV, else 2.
pub(super) const SRAM_RM1_MIN_UV: u32 = 855_000;

impl Point {
    pub(super) const fn read_margin(self) -> u32 {
        if self.uv >= SRAM_RM1_MIN_UV { 1 } else { 2 }
    }

    pub(super) const fn state(self) -> State {
        State {
            hz: self.hz,
            uv: self.uv,
            read_margin: self.read_margin(),
        }
    }

    pub fn for_rate_within(hz: u32, max_hz: u32) -> Result<Self, Error> {
        OPPS.into_iter()
            .find(|opp| opp.hz == hz && opp.hz <= max_hz)
            .ok_or(Error::InvalidData)
    }
}

/// Validate a DT `volt-mem-read-margin` table (non-empty even-length list of
/// `(voltage_uv, margin)` pairs with positive strictly descending thresholds
/// and margins in `1..=4`) and select the margin for `uv`.
pub(super) fn select_read_margin(cells: &[u32], uv: u32) -> Option<u32> {
    let (pairs, remainder) = cells.as_chunks::<2>();
    if pairs.is_empty() || !remainder.is_empty() {
        return None;
    }
    let mut previous_uv: Option<u32> = None;
    let mut selected = None;
    for &[threshold_uv, margin] in pairs {
        if threshold_uv == 0
            || !(1..=4).contains(&margin)
            || previous_uv.is_some_and(|prev| prev <= threshold_uv)
        {
            return None;
        }
        previous_uv = Some(threshold_uv);
        if selected.is_none() && uv >= threshold_uv {
            selected = Some(margin);
        }
    }
    selected
}

fn is_valid_state(state: State, max_hz: u32) -> bool {
    let Some(volt_opp) = OPPS
        .into_iter()
        .find(|opp| opp.uv == state.uv && opp.hz <= max_hz)
    else {
        return false;
    };
    let rate_ok = if state.hz == INTERMEDIATE_HZ {
        max_hz >= PEAK.hz
    } else {
        OPPS.into_iter()
            .find(|opp| opp.hz == state.hz && opp.hz <= max_hz)
            .is_some_and(|rate| state.uv >= rate.uv)
    };
    if !rate_ok {
        return false;
    }
    if state.hz == PEAK.hz {
        state.read_margin == PEAK.read_margin()
    } else if state.uv >= SRAM_RM1_MIN_UV {
        // On the >= 855 mV rail at <= 900 MHz (including 300 MHz), both
        // rm=1 and rm=2 are safe recoverable intermediate states.
        state.read_margin == 1 || state.read_margin == 2
    } else {
        state.read_margin == volt_opp.read_margin()
    }
}

pub(super) trait Hardware {
    fn read(&mut self) -> Result<State, Error>;
    fn set_voltage(&mut self, uv: u32) -> Result<(), Error>;
    fn set_read_margin(&mut self, read_margin: u32) -> Result<(), Error>;
    fn set_rate(&mut self, hz: u32) -> Result<(), Error>;
}

fn verify(
    hw: &mut impl Hardware,
    expected: State,
    meter: &Meter,
    include_margin: bool,
) -> Result<(), Error> {
    meter.check_online()?;
    let actual = hw.read()?;
    if include_margin
        || actual.read_margin != expected.read_margin
        || actual.read_margin != IDLE.read_margin()
    {
        log::info!(
            "rknpu opp readback hz={} uv={} sram_rm={}",
            actual.hz,
            actual.uv,
            actual.read_margin
        );
    } else {
        log::info!("rknpu opp readback hz={} uv={}", actual.hz, actual.uv);
    }
    if actual == expected {
        Ok(())
    } else {
        Err(Error::InvalidData)
    }
}

fn step_rate(
    hw: &mut impl Hardware,
    current: &mut State,
    hz: u32,
    meter: &Meter,
) -> Result<(), Error> {
    meter.check_online()?;
    hw.set_rate(hz)?;
    let expected = State { hz, ..*current };
    verify(hw, expected, meter, false)?;
    *current = expected;
    Ok(())
}

fn step_voltage(
    hw: &mut impl Hardware,
    current: &mut State,
    uv: u32,
    meter: &Meter,
) -> Result<(), Error> {
    meter.check_online()?;
    hw.set_voltage(uv)?;
    let expected = State { uv, ..*current };
    verify(hw, expected, meter, false)?;
    *current = expected;
    Ok(())
}

fn step_read_margin(
    hw: &mut impl Hardware,
    current: &mut State,
    read_margin: u32,
    meter: &Meter,
) -> Result<(), Error> {
    meter.check_online()?;
    hw.set_read_margin(read_margin)?;
    let expected = State {
        read_margin,
        ..*current
    };
    verify(hw, expected, meter, true)?;
    *current = expected;
    Ok(())
}

/// Never advance past an unconfirmed write. Every intermediate state
/// keeps the slower clock on the higher voltage, and SRAM read-margin
/// updates happen only while confirmed at `INTERMEDIATE_HZ` (300 MHz).
fn transition(hw: &mut impl Hardware, hz: u32, max_hz: u32, meter: &Meter) -> Result<Point, Error> {
    let target = Point::for_rate_within(hz, max_hz)?;
    let target_state = target.state();
    meter.check_online()?;
    // A regulator bus error is retryable only before any write. Never replay
    // a write or retry its verification against a possibly changed rail.
    let mut current = match hw.read() {
        Err(Error::PowerRead) => {
            meter.check_online()?;
            hw.read()?
        }
        read => read?,
    };
    // A failed write or readback may have left a verified intermediate state.
    // A fresh read is mandatory before resuming in any direction.
    if current == target_state {
        return Ok(target);
    }
    if !is_valid_state(current, max_hz) {
        return Err(Error::InvalidData);
    }

    if current.read_margin != target_state.read_margin {
        if current.hz != INTERMEDIATE_HZ {
            step_rate(hw, &mut current, INTERMEDIATE_HZ, meter)?;
        }
        if target_state.uv > current.uv {
            step_voltage(hw, &mut current, target_state.uv, meter)?;
        }
        step_read_margin(hw, &mut current, target_state.read_margin, meter)?;
        if target_state.uv < current.uv {
            step_voltage(hw, &mut current, target_state.uv, meter)?;
        }
        if current.hz != target_state.hz {
            step_rate(hw, &mut current, target_state.hz, meter)?;
        }
    } else if target_state.uv > current.uv {
        step_voltage(hw, &mut current, target_state.uv, meter)?;
        if current.hz != target_state.hz {
            step_rate(hw, &mut current, target_state.hz, meter)?;
        }
    } else if target_state.uv < current.uv {
        if current.hz > target_state.hz {
            step_rate(hw, &mut current, target_state.hz, meter)?;
        }
        step_voltage(hw, &mut current, target_state.uv, meter)?;
        if current.hz != target_state.hz {
            step_rate(hw, &mut current, target_state.hz, meter)?;
        }
    } else if current.hz != target_state.hz {
        step_rate(hw, &mut current, target_state.hz, meter)?;
    }
    Ok(target)
}

const WINDOW_NS: u64 = 100_000_000;

#[derive(Default)]
struct Activity {
    // Physical occupancy survives a failed transition. The policy mask
    // is the subset admitted in the current suspension epoch only.
    running: u32,
    policy_running: u32,
    policy_busy_ns: u64,
    policy_completed: u64,
    last_ns: u64,
    busy_ns: [u64; 2],
    suspended: bool,
    suspension_epoch: u64,
    quarantined: bool,
    worker: Weak<()>,
    cached_opp: Option<OppSnapshot>,
    opp_seq: u64,
}

impl Activity {
    fn opp_flags(&self, live_hw: bool) -> u32 {
        let mut flags = 0u32;
        if live_hw {
            flags |= OPP_FLAG_LIVE_HW;
        }
        if self.suspended {
            flags |= OPP_FLAG_SUSPENDED;
        }
        if self.quarantined {
            flags |= OPP_FLAG_QUARANTINED;
        }
        if self.worker.strong_count() > 0 {
            flags |= OPP_FLAG_GOVERNOR_ACTIVE;
        }
        flags
    }

    fn record_opp(&mut self, state: State, max_hz: u32) -> OppSnapshot {
        self.opp_seq = self.opp_seq.wrapping_add(1);
        let snap = OppSnapshot {
            hz: state.hz,
            uv: state.uv,
            read_margin: state.read_margin,
            max_hz,
            seq: self.opp_seq,
            flags: self.opp_flags(false),
        };
        self.cached_opp = Some(snap);
        snap
    }

    fn bump_opp_metadata(&mut self) {
        self.opp_seq = self.opp_seq.wrapping_add(1);
        let seq = self.opp_seq;
        let flags = self.opp_flags(false);
        if let Some(cached) = &mut self.cached_opp {
            cached.seq = seq;
            cached.flags = flags;
        }
    }

    fn cached_opp_snapshot(&self) -> Option<OppSnapshot> {
        let mut snap = self.cached_opp?;
        snap.seq = self.opp_seq;
        snap.flags = self.opp_flags(false);
        Some(snap)
    }

    fn admission_epoch(&self) -> Result<u64, Error> {
        if self.quarantined {
            Err(Error::Quarantined)
        } else if self.suspended {
            Err(Error::PowerSuspended)
        } else {
            Ok(self.suspension_epoch)
        }
    }

    // All timestamps are read under the short meter lock. Charge precisely the
    // part of an in-flight job that falls before this event or sample boundary.
    fn advance(&mut self, now: u64) {
        let elapsed = now.saturating_sub(self.last_ns);
        self.last_ns = now;
        let core_ns = elapsed.saturating_mul(u64::from(self.policy_running.count_ones()));
        self.policy_busy_ns = self.policy_busy_ns.saturating_add(core_ns);
        for (index, busy) in self.busy_ns.iter_mut().enumerate() {
            if self.running & (1 << index) != 0 {
                *busy = busy.saturating_add(elapsed);
            }
        }
    }
}

/// Shared only for accounting, never held across a submission or a rail access.
pub(super) struct Meter {
    activity: RawSpinLock<Activity>,
    on_state_change: RawSpinLock<Option<Arc<dyn Fn() + Send + Sync>>>,
    clock: fn() -> u64,
}

pub(super) struct Execution {
    pub(super) completed: bool,
    meter: Arc<Meter>,
    mask: u32,
}

impl Drop for Execution {
    fn drop(&mut self) {
        let mut activity = self.meter.activity.lock();
        activity.advance((self.meter.clock)());
        // No successor can reuse these bits before this drop. A suspension
        // clears policy_running even for leases that outlive recovery.
        if self.completed && activity.policy_running & self.mask != 0 {
            activity.policy_completed = activity.policy_completed.saturating_add(1);
        }
        activity.policy_running &= !self.mask;
        activity.running &= !self.mask;
    }
}

impl Meter {
    // Admit one operation at a time. Quarantine cannot cancel in-flight I/O
    // and never waits for a clock or regulator transaction to complete.
    fn check_online(&self) -> Result<(), Error> {
        if self.activity.lock().quarantined {
            return Err(Error::Quarantined);
        }
        Ok(())
    }

    pub(super) fn set_state_change_hook(&self, hook: Arc<dyn Fn() + Send + Sync>) {
        *self.on_state_change.lock() = Some(hook);
    }

    fn notify_state_change(&self) {
        let hook = self.on_state_change.lock().clone();
        if let Some(hook) = hook {
            hook();
        }
    }

    pub(super) fn admission_epoch(&self) -> Result<u64, Error> {
        self.activity.lock().admission_epoch()
    }

    pub(super) fn begin(self: &Arc<Self>, mask: u32, epoch: u64) -> Result<Execution, Error> {
        let mut activity = self.activity.lock();
        if activity.admission_epoch()? != epoch {
            return Err(Error::PowerSuspended);
        }
        if mask == 0 || mask & !3 != 0 || mask & activity.running != 0 {
            return Err(Error::InvalidData);
        }
        activity.advance((self.clock)());
        activity.running |= mask;
        activity.policy_running |= mask;
        Ok(Execution {
            completed: false,
            meter: Arc::clone(self),
            mask,
        })
    }

    // Sample both counters and validity at one boundary. Unlike #47,
    // occupancy includes the current window's share of unfinished work.
    #[cfg(any(test, feature = "rk3576-cpufreq"))]
    pub(super) fn policy_sample(&self, cpu: usize) -> Option<crate::NpuActivity> {
        let mut activity = self.activity.lock();
        let epoch = activity.admission_epoch().ok()?;
        activity.advance((self.clock)());
        Some(crate::NpuActivity {
            cpu,
            epoch,
            completed: activity.policy_completed,
            busy_ns: activity.policy_busy_ns,
        })
    }

    /// Copy one generation under the activity lock without querying hardware.
    pub(super) fn cached_opp_snapshot(&self) -> Option<OppSnapshot> {
        self.activity.lock().cached_opp_snapshot()
    }

    pub(super) fn quarantine(&self) {
        let mut activity = self.activity.lock();
        if !activity.quarantined {
            activity.quarantined = true;
            activity.worker = Weak::new();
            activity.bump_opp_metadata();
        }
    }
}

/// A single worker owns this token. Dropping the task, including a cancelled
/// entry or an early return, expires the controller's weak registration.
pub struct GovernorWorker(Arc<()>);

pub(super) struct Governor<H> {
    hw: H,
    pub(super) meter: Arc<Meter>,
    worker: Weak<()>,
    point: Point,
    active: Point,
    max_hz: u32,
    previous_ns: u64,
    quiet: u8,
}

impl<H: Hardware> Governor<H> {
    #[cfg(test)]
    pub(super) fn new(hw: H, clock: fn() -> u64) -> Self {
        Self::with_max_hz(hw, clock, PEAK.hz)
    }

    pub(super) fn with_max_hz(hw: H, clock: fn() -> u64, max_hz: u32) -> Self {
        let mut activity = Activity::default();
        activity.record_opp(ACTIVE.state(), max_hz);
        Self {
            hw,
            meter: Arc::new(Meter {
                activity: RawSpinLock::new(activity),
                on_state_change: RawSpinLock::new(None),
                clock,
            }),
            worker: Weak::new(),
            point: ACTIVE,
            active: ACTIVE,
            max_hz,
            previous_ns: 0,
            quiet: 0,
        }
    }

    pub(super) fn read_state(&mut self) -> Result<State, Error> {
        let state = self.hw.read()?;
        if !is_valid_state(state, self.max_hz) {
            return Err(Error::InvalidData);
        }
        Ok(state)
    }

    pub(super) fn read(&mut self) -> Result<Point, Error> {
        self.read_state().map(State::point)
    }

    /// Reads `(hz, uv, read_margin)` in a single serialized hardware readback
    /// and tags the current transition generation and state flags.
    ///
    /// When the runtime is quarantined, hardware I/O is skipped and the last
    /// cached OPP snapshot is returned with `OPP_FLAG_QUARANTINED` set and
    /// `OPP_FLAG_LIVE_HW` clear.
    pub(super) fn snapshot(&mut self) -> Result<OppSnapshot, Error> {
        {
            let activity = self.meter.activity.lock();
            if activity.quarantined {
                return activity.cached_opp_snapshot().ok_or(Error::Quarantined);
            }
        }
        let state = self.read_state()?;
        let mut activity = self.meter.activity.lock();
        if activity.quarantined {
            return activity.cached_opp_snapshot().ok_or(Error::Quarantined);
        }
        let changed = activity.cached_opp.is_none_or(|cached| {
            cached.hz != state.hz
                || cached.uv != state.uv
                || cached.read_margin != state.read_margin
                || cached.max_hz != self.max_hz
        });
        if changed {
            activity.record_opp(state, self.max_hz);
        }
        Ok(OppSnapshot {
            hz: state.hz,
            uv: state.uv,
            read_margin: state.read_margin,
            max_hz: self.max_hz,
            seq: activity.opp_seq,
            flags: activity.opp_flags(true),
        })
    }

    fn switch(&mut self, target: Point, new_worker: bool) -> Result<(), Error> {
        let result = transition(&mut self.hw, target.hz, self.max_hz, &self.meter);
        // Commit under the same short lock as quarantine, after all I/O.
        let (outcome, state_changed) = {
            let mut activity = self.meter.activity.lock();
            if activity.quarantined {
                self.worker = Weak::new();
                activity.worker = Weak::new();
                return Err(Error::Quarantined);
            }
            match result {
                Ok(point) => {
                    self.point = point;
                    let was_suspended = activity.suspended;
                    activity.suspended = false;
                    activity.worker = self.worker.clone();
                    activity.record_opp(point.state(), self.max_hz);
                    // Repeated SetFreq calls must not starve an active window.
                    if new_worker {
                        self.previous_ns = (self.meter.clock)();
                        activity.advance(self.previous_ns);
                        activity.busy_ns = [0; 2];
                        self.quiet = 0;
                    }
                    (Ok(()), was_suspended)
                }
                Err(error) => {
                    // Leave the last confirmed safe ordering intact. Do not issue
                    // another write blindly or admit work until a validated request.
                    let mut changed = false;
                    if !activity.suspended {
                        // A successful restart clears the pause but never revives
                        // a request that was waiting when the rail failed.
                        activity.suspension_epoch = activity.suspension_epoch.wrapping_add(1);
                        activity.suspended = true;
                        // Admission stays closed until recovery. Leave the
                        // physical mask and rail governor accounting intact.
                        activity.policy_running = 0;
                        activity.policy_busy_ns = 0;
                        activity.policy_completed = 0;
                        changed = true;
                    }
                    self.worker = Weak::new();
                    activity.worker = Weak::new();
                    activity.bump_opp_metadata();
                    (Err(error), changed)
                }
            }
        };
        if state_changed {
            self.meter.notify_state_change();
        }
        outcome
    }

    pub(super) fn request(
        &mut self,
        hz: u32,
        spawn: impl FnOnce(GovernorWorker) -> Result<(), Error>,
    ) -> Result<u32, Error> {
        let target = Point::for_rate_within(hz, self.max_hz)?;
        self.meter.check_online()?;
        // The controller is exclusively borrowed until commit. A new task
        // cannot sample an incomplete policy. Allocation/publication failure
        // precedes the first hardware write and cannot change the old window.
        let new_worker = self.worker.strong_count() == 0;
        if new_worker {
            let token = Arc::new(());
            let registration = Arc::downgrade(&token);
            spawn(GovernorWorker(token))?;
            if registration.strong_count() == 0 {
                return Err(Error::NotFound);
            }
            self.worker = registration;
        }
        self.switch(target, new_worker)?;
        if target.hz > IDLE.hz {
            self.active = target;
            // Give an explicitly raised ceiling a fresh idle-downshift grace
            // period without disturbing the active sample window or busy time.
            self.quiet = 0;
        }
        Ok(hz)
    }

    pub(super) fn poll(&mut self, worker: &GovernorWorker) -> Result<(), Error> {
        if !self.worker.ptr_eq(&Arc::downgrade(&worker.0)) {
            return Err(Error::NotFound);
        }
        let (now, elapsed, busy) = {
            let mut activity = self.meter.activity.lock();
            if activity.quarantined {
                self.worker = Weak::new();
                return Err(Error::Quarantined);
            }
            let now = (self.meter.clock)();
            let elapsed = now.saturating_sub(self.previous_ns);
            if elapsed < WINDOW_NS {
                return Ok(());
            }
            self.previous_ns = now;
            activity.advance(now);
            (now, elapsed, core::mem::take(&mut activity.busy_ns))
        };

        // Both engines share one supply. A single busy engine is sufficient
        // to raise the common clock. Never double count overlapping work.
        let peak = busy[0].max(busy[1]);
        let target = if peak == 0 {
            self.quiet = self.quiet.saturating_add(1);
            (self.quiet >= 3).then_some(IDLE)
        } else {
            self.quiet = 0;
            (peak.saturating_mul(10) >= elapsed).then_some(self.active)
        };
        if let Some(point) = target
            && point != self.point
        {
            log::info!(
                "rknpu load t_ns={now} core_busy_ns={busy:?} window_ns={elapsed} target_hz={}",
                point.hz
            );
            self.switch(point, false)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::{
        super::{Admission, RKNPU_CORE_AUTO_MASK, RknpuType, tests::build_mock_runtime},
        *,
    };

    enum Fault {
        ReadFailures(usize),
        SecondWrite,
        FinalRead,
        QuarantineOnReadback(usize, Arc<Meter>),
    }

    struct Sequence {
        at: Point,
        writes: Vec<Point>,
        stale: bool,
        fault: Option<Fault>,
    }

    impl Sequence {
        fn write(&mut self, next: Point) -> Result<(), Error> {
            self.writes.push(next);
            if self.writes.len() == 2 && matches!(self.fault, Some(Fault::SecondWrite)) {
                return Err(Error::InvalidData);
            }
            if !self.stale {
                self.at = next;
            }
            Ok(())
        }
    }

    impl Hardware for Sequence {
        fn read(&mut self) -> Result<State, Error> {
            if let Some(Fault::ReadFailures(left)) = &mut self.fault
                && *left != 0
            {
                *left -= 1;
                return Err(Error::PowerRead);
            }
            if self.writes.len() == 2 && matches!(self.fault, Some(Fault::FinalRead)) {
                return Err(Error::InvalidData);
            }
            if let Some(Fault::QuarantineOnReadback(n, meter)) = &self.fault
                && self.writes.len() == *n
            {
                meter.quarantine();
            }
            Ok(State {
                hz: self.at.hz,
                uv: self.at.uv,
                read_margin: 2,
            })
        }

        fn set_voltage(&mut self, uv: u32) -> Result<(), Error> {
            self.write(Point { uv, ..self.at })
        }

        fn set_read_margin(&mut self, _read_margin: u32) -> Result<(), Error> {
            unreachable!("Sequence only tests read-margin-invariant 700/800 MHz OPPs")
        }

        fn set_rate(&mut self, hz: u32) -> Result<(), Error> {
            self.write(Point { hz, ..self.at })
        }
    }

    #[test]
    fn only_the_initial_regulator_read_can_retry_once() {
        let mut control = governor();
        control.hw.fault = Some(Fault::ReadFailures(2));
        assert_eq!(
            transition(&mut control.hw, IDLE.hz, PEAK.hz, &control.meter),
            Err(Error::PowerRead)
        );
        assert!(control.hw.writes.is_empty());
        control.hw.fault = Some(Fault::ReadFailures(1));
        assert_eq!(
            transition(&mut control.hw, IDLE.hz, PEAK.hz, &control.meter),
            Ok(IDLE)
        );
        assert_eq!(control.hw.writes.len(), 2);
    }

    #[test]
    fn both_directions_require_confirmed_headroom_before_the_second_write() {
        let meter = governor().meter;
        let mid = Point {
            hz: IDLE.hz,
            uv: ACTIVE.uv,
        };
        for (from, to) in [(IDLE, ACTIVE), (ACTIVE, IDLE)] {
            let mut seq = Sequence {
                at: from,
                writes: Vec::new(),
                stale: false,
                fault: None,
            };
            assert_eq!(
                transition(&mut seq, 750_000_000, PEAK.hz, &meter),
                Err(Error::InvalidData)
            );
            assert!(seq.writes.is_empty());
            assert_eq!(transition(&mut seq, to.hz, PEAK.hz, &meter), Ok(to));
            assert_eq!(seq.writes, [mid, to]);
            seq.stale = true;
            seq.writes.clear();
            assert_eq!(
                transition(&mut seq, from.hz, PEAK.hz, &meter),
                Err(Error::InvalidData)
            );
            assert_eq!(seq.writes, [mid]);
            seq.at = mid;
            seq.stale = false;
            seq.writes.clear();
            assert_eq!(transition(&mut seq, from.hz, PEAK.hz, &meter), Ok(from));
            assert_eq!(seq.writes, [from]);
        }
    }

    extern crate std;

    std::thread_local! {
        static NOW: core::cell::Cell<u64> = const { core::cell::Cell::new(0) };
    }

    fn clock() -> u64 {
        NOW.get()
    }

    fn governor() -> Governor<Sequence> {
        NOW.set(0);
        Governor::new(
            Sequence {
                at: ACTIVE,
                writes: Vec::new(),
                stale: false,
                fault: None,
            },
            clock,
        )
    }

    fn start(control: &mut Governor<Sequence>, point: Point) -> GovernorWorker {
        let mut handle = None;
        assert_eq!(
            control.request(point.hz, |worker| {
                handle = Some(worker);
                Ok(())
            }),
            Ok(point.hz)
        );
        handle.expect("a stopped worker must restart")
    }

    use super::super::{
        RknpuRuntime, sample_policy_activity,
        tests::{MockMmioPage, single_core_submit},
    };
    use crate::NpuActivity;

    struct PolicyRig {
        rt: Arc<RknpuRuntime>,
        pages: Vec<alloc::boxed::Box<MockMmioPage>>,
    }

    impl PolicyRig {
        fn new(
            after_execution: Option<fn(&RknpuRuntime)>,
        ) -> (Self, Governor<Sequence>, GovernorWorker) {
            let (mut rt, pages) = build_mock_runtime(RknpuType::Rk3576, Vec::new());
            let mut control = governor();
            let runtime = Arc::get_mut(&mut rt).unwrap();
            runtime.meter = Some(control.meter.clone());
            runtime.after_execution = after_execution;
            rt.attach_meter(&control.meter);
            let worker = start(&mut control, ACTIVE);
            control.meter.activity.lock().suspension_epoch = 7;
            (Self { rt, pages }, control, worker)
        }

        fn read(&self) -> NpuActivity {
            policy_read(&self.rt).unwrap()
        }

        fn resume(&self, control: &mut Governor<Sequence>) -> GovernorWorker {
            NOW.set(98_000_000);
            control.hw.stale = true;
            assert_eq!(
                control.request(IDLE.hz, |_| unreachable!()),
                Err(Error::InvalidData)
            );
            assert!(policy_read(&self.rt).is_none());
            NOW.set(99_000_000);
            control.hw.stale = false;
            let worker = start(control, ACTIVE);
            NOW.set(WINDOW_NS);
            let base = self.read();
            assert_eq!((base.epoch, base.completed, base.busy_ns), (8, 0, 0));
            worker
        }

        fn submit(&self, core: usize, mut during: impl FnMut()) {
            let (mut args, mut tasks) = single_core_submit(1 << core, 1000, 0);
            self.rt
                .submit_with_clock(&mut args, &mut tasks, false, clock, &mut || {
                    during();
                    self.pages[core].set_interrupt_status(1);
                })
                .unwrap();
            self.pages[core].set_interrupt_status(0);
        }

        fn burst(&self, core: usize, jobs: usize, ns: u64) {
            for _ in 0..jobs {
                self.submit(core, || NOW.set(clock() + ns));
            }
        }
    }

    fn policy_read(rt: &RknpuRuntime) -> Option<NpuActivity> {
        sample_policy_activity(rt, 4, || {})
    }

    fn check_window(old: NpuActivity, new: NpuActivity, jobs: u64, busy: u64) {
        assert_eq!((old.cpu, new.cpu, old.epoch, new.epoch), (4, 4, 8, 8));
        assert_eq!(
            (new.completed - old.completed, new.busy_ns - old.busy_ns),
            (jobs, busy)
        );
    }

    fn crossing_window(crossing: bool) -> (PolicyRig, NpuActivity, NpuActivity) {
        let (rig, mut ctl, mut worker) = PolicyRig::new(None);
        let mut base = rig.read();
        let mut resume = || {
            worker = rig.resume(&mut ctl);
            base = rig.read();
        };
        NOW.set(40_000_000);
        if !crossing {
            resume();
        }
        rig.submit(0, || {
            if crossing {
                resume();
            }
            NOW.set(101_000_000);
        });
        rig.burst(0, 31, 100_000);
        assert_eq!(clock(), 104_100_000);
        NOW.set(2 * WINDOW_NS);
        let end = rig.read();
        // #47 retains the full released lease even across the pause.
        let stats = rig.rt.telemetry_snapshot();
        assert_eq!(stats.submit_ok, 32);
        assert_eq!(
            stats.per_core_busy_ns[0],
            if crossing { 64_100_000 } else { 4_100_000 }
        );
        (rig, base, end)
    }

    #[test]
    fn policy_window_crossing_and_control() {
        for crossing in [false, true] {
            let (_, base, end) = crossing_window(crossing);
            if crossing {
                check_window(base, end, 31, 3_100_000);
            } else {
                check_window(base, end, 32, 4_100_000);
            }
        }
    }

    #[test]
    fn policy_window_next_full_period_recovers() {
        let (rig, _, base) = crossing_window(true);
        rig.burst(0, 32, 1_562_500);
        NOW.set(3 * WINDOW_NS);
        let end = rig.read();
        check_window(base, end, 32, 50_000_000);
        assert_eq!((end.completed, end.busy_ns), (63, 53_100_000));
    }

    #[test]
    fn policy_window_other_core_can_boost_while_old_core_runs() {
        let (rig, mut ctl, mut worker) = PolicyRig::new(None);
        NOW.set(40_000_000);
        let mut base = rig.read();
        rig.submit(0, || {
            worker = rig.resume(&mut ctl);
            base = rig.read();
            rig.burst(1, 32, 1_562_500);
            NOW.set(2 * WINDOW_NS);
            assert_eq!(ctl.meter.activity.lock().running, 1);
            check_window(base, rig.read(), 32, 50_000_000);
        });
        assert_eq!(ctl.meter.activity.lock().running, 0);
        check_window(base, rig.read(), 32, 50_000_000);
        assert_eq!(
            rig.rt.telemetry_snapshot().per_core_busy_ns,
            [160_000_000, 50_000_000, 0]
        );
    }

    #[test]
    fn policy_window_preempt_after_execution_before_telemetry() {
        fn paused(rt: &RknpuRuntime) {
            let snap = policy_read(rt).unwrap();
            assert_eq!(rt.telemetry_snapshot().per_core_busy_ns[0], 0);
            assert_eq!(
                (snap.epoch, snap.completed, snap.busy_ns),
                (8, 1, 50_000_000)
            );
        }
        fn paused_old(rt: &RknpuRuntime) {
            let snap = policy_read(rt).unwrap();
            assert_eq!(rt.telemetry_snapshot().per_core_busy_ns[0], 0);
            assert_eq!((snap.epoch, snap.completed, snap.busy_ns), (8, 0, 0));
        }
        let (old, mut control, mut worker) = PolicyRig::new(Some(paused_old));
        NOW.set(40_000_000);
        old.submit(0, || {
            worker = old.resume(&mut control);
            NOW.set(101_000_000);
        });
        let after_release = old.read();
        assert_eq!((after_release.completed, after_release.busy_ns), (0, 0));
        assert_eq!(old.rt.telemetry_snapshot().per_core_busy_ns[0], 61_000_000);

        let (rig, mut ctl, _first) = PolicyRig::new(Some(paused));
        let _worker = rig.resume(&mut ctl);
        let base = rig.read();
        rig.burst(0, 1, 50_000_000);
        NOW.set(2 * WINDOW_NS);
        check_window(base, rig.read(), 1, 50_000_000);
    }

    #[test]
    fn policy_window_continuous_work_needs_no_drain() {
        let (rig, mut ctl, mut worker) = PolicyRig::new(None);
        NOW.set(40_000_000);
        rig.submit(0, || {
            worker = rig.resume(&mut ctl);
            let base = rig.read();
            rig.burst(1, 32, 3_000_000);
            let mut mid = base;
            // The 33rd job straddles the sample, with no idle core pair.
            rig.submit(1, || {
                NOW.set(2 * WINDOW_NS);
                assert_eq!(ctl.meter.activity.lock().running, 3);
                mid = rig.read();
                check_window(base, mid, 32, WINDOW_NS);
                NOW.set(201_000_000);
            });
            rig.burst(1, 31, 3_000_000);
            NOW.set(3 * WINDOW_NS);
            let end = rig.read();
            check_window(mid, end, 32, 94_000_000);
        });
    }

    #[test]
    fn policy_activity_rejects_resume_between_epoch_and_counters() {
        let (rig, mut control, _worker) = PolicyRig::new(None);
        let initial = rig.read();
        assert_eq!(
            (initial.epoch, initial.completed, initial.busy_ns),
            (7, 0, 0)
        );
        rig.burst(0, 30, 1_600_000);
        rig.burst(0, 1, 1_900_000);
        let mixed = sample_policy_activity(&rig.rt, 4, || {
            let _worker = rig.resume(&mut control);
            rig.burst(0, 1, 100_000);
        });
        assert!(mixed.is_none(), "mixed epoch sample: {mixed:?}");
        let fresh = rig.read();
        assert_eq!(
            (fresh.epoch, fresh.completed, fresh.busy_ns),
            (8, 1, 100_000)
        );
        let stats = rig.rt.telemetry_snapshot();
        assert_eq!(
            (stats.submit_ok, stats.per_core_busy_ns[0]),
            (32, 50_000_000)
        );
        rig.rt.quarantine();
        assert!(policy_read(&rig.rt).is_none());
    }

    #[test]
    fn suspension_wins_over_contention_and_queue_deadline() {
        let (mut rt, _pages) = build_mock_runtime(RknpuType::Rk3576, Vec::new());
        let mut control = governor();
        Arc::get_mut(&mut rt).unwrap().meter = Some(control.meter.clone());
        let _worker = start(&mut control, ACTIVE);
        let _holder = rt.acquire_cores(1, true, 0, clock, &mut || {}).unwrap();
        let mut metrics = Admission::default();
        let queued = rt.acquire_measured(
            1,
            false,
            1,
            clock,
            &mut || {
                control.hw.stale = true;
                assert_eq!(
                    control.request(IDLE.hz, |_| unreachable!()),
                    Err(Error::InvalidData)
                );
                NOW.set(1_000_000);
            },
            &mut metrics,
        );
        assert!(matches!(queued, Err(Error::PowerSuspended)));
        assert!(metrics.queued && !metrics.queue_timeout);
        for mask in [1, 2] {
            assert!(matches!(
                rt.acquire_cores(mask, true, 0, clock, &mut || {}),
                Err(Error::PowerSuspended)
            ));
        }
        assert_eq!(rt.telemetry_snapshot().busy_rejects, 0);
        assert_eq!(rt.telemetry_snapshot().wait_ns_total, 1_000_000);
    }

    #[test]
    fn reservation_invalidated_before_lease_does_not_leak_or_count_a_job() {
        let (mut rt, _pages) = build_mock_runtime(RknpuType::Rk3576, Vec::new());
        let mut control = governor();
        Arc::get_mut(&mut rt).unwrap().meter = Some(control.meter.clone());
        let _worker = start(&mut control, ACTIVE);
        let epoch = rt.admission_epoch().unwrap();
        let reserved = rt
            .try_claim_locked(&mut rt.scheduler.lock(), 1, None, epoch)
            .unwrap();
        control.hw.stale = true;
        assert_eq!(
            control.request(IDLE.hz, |_| unreachable!()),
            Err(Error::InvalidData)
        );
        control.hw.stale = false;
        let _restarted = start(&mut control, ACTIVE);
        assert!(matches!(
            rt.build_lease(rt.scheduler.lock(), reserved, 0, epoch, clock),
            Err(Error::PowerSuspended)
        ));
        assert_eq!(rt.telemetry_snapshot().submit_total, 0);
        let _fresh = rt.acquire_cores(1, true, 0, clock, &mut || {}).unwrap();
        assert_eq!(rt.telemetry_snapshot().submit_total, 1);
    }

    #[test]
    fn review_new_same_core_request_before_stale_thread_resumes() {
        let (mut rt, _pages) = build_mock_runtime(RknpuType::Rk3576, Vec::new());
        let mut control = governor();
        Arc::get_mut(&mut rt).unwrap().meter = Some(control.meter.clone());
        let _worker = start(&mut control, ACTIVE);
        let epoch = rt.admission_epoch().unwrap();
        let reserved = rt
            .try_claim_locked(&mut rt.scheduler.lock(), 1, None, epoch)
            .unwrap();
        control.hw.stale = true;
        assert_eq!(
            control.request(IDLE.hz, |_| unreachable!()),
            Err(Error::InvalidData)
        );
        control.hw.stale = false;
        let _restarted = start(&mut control, ACTIVE);
        // Keep the old caller paused until the new caller has tried to claim the core.
        let fresh = rt.acquire_cores(1, true, 0, clock, &mut || {});
        assert!(matches!(
            rt.build_lease(rt.scheduler.lock(), reserved, 0, epoch, clock),
            Err(Error::PowerSuspended)
        ));
        let fresh = fresh.expect("stale reservation blocked a fresh same-core request");
        assert_eq!(rt.telemetry_snapshot().submit_total, 1);
        assert!(matches!(
            rt.acquire_cores(1, true, 0, clock, &mut || {}),
            Err(Error::Busy)
        ));
        drop(fresh);
        assert!(rt.acquire_cores(1, true, 0, clock, &mut || {}).is_ok());
    }

    #[test]
    fn recovery_excludes_stale_fixed_and_auto_waiters_without_bypassing_live_ones() {
        for mask in [1, RKNPU_CORE_AUTO_MASK] {
            for fault in [false, true] {
                let (mut rt, _pages) = build_mock_runtime(RknpuType::Rk3576, Vec::new());
                let mut control = governor();
                Arc::get_mut(&mut rt).unwrap().meter = Some(control.meter.clone());
                let _worker = start(&mut control, ACTIVE);
                let mut holder = Some(rt.acquire_cores(1, true, 0, clock, &mut || {}).unwrap());
                let _peer = rt.acquire_cores(2, true, 0, clock, &mut || {}).unwrap();
                let old = rt.acquire_cores(mask, false, 10, clock, &mut || {
                    if fault {
                        control.hw.stale = true;
                        assert_eq!(
                            control.request(IDLE.hz, |_| unreachable!()),
                            Err(Error::InvalidData)
                        );
                        control.hw.stale = false;
                        let _new = start(&mut control, ACTIVE);
                    }
                    drop(holder.take().unwrap());
                    let fresh = rt.acquire_cores(1, true, 0, clock, &mut || {});
                    if fault {
                        assert!(fresh.is_ok(), "stale waiter blocked a free core");
                    } else {
                        assert!(matches!(fresh, Err(Error::Busy)));
                    }
                });
                if fault {
                    assert!(matches!(old, Err(Error::PowerSuspended)));
                } else {
                    assert!(old.is_ok());
                }
                drop(old);
                assert!(rt.acquire_cores(1, true, 0, clock, &mut || {}).is_ok());
            }
        }
    }

    #[test]
    fn overlapping_load_is_charged_per_core_across_sample_boundaries() {
        let mut control = governor();
        let worker = start(&mut control, IDLE);
        let first = control.meter.begin(1, 0).unwrap();
        let second = control.meter.begin(2, 0).unwrap();
        NOW.set(6 * WINDOW_NS / 100);
        drop((first, second));
        NOW.set(WINDOW_NS);
        control.poll(&worker).unwrap();
        // Two overlapping 6% loads do not reach the 10% per-core threshold.
        assert_eq!(control.read(), Ok(IDLE));

        let running = control.meter.begin(2, 0).unwrap();
        for window in 2..=7 {
            NOW.set(window * WINDOW_NS);
            control.poll(&worker).unwrap();
            assert_eq!(control.read(), Ok(ACTIVE));
            assert_eq!(control.previous_ns, clock());
        }
        drop(running);
        for window in 8..=9 {
            NOW.set(window * WINDOW_NS);
            control.poll(&worker).unwrap();
            assert_eq!(control.read(), Ok(ACTIVE));
        }
        let running = control.meter.begin(1, 0).unwrap();
        NOW.set(10 * WINDOW_NS);
        drop(running);
        for window in 10..=13 {
            NOW.set(window * WINDOW_NS);
            control.poll(&worker).unwrap();
            assert_eq!(control.read(), Ok(if window == 13 { IDLE } else { ACTIVE }));
        }
    }

    #[test]
    fn repeated_requests_preserve_busy_time_and_the_sample_deadline() {
        let mut control = governor();
        let worker = start(&mut control, IDLE);
        let _running = control.meter.begin(2, 0).unwrap();
        for tick in 1..=6 {
            NOW.set(tick * WINDOW_NS / 2);
            control
                .request(IDLE.hz, |_| panic!("duplicate worker"))
                .unwrap();
            if tick % 2 == 0 {
                control.poll(&worker).unwrap();
                assert_eq!(control.previous_ns, clock());
                assert_eq!(control.read(), Ok(ACTIVE));
            }
        }
    }

    #[test]
    fn quarantine_during_either_readback_stops_the_transition_and_retires_the_worker() {
        for (from, to) in [(IDLE, ACTIVE), (ACTIVE, IDLE)] {
            for n in [1, 2] {
                let mut control = governor();
                let old = start(&mut control, from);
                control.hw.writes.clear();
                control.hw.fault = Some(Fault::QuarantineOnReadback(n, Arc::clone(&control.meter)));
                assert_eq!(
                    control.request(to.hz, |_| panic!("duplicate worker")),
                    Err(Error::Quarantined)
                );
                assert_eq!(control.hw.writes.len(), n);
                assert_eq!(control.point, from);
                assert_eq!(control.poll(&old), Err(Error::NotFound));
                assert!(matches!(control.meter.begin(1, 0), Err(Error::Quarantined)));
            }
        }
    }

    #[test]
    fn failed_second_write_or_final_read_requires_a_fresh_verified_restart() {
        let mid = Point {
            hz: IDLE.hz,
            uv: ACTIVE.uv,
        };
        for (from, to) in [(IDLE, ACTIVE), (ACTIVE, IDLE)] {
            for (failure, actual) in [(Fault::SecondWrite, mid), (Fault::FinalRead, to)] {
                let mut control = governor();
                let old = start(&mut control, from);
                control.hw.writes.clear();
                control.hw.fault = Some(failure);
                assert_eq!(
                    control.request(to.hz, |_| panic!("duplicate worker")),
                    Err(Error::InvalidData)
                );
                assert_eq!(control.hw.writes, [mid, to]);
                assert_eq!(control.hw.at, actual);
                assert_eq!(control.point, from);
                assert!(matches!(
                    control.meter.begin(1, 0),
                    Err(Error::PowerSuspended)
                ));
                assert_eq!(control.poll(&old), Err(Error::NotFound));

                control.hw.fault = None;
                control.hw.writes.clear();
                let worker = start(&mut control, to);
                if actual == mid {
                    assert_eq!(control.hw.writes, [to]);
                } else {
                    assert!(control.hw.writes.is_empty());
                }
                assert_eq!(control.read(), Ok(to));
                let epoch = control.meter.admission_epoch().unwrap();
                drop(control.meter.begin(3, epoch).unwrap());
                control.poll(&worker).unwrap();
            }
        }
    }

    #[test]
    fn failed_publication_preserves_the_previous_opp_and_policy() {
        let mut control = governor();
        let worker = start(&mut control, ACTIVE);
        NOW.set(WINDOW_NS);
        control.poll(&worker).unwrap();
        drop(worker);
        NOW.set(2 * WINDOW_NS);
        assert_eq!(
            control.request(IDLE.hz, |_| Err(Error::NoMemory)),
            Err(Error::NoMemory)
        );
        assert_eq!(control.request(IDLE.hz, |_| Ok(())), Err(Error::NotFound));
        assert!(control.hw.writes.is_empty());
        assert_eq!(control.read(), Ok(ACTIVE));
        assert_eq!(control.previous_ns, WINDOW_NS);
        assert_eq!(control.quiet, 1);
        let _restarted = start(&mut control, IDLE);
        assert_eq!(control.read(), Ok(IDLE));
    }

    #[test]
    fn poll_fault_retires_the_worker_and_requires_a_verified_restart() {
        let mut control = governor();
        let old = start(&mut control, IDLE);
        assert_eq!(
            control.request(IDLE.hz, |_| panic!("duplicate worker")),
            Ok(IDLE.hz)
        );
        let running = control.meter.begin(1, 0).unwrap();
        control.hw.stale = true;
        NOW.set(WINDOW_NS);
        assert_eq!(control.poll(&old), Err(Error::InvalidData));
        drop(running);
        assert!(matches!(
            control.meter.begin(1, 0),
            Err(Error::PowerSuspended)
        ));

        control.hw.stale = false;
        let worker = start(&mut control, ACTIVE);
        assert_eq!(control.poll(&old), Err(Error::NotFound));
        drop(old);
        control.poll(&worker).unwrap();
        let epoch = control.meter.admission_epoch().unwrap();
        drop(control.meter.begin(3, epoch).unwrap());
        control.meter.quarantine();
        assert_eq!(control.poll(&worker), Err(Error::Quarantined));
        assert_eq!(
            control.request(IDLE.hz, |_| panic!("terminal device")),
            Err(Error::Quarantined)
        );
    }

    enum StepFault {
        WriteFailAt(usize),
        ReadFailAt(usize, Error),
        StaleWriteAt(usize),
        QuarantineAtRead(usize, Arc<Meter>),
    }

    struct RailAndMarginHw {
        at: State,
        events: Vec<&'static str>,
        writes: usize,
        fault: Option<StepFault>,
    }

    impl RailAndMarginHw {
        fn new(at: Point) -> Self {
            Self::from_state(at.state())
        }

        fn from_state(at: State) -> Self {
            Self {
                at,
                events: Vec::new(),
                writes: 0,
                fault: None,
            }
        }

        fn required_uv(hz: u32) -> u32 {
            if hz == INTERMEDIATE_HZ {
                725_000
            } else {
                OPPS.into_iter()
                    .find(|opp| opp.hz == hz)
                    .expect("qualified rate")
                    .uv
            }
        }

        fn begin_write(&mut self) -> Result<bool, Error> {
            self.writes += 1;
            match self.fault {
                Some(StepFault::WriteFailAt(n)) if self.writes == n => Err(Error::InvalidData),
                Some(StepFault::StaleWriteAt(n)) if self.writes == n => Ok(false),
                _ => Ok(true),
            }
        }
    }

    impl Hardware for RailAndMarginHw {
        fn read(&mut self) -> Result<State, Error> {
            match &self.fault {
                Some(StepFault::ReadFailAt(n, err)) if self.writes == *n => return Err(*err),
                Some(StepFault::QuarantineAtRead(n, meter)) if self.writes == *n => {
                    meter.quarantine();
                }
                _ => {}
            }
            Ok(self.at)
        }

        fn set_voltage(&mut self, uv: u32) -> Result<(), Error> {
            assert!(
                OPPS.into_iter().any(|opp| opp.uv == uv),
                "unqualified rail voltage {uv}"
            );
            assert!(
                uv >= Self::required_uv(self.at.hz),
                "under-volted clock {} Hz on {uv} uV",
                self.at.hz
            );
            if uv < SRAM_RM1_MIN_UV {
                assert_eq!(
                    self.at.read_margin, 2,
                    "cannot lower rail to {uv} uV while SRAM read margin is {}",
                    self.at.read_margin
                );
            }
            let event = if uv > self.at.uv {
                "volt_up"
            } else {
                "volt_down"
            };
            self.events.push(event);
            if self.begin_write()? {
                self.at.uv = uv;
            }
            Ok(())
        }

        fn set_read_margin(&mut self, read_margin: u32) -> Result<(), Error> {
            assert!(matches!(read_margin, 1 | 2));
            assert_eq!(
                self.at.hz, INTERMEDIATE_HZ,
                "SRAM read margin must only change at {INTERMEDIATE_HZ} Hz, got {} Hz",
                self.at.hz
            );
            assert!(
                self.at.uv >= SRAM_RM1_MIN_UV,
                "SRAM read margin must only toggle on >= {SRAM_RM1_MIN_UV} uV rail, got {} uV",
                self.at.uv
            );
            let event = match (self.at.read_margin, read_margin) {
                (2, 1) => "rm_2_to_1",
                (1, 2) => "rm_1_to_2",
                _ => panic!(
                    "unexpected read-margin write {} -> {read_margin}",
                    self.at.read_margin
                ),
            };
            self.events.push(event);
            if self.begin_write()? {
                self.at.read_margin = read_margin;
            }
            Ok(())
        }

        fn set_rate(&mut self, hz: u32) -> Result<(), Error> {
            assert!(
                self.at.uv >= Self::required_uv(hz),
                "insufficient rail {} uV for {hz} Hz",
                self.at.uv
            );
            if hz == PEAK.hz {
                assert_eq!(self.at.read_margin, 1, "PEAK requires SRAM read margin 1");
            }
            let event = if hz == INTERMEDIATE_HZ {
                "rate_300m"
            } else {
                "rate"
            };
            self.events.push(event);
            if self.begin_write()? {
                self.at.hz = hz;
            }
            Ok(())
        }
    }

    #[test]
    fn transitions_across_all_qualified_opps_respect_intermediate_threshold_and_margin_order() {
        let meter = governor().meter;
        let mut hw = RailAndMarginHw::new(IDLE);
        for target in [
            ACTIVE, HIGH, PEAK, HIGH, ACTIVE, IDLE, PEAK, IDLE, HIGH, PEAK, ACTIVE,
        ] {
            hw.events.clear();
            let before = hw.at;
            assert_eq!(transition(&mut hw, target.hz, PEAK.hz, &meter), Ok(target));
            assert_eq!(hw.at, target.state());
            if before.read_margin == 2 && target.read_margin() == 1 {
                assert_eq!(hw.events, ["rate_300m", "volt_up", "rm_2_to_1", "rate"]);
            } else if before.read_margin == 1 && target.read_margin() == 2 {
                assert_eq!(hw.events, ["rate_300m", "rm_1_to_2", "volt_down", "rate"]);
            } else if target.uv > before.uv {
                assert_eq!(hw.events, ["volt_up", "rate"]);
            } else if target.uv < before.uv {
                assert_eq!(hw.events, ["rate", "volt_down"]);
            } else {
                assert!(hw.events.is_empty());
            }
        }
    }

    #[test]
    fn mid_transition_faults_across_855mv_boundary_are_observable_and_recoverable() {
        let transitions = [
            (IDLE, PEAK),
            (ACTIVE, PEAK),
            (HIGH, PEAK),
            (PEAK, IDLE),
            (PEAK, ACTIVE),
            (PEAK, HIGH),
        ];
        for (from, to) in transitions {
            for step in 1..=4 {
                for kind in 0..3 {
                    for recovery in OPPS {
                        let fault = match kind {
                            0 => StepFault::WriteFailAt(step),
                            1 => StepFault::ReadFailAt(step, Error::PowerRead),
                            _ => StepFault::StaleWriteAt(step),
                        };
                        let mut hw = RailAndMarginHw::new(from);
                        hw.fault = Some(fault);
                        let mut control = Governor::with_max_hz(hw, clock, PEAK.hz);
                        let mut failed = None;
                        let result = control.request(to.hz, |token| {
                            failed = Some(token);
                            Ok(())
                        });
                        assert!(result.is_err(), "expected fault for {from:?} -> {to:?}");
                        drop(failed);
                        assert!(matches!(
                            control.meter.admission_epoch(),
                            Err(Error::PowerSuspended)
                        ));
                        // Verify the exact (300 MHz, 875 mV, rm=2) intermediate states at the
                        // critical 855 mV boundary fault points are observable and never lock up.
                        let expected_mid = State {
                            hz: INTERMEDIATE_HZ,
                            uv: PEAK.uv,
                            read_margin: 2,
                        };
                        if matches!(
                            control.hw.fault,
                            Some(StepFault::WriteFailAt(3) | StepFault::ReadFailAt(2, _))
                        ) {
                            assert_eq!(control.hw.at, expected_mid);
                            control.hw.fault = None;
                            assert_eq!(control.read(), Ok(expected_mid.point()));
                        } else {
                            control.hw.fault = None;
                            assert!(control.read().is_ok());
                        }

                        control.hw.writes = 0;
                        control.hw.events.clear();
                        let mut worker = None;
                        assert_eq!(
                            control.request(recovery.hz, |token| {
                                worker = Some(token);
                                Ok(())
                            }),
                            Ok(recovery.hz)
                        );
                        assert_eq!(control.hw.at, recovery.state());
                        assert_eq!(control.read(), Ok(recovery));
                        let epoch = control.meter.admission_epoch().unwrap();
                        drop(control.meter.begin(3, epoch).unwrap());
                        control.poll(&worker.unwrap()).unwrap();
                    }
                }
            }
        }
    }

    #[test]
    fn high_voltage_sub_peak_states_recover_safely_and_unsafe_states_are_rejected() {
        let meter = governor().meter;
        // Safe recoverable intermediate states on the 875 mV rail at <= 900 MHz.
        for hz in [INTERMEDIATE_HZ, IDLE.hz, ACTIVE.hz, HIGH.hz] {
            for rm in [1, 2] {
                for target in OPPS {
                    let mut hw = RailAndMarginHw::from_state(State {
                        hz,
                        uv: PEAK.uv,
                        read_margin: rm,
                    });
                    assert_eq!(transition(&mut hw, target.hz, PEAK.hz, &meter), Ok(target));
                    assert_eq!(hw.at, target.state());
                }
            }
        }

        // Electrically unsafe or unqualified states must fail closed with zero writes.
        let unsafe_cases = [
            (
                State {
                    hz: PEAK.hz,
                    uv: PEAK.uv,
                    read_margin: 2,
                },
                PEAK.hz,
            ),
            (
                State {
                    hz: PEAK.hz,
                    uv: HIGH.uv,
                    read_margin: 1,
                },
                PEAK.hz,
            ),
            (
                State {
                    hz: IDLE.hz,
                    uv: IDLE.uv,
                    read_margin: 1,
                },
                PEAK.hz,
            ),
            (
                State {
                    hz: INTERMEDIATE_HZ,
                    uv: IDLE.uv,
                    read_margin: 1,
                },
                PEAK.hz,
            ),
            (
                State {
                    hz: ACTIVE.hz,
                    uv: IDLE.uv,
                    read_margin: 2,
                },
                PEAK.hz,
            ),
            (
                State {
                    hz: HIGH.hz,
                    uv: ACTIVE.uv,
                    read_margin: 2,
                },
                PEAK.hz,
            ),
            (
                State {
                    hz: IDLE.hz,
                    uv: PEAK.uv,
                    read_margin: 3,
                },
                PEAK.hz,
            ),
            (
                State {
                    hz: INTERMEDIATE_HZ,
                    uv: ACTIVE.uv,
                    read_margin: 2,
                },
                ACTIVE.hz,
            ),
            (
                State {
                    hz: HIGH.hz,
                    uv: HIGH.uv,
                    read_margin: 2,
                },
                ACTIVE.hz,
            ),
        ];
        for (bad_state, max_hz) in unsafe_cases {
            let mut hw = RailAndMarginHw::from_state(bad_state);
            assert_eq!(
                transition(&mut hw, IDLE.hz, max_hz, &meter),
                Err(Error::InvalidData),
                "state {bad_state:?} with max_hz={max_hz} must be rejected"
            );
            assert!(hw.events.is_empty());
            let mut control = Governor::with_max_hz(hw, clock, max_hz);
            assert_eq!(control.read(), Err(Error::InvalidData));
        }
    }

    #[test]
    fn governor_active_target_resets_quiet_on_explicit_upshift_and_respects_max_hz() {
        NOW.set(0);
        let mut control = Governor::with_max_hz(RailAndMarginHw::new(ACTIVE), clock, PEAK.hz);
        let mut worker = None;
        assert_eq!(
            control.request(PEAK.hz, |token| {
                worker = Some(token);
                Ok(())
            }),
            Ok(PEAK.hz)
        );
        let worker = worker.unwrap();
        // Three idle windows drop to IDLE (700 MHz) and saturate quiet >= 3.
        for w in 1..=4 {
            NOW.set(w * WINDOW_NS);
            control.poll(&worker).unwrap();
        }
        assert_eq!(control.read(), Ok(IDLE));
        assert!(control.quiet >= 3);

        // An explicit upshift after idle saturation resets quiet without moving
        // previous_ns, so the immediately following poll does not drop back to IDLE.
        NOW.set(4 * WINDOW_NS + WINDOW_NS / 2);
        assert_eq!(
            control.request(HIGH.hz, |_| panic!("duplicate worker")),
            Ok(HIGH.hz)
        );
        assert_eq!(control.read(), Ok(HIGH));
        assert_eq!(control.quiet, 0);
        assert_eq!(control.previous_ns, 4 * WINDOW_NS);

        for w in 5..=6 {
            NOW.set(w * WINDOW_NS);
            control.poll(&worker).unwrap();
            assert_eq!(control.read(), Ok(HIGH));
        }
        // Only the third quiet window after the explicit request drops to IDLE.
        NOW.set(7 * WINDOW_NS);
        control.poll(&worker).unwrap();
        assert_eq!(control.read(), Ok(IDLE));

        // Sustained load returns to the updated active ceiling (HIGH = 900 MHz).
        let busy = control.meter.begin(2, 0).unwrap();
        NOW.set(8 * WINDOW_NS);
        control.poll(&worker).unwrap();
        drop(busy);
        assert_eq!(control.read(), Ok(HIGH));

        // Repeated explicit upshift requests while busy preserve previous_ns and busy_ns.
        let busy = control.meter.begin(1, 0).unwrap();
        NOW.set(8 * WINDOW_NS + WINDOW_NS / 2);
        assert_eq!(
            control.request(HIGH.hz, |_| panic!("duplicate worker")),
            Ok(HIGH.hz)
        );
        assert_eq!(control.previous_ns, 8 * WINDOW_NS);
        NOW.set(9 * WINDOW_NS);
        control.poll(&worker).unwrap();
        drop(busy);
        assert_eq!(control.read(), Ok(HIGH));
        assert_eq!(control.previous_ns, 9 * WINDOW_NS);

        // A failed explicit upshift must not overwrite self.active or clear quiet.
        for w in 10..=12 {
            NOW.set(w * WINDOW_NS);
            control.poll(&worker).unwrap();
        }
        assert_eq!(control.read(), Ok(IDLE));
        let quiet_before = control.quiet;
        assert!(quiet_before >= 3);
        control.hw.writes = 0;
        control.hw.fault = Some(StepFault::WriteFailAt(1));
        assert_eq!(
            control.request(PEAK.hz, |_| panic!("duplicate worker")),
            Err(Error::InvalidData)
        );
        assert_eq!(control.active, HIGH);
        assert_eq!(control.quiet, quiet_before);
        // Invalid rate while suspended keeps suspension intact.
        assert_eq!(
            control.request(750_000_000, |_| panic!("invalid rate")),
            Err(Error::InvalidData)
        );
        assert!(matches!(
            control.meter.admission_epoch(),
            Err(Error::PowerSuspended)
        ));

        // A 2-OPP board (max_hz = 800 MHz) rejects 900/950 MHz with zero writes.
        let mut capped = Governor::with_max_hz(RailAndMarginHw::new(ACTIVE), clock, ACTIVE.hz);
        for hz in [HIGH.hz, PEAK.hz] {
            assert_eq!(
                capped.request(hz, |_| panic!("must not spawn on rejected rate")),
                Err(Error::InvalidData)
            );
            assert!(capped.hw.events.is_empty());
        }
    }

    #[test]
    fn select_read_margin_validates_table_layout_and_boundaries() {
        let rk3576_table = [855_000, 1, 765_000, 2, 675_000, 3, 495_000, 4];
        assert_eq!(select_read_margin(&rk3576_table, 875_000), Some(1));
        assert_eq!(select_read_margin(&rk3576_table, 855_000), Some(1));
        assert_eq!(select_read_margin(&rk3576_table, 854_999), Some(2));
        assert_eq!(select_read_margin(&rk3576_table, 850_000), Some(2));
        assert_eq!(select_read_margin(&rk3576_table, 800_000), Some(2));
        assert_eq!(select_read_margin(&rk3576_table, 775_000), Some(2));
        assert_eq!(select_read_margin(&rk3576_table, 765_000), Some(2));
        assert_eq!(select_read_margin(&rk3576_table, 764_999), Some(3));
        assert_eq!(select_read_margin(&rk3576_table, 495_000), Some(4));
        assert_eq!(select_read_margin(&rk3576_table, 494_999), None);

        // Malformed tables must be rejected even if an earlier entry would match.
        assert_eq!(select_read_margin(&[], 875_000), None);
        assert_eq!(select_read_margin(&[855_000], 875_000), None);
        assert_eq!(select_read_margin(&[855_000, 1, 765_000], 875_000), None);
        assert_eq!(select_read_margin(&[855_000, 1, 0, 2], 875_000), None);
        assert_eq!(select_read_margin(&[765_000, 2, 855_000, 1], 875_000), None);
        assert_eq!(select_read_margin(&[855_000, 1, 855_000, 2], 875_000), None);
        assert_eq!(select_read_margin(&[855_000, 1, 765_000, 0], 875_000), None);
        assert_eq!(select_read_margin(&[855_000, 1, 765_000, 5], 875_000), None);
    }

    #[test]
    fn quarantine_mid_margin_transition_stops_further_writes_and_retires_worker() {
        for (from, to) in [(ACTIVE, PEAK), (PEAK, IDLE)] {
            for stop_step in 1..=4 {
                NOW.set(0);
                let mut control = Governor::with_max_hz(RailAndMarginHw::new(from), clock, PEAK.hz);
                let mut worker = None;
                assert_eq!(
                    control.request(from.hz, |token| {
                        worker = Some(token);
                        Ok(())
                    }),
                    Ok(from.hz)
                );
                let worker = worker.unwrap();
                let meter = Arc::clone(&control.meter);
                control.hw.writes = 0;
                control.hw.events.clear();
                control.hw.fault = Some(StepFault::QuarantineAtRead(stop_step, meter));
                assert_eq!(
                    control.request(to.hz, |_| panic!("duplicate worker")),
                    Err(Error::Quarantined)
                );
                assert_eq!(control.hw.writes, stop_step);
                assert_eq!(control.poll(&worker), Err(Error::NotFound));
                assert_eq!(
                    control.request(IDLE.hz, |_| panic!("quarantined")),
                    Err(Error::Quarantined)
                );
                assert_eq!(control.hw.writes, stop_step);
            }
        }
    }

    #[test]
    fn blocking_power_suspension_wakes_sleeping_waiters_immediately() {
        use std::{
            thread,
            time::{Duration, Instant},
        };

        let (mut rt, _pages) = build_mock_runtime(RknpuType::Rk3576, Vec::new());
        let mut control = governor();
        Arc::get_mut(&mut rt).unwrap().meter = Some(control.meter.clone());
        rt.attach_meter(&control.meter);

        let env = super::super::tests::MockBlockingEnv::new([true, true, false]);
        env.install_waker(&rt);

        let _worker = start(&mut control, ACTIVE);
        let _holder = rt.acquire_cores(1, true, 0, clock, &mut || {}).unwrap();

        let rt_waiter = rt.clone();
        let env_waiter = env.clone();
        let waiter_thread = thread::spawn(move || {
            let mut waiter = env_waiter.waiter();
            let mut metrics = Admission::default();
            let res = rt_waiter.acquire_measured_with_waiter(
                1,
                false,
                5000,
                super::super::tests::test_clock_nanos,
                &mut waiter,
                &mut metrics,
            );
            assert!(matches!(res, Err(Error::PowerSuspended)));
            assert!(metrics.queued && !metrics.queue_timeout);
        });

        let wait_limit = Instant::now() + Duration::from_secs(1);
        while rt.scheduler.lock().waiters.len() != 1 {
            assert!(Instant::now() < wait_limit);
            thread::yield_now();
        }

        let suspend_start = Instant::now();
        control.hw.stale = true;
        assert_eq!(
            control.request(IDLE.hz, |_| unreachable!()),
            Err(Error::InvalidData)
        );
        waiter_thread.join().unwrap();
        assert!(
            suspend_start.elapsed() < Duration::from_millis(500),
            "power suspension did not wake sleeping queue waiter promptly ({:?})",
            suspend_start.elapsed()
        );
    }

    #[test]
    fn blocking_build_lease_rejection_wakes_affected_core_bucket() {
        use core::sync::atomic::{AtomicU32, Ordering};

        let (mut rt, _pages) = build_mock_runtime(RknpuType::Rk3576, Vec::new());
        let mut control = governor();
        Arc::get_mut(&mut rt).unwrap().meter = Some(control.meter.clone());
        let _worker = start(&mut control, ACTIVE);

        let woken_mask = Arc::new(AtomicU32::new(0));
        let woken_copy = woken_mask.clone();
        rt.set_sched_waker(super::super::SchedWaker::Dynamic(Arc::new(move |mask| {
            woken_copy.fetch_or(mask, Ordering::Release);
        })));
        woken_mask.store(0, Ordering::Release);

        let epoch = rt.admission_epoch().unwrap();
        let reserved = rt
            .try_claim_locked(&mut rt.scheduler.lock(), 1, None, epoch)
            .unwrap();
        control.hw.stale = true;
        assert_eq!(
            control.request(IDLE.hz, |_| unreachable!()),
            Err(Error::InvalidData)
        );
        let seq_before = rt.sched_seq[0].load(Ordering::Acquire);
        assert!(matches!(
            rt.build_lease(rt.scheduler.lock(), reserved, 0, epoch, clock),
            Err(Error::PowerSuspended)
        ));
        assert!(rt.sched_seq[0].load(Ordering::Acquire) > seq_before);
        let expected_buckets = (1 << 0) | (1 << super::super::SCHED_BUCKET_MULTI);
        assert_eq!(
            woken_mask.load(Ordering::Acquire) & expected_buckets,
            expected_buckets
        );
    }

    #[test]
    fn atomic_opp_snapshot_never_tears_under_concurrent_transitions() {
        use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::{
            sync::{Arc as StdArc, Mutex as StdMutex},
            thread,
        };

        const ITERATIONS: usize = 12_000;
        let control = StdArc::new(StdMutex::new(Governor::with_max_hz(
            RailAndMarginHw::new(ACTIVE),
            clock,
            PEAK.hz,
        )));
        let meter = control.lock().unwrap().meter.clone();
        let worker = {
            let mut guard = control.lock().unwrap();
            let mut token = None;
            assert_eq!(
                guard.request(PEAK.hz, |w| {
                    token = Some(w);
                    Ok(())
                }),
                Ok(PEAK.hz)
            );
            token.unwrap()
        };

        let is_valid_opp = |snap: OppSnapshot| {
            snap.max_hz == PEAK.hz
                && OPPS.into_iter().any(|opp| {
                    snap.hz == opp.hz && snap.uv == opp.uv && snap.read_margin == opp.read_margin()
                })
        };

        let stop = StdArc::new(AtomicBool::new(false));
        let live_reads = StdArc::new(AtomicUsize::new(0));
        let cached_reads = StdArc::new(AtomicUsize::new(0));

        let control_live = control.clone();
        let stop_live = stop.clone();
        let live_reads_c = live_reads.clone();
        let live_reader = thread::spawn(move || {
            let mut last_seq = 0u64;
            let mut count = 0usize;
            while count < ITERATIONS || !stop_live.load(Ordering::Acquire) {
                let snap = control_live.lock().unwrap().snapshot().unwrap();
                assert!(is_valid_opp(snap), "torn live OPP snapshot: {snap:?}");
                assert_ne!(snap.flags & OPP_FLAG_LIVE_HW, 0);
                assert_ne!(snap.flags & OPP_FLAG_GOVERNOR_ACTIVE, 0);
                assert_eq!(snap.flags & (OPP_FLAG_SUSPENDED | OPP_FLAG_QUARANTINED), 0);
                assert!(
                    snap.seq >= last_seq,
                    "live OPP seq regressed: {} < {}",
                    snap.seq,
                    last_seq
                );
                last_seq = snap.seq;
                count += 1;
                if count >= ITERATIONS && stop_live.load(Ordering::Acquire) {
                    break;
                }
            }
            live_reads_c.store(count, Ordering::Release);
        });

        let meter_cached = meter.clone();
        let stop_cached = stop.clone();
        let cached_reads_c = cached_reads.clone();
        let cached_reader = thread::spawn(move || {
            let mut last_seq = 0u64;
            let mut count = 0usize;
            while count < ITERATIONS || !stop_cached.load(Ordering::Acquire) {
                let snap = meter_cached
                    .cached_opp_snapshot()
                    .expect("cached OPP must always be present");
                assert!(is_valid_opp(snap), "torn cached OPP snapshot: {snap:?}");
                assert_eq!(snap.flags & OPP_FLAG_LIVE_HW, 0);
                assert_ne!(snap.flags & OPP_FLAG_GOVERNOR_ACTIVE, 0);
                assert_eq!(snap.flags & (OPP_FLAG_SUSPENDED | OPP_FLAG_QUARANTINED), 0);
                assert!(
                    snap.seq >= last_seq,
                    "cached OPP seq regressed: {} < {}",
                    snap.seq,
                    last_seq
                );
                last_seq = snap.seq;
                count += 1;
                if count >= ITERATIONS && stop_cached.load(Ordering::Acquire) {
                    break;
                }
            }
            cached_reads_c.store(count, Ordering::Release);
        });

        let targets = [IDLE, HIGH, PEAK, ACTIVE, PEAK, IDLE];
        for step in 0..1_200 {
            let target = targets[step % targets.len()];
            let mut guard = control.lock().unwrap();
            assert_eq!(
                guard.request(target.hz, |_| panic!("duplicate worker")),
                Ok(target.hz)
            );
        }
        stop.store(true, Ordering::Release);
        live_reader.join().unwrap();
        cached_reader.join().unwrap();
        drop(worker);

        assert!(live_reads.load(Ordering::Acquire) >= ITERATIONS);
        assert!(cached_reads.load(Ordering::Acquire) >= ITERATIONS);
        // Dropping the worker immediately clears GOVERNOR_ACTIVE in cached snapshots.
        let after_drop = meter.cached_opp_snapshot().unwrap();
        assert_eq!(after_drop.flags & OPP_FLAG_GOVERNOR_ACTIVE, 0);
    }

    #[test]
    fn opp_snapshot_propagates_suspended_and_quarantined_flags_without_hw_io_on_quarantine() {
        let mut control = Governor::with_max_hz(RailAndMarginHw::new(ACTIVE), clock, PEAK.hz);
        let initial_cached = control.meter.cached_opp_snapshot().unwrap();
        assert_eq!(initial_cached.hz, ACTIVE.hz);
        assert_eq!(initial_cached.uv, ACTIVE.uv);
        assert_eq!(initial_cached.read_margin, ACTIVE.read_margin());
        assert_eq!(initial_cached.max_hz, PEAK.hz);
        assert_eq!(initial_cached.seq, 1);
        assert_eq!(initial_cached.flags, 0);

        // Even when a live read fails, the same generation remains available
        // from the cache. Reads do not themselves count as new publications.
        control.hw.fault = Some(StepFault::ReadFailAt(0, Error::PowerRead));
        assert_eq!(control.snapshot(), Err(Error::PowerRead));
        assert_eq!(control.meter.cached_opp_snapshot(), Some(initial_cached));
        assert_eq!(control.meter.cached_opp_snapshot(), Some(initial_cached));
        control.hw.fault = None;
        let unchanged = control.snapshot().unwrap();
        assert_eq!(unchanged.seq, initial_cached.seq);
        assert_eq!(unchanged.flags, OPP_FLAG_LIVE_HW);

        let mut worker = None;
        assert_eq!(
            control.request(PEAK.hz, |w| {
                worker = Some(w);
                Ok(())
            }),
            Ok(PEAK.hz)
        );
        let _worker = worker.unwrap();
        let live_peak = control.snapshot().unwrap();
        assert_eq!(live_peak.hz, PEAK.hz);
        assert_eq!(live_peak.uv, PEAK.uv);
        assert_eq!(live_peak.read_margin, 1);
        assert_eq!(live_peak.flags, OPP_FLAG_LIVE_HW | OPP_FLAG_GOVERNOR_ACTIVE);
        assert!(live_peak.seq > initial_cached.seq);

        // Trigger a fault during transition -> SUSPENDED flag latches and seq advances.
        let seq_before_fault = live_peak.seq;
        control.hw.writes = 0;
        control.hw.fault = Some(StepFault::WriteFailAt(1));
        assert_eq!(
            control.request(IDLE.hz, |_| panic!("duplicate worker")),
            Err(Error::InvalidData)
        );
        control.hw.fault = None;
        let cached_suspended = control.meter.cached_opp_snapshot().unwrap();
        assert!(cached_suspended.seq > seq_before_fault);
        assert_eq!(cached_suspended.flags, OPP_FLAG_SUSPENDED);
        let live_suspended = control.snapshot().unwrap();
        assert_eq!(live_suspended.flags, OPP_FLAG_LIVE_HW | OPP_FLAG_SUSPENDED);

        // Quarantine must advance seq, set QUARANTINED, and skip hardware readback.
        let seq_before_q = live_suspended.seq;
        control.meter.quarantine();
        control.hw.fault = Some(StepFault::ReadFailAt(control.hw.writes, Error::PowerRead));
        let cached_q = control.meter.cached_opp_snapshot().unwrap();
        assert!(cached_q.seq > seq_before_q);
        assert_ne!(cached_q.flags & OPP_FLAG_QUARANTINED, 0);
        assert_eq!(cached_q.flags & OPP_FLAG_LIVE_HW, 0);
        let snap_q = control
            .snapshot()
            .expect("quarantined snapshot skips HW read");
        assert_eq!(snap_q, cached_q);
    }
}
