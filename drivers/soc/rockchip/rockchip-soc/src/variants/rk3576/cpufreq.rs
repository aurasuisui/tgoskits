//! RK3576 dual-cluster CPUFreq domain mapping, thermal policy, CCI coupling,
//! and 4-step transactional OPP transition engine.

use alloc::vec::Vec;

use super::cpufreq_opp::{
    ClusterOppTable, CpuCluster, CpuOpp, DEFAULT_BOOT_HZ, OppAdmissionTier, TIER1_BOOT_READ_MARGIN,
    TIER1_MAX_UV, select_read_margin,
};

/// Passive thermal throttle entry threshold (`75 C` — safe for heatsink-less ROCK 4D).
pub const THERMAL_PASSIVE_HIGH_MC: i32 = 75_000;
/// Passive thermal throttle exit hysteresis threshold (`70 C`).
pub const THERMAL_PASSIVE_LOW_MC: i32 = 70_000;
/// Severe thermal throttle entry threshold (`85 C`).
pub const THERMAL_SEVERE_HIGH_MC: i32 = 85_000;
/// Severe thermal throttle exit hysteresis threshold (`80 C`).
pub const THERMAL_SEVERE_LOW_MC: i32 = 80_000;

/// Maximum frequency allowed while passive thermal throttling (`>= 75 C`) or
/// TSADC sensor-loss fail-closed protection is active.
pub const THERMAL_PASSIVE_CAP_HZ: u64 = DEFAULT_BOOT_HZ;
/// Maximum frequency allowed while severe thermal throttling (`>= 85 C`) is active.
pub const THERMAL_SEVERE_CAP_HZ: u64 = 816_000_000;

/// Errors returned while mapping FDT CPU nodes into RK3576 frequency domains.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CpuDomainError {
    UnknownClock,
    ConflictingCpu,
}

/// Maps `(hardware_id, scmi_clock_id)` pairs into `[little_logical_cpus, big_logical_cpus]`.
pub fn map_cpu_domains(
    nodes: impl IntoIterator<Item = (usize, u32)>,
    mut resolve_logical_index: impl FnMut(usize) -> Option<usize>,
) -> Result<[Vec<usize>; 2], CpuDomainError> {
    let mut domains: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
    for (hardware_id, clock_id) in nodes {
        let cluster =
            CpuCluster::from_scmi_clock_id(clock_id).ok_or(CpuDomainError::UnknownClock)?;
        let Some(logical_cpu) = resolve_logical_index(hardware_id) else {
            continue;
        };
        if domains.iter().any(|cpus| cpus.contains(&logical_cpu)) {
            return Err(CpuDomainError::ConflictingCpu);
        }
        domains[cluster.index()].push(logical_cpu);
    }
    for cpus in &mut domains {
        cpus.sort_unstable();
    }
    Ok(domains)
}

/// Compute the minimum Little/CCI frequency required for a given Big cluster
/// frequency under `rockchip,cpu-freq-percent` (`floor_100M(big_hz * percent / 100)`).
pub const fn cci_minimum_hz(big_hz: u64, percent: u32) -> u64 {
    if percent == 0 {
        return 0;
    }
    let scaled = (big_hz / 100).saturating_mul(percent as u64);
    (scaled / 100_000_000) * 100_000_000
}

/// Smallest available Little OPP frequency satisfying `cci_minimum_hz(big_hz, percent)`.
pub fn required_little_opp_for_big(
    big_hz: u64,
    cci_percent: Option<u32>,
    little_opps: &[CpuOpp],
) -> Option<u64> {
    let Some(pct) = cci_percent else {
        return little_opps.first().map(|o| o.frequency_hz);
    };
    let floor = cci_minimum_hz(big_hz, pct);
    little_opps
        .iter()
        .find(|opp| opp.frequency_hz >= floor)
        .map(|opp| opp.frequency_hz)
}

/// Highest available Big OPP frequency whose CCI floor does not exceed `little_max_hz`.
pub fn max_big_opp_for_little_cap(
    little_max_hz: u64,
    cci_percent: Option<u32>,
    big_opps: &[CpuOpp],
) -> Option<u64> {
    let Some(pct) = cci_percent else {
        return big_opps.last().map(|o| o.frequency_hz);
    };
    big_opps
        .iter()
        .rev()
        .find(|opp| cci_minimum_hz(opp.frequency_hz, pct) <= little_max_hz)
        .map(|opp| opp.frequency_hz)
}

/// Per-cluster thermal protection level with hysteresis.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ThermalThrottleLevel {
    None,
    PassiveCap,
    SevereCap,
    SensorLostFailClosed,
}

/// Stateful per-cluster thermal hysteresis tracker.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ThermalState {
    pub low_temp_mc: i32,
    pub temp_hysteresis_mc: i32,
    pub cold_floor_active: bool,
    pub throttle: ThermalThrottleLevel,
    pub last_temp_mc: Option<i32>,
}

impl ThermalState {
    pub const fn new(low_temp_mc: i32, temp_hysteresis_mc: i32) -> Self {
        Self {
            low_temp_mc,
            temp_hysteresis_mc,
            cold_floor_active: true,
            throttle: ThermalThrottleLevel::None,
            last_temp_mc: None,
        }
    }

    /// Update thermal state from a fresh TSADC sample (`None` = sensor fault/unavailable).
    pub fn update(&mut self, temp_mc: Option<i32>) {
        self.last_temp_mc = temp_mc;
        let Some(temp) = temp_mc else {
            self.cold_floor_active = true;
            self.throttle = ThermalThrottleLevel::SensorLostFailClosed;
            return;
        };

        if temp <= self.low_temp_mc {
            self.cold_floor_active = true;
        } else if temp >= self.low_temp_mc.saturating_add(self.temp_hysteresis_mc) {
            self.cold_floor_active = false;
        }

        self.throttle = match self.throttle {
            ThermalThrottleLevel::SevereCap => {
                if temp <= THERMAL_PASSIVE_LOW_MC {
                    ThermalThrottleLevel::None
                } else if temp <= THERMAL_SEVERE_LOW_MC {
                    ThermalThrottleLevel::PassiveCap
                } else {
                    ThermalThrottleLevel::SevereCap
                }
            }
            ThermalThrottleLevel::PassiveCap | ThermalThrottleLevel::SensorLostFailClosed => {
                if temp >= THERMAL_SEVERE_HIGH_MC {
                    ThermalThrottleLevel::SevereCap
                } else if temp <= THERMAL_PASSIVE_LOW_MC {
                    ThermalThrottleLevel::None
                } else {
                    ThermalThrottleLevel::PassiveCap
                }
            }
            ThermalThrottleLevel::None => {
                if temp >= THERMAL_SEVERE_HIGH_MC {
                    ThermalThrottleLevel::SevereCap
                } else if temp >= THERMAL_PASSIVE_HIGH_MC {
                    ThermalThrottleLevel::PassiveCap
                } else {
                    ThermalThrottleLevel::None
                }
            }
        };
    }

    /// Frequency cap implied by the current thermal state (`None` = unconstrained).
    pub const fn max_frequency_hz(self) -> Option<u64> {
        match self.throttle {
            ThermalThrottleLevel::None => None,
            ThermalThrottleLevel::PassiveCap | ThermalThrottleLevel::SensorLostFailClosed => {
                Some(THERMAL_PASSIVE_CAP_HZ)
            }
            ThermalThrottleLevel::SevereCap => Some(THERMAL_SEVERE_CAP_HZ),
        }
    }
}

/// Hardware transition errors returned by a [`TransitionBackend`] or coordinator.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TransitionError {
    InvalidTarget,
    OppUnavailable,
    ClockReadFailed,
    ClockWriteFailed,
    ClockReadbackMismatch { expected_hz: u64, actual_hz: u64 },
    VoltageReadFailed,
    VoltageWriteFailed,
    VoltageInsufficient { required_uv: u32, actual_uv: u32 },
    MarginReadFailed,
    MarginWriteFailed,
    MarginReadbackMismatch { expected: u32, actual: u32 },
    FaultedRequiresRecovery,
}

/// Confirmed hardware snapshot for one CPU cluster.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HardwarePoint {
    pub frequency_hz: u64,
    pub voltage_uv: u32,
    pub read_margin: u32,
}

/// Abstract single-cluster hardware backend for deterministic transition testing.
pub trait TransitionBackend {
    fn get_rate_hz(&mut self) -> Result<u64, TransitionError>;
    fn set_rate_hz(&mut self, hz: u64) -> Result<(), TransitionError>;
    fn get_voltage_uv(&mut self) -> Result<u32, TransitionError>;
    fn set_voltage_uv(&mut self, uv: u32) -> Result<u32, TransitionError>;
    fn get_read_margin(&mut self) -> Result<u32, TransitionError>;
    fn set_read_margin(&mut self, margin: u32) -> Result<(), TransitionError>;
}

fn set_and_verify_clock(
    hw: &mut impl TransitionBackend,
    target_hz: u64,
) -> Result<u64, TransitionError> {
    hw.set_rate_hz(target_hz)?;
    let actual_hz = hw.get_rate_hz()?;
    if actual_hz != target_hz {
        return Err(TransitionError::ClockReadbackMismatch {
            expected_hz: target_hz,
            actual_hz,
        });
    }
    Ok(actual_hz)
}

fn set_and_verify_margin(
    hw: &mut impl TransitionBackend,
    target_margin: u32,
) -> Result<u32, TransitionError> {
    hw.set_read_margin(target_margin)?;
    let actual = hw.get_read_margin()?;
    if actual != target_margin {
        return Err(TransitionError::MarginReadbackMismatch {
            expected: target_margin,
            actual,
        });
    }
    Ok(actual)
}

fn set_and_verify_voltage(
    hw: &mut impl TransitionBackend,
    target_uv: u32,
) -> Result<u32, TransitionError> {
    let actual = hw.set_voltage_uv(target_uv)?;
    if actual < target_uv {
        return Err(TransitionError::VoltageInsufficient {
            required_uv: target_uv,
            actual_uv: actual,
        });
    }
    Ok(actual)
}

/// Execute a verified single-cluster OPP transition honoring voltage ordering,
/// SRAM read-margin ordering, and `intermediate_threshold_hz` parking whenever
/// a read-margin boundary is crossed.
pub fn execute_opp_transition(
    hw: &mut impl TransitionBackend,
    current: HardwarePoint,
    target: HardwarePoint,
    intermediate_threshold_hz: u64,
) -> Result<HardwarePoint, TransitionError> {
    if current == target {
        return Ok(current);
    }

    if current.read_margin == target.read_margin {
        if target.frequency_hz >= current.frequency_hz {
            let actual_uv = if target.voltage_uv > current.voltage_uv {
                set_and_verify_voltage(hw, target.voltage_uv)?
            } else {
                current.voltage_uv
            };
            let actual_hz = if target.frequency_hz != current.frequency_hz {
                set_and_verify_clock(hw, target.frequency_hz)?
            } else {
                current.frequency_hz
            };
            let final_uv = if target.voltage_uv < actual_uv {
                set_and_verify_voltage(hw, target.voltage_uv)?
            } else {
                actual_uv
            };
            return Ok(HardwarePoint {
                frequency_hz: actual_hz,
                voltage_uv: final_uv,
                read_margin: current.read_margin,
            });
        } else {
            let actual_uv_pre = if target.voltage_uv > current.voltage_uv {
                set_and_verify_voltage(hw, target.voltage_uv)?
            } else {
                current.voltage_uv
            };
            let actual_hz = set_and_verify_clock(hw, target.frequency_hz)?;
            let final_uv = if target.voltage_uv < actual_uv_pre {
                set_and_verify_voltage(hw, target.voltage_uv)?
            } else {
                actual_uv_pre
            };
            return Ok(HardwarePoint {
                frequency_hz: actual_hz,
                voltage_uv: final_uv,
                read_margin: current.read_margin,
            });
        }
    }

    // Cross read-margin boundary (Tier 2):
    let mut cur_hz = current.frequency_hz;
    if cur_hz > intermediate_threshold_hz {
        cur_hz = set_and_verify_clock(hw, intermediate_threshold_hz)?;
    }

    let (actual_uv, actual_margin) = if target.voltage_uv > current.voltage_uv {
        let uv = set_and_verify_voltage(hw, target.voltage_uv)?;
        let rm = set_and_verify_margin(hw, target.read_margin)?;
        (uv, rm)
    } else {
        let rm = set_and_verify_margin(hw, target.read_margin)?;
        let uv = if target.voltage_uv != current.voltage_uv {
            set_and_verify_voltage(hw, target.voltage_uv)?
        } else {
            current.voltage_uv
        };
        (uv, rm)
    };

    let final_hz = if cur_hz != target.frequency_hz {
        set_and_verify_clock(hw, target.frequency_hz)?
    } else {
        cur_hz
    };

    Ok(HardwarePoint {
        frequency_hz: final_hz,
        voltage_uv: actual_uv,
        read_margin: actual_margin,
    })
}

/// Effective runtime bounds for one CPU cluster.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ClusterLimits {
    pub min_hz: u64,
    pub max_hz: u64,
}

/// Per-cluster runtime state tracked by [`Rk3576CpuFreqCoordinator`].
#[derive(Clone, Debug)]
pub struct ClusterRuntime {
    pub table: ClusterOppTable,
    pub thermal: ThermalState,
    pub current: HardwarePoint,
    pub faulted: bool,
    // A clock write may have latched even when full OPP verification failed.
    // Keep that uncertainty separate from the last fully verified point.
    unverified_rate_bound_hz: Option<u64>,
}

impl ClusterRuntime {
    pub fn new(table: ClusterOppTable, initial: HardwarePoint) -> Self {
        let thermal = ThermalState::new(table.low_temp_mc, table.temp_hysteresis_mc);
        Self {
            table,
            thermal,
            current: initial,
            faulted: false,
            unverified_rate_bound_hz: None,
        }
    }

    pub fn thermal_max_hz(&self) -> u64 {
        let highest = self.table.opps.last().map(|o| o.frequency_hz).unwrap_or(0);
        let Some(cap) = self.thermal.max_frequency_hz() else {
            return highest;
        };
        self.table
            .opps
            .iter()
            .rev()
            .find(|o| o.frequency_hz <= cap)
            .or_else(|| self.table.opps.first())
            .map(|o| o.frequency_hz)
            .unwrap_or(0)
    }

    pub fn min_table_hz(&self) -> u64 {
        self.table.opps.first().map(|o| o.frequency_hz).unwrap_or(0)
    }

    pub fn max_table_hz(&self) -> u64 {
        self.table.opps.last().map(|o| o.frequency_hz).unwrap_or(0)
    }
}

/// Dual-cluster RK3576 CPUFreq coordinator enforcing CCI floor coupling,
/// thermal throttling/hysteresis, and transactional OPP verification.
pub struct Rk3576CpuFreqCoordinator {
    pub little: ClusterRuntime,
    pub big: ClusterRuntime,
}

impl Rk3576CpuFreqCoordinator {
    pub fn new(little: ClusterRuntime, big: ClusterRuntime) -> Self {
        Self { little, big }
    }

    pub fn cluster(&self, cluster: CpuCluster) -> &ClusterRuntime {
        match cluster {
            CpuCluster::Little => &self.little,
            CpuCluster::Big => &self.big,
        }
    }

    pub fn cluster_mut(&mut self, cluster: CpuCluster) -> &mut ClusterRuntime {
        match cluster {
            CpuCluster::Little => &mut self.little,
            CpuCluster::Big => &mut self.big,
        }
    }

    /// Effective `(min_hz, max_hz)` bounds including thermal caps and CCI coupling.
    pub fn limits(&self, cluster: CpuCluster) -> ClusterLimits {
        let little_max = self.little.thermal_max_hz();
        let big_thermal_max = self.big.thermal_max_hz();
        let big_cci_max = max_big_opp_for_little_cap(
            little_max,
            self.big.table.cci_freq_percent,
            &self.big.table.opps,
        )
        .unwrap_or_else(|| self.big.min_table_hz());
        let big_max = big_thermal_max.min(big_cci_max);

        match cluster {
            CpuCluster::Little => {
                let cci_floor = if self.little.table.shared_cci {
                    required_little_opp_for_big(
                        self.big
                            .unverified_rate_bound_hz
                            .unwrap_or(self.big.current.frequency_hz),
                        self.big.table.cci_freq_percent,
                        &self.little.table.opps,
                    )
                    .unwrap_or_else(|| self.little.max_table_hz())
                } else {
                    self.little.min_table_hz()
                };
                let min_hz = self
                    .little
                    .min_table_hz()
                    .max(cci_floor)
                    .min(self.little.max_table_hz());
                // If Big is faulted and cannot drop first, Little still throttles as low
                // as possible without violating the live CCI floor for Big's actual rate.
                let max_hz = little_max.max(min_hz);
                ClusterLimits { min_hz, max_hz }
            }
            CpuCluster::Big => {
                let min_hz = self.big.min_table_hz().min(big_max);
                ClusterLimits {
                    min_hz,
                    max_hz: big_max,
                }
            }
        }
    }

    /// OPPs currently admissible under thermal and CCI constraints.
    pub fn available_opps(&self, cluster: CpuCluster) -> Vec<CpuOpp> {
        let lim = self.limits(cluster);
        self.cluster(cluster)
            .table
            .opps
            .iter()
            .copied()
            .filter(|opp| (lim.min_hz..=lim.max_hz).contains(&opp.frequency_hz))
            .collect()
    }

    /// Complete hardware-validated OPP table before dynamic thermal/CCI limits.
    pub fn all_opps(&self, cluster: CpuCluster) -> Vec<CpuOpp> {
        self.cluster(cluster).table.opps.clone()
    }

    fn apply_single_cluster(
        runtime: &mut ClusterRuntime,
        hw: &mut impl TransitionBackend,
        target_hz: u64,
    ) -> Result<HardwarePoint, TransitionError> {
        if runtime.faulted {
            return Err(TransitionError::FaultedRequiresRecovery);
        }
        let opp = runtime
            .table
            .find_opp(target_hz)
            .ok_or(TransitionError::OppUnavailable)?;
        let (target_uv, target_margin) = runtime
            .table
            .effective_voltage_and_margin(&opp, runtime.thermal.cold_floor_active)
            .map_err(|_| TransitionError::OppUnavailable)?;
        let target = HardwarePoint {
            frequency_hz: opp.frequency_hz,
            voltage_uv: target_uv,
            read_margin: target_margin,
        };
        match execute_opp_transition(
            hw,
            runtime.current,
            target,
            runtime.table.intermediate_threshold_hz,
        ) {
            Ok(confirmed) => {
                runtime.current = confirmed;
                Ok(confirmed)
            }
            Err(err) => {
                let upper = runtime.current.frequency_hz.max(target.frequency_hz);
                runtime.unverified_rate_bound_hz = Some(match err {
                    TransitionError::ClockReadbackMismatch { actual_hz, .. } => {
                        upper.max(actual_hz)
                    }
                    _ => upper,
                });
                runtime.faulted = true;
                Err(err)
            }
        }
    }

    /// Recover a faulted cluster before allowing transitions or a CCI-dependent
    /// boost. Production reads the live SCMI clock and RK806 supply voltage,
    /// then checks the Tier 1 fixed boot band supplied by FixedBootMargin.
    pub fn recover_cluster(
        &mut self,
        cluster: CpuCluster,
        hw: &mut impl TransitionBackend,
    ) -> Result<HardwarePoint, TransitionError> {
        let runtime = self.cluster_mut(cluster);
        let hz = hw.get_rate_hz()?;
        // Only a fresh, recognized clock rate can relax the CCI floor. A
        // separate voltage/margin fault must still prevent new transitions.
        if runtime.faulted && runtime.table.find_opp(hz).is_some() {
            runtime.unverified_rate_bound_hz = Some(hz);
        }
        let uv = hw.get_voltage_uv()?;
        let rm = hw.get_read_margin()?;
        let opp = runtime
            .table
            .find_opp(hz)
            .ok_or(TransitionError::InvalidTarget)?;
        let (min_req_uv, _nominal_rm) = runtime
            .table
            .effective_voltage_and_margin(&opp, runtime.thermal.cold_floor_active)
            .map_err(|_| TransitionError::InvalidTarget)?;
        let max_allowed_uv = opp.max_uv.min(runtime.table.regulator_max_uv);
        if uv < min_req_uv {
            return Err(TransitionError::VoltageInsufficient {
                required_uv: min_req_uv,
                actual_uv: uv,
            });
        }
        if uv > max_allowed_uv {
            return Err(TransitionError::InvalidTarget);
        }
        if runtime.table.tier == OppAdmissionTier::Tier1FixedMargin
            && (uv > TIER1_MAX_UV || rm != TIER1_BOOT_READ_MARGIN)
        {
            return Err(TransitionError::MarginReadbackMismatch {
                expected: TIER1_BOOT_READ_MARGIN,
                actual: rm,
            });
        }
        // Compare the backend's margin with the band for the measured supply.
        // Tier 1 assumes the boot margin stays fixed throughout operation.
        let expected_rm = select_read_margin(&runtime.table.margin_bands, uv)
            .ok_or(TransitionError::InvalidTarget)?;
        if rm != expected_rm {
            return Err(TransitionError::MarginReadbackMismatch {
                expected: expected_rm,
                actual: rm,
            });
        }
        let point = HardwarePoint {
            frequency_hz: hz,
            voltage_uv: uv,
            read_margin: rm,
        };
        runtime.current = point;
        runtime.unverified_rate_bound_hz = None;
        runtime.faulted = false;
        Ok(point)
    }

    /// Apply a frequency transition on `cluster`, maintaining the CCI floor invariant.
    pub fn set_frequency<L: TransitionBackend, B: TransitionBackend>(
        &mut self,
        cluster: CpuCluster,
        target_hz: u64,
        little_hw: &mut L,
        big_hw: &mut B,
    ) -> Result<(), TransitionError> {
        let lim = self.limits(cluster);
        if !(lim.min_hz..=lim.max_hz).contains(&target_hz) {
            return Err(TransitionError::OppUnavailable);
        }
        if self.cluster(cluster).table.find_opp(target_hz).is_none() {
            return Err(TransitionError::OppUnavailable);
        }

        match cluster {
            CpuCluster::Little => {
                Self::apply_single_cluster(&mut self.little, little_hw, target_hz)?;
                Ok(())
            }
            CpuCluster::Big => {
                // Only a verified Big point can distinguish a downshift from
                // a boost. Keep the conservative CCI bound until recovery.
                if self.big.faulted || self.big.unverified_rate_bound_hz.is_some() {
                    return Err(TransitionError::FaultedRequiresRecovery);
                }
                // A downshift cannot raise the CCI floor and must remain
                // possible while Little is unreadable.
                if self.little.table.shared_cci && target_hz > self.big.current.frequency_hz {
                    let required_lit = required_little_opp_for_big(
                        target_hz,
                        self.big.table.cci_freq_percent,
                        &self.little.table.opps,
                    )
                    .ok_or(TransitionError::OppUnavailable)?;
                    if required_lit > self.little.thermal_max_hz() {
                        return Err(TransitionError::OppUnavailable);
                    }
                    // A failed downshift may have changed the clock before
                    // readback failed, leaving a stale high cached rate.
                    if self.little.faulted || self.little.unverified_rate_bound_hz.is_some() {
                        self.recover_cluster(CpuCluster::Little, little_hw)?;
                    }
                    if self.little.current.frequency_hz < required_lit {
                        Self::apply_single_cluster(&mut self.little, little_hw, required_lit)?;
                    }
                }
                Self::apply_single_cluster(&mut self.big, big_hw, target_hz)?;
                Ok(())
            }
        }
    }

    /// Refresh thermal state for both clusters and immediately apply any
    /// required frequency caps (lowering Big before Little to preserve CCI) or
    /// cold-floor voltage adjustments.
    pub fn refresh_limits<L: TransitionBackend, B: TransitionBackend>(
        &mut self,
        little_temp_mc: Option<i32>,
        big_temp_mc: Option<i32>,
        little_hw: &mut L,
        big_hw: &mut B,
    ) -> Result<(), TransitionError> {
        self.little.thermal.update(little_temp_mc);
        self.big.thermal.update(big_temp_mc);

        let mut first_err: Option<TransitionError> = None;

        // Step 1: Attempt Big recovery (if faulted) and Big thermal clamp/voltage refresh.
        // Never early-return on Big failure so Little thermal throttling is never starved.
        if self.big.faulted
            && let Err(err) = self.recover_cluster(CpuCluster::Big, big_hw)
        {
            first_err.get_or_insert(err);
        }
        if !self.big.faulted {
            let big_lim = self.limits(CpuCluster::Big);
            let big_target = self
                .big
                .current
                .frequency_hz
                .clamp(big_lim.min_hz, big_lim.max_hz);
            if (big_target != self.big.current.frequency_hz
                || self.big_needs_voltage_refresh(big_target))
                && let Err(err) = Self::apply_single_cluster(&mut self.big, big_hw, big_target)
            {
                first_err.get_or_insert(err);
            }
        }

        // Step 2: Independently recover/throttle Little respecting the live CCI floor
        // even when the last fully verified Big point predates a clock write.
        if self.little.faulted
            && let Err(err) = self.recover_cluster(CpuCluster::Little, little_hw)
        {
            first_err.get_or_insert(err);
        }
        if !self.little.faulted {
            let lit_lim = self.limits(CpuCluster::Little);
            let lit_target = self
                .little
                .current
                .frequency_hz
                .clamp(lit_lim.min_hz, lit_lim.max_hz);
            if (lit_target != self.little.current.frequency_hz
                || self.little_needs_voltage_refresh(lit_target))
                && let Err(err) =
                    Self::apply_single_cluster(&mut self.little, little_hw, lit_target)
            {
                first_err.get_or_insert(err);
            }
        }

        first_err.map_or(Ok(()), Err)
    }

    fn big_needs_voltage_refresh(&self, hz: u64) -> bool {
        self.big
            .table
            .find_opp(hz)
            .and_then(|opp| {
                self.big
                    .table
                    .effective_voltage_and_margin(&opp, self.big.thermal.cold_floor_active)
                    .ok()
            })
            .is_some_and(|(uv, rm)| {
                uv != self.big.current.voltage_uv || rm != self.big.current.read_margin
            })
    }

    fn little_needs_voltage_refresh(&self, hz: u64) -> bool {
        self.little
            .table
            .find_opp(hz)
            .and_then(|opp| {
                self.little
                    .table
                    .effective_voltage_and_margin(&opp, self.little.thermal.cold_floor_active)
                    .ok()
            })
            .is_some_and(|(uv, rm)| {
                uv != self.little.current.voltage_uv || rm != self.little.current.read_margin
            })
    }
}

#[cfg(test)]
mod tests {
    use fdt_edit::Fdt;

    use super::*;
    use crate::variants::rk3576::cpufreq_opp::{
        HardwareSelection, OppAdmissionTier, OtpOppInfo, SCMI_CLK_CPU_BIG, SCMI_CLK_CPU_LITTLE,
        parse_cluster_opp_table,
    };

    const ROCK4D_DTB: &[u8] =
        include_bytes!("../../../../../../../os/StarryOS/configs/board/rock-4d.dtb");

    #[derive(Clone, Debug, Eq, PartialEq)]
    enum Op {
        SetVolt(u32),
        SetMargin(u32),
        SetClock(u64),
    }

    struct MockClusterHw {
        hz: u64,
        uv: u32,
        margin: u32,
        ops: Vec<Op>,
        fail_clock_on: Option<u64>,
        fail_clock_read: bool,
        mismatch_clock_on: Option<u64>,
        fail_volt_on: Option<u32>,
        fail_margin_on: Option<u32>,
    }

    impl MockClusterHw {
        fn new(hz: u64, uv: u32, margin: u32) -> Self {
            Self {
                hz,
                uv,
                margin,
                ops: Vec::new(),
                fail_clock_on: None,
                fail_clock_read: false,
                mismatch_clock_on: None,
                fail_volt_on: None,
                fail_margin_on: None,
            }
        }
    }

    impl TransitionBackend for MockClusterHw {
        fn get_rate_hz(&mut self) -> Result<u64, TransitionError> {
            if self.fail_clock_read {
                return Err(TransitionError::ClockReadFailed);
            }
            Ok(self.hz)
        }
        fn set_rate_hz(&mut self, hz: u64) -> Result<(), TransitionError> {
            if self.fail_clock_on == Some(hz) {
                return Err(TransitionError::ClockWriteFailed);
            }
            self.ops.push(Op::SetClock(hz));
            if self.mismatch_clock_on == Some(hz) {
                return Ok(());
            }
            self.hz = hz;
            Ok(())
        }
        fn get_voltage_uv(&mut self) -> Result<u32, TransitionError> {
            Ok(self.uv)
        }
        fn set_voltage_uv(&mut self, uv: u32) -> Result<u32, TransitionError> {
            if self.fail_volt_on == Some(uv) {
                return Err(TransitionError::VoltageWriteFailed);
            }
            self.ops.push(Op::SetVolt(uv));
            self.uv = uv;
            Ok(uv)
        }
        fn get_read_margin(&mut self) -> Result<u32, TransitionError> {
            Ok(self.margin)
        }
        fn set_read_margin(&mut self, margin: u32) -> Result<(), TransitionError> {
            if self.fail_margin_on == Some(margin) {
                return Err(TransitionError::MarginWriteFailed);
            }
            self.ops.push(Op::SetMargin(margin));
            self.margin = margin;
            Ok(())
        }
    }

    fn build_coordinator(
        tier: OppAdmissionTier,
    ) -> (Rk3576CpuFreqCoordinator, MockClusterHw, MockClusterHw) {
        let fdt = Fdt::from_bytes(ROCK4D_DTB).unwrap();
        let sel = HardwareSelection::conservative_bin0(OtpOppInfo::default());
        let lit_table = parse_cluster_opp_table(
            &fdt,
            CpuCluster::Little,
            fdt.get_by_path("/cluster0-opp-table").unwrap().as_node(),
            550_000,
            950_000,
            sel,
            tier,
        )
        .unwrap();
        let big_table = parse_cluster_opp_table(
            &fdt,
            CpuCluster::Big,
            fdt.get_by_path("/cluster1-opp-table").unwrap().as_node(),
            550_000,
            950_000,
            sel,
            tier,
        )
        .unwrap();
        let boot = HardwarePoint {
            frequency_hz: 1_200_000_000,
            voltage_uv: 850_000,
            read_margin: 2,
        };
        let coord = Rk3576CpuFreqCoordinator::new(
            ClusterRuntime::new(lit_table, boot),
            ClusterRuntime::new(big_table, boot),
        );
        (
            coord,
            MockClusterHw::new(boot.frequency_hz, boot.voltage_uv, boot.read_margin),
            MockClusterHw::new(boot.frequency_hz, boot.voltage_uv, boot.read_margin),
        )
    }

    #[test]
    fn maps_eight_rk3576_cpus_into_little_and_big_domains() {
        let nodes = [
            (0x000, SCMI_CLK_CPU_LITTLE),
            (0x001, SCMI_CLK_CPU_LITTLE),
            (0x002, SCMI_CLK_CPU_LITTLE),
            (0x003, SCMI_CLK_CPU_LITTLE),
            (0x100, SCMI_CLK_CPU_BIG),
            (0x101, SCMI_CLK_CPU_BIG),
            (0x102, SCMI_CLK_CPU_BIG),
            (0x103, SCMI_CLK_CPU_BIG),
        ];
        let mapped = map_cpu_domains(nodes, |hw| {
            Some(if hw < 0x100 { hw } else { 4 + (hw - 0x100) })
        })
        .unwrap();
        assert_eq!(mapped[0], vec![0, 1, 2, 3]);
        assert_eq!(mapped[1], vec![4, 5, 6, 7]);
        assert_eq!(
            map_cpu_domains([(0, 0x99)], Some),
            Err(CpuDomainError::UnknownClock)
        );
        assert_eq!(
            map_cpu_domains([(0, SCMI_CLK_CPU_LITTLE), (0, SCMI_CLK_CPU_BIG)], Some),
            Err(CpuDomainError::ConflictingCpu)
        );
    }

    #[test]
    fn tier1_cci_coupling_raises_little_before_big_and_prevents_underclocking_little() {
        let (mut coord, mut lit_hw, mut big_hw) =
            build_coordinator(OppAdmissionTier::Tier1FixedMargin);
        coord
            .refresh_limits(Some(35_000), Some(35_000), &mut lit_hw, &mut big_hw)
            .unwrap();
        assert_eq!(lit_hw.uv, 800_000);
        assert_eq!(big_hw.uv, 800_000);

        coord
            .set_frequency(CpuCluster::Big, 1_800_000_000, &mut lit_hw, &mut big_hw)
            .unwrap();
        assert_eq!(coord.little.current.frequency_hz, 1_608_000_000);
        assert_eq!(coord.little.current.voltage_uv, 812_500);
        assert_eq!(coord.big.current.frequency_hz, 1_800_000_000);
        assert_eq!(coord.big.current.voltage_uv, 825_000);

        assert_eq!(
            coord.set_frequency(CpuCluster::Little, 1_416_000_000, &mut lit_hw, &mut big_hw),
            Err(TransitionError::OppUnavailable)
        );
        assert_eq!(coord.limits(CpuCluster::Little).min_hz, 1_608_000_000);

        coord
            .set_frequency(CpuCluster::Big, 1_200_000_000, &mut lit_hw, &mut big_hw)
            .unwrap();
        assert_eq!(coord.limits(CpuCluster::Little).min_hz, 1_008_000_000);
        coord
            .set_frequency(CpuCluster::Little, 1_008_000_000, &mut lit_hw, &mut big_hw)
            .unwrap();
        assert_eq!(coord.little.current.frequency_hz, 1_008_000_000);
    }

    #[test]
    fn thermal_hysteresis_cold_floor_and_sensor_loss_fail_closed() {
        let (mut coord, mut lit_hw, mut big_hw) =
            build_coordinator(OppAdmissionTier::Tier1FixedMargin);
        coord
            .refresh_limits(Some(40_000), Some(40_000), &mut lit_hw, &mut big_hw)
            .unwrap();
        assert!(!coord.big.thermal.cold_floor_active);

        // Enter cold floor at <= 15 C, stay cold at 18 C, release at >= 20 C.
        coord
            .refresh_limits(Some(15_000), Some(15_000), &mut lit_hw, &mut big_hw)
            .unwrap();
        assert!(coord.big.thermal.cold_floor_active);
        coord
            .refresh_limits(Some(18_000), Some(18_000), &mut lit_hw, &mut big_hw)
            .unwrap();
        assert!(coord.big.thermal.cold_floor_active);
        coord
            .refresh_limits(Some(20_000), Some(20_000), &mut lit_hw, &mut big_hw)
            .unwrap();
        assert!(!coord.big.thermal.cold_floor_active);

        coord
            .set_frequency(CpuCluster::Big, 1_800_000_000, &mut lit_hw, &mut big_hw)
            .unwrap();

        // Hit 75 C on Big -> passive cap to 1200 MHz; 72 C stays capped; 70 C releases.
        coord
            .refresh_limits(Some(45_000), Some(75_000), &mut lit_hw, &mut big_hw)
            .unwrap();
        assert_eq!(coord.big.current.frequency_hz, 1_200_000_000);
        coord
            .refresh_limits(Some(45_000), Some(72_000), &mut lit_hw, &mut big_hw)
            .unwrap();
        assert_eq!(coord.limits(CpuCluster::Big).max_hz, 1_200_000_000);
        coord
            .refresh_limits(Some(45_000), Some(70_000), &mut lit_hw, &mut big_hw)
            .unwrap();
        assert_eq!(coord.limits(CpuCluster::Big).max_hz, 1_800_000_000);

        // Severe 85 C on Little caps Little to 816 MHz AND Big to 816 MHz via CCI.
        coord
            .set_frequency(CpuCluster::Big, 1_800_000_000, &mut lit_hw, &mut big_hw)
            .unwrap();
        coord
            .refresh_limits(Some(85_000), Some(50_000), &mut lit_hw, &mut big_hw)
            .unwrap();
        assert_eq!(coord.little.current.frequency_hz, 816_000_000);
        assert_eq!(coord.big.current.frequency_hz, 816_000_000);

        // Sensor loss fails closed to boot rate (1200 MHz) + cold floor.
        coord
            .refresh_limits(Some(40_000), None, &mut lit_hw, &mut big_hw)
            .unwrap();
        assert!(coord.big.thermal.cold_floor_active);
        assert_eq!(
            coord.big.thermal.throttle,
            ThermalThrottleLevel::SensorLostFailClosed
        );
        assert_eq!(coord.limits(CpuCluster::Big).max_hz, 1_200_000_000);
    }

    #[test]
    fn tier2_four_step_cross_margin_transitions_and_every_partial_failure() {
        let (mut coord, mut lit_hw, mut big_hw) =
            build_coordinator(OppAdmissionTier::Tier2DynamicMargin);
        coord
            .refresh_limits(Some(35_000), Some(35_000), &mut lit_hw, &mut big_hw)
            .unwrap();
        assert_eq!(big_hw.uv, 750_000);
        assert_eq!(big_hw.margin, 3);

        // Upshift 1200 MHz (750 mV, rm=3) -> 2208 MHz (950 mV, rm=1).
        big_hw.ops.clear();
        coord
            .set_frequency(CpuCluster::Big, 2_208_000_000, &mut lit_hw, &mut big_hw)
            .unwrap();
        assert_eq!(
            big_hw.ops,
            vec![
                Op::SetClock(816_000_000),
                Op::SetVolt(950_000),
                Op::SetMargin(1),
                Op::SetClock(2_208_000_000),
            ]
        );
        assert_eq!(coord.little.current.frequency_hz, 2_016_000_000);

        // Downshift 2208 MHz (950 mV, rm=1) -> 1200 MHz (750 mV, rm=3).
        big_hw.ops.clear();
        coord
            .set_frequency(CpuCluster::Big, 1_200_000_000, &mut lit_hw, &mut big_hw)
            .unwrap();
        assert_eq!(
            big_hw.ops,
            vec![
                Op::SetClock(816_000_000),
                Op::SetMargin(3),
                Op::SetVolt(750_000),
                Op::SetClock(1_200_000_000),
            ]
        );

        // Partial failure 1: intermediate clock fails -> voltage & margin untouched.
        let mut hw = MockClusterHw::new(1_200_000_000, 750_000, 3);
        hw.fail_clock_on = Some(816_000_000);
        assert_eq!(
            execute_opp_transition(
                &mut hw,
                HardwarePoint {
                    frequency_hz: 1_200_000_000,
                    voltage_uv: 750_000,
                    read_margin: 3
                },
                HardwarePoint {
                    frequency_hz: 2_208_000_000,
                    voltage_uv: 950_000,
                    read_margin: 1
                },
                816_000_000,
            ),
            Err(TransitionError::ClockWriteFailed)
        );
        assert!(hw.ops.is_empty());

        // Partial failure 2: margin write fails on downshift -> voltage NEVER lowered.
        let mut hw = MockClusterHw::new(2_208_000_000, 950_000, 1);
        hw.fail_margin_on = Some(3);
        assert_eq!(
            execute_opp_transition(
                &mut hw,
                HardwarePoint {
                    frequency_hz: 2_208_000_000,
                    voltage_uv: 950_000,
                    read_margin: 1
                },
                HardwarePoint {
                    frequency_hz: 1_200_000_000,
                    voltage_uv: 750_000,
                    read_margin: 3
                },
                816_000_000,
            ),
            Err(TransitionError::MarginWriteFailed)
        );
        assert_eq!(hw.hz, 816_000_000);
        assert_eq!(hw.uv, 950_000);

        // Partial failure 3: final clock readback mismatch latches fault until verified recovery.
        big_hw.mismatch_clock_on = Some(2_208_000_000);
        assert!(matches!(
            coord.set_frequency(CpuCluster::Big, 2_208_000_000, &mut lit_hw, &mut big_hw),
            Err(TransitionError::ClockReadbackMismatch { .. })
        ));
        assert!(coord.big.faulted);
        big_hw.mismatch_clock_on = None;
        assert_eq!(
            coord.set_frequency(CpuCluster::Big, 1_200_000_000, &mut lit_hw, &mut big_hw),
            Err(TransitionError::FaultedRequiresRecovery)
        );
        big_hw.hz = 1_200_000_000;
        big_hw.uv = 750_000;
        big_hw.margin = 3;
        // Faulted cluster stays faulted if refresh_limits observes undervolted hardware,
        // and recovers cleanly once live hardware is verified at a safe OPP.
        big_hw.hz = 1_200_000_000;
        big_hw.uv = 700_000;
        big_hw.margin = 3;
        assert!(matches!(
            coord.refresh_limits(Some(35_000), Some(35_000), &mut lit_hw, &mut big_hw),
            Err(TransitionError::VoltageInsufficient { .. })
        ));
        assert!(coord.big.faulted);

        big_hw.uv = 750_000;
        coord
            .refresh_limits(Some(35_000), Some(35_000), &mut lit_hw, &mut big_hw)
            .unwrap();
        assert!(!coord.big.faulted);
    }

    #[test]
    fn little_downshift_read_failure_blocks_big_boost_until_verified() {
        use CpuCluster::{Big, Little};

        let (mut coord, mut little, mut big) =
            build_coordinator(OppAdmissionTier::Tier1FixedMargin);
        coord
            .refresh_limits(Some(35_000), Some(35_000), &mut little, &mut big)
            .unwrap();
        coord
            .set_frequency(Little, 1_608_000_000, &mut little, &mut big)
            .unwrap();
        coord
            .refresh_limits(Some(35_000), Some(35_000), &mut little, &mut big)
            .unwrap();
        big.ops.clear();
        little.fail_clock_read = true;
        assert_eq!(
            coord.set_frequency(Little, 1_008_000_000, &mut little, &mut big),
            Err(TransitionError::ClockReadFailed)
        );
        assert!(coord.little.faulted);
        assert_eq!(
            (coord.little.current.frequency_hz, little.hz),
            (1_608_000_000, 1_008_000_000)
        );

        // Another request in the same batch cannot rely on the cached 1608 MHz.
        let boost = coord.set_frequency(Big, 1_800_000_000, &mut little, &mut big);
        assert_eq!(
            (boost, big.hz, &big.ops[..]),
            (
                Err(TransitionError::ClockReadFailed),
                1_200_000_000,
                &[][..]
            )
        );
        coord
            .set_frequency(Big, 1_200_000_000, &mut little, &mut big)
            .unwrap();
        coord
            .set_frequency(Big, 816_000_000, &mut little, &mut big)
            .unwrap();
        assert_eq!(big.hz, 816_000_000);
        assert!(coord.little.faulted);

        little.fail_clock_read = false;
        let uv = little.uv;
        little.uv = 600_000;
        assert!(matches!(
            coord.set_frequency(Big, 1_800_000_000, &mut little, &mut big),
            Err(TransitionError::VoltageInsufficient { .. })
        ));
        little.uv = uv;
        little.margin = 1;
        assert!(matches!(
            coord.set_frequency(Big, 1_800_000_000, &mut little, &mut big),
            Err(TransitionError::MarginReadbackMismatch { .. })
        ));
        little.margin = 2;
        little.fail_clock_on = Some(1_608_000_000);
        assert_eq!(
            coord.set_frequency(Big, 1_800_000_000, &mut little, &mut big),
            Err(TransitionError::ClockWriteFailed)
        );
        assert_eq!(big.hz, 816_000_000);
        little.fail_clock_on = None;
        coord
            .set_frequency(Big, 1_800_000_000, &mut little, &mut big)
            .unwrap();
        assert!(!coord.little.faulted && coord.little.unverified_rate_bound_hz.is_none());
        assert_eq!((little.hz, big.hz), (1_608_000_000, 1_800_000_000));
    }

    #[test]
    fn unverified_big_downshift_cannot_disguise_a_boost() {
        use CpuCluster::Big;

        let (mut coord, mut little, mut big) =
            build_coordinator(OppAdmissionTier::Tier1FixedMargin);
        coord
            .refresh_limits(Some(35_000), Some(35_000), &mut little, &mut big)
            .unwrap();
        coord
            .set_frequency(Big, 1_800_000_000, &mut little, &mut big)
            .unwrap();
        big.fail_clock_read = true;
        assert_eq!(
            coord.set_frequency(Big, 816_000_000, &mut little, &mut big),
            Err(TransitionError::ClockReadFailed)
        );
        assert_eq!(
            (coord.big.current.frequency_hz, big.hz),
            (1_800_000_000, 816_000_000)
        );
        big.ops.clear();
        assert_eq!(
            coord.set_frequency(Big, 1_200_000_000, &mut little, &mut big),
            Err(TransitionError::FaultedRequiresRecovery)
        );
        assert!(big.ops.is_empty());
        assert_eq!(coord.limits(CpuCluster::Little).min_hz, 1_608_000_000);
    }

    #[test]
    fn big_clock_applied_then_unreadable_holds_cci_until_verified_downshift() {
        let (mut coord, mut little, mut big) =
            build_coordinator(OppAdmissionTier::Tier1FixedMargin);
        coord
            .refresh_limits(Some(35_000), Some(35_000), &mut little, &mut big)
            .unwrap();
        big.fail_clock_read = true;
        assert_eq!(
            coord.set_frequency(CpuCluster::Big, 1_800_000_000, &mut little, &mut big),
            Err(TransitionError::ClockReadFailed)
        );
        assert_eq!(
            (big.hz, coord.big.current.frequency_hz),
            (1_800_000_000, 1_200_000_000)
        );
        for _ in 0..3 {
            assert_eq!(
                coord.refresh_limits(None, Some(40_000), &mut little, &mut big),
                Err(TransitionError::ClockReadFailed)
            );
            assert_eq!(little.hz, 1_608_000_000);
            assert!(little.hz >= cci_minimum_hz(big.hz, coord.big.table.cci_freq_percent.unwrap()));
            assert_eq!(
                coord.set_frequency(CpuCluster::Little, 1_200_000_000, &mut little, &mut big),
                Err(TransitionError::OppUnavailable)
            );
        }
        big.fail_clock_read = false;
        coord.recover_cluster(CpuCluster::Big, &mut big).unwrap();
        assert_eq!(coord.big.current.frequency_hz, big.hz);
        assert_eq!(coord.limits(CpuCluster::Little).min_hz, 1_608_000_000);
        coord
            .refresh_limits(None, Some(40_000), &mut little, &mut big)
            .unwrap();
        assert_eq!((big.hz, little.hz), (1_416_000_000, 1_200_000_000));
        assert!(!coord.big.faulted);
    }

    #[test]
    fn big_cluster_fault_never_starves_little_thermal_throttling() {
        let (mut coord, mut lit_hw, mut big_hw) =
            build_coordinator(OppAdmissionTier::Tier1FixedMargin);
        coord
            .refresh_limits(Some(35_000), Some(35_000), &mut lit_hw, &mut big_hw)
            .unwrap();
        // Raise Little to 1608 MHz while Big stays at 1200 MHz (CCI floor for Big=1200M is 1008M).
        coord
            .set_frequency(CpuCluster::Little, 1_608_000_000, &mut lit_hw, &mut big_hw)
            .unwrap();
        // Fault Big with unrecoverable live hardware (undervolted rail).
        big_hw.fail_clock_on = Some(1_800_000_000);
        assert!(
            coord
                .set_frequency(CpuCluster::Big, 1_800_000_000, &mut lit_hw, &mut big_hw)
                .is_err()
        );
        assert!(coord.big.faulted);
        big_hw.uv = 700_000; // fails recover_cluster

        // Now Little overheats (75 C -> passive cap 1200 MHz) or loses TSADC:
        // refresh_limits reports Big's error BUT STILL throttles Little down to 1200 MHz!
        assert!(matches!(
            coord.refresh_limits(Some(75_000), Some(40_000), &mut lit_hw, &mut big_hw),
            Err(TransitionError::VoltageInsufficient { .. })
        ));
        assert!(coord.big.faulted);
        assert_eq!(coord.little.current.frequency_hz, 1_200_000_000);
        assert_eq!(lit_hw.hz, 1_200_000_000);

        // Severe overheat on Little (85 C -> cap 816 MHz) is bounded by Big=1200M CCI floor (1008 MHz).
        assert!(
            coord
                .refresh_limits(Some(85_000), Some(40_000), &mut lit_hw, &mut big_hw)
                .is_err()
        );
        assert_eq!(coord.little.current.frequency_hz, 1_008_000_000);
        assert_eq!(lit_hw.hz, 1_008_000_000);
    }

    #[test]
    fn tier2_recover_cluster_validates_margin_against_live_measured_voltage() {
        let (mut coord, mut lit_hw, mut big_hw) =
            build_coordinator(OppAdmissionTier::Tier2DynamicMargin);
        coord
            .refresh_limits(Some(35_000), Some(35_000), &mut lit_hw, &mut big_hw)
            .unwrap();

        // Fail Tier-2 upshift 1200 MHz -> 2208 MHz on step 4 (final clock write).
        // Hardware is safely parked at (816 MHz, 950 mV, rm=1).
        big_hw.fail_clock_on = Some(2_208_000_000);
        assert_eq!(
            coord.set_frequency(CpuCluster::Big, 2_208_000_000, &mut lit_hw, &mut big_hw),
            Err(TransitionError::ClockWriteFailed)
        );
        assert!(coord.big.faulted);
        assert_eq!(
            (big_hw.hz, big_hw.uv, big_hw.margin),
            (816_000_000, 950_000, 1)
        );
        big_hw.fail_clock_on = None;

        // Mismatched margin for live 950 mV (rm=3 instead of rm=1) must be rejected.
        big_hw.margin = 3;
        assert_eq!(
            coord.recover_cluster(CpuCluster::Big, &mut big_hw),
            Err(TransitionError::MarginReadbackMismatch {
                expected: 1,
                actual: 3,
            })
        );
        assert!(coord.big.faulted);

        // Real parked state (816 MHz, 950 mV, rm=1) recovers cleanly!
        big_hw.margin = 1;
        let recovered = coord.recover_cluster(CpuCluster::Big, &mut big_hw).unwrap();
        assert_eq!(
            recovered,
            HardwarePoint {
                frequency_hz: 816_000_000,
                voltage_uv: 950_000,
                read_margin: 1,
            }
        );
        assert!(!coord.big.faulted);
        // Subsequent transition works normally (e.g. step back to 1200 MHz / 750 mV / rm=3).
        coord
            .set_frequency(CpuCluster::Big, 1_200_000_000, &mut lit_hw, &mut big_hw)
            .unwrap();
        assert_eq!(coord.big.current.frequency_hz, 1_200_000_000);
        assert_eq!(coord.big.current.read_margin, 3);
    }
}
