//! RK3576 DMC (DDR Memory Controller) OPP parser, BL31 rate intersection,
//! thermal guardrails, and Stage-A/Stage-B transactional scaling engine.
//!
//! Pure domain logic with zero MMIO or OS dependencies so the exact board DTB
//! (`os/StarryOS/configs/board/rock-4d.dtb`) and every safety invariant can be
//! tested deterministically offline.

use alloc::{format, vec::Vec};

use fdt_edit::{Fdt, Node, Phandle};

use super::cpufreq_opp::{OtpOppInfo, quantize_rk806_uv};

/// RK3576 SCMI clock ID for the DDR memory controller (`clocks = <scmi 0x226>`).
pub const SCMI_CLK_DMC: u32 = 0x226;

/// Rockchip ARM SIP SMC function ID for universally read-only SiP service version.
pub const ROCKCHIP_SIP_VERSION: u32 = 0x8200_0001;
/// Rockchip ARM SIP SMC function ID for DRAM frequency queries.
pub const ROCKCHIP_SIP_DRAM_FREQ: u32 = 0x8200_0008;
/// Universally read-only SIP subcommand: read current DRAM rate from BL31.
pub const SIP_DRAM_GET_RATE: u32 = 0x05;

/// RK3576 TSADC thermal zone channel monitoring DDR (`ddr-thermal`).
pub const DDR_TSADC_CHANNEL: usize = 3;

/// Hard floor for the shared `vdd_logic_s0` (`DCDC_REG7`) rail.
///
/// On ROCK 4D, `DCDC_REG7` supplies both DDR memory interface (`mem-supply`)
/// and SoC/VOP display logic. DMC NEVER writes `DCDC_REG7`, and refuses any
/// active DDR scaling step if measured `vdd_logic_s0` falls below this floor.
pub const MIN_SAFE_VDD_LOGIC_UV: u32 = 750_000;

/// Default RK3576 DMC low-temperature threshold (`15 C` in millidegrees).
pub const DEFAULT_DMC_LOW_TEMP_MC: i32 = 15_000;
/// Default RK3576 DMC temperature hysteresis (`5 C` in millidegrees).
pub const DEFAULT_DMC_TEMP_HYST_MC: i32 = 5_000;
/// Default RK3576 DMC cold-temperature minimum `vdd_ddr_s0` (`750 mV`).
pub const DEFAULT_DMC_LOW_TEMP_MIN_UV: u32 = 750_000;

/// Passive DDR thermal cap entry (`75 C`) / exit (`70 C`) thresholds.
pub const DMC_THERMAL_PASSIVE_HIGH_MC: i32 = 75_000;
pub const DMC_THERMAL_PASSIVE_LOW_MC: i32 = 70_000;
/// Severe DDR thermal cap entry (`85 C`) / exit (`80 C`) thresholds.
pub const DMC_THERMAL_SEVERE_HIGH_MC: i32 = 85_000;
pub const DMC_THERMAL_SEVERE_LOW_MC: i32 = 80_000;

/// Passive DDR frequency cap (`1560 MHz` — keeps `vdd_ddr_s0` at `750 mV`,
/// avoiding the `2736 MHz` / `825 mV` peak on a heatsink-less board).
pub const DMC_THERMAL_PASSIVE_CAP_HZ: u64 = 1_560_000_000;
/// Severe DDR frequency cap (`1068 MHz`).
pub const DMC_THERMAL_SEVERE_CAP_HZ: u64 = 1_068_000_000;

/// Operating mode of the RK3576 DMC driver.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DmcScalingMode {
    /// Stage A (default): read-only telemetry and firmware discovery; all
    /// frequency-change writes fail with [`DmcError::ReadOnlyMode`].
    ReadOnlyStageA,
    /// Stage B (opt-in): active transactional DDR scaling, admitted ONLY when
    /// `dmc.scaling=1` is present in bootargs AND BL31 advertises `>= 2`
    /// matching OPPs AND `vdd_logic_s0 >= 750 mV`.
    ActiveStageB,
}

impl DmcScalingMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ReadOnlyStageA => "read-only",
            Self::ActiveStageB => "active",
        }
    }

    pub const fn governor_str(self) -> &'static str {
        match self {
            Self::ReadOnlyStageA => "readonly",
            Self::ActiveStageB => "userspace",
        }
    }
}

/// One validated RK3576 DMC operating point parsed from `/dmc-opp-table`.
///
/// Each OPP carries a 6-cell `opp-microvolt` tuple:
/// `[center_target, center_min, center_max, mem_target, mem_min, mem_max]`,
/// corresponding to `center-supply` (`vdd_ddr_s0` / `DCDC_REG10`) and
/// `mem-supply` (`vdd_logic_s0` / `DCDC_REG7`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DmcOpp {
    pub frequency_hz: u64,
    pub center_target_uv: u32,
    pub center_min_uv: u32,
    pub center_max_uv: u32,
    pub mem_target_uv: u32,
    pub mem_min_uv: u32,
    pub mem_max_uv: u32,
}

/// Parsed `/dmc-opp-table` metadata and validated OPPs.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DmcOppTable {
    pub opps: Vec<DmcOpp>,
    pub low_temp_mc: i32,
    pub temp_hysteresis_mc: i32,
    pub low_temp_min_uv: u32,
    pub center_reg_min_uv: u32,
    pub center_reg_max_uv: u32,
    pub mem_reg_min_uv: u32,
    pub mem_reg_max_uv: u32,
}

impl DmcOppTable {
    pub fn find_opp(&self, frequency_hz: u64) -> Option<DmcOpp> {
        self.opps
            .iter()
            .copied()
            .find(|opp| opp.frequency_hz == frequency_hz)
    }

    /// Required `vdd_ddr_s0` (`center-supply`) voltage for `opp` under the
    /// current cold-temperature state.
    pub fn effective_center_uv(&self, opp: &DmcOpp, cold_floor_active: bool) -> u32 {
        let base = if cold_floor_active {
            opp.center_target_uv.max(self.low_temp_min_uv)
        } else {
            opp.center_target_uv
        };
        let cap = opp.center_max_uv.min(self.center_reg_max_uv);
        quantize_rk806_uv(base).unwrap_or(base).min(cap)
    }

    /// Minimum `vdd_logic_s0` (`mem-supply`) voltage required for `opp`,
    /// always enforcing [`MIN_SAFE_VDD_LOGIC_UV`].
    pub const fn required_logic_uv(&self, opp: &DmcOpp) -> u32 {
        if opp.mem_target_uv > MIN_SAFE_VDD_LOGIC_UV {
            opp.mem_target_uv
        } else {
            MIN_SAFE_VDD_LOGIC_UV
        }
    }
}

/// Errors encountered while parsing `/dmc-opp-table`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DmcOppError {
    MissingTable,
    UnsupportedCompatible,
    InvalidVoltageTuple,
    VoltageOutOfRange,
    DuplicateFrequency,
    EmptyTable,
}

/// BL31-advertised rate description returned by SCMI `CLOCK_DESCRIBE_RATES(550)`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AdvertisedRates {
    Discrete(Vec<u64>),
    Range {
        min_hz: u64,
        max_hz: u64,
        step_hz: u64,
    },
}

impl AdvertisedRates {
    /// Returns true if `hz` is explicitly trained/advertised by BL31.
    pub fn contains(&self, hz: u64) -> bool {
        match self {
            Self::Discrete(rates) => rates.contains(&hz),
            Self::Range {
                min_hz,
                max_hz,
                step_hz,
            } => {
                if hz < *min_hz || hz > *max_hz {
                    return false;
                }
                if *step_hz == 0 {
                    hz == *min_hz
                } else {
                    (hz - *min_hz).is_multiple_of(*step_hz)
                }
            }
        }
    }
}

/// Parse `dmc.scaling=1` strictly from kernel boot arguments.
///
/// Defaults to `false` (Stage A read-only) unless the exact whitespace-delimited
/// token `dmc.scaling=1` appears (last `dmc.scaling=` token wins).
pub fn parse_dmc_scaling_bootarg(bootargs: Option<&str>) -> bool {
    let value = bootargs.and_then(|args| {
        args.split_whitespace()
            .filter_map(|tok| tok.strip_prefix("dmc.scaling="))
            .next_back()
    });
    matches!(value, Some("1"))
}

/// Decode a 1-byte `log-leakage` OTP value into a voltage grade using
/// `rockchip,leakage-voltage-sel = <min max grade ...>`.
pub fn select_leakage_grade(sel_cells: &[u32], leakage: u8) -> u8 {
    let (triples, rem) = sel_cells.as_chunks::<3>();
    if !rem.is_empty() {
        return 0;
    }
    let val = u32::from(leakage);
    for &[min, max, grade] in triples {
        if val >= min && val <= max {
            return u8::try_from(grade).unwrap_or(0);
        }
    }
    0
}

fn parse_six_cell_voltage(
    node: &Node,
    key: &str,
) -> Result<(u32, u32, u32, u32, u32, u32), DmcOppError> {
    let prop = node
        .get_property(key)
        .ok_or(DmcOppError::InvalidVoltageTuple)?;
    let mut c = prop.get_u32_iter();
    match (
        c.next(),
        c.next(),
        c.next(),
        c.next(),
        c.next(),
        c.next(),
        c.next(),
    ) {
        (Some(ct), Some(cmin), Some(cmax), Some(mt), Some(mmin), Some(mmax), None)
            if cmin <= ct && ct <= cmax && mmin <= mt && mt <= mmax =>
        {
            Ok((ct, cmin, cmax, mt, mmin, mmax))
        }
        _ => Err(DmcOppError::InvalidVoltageTuple),
    }
}

fn select_dmc_voltage(
    node: &Node,
    grade: u8,
) -> Result<(u32, u32, u32, u32, u32, u32), DmcOppError> {
    if grade > 0 {
        let key = format!("opp-microvolt-L{grade}");
        if node.get_property(&key).is_some() {
            return parse_six_cell_voltage(node, &key);
        }
    }
    parse_six_cell_voltage(node, "opp-microvolt")
}

/// Parse `/dmc-opp-table` by FDT phandle.
#[allow(clippy::too_many_arguments)]
pub fn parse_dmc_opp_table_by_phandle(
    fdt: &Fdt,
    table_phandle: Phandle,
    center_reg_min_uv: u32,
    center_reg_max_uv: u32,
    mem_reg_min_uv: u32,
    mem_reg_max_uv: u32,
    grade: u8,
    otp_opp_info: OtpOppInfo,
) -> Result<DmcOppTable, DmcOppError> {
    let table = fdt
        .get_by_phandle(table_phandle)
        .ok_or(DmcOppError::MissingTable)?;
    parse_dmc_opp_table(
        fdt,
        table.as_node(),
        center_reg_min_uv,
        center_reg_max_uv,
        mem_reg_min_uv,
        mem_reg_max_uv,
        grade,
        otp_opp_info,
    )
}

/// Parse and validate an RK3576 `/dmc-opp-table` node.
#[allow(clippy::too_many_arguments)]
pub fn parse_dmc_opp_table(
    fdt: &Fdt,
    table: &Node,
    center_reg_min_uv: u32,
    center_reg_max_uv: u32,
    mem_reg_min_uv: u32,
    mem_reg_max_uv: u32,
    grade: u8,
    otp_opp_info: OtpOppInfo,
) -> Result<DmcOppTable, DmcOppError> {
    if center_reg_min_uv > center_reg_max_uv || mem_reg_min_uv > mem_reg_max_uv {
        return Err(DmcOppError::VoltageOutOfRange);
    }
    if !table.compatibles().any(|c| c == "operating-points-v2") {
        return Err(DmcOppError::UnsupportedCompatible);
    }

    let low_temp_mc = table
        .get_property("rockchip,low-temp")
        .and_then(|p| p.get_u32())
        .map(|v| v as i32)
        .unwrap_or(DEFAULT_DMC_LOW_TEMP_MC);
    let temp_hysteresis_mc = table
        .get_property("rockchip,temp-hysteresis")
        .and_then(|p| p.get_u32())
        .map(|v| v as i32)
        .unwrap_or(DEFAULT_DMC_TEMP_HYST_MC);
    let low_temp_min_uv = table
        .get_property("rockchip,low-temp-min-volt")
        .and_then(|p| p.get_u32())
        .unwrap_or(DEFAULT_DMC_LOW_TEMP_MIN_UV);

    let mut opps = Vec::new();
    for &child_id in table.children() {
        let Some(child) = fdt.node(child_id) else {
            continue;
        };
        let Some(frequency_hz) = child.get_property("opp-hz").and_then(|p| p.get_u64()) else {
            continue;
        };
        if opps.iter().any(|o: &DmcOpp| o.frequency_hz == frequency_hz) {
            return Err(DmcOppError::DuplicateFrequency);
        }
        let (ct, cmin, cmax, mt, mmin, mmax) = select_dmc_voltage(child, grade)?;
        let center_cap = cmax.min(center_reg_max_uv);
        let mem_cap = mmax.min(mem_reg_max_uv);
        if cmin < center_reg_min_uv || ct < center_reg_min_uv || ct > center_cap {
            return Err(DmcOppError::VoltageOutOfRange);
        }
        if mmin < mem_reg_min_uv || mt < mem_reg_min_uv || mt > mem_cap {
            return Err(DmcOppError::VoltageOutOfRange);
        }

        let cal_center = ct
            .saturating_add(otp_opp_info.offset_uv(frequency_hz))
            .min(center_cap);
        let center_target_uv =
            quantize_rk806_uv(cal_center).ok_or(DmcOppError::VoltageOutOfRange)?;
        if center_target_uv > center_cap {
            return Err(DmcOppError::VoltageOutOfRange);
        }
        // Preserve shared SoC/VOP logic rail safety invariant.
        let mem_target_uv = mt.max(MIN_SAFE_VDD_LOGIC_UV).min(mem_cap);

        opps.push(DmcOpp {
            frequency_hz,
            center_target_uv,
            center_min_uv: cmin.max(center_reg_min_uv),
            center_max_uv: center_cap,
            mem_target_uv,
            mem_min_uv: mmin.max(mem_reg_min_uv),
            mem_max_uv: mem_cap,
        });
    }

    opps.sort_unstable_by_key(|opp| opp.frequency_hz);
    if opps.is_empty() {
        return Err(DmcOppError::EmptyTable);
    }

    Ok(DmcOppTable {
        opps,
        low_temp_mc,
        temp_hysteresis_mc,
        low_temp_min_uv,
        center_reg_min_uv,
        center_reg_max_uv,
        mem_reg_min_uv,
        mem_reg_max_uv,
    })
}

/// Intersect DTB DMC OPPs with BL31-advertised rates (`CLOCK_DESCRIBE_RATES(550)`).
pub fn intersect_with_bl31_rates(
    table: &DmcOppTable,
    advertised: &[AdvertisedRates],
) -> Vec<DmcOpp> {
    table
        .opps
        .iter()
        .copied()
        .filter(|opp| advertised.iter().any(|r| r.contains(opp.frequency_hz)))
        .collect()
}

/// DDR thermal throttle level with hysteresis.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DmcThermalLevel {
    None,
    PassiveCap,
    SevereCap,
    SensorLostFailClosed,
}

/// Stateful DDR thermal hysteresis tracker.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DmcThermalState {
    pub low_temp_mc: i32,
    pub temp_hysteresis_mc: i32,
    pub cold_floor_active: bool,
    pub throttle: DmcThermalLevel,
    pub last_temp_mc: Option<i32>,
}

impl DmcThermalState {
    pub const fn new(low_temp_mc: i32, temp_hysteresis_mc: i32) -> Self {
        Self {
            low_temp_mc,
            temp_hysteresis_mc,
            cold_floor_active: true,
            throttle: DmcThermalLevel::None,
            last_temp_mc: None,
        }
    }

    pub fn update(&mut self, temp_mc: Option<i32>) {
        self.last_temp_mc = temp_mc;
        let Some(temp) = temp_mc else {
            self.cold_floor_active = true;
            self.throttle = DmcThermalLevel::SensorLostFailClosed;
            return;
        };

        if temp <= self.low_temp_mc {
            self.cold_floor_active = true;
        } else if temp >= self.low_temp_mc.saturating_add(self.temp_hysteresis_mc) {
            self.cold_floor_active = false;
        }

        self.throttle = match self.throttle {
            DmcThermalLevel::SevereCap => {
                if temp <= DMC_THERMAL_PASSIVE_LOW_MC {
                    DmcThermalLevel::None
                } else if temp <= DMC_THERMAL_SEVERE_LOW_MC {
                    DmcThermalLevel::PassiveCap
                } else {
                    DmcThermalLevel::SevereCap
                }
            }
            DmcThermalLevel::PassiveCap | DmcThermalLevel::SensorLostFailClosed => {
                if temp >= DMC_THERMAL_SEVERE_HIGH_MC {
                    DmcThermalLevel::SevereCap
                } else if temp <= DMC_THERMAL_PASSIVE_LOW_MC {
                    DmcThermalLevel::None
                } else {
                    DmcThermalLevel::PassiveCap
                }
            }
            DmcThermalLevel::None => {
                if temp >= DMC_THERMAL_SEVERE_HIGH_MC {
                    DmcThermalLevel::SevereCap
                } else if temp >= DMC_THERMAL_PASSIVE_HIGH_MC {
                    DmcThermalLevel::PassiveCap
                } else {
                    DmcThermalLevel::None
                }
            }
        };
    }

    pub const fn max_frequency_hz(self) -> Option<u64> {
        match self.throttle {
            DmcThermalLevel::None => None,
            DmcThermalLevel::PassiveCap | DmcThermalLevel::SensorLostFailClosed => {
                Some(DMC_THERMAL_PASSIVE_CAP_HZ)
            }
            DmcThermalLevel::SevereCap => Some(DMC_THERMAL_SEVERE_CAP_HZ),
        }
    }
}

/// Errors returned by RK3576 DMC operations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DmcError {
    ReadOnlyMode,
    OppUnavailable,
    LogicRailTooLow { required_uv: u32, actual_uv: u32 },
    ClockReadFailed,
    ClockWriteFailed,
    ClockReadbackMismatch { expected_hz: u64, actual_hz: u64 },
    VoltageReadFailed,
    ExternalDvs,
    RailDisabled,
    VoltageWriteFailed,
    VoltageInsufficient { required_uv: u32, actual_uv: u32 },
    FaultedLatched,
}

/// Abstract hardware backend for deterministic DMC Stage A/B testing.
pub trait DmcHardware {
    fn get_rate_hz(&mut self) -> Result<u64, DmcError>;
    fn set_rate_hz(&mut self, hz: u64) -> Result<(), DmcError>;
    fn get_ddr_uv(&mut self) -> Result<u32, DmcError>;
    fn set_ddr_uv(&mut self, uv: u32) -> Result<u32, DmcError>;
    fn get_logic_uv(&mut self) -> Result<u32, DmcError>;
}

/// Immutable telemetry snapshot reported to `/sys/class/devfreq/dmc`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DmcSnapshot {
    /// Last good clock sample. Only a valid sample describes the live clock.
    pub cur_freq_hz: u64,
    pub cur_freq_valid: bool,
    pub requested_hz: Option<u64>,
    pub dtb_frequencies_hz: Vec<u64>,
    pub intersected_frequencies_hz: Vec<u64>,
    pub available_frequencies_hz: Vec<u64>,
    pub min_freq_hz: u64,
    pub max_freq_hz: u64,
    pub vdd_ddr_uv: u32,
    pub vdd_logic_uv: u32,
    pub ddr_error: Option<DmcError>,
    pub logic_error: Option<DmcError>,
    pub temp_mc: Option<i32>,
    pub mode: DmcScalingMode,
    pub sip_version: Option<u32>,
    pub faulted: bool,
}

/// Two-stage RK3576 DMC controller.
pub struct Rk3576DmcController {
    table: DmcOppTable,
    admitted_opps: Vec<DmcOpp>,
    mode: DmcScalingMode,
    thermal: DmcThermalState,
    current_hz: u64,
    requested_hz: Option<u64>,
    current_ddr_uv: u32,
    last_logic_uv: u32,
    sip_version: Option<u32>,
    faulted: bool,
}

impl Rk3576DmcController {
    /// Construct a DMC controller from parsed DTB table, BL31 advertised rates,
    /// and boot discovery telemetry.
    ///
    /// Enters [`DmcScalingMode::ActiveStageB`] ONLY if:
    /// 1. `scaling_requested` is `true` (`dmc.scaling=1` bootarg),
    /// 2. Both DDR and logic rails are enabled with a confirmed active selector,
    /// 3. `boot_logic_uv >= MIN_SAFE_VDD_LOGIC_UV`,
    /// 4. BL31 advertised at least 2 DTB OPPs including the boot rate and
    ///    at least one safe target for the most restrictive thermal cap.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        table: DmcOppTable,
        advertised: &[AdvertisedRates],
        scaling_requested: bool,
        rails_trusted: bool,
        boot_hz: u64,
        boot_ddr_uv: u32,
        boot_logic_uv: u32,
        sip_version: Option<u32>,
    ) -> Self {
        let intersected = intersect_with_bl31_rates(&table, advertised);
        let stage_b_eligible = scaling_requested
            && rails_trusted
            && boot_logic_uv >= MIN_SAFE_VDD_LOGIC_UV
            && intersected.len() >= 2
            && intersected
                .iter()
                .any(|o| o.frequency_hz <= DMC_THERMAL_SEVERE_CAP_HZ)
            && intersected.iter().any(|o| o.frequency_hz == boot_hz);

        let mode = if stage_b_eligible {
            DmcScalingMode::ActiveStageB
        } else {
            DmcScalingMode::ReadOnlyStageA
        };

        let thermal = DmcThermalState::new(table.low_temp_mc, table.temp_hysteresis_mc);
        Self {
            table,
            admitted_opps: intersected,
            mode,
            thermal,
            current_hz: boot_hz,
            requested_hz: None,
            current_ddr_uv: boot_ddr_uv,
            last_logic_uv: boot_logic_uv,
            sip_version,
            faulted: false,
        }
    }

    pub const fn mode(&self) -> DmcScalingMode {
        self.mode
    }

    pub const fn is_faulted(&self) -> bool {
        self.faulted
    }

    /// Admitted OPPs currently permitted under DDR thermal caps.
    pub fn effective_opps(&self) -> Vec<DmcOpp> {
        let Some(cap_hz) = self.thermal.max_frequency_hz() else {
            return self.admitted_opps.clone();
        };
        self.admitted_opps
            .iter()
            .copied()
            .filter(|opp| opp.frequency_hz <= cap_hz)
            .collect()
    }

    /// Build a live telemetry snapshot (reads current rails/clock when possible).
    pub fn snapshot<H: DmcHardware>(&mut self, hw: &mut H, temp_mc: Option<i32>) -> DmcSnapshot {
        self.thermal.update(temp_mc);
        let rate = hw.get_rate_hz();
        if let Ok(hz) = rate {
            self.current_hz = hz;
        }
        let ddr = hw.get_ddr_uv();
        let logic = hw.get_logic_uv();
        if self.mode == DmcScalingMode::ActiveStageB && (ddr.is_err() || logic.is_err()) {
            self.faulted = true;
        }
        if let Ok(ddr) = ddr {
            self.current_ddr_uv = ddr;
        }
        if let Ok(logic) = logic {
            self.last_logic_uv = logic;
        }
        let eff = self.effective_opps();
        let avail: Vec<u64> = eff.iter().map(|o| o.frequency_hz).collect();
        let min_freq_hz = avail.first().copied().unwrap_or_default();
        let max_freq_hz = avail.last().copied().unwrap_or_default();
        DmcSnapshot {
            cur_freq_hz: self.current_hz,
            cur_freq_valid: rate.is_ok(),
            requested_hz: self.requested_hz,
            dtb_frequencies_hz: self.table.opps.iter().map(|o| o.frequency_hz).collect(),
            intersected_frequencies_hz: self.admitted_opps.iter().map(|o| o.frequency_hz).collect(),
            available_frequencies_hz: avail,
            min_freq_hz,
            max_freq_hz,
            vdd_ddr_uv: self.current_ddr_uv,
            vdd_logic_uv: self.last_logic_uv,
            ddr_error: ddr.err(),
            logic_error: logic.err(),
            temp_mc,
            mode: self.mode,
            sip_version: self.sip_version,
            faulted: self.faulted,
        }
    }

    /// Enforce cooling independently of userspace requests. A tick can only
    /// hold or lower the clock. In Stage A even a sensor outage is read-only.
    pub fn thermal_tick<H: DmcHardware>(
        &mut self,
        temp_mc: Option<i32>,
        hw: &mut H,
    ) -> Result<(), DmcError> {
        if self.mode == DmcScalingMode::ReadOnlyStageA {
            return Ok(());
        }
        self.update_target(None, temp_mc, hw)
    }

    /// Perform a Stage-B transactional DDR frequency transition.
    ///
    /// - Rejects in Stage-A read-only mode with [`DmcError::ReadOnlyMode`].
    /// - Rejects when fault-latched with [`DmcError::FaultedLatched`].
    /// - Enforces `vdd_logic_s0 >= max(opp.mem_target_uv, 750 mV)` before any write.
    /// - Upshift: `vdd_ddr_s0` (stepped verified) -> SCMI clock + readback.
    /// - Downshift: SCMI clock + readback -> `vdd_ddr_s0` (stepped verified).
    pub fn set_frequency<H: DmcHardware>(
        &mut self,
        target_hz: u64,
        temp_mc: Option<i32>,
        hw: &mut H,
    ) -> Result<(), DmcError> {
        self.update_target(Some(target_hz), temp_mc, hw)?;
        // Thermal enforcement never changes the last accepted userspace request.
        self.requested_hz = Some(target_hz);
        Ok(())
    }

    fn update_target<H: DmcHardware>(
        &mut self,
        request: Option<u64>,
        temp_mc: Option<i32>,
        hw: &mut H,
    ) -> Result<(), DmcError> {
        if self.mode != DmcScalingMode::ActiveStageB {
            return Err(DmcError::ReadOnlyMode);
        }
        if self.faulted {
            return Err(DmcError::FaultedLatched);
        }
        self.thermal.update(temp_mc);

        let cap = self.thermal.max_frequency_hz().unwrap_or(u64::MAX);
        self.current_hz = hw.get_rate_hz().inspect_err(|_| self.faulted = true)?;
        if !self
            .admitted_opps
            .iter()
            .any(|opp| opp.frequency_hz == self.current_hz)
        {
            self.faulted = true;
            return Err(DmcError::OppUnavailable);
        }
        let opp = self
            .admitted_opps
            .iter()
            .rev()
            .copied()
            .find(|opp| {
                opp.frequency_hz <= cap
                    && match request {
                        Some(hz) => opp.frequency_hz == hz,
                        None => opp.frequency_hz <= self.current_hz,
                    }
            })
            .ok_or(DmcError::OppUnavailable)?;
        let target_hz = opp.frequency_hz;
        let downshift = target_hz < self.current_hz;
        let required_logic = self.table.required_logic_uv(&opp);
        self.verify_rails(hw, required_logic)?;
        let target_ddr_uv = self
            .table
            .effective_center_uv(&opp, self.thermal.cold_floor_active);

        // Recheck both control sources at each boundary. A failed rail
        // observation never authorizes a clock change based on cached state.
        if target_ddr_uv > self.current_ddr_uv {
            self.apply_ddr_voltage(target_ddr_uv, hw)?;
            self.verify_rails(hw, required_logic)?;
            if self.current_ddr_uv < target_ddr_uv {
                self.faulted = true;
                return Err(DmcError::VoltageInsufficient {
                    required_uv: target_ddr_uv,
                    actual_uv: self.current_ddr_uv,
                });
            }
        }
        if target_hz != self.current_hz {
            self.apply_ddr_clock(target_hz, hw)?;
            self.verify_rails(hw, required_logic)?;
        }
        if (request.is_some() || downshift) && target_ddr_uv < self.current_ddr_uv {
            self.apply_ddr_voltage(target_ddr_uv, hw)?;
        }
        Ok(())
    }

    fn verify_rails<H: DmcHardware>(
        &mut self,
        hw: &mut H,
        required_uv: u32,
    ) -> Result<(), DmcError> {
        self.current_ddr_uv = hw.get_ddr_uv().inspect_err(|_| self.faulted = true)?;
        let actual_uv = hw.get_logic_uv().inspect_err(|_| self.faulted = true)?;
        self.last_logic_uv = actual_uv;
        if actual_uv < required_uv {
            return Err(DmcError::LogicRailTooLow {
                required_uv,
                actual_uv,
            });
        }
        Ok(())
    }

    fn apply_ddr_voltage<H: DmcHardware>(
        &mut self,
        target_ddr_uv: u32,
        hw: &mut H,
    ) -> Result<(), DmcError> {
        let actual_uv = match hw.set_ddr_uv(target_ddr_uv) {
            Ok(uv) => uv,
            Err(err) => {
                self.faulted = true;
                return Err(err);
            }
        };
        if actual_uv < target_ddr_uv {
            self.faulted = true;
            return Err(DmcError::VoltageInsufficient {
                required_uv: target_ddr_uv,
                actual_uv,
            });
        }
        self.current_ddr_uv = actual_uv;
        Ok(())
    }

    fn apply_ddr_clock<H: DmcHardware>(
        &mut self,
        target_hz: u64,
        hw: &mut H,
    ) -> Result<(), DmcError> {
        if let Err(err) = hw.set_rate_hz(target_hz) {
            self.faulted = true;
            return Err(err);
        }
        let actual_hz = match hw.get_rate_hz() {
            Ok(hz) => hz,
            Err(err) => {
                self.faulted = true;
                return Err(err);
            }
        };
        if actual_hz != target_hz {
            self.faulted = true;
            return Err(DmcError::ClockReadbackMismatch {
                expected_hz: target_hz,
                actual_hz,
            });
        }
        self.current_hz = actual_hz;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROCK4D_DTB: &[u8] =
        include_bytes!("../../../../../../../os/StarryOS/configs/board/rock-4d.dtb");

    #[derive(Clone, Debug, Eq, PartialEq)]
    enum DmcOp {
        SetDdrUv(u32),
        SetClock(u64),
    }

    struct MockDmcHw {
        hz: u64,
        ddr_uv: u32,
        logic_uv: u32,
        ops: Vec<DmcOp>,
        clock_error: Option<DmcError>,
        ddr_error: Option<DmcError>,
        logic_error: Option<DmcError>,
        fail_clock_on: Option<u64>,
        mismatch_clock_on: Option<u64>,
        fail_ddr_uv_on: Option<u32>,
        short_ddr_uv_on: Option<(u32, u32)>,
    }

    impl MockDmcHw {
        fn new(hz: u64, ddr_uv: u32, logic_uv: u32) -> Self {
            Self {
                hz,
                ddr_uv,
                logic_uv,
                ops: Vec::new(),
                clock_error: None,
                ddr_error: None,
                logic_error: None,
                fail_clock_on: None,
                mismatch_clock_on: None,
                fail_ddr_uv_on: None,
                short_ddr_uv_on: None,
            }
        }
    }

    impl DmcHardware for MockDmcHw {
        fn get_rate_hz(&mut self) -> Result<u64, DmcError> {
            self.clock_error.map_or(Ok(self.hz), Err)
        }
        fn set_rate_hz(&mut self, hz: u64) -> Result<(), DmcError> {
            if self.fail_clock_on == Some(hz) {
                return Err(DmcError::ClockWriteFailed);
            }
            self.ops.push(DmcOp::SetClock(hz));
            if self.mismatch_clock_on != Some(hz) {
                self.hz = hz;
            }
            Ok(())
        }
        fn get_ddr_uv(&mut self) -> Result<u32, DmcError> {
            self.ddr_error.map_or(Ok(self.ddr_uv), Err)
        }
        fn set_ddr_uv(&mut self, uv: u32) -> Result<u32, DmcError> {
            if self.fail_ddr_uv_on == Some(uv) {
                return Err(DmcError::VoltageWriteFailed);
            }
            self.ops.push(DmcOp::SetDdrUv(uv));
            if let Some((target, actual)) = self.short_ddr_uv_on
                && target == uv
            {
                self.ddr_uv = actual;
                return Ok(actual);
            }
            self.ddr_uv = uv;
            Ok(uv)
        }
        fn get_logic_uv(&mut self) -> Result<u32, DmcError> {
            self.logic_error.map_or(Ok(self.logic_uv), Err)
        }
    }

    fn rock4d_dmc_table() -> DmcOppTable {
        let fdt = Fdt::from_bytes(ROCK4D_DTB).unwrap();
        let node = fdt.get_by_path("/dmc-opp-table").unwrap();
        parse_dmc_opp_table(
            &fdt,
            node.as_node(),
            550_000,
            1_200_000,
            550_000,
            800_000,
            0,
            OtpOppInfo::default(),
        )
        .unwrap()
    }

    #[test]
    fn parses_real_rock4d_dmc_opp_table_with_six_cell_tuples() {
        let table = rock4d_dmc_table();
        assert_eq!(table.low_temp_mc, 15_000);
        assert_eq!(table.temp_hysteresis_mc, 5_000);
        assert_eq!(table.low_temp_min_uv, 750_000);
        let freqs: Vec<u64> = table.opps.iter().map(|o| o.frequency_hz).collect();
        assert_eq!(
            freqs,
            vec![528_000_000, 1_068_000_000, 1_560_000_000, 2_736_000_000]
        );
        assert_eq!(
            table.find_opp(528_000_000).unwrap().center_target_uv,
            750_000
        );
        assert_eq!(
            table.find_opp(1_560_000_000).unwrap().center_target_uv,
            750_000
        );
        assert_eq!(
            table.find_opp(2_736_000_000).unwrap().center_target_uv,
            825_000
        );
        for opp in &table.opps {
            assert_eq!(opp.mem_target_uv, 750_000);
        }
    }

    #[test]
    fn parses_dmc_scaling_bootarg_strictly() {
        assert!(!parse_dmc_scaling_bootarg(None));
        assert!(!parse_dmc_scaling_bootarg(Some("console=ttyS0")));
        assert!(!parse_dmc_scaling_bootarg(Some("dmc.scaling=0")));
        assert!(!parse_dmc_scaling_bootarg(Some("dmc.scaling=true")));
        assert!(!parse_dmc_scaling_bootarg(Some("xdmc.scaling=1")));
        assert!(!parse_dmc_scaling_bootarg(Some("dmc.scaling=10")));
        assert!(!parse_dmc_scaling_bootarg(Some("foo=dmc.scaling=1")));
        assert!(parse_dmc_scaling_bootarg(Some(
            "console=ttyS0 dmc.scaling=1"
        )));
        assert!(!parse_dmc_scaling_bootarg(Some(
            "dmc.scaling=1 dmc.scaling=0"
        )));
    }

    #[test]
    fn stage_a_empty_firmware_and_failed_sampling_are_visible() {
        let mut ctrl = Rk3576DmcController::new(
            rock4d_dmc_table(),
            &[],
            true,
            true,
            1_560_000_000,
            750_000,
            750_000,
            None,
        );
        let mut hw = MockDmcHw::new(528_000_000, 800_000, 750_000);
        hw.clock_error = Some(DmcError::ClockReadFailed);
        hw.ddr_error = Some(DmcError::VoltageReadFailed);
        hw.logic_error = Some(DmcError::VoltageReadFailed);
        let snap = ctrl.snapshot(&mut hw, Some(40_000));
        assert_eq!(snap.mode, DmcScalingMode::ReadOnlyStageA);
        assert_eq!(
            snap.dtb_frequencies_hz,
            vec![528_000_000, 1_068_000_000, 1_560_000_000, 2_736_000_000]
        );
        assert!(snap.intersected_frequencies_hz.is_empty());
        assert!(snap.available_frequencies_hz.is_empty());
        assert_eq!((snap.min_freq_hz, snap.max_freq_hz), (0, 0));
        assert!(!snap.cur_freq_valid);
        assert_eq!(snap.requested_hz, None);
        assert_eq!(
            (snap.ddr_error, snap.logic_error),
            (
                Some(DmcError::VoltageReadFailed),
                Some(DmcError::VoltageReadFailed)
            )
        );
        hw.clock_error = None;
        hw.ddr_error = None;
        let recovered = ctrl.snapshot(&mut hw, None);
        assert!(recovered.cur_freq_valid);
        assert_eq!(recovered.cur_freq_hz, 528_000_000);
        assert_eq!(recovered.ddr_error, None);
        assert_eq!(recovered.logic_error, Some(DmcError::VoltageReadFailed));
        assert!(hw.ops.is_empty());
    }

    #[test]
    fn stage_a_default_is_readonly_and_rejects_writes() {
        let table = rock4d_dmc_table();
        let adv = [AdvertisedRates::Discrete(vec![
            528_000_000,
            1_068_000_000,
            1_560_000_000,
            2_736_000_000,
        ])];
        let mut ctrl = Rk3576DmcController::new(
            table,
            &adv,
            false, // bootarg omitted -> Stage A
            true,
            1_560_000_000,
            750_000,
            750_000,
            Some(0x102),
        );
        let mut hw = MockDmcHw::new(1_560_000_000, 750_000, 750_000);
        assert_eq!(ctrl.mode(), DmcScalingMode::ReadOnlyStageA);
        ctrl.thermal_tick(Some(86_000), &mut hw).unwrap();
        ctrl.thermal_tick(None, &mut hw).unwrap();
        assert_eq!(
            ctrl.snapshot(&mut hw, Some(86_000)).cur_freq_hz,
            1_560_000_000
        );
        assert_eq!(
            ctrl.set_frequency(2_736_000_000, Some(40_000), &mut hw),
            Err(DmcError::ReadOnlyMode)
        );
        assert!(hw.ops.is_empty());
    }

    #[test]
    fn periodic_thermal_control_clamps_live_clock_without_a_userspace_write() {
        let rates = [AdvertisedRates::Discrete(vec![
            528_000_000,
            1_560_000_000,
            2_736_000_000,
        ])];
        for (temp, expected) in [(Some(86_000), 528_000_000), (None, 1_560_000_000)] {
            let mut ctrl = Rk3576DmcController::new(
                rock4d_dmc_table(),
                &rates,
                true,
                true,
                1_560_000_000,
                750_000,
                750_000,
                None,
            );
            let mut hw = MockDmcHw::new(1_560_000_000, 750_000, 750_000);
            ctrl.set_frequency(2_736_000_000, Some(40_000), &mut hw)
                .unwrap();
            hw.ops.clear();
            let before = ctrl.snapshot(&mut hw, temp);
            assert_eq!(
                (before.cur_freq_hz, before.max_freq_hz),
                (2_736_000_000, expected)
            );
            assert!(hw.ops.is_empty());
            ctrl.thermal_tick(temp, &mut hw).unwrap();
            let after = ctrl.snapshot(&mut hw, temp);
            assert_eq!(after.requested_hz, Some(2_736_000_000));
            assert_eq!(after.cur_freq_hz, expected);
            assert!(after.cur_freq_hz <= after.max_freq_hz);
            assert!(
                matches!(hw.ops.as_slice(), [DmcOp::SetClock(hz), DmcOp::SetDdrUv(uv)] if *hz == expected && *uv == hw.ddr_uv)
            );
            hw.ops.clear();
            ctrl.thermal_tick(temp, &mut hw).unwrap();
            ctrl.thermal_tick(Some(40_000), &mut hw).unwrap();
            assert!(hw.ops.is_empty());
        }
    }

    #[test]
    fn thermal_downshift_readback_failure_never_reduces_voltage() {
        let rates = [AdvertisedRates::Discrete(vec![528_000_000, 2_736_000_000])];
        let mut ctrl = Rk3576DmcController::new(
            rock4d_dmc_table(),
            &rates,
            true,
            true,
            2_736_000_000,
            825_000,
            750_000,
            None,
        );
        let mut hw = MockDmcHw::new(2_736_000_000, 825_000, 750_000);
        hw.mismatch_clock_on = Some(528_000_000);
        assert!(matches!(
            ctrl.thermal_tick(Some(86_000), &mut hw),
            Err(DmcError::ClockReadbackMismatch { .. })
        ));
        assert_eq!(
            ctrl.thermal_tick(None, &mut hw),
            Err(DmcError::FaultedLatched)
        );
        assert_eq!(hw.ops, vec![DmcOp::SetClock(528_000_000)]);
        assert_eq!(hw.ddr_uv, 825_000);
    }

    #[test]
    fn stage_b_requires_at_least_one_opp_below_the_severe_cap() {
        let rates = [AdvertisedRates::Discrete(vec![
            1_560_000_000,
            2_736_000_000,
        ])];
        let mut ctrl = Rk3576DmcController::new(
            rock4d_dmc_table(),
            &rates,
            true,
            true,
            1_560_000_000,
            750_000,
            750_000,
            None,
        );
        let mut hw = MockDmcHw::new(1_560_000_000, 750_000, 750_000);
        assert_eq!(
            ctrl.set_frequency(1_560_000_000, Some(86_000), &mut hw),
            Err(DmcError::ReadOnlyMode)
        );
        let snap = ctrl.snapshot(&mut hw, Some(86_000));
        assert_eq!(snap.mode, DmcScalingMode::ReadOnlyStageA);
        assert!(snap.available_frequencies_hz.is_empty());
        assert!(hw.ops.is_empty());
    }

    #[test]
    fn stage_b_intersects_bl31_rates_enforces_logic_rail_ordering_thermal_and_fault_latch() {
        let table = rock4d_dmc_table();
        // BL31 only trained 528, 1560, 2736 MHz (1068 MHz unadvertised).
        let adv = [AdvertisedRates::Discrete(vec![
            528_000_000,
            1_560_000_000,
            2_736_000_000,
        ])];
        let mut ctrl = Rk3576DmcController::new(
            table,
            &adv,
            true,
            true,
            1_560_000_000,
            750_000,
            750_000,
            Some(0x102),
        );
        let mut hw = MockDmcHw::new(1_560_000_000, 750_000, 750_000);
        assert_eq!(ctrl.mode(), DmcScalingMode::ActiveStageB);

        // Unadvertised 1068 MHz must be rejected.
        assert_eq!(
            ctrl.set_frequency(1_068_000_000, Some(40_000), &mut hw),
            Err(DmcError::OppUnavailable)
        );

        // Logic rail < 750 mV aborts BEFORE any hardware write.
        hw.logic_uv = 737_500;
        assert_eq!(
            ctrl.set_frequency(2_736_000_000, Some(40_000), &mut hw),
            Err(DmcError::LogicRailTooLow {
                required_uv: 750_000,
                actual_uv: 737_500,
            })
        );
        assert!(hw.ops.is_empty());
        hw.logic_uv = 750_000;

        // Upshift 1560 -> 2736 MHz: vdd_ddr 825 mV BEFORE clock 2736 MHz!
        ctrl.set_frequency(2_736_000_000, Some(40_000), &mut hw)
            .unwrap();
        assert_eq!(
            hw.ops,
            vec![DmcOp::SetDdrUv(825_000), DmcOp::SetClock(2_736_000_000)]
        );

        // Downshift 2736 -> 1560 MHz: clock 1560 MHz BEFORE vdd_ddr 750 mV!
        hw.ops.clear();
        ctrl.set_frequency(1_560_000_000, Some(40_000), &mut hw)
            .unwrap();
        assert_eq!(
            hw.ops,
            vec![DmcOp::SetClock(1_560_000_000), DmcOp::SetDdrUv(750_000)]
        );

        // Thermal cap at >= 75 C blocks 2736 MHz while allowing 1560/528 MHz.
        assert_eq!(
            ctrl.set_frequency(2_736_000_000, Some(75_000), &mut hw),
            Err(DmcError::OppUnavailable)
        );
        // Sensor loss also blocks 2736 MHz fail-closed.
        assert_eq!(
            ctrl.set_frequency(2_736_000_000, None, &mut hw),
            Err(DmcError::OppUnavailable)
        );

        // Release thermal cap at 70 C, then inject clock readback mismatch -> fault latches!
        hw.mismatch_clock_on = Some(2_736_000_000);
        assert!(matches!(
            ctrl.set_frequency(2_736_000_000, Some(70_000), &mut hw),
            Err(DmcError::ClockReadbackMismatch { .. })
        ));
        assert!(ctrl.is_faulted());
        hw.mismatch_clock_on = None;
        assert_eq!(
            ctrl.set_frequency(528_000_000, Some(40_000), &mut hw),
            Err(DmcError::FaultedLatched)
        );
    }

    #[test]
    fn losing_either_rail_to_dvs_latches_before_the_first_write() {
        for logic in [true, false] {
            let adv = [AdvertisedRates::Discrete(vec![
                528_000_000,
                1_560_000_000,
                2_736_000_000,
            ])];
            let mut ctrl = Rk3576DmcController::new(
                rock4d_dmc_table(),
                &adv,
                true,
                true,
                1_560_000_000,
                750_000,
                750_000,
                None,
            );
            let mut hw = MockDmcHw::new(1_560_000_000, 750_000, 750_000);
            if logic {
                hw.logic_error = Some(DmcError::ExternalDvs);
            } else {
                hw.ddr_error = Some(DmcError::ExternalDvs);
            }
            assert_eq!(
                ctrl.set_frequency(2_736_000_000, Some(40_000), &mut hw),
                Err(DmcError::ExternalDvs)
            );
            let snap = ctrl.snapshot(&mut hw, Some(40_000));
            assert!(snap.faulted);
            assert_eq!(
                (snap.ddr_error, snap.logic_error),
                (hw.ddr_error, hw.logic_error)
            );
            hw.ddr_error = None;
            hw.logic_error = None;
            assert_eq!(
                ctrl.set_frequency(2_736_000_000, Some(40_000), &mut hw),
                Err(DmcError::FaultedLatched)
            );
            assert!(hw.ops.is_empty());
        }
    }

    #[test]
    fn mid_ramp_voltage_failure_latches_fault_and_prevents_undervolted_upshift() {
        let table = rock4d_dmc_table();
        let adv = [AdvertisedRates::Discrete(vec![
            528_000_000,
            1_560_000_000,
            2_736_000_000,
        ])];
        let mut ctrl = Rk3576DmcController::new(
            table.clone(),
            &adv,
            true,
            true,
            2_736_000_000,
            825_000,
            750_000,
            Some(0x10002),
        );
        let mut hw = MockDmcHw::new(2_736_000_000, 825_000, 750_000);

        // Downshift 2736 -> 1560 MHz: clock succeeds, mid-ramp set_ddr_uv(750mV) fails
        // leaving hardware rail partially stepped at 775 mV.
        hw.fail_ddr_uv_on = Some(750_000);
        assert_eq!(
            ctrl.set_frequency(1_560_000_000, Some(40_000), &mut hw),
            Err(DmcError::VoltageWriteFailed)
        );
        assert!(ctrl.is_faulted());

        // Subsequent upshift back to 2736 MHz MUST be rejected with FaultedLatched
        // and ZERO hardware operations (cannot skip voltage raise and undervolt DDR!).
        hw.fail_ddr_uv_on = None;
        hw.ops.clear();
        assert_eq!(
            ctrl.set_frequency(2_736_000_000, Some(40_000), &mut hw),
            Err(DmcError::FaultedLatched)
        );
        assert!(hw.ops.is_empty());

        // Also verify short readback (actual_uv < target_uv) on downshift/upshift latches fault.
        let mut ctrl2 = Rk3576DmcController::new(
            table,
            &adv,
            true,
            true,
            2_736_000_000,
            825_000,
            750_000,
            None,
        );
        let mut hw2 = MockDmcHw::new(2_736_000_000, 825_000, 750_000);
        hw2.short_ddr_uv_on = Some((750_000, 737_500));
        assert_eq!(
            ctrl2.set_frequency(1_560_000_000, Some(40_000), &mut hw2),
            Err(DmcError::VoltageInsufficient {
                required_uv: 750_000,
                actual_uv: 737_500,
            })
        );
        assert!(ctrl2.is_faulted());
    }
}
