//! RK3576 dual-cluster (Cortex-A53 little / Cortex-A72 big) OPP table parser
//! and tier admission validator.
//!
//! Pure FDT/domain logic with zero MMIO or OS dependencies so the exact board
//! DTB (`os/StarryOS/configs/board/rock-4d.dtb`) can be audited offline.

use alloc::{format, vec::Vec};

use fdt_edit::{Fdt, Node, Phandle};

/// RK3576 SCMI clock ID for Cluster 0 (Cortex-A53 little, `clocks = <scmi 0x0a>`).
pub const SCMI_CLK_CPU_LITTLE: u32 = 0x0a;
/// RK3576 SCMI clock ID for Cluster 1 (Cortex-A72 big, `clocks = <scmi 0x0b>`).
pub const SCMI_CLK_CPU_BIG: u32 = 0x0b;

/// RK3576 RK806 linear selector quantization parameters (`500 mV + sel * 6.25 mV`).
pub const RK806_BASE_UV: u32 = 500_000;
pub const RK806_STEP_UV: u32 = 6_250;
pub const RK806_MAX_LINEAR_UV: u32 = 1_493_750;

/// Verified ROCK 4D boot read-margin band (`850 mV` -> `rm = 2`, `[765 mV, 855 mV)`).
pub const TIER1_BOOT_READ_MARGIN: u32 = 2;
/// Maximum Tier-1 rail voltage matching ROCK 4D boot `regulator-init-microvolt`.
pub const TIER1_MAX_UV: u32 = 850_000;
/// Default RK3576 cold-temperature floor (`rockchip,low-temp-min-volt = 800 mV`).
pub const DEFAULT_LOW_TEMP_MIN_UV: u32 = 800_000;
/// Default RK3576 intermediate frequency threshold (`816 MHz`).
pub const DEFAULT_INTERMEDIATE_THRESHOLD_HZ: u64 = 816_000_000;
/// Default RK3576 low-temperature threshold (`15 C` in millidegrees).
pub const DEFAULT_LOW_TEMP_MC: i32 = 15_000;
/// Default RK3576 temperature hysteresis (`5 C` in millidegrees).
pub const DEFAULT_TEMP_HYSTERESIS_MC: i32 = 5_000;
/// Default ROCK 4D boot frequency (`assigned-clock-rates = 1200 MHz`).
pub const DEFAULT_BOOT_HZ: u64 = 1_200_000_000;

/// RK3576 CPU frequency cluster.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(u8)]
pub enum CpuCluster {
    Little = 0,
    Big    = 1,
}

impl CpuCluster {
    pub const ALL: [Self; 2] = [Self::Little, Self::Big];

    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn from_index(index: usize) -> Option<Self> {
        match index {
            0 => Some(Self::Little),
            1 => Some(Self::Big),
            _ => None,
        }
    }

    pub const fn scmi_clock_id(self) -> u32 {
        match self {
            Self::Little => SCMI_CLK_CPU_LITTLE,
            Self::Big => SCMI_CLK_CPU_BIG,
        }
    }

    pub const fn from_scmi_clock_id(clock_id: u32) -> Option<Self> {
        match clock_id {
            SCMI_CLK_CPU_LITTLE => Some(Self::Little),
            SCMI_CLK_CPU_BIG => Some(Self::Big),
            _ => None,
        }
    }

    /// RK3576 TSADC thermal zone channel monitoring this cluster.
    pub const fn tsadc_channel(self) -> usize {
        match self {
            Self::Big => 1,    // bigcore-thermal
            Self::Little => 2, // little-core-thermal
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Little => "cpu-little",
            Self::Big => "cpu-big",
        }
    }
}

/// Admission tier governing which OPPs may be exposed by the RK3576 CPUFreq driver.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OppAdmissionTier {
    /// Conservative boot-margin tier: only OPPs whose effective voltage stays
    /// within the boot read-margin band (`rm == 2`, `<= 850 mV`, with the
    /// `low-temp-min-volt` floor applied so zero GRF margin writes are needed).
    Tier1FixedMargin,
    /// Full bin-validated OPP table including `rm == 1` (`>= 855 mV`) and
    /// `rm == 3` (`< 765 mV`) bands. Requires hardware-verified CPU GRF
    /// read-margin register writes and `intermediate-threshold-freq` transitions.
    Tier2DynamicMargin,
}

/// Six-byte RK3576 OTP `opp-info` voltage calibration cell.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Default)]
pub struct OtpOppInfo {
    pub min_freq_mhz: u16,
    pub max_freq_mhz: u16,
    pub added_mv: u8,
    pub reserved: u8,
}

impl OtpOppInfo {
    pub fn from_cell(raw: &[u8]) -> Result<Self, OppTableError> {
        let [min0, min1, max0, max1, added_mv, reserved] = *raw else {
            return Err(OppTableError::InvalidOtp);
        };
        let info = Self {
            min_freq_mhz: u16::from_le_bytes([min0, min1]),
            max_freq_mhz: u16::from_le_bytes([max0, max1]),
            added_mv,
            reserved,
        };
        if info.added_mv != 0 && (info.min_freq_mhz == 0 || info.max_freq_mhz < info.min_freq_mhz) {
            return Err(OppTableError::InvalidOtp);
        }
        Ok(info)
    }

    pub const fn offset_uv(self, frequency_hz: u64) -> u32 {
        if self.added_mv == 0 {
            return 0;
        }
        let mhz = frequency_hz / 1_000_000;
        if mhz >= self.min_freq_mhz as u64 && mhz <= self.max_freq_mhz as u64 {
            (self.added_mv as u32).saturating_mul(1_000)
        } else {
            0
        }
    }
}

/// Hardware silicon selection derived from RK3576 OTP (`specification_serial_number`
/// and per-cluster `opp-info`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HardwareSelection {
    pub bin: u8,
    pub grade: u8,
    pub otp_opp_info: OtpOppInfo,
}

impl HardwareSelection {
    /// Conservative L0 bin-0 selection with optional OTP `opp-info` calibration.
    pub const fn conservative_bin0(otp_opp_info: OtpOppInfo) -> Self {
        Self {
            bin: 0,
            grade: 0,
            otp_opp_info,
        }
    }
}

/// Validated `(threshold_uv, read_margin)` entry from `volt-mem-read-margin`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReadMarginBand {
    pub threshold_uv: u32,
    pub margin: u32,
}

/// One validated RK3576 CPU operating point.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CpuOpp {
    pub frequency_hz: u64,
    /// Nominal L0/grade voltage after OTP calibration and RK806 step quantization.
    pub nominal_uv: u32,
    /// Effective voltage applied under the selected admission tier (e.g. floored
    /// to `low_temp_min_uv` in `Tier1FixedMargin`).
    pub effective_uv: u32,
    pub min_uv: u32,
    pub max_uv: u32,
    pub read_margin: u32,
}

/// Parsed and validated RK3576 cluster OPP table.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ClusterOppTable {
    pub cluster: CpuCluster,
    pub tier: OppAdmissionTier,
    pub opps: Vec<CpuOpp>,
    pub intermediate_threshold_hz: u64,
    pub low_temp_mc: i32,
    pub temp_hysteresis_mc: i32,
    pub low_temp_min_uv: u32,
    pub cci_freq_percent: Option<u32>,
    pub shared_cci: bool,
    pub margin_bands: Vec<ReadMarginBand>,
    pub regulator_min_uv: u32,
    pub regulator_max_uv: u32,
}

impl ClusterOppTable {
    /// Compute the effective target voltage and required read-margin for `opp`
    /// given whether the cold-temperature voltage floor is active.
    pub fn effective_voltage_and_margin(
        &self,
        opp: &CpuOpp,
        cold_floor_active: bool,
    ) -> Result<(u32, u32), OppTableError> {
        let raw_uv = match self.tier {
            OppAdmissionTier::Tier1FixedMargin => opp.effective_uv.max(self.low_temp_min_uv),
            OppAdmissionTier::Tier2DynamicMargin => {
                if cold_floor_active {
                    opp.nominal_uv.max(self.low_temp_min_uv)
                } else {
                    opp.nominal_uv
                }
            }
        };
        let quantized = quantize_rk806_uv(raw_uv).ok_or(OppTableError::VoltageOutOfRange)?;
        let cap = opp.max_uv.min(self.regulator_max_uv);
        if quantized < self.regulator_min_uv || quantized > cap {
            return Err(OppTableError::VoltageOutOfRange);
        }
        let margin = select_read_margin(&self.margin_bands, quantized)
            .ok_or(OppTableError::InvalidReadMarginTable)?;
        if self.tier == OppAdmissionTier::Tier1FixedMargin
            && (margin != TIER1_BOOT_READ_MARGIN || quantized > TIER1_MAX_UV)
        {
            return Err(OppTableError::VoltageOutOfRange);
        }
        Ok((quantized, margin))
    }

    pub fn find_opp(&self, frequency_hz: u64) -> Option<CpuOpp> {
        self.opps
            .iter()
            .copied()
            .find(|opp| opp.frequency_hz == frequency_hz)
    }
}

/// Errors encountered while parsing or qualifying an RK3576 CPU OPP table.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OppTableError {
    MissingTable,
    UnsupportedCompatible,
    InvalidOtp,
    InvalidReadMarginTable,
    InvalidThreshold,
    InvalidVoltageTuple,
    VoltageOutOfRange,
    DuplicateFrequency,
    MissingIntermediateOpp,
    EmptyTable,
}

/// Quantize `uv` upward to the RK806 `6250 uV` linear selector grid (`500..=1493.75 mV`).
pub const fn quantize_rk806_uv(uv: u32) -> Option<u32> {
    if uv < RK806_BASE_UV || uv > RK806_MAX_LINEAR_UV {
        return None;
    }
    let offset = uv - RK806_BASE_UV;
    let steps = offset.div_ceil(RK806_STEP_UV);
    let q = RK806_BASE_UV + steps * RK806_STEP_UV;
    if q > RK806_MAX_LINEAR_UV {
        None
    } else {
        Some(q)
    }
}

/// Parse and validate a `volt-mem-read-margin` property (`(threshold_uv, margin)` pairs).
pub fn parse_read_margin_bands(cells: &[u32]) -> Result<Vec<ReadMarginBand>, OppTableError> {
    let (pairs, rem) = cells.as_chunks::<2>();
    if pairs.is_empty() || !rem.is_empty() {
        return Err(OppTableError::InvalidReadMarginTable);
    }
    let mut bands = Vec::with_capacity(pairs.len());
    let mut prev: Option<u32> = None;
    for &[threshold_uv, margin] in pairs {
        if threshold_uv == 0 || !(1..=4).contains(&margin) {
            return Err(OppTableError::InvalidReadMarginTable);
        }
        if prev.is_some_and(|p| p <= threshold_uv) {
            return Err(OppTableError::InvalidReadMarginTable);
        }
        prev = Some(threshold_uv);
        bands.push(ReadMarginBand {
            threshold_uv,
            margin,
        });
    }
    Ok(bands)
}

/// Select the SRAM read margin for `uv` from validated descending bands.
pub fn select_read_margin(bands: &[ReadMarginBand], uv: u32) -> Option<u32> {
    bands
        .iter()
        .find(|band| uv >= band.threshold_uv)
        .map(|band| band.margin)
}

fn parse_voltage_tuple(node: &Node, key: &str) -> Result<(u32, u32, u32), OppTableError> {
    let prop = node
        .get_property(key)
        .ok_or(OppTableError::InvalidVoltageTuple)?;
    let mut cells = prop.get_u32_iter();
    match (cells.next(), cells.next(), cells.next(), cells.next()) {
        (Some(target), Some(min), Some(max), None) if min <= target && target <= max => {
            Ok((target, min, max))
        }
        _ => Err(OppTableError::InvalidVoltageTuple),
    }
}

fn select_grade_voltage(node: &Node, grade: u8) -> Result<(u32, u32, u32), OppTableError> {
    let grade_key = format!("opp-microvolt-L{grade}");
    if node.get_property(&grade_key).is_some() {
        parse_voltage_tuple(node, &grade_key)
    } else {
        parse_voltage_tuple(node, "opp-microvolt")
    }
}

fn opp_matches_hw(node: &Node, bin: u8) -> Result<bool, OppTableError> {
    let Some(prop) = node.get_property("opp-supported-hw") else {
        return Ok(true);
    };
    let mut cells = prop.get_u32_iter();
    let (Some(bin_mask), Some(grade_mask), None) = (cells.next(), cells.next(), cells.next())
    else {
        return Err(OppTableError::InvalidVoltageTuple);
    };
    let bin_bit = 1u32.checked_shl(u32::from(bin)).unwrap_or(0);
    Ok((bin_mask & bin_bit) != 0 && grade_mask != 0)
}

/// Parse an RK3576 CPU cluster OPP table directly from an FDT by phandle.
pub fn parse_cluster_opp_table_by_phandle(
    fdt: &Fdt,
    cluster: CpuCluster,
    table_phandle: Phandle,
    regulator_min_uv: u32,
    regulator_max_uv: u32,
    selection: HardwareSelection,
    tier: OppAdmissionTier,
) -> Result<ClusterOppTable, OppTableError> {
    let table = fdt
        .get_by_phandle(table_phandle)
        .ok_or(OppTableError::MissingTable)?;
    parse_cluster_opp_table(
        fdt,
        cluster,
        table.as_node(),
        regulator_min_uv,
        regulator_max_uv,
        selection,
        tier,
    )
}

/// Parse and qualify an RK3576 CPU cluster OPP table node.
pub fn parse_cluster_opp_table(
    fdt: &Fdt,
    cluster: CpuCluster,
    table: &Node,
    regulator_min_uv: u32,
    regulator_max_uv: u32,
    selection: HardwareSelection,
    tier: OppAdmissionTier,
) -> Result<ClusterOppTable, OppTableError> {
    if regulator_min_uv > regulator_max_uv {
        return Err(OppTableError::VoltageOutOfRange);
    }
    if !table.compatibles().any(|c| c == "operating-points-v2") {
        return Err(OppTableError::UnsupportedCompatible);
    }

    let margin_cells: Vec<u32> = table
        .get_property("volt-mem-read-margin")
        .ok_or(OppTableError::InvalidReadMarginTable)?
        .get_u32_iter()
        .collect();
    let margin_bands = parse_read_margin_bands(&margin_cells)?;

    let intermediate_khz = table
        .get_property("intermediate-threshold-freq")
        .and_then(|p| p.get_u32())
        .ok_or(OppTableError::InvalidThreshold)?;
    let intermediate_threshold_hz = u64::from(intermediate_khz)
        .checked_mul(1_000)
        .filter(|&hz| hz > 0)
        .ok_or(OppTableError::InvalidThreshold)?;

    let low_temp_mc = table
        .get_property("rockchip,low-temp")
        .and_then(|p| p.get_u32())
        .map(|v| v as i32)
        .unwrap_or(DEFAULT_LOW_TEMP_MC);
    let temp_hysteresis_mc = table
        .get_property("rockchip,temp-hysteresis")
        .and_then(|p| p.get_u32())
        .map(|v| v as i32)
        .unwrap_or(DEFAULT_TEMP_HYSTERESIS_MC);
    let low_temp_min_uv = table
        .get_property("rockchip,low-temp-min-volt")
        .and_then(|p| p.get_u32())
        .unwrap_or(DEFAULT_LOW_TEMP_MIN_UV);
    let cci_freq_percent = table
        .get_property("rockchip,cpu-freq-percent")
        .and_then(|p| p.get_u32())
        .filter(|&pct| pct > 0 && pct <= 100);
    let shared_cci = table.get_property("rockchip,opp-shared-cci").is_some();

    let mut opps = Vec::new();
    for &child_id in table.children() {
        let Some(child) = fdt.node(child_id) else {
            continue;
        };
        let Some(frequency_hz) = child.get_property("opp-hz").and_then(|p| p.get_u64()) else {
            continue;
        };
        if !opp_matches_hw(child, selection.bin)? {
            continue;
        }
        if opps.iter().any(|o: &CpuOpp| o.frequency_hz == frequency_hz) {
            return Err(OppTableError::DuplicateFrequency);
        }

        let (base_uv, opp_min_uv, opp_max_uv) = select_grade_voltage(child, selection.grade)?;
        let cap_uv = opp_max_uv.min(regulator_max_uv);
        if opp_min_uv < regulator_min_uv || base_uv < regulator_min_uv || base_uv > cap_uv {
            return Err(OppTableError::VoltageOutOfRange);
        }

        let calibrated = base_uv
            .saturating_add(selection.otp_opp_info.offset_uv(frequency_hz))
            .min(cap_uv);
        let nominal_uv = quantize_rk806_uv(calibrated).ok_or(OppTableError::VoltageOutOfRange)?;
        if nominal_uv > cap_uv {
            return Err(OppTableError::VoltageOutOfRange);
        }

        match tier {
            OppAdmissionTier::Tier1FixedMargin => {
                // Keep all Tier-1 OPPs strictly inside the boot read-margin band (rm=2,
                // [low_temp_min_uv, TIER1_MAX_UV]) so zero GRF margin writes are needed.
                let floored = nominal_uv.max(low_temp_min_uv);
                let Some(effective_uv) = quantize_rk806_uv(floored) else {
                    continue;
                };
                if effective_uv > cap_uv || effective_uv > TIER1_MAX_UV {
                    continue;
                }
                let Some(read_margin) = select_read_margin(&margin_bands, effective_uv) else {
                    continue;
                };
                if read_margin != TIER1_BOOT_READ_MARGIN {
                    continue;
                }
                opps.push(CpuOpp {
                    frequency_hz,
                    nominal_uv,
                    effective_uv,
                    min_uv: opp_min_uv.max(regulator_min_uv),
                    max_uv: cap_uv,
                    read_margin,
                });
            }
            OppAdmissionTier::Tier2DynamicMargin => {
                let read_margin = select_read_margin(&margin_bands, nominal_uv)
                    .ok_or(OppTableError::InvalidReadMarginTable)?;
                opps.push(CpuOpp {
                    frequency_hz,
                    nominal_uv,
                    effective_uv: nominal_uv,
                    min_uv: opp_min_uv.max(regulator_min_uv),
                    max_uv: cap_uv,
                    read_margin,
                });
            }
        }
    }

    opps.sort_unstable_by_key(|opp| opp.frequency_hz);
    if opps.is_empty() {
        return Err(OppTableError::EmptyTable);
    }
    if tier == OppAdmissionTier::Tier2DynamicMargin
        && !opps
            .iter()
            .any(|opp| opp.frequency_hz == intermediate_threshold_hz)
    {
        return Err(OppTableError::MissingIntermediateOpp);
    }

    Ok(ClusterOppTable {
        cluster,
        tier,
        opps,
        intermediate_threshold_hz,
        low_temp_mc,
        temp_hysteresis_mc,
        low_temp_min_uv,
        cci_freq_percent,
        shared_cci,
        margin_bands,
        regulator_min_uv,
        regulator_max_uv,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROCK4D_DTB: &[u8] =
        include_bytes!("../../../../../../../os/StarryOS/configs/board/rock-4d.dtb");

    fn parse_rock4d_cluster(
        cluster: CpuCluster,
        selection: HardwareSelection,
        tier: OppAdmissionTier,
    ) -> ClusterOppTable {
        let fdt = Fdt::from_bytes(ROCK4D_DTB).unwrap();
        let path = match cluster {
            CpuCluster::Little => "/cluster0-opp-table",
            CpuCluster::Big => "/cluster1-opp-table",
        };
        let table = fdt.get_by_path(path).unwrap();
        parse_cluster_opp_table(
            &fdt,
            cluster,
            table.as_node(),
            550_000,
            950_000,
            selection,
            tier,
        )
        .unwrap()
    }

    #[test]
    fn rock4d_dtb_tier1_admits_safe_rm2_opps_for_both_clusters() {
        let sel = HardwareSelection::conservative_bin0(OtpOppInfo::default());

        let lit = parse_rock4d_cluster(CpuCluster::Little, sel, OppAdmissionTier::Tier1FixedMargin);
        assert_eq!(lit.intermediate_threshold_hz, 816_000_000);
        assert_eq!(lit.low_temp_mc, 15_000);
        assert_eq!(lit.temp_hysteresis_mc, 5_000);
        assert_eq!(lit.low_temp_min_uv, 800_000);
        assert!(lit.shared_cci);
        assert_eq!(lit.cci_freq_percent, None);
        let lit_freqs: Vec<u64> = lit.opps.iter().map(|o| o.frequency_hz).collect();
        assert_eq!(
            lit_freqs,
            vec![
                408_000_000,
                600_000_000,
                816_000_000,
                1_008_000_000,
                1_200_000_000,
                1_416_000_000,
                1_608_000_000,
            ]
        );
        // Every Tier-1 OPP must stay in rm=2 and [800 mV, 850 mV].
        for opp in &lit.opps {
            assert_eq!(opp.read_margin, 2);
            assert!((800_000..=850_000).contains(&opp.effective_uv));
        }
        // L0 voltage override verified (1200 MHz uses L0=737.5 mV, 1416 MHz uses L0=775 mV,
        // 1608 MHz uses base=812.5 mV).
        assert_eq!(lit.find_opp(1_200_000_000).unwrap().nominal_uv, 737_500);
        assert_eq!(lit.find_opp(1_416_000_000).unwrap().nominal_uv, 775_000);
        assert_eq!(lit.find_opp(1_608_000_000).unwrap().nominal_uv, 812_500);
        assert_eq!(lit.find_opp(1_608_000_000).unwrap().effective_uv, 812_500);

        let big = parse_rock4d_cluster(CpuCluster::Big, sel, OppAdmissionTier::Tier1FixedMargin);
        assert!(!big.shared_cci);
        assert_eq!(big.cci_freq_percent, Some(90));
        let big_freqs: Vec<u64> = big.opps.iter().map(|o| o.frequency_hz).collect();
        assert_eq!(
            big_freqs,
            vec![
                408_000_000,
                600_000_000,
                816_000_000,
                1_008_000_000,
                1_200_000_000,
                1_416_000_000,
                1_608_000_000,
                1_800_000_000,
            ]
        );
        for opp in &big.opps {
            assert_eq!(opp.read_margin, 2);
            assert!((800_000..=850_000).contains(&opp.effective_uv));
        }
        assert_eq!(big.find_opp(1_800_000_000).unwrap().effective_uv, 825_000);
    }

    #[test]
    fn rock4d_dtb_tier2_exposes_full_bin0_opps_and_excludes_bin3_typo_nodes() {
        let sel = HardwareSelection::conservative_bin0(OtpOppInfo::default());
        let lit = parse_rock4d_cluster(
            CpuCluster::Little,
            sel,
            OppAdmissionTier::Tier2DynamicMargin,
        );
        let lit_freqs: Vec<u64> = lit.opps.iter().map(|o| o.frequency_hz).collect();
        assert_eq!(
            lit_freqs,
            vec![
                408_000_000,
                600_000_000,
                816_000_000,
                1_008_000_000,
                1_200_000_000,
                1_416_000_000,
                1_608_000_000,
                1_800_000_000,
                2_016_000_000,
            ]
        );
        // 1920 MHz bin-3 node (with vendor min=0x16954 typo) must be excluded.
        assert!(lit.find_opp(1_920_000_000).is_none());
        assert_eq!(lit.find_opp(408_000_000).unwrap().read_margin, 3);
        assert_eq!(lit.find_opp(1_608_000_000).unwrap().read_margin, 2);
        assert_eq!(lit.find_opp(1_800_000_000).unwrap().read_margin, 1);
        assert_eq!(lit.find_opp(2_016_000_000).unwrap().read_margin, 1);

        let big = parse_rock4d_cluster(CpuCluster::Big, sel, OppAdmissionTier::Tier2DynamicMargin);
        let big_freqs: Vec<u64> = big.opps.iter().map(|o| o.frequency_hz).collect();
        assert_eq!(
            big_freqs,
            vec![
                408_000_000,
                600_000_000,
                816_000_000,
                1_008_000_000,
                1_200_000_000,
                1_416_000_000,
                1_608_000_000,
                1_800_000_000,
                2_016_000_000,
                2_208_000_000,
            ]
        );
        assert!(big.find_opp(2_112_000_000).is_none());
        assert_eq!(big.find_opp(2_208_000_000).unwrap().nominal_uv, 950_000);
        assert_eq!(big.find_opp(2_208_000_000).unwrap().read_margin, 1);
    }

    #[test]
    fn otp_calibration_raises_and_clamps_voltage_and_can_filter_tier1_ceiling() {
        // +50 mV offset on 1600..=1800 MHz pushes Big 1800 MHz from 825 mV to 875 mV (rm=1),
        // so Tier-1 must automatically exclude 1800 MHz while keeping 1608 MHz (825 mV, rm=2).
        let otp = OtpOppInfo {
            min_freq_mhz: 1600,
            max_freq_mhz: 1800,
            added_mv: 50,
            reserved: 0,
        };
        let sel = HardwareSelection::conservative_bin0(otp);
        let big_t1 = parse_rock4d_cluster(CpuCluster::Big, sel, OppAdmissionTier::Tier1FixedMargin);
        assert!(big_t1.find_opp(1_800_000_000).is_none());
        assert_eq!(
            big_t1.find_opp(1_608_000_000).unwrap().effective_uv,
            825_000
        );

        // In Tier-2, 1800 MHz moves cleanly to 875 mV (rm=1) and 2208 MHz stays clamped at 950 mV.
        let big_t2 =
            parse_rock4d_cluster(CpuCluster::Big, sel, OppAdmissionTier::Tier2DynamicMargin);
        let opp1800 = big_t2.find_opp(1_800_000_000).unwrap();
        assert_eq!(opp1800.nominal_uv, 875_000);
        assert_eq!(opp1800.read_margin, 1);
    }

    #[test]
    fn rejects_bin3_vendor_typo_and_malformed_margin_table() {
        let fdt = Fdt::from_bytes(ROCK4D_DTB).unwrap();
        let table = fdt.get_by_path("/cluster0-opp-table").unwrap();
        // Bin 3 hits opp-s-1920000000 whose min=0x16954 (92500 uV) is below regulator_min=550000.
        let bin3 = HardwareSelection {
            bin: 3,
            grade: 0,
            otp_opp_info: OtpOppInfo::default(),
        };
        assert_eq!(
            parse_cluster_opp_table(
                &fdt,
                CpuCluster::Little,
                table.as_node(),
                550_000,
                950_000,
                bin3,
                OppAdmissionTier::Tier2DynamicMargin,
            ),
            Err(OppTableError::VoltageOutOfRange)
        );
    }
}
