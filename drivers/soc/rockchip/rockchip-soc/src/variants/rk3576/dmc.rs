//! RK3576 DDR operating points and firmware rate discovery.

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
pub const MIN_SAFE_VDD_LOGIC_UV: u32 = 750_000;

/// Default RK3576 DMC low-temperature threshold (`15 C` in millidegrees).
pub const DEFAULT_DMC_LOW_TEMP_MC: i32 = 15_000;
/// Default RK3576 DMC temperature hysteresis (`5 C` in millidegrees).
pub const DEFAULT_DMC_TEMP_HYST_MC: i32 = 5_000;
/// Default RK3576 DMC cold-temperature minimum `vdd_ddr_s0` (`750 mV`).
pub const DEFAULT_DMC_LOW_TEMP_MIN_UV: u32 = 750_000;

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
                // SCMI uses zero step for a continuous, inclusive range.
                *step_hz == 0 || (hz - *min_hz).is_multiple_of(*step_hz)
            }
        }
    }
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
pub fn parse_dmc_opp_table_by_phandle(
    fdt: &Fdt,
    table_phandle: Phandle,
    center_uv: (u32, u32),
    mem_uv: (u32, u32),
    grade: u8,
    otp_opp_info: OtpOppInfo,
) -> Result<DmcOppTable, DmcOppError> {
    let table = fdt
        .get_by_phandle(table_phandle)
        .ok_or(DmcOppError::MissingTable)?;
    parse_dmc_opp_table(fdt, table.as_node(), center_uv, mem_uv, grade, otp_opp_info)
}

/// Parse and validate an RK3576 `/dmc-opp-table` node.
pub fn parse_dmc_opp_table(
    fdt: &Fdt,
    table: &Node,
    center_uv: (u32, u32),
    mem_uv: (u32, u32),
    grade: u8,
    otp_opp_info: OtpOppInfo,
) -> Result<DmcOppTable, DmcOppError> {
    let (center_reg_min_uv, center_reg_max_uv) = center_uv;
    let (mem_reg_min_uv, mem_reg_max_uv) = mem_uv;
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

#[cfg(test)]
mod tests {
    use super::*;

    const ROCK4D_DTB: &[u8] =
        include_bytes!("../../../../../../../os/StarryOS/configs/board/rock-4d.dtb");

    fn rock4d_dmc_table() -> DmcOppTable {
        let fdt = Fdt::from_bytes(ROCK4D_DTB).unwrap();
        let node = fdt.get_by_path("/dmc-opp-table").unwrap();
        parse_dmc_opp_table(
            &fdt,
            node.as_node(),
            (550_000, 1_200_000),
            (550_000, 800_000),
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
    fn firmware_range_intersection_respects_inclusive_bounds_and_step() {
        let table = rock4d_dmc_table();
        let range = |step_hz| AdvertisedRates::Range {
            min_hz: 528_000_000,
            max_hz: 2_736_000_000,
            step_hz,
        };
        for step in [0, 1] {
            let rates = range(step);
            assert!(!rates.contains(527_999_999));
            assert!(!rates.contains(2_736_000_001));
            assert_eq!(
                intersect_with_bl31_rates(&table, core::slice::from_ref(&rates)),
                table.opps
            );
            assert!(rates.contains(528_000_000) && rates.contains(2_736_000_000));
        }
        assert_eq!(
            intersect_with_bl31_rates(&table, &[range(540_000_000)]),
            table.opps[..2]
        );
        let gap = AdvertisedRates::Range {
            min_hz: 528_000_001,
            max_hz: 1_067_999_999,
            step_hz: 0,
        };
        assert!(intersect_with_bl31_rates(&table, &[gap]).is_empty());
    }

    #[test]
    fn only_firmware_confirmed_dtb_rates_are_reported() {
        let table = rock4d_dmc_table();
        assert!(intersect_with_bl31_rates(&table, &[]).is_empty());
        let rates = [
            AdvertisedRates::Range {
                min_hz: 528_000_000,
                max_hz: 2_736_000_000,
                step_hz: 540_000_000,
            },
            AdvertisedRates::Discrete(vec![2_736_000_000, 123]),
        ];
        let points = intersect_with_bl31_rates(&table, &rates);
        assert_eq!(
            points
                .iter()
                .map(|opp| opp.frequency_hz)
                .collect::<Vec<_>>(),
            [528_000_000, 1_068_000_000, 2_736_000_000]
        );
    }
}
