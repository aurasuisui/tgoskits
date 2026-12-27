use alloc::format;
#[cfg(target_arch = "aarch64")]
use alloc::vec::Vec;

#[cfg(target_arch = "aarch64")]
use axklib::mmio::ioremap_raw;
#[cfg(target_arch = "aarch64")]
use log::{info, warn};
#[cfg(target_arch = "aarch64")]
use mmio_api::{MmioAddr, MmioRaw};
#[cfg(target_arch = "aarch64")]
use rdrive::probe::fdt::{ClockLine, Phandle, child_nodes, clock_lines_from_property};
use rdrive::probe::{
    OnProbeError,
    fdt::{Fdt, NodeType},
};

use super::power::{IDLE, INTERMEDIATE_HZ, Point, select_read_margin};
#[cfg(target_arch = "aarch64")]
use super::{
    Error, NPU_SUPPLY,
    power::{ACTIVE, Governor, Hardware, OPPS, PEAK, State},
};
#[cfg(target_arch = "aarch64")]
use crate::soc::rockchip::{
    otp,
    rk806_i2c::{
        self, FINAL_SETTLE_US, RK806_BASE_UV, RK806_STEP_UV, Rk806Buck, Rk806Error, Rk806RailHandle,
    },
};

#[cfg(target_arch = "aarch64")]
const FIXED_HZ: u64 = 800_000_000;
#[cfg(target_arch = "aarch64")]
const BOOT_HZ: u64 = 198_000_000;
#[cfg(target_arch = "aarch64")]
const PCLK_NPUTOP_ROOT: u32 = 239;
#[cfg(target_arch = "aarch64")]
const NPU_GRF_RM_REGS: [(usize, u32); 3] = [(0x08, 0x1c), (0x0c, 0x3c), (0x10, 0x1c)];

#[cfg(target_arch = "aarch64")]
pub(super) fn configure_fixed_rate(
    npu: NodeType<'_>,
    clock: &ClockLine,
    boot_rate: u64,
) -> Result<Option<Power>, OnProbeError> {
    let fdt = rdrive::fdt_ref().ok_or_else(|| OnProbeError::other("ROCK 4D FDT unavailable"))?;
    if !fdt
        .get_by_path("/")
        .is_some_and(|root| compatible(root, "radxa,rock-4d"))
    {
        return Ok(None);
    }
    if boot_rate != BOOT_HZ {
        return Err(OnProbeError::other(format!(
            "ROCK 4D needs a {BOOT_HZ} Hz startup clock to prepare the NPU rail, got {boot_rate} \
             Hz"
        )));
    }
    let (voltage, power) = match prepare_working_point(fdt, npu, clock) {
        Ok(voltage) => voltage,
        Err(error) => {
            warn!("ROCK 4D NPU retaining {boot_rate} Hz: {error}");
            return Ok(None);
        }
    };
    let request = clock.set_rate(FIXED_HZ);
    let actual = clock.rate()?;
    if actual == FIXED_HZ && request.is_ok() {
        info!("ROCK 4D NPU fixed clock: {actual} Hz, RK806 rail: {voltage} uV");
        return Ok(power);
    }
    if actual != boot_rate {
        clock.set_rate(boot_rate)?;
        let restored = clock.rate()?;
        if restored != boot_rate {
            return Err(OnProbeError::other(format!(
                "ROCK 4D NPU clock rollback mismatch: requested {boot_rate} Hz, got {restored} Hz"
            )));
        }
    }
    warn!(
        "ROCK 4D NPU retaining {boot_rate} Hz after {FIXED_HZ} Hz request: {request:?}, read \
         {actual} Hz"
    );
    Ok(None)
}

#[cfg(target_arch = "aarch64")]
fn prepare_working_point(
    fdt: &Fdt,
    npu: NodeType<'_>,
    clock: &ClockLine,
) -> Result<(u32, Option<Power>), OnProbeError> {
    let table = referenced(fdt, npu, "operating-points-v2")?;
    let spec = otp::find_otp_cell(fdt, table, "specification_serial_number")?;
    let calibration = otp::find_otp_cell(fdt, table, "opp-info")?;
    let otp_node = spec
        .parent()
        .filter(|node| compatible(*node, "rockchip,rk3576-otp"))
        .ok_or_else(|| OnProbeError::other("ROCK 4D NPU specification cell lacks RK3576 OTP"))?;
    if calibration.parent().map(|parent| parent.id()) != Some(otp_node.id()) {
        return Err(OnProbeError::other(
            "ROCK 4D NPU OTP cells have different providers",
        ));
    }
    let mut otp_dev = otp::Rk3576OtpMmio::from_node(otp_node)?;
    let [specification_raw] = otp_dev.read_cell(spec)?;
    let (specification, bin) = otp::specification_bin(specification_raw);
    let calibration = otp_dev.read_cell(calibration)?;
    let opp = child_nodes(table)
        .into_iter()
        .find(|node| {
            node.as_node()
                .get_property("opp-hz")
                .and_then(|prop| prop.get_u64())
                == Some(FIXED_HZ)
                && node
                    .as_node()
                    .get_property("opp-supported-hw")
                    .and_then(|prop| prop.get_u32_iter().next())
                    .is_some_and(|mask| mask & (1 << bin) != 0)
        })
        .ok_or_else(|| {
            OnProbeError::other(format!("NPU has no {FIXED_HZ} Hz OPP for RK3576 bin {bin}"))
        })?;
    let mut voltages = opp
        .as_node()
        .get_property("opp-microvolt")
        .ok_or_else(|| OnProbeError::other("NPU OPP voltage missing"))?
        .get_u32_iter();
    let voltage = voltages
        .next()
        .ok_or_else(|| OnProbeError::other("NPU OPP target voltage missing"))?;
    let maximum = voltages
        .nth(1)
        .ok_or_else(|| OnProbeError::other("NPU OPP maximum voltage missing"))?;
    let target = calibrated_voltage(FIXED_HZ, voltage, maximum, calibration);

    let grf = mmio(referenced(fdt, table, "rockchip,grf")?, 0x14)?;
    enable_read_margin_clock(table)?;
    let rail = referenced(fdt, npu, NPU_SUPPLY)?;
    let (actual, boot_uv, rail_handle) = set_rail_voltage(fdt, rail, target, maximum)?;
    let margin = table
        .as_node()
        .get_property("volt-mem-read-margin")
        .ok_or_else(|| OnProbeError::other("NPU SRAM read-margin table missing"))?;
    let margin_cells: Vec<u32> = margin.get_u32_iter().collect();
    let read_margin = select_read_margin(&margin_cells, actual).ok_or_else(|| {
        OnProbeError::other("NPU SRAM read margin unavailable for the measured rail")
    })?;
    // RK3576 NPU GRF uses high-halfword write enables for the SRAM read margin.
    for (offset, mask) in NPU_GRF_RM_REGS {
        let value = read_margin << 2;
        grf.write::<u32>(offset, (mask << 16) | value);
        if grf.read::<u32>(offset) & mask != value {
            return Err(OnProbeError::other(
                "NPU SRAM read-margin readback mismatch",
            ));
        }
    }
    info!(
        "ROCK 4D NPU OTP specification {specification:#04x}, bin {bin}, SRAM read margin \
         {read_margin}"
    );
    let qualified = specification == 1
        && bin == 0
        && read_margin == 2
        && actual == ACTIVE.uv
        && boot_uv <= IDLE.uv;
    let power = if qualified && supports_opps(fdt, table, rail, calibration, &margin_cells, &OPPS) {
        info!("rknpu qualified OPPs 700/775, 800/800, 900/850, 950 MHz/875 mV");
        Some(Governor::with_max_hz(
            Board {
                clock: clock.clone(),
                rail: rail_handle,
                grf,
                max_hz: PEAK.hz,
            },
            axklib::time::monotonic_nanos,
            PEAK.hz,
        ))
    } else if qualified
        && supports_opps(
            fdt,
            table,
            rail,
            calibration,
            &margin_cells,
            &[IDLE, ACTIVE],
        )
    {
        info!("rknpu qualified OPPs 700 MHz/775 mV and 800 MHz/800 mV");
        Some(Governor::with_max_hz(
            Board {
                clock: clock.clone(),
                rail: rail_handle,
                grf,
                max_hz: ACTIVE.hz,
            },
            axklib::time::monotonic_nanos,
            ACTIVE.hz,
        ))
    } else {
        None
    };
    Ok((actual, power))
}

#[cfg(target_arch = "aarch64")]
fn enable_read_margin_clock(table: NodeType<'_>) -> Result<(), OnProbeError> {
    let id = rdif_clk::ClockId::from(PCLK_NPUTOP_ROOT as usize);
    clock_lines_from_property(table, "rockchip,opp-clocks")?
        .into_iter()
        .find(|clock| clock.id() == id)
        .ok_or_else(|| OnProbeError::other("NPU OPP peripheral clock missing"))?
        .enable()
}

#[cfg(target_arch = "aarch64")]
fn set_rail_voltage(
    fdt: &Fdt,
    rail: NodeType<'_>,
    target: u32,
    maximum: u32,
) -> Result<(u32, u32, Rk806RailHandle), OnProbeError> {
    if rail.name() != "DCDC_REG2" {
        return Err(OnProbeError::other(
            "ROCK 4D NPU supply is not the RK806 NPU buck",
        ));
    }
    let minimum = property_u32(rail, "regulator-min-microvolt")?;
    let maximum = maximum.min(property_u32(rail, "regulator-max-microvolt")?);
    let selector = target
        .checked_sub(RK806_BASE_UV)
        .map(|offset| offset.div_ceil(RK806_STEP_UV))
        .filter(|&selector| selector <= 159)
        .ok_or_else(|| OnProbeError::other("NPU target voltage outside RK806 selector range"))?
        as u8;
    let nominal = RK806_BASE_UV + u32::from(selector) * RK806_STEP_UV;
    if !(minimum..=maximum).contains(&nominal) {
        return Err(OnProbeError::other(
            "NPU target voltage outside the validated RK806 range",
        ));
    }

    let handle = rk806_i2c::init_from_fdt_rail(fdt, rail)?;
    if handle.buck() != Rk806Buck::Buck2 {
        return Err(OnProbeError::other(
            "ROCK 4D NPU supply is not the RK806 NPU buck",
        ));
    }
    let before = handle.read_uv().map_err(|error| match error {
        Rk806Error::RailDisabled(_) | Rk806Error::RailDvsControlled(_) => {
            OnProbeError::other("ROCK 4D NPU rail is off or controlled by RK806 DVS")
        }
        other => OnProbeError::other(format!("ROCK 4D RK806 NPU rail read: {other:?}")),
    })?;
    if !(minimum..=maximum).contains(&before) {
        return Err(OnProbeError::other(format!(
            "ROCK 4D NPU boot rail {before} uV outside OPP limits"
        )));
    }
    let actual = if before < nominal {
        handle
            .write_selector_direct(selector, FINAL_SETTLE_US)
            .map_err(|error| {
                OnProbeError::other(format!("ROCK 4D RK806 NPU voltage write: {error:?}"))
            })?;
        handle.read_uv().map_err(|error| {
            OnProbeError::other(format!("ROCK 4D RK806 NPU readback: {error:?}"))
        })?
    } else {
        before
    };
    if !(nominal..=maximum).contains(&actual) {
        return Err(OnProbeError::other(format!(
            "ROCK 4D NPU rail readback mismatch: {actual} uV"
        )));
    }
    info!("ROCK 4D NPU RK806 selector: {before} uV -> {actual} uV");
    Ok((actual, before, handle))
}

fn calibrated_voltage(hz: u64, base: u32, maximum: u32, data: [u8; 6]) -> u32 {
    crate::soc::rockchip::otp::calibrated_voltage(hz, base, maximum, data)
}

#[cfg(target_arch = "aarch64")]
fn compatible(node: NodeType<'_>, name: &str) -> bool {
    node.as_node().compatibles().any(|value| value == name)
}

fn property_u32(node: NodeType<'_>, name: &str) -> Result<u32, OnProbeError> {
    node.as_node()
        .get_property(name)
        .and_then(|prop| prop.get_u32())
        .ok_or_else(|| OnProbeError::other(format!("{} has no valid {name}", node.name())))
}

#[cfg(target_arch = "aarch64")]
fn referenced<'a>(
    fdt: &'a Fdt,
    node: NodeType<'_>,
    name: &str,
) -> Result<NodeType<'a>, OnProbeError> {
    fdt.get_by_phandle(Phandle::from(property_u32(node, name)?))
        .ok_or_else(|| {
            OnProbeError::other(format!("{} has an unknown {name} reference", node.name()))
        })
}

#[cfg(target_arch = "aarch64")]
fn mmio(node: NodeType<'_>, minimum: u64) -> Result<MmioRaw, OnProbeError> {
    let reg = node
        .regs()
        .into_iter()
        .next()
        .filter(|reg| reg.address.is_multiple_of(4) && reg.size.is_some_and(|size| size >= minimum))
        .ok_or_else(|| {
            OnProbeError::other(format!("{} has an invalid MMIO resource", node.name()))
        })?;
    ioremap_raw(MmioAddr::from(reg.address), minimum as usize)
        .map_err(|error| OnProbeError::other(format!("{} MMIO mapping: {error:?}", node.name())))
}

// This control endpoint shares the serialized RK806 I2C1 bus via Rk806RailHandle
// (DCDC_REG2) while keeping the NPU submission endpoint on the short-lived load meter.
#[cfg(target_arch = "aarch64")]
pub(super) type Power = Governor<Board>;

#[cfg(target_arch = "aarch64")]
impl rdrive::DriverGeneric for Power {
    fn name(&self) -> &str {
        "rock4d-npu-power"
    }
}

#[cfg(target_arch = "aarch64")]
pub(super) struct Board {
    clock: ClockLine,
    rail: Rk806RailHandle,
    grf: MmioRaw,
    max_hz: u32,
}

#[cfg(target_arch = "aarch64")]
impl Board {
    fn read_margin(&self) -> Result<u32, Error> {
        let mut values = NPU_GRF_RM_REGS
            .into_iter()
            .map(|(offset, mask)| (self.grf.read::<u32>(offset) & mask) >> 2);
        let first = values.next().ok_or(Error::InvalidData)?;
        if !(1..=4).contains(&first) || values.any(|value| value != first) {
            return Err(Error::InvalidData);
        }
        Ok(first)
    }
}

#[cfg(target_arch = "aarch64")]
impl Hardware for Board {
    fn read(&mut self) -> Result<State, Error> {
        let status = self.rail.read_status().map_err(|error| match error {
            Rk806Error::SelectorOutOfRange { .. } => Error::InvalidData,
            _ => Error::PowerRead,
        })?;
        if !status.enabled || status.dvs_controlled {
            return Err(Error::InvalidData);
        }
        let read_margin = self.read_margin()?;
        let hz = self.clock.rate().map_err(|_| Error::InvalidData)?;
        Ok(State {
            hz: u32::try_from(hz).map_err(|_| Error::InvalidData)?,
            uv: status.uv,
            read_margin,
        })
    }

    fn set_voltage(&mut self, uv: u32) -> Result<(), Error> {
        if !OPPS
            .into_iter()
            .any(|opp| opp.hz <= self.max_hz && opp.uv == uv)
        {
            return Err(Error::InvalidData);
        }
        let selector = ((uv - RK806_BASE_UV) / RK806_STEP_UV) as u8;
        info!("rknpu opp write rail uv={uv} selector={selector}");
        self.rail
            .write_selector_direct(selector, FINAL_SETTLE_US)
            .map_err(|_| Error::InvalidData)
    }

    fn set_read_margin(&mut self, read_margin: u32) -> Result<(), Error> {
        if !OPPS
            .into_iter()
            .any(|opp| opp.hz <= self.max_hz && opp.read_margin() == read_margin)
        {
            return Err(Error::InvalidData);
        }
        info!("rknpu opp write sram_rm={read_margin}");
        let value = read_margin << 2;
        for (offset, mask) in NPU_GRF_RM_REGS {
            self.grf.write::<u32>(offset, (mask << 16) | value);
        }
        Ok(())
    }

    fn set_rate(&mut self, hz: u32) -> Result<(), Error> {
        let allowed = OPPS
            .into_iter()
            .any(|opp| opp.hz <= self.max_hz && opp.hz == hz)
            || (self.max_hz >= PEAK.hz && hz == INTERMEDIATE_HZ);
        if !allowed {
            return Err(Error::InvalidData);
        }
        info!("rknpu opp write clock hz={hz}");
        self.clock
            .set_rate(u64::from(hz))
            .map_err(|_| Error::InvalidData)
    }
}

fn find_bin0_opp<'a>(fdt: &'a Fdt, table: NodeType<'_>, hz: u32) -> Option<&'a fdt_edit::Node> {
    let mut matches = table
        .as_node()
        .children()
        .iter()
        .filter_map(|&id| fdt.node(id))
        .filter(|node| {
            node.get_property("opp-hz").and_then(|prop| prop.get_u64()) == Some(u64::from(hz))
                && node
                    .get_property("opp-supported-hw")
                    .and_then(|prop| prop.get_u32_iter().next())
                    .is_some_and(|mask| mask & 1 != 0)
        });
    let opp = matches.next()?;
    if matches.next().is_some() {
        return None;
    }
    let hw = opp.get_property("opp-supported-hw")?;
    let mut cells = hw.get_u32_iter();
    match (cells.next(), cells.next(), cells.next()) {
        (Some(bin_mask), Some(0xffff), None) if bin_mask & 1 != 0 => Some(opp),
        _ => None,
    }
}

fn supports_intermediate_opp(
    fdt: &Fdt,
    table: NodeType<'_>,
    calibration: [u8; 6],
    opps: &[Point],
) -> bool {
    let Ok(threshold_khz) = property_u32(table, "intermediate-threshold-freq") else {
        return false;
    };
    if u64::from(threshold_khz).checked_mul(1000) != Some(u64::from(INTERMEDIATE_HZ)) {
        return false;
    }
    let Some(opp) = find_bin0_opp(fdt, table, INTERMEDIATE_HZ) else {
        return false;
    };
    for grade in 0..=16 {
        let key = if grade == 0 {
            alloc::string::String::from("opp-microvolt")
        } else {
            format!("opp-microvolt-L{}", grade - 1)
        };
        let Some(prop) = opp.get_property(&key) else {
            if grade == 0 {
                return false;
            }
            continue;
        };
        let mut cells = prop.get_u32_iter();
        let (Some(base), Some(lo), Some(hi), None) =
            (cells.next(), cells.next(), cells.next(), cells.next())
        else {
            return false;
        };
        if lo > base || base > hi {
            return false;
        }
        let calibrated = calibrated_voltage(u64::from(INTERMEDIATE_HZ), base, hi, calibration);
        if calibrated > IDLE.uv
            || !opps
                .iter()
                .all(|point| (lo..=hi).contains(&point.uv) && calibrated <= point.uv)
        {
            return false;
        }
    }
    true
}

// Require the whole voltage-grade mask, the cold floor, the most conservative
// DT target, and the matching SRAM read-margin entry at each qualified OPP.
// When any qualified OPP crosses the read-margin boundary, also require the
// DT intermediate threshold and its 300 MHz OPP. An unqualified board stays on
// its original fixed-rate path.
fn supports_opps(
    fdt: &Fdt,
    table: NodeType<'_>,
    rail: NodeType<'_>,
    calibration: [u8; 6],
    margin_cells: &[u32],
    opps: &[Point],
) -> bool {
    let Ok(cold) = property_u32(table, "rockchip,low-temp-min-volt") else {
        return false;
    };
    let Ok(minimum) = property_u32(rail, "regulator-min-microvolt") else {
        return false;
    };
    let Ok(maximum) = property_u32(rail, "regulator-max-microvolt") else {
        return false;
    };
    let needs_margin_switch = opps
        .iter()
        .any(|point| point.read_margin() != IDLE.read_margin());
    if needs_margin_switch && !supports_intermediate_opp(fdt, table, calibration, opps) {
        return false;
    }
    opps.iter().copied().all(|point| {
        if !(minimum.max(cold)..=maximum).contains(&point.uv) {
            return false;
        }
        let Some(opp) = find_bin0_opp(fdt, table, point.hz) else {
            return false;
        };
        let mut conservative = 0;
        for grade in 0..=16 {
            let key = if grade == 0 {
                alloc::string::String::from("opp-microvolt")
            } else {
                format!("opp-microvolt-L{}", grade - 1)
            };
            let Some(prop) = opp.get_property(&key) else {
                if grade == 0 {
                    return false;
                }
                continue;
            };
            let mut cells = prop.get_u32_iter();
            let (Some(base), Some(lo), Some(hi), None) =
                (cells.next(), cells.next(), cells.next(), cells.next())
            else {
                return false;
            };
            if lo > base || base > hi || !(lo..=hi).contains(&point.uv) || base > point.uv {
                return false;
            }
            conservative = conservative.max(calibrated_voltage(
                u64::from(point.hz),
                base,
                hi,
                calibration,
            ));
        }
        conservative == point.uv
            && select_read_margin(margin_cells, point.uv) == Some(point.read_margin())
    })
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use rdrive::probe::fdt::Fdt;

    use super::{
        super::power::{ACTIVE, IDLE, INTERMEDIATE_HZ, OPPS},
        find_bin0_opp, supports_intermediate_opp, supports_opps,
    };

    const ROCK4D_DTB: &[u8] = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../os/StarryOS/configs/board/rock-4d.dtb"
    ));
    const TABLE_PATH: &str = "/npu-opp-table";
    const RAIL_PATH: &str = "/i2c@2ac40000/pmic@23/regulators/DCDC_REG2";
    const OPP_300M_PATH: &str = "/npu-opp-table/opp-300000000";

    fn margin_cells(fdt: &Fdt) -> Vec<u32> {
        fdt.get_by_path(TABLE_PATH)
            .unwrap()
            .as_node()
            .get_property("volt-mem-read-margin")
            .unwrap()
            .get_u32_iter()
            .collect()
    }

    fn calibration(min_mhz: u16, max_mhz: u16, delta_mv: u8) -> [u8; 6] {
        let lo = min_mhz.to_le_bytes();
        let hi = max_mhz.to_le_bytes();
        [lo[0], lo[1], hi[0], hi[1], delta_mv, 0]
    }

    #[test]
    fn rock4d_dtb_qualifies_all_four_opps_and_enforces_calibration_bounds() {
        let fdt = Fdt::from_bytes(ROCK4D_DTB).unwrap();
        let table = fdt.get_by_path(TABLE_PATH).unwrap();
        let rail = fdt.get_by_path(RAIL_PATH).unwrap();
        let margins = margin_cells(&fdt);

        assert!(supports_intermediate_opp(&fdt, table, [0; 6], &OPPS));
        assert!(supports_opps(&fdt, table, rail, [0; 6], &margins, &OPPS));
        assert!(supports_opps(
            &fdt,
            table,
            rail,
            [0; 6],
            &margins,
            &[IDLE, ACTIVE]
        ));

        // +50 mV at 300..=600 MHz keeps 300 MHz at 775 mV (<= IDLE.uv).
        let cal_ok = calibration(300, 600, 50);
        assert!(supports_opps(&fdt, table, rail, cal_ok, &margins, &OPPS));

        // +55 mV at 300..=600 MHz pushes 300 MHz to 780 mV (> IDLE.uv),
        // rejecting 4-OPP while allowing fallback to the 2-OPP pair.
        let cal_300m_over = calibration(300, 600, 55);
        assert!(!supports_opps(
            &fdt,
            table,
            rail,
            cal_300m_over,
            &margins,
            &OPPS
        ));
        assert!(supports_opps(
            &fdt,
            table,
            rail,
            cal_300m_over,
            &margins,
            &[IDLE, ACTIVE]
        ));

        // Calibration raising 700/800 MHz above their static targets fails closed.
        let cal_700m_over = calibration(700, 950, 25);
        assert!(!supports_opps(
            &fdt,
            table,
            rail,
            cal_700m_over,
            &margins,
            &OPPS
        ));
        assert!(!supports_opps(
            &fdt,
            table,
            rail,
            cal_700m_over,
            &margins,
            &[IDLE, ACTIVE]
        ));
    }

    #[test]
    fn rock4d_dtb_missing_or_malformed_intermediate_opp_falls_back_to_two_opps() {
        // Missing intermediate-threshold-freq rejects 4-OPP, preserves 2-OPP.
        let mut fdt = Fdt::from_bytes(ROCK4D_DTB).unwrap();
        let table_id = fdt.get_by_path(TABLE_PATH).unwrap().id();
        fdt.node_mut(table_id)
            .unwrap()
            .remove_property("intermediate-threshold-freq");
        let margins = margin_cells(&fdt);
        assert!(!supports_opps(
            &fdt,
            fdt.get_by_path(TABLE_PATH).unwrap(),
            fdt.get_by_path(RAIL_PATH).unwrap(),
            [0; 6],
            &margins,
            &OPPS
        ));
        assert!(supports_opps(
            &fdt,
            fdt.get_by_path(TABLE_PATH).unwrap(),
            fdt.get_by_path(RAIL_PATH).unwrap(),
            [0; 6],
            &margins,
            &[IDLE, ACTIVE]
        ));

        // Wrong intermediate-threshold-freq (400 MHz != 300 MHz) rejects 4-OPP.
        let mut fdt = Fdt::from_bytes(ROCK4D_DTB).unwrap();
        let table_id = fdt.get_by_path(TABLE_PATH).unwrap().id();
        fdt.node_mut(table_id)
            .unwrap()
            .get_property_mut("intermediate-threshold-freq")
            .unwrap()
            .set_u32_ls(&[400_000]);
        assert!(!supports_opps(
            &fdt,
            fdt.get_by_path(TABLE_PATH).unwrap(),
            fdt.get_by_path(RAIL_PATH).unwrap(),
            [0; 6],
            &margins,
            &OPPS
        ));

        // Malformed opp-300000000 microvolt tuples (base > hi, lo > base, extra cell,
        // hi < PEAK.uv) must all fail closed even when calibration matches 300 MHz.
        let bad_tuples: &[&[u32]] = &[
            &[900_000, 725_000, 875_000],
            &[725_000, 750_000, 875_000],
            &[725_000, 725_000, 875_000, 0],
            &[725_000, 725_000, 850_000],
        ];
        for tuple in bad_tuples {
            let mut fdt = Fdt::from_bytes(ROCK4D_DTB).unwrap();
            let opp_id = fdt.get_by_path(OPP_300M_PATH).unwrap().id();
            fdt.node_mut(opp_id)
                .unwrap()
                .get_property_mut("opp-microvolt")
                .unwrap()
                .set_u32_ls(tuple);
            assert!(
                !supports_opps(
                    &fdt,
                    fdt.get_by_path(TABLE_PATH).unwrap(),
                    fdt.get_by_path(RAIL_PATH).unwrap(),
                    calibration(300, 300, 0),
                    &margins,
                    &OPPS,
                ),
                "bad opp-300000000 microvolt tuple {tuple:?} must be rejected"
            );
        }

        // Malformed opp-supported-hw on opp-300000000 (non-bin0, partial grade mask,
        // or extra trailing cell) must reject 4-OPP while keeping 2-OPP.
        let bad_hw: &[&[u32]] = &[&[0x08, 0xffff], &[0xff, 0x0fff], &[0xff, 0xffff, 0]];
        for hw in bad_hw {
            let mut fdt = Fdt::from_bytes(ROCK4D_DTB).unwrap();
            let opp_id = fdt.get_by_path(OPP_300M_PATH).unwrap().id();
            fdt.node_mut(opp_id)
                .unwrap()
                .get_property_mut("opp-supported-hw")
                .unwrap()
                .set_u32_ls(hw);
            assert!(
                !supports_opps(
                    &fdt,
                    fdt.get_by_path(TABLE_PATH).unwrap(),
                    fdt.get_by_path(RAIL_PATH).unwrap(),
                    [0; 6],
                    &margins,
                    &OPPS,
                ),
                "bad opp-supported-hw {hw:?} must be rejected"
            );
            assert!(supports_opps(
                &fdt,
                fdt.get_by_path(TABLE_PATH).unwrap(),
                fdt.get_by_path(RAIL_PATH).unwrap(),
                [0; 6],
                &margins,
                &[IDLE, ACTIVE],
            ));
        }
    }

    #[test]
    fn rock4d_dtb_bin0_lookup_handles_sibling_bins_duplicates_and_bad_margins() {
        let fdt = Fdt::from_bytes(ROCK4D_DTB).unwrap();
        let table = fdt.get_by_path(TABLE_PATH).unwrap();
        let rail = fdt.get_by_path(RAIL_PATH).unwrap();

        // rock-4d.dtb defines opp-s-500000000 (mask 0x08) before opp-500000000 (mask 0xf7).
        let opp500 = find_bin0_opp(&fdt, table, 500_000_000).unwrap();
        assert_eq!(opp500.name(), "opp-500000000");
        assert!(find_bin0_opp(&fdt, table, INTERMEDIATE_HZ).is_some());

        // Making the sibling node also claim bin 0 creates a duplicate and must fail closed.
        let mut dup_fdt = Fdt::from_bytes(ROCK4D_DTB).unwrap();
        let sibling_id = dup_fdt
            .get_by_path("/npu-opp-table/opp-s-500000000")
            .unwrap()
            .id();
        dup_fdt
            .node_mut(sibling_id)
            .unwrap()
            .get_property_mut("opp-supported-hw")
            .unwrap()
            .set_u32_ls(&[0x09, 0xffff]);
        assert!(
            find_bin0_opp(
                &dup_fdt,
                dup_fdt.get_by_path(TABLE_PATH).unwrap(),
                500_000_000
            )
            .is_none()
        );

        // Malformed or mismatched read-margin tables must reject qualification.
        assert!(!supports_opps(
            &fdt,
            table,
            rail,
            [0; 6],
            &[855_000, 1, 765_000],
            &OPPS
        ));
        assert!(!supports_opps(
            &fdt,
            table,
            rail,
            [0; 6],
            &[880_000, 1, 765_000, 2],
            &OPPS
        ));
        assert!(supports_opps(
            &fdt,
            table,
            rail,
            [0; 6],
            &[880_000, 1, 765_000, 2],
            &[IDLE, ACTIVE]
        ));
    }
}
