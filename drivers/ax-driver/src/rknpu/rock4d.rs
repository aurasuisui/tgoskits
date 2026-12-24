use alloc::{format, vec::Vec};
use core::time::Duration;

use axklib::{mmio::ioremap_raw, time::busy_wait};
use log::{info, warn};
use mmio_api::{MmioAddr, MmioRaw};
use rdrive::probe::{
    OnProbeError,
    fdt::{
        ClockLine, Fdt, NodeType, Phandle, child_nodes, clock_lines, clock_lines_from_property,
        reset_lines,
    },
};

use super::{
    Error, NPU_SUPPLY,
    power::{
        ACTIVE, Governor, Hardware, IDLE, INTERMEDIATE_HZ, OPPS, PEAK, Point, State,
        select_read_margin,
    },
};
use crate::soc::rockchip::polled_i2c::Rk3xI2c;

const FIXED_HZ: u64 = 800_000_000;
const BOOT_HZ: u64 = 198_000_000;
const PCLK_NPUTOP_ROOT: u32 = 239;
const NPU_GRF_RM_REGS: [(usize, u32); 3] = [(0x08, 0x1c), (0x0c, 0x3c), (0x10, 0x1c)];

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

fn prepare_working_point(
    fdt: &Fdt,
    npu: NodeType<'_>,
    clock: &ClockLine,
) -> Result<(u32, Option<Power>), OnProbeError> {
    let table = referenced(fdt, npu, "operating-points-v2")?;
    let spec = otp_cell(fdt, table, "specification_serial_number")?;
    let calibration = otp_cell(fdt, table, "opp-info")?;
    let otp_node = spec
        .parent()
        .filter(|node| compatible(*node, "rockchip,rk3576-otp"))
        .ok_or_else(|| OnProbeError::other("ROCK 4D NPU specification cell lacks RK3576 OTP"))?;
    if calibration.parent().map(|parent| parent.id()) != Some(otp_node.id()) {
        return Err(OnProbeError::other(
            "ROCK 4D NPU OTP cells have different providers",
        ));
    }
    for clock in clock_lines(otp_node)? {
        clock.enable()?;
    }
    let otp = mmio(otp_node, 0x88)?;
    let [specification] = read_otp_cell(&otp, spec)?;
    // Rockchip's specification serial-number cell uses the low five bits.
    let specification = specification & 0x1f;
    let bin = match specification {
        0x0d => 1,
        0x0a => 2,
        0x13 => 3,
        _ => 0,
    };
    let calibration = read_otp_cell(&otp, calibration)?;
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
    let (actual, boot_uv, i2c) = set_rail_voltage(fdt, rail, target, maximum)?;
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
    let power = if specification == 1
        && bin == 0
        && read_margin == 2
        && actual == ACTIVE.uv
        && boot_uv <= IDLE.uv
        && supports_opps(table, rail, calibration, &margin_cells, &OPPS)
    {
        info!("rknpu qualified OPPs 700/775, 800/800, 900/850, 950 MHz/875 mV");
        Some(Governor::with_max_hz(
            Board {
                clock: clock.clone(),
                i2c,
                grf,
                max_hz: PEAK.hz,
            },
            axklib::time::monotonic_nanos,
            PEAK.hz,
        ))
    } else if specification == 1
        && bin == 0
        && read_margin == 2
        && actual == ACTIVE.uv
        && boot_uv <= IDLE.uv
        && supports_opps(table, rail, calibration, &margin_cells, &[IDLE, ACTIVE])
    {
        info!("rknpu qualified OPPs 700 MHz/775 mV and 800 MHz/800 mV");
        Some(Governor::with_max_hz(
            Board {
                clock: clock.clone(),
                i2c,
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

fn enable_read_margin_clock(table: NodeType<'_>) -> Result<(), OnProbeError> {
    let id = rdif_clk::ClockId::from(PCLK_NPUTOP_ROOT as usize);
    clock_lines_from_property(table, "rockchip,opp-clocks")?
        .into_iter()
        .find(|clock| clock.id() == id)
        .ok_or_else(|| OnProbeError::other("NPU OPP peripheral clock missing"))?
        .enable()
}

fn set_rail_voltage(
    fdt: &Fdt,
    rail: NodeType<'_>,
    target: u32,
    maximum: u32,
) -> Result<(u32, u32, Rk3xI2c), OnProbeError> {
    const RK806_CHIP_NAME: u8 = 0x5a;
    if rail.name() != "DCDC_REG2" {
        return Err(OnProbeError::other(
            "ROCK 4D NPU supply is not the RK806 NPU buck",
        ));
    }
    let minimum = property_u32(rail, "regulator-min-microvolt")?;
    let maximum = maximum.min(property_u32(rail, "regulator-max-microvolt")?);
    let selector = target
        .checked_sub(BASE_UV)
        .map(|offset| offset.div_ceil(STEP_UV))
        .filter(|&selector| selector <= 159)
        .ok_or_else(|| OnProbeError::other("NPU target voltage outside RK806 selector range"))?
        as u8;
    let to_microvolts = |value: u8| BASE_UV + u32::from(value) * STEP_UV;
    let nominal = to_microvolts(selector);
    if !(minimum..=maximum).contains(&nominal) {
        return Err(OnProbeError::other(
            "NPU target voltage outside the validated RK806 range",
        ));
    }

    let pmic = rail
        .parent()
        .and_then(|node| node.parent())
        .filter(|node| compatible(*node, "rockchip,rk806"))
        .ok_or_else(|| OnProbeError::other("ROCK 4D PMIC unavailable"))?;
    let address = property_u32(pmic, "reg")?;
    let controller = pmic
        .parent()
        .filter(|node| compatible(*node, "rockchip,rk3576-i2c"))
        .ok_or_else(|| OnProbeError::other("ROCK 4D PMIC I2C controller unavailable"))?;
    if address != 0x23 || controller.path() != "/i2c@2ac40000" {
        return Err(OnProbeError::other(
            "ROCK 4D RK806 is not on the NPU board's dedicated I2C1",
        ));
    }
    let clocks = clock_lines(controller)?;
    for clock in &clocks {
        clock.enable()?;
    }
    let input_hz = clocks
        .iter()
        .find(|clock| clock.name() == Some("i2c"))
        .ok_or_else(|| OnProbeError::other("ROCK 4D PMIC I2C clock unavailable"))?
        .rate()?;
    for reset in reset_lines(controller)? {
        reset.deassert()?;
    }
    let pinctrl = rdrive::get_one::<rdif_pinctrl::PinctrlDevice>()
        .ok_or_else(|| OnProbeError::other("ROCK 4D I2C pinctrl missing"))?;
    pinctrl
        .try_lock()
        .map_err(|_| OnProbeError::other("ROCK 4D I2C pinctrl busy"))?
        .apply_fdt_default_state(fdt, controller.as_node())
        .map_err(|error| OnProbeError::other(format!("ROCK 4D I2C pinctrl: {error:?}")))?;
    // The probe hands the dedicated I2C1 controller to the qualified NPU device.
    let mut i2c = Rk3xI2c::new(mmio(controller, 0x220)?, input_hz, 100_000, 1000, 300)
        .map_err(|error| OnProbeError::other(format!("ROCK 4D PMIC I2C setup: {error:?}")))?;
    let address = address as u8;
    let mut id = [0; 2];
    i2c.read_regs(address, RK806_CHIP_NAME, &mut id)
        .map_err(|error| OnProbeError::other(format!("ROCK 4D RK806 identification: {error:?}")))?;
    if id[0] != 0x80 || id[1] >> 4 != 6 {
        return Err(OnProbeError::other("ROCK 4D RK806 identity mismatch"));
    }
    let read = |i2c: &mut Rk3xI2c, reg| {
        let mut byte = [0];
        i2c.read_regs(address, reg, &mut byte).map_err(|error| {
            OnProbeError::other(format!("ROCK 4D RK806 register {reg:#04x}: {error:?}"))
        })?;
        Ok::<u8, OnProbeError>(byte[0])
    };
    let enabled = read(&mut i2c, RK806_POWER_EN0)? & (1 << 1) != 0;
    let control = read(&mut i2c, RK806_BUCK2_CONTROL)?;
    if !enabled || control & 0xf0 != 0 {
        return Err(OnProbeError::other(
            "ROCK 4D NPU rail is off or controlled by RK806 DVS",
        ));
    }
    let before = to_microvolts(read(&mut i2c, RK806_BUCK2_ON_VSEL)?);
    if !(minimum..=maximum).contains(&before) {
        return Err(OnProbeError::other(format!(
            "ROCK 4D NPU boot rail {before} uV outside OPP limits"
        )));
    }
    let actual = if before < nominal {
        i2c.write_regs(address, RK806_BUCK2_ON_VSEL, &[selector])
            .map_err(|error| {
                OnProbeError::other(format!("ROCK 4D RK806 NPU voltage write: {error:?}"))
            })?;
        // Allow the boot rail to settle before programming SRAM timing or the clock.
        busy_wait(Duration::from_millis(2));
        to_microvolts(read(&mut i2c, RK806_BUCK2_ON_VSEL)?)
    } else {
        before
    };
    if !(nominal..=maximum).contains(&actual) {
        return Err(OnProbeError::other(format!(
            "ROCK 4D NPU rail readback mismatch: {actual} uV"
        )));
    }
    info!("ROCK 4D NPU RK806 selector: {before} uV -> {actual} uV");
    Ok((actual, before, i2c))
}

fn calibrated_voltage(hz: u64, base: u32, maximum: u32, data: [u8; 6]) -> u32 {
    let minimum_mhz = u64::from(u16::from_le_bytes([data[0], data[1]]));
    let maximum_mhz = u64::from(u16::from_le_bytes([data[2], data[3]]));
    if (minimum_mhz..=maximum_mhz).contains(&(hz / 1_000_000)) {
        base.saturating_add(u32::from(data[4]) * 1000).min(maximum)
    } else {
        base
    }
}

fn read_otp_cell<const SIZE: usize>(
    otp: &MmioRaw,
    cell: NodeType<'_>,
) -> Result<[u8; SIZE], OnProbeError> {
    let reg = cell
        .as_node()
        .get_property("reg")
        .filter(|prop| prop.data.len() == 8)
        .ok_or_else(|| OnProbeError::other("Invalid RK3576 OTP cell layout"))?;
    let mut reg = reg.get_u32_iter();
    let (Some(offset), Some(length)) = (reg.next(), reg.next()) else {
        return Err(OnProbeError::other("Invalid RK3576 OTP cell reg"));
    };
    let offset = offset as usize;
    if length as usize != SIZE || offset.checked_add(SIZE).is_none_or(|end| end > 0x100) {
        return Err(OnProbeError::other(
            "RK3576 OTP cell outside non-secure read window",
        ));
    }
    let mut value = [0; SIZE];
    let end = offset + SIZE;
    for word in (offset & !3..end).step_by(4) {
        let address = 0x1c0 + (word / 4) as u32;
        otp.write::<u32>(0x84, 2);
        otp.write::<u32>(0x04, (address << 16) | (1 << 8));
        otp.write::<u32>(0x08, 1);
        let mut ready = false;
        for _ in 0..10_000 {
            if otp.read::<u32>(0x84) & 2 != 0 {
                ready = true;
                break;
            }
            busy_wait(Duration::from_micros(1));
        }
        if !ready {
            return Err(OnProbeError::other("RK3576 OTP read timed out"));
        }
        let bytes = otp.read::<u32>(0x20).to_le_bytes();
        otp.write::<u32>(0x84, 2);
        let start = word.max(offset);
        let stop = (word + 4).min(end);
        value[start - offset..stop - offset].copy_from_slice(&bytes[start - word..stop - word]);
    }
    Ok(value)
}

fn otp_cell<'a>(
    fdt: &'a Fdt,
    table: NodeType<'_>,
    name: &str,
) -> Result<NodeType<'a>, OnProbeError> {
    let index = table
        .as_node()
        .get_property("nvmem-cell-names")
        .and_then(|prop| prop.as_str_iter().position(|value| value == name))
        .ok_or_else(|| OnProbeError::other(format!("NPU OTP cell {name} missing")))?;
    table
        .as_node()
        .get_property("nvmem-cells")
        .and_then(|prop| prop.get_u32_iter().nth(index))
        .and_then(|phandle| fdt.get_by_phandle(Phandle::from(phandle)))
        .ok_or_else(|| OnProbeError::other(format!("NPU OTP cell {name} reference missing")))
}

fn compatible(node: NodeType<'_>, name: &str) -> bool {
    node.as_node().compatibles().any(|value| value == name)
}

fn property_u32(node: NodeType<'_>, name: &str) -> Result<u32, OnProbeError> {
    node.as_node()
        .get_property(name)
        .and_then(|prop| prop.get_u32())
        .ok_or_else(|| OnProbeError::other(format!("{} has no valid {name}", node.name())))
}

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

const ADDRESS: u8 = 0x23;
const RK806_POWER_EN0: u8 = 0x00;
const RK806_BUCK2_ON_VSEL: u8 = 0x1b;
const RK806_BUCK2_CONTROL: u8 = 0x64;
const STEP_UV: u32 = 6_250;
const BASE_UV: u32 = 500_000;

// This control endpoint owns the shared RK806 rail and I2C1. The NPU
// submission endpoint shares only the short-lived per-core load meter.
pub(super) type Power = Governor<Board>;

impl rdrive::DriverGeneric for Power {
    fn name(&self) -> &str {
        "rock4d-npu-power"
    }
}

pub(super) struct Board {
    clock: ClockLine,
    i2c: Rk3xI2c,
    grf: MmioRaw,
    max_hz: u32,
}

impl Board {
    fn read_reg(&mut self, reg: u8) -> Result<u8, Error> {
        let mut byte = [0];
        self.i2c
            .read_regs(ADDRESS, reg, &mut byte)
            .map_err(|_| Error::PowerRead)?;
        Ok(byte[0])
    }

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

impl Hardware for Board {
    fn read(&mut self) -> Result<State, Error> {
        if self.read_reg(RK806_POWER_EN0)? & 2 == 0
            || self.read_reg(RK806_BUCK2_CONTROL)? & 0xf0 != 0
        {
            return Err(Error::InvalidData);
        }
        let read_margin = self.read_margin()?;
        let selector = self.read_reg(RK806_BUCK2_ON_VSEL)?;
        let hz = self.clock.rate().map_err(|_| Error::InvalidData)?;
        Ok(State {
            hz: u32::try_from(hz).map_err(|_| Error::InvalidData)?,
            uv: BASE_UV + u32::from(selector) * STEP_UV,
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
        let selector = ((uv - BASE_UV) / STEP_UV) as u8;
        info!("rknpu opp write rail uv={uv} selector={selector}");
        self.i2c
            .write_regs(ADDRESS, RK806_BUCK2_ON_VSEL, &[selector])
            .map_err(|_| Error::InvalidData)?;
        busy_wait(Duration::from_millis(2));
        Ok(())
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

fn find_bin0_opp<'a>(table: NodeType<'a>, hz: u32) -> Option<NodeType<'a>> {
    let mut matches = child_nodes(table).into_iter().filter(|node| {
        node.as_node()
            .get_property("opp-hz")
            .and_then(|prop| prop.get_u64())
            == Some(u64::from(hz))
            && node
                .as_node()
                .get_property("opp-supported-hw")
                .and_then(|prop| prop.get_u32_iter().next())
                .is_some_and(|mask| mask & 1 != 0)
    });
    let opp = matches.next()?;
    if matches.next().is_some() {
        return None;
    }
    let hw = opp.as_node().get_property("opp-supported-hw")?;
    let mut cells = hw.get_u32_iter();
    if cells.next().is_some_and(|value| value & 1 != 0) && cells.next() == Some(0xffff) {
        Some(opp)
    } else {
        None
    }
}

fn supports_intermediate_opp(table: NodeType<'_>, calibration: [u8; 6], opps: &[Point]) -> bool {
    let Ok(threshold_khz) = property_u32(table, "intermediate-threshold-freq") else {
        return false;
    };
    if u64::from(threshold_khz).checked_mul(1000) != Some(u64::from(INTERMEDIATE_HZ)) {
        return false;
    }
    let Some(opp) = find_bin0_opp(table, INTERMEDIATE_HZ) else {
        return false;
    };
    for grade in 0..=16 {
        let key = if grade == 0 {
            alloc::string::String::from("opp-microvolt")
        } else {
            format!("opp-microvolt-L{}", grade - 1)
        };
        let Some(prop) = opp.as_node().get_property(&key) else {
            if grade == 0 {
                return false;
            }
            continue;
        };
        let mut cells = prop.get_u32_iter();
        let (Some(base), Some(lo), Some(hi)) = (cells.next(), cells.next(), cells.next()) else {
            return false;
        };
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
    if needs_margin_switch && !supports_intermediate_opp(table, calibration, opps) {
        return false;
    }
    opps.iter().copied().all(|point| {
        if !(minimum.max(cold)..=maximum).contains(&point.uv) {
            return false;
        }
        let Some(opp) = find_bin0_opp(table, point.hz) else {
            return false;
        };
        let mut conservative = 0;
        for grade in 0..=16 {
            let key = if grade == 0 {
                alloc::string::String::from("opp-microvolt")
            } else {
                format!("opp-microvolt-L{}", grade - 1)
            };
            let Some(prop) = opp.as_node().get_property(&key) else {
                if grade == 0 {
                    return false;
                }
                continue;
            };
            let mut cells = prop.get_u32_iter();
            let (Some(base), Some(lo), Some(hi)) = (cells.next(), cells.next(), cells.next())
            else {
                return false;
            };
            if !(lo..=hi).contains(&point.uv) || base > point.uv {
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
