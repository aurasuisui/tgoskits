// Copyright 2025 The Axvisor Team
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Shared by RK3576 drivers; individual feature
// combinations only consume a subset of helpers.
#![allow(dead_code)]

//! Shared RK806 PMIC I2C regulator controller for RK3576 (ROCK 4D).
//!
//! On Radxa ROCK 4D, a single RK806 PMIC on `/i2c@2ac40000` (`0x23`) supplies
//! all five DVFS rails:
//! - `DCDC_REG1` (`vdd_cpu_big_s0`)
//! - `DCDC_REG2` (`vdd_npu_s0`)
//! - `DCDC_REG3` (`vdd_cpu_lit_s0`)
//! - `DCDC_REG7` (`vdd_logic_s0`, shared with VOP and SoC logic — read-only for DMC)
//! - `DCDC_REG10` (`vdd_ddr_s0`)
//!
//! All rail consumers share one bus instance serialized by a non-preempt-disabling
//! atomic bus-claim guard so slow I2C polling (`<= 100 ms`) and rail settle delays
//! (`<= 2 ms`) never mask interrupts or stall preemption while still preventing
//! concurrent I2C register corruption.

#[cfg(target_arch = "aarch64")]
use alloc::format;
#[cfg(target_arch = "aarch64")]
use core::time::Duration;
use core::{
    cell::UnsafeCell,
    sync::atomic::{AtomicBool, Ordering},
};

#[cfg(target_arch = "aarch64")]
use axklib::{mmio::ioremap_raw, time::busy_wait};
#[cfg(target_arch = "aarch64")]
use log::info;
#[cfg(target_arch = "aarch64")]
use mmio_api::MmioAddr;
#[cfg(target_arch = "aarch64")]
use rdrive::probe::{
    OnProbeError,
    fdt::{Fdt, NodeType, clock_lines, reset_lines},
};

#[cfg(target_arch = "aarch64")]
use super::polled_i2c::{Error as PolledI2cError, Rk3xI2c};

/// Standard RK806 I2C 7-bit address on ROCK 4D (`/i2c@2ac40000/pmic@23`).
pub(crate) const RK806_I2C_ADDR: u8 = 0x23;
/// RK806 chip identity registers (`0x5a == 0x80`, `0x5b >> 4 == 6`).
pub(crate) const RK806_CHIP_NAME_REG: u8 = 0x5a;
pub(crate) const RK806_CHIP_NAME_EXPECTED: u8 = 0x80;
pub(crate) const RK806_CHIP_VER_FAMILY_EXPECTED: u8 = 6;

/// RK806 linear voltage range 1 (`500 mV ..= 1493.75 mV`, `6.25 mV` step).
pub(crate) const RK806_BASE_UV: u32 = 500_000;
pub(crate) const RK806_STEP_UV: u32 = 6_250;
pub(crate) const RK806_MAX_LINEAR_SELECTOR: u8 = 159;

/// Default maximum voltage step per write for stepped ramps (`25 mV` = 4 selectors).
pub(crate) const DEFAULT_MAX_STEP_UV: u32 = 25_000;
/// Per-step settle time for stepped ramps (`<= 25 mV` at RK806 `12.5 mV/us` ramp).
pub(crate) const STEP_SETTLE_US: u32 = 1_000;
/// Final rail settle time matching the proven ROCK 4D NPU bring-up path.
pub(crate) const FINAL_SETTLE_US: u32 = 2_000;

/// RK806 DCDC buck channel identifier (`DCDC_REG1` ..= `DCDC_REG10`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(crate) enum Rk806Buck {
    Buck1  = 1,
    Buck2  = 2,
    Buck3  = 3,
    Buck4  = 4,
    Buck5  = 5,
    Buck6  = 6,
    Buck7  = 7,
    Buck8  = 8,
    Buck9  = 9,
    Buck10 = 10,
}

impl Rk806Buck {
    /// Parse a device-tree regulator node name (`DCDC_REG1`..`DCDC_REG10`).
    pub(crate) fn from_dt_name(name: &str) -> Option<Self> {
        match name {
            "DCDC_REG1" => Some(Self::Buck1),
            "DCDC_REG2" => Some(Self::Buck2),
            "DCDC_REG3" => Some(Self::Buck3),
            "DCDC_REG4" => Some(Self::Buck4),
            "DCDC_REG5" => Some(Self::Buck5),
            "DCDC_REG6" => Some(Self::Buck6),
            "DCDC_REG7" => Some(Self::Buck7),
            "DCDC_REG8" => Some(Self::Buck8),
            "DCDC_REG9" => Some(Self::Buck9),
            "DCDC_REG10" => Some(Self::Buck10),
            _ => None,
        }
    }

    pub(crate) const fn index(self) -> u8 {
        self as u8 - 1
    }

    /// `POWER_EN{0,1,2}` register address and enable bit mask for this buck.
    pub(crate) const fn power_en_reg(self) -> (u8, u8) {
        let idx = self.index();
        (idx / 4, 1u8 << (idx % 4))
    }

    /// `BUCKx_ON_VSEL` register address (`0x1a ..= 0x23`).
    pub(crate) const fn on_vsel_reg(self) -> u8 {
        0x1a + self.index()
    }

    /// `BUCK_VSEL_CTR_SEL` register address (`0x64 ..= 0x68`) and nibble mask.
    ///
    /// Non-zero bits in this nibble mean external DVS pins override `ON_VSEL`,
    /// in which case software must refuse voltage writes.
    pub(crate) const fn vsel_ctr_reg(self) -> (u8, u8) {
        let idx = self.index();
        let reg = 0x64 + (idx / 2);
        let mask = if idx % 2 == 0 { 0x0f } else { 0xf0 };
        (reg, mask)
    }

    pub(crate) const fn dt_name(self) -> &'static str {
        match self {
            Self::Buck1 => "DCDC_REG1",
            Self::Buck2 => "DCDC_REG2",
            Self::Buck3 => "DCDC_REG3",
            Self::Buck4 => "DCDC_REG4",
            Self::Buck5 => "DCDC_REG5",
            Self::Buck6 => "DCDC_REG6",
            Self::Buck7 => "DCDC_REG7",
            Self::Buck8 => "DCDC_REG8",
            Self::Buck9 => "DCDC_REG9",
            Self::Buck10 => "DCDC_REG10",
        }
    }
}

/// Errors returned by RK806 regulator operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Rk806Error {
    NotInitialized,
    BusBusy,
    TransportNack,
    TransportTimeout,
    TransportInvalid,
    IdentityMismatch { chip_name: u8, chip_ver: u8 },
    RailDisabled(Rk806Buck),
    RailDvsControlled(Rk806Buck),
    OutOfRange { uv: u32 },
    SelectorOutOfRange { selector: u8 },
    ReadbackMismatch { expected_uv: u32, actual_uv: u32 },
}

/// Snapshot of a single RK806 buck channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BuckStatus {
    pub enabled: bool,
    pub dvs_controlled: bool,
    pub selector: u8,
    pub uv: u32,
}

impl BuckStatus {
    /// ON_VSEL is only the active selector while software controls this rail.
    pub(crate) fn active_uv(&self, buck: Rk806Buck) -> Result<u32, Rk806Error> {
        if !self.enabled {
            Err(Rk806Error::RailDisabled(buck))
        } else if self.dvs_controlled {
            Err(Rk806Error::RailDvsControlled(buck))
        } else {
            Ok(self.uv)
        }
    }
}

/// Result of a stepped, readback-verified voltage transition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SteppedVoltageResult {
    pub from_uv: u32,
    pub actual_uv: u32,
    pub steps: u32,
}

/// Convert microvolts to the smallest RK806 linear selector whose voltage is `>= uv`.
pub(crate) fn uv_to_selector_ceil(uv: u32) -> Result<u8, Rk806Error> {
    let offset = uv
        .checked_sub(RK806_BASE_UV)
        .ok_or(Rk806Error::OutOfRange { uv })?;
    let sel = offset.div_ceil(RK806_STEP_UV);
    if sel > u32::from(RK806_MAX_LINEAR_SELECTOR) {
        return Err(Rk806Error::OutOfRange { uv });
    }
    Ok(sel as u8)
}

/// Convert an RK806 linear selector (`0..=159`) to microvolts.
pub(crate) fn selector_to_uv(selector: u8) -> Result<u32, Rk806Error> {
    if selector > RK806_MAX_LINEAR_SELECTOR {
        return Err(Rk806Error::SelectorOutOfRange { selector });
    }
    Ok(RK806_BASE_UV + u32::from(selector) * RK806_STEP_UV)
}

/// Abstract I2C register transport used by [`Rk806Controller`].
pub(crate) trait Rk806Transport {
    fn read_regs(&mut self, addr: u8, reg: u8, buf: &mut [u8]) -> Result<(), Rk806Error>;
    fn write_regs(&mut self, addr: u8, reg: u8, data: &[u8]) -> Result<(), Rk806Error>;
    fn delay_us(&mut self, us: u32);
}

/// Protocol-level RK806 PMIC controller operating over an [`Rk806Transport`].
pub(crate) struct Rk806Controller<T: Rk806Transport> {
    addr: u8,
    transport: T,
}

impl<T: Rk806Transport> Rk806Controller<T> {
    pub(crate) fn new(addr: u8, transport: T) -> Self {
        Self { addr, transport }
    }

    fn read_reg(&mut self, reg: u8) -> Result<u8, Rk806Error> {
        let mut byte = [0u8; 1];
        self.transport.read_regs(self.addr, reg, &mut byte)?;
        Ok(byte[0])
    }

    fn write_reg(&mut self, reg: u8, value: u8) -> Result<(), Rk806Error> {
        self.transport.write_regs(self.addr, reg, &[value])
    }

    /// Read and validate RK806 identity registers (`0x5a == 0x80`, `0x5b >> 4 == 6`).
    pub(crate) fn verify_identity(&mut self) -> Result<(u8, u8), Rk806Error> {
        let mut id = [0u8; 2];
        self.transport
            .read_regs(self.addr, RK806_CHIP_NAME_REG, &mut id)?;
        if id[0] != RK806_CHIP_NAME_EXPECTED || (id[1] >> 4) != RK806_CHIP_VER_FAMILY_EXPECTED {
            return Err(Rk806Error::IdentityMismatch {
                chip_name: id[0],
                chip_ver: id[1],
            });
        }
        Ok((id[0], id[1]))
    }

    /// Inspect a buck rail's enable state, DVS-control state, and programmed voltage.
    pub(crate) fn read_buck_status(&mut self, buck: Rk806Buck) -> Result<BuckStatus, Rk806Error> {
        let (en_reg, en_mask) = buck.power_en_reg();
        let enabled = self.read_reg(en_reg)? & en_mask != 0;
        let (ctr_reg, ctr_mask) = buck.vsel_ctr_reg();
        let dvs_controlled = self.read_reg(ctr_reg)? & ctr_mask != 0;
        let selector = self.read_reg(buck.on_vsel_reg())?;
        let uv = selector_to_uv(selector)?;
        Ok(BuckStatus {
            enabled,
            dvs_controlled,
            selector,
            uv,
        })
    }

    /// Verify a buck rail is powered on and software-controlled (`ON_VSEL`, not DVS pins).
    pub(crate) fn check_buck_writable(&mut self, buck: Rk806Buck) -> Result<(), Rk806Error> {
        let (en_reg, en_mask) = buck.power_en_reg();
        if self.read_reg(en_reg)? & en_mask == 0 {
            return Err(Rk806Error::RailDisabled(buck));
        }
        let (ctr_reg, ctr_mask) = buck.vsel_ctr_reg();
        if self.read_reg(ctr_reg)? & ctr_mask != 0 {
            return Err(Rk806Error::RailDvsControlled(buck));
        }
        Ok(())
    }

    /// Read the active software-controlled voltage of `buck`.
    pub(crate) fn read_buck_uv(&mut self, buck: Rk806Buck) -> Result<u32, Rk806Error> {
        self.check_buck_writable(buck)?;
        let selector = self.read_reg(buck.on_vsel_reg())?;
        selector_to_uv(selector)
    }

    /// Observe a rail without writing it. Never report the inactive ON_VSEL bank.
    pub(crate) fn read_buck_uv_readonly(&mut self, buck: Rk806Buck) -> Result<u32, Rk806Error> {
        self.read_buck_status(buck)?.active_uv(buck)
    }

    /// Direct single-selector write with settle delay (used by NPU compatibility path).
    pub(crate) fn write_buck_selector_direct(
        &mut self,
        buck: Rk806Buck,
        selector: u8,
        settle_us: u32,
    ) -> Result<(), Rk806Error> {
        let _ = selector_to_uv(selector)?;
        self.write_reg(buck.on_vsel_reg(), selector)?;
        if settle_us > 0 {
            self.transport.delay_us(settle_us);
        }
        Ok(())
    }

    /// Ramp `buck` toward `target_uv` in bounded steps (`<= max_step_uv`), verifying
    /// `ON_VSEL` readback after every step.
    pub(crate) fn set_buck_uv_stepped_verified(
        &mut self,
        buck: Rk806Buck,
        target_uv: u32,
        min_uv: u32,
        max_uv: u32,
        max_step_uv: u32,
    ) -> Result<SteppedVoltageResult, Rk806Error> {
        if min_uv > max_uv || !(min_uv..=max_uv).contains(&target_uv) {
            return Err(Rk806Error::OutOfRange { uv: target_uv });
        }
        let target_sel = uv_to_selector_ceil(target_uv)?;
        let target_nominal_uv = selector_to_uv(target_sel)?;
        if !(min_uv..=max_uv).contains(&target_nominal_uv) {
            return Err(Rk806Error::OutOfRange {
                uv: target_nominal_uv,
            });
        }

        self.check_buck_writable(buck)?;
        let mut current_sel = self.read_reg(buck.on_vsel_reg())?;
        let from_uv = selector_to_uv(current_sel)?;
        if current_sel == target_sel {
            return Ok(SteppedVoltageResult {
                from_uv,
                actual_uv: from_uv,
                steps: 0,
            });
        }

        let max_step_sel = ((max_step_uv / RK806_STEP_UV).max(1)).min(u32::from(u8::MAX)) as u8;
        let reg = buck.on_vsel_reg();
        let mut steps = 0u32;

        while current_sel != target_sel {
            let next_sel = if target_sel > current_sel {
                current_sel.saturating_add(max_step_sel).min(target_sel)
            } else {
                current_sel.saturating_sub(max_step_sel).max(target_sel)
            };
            self.write_reg(reg, next_sel)?;
            let settle_us = if next_sel == target_sel {
                FINAL_SETTLE_US
            } else {
                STEP_SETTLE_US
            };
            self.transport.delay_us(settle_us);

            let readback_sel = self.read_reg(reg)?;
            if readback_sel != next_sel {
                let expected_uv = selector_to_uv(next_sel)?;
                let actual_uv = selector_to_uv(readback_sel).unwrap_or(0);
                return Err(Rk806Error::ReadbackMismatch {
                    expected_uv,
                    actual_uv,
                });
            }
            current_sel = readback_sel;
            steps += 1;
        }

        Ok(SteppedVoltageResult {
            from_uv,
            actual_uv: selector_to_uv(current_sel)?,
            steps,
        })
    }
}

/// Non-preempt-disabling shared RK806 bus serializer.
pub(crate) struct SharedRk806Bus<T: Rk806Transport> {
    locked: AtomicBool,
    controller: UnsafeCell<Option<Rk806Controller<T>>>,
}

// SAFETY: Access to `controller` is strictly serialized by the atomic `locked`
// acquire/release handshake, and `T: Send` permits moving between CPUs/threads.
unsafe impl<T: Rk806Transport + Send> Sync for SharedRk806Bus<T> {}
unsafe impl<T: Rk806Transport + Send> Send for SharedRk806Bus<T> {}

struct BusLease<'a, T: Rk806Transport> {
    bus: &'a SharedRk806Bus<T>,
}

impl<T: Rk806Transport> Drop for BusLease<'_, T> {
    fn drop(&mut self) {
        self.bus.locked.store(false, Ordering::Release);
    }
}

impl<T: Rk806Transport> SharedRk806Bus<T> {
    pub(crate) const fn new() -> Self {
        Self {
            locked: AtomicBool::new(false),
            controller: UnsafeCell::new(None),
        }
    }

    fn acquire(&self, wait_step: impl Fn()) -> Result<BusLease<'_, T>, Rk806Error> {
        const MAX_ATTEMPTS: usize = 20_000;
        for _ in 0..MAX_ATTEMPTS {
            if self
                .locked
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                return Ok(BusLease { bus: self });
            }
            wait_step();
        }
        Err(Rk806Error::BusBusy)
    }

    pub(crate) fn ensure_initialized<E>(
        &self,
        wait_step: impl Fn(),
        init: impl FnOnce() -> Result<Rk806Controller<T>, E>,
        busy_err: impl FnOnce() -> E,
    ) -> Result<bool, E> {
        let lease = self.acquire(wait_step).map_err(|_| busy_err())?;
        // SAFETY: `lease` holds exclusive ownership of `self.controller`.
        let slot = unsafe { &mut *lease.bus.controller.get() };
        if slot.is_some() {
            return Ok(false);
        }
        *slot = Some(init()?);
        Ok(true)
    }

    pub(crate) fn with_controller<R>(
        &self,
        wait_step: impl Fn(),
        f: impl FnOnce(&mut Rk806Controller<T>) -> Result<R, Rk806Error>,
    ) -> Result<R, Rk806Error> {
        let lease = self.acquire(wait_step)?;
        // SAFETY: `lease` holds exclusive ownership of `self.controller`.
        let slot = unsafe { &mut *lease.bus.controller.get() };
        let controller = slot.as_mut().ok_or(Rk806Error::NotInitialized)?;
        f(controller)
    }
}

#[cfg(target_arch = "aarch64")]
struct Rk3xI2cTransport {
    i2c: Rk3xI2c,
}

#[cfg(target_arch = "aarch64")]
impl From<PolledI2cError> for Rk806Error {
    fn from(err: PolledI2cError) -> Self {
        match err {
            PolledI2cError::Nack => Self::TransportNack,
            PolledI2cError::Timeout => Self::TransportTimeout,
            PolledI2cError::Invalid => Self::TransportInvalid,
        }
    }
}

#[cfg(target_arch = "aarch64")]
impl Rk806Transport for Rk3xI2cTransport {
    fn read_regs(&mut self, addr: u8, reg: u8, buf: &mut [u8]) -> Result<(), Rk806Error> {
        self.i2c.read_regs(addr, reg, buf).map_err(Rk806Error::from)
    }

    fn write_regs(&mut self, addr: u8, reg: u8, data: &[u8]) -> Result<(), Rk806Error> {
        self.i2c
            .write_regs(addr, reg, data)
            .map_err(Rk806Error::from)
    }

    fn delay_us(&mut self, us: u32) {
        busy_wait(Duration::from_micros(u64::from(us)));
    }
}

#[cfg(target_arch = "aarch64")]
static SHARED_RK806: SharedRk806Bus<Rk3xI2cTransport> = SharedRk806Bus::new();

#[cfg(target_arch = "aarch64")]
fn wait_bus_step() {
    busy_wait(Duration::from_micros(10));
}

/// Lightweight handle to a single RK806 buck channel backed by the shared I2C1 bus.
#[cfg(target_arch = "aarch64")]
#[derive(Debug, Clone, Copy)]
pub(crate) struct Rk806RailHandle {
    buck: Rk806Buck,
    min_uv: u32,
    max_uv: u32,
}

#[cfg(target_arch = "aarch64")]
impl Rk806RailHandle {
    pub(crate) const fn buck(&self) -> Rk806Buck {
        self.buck
    }

    pub(crate) const fn min_uv(&self) -> u32 {
        self.min_uv
    }

    pub(crate) const fn max_uv(&self) -> u32 {
        self.max_uv
    }

    pub(crate) fn read_status(&self) -> Result<BuckStatus, Rk806Error> {
        SHARED_RK806.with_controller(wait_bus_step, |ctrl| ctrl.read_buck_status(self.buck))
    }

    pub(crate) fn read_uv(&self) -> Result<u32, Rk806Error> {
        SHARED_RK806.with_controller(wait_bus_step, |ctrl| ctrl.read_buck_uv(self.buck))
    }

    pub(crate) fn read_uv_readonly(&self) -> Result<u32, Rk806Error> {
        SHARED_RK806.with_controller(wait_bus_step, |ctrl| ctrl.read_buck_uv_readonly(self.buck))
    }

    pub(crate) fn write_selector_direct(
        &self,
        selector: u8,
        settle_us: u32,
    ) -> Result<(), Rk806Error> {
        SHARED_RK806.with_controller(wait_bus_step, |ctrl| {
            ctrl.write_buck_selector_direct(self.buck, selector, settle_us)
        })
    }

    pub(crate) fn set_uv_stepped_verified(
        &self,
        target_uv: u32,
        max_uv_limit: u32,
        max_step_uv: u32,
    ) -> Result<SteppedVoltageResult, Rk806Error> {
        let effective_max = self.max_uv.min(max_uv_limit);
        SHARED_RK806.with_controller(wait_bus_step, |ctrl| {
            ctrl.set_buck_uv_stepped_verified(
                self.buck,
                target_uv,
                self.min_uv,
                effective_max,
                max_step_uv,
            )
        })
    }
}

#[cfg(target_arch = "aarch64")]
fn property_u32(node: NodeType<'_>, name: &str) -> Result<u32, OnProbeError> {
    node.as_node()
        .get_property(name)
        .and_then(|prop| prop.get_u32())
        .ok_or_else(|| OnProbeError::other(format!("{} has no valid {name}", node.name())))
}

#[cfg(target_arch = "aarch64")]
fn compatible(node: NodeType<'_>, name: &str) -> bool {
    node.as_node().compatibles().any(|value| value == name)
}

/// Bind a ROCK 4D RK806 regulator node (`DCDC_REG*`) to the shared I2C1 PMIC bus,
/// initializing `/i2c@2ac40000` and verifying RK806 chip identity on first caller.
#[cfg(target_arch = "aarch64")]
pub(crate) fn init_from_fdt_rail(
    fdt: &Fdt,
    rail: NodeType<'_>,
) -> Result<Rk806RailHandle, OnProbeError> {
    let buck = Rk806Buck::from_dt_name(rail.name()).ok_or_else(|| {
        OnProbeError::other(format!(
            "ROCK 4D supply {} is not an RK806 DCDC buck",
            rail.name()
        ))
    })?;
    let min_uv = property_u32(rail, "regulator-min-microvolt")?;
    let max_uv = property_u32(rail, "regulator-max-microvolt")?;
    if min_uv > max_uv {
        return Err(OnProbeError::other(format!(
            "ROCK 4D supply {} has inverted voltage bounds {min_uv}..{max_uv}",
            rail.name()
        )));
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
    if address != u32::from(RK806_I2C_ADDR) || controller.path() != "/i2c@2ac40000" {
        return Err(OnProbeError::other(
            "ROCK 4D RK806 is not on the board's dedicated I2C1",
        ));
    }

    let initialized_now = SHARED_RK806.ensure_initialized(
        wait_bus_step,
        || {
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

            let reg = controller
                .regs()
                .into_iter()
                .next()
                .filter(|r| r.address.is_multiple_of(4) && r.size.is_some_and(|s| s >= 0x220))
                .ok_or_else(|| {
                    OnProbeError::other("ROCK 4D PMIC I2C has an invalid MMIO resource")
                })?;
            let mmio = ioremap_raw(MmioAddr::from(reg.address), 0x220).map_err(|error| {
                OnProbeError::other(format!("ROCK 4D PMIC I2C MMIO mapping: {error:?}"))
            })?;
            let i2c = Rk3xI2c::new(mmio, input_hz, 100_000, 1000, 300).map_err(|error| {
                OnProbeError::other(format!("ROCK 4D PMIC I2C setup: {error:?}"))
            })?;
            let mut ctrl = Rk806Controller::new(RK806_I2C_ADDR, Rk3xI2cTransport { i2c });
            ctrl.verify_identity().map_err(|error| match error {
                Rk806Error::IdentityMismatch { .. } => {
                    OnProbeError::other("ROCK 4D RK806 identity mismatch")
                }
                other => OnProbeError::other(format!("ROCK 4D RK806 identification: {other:?}")),
            })?;
            Ok(ctrl)
        },
        || OnProbeError::other("ROCK 4D shared RK806 I2C bus busy"),
    )?;

    if initialized_now {
        info!("rk806-i2c: shared RK806 PMIC initialized on /i2c@2ac40000 addr=0x23");
    }

    Ok(Rk806RailHandle {
        buck,
        min_uv,
        max_uv,
    })
}

#[cfg(test)]
mod tests {
    use alloc::{sync::Arc, vec::Vec};

    use super::*;

    struct MockRk806 {
        regs: [u8; 256],
        writes: Vec<(u8, u8)>,
        delays_us: Vec<u32>,
        fail_write_on: Option<usize>,
        corrupt_write_on: Option<usize>,
        write_count: usize,
        in_flight: Option<Arc<AtomicBool>>,
    }

    impl MockRk806 {
        fn new() -> Self {
            let mut regs = [0u8; 256];
            regs[0x5a] = 0x80;
            regs[0x5b] = 0x61;
            regs[0x00] = 0x0f;
            regs[0x01] = 0x0f;
            regs[0x02] = 0x03;
            regs[Rk806Buck::Buck1.on_vsel_reg() as usize] = 56;
            regs[Rk806Buck::Buck2.on_vsel_reg() as usize] = 40;
            regs[Rk806Buck::Buck3.on_vsel_reg() as usize] = 56;
            regs[Rk806Buck::Buck7.on_vsel_reg() as usize] = 40;
            regs[Rk806Buck::Buck10.on_vsel_reg() as usize] = 40;
            Self {
                regs,
                writes: Vec::new(),
                delays_us: Vec::new(),
                fail_write_on: None,
                corrupt_write_on: None,
                write_count: 0,
                in_flight: None,
            }
        }
    }

    impl Rk806Transport for MockRk806 {
        fn read_regs(&mut self, addr: u8, reg: u8, buf: &mut [u8]) -> Result<(), Rk806Error> {
            assert_eq!(addr, RK806_I2C_ADDR);
            if let Some(flag) = &self.in_flight {
                assert!(!flag.swap(true, Ordering::SeqCst), "concurrent I2C access!");
            }
            for (i, byte) in buf.iter_mut().enumerate() {
                *byte = self.regs[(reg as usize + i) & 0xff];
            }
            if let Some(flag) = &self.in_flight {
                flag.store(false, Ordering::SeqCst);
            }
            Ok(())
        }

        fn write_regs(&mut self, addr: u8, reg: u8, data: &[u8]) -> Result<(), Rk806Error> {
            assert_eq!(addr, RK806_I2C_ADDR);
            if let Some(flag) = &self.in_flight {
                assert!(!flag.swap(true, Ordering::SeqCst), "concurrent I2C access!");
            }
            self.write_count += 1;
            let res = if self.fail_write_on == Some(self.write_count) {
                Err(Rk806Error::TransportNack)
            } else {
                for (i, &byte) in data.iter().enumerate() {
                    let r = (reg as usize + i) & 0xff;
                    self.writes.push((r as u8, byte));
                    if self.corrupt_write_on == Some(self.write_count) {
                        self.regs[r] = byte.saturating_sub(1);
                    } else {
                        self.regs[r] = byte;
                    }
                }
                Ok(())
            };
            if let Some(flag) = &self.in_flight {
                flag.store(false, Ordering::SeqCst);
            }
            res
        }

        fn delay_us(&mut self, us: u32) {
            self.delays_us.push(us);
        }
    }

    #[test]
    fn buck_register_mapping_matches_rk806_datasheet() {
        assert_eq!(Rk806Buck::from_dt_name("DCDC_REG1"), Some(Rk806Buck::Buck1));
        assert_eq!(Rk806Buck::from_dt_name("DCDC_REG2"), Some(Rk806Buck::Buck2));
        assert_eq!(Rk806Buck::from_dt_name("DCDC_REG3"), Some(Rk806Buck::Buck3));
        assert_eq!(Rk806Buck::from_dt_name("DCDC_REG7"), Some(Rk806Buck::Buck7));
        assert_eq!(
            Rk806Buck::from_dt_name("DCDC_REG10"),
            Some(Rk806Buck::Buck10)
        );
        assert_eq!(Rk806Buck::from_dt_name("DCDC_REG11"), None);

        assert_eq!(Rk806Buck::Buck1.power_en_reg(), (0x00, 0x01));
        assert_eq!(Rk806Buck::Buck1.on_vsel_reg(), 0x1a);
        assert_eq!(Rk806Buck::Buck1.vsel_ctr_reg(), (0x64, 0x0f));

        assert_eq!(Rk806Buck::Buck2.power_en_reg(), (0x00, 0x02));
        assert_eq!(Rk806Buck::Buck2.on_vsel_reg(), 0x1b);
        assert_eq!(Rk806Buck::Buck2.vsel_ctr_reg(), (0x64, 0xf0));

        assert_eq!(Rk806Buck::Buck3.power_en_reg(), (0x00, 0x04));
        assert_eq!(Rk806Buck::Buck3.on_vsel_reg(), 0x1c);
        assert_eq!(Rk806Buck::Buck3.vsel_ctr_reg(), (0x65, 0x0f));

        assert_eq!(Rk806Buck::Buck7.power_en_reg(), (0x01, 0x04));
        assert_eq!(Rk806Buck::Buck7.on_vsel_reg(), 0x20);
        assert_eq!(Rk806Buck::Buck7.vsel_ctr_reg(), (0x67, 0x0f));

        assert_eq!(Rk806Buck::Buck10.power_en_reg(), (0x02, 0x02));
        assert_eq!(Rk806Buck::Buck10.on_vsel_reg(), 0x23);
        assert_eq!(Rk806Buck::Buck10.vsel_ctr_reg(), (0x68, 0xf0));
    }

    #[test]
    fn voltage_selector_conversion_roundtrips_and_enforces_limits() {
        assert_eq!(uv_to_selector_ceil(500_000), Ok(0));
        assert_eq!(uv_to_selector_ceil(500_001), Ok(1));
        assert_eq!(uv_to_selector_ceil(750_000), Ok(40));
        assert_eq!(uv_to_selector_ceil(800_000), Ok(48));
        assert_eq!(uv_to_selector_ceil(850_000), Ok(56));
        assert_eq!(uv_to_selector_ceil(950_000), Ok(72));
        assert_eq!(uv_to_selector_ceil(1_493_750), Ok(159));
        assert_eq!(
            uv_to_selector_ceil(499_999),
            Err(Rk806Error::OutOfRange { uv: 499_999 })
        );
        assert_eq!(
            uv_to_selector_ceil(1_500_000),
            Err(Rk806Error::OutOfRange { uv: 1_500_000 })
        );
        assert_eq!(selector_to_uv(159), Ok(1_493_750));
        assert_eq!(
            selector_to_uv(160),
            Err(Rk806Error::SelectorOutOfRange { selector: 160 })
        );
    }

    #[test]
    fn verifies_identity_and_rejects_disabled_or_dvs_controlled_rails() {
        let mut ctrl = Rk806Controller::new(RK806_I2C_ADDR, MockRk806::new());
        assert_eq!(ctrl.verify_identity(), Ok((0x80, 0x61)));
        assert_eq!(ctrl.read_buck_uv(Rk806Buck::Buck1), Ok(850_000));
        assert_eq!(ctrl.read_buck_uv(Rk806Buck::Buck3), Ok(850_000));
        assert_eq!(ctrl.read_buck_uv(Rk806Buck::Buck10), Ok(750_000));
        assert_eq!(ctrl.read_buck_uv_readonly(Rk806Buck::Buck7), Ok(750_000));

        ctrl.transport.regs[0x5b] = 0x51;
        assert_eq!(
            ctrl.verify_identity(),
            Err(Rk806Error::IdentityMismatch {
                chip_name: 0x80,
                chip_ver: 0x51
            })
        );
        ctrl.transport.regs[0x5b] = 0x61;

        ctrl.transport.regs[0x00] &= !0x04;
        assert_eq!(
            ctrl.read_buck_uv(Rk806Buck::Buck3),
            Err(Rk806Error::RailDisabled(Rk806Buck::Buck3))
        );
        assert_eq!(
            ctrl.set_buck_uv_stepped_verified(
                Rk806Buck::Buck3,
                800_000,
                550_000,
                950_000,
                DEFAULT_MAX_STEP_UV
            ),
            Err(Rk806Error::RailDisabled(Rk806Buck::Buck3))
        );
        assert!(ctrl.transport.writes.is_empty());

        ctrl.transport.regs[0x00] |= 0x04;
        ctrl.transport.regs[0x68] = 0x10;
        assert_eq!(
            ctrl.read_buck_uv(Rk806Buck::Buck10),
            Err(Rk806Error::RailDvsControlled(Rk806Buck::Buck10))
        );
        assert_eq!(
            ctrl.read_buck_uv_readonly(Rk806Buck::Buck10),
            Err(Rk806Error::RailDvsControlled(Rk806Buck::Buck10))
        );
        let (reg, mask) = Rk806Buck::Buck7.vsel_ctr_reg();
        ctrl.transport.regs[reg as usize] |= mask;
        let status = ctrl.read_buck_status(Rk806Buck::Buck7).unwrap();
        assert!(status.enabled && status.dvs_controlled);
        assert_eq!(status.uv, 750_000);
        assert_eq!(
            ctrl.read_buck_uv_readonly(Rk806Buck::Buck7),
            Err(Rk806Error::RailDvsControlled(Rk806Buck::Buck7))
        );
        assert!(ctrl.transport.writes.is_empty());
    }

    #[test]
    fn stepped_ramp_up_and_down_verifies_every_step_and_aborts_on_fault() {
        let mut ctrl = Rk806Controller::new(RK806_I2C_ADDR, MockRk806::new());

        let res = ctrl
            .set_buck_uv_stepped_verified(
                Rk806Buck::Buck10,
                825_000,
                550_000,
                1_200_000,
                DEFAULT_MAX_STEP_UV,
            )
            .unwrap();
        assert_eq!(
            res,
            SteppedVoltageResult {
                from_uv: 750_000,
                actual_uv: 825_000,
                steps: 3,
            }
        );
        assert_eq!(
            ctrl.transport.writes,
            alloc::vec![(0x23, 44), (0x23, 48), (0x23, 52)]
        );
        assert_eq!(ctrl.transport.delays_us, alloc::vec![1_000, 1_000, 2_000]);

        ctrl.transport.writes.clear();
        let res = ctrl
            .set_buck_uv_stepped_verified(
                Rk806Buck::Buck1,
                800_000,
                550_000,
                950_000,
                DEFAULT_MAX_STEP_UV,
            )
            .unwrap();
        assert_eq!(res.steps, 2);
        assert_eq!(res.actual_uv, 800_000);
        assert_eq!(ctrl.transport.writes, alloc::vec![(0x1a, 52), (0x1a, 48)]);

        let mut bad_rb = Rk806Controller::new(RK806_I2C_ADDR, MockRk806::new());
        bad_rb.transport.corrupt_write_on = Some(2);
        let err = bad_rb
            .set_buck_uv_stepped_verified(
                Rk806Buck::Buck10,
                825_000,
                550_000,
                1_200_000,
                DEFAULT_MAX_STEP_UV,
            )
            .unwrap_err();
        assert_eq!(
            err,
            Rk806Error::ReadbackMismatch {
                expected_uv: 800_000,
                actual_uv: 793_750,
            }
        );
        assert_eq!(bad_rb.transport.writes.len(), 2);

        let mut nack = Rk806Controller::new(RK806_I2C_ADDR, MockRk806::new());
        nack.transport.fail_write_on = Some(2);
        assert_eq!(
            nack.set_buck_uv_stepped_verified(
                Rk806Buck::Buck10,
                825_000,
                550_000,
                1_200_000,
                DEFAULT_MAX_STEP_UV,
            ),
            Err(Rk806Error::TransportNack)
        );
        assert_eq!(nack.transport.writes.len(), 1);
    }

    #[test]
    fn shared_bus_serializes_concurrent_rail_access() {
        extern crate std;
        use std::{sync::Barrier, thread};
        let in_flight = Arc::new(AtomicBool::new(false));
        let bus = Arc::new(SharedRk806Bus::new());
        let mut mock = MockRk806::new();
        mock.in_flight = Some(in_flight.clone());

        assert_eq!(
            bus.ensure_initialized(
                core::hint::spin_loop,
                || Ok::<_, Rk806Error>(Rk806Controller::new(RK806_I2C_ADDR, mock)),
                || Rk806Error::BusBusy,
            ),
            Ok(true)
        );
        assert_eq!(
            bus.ensure_initialized(
                core::hint::spin_loop,
                || unreachable!("must not re-initialize shared RK806 bus"),
                || Rk806Error::BusBusy,
            ),
            Ok(false)
        );

        let rails = [
            (Rk806Buck::Buck1, 825_000u32),
            (Rk806Buck::Buck2, 800_000u32),
            (Rk806Buck::Buck3, 812_500u32),
            (Rk806Buck::Buck10, 825_000u32),
        ];
        for (buck, uv) in rails {
            bus.with_controller(core::hint::spin_loop, |ctrl| {
                ctrl.set_buck_uv_stepped_verified(buck, uv, 550_000, 1_200_000, DEFAULT_MAX_STEP_UV)
            })
            .unwrap();
        }
        for (buck, uv) in rails {
            let actual = bus
                .with_controller(core::hint::spin_loop, |ctrl| ctrl.read_buck_uv(buck))
                .unwrap();
            assert_eq!(actual, uv);
        }

        // Give each worker its own rail but contend on the same controller.
        let start = Barrier::new(rails.len());
        thread::scope(|scope| {
            for (buck, _) in rails {
                let (bus, start) = (&bus, &start);
                scope.spawn(move || {
                    start.wait();
                    for round in 0..500 {
                        let uv = if round % 2 == 0 { 825_000 } else { 800_000 };
                        bus.with_controller(thread::yield_now, |ctrl| {
                            ctrl.set_buck_uv_stepped_verified(
                                buck,
                                uv,
                                550_000,
                                1_200_000,
                                DEFAULT_MAX_STEP_UV,
                            )
                        })
                        .unwrap();
                        assert_eq!(
                            bus.with_controller(thread::yield_now, |ctrl| ctrl.read_buck_uv(buck)),
                            Ok(uv)
                        );
                    }
                });
            }
        });
        assert!(!in_flight.load(Ordering::SeqCst));

        let _lease = bus.acquire(core::hint::spin_loop).unwrap();
        assert_eq!(
            bus.with_controller(core::hint::spin_loop, |ctrl| ctrl
                .read_buck_uv(Rk806Buck::Buck1)),
            Err(Rk806Error::BusBusy)
        );
    }
}
