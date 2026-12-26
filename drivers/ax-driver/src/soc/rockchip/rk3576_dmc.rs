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

//! RK3576 (Radxa ROCK 4D) DMC (DDR Memory Controller) Stage-A/Stage-B driver.
//!
//! - **Stage A (default, read-only)**: probes `rockchip,rk3576-dmc`, parses
//!   `/dmc-opp-table`, discovers live DDR clock via SCMI `CLOCK_RATE_GET(550)`
//!   and `CLOCK_DESCRIBE_RATES(550)`, issues non-destructive
//!   `ROCKCHIP_SIP_DRAM_FREQ` (`GET_VERSION` / `GET_RATE`, tolerating
//!   `SMC_UNKNOWN`), reads `DCDC_REG10` (`vdd_ddr_s0`) and `DCDC_REG7`
//!   (`vdd_logic_s0`, strictly read-only) via the shared RK806 I2C1 bus, and
//!   samples `ddr-thermal` (TSADC channel 3).
//! - **Stage B (opt-in active scaling)**: gated behind BOTH the explicit
//!   `dmc.scaling=1` bootarg AND BL31 trained-rate intersection (`>= 2` DTB
//!   OPPs matching `CLOCK_DESCRIBE_RATES(550)`) AND `vdd_logic_s0 >= 750 mV`
//!   AND trusted software selectors on both rails. Never writes `DCDC_REG7`.
//!   No user writes before the RK3576 background limits worker runs its first tick.

#![cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]

#[cfg(target_arch = "aarch64")]
use alloc::format;
use alloc::vec::Vec;
#[cfg(target_arch = "aarch64")]
use core::{
    cell::UnsafeCell,
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

use arm_scmi_rs::RateInfo;
#[cfg(target_arch = "aarch64")]
use axklib::time::busy_wait;
#[cfg(target_arch = "aarch64")]
use fdt_edit::Phandle;
#[cfg(target_arch = "aarch64")]
use log::{info, warn};
#[cfg(target_arch = "aarch64")]
use rdrive::probe::{
    OnProbeError,
    fdt::{Fdt, NodeType},
};
use rockchip_soc::rk3576::dmc::{
    AdvertisedRates, DmcError, DmcHardware, DmcScalingMode, Rk3576DmcController,
};
#[cfg(target_arch = "aarch64")]
use rockchip_soc::rk3576::{
    cpufreq_opp::OtpOppInfo,
    dmc::{
        DDR_TSADC_CHANNEL, ROCKCHIP_SIP_DRAM_FREQ, ROCKCHIP_SIP_VERSION, SCMI_CLK_DMC,
        SIP_DRAM_GET_RATE, parse_dmc_opp_table_by_phandle, parse_dmc_scaling_bootarg,
        select_leakage_grade,
    },
};

use super::rk806_i2c::{BuckStatus, Rk806Buck, Rk806Error};
#[cfg(target_arch = "aarch64")]
use crate::register::ProbeFdt;
pub use crate::soc::{DmcControlError, DmcFirmwareRate, DmcSnapshot};
#[cfg(target_arch = "aarch64")]
use crate::soc::{
    rockchip::{
        otp,
        rk806_i2c::{self, DEFAULT_MAX_STEP_UV, Rk806RailHandle},
        thermal,
    },
    scmi,
};

fn rails_trusted(ddr: BuckStatus, logic: BuckStatus) -> bool {
    ddr.active_uv(Rk806Buck::Buck10).is_ok() && logic.active_uv(Rk806Buck::Buck7).is_ok()
}

fn voltage_error(err: Rk806Error) -> DmcError {
    match err {
        Rk806Error::RailDvsControlled(_) => DmcError::ExternalDvs,
        Rk806Error::RailDisabled(_) => DmcError::RailDisabled,
        _ => DmcError::VoltageReadFailed,
    }
}

fn rail_source(err: Option<DmcError>) -> &'static str {
    match err {
        None => "on_vsel",
        Some(DmcError::ExternalDvs) => "external_dvs",
        Some(DmcError::RailDisabled) => "disabled",
        Some(_) => "unavailable",
    }
}

#[cfg(target_arch = "aarch64")]
crate::model_register!(
    name: "RK3576 DMC",
    level: ProbeLevel::PostKernel,
    priority: ProbePriority::DEFAULT,
    probe_kinds: &[ProbeKind::Fdt {
        compatibles: &["rockchip,rk3576-dmc"],
        on_probe: probe_dmc,
    }],
);

/// Convert `arm-scmi-rs` `RateInfo` list into `rockchip-soc` `AdvertisedRates`.
pub(crate) fn convert_scmi_rates(rates: &[RateInfo]) -> Vec<AdvertisedRates> {
    let mut discrete = Vec::new();
    let mut out = Vec::new();
    for entry in rates {
        match *entry {
            RateInfo::Discrete(hz) => discrete.push(hz),
            RateInfo::Range { min, max, step } => out.push(AdvertisedRates::Range {
                min_hz: min,
                max_hz: max,
                step_hz: step,
            }),
        }
    }
    if !discrete.is_empty() {
        out.push(AdvertisedRates::Discrete(discrete));
    }
    out
}

/// Plausible RK3576 DDR clock range (`100 MHz ..= 4.0 GHz`).
///
/// Strictly rejects all negative 32-bit SMCCC error codes (`0xffff_0000..=0xffff_ffff`,
/// such as `-1` `SMC_UNKNOWN`, `-2` `SIP_RET_INVALID_PARAMS`, `-3`, `-4`) while
/// accepting all real RK3576 LPDDR4/5 OPPs including `2_736_000_000` Hz.
const MIN_PLAUSIBLE_DDR_HZ: u64 = 100_000_000;
const MAX_PLAUSIBLE_DDR_HZ: u64 = 4_000_000_000;

/// Decode a universally read-only `ROCKCHIP_SIP_VERSION (0x8200_0001)` SMCCC reply.
///
/// Rejects `SMC_UNKNOWN`, non-zero status codes, and negative 32-bit error values
/// (`>= 0x8000_0000`). Packs `(major, minor)` into `(major << 16) | minor` when
/// standard `(status=0, major, minor)` registers are returned.
pub(crate) fn decode_sip_version(res: [u32; 8]) -> Option<u32> {
    if res[0] != 0 || res[1] >= 0x8000_0000 || res[2] >= 0x8000_0000 {
        return None;
    }
    if res[1] <= 0xffff && res[2] <= 0xffff && (res[1] != 0 || res[2] != 0) {
        Some((res[1] << 16) | res[2])
    } else if res[1] != 0 {
        Some(res[1])
    } else {
        None
    }
}

/// Decode a read-only `ROCKCHIP_SIP_DRAM_FREQ` `SIP_DRAM_GET_RATE (0x05)` SMCCC reply.
///
/// Accepts rates strictly within `100 MHz ..= 4.0 GHz` and rejects all negative
/// SMCCC error codes (`-1`, `-2`, `-3`, `-4`, etc.) in both `res[0]` and `res[1]`.
pub(crate) fn decode_sip_dram_rate(res: [u32; 8]) -> Option<u64> {
    let plausible = |v: u32| -> Option<u64> {
        let hz = u64::from(v);
        (MIN_PLAUSIBLE_DDR_HZ..=MAX_PLAUSIBLE_DDR_HZ)
            .contains(&hz)
            .then_some(hz)
    };
    if res[0] == 0 {
        plausible(res[1])
    } else {
        plausible(res[0])
    }
}

fn map_dmc_error(err: DmcError) -> DmcControlError {
    match err {
        DmcError::ReadOnlyMode => DmcControlError::ReadOnly,
        DmcError::OppUnavailable => DmcControlError::InvalidFrequency,
        _ => DmcControlError::HardwareFailure,
    }
}

fn to_public_snapshot(
    snap: rockchip_soc::rk3576::dmc::DmcSnapshot,
    firmware_rates: Option<Vec<DmcFirmwareRate>>,
) -> DmcSnapshot {
    DmcSnapshot {
        cur_freq_hz: snap.cur_freq_hz,
        cur_freq_valid: snap.cur_freq_valid,
        requested_hz: snap.requested_hz,
        dtb_frequencies_hz: snap.dtb_frequencies_hz,
        intersected_frequencies_hz: snap.intersected_frequencies_hz,
        firmware_rates,
        available_frequencies_hz: snap.available_frequencies_hz,
        min_freq_hz: snap.min_freq_hz,
        max_freq_hz: snap.max_freq_hz,
        vdd_ddr_uv: snap.vdd_ddr_uv,
        vdd_logic_uv: snap.vdd_logic_uv,
        ddr_source: rail_source(snap.ddr_error),
        logic_source: rail_source(snap.logic_error),
        temp_mc: snap.temp_mc,
        scaling_mode: snap.mode.as_str(),
        governor: snap.mode.governor_str(),
        sip_version: snap.sip_version,
        faulted: snap.faulted,
    }
}

fn is_rk3576_root_compatible(compat: &str) -> bool {
    matches!(compat, "rockchip,rk3576" | "radxa,rock-4d")
}

/// Generic DMC runtime container for host unit tests and AArch64 hardware.
pub(crate) struct DmcRuntime<H: DmcHardware> {
    ctrl: Rk3576DmcController,
    hw: H,
    // A DMC-only build, missing CPU driver or failed governor startup must
    // never expose active scaling without periodic thermal supervision.
    supervised: bool,
    firmware_rates: Option<Vec<DmcFirmwareRate>>,
}

impl<H: DmcHardware> DmcRuntime<H> {
    pub(crate) fn new(ctrl: Rk3576DmcController, hw: H, rates: Option<&[RateInfo]>) -> Self {
        let firmware_rates = rates.map(|rates| {
            rates
                .iter()
                .map(|rate| match *rate {
                    RateInfo::Discrete(hz) => DmcFirmwareRate::Discrete(hz),
                    RateInfo::Range { min, max, step } => DmcFirmwareRate::Range { min, max, step },
                })
                .collect()
        });
        Self {
            ctrl,
            hw,
            supervised: false,
            firmware_rates,
        }
    }

    pub(crate) fn snapshot(&mut self, temp_mc: Option<i32>) -> DmcSnapshot {
        let mut snap = self.ctrl.snapshot(&mut self.hw, temp_mc);
        if !self.supervised {
            snap.mode = DmcScalingMode::ReadOnlyStageA;
        }
        to_public_snapshot(snap, self.firmware_rates.clone())
    }

    #[cfg(any(test, feature = "rk3576-cpufreq"))]
    fn thermal_tick(&mut self, temp_mc: Option<i32>) -> Result<(), DmcError> {
        self.ctrl.thermal_tick(temp_mc, &mut self.hw)?;
        self.supervised = self.ctrl.mode() == DmcScalingMode::ActiveStageB;
        Ok(())
    }

    pub(crate) fn set_frequency(
        &mut self,
        hz: u64,
        temp_mc: Option<i32>,
    ) -> Result<(), DmcControlError> {
        if !self.supervised {
            return Err(DmcControlError::ReadOnly);
        }
        self.ctrl
            .set_frequency(hz, temp_mc, &mut self.hw)
            .map_err(map_dmc_error)
    }
}

#[cfg(target_arch = "aarch64")]
struct Rk3576DmcHw {
    scmi_phandle: Phandle,
    clock_id: u32,
    ddr_rail: Rk806RailHandle,
    logic_rail: Rk806RailHandle,
    max_ddr_uv: u32,
}

#[cfg(target_arch = "aarch64")]
impl DmcHardware for Rk3576DmcHw {
    fn get_rate_hz(&mut self) -> Result<u64, DmcError> {
        scmi::clock_rate(self.scmi_phandle, self.clock_id).ok_or(DmcError::ClockReadFailed)
    }

    fn set_rate_hz(&mut self, hz: u64) -> Result<(), DmcError> {
        scmi::set_clock_rate_checked(self.scmi_phandle, self.clock_id, hz)
            .map_err(|_| DmcError::ClockWriteFailed)
    }

    fn get_ddr_uv(&mut self) -> Result<u32, DmcError> {
        self.ddr_rail.read_uv_readonly().map_err(voltage_error)
    }

    fn set_ddr_uv(&mut self, uv: u32) -> Result<u32, DmcError> {
        self.ddr_rail
            .set_uv_stepped_verified(uv, self.max_ddr_uv, DEFAULT_MAX_STEP_UV)
            .map(|res| res.actual_uv)
            .map_err(|_| DmcError::VoltageWriteFailed)
    }

    fn get_logic_uv(&mut self) -> Result<u32, DmcError> {
        self.logic_rail.read_uv_readonly().map_err(voltage_error)
    }
}

/// Non-preempt-disabling atomic serializer for DMC hardware access so slow
/// RK806 I2C / SCMI calls never mask IRQs or stall preemption.
#[cfg(target_arch = "aarch64")]
struct DmcGlobalSlot {
    locked: AtomicBool,
    present: AtomicBool,
    inner: UnsafeCell<Option<DmcRuntime<Rk3576DmcHw>>>,
}

#[cfg(target_arch = "aarch64")]
unsafe impl Sync for DmcGlobalSlot {}

#[cfg(target_arch = "aarch64")]
static DMC_SLOT: DmcGlobalSlot = DmcGlobalSlot {
    locked: AtomicBool::new(false),
    present: AtomicBool::new(false),
    inner: UnsafeCell::new(None),
};

#[cfg(target_arch = "aarch64")]
struct DmcLease;

#[cfg(target_arch = "aarch64")]
impl Drop for DmcLease {
    fn drop(&mut self) {
        DMC_SLOT.locked.store(false, Ordering::Release);
    }
}

#[cfg(target_arch = "aarch64")]
impl DmcGlobalSlot {
    fn acquire(&self) -> Option<DmcLease> {
        for _ in 0..20_000 {
            if self
                .locked
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                return Some(DmcLease);
            }
            busy_wait(Duration::from_micros(10));
        }
        None
    }

    fn install(&self, runtime: DmcRuntime<Rk3576DmcHw>) -> bool {
        let Some(_lease) = self.acquire() else {
            return false;
        };
        // SAFETY: `_lease` owns exclusive access to `self.inner`.
        unsafe {
            *self.inner.get() = Some(runtime);
        }
        self.present.store(true, Ordering::Release);
        true
    }

    fn with_mut<R>(&self, f: impl FnOnce(&mut DmcRuntime<Rk3576DmcHw>) -> R) -> Option<R> {
        if !self.present.load(Ordering::Acquire) {
            return None;
        }
        let _lease = self.acquire()?;
        // SAFETY: `_lease` owns exclusive access to `self.inner`.
        let slot = unsafe { &mut *self.inner.get() };
        slot.as_mut().map(f)
    }
}

#[cfg(target_arch = "aarch64")]
static DMC_CLAIMED: AtomicBool = AtomicBool::new(false);

#[cfg(target_arch = "aarch64")]
fn query_sip_version() -> [u32; 8] {
    smccc::smc32(ROCKCHIP_SIP_VERSION, [0; 7])
}

#[cfg(target_arch = "aarch64")]
fn query_sip_dram_rate() -> [u32; 8] {
    smccc::smc32(
        ROCKCHIP_SIP_DRAM_FREQ,
        [0, 0, SIP_DRAM_GET_RATE, 0, 0, 0, 0],
    )
}

#[cfg(target_arch = "aarch64")]
fn property_u32(node: NodeType<'_>, name: &str) -> Result<u32, OnProbeError> {
    node.as_node()
        .get_property(name)
        .and_then(|prop| prop.get_u32())
        .ok_or_else(|| OnProbeError::other(format!("{} missing {name}", node.name())))
}

#[cfg(target_arch = "aarch64")]
fn chosen_bootargs(fdt: &Fdt) -> Option<&str> {
    fdt.get_by_path("/chosen")
        .and_then(|node| node.as_node().get_property("bootargs"))
        .and_then(|prop| core::str::from_utf8(&prop.data).ok())
        .map(|s| s.trim_end_matches('\0'))
}

#[cfg(target_arch = "aarch64")]
fn probe_dmc(probe: ProbeFdt<'_>) -> Result<(), OnProbeError> {
    let (info, _plat_dev) = probe.into_parts();
    let Some(fdt) = rdrive::fdt_ref() else {
        return Ok(());
    };
    if !fdt
        .get_by_path("/")
        .is_some_and(|root| root.as_node().compatibles().any(is_rk3576_root_compatible))
    {
        return Ok(());
    }
    if DMC_CLAIMED.swap(true, Ordering::AcqRel) {
        return Ok(());
    }

    let result = (|| -> Result<(), OnProbeError> {
        let node = info.node;
        let clock = node
            .clocks()
            .into_iter()
            .next()
            .ok_or_else(|| OnProbeError::other("rk3576-dmc missing SCMI clock"))?;
        let clock_id = clock
            .specifier
            .first()
            .copied()
            .ok_or_else(|| OnProbeError::other("rk3576-dmc missing SCMI clock ID"))?;
        if clock_id != SCMI_CLK_DMC {
            return Err(OnProbeError::other(format!(
                "rk3576-dmc unexpected SCMI clock ID {clock_id:#x}"
            )));
        }

        let table_phandle = Phandle::from(property_u32(node, "operating-points-v2")?);
        let center_phandle = Phandle::from(property_u32(node, "center-supply")?);
        let mem_phandle = Phandle::from(property_u32(node, "mem-supply")?);
        let center_node = fdt
            .get_by_phandle(center_phandle)
            .ok_or_else(|| OnProbeError::other("rk3576-dmc missing center-supply node"))?;
        let mem_node = fdt
            .get_by_phandle(mem_phandle)
            .ok_or_else(|| OnProbeError::other("rk3576-dmc missing mem-supply node"))?;

        let ddr_rail = rk806_i2c::init_from_fdt_rail(fdt, center_node)?;
        if ddr_rail.buck() != Rk806Buck::Buck10 {
            return Err(OnProbeError::other(format!(
                "rk3576-dmc expected DCDC_REG10 center-supply, got {}",
                ddr_rail.buck().dt_name()
            )));
        }
        let logic_rail = rk806_i2c::init_from_fdt_rail(fdt, mem_node)?;
        if logic_rail.buck() != Rk806Buck::Buck7 {
            return Err(OnProbeError::other(format!(
                "rk3576-dmc expected DCDC_REG7 mem-supply, got {}",
                logic_rail.buck().dt_name()
            )));
        }

        // Read optional OTP calibration; if OTP fails, stay safely in Stage A.
        let mut otp_verified = true;
        let (grade, otp_info) = if let Some(table_node) = fdt.get_by_phandle(table_phandle) {
            let grade = match otp::read_named_cell::<1>(fdt, table_node, "leakage") {
                Ok([leakage]) => {
                    let sel_cells: Vec<u32> = table_node
                        .as_node()
                        .get_property("rockchip,leakage-voltage-sel")
                        .map(|p| p.get_u32_iter().collect())
                        .unwrap_or_default();
                    select_leakage_grade(&sel_cells, leakage)
                }
                Err(err) => {
                    warn!("rk3576-dmc: OTP leakage read failed ({err}); retaining L0 grade");
                    otp_verified = false;
                    0
                }
            };
            let info = match otp::read_named_cell::<6>(fdt, table_node, "opp-info") {
                Ok(raw) => match OtpOppInfo::from_cell(&raw) {
                    Ok(parsed) => parsed,
                    Err(err) => {
                        warn!("rk3576-dmc: invalid OTP opp-info ({err:?}); clamping to Stage A");
                        otp_verified = false;
                        OtpOppInfo::default()
                    }
                },
                Err(err) => {
                    warn!("rk3576-dmc: OTP opp-info read failed ({err}); clamping to Stage A");
                    otp_verified = false;
                    OtpOppInfo::default()
                }
            };
            (grade, info)
        } else {
            return Err(OnProbeError::other("rk3576-dmc OPP table phandle missing"));
        };

        let table = parse_dmc_opp_table_by_phandle(
            fdt,
            table_phandle,
            ddr_rail.min_uv(),
            ddr_rail.max_uv(),
            logic_rail.min_uv(),
            logic_rail.max_uv(),
            grade,
            otp_info,
        )
        .map_err(|err| OnProbeError::other(format!("rk3576-dmc OPP parse failed: {err:?}")))?;

        let boot_hz = scmi::clock_rate(clock.phandle, clock_id)
            .ok_or_else(|| OnProbeError::other("rk3576-dmc SCMI CLOCK_RATE_GET(550) failed"))?;
        let firmware_rates = scmi::describe_clock_rates(clock.phandle, clock_id)
            .inspect_err(|err| {
                warn!("rk3576-dmc: SCMI CLOCK_DESCRIBE_RATES(550) unavailable: {err:?}")
            })
            .ok();
        let advertised = convert_scmi_rates(firmware_rates.as_deref().unwrap_or_default());

        // Strictly read-only Rockchip SIP discovery (universally read-only 0x8200_0001
        // version and 0x8200_0008/0x05 GET_RATE; avoids ambiguous 0x08 subcommand).
        let sip_version = decode_sip_version(query_sip_version());
        let sip_rate = decode_sip_dram_rate(query_sip_dram_rate());

        let ddr_status = ddr_rail.read_status().map_err(|err| {
            OnProbeError::other(format!("rk3576-dmc DCDC_REG10 read failed: {err:?}"))
        })?;
        let logic_status = logic_rail.read_status().map_err(|err| {
            OnProbeError::other(format!("rk3576-dmc DCDC_REG7 read failed: {err:?}"))
        })?;

        let bootarg_enabled = parse_dmc_scaling_bootarg(chosen_bootargs(fdt));
        let scaling_requested = bootarg_enabled && otp_verified;
        let max_ddr_uv = table
            .opps
            .iter()
            .map(|o| o.center_max_uv)
            .max()
            .unwrap_or(ddr_rail.max_uv())
            .min(ddr_rail.max_uv());

        let ctrl = Rk3576DmcController::new(
            table,
            &advertised,
            scaling_requested,
            rails_trusted(ddr_status, logic_status),
            boot_hz,
            ddr_status.uv,
            logic_status.uv,
            sip_version,
        );
        let mode = ctrl.mode();
        let hw = Rk3576DmcHw {
            scmi_phandle: clock.phandle,
            clock_id,
            ddr_rail,
            logic_rail,
            max_ddr_uv,
        };
        if !DMC_SLOT.install(DmcRuntime::new(ctrl, hw, firmware_rates.as_deref())) {
            return Err(OnProbeError::other("rk3576-dmc failed to publish state"));
        }
        info!(
            "rk3576-dmc: initialized eligible_mode={} scmi_rate={boot_hz} Hz \
             sip_ver={sip_version:?} sip_rate={sip_rate:?} ddr_active_uv={:?} logic_active_uv={:?}",
            mode.as_str(),
            ddr_status.active_uv(Rk806Buck::Buck10),
            logic_status.active_uv(Rk806Buck::Buck7)
        );
        Ok(())
    })();

    if let Err(error) = result {
        warn!("rk3576-dmc: probe failed (fail-closed): {error}");
    }
    Ok(())
}

/// True once the RK3576 DMC driver has completed Stage-A boot discovery.
#[cfg(target_arch = "aarch64")]
pub fn is_present() -> bool {
    DMC_SLOT.present.load(Ordering::Acquire)
}

#[cfg(not(target_arch = "aarch64"))]
pub fn is_present() -> bool {
    false
}

/// Called only from the host worker's periodic limits pass. No sysfs access
/// or successful CPU transition is required. Keep failures local to DMC.
#[cfg(all(target_arch = "aarch64", feature = "rk3576-cpufreq"))]
pub(crate) fn poll_thermal_limits() {
    DMC_SLOT.with_mut(|rt| {
        if rt.ctrl.mode() != DmcScalingMode::ActiveStageB || rt.ctrl.is_faulted() {
            return;
        }
        let temp_mc = thermal::temperature_mc(DDR_TSADC_CHANNEL).ok();
        if let Err(err) = rt.thermal_tick(temp_mc) {
            warn!("rk3576-dmc: thermal supervision failed: {err:?}");
        }
    });
}

/// Read a fresh DMC telemetry snapshot (live clock, rails, and `ddr-thermal`).
#[cfg(target_arch = "aarch64")]
pub fn snapshot() -> Option<DmcSnapshot> {
    let temp_mc = thermal::temperature_mc(DDR_TSADC_CHANNEL).ok();
    DMC_SLOT.with_mut(|rt| rt.snapshot(temp_mc))
}

#[cfg(not(target_arch = "aarch64"))]
pub fn snapshot() -> Option<DmcSnapshot> {
    None
}

/// Request a Stage-B DDR frequency change (returns `Err(ReadOnly)` in Stage A).
#[cfg(target_arch = "aarch64")]
pub fn set_frequency(hz: u64) -> Result<(), DmcControlError> {
    let temp_mc = thermal::temperature_mc(DDR_TSADC_CHANNEL).ok();
    DMC_SLOT
        .with_mut(|rt| rt.set_frequency(hz, temp_mc))
        .unwrap_or(Err(DmcControlError::Unavailable))
}

#[cfg(not(target_arch = "aarch64"))]
pub fn set_frequency(_hz: u64) -> Result<(), DmcControlError> {
    Err(DmcControlError::Unavailable)
}

#[cfg(test)]
mod tests {
    use fdt_edit::Fdt;
    use rockchip_soc::rk3576::{cpufreq_opp::OtpOppInfo, dmc::parse_dmc_opp_table};

    use super::*;

    const ROCK4D_DTB: &[u8] =
        include_bytes!("../../../../../os/StarryOS/configs/board/rock-4d.dtb");

    struct MockDmcHw {
        hz: u64,
        ddr_uv: u32,
        logic_uv: u32,
    }

    impl DmcHardware for MockDmcHw {
        fn get_rate_hz(&mut self) -> Result<u64, DmcError> {
            Ok(self.hz)
        }
        fn set_rate_hz(&mut self, hz: u64) -> Result<(), DmcError> {
            self.hz = hz;
            Ok(())
        }
        fn get_ddr_uv(&mut self) -> Result<u32, DmcError> {
            Ok(self.ddr_uv)
        }
        fn set_ddr_uv(&mut self, uv: u32) -> Result<u32, DmcError> {
            self.ddr_uv = uv;
            Ok(uv)
        }
        fn get_logic_uv(&mut self) -> Result<u32, DmcError> {
            Ok(self.logic_uv)
        }
    }

    #[test]
    fn decodes_scmi_rates_and_non_destructive_sip_replies() {
        let converted = convert_scmi_rates(&[
            RateInfo::Discrete(528_000_000),
            RateInfo::Discrete(1_560_000_000),
            RateInfo::Range {
                min: 528_000_000,
                max: 2_736_000_000,
                step: 12_000_000,
            },
        ]);
        assert_eq!(converted.len(), 2);

        // Universally read-only ROCKCHIP_SIP_VERSION (major=1, minor=2 -> 0x0001_0002).
        assert_eq!(
            decode_sip_version([0, 1, 2, 0, 0, 0, 0, 0]),
            Some(0x0001_0002)
        );
        // Reject SMC_UNKNOWN (-1) and negative SMCCC error codes (-1..-4) in res[0]/res[1].
        for err_code in [-1i32 as u32, -2i32 as u32, -3i32 as u32, -4i32 as u32] {
            assert_eq!(decode_sip_version([err_code, 1, 2, 0, 0, 0, 0, 0]), None);
            assert_eq!(decode_sip_version([0, err_code, 0, 0, 0, 0, 0, 0]), None);
            assert_eq!(decode_sip_dram_rate([err_code, 0, 0, 0, 0, 0, 0, 0]), None);
            assert_eq!(decode_sip_dram_rate([0, err_code, 0, 0, 0, 0, 0, 0]), None);
        }
        // Real RK3576 DDR rates including 2736 MHz decode cleanly.
        assert_eq!(
            decode_sip_dram_rate([0, 1_560_000_000, 0, 0, 0, 0, 0, 0]),
            Some(1_560_000_000)
        );
        assert_eq!(
            decode_sip_dram_rate([0, 2_736_000_000, 0, 0, 0, 0, 0, 0]),
            Some(2_736_000_000)
        );
        assert_eq!(
            decode_sip_dram_rate([2_736_000_000, 0, 0, 0, 0, 0, 0, 0]),
            Some(2_736_000_000)
        );
    }

    #[test]
    fn external_dvs_blocks_stage_b_despite_sufficient_on_vsel() {
        let sw = BuckStatus {
            enabled: true,
            dvs_controlled: false,
            selector: 40,
            uv: 750_000,
        };
        let dvs = BuckStatus {
            dvs_controlled: true,
            ..sw
        };
        assert!(rails_trusted(sw, sw));
        assert!(!rails_trusted(dvs, sw));
        let fdt = Fdt::from_bytes(ROCK4D_DTB).unwrap();
        let table = parse_dmc_opp_table(
            &fdt,
            fdt.get_by_path("/dmc-opp-table").unwrap().as_node(),
            550_000,
            1_200_000,
            550_000,
            800_000,
            0,
            OtpOppInfo::default(),
        )
        .unwrap();
        let rates = [AdvertisedRates::Discrete(alloc::vec![
            528_000_000,
            1_560_000_000,
            2_736_000_000
        ])];
        let mut ctrl = Rk3576DmcController::new(
            table,
            &rates,
            true,
            rails_trusted(sw, dvs),
            1_560_000_000,
            sw.uv,
            dvs.uv,
            None,
        );
        let mut hw = MockDmcHw {
            hz: 1_560_000_000,
            ddr_uv: sw.uv,
            logic_uv: dvs.uv,
        };
        assert_eq!(
            ctrl.set_frequency(2_736_000_000, Some(40_000), &mut hw),
            Err(DmcError::ReadOnlyMode)
        );
        assert_eq!((hw.hz, hw.ddr_uv), (1_560_000_000, 750_000));
        assert_eq!(
            rail_source(Some(voltage_error(
                dvs.active_uv(Rk806Buck::Buck7).unwrap_err()
            ))),
            "external_dvs"
        );
    }

    #[test]
    fn runtime_enforces_stage_a_readonly_and_stage_b_transitions() {
        let fdt = Fdt::from_bytes(ROCK4D_DTB).unwrap();
        let table = parse_dmc_opp_table(
            &fdt,
            fdt.get_by_path("/dmc-opp-table").unwrap().as_node(),
            550_000,
            1_200_000,
            550_000,
            800_000,
            0,
            OtpOppInfo::default(),
        )
        .unwrap();
        let rates = [
            RateInfo::Discrete(528_000_000),
            RateInfo::Discrete(1_560_000_000),
            RateInfo::Discrete(2_736_000_000),
        ];
        let adv = convert_scmi_rates(&rates);

        // Stage A (default)
        let mut rt_a = DmcRuntime::new(
            Rk3576DmcController::new(
                table.clone(),
                &adv,
                false,
                true,
                1_560_000_000,
                750_000,
                750_000,
                Some(0x102),
            ),
            MockDmcHw {
                hz: 1_560_000_000,
                ddr_uv: 750_000,
                logic_uv: 750_000,
            },
            Some(&rates),
        );
        rt_a.thermal_tick(Some(86_000)).unwrap();
        assert_eq!(rt_a.hw.hz, 1_560_000_000);
        let snap = rt_a.snapshot(Some(42_000));
        assert_eq!(snap.scaling_mode, "read-only");
        assert_eq!(snap.governor, "readonly");
        assert_eq!(snap.cur_freq_hz, 1_560_000_000);
        assert_eq!(snap.temp_mc, Some(42_000));
        assert_eq!(
            snap.firmware_rates,
            Some(alloc::vec![
                DmcFirmwareRate::Discrete(528_000_000),
                DmcFirmwareRate::Discrete(1_560_000_000),
                DmcFirmwareRate::Discrete(2_736_000_000),
            ])
        );
        assert_eq!(snap.dtb_frequencies_hz.len(), 4);
        assert_eq!(
            snap.intersected_frequencies_hz,
            snap.available_frequencies_hz
        );
        assert_eq!(snap.intersected_frequencies_hz.len(), 3);
        assert_eq!(snap.requested_hz, None);
        assert_eq!(
            rt_a.set_frequency(2_736_000_000, Some(42_000)),
            Err(DmcControlError::ReadOnly)
        );

        // Stage B (explicit bootarg + trained rates)
        let mut rt_b = DmcRuntime::new(
            Rk3576DmcController::new(
                table,
                &adv,
                true,
                true,
                1_560_000_000,
                750_000,
                750_000,
                Some(0x102),
            ),
            MockDmcHw {
                hz: 1_560_000_000,
                ddr_uv: 750_000,
                logic_uv: 750_000,
            },
            Some(&rates),
        );
        assert_eq!(rt_b.snapshot(Some(42_000)).scaling_mode, "read-only");
        assert_eq!(
            rt_b.set_frequency(2_736_000_000, Some(42_000)),
            Err(DmcControlError::ReadOnly)
        );
        rt_b.thermal_tick(Some(42_000)).unwrap();
        rt_b.set_frequency(2_736_000_000, Some(42_000)).unwrap();
        let snap_b = rt_b.snapshot(Some(42_000));
        assert_eq!(snap_b.scaling_mode, "active");
        assert_eq!(snap_b.governor, "userspace");
        assert_eq!(snap_b.cur_freq_hz, 2_736_000_000);
        assert_eq!(snap_b.vdd_ddr_uv, 825_000);
        // Reading a hot snapshot never controls the hardware.
        let hot = rt_b.snapshot(Some(86_000));
        assert_eq!(
            (hot.cur_freq_hz, rt_b.hw.hz),
            (2_736_000_000, 2_736_000_000)
        );
        rt_b.thermal_tick(Some(86_000)).unwrap();
        assert_eq!(rt_b.hw.hz, 528_000_000);
        let cooled = rt_b.snapshot(Some(86_000));
        assert_eq!(cooled.requested_hz, Some(2_736_000_000));
        assert_eq!(cooled.available_frequencies_hz, alloc::vec![528_000_000]);
        assert_eq!(cooled.intersected_frequencies_hz.len(), 3);
        assert_eq!(
            rt_b.set_frequency(1_068_000_000, Some(42_000)),
            Err(DmcControlError::InvalidFrequency)
        );
    }
}
