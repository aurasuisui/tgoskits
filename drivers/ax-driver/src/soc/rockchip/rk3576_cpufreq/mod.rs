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

//! RK3576 (Radxa ROCK 4D) dual-cluster Cortex-A53/A72 CPUFreq driver.
//!
//! Operates in Tier-1 fixed boot read-margin mode (`rm = 2`, `[800 mV, 850 mV]`,
//! A53 `408..=1608 MHz`, A72 `408..=1800 MHz`) using:
//! - ARM SCMI clock protocol (`0x0a` little, `0x0b` big)
//! - Shared RK806 I2C1 PMIC (`DCDC_REG3` little, `DCDC_REG1` big)
//! - Shared RK3576 OTP calibration (`specification_serial_number`, `cpul/cpub-opp-info`)
//! - RK3576 TSADC thermal monitor (`bigcore-thermal` ch 1, `little-core-thermal` ch 2)
//!
//! Tier-2 (`rm = 1` / `rm = 3`, up to `2016 / 2208 MHz`) remains admission-gated
//! off until RK3576 `bigcore_grf` / `litcore_grf` / `cci_grf` SRAM read-margin
//! register offsets are hardware-verified on a live board.

#![cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]

mod margin;
mod rdif;
mod transition;

#[cfg(target_arch = "aarch64")]
use alloc::format;
use alloc::vec::Vec;
#[cfg(target_arch = "aarch64")]
use core::{
    cell::UnsafeCell,
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

#[cfg(target_arch = "aarch64")]
use axklib::time::busy_wait;
#[cfg(target_arch = "aarch64")]
use fdt_edit::Phandle;
#[cfg(target_arch = "aarch64")]
use log::{info, warn};
use rdif_cpufreq::{FrequencyError, FrequencyLimits, OperatingPoint};
#[cfg(target_arch = "aarch64")]
use rdrive::probe::{
    OnProbeError,
    fdt::{Fdt, NodeType},
};
#[cfg(any(target_arch = "aarch64", test))]
use rockchip_soc::rk3576::cpufreq::ClusterRuntime;
#[cfg(target_arch = "aarch64")]
use rockchip_soc::rk3576::cpufreq_opp::{
    HardwareSelection, OppAdmissionTier, OtpOppInfo, parse_cluster_opp_table_by_phandle,
};
use rockchip_soc::rk3576::{
    cpufreq::{HardwarePoint, Rk3576CpuFreqCoordinator, TransitionBackend},
    cpufreq_opp::{
        ClusterOppTable, CpuCluster, CpuOpp, TIER1_BOOT_READ_MARGIN, TIER1_MAX_UV,
        select_read_margin,
    },
};

#[cfg(target_arch = "aarch64")]
use self::transition::Rk3576ClusterHw;
#[cfg(target_arch = "aarch64")]
use crate::register::ProbeFdt;
#[cfg(target_arch = "aarch64")]
use crate::soc::{
    rockchip::{otp, rk806_i2c, thermal},
    scmi,
};

#[cfg(target_arch = "aarch64")]
crate::model_register!(
    name: "RK3576 CPUFreq",
    level: ProbeLevel::PostKernel,
    priority: ProbePriority::DEFAULT,
    probe_kinds: &[ProbeKind::Fdt {
        compatibles: &["arm,cortex-a53", "arm,cortex-a72"],
        on_probe: probe_cpu,
    }],
);

/// Generic runtime container separating policy/hardware logic from global state
/// so full driver orchestration can be unit-tested on host without MMIO.
pub(super) struct DriverCore<L: TransitionBackend, B: TransitionBackend> {
    coord: Rk3576CpuFreqCoordinator,
    little_hw: L,
    big_hw: B,
}

impl<L: TransitionBackend, B: TransitionBackend> DriverCore<L, B> {
    pub(super) fn new(coord: Rk3576CpuFreqCoordinator, little_hw: L, big_hw: B) -> Self {
        Self {
            coord,
            little_hw,
            big_hw,
        }
    }

    pub(super) fn available_opps(&self, cluster: CpuCluster) -> Vec<CpuOpp> {
        self.coord.available_opps(cluster)
    }

    pub(super) fn all_opps(&self, cluster: CpuCluster) -> Vec<CpuOpp> {
        self.coord.all_opps(cluster)
    }

    pub(super) fn current_opp(&self, cluster: CpuCluster) -> OperatingPoint {
        let cur = self.coord.cluster(cluster).current;
        OperatingPoint {
            frequency_hz: cur.frequency_hz,
            voltage_uv: Some(cur.voltage_uv),
        }
    }

    pub(super) fn limits(&self, cluster: CpuCluster) -> FrequencyLimits {
        let lim = self.coord.limits(cluster);
        FrequencyLimits {
            min_hz: lim.min_hz,
            max_hz: lim.max_hz,
        }
    }

    pub(super) fn set_frequency(
        &mut self,
        cluster: CpuCluster,
        frequency_hz: u64,
    ) -> Result<(), FrequencyError> {
        self.coord
            .set_frequency(cluster, frequency_hz, &mut self.little_hw, &mut self.big_hw)
            .map_err(rdif::map_transition_error)
    }

    pub(super) fn refresh_limits(
        &mut self,
        little_temp_mc: Option<i32>,
        big_temp_mc: Option<i32>,
    ) -> Result<(), FrequencyError> {
        self.coord
            .refresh_limits(
                little_temp_mc,
                big_temp_mc,
                &mut self.little_hw,
                &mut self.big_hw,
            )
            .map_err(rdif::map_transition_error)
    }
}

#[cfg(target_arch = "aarch64")]
static BOOTSTRAP_CLAIMED: AtomicBool = AtomicBool::new(false);

/// Non-preempt-disabling atomic serializer for RK3576 CPUFreq hardware access
/// so slow RK806 I2C / SCMI transitions never mask IRQs or stall preemption.
#[cfg(target_arch = "aarch64")]
struct CpuFreqGlobalSlot {
    locked: AtomicBool,
    ready: AtomicBool,
    inner: UnsafeCell<Option<DriverCore<Rk3576ClusterHw, Rk3576ClusterHw>>>,
}

#[cfg(target_arch = "aarch64")]
// SAFETY: Only the lease holder accesses the owned driver and hardware handles.
// Each successful acquire synchronizes with the preceding guard release.
unsafe impl Sync for CpuFreqGlobalSlot {}

#[cfg(target_arch = "aarch64")]
struct CpuFreqLease<'a>(&'a AtomicBool);

#[cfg(target_arch = "aarch64")]
impl Drop for CpuFreqLease<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

#[cfg(target_arch = "aarch64")]
impl CpuFreqGlobalSlot {
    fn acquire(&self) -> Result<CpuFreqLease<'_>, FrequencyError> {
        for _ in 0..20_000 {
            if self
                .locked
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                return Ok(CpuFreqLease(&self.locked));
            }
            busy_wait(Duration::from_micros(10));
        }
        Err(FrequencyError::HardwareFailure)
    }

    fn install(&self, core: DriverCore<Rk3576ClusterHw, Rk3576ClusterHw>) -> bool {
        let Ok(_lease) = self.acquire() else {
            return false;
        };
        // SAFETY: `_lease` holds exclusive access to `self.inner`.
        unsafe {
            *self.inner.get() = Some(core);
        }
        self.ready.store(true, Ordering::Release);
        true
    }

    fn with_ref<R>(
        &self,
        f: impl FnOnce(&DriverCore<Rk3576ClusterHw, Rk3576ClusterHw>) -> R,
    ) -> Result<R, FrequencyError> {
        if !self.ready.load(Ordering::Acquire) {
            return Err(FrequencyError::NotReady);
        }
        let _lease = self.acquire()?;
        // SAFETY: `_lease` holds exclusive access to `self.inner`.
        let slot = unsafe { &*self.inner.get() };
        slot.as_ref().map(f).ok_or(FrequencyError::NotReady)
    }

    fn with_mut<R>(
        &self,
        f: impl FnOnce(&mut DriverCore<Rk3576ClusterHw, Rk3576ClusterHw>) -> Result<R, FrequencyError>,
    ) -> Result<R, FrequencyError> {
        if !self.ready.load(Ordering::Acquire) {
            return Err(FrequencyError::NotReady);
        }
        let _lease = self.acquire()?;
        // SAFETY: `_lease` holds exclusive access to `self.inner`.
        let slot = unsafe { &mut *self.inner.get() };
        let core = slot.as_mut().ok_or(FrequencyError::NotReady)?;
        f(core)
    }
}

#[cfg(target_arch = "aarch64")]
static DRIVER: CpuFreqGlobalSlot = CpuFreqGlobalSlot {
    locked: AtomicBool::new(false),
    ready: AtomicBool::new(false),
    inner: UnsafeCell::new(None),
};

fn is_rk3576_root_compatible(compat: &str) -> bool {
    matches!(compat, "rockchip,rk3576" | "radxa,rock-4d")
}

/// Validate that the firmware boot `(boot_hz, boot_uv)` forms a safe, non-undervolted
/// Tier-1 operating point before exposing CPUFreq control.
fn validate_tier1_boot_state(
    table: &ClusterOppTable,
    boot_hz: u64,
    boot_uv: u32,
) -> Result<HardwarePoint, &'static str> {
    let boot_opp = table
        .find_opp(boot_hz)
        .ok_or("boot rate not in validated Tier-1 OPP table")?;
    let boot_margin = select_read_margin(&table.margin_bands, boot_uv)
        .ok_or("boot voltage outside read-margin table")?;
    if boot_margin != TIER1_BOOT_READ_MARGIN || boot_uv > TIER1_MAX_UV {
        return Err("boot voltage/margin outside Tier-1 rm=2 band");
    }
    let min_required_uv = boot_opp.effective_uv.max(table.low_temp_min_uv);
    let max_allowed_uv = boot_opp.max_uv.min(table.regulator_max_uv);
    if boot_uv < min_required_uv || boot_uv > max_allowed_uv {
        return Err("boot rail voltage insufficient or outside OPP bounds");
    }
    Ok(HardwarePoint {
        frequency_hz: boot_hz,
        voltage_uv: boot_uv,
        read_margin: boot_margin,
    })
}

#[cfg(target_arch = "aarch64")]
fn root_is_rk3576(fdt: &Fdt) -> bool {
    fdt.get_by_path("/")
        .is_some_and(|root| root.as_node().compatibles().any(is_rk3576_root_compatible))
}

#[cfg(target_arch = "aarch64")]
fn property_u32(node: NodeType<'_>, name: &str) -> Result<u32, OnProbeError> {
    node.as_node()
        .get_property(name)
        .and_then(|prop| prop.get_u32())
        .ok_or_else(|| OnProbeError::other(format!("{} missing {name}", node.name())))
}

#[cfg(target_arch = "aarch64")]
fn find_cluster_leader<'a>(fdt: &'a Fdt, compat: &str) -> Option<NodeType<'a>> {
    fdt.find_compatible(&[compat]).into_iter().find(|node| {
        node.as_node().get_property("cpu-supply").is_some()
            && node.as_node().get_property("operating-points-v2").is_some()
    })
}

#[cfg(target_arch = "aarch64")]
fn read_cluster_otp(
    fdt: &Fdt,
    table_phandle: Phandle,
) -> Result<(u8, u8, OtpOppInfo), OnProbeError> {
    let table = fdt
        .get_by_phandle(table_phandle)
        .ok_or_else(|| OnProbeError::other("RK3576 CPU OPP table phandle missing"))?;
    let [spec_raw] = otp::read_named_cell::<1>(fdt, table, "specification_serial_number")?;
    let (specification, bin) = otp::specification_bin(spec_raw);
    let raw_info = otp::read_named_cell::<6>(fdt, table, "opp-info")?;
    let info = OtpOppInfo::from_cell(&raw_info)
        .map_err(|err| OnProbeError::other(format!("RK3576 CPU OTP opp-info invalid: {err:?}")))?;
    Ok((specification, bin, info))
}

#[cfg(any(target_arch = "aarch64", test))]
use super::rk806_i2c::Rk806Buck;

#[cfg(any(target_arch = "aarch64", test))]
fn cluster_buck(cluster: CpuCluster) -> Rk806Buck {
    match cluster {
        CpuCluster::Little => Rk806Buck::Buck3,
        CpuCluster::Big => Rk806Buck::Buck1,
    }
}

#[cfg(target_arch = "aarch64")]
fn init_cluster(
    fdt: &Fdt,
    cluster: CpuCluster,
    cpu_node: NodeType<'_>,
) -> Result<(ClusterRuntime, Rk3576ClusterHw), OnProbeError> {
    let clock = cpu_node
        .clocks()
        .into_iter()
        .next()
        .ok_or_else(|| OnProbeError::other(format!("{} missing SCMI clock", cluster.name())))?;
    let clock_id =
        clock.specifier.first().copied().ok_or_else(|| {
            OnProbeError::other(format!("{} missing SCMI clock ID", cluster.name()))
        })?;
    if clock_id != cluster.scmi_clock_id() {
        return Err(OnProbeError::other(format!(
            "{} unexpected SCMI clock ID {clock_id:#x}",
            cluster.name()
        )));
    }
    let table_phandle = Phandle::from(property_u32(cpu_node, "operating-points-v2")?);
    let supply_phandle = Phandle::from(property_u32(cpu_node, "cpu-supply")?);
    let rail_node = fdt.get_by_phandle(supply_phandle).ok_or_else(|| {
        OnProbeError::other(format!("{} missing cpu-supply node", cluster.name()))
    })?;

    let rail = rk806_i2c::init_from_fdt_rail(fdt, rail_node)?;
    let expected_buck = cluster_buck(cluster);
    if rail.buck() != expected_buck {
        return Err(OnProbeError::other(format!(
            "{} expected {}, found {}",
            cluster.name(),
            expected_buck.dt_name(),
            rail.buck().dt_name()
        )));
    }

    let (spec, bin, otp_info) = read_cluster_otp(fdt, table_phandle)?;
    let selection = HardwareSelection {
        bin,
        grade: 0,
        otp_opp_info: otp_info,
    };
    let table = parse_cluster_opp_table_by_phandle(
        fdt,
        cluster,
        table_phandle,
        rail.min_uv(),
        rail.max_uv(),
        selection,
        OppAdmissionTier::Tier1FixedMargin,
    )
    .map_err(|err| OnProbeError::other(format!("{} OPP parse failed: {err:?}", cluster.name())))?;

    let boot_hz = scmi::clock_rate(clock.phandle, clock_id).ok_or_else(|| {
        OnProbeError::other(format!("{} SCMI boot clock read failed", cluster.name()))
    })?;
    let boot_uv = rail.read_uv().map_err(|err| {
        OnProbeError::other(format!(
            "{} RK806 boot rail read failed: {err:?}",
            cluster.name()
        ))
    })?;
    let initial = validate_tier1_boot_state(&table, boot_hz, boot_uv).map_err(|reason| {
        OnProbeError::other(format!(
            "{} invalid boot state ({boot_hz} Hz, {boot_uv} uV): {reason}",
            cluster.name()
        ))
    })?;
    let max_uv = TIER1_MAX_UV.min(rail.max_uv());
    let hw = Rk3576ClusterHw::new(clock.phandle, clock_id, rail, max_uv, initial.read_margin);
    info!(
        "rk3576-cpufreq: {} initialized (spec={spec:#04x} bin={bin} boot={boot_hz} Hz/{boot_uv} \
         uV rm={} tier1_opps={})",
        cluster.name(),
        initial.read_margin,
        table.opps.len()
    );
    Ok((ClusterRuntime::new(table, initial), hw))
}

#[cfg(target_arch = "aarch64")]
fn probe_cpu(probe: ProbeFdt<'_>) -> Result<(), OnProbeError> {
    let (_info, plat_dev) = probe.into_parts();
    let Some(fdt) = rdrive::fdt_ref() else {
        return Ok(());
    };
    if !root_is_rk3576(fdt) {
        return Ok(());
    }
    if BOOTSTRAP_CLAIMED.swap(true, Ordering::AcqRel) {
        return Ok(());
    }

    let result = (|| -> Result<(), OnProbeError> {
        let little_node = find_cluster_leader(fdt, "arm,cortex-a53")
            .ok_or_else(|| OnProbeError::other("RK3576 little cluster CPU leader missing"))?;
        let big_node = find_cluster_leader(fdt, "arm,cortex-a72")
            .ok_or_else(|| OnProbeError::other("RK3576 big cluster CPU leader missing"))?;
        let (little_rt, little_hw) = init_cluster(fdt, CpuCluster::Little, little_node)?;
        let (big_rt, big_hw) = init_cluster(fdt, CpuCluster::Big, big_node)?;
        let coord = Rk3576CpuFreqCoordinator::new(little_rt, big_rt);
        if !DRIVER.install(DriverCore::new(coord, little_hw, big_hw)) {
            return Err(OnProbeError::other(
                "rk3576-cpufreq failed to publish driver state",
            ));
        }
        rdif::register(plat_dev);
        info!("rk3576-cpufreq: registered rdif-cpufreq (Tier-1 fixed rm=2 safe band)");
        Ok(())
    })();

    if let Err(error) = result {
        warn!("rk3576-cpufreq: bootstrap disabled (fail-closed): {error}");
    }
    Ok(())
}

#[cfg(target_arch = "aarch64")]
pub(super) fn available_opps(cluster: CpuCluster) -> Result<Vec<CpuOpp>, FrequencyError> {
    DRIVER.with_ref(|core| core.available_opps(cluster))
}

#[cfg(not(target_arch = "aarch64"))]
pub(super) fn available_opps(_cluster: CpuCluster) -> Result<Vec<CpuOpp>, FrequencyError> {
    Err(FrequencyError::NotSupported)
}

#[cfg(target_arch = "aarch64")]
pub(super) fn all_opps(cluster: CpuCluster) -> Result<Vec<CpuOpp>, FrequencyError> {
    DRIVER.with_ref(|core| core.all_opps(cluster))
}

#[cfg(not(target_arch = "aarch64"))]
pub(super) fn all_opps(_cluster: CpuCluster) -> Result<Vec<CpuOpp>, FrequencyError> {
    Err(FrequencyError::NotSupported)
}

#[cfg(target_arch = "aarch64")]
pub(super) fn current_opp(cluster: CpuCluster) -> Result<OperatingPoint, FrequencyError> {
    DRIVER.with_ref(|core| core.current_opp(cluster))
}

#[cfg(not(target_arch = "aarch64"))]
pub(super) fn current_opp(_cluster: CpuCluster) -> Result<OperatingPoint, FrequencyError> {
    Err(FrequencyError::NotSupported)
}

#[cfg(target_arch = "aarch64")]
pub(super) fn limits(cluster: CpuCluster) -> Result<FrequencyLimits, FrequencyError> {
    DRIVER.with_ref(|core| core.limits(cluster))
}

#[cfg(not(target_arch = "aarch64"))]
pub(super) fn limits(_cluster: CpuCluster) -> Result<FrequencyLimits, FrequencyError> {
    Err(FrequencyError::NotSupported)
}

#[cfg(target_arch = "aarch64")]
pub(super) fn set_frequency(cluster: CpuCluster, frequency_hz: u64) -> Result<(), FrequencyError> {
    DRIVER.with_mut(|core| core.set_frequency(cluster, frequency_hz))
}

#[cfg(not(target_arch = "aarch64"))]
pub(super) fn set_frequency(
    _cluster: CpuCluster,
    _frequency_hz: u64,
) -> Result<(), FrequencyError> {
    Err(FrequencyError::NotSupported)
}

#[cfg(target_arch = "aarch64")]
pub(super) fn refresh_limits() -> Result<(), FrequencyError> {
    let little_temp = thermal::temperature_mc(CpuCluster::Little.tsadc_channel()).ok();
    let big_temp = thermal::temperature_mc(CpuCluster::Big.tsadc_channel()).ok();
    DRIVER.with_mut(|core| core.refresh_limits(little_temp, big_temp))
}

#[cfg(not(target_arch = "aarch64"))]
pub(super) fn refresh_limits() -> Result<(), FrequencyError> {
    Err(FrequencyError::NotSupported)
}

#[cfg(test)]
mod tests {
    use fdt_edit::Fdt;
    use rockchip_soc::rk3576::{
        cpufreq::TransitionError,
        cpufreq_opp::{HardwareSelection, OppAdmissionTier, OtpOppInfo, parse_cluster_opp_table},
    };

    use super::{
        margin::{CpuReadMarginBackend, FixedBootMargin},
        *,
    };

    const ROCK4D_DTB: &[u8] =
        include_bytes!("../../../../../../os/StarryOS/configs/board/rock-4d.dtb");

    use alloc::{collections::VecDeque, rc::Rc, vec};
    use core::cell::RefCell;

    #[derive(Default)]
    struct Writes {
        clocks: Vec<u32>,
        rails: Vec<Rk806Buck>,
    }

    struct MockHw {
        cluster: CpuCluster,
        writes: Rc<RefCell<Writes>>,
        fail_clock_read: bool,
        hz: u64,
        uv: u32,
        margin: FixedBootMargin,
    }

    impl MockHw {
        fn new(cluster: CpuCluster, writes: Rc<RefCell<Writes>>, hz: u64, uv: u32) -> Self {
            Self {
                cluster,
                writes,
                fail_clock_read: false,
                hz,
                uv,
                margin: FixedBootMargin::new(2),
            }
        }
    }

    impl TransitionBackend for MockHw {
        fn get_rate_hz(&mut self) -> Result<u64, TransitionError> {
            if self.fail_clock_read {
                return Err(TransitionError::ClockReadFailed);
            }
            Ok(self.hz)
        }
        fn set_rate_hz(&mut self, hz: u64) -> Result<(), TransitionError> {
            self.writes
                .borrow_mut()
                .clocks
                .push(self.cluster.scmi_clock_id());
            self.hz = hz;
            Ok(())
        }
        fn get_voltage_uv(&mut self) -> Result<u32, TransitionError> {
            Ok(self.uv)
        }
        fn set_voltage_uv(&mut self, uv: u32) -> Result<u32, TransitionError> {
            self.writes
                .borrow_mut()
                .rails
                .push(cluster_buck(self.cluster));
            self.uv = uv;
            Ok(uv)
        }
        fn get_read_margin(&mut self) -> Result<u32, TransitionError> {
            self.margin.get_read_margin()
        }
        fn set_read_margin(&mut self, margin: u32) -> Result<(), TransitionError> {
            self.margin.set_read_margin(margin)
        }
    }

    #[test]
    fn rk3576_root_compat_excludes_rk3588() {
        assert!(is_rk3576_root_compatible("rockchip,rk3576"));
        assert!(is_rk3576_root_compatible("radxa,rock-4d"));
        assert!(!is_rk3576_root_compatible("rockchip,rk3588"));
        assert!(!is_rk3576_root_compatible("xunlong,orangepi-5-plus"));
    }

    fn mock_core(writes: &Rc<RefCell<Writes>>) -> DriverCore<MockHw, MockHw> {
        let fdt = Fdt::from_bytes(ROCK4D_DTB).unwrap();
        let sel = HardwareSelection::conservative_bin0(OtpOppInfo::default());
        let lit_table = parse_cluster_opp_table(
            &fdt,
            CpuCluster::Little,
            fdt.get_by_path("/cluster0-opp-table").unwrap().as_node(),
            550_000,
            950_000,
            sel,
            OppAdmissionTier::Tier1FixedMargin,
        )
        .unwrap();
        let big_table = parse_cluster_opp_table(
            &fdt,
            CpuCluster::Big,
            fdt.get_by_path("/cluster1-opp-table").unwrap().as_node(),
            550_000,
            950_000,
            sel,
            OppAdmissionTier::Tier1FixedMargin,
        )
        .unwrap();
        let boot = HardwarePoint {
            frequency_hz: 1_200_000_000,
            voltage_uv: 850_000,
            read_margin: 2,
        };
        DriverCore::new(
            Rk3576CpuFreqCoordinator::new(
                ClusterRuntime::new(lit_table, boot),
                ClusterRuntime::new(big_table, boot),
            ),
            MockHw::new(
                CpuCluster::Little,
                writes.clone(),
                boot.frequency_hz,
                boot.voltage_uv,
            ),
            MockHw::new(
                CpuCluster::Big,
                writes.clone(),
                boot.frequency_hz,
                boot.voltage_uv,
            ),
        )
    }

    #[test]
    fn driver_core_scales_within_tier1_and_applies_thermal_caps() {
        let mut core = mock_core(&Rc::default());

        core.refresh_limits(Some(35_000), Some(35_000)).unwrap();
        // Complete Tier-1 tables: 7 OPPs on Little (408..=1608 MHz), 8 on Big (408..=1800 MHz).
        assert_eq!(core.all_opps(CpuCluster::Little).len(), 7);
        assert_eq!(core.all_opps(CpuCluster::Big).len(), 8);
        // While Big is at 1200 MHz boot rate, CCI floor pins Little >= 1008 MHz (4 OPPs).
        assert_eq!(core.available_opps(CpuCluster::Little).len(), 4);
        assert_eq!(core.available_opps(CpuCluster::Big).len(), 8);

        // Tier-2 frequencies (2016/2208 MHz) must be rejected as OppUnavailable.
        assert_eq!(
            core.set_frequency(CpuCluster::Big, 2_208_000_000),
            Err(FrequencyError::OppUnavailable)
        );
        assert_eq!(
            core.set_frequency(CpuCluster::Little, 2_016_000_000),
            Err(FrequencyError::OppUnavailable)
        );

        // Tier-1 peak 1800 MHz succeeds and coordinates Little to 1608 MHz.
        core.set_frequency(CpuCluster::Big, 1_800_000_000).unwrap();
        assert_eq!(
            core.current_opp(CpuCluster::Big),
            OperatingPoint {
                frequency_hz: 1_800_000_000,
                voltage_uv: Some(825_000),
            }
        );
        assert_eq!(
            core.current_opp(CpuCluster::Little),
            OperatingPoint {
                frequency_hz: 1_608_000_000,
                voltage_uv: Some(812_500),
            }
        );

        // TSADC sensor loss clamps Big back down to 1200 MHz fail-closed.
        core.refresh_limits(Some(40_000), None).unwrap();
        assert_eq!(
            core.current_opp(CpuCluster::Big).frequency_hz,
            1_200_000_000
        );
        assert_eq!(core.limits(CpuCluster::Big).max_hz, 1_200_000_000);
    }

    #[test]
    fn both_clusters_refresh_and_clamp_under_replenished_load() {
        use CpuCluster::Big;
        use rockchip_soc::rk3576::cpufreq::ThermalThrottleLevel as Level;

        let writes = Rc::default();
        for lost in [[true, false], [false, true], [true, true]] {
            let mut core = mock_core(&writes);
            core.refresh_limits(Some(35_000), Some(35_000)).unwrap();
            core.set_frequency(Big, 1_800_000_000).unwrap();
            let mut pending = VecDeque::from([1]);
            let mut refreshed = [Vec::new(), Vec::new()];
            // Replay the worker's four poll boundaries with fresh TSADC inputs.
            for (round, temp) in [40_000, 42_000, 72_000, 70_000].into_iter().enumerate() {
                let samples = lost.map(|fault| (!fault || round >= 2).then_some(temp));
                core.refresh_limits(samples[0], samples[1]).unwrap();
                for cluster in CpuCluster::ALL {
                    let i = cluster.index();
                    let state = core.coord.cluster(cluster);
                    assert_eq!(state.thermal.last_temp_mc, samples[i]);
                    let expected = match (lost[i], round) {
                        (true, 0 | 1) => Level::SensorLostFailClosed,
                        (true, 2) => Level::PassiveCap,
                        _ => Level::None,
                    };
                    assert_eq!(state.thermal.throttle, expected);
                    if expected != Level::None {
                        assert!(core.limits(cluster).max_hz <= 1_200_000_000);
                        assert!(core.current_opp(cluster).frequency_hz <= 1_200_000_000);
                    }
                    refreshed[i].push(pending[0]);
                }
                for _ in 0..16 {
                    let id = pending.pop_front().unwrap();
                    let cluster = CpuCluster::ALL[id % 2];
                    core.set_frequency(cluster, core.limits(cluster).max_hz)
                        .unwrap();
                    pending.push_back(id + 1);
                }
            }
            assert_eq!(refreshed, [vec![1, 17, 33, 49], vec![1, 17, 33, 49]]);
            assert_eq!(pending[0], 65);
            assert_eq!(core.big_hw.hz, 1_800_000_000);
        }
        let log = writes.borrow();
        assert!(log.clocks.contains(&10) && log.clocks.contains(&11));
        assert!(log.rails.contains(&Rk806Buck::Buck1) && log.rails.contains(&Rk806Buck::Buck3));
        assert_eq!(log.clocks.iter().filter(|&&id| id == 0x226).count(), 0);
        assert_eq!(
            log.rails
                .iter()
                .filter(|&&rail| matches!(rail, Rk806Buck::Buck10 | Rk806Buck::Buck7))
                .count(),
            0
        );
    }

    #[test]
    fn little_downshift_read_failure_blocks_big_boost_until_verified() {
        use CpuCluster::{Big, Little};

        let writes = Rc::default();
        let mut core = mock_core(&writes);
        core.refresh_limits(Some(35_000), Some(35_000)).unwrap();
        core.set_frequency(Little, 1_608_000_000).unwrap();
        core.refresh_limits(Some(35_000), Some(35_000)).unwrap();
        writes.borrow_mut().clocks.clear();
        core.little_hw.fail_clock_read = true;
        assert_eq!(
            core.set_frequency(Little, 1_008_000_000),
            Err(FrequencyError::HardwareFailure)
        );
        assert!(core.coord.cluster(Little).faulted);
        assert_eq!(
            (core.current_opp(Little).frequency_hz, core.little_hw.hz),
            (1_608_000_000, 1_008_000_000)
        );
        assert_eq!(
            core.set_frequency(Big, 1_800_000_000),
            Err(FrequencyError::HardwareFailure)
        );
        assert_eq!(writes.borrow().clocks, [Little.scmi_clock_id()]);
        assert_eq!(core.big_hw.hz, 1_200_000_000);
        core.set_frequency(Big, 816_000_000).unwrap();
        assert_eq!(core.big_hw.hz, 816_000_000);
        assert!(core.coord.cluster(Little).faulted);

        core.little_hw.fail_clock_read = false;
        writes.borrow_mut().clocks.clear();
        core.set_frequency(Big, 1_800_000_000).unwrap();
        assert_eq!(
            writes.borrow().clocks,
            [Little.scmi_clock_id(), Big.scmi_clock_id()]
        );
        assert_eq!(
            (core.little_hw.hz, core.big_hw.hz),
            (1_608_000_000, 1_800_000_000)
        );
        assert!(!core.coord.cluster(Little).faulted);
    }

    #[test]
    fn persistent_little_fault_allows_verified_big_requests_across_refreshes() {
        use CpuCluster::{Big, Little};
        let t = Some(35_000);
        let writes = Rc::default();
        let mut core = mock_core(&writes);
        core.refresh_limits(t, t).unwrap();
        core.set_frequency(Big, 1_608_000_000).unwrap();
        core.set_frequency(Little, 1_608_000_000).unwrap();
        core.little_hw.fail_clock_read = true;
        let failure = Err(FrequencyError::HardwareFailure);
        assert_eq!(core.set_frequency(Little, 1_416_000_000), failure);
        assert_eq!(core.little_hw.hz, 1_416_000_000);
        assert_eq!(core.current_opp(Little).frequency_hz, 1_608_000_000);
        *writes.borrow_mut() = Writes::default();
        for _ in 0..3 {
            assert_eq!(core.refresh_limits(t, t), failure);
            assert!(!core.coord.cluster(Big).faulted);
            assert_eq!(core.set_frequency(Big, 1_800_000_000), failure);
            core.set_frequency(Big, 1_608_000_000).unwrap();
            assert_eq!(core.big_hw.hz, 1_608_000_000);
            assert!(writes.borrow().clocks.is_empty());
            assert!(writes.borrow().rails.is_empty());
        }
        core.set_frequency(Big, 1_200_000_000).unwrap();
        assert_eq!(core.big_hw.hz, 1_200_000_000);
        assert_eq!(writes.borrow().clocks, [Big.scmi_clock_id()]);
        assert_eq!(core.refresh_limits(t, Some(75_000)), failure);
        assert_eq!(core.limits(Big).max_hz, 1_200_000_000);
        *writes.borrow_mut() = Writes::default();
        assert_eq!(
            core.set_frequency(Big, 1_608_000_000),
            Err(FrequencyError::OppUnavailable)
        );
        core.set_frequency(Big, 1_200_000_000).unwrap();
        assert!(writes.borrow().clocks.is_empty());
        assert!(writes.borrow().rails.is_empty());
    }

    #[test]
    fn failed_big_refresh_cannot_authorize_a_disguised_boost() {
        use CpuCluster::Big;
        let t = Some(35_000);
        let writes = Rc::default();
        let mut core = mock_core(&writes);
        core.refresh_limits(t, t).unwrap();
        core.set_frequency(Big, 1_800_000_000).unwrap();
        core.big_hw.fail_clock_read = true;
        let failure = Err(FrequencyError::HardwareFailure);
        assert_eq!(core.set_frequency(Big, 816_000_000), failure);
        *writes.borrow_mut() = Writes::default();
        for _ in 0..3 {
            assert_eq!(core.refresh_limits(t, t), failure);
            assert_eq!(core.current_opp(Big).frequency_hz, 1_800_000_000);
            assert_eq!(core.set_frequency(Big, 1_200_000_000), failure);
            assert_eq!(core.big_hw.hz, 816_000_000);
            assert!(writes.borrow().clocks.is_empty());
            assert!(writes.borrow().rails.is_empty());
        }
    }

    #[test]
    fn post_write_big_clock_and_tsadc_loss_hold_little_floor() {
        use CpuCluster::{Big, Little};
        let mut core = mock_core(&Rc::default());
        core.refresh_limits(Some(35_000), Some(35_000)).unwrap();
        core.big_hw.fail_clock_read = true;
        assert_eq!(
            core.set_frequency(Big, 1_800_000_000),
            Err(FrequencyError::HardwareFailure)
        );
        assert_eq!(core.big_hw.hz, 1_800_000_000);
        assert_eq!(
            core.refresh_limits(None, None),
            Err(FrequencyError::HardwareFailure)
        );
        assert_eq!(core.limits(Little).min_hz, 1_608_000_000);
        assert_eq!(
            core.set_frequency(Little, 1_200_000_000),
            Err(FrequencyError::OppUnavailable)
        );
        assert_eq!(core.little_hw.hz, 1_608_000_000);
        core.big_hw.fail_clock_read = false;
        core.refresh_limits(None, None).unwrap();
        assert_eq!(
            (core.big_hw.hz, core.little_hw.hz),
            (1_200_000_000, 1_200_000_000)
        );
    }

    #[test]
    fn validate_tier1_boot_state_rejects_undervolted_or_out_of_band_boot() {
        let fdt = Fdt::from_bytes(ROCK4D_DTB).unwrap();
        let sel = HardwareSelection::conservative_bin0(OtpOppInfo::default());
        let big = parse_cluster_opp_table(
            &fdt,
            CpuCluster::Big,
            fdt.get_by_path("/cluster1-opp-table").unwrap().as_node(),
            550_000,
            950_000,
            sel,
            OppAdmissionTier::Tier1FixedMargin,
        )
        .unwrap();

        assert_eq!(
            validate_tier1_boot_state(&big, 1_200_000_000, 850_000),
            Ok(HardwarePoint {
                frequency_hz: 1_200_000_000,
                voltage_uv: 850_000,
                read_margin: 2,
            })
        );
        assert!(validate_tier1_boot_state(&big, 1_800_000_000, 825_000).is_ok());

        // Undervolted boot (1800 MHz needs 825 mV; 775/800 mV still in rm=2 must fail closed).
        assert!(validate_tier1_boot_state(&big, 1_800_000_000, 775_000).is_err());
        assert!(validate_tier1_boot_state(&big, 1_800_000_000, 800_000).is_err());
        // Below 800 mV cold floor must fail closed.
        assert!(validate_tier1_boot_state(&big, 1_200_000_000, 775_000).is_err());
        // Above Tier-1 ceiling (850 mV -> rm=1) must fail closed.
        assert!(validate_tier1_boot_state(&big, 1_200_000_000, 875_000).is_err());
    }
}
