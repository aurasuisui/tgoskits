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

//! Read-only RK3576 DMC observer. Firmware descriptors are discovered at probe.
//! Each snapshot samples the live SCMI clock, both RK806 selectors and TSADC.
#[cfg(target_arch = "aarch64")]
use alloc::format;
#[cfg(any(test, target_arch = "aarch64"))]
use alloc::vec::Vec;
#[cfg(target_arch = "aarch64")]
use core::sync::atomic::{AtomicBool, Ordering};

#[cfg(any(test, target_arch = "aarch64"))]
use arm_scmi_rs::RateInfo;
#[cfg(target_arch = "aarch64")]
use ax_lazyinit::OnceLock;
#[cfg(target_arch = "aarch64")]
use fdt_edit::Phandle;
#[cfg(target_arch = "aarch64")]
use log::{info, warn};
#[cfg(target_arch = "aarch64")]
use rdrive::probe::{OnProbeError, fdt::NodeType};
#[cfg(any(test, target_arch = "aarch64"))]
use rockchip_soc::rk3576::dmc::{AdvertisedRates, DmcOppTable, intersect_with_bl31_rates};
#[cfg(target_arch = "aarch64")]
use rockchip_soc::rk3576::{
    cpufreq_opp::OtpOppInfo,
    dmc::{
        DDR_TSADC_CHANNEL, ROCKCHIP_SIP_DRAM_FREQ, ROCKCHIP_SIP_VERSION, SCMI_CLK_DMC,
        SIP_DRAM_GET_RATE, parse_dmc_opp_table_by_phandle, select_leakage_grade,
    },
};

#[cfg(target_arch = "aarch64")]
use super::rk806_i2c::Rk806Buck;
#[cfg(any(test, target_arch = "aarch64"))]
use super::rk806_i2c::Rk806Error;
#[cfg(target_arch = "aarch64")]
use crate::register::ProbeFdt;
pub use crate::soc::{DmcControlError, DmcFirmwareRate, DmcSnapshot};
#[cfg(target_arch = "aarch64")]
use crate::soc::{
    rockchip::{
        otp,
        rk806_i2c::{self, Rk806RailHandle},
        thermal,
    },
    scmi,
};

#[cfg(any(test, target_arch = "aarch64"))]
fn rail_source(sample: &Result<u32, Rk806Error>) -> &'static str {
    match sample {
        Ok(_) => "on_vsel",
        Err(Rk806Error::RailDvsControlled(_)) => "external_dvs",
        Err(Rk806Error::RailDisabled(_)) => "disabled",
        Err(_) => "unavailable",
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
#[cfg(any(test, target_arch = "aarch64"))]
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
#[cfg(any(test, target_arch = "aarch64"))]
const MIN_PLAUSIBLE_DDR_HZ: u64 = 100_000_000;
#[cfg(any(test, target_arch = "aarch64"))]
const MAX_PLAUSIBLE_DDR_HZ: u64 = 4_000_000_000;

/// Decode a universally read-only `ROCKCHIP_SIP_VERSION (0x8200_0001)` SMCCC reply.
///
/// Rejects `SMC_UNKNOWN`, non-zero status codes, and negative 32-bit error values
/// (`>= 0x8000_0000`). Packs `(major, minor)` into `(major << 16) | minor` when
/// standard `(status=0, major, minor)` registers are returned.
#[cfg(any(test, target_arch = "aarch64"))]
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
#[cfg(any(test, target_arch = "aarch64"))]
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

#[cfg(target_arch = "aarch64")]
fn is_rk3576_root_compatible(compat: &str) -> bool {
    matches!(compat, "rockchip,rk3576" | "radxa,rock-4d")
}

/// No clock or regulator mutation capability is exposed to the observer.
#[cfg(any(test, target_arch = "aarch64"))]
trait DmcHardware {
    fn get_rate_hz(&self) -> Option<u64>;
    fn get_ddr_uv(&self) -> Result<u32, Rk806Error>;
    fn get_logic_uv(&self) -> Result<u32, Rk806Error>;
}

#[cfg(any(test, target_arch = "aarch64"))]
struct DmcRuntime<H> {
    hw: H,
    dtb: Vec<u64>,
    intersection: Vec<u64>,
    firmware_rates: Option<Vec<DmcFirmwareRate>>,
    sip_version: Option<u32>,
}

#[cfg(any(test, target_arch = "aarch64"))]
impl<H: DmcHardware> DmcRuntime<H> {
    fn new(
        table: &DmcOppTable,
        hw: H,
        rates: Option<&[RateInfo]>,
        sip_version: Option<u32>,
    ) -> Self {
        let advertised = convert_scmi_rates(rates.unwrap_or_default());
        let intersection = intersect_with_bl31_rates(table, &advertised)
            .iter()
            .map(|o| o.frequency_hz)
            .collect();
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
            hw,
            dtb: table.opps.iter().map(|o| o.frequency_hz).collect(),
            intersection,
            firmware_rates,
            sip_version,
        }
    }

    fn snapshot(&self, temp_mc: Option<i32>) -> DmcSnapshot {
        let rate = self
            .hw
            .get_rate_hz()
            .filter(|hz| (MIN_PLAUSIBLE_DDR_HZ..=MAX_PLAUSIBLE_DDR_HZ).contains(hz));
        let ddr = self.hw.get_ddr_uv();
        let logic = self.hw.get_logic_uv();
        DmcSnapshot {
            cur_freq_hz: rate.unwrap_or_default(),
            cur_freq_valid: rate.is_some(),
            firmware_rates: self.firmware_rates.clone(),
            dtb_frequencies_hz: self.dtb.clone(),
            intersected_frequencies_hz: self.intersection.clone(),
            vdd_ddr_uv: ddr.unwrap_or_default(),
            vdd_logic_uv: logic.unwrap_or_default(),
            ddr_source: rail_source(&ddr),
            logic_source: rail_source(&logic),
            temp_mc,
            scaling_mode: "read-only",
            governor: "readonly",
            sip_version: self.sip_version,
            faulted: rate.is_none() || ddr.is_err() || logic.is_err() || temp_mc.is_none(),
        }
    }
}

#[cfg(target_arch = "aarch64")]
struct Rk3576DmcHw {
    scmi_phandle: Phandle,
    clock_id: u32,
    ddr_rail: Rk806RailHandle,
    logic_rail: Rk806RailHandle,
}

#[cfg(target_arch = "aarch64")]
impl DmcHardware for Rk3576DmcHw {
    fn get_rate_hz(&self) -> Option<u64> {
        scmi::clock_rate(self.scmi_phandle, self.clock_id)
    }
    fn get_ddr_uv(&self) -> Result<u32, Rk806Error> {
        self.ddr_rail.read_uv_readonly()
    }
    fn get_logic_uv(&self) -> Result<u32, Rk806Error> {
        self.logic_rail.read_uv_readonly()
    }
}

#[cfg(target_arch = "aarch64")]
static DMC_SLOT: OnceLock<DmcRuntime<Rk3576DmcHw>> = OnceLock::new();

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

                    0
                }
            };
            let info = match otp::read_named_cell::<6>(fdt, table_node, "opp-info") {
                Ok(raw) => match OtpOppInfo::from_cell(&raw) {
                    Ok(parsed) => parsed,
                    Err(err) => {
                        warn!(
                            "rk3576-dmc: invalid OTP opp-info ({err:?}); using default calibration"
                        );

                        OtpOppInfo::default()
                    }
                },
                Err(err) => {
                    warn!(
                        "rk3576-dmc: OTP opp-info read failed ({err}); using default calibration"
                    );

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
            (ddr_rail.min_uv(), ddr_rail.max_uv()),
            (logic_rail.min_uv(), logic_rail.max_uv()),
            grade,
            otp_info,
        )
        .map_err(|err| OnProbeError::other(format!("rk3576-dmc OPP parse failed: {err:?}")))?;

        let firmware_rates = scmi::describe_clock_rates(clock.phandle, clock_id)
            .inspect_err(|err| {
                warn!("rk3576-dmc: SCMI CLOCK_DESCRIBE_RATES(550) unavailable: {err:?}")
            })
            .ok();
        // Strictly read-only Rockchip SIP discovery (universally read-only 0x8200_0001
        // version and 0x8200_0008/0x05 GET_RATE; avoids ambiguous 0x08 subcommand).
        let sip_version = decode_sip_version(query_sip_version());
        let sip_rate = decode_sip_dram_rate(query_sip_dram_rate());

        let hw = Rk3576DmcHw {
            scmi_phandle: clock.phandle,
            clock_id,
            ddr_rail,
            logic_rail,
        };
        let runtime = DMC_SLOT
            .call_once(|| DmcRuntime::new(&table, hw, firmware_rates.as_deref(), sip_version));
        info!(
            "rk3576-dmc: read-only scmi_rate={:?} sip_ver={sip_version:?} sip_rate={sip_rate:?} \
             ddr_uv={:?} logic_uv={:?}",
            runtime.hw.get_rate_hz(),
            runtime.hw.get_ddr_uv(),
            runtime.hw.get_logic_uv()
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
    DMC_SLOT.is_initialized()
}

#[cfg(not(target_arch = "aarch64"))]
pub fn is_present() -> bool {
    false
}

/// Read a fresh DMC telemetry snapshot (live clock, rails, and `ddr-thermal`).
#[cfg(target_arch = "aarch64")]
pub fn snapshot() -> Option<DmcSnapshot> {
    let temp_mc = thermal::temperature_mc(DDR_TSADC_CHANNEL).ok();
    DMC_SLOT.get().map(|rt| rt.snapshot(temp_mc))
}

#[cfg(not(target_arch = "aarch64"))]
pub fn snapshot() -> Option<DmcSnapshot> {
    None
}

/// Compatibility endpoint. It cannot access the observer or the hardware.
pub fn set_frequency(_hz: u64) -> Result<(), DmcControlError> {
    Err(DmcControlError::ReadOnly)
}

#[cfg(test)]
mod tests {
    use fdt_edit::Fdt;
    use rockchip_soc::rk3576::{cpufreq_opp::OtpOppInfo, dmc::parse_dmc_opp_table};

    use super::*;

    const ROCK4D_DTB: &[u8] =
        include_bytes!("../../../../../os/StarryOS/configs/board/rock-4d.dtb");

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

    use core::cell::Cell;

    use super::super::rk806_i2c::Rk806Buck;

    // The mock transport records actual resource accesses, including the
    // direction, independently of snapshot contents.
    #[derive(Default)]
    struct Register<T> {
        value: Cell<T>,
        reads: Cell<usize>,
        writes: Cell<usize>,
    }

    impl<T: Copy> Register<T> {
        fn transfer(&self, write: Option<T>) -> T {
            if let Some(value) = write {
                self.writes.set(self.writes.get() + 1);
                self.value.set(value);
            } else {
                self.reads.set(self.reads.get() + 1);
            }
            self.value.get()
        }
    }

    struct MockBus {
        clock: Register<Option<u64>>,
        ddr: Register<Result<u32, Rk806Error>>,
        logic: Register<Result<u32, Rk806Error>>,
    }

    impl DmcHardware for &MockBus {
        fn get_rate_hz(&self) -> Option<u64> {
            self.clock.transfer(None)
        }
        fn get_ddr_uv(&self) -> Result<u32, Rk806Error> {
            self.ddr.transfer(None)
        }
        fn get_logic_uv(&self) -> Result<u32, Rk806Error> {
            self.logic.transfer(None)
        }
    }

    fn mock_discovery() -> (DmcOppTable, MockBus) {
        let mut fdt = Fdt::from_bytes(ROCK4D_DTB).unwrap();
        let chosen = fdt.get_by_path_id("/chosen").unwrap();
        let args = option_env!("RK3576_TEST_BOOTARGS").unwrap_or("console=ttyS2");
        fdt.node_mut(chosen)
            .unwrap()
            .set_property(fdt_edit::Property::new(
                "bootargs",
                alloc::format!("{args}\0").into_bytes(),
            ));
        let table = parse_dmc_opp_table(
            &fdt,
            fdt.get_by_path("/dmc-opp-table").unwrap().as_node(),
            (550_000, 1_200_000),
            (550_000, 800_000),
            0,
            OtpOppInfo::default(),
        )
        .unwrap();
        let rail = || Register {
            value: Cell::new(Ok(750_000)),
            reads: Cell::new(0),
            writes: Cell::new(0),
        };
        let bus = MockBus {
            clock: Register::default(),
            ddr: rail(),
            logic: rail(),
        };
        bus.clock.value.set(Some(1_560_000_000));
        (table, bus)
    }

    #[test]
    fn firmware_range_intersection_survives_discovery_and_snapshot() {
        let (table, bus) = mock_discovery();
        let all = [528_000_000, 1_068_000_000, 1_560_000_000, 2_736_000_000];
        for (min, max, step, expected) in [
            (528_000_000, 2_736_000_000, 0, &all[..]),
            (528_000_000, 2_736_000_000, 1, &all[..]),
            (528_000_000, 2_736_000_000, 540_000_000, &all[..2]),
            (528_000_001, 1_067_999_999, 0, &[][..]),
        ] {
            let rates = [RateInfo::Range { min, max, step }];
            let snapshot = DmcRuntime::new(&table, &bus, Some(&rates), None).snapshot(Some(40_000));
            assert_eq!(snapshot.intersected_frequencies_hz, expected);
            assert_eq!(
                snapshot.firmware_rates.as_deref(),
                Some(&[DmcFirmwareRate::Range { min, max, step }][..])
            );
        }
        assert_eq!(
            (
                bus.clock.writes.get(),
                bus.ddr.writes.get(),
                bus.logic.writes.get()
            ),
            (0, 0, 0)
        );
    }

    #[test]
    fn read_only_discovery_never_reuses_failed_samples_or_writes_ddr() {
        let (table, bus) = mock_discovery();
        let rates = [
            RateInfo::Discrete(528_000_000),
            RateInfo::Discrete(1_560_000_000),
            RateInfo::Discrete(2_736_000_000),
        ];
        for firmware in [None, Some(&[][..]), Some(&rates[..])] {
            let rt = DmcRuntime::new(&table, &bus, firmware, Some(0x102));
            let normal = rt.snapshot(Some(40_000));
            assert_eq!(normal.scaling_mode, "read-only");
            assert_eq!(normal.governor, "readonly");
            assert_eq!(
                normal.firmware_rates.as_ref().map(Vec::len),
                firmware.map(<[_]>::len)
            );
            assert_eq!(normal.dtb_frequencies_hz.len(), 4);
            assert_eq!(
                normal.intersected_frequencies_hz.len(),
                firmware.unwrap_or_default().len()
            );
            assert!(normal.cur_freq_valid && !normal.faulted);
            assert_eq!(normal.cur_freq_hz, 1_560_000_000);
            assert_eq!(
                (normal.ddr_source, normal.logic_source),
                ("on_vsel", "on_vsel")
            );
            let hot = rt.snapshot(Some(95_000));
            assert_eq!(hot.temp_mc, Some(95_000));
            assert_eq!(hot.cur_freq_hz, normal.cur_freq_hz);
            for hz in [normal.cur_freq_hz, 2_736_000_000] {
                assert_eq!(set_frequency(hz), Err(DmcControlError::ReadOnly));
            }

            bus.clock.value.set(None);
            let failed = rt.snapshot(Some(40_000));
            assert!(failed.faulted && !failed.cur_freq_valid);
            assert_eq!(failed.cur_freq_hz, 0);
            bus.clock.value.set(Some(1_560_000_000));
            bus.ddr.value.set(Err(Rk806Error::TransportNack));
            bus.logic.value.set(Err(Rk806Error::TransportTimeout));
            let failed = rt.snapshot(Some(40_000));
            assert!(failed.faulted && failed.cur_freq_valid);
            assert_eq!(
                (failed.ddr_source, failed.logic_source),
                ("unavailable", "unavailable")
            );
            assert_eq!((failed.vdd_ddr_uv, failed.vdd_logic_uv), (0, 0));
            bus.ddr
                .value
                .set(Err(Rk806Error::RailDvsControlled(Rk806Buck::Buck10)));
            bus.logic
                .value
                .set(Err(Rk806Error::RailDisabled(Rk806Buck::Buck7)));
            let untrusted = rt.snapshot(Some(40_000));
            assert!(untrusted.faulted);
            assert_eq!((untrusted.vdd_ddr_uv, untrusted.vdd_logic_uv), (0, 0));
            assert_eq!(
                (untrusted.ddr_source, untrusted.logic_source),
                ("external_dvs", "disabled")
            );
            bus.ddr.value.set(Ok(750_000));
            bus.logic.value.set(Ok(750_000));
            let lost = rt.snapshot(None);
            assert!(lost.faulted && lost.temp_mc.is_none());
            assert_eq!(rt.snapshot(Some(40_000)), normal);
        }
        assert_eq!(
            (
                bus.clock.reads.get(),
                bus.ddr.reads.get(),
                bus.logic.reads.get()
            ),
            (21, 21, 21)
        );
        assert_eq!(
            (
                bus.clock.writes.get(),
                bus.ddr.writes.get(),
                bus.logic.writes.get()
            ),
            (0, 0, 0)
        );
    }
}
