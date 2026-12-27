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

#[cfg(feature = "pinctrl")]
mod fixed_regulator;
#[cfg(feature = "rockchip-soc")]
pub(crate) mod rockchip;
#[cfg(any(
    feature = "rockchip-scmi",
    feature = "rk3588-cpufreq",
    feature = "rockchip-dwmmc"
))]
pub mod scmi;
#[cfg(feature = "starfive-soc")]
mod starfive;

#[cfg(feature = "rk3588-cpufreq-thermal-test")]
pub use rockchip::cpufreq::set_test_cpu_temperature_mc;
#[cfg(feature = "rockchip-soc")]
pub use rockchip::{RockchipFdtPinctrlParser, RockchipPinCtrl, thermal};

#[cfg(not(feature = "rockchip-soc"))]
pub struct RockchipPinCtrl;

#[cfg(not(feature = "rockchip-soc"))]
pub struct RockchipFdtPinctrlParser;

#[cfg(not(feature = "rockchip-soc"))]
impl rdrive::DriverGeneric for RockchipPinCtrl {
    fn name(&self) -> &str {
        "rk3588-pinctrl-unavailable"
    }
}

#[cfg(not(feature = "rockchip-soc"))]
impl RockchipPinCtrl {
    pub fn enable_fixed_regulator(
        &mut self,
        phandle: fdt_edit::Phandle,
    ) -> Result<(), rdrive::probe::OnProbeError> {
        Err(rdrive::probe::OnProbeError::other(alloc::format!(
            "RK3588 pinctrl support is not enabled for regulator phandle {phandle:?}"
        )))
    }
}

#[cfg(feature = "pwm")]
mod cv181x_clock;

/// Raw firmware descriptors, preserved in SCMI response order without
/// expanding a possibly large or continuous range into discrete frequencies.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DmcFirmwareRate {
    Discrete(u64),
    Range { min: u64, max: u64, step: u64 },
}

/// Public telemetry snapshot consumed by StarryOS `/sys/class/devfreq/dmc`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DmcSnapshot {
    pub cur_freq_hz: u64,
    pub cur_freq_valid: bool,
    /// None represents a failed query. An empty successful reply stays empty.
    pub firmware_rates: Option<alloc::vec::Vec<DmcFirmwareRate>>,
    pub dtb_frequencies_hz: alloc::vec::Vec<u64>,
    pub intersected_frequencies_hz: alloc::vec::Vec<u64>,
    pub vdd_ddr_uv: u32,
    pub vdd_logic_uv: u32,
    /// Only on_vsel identifies a rail whose numeric voltage is currently valid.
    pub ddr_source: &'static str,
    pub logic_source: &'static str,
    pub temp_mc: Option<i32>,
    pub scaling_mode: &'static str,
    pub governor: &'static str,
    pub sip_version: Option<u32>,
    pub faulted: bool,
}

/// Rejection reasons for the compatibility endpoint.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DmcControlError {
    Unavailable,
    ReadOnly,
}

#[cfg(feature = "rk3576-dmc")]
pub use rockchip::rk3576_dmc as dmc;

#[cfg(not(feature = "rk3576-dmc"))]
pub mod dmc {
    pub use super::{DmcControlError, DmcFirmwareRate, DmcSnapshot};

    pub fn is_present() -> bool {
        false
    }

    pub fn snapshot() -> Option<DmcSnapshot> {
        None
    }

    pub fn set_frequency(_hz: u64) -> Result<(), DmcControlError> {
        Err(DmcControlError::Unavailable)
    }
}

#[cfg(all(test, not(feature = "rk3576-dmc")))]
mod tests {
    use super::dmc;
    #[test]
    fn absent_dmc_has_no_snapshot_or_control() {
        assert!(!dmc::is_present());
        assert_eq!(dmc::snapshot(), None);
        for hz in [1_560_000_000, 2_736_000_000] {
            assert_eq!(
                dmc::set_frequency(hz),
                Err(dmc::DmcControlError::Unavailable)
            );
        }
    }
}
