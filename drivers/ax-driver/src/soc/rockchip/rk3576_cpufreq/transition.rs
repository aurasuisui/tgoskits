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

//! Hardware `TransitionBackend` adapter wiring RK3576 CPU clusters to SCMI
//! clocks, the shared RK806 I2C1 rail controller, and the Tier-1 read-margin guard.
//! SCMI and RK806 provide live clock and supply readback. FixedBootMargin
//! returns the band derived at boot, including during fault recovery.

#[cfg(target_arch = "aarch64")]
use fdt_edit::Phandle;
#[cfg(target_arch = "aarch64")]
use rockchip_soc::rk3576::cpufreq::{TransitionBackend, TransitionError};

#[cfg(target_arch = "aarch64")]
use super::margin::{CpuReadMarginBackend, FixedBootMargin};
#[cfg(target_arch = "aarch64")]
use crate::soc::{
    rockchip::rk806_i2c::{DEFAULT_MAX_STEP_UV, Rk806RailHandle},
    scmi,
};

#[cfg(target_arch = "aarch64")]
pub(super) struct Rk3576ClusterHw {
    scmi_phandle: Phandle,
    clock_id: u32,
    rail: Rk806RailHandle,
    max_uv: u32,
    margin: FixedBootMargin,
}

#[cfg(target_arch = "aarch64")]
impl Rk3576ClusterHw {
    pub(super) const fn new(
        scmi_phandle: Phandle,
        clock_id: u32,
        rail: Rk806RailHandle,
        max_uv: u32,
        boot_margin: u32,
    ) -> Self {
        Self {
            scmi_phandle,
            clock_id,
            rail,
            max_uv,
            margin: FixedBootMargin::new(boot_margin),
        }
    }
}

#[cfg(target_arch = "aarch64")]
impl TransitionBackend for Rk3576ClusterHw {
    fn get_rate_hz(&mut self) -> Result<u64, TransitionError> {
        scmi::clock_rate(self.scmi_phandle, self.clock_id).ok_or(TransitionError::ClockReadFailed)
    }

    fn set_rate_hz(&mut self, hz: u64) -> Result<(), TransitionError> {
        scmi::set_clock_rate_checked(self.scmi_phandle, self.clock_id, hz)
            .map_err(|_| TransitionError::ClockWriteFailed)
    }

    fn get_voltage_uv(&mut self) -> Result<u32, TransitionError> {
        self.rail
            .read_uv()
            .map_err(|_| TransitionError::VoltageReadFailed)
    }

    fn set_voltage_uv(&mut self, uv: u32) -> Result<u32, TransitionError> {
        self.rail
            .set_uv_stepped_verified(uv, self.max_uv, DEFAULT_MAX_STEP_UV)
            .map(|res| res.actual_uv)
            .map_err(|_| TransitionError::VoltageWriteFailed)
    }

    fn get_read_margin(&mut self) -> Result<u32, TransitionError> {
        self.margin.get_read_margin()
    }

    fn set_read_margin(&mut self, margin: u32) -> Result<(), TransitionError> {
        self.margin.set_read_margin(margin)
    }
}
