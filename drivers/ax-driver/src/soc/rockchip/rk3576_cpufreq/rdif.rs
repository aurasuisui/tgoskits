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

//! RK3576 CPU frequency domain adapter for the shared `rdif-cpufreq` contract.

#![cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]

use alloc::{vec, vec::Vec};

#[cfg(target_arch = "aarch64")]
use rdif_cpufreq::CpuFreq;
use rdif_cpufreq::{
    DomainId, DomainInfo, FrequencyError, FrequencyLimits, Interface, OperatingPoint,
};
use rdrive::DriverGeneric;
#[cfg(target_arch = "aarch64")]
use rdrive::PlatformDevice;
use rockchip_soc::rk3576::{
    cpufreq::{self as soc_cpufreq, CpuDomainError, TransitionError},
    cpufreq_opp::{CpuCluster, CpuOpp},
};

const LITTLE_ID: DomainId = DomainId::new(0);
const BIG_ID: DomainId = DomainId::new(1);

#[cfg(target_arch = "aarch64")]
pub(super) fn register(platform_device: PlatformDevice) {
    platform_device.register(CpuFreq::new(Rk3576CpuFreq));
}

#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
struct Rk3576CpuFreq;

impl DriverGeneric for Rk3576CpuFreq {
    fn name(&self) -> &str {
        "rk3576-cpufreq"
    }
}

impl Interface for Rk3576CpuFreq {
    fn domains(&self) -> Result<Vec<DomainInfo>, FrequencyError> {
        rdrive::with_fdt(|fdt| {
            let mut domains = vec![
                DomainInfo {
                    id: LITTLE_ID,
                    cpu_ids: Vec::new(),
                },
                DomainInfo {
                    id: BIG_ID,
                    cpu_ids: Vec::new(),
                },
            ];
            let cpu_nodes = fdt.find_compatible(&["arm,cortex-a53", "arm,cortex-a72"]);
            let clock_phandle = cpu_nodes
                .first()
                .and_then(|node| node.clocks().into_iter().next())
                .map(|clock| clock.phandle)
                .ok_or(FrequencyError::NotReady)?;

            let nodes = cpu_nodes
                .into_iter()
                .map(|node| {
                    let hardware_id = node
                        .regs()
                        .into_iter()
                        .next()
                        .map(|reg| reg.address as usize)
                        .ok_or(FrequencyError::NotReady)?;
                    let clock_id = node
                        .clocks()
                        .into_iter()
                        .find(|clock| clock.phandle == clock_phandle)
                        .and_then(|clock| clock.specifier.first().copied())
                        .ok_or(FrequencyError::NotReady)?;
                    Ok((hardware_id, clock_id))
                })
                .collect::<Result<Vec<_>, FrequencyError>>()?;

            let mapped = soc_cpufreq::map_cpu_domains(nodes, axklib::cpu::resolve_logical_index)
                .map_err(|error| match error {
                    CpuDomainError::UnknownClock => FrequencyError::NotReady,
                    CpuDomainError::ConflictingCpu => FrequencyError::HardwareFailure,
                })?;

            for (domain, cpu_ids) in domains.iter_mut().zip(mapped) {
                domain.cpu_ids = cpu_ids;
            }
            domains.retain(|domain| !domain.cpu_ids.is_empty());
            if domains.is_empty() {
                return Err(FrequencyError::NotReady);
            }
            Ok(domains)
        })
        .ok_or(FrequencyError::NotReady)?
    }

    fn available_opps(&self, domain: DomainId) -> Result<Vec<OperatingPoint>, FrequencyError> {
        super::available_opps(to_cluster(domain)?)
            .map(|opps| opps.into_iter().map(to_opp).collect())
    }

    fn all_opps(&self, domain: DomainId) -> Result<Vec<OperatingPoint>, FrequencyError> {
        super::all_opps(to_cluster(domain)?).map(|opps| opps.into_iter().map(to_opp).collect())
    }

    fn current_opp(&self, domain: DomainId) -> Result<OperatingPoint, FrequencyError> {
        super::current_opp(to_cluster(domain)?)
    }

    fn limits(&self, domain: DomainId) -> Result<FrequencyLimits, FrequencyError> {
        super::limits(to_cluster(domain)?)
    }

    fn set_frequency(&mut self, domain: DomainId, frequency_hz: u64) -> Result<(), FrequencyError> {
        super::set_frequency(to_cluster(domain)?, frequency_hz)
    }

    fn refresh_limits(&mut self) -> Result<(), FrequencyError> {
        // The shared axruntime worker calls this periodically even without
        // CPU policy changes. Run DDR first so CPU recovery cannot skip it.
        #[cfg(all(target_arch = "aarch64", feature = "rk3576-dmc"))]
        crate::soc::dmc::poll_thermal_limits();
        super::refresh_limits()
    }
}

pub(super) fn to_cluster(domain: DomainId) -> Result<CpuCluster, FrequencyError> {
    match domain {
        LITTLE_ID => Ok(CpuCluster::Little),
        BIG_ID => Ok(CpuCluster::Big),
        _ => Err(FrequencyError::InvalidDomain),
    }
}

pub(super) fn to_opp(opp: CpuOpp) -> OperatingPoint {
    OperatingPoint {
        frequency_hz: opp.frequency_hz,
        voltage_uv: Some(opp.effective_uv),
    }
}

pub(super) fn map_transition_error(err: TransitionError) -> FrequencyError {
    match err {
        TransitionError::InvalidTarget | TransitionError::OppUnavailable => {
            FrequencyError::OppUnavailable
        }
        _ => FrequencyError::HardwareFailure,
    }
}
