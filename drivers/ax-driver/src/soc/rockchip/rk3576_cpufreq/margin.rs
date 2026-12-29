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

//! SRAM read-margin backend abstraction for RK3576 CPU clusters.
//!
//! Tier 1 (`FixedBootMargin`) operates strictly within the verified boot
//! read-margin band (`rm = 2`, `[765 mV, 855 mV)` with `800 mV` cold floor)
//! and refuses any write that would require unverified `bigcore_grf` /
//! `litcore_grf` / `cci_grf` register offsets.

use rockchip_soc::rk3576::cpufreq::TransitionError;

/// Read-margin policy backend for a single RK3576 CPU cluster.
pub(super) trait CpuReadMarginBackend {
    fn get_read_margin(&mut self) -> Result<u32, TransitionError>;
    fn set_read_margin(&mut self, margin: u32) -> Result<(), TransitionError>;
}

/// Tier-1 fixed boot read-margin backend (`rm == 2`).
///
/// The boot voltage and margin table determine this fixed value. Recovery
/// checks the same band without reading or writing GRF registers.
#[derive(Debug, Clone, Copy)]
pub(super) struct FixedBootMargin {
    boot_margin: u32,
}

impl FixedBootMargin {
    pub(super) const fn new(boot_margin: u32) -> Self {
        Self { boot_margin }
    }
}

impl CpuReadMarginBackend for FixedBootMargin {
    fn get_read_margin(&mut self) -> Result<u32, TransitionError> {
        Ok(self.boot_margin)
    }

    fn set_read_margin(&mut self, margin: u32) -> Result<(), TransitionError> {
        if margin == self.boot_margin {
            Ok(())
        } else {
            Err(TransitionError::MarginWriteFailed)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_boot_margin_allows_only_boot_band_and_rejects_grf_writes() {
        let mut backend = FixedBootMargin::new(2);
        assert_eq!(backend.get_read_margin(), Ok(2));
        assert_eq!(backend.set_read_margin(2), Ok(()));
        assert_eq!(
            backend.set_read_margin(1),
            Err(TransitionError::MarginWriteFailed)
        );
        assert_eq!(
            backend.set_read_margin(3),
            Err(TransitionError::MarginWriteFailed)
        );
    }
}
