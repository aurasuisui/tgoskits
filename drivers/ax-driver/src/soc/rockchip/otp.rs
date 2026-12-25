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

// Shared across `rknpu`, `rk3576-cpufreq`, and `rk3576-dmc`; individual feature
// combinations only consume a subset of helpers.
#![allow(dead_code)]

//! Shared RK3576 non-secure OTP reader (`rockchip,rk3576-otp`).
//!
//! Reads the 256-byte non-secure OTP window mapped at word addresses
//! `0x1c0..0x200` with a double-read stability check on every 32-bit word so
//! transient read errors fail closed instead of corrupting OPP bin selection
//! or voltage calibration.

#[cfg(target_arch = "aarch64")]
use alloc::format;
#[cfg(target_arch = "aarch64")]
use core::sync::atomic::{AtomicBool, Ordering};
#[cfg(target_arch = "aarch64")]
use core::time::Duration;

#[cfg(target_arch = "aarch64")]
use axklib::{mmio::ioremap_raw, time::busy_wait};
#[cfg(target_arch = "aarch64")]
use mmio_api::{MmioAddr, MmioRaw};
#[cfg(target_arch = "aarch64")]
use rdrive::probe::{
    OnProbeError,
    fdt::{Fdt, NodeType, Phandle, clock_lines},
};

/// Maximum byte span of the RK3576 non-secure OTP read window (`0x1c0..0x200`).
pub(crate) const NON_SECURE_WINDOW_BYTES: usize = 0x100;
/// First 32-bit word address in the RK3576 non-secure OTP read window.
pub(crate) const NON_SECURE_WORD_BASE: u32 = 0x1c0;
/// Minimum MMIO register span required for `rockchip,rk3576-otp`.
#[cfg(target_arch = "aarch64")]
pub(crate) const OTP_MMIO_SIZE: usize = 0x88;

/// Errors returned while decoding or reading an RK3576 OTP cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OtpError {
    InvalidCellLayout,
    OutOfWindow,
    Timeout,
    UnstableRead {
        word_addr: u32,
        first: u32,
        second: u32,
    },
    BusBusy,
}

/// Abstract 32-bit word reader for RK3576 OTP (enables host unit testing).
pub(crate) trait OtpWordReader {
    fn read_word(&mut self, word_addr: u32) -> Result<u32, OtpError>;
}

/// Decode Rockchip's 5-bit specification serial number into `(spec_5bit, bin)`.
pub(crate) fn specification_bin(spec_byte: u8) -> (u8, u8) {
    let specification = spec_byte & 0x1f;
    let bin = match specification {
        0x0d => 1,
        0x0a => 2,
        0x13 => 3,
        _ => 0,
    };
    (specification, bin)
}

/// Decode Rockchip's 6-byte `opp-info` calibration tuple for frequency `hz`.
///
/// Format: `[min_mhz_lo, min_mhz_hi, max_mhz_lo, max_mhz_hi, offset_mv, reserved]`.
/// Returns the additive voltage adjustment in microvolts (0 if `hz` is outside
/// the `[min_mhz, max_mhz]` window).
pub(crate) fn opp_info_offset_uv(hz: u64, data: [u8; 6]) -> u32 {
    let minimum_mhz = u64::from(u16::from_le_bytes([data[0], data[1]]));
    let maximum_mhz = u64::from(u16::from_le_bytes([data[2], data[3]]));
    if (minimum_mhz..=maximum_mhz).contains(&(hz / 1_000_000)) {
        u32::from(data[4]).saturating_mul(1000)
    } else {
        0
    }
}

/// Apply Rockchip's 6-byte `opp-info` calibration to `base` uV, clamped to `maximum`.
pub(crate) fn calibrated_voltage(hz: u64, base: u32, maximum: u32, data: [u8; 6]) -> u32 {
    base.saturating_add(opp_info_offset_uv(hz, data))
        .min(maximum)
}

/// Read `SIZE` bytes from the RK3576 non-secure OTP window with a double-read
/// stability check on every 32-bit word.
pub(crate) fn read_bytes_verified<const SIZE: usize>(
    offset: usize,
    length: usize,
    reader: &mut impl OtpWordReader,
) -> Result<[u8; SIZE], OtpError> {
    if length != SIZE {
        return Err(OtpError::InvalidCellLayout);
    }
    let end = offset
        .checked_add(SIZE)
        .filter(|&end| end <= NON_SECURE_WINDOW_BYTES)
        .ok_or(OtpError::OutOfWindow)?;

    let mut value = [0u8; SIZE];
    for word in (offset & !3..end).step_by(4) {
        let word_addr = NON_SECURE_WORD_BASE + (word / 4) as u32;
        let first = reader.read_word(word_addr)?;
        let second = reader.read_word(word_addr)?;
        if first != second {
            return Err(OtpError::UnstableRead {
                word_addr,
                first,
                second,
            });
        }
        let bytes = first.to_le_bytes();
        let start = word.max(offset);
        let stop = (word + 4).min(end);
        value[start - offset..stop - offset].copy_from_slice(&bytes[start - word..stop - word]);
    }
    Ok(value)
}

#[cfg(target_arch = "aarch64")]
static OTP_LOCK: AtomicBool = AtomicBool::new(false);

#[cfg(target_arch = "aarch64")]
struct OtpLockGuard;

#[cfg(target_arch = "aarch64")]
impl OtpLockGuard {
    fn acquire() -> Result<Self, OtpError> {
        for _ in 0..10_000 {
            if OTP_LOCK
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                return Ok(Self);
            }
            busy_wait(Duration::from_micros(10));
        }
        Err(OtpError::BusBusy)
    }
}

#[cfg(target_arch = "aarch64")]
impl Drop for OtpLockGuard {
    fn drop(&mut self) {
        OTP_LOCK.store(false, Ordering::Release);
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) struct Rk3576OtpMmio {
    mmio: MmioRaw,
}

#[cfg(target_arch = "aarch64")]
impl Rk3576OtpMmio {
    pub(crate) fn from_node(otp_node: NodeType<'_>) -> Result<Self, OnProbeError> {
        if !otp_node
            .as_node()
            .compatibles()
            .any(|c| c == "rockchip,rk3576-otp")
        {
            return Err(OnProbeError::other(format!(
                "{} is not compatible with rockchip,rk3576-otp",
                otp_node.name()
            )));
        }
        for clock in clock_lines(otp_node)? {
            clock.enable()?;
        }
        let reg = otp_node
            .regs()
            .into_iter()
            .next()
            .filter(|reg| {
                reg.address.is_multiple_of(4)
                    && reg.size.is_some_and(|size| size >= OTP_MMIO_SIZE as u64)
            })
            .ok_or_else(|| {
                OnProbeError::other(format!("{} has an invalid MMIO resource", otp_node.name()))
            })?;
        let mmio = ioremap_raw(MmioAddr::from(reg.address), OTP_MMIO_SIZE).map_err(|error| {
            OnProbeError::other(format!("{} MMIO mapping: {error:?}", otp_node.name()))
        })?;
        Ok(Self { mmio })
    }

    pub(crate) fn read_cell<const SIZE: usize>(
        &mut self,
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
        let _guard = OtpLockGuard::acquire()
            .map_err(|error| OnProbeError::other(format!("RK3576 OTP lock failed: {error:?}")))?;
        read_bytes_verified(offset as usize, length as usize, self).map_err(|error| match error {
            OtpError::InvalidCellLayout | OtpError::OutOfWindow => {
                OnProbeError::other("RK3576 OTP cell outside non-secure read window")
            }
            OtpError::Timeout => OnProbeError::other("RK3576 OTP read timed out"),
            OtpError::UnstableRead {
                word_addr,
                first,
                second,
            } => OnProbeError::other(format!(
                "RK3576 OTP unstable read at word {word_addr:#x}: {first:#x} != {second:#x}"
            )),
            OtpError::BusBusy => OnProbeError::other("RK3576 OTP controller busy"),
        })
    }
}

#[cfg(target_arch = "aarch64")]
impl OtpWordReader for Rk3576OtpMmio {
    fn read_word(&mut self, word_addr: u32) -> Result<u32, OtpError> {
        self.mmio.write::<u32>(0x84, 2);
        self.mmio.write::<u32>(0x04, (word_addr << 16) | (1 << 8));
        self.mmio.write::<u32>(0x08, 1);
        let mut ready = false;
        for _ in 0..10_000 {
            if self.mmio.read::<u32>(0x84) & 2 != 0 {
                ready = true;
                break;
            }
            busy_wait(Duration::from_micros(1));
        }
        if !ready {
            return Err(OtpError::Timeout);
        }
        let word = self.mmio.read::<u32>(0x20);
        self.mmio.write::<u32>(0x84, 2);
        Ok(word)
    }
}

/// Resolve an `nvmem-cells` / `nvmem-cell-names` entry on `node`.
#[cfg(target_arch = "aarch64")]
pub(crate) fn find_otp_cell<'a>(
    fdt: &'a Fdt,
    node: NodeType<'_>,
    name: &str,
) -> Result<NodeType<'a>, OnProbeError> {
    let index = node
        .as_node()
        .get_property("nvmem-cell-names")
        .and_then(|prop| prop.as_str_iter().position(|value| value == name))
        .ok_or_else(|| {
            OnProbeError::other(format!("OTP cell {name} missing on {}", node.name()))
        })?;
    node.as_node()
        .get_property("nvmem-cells")
        .and_then(|prop| prop.get_u32_iter().nth(index))
        .and_then(|phandle| fdt.get_by_phandle(Phandle::from(phandle)))
        .ok_or_else(|| {
            OnProbeError::other(format!(
                "OTP cell {name} reference missing on {}",
                node.name()
            ))
        })
}

/// Read a single named `nvmem-cell` from an RK3576 OTP provider referenced by `node`.
#[cfg(target_arch = "aarch64")]
pub(crate) fn read_named_cell<const SIZE: usize>(
    fdt: &Fdt,
    node: NodeType<'_>,
    name: &str,
) -> Result<[u8; SIZE], OnProbeError> {
    let cell = find_otp_cell(fdt, node, name)?;
    let otp_node = cell
        .parent()
        .ok_or_else(|| OnProbeError::other(format!("OTP cell {name} lacks parent provider")))?;
    let mut otp = Rk3576OtpMmio::from_node(otp_node)?;
    otp.read_cell(cell)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockOtp {
        words: [u32; 64],
        glitch_on_call: Option<usize>,
        calls: usize,
        timeout_word: Option<u32>,
    }

    impl MockOtp {
        fn from_bytes(bytes: &[u8; NON_SECURE_WINDOW_BYTES]) -> Self {
            let mut words = [0u32; 64];
            for (i, chunk) in bytes.chunks_exact(4).enumerate() {
                words[i] = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
            Self {
                words,
                glitch_on_call: None,
                calls: 0,
                timeout_word: None,
            }
        }
    }

    impl OtpWordReader for MockOtp {
        fn read_word(&mut self, word_addr: u32) -> Result<u32, OtpError> {
            self.calls += 1;
            if self.timeout_word == Some(word_addr) {
                return Err(OtpError::Timeout);
            }
            let idx = (word_addr - NON_SECURE_WORD_BASE) as usize;
            let mut val = self.words[idx];
            if self.glitch_on_call == Some(self.calls) {
                val ^= 0x0001_0000;
            }
            Ok(val)
        }
    }

    #[test]
    fn decodes_specification_bins_and_opp_info_calibration() {
        assert_eq!(specification_bin(0x01), (0x01, 0));
        assert_eq!(specification_bin(0xe1), (0x01, 0));
        assert_eq!(specification_bin(0x0d), (0x0d, 1));
        assert_eq!(specification_bin(0x0a), (0x0a, 2));
        assert_eq!(specification_bin(0x13), (0x13, 3));
        assert_eq!(specification_bin(0x00), (0x00, 0));

        let mut cal = [0u8; 6];
        cal[0..2].copy_from_slice(&1200u16.to_le_bytes());
        cal[2..4].copy_from_slice(&1800u16.to_le_bytes());
        cal[4] = 25;
        assert_eq!(opp_info_offset_uv(1_008_000_000, cal), 0);
        assert_eq!(opp_info_offset_uv(1_200_000_000, cal), 25_000);
        assert_eq!(opp_info_offset_uv(1_800_000_000, cal), 25_000);
        assert_eq!(opp_info_offset_uv(2_016_000_000, cal), 0);
        assert_eq!(
            calibrated_voltage(1_608_000_000, 812_500, 950_000, cal),
            837_500
        );
        assert_eq!(
            calibrated_voltage(1_800_000_000, 937_500, 950_000, cal),
            950_000
        );
    }

    #[test]
    fn reads_unaligned_and_aligned_cells_with_double_read_verification() {
        let mut raw = [0u8; NON_SECURE_WINDOW_BYTES];
        raw[0x08] = 0x01;
        raw[0x36..0x3c].copy_from_slice(&[0xb0, 0x04, 0x08, 0x07, 12, 0]);
        let mut otp = MockOtp::from_bytes(&raw);

        let spec: [u8; 1] = read_bytes_verified(0x08, 1, &mut otp).unwrap();
        assert_eq!(spec, [0x01]);
        assert_eq!(otp.calls, 2);

        let cpul: [u8; 6] = read_bytes_verified(0x36, 6, &mut otp).unwrap();
        assert_eq!(cpul, [0xb0, 0x04, 0x08, 0x07, 12, 0]);
        assert_eq!(otp.calls, 6);
    }

    #[test]
    fn rejects_unstable_read_timeout_and_out_of_window() {
        let raw = [0x5au8; NON_SECURE_WINDOW_BYTES];
        let mut otp = MockOtp::from_bytes(&raw);
        otp.glitch_on_call = Some(2);
        assert!(matches!(
            read_bytes_verified::<1>(0x08, 1, &mut otp),
            Err(OtpError::UnstableRead {
                word_addr: 0x1c2,
                ..
            })
        ));

        let mut otp = MockOtp::from_bytes(&raw);
        otp.timeout_word = Some(0x1c2);
        assert_eq!(
            read_bytes_verified::<1>(0x08, 1, &mut otp),
            Err(OtpError::Timeout)
        );

        assert_eq!(
            read_bytes_verified::<6>(0x30, 4, &mut otp),
            Err(OtpError::InvalidCellLayout)
        );
        assert_eq!(
            read_bytes_verified::<6>(0xfc, 6, &mut otp),
            Err(OtpError::OutOfWindow)
        );
    }
}
