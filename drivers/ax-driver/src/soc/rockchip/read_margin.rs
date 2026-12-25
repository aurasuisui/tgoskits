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

//! Shared RK3576 `volt-mem-read-margin` parser and selector.

use alloc::vec::Vec;

/// A validated `(threshold_uv, margin)` entry from `volt-mem-read-margin`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ReadMarginBand {
    pub threshold_uv: u32,
    pub margin: u32,
}

/// Errors encountered while validating a `volt-mem-read-margin` table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReadMarginError {
    EmptyOrOddCells,
    ZeroThreshold,
    InvalidMargin(u32),
    NonDescendingThreshold,
}

/// Parse and strictly validate a `volt-mem-read-margin` cell slice.
///
/// Mirrors the RK3576 device-tree encoding (`<855000 1, 765000 2, 675000 3, 495000 4>`):
/// - non-empty even number of cells (`(threshold_uv, margin)` pairs),
/// - positive strictly descending `threshold_uv`,
/// - `margin` strictly within `1..=4`.
pub(crate) fn parse_read_margin_table(
    cells: &[u32],
) -> Result<Vec<ReadMarginBand>, ReadMarginError> {
    let (pairs, remainder) = cells.as_chunks::<2>();
    if pairs.is_empty() || !remainder.is_empty() {
        return Err(ReadMarginError::EmptyOrOddCells);
    }

    let mut bands = Vec::with_capacity(pairs.len());
    let mut previous_uv: Option<u32> = None;
    for &[threshold_uv, margin] in pairs {
        if threshold_uv == 0 {
            return Err(ReadMarginError::ZeroThreshold);
        }
        if !(1..=4).contains(&margin) {
            return Err(ReadMarginError::InvalidMargin(margin));
        }
        if previous_uv.is_some_and(|prev| prev <= threshold_uv) {
            return Err(ReadMarginError::NonDescendingThreshold);
        }
        previous_uv = Some(threshold_uv);
        bands.push(ReadMarginBand {
            threshold_uv,
            margin,
        });
    }
    Ok(bands)
}

/// Select the SRAM read-margin level for `voltage_uv` from a validated table.
pub(crate) fn select_read_margin_from_bands(
    bands: &[ReadMarginBand],
    voltage_uv: u32,
) -> Option<u32> {
    bands
        .iter()
        .find(|band| voltage_uv >= band.threshold_uv)
        .map(|band| band.margin)
}

/// Validate `cells` and select the SRAM read-margin level for `voltage_uv`.
pub(crate) fn select_read_margin(cells: &[u32], voltage_uv: u32) -> Option<u32> {
    let bands = parse_read_margin_table(cells).ok()?;
    select_read_margin_from_bands(&bands, voltage_uv)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROCK4D_CPU_MARGINS: [u32; 8] = [855_000, 1, 765_000, 2, 675_000, 3, 495_000, 4];

    #[test]
    fn parses_rock4d_margin_table_and_boundaries() {
        let bands = parse_read_margin_table(&ROCK4D_CPU_MARGINS).unwrap();
        assert_eq!(bands.len(), 4);
        assert_eq!(select_read_margin_from_bands(&bands, 950_000), Some(1));
        assert_eq!(select_read_margin_from_bands(&bands, 855_000), Some(1));
        assert_eq!(select_read_margin_from_bands(&bands, 854_999), Some(2));
        assert_eq!(select_read_margin_from_bands(&bands, 850_000), Some(2));
        assert_eq!(select_read_margin_from_bands(&bands, 800_000), Some(2));
        assert_eq!(select_read_margin_from_bands(&bands, 765_000), Some(2));
        assert_eq!(select_read_margin_from_bands(&bands, 764_999), Some(3));
        assert_eq!(select_read_margin_from_bands(&bands, 675_000), Some(3));
        assert_eq!(select_read_margin_from_bands(&bands, 495_000), Some(4));
        assert_eq!(select_read_margin_from_bands(&bands, 494_999), None);
    }

    #[test]
    fn rejects_malformed_margin_tables() {
        assert_eq!(
            parse_read_margin_table(&[]),
            Err(ReadMarginError::EmptyOrOddCells)
        );
        assert_eq!(
            parse_read_margin_table(&[855_000, 1, 765_000]),
            Err(ReadMarginError::EmptyOrOddCells)
        );
        assert_eq!(
            parse_read_margin_table(&[0, 1]),
            Err(ReadMarginError::ZeroThreshold)
        );
        assert_eq!(
            parse_read_margin_table(&[855_000, 0]),
            Err(ReadMarginError::InvalidMargin(0))
        );
        assert_eq!(
            parse_read_margin_table(&[855_000, 5]),
            Err(ReadMarginError::InvalidMargin(5))
        );
        assert_eq!(
            parse_read_margin_table(&[765_000, 2, 855_000, 1]),
            Err(ReadMarginError::NonDescendingThreshold)
        );
        assert_eq!(
            parse_read_margin_table(&[855_000, 1, 855_000, 2]),
            Err(ReadMarginError::NonDescendingThreshold)
        );
        assert_eq!(select_read_margin(&[765_000, 2, 855_000, 1], 850_000), None);
    }
}
