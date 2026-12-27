use alloc::vec::Vec;

use nb::block;

use crate::{Transport, err::ScmiError, protocol::FuturePoll};

/// Clock protocol message IDs.
const PROTOCOL_ATTRIBUTES: u8 = 0x1;
const PROTOCOL_CLOCK_ATTRIBUTES: u8 = 0x3;
const PROTOCOL_DESCRIBE_RATES: u8 = 0x4;
const PROTOCOL_RATE_SET: u8 = 0x5;
const PROTOCOL_RATE_GET: u8 = 0x6;
const PROTOCOL_CONFIG_SET: u8 = 0x7;

const ATTRIBUTES_CLOCK_ENABLE: u32 = 1 << 0;
/// Maximum response bytes requested for a single `CLOCK_DESCRIBE_RATES` page.
const DESCRIBE_RATES_RX_HINT: usize = 128;
/// Upper bound on pagination iterations to guard against misbehaving firmware.
const MAX_DESCRIBE_RATE_PAGES: usize = 64;

/// SCMI Clock protocol client (protocol ID 0x14).
///
/// Provides clock enable/disable, rate query/set, and attribute discovery.
pub struct Clock<T: Transport> {
    protocol: super::Protocol<T>,
    num_clocks: u16,
    max_async_req: u8,
}

/// Attributes returned by `CLOCK_ATTRIBUTES` (message ID 0x3).
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ClockAttributes {
    /// Whether the clock is currently enabled.
    pub enabled: bool,
    /// Whether the clock supports rate-changed notifications.
    pub rate_changed_notifications: bool,
    /// Clock name (up to 16 bytes, ASCII, trailing NULs stripped).
    pub name: Vec<u8>,
}

/// Rate entry returned by `CLOCK_DESCRIBE_RATES` (message ID 0x4).
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum RateInfo {
    /// A single discrete rate in Hz.
    Discrete(u64),
    /// A linear range: `(min, max, step)` in Hz. When `step == 0`, any rate in
    /// `[min, max]` is valid.
    Range { min: u64, max: u64, step: u64 },
}

/// One decoded page of a `CLOCK_DESCRIBE_RATES` response.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct DescribedRatesPage {
    /// Rate entries decoded from this page.
    pub rates: Vec<RateInfo>,
    /// Number of discrete rates still remaining on the platform after this page.
    pub remaining: u16,
    /// True when the response used the SCMI triplet range format.
    pub is_range: bool,
}

fn parse_rate_u64(bytes: &[u8]) -> Result<u64, ScmiError> {
    let raw: [u8; 8] = bytes.try_into().map_err(|_| ScmiError::ProtocolError)?;
    let low = u64::from(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]));
    let high = u64::from(u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]));
    Ok(low | (high << 32))
}

fn parse_describe_rates_payload(rx: &[u8]) -> Result<DescribedRatesPage, ScmiError> {
    if rx.len() < 4 {
        return Err(ScmiError::ProtocolError);
    }
    let flags = u32::from_le_bytes([rx[0], rx[1], rx[2], rx[3]]);
    // ARM SCMI spec (CLOCK_DESCRIBE_RATES `num_rates_flags`):
    // - bits[11:0]  = number of rate entries returned in this response
    // - bit[12]     = format (0 = discrete 8-byte rates, 1 = 3x8-byte [min, max, step])
    // - bits[15:13] = reserved
    // - bits[31:16] = number of remaining rates
    let returned_count = (flags & 0x0FFF) as usize;
    let is_range = ((flags >> 12) & 0x1) != 0;
    let remaining = ((flags >> 16) & 0xFFFF) as u16;

    let required_bytes = returned_count
        .checked_mul(8)
        .and_then(|bytes| bytes.checked_add(4))
        .ok_or(ScmiError::ProtocolError)?;
    if rx.len() < required_bytes {
        return Err(ScmiError::ProtocolError);
    }

    if is_range {
        if returned_count != 3 || remaining != 0 {
            return Err(ScmiError::ProtocolError);
        }
        let min = parse_rate_u64(&rx[4..12])?;
        let max = parse_rate_u64(&rx[12..20])?;
        let step = parse_rate_u64(&rx[20..28])?;
        if min > max {
            return Err(ScmiError::ProtocolError);
        }
        return Ok(DescribedRatesPage {
            rates: alloc::vec![RateInfo::Range { min, max, step }],
            remaining: 0,
            is_range: true,
        });
    }

    let mut rates = Vec::with_capacity(returned_count);
    for i in 0..returned_count {
        let off = 4 + i * 8;
        rates.push(RateInfo::Discrete(parse_rate_u64(&rx[off..off + 8])?));
    }
    Ok(DescribedRatesPage {
        rates,
        remaining,
        is_range: false,
    })
}

impl<T: Transport> Clock<T> {
    /// SCMI Clock protocol identifier.
    pub const PROTOCOL_ID: u8 = 0x14;

    pub(crate) fn new(protocol: super::Protocol<T>) -> Self {
        Self {
            protocol,
            num_clocks: 0,
            max_async_req: 0,
        }
    }

    /// Initialise the protocol by querying version and attributes.
    pub(crate) fn init(&mut self) {
        {
            let mut version_fur = self.protocol.version();
            let version = block!(version_fur.poll_completion()).unwrap();
            debug!("Clock Protocol version: {}.{}", version.0, version.1);
        }
        self.protocol_attributes().unwrap();
    }

    /// Number of clocks discovered during [`init`](Self::init).
    pub fn num_clocks(&self) -> u16 {
        self.num_clocks
    }

    fn protocol_attributes(&mut self) -> Result<(), ScmiError> {
        let xfer = super::Xfer::new(PROTOCOL_ATTRIBUTES, 4);
        let mut res = self.protocol.do_xfer(xfer, |xfer| {
            if xfer.rx.len() < 4 {
                return Err(ScmiError::ProtocolError);
            }
            let mut buff = [0u8; 4];
            buff[..4].copy_from_slice(&xfer.rx[..4]);
            Ok(buff)
        });
        let res = block!(res.poll_completion())?;
        let num_clocks = u16::from_le_bytes([res[0], res[1]]);
        let max_async_req = res[2];
        self.max_async_req = max_async_req;
        self.num_clocks = num_clocks;
        debug!(
            "Clock Protocol Attributes: num_clocks={}, max_async_req={}",
            num_clocks, max_async_req
        );
        Ok(())
    }

    /// Query attributes of a specific clock (message ID 0x3).
    pub fn clock_attributes(&mut self, clk_id: u32) -> Result<ClockAttributes, ScmiError> {
        let mut xfer = super::Xfer::new(PROTOCOL_CLOCK_ATTRIBUTES, 20);
        xfer.tx.extend_from_slice(&clk_id.to_le_bytes());
        let mut res = self.protocol.do_xfer(xfer, |xfer| {
            if xfer.rx.len() < 20 {
                return Err(ScmiError::ProtocolError);
            }
            let attr = u32::from_le_bytes([xfer.rx[0], xfer.rx[1], xfer.rx[2], xfer.rx[3]]);
            let enabled = (attr & ATTRIBUTES_CLOCK_ENABLE) != 0;
            let rate_changed_notifications = (attr & (1 << 1)) != 0;
            let mut name = Vec::with_capacity(16);
            name.extend_from_slice(&xfer.rx[4..20]);
            while name.last() == Some(&0) {
                name.pop();
            }
            Ok(ClockAttributes {
                enabled,
                rate_changed_notifications,
                name,
            })
        });
        block!(res.poll_completion())
    }

    /// Describe one page of rates supported by a clock (message ID 0x4).
    pub fn describe_rates_page(
        &mut self,
        clk_id: u32,
        rate_index: u32,
    ) -> Result<DescribedRatesPage, ScmiError> {
        let mut xfer = super::Xfer::new(PROTOCOL_DESCRIBE_RATES, DESCRIBE_RATES_RX_HINT);
        xfer.tx.extend_from_slice(&clk_id.to_le_bytes());
        xfer.tx.extend_from_slice(&rate_index.to_le_bytes());
        let mut res = self
            .protocol
            .do_xfer(xfer, |xfer| parse_describe_rates_payload(&xfer.rx));
        block!(res.poll_completion())
    }

    /// Describe the rates supported by a clock starting at `rate_index` (message ID 0x4).
    ///
    /// Returns a list of [`RateInfo`] entries from that single page. Use
    /// [`describe_all_rates`](Self::describe_all_rates) to collect every page.
    pub fn describe_rates(
        &mut self,
        clk_id: u32,
        rate_index: u32,
    ) -> Result<Vec<RateInfo>, ScmiError> {
        Ok(self.describe_rates_page(clk_id, rate_index)?.rates)
    }

    /// Fetch every rate advertised by a clock across all `CLOCK_DESCRIBE_RATES` pages.
    pub fn describe_all_rates(&mut self, clk_id: u32) -> Result<Vec<RateInfo>, ScmiError> {
        let mut all = Vec::new();
        let mut next_index = 0u32;
        for _ in 0..MAX_DESCRIBE_RATE_PAGES {
            let page = self.describe_rates_page(clk_id, next_index)?;
            let count = page.rates.len();
            all.extend(page.rates);
            if page.is_range || page.remaining == 0 {
                return Ok(all);
            }
            if count == 0 {
                return Err(ScmiError::ProtocolError);
            }
            let advance = u32::try_from(count).map_err(|_| ScmiError::ProtocolError)?;
            next_index = next_index
                .checked_add(advance)
                .ok_or(ScmiError::ProtocolError)?;
        }
        Err(ScmiError::ProtocolError)
    }

    /// Enable a clock (message ID 0x7, config = 1).
    pub fn clk_enable(&mut self, clk_id: u32) -> Result<(), ScmiError> {
        self.clock_config_set(clk_id, ATTRIBUTES_CLOCK_ENABLE)
    }

    /// Disable a clock (message ID 0x7, config = 0).
    pub fn clk_disable(&mut self, clk_id: u32) -> Result<(), ScmiError> {
        self.clock_config_set(clk_id, 0)
    }

    /// Get the current clock rate in Hz (message ID 0x6).
    pub fn rate_get(&mut self, clk_id: u32) -> Result<u64, ScmiError> {
        let mut xfer = super::Xfer::new(PROTOCOL_RATE_GET, 8);
        xfer.tx.extend_from_slice(&clk_id.to_le_bytes());
        let mut res = self
            .protocol
            .do_xfer(xfer, |xfer| parse_rate_u64(xfer.rx.get(..8).unwrap_or(&[])));
        block!(res.poll_completion())
    }

    /// Set the clock rate in Hz (message ID 0x5).
    pub fn rate_set(&mut self, clk_id: u32, rate: u64) -> Result<(), ScmiError> {
        let mut xfer = super::Xfer::new(PROTOCOL_RATE_SET, 0);
        // flags = 0 (sync, round nearest)
        xfer.tx.extend_from_slice(&0u32.to_le_bytes());
        xfer.tx.extend_from_slice(&clk_id.to_le_bytes());
        xfer.tx.extend_from_slice(&(rate as u32).to_le_bytes());
        xfer.tx
            .extend_from_slice(&((rate >> 32) as u32).to_le_bytes());
        let mut res = self.protocol.do_xfer(xfer, |_| Ok(()));
        block!(res.poll_completion())
    }

    fn clock_config_set(&mut self, clk_id: u32, config: u32) -> Result<(), ScmiError> {
        let mut xfer = super::Xfer::new(PROTOCOL_CONFIG_SET, 0);
        xfer.tx.extend_from_slice(&clk_id.to_le_bytes());
        xfer.tx.extend_from_slice(&config.to_le_bytes());
        let mut res = self.protocol.do_xfer(xfer, |_| Ok(()));
        block!(res.poll_completion())
    }
}

#[cfg(test)]
mod tests {
    use alloc::{collections::VecDeque, vec};
    use core::ptr::NonNull;

    use super::*;
    use crate::{Scmi, Shmem, Xfer};

    struct MockTransport {
        responses: VecDeque<(i32, Vec<u8>)>,
        seen_tx: Vec<(u8, Vec<u8>)>,
    }

    impl MockTransport {
        fn new(responses: impl IntoIterator<Item = (i32, Vec<u8>)>) -> Self {
            Self {
                responses: responses.into_iter().collect(),
                seen_tx: Vec::new(),
            }
        }
    }

    impl Transport for MockTransport {
        const MAX_MSG: usize = 8;
        const MAX_MSG_SIZE: usize = 128;
        const SYNC_CMDS_COMPLETED_ON_RET: bool = true;

        fn chan_available(&self, _idx: usize) -> bool {
            true
        }

        fn no_completion_irq(&self) -> bool {
            true
        }

        fn send_message(&mut self, _shmem: &mut Shmem, xfer: &Xfer) -> Result<(), ScmiError> {
            self.seen_tx.push((xfer.hdr.id, xfer.tx.clone()));
            Ok(())
        }

        fn fetch_response(&mut self, _shmem: &mut Shmem, xfer: &mut Xfer) -> Result<(), ScmiError> {
            let (status, payload) = self.responses.pop_front().ok_or(ScmiError::ProtocolError)?;
            xfer.hdr.status = status as u32;
            xfer.hdr.to_result()?;
            xfer.rx = payload;
            Ok(())
        }
    }

    fn push_rate(buf: &mut Vec<u8>, hz: u64) {
        buf.extend_from_slice(&(hz as u32).to_le_bytes());
        buf.extend_from_slice(&((hz >> 32) as u32).to_le_bytes());
    }

    fn discrete_page(rates: &[u64], remaining: u16) -> Vec<u8> {
        let flags = (rates.len() as u32 & 0x0FFF) | (u32::from(remaining) << 16);
        let mut buf = Vec::with_capacity(4 + rates.len() * 8);
        buf.extend_from_slice(&flags.to_le_bytes());
        for &hz in rates {
            push_rate(&mut buf, hz);
        }
        buf
    }

    fn range_page(min: u64, max: u64, step: u64) -> Vec<u8> {
        let flags = 3u32 | (1u32 << 12);
        let mut buf = Vec::with_capacity(28);
        buf.extend_from_slice(&flags.to_le_bytes());
        push_rate(&mut buf, min);
        push_rate(&mut buf, max);
        push_rate(&mut buf, step);
        buf
    }

    fn with_mock_clock(
        responses: impl IntoIterator<Item = (i32, Vec<u8>)>,
        f: impl FnOnce(&mut Clock<MockTransport>),
    ) {
        let mut mem = [0u32; 64];
        let ptr = NonNull::new(mem.as_mut_ptr().cast::<u8>()).unwrap();
        let shmem = unsafe { Shmem::new(ptr, 0, core::mem::size_of_val(&mem)) };
        let scmi = Scmi::new(MockTransport::new(responses), shmem);
        let mut clk = scmi.protocol_clk_no_init();
        f(&mut clk);
    }

    #[test]
    fn describe_all_rates_paginates_eight_byte_discrete_rates_including_64bit() {
        let page0 = discrete_page(&[528_000_000, 1_068_000_000, 1_560_000_000], 2);
        let page1 = discrete_page(&[2_736_000_000, 5_000_000_000], 0);
        with_mock_clock([(0, page0), (0, page1)], |clk| {
            let rates = clk.describe_all_rates(550).unwrap();
            // SAFETY: the synchronous mock has completed both transfers and
            // this test owns the only clock client. No re-entry is possible.
            let data = unsafe { clk.protocol.data.lock_raw() };
            assert_eq!(
                data.transport.seen_tx,
                [0_u32, 3]
                    .map(|index| (0x04, [550_u32.to_le_bytes(), index.to_le_bytes()].concat()))
            );
            assert_eq!(
                rates,
                vec![
                    RateInfo::Discrete(528_000_000),
                    RateInfo::Discrete(1_068_000_000),
                    RateInfo::Discrete(1_560_000_000),
                    RateInfo::Discrete(2_736_000_000),
                    RateInfo::Discrete(5_000_000_000),
                ]
            );
        });
    }

    #[test]
    fn describe_rates_parses_linear_range_triplet() {
        let payload = range_page(408_000_000, 2_208_000_000, 24_000_000);
        with_mock_clock([(0, payload)], |clk| {
            let rates = clk.describe_all_rates(0x0b).unwrap();
            assert_eq!(
                rates,
                vec![RateInfo::Range {
                    min: 408_000_000,
                    max: 2_208_000_000,
                    step: 24_000_000,
                }]
            );
        });
    }

    #[test]
    fn describe_rates_rejects_truncated_payload_bad_range_and_zero_progress() {
        // Claims 2 discrete rates (needs 20 bytes) but delivers 12 bytes.
        let mut truncated = discrete_page(&[528_000_000, 1_068_000_000], 0);
        truncated.truncate(12);
        assert_eq!(
            parse_describe_rates_payload(&truncated),
            Err(ScmiError::ProtocolError)
        );

        // Inverted linear range min > max.
        let bad_range = range_page(2_000_000_000, 1_000_000_000, 100_000_000);
        assert_eq!(
            parse_describe_rates_payload(&bad_range),
            Err(ScmiError::ProtocolError)
        );

        // Zero returned with non-zero remaining must abort instead of looping forever.
        let stalled = discrete_page(&[], 3);
        with_mock_clock([(0, stalled)], |clk| {
            assert_eq!(clk.describe_all_rates(0x226), Err(ScmiError::ProtocolError));
        });
    }

    #[test]
    fn clock_attributes_decodes_name_and_rejects_short_response() {
        let mut payload = vec![0u8; 20];
        payload[0..4].copy_from_slice(&0b11u32.to_le_bytes());
        payload[4..11].copy_from_slice(b"clk_ddr");
        with_mock_clock([(0, payload), (0, vec![0u8; 12])], |clk| {
            let attr = clk.clock_attributes(0x226).unwrap();
            assert!(attr.enabled);
            assert!(attr.rate_changed_notifications);
            assert_eq!(attr.name, b"clk_ddr");
            assert_eq!(clk.clock_attributes(0x226), Err(ScmiError::ProtocolError));
        });
    }
}
