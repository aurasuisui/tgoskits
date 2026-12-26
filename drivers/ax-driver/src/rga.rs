use alloc::vec::Vec;
use core::ptr::NonNull;

use ax_sync::RawSpinLock;
use log::{info, warn};
use rdrive::{
    probe::{OnProbeError, fdt::Phandle},
    register::{FdtInfo, ProbeFdt},
};
pub use rockchip_rga::RgaHardwareVersion;
use rockchip_rga::{RgaCoreConfig, RgaCoreResource, RgaVersion, RockchipRga};

use crate::mmio::iomap;

/// Immutable RGA2 hardware version registers captured once during FDT probe.
/// Reading from this cache avoids contending on per-device `RockchipRga`
/// execution locks while `BLIT_SYNC` jobs are running.
static PROBED_RGA2_VERSIONS: RawSpinLock<Vec<RgaHardwareVersion>> = RawSpinLock::new(Vec::new());

fn record_probed_rga2_versions(versions: impl IntoIterator<Item = RgaHardwareVersion>) {
    let mut cache = PROBED_RGA2_VERSIONS.lock();
    cache.extend(versions);
}

/// Return the hardware version descriptors of all probed RGA2 cores without
/// acquiring any `RockchipRga` execution lock.
pub fn probed_rga2_versions() -> Vec<RgaHardwareVersion> {
    PROBED_RGA2_VERSIONS.lock().clone()
}

const RK_MMU_DTE_ADDR: usize = 0x00;
const RK_MMU_STATUS: usize = 0x04;
const RK_MMU_COMMAND: usize = 0x08;
const RK_MMU_INT_MASK: usize = 0x1c;
const RK_MMU_CMD_DISABLE_PAGING: u32 = 1;
const RK_MMU_CMD_FORCE_RESET: u32 = 6;

crate::model_register!(
    name: "Rockchip RGA",
    level: ProbeLevel::PostKernel,
    priority: ProbePriority::DEFAULT,
    // Match RK3588 (`rga3_core0/1`, `rga2_core0`) and RK3576 (`rockchip,rga2`, dual RGA2-Pro cores).
    // rdrive probes each matching FDT node independently, so each RGA2 core registers cleanly.
    probe_kinds: &[
        ProbeKind::Fdt {
            compatibles: &[
                "rockchip,rga3_core0",
                "rockchip,rga3_core1",
                "rockchip,rga2_core0",
                "rockchip,rga2",
            ],
            on_probe: probe
        }
    ],
);

fn probe(probe: ProbeFdt<'_>) -> Result<(), OnProbeError> {
    let (info, plat_dev) = probe.into_parts();
    let config = detect_core_config(&info)
        .ok_or_else(|| OnProbeError::other("unsupported Rockchip RGA compatible string"))?;

    // Bring up RGA2 cores only. RGA3's clock tree / reset / real version-register offset are
    // unverified and deferred, so skip RGA3 cores before any MMIO access.
    if config.version == RgaVersion::Rga3 {
        info!(
            "RGA3 core (index {}) probe deferred; skipping (RGA2-only bring-up)",
            config.core_index
        );
        return Ok(());
    }

    // Bring the RGA2 core onto the bus BEFORE any MMIO: RgaCore::new reads the version register
    // at base+0x28, which raises a synchronous external abort if the bus-interface clocks are
    // still gated (U-Boot leaves the RGA clocks off at handoff). Power the domain, ungate
    // aclk/hclk/clk, deassert optional resets, and bypass any companion IOMMU v2 bank.
    let result = bring_up_core(
        || enable_power(&info),
        || enable_rga2_clocks(&info),
        || deassert_rga2_resets(&info),
        || bypass_companion_iommu(&info),
        || {
            let irq = crate::binding_info_from_fdt(&info)?.irq_num();

            let mut resources = Vec::new();
            for reg in info.node.regs() {
                let start_raw = reg.address as usize;
                let size_raw = reg.size.unwrap_or(0) as usize;
                let (start, size, offset) = checked_window(start_raw, size_raw, 0x2c)?;
                // SAFETY: `start`/`size` are a page-aligned MMIO window from the FDT `reg`; iomap maps it and `offset` is within it.
                let base = unsafe { iomap(start, size)?.add(offset) };
                resources.push(RgaCoreResource {
                    base,
                    size: size_raw,
                    irq,
                    config,
                });
            }

            if resources.is_empty() {
                return Err(OnProbeError::other("RGA2 missing register window"));
            }
            let dma = axklib::dma::device(dma_api::DmaDeviceInfo::new(
                dma_api::DmaDomainId::Direct,
                crate::binding_resolver::dma_coherency_from_fdt(&info),
                dma_api::DmaConstraints::new(u32::MAX as u64),
            ));
            let rga = RockchipRga::new(&resources, dma);
            let core_count = rga.core_count();
            let version = rga.cores().first().map(|c| c.version());
            record_probed_rga2_versions(
                rga.cores()
                    .iter()
                    .filter(|c| c.config().version == RgaVersion::Rga2)
                    .map(|c| c.version()),
            );
            plat_dev.register(rga);
            info!(
                "RGA registered: core_index={} cores={core_count} version={version:?}",
                config.core_index
            );
            Ok(())
        },
    );
    if let Err(err) = &result {
        warn!("RGA2 core {} unavailable: {err}", config.core_index);
    }
    result
}

// Keep all register reads that identify a core, DMA construction, and
// publication behind the same per-core admission boundary.
fn bring_up_core(
    power: impl FnOnce() -> Result<(), OnProbeError>,
    clocks: impl FnOnce() -> Result<(), OnProbeError>,
    resets: impl FnOnce() -> Result<(), OnProbeError>,
    bypass: impl FnOnce() -> Result<(), OnProbeError>,
    publish: impl FnOnce() -> Result<(), OnProbeError>,
) -> Result<(), OnProbeError> {
    power()?;
    clocks()?;
    resets()?;
    bypass()?;
    publish()
}

fn enable_power(info: &FdtInfo<'_>) -> Result<(), OnProbeError> {
    // Both supported DTs describe their own domain. A missing provider
    // cannot be replaced with a fixed selector from a different SoC.
    let domains = info.power_domain_lines()?;
    if domains.is_empty() {
        return Err(OnProbeError::other("RGA2 missing power domain"));
    }
    for domain in domains {
        domain.power_on()?;
    }
    Ok(())
}

fn enable_rga2_clocks(info: &FdtInfo<'_>) -> Result<(), OnProbeError> {
    let clocks = info.clock_lines()?;
    if clocks.len() < 3 {
        return Err(OnProbeError::other("RGA2 requires bus and core clocks"));
    }
    for clock in clocks {
        clock.enable()?;
    }
    Ok(())
}

fn deassert_rga2_resets(info: &FdtInfo<'_>) -> Result<(), OnProbeError> {
    if info.node.as_node().get_property("resets").is_none() {
        return Ok(());
    }
    let resets = info.reset_lines()?;
    if resets.is_empty() {
        return Err(OnProbeError::other(
            "RGA2 resets property has no reset lines",
        ));
    }
    for reset in resets {
        reset.deassert()?;
    }
    Ok(())
}

fn bypass_companion_iommu(info: &FdtInfo<'_>) -> Result<(), OnProbeError> {
    let node = info.node.as_node();
    let Some(prop) = node.get_property("iommus") else {
        // RK3588 rga2_core0 is a direct master. The generic RGA2 nodes
        // on RK3576 require a companion v2 MMU even in direct DMA mode.
        return if node.compatibles().any(|s| s == "rockchip,rga2_core0") {
            Ok(())
        } else {
            Err(OnProbeError::other("RGA2 missing required IOMMU"))
        };
    };
    // The supported binding is exactly one phandle with zero specifier cells.
    let mmu = prop
        .get_u32()
        .filter(|id| *id != 0 && *id != u32::MAX)
        .and_then(|id| info.get_by_phandle(Phandle::from(id)))
        .ok_or_else(|| OnProbeError::other("RGA2 invalid IOMMU phandle"))?;
    let mmu_node = mmu.as_node();
    if !mmu_node.compatibles().any(|s| s == "rockchip,iommu-v2")
        || mmu_node
            .get_property("#iommu-cells")
            .and_then(|p| p.get_u32())
            != Some(0)
        || mmu_node
            .get_property("status")
            .is_some_and(|p| !matches!(p.as_str(), Some("okay" | "ok")))
    {
        return Err(OnProbeError::other("RGA2 unsupported or disabled IOMMU"));
    }
    let mut found = false;
    for reg in mmu.regs() {
        let (start, size, offset) = checked_window(
            reg.address as usize,
            reg.size.unwrap_or(0) as usize,
            RK_MMU_INT_MASK + 4,
        )?;
        let page = iomap(start, size)?;
        // SAFETY: checked_window validates a word-aligned bank covering every
        // register through INT_MASK. The returned device mapping covers it and
        // this probe owns the bank until direct DMA becomes visible.
        let bank = unsafe { page.add(offset) };
        bypass_iommu_bank(&mut MappedBank(bank))?;
        found = true;
    }
    if !found {
        return Err(OnProbeError::other("RGA2 missing IOMMU bank"));
    }
    Ok(())
}

trait BankIo {
    fn read(&mut self, offset: usize) -> u32;
    fn write(&mut self, offset: usize, value: u32);
    fn delay_us(&mut self);
}

struct MappedBank(NonNull<u8>);

impl BankIo for MappedBank {
    fn read(&mut self, offset: usize) -> u32 {
        assert!(offset <= RK_MMU_INT_MASK && offset.is_multiple_of(4));
        // SAFETY: the bank constructor checked the entire register window.
        unsafe { self.0.as_ptr().add(offset).cast::<u32>().read_volatile() }
    }

    fn write(&mut self, offset: usize, value: u32) {
        assert!(offset <= RK_MMU_INT_MASK && offset.is_multiple_of(4));
        // SAFETY: as for read, the bank is exclusively used by this probe.
        unsafe {
            self.0
                .as_ptr()
                .add(offset)
                .cast::<u32>()
                .write_volatile(value)
        }
    }

    fn delay_us(&mut self) {
        axklib::time::busy_wait(core::time::Duration::from_micros(1));
    }
}

// Linux rockchip-iommu checks a writable nonzero DTE_ADDR before
// FORCE_RESET, then waits for hardware to clear it. Unrelated STATUS bits
// (e.g. idle) are not evidence that paging is still enabled.
fn bypass_iommu_bank(io: &mut impl BankIo) -> Result<(), OnProbeError> {
    const DTE_PROBE: u32 = 0xcafe_b000;
    const PAGING: u32 = 1;
    const TIMEOUT_US: usize = 1000;
    io.write(RK_MMU_COMMAND, RK_MMU_CMD_DISABLE_PAGING);
    let wait_clear = |io: &mut dyn BankIo, reg, mask, error| {
        for _ in 0..TIMEOUT_US {
            if io.read(reg) & mask == 0 {
                return Ok(());
            }
            io.delay_us();
        }
        Err(OnProbeError::other(error))
    };
    wait_clear(io, RK_MMU_STATUS, PAGING, "RGA2 paging disable timeout")?;
    io.write(RK_MMU_DTE_ADDR, DTE_PROBE);
    if io.read(RK_MMU_DTE_ADDR) != DTE_PROBE {
        return Err(OnProbeError::other("RGA2 IOMMU DTE readback failed"));
    }
    io.write(RK_MMU_COMMAND, RK_MMU_CMD_FORCE_RESET);
    wait_clear(io, RK_MMU_DTE_ADDR, u32::MAX, "RGA2 IOMMU reset timeout")?;
    io.write(RK_MMU_COMMAND, RK_MMU_CMD_DISABLE_PAGING);
    wait_clear(io, RK_MMU_STATUS, PAGING, "RGA2 paging enabled after reset")?;
    io.write(RK_MMU_INT_MASK, 0);
    Ok(())
}

fn checked_window(
    start: usize,
    size: usize,
    min_size: usize,
) -> Result<(usize, usize, usize), OnProbeError> {
    if start == 0
        || !start.is_multiple_of(4)
        || size < min_size
        || start
            .checked_add(size)
            .and_then(|end| end.checked_add(0xfff))
            .is_none()
    {
        return Err(OnProbeError::other("invalid RGA2 MMIO window"));
    }
    Ok(page_aligned_region(start, size))
}

fn core_index_for_generic_rga2(
    node_name: &str,
    irq_name: Option<&str>,
    base_addr: Option<u64>,
) -> u8 {
    if let Some(name) = irq_name {
        if name.contains("core1") {
            return 1;
        }
        if name.contains("core0") {
            return 0;
        }
    }
    if node_name.contains("27930000") || base_addr == Some(0x2793_0000) {
        return 1;
    }
    0
}

fn detect_core_config(info: &FdtInfo<'_>) -> Option<RgaCoreConfig> {
    for compatible in info.node.as_node().compatibles() {
        match compatible {
            "rockchip,rga3_core0" => return Some(RgaCoreConfig::rga3(0)),
            "rockchip,rga3_core1" => return Some(RgaCoreConfig::rga3(1)),
            "rockchip,rga2_core0" => return Some(RgaCoreConfig::rga2(0)),
            "rockchip,rga2" => {
                let irq_name = info
                    .node
                    .as_node()
                    .get_property("interrupt-names")
                    .and_then(|prop| prop.as_str_iter().next());
                let base_addr = info.node.regs().into_iter().next().map(|r| r.address);
                let idx = core_index_for_generic_rga2(info.node.name(), irq_name, base_addr);
                return Some(RgaCoreConfig::rga2(idx));
            }
            _ => {}
        }
    }
    None
}

fn page_aligned_region(start_raw: usize, size_raw: usize) -> (usize, usize, usize) {
    let page_size = 0x1000;
    let start = start_raw & !(page_size - 1);
    let offset = start_raw - start;
    let end = (start_raw + size_raw + page_size - 1) & !(page_size - 1);
    (start, end - start, offset)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_core_never_reaches_publication_or_blocks_its_peer() {
        #[derive(Copy, Clone, PartialEq, Eq, Debug)]
        enum Fault {
            Provider,
            Power,
            Clock,
            Reset,
            Reference,
            Map,
            Paging,
            Dte,
            Timeout,
            PagingAfterReset,
            None,
        }
        struct Bank {
            fault: Fault,
            dte: u32,
            reset: bool,
            masked: bool,
        }
        impl BankIo for Bank {
            fn read(&mut self, offset: usize) -> u32 {
                match offset {
                    RK_MMU_STATUS => {
                        8 | u32::from(
                            self.fault == Fault::Paging
                                || (self.reset && self.fault == Fault::PagingAfterReset),
                        )
                    }
                    RK_MMU_DTE_ADDR => self.dte,
                    _ => panic!("unexpected MMIO read"),
                }
            }
            fn write(&mut self, offset: usize, value: u32) {
                match (offset, value) {
                    (RK_MMU_COMMAND, RK_MMU_CMD_DISABLE_PAGING) => {}
                    (RK_MMU_DTE_ADDR, value) => {
                        assert_ne!(self.fault, Fault::Paging);
                        if self.fault != Fault::Dte {
                            self.dte = value;
                        }
                    }
                    (RK_MMU_COMMAND, RK_MMU_CMD_FORCE_RESET) => {
                        assert_ne!(self.dte, 0);
                        self.reset = true;
                        if self.fault != Fault::Timeout {
                            self.dte = 0;
                        }
                    }
                    (RK_MMU_INT_MASK, 0) => self.masked = true,
                    _ => panic!("unexpected MMIO write"),
                }
            }
            fn delay_us(&mut self) {}
        }

        for failure in [
            Fault::Provider,
            Fault::Power,
            Fault::Clock,
            Fault::Reset,
            Fault::Reference,
            Fault::Map,
            Fault::Paging,
            Fault::Dte,
            Fault::Timeout,
            Fault::PagingAfterReset,
        ] {
            let mut published = Vec::new();
            for (index, fault) in [failure, Fault::None].into_iter().enumerate() {
                let check = |stage| {
                    if fault == stage {
                        Err(OnProbeError::other("probe fault"))
                    } else {
                        Ok(())
                    }
                };
                let mut bank = Bank {
                    fault,
                    dte: 0,
                    reset: false,
                    masked: false,
                };
                let result = bring_up_core(
                    || {
                        check(Fault::Provider)?;
                        check(Fault::Power)
                    },
                    || check(Fault::Clock),
                    || check(Fault::Reset),
                    || {
                        check(Fault::Reference)?;
                        check(Fault::Map)?;
                        bypass_iommu_bank(&mut bank)
                    },
                    || {
                        published.push(index);
                        Ok(())
                    },
                );
                assert_eq!(result.is_ok(), index == 1, "{failure:?}");
                assert_eq!(bank.masked, index == 1, "{failure:?}");
            }
            assert_eq!(published, [1]);
        }
    }

    #[test]
    fn rk3576_generic_rga2_core_index_detection() {
        assert_eq!(
            core_index_for_generic_rga2("rga@27920000", Some("rga2_core0_irq"), Some(0x2792_0000)),
            0
        );
        assert_eq!(
            core_index_for_generic_rga2("rga@27930000", Some("rga2_core1_irq"), Some(0x2793_0000)),
            1
        );
        assert_eq!(
            core_index_for_generic_rga2("rga@27930000", None, Some(0x2793_0000)),
            1
        );
        assert_eq!(
            core_index_for_generic_rga2("rga@27920000", None, Some(0x2792_0000)),
            0
        );
    }

    #[test]
    fn page_aligned_region_covers_companion_iommu_offset() {
        assert_eq!(
            page_aligned_region(0x2792_0f00, 0x100),
            (0x2792_0000, 0x1000, 0xf00)
        );
        assert_eq!(
            page_aligned_region(0x2793_0f00, 0x100),
            (0x2793_0000, 0x1000, 0xf00)
        );
    }

    #[test]
    fn probed_rga2_versions_caches_immutable_probe_metadata() {
        let v0 = RgaHardwareVersion {
            raw: 0x03e1_9357,
            major: 3,
            minor: 0xe,
        };
        let v1 = RgaHardwareVersion {
            raw: 0x03e1_9357,
            major: 3,
            minor: 0xe,
        };
        PROBED_RGA2_VERSIONS.lock().clear();
        record_probed_rga2_versions([v0, v1]);
        let cached = probed_rga2_versions();
        assert_eq!(cached.len(), 2);
        assert_eq!(cached[0].raw, 0x03e1_9357);
        assert_eq!(cached[1].raw, 0x03e1_9357);
        PROBED_RGA2_VERSIONS.lock().clear();
    }
}
