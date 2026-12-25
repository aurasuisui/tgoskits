use alloc::vec::Vec;
use core::ptr::NonNull;

use ax_sync::RawSpinLock;
use log::{info, warn};
use rdrive::{
    probe::{OnProbeError, fdt::Phandle},
    register::{FdtInfo, ProbeFdt},
};
use rockchip_pm::{PowerDomain, RockchipPM};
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
    enable_power(&info, config);
    if let Err(e) = enable_rga2_clocks(&info) {
        warn!("RGA2 clock bring-up failed ({e}); skipping core to avoid an MMIO abort");
        return Ok(());
    }
    deassert_rga2_resets(&info);
    bypass_companion_iommu(&info);

    let irq = crate::binding_info_from_fdt(&info)?.irq_num();

    let mut resources = Vec::new();
    for reg in info.node.regs() {
        let start_raw = reg.address as usize;
        let size_raw = reg.size.unwrap_or(0x1000) as usize;
        let (start, size, offset) = page_aligned_region(start_raw, size_raw);
        // SAFETY: `start`/`size` are a page-aligned MMIO window from the FDT `reg`; iomap maps it and `offset` is within it.
        let base = unsafe { iomap(start, size)?.add(offset) };
        resources.push(RgaCoreResource {
            base,
            size: size_raw,
            irq,
            config,
        });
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
}

fn enable_power(info: &FdtInfo<'_>, config: RgaCoreConfig) {
    // Prefer the FDT `power-domains` binding (e.g. RK3576 `RK3576_PD_VPU = 13`, RK3588
    // `RK3588_PD_RGA2 = 21`) instead of hardcoding SoC-specific power-domain IDs.
    match info.power_domain_lines() {
        Ok(pd_lines) if !pd_lines.is_empty() => {
            for pd in &pd_lines {
                if let Err(e) = pd.power_on() {
                    warn!("RGA FDT power_on failed: {e}");
                }
            }
            return;
        }
        Ok(_) => {}
        Err(e) => warn!("RGA FDT power_domain_lines failed ({e}); falling back to legacy PM"),
    }

    // Fallback for RK3588 DTBs without registered FDT power-domain providers:
    // RGA30=22, RGA31=30, RGA2/VDPU=21.
    let domain = match config.version {
        RgaVersion::Rga3 => {
            if config.core_index == 0 {
                PowerDomain(22) // RGA30
            } else {
                PowerDomain(30) // RGA31
            }
        }
        RgaVersion::Rga2 => PowerDomain(21), // RGA2/VDPU
    };
    match rdrive::get_one::<RockchipPM>() {
        Some(pm) => match pm.lock() {
            Ok(mut pm) => {
                if let Err(e) = pm.power_domain_on(domain) {
                    warn!("RGA power_domain_on({domain:?}) failed: {e:?}");
                }
            }
            Err(e) => warn!("RGA: RockchipPM lock failed: {e:?}"),
        },
        None => warn!("RGA: RockchipPM not found; assuming domain already powered"),
    }
}

/// Ungate the RGA2 core's CRU bus clocks (hclk, aclk, clk) named by the node's `clocks` DT
/// property. U-Boot leaves the RGA clocks gated at handoff, so this is the load-bearing step that
/// makes the version-register read at base+0x28 succeed (otherwise it aborts on a gated bus).
fn enable_rga2_clocks(info: &FdtInfo<'_>) -> Result<(), OnProbeError> {
    for clock in &info.clock_lines()? {
        clock.enable()?;
    }
    Ok(())
}

/// Deassert the RGA2 CRU soft-resets named by the node's `resets` DT property when present
/// (RK3588 declares resets; RK3576 RGA2 nodes omit `resets`). Best-effort and idempotent.
fn deassert_rga2_resets(info: &FdtInfo<'_>) {
    if info.node.as_node().get_property("resets").is_none() {
        return;
    }
    let resets = match info.reset_lines() {
        Ok(resets) => resets,
        Err(e) => {
            warn!("RGA2 reset_lines() failed (continuing): {e}");
            return;
        }
    };
    for reset in &resets {
        if let Err(e) = reset.deassert() {
            warn!(
                "RGA2 reset deassert {:?} ({:#x}) failed (continuing): {e}",
                reset.name(),
                reset.id().raw()
            );
        }
    }
}

/// Put any companion `rockchip,iommu-v2` banks referenced by the RGA2 node's `iommus` property
/// (e.g. RK3576 `iommu@27920f00` and `iommu@27930f00`) into physical pass-through mode so the
/// direct-DMA RGA2 backend can address 32-bit contiguous buffers without page faults.
fn bypass_companion_iommu(info: &FdtInfo<'_>) {
    let Some(iommus_prop) = info.node.as_node().get_property("iommus") else {
        return;
    };
    let Some(phandle) = iommus_prop.get_u32_iter().next() else {
        return;
    };
    let Some(mmu_node) = info.get_by_phandle(Phandle::from(phandle)) else {
        warn!("RGA2: iommus phandle {phandle:#x} missing from FDT");
        return;
    };
    for reg in mmu_node.regs() {
        let start_raw = reg.address as usize;
        let size_raw = reg.size.unwrap_or(0x40) as usize;
        let (start, size, offset) = page_aligned_region(start_raw, size_raw);
        match iomap(start, size) {
            Ok(page) => {
                // SAFETY: `offset + 0x1c < 0x40` lies within the mapped IOMMU bank.
                unsafe { bypass_iommu_bank(page.add(offset)) };
            }
            Err(err) => warn!("RGA2: map IOMMU bank {start_raw:#x} failed: {err:?}"),
        }
    }
}

/// Force reset, clear DTE, disable paging, and mask interrupts on one Rockchip IOMMU v2 bank.
unsafe fn bypass_iommu_bank(mmu: NonNull<u8>) {
    unsafe {
        let base = mmu.as_ptr();
        base.add(RK_MMU_COMMAND)
            .cast::<u32>()
            .write_volatile(RK_MMU_CMD_FORCE_RESET);
        for _ in 0..1000 {
            if base.add(RK_MMU_STATUS).cast::<u32>().read_volatile() == 0 {
                break;
            }
            core::hint::spin_loop();
        }
        base.add(RK_MMU_DTE_ADDR).cast::<u32>().write_volatile(0);
        base.add(RK_MMU_COMMAND)
            .cast::<u32>()
            .write_volatile(RK_MMU_CMD_DISABLE_PAGING);
        base.add(RK_MMU_INT_MASK).cast::<u32>().write_volatile(0);
    }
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
