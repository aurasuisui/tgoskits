use alloc::{format, string::ToString, sync::Arc, vec::Vec};

use arm_scmi_rs::{ClockAttributes, RateInfo, Scmi, ScmiError, Shmem, Smc};
use ax_sync::RawSpinLock;
use fdt_edit::Phandle;
use log::{info, warn};

use crate::{DriverGeneric, KError, mmio::iomap, probe::OnProbeError, register::ProbeFdt};

const SCMI_SHMEM_SIZE: usize = 0x100;
const RK3588_SCMI_SHMEM_BASE: usize = 0x10f000;
const SCMI_CLOCK_PROTOCOL_ID: u32 = 0x14;

type ScmiAgent = Arc<RawSpinLock<Scmi<Smc>>>;

static REGISTERED_CLOCK_AGENTS: RawSpinLock<Vec<(Phandle, ScmiAgent)>> =
    RawSpinLock::new(Vec::new());

crate::model_register!(
    name: "ARM SCMI SMC",
    level: ProbeLevel::PostKernel,
    priority: ProbePriority::CLK,
    probe_kinds: &[
        ProbeKind::Fdt {
            compatibles: &["arm,scmi-smc"],
            on_probe: probe
        }
    ],
);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ShmemSource {
    Fdt,
    Rk3588LegacyFallback,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ShmemResolveError {
    UnresolvedNonRk3588,
}

fn is_rk3588_root_compatible(compat: &str) -> bool {
    matches!(
        compat,
        "rockchip,rk3588" | "rockchip,rk3588s" | "rockchip,rk3588j"
    )
}

fn root_is_rk3588() -> bool {
    rdrive::fdt_ref()
        .and_then(|fdt| fdt.get_by_path("/"))
        .is_some_and(|root| root.as_node().compatibles().any(is_rk3588_root_compatible))
}

fn resolve_shmem_region(
    shmem_reg: Option<(usize, Option<usize>)>,
    node_reg: Option<(usize, Option<usize>)>,
    allow_rk3588_fallback: bool,
) -> Result<(usize, usize, ShmemSource), ShmemResolveError> {
    if let Some((addr, size)) = shmem_reg.or(node_reg) {
        return Ok((addr, size.unwrap_or(SCMI_SHMEM_SIZE), ShmemSource::Fdt));
    }
    if allow_rk3588_fallback {
        return Ok((
            RK3588_SCMI_SHMEM_BASE,
            SCMI_SHMEM_SIZE,
            ShmemSource::Rk3588LegacyFallback,
        ));
    }
    Err(ShmemResolveError::UnresolvedNonRk3588)
}

fn register_clock_agent(phandle: Phandle, agent: ScmiAgent) {
    let mut agents = REGISTERED_CLOCK_AGENTS.lock();
    if let Some((_, existing)) = agents.iter_mut().find(|(p, _)| *p == phandle) {
        *existing = agent;
    } else {
        agents.push((phandle, agent));
    }
}

fn cached_clock_agent(phandle: Phandle) -> Option<ScmiAgent> {
    REGISTERED_CLOCK_AGENTS
        .lock()
        .iter()
        .find(|(p, _)| *p == phandle)
        .map(|(_, agent)| agent.clone())
}

fn probe(probe: ProbeFdt<'_>) -> Result<(), OnProbeError> {
    let (info, plat_dev) = probe.into_parts();
    let smc_id = info
        .node
        .as_node()
        .get_property("arm,smc-id")
        .and_then(|prop| prop.get_u32())
        .ok_or_else(|| OnProbeError::other(format!("[{}] has no arm,smc-id", info.node.name())))?;
    let shmem_phandle = info
        .node
        .as_node()
        .get_property("shmem")
        .and_then(|prop| prop.get_u32_iter().next())
        .ok_or_else(|| OnProbeError::other(format!("[{}] has no shmem", info.node.name())))?;

    let shmem_reg = info
        .get_by_phandle(Phandle::from(shmem_phandle))
        .and_then(|node| node.regs().into_iter().next())
        .map(|reg| (reg.address as usize, reg.size.map(|s| s as usize)));
    let node_reg = info
        .node
        .regs()
        .into_iter()
        .next()
        .map(|reg| (reg.address as usize, reg.size.map(|s| s as usize)));

    let (shmem_addr, shmem_size, source) =
        resolve_shmem_region(shmem_reg, node_reg, root_is_rk3588()).map_err(|_| {
            OnProbeError::other(
                format!(
                    "[{}] SCMI shmem phandle {} cannot be resolved and board is not RK3588; \
                     refusing                  legacy shmem fallback",
                    info.node.name(),
                    shmem_phandle
                ),
            )
        })?;
    if source == ShmemSource::Rk3588LegacyFallback {
        // Older RK3588 firmware descriptions did not expose the shared-memory node.
        warn!(
            "[{}] SCMI shmem phandle {} cannot be resolved by rdrive; using RK3588 shmem fallback \
             {:#x}+{:#x}",
            info.node.name(),
            shmem_phandle,
            shmem_addr,
            shmem_size
        );
    }
    let shmem_base = iomap(shmem_addr, shmem_size)?;

    let shmem = Shmem {
        address: shmem_base,
        bus_address: shmem_addr,
        size: shmem_size,
    };
    let agent = Arc::new(RawSpinLock::new(Scmi::new(Smc::new(smc_id, None), shmem)));
    if let Some(clock_child) = clock_protocol_child(&info) {
        let clock_path = clock_child.path().to_string();
        let clock_phandle = clock_child.node().as_node().phandle();
        let cached_agent = agent.clone();
        plat_dev
            .register_with_fdt_child(
                ScmiDevice {
                    _agent: agent.clone(),
                },
                clock_child,
                rdif_clk::Clk::new(ScmiClockProvider { agent }),
            )
            .map_err(|error| OnProbeError::other(error.to_string()))?;
        if let Some(phandle) = clock_phandle {
            register_clock_agent(phandle, cached_agent);
        }
        info!(
            "SCMI clock protocol registered: path={clock_path}, phandle={clock_phandle:?}, \
             protocol={:#x}",
            SCMI_CLOCK_PROTOCOL_ID
        );
    } else {
        plat_dev.register(ScmiDevice { _agent: agent });
        warn!("[{}] has no SCMI clock protocol", info.node.name());
    }
    info!(
        "SCMI SMC registered: smc_id={:#x}, shmem_phandle={}, shmem={:#x}+{:#x}",
        smc_id, shmem_phandle, shmem_addr, shmem_size
    );
    Ok(())
}

fn clock_protocol_child(
    info: &crate::register::FdtInfo<'_>,
) -> Option<rdrive::probe::fdt::FdtChild> {
    info.available_children().into_iter().find(|child| {
        child
            .node()
            .as_node()
            .get_property("reg")
            .and_then(|property| property.get_u32())
            == Some(SCMI_CLOCK_PROTOCOL_ID)
    })
}

fn map_scmi_error(error: ScmiError, arg_name: &'static str) -> KError {
    match error {
        ScmiError::NotSupported => KError::Unknown("SCMI operation not supported"),
        ScmiError::InvalidParameters | ScmiError::NotFound => KError::InvalidArg { name: arg_name },
        ScmiError::Busy => KError::Busy,
        _ => KError::Io,
    }
}

pub fn clock_rate(phandle: Phandle, clock_id: u32) -> Option<u64> {
    let provider = clock_provider(phandle)?;
    let provider = provider.lock().ok()?;
    provider
        .get_rate(rdif_clk::ClockId::from(clock_id as usize))
        .map_err(|error| {
            warn!(
                "SCMI clock rate get failed: provider={phandle}, clock_id={clock_id:#x}, {error:?}"
            );
        })
        .ok()
}

pub fn enable_clock(phandle: Phandle, clock_id: u32) -> Option<()> {
    let provider = clock_provider(phandle)?;
    let mut provider = provider.lock().ok()?;
    provider
        .enable(rdif_clk::ClockId::from(clock_id as usize))
        .map_err(|error| {
            warn!(
                "SCMI clock enable failed: provider={phandle}, clock_id={clock_id:#x}, {error:?}"
            );
        })
        .ok()
}

pub fn set_clock_rate(phandle: Phandle, clock_id: u32, rate: u64) -> Option<()> {
    set_clock_rate_checked(phandle, clock_id, rate).ok()
}

/// Preserve the SCMI rejection reason for board-specific flagged rate requests.
pub fn set_clock_rate_checked(phandle: Phandle, clock_id: u32, rate: u64) -> Result<(), KError> {
    let provider =
        clock_provider(phandle).ok_or(KError::Unknown("SCMI clock provider unavailable"))?;
    let mut provider = provider.lock().map_err(|_| KError::Busy)?;
    provider
        .set_rate(rdif_clk::ClockId::from(clock_id as usize), rate)
        .map_err(|error| {
            warn!(
                "SCMI clock rate set failed: provider={phandle}, clock_id={clock_id:#x}, \
                 rate={rate} Hz, {error:?}"
            );
            error
        })
}

/// Query SCMI `CLOCK_ATTRIBUTES` for `clock_id` via the cached SCMI agent.
pub fn clock_attributes(phandle: Phandle, clock_id: u32) -> Result<ClockAttributes, KError> {
    let agent =
        cached_clock_agent(phandle).ok_or(KError::Unknown("SCMI clock agent unavailable"))?;
    let guard = agent.lock_irqsave();
    guard
        .protocol_clk_no_init()
        .clock_attributes(clock_id)
        .map_err(|error| {
            warn!(
                "SCMI clock attributes failed: provider={phandle}, clock_id={clock_id:#x}, \
                 {error:?}"
            );
            map_scmi_error(error, "clock_id")
        })
}

/// Query all SCMI `CLOCK_DESCRIBE_RATES` entries (paginated) for `clock_id`.
pub fn describe_clock_rates(phandle: Phandle, clock_id: u32) -> Result<Vec<RateInfo>, KError> {
    let agent =
        cached_clock_agent(phandle).ok_or(KError::Unknown("SCMI clock agent unavailable"))?;
    let guard = agent.lock_irqsave();
    guard
        .protocol_clk_no_init()
        .describe_all_rates(clock_id)
        .map_err(|error| {
            warn!(
                "SCMI describe clock rates failed: provider={phandle}, clock_id={clock_id:#x}, \
                 {error:?}"
            );
            map_scmi_error(error, "clock_id")
        })
}

fn clock_provider(phandle: Phandle) -> Option<rdrive::Device<rdif_clk::Clk>> {
    let Some(device_id) = rdrive::fdt_phandle_to_device_id(phandle) else {
        warn!("SCMI clock provider phandle {phandle} has no FDT device identity");
        return None;
    };
    rdrive::get::<rdif_clk::Clk>(device_id)
        .map_err(|error| {
            warn!("SCMI clock provider {phandle} is unavailable: {error}");
        })
        .ok()
}

struct ScmiDevice {
    _agent: ScmiAgent,
}

impl DriverGeneric for ScmiDevice {
    fn name(&self) -> &str {
        "arm-scmi-smc"
    }
}

struct ScmiClockProvider {
    agent: ScmiAgent,
}

impl DriverGeneric for ScmiClockProvider {
    fn name(&self) -> &str {
        "arm-scmi-clock"
    }
}

impl rdif_clk::Interface for ScmiClockProvider {
    fn perper_enable(&mut self) {}

    fn enable(&mut self, id: rdif_clk::ClockId) -> Result<(), KError> {
        let clock_id = clock_id(id)?;
        let agent = self.agent.lock_irqsave();
        agent
            .protocol_clk_no_init()
            .clk_enable(clock_id)
            .map_err(|error| {
                warn!("SCMI clock enable failed: clock_id={clock_id:#x}, {error:?}");
                KError::Io
            })
    }

    fn get_rate(&self, id: rdif_clk::ClockId) -> Result<u64, KError> {
        let clock_id = clock_id(id)?;
        self.agent
            .lock_irqsave()
            .clock_rate_get_direct(clock_id)
            .map_err(|error| {
                warn!("SCMI clock rate get failed: clock_id={clock_id:#x}, {error:?}");
                KError::Io
            })
    }

    fn set_rate(&mut self, id: rdif_clk::ClockId, rate: u64) -> Result<(), KError> {
        let clock_id = clock_id(id)?;
        self.agent
            .lock_irqsave()
            .clock_rate_set_direct(clock_id, rate)
            .map_err(|error| {
                warn!(
                    "SCMI clock rate set failed: clock_id={clock_id:#x}, rate={rate} Hz, {error:?}"
                );
                match error {
                    ScmiError::InvalidParameters => KError::InvalidArg { name: "rate" },
                    _ => KError::Io,
                }
            })
    }
}

fn clock_id(id: rdif_clk::ClockId) -> Result<u32, KError> {
    u32::try_from(id.raw()).map_err(|_| KError::InvalidArg { name: "clock_id" })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rk3588_compat_classifier_rejects_rk3576() {
        assert!(is_rk3588_root_compatible("rockchip,rk3588"));
        assert!(is_rk3588_root_compatible("rockchip,rk3588s"));
        assert!(is_rk3588_root_compatible("rockchip,rk3588j"));
        assert!(!is_rk3588_root_compatible("rockchip,rk3576"));
        assert!(!is_rk3588_root_compatible("radxa,rock-4d"));
    }

    #[test]
    fn resolve_shmem_prefers_fdt_and_fails_closed_off_rk3588() {
        assert_eq!(
            resolve_shmem_region(Some((0x4010_f000, Some(0x100))), None, false),
            Ok((0x4010_f000, 0x100, ShmemSource::Fdt))
        );
        assert_eq!(
            resolve_shmem_region(None, Some((0x4010_f000, None)), false),
            Ok((0x4010_f000, SCMI_SHMEM_SIZE, ShmemSource::Fdt))
        );
        assert_eq!(
            resolve_shmem_region(None, None, true),
            Ok((
                RK3588_SCMI_SHMEM_BASE,
                SCMI_SHMEM_SIZE,
                ShmemSource::Rk3588LegacyFallback
            ))
        );
        assert_eq!(
            resolve_shmem_region(None, None, false),
            Err(ShmemResolveError::UnresolvedNonRk3588)
        );
    }
}
