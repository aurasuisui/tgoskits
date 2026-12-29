//! Linux-compatible `/sys/devices/system/cpu/cpufreq/policy<N>/` sysfs interface.
//!
//! Backed by `ax_runtime::cpufreq` (works across both RK3576 and RK3588 whenever
//! an `rdif-cpufreq` driver is active, and hides cleanly when absent).
//!
//! Security model:
//! - Read-only attributes are mode `0o444`.
//! - Writable policy knobs (`scaling_governor`, `scaling_setspeed`) are mode
//!   `0o644` and require `CAP_SYS_ADMIN` (returning `EPERM` otherwise).

use alloc::{
    borrow::Cow,
    boxed::Box,
    format,
    string::String,
    sync::Arc,
    vec::Vec,
};

use ax_runtime::cpufreq::{
    self as rt_cpufreq, DomainId, DomainInfo, DomainPolicy, DomainSnapshot, FrequencyError,
    Governor,
};
use axfs_ng_vfs::{NodePermission, VfsError, VfsResult};
use linux_raw_sys::general::CAP_SYS_ADMIN;

use crate::pseudofs::{
    DirMaker, DirectRwFsFileOps, NodeOpsMux, RwFile, SimpleDir, SimpleDirOps,
    SimpleFileOperation, SimpleFileOps, SimpleFs, SpecialFsFile,
};

/// Abstract backend for `/sys/devices/system/cpu/cpufreq` (enables host tests
/// without mutating global runtime cpufreq state).
pub(super) trait CpufreqBackend: Send + Sync + 'static {
    fn domains(&self) -> Result<Vec<DomainInfo>, FrequencyError>;
    fn snapshot(&self, domain: DomainId) -> Result<DomainSnapshot, FrequencyError>;
    fn policy(&self, domain: DomainId) -> Result<DomainPolicy, FrequencyError>;
    fn set_domain_governor(
        &self,
        domain: DomainId,
        governor: Governor,
    ) -> Result<(), FrequencyError>;
    fn set_fixed_frequency(&self, domain: DomainId, frequency_hz: u64) -> Result<(), FrequencyError>;
    fn set_userspace_frequency(
        &self,
        domain: DomainId,
        frequency_hz: u64,
    ) -> Result<(), FrequencyError>;
    fn is_privileged(&self) -> bool;
}

#[derive(Clone, Copy)]
struct RuntimeCpufreqBackend;

impl CpufreqBackend for RuntimeCpufreqBackend {
    fn domains(&self) -> Result<Vec<DomainInfo>, FrequencyError> {
        rt_cpufreq::domains()
    }

    fn snapshot(&self, domain: DomainId) -> Result<DomainSnapshot, FrequencyError> {
        rt_cpufreq::snapshot(domain)
    }

    fn policy(&self, domain: DomainId) -> Result<DomainPolicy, FrequencyError> {
        rt_cpufreq::policy(domain)
    }

    fn set_domain_governor(
        &self,
        domain: DomainId,
        governor: Governor,
    ) -> Result<(), FrequencyError> {
        rt_cpufreq::set_domain_governor(domain, governor)
    }

    fn set_fixed_frequency(&self, domain: DomainId, frequency_hz: u64) -> Result<(), FrequencyError> {
        rt_cpufreq::set_fixed_frequency(domain, frequency_hz)
    }

    fn set_userspace_frequency(
        &self,
        domain: DomainId,
        frequency_hz: u64,
    ) -> Result<(), FrequencyError> {
        rt_cpufreq::set_userspace_frequency(domain, frequency_hz)
    }

    fn is_privileged(&self) -> bool {
        crate::task::try_current_user_task()
            .ok()
            .flatten()
            .is_some_and(|task| task.as_thread().cred().has_cap(CAP_SYS_ADMIN))
    }
}

/// True when the shared `ax_runtime::cpufreq` policy worker is active.
pub(super) fn is_present() -> bool {
    rt_cpufreq::domain_count().is_some()
}

/// Return the `policy<first_cpu>` directory name owning logical CPU `cpu`, if any.
pub(super) fn policy_name_for_cpu(cpu: usize) -> Option<String> {
    if !is_present() {
        return None;
    }
    policy_name_for_cpu_with(&RuntimeCpufreqBackend, cpu)
}

pub(super) fn policy_name_for_cpu_with(
    backend: &dyn CpufreqBackend,
    cpu: usize,
) -> Option<String> {
    let domains = backend.domains().ok()?;
    let info = domains.into_iter().find(|d| d.cpu_ids.contains(&cpu))?;
    let first = info.cpu_ids.iter().copied().min()?;
    Some(format!("policy{first}"))
}

/// Build `/sys/devices/system/cpu/cpufreq/` directory backed by `ax_runtime::cpufreq`.
pub(super) fn cpufreq_dir(fs: Arc<SimpleFs>) -> DirMaker {
    cpufreq_dir_with(fs, Arc::new(RuntimeCpufreqBackend))
}

pub(super) fn cpufreq_dir_with(fs: Arc<SimpleFs>, backend: Arc<dyn CpufreqBackend>) -> DirMaker {
    SimpleDir::new_maker(fs.clone(), Arc::new(CpufreqRootDir { fs, backend }))
}

struct CpufreqRootDir {
    fs: Arc<SimpleFs>,
    backend: Arc<dyn CpufreqBackend>,
}

impl SimpleDirOps for CpufreqRootDir {
    fn child_names<'a>(&'a self) -> Box<dyn Iterator<Item = Cow<'a, str>> + 'a> {
        let mut names = Vec::new();
        if let Ok(domains) = self.backend.domains() {
            for info in domains {
                if let Some(first) = info.cpu_ids.iter().copied().min() {
                    names.push(Cow::Owned(format!("policy{first}")));
                }
            }
        }
        Box::new(names.into_iter())
    }

    fn lookup_child(&self, name: &str) -> VfsResult<NodeOpsMux> {
        let policy_cpu = name
            .strip_prefix("policy")
            .and_then(|s| s.parse::<usize>().ok())
            .ok_or(VfsError::NotFound)?;
        if format!("policy{policy_cpu}") != name {
            return Err(VfsError::NotFound);
        }
        let domains = self.backend.domains().map_err(|_| VfsError::NotFound)?;
        let info = domains
            .into_iter()
            .find(|d| d.cpu_ids.iter().copied().min() == Some(policy_cpu))
            .ok_or(VfsError::NotFound)?;
        Ok(NodeOpsMux::Dir(SimpleDir::new_maker(
            self.fs.clone(),
            Arc::new(PolicyDir {
                fs: self.fs.clone(),
                backend: self.backend.clone(),
                domain: info.id,
            }),
        )))
    }
}

struct SysfsAttrFile {
    ops: Arc<dyn SimpleFileOps>,
    writable: bool,
}

impl DirectRwFsFileOps for SysfsAttrFile {
    fn read_at(&self, buf: &mut [u8], offset: u64) -> VfsResult<usize> {
        let data = self.ops.read_all()?;
        if offset >= data.len() as u64 {
            return Ok(0);
        }
        let data = &data[offset as usize..];
        let len = buf.len().min(data.len());
        buf[..len].copy_from_slice(&data[..len]);
        Ok(len)
    }

    fn write_at(&self, buf: &[u8], offset: u64) -> VfsResult<usize> {
        if !self.writable {
            return Err(VfsError::PermissionDenied);
        }
        if offset != 0 {
            return Err(VfsError::InvalidInput);
        }
        self.ops.write_all(buf)?;
        Ok(buf.len())
    }
}

fn ro_attr(fs: Arc<SimpleFs>, ops: impl SimpleFileOps) -> NodeOpsMux {
    SpecialFsFile::new_regular_with_perm(
        fs,
        SysfsAttrFile {
            ops: Arc::new(ops),
            writable: false,
        },
        NodePermission::from_bits_truncate(0o444),
    )
    .into()
}

fn rw_attr(fs: Arc<SimpleFs>, ops: impl SimpleFileOps) -> NodeOpsMux {
    SpecialFsFile::new_regular_with_perm(
        fs,
        SysfsAttrFile {
            ops: Arc::new(ops),
            writable: true,
        },
        NodePermission::from_bits_truncate(0o644),
    )
    .into()
}

fn map_freq_err(err: FrequencyError) -> VfsError {
    match err {
        FrequencyError::OppUnavailable => VfsError::InvalidInput,
        FrequencyError::InvalidDomain => VfsError::NotFound,
        FrequencyError::NotReady | FrequencyError::NotSupported => VfsError::Io,
        FrequencyError::HardwareFailure => VfsError::Io,
    }
}

fn format_cpus(cpus: &[usize]) -> String {
    let mut out = String::new();
    for (idx, cpu) in cpus.iter().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        out.push_str(&format!("{cpu}"));
    }
    out.push('\n');
    out
}

fn format_khz_list(opps: &[ax_runtime::cpufreq::OperatingPoint]) -> String {
    let mut khz: Vec<u64> = opps.iter().map(|o| o.frequency_hz / 1_000).collect();
    khz.sort_unstable();
    khz.dedup();
    let mut out = String::new();
    for (idx, val) in khz.iter().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        out.push_str(&format!("{val}"));
    }
    out.push('\n');
    out
}

fn parse_strict_u64(data: &[u8]) -> VfsResult<u64> {
    let text = core::str::from_utf8(data)
        .map_err(|_| VfsError::InvalidInput)?
        .trim();
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return Err(VfsError::InvalidInput);
    }
    text.parse::<u64>().map_err(|_| VfsError::InvalidInput)
}

struct PolicyDir {
    fs: Arc<SimpleFs>,
    backend: Arc<dyn CpufreqBackend>,
    domain: DomainId,
}

const POLICY_ATTRS: &[&str] = &[
    "affected_cpus",
    "related_cpus",
    "scaling_available_frequencies",
    "scaling_available_governors",
    "scaling_cur_freq",
    "scaling_min_freq",
    "scaling_max_freq",
    "cpuinfo_min_freq",
    "cpuinfo_max_freq",
    "scaling_cur_volt_uv",
    "scaling_governor",
    "scaling_setspeed",
];

impl SimpleDirOps for PolicyDir {
    fn child_names<'a>(&'a self) -> Box<dyn Iterator<Item = Cow<'a, str>> + 'a> {
        Box::new(POLICY_ATTRS.iter().copied().map(Cow::Borrowed))
    }

    fn lookup_child(&self, name: &str) -> VfsResult<NodeOpsMux> {
        let fs = self.fs.clone();
        let backend = self.backend.clone();
        let domain = self.domain;
        match name {
            "affected_cpus" | "related_cpus" => Ok(ro_attr(fs, move || {
                let snap = backend.snapshot(domain).map_err(map_freq_err)?;
                Ok(format_cpus(&snap.info.cpu_ids))
            })),
            "scaling_available_frequencies" => Ok(ro_attr(fs, move || {
                let snap = backend.snapshot(domain).map_err(map_freq_err)?;
                Ok(format_khz_list(&snap.available_opps))
            })),
            "scaling_available_governors" => Ok(ro_attr(fs, || {
                Ok(String::from("ondemand performance userspace\n"))
            })),
            "scaling_cur_freq" => Ok(ro_attr(fs, move || {
                let snap = backend.snapshot(domain).map_err(map_freq_err)?;
                Ok(format!("{}\n", snap.current_opp.frequency_hz / 1_000))
            })),
            "scaling_min_freq" => Ok(ro_attr(fs, move || {
                let snap = backend.snapshot(domain).map_err(map_freq_err)?;
                Ok(format!("{}\n", snap.limits.min_hz / 1_000))
            })),
            "scaling_max_freq" => Ok(ro_attr(fs, move || {
                let snap = backend.snapshot(domain).map_err(map_freq_err)?;
                Ok(format!("{}\n", snap.limits.max_hz / 1_000))
            })),
            "cpuinfo_min_freq" => Ok(ro_attr(fs, move || {
                let snap = backend.snapshot(domain).map_err(map_freq_err)?;
                let min_hz = snap
                    .all_opps
                    .iter()
                    .map(|o| o.frequency_hz)
                    .min()
                    .ok_or(VfsError::Io)?;
                Ok(format!("{}\n", min_hz / 1_000))
            })),
            "cpuinfo_max_freq" => Ok(ro_attr(fs, move || {
                let snap = backend.snapshot(domain).map_err(map_freq_err)?;
                let max_hz = snap
                    .all_opps
                    .iter()
                    .map(|o| o.frequency_hz)
                    .max()
                    .ok_or(VfsError::Io)?;
                Ok(format!("{}\n", max_hz / 1_000))
            })),
            "scaling_cur_volt_uv" => Ok(ro_attr(fs, move || {
                let snap = backend.snapshot(domain).map_err(map_freq_err)?;
                let uv = snap.current_opp.voltage_uv.ok_or(VfsError::Io)?;
                Ok(format!("{uv}\n"))
            })),
            "scaling_governor" => Ok(rw_attr(
                fs,
                RwFile::new(move |req| match req {
                    SimpleFileOperation::Read => {
                        let pol = backend.policy(domain).map_err(map_freq_err)?;
                        Ok(Some(format!("{}\n", pol.governor_name()).into_bytes()))
                    }
                    SimpleFileOperation::Write(data) => {
                        if !backend.is_privileged() {
                            return Err(VfsError::PermissionDenied);
                        }
                        let text = core::str::from_utf8(data)
                            .map_err(|_| VfsError::InvalidInput)?
                            .trim();
                        match text {
                            "ondemand" => backend
                                .set_domain_governor(domain, Governor::Ondemand)
                                .map_err(map_freq_err)?,
                            "performance" => backend
                                .set_domain_governor(domain, Governor::Performance)
                                .map_err(map_freq_err)?,
                            "userspace" => {
                                let snap = backend.snapshot(domain).map_err(map_freq_err)?;
                                backend
                                    .set_fixed_frequency(domain, snap.current_opp.frequency_hz)
                                    .map_err(map_freq_err)?;
                            }
                            _ => return Err(VfsError::InvalidInput),
                        }
                        Ok(None)
                    }
                }),
            )),
            "scaling_setspeed" => Ok(rw_attr(
                fs,
                RwFile::new(move |req| match req {
                    SimpleFileOperation::Read => {
                        let pol = backend.policy(domain).map_err(map_freq_err)?;
                        let text = match pol {
                            DomainPolicy::Userspace(hz) => format!("{}\n", hz / 1_000),
                            DomainPolicy::Ondemand | DomainPolicy::Performance => {
                                String::from("<unsupported>\n")
                            }
                        };
                        Ok(Some(text.into_bytes()))
                    }
                    SimpleFileOperation::Write(data) => {
                        if !backend.is_privileged() {
                            return Err(VfsError::PermissionDenied);
                        }
                        let khz = parse_strict_u64(data)?;
                        let hz = khz.checked_mul(1_000).ok_or(VfsError::InvalidInput)?;
                        backend
                            .set_userspace_frequency(domain, hz)
                            .map_err(map_freq_err)?;
                        Ok(None)
                    }
                }),
            )),
            _ => Err(VfsError::NotFound),
        }
    }
}

#[cfg(all(test, not(axtest)))]
mod tests {
    use alloc::vec;
    use core::sync::atomic::{AtomicBool, Ordering};

    use ax_fs_ng::vfs::FsContext;
    use ax_runtime::cpufreq::{FrequencyLimits, OperatingPoint};
    use ax_sync::RawSpinLock;
    use axfs_ng_vfs::{Mountpoint, NodeType};

    use super::*;
    use crate::pseudofs::{DirMapping, SimpleFile};

    struct MockDomain {
        info: DomainInfo,
        opps: Vec<OperatingPoint>,
        current_idx: usize,
        policy: DomainPolicy,
    }

    struct MockBackend {
        domains: RawSpinLock<Vec<MockDomain>>,
        privileged: AtomicBool,
    }

    impl MockBackend {
        fn new_rk3576(privileged: bool) -> Arc<Self> {
            let lit_opps = vec![
                OperatingPoint { frequency_hz: 408_000_000, voltage_uv: Some(800_000) },
                OperatingPoint { frequency_hz: 1_200_000_000, voltage_uv: Some(800_000) },
                OperatingPoint { frequency_hz: 1_608_000_000, voltage_uv: Some(812_500) },
            ];
            let big_opps = vec![
                OperatingPoint { frequency_hz: 408_000_000, voltage_uv: Some(800_000) },
                OperatingPoint { frequency_hz: 1_200_000_000, voltage_uv: Some(800_000) },
                OperatingPoint { frequency_hz: 1_800_000_000, voltage_uv: Some(825_000) },
            ];
            Arc::new(Self {
                domains: RawSpinLock::new(vec![
                    MockDomain {
                        info: DomainInfo { id: DomainId::new(0), cpu_ids: vec![0, 1, 2, 3] },
                        opps: lit_opps,
                        current_idx: 1,
                        policy: DomainPolicy::Ondemand,
                    },
                    MockDomain {
                        info: DomainInfo { id: DomainId::new(1), cpu_ids: vec![4, 5, 6, 7] },
                        opps: big_opps,
                        current_idx: 1,
                        policy: DomainPolicy::Ondemand,
                    },
                ]),
                privileged: AtomicBool::new(privileged),
            })
        }
    }

    impl CpufreqBackend for MockBackend {
        fn domains(&self) -> Result<Vec<DomainInfo>, FrequencyError> {
            Ok(self.domains.lock().iter().map(|d| d.info.clone()).collect())
        }

        fn snapshot(&self, domain: DomainId) -> Result<DomainSnapshot, FrequencyError> {
            let guard = self.domains.lock();
            let d = guard
                .iter()
                .find(|d| d.info.id == domain)
                .ok_or(FrequencyError::InvalidDomain)?;
            Ok(DomainSnapshot {
                info: d.info.clone(),
                available_opps: d.opps.clone(),
                all_opps: d.opps.clone(),
                current_opp: d.opps[d.current_idx],
                limits: FrequencyLimits {
                    min_hz: d.opps.first().unwrap().frequency_hz,
                    max_hz: d.opps.last().unwrap().frequency_hz,
                },
            })
        }

        fn policy(&self, domain: DomainId) -> Result<DomainPolicy, FrequencyError> {
            self.domains
                .lock()
                .iter()
                .find(|d| d.info.id == domain)
                .map(|d| d.policy)
                .ok_or(FrequencyError::InvalidDomain)
        }

        fn set_domain_governor(
            &self,
            domain: DomainId,
            governor: Governor,
        ) -> Result<(), FrequencyError> {
            let mut guard = self.domains.lock();
            let d = guard
                .iter_mut()
                .find(|d| d.info.id == domain)
                .ok_or(FrequencyError::InvalidDomain)?;
            d.policy = match governor {
                Governor::Ondemand => DomainPolicy::Ondemand,
                Governor::Performance => {
                    d.current_idx = d.opps.len() - 1;
                    DomainPolicy::Performance
                }
            };
            Ok(())
        }

        fn set_fixed_frequency(
            &self,
            domain: DomainId,
            frequency_hz: u64,
        ) -> Result<(), FrequencyError> {
            let mut guard = self.domains.lock();
            let d = guard
                .iter_mut()
                .find(|d| d.info.id == domain)
                .ok_or(FrequencyError::InvalidDomain)?;
            let idx = d
                .opps
                .iter()
                .position(|o| o.frequency_hz == frequency_hz)
                .ok_or(FrequencyError::OppUnavailable)?;
            d.current_idx = idx;
            d.policy = DomainPolicy::Userspace(frequency_hz);
            Ok(())
        }

        fn set_userspace_frequency(
            &self,
            domain: DomainId,
            frequency_hz: u64,
        ) -> Result<(), FrequencyError> {
            let mut guard = self.domains.lock();
            let d = guard
                .iter_mut()
                .find(|d| d.info.id == domain)
                .ok_or(FrequencyError::InvalidDomain)?;
            if !matches!(d.policy, DomainPolicy::Userspace(_)) {
                return Err(FrequencyError::OppUnavailable);
            }
            let idx = d
                .opps
                .iter()
                .position(|o| o.frequency_hz == frequency_hz)
                .ok_or(FrequencyError::OppUnavailable)?;
            d.current_idx = idx;
            d.policy = DomainPolicy::Userspace(frequency_hz);
            Ok(())
        }

        fn is_privileged(&self) -> bool {
            self.privileged.load(Ordering::Relaxed)
        }
    }

    fn build_test_fs(backend: Arc<MockBackend>) -> FsContext {
        let fs = SimpleFs::new_with("sysfs".into(), 0x62656572, move |fs| {
            let mut cpu = DirMapping::new();
            cpu.add("cpufreq", cpufreq_dir_with(fs.clone(), backend.clone()));
            for c in 0..8 {
                let mut entry = DirMapping::new();
                if let Some(pol) = policy_name_for_cpu_with(backend.as_ref(), c) {
                    let target = format!("../cpufreq/{pol}");
                    entry.add(
                        "cpufreq",
                        SimpleFile::new(fs.clone(), NodeType::Symlink, move || Ok(target.clone())),
                    );
                }
                cpu.add(
                    format!("cpu{c}"),
                    SimpleDir::new_maker(fs.clone(), Arc::new(entry)),
                );
            }
            let mut root = DirMapping::new();
            root.add("cpu", SimpleDir::new_maker(fs.clone(), Arc::new(cpu)));
            SimpleDir::new_maker(fs, Arc::new(root))
        });
        FsContext::new(Mountpoint::new_root(&fs).root_location())
    }

    fn read_to_string(ctx: &FsContext, path: &str) -> String {
        let loc = ctx.resolve(path).unwrap();
        let file = loc.entry().as_file().unwrap();
        let mut buf = vec![0u8; 256];
        let n = file.read_at(&mut buf, 0).unwrap();
        String::from_utf8(buf[..n].to_vec()).unwrap()
    }

    #[test]
    fn cpufreq_sysfs_layout_permissions_and_symlink_resolution() {
        let backend = MockBackend::new_rk3576(true);
        let ctx = build_test_fs(backend);

        assert_eq!(read_to_string(&ctx, "/cpu/cpufreq/policy0/affected_cpus"), "0 1 2 3\n");
        assert_eq!(read_to_string(&ctx, "/cpu/cpufreq/policy4/affected_cpus"), "4 5 6 7\n");
        assert_eq!(
            read_to_string(&ctx, "/cpu/cpufreq/policy0/scaling_available_frequencies"),
            "408000 1200000 1608000\n"
        );
        assert_eq!(
            read_to_string(&ctx, "/cpu/cpufreq/policy4/scaling_available_governors"),
            "ondemand performance userspace\n"
        );
        assert_eq!(read_to_string(&ctx, "/cpu/cpu0/cpufreq/scaling_cur_freq"), "1200000\n");
        assert_eq!(read_to_string(&ctx, "/cpu/cpu7/cpufreq/scaling_cur_volt_uv"), "800000\n");
        assert_eq!(read_to_string(&ctx, "/cpu/cpufreq/policy4/scaling_governor"), "ondemand\n");
        assert_eq!(
            read_to_string(&ctx, "/cpu/cpufreq/policy4/scaling_setspeed"),
            "<unsupported>\n"
        );

        // Mode checks: RO = 0o444, RW = 0o644.
        let ro = ctx.resolve("/cpu/cpufreq/policy0/scaling_cur_freq").unwrap();
        assert_eq!(ro.metadata().unwrap().mode.bits(), 0o444);
        assert!(ro.entry().as_file().unwrap().write_at(b"408000", 0).is_err());

        let rw = ctx.resolve("/cpu/cpufreq/policy4/scaling_governor").unwrap();
        assert_eq!(rw.metadata().unwrap().mode.bits(), 0o644);
    }

    #[test]
    fn cpufreq_sysfs_enforces_cap_sys_admin_and_userspace_setspeed_validation() {
        let backend = MockBackend::new_rk3576(false);
        let ctx = build_test_fs(backend.clone());

        let gov = ctx.resolve("/cpu/cpufreq/policy4/scaling_governor").unwrap();
        let spd = ctx.resolve("/cpu/cpufreq/policy4/scaling_setspeed").unwrap();

        // Unprivileged writes fail with EPERM (PermissionDenied).
        assert_eq!(
            gov.entry().as_file().unwrap().write_at(b"userspace\n", 0),
            Err(VfsError::PermissionDenied)
        );
        assert_eq!(
            spd.entry().as_file().unwrap().write_at(b"1800000\n", 0),
            Err(VfsError::PermissionDenied)
        );

        // Elevate to CAP_SYS_ADMIN.
        backend.privileged.store(true, Ordering::Relaxed);

        // Invalid governor -> EINVAL.
        assert_eq!(
            gov.entry().as_file().unwrap().write_at(b"bogus\n", 0),
            Err(VfsError::InvalidInput)
        );
        // setspeed while ondemand -> EINVAL.
        assert_eq!(
            spd.entry().as_file().unwrap().write_at(b"1800000\n", 0),
            Err(VfsError::InvalidInput)
        );
        // Non-zero offset write -> EINVAL.
        assert_eq!(
            gov.entry().as_file().unwrap().write_at(b"userspace", 1),
            Err(VfsError::InvalidInput)
        );

        // Switch policy4 to userspace (policy0 stays ondemand!).
        gov.entry().as_file().unwrap().write_at(b"userspace\n", 0).unwrap();
        assert_eq!(read_to_string(&ctx, "/cpu/cpufreq/policy4/scaling_governor"), "userspace\n");
        assert_eq!(read_to_string(&ctx, "/cpu/cpufreq/policy0/scaling_governor"), "ondemand\n");
        assert_eq!(read_to_string(&ctx, "/cpu/cpufreq/policy4/scaling_setspeed"), "1200000\n");

        // Unavailable OPP (2208 MHz) -> EINVAL.
        assert_eq!(
            spd.entry().as_file().unwrap().write_at(b"2208000\n", 0),
            Err(VfsError::InvalidInput)
        );
        // Valid OPP (1800 MHz) -> succeeds and updates cur_freq & voltage.
        spd.entry().as_file().unwrap().write_at(b"1800000\n", 0).unwrap();
        assert_eq!(read_to_string(&ctx, "/cpu/cpufreq/policy4/scaling_cur_freq"), "1800000\n");
        assert_eq!(read_to_string(&ctx, "/cpu/cpufreq/policy4/scaling_cur_volt_uv"), "825000\n");

        // Non-canonical policy names must be rejected (NotFound).
        assert!(matches!(ctx.resolve("/cpu/cpufreq/policy00"), Err(VfsError::NotFound)));
        assert!(matches!(ctx.resolve("/cpu/cpufreq/policy+0"), Err(VfsError::NotFound)));

        // Strict ASCII digit & overflow validation on scaling_setspeed.
        for bad in [&b"+1800000\n"[..], b"-1\n", b"   \n", b"18446744073709551615\n"] {
            assert_eq!(
                spd.entry().as_file().unwrap().write_at(bad, 0),
                Err(VfsError::InvalidInput)
            );
        }

        // Switch to performance -> boosts to max OPP cleanly and blocks setspeed atomically.
        gov.entry().as_file().unwrap().write_at(b"performance", 0).unwrap();
        assert_eq!(read_to_string(&ctx, "/cpu/cpufreq/policy4/scaling_governor"), "performance\n");
        assert_eq!(
            spd.entry().as_file().unwrap().write_at(b"1200000\n", 0),
            Err(VfsError::InvalidInput)
        );
    }
}
