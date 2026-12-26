//! Linux-compatible `/sys/class/devfreq/dmc` sysfs telemetry & gated control.
//!
//! Layout:
//! - `/sys/class/devfreq/dmc` -> symlink `../../devices/virtual/devfreq/dmc`
//! - `/sys/devices/virtual/devfreq/dmc/`:
//!   - Read-only (`0o444`): `cur_freq`, `available_frequencies`, `min_freq`,
//!     `max_freq`, `governor`, `vdd_ddr_uv`, `vdd_logic_uv`, `temp_mc`,
//!     `scaling_mode`, `sip_version`, `vdd_ddr_source`, `vdd_logic_source`, `faulted`
//!   - Writable (`0o644`, `CAP_SYS_ADMIN` required): `userspace/set_freq`
//!     (returns `EPERM` without `CAP_SYS_ADMIN`, `EOPNOTSUPP` in Stage-A
//!     read-only mode, `EINVAL` on unadvertised/malformed frequencies).

use alloc::{format, string::String, sync::Arc};

use ax_driver::soc::dmc::{self, DmcControlError, DmcSnapshot};
use axfs_ng_vfs::{NodePermission, VfsError, VfsResult};
use linux_raw_sys::general::CAP_SYS_ADMIN;

use super::ClassSubsystemDir;
use crate::pseudofs::{
    DirMaker, DirMapping, DirectRwFsFileOps, NodeOpsMux, RwFile, SimpleDir, SimpleFileOperation,
    SimpleFileOps, SimpleFs, SpecialFsFile,
};

const DEVICES: [&str; 1] = ["dmc"];

/// Abstract DMC backend for deterministic host unit tests.
pub(super) trait DevfreqBackend: Send + Sync + 'static {
    fn snapshot(&self) -> Option<DmcSnapshot>;
    fn set_frequency(&self, hz: u64) -> Result<(), DmcControlError>;
    fn is_privileged(&self) -> bool;
}

#[derive(Clone, Copy)]
struct DriverDevfreqBackend;

impl DevfreqBackend for DriverDevfreqBackend {
    fn snapshot(&self) -> Option<DmcSnapshot> {
        dmc::snapshot()
    }

    fn set_frequency(&self, hz: u64) -> Result<(), DmcControlError> {
        dmc::set_frequency(hz)
    }

    fn is_privileged(&self) -> bool {
        crate::task::try_current_user_task()
            .ok()
            .flatten()
            .is_some_and(|task| task.as_thread().cred().has_cap(CAP_SYS_ADMIN))
    }
}

pub(super) fn subsystem() -> Option<&'static str> {
    dmc::is_present().then_some("devfreq")
}

pub(super) fn class_dir(fs: Arc<SimpleFs>) -> DirMaker {
    SimpleDir::new_maker(
        fs.clone(),
        Arc::new(ClassSubsystemDir::new(fs, "devfreq", &DEVICES)),
    )
}

pub(super) fn virtual_dir(fs: Arc<SimpleFs>) -> DirMaker {
    virtual_dir_with(fs, Arc::new(DriverDevfreqBackend))
}

struct DevfreqAttrFile {
    ops: Arc<dyn SimpleFileOps>,
    writable: bool,
}

impl DirectRwFsFileOps for DevfreqAttrFile {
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
        DevfreqAttrFile {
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
        DevfreqAttrFile {
            ops: Arc::new(ops),
            writable: true,
        },
        NodePermission::from_bits_truncate(0o644),
    )
    .into()
}

fn map_dmc_err(err: DmcControlError) -> VfsError {
    match err {
        DmcControlError::ReadOnly => VfsError::Unsupported,
        DmcControlError::InvalidFrequency => VfsError::InvalidInput,
        DmcControlError::Unavailable | DmcControlError::HardwareFailure => VfsError::Io,
    }
}

fn format_hz_list(freqs: &[u64]) -> String {
    let mut out = String::new();
    for (idx, hz) in freqs.iter().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        out.push_str(&format!("{hz}"));
    }
    out.push('\n');
    out
}

pub(super) fn virtual_dir_with(
    fs: Arc<SimpleFs>,
    backend: Arc<dyn DevfreqBackend>,
) -> DirMaker {
    let mut dmc_dir = DirMapping::new();

    {
        let b = backend.clone();
        dmc_dir.add(
            "cur_freq",
            ro_attr(fs.clone(), move || {
                let s = b.snapshot().ok_or(VfsError::Io)?;
                Ok(format!("{}\n", s.cur_freq_hz))
            }),
        );
    }
    {
        let b = backend.clone();
        dmc_dir.add(
            "available_frequencies",
            ro_attr(fs.clone(), move || {
                let s = b.snapshot().ok_or(VfsError::Io)?;
                Ok(format_hz_list(&s.available_frequencies_hz))
            }),
        );
    }
    {
        let b = backend.clone();
        dmc_dir.add(
            "min_freq",
            ro_attr(fs.clone(), move || {
                let s = b.snapshot().ok_or(VfsError::Io)?;
                Ok(format!("{}\n", s.min_freq_hz))
            }),
        );
    }
    {
        let b = backend.clone();
        dmc_dir.add(
            "max_freq",
            ro_attr(fs.clone(), move || {
                let s = b.snapshot().ok_or(VfsError::Io)?;
                Ok(format!("{}\n", s.max_freq_hz))
            }),
        );
    }
    {
        let b = backend.clone();
        dmc_dir.add(
            "governor",
            ro_attr(fs.clone(), move || {
                let s = b.snapshot().ok_or(VfsError::Io)?;
                Ok(format!("{}\n", s.governor))
            }),
        );
    }
    {
        let b = backend.clone();
        dmc_dir.add(
            "vdd_ddr_uv",
            ro_attr(fs.clone(), move || {
                let s = b.snapshot().ok_or(VfsError::Io)?;
                if s.ddr_source != "on_vsel" { return Err(VfsError::Io); }
                Ok(format!("{}\n", s.vdd_ddr_uv))
            }),
        );
    }
    {
        let b = backend.clone();
        dmc_dir.add(
            "vdd_logic_uv",
            ro_attr(fs.clone(), move || {
                let s = b.snapshot().ok_or(VfsError::Io)?;
                if s.logic_source != "on_vsel" { return Err(VfsError::Io); }
                Ok(format!("{}\n", s.vdd_logic_uv))
            }),
        );
    }
    {
        let b = backend.clone();
        dmc_dir.add(
            "temp_mc",
            ro_attr(fs.clone(), move || {
                let s = b.snapshot().ok_or(VfsError::Io)?;
                let temp = s.temp_mc.ok_or(VfsError::Io)?;
                Ok(format!("{temp}\n"))
            }),
        );
    }
    {
        let b = backend.clone();
        dmc_dir.add(
            "scaling_mode",
            ro_attr(fs.clone(), move || {
                let s = b.snapshot().ok_or(VfsError::Io)?;
                Ok(format!("{}\n", s.scaling_mode))
            }),
        );
    }
    {
        let b = backend.clone();
        dmc_dir.add(
            "sip_version",
            ro_attr(fs.clone(), move || {
                let s = b.snapshot().ok_or(VfsError::Io)?;
                match s.sip_version {
                    Some(ver) => Ok(format!("{ver:#010x}\n")),
                    None => Ok(String::from("unavailable\n")),
                }
            }),
        );
    }

    for name in ["vdd_ddr_source", "vdd_logic_source", "faulted"] {
        let b = backend.clone();
        dmc_dir.add(name, ro_attr(fs.clone(), move || {
            let s = b.snapshot().ok_or(VfsError::Io)?;
            let text = match name {
                "vdd_ddr_source" => s.ddr_source,
                "vdd_logic_source" => s.logic_source,
                _ => if s.faulted { "1" } else { "0" },
            };
            Ok(format!("{text}\n"))
        }));
    }
    let mut userspace = DirMapping::new();
    {
        let b = backend;
        userspace.add(
            "set_freq",
            rw_attr(
                fs.clone(),
                RwFile::new(move |req| match req {
                    SimpleFileOperation::Read => {
                        let s = b.snapshot().ok_or(VfsError::Io)?;
                        Ok(Some(format!("{}\n", s.cur_freq_hz).into_bytes()))
                    }
                    SimpleFileOperation::Write(data) => {
                        if !b.is_privileged() {
                            return Err(VfsError::PermissionDenied);
                        }
                        let text = core::str::from_utf8(data)
                            .map_err(|_| VfsError::InvalidInput)?
                            .trim();
                        if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
                            return Err(VfsError::InvalidInput);
                        }
                        let hz = text.parse::<u64>().map_err(|_| VfsError::InvalidInput)?;
                        b.set_frequency(hz).map_err(map_dmc_err)?;
                        Ok(None)
                    }
                }),
            ),
        );
    }
    dmc_dir.add(
        "userspace",
        SimpleDir::new_maker(fs.clone(), Arc::new(userspace)),
    );

    let mut root = DirMapping::new();
    root.add("dmc", SimpleDir::new_maker(fs.clone(), Arc::new(dmc_dir)));
    SimpleDir::new_maker(fs, Arc::new(root))
}

#[cfg(all(test, not(axtest)))]
mod tests {
    use alloc::vec;
    use core::sync::atomic::{AtomicBool, Ordering};

    use ax_fs_ng::vfs::FsContext;
    use ax_sync::RawSpinLock;
    use axfs_ng_vfs::Mountpoint;

    use super::*;

    struct MockDmcBackend {
        snap: RawSpinLock<DmcSnapshot>,
        active: AtomicBool,
        privileged: AtomicBool,
    }

    impl MockDmcBackend {
        fn new(active: bool, privileged: bool) -> Arc<Self> {
            Arc::new(Self {
                snap: RawSpinLock::new(DmcSnapshot {
                    cur_freq_hz: 1_560_000_000,
                    available_frequencies_hz: vec![528_000_000, 1_560_000_000, 2_736_000_000],
                    min_freq_hz: 528_000_000,
                    max_freq_hz: 2_736_000_000,
                    vdd_ddr_uv: 750_000,
                    vdd_logic_uv: 750_000,
                    ddr_source: "on_vsel",
                    logic_source: "on_vsel",
                    temp_mc: Some(41_500),
                    scaling_mode: if active { "active" } else { "read-only" },
                    governor: if active { "userspace" } else { "readonly" },
                    sip_version: Some(0x102),
                    faulted: false,
                }),
                active: AtomicBool::new(active),
                privileged: AtomicBool::new(privileged),
            })
        }
    }

    impl DevfreqBackend for MockDmcBackend {
        fn snapshot(&self) -> Option<DmcSnapshot> {
            Some(self.snap.lock().clone())
        }

        fn set_frequency(&self, hz: u64) -> Result<(), DmcControlError> {
            if !self.active.load(Ordering::Relaxed) {
                return Err(DmcControlError::ReadOnly);
            }
            let mut s = self.snap.lock();
            if !s.available_frequencies_hz.contains(&hz) {
                return Err(DmcControlError::InvalidFrequency);
            }
            s.cur_freq_hz = hz;
            s.vdd_ddr_uv = if hz == 2_736_000_000 { 825_000 } else { 750_000 };
            Ok(())
        }

        fn is_privileged(&self) -> bool {
            self.privileged.load(Ordering::Relaxed)
        }
    }

    fn build_devfreq_fs(backend: Arc<MockDmcBackend>) -> FsContext {
        let fs = SimpleFs::new_with("sysfs".into(), 0x62656572, move |fs| {
            let mut class = DirMapping::new();
            class.add("devfreq", class_dir(fs.clone()));
            let mut virt = DirMapping::new();
            virt.add("devfreq", virtual_dir_with(fs.clone(), backend.clone()));
            let mut devices = DirMapping::new();
            devices.add("virtual", SimpleDir::new_maker(fs.clone(), Arc::new(virt)));
            let mut root = DirMapping::new();
            root.add("class", SimpleDir::new_maker(fs.clone(), Arc::new(class)));
            root.add(
                "devices",
                SimpleDir::new_maker(fs.clone(), Arc::new(devices)),
            );
            SimpleDir::new_maker(fs, Arc::new(root))
        });
        FsContext::new(Mountpoint::new_root(&fs).root_location())
    }

    fn read_str(ctx: &FsContext, path: &str) -> String {
        let loc = ctx.resolve(path).unwrap();
        let mut buf = vec![0u8; 256];
        let n = loc.entry().as_file().unwrap().read_at(&mut buf, 0).unwrap();
        String::from_utf8(buf[..n].to_vec()).unwrap()
    }

    #[test]
    fn devfreq_class_symlink_telemetry_and_stage_a_rejection() {
        let backend = MockDmcBackend::new(false, false);
        let ctx = build_devfreq_fs(backend.clone());

        assert_eq!(read_str(&ctx, "/class/devfreq/dmc/cur_freq"), "1560000000\n");
        assert_eq!(
            read_str(&ctx, "/class/devfreq/dmc/available_frequencies"),
            "528000000 1560000000 2736000000\n"
        );
        assert_eq!(read_str(&ctx, "/class/devfreq/dmc/min_freq"), "528000000\n");
        assert_eq!(read_str(&ctx, "/class/devfreq/dmc/max_freq"), "2736000000\n");
        assert_eq!(read_str(&ctx, "/class/devfreq/dmc/governor"), "readonly\n");
        assert_eq!(read_str(&ctx, "/class/devfreq/dmc/vdd_ddr_uv"), "750000\n");
        assert_eq!(read_str(&ctx, "/class/devfreq/dmc/vdd_logic_uv"), "750000\n");
        assert_eq!(read_str(&ctx, "/class/devfreq/dmc/temp_mc"), "41500\n");
        assert_eq!(read_str(&ctx, "/class/devfreq/dmc/scaling_mode"), "read-only\n");
        assert_eq!(read_str(&ctx, "/class/devfreq/dmc/sip_version"), "0x00000102\n");

        // RO attributes have 0o444 and reject writes.
        let ro = ctx.resolve("/class/devfreq/dmc/cur_freq").unwrap();
        assert_eq!(ro.metadata().unwrap().mode.bits(), 0o444);
        assert_eq!(
            ro.entry().as_file().unwrap().write_at(b"528000000", 0),
            Err(VfsError::PermissionDenied)
        );

        let set_freq = ctx.resolve("/class/devfreq/dmc/userspace/set_freq").unwrap();
        assert_eq!(set_freq.metadata().unwrap().mode.bits(), 0o644);
        // Unprivileged -> EPERM.
        assert_eq!(
            set_freq.entry().as_file().unwrap().write_at(b"2736000000\n", 0),
            Err(VfsError::PermissionDenied)
        );
        // Privileged in Stage A -> EOPNOTSUPP (Unsupported).
        backend.privileged.store(true, Ordering::Relaxed);
        assert_eq!(
            set_freq.entry().as_file().unwrap().write_at(b"2736000000\n", 0),
            Err(VfsError::Unsupported)
        );
    }

    #[test]
    fn devfreq_stage_b_validates_and_applies_frequencies() {
        let backend = MockDmcBackend::new(true, true);
        let ctx = build_devfreq_fs(backend);
        let set_freq = ctx.resolve("/class/devfreq/dmc/userspace/set_freq").unwrap();

        assert_eq!(
            set_freq.entry().as_file().unwrap().write_at(b"not-a-num", 0),
            Err(VfsError::InvalidInput)
        );
        assert_eq!(
            set_freq.entry().as_file().unwrap().write_at(b"1068000000", 0),
            Err(VfsError::InvalidInput)
        );
        for bad in [
            &b"+2736000000\n"[..],
            b"-1\n",
            b"   \n",
            b"18446744073709551615\n",
        ] {
            assert_eq!(
                set_freq.entry().as_file().unwrap().write_at(bad, 0),
                Err(VfsError::InvalidInput)
            );
        }
        // Non-zero write offset must fail with EINVAL.
        assert_eq!(
            set_freq.entry().as_file().unwrap().write_at(b"2736000000", 1),
            Err(VfsError::InvalidInput)
        );
        set_freq
            .entry()
            .as_file()
            .unwrap()
            .write_at(b"2736000000\n", 0)
            .unwrap();
        assert_eq!(read_str(&ctx, "/class/devfreq/dmc/cur_freq"), "2736000000\n");
        assert_eq!(read_str(&ctx, "/class/devfreq/dmc/vdd_ddr_uv"), "825000\n");
        assert_eq!(
            read_str(&ctx, "/class/devfreq/dmc/userspace/set_freq"),
            "2736000000\n"
        );
    }
}
