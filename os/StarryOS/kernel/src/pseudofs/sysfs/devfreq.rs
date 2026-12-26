//! Linux-compatible `/sys/class/devfreq/dmc` sysfs telemetry & gated control.
//!
//! Layout:
//! - `/sys/class/devfreq/dmc` -> symlink `../../devices/virtual/devfreq/dmc`
//! - `/sys/devices/virtual/devfreq/dmc/`:
//!   - Read-only (`0o444`): `cur_freq`, `available_frequencies`, `min_freq`,
//!     `max_freq`, `governor`, `vdd_ddr_uv`, `vdd_logic_uv`, `temp_mc`,
//!     `scaling_mode`, `sip_version`, `vdd_ddr_source`, `vdd_logic_source`, `faulted`,
//!     `cur_freq_valid`, `firmware_frequencies`, `dtb_frequencies`, `intersected_frequencies`.
//!     Firmware ranges are printed as min..=max/step in Hz. A failed firmware
//!     query prints unavailable. An empty successful reply prints an empty line.
//!     Numeric hardware readings fail with EIO when the current sample is invalid.
//!   - Writable (`0o644`, `CAP_SYS_ADMIN` required): `userspace/set_freq`
//!     (returns `EPERM` without `CAP_SYS_ADMIN`, `EOPNOTSUPP` in Stage-A
//!     read-only mode, `EINVAL` on unadvertised/malformed frequencies).

use alloc::{format, string::String, sync::Arc};

use ax_driver::soc::dmc::{self, DmcControlError, DmcFirmwareRate, DmcSnapshot};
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

fn format_firmware_rates(rates: Option<&[DmcFirmwareRate]>) -> String {
    let Some(rates) = rates else {
        return String::from("unavailable\n");
    };
    let mut out = String::new();
    for (i, rate) in rates.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        match rate {
            DmcFirmwareRate::Discrete(hz) => out.push_str(&format!("{hz}")),
            DmcFirmwareRate::Range { min, max, step } => {
                out.push_str(&format!("{min}..={max}/{step}"))
            }
        }
    }
    out.push('\n');
    out
}

type ReadAttribute = (&'static str, fn(&DmcSnapshot) -> VfsResult<String>);

const ATTRIBUTES: &[ReadAttribute] = &[
    ("cur_freq", |s| {
        if !s.cur_freq_valid {
            return Err(VfsError::Io);
        }
        Ok(format!("{}\n", s.cur_freq_hz))
    }),
    ("cur_freq_valid", |s| {
        Ok(format!("{}\n", u8::from(s.cur_freq_valid)))
    }),
    ("firmware_frequencies", |s| {
        Ok(format_firmware_rates(s.firmware_rates.as_deref()))
    }),
    ("dtb_frequencies", |s| {
        Ok(format_hz_list(&s.dtb_frequencies_hz))
    }),
    ("intersected_frequencies", |s| {
        Ok(format_hz_list(&s.intersected_frequencies_hz))
    }),
    ("available_frequencies", |s| {
        Ok(format_hz_list(&s.available_frequencies_hz))
    }),
    ("min_freq", |s| {
        if s.available_frequencies_hz.is_empty() {
            return Err(VfsError::Io);
        }
        Ok(format!("{}\n", s.min_freq_hz))
    }),
    ("max_freq", |s| {
        if s.available_frequencies_hz.is_empty() {
            return Err(VfsError::Io);
        }
        Ok(format!("{}\n", s.max_freq_hz))
    }),
    ("governor", |s| Ok(format!("{}\n", s.governor))),
    ("vdd_ddr_uv", |s| {
        if s.ddr_source != "on_vsel" {
            return Err(VfsError::Io);
        }
        Ok(format!("{}\n", s.vdd_ddr_uv))
    }),
    ("vdd_logic_uv", |s| {
        if s.logic_source != "on_vsel" {
            return Err(VfsError::Io);
        }
        Ok(format!("{}\n", s.vdd_logic_uv))
    }),
    ("vdd_ddr_source", |s| Ok(format!("{}\n", s.ddr_source))),
    ("vdd_logic_source", |s| Ok(format!("{}\n", s.logic_source))),
    ("faulted", |s| Ok(format!("{}\n", u8::from(s.faulted)))),
    ("temp_mc", |s| {
        Ok(format!("{}\n", s.temp_mc.ok_or(VfsError::Io)?))
    }),
    ("scaling_mode", |s| Ok(format!("{}\n", s.scaling_mode))),
    ("sip_version", |s| {
        Ok(match s.sip_version {
            Some(ver) => format!("{ver:#010x}\n"),
            None => String::from("unavailable\n"),
        })
    }),
];

pub(super) fn virtual_dir_with(fs: Arc<SimpleFs>, backend: Arc<dyn DevfreqBackend>) -> DirMaker {
    let mut dmc_dir = DirMapping::new();
    for &(name, read) in ATTRIBUTES {
        let b = backend.clone();
        dmc_dir.add(
            name,
            ro_attr(fs.clone(), move || {
                let snap = b.snapshot().ok_or(VfsError::Io)?;
                read(&snap)
            }),
        );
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
                        let text = match s.requested_hz {
                            Some(hz) => format!("{hz}\n"),
                            None => String::from("undefined\n"),
                        };
                        Ok(Some(text.into_bytes()))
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
                    cur_freq_valid: true,
                    requested_hz: None,
                    firmware_rates: Some(vec![
                        DmcFirmwareRate::Discrete(528_000_000),
                        DmcFirmwareRate::Range {
                            min: 1_560_000_000,
                            max: 2_736_000_000,
                            step: 12_000_000,
                        },
                    ]),
                    dtb_frequencies_hz: vec![
                        528_000_000,
                        1_068_000_000,
                        1_560_000_000,
                        2_736_000_000,
                    ],
                    intersected_frequencies_hz: vec![528_000_000, 1_560_000_000, 2_736_000_000],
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
            s.requested_hz = Some(hz);
            s.cur_freq_hz = hz;
            s.vdd_ddr_uv = if hz == 2_736_000_000 {
                825_000
            } else {
                750_000
            };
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

        assert_eq!(
            read_str(&ctx, "/class/devfreq/dmc/cur_freq"),
            "1560000000\n"
        );
        assert_eq!(
            read_str(&ctx, "/class/devfreq/dmc/available_frequencies"),
            "528000000 1560000000 2736000000\n"
        );
        assert_eq!(read_str(&ctx, "/class/devfreq/dmc/min_freq"), "528000000\n");
        assert_eq!(
            read_str(&ctx, "/class/devfreq/dmc/max_freq"),
            "2736000000\n"
        );
        assert_eq!(read_str(&ctx, "/class/devfreq/dmc/governor"), "readonly\n");
        assert_eq!(read_str(&ctx, "/class/devfreq/dmc/vdd_ddr_uv"), "750000\n");
        assert_eq!(
            read_str(&ctx, "/class/devfreq/dmc/vdd_logic_uv"),
            "750000\n"
        );
        assert_eq!(read_str(&ctx, "/class/devfreq/dmc/temp_mc"), "41500\n");
        assert_eq!(
            read_str(&ctx, "/class/devfreq/dmc/scaling_mode"),
            "read-only\n"
        );
        assert_eq!(
            read_str(&ctx, "/class/devfreq/dmc/sip_version"),
            "0x00000102\n"
        );

        // RO attributes have 0o444 and reject writes.
        let ro = ctx.resolve("/class/devfreq/dmc/cur_freq").unwrap();
        assert_eq!(ro.metadata().unwrap().mode.bits(), 0o444);
        assert_eq!(
            ro.entry().as_file().unwrap().write_at(b"528000000", 0),
            Err(VfsError::PermissionDenied)
        );

        let set_freq = ctx
            .resolve("/class/devfreq/dmc/userspace/set_freq")
            .unwrap();
        assert_eq!(set_freq.metadata().unwrap().mode.bits(), 0o644);
        // Unprivileged -> EPERM.
        assert_eq!(
            set_freq
                .entry()
                .as_file()
                .unwrap()
                .write_at(b"2736000000\n", 0),
            Err(VfsError::PermissionDenied)
        );
        // Privileged in Stage A -> EOPNOTSUPP (Unsupported).
        backend.privileged.store(true, Ordering::Relaxed);
        assert_eq!(
            set_freq
                .entry()
                .as_file()
                .unwrap()
                .write_at(b"2736000000\n", 0),
            Err(VfsError::Unsupported)
        );
    }

    #[test]
    fn devfreq_distinguishes_firmware_tables_and_rejects_stale_samples() {
        let backend = MockDmcBackend::new(false, true);
        let ctx = build_devfreq_fs(backend.clone());
        let read = |name: &str| read_str(&ctx, &format!("/class/devfreq/dmc/{name}"));
        assert_eq!(
            read("firmware_frequencies"),
            "528000000 1560000000..=2736000000/12000000\n"
        );
        assert_eq!(
            read("dtb_frequencies"),
            "528000000 1068000000 1560000000 2736000000\n"
        );
        assert_eq!(
            read("intersected_frequencies"),
            "528000000 1560000000 2736000000\n"
        );
        assert_eq!(read("userspace/set_freq"), "undefined\n");
        {
            let mut s = backend.snap.lock();
            s.firmware_rates = Some(vec![]);
            s.intersected_frequencies_hz.clear();
            s.available_frequencies_hz.clear();
            s.cur_freq_valid = false;
            s.ddr_source = "unavailable";
            s.logic_source = "external_dvs";
        }
        assert_eq!(read("firmware_frequencies"), "\n");
        assert_eq!(read("intersected_frequencies"), "\n");
        assert_eq!(read("available_frequencies"), "\n");
        assert_eq!(read("cur_freq_valid"), "0\n");
        assert_eq!(read("vdd_ddr_source"), "unavailable\n");
        assert_eq!(read("vdd_logic_source"), "external_dvs\n");
        for attr in [
            "cur_freq",
            "vdd_ddr_uv",
            "vdd_logic_uv",
            "min_freq",
            "max_freq",
        ] {
            let loc = ctx.resolve(&format!("/class/devfreq/dmc/{attr}")).unwrap();
            assert_eq!(
                loc.entry().as_file().unwrap().read_at(&mut [0; 32], 0),
                Err(VfsError::Io)
            );
        }
        backend.snap.lock().firmware_rates = None;
        assert_eq!(read("firmware_frequencies"), "unavailable\n");
        assert_eq!(read("userspace/set_freq"), "undefined\n");
    }

    #[test]
    fn devfreq_stage_b_validates_and_applies_frequencies() {
        let backend = MockDmcBackend::new(true, true);
        let ctx = build_devfreq_fs(backend.clone());
        assert_eq!(
            read_str(&ctx, "/class/devfreq/dmc/userspace/set_freq"),
            "undefined\n"
        );
        let set_freq = ctx
            .resolve("/class/devfreq/dmc/userspace/set_freq")
            .unwrap();

        assert_eq!(
            set_freq
                .entry()
                .as_file()
                .unwrap()
                .write_at(b"not-a-num", 0),
            Err(VfsError::InvalidInput)
        );
        assert_eq!(
            set_freq
                .entry()
                .as_file()
                .unwrap()
                .write_at(b"1068000000", 0),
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
            set_freq
                .entry()
                .as_file()
                .unwrap()
                .write_at(b"2736000000", 1),
            Err(VfsError::InvalidInput)
        );
        set_freq
            .entry()
            .as_file()
            .unwrap()
            .write_at(b"2736000000\n", 0)
            .unwrap();
        assert_eq!(
            read_str(&ctx, "/class/devfreq/dmc/cur_freq"),
            "2736000000\n"
        );
        assert_eq!(read_str(&ctx, "/class/devfreq/dmc/vdd_ddr_uv"), "825000\n");
        backend.snap.lock().cur_freq_hz = 528_000_000;
        assert_eq!(read_str(&ctx, "/class/devfreq/dmc/cur_freq"), "528000000\n");
        assert_eq!(
            read_str(&ctx, "/class/devfreq/dmc/userspace/set_freq"),
            "2736000000\n"
        );
    }
}
