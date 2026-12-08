//! What this machine has now of each need (#904), measured as the library
//! measures it where the test would: the available physical memory as
//! `ignis_core::residency::available_physical_bytes` reads it before a load's
//! host plan (Windows `GlobalMemoryStatusEx`'s `ullAvailPhys`, Linux
//! `/proc/meminfo`'s `MemAvailable`; the library also caps the latter by the
//! process's cgroup limits, which a profile run outside a container does not
//! have), and the free space of the KV-disk test volume as
//! `ignis_artifact::volume_free_bytes` reads it for the tier (Windows
//! `GetDiskFreeSpaceExW`'s space free to the caller, Linux the space `df`
//! reports available). The crate has no dependencies, so it reads them itself.

use std::path::{Path, PathBuf};

use ignis_gpu_plan::Machine;

/// The KV-disk tests' directory: `IGNIS_KV_DISK_TEST_DIR`, or the worktree's
/// `.scratch/kv-disk-gpu` (each test's default), measured at its nearest
/// existing ancestor, since a test creates it.
fn kv_disk_dir(repo: &Path) -> PathBuf {
    std::env::var_os("IGNIS_KV_DISK_TEST_DIR").map_or_else(|| repo.join(".scratch").join("kv-disk-gpu"), PathBuf::from)
}

pub fn measure(repo: &Path) -> Machine {
    let dir = kv_disk_dir(repo);
    let existing = dir.ancestors().find(|ancestor| ancestor.is_dir()).map(Path::to_path_buf);
    Machine {
        available_ram: imp::available_physical_bytes(),
        kv_disk_free: existing.as_deref().and_then(imp::volume_free_bytes),
        kv_disk_dir: dir.display().to_string(),
    }
}

#[cfg(windows)]
mod imp {
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    /// `MEMORYSTATUSEX` (sysinfoapi.h).
    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
        fn GetDiskFreeSpaceExW(directory: *const u16, free_to_caller: *mut u64, total: *mut u64, free: *mut u64) -> i32;
    }

    pub fn available_physical_bytes() -> Option<u64> {
        let mut status = MemoryStatusEx {
            length: std::mem::size_of::<MemoryStatusEx>() as u32,
            memory_load: 0,
            total_phys: 0,
            avail_phys: 0,
            total_page_file: 0,
            avail_page_file: 0,
            total_virtual: 0,
            avail_virtual: 0,
            avail_extended_virtual: 0,
        };
        // SAFETY: `status` is a properly sized, writable MEMORYSTATUSEX whose
        // `dwLength` is set, as the API requires.
        let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
        (ok != 0).then_some(status.avail_phys)
    }

    pub fn volume_free_bytes(path: &Path) -> Option<u64> {
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        let mut free_to_caller: u64 = 0;
        // SAFETY: `wide` is a NUL-terminated UTF-16 path; the three outputs
        // are optional, and only the first is asked for.
        let ok = unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut free_to_caller, std::ptr::null_mut(), std::ptr::null_mut()) };
        (ok != 0).then_some(free_to_caller)
    }
}

#[cfg(not(windows))]
mod imp {
    use std::path::Path;
    use std::process::Command;

    pub fn available_physical_bytes() -> Option<u64> {
        let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
        let line = meminfo.lines().find(|line| line.starts_with("MemAvailable:"))?;
        let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
        kib.checked_mul(1024)
    }

    /// `df -P -k`'s available column: POSIX output, one line per volume.
    pub fn volume_free_bytes(path: &Path) -> Option<u64> {
        let output = Command::new("df").arg("-P").arg("-k").arg(path).output().ok()?;
        if !output.status.success() {
            return None;
        }
        let text = String::from_utf8_lossy(&output.stdout);
        let kib: u64 = text.lines().nth(1)?.split_whitespace().nth(3)?.parse().ok()?;
        kib.checked_mul(1024)
    }
}
