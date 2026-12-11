//! The memory of a device that shares the host's (the DGX Spark's GB10): NVML
//! has no memory figure there (`nvmlDeviceGetMemoryInfo` answers
//! `NVML_ERROR_NOT_SUPPORTED`, the device having no framebuffer of its own),
//! so what `CudaDevice::nvml_memory` gives is the system's, from
//! `/proc/meminfo`, the source NVIDIA names for it (DGX Spark user guide,
//! "Known Issues"). `cudaMemGetInfo` needs a context and leaves out what the
//! system could reclaim.
//!
//! `MemAvailable` is the free figure: swap is not counted, so a plan never
//! counts on paging. A container's memory limit does not cap it, unlike
//! `ignis_core::residency::available_physical_bytes`: it is the device's
//! memory here, not what the process may take of the host's. Pages reserved
//! for hugetlbfs are not looked at.

/// Free and total bytes of the memory the device shares with the host; `None`
/// where the system does not report both.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn free_and_total() -> Option<(u64, u64)> {
    #[cfg(target_os = "linux")]
    {
        parse(&std::fs::read_to_string("/proc/meminfo").ok()?)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// `MemAvailable` and `MemTotal` of `/proc/meminfo`'s text, in bytes.
/// Compiled on every host, so it is tested everywhere.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse(meminfo: &str) -> Option<(u64, u64)> {
    let bytes = |key: &str| {
        let value = meminfo.lines().find_map(|line| line.strip_prefix(key)?.strip_prefix(':'))?;
        value.trim().strip_suffix("kB")?.trim_end().parse::<u64>().ok()?.checked_mul(1024)
    };
    Some((bytes("MemAvailable")?, bytes("MemTotal")?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_free_figure_is_mem_available_and_the_total_mem_total() {
        let text = "MemTotal:       125513988 kB\nMemFree:         3145728 kB\nMemAvailable:   117440512 kB\nSwapFree:       16777212 kB\n";
        assert_eq!(parse(text), Some((117_440_512 * 1024, 125_513_988 * 1024)));
    }

    #[test]
    fn a_system_that_does_not_report_both_gives_no_figure() {
        for text in ["", "MemTotal: 1 kB\n", "MemAvailable: 1 kB\n", "MemTotal: 1 kB\nMemAvailable: many kB\n", "MemTotal: 1\nMemAvailable: 1\n"] {
            assert_eq!(parse(text), None, "{text:?}");
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_linux_host_reports_both_and_the_free_figure_is_within_the_total() {
        let (free, total) = free_and_total().expect("/proc/meminfo");
        assert!(free > 0 && free <= total, "{free} of {total}");
    }
}
