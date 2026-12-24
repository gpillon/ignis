//! This process's own device memory, which another program on the card cannot
//! move, as the card's free memory is (GitHub #1024). Included by path from
//! the GPU tests that hold what a load takes.

/// The process's dedicated device memory as WDDM counts it
/// (`\GPU Process Memory(pid_*)\Dedicated Usage`, Task Manager's figure): NVML
/// tells no figure for a process there.
#[cfg(windows)]
pub fn process_vram_bytes() -> Option<u64> {
    let counter = format!(
        r"(Get-Counter '\GPU Process Memory(pid_{}_*)\Dedicated Usage').CounterSamples | Measure-Object CookedValue -Sum | ForEach-Object {{ [uint64]$_.Sum }}",
        std::process::id()
    );
    let out = std::process::Command::new("powershell")
        .args(["-NoProfile", "-Command", &counter])
        .output()
        .expect("powershell reads the WDDM counter");
    let text = String::from_utf8_lossy(&out.stdout);
    Some(text.trim().parse().unwrap_or_else(|_| panic!("the WDDM counter reads as bytes, not {text:?}")))
}

/// The process's device memory on the first card by NVML's per-process
/// accounting; `None` where the driver tells none for it.
#[cfg(not(windows))]
pub fn process_vram_bytes() -> Option<u64> {
    ignis_artifact::CudaDevice::nvml_process_bytes(0)
}
