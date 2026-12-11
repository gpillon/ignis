//! GPU coverage for `CudaDevice::nvml_memory` (GitHub #210): the free memory
//! a VRAM budget is derived from counts what this process holds, its CUDA
//! context included, the way nvidia-smi and Task Manager do -- and the
//! context outlives the device that made it (GitHub #324).
//!
//! NVML counts a fresh allocation late (GitHub #424): on the RTX 5090 under
//! WDDM, the free reading right after `cudaMalloc` of 1 GiB missed its last
//! 64 to 448 MiB in 6 of the 20 allocations probed, and a later reading had
//! all of it (27 and 63 ms later, where a probe timed it). So the allocation's
//! reading waits for the count, for at most [`COUNTED_WITHIN`]; its CPU tests
//! feed it injected readings.
//!
//! The first device measures the context it makes from NVML's free memory
//! (GitHub #604), what every VRAM plan charges for it: on Windows the figure
//! is held to the process's WDDM dedicated usage right after the context is
//! made, within [`CONTEXT_WITHIN`]; where the driver reports the process's
//! own memory (native Linux) that figure is printed beside it, a different
//! reading no run here has held it to. The measurement's CPU tests are
//! `ignis-runtime`'s, which falls back where it reads nothing.
//!
//! One card breaks that order by design (ADR 0115): the DGX Spark (GB10,
//! compute capability 12.1) has no NVML memory figure for its unified pool,
//! and the leaf reads it through `cudaMemGetInfo` instead -- whose first call
//! makes the process's primary context. So there the first free reading makes
//! the context, and the free figure counts it from that first reading: by the
//! time `create` measures, no "before the context" figure is left, and the
//! measurement sees only the residue `create` takes beyond the context -- the
//! load stream, the sync event, the driver's bookkeeping -- a small figure or
//! none, never a discrete card's hundreds of MiB (GitHub #604's add-back has
//! nothing to add). The test holds both: the discrete card's order above, and
//! on the Spark that the context is counted from the first reading and never
//! given back.

use std::time::Duration;

#[cfg(feature = "cuda")]
use ignis_artifact::{CudaDevice, Device};
#[cfg(feature = "cuda")]
use ignis_core::gpu_profile;

const GIB: u64 = 1024 * 1024 * 1024;

/// How long a reading waits for NVML to count an allocation in full: some
/// thirty times the longest wait seen (GitHub #424).
const COUNTED_WITHIN: Duration = Duration::from_secs(2);

/// How far the measured context may be from what the process holds right
/// after it is made (GitHub #604).
#[cfg(all(feature = "cuda", windows))]
const CONTEXT_WITHIN: u64 = 16 << 20;

/// This process's dedicated device memory, as WDDM counts it
/// (`\GPU Process Memory(pid_*)\Dedicated Usage`, Task Manager's figure, the
/// counter `CUDA_CONTEXT_BYTES` was read from); `vram_reload_gpu` reads it the
/// same way.
#[cfg(all(feature = "cuda", windows))]
fn process_dedicated_bytes() -> u64 {
    let counter = format!(
        r"(Get-Counter '\GPU Process Memory(pid_{}_*)\Dedicated Usage').CounterSamples | Measure-Object CookedValue -Sum | ForEach-Object {{ [uint64]$_.Sum }}",
        std::process::id()
    );
    let out = std::process::Command::new("powershell")
        .args(["-NoProfile", "-Command", &counter])
        .output()
        .expect("powershell reads the WDDM counter");
    let text = String::from_utf8_lossy(&out.stdout);
    text.trim().parse().unwrap_or_else(|_| panic!("the WDDM counter reads as bytes, not {text:?}"))
}

/// The free memory `read` reports once it counts `bytes` allocated with
/// `free_before` free, or its last reading if it has not counted them within
/// `within`.
/// It reads again after a 1 ms pause, and each NVML read itself takes
/// milliseconds (8 to 45 ms in the probes), so the real cadence is a read every 10 to 50 ms.
fn free_once_counted(mut read: impl FnMut() -> u64, free_before: u64, bytes: u64, within: Duration) -> u64 {
    let deadline = std::time::Instant::now() + within;
    loop {
        let free = read();
        if free_before.saturating_sub(free) >= bytes || std::time::Instant::now() >= deadline {
            return free;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Readings in turn, the last one repeated: NVML as a test injects it.
fn readings(values: &[u64]) -> impl FnMut() -> u64 + '_ {
    let mut next = 0;
    move || {
        let value = values[next.min(values.len() - 1)];
        next += 1;
        value
    }
}

#[test]
fn an_allocation_counted_late_is_read_once_it_is_counted() {
    // GitHub #424's run: 1 GiB taken from 20 GiB free, 960 MiB of it counted
    // at the first reading after the allocation and the rest one reading later.
    let free_before = 20 * GIB;
    let mut reads = 0;
    let values = [free_before - (960 << 20), free_before - GIB];
    let mut nvml = readings(&values);
    let started = std::time::Instant::now();
    let free = free_once_counted(
        || {
            reads += 1;
            nvml()
        },
        free_before,
        GIB,
        COUNTED_WITHIN,
    );
    assert_eq!(free, free_before - GIB);
    // It returns as soon as the allocation is counted, not when the window ends.
    assert_eq!(reads, 2, "it stopped reading once the allocation was counted");
    assert!(started.elapsed() < COUNTED_WITHIN / 10, "waited {:?} for a count that was already there", started.elapsed());
}

#[test]
fn an_allocation_never_counted_is_read_as_it_is_once_the_wait_runs_out() {
    // A free reading that does not count the allocation must still fail the
    // GPU test: the wait ends and hands back what NVML said.
    let free_before = 20 * GIB;
    let started = std::time::Instant::now();
    let free = free_once_counted(readings(&[free_before]), free_before, GIB, Duration::from_millis(20));
    assert_eq!(free, free_before);
    assert!(started.elapsed() >= Duration::from_millis(20), "the wait ended early: {:?}", started.elapsed());
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU profile only: scripts/gpu-profile.ps1"]
fn nvml_free_memory_counts_the_context_and_every_allocation() {
    let (free_before, total) = match CudaDevice::nvml_memory(0) {
        Ok(memory) => memory,
        Err(e) => {
            if gpu_profile::skip_or_fail(&format!("NVML unavailable: {e}")) {
                return;
            }
            unreachable!();
        }
    };
    assert!(free_before > 0 && free_before <= total, "{free_before} of {total}");

    // The DGX Spark (GB10), compute capability 12.1, today's only card of
    // it: NVML has no memory figure for its unified pool and the leaf reads
    // it through `cudaMemGetInfo` instead (kernel/src/device.cu, ADR 0115),
    // whose first call makes the process's primary context. The reading
    // above, then, made the context already, and the discrete card's order
    // -- read free, make the context, read free again (GitHub #210, #604)
    // -- cannot hold: the free figure counts the context from the first
    // reading, and there is no "before" figure that excludes it.
    let (_, (major, minor)) = CudaDevice::identity(0).expect("device identity");
    let unified = (major, minor) == (12, 1);
    println!(
        "card: sm_{major}{minor}, {}",
        if unified {
            "unified memory (the DGX Spark): the leaf's cudaMemGetInfo fallback reads the pool"
        } else {
            "discrete memory: NVML reads it"
        }
    );

    // This binary's one GPU test: nothing has made the context yet -- on a
    // discrete card, literally; on the Spark the driver-level context exists
    // (the first reading made it) but no device has been made on it, which
    // is what `context_created` tells a plan.
    assert!(!CudaDevice::context_created(), "a context before the first device");
    let mut device = CudaDevice::create(0).expect("CUDA device");
    assert!(CudaDevice::context_created(), "the first device made the context");
    // GitHub #604: what the plan charges for the context, measured as it was
    // made, against what the process holds now, before anything else is. On
    // the Spark the context was made by the first free reading, above, so no
    // "before the context" figure is left for the measurement to take a drop
    // from: it sees only the residue `create` takes beyond the context -- the
    // load stream, the sync event, the driver's bookkeeping -- a small figure
    // or none, the consistent reading, since the free figure already counts
    // the context and the plan adds nothing back for it that the reading does
    // not (ADR 0115).
    let reading = CudaDevice::context_reading().expect("the first device measured its context");
    if unified {
        match reading {
            ignis_artifact::ContextReading::Measured(bytes) => assert!(
                bytes < 64 << 20,
                "on unified memory the context was counted by the first reading, so what the measurement takes is the residue `create` left beyond it, not a context: {reading} is far too large for one"
            ),
            ignis_artifact::ContextReading::NotLower { .. } => {}
            other => panic!("on unified memory the context reading is a small residue or none, not: {other}"),
        }
        println!("the context measured at {reading} -- the residue beyond the context the first reading counted");
    } else {
        let measured = match reading {
            ignis_artifact::ContextReading::Measured(bytes) => bytes,
            other => panic!("the first device did not measure its context: {other:?}"),
        };
        println!("the context measured at {measured} B");
        #[cfg(windows)]
        {
            let dedicated = process_dedicated_bytes();
            println!("the process's WDDM dedicated usage with the context alone: {dedicated} B");
            assert!(
                measured.abs_diff(dedicated) <= CONTEXT_WITHIN,
                "the context measured at {measured} B against {dedicated} B of WDDM dedicated usage: more than {CONTEXT_WITHIN} B apart"
            );
        }
    }
    // NVML's per-process figure is another reading than the free memory
    // (ADR 0092), and no run here has one: printed, not held to the context.
    match CudaDevice::nvml_process_bytes(0) {
        Some(held) => println!("NVML's per-process figure with the context alone: {held} B"),
        None => println!("NVML reports no per-process figure here: a reload adds back the context and the state its loads left"),
    }
    let (free_with_context, _) = CudaDevice::nvml_memory(0).expect("NVML after the context");
    if unified {
        // The context was counted by the first reading, above: making the
        // device left the free figure where it was, less noise. On a
        // discrete card this is where the context would drop it.
        assert!(
            free_before.saturating_sub(free_with_context) < 64 << 20,
            "on unified memory the context should already be counted by the first reading, but making the device dropped the free figure by {} B (was {free_before}, now {free_with_context})",
            free_before.saturating_sub(free_with_context)
        );
    } else {
        // The context holds hundreds of MiB; `cudaMemGetInfo` would not see it.
        assert!(
            free_with_context < free_before,
            "creating the context left NVML free memory at {free_with_context} (was {free_before})"
        );
    }

    let buffer = device.allocate(GIB).expect("1 GiB");
    let free_with_buffer = free_once_counted(
        || CudaDevice::nvml_memory(0).expect("NVML after the allocation").0,
        free_with_context,
        GIB,
        COUNTED_WITHIN,
    );
    assert!(
        free_with_context.saturating_sub(free_with_buffer) >= GIB,
        "a 1 GiB allocation moved NVML free memory by {} bytes within {COUNTED_WITHIN:?}",
        free_with_context.saturating_sub(free_with_buffer)
    );
    device.deallocate(buffer).expect("free");

    // GitHub #324: dropping the device keeps the context, so the next load's
    // free reading does not count it -- what `context_created` tells a plan.
    drop(device);
    let (free_after_drop, _) = CudaDevice::nvml_memory(0).expect("NVML after the drop");
    if unified {
        // The 1 GiB buffer is back, and the context was never out of the
        // figure, so the drop moved nothing.
        assert!(
            free_with_context.abs_diff(free_after_drop) < 64 << 20,
            "the drop moved the free figure by {} B on unified memory, where the buffer is back and the context was never out of it (with the context alone {free_with_context}, after the drop {free_after_drop})",
            free_with_context.abs_diff(free_after_drop)
        );
    } else {
        assert!(
            free_before.saturating_sub(free_after_drop) >= 256 << 20,
            "the dropped device gave its context back: NVML free {free_after_drop}, {free_before} before the context"
        );
    }
    assert!(CudaDevice::context_created(), "the context outlives the device");
}
