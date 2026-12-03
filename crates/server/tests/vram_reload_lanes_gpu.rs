//! A 27B reload below eight decode lanes adds back no more than the process
//! holds (GitHub #700). After its teardown a load leaves the CUDA context and
//! the 27B's per-process state, which a reload in the same process adds back
//! to the free memory NVML reads; where the driver reports no figure for the
//! process (Windows, WSL) the add-back is the context and the state the
//! process's loads left by their lanes and drafter, and a load at fewer lanes
//! leaves less than the eight lanes' state. Before #700 every load added
//! back the eight lanes': 49.9 MB more than the process held at one lane.
//!
//! Each case is a cold load, its teardown and a reload, in a process of its
//! own: the process keeps the state of its widest 27B load for its context's
//! life, and the cold load must make and measure the context, so each test
//! runs again in a child process that loads nothing else
//! ([`in_a_fresh_process`]). The cases are the loads below eight lanes the
//! profiles start: DFlash2 at one and four lanes on the NVFP4 artifact, at
//! `vram_reload_gpu`'s shape (the four lanes' entry serves five to seven),
//! and one lane of the MTP head there; `rtx-16gb`'s two lanes of DFlash2 on
//! the 16 GB 27B and `rtx-12gb`'s one lane of the MTP head on the 12 GB 27B,
//! both under their profiles on the RTX 5090 inside their cards' memory
//! (`--vram-budget-bytes`): with the 12 GB profile's 512 MiB headroom on the
//! whole 5090, one run on 2026-12-03 read the process holding 333,324,288 B
//! after its teardown, less than the context it had measured, where inside
//! 12 GiB the case read as on every other run. On Windows each reload's
//! add-back is held to the process's own WDDM dedicated usage after the
//! teardown, within [`HELD_SLACK_BYTES`], and every case prints what the
//! process holds past its context, the figure the tables in `ignis_runtime`
//! were read from. Each reload's pool is held to within 1% of its cold
//! start's; under a named budget the pool is sized from the budget, not from
//! the memory free, so there the held check is the one that bites. Run under `scripts/gpu-profile.ps1` only
//! (`IGNIS_GPU_PROFILE=1`). Machine-local paths: the three artifacts in the
//! models folder (the NVFP4 one at `IGNIS_ARTIFACT_27B` too), which CI does
//! not have.

#![cfg(feature = "cuda")]

use std::path::Path;

use ignis_artifact::CudaDevice;
use ignis_core::gpu_profile;

const NVFP4: &str = r"F:\ai\q38\ninfer-models\qwen3_8_27b_nvfp4full-v2.ninfer";
/// The 16 GB 27B, `qwen3.8-27b-16g`'s artifact.
const TRELLIS_16GB: &str = r"F:\ai\q38\ninfer-models\qwen3_8_27b_trellis_sc30-v2.ninfer";
/// The 12 GB 27B, `qwen3.8-27b-12g`'s artifact.
const TRELLIS_12GB: &str = r"F:\ai\q38\ninfer-models\qwen3_8_27b_trellis_ig28-v2.ninfer";
const MODEL_27B: &str = "qwen3.8-27b";

/// Set in the child process a test runs again in ([`in_a_fresh_process`]).
const CHILD: &str = "IGNIS_VRAM_RELOAD_LANES_CHILD";

/// How much more than the process holds the add-back may be: the 2 MiB the
/// 27B's state reads apart from one run to the next with the copy-free decode
/// graphs (GitHub #680), and as much again.
#[cfg(windows)]
const HELD_SLACK_BYTES: u64 = 4 << 20;

/// Run `test` again in a child process of this binary, and pass or fail with
/// it; `None` in the child itself, which loads.
fn in_a_fresh_process(test: &str) -> Option<()> {
    if std::env::var_os(CHILD).is_some() {
        return None;
    }
    let status = std::process::Command::new(std::env::current_exe().expect("this test binary"))
        .args([test, "--exact", "--ignored", "--nocapture", "--test-threads=1"])
        .env(CHILD, "1")
        .status()
        .expect("the child runs");
    assert!(status.success(), "{test} in its own process failed: {status}");
    Some(())
}

/// The options of a load with `flags` after the idle unload turned off
/// (ADR 0049): the reload is the test's. Prompt reuse's host tiers are off,
/// the KV-RAM arena and the retained host slots: host memory, which the
/// device's state does not count, and which a machine whose RAM other work
/// holds may not have (a run on 2026-12-03 had 6.5 GiB available).
fn options(flags: &[&str]) -> ignis_server::config::Config {
    let host_tiers_off = ["--model-idle-unload", "0", "--qwen38-reuse-kv-host-pool-bytes", "0", "--qwen38-reuse-retained-host", "0"];
    let args: Vec<String> = host_tiers_off.iter().chain(flags).map(|flag| flag.to_string()).collect();
    match ignis_server::config::resolve(&args, |_| None).expect("the options resolve") {
        ignis_server::config::ConfigOutcome::Config(config) => {
            ignis_server::config::Config { model: MODEL_27B.to_owned(), model_named: true, ..config }
        }
        _ => unreachable!("flags without --help are a config"),
    }
}

/// One load of `artifact` under `options`, torn down before it returns: its
/// KV pool's pages; `None` when the GPU profile says to skip.
fn one_load(artifact: &Path, options: &ignis_server::config::Config) -> Option<u32> {
    let loaded = match ignis_server::load::prepare_model(options, artifact).and_then(ignis_server::load::load_model) {
        Ok(loaded) => loaded,
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("load {}: {e}", artifact.display()));
            return None;
        }
    };
    let reservations = loaded.reservations.as_ref().expect("a text load reserves its pool");
    let lanes = loaded.model.engine().map(|engine| engine.max_in_flight());
    println!(
        "27B load at {lanes:?} lanes: cuda_context {} B, budget {} B, {} KV pages",
        reservations.lines.cuda_context, reservations.budget_bytes, reservations.kv_pool_pages
    );
    let pages = reservations.kv_pool_pages;
    loaded.model.shut_down();
    drop(loaded);
    Some(pages)
}

/// This process's dedicated device memory, as WDDM counts it
/// (`\GPU Process Memory(pid_*)\Dedicated Usage`, Task Manager's figure).
#[cfg(windows)]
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

/// The case `name`: a cold load of `artifact` under `flags`, its teardown,
/// what a reload adds back against what the process holds, and the reload.
fn a_reload_adds_back_no_more_than_the_process_holds(test: &str, name: &str, artifact: &str, flags: &[&str]) {
    if in_a_fresh_process(test).is_some() {
        return;
    }
    let artifact = if artifact == NVFP4 { std::env::var("IGNIS_ARTIFACT_27B").unwrap_or_else(|_| NVFP4.to_owned()) } else { artifact.to_owned() };
    let artifact = Path::new(&artifact);
    if !artifact.exists() && gpu_profile::skip_or_fail(&format!("artifact absent: {}", artifact.display())) {
        return;
    }
    assert!(!CudaDevice::context_created(), "{name}: the cold load must make this process's context");
    let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().expect("runtime");
    let _guard = runtime.enter();
    let options = options(flags);

    let Some(cold) = one_load(artifact, &options) else {
        return;
    };
    assert!(ignis_runtime::qwen27b_loaded(), "{name}: the cold load left the 27B's per-process state behind");
    let reading = CudaDevice::context_reading().expect("the cold load made the context");
    let context = ignis_runtime::ContextCharge::of(reading);
    assert_eq!(context.source, ignis_runtime::ContextSource::Measured, "{name}: the context was not measured: {reading}");
    let process_bytes = CudaDevice::nvml_process_bytes(0);
    let added_back = ignis_runtime::held_before_load(
        ignis_core::compute::ModelFamily::Qwen38_27b,
        Some(context),
        ignis_runtime::qwen27b_state(),
        process_bytes,
    );
    println!(
        "{name}: context measured at {} B ({reading}); per-process figure {process_bytes:?}; a reload adds back {} B ({})",
        context.bytes,
        added_back.bytes,
        added_back.source.as_str()
    );
    #[cfg(windows)]
    {
        let held = process_dedicated_bytes();
        println!(
            "{name}: after the teardown the process holds {held} B, {} B past its context; a reload adds back {} B, {} B under it",
            held as i64 - context.bytes as i64,
            added_back.bytes,
            held as i64 - added_back.bytes as i64
        );
        assert!(
            added_back.bytes <= held + HELD_SLACK_BYTES,
            "{name}: a reload adds back {} B against the {held} B the process holds after the teardown: more than {HELD_SLACK_BYTES} B over",
            added_back.bytes
        );
    }
    let reload = one_load(artifact, &options).expect("the reload loads what the cold start loaded");
    println!("{name}: KV pool, cold {cold} pages, reload {reload} pages");
    assert!(
        cold.abs_diff(reload) <= cold / 100,
        "{name}: the reload planned {reload} pages against the cold start's {cold}: more than 1% apart"
    );
}

/// `vram_reload_gpu`'s shape: DFlash2 at seven drafts, the shape policy
/// `aggregate`, a context that fits beside the desktop.
const NVFP4_SHAPE: [&str; 8] =
    ["--model-max-context", "16384", "--spec-backend", "dflash2", "--spec-shape-policy", "aggregate", "--spec-draft-tokens", "7"];

#[test]
#[ignore = "GPU profile only: the real 27B artifact, and the card exclusively"]
fn a_reload_at_one_lane_of_dflash2_adds_back_no_more_than_the_process_holds() {
    let flags = [&NVFP4_SHAPE[..], &["--spec-decode-lanes", "1"]].concat();
    a_reload_adds_back_no_more_than_the_process_holds(
        "a_reload_at_one_lane_of_dflash2_adds_back_no_more_than_the_process_holds",
        "NVFP4, DFlash2, one lane",
        NVFP4,
        &flags,
    );
}

#[test]
#[ignore = "GPU profile only: the real 27B artifact, and the card exclusively"]
fn a_reload_at_four_lanes_of_dflash2_adds_back_no_more_than_the_process_holds() {
    let flags = [&NVFP4_SHAPE[..], &["--spec-decode-lanes", "4"]].concat();
    a_reload_adds_back_no_more_than_the_process_holds(
        "a_reload_at_four_lanes_of_dflash2_adds_back_no_more_than_the_process_holds",
        "NVFP4, DFlash2, four lanes",
        NVFP4,
        &flags,
    );
}

#[test]
#[ignore = "GPU profile only: the real 27B artifact, and the card exclusively"]
fn a_reload_at_one_lane_of_mtp_adds_back_no_more_than_the_process_holds() {
    a_reload_adds_back_no_more_than_the_process_holds(
        "a_reload_at_one_lane_of_mtp_adds_back_no_more_than_the_process_holds",
        "NVFP4, MTP, one lane",
        NVFP4,
        &["--model-max-context", "16384", "--spec-backend", "mtp", "--spec-draft-tokens", "7", "--spec-decode-lanes", "1"],
    );
}

#[test]
#[ignore = "GPU profile only: the real 16 GB 27B artifact, and the card exclusively"]
fn a_reload_of_the_16gb_27b_under_its_profile_adds_back_no_more_than_the_process_holds() {
    a_reload_adds_back_no_more_than_the_process_holds(
        "a_reload_of_the_16gb_27b_under_its_profile_adds_back_no_more_than_the_process_holds",
        "16 GB 27B, rtx-16gb (DFlash2, two lanes)",
        TRELLIS_16GB,
        &["--profile", "rtx-16gb", "--vram-budget-bytes", "17179869184", "--model-loop-guard", "off"],
    );
}

#[test]
#[ignore = "GPU profile only: the real 12 GB 27B artifact, and the card exclusively"]
fn a_reload_of_the_12gb_27b_under_its_profile_adds_back_no_more_than_the_process_holds() {
    a_reload_adds_back_no_more_than_the_process_holds(
        "a_reload_of_the_12gb_27b_under_its_profile_adds_back_no_more_than_the_process_holds",
        "12 GB 27B, rtx-12gb (MTP, one lane)",
        TRELLIS_12GB,
        &["--profile", "rtx-12gb", "--vram-budget-bytes", "12884901888", "--model-loop-guard", "off"],
    );
}
