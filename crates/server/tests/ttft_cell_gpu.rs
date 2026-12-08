//! The G2 measurement instrument against a live `ignis-server` (P2-05,
//! GitHub #87): one TTFT cell, end to end, over real HTTP.
//!
//! The instrument's arithmetic — exact prompt lengths, per-sample prompt
//! distinctness, the median, the void rule, every gate refusal — is
//! CPU-unit-tested in `ignis-bench` (`ttft.rs`, `g2.rs`,
//! `tests/ttft_cell.rs`). What only a real engine can show is the part the
//! mock cannot fake: that a prompt generated to N post-template tokens with
//! *this* artifact's tokenizer and chat template is a prompt the real
//! server counts as N, and that the server's own usage figures come back
//! saying it computed all N. That is the smoke run this file is.
//!
//! It uses the production stack unchanged: the real GPU-backed scheduler
//! behind the real axum router, bound to a real localhost port, driven by
//! the same `ignis_bench::client::HttpEndpoint` that will drive the
//! reference at the gate (spec `02-real-prefill.md`: ignis and the
//! reference are measured by one instrument).
//!
//! Explicit GPU profile (ADR 0006, GitHub #38): outside `IGNIS_GPU_PROFILE=1`
//! a missing artifact, GPU, or kernel error is a **skip**; under the profile
//! the same condition is a **hard failure**. Run via `scripts/gpu-profile.ps1`.

#![cfg(feature = "cuda")]

mod support;

use std::path::PathBuf;
use std::time::Duration;

use ignis_artifact::machine_path;

use ignis_bench::client::HttpEndpoint;
use ignis_bench::ttft::{self, CellSpec, TtftConfig};
use ignis_server::runtime::EngineShape;
use support::live_server::LiveServer;

fn artifact() -> PathBuf { machine_path("IGNIS_ARTIFACT_27B") }
const MODEL: &str = "qwen3.8-27b";

/// The smoke cell. Small enough to be a smoke run rather than a gate run
/// (the 8K and 32K cells are #88's job, on a free GPU) but large enough
/// that "the whole prompt was computed" means something.
const CELL_TOKENS: u32 = 1_024;

/// Samples for the smoke run. The statistic is not what is being checked
/// here — coldness is — so two samples plus the warmup is enough.
const CELL_SAMPLES: usize = 2;

/// The server's own request deadline for this run: generous, so the cell
/// measures the engine rather than a timeout.
const SERVER_TIMEOUT: Duration = Duration::from_secs(600);

/// Start the live server, or `None` when the GPU profile says to skip.
/// The harness itself (and its GPU-safe teardown) lives in
/// `support::live_server`, shared with the other GPU-profile tests.
fn live_server() -> Option<LiveServer> {
    LiveServer::start(&artifact().to_string_lossy(), MODEL, EngineShape::default(), SERVER_TIMEOUT)
}

#[test]
#[ignore = "GPU profile only: scripts/gpu-profile.ps1"]
fn a_ttft_cell_against_a_live_ignis_server_is_all_cold() {
    let Some(server) = live_server() else { return };
    let ep = HttpEndpoint::new(&server.url);
    let models = ep.list_models().unwrap_or_else(|e| panic!("GET /v1/models: {e}"));
    assert_eq!(models.first().map(String::as_str), Some(MODEL), "the loaded model is listed first: {models:?}");

    // The acceptance criterion (GitHub #87) is a *record*, not a bare cell
    // measurement: `ttft::measure` is the same entry point a real gate run
    // uses, so this smoke run exercises the record's identity (session,
    // engine, artifact, profile, date) along with the cell itself.
    let cfg = TtftConfig {
        cells: vec![CellSpec { prompt_tokens: CELL_TOKENS, samples: CELL_SAMPLES }],
        max_tokens: ttft::DEFAULT_MAX_TOKENS,
        label: "ignis".into(),
        profile: "smoke test".into(),
        artifact: artifact().display().to_string(),
        session: "smoke".into(),
        corpus: None,
        image: None,
    };
    let record = ttft::measure(&ep, &server.frontend, MODEL.into(), server.url.clone(), &cfg);

    assert_eq!(record.session, "smoke");
    assert_eq!(record.engine, MODEL);
    assert_eq!(record.artifact, artifact().display().to_string());
    assert!(record.date.ends_with('Z'), "an RFC 3339 UTC date: {}", record.date);
    assert_eq!(record.cells.len(), 1);

    let cell = &record.cells[0];
    assert!(cell.error.is_none(), "the cell failed: {:?}", cell.error);
    assert_eq!(cell.samples.len(), CELL_SAMPLES);
    // The point of the run: every sample's prefix was cold, proved against
    // the engine's own computed-prefill-token count — not
    // assumed because the prompts looked different.
    assert!(
        cell.all_cold(),
        "every sample must be cold; void: {:?}",
        cell.void_samples()
    );
    for sample in &cell.samples {
        assert_eq!(
            sample.computed_prefill_tokens,
            Some(CELL_TOKENS),
            "the server must report computing the whole {CELL_TOKENS}-token prompt"
        );
    }
    let median = cell.median_ttft_ms.expect("a median");
    assert!(median > 0.0, "a real TTFT was measured: {median} ms");
    eprintln!("ttft {CELL_TOKENS} tokens: median {median:.1} ms over {CELL_SAMPLES} cold samples");
}
