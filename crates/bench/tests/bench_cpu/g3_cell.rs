//! The G3 measurement instrument end to end (P3-07, GitHub #100): C=1 /
//! C=4 / ITL measured through the *real* HTTP transport (`HttpEndpoint` /
//! reqwest) against the in-process mock engine, then two records turned
//! into a G3 verdict.
//!
//! CPU-only, in-process (ADR 0006: no GPU, no model, no external engine).
//! Fixture sizes here are small (the mock caps generation at 32 tokens and
//! the filler prompt generator is O(n^2) at production scale — see
//! `ttft::generate_prompt`'s doc comment); the point is the wire contract
//! (per-token SSE timing, the trailing usage chunk, concurrent + sequential
//! request shapes) and the pipeline, not the gate's real numbers.

use crate::common;

use common::MockEngine;
use ignis_bench::client::HttpEndpoint;
use ignis_bench::g3::{self, G3Config, ItlConfig, Record, ThroughputSpec};
use ignis_bench::g3_gate;
use ignis_bench::ttft::PromptTemplate;

/// A template whose post-template token count is the content's whitespace
/// word count — exactly how the mock engine counts a prompt's tokens
/// (`tests/bench_cpu/ttft_cell.rs` uses the same pattern).
struct WordTemplate;

impl PromptTemplate for WordTemplate {
    fn encode_user_message(&self, content: &str) -> Result<Vec<u32>, String> {
        Ok(content
            .split_whitespace()
            .map(|w| w.bytes().fold(7u32, |a, b| a.wrapping_mul(131).wrapping_add(b as u32)))
            .collect())
    }
    fn decode(&self, ids: &[u32]) -> Result<String, String> {
        Ok(ids.iter().map(|id| format!("t{id}")).collect::<Vec<_>>().join(" "))
    }
    /// One terminal token, so the decode lanes ask the engine to suppress
    /// something, the way they do against a real artifact.
    fn eos_token_ids(&self) -> Vec<u32> {
        vec![EOS]
    }
}

/// The terminal token [`WordTemplate`] reports.
const EOS: u32 = 151_645;

fn config(session: &str, label: &str) -> G3Config {
    G3Config {
        label: label.into(),
        profile: format!("{label}-test-profile"),
        artifact: "mock.ninfer".into(),
        session: session.into(),
        throughput: ThroughputSpec { prompt_tokens: 24, max_tokens: 8 },
        itl: ItlConfig {
            prefill_prompt_tokens: 20,
            prefill_max_tokens: 4,
            prefill_count: 3,
            decode_prompt_tokens: 16,
            decode_max_tokens: 32,
            decode_lanes: 2,
        },
        corpus: None,
    }
}

/// A mock engine paced slowly enough that the ITL cell's measurement window
/// spans the prefiller series by a margin rather than by luck.
///
/// The window is bounded above by the decode lanes, and the mock caps a
/// request at 32 tokens, so the *only* way to widen it is the token cadence.
/// At the mock's default 2 ms a lane decodes for 64 ms while three
/// sequential prefill requests cost 3 x (20 ms prefill + 4 tokens + the HTTP
/// round trip) — more than the window on any host, and it passed on Windows
/// only because the round trip happened to be small enough there. The first
/// run of this suite on Linux covered 1 prefiller of 3, two short of what a
/// pooled percentile needs.
///
/// At 8 ms the lane decodes for 256 ms against a series of ~72 ms per
/// prefiller: the two the gate requires are covered with 1.8x of room, and
/// in practice all three are.
///
/// It reports four decode lanes, the most `config()` sends at once: C=4's
/// four sequences (the ITL cell's two lanes and its prefiller are three).
fn engine() -> MockEngine {
    let engine = MockEngine::start();
    engine.state.set_token_interval(std::time::Duration::from_millis(8));
    engine.state.set_decode_lanes(Some(4));
    engine
}

fn measure(engine: &MockEngine, cfg: &G3Config) -> Record {
    let ep = HttpEndpoint::new(engine.url());
    g3::measure(&ep, &WordTemplate, engine.state.model().to_string(), engine.url().to_string(), cfg)
}

#[test]
fn a_record_measures_all_three_cells_cold_over_real_http() {
    let engine = engine();
    let record = measure(&engine, &config("S-cold", "ignis"));

    assert!(record.c1.all_cold(), "bad: {:?}", record.c1.bad_samples());
    assert_eq!(record.c1.samples.len(), 1);
    assert!(record.c4.all_cold(), "bad: {:?}", record.c4.bad_samples());
    assert_eq!(record.c4.samples.len(), 4);
    assert!(record.c1.aggregate_tok_s > 0.0);
    assert!(record.c4.aggregate_tok_s > 0.0);

    assert!(
        record.itl.all_cold(),
        "void: {:?}; lanes: {:?}; error: {:?}; intervals: {}",
        record.itl.void_prefillers(),
        record.itl.lanes,
        record.itl.error,
        record.itl.intervals_ms.len()
    );
    assert_eq!(record.itl.prefillers.len(), 3);
    assert_eq!(record.itl.lanes.len(), 2);
    assert!(
        record.itl.intervals_ms.len() < 62,
        "only intervals overlapping a prefill window belong in the ITL sample"
    );
    assert!(!record.itl.intervals_ms.is_empty());
    assert!(record.itl.prefillers.iter().all(|sample| sample.first_token_ms > sample.started_ms));
    assert!(record.itl.lanes.iter().all(|lane| lane.started_ms >= 0.0));
    let first_prefill_start = record.itl.prefillers[0].started_ms;
    assert!(record.itl.lanes.iter().all(|lane| {
        lane.token_times_ms
            .first()
            .is_some_and(|first| lane.started_ms + first <= first_prefill_start)
    }));
    assert!(record.itl.p95_ms.is_some());

    assert_eq!(record.session, "S-cold");
    assert_eq!(record.label, "ignis");
    assert_eq!(record.engine, engine.state.model());
    assert!(record.date.ends_with('Z'), "an RFC 3339 UTC date: {}", record.date);
}

/// GitHub #426: the mock's models are ignis's and it refuses a non-empty
/// `logit_bias` the way ignis does, so the decode lanes reach it with
/// `ignore_eos` alone, or not at all.
#[test]
fn the_decode_lanes_suppress_eos_on_ignis_with_ignore_eos_alone() {
    let engine = engine();
    let cfg = config("S-eos", "ignis");
    let record = measure(&engine, &cfg);

    assert!(record.itl.lanes.iter().all(|lane| lane.error.is_none()), "{:?}", record.itl.lanes);
    let lanes: Vec<serde_json::Value> = engine
        .state
        .bodies()
        .into_iter()
        .filter(|body| body["max_tokens"] == cfg.itl.decode_max_tokens)
        .collect();
    assert_eq!(lanes.len(), cfg.itl.decode_lanes, "one body per decode lane");
    for body in &lanes {
        assert_eq!(body["ignore_eos"], true, "{body}");
        assert!(body.get("logit_bias").is_none(), "{body}");
    }
}

/// GitHub #782: a load refuses a request past its decode lanes (`503
/// engine_full`, and HTTP never queues), so g3 asks the load how many it
/// decodes at once before it sends anything. The `rtx5090` profile runs
/// Flash-Next at three; the ITL cell's four lanes and its prefiller need
/// five.
#[test]
fn a_load_with_fewer_lanes_than_the_run_sends_is_refused_before_any_request() {
    let engine = engine();
    engine.state.set_decode_lanes(Some(3));
    let mut cfg = config("S-lanes", "ignis");
    cfg.itl.decode_lanes = 4;
    let record = measure(&engine, &cfg);

    assert!(engine.state.bodies().is_empty(), "no request is sent: {:?}", engine.state.bodies());
    for (cell, error) in [("C=1", &record.c1.error), ("C=4", &record.c4.error), ("ITL", &record.itl.error)] {
        let error = error.as_deref().unwrap_or_else(|| panic!("{cell} must fail"));
        assert!(error.contains("3 decode lanes") && error.contains("needs 5"), "{cell}: {error}");
        assert!(error.contains("--spec-decode-lanes 5"), "{cell} names the launch: {error}");
    }
    assert!(!record.itl.all_cold());
}

/// One lane fewer than C=4 sends refuses the run too, even where the ITL
/// cell alone would fit.
#[test]
fn a_load_with_fewer_lanes_than_c4_sends_is_refused() {
    let engine = engine();
    engine.state.set_decode_lanes(Some(3));
    let record = measure(&engine, &config("S-c4-lanes", "ignis"));

    assert!(engine.state.bodies().is_empty());
    let error = record.c4.error.as_deref().expect("C=4 must fail");
    assert!(error.contains("needs 4"), "{error}");
}

/// An engine whose `/v1/models` does not say how many requests it decodes
/// at once (another engine, a build before #340) is measured as before.
#[test]
fn an_engine_that_reports_no_lanes_is_measured() {
    let engine = engine();
    engine.state.set_decode_lanes(None);
    let record = measure(&engine, &config("S-no-lanes", "ignis"));

    assert!(record.c1.all_cold() && record.c4.all_cold(), "{:?} {:?}", record.c1.error, record.c4.error);
    assert!(record.itl.all_cold(), "{:?}", record.itl.error);
}

#[test]
fn a_prefix_cache_hit_voids_the_throughput_samples_and_the_prefillers() {
    let engine = engine();
    engine.state.set_cached_prompt_tokens(Some(4));
    let record = measure(&engine, &config("S-hot", "ignis"));

    assert!(!record.c1.all_cold());
    assert!(!record.c4.all_cold());
    for sample in record.c1.bad_samples().into_iter().chain(record.c4.bad_samples()) {
        assert!(sample.void_reason.as_deref().unwrap().contains("cache"));
    }
    assert!(!record.itl.all_cold());
    assert_eq!(record.itl.void_prefillers().len(), 3);
}

#[test]
fn two_live_records_produce_a_g3_verdict() {
    let ours_engine = engine();
    let reference_engine = engine();
    let session = "S-live";
    let ours = measure(&ours_engine, &config(session, "ignis"));
    let reference = measure(&reference_engine, &config(session, "reference"));

    let verdict = g3_gate::check(&ours, &reference).expect("a verdict");
    assert_eq!(verdict.session, session);
    // Both sides are two independent instances of the same mock engine: at
    // this fixture scale (a handful of ms per decode phase) OS scheduling
    // jitter can move a ratio either side of 1 — the point here is that the
    // pipeline produces a real, positive comparison, not the exact number.
    assert!(verdict.c1.ratio > 0.0 && verdict.c4.ratio > 0.0 && verdict.itl.ratio > 0.0);
}

#[test]
fn a_contaminated_record_is_refused_a_verdict_rather_than_failing_one() {
    let ours_engine = engine();
    let reference_engine = engine();
    let session = "S-contaminated";
    let ours = measure(&ours_engine, &config(session, "ignis"));
    reference_engine.state.set_cached_prompt_tokens(Some(4));
    let reference = measure(&reference_engine, &config(session, "reference"));

    let refusal = g3_gate::check(&ours, &reference).expect_err("must refuse");
    assert!(
        refusal.0.contains("bad sample") || refusal.0.contains("void prefiller"),
        "{refusal}"
    );
}

#[test]
fn a_record_round_trips_through_json() {
    let engine = engine();
    let record = measure(&engine, &config("S-json", "ignis"));
    let json = record.to_json().expect("serialize");
    assert_eq!(Record::from_json(&json).expect("parse"), record);
}

#[test]
fn the_decode_lanes_run_concurrently_with_the_sequential_prefillers() {
    // The mock's in-flight peak (`common::MockState::peak_in_flight`) proves
    // a prefiller actually overlapped the decode lanes rather than the
    // instrument serializing everything: `config()` uses 2 decode lanes, so
    // 2 alone would just prove the lanes overlap *each other* — the peak
    // must reach 3 (both lanes + at least one prefiller) to prove the
    // property this cell exists to exercise.
    let engine = engine();
    let _record = measure(&engine, &config("S-concurrency", "ignis"));
    assert!(
        engine.state.peak_in_flight() >= 3,
        "expected a prefiller to overlap the two decode lanes: peak {}",
        engine.state.peak_in_flight()
    );
}
