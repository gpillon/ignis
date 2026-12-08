//! A round's n-gram rows gathered after its graph's launch (GitHub #820,
//! kernel/src/flash_next/ngram_gate.h) on the real artifact: the deferred
//! rounds the server's leaf runs, held to rounds whose rows are staged before
//! the launch.
//!
//! - **Rows after the launch decode as rows staged before it**, bit for bit:
//!   the text of plain rounds on one lane and on three, and of verify rounds
//!   with the MTP head drafting and (Qwen4-35B-A3B) with DFlash2 -- the text,
//!   each round's extents and commits, the head's drafts -- the round graphs
//!   waiting on the card for rows that come a few milliseconds late.
//! - **A disk that stalls makes a round wait**: rows that come 2.5 s late on
//!   one round -- past the 1 s after which #580's research failed the
//!   request, past the 2 s after which Windows resets a display card whose
//!   kernel runs on, and 25 slices of the gate's wait, within the table's
//!   read bound -- decode the same text. A read that never returns is the
//!   table's to end (`ngram_table.rs`, `ngram.read_timeout`), and its gather
//!   then fails as the failing one below.
//! - **A gather that fails after the launch fails its round by name**, never
//!   decoding on stale rows, and the load serves on: a fresh lane decodes as
//!   before.
//! - **Only a load that reads rows from disk holds the gate**: with part of
//!   the table in RAM the round graphs hold it; with the whole table they do
//!   not and keep the mapped hand-backs, and their plain and verify rounds,
//!   rows staged or deferred, decode what the gated load decodes.
//!
//! Machine-local: the directory
//! `IGNIS_FLASH_NEXT_DIR` names (which may name Qwen4-35B-A3B's directory: the same
//! program, GitHub #806), and for the DFlash2 rounds the one `IGNIS_QWEN4_DIR`
//! names (GitHub #901: Flash-Next has no DFlash2 drafter); the real artifact,
//! its MTP head and Qwen4-35B-A3B's DFlash2 drafter are on the owner's machine
//! only, so CI cannot have these. Explicit GPU profile (ADR 0006): outside `IGNIS_GPU_PROFILE=1` a
//! missing artifact or GPU is a skip, under it a failure.

#![cfg(feature = "cuda")]

use std::path::PathBuf;
use std::time::Duration;

use ignis_artifact::{flash_next, Reader};
use ignis_artifact::machine_path;
use ignis_core::flash_next::{artifact_in, DeferredRows, EngineOptions, FlashNextEngine, LaneRound, SpeculativeRun};
use ignis_core::gpu_profile;
use ignis_core::ngram_table::NgramTableOptions;
use ignis_core::speculation::{FlashNextSpeculation, SpeculativeBackend};

const TOKENS: usize = 24;
/// A few milliseconds: the graph is well past its launch when its rows come.
const LATE: Duration = Duration::from_millis(3);
/// A disk that stops answering for longer than the research's bound and the
/// display driver's watchdog.
const STALL: Duration = Duration::from_millis(2_500);

/// The model directory a load drafting with `backend` reads: Qwen4-35B-A3B's
/// for DFlash2, whose drafter Flash-Next has none of (GitHub #901: on
/// `IGNIS_FLASH_NEXT_DIR` alone, the profile's Flash-Next, the DFlash2 test
/// skipped and counted as a pass).
fn model_dir(backend: Option<SpeculativeBackend>) -> PathBuf {
    match backend {
        Some(SpeculativeBackend::Dflash2) => ignis_core::flash_next::qwen4_dir(),
        _ => machine_path("IGNIS_FLASH_NEXT_DIR"),
    }
}

/// The main container, with the companion `backend` drafts with beside it,
/// or None with a skip (ADR 0006: under the profile, a failure).
fn artifact(backend: Option<SpeculativeBackend>) -> Option<PathBuf> {
    let path = artifact_in(&model_dir(backend));
    if !path.exists() {
        gpu_profile::skip_or_fail(&format!("no artifact at {}", path.display()));
        return None;
    }
    let main = Reader::open(&path).expect("open the artifact");
    let companion = match backend {
        Some(SpeculativeBackend::Mtp) => Some(flash_next::mtp::companion_path(&path, &main).expect("an MTP head")),
        Some(SpeculativeBackend::Dflash2) => match flash_next::dflash2::companion_path(&path, &main) {
            Ok(companion) => Some(companion),
            Err(_) => {
                gpu_profile::skip_or_fail(&format!("{} has no DFlash2 drafter", main.identity().model_id));
                return None;
            }
        },
        _ => None,
    };
    if let Some(companion) = companion.filter(|c| !c.exists()) {
        gpu_profile::skip_or_fail(&format!("no companion at {}", companion.display()));
        return None;
    }
    Some(path)
}

/// A load with the default 1 GiB of n-gram rows in RAM: the rest are read
/// from disk.
fn engine(backend: Option<SpeculativeBackend>) -> Option<FlashNextEngine> {
    engine_with(backend, NgramTableOptions::default())
}

fn engine_with(backend: Option<SpeculativeBackend>, ngram: NgramTableOptions) -> Option<FlashNextEngine> {
    let path = artifact(backend)?;
    let speculation = backend.map(|backend| FlashNextSpeculation::new(backend, 3, 0).expect("valid"));
    let options = EngineOptions {
        prefill_chunk_tokens: 256,
        max_context_tokens: 4096,
        decode_lanes: 3,
        speculation,
        ngram,
        ..EngineOptions::default()
    };
    match FlashNextEngine::load_artifact(&path, options) {
        Ok(engine) => Some(engine),
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("load {}: {e}", path.display()));
            None
        }
    }
}

fn prompt(len: usize, salt: u32) -> Vec<u32> {
    (0..len as u32).map(|i| 1000 + (i * 7919 + salt * 104_729) % 60_000).collect()
}

fn late() -> DeferredRows {
    DeferredRows { delay: LATE, ..DeferredRows::default() }
}

/// A run's text, its rounds' extents and commits, and the head's drafts.
type Seen = (Vec<Vec<u32>>, Vec<Vec<LaneRound>>, Vec<Vec<Vec<u32>>>);

fn seen(run: SpeculativeRun<'_>) -> Seen {
    (run.tokens, run.rounds, run.head_drafts)
}

/// Plain rounds: rows after the launch, late or stalled, decode the staged
/// rounds' text; a gather that fails after the launch fails its round, and
/// the load serves on.
#[test]
#[ignore = "GPU profile only: the real artifact"]
fn plain_rounds_decode_rows_gathered_after_the_launch_as_staged_rows() {
    let Some(mut engine) = engine(None) else { return };
    assert_ne!(engine.graphs_ready(), 0, "the gate rides the round graphs");
    let graphs = engine.round_graphs().unwrap_or_else(|e| panic!("round graphs: {e}"));
    assert!(graphs.gate && graphs.hand_back, "rows on disk: the round graphs hold the gate: {graphs:?}");
    let (a, b, c) = (prompt(300, 2), prompt(317, 3), prompt(334, 4));
    let alone = engine.generate(&[a.clone()], TOKENS).unwrap_or_else(|e| panic!("generate: {e}"));
    let deferred = engine.generate_deferred(&[a.clone()], TOKENS, late()).unwrap_or_else(|e| panic!("deferred: {e}"));
    assert_eq!(deferred, alone, "one lane: rows after the launch against rows staged");
    let staged = engine.generate(&[a.clone(), b.clone(), c.clone()], TOKENS).unwrap_or_else(|e| panic!("generate: {e}"));
    let deferred = engine
        .generate_deferred(&[a.clone(), b.clone(), c.clone()], TOKENS, DeferredRows::default())
        .unwrap_or_else(|e| panic!("deferred: {e}"));
    assert_eq!(deferred, staged, "three lanes, rows as soon as asked");

    let stalled = DeferredRows { stall: Some((5, STALL)), ..late() };
    let deferred = engine.generate_deferred(&[a.clone()], TOKENS, stalled).unwrap_or_else(|e| panic!("stalled: {e}"));
    assert_eq!(deferred, alone, "a round whose rows came 2.5 s late");

    let failing = DeferredRows { fail_round: Some(4), ..late() };
    let err = engine.generate_deferred(&[b.clone()], 8, failing).expect_err("a round with no rows fails");
    assert!(err.contains("round 4 has no rows"), "{err}");
    assert!(err.contains("after the graph's launch"), "the round gathered after its launch: {err}");
    let again = engine.generate_deferred(&[a.clone()], TOKENS, late()).unwrap_or_else(|e| panic!("after the failure: {e}"));
    assert_eq!(again, alone, "after a failed round, a fresh lane decodes as staged rows do");
}

/// Verify rounds with `backend` drafting: every column's rows after the
/// pass's launch, late or stalled, verify as staged rows do -- the text,
/// the rounds, the head's drafts -- on one lane and on three; a gather that
/// fails after the launch fails its round, and the load serves on.
fn verify_rounds_take_their_rows_after_the_pass_launch(backend: SpeculativeBackend) {
    let Some(engine) = engine(Some(backend)) else { return };
    assert_eq!(engine.verify_graphs_ready(), Ok(0b111), "a verify graph did not capture: {:?}", engine.graph_error());
    let graphs = engine.round_graphs().unwrap_or_else(|e| panic!("round graphs: {e}"));
    assert!(graphs.verify_gate && graphs.verify_hand_back, "rows on disk: the passes hold the gate: {graphs:?}");
    let prompts = [prompt(450, 3), prompt(300, 2), prompt(317, 5)];
    let mut one_lane = None;
    for (lanes, what) in [(1, "one lane"), (3, "three lanes")] {
        let staged = seen(engine.generate_speculative(&prompts[..lanes], TOKENS, None).unwrap_or_else(|e| panic!("{what}: staged: {e}")));
        let deferred = seen(
            engine
                .generate_speculative_deferred(&prompts[..lanes], TOKENS, late())
                .unwrap_or_else(|e| panic!("{what}: deferred: {e}")),
        );
        assert_eq!(deferred, staged, "{what}: rows after the pass's launch against rows staged");
        if lanes == 1 {
            one_lane = Some(staged);
        }
    }
    let one_lane = one_lane.expect("the one-lane run");
    let stalled = DeferredRows { stall: Some((3, STALL)), ..late() };
    let deferred = seen(
        engine.generate_speculative_deferred(&prompts[..1], TOKENS, stalled).unwrap_or_else(|e| panic!("stalled: {e}")),
    );
    assert_eq!(deferred, one_lane, "a round whose rows came 2.5 s late");

    let failing = DeferredRows { fail_round: Some(3), ..late() };
    let err = match engine.generate_speculative_deferred(&prompts[..1], TOKENS, failing) {
        Ok(_) => panic!("a verify round with no rows must fail"),
        Err(e) => e,
    };
    assert!(err.contains("round 3 has no rows"), "{err}");
    assert!(err.contains("after the pass's launch"), "the round gathered after its launch: {err}");
    let again = seen(
        engine.generate_speculative_deferred(&prompts[..1], TOKENS, late()).unwrap_or_else(|e| panic!("after the failure: {e}")),
    );
    assert_eq!(again, one_lane, "after a failed round, a fresh lane verifies as staged rows do");
}

#[test]
#[ignore = "GPU profile only: the real artifact and its MTP head"]
fn mtp_verify_rounds_take_their_rows_after_the_pass_launch() {
    verify_rounds_take_their_rows_after_the_pass_launch(SpeculativeBackend::Mtp);
}

#[test]
#[ignore = "GPU profile only: Qwen4-35B-A3B and its DFlash2 drafter"]
fn dflash2_verify_rounds_take_their_rows_after_the_pass_launch() {
    verify_rounds_take_their_rows_after_the_pass_launch(SpeculativeBackend::Dflash2);
}

/// What one load decodes: plain rounds with their rows staged and deferred,
/// and MTP verify rounds the same.
type Decoded = (Vec<Vec<u32>>, Vec<Vec<u32>>, Seen, Seen);

fn decoded(engine: &mut FlashNextEngine, prompts: &[Vec<u32>]) -> Decoded {
    let staged = engine.generate(prompts, TOKENS).unwrap_or_else(|e| panic!("plain, staged: {e}"));
    let deferred = engine.generate_deferred(prompts, TOKENS, late()).unwrap_or_else(|e| panic!("plain, deferred: {e}"));
    let verified = seen(engine.generate_speculative(prompts, TOKENS, None).unwrap_or_else(|e| panic!("MTP, staged: {e}")));
    let verified_deferred = seen(
        engine.generate_speculative_deferred(prompts, TOKENS, late()).unwrap_or_else(|e| panic!("MTP, deferred: {e}")),
    );
    (staged, deferred, verified, verified_deferred)
}

/// With the whole table in RAM a round's rows come from RAM, so the load
/// captures its round graphs without the n-gram gate -- its rounds stage
/// their rows before the launch, as before #820 -- and keeps the mapped
/// hand-backs; its plain and MTP verify rounds, rows staged or deferred,
/// decode what a load with part of the table in RAM decodes, whose graphs
/// hold the gate. The whole table takes its RAM: 11.5 GB on Qwen4-35B-A3B,
/// 28.8 GB on Flash-Next.
#[test]
#[ignore = "GPU profile only: the real artifact, its MTP head and its whole n-gram table in RAM"]
fn a_load_with_the_whole_table_in_ram_rounds_without_the_gate() {
    let prompts = [prompt(450, 3), prompt(300, 2)];
    let whole = {
        let ngram = NgramTableOptions { hot_bytes: u64::MAX, ..NgramTableOptions::default() };
        let Some(mut engine) = engine_with(Some(SpeculativeBackend::Mtp), ngram) else { return };
        assert_eq!(engine.verify_graphs_ready(), Ok(0b111), "a verify graph did not capture: {:?}", engine.graph_error());
        let graphs = engine.round_graphs().unwrap_or_else(|e| panic!("round graphs: {e}"));
        assert!(!graphs.gate && !graphs.verify_gate, "the whole table in RAM: no gate: {graphs:?}");
        assert!(graphs.hand_back && graphs.verify_hand_back, "the hand-backs ride graphs with no gate: {graphs:?}");
        decoded(&mut engine, &prompts)
    };
    assert_eq!(whole.1, whole.0, "the whole table: plain rounds, rows deferred against rows staged");
    assert_eq!(whole.3, whole.2, "the whole table: verify rounds, rows deferred against rows staged");
    let Some(mut engine) = engine(Some(SpeculativeBackend::Mtp)) else { return };
    let graphs = engine.round_graphs().unwrap_or_else(|e| panic!("round graphs: {e}"));
    assert!(graphs.gate && graphs.verify_gate, "1 GiB of rows in RAM: the gate: {graphs:?}");
    assert_eq!(decoded(&mut engine, &prompts), whole, "graphs with no gate decode what graphs with the gate decode");
}

/// GitHub #837: a prefill span whose rows come at the n-gram layer, after its
/// first chunk's launches before it (the leaf's route), prefills as the
/// staged span: every position's logits, over three chunks the first of
/// which took its rows late, and the sequence's whole state, bit for bit; a
/// fill that fails fails its span by name and its error first, and the load
/// prefills on.
#[test]
#[ignore = "GPU profile only: the real artifact"]
fn a_span_whose_rows_come_at_the_ngram_layer_prefills_as_staged_rows() {
    let Some(engine) = engine(None) else { return };
    let tokens = prompt(700, 5);
    let snapshot = |seq: &ignis_core::seq::Seq<'_>| seq.snapshot().unwrap_or_else(|e| panic!("snapshot: {e:?}"));
    let (seq, context, staged) = engine.span(&tokens, None, None).unwrap_or_else(|e| panic!("staged: {e}"));
    let (staged_state, staged_recent) = (snapshot(&seq), context.recent().to_vec());
    drop(seq);
    let (seq, context, deferred) = engine.span_deferred(&tokens, late()).unwrap_or_else(|e| panic!("deferred: {e}"));
    assert!(deferred == staged, "every position's logits: rows at the n-gram layer against rows staged");
    assert!(snapshot(&seq) == staged_state, "the sequence's state: rows at the n-gram layer against rows staged");
    assert_eq!(context.recent(), &staged_recent[..], "the n-gram context moves as with staged rows");
    drop(seq);

    let failing = DeferredRows { fail_round: Some(0), ..late() };
    let err = engine.span_deferred(&tokens, failing).map(|_| ()).expect_err("a span with no rows fails");
    assert!(err.starts_with("the n-gram rows: round 0 has no rows"), "the fill's error first: {err}");
    assert!(err.contains("n-gram rows: the source's fill failed"), "the chunk names its rows: {err}");
    let (_, _, again) = engine.span_deferred(&tokens, late()).unwrap_or_else(|e| panic!("after the failure: {e}"));
    assert!(again == staged, "after a failed span, a fresh one prefills as staged rows do");
}
