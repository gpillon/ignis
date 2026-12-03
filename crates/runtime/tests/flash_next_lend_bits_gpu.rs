//! Lending changes where experts live, never what the model computes (spec
//! #781): a Flash-Next leaf that lends its staging ring at the first decode
//! round after every prefill (`vram.expert_lend`, at once) reads the very
//! logits, bit for bit, at every prefill and decodes greedy the very tokens
//! of a leaf that lends nothing. Three lanes join one after the other, each
//! prefill after rounds of the lanes before it, so the lending leaf lends
//! three times and hands back twice, its hand-backs evicting and copying
//! survivors out of the ring; the prefills after a hand-back stage into the
//! ring the lent slots left. The leaf's rounds return tokens, not logits: the
//! rounds compare by their greedy tokens, the prefills by their logits
//! (`crates/core/tests/flash_next_rebalance_gpu.rs` compares every round's
//! logits at the engine, for rebalancing).
//!
//! ```text
//! cargo test -p ignis-runtime --features cuda --test flash_next_lend_bits_gpu -- --ignored --nocapture
//! ```
//!
//! Machine-local: `F:/ai/models/Qwen3.8-Flash-Next-ignis/` (or
//! `IGNIS_FLASH_NEXT_DIR`). Explicit GPU profile (ADR 0006): outside
//! `IGNIS_GPU_PROFILE=1` a missing artifact or GPU is a skip, under it a
//! failure. Two loads one after the other, each needing ~38 GB of free RAM
//! for its pinned expert pool.

#![cfg(feature = "cuda")]

use std::path::PathBuf;

use ignis_artifact::packer::ARTIFACT_FILE_NAME;
use ignis_core::flash_next::EngineOptions;
use ignis_core::gpu_profile;
use ignis_core::residency::{ExpertLend, LendingCounters};
use ignis_core::DecodeParams;
use ignis_runtime::{DecodeLane, FlashNextLeaf, FlashNextModel, FlashNextSequence, StepLeaf};

const MODEL_DIR: &str = "F:/ai/models/Qwen3.8-Flash-Next-ignis";
const MAX_CONTEXT: u32 = 4096;
const PROMPT: usize = 300;
/// The rounds after each lane's prefill, on every lane so far.
const ROUNDS: usize = 32;

fn model_dir() -> PathBuf {
    std::env::var_os("IGNIS_FLASH_NEXT_DIR").map_or_else(|| PathBuf::from(MODEL_DIR), PathBuf::from)
}

/// Deterministic ordinary token ids (the low vocabulary is text).
fn text(len: usize, salt: u32) -> Vec<u32> {
    (0..len as u32).map(|i| 1000 + (i * 7919 + salt * 104_729) % 60_000).collect()
}

/// What one leaf computed: each prefill's last logits as bit patterns, each
/// round's greedy tokens lane by lane, and what its lending counters counted.
struct Decoded {
    logits: Vec<Vec<u32>>,
    rounds: Vec<Vec<u32>>,
    lending: LendingCounters,
}

/// One leaf, lending as `lend` says; `None` on a skip.
fn load_and_decode(lend: Option<ExpertLend>) -> Option<Decoded> {
    let options = EngineOptions { max_context_tokens: MAX_CONTEXT, lend, ..EngineOptions::default() };
    let leaf = match FlashNextLeaf::open(&model_dir().join(ARTIFACT_FILE_NAME), options) {
        Ok(leaf) => leaf,
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("open the Flash-Next leaf lending {lend:?}: {e}"));
            return None;
        }
    };
    let model = leaf.load_model().expect("load the model");
    let lane = DecodeLane {
        params: DecodeParams::default(),
        remaining_tokens: 1024,
        stop_ids: &[],
        permitted: &[],
        reasoning_close: None,
        checked: false,
    };
    let mut sequences: Vec<FlashNextSequence> = Vec::new();
    let mut logits = Vec::new();
    let mut rounds = Vec::new();
    for salt in 1..=3u32 {
        let mut sequence = leaf.allocate_sequence(&model, MAX_CONTEXT).expect("a free lane");
        logits.push(prefill(&leaf, &model, &mut sequence, &text(PROMPT + 17 * salt as usize, salt)));
        sequences.push(sequence);
        let lanes = vec![lane; sequences.len()];
        for round in 0..ROUNDS {
            let mut lane_refs: Vec<&mut FlashNextSequence> = sequences.iter_mut().collect();
            let runs = leaf
                .decode(&model, &mut lane_refs, &lanes)
                .unwrap_or_else(|code| panic!("round {round} on {} lanes: leaf code {code}", lanes.len()));
            rounds.push(runs.iter().map(|run| run.tokens[0]).collect());
        }
    }
    let lending = leaf.counter_source().read().lending;
    for sequence in sequences {
        leaf.release_sequence(&model, sequence);
    }
    leaf.release_model(model);
    Some(Decoded { logits, rounds, lending })
}

/// Prefill `tokens` from the start, returning the span's last logits.
fn prefill(leaf: &FlashNextLeaf, model: &FlashNextModel, sequence: &mut FlashNextSequence, tokens: &[u32]) -> Vec<u32> {
    let mut logits = vec![0f32; leaf.vocab(model) as usize];
    leaf.prefill(model, sequence, tokens, 0, 0, None, false, false, DecodeParams::default(), &[], None, Some(&mut logits), None)
        .unwrap_or_else(|code| panic!("prefill of {}: leaf code {code}", tokens.len()));
    logits.iter().map(|v| v.to_bits()).collect()
}

#[test]
#[ignore = "GPU profile only: the real Flash-Next artifact"]
fn a_lending_leaf_computes_the_logits_and_tokens_of_one_that_lends_nothing() {
    if !model_dir().join(ARTIFACT_FILE_NAME).exists() {
        gpu_profile::skip_or_fail(&format!("no Flash-Next artifact in {}", model_dir().display()));
        return;
    }
    let Some(fixed) = load_and_decode(None) else { return };
    let Some(lending) = load_and_decode(Some(ExpertLend { after_rounds: 0, extent_bytes: 64 << 20 })) else { return };

    eprintln!("lending nothing: {:?}; lending at once: {:?}", fixed.lending, lending.lending);
    assert_eq!(fixed.lending, LendingCounters::default(), "a leaf that lends nothing");
    let counted = lending.lending;
    assert_eq!((counted.lends, counted.hand_backs), (3, 2), "a lend after each prefill, a hand-back before the next");
    assert!(counted.hand_back_evicted > 0, "no hand-back evicted: the comparison crossed no eviction: {counted:?}");
    assert!(counted.relocated_bytes > 0, "no hand-back copied a survivor out of the ring: {counted:?}");
    for (at, (moving, still)) in lending.logits.iter().zip(&fixed.logits).enumerate() {
        let differing = moving.iter().zip(still).filter(|(a, b)| a != b).count();
        assert_eq!(differing, 0, "prefill {at}: {differing} of {} logits moved", still.len());
    }
    assert_eq!(lending.rounds.len(), fixed.rounds.len(), "the rounds decoded");
    let first = (0..fixed.rounds.len()).find(|&i| lending.rounds[i] != fixed.rounds[i]);
    assert!(
        first.is_none(),
        "round {first:?} drew other tokens: {:?} against {:?}",
        first.map(|i| &lending.rounds[i]),
        first.map(|i| &fixed.rounds[i])
    );
}
