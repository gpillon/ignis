//! Rebalancing changes where experts live, never what the model computes
//! (GitHub #783): a Flash-Next engine whose experts stream, its expert cache
//! rebalancing at every decode round with no floor so that extents move from
//! the first rounds on, decodes greedy the very logits, bit for bit, of one
//! that keeps the split made at load: every round's rows at one lane and at
//! three, from captured graphs as a server decodes. The rebalancing load
//! moved extents and the fixed one none, so the comparison crossed transfers
//! and their relocation copies.
//!
//! Machine-local: `F:/ai/models/Qwen3.8-Flash-Next-ignis/` (or
//! `IGNIS_FLASH_NEXT_DIR`). Explicit GPU profile (ADR 0006): outside
//! `IGNIS_GPU_PROFILE=1` a missing artifact or GPU is a skip, under it a
//! failure. Two loads one after the other, each needing ~38 GB of free RAM
//! for its pinned expert pool.

#![cfg(feature = "cuda")]

use std::fmt::Write as _;
use std::path::PathBuf;

use ignis_artifact::packer::ARTIFACT_FILE_NAME;
use ignis_core::flash_next::{EngineOptions, FlashNextEngine};
use ignis_core::gpu_profile;
use ignis_core::residency::ExpertRebalance;
use sha2::{Digest, Sha256};

const MODEL_DIR: &str = "F:/ai/models/Qwen3.8-Flash-Next-ignis";
const GENERATED: usize = 128;

/// A check every decode round, the config's default extent, the smallest
/// ratio a load takes and no floor: one ghost hit against an idle donor
/// moves an extent.
const EVERY_ROUND: ExpertRebalance =
    ExpertRebalance { period_rounds: 1, extent_bytes: 64 << 20, ratio_permille: 1000, min_gain_permille: 0 };

fn model_dir() -> PathBuf {
    std::env::var_os("IGNIS_FLASH_NEXT_DIR").map_or_else(|| PathBuf::from(MODEL_DIR), PathBuf::from)
}

/// Arbitrary ids, as `flash_next_pinned_gpu.rs` prompts the engine.
fn prompt(len: usize, salt: u32) -> Vec<u32> {
    (0..len as u32).map(|i| 1000 + (i * 7919 + salt * 104_729) % 60_000).collect()
}

/// What one load decoded: every round's rows hashed, lane by lane, at one
/// lane and then at three; the tokens of both; and the extents its cache
/// moved with its LRU slots per class at the end.
struct Decoded {
    rounds: Vec<String>,
    tokens: Vec<Vec<Vec<u32>>>,
    capacity: [u32; 8],
    transfers: u64,
}

/// One load with `rebalance`; `None` on a skip.
fn load_and_decode(rebalance: Option<ExpertRebalance>, prompts: &[Vec<u32>]) -> Option<Decoded> {
    let options = EngineOptions { max_context_tokens: 8192, rebalance, ..EngineOptions::default() };
    let mut engine = match FlashNextEngine::load(&model_dir(), options) {
        Ok(engine) => engine,
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("load the Flash-Next engine rebalancing {rebalance:?}: {e}"));
            return None;
        }
    };
    let mut rounds = Vec::new();
    let mut tokens = Vec::new();
    for lanes in [&prompts[..1], prompts] {
        let mut on_round = |round: ignis_core::flash_next::RoundLogits<'_>| {
            let bytes: Vec<u8> = round.rows.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut line = format!("{} lanes {:?} columns {}: ", lanes.len(), round.lanes, round.columns);
            for b in Sha256::digest(&bytes) {
                let _ = write!(line, "{b:02x}");
            }
            rounds.push(line);
        };
        let generated = engine
            .generate_with_logits(lanes, GENERATED, &mut on_round)
            .unwrap_or_else(|e| panic!("generate on {} lanes: {e}", lanes.len()));
        tokens.push(generated);
    }
    let (capacity, transfers) = engine.residency().capacity().unwrap_or_else(|e| panic!("read the residency's capacity: {e}"));
    Some(Decoded { rounds, tokens, capacity, transfers })
}

#[test]
#[ignore = "GPU profile only: the real Flash-Next artifact"]
fn a_rebalancing_load_decodes_the_fixed_split_s_logits() {
    if !model_dir().join(ARTIFACT_FILE_NAME).exists() {
        gpu_profile::skip_or_fail(&format!("no Flash-Next artifact in {}", model_dir().display()));
        return;
    }
    let prompts: Vec<Vec<u32>> = (0..3).map(|lane| prompt(300 + 17 * lane, 5 + lane as u32)).collect();
    let Some(fixed) = load_and_decode(None, &prompts) else { return };
    let Some(moving) = load_and_decode(Some(EVERY_ROUND), &prompts) else { return };

    eprintln!(
        "fixed split: {:?}, {} transfers; rebalancing every round: {:?}, {} transfers",
        fixed.capacity, fixed.transfers, moving.capacity, moving.transfers
    );
    assert_eq!(fixed.transfers, 0, "the split made at load never moves");
    assert!(moving.transfers > 0, "no extent moved: the comparison crossed no transfer");
    assert_eq!(moving.rounds.len(), fixed.rounds.len(), "the rounds decoded");
    let differing: Vec<usize> = (0..fixed.rounds.len()).filter(|&i| moving.rounds[i] != fixed.rounds[i]).collect();
    assert!(
        differing.is_empty(),
        "{} of {} rounds' logits moved, the first {:?}: {} against {}",
        differing.len(),
        fixed.rounds.len(),
        differing.first(),
        moving.rounds[differing[0]],
        fixed.rounds[differing[0]]
    );
    assert_eq!(moving.tokens, fixed.tokens, "the greedy tokens");
}
