//! GitHub #856: a Qwen4-35B-A3B load that holds every expert on the card
//! reads its fixed slot tables and launches no residency step
//! (`kernel/src/flash_next/program.cu`, `ignis_residency_slots_fixed`), and
//! computes what the step's calls compute, bit for bit:
//!
//! - **The same bits**: two prompts' chunks (full ones, graphed, and ragged
//!   ones), plain rounds of two lanes and the MTP head's verify rounds read
//!   the logits, every row of every chunk and round, that the same load reads
//!   with the step back on (`IGNIS_FN_FIXED_SLOTS=0`), and write the same
//!   tokens.
//! - **No step**: the residency counts no hit (a step counts every selected
//!   projection), where the step's load counts hits and no miss: every expert
//!   is on the card.
//! - **An offloaded load runs the step as before**: a cache of under half the
//!   experts counts its hits and misses.
//! - **A value the switch does not know refuses the load by name.**
//!
//! The switch is read from the process's environment at each load, so this
//! file is a binary of its own and its one test sets it for one load at a
//! time. Machine-local: the directory `IGNIS_QWEN4_DIR` names
//! (`make`: `F:/ai/models/Qwen4-35B-A3B-ignis/`), the artifact and its MTP head on the owner's machine
//! only, so CI cannot have it. Explicit GPU profile (ADR 0006): outside
//! `IGNIS_GPU_PROFILE=1` a missing artifact or GPU is a skip, under it a
//! failure.

#![cfg(feature = "cuda")]

use std::path::{Path, PathBuf};

use ignis_artifact::{flash_next, Reader};
use ignis_core::flash_next::{artifact_in, qwen4_dir, EngineOptions, FlashNextEngine, RoundLogits};
use ignis_core::gpu_profile;
use ignis_core::speculation::{FlashNextSpeculation, SpeculativeBackend};

const SWITCH: &str = "IGNIS_FN_FIXED_SLOTS";
const TOKENS: usize = 16;
const CHUNK: usize = 256;
/// Every Qwen4-35B-A3B expert on the card, as the model is served on the
/// RTX 5090; and a cache of under half of them, which moves experts.
const RESIDENT: u64 = 14 << 30;
const OFFLOADED: u64 = 6 << 30;

/// The main container with its MTP head beside it, or None with a skip.
fn artifact() -> Option<PathBuf> {
    let path = artifact_in(&qwen4_dir());
    if !path.exists() {
        gpu_profile::skip_or_fail(&format!("no artifact at {}", path.display()));
        return None;
    }
    let main = Reader::open(&path).expect("open the artifact");
    let head = flash_next::mtp::companion_path(&path, &main).expect("an MTP head");
    if !head.exists() {
        gpu_profile::skip_or_fail(&format!("no MTP head at {}", head.display()));
        return None;
    }
    Some(path)
}

fn options(cache: u64, mtp: bool) -> EngineOptions {
    EngineOptions {
        prefill_chunk_tokens: CHUNK as u32,
        max_context_tokens: 4096,
        decode_lanes: 2,
        expert_cache_bytes: cache,
        speculation: mtp.then(|| FlashNextSpeculation::new(SpeculativeBackend::Mtp, 2, 0).unwrap()),
        ..EngineOptions::default()
    }
}

fn prompt(len: usize, salt: u32) -> Vec<u32> {
    (0..len as u32).map(|i| 1000 + (i * 7919 + salt * 104_729) % 60_000).collect()
}

/// FNV-1a over BF16 rows: one digest for a chunk's or a round's logits.
fn digest(rows: &[u16]) -> u64 {
    rows.iter().fold(0xcbf2_9ce4_8422_2325, |h, &v| (h ^ u64::from(v)).wrapping_mul(0x0100_0000_01b3))
}

/// The selected projections a load's residency counted: (hits, misses).
fn counted(engine: &FlashNextEngine) -> (u64, u64) {
    let c = engine.residency().counters().expect("the residency's counters");
    (c.hits.iter().flatten().sum(), c.misses.iter().flatten().sum())
}

/// What a load read and wrote: a digest of every chunk's and every round's
/// logits, and its tokens.
#[derive(Debug, PartialEq)]
struct Run {
    chunks: Vec<u64>,
    plain: Vec<u64>,
    plain_tokens: Vec<Vec<u32>>,
    verify: Vec<u64>,
    verify_tokens: Vec<Vec<u32>>,
}

/// Two prompts' chunks, plain rounds of both lanes, then the MTP head's
/// rounds on the first; and what the residency counted.
fn run(path: &Path, what: &str) -> (Run, (u64, u64)) {
    let mut engine =
        FlashNextEngine::load_artifact(path, options(RESIDENT, true)).unwrap_or_else(|e| panic!("{what}: load: {e}"));
    let prompts = vec![prompt(2 * CHUNK + 88, 1), prompt(CHUNK + 44, 2)];
    let mut chunks = Vec::new();
    for prompt in &prompts {
        engine
            .span_logits(prompt, &mut |_, rows| {
                chunks.push(digest(rows));
                Ok(())
            })
            .unwrap_or_else(|e| panic!("{what}: the prompt's chunks: {e}"));
    }
    let mut plain = Vec::new();
    let plain_tokens = engine
        .generate_with_logits(&prompts, TOKENS, &mut |round: RoundLogits<'_>| plain.push(digest(round.rows)))
        .unwrap_or_else(|e| panic!("{what}: plain rounds: {e}"));
    let mut verify = Vec::new();
    let drafted = engine
        .generate_speculative_with_logits(
            &prompts[..1],
            TOKENS,
            None,
            Some(&mut |round: RoundLogits<'_>| verify.push(digest(round.rows))),
        )
        .unwrap_or_else(|e| panic!("{what}: verify rounds: {e}"));
    assert!(drafted.windows.iter().any(|&w| w > 0), "{what}: no verify round ran: {:?}", drafted.windows);
    let verify_tokens = drafted.tokens.clone();
    drop(drafted);
    let counts = counted(&engine);
    (Run { chunks, plain, plain_tokens, verify, verify_tokens }, counts)
}

#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifact"]
fn a_load_holding_every_expert_reads_its_fixed_slot_tables_bit_for_bit() {
    let Some(path) = artifact() else { return };
    // SAFETY (every set_var and remove_var below): this binary's one test, and
    // no other thread reads the environment while it is set.
    unsafe { std::env::set_var(SWITCH, "yes") };
    let refused = FlashNextEngine::load_artifact(&path, options(RESIDENT, false)).err();
    unsafe { std::env::remove_var(SWITCH) };
    let refused = refused.expect("a value the switch does not know refuses the load");
    assert!(refused.contains(SWITCH), "the refusal names the switch: {refused}");

    let (fixed, (hits, misses)) = run(&path, "fixed slot tables");
    assert_eq!((hits, misses), (0, 0), "a load holding every expert launched a residency step");

    unsafe { std::env::set_var(SWITCH, "0") };
    let (stepped, (hits, misses)) = run(&path, "the step");
    unsafe { std::env::remove_var(SWITCH) };
    assert!(hits > 0 && misses == 0, "the step's load holds every expert: {hits} hits, {misses} misses");

    assert_eq!(fixed.chunks.len(), 5, "two full chunks and a ragged one, a full one and a ragged one");
    assert!(fixed.chunks == stepped.chunks, "the prompts' chunks: their logits moved");
    assert!(fixed.plain == stepped.plain, "the plain rounds: their logits moved");
    assert_eq!(fixed.plain_tokens, stepped.plain_tokens, "the plain rounds' tokens");
    assert!(fixed.verify == stepped.verify, "the verify rounds: their logits moved");
    assert_eq!(fixed.verify_tokens, stepped.verify_tokens, "the verify rounds' tokens");
    println!(
        "{} chunks, {} plain rounds, {} verify rounds: the same bits; the step's load counted {hits} hits",
        fixed.chunks.len(),
        fixed.plain.len(),
        fixed.verify.len()
    );

    let mut offloaded =
        FlashNextEngine::load_artifact(&path, options(OFFLOADED, false)).unwrap_or_else(|e| panic!("offloaded: load: {e}"));
    offloaded.generate(&[prompt(CHUNK + 44, 3)], 4).expect("offloaded: rounds");
    let (hits, misses) = counted(&offloaded);
    assert!(hits > 0 && misses > 0, "an offloaded load steps: {hits} hits, {misses} misses");
}
