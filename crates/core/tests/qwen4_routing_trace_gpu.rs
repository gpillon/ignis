//! GitHub #855: the measurement switch `IGNIS_ROUTING_TRACE=<dir>`
//! (`kernel/src/flash_next/routing_trace.h`, `program.cu`) records every
//! plain decode round's routing of a Qwen4-35B-A3B load, each layer's
//! selection and the lookahead's ranking of the next layer, to a file of its
//! own in that directory, and changes nothing the load computes:
//!
//! - **Refused by name** where it cannot record: on a load holding every
//!   expert on fixed slot tables, which runs no lookahead (it names
//!   `IGNIS_FN_FIXED_SLOTS=0`); on a speculative one; into a directory that
//!   does not exist.
//! - **The same bits**: its rounds, eager, read the logits and write the
//!   tokens a load without it reads and writes from its captured graphs.
//! - **What the step selected**: the file's rows are the rounds' lanes, a
//!   sequence a lane, its positions consecutive; the decode hits the
//!   residency counted (a resident cache: every selection hits, a step
//!   counting each distinct projection) are, round by round and layer by
//!   layer, twice the union of the recorded selections; and the lookahead's
//!   ranking of a layer holds most of the next layer's selections (a copy of
//!   another layer's logits would hold about 16/256 of them).
//! - **Its file cuts** into the trace layout the residency replay loads.
//!
//! The switches are read from the process's environment at each load, so
//! this file is a binary of its own and its one test sets them for one load
//! at a time. Machine-local: the directory `IGNIS_QWEN4_DIR` names, the
//! artifact on the owner's machine only, so CI cannot have it. Explicit GPU
//! profile (ADR 0006): outside `IGNIS_GPU_PROFILE=1` a missing artifact or
//! GPU is a skip, under it a failure.

#![cfg(feature = "cuda")]

#[path = "support/routing_traces.rs"]
mod routing_traces;

#[path = "support/routing_record.rs"]
mod routing_record;

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use ignis_artifact::flash_next::{self, FlashNextGeometry};
use ignis_artifact::Reader;
use ignis_core::compute::ModelFamily;
use ignis_core::flash_next::{artifact_in, qwen4_dir, sidecar_traffic, EngineOptions, FlashNextEngine, RoundLogits};
use ignis_core::gpu_profile;
use ignis_core::speculation::{FlashNextSpeculation, SpeculativeBackend};

const TRACE: &str = "IGNIS_ROUTING_TRACE";
const FIXED: &str = "IGNIS_FN_FIXED_SLOTS";
const TOKENS: usize = 24;
const CHUNK: usize = 256;
/// Every Qwen4-35B-A3B expert on the card, as the model is served on the
/// RTX 5090.
const RESIDENT: u64 = 14 << 30;

fn artifact() -> Option<PathBuf> {
    let path = artifact_in(&qwen4_dir());
    if !path.exists() {
        gpu_profile::skip_or_fail(&format!("no artifact at {}", path.display()));
        return None;
    }
    Some(path)
}

fn options(speculative: bool) -> EngineOptions {
    EngineOptions {
        prefill_chunk_tokens: CHUNK as u32,
        max_context_tokens: 4096,
        decode_lanes: 2,
        expert_cache_bytes: RESIDENT,
        speculation: speculative.then(|| FlashNextSpeculation::new(SpeculativeBackend::Mtp, 2, 0).unwrap()),
        ..EngineOptions::default()
    }
}

fn prompt(len: usize, salt: u32) -> Vec<u32> {
    (0..len as u32).map(|i| 1000 + (i * 7919 + salt * 104_729) % 60_000).collect()
}

/// FNV-1a over BF16 rows: one digest for a round's logits.
fn digest(rows: &[u16]) -> u64 {
    rows.iter().fold(0xcbf2_9ce4_8422_2325, |h, &v| (h ^ u64::from(v)).wrapping_mul(0x0100_0000_01b3))
}

fn decode_hits(engine: &FlashNextEngine) -> u64 {
    let c = engine.residency().counters().expect("the residency's counters");
    c.hits.iter().map(|by_phase| by_phase[0]).sum()
}

/// What a load's plain rounds read and wrote, each round's lanes, and the
/// decode hits the residency counted over them.
struct Run {
    logits: Vec<u64>,
    lanes: Vec<usize>,
    tokens: Vec<Vec<u32>>,
    decode_hits: u64,
}

fn run(path: &Path, what: &str) -> Run {
    let mut engine = FlashNextEngine::load_artifact(path, options(false)).unwrap_or_else(|e| panic!("{what}: load: {e}"));
    let prompts = vec![prompt(2 * CHUNK + 88, 1), prompt(CHUNK + 44, 2)];
    let before = decode_hits(&engine);
    let (mut logits, mut lanes) = (Vec::new(), Vec::new());
    let tokens = engine
        .generate_with_logits(&prompts, TOKENS, &mut |round: RoundLogits<'_>| {
            logits.push(digest(round.rows));
            lanes.push(round.lanes.len());
        })
        .unwrap_or_else(|e| panic!("{what}: plain rounds: {e}"));
    Run { logits, lanes, tokens, decode_hits: decode_hits(&engine) - before }
}

/// A load under `vars`, which must be refused naming `named`.
fn refused(path: &Path, vars: &[(&str, &str)], speculative: bool, named: &str) {
    for (k, v) in vars {
        // SAFETY (every set_var and remove_var here): this binary's one test,
        // and no other thread reads the environment while it is set.
        unsafe { std::env::set_var(k, v) };
    }
    let refusal = FlashNextEngine::load_artifact(path, options(speculative)).err();
    for (k, _) in vars {
        unsafe { std::env::remove_var(k) };
    }
    let refusal = refusal.unwrap_or_else(|| panic!("{vars:?} (speculative {speculative}) loaded"));
    assert!(refusal.contains(named), "the refusal names {named}: {refusal}");
}

#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifact"]
fn the_routing_trace_records_the_rounds_routing_and_changes_no_bit() {
    let Some(path) = artifact() else { return };
    let dir = std::env::temp_dir().join(format!("ignis-routing-trace-gpu-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let at = dir.to_string_lossy().into_owned();
    refused(&path, &[(TRACE, &at)], false, "IGNIS_FN_FIXED_SLOTS=0");
    refused(&path, &[(TRACE, &at), (FIXED, "0")], true, TRACE);
    let missing = dir.join("missing").to_string_lossy().into_owned();
    refused(&path, &[(TRACE, &missing), (FIXED, "0")], false, &missing);
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0, "a refused load leaves no file");

    unsafe { std::env::set_var(FIXED, "0") };
    let plain = run(&path, "without the trace");
    unsafe { std::env::set_var(TRACE, &at) };
    let traced = run(&path, "under the trace");
    unsafe {
        std::env::remove_var(TRACE);
        std::env::remove_var(FIXED);
    }
    assert!(plain.logits == traced.logits, "the rounds' logits moved under the trace");
    assert_eq!(plain.tokens, traced.tokens, "the rounds' tokens");

    let files: Vec<PathBuf> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).collect();
    assert_eq!(files.len(), 1, "one load, one file: {files:?}");
    let recording = routing_record::read(&files[0]).unwrap();
    let (catalog, top_k) = catalog(&path);
    assert_eq!(
        (recording.layers, recording.experts, recording.top_k, recording.width),
        (usize::from(catalog.layers()), usize::from(catalog.experts()), top_k, 16)
    );
    assert_eq!(recording.dropped_bytes, 0);
    assert_eq!(recording.rounds(), traced.lanes.len(), "a round recorded each plain round");
    assert_eq!(recording.rows.len(), traced.lanes.iter().sum::<usize>(), "a row each lane of each round");
    let sequences = recording.sequences().expect("each lane's positions consecutive");
    assert_eq!(sequences.len(), 2, "one sequence a prompt");

    // The decode hits: each round's union of selections, both projections, every layer.
    let (layers, k) = (recording.layers, recording.top_k);
    let mut by_round = std::collections::BTreeMap::<u32, Vec<usize>>::new();
    for (i, row) in recording.rows.iter().enumerate() {
        by_round.entry(row.round).or_default().push(i);
    }
    let mut expected = 0u64;
    let (mut ahead, mut held) = (0usize, 0usize);
    for rows in by_round.values() {
        for l in 0..layers {
            let union: BTreeSet<i16> = rows.iter().flat_map(|&r| recording.rows[r].ids[l * k..(l + 1) * k].to_vec()).collect();
            expected += 2 * union.len() as u64;
            if l + 1 < layers {
                for &r in rows {
                    let row = &recording.rows[r];
                    let ranked: BTreeSet<i16> = row.ranking[l * 16..(l + 1) * 16].iter().copied().collect();
                    ahead += k;
                    held += row.ids[(l + 1) * k..(l + 2) * k].iter().filter(|&&id| ranked.contains(&id)).count();
                }
            }
        }
    }
    assert_eq!(traced.decode_hits, expected, "the residency's decode hits against the recorded selections");
    assert_eq!(plain.decode_hits, expected, "the same selections without the trace");
    let share = held as f64 / ahead as f64;
    assert!(share > 0.25, "the lookahead's ranking holds {:.1}% of the next layer's selections", share * 100.0);

    // The file cuts into the layout the replay loads.
    let root = dir.join("tree");
    std::fs::create_dir_all(root.join("work")).unwrap();
    let counts = sidecar_traffic(&path).expect("the sidecar's traffic");
    std::fs::write(root.join("work/converter.json"), routing_record::converter_json(&catalog, &counts).to_string()).unwrap();
    let written = routing_record::cut(&[("served".to_owned(), recording)], &root, "test", 1).unwrap();
    let study = routing_traces::load(&root);
    assert_eq!((study.chunks.len(), study.top_k, study.lookahead), (written.chunks, top_k, 16));
    assert_eq!(study.catalog, catalog);
    println!(
        "{} rounds, {} rows: the same bits; {} decode hits as recorded; the lookahead held {:.1}% of the next layer's selections",
        traced.lanes.len(),
        traced.lanes.iter().sum::<usize>(),
        expected,
        share * 100.0
    );
    let _ = std::fs::remove_dir_all(&dir);
}

fn catalog(path: &Path) -> (ignis_core::residency::ExpertCatalog, usize) {
    let reader = Reader::open(path).expect("open the artifact");
    let geometry = FlashNextGeometry::of(&reader).expect("the geometry");
    let family = ModelFamily::of_flash_next_program(&reader.identity().model_id).expect("a Flash-Next program model");
    let plan = flash_next::bind_as(&reader, family.model_id(), &geometry).expect("the bind");
    (ignis_core::residency::load::catalog(&plan.experts).expect("the catalog"), geometry.experts_per_token as usize)
}
