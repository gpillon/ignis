//! The replay of the expert cache's fixed part and LRU (GitHub #855, spec
//! #853; `support/residency_replay.rs`) on the committed reduced trace, no
//! GPU and no machine-local data: `fixtures/residency_replay/`, two layers
//! (20 and 21) of Qwen4-35B-A3B's decode routing recorded on the RTX 5090
//! over the first 96 tokens of three recorded sequences (0, 24 and 48), the
//! lookahead stored 16 wide, in the converter's layout, 33,070 bytes;
//! `qwen4_routing_replay.rs`'s `qwen4_fixture` holds it to the traces and
//! writes it again, and `IGNIS_RECORD_REPLAY_FIXTURE=1` has this test write
//! the tallies it expects (`expected.json`) again. And the budgets
//! Flash-Next's study replays: the expert cache each served load's plan
//! lines leave, byte for byte.

use std::path::{Path, PathBuf};

use ignis_core::ExpertResidency;
use ignis_core::residency::residency_table_bytes;

use crate::residency_replay::{
    CARD_16GB_BUDGET_BYTES, CARD_16GB_PLAN, Levers, Protocol, RTX5090_BUDGET_BYTES, RTX5090_PLAN, Split, StepShape,
    SwapRule, Swapper, Tally, card_budget_bytes, fixture_runs, fixture_split_bytes, model, replay, replay_with,
};
use crate::routing_traces::{Study, load};

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/residency_replay")
}

fn fixture() -> Study {
    load(&fixture_dir())
}

/// Flash-Next's residency lines as its loads logged them: the expert pool,
/// the prefill staging ring, the tables at the load's chunk.
fn flash_next_residency(chunk: u64, lanes: u32) -> ExpertResidency {
    ExpertResidency {
        expert_pool_bytes: 37_795_446_784,
        staging_ring_bytes: 1_574_895_616,
        table_bytes: residency_table_bytes(48, 512, chunk, 16),
        decode_lanes: lanes,
    }
}

#[test]
fn the_plan_lines_give_each_logged_load_s_expert_cache_to_the_byte() {
    // The residency lines are each log's `residency_fixed_bytes`.
    assert_eq!(flash_next_residency(8192, 3).staging_ring_bytes + flash_next_residency(8192, 3).table_bytes, 1_577_852_928);
    assert_eq!(flash_next_residency(2048, 1).staging_ring_bytes + flash_next_residency(2048, 1).table_bytes, 1_577_459_712);
    assert_eq!(
        RTX5090_PLAN.expert_cache_bytes(RTX5090_BUDGET_BYTES, flash_next_residency(8192, 3)),
        Ok(16_376_012_880),
        "the rtx5090 profile's load, 2026-12-04"
    );
    assert_eq!(
        CARD_16GB_PLAN.expert_cache_bytes(CARD_16GB_BUDGET_BYTES, flash_next_residency(2048, 1)),
        Ok(7_382_366_490),
        "#526's 16 GB load, 2026-12-01"
    );
    // Another budget moves the cache by as much: the other lines stay.
    assert_eq!(
        CARD_16GB_PLAN.expert_cache_bytes(card_budget_bytes(24), flash_next_residency(2048, 1)),
        Ok(7_382_366_490 + (8 << 30))
    );
    assert_eq!(card_budget_bytes(16), CARD_16GB_BUDGET_BYTES);
}

#[test]
fn the_reduced_trace_is_two_layers_of_three_chunks_at_top_8_and_a_lookahead_of_16() {
    let study = fixture();
    assert_eq!((study.catalog.layers(), study.catalog.experts()), (2, 256));
    assert_eq!((study.top_k, study.lookahead), (8, 16));
    let chunks: Vec<_> = study.chunks.iter().map(|c| (c.domain.as_str(), c.id, c.tokens)).collect();
    assert_eq!(chunks, [("rtx5090", 0, 96), ("rtx5090", 24, 96), ("rtx5090", 48, 96)]);
    // The last layer of the slice has no lookahead, as the model's last.
    assert!(study.chunks.iter().all(|c| (0..c.tokens).all(|t| c.lookahead(t, 1, 16).is_empty())));
    assert!(study.chunks.iter().all(|c| (0..c.tokens).all(|t| c.lookahead(t, 0, 16).len() == 16)));
}

fn tally_json(t: &Tally) -> serde_json::Value {
    serde_json::json!({
        "uses": t.uses, "hits": t.hits, "fixed_hits": t.fixed_hits, "decoded": t.decoded,
        "demand_bytes": t.demand_bytes, "prefetch_bytes": t.prefetch_bytes, "prefill_bytes": t.prefill_bytes,
        "swaps": t.swaps, "write_back_bytes": t.write_back_bytes,
    })
}

#[test]
fn the_replay_on_the_reduced_trace_counts_what_it_counted_when_it_was_recorded() {
    let study = fixture();
    let path = fixture_dir().join("expected.json");
    if std::env::var("IGNIS_RECORD_REPLAY_FIXTURE").is_ok_and(|v| v == "1") {
        let runs = fixture_runs(&study).iter().map(|(name, t)| (name.to_string(), tally_json(t))).collect();
        std::fs::write(&path, format!("{:#}\n", serde_json::Value::Object(runs))).expect("expected.json");
    }
    let expected: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).expect("expected.json")).expect("json");
    for (name, tally) in fixture_runs(&study) {
        assert_eq!(tally_json(&tally), expected[name], "{name}");
    }
}

#[test]
fn every_decoded_token_uses_both_projections_of_each_expert_it_selects() {
    let study = fixture();
    let per_token = 2 * 8 * 2;
    for (name, t) in fixture_runs(&study) {
        assert_eq!(t.uses, t.decoded * per_token, "{name}: one use per lane, projection and selected expert");
        assert!(t.hits <= t.uses && t.fixed_hits <= t.hits, "{name}");
    }
    let runs: std::collections::BTreeMap<_, _> = fixture_runs(&study).into_iter().collect();
    // One serving life decodes every token once; the all-LRU cache has no
    // fixed part to hit.
    assert_eq!(runs["all_lru"].decoded, 3 * 96);
    assert_eq!(runs["all_lru"].fixed_hits, 0);
    assert!(runs["fixed"].fixed_hits > 0);
    assert!(runs["turns_swaps"].prefill_bytes > 0, "a turn's prompt is prefilled");
}

#[test]
fn a_cache_that_holds_every_expert_decodes_without_a_copy() {
    let study = fixture();
    let shape = StepShape { rows: 1, step_tokens: 2048, top_k: 8 };
    let total = study.catalog.total_bytes();
    for fixed in [0, total / 4] {
        let split = Split::new(&study.catalog, &study.traffic, shape, total, fixed);
        assert_eq!(split.pooled_bytes(), total, "every projection has its slot");
        assert!(split.lend.is_none(), "no ring to lend: nothing stages");
        let mut m = model(&study, &split, Levers::SERVED);
        let t = replay(&study, &mut m, 1, Protocol::Life, None);
        assert_eq!((t.demand_bytes, t.prefetch_bytes, t.hits), (0, 0, t.uses), "fixed {fixed}");
    }
}

#[test]
fn a_fixed_part_is_whole_calibration_hottest_experts_and_leaves_the_lru_the_rest() {
    let study = fixture();
    let (cache, fixed) = fixture_split_bytes(&study);
    let shape = StepShape { rows: 1, step_tokens: 2048, top_k: 8 };
    let split = Split::new(&study.catalog, &study.traffic, shape, cache, fixed);
    // Qwen4-35B-A3B's K-4 gate-up and down records.
    let heaviest_expert = 1_056_768 + 532_480;
    assert!(split.fixed_bytes() >= fixed && split.fixed_bytes() < fixed + heaviest_expert, "{}", split.fixed_bytes());
    assert_eq!(split.fixed_bytes() + split.lru_bytes(), split.pooled_bytes());
    assert_eq!(split.host_pool_bytes(&study.catalog), study.catalog.total_bytes() - split.fixed_bytes());
    let lru = split.lru_capacity();
    assert!(lru.iter().all(|&slots| slots >= split.min_slots), "every class keeps its minimum: {lru:?}");
    // The hottest expert by calibration is fixed, both projections.
    let hottest = &split.fixed.projections[..2];
    assert_eq!(hottest[0].expert, hottest[1].expert);
}

#[test]
fn a_swap_keeps_each_class_s_fixed_slots_and_writes_back_what_it_demotes() {
    let study = fixture();
    let (cache, fixed) = fixture_split_bytes(&study);
    let shape = StepShape { rows: 1, step_tokens: 2048, top_k: 8 };
    let split = Split::new(&study.catalog, &study.traffic, shape, cache, fixed);
    // In turns: on one serving life of the slice's 288 tokens no LRU
    // projection comes back more often than the coldest fixed one is used.
    for (lanes, protocol) in [(2, Protocol::Turns { prompt: 16, decodes: 32 })] {
        let mut m = model(&study, &split, Levers::SERVED);
        let fixed_per_class = m.pinned_counts();
        let mut swapper = Swapper::new(SwapRule::STUDY, &m);
        let t = replay_with(&study, &mut m, lanes, protocol, Some(&mut swapper));
        assert!(!swapper.swaps.is_empty(), "{protocol:?}: the reduced trace swaps");
        assert_eq!(t.swaps, swapper.swaps.len() as u64);
        let catalog = &study.catalog;
        for &(promoted, demoted) in &swapper.swaps {
            assert_eq!(catalog.class_of(promoted), catalog.class_of(demoted), "{promoted:?} for {demoted:?}");
        }
        let written: u64 = swapper.swaps.iter().map(|&(_, demoted)| catalog.bytes(demoted)).sum();
        assert_eq!(t.write_back_bytes, written);
        assert_eq!(m.pinned_counts(), fixed_per_class, "{protocol:?}");
        // The last swap holds: nothing swapped its two again.
        let last = swapper.swaps.last().unwrap();
        assert!(m.is_pinned(last.0) && !m.is_pinned(last.1));
    }
}
