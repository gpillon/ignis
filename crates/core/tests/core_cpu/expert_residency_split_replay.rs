//! The replay of the expert cache's fixed part and LRU (GitHub #855, spec
//! #853; `support/residency_replay.rs`) on the committed reduced trace, no
//! GPU: `fixtures/residency_replay/`, two layers
//! (20 and 21) of Qwen4-35B-A3B's decode routing recorded on the RTX 5090
//! over the first 96 tokens of three recorded sequences (0, 24 and 48), the
//! lookahead stored 16 wide, in the converter's layout, 33,070 bytes;
//! `qwen4_routing_replay.rs`'s `qwen4_fixture` holds it to the traces and
//! writes it again under `IGNIS_RECORD_REPLAY_FIXTURE=1`, and
//! `IGNIS_RECORD_REPLAY_EXPECTED=1`, a variable of its own so that the
//! tallies are recorded on the slice as it is, has this test write the
//! tallies it expects (`expected.json`) again, and check nothing. And the budgets
//! Flash-Next's study replays: the expert cache each served load's plan
//! lines leave, byte for byte. One test reads machine-local data, the served
//! models' own catalogs (`each_offloaded_load_s_staging_ring_follows_the_fixed_part_its_cache_holds`,
//! which says why CI cannot have them); it skips where they are absent.

use std::path::{Path, PathBuf};

use ignis_core::ExpertResidency;
use ignis_core::residency::residency_table_bytes;

use ignis_core::residency::{Admission, Projection, ProjectionId, StepOutcome};

use crate::residency_replay::{
    CARD_16GB_BUDGET_BYTES, CARD_16GB_PLAN, Levers, Protocol, RTX5090_BUDGET_BYTES, RTX5090_PLAN, Reloads, Split,
    StepShape, SwapRule, Swapper, Tally, card_budget_bytes, fixture_runs, fixture_split_bytes, model, replay,
    replay_with, reversed_within, run_jobs,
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
    if std::env::var("IGNIS_RECORD_REPLAY_EXPECTED").is_ok_and(|v| v == "1") {
        let runs = fixture_runs(&study).iter().map(|(name, t)| (name.to_string(), tally_json(t))).collect();
        std::fs::write(&path, format!("{:#}\n", serde_json::Value::Object(runs))).expect("expected.json");
        println!("recorded {}: compared with nothing", path.display());
        return;
    }
    let expected: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).expect("expected.json")).expect("json");
    for (name, tally) in fixture_runs(&study) {
        assert_eq!(tally_json(&tally), expected[name], "{name}");
    }
}

/// The studies' job queue gives back its results in the jobs' order, the
/// first job finishing last; two replays' tallies sum count by count (a
/// study's halves).
#[test]
fn the_studies_jobs_come_back_in_their_order_and_tallies_sum() {
    let jobs: Vec<u64> = (0..12).collect();
    let out = run_jobs(&jobs, |&j| {
        std::thread::sleep(std::time::Duration::from_millis(12 - j));
        j * 3
    });
    assert_eq!(out, (0..12).map(|j| j * 3).collect::<Vec<_>>());
    let a = Tally { uses: 1, hits: 2, fixed_hits: 3, decoded: 4, rounds: 5, demand_bytes: 6, prefetch_bytes: 7, prefill_bytes: 8, swaps: 9, write_back_bytes: 10 };
    let b = Tally { uses: 10, hits: 20, fixed_hits: 30, decoded: 40, rounds: 50, demand_bytes: 60, prefetch_bytes: 70, prefill_bytes: 80, swaps: 90, write_back_bytes: 100 };
    let sum = Tally { uses: 11, hits: 22, fixed_hits: 33, decoded: 44, rounds: 55, demand_bytes: 66, prefetch_bytes: 77, prefill_bytes: 88, swaps: 99, write_back_bytes: 110 };
    assert_eq!(a + b, sum);
}

#[test]
fn every_decoded_token_uses_both_projections_of_each_expert_it_selects() {
    let study = fixture();
    let runs: std::collections::BTreeMap<_, _> = fixture_runs(&study).into_iter().collect();
    // One serving life decodes every token of the slice once: a use for each
    // projection of each expert the trace selected, counted off the trace.
    let selected: u64 = study.chunks.iter().map(|c| c.experts.iter().filter(|&&e| e >= 0).count() as u64).sum();
    assert_eq!(runs["all_lru"].uses, 2 * selected);
    // Every run, whatever its cache and protocol, uses a decoded token's
    // experts alike.
    let per_token = runs["all_lru"].uses / runs["all_lru"].decoded;
    for (name, t) in &runs {
        assert_eq!(t.uses, t.decoded * per_token, "{name}: one use per lane, projection and selected expert");
        assert!(t.hits <= t.uses && t.fixed_hits <= t.hits, "{name}");
    }
    // The all-LRU cache has no fixed part to hit; the fixed part's room comes
    // out of the LRU, so the two caches miss differently.
    assert_eq!(runs["all_lru"].decoded, 3 * 96);
    assert_eq!(runs["all_lru"].fixed_hits, 0);
    assert!(runs["fixed"].fixed_hits > 0);
    assert_ne!((runs["fixed"].hits, runs["fixed"].demand_bytes), (runs["all_lru"].hits, runs["all_lru"].demand_bytes));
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
    let by_calibration = ignis_core::residency::warm_start_order(&study.traffic);
    assert_eq!((hottest[0].layer, hottest[0].expert), (by_calibration[0].layer, by_calibration[0].expert));
    assert_eq!((hottest[1].layer, hottest[1].expert), (hottest[0].layer, hottest[0].expert));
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

/// The swap rule's variants the study replays (#855): which copies count as
/// reloads, a margin, a longer period, one swap a check.
fn variant_rules() -> [SwapRule; 6] {
    [
        SwapRule::STUDY,
        SwapRule { reloads: Reloads::UsedCopies, ..SwapRule::STUDY },
        SwapRule { reloads: Reloads::Misses, ..SwapRule::STUDY },
        SwapRule { margin: 2.0, ..SwapRule::STUDY },
        SwapRule { period_rounds: 32, half_life_checks: 32.0, ..SwapRule::STUDY },
        SwapRule { per_check: 1, ..SwapRule::STUDY },
    ]
}

#[test]
fn every_swap_falls_on_a_check_and_no_check_passes_its_rule_s_cap() {
    let study = fixture();
    let (cache, fixed) = fixture_split_bytes(&study);
    let shape = StepShape { rows: 1, step_tokens: 2048, top_k: 8 };
    let split = Split::new(&study.catalog, &study.traffic, shape, cache, fixed);
    let protocol = Protocol::Turns { prompt: 16, decodes: 32 };
    for rule in variant_rules() {
        let mut m = model(&study, &split, Levers::SERVED);
        let mut swapper = Swapper::new(rule, &m);
        let t = replay_with(&study, &mut m, 2, protocol, Some(&mut swapper));
        assert_eq!(swapper.checks, t.rounds / u64::from(rule.period_rounds), "{rule:?}: a check every period");
        assert_eq!(swapper.swap_rounds.len(), swapper.swaps.len(), "{rule:?}");
        assert!(swapper.swap_rounds.iter().all(|r| r % u64::from(rule.period_rounds) == 0), "{rule:?}");
        assert!(swapper.swap_rounds.windows(2).all(|w| w[0] <= w[1]), "{rule:?}: in order");
        for round in &swapper.swap_rounds {
            let at = swapper.swap_rounds.iter().filter(|r| *r == round).count();
            assert!(at as u32 <= rule.per_check, "{rule:?}: {at} swaps at round {round}");
        }
        assert!(t.swaps <= rule.cap(t.rounds), "{rule:?}");
    }
}

#[test]
fn a_rule_swaps_once_the_lru_projection_s_reloads_pass_its_margin_times_the_fixed_one_s_uses() {
    let today = SwapRule::STUDY;
    assert!(today.passes(3.0, 2.0) && !today.passes(2.0, 2.0), "today's: as soon as they pass");
    let margin = SwapRule { margin: 2.0, ..SwapRule::STUDY };
    assert!(!margin.passes(3.0, 2.0) && !margin.passes(4.0, 2.0) && margin.passes(4.5, 2.0));
    // A fixed projection the decode has not used gives way to any reload, whatever the margin.
    assert!(SwapRule { margin: 1e9, ..SwapRule::STUDY }.passes(0.5, 0.0));
}

#[test]
fn each_reload_source_counts_the_misses_and_its_own_share_of_the_prefetches() {
    let id = |expert| ProjectionId::new(0, expert, Projection::Down);
    // One miss, two prefetches for the next layer, and the first use of an
    // earlier prefetch among the hits.
    let out = StepOutcome {
        hits: vec![id(1), id(2)],
        prefetch_hits: vec![id(2)],
        misses: vec![(id(3), Admission::Slot)],
        prefetches: vec![(id(4), Admission::Slot), (id(5), Admission::Slot)],
        ..StepOutcome::default()
    };
    assert_eq!(Reloads::Copies.of(&out), [id(3), id(4), id(5)]);
    assert_eq!(Reloads::UsedCopies.of(&out), [id(3), id(2)]);
    assert_eq!(Reloads::Misses.of(&out), [id(3)]);
}

#[test]
fn a_swap_is_reversed_when_a_later_one_within_the_window_takes_either_of_its_two_back() {
    let id = |expert| ProjectionId::new(0, expert, Projection::GateUp);
    let (a, b, c, d) = (id(1), id(2), id(3), id(4));
    // A for B at 16; C for A at 32 (A demoted again); B for D at 2,000 (B
    // promoted again, 1,984 rounds after); D for C at 2,016 (D promoted
    // again; C demoted again, 1,984 rounds after).
    let swaps = [(a, b), (c, a), (b, d), (d, c)];
    let rounds = [16, 32, 2_000, 2_016];
    assert_eq!(reversed_within(&swaps, &rounds, 0), 0);
    assert_eq!(reversed_within(&swaps, &rounds, 16), 2, "the first by the second, the third by the fourth");
    assert_eq!(reversed_within(&swaps, &rounds, 1_024), 2);
    // The first is reversed twice (by the second, and by the third), and counts once.
    assert_eq!(reversed_within(&swaps, &rounds, 1_984), 3, "the second by the fourth too");
}

/// A model's catalog and calibration traffic from the machine-local traces
/// `var` names, or `None` (a SKIP) where they are absent.
fn machine_converter(var: &str) -> Option<(ignis_core::residency::ExpertCatalog, ignis_core::residency::ExpertTraffic)> {
    let root = ignis_artifact::machine_path(var);
    if root.join("work/converter.json").is_file() {
        Some(crate::routing_traces::read_converter(&root))
    } else {
        eprintln!("SKIP: no converter.json under {}", root.display());
        None
    }
}

/// The plan of a served load's `lines` at `budget_bytes`, as logged (two
/// whole layers of ring), and that plan with its ring settled on the fixed
/// part `split` gives its cache (GitHub #858), with a load's split of a step
/// of `rows` rows at `top_k`; the settled ring is the one the load's split
/// reserves at the settled cache, and the two share the logged plan's room.
fn settled_plan(
    catalog: &ignis_core::residency::ExpertCatalog, traffic: &ignis_core::residency::ExpertTraffic,
    lines: crate::residency_replay::PlanLines, budget_bytes: u64, rows: u32, top_k: u32,
    split: ignis_core::residency::ExpertSplit,
) -> (ignis_core::VramPlan, ignis_core::VramPlan) {
    let vram = lines.logged_plan(budget_bytes, lines.residency(catalog)).expect("the logged plan");
    let shape = StepShape { rows, step_tokens: lines.chunk_tokens, top_k };
    let ring_at = |cache: u64| Split::split(catalog, traffic, shape, cache, split).cache.staging_ring_bytes;
    let settled = ignis_core::residency::settle_staging_ring(&vram, |cache| Some(ring_at(cache)));
    assert_eq!(settled.staging_ring_bytes, ring_at(settled.expert_cache_bytes), "the load's ring at the plan's cache");
    assert!(settled.expert_cache_bytes + settled.staging_ring_bytes <= vram.expert_cache_bytes + vram.staging_ring_bytes);
    println!(
        "{split} at {budget_bytes}: ring {} -> {}, cache {} -> {}",
        vram.staging_ring_bytes, settled.staging_ring_bytes, vram.expert_cache_bytes, settled.expert_cache_bytes
    );
    (vram, settled)
}

/// GitHub #858 on the served models' own catalogs and calibration traffic
/// (machine-local, `IGNIS_FLASH_NEXT_TRACES` and `IGNIS_QWEN4_TRACES`;
/// skipped where absent), no load and no GPU. CI cannot have them: the test
/// reads each model's whole `work/converter.json`, written from its artifact,
/// since a served load's ring is two of its heaviest layers among all of
/// them and its fixed part follows every expert's calibration count, so a
/// committed slice of layers, as the reduced trace is, would not plan the
/// served load; and a whole model's calibration counts are its conversion
/// record, which the repository does not carry. The ring each offloaded load's
/// plan reserves, two whole layers before, two layers of the projections
/// outside its fixed part now. Flash-Next's rtx5090 load fixes 2 GiB
/// (`pinned_expert_bytes`): its ring shrinks by that part's share of its
/// heaviest layer, and its cache takes the bytes (2026-12-08: 1,574,895,616
/// to 1,574,486,016 bytes, the 2 GiB spread thin over 48 layers).
/// Qwen4-35B-A3B's 16 GB load gives its LRU 12 GiB, the whole cache, and
/// fixes nothing: its ring and its plan are the logged ones, byte for byte.
/// The same load's lines with the 4 GiB LRU the rtx5090 and rtx-24gb profiles
/// name, at 15 GiB (#857's offloaded GPU leg's budget), fix the rest of their
/// cache, and their ring shrinks with it (606,601,216 to 375,717,888).
#[test]
fn each_offloaded_load_s_staging_ring_follows_the_fixed_part_its_cache_holds() {
    use crate::residency_replay::{QWEN4_16GB_PLAN, RTX5090_ROWS};
    use ignis_core::residency::{ExpertSplit, prefill_staging_ring_bytes};
    if let Some((catalog, traffic)) = machine_converter("IGNIS_FLASH_NEXT_TRACES") {
        assert_eq!(prefill_staging_ring_bytes(&catalog), 1_574_895_616, "the served load's catalog");
        let (vram, settled) =
            settled_plan(&catalog, &traffic, RTX5090_PLAN, RTX5090_BUDGET_BYTES, RTX5090_ROWS, 10, ExpertSplit::Fixed(2 << 30));
        assert_eq!(vram.expert_cache_bytes, 16_376_012_880, "the logged cache");
        assert!(settled.staging_ring_bytes < vram.staging_ring_bytes, "Flash-Next's 2 GiB fixed part takes part of its heaviest layer");
    }
    if let Some((catalog, traffic)) = machine_converter("IGNIS_QWEN4_TRACES") {
        assert_eq!(prefill_staging_ring_bytes(&catalog), 606_601_216, "the served load's catalog");
        let (vram, settled) =
            settled_plan(&catalog, &traffic, QWEN4_16GB_PLAN, CARD_16GB_BUDGET_BYTES, 4, 8, ExpertSplit::Lru(12 << 30));
        assert_eq!(vram.expert_cache_bytes, 9_034_098_266, "the logged cache");
        assert_eq!(settled, vram, "a 12 GiB LRU fixes nothing: the 16 GB load's plan is the logged one");
        let (vram, settled) = settled_plan(&catalog, &traffic, QWEN4_16GB_PLAN, 15 << 30, 4, 8, ExpertSplit::Lru(4 << 30));
        assert!(settled.staging_ring_bytes < vram.staging_ring_bytes, "the fixed part takes part of the heaviest layer");
        assert!(settled.expert_cache_bytes > vram.expert_cache_bytes, "the cache takes what the ring gave back");
    }
}
