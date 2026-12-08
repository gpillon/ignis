//! The residency policy model replayed over real routing (spec flash-next/03,
//! GitHub #301, acceptance 5 and 6 on the CPU side).
//!
//! **Machine-local.** It reads a trace directory in the artifact's layout
//! (`docs/formats/flash-next-layout.md` §9 and §12: `work/converter.json` with
//! the K map, the class record bytes and the calibration traffic, and
//! `traces/<domain>/` as the converter writes them), from the directory
//! `IGNIS_FLASH_NEXT_TRACES` names (the converter's, or the study proxy
//! `expert_residency_study_proxy.py` writes in the same layout). Absent, it
//! skips: the default suite stays CPU-only and data-free.
//!
//! What it measures, at the study's 21.5 GB expert cache split into the
//! eight K-class pools as one LRU would hold it, warm-started from
//! calibration:
//! - per-domain decode hit rates at one lane and the residency cost per
//!   round at one and three lanes, against the simulation of `PLACEMENT.md`
//!   (a single byte-LRU over whole experts, no prefetch: 93-96%, 3.8 / 9.1 ms);
//! - the same with the router lookahead (W = 16), unbudgeted and at the
//!   plan's default prefetch budget;
//! - scan resistance: decode, then a 4096-token prefill of other text, then
//!   decode again — the post-prefill hit rate must stay within 2 points of
//!   the pre-prefill one (acceptance 6), and plain LRU admission of the same
//!   prefill is shown beside it.

use std::collections::BTreeSet;
use std::path::PathBuf;

use ignis_core::residency::{
    DEFAULT_PREFETCH_WIDTH, ExpertCachePlan, ExpertCacheRequest,
    KBits, KClass, LayerStep, Lend, LendSchedule, PolicyConfig, PrefetchBudget, Projection, ResidencyModel,
    default_prefetch_budget, lend_slots, min_slots_per_class, plan_expert_cache,
    prefill_staging_ring_bytes, residency_table_bytes, warm_start_order,
};

use crate::routing_traces;
use routing_traces::{load, Chunk, Study, LOOKAHEAD, TOP_K};

/// The simulation's assumptions (`PLACEMENT.md`): 12 GB/s, 20 us per fetch.
const BANDWIDTH: f64 = 12e9;
const FETCH_LATENCY: f64 = 20e-6;
const CACHE_BYTES: u64 = 21_500_000_000;
const DECODE_STEPS: usize = 256;

fn root() -> Option<PathBuf> {
    let path = ignis_artifact::machine_path("IGNIS_FLASH_NEXT_TRACES");
    if path.join("work/converter.json").is_file() && path.join("traces").is_dir() {
        Some(path)
    } else {
        eprintln!("SKIP: no Flash-Next routing traces at {}", path.display());
        None
    }
}

/// The plan's request at the study's cache.
fn cache_request(study: &Study) -> ExpertCacheRequest<'_> {
    let catalog = &study.catalog;
    let ring = prefill_staging_ring_bytes(catalog);
    let tables = residency_table_bytes(
        u64::from(catalog.layers()),
        u64::from(catalog.experts()),
        8192,
        DEFAULT_PREFETCH_WIDTH as u64,
    );
    ExpertCacheRequest {
        budget_bytes: CACHE_BYTES + ring + tables,
        planned_bytes: 0,
        staging_ring_bytes: ring,
        table_bytes: tables,
        floor_bytes: 0,
        allow_below_floor: false,
        catalog,
        traffic: &study.traffic,
        min_slots: min_slots_per_class(3, TOP_K as u32, DEFAULT_PREFETCH_WIDTH as u32),
    }
}

/// The plan at the study's cache: pools split as one LRU would hold them.
fn cache_plan(study: &Study) -> ExpertCachePlan {
    plan_expert_cache(&cache_request(study)).expect("plan")
}

/// A warm-started model on [`cache_plan`]'s pools.
fn warm_model(study: &Study, prefetch_width: usize, prefetch_budget: Option<PrefetchBudget>) -> ResidencyModel {
    let mut model = ResidencyModel::new(
        study.catalog.clone(),
        PolicyConfig {
            capacity: cache_plan(study).capacity(),
            prefetch_width,
            prefill_prefetch_width: prefetch_width,
            prefetch_budget,
        },
    );
    model.warm_start(&warm_start_order(&study.traffic));
    model
}

#[derive(Default, Clone, Copy)]
struct Tally {
    uses: u64,
    hits: u64,
    demand_bytes: u64,
    prefetch_bytes: u64,
    /// The simulation's per-round residency cost: demand bytes at 12 GB/s
    /// plus 20 us per expert with a missed projection.
    seconds: f64,
    rounds: u64,
}

impl Tally {
    fn rate(&self) -> f64 {
        self.hits as f64 / self.uses as f64
    }

    fn cost(&self) -> f64 {
        self.seconds / self.rounds as f64
    }

    fn moved_per_round(&self) -> f64 {
        (self.demand_bytes + self.prefetch_bytes) as f64 / self.rounds as f64
    }

    fn add(&mut self, other: &Tally) {
        self.uses += other.uses;
        self.hits += other.hits;
        self.demand_bytes += other.demand_bytes;
        self.prefetch_bytes += other.prefetch_bytes;
        self.seconds += other.seconds;
        self.rounds += other.rounds;
    }
}

/// `rounds` decode rounds of `lanes` (each a chunk and a token range), one
/// step per layer per round, tallied per lane.
fn decode(
    model: &mut ResidencyModel,
    lanes: &[(&Chunk, std::ops::Range<usize>)],
    prefetch_width: usize,
    per_lane: &mut [Tally],
) {
    let rounds = lanes.iter().map(|(_, r)| r.len()).min().unwrap();
    let layers = usize::from(model.catalog().layers());
    for round in 0..rounds {
        for layer in 0..layers {
            let picks: Vec<Vec<u16>> = lanes
                .iter()
                .map(|(c, r)| c.selected(r.start + round, layer))
                .collect();
            let ahead: Vec<Vec<u16>> = if prefetch_width > 0 && layer + 1 < layers {
                lanes
                    .iter()
                    .map(|(c, r)| c.lookahead(r.start + round, layer, prefetch_width))
                    .collect()
            } else {
                Vec::new()
            };
            let ahead_refs: Vec<&[u16]> = ahead.iter().map(|v| v.as_slice()).collect();
            let union: Vec<u16> = picks.iter().flatten().copied().collect();
            let out = model
                .step(&LayerStep::decode(layer as u16, &union).lookahead(&ahead_refs))
                .expect("step");
            let hit: BTreeSet<_> = out.hits.iter().map(|p| (p.expert, p.projection)).collect();
            let demand: u64 = out.misses.iter().map(|(p, _)| model.catalog().bytes(*p)).sum();
            let missed_experts: BTreeSet<u16> = out.misses.iter().map(|(p, _)| p.expert).collect();
            let prefetched: u64 = out.prefetches.iter().map(|(p, _)| model.catalog().bytes(*p)).sum();
            for (lane, pick) in picks.iter().enumerate() {
                let t = &mut per_lane[lane];
                for e in pick.iter().copied().collect::<BTreeSet<u16>>() {
                    for projection in Projection::ALL {
                        t.uses += 1;
                        t.hits += u64::from(hit.contains(&(e, projection)));
                    }
                }
            }
            // The round's cost is shared: book it on lane 0.
            let t = &mut per_lane[0];
            t.demand_bytes += demand;
            t.prefetch_bytes += prefetched;
            t.seconds += demand as f64 / BANDWIDTH + FETCH_LATENCY * missed_experts.len() as f64;
        }
        per_lane[0].rounds += 1;
    }
}

/// One prefill chunk over `tokens` of `chunks`, one step per layer, the
/// lookahead (every token's top-k, Flash-Next's prefill width since #306)
/// included. `scan` false admits it with plain LRU instead, as a decode step
/// would.
fn prefill(model: &mut ResidencyModel, tokens: &[(&Chunk, usize)], scan: bool) -> u64 {
    let (layers, experts) = (model.catalog().layers(), model.catalog().experts());
    let union = |pick: &dyn Fn(&Chunk, usize) -> Vec<u16>| {
        let mut seen = vec![false; usize::from(experts)];
        for (c, t) in tokens {
            for e in pick(c, *t) {
                seen[usize::from(e)] = true;
            }
        }
        (0..experts).filter(|&e| seen[usize::from(e)]).collect::<Vec<u16>>()
    };
    let mut moved = 0;
    for layer in 0..usize::from(layers) {
        let selected = union(&|c, t| c.selected(t, layer));
        let out = if scan {
            // Every token's top-k, as one-expert "lanes": the same union the
            // model would take from one ranking per token, built once.
            let ahead = if layer + 1 < usize::from(layers) {
                union(&|c, t| c.lookahead(t, layer, TOP_K))
            } else {
                Vec::new()
            };
            let lanes: Vec<&[u16]> = ahead.chunks(1).collect();
            model.step(&LayerStep::prefill(layer as u16, &selected).lookahead(&lanes))
        } else {
            model.step(&LayerStep::decode(layer as u16, &selected))
        }
        .expect("step");
        moved += out.bytes_moved;
    }
    moved
}

/// `PLACEMENT.md`'s dynamic row: 1-lane hit rate per domain.
const SIMULATED: [(&str, f64); 9] = [
    ("code", 0.96),
    ("prose", 0.95),
    ("chat", 0.95),
    ("en", 0.94),
    ("it", 0.94),
    ("zh", 0.95),
    ("math", 0.93),
    ("py", 0.95),
    ("mmlu", 0.94),
];

/// `PLACEMENT.md`'s dynamic row: residency cost per round, 1 and 3 lanes.
const SIMULATED_COST: [f64; 2] = [3.8e-3, 9.1e-3];

/// The traces, read once and shared by every test of this file (they run in
/// parallel); `None` when absent.
fn study() -> Option<&'static Study> {
    static STUDY: std::sync::OnceLock<Option<Study>> = std::sync::OnceLock::new();
    STUDY
        .get_or_init(|| {
            let root = root()?;
            let study = load(&root);
            println!("traces: {} ({} chunks)", root.display(), study.chunks.len());
            Some(study)
        })
        .as_ref()
}

/// Decode tallies at one lane (each chunk alone from the warm start, with
/// hit rates per domain) and at three (consecutive chunks in id order, as
/// the simulation grouped them).
fn decode_replay(
    study: &Study,
    width: usize,
    budget: Option<PrefetchBudget>,
) -> (Vec<(String, f64)>, Tally, Tally) {
    let warm = warm_model(study, width, budget);
    let mut by_domain: Vec<(String, Vec<f64>)> = Vec::new();
    let mut one = Tally::default();
    for chunk in &study.chunks {
        let mut model = warm.clone();
        let mut lane = [Tally::default()];
        decode(&mut model, &[(chunk, 0..DECODE_STEPS.min(chunk.tokens))], width, &mut lane);
        match by_domain.iter_mut().find(|(d, _)| *d == chunk.domain) {
            Some((_, rates)) => rates.push(lane[0].rate()),
            None => by_domain.push((chunk.domain.clone(), vec![lane[0].rate()])),
        }
        one.add(&lane[0]);
    }
    let mut lanes3 = [Tally::default(); 3];
    for group in study.chunks.chunks(3).filter(|g| g.len() == 3) {
        let mut model = warm.clone();
        let lanes: Vec<_> = group.iter().map(|c| (c, 0..DECODE_STEPS.min(c.tokens))).collect();
        decode(&mut model, &lanes, width, &mut lanes3);
    }
    // A round's bytes and seconds are booked on lane 0 alone.
    let mut three = lanes3[0];
    for lane in &lanes3[1..] {
        three.uses += lane.uses;
        three.hits += lane.hits;
    }
    let rates = by_domain
        .into_iter()
        .map(|(d, r)| {
            let mean = r.iter().sum::<f64>() / r.len() as f64;
            (d, mean)
        })
        .collect();
    (rates, one, three)
}

fn report(label: &str, rates: &[(String, f64)], one: &Tally, three: &Tally) {
    println!("{label}, 1 lane: hit rate by domain (simulation: one byte-LRU, no prefetch)");
    for (domain, simulated) in SIMULATED {
        if let Some((_, mean)) = rates.iter().find(|(d, _)| d == domain) {
            println!("  {domain:6} {:5.1}%  ({:.0}%)", mean * 100.0, simulated * 100.0);
        }
    }
    // Domains the converter traces beyond the study's (de, ja): printed, nothing to compare.
    for (domain, mean) in rates.iter().filter(|(d, _)| SIMULATED.iter().all(|(s, _)| s != d)) {
        println!("  {domain:6} {:5.1}%  (not simulated)", mean * 100.0);
    }
    for (lanes, t, simulated) in [(1, one, SIMULATED_COST[0]), (3, three, SIMULATED_COST[1])] {
        println!(
            "  {lanes} lane(s): hit {:.1}% | demand {:.1} MB + prefetch {:.1} MB per round, {:.2} ms of link at 12 GB/s | demand cost {:.2} ms per round (simulation {:.1} ms)",
            t.rate() * 100.0,
            t.demand_bytes as f64 / t.rounds as f64 / 1e6,
            t.prefetch_bytes as f64 / t.rounds as f64 / 1e6,
            t.moved_per_round() / BANDWIDTH * 1e3,
            t.cost() * 1e3,
            simulated * 1e3
        );
    }
}

/// Acceptance 5's comparison, on the CPU model: without prefetch, as the
/// simulation ran, hit rates per domain within 3 points and the residency
/// cost per round within 1.3x, at one lane and at three.
#[test]
fn decode_on_real_routing_matches_the_simulation() {
    let Some(study) = study() else { return };
    let (rates, one, three) = decode_replay(study, 0, None);
    println!("{:?}", cache_plan(study));
    report("W = 0", &rates, &one, &three);
    for (domain, simulated) in SIMULATED {
        let (_, mean) = rates.iter().find(|(d, _)| d == domain).expect("every domain traced");
        assert!(
            (mean - simulated).abs() <= 0.03,
            "{domain}: {mean:.3} against the simulation's {simulated}"
        );
    }
    assert!(one.cost() <= 1.3 * SIMULATED_COST[0], "1 lane: {:.2} ms", one.cost() * 1e3);
    assert!(three.cost() <= 1.3 * SIMULATED_COST[1], "3 lanes: {:.2} ms", three.cost() * 1e3);
}

/// The router lookahead at W = 16 turns most of the remaining misses into
/// prefetch hits. Unbudgeted it moves more bytes than the link carries in a
/// step (reported, not asserted); held to the plan's default budget, which
/// follows each step's rows, the link fits.
/// The cost printed is the demand misses alone, prefetches taken as hidden
/// behind compute: whether they are is a timing question for the GPU replay.
#[test]
fn the_lookahead_turns_most_remaining_misses_into_hits() {
    let Some(study) = study() else { return };
    let (rates, one_open, three_open) = decode_replay(study, DEFAULT_PREFETCH_WIDTH, None);
    report("W = 16, no budget", &rates, &one_open, &three_open);
    let (rates, one, three) = decode_replay(study, DEFAULT_PREFETCH_WIDTH, Some(default_prefetch_budget()));
    report("W = 16, default budget", &rates, &one, &three);
    // Without the lookahead the same replay hits ~94.5% at ~3.8 ms a round.
    // GitHub #306 (2026-10-07, owner and coordinator): the budget that
    // follows the rows replays at 95.9% and 2.90 ms at one lane, where the
    // old one replayed 96.5% and 2.37 ms, and serves one lane faster (its
    // smaller one-row budget leaves less prefetch copying at the next
    // layer's join). The served gain is measured; these are proxies that
    // score every prefetch as hidden. So the hit rate holds at 95.5% (was
    // 96%), the demand cost at 0.8 of the simulation's (was 0.75).
    assert!(one.rate() >= 0.955, "{:.3}", one.rate());
    assert!(one.cost() <= SIMULATED_COST[0] * 0.8, "{:.2} ms", one.cost() * 1e3);
    // Within the budget, the link carries a round's bytes in the time of
    // the round's compute plus the demand misses' own wait: the simulation's
    // 6 ms step at one lane; at three, the served round's compute, its ITL
    // less its stall at the 262K x 3-lane default, 30 - 19.1 ms
    // (`docs/findings/2026-10-06-flash-next-decode-round.md`), in place of
    // the simulation's 7 ms, which three rows' 15.75 ms of link exceed by
    // 0.7 ms. Unbudgeted, three lanes' 29 ms still fail it.
    let fits = |t: &Tally, step: f64| t.moved_per_round() / BANDWIDTH <= step + t.cost();
    for (t, step) in [(&one, 6e-3), (&three, 10.9e-3)] {
        assert!(fits(t, step), "{:.2} ms", t.moved_per_round() / BANDWIDTH * 1e3);
    }
    assert!(!fits(&three_open, 10.9e-3), "{:.2} ms", three_open.moved_per_round() / BANDWIDTH * 1e3);
}

/// Per chunk (every `every`-th): decode 256 tokens to settle, 256 measured
/// (pre), a 4096-token prefill of the next two chunks, 256 measured (post).
/// Returns the pre and post tallies and the bytes the prefills moved.
fn scan_replay(study: &Study, width: usize, scan: bool, every: usize) -> (Tally, Tally, u64) {
    let budget = (width > 0).then(default_prefetch_budget);
    let warm = warm_model(study, width, budget);
    let n = study.chunks.len();
    let (mut pre, mut post, mut moved, mut runs) = (Tally::default(), Tally::default(), 0u64, 0u64);
    for (i, a) in study.chunks.iter().enumerate().step_by(every) {
        if a.tokens < 3 * DECODE_STEPS {
            continue;
        }
        let others = [&study.chunks[(i + 1) % n], &study.chunks[(i + 2) % n]];
        let tokens: Vec<(&Chunk, usize)> = others
            .iter()
            .flat_map(|c| (0..c.tokens.min(2048)).map(move |t| (*c, t)))
            .collect();
        let mut model = warm.clone();
        let mut settle = [Tally::default()];
        decode(&mut model, &[(a, 0..DECODE_STEPS)], width, &mut settle);
        decode(&mut model, &[(a, DECODE_STEPS..2 * DECODE_STEPS)], width, std::slice::from_mut(&mut pre));
        moved += prefill(&mut model, &tokens, scan);
        decode(&mut model, &[(a, 2 * DECODE_STEPS..3 * DECODE_STEPS)], width, std::slice::from_mut(&mut post));
        runs += 1;
    }
    println!(
        "W = {width}, {:14} pre {:.1}% ({:.1} MB/token) | post {:.1}% ({:.1} MB/token) | drop {:.1} points | a warm 4096-token prefill moved {:.1} GB ({runs} runs)",
        if scan { "scan-resistant" } else { "plain LRU" },
        pre.rate() * 100.0,
        pre.moved_per_round() / 1e6,
        post.rate() * 100.0,
        post.moved_per_round() / 1e6,
        (pre.rate() - post.rate()) * 100.0,
        moved as f64 / runs as f64 / 1e9
    );
    (pre, post, moved)
}

/// Acceptance 6: decode, a 4096-token prefill of other text, decode again —
/// with the lookahead, the post-prefill hit rate within 2 points of the
/// pre-prefill one.
#[test]
fn a_scan_resistant_prefill_keeps_the_decode_hit_rate() {
    let Some(study) = study() else { return };
    let (pre, post, _) = scan_replay(study, DEFAULT_PREFETCH_WIDTH, true, 1);
    assert!(
        pre.rate() - post.rate() <= 0.02,
        "a prefill costs decode {:.1} points",
        (pre.rate() - post.rate()) * 100.0
    );
}

/// GitHub #784 (spec #781): [`scan_replay`]'s turns with the lookahead,
/// round by round, the staging ring lent as `lend` if given, as the leaf
/// lends it: at the first decode round after a prefill
/// (`LendSchedule::new(0)`), handed back before the prefill. Per run, the
/// 256 measured rounds before the prefill as one tally and the 256 after it
/// one tally a round.
fn lent_scan_replay(study: &Study, every: usize, lend: Option<Lend>) -> Vec<(Tally, Vec<Tally>)> {
    let width = DEFAULT_PREFETCH_WIDTH;
    let mut warm = warm_model(study, width, Some(default_prefetch_budget()));
    if let Some(lend) = lend {
        warm.set_lend(lend).expect("lend");
    }
    let n = study.chunks.len();
    let mut runs = Vec::new();
    for (i, a) in study.chunks.iter().enumerate().step_by(every) {
        if a.tokens < 3 * DECODE_STEPS {
            continue;
        }
        let others = [&study.chunks[(i + 1) % n], &study.chunks[(i + 2) % n]];
        let tokens: Vec<(&Chunk, usize)> = others
            .iter()
            .flat_map(|c| (0..c.tokens.min(2048)).map(move |t| (*c, t)))
            .collect();
        let mut model = warm.clone();
        let mut schedule = LendSchedule::new(0);
        let rounds = |model: &mut ResidencyModel, schedule: &mut LendSchedule, from: usize, tallies: &mut [Tally]| {
            for (r, tally) in tallies.iter_mut().enumerate() {
                if lend.is_some() && schedule.round() {
                    model.lend();
                }
                let at = from + r;
                decode(model, &[(a, at..at + 1)], width, std::slice::from_mut(tally));
            }
        };
        let mut settle = vec![Tally::default(); DECODE_STEPS];
        rounds(&mut model, &mut schedule, 0, &mut settle);
        let mut pre = vec![Tally::default(); DECODE_STEPS];
        rounds(&mut model, &mut schedule, DECODE_STEPS, &mut pre);
        if lend.is_some() && schedule.prefill() {
            model.hand_back();
        }
        prefill(&mut model, &tokens, true);
        let mut post = vec![Tally::default(); DECODE_STEPS];
        rounds(&mut model, &mut schedule, 2 * DECODE_STEPS, &mut post);
        let mut before = Tally::default();
        pre.iter().for_each(|t| before.add(t));
        runs.push((before, post));
    }
    runs
}

/// The rounds after the prefill until the hit rate over the next 32 rounds
/// first reaches `pre`'s; `None` if it never does within the run.
fn climb_back(pre: &Tally, post: &[Tally]) -> Option<usize> {
    const WINDOW: usize = 32;
    (0..=post.len() - WINDOW).find(|&r| {
        let mut window = Tally::default();
        post[r..r + WINDOW].iter().for_each(|t| window.add(t));
        window.rate() >= pre.rate()
    })
}

/// GitHub #784 (spec #781, the restated acceptance 6): decode, a 4096-token
/// prefill of other text, decode again, with the expert staging ring lent
/// between prefills and without. Lending on, the decode hit rate after the
/// prefill is never below lending off's in any run; lending off, it stays
/// within 2 points of the one before, as without lending. The rounds the
/// cache takes to climb back to the hit rate before the prefill are printed,
/// not gated.
#[test]
fn with_lending_the_hit_rate_after_a_prefill_is_never_below_lending_off_s() {
    let Some(study) = study() else { return };
    let request = cache_request(study);
    let lend = lend_slots(&request, request.staging_ring_bytes).expect("lent slots");
    println!("lent: {:?} ({} bytes)", lend.slots, lend.bytes(&study.catalog));
    let off = lent_scan_replay(study, 1, None);
    let on = lent_scan_replay(study, 1, Some(lend));
    assert_eq!(off.len(), on.len());
    assert!(!off.is_empty(), "no chunk long enough");
    let total = |runs: &[(Tally, Vec<Tally>)]| {
        let (mut pre, mut post) = (Tally::default(), Tally::default());
        for (p, rounds) in runs {
            pre.add(p);
            rounds.iter().for_each(|t| post.add(t));
        }
        (pre, post)
    };
    for (arm, runs) in [("lending off", &off), ("lending on", &on)] {
        let (pre, post) = total(runs);
        let climbs: Vec<Option<usize>> = runs.iter().map(|(p, rounds)| climb_back(p, rounds)).collect();
        let mut back: Vec<usize> = climbs.iter().flatten().copied().collect();
        back.sort_unstable();
        println!(
            "{arm:11}: pre {:.2}% | post {:.2}% | climb back (rounds, 32-round window): median {:?}, max {:?}, {} of {} runs never within 256",
            pre.rate() * 100.0,
            post.rate() * 100.0,
            back.get(back.len() / 2),
            back.last(),
            climbs.iter().filter(|c| c.is_none()).count(),
            runs.len()
        );
    }
    let (off_pre, off_post) = total(&off);
    assert!(off_pre.rate() - off_post.rate() <= 0.02, "lending off, a prefill costs decode {:.1} points", (off_pre.rate() - off_post.rate()) * 100.0);
    for (run, ((_, off_post), (_, on_post))) in off.iter().zip(&on).enumerate() {
        let (mut off_rate, mut on_rate) = (Tally::default(), Tally::default());
        off_post.iter().for_each(|t| off_rate.add(t));
        on_post.iter().for_each(|t| on_rate.add(t));
        assert!(
            on_rate.rate() >= off_rate.rate(),
            "run {run}: after the prefill lending on hits {:.2}%, lending off {:.2}%",
            on_rate.rate() * 100.0,
            off_rate.rate() * 100.0
        );
    }
}

/// The check discriminates: without the lookahead to hide misses, plain LRU
/// admission of the same prefill evicts the decode working set, which
/// scan-resistant admission keeps (every second chunk).
#[test]
fn plain_lru_admission_of_a_prefill_would_cost_decode_what_scan_resistance_saves() {
    let Some(study) = study() else { return };
    let (scan_pre, scan_post, scan_moved) = scan_replay(study, 0, true, 2);
    let (lru_pre, lru_post, lru_moved) = scan_replay(study, 0, false, 2);
    let scan_drop = scan_pre.rate() - scan_post.rate();
    let lru_drop = lru_pre.rate() - lru_post.rate();
    assert!(
        lru_drop > scan_drop + 0.01,
        "plain LRU {:.1} points against scan-resistant {:.1}",
        lru_drop * 100.0,
        scan_drop * 100.0
    );
    assert!(scan_moved < lru_moved);
}

/// The replay reads the converter's trace layout (flash-next-layout.md §9 and §12, as
/// `tools/flash-next-converter/finish.py` writes it): a two-layer,
/// four-expert tree written here in that shape, with a `long` set beside
/// the test one that the replay leaves out.
#[test]
fn the_replay_reads_the_converter_s_trace_layout() {
    let root = std::env::temp_dir().join(format!("ignis-residency-traces-{}", std::process::id()));
    write_trace_tree(&root, TOP_K, LOOKAHEAD);
    let study = load(&root);
    std::fs::remove_dir_all(&root).ok();
    assert_eq!((study.top_k, study.lookahead), (TOP_K, LOOKAHEAD));
    assert_eq!((study.catalog.layers(), study.catalog.experts()), (2, 4));
    assert_eq!(
        study.catalog.class_of(ignis_core::residency::ProjectionId::new(1, 2, Projection::Down)),
        KClass::new(Projection::Down, KBits::K4)
    );
    // The test set's two chunks, in index order; the long set left out.
    let ids: Vec<_> = study.chunks.iter().map(|c| (c.id, c.tokens, c.domain.as_str())).collect();
    assert_eq!(ids, [(3, 2, "code"), (9, 3, "code")]);
    // Chunk 3 is the file's second: its first token is the file's fourth.
    let chunk = &study.chunks[0];
    assert_eq!(chunk.selected(0, 1), [0, 1, 2, 3, 0, 1, 2, 3, 0, 1]);
    assert_eq!(chunk.lookahead(0, 0, 3), [3, 0, 1]);
    assert!(chunk.lookahead(0, 1, 16).is_empty());
    assert_eq!(warm_start_order(&study.traffic)[0], ignis_core::residency::ProjectionId::new(0, 3, Projection::GateUp));
}

/// A two-layer, four-expert trace tree in the converter's layout at `root`,
/// the router's selection `top_k` wide and the lookahead `width`: a `code`
/// test set of chunks 9 and 3 (3 and 2 tokens) and a one-token `long` set.
fn write_trace_tree(root: &std::path::Path, top_k: usize, width: usize) {
    use serde_json::json;
    let _ = std::fs::remove_dir_all(root);
    std::fs::create_dir_all(root.join("work")).unwrap();
    let classes: Vec<_> = [
        ("gu-2", 827_392),
        ("gu-2.5", 1_032_192),
        ("gu-3", 1_236_992),
        ("gu-4", 1_646_592),
        ("dn-2", 417_792),
        ("dn-2.5", 520_192),
        ("dn-3", 622_592),
        ("dn-4", 827_392),
    ]
    .iter()
    .map(|(class, bytes)| json!({"class": class, "projections": 1, "record_bytes": bytes, "traffic_share": 0.0}))
    .collect();
    let converter = json!({
        "schema": "flash-next-converter-v1",
        "k_map": {"layers": [
            {"layer": 0, "gu": [4, 5, 6, 8], "dn": [4, 4, 4, 4]},
            {"layer": 1, "gu": [4, 4, 4, 4], "dn": [5, 6, 8, 4]},
        ]},
        "k_classes": classes,
        "expert_traffic": {"layers": [
            {"layer": 0, "counts": [1, 2, 3, 4]},
            {"layer": 1, "counts": [4, 3, 2, 1]},
        ]},
    });
    std::fs::write(root.join("work/converter.json"), converter.to_string()).unwrap();
    // Token-major (N, 2, k): expert (token + layer + rank) % 4, and a
    // lookahead whose last layer is -1, as the converter writes it.
    let write_set = |name: &str, set: &str, chunks: &[u64], valid: &[u64]| {
        let dir = root.join("traces").join(name);
        std::fs::create_dir_all(&dir).unwrap();
        let n: u64 = valid.iter().sum();
        let mut experts = Vec::new();
        let mut lookahead = Vec::new();
        for t in 0..n as i16 {
            for layer in 0..2i16 {
                experts.extend((0..top_k as i16).map(|r| (t + layer + r) % 4));
                lookahead.extend((0..width as i16).map(|r| if layer == 1 { -1 } else { (t + r) % 4 }));
            }
        }
        let bytes = |v: &[i16]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        std::fs::write(dir.join("experts.i16"), bytes(&experts)).unwrap();
        std::fs::write(dir.join("lookahead.i16"), bytes(&lookahead)).unwrap();
        let manifest = json!({"tokens": n, "layers": 2, "set": set, "chunks": chunks, "valid": valid,
                              "stream": "quantized", "order": "token-major (N, layers, k)"});
        std::fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
    };
    write_set("code", "test", &[9, 3], &[3, 2]);
    write_set("long8192", "long", &[0], &[1]);
}

/// A Qwen4-35B-A3B recording in the same layout (spec #853, #855's phase 2)
/// stores its top 8 and the lookahead's 16: the loader reads the widths off
/// the files, and a ranking asked wider than the stored one is the stored one.
#[test]
fn the_replay_reads_a_trace_tree_of_another_top_k_and_lookahead_width() {
    let root = std::env::temp_dir().join(format!("ignis-residency-traces-top8-{}", std::process::id()));
    write_trace_tree(&root, 8, 16);
    let study = load(&root);
    std::fs::remove_dir_all(&root).ok();
    assert_eq!((study.top_k, study.lookahead), (8, 16));
    let ids: Vec<_> = study.chunks.iter().map(|c| (c.id, c.tokens)).collect();
    assert_eq!(ids, [(3, 2), (9, 3)]);
    // Chunk 3's first token is the file's fourth, as at Flash-Next's widths.
    let chunk = &study.chunks[0];
    assert_eq!(chunk.selected(0, 1), [0, 1, 2, 3, 0, 1, 2, 3]);
    assert_eq!(chunk.selected(1, 0), [0, 1, 2, 3, 0, 1, 2, 3]);
    assert_eq!(chunk.lookahead(1, 0, 3), [0, 1, 2]);
    assert_eq!(chunk.lookahead(0, 0, 20).len(), 16);
}
