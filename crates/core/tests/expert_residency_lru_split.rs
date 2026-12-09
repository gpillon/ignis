//! The expert cache split into a fixed part and an LRU, replayed on the
//! Flash-Next converter's routing (GitHub #855, spec #853): per VRAM budget
//! and fixed part, the demand bytes and the hit rate per decoded token, with
//! and without swaps at rebalancing's checks, and the bytes the swaps write
//! back (`support/residency_replay.rs` holds the replay).
//!
//! `#[ignore]` and machine-local: it reads the converter's traces from
//! `IGNIS_FLASH_NEXT_TRACES` (the artifact directory; flash-next-layout.md
//! §9, §12), as the other residency studies do. Three tests:
//! - `lru_split_anchor`: the replay at the partial-exclusive study's cache
//!   and protocol gives that finding's numbers back
//!   (`docs/findings/2026-10-18-partial-exclusive-expert-pool.md`);
//! - `lru_split_levers`, only under `IGNIS_REPLAY_STUDY=1`, which no profile
//!   sets (it measures, twenty minutes of CPU, and checks nothing): what the
//!   matrix's fixed-part cost owes to the levers, the cache and the
//!   protocol, the levers against their served effect, and the swaps' cap;
//! - `lru_split_study`, under `IGNIS_REPLAY_STUDY=1` too (an hour of CPU,
//!   and checks nothing): the matrix, printed (budgets: the rtx5090
//!   profile's and 12, 16 and 24 GB cards; `IGNIS_REPLAY_THREADS` threads, 2
//!   by default, 3 at most).
//!
//! The reduced trace the CI test replays (`fixtures/residency_replay/`) is a
//! slice of Qwen4-35B-A3B's recorded routing (`qwen4_routing_replay.rs`'s
//! `qwen4_fixture`).

#[path = "support/routing_traces.rs"]
mod routing_traces;

#[path = "support/residency_replay.rs"]
mod residency_replay;

use std::path::PathBuf;

use ignis_artifact::machine_path;
use residency_replay::{
    CARD_16GB_PLAN, Levers, PlanLines, Protocol, RTX5090_BUDGET_BYTES, RTX5090_PLAN, RTX5090_ROWS, Split, StepShape,
    SwapRule, Tally, card_budget_bytes, model, replay,
};
use routing_traces::{Study, load};

fn root() -> Option<PathBuf> {
    let path = machine_path("IGNIS_FLASH_NEXT_TRACES");
    (path.join("work/converter.json").is_file() && path.join("traces").is_dir()).then_some(path)
}

/// Whether a study that only measures runs: under `IGNIS_REPLAY_STUDY=1`
/// alone, as `qwen4_routing_replay.rs`'s, so that the GPU profile, which sets
/// `IGNIS_FLASH_NEXT_TRACES`, does not spend its lock on CPU that checks
/// nothing.
fn study_asked() -> bool {
    let asked = std::env::var("IGNIS_REPLAY_STUDY").is_ok_and(|v| v == "1");
    if !asked {
        println!("IGNIS_REPLAY_STUDY=1 runs the study");
    }
    asked
}

fn study() -> Option<Study> {
    let Some(root) = root() else {
        // Under the GPU profile a missing fixture fails (ADR 0006).
        ignis_core::gpu_profile::skip_or_fail("IGNIS_FLASH_NEXT_TRACES names no converter traces (work/converter.json and traces/)");
        return None;
    };
    let study = load(&root);
    let tokens: usize = study.chunks.iter().map(|c| c.tokens).sum();
    println!(
        "traces: {} ({} test chunks, {tokens} tokens, top {} and a lookahead of {}), catalog {} B over {} layers x {} experts",
        root.display(),
        study.chunks.len(),
        study.top_k,
        study.lookahead,
        study.catalog.total_bytes(),
        study.catalog.layers(),
        study.catalog.experts()
    );
    Some(study)
}

const GIB: u64 = 1 << 30;

fn mb(bytes: f64) -> f64 {
    bytes / 1e6
}

/// The partial-exclusive study's cache, protocol and pins: 18,443,439,440
/// bytes split for 3 lanes at an 8,192-token chunk, no rebalancing or
/// lending, one serving life at one lane, pins in GB. Its finding: no pin
/// 95.70% of uses hit, 29.0 MB/token of demand; 2 GB 95.66%, 29.3.
#[test]
#[ignore = "machine-local: IGNIS_FLASH_NEXT_TRACES, minutes of CPU"]
fn lru_split_anchor() {
    let Some(study) = study() else { return };
    let shape = StepShape { rows: 3, step_tokens: 8192, top_k: study.top_k as u32 };
    for (fixed, hit, demand) in [(0u64, 95.70, 29.0), (2_000_000_000, 95.66, 29.3)] {
        let split = Split::new(&study.catalog, &study.traffic, shape, 18_443_439_440, fixed);
        let mut m = model(&study, &split, Levers::NONE);
        let t = replay(&study, &mut m, 1, Protocol::Life, None);
        println!(
            "anchor, fixed {:.2} GB: hit {:.2}% ({:.2}% fixed), demand {:.1} MB/token, prefetch {:.1}",
            split.fixed_bytes() as f64 / 1e9,
            t.hit_rate() * 100.0,
            t.fixed_hits as f64 / t.uses as f64 * 100.0,
            mb(t.demand_per_token()),
            mb(t.prefetch_per_token())
        );
        assert!((t.hit_rate() * 100.0 - hit).abs() < 0.01, "hit rate {} against {hit}", t.hit_rate() * 100.0);
        assert!((mb(t.demand_per_token()) - demand).abs() < 0.05, "demand {} against {demand}", mb(t.demand_per_token()));
    }
}

/// What the matrix's fixed-part cost owes to what, each run one lane:
/// - the levers and the cache: no fixed part and today's 2 GiB, under no
///   lever, rebalancing alone, lending alone and both, at the rtx5090
///   profile's cache and at the anchor's (18,443,439,440 B split for 3
///   lanes), one serving life;
/// - the levers against what they did served at 16 GB (the 2026-12-04
///   levers finding: decode bytes a token -3% rebalancing alone, -16%
///   lending alone, -19% both): no fixed part, turns of a 512-token prompt
///   and 300 decoded tokens, so the ring is handed back;
/// - today's 2 GiB in those turns at the rtx5090 profile's cache;
/// - swaps at 1 and 16 a check (the matrix's 4) at 2 GiB.
#[test]
#[ignore = "machine-local: IGNIS_FLASH_NEXT_TRACES, twenty minutes of CPU under IGNIS_REPLAY_STUDY=1"]
fn lru_split_levers() {
    if !study_asked() {
        return;
    }
    let Some(study) = study() else { return };
    let top_k = study.top_k as u32;
    let rtx5090 = RTX5090_PLAN.expert_cache_bytes(RTX5090_BUDGET_BYTES, RTX5090_PLAN.residency(&study.catalog)).expect("the plan");
    let card16 = CARD_16GB_PLAN.expert_cache_bytes(card_budget_bytes(16), CARD_16GB_PLAN.residency(&study.catalog)).expect("the plan");
    let served = StepShape { rows: RTX5090_ROWS, step_tokens: RTX5090_PLAN.chunk_tokens, top_k };
    let anchor = StepShape { rows: 3, step_tokens: 8192, top_k };
    let card = StepShape { rows: 1, step_tokens: CARD_16GB_PLAN.chunk_tokens, top_k };
    let levers = [
        ("none", Levers::NONE),
        ("rebalance", Levers { rebalance: true, lend: false }),
        ("lend", Levers { rebalance: false, lend: true }),
        ("both", Levers::SERVED),
    ];
    let turns = Protocol::Turns { prompt: 512, decodes: 300 };
    let cap = |per_check| Some(SwapRule { per_check, ..SwapRule::STUDY });
    type Job = (String, u64, StepShape, u64, Levers, Protocol, Option<SwapRule>);
    let mut jobs: Vec<Job> = Vec::new();
    for (cache_name, cache, shape) in [("rtx5090", rtx5090, served), ("anchor", 18_443_439_440, anchor)] {
        for (name, l) in levers {
            for fixed in [0, 2 * GIB] {
                jobs.push((format!("{cache_name} life {name}"), cache, shape, fixed, l, Protocol::Life, None));
            }
        }
    }
    for (name, l) in levers {
        jobs.push((format!("16gb turns {name}"), card16, card, 0, l, turns, None));
    }
    for fixed in [0, 2 * GIB] {
        jobs.push(("rtx5090 turns both".into(), rtx5090, served, fixed, Levers::SERVED, turns, None));
    }
    for per_check in [1, 16] {
        jobs.push((format!("rtx5090 life both, swaps {per_check} a check"), rtx5090, served, 2 * GIB, Levers::SERVED, Protocol::Life, cap(per_check)));
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let rows = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..threads() {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some((name, cache, shape, fixed, levers, protocol, swaps)) = jobs.get(i) else { break };
                let split = Split::new(&study.catalog, &study.traffic, *shape, *cache, *fixed);
                let mut m = model(&study, &split, *levers);
                let t = replay(&study, &mut m, 1, *protocol, *swaps);
                let row = format!(
                    "{name:36} cache {:5.2} GB fixed {:.2} GiB: hit {:.3}%, demand {:.3} + prefetch {:.3} = {:.3} MB/token, prefill {:.1} MB/token, swaps {} ({:.4} MB/token written back)",
                    *cache as f64 / 1e9,
                    split.fixed_bytes() as f64 / GIB as f64,
                    t.hit_rate() * 100.0,
                    mb(t.demand_per_token()),
                    mb(t.prefetch_per_token()),
                    mb(t.demand_per_token() + t.prefetch_per_token()),
                    mb(t.prefill_bytes as f64 / t.decoded as f64),
                    t.swaps,
                    mb(t.write_back_per_token()),
                );
                println!("{row}");
                rows.lock().unwrap().push((i, row));
            });
        }
    });
    let mut rows = rows.into_inner().unwrap();
    rows.sort();
    println!("\n== in order");
    for (_, row) in rows {
        println!("{row}");
    }
}

/// A budget the matrix replays: the plan lines its cache is derived from,
/// the widest decode step, and the lane counts replayed.
#[derive(Clone, Copy)]
struct Budget {
    name: &'static str,
    budget_bytes: u64,
    lines: PlanLines,
    rows: u32,
    lanes: &'static [usize],
}

fn budgets() -> Vec<Budget> {
    let card = |name, gib| Budget { name, budget_bytes: card_budget_bytes(gib), lines: CARD_16GB_PLAN, rows: 1, lanes: &[1] };
    vec![
        Budget { name: "rtx5090", budget_bytes: RTX5090_BUDGET_BYTES, lines: RTX5090_PLAN, rows: RTX5090_ROWS, lanes: &[1, 3] },
        card("24gb", 24),
        card("16gb", 16),
        card("12gb", 12),
    ]
}

/// The fixed parts replayed, as shares of the cache's pooled bytes in
/// sixteenths, and today's 2 GiB.
const FIXED_SIXTEENTHS: [u64; 8] = [0, 1, 2, 3, 4, 6, 8, 12];

struct Run {
    budget: &'static str,
    lanes: usize,
    cache_bytes: u64,
    split: Split,
    off: Tally,
    on: Tally,
}

/// One budget's runs at one fixed part and lane count: served levers, one
/// serving life, swaps off and on.
fn run(study: &Study, budget: &Budget, cache_bytes: u64, fixed_bytes: u64, lanes: usize) -> Run {
    let shape = StepShape { rows: budget.rows, step_tokens: budget.lines.chunk_tokens, top_k: study.top_k as u32 };
    let split = Split::new(&study.catalog, &study.traffic, shape, cache_bytes, fixed_bytes);
    let mut off = model(study, &split, Levers::SERVED);
    let off = replay(study, &mut off, lanes, Protocol::Life, None);
    let mut on = model(study, &split, Levers::SERVED);
    let on = replay(study, &mut on, lanes, Protocol::Life, Some(SwapRule::STUDY));
    Run { budget: budget.name, lanes, cache_bytes, split, off, on }
}

fn threads() -> usize {
    std::env::var("IGNIS_REPLAY_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(2).clamp(1, 3)
}

#[test]
#[ignore = "machine-local: IGNIS_FLASH_NEXT_TRACES, an hour of CPU under IGNIS_REPLAY_STUDY=1"]
fn lru_split_study() {
    if !study_asked() {
        return;
    }
    let Some(study) = study() else { return };
    let mut jobs = Vec::new();
    for budget in budgets() {
        let residency = budget.lines.residency(&study.catalog);
        let cache_bytes = budget.lines.expert_cache_bytes(budget.budget_bytes, residency).expect("the plan at the budget");
        let shape = StepShape { rows: budget.rows, step_tokens: budget.lines.chunk_tokens, top_k: study.top_k as u32 };
        let pooled = Split::new(&study.catalog, &study.traffic, shape, cache_bytes, 0).pooled_bytes();
        println!("{}: budget {} B, expert cache {} B, pooled {} B", budget.name, budget.budget_bytes, cache_bytes, pooled);
        let mut fixed: Vec<u64> = FIXED_SIXTEENTHS.iter().map(|s| pooled * s / 16).collect();
        if budget.name == "rtx5090" {
            fixed.push(2 * GIB);
        }
        for &lanes in budget.lanes {
            for &f in &fixed {
                jobs.push((budget, cache_bytes, f, lanes));
            }
        }
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let runs = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..threads() {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some((budget, cache, fixed, lanes)) = jobs.get(i) else { break };
                let r = run(&study, budget, *cache, *fixed, *lanes);
                println!("{}", row(&r));
                runs.lock().unwrap().push(r);
            });
        }
    });
    let mut runs = runs.into_inner().unwrap();
    runs.sort_by_key(|r| (r.budget, r.lanes, r.split.fixed_bytes()));
    println!("\n== the matrix (served levers: rebalancing, lending; one serving life; swaps at 16 rounds, {:?})", SwapRule::STUDY);
    println!("{}", header());
    for r in &runs {
        println!("{}", row(r));
    }
    // The default each budget would take: the largest fixed part whose
    // demand without swaps stays within 2% of the all-LRU cache's.
    println!("\n== the largest fixed part within +2% of the all-LRU demand");
    for budget in budgets() {
        for &lanes in budget.lanes {
            let of: Vec<&Run> = runs.iter().filter(|r| r.budget == budget.name && r.lanes == lanes).collect();
            let all_lru = of.iter().find(|r| r.split.fixed_bytes() == 0).expect("the all-LRU run");
            let base = all_lru.off.demand_per_token();
            let best = of
                .iter()
                .filter(|r| r.off.demand_per_token() <= base * 1.02)
                .max_by_key(|r| r.split.fixed_bytes())
                .expect("the all-LRU run passes");
            println!(
                "{} {} lane(s): fixed {:.2} GiB of {:.2} GiB pooled ({:.1}%), demand {:.2} MB/token against {:.2}",
                budget.name,
                lanes,
                best.split.fixed_bytes() as f64 / GIB as f64,
                best.split.pooled_bytes() as f64 / GIB as f64,
                best.split.fixed_bytes() as f64 / best.split.pooled_bytes() as f64 * 100.0,
                mb(best.off.demand_per_token()),
                mb(base)
            );
        }
    }
}

fn header() -> String {
    "budget   lanes cache GB | fixed GiB  share | off: hit %  demand MB/tok  prefetch | on: hit %  demand MB/tok  prefetch  swaps  write-back MB/tok".to_owned()
}

fn row(r: &Run) -> String {
    format!(
        "{:8} {:5} {:8.2} | {:9.2} {:5.1}% | {:9.3} {:14.3} {:9.3} | {:8.3} {:14.3} {:9.3} {:6} {:17.4}",
        r.budget,
        r.lanes,
        r.cache_bytes as f64 / 1e9,
        r.split.fixed_bytes() as f64 / GIB as f64,
        r.split.fixed_bytes() as f64 / r.split.pooled_bytes() as f64 * 100.0,
        r.off.hit_rate() * 100.0,
        mb(r.off.demand_per_token()),
        mb(r.off.prefetch_per_token()),
        r.on.hit_rate() * 100.0,
        mb(r.on.demand_per_token()),
        mb(r.on.prefetch_per_token()),
        r.on.swaps,
        mb(r.on.write_back_per_token()),
    )
}
