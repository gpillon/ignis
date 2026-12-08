//! Qwen4-35B-A3B's expert cache split replayed on its own decode routing
//! (GitHub #855, spec #853): the routing `IGNIS_ROUTING_TRACE` recorded while
//! a bench served the model (`support/routing_record.rs`), cut into the
//! converter's trace layout, and the split replay of
//! `support/residency_replay.rs` over it at each budget.
//!
//! `#[ignore]` and machine-local, which CI cannot have: it reads the
//! artifact (`IGNIS_QWEN4_DIR`, 26.6 GB) and the recordings the owner's card
//! made, under `IGNIS_QWEN4_TRACES` (`records/*.rtr` in; `work/converter.json`
//! and `traces/` out). The tree is written only under
//! `IGNIS_RECORD_QWEN4_TRACES=1`, which deletes nothing; without it each
//! test checks what is there.
//! - `qwen4_converter_json`: the artifact's catalog (its classes' record
//!   bytes off the bound index, the sidecar's K map and record bytes held to
//!   it) and the calibration traffic a load splits its cache by, the
//!   sidecar's `expert_traffic` (the `.ninfer` records none of its own), as
//!   `work/converter.json`;
//! - `qwen4_cut_records`: every `records/*.rtr` cut into `traces/<file
//!   stem>/`, a chunk a sequence of [`MIN_TOKENS`] tokens or more;
//! - `qwen4_budgets`: the expert cache at each budget, as the plan code
//!   gives it beside the logged loads' lines: the rtx5090 profile's
//!   (device-only, a sanity row), 16 GB as #854 logged it to the byte, 12
//!   and 24 GB at 256K and 1M tokens of context;
//! - `qwen4_replay_study`: per budget, lanes 1 and 4, fixed parts from none
//!   to three quarters of the pooled bytes, swaps off and on, the tokens
//!   replayed against those recorded (`IGNIS_REPLAY_THREADS` threads, 2 by
//!   default, 3 at most).

#[path = "support/routing_traces.rs"]
mod routing_traces;

#[path = "support/residency_replay.rs"]
mod residency_replay;

#[path = "support/routing_record.rs"]
mod routing_record;

use std::path::{Path, PathBuf};

use ignis_artifact::flash_next::{self, FlashNextGeometry};
use ignis_artifact::packer::{QWEN4_35B_A3B_ARTIFACT_FILE_NAME, sidecar_path};
use ignis_artifact::{Reader, machine_path};
use ignis_core::compute::ModelFamily;
use ignis_core::residency::{ExpertCatalog, ExpertTraffic, KBits, KClass, Projection, ProjectionId};
use ignis_core::{KvPoolPolicy, VramPlan};
use residency_replay::{
    CARD_16GB_BUDGET_BYTES, Levers, PlanLines, Protocol, QWEN4_16GB_PLAN, QWEN4_RTX5090_BUDGET_BYTES, QWEN4_RTX5090_PLAN,
    Split, StepShape, SwapRule, Tally, card_budget_bytes, model, replay,
};
use routing_record::{converter_json, cut, read};
use routing_traces::{Study, load};

/// A sequence shorter than this is left out of the cut: a warm-up's or a
/// one-word reply's, which would cut a lane group's life short
/// ([`Protocol::Life`] decodes each group for its shortest chunk).
const MIN_TOKENS: usize = 32;

const GIB: u64 = 1 << 30;

fn recording() -> bool {
    std::env::var("IGNIS_RECORD_QWEN4_TRACES").is_ok_and(|v| v == "1")
}

fn traces_root() -> PathBuf {
    machine_path("IGNIS_QWEN4_TRACES")
}

/// The trellis artifact, or none (skipped, or failed under the GPU profile:
/// ADR 0006).
fn artifact() -> Option<PathBuf> {
    let path = machine_path("IGNIS_QWEN4_DIR").join(QWEN4_35B_A3B_ARTIFACT_FILE_NAME);
    if !path.is_file() {
        ignis_core::gpu_profile::skip_or_fail(&format!("IGNIS_QWEN4_DIR holds no {QWEN4_35B_A3B_ARTIFACT_FILE_NAME}"));
        return None;
    }
    Some(path)
}

fn sidecar(path: &Path) -> serde_json::Value {
    let text = std::fs::read_to_string(sidecar_path(path)).unwrap_or_else(|e| panic!("{}'s sidecar: {e}", path.display()));
    serde_json::from_str(&text).expect("the sidecar's json")
}

/// The artifact's catalog as a load binds it, its router's top-k, and the
/// calibration counts a load splits its cache by: the sidecar's
/// `expert_traffic`, read by the keys `ignis_core::flash_next::sidecar_traffic`
/// reads (`cuda`-gated, as the module is).
fn catalog_and_traffic(path: &Path) -> (ExpertCatalog, u32, Vec<u64>) {
    let reader = Reader::open(path).unwrap_or_else(|e| panic!("{}: {e:?}", path.display()));
    let geometry = FlashNextGeometry::of(&reader).expect("the geometry");
    let family = ModelFamily::of_flash_next_program(&reader.identity().model_id).expect("a Flash-Next program model");
    let plan = flash_next::bind_as(&reader, family.model_id(), &geometry).expect("the bind");
    let catalog = ignis_core::residency::load::catalog(&plan.experts).expect("the catalog");
    let counts: Vec<u64> = sidecar(path)["expert_traffic"]["layers"]
        .as_array()
        .expect("the sidecar records the calibration traffic (expert_traffic)")
        .iter()
        .flat_map(|layer| layer["counts"].as_array().expect("counts").iter().map(|c| c.as_u64().expect("a count")))
        .collect();
    (catalog, geometry.experts_per_token as u32, counts)
}

#[test]
#[ignore = "machine-local: IGNIS_QWEN4_DIR and IGNIS_QWEN4_TRACES"]
fn qwen4_converter_json() {
    let Some(path) = artifact() else { return };
    let (catalog, top_k, counts) = catalog_and_traffic(&path);
    let entries = usize::from(catalog.layers()) * usize::from(catalog.experts());
    // A load splits by the sidecar's traffic when it covers every (layer, expert), else uniformly
    // (ignis_core::flash_next::expert_traffic): this one's is the one it splits by.
    assert_eq!(counts.len(), entries, "the sidecar's traffic covers every (layer, expert)");
    assert!(ExpertTraffic::new(&catalog, counts.clone()).is_ok());
    // The sidecar's K map and record bytes are the bound index's.
    let sidecar = sidecar(&path);
    for (l, layer) in sidecar["k_map"]["layers"].as_array().expect("k_map").iter().enumerate() {
        for (e, (gu, dn)) in layer["gu"].as_array().unwrap().iter().zip(layer["dn"].as_array().unwrap()).enumerate() {
            for (projection, k2) in [(Projection::GateUp, gu), (Projection::Down, dn)] {
                let class = catalog.class_of(ProjectionId::new(l as u16, e as u16, projection));
                assert_eq!(class.k().map(KBits::half_bits), k2.as_u64().map(|k| k as u32), "layer {l} expert {e}");
            }
        }
    }
    for class in sidecar["k_classes"].as_array().expect("k_classes") {
        let k2 = class["k2"].as_u64().unwrap() as u32;
        let projection = if class["class"].as_str().unwrap().starts_with("gu") { Projection::GateUp } else { Projection::Down };
        let class_of = KClass::new(projection, KBits::from_half_bits(k2).unwrap());
        assert_eq!(catalog.slot_bytes(class_of), class["record_bytes"].as_u64().unwrap(), "{}", class["class"]);
    }
    // Whether the .ignis model beside it records traffic of its own (GitHub #809).
    let ignis = path.with_file_name("qwen4_35b_a3b.ignis");
    if ignis.is_file() {
        let recorded = ignis_artifact::ignis::expert_traffic(&Reader::open(&ignis).unwrap()).unwrap();
        println!(
            "{}: {}",
            ignis.display(),
            recorded.map_or("records no expert traffic".to_owned(), |(shape, c)| format!(
                "records expert traffic {shape:?}, {} the sidecar's",
                if c == counts { "equal to" } else { "other than" }
            ))
        );
    }
    let total: u64 = counts.iter().sum();
    println!(
        "catalog {} B over {} layers x {} experts, top {top_k}; calibration traffic {total} selections from the sidecar",
        catalog.total_bytes(),
        catalog.layers(),
        catalog.experts()
    );
    let json = format!("{}\n", serde_json::to_string_pretty(&converter_json(&catalog, &counts)).unwrap());
    let out = traces_root().join("work/converter.json");
    if recording() {
        // And records/, which the recorder writes into and must find there.
        std::fs::create_dir_all(traces_root().join("records")).unwrap();
        std::fs::create_dir_all(out.parent().unwrap()).unwrap();
        std::fs::write(&out, json).unwrap();
        println!("wrote {} (and {})", out.display(), traces_root().join("records").display());
    } else if out.is_file() {
        assert_eq!(std::fs::read_to_string(&out).unwrap(), json, "{} is not the artifact's", out.display());
    } else {
        ignis_core::gpu_profile::skip_or_fail(&format!("no {}: IGNIS_RECORD_QWEN4_TRACES=1 writes it", out.display()));
    }
}

#[test]
#[ignore = "machine-local: IGNIS_QWEN4_TRACES"]
fn qwen4_cut_records() {
    let root = traces_root();
    let mut files: Vec<PathBuf> = std::fs::read_dir(root.join("records"))
        .map(|dir| dir.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|x| x == "rtr")).collect())
        .unwrap_or_default();
    if files.is_empty() {
        ignis_core::gpu_profile::skip_or_fail(&format!("{} holds no recording (records/*.rtr)", root.display()));
        return;
    }
    files.sort();
    let mut recordings = Vec::new();
    for file in &files {
        let recording = read(file).unwrap_or_else(|e| panic!("{e}"));
        println!(
            "{}: {} rows over {} rounds, {} sequences, {} bytes of a partial row dropped",
            file.display(),
            recording.rows.len(),
            recording.rounds(),
            recording.sequences().unwrap().len(),
            recording.dropped_bytes
        );
        recordings.push((file.file_stem().unwrap().to_string_lossy().into_owned(), recording));
    }
    let target = if recording() { root.clone() } else { std::env::temp_dir().join(format!("ignis-qwen4-cut-{}", std::process::id())) };
    let traces = target.join("traces");
    // The cut never deletes: a tree already there is moved away by hand.
    assert!(!(recording() && traces.exists()), "{} exists: move it away to cut again", traces.display());
    let written = cut(&recordings, &target, "test", MIN_TOKENS).unwrap();
    println!(
        "cut into {}: {} chunks, {} tokens; {} sequences under {MIN_TOKENS} tokens left out",
        traces.display(),
        written.chunks,
        written.tokens,
        written.short
    );
    assert!(written.chunks > 0, "no sequence of {MIN_TOKENS} tokens or more");
    if !recording() {
        // The tree there is this cut's.
        for entry in std::fs::read_dir(&traces).unwrap() {
            let dir = entry.unwrap().path();
            for name in ["manifest.json", "experts.i16", "lookahead.i16"] {
                let there = root.join("traces").join(dir.file_name().unwrap()).join(name);
                assert_eq!(std::fs::read(&there).ok(), Some(std::fs::read(dir.join(name)).unwrap()), "{}", there.display());
            }
        }
        let _ = std::fs::remove_dir_all(&target);
    }
}

/// A budget of the study: its plan lines, the context it plans at, the
/// rows of its widest decode step (no speculation: one a lane), the lanes
/// replayed.
#[derive(Debug, Clone, Copy)]
struct Budget {
    name: &'static str,
    budget_bytes: u64,
    lines: PlanLines,
    max_context: u32,
    rows: u32,
}

/// The rtx5090 profile's load and the 16 GB one at their logged shapes, 12
/// and 24 GB cards (the 16 GB card's reserve) at the 16 GB load's lines,
/// 256K and 1M tokens of context.
fn budgets() -> Vec<Budget> {
    let card = |name, gib, max_context| Budget { name, budget_bytes: card_budget_bytes(gib), lines: QWEN4_16GB_PLAN, max_context, rows: 4 };
    vec![
        Budget { name: "rtx5090", budget_bytes: QWEN4_RTX5090_BUDGET_BYTES, lines: QWEN4_RTX5090_PLAN, max_context: 262_144, rows: 8 },
        card("24gb-256k", 24, 262_144),
        card("24gb-1m", 24, 1 << 20),
        Budget { name: "16gb", budget_bytes: CARD_16GB_BUDGET_BYTES, lines: QWEN4_16GB_PLAN, max_context: 131_072, rows: 4 },
        card("12gb-256k", 12, 262_144),
        card("12gb-1m", 12, 1 << 20),
    ]
}

fn plan(budget: &Budget, catalog: &ExpertCatalog) -> VramPlan {
    let residency = budget.lines.residency(catalog);
    budget.lines.plan_at(budget.budget_bytes, residency, budget.max_context).unwrap_or_else(|e| panic!("{}: {e}", budget.name))
}

#[test]
#[ignore = "machine-local: IGNIS_QWEN4_DIR"]
fn qwen4_budgets() {
    let Some(path) = artifact() else { return };
    let (catalog, top_k, counts) = catalog_and_traffic(&path);
    let traffic = ExpertTraffic::new(&catalog, counts).unwrap();
    let residency = QWEN4_16GB_PLAN.residency(&catalog);
    // The 16 GB load's residency lines and the rtx5090 one's cache, as logged.
    assert_eq!((residency.staging_ring_bytes, residency.table_bytes), (606_601_216, 1_159_168));
    assert_eq!(residency.expert_pool_bytes, 12_130_058_240);
    for budget in budgets() {
        let plan = plan(&budget, &catalog);
        let shape = StepShape { rows: budget.rows, step_tokens: budget.lines.chunk_tokens, top_k };
        let split = Split::new(&catalog, &traffic, shape, plan.expert_cache_bytes, 0);
        println!(
            "{:10} budget {:>14} B, context {:>9}: {:9} KV pool {:>6} pages ({:>14} B), expert cache {:>14} B ({:5.1}% of the experts), pooled {:>14} B",
            budget.name,
            budget.budget_bytes,
            budget.max_context,
            plan.kv_pool_policy.as_str(),
            plan.kv_page_count,
            plan.kv_pool_bytes,
            plan.expert_cache_bytes,
            plan.expert_cache_bytes as f64 / catalog.total_bytes() as f64 * 100.0,
            split.pooled_bytes()
        );
        match budget.name {
            "rtx5090" => assert_eq!((plan.kv_pool_policy, plan.expert_cache_bytes), (KvPoolPolicy::Resident, 12_130_058_240)),
            "16gb" => assert_eq!((plan.kv_page_count, plan.expert_cache_bytes), (8_192, 9_034_098_266)),
            _ => {}
        }
    }
}

struct Run {
    budget: &'static str,
    lanes: usize,
    cache_bytes: u64,
    split: Split,
    off: Tally,
    on: Tally,
}

fn run(study: &Study, budget: &Budget, cache_bytes: u64, fixed_bytes: u64, lanes: usize) -> Run {
    let shape = StepShape { rows: budget.rows, step_tokens: budget.lines.chunk_tokens, top_k: study.top_k as u32 };
    let split = Split::new(&study.catalog, &study.traffic, shape, cache_bytes, fixed_bytes);
    let off = replay(study, &mut model(study, &split, Levers::SERVED), lanes, Protocol::Life, None);
    let on = replay(study, &mut model(study, &split, Levers::SERVED), lanes, Protocol::Life, Some(SwapRule::STUDY));
    Run { budget: budget.name, lanes, cache_bytes, split, off, on }
}

fn mb(bytes: f64) -> f64 {
    bytes / 1e6
}

fn row(r: &Run) -> String {
    format!(
        "{:10} {:5} {:8.2} | {:9.2} {:5.1}% | {:7} | {:9.3} {:14.3} {:9.3} | {:8.3} {:14.3} {:9.3} {:6} {:17.4}",
        r.budget,
        r.lanes,
        r.cache_bytes as f64 / 1e9,
        r.split.fixed_bytes() as f64 / GIB as f64,
        r.split.fixed_bytes() as f64 / r.split.pooled_bytes() as f64 * 100.0,
        r.off.decoded,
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

/// The fixed parts replayed, in sixteenths of the pooled bytes.
const FIXED_SIXTEENTHS: [u64; 8] = [0, 1, 2, 3, 4, 6, 8, 12];

fn threads() -> usize {
    std::env::var("IGNIS_REPLAY_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(2).clamp(1, 3)
}

#[test]
#[ignore = "machine-local: IGNIS_QWEN4_DIR and IGNIS_QWEN4_TRACES, CPU minutes per budget"]
fn qwen4_replay_study() {
    let root = traces_root();
    if !(root.join("work/converter.json").is_file() && root.join("traces").is_dir()) {
        ignis_core::gpu_profile::skip_or_fail(&format!("{} holds no cut recording (work/converter.json and traces/)", root.display()));
        return;
    }
    let study = load(&root);
    let recorded: usize = study.chunks.iter().map(|c| c.tokens).sum();
    println!(
        "traces: {} ({} sequences, {recorded} tokens, top {} and a lookahead of {}), catalog {} B over {} layers x {} experts",
        root.display(),
        study.chunks.len(),
        study.top_k,
        study.lookahead,
        study.catalog.total_bytes(),
        study.catalog.layers(),
        study.catalog.experts()
    );
    let mut jobs = Vec::new();
    for budget in budgets() {
        let plan = plan(&budget, &study.catalog);
        let shape = StepShape { rows: budget.rows, step_tokens: budget.lines.chunk_tokens, top_k: study.top_k as u32 };
        let pooled = Split::new(&study.catalog, &study.traffic, shape, plan.expert_cache_bytes, 0).pooled_bytes();
        // A device-only budget is a sanity row: every expert cached, nothing to fix.
        let sixteenths: &[u64] = if plan.kv_pool_policy == KvPoolPolicy::Resident { &[0] } else { &FIXED_SIXTEENTHS };
        for lanes in [1, 4] {
            for s in sixteenths {
                jobs.push((budget, plan.expert_cache_bytes, pooled * s / 16, lanes));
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
    let order: Vec<&str> = budgets().iter().map(|b| b.name).collect();
    runs.sort_by_key(|r| (order.iter().position(|n| *n == r.budget), r.lanes, r.split.fixed_bytes()));
    println!("\n== the matrix (served levers: rebalancing, lending; one serving life; swaps at 16 rounds, {:?})", SwapRule::STUDY);
    println!("{recorded} tokens recorded; a run replays each lane group for its shortest sequence (the decoded column)");
    println!("budget     lanes cache GB | fixed GiB  share | decoded | off: hit %  demand MB/tok  prefetch | on: hit %  demand MB/tok  prefetch  swaps  write-back MB/tok");
    for r in &runs {
        println!("{}", row(r));
    }
    println!("\n== the largest fixed part within +2% of the all-LRU demand");
    for name in order {
        for lanes in [1, 4] {
            let of: Vec<&Run> = runs.iter().filter(|r| r.budget == name && r.lanes == lanes).collect();
            let Some(all_lru) = of.iter().find(|r| r.split.fixed_bytes() == 0) else { continue };
            let base = all_lru.off.demand_per_token();
            let best = of.iter().filter(|r| r.off.demand_per_token() <= base * 1.02).max_by_key(|r| r.split.fixed_bytes()).expect("the all-LRU run");
            println!(
                "{name} {lanes} lane(s): fixed {:.2} GiB of {:.2} GiB pooled ({:.1}%), demand {:.2} MB/token against {:.2}",
                best.split.fixed_bytes() as f64 / GIB as f64,
                best.split.pooled_bytes() as f64 / GIB as f64,
                best.split.fixed_bytes() as f64 / best.split.pooled_bytes() as f64 * 100.0,
                mb(best.off.demand_per_token()),
                mb(base)
            );
        }
    }
}
