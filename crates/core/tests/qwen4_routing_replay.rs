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
//!   gives it beside the logged loads' lines: the rtx5090 profile's and a
//!   24 GB card's at 1M tokens (device-only, sanity rows), a cache 1 GiB
//!   short of every expert (a card that holds nearly every expert), 16 GB
//!   as #854 logged it to the byte and at its profile's 512K tokens, 12 GB
//!   at 256K tokens with the 16 GB card's reserve and with the headroom
//!   alone, and at 1M;
//! - `qwen4_replay_study`, only under `IGNIS_REPLAY_STUDY=1`, which no
//!   profile sets (it measures, an hour of CPU, and checks nothing the other
//!   tests leave unchecked): per budget, the LRU at the bytes
//!   `vram.expert_lru_bytes` would give it and the fixed part the rest, one
//!   serving life at 1 and 4 lanes and turns of a prompt and a reply at 1
//!   lane, swaps off and on (`IGNIS_REPLAY_THREADS` threads, 2 by default, 3
//!   at most);
//! - `qwen4_fixture`: the reduced trace the CI test replays
//!   (`fixtures/residency_replay/`) is a slice of these traces;
//!   `IGNIS_RECORD_REPLAY_FIXTURE=1` writes it again (the CI test writes its
//!   expected tallies, `expected.json`, under the same variable).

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
    CARD_16GB_BUDGET_BYTES, CARD_RESERVE_BYTES, Levers, PlanLines, Protocol, QWEN4_16GB_PLAN, QWEN4_RTX5090_BUDGET_BYTES,
    QWEN4_RTX5090_PLAN, Split, StepShape, SwapRule, Tally, card_budget_bytes, model, replay,
};
use routing_record::{converter_json, cut, read};
use routing_traces::{Study, load, read_i16};

/// A sequence shorter than this is left out of the cut: a warm-up's or a
/// one-word reply's, which would cut a lane group's life short
/// ([`Protocol::Life`] decodes each group for its shortest chunk).
const MIN_TOKENS: usize = 32;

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

/// What the short budget's cache lacks of every expert: a card that holds
/// nearly every expert. The spec's example, half a gigabyte, plans
/// device-only: today's staging ring (0.61 GB) is more than it saves.
const SHORT_BYTES: u64 = 1 << 30;

/// The headroom a budget keeps below the card's free memory
/// (`ignis_bench::expert_cache::BUDGET_16GB_BYTES`'s 512 MiB): a 12 GB card
/// nothing else holds memory on.
const HEADROOM_BYTES: u64 = 512 << 20;

/// The budget at which the 16 GB load's lines at `max_context` leave the
/// expert cache `short` bytes short of every expert: on the offloaded branch
/// the cache moves byte for byte with the budget, from the 12 GB card's.
fn budget_short_of(catalog: &ExpertCatalog, short: u64, max_context: u32) -> u64 {
    let at = card_budget_bytes(12);
    let plan = QWEN4_16GB_PLAN.plan_at(at, QWEN4_16GB_PLAN.residency(catalog), max_context).expect("the 12 GB plan");
    at + catalog.total_bytes() - short - plan.expert_cache_bytes
}

/// The rtx5090 profile's load and the 16 GB one at their logged shapes; a
/// 24 GB card, the short cache and the 12 GB cards (the 16 GB card's
/// reserve, or the headroom alone) at the 16 GB load's lines, each class at
/// its profile's context (#853: 1M, 512K, 256K) and 12 GB at 1M too.
fn budgets(catalog: &ExpertCatalog) -> Vec<Budget> {
    let card = |name, budget_bytes, max_context| Budget { name, budget_bytes, lines: QWEN4_16GB_PLAN, max_context, rows: 4 };
    vec![
        Budget { name: "rtx5090", budget_bytes: QWEN4_RTX5090_BUDGET_BYTES, lines: QWEN4_RTX5090_PLAN, max_context: 262_144, rows: 8 },
        card("24gb-1m", card_budget_bytes(24), 1 << 20),
        card("short-1g", budget_short_of(catalog, SHORT_BYTES, 1 << 20), 1 << 20),
        card("16gb", CARD_16GB_BUDGET_BYTES, 131_072),
        card("16gb-512k", CARD_16GB_BUDGET_BYTES, 524_288),
        card("12gb-256k-bare", (12 << 30) - HEADROOM_BYTES, 262_144),
        card("12gb-256k", card_budget_bytes(12), 262_144),
        card("12gb-1m", card_budget_bytes(12), 1 << 20),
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
    let mut caches = std::collections::BTreeMap::new();
    for budget in budgets(&catalog) {
        let plan = plan(&budget, &catalog);
        let shape = StepShape { rows: budget.rows, step_tokens: budget.lines.chunk_tokens, top_k };
        let split = Split::new(&catalog, &traffic, shape, plan.expert_cache_bytes, 0);
        println!(
            "{:14} budget {:>14} B, context {:>9}: {:9} KV pool {:>6} pages ({:>14} B), expert cache {:>14} B ({:5.1}% of the experts), pooled {:>14} B",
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
            "rtx5090" | "24gb-1m" => assert_eq!((plan.kv_pool_policy, plan.expert_cache_bytes), (KvPoolPolicy::Resident, 12_130_058_240)),
            "short-1g" => assert_eq!(
                (plan.kv_pool_policy, plan.expert_cache_bytes),
                (KvPoolPolicy::Offloaded, catalog.total_bytes() - SHORT_BYTES)
            ),
            "16gb" => assert_eq!((plan.kv_page_count, plan.expert_cache_bytes), (8_192, 9_034_098_266)),
            // The profile's 512K tokens fit the offloaded pool's default 8,192 pages.
            "16gb-512k" => assert_eq!((plan.kv_page_count, plan.expert_cache_bytes), (8_192, caches["16gb"])),
            _ => assert_eq!(plan.kv_pool_policy, KvPoolPolicy::Offloaded, "{}", budget.name),
        }
        caches.insert(budget.name, plan.expert_cache_bytes);
    }
    // The headroom alone leaves the 12 GB card's cache what the 16 GB card's reserve holds beside it.
    assert_eq!(caches["12gb-256k-bare"] - caches["12gb-256k"], CARD_RESERVE_BYTES - HEADROOM_BYTES);
}

/// How a run feeds the traces: one serving life at 1 and 4 lanes, and turns
/// of a 2,048-token prompt (the loads' chunk) and a 512-token reply (the
/// recording's longest) at 1 lane, whose prompts evict the LRU and leave the
/// fixed part, as served prompts do.
const PROTOCOLS: [(&str, Protocol, usize); 3] = [
    ("life", Protocol::Life, 1),
    ("life", Protocol::Life, 4),
    ("turns", Protocol::Turns { prompt: 2_048, decodes: 512 }, 1),
];

/// The LRU's bytes replayed, in MiB, as `vram.expert_lru_bytes` gives them
/// (#857: the LRU keeps at least these, the fixed part the rest of the class
/// pools); each below a budget's pooled bytes, and all of them (nothing
/// fixed).
const LRU_MIB: [u64; 12] = [10_240, 8_192, 7_168, 6_144, 5_120, 4_096, 3_072, 2_560, 2_048, 1_536, 1_024, 512];

/// Bytes per token within this much of the all-LRU cache's count as the
/// same: the 2 GiB pinned hot set Flash-Next's rtx5090 profile ships cost
/// +1.0-1.6% of demand.
const SAME_WITHIN: f64 = 1.02;

struct Run {
    budget: &'static str,
    protocol: &'static str,
    lanes: usize,
    cache_bytes: u64,
    /// The LRU's bytes asked, none for all of the pools.
    lru_asked: Option<u64>,
    split: Split,
    off: Tally,
    on: Tally,
}

impl Run {
    /// The swaps the study's rule may make at most: its cap at every check.
    fn swap_cap(&self) -> u64 {
        self.on.rounds / u64::from(SwapRule::STUDY.period_rounds) * u64::from(SwapRule::STUDY.per_check)
    }
}

fn mb(bytes: f64) -> f64 {
    bytes / 1e6
}

fn gb(bytes: u64) -> f64 {
    bytes as f64 / 1e9
}

fn row(r: &Run, catalog: &ExpertCatalog) -> String {
    format!(
        "{:14} {:5} {:5} {:6.2} | {:>5} {:6.2} {:5.1}% {:6.2} {:6.2} | {:6} | {:7.3} {:9.3} {:9.3} | {:7.3} {:9.3} {:9.3} {:6} {:5.1}% {:9.4}",
        r.budget,
        r.protocol,
        r.lanes,
        gb(r.cache_bytes),
        r.lru_asked.map_or("all".to_owned(), |b| format!("{}M", b >> 20)),
        gb(r.split.lru_bytes()),
        r.split.lru_bytes() as f64 / r.split.pooled_bytes() as f64 * 100.0,
        gb(r.split.fixed_bytes()),
        gb(r.split.host_pool_bytes(catalog)),
        r.off.decoded,
        r.off.hit_rate() * 100.0,
        mb(r.off.demand_per_token()),
        mb(r.off.prefetch_per_token()),
        r.on.hit_rate() * 100.0,
        mb(r.on.demand_per_token()),
        mb(r.on.prefetch_per_token()),
        r.on.swaps,
        r.on.swaps as f64 / r.swap_cap().max(1) as f64 * 100.0,
        mb(r.on.write_back_per_token()),
    )
}

fn threads() -> usize {
    std::env::var("IGNIS_REPLAY_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(2).clamp(1, 3)
}

#[test]
#[ignore = "machine-local: IGNIS_QWEN4_TRACES, an hour of CPU under IGNIS_REPLAY_STUDY=1"]
fn qwen4_replay_study() {
    if !std::env::var("IGNIS_REPLAY_STUDY").is_ok_and(|v| v == "1") {
        println!("IGNIS_REPLAY_STUDY=1 runs the study");
        return;
    }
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
    // Each budget's splits, a budget whose cache and shape an earlier one's
    // already gives left out, and an LRU whose fixed part another's already
    // is (the walk keeps each class's minimum).
    let mut jobs = Vec::new();
    let mut seen: Vec<(u64, u32, &str)> = Vec::new();
    let mut names = Vec::new();
    for budget in budgets(&study.catalog) {
        let plan = plan(&budget, &study.catalog);
        if let Some((_, _, same)) = seen.iter().find(|(c, r, _)| (*c, *r) == (plan.expert_cache_bytes, budget.rows)) {
            println!("{}: the cache and the shape of {same}, not replayed again", budget.name);
            continue;
        }
        seen.push((plan.expert_cache_bytes, budget.rows, budget.name));
        names.push(budget.name);
        let shape = StepShape { rows: budget.rows, step_tokens: budget.lines.chunk_tokens, top_k: study.top_k as u32 };
        let pooled = Split::new(&study.catalog, &study.traffic, shape, plan.expert_cache_bytes, 0).pooled_bytes();
        // A device-only budget is a sanity row: every expert cached, nothing to fix.
        let asks: Vec<Option<u64>> = if plan.kv_pool_policy == KvPoolPolicy::Resident {
            vec![None]
        } else {
            std::iter::once(None).chain(LRU_MIB.iter().map(|m| m << 20).filter(|&b| b < pooled).map(Some)).collect()
        };
        let mut fixed_seen = Vec::new();
        for lru in asks {
            let split = Split::new(&study.catalog, &study.traffic, shape, plan.expert_cache_bytes, lru.map_or(0, |b| pooled - b));
            if fixed_seen.contains(&split.fixed_bytes()) {
                continue;
            }
            fixed_seen.push(split.fixed_bytes());
            for (name, protocol, lanes) in PROTOCOLS {
                jobs.push((budget.name, name, protocol, lanes, plan.expert_cache_bytes, lru, split.clone()));
            }
        }
    }
    println!("{} runs, each swaps off and on", jobs.len());
    let next = std::sync::atomic::AtomicUsize::new(0);
    let runs = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..threads() {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some((budget, protocol_name, protocol, lanes, cache_bytes, lru_asked, split)) = jobs.get(i) else { break };
                let off = replay(&study, &mut model(&study, split, Levers::SERVED), *lanes, *protocol, None);
                let on = replay(&study, &mut model(&study, split, Levers::SERVED), *lanes, *protocol, Some(SwapRule::STUDY));
                let r = Run {
                    budget: *budget,
                    protocol: *protocol_name,
                    lanes: *lanes,
                    cache_bytes: *cache_bytes,
                    lru_asked: *lru_asked,
                    split: split.clone(),
                    off,
                    on,
                };
                println!("{}", row(&r, &study.catalog));
                runs.lock().unwrap().push(r);
            });
        }
    });
    let mut runs = runs.into_inner().unwrap();
    let protocol_order = |r: &Run| PROTOCOLS.iter().position(|(n, _, l)| (*n, *l) == (r.protocol, r.lanes));
    runs.sort_by_key(|r| (names.iter().position(|n| *n == r.budget), protocol_order(r), std::cmp::Reverse(r.split.lru_bytes())));
    println!("\n== the matrix (served levers: rebalancing, lending; swaps at 16 rounds, {:?})", SwapRule::STUDY);
    println!("{recorded} tokens recorded; a life replays each lane group for its shortest sequence, turns a 2,048-token prompt and 512 tokens decoded at a time");
    println!(
        "budget         proto lanes cache  |   LRU     GB share fixed  host  | decode | off: hit %  dmd MB/t  pref MB/t | on: hit %  dmd MB/t  pref MB/t  swaps   cap  wb MB/t"
    );
    for r in &runs {
        println!("{}", row(r, &study.catalog));
        // With nothing fixed a swap has nothing to demote: the two runs are one.
        if r.split.fixed_bytes() == 0 {
            assert_eq!(r.on, r.off, "{} {} {}: swaps with nothing fixed", r.budget, r.protocol, r.lanes);
        }
    }
    // Demand alone, the step's stall, and every copy to the card, demand and
    // prefetch, whose wait is most of an offloaded step's (#854).
    let measures: [(&str, fn(&Tally) -> f64); 2] = [("demand", Tally::demand_per_token), ("copies", copies_per_token)];
    for (measure, of_tally) in measures {
        println!("\n== the smallest LRU within {:+.0}% of the all-LRU {measure} per token", (SAME_WITHIN - 1.0) * 100.0);
        for name in &names {
            for (protocol, _, lanes) in PROTOCOLS {
                let of: Vec<&Run> = runs.iter().filter(|r| (r.budget, r.protocol, r.lanes) == (*name, protocol, lanes)).collect();
                let Some(all_lru) = of.iter().find(|r| r.split.fixed_bytes() == 0) else { continue };
                let base = of_tally(&all_lru.off);
                let best = of.iter().filter(|r| of_tally(&r.off) <= base * SAME_WITHIN).min_by_key(|r| r.split.lru_bytes()).expect("the all-LRU run");
                println!(
                    "{name:14} {protocol:5} {lanes}: LRU {:>6} ({:.2} GB of {:.2}, fixed {:.2}, host pool {:.2} GB): {measure} {:.3} MB/token, hit {:.3}%; all-LRU {:.3} MB/token, hit {:.3}%",
                    best.lru_asked.map_or("all".to_owned(), |b| format!("{}M", b >> 20)),
                    gb(best.split.lru_bytes()),
                    gb(best.split.pooled_bytes()),
                    gb(best.split.fixed_bytes()),
                    gb(best.split.host_pool_bytes(&study.catalog)),
                    mb(of_tally(&best.off)),
                    best.off.hit_rate() * 100.0,
                    mb(base),
                    all_lru.off.hit_rate() * 100.0
                );
            }
        }
    }
    println!("\n== swaps against the calibration-fixed part (on / off: demand, copies; write-back per token, swaps of the rule's cap)");
    for r in runs.iter().filter(|r| r.split.fixed_bytes() > 0) {
        println!(
            "{:14} {:5} {} LRU {:>6}: demand {:+6.2}% ({:.3} -> {:.3} MB/token), copies {:+6.2}%, write-back {:.4} MB/token, {} swaps, {:.1}% of the cap",
            r.budget,
            r.protocol,
            r.lanes,
            r.lru_asked.map_or("all".to_owned(), |b| format!("{}M", b >> 20)),
            (r.on.demand_per_token() / r.off.demand_per_token() - 1.0) * 100.0,
            mb(r.off.demand_per_token()),
            mb(r.on.demand_per_token()),
            (copies_per_token(&r.on) / copies_per_token(&r.off) - 1.0) * 100.0,
            mb(r.on.write_back_per_token()),
            r.on.swaps,
            r.on.swaps as f64 / r.swap_cap().max(1) as f64 * 100.0
        );
    }
}

/// The bytes copied to the card per decoded token: demand and prefetch.
fn copies_per_token(t: &Tally) -> f64 {
    (t.demand_bytes + t.prefetch_bytes) as f64 / t.decoded as f64
}

// ---- the CI fixture -------------------------------------------------------

/// The fixture's slice: two consecutive layers of the middle of the model,
/// the first tokens of three recorded sequences (the first, the 25th and the
/// 49th the cut kept), the lookahead stored 16 wide (the served width), its
/// last layer's ranking -1, in one domain.
const FIXTURE_LAYERS: std::ops::Range<usize> = 20..22;
const FIXTURE_CHUNKS: [u64; 3] = [0, 24, 48];
const FIXTURE_TOKENS: usize = 96;
const FIXTURE_WIDTH: usize = 16;
const FIXTURE_DOMAIN: &str = "rtx5090";

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/residency_replay")
}

/// The fixture's tree, file by file, as the slice of `root`'s traces gives
/// it.
fn fixture_files(root: &Path, study: &Study) -> Vec<(PathBuf, Vec<u8>)> {
    let text = std::fs::read_to_string(root.join("work/converter.json")).expect("converter.json");
    let json: serde_json::Value = serde_json::from_str(&text).expect("json");
    let slice = |key: &str| -> Vec<serde_json::Value> { json[key]["layers"].as_array().expect(key)[FIXTURE_LAYERS].to_vec() };
    let k_map: Vec<_> = slice("k_map").iter().map(|l| serde_json::json!({"gu": l["gu"], "dn": l["dn"]})).collect();
    let traffic: Vec<_> = slice("expert_traffic").iter().map(|l| serde_json::json!({"counts": l["counts"]})).collect();
    let classes: Vec<_> = json["k_classes"]
        .as_array()
        .expect("k_classes")
        .iter()
        .map(|c| serde_json::json!({"class": c["class"], "record_bytes": c["record_bytes"]}))
        .collect();
    let converter = serde_json::json!({
        "k_map": {"layers": k_map},
        "k_classes": classes,
        "expert_traffic": {"layers": traffic},
    });
    let mut files = vec![(PathBuf::from("work/converter.json"), format!("{converter}\n").into_bytes())];
    let layers = FIXTURE_LAYERS.len();
    let mut experts = Vec::new();
    let mut lookahead = Vec::new();
    for id in FIXTURE_CHUNKS {
        let chunk = study.chunks.iter().find(|c| c.id == id).expect("a fixture chunk");
        assert!(chunk.tokens >= FIXTURE_TOKENS, "chunk {id}: {} tokens", chunk.tokens);
        for t in 0..FIXTURE_TOKENS {
            for (i, layer) in FIXTURE_LAYERS.enumerate() {
                experts.extend(chunk.selected(t, layer).iter().map(|&e| e as i16));
                let row = chunk.lookahead(t, layer, FIXTURE_WIDTH);
                assert_eq!(row.len(), FIXTURE_WIDTH, "a ranking below the model's last layer is whole");
                if i + 1 < layers {
                    lookahead.extend(row.iter().map(|&e| e as i16));
                } else {
                    lookahead.extend(std::iter::repeat_n(-1i16, FIXTURE_WIDTH));
                }
            }
        }
    }
    let bytes = |v: &[i16]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let dir = PathBuf::from("traces").join(FIXTURE_DOMAIN);
    let valid = [FIXTURE_TOKENS; FIXTURE_CHUNKS.len()];
    let manifest = serde_json::json!({
        "tokens": FIXTURE_CHUNKS.len() * FIXTURE_TOKENS,
        "layers": layers,
        "set": "test",
        "chunks": FIXTURE_CHUNKS,
        "valid": valid,
    });
    files.push((dir.join("manifest.json"), format!("{manifest}\n").into_bytes()));
    files.push((dir.join("experts.i16"), bytes(&experts)));
    files.push((dir.join("lookahead.i16"), bytes(&lookahead)));
    files
}

#[test]
#[ignore = "machine-local: IGNIS_QWEN4_TRACES"]
fn qwen4_fixture() {
    let root = traces_root();
    if !(root.join("work/converter.json").is_file() && root.join("traces").is_dir()) {
        ignis_core::gpu_profile::skip_or_fail(&format!("{} holds no cut recording (work/converter.json and traces/)", root.display()));
        return;
    }
    let study = load(&root);
    let files = fixture_files(&root, &study);
    let dir = fixture_dir();
    let record = std::env::var("IGNIS_RECORD_REPLAY_FIXTURE").is_ok_and(|v| v == "1");
    if record {
        // The fixture's own tree, in the repository: a domain of another slice goes.
        let _ = std::fs::remove_dir_all(dir.join("traces"));
    }
    for (path, bytes) in &files {
        let at = dir.join(path);
        if record {
            std::fs::create_dir_all(at.parent().unwrap()).unwrap();
            std::fs::write(&at, bytes).unwrap();
        } else {
            assert_eq!(&std::fs::read(&at).unwrap_or_default(), bytes, "{}: IGNIS_RECORD_REPLAY_FIXTURE=1 writes it again", at.display());
        }
    }
    let domains: Vec<String> =
        std::fs::read_dir(dir.join("traces")).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
    assert_eq!(domains, [FIXTURE_DOMAIN], "the fixture's traces are this slice's alone");
    let fixture = load(&dir);
    let total: usize = files.iter().map(|(_, b)| b.len()).sum();
    println!("fixture: {} trace files, {total} bytes", files.len());
    // The slice is the traces': its first chunk's first token, layer 0 of
    // the slice, is the full trace's at the slice's first layer.
    let first = study.chunks.iter().find(|c| c.id == FIXTURE_CHUNKS[0]).unwrap();
    assert_eq!(fixture.chunks[0].selected(0, 0), first.selected(0, FIXTURE_LAYERS.start));
    let experts = read_i16(&dir.join("traces").join(FIXTURE_DOMAIN).join("experts.i16"));
    assert_eq!(experts.len(), FIXTURE_CHUNKS.len() * FIXTURE_TOKENS * FIXTURE_LAYERS.len() * study.top_k);
}
