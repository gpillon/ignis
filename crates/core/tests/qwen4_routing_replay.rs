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
//! - `qwen4_swap_variants`, under `IGNIS_REPLAY_STUDY=1` as the study: the
//!   swap rule's variants and the fixed part ranked by the recording's own
//!   decode traffic, against the all-LRU cache at the 16 GB, 12 GB at 256K
//!   and 1 GiB short budgets (#855's follow-up; `IGNIS_REPLAY_RANKS`,
//!   `IGNIS_REPLAY_RULES` and `IGNIS_REPLAY_BUDGETS` pick its part);
//! - `qwen4_fixture`: the reduced trace the CI test replays
//!   (`fixtures/residency_replay/`) is a slice of these traces;
//!   `IGNIS_RECORD_REPLAY_FIXTURE=1` writes it again (the CI test writes its
//!   expected tallies, `expected.json`, under `IGNIS_RECORD_REPLAY_EXPECTED=1`,
//!   a run of its own once the slice is written).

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
use ignis_core::residency::{ExpertCatalog, ExpertTraffic, KBits, KClass, Projection, ProjectionId, pin_hot_experts};
use ignis_core::{KvPoolPolicy, VramPlan};
use residency_replay::{
    CARD_16GB_BUDGET_BYTES, CARD_RESERVE_BYTES, Levers, PlanLines, Protocol, QWEN4_16GB_PLAN, QWEN4_RTX5090_BUDGET_BYTES,
    QWEN4_RTX5090_PLAN, Reloads, Split, StepShape, SwapRule, Swapper, Tally, card_budget_bytes, model, replay, replay_with,
    reversed_within,
};
use routing_record::{converter_json, cut, read};
use routing_traces::{Chunk, Study, load, read_i16};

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
    let Some(study) = study_traces() else { return };
    let budgets = budgets(&study.catalog);
    replay_matrix(&study, budgets, true);
}

/// GitHub #864: the study on the NVFP4 file's records, the routing the
/// trellis file's loads recorded (the two files differ in their routed
/// experts alone, so the router and the calibration traffic are one),
/// swaps off (#859 parked them): per budget, the LRU at the bytes
/// `vram.expert_lru_bytes` would give it, at the class budgets an NVFP4
/// load offloads at, a cache 1 GiB short (a 32 GB card whose desktop takes
/// a little), 24 GB at 1M, 16 GB at 512K and 12 GB at 256K, the 16 GB
/// load's lines, and the rtx5090 profile's load at 1M.
#[test]
#[ignore = "machine-local: IGNIS_QWEN4_TRACES, CPU under IGNIS_REPLAY_STUDY=1"]
fn qwen4_nvfp4_replay_study() {
    let Some(mut study) = study_traces() else { return };
    study.catalog = nvfp4_catalog(&study.catalog);
    let budgets = nvfp4_budgets(&study.catalog);
    replay_matrix(&study, budgets, false);
}

/// Qwen4-35B-A3B's NVFP4 catalog at `trellis`'s layers and experts: every
/// projection an NVFP4 record of its kind's bytes (1,179,904 gate/up,
/// 590,080 down), the classes no projection uses sized as a load sizes them
/// (`ignis_core::residency::load::catalog`).
fn nvfp4_catalog(trellis: &ExpertCatalog) -> ExpertCatalog {
    use flash_next::{ExpertFormat, Projection as ArtifactProjection, nvfp4};
    let geometry = FlashNextGeometry::qwen4_35b_a3b();
    let mut slot_bytes: [u64; KClass::COUNT] = std::array::from_fn(|i| 16 * (i as u64 + 1));
    for (projection, of) in [(Projection::GateUp, ArtifactProjection::GateUp), (Projection::Down, ArtifactProjection::Down)] {
        slot_bytes[KClass::of(projection, ExpertFormat::Nvfp4).index()] = nvfp4::record_bytes(&geometry, of).expect("a record's bytes");
    }
    let projections = usize::from(trellis.layers()) * usize::from(trellis.experts());
    let map = vec![(ExpertFormat::Nvfp4, ExpertFormat::Nvfp4); projections];
    let catalog = ExpertCatalog::with_formats(trellis.layers(), trellis.experts(), map, slot_bytes).expect("the NVFP4 catalog");
    assert_eq!(catalog.total_bytes(), 18_124_636_160, "the NVFP4 file's experts");
    catalog
}

/// The budgets an NVFP4 load offloads at ([`qwen4_nvfp4_replay_study`]'s).
fn nvfp4_budgets(catalog: &ExpertCatalog) -> Vec<Budget> {
    let card = |name, budget_bytes, max_context| Budget { name, budget_bytes, lines: QWEN4_16GB_PLAN, max_context, rows: 4 };
    vec![
        Budget { name: "rtx5090-1m", budget_bytes: QWEN4_RTX5090_BUDGET_BYTES, lines: QWEN4_RTX5090_PLAN, max_context: 1 << 20, rows: 8 },
        card("short-1g", budget_short_of(catalog, SHORT_BYTES, 1 << 20), 1 << 20),
        card("24gb-1m", card_budget_bytes(24), 1 << 20),
        card("16gb-512k", CARD_16GB_BUDGET_BYTES, 524_288),
        card("12gb-256k", card_budget_bytes(12), 262_144),
    ]
}

/// The cut traces under `IGNIS_REPLAY_STUDY=1`, or none: without it, or
/// without a cut recording (skipped, or failed under the GPU profile).
fn study_traces() -> Option<Study> {
    if !std::env::var("IGNIS_REPLAY_STUDY").is_ok_and(|v| v == "1") {
        println!("IGNIS_REPLAY_STUDY=1 runs the study");
        return None;
    }
    let root = traces_root();
    if !(root.join("work/converter.json").is_file() && root.join("traces").is_dir()) {
        ignis_core::gpu_profile::skip_or_fail(&format!("{} holds no cut recording (work/converter.json and traces/)", root.display()));
        return None;
    }
    let study = load(&root);
    println!(
        "traces: {} ({} sequences, {} tokens, top {} and a lookahead of {})",
        root.display(),
        study.chunks.len(),
        study.chunks.iter().map(|c| c.tokens).sum::<usize>(),
        study.top_k,
        study.lookahead,
    );
    Some(study)
}

/// The study's matrix over `budgets`: per budget every LRU size replayed
/// under each protocol, swaps off and, where `swaps`, on.
fn replay_matrix(study: &Study, budgets: Vec<Budget>, swaps: bool) {
    let recorded: usize = study.chunks.iter().map(|c| c.tokens).sum();
    println!(
        "catalog {} B over {} layers x {} experts",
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
    for budget in budgets {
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
    println!("{} runs, each swaps off{}", jobs.len(), if swaps { " and on" } else { " (on: the same run)" });
    let next = std::sync::atomic::AtomicUsize::new(0);
    let runs = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..threads() {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some((budget, protocol_name, protocol, lanes, cache_bytes, lru_asked, split)) = jobs.get(i) else { break };
                let off = replay(study, &mut model(study, split, Levers::SERVED), *lanes, *protocol, None);
                let on = if swaps {
                    replay(study, &mut model(study, split, Levers::SERVED), *lanes, *protocol, Some(SwapRule::STUDY))
                } else {
                    off
                };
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
    if !swaps {
        return;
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

// ---- the swap rule's variants and the decode-ranked fixed part -----------

/// The rules `qwen4_swap_variants` replays unless `IGNIS_REPLAY_RULES` names
/// others: today's (the study's, `SwapRule::STUDY`) and each with one factor
/// changed. A rule is `today` or comma-separated changes to it:
/// `reloads=copies|used|misses` (every copy, the copies a selection used, the
/// demand misses alone), `margin=<k>`, `period=<rounds>` (the counts still
/// halving every 1,024 rounds) and `per=<swaps a check>`; rules are separated
/// by `;`, and `off` replays swaps off alone. Swaps off is replayed beside
/// every rule; the decode-in rank replays it alone.
const VARIANT_RULES: &str = "today;reloads=used;reloads=misses;margin=1.5;margin=2;margin=4;period=64;per=1";

/// The budgets the variants replay unless `IGNIS_REPLAY_BUDGETS` names
/// others: those whose split the finding decided.
const VARIANT_BUDGETS: &str = "16gb,12gb-256k,short-1g";

/// The fixed parts asked, in bytes; a budget's pools keep each class's LRU
/// minimum, so a part they cannot nearly reach is left out.
const VARIANT_FIXED: [u64; 4] = [500_000_000, 1_000_000_000, 2_000_000_000, 4_000_000_000];

/// The LRU the finding chose where a fixed part is nearly free: 4 GiB of the
/// cache 1 GiB short, the rest fixed.
const VARIANT_DEFAULT_LRU: (&str, u64) = ("short-1g", 4 << 30);

/// The windows, in decode rounds, within which a swap undone counts as
/// ping-pong: 4 of today's checks, and the counts' half-life.
const REVERSAL_WINDOWS: [u64; 2] = [64, 1_024];

fn rule_of(spec: &str) -> SwapRule {
    let mut rule = SwapRule::STUDY;
    for change in spec.split(',').map(str::trim).filter(|c| !c.is_empty() && *c != "today") {
        let (key, value) = change.split_once('=').unwrap_or_else(|| panic!("{change}: a rule's change is key=value"));
        match key {
            "reloads" => {
                rule.reloads = match value {
                    "copies" => Reloads::Copies,
                    "used" => Reloads::UsedCopies,
                    "misses" => Reloads::Misses,
                    _ => panic!("reloads={value}: copies, used or misses"),
                }
            }
            "margin" => rule.margin = value.parse().expect("margin=<k>"),
            "period" => {
                rule.period_rounds = value.parse().expect("period=<rounds>");
                rule.half_life_checks = 1_024.0 / f64::from(rule.period_rounds);
            }
            "per" => rule.per_check = value.parse().expect("per=<swaps a check>"),
            _ => panic!("{key}: reloads, margin, period or per"),
        }
    }
    rule
}

/// Where the fixed part's order comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Rank {
    /// The sidecar's calibration traffic, as a load takes it.
    Calibration,
    /// The recording's decode selections over the half of its sequences the
    /// run does not replay: nothing is fixed on the tokens it is scored on.
    DecodeOut,
    /// The recording's decode selections over the tokens the run replays:
    /// an upper bound, not a ranking a load could have.
    DecodeIn,
}

impl Rank {
    fn of(name: &str) -> Self {
        match name {
            "calibration" => Self::Calibration,
            "decode-out" => Self::DecodeOut,
            "decode-in" => Self::DecodeIn,
            _ => panic!("{name}: calibration, decode-out or decode-in"),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Calibration => "calibration",
            Self::DecodeOut => "decode-out",
            Self::DecodeIn => "decode-in",
        }
    }
}

/// The selections of `study`'s decoded tokens per (layer, expert), as a
/// traffic to rank a fixed part by.
fn decode_traffic(study: &Study) -> ExpertTraffic {
    let experts = usize::from(study.catalog.experts());
    let mut counts = vec![0u64; usize::from(study.catalog.layers()) * experts];
    for chunk in &study.chunks {
        for t in 0..chunk.tokens {
            for layer in 0..chunk.layers {
                for e in chunk.selected(t, layer) {
                    counts[layer * experts + usize::from(e)] += 1;
                }
            }
        }
    }
    ExpertTraffic::new(&study.catalog, counts).expect("the decode traffic covers the catalog")
}

/// The recording's first half of its sequences in recorded order, or its
/// second: the halves the decode-ranked fixed part is ranked on and scored
/// on in turn. Recorded order, not every other sequence: every other
/// sequence ranks the rest about as well as they rank themselves (48.0% of
/// the selections in 2 GB against 49.1%), the halves in order do not
/// (35.1-45.4% against 43.9-58.8%).
fn half(study: &Study, which: usize) -> Study {
    let n = study.chunks.len();
    let range = if which == 0 { 0..n / 2 } else { n / 2..n };
    let chunks = study.chunks[range]
        .iter()
        .map(|c| Chunk {
            id: c.id,
            domain: c.domain.clone(),
            layers: c.layers,
            top_k: c.top_k,
            width: c.width,
            experts: c.experts.clone(),
            lookahead: c.lookahead.clone(),
            tokens: c.tokens,
        })
        .collect();
    Study { catalog: study.catalog.clone(), traffic: study.traffic.clone(), top_k: study.top_k, lookahead: study.lookahead, chunks }
}

/// `base`'s cache and pools, its fixed part `fixed_bytes` of whole experts
/// in `traffic`'s order instead of the calibration's.
fn ranked_split(base: &Split, catalog: &ExpertCatalog, traffic: &ExpertTraffic, fixed_bytes: u64) -> Split {
    let fixed = pin_hot_experts(catalog, traffic, base.cache.capacity(), base.min_slots, fixed_bytes);
    Split { fixed, fixed_asked: fixed_bytes, ..base.clone() }
}

fn sum(a: Tally, b: Tally) -> Tally {
    Tally {
        uses: a.uses + b.uses,
        hits: a.hits + b.hits,
        fixed_hits: a.fixed_hits + b.fixed_hits,
        decoded: a.decoded + b.decoded,
        rounds: a.rounds + b.rounds,
        demand_bytes: a.demand_bytes + b.demand_bytes,
        prefetch_bytes: a.prefetch_bytes + b.prefetch_bytes,
        prefill_bytes: a.prefill_bytes + b.prefill_bytes,
        swaps: a.swaps + b.swaps,
        write_back_bytes: a.write_back_bytes + b.write_back_bytes,
    }
}

/// What a run's swaps did beside its tally.
#[derive(Debug, Default, Clone, Copy)]
struct SwapStats {
    checks: u64,
    /// Checks that made the rule's most.
    checks_at_cap: u64,
    cap: u64,
    /// Swaps undone within each of [`REVERSAL_WINDOWS`].
    reversed: [u64; 2],
}

impl SwapStats {
    fn of(swapper: &Swapper, rule: &SwapRule, rounds: u64) -> Self {
        let mut at_cap = 0;
        let mut i = 0;
        while i < swapper.swap_rounds.len() {
            let n = swapper.swap_rounds[i..].iter().take_while(|&&r| r == swapper.swap_rounds[i]).count();
            at_cap += u64::from(n as u32 == rule.per_check);
            i += n;
        }
        Self {
            checks: swapper.checks,
            checks_at_cap: at_cap,
            cap: rule.cap(rounds),
            reversed: REVERSAL_WINDOWS.map(|w| reversed_within(&swapper.swaps, &swapper.swap_rounds, w)),
        }
    }

    fn add(self, o: Self) -> Self {
        Self {
            checks: self.checks + o.checks,
            checks_at_cap: self.checks_at_cap + o.checks_at_cap,
            cap: self.cap + o.cap,
            reversed: [self.reversed[0] + o.reversed[0], self.reversed[1] + o.reversed[1]],
        }
    }
}

#[derive(Clone)]
struct VariantJob {
    budget: &'static str,
    rank: Rank,
    /// The half of the recording replayed, none for all of it.
    half: Option<usize>,
    protocol: &'static str,
    lanes: usize,
    protocol_of: Protocol,
    /// The fixed part asked: 0 for the all-LRU cache.
    fixed_asked: u64,
    split: Split,
    rule: Option<(String, SwapRule)>,
}

struct VariantRun {
    job: VariantJob,
    tally: Tally,
    stats: SwapStats,
}

/// A row of the variants: one run, or a half's runs summed with the other's.
struct VariantRow {
    budget: &'static str,
    rank: Rank,
    halves: bool,
    protocol: &'static str,
    lanes: usize,
    fixed_asked: u64,
    /// The fixed part reached, the mean of the halves'.
    fixed_bytes: u64,
    rule: Option<String>,
    tally: Tally,
    stats: SwapStats,
}

fn pct(x: f64, base: f64) -> f64 {
    (x / base - 1.0) * 100.0
}

fn env_or(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.to_owned())
}

#[test]
#[ignore = "machine-local: IGNIS_QWEN4_TRACES, CPU for tens of minutes under IGNIS_REPLAY_STUDY=1"]
fn qwen4_swap_variants() {
    if !std::env::var("IGNIS_REPLAY_STUDY").is_ok_and(|v| v == "1") {
        println!("IGNIS_REPLAY_STUDY=1 runs the variants");
        return;
    }
    let root = traces_root();
    if !(root.join("work/converter.json").is_file() && root.join("traces").is_dir()) {
        ignis_core::gpu_profile::skip_or_fail(&format!("{} holds no cut recording (work/converter.json and traces/)", root.display()));
        return;
    }
    let started = std::time::Instant::now();
    let study = load(&root);
    let halves = [half(&study, 0), half(&study, 1)];
    let ranks: Vec<Rank> = env_or("IGNIS_REPLAY_RANKS", "calibration,decode-out,decode-in").split(',').map(str::trim).map(Rank::of).collect();
    let rules: Vec<(String, SwapRule)> = env_or("IGNIS_REPLAY_RULES", VARIANT_RULES)
        .split(';')
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "off")
        .map(|s| (s.to_owned(), rule_of(s)))
        .collect();
    let wanted: Vec<String> = env_or("IGNIS_REPLAY_BUDGETS", VARIANT_BUDGETS).split(',').map(|s| s.trim().to_owned()).collect();
    let traffic_all = decode_traffic(&study);
    let traffic_half = [decode_traffic(&halves[0]), decode_traffic(&halves[1])];
    println!(
        "traces: {} sequences, {} tokens; halves {} + {} sequences, {} + {} tokens; ranks {ranks:?}; rules {:?}",
        study.chunks.len(),
        study.chunks.iter().map(|c| c.tokens).sum::<usize>(),
        halves[0].chunks.len(),
        halves[1].chunks.len(),
        halves[0].chunks.iter().map(|c| c.tokens).sum::<usize>(),
        halves[1].chunks.iter().map(|c| c.tokens).sum::<usize>(),
        rules.iter().map(|(n, r)| format!("{n} = {r:?}")).collect::<Vec<_>>()
    );
    let mut jobs: Vec<VariantJob> = Vec::new();
    let mut names = Vec::new();
    let mut default_asks = Vec::new();
    for budget in budgets(&study.catalog).into_iter().filter(|b| wanted.iter().any(|w| w == b.name)) {
        names.push(budget.name);
        let plan = plan(&budget, &study.catalog);
        let shape = StepShape { rows: budget.rows, step_tokens: budget.lines.chunk_tokens, top_k: study.top_k as u32 };
        let base = Split::new(&study.catalog, &study.traffic, shape, plan.expert_cache_bytes, 0);
        let mut asks: Vec<u64> = VARIANT_FIXED.to_vec();
        if VARIANT_DEFAULT_LRU.0 == budget.name {
            asks.push(base.pooled_bytes() - VARIANT_DEFAULT_LRU.1);
            default_asks.push((budget.name, base.pooled_bytes() - VARIANT_DEFAULT_LRU.1));
        }
        // A part the pools cannot nearly reach is not the part asked.
        asks.retain(|&a| Split::new(&study.catalog, &study.traffic, shape, plan.expert_cache_bytes, a).fixed_bytes() * 100 >= a * 95);
        println!(
            "{}: cache {:.2} GB, pooled {:.2} GB, fixed parts asked {:?} GB",
            budget.name,
            gb(plan.expert_cache_bytes),
            gb(base.pooled_bytes()),
            asks.iter().map(|&a| gb(a)).collect::<Vec<_>>()
        );
        for (protocol, protocol_of, lanes) in PROTOCOLS {
            let job = |rank, half, fixed_asked, split: Split, rule: Option<(String, SwapRule)>| VariantJob {
                budget: budget.name,
                rank,
                half,
                protocol,
                lanes,
                protocol_of,
                fixed_asked,
                split,
                rule,
            };
            let full = ranks.iter().any(|r| *r != Rank::DecodeOut);
            let out = ranks.contains(&Rank::DecodeOut);
            // The all-LRU cache of every set of tokens a rank replays.
            if full {
                jobs.push(job(Rank::Calibration, None, 0, base.clone(), None));
            }
            if out {
                for h in 0..2 {
                    jobs.push(job(Rank::Calibration, Some(h), 0, base.clone(), None));
                }
            }
            for &asked in &asks {
                let calibration = Split::new(&study.catalog, &study.traffic, shape, plan.expert_cache_bytes, asked);
                if ranks.contains(&Rank::Calibration) {
                    jobs.push(job(Rank::Calibration, None, asked, calibration.clone(), None));
                    for rule in &rules {
                        jobs.push(job(Rank::Calibration, None, asked, calibration.clone(), Some(rule.clone())));
                    }
                }
                if out {
                    // The calibration-fixed part on the halves: the decode-ranked one's comparison on the same tokens.
                    for h in 0..2 {
                        jobs.push(job(Rank::Calibration, Some(h), asked, calibration.clone(), None));
                        let ranked = ranked_split(&base, &study.catalog, &traffic_half[1 - h], asked);
                        jobs.push(job(Rank::DecodeOut, Some(h), asked, ranked.clone(), None));
                        for rule in &rules {
                            jobs.push(job(Rank::DecodeOut, Some(h), asked, ranked.clone(), Some(rule.clone())));
                        }
                    }
                }
                if ranks.contains(&Rank::DecodeIn) {
                    jobs.push(job(Rank::DecodeIn, None, asked, ranked_split(&base, &study.catalog, &traffic_all, asked), None));
                }
            }
        }
    }
    println!("{} runs on {} threads", jobs.len(), threads());
    let next = std::sync::atomic::AtomicUsize::new(0);
    let runs = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..threads() {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(job) = jobs.get(i) else { break };
                let on = job.half.map_or(&study, |h| &halves[h]);
                let mut m = model(on, &job.split, Levers::SERVED);
                let mut swapper = job.rule.as_ref().map(|(_, rule)| Swapper::new(*rule, &m));
                let tally = replay_with(on, &mut m, job.lanes, job.protocol_of, swapper.as_mut());
                let stats = match (&swapper, &job.rule) {
                    (Some(s), Some((_, rule))) => SwapStats::of(s, rule, tally.rounds),
                    _ => SwapStats::default(),
                };
                println!(
                    "[{:5.0}s] {} {:11} {:?} {} {} {:.2} GB {}: demand {:.3} MB/token, {} swaps",
                    started.elapsed().as_secs_f64(),
                    job.budget,
                    job.rank.name(),
                    job.half,
                    job.protocol,
                    job.lanes,
                    gb(job.split.fixed_bytes()),
                    job.rule.as_ref().map_or("off", |(n, _)| n.as_str()),
                    mb(tally.demand_per_token()),
                    tally.swaps
                );
                runs.lock().unwrap().push(VariantRun { job: job.clone(), tally, stats });
            });
        }
    });
    let runs = runs.into_inner().unwrap();
    // The halves' runs summed: one row each.
    let mut rows: Vec<VariantRow> = Vec::new();
    for r in &runs {
        let j = &r.job;
        let rule = j.rule.as_ref().map(|(n, _)| n.clone());
        let same = |row: &VariantRow| {
            (row.budget, row.rank, row.halves, row.protocol, row.lanes, row.fixed_asked, &row.rule)
                == (j.budget, j.rank, j.half.is_some(), j.protocol, j.lanes, j.fixed_asked, &rule)
        };
        if let Some(row) = rows.iter_mut().find(|row| same(&**row)) {
            row.tally = sum(row.tally, r.tally);
            row.stats = row.stats.add(r.stats);
            row.fixed_bytes = (row.fixed_bytes + j.split.fixed_bytes()) / 2;
        } else {
            rows.push(VariantRow {
                budget: j.budget,
                rank: j.rank,
                halves: j.half.is_some(),
                protocol: j.protocol,
                lanes: j.lanes,
                fixed_asked: j.fixed_asked,
                fixed_bytes: j.split.fixed_bytes(),
                rule,
                tally: r.tally,
                stats: r.stats,
            });
        }
    }
    let rule_order = |rule: &Option<String>| rule.as_ref().map_or(0, |n| 1 + rules.iter().position(|(m, _)| m == n).unwrap());
    let protocol_order = |r: &VariantRow| PROTOCOLS.iter().position(|(n, _, l)| (*n, *l) == (r.protocol, r.lanes));
    rows.sort_by_key(|r| {
        (names.iter().position(|n| *n == r.budget), protocol_order(r), r.halves, r.fixed_asked, r.rank, rule_order(&r.rule))
    });
    let all_lru = |r: &VariantRow| {
        rows.iter()
            .find(|b| (b.budget, b.protocol, b.lanes, b.halves, b.fixed_asked) == (r.budget, r.protocol, r.lanes, r.halves, 0))
            .expect("the all-LRU run of the same tokens")
    };
    let calibration_off = |r: &VariantRow| {
        rows.iter().find(|b| {
            (b.budget, b.protocol, b.lanes, b.halves, b.fixed_asked, b.rank, b.rule.is_none())
                == (r.budget, r.protocol, r.lanes, r.halves, r.fixed_asked, Rank::Calibration, true)
        })
    };
    println!("\n== the variants against the all-LRU cache of the same budget and tokens (served levers; {} s)", started.elapsed().as_secs());
    println!("tokens: all of the recording, or its two halves each replayed with the fixed part ranked on the other (summed)");
    println!(
        "budget         proto lanes tokens  rank        fixed GB  rule                     | dmd MB/t  vs LRU  gap shut | hit %   fixed hit % | copies MB/t vs LRU | wb MB/t  | swaps  cap %  at cap %  undone 64 / 1024 %"
    );
    for r in &rows {
        let base = all_lru(r);
        let demand = r.tally.demand_per_token();
        // The share of the fixed part's cost (calibration-fixed, swaps off, against the all-LRU cache) this row removes.
        let gap = calibration_off(r)
            .filter(|c| c.fixed_asked > 0)
            .map(|c| (c.tally.demand_per_token() - demand) / (c.tally.demand_per_token() - base.tally.demand_per_token()) * 100.0);
        let swaps = r.tally.swaps.max(1) as f64;
        println!(
            "{:14} {:5} {:5} {:6}  {:11} {:5.2}     {:24} | {:8.3} {:+6.1}% {:>8} | {:6.3} {:6.2}      | {:8.3} {:+6.1}% | {:8.4} | {:6} {:5.1}% {:6.1}%   {:5.1} / {:5.1}",
            r.budget,
            r.protocol,
            r.lanes,
            if r.halves { "halves" } else { "all" },
            r.rank.name(),
            gb(r.fixed_bytes),
            r.rule.as_deref().unwrap_or(if r.fixed_asked == 0 { "(all LRU)" } else { "off" }),
            mb(demand),
            pct(demand, base.tally.demand_per_token()),
            gap.map_or("".to_owned(), |g| format!("{g:+.0}%")),
            r.tally.hit_rate() * 100.0,
            r.tally.fixed_hits as f64 / r.tally.uses as f64 * 100.0,
            mb(copies_per_token(&r.tally)),
            pct(copies_per_token(&r.tally), copies_per_token(&base.tally)),
            mb(r.tally.write_back_per_token()),
            r.tally.swaps,
            r.tally.swaps as f64 / r.stats.cap.max(1) as f64 * 100.0,
            r.stats.checks_at_cap as f64 / r.stats.checks.max(1) as f64 * 100.0,
            r.stats.reversed[0] as f64 / swaps * 100.0,
            r.stats.reversed[1] as f64 / swaps * 100.0,
        );
    }
    // Per rule and rank, over its rows: the geometric mean of demand against the all-LRU cache's, and
    // against the same fixed part's with swaps off, and the mean write-back.
    println!("\n== per rank and rule over every budget, fixed part and protocol: demand x all-LRU's and x swaps off's (geometric means), write-back");
    let mut keys: Vec<(Rank, bool, Option<String>)> =
        rows.iter().filter(|r| r.fixed_asked > 0).map(|r| (r.rank, r.halves, r.rule.clone())).collect();
    keys.sort_by_key(|(rank, halves, rule)| (*halves, *rank, rule_order(rule)));
    keys.dedup();
    for (rank, halves, rule) in keys {
        let of: Vec<&VariantRow> = rows.iter().filter(|r| r.fixed_asked > 0 && (r.rank, r.halves, &r.rule) == (rank, halves, &rule)).collect();
        let geo = |f: &dyn Fn(&VariantRow) -> f64| (of.iter().map(|r| f(*r).ln()).sum::<f64>() / of.len() as f64).exp();
        let vs_lru = geo(&|r| r.tally.demand_per_token() / all_lru(r).tally.demand_per_token());
        let vs_off = geo(&|r| {
            let off = rows
                .iter()
                .find(|b| (b.budget, b.protocol, b.lanes, b.halves, b.fixed_asked, b.rank, b.rule.is_none()) == (r.budget, r.protocol, r.lanes, r.halves, r.fixed_asked, r.rank, true))
                .expect("the same part with swaps off");
            r.tally.demand_per_token() / off.tally.demand_per_token()
        });
        let wb = of.iter().map(|r| r.tally.write_back_per_token()).sum::<f64>() / of.len() as f64;
        println!(
            "{:11} {:6} {:24} {:3} rows: demand x{:.3} the all-LRU's, x{:.3} swaps off's; write-back {:.4} MB/token",
            rank.name(),
            if halves { "halves" } else { "all" },
            rule.as_deref().unwrap_or("off"),
            of.len(),
            vs_lru,
            vs_off,
            mb(wb)
        );
    }
    // Today's rule replays the study's: at the 4 GiB LRU of the cache 1 GiB short its swaps are the
    // finding's matrix's (9,065, 1,428 and 1,588).
    for r in rows.iter().filter(|r| (r.budget, r.rank, r.halves, r.rule.as_deref()) == (VARIANT_DEFAULT_LRU.0, Rank::Calibration, false, Some("today"))) {
        if Some(&r.fixed_asked) == default_asks.iter().find(|(b, _)| *b == r.budget).map(|(_, a)| a) {
            println!("{} {} {}: today's rule at a {} MiB LRU, {} swaps", r.budget, r.protocol, r.lanes, VARIANT_DEFAULT_LRU.1 >> 20, r.tally.swaps);
        }
    }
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
