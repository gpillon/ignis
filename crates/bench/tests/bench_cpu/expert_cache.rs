//! `ignis-bench expert-cache` (#787) against a fake server: the in-process
//! mock engine with the server's `/v1/tokenize`, `/v1/models/catalog`,
//! `/v1/config` (`GET` and `PATCH`), `/v1/config/origins` and `/metrics`, and
//! a fake launcher in place of `ignis-server`. CPU-only (ADR 0006).
//!
//! What the unit tests cannot give: that each arm is switched by a `PATCH`
//! the server answers with a reload, read back from `GET /v1/config` before a
//! cell runs, that a load is launched again for each pass, and that a switch
//! that does not reload, or reads back another arm, voids the visit. The
//! figures off a mock's timers say nothing; no test reads a ratio here.

use crate::common;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use axum::extract::State;
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use common::{MockEngine, MockState, MAX_MODEL_LEN};
use ignis_bench::expert_cache::{self, Arm, Launched, Launcher, Leg, Load, Options, Record, SmallCardCells, SwitchedBy, Tools};
use ignis_bench::g3::{G3Config, ItlConfig, ThroughputSpec};
use serde_json::{json, Map, Value};

/// The lanes the load starts with (the `rtx5090` profile's).
const PROFILE_LANES: u64 = 3;

/// The server the fake stands for: the config file a `PATCH` writes to, and
/// what it was sent.
#[derive(Default)]
struct Fake {
    engine: OnceLock<MockState>,
    /// The keys the config file sets: `vram.<lever>`, `spec.decode_lanes`.
    file: Mutex<Map<String, Value>>,
    /// `launch <pass>`, `patch <body>`, `stop`, in order.
    events: Mutex<Vec<String>>,
    /// A build without the lever fields (today's main).
    no_levers: AtomicBool,
    /// Every change applied live (200), never by a reload.
    live: AtomicBool,
    /// A reload answered and served that changed nothing.
    stuck: AtomicBool,
    /// Metrics that show no VRAM plan lines.
    no_plan: AtomicBool,
}

impl Fake {
    fn engine(&self) -> &MockState {
        self.engine.get().expect("the engine is set once the mock listens")
    }

    fn event(&self, event: String) {
        self.events.lock().unwrap().push(event);
    }

    fn events(&self) -> Vec<String> {
        self.events.lock().unwrap().clone()
    }

    fn patches(&self) -> Vec<Value> {
        self.events().iter().filter_map(|e| e.strip_prefix("patch ")).map(|b| serde_json::from_str(b).unwrap()).collect()
    }

    fn lanes(&self) -> u64 {
        self.file.lock().unwrap().get("spec.decode_lanes").and_then(Value::as_u64).unwrap_or(PROFILE_LANES)
    }

    /// The engine as the file says: its lanes, and a token cadence slow
    /// enough for g3's inter-token latency cell to cover its prefills when
    /// the lanes are raised for it (`tests/bench_cpu/g3_cell.rs`), quick otherwise.
    fn apply(&self) {
        let lanes = self.lanes();
        self.engine().set_decode_lanes(Some(lanes as u32));
        self.engine().set_token_interval(Duration::from_millis(if lanes > PROFILE_LANES { 8 } else { 1 }));
    }
}

fn levers(file: &Map<String, Value>) -> Value {
    let get = |key: &str, default: Value| file.get(&format!("vram.{key}")).cloned().unwrap_or(default);
    json!({
        "expert_rebalance": get("expert_rebalance", json!(true)),
        "expert_rebalance_rounds": get("expert_rebalance_rounds", json!(16)),
        "expert_extent_bytes": get("expert_extent_bytes", json!("64M")),
        "expert_rebalance_ratio": get("expert_rebalance_ratio", json!(3.0)),
        "expert_rebalance_min_gain": get("expert_rebalance_min_gain", json!(0.1)),
        "expert_lend": get("expert_lend", json!(true)),
        "expert_lend_after_rounds": get("expert_lend_after_rounds", json!(0)),
    })
}

async fn config(State(fake): State<Arc<Fake>>) -> Json<Value> {
    let file = fake.file.lock().unwrap().clone();
    let family = if fake.no_levers.load(Ordering::SeqCst) { json!({}) } else { levers(&file) };
    Json(json!({
        "server": { "metrics": true },
        "model": { "max_context": 131072 },
        "vram": { "budget_bytes": 15753940042u64, "qwen38flashnext": family },
        "spec": { "decode_lanes": 2, "qwen38flashnext": { "decode_lanes": fake.lanes() } },
    }))
}

/// `PATCH /v1/config` as the server answers it: a key set or (`null`)
/// removed in the file; nothing changed answered 200, a change by a reload
/// 202 (`live`: applied at once, 200), the reload's end in `last_switch`.
async fn patch(State(fake): State<Arc<Fake>>, Json(body): Json<Value>) -> (StatusCode, Json<Value>) {
    fake.event(format!("patch {body}"));
    if fake.no_levers.load(Ordering::SeqCst) && body.get("vram").is_some() {
        return (StatusCode::BAD_REQUEST, Json(json!({ "error": { "message": "unknown key vram.expert_rebalance" } })));
    }
    let mut next = fake.file.lock().unwrap().clone();
    let mut set = |key: String, value: &Value| {
        if value.is_null() {
            next.remove(&key);
        } else {
            next.insert(key, value.clone());
        }
    };
    for (field, value) in body["vram"].as_object().into_iter().flatten() {
        set(format!("vram.{field}"), value);
    }
    if let Some(lanes) = body.pointer("/spec/qwen38flashnext/decode_lanes") {
        set("spec.decode_lanes".to_string(), lanes);
    }
    if next == *fake.file.lock().unwrap() {
        return (StatusCode::OK, Json(json!({ "applied": "live" })));
    }
    if !fake.stuck.load(Ordering::SeqCst) {
        *fake.file.lock().unwrap() = next;
        fake.apply();
    }
    if fake.live.load(Ordering::SeqCst) {
        return (StatusCode::OK, Json(json!({ "applied": "live" })));
    }
    let model = fake.engine().model().to_string();
    fake.engine().set_last_switch(Some(json!({ "from": model, "to": model, "outcome": "switched" })));
    (StatusCode::ACCEPTED, Json(json!({ "applied": "reload" })))
}

async fn tokenize(Json(body): Json<Value>) -> Json<Value> {
    let text = body["messages"][0]["content"].as_str().unwrap_or("").to_string();
    let ids = words(&text);
    Json(json!({ "count": ids.len(), "max_model_len": MAX_MODEL_LEN, "token_ids": ids }))
}

async fn catalog() -> Json<Value> {
    Json(json!({ "object": "list", "data": [
        { "id": common::MODEL, "source": "known", "on_disk": "complete", "family": "qwen38flashnext", "loaded": true },
    ]}))
}

async fn origins() -> Json<Value> {
    Json(json!({ "object": "list", "data": [] }))
}

/// The plan's lines, the build's version, and the expert cache's counters
/// moving with every request; with the levers, their series too.
async fn metrics(State(fake): State<Arc<Fake>>) -> String {
    let n = fake.engine.get().map_or(0, |state| state.bodies().len());
    let levers = if fake.no_levers.load(Ordering::SeqCst) {
        String::new()
    } else {
        format!(
            "ignis_expert_cache_slots{{class=\"down_k2\",state=\"capacity\"}} 64\n\
             ignis_expert_cache_transfers_total {n}\n\
             ignis_expert_cache_lends_total 0\n\
             ignis_expert_cache_hand_backs_total 0\n\
             ignis_expert_cache_hand_back_evictions_total 0\n\
             ignis_expert_cache_hand_back_relocated_bytes_total 0\n\
             ignis_expert_cache_lent_bytes 0\n"
        )
    };
    let plan = if fake.no_plan.load(Ordering::SeqCst) {
        ""
    } else {
        "ignis_vram_reserved_bytes{line=\"weights\"} 9000000000\nignis_vram_reserved_bytes{line=\"kv_pool\"} 4000000000\n"
    };
    format!(
        "ignis_build_info{{version=\"0.11.3-test\"}} 1\n{plan}\
         ignis_vram_budget_bytes 15753940042\n\
         ignis_kv_pool_pages 512\n\
         ignis_kv_page_bytes 4194304\n\
         ignis_expert_cache_hits_total{{class=\"down_k2\",phase=\"decode\"}} {}\n\
         ignis_expert_cache_misses_total{{class=\"down_k2\",phase=\"decode\"}} {}\n\
         ignis_expert_bytes_moved_total{{phase=\"decode\"}} {}\n\
         ignis_expert_residency_stall_seconds_total{{phase=\"decode\"}} {}\n\
         ignis_expert_bytes_moved_total{{phase=\"prefill\"}} {}\n{levers}",
        50 * n,
        10 * n,
        1000 * n,
        n as f64 / 2.0,
        4000 * n
    )
}

fn words(text: &str) -> Vec<u32> {
    text.split_whitespace().map(|w| w.bytes().fold(7u32, |a, b| a.wrapping_mul(131).wrapping_add(b as u32))).collect()
}

/// g3's template: one token a word, as the mock counts them.
struct WordTemplate;

impl ignis_bench::ttft::PromptTemplate for WordTemplate {
    fn encode_user_message(&self, content: &str) -> Result<Vec<u32>, String> {
        Ok(words(content))
    }
    fn decode(&self, ids: &[u32]) -> Result<String, String> {
        Ok(ids.iter().map(|id| format!("t{id}")).collect::<Vec<_>>().join(" "))
    }
    fn eos_token_ids(&self) -> Vec<u32> {
        vec![151_645]
    }
}

struct WordTokenizer;

impl ignis_bench::oracle::Tokenize for WordTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        Ok(words(text))
    }
}

/// `ignis-server` in place: each start empties the config file, as the
/// scenario's launcher does, and serves the mock.
struct FakeLauncher {
    fake: Arc<Fake>,
    url: String,
}

impl Launcher for FakeLauncher {
    fn start(&mut self, pass: usize, _dir: &Path) -> Result<Launched, String> {
        self.fake.file.lock().unwrap().clear();
        self.fake.engine().set_last_switch(None);
        self.fake.apply();
        self.fake.event(format!("launch {pass}"));
        Ok(Launched { base: self.url.clone(), metrics: self.url.clone() })
    }

    fn stop(&mut self) {
        self.fake.event("stop".to_string());
    }
}

fn fake_server() -> (Arc<Fake>, MockEngine) {
    let fake = Arc::new(Fake::default());
    let routes = Router::new()
        .route("/v1/tokenize", post(tokenize))
        .route("/v1/models/catalog", get(catalog))
        .route("/v1/config", get(config).patch(patch).with_state(Arc::clone(&fake)))
        .route("/v1/config/origins", get(origins))
        .route("/metrics", get(metrics).with_state(Arc::clone(&fake)));
    let engine = MockEngine::start_with(routes);
    fake.engine.set(engine.state.clone()).unwrap();
    (fake, engine)
}

fn out_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ignis-expert-cache-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

/// g3's cells at `tests/bench_cpu/g3_cell.rs`' sizes: four requests at once at most.
fn g3_config() -> G3Config {
    G3Config {
        label: String::new(),
        profile: "rtx5090".into(),
        artifact: "mock.ninfer".into(),
        session: String::new(),
        throughput: ThroughputSpec { prompt_tokens: 24, max_tokens: 8 },
        itl: ItlConfig {
            prefill_prompt_tokens: 20,
            prefill_max_tokens: 4,
            prefill_count: 3,
            decode_prompt_tokens: 16,
            decode_max_tokens: 32,
            decode_lanes: 2,
        },
        corpus: None,
    }
}

fn options(load: Load, passes: usize, off_only: bool, out: &Path) -> Options {
    Options {
        load,
        passes,
        off_only,
        lend_after: expert_cache::LEND_AFTER_VALUES.to_vec(),
        thresholds: Default::default(),
        out: out.to_path_buf(),
        server: "ignis-server.exe (fake)".into(),
        server_args: Vec::new(),
        small_card: SmallCardCells { cells: vec![200, 400], samples: 2, decode_tokens: 16 },
        g3: g3_config(),
        capture_max_tokens: 16,
        reload_timeout: Duration::from_secs(10),
    }
}

const SMI: &str = "NVIDIA GeForce RTX 5090, 32607 MiB, 5, 16, 5, 16\n";

fn run(fake: &Arc<Fake>, engine: &MockEngine, opts: &Options) -> Record {
    let mut launcher = FakeLauncher { fake: Arc::clone(fake), url: engine.url().to_string() };
    let smi = || Ok(SMI.to_string());
    let tools = Tools { template: &WordTemplate, tokenizer: &WordTokenizer, nvidia_smi: &smi };
    expert_cache::run(opts, &mut launcher, &tools)
}

fn vram(rebalance: Value, lend: Value, after: Value) -> Value {
    json!({ "expert_rebalance": rebalance, "expert_lend": lend, "expert_lend_after_rounds": after })
}

fn off() -> Value {
    vram(json!(false), json!(false), Value::Null)
}

fn on_after(n: u32) -> Value {
    vram(Value::Null, Value::Null, json!(n))
}

fn with_lanes(vram: Value, lanes: Value) -> Value {
    json!({ "vram": vram, "spec": { "qwen38flashnext": { "decode_lanes": lanes } } })
}

#[test]
fn the_16gb_run_launches_a_load_a_pass_and_switches_each_arm_by_a_reload() {
    let (fake, engine) = fake_server();
    let out = out_dir("16gb");
    let record = run(&fake, &engine, &options(Load::Gb16, 2, false, &out));

    assert_eq!(record.all_voids(), Vec::<String>::new());
    let on = vram(Value::Null, Value::Null, Value::Null);
    let events = fake.events();
    let want = [
        "launch 1".to_string(),
        format!("patch {}", json!({ "vram": off() })),
        format!("patch {}", json!({ "vram": on })),
        "stop".into(),
        "launch 2".into(),
        format!("patch {}", json!({ "vram": on })),
        format!("patch {}", json!({ "vram": off() })),
        "stop".into(),
    ];
    assert_eq!(events, want);
    let visits: Vec<(usize, String, Option<SwitchedBy>)> =
        record.visits.iter().map(|v| (v.pass, v.arm.label(), v.switched_by)).collect();
    assert_eq!(visits, [
        (1, "off".to_string(), Some(SwitchedBy::Reload)),
        (1, "on".into(), Some(SwitchedBy::Reload)),
        // the on arm is the load's own: its patch changes nothing
        (2, "on".into(), Some(SwitchedBy::Launch)),
        (2, "off".into(), Some(SwitchedBy::Reload)),
    ]);
    for visit in &record.visits {
        let read = |key: &str| visit.levers.get(key).cloned();
        assert_eq!(read("vram.expert_rebalance"), Some(json!(visit.arm.on)), "{visit:?}");
        assert_eq!(read("vram.expert_lend"), Some(json!(visit.arm.on)));
        assert_eq!(visit.levers.len(), 7, "every lever field is recorded: {:?}", visit.levers);
        let figures = visit.small_card.as_ref().expect("small-card ran");
        assert!(figures.pooled_decode_tok_s.is_some() && figures.levers_reported, "{figures:?}");
        assert_eq!(figures.ttft_ms.keys().copied().collect::<Vec<_>>(), [200, 400]);
        assert!(visit.plan.as_ref().is_some_and(|plan| plan.len() == 2), "{:?}", visit.plan);
        assert_eq!(visit.budget_bytes, Some(15_753_940_042), "the budget the plan was made for");
        assert!(out.join(&visit.dir).join("small-card.json").is_file(), "{}", visit.dir);
    }
    let captured: Vec<String> = record.captures.iter().map(|c| c.arm.label()).collect();
    assert_eq!(captured, ["off", "on"], "a capture an arm, in the first pass");
    assert!(record.captures.iter().all(|c| !c.canaries.is_empty() && c.canaries.iter().all(|k| !k.tokens.is_empty())));
    assert_eq!(record.version.as_deref(), Some("0.11.3-test"));
    // the record on disk is the one returned, and the verdict reads it
    assert_eq!(Record::read(&out.join("expert-cache.json")).unwrap(), record);
    let verdict = expert_cache::verdict(&record);
    let greedy = verdict.rows.iter().find(|r| r.check == "greedy tokens, on vs off").unwrap();
    assert_eq!(greedy.ok, Some(true), "the mock's text does not depend on the arm");
}

#[test]
fn the_32gb_run_raises_the_lanes_for_g3_and_gives_them_back_for_small_card() {
    let (fake, engine) = fake_server();
    let out = out_dir("32gb");
    let opts = options(Load::Gb32, 1, false, &out);
    let record = run(&fake, &engine, &opts);

    assert_eq!(record.all_voids(), Vec::<String>::new());
    let lanes = json!(ignis_bench::g3::lanes_needed(&opts.g3));
    assert_eq!(lanes, json!(4));
    assert_eq!(fake.patches(), [
        with_lanes(off(), Value::Null),
        with_lanes(on_after(0), Value::Null),
        with_lanes(on_after(16), Value::Null),
        with_lanes(off(), lanes.clone()),
        with_lanes(on_after(0), lanes.clone()),
        with_lanes(on_after(16), lanes),
    ]);
    let seen: Vec<(Leg, String, Option<u64>, Option<Value>)> = record
        .visits
        .iter()
        .map(|v| (v.leg, v.arm.label(), v.decode_lanes, v.levers.get("vram.expert_lend_after_rounds").cloned()))
        .collect();
    assert_eq!(seen, [
        (Leg::SmallCard, "off".to_string(), Some(3), Some(json!(0))),
        (Leg::SmallCard, "on, lend after 0".into(), Some(3), Some(json!(0))),
        (Leg::SmallCard, "on, lend after 16".into(), Some(3), Some(json!(16))),
        (Leg::G3, "off".into(), Some(4), Some(json!(0))),
        (Leg::G3, "on, lend after 0".into(), Some(4), Some(json!(0))),
        (Leg::G3, "on, lend after 16".into(), Some(4), Some(json!(16))),
    ]);
    for visit in record.visits.iter().filter(|v| v.leg == Leg::G3) {
        let g3 = visit.g3.expect("g3 ran");
        assert!(g3.c1_tok_s.is_some() && g3.c4_tok_s.is_some() && g3.itl_p99_ms.is_some(), "{g3:?}");
        assert!(out.join(&visit.dir).join("g3.json").is_file());
        assert!(visit.plan.is_some());
        assert_eq!(visit.budget_bytes, Some(15_753_940_042), "the budget the plan was made for");
    }
    assert_eq!(record.captures.len(), 3, "off and each lend-after value");
    let verdict = expert_cache::verdict(&record);
    assert!(verdict.winner_line.is_some(), "the 32gb run names its lend-after rule's outcome");
}

#[test]
fn a_switch_answered_without_a_reload_voids_the_visit_it_would_have_measured() {
    let (fake, engine) = fake_server();
    fake.live.store(true, Ordering::SeqCst);
    let out = out_dir("live");
    let record = run(&fake, &engine, &options(Load::Gb16, 1, false, &out));

    assert_eq!(record.visits[0].switched_by, Some(SwitchedBy::Launch), "the first visit is the launch's: fresh");
    assert!(record.visits[0].errors.is_empty(), "{:?}", record.visits[0].errors);
    let second = &record.visits[1];
    assert!(second.errors.iter().any(|e| e.contains("not a reload")), "{:?}", second.errors);
    assert!(second.small_card.is_none(), "no cell runs on a visit that is void");
    let verdict = expert_cache::verdict(&record);
    assert_eq!(expert_cache::exit_code(&record, &verdict), 1);
}

#[test]
fn a_reload_that_reads_back_another_arm_voids_the_visit() {
    let (fake, engine) = fake_server();
    fake.stuck.store(true, Ordering::SeqCst);
    let out = out_dir("stuck");
    let record = run(&fake, &engine, &options(Load::Gb16, 1, false, &out));

    let first = &record.visits[0];
    assert!(
        first.errors.iter().any(|e| e.contains("vram.expert_rebalance") && e.contains("the off arm")),
        "{:?}",
        first.errors
    );
    assert!(first.small_card.is_none());
    assert_eq!(expert_cache::exit_code(&record, &expert_cache::verdict(&record)), 1);
}

#[test]
fn a_build_without_lever_fields_runs_the_off_arm_alone_or_nothing() {
    let (fake, engine) = fake_server();
    fake.no_levers.store(true, Ordering::SeqCst);
    let out = out_dir("main-arms");
    let record = run(&fake, &engine, &options(Load::Gb16, 2, false, &out));
    assert!(record.voids.iter().any(|v| v.contains("no lever fields") && v.contains("--off-only")), "{:?}", record.voids);
    assert!(record.visits.is_empty() && engine.state.bodies().is_empty(), "nothing measured");

    let (fake, engine) = fake_server();
    fake.no_levers.store(true, Ordering::SeqCst);
    let out = out_dir("main-off-only");
    let record = run(&fake, &engine, &options(Load::Gb16, 2, true, &out));
    assert_eq!(record.all_voids(), Vec::<String>::new());
    assert_eq!(fake.events(), ["launch 1", "stop", "launch 2", "stop"], "nothing to patch");
    assert_eq!(record.visits.len(), 2);
    assert!(record.visits.iter().all(|v| v.arm == Arm::OFF && v.levers.is_empty() && v.switched_by == Some(SwitchedBy::Launch)));
    assert_eq!(record.captures.len(), 1);
    assert!(record.off_only);
}

#[test]
fn a_visit_whose_metrics_show_no_vram_plan_lines_is_void_not_unmeasured() {
    let (fake, engine) = fake_server();
    fake.no_plan.store(true, Ordering::SeqCst);
    let out = out_dir("no-plan");
    let record = run(&fake, &engine, &options(Load::Gb16, 1, false, &out));

    assert_eq!(record.visits.len(), 2);
    for visit in &record.visits {
        assert!(visit.errors.iter().any(|e| e.contains("no VRAM plan lines")), "{:?}", visit.errors);
    }
    assert_eq!(expert_cache::exit_code(&record, &expert_cache::verdict(&record)), 1);
}
