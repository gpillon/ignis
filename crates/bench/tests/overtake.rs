//! The `overtake` scenario end to end (#776, spec #767) over the real HTTP
//! transport against an in-process fake server: the scene (a long prompt with
//! an image, a short conversation with one tool call the harness plays, two
//! neighbours), the share switched through `PATCH /v1/config` with a reload and
//! read back, the timing and the flags. CPU-only (ADR 0006): the fake's queue
//! is a sleep, so what is tested is the scenario's logic, not the scheduler.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::routing::get;
use axum::{Json, Router};
use ignis_bench::overtake::{self, Options, Report, FILE_CONTENT};
use ignis_bench::ttft::PromptTemplate;
use serde_json::{json, Value};

/// The fake's long prefill and its other requests' work. Every timing
/// assertion below leaves a slack of 190 ms or more against these sleeps,
/// which are lower bounds: a run flakes only if timer noise reaches that.
const LONG: Duration = Duration::from_millis(300);
const WORK: Duration = Duration::from_millis(40);
/// The prefill chunk the fake's `/v1/config` names, and the solo width its
/// `/v1/models` reports the load runs (`/v1/config` says `auto`).
const CHUNK: u64 = 64;
const SOLO: u64 = 96;

#[derive(Clone, Copy)]
struct Knobs {
    /// The long prompt's prefill is this many times `LONG` once the share is above 0.
    stretch: f64,
    /// At share 0 every other request waits for the long prompt's prefill.
    others_wait: bool,
    /// The short conversation's first turn answers with a tool call.
    tool_call: bool,
    /// A `PATCH` changes the share; false: the server keeps what it runs with.
    take_patch: bool,
    /// The server's file sets `model.overtake_share`; false: its profile does.
    share_in_file: bool,
}

const GOOD: Knobs = Knobs { stretch: 1.0, others_wait: true, tool_call: true, take_patch: true, share_in_file: false };

struct Inner {
    share: u8,
    /// The share the server runs with once the file's key is removed.
    base_share: u8,
    switching: u32,
    /// Each `PATCH` of `model.overtake_share`; `None` removed the key.
    patches: Vec<Option<u8>>,
    requests: Vec<Value>,
    long_ready_at: Option<Instant>,
}

struct Fake {
    knobs: Knobs,
    inner: Mutex<Inner>,
}

type Shared = Arc<Fake>;

async fn models(State(fake): State<Shared>) -> Json<Value> {
    let mut inner = fake.inner.lock().unwrap();
    let status = if inner.switching > 0 {
        inner.switching -= 1;
        "switching"
    } else {
        "serving"
    };
    Json(json!({ "object": "list", "data": [{ "id": "fake", "owned_by": "ignis", "active": true, "prefill_chunk_solo": SOLO }], "status": status }))
}

async fn config(State(fake): State<Shared>) -> Json<Value> {
    Json(json!({ "model": {
        "overtake_share": fake.inner.lock().unwrap().share,
        "decode_share": null,
        "prefill_chunk": CHUNK,
        "prefill_chunk_solo": "auto",
    } }))
}

async fn origins(State(fake): State<Shared>) -> Json<Value> {
    let source = if fake.knobs.share_in_file { "file" } else { "profile" };
    Json(json!({ "object": "list", "data": [
        { "key": "model.max_context", "scope": null, "source": "profile", "scoped": false, "spelling": "rtx-16gb" },
        { "key": "model.overtake_share", "scope": null, "source": source, "scoped": false, "spelling": "rtx-16gb" },
    ] }))
}

async fn patch_config(State(fake): State<Shared>, Json(body): Json<Value>) -> (StatusCode, Json<Value>) {
    let asked = &body["model"]["overtake_share"];
    assert!(asked.is_null() || asked.is_u64(), "the patch names model.overtake_share: {body}");
    let asked = asked.as_u64().map(|share| share as u8);
    let mut inner = fake.inner.lock().unwrap();
    inner.patches.push(asked);
    if fake.knobs.take_patch {
        inner.share = asked.unwrap_or(inner.base_share);
    }
    inner.switching = 1;
    (StatusCode::ACCEPTED, Json(json!({ "applied": "reload", "reload": { "from": "fake", "to": "fake" } })))
}

fn sse(chunks: Vec<Value>) -> ([(header::HeaderName, &'static str); 1], String) {
    let mut body = String::new();
    for chunk in chunks {
        body.push_str(&format!("data: {chunk}\n\n"));
    }
    body.push_str("data: [DONE]\n\n");
    ([(header::CONTENT_TYPE, "text/event-stream")], body)
}

fn words(text: &str) -> Vec<Value> {
    let mut chunks: Vec<Value> =
        text.split_whitespace().map(|w| json!({ "choices": [{ "index": 0, "delta": { "content": format!("{w} ") }, "finish_reason": null }] })).collect();
    chunks.push(json!({ "choices": [{ "index": 0, "delta": {}, "finish_reason": "stop" }] }));
    chunks.push(json!({ "choices": [], "usage": { "prompt_tokens": 100, "completion_tokens": 3, "prompt_tokens_details": { "cached_tokens": 0 } } }));
    chunks
}

fn tool_call() -> Vec<Value> {
    vec![
        json!({ "choices": [{ "index": 0, "delta": { "content": "", "tool_calls": [{
            "index": 0, "id": "call_1", "type": "function",
            "function": { "name": "read_file", "arguments": "{\"path\":\"src/main.rs\"}" },
        }] }, "finish_reason": null }] }),
        json!({ "choices": [{ "index": 0, "delta": {}, "finish_reason": "tool_calls" }] }),
    ]
}

async fn completions(State(fake): State<Shared>, Json(body): Json<Value>) -> impl axum::response::IntoResponse {
    let messages = body["messages"].as_array().expect("messages");
    let long = messages[0]["content"].as_array().is_some_and(|parts| parts.iter().any(|p| p["type"] == "image_url"));
    let tool_turn = messages.last().is_some_and(|m| m["role"] == "tool");
    let has_tools = body.get("tools").is_some();
    let (share, wait_until) = {
        let mut inner = fake.inner.lock().unwrap();
        inner.requests.push(body.clone());
        let share = inner.share;
        if long {
            let prefill = if share > 0 { LONG.mul_f64(fake.knobs.stretch) } else { LONG };
            inner.long_ready_at = Some(Instant::now() + prefill);
        }
        (share, inner.long_ready_at)
    };
    if long {
        let ready = wait_until.expect("set above");
        tokio::time::sleep_until(ready.into()).await;
        return sse(words("a long prompt answered"));
    }
    if share == 0 && fake.knobs.others_wait {
        if let Some(ready) = wait_until {
            tokio::time::sleep_until(ready.into()).await;
        }
    }
    tokio::time::sleep(WORK).await;
    if has_tools && !tool_turn && fake.knobs.tool_call {
        return sse(tool_call());
    }
    sse(words("it prints a greeting"))
}

struct FakeServer {
    fake: Shared,
    url: String,
    _runtime: tokio::runtime::Runtime,
}

impl FakeServer {
    fn start(knobs: Knobs, share: u8) -> Self {
        let inner = Inner { share, base_share: share, switching: 0, patches: vec![], requests: vec![], long_ready_at: None };
        let fake = Arc::new(Fake { knobs, inner: Mutex::new(inner) });
        let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
        let app = Router::new()
            .route("/v1/models", get(models))
            .route("/v1/config", get(config).patch(patch_config))
            .route("/v1/config/origins", get(origins))
            .route("/v1/chat/completions", axum::routing::post(completions))
            .with_state(Arc::clone(&fake));
        let url = runtime.block_on(async move {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = listener.local_addr().unwrap().port();
            tokio::spawn(async move {
                let _ = axum::serve(listener, app).await;
            });
            format!("http://127.0.0.1:{port}")
        });
        Self { fake, url, _runtime: runtime }
    }

    fn patches(&self) -> Vec<Option<u8>> {
        self.fake.inner.lock().unwrap().patches.clone()
    }

    fn share(&self) -> u8 {
        self.fake.inner.lock().unwrap().share
    }

    fn requests(&self) -> Vec<Value> {
        self.fake.inner.lock().unwrap().requests.clone()
    }
}

/// One token a word: the long prompt is sized without a tokenizer route.
struct WordTemplate;

impl PromptTemplate for WordTemplate {
    fn encode_user_message(&self, content: &str) -> Result<Vec<u32>, String> {
        Ok(content.split_whitespace().map(|_| 1).collect())
    }

    fn decode(&self, _ids: &[u32]) -> Result<String, String> {
        Err("no corpus".into())
    }
}

fn opts(server: &FakeServer) -> Options {
    let mut o = Options::new(server.url.clone());
    o.long_tokens = 300;
    o.entry_gap = Duration::from_millis(50);
    o.stagger = Duration::from_millis(10);
    o.reload_timeout = Duration::from_secs(10);
    o
}

fn play(options: &Options) -> Result<Report, String> {
    overtake::run(options, &WordTemplate, 7)
}

#[test]
fn the_scene_is_played_at_share_0_then_at_the_configured_share_and_each_run_states_its_share() {
    let server = FakeServer::start(GOOD, 20);
    let report = play(&opts(&server)).unwrap();

    assert_eq!(
        server.patches(),
        vec![Some(0), Some(20), None],
        "the share is switched through /v1/config, 0 first, then the configured one, and the key the file did not hold is removed"
    );
    assert_eq!(report.runs.len(), 2);
    assert_eq!((report.runs[0].share, report.runs[0].measured_share), (0, Some(0)));
    assert_eq!((report.runs[1].share, report.runs[1].measured_share), (20, Some(20)));
    assert_eq!(report.profile.as_deref(), Some("rtx-16gb"));
    assert!(report.voids.is_empty(), "{:?}", report.voids);
    assert!(report.flags.is_empty(), "{:?}", report.flags);
    assert_eq!(report.exit_code(), 0);

    for run in &report.runs {
        assert!(run.errors.is_empty(), "{:?}", run.errors);
        for ms in [run.long_prefill_ms, run.long_total_ms, run.short_full_ms, run.short_first_turn_ms, run.neighbour_ms[0], run.neighbour_ms[1]] {
            assert!(ms.is_some_and(|ms| ms > 0.0), "{run:?}");
        }
    }
    // the long prompt's prefill is its time to first token, about LONG at 0
    let prefill = report.runs[0].long_prefill_ms.unwrap();
    assert!((250.0..2000.0).contains(&prefill), "{prefill}");
    // at 0 the short conversation waits behind the long prefill, 330 ms or
    // more; at 20 it does not, about 80
    let (at0, at20) = (report.runs[0].short_full_ms.unwrap(), report.runs[1].short_full_ms.unwrap());
    assert!(at20 < at0, "{at20} < {at0}");
    // the decode share the fake leaves unset is the family's 25
    assert_eq!(report.prefill.decode_share, 25);
    // the full reply includes the first turn and the tool round trip
    assert!(report.runs[0].short_full_ms > report.runs[0].short_first_turn_ms);
    let table = overtake::render(&report);
    assert!(table.contains("share 0") && table.contains("share 20") && table.contains("no flag"), "{table}");
}

#[test]
fn the_harness_plays_the_tool_round_trip_and_sends_the_scene_in_order() {
    let server = FakeServer::start(GOOD, 20);
    let report = play(&opts(&server)).unwrap();
    assert_eq!(report.exit_code(), 0);
    let requests = server.requests();
    // per run: the long prompt first, then the short conversation's two turns and two neighbours
    assert_eq!(requests.len(), 10, "{requests:#?}");
    for run in requests.chunks(5) {
        let first = &run[0];
        assert!(first["messages"][0]["content"].as_array().unwrap().iter().any(|p| p["type"] == "image_url"), "the long prompt carries an image");
        assert_eq!(first["stream"], true);
        let turns: Vec<&Value> = run.iter().filter(|r| r.get("tools").is_some()).collect();
        assert_eq!(turns.len(), 2, "a first turn and the turn after the tool");
        assert_eq!(turns[0]["messages"].as_array().unwrap().len(), 1);
        let second = turns[1]["messages"].as_array().unwrap();
        assert_eq!(second[1]["tool_calls"][0]["function"]["name"], "read_file");
        assert_eq!(second[2]["role"], "tool");
        assert_eq!(second[2]["tool_call_id"], second[1]["tool_calls"][0]["id"]);
        assert_eq!(second[2]["content"], FILE_CONTENT, "the harness returns the fixed file");
        // one neighbour too big to overtake, its prompt past the widest chunk the
        // server names, and one short
        let mut words: Vec<usize> = run
            .iter()
            .skip(1)
            .filter(|r| r.get("tools").is_none())
            .map(|r| r["messages"][0]["content"].as_str().unwrap().split_whitespace().count())
            .collect();
        words.sort();
        assert_eq!(words.len(), 2);
        assert!(words[0] < CHUNK as usize, "a short neighbour: {words:?}");
        assert_eq!(words[1], report.big_neighbour_tokens, "{words:?}");
        assert!(words[1] > SOLO as usize, "a neighbour wider than the solo width the load runs: {words:?}");
    }
    let big = |i: usize| {
        requests[i..i + 5]
            .iter()
            .filter_map(|r| r["messages"][0]["content"].as_str())
            .find(|text| text.split_whitespace().count() > CHUNK as usize)
            .unwrap()
            .to_string()
    };
    assert_ne!(big(0).split(' ').next(), big(5).split(' ').next(), "the big neighbour's prompt is its own per run");
    // a prompt of its own per run: nothing of the first is reusable by the second
    let text = |i: usize| requests[i]["messages"][0]["content"][0]["text"].as_str().unwrap().to_string();
    assert_ne!(text(0), text(5));
    assert_ne!(text(0).split(' ').next(), text(5).split(' ').next(), "they differ from the first word");
    let image = |i: usize| requests[i]["messages"][0]["content"][1]["image_url"]["url"].as_str().unwrap().to_string();
    assert_ne!(image(0), image(5));
}

#[test]
fn a_long_prompt_slowed_beyond_what_the_share_allows_is_flagged() {
    // share 20 at decode share 25 allows x1.25 x4/3 plus the 10% margin,
    // x1.83: a prefill five times longer is too much, 1500 ms or more against
    // an allowance of 550 ms plus what noise added to the run at 0
    let server = FakeServer::start(Knobs { stretch: 5.0, ..GOOD }, 20);
    let report = play(&opts(&server)).unwrap();
    assert!(report.voids.is_empty(), "{:?}", report.voids);
    assert_eq!(report.flags.len(), 1, "{:?}", report.flags);
    assert!(report.flags[0].starts_with("long prompt slowed beyond the share"), "{:?}", report.flags);
    assert_eq!(report.exit_code(), 2);
    assert!(overtake::render(&report).contains("FLAG: long prompt slowed"));
}

#[test]
fn a_short_conversation_that_did_not_improve_is_flagged() {
    // the fake never makes the short conversation wait behind the long prefill: both runs take as long
    let server = FakeServer::start(Knobs { others_wait: false, stretch: 1.0, ..GOOD }, 20);
    let mut options = opts(&server);
    // the two runs differ by timer noise alone: ask for a gain they cannot
    // reach by it, the run at 20 at 1% of the one at 0, 80 ms or more
    options.improve_pct = 99.0;
    let report = play(&options).unwrap();
    assert!(report.voids.is_empty(), "{:?}", report.voids);
    assert_eq!(report.flags.len(), 1, "{:?}", report.flags);
    assert!(report.flags[0].starts_with("short conversation did not improve"), "{:?}", report.flags);
    assert_eq!(report.exit_code(), 2);
}

#[test]
fn a_short_conversation_that_makes_no_tool_call_voids_the_scenario() {
    let server = FakeServer::start(Knobs { tool_call: false, ..GOOD }, 20);
    let report = play(&opts(&server)).unwrap();
    assert!(report.voids.iter().any(|v| v.contains("no tool call")), "{:?}", report.voids);
    assert!(report.flags.is_empty(), "a void run raises no flag: {:?}", report.flags);
    assert_eq!(report.exit_code(), 1);
}

#[test]
fn a_share_the_server_did_not_take_is_refused_naming_what_it_reports() {
    let server = FakeServer::start(Knobs { take_patch: false, ..GOOD }, 20);
    let err = play(&opts(&server)).unwrap_err();
    assert!(err.contains("not taken") && err.contains("overtake_share 0"), "{err}");
    assert!(server.requests().is_empty(), "nothing was measured at a share that was not in force");
    assert_eq!(server.patches(), vec![Some(0), None], "the key it wrote is removed on the way out too");
}

#[test]
fn a_server_with_the_share_off_needs_a_share_for_the_second_run() {
    let server = FakeServer::start(GOOD, 0);
    let err = play(&opts(&server)).unwrap_err();
    assert!(err.contains("--share"), "{err}");
    assert!(server.patches().is_empty(), "nothing was changed");
    assert!(server.requests().is_empty());
}

#[test]
fn a_share_of_the_command_line_replaces_the_configured_one_and_the_configured_one_is_restored() {
    let server = FakeServer::start(GOOD, 20);
    let mut options = opts(&server);
    options.share = Some(30);
    let report = play(&options).unwrap();
    assert_eq!((report.runs[0].share, report.runs[1].share), (0, 30));
    assert_eq!(server.patches(), vec![Some(0), Some(30), None], "the key its profile set is not written to the file");
    assert_eq!(report.runs[1].measured_share, Some(30));
    assert_eq!(server.share(), 20, "the server ends on the share it started with");
}

#[test]
fn a_share_the_file_set_is_put_back_and_one_it_did_not_set_is_removed_however_the_runs_went() {
    // The file holds 20: the runs end on it, nothing to put back.
    let server = FakeServer::start(Knobs { share_in_file: true, ..GOOD }, 20);
    play(&opts(&server)).unwrap();
    assert_eq!(server.patches(), vec![Some(0), Some(20)]);
    // With --share, its value goes back.
    let server = FakeServer::start(Knobs { share_in_file: true, ..GOOD }, 20);
    let mut options = opts(&server);
    options.share = Some(30);
    play(&options).unwrap();
    assert_eq!(server.patches(), vec![Some(0), Some(30), Some(20)]);
    // The share off and no key in the file, `--share 25`: the run at 0 and
    // the one at 25 leave no key behind.
    let server = FakeServer::start(GOOD, 0);
    let mut options = opts(&server);
    options.share = Some(25);
    let report = play(&options).unwrap();
    assert!(report.voids.is_empty(), "{:?}", report.voids);
    assert_eq!(server.patches(), vec![Some(0), Some(25), None]);
    assert_eq!(server.share(), 0);
}
