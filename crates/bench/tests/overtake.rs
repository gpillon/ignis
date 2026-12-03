//! The `overtake` scenario end to end (#776, spec #767) over the real HTTP
//! transport against an in-process fake server: the scene (a long prompt with
//! an image, a short conversation with one tool call the harness plays, two
//! neighbours), the share switched through `PATCH /v1/config` with a reload and
//! read back, the timing and the flags, and a `503 engine_full` resent after
//! its `Retry-After` (#327: the HTTP API never queues, the retry is the
//! admission). CPU-only (ADR 0006): the fake's queue is a sleep, so what is
//! tested is the scenario's logic, not the scheduler.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use ignis_bench::overtake::{self, Options, Report, SceneRequest, FILE_CONTENT};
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
/// Each wait the retry tests allow: the fake says `Retry-After: 1`, as the
/// server does, and the policy bounds the wait to this.
const WAIT_CAP: Duration = Duration::from_millis(200);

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
    /// How many times a run the short neighbour is refused before it is served.
    refuse_neighbour_2: u32,
    /// How many times a run the conversation's second turn is refused.
    refuse_second_turn: u32,
    /// The refusals' `error.code`: `engine_full` is the full engine's.
    refusal_code: &'static str,
}

const GOOD: Knobs = Knobs {
    stretch: 1.0,
    others_wait: true,
    tool_call: true,
    take_patch: true,
    share_in_file: false,
    refuse_neighbour_2: 0,
    refuse_second_turn: 0,
    refusal_code: "engine_full",
};

struct Inner {
    share: u8,
    /// The share the server runs with once the file's key is removed.
    base_share: u8,
    switching: u32,
    /// Each `PATCH` of `model.overtake_share`; `None` removed the key.
    patches: Vec<Option<u8>>,
    requests: Vec<Value>,
    long_ready_at: Option<Instant>,
    /// This run's refusals so far, of neighbour 2 and of the second turn;
    /// a `PATCH`, which begins each run, clears them.
    refused: [u32; 2],
    /// Every refusal sent.
    refusals: u32,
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
    inner.refused = [0, 0];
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

/// The server's refusal of a request it cannot admit: a `503` with the
/// OpenAI error body and `Retry-After` (`api.rs`, `SubmitError::Full`).
fn refusal(code: &str) -> Response {
    let body = json!({ "error": {
        "message": "the engine cannot admit the request right now (all lanes in use); retry",
        "type": code, "code": code, "param": null,
    } });
    (StatusCode::SERVICE_UNAVAILABLE, [(header::RETRY_AFTER, "1")], Json(body)).into_response()
}

async fn completions(State(fake): State<Shared>, Json(body): Json<Value>) -> Response {
    let messages = body["messages"].as_array().expect("messages");
    let long = messages[0]["content"].as_array().is_some_and(|parts| parts.iter().any(|p| p["type"] == "image_url"));
    let tool_turn = messages.last().is_some_and(|m| m["role"] == "tool");
    let has_tools = body.get("tools").is_some();
    let neighbour_2 = messages[0]["content"].as_str().is_some_and(|text| text.starts_with("Neighbour 2:"));
    let (share, wait_until) = {
        let mut inner = fake.inner.lock().unwrap();
        let refuse = [(neighbour_2, fake.knobs.refuse_neighbour_2), (tool_turn, fake.knobs.refuse_second_turn)];
        for (slot, (this, times)) in refuse.into_iter().enumerate() {
            if this && inner.refused[slot] < times {
                inner.refused[slot] += 1;
                inner.refusals += 1;
                return refusal(fake.knobs.refusal_code);
            }
        }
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
        return sse(words("a long prompt answered")).into_response();
    }
    if share == 0 && fake.knobs.others_wait {
        if let Some(ready) = wait_until {
            tokio::time::sleep_until(ready.into()).await;
        }
    }
    tokio::time::sleep(WORK).await;
    if has_tools && !tool_turn && fake.knobs.tool_call {
        return sse(tool_call()).into_response();
    }
    sse(words("it prints a greeting")).into_response()
}

struct FakeServer {
    fake: Shared,
    url: String,
    _runtime: tokio::runtime::Runtime,
}

impl FakeServer {
    fn start(knobs: Knobs, share: u8) -> Self {
        let inner = Inner {
            share,
            base_share: share,
            switching: 0,
            patches: vec![],
            requests: vec![],
            long_ready_at: None,
            refused: [0, 0],
            refusals: 0,
        };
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

    fn refusals(&self) -> u32 {
        self.fake.inner.lock().unwrap().refusals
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

/// The refused requests of a run, in the scene's order, with their resends.
fn refused(run: &overtake::RunRecord) -> Vec<(SceneRequest, u32)> {
    run.refused.iter().map(|r| (r.request, r.retries)).collect()
}

#[test]
fn a_request_refused_engine_full_is_resent_after_its_retry_after_and_its_time_holds_the_wait() {
    // Two lanes: the short neighbour is refused twice a run, the conversation's
    // turn after the tool once (a neighbour took the lane between its turns).
    let server = FakeServer::start(Knobs { refuse_neighbour_2: 2, refuse_second_turn: 1, ..GOOD }, 20);
    let mut options = opts(&server);
    assert!(options.retry.max_retries > 0, "the scenario resends an engine_full by default");
    options.retry.max_wait = WAIT_CAP;
    let report = play(&options).unwrap();

    assert!(report.voids.is_empty(), "the retry is the admission, not a failure: {:?}", report.voids);
    assert_eq!(report.exit_code(), 0);
    assert_eq!(server.refusals(), 6, "three refusals a run");
    assert_eq!(server.requests().len(), 10, "each refused request served once, as in a run without refusals");
    for run in &report.runs {
        assert_eq!(refused(run), vec![(SceneRequest::ShortSecondTurn, 1), (SceneRequest::Neighbour2, 2)], "{run:?}");
        let (turn, neighbour) = (run.refused[0], run.refused[1]);
        // each wait is the Retry-After bounded to the cap, a lower bound
        assert!(neighbour.retry_wait_ms >= 2.0 * WAIT_CAP.as_millis() as f64 - 10.0, "{neighbour:?}");
        assert!(turn.retry_wait_ms >= WAIT_CAP.as_millis() as f64 - 10.0, "{turn:?}");
        // A time runs from the request's first send: the neighbour's holds its
        // waits, 390 ms or more, where from the attempt admitted it would be
        // the fake's 40 ms of work.
        let n2 = run.neighbour_ms[1].unwrap();
        assert!(n2 >= neighbour.retry_wait_ms, "{n2} holds {neighbour:?}");
        // the second turn's wait is in the full reply, past the first turn
        let (first, full) = (run.short_first_turn_ms.unwrap(), run.short_full_ms.unwrap());
        assert!(full - first >= turn.retry_wait_ms, "{full} - {first} holds {turn:?}");
    }
    let table = overtake::render(&report);
    let row = |label: &str| table.lines().find(|l| l.starts_with(label)).unwrap_or_else(|| panic!("{label}: {table}")).to_string();
    assert!(row("neighbour 2 (short)").matches("ms*").count() == 2, "both runs' times hold a wait: {table}");
    assert!(row("short conversation, full reply").contains("ms*"), "{table}");
    assert!(!row("  its first turn").contains('*'), "the first turn was not refused: {table}");
    assert!(!row("neighbour 1").contains('*'), "{table}");
    assert!(table.contains("neighbour 2 refused 2 times"), "{table}");
    assert!(table.contains("short conversation, second turn refused 1 time"), "{table}");
    assert!(table.contains("no flag"), "{table}");
    let json = serde_json::to_value(&report).unwrap();
    assert_eq!(json["runs"][0]["refused"][1]["request"], "neighbour_2", "{json}");
    assert_eq!(json["runs"][0]["refused"][1]["retries"], 2, "{json}");
    assert!(json["runs"][0]["refused"][1]["retry_wait_ms"].as_f64().is_some(), "{json}");
}

#[test]
fn a_request_the_server_never_admits_voids_the_scenario_its_refusals_recorded() {
    let server = FakeServer::start(Knobs { refuse_neighbour_2: u32::MAX, ..GOOD }, 20);
    let mut options = opts(&server);
    options.retry.max_wait = Duration::from_millis(20);
    options.retry.max_retries = 3;
    let report = play(&options).unwrap();

    assert_eq!(report.exit_code(), 1);
    assert!(report.flags.is_empty(), "a void run raises no flag: {:?}", report.flags);
    for run in &report.runs {
        assert_eq!(refused(run), vec![(SceneRequest::Neighbour2, 3)], "{run:?}");
        assert_eq!(run.neighbour_ms[1], None);
        assert!(run.neighbour_ms[0].is_some() && run.short_full_ms.is_some() && run.long_prefill_ms.is_some(), "the others are measured: {run:?}");
    }
    assert_eq!(server.refusals(), 8, "the first send and three resends, each run");
    let void = report.voids.iter().find(|v| v.starts_with("share 0: neighbour 2")).unwrap_or_else(|| panic!("{:?}", report.voids));
    assert!(void.contains("503") && void.contains("after 3 resends on engine_full"), "{void}");
    assert_eq!(server.patches(), vec![Some(0), Some(20), None], "the key is put back however the runs went");
}

#[test]
fn a_refusal_other_than_engine_full_is_not_resent_and_a_retry_max_of_0_resends_none() {
    let server = FakeServer::start(Knobs { refuse_neighbour_2: 1, refusal_code: "model_switching", ..GOOD }, 20);
    let report = play(&opts(&server)).unwrap();
    assert_eq!(report.exit_code(), 1);
    assert_eq!(server.refusals(), 2, "one a run, none resent");
    assert!(report.runs.iter().all(|run| run.refused.is_empty()), "{:?}", report.runs);
    assert!(report.voids.iter().any(|v| v.starts_with("share 0: neighbour 2") && v.contains("503") && !v.contains("resends")), "{:?}", report.voids);

    let server = FakeServer::start(Knobs { refuse_neighbour_2: 1, ..GOOD }, 20);
    let mut options = opts(&server);
    options.retry.max_retries = 0;
    let report = play(&options).unwrap();
    assert_eq!(report.exit_code(), 1, "off, an engine_full is a failed request as before");
    assert_eq!(server.refusals(), 2);
    assert!(report.runs.iter().all(|run| run.refused.is_empty()), "{:?}", report.runs);
}
