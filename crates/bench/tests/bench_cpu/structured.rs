//! The `structured` scenario end to end (#1005, spec #997) over the real HTTP
//! transport against an in-process fake server: the same JSON answer and tool
//! call asked free and held, alone and beside other requests, the server's
//! counters read around each cell, and a model that refuses what is held
//! (`model_unsupported`) reported with no figure, and the drafts the requests
//! beside a held one keep: flagged where a held request turns the rounds
//! beside it plain. CPU-only (ADR 0006): the fake's tokens are sleeps, so what
//! is tested is the scenario's logic.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use ignis_bench::structured::{self, Kind, Mode, Options};
use serde_json::{json, Value};

#[derive(Default)]
struct Counters {
    misses: u64,
    drafted: u64,
    accepted: u64,
}

struct Fake {
    /// The model serves nothing held: it refuses `response_format` and `strict`.
    unsupported: bool,
    /// A held request turns every round beside it plain: while one is in
    /// flight nothing drafts, the neighbours nor itself.
    loses_drafts: bool,
    /// The held requests in flight.
    held: AtomicUsize,
    requests: Mutex<Vec<Value>>,
    counters: Mutex<Counters>,
}

type Shared = Arc<Fake>;

fn sse(chunks: Vec<Value>) -> Response {
    let mut body = String::new();
    for chunk in chunks {
        body.push_str(&format!("data: {chunk}\n\n"));
    }
    body.push_str("data: [DONE]\n\n");
    ([(header::CONTENT_TYPE, "text/event-stream")], body).into_response()
}

fn text_chunks(tokens: &[&str]) -> Vec<Value> {
    let mut chunks: Vec<Value> = tokens.iter().map(|t| json!({ "choices": [{ "index": 0, "delta": { "content": t }, "finish_reason": null }] })).collect();
    chunks.push(json!({ "choices": [{ "index": 0, "delta": {}, "finish_reason": "stop" }] }));
    chunks.push(json!({ "choices": [], "usage": { "prompt_tokens": 50, "completion_tokens": tokens.len() } }));
    chunks
}

async fn completions(State(fake): State<Shared>, Json(body): Json<Value>) -> Response {
    let held_json = body.get("response_format").is_some();
    let tool = body.pointer("/tools/0/function");
    let held_tool = tool.is_some_and(|t| t["strict"] == true);
    if fake.unsupported && (held_json || held_tool) {
        let message = "response_format: structured output is not served by the fake";
        let error = json!({ "error": { "message": message, "type": "invalid_request_error", "code": "model_unsupported", "param": "response_format" } });
        return (StatusCode::BAD_REQUEST, Json(error)).into_response();
    }
    fake.requests.lock().unwrap().push(body.clone());
    let neighbour = body["messages"][0]["content"].as_str().is_some_and(|c| c.contains("printing press"));
    let held = held_json || held_tool;
    if held {
        fake.held.fetch_add(1, Ordering::SeqCst);
    }
    // Where a held request costs its neighbours their drafts it runs long, so
    // the moments between two of them, when a neighbour drafts again, are a
    // small part of the window.
    let millis = if fake.loses_drafts && held { 150 } else { 30 };
    tokio::time::sleep(Duration::from_millis(millis)).await;
    let plain = fake.loses_drafts && fake.held.load(Ordering::SeqCst) > 0;
    if held {
        fake.held.fetch_sub(1, Ordering::SeqCst);
    }
    if held || neighbour {
        let mut counters = fake.counters.lock().unwrap();
        counters.misses += u64::from(held);
        if !plain {
            counters.drafted += 10;
            counters.accepted += 7;
        }
    }
    if tool.is_some() {
        return sse(vec![
            json!({ "choices": [{ "index": 0, "delta": { "tool_calls": [{ "index": 0, "id": "c1", "type": "function",
                "function": { "name": "create_task", "arguments": "{\"title\":\"x\",\"priority\":\"high\",\"tags\":[]}" } }] }, "finish_reason": null }] }),
            json!({ "choices": [{ "index": 0, "delta": {}, "finish_reason": "tool_calls" }] }),
            json!({ "choices": [], "usage": { "prompt_tokens": 50, "completion_tokens": 20 } }),
        ]);
    }
    if body["messages"][0]["content"].as_str().is_some_and(|c| c.contains("JSON schema")) {
        let prefix = if held_json { "" } else { "Sure: " };
        let mut tokens = vec![prefix, "{\"title\":", "\"x\",", "\"priority\":", "\"low\",", "\"tasks\":", "[]}"];
        tokens.retain(|t| !t.is_empty());
        return sse(text_chunks(&tokens));
    }
    sse(text_chunks(&["a", "b", "c", "d", "e", "f"]))
}

async fn models() -> Json<Value> {
    Json(json!({ "object": "list", "data": [{ "id": "fake", "active": true }] }))
}

async fn config() -> Json<Value> {
    Json(json!({ "spec": { "qwen38": { "backend": "dflash2", "draft_tokens": 7 } }, "server": { "metrics": true } }))
}

async fn catalog() -> Json<Value> {
    Json(json!({ "data": [{ "family": "qwen38", "loaded": true }] }))
}

async fn metrics(State(fake): State<Shared>) -> String {
    let c = fake.counters.lock().unwrap();
    format!(
        "ignis_structured_misses_total{{type=\"json_schema\"}} {}\nignis_speculative_drafted_tokens_total {}\nignis_speculative_accepted_tokens_total {}\n",
        c.misses, c.drafted, c.accepted
    )
}

struct FakeServer {
    fake: Shared,
    url: String,
    _runtime: tokio::runtime::Runtime,
}

impl FakeServer {
    fn start(unsupported: bool) -> Self {
        Self::with(unsupported, false)
    }

    fn with(unsupported: bool, loses_drafts: bool) -> Self {
        let fake = Arc::new(Fake {
            unsupported,
            loses_drafts,
            held: AtomicUsize::new(0),
            requests: Mutex::new(vec![]),
            counters: Mutex::new(Counters::default()),
        });
        let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
        let app = Router::new()
            .route("/v1/models", get(models))
            .route("/v1/models/catalog", get(catalog))
            .route("/v1/config", get(config))
            .route("/metrics", get(metrics))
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

    fn options(&self) -> Options {
        let mut o = Options::new(&self.url);
        o.metrics = Some(self.url.clone());
        o.repeats = 2;
        o.neighbours = 1;
        o.neighbour_tokens = 6;
        o.entry_gap = Duration::from_millis(50);
        o
    }
}

#[test]
fn a_served_model_gets_the_four_asks_alone_and_beside_and_the_table_reads_them() {
    let server = FakeServer::start(false);
    let report = structured::run(&server.options()).unwrap();
    assert_eq!(report.exit_code(), 0, "{:?}", report.voids);
    assert_eq!(report.drafter, "dflash2 (7 drafts)");
    assert_eq!(report.label, "dflash2 (7 drafts)");
    assert_eq!(report.kinds.len(), 2);
    for kind in &report.kinds {
        assert_eq!(kind.cells.len(), 4, "free and held, alone and beside");
        for beside in [false, true] {
            assert!(kind.ratio(beside).is_some(), "{:?} beside={beside}", kind.kind);
            for mode in [Mode::Free, Mode::Held] {
                let cell = kind.cell(mode, beside).unwrap();
                assert_eq!((cell.requests, cell.parsed), (2, if kind.kind == Kind::JsonAnswer && mode == Mode::Free { 0 } else { 2 }), "{:?} {mode:?}", kind.kind);
                assert!(cell.tok_per_s.unwrap() > 0.0);
                assert_eq!(cell.neighbour_tok_per_s.is_some(), beside, "neighbours only beside");
            }
        }
    }
    // The held cells' own requests are what the fake counted as misses and drafts.
    let json = &report.kinds[0];
    let held_alone = json.cell(Mode::Held, false).unwrap();
    assert_eq!(held_alone.counters.unwrap().misses, 2.0);
    assert_eq!(json.cell(Mode::Free, false).unwrap().counters.unwrap().misses, 0.0);
    assert!((held_alone.acceptance().unwrap() - 0.7).abs() < 1e-9);
    // The held JSON answer carried the schema, the held tool was strict, the free ones neither.
    let requests = server.fake.requests.lock().unwrap().clone();
    assert!(requests.iter().any(|r| r["response_format"]["type"] == "json_schema"));
    assert!(requests.iter().any(|r| r.pointer("/tools/0/function/strict") == Some(&json!(true))));
    assert!(requests.iter().any(|r| r.pointer("/tools/0/function/strict") == Some(&json!(false))));
    let text = structured::render(&report);
    for needle in ["run `dflash2 (7 drafts)`", "JSON answer", "tool call", "alone", "beside", "held/free", "70.0%", "drafts kept beside the held request"] {
        assert!(text.contains(needle), "{needle}: {text}");
    }
    // The held JSON answer asked the server to describe no schema of its own.
    assert!(requests.iter().any(|r| r["response_format"]["type"] == "json_schema" && r["ignis_describe_schema"] == false));
    // Beside a held request its neighbours kept their drafts: no flag.
    assert!(report.flags.is_empty(), "{:?}", report.flags);
    assert!(report.kinds.iter().all(|k| k.drafts_kept().is_some()), "{text}");
}

/// A held request that turns the rounds beside it plain leaves its
/// neighbours no drafts while it runs, and the run says so: a flag per kind,
/// exit 2.
#[test]
fn drafts_lost_beside_a_held_request_flag_the_run() {
    let server = FakeServer::with(false, true);
    let mut o = server.options();
    o.repeats = 4;
    o.neighbours = 2;
    let report = structured::run(&o).unwrap();
    assert!(report.voids.is_empty(), "{:?}", report.voids);
    let text = structured::render(&report);
    assert_eq!(report.flags.len(), 2, "both kinds lost their drafts: {:?}\n{text}", report.flags);
    assert_eq!(report.exit_code(), 2);
    assert!(text.contains("FLAG: JSON answer: beside the held request"), "{text}");
}

#[test]
fn the_run_label_names_the_table_and_the_drafter_stays_the_servers() {
    let server = FakeServer::start(false);
    let mut o = server.options();
    o.label = Some("dflash2-7".to_string());
    o.repeats = 1;
    o.neighbours = 0;
    let report = structured::run(&o).unwrap();
    let text = structured::render(&report);
    assert!(text.starts_with("structured output, run `dflash2-7`: drafter dflash2 (7 drafts)"), "{text}");
}

#[test]
fn a_model_that_refuses_what_is_held_is_reported_with_no_figure_and_exit_3() {
    let server = FakeServer::start(true);
    let report = structured::run(&server.options()).unwrap();
    assert!(report.nothing_served());
    assert_eq!(report.exit_code(), 3);
    assert!(report.kinds.iter().all(|k| k.cells.is_empty() && k.unsupported.as_deref().is_some_and(structured::is_unsupported)));
    let text = structured::render(&report);
    assert!(text.contains("does not serve structured output: no figure"), "{text}");
    assert!(!text.contains("held/free"), "{text}");
    // Only the two probes went out: nothing was measured.
    assert!(server.fake.requests.lock().unwrap().is_empty());
}
