//! OpenAI-compatible HTTP surface (server-01): end-to-end tests that drive
//! the real axum router against a mock-compute engine (CPU-only, ADR 0006 —
//! the deterministic `MockCompute` stands in for the kernel leaf).
//!
//! Covers the three v1 endpoints + their error paths:
//! - `GET /v1/models` — the loaded model.
//! - `POST /v1/chat/completions` — non-streaming + streaming (SSE).
//! - `POST /v1/responses` — the OpenAI responses API (`responses_http.rs` pins its events).

use std::sync::Arc;
use std::time::Duration;

use axum::body::{to_bytes, Body};
use axum::http::Request;
use tower::ServiceExt;

use ignis_core::mock::{GateController, GatedCompute, MockCompute};
use ignis_core::{Compute, ConcreteScheduler, RequestId, SchedulerConfig};
use ignis_server::deadline::TimeoutReply;
use ignis_server::engine::Engine;
use ignis_server::instruction::{DeveloperMessagePolicy, InstructionPolicy, SystemMessagePolicy};
use ignis_server::template::{
    ChatMessage, RenderedPrompt, SimpleTemplateProvider, TemplateProvider, TemplateRejection,
};
use ignis_server::Server;

use crate::support;
use crate::failing_prefill;
use failing_prefill::FailingPrefill;
use crate::lanes;
use lanes::{the_only_lane_admits_a_new_request, ReleaseObservedCompute};
use support::nudge;

const MODEL: &str = "test-model";

/// A live harness: the real axum router over a mock-compute engine. The
/// engine's model thread (GitHub #69) was already spawned when it was
/// constructed — nothing else to start here.
struct Harness {
    app: axum::Router,
}

/// Build a harness over `compute` with a given completion timeout, a passed
/// one answered as `reply` says (shared by [`harness_over`] and
/// [`harness_gated_with_timeout`] — every harness bottoms out here so a
/// timeout-specific test never has to hand-assemble the
/// scheduler/engine/server chain itself).
fn harness_over_with_timeout(compute: Arc<dyn Compute>, timeout: Duration, reply: TimeoutReply) -> Harness {
    let scheduler = ConcreteScheduler::with_config(
        SchedulerConfig {
            model: MODEL.into(),
            ..SchedulerConfig::default()
        },
        compute,
    );
    let server = Server::new(
        Engine::new(Box::new(scheduler)),
        Box::new(SimpleTemplateProvider),
    )
    .with_request_timeout(timeout)
    .with_timeout_reply(reply)
    .with_seedless_seed(0);
    Harness { app: server.app() }
}

fn harness_over(compute: Arc<dyn Compute>) -> Harness {
    harness_over_with_timeout(compute, Duration::from_secs(5), TimeoutReply::default())
}

fn harness() -> Harness {
    harness_over(Arc::new(MockCompute::new()))
}

/// A template failure at the provider seam. Its HTTP test proves the request
/// is refused before the engine can admit an empty or mis-rendered prompt.
struct RejectingTemplateProvider;

impl TemplateProvider for RejectingTemplateProvider {
    fn apply_chat_template(
        &self,
        _messages: &[ChatMessage],
        _options: &ignis_server::thinking::ThinkingOptions,
        _tools: &[serde_json::Value],
    ) -> Result<RenderedPrompt, TemplateRejection> {
        Err(TemplateRejection {
            code: "render_failed",
            message: "unknown message role 'bogus'".to_owned(),
        })
    }

    fn render_tokens(&self, tokens: &[u32]) -> String {
        SimpleTemplateProvider.render_tokens(tokens)
    }

    fn thinking_capabilities(&self) -> ignis_server::thinking::ThinkingCapabilities {
        SimpleTemplateProvider.thinking_capabilities()
    }

    fn token_decoder(&self) -> Box<dyn ignis_server::decoder::TokenDecoder> {
        SimpleTemplateProvider.token_decoder()
    }
}

fn rejecting_template_harness() -> Harness {
    let scheduler = ConcreteScheduler::with_config(
        SchedulerConfig {
            model: MODEL.into(),
            ..SchedulerConfig::default()
        },
        Arc::new(MockCompute::new()),
    );
    let server = Server::new(Engine::new(Box::new(scheduler)), Box::new(RejectingTemplateProvider)).with_seedless_seed(0);
    Harness { app: server.app() }
}

/// A harness whose compute is gated (GitHub #69): lets a test hold one
/// decode step open deterministically, to prove an unrelated concurrent
/// request is never held up by it (ADR 0006 — no sleeps).
fn harness_gated() -> (Harness, Arc<GatedCompute>, GateController) {
    let (gated, controller) = GatedCompute::new(Arc::new(MockCompute::new()));
    let h = harness_over(gated.clone() as Arc<dyn Compute>);
    (h, gated, controller)
}

/// [`harness_gated`] with a shorter completion timeout, answered with the
/// `504` (`server.timeout_reply: error`, ADR 0058) — for a test that needs
/// the timeout to actually fire, without waiting out the default 5 s.
fn harness_gated_with_timeout(timeout: Duration) -> (Harness, Arc<GatedCompute>, GateController) {
    let (gated, controller) = GatedCompute::new(Arc::new(MockCompute::new()));
    let h = harness_over_with_timeout(gated.clone() as Arc<dyn Compute>, timeout, TimeoutReply::Error);
    (h, gated, controller)
}

/// The token the seed-0 mock emits for request `id` at decode step `i`
/// (the mock's deterministic contract — used to pin the exact content).
fn mock_tokens(id: u64, n: u32) -> Vec<u32> {
    let mock = MockCompute::new();
    (0..n).map(|i| mock.token_for(id, i)).collect()
}

/// Render a token stream exactly as the built-in template does (decimal
/// id per token, space-joined).
fn rendered(tokens: &[u32]) -> String {
    SimpleTemplateProvider.render_tokens(tokens)
}

/// Make one request against the router, returning (status, body-as-string).
async fn call(
    app: &axum::Router,
    method: &str,
    path: &str,
    body: Option<serde_json::Value>,
) -> (u16, String) {
    let body_bytes = match body {
        Some(v) => v.to_string().into_bytes(),
        None => Vec::new(),
    };
    let req = Request::builder()
        .method(method)
        .uri(path)
        .header("content-type", "application/json")
        .body(Body::from(body_bytes))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status().as_u16();
    let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

// ── GET /v1/models ────────────────────────────────────────────────────────

#[tokio::test]
async fn list_models_returns_the_loaded_model() {
    let h = harness();
    let (status, body) = call(&h.app, "GET", "/v1/models", None).await;
    assert_eq!(status, 200, "models should be 200: {body}");
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["object"], "list");
    assert_eq!(v["data"][0]["id"], MODEL, "the loaded model id");
    assert_eq!(v["data"][0]["object"], "model");
    assert_eq!(
        v["data"][0]["max_model_len"],
        SchedulerConfig::default().max_sequence_tokens,
        "the per-sequence context the scheduler enforces"
    );
}

// ── POST /v1/chat/completions (non-streaming) ────────────────────────────

#[tokio::test]
async fn chat_completions_non_streaming_returns_the_completion() {
    let h = harness();
    let req = serde_json::json!({
        "model": MODEL,
        "messages": [
            { "role": "user", "content": "hello world" },
            { "role": "assistant", "content": "hi" }
        ],
        "max_tokens": 4,
        "stream": false
    });
    let (status, body) = call(&h.app, "POST", "/v1/chat/completions", Some(req)).await;
    assert_eq!(status, 200, "chat should be 200: {body}");
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["object"], "chat.completion");
    assert_eq!(v["model"], MODEL);
    // The mock has no real EOS token, so hitting the request's `max_tokens`
    // reports `length` (not `stop`) — GitHub #61 / P1-25's finish_reason.
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    // The exact token stream the mock produced for request 0 (4 steps) —
    // pins that tokens flowed scheduler → engine → template → HTTP.
    let expected = rendered(&mock_tokens(0, 4));
    assert_eq!(v["choices"][0]["message"]["content"], expected);
    assert_eq!(v["usage"]["completion_tokens"], 4);
}

#[tokio::test]
async fn a_template_refusal_is_a_400_before_admission() {
    let h = rejecting_template_harness();
    let req = serde_json::json!({
        "model": MODEL,
        "messages": [{ "role": "user", "content": "hello" }]
    });
    let (status, body) = call(&h.app, "POST", "/v1/chat/completions", Some(req)).await;
    assert_eq!(status, 400, "{body}");
    let body: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["code"], "render_failed");
    assert!(body["error"]["message"].as_str().unwrap().contains("bogus"));
}

#[tokio::test]
async fn an_unknown_role_is_a_400_before_admission() {
    let h = harness();
    for role in ["bogus", "Developer"] {
        let req = serde_json::json!({
            "model": MODEL,
            "messages": [
                { "role": "user", "content": "first" },
                { "role": role, "content": "hello" }
            ]
        });
        let (status, body) = call(&h.app, "POST", "/v1/chat/completions", Some(req)).await;
        assert_eq!(status, 400, "{body}");
        let body: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(body["error"]["code"], "invalid_role");
        assert!(body["error"]["message"].as_str().unwrap().contains(role));
        assert!(body["error"]["message"].as_str().unwrap().contains("index 1"));
    }
}

/// A template double that records the messages it was handed (GitHub #209):
/// what the instruction policies deliver is what a provider renders.
#[derive(Default)]
struct RecordingTemplate {
    seen: std::sync::Mutex<Vec<Vec<(String, String)>>>,
}

impl TemplateProvider for RecordingTemplate {
    fn apply_chat_template(
        &self,
        messages: &[ChatMessage],
        options: &ignis_server::thinking::ThinkingOptions,
        tools: &[serde_json::Value],
    ) -> Result<RenderedPrompt, TemplateRejection> {
        let shape = messages.iter().map(|m| (m.role.clone(), m.content.text())).collect();
        self.seen.lock().unwrap().push(shape);
        SimpleTemplateProvider.apply_chat_template(messages, options, tools)
    }

    fn render_tokens(&self, tokens: &[u32]) -> String {
        SimpleTemplateProvider.render_tokens(tokens)
    }

    fn thinking_capabilities(&self) -> ignis_server::thinking::ThinkingCapabilities {
        SimpleTemplateProvider.thinking_capabilities()
    }

    fn token_decoder(&self) -> Box<dyn ignis_server::decoder::TokenDecoder> {
        SimpleTemplateProvider.token_decoder()
    }
}

fn policy_harness(policy: InstructionPolicy) -> (Harness, Arc<RecordingTemplate>) {
    let scheduler = ConcreteScheduler::with_config(
        SchedulerConfig {
            model: MODEL.into(),
            ..SchedulerConfig::default()
        },
        Arc::new(MockCompute::new()),
    );
    let template = Arc::new(RecordingTemplate::default());
    let server = Server::new(Engine::new(Box::new(scheduler)), Box::new(support::SharedTemplate(template.clone())))
        .with_instruction_policy(policy)
        .with_seedless_seed(0);
    (Harness { app: server.app() }, template)
}

#[tokio::test]
async fn by_default_a_leading_system_run_joins_and_a_developer_stays_in_place() {
    let (h, template) = policy_harness(InstructionPolicy::default());
    let req = serde_json::json!({
        "model": MODEL,
        "max_tokens": 1,
        "messages": [
            { "role": "system", "content": "agent prompt" },
            { "role": "system", "content": "hook line" },
            { "role": "user", "content": "first" },
            { "role": "developer", "content": "be terse" },
            { "role": "user", "content": "second" }
        ]
    });
    for path in ["/v1/chat/completions", "/v1/responses"] {
        let mut req = req.clone();
        if path == "/v1/responses" {
            req["input"] = req.as_object_mut().unwrap().remove("messages").unwrap();
        }
        let (status, body) = call(&h.app, "POST", path, Some(req)).await;
        assert_eq!(status, 200, "{path}: {body}");
    }
    let expected: Vec<(String, String)> = [
        ("system", "agent prompt

hook line"),
        ("user", "first"),
        ("system", "be terse"),
        ("user", "second"),
    ]
    .iter()
    .map(|(r, t)| (r.to_string(), t.to_string()))
    .collect();
    assert_eq!(*template.seen.lock().unwrap(), [expected.clone(), expected]);
}

#[tokio::test]
async fn strict_refuses_a_system_message_that_is_not_first_naming_its_index() {
    let policy = InstructionPolicy { system: SystemMessagePolicy::Strict, ..InstructionPolicy::default() };
    let (h, template) = policy_harness(policy);
    let req = serde_json::json!({
        "model": MODEL,
        "messages": [
            { "role": "system", "content": "agent prompt" },
            { "role": "system", "content": "hook line" },
            { "role": "user", "content": "first" }
        ]
    });
    let (status, body) = call(&h.app, "POST", "/v1/chat/completions", Some(req)).await;
    assert_eq!(status, 400, "{body}");
    let body: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["code"], "system_message_position");
    assert!(body["error"]["message"].as_str().unwrap().contains("index 1"), "{body}");
    assert!(template.seen.lock().unwrap().is_empty(), "refused before any render");
}

#[tokio::test]
async fn reject_and_one_after_system_refuse_a_misplaced_developer_message() {
    for developer in [DeveloperMessagePolicy::Reject, DeveloperMessagePolicy::OneAfterSystem] {
        let (h, _template) = policy_harness(InstructionPolicy { developer, ..InstructionPolicy::default() });
        let req = serde_json::json!({
            "model": MODEL,
            "messages": [
                { "role": "system", "content": "agent prompt" },
                { "role": "user", "content": "first" },
                { "role": "developer", "content": "be terse" }
            ]
        });
        let (status, body) = call(&h.app, "POST", "/v1/chat/completions", Some(req)).await;
        assert_eq!(status, 400, "{developer:?}: {body}");
        let body: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(body["error"]["code"], "developer_message_position", "{developer:?}");
        assert!(body["error"]["message"].as_str().unwrap().contains("index 2"), "{body}");
    }
}

#[tokio::test]
async fn an_instruction_message_carrying_media_is_still_refused() {
    let (h, _template) = policy_harness(InstructionPolicy::default());
    for role in ["system", "developer"] {
        let req = serde_json::json!({
            "model": MODEL,
            "messages": [
                { "role": role, "content": [
                    { "type": "text", "text": "look" },
                    { "type": "image_url", "image_url": { "url": "https://example.com/a.png" } }
                ] },
                { "role": "user", "content": "first" }
            ]
        });
        let (status, body) = call(&h.app, "POST", "/v1/chat/completions", Some(req)).await;
        assert_eq!(status, 400, "{role}: {body}");
        let body: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(body["error"]["code"], "invalid_media", "{role}");
        assert!(body["error"]["message"].as_str().unwrap().contains(role), "{body}");
    }
}

#[tokio::test]
async fn a_zero_token_prompt_is_refused_before_admission() {
    let h = harness();
    let req = serde_json::json!({
        "model": MODEL,
        "messages": [{ "role": "user", "content": "   " }]
    });
    let (status, body) = call(&h.app, "POST", "/v1/chat/completions", Some(req)).await;
    assert_eq!(status, 400, "{body}");
    let body: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(body["error"]["code"], "render_failed");
    assert!(body["error"]["message"].as_str().unwrap().contains("empty prompt"));
}

// ── POST /v1/chat/completions (streaming / SSE) ──────────────────────────

#[tokio::test]
async fn chat_completions_streaming_emits_chunks_then_done() {
    let h = harness();
    let req = serde_json::json!({
        "model": MODEL,
        "messages": [{ "role": "user", "content": "hello" }],
        "max_tokens": 3,
        "stream": true
    });
    let (status, body) = call(&h.app, "POST", "/v1/chat/completions", Some(req)).await;
    assert_eq!(status, 200, "streaming chat should be 200: {body}");

    // Parse the SSE stream: the `data:` lines (JSON chunks, then [DONE]).
    let data_lines: Vec<String> = body
        .lines()
        .filter_map(|l| l.strip_prefix("data:").map(|s| s.trim().to_string()))
        .collect();
    // The terminal marker is the last data line.
    assert_eq!(data_lines.last().map(|s| s.as_str()), Some("[DONE]"));
    let chunks: Vec<serde_json::Value> = data_lines
        .iter()
        .filter(|l| l.as_str() != "[DONE]")
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    // Up to 3 token chunks — tokens the reader finds already waiting go out
    // as one (GitHub #282 follow-up) — then 1 final finish-reason chunk. No
    // `stream_options` was sent, so no trailing usage chunk (OpenAI only
    // sends it opt-in).
    let deltas = chunks.iter().take_while(|c| c["choices"][0]["finish_reason"].is_null()).count();
    assert!((1..=3).contains(&deltas), "{body}");
    assert_eq!(chunks.len(), deltas + 1, "the token chunks + final chunk: {body}");
    // The final chunk: finish_reason set, empty delta. The mock has no
    // real EOS, so hitting `max_tokens` reports `length` (GitHub #61).
    assert_eq!(chunks[deltas]["choices"][0]["finish_reason"], "length");
    // The token sequence, re-rendered, matches the built-in template —
    // plain concatenation now that each delta carries its own separator
    // (story 24: streaming and non-streaming agree by construction), and
    // the mock's exact token ids (request 0).
    let expected_tokens = mock_tokens(0, 3);
    let streamed_content: String = chunks.iter().take(deltas)
        .map(|c| c["choices"][0]["delta"]["content"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(streamed_content, rendered(&expected_tokens));
}

/// GitHub #296 — an engine error on a stream is an OpenAI error chunk, not a
/// `finish_reason` OpenAI does not define: the status is already 200 when
/// prefill fails, so the error chunk is the one thing a client (the AI SDK's
/// OpenAI-compatible provider, among others) reads as a failed request
/// rather than a finish it does not recognise and retries.
#[tokio::test]
async fn a_streaming_engine_error_is_an_error_chunk_then_done() {
    let h = harness_over(Arc::new(FailingPrefill(MockCompute::new())));
    let req = serde_json::json!({
        "model": MODEL,
        "messages": [{ "role": "user", "content": "hello" }],
        "max_tokens": 3,
        "stream": true,
        "stream_options": { "include_usage": true }
    });
    let (status, body) = call(&h.app, "POST", "/v1/chat/completions", Some(req)).await;
    assert_eq!(status, 200, "the stream had begun: {body}");
    let data_lines: Vec<String> = body
        .lines()
        .filter_map(|l| l.strip_prefix("data:").map(|s| s.trim().to_string()))
        .collect();
    assert_eq!(data_lines.len(), 2, "the error chunk, then [DONE]: {body}");
    assert_eq!(data_lines[1], "[DONE]");
    let error: serde_json::Value = serde_json::from_str(&data_lines[0]).unwrap();
    assert_eq!(error["error"]["type"], "engine_error", "{body}");
    assert_eq!(error["error"]["code"], "engine_error", "{body}");
    assert!(error["error"]["message"].as_str().is_some_and(|m| !m.is_empty()), "{body}");
    assert!(error.get("choices").is_none(), "no finish chunk rides with it: {body}");
}

#[tokio::test]
async fn chat_completions_streaming_with_include_usage_appends_a_usage_chunk() {
    let h = harness();
    let req = serde_json::json!({
        "model": MODEL,
        "messages": [{ "role": "user", "content": "hello" }],
        "max_tokens": 3,
        "stream": true,
        "stream_options": { "include_usage": true }
    });
    let (status, body) = call(&h.app, "POST", "/v1/chat/completions", Some(req)).await;
    assert_eq!(status, 200, "streaming chat should be 200: {body}");

    let data_lines: Vec<String> = body
        .lines()
        .filter_map(|l| l.strip_prefix("data:").map(|s| s.trim().to_string()))
        .collect();
    assert_eq!(data_lines.last().map(|s| s.as_str()), Some("[DONE]"));
    let chunks: Vec<serde_json::Value> = data_lines
        .iter()
        .filter(|l| l.as_str() != "[DONE]")
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    // Up to 3 token chunks (see the test above) + 1 final finish-reason
    // chunk + 1 trailing usage chunk.
    let deltas = chunks.iter().take_while(|c| c["choices"][0]["finish_reason"].is_null()).count();
    assert!((1..=3).contains(&deltas), "{body}");
    assert_eq!(chunks.len(), deltas + 2, "the token chunks + final chunk + usage chunk: {body}");
    assert_eq!(chunks[deltas]["choices"][0]["finish_reason"], "length");
    // The trailing usage chunk: empty choices, populated usage — sent
    // right before `[DONE]` (OpenAI's summary chunk, opt-in via
    // `stream_options.include_usage`).
    let usage = &chunks[deltas + 1];
    assert_eq!(usage["choices"], serde_json::json!([]));
    assert_eq!(usage["usage"]["completion_tokens"], 3);
    assert_eq!(
        usage["usage"]["total_tokens"],
        usage["usage"]["prompt_tokens"].as_u64().unwrap() + 3
    );
}

/// A one-lane engine (`max_in_flight` 1) behind a gated compute that reports
/// each request the scheduler releases: what a test needs to prove a request
/// it stopped reading gives its lane back. A passed deadline is answered as
/// `reply` says.
fn one_lane_gated(timeout: Duration, reply: TimeoutReply) -> (axum::Router, Arc<GatedCompute>, GateController, std::sync::mpsc::Receiver<RequestId>) {
    let (released_tx, released_rx) = std::sync::mpsc::sync_channel(1);
    let observed = Arc::new(ReleaseObservedCompute {
        inner: MockCompute::new(),
        released: released_tx,
    });
    let (gated, controller) = GatedCompute::new(observed as Arc<dyn Compute>);
    let scheduler = ConcreteScheduler::with_config(
        SchedulerConfig {
            model: MODEL.into(),
            max_in_flight: 1,
            ..SchedulerConfig::default()
        },
        gated.clone() as Arc<dyn Compute>,
    );
    let server = Server::new(
        Engine::new(Box::new(scheduler)),
        Box::new(SimpleTemplateProvider),
    )
    .with_request_timeout(timeout)
    .with_timeout_reply(reply)
    .with_seedless_seed(0);
    (server.app(), gated, controller, released_rx)
}

#[tokio::test]
async fn dropping_a_streaming_response_cancels_the_request_and_releases_its_slot() {
    // The stream's deadline (`server.stream_timeout`) is far past this test.
    let (app, gated, controller, released_rx) = one_lane_gated(Duration::from_secs(60), TimeoutReply::default());

    gated.arm();
    let first = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::json!({
                "model": MODEL,
                "messages": [{ "role": "user", "content": "keep decoding" }],
                // Long enough to still be decoding at the drop; prompt +
                // this stays inside the 8192-token sequence limit (#166).
                "max_tokens": 4096,
                "stream": true
            })
            .to_string(),
        ))
        .unwrap();
    let first_response = app.clone().oneshot(first).await.unwrap();
    assert_eq!(first_response.status(), 200);
    let first_body = first_response.into_body();
    controller.wait_entered();
    // If disconnect does not cancel the request, its next decode step will
    // enter this second gate and it cannot reach lifecycle release.
    gated.arm();

    // Dropping the live HTTP body is the transport-level cancellation signal.
    drop(first_body);
    controller.release();
    released_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("disconnecting the SSE client must release its scheduler request");

    the_only_lane_admits_a_new_request(&app, MODEL, &controller).await;
}

/// How the client of a non-streaming completion stops waiting for it.
#[derive(Clone, Copy, Debug)]
enum Abandon {
    /// The completion outlives `--server-request-timeout`: the client gets
    /// what it generated, cut (`partial`, ADR 0058), or a 504 (`error`).
    Timeout(TimeoutReply),
    /// The client goes away before the answer: its handler is dropped.
    Disconnect,
}

/// GitHub #327: a non-streaming completion nobody waits for any more is
/// cancelled in the engine, as a dropped streaming response is
/// ([`dropping_a_streaming_response_cancels_the_request_and_releases_its_slot`]).
/// Left running, it holds its lane to its last token: with one lane, the
/// client's retry of the 504 meets `503 engine_full` until the orphan ends —
/// how a single sequential agent client logged 24 retries in an external
/// SWE run (fakoli/anvil-serving#660). So does the partial answer a passed
/// deadline gives by default (ADR 0058).
async fn check_an_abandoned_completion_releases_its_lane(abandon: Abandon, stop: Option<&str>) {
    // A disconnect gets a deadline it cannot race: the abort, not the
    // deadline, must be what leaves the request.
    let (timeout, reply) = match abandon {
        Abandon::Timeout(reply) => (Duration::from_secs(1), reply),
        Abandon::Disconnect => (Duration::from_secs(600), TimeoutReply::default()),
    };
    let (app, gated, controller, released_rx) = one_lane_gated(timeout, reply);

    gated.arm();
    let mut first = serde_json::json!({
        "model": MODEL,
        "messages": [{ "role": "user", "content": "keep decoding" }],
        "max_tokens": 4096,
        "stream": false
    });
    if let Some(stop) = stop {
        // Never produced: the request runs the stop-sequence pipeline
        // (`collect_answer`) without ending at one.
        first["stop"] = serde_json::json!([stop]);
    }
    let client = {
        let app = app.clone();
        tokio::spawn(async move { call(&app, "POST", "/v1/chat/completions", Some(first)).await })
    };
    controller.wait_entered();
    // Left running, the request's next decode step enters this second gate
    // and never reaches its release.
    gated.arm();
    match abandon {
        Abandon::Timeout(TimeoutReply::Partial) => {
            let (status, body) = client.await.unwrap();
            let v: serde_json::Value = serde_json::from_str(&body).unwrap();
            assert_eq!((status, &v["choices"][0]["finish_reason"]), (200, &serde_json::json!("length")), "the held completion must be cut: {body}");
        }
        Abandon::Timeout(TimeoutReply::Error) => {
            let (status, body) = client.await.unwrap();
            assert_eq!(status, 504, "the held completion must time out: {body}");
        }
        Abandon::Disconnect => {
            client.abort();
            assert!(client.await.unwrap_err().is_cancelled(), "the client must have gone before the answer");
        }
    }
    controller.release();
    released_rx.recv_timeout(Duration::from_secs(5)).unwrap_or_else(|_| {
        panic!("{abandon:?}, stop {stop:?}: the completion nobody waits for still holds its lane")
    });

    // The client's retry no longer meets `engine_full`.
    the_only_lane_admits_a_new_request(&app, MODEL, &controller).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_timed_out_completion_releases_its_lane() {
    check_an_abandoned_completion_releases_its_lane(Abandon::Timeout(TimeoutReply::Partial), None).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_timed_out_completion_with_a_stop_sequence_releases_its_lane() {
    check_an_abandoned_completion_releases_its_lane(Abandon::Timeout(TimeoutReply::Partial), Some("zzz")).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_timed_out_completion_answered_with_a_504_releases_its_lane() {
    check_an_abandoned_completion_releases_its_lane(Abandon::Timeout(TimeoutReply::Error), None).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_timed_out_completion_with_a_stop_sequence_answered_with_a_504_releases_its_lane() {
    check_an_abandoned_completion_releases_its_lane(Abandon::Timeout(TimeoutReply::Error), Some("zzz")).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_abandoned_completion_releases_its_lane() {
    check_an_abandoned_completion_releases_its_lane(Abandon::Disconnect, None).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_abandoned_completion_with_a_stop_sequence_releases_its_lane() {
    check_an_abandoned_completion_releases_its_lane(Abandon::Disconnect, Some("zzz")).await;
}

/// The mock's scheduler with no room: every submission is refused `Full`,
/// as one with every lane in use is — without holding a lane, so the model
/// thread stays free to answer.
struct NoRoom(ConcreteScheduler);

impl ignis_core::Scheduler for NoRoom {
    fn share_request_ids(&mut self, ids: ignis_core::RequestIds) {
        self.0.share_request_ids(ids)
    }
    fn submit(&mut self, _: ignis_core::RequestInput, _: ignis_core::RequestClass) -> Result<RequestId, ignis_core::SubmitError> {
        Err(ignis_core::SubmitError::Full)
    }
    fn cancel(&mut self, request: RequestId) -> bool {
        self.0.cancel(request)
    }
    fn advance(&mut self) -> Vec<ignis_core::SchedEvent> {
        self.0.advance()
    }
    fn is_idle(&self) -> bool {
        self.0.is_idle()
    }
    fn model_id(&self) -> &str {
        self.0.model_id()
    }
    fn max_sequence_tokens(&self) -> u32 {
        self.0.max_sequence_tokens()
    }
    fn mode(&self) -> ignis_core::EngineMode {
        self.0.mode()
    }
    fn occupancy(&self) -> ignis_core::Occupancy {
        self.0.occupancy()
    }
}

/// GitHub #327: with every lane in use, HTTP refuses at once (only the
/// Responses WebSocket mode queues) and says when to ask again — on chat
/// completions and on `/v1/responses` alike.
#[tokio::test]
async fn a_full_engine_answers_503_engine_full_with_retry_after() {
    let scheduler = ConcreteScheduler::with_config(
        SchedulerConfig { model: MODEL.into(), ..SchedulerConfig::default() },
        Arc::new(MockCompute::new()),
    );
    let server = Server::new(Engine::new(Box::new(NoRoom(scheduler))), Box::new(SimpleTemplateProvider)).with_seedless_seed(0);
    let app = server.app();
    let refused = [
        ("/v1/chat/completions", serde_json::json!({ "model": MODEL, "messages": [{ "role": "user", "content": "hi" }], "max_tokens": 1 })),
        ("/v1/chat/completions", serde_json::json!({ "model": MODEL, "messages": [{ "role": "user", "content": "hi" }], "max_tokens": 1, "stream": true })),
        ("/v1/responses", serde_json::json!({ "model": MODEL, "input": "hi", "max_output_tokens": 1 })),
    ];
    for (path, body) in refused {
        let request = Request::builder()
            .method("POST")
            .uri(path)
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let response = app.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), 503, "{path} {body}");
        assert_eq!(response.headers()[axum::http::header::RETRY_AFTER], "1", "{path} {body}");
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let error: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            (&error["error"]["type"], &error["error"]["code"]),
            (&serde_json::json!("engine_full"), &serde_json::json!("engine_full")),
            "{path} {body}"
        );
    }
}

/// The mock's scheduler, except that it never runs what it takes: what it
/// admits stays in flight, a cancel included (the release is the next
/// advance's). Idle to the model thread, which stays free to refuse.
struct NeverRuns(ConcreteScheduler);

impl ignis_core::Scheduler for NeverRuns {
    fn share_request_ids(&mut self, ids: ignis_core::RequestIds) {
        self.0.share_request_ids(ids)
    }
    fn submit(&mut self, input: ignis_core::RequestInput, class: ignis_core::RequestClass) -> Result<RequestId, ignis_core::SubmitError> {
        self.0.submit(input, class)
    }
    fn cancel(&mut self, request: RequestId) -> bool {
        self.0.cancel(request)
    }
    fn advance(&mut self) -> Vec<ignis_core::SchedEvent> {
        Vec::new()
    }
    fn is_idle(&self) -> bool {
        true
    }
    fn model_id(&self) -> &str {
        self.0.model_id()
    }
    fn max_sequence_tokens(&self) -> u32 {
        self.0.max_sequence_tokens()
    }
    fn mode(&self) -> ignis_core::EngineMode {
        self.0.mode()
    }
    fn occupancy(&self) -> ignis_core::Occupancy {
        self.0.occupancy()
    }
}

/// Wait until the telemetry consumer counts `n` requests in flight: it has
/// read the clock for every fact before them.
async fn in_flight_seen(engine: &Engine, n: u32) {
    for _ in 0..500 {
        let c = engine.interval_counters();
        if c.waiting + c.prefilling + c.running == n {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("the telemetry consumer never counted {n} in flight");
}

/// GitHub #327: `Retry-After` is when a lane is expected to free — the
/// oldest request in flight plus how long requests have held a lane — in
/// whole seconds, clamped to 1..=59, plus a one-second margin. Request A
/// holds a lane 200 s (then is cancelled, its slot kept: nothing runs), B is
/// in since 210 s, so a lane is expected free at 410 s; past it, B is
/// overdue and a lane is expected one more hold from now, but at most 15 s
/// (the 200 s hold already proved wrong for B).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_full_engine_says_when_a_lane_is_expected_free() {
    check_retry_after(200_000, 210_000, &[(211_000, "60"), (405_500, "6"), (409_999, "2"), (410_000, "16"), (500_000, "16")]).await;
}

/// A request in flight longer than requests have held a lane is overdue:
/// the lane is expected one hold from now, not now (the 5090's smoke run of
/// 2026-10-17 said `1` to a stream with 6.5 s still to go). A holds 4 s, B
/// is in since 10 s: free at 14 s, then 4 s from whenever a refusal asks,
/// a hold under the 15 s an overdue estimate is capped at.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_overdue_request_puts_the_lane_one_hold_from_now() {
    check_retry_after(4_000, 10_000, &[(13_500, "2"), (14_000, "5"), (60_000, "5")]).await;
}

/// Request A holds a lane `held_ms`, B comes in at `b_at_ms` and stays; at
/// each `(now_ms, retry_after)` of `refusals` a refused request is told
/// `retry_after`.
async fn check_retry_after(held_ms: u64, b_at_ms: u64, refusals: &[(u64, &str)]) {
    let clock = ignis_server::telemetry::ManualClock::at(0);
    let scheduler = ConcreteScheduler::with_config(
        SchedulerConfig { model: MODEL.into(), max_in_flight: 2, ..SchedulerConfig::default() },
        Arc::new(MockCompute::new()),
    );
    let engine = Engine::with_clock(Box::new(NeverRuns(scheduler)), clock.clone());
    let app = Server::new(engine.clone(), Box::new(SimpleTemplateProvider)).with_seedless_seed(0).app();
    let streaming = |content: &str| {
        Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(
                serde_json::json!({ "model": MODEL, "messages": [{ "role": "user", "content": content }], "max_tokens": 8, "stream": true })
                    .to_string(),
            ))
            .unwrap()
    };

    let a = app.clone().oneshot(streaming("a")).await.unwrap();
    assert_eq!(a.status(), 200);
    in_flight_seen(&engine, 1).await;
    clock.set(held_ms);
    drop(a);
    in_flight_seen(&engine, 0).await;
    clock.set(b_at_ms);
    let b = app.clone().oneshot(streaming("b")).await.unwrap();
    assert_eq!(b.status(), 200);
    in_flight_seen(&engine, 1).await;

    for &(now_ms, expected) in refusals {
        clock.set(now_ms);
        let refused = app.clone().oneshot(streaming("refused")).await.unwrap();
        assert_eq!(refused.status(), 503, "at {now_ms} ms");
        assert_eq!(refused.headers()[axum::http::header::RETRY_AFTER], expected, "at {now_ms} ms");
    }
    drop(b);
}

// ── POST /v1/responses ────────────────────────────────────────────────────

#[tokio::test]
async fn responses_api_string_input_returns_the_openai_shape() {
    let h = harness();
    let req = serde_json::json!({
        "model": MODEL,
        "input": "tell me a joke",
        "max_output_tokens": 2
    });
    let (status, body) = call(&h.app, "POST", "/v1/responses", Some(req)).await;
    assert_eq!(status, 200, "responses should be 200: {body}");
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["object"], "response");
    // GitHub #282: the mock stops only at `max_output_tokens`, which is an
    // `incomplete` response.
    assert_eq!(v["status"], "incomplete");
    assert_eq!(v["incomplete_details"]["reason"], "max_output_tokens");
    assert_eq!(v["output"][0]["type"], "message");
    assert_eq!(v["output"][0]["role"], "assistant");
    assert_eq!(v["output"][0]["content"][0]["type"], "output_text");
    // The string input is a single user turn; the mock's 2 tokens (request 0).
    assert_eq!(v["usage"]["output_tokens"], 2);
    assert_eq!(v["output"][0]["content"][0]["text"], rendered(&mock_tokens(0, 2)));
}

#[tokio::test]
async fn responses_api_message_input_returns_the_openai_shape() {
    let h = harness();
    let req = serde_json::json!({
        "model": MODEL,
        "input": [
            { "role": "user", "content": "hi" }
        ],
        "max_output_tokens": 1
    });
    let (status, body) = call(&h.app, "POST", "/v1/responses", Some(req)).await;
    assert_eq!(status, 200, "responses (messages) should be 200: {body}");
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["object"], "response");
    assert_eq!(v["output"][0]["content"][0]["type"], "output_text");
    assert_eq!(v["usage"]["output_tokens"], 1);
}

// ── error paths ───────────────────────────────────────────────────────────

#[tokio::test]
async fn an_unknown_model_is_a_404() {
    let h = harness();
    let req = serde_json::json!({
        "model": "no-such-model",
        "messages": [{ "role": "user", "content": "hi" }]
    });
    let (status, body) = call(&h.app, "POST", "/v1/chat/completions", Some(req)).await;
    assert_eq!(status, 404, "unknown model should be 404: {body}");
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["error"]["code"], "model_not_found");
}

#[tokio::test]
async fn a_request_that_outlives_the_configured_timeout_is_a_504_naming_it() {
    // GitHub #95: the timeout that fires is an operator knob
    // (`with_request_timeout`, wired to `--server-request-timeout` in `main`), and
    // the 504 must say what it was set to — not a bare "the engine may be
    // wedged" that leaves an operator guessing what to raise.
    let (h, gated, _controller) = harness_gated_with_timeout(Duration::from_secs(1));

    // Armed and never released: the decode step blocks forever, standing in
    // for a wedged engine — the exact case this timeout guards against.
    gated.arm();
    let req = serde_json::json!({
        "model": MODEL,
        "messages": [{ "role": "user", "content": "hang forever" }],
        "max_tokens": 8,
        "stream": false
    });
    let (status, body) = call(&h.app, "POST", "/v1/chat/completions", Some(req)).await;
    assert_eq!(status, 504, "an outlived request must be a 504: {body}");
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["error"]["code"], "request_timeout");
    let message = v["error"]["message"].as_str().unwrap();
    assert!(message.contains("1s"), "the 504 must name the configured timeout: {message}");
}

#[tokio::test]
async fn ignore_eos_reaches_the_decode_params_the_scheduler_deals() {
    let mock = Arc::new(MockCompute::new());
    let h = harness_over(mock.clone() as Arc<dyn Compute>);
    let req = serde_json::json!({
        "model": MODEL,
        "messages": [{ "role": "user", "content": "hi" }],
        "max_tokens": 2,
        "ignore_eos": true
    });
    let (status, _body) = call(&h.app, "POST", "/v1/chat/completions", Some(req)).await;
    assert_eq!(status, 200);
    let jobs: Vec<_> = mock.decode_calls().into_iter().flatten().collect();
    assert!(!jobs.is_empty(), "the request must have reached a decode step");
    assert!(
        jobs.iter().all(|job| job.params.ignore_eos),
        "the wire field must reach DecodeParams, not stop at the handler"
    );
}

#[tokio::test]
async fn ignore_eos_without_a_token_cap_is_a_400() {
    let h = harness();
    // Nothing in the request would bound it: no EOS, no cap. Only the
    // request timeout would end it (GitHub #327), so it is refused up front
    // rather than run to that deadline.
    let req = serde_json::json!({
        "model": MODEL,
        "messages": [{ "role": "user", "content": "hi" }],
        "ignore_eos": true
    });
    let (status, body) = call(&h.app, "POST", "/v1/chat/completions", Some(req)).await;
    assert_eq!(status, 400, "unbounded ignore_eos should be 400: {body}");
    assert!(body.contains("max_tokens"), "the error must name what is missing: {body}");
}

#[tokio::test]
async fn a_request_that_says_nothing_about_eos_keeps_the_serving_default() {
    let mock = Arc::new(MockCompute::new());
    let h = harness_over(mock.clone() as Arc<dyn Compute>);
    let req = serde_json::json!({
        "model": MODEL,
        "messages": [{ "role": "user", "content": "hi" }],
        "max_tokens": 2
    });
    let (status, _body) = call(&h.app, "POST", "/v1/chat/completions", Some(req)).await;
    assert_eq!(status, 200);
    let jobs: Vec<_> = mock.decode_calls().into_iter().flatten().collect();
    assert!(!jobs.is_empty(), "the request must have reached a decode step");
    assert!(
        jobs.iter().all(|job| !job.params.ignore_eos),
        "normal serving must keep stopping at EOS"
    );
}

#[tokio::test]
async fn empty_messages_is_a_400() {
    let h = harness();
    let req = serde_json::json!({
        "model": MODEL,
        "messages": []
    });
    let (status, _body) = call(&h.app, "POST", "/v1/chat/completions", Some(req)).await;
    assert_eq!(status, 400, "empty messages should be 400");
}

#[tokio::test]
async fn responses_api_refuses_an_unknown_role_with_its_message_index() {
    let h = harness();
    let req = serde_json::json!({
        "model": MODEL,
        "input": [
            { "role": "user", "content": "first" },
            { "role": "bogus", "content": "second" }
        ]
    });
    let (status, body) = call(&h.app, "POST", "/v1/responses", Some(req)).await;
    assert_eq!(status, 400, "{body}");
    let body: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["code"], "invalid_role");
    assert!(body["error"]["message"].as_str().unwrap().contains("bogus"));
    assert!(body["error"]["message"].as_str().unwrap().contains("index 1"));
}

/// GitHub #282: `stream: true` is served, as the Responses events
/// (`responses_http.rs` pins the sequence).
#[tokio::test]
async fn a_streaming_responses_request_is_served_as_events() {
    let h = harness();
    let req = serde_json::json!({
        "model": MODEL,
        "input": "hi",
        "max_output_tokens": 1,
        "stream": true
    });
    let (status, body) = call(&h.app, "POST", "/v1/responses", Some(req)).await;
    assert_eq!(status, 200, "{body}");
    assert!(body.starts_with("event: response.created"), "{body}");
    assert!(body.contains("event: response.incomplete"), "{body}");
}

// ── concurrency (GitHub #69: the isolated model thread) ─────────────────

/// The HTTP-level regression for GitHub #69: a concurrent streaming request
/// must not be serialized behind another request's in-flight generation.
/// One request is held mid-decode via the gated compute; a second,
/// unrelated streaming request is submitted while it is held and must
/// complete without waiting for the held request's generation to finish.
#[tokio::test]
async fn a_concurrent_stream_is_not_serialized_behind_a_held_generation() {
    let (h, gated, controller) = harness_gated();

    // Arm the gate before anything is submitted: the very first decode
    // step (request A's) blocks until released.
    gated.arm();

    let app_a = h.app.clone();
    let task_a = tokio::spawn(async move {
        let req = serde_json::json!({
            "model": MODEL,
            "messages": [{ "role": "user", "content": "hello" }],
            "max_tokens": 3,
            "stream": true
        });
        call(&app_a, "POST", "/v1/chat/completions", Some(req)).await
    });
    // Let A's handler run up to `engine.submit(..).await`, which the model
    // thread will drain and then advance into the gated decode step.
    nudge().await;
    controller.wait_entered();

    // B is submitted while A is confirmed stuck mid-decode.
    let app_b = h.app.clone();
    let task_b = tokio::spawn(async move {
        let req = serde_json::json!({
            "model": MODEL,
            "messages": [{ "role": "user", "content": "hi" }],
            "max_tokens": 2,
            "stream": true
        });
        call(&app_b, "POST", "/v1/chat/completions", Some(req)).await
    });
    // Let B's submit command actually reach the model thread's queue.
    nudge().await;

    controller.release();

    // B completes without ever needing A's generation to finish first — the
    // old shared-mutex design could not have gotten here without releasing
    // A all the way to completion.
    let (status_b, body_b) = task_b.await.expect("task B must not panic");
    assert_eq!(status_b, 200, "B should be 200: {body_b}");
    let done_b = body_b
        .lines()
        .filter_map(|l| l.strip_prefix("data:").map(|s| s.trim()))
        .next_back();
    assert_eq!(done_b, Some("[DONE]"), "B's stream must complete: {body_b}");

    // A is not starved either — releasing the gate lets it run to
    // completion normally.
    let (status_a, body_a) = task_a.await.expect("task A must not panic");
    assert_eq!(status_a, 200, "A should be 200: {body_a}");
    let done_a = body_a
        .lines()
        .filter_map(|l| l.strip_prefix("data:").map(|s| s.trim()))
        .next_back();
    assert_eq!(done_a, Some("[DONE]"), "A's stream must complete: {body_a}");
}
