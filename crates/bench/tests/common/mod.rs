//! Shared test infrastructure: an in-process mock of the engine's
//! OpenAI-compatible HTTP surface (the wire shape mimics
//! `crates/server/src/api.rs` — the SSE `chat.completion.chunk` framing, the
//! non-streaming `chat.completion` JSON, the `list` models envelope, and
//! OpenAI's `{"error": {message, type, code}}` bodies).
//!
//! The mock is a small axum router served on a random `127.0.0.1` port by a
//! background tokio runtime, so the *real* HTTP transport
//! (`HttpEndpoint` / reqwest) is exercised end to end — in-process, CPU-only
//! (ADR 0006: no GPU, no model, no external engine).
//!
//! Deterministic pacing: a fixed prefill before the first SSE chunk (the
//! mock's "prefill" — what the client measures as ttft); the remaining
//! chunks arrive at a fixed decode cadence, and a non-streaming
//! request's "generation" time is the prefill + a per-token decode interval.
//! Token counts are capped (`MAX_TOKENS`) to keep the tests fast. The mock
//! tracks how many requests are in flight (and the peak), so the tests can
//! prove the load was actually concurrent.

use std::collections::VecDeque;
use std::convert::Infallible;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Duration;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_core::Stream;
use serde::Deserialize;

/// The model id the mock reports (the "loaded model").
pub const MODEL: &str = "mock-model";
/// The prefill before the first SSE chunk (the mock's "ttft"), in ms.
/// `MockState::set_prefill` raises it for a test that needs a slow one
/// (GitHub #138: a 128K-token prefill takes tens of seconds).
const PREFILL: Duration = Duration::from_millis(20);
/// The decode interval between SSE chunks (the mock's "tok-s" pacing), in ms.
const TOKEN: Duration = Duration::from_millis(2);
/// The context the mock reports for its loaded model (`max_model_len`).
pub const MAX_MODEL_LEN: u32 = 20_000;
/// The decode lanes the mock reports for its loaded model (`decode_lanes`),
/// unless a test sets others (`MockState::set_decode_lanes`).
pub const DECODE_LANES: u32 = 2;
/// What the mock's load adapted (`adapted`), as the server spells it.
pub const ADAPTED: &str = "max_context 262144 -> 20000 (adapt_context_step 65536, adapt_spare_tokens 65536)";
/// Cap on the tokens the mock generates per request (keep the tests fast).
const MAX_TOKENS: u32 = 32;

/// The text of mock token `i` (deterministic).
pub fn token_text(i: u32) -> String {
    format!("tok-{i}")
}

// ── shared state ──────────────────────────────────────────────────────────

/// The shared mock state (behind `axum::extract::State`). `Clone` (cheap —
/// the inner state is `Arc`-shared across handlers) + `Send + Sync` (axum's
/// `State` bound).
#[derive(Clone, Debug)]
pub struct MockState {
    inner: Arc<Inner>,
}

#[derive(Debug)]
struct Inner {
    /// The loaded model id (reported at `/v1/models`).
    model: String,
    /// When set, completions return a 503 (the engine's `engine_full` shape).
    fail_503: AtomicBool,
    /// How many of the next completions answer 503 `engine_full` before the
    /// mock admits requests again (a lane that frees up).
    fail_503_budget: AtomicU64,
    /// The `Retry-After` (seconds) a 503 carries, or -1 for no header.
    retry_after_secs: AtomicI64,
    /// The raw JSON body of every completion request received, 503s
    /// included, in arrival order.
    bodies: Mutex<Vec<serde_json::Value>>,
    /// Requests currently in flight (requests admitted, not yet finished).
    in_flight: AtomicUsize,
    /// The max in-flight observed so far (the peak of the load profile).
    peak_in_flight: AtomicUsize,
    /// A per-request id counter (the mock's completion ids).
    next_id: std::sync::atomic::AtomicU64,
    /// The `prompt_tokens_details.cached_tokens` the mock reports, or -1
    /// for "the engine does not report the field" (the TTFT instrument's
    /// cold-prefix evidence — `ttft.rs`).
    cached_prompt_tokens: std::sync::atomic::AtomicI64,
    /// The `decode_lanes` the mock's `/v1/models` row reports, or -1 for a
    /// row without the field (an engine that does not say).
    decode_lanes: AtomicI64,
    /// When set, the mock generates on the **thinking** channel: every
    /// token goes out as `delta.reasoning_content` (and
    /// `message.reasoning_content` when non-streaming), a `tool_calls`
    /// chunk follows, and the stream finishes on `"tool_calls"` — the shape
    /// a real agentic turn takes with `enable_thinking` on, and the one
    /// GitHub #137 found the client could not measure.
    thinking: AtomicBool,
    /// The prefill this mock holds a request for before its first token
    /// (ms) — [`PREFILL`] unless a test raised it.
    prefill_ms: std::sync::atomic::AtomicU64,
    /// The gap between this mock's tokens (ms) — [`TOKEN`] unless a test
    /// changed it. A test that measures a *window* bounded by a decode
    /// stream needs to be able to widen it: the token cap ([`MAX_TOKENS`])
    /// is fixed, so the pacing is the only way to make a lane outlive a
    /// series of other requests by a margin rather than by luck.
    token_ms: std::sync::atomic::AtomicU64,
    /// Every prompt the mock has been sent, in arrival order (so a test
    /// can prove the samples were distinct on the wire).
    prompts: Mutex<Vec<String>>,
    /// The image URLs of every request, same order as `prompts`.
    images: Mutex<Vec<Vec<String>>>,
    /// The token count of every completed request (for test assertions).
    completed: Mutex<Vec<u32>>,
    /// The `last_switch` the mock's `/v1/models` reports, or none.
    last_switch: Mutex<Option<serde_json::Value>>,
}

#[allow(dead_code)] // each test binary uses a subset of the accessors
impl MockState {
    /// Build the state for `model` (the "loaded model" the mock reports).
    pub fn new(model: &str) -> Self {
        Self {
            inner: Arc::new(Inner {
                model: model.into(),
                fail_503: AtomicBool::new(false),
                fail_503_budget: AtomicU64::new(0),
                retry_after_secs: AtomicI64::new(-1),
                bodies: Mutex::new(Vec::new()),
                thinking: AtomicBool::new(false),
                in_flight: AtomicUsize::new(0),
                peak_in_flight: AtomicUsize::new(0),
                next_id: std::sync::atomic::AtomicU64::new(0),
                cached_prompt_tokens: std::sync::atomic::AtomicI64::new(-1),
                decode_lanes: AtomicI64::new(i64::from(DECODE_LANES)),
                prefill_ms: std::sync::atomic::AtomicU64::new(PREFILL.as_millis() as u64),
                token_ms: std::sync::atomic::AtomicU64::new(TOKEN.as_millis() as u64),
                completed: Mutex::new(Vec::new()),
                prompts: Mutex::new(Vec::new()),
                images: Mutex::new(Vec::new()),
                last_switch: Mutex::new(None),
            }),
        }
    }

    /// The "loaded model" id the mock reports.
    pub fn model(&self) -> &str {
        &self.inner.model
    }

    /// Make the next completions fail with a 503 `engine_full` (the
    /// engine's "cannot admit right now" shape).
    pub fn set_fail_503(&self, flag: bool) {
        self.inner.fail_503.store(flag, Ordering::Relaxed);
    }

    /// Answer the next `n` completions with a 503 `engine_full` carrying
    /// `Retry-After: retry_after_secs` (none when `None`), then admit again.
    pub fn set_fail_503_times(&self, n: u64, retry_after_secs: Option<u64>) {
        self.inner
            .retry_after_secs
            .store(retry_after_secs.map_or(-1, |s| s as i64), Ordering::Relaxed);
        self.inner.fail_503_budget.store(n, Ordering::Relaxed);
    }

    /// The raw JSON body of every completion request received so far
    /// (503-refused ones included), in arrival order.
    pub fn bodies(&self) -> Vec<serde_json::Value> {
        self.inner.bodies.lock().unwrap().clone()
    }

    /// Generate on the thinking channel from now on: every token goes out
    /// as `reasoning_content`, followed by a tool call — no `delta.content`
    /// chunk at all (GitHub #137).
    pub fn set_thinking(&self, flag: bool) {
        self.inner.thinking.store(flag, Ordering::Relaxed);
    }

    /// Hold every following request for `prefill` before its first token.
    ///
    /// On a streaming request the wait happens *inside* the response body,
    /// after the 200 and its headers are already on the wire — the shape a
    /// real engine has while it prefills, and the one a client-side
    /// deadline cuts as a body-read failure (GitHub #138).
    pub fn set_prefill(&self, prefill: Duration) {
        self.inner
            .prefill_ms
            .store(prefill.as_millis() as u64, Ordering::Relaxed);
    }

    /// The prefill the mock currently holds a request for.
    pub fn prefill(&self) -> Duration {
        Duration::from_millis(self.inner.prefill_ms.load(Ordering::Relaxed))
    }

    /// Pace every following request's tokens `interval` apart, on both the
    /// streaming and the non-streaming path.
    pub fn set_token_interval(&self, interval: Duration) {
        self.inner.token_ms.store(interval.as_millis() as u64, Ordering::Relaxed);
    }

    /// The gap the mock currently leaves between tokens.
    pub fn token_interval(&self) -> Duration {
        Duration::from_millis(self.inner.token_ms.load(Ordering::Relaxed))
    }

    /// The number of requests currently in flight.
    pub fn in_flight(&self) -> usize {
        self.inner.in_flight.load(Ordering::Relaxed)
    }

    /// The max in-flight observed so far (the peak of the load profile).
    pub fn peak_in_flight(&self) -> usize {
        self.inner.peak_in_flight.load(Ordering::Relaxed)
    }

    /// How many requests completed so far.
    pub fn n_completed(&self) -> usize {
        self.inner.completed.lock().unwrap().len()
    }

    /// The token counts of every completed request (in completion order).
    pub fn completed_tokens(&self) -> Vec<u32> {
        self.inner.completed.lock().unwrap().clone()
    }

    /// Serve the next requests as if `cached` of their prompt tokens came
    /// from a prefix cache (`usage.prompt_tokens_details.cached_tokens`) —
    /// the contamination the TTFT instrument must catch. `None` restores
    /// the default: the field is not reported at all.
    pub fn set_cached_prompt_tokens(&self, cached: Option<u32>) {
        self.inner
            .cached_prompt_tokens
            .store(cached.map(i64::from).unwrap_or(-1), Ordering::Relaxed);
    }

    /// Report `lanes` as the loaded model's `decode_lanes` from now on, or
    /// no such field when `None`. The mock admits every request whatever it
    /// reports: what the lanes refuse is the engine's to show, not the mock's.
    pub fn set_decode_lanes(&self, lanes: Option<u32>) {
        self.inner
            .decode_lanes
            .store(lanes.map(i64::from).unwrap_or(-1), Ordering::Relaxed);
    }

    /// Report `last_switch` (how the last switch or reload ended) at
    /// `/v1/models` from now on, or none.
    pub fn set_last_switch(&self, last_switch: Option<serde_json::Value>) {
        *self.inner.last_switch.lock().unwrap() = last_switch;
    }

    /// Every prompt the mock received, in arrival order.
    pub fn prompts(&self) -> Vec<String> {
        self.inner.prompts.lock().unwrap().clone()
    }

    /// Every request's image URLs, in arrival order.
    pub fn images(&self) -> Vec<Vec<String>> {
        self.inner.images.lock().unwrap().clone()
    }
}

/// An in-process mock engine: the axum router (above) served on a random
/// `127.0.0.1` port by a background multi-threaded tokio runtime.
pub struct MockEngine {
    /// The mock's shared state (the accessors above + `set_fail_503`).
    #[allow(dead_code)] // each test binary uses a subset of the mock
    pub state: MockState,
    /// The base URL to point an `HttpEndpoint` at.
    url: String,
    /// The serve runtime (keeps the axum server alive; dropped on cleanup).
    _runtime: tokio::runtime::Runtime,
}

impl MockEngine {
    /// Start the mock on a random local port.
    #[allow(dead_code)] // each test binary uses a subset of the mock
    pub fn start() -> Self {
        Self::start_with(Router::new())
    }

    /// [`MockEngine::start`] with `extra` routes beside the engine's own
    /// (the server's `/v1/tokenize`, `/v1/config`, ... for a test that reads
    /// them). A path the mock already serves is not to be repeated in it.
    #[allow(dead_code)] // each test binary uses a subset of the mock
    pub fn start_with(extra: Router) -> Self {
        let state = MockState::new(MODEL);
        let state_for_router = state.clone();
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("mock runtime");
        let url = runtime.block_on(async move {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind a local port");
            let port = listener.local_addr().expect("local addr").port();
            let app = Router::new()
                .route("/v1/models", get(list_models))
                .route("/v1/chat/completions", post(completions))
                .with_state(state_for_router)
                .merge(extra);
            // The serve task runs on the runtime's worker threads (the
            // runtime is dropped on cleanup, cancelling the task).
            tokio::spawn(async move {
                let _ = axum::serve(listener, app).await;
            });
            format!("http://127.0.0.1:{port}")
        });
        Self {
            state,
            url,
            _runtime: runtime,
        }
    }

    /// The base URL of the running mock.
    pub fn url(&self) -> &str {
        &self.url
    }
}

// ── handlers ──────────────────────────────────────────────────────────────

/// `GET /v1/models` — the loaded model (v1: a single model), the server's
/// `list` envelope.
async fn list_models(State(state): State<MockState>) -> Json<serde_json::Value> {
    let lanes = state.inner.decode_lanes.load(Ordering::Relaxed);
    let mut loaded = serde_json::json!({
        "id": state.model(), "object": "model", "owned_by": "ignis",
        "active": true, "max_model_len": MAX_MODEL_LEN,
        "decode_lanes": lanes, "adapted": ADAPTED,
    });
    if lanes < 0 {
        loaded.as_object_mut().unwrap().remove("decode_lanes");
    }
    let mut list = serde_json::json!({
        "object": "list",
        "data": [loaded],
        "status": "serving",
    });
    if let Some(last_switch) = state.inner.last_switch.lock().unwrap().clone() {
        list["last_switch"] = last_switch;
    }
    Json(list)
}

/// A chat-completions request (the server's wire shape — unknown fields are
/// ignored, serde's default). `temperature` / `seed` / the message `role`
/// are part of the wire shape the client sends (the mock is deterministic,
/// so they are not read here — `#[allow(dead_code)]`).
#[allow(dead_code)]
#[derive(Debug, Deserialize)]
struct CompletionsRequest {
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    stream: bool,
    max_tokens: Option<u32>,
    temperature: Option<f32>,
    seed: Option<u64>,
    /// OpenAI's `stream_options` — the TTFT instrument sets
    /// `include_usage` to read the engine's own prompt-token figures back
    /// off a streaming response.
    #[serde(default)]
    stream_options: Option<StreamOptions>,
}

/// `stream_options` (the trailing usage chunk opt-in).
#[derive(Debug, Default, Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

/// One conversation message (the server's `role` + `content` shape).
#[allow(dead_code)] // the `role` is part of the wire shape, not read here
#[derive(Debug, Deserialize)]
struct ChatMessage {
    role: String,
    /// A plain string, or OpenAI content parts (GitHub #181).
    content: serde_json::Value,
}

/// The prompt tokens the mock counts for each image part — a stand-in for
/// an image's vision tokens.
pub const IMAGE_TOKENS: u32 = 64;

impl ChatMessage {
    /// The message's text: the plain string, or its text parts joined by a
    /// space.
    fn text(&self) -> String {
        match &self.content {
            serde_json::Value::String(text) => text.clone(),
            serde_json::Value::Array(parts) => parts
                .iter()
                .filter_map(|part| part.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join(" "),
            _ => String::new(),
        }
    }

    /// The URLs of its image parts, in order.
    fn image_urls(&self) -> Vec<String> {
        match &self.content {
            serde_json::Value::Array(parts) => parts
                .iter()
                .filter_map(|part| part.pointer("/image_url/url").and_then(|u| u.as_str()))
                .map(str::to_string)
                .collect(),
            _ => Vec::new(),
        }
    }
}

/// `POST /v1/chat/completions` — streaming (SSE) or non-streaming, mimicking
/// the server's shapes and error bodies.
async fn completions(
    State(state): State<MockState>,
    Json(raw): Json<serde_json::Value>,
) -> Response {
    state.inner.bodies.lock().unwrap().push(raw.clone());
    // The mock's models are ignis's (`owned_by: "ignis"`), so it refuses a
    // non-empty `logit_bias` the way ignis does (spec server/09, GitHub
    // #288): the 400 that kept every g3 decode lane from decoding (#426).
    let biased = raw.get("logit_bias").and_then(|bias| bias.as_object()).is_some_and(|bias| !bias.is_empty());
    if biased {
        return error_response(
            StatusCode::BAD_REQUEST,
            "unsupported_value",
            "logit_bias: logit bias is not served; send {} or omit it (GitHub #288)",
        );
    }
    let req: CompletionsRequest = match serde_json::from_value(raw) {
        Ok(req) => req,
        Err(e) => {
            return error_response(StatusCode::BAD_REQUEST, "invalid_request_error", &e.to_string())
        }
    };
    if req.messages.is_empty() {
        return error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "messages must not be empty",
        );
    }
    let refused_once = state
        .inner
        .fail_503_budget
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))
        .is_ok();
    if refused_once || state.inner.fail_503.load(Ordering::Relaxed) {
        let mut res = error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "engine_full",
            "the engine cannot admit the request right now (all lanes in use); retry",
        );
        let wait = state.inner.retry_after_secs.load(Ordering::Relaxed);
        if wait >= 0 {
            res.headers_mut()
                .insert(axum::http::header::RETRY_AFTER, axum::http::HeaderValue::from(wait as u64));
        }
        return res;
    }
    // The mock's "prompt tokens": the last message's whitespace word count
    // (the server's real figure is the templated token count).
    let prompt_tokens = prompt_token_count(&req);
    state
        .inner
        .prompts
        .lock()
        .unwrap()
        .push(req.messages.last().map(|m| m.text()).unwrap_or_default());
    state
        .inner
        .images
        .lock()
        .unwrap()
        .push(req.messages.last().map(|m| m.image_urls()).unwrap_or_default());
    let cached = match state.inner.cached_prompt_tokens.load(Ordering::Relaxed) {
        c if c < 0 => None,
        c => Some(c as u32),
    };
    let n = req.max_tokens.unwrap_or(MAX_TOKENS).min(MAX_TOKENS);
    let thinking = state.inner.thinking.load(Ordering::Relaxed);
    let model = req
        .model
        .clone()
        .filter(|m| !m.is_empty())
        .unwrap_or_else(|| state.model().to_string());
    let id = format!("mock-cmpl-{}", state.inner.next_id.fetch_add(1, Ordering::Relaxed));
    let created = now_secs();
    let prefill = state.prefill();
    let token = state.token_interval();
    if req.stream {
        // The SSE response: the 200 and its headers go out immediately (as
        // a real engine's do), then the stream holds the connection open
        // for the prefill — the client's "prefill" phase, its ttft — before
        // emitting the `chat.completion.chunk` events (a content chunk per
        // token, a `finish_reason` chunk, then `[DONE]`) at a fixed cadence.
        let guard = InFlightGuard::enter(state.inner.clone());
        let usage = req
            .stream_options
            .as_ref()
            .is_some_and(|o| o.include_usage)
            .then_some((prompt_tokens, cached));
        let events = paced_chunks(&id, &model, created, n, usage, thinking);
        Sse::new(PacedSse::new(state.inner.clone(), n, guard, events, prefill, token)).into_response()
    } else {
        // Non-streaming: hold the request in flight for the "generation"
        // time (prefill + per-token decode), then the single JSON body.
        let guard = InFlightGuard::enter(state.inner.clone());
        tokio::time::sleep(generation_time(prefill, token, n)).await;
        state.inner.completed.lock().unwrap().push(n);
        drop(guard);
        Json(completion_json(&id, &model, created, &req, n, thinking)).into_response()
    }
}

// ── the wire shapes (mimicking the server's serializations) ──────────────

/// OpenAI's error body (`{"error": {message, type, code}}`), the server's
/// `submit_error` / `bad_request` shape.
fn error_response(status: StatusCode, code: &str, message: &str) -> Response {
    (
        status,
        Json(serde_json::json!({
            "error": { "message": message, "type": code, "code": code },
        })),
    )
        .into_response()
}

/// The mock's prompt-token figure: the last message's whitespace word
/// count (the server's real figure is the templated token count).
fn prompt_token_count(req: &CompletionsRequest) -> u32 {
    req.messages
        .last()
        .map(|m| m.text().split_whitespace().count() as u32 + IMAGE_TOKENS * m.image_urls().len() as u32)
        .unwrap_or(0)
}

/// The non-streaming completion response (the server's `chat.completion`
/// shape, the `usage` figures, the `message` content).
fn completion_json(
    id: &str,
    model: &str,
    created: u64,
    req: &CompletionsRequest,
    n: u32,
    thinking: bool,
) -> serde_json::Value {
    let prompt_tokens = prompt_token_count(req);
    let text = (0..n).map(token_text).collect::<Vec<_>>().join(" ");
    // A thinking turn whose budget ran out mid-thought: the whole generation
    // is on `reasoning_content` and `content` is the empty string, exactly
    // what the server sends (GitHub #137).
    let message = if thinking {
        serde_json::json!({ "role": "assistant", "content": "", "reasoning_content": text })
    } else {
        serde_json::json!({ "role": "assistant", "content": text })
    };
    serde_json::json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": n,
            "total_tokens": prompt_tokens + n,
        },
    })
}

/// One SSE content chunk (the server's `Chunk` shape: a token's delta).
fn content_chunk(id: &str, model: &str, created: u64, content: &str) -> Event {
    Event::default().data(
        serde_json::to_string(&serde_json::json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{ "index": 0, "delta": { "content": content }, "finish_reason": null }],
        }))
        .expect("chunk serializes"),
    )
}

/// One SSE thinking chunk (the server's `delta.reasoning_content` shape —
/// the reasoning and content channels are never sent on the same chunk,
/// GitHub #68).
fn reasoning_chunk(id: &str, model: &str, created: u64, reasoning: &str) -> Event {
    Event::default().data(
        serde_json::to_string(&serde_json::json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "delta": { "content": "", "reasoning_content": reasoning },
                "finish_reason": null,
            }],
        }))
        .expect("chunk serializes"),
    )
}

/// One complete tool call as its own chunk (the server's `tool_call_chunk`
/// shape): a delta carrying `tool_calls` and no text on either channel.
fn tool_call_chunk(id: &str, model: &str, created: u64) -> Event {
    Event::default().data(
        serde_json::to_string(&serde_json::json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "delta": { "content": "", "tool_calls": [{
                    "index": 0,
                    "id": "call_0",
                    "type": "function",
                    "function": { "name": "read_file", "arguments": "{\"path\":\"src/lib.rs\"}" },
                }] },
                "finish_reason": null,
            }],
        }))
        .expect("chunk serializes"),
    )
}

/// The SSE final chunk (the server's finish chunk: an empty `delta`
/// (serialized as `{}`) + the engine's `finish_reason`).
fn finish_chunk(id: &str, model: &str, created: u64, reason: &str) -> Event {
    Event::default().data(
        serde_json::to_string(&serde_json::json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{ "index": 0, "delta": {}, "finish_reason": reason }],
        }))
        .expect("chunk serializes"),
    )
}

/// The SSE terminal marker (`data: [DONE]`).
fn done_event() -> Event {
    Event::default().data("[DONE]")
}

/// The trailing usage chunk (`stream_options.include_usage`): empty
/// `choices`, populated `usage`. `cached` rides along as OpenAI's
/// `prompt_tokens_details.cached_tokens` when the mock is set to serve a
/// prefix cache; a real engine without one simply omits the field.
fn usage_chunk(
    id: &str,
    model: &str,
    created: u64,
    prompt_tokens: u32,
    cached: Option<u32>,
    n: u32,
) -> Event {
    let mut usage = serde_json::json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": n,
        "total_tokens": prompt_tokens + n,
    });
    if let Some(cached) = cached {
        usage["prompt_tokens_details"] = serde_json::json!({ "cached_tokens": cached });
    }
    Event::default().data(
        serde_json::to_string(&serde_json::json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [],
            "usage": usage,
        }))
        .expect("chunk serializes"),
    )
}

/// The SSE events for a request: a chunk per generated token, the finish
/// chunk (empty delta + `finish_reason`), then the `[DONE]` marker. The
/// stream (`PacedSse`) emits them at the mock decode cadence; the prefill wait
/// happens in the handler, before the stream is built.
///
/// With `thinking` set, every token goes out on `reasoning_content` and a
/// tool call closes the turn — a stream with no `delta.content` chunk in it
/// at all (GitHub #137).
fn paced_chunks(
    id: &str,
    model: &str,
    created: u64,
    n: u32,
    usage: Option<(u32, Option<u32>)>,
    thinking: bool,
) -> VecDeque<Event> {
    let mut events = VecDeque::new();
    for i in 0..n {
        events.push_back(if thinking {
            reasoning_chunk(id, model, created, &token_text(i))
        } else {
            content_chunk(id, model, created, &token_text(i))
        });
    }
    if thinking {
        events.push_back(tool_call_chunk(id, model, created));
    }
    events.push_back(finish_chunk(
        id,
        model,
        created,
        if thinking { "tool_calls" } else { "stop" },
    ));
    // The trailing usage chunk goes right before `[DONE]`, the way the
    // server sends it.
    if let Some((prompt_tokens, cached)) = usage {
        events.push_back(usage_chunk(id, model, created, prompt_tokens, cached, n));
    }
    events.push_back(done_event());
    events
}

/// The "generation" time of a non-streaming request (prefill + per-token
/// decode), matching the paced SSE schedule.
fn generation_time(prefill: Duration, token: Duration, n: u32) -> Duration {
    prefill + token * n
}

/// The Unix epoch seconds (the server's `created` / `created_at` fields).
fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

// ── in-flight tracking (the concurrency proof) ───────────────────────────

/// RAII in-flight counter: enters on construction (incrementing the count
/// and updating the peak), leaves on drop (decrementing). Held for the
/// request's whole in-flight window (the handler's "generation" time for
/// non-streaming; the SSE stream's life for streaming).
struct InFlightGuard(Arc<Inner>);

impl InFlightGuard {
    fn enter(inner: Arc<Inner>) -> Self {
        let current = inner.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        let mut peak = inner.peak_in_flight.load(Ordering::SeqCst);
        while current > peak {
            match inner.peak_in_flight.compare_exchange_weak(
                peak,
                current,
                Ordering::SeqCst,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(p) => peak = p,
            }
        }
        Self(inner)
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.0.in_flight.fetch_sub(1, Ordering::SeqCst);
    }
}

// ── the paced SSE stream ──────────────────────────────────────────────────

/// The paced SSE stream: waits out the prefill, then emits the pre-built
/// events at the state's token cadence ([`TOKEN`] unless a test changed it). The wait lives here rather than in the
/// handler so the response's headers reach the client first, the way a real
/// engine's do while it is still prefilling (GitHub #138).
/// The in-flight guard is released when the stream ends (a normal end or a
/// drop).
struct PacedSse {
    inner: Arc<Inner>,
    n: u32,
    events: VecDeque<Event>,
    /// Read once, when the stream is built, so one response is paced by one
    /// cadence even if a test changes it mid-flight.
    token: Duration,
    delay: Option<Pin<Box<tokio::time::Sleep>>>,
    guard: Option<InFlightGuard>,
}

impl PacedSse {
    fn new(
        inner: Arc<Inner>,
        n: u32,
        guard: InFlightGuard,
        events: VecDeque<Event>,
        prefill: Duration,
        token: Duration,
    ) -> Self {
        Self {
            inner,
            n,
            events,
            token,
            // The prefill is the first delay the stream waits out, before
            // its first event — the client measures it as ttft.
            delay: Some(Box::pin(tokio::time::sleep(prefill))),
            guard: Some(guard),
        }
    }
}

impl Stream for PacedSse {
    type Item = Result<Event, Infallible>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let me = self.get_mut();
        if let Some(delay) = &mut me.delay {
            if delay.as_mut().poll(cx).is_pending() {
                return Poll::Pending;
            }
            me.delay = None;
        }
        if me.events.is_empty() {
            // The stream is done: record the completion and release the
            // in-flight guard (its drop decrements the count).
            me.inner.completed.lock().unwrap().push(me.n);
            me.guard.take();
            return Poll::Ready(None);
        }
        let event = me.events.pop_front().expect("non-empty");
        if !me.events.is_empty() {
            me.delay = Some(Box::pin(tokio::time::sleep(me.token)));
        }
        Poll::Ready(Some(Ok(event)))
    }
}

impl Drop for PacedSse {
    fn drop(&mut self) {
        // If the stream is aborted mid-way (the client drops the
        // connection), release the in-flight guard (a normal end already
        // released it — `take()` is a no-op then).
        self.guard.take();
    }
}
