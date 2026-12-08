//! The `HttpEndpoint` transport: the real HTTP client (reqwest) against the
//! in-process mock engine (`common::MockEngine` — the wire shape mimics the
//! server crate, so the transport is exercised end to end, in-process,
//! CPU-only: ADR 0006, no GPU, no model, no external engine).
//!
//! Covers the wire contract (the `POST /v1/chat/completions` streaming SSE
//! framing + the non-streaming JSON, `GET /v1/models`, OpenAI's error
//! bodies) and the per-request timing the harness measures (ttft / tok-s).

use crate::common;

use common::MockEngine;
use ignis_bench::client::{Endpoint, HttpEndpoint, Outcome, Request};
use ignis_bench::metrics::RequestMetrics;
use ignis_bench::trace::RequestClass;

fn request(id: &str, prompt: &str, max_tokens: u32, stream: bool) -> Request {
    Request {
        id: id.into(),
        class: RequestClass::Sub,
        prompt: prompt.into(),
        max_tokens,
        stream,
        include_usage: false,
        enable_thinking: None,
        images: Vec::new(),
    }
}

fn metrics(out: &Outcome) -> RequestMetrics {
    RequestMetrics {
        id: "m".into(),
        class: RequestClass::Sub,
        ttft_ms: out.ttft_ms,
        n_tokens: out.n_tokens,
        total_ms: out.total_ms,
        ok: true,
        retries: 0,
        retry_wait_ms: 0.0,
    }
}

#[test]
fn http_endpoint_lists_the_loaded_model() {
    let engine = MockEngine::start();
    let ep = HttpEndpoint::new(engine.url());
    let models = ep.list_models().expect("the models list");
    assert_eq!(models, vec![engine.state.model().to_string()]);
}

#[test]
fn http_endpoint_measures_streaming_ttft_and_tokens() {
    let engine = MockEngine::start();
    let ep = HttpEndpoint::new(engine.url());
    let out = ep
        .complete(&request("s1", "hello world", 8, true))
        .expect("the streaming completion");
    // The mock generated 8 content chunks (the finish chunk's empty delta is
    // not a token; the `[DONE]` marker is not a chunk at all).
    assert_eq!(out.n_tokens, 8, "the mock generated 8 tokens");
    // The first content chunk arrives after the mock's prefill (20 ms) —
    // ttft is at least the prefill (plus the connection overhead).
    assert!(
        out.ttft_ms >= 15.0,
        "ttft {} ms should be at least the mock's prefill",
        out.ttft_ms
    );
    // The 8 content chunks are paced ~2 ms apart (the mock's decode) — a
    // measurable decode phase exists (loose bound: Windows timer
    // granularity).
    let decode_ms = out.total_ms - out.ttft_ms;
    assert!(
        decode_ms > 0.0 && decode_ms < 500.0,
        "decode {} ms should be bounded",
        decode_ms
    );
    // The per-token text flows through (concatenated deltas).
    assert!(out.output.contains("tok-0"), "the first token text");
    assert!(out.output.ends_with("tok-7"), "the last token text");
    // The per-request decode speed (tok-s) is computed from the timings.
    assert!(metrics(&out).tok_s() > 0.0, "a decode speed must be measured");
    assert_eq!(engine.state.n_completed(), 1, "the mock saw exactly one request");
}

#[test]
fn http_endpoint_non_streaming_has_no_decode_phase() {
    let engine = MockEngine::start();
    let ep = HttpEndpoint::new(engine.url());
    let out = ep
        .complete(&request("n1", "compute", 6, false))
        .expect("the non-streaming completion");
    // The token count is the usage figure (completion tokens).
    assert_eq!(out.n_tokens, 6, "the mock generated 6 tokens");
    assert!(out.output.contains("tok-5"), "the full content");
    // Non-streaming: ttft == total (no measurable decode phase) -> tok_s 0
    // (the metrics model — see `RequestMetrics::tok_s`).
    let m = metrics(&out);
    assert_eq!(m.tok_s(), 0.0, "a non-streaming request has no decode phase");
    assert_eq!(m.ttft_ms, m.total_ms, "ttft equals total when non-streaming");
}

#[test]
fn http_endpoint_measures_a_turn_that_generates_only_on_the_thinking_channel() {
    // GitHub #137: a realistic agentic turn with `enable_thinking` on
    // streams its tokens as `delta.reasoning_content` and closes on a tool
    // call — not one `delta.content` chunk in the whole stream. Reading only
    // the content channel reported `n_tokens = 0` and `ttft_ms = total_ms`,
    // which is how a G4 per-class cell came back as 0.0 tok/s against an
    // engine that was decoding normally.
    let engine = MockEngine::start();
    engine.state.set_thinking(true);
    let ep = HttpEndpoint::new(engine.url());
    let out = ep
        .complete(&request("t1", "list the files", 8, true))
        .expect("the streaming completion");
    assert_eq!(out.n_tokens, 8, "the thinking tokens are generated tokens");
    assert_eq!(out.reasoning_tokens, Some(8), "and they are reported as such");
    assert!(out.output.is_empty(), "the mock sent no content chunk");
    assert!(out.reasoning_output.contains("tok-7"), "the thinking text flows through");
    // ttft is the first thinking token (after the mock's 20 ms prefill), and
    // the decode phase that follows is measurable — the two properties the
    // gate's ttft and tok/s cells are built on.
    assert!(out.ttft_ms >= 15.0, "ttft {} ms should be at least the prefill", out.ttft_ms);
    assert!(
        out.ttft_ms < out.total_ms,
        "ttft {} ms must not be the 'nothing to measure' fallback at total {} ms",
        out.ttft_ms,
        out.total_ms
    );
    assert!(metrics(&out).tok_s() > 0.0, "a decode speed must be measured");
}

#[test]
fn http_endpoint_reads_the_thinking_channel_of_a_non_streaming_turn() {
    let engine = MockEngine::start();
    engine.state.set_thinking(true);
    let ep = HttpEndpoint::new(engine.url());
    let out = ep
        .complete(&request("t2", "compute", 6, false))
        .expect("the non-streaming completion");
    // The engine's own `completion_tokens` already counts the thinking
    // tokens; a single JSON body reports no per-channel split.
    assert_eq!(out.n_tokens, 6);
    assert_eq!(out.reasoning_tokens, None, "a JSON body carries no channel split");
    assert!(out.output.is_empty(), "the answer channel is empty");
    assert!(out.reasoning_output.contains("tok-5"), "the thinking text is read back");
}

#[test]
fn the_canary_suite_passes_against_a_thinking_enabled_engine() {
    // GitHub #137 / #144: the whole suite read `sane=false ... empty output`
    // against a server started with its own default (`enable_thinking`
    // true), and passed only when the server was restarted with thinking
    // off. Judging a canary on everything the turn generated removes the
    // need for that workaround.
    let engine = MockEngine::start();
    engine.state.set_thinking(true);
    let ep = HttpEndpoint::new(engine.url());
    let results = ignis_bench::canary::run_canaries(&ep);
    assert_eq!(results.len(), ignis_bench::canary::CANARIES.len());
    for r in &results {
        assert!(r.sane, "canary {} unsane: {:?}", r.id, r.sane_reason);
        assert!(r.deterministic, "canary {} not deterministic", r.id);
        assert!(r.first.is_empty(), "the mock's turn never reached the answer");
        assert!(!r.first_reasoning.is_empty(), "but it did think, and that is reported");
    }
    assert!(ignis_bench::canary::suite_consistent(&results));
}

#[test]
fn http_endpoint_surfaces_engine_errors() {
    let engine = MockEngine::start();
    engine.state.set_fail_503(true); // the server's `engine_full` 503 shape
    let ep = HttpEndpoint::new(engine.url());
    let err = ep
        .complete(&request("f", "hi", 4, false))
        .expect_err("a 503 must surface as an Err");
    let lower = err.to_lowercase();
    assert!(
        lower.contains("503") || lower.contains("engine_full"),
        "the error should carry the status or the engine's message: {err}"
    );
}

#[test]
fn http_endpoint_reports_a_connection_error() {
    // Bind + drop a listener to find a free port, then point the endpoint at
    // it: the connection must fail with a clean `Err` (the driver records a
    // failed request, not a panic).
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind a port");
    let port = listener.local_addr().expect("local addr").port();
    drop(listener); // the port is now free (nothing is listening)
    let ep = HttpEndpoint::new(format!("http://127.0.0.1:{port}"));
    assert!(
        ep.complete(&request("d", "p", 4, false)).is_err(),
        "a dead endpoint must return Err"
    );
}
#[test]
fn http_endpoint_reads_and_posts_json_on_its_own_deadline() {
    // The routes a preset reads beside the completions (`small_card`): a GET
    // and a POST through the same client, its deadline and its errors.
    let engine = MockEngine::start();
    let ep = HttpEndpoint::new(engine.url());
    let models = ep.get_json("/v1/models").expect("the models list");
    assert_eq!(models["data"][0]["id"], engine.state.model());
    let missing = ep.get_text("/v1/nothing-here").expect_err("a 404 is an Err");
    assert!(missing.contains("404"), "{missing}");
    let body = serde_json::json!({ "messages": [{ "role": "user", "content": "hi" }], "max_tokens": 2 });
    let answer = ep.post_json("/v1/chat/completions", &body).expect("a chat completion");
    assert_eq!(answer["object"], "chat.completion", "{answer}");
    engine.state.set_fail_503(true);
    let refused = ep.post_json("/v1/chat/completions", &body).expect_err("a 503 is an Err");
    assert!(refused.contains("503"), "the status: {refused}");
    engine.state.set_fail_503(false);
    // the endpoint's deadline holds here as for a completion, and is named
    let hasty = HttpEndpoint::with_timeout(engine.url(), Some(std::time::Duration::from_millis(1)));
    let late = hasty.post_json("/v1/chat/completions", &body).expect_err("past the deadline");
    assert!(late.contains(ignis_bench::client::REQUEST_TIMEOUT_ENV), "{late}");
}
