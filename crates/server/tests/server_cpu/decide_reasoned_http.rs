//! GitHub #1002 — the **reasoned decision** over the HTTP surface: `POST
//! /v1/decide` through a real `ConcreteScheduler` on the deterministic
//! `MockCompute` (ADR 0006), with a template that reasons the way the 27B's
//! does (`support/reasoning_template.rs`).
//!
//! What a caller sees: a question asked with a `reasoning_effort` is
//! reasoned in a request of its own that generates, and read after it as it
//! would be unreasoned — the readout's answer tokens or the constrained
//! decode's opening and schedule, at the position after the reasoning's
//! close and the answer's opening; a reasoning at its limit is closed for
//! the model and read all the same; `none` is today's decision; each
//! question reasons on its own; the usage counts the reasoning and the text
//! comes back when asked. The bodies are raw JSON text, whose key order is
//! an input.

use std::sync::Arc;

use axum::body::{Body, to_bytes};
use axum::http::Request;
use tower::ServiceExt;

use ignis_core::mock::MockCompute;
use ignis_core::types::TokenId;
use ignis_core::{ConcreteScheduler, SchedulerConfig};
use ignis_server::Server;
use ignis_server::config::schema::DecideGroup;
use ignis_server::engine::Engine;
use ignis_server::thinking::{ReasoningEffort, THINKING_CLOSE_TEXT};
use serde_json::Value as JsonValue;

use crate::reasoning_template::{effort_token, encode, ReasoningTemplate, NULL, OPENING, THINK_END, THINK_OPEN};

const MODEL: &str = "test-model";

/// The `decide` group these tests answer under: the server's own with the
/// undetermined option `off` (GitHub #1000), so a readout names its declared
/// options' tokens alone unless a request asks for the option.
fn decide_group() -> DecideGroup {
    DecideGroup { undetermined: ignis_server::decide::Undetermined::Off, ..DecideGroup::default() }
}

fn server(compute: Arc<MockCompute>) -> Server {
    let scheduler = ConcreteScheduler::with_config(
        SchedulerConfig { model: MODEL.into(), ..SchedulerConfig::default() },
        compute as Arc<dyn ignis_core::Compute>,
    );
    Server::new(Engine::new(Box::new(scheduler)), Box::new(ReasoningTemplate)).with_decide(decide_group())
}

/// [`server`] with `decide.thinking_budget` at `limit`.
fn limited(compute: Arc<MockCompute>, limit: u32) -> Server {
    server(compute).with_decide(DecideGroup { thinking_budget: limit, ..decide_group() })
}

async fn decide(app: &axum::Router, body: &str) -> (u16, JsonValue) {
    let request = Request::builder()
        .method("POST")
        .uri("/v1/decide")
        .header("content-type", "application/json")
        .body(Body::from(body.to_owned()))
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status().as_u16();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    (status, serde_json::from_str(&text).unwrap_or_else(|e| panic!("the response is JSON ({e}): {text}")))
}

/// Where `request`'s prefill began — past what it claimed — and the tokens
/// it prefilled from there, in order.
fn prefilled(compute: &MockCompute, request: u64) -> (u32, Vec<TokenId>) {
    let jobs: Vec<_> = compute.prefill_calls().into_iter().flatten().filter(|job| job.request == request).collect();
    let start = jobs.first().unwrap_or_else(|| panic!("request {request} was prefilled")).start_position;
    (start, jobs.into_iter().flat_map(|job| job.tokens).collect())
}

/// `request`'s whole prompt, for one that claimed nothing.
fn prompt(compute: &MockCompute, request: u64) -> Vec<TokenId> {
    let (start, tokens) = prefilled(compute, request);
    assert_eq!(start, 0, "request {request} claimed nothing");
    tokens
}

/// Whether `request` read a readout, and over how many answer tokens.
fn read_answers(compute: &MockCompute, request: u64) -> Option<usize> {
    compute.prefill_calls().into_iter().flatten().filter(|job| job.request == request).find_map(|job| job.readout.map(|ids| ids.len()))
}

/// Whether `request` held a lane and generated.
fn generated(compute: &MockCompute, request: u64) -> bool {
    compute.decode_calls().into_iter().flatten().any(|job| job.request == request)
}

/// The close a reasoning at its limit is given, up to its `</think>`.
fn close() -> Vec<TokenId> {
    let close = encode(THINKING_CLOSE_TEXT);
    let end = close.iter().position(|&t| t == THINK_END).expect("the close ends a reasoning");
    close[..=end].to_vec()
}

fn joined(parts: &[&[TokenId]]) -> Vec<TokenId> {
    parts.concat()
}

fn contains(tokens: &[TokenId], run: &[TokenId]) -> bool {
    tokens.windows(run.len()).any(|window| window == run)
}

// ── a reasoned readout ───────────────────────────────────────────────────

/// A `noul` asked with an effort: its reasoning is a request that generates,
/// at the effort the template takes, after the prompt thinking opens; the
/// answer is read by a decision over that prompt, the reasoning the model
/// closed and the answer's opening, which generates nothing. The usage
/// counts the reasoning as output and the opening as input, and the text
/// stays out of the answer unless asked.
#[tokio::test]
async fn a_reasoned_readout_is_read_after_the_reasoning_the_model_closed() {
    let compute = Arc::new(MockCompute::new());
    let reasoning = encode("the text says so</think>");
    compute.script(0, &reasoning);
    let app = server(compute.clone()).app();
    let body = r#"{"state":"The payouts have failed for three days.","reasoning_effort":"medium","questions":{"q":{"type":"noul","instructions":"Is it urgent?"}}}"#;
    let (status, response) = decide(&app, body).await;
    assert_eq!(status, 200, "{response}");

    let answer = &response["answers"]["q"];
    assert_eq!(answer["type"], "noul", "{response}");
    assert!(answer["noul"].as_f64().is_some_and(|p| (0.0..=1.0).contains(&p)), "{response}");
    assert!(answer.get("reasoning_content").is_none(), "the text only when asked: {response}");

    let asked = prompt(&compute, 0);
    assert!(asked.ends_with(&[effort_token(ReasoningEffort::Medium), THINK_OPEN]), "the reasoning opens at the effort: {asked:?}");
    assert!(generated(&compute, 0), "the reasoning holds a lane and generates");
    assert_eq!(read_answers(&compute, 0), None, "and reads nothing");

    let read = joined(&[&asked, &reasoning, &[OPENING]]);
    let (start, tail) = prefilled(&compute, 1);
    assert_eq!(&read[start as usize..], &tail[..], "the answer is read after the reasoning, its close and the opening");
    assert_eq!(read_answers(&compute, 1), Some(2), "by the noul's two answer tokens");
    assert!(!generated(&compute, 1), "and the read generates nothing");

    let usage = &response["usage"];
    assert_eq!(usage["output_tokens"], reasoning.len(), "{usage}");
    assert_eq!(usage["output_tokens_details"]["reasoning_tokens"], reasoning.len(), "{usage}");
    assert_eq!(usage["input_tokens"], asked.len() + 1, "the prompt and the opening the server fed: {usage}");
}

/// A reasoning still open at `decide.thinking_budget` is closed for the
/// model — the close chat completions forces at a budget, up to its
/// `</think>` — and the answer read after it all the same. Here the effort is
/// the question's own, `high`, which this template takes as `xhigh`.
#[tokio::test]
async fn a_reasoning_that_reaches_its_limit_is_closed_for_the_model_and_read_all_the_same() {
    let compute = Arc::new(MockCompute::new());
    let app = limited(compute.clone(), 3).app();
    let body = r#"{"state":"The payouts have failed for three days.","include_reasoning":true,"questions":{"q":{"type":"noul","instructions":"Is it urgent?","reasoning_effort":"high"}}}"#;
    let (status, response) = decide(&app, body).await;
    assert_eq!(status, 200, "{response}");
    assert!(response["answers"]["q"]["noul"].as_f64().is_some(), "{response}");

    let asked = prompt(&compute, 0);
    assert!(asked.ends_with(&[effort_token(ReasoningEffort::Xhigh), THINK_OPEN]), "{asked:?}");
    let (start, tail) = prefilled(&compute, 1);
    let written = asked.len() + 3;
    assert!(start as usize <= asked.len(), "the read begins with the reasoning's prompt");
    let read: Vec<TokenId> = tail[written - start as usize..].to_vec();
    assert_eq!(read, joined(&[&close(), &[OPENING]]), "three tokens, then the close and the opening");
    assert!(!contains(&tail[..written - start as usize], &[THINK_END]), "the model closed nothing itself");

    let usage = &response["usage"];
    assert_eq!(usage["output_tokens"], 3, "{usage}");
    assert_eq!(usage["input_tokens"], asked.len() + close().len() + 1, "{usage}");
    let text = response["answers"]["q"]["reasoning_content"].as_str().expect("asked for");
    assert!(!text.contains("thinking time"), "the text is the model's, not the close: {text:?}");
}

// ── `none` is today's decision ───────────────────────────────────────────

/// With no effort, or `none` on the request, or `none` on the question over
/// the request's `low`, a decision is the one served before: the same prompt,
/// with its empty reasoning, read at its prefill, no token generated — on a
/// server whose chat default thinks at `high`, which never reaches it.
#[tokio::test]
async fn with_none_a_decision_is_todays_and_the_servers_thinking_default_does_not_reach_it() {
    let question = r#""q":{"type":"noul","instructions":"Is it urgent?""#;
    let mut prompts = Vec::new();
    for body in [
        format!(r#"{{"state":"s","questions":{{{question}}}}}}}"#),
        format!(r#"{{"state":"s","reasoning_effort":"none","include_reasoning":true,"questions":{{{question}}}}}}}"#),
        format!(r#"{{"state":"s","reasoning_effort":"low","questions":{{{question},"reasoning_effort":"none"}}}}}}"#),
    ] {
        let compute = Arc::new(MockCompute::new());
        let app = server(compute.clone()).with_thinking_defaults(true, Some(ReasoningEffort::High)).app();
        let (status, response) = decide(&app, &body).await;
        assert_eq!(status, 200, "{body}: {response}");
        assert!(compute.decode_calls().is_empty(), "{body}: nothing generated");
        assert_eq!(compute.prefill_calls().iter().flatten().map(|job| job.request).max(), Some(0), "{body}: one request");
        assert_eq!(read_answers(&compute, 0), Some(2), "{body}");
        assert_eq!(response["usage"]["output_tokens"], 0, "{body}: {response}");
        assert!(response["usage"].get("output_tokens_details").is_none(), "{body}: {response}");
        assert!(response["answers"]["q"].get("reasoning_content").is_none(), "{body}: {response}");
        prompts.push(prompt(&compute, 0));
    }
    assert!(prompts[0].ends_with(&[THINK_OPEN, THINK_END, OPENING]), "{:?}", prompts[0]);
    assert!(prompts.iter().all(|prompt| *prompt == prompts[0]), "{prompts:?}");
}

// ── each question on its own ─────────────────────────────────────────────

/// Two questions reason separately: each its own request, its own lane and
/// its own reasoning, and each is read after its own reasoning and not the
/// other's. Asked for, each answer carries its text; the usage counts both.
#[tokio::test]
async fn two_questions_of_one_request_reason_separately() {
    let compute = Arc::new(MockCompute::new());
    let (first, second) = (encode("first</think>"), encode("second</think>"));
    // The first question goes alone, reasoning (0) then read (1); the second
    // follows it (2, 3).
    compute.script(0, &first);
    compute.script(2, &second);
    let app = server(compute.clone()).app();
    let body = r#"{"state":"The payouts have failed for three days.","reasoning_effort":"low","include_reasoning":true,"questions":{"a":{"type":"noul","instructions":"Is it urgent?"},"b":{"type":"choice","instructions":"Which team?","criteria":{"payments":"Payments","support":"Support"}}}}"#;
    let (status, response) = decide(&app, body).await;
    assert_eq!(status, 200, "{response}");
    assert_eq!(response["answers"]["a"]["reasoning_content"], "first", "{response}");
    assert_eq!(response["answers"]["b"]["reasoning_content"], "second", "{response}");
    assert!(generated(&compute, 0) && generated(&compute, 2), "each reasoning held a lane");
    // The second reasoning claims what the first's prompt shares with it.
    let first_asked = prompt(&compute, 0);
    for (reasoning, read, own, other) in [(0, 1, &first, &second), (2, 3, &second, &first)] {
        let (shared, rest) = prefilled(&compute, reasoning);
        let asked = joined(&[&first_asked[..shared as usize], &rest]);
        let (start, tail) = prefilled(&compute, read);
        let whole = joined(&[&asked, own, &[OPENING]]);
        assert_eq!(&whole[start as usize..], &tail[..], "request {read} is read after its own reasoning");
        assert!(!contains(&tail, &other[..other.len() - 1]), "and not the other's");
    }
    assert_eq!(read_answers(&compute, 3), Some(2), "the choice's two options");
    assert_eq!(response["usage"]["output_tokens_details"]["reasoning_tokens"], first.len() + second.len(), "{response}");
}

// ── with each value of `undetermined` ─────────────────────────────────────

/// A reasoned `choice` is read with the undetermined option as an
/// unreasoned one is: its answer token among the read's under `hidden` and
/// `answer`, its share in the answer, and neither under `off`.
#[tokio::test]
async fn a_reasoned_decision_carries_each_value_of_undetermined() {
    for (setting, carried) in [("hidden", true), ("answer", true), ("off", false)] {
        let compute = Arc::new(MockCompute::new());
        compute.script(0, &encode("maybe</think>"));
        let app = server(compute.clone()).app();
        let body = format!(
            r#"{{"state":"s","reasoning_effort":"low","undetermined":"{setting}","questions":{{"q":{{"type":"choice","instructions":"Which scarf?","criteria":{{"red":"The red one","green":"The green one"}}}}}}}}"#
        );
        let (status, response) = decide(&app, &body).await;
        assert_eq!(status, 200, "{setting}: {response}");
        assert!(generated(&compute, 0), "{setting}: reasoned");
        assert_eq!(read_answers(&compute, 1), Some(2 + usize::from(carried)), "{setting}");
        let answer = &response["answers"]["q"];
        assert_eq!(answer.get("undetermined").is_some(), carried, "{setting}: {response}");
        assert!(answer["probabilities"].as_object().is_some_and(|p| p.len() == 2), "{setting}: {response}");
    }
}

// ── a reasoned constrained decode ────────────────────────────────────────

/// A `number` asked with an effort is drawn under its forced opening and its
/// schedule after the reasoning, exactly as unreasoned: the read's prompt
/// ends in the opening and `{"value":`, and its digits are billed as before,
/// beside the reasoning.
#[tokio::test]
async fn a_reasoned_constrained_decode_draws_its_schedule_after_the_reasoning() {
    let body = |effort: &str| {
        format!(r#"{{"state":"Three boxes and a crate.","reasoning_effort":"{effort}","questions":{{"n":{{"type":"number","instructions":"How many boxes?","digits":2}}}}}}"#)
    };
    let compute = Arc::new(MockCompute::new());
    let (status, unreasoned) = decide(&server(compute).app(), &body("none")).await;
    assert_eq!(status, 200, "{unreasoned}");

    let compute = Arc::new(MockCompute::new());
    let reasoning = encode("count them</think>");
    compute.script(0, &reasoning);
    let (status, response) = decide(&server(compute.clone()).app(), &body("low")).await;
    assert_eq!(status, 200, "{response}");
    assert_eq!(response["answers"]["n"]["type"], "number", "{response}");
    assert_eq!(response["answers"]["n"]["digits"].as_array().map(Vec::len), Some(2), "{response}");

    let asked = prompt(&compute, 0);
    let (start, tail) = prefilled(&compute, 1);
    let read = joined(&[&asked, &reasoning, &[OPENING], &encode(r#"{"value":"#)]);
    assert_eq!(&read[start as usize..], &tail[..], "the forced opening after the reasoning");
    assert!(
        compute.decode_calls().into_iter().flatten().any(|job| job.request == 1 && job.permitted.is_some()),
        "the read draws under its schedule"
    );
    let usage = &response["usage"];
    assert_eq!(usage["output_tokens_details"]["reasoning_tokens"], reasoning.len(), "{usage}");
    assert_eq!(
        usage["output_tokens"].as_u64().unwrap() - reasoning.len() as u64,
        unreasoned["usage"]["output_tokens"].as_u64().unwrap(),
        "the digits billed as before: {usage} {unreasoned}"
    );
}

/// GitHub #1001: a reasoned `number` offers "no value" at its first step
/// after the reasoning as it does unreasoned: the read's prefill measures
/// "null", the answer carries its share under `hidden`, and under `answer`
/// a read that draws it has no value.
#[tokio::test]
async fn a_reasoned_constrained_decode_offers_no_value_after_the_reasoning() {
    let body = |undetermined: &str| {
        format!(r#"{{"state":"A crate.","reasoning_effort":"low","undetermined":"{undetermined}","questions":{{"n":{{"type":"number","instructions":"How many boxes?","digits":2}}}}}}"#)
    };
    for (undetermined, expected) in [
        ("hidden", None),
        ("answer", Some(serde_json::json!({"type": "number", "number": null, "undetermined": 0.75}))),
    ] {
        let compute = Arc::new(MockCompute::new().with_measured_share(0.75));
        compute.script(0, &encode("no count given</think>"));
        let (status, response) = decide(&server(compute.clone()).app(), &body(undetermined)).await;
        assert_eq!(status, 200, "{response}");
        let answer = &response["answers"]["n"];
        assert_eq!(answer["undetermined"], 0.75, "{undetermined}: {response}");
        match expected {
            None => assert!(answer["number"].is_u64(), "{undetermined}: {response}"),
            Some(expected) => assert_eq!(answer, &expected, "{undetermined}: {response}"),
        }
        let read: Vec<_> = compute.prefill_calls().into_iter().flatten().filter(|job| job.request == 1 && job.permitted.is_some()).collect();
        assert_eq!(read.len(), 1, "{undetermined}: the read's prefill draws the first step");
        assert_eq!(read[0].params.measured, Some(NULL), "{undetermined}: and measures null");
    }
}

// ── the read claims the reasoning's prompt ───────────────────────────────

/// The read's prompt begins with the reasoning's, which is kept for it until
/// the request is done: it prefills from the last whole page of that prompt,
/// past the system block, rather than from the system block a decision
/// claims anyway.
#[tokio::test]
async fn the_read_claims_the_reasoning_prompt_and_prefills_only_what_follows_it() {
    let compute = Arc::new(MockCompute::new());
    compute.script(0, &encode("yes</think>"));
    let app = server(compute.clone()).app();
    let instructions = vec!["word"; 80].join(" ");
    let body = format!(
        r#"{{"state":"The payouts have failed for three days.","reasoning_effort":"low","questions":{{"q":{{"type":"noul","instructions":"Is it urgent? {instructions}"}}}}}}"#
    );
    let (status, response) = decide(&app, &body).await;
    assert_eq!(status, 200, "{response}");
    let asked = prompt(&compute, 0);
    let page = SchedulerConfig::default().kv_page_tokens as usize;
    let (start, _) = prefilled(&compute, 1);
    assert_eq!(start as usize, asked.len() / page * page, "the read claims the reasoning prompt's whole pages");
}

// ── what is refused ──────────────────────────────────────────────────────

/// What a reasoned decision cannot be asked, each refused by its code
/// before anything is prefilled: an effort this endpoint does not know, on
/// the request or a question; an effort beside `enable_thinking: false`; one
/// on a `locate`, or reaching one from the request; one whose reasoning at
/// its limit would pass the context.
#[tokio::test]
async fn what_a_reasoned_decision_cannot_be_asked_is_refused_by_its_code() {
    let noul = r#""q":{"type":"noul","instructions":"Is it urgent?"}"#;
    let locate = r#""where":{"type":"locate","instructions":"Which line says it failed?"}"#;
    for (code, limit, body) in [
        ("reasoning_effort_unknown", None, format!(r#"{{"state":"s","reasoning_effort":"deep","questions":{{{noul}}}}}"#)),
        ("reasoning_effort_unknown", None, format!(r#"{{"state":"s","reasoning_effort":3,"questions":{{{noul}}}}}"#)),
        (
            "reasoning_effort_unknown",
            None,
            r#"{"state":"s","questions":{"q":{"type":"noul","instructions":"Is it urgent?","reasoning_effort":"deep"}}}"#.to_owned(),
        ),
        ("malformed_request", None, format!(r#"{{"state":"s","enable_thinking":false,"reasoning_effort":"low","questions":{{{noul}}}}}"#)),
        (
            "reasoning_not_served",
            None,
            r#"{"state":"a\nit failed","questions":{"where":{"type":"locate","instructions":"Which line says it failed?","reasoning_effort":"low"}}}"#.to_owned(),
        ),
        ("reasoning_not_served", None, format!(r#"{{"state":"a\nit failed","reasoning_effort":"low","questions":{{{locate}}}}}"#)),
        ("context_exceeded", Some(u32::MAX / 2), format!(r#"{{"state":"s","reasoning_effort":"low","questions":{{{noul}}}}}"#)),
    ] {
        let compute = Arc::new(MockCompute::new());
        let server = match limit {
            Some(limit) => limited(compute.clone(), limit),
            None => server(compute.clone()),
        };
        let (status, response) = decide(&server.app(), &body).await;
        assert_eq!((status, response["error"]["code"].as_str()), (422, Some(code)), "{body}: {response}");
        assert!(compute.prefill_calls().is_empty(), "{body}: and cost no prefill");
    }
}

/// A `point` the load's calibrated heads answer refuses an effort, naming
/// the chain it could be asked by instead, and the same `point` by the
/// chain reasons.
#[tokio::test]
async fn a_point_answered_by_the_heads_refuses_an_effort_and_one_by_the_chain_reasons() {
    let served = ignis_core::pointing::calibrated_artifacts().next().expect("a calibrated artifact");
    let identity = ignis_core::BlobIdentity { artifact: served, ..ignis_core::BlobIdentity::UNSET };
    let compute = Arc::new(MockCompute::with_blob_identity(identity));
    let app = server(compute.clone()).app();
    let body = r#"{"state":"s","reasoning_effort":"low","questions":{"p":{"type":"point","instructions":"The red circle."}}}"#;
    let (status, response) = decide(&app, body).await;
    assert_eq!((status, response["error"]["code"].as_str()), (422, Some("reasoning_not_served")), "{response}");
    assert!(response["error"]["message"].as_str().is_some_and(|m| m.contains("\"method\": \"chain\"")), "{response}");
    assert!(compute.prefill_calls().is_empty());

    let chain = r#"{"state":"s","reasoning_effort":"low","questions":{"p":{"type":"point","method":"chain","instructions":"The red circle."}}}"#;
    let (status, response) = decide(&app, chain).await;
    // A text state has no image to point at: the chain's own answer, after
    // its reasoning.
    assert_eq!(status, 200, "{response}");
    assert!(generated(&compute, 0), "the chain point reasoned first: {response}");
}
