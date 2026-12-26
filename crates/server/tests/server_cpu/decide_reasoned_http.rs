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
//!
//! GitHub #1003: a `locate` by the shortlist reasons before its last
//! labelled `choice` and not before its narrowing; the attention heads — a
//! head `point` or `box`, a vote — are read after a reasoning where the
//! load's calibration admits them, and otherwise a `point` with no `method`
//! takes the chain and the rest are refused. Both outcomes are held here, on
//! a load whose calibration says each.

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

// ── one deadline, and a reasoning billed whatever its read ───────────────

/// A reasoned question is held to one request timeout, counted from when it
/// is asked, across its reasoning and its read (`docs/user/api/deadlines.md`),
/// and a read that fails after its reasoning still bills the reasoning the
/// model wrote. Here the model thread is held at a gate for most of the
/// timeout in the reasoning's first round and again in the read's: either
/// half fits the timeout, both do not, and the read is answered
/// `not_completed` with the reasoning's tokens in the usage.
#[tokio::test(flavor = "multi_thread")]
async fn a_reasoned_question_is_held_to_one_deadline_and_a_read_that_fails_still_bills_its_reasoning() {
    use std::time::Duration;
    let compute = Arc::new(MockCompute::new());
    let reasoning = encode("count them</think>");
    compute.script(0, &reasoning);
    let (gated, gate) = ignis_core::mock::GatedCompute::new(compute as Arc<dyn ignis_core::Compute>);
    let scheduler = ConcreteScheduler::with_config(
        SchedulerConfig { model: MODEL.into(), ..SchedulerConfig::default() },
        gated.clone() as Arc<dyn ignis_core::Compute>,
    );
    let (timeout, held) = (Duration::from_secs(2), Duration::from_millis(1300));
    let app = Server::new(Engine::new(Box::new(scheduler)), Box::new(ReasoningTemplate))
        .with_decide(decide_group())
        .with_request_timeout(timeout)
        .app();
    // The reasoning is request 0 and the read request 1, whose second digit
    // is its first decode round.
    gated.arm_at(0, 0);
    let holder = std::thread::spawn(move || {
        gate.wait_entered();
        std::thread::sleep(held);
        gated.arm_at(1, 0);
        gate.release();
        gate.wait_entered();
        std::thread::sleep(held);
        gate.release();
    });
    let body = r#"{"state":"Three boxes and a crate.","reasoning_effort":"low","questions":{"n":{"type":"number","instructions":"How many boxes?","digits":2}}}"#;
    let (status, response) = decide(&app, body).await;
    holder.join().expect("the gate's holder");
    assert_eq!(status, 200, "{response}");
    assert_eq!(response["answers"]["n"]["code"], "not_completed", "the two halves passed one timeout: {response}");
    let usage = &response["usage"];
    assert_eq!(usage["output_tokens_details"]["reasoning_tokens"], reasoning.len(), "the reasoning is billed: {usage}");
    assert_eq!(usage["output_tokens"], reasoning.len(), "and nothing else was written: {usage}");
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

/// GitHub #1025: each reasoned question's read is counted by whether it
/// claimed what its reasoning's prompt kept, and answered either way: past
/// the last image of a state that has one, its system block's evidence, or,
/// with the evidence in text parts or under one page, its opener's page; lost
/// where another request holds the one slot, and never kept on a load with
/// no slot.
#[tokio::test]
async fn a_reasoned_read_is_counted_by_what_it_claimed_of_its_reasonings_prompt_and_answered_either_way() {
    use ignis_server::metrics::{FollowerPrefix, FollowerStep};
    let long = vec!["word"; 150].join(" ");
    let noul = |state: &str| {
        format!(r#"{{"state":{state},"reasoning_effort":"low","questions":{{"q":{{"type":"noul","instructions":"Is it urgent?"}}}}}}"#)
    };
    let json = noul(&format!(r#""{long}""#));
    let parts = noul(&format!(r#"[{{"type":"text","text":"{long}"}}]"#));
    let counts = |server: &Server| {
        let metrics = server.metrics.as_ref().expect("metrics on");
        [FollowerPrefix::Claimed, FollowerPrefix::Lost, FollowerPrefix::Unkept].map(|prefix| metrics.follower_steps(FollowerStep::Reasoned, prefix))
    };
    // `held` generates on while the question is asked, its prompt's page in
    // the one slot.
    let over = |slots: u32| {
        let scheduler = ConcreteScheduler::with_config(
            SchedulerConfig {
                model: MODEL.into(),
                retained_slots: slots,
                max_sequence_tokens: 8_000_000,
                kv_capacity_pages: 1_000_000,
                ..SchedulerConfig::default()
            },
            Arc::new(MockCompute::new()) as Arc<dyn ignis_core::Compute>,
        );
        Server::new(Engine::new(Box::new(scheduler)), Box::new(crate::reasoning_template::OpenerTemplate))
            .with_decide(DecideGroup { thinking_budget: 3, ..DecideGroup::default() })
            .with_metrics()
    };
    let slots = SchedulerConfig::default().retained_slots;
    let short = noul(r#""Late.""#);
    for (what, slots, held, body, expected) in [
        ("evidence in the system block", slots, false, &json, [1, 0, 0]),
        ("evidence in text parts", slots, false, &parts, [1, 0, 0]),
        ("no slot free", 1, true, &json, [0, 1, 0]),
        ("text parts, no slot free", 1, true, &parts, [0, 1, 0]),
        ("no slot on the load", 0, false, &json, [0, 0, 1]),
        ("evidence under a page", slots, false, &short, [1, 0, 0]),
    ] {
        let server = over(slots);
        let holder = if held {
            let engine = server.active().text_engine().clone();
            let input = ignis_core::types::RequestInput {
                decision: None,
                constrained: None,
                forced_literal: None,
                grammar: None,
                warm_up: false,
                multimodal: None,
                opener_tokens: None,
                user_turn_tokens: None,
                system_block_tokens: None,
                reuse_boundaries: Vec::new(),
                model: MODEL.into(),
                tokens: (0..64).collect(),
                params: ignis_core::types::DecodeParams { max_tokens: Some(7_000_000), ..Default::default() },
            };
            let (id, mut events) = engine.submit(input, ignis_core::types::RequestClass::Interactive).await.expect("admitted");
            while !matches!(events.recv().await.expect("it generates"), ignis_core::types::SchedEvent::Token { .. }) {}
            Some((engine, id, events))
        } else {
            None
        };
        let (status, response) = decide(&server.app(), body).await;
        assert_eq!((status, response["answers"]["q"]["type"].as_str()), (200, Some("noul")), "{what}: {response}");
        assert_eq!(counts(&server), expected, "{what}: claimed, lost, unkept");
        if let Some((engine, id, _events)) = holder {
            engine.cancel(id);
        }
    }

    let server = with_images(over(slots));
    let (status, response) = decide(&server.app(), &over_image(r#""q":{"type":"noul","instructions":"Is it a button?"}"#, "low")).await;
    assert_eq!((status, response["answers"]["q"]["type"].as_str()), (200, Some("noul")), "{response}");
    assert_eq!(counts(&server), [1, 0, 0], "a state with an image: claimed, lost, unkept");
}

/// `over_image`'s reasoned `noul`, its read under 64 tokens past its
/// reasoning's opener, on a load at the served leaf's widths: what it asked of
/// `compute`, its picture's end, and its read counted claimed.
async fn short_reasoned_read_over_a_picture(prompt_keys_by_chunk: bool) -> (Arc<MockCompute>, std::ops::Range<usize>) {
    use ignis_server::metrics::{FollowerPrefix, FollowerStep};
    let compute = Arc::new(MockCompute::new());
    let config = SchedulerConfig { model: MODEL.into(), kv_page_tokens: 64, gdn_prefill_min_tokens: 64, prompt_keys_by_chunk, ..SchedulerConfig::default() };
    let scheduler = ConcreteScheduler::with_config(config, compute.clone() as Arc<dyn ignis_core::Compute>);
    let server = with_images(
        Server::new(Engine::new(Box::new(scheduler)), Box::new(crate::reasoning_template::OpenerTemplate))
            .with_decide(DecideGroup { thinking_budget: 3, ..DecideGroup::default() })
            .with_metrics(),
    );
    let (status, response) = decide(&server.app(), &over_image(r#""q":{"type":"noul","instructions":"Is it a button?"}"#, "low")).await;
    assert_eq!((status, response["answers"]["q"]["type"].as_str()), (200, Some("noul")), "{response}");
    let picture = compute.prefill_calls()[0][0].multimodal.as_ref().expect("the state's picture").media[0].token_span;
    let metrics = server.metrics.as_ref().expect("metrics on");
    let counts = [FollowerPrefix::Claimed, FollowerPrefix::Lost, FollowerPrefix::Unkept]
        .map(|prefix| metrics.follower_steps(FollowerStep::Reasoned, prefix));
    assert_eq!(counts, [1, 0, 0], "claimed, lost, unkept");
    (compute, picture.begin..picture.begin + picture.count)
}

/// GitHub #1032: a read with under 64 tokens after its reasoning's opener
/// resumes from the page its reasoning's prompt was kept to, inside the
/// picture.
#[tokio::test]
async fn a_short_reasoned_read_over_a_picture_claims_all_but_its_last_rows() {
    let (compute, picture) = short_reasoned_read_over_a_picture(false).await;
    let (start, tokens) = prefilled(&compute, 1);
    assert!(picture.start < start as usize && start as usize + 2 * 64 > picture.end, "resumed at {start}, the picture at {picture:?}");
    assert!((64..2 * 64 + 64).contains(&tokens.len()), "{} tokens read", tokens.len());
}

/// GitHub #1032: but where the prompt attention reads a key by the chunk it
/// falls in, from the checkpoint its reasoning captured at its opener, past
/// the picture, as before a question had cuts.
#[tokio::test]
async fn where_keys_are_read_by_their_chunk_a_short_reasoned_read_over_a_picture_claims_its_reasonings_checkpoint() {
    let (compute, picture) = short_reasoned_read_over_a_picture(true).await;
    let calls = compute.prefill_calls();
    let captured = calls.iter().flatten().find_map(|job| job.capture_checkpoint).expect("the reasoning captures at its opener").tokens;
    let (start, _) = prefilled(&compute, 1);
    assert!(start == captured && start as usize >= picture.end, "resumed at {start}, captured at {captured}, the picture at {picture:?}");
}

// ── what is refused ──────────────────────────────────────────────────────

/// What a reasoned decision cannot be asked, each refused by its code
/// before anything is prefilled: an effort this endpoint does not know, or
/// one that is not a string, on the request or a question; an effort beside
/// `enable_thinking: false`, the request's or a question's; one whose
/// reasoning at its limit would pass the context.
#[tokio::test]
async fn what_a_reasoned_decision_cannot_be_asked_is_refused_by_its_code() {
    let noul = r#""q":{"type":"noul","instructions":"Is it urgent?"}"#;
    for (code, limit, body) in [
        ("reasoning_effort_unknown", None, format!(r#"{{"state":"s","reasoning_effort":"deep","questions":{{{noul}}}}}"#)),
        ("reasoning_effort_unknown", None, format!(r#"{{"state":"s","reasoning_effort":3,"questions":{{{noul}}}}}"#)),
        (
            "reasoning_effort_unknown",
            None,
            r#"{"state":"s","questions":{"q":{"type":"noul","instructions":"Is it urgent?","reasoning_effort":"deep"}}}"#.to_owned(),
        ),
        (
            "reasoning_effort_unknown",
            None,
            r#"{"state":"s","questions":{"q":{"type":"noul","instructions":"Is it urgent?","reasoning_effort":3}}}"#.to_owned(),
        ),
        ("malformed_request", None, format!(r#"{{"state":"s","enable_thinking":false,"reasoning_effort":"low","questions":{{{noul}}}}}"#)),
        (
            "malformed_request",
            None,
            r#"{"state":"s","enable_thinking":false,"questions":{"q":{"type":"noul","instructions":"Is it urgent?","reasoning_effort":"low"}}}"#.to_owned(),
        ),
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

// ── the heads after a reasoning (GitHub #1003) ──────────────────────────

/// A mock whose backend reports the served artifact's hash, so the server's
/// own lookups find its pointing and its `locate` calibrations.
fn calibrated_compute() -> Arc<MockCompute> {
    let served = ignis_core::pointing::calibrated_artifacts().next().expect("a calibrated artifact");
    Arc::new(MockCompute::with_blob_identity(ignis_core::BlobIdentity { artifact: served, ..ignis_core::BlobIdentity::UNSET }))
}

/// GitHub #1007: on Flash-Next's identity a reasoned decision is served as
/// on the 27B's: the reasoning generates in a request of its own, and the
/// answer is read after it by a readout that generates nothing.
#[tokio::test]
async fn on_flash_next_a_reasoned_readout_is_read_after_its_reasoning() {
    let compute = Arc::new(MockCompute::new());
    let reasoning = encode("the text says so</think>");
    compute.script(0, &reasoning);
    let app = server(compute.clone()).with_family(ignis_core::compute::ModelFamily::FlashNext).app();
    let body = r#"{"state":"The payouts have failed for three days.","reasoning_effort":"medium","questions":{"q":{"type":"noul","instructions":"Is it urgent?"}}}"#;
    let (status, response) = decide(&app, body).await;
    assert_eq!((status, response["answers"]["q"]["type"].as_str()), (200, Some("noul")), "{response}");
    assert!(generated(&compute, 0) && read_answers(&compute, 0).is_none(), "the reasoning generates and reads nothing");
    assert_eq!(read_answers(&compute, 1), Some(2), "the answer is read by the noul's two answer tokens");
    assert!(!generated(&compute, 1), "and the read generates nothing");
    assert_eq!(response["usage"]["output_tokens_details"]["reasoning_tokens"], reasoning.len(), "{response}");
}

/// A calibrated load that takes images, its reasonings limited to three
/// tokens (a scripted one is `ok</think>`), whose calibration admits its heads after a reasoning — the
/// pointing head and set for a `point` and a `box`, and the vote — or not.
fn heads(compute: Arc<MockCompute>, admitted: bool) -> Server {
    let server = seeing(compute);
    server.update_active(|model| {
        model.calibration = model.calibration.map(|calibration| ignis_core::pointing::Calibration {
            point_after_reasoning: admitted,
            box_after_reasoning: admitted,
            ..calibration
        });
        model.locate = model
            .locate
            .map(|calibration| ignis_core::locate::LocateCalibration { vote_after_reasoning: admitted, ..calibration });
    });
    assert!(server.active().calibration.is_some() && server.active().locate.is_some(), "the served hash is calibrated");
    server
}

/// A load that takes images, its reasonings limited to three tokens.
fn seeing(compute: Arc<MockCompute>) -> Server {
    with_images(limited(compute, 3))
}

/// `server`, taking images.
fn with_images(server: Server) -> Server {
    use crate::support::media::processor;
    use ignis_server::media::{MediaAcquirer, MediaPolicy};
    let limits = ignis_artifact::vision::ProcessorOptions {
        min_pixels: 32 * 32,
        max_pixels: 1 << 20,
        max_encoded_media_bytes: 1 << 20,
        max_decoded_pixels: 1 << 20,
        max_raw_patches: 1 << 16,
        max_vision_tokens: 1 << 14,
    };
    server
        .with_request_timeout(std::time::Duration::from_secs(10))
        .with_media(Arc::new(MediaAcquirer::new(Arc::new(processor(limits.clone())), limits, MediaPolicy::new(false, 1 << 20))))
}

/// `questions` over a 640x360 image, at `effort`, the reasoning's text asked
/// for.
fn over_image(questions: &str, effort: &str) -> String {
    use crate::support::media::{data_uri, png};
    format!(
        r#"{{"state":[{{"type":"image_url","image_url":{{"url":"{}"}}}}],"reasoning_effort":"{effort}","include_reasoning":true,"questions":{{{questions}}}}}"#,
        data_uri(&png(640, 360))
    )
}

/// The attention readout `request` asked for at its prefill's last chunk.
fn attention(compute: &MockCompute, request: u64) -> Option<ignis_core::pointing::AttentionQuery> {
    compute.prefill_calls().into_iter().flatten().filter(|job| job.request == request).last().and_then(|job| job.attention)
}

const VOTE: &str = r#"{"state":"the queue drained\nthe disk filled up\nthe pod restarted","reasoning_effort":"low","questions":{"v":{"type":"locate","instructions":"Which line says the disk is full?","method":"vote","compression":"none"}}}"#;

/// Where the calibration does not admit the heads after a reasoning: a
/// `point` with no `method` is answered by the digit chain after its
/// reasoning, prepared as the chain's point — the heads' answer without
/// one — and a `point` or a `box`
/// asked of the heads by name, and a vote, refuse the effort by their own
/// code, naming what they can be asked by instead, before any prefill.
#[tokio::test]
async fn where_the_heads_are_not_admitted_after_a_reasoning_a_point_takes_the_chain_and_the_rest_are_refused() {
    let point = r#""p":{"type":"point","instructions":"The blue button."}"#;
    let compute = calibrated_compute();
    let reasoning = encode("ok</think>");
    compute.script(0, &reasoning);
    let server = heads(compute.clone(), false);
    let (status, response) = decide(&server.app(), &over_image(point, "low")).await;
    assert_eq!(status, 200, "{response}");
    assert_eq!(response["answers"]["p"]["method"], "chain", "{response}");
    assert_eq!(response["answers"]["p"]["reasoning_content"], "ok", "{response}");
    assert!(generated(&compute, 0), "it reasoned first");
    assert!(attention(&compute, 1).is_none(), "and its read reads no heads");

    // Prepared as the chain's point: the undetermined option the request
    // asks for, which a head point does not read, reaches it.
    let compute = calibrated_compute();
    let hidden = over_image(point, "low").replacen(r#""reasoning_effort""#, r#""undetermined":"hidden","reasoning_effort""#, 1);
    let (status, response) = decide(&heads(compute, false).app(), &hidden).await;
    assert_eq!((status, &response["answers"]["p"]["method"]), (200, &JsonValue::from("chain")), "{response}");
    assert!(response["answers"]["p"]["undetermined"].is_f64(), "the chain's \"no value\" share: {response}");

    let compute = calibrated_compute();
    let (status, response) = decide(&heads(compute, false).app(), &over_image(point, "none")).await;
    assert_eq!((status, &response["answers"]["p"]["method"]), (200, &JsonValue::from("head")), "unreasoned, the heads': {response}");

    for (body, instead) in [
        (over_image(r#""p":{"type":"point","instructions":"The blue button.","method":"head"}"#, "low"), "\"method\": \"chain\""),
        (over_image(r#""b":{"type":"box","instructions":"The blue button.","method":"head"}"#, "low"), "\"method\": \"chain\""),
        (VOTE.to_owned(), "\"method\": \"shortlist\""),
    ] {
        let compute = calibrated_compute();
        let (status, response) = decide(&heads(compute.clone(), false).app(), &body).await;
        assert_eq!((status, response["error"]["code"].as_str()), (422, Some("heads_uncalibrated_after_reasoning")), "{response}");
        assert!(response["error"]["message"].as_str().is_some_and(|m| m.contains(instead)), "{response}");
        assert!(compute.prefill_calls().is_empty(), "and cost no prefill");
    }
}

/// GitHub #1011: Qwen4-35B-A3B's calibrations admit no head after a
/// reasoning (GitHub #993: the heads miss there). On its trellis file, the
/// image within its size (moved to 100 cells), a reasoned `point` with no
/// `method` is the chain's, and one asked of the heads by name is refused
/// before any prefill; unreasoned, the heads answer.
#[tokio::test]
async fn on_qwen4_a_reasoned_point_is_the_chains_and_the_heads_asked_by_name_are_refused() {
    let trellis = "c6e645474d9e5c20c127cb497c43d70dab47ae5211752297b6546be683d40508";
    let qwen4 = || {
        Arc::new(MockCompute::with_blob_identity(ignis_core::BlobIdentity {
            artifact: ignis_core::ArtifactHash::from_hex(trellis).expect("a content hash"),
            ..ignis_core::BlobIdentity::UNSET
        }))
    };
    let on_qwen4 = |compute: Arc<MockCompute>| {
        let server = seeing(compute).with_family(ignis_core::compute::ModelFamily::Qwen4_35bA3b).with_head_cells(Some(100), None).expect("under the largest size");
        let calibration = server.active().calibration.expect("the trellis file's");
        assert!(!calibration.point_after_reasoning && !calibration.box_after_reasoning);
        server
    };
    let point = r#""p":{"type":"point","instructions":"The blue button."}"#;
    let compute = qwen4();
    compute.script(0, &encode("ok</think>"));
    let (status, response) = decide(&on_qwen4(compute.clone()).app(), &over_image(point, "low")).await;
    assert_eq!((status, &response["answers"]["p"]["method"]), (200, &JsonValue::from("chain")), "{response}");
    assert!(generated(&compute, 0), "it reasoned first");
    assert!(attention(&compute, 1).is_none(), "and its read reads no heads");

    let (status, response) = decide(&on_qwen4(qwen4()).app(), &over_image(point, "none")).await;
    assert_eq!((status, &response["answers"]["p"]["method"]), (200, &JsonValue::from("head")), "unreasoned: {response}");

    let compute = qwen4();
    let named = over_image(r#""p":{"type":"point","instructions":"The blue button.","method":"head"}"#, "low");
    let (status, response) = decide(&on_qwen4(compute.clone()).app(), &named).await;
    assert_eq!((status, response["error"]["code"].as_str()), (422, Some("heads_uncalibrated_after_reasoning")), "{response}");
    assert!(compute.prefill_calls().is_empty(), "and cost no prefill");
}

/// Where the calibration admits the heads after a reasoning, a `point` with
/// no `method` and a `box` asked of the heads reason first and are read by
/// the heads at the position after the reasoning, its close and the answer's
/// forced opening — over the image's keys — generating nothing more; the
/// reasoning's tokens are in the usage and its text in the answer.
#[tokio::test]
async fn where_the_heads_are_admitted_after_a_reasoning_they_are_read_after_it() {
    for (kind, method) in [("point", ""), ("box", r#","method":"head""#)] {
        let compute = calibrated_compute();
        let reasoning = encode("ok</think>");
        compute.script(0, &reasoning);
        let questions = format!(r#""q":{{"type":"{kind}","instructions":"The blue button."{method}}}"#);
        let (status, response) = decide(&heads(compute.clone(), true).app(), &over_image(&questions, "low")).await;
        assert_eq!(status, 200, "{kind}: {response}");
        let answer = &response["answers"]["q"];
        assert_eq!((&answer["type"], &answer["method"]), (&JsonValue::from(kind), &JsonValue::from("head")), "{response}");
        assert_eq!(answer["reasoning_content"], "ok", "{response}");

        assert!(generated(&compute, 0), "{kind}: the reasoning holds a lane");
        assert!(attention(&compute, 0).is_none(), "{kind}: and reads no heads");
        let read = attention(&compute, 1).unwrap_or_else(|| panic!("{kind}: the read reads the heads"));
        let jobs: Vec<_> = compute.prefill_calls().into_iter().flatten().filter(|job| job.request == 1).collect();
        let item = &jobs.last().and_then(|job| job.multimodal.clone()).expect("an image prompt").media[0];
        assert_eq!(
            (read.key_begin as usize, read.key_count as usize),
            (item.token_span.begin, item.token_span.count),
            "{kind}: over the image's placeholders"
        );
        assert!(!generated(&compute, 1), "{kind}: the read generates nothing");
        let asked = prompt(&compute, 0);
        let (start, tail) = prefilled(&compute, 1);
        let whole = joined(&[&asked, &reasoning, &[OPENING], &encode(r#"{"x":"#)]);
        assert_eq!(&whole[start as usize..], &tail[..], "{kind}: read after the reasoning, at the point's opening");
        let usage = &response["usage"];
        assert_eq!(usage["output_tokens"], reasoning.len(), "{kind}: {usage}");
        assert_eq!(usage["output_tokens_details"]["reasoning_tokens"], reasoning.len(), "{kind}: {usage}");
    }
}

/// A vote its calibration admits after a reasoning reasons first, and its
/// rows are read after the reasoning at the copy scaffold, over the state's
/// keys; its content-free baseline is read as every vote's is, unreasoned.
#[tokio::test]
async fn a_vote_admitted_after_a_reasoning_reads_its_rows_after_it_against_an_unreasoned_baseline() {
    let compute = calibrated_compute();
    let reasoning = encode("ok</think>");
    compute.script(0, &reasoning);
    let (status, response) = decide(&heads(compute.clone(), true).app(), VOTE).await;
    assert_eq!(status, 200, "{response}");
    let answer = &response["answers"]["v"];
    assert_eq!((&answer["type"], &answer["method"]), (&JsonValue::from("locate"), &JsonValue::from("vote")), "{response}");
    assert!(answer["segment"].as_u64().is_some_and(|segment| segment < 3), "{response}");

    let asked = prompt(&compute, 0);
    let (start, tail) = prefilled(&compute, 1);
    let read = attention(&compute, 1).expect("the read reads the heads' rows");
    assert!(read.key_begin as usize + (read.key_count as usize) < asked.len(), "over the state, inside the reasoning's prompt");
    let whole = joined(&[&asked, &reasoning, &[OPENING], &encode(ignis_server::locate::COPY_OPENING)]);
    assert_eq!(&whole[start as usize..], &tail[..], "read after the reasoning, at the copy scaffold");
    let requests: Vec<u64> = compute.decode_calls().into_iter().flatten().map(|job| job.request).collect();
    assert!(requests.iter().all(|&request| request == 0), "only the reasoning generates: {requests:?}");
    let baseline = attention(&compute, 2).expect("the baseline reads the heads' rows");
    assert_eq!((baseline.key_begin, baseline.key_count), (read.key_begin, read.key_count), "over the same keys");
    let (_, baseline_tail) = prefilled(&compute, 2);
    let scaffold = joined(&[&[THINK_END, OPENING], &encode(ignis_server::locate::COPY_OPENING)]);
    assert!(baseline_tail.ends_with(&scaffold), "unreasoned: an empty reasoning before its scaffold");
    assert_eq!(response["usage"]["output_tokens_details"]["reasoning_tokens"], reasoning.len(), "{response}");
}

// ── a locate by the shortlist (GitHub #1003) ────────────────────────────

/// A log of three kinds of line, the last kind once: a fold's two levels.
fn log() -> String {
    let mut lines = Vec::new();
    for i in 0..12 {
        lines.push(format!("10:{i:02} pod-{i} started on node{}", i % 3));
        lines.push(format!("10:{i:02} queue q{i} drained"));
    }
    lines.push("10:30 disk on node2 is full".to_owned());
    serde_json::to_string(&lines.join("\n")).unwrap()
}

/// A `locate` by the shortlist asked with an effort reasons before each step
/// of its last request — the labelled `choice`, its "none" variant and a
/// folded log's yes/no, each on its own — and before nothing else: the
/// heads' readings, their baselines and the fold's first `choice` generate
/// nothing. The reasoning's tokens are in the usage, and the answer carries
/// its last `choice`'s text.
#[tokio::test]
async fn a_shortlist_reasons_before_its_last_choice_and_not_before_its_narrowing() {
    let compute = calibrated_compute();
    let body = format!(
        r#"{{"state":{},"reasoning_effort":"low","include_reasoning":true,"questions":{{"q":{{"type":"locate","instructions":"Which line says a disk is full?","kind":"log","compression":"template_fold"}}}}}}"#,
        log()
    );
    let (status, response) = decide(&heads(compute.clone(), false).app(), &body).await;
    assert_eq!(status, 200, "{response}");
    let answer = &response["answers"]["q"];
    assert_eq!((&answer["type"], &answer["method"]), (&JsonValue::from("locate"), &JsonValue::from("shortlist")), "{response}");
    assert!(answer["found"].as_f64().is_some(), "{response}");
    assert!(answer["reasoning_content"].is_string(), "its last choice's text: {response}");

    let reasoned: std::collections::BTreeSet<u64> = compute.decode_calls().into_iter().flatten().map(|job| job.request).collect();
    assert_eq!(reasoned.len(), 3, "the choice, its none variant and the yes/no each reason: {reasoned:?}");
    for &request in &reasoned {
        assert_eq!(read_answers(&compute, request), None, "a reasoning reads nothing");
        assert!(attention(&compute, request).is_none(), "nor the heads");
    }
    let written = response["usage"]["output_tokens_details"]["reasoning_tokens"].as_u64().expect("reasoned");
    assert!((3..=9).contains(&written), "three reasonings of at most three tokens: {response}");
    assert_eq!(response["usage"]["output_tokens"], written, "a locate generates nothing else: {response}");
}

/// A reasoned decision is answered wherever its reasoning prompt's end falls
/// against a KV page (GitHub #1003): with the generation opener a page below
/// the prompt's end, the reasoning — which captures a checkpoint at its
/// opener — keeps its prompt for the read at a point the scheduler can cut
/// at. Over a template that says where its opener is, every offset of the
/// prompt's end within a page is asked.
#[tokio::test]
async fn a_reasoned_decision_is_answered_wherever_its_prompt_ends_against_a_page() {
    let page = SchedulerConfig::default().kv_page_tokens as usize;
    for words in 0..page {
        let compute = Arc::new(MockCompute::new());
        compute.script(0, &encode("ok</think>"));
        let scheduler = ConcreteScheduler::with_config(
            SchedulerConfig { model: MODEL.into(), ..SchedulerConfig::default() },
            compute.clone() as Arc<dyn ignis_core::Compute>,
        );
        let app = Server::new(Engine::new(Box::new(scheduler)), Box::new(crate::reasoning_template::OpenerTemplate))
            .with_decide(DecideGroup { thinking_budget: 3, ..DecideGroup::default() })
            .with_request_timeout(std::time::Duration::from_secs(10))
            .app();
        let padding = vec!["word"; words].join(" ");
        let body = format!(
            r#"{{"state":"The payouts have failed for three days, and every retry since Monday was refused by the bank.","reasoning_effort":"low","questions":{{"q":{{"type":"noul","instructions":"Is it urgent? {padding}"}}}}}}"#
        );
        let (status, response) = decide(&app, &body).await;
        assert_eq!(status, 200, "{words}: {response}");
        assert_eq!(response["answers"]["q"]["type"], "noul", "{words}: {response}");
    }
}

