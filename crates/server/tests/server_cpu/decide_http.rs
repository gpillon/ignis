//! GitHub #239 — `POST /v1/decide` over the HTTP surface, end to end
//! through a real `ConcreteScheduler` on the deterministic `MockCompute`
//! (ADR 0006): no GPU anywhere.
//!
//! What the mock can and cannot say. Its readout is deterministic but
//! arbitrary — it models a distribution, not this model's — so nothing here
//! asserts *which* option wins. What it does assert is everything the
//! endpoint is responsible for: the shape Jev's clients expect, that a
//! refusal costs no prefill, and that a decision generates nothing.

use std::sync::Arc;

use axum::body::{Body, to_bytes};
use axum::http::Request;
use tower::ServiceExt;

use ignis_core::decision::{AnswerAlphabet, LabelTokenizer};
use ignis_core::pointing::{ALLOWANCE_FLAT, ALLOWANCE_PER_N};
use ignis_core::mock::MockCompute;
use ignis_core::types::TokenId;
use ignis_core::{ConcreteScheduler, SchedulerConfig};
use ignis_server::Server;
use ignis_server::engine::Engine;
use ignis_server::decoder::TokenDecoder;
use ignis_server::template::{
    ChatMessage, RenderedPrompt, SimpleTemplateProvider, TemplateProvider, TemplateRejection,
};
use ignis_server::thinking::{ThinkingCapabilities, ThinkingOptions};
use serde_json::{Value as JsonValue, json};

const MODEL: &str = "test-model";

/// A tokenizer wide enough to reach the 256-option ceiling: every single
/// character and every uppercase bigram, 738 labels.
struct WideTokenizer(Vec<String>);

impl WideTokenizer {
    fn new() -> Self {
        let mut entries: Vec<String> = ('A'..='Z')
            .chain('a'..='z')
            .chain('0'..='9')
            .map(|c| c.to_string())
            .collect();
        for a in 'A'..='Z' {
            for b in 'A'..='Z' {
                entries.push(format!("{a}{b}"));
            }
        }
        Self(entries)
    }
}

impl LabelTokenizer for WideTokenizer {
    fn encode(&self, text: &str) -> Option<Vec<TokenId>> {
        self.0
            .iter()
            .position(|entry| entry == text)
            .map(|index| vec![index as TokenId])
    }

    fn decode(&self, ids: &[TokenId]) -> Option<String> {
        ids.iter()
            .map(|&id| self.0.get(id as usize).cloned())
            .collect::<Option<Vec<String>>>()
            .map(|pieces| pieces.concat())
    }
}

/// [`SimpleTemplateProvider`] with an answer alphabet, which the real
/// provider gets from the loaded artifact's tokenizer. Without one
/// `/v1/decide` refuses every request, which is the right behaviour for a
/// load that cannot name answers and the wrong fixture for testing one.
///
/// It also reports a **system block** the placeholder does not (GitHub
/// #240). The placeholder renders no chat markers at all, so it has no
/// structure to report and nothing it produces is ever reused — which
/// makes it unable to show the one thing a fan-out is for. Here the block
/// is exactly the first message when it is the system one, which is what
/// the real template's block is too: the instruction and, since #240, the
/// evidence.
struct DecidingTemplate;

/// How many of `messages`' tokens the leading system message accounts for,
/// under [`SimpleTemplateProvider`]'s one-token-per-word rendering.
fn system_block_of(messages: &[ChatMessage]) -> Option<u32> {
    let first = messages.first().filter(|m| m.role == "system")?;
    let words = first.content.text().split_whitespace().count() as u32;
    (words > 0).then_some(words)
}

impl TemplateProvider for DecidingTemplate {
    fn apply_chat_template(
        &self,
        messages: &[ChatMessage],
        options: &ThinkingOptions,
        tools: &[JsonValue],
    ) -> Result<RenderedPrompt, TemplateRejection> {
        let mut rendered = SimpleTemplateProvider.apply_chat_template(messages, options, tools)?;
        rendered.system_block_tokens = system_block_of(messages);
        Ok(rendered)
    }

    /// The placeholder's text and word offsets (GitHub #275), which is what
    /// a `locate` maps its segments by.
    fn apply_chat_template_with_text(
        &self,
        messages: &[ChatMessage],
        options: &ThinkingOptions,
        tools: &[JsonValue],
    ) -> Result<RenderedPrompt, TemplateRejection> {
        let mut rendered = SimpleTemplateProvider.apply_chat_template_with_text(messages, options, tools)?;
        rendered.system_block_tokens = system_block_of(messages);
        Ok(rendered)
    }

    fn answer_alphabet(&self) -> AnswerAlphabet {
        AnswerAlphabet::from_tokenizer(&WideTokenizer::new())
    }

    fn prepare_multimodal(
        &self,
        messages: &[ChatMessage],
        options: &ThinkingOptions,
        tools: &[JsonValue],
        media: Vec<ignis_artifact::vision::PreparedMedia>,
    ) -> Result<(RenderedPrompt, ignis_core::vision::Multimodal), ignis_server::template::ContentRejection>
    {
        let (mut rendered, multimodal) =
            SimpleTemplateProvider.prepare_multimodal(messages, options, tools, media)?;
        rendered.system_block_tokens = system_block_of(messages);
        Ok((rendered, multimodal))
    }

    /// One token per character (GitHub #242): every digit is a single
    /// vocabulary entry, which is what a forced alphabet needs, and an
    /// arbitrary literal has an encoding. The ids are the characters' own,
    /// so a test can read a forced prefix straight out of the prompt.
    /// "null" alone is one token of its own, [`NULL`] (GitHub #1001), as the
    /// served models' tokenizers spell it; [`SplitsNull`] spells it per
    /// character.
    fn encode_literal(&self, text: &str) -> Option<Vec<TokenId>> {
        match text {
            "null" => Some(vec![NULL]),
            _ => Some(text.chars().map(|c| c as TokenId).collect()),
        }
    }

    fn render_tokens(&self, tokens: &[TokenId]) -> String {
        SimpleTemplateProvider.render_tokens(tokens)
    }

    fn thinking_capabilities(&self) -> ThinkingCapabilities {
        SimpleTemplateProvider.thinking_capabilities()
    }

    fn token_decoder(&self) -> Box<dyn TokenDecoder> {
        SimpleTemplateProvider.token_decoder()
    }
}

/// "null" in [`DecidingTemplate`]'s tokenizer (GitHub #1001): an id no
/// character takes.
const NULL: TokenId = 2_000_000;

/// [`DecidingTemplate`] with a tokenizer that splits "null" into its four
/// characters (GitHub #1001): a load on which a constrained decode cannot
/// offer "no value".
struct SplitsNull;

impl TemplateProvider for SplitsNull {
    fn apply_chat_template(
        &self,
        messages: &[ChatMessage],
        options: &ThinkingOptions,
        tools: &[JsonValue],
    ) -> Result<RenderedPrompt, TemplateRejection> {
        DecidingTemplate.apply_chat_template(messages, options, tools)
    }

    fn answer_alphabet(&self) -> AnswerAlphabet {
        DecidingTemplate.answer_alphabet()
    }

    fn encode_literal(&self, text: &str) -> Option<Vec<TokenId>> {
        Some(text.chars().map(|c| c as TokenId).collect())
    }

    fn render_tokens(&self, tokens: &[TokenId]) -> String {
        DecidingTemplate.render_tokens(tokens)
    }

    fn thinking_capabilities(&self) -> ThinkingCapabilities {
        DecidingTemplate.thinking_capabilities()
    }

    fn token_decoder(&self) -> Box<dyn TokenDecoder> {
        DecidingTemplate.token_decoder()
    }
}

fn app(compute: Arc<MockCompute>) -> axum::Router {
    server(compute).app()
}

fn server(compute: Arc<MockCompute>) -> Server {
    server_over(compute)
}

/// [`server`] with `decide.undetermined` at `off` (GitHub #1000): a request
/// that says nothing is asked the decision served before the undetermined
/// option existed, the one this file's pinned answers were captured on.
fn server_off(compute: Arc<MockCompute>) -> Server {
    server(compute).with_decide(ignis_server::config::schema::DecideGroup {
        undetermined: ignis_server::decide::Undetermined::Off,
        ..Default::default()
    })
}

/// [`server`] over any compute, for the fan-out tests' decorators.
fn server_over(compute: Arc<dyn ignis_core::Compute>) -> Server {
    Server::new(Engine::new(Box::new(scheduler_over(compute))), Box::new(DecidingTemplate))
}

fn scheduler_over(compute: Arc<dyn ignis_core::Compute>) -> ConcreteScheduler {
    scheduler_admitting(compute, SchedulerConfig::default().max_in_flight)
}

fn scheduler_admitting(
    compute: Arc<dyn ignis_core::Compute>,
    max_in_flight: usize,
) -> ConcreteScheduler {
    ConcreteScheduler::with_config(
        SchedulerConfig {
            model: MODEL.into(),
            max_in_flight,
            ..SchedulerConfig::default()
        },
        compute,
    )
}

/// POST raw JSON text — never a `serde_json::Value`, whose object is sorted
/// in this build and would lose the declared option order on the way in.
async fn post(app: &axum::Router, path: &str, body: &str) -> (u16, JsonValue) {
    let request = Request::builder()
        .method("POST")
        .uri(path)
        .header("content-type", "application/json")
        .body(Body::from(body.to_owned().into_bytes()))
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status().as_u16();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    let json = serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("the response is JSON ({e}): {text}"));
    (status, json)
}

async fn decide(app: &axum::Router, body: &str) -> (u16, JsonValue) {
    post(app, "/v1/decide", body).await
}

// ── Jev's documented examples over the wire (acceptance 1, 9) ────────────

const JEV_NOUL: &str = r#"{
  "state": "Help! My payouts have been failing for 3 days.",
  "model": "test-model",
  "questions": {
    "is_urgent": {
      "type": "noul",
      "instructions": "Does this convey urgency?",
      "criteria": { "true": "Explicitly time-sensitive", "false": "No urgency expressed" }
    }
  }
}"#;

const JEV_CHOICE: &str = r#"{
  "state": "Help! My payouts have been failing for 3 days.",
  "model": "test-model",
  "questions": {
    "department": {
      "type": "choice",
      "instructions": "Which team should handle this?",
      "criteria": {
        "billing": "Payments, invoicing, refunds",
        "technical": "Bugs, outages, integrations",
        "sales": "Pricing, upgrades, new accounts"
      }
    }
  }
}"#;

const JEV_SCORE: &str = r#"{
  "state": "Help! My payouts have been failing for 3 days.",
  "model": "test-model",
  "questions": {
    "frustration": {
      "type": "score",
      "instructions": "How frustrated is the customer?",
      "criteria": ["Calm", "Frustrated", "Very angry"]
    }
  }
}"#;

/// Jev's examples, sent as a Jev client sends them. Under the server's
/// default (`hidden`, GitHub #1000, ADR 0116) the answer is Jev's shape with
/// the undetermined option's share beside it, and its shares of the whole
/// sum to less than 1; a server whose `decide.undetermined` is `off` answers
/// Jev's shape alone.
#[tokio::test]
async fn jevs_noul_example_is_served_in_jevs_shape() {
    for (server, carried) in [(server(Arc::new(MockCompute::new())), true), (server_off(Arc::new(MockCompute::new())), false)] {
        let (status, body) = decide(&server.app(), JEV_NOUL).await;

        assert_eq!(status, 200, "{body}");
        assert_eq!(body["model"], MODEL);
        let answer = &body["answers"]["is_urgent"];
        assert_eq!(answer["type"], "noul");
        let noul = answer["noul"].as_f64().expect("a number");
        assert!((0.0..=1.0).contains(&noul), "the yes/no scale: {noul}");
        let share = answer.get("undetermined").map(|share| share.as_f64().expect("a number"));
        assert_eq!(share.is_some(), carried, "the share under the default alone: {answer}");
        assert!(noul + share.unwrap_or(0.0) <= 1.0, "yes and the share are shares of one whole: {answer}");
        assert_eq!(
            answer.as_object().expect("an object").len(),
            2 + usize::from(carried),
            "a noul answer carries `type` and `noul` alone, and the share beside them under the default: {answer}"
        );
        assert_eq!(
            body["usage"]["output_tokens"], 0,
            "a decision generates nothing, and says so"
        );
        assert!(
            body["usage"]["input_tokens"].as_u64().expect("a number") > 0,
            "the prompt it did pay for is reported"
        );
    }
}

#[tokio::test]
async fn jevs_choice_example_is_served_in_jevs_shape() {
    for (server, carried) in [(server(Arc::new(MockCompute::new())), true), (server_off(Arc::new(MockCompute::new())), false)] {
        let (status, body) = decide(&server.app(), JEV_CHOICE).await;

        assert_eq!(status, 200, "{body}");
        let answer = &body["answers"]["department"];
        assert_eq!(answer["type"], "choice");
        let probabilities = answer["probabilities"].as_object().expect("a map");
        assert_eq!(
            probabilities.keys().cloned().collect::<Vec<_>>(),
            vec!["billing".to_owned(), "sales".to_owned(), "technical".to_owned()],
            "every declared option is priced"
        );
        let share = answer.get("undetermined").map(|share| share.as_f64().expect("a number"));
        assert_eq!(share.is_some(), carried, "the share under the default alone: {answer}");
        let sum: f64 = probabilities.values().map(|p| p.as_f64().unwrap()).sum();
        assert!((sum + share.unwrap_or(0.0) - 1.0).abs() < 1e-9, "the distribution, the share included, sums to one: {sum}");
        let choice = answer["choice"].as_str().expect("a string");
        assert!(
            probabilities.contains_key(choice),
            "the chosen option is one of the declared ones: {choice}"
        );
        let confidence = answer["confidence"].as_f64().expect("a number");
        assert!((0.0..=1.0).contains(&confidence), "{confidence}");
    }
}

#[tokio::test]
async fn jevs_score_example_is_served_in_jevs_shape() {
    let compute = Arc::new(MockCompute::new());
    let (status, body) = decide(&app(compute), JEV_SCORE).await;

    assert_eq!(status, 200, "{body}");
    let answer = &body["answers"]["frustration"];
    assert_eq!(answer["type"], "score");
    let score = answer["score"].as_f64().expect("a number");
    assert!(
        (0.0..=2.0).contains(&score),
        "the score lands inside the levels it is an expectation over: {score}"
    );
    assert_eq!(
        answer["legend"],
        json!({ "0": "Calm", "1": "Frustrated", "2": "Very angry" }),
        "each level mapped back to what the caller wrote"
    );
    assert_eq!(answer["probabilities"].as_object().expect("a map").len(), 3);
    assert!(answer["confidence"].is_number());
}

#[tokio::test]
async fn the_jev_route_name_reaches_the_same_endpoint() {
    let compute = Arc::new(MockCompute::new());
    let app = app(compute);
    let (decide_status, decide_body) = post(&app, "/v1/decide", JEV_NOUL).await;
    let (jev_status, jev_body) = post(&app, "/v1/systemone", JEV_NOUL).await;
    assert_eq!(decide_status, 200);
    assert_eq!(jev_status, 200, "an unmodified Jev client changes only the host");
    assert_eq!(
        decide_body["answers"]["is_urgent"]["type"],
        jev_body["answers"]["is_urgent"]["type"]
    );
}

#[tokio::test]
async fn many_questions_over_one_state_are_all_answered() {
    let compute = Arc::new(MockCompute::new());
    let body = r#"{
      "state": "Help! My payouts have been failing for 3 days.",
      "questions": {
        "is_urgent": { "type": "noul", "instructions": "Urgent?" },
        "department": { "type": "choice", "instructions": "Which team?", "criteria": { "billing": null, "technical": null } },
        "frustration": { "type": "score", "instructions": "How frustrated?", "criteria": ["Calm", "Angry"] }
      }
    }"#;
    let (status, response) = decide(&app(compute), body).await;

    assert_eq!(status, 200, "{response}");
    let answers = response["answers"].as_object().expect("a map");
    assert_eq!(answers.len(), 3, "one answer per question, under its own id");
    assert_eq!(answers["is_urgent"]["type"], "noul");
    assert_eq!(answers["department"]["type"], "choice");
    assert_eq!(answers["frustration"]["type"], "score");
    assert_eq!(response["usage"]["output_tokens"], 0);
}

// ── thinking is refused, never ignored (acceptance 5) ────────────────────

#[tokio::test]
async fn asking_for_thinking_is_refused_with_the_reason() {
    let compute = Arc::new(MockCompute::new());
    let body = r#"{"state":"s","enable_thinking":true,"questions":{"q":{"type":"noul","instructions":"Urgent?"}}}"#;
    let (status, response) = decide(&app(compute.clone()), body).await;

    assert_eq!(status, 422, "{response}");
    assert_eq!(response["error"]["code"], "thinking_unsupported");
    let message = response["error"]["message"].as_str().expect("a message");
    assert!(
        message.contains("enable_thinking") && message.contains("one position"),
        "the refusal names the field and why it cannot be honoured: {message}"
    );
    assert!(
        compute.prefill_calls().is_empty(),
        "and it costs no prefill"
    );
}

#[tokio::test]
async fn asking_for_thinking_in_any_shape_this_server_reads_is_refused() {
    // Every field `thinking.rs` resolves thinking from, not only the
    // obvious one — a request that asked through `chat_template_kwargs`, or
    // through an effort level inside it that *implies* thinking, must not be
    // served by a path that happened to look at a different field. GitHub
    // #1002: a top-level `reasoning_effort` asks for a reasoned decision,
    // which this placeholder template cannot give — it closes no reasoning
    // before the answer — and is refused by chat completions' code for an
    // effort the template cannot honour.
    for (body, code) in [
        (r#"{"state":"s","chat_template_kwargs":{"enable_thinking":true},"questions":{"q":{"type":"noul","instructions":"Urgent?"}}}"#, "thinking_unsupported"),
        (r#"{"state":"s","chat_template_kwargs":{"reasoning_effort":"high"},"questions":{"q":{"type":"noul","instructions":"Urgent?"}}}"#, "thinking_unsupported"),
        (r#"{"state":"s","reasoning_effort":"high","questions":{"q":{"type":"noul","instructions":"Urgent?"}}}"#, "reasoning_effort_unsupported"),
    ] {
        let compute = Arc::new(MockCompute::new());
        let (status, response) = decide(&app(compute.clone()), body).await;
        assert_eq!(status, 422, "{body} was served: {response}");
        assert_eq!(response["error"]["code"], code, "{response}");
        assert!(compute.prefill_calls().is_empty(), "and cost no prefill");
    }
}

#[tokio::test]
async fn thinking_turned_off_explicitly_is_served() {
    let compute = Arc::new(MockCompute::new());
    let body = r#"{"state":"s","enable_thinking":false,"questions":{"q":{"type":"noul","instructions":"Urgent?"}}}"#;
    let (status, response) = decide(&app(compute), body).await;
    assert_eq!(status, 200, "saying `false` agrees with us: {response}");
}

// ── the ceiling (acceptance 6) ───────────────────────────────────────────

fn wide_choice(count: usize) -> String {
    let criteria: Vec<String> = (0..count)
        .map(|index| format!(r#""option{index}":null"#))
        .collect();
    format!(
        r#"{{"state":"s","questions":{{"q":{{"type":"choice","instructions":"Which?","criteria":{{{}}}}}}}}}"#,
        criteria.join(",")
    )
}

#[tokio::test]
async fn the_measured_ceiling_is_served() {
    let compute = Arc::new(MockCompute::new());
    let (status, response) = decide(&app(compute), &wide_choice(256)).await;
    assert_eq!(status, 200, "256 options is measured and served: {response}");
    assert_eq!(
        response["answers"]["q"]["probabilities"]
            .as_object()
            .expect("a map")
            .len(),
        256
    );
}

#[tokio::test]
async fn one_option_past_the_ceiling_is_refused_before_the_gpu() {
    let compute = Arc::new(MockCompute::new());
    let (status, response) = decide(&app(compute.clone()), &wide_choice(257)).await;
    assert_eq!(status, 422, "{response}");
    assert_eq!(response["error"]["code"], "too_many_options");
    assert!(compute.prefill_calls().is_empty(), "no prefill was spent");
}

// ── validation is all-or-nothing, and early (acceptance 7) ───────────────

#[tokio::test]
async fn a_malformed_question_refuses_the_whole_request_with_no_prefill() {
    let compute = Arc::new(MockCompute::new());
    // One perfectly good question, and one that is not.
    let body = r#"{
      "state": "s",
      "questions": {
        "good": { "type": "noul", "instructions": "Urgent?" },
        "bad": { "type": "choice", "instructions": "Which?" }
      }
    }"#;
    let (status, response) = decide(&app(compute.clone()), body).await;

    assert_eq!(status, 422, "{response}");
    assert_eq!(response["error"]["code"], "missing_criteria");
    assert!(
        response["error"]["message"]
            .as_str()
            .expect("a message")
            .contains("bad"),
        "the refusal names the offending question: {response}"
    );
    assert!(
        response.get("answers").is_none(),
        "and answers nothing at all: {response}"
    );
    assert!(
        compute.prefill_calls().is_empty(),
        "the good question's prefill was never spent"
    );
}

#[tokio::test]
async fn a_body_that_will_not_parse_is_refused_the_same_way() {
    let compute = Arc::new(MockCompute::new());
    let (status, response) = decide(&app(compute.clone()), r#"{"state":"s","questions":7}"#).await;
    assert_eq!(status, 422, "{response}");
    assert_eq!(response["error"]["type"], "invalid_request_error");
    assert!(compute.prefill_calls().is_empty());
}

#[tokio::test]
async fn a_load_that_cannot_name_answers_refuses_rather_than_guesses() {
    // `SimpleTemplateProvider` has no tokenizer to build an alphabet from,
    // which is what a provider without one should say.
    let compute = Arc::new(MockCompute::new());
    let scheduler = ConcreteScheduler::with_config(
        SchedulerConfig {
            model: MODEL.into(),
            ..SchedulerConfig::default()
        },
        compute.clone(),
    );
    let app = Server::new(Engine::new(Box::new(scheduler)), Box::new(SimpleTemplateProvider)).app();
    let (status, response) = decide(&app, JEV_NOUL).await;
    assert_eq!(status, 422, "{response}");
    assert_eq!(response["error"]["code"], "alphabet_exhausted");
    assert!(compute.prefill_calls().is_empty());
}

/// GitHub #990: Qwen4-35B-A3B answers the questions read from its logits
/// and the ones drawn under a constraint, as the 27B does. No head is
/// calibrated on it, so a `locate` is refused for that, before any prefill.
#[tokio::test]
async fn qwen4_35b_a3b_answers_a_readout_and_a_constrained_decode_and_refuses_a_locate_as_uncalibrated() {
    let compute = Arc::new(MockCompute::new());
    let app = server(compute.clone()).with_family(ignis_core::compute::ModelFamily::Qwen4_35bA3b).app();
    for path in ["/v1/decide", "/v1/systemone"] {
        let (status, response) = post(&app, path, JEV_NOUL).await;
        assert_eq!(status, 200, "{path}: {response}");
        assert_eq!(response["answers"]["is_urgent"]["type"], "noul", "{path}: {response}");
    }
    for (body, id, kind) in [(JEV_CHOICE, "department", "choice"), (JEV_SCORE, "frustration", "score")] {
        let (status, response) = decide(&app, body).await;
        assert_eq!(status, 200, "{kind}: {response}");
        assert_eq!(response["answers"][id]["type"], kind, "{response}");
    }
    let number = r#"{"state":"It failed 3 times.","model":"test-model","questions":{"n":{"type":"number","instructions":"How many times did it fail?","digits":2}}}"#;
    let (status, response) = decide(&app, number).await;
    assert_eq!(status, 200, "{response}");
    assert_eq!(response["answers"]["n"]["type"], "number", "{response}");

    let before = compute.prefill_calls().len();
    let locate = r#"{"state":"Grass is green.\nThe sky is blue.","model":"test-model","questions":{"q":{"type":"locate","instructions":"Which line says the sky is blue?"}}}"#;
    let (status, response) = decide(&app, locate).await;
    assert_eq!((status, response["error"]["code"].as_str()), (422, Some("locate_uncalibrated")), "{response}");
    assert_eq!(compute.prefill_calls().len(), before, "refused before any prefill");
}

/// GitHub #1007: Flash-Next, whose program Qwen4-35B-A3B runs, answers what
/// that model answers: the questions read from its logits, carrying the
/// undetermined option's share under the server's default, and the ones
/// drawn under a constraint, a `point` over an image by the digit chain. No
/// head is calibrated on it, so a `locate` and a `point` or `box` asked of
/// the heads are refused by their codes, before any prefill.
#[tokio::test]
async fn flash_next_answers_a_readout_and_a_constrained_decode_and_refuses_a_locate_and_the_heads() {
    let compute = Arc::new(MockCompute::new());
    let app = seeing_server(compute.clone()).with_family(ignis_core::compute::ModelFamily::FlashNext).app();
    for path in ["/v1/decide", "/v1/systemone"] {
        let (status, response) = post(&app, path, JEV_NOUL).await;
        assert_eq!(status, 200, "{path}: {response}");
        assert_eq!(response["answers"]["is_urgent"]["type"], "noul", "{path}: {response}");
        assert!(response["answers"]["is_urgent"]["undetermined"].is_f64(), "{path}: hidden, the server's default: {response}");
    }
    for (body, id, kind) in [(JEV_CHOICE, "department", "choice"), (JEV_SCORE, "frustration", "score")] {
        let (status, response) = decide(&app, body).await;
        assert_eq!(status, 200, "{kind}: {response}");
        assert_eq!(response["answers"][id]["type"], kind, "{response}");
    }
    let number = r#"{"state":"It failed 3 times.","model":"test-model","questions":{"n":{"type":"number","instructions":"How many times did it fail?","digits":2}}}"#;
    let (status, response) = decide(&app, number).await;
    assert_eq!((status, response["answers"]["n"]["type"].as_str()), (200, Some("number")), "{response}");
    let point = point_over_image(640, 360, r#""where":{"type":"point","instructions":"the button"}"#);
    let (status, response) = decide(&app, &point).await;
    assert_eq!((status, response["answers"]["where"]["method"].as_str()), (200, Some("chain")), "{response}");

    let before = compute.prefill_calls().len();
    let locate = r#"{"state":"Grass is green.\nThe sky is blue.","model":"test-model","questions":{"q":{"type":"locate","instructions":"Which line says the sky is blue?"}}}"#;
    let (status, response) = decide(&app, locate).await;
    assert_eq!((status, response["error"]["code"].as_str()), (422, Some("locate_uncalibrated")), "{response}");
    for kind in ["point", "box"] {
        let body = point_over_image(640, 360, &format!(r#""where":{{"type":"{kind}","instructions":"the button","method":"head"}}"#));
        let (status, response) = decide(&app, &body).await;
        assert_eq!((status, response["error"]["code"].as_str()), (422, Some("pointing_head_unavailable")), "{kind}: {response}");
    }
    assert_eq!(compute.prefill_calls().len(), before, "refused before any prefill");
}

// ── a decision takes the Agent lane (spec 02's class, reached from here) ─

#[tokio::test]
async fn a_decision_is_admitted_as_an_agent() {
    let compute = Arc::new(MockCompute::new());
    let (status, _) = decide(&app(compute.clone()), JEV_NOUL).await;
    assert_eq!(status, 200);
    // The scheduler saw exactly one prefill, and it asked for a readout:
    // this went down the decision path rather than the chat one.
    let jobs: Vec<_> = compute.prefill_calls().into_iter().flatten().collect();
    assert!(!jobs.is_empty(), "the decision was prefilled");
    assert!(
        jobs.iter().any(|job| job.readout.is_some()),
        "and one of its chunks read the answer tokens out"
    );
}

// ── the evidence may be an image (acceptance 8) ──────────────────────────

use crate::support;

#[tokio::test]
async fn an_image_state_is_rendered_into_the_prompt() {
    use ignis_artifact::vision::ProcessorOptions;
    use ignis_server::media::{MediaAcquirer, MediaPolicy};
    use support::media::{data_uri, png, processor};

    let limits = ProcessorOptions {
        min_pixels: 32 * 32,
        max_pixels: 1 << 20,
        max_encoded_media_bytes: 1 << 20,
        max_decoded_pixels: 1 << 20,
        max_raw_patches: 1 << 16,
        max_vision_tokens: 1 << 14,
    };
    let compute = Arc::new(MockCompute::new());
    let acquirer = MediaAcquirer::new(
        Arc::new(processor(limits.clone())),
        limits,
        MediaPolicy::new(false, 1 << 20),
    );
    let with_image = server(compute.clone())
        .with_request_timeout(std::time::Duration::from_secs(10))
        .with_media(Arc::new(acquirer))
        .app();

    // The `state` is content parts carrying an image: the one thing Jev
    // cannot do, since its own `state` is `string | object | array`.
    let body = format!(
        r#"{{"state":[{{"type":"image_url","image_url":{{"url":"{}"}}}}],
            "questions":{{"which":{{"type":"choice","instructions":"Which number?",
            "criteria":{{"42":null,"47":null}}}}}}}}"#,
        data_uri(&png(64, 64))
    );
    let (status, response) = decide(&with_image, &body).await;

    assert_eq!(status, 200, "{response}");
    assert_eq!(response["answers"]["which"]["type"], "choice");

    // The image really reached the prompt: the request carries a multimodal
    // part, and its prompt is far longer than the words around it because
    // the placeholders expanded into the image's own token run.
    let jobs: Vec<_> = compute.prefill_calls().into_iter().flatten().collect();
    assert!(!jobs.is_empty(), "the decision was prefilled");
    let multimodal = jobs
        .iter()
        .find_map(|job| job.multimodal.clone())
        .expect("the prefill carries the image's placeholders");
    assert_eq!(multimodal.media.len(), 1, "one image, acquired once");
    let vision_tokens = multimodal.media[0].grid.vision_tokens() as usize;
    assert!(vision_tokens > 0, "the image has a token run of its own");

    // The run is really *in* the prompt, not merely attached to it: the
    // prompt carries exactly that many `<|image_pad|>` ids.
    //
    // Counted in the prompt rather than measured against the same decision
    // without an image, which is what this used to do: since GitHub #240 a
    // text `state` rides in the system message and an image `state` cannot
    // (`check_content_parts` refuses media there), so the two prompts differ
    // by the evidence as well as by the image and their lengths no longer
    // subtract.
    let pads = jobs
        .iter()
        .flat_map(|job| job.tokens.iter())
        .filter(|&&token| token == ignis_artifact::vision::IMAGE_PAD_ID)
        .count();
    assert_eq!(
        pads, vision_tokens,
        "the image's {vision_tokens} placeholders are in the prompt"
    );
    assert_eq!(response["usage"]["output_tokens"], 0);
}

// ── number, point and box: the primitives that generate (GitHub #242) ───
//
// The `Compute` seam's mock honours a permitted set and reports a
// probability inside it (`MockCompute`), so everything above the seam —
// the schedule, the forced prefix, the place-weighted uncertainty and the
// rescaling onto the submitted image — is testable here without a GPU (ADR
// 0006). What is *not* testable here is whether the model points at the
// right button, which is `classify_pointing_gpu.rs`.

/// The media stack the spatial tests need, at a size that leaves the
/// placeholder template room to work.
fn vision_limits() -> ignis_artifact::vision::ProcessorOptions {
    ignis_artifact::vision::ProcessorOptions {
        min_pixels: 32 * 32,
        max_pixels: 1 << 20,
        max_encoded_media_bytes: 1 << 20,
        max_decoded_pixels: 1 << 20,
        max_raw_patches: 1 << 16,
        max_vision_tokens: 1 << 14,
    }
}

fn seeing_server(compute: Arc<MockCompute>) -> Server {
    use ignis_server::media::{MediaAcquirer, MediaPolicy};
    use support::media::processor;

    let limits = vision_limits();
    server(compute)
        .with_request_timeout(std::time::Duration::from_secs(10))
        .with_media(Arc::new(MediaAcquirer::new(
            Arc::new(processor(limits.clone())),
            limits,
            MediaPolicy::new(false, 1 << 20),
        )))
}

/// The place-weighted sum a trace implies, recomputed from the response's
/// own digits — the acceptance, restated as arithmetic a reader can check.
fn sigma_of(digits: &JsonValue) -> f64 {
    let digits = digits.as_array().expect("a digit trace is an array");
    let width = digits.len();
    digits
        .iter()
        .enumerate()
        .map(|(place, digit)| {
            let probability = digit["probability"].as_f64().expect("a probability");
            (1.0 - probability) * 10f64.powi((width - 1 - place) as i32)
        })
        .sum()
}

/// Acceptance 4: `uncertainty` is the trace's place-weighted sum, in units
/// of the value itself.
#[tokio::test]
async fn a_numbers_uncertainty_is_its_own_trace_summed_by_place() {
    let compute = Arc::new(MockCompute::new());
    let body = r#"{"state":"The queue is backing up.",
        "questions":{"depth":{"type":"number","instructions":"How many items are waiting?"}}}"#;
    let (status, response) = decide(&app(compute), body).await;

    assert_eq!(status, 200, "{response}");
    let answer = &response["answers"]["depth"];
    assert_eq!(answer["type"], "number", "{response}");
    let digits = &answer["digits"];
    assert_eq!(digits.as_array().expect("a trace").len(), 3, "the default width");

    // The number really is its digits, read left to right.
    let spelled: u64 = digits
        .as_array()
        .unwrap()
        .iter()
        .fold(0, |value, digit| value * 10 + digit["digit"].as_u64().expect("a digit"));
    assert_eq!(answer["number"].as_u64().expect("a number"), spelled);

    let reported = answer["uncertainty"].as_f64().expect("an uncertainty");
    let expected = sigma_of(digits);
    assert!(
        (reported - expected).abs() < 1e-6,
        "uncertainty {reported} must be the trace's place-weighted sum {expected}: an \
         unsure hundreds digit is worth a hundred times an unsure units one"
    );
    assert!(
        reported > 0.0,
        "and it is a real number: the mock draws at a real confidence, so a handler \
         that never read the trace could not pass by reporting zero"
    );
    // A constrained decode generates, and says so.
    assert_eq!(response["usage"]["output_tokens"], 3, "{response}");
}

/// Acceptance 5: a non-square image returns pixels consistent with **its
/// own** dimensions on both axes.
#[tokio::test]
async fn a_point_on_a_non_square_image_is_in_that_images_pixels() {
    use support::media::{data_uri, png};

    // 16:9, and inside the fixture processor's decoded-pixel budget.
    const WIDTH: u32 = 640;
    const HEIGHT: u32 = 360;

    let compute = Arc::new(MockCompute::new());
    let body = format!(
        r#"{{"state":[{{"type":"image_url","image_url":{{"url":"{}"}}}}],
            "questions":{{"where":{{"type":"point","instructions":"click the blue button"}}}}}}"#,
        data_uri(&png(WIDTH, HEIGHT))
    );
    let (status, response) = decide(&seeing_server(compute.clone()).app(), &body).await;

    assert_eq!(status, 200, "{response}");
    let answer = &response["answers"]["where"];
    assert_eq!(answer["type"], "point", "{response}");

    // The two axes are read on the same 0-999 scale and land on different
    // pixel scales, which is the whole reason the server does this rather
    // than the caller.
    for (axis, side) in [("x", WIDTH), ("y", HEIGHT)] {
        let normalized = answer["normalized"][axis].as_u64().expect("a normalized reading");
        let pixels = answer["pixels"][axis].as_i64().expect("a pixel reading");
        assert!(normalized <= 999, "{axis} is on the declared 0-999 scale: {normalized}");
        let expected = (normalized as f64 / 999.0 * f64::from(side)).round() as i64;
        assert_eq!(
            pixels, expected,
            "{axis}={normalized} of 999 on a {side}px axis is {expected} px, not {pixels}"
        );
        assert!(pixels >= 0 && pixels <= i64::from(side), "and inside the image");

        // The uncertainty travels with it, in the same units.
        let sigma = answer["uncertainty"][axis].as_f64().expect("an uncertainty");
        let native = sigma_of(&answer["digits"][axis]);
        assert!(
            (sigma - native * f64::from(side) / 999.0).abs() < 1e-6,
            "{axis}'s uncertainty is its trace's sum rescaled onto {side} px: {sigma}"
        );
    }

    // The forced prefix is in the prompt, and the prompt's MRoPE positions
    // grew with it. The leaf refuses a chunk whose positions and tokens
    // disagree, so a prefix appended without them is a 400 on the card and
    // nothing at all here — which is why this is asserted rather than left
    // to the GPU test to discover.
    let jobs: Vec<_> = compute.prefill_calls().into_iter().flatten().collect();
    let prompt_tokens: usize = jobs.iter().map(|job| job.tokens.len()).sum();
    let multimodal = jobs
        .iter()
        .find_map(|job| job.multimodal.clone())
        .expect("a point over an image carries one");
    assert_eq!(
        multimodal.prompt_tokens(),
        prompt_tokens,
        "three positions per token, forced prefix included"
    );
    assert!(
        jobs.iter().any(|job| job.permitted.is_some()),
        "and the prefill drew the run's first digit, which is where a constrained run starts"
    );

    // The two axes do not share a divisor. Asserted on a reading of this
    // run's own, unconditionally: the earlier version only checked this
    // inside `if x == y`, which the mock never satisfies — a branch that
    // never runs, carrying an assertion that was backwards anyway (equal
    // readings on a non-square image must give *different* pixels).
    let reading = answer["normalized"]["x"].as_u64().expect("a reading").max(1);
    let across = (reading as f64 / 999.0 * f64::from(WIDTH)).round() as i64;
    let down = (reading as f64 / 999.0 * f64::from(HEIGHT)).round() as i64;
    assert_ne!(
        across, down,
        "{reading} of 999 is {across} px across and {down} px down on a {WIDTH}x{HEIGHT} image; a caller handed one divisor would be right along x and wrong along y"
    );

    assert_eq!(
        response["usage"]["output_tokens"], 11,
        "three digits, the forced separator, three digits — and no prefix, which \
         rides in the prompt"
    );
}

/// The forced prefix is in the **prompt**, not the schedule: it costs
/// prefill, not a decode round each.
#[tokio::test]
async fn the_opening_literal_is_prefilled_and_the_separator_is_forced() {
    let compute = Arc::new(MockCompute::new());
    let body = r#"{"state":"The queue is backing up.",
        "questions":{"depth":{"type":"number","instructions":"How many items are waiting?",
        "digits":2}}}"#;
    let (status, response) = decide(&app(compute.clone()), body).await;
    assert_eq!(status, 200, "{response}");

    let jobs: Vec<_> = compute.prefill_calls().into_iter().flatten().collect();
    let prompt: Vec<u32> = jobs.iter().flat_map(|job| job.tokens.iter().copied()).collect();
    // `DecidingTemplate::encode_literal` is one token per character.
    let prefix: Vec<u32> = "{\"value\":".chars().map(|c| c as u32).collect();
    assert!(
        prompt.windows(prefix.len()).any(|window| window == prefix),
        "the opening literal is prefilled with the prompt"
    );
    assert_eq!(
        compute.decode_calls().len(),
        1,
        "and only the digits cost rounds: two digits, the prefill drawing the \
         first and one round the second (GitHub #996)"
    );
    assert_eq!(response["answers"]["depth"]["digits"].as_array().unwrap().len(), 2);
    assert_eq!(response["usage"]["output_tokens"], 2);
}

/// GitHub #996: a constrained decode asks for no round past the one that
/// draws its last token. The prefill draws the first token and each round
/// one more under its step's set; the round after the last draw held no set,
/// and on a load with a drafter the leaf ran it as a verify round, drafting
/// for a token nobody reads. The mock commits runs here, as a load with a
/// drafter does.
#[tokio::test]
async fn a_constrained_decode_asks_for_no_round_past_its_last_draw() {
    use support::media::{data_uri, png};

    let number = r#"{"state":"The queue is backing up.",
        "questions":{"depth":{"type":"number","instructions":"How many items are waiting?"}}}"#
        .to_owned();
    let point = format!(
        r#"{{"state":[{{"type":"image_url","image_url":{{"url":"{}"}}}}],
            "questions":{{"where":{{"type":"point","instructions":"click the blue button"}}}}}}"#,
        data_uri(&png(64, 64))
    );
    // Three digits; three, the five tokens of `,"y":`, three.
    for (kind, body, tokens) in [("number", number, 3usize), ("point", point, 11)] {
        let compute = Arc::new(MockCompute::with_runs(&[4]));
        let (status, response) = decide(&seeing_server(compute.clone()).app(), &body).await;
        assert_eq!(status, 200, "{kind}: {response}");
        assert_eq!(response["usage"]["output_tokens"], tokens, "{kind}: {response}");

        let rounds: Vec<_> = compute.decode_calls().into_iter().flatten().collect();
        assert!(
            rounds.iter().all(|job| job.permitted.is_some()),
            "{kind}: every round draws under its step's set; one with none is the round past the \
             last draw: {:?}",
            rounds.iter().map(|job| job.permitted.as_deref().map(<[TokenId]>::len)).collect::<Vec<_>>()
        );
        assert_eq!(
            rounds.len(),
            tokens - 1,
            "{kind}: the prefill draws the first of {tokens} tokens and each round one more"
        );
    }
}

/// A `box` is four numbers over one prefill, not four questions.
#[tokio::test]
async fn a_box_reads_four_axes_from_one_run() {
    use support::media::{data_uri, png};

    let compute = Arc::new(MockCompute::new());
    let body = format!(
        r#"{{"state":[{{"type":"image_url","image_url":{{"url":"{}"}}}}],
            "questions":{{"frame":{{"type":"box","instructions":"the blue button","digits":2}}}}}}"#,
        data_uri(&png(256, 128))
    );
    let (status, response) = decide(&seeing_server(compute.clone()).app(), &body).await;

    assert_eq!(status, 200, "{response}");
    let answer = &response["answers"]["frame"];
    assert_eq!(answer["type"], "box", "{response}");
    for axis in ["x0", "y0", "x1", "y1"] {
        assert!(answer["pixels"][axis].is_i64(), "{axis} has a pixel reading: {answer}");
        assert_eq!(answer["digits"][axis].as_array().expect("a trace").len(), 2);
    }
    // x scales by the width and y by the height, on the same reading.
    for (axis, side) in [("x0", 256u32), ("y0", 128), ("x1", 256), ("y1", 128)] {
        let normalized = answer["normalized"][axis].as_u64().unwrap();
        let expected = (normalized as f64 / 99.0 * f64::from(side)).round() as i64;
        assert_eq!(answer["pixels"][axis].as_i64().unwrap(), expected, "{axis}");
    }
    let requests: Vec<_> =
        compute.prefill_calls().iter().flatten().map(|job| job.request).collect();
    assert!(
        requests.windows(2).all(|pair| pair[0] == pair[1]),
        "one request, not four: the y digits are read after x has been forced, so \
         the model knows where it put x - {requests:?}"
    );
}

/// A `point` needs an image to be a position on, and says so rather than
/// answering in pixels of nothing.
#[tokio::test]
async fn a_point_over_a_text_state_is_an_error_not_a_guess() {
    let compute = Arc::new(MockCompute::new());
    let body = r#"{"state":"a paragraph of text",
        "questions":{"where":{"type":"point","instructions":"the button"}}}"#;
    let (status, response) = decide(&app(compute), body).await;

    assert_eq!(status, 200, "a per-question failure, not a refused request: {response}");
    assert_eq!(response["answers"]["where"]["type"], "error", "{response}");
    assert_eq!(response["answers"]["where"]["code"], "state_carries_no_image");
}

// ── the model the caller names is the model that answers ────────────────

#[tokio::test]
async fn a_model_this_engine_does_not_load_is_refused_not_echoed() {
    // Jev documents the response's `model` as "the model that **performed**
    // the evaluation". Echoing the caller's string back would make a local
    // Qwen claim to be `jev-latest`, and would quietly serve a request
    // addressed somewhere else — which `/v1/chat/completions` refuses.
    let compute = Arc::new(MockCompute::new());
    let body = r#"{"state":"s","model":"jev-latest","questions":{"q":{"type":"noul","instructions":"Urgent?"}}}"#;
    let (status, response) = decide(&app(compute.clone()), body).await;

    assert_eq!(status, 422, "{response}");
    assert!(
        response["error"]["message"]
            .as_str()
            .expect("a message")
            .contains("jev-latest"),
        "the refusal names the model that was asked for: {response}"
    );
    assert!(compute.prefill_calls().is_empty());
}

#[tokio::test]
async fn the_answer_reports_the_model_that_performed_it() {
    let compute = Arc::new(MockCompute::new());
    let body = r#"{"state":"s","questions":{"q":{"type":"noul","instructions":"Urgent?"}}}"#;
    let (status, response) = decide(&app(compute), body).await;
    assert_eq!(status, 200, "{response}");
    assert_eq!(response["model"], MODEL, "the loaded model, named by the engine");
}

#[tokio::test]
async fn a_lane_tag_on_the_model_reaches_the_decision() {
    // `model@lane` is ignis's second entry point for the **Lane tag**
    // (GitHub #120). A decision defaults to `Agent`, and a caller who says
    // otherwise is believed — so the suffix must be read, not echoed.
    let compute = Arc::new(MockCompute::new());
    let body = format!(
        r#"{{"state":"s","model":"{MODEL}@interactive","questions":{{"q":{{"type":"noul","instructions":"Urgent?"}}}}}}"#
    );
    let (status, response) = decide(&app(compute), &body).await;
    assert_eq!(status, 200, "the tag is read off the model, not sent to it: {response}");
    assert_eq!(
        response["model"], MODEL,
        "and the answer names the model, without the suffix"
    );
}

// ── everything a caller can get wrong is refused before the first submit ─

#[tokio::test]
async fn an_image_state_on_a_text_only_load_is_refused_not_answered_with_an_error() {
    // The request was never servable, so it is the caller's to fix — a 422,
    // not a 200 carrying an error in an answer slot.
    let compute = Arc::new(MockCompute::new());
    let body = r#"{"state":[{"type":"image_url","image_url":{"url":"https://example.test/a.png"}}],
                   "questions":{"q":{"type":"choice","instructions":"Which?","criteria":{"a":null,"b":null}}}}"#;
    let (status, response) = decide(&app(compute.clone()), body).await;

    assert_eq!(status, 422, "{response}");
    assert_eq!(response["error"]["code"], "media_unsupported");
    assert!(response.get("answers").is_none(), "nothing was answered");
    assert!(compute.prefill_calls().is_empty());
}

#[tokio::test]
async fn one_unservable_question_refuses_the_whole_request_before_any_of_them_runs() {
    // The acceptance's real shape: the *second* question is the bad one, so
    // a handler that validated-then-asked question by question would have
    // spent the first question's prefill before finding out.
    let compute = Arc::new(MockCompute::new());
    let body = r#"{
      "state": "s",
      "questions": {
        "aaa_first": { "type": "noul", "instructions": "Urgent?" },
        "zzz_second": { "type": "choice", "instructions": "Which?", "criteria": { "": null, "x": null } }
      }
    }"#;
    let (status, response) = decide(&app(compute.clone()), body).await;

    assert_eq!(status, 422, "{response}");
    assert_eq!(response["error"]["code"], "unclean_option");
    assert!(
        compute.prefill_calls().is_empty(),
        "the first question's prefill was never spent"
    );
}

#[tokio::test]
async fn a_duplicate_option_is_refused_rather_than_silently_halved() {
    let compute = Arc::new(MockCompute::new());
    let body = r#"{"state":"s","questions":{"q":{"type":"choice","instructions":"Which?","criteria":{"a":"one","a":"two","b":null}}}}"#;
    let (status, response) = decide(&app(compute.clone()), body).await;
    assert_eq!(status, 422, "{response}");
    assert_eq!(response["error"]["code"], "duplicate_option");
    assert!(compute.prefill_calls().is_empty());
}

#[tokio::test]
async fn criteria_of_the_wrong_shape_refuses_in_its_own_vocabulary() {
    // Not serde's "data did not match any variant", which names neither the
    // question nor the field.
    let compute = Arc::new(MockCompute::new());
    let body = r#"{"state":"s","questions":{"mood":{"type":"score","instructions":"How?","criteria":"high"}}}"#;
    let (status, response) = decide(&app(compute), body).await;
    assert_eq!(status, 422, "{response}");
    assert_eq!(response["error"]["code"], "malformed_criteria");
    let message = response["error"]["message"].as_str().expect("a message");
    assert!(
        message.contains("mood") && message.contains("criteria"),
        "the refusal names the question and the field: {message}"
    );
}

// ── the fan-out: one state, N questions (GitHub #240, spec 04) ───────────

/// A body of `questions` questions over one `state` of `state_words`
/// distinct words.
///
/// The words are distinct so the evidence cannot be confused with anything
/// else in the prompt under [`SimpleTemplateProvider`]'s one-token-per-word
/// rendering, and the instructions differ per question so the questions are
/// not accidentally one prompt repeated.
fn fan_out(state_words: usize, questions: usize) -> String {
    let state = (0..state_words)
        .map(|i| format!("w{i}"))
        .collect::<Vec<_>>()
        .join(" ");
    let asked = (0..questions)
        .map(|i| format!(r#""q{i}":{{"type":"noul","instructions":"Is q{i} urgent?"}}"#))
        .collect::<Vec<_>>()
        .join(",");
    format!(r#"{{"state":"{state}","model":"{MODEL}","questions":{{{asked}}}}}"#)
}

/// Every request id the compute was asked to prefill, and how many tokens
/// of it — summed over the chunks a prompt was cut into.
fn prefilled(compute: &MockCompute) -> std::collections::BTreeMap<u64, u32> {
    let mut totals = std::collections::BTreeMap::new();
    for job in compute.prefill_calls().into_iter().flatten() {
        *totals.entry(job.request).or_insert(0u32) += job.tokens.len() as u32;
    }
    totals
}

#[tokio::test]
async fn twenty_questions_over_one_state_prefill_it_once() {
    // Spec 04's acceptance 1, on the prefill token count rather than on wall
    // time. The mechanism is a **retained prefix** over the system block
    // (`decide::messages_for`): the first question pays for the state, the
    // other nineteen claim it and prefill only their own tail.
    const STATE: usize = 300;
    const QUESTIONS: usize = 20;
    let compute = Arc::new(MockCompute::new());
    let (status, response) = decide(&app(compute.clone()), &fan_out(STATE, QUESTIONS)).await;

    assert_eq!(status, 200, "{response}");
    assert_eq!(response["answers"].as_object().expect("a map").len(), QUESTIONS);

    let totals = prefilled(&compute);
    assert_eq!(totals.len(), QUESTIONS, "one request per question: {totals:?}");
    let first = *totals.values().next().expect("a first question");
    assert!(
        first > STATE as u32,
        "the first question prefills the whole state: {first} tokens"
    );
    for (request, tokens) in totals.iter().skip(1) {
        assert!(
            *tokens < STATE as u32,
            "question {request} prefilled {tokens} tokens — it cannot have \
             claimed the state and still run that many"
        );
    }
    let total: u32 = totals.values().sum();
    assert!(
        total < first + QUESTIONS as u32 * 32,
        "the state is paid for once, not twenty times: {total} tokens over \
         {QUESTIONS} questions, the first of them {first}"
    );
}

#[tokio::test]
async fn the_followers_of_a_fan_out_are_in_the_engine_together() {
    // The other half of the sequencing rule. The first question runs alone
    // so there is a prefix to claim; after that there is nothing left to
    // serialize, and answering the rest one at a time would cost N
    // `--server-request-timeout`s for no gain.
    //
    // Served in sequence only ever one request exists at a time, so a
    // prefill batch carrying two of them is proof the followers overlap.
    //
    // The batch is made wide on purpose rather than hoped for. `MockCompute`
    // answers instantly, so on a loaded runner the scheduler can drain the
    // followers one at a time as the handler submits them and every batch is
    // one request wide -- which is what this assertion read on a GitHub
    // Windows runner (`the widest prefill batch held 1 requests`) on a commit
    // that passed twice on the development machine. It proved the runner was
    // slow, not that the server serialized anything.
    //
    // So the compute holds the first batch that carries a follower until the
    // harness says go. While it is held the handler keeps being polled and
    // submits the rest, and the batch the scheduler forms when it comes back
    // out is all of them. A server that really did serialize its followers
    // would have nothing queued behind the held one and still fail.
    use std::sync::mpsc::sync_channel;
    let (entered_tx, entered_rx) = sync_channel(0);
    let (go_tx, go_rx) = sync_channel(0);
    let (released_tx, _released_rx) = sync_channel(64);
    let compute = Arc::new(HoldFollower {
        inner: MockCompute::new(),
        entered: entered_tx,
        go: std::sync::Mutex::new(go_rx),
        held: std::sync::atomic::AtomicBool::new(false),
        released: released_tx,
    });
    let app = server_over(compute.clone() as Arc<dyn ignis_core::Compute>).app();
    let body = fan_out(300, 8);
    let client = tokio::spawn(async move { decide(&app, &body).await });

    // Blocking, but off the runtime's thread -- the handler has to keep being
    // polled to submit the followers this waits for.
    tokio::task::spawn_blocking(move || entered_rx.recv())
        .await
        .expect("the waiter ran")
        .expect("a follower reached the compute");
    support::nudge().await;
    go_tx.send(()).expect("the held prefill is still waiting");

    let (status, _) = client.await.expect("the request ran");
    assert_eq!(status, 200);

    let batched = compute
        .inner
        .prefill_calls()
        .into_iter()
        .map(|call| {
            call.iter()
                .map(|job| job.request)
                .collect::<std::collections::BTreeSet<_>>()
                .len()
        })
        .max()
        .unwrap_or(0);
    assert!(
        batched > 1,
        "the followers reached the scheduler together — the widest prefill \
         batch held {batched} requests"
    );
}

/// Answers `victim`'s prefill with no readout, the way a leaf that ran the
/// forward pass but produced nothing usable would.
///
/// A per-question runtime failure has to be *per question*: the mock's own
/// `fail_prefill` fails the whole batch the way a leaf error does, and the
/// followers share a batch, so it would take all of them down together and
/// prove nothing about isolation. Dropping one job's readout leaves its
/// siblings' outcomes untouched, and a decision with no readout is exactly
/// what the scheduler finishes with `FinishReason::Error` (GitHub #238).
struct DropReadout {
    inner: MockCompute,
    victim: ignis_core::RequestId,
}

impl ignis_core::Compute for DropReadout {
    fn prefill_step(
        &self,
        jobs: &[ignis_core::PrefillJob],
    ) -> Result<Vec<ignis_core::PrefillOutcome>, ignis_core::ComputeError> {
        let mut outcomes = self.inner.prefill_step(jobs)?;
        for (job, outcome) in jobs.iter().zip(outcomes.iter_mut()) {
            if job.request == self.victim {
                outcome.readout = None;
            }
        }
        Ok(outcomes)
    }

    fn decode_step(
        &self,
        jobs: &[ignis_core::DecodeJob],
    ) -> Result<Vec<ignis_core::DecodeOutcome>, ignis_core::ComputeError> {
        self.inner.decode_step(jobs)
    }

    fn release(&self, request: ignis_core::RequestId) {
        self.inner.release(request);
    }
}

#[tokio::test]
async fn one_question_failing_at_runtime_still_answers_the_others() {
    // Spec 04's acceptance 4. Everything a *caller* can get wrong is refused
    // before the first submit (`serve`); this is the other kind of failure —
    // the engine dropping one question after the others have been paid for.
    const QUESTIONS: usize = 8;
    // A follower, not the sequenced first question: the first one failing
    // would be indistinguishable from a fan-out that never started.
    let compute = Arc::new(DropReadout {
        inner: MockCompute::new(),
        victim: 3,
    });
    let app = server_over(compute.clone() as Arc<dyn ignis_core::Compute>).app();
    let (status, response) = decide(&app, &fan_out(300, QUESTIONS)).await;

    assert_eq!(status, 200, "one question's runtime failure is not the request's");
    let answers = response["answers"].as_object().expect("a map");
    assert_eq!(answers.len(), QUESTIONS, "every question keeps its slot");
    let failed: Vec<&String> = answers
        .iter()
        .filter(|(_, answer)| answer["type"] == "error")
        .map(|(id, _)| id)
        .collect();
    assert_eq!(failed.len(), 1, "exactly one slot carries the failure: {response}");
    for (id, answer) in answers {
        if failed.contains(&id) {
            assert!(answer["message"].is_string(), "the error says what happened: {answer}");
            continue;
        }
        assert_eq!(answer["type"], "noul", "question {id} keeps its paid-for answer");
        assert!(answer["noul"].is_number(), "{answer}");
    }
}

/// Holds the first `prefill_step` that carries a **follower**, and reports
/// every request the engine releases.
///
/// Gating `prefill_step` rather than `decode_step` (`GatedCompute`) is the
/// whole point: a decision never decodes, so the existing gate can never
/// hold one. Holding on a job whose request id is not the first one is what
/// makes "mid-fan-out" a fact rather than a hope — the followers are in the
/// engine at the instant the client goes away.
struct HoldFollower {
    inner: MockCompute,
    entered: std::sync::mpsc::SyncSender<()>,
    go: std::sync::Mutex<std::sync::mpsc::Receiver<()>>,
    held: std::sync::atomic::AtomicBool,
    released: std::sync::mpsc::SyncSender<ignis_core::RequestId>,
}

impl ignis_core::Compute for HoldFollower {
    fn prefill_step(
        &self,
        jobs: &[ignis_core::PrefillJob],
    ) -> Result<Vec<ignis_core::PrefillOutcome>, ignis_core::ComputeError> {
        // Request ids start at 0, so the sequenced first question is 0 and
        // every follower is 1 or above.
        let follower = jobs.iter().any(|job| job.request >= 1);
        if follower && !self.held.swap(true, std::sync::atomic::Ordering::SeqCst) {
            let _ = self.entered.send(());
            let _ = self.go.lock().unwrap().recv();
        }
        self.inner.prefill_step(jobs)
    }

    fn decode_step(
        &self,
        jobs: &[ignis_core::DecodeJob],
    ) -> Result<Vec<ignis_core::DecodeOutcome>, ignis_core::ComputeError> {
        self.inner.decode_step(jobs)
    }

    fn release(&self, request: ignis_core::RequestId) {
        self.inner.release(request);
        let _ = self.released.send(request);
    }
}

#[tokio::test]
async fn a_client_disconnecting_mid_fan_out_leaves_no_request_running() {
    // Spec 04's acceptance 3. The fan-out is a unit of cancellation even
    // though it is not a unit of scheduling: the engine keeps working on a
    // request whose caller has gone until it is told otherwise, and twenty
    // of them is exactly the shape in which nineteen are forgotten.
    //
    // Nothing here sleeps (ADR 0006): the compute signals when a follower is
    // inside it, and reports every release on its way back out.
    use std::sync::mpsc::sync_channel;
    const QUESTIONS: usize = 8;

    let (entered_tx, entered_rx) = sync_channel(0);
    let (go_tx, go_rx) = sync_channel(0);
    let (released_tx, released_rx) = sync_channel(64);
    let compute = Arc::new(HoldFollower {
        inner: MockCompute::new(),
        entered: entered_tx,
        go: std::sync::Mutex::new(go_rx),
        held: std::sync::atomic::AtomicBool::new(false),
        released: released_tx,
    });
    let (app, _, cancelled) = recording_over(compute.clone() as Arc<dyn ignis_core::Compute>);

    let request = Request::builder()
        .method("POST")
        .uri("/v1/decide")
        .header("content-type", "application/json")
        .body(Body::from(fan_out(300, QUESTIONS).into_bytes()))
        .unwrap();
    let client = tokio::spawn(async move { app.oneshot(request).await });

    // Blocking, but off the runtime's thread — the handler has to keep being
    // polled to submit the followers this waits for.
    tokio::task::spawn_blocking(move || entered_rx.recv())
        .await
        .expect("the waiter ran")
        .expect("a follower reached the compute");

    // The client goes away. Dropping the handler's future drops every
    // in-flight `ask`, and each of those drops its `CancelOnDrop`.
    client.abort();
    support::nudge().await;
    go_tx.send(()).expect("the held prefill is still waiting");

    // Every one of the N requests releases — the ones that finished and the
    // ones that were cancelled alike — so the collector stops when it has
    // them all. The timeout is the failure path, not the exit: waiting it
    // out on every green run would be the sleep ADR 0006 forbids.
    let releases = tokio::task::spawn_blocking(move || {
        let mut seen = std::collections::BTreeSet::new();
        while seen.len() < QUESTIONS {
            match released_rx.recv_timeout(std::time::Duration::from_secs(5)) {
                Ok(request) => {
                    seen.insert(request);
                }
                Err(_) => break,
            }
        }
        seen
    })
    .await
    .expect("the collector ran");

    let prefilled: std::collections::BTreeSet<u64> = compute
        .inner
        .prefill_calls()
        .into_iter()
        .flatten()
        .map(|job| job.request)
        .collect();
    assert!(
        prefilled.len() > 1,
        "a follower was in the engine when the client went away: {prefilled:?}"
    );
    assert!(
        prefilled.is_subset(&releases),
        "every request the engine started released its resources, none left \
         running: started {prefilled:?}, released {releases:?}"
    );

    // The assertion with teeth. Everything above is also true of a fan-out
    // that simply *finished* — a decision terminates in the tick its prefill
    // does, so the followers held here were a few microseconds from
    // answering nobody, and a `CancelOnDrop` deleted from `ask` leaves every
    // line above green (verified by mutation). What only a cancelled
    // request has is a cancel issued for it.
    //
    // Waited for rather than read: a release and its request's cancel are
    // two different journeys through the engine and the release wins the
    // race about half the time.
    //
    // One cancel, not one per follower. The compute is holding the whole
    // fan-out's prefill batch when `client.abort()` runs, so every cancel is
    // issued while the scheduler is blocked *inside* it; when it comes back
    // out it finishes that batch, and a decision terminates in the tick its
    // prefill does. A cancel that lands on a request the engine has already
    // terminated reaches nothing and is recorded nowhere, and which requests
    // lose that race is scheduling. Asserting one per follower failed about
    // one Windows run in ten with `followers {1, ..., 7}, cancelled {1, 2,
    // 3}` — a flaky assertion over a property the engine never promised.
    //
    // The teeth survive: a fan-out that merely finished issues *no* cancel
    // at all, which is exactly what deleting the `CancelOnDrop` from `ask`
    // produces. So: at least one, and every one of them a request this
    // fan-out submitted. Submitted, not prefilled: a follower whose
    // submission the engine took only after the client left is cancelled
    // as it is admitted, before any prefill.
    let submitted: std::collections::BTreeSet<u64> = (0..QUESTIONS as u64).collect();
    let cancelled = tokio::task::spawn_blocking(move || {
        let mut seen = std::collections::BTreeSet::new();
        // The first one is waited for; the rest are whatever already
        // arrived, since the count is not the property under test.
        if let Ok(request) = cancelled.recv_timeout(std::time::Duration::from_secs(5)) {
            seen.insert(request);
            while let Ok(request) = cancelled.try_recv() {
                seen.insert(request);
            }
        }
        seen
    })
    .await
    .expect("the cancel collector ran");
    assert!(
        !cancelled.is_empty() && cancelled.is_subset(&submitted),
        "the handler's future dropping cancels the requests it left behind: \
         started {prefilled:?}, cancelled {cancelled:?}"
    );
}

/// A [`Scheduler`] that records what the server submitted, and otherwise is
/// the real one.
///
/// The class a request carries reaches no response field and no metric, so
/// this is the seam it *can* be read at — the same one the engine drives.
struct RecordingScheduler {
    inner: ConcreteScheduler,
    submitted: Arc<std::sync::Mutex<Vec<(ignis_core::types::RequestInput, ignis_core::types::RequestClass)>>>,
    cancelled: std::sync::mpsc::SyncSender<ignis_core::RequestId>,
}

impl ignis_core::Scheduler for RecordingScheduler {
    fn share_request_ids(&mut self, ids: ignis_core::RequestIds) {
        self.inner.share_request_ids(ids)
    }

    fn submit(
        &mut self,
        input: ignis_core::types::RequestInput,
        class: ignis_core::types::RequestClass,
    ) -> Result<ignis_core::RequestId, ignis_core::SubmitError> {
        self.submitted.lock().unwrap().push((input.clone(), class));
        self.inner.submit(input, class)
    }

    fn cancel(&mut self, request: ignis_core::RequestId) -> bool {
        // Reported before delegating, and the return value is not the
        // property under test: the engine calls this for a request that has
        // already finished too, and `cancel` answers `false`. What a
        // disconnected client owes its siblings is that the cancel was
        // *issued*.
        //
        // A channel rather than a list because a test has to be able to
        // *wait* for this. The cancels are queued on the engine's command
        // channel and processed by the model thread after the tick already
        // in progress, so a test that reads a list right after the client
        // goes away reads it before the engine has seen a thing.
        let _ = self.cancelled.try_send(request);
        self.inner.cancel(request)
    }

    fn advance(&mut self) -> Vec<ignis_core::SchedEvent> {
        self.inner.advance()
    }

    fn is_idle(&self) -> bool {
        self.inner.is_idle()
    }

    fn model_id(&self) -> &str {
        ignis_core::Scheduler::model_id(&self.inner)
    }

    fn max_sequence_tokens(&self) -> u32 {
        ignis_core::Scheduler::max_sequence_tokens(&self.inner)
    }

    fn max_in_flight(&self) -> usize {
        ignis_core::Scheduler::max_in_flight(&self.inner)
    }

    fn mode(&self) -> ignis_core::types::EngineMode {
        ignis_core::Scheduler::mode(&self.inner)
    }

    fn occupancy(&self) -> ignis_core::scheduler::Occupancy {
        ignis_core::Scheduler::occupancy(&self.inner)
    }
}

type Submitted = Arc<
    std::sync::Mutex<Vec<(ignis_core::types::RequestInput, ignis_core::types::RequestClass)>>,
>;
type Cancelled = std::sync::mpsc::Receiver<ignis_core::RequestId>;

fn recording() -> (axum::Router, Submitted) {
    let (app, submitted, _) = recording_over(Arc::new(MockCompute::new()));
    (app, submitted)
}

fn recording_over(compute: Arc<dyn ignis_core::Compute>) -> (axum::Router, Submitted, Cancelled) {
    let submitted: Submitted = Arc::new(std::sync::Mutex::new(Vec::new()));
    let (cancelled, cancels) = std::sync::mpsc::sync_channel(64);
    let scheduler = RecordingScheduler {
        inner: scheduler_over(compute),
        submitted: submitted.clone(),
        cancelled,
    };
    let server = Server::new(Engine::new(Box::new(scheduler)), Box::new(DecidingTemplate));
    (server.app(), submitted, cancels)
}

#[tokio::test]
async fn every_question_in_a_fan_out_carries_the_parents_class() {
    // Spec 04's acceptance 5. The class is read once, off the parent's Lane
    // tag, and handed to every internal request — a fan-out is twenty
    // requests but one caller, and nineteen of them silently defaulting to
    // Agent would be a lane the caller never asked for.
    use ignis_core::types::RequestClass;

    let (app, submitted) = recording();
    let (status, _) = decide(&app, &fan_out(300, 5)).await;
    assert_eq!(status, 200);
    let classes: Vec<RequestClass> = submitted.lock().unwrap().iter().map(|(_, c)| *c).collect();
    assert_eq!(classes.len(), 5);
    assert!(
        classes.iter().all(|class| *class == RequestClass::Agent),
        "a decision defaults to Agent, every one of them: {classes:?}"
    );

    let (app, submitted) = recording();
    let body = fan_out(300, 5).replace(
        &format!(r#""model":"{MODEL}""#),
        &format!(r#""model":"{MODEL}@interactive""#),
    );
    let (status, _) = decide(&app, &body).await;
    assert_eq!(status, 200);
    let classes: Vec<RequestClass> = submitted.lock().unwrap().iter().map(|(_, c)| *c).collect();
    assert_eq!(classes.len(), 5);
    assert!(
        classes.iter().all(|class| *class == RequestClass::Interactive),
        "and the caller's own Lane tag reaches all of them: {classes:?}"
    );
}

#[tokio::test]
async fn the_evidence_reaches_the_scheduler_inside_the_system_block() {
    // The mechanism, asserted where it is decided rather than inferred from
    // a token count. A retained prefix is cut at the page floor of
    // `system_block_tokens` (`Request::retained_prefix_point`) and nothing
    // outside the block is ever part of one — so evidence that is merely
    // *first* is re-prefilled per question however shared it looks.
    const STATE: usize = 300;
    let (app, submitted) = recording();
    let (status, _) = decide(&app, &fan_out(STATE, 3)).await;
    assert_eq!(status, 200);

    for (input, _) in submitted.lock().unwrap().iter() {
        let block = input
            .system_block_tokens
            .expect("a decision's prompt opens with a system block");
        assert!(
            block > STATE as u32,
            "the block holds the instruction and the whole {STATE}-token \
             state, not just the instruction: {block}"
        );
        assert!(
            block < input.tokens.len() as u32,
            "and stops before the question, which is this request's alone"
        );
    }
}

#[tokio::test]
async fn a_wave_wider_than_the_engine_is_retried_rather_than_failed() {
    // A wave is sized for an engine nobody else is using. When somebody is,
    // the engine answers `SubmitError::Full` — "not now" — and turning that
    // into an error in a question's slot would be a failure the one question
    // at a time loop before GitHub #240 never produced.
    //
    // An engine that admits two at a time while it says eight stands in for
    // a busy one: the wave of seven followers cannot fit, and every question
    // must still be answered. Whether the two admitted are still running when
    // the third comes is the runner's timing, so the third is turned away
    // once whatever it is: a CI runner fast enough to finish the first two
    // first saw no `Full` at all (the v0.9.0 tag's runs).
    const QUESTIONS: usize = 8;
    let compute = Arc::new(MockCompute::new());
    let full = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let scheduler = CountingFull {
        inner: scheduler_admitting(compute.clone() as Arc<dyn ignis_core::Compute>, 2),
        full: full.clone(),
        claims_in_flight: Some(8),
        submits: 0,
        busy_at: Some(2),
    };
    let app = Server::new(Engine::new(Box::new(scheduler)), Box::new(DecidingTemplate)).app();

    let (status, response) = decide(&app, &fan_out(300, QUESTIONS)).await;
    assert_eq!(status, 200, "{response}");
    let answers = response["answers"].as_object().expect("a map");
    assert_eq!(answers.len(), QUESTIONS);
    for (id, answer) in answers {
        assert_eq!(
            answer["type"], "noul",
            "question {id} was answered rather than turned away: {answer}"
        );
    }
    // And the retries did not cost the sharing: the state is still prefilled
    // once, however many waves it took.
    let totals = prefilled(&compute);
    assert_eq!(totals.len(), QUESTIONS, "one request per question: {totals:?}");
    for (request, tokens) in totals.iter().skip(1) {
        assert!(
            *tokens < 300,
            "question {request} still claims the state: {tokens} tokens"
        );
    }
    assert!(
        full.load(std::sync::atomic::Ordering::Relaxed) > 0,
        "the engine did turn questions away: the retry is what answered them"
    );
}

/// The real scheduler, counting the submissions it turned away `Full`: what a
/// wave wider than the engine costs, which no response shows once the retry
/// has answered them.
struct CountingFull {
    inner: ConcreteScheduler,
    full: Arc<std::sync::atomic::AtomicUsize>,
    /// What the engine says it admits: `None`, the scheduler's own cap; a
    /// wider one stands in for an engine somebody else already uses.
    claims_in_flight: Option<usize>,
    /// The submissions so far.
    submits: usize,
    /// The submission, counted from 0, turned away once as `Full` whatever
    /// the engine holds then: a busy engine at a known moment.
    busy_at: Option<usize>,
}

impl ignis_core::Scheduler for CountingFull {
    fn share_request_ids(&mut self, ids: ignis_core::RequestIds) {
        self.inner.share_request_ids(ids)
    }

    fn submit(
        &mut self,
        input: ignis_core::types::RequestInput,
        class: ignis_core::types::RequestClass,
    ) -> Result<ignis_core::RequestId, ignis_core::SubmitError> {
        let at = self.submits;
        self.submits += 1;
        let submitted = if self.busy_at == Some(at) { Err(ignis_core::SubmitError::Full) } else { self.inner.submit(input, class) };
        if matches!(submitted, Err(ignis_core::SubmitError::Full)) {
            self.full.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        submitted
    }

    fn refusal(&self, input: &ignis_core::types::RequestInput) -> Option<ignis_core::SubmitError> {
        ignis_core::Scheduler::refusal(&self.inner, input)
    }

    fn cancel(&mut self, request: ignis_core::RequestId) -> bool {
        self.inner.cancel(request)
    }

    fn end_fan_out(&mut self, owner: ignis_core::types::FanOutId) -> Vec<ignis_core::SchedEvent> {
        ignis_core::Scheduler::end_fan_out(&mut self.inner, owner)
    }

    fn advance(&mut self) -> Vec<ignis_core::SchedEvent> {
        self.inner.advance()
    }

    fn is_idle(&self) -> bool {
        self.inner.is_idle()
    }

    fn model_id(&self) -> &str {
        ignis_core::Scheduler::model_id(&self.inner)
    }

    fn max_sequence_tokens(&self) -> u32 {
        ignis_core::Scheduler::max_sequence_tokens(&self.inner)
    }

    fn max_in_flight(&self) -> usize {
        self.claims_in_flight.unwrap_or_else(|| ignis_core::Scheduler::max_in_flight(&self.inner))
    }

    fn mode(&self) -> ignis_core::types::EngineMode {
        ignis_core::Scheduler::mode(&self.inner)
    }

    fn occupancy(&self) -> ignis_core::scheduler::Occupancy {
        ignis_core::Scheduler::occupancy(&self.inner)
    }
}

#[tokio::test]
async fn a_wave_is_no_wider_than_the_engine_admits() {
    // GitHub #336: the 27B's decode lanes are a load setting, and its
    // scheduler admits no more requests than the load has lanes. A wave is
    // the engine's own width, read off the engine: at two lanes a fan-out of
    // eight goes two at a time, and an engine nobody else is using turns
    // none of them away. Eight a wave would answer them all too -- the
    // retry above -- at six refusals a wave.
    const QUESTIONS: usize = 8;
    let compute = Arc::new(MockCompute::new());
    let full = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let scheduler = CountingFull {
        inner: scheduler_admitting(compute.clone() as Arc<dyn ignis_core::Compute>, 2),
        full: full.clone(),
        claims_in_flight: None,
        submits: 0,
        busy_at: None,
    };
    let app = Server::new(Engine::new(Box::new(scheduler)), Box::new(DecidingTemplate)).app();

    let (status, response) = decide(&app, &fan_out(300, QUESTIONS)).await;
    assert_eq!(status, 200, "{response}");
    assert_eq!(response["answers"].as_object().expect("a map").len(), QUESTIONS);
    assert_eq!(prefilled(&compute).len(), QUESTIONS, "one request per question");
    assert_eq!(
        full.load(std::sync::atomic::Ordering::Relaxed),
        0,
        "no wave asked the two-lane engine for more than two"
    );
}

// ── decisions on the metrics listener (GitHub #241, spec 05) ────────────

/// What `MockCompute`'s readout puts inside the declared options:
/// `exp(-0.002)`, from the `OUTSIDE_THE_ANSWERS` nats it holds back
/// (`ignis_core::mock`). Every question gets the same one, which is what
/// makes the histogram's `_sum` an exact string rather than a range.
const MOCK_MASS: &str = "0.998002";

/// Scrapes until `done` holds, within a few seconds.
///
/// The telemetry consumer is asynchronous, so a series it feeds —
/// `ignis_decoded_tokens_total` among them — lands *after* the HTTP
/// response that caused it. Reading one straight after the response and
/// finding a zero says nothing at all: it would be zero for a readout that
/// decoded a hundred tokens too.
async fn scrape_until(metrics: &axum::Router, done: impl Fn(&str) -> bool) -> String {
    let mut last = String::new();
    let settled = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            last = scrape(metrics).await;
            if done(&last) {
                return;
            }
            tokio::task::yield_now().await;
        }
    })
    .await;
    assert!(settled.is_ok(), "the projection never settled; last scrape:\n{last}");
    last
}

/// `GET /metrics` off the metrics listener's own app.
async fn scrape(metrics: &axum::Router) -> String {
    let request = Request::builder()
        .method("GET")
        .uri("/metrics")
        .body(Body::empty())
        .unwrap();
    let response = metrics.clone().oneshot(request).await.unwrap();
    assert_eq!(response.status().as_u16(), 200);
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    String::from_utf8(bytes.to_vec()).unwrap()
}

/// The value of the sample named `name` with exactly `labels`.
fn sample(text: &str, name: &str, labels: &str) -> String {
    let key = match labels.is_empty() {
        true => format!("{name} "),
        false => format!("{name}{{{labels}}} "),
    };
    text.lines()
        .find_map(|line| line.strip_prefix(&key))
        .unwrap_or_else(|| panic!("no sample {name}{{{labels}}} in:\n{text}"))
        .to_owned()
}

#[tokio::test]
async fn a_served_decision_is_counted_under_its_type_and_its_mass_observed() {
    // Spec 05's acceptances 1, 2 and 3, through the two routers an operator
    // actually has: the decision goes to the API listener and the reading
    // comes off the metrics listener.
    let compute = Arc::new(MockCompute::new());
    let server = server(compute).with_metrics();
    let metrics = server.metrics_app().expect("--server-metrics is on");
    let app = server.app();

    // 3. Absent before any decision — a server that never sees one exports
    //    no decision series at all.
    let before = scrape(&metrics).await;
    assert!(!before.contains("ignis_decisions_total"), "{before}");
    assert!(!before.contains("ignis_decision_answer_mass"), "{before}");
    assert_eq!(sample(&before, "ignis_decoded_tokens_total", ""), "0");

    let (status, response) = decide(&app, JEV_CHOICE).await;
    assert_eq!(status, 200, "{response}");

    // 1. The counter moved, under this question's own primitive.
    let after = scrape(&metrics).await;
    assert_eq!(sample(&after, "ignis_decisions_total", "type=\"choice\""), "1");
    assert_eq!(sample(&after, "ignis_decisions_total", "type=\"noul\""), "0");
    assert_eq!(sample(&after, "ignis_decisions_total", "type=\"score\""), "0");

    // And the observation is the **answer mass**, not one of the other
    // numbers a readout carries. The mock holds back a fixed 0.002 nats
    // outside the declared options, so the reading is exactly `exp(-0.002)`
    // — pinned, because `_count == 1` and "it is a probability" would pass
    // just as well if the top option's probability, or the confidence, or a
    // constant had been observed instead.
    assert_eq!(sample(&after, "ignis_decision_answer_mass_count", ""), "1");
    assert_eq!(sample(&after, "ignis_decision_answer_mass_sum", ""), MOCK_MASS);
    assert_eq!(
        sample(&after, "ignis_decision_answer_mass_bucket", "le=\"0.999\""),
        "1",
        "and it lands in the bucket that reading belongs to"
    );
    assert_eq!(sample(&after, "ignis_decision_answer_mass_bucket", "le=\"0.995\""), "0");
    assert_eq!(
        sample(&after, "ignis_decision_answer_mass_bucket", "le=\"1\""),
        "1",
        "every reading was a probability"
    );

    // 2. A readout generates nothing, so neither token counter moved.
    //
    // Waited for rather than read: those two are fed by the asynchronous
    // telemetry consumer, so a scrape taken the instant the response
    // returns reports a zero whatever the request did. The settle is on a
    // series the decision *does* move through that same consumer.
    let settled = scrape_until(&metrics, |text| {
        text.contains("\nignis_requests_completed_total 1\n")
    })
    .await;
    assert_eq!(sample(&settled, "ignis_decoded_tokens_total", ""), "0");
    assert_eq!(sample(&settled, "ignis_generated_tokens_total", ""), "0");
    assert_eq!(response["usage"]["output_tokens"], 0);
}

#[tokio::test]
async fn every_question_of_a_fan_out_is_a_decision_of_its_own() {
    // Twenty questions over one `state` are twenty readouts, so they are
    // twenty decisions and twenty readings of answer mass. Counting the
    // HTTP request instead would hide the thing the histogram exists for:
    // one question's options collapsing while its siblings are fine.
    let compute = Arc::new(MockCompute::new());
    let server = server(compute).with_metrics();
    let metrics = server.metrics_app().expect("--server-metrics is on");
    let app = server.app();
    let body = r#"{
      "state": "Help! My payouts have been failing for 3 days.",
      "model": "test-model",
      "questions": {
        "a": { "type": "noul", "instructions": "Urgent?" },
        "b": { "type": "noul", "instructions": "Angry?" },
        "c": { "type": "choice", "instructions": "Which team?", "criteria": { "billing": null, "technical": null } },
        "d": { "type": "score", "instructions": "How frustrated?", "criteria": ["Calm", "Angry"] }
      }
    }"#;

    let (status, response) = decide(&app, body).await;
    assert_eq!(status, 200, "{response}");
    let text = scrape(&metrics).await;
    assert_eq!(sample(&text, "ignis_decisions_total", "type=\"noul\""), "2");
    assert_eq!(sample(&text, "ignis_decisions_total", "type=\"choice\""), "1");
    assert_eq!(sample(&text, "ignis_decisions_total", "type=\"score\""), "1");
    assert_eq!(sample(&text, "ignis_decision_answer_mass_count", ""), "4");
    // Four readings of the mock's one mass, summed — the histogram counts
    // questions, so a fan-out is four observations and not one.
    assert_eq!(sample(&text, "ignis_decision_answer_mass_sum", ""), "3.992008");
}

#[tokio::test]
async fn a_question_that_failed_is_not_counted_as_a_decision() {
    // A counter of decisions is a counter of readouts. A question whose
    // engine never answered has no mass to observe, and counting it would
    // put a hole in the histogram's own denominator — the rate of answered
    // questions would look right while the masses under it were one short.
    const QUESTIONS: usize = 8;
    let compute = Arc::new(DropReadout {
        inner: MockCompute::new(),
        victim: 3,
    });
    let server = server_over(compute as Arc<dyn ignis_core::Compute>).with_metrics();
    let metrics = server.metrics_app().expect("--server-metrics is on");
    let app = server.app();

    let (status, response) = decide(&app, &fan_out(300, QUESTIONS)).await;
    assert_eq!(status, 200, "{response}");
    let errors = response["answers"]
        .as_object()
        .expect("a map")
        .values()
        .filter(|answer| answer["type"] == "error")
        .count();
    assert_eq!(errors, 1, "{response}");

    let text = scrape(&metrics).await;
    assert_eq!(
        sample(&text, "ignis_decisions_total", "type=\"noul\""),
        (QUESTIONS - 1).to_string(),
        "the seven that were answered, not the eight that were asked"
    );
    assert_eq!(
        sample(&text, "ignis_decision_answer_mass_count", ""),
        (QUESTIONS - 1).to_string()
    );
}

#[tokio::test]
async fn a_server_without_metrics_serves_decisions_just_the_same() {
    // The projection is opt-in (ADR 0017) and the endpoint must not care:
    // `--server-metrics` off installs no `Metrics`, and the recording site is the
    // only thing that changes.
    let compute = Arc::new(MockCompute::new());
    let plain = server(compute);
    assert!(plain.metrics_app().is_none(), "metrics are off");
    let (status, response) = decide(&plain.app(), JEV_CHOICE).await;
    assert_eq!(status, 200, "{response}");
    assert_eq!(response["answers"]["department"]["type"], "choice");
}

// ── the scalar (GitHub #255, spec 10) ────────────────────────────────────

const SCALAR: &str = r#"{
  "state": "The batch ran for 3 days.",
  "questions": {
    "days": { "type": "scalar", "instructions": "How many days did the batch run?", "digits": 1 }
  }
}"#;

/// A scalar is billed for what it wrote, not for the ceiling it was allowed
/// (acceptance 1, 2 and 4).
///
/// The mock's draw is arbitrary but deterministic, so the seed decides
/// whether a given run answers or is refused, and both happen across a
/// handful of seeds. A test pinned to one seed would pass just as well if
/// the terminator never fired.
///
/// **What this cannot check, and where it is checked instead.**
/// `usage.output_tokens` is rebuilt by `generated` from the answer's own
/// spelling, so asserting `written + 1` here restates that formula rather
/// than verifying it. The independent check would be the engine's own token
/// count, and `ignis_decoded_tokens_total` is not it: `Telemetry::on_token`
/// returns early for a request the consumer never registered, which is every
/// request on this endpoint, so that counter reads 0 for a `number` and a
/// `point` too. What does pin the engine's side is
/// `constrained_run.rs::terminator`, which counts the `SchedEvent::Token`s a
/// terminated run emits.
#[tokio::test]
async fn a_scalar_is_billed_for_the_run_it_wrote_and_not_for_its_ceiling() {
    let mut terminated = 0;
    let mut refused = 0;
    for seed in 0..12u64 {
        let compute = Arc::new(MockCompute::with_seed(seed));
        let (status, body) = decide(&app(compute), SCALAR).await;
        assert_eq!(status, 200, "seed {seed}: {body}");
        let answer = &body["answers"]["days"];
        let billed = body["usage"]["output_tokens"].as_u64().expect("a count");
        // `digits: 1` leaves room for one digit, a point and the brace.
        assert!(billed <= 3, "seed {seed}: billed past the ceiling: {body}");
        match answer["type"].as_str() {
            Some("scalar") => {
                let text = answer["text"].as_str().expect("the spelling");
                let written = text.chars().count() as u64;
                assert_eq!(
                    billed,
                    written + 1,
                    "seed {seed}: the brace that closed the run is a token too: {body}"
                );
                terminated += 1;
                assert!(answer["value"].is_number(), "seed {seed}: {body}");
            }
            // The schedule permits runs a number cannot be made of — `3.`
            // and a bare sign — and runs with more digits than the question
            // allowed, because a step cannot tell a digit from a point.
            // Both are refused **by name** rather than reported as some
            // number, which is the property under test; the mock draws
            // arbitrarily, so which of the two it produces is not.
            Some("error") => {
                let code = answer["code"].as_str().unwrap_or_default();
                assert!(
                    matches!(code, "malformed_scalar" | "too_many_digits"),
                    "seed {seed}: a fault the reader does not name: {body}"
                );
                refused += 1;
                assert_eq!(
                    billed, 0,
                    "seed {seed}: a question that did not answer bills nothing, however many                      rounds the engine spent on it: {body}"
                );
            }
            other => panic!("seed {seed}: unexpected answer {other:?}: {body}"),
        }
    }
    assert!(terminated > 0, "no seed closed its own object; the terminator never fired");
    // The mock draws arbitrarily, so with the digit ceiling enforced it
    // produces a refusal far more often than a run that fills the schedule
    // without closing. The at-the-cap row of the table is pinned in
    // `scalar.rs`'s own tests, where the run can be written out by hand.
    assert!(refused > 0, "no seed produced a run the reader had to refuse");
}

/// A scalar is counted under its own primitive and observes no answer mass:
/// it generates its answer rather than reading one position (ADR 0017).
#[tokio::test]
async fn a_scalar_is_counted_as_a_scalar_and_has_no_answer_mass() {
    let compute = Arc::new(MockCompute::new());
    let server = server(compute).with_metrics();
    let metrics = server.metrics_app().expect("--server-metrics is on");
    let app = server.app();

    let (status, body) = decide(&app, SCALAR).await;
    assert_eq!(status, 200, "{body}");

    let after = scrape(&metrics).await;
    assert_eq!(sample(&after, "ignis_decisions_total", "type=\"scalar\""), "1");
    assert_eq!(sample(&after, "ignis_decisions_total", "type=\"number\""), "0");
    // The histogram is rendered — the first decision of any kind brings both
    // series into the exposition — and it is **empty**, which is the claim:
    // a generated answer stands on no single position's distribution, so
    // there was nothing to observe. `sum(decisions) - mass_count` is the
    // number of generated answers, and ADR 0017 says so.
    assert_eq!(
        sample(&after, "ignis_decision_answer_mass_count", ""),
        "0",
        "{after}"
    );
}

// ── point in one pass: the pointing head (GitHub #260, spec 13) ─────────
//
// The mock's attention readout is deterministic with its peak at a
// documented key (`MockCompute::attention_peak`), so everything above the
// seam — the default method, the refusals, the region rule, the rescaling
// onto the submitted image, the rounds that do not run — is testable here.
// Whether the head points at the right button is the GPU acceptance's.

/// A mock whose backend reports the served artifact's hash, so the server's
/// own lookup finds a calibrated pointing head — the same path a real load
/// takes, not a field set by hand.
fn calibrated_compute() -> Arc<MockCompute> {
    let served = ignis_core::pointing::calibrated_artifacts()
        .next()
        .expect("the calibration table names at least the served artifact");
    Arc::new(MockCompute::with_blob_identity(ignis_core::BlobIdentity {
        artifact: served,
        ..ignis_core::BlobIdentity::UNSET
    }))
}

/// `server` as a load calibrated with a pointing head and no head set — spec
/// 13's calibration, which the table no longer holds for any artifact.
fn pointing_head_only(server: Server) -> Server {
    server.update_active(|model| {
        model.calibration =
            model.calibration.map(|calibration| ignis_core::pointing::Calibration { set: None, ..calibration });
    });
    server
}

fn point_over_image(width: u32, height: u32, questions: &str) -> String {
    use support::media::{data_uri, png};
    format!(
        r#"{{"state":[{{"type":"image_url","image_url":{{"url":"{}"}}}}],"questions":{{{questions}}}}}"#,
        data_uri(&png(width, height))
    )
}

/// The mock's head set, read the way `/v1/decide` reads it: the job's last
/// chunk, the query it named, the image's grid.
struct HeadJob {
    query: ignis_core::pointing::AttentionQuery,
    rows: usize,
    cols: usize,
}

fn head_job(compute: &MockCompute) -> HeadJob {
    let jobs: Vec<_> = compute.prefill_calls().into_iter().flatten().collect();
    let last = jobs.last().expect("the question was prefilled");
    let query = last.attention.clone().expect("its last chunk asked for the attention readout");
    let item = &last.multimodal.as_ref().expect("an image prompt").media[0];
    assert_eq!(
        (query.key_begin as usize, query.key_count as usize),
        (item.token_span.begin, item.token_span.count),
        "the readout names the image's placeholder span"
    );
    let (rows, cols) = ((item.grid.h / 2) as usize, (item.grid.w / 2) as usize);
    HeadJob { query, rows, cols }
}

/// Spec 14 acceptance 3, the default: no `method` on a load calibrated with a
/// head set is read off the set anchored on the pointing head — the point is
/// the centre of the object's extent, and the answer carries the extent —
/// after zero decode rounds.
///
/// The mock's set peaks on the pointing head's key and the two after it
/// (`MockCompute::attention_set_argmax`), a third of each, so the kept cells
/// are those three and the extent is exactly them: one row, three cells, its
/// centre the middle one.
#[tokio::test]
async fn a_point_with_no_method_is_read_off_the_head_set_in_one_pass() {
    const WIDTH: u32 = 640;
    const HEIGHT: u32 = 360;
    let compute = calibrated_compute();
    let server = seeing_server(compute.clone());
    let calibration = server.active().calibration.expect("the server found its calibration by the artifact's hash");
    assert_eq!(
        calibration.head,
        ignis_core::pointing::PointingHead {
            gqa_ordinal: 9,
            query_head: 10
        },
        "the pointing head"
    );
    let set = calibration.set.expect("and the head set beside it");
    let body = point_over_image(
        WIDTH,
        HEIGHT,
        r#""where":{"type":"point","instructions":"click the blue button"}"#,
    );
    let (status, response) = decide(&server.app(), &body).await;
    assert_eq!(status, 200, "{response}");
    let answer = &response["answers"]["where"];
    assert_eq!(answer["type"], "point", "{response}");
    assert_eq!(answer["method"], "head", "{response}");
    assert!(answer.get("digits").is_none(), "a head point has no digit trace: {answer}");

    let HeadJob { query, rows, cols } = head_job(&compute);
    assert_eq!((query.head.gqa_ordinal, query.head.query_head), (9, 10));
    let named = query.set.as_ref().expect("the readout names the head set");
    assert_eq!(&*named.heads, set.heads, "all of it, in its order");
    assert_eq!(
        named.excluded(),
        set.fallback_cells(rows as u32, cols as u32).as_slice(),
        "with the grid's fallback cells excluded"
    );
    let peak = MockCompute::attention_peak(query.key_count);
    let (row, col) = (peak / cols, peak % cols);
    assert!(col + 2 < cols && !named.excluded().iter().any(|&k| (peak..peak + 3).contains(&(k as usize))));
    let (cw, ch) = (f64::from(WIDTH) / cols as f64, f64::from(HEIGHT) / rows as f64);
    // Spec 15, restated from the mock's published constants: the set's heads
    // sit on three columns of one row, each leaning by
    // `ATTENTION_SUB_CELL` inside its cell, and the span of three distinct
    // cells is grown by the allowance at three.
    let (dx, dy) = MockCompute::ATTENTION_SUB_CELL;
    let allowance = ALLOWANCE_FLAT + ALLOWANCE_PER_N / 3.0;
    let (x_lo, x_hi) = (col as f64 + 0.5 + dx - allowance, col as f64 + 2.5 + dx + allowance);
    let (y_lo, y_hi) = (row as f64 + 0.5 + dy - allowance, row as f64 + 0.5 + dy + allowance);
    let extent = |corner: &str| answer["extent"][corner].as_i64().expect("an extent corner");
    assert_eq!(extent("x0"), (x_lo * cw).round() as i64, "{answer}");
    assert_eq!(extent("x1"), (x_hi * cw).round() as i64, "{answer}");
    assert_eq!(extent("y0"), (y_lo * ch).round() as i64, "{answer}");
    assert_eq!(extent("y1"), (y_hi * ch).round() as i64, "{answer}");
    let (mid_x, mid_y) = ((x_lo + x_hi) / 2.0, (y_lo + y_hi) / 2.0);
    assert_eq!(answer["pixels"]["x"].as_i64(), Some((mid_x * cw).round() as i64), "{answer}");
    assert_eq!(answer["pixels"]["y"].as_i64(), Some((mid_y * ch).round() as i64), "{answer}");
    let normalized = |fraction: f64| (fraction * 999.0).round() as u64;
    assert_eq!(answer["normalized"]["x"].as_u64(), Some(normalized(mid_x / cols as f64)));
    assert_eq!(answer["normalized"]["y"].as_u64(), Some(normalized(mid_y / rows as f64)));
    // The reading resolves inside the cell, so it answers to half of one.
    let uncertainty = |axis: &str| answer["uncertainty"][axis].as_f64().expect("an uncertainty");
    assert!(
        (uncertainty("x") - cw / 2.0).abs() < 1e-9 && (uncertainty("y") - ch / 2.0).abs() < 1e-9,
        "{answer}"
    );
    // The confidence is still the pointing head's own.
    assert_eq!(answer["region"]["cells"], 1, "{answer}");
    let gap = f64::from(MockCompute::ATTENTION_PEAK_SCORE - MockCompute::ATTENTION_BACKGROUND_SCORE);
    let share = 1.0 / (1.0 + (query.key_count as f64 - 1.0) * (-gap).exp());
    assert!((answer["region"]["share"].as_f64().expect("a share") - share).abs() < 1e-9, "{answer}");

    assert!(compute.decode_calls().is_empty(), "zero decode rounds ran");
    assert_eq!(response["usage"]["output_tokens"], 0, "{response}");
}

/// Spec 13's reading, unchanged, on a load calibrated with a pointing head
/// and no head set: the peak's own cell, one token cell of uncertainty and
/// the region's share — and no `extent`, after zero decode rounds.
#[tokio::test]
async fn a_load_with_a_pointing_head_only_answers_without_an_extent() {
    const WIDTH: u32 = 640;
    const HEIGHT: u32 = 360;
    let compute = calibrated_compute();
    let server = pointing_head_only(seeing_server(compute.clone()));
    let body = point_over_image(
        WIDTH,
        HEIGHT,
        r#""where":{"type":"point","instructions":"click the blue button"}"#,
    );
    let (status, response) = decide(&server.app(), &body).await;
    assert_eq!(status, 200, "{response}");
    let answer = &response["answers"]["where"];
    assert_eq!(answer["type"], "point", "{response}");
    assert_eq!(answer["method"], "head", "{response}");
    assert!(answer.get("digits").is_none(), "a head point has no digit trace: {answer}");
    assert!(answer.get("extent").is_none(), "no head set, no extent: {answer}");

    // Where the mock's peak is, on the image's own grid.
    let jobs: Vec<_> = compute.prefill_calls().into_iter().flatten().collect();
    let last = jobs.last().expect("the question was prefilled");
    let query = last.attention.clone().expect("its last chunk asked for the attention readout");
    assert_eq!(query.set, None, "and the readout names no set");
    let item = &last.multimodal.as_ref().expect("an image prompt").media[0];
    assert_eq!(
        (query.key_begin as usize, query.key_count as usize),
        (item.token_span.begin, item.token_span.count),
        "the readout names the image's placeholder span"
    );
    assert_eq!((query.head.gqa_ordinal, query.head.query_head), (9, 10));
    let (rows, cols) = ((item.grid.h / 2) as usize, (item.grid.w / 2) as usize);
    assert!(rows != cols, "a non-square grid, so a swapped axis cannot pass: {rows}x{cols}");
    let peak = MockCompute::attention_peak(query.key_count);
    let (row, col) = (peak / cols, peak % cols);
    let x = (col as f64 + 0.5) * f64::from(WIDTH) / cols as f64;
    let y = (row as f64 + 0.5) * f64::from(HEIGHT) / rows as f64;
    assert_eq!(answer["pixels"]["x"].as_i64(), Some(x.round() as i64), "{answer}");
    assert_eq!(answer["pixels"]["y"].as_i64(), Some(y.round() as i64), "{answer}");
    let normalized = |fraction: f64| (fraction * 999.0).round() as u64;
    assert_eq!(
        answer["normalized"]["x"].as_u64(),
        Some(normalized((col as f64 + 0.5) / cols as f64)),
        "{answer}"
    );
    assert_eq!(
        answer["normalized"]["y"].as_u64(),
        Some(normalized((row as f64 + 0.5) / rows as f64)),
        "{answer}"
    );
    let cell = |side: u32, n: usize| f64::from(side) / n as f64;
    let uncertainty = |axis: &str| answer["uncertainty"][axis].as_f64().expect("an uncertainty");
    assert!((uncertainty("x") - cell(WIDTH, cols)).abs() < 1e-9, "{answer}");
    assert!((uncertainty("y") - cell(HEIGHT, rows)).abs() < 1e-9, "{answer}");
    assert_eq!(answer["region"]["cells"], 1, "{answer}");
    let gap = f64::from(MockCompute::ATTENTION_PEAK_SCORE - MockCompute::ATTENTION_BACKGROUND_SCORE);
    let share = 1.0 / (1.0 + (query.key_count as f64 - 1.0) * (-gap).exp());
    let reported = answer["region"]["share"].as_f64().expect("a share");
    assert!((reported - share).abs() < 1e-9, "{answer}");

    // One pass: nothing decoded, nothing billed, and the prompt still ends
    // in the chain's forced opening, where the head was measured.
    assert!(compute.decode_calls().is_empty(), "zero decode rounds ran");
    assert_eq!(response["usage"]["output_tokens"], 0, "{response}");
    let prompt: Vec<u32> = jobs.iter().flat_map(|job| job.tokens.iter().copied()).collect();
    let opening: Vec<u32> = "{\"x\":".chars().map(|c| c as u32).collect();
    assert!(prompt.ends_with(&opening), "the query sits after the forced opening");
}

/// The chain on request: today's answer, now saying which method made it.
#[tokio::test]
async fn a_point_asking_for_the_chain_is_answered_digit_by_digit() {
    let compute = calibrated_compute();
    let body = point_over_image(
        640,
        360,
        r#""where":{"type":"point","instructions":"click the blue button","method":"chain"}"#,
    );
    let (status, response) = decide(&seeing_server(compute.clone()).app(), &body).await;
    assert_eq!(status, 200, "{response}");
    let answer = &response["answers"]["where"];
    assert_eq!(answer["method"], "chain", "{response}");
    assert_eq!(answer["digits"]["x"].as_array().map(Vec::len), Some(3), "{answer}");
    assert!(answer.get("region").is_none(), "{answer}");
    assert!(!compute.decode_calls().is_empty(), "the chain decodes its digits");
    assert!(
        compute.prefill_calls().iter().flatten().all(|job| job.attention.is_none()),
        "and reads no attention"
    );
    assert_eq!(response["usage"]["output_tokens"], 11);
}

/// Head and chain are one prompt byte for byte, so a mixed request's
/// questions share their prefix and the head is read where it was measured.
/// The chain point is asked under `off`: under the `hidden` default its
/// prompt offers "no value" (GitHub #1001), which the heads read none of.
#[tokio::test]
async fn a_head_point_and_a_chain_point_put_the_same_prompt() {
    let compute = calibrated_compute();
    let body = point_over_image(
        640,
        360,
        r#""head":{"type":"point","instructions":"the blue button"},
           "chain":{"type":"point","instructions":"the blue button","method":"chain","undetermined":"off"}"#,
    );
    let (status, response) = decide(&seeing_server(compute.clone()).app(), &body).await;
    assert_eq!(status, 200, "{response}");
    assert_eq!(response["answers"]["head"]["method"], "head");
    assert_eq!(response["answers"]["chain"]["method"], "chain");
    let jobs: Vec<_> = compute.prefill_calls().into_iter().flatten().collect();
    let requests: std::collections::BTreeSet<u64> = jobs.iter().map(|job| job.request).collect();
    assert_eq!(requests.len(), 2, "two questions, two requests");
    // Whatever the second claimed of the first, each request's prompt is the
    // tokens before its first chunk plus those it prefilled: compare the
    // lengths, and the tails both prefilled themselves.
    let mine = |request: u64| jobs.iter().filter(move |job| job.request == request);
    let prompt_len = |request: u64| {
        mine(request).next().map_or(0, |job| job.start_position as usize)
            + mine(request).map(|job| job.tokens.len()).sum::<usize>()
    };
    let tail = |request: u64| {
        let tokens: Vec<u32> = mine(request).flat_map(|job| job.tokens.iter().copied()).collect();
        tokens[tokens.len().saturating_sub(16)..].to_vec()
    };
    let (first, second) = (*requests.first().unwrap(), *requests.last().unwrap());
    assert_eq!(prompt_len(first), prompt_len(second), "the same number of prompt tokens");
    assert_eq!(tail(first), tail(second), "and the same tokens where both prefilled them");
    let positions = |request: u64| {
        mine(request).find_map(|job| job.multimodal.clone()).expect("an image prompt").positions.clone()
    };
    assert_eq!(positions(first), positions(second), "and the same MRoPE positions throughout");
}

/// Spec 13: an artifact with no calibrated head answers `point` by chain,
/// and refuses an explicit `head` before any prefill.
#[tokio::test]
async fn a_load_without_a_calibrated_head_points_by_chain_and_refuses_head() {
    let compute = Arc::new(MockCompute::new());
    let server = seeing_server(compute.clone());
    assert_eq!(server.active().calibration, None, "an unknown artifact has no head");
    let app = server.app();

    let body = point_over_image(640, 360, r#""where":{"type":"point","instructions":"the button"}"#);
    let (status, response) = decide(&app, &body).await;
    assert_eq!(status, 200, "{response}");
    assert_eq!(response["answers"]["where"]["method"], "chain", "{response}");

    let before = compute.prefill_calls().len();
    let body = point_over_image(
        640,
        360,
        r#""where":{"type":"point","instructions":"the button","method":"head"}"#,
    );
    let (status, response) = decide(&app, &body).await;
    assert_eq!(status, 422, "{response}");
    assert_eq!(response["error"]["code"], "pointing_head_unavailable", "{response}");
    assert_eq!(compute.prefill_calls().len(), before, "refused before any prefill");
}

#[tokio::test]
async fn a_method_on_a_readout_and_an_unknown_method_are_refused() {
    let compute = calibrated_compute();
    let app = seeing_server(compute.clone()).app();
    for (question, code) in [
        (
            r#""f":{"type":"noul","instructions":"is there a button?","method":"head"}"#,
            "method_unsupported",
        ),
        (r#""f":{"type":"number","instructions":"how many?","method":"chain"}"#, "method_unsupported"),
        (r#""f":{"type":"scalar","instructions":"how wide?","method":"head"}"#, "method_unsupported"),
        (r#""f":{"type":"point","instructions":"the button","method":"Head"}"#, "method_unknown"),
        (r#""f":{"type":"point","instructions":"the button","method":"attention"}"#, "method_unknown"),
        (r#""f":{"type":"box","instructions":"the button","method":"set"}"#, "method_unknown"),
    ] {
        let (status, response) = decide(&app, &point_over_image(64, 64, question)).await;
        assert_eq!(status, 422, "{question}: {response}");
        assert_eq!(response["error"]["code"], code, "{question}: {response}");
        if code == "method_unknown" {
            let message = response["error"]["message"].as_str().expect("a message");
            assert!(
                message.contains("\"head\"") && message.contains("\"chain\""),
                "the refusal names the accepted values: {message}"
            );
        }
    }
    assert!(compute.prefill_calls().is_empty(), "nothing reached the engine");
}

/// No image: the same per-answer failure the chain gives, whichever method
/// runs — and a head point spends nothing finding that out.
#[tokio::test]
async fn a_head_point_over_a_text_state_is_the_chains_error_and_costs_nothing() {
    let compute = calibrated_compute();
    let body = r#"{"state":"a paragraph of text",
        "questions":{"where":{"type":"point","instructions":"the button"}}}"#;
    let (status, response) = decide(&app(compute.clone()), body).await;
    assert_eq!(status, 200, "{response}");
    assert_eq!(response["answers"]["where"]["type"], "error", "{response}");
    assert_eq!(response["answers"]["where"]["code"], "state_carries_no_image");
    assert!(compute.prefill_calls().is_empty(), "no span to read, so nothing was submitted");
    assert_eq!(response["usage"]["output_tokens"], 0);
}

/// A head point whose keys the leaf could not read fails as its own
/// question, and says why — never a point read off something else.
#[tokio::test]
async fn a_head_point_the_leaf_could_not_read_is_a_failed_question() {
    let compute = calibrated_compute();
    compute.refuse_attention(0);
    let body = point_over_image(640, 360, r#""where":{"type":"point","instructions":"the button"}"#);
    let (status, response) = decide(&seeing_server(compute.clone()).app(), &body).await;
    assert_eq!(status, 200, "{response}");
    assert_eq!(response["answers"]["where"]["type"], "error", "{response}");
    assert_eq!(response["answers"]["where"]["code"], "attention_unread", "{response}");
}

/// A fan-out mixing head points, head boxes, chain boxes and readouts over
/// one image answers every question, each by its own kind — and the image is
/// prefilled once: every follower claims the first question's prefix.
#[tokio::test]
async fn a_fan_out_mixing_head_points_boxes_and_readouts_over_one_image_answers_all() {
    let compute = calibrated_compute();
    let body = point_over_image(
        640,
        360,
        r#""blue":{"type":"point","instructions":"the blue button"},
           "red":{"type":"point","instructions":"the red button"},
           "frame":{"type":"box","instructions":"the blue button","method":"head"},
           "outline":{"type":"box","instructions":"the red button"},
           "any":{"type":"noul","instructions":"is there a button?"},
           "which":{"type":"choice","instructions":"which colour dominates?",
                    "criteria":{"blue":"mostly blue","red":"mostly red"}},
           "exact":{"type":"point","instructions":"the blue button","method":"chain"}"#,
    );
    let (status, response) = decide(&seeing_server(compute.clone()).app(), &body).await;
    assert_eq!(status, 200, "{response}");
    let answers = &response["answers"];
    assert_eq!(answers["blue"]["method"], "head", "{response}");
    assert!(answers["blue"]["extent"].is_object(), "{response}");
    assert_eq!(answers["red"]["method"], "head", "{response}");
    assert_eq!((&answers["frame"]["type"], &answers["frame"]["method"]), (&json!("box"), &json!("head")));
    assert_eq!((&answers["outline"]["type"], &answers["outline"]["method"]), (&json!("box"), &json!("chain")));
    assert_eq!(answers["exact"]["method"], "chain", "{response}");
    assert_eq!(answers["any"]["type"], "noul", "{response}");
    assert_eq!(answers["which"]["type"], "choice", "{response}");
    // The chain point's 3 + 5 + 3, and the chain box's four times 3 digits
    // and three six-character `,"y0":` separators: 11 + 30.
    assert_eq!(
        response["usage"]["output_tokens"], 41,
        "only the chains generated: {response}"
    );
}

/// A head box is read in the head point's pass: over one image and one
/// instruction the two put the same prompt, token for token and position for
/// position, so a fan-out's head boxes share the image's prefix with its head
/// points (user story 14).
#[tokio::test]
async fn a_head_box_and_a_head_point_put_the_same_prompt() {
    let compute = calibrated_compute();
    let body = point_over_image(
        640,
        360,
        r#""point":{"type":"point","instructions":"the blue button"},
           "box":{"type":"box","instructions":"the blue button","method":"head"}"#,
    );
    let (status, response) = decide(&seeing_server(compute.clone()).app(), &body).await;
    assert_eq!(status, 200, "{response}");
    let jobs: Vec<_> = compute.prefill_calls().into_iter().flatten().collect();
    let requests: std::collections::BTreeSet<u64> = jobs.iter().map(|job| job.request).collect();
    assert_eq!(requests.len(), 2, "two questions, two requests");
    let mine = |request: u64| jobs.iter().filter(move |job| job.request == request);
    let prompt_len = |request: u64| {
        mine(request).next().map_or(0, |job| job.start_position as usize)
            + mine(request).map(|job| job.tokens.len()).sum::<usize>()
    };
    let tail = |request: u64| {
        let tokens: Vec<u32> = mine(request).flat_map(|job| job.tokens.iter().copied()).collect();
        tokens[tokens.len().saturating_sub(16)..].to_vec()
    };
    let positions = |request: u64| {
        mine(request).find_map(|job| job.multimodal.clone()).expect("an image prompt").positions.clone()
    };
    let (first, second) = (*requests.first().unwrap(), *requests.last().unwrap());
    assert_eq!(prompt_len(first), prompt_len(second), "the same number of prompt tokens");
    assert_eq!(tail(first), tail(second), "the same tokens where both prefilled them");
    assert_eq!(positions(first), positions(second), "and the same MRoPE positions throughout");
}

/// Spec 14 acceptance 3: a box asking for `head` is the head set's extent,
/// read in the point's pass — the point's system text and forced `{"x":` —
/// in the chain box's pixels and 0-999 scale, one token cell per edge, the
/// pointing head's region and no digits, after zero decode rounds.
#[tokio::test]
async fn a_box_asking_for_the_head_is_the_extent_in_one_pass() {
    const WIDTH: u32 = 640;
    const HEIGHT: u32 = 360;
    let compute = calibrated_compute();
    let body = point_over_image(
        WIDTH,
        HEIGHT,
        r#""frame":{"type":"box","instructions":"the blue button","method":"head"}"#,
    );
    let (status, response) = decide(&seeing_server(compute.clone()).app(), &body).await;
    assert_eq!(status, 200, "{response}");
    let answer = &response["answers"]["frame"];
    assert_eq!((&answer["type"], &answer["method"]), (&json!("box"), &json!("head")), "{response}");
    assert!(answer.get("digits").is_none(), "a head box has no digit trace: {answer}");
    assert_eq!(answer["region"]["cells"], 1, "{answer}");

    let HeadJob { query, rows, cols } = head_job(&compute);
    assert!(query.set.is_some(), "a head box reads the set");
    let peak = MockCompute::attention_peak(query.key_count);
    let (row, col) = (peak / cols, peak % cols);
    let (cw, ch) = (f64::from(WIDTH) / cols as f64, f64::from(HEIGHT) / rows as f64);
    // The same extent the point is the centre of (spec 15), restated from
    // the mock's published sub-cell lean and the allowance at three cells.
    let (dx, dy) = MockCompute::ATTENTION_SUB_CELL;
    let allowance = ALLOWANCE_FLAT + ALLOWANCE_PER_N / 3.0;
    let corners = [
        ("x0", (col as f64 + 0.5 + dx - allowance) * cw, WIDTH, cw),
        ("y0", (row as f64 + 0.5 + dy - allowance) * ch, HEIGHT, ch),
        ("x1", (col as f64 + 2.5 + dx + allowance) * cw, WIDTH, cw),
        ("y1", (row as f64 + 0.5 + dy + allowance) * ch, HEIGHT, ch),
    ];
    for (corner, at, side, cell) in corners {
        assert_eq!(answer["pixels"][corner].as_i64(), Some(at.round() as i64), "{corner}: {answer}");
        assert_eq!(
            answer["normalized"][corner].as_u64(),
            Some((at / f64::from(side) * 999.0).round() as u64),
            "{corner}: {answer}"
        );
        // Half a cell per edge: the reading resolves inside one.
        assert!(
            (answer["uncertainty"][corner].as_f64().unwrap() - cell / 2.0).abs() < 1e-9,
            "{corner}: {answer}"
        );
    }
    assert!(compute.decode_calls().is_empty(), "zero decode rounds ran");
    assert_eq!(response["usage"]["output_tokens"], 0, "{response}");
    let jobs: Vec<_> = compute.prefill_calls().into_iter().flatten().collect();
    let prompt: Vec<u32> = jobs.iter().flat_map(|job| job.tokens.iter().copied()).collect();
    let opening: Vec<u32> = "{\"x\":".chars().map(|c| c as u32).collect();
    assert!(prompt.ends_with(&opening), "read where the point is read, after the forced `{{\"x\":`");
}

/// The chain box, today's answer, now naming its method; and a box with no
/// `method` is still the chain's (spec 14: the box's default moves only on
/// the acceptance's rule).
#[tokio::test]
async fn a_box_by_default_or_asking_for_the_chain_is_answered_digit_by_digit() {
    for method in ["", r#","method":"chain""#] {
        let compute = calibrated_compute();
        let body = point_over_image(
            640,
            360,
            &format!(r#""frame":{{"type":"box","instructions":"the blue button"{method}}}"#),
        );
        let (status, response) = decide(&seeing_server(compute.clone()).app(), &body).await;
        assert_eq!(status, 200, "{response}");
        let answer = &response["answers"]["frame"];
        assert_eq!(answer["method"], "chain", "{method}: {response}");
        assert_eq!(answer["digits"]["x0"].as_array().map(Vec::len), Some(3), "{answer}");
        assert!(answer.get("region").is_none(), "{answer}");
        assert!(!compute.decode_calls().is_empty(), "the chain decodes its digits");
        assert!(compute.prefill_calls().iter().flatten().all(|job| job.attention.is_none()));
    }
}

/// A head box needs the head set: refused before any prefill on a load with a
/// pointing head only, and on a load with no calibration at all.
#[tokio::test]
async fn a_head_box_on_a_load_without_a_head_set_is_refused_before_any_prefill() {
    let head_only = pointing_head_only(seeing_server(calibrated_compute()));
    let uncalibrated = seeing_server(Arc::new(MockCompute::new()));
    for server in [head_only, uncalibrated] {
        let app = server.app();
        let body = point_over_image(
            640,
            360,
            r#""frame":{"type":"box","instructions":"the button","method":"head"}"#,
        );
        let (status, response) = decide(&app, &body).await;
        assert_eq!(status, 422, "{response}");
        assert_eq!(response["error"]["code"], "pointing_head_unavailable", "{response}");
        // And the chain is still there for the asking.
        let body = point_over_image(640, 360, r#""frame":{"type":"box","instructions":"the button"}"#);
        let (status, response) = decide(&app, &body).await;
        assert_eq!((status, &response["answers"]["frame"]["method"]), (200, &json!("chain")), "{response}");
    }
}

/// No image: the same per-answer failure the chain gives, for a head box as
/// for a head point, and nothing submitted.
#[tokio::test]
async fn a_head_box_over_a_text_state_is_the_chains_error_and_costs_nothing() {
    let compute = calibrated_compute();
    let body = r#"{"state":"a paragraph of text",
        "questions":{"frame":{"type":"box","instructions":"the button","method":"head"}}}"#;
    let (status, response) = decide(&app(compute.clone()), body).await;
    assert_eq!(status, 200, "{response}");
    assert_eq!(response["answers"]["frame"]["code"], "state_carries_no_image", "{response}");
    assert!(compute.prefill_calls().is_empty(), "no span to read, so nothing was submitted");
}

// ── Qwen4-35B-A3B's heads by the image's size (GitHub #1011) ────────────
//
// The mock reports one of Qwen4-35B-A3B's files' content hashes, so the
// server's own lookup finds that file's calibration, as a real load does:
// its heads answer a `point` from its size in image cells (merged image
// tokens) up to 16,384, and no `box`. The seeing server's processor holds an
// image to 1,024 cells, under every file's size; a size field moves it.

/// Qwen4-35B-A3B's trellis and NVFP4 files' content hashes (GitHub #1018).
const QWEN4_TRELLIS: &str = "c6e645474d9e5c20c127cb497c43d70dab47ae5211752297b6546be683d40508";
const QWEN4_NVFP4: &str = "a090c0140040e45d099bf668772e6a742db34bbdcbd5312dce57d9a3b8b957e5";

fn artifact_of(hex: &str) -> ignis_core::ArtifactHash {
    ignis_core::ArtifactHash::from_hex(hex).expect("a content hash")
}

fn qwen4_compute(file: &str) -> Arc<MockCompute> {
    Arc::new(MockCompute::with_blob_identity(ignis_core::BlobIdentity {
        artifact: artifact_of(file),
        ..ignis_core::BlobIdentity::UNSET
    }))
}

/// A Qwen4-35B-A3B load of `compute`'s file that takes images to 1,024
/// cells, with no size field set.
fn qwen4_server(compute: Arc<MockCompute>) -> Server {
    let server = seeing_server(compute).with_family(ignis_core::compute::ModelFamily::Qwen4_35bA3b);
    assert!(server.active().calibration.is_some(), "the file's hash finds its calibration");
    server
}

/// [`qwen4_server`] whose processor takes any image the files' heads were
/// measured on: 4,096 px square, 16,384 cells.
fn qwen4_server_to_4096(compute: Arc<MockCompute>) -> Server {
    qwen4_server_within(compute, 1 << 16)
}

/// [`qwen4_server_to_4096`] with a request's vision budget `max_vision_tokens`.
fn qwen4_server_within(compute: Arc<MockCompute>, max_vision_tokens: u64) -> Server {
    qwen4_seeing(server(compute), max_vision_tokens)
}

/// `server` as [`qwen4_server_within`] has it see.
fn qwen4_seeing(server: Server, max_vision_tokens: u64) -> Server {
    use ignis_server::media::{MediaAcquirer, MediaPolicy};
    use support::media::processor;
    let limits = ignis_artifact::vision::ProcessorOptions {
        min_pixels: 32 * 32,
        max_pixels: 1 << 24,
        max_encoded_media_bytes: 1 << 24,
        max_decoded_pixels: 1 << 24,
        max_raw_patches: 1 << 18,
        max_vision_tokens,
    };
    server
        .with_request_timeout(std::time::Duration::from_secs(30))
        .with_media(Arc::new(MediaAcquirer::new(Arc::new(processor(limits.clone())), limits, MediaPolicy::new(false, 1 << 22))))
        .with_family(ignis_core::compute::ModelFamily::Qwen4_35bA3b)
}

/// On the NVFP4 file, whose size is 4,096 image cells: a `point` with no
/// `method` on a 2,048 px square, 64 x 64 = 4,096 cells, is read off the
/// file's heads in one pass with the 27B's answer — its method, the region
/// and its share, the extent — after zero decode rounds; on a 992 px one,
/// 31 x 31 = 961 cells, under the 2,040 it is enlarged from (GitHub #1027),
/// the digit chain answers, and reads no head.
#[tokio::test]
async fn on_qwen4_a_point_on_an_image_of_its_files_size_is_read_off_the_heads_and_a_smaller_one_by_the_chain() {
    let compute = qwen4_compute(QWEN4_NVFP4);
    let server = qwen4_server_to_4096(compute.clone());
    let app = server.app();
    let (status, response) = decide(&app, &point_over_image(2048, 2048, r#""where":{"type":"point","instructions":"the blue button"}"#)).await;
    assert_eq!(status, 200, "{response}");
    let answer = &response["answers"]["where"];
    assert_eq!(answer["method"], "head", "{answer}");
    assert!(answer["region"]["share"].is_f64() && answer["region"]["cells"].is_u64(), "{answer}");
    for corner in ["x0", "y0", "x1", "y1"] {
        assert!(answer["extent"][corner].is_i64(), "{corner}: {answer}");
    }
    assert!(answer.get("digits").is_none(), "{answer}");
    assert!(compute.decode_calls().is_empty(), "zero decode rounds ran");
    let HeadJob { query, rows, cols } = head_job(&compute);
    assert_eq!((rows, cols), (64, 64), "a 2,048 px square is 4,096 image cells");
    assert_eq!((query.head.gqa_ordinal, query.head.query_head), (3, 3), "the NVFP4 file's pointing head, L15.h3");
    assert_eq!(query.set.as_ref().map(|set| set.heads.len()), Some(45), "and its head set");
    assert_eq!(query.set.as_ref().map(|set| set.excluded().to_vec()), Some(vec![0, 1, 63, 4095]), "with that grid's fallback cells");

    let before = compute.prefill_calls().len();
    let (status, response) = decide(&app, &point_over_image(992, 992, r#""where":{"type":"point","instructions":"the blue button"}"#)).await;
    assert_eq!(status, 200, "{response}");
    let answer = &response["answers"]["where"];
    assert_eq!(answer["method"], "chain", "961 cells, under the file's 2,040: {answer}");
    assert_eq!(answer["digits"]["x"].as_array().map(Vec::len), Some(3), "{answer}");
    assert!(answer.get("region").is_none() && answer.get("extent").is_none(), "{answer}");
    assert!(compute.prefill_calls()[before..].iter().flatten().all(|job| job.attention.is_none()), "and reads no head");
}

/// On the trellis file, whose size is 6,400 cells: a 640 x 360 image, 220
/// cells, takes the chain with no `method` and by name; asked of the heads
/// by name, it is refused before any prefill by a code of its own that
/// names the file's size and the image's cells.
#[tokio::test]
async fn on_qwen4_the_heads_asked_by_name_on_an_image_under_the_files_size_are_refused_naming_both() {
    let compute = qwen4_compute(QWEN4_TRELLIS);
    let app = qwen4_server(compute.clone()).app();
    let (status, response) = decide(&app, &point_over_image(640, 360, r#""where":{"type":"point","instructions":"the button","method":"head"}"#)).await;
    assert_eq!((status, response["error"]["code"].as_str()), (422, Some("image_outside_head_size")), "{response}");
    let message = response["error"]["message"].as_str().expect("a message");
    assert!(message.contains("220") && message.contains("6,400") && message.contains("16,384"), "{message}");
    assert!(compute.prefill_calls().is_empty(), "refused before any prefill");
    for method in ["", r#","method":"chain""#] {
        let body = point_over_image(640, 360, &format!(r#""where":{{"type":"point","instructions":"the button"{method}}}"#));
        let (status, response) = decide(&app, &body).await;
        assert_eq!((status, &response["answers"]["where"]["method"]), (200, &json!("chain")), "{method}: {response}");
    }
    assert!(compute.prefill_calls().iter().flatten().all(|job| job.attention.is_none()), "no head read");
}

/// A size field set on the load (`model.point_head_cells`) moves the file's
/// size: at 100 cells the 640 x 360 image's 220 are the heads'. And past the
/// largest image the calibration measured, the chain answers again, the
/// heads by name refused.
#[tokio::test]
async fn on_qwen4_a_size_field_moves_the_size_and_past_the_largest_image_measured_the_chain_answers() {
    let compute = qwen4_compute(QWEN4_TRELLIS);
    let app = qwen4_server(compute.clone()).with_head_cells(Some(100), None).expect("under the largest size").app();
    let body = point_over_image(640, 360, r#""where":{"type":"point","instructions":"the button"}"#);
    let (status, response) = decide(&app, &body).await;
    assert_eq!((status, &response["answers"]["where"]["method"]), (200, &json!("head")), "{response}");
    assert!(response["answers"]["where"]["extent"].is_object(), "{response}");

    let compute = qwen4_compute(QWEN4_TRELLIS);
    let server = qwen4_server(compute.clone());
    server.update_active(|model| {
        model.calibration = model.calibration.map(|calibration| ignis_core::pointing::Calibration {
            point_served: Some(ignis_core::pointing::Served { default_cells: Some(100), named_cells: 100, largest_cells: Some(200), enlarged: None }),
            ..calibration
        });
    });
    let app = server.app();
    let (status, response) = decide(&app, &body).await;
    assert_eq!((status, &response["answers"]["where"]["method"]), (200, &json!("chain")), "220 cells, past 200: {response}");
    let named = point_over_image(640, 360, r#""where":{"type":"point","instructions":"the button","method":"head"}"#);
    let (status, response) = decide(&app, &named).await;
    assert_eq!((status, response["error"]["code"].as_str()), (422, Some("image_outside_head_size")), "{response}");
}

/// No file serves a head `box`: with no `method` it is the chain's even on an
/// image the heads answer a `point` on, and asked of the heads by name it is
/// refused as on a file with no calibration for it. Its size field set, the
/// same: the field moves only a box the calibration serves, so no field
/// serves a box nobody measured, and the load logs nothing of it.
#[tokio::test]
async fn on_qwen4_a_box_is_the_chains_whatever_its_size_field_says() {
    let compute = qwen4_compute(QWEN4_TRELLIS);
    let app = qwen4_server(compute.clone()).with_head_cells(Some(100), None).expect("under the largest size").app();
    let (status, response) = decide(&app, &point_over_image(640, 360, r#""frame":{"type":"box","instructions":"the button"}"#)).await;
    assert_eq!((status, &response["answers"]["frame"]["method"]), (200, &json!("chain")), "{response}");
    let before = compute.prefill_calls().len();
    let (status, response) = decide(&app, &point_over_image(640, 360, r#""frame":{"type":"box","instructions":"the button","method":"head"}"#)).await;
    assert_eq!((status, response["error"]["code"].as_str()), (422, Some("pointing_head_unavailable")), "{response}");
    assert_eq!(compute.prefill_calls().len(), before, "refused before any prefill");

    let compute = qwen4_compute(QWEN4_TRELLIS);
    let server = qwen4_server(compute.clone());
    let unmoved = server.active().calibration;
    let server = server.with_head_cells(None, Some(100)).expect("nothing to bound");
    assert_eq!(server.active().calibration, unmoved, "the box's field moves nothing");
    let app = server.app();
    let (status, response) = decide(&app, &point_over_image(640, 360, r#""frame":{"type":"box","instructions":"the button"}"#)).await;
    assert_eq!((status, &response["answers"]["frame"]["method"]), (200, &json!("chain")), "{response}");
    let before = compute.prefill_calls().len();
    let (status, response) = decide(&app, &point_over_image(640, 360, r#""frame":{"type":"box","instructions":"the button","method":"head"}"#)).await;
    assert_eq!((status, response["error"]["code"].as_str()), (422, Some("pointing_head_unavailable")), "{response}");
    assert_eq!(compute.prefill_calls().len(), before, "refused before any prefill");
}

/// A size field past the largest image the file's heads were measured on is
/// refused, naming the reading and the bound, as the load refuses it: no
/// field serves a size nobody measured.
#[tokio::test]
async fn on_qwen4_a_size_field_past_the_largest_measured_size_is_refused() {
    let server = qwen4_server(qwen4_compute(QWEN4_TRELLIS));
    let refused = server.with_head_cells(Some(20_000), None).err().expect("past 16,384");
    assert_eq!((refused.reading, refused.cells, refused.largest_cells), ("point", 20_000, 16_384));
}

/// A size field does nothing on a file with no calibration: a `point` there
/// is the chain's at every size, and the heads asked by name are refused as
/// before.
#[tokio::test]
async fn a_size_field_on_a_file_with_no_calibration_does_nothing() {
    let compute = Arc::new(MockCompute::new());
    let server = seeing_server(compute.clone())
        .with_family(ignis_core::compute::ModelFamily::Qwen4_35bA3b)
        .with_head_cells(Some(100), Some(100))
        .expect("nothing to bound");
    assert_eq!(server.active().calibration, None);
    let app = server.app();
    let (status, response) = decide(&app, &point_over_image(640, 360, r#""where":{"type":"point","instructions":"the button"}"#)).await;
    assert_eq!((status, &response["answers"]["where"]["method"]), (200, &json!("chain")), "{response}");
    for kind in ["point", "box"] {
        let body = point_over_image(640, 360, &format!(r#""where":{{"type":"{kind}","instructions":"the button","method":"head"}}"#));
        let (status, response) = decide(&app, &body).await;
        assert_eq!((status, response["error"]["code"].as_str()), (422, Some("pointing_head_unavailable")), "{kind}: {response}");
    }
}

/// The undetermined option on a question the heads answer is refused as on
/// the 27B, and the request's value passes it by; on an image under the
/// file's size the chain answers that question, and carries the option.
#[tokio::test]
async fn on_qwen4_the_undetermined_option_follows_the_method_the_image_gets() {
    let own = r#""where":{"type":"point","instructions":"the button","undetermined":"hidden"}"#;
    let compute = qwen4_compute(QWEN4_TRELLIS);
    let app = qwen4_server(compute.clone()).with_head_cells(Some(100), None).expect("under the largest size").app();
    let (status, response) = decide(&app, &point_over_image(640, 360, own)).await;
    assert_eq!((status, response["error"]["code"].as_str()), (422, Some("undetermined_unsupported")), "{response}");
    assert!(compute.prefill_calls().is_empty(), "refused before any prefill");
    let requested = point_over_image(640, 360, r#""where":{"type":"point","instructions":"the button"}"#)
        .replacen(r#""questions""#, r#""undetermined":"hidden","questions""#, 1);
    let (status, response) = decide(&app, &requested).await;
    let answer = &response["answers"]["where"];
    assert_eq!((status, &answer["method"]), (200, &json!("head")), "{response}");
    assert!(answer.get("undetermined").is_none(), "the heads read no \"no value\": {answer}");

    let compute = qwen4_compute(QWEN4_TRELLIS);
    let app = qwen4_server(compute.clone()).app();
    let (status, response) = decide(&app, &point_over_image(640, 360, own)).await;
    let answer = &response["answers"]["where"];
    assert_eq!((status, &answer["method"]), (200, &json!("chain")), "220 cells, under 6,400: {response}");
    assert!(answer["undetermined"].is_f64(), "the chain's \"no value\" share: {answer}");
}

// ── a small image enlarged for the heads (GitHub #1027) ─────────────────

/// What each prefilled prompt's first image was: its grid in image cells
/// and its digest, in the order asked, one entry a prompt.
fn images_asked(compute: &MockCompute) -> Vec<((u32, u32), [u8; 32])> {
    let mut asked = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for job in compute.prefill_calls().into_iter().flatten() {
        if let (true, Some(multimodal)) = (seen.insert(job.request), &job.multimodal) {
            let item = &multimodal.media[0];
            asked.push(((item.grid.h / 2, item.grid.w / 2), item.content_digest));
        }
    }
    asked
}

/// On the NVFP4 file a 1,600 x 1,440 px image, 50 x 45 = 2,250 cells, is
/// between its enlarging floor, 2,040, and its head size, 4,096: a `point`
/// with no `method` is read off the heads over the image enlarged to 61 rows
/// by 68 columns, 4,148 cells, its aspect ratio kept to the grid's rounding,
/// and the answer — the point, its extent, its uncertainty — is in the
/// pixels of the image sent.
#[tokio::test]
async fn on_qwen4_a_smaller_image_is_enlarged_for_the_heads_and_answered_in_the_pixels_sent() {
    let compute = qwen4_compute(QWEN4_NVFP4);
    let app = qwen4_server_to_4096(compute.clone()).app();
    let (status, response) = decide(&app, &point_over_image(1600, 1440, r#""where":{"type":"point","instructions":"the blue button"}"#)).await;
    assert_eq!(status, 200, "{response}");
    let answer = &response["answers"]["where"];
    assert_eq!(answer["method"], "head", "{answer}");
    assert!(compute.decode_calls().is_empty(), "zero decode rounds ran");
    let HeadJob { query, rows, cols } = head_job(&compute);
    assert_eq!((rows, cols), (61, 68), "enlarged to the head size");
    assert_eq!(query.key_count, 4_148);
    // The mock's peak, a third of the way in: the anchored reading's centre
    // is a column to its right, each cell leaning by `ATTENTION_SUB_CELL`.
    let peak = MockCompute::attention_peak(4_148);
    let (row, col) = (peak / 68, peak % 68);
    assert!(col > 0 && col + 2 < 68, "the mock's three peaks are on one row");
    let (dx, dy) = MockCompute::ATTENTION_SUB_CELL;
    let (cell_w, cell_h) = (1600.0 / 68.0, 1440.0 / 61.0);
    assert_eq!(answer["pixels"]["x"].as_i64(), Some(((col as f64 + 1.5 + dx) * cell_w).round() as i64), "{answer}");
    assert_eq!(answer["pixels"]["y"].as_i64(), Some(((row as f64 + 0.5 + dy) * cell_h).round() as i64), "{answer}");
    assert!((answer["uncertainty"]["x"].as_f64().expect("an uncertainty") - cell_w / 2.0).abs() < 1e-9, "half a cell, in pixels sent: {answer}");
    let extent = |corner: &str| answer["extent"][corner].as_i64().expect("an extent corner");
    assert!(extent("x0") < extent("x1") && extent("x1") <= 1600 && extent("y1") <= 1440, "{answer}");
}

/// The floor's edges, on both sides of the head size: under the floor the
/// chain, from the floor and at every size over it the heads, on the image
/// enlarged or, from the head size, as it is. Each size asked by name too:
/// refused under the floor alone.
#[tokio::test]
async fn on_qwen4_the_heads_answer_from_the_enlarging_floor_by_default_and_by_name() {
    // (side, the grid's side the question is read over, the method)
    let nvfp4 = [(1440, 45, "chain"), (1472, 64, "head"), (1536, 64, "head"), (2016, 64, "head"), (2048, 64, "head"), (2080, 65, "head")];
    let trellis = [(1504, 47, "chain"), (1536, 80, "head"), (2048, 80, "head"), (2560, 80, "head"), (2592, 81, "head")];
    for (file, sizes) in [(QWEN4_NVFP4, &nvfp4[..]), (QWEN4_TRELLIS, &trellis[..])] {
        for &(side, cells, method) in sizes {
            let compute = qwen4_compute(file);
            let app = qwen4_server_to_4096(compute.clone()).app();
            let (status, response) = decide(&app, &point_over_image(side, side, r#""where":{"type":"point","instructions":"the button"}"#)).await;
            assert_eq!((status, response["answers"]["where"]["method"].as_str()), (200, Some(method)), "{side} px: {response}");
            assert_eq!(images_asked(&compute)[0].0, (cells, cells), "{side} px");
            let named = point_over_image(side, side, r#""where":{"type":"point","instructions":"the button","method":"head"}"#);
            let (status, response) = decide(&app, &named).await;
            match method {
                "head" => assert_eq!((status, response["answers"]["where"]["method"].as_str()), (200, Some("head")), "{side} px: {response}"),
                _ => {
                    assert_eq!((status, response["error"]["code"].as_str()), (422, Some("image_outside_head_size")), "{side} px: {response}");
                    let message = response["error"]["message"].as_str().expect("a message");
                    let floor = if file == QWEN4_NVFP4 { "2,040" } else { "2,304" };
                    assert!(message.contains(floor) && message.contains("model.point_enlarge_cells"), "{message}");
                }
            }
        }
    }
}

/// The enlarged image is the `point`'s own: beside it a named chain, a `box`
/// and a `noul` read the image the caller sent, whichever comes first, and
/// two `point`s share the enlarged one, one image to a later request too.
/// The enlarged image has a digest of its own, so nothing kept of one is
/// taken for the other.
#[tokio::test]
async fn on_qwen4_the_enlarged_image_is_the_points_alone() {
    let ask = [
        (r#""a":{"type":"point","instructions":"the button"}"#, 64),
        (r#""b":{"type":"point","instructions":"the button","method":"chain"}"#, 46),
        (r#""c":{"type":"box","instructions":"the button"}"#, 46),
        (r#""d":{"type":"noul","instructions":"Is there a button?"}"#, 46),
        (r#""e":{"type":"point","instructions":"the menu"}"#, 64),
    ];
    for turned in [0, 2] {
        let mut ask = ask;
        ask.rotate_left(turned);
        let compute = qwen4_compute(QWEN4_NVFP4);
        let app = qwen4_server_to_4096(compute.clone()).app();
        let questions = ask.map(|(question, _)| question).join(",");
        let (status, response) = decide(&app, &point_over_image(1472, 1472, &questions)).await;
        assert_eq!(status, 200, "{response}");
        let methods = ["a", "b", "c", "e"].map(|id| response["answers"][id]["method"].as_str().unwrap_or("none").to_owned());
        assert_eq!(methods, ["head", "chain", "chain", "head"], "{response}");
        let asked = images_asked(&compute);
        let mut sides: Vec<u32> = asked.iter().map(|((rows, _), _)| *rows).collect();
        sides.sort_unstable();
        assert_eq!(sides, [46, 46, 46, 64, 64], "each question's own image");
        let digests = |side| asked.iter().filter(|((rows, _), _)| *rows == side).map(|(_, digest)| *digest).collect::<std::collections::BTreeSet<_>>();
        let (sent, enlarged) = (digests(46), digests(64));
        assert_eq!((sent.len(), enlarged.len()), (1, 1), "one image each");
        assert!(sent.is_disjoint(&enlarged), "and two images");
    }
}

/// The floor's field (`model.point_enlarge_cells`): raised, a smaller image
/// is the chain's; at the head size nothing is enlarged, by name neither;
/// under the smallest size measured it is refused; on a file with no
/// calibration it does nothing.
#[tokio::test]
async fn on_qwen4_the_enlarging_floors_field_moves_it_up_and_turns_it_off() {
    let method_at = async |cells: u32, side: u32| {
        let server = qwen4_server_to_4096(qwen4_compute(QWEN4_NVFP4)).with_point_enlarge_cells(Some(cells)).expect("over the floor");
        let (status, response) = decide(&server.app(), &point_over_image(side, side, r#""where":{"type":"point","instructions":"the button"}"#)).await;
        assert_eq!(status, 200, "{response}");
        response["answers"]["where"]["method"].as_str().expect("a method").to_owned()
    };
    assert_eq!(method_at(2_304, 1504).await, "chain");
    assert_eq!(method_at(2_304, 1536).await, "head");
    assert_eq!(method_at(4_096, 2016).await, "chain", "at the head size the enlargement is off");
    assert_eq!(method_at(4_096, 2048).await, "head");
    let refused = qwen4_server(qwen4_compute(QWEN4_NVFP4)).with_point_enlarge_cells(Some(2_039)).err().expect("under 2,040");
    assert_eq!((refused.cells, refused.smallest_cells), (2_039, 2_040));
    let uncalibrated = seeing_server(Arc::new(MockCompute::new())).with_point_enlarge_cells(Some(1)).expect("nothing to bound");
    assert_eq!(uncalibrated.active().calibration, None);
}

/// Where the load has no room for the image enlarged, a request it could
/// serve is still served: under a vision budget of 4,095 tokens a 1,472 px
/// image is the chain's, as sent, and asked of the heads by name it is
/// refused, saying why; and beside a second image that fits the budget only
/// with the first as sent, neither is dropped and the chain answers.
#[tokio::test]
async fn on_qwen4_an_image_the_budget_cannot_hold_enlarged_is_the_chains() {
    let compute = qwen4_compute(QWEN4_NVFP4);
    let app = qwen4_server_within(compute.clone(), 4_095).app();
    let (status, response) = decide(&app, &point_over_image(1472, 1472, r#""where":{"type":"point","instructions":"the button"}"#)).await;
    assert_eq!((status, response["answers"]["where"]["method"].as_str()), (200, Some("chain")), "{response}");
    assert_eq!(images_asked(&compute)[0].0, (46, 46), "the image as sent");
    let (status, response) = decide(&app, &point_over_image(1472, 1472, r#""where":{"type":"point","instructions":"the button","method":"head"}"#)).await;
    assert_eq!((status, response["error"]["code"].as_str()), (422, Some("image_outside_head_size")), "{response}");
    assert!(response["error"]["message"].as_str().expect("a message").contains("vision budget"), "{response}");

    use support::media::{data_uri, png, shade};
    let compute = qwen4_compute(QWEN4_NVFP4);
    let app = qwen4_server_within(compute.clone(), 4_500).app();
    let part = |png: Vec<u8>| format!(r#"{{"type":"image_url","image_url":{{"url":"{}"}}}}"#, data_uri(&png));
    let body = format!(
        r#"{{"state":[{},{{"type":"text","text":"then"}},{}],"questions":{{"where":{{"type":"point","instructions":"the button"}}}}}}"#,
        part(png(1472, 1472)),
        part(shade(1024, 1024, 200))
    );
    let (status, response) = decide(&app, &body).await;
    assert_eq!((status, response["answers"]["where"]["method"].as_str()), (200, Some("chain")), "{response}");
    let jobs: Vec<_> = compute.prefill_calls().into_iter().flatten().collect();
    assert_eq!(jobs[0].multimodal.as_ref().expect("images").media.len(), 2, "both images are in the prompt");
}

/// A `point` that sets its own `undetermined` to `hidden` or `answer` and
/// names no `method` is not enlarged for: under the head size it is the
/// chain's, on the image as sent, with the chain's "no value" share, from the
/// enlarging floor up as under it. At the head size, where the heads answer
/// the image as it is, it is refused as before.
#[tokio::test]
async fn on_qwen4_a_point_with_its_own_undetermined_option_under_the_head_size_is_the_chains() {
    for setting in ["hidden", "answer"] {
        let own = format!(r#""where":{{"type":"point","instructions":"the button","undetermined":"{setting}"}}"#);
        for (side, cells) in [(1440, 45), (1472, 46), (2016, 63)] {
            let compute = qwen4_compute(QWEN4_NVFP4);
            let app = qwen4_server_to_4096(compute.clone()).app();
            let (status, response) = decide(&app, &point_over_image(side, side, &own)).await;
            let answer = &response["answers"]["where"];
            assert_eq!((status, &answer["method"]), (200, &json!("chain")), "{setting}, {side} px: {response}");
            assert!(answer["undetermined"].is_f64(), "{setting}, {side} px: {answer}");
            assert_eq!(images_asked(&compute)[0].0, (cells, cells), "{setting}: the image as sent");
        }
        let app = qwen4_server_to_4096(qwen4_compute(QWEN4_NVFP4)).app();
        let (status, response) = decide(&app, &point_over_image(2048, 2048, &own)).await;
        assert_eq!((status, response["error"]["code"].as_str()), (422, Some("undetermined_unsupported")), "{response}");
    }
}

/// Where the text beside the image and the image enlarged pass the context
/// together, and the image as sent fits: a `point` with no `method` is the
/// chain's, on the image as sent, and one asked of the heads by name is
/// refused `context_exceeded`, before any prefill.
#[tokio::test]
async fn on_qwen4_a_context_with_no_room_for_the_image_enlarged_gives_it_to_the_chain() {
    // 1,472 px square is 2,116 image cells, 4,096 enlarged.
    let context = 4_096;
    let ask = async |compute: &Arc<MockCompute>, method: &str| {
        let scheduler = ConcreteScheduler::with_config(
            SchedulerConfig { model: MODEL.into(), max_sequence_tokens: context, ..SchedulerConfig::default() },
            compute.clone(),
        );
        let server = qwen4_seeing(Server::new(Engine::new(Box::new(scheduler)), Box::new(DecidingTemplate)), 1 << 16);
        let question = format!(r#""where":{{"type":"point","instructions":"the button"{method}}}"#);
        decide(&server.app(), &point_over_image(1472, 1472, &question)).await
    };
    let compute = qwen4_compute(QWEN4_NVFP4);
    let (status, response) = ask(&compute, "").await;
    assert_eq!((status, response["answers"]["where"]["method"].as_str()), (200, Some("chain")), "{response}");
    assert_eq!(images_asked(&compute)[0].0, (46, 46), "the image as sent");

    let compute = qwen4_compute(QWEN4_NVFP4);
    let (status, response) = ask(&compute, r#","method":"head""#).await;
    assert_eq!((status, response["error"]["code"].as_str()), (422, Some("context_exceeded")), "{response}");
    assert!(compute.prefill_calls().is_empty(), "refused before any prefill");
}

/// What the attention past 2,051 keys gives Qwen4-35B-A3B's readout: `-inf`
/// for a key its indexer did not list. The mock's map with every key but the
/// peak and one in five so: on a Qwen4-35B-A3B file the heads still answer,
/// the region's share taken over the keys read alone; the 27B's reading
/// refuses the same map as one the leaf did not produce whole, as before.
#[tokio::test]
async fn on_qwen4_a_key_the_attention_did_not_read_carries_no_mass() {
    struct Unlisted(MockCompute);
    impl ignis_core::Compute for Unlisted {
        fn prefill_step(
            &self,
            jobs: &[ignis_core::PrefillJob],
        ) -> Result<Vec<ignis_core::PrefillOutcome>, ignis_core::ComputeError> {
            let mut outcomes = self.0.prefill_step(jobs)?;
            for outcome in outcomes.iter_mut() {
                if let Some(attention) = outcome.attention.as_mut() {
                    let peak = MockCompute::attention_peak(attention.scores.len() as u32);
                    let scores: Vec<f32> = attention
                        .scores
                        .iter()
                        .enumerate()
                        .map(|(key, &score)| if key == peak || key % 5 == 0 { score } else { f32::NEG_INFINITY })
                        .collect();
                    attention.scores = scores.into();
                }
            }
            Ok(outcomes)
        }

        fn blob_identity(&self) -> ignis_core::BlobIdentity {
            self.0.blob_identity()
        }

        fn decode_step(
            &self,
            jobs: &[ignis_core::DecodeJob],
        ) -> Result<Vec<ignis_core::DecodeOutcome>, ignis_core::ComputeError> {
            self.0.decode_step(jobs)
        }

        fn release(&self, request: ignis_core::RequestId) {
            self.0.release(request);
        }
    }
    let seeing =|hash: ignis_core::ArtifactHash, family| {
        use ignis_server::media::{MediaAcquirer, MediaPolicy};
        use support::media::processor;
        let compute = Unlisted(MockCompute::with_blob_identity(ignis_core::BlobIdentity { artifact: hash, ..ignis_core::BlobIdentity::UNSET }));
        let limits = vision_limits();
        server_over(Arc::new(compute))
            .with_request_timeout(std::time::Duration::from_secs(10))
            .with_media(Arc::new(MediaAcquirer::new(Arc::new(processor(limits.clone())), limits, MediaPolicy::new(false, 1 << 20))))
            .with_family(family)
            .with_head_cells(Some(100), None)
            .expect("under the largest size")
    };
    let body = point_over_image(640, 360, r#""where":{"type":"point","instructions":"the button"}"#);
    let qwen4 = seeing(artifact_of(QWEN4_TRELLIS), ignis_core::compute::ModelFamily::Qwen4_35bA3b);
    let (status, response) = decide(&qwen4.app(), &body).await;
    let answer = &response["answers"]["where"];
    assert_eq!((status, &answer["method"]), (200, &json!("head")), "{response}");
    // 220 keys: the 44 multiples of 5 and the peak, 73, are read.
    let peak = MockCompute::attention_peak(220);
    let read = (0..220).filter(|&key| key == peak || key % 5 == 0).count();
    assert_eq!(read, 45);
    let gap = f64::from(MockCompute::ATTENTION_PEAK_SCORE - MockCompute::ATTENTION_BACKGROUND_SCORE);
    let share = 1.0 / (1.0 + (read as f64 - 1.0) * (-gap).exp());
    assert!((answer["region"]["share"].as_f64().expect("a share") - share).abs() < 1e-9, "{answer}");

    let served = ignis_core::pointing::calibrated_artifacts().next().expect("the 27B's file");
    let the_27b = seeing(served, ignis_core::compute::ModelFamily::Qwen38_27b);
    let (status, response) = decide(&the_27b.app(), &body).await;
    assert_eq!((status, &response["answers"]["where"]["code"]), (200, &json!("attention_malformed")), "{response}");
}

// ── locate (GitHub #275, spec 18 phase B) ────────────────────────────────

/// Six items of three words each. The placeholder template's tokens are the
/// words of what it renders, so the system message `{"evidence":["x a y",
/// "x b y",…]}` is thirteen tokens — `{"evidence":["x`, `a`, `y","x`, `b`,
/// `y","x`, … `f`, `y"]}` — item 0 owning the first three (`y","x` holds one
/// byte of each item and goes to the earlier) and every other item two. The
/// key span is all thirteen, and the mock's heads peak a third of the way
/// in: key 4, `y","x`, which is item 1's.
const LOCATE_STATE: &str = r#"["x a y","x b y","x c y","x d y","x e y","x f y"]"#;

fn decide_body(state: &str, questions: &str) -> String {
    format!(r#"{{"state":{state},"questions":{{{questions}}}}}"#)
}

/// The requests that asked the leaf for an attention readout, each with the
/// query its reading chunk named, in the order they were prefilled.
fn attention_jobs(compute: &MockCompute) -> Vec<(u64, ignis_core::pointing::AttentionQuery)> {
    compute
        .prefill_calls()
        .into_iter()
        .flatten()
        .filter_map(|job| job.attention.clone().map(|query| (job.request, query)))
        .collect()
}

/// Spec 18 acceptance 4: a `locate` is read off the calibrated heads' vote in
/// one prefill of the question and one of its content-free baseline — its
/// answer the voted segment, its value the caller's own, its ranking the
/// voted segments — after zero decode rounds.
#[tokio::test]
async fn a_locate_is_answered_at_the_segment_the_heads_vote_for() {
    let compute = calibrated_compute();
    let server = server(compute.clone());
    let calibration = server.active().locate.expect("the served artifact is calibrated for locate");
    let body = decide_body(LOCATE_STATE, r#""which":{"type":"locate","method":"vote","compression":"none","instructions":"which item names the letter b"}"#);
    let (status, response) = decide(&server.app(), &body).await;
    assert_eq!(status, 200, "{response}");
    assert_eq!(
        response["answers"]["which"],
        json!({"type": "locate", "kind": "log", "method": "vote", "compression": "none",
               "segment": 1, "value": "x b y", "confidence": 1.0,
               "ranking": [{"segment": 1, "share": 1.0}],
               "pointers": [{"segment": 1, "value": "x b y", "share": 1.0}]}),
        "{response}"
    );

    let jobs = attention_jobs(&compute);
    assert_eq!(jobs.len(), 2, "the question and its content-free baseline: {jobs:?}");
    for (_, query) in &jobs {
        assert_eq!((query.key_begin, query.key_count), (0, 13), "the state's key span");
        assert_eq!(query.head, calibration.heads[0], "the best-ranked head reads the row");
        let set = query.set.as_ref().expect("the vote's heads");
        assert_eq!(&*set.heads, calibration.heads, "all of them, in their order");
        assert_eq!(set.read, ignis_core::pointing::SetRead::Rows);
    }
    assert!(compute.decode_calls().is_empty(), "zero decode rounds ran");
    assert_eq!(response["usage"]["output_tokens"], 0, "{response}");
}

/// Spec 18 acceptance 4: every fault a caller can commit with a `locate`
/// refuses the whole request with its own 422, before any prefill.
#[tokio::test]
async fn every_locate_refusal_comes_before_any_prefill() {
    let many_lines = (0..5000).map(|i| format!("line {i}")).collect::<Vec<_>>().join("\\n");
    let long_state = format!("\"{many_lines}\"");
    let cases: Vec<(&str, String, &str)> = vec![
        ("criteria", decide_body(LOCATE_STATE, r#""q":{"type":"locate","method":"vote","compression":"none","instructions":"b","criteria":{"a":"b"}}"#), "criteria_unsupported"),
        ("digits", decide_body(LOCATE_STATE, r#""q":{"type":"locate","method":"vote","compression":"none","instructions":"b","digits":3}"#), "digits_unsupported"),
        ("method", decide_body(LOCATE_STATE, r#""q":{"type":"locate","instructions":"b","method":"head"}"#), "method_unknown"),
        ("within on a noul", decide_body(LOCATE_STATE, r#""q":{"type":"noul","instructions":"b","within":"/0"}"#), "within_unsupported"),
        ("parts", r#"{"state":[{"type":"text","text":"a\nb"}],"questions":{"q":{"type":"locate","method":"vote","compression":"none","instructions":"b"}}}"#.to_owned(), "locate_needs_json_state"),
        ("malformed pointer", decide_body(r#"{"log":"a b\nc d"}"#, r#""q":{"type":"locate","method":"vote","compression":"none","instructions":"b","within":"log"}"#), "locate_within_malformed"),
        ("missing target", decide_body(r#"{"log":"a b\nc d"}"#, r#""q":{"type":"locate","method":"vote","compression":"none","instructions":"b","within":"/logs"}"#), "locate_within_not_found"),
        ("ambiguous target", decide_body(r#"{"log":"a b\nc d","log":"e"}"#, r#""q":{"type":"locate","method":"vote","compression":"none","instructions":"b","within":"/log"}"#), "locate_within_ambiguous"),
        ("an object", decide_body(r#"{"log":"a b\nc d"}"#, r#""q":{"type":"locate","method":"vote","compression":"none","instructions":"b"}"#), "locate_target_unsegmentable"),
        ("one line", decide_body(r#""just one line of text""#, r#""q":{"type":"locate","method":"vote","compression":"none","instructions":"b"}"#), "locate_too_few_segments"),
        ("past the ceiling", decide_body(&long_state, r#""q":{"type":"locate","method":"vote","compression":"none","instructions":"b"}"#), "locate_too_long"),
    ];
    for (what, body, code) in cases {
        let compute = calibrated_compute();
        let (status, response) = decide(&app(compute.clone()), &body).await;
        assert_eq!(status, 422, "{what}: {response}");
        assert_eq!(response["error"]["code"], code, "{what}: {response}");
        assert!(compute.prefill_calls().is_empty(), "{what}: refused before any prefill");
    }
    // A sibling's fault refuses the `locate` beside it too: all or nothing.
    let compute = calibrated_compute();
    let body = decide_body(
        LOCATE_STATE,
        r#""q":{"type":"locate","method":"vote","compression":"none","instructions":"which item names b"},"bad":{"type":"choice","instructions":"x"}"#,
    );
    let (status, _) = decide(&app(compute.clone()), &body).await;
    assert_eq!(status, 422);
    assert!(compute.prefill_calls().is_empty());
}

/// Spec 18 user story 11: a load nobody calibrated `locate` for refuses it
/// before any prefill, naming why, rather than reading heads chosen for
/// another model.
#[tokio::test]
async fn a_locate_on_an_uncalibrated_load_is_refused() {
    let compute = Arc::new(MockCompute::new());
    let server = server(compute.clone());
    assert!(server.active().locate.is_none(), "the mock's default artifact is nobody's");
    let body = decide_body(LOCATE_STATE, r#""q":{"type":"locate","method":"vote","compression":"none","instructions":"which item names b"}"#);
    let (status, response) = decide(&server.app(), &body).await;
    assert_eq!(status, 422, "{response}");
    assert_eq!(response["error"]["code"], "locate_uncalibrated", "{response}");
    assert!(compute.prefill_calls().is_empty());
}

/// Spec 18 acceptance 4: a fan-out mixing `locate`, `choice` and `noul` over
/// one state answers every question, and the content-free baseline is one
/// prefill per target — two `locate`s over the same `within` share one.
#[tokio::test]
async fn a_fan_out_mixing_locates_and_readouts_answers_all_with_one_baseline_per_target() {
    let compute = calibrated_compute();
    let state = r#"{"items":["x a y","x b y","x c y","x d y","x e y","x f y"],"notes":"n one m\nn two m\nn three m"}"#;
    let body = decide_body(
        state,
        r#""b":{"type":"locate","method":"vote","compression":"none","instructions":"which item names the letter b","within":"/items"},
           "again":{"type":"locate","method":"vote","compression":"none","instructions":"the item after a","within":"/items"},
           "note":{"type":"locate","method":"vote","compression":"none","instructions":"which note says two","within":"/notes"},
           "any":{"type":"noul","instructions":"is there a letter?"},
           "which":{"type":"choice","instructions":"which vowel?","criteria":{"a":null,"e":null}}"#,
    );
    let (status, response) = decide(&app(compute.clone()), &body).await;
    assert_eq!(status, 200, "{response}");
    let answers = &response["answers"];
    for id in ["b", "again", "note"] {
        assert_eq!(answers[id]["type"], "locate", "{id}: {response}");
    }
    assert_eq!(answers["any"]["type"], "noul", "{response}");
    assert_eq!(answers["which"]["type"], "choice", "{response}");
    let reads = attention_jobs(&compute);
    assert_eq!(reads.len(), 5, "three questions and two baselines: {reads:?}");
    let spans: std::collections::BTreeSet<(u32, u32)> =
        reads.iter().map(|(_, query)| (query.key_begin, query.key_count)).collect();
    assert_eq!(spans.len(), 2, "two targets, each read over its own span: {spans:?}");
    assert!(compute.decode_calls().is_empty(), "nothing generated");
}

/// A `locate` whose baseline the leaf could not read fails as its own
/// question, and says which prefill it was — never a vote read against
/// nothing.
#[tokio::test]
async fn a_locate_whose_baseline_was_not_read_is_a_failed_question() {
    let compute = calibrated_compute();
    // Request 0 is the question, asked first; request 1 its baseline.
    compute.refuse_attention(1);
    let body = decide_body(LOCATE_STATE, r#""q":{"type":"locate","method":"vote","compression":"none","instructions":"which item names b"}"#);
    let (status, response) = decide(&app(compute.clone()), &body).await;
    assert_eq!(status, 200, "{response}");
    let answer = &response["answers"]["q"];
    assert_eq!(answer["type"], "error", "{response}");
    assert_eq!(answer["code"], "attention_unread", "{response}");
    assert!(answer["message"].as_str().is_some_and(|m| m.starts_with("its content-free baseline")), "{response}");
}

/// Spec 18 user story 6: a segment's value is the caller's own — an element
/// that is an object comes back with its keys in the order they were
/// written, not sorted.
#[tokio::test]
async fn a_locates_value_keeps_the_callers_key_order() {
    let compute = calibrated_compute();
    let state = r#"[{"z":"x a y","a":1},{"z":"x b y","a":2},{"z":"x c y","a":3},{"z":"x d y","a":4}]"#;
    let body = decide_body(state, r#""q":{"type":"locate","method":"vote","compression":"none","instructions":"which record names b"}"#);
    let request = Request::builder()
        .method("POST")
        .uri("/v1/decide")
        .header("content-type", "application/json")
        .body(Body::from(body.into_bytes()))
        .unwrap();
    let response = app(compute).oneshot(request).await.unwrap();
    assert_eq!(response.status().as_u16(), 200);
    let text = String::from_utf8(to_bytes(response.into_body(), usize::MAX).await.unwrap().to_vec()).unwrap();
    let answer: JsonValue = serde_json::from_str(&text).unwrap();
    let segment = answer["answers"]["q"]["segment"].as_u64().expect("a segment") as usize;
    let written = [
        r#"{"z":"x a y","a":1}"#,
        r#"{"z":"x b y","a":2}"#,
        r#"{"z":"x c y","a":3}"#,
        r#"{"z":"x d y","a":4}"#,
    ];
    assert!(text.contains(&format!("\"value\":{}", written[segment])), "the value as written: {text}");
}

/// Spec 18: `ignis_decisions_total{type="locate"}` counts a served `locate`
/// once — its baseline is not a decision — and observes no answer mass.
#[tokio::test]
async fn a_served_locate_is_counted_once_and_observes_no_answer_mass() {
    let server = server(calibrated_compute()).with_metrics();
    let metrics = server.metrics_app().expect("--server-metrics is on");
    let body = decide_body(LOCATE_STATE, r#""q":{"type":"locate","method":"vote","compression":"none","instructions":"which item names b"}"#);
    let (status, response) = decide(&server.app(), &body).await;
    assert_eq!(status, 200, "{response}");
    let after = scrape(&metrics).await;
    assert_eq!(sample(&after, "ignis_decisions_total", "type=\"locate\""), "1");
    assert!(!after.contains("ignis_decision_answer_mass_count 1"), "{after}");
}

/// Spec 18: "sharing among `locate` questions over one state works from the
/// start" — whatever question the caller wrote first. A `locate`'s layout
/// (L1) keeps the state where a readout's (L0) does not, so a `locate`
/// behind a `noul` leads its own kind: it goes alone after the first
/// question, and the other `locate` and the baseline claim what it keeps.
#[tokio::test]
async fn a_locate_behind_a_readout_still_shares_its_state() {
    const ITEMS: usize = 80;
    let items: Vec<String> = (0..ITEMS).map(|i| format!("\"x w{i} y\"")).collect();
    let body = decide_body(
        &format!("[{}]", items.join(",")),
        r#""any":{"type":"noul","instructions":"is there a letter?"},
           "one":{"type":"locate","method":"vote","compression":"none","instructions":"which item names w7"},
           "two":{"type":"locate","method":"vote","compression":"none","instructions":"which item names w70"}"#,
    );
    let compute = calibrated_compute();
    let (status, response) = decide(&app(compute.clone()), &body).await;
    assert_eq!(status, 200, "{response}");
    let totals = prefilled(&compute);
    let mut located: Vec<u64> = attention_jobs(&compute).into_iter().map(|(request, _)| request).collect();
    located.sort_unstable();
    located.dedup();
    assert_eq!(located.len(), 3, "two locates and one baseline: {located:?}");
    let state_words = 2 * ITEMS as u32;
    assert!(totals[&located[0]] > state_words, "the first locate prefills the state: {totals:?}");
    for request in &located[1..] {
        assert!(
            totals[request] < state_words,
            "request {request} prefilled {} tokens — it did not claim the state the first locate kept: {totals:?}",
            totals[request]
        );
    }
}

/// A load whose template cannot say where its tokens sit — the placeholder
/// provider has no tokenizer to force the scaffold with — refuses a
/// `locate` before any prefill rather than guess its keys.
#[tokio::test]
async fn a_locate_on_a_template_with_no_tokenizer_is_refused() {
    let compute = calibrated_compute();
    let server = Server::new(Engine::new(Box::new(scheduler_over(compute.clone()))), Box::new(SimpleTemplateProvider));
    let body = decide_body(LOCATE_STATE, r#""q":{"type":"locate","method":"vote","compression":"none","instructions":"which item names b"}"#);
    let (status, response) = decide(&server.app(), &body).await;
    assert_eq!(status, 422, "{response}");
    assert_eq!(response["error"]["code"], "locate_unsupported", "{response}");
    assert!(compute.prefill_calls().is_empty());
}

/// Rows the leaf did not bring back whole — too few, or none from the
/// baseline — are the question's failure, never a segment.
#[test]
fn a_locate_whose_rows_are_not_whole_is_malformed() {
    use ignis_core::pointing::AttentionScores;
    let keys = vec![Some(0..2), Some(2..4)];
    let values = vec![ignis_server::decide::OrderedValue::String("a".into()); 2];
    let whole = AttentionScores { set_rows: Some(vec![0.0f32; 2 * 4].into()), ..AttentionScores::pointing(vec![0.0; 4]) };
    let short = AttentionScores { set_rows: Some(vec![0.0f32; 7].into()), ..AttentionScores::pointing(vec![0.0; 4]) };
    let none = AttentionScores::pointing(vec![0.0; 4]);
    for (what, asked, baseline) in [("short rows", &short, &whole), ("no baseline rows", &whole, &none)] {
        let answer = ignis_server::decide::locate_answer_for(ignis_core::locate::Kind::Log, &keys, &values, 2, asked, baseline);
        let answer = serde_json::to_value(&answer).expect("serializes");
        assert_eq!(answer["code"], "attention_malformed", "{what}: {answer}");
    }
    let answer = ignis_server::decide::locate_answer_for(ignis_core::locate::Kind::Log, &keys, &values, 2, &whole, &whole);
    assert_eq!(serde_json::to_value(&answer).expect("serializes")["type"], "locate");
}

// ── locate: the shortlist (GitHub #278, spec 22) ─────────────────────────
//
// The mock's heads peak a third of the way into every span and its readouts
// are deterministic noise, so these hold what the route does — which
// prefills it asks, in which order, over which texts, and the answer's shape
// and indices — not which line is right. Whether the heads and the `choice`
// find the line is the GPU acceptance's.

/// A log of `kinds` kinds of line, each `rows` times over with its own
/// values: `kinds` templates, each of `rows` level-2 rows.
fn log_lines(kinds: usize, rows: usize) -> Vec<String> {
    let verbs = ["started", "stopped", "ready", "failed", "retried", "evicted", "scaled", "pulled", "synced", "drained"];
    let mut lines = Vec::new();
    for r in 0..rows {
        for (k, verb) in verbs.iter().enumerate().take(kinds) {
            lines.push(format!("2026-09-28T10:{:02}:{:02}Z pod-{r}{k} {verb} node{k} zone{k}", r % 60, k));
        }
    }
    lines
}

/// `lines` as a JSON string state.
fn text_state(lines: &[String]) -> String {
    serde_json::to_string(&lines.join("\n")).unwrap()
}

/// Paragraphs with a title each, a blank line between them: sentences of
/// different lengths and words, which fold into no shared template.
fn prose_lines(paragraphs: usize) -> Vec<String> {
    const WORDS: [&str; 16] = [
        "river", "stone", "light", "garden", "winter", "music", "letter", "window", "harbour", "forest", "silver",
        "morning", "shadow", "voice", "paper", "market",
    ];
    let mut lines = Vec::new();
    for p in 0..paragraphs {
        if p > 0 {
            lines.push(String::new());
        }
        lines.push(format!("# {} {}", WORDS[p % 16], WORDS[(p * 7 + 3) % 16]));
        for s in 0..3 {
            let length = 3 + (p * 5 + s * 3) % 9;
            let words: Vec<&str> = (0..length).map(|w| WORDS[(p * 11 + s * 5 + w * 3 + w * w) % 16]).collect();
            lines.push(format!("{} thing{p}x{s}.", words.join(" ")));
        }
    }
    lines
}

/// An array of `n` records, their values words apart: the placeholder
/// template's tokens are words, so a record owns the words of its values.
fn records_state(n: usize) -> String {
    let records: Vec<String> = (0..n)
        .map(|i| format!(r#"{{"id":{i},"name":"worker number {i}","city":"lives in city {} today"}}"#, i % 7))
        .collect();
    format!("[{}]", records.join(","))
}

/// The readout jobs — a `choice`, a `noul` — with how many answer tokens
/// each named, in the order they were prefilled.
fn readout_jobs(compute: &MockCompute) -> Vec<(u64, usize)> {
    compute
        .prefill_calls()
        .into_iter()
        .flatten()
        .filter_map(|job| job.readout.as_ref().map(|answers| (job.request, answers.len())))
        .collect()
}

/// The segment a present answer names, checked against the state: an index
/// into the target as sent, its value that segment, its pick the first
/// pointer; or, under 0.5, nothing named and the ranking kept.
fn check_answer(answer: &JsonValue, segments: &[JsonValue]) {
    let ranking = answer["ranking"].as_array().expect("a ranking");
    assert!(!ranking.is_empty(), "{answer}");
    for rank in ranking {
        assert!((rank["segment"].as_u64().unwrap() as usize) < segments.len(), "{answer}");
    }
    match answer["found"].as_f64() {
        Some(found) if found < 0.5 => {
            assert_eq!(answer["segment"], JsonValue::Null, "{answer}");
            assert_eq!(answer["pointers"], json!([]), "{answer}");
        }
        _ => {
            let segment = answer["segment"].as_u64().expect("a segment") as usize;
            assert_eq!(answer["value"], segments[segment], "{answer}");
            assert_eq!(answer["pointers"][0]["segment"], segment, "{answer}");
            assert_eq!(answer["ranking"][0]["segment"], segment, "{answer}");
            assert_eq!(answer["confidence"], answer["ranking"][0]["share"], "{answer}");
        }
    }
}

fn lines_json(lines: &[String]) -> Vec<JsonValue> {
    lines.iter().map(|line| json!(line)).collect()
}

/// Spec 22 acceptance 3: a `locate` with no fields is a shortlist of the kind
/// `auto` tells — a log folded, prose and records read as they are — named in
/// its answer, with `found`, after zero decode rounds.
#[tokio::test]
async fn a_locate_with_no_fields_is_a_shortlist_of_the_kind_auto_tells() {
    let log = log_lines(3, 4);
    let prose = prose_lines(4);
    let records: JsonValue = serde_json::from_str(&records_state(6)).unwrap();
    let cases: Vec<(String, &str, &str, Vec<JsonValue>)> = vec![
        (text_state(&log), "log", "template_fold", lines_json(&log)),
        (text_state(&prose), "prose", "none", lines_json(&prose)),
        (records.to_string(), "records", "none", records.as_array().unwrap().clone()),
    ];
    for (state, kind, compression, segments) in cases {
        let compute = calibrated_compute();
        let body = decide_body(&state, r#""q":{"type":"locate","instructions":"which one failed on node1"}"#);
        let (status, response) = decide(&app(compute.clone()), &body).await;
        assert_eq!(status, 200, "{kind}: {response}");
        let answer = &response["answers"]["q"];
        assert_eq!(answer["type"], "locate", "{kind}: {response}");
        assert_eq!(answer["kind"], kind, "{response}");
        assert_eq!(answer["method"], "shortlist", "{response}");
        assert_eq!(answer["compression"], compression, "{response}");
        assert!(answer["found"].is_f64(), "a default route carries found: {response}");
        check_answer(answer, &segments);
        assert!(compute.decode_calls().is_empty(), "{kind}: nothing generated");
        assert_eq!(response["usage"]["output_tokens"], 0);
    }
}

/// Spec 22 § The wire: every combination the endpoint serves answers with
/// what produced it, and `found` rides exactly the three measured routes.
#[tokio::test]
async fn every_combination_answers_and_found_rides_the_measured_routes() {
    let log = text_state(&log_lines(3, 3));
    let prose = text_state(&prose_lines(3));
    let records = records_state(5);
    let cases = [
        (&log, r#""kind":"log""#, "log", "shortlist", "template_fold", true),
        (&log, r#""kind":"log","compression":"none""#, "log", "shortlist", "none", false),
        (&log, r#""method":"vote","compression":"none""#, "log", "vote", "none", false),
        (&prose, r#""kind":"prose""#, "prose", "shortlist", "none", true),
        (&prose, r#""method":"vote""#, "prose", "vote", "none", false),
        (&records, r#""kind":"records""#, "records", "shortlist", "none", true),
        (&records, r#""compression":"template_fold""#, "records", "shortlist", "template_fold", false),
        (&records, r#""method":"vote""#, "records", "vote", "none", false),
    ];
    for (state, fields, kind, method, compression, finds) in cases {
        let compute = calibrated_compute();
        let body = decide_body(state, &format!(r#""q":{{"type":"locate","instructions":"which one",{fields}}}"#));
        let (status, response) = decide(&app(compute.clone()), &body).await;
        assert_eq!(status, 200, "{fields}: {response}");
        let answer = &response["answers"]["q"];
        assert_eq!((answer["kind"].as_str(), answer["method"].as_str(), answer["compression"].as_str()),
            (Some(kind), Some(method), Some(compression)), "{fields}: {response}");
        assert_eq!(answer.get("found").is_some(), finds, "{fields}: {response}");
        // GitHub #1031: how much the last `choice` read rides every shortlist
        // route, and no vote.
        assert_eq!(answer.get("shortlist").is_some(), method == "shortlist", "{fields}: {response}");
        if !finds {
            assert!(answer["segment"].is_u64(), "a route without found always names a segment: {response}");
        }
        assert!(!answer["pointers"].as_array().unwrap().is_empty() || finds, "{fields}: {response}");
    }
}

/// Spec 22 § Refusals: every fault is a 422 before any prefill — unknown
/// values naming the accepted ones, a field on the wrong type, the
/// combinations that never apply, a kind the state contradicts both ways.
#[tokio::test]
async fn every_shortlist_refusal_comes_before_any_prefill() {
    let log = text_state(&log_lines(3, 3));
    let prose = text_state(&prose_lines(3));
    let records = records_state(4);
    let cases: Vec<(&str, String, &str)> = vec![
        ("unknown kind", decide_body(&log, r#""q":{"type":"locate","instructions":"b","kind":"csv"}"#), "kind_unknown"),
        ("unknown method", decide_body(&log, r#""q":{"type":"locate","instructions":"b","method":"copy"}"#), "method_unknown"),
        ("unknown compression", decide_body(&log, r#""q":{"type":"locate","instructions":"b","compression":"zip"}"#), "compression_unknown"),
        ("kind on a noul", decide_body(&log, r#""q":{"type":"noul","instructions":"b","kind":"log"}"#), "kind_unsupported"),
        ("compression on a choice", decide_body(&log, r#""q":{"type":"choice","instructions":"b","criteria":{"a":null},"compression":"none"}"#), "compression_unsupported"),
        ("shortlist on a point", decide_body(&log, r#""q":{"type":"point","instructions":"b","method":"shortlist"}"#), "method_unknown"),
        ("a fold under the vote", decide_body(&log, r#""q":{"type":"locate","instructions":"b","method":"vote","compression":"template_fold"}"#), "compression_unsupported"),
        ("a fold of named prose", decide_body(&prose, r#""q":{"type":"locate","instructions":"b","kind":"prose","compression":"template_fold"}"#), "compression_unsupported"),
        ("a fold of what auto reads as prose", decide_body(&prose, r#""q":{"type":"locate","instructions":"b","compression":"template_fold"}"#), "compression_unsupported"),
        ("records named on text", decide_body(&log, r#""q":{"type":"locate","instructions":"b","kind":"records"}"#), "kind_mismatch"),
        ("log named on records", decide_body(&records, r#""q":{"type":"locate","instructions":"b","kind":"log"}"#), "kind_mismatch"),
        ("prose named on records", decide_body(&records, r#""q":{"type":"locate","instructions":"b","kind":"prose"}"#), "kind_mismatch"),
        ("one line", decide_body(r#""just one line of text""#, r#""q":{"type":"locate","instructions":"b"}"#), "locate_too_few_segments"),
        ("an object", decide_body(r#"{"log":"a b\nc d"}"#, r#""q":{"type":"locate","instructions":"b"}"#), "locate_target_unsegmentable"),
    ];
    for (what, body, code) in cases {
        let compute = calibrated_compute();
        let (status, response) = decide(&app(compute.clone()), &body).await;
        assert_eq!(status, 422, "{what}: {response}");
        assert_eq!(response["error"]["code"], code, "{what}: {response}");
        assert!(compute.prefill_calls().is_empty(), "{what}: refused before any prefill");
    }
    // A load nobody calibrated refuses the shortlist too: it reads heads.
    let compute = Arc::new(MockCompute::new());
    let (status, response) = decide(&app(compute.clone()), &decide_body(&log, r#""q":{"type":"locate","instructions":"b"}"#)).await;
    assert_eq!((status, response["error"]["code"].as_str()), (422, Some("locate_uncalibrated")), "{response}");
}

/// Spec 22 § Windows: a text longer than one window is read window by
/// window — each its own prefill and its own baseline — and answered with an
/// index into the state as sent. Prose is cut at its paragraph breaks,
/// records at record boundaries.
#[tokio::test]
async fn a_target_longer_than_a_window_is_read_in_windows_and_answered_in_the_original() {
    let prose = prose_lines(12);
    let records: JsonValue = serde_json::from_str(&records_state(40)).unwrap();
    let cases: Vec<(String, Vec<JsonValue>, &str)> = vec![
        (text_state(&prose), lines_json(&prose), "prose"),
        (records.to_string(), records.as_array().unwrap().clone(), "records"),
    ];
    for (state, segments, kind) in cases {
        let compute = calibrated_compute();
        let server = server(compute.clone());
        let calibration = server.active().locate.expect("calibrated");
        // A window of 60 keys: the placeholder template's tokens are words.
        server.update_active(|model| {
            model.locate = Some(ignis_core::locate::LocateCalibration { window_keys: 60, ..calibration });
        });
        let body = decide_body(&state, r#""q":{"type":"locate","instructions":"which says thing3x1"}"#);
        let (status, response) = decide(&server.app(), &body).await;
        assert_eq!(status, 200, "{kind}: {response}");
        let answer = &response["answers"]["q"];
        assert_eq!(answer["kind"], kind, "{response}");
        check_answer(answer, &segments);
        let reads = attention_jobs(&compute);
        assert!(reads.len() >= 6, "{kind}: at least three windows, each with its baseline: {reads:?}");
        assert_eq!(reads.len() % 2, 0, "{kind}: a baseline per window: {reads:?}");
        for (_, query) in &reads {
            assert!(query.key_count <= 60, "{kind}: a window reads at most its keys: {query:?}");
        }
    }
}

/// GitHub #1031: a shortlist's answer says how much of its text the last
/// `choice` was given: its `candidates`, the `rows` they were kept from, and
/// the `segments` with content the text holds. Under a fold the rows are the
/// picked template's, and the other templates' lines are in `segments` alone.
#[tokio::test]
async fn a_shortlists_answer_says_how_many_rows_its_last_choice_was_given_and_of_how_many() {
    let blank = |lines: Vec<String>| [vec![String::new(), "   ".to_owned()], lines].concat();
    let repeats: Vec<String> = (0..12).map(|i| format!("2026-09-28T10:00:{i:02}Z heartbeat ok")).collect();
    for (what, state, fields, shortlist) in [
        // Seven templates of twenty rows, one picked, sixteen of its rows kept.
        ("a fold past sixteen rows", text_state(&log_lines(7, 20)), r#""kind":"log""#, [16, 20, 140]),
        // Every row of the picked template was given; two templates were not.
        ("a fold within sixteen rows", text_state(&blank(log_lines(3, 4))), r#""kind":"log""#, [4, 4, 12]),
        // One row stands for lines identical but for their time.
        ("a fold's repeats", text_state(&blank(repeats)), r#""kind":"log""#, [1, 1, 12]),
        ("a log read whole", text_state(&blank(log_lines(3, 10))), r#""kind":"log","compression":"none""#, [16, 30, 30]),
        ("records", records_state(20), r#""kind":"records""#, [16, 20, 20]),
        ("records within sixteen", records_state(6), r#""kind":"records""#, [6, 6, 6]),
        ("records folded", records_state(20), r#""compression":"template_fold""#, [16, 20, 20]),
        // Six paragraphs of a title and three sentences: a title is no answer.
        ("prose", text_state(&prose_lines(6)), r#""kind":"prose""#, [16, 18, 24]),
    ] {
        let compute = calibrated_compute();
        let body = decide_body(&state, &format!(r#""q":{{"type":"locate","instructions":"which one",{fields}}}"#));
        let (status, response) = decide(&app(compute.clone()), &body).await;
        assert_eq!(status, 200, "{what}: {response}");
        let [candidates, rows, segments] = shortlist;
        let wanted = json!({"candidates": candidates, "rows": rows, "segments": segments});
        assert_eq!(response["answers"]["q"]["shortlist"], wanted, "{what}: {response}");
    }
}

/// Spec 22 § The labelled `choice`: a fold's level 2 is read after its level
/// 1 is answered — the end heads over the templates, the `choice` among
/// five, the end heads over the chosen template's rows — and the last
/// request asks the plain `choice`, its "none" variant and the yes/no.
#[tokio::test]
async fn a_folds_level_two_is_read_after_its_level_one_and_the_last_request_asks_three() {
    // Seven templates of twenty rows: past five templates and sixteen rows.
    let log = log_lines(7, 20);
    let compute = calibrated_compute();
    let body = decide_body(&text_state(&log), r#""q":{"type":"locate","instructions":"which pod failed on node3"}"#);
    let (status, response) = decide(&app(compute.clone()), &body).await;
    assert_eq!(status, 200, "{response}");
    let answer = &response["answers"]["q"];
    assert_eq!((answer["kind"].as_str(), answer["compression"].as_str()), (Some("log"), Some("template_fold")));
    check_answer(answer, &lines_json(&log));

    // In prefill order: two readings (level 1), one `choice` of five, two
    // readings (level 2), then the last request: sixteen labels, sixteen and
    // "none", and a yes/no.
    let mut order: Vec<String> = Vec::new();
    for job in compute.prefill_calls().into_iter().flatten() {
        match (&job.attention, &job.readout) {
            (Some(_), _) => order.push("rows".to_owned()),
            (None, Some(answers)) => order.push(format!("readout{}", answers.len())),
            (None, None) => {}
        }
    }
    order.dedup_by(|a, b| a == b && a != "rows");
    assert_eq!(
        order,
        ["rows", "rows", "readout5", "rows", "rows", "readout16", "readout17", "readout2"],
        "{order:?}"
    );
}

/// Spec 22 § Not found: the last request of prose and of records asks the
/// plain `choice` and its "none" variant; a log read without a fold asks the
/// plain `choice` alone, and answers without `found`.
#[tokio::test]
async fn the_last_request_asks_what_its_route_measured() {
    let cases = [
        (text_state(&prose_lines(2)), r#""kind":"prose""#, vec![true, true, false]),
        (records_state(5), r#""kind":"records""#, vec![true, true, false]),
        (text_state(&log_lines(2, 2)), r#""kind":"log","compression":"none""#, vec![true, false, false]),
    ];
    for (state, fields, asked) in cases {
        let compute = calibrated_compute();
        let body = decide_body(&state, &format!(r#""q":{{"type":"locate","instructions":"which",{fields}}}"#));
        let (status, response) = decide(&app(compute.clone()), &body).await;
        assert_eq!(status, 200, "{response}");
        let readouts = readout_jobs(&compute);
        assert_eq!(readouts.len(), asked.iter().filter(|a| **a).count(), "{fields}: {readouts:?}");
        // The "none" variant names one answer more than the plain `choice`.
        if asked[1] {
            assert_eq!(readouts[1].1, readouts[0].1 + 1, "{fields}: {readouts:?}");
        }
    }
}

/// Spec 22 § Fan-out: the fold is computed once and a fold's level-1 baseline
/// read once for every question over the log; each question's own reading
/// claims the text the baseline kept.
#[tokio::test]
async fn questions_over_one_log_share_its_fold_and_its_level_one_baseline() {
    let log = log_lines(7, 3);
    let compute = calibrated_compute();
    let body = decide_body(
        &text_state(&log),
        r#""one":{"type":"locate","instructions":"which pod failed"},
           "two":{"type":"locate","instructions":"which pod was evicted"}"#,
    );
    let (status, response) = decide(&app(compute.clone()), &body).await;
    assert_eq!(status, 200, "{response}");
    let reads = attention_jobs(&compute);
    // Level 1: one baseline and two questions over the same span; no level 2 —
    // three rows per template.
    assert_eq!(reads.len(), 3, "{reads:?}");
    assert!(reads.iter().all(|(_, query)| query.key_count == reads[0].1.key_count), "{reads:?}");
    let totals = prefilled(&compute);
    let (first, rest) = (reads[0].0, &reads[1..]);
    for (request, _) in rest {
        assert!(totals[request] < totals[&first], "request {request} claimed the baseline's text: {totals:?}");
    }
}

/// Spec 22 § Fan-out: a request mixing kinds, methods and other primitives
/// over one state answers every question.
#[tokio::test]
async fn a_fan_out_of_kinds_methods_and_readouts_answers_every_question() {
    let state = format!(
        r#"{{"log":{},"people":{},"doc":{}}}"#,
        text_state(&log_lines(3, 3)),
        records_state(5),
        text_state(&prose_lines(3))
    );
    let body = decide_body(
        &state,
        r#""l":{"type":"locate","instructions":"which failed","within":"/log"},
           "v":{"type":"locate","instructions":"which failed","within":"/log","method":"vote"},
           "r":{"type":"locate","instructions":"who lives in city3","within":"/people"},
           "p":{"type":"locate","instructions":"what does paragraph 1 say","within":"/doc"},
           "any":{"type":"noul","instructions":"is anything failing?"},
           "which":{"type":"choice","instructions":"which part","criteria":{"log":null,"doc":null}}"#,
    );
    let compute = calibrated_compute();
    let (status, response) = decide(&app(compute.clone()), &body).await;
    assert_eq!(status, 200, "{response}");
    let answers = &response["answers"];
    for (id, kind, method) in [("l", "log", "shortlist"), ("v", "log", "vote"), ("r", "records", "shortlist"), ("p", "prose", "shortlist")] {
        assert_eq!(answers[id]["type"], "locate", "{id}: {response}");
        assert_eq!((answers[id]["kind"].as_str(), answers[id]["method"].as_str()), (Some(kind), Some(method)), "{id}: {response}");
    }
    assert_eq!(answers["any"]["type"], "noul", "{response}");
    assert_eq!(answers["which"]["type"], "choice", "{response}");
    assert!(compute.decode_calls().is_empty());
    // Every prefill is counted: the whole prompts, over what each claimed.
    let prefilled: u32 = prefilled(&compute).values().sum();
    assert!(response["usage"]["input_tokens"].as_u64().unwrap() >= u64::from(prefilled), "{response}");
}

/// Spec 22 user story 17: lines identical but for their time are one row,
/// and the row answers with the first of them.
#[tokio::test]
async fn lines_identical_but_for_their_time_answer_with_the_first() {
    let mut lines = vec![String::new(), "   ".to_owned()];
    lines.extend((0..12).map(|i| format!("2026-09-28T10:00:{i:02}Z heartbeat ok")));
    let compute = calibrated_compute();
    let body = decide_body(&text_state(&lines), r#""q":{"type":"locate","instructions":"the heartbeat","kind":"log"}"#);
    let (status, response) = decide(&app(compute.clone()), &body).await;
    assert_eq!(status, 200, "{response}");
    let answer = &response["answers"]["q"];
    assert_eq!(answer["ranking"], json!([{"segment": 2, "share": answer["ranking"][0]["share"]}]), "{response}");
    assert!(attention_jobs(&compute).is_empty(), "one template, one row: the heads read nothing");
}

/// Spec 22 § Observability: a shortlist is one decision of type `locate` —
/// its `choice`s and yes/no are steps, not decisions — and one series of
/// `ignis_locates_total` by its route and whether it found an answer.
#[tokio::test]
async fn a_shortlist_is_counted_once_as_a_locate_and_by_its_route() {
    let server = server(calibrated_compute()).with_metrics();
    let metrics = server.metrics_app().expect("--server-metrics is on");
    let before = scrape(&metrics).await;
    assert!(!before.contains("ignis_locates_total"), "absent until the first locate");
    let body = decide_body(&text_state(&log_lines(3, 3)), r#""q":{"type":"locate","instructions":"which failed"}"#);
    let (status, response) = decide(&server.app(), &body).await;
    assert_eq!(status, 200, "{response}");
    let after = scrape(&metrics).await;
    assert_eq!(sample(&after, "ignis_decisions_total", "type=\"locate\""), "1");
    assert_eq!(sample(&after, "ignis_decisions_total", "type=\"choice\""), "0", "the steps are no decisions");
    assert_eq!(sample(&after, "ignis_decisions_total", "type=\"noul\""), "0", "the steps are no decisions");
    let found = match response["answers"]["q"]["found"].as_f64() {
        Some(found) if found >= 0.5 => "true",
        _ => "false",
    };
    assert_eq!(
        sample(&after, "ignis_locates_total", &format!(r#"kind="log",method="shortlist",compression="template_fold",found="{found}""#)),
        "1",
        "{after}"
    );
}

/// Spec 22 § Not found, over the mock: an answer whose `found` is below 0.5
/// names no segment, no value, no confidence and no pointer, and keeps its
/// ranking. The mock's readouts are deterministic noise, so a fixed fan-out
/// of questions holds some answered and some not found; every one is checked.
#[tokio::test]
async fn a_not_found_answer_names_nothing_and_keeps_its_ranking() {
    let compute = calibrated_compute();
    let questions: Vec<String> = (0..12)
        .map(|n| format!(r#""q{n}":{{"type":"locate","instructions":"which line number {n} failed","kind":"prose"}}"#))
        .collect();
    let body = decide_body(&text_state(&prose_lines(3)), &questions.join(","));
    let (status, response) = decide(&app(compute), &body).await;
    assert_eq!(status, 200, "{response}");
    let answers: Vec<&JsonValue> = (0..12).map(|n| &response["answers"][format!("q{n}")]).collect();
    let missing: Vec<&&JsonValue> = answers.iter().filter(|a| a["found"].as_f64().is_some_and(|f| f < 0.5)).collect();
    assert!(!missing.is_empty(), "the fixed fan-out holds a not-found answer: {response}");
    for answer in missing {
        assert_eq!(answer["segment"], JsonValue::Null, "{answer}");
        assert_eq!(answer["value"], JsonValue::Null, "{answer}");
        assert_eq!(answer["confidence"], JsonValue::Null, "{answer}");
        assert_eq!(answer["pointers"], json!([]), "{answer}");
        assert!(!answer["ranking"].as_array().unwrap().is_empty(), "the ranking is kept: {answer}");
    }
}

// ── the deadline (ADR 0058) ──────────────────────────────────────────────

/// The mock, its every prefill taking a tenth of a second.
struct SlowPrefill(MockCompute);

impl ignis_core::Compute for SlowPrefill {
    fn prefill_step(
        &self,
        jobs: &[ignis_core::PrefillJob],
    ) -> Result<Vec<ignis_core::PrefillOutcome>, ignis_core::ComputeError> {
        // Time passing is the point here, not a synchronization.
        std::thread::sleep(std::time::Duration::from_millis(100));
        self.0.prefill_step(jobs)
    }

    fn decode_step(
        &self,
        jobs: &[ignis_core::DecodeJob],
    ) -> Result<Vec<ignis_core::DecodeOutcome>, ignis_core::ComputeError> {
        self.0.decode_step(jobs)
    }
}

/// `server.request_timeout` at 0 is no deadline for a decision's questions:
/// one whose prefill outlasts any zero-length deadline is answered, never
/// `not_completed`. A question past a real deadline is an error whatever
/// `server.timeout_reply` says (`cancel_log.rs`): a decision has no partial
/// answer.
#[tokio::test]
async fn a_zero_request_timeout_leaves_a_question_to_its_answer() {
    let app = server_over(Arc::new(SlowPrefill(MockCompute::new())))
        .with_request_timeout(std::time::Duration::ZERO)
        .app();
    let (status, body) = decide(&app, JEV_NOUL).await;
    assert_eq!(status, 200, "{body}");
    assert!(body["answers"]["is_urgent"]["noul"].is_number(), "{body}");
}

const NUMBER_QUESTION: &str = r#"{"state":"The queue is backing up.",
    "questions":{"depth":{"type":"number","instructions":"How many items are waiting?"}}}"#;

/// The mock, its first prefill held until a test opens it.
struct HeldPrefill {
    inner: MockCompute,
    /// `(entered, open)`.
    gate: Arc<(std::sync::Mutex<(bool, bool)>, std::sync::Condvar)>,
}

impl ignis_core::Compute for HeldPrefill {
    fn prefill_step(
        &self,
        jobs: &[ignis_core::PrefillJob],
    ) -> Result<Vec<ignis_core::PrefillOutcome>, ignis_core::ComputeError> {
        let (state, changed) = &*self.gate;
        let mut state = state.lock().unwrap();
        state.0 = true;
        changed.notify_all();
        while !state.1 {
            state = changed.wait(state).unwrap();
        }
        drop(state);
        self.inner.prefill_step(jobs)
    }

    fn decode_step(
        &self,
        jobs: &[ignis_core::DecodeJob],
    ) -> Result<Vec<ignis_core::DecodeOutcome>, ignis_core::ComputeError> {
        self.inner.decode_step(jobs)
    }
}

/// A question the engine let go of -- its stream closed without a finish --
/// is `engine_gave_up`, not `not_completed`: the engine did not run out of
/// time, it dropped the request (ADR 0058).
async fn check_a_dropped_question_says_the_engine_gave_up(body: &str, name: &str) {
    let gate = Arc::new((std::sync::Mutex::new((false, false)), std::sync::Condvar::new()));
    let server = server_over(Arc::new(HeldPrefill { inner: MockCompute::new(), gate: gate.clone() }))
        .with_request_timeout(std::time::Duration::from_secs(600));
    let app = server.app();
    let body = body.to_owned();
    let reply = tokio::spawn(async move { decide(&app, &body).await });
    let waiting = gate.clone();
    tokio::task::spawn_blocking(move || {
        let (state, changed) = &*waiting;
        let mut state = state.lock().unwrap();
        while !state.0 {
            state = changed.wait(state).unwrap();
        }
    })
    .await
    .unwrap();
    // The scheduler releases a cancelled request without a `Done`.
    server.active().text_engine().cancel(0);
    gate.0.lock().unwrap().1 = true;
    gate.1.notify_all();
    let (status, body) = reply.await.unwrap();
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["answers"][name]["code"], "engine_gave_up", "{body}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_readout_its_engine_dropped_says_the_engine_gave_up() {
    check_a_dropped_question_says_the_engine_gave_up(JEV_NOUL, "is_urgent").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_constrained_run_its_engine_dropped_says_the_engine_gave_up() {
    check_a_dropped_question_says_the_engine_gave_up(NUMBER_QUESTION, "depth").await;
}

/// A question its deadline cut is still `not_completed`, on both sites.
async fn check_a_question_past_its_deadline_is_not_completed(body: &str, name: &str) {
    let app = server_over(Arc::new(SlowPrefill(MockCompute::new())))
        .with_request_timeout(std::time::Duration::from_millis(10))
        .app();
    let (status, body) = decide(&app, body).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["answers"][name]["code"], "not_completed", "{body}");
}

#[tokio::test]
async fn a_readout_past_its_deadline_is_not_completed() {
    check_a_question_past_its_deadline_is_not_completed(JEV_NOUL, "is_urgent").await;
}

#[tokio::test]
async fn a_constrained_run_past_its_deadline_is_not_completed() {
    check_a_question_past_its_deadline_is_not_completed(NUMBER_QUESTION, "depth").await;
}

// ── the temperature a model's decisions are read at (GitHub #1004) ───────

/// [`decide`]'s body as the server wrote it, byte for byte: "the same to the
/// last digit" is a claim about the text, and a number parsed back into an
/// `f64` could hide a last digit that moved.
async fn decide_text(app: &axum::Router, body: &str) -> (u16, String) {
    let request = Request::builder()
        .method("POST")
        .uri("/v1/decide")
        .header("content-type", "application/json")
        .body(Body::from(body.to_owned().into_bytes()))
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status().as_u16();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

/// One question of each kind a temperature reaches: three read from the
/// logits, one drawn under a constraint. One request each, in this order,
/// on a fresh server: the mock's logits and draws are a function of the
/// request's id, so two fresh servers asked the same sequence read the same
/// model.
const TEMPERED: [(&str, &str); 4] = [
    ("is_urgent", JEV_NOUL),
    ("department", JEV_CHOICE),
    ("frustration", JEV_SCORE),
    ("depth", NUMBER_QUESTION),
];

/// The answers as text, one per [`TEMPERED`] question, in its order.
async fn tempered_answers(app: &axum::Router) -> Vec<String> {
    let mut answers = Vec::new();
    for (_, body) in TEMPERED {
        let (status, text) = decide_text(app, body).await;
        assert_eq!(status, 200, "{text}");
        answers.push(text);
    }
    answers
}

/// What the four answered on this mock before the decision temperature
/// existed, as the server wrote them: captured on main 76305c733's
/// `/v1/decide` and core.
/// Asked of a server whose `decide.undetermined` is `off`, the decision they
/// were captured on, since `hidden` became the default (GitHub #1000).
const BEFORE_THE_TEMPERATURE: [&str; 4] = [
    r#"{"model":"test-model","answers":{"is_urgent":{"type":"noul","noul":0.0027953460942582533}},"usage":{"input_tokens":40,"output_tokens":0}}"#,
    r#"{"model":"test-model","answers":{"department":{"type":"choice","choice":"technical","probabilities":{"billing":0.10617000343048474,"sales":0.0048794945175269005,"technical":0.8889505020519883},"confidence":0.8889505020519883}},"usage":{"input_tokens":45,"output_tokens":0}}"#,
    r#"{"model":"test-model","answers":{"frustration":{"type":"score","score":0.319335576239893,"legend":{"0":"Calm","1":"Frustrated","2":"Very angry"},"probabilities":{"0":0.6886750548447129,"1":0.303314314070681,"2":0.008010631084605998},"confidence":0.5169041211553959}},"usage":{"input_tokens":39,"output_tokens":0}}"#,
    r#"{"model":"test-model","answers":{"depth":{"type":"number","number":331,"uncertainty":50.11900186538696,"digits":[{"digit":3,"probability":0.5429999828338623},{"digit":3,"probability":0.6029999852180481},{"digit":1,"probability":0.5509999990463257}]}},"usage":{"input_tokens":58,"output_tokens":3}}"#,
];

#[tokio::test]
async fn at_temperature_1_a_decision_answers_to_the_last_digit_what_it_answered_before_the_field_existed() {
    let unset = tempered_answers(&server_off(Arc::new(MockCompute::new())).app()).await;
    assert_eq!(unset, BEFORE_THE_TEMPERATURE, "the default:\n{}", unset.join("\n"));
    let named = tempered_answers(&server_off(Arc::new(MockCompute::new())).with_decision_temperature(1.0).app()).await;
    assert_eq!(named, BEFORE_THE_TEMPERATURE, "1 named:\n{}", named.join("\n"));
}

/// The answers of [`TEMPERED`] on a fresh server read at `temperature`.
async fn answered_at(temperature: f64) -> Vec<JsonValue> {
    let app = server_off(Arc::new(MockCompute::new())).with_decision_temperature(temperature).app();
    let mut answers = Vec::new();
    for (id, text) in TEMPERED.iter().zip(tempered_answers(&app).await) {
        let body: JsonValue = serde_json::from_str(&text).unwrap();
        answers.push(body["answers"][id.0].clone());
    }
    answers
}

/// `probabilities` read at `temperature` from the same answer's at 1: the
/// definition of a temperature, a logit divided by it, is a share raised to
/// its inverse and renormalized.
fn tempered(at_1: &JsonValue, temperature: f64) -> std::collections::BTreeMap<String, f64> {
    let shares = at_1.as_object().expect("a map");
    let raised: std::collections::BTreeMap<String, f64> =
        shares.iter().map(|(name, p)| (name.clone(), p.as_f64().unwrap().powf(1.0 / temperature))).collect();
    let total: f64 = raised.values().sum();
    raised.into_iter().map(|(name, p)| (name, p / total)).collect()
}

fn shares(probabilities: &JsonValue) -> std::collections::BTreeMap<String, f64> {
    probabilities.as_object().expect("a map").iter().map(|(name, p)| (name.clone(), p.as_f64().unwrap())).collect()
}

fn close(left: &std::collections::BTreeMap<String, f64>, right: &std::collections::BTreeMap<String, f64>) -> bool {
    left.len() == right.len() && left.iter().all(|(name, p)| (p - right[name]).abs() < 1e-9)
}

#[tokio::test]
async fn away_from_1_the_shares_the_confidence_and_a_numbers_uncertainty_move_and_a_choices_winner_does_not() {
    let at_1 = answered_at(1.0).await;
    for temperature in [2.0, 0.5] {
        let at = answered_at(temperature).await;
        let softer = temperature > 1.0;
        // A noul's probability of yes moves toward one half above 1 and away
        // from it below.
        let (yes_1, yes) = (at_1[0]["noul"].as_f64().unwrap(), at[0]["noul"].as_f64().unwrap());
        let expected = yes_1.powf(1.0 / temperature) / (yes_1.powf(1.0 / temperature) + (1.0 - yes_1).powf(1.0 / temperature));
        assert!((yes - expected).abs() < 1e-9, "at {temperature}: noul {yes}, {expected} from {yes_1} at 1");
        assert_eq!((yes - 0.5).abs() < (yes_1 - 0.5).abs(), softer, "at {temperature}: {yes} against {yes_1}");
        // A choice: the same winner, every share the logits divided, the
        // confidence its winner's share.
        assert_eq!(at[1]["choice"], at_1[1]["choice"], "the winner never moves: {} against {}", at[1], at_1[1]);
        let choice = shares(&at[1]["probabilities"]);
        assert!(close(&choice, &tempered(&at_1[1]["probabilities"], temperature)), "at {temperature}: {choice:?} from {}", at_1[1]);
        let winner = at[1]["choice"].as_str().unwrap();
        assert_eq!(at[1]["confidence"].as_f64().unwrap(), choice[winner], "{}", at[1]);
        assert_eq!(at[1]["confidence"].as_f64().unwrap() < at_1[1]["confidence"].as_f64().unwrap(), softer, "{} against {}", at[1], at_1[1]);
        // A score: its shares as a choice's, and its value and confidence
        // read from them.
        let levels = shares(&at[2]["probabilities"]);
        assert!(close(&levels, &tempered(&at_1[2]["probabilities"], temperature)), "at {temperature}: {levels:?} from {}", at_1[2]);
        let level: f64 = levels.iter().map(|(name, p)| name.parse::<f64>().unwrap() * p).sum();
        assert!((at[2]["score"].as_f64().unwrap() - level).abs() < 1e-9, "{}", at[2]);
        assert_ne!(at[2]["score"], at_1[2]["score"], "at {temperature}");
        assert_eq!(at[2]["confidence"].as_f64().unwrap() < at_1[2]["confidence"].as_f64().unwrap(), softer, "{} against {}", at[2], at_1[2]);
        // A number: the same digits drawn, each one's share of its step's
        // set lower above 1 and higher below, and the uncertainty with them.
        assert_eq!(at[3]["number"], at_1[3]["number"], "the value never moves: {} against {}", at[3], at_1[3]);
        let digits = at[3]["digits"].as_array().unwrap();
        for (digit, digit_1) in digits.iter().zip(at_1[3]["digits"].as_array().unwrap()) {
            assert_eq!(digit["digit"], digit_1["digit"]);
            let (p, p_1) = (digit["probability"].as_f64().unwrap(), digit_1["probability"].as_f64().unwrap());
            assert_eq!(p < p_1, softer, "at {temperature}: a digit at {p} against {p_1}");
        }
        assert_eq!(
            at[3]["uncertainty"].as_f64().unwrap() > at_1[3]["uncertainty"].as_f64().unwrap(),
            softer,
            "{} against {}",
            at[3],
            at_1[3]
        );
    }
}

/// A `locate` is read at 1 whatever the load's temperature: its `found`
/// and its pointers keep the thresholds they were measured at.
#[tokio::test]
async fn a_locate_reads_its_candidates_at_1_whatever_the_temperature() {
    let locate = decide_body(&text_state(&prose_lines(4)), r#""q":{"type":"locate","instructions":"which one failed on node1"}"#);
    let mut answers = Vec::new();
    for temperature in [1.0, 2.0] {
        let app = server(calibrated_compute()).with_decision_temperature(temperature).app();
        let (status, text) = decide_text(&app, &locate).await;
        assert_eq!(status, 200, "{text}");
        assert!(text.contains(r#""type":"locate""#) && text.contains(r#""found":"#), "a shortlist's answer: {text}");
        answers.push(text);
    }
    assert_eq!(answers[0], answers[1], "the ranking and found at 2 are those at 1");
}

/// GitHub #1004 with #998: the undetermined option's share is read at the
/// temperature with the declared options', one distribution over all of
/// them; the share moves and a `choice`'s winner does not. A noul's no is
/// what its yes and the share leave.
#[tokio::test]
async fn the_undetermined_share_is_read_at_the_temperature_with_the_declared_options() {
    const HIDDEN: [(&str, &str); 2] = [
        (
            "team",
            r#"{"state":"Help! My payouts have been failing for 3 days.","undetermined":"hidden","questions":{"team":{"type":"choice","instructions":"Which team?","criteria":{"billing":"Payments","technical":"Bugs","sales":"Pricing"}}}}"#,
        ),
        (
            "urgent",
            r#"{"state":"Help! My payouts have been failing for 3 days.","undetermined":"hidden","questions":{"urgent":{"type":"noul","instructions":"Is it urgent?"}}}"#,
        ),
    ];
    let whole = |answer: &JsonValue| -> JsonValue {
        let share = answer["undetermined"].as_f64().expect("a share");
        let mut whole = match answer["probabilities"].as_object() {
            Some(probabilities) => probabilities.clone(),
            None => {
                let yes = answer["noul"].as_f64().expect("a noul");
                serde_json::Map::from_iter([("true".to_owned(), json!(yes)), ("false".to_owned(), json!(1.0 - yes - share))])
            }
        };
        whole.insert("undetermined".to_owned(), json!(share));
        JsonValue::Object(whole)
    };
    let mut answers = Vec::new();
    for temperature in [1.0, 2.0] {
        let app = server(Arc::new(MockCompute::new())).with_decision_temperature(temperature).app();
        let mut read = Vec::new();
        for (id, body) in HIDDEN {
            let (status, response) = decide(&app, body).await;
            assert_eq!(status, 200, "{response}");
            read.push(response["answers"][id].clone());
        }
        answers.push(read);
    }
    for (at_1, at_2) in answers[0].iter().zip(&answers[1]) {
        let expected = tempered(&whole(at_1), 2.0);
        let got = shares(&whole(at_2));
        assert!(
            got.iter().all(|(name, p)| (p - expected[name]).abs() < 1e-9),
            "every share, the undetermined one with them, read at 2: {got:?} from {at_1}"
        );
        assert_ne!(at_2["undetermined"], at_1["undetermined"], "the share moved: {at_2} against {at_1}");
        assert_eq!(at_2.get("choice"), at_1.get("choice"), "the winner did not: {at_2} against {at_1}");
    }
}

// ── the undetermined option (GitHub #998) ────────────────────────────────

/// A `noul`, a three-option `choice` and a three-level `score` over `state`,
/// `request` written at the request's level and `field` inside each question.
fn three_readouts(state: &str, request: &str, field: &str) -> String {
    format!(
        r#"{{"state":{state}{request},"questions":{{
          "urgent":{{"type":"noul","instructions":"Is it urgent?"{field}}},
          "team":{{"type":"choice","instructions":"Which team?","criteria":{{"billing":"Payments","technical":"Bugs","sales":"Pricing"}}{field}}},
          "anger":{{"type":"score","instructions":"How angry?","criteria":["Calm","Frustrated","Very angry"]{field}}}}}}}"#
    )
}

/// GitHub #998: a request under `hidden` puts one more answer token to each
/// readout, over a text and over an image, and each answer carries the
/// undetermined option's share beside the declared options' shares of the
/// whole, which sum to less than 1; the `choice` still names a declared
/// option. GitHub #1000: with the field unset the server's default, `hidden`
/// when nothing configures it, does the same. Under `off` the readouts name
/// the declared options' tokens alone and the answers carry no
/// `undetermined`.
#[tokio::test]
async fn a_readout_under_hidden_reads_one_more_answer_token_and_answers_shares_of_the_whole() {
    use support::media::{data_uri, png};
    let image = format!(r#"[{{"type":"image_url","image_url":{{"url":"{}"}}}}]"#, data_uri(&png(64, 64)));
    for state in [r#""Help! My payouts have been failing for 3 days.""#.to_owned(), image] {
        for (request, carried) in [(r#","undetermined":"hidden""#, true), (r#","undetermined":"off""#, false), ("", true)] {
            let compute = Arc::new(MockCompute::new());
            let app = seeing_server(compute.clone()).app();
            let (status, body) = decide(&app, &three_readouts(&state, request, "")).await;
            assert_eq!(status, 200, "{request}: {body}");
            let mut widths: Vec<usize> = readout_jobs(&compute).into_iter().map(|(_, width)| width).collect();
            widths.sort();
            let expected = match carried {
                true => [3, 4, 4],
                false => [2, 3, 3],
            };
            assert_eq!(widths, expected, "{request}: the answer tokens each readout named");
            assert_eq!(body["usage"]["output_tokens"], 0, "{body}");
            for id in ["urgent", "team", "anger"] {
                let answer = &body["answers"][id];
                let Some(undetermined) = answer.get("undetermined") else {
                    assert!(!carried, "{request}: {id} carries its share: {answer}");
                    continue;
                };
                assert!(carried, "{request}: {id} carries no share under off: {answer}");
                let share = undetermined.as_f64().expect("a number");
                assert!(share > 0.0 && share < 1.0, "{answer}");
                if id == "urgent" {
                    assert!(answer["noul"].as_f64().unwrap() + share < 1.0, "{answer}");
                    continue;
                }
                let probabilities = answer["probabilities"].as_object().expect("a map");
                let sum: f64 = probabilities.values().map(|p| p.as_f64().unwrap()).sum();
                assert!((sum + share - 1.0).abs() < 1e-9 && sum < 1.0, "shares of the whole: {answer}");
                if id == "team" {
                    assert!(probabilities.contains_key(answer["choice"].as_str().expect("a declared option")), "{answer}");
                }
            }
        }
    }
}

/// GitHub #998: the server's `decide.undetermined` is what a request that
/// says nothing is answered under; the request's `undetermined` wins over
/// it, and a question's over the request's.
#[tokio::test]
async fn the_servers_default_reaches_a_request_that_says_nothing_and_the_request_and_the_question_win_over_it() {
    let hidden = ignis_server::config::schema::DecideGroup {
        undetermined: ignis_server::decide::Undetermined::Hidden,
        ..Default::default()
    };
    let state = r#""Help! My payouts have been failing for 3 days.""#;
    for (request, field, carried) in [
        ("", "", true),
        (r#","undetermined":"off""#, "", false),
        (r#","undetermined":"off""#, r#","undetermined":"answer""#, true),
    ] {
        let compute = Arc::new(MockCompute::new());
        let app = server(compute.clone()).with_decide(hidden.clone()).app();
        let (status, body) = decide(&app, &three_readouts(state, request, field)).await;
        assert_eq!(status, 200, "{body}");
        for id in ["urgent", "team", "anger"] {
            assert_eq!(body["answers"][id].get("undetermined").is_some(), carried, "{request} {field}: {body}");
        }
    }
}

/// GitHub #1000: a start that says nothing of `decide.undetermined` answers
/// a request that says nothing under `hidden`; one that names `off` answers
/// it as the decision was served before the option existed, and one that
/// names `answer` with the option offered.
#[tokio::test]
async fn the_configuration_turns_the_hidden_default_off_or_to_answer() {
    use ignis_server::config::{resolve, ConfigOutcome};
    let state = r#""Help! My payouts have been failing for 3 days.""#;
    for (flags, default, carried) in [
        (&[][..], "hidden", true),
        (&["--decide-undetermined", "off"][..], "off", false),
        (&["--decide-undetermined", "answer"][..], "answer", true),
    ] {
        let args: Vec<String> = flags.iter().map(|flag| flag.to_string()).collect();
        let Ok(ConfigOutcome::Config(config)) = resolve(&args, |_| None) else { panic!("{args:?} is a start") };
        let group = ignis_server::Live::of(&config).decide;
        assert_eq!(group.undetermined.as_str(), default, "{args:?}");
        let compute = Arc::new(MockCompute::new());
        let app = server(compute.clone()).with_decide(group).app();
        let (status, body) = decide(&app, &three_readouts(state, "", "")).await;
        assert_eq!(status, 200, "{args:?}: {body}");
        let mut widths: Vec<usize> = readout_jobs(&compute).into_iter().map(|(_, width)| width).collect();
        widths.sort();
        assert_eq!(widths, if carried { [3, 4, 4] } else { [2, 3, 3] }, "{args:?}: the answer tokens each readout named");
        for id in ["urgent", "team", "anger"] {
            assert_eq!(body["answers"][id].get("undetermined").is_some(), carried, "{args:?}: {body}");
        }
    }
}

/// GitHub #998: an unknown `undetermined` and the field on a `locate` refuse
/// the whole request by name, before any prefill; GitHub #1001: so does
/// `hidden` asked of a `point` the heads answer.
#[tokio::test]
async fn an_unknown_undetermined_or_one_a_question_cannot_honour_is_refused_before_any_prefill() {
    for (what, body, code) in [
        ("unknown on the request", three_readouts(r#""s""#, r#","undetermined":"sometimes""#, ""), "undetermined_unknown"),
        ("unknown on a question", three_readouts(r#""s""#, "", r#","undetermined":"HIDDEN""#), "undetermined_unknown"),
        ("on a locate", decide_body(LOCATE_STATE, r#""q":{"type":"locate","instructions":"which item names b","undetermined":"hidden"}"#), "undetermined_unsupported"),
        ("hidden on a point the heads answer", decide_body(r#""s""#, r#""p":{"type":"point","instructions":"The button","undetermined":"hidden"}"#), "undetermined_unsupported"),
    ] {
        let compute = calibrated_compute();
        let (status, response) = decide(&app(compute.clone()), &body).await;
        assert_eq!(status, 422, "{what}: {response}");
        assert_eq!(response["error"]["code"], code, "{what}: {response}");
        assert!(compute.prefill_calls().is_empty(), "{what}: refused before any prefill");
    }
}

// ── "no value" on a constrained decode (GitHub #1001) ────────────────────

/// A `number`, a `scalar`, and a `point` and a `box` asked of the chain, over
/// an image, `request` written at the request's level.
fn four_constrained(request: &str) -> String {
    use support::media::{data_uri, png};
    format!(
        r#"{{"state":[{{"type":"image_url","image_url":{{"url":"{}"}}}}]{request},"questions":{{
          "n":{{"type":"number","instructions":"How many apples?","digits":2}},
          "v":{{"type":"scalar","instructions":"How heavy, in kilograms?"}},
          "p":{{"type":"point","instructions":"The red triangle","method":"chain"}},
          "b":{{"type":"box","instructions":"The red triangle","method":"chain"}}}}}}"#,
        data_uri(&png(64, 64))
    )
}

/// The prefill jobs that drew a constrained decode's first step: each one's
/// measured token and its set.
fn first_steps(compute: &MockCompute) -> Vec<(Option<TokenId>, Vec<TokenId>)> {
    compute
        .prefill_calls()
        .into_iter()
        .flatten()
        .filter_map(|job| job.permitted.as_deref().map(|set| (job.params.measured, set.to_vec())))
        .collect()
}

/// GitHub #1001: under `hidden` each constrained decode's prefill measures
/// "null" beside its first step, which may not draw it: every answer has its
/// value, drawn from the digits as under `off`, and "no value"'s share as
/// `undetermined`.
#[tokio::test]
async fn under_hidden_a_constrained_decode_answers_its_value_beside_no_values_share() {
    let compute = Arc::new(MockCompute::new().with_measured_share(0.75));
    let (status, body) = decide(&seeing_server(compute.clone()).app(), &four_constrained(r#","undetermined":"hidden""#)).await;
    assert_eq!(status, 200, "{body}");
    let steps = first_steps(&compute);
    assert_eq!(steps.len(), 4, "{steps:?}");
    for (measured, set) in &steps {
        assert_eq!(*measured, Some(NULL), "the prefill measures null: {steps:?}");
        assert!(!set.contains(&NULL), "and may not draw it: {steps:?}");
    }
    let answers = &body["answers"];
    assert!(answers["n"]["number"].is_u64(), "{body}");
    assert!(answers["p"]["pixels"]["x"].is_i64() && answers["b"]["pixels"]["y1"].is_i64(), "{body}");
    for id in ["n", "p", "b"] {
        assert_eq!(answers[id]["undetermined"], 0.75, "{id}: {body}");
    }
    // The mock's scalar run may spell no number (`decide_wire.rs` reads one
    // by hand); one that does carries the share too.
    match answers["v"]["type"].as_str() {
        Some("scalar") => assert_eq!(answers["v"]["undetermined"], 0.75, "{body}"),
        _ => assert!(matches!(answers["v"]["code"].as_str(), Some("malformed_scalar" | "too_many_digits")), "{body}"),
    }
}

/// GitHub #1001: under `answer` "null" is in each first step's set: where it
/// holds the most it is drawn, the decode ends at its prefill with no round,
/// one token generated, and the answer has no value. Where it holds less, the
/// run is today's and the answer carries its share.
#[tokio::test]
async fn under_answer_a_constrained_decode_that_draws_no_value_ends_there_with_no_value() {
    let compute = Arc::new(MockCompute::new().with_measured_share(0.75));
    let (status, body) = decide(&seeing_server(compute.clone()).app(), &four_constrained(r#","undetermined":"answer""#)).await;
    assert_eq!(status, 200, "{body}");
    assert!(first_steps(&compute).iter().all(|(measured, set)| *measured == Some(NULL) && set.contains(&NULL)));
    assert!(compute.decode_calls().is_empty(), "every run ended at its prefill: {:?}", compute.decode_calls());
    assert_eq!(body["usage"]["output_tokens"], 4, "one token a question: {body}");
    let answers = &body["answers"];
    assert_eq!(answers["n"], json!({"type": "number", "number": null, "undetermined": 0.75}), "{body}");
    assert_eq!(answers["v"], json!({"type": "scalar", "value": null, "undetermined": 0.75}), "{body}");
    assert_eq!(answers["p"], json!({"type": "point", "method": "chain", "pixels": null, "undetermined": 0.75}), "{body}");
    assert_eq!(answers["b"], json!({"type": "box", "method": "chain", "pixels": null, "undetermined": 0.75}), "{body}");

    let compute = Arc::new(MockCompute::new().with_measured_share(0.25));
    let (status, body) = decide(&seeing_server(compute.clone()).app(), &four_constrained(r#","undetermined":"answer""#)).await;
    assert_eq!(status, 200, "{body}");
    let number = &body["answers"]["n"];
    assert!(number["number"].is_u64() && number["undetermined"] == 0.25, "{body}");
    let first = number["digits"][0]["probability"].as_f64().expect("a digit");
    assert!(first > 0.0 && first <= 1.0, "a share of the digits alone: {body}");
    assert_eq!(body["usage"]["output_tokens"].as_u64().map(|tokens| tokens > 4), Some(true), "whole runs: {body}");
}

/// What a constrained decode answered, its shares taken out: every
/// `undetermined`, `uncertainty` and digit `probability`, at any depth.
fn answered(answer: &JsonValue) -> JsonValue {
    match answer {
        JsonValue::Object(fields) => JsonValue::Object(
            fields
                .iter()
                .filter(|(name, _)| !matches!(name.as_str(), "undetermined" | "uncertainty" | "probability"))
                .map(|(name, value)| (name.clone(), answered(value)))
                .collect(),
        ),
        JsonValue::Array(items) => JsonValue::Array(items.iter().map(answered).collect()),
        other => other.clone(),
    }
}

/// GitHub #1004 with #1001: a decision temperature moves what a constrained
/// decode reports and never what it answers. "No value"'s share one f32 step
/// above one half and one below, the edge where the mock's first step draws
/// it or the digits: the four kinds answer at 0.1, 2.4 and 10 what they
/// answer at 1, under `answer` (where "no value" may be drawn) and under
/// `hidden` (where it is measured beside the digits), and the share moves.
#[tokio::test]
async fn a_decision_temperature_moves_a_constrained_decodes_shares_and_never_its_answer() {
    let above = f32::from_bits(0.5f32.to_bits() + 1);
    let below = f32::from_bits(0.5f32.to_bits() - 1);
    for (setting, share) in [("answer", above), ("answer", below), ("hidden", above), ("hidden", below)] {
        let mut at = Vec::new();
        for temperature in [1.0, 0.1, 2.4, 10.0] {
            let compute = Arc::new(MockCompute::new().with_measured_share(share));
            let app = seeing_server(compute).with_decision_temperature(temperature).app();
            let (status, body) = decide(&app, &four_constrained(&format!(r#","undetermined":"{setting}""#))).await;
            assert_eq!(status, 200, "{setting}, share {share}, at {temperature}: {body}");
            at.push((temperature, body["answers"].clone()));
        }
        let (_, at_1) = &at[0];
        let no_value = setting == "answer" && share > 0.5;
        assert_eq!(at_1["n"]["number"].is_null(), no_value, "{setting}, share {share}, at 1: {at_1}");
        for (temperature, answers) in &at[1..] {
            for id in ["n", "v", "p", "b"] {
                assert_eq!(
                    answered(&answers[id]),
                    answered(&at_1[id]),
                    "{setting}, share {share}: {id} at {temperature} answers what it answers at 1"
                );
            }
            assert_ne!(
                answers["n"]["undetermined"], at_1["n"]["undetermined"],
                "{setting}, share {share}: the share at {temperature} moved from 1's"
            );
        }
    }
}

/// GitHub #1001: the server's `decide.undetermined` reaches a constrained
/// decode the request says nothing of, and `off` on the request keeps it
/// today's, measuring nothing. On a load whose tokenizer splits "null" the
/// default passes it by, while `hidden` asked of it refuses the request by
/// name before any prefill.
#[tokio::test]
async fn the_servers_default_reaches_a_constrained_decode_where_its_load_can_spell_no_value() {
    let hidden = ignis_server::config::schema::DecideGroup {
        undetermined: ignis_server::decide::Undetermined::Hidden,
        ..Default::default()
    };
    let number = |request: &str| {
        format!(r#"{{"state":"The queue is backing up."{request},"questions":{{"depth":{{"type":"number","instructions":"How many items are waiting?"}}}}}}"#)
    };
    for (request, carried) in [("", true), (r#","undetermined":"off""#, false)] {
        let compute = Arc::new(MockCompute::new().with_measured_share(0.75));
        let (status, body) = decide(&server(compute.clone()).with_decide(hidden.clone()).app(), &number(request)).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["answers"]["depth"].get("undetermined").is_some(), carried, "{request}: {body}");
        assert_eq!(first_steps(&compute)[0].0, carried.then_some(NULL), "{request}: what the prefill measured");
    }

    let split = |compute: Arc<MockCompute>| {
        Server::new(Engine::new(Box::new(scheduler_over(compute))), Box::new(SplitsNull)).with_decide(hidden.clone()).app()
    };
    let compute = Arc::new(MockCompute::new().with_measured_share(0.75));
    let (status, body) = decide(&split(compute.clone()), &number("")).await;
    assert_eq!(status, 200, "{body}");
    assert!(body["answers"]["depth"].get("undetermined").is_none(), "the default passes it by: {body}");
    assert_eq!(first_steps(&compute)[0].0, None);
    for request in [r#","undetermined":"hidden""#, r#","undetermined":"answer""#] {
        let compute = Arc::new(MockCompute::new());
        let (status, body) = decide(&split(compute.clone()), &number(request)).await;
        assert_eq!((status, body["error"]["code"].as_str()), (422, Some("undetermined_unnameable")), "{request}: {body}");
        assert!(body["error"]["message"].as_str().unwrap_or_default().contains("\"null\""), "names it: {body}");
        assert!(compute.prefill_calls().is_empty(), "{request}: refused before any prefill");
    }
}
