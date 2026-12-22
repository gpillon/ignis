//! The connector's `decide` (spec #656, ticket #659), driven as a harness
//! drives it: `tools/call` over MCP's Streamable HTTP, `POST /v1/mcp`, its
//! body written as raw text, on a mock engine whose template can name
//! answers (CPU only, ADR 0006).
//!
//! What a harness sees: the tool listed with `state`, `questions` and
//! `undetermined` as its input, and (GitHub #1002) `reasoning_effort` and
//! `include_reasoning`, a decision that is the route's own, read
//! over the keys in the order the harness wrote them, a `model` or another
//! thinking field refused
//! before anything runs, and on Flash-Next the server's own
//! `model_unsupported` as the tool's error. The bodies here are text, never
//! a `serde_json::Value`, whose object sorts its keys in this build.

use std::sync::Arc;

use axum::body::{Body, Bytes};
use axum::http::{header, Method, Request, StatusCode};
use ignis_core::compute::ModelFamily;
use ignis_core::decision::{AnswerAlphabet, LabelTokenizer};
use ignis_core::mock::MockCompute;
use ignis_core::types::TokenId;
use ignis_core::{ConcreteScheduler, SchedulerConfig};
use ignis_server::config::ApiKey;
use ignis_server::decoder::TokenDecoder;
use ignis_server::engine::Engine;
use ignis_server::template::{ChatMessage, RenderedPrompt, SimpleTemplateProvider, TemplateProvider, TemplateRejection};
use ignis_server::thinking::{ThinkingCapabilities, ThinkingOptions};
use ignis_server::Server;
use serde_json::{json, Value};

use crate::harness;
use harness::{exchange, mcp_text, result_of, rpc_text, PROTOCOL};

const MODEL: &str = "test-model";
const KEY: &str = "sk-connector-decide-test";

/// Just enough tokenizer to name two options and the undetermined option
/// (GitHub #998): `/v1/decide` refuses a load whose tokenizer can label none.
struct ThreeLetters;

impl LabelTokenizer for ThreeLetters {
    fn encode(&self, text: &str) -> Option<Vec<TokenId>> {
        match text {
            "A" => Some(vec![1]),
            "B" => Some(vec![2]),
            "C" => Some(vec![3]),
            _ => None,
        }
    }

    fn decode(&self, ids: &[TokenId]) -> Option<String> {
        match ids {
            [1] => Some("A".to_owned()),
            [2] => Some("B".to_owned()),
            [3] => Some("C".to_owned()),
            _ => None,
        }
    }
}

/// [`SimpleTemplateProvider`], one token per word, with a three-label answer
/// alphabet: a word written in another order is another token.
struct DecidingTemplate;

impl TemplateProvider for DecidingTemplate {
    fn apply_chat_template(
        &self,
        messages: &[ChatMessage],
        options: &ThinkingOptions,
        tools: &[Value],
    ) -> Result<RenderedPrompt, TemplateRejection> {
        SimpleTemplateProvider.apply_chat_template(messages, options, tools)
    }

    fn answer_alphabet(&self) -> AnswerAlphabet {
        AnswerAlphabet::from_tokenizer(&ThreeLetters)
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

/// A fresh server of `family` on the deterministic mock, its connector on
/// by default, and the mock, whose prefills say what the model read.
fn server(family: ModelFamily) -> (axum::Router, Arc<MockCompute>) {
    server_keyed(family, None)
}

/// [`server`], started with `key` when there is one.
fn server_keyed(family: ModelFamily, key: Option<&str>) -> (axum::Router, Arc<MockCompute>) {
    let compute = Arc::new(MockCompute::new());
    let scheduler = ConcreteScheduler::with_config(
        SchedulerConfig { model: MODEL.into(), ..SchedulerConfig::default() },
        Arc::clone(&compute) as Arc<dyn ignis_core::Compute>,
    );
    let server = Server::new(Engine::new(Box::new(scheduler)), Box::new(DecidingTemplate)).with_family(family);
    let server = match key {
        Some(key) => server.with_api_key(ApiKey::new(key)),
        None => server,
    };
    (server.app(), compute)
}

/// Every prompt the mock prefilled, in order.
fn prefilled(compute: &MockCompute) -> Vec<Vec<TokenId>> {
    compute.prefill_calls().into_iter().flatten().map(|job| job.tokens).collect()
}

/// One JSON-RPC request to `/v1/mcp`, `params` written as given: its
/// `result`.
async fn rpc(app: &axum::Router, method: &str, params: &str) -> Value {
    rpc_keyed(app, method, params, None).await
}

/// [`rpc`], sent with `key` when there is one.
async fn rpc_keyed(app: &axum::Router, method: &str, params: &str, key: Option<&str>) -> Value {
    result_of(method, &rpc_text(app, method, params, key).await)
}

/// `decide` called with `arguments`, written as given.
async fn decide(app: &axum::Router, arguments: &str) -> Value {
    decide_keyed(app, arguments, None).await
}

/// [`decide`], sent with `key` when there is one.
async fn decide_keyed(app: &axum::Router, arguments: &str, key: Option<&str>) -> Value {
    rpc_keyed(app, "tools/call", &format!(r#"{{"name":"decide","arguments":{arguments}}}"#), key).await
}

/// `POST /v1/decide` with `body`, written as given: the route's status and
/// body, as a client reads them.
async fn direct(app: &axum::Router, body: &str) -> (StatusCode, Bytes) {
    let request = Request::builder()
        .method(Method::POST)
        .uri("/v1/decide")
        .header(header::CONTENT_TYPE, "application/json");
    let (status, _, bytes) = exchange(app, request.body(Body::from(body.to_owned())).unwrap()).await;
    (status, bytes)
}

/// The one text a result's `content` holds.
fn text_of(result: &Value) -> String {
    let content = result["content"].as_array().expect("content");
    assert_eq!(content.len(), 1, "{result}");
    assert_eq!(content[0]["type"], "text", "{result}");
    content[0]["text"].as_str().unwrap().to_owned()
}

/// A decision whose meaning is its keys' order: a `state` record whose
/// keys are not in alphabetical order, and a `choice` whose options are
/// not, each option answered by the label at its position.
const WRITTEN: &str = r#"{"state": {"zeta": "the order record", "alpha": "a note on it"},
 "questions": {"which": {"type": "choice", "instructions": "Which field matters?",
   "criteria": {"zulu": "the record itself", "alpha": "the note"}}}}"#;

/// [`WRITTEN`]'s `state` record and its `choice`'s options, each as
/// written and with its keys sorted, as MCP's map would hand them over.
const STATE: [&str; 2] = [r#"{"zeta": "the order record", "alpha": "a note on it"}"#, r#"{"alpha": "a note on it", "zeta": "the order record"}"#];
const OPTIONS: [&str; 2] = [r#"{"zulu": "the record itself", "alpha": "the note"}"#, r#"{"alpha": "the note", "zulu": "the record itself"}"#];

// ── the tool list ────────────────────────────────────────────────────────

/// Spec #656: `decide` is listed with `state` and `questions` as its input,
/// both required, and (GitHub #998) `undetermined`, on the call and on a
/// question; nothing else is admitted: no `model`, so a call cannot switch
/// the server, and no thinking field. Its description says in one line when
/// to use it.
///
/// GitHub #1002: and `reasoning_effort`, on the call and on a question, and
/// `include_reasoning` on the call.
#[tokio::test]
async fn decide_is_listed_with_state_questions_undetermined_and_the_reasoning_as_its_input() {
    let (app, _) = server(ModelFamily::Qwen38_27b);
    let listed = rpc(&app, "tools/list", "{}").await;
    let tool = listed["tools"].as_array().unwrap().iter().find(|tool| tool["name"] == "decide").expect("decide is listed");
    assert_eq!(tool["annotations"], json!({ "readOnlyHint": false, "destructiveHint": false }));
    let input = &tool["inputSchema"];
    assert_eq!(input["type"], "object", "{input}");
    let mut properties: Vec<&String> = input["properties"].as_object().expect("properties").keys().collect();
    properties.sort();
    assert_eq!(properties, ["include_reasoning", "questions", "reasoning_effort", "state", "undetermined"]);
    assert_eq!(input["required"], json!(["state", "questions"]));
    let values = json!(["hidden", "answer", "off"]);
    assert_eq!(input["properties"]["undetermined"]["enum"], values, "{input}");
    let question = &input["properties"]["questions"]["additionalProperties"]["properties"];
    assert_eq!(question["undetermined"]["enum"], values, "{input}");
    let efforts = json!(["none", "minimal", "low", "medium", "high", "xhigh", "max"]);
    assert_eq!(input["properties"]["reasoning_effort"]["enum"], efforts, "{input}");
    assert_eq!(question["reasoning_effort"]["enum"], efforts, "{input}");
    assert_eq!(input["properties"]["include_reasoning"]["type"], "boolean", "{input}");
    assert_eq!(input["additionalProperties"], false);
    let description = tool["description"].as_str().unwrap();
    assert_eq!(description.lines().count(), 1, "{description}");
    assert!(description.contains("27B"), "{description}");
}

// ── a decision ───────────────────────────────────────────────────────────

/// Spec #656: `decide` calls `POST /v1/decide`, and its answer is the
/// route's, word for word. The route reads a `state` object and a
/// `choice`'s options in the order they were written, and so does the
/// tool, though MCP hands a tool its arguments as a map sorted by key: the
/// model reads the same prompt through the tool as from the same text sent
/// to the route, and another prompt from the keys sorted.
#[tokio::test]
async fn a_decision_through_the_tool_is_the_routes_own_over_the_keys_in_the_order_written() {
    let (app, compute) = server(ModelFamily::Qwen38_27b);
    let result = decide(&app, WRITTEN).await;
    assert_ne!(result["isError"], json!(true), "{result}");
    assert!(result.get("structuredContent").is_none(), "{result}");
    let answer = text_of(&result);
    let through_the_tool = prefilled(&compute);
    assert!(!through_the_tool.is_empty());

    // The same text, sent to the route by a client, on a fresh server.
    let (app, compute) = server(ModelFamily::Qwen38_27b);
    let (status, body) = direct(&app, WRITTEN).await;
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    assert_eq!(answer, String::from_utf8_lossy(&body));
    assert_eq!(prefilled(&compute), through_the_tool);

    // Each sorted alone, as MCP's map hands them over: the `state` record,
    // another prompt; the `choice`'s options, another prompt and another
    // option at each label.
    let written: Value = serde_json::from_str(&answer).unwrap();
    for (what, [as_written, sorted]) in [("the state", STATE), ("the options", OPTIONS)] {
        assert_eq!(WRITTEN.matches(as_written).count(), 1, "{what}");
        let (app, compute) = server(ModelFamily::Qwen38_27b);
        let (status, body) = direct(&app, &WRITTEN.replace(as_written, sorted)).await;
        assert_eq!(status, StatusCode::OK, "{what}: {}", String::from_utf8_lossy(&body));
        assert_ne!(prefilled(&compute), through_the_tool, "{what}: the fixture tells the orders apart");
        if what == "the options" {
            let sorted: Value = serde_json::from_slice(&body).unwrap();
            assert_ne!(sorted["answers"]["which"]["probabilities"], written["answers"]["which"]["probabilities"], "{sorted} {written}");
        }
    }
}

/// Spec #656: the call goes to the route with the harness's own key, as
/// its request would: on a server with a key, the decision is answered.
#[tokio::test]
async fn a_decision_is_asked_with_the_harnesss_key() {
    let (app, compute) = server_keyed(ModelFamily::Qwen38_27b, Some(KEY));
    let result = decide_keyed(&app, WRITTEN, Some(KEY)).await;
    assert_ne!(result["isError"], json!(true), "{result}");
    let answer: Value = serde_json::from_str(&text_of(&result)).unwrap();
    assert!(answer["answers"]["which"]["choice"].is_string(), "{answer}");
    assert!(!prefilled(&compute).is_empty());
}

/// Spec #656: the tool takes no `model`, so it cannot switch the server,
/// and no thinking field: a call carrying one is the tool's error, naming
/// it, before anything is prefilled.
#[tokio::test]
async fn a_model_or_a_thinking_field_is_refused_before_anything_runs() {
    let (app, compute) = server(ModelFamily::Qwen38_27b);
    let state_and_questions = &WRITTEN[1..WRITTEN.len() - 1];
    for (field, value) in [
        ("model", r#""other-model""#),
        ("enable_thinking", "true"),
        ("preserve_thinking", "true"),
        ("chat_template_kwargs", r#"{"enable_thinking": true}"#),
    ] {
        let result = decide(&app, &format!(r#"{{{state_and_questions}, "{field}": {value}}}"#)).await;
        assert_eq!(result["isError"], true, "{field}: {result}");
        let error: Value = serde_json::from_str(&text_of(&result)).unwrap();
        assert_eq!(error["error"]["code"], "invalid_request_error", "{error}");
        assert_eq!(error["error"]["param"], field, "{error}");
    }
    assert!(prefilled(&compute).is_empty());
}

/// `/v1/mcp` keeps a request's body as written for `decide`, held to the
/// one limit the server holds every `/v1` body to (16 MiB on a text-only
/// load), not to rmcp's own default of 4 MiB: a 5 MiB message is read and
/// answered. Past the limit the request is refused `413
/// request_body_too_large`, the server's error JSON, whether its
/// `Content-Length` declared the size or not, before anything runs; a body
/// that cannot be read is `400`, the error JSON too.
#[tokio::test]
async fn a_body_is_held_to_the_servers_one_limit_and_refused_past_it_with_the_error_json() {
    let (app, compute) = server(ModelFamily::Qwen38_27b);
    let padded = format!(r#"{{"jsonrpc":"2.0","id":1,"method":"ping","params":{{"_meta":{{"pad":"{}"}}}}}}"#, "x".repeat(5 << 20));
    let (status, _, bytes) = exchange(&app, mcp_text(padded, false, None)).await;
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&bytes[..bytes.len().min(300)]));

    let state = "x".repeat(ignis_server::api::request_body_limit(false));
    let body = format!(r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"decide","arguments":{{"state":"{state}","questions":{{}}}}}}}}"#);
    for declared in [false, true] {
        let mut request = mcp_text(body.clone(), false, None);
        if declared {
            request.headers_mut().insert(header::CONTENT_LENGTH, body.len().into());
        }
        let (status, _, bytes) = exchange(&app, request).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "declared: {declared}");
        let refused: Value = serde_json::from_slice(&bytes).unwrap_or_else(|err| panic!("declared: {declared}: {err}: {bytes:?}"));
        assert_eq!(refused["error"]["code"], "request_body_too_large", "{refused}");
    }

    let cut = futures_util::stream::iter([Ok(Bytes::from_static(b"{\"jsonrpc\"")), Err(std::io::Error::other("the client went away"))]);
    let mut request = mcp_text("", false, None);
    *request.body_mut() = Body::from_stream(cut);
    let (status, _, bytes) = exchange(&app, request).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let refused: Value = serde_json::from_slice(&bytes).unwrap_or_else(|err| panic!("{err}: {bytes:?}"));
    assert_eq!(refused["error"]["type"], "invalid_request_error", "{refused}");
    assert!(prefilled(&compute).is_empty());
}

/// GitHub #998: the tool takes `undetermined` on the call and on a question,
/// and its answer is the route's: the call's `hidden` puts the undetermined
/// option to the `choice`, whose answer carries its share, while the `noul`
/// that says `off` carries none.
#[tokio::test]
async fn the_tool_takes_undetermined_on_the_call_and_on_a_question() {
    let written = r#"{"state": "the order record", "undetermined": "hidden",
 "questions": {"which": {"type": "choice", "instructions": "Which field matters?", "criteria": {"zulu": "the record itself", "alpha": "the note"}},
   "plain": {"type": "noul", "instructions": "Is it an order?", "undetermined": "off"}}}"#;
    let (app, compute) = server(ModelFamily::Qwen38_27b);
    let result = decide(&app, written).await;
    assert_ne!(result["isError"], json!(true), "{result}");
    let answer = text_of(&result);
    let through_the_tool = prefilled(&compute);
    let parsed: Value = serde_json::from_str(&answer).unwrap();
    assert!(parsed["answers"]["which"]["undetermined"].is_number(), "{parsed}");
    assert!(parsed["answers"]["plain"].get("undetermined").is_none(), "{parsed}");

    let (app, compute) = server(ModelFamily::Qwen38_27b);
    let (status, body) = direct(&app, written).await;
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    assert_eq!(answer, String::from_utf8_lossy(&body));
    assert_eq!(prefilled(&compute), through_the_tool);
}

/// GitHub #1002: the tool takes `reasoning_effort` and `include_reasoning`,
/// and its answer is the route's: the `noul` read after its reasoning, which
/// it carries as `reasoning_content`, on a template that reasons.
#[tokio::test]
async fn the_tool_takes_a_reasoning_effort_and_returns_the_reasoning_when_asked() {
    let written = r#"{"state": "the order record", "reasoning_effort": "low", "include_reasoning": true,
 "questions": {"plain": {"type": "noul", "instructions": "Is it an order?"}}}"#;
    let reasoning = || {
        let compute = Arc::new(MockCompute::new());
        compute.script(0, &crate::reasoning_template::encode("it says order</think>"));
        let scheduler = ConcreteScheduler::with_config(
            SchedulerConfig { model: MODEL.into(), ..SchedulerConfig::default() },
            Arc::clone(&compute) as Arc<dyn ignis_core::Compute>,
        );
        let template = Box::new(crate::reasoning_template::ReasoningTemplate);
        (Server::new(Engine::new(Box::new(scheduler)), template).with_family(ModelFamily::Qwen38_27b).app(), compute)
    };
    let (app, compute) = reasoning();
    let result = decide(&app, written).await;
    assert_ne!(result["isError"], json!(true), "{result}");
    let answer = text_of(&result);
    let parsed: Value = serde_json::from_str(&answer).unwrap();
    assert_eq!(parsed["answers"]["plain"]["reasoning_content"], "it says order", "{parsed}");
    let through_the_tool = prefilled(&compute);

    let (app, compute) = reasoning();
    let (status, body) = direct(&app, written).await;
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    assert_eq!(answer, String::from_utf8_lossy(&body));
    assert_eq!(prefilled(&compute), through_the_tool);
}

// ── Flash-Next ───────────────────────────────────────────────────────────

/// Spec #656: on Flash-Next, which has no readouts, the route's own
/// `400 model_unsupported` is the tool's error, the server's JSON as a
/// client reads it, and nothing runs.
#[tokio::test]
async fn on_flash_next_the_tool_answers_the_servers_model_unsupported() {
    let (app, compute) = server(ModelFamily::FlashNext);
    let result = decide(&app, WRITTEN).await;
    assert_eq!(result["isError"], true, "{result}");
    let error = text_of(&result);
    let (status, body) = direct(&app, WRITTEN).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(error, String::from_utf8_lossy(&body));
    let error: Value = serde_json::from_str(&error).unwrap();
    assert_eq!(error["error"]["code"], "model_unsupported", "{error}");
    assert!(prefilled(&compute).is_empty());
}

/// GitHub #990: on Qwen4-35B-A3B the tool answers as the route does.
#[tokio::test]
async fn on_qwen4_35b_a3b_the_tool_answers_the_decision() {
    let (app, compute) = server(ModelFamily::Qwen4_35bA3b);
    let result = decide(&app, WRITTEN).await;
    assert_ne!(result["isError"], true, "{result}");
    let answer: Value = serde_json::from_str(&text_of(&result)).unwrap();
    assert_eq!(answer["answers"]["which"]["type"], "choice", "{answer}");
    assert!(!prefilled(&compute).is_empty(), "the decision reached the engine");
}

// ── instructions ─────────────────────────────────────────────────────────

/// Spec #656: `instructions` say in one line when to use `decide`, and that
/// Flash-Next does not serve it (GitHub #990: Qwen4-35B-A3B does).
#[tokio::test]
async fn the_instructions_say_when_to_use_decide_and_that_flash_next_does_not_serve_it() {
    let (app, _) = server(ModelFamily::Qwen38_27b);
    let params = format!(r#"{{"protocolVersion":"{PROTOCOL}","capabilities":{{}},"clientInfo":{{"name":"a-harness","version":"1.0"}}}}"#);
    let result = rpc(&app, "initialize", &params).await;
    let instructions = result["instructions"].as_str().expect("instructions");
    let line = instructions.lines().find(|line| line.starts_with("decide")).expect("decide's line");
    assert!(line.contains("Flash-Next"), "{line}");
    assert!(line.len() <= 120, "{} bytes: {line}", line.len());
}
