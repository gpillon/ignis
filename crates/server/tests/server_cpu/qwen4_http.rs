//! A server over a mock engine reporting Qwen4-35B-A3B's identity (GitHub
//! #804): with no `--model-id` it is served under its own id and answers
//! text, and what it does not serve -- a video -- is a 400 naming the model,
//! never a silent degradation. Structured output is its to serve (GitHub
//! #994). `/v1/decide` is its to
//! answer (GitHub #990). An image is the model's to take (GitHub #827): a load
//! without vision refuses one as the other models do. Over the real axum
//! router, CPU-only (ADR 0006).

use std::sync::Arc;
use std::time::Duration;

use axum::body::{to_bytes, Body};
use axum::http::Request;
use serde_json::{json, Value};
use tower::ServiceExt;

use ignis_core::compute::ModelFamily;
use ignis_core::mock::MockCompute;
use ignis_core::{ConcreteScheduler, SchedulerConfig};
use ignis_server::config::{resolve, served_model_for, ConfigOutcome};
use ignis_server::engine::Engine;
use ignis_server::template::SimpleTemplateProvider;
use ignis_server::Server;

const QWEN4: &str = "qwen4-35b-a3b";

/// A server under the id a load started with no `--model-id` is served under.
fn app() -> axum::Router {
    let args = ["--profile", "none"].map(String::from);
    let ConfigOutcome::Config(config) = resolve(&args, |_| None).expect("resolve") else {
        panic!("no flags resolve to a config");
    };
    let model = served_model_for(&config, ModelFamily::Qwen4_35bA3b).expect("Qwen4 takes the defaults");
    let scheduler =
        ConcreteScheduler::with_config(SchedulerConfig { model: model.into(), ..SchedulerConfig::default() }, Arc::new(MockCompute::new()));
    Server::new(Engine::new(Box::new(scheduler)), Box::new(SimpleTemplateProvider))
        .with_family(ModelFamily::Qwen4_35bA3b)
        .with_request_timeout(Duration::from_secs(5))
        .with_seedless_seed(0)
        .app()
}

async fn send(method: &str, path: &str, body: Option<Value>) -> (u16, Value) {
    let request = Request::builder()
        .method(method)
        .uri(path)
        .header("content-type", "application/json")
        .body(body.map_or_else(Body::empty, |body| Body::from(body.to_string())))
        .unwrap();
    let response = app().oneshot(request).await.unwrap();
    let status = response.status().as_u16();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap_or_else(|e| panic!("body is not JSON ({e}): {bytes:?}")))
}

/// A 400 with `code` whose message names the model.
async fn assert_refused_by_name(path: &str, body: Value, code: &str) {
    let (status, answer) = send("POST", path, Some(body)).await;
    assert_eq!((status, answer["error"]["code"].as_str()), (400, Some(code)), "{path}: {answer}");
    assert!(answer["error"]["message"].as_str().is_some_and(|m| m.contains("Qwen4-35B-A3B")), "{path}: {answer}");
}

#[tokio::test]
async fn it_is_served_under_its_own_id_and_answers_text() {
    let (status, body) = send("GET", "/v1/models", None).await;
    assert_eq!((status, &body["data"][0]["id"]), (200, &json!(QWEN4)), "{body}");
    let chat = json!({ "model": QWEN4, "messages": [{ "role": "user", "content": "hi" }], "max_tokens": 4 });
    let (status, body) = send("POST", "/v1/chat/completions", Some(chat)).await;
    assert_eq!(status, 200, "{body}");
    let answer = &body["choices"][0]["message"]["content"];
    let messages = json!([{ "role": "user", "content": "hi" }, { "role": "assistant", "content": answer }, { "role": "user", "content": "again" }]);
    let (status, body) = send("POST", "/v1/chat/completions", Some(json!({ "model": QWEN4, "messages": messages, "max_tokens": 4 }))).await;
    assert_eq!(status, 200, "a second turn: {body}");
}

#[tokio::test]
async fn an_image_on_a_load_without_vision_is_refused_for_that() {
    const PIXEL: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";
    let messages = json!([{ "role": "user", "content": [{ "type": "image_url", "image_url": { "url": PIXEL } }] }]);
    let input = json!([{ "role": "user", "content": [{ "type": "input_image", "image_url": PIXEL }] }]);
    for (path, body) in [
        ("/v1/chat/completions", json!({ "model": QWEN4, "messages": messages, "max_tokens": 4 })),
        ("/v1/responses", json!({ "model": QWEN4, "input": input, "max_output_tokens": 4 })),
    ] {
        let (status, answer) = send("POST", path, Some(body)).await;
        assert_eq!((status, answer["error"]["code"].as_str()), (400, Some("vision_disabled")), "{path}: {answer}");
        assert_eq!(answer["error"]["message"], "message 0 content part 0: vision is disabled for this server", "{path}");
    }
}

#[tokio::test]
async fn a_video_is_refused_by_name() {
    let messages = json!([{ "role": "user", "content": [{ "type": "video_url", "video_url": { "url": "https://example.com/a.mp4" } }] }]);
    let chat = json!({ "model": QWEN4, "messages": messages, "max_tokens": 4 });
    assert_refused_by_name("/v1/chat/completions", chat, "video_unsupported").await;
}

/// GitHub #994: structured output is the model's to serve, on both routes. The placeholder
/// template's ids are no tokenizer's, so what is refused here is the vocabulary, past the model's
/// check; `qwen4_chat_http.rs` reads the answers over the model's own tokenizer.
#[tokio::test]
async fn structured_output_is_past_the_models_check() {
    let schema = json!({ "type": "object", "properties": {}, "required": [], "additionalProperties": false });
    let messages = json!([{ "role": "user", "content": "answer in JSON" }]);
    let format = json!({ "format": { "type": "json_schema", "name": "answer", "strict": true, "schema": schema } });
    for (path, body, param) in [
        ("/v1/chat/completions", json!({ "model": QWEN4, "messages": messages, "max_tokens": 4, "response_format": { "type": "json_object" } }), "response_format"),
        ("/v1/responses", json!({ "model": QWEN4, "input": "answer in JSON", "max_output_tokens": 4, "text": format }), "text.format"),
    ] {
        let (status, answer) = send("POST", path, Some(body)).await;
        assert_eq!((status, &answer["error"]["code"], &answer["error"]["param"]), (400, &json!("unsupported_value"), &json!(param)), "{path}: {answer}");
        assert!(answer["error"]["message"].as_str().is_some_and(|m| m.contains("cannot be read as bytes")), "{path}: {answer}");
    }
}

/// GitHub #990: `/v1/decide` is the model's to answer, on both routes. The
/// placeholder template names no answers, so the question is what is
/// refused here, past the model's check; `decide_http.rs` reads the answers.
#[tokio::test]
async fn a_decision_is_past_the_models_check() {
    let question = json!({ "type": "noul", "instructions": "Is the sky blue?" });
    let decide = json!({ "model": QWEN4, "state": "The sky is blue.", "questions": { "q": question } });
    for path in ["/v1/decide", "/v1/systemone"] {
        let (status, answer) = send("POST", path, Some(decide.clone())).await;
        assert_eq!((status, &answer["error"]["code"]), (422, &json!("alphabet_exhausted")), "{path}: {answer}");
    }
}
