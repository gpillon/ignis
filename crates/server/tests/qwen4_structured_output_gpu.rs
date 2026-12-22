//! GitHub #994 (spec #997): structured output on Qwen4-35B-A3B, through the
//! routes a caller uses, on a load made the way `main` makes one
//! (`load::prepare_model` then `load::load_model`) under `--profile rtx5090`,
//! without a drafter and with each of the model's drafters: its MTP head and
//! DFlash2.
//!
//! On each load, greedy and with thinking off, an answer held to
//! `json_object` and one held to a strict `json_schema` are asked on chat
//! completions (`response_format`) and on the Responses API (`text.format`),
//! and the first [`CORPUS_CASES`] schemas of the grammar's corpus
//! (`crates/grammar/tests/corpus/cases.json`) on chat completions held to
//! them strict: every answer parses, the `json_object` ones as an object, the
//! schema ones valid under their schema (`ignis_grammar::validate`, the
//! validator the grammar's property tests are held to). Speculation never
//! changes a held answer, as on the 27B (`structured_output_gpu.rs`): each
//! drafter's answer is the one the load without a drafter gives, its text and
//! its token count, so a repair from the wrong kept column, a cut that
//! committed a token the grammar refused, or an answer that drifts with the
//! drafter fails here. A held answer keeps its drafts: the answers of a load
//! with a drafter ran verify rounds and drafted (`ignis_speculative_*`, read
//! off the metrics listener around them), where before #994 a held lane
//! decoded one token a round.
//!
//! Under `IGNIS_TEST_QWEN4_EXPERTS=nvfp4` the file is the one whose experts
//! are NVFP4.
//!
//! Flash-Next, whose program this is, serves them too (GitHub #994, #581):
//! its arm asks the same answers of one load with its MTP head, the RTX 5090
//! profile's settings at a context the answers fit (as
//! `flash_next_parallel_tool_calls_gpu.rs` loads it), and holds them to
//! parse, fit their schema and run verify rounds. One load, the head's: a
//! second for the answers without a drafter would hold another ~40 GiB of
//! host RAM for the expert pool.
//!
//! Machine-local: CI has neither the model's files nor a card. Explicit GPU
//! profile (ADR 0006): a missing artifact or GPU is a skip outside it, a
//! failure under it.

#![cfg(feature = "cuda")]

use std::time::{Duration, Instant};

use axum::body::{to_bytes, Body};
use axum::http::Request;
use ignis_artifact::machine_path;
use ignis_artifact::packer::ARTIFACT_FILE_NAME;
use ignis_core::compute::ModelFamily;
use ignis_core::gpu_profile;
use ignis_grammar::json::Json;
use serde_json::{json, Value as JsonValue};
use tower::ServiceExt;

/// The model loaded: its router, and the metrics listener's. Dropping it
/// shuts the model down, which releases the card before the next load.
struct Loaded {
    app: Option<axum::Router>,
    metrics: axum::Router,
    model: Option<ignis_server::ActiveModel>,
}

impl Loaded {
    fn app(&self) -> &axum::Router {
        self.app.as_ref().expect("the app is only taken by Drop")
    }
}

impl Drop for Loaded {
    fn drop(&mut self) {
        drop(self.app.take());
        if let Some(model) = self.model.take() {
            model.shut_down();
        }
    }
}

/// `main`'s load of `family`'s file with `drafter`'s options, no config file
/// read: Qwen4-35B-A3B's under `--profile rtx5090`, Flash-Next's under the
/// RTX 5090 profile's settings (the card's built-in default) at a 16,384-token
/// context with no KV-RAM or KV-disk tier; `None` where the profile allows a
/// skip.
fn load(family: ModelFamily, drafter: &[&str], drafts: &str) -> Option<(Loaded, String)> {
    let (path, file, options): (_, _, &[&str]) = match family {
        ModelFamily::FlashNext => (
            machine_path("IGNIS_FLASH_NEXT_DIR").join(ARTIFACT_FILE_NAME),
            "flash-next",
            &["--model-max-context", "16384", "--reuse-retained-host", "2", "--reuse-kv-host-pool-bytes", "0", "--kv-disk-bytes", "0"],
        ),
        _ => (
            ignis_core::flash_next::qwen4_test_artifact(),
            if ignis_core::flash_next::qwen4_test_experts_nvfp4() { "nvfp4" } else { "trellis" },
            &["--profile", "rtx5090", "--reuse-retained-host", "0"],
        ),
    };
    if !path.exists() && gpu_profile::skip_or_fail(&format!("artifact absent: {}", path.display())) {
        return None;
    }
    let mut args: Vec<String> = options.iter().map(|flag| flag.to_string()).collect();
    args.extend(["--model-idle-unload", "0", "--model-loop-guard", "off"].map(String::from));
    args.extend(drafter.iter().map(|flag| flag.to_string()));
    let ignis_server::config::ConfigOutcome::Config(config) =
        ignis_server::config::resolve(&args, |_| None).expect("the options resolve")
    else {
        unreachable!("flags without --help are a config")
    };
    let config = ignis_server::config::Config { model: family.model_id().to_owned(), model_named: true, ..config };
    let loaded = match ignis_server::load::prepare_model(&config, &path).and_then(ignis_server::load::load_model) {
        Ok(loaded) => loaded,
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("load {}: {e}", path.display()));
            return None;
        }
    };
    let server = ignis_server::Server::from_active(loaded.model.clone())
        .with_metrics()
        .with_request_timeout(Duration::from_secs(180));
    let metrics = server.metrics_app().expect("metrics are on");
    Some((Loaded { app: Some(server.app()), metrics, model: Some(loaded.model) }, format!("{file}/{drafts}")))
}

async fn send(app: &axum::Router, method: &str, path: &str, body: Option<String>) -> (u16, String) {
    let request = Request::builder().method(method).uri(path).header("content-type", "application/json");
    let request = request.body(body.map_or_else(Body::empty, Body::from)).expect("a well-formed request");
    let response = app.clone().oneshot(request).await.expect("the router answers");
    let status = response.status().as_u16();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.expect("a body");
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

/// The metrics listener's text.
async fn scrape(metrics: &axum::Router) -> String {
    let (status, text) = send(metrics, "GET", "/metrics", None).await;
    assert_eq!(status, 200, "{text}");
    text
}

/// The counter `name` in `text`, 0 where the series is not there yet.
fn counter(text: &str, name: &str) -> u64 {
    text.lines()
        .find_map(|line| line.strip_prefix(name).and_then(|rest| rest.strip_prefix(' ')))
        .map_or(0, |value| value.trim().parse::<f64>().expect("a count") as u64)
}

/// The metrics once `ignis_requests_completed_total` has moved by `requests`
/// from `before`: the round counters land after the response that moved them.
async fn settled(metrics: &axum::Router, before: &str, requests: u64) -> String {
    let completed = |text: &str| counter(text, "ignis_requests_completed_total");
    let wanted = completed(before) + requests;
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let text = scrape(metrics).await;
        if completed(&text) == wanted {
            return text;
        }
        assert!(Instant::now() < deadline, "{} requests completed, {wanted} sent:\n{text}", completed(&text));
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

const SCHEMA: &str = r#"{"type":"object","properties":{"name":{"type":"string"},"species":{"type":"string","enum":["cat","dog","bird"]},"age":{"type":"integer","minimum":0},"toys":{"type":"array","items":{"type":"string"},"maxItems":4}},"required":["name","species","age","toys"],"additionalProperties":false}"#;

/// The grammar's corpus of schemas and prompts, which the 27B's exactness
/// test holds every case of.
const CORPUS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../grammar/tests/corpus/cases.json");

/// How many of the corpus's schemas each load answers: a few, beside the
/// pet's, for the exactness across drafters.
const CORPUS_CASES: usize = 3;

const ASK: &str = "Invent a pet for a children's story and describe it: its name, what animal it is, its age in years and its favourite toys.";

/// The held requests to `family`'s load: each surface, each format, then the
/// first [`CORPUS_CASES`] schemas of the corpus on chat completions; each
/// with the schema its answer is validated under, if it has one.
fn requests(family: ModelFamily) -> Vec<(String, &'static str, String, Option<Json>)> {
    let schema: JsonValue = serde_json::from_str(SCHEMA).unwrap();
    let common = |body: JsonValue| {
        let mut body = body;
        body["model"] = json!(family.model_id());
        body["temperature"] = json!(0);
        body["enable_thinking"] = json!(false);
        body.to_string()
    };
    let pet = Json::parse(SCHEMA).expect("the schema parses");
    let mut requests = vec![
        (
            "chat json_object".to_owned(),
            "/v1/chat/completions",
            common(json!({ "messages": [{ "role": "user", "content": format!("{ASK} Answer in JSON.") }], "max_tokens": 256, "response_format": { "type": "json_object" } })),
            None,
        ),
        (
            "chat json_schema".to_owned(),
            "/v1/chat/completions",
            common(json!({ "messages": [{ "role": "user", "content": ASK }], "max_tokens": 256, "response_format": { "type": "json_schema", "json_schema": { "name": "pet", "strict": true, "schema": schema } } })),
            Some(pet.clone()),
        ),
        (
            "responses json_object".to_owned(),
            "/v1/responses",
            common(json!({ "input": format!("{ASK} Answer in JSON."), "max_output_tokens": 256, "text": { "format": { "type": "json_object" } } })),
            None,
        ),
        (
            "responses json_schema".to_owned(),
            "/v1/responses",
            common(json!({ "input": ASK, "max_output_tokens": 256, "text": { "format": { "type": "json_schema", "name": "pet", "strict": true, "schema": schema } } })),
            Some(pet),
        ),
    ];
    let corpus = Json::parse(&std::fs::read_to_string(CORPUS).unwrap_or_else(|e| panic!("{CORPUS}: {e}")))
        .unwrap_or_else(|e| panic!("{CORPUS}: {e}"));
    let Json::Arr(entries) = corpus else { panic!("the corpus is a list of cases") };
    for entry in entries.iter().filter(|entry| entry.get("schema").is_some()).take(CORPUS_CASES) {
        let name = entry.get("name").and_then(Json::as_str).expect("a case's name");
        let prompt = entry.get("prompt").and_then(Json::as_str).expect("a case's prompt");
        let held = entry.get("schema").expect("a schema").clone();
        let schema: JsonValue = serde_json::from_str(&held.compact()).expect("the schema is JSON");
        requests.push((
            format!("corpus {name}"),
            "/v1/chat/completions",
            common(json!({ "messages": [{ "role": "user", "content": prompt }], "max_tokens": 256, "response_format": { "type": "json_schema", "json_schema": { "name": name, "strict": true, "schema": schema } } })),
            Some(held),
        ));
    }
    requests
}

/// The tokens the engine wrote for the answer, as the surface reports them.
fn written(path: &str, response: &JsonValue) -> u64 {
    let key = match path {
        "/v1/responses" => "output_tokens",
        _ => "completion_tokens",
    };
    response["usage"][key].as_u64().unwrap_or_else(|| panic!("a usage: {response}"))
}

/// The answer's text: a chat's message content, or a Responses reply's messages.
fn answer_text(path: &str, response: &JsonValue) -> String {
    match path {
        "/v1/responses" => response["output"]
            .as_array()
            .expect("an output")
            .iter()
            .filter(|item| item["type"] == "message")
            .flat_map(|item| item["content"].as_array().expect("its content"))
            .filter_map(|part| part["text"].as_str())
            .collect(),
        _ => response["choices"][0]["message"]["content"].as_str().expect("content").to_owned(),
    }
}

/// `name`'s request on `loaded`: its answer, which parses as an object and,
/// with a schema, is valid under it, and its token count.
async fn held_answer(loaded: &Loaded, what: &str, name: &str, path: &str, body: &str, schema: Option<&Json>) -> (String, u64) {
    let started = Instant::now();
    let (status, text) = send(loaded.app(), "POST", path, Some(body.to_owned())).await;
    assert_eq!(status, 200, "{what} {name}: {text}");
    let response: JsonValue = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{what} {name}: {e}: {text}"));
    let answer = answer_text(path, &response);
    let value = Json::parse(&answer).unwrap_or_else(|e| panic!("{what} {name}: the answer does not parse ({e}): {answer:?}"));
    assert!(matches!(value, Json::Obj(_)), "{what} {name}: not an object: {answer:?}");
    if let Some(schema) = schema {
        let violations = ignis_grammar::validate::violations(schema, &value);
        assert!(violations.is_empty(), "{what} {name}: {violations:?}: {answer:?}");
    }
    let tokens = written(path, &response);
    println!("structured output gpu: {what} {name}: {} ms, {tokens} tokens: {answer:?}", started.elapsed().as_millis());
    (answer, tokens)
}

/// The held answers `requests` asked of `loaded` since `before` ran verify
/// rounds, drafted, and committed drafts.
async fn kept_their_drafts(loaded: &Loaded, what: &str, before: &str, requests: usize) {
    let after = settled(&loaded.metrics, before, requests as u64).await;
    let moved = |name: &str| counter(&after, name) - counter(before, name);
    let (rounds, drafted, accepted) = (
        moved("ignis_speculative_rounds_total"),
        moved("ignis_speculative_drafted_tokens_total"),
        moved("ignis_speculative_accepted_tokens_total"),
    );
    println!("structured output gpu: {what}: {rounds} verify rounds, {drafted} drafted, {accepted} accepted over the held answers");
    assert!(rounds > 0 && drafted > 0, "{what}: the held answers ran no verify round: {rounds} rounds, {drafted} drafted");
    assert!(accepted > 0, "{what}: no draft of a held answer was committed");
}

#[tokio::test]
#[ignore = "GPU profile only: Qwen4-35B-A3B's file, and the card exclusively"]
async fn qwen4_serves_answers_held_to_a_format_with_each_drafter_and_keeps_its_drafts() {
    let window = format!("--{}-spec-draft-tokens", ignis_server::config::field::scope(ModelFamily::Qwen4_35bA3b));
    // The answers of the load without a drafter, each with its token count:
    // what every drafter's must be.
    let mut plain: Option<Vec<(String, u64)>> = None;
    for (drafter, drafts) in [
        (vec!["--spec-backend", "off"], "off"),
        (vec!["--spec-backend", "mtp"], "mtp"),
        (vec!["--spec-backend", "dflash2", window.as_str(), "7"], "dflash2"),
    ] {
        let Some((loaded, what)) = load(ModelFamily::Qwen4_35bA3b, &drafter, drafts) else { return };
        let before = scrape(&loaded.metrics).await;
        let requests = requests(ModelFamily::Qwen4_35bA3b);
        let mut answers = Vec::new();
        for (name, path, body, schema) in &requests {
            answers.push(held_answer(&loaded, &what, name, path, body, schema.as_ref()).await);
        }
        if plain.is_none() {
            plain = Some(answers);
            continue;
        }
        let plain = plain.as_ref().expect("the load without a drafter answered first");
        for ((name, ..), (answer, plain)) in requests.iter().zip(answers.iter().zip(plain)) {
            assert_eq!(answer, plain, "{what} {name}: speculation changed the held answer from the one without a drafter");
        }
        kept_their_drafts(&loaded, &what, &before, requests.len()).await;
    }
}

/// GitHub #994 (#581): Flash-Next, on one load with its MTP head, the n-gram
/// table's rows partly on disk as the server's default leaves them (the
/// verify round's deferred cut): every held answer parses, fits its schema,
/// and ran verify rounds that committed drafts.
#[tokio::test]
#[ignore = "GPU profile only: the real Flash-Next artifact, about 40 GiB of host RAM, and the card exclusively"]
async fn flash_next_serves_answers_held_to_a_format_with_its_mtp_head_and_keeps_its_drafts() {
    let Some((loaded, what)) = load(ModelFamily::FlashNext, &["--spec-backend", "mtp"], "mtp") else { return };
    let before = scrape(&loaded.metrics).await;
    let requests = requests(ModelFamily::FlashNext);
    for (name, path, body, schema) in &requests {
        held_answer(&loaded, &what, name, path, body, schema.as_ref()).await;
    }
    kept_their_drafts(&loaded, &what, &before, requests.len()).await;
}
