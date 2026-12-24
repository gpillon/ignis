//! A `locate` on the request log (GitHub #278, spec 22 § Observability): one
//! `ignis.decide.located` line per answered `locate`, naming the kind,
//! method and compression that produced it, what it read — windows, a
//! fold's templates, its chosen template's rows, each `choice`'s candidates
//! — and `found` with the "none" option's and the yes/no's probabilities.
//!
//! Its own binary, like `decide_request_log.rs`: tracing caches a callsite's
//! interest process-wide, so a test running beside this one without a
//! subscriber can switch the events off before it captures them.
//!
//! GitHub #1003: a `locate` asked with an effort reasons before its last
//! `choice` only, so the candidates its line names are the ones it has
//! without one.

#[path = "support/reasoning_template.rs"]
mod reasoning_template;

use std::sync::Arc;

use axum::body::{Body, to_bytes};
use axum::http::Request;
use serde_json::Value;
use tower::ServiceExt;
use tracing_subscriber::layer::SubscriberExt;

use ignis_core::decision::{AnswerAlphabet, LabelTokenizer};
use ignis_core::mock::MockCompute;
use ignis_core::types::TokenId;
use ignis_core::{ConcreteScheduler, SchedulerConfig};
use ignis_logging::MemorySink;
use ignis_server::Server;
use ignis_server::decoder::TokenDecoder;
use ignis_server::engine::Engine;
use ignis_server::template::{
    ChatMessage, RenderedPrompt, SimpleTemplateProvider, TemplateProvider, TemplateRejection,
};
use ignis_server::thinking::{ThinkingCapabilities, ThinkingOptions};

/// Every letter and digit: enough labels for a last `choice` of sixteen
/// candidates and "none".
struct Letters;

impl Letters {
    fn entries() -> Vec<String> {
        ('A'..='Z').chain('a'..='z').chain('0'..='9').map(|c| c.to_string()).collect()
    }
}

impl LabelTokenizer for Letters {
    fn encode(&self, text: &str) -> Option<Vec<TokenId>> {
        Self::entries().iter().position(|entry| entry == text).map(|index| vec![index as TokenId])
    }

    fn decode(&self, ids: &[TokenId]) -> Option<String> {
        let entries = Self::entries();
        ids.iter().map(|&id| entries.get(id as usize).cloned()).collect::<Option<Vec<_>>>().map(|p| p.concat())
    }
}

/// The placeholder template with its text and word offsets — what a
/// `locate` maps its segments by — an alphabet, and a literal encoder for
/// the copy scaffold.
struct LocatingTemplate;

impl TemplateProvider for LocatingTemplate {
    fn apply_chat_template(
        &self,
        messages: &[ChatMessage],
        options: &ThinkingOptions,
        tools: &[Value],
    ) -> Result<RenderedPrompt, TemplateRejection> {
        SimpleTemplateProvider.apply_chat_template(messages, options, tools)
    }

    fn apply_chat_template_with_text(
        &self,
        messages: &[ChatMessage],
        options: &ThinkingOptions,
        tools: &[Value],
    ) -> Result<RenderedPrompt, TemplateRejection> {
        SimpleTemplateProvider.apply_chat_template_with_text(messages, options, tools)
    }

    fn answer_alphabet(&self) -> AnswerAlphabet {
        AnswerAlphabet::from_tokenizer(&Letters)
    }

    fn encode_literal(&self, text: &str) -> Option<Vec<TokenId>> {
        Some(text.chars().map(|c| c as TokenId).collect())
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

fn app() -> axum::Router {
    server(Box::new(LocatingTemplate)).app()
}

/// A load the `locate` table knows, over `template`.
fn server(template: Box<dyn TemplateProvider>) -> Server {
    let served = ignis_core::locate::calibrated_artifacts().next().expect("a calibrated artifact");
    let compute = Arc::new(MockCompute::with_blob_identity(ignis_core::BlobIdentity {
        artifact: served,
        ..ignis_core::BlobIdentity::UNSET
    }));
    let scheduler = ConcreteScheduler::with_config(
        SchedulerConfig { model: "test-model".into(), ..SchedulerConfig::default() },
        compute,
    );
    Server::new(Engine::new(Box::new(scheduler)), template)
}

async fn decide(app: &axum::Router, body: &str) -> (u16, Value) {
    let request = Request::builder()
        .method("POST")
        .uri("/v1/decide")
        .header("content-type", "application/json")
        .body(Body::from(body.to_owned().into_bytes()))
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status().as_u16();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    (status, serde_json::from_str(&String::from_utf8(bytes.to_vec()).unwrap()).unwrap_or(Value::Null))
}

/// The `attributes` of every `ignis.decide.located` event captured.
fn located(sink: &MemorySink) -> Vec<Value> {
    sink.lines()
        .iter()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .filter(|event| event["event_name"] == "ignis.decide.located")
        .map(|event| event["attributes"].clone())
        .collect()
}

/// Seven kinds of line, twenty of each: past five templates and sixteen
/// rows, so the fold's both levels are read.
fn log() -> String {
    let verbs = ["started", "stopped", "ready", "failed", "retried", "evicted", "scaled"];
    let mut lines = Vec::new();
    for r in 0..20 {
        for (k, verb) in verbs.iter().enumerate() {
            lines.push(format!("2026-09-28T10:{:02}:{k:02}Z pod-{r}{k} {verb} node{k}", r % 60));
        }
    }
    serde_json::to_string(&lines.join("\n")).unwrap()
}

#[tokio::test]
async fn a_folded_locate_logs_what_it_read_and_what_it_found() {
    let sink = Arc::new(MemorySink::new());
    let _guard = tracing::subscriber::set_default(
        tracing_subscriber::registry().with(ignis_logging::JsonLayer::new(sink.clone())),
    );
    let body = format!(r#"{{"state":{},"questions":{{"q":{{"type":"locate","instructions":"which pod failed on node3"}}}}}}"#, log());
    let (status, response) = decide(&app(), &body).await;
    assert_eq!(status, 200, "{response}");
    let lines = located(&sink);
    assert_eq!(lines.len(), 1, "one line per locate: {lines:?}");
    let line = &lines[0];
    assert_eq!(line["question"], "q");
    assert_eq!((line["kind"].as_str(), line["method"].as_str(), line["compression"].as_str()),
        (Some("log"), Some("shortlist"), Some("template_fold")), "{line}");
    assert_eq!(line["templates"], 7, "{line}");
    assert_eq!(line["rows"], 20, "{line}");
    assert!(line["template"].as_u64().is_some_and(|t| t < 7), "{line}");
    assert_eq!(line["windows"], 2, "one window at each level: {line}");
    // Three `choice`s' candidates: five templates, sixteen rows' lines.
    let candidates: Vec<&str> = line["candidates"].as_str().expect("candidates").split(';').collect();
    assert_eq!(candidates.len(), 2, "{line}");
    assert_eq!(candidates[0].split(',').count(), 5, "{line}");
    assert_eq!(candidates[1].split(',').count(), 16, "{line}");
    let (p_none, p_yes, found) = (line["p_none"].as_f64(), line["p_yes"].as_f64(), line["found"].as_f64());
    let (p_none, p_yes, found) = (p_none.expect("p_none"), p_yes.expect("p_yes"), found.expect("found"));
    assert!((found - (1.0 - p_none + p_yes) / 2.0).abs() < 1e-9, "{line}");
    assert_eq!(response["answers"]["q"]["found"].as_f64(), Some(found));
    assert!(line["input_tokens"].as_u64().is_some_and(|tokens| tokens > 0), "{line}");
}

/// The same folded `locate` asked with and without an effort, over a
/// template that reasons, logs the same candidates at every `choice`: the
/// heads' readings and the fold's first `choice` are not reasoned, and the
/// last `choice` reasons over what they kept.
#[tokio::test]
async fn a_reasoned_locate_logs_the_candidates_it_has_without_an_effort() {
    let sink = Arc::new(MemorySink::new());
    let _guard = tracing::subscriber::set_default(
        tracing_subscriber::registry().with(ignis_logging::JsonLayer::new(sink.clone())),
    );
    for effort in ["none", "low"] {
        let app = server(Box::new(reasoning_template::ReasoningTemplate))
            .with_decide(ignis_server::config::schema::DecideGroup {
                thinking_budget: 3,
                ..ignis_server::config::schema::DecideGroup::default()
            })
            .app();
        let body = format!(
            r#"{{"state":{},"reasoning_effort":"{effort}","questions":{{"q":{{"type":"locate","instructions":"which pod failed on node3"}}}}}}"#,
            log()
        );
        let (status, response) = decide(&app, &body).await;
        assert_eq!(status, 200, "{effort}: {response}");
        let reasoned = response["usage"]["output_tokens_details"]["reasoning_tokens"].as_u64();
        assert_eq!(reasoned.is_some_and(|tokens| tokens > 0), effort == "low", "{effort}: {response}");
    }
    let lines = located(&sink);
    assert_eq!(lines.len(), 2, "{lines:?}");
    let candidates: Vec<&str> = lines.iter().map(|line| line["candidates"].as_str().expect("candidates")).collect();
    assert_eq!(candidates[0].split(';').count(), 2, "both choices of a fold's two levels: {lines:?}");
    assert_eq!(candidates[0], candidates[1], "the same candidates reasoned or not: {lines:?}");
}

/// A load of Qwen4-35B-A3B's trellis file (GitHub #1012), its content hash
/// as GitHub #1019's finding keys it.
fn qwen4_trellis() -> Server {
    let hex = "c6e645474d9e5c20c127cb497c43d70dab47ae5211752297b6546be683d40508";
    let compute = Arc::new(MockCompute::with_blob_identity(ignis_core::BlobIdentity {
        artifact: ignis_core::identity::ArtifactHash::from_hex(hex).expect("a content hash"),
        ..ignis_core::BlobIdentity::UNSET
    }));
    let scheduler = ConcreteScheduler::with_config(SchedulerConfig { model: "test-model".into(), ..SchedulerConfig::default() }, compute);
    Server::new(Engine::new(Box::new(scheduler)), Box::new(LocatingTemplate))
        .with_family(ignis_core::compute::ModelFamily::Qwen4_35bA3b)
}

/// GitHub #1012: a load says at start, for each kind, the route its file
/// serves it by — the arm, the `found` rule and cut, the length — or that it
/// is refused, and that the vote is not served; a setting the load read
/// moves what it says, and a load that keeps no retained slot logs its
/// records refused and its logs' cuts for that load (GitHub #1029).
#[tokio::test]
async fn qwen4s_load_names_each_kinds_route_found_rule_and_length() {
    let sink = Arc::new(MemorySink::new());
    let _guard = tracing::subscriber::set_default(
        tracing_subscriber::registry().with(ignis_logging::JsonLayer::new(sink.clone())),
    );
    let server = qwen4_trellis();
    ignis_server::decide::log_load_heads(&server.active());
    server.update_active(|model| {
        *model = model.clone().with_locate_settings(ignis_core::locate::LocateSettings { log_lines: Some(9_000), ..Default::default() })
    });
    ignis_server::decide::log_load_heads(&server.active());
    server.update_active(|model| *model = model.clone().with_retained_slots(0));
    ignis_server::decide::log_load_heads(&server.active());
    let events: Vec<Value> = sink
        .lines()
        .iter()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .filter(|event| event["event_name"] == "ignis.decide.locate")
        .map(|event| event["attributes"].clone())
        .collect();
    assert_eq!(events.len(), 3, "{events:?}");
    let at_start = &events[0];
    assert_eq!(at_start["available"], true, "{at_start}");
    assert_eq!(at_start["vote"], false, "{at_start}");
    assert_eq!(at_start["log"], "shortlist found=undetermined cut=0.9929252313509408 segments=10500", "{at_start}");
    assert_eq!(at_start["folded_log"], "shortlist found=picked cut=0.3924370344220374 segments=30000", "{at_start}");
    assert_eq!(at_start["records"], "shortlist found=undetermined_apart cut=0.003027506314926154 segments=3300", "{at_start}");
    assert_eq!((at_start["prose"].as_str(), at_start["folded_records"].as_str()), (Some("refused"), Some("refused")), "{at_start}");
    assert_eq!(events[1]["log"], "shortlist found=undetermined cut=0.9929252313509408 segments=9000", "{:?}", events[1]);
    assert_eq!(events[2]["records"], "refused", "{:?}", events[2]);
    assert_eq!(events[2]["log"], "shortlist found=undetermined cut=0.002994983996525924 segments=9000", "{:?}", events[2]);
    assert_eq!(events[2]["folded_log"], "shortlist found=picked cut=0.02763479397457661 segments=30000", "{:?}", events[2]);
}

/// A `locate` whose `found` is read by the undetermined option logs that
/// option's share, and its `found` is one minus it.
#[tokio::test]
async fn a_locate_read_by_the_undetermined_option_logs_its_share() {
    let sink = Arc::new(MemorySink::new());
    let _guard = tracing::subscriber::set_default(
        tracing_subscriber::registry().with(ignis_logging::JsonLayer::new(sink.clone())),
    );
    let body = format!(
        r#"{{"state":{},"questions":{{"q":{{"type":"locate","instructions":"which pod failed on node3","compression":"none"}}}}}}"#,
        log()
    );
    let (status, response) = decide(&qwen4_trellis().app(), &body).await;
    assert_eq!(status, 200, "{response}");
    let lines = located(&sink);
    assert_eq!(lines.len(), 1, "{lines:?}");
    let share = lines[0]["undetermined"].as_f64().expect("the undetermined share");
    let found = response["answers"]["q"]["found"].as_f64().expect("found");
    assert!((found - (1.0 - share)).abs() < 1e-12, "{lines:?} {response}");
    assert_eq!(lines[0]["found"].as_f64(), Some(found));
}
