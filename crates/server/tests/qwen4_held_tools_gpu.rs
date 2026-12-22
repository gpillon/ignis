//! GitHub #1008 (spec #997): held tools on Qwen4-35B-A3B, the 27B's held
//! tools GPU leg (`held_tools_gpu.rs`) with this model's arm, through the
//! routes a caller uses, on a load made the way `main` makes one
//! (`load::prepare_model` then `load::load_model`) under `--profile rtx5090`,
//! with each of the model's drafters: its MTP head and DFlash2.
//!
//! On each load, greedy and with thinking off, the 27B's corpus of agent
//! requests (`support/held_tools_corpus.rs`), the cases with thinking left
//! out: on chat completions its strict tools, and on the Responses API its
//! strict tools and its default (a tool sent without `strict`, normalized),
//! over HTTP and over the WebSocket mode; and the cases built to make the
//! model miss sent `strict: false` on chat completions with the operator's
//! switch at `held`, which holds them on this model too. Every call names a
//! declared tool (the named one under a named `tool_choice`), every held
//! call's arguments parse and fit their tool's `parameters` (#608's
//! validator; under the default and the switch the schema as sent, no key
//! it does not declare), no call block is dropped unparsed (the server's own
//! check, `ignis_tool_calls_total{outcome="dropped"}`), a turn beside
//! `response_format` makes a call or an answer valid under its schema, every
//! request is counted as held, every miss is repaired, and the held requests
//! keep their drafts: their verify rounds drafted and committed drafts, read
//! off the metrics. A turn `tool_choice` forces makes a call; one it does
//! not may answer in text, which the hold leaves free (the 27B's corpus
//! expects a call there, a choice of that model's): it is printed, its text,
//! and counted, not failed, and most turns call.
//!
//! Under `IGNIS_TEST_QWEN4_EXPERTS=nvfp4` the file is the one whose experts
//! are NVFP4.
//!
//! Each test goes through every case before it fails: the summary is
//! printed, then the failures listed.
//!
//! Machine-local: CI has neither the model's files nor a card. Explicit GPU
//! profile (ADR 0006): a missing artifact or GPU is a skip outside it, a
//! failure under it.

#![cfg(feature = "cuda")]

#[path = "support/held_tools_corpus.rs"]
mod corpus;

use std::time::{Duration, Instant};

use axum::body::{to_bytes, Body};
use axum::http::Request;
use futures_util::{SinkExt, StreamExt};
use ignis_core::compute::ModelFamily;
use ignis_core::gpu_profile;
use ignis_server::api::ToolArguments;
use serde_json::Value as JsonValue;
use tokio_tungstenite::tungstenite::Message;
use tower::ServiceExt;

use corpus::{Api, Case, Delivered, Expect, Hold};

fn model() -> &'static str {
    ModelFamily::Qwen4_35bA3b.model_id()
}

/// `main`'s load of the file under `--profile rtx5090` with `drafter`'s
/// options, no config file read, and what it is called; `None` where the
/// profile allows a skip.
fn load(drafter: &[&str], drafts: &str) -> Option<(ignis_server::ActiveModel, String)> {
    let path = ignis_core::flash_next::qwen4_test_artifact();
    let file = if ignis_core::flash_next::qwen4_test_experts_nvfp4() { "nvfp4" } else { "trellis" };
    if !path.exists() && gpu_profile::skip_or_fail(&format!("artifact absent: {}", path.display())) {
        return None;
    }
    let mut args: Vec<String> =
        ["--profile", "rtx5090", "--reuse-retained-host", "0", "--model-idle-unload", "0", "--model-loop-guard", "off"]
            .map(String::from)
            .to_vec();
    args.extend(drafter.iter().map(|flag| flag.to_string()));
    let ignis_server::config::ConfigOutcome::Config(config) =
        ignis_server::config::resolve(&args, |_| None).expect("the options resolve")
    else {
        unreachable!("flags without --help are a config")
    };
    let config = ignis_server::config::Config { model: model().to_owned(), model_named: true, ..config };
    match ignis_server::load::prepare_model(&config, &path).and_then(ignis_server::load::load_model) {
        Ok(loaded) => Some((loaded.model, format!("{file}/{drafts}"))),
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("load {}: {e}", path.display()));
            None
        }
    }
}

/// A server over the loaded `model`, metrics on, the operator's switch at
/// `switch`.
fn server(model: &ignis_server::ActiveModel, switch: ToolArguments) -> ignis_server::Server {
    ignis_server::Server::from_active(model.clone())
        .with_metrics()
        .with_request_timeout(Duration::from_secs(600))
        .with_tool_arguments(switch)
}

/// A series' value in the exposition, 0 when absent.
fn value(exposition: &str, series: &str) -> f64 {
    exposition.lines().find_map(|line| line.strip_prefix(series)?.strip_prefix(' ')?.parse().ok()).unwrap_or(0.0)
}

/// What the metrics say, read whole or as the difference across requests.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Counts {
    tool_requests: f64,
    json_requests: f64,
    misses: f64,
    repairs: f64,
    rounds: f64,
    drafted: f64,
    accepted: f64,
    tokens: f64,
    ttft_s: f64,
    duration_s: f64,
    dropped: f64,
}

impl Counts {
    fn read(exposition: &str) -> Self {
        let v = |series: &str| value(exposition, series);
        let both = |family: &str| v(&format!("{family}{{type=\"tool\"}}")) + v(&format!("{family}{{type=\"json_schema\"}}"));
        Counts {
            tool_requests: v("ignis_structured_requests_total{type=\"tool\"}"),
            json_requests: v("ignis_structured_requests_total{type=\"json_schema\"}"),
            misses: both("ignis_structured_misses_total"),
            repairs: both("ignis_structured_repairs_total"),
            rounds: v("ignis_speculative_rounds_total"),
            drafted: v("ignis_speculative_drafted_tokens_total"),
            accepted: v("ignis_speculative_accepted_tokens_total"),
            tokens: v("ignis_generated_tokens_total"),
            ttft_s: v("ignis_request_ttft_seconds_sum"),
            duration_s: v("ignis_request_duration_seconds_sum"),
            dropped: v("ignis_tool_calls_total{outcome=\"dropped\"}"),
        }
    }

    fn since(self, before: Counts) -> Self {
        Counts {
            tool_requests: self.tool_requests - before.tool_requests,
            json_requests: self.json_requests - before.json_requests,
            misses: self.misses - before.misses,
            repairs: self.repairs - before.repairs,
            rounds: self.rounds - before.rounds,
            drafted: self.drafted - before.drafted,
            accepted: self.accepted - before.accepted,
            tokens: self.tokens - before.tokens,
            ttft_s: self.ttft_s - before.ttft_s,
            duration_s: self.duration_s - before.duration_s,
            dropped: self.dropped - before.dropped,
        }
    }
}

const DURATIONS: &str = "ignis_request_duration_seconds_count";

/// The exposition once `requests` requests are recorded and every series
/// [`Counts`] reads has held still for a few reads 10 ms apart: a request's
/// end records its series one at a time.
async fn settled(metrics: &ignis_server::metrics::Metrics, requests: u64) -> String {
    let (mut last, mut still) = (None, 0);
    for _ in 0..3_000 {
        let exposition = metrics.render();
        let counts = Counts::read(&exposition);
        if value(&exposition, DURATIONS) as u64 >= requests {
            still = if last == Some(counts) { still + 1 } else { 0 };
            if still >= 3 {
                return exposition;
            }
        }
        last = Some(counts);
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("{requests} requests never recorded, or their series never held still:\n{}", metrics.render());
}

/// How a request reaches the server.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Wire {
    Http,
    Socket,
}

/// The response to `body` on `path`: over HTTP, or as a `response.create`
/// frame on the WebSocket mode (the terminal event's response).
async fn send(app: &axum::Router, live: Option<&std::net::SocketAddr>, wire: Wire, path: &str, body: String) -> Result<JsonValue, String> {
    match wire {
        Wire::Http => {
            let request = Request::builder().method("POST").uri(path).header("content-type", "application/json").body(Body::from(body)).unwrap();
            let response = app.clone().oneshot(request).await.expect("the router answers");
            let status = response.status().as_u16();
            let text = String::from_utf8_lossy(&to_bytes(response.into_body(), usize::MAX).await.unwrap()).into_owned();
            if status != 200 {
                return Err(format!("{status} {text}"));
            }
            serde_json::from_str(&text).map_err(|e| format!("{e}: {text}"))
        }
        Wire::Socket => {
            let addr = live.expect("a live server");
            let (mut socket, _) = tokio_tungstenite::connect_async(format!("ws://{addr}/v1/responses")).await.map_err(|e| e.to_string())?;
            let frame = body.replacen('{', "{\"type\":\"response.create\",", 1);
            socket.send(Message::Text(frame.into())).await.map_err(|e| e.to_string())?;
            loop {
                // A held call arrives whole at its close: nothing may come for
                // as long as the model writes it.
                let next = tokio::time::timeout(Duration::from_secs(600), socket.next()).await.map_err(|_| "no frame in 600 s".to_owned())?;
                let Some(Ok(Message::Text(text))) = next else { continue };
                let event: JsonValue = serde_json::from_str(&text).map_err(|e| format!("{e}: {text}"))?;
                match event["type"].as_str() {
                    Some("response.completed" | "response.incomplete" | "response.failed") => return Ok(event["response"].clone()),
                    Some("error") => return Err(event.to_string()),
                    _ => {}
                }
            }
        }
    }
}

/// How a turn that calls ends.
fn ends_calling(api: Api) -> &'static str {
    match api {
        Api::Chat => "tool_calls",
        Api::Responses => "completed",
    }
}

/// Whether the held request kept the promise: what its case expects, every
/// call to a declared tool, every held call valid under its tool's schema as
/// sent, the request counted as held once. `switch`: the tools were sent
/// `strict: false` under the switch at `held`, which holds each of them.
fn check(case: &Case, wire: Wire, switch: bool, delivered: &Delivered, counts: &Counts) -> Vec<String> {
    let what = format!("{} ({:?}, {wire:?}{})", case.label, case.api, if switch { ", the switch at held" } else { "" });
    let tools = corpus::declared(case.api, &case.tools_sent(!switch));
    let calls = &delivered.calls;
    let mut failures = Vec::new();
    let forced = case.field.contains("tool_choice");
    if counts.dropped != 0.0 {
        failures.push(format!("{what}: {} call blocks dropped unparsed: {delivered:?}", counts.dropped));
    }
    match case.expect {
        Expect::Call | Expect::Named(_) if calls.is_empty() && forced => failures.push(format!("{what}: no call: {delivered:?}")),
        Expect::Named(name) if calls.iter().any(|call| call.name != name) => failures.push(format!("{what}: a call to another tool than {name}: {calls:?}")),
        Expect::CallOrAnswer if calls.is_empty() => {
            let schema = case.answer_schema().expect("the case's response_format");
            match ignis_grammar::json::Json::parse(&delivered.text) {
                Err(e) => failures.push(format!("{what}: the answer is not JSON ({e}): {delivered:?}")),
                Ok(answer) => {
                    let faults = ignis_grammar::validate::violations(&schema, &answer);
                    if !faults.is_empty() {
                        failures.push(format!("{what}: the answer {:?}: {faults:?}", delivered.text));
                    }
                }
            }
        }
        _ => {}
    }
    if !calls.is_empty() && delivered.end != ends_calling(case.api) {
        failures.push(format!("{what}: a turn that calls ended {}: {delivered:?}", delivered.end));
    }
    for call in calls {
        let Some(tool) = tools.iter().find(|tool| tool.name == call.name) else {
            failures.push(format!("{what}: a call to {}, which the request does not declare", call.name));
            continue;
        };
        if switch || tool.hold != Hold::Free {
            match corpus::faults(&tool.parameters, &call.arguments) {
                None => failures.push(format!("{what}: {}'s arguments are not JSON: {}", call.name, call.arguments)),
                Some(faults) if !faults.is_empty() => failures.push(format!("{what}: {} {}: {faults:?}", call.name, call.arguments)),
                Some(_) => {}
            }
        }
    }
    let counted = match case.counted_as() {
        "tool" => counts.tool_requests,
        _ => counts.json_requests,
    };
    if counted != 1.0 {
        failures.push(format!("{what}: counted {counted} times under type=\"{}\": {counts:?}", case.counted_as()));
    }
    failures
}

/// The corpus' cases this leg serves: thinking left out (the reasoning is
/// free on this model as on the 27B, and long); on the Responses API both
/// wires.
fn served() -> Vec<(Case, Wire)> {
    let mut served = Vec::new();
    for case in corpus::corpus().into_iter().filter(|case| !case.thinking) {
        match case.api {
            Api::Chat => served.push((case, Wire::Http)),
            Api::Responses => {
                served.push((case.clone(), Wire::Http));
                served.push((case, Wire::Socket));
            }
        }
    }
    served
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "GPU profile only: Qwen4-35B-A3B's file, and the card exclusively"]
async fn qwen4_holds_a_strict_tools_call_to_its_schema_with_each_drafter_and_keeps_its_drafts() {
    let window = format!("--{}-spec-draft-tokens", ignis_server::config::field::scope(ModelFamily::Qwen4_35bA3b));
    let mut failures = Vec::new();
    for (drafter, drafts) in [(vec!["--spec-backend", "mtp"], "mtp"), (vec!["--spec-backend", "dflash2", window.as_str(), "7"], "dflash2")] {
        let Some((loaded, what)) = load(&drafter, drafts) else { return };
        let started = Instant::now();
        // The default and its WebSocket listener, then the switch at `held`,
        // patched live on the same server: the metrics are the load's.
        let as_sent = server(&loaded, ToolArguments::AsSent);
        let live = as_sent.clone();
        let (app, metrics) = (as_sent.app(), as_sent.metrics.clone().expect("metrics are on"));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local addr");
        let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
        let serving = tokio::spawn(as_sent.serve_on_until(listener, None, async {
            let _ = stopped.await;
        }));
        let (mut done, mut requests, mut uncalled) = (0u64, 0, 0);
        let first = Counts::read(&metrics.render());
        for (case, wire) in served() {
            let before = Counts::read(&settled(&metrics, done).await);
            let response = send(&app, Some(&addr), wire, case.api.path(), case.body(model(), true, case.max_tokens())).await;
            done += 1;
            let after = Counts::read(&settled(&metrics, done).await);
            let counts = after.since(before);
            match response {
                Ok(response) => {
                    let delivered = Delivered::read(case.api, &response);
                    println!("qwen4 held tools gpu: {what} {} ({:?}, {wire:?}): {} misses, {} tokens: {:?}", case.label, case.api, counts.misses, counts.tokens, delivered.calls);
                    if delivered.calls.is_empty() {
                        println!("  answered without a call: {:?}", delivered.text);
                        uncalled += 1;
                    }
                    failures.extend(check(&case, wire, false, &delivered, &counts));
                }
                Err(e) => failures.push(format!("{what} {} ({:?}, {wire:?}): {e}", case.label, case.api)),
            }
            requests += 1;
        }
        let held = Counts::read(&settled(&metrics, done).await).since(first);
        println!(
            "qwen4 held tools gpu: {what}: {requests} held requests, {} misses, {} repaired; {} verify rounds, {} drafted, {} accepted; {} tokens in {:.1} s of decode",
            held.misses,
            held.repairs,
            held.rounds,
            held.drafted,
            held.accepted,
            held.tokens,
            held.duration_s - held.ttft_s
        );
        if held.misses != held.repairs {
            failures.push(format!("{what}: {} misses, {} repaired: every miss is repaired", held.misses, held.repairs));
        }
        if held.rounds == 0.0 || held.drafted == 0.0 || held.accepted == 0.0 {
            failures.push(format!("{what}: the held requests kept no drafts: {} rounds, {} drafted, {} accepted", held.rounds, held.drafted, held.accepted));
        }
        println!("qwen4 held tools gpu: {what}: {uncalled} of {requests} turns answered without a call");
        if uncalled * 10 > requests {
            failures.push(format!("{what}: {uncalled} of {requests} turns answered without a call"));
        }

        // The cases built to miss, every tool sent `strict: false`, held by
        // the switch.
        live.update_live(|live| live.tool_arguments = ToolArguments::Held);
        for case in corpus::corpus().into_iter().filter(|case| case.api == Api::Chat && !case.bait.is_empty()) {
            let before = Counts::read(&settled(&metrics, done).await);
            let response = send(&app, None, Wire::Http, case.api.path(), case.body(model(), false, case.max_tokens())).await;
            done += 1;
            let counts = Counts::read(&settled(&metrics, done).await).since(before);
            match response {
                Ok(response) => {
                    let delivered = Delivered::read(case.api, &response);
                    println!("qwen4 held tools gpu: {what} {} (the switch at held): {} misses: {:?}", case.label, counts.misses, delivered.calls);
                    if delivered.calls.is_empty() {
                        println!("  answered without a call: {:?}", delivered.text);
                    }
                    failures.extend(check(&case, Wire::Http, true, &delivered, &counts));
                    if counts.misses != counts.repairs {
                        failures.push(format!("{what} {} (the switch at held): {} misses, {} repaired", case.label, counts.misses, counts.repairs));
                    }
                }
                Err(e) => failures.push(format!("{what} {} (the switch at held): {e}", case.label)),
            }
        }
        let _ = stop.send(());
        let _ = serving.await;
        drop((app, live));
        println!("qwen4 held tools gpu: {what}: {} s", started.elapsed().as_secs());
        loaded.shut_down();
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}
