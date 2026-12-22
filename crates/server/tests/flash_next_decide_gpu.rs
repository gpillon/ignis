//! GitHub #1007: `/v1/decide` on Flash-Next, through the endpoint on a load
//! made the way `main` makes one (`load::prepare_model` then
//! `load::load_model`) under `--profile rtx5090` with vision on, which the
//! profile leaves off on this model.
//!
//! Flash-Next runs the program Qwen4-35B-A3B runs, whose prefill hands over
//! the last position's logits and whose rounds take a permitted set, so it
//! is asked what Qwen4-35B-A3B was asked in `qwen4_decide_gpu.rs`, and held
//! to what its first run on the RTX 5090 measured, which GitHub #1007's
//! finding records:
//!
//! - the 144 authored decisions (`fixtures/semif/`) as `choice` questions,
//!   under `undetermined: off` (the prompt the other two models were
//!   measured on) and under the server's default, `hidden`: how many are
//!   right, and where the answer mass sits (`ignis_decision_answer_mass`,
//!   read off the metrics listener around the set);
//! - the support-desk taxonomy of `classify_option_ceiling_gpu.rs` at 8 to
//!   256 options: the mass at each width;
//! - the entailment set's twenty `noul` cases (`fixtures/entailment/`): the
//!   ones measured clear of the line keep their labels ([`GATES`]); and the
//!   same twenty reasoned at `medium`, the effort the 27B's template shares
//!   with this one ([`REASONED_RIGHT`]);
//! - the `number` and `scalar` cases of `decide_number_width_gpu.rs` and
//!   `decide_scalar_gpu.rs`;
//! - a `score` over a text;
//! - the canary images (`fixtures/vision_canary/`) under every kind read
//!   from the logits or drawn under a constraint, and the pointing scenes
//!   (`fixtures/pointing/`) as a `point` and a `box`, which the digit chain
//!   answers;
//! - what the model does not serve, each refused by its code: a `locate`, a
//!   `point` or a `box` asked of the heads, thinking;
//! - then on a load drafting with its MTP head, its one drafter, the numbers
//!   and the entailment readouts again: the answers of the load without one,
//!   to the last digit of each probability, and no verify round (GitHub
//!   #996), where a chat on the same load runs some.
//!
//! Every line a set prints is what the finding records, and a set that
//! misses is collected and asserted at the end, so one run prints them all.
//! One test, two loads: each pins Flash-Next's ~38 GB expert pool in host
//! RAM.
//!
//! ```text
//! cargo test -p ignis-server --features cuda --test flash_next_decide_gpu -- --ignored --nocapture --test-threads=1
//! ```
//!
//! On a machine short of host RAM, `IGNIS_MODEL_HOST_MARGIN_BYTES=0` lowers
//! the margin the host plan keeps free beside the load, as it does on a
//! start, and nothing else.
//!
//! Machine-local: CI has neither the model's files nor a card, nor the
//! ~42 GB of host RAM a load needs. Explicit GPU profile (ADR 0006): a
//! missing artifact, companion or GPU is a skip outside it, a failure under
//! it.

#![cfg(feature = "cuda")]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use axum::body::{Body, to_bytes};
use axum::http::Request;
use ignis_core::compute::ModelFamily;
use ignis_core::gpu_profile;
use serde::Deserialize;
use serde_json::Value as JsonValue;
use tower::ServiceExt;

#[path = "support/decide_arms.rs"]
mod decide_arms;
#[path = "support/entailment.rs"]
mod entailment;
#[path = "support/media.rs"]
mod media;

fn model() -> &'static str {
    ModelFamily::FlashNext.model_id()
}

// The floors below are set from the first run, on the RTX 5090 on
// 2026-12-22, which GitHub #1007's finding records.

/// The entailment cases asserted: the ones the first run reads right by at
/// least one logit, by 2.5 or more each. Cases 6 and 8 read yes at +1.125
/// and 13 no at -0.250, under both loads.
const GATES: [u32; 17] = [1, 2, 3, 4, 5, 7, 9, 10, 11, 12, 14, 15, 16, 17, 18, 19, 20];

/// The authored decisions read right under `off`, at least: 137 of 144 as
/// measured, less the five GitHub #999 saw flip between two starts of one
/// file. Below this the read is broken, not moved.
const AUTHORED_RIGHT: usize = 132;

/// The same under the server's default, `hidden`: 136 as measured, less
/// five.
const AUTHORED_RIGHT_HIDDEN: usize = 131;

/// The entailment cases a reasoned decision answers right, at least: 20 as
/// measured at `medium`, less one left for a reasoning sampled from another
/// seed, as `decide_reasoned_gpu.rs` leaves on the other two models; still
/// above the readout's 17.
const REASONED_RIGHT: usize = 19;

/// The seed every reasoning is sampled from (`Server::with_seedless_seed`),
/// the reasoned decision's GPU test's.
const SEED: u64 = 1002;

/// The model loaded: its router under `undetermined: off` and its metrics
/// listener, which the engine's telemetry feeds, and its router under the
/// server's default with a listener of its own, which counts its decisions
/// alone. Dropping it shuts the model down, which releases the card and the
/// host pool before the next load.
struct Loaded {
    app: Option<axum::Router>,
    default: Option<axum::Router>,
    metrics: axum::Router,
    default_metrics: axum::Router,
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
        drop(self.default.take());
        if let Some(model) = self.model.take() {
            model.shut_down();
        }
    }
}

/// `main`'s load of Flash-Next under `--profile rtx5090` with vision on and
/// `drafter`'s options, no config file read, no retained host slot, no KV
/// tier in RAM or on disk; `None` where the profile allows a skip.
fn load(drafter: &[&str], drafts: &str) -> Option<(Loaded, String)> {
    let dir = ignis_artifact::machine_path("IGNIS_FLASH_NEXT_DIR");
    let path = dir.join(ignis_artifact::packer::ARTIFACT_FILE_NAME);
    for needed in [&path, &dir.join(ignis_artifact::packer::VISION_ARTIFACT_FILE_NAME), &dir.join(ignis_artifact::packer::MTP_ARTIFACT_FILE_NAME)] {
        if !needed.exists() && gpu_profile::skip_or_fail(&format!("absent: {}", needed.display())) {
            return None;
        }
    }
    let mut args: Vec<String> = [
        "--profile",
        "rtx5090",
        "--vision-enabled",
        "--reuse-retained-host",
        "0",
        "--reuse-kv-host-pool-bytes",
        "0",
        "--kv-disk-bytes",
        "0",
        "--model-idle-unload",
        "0",
        "--model-loop-guard",
        "off",
    ]
    .map(String::from)
    .to_vec();
    args.extend(drafter.iter().map(|flag| flag.to_string()));
    // The one setting read from the environment: the margin the host plan
    // keeps free beside the load, which an operator lowers on a busy machine
    // as on a start. It moves no answer.
    let margin = |name: &str| (name == "IGNIS_MODEL_HOST_MARGIN_BYTES").then(|| std::env::var(name).ok()).flatten();
    let ignis_server::config::ConfigOutcome::Config(config) =
        ignis_server::config::resolve(&args, margin).expect("the options resolve")
    else {
        unreachable!("flags without --help are a config")
    };
    let config = ignis_server::config::Config { model: model().to_owned(), model_named: true, ..config };
    let loaded = match ignis_server::load::prepare_model(&config, &path).and_then(ignis_server::load::load_model) {
        Ok(loaded) => loaded,
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("load {}: {e}", path.display()));
            return None;
        }
    };
    assert_eq!(loaded.model.family, ModelFamily::FlashNext, "{} is Flash-Next's file", path.display());
    let server = |decide: ignis_server::config::schema::DecideGroup| {
        ignis_server::Server::from_active(loaded.model.clone())
            .with_metrics()
            .with_request_timeout(Duration::from_secs(300))
            .with_seedless_seed(SEED)
            .with_decide(decide)
    };
    // The engine's telemetry feeds the metrics of the server built last (each
    // `with_metrics` replaces the one before), so `off`, whose listener reads
    // the requests and verify rounds a set ran, is built last; a decision's
    // answer mass is counted by the server that answered it.
    let default = server(ignis_server::config::schema::DecideGroup::default());
    let default_metrics = default.metrics_app().expect("metrics are on");
    let off = server(decide_arms::recorded_decide());
    let metrics = off.metrics_app().expect("metrics are on");
    let loaded = Loaded { app: Some(off.app()), default: Some(default.app()), metrics, default_metrics, model: Some(loaded.model) };
    Some((loaded, format!("flash-next/{drafts}")))
}

async fn send(app: &axum::Router, method: &str, path: &str, body: Option<String>) -> (u16, String) {
    let request = Request::builder().method(method).uri(path).header("content-type", "application/json");
    let request = request.body(body.map_or_else(Body::empty, Body::from)).expect("a well-formed request");
    let response = app.clone().oneshot(request).await.expect("the router answers");
    let status = response.status().as_u16();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.expect("a body");
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

async fn decide(app: &axum::Router, body: String) -> (u16, JsonValue) {
    let (status, text) = send(app, "POST", "/v1/decide", Some(body)).await;
    (status, serde_json::from_str(&text).unwrap_or_else(|e| panic!("the response is JSON: {e}\n{text}")))
}

/// `ignis_decision_answer_mass`' buckets as the metrics listener gives them
/// now: cumulative counts by upper bound.
async fn mass(metrics: &axum::Router) -> BTreeMap<String, u64> {
    let (status, text) = send(metrics, "GET", "/metrics", None).await;
    assert_eq!(status, 200, "{text}");
    let mut buckets = BTreeMap::new();
    for line in text.lines().filter(|line| line.starts_with("ignis_decision_answer_mass_bucket")) {
        let bound = line.split("le=\"").nth(1).and_then(|rest| rest.split('"').next()).expect("a bound");
        let count = line.rsplit(' ').next().and_then(|count| count.parse::<f64>().ok()).expect("a count");
        buckets.insert(bound.to_owned(), count as u64);
    }
    buckets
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
/// from `before`: the token and round counters land after the response that
/// moved them, so they are read only once every request's telemetry has.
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

/// The observations between two readings, per bucket, lowest bound first.
struct Mass(Vec<(f64, u64)>);

impl Mass {
    fn between(before: &BTreeMap<String, u64>, after: &BTreeMap<String, u64>) -> Self {
        let mut bounds: Vec<(f64, u64)> = after
            .iter()
            .map(|(bound, count)| {
                let upper = if bound == "+Inf" { f64::INFINITY } else { bound.parse().expect("a bound") };
                (upper, count - before.get(bound).copied().unwrap_or(0))
            })
            .collect();
        bounds.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut below = 0;
        let mut buckets = Vec::new();
        for (upper, cumulative) in bounds {
            buckets.push((upper, cumulative - below));
            below = cumulative;
        }
        Self(buckets)
    }

    /// The observations at or below `bound`, a bucket's own.
    fn at_most(&self, bound: f64) -> u64 {
        self.0.iter().filter(|(upper, _)| *upper <= bound).map(|(_, count)| count).sum()
    }
}

/// `<=bound:count` for each bucket that took an observation.
impl std::fmt::Display for Mass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let taken: Vec<String> = self.0.iter().filter(|(_, count)| *count > 0).map(|(upper, count)| format!("<={upper}:{count}")).collect();
        f.write_str(&taken.join(" "))
    }
}

fn quoted(value: &str) -> String {
    serde_json::to_string(value).expect("a string serializes")
}

/// A `choice` over `options` (`id`, `description`), written out: `json!`
/// sorts an object's keys, and the declared order is an input.
fn choice_body(state: &JsonValue, instructions: &str, options: &[(String, String)]) -> String {
    let criteria: Vec<String> = options.iter().map(|(id, description)| format!("{}:{}", quoted(id), quoted(description))).collect();
    format!(
        r#"{{"model":{},"state":{state},"questions":{{"q":{{"type":"choice","instructions":{},"criteria":{{{}}}}}}}}}"#,
        quoted(model()),
        quoted(instructions),
        criteria.join(","),
    )
}

#[derive(Deserialize)]
struct Row {
    id: String,
    family: String,
    state: JsonValue,
    question: String,
    options: Vec<Opt>,
    label: usize,
}

#[derive(Deserialize)]
struct Opt {
    id: String,
    description: String,
}

fn authored() -> Vec<Row> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures").join("semif").join("authored144.jsonl");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    text.lines().filter(|line| !line.trim().is_empty()).map(|line| serde_json::from_str(line).expect("a fixture row")).collect()
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    values.get(values.len() / 2).copied().unwrap_or(f64::NAN)
}

/// The 144 authored decisions as `choice` questions through `app`: at least
/// `floor` read right, and the declared options hold the answer: at most two
/// decisions with 0.9 of the mass or less, and none with half. Under
/// `hidden` the undetermined share each answer carries is printed beside.
async fn authored_choices(app: &axum::Router, metrics: &axum::Router, what: &str, floor: usize, misses: &mut Vec<String>) {
    let rows = authored();
    let before = mass(metrics).await;
    let mut per_class: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
    let (mut right, mut confident, mut confident_right) = (0, 0, 0);
    let mut millis = Vec::new();
    let mut tokens = Vec::new();
    let mut shares = Vec::new();
    for row in &rows {
        let options: Vec<(String, String)> = row.options.iter().map(|o| (o.id.clone(), o.description.clone())).collect();
        let started = Instant::now();
        let (status, response) = decide(app, choice_body(&row.state, &row.question, &options)).await;
        millis.push(started.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(status, 200, "{what} {}: {response}", row.id);
        let answer = &response["answers"]["q"];
        assert_eq!(answer["type"], "choice", "{what} {}: {response}", row.id);
        assert_eq!(response["usage"]["output_tokens"], 0, "{what} {}: a readout generates nothing: {response}", row.id);
        tokens.push(response["usage"]["input_tokens"].as_f64().expect("a count"));
        if let Some(share) = answer["undetermined"].as_f64() {
            shares.push(share);
        }
        let chosen = answer["choice"].as_str().expect("an option");
        let predicted = row.options.iter().position(|o| o.id == chosen).expect("a declared option");
        let top = answer["probabilities"][chosen].as_f64().expect("a probability");
        let ok = predicted == row.label;
        let class = per_class.entry(row.label).or_insert((0, 0));
        class.1 += 1;
        class.0 += usize::from(ok);
        right += usize::from(ok);
        if top >= 0.9 {
            confident += 1;
            confident_right += usize::from(ok);
        }
        if !ok {
            println!("{what} authored miss {} {} label={} read={chosen} p={top:.3}", row.id, row.family, row.options[row.label].id);
        }
    }
    let balanced = per_class.values().map(|&(hit, total)| hit as f64 / total as f64).sum::<f64>() / per_class.len() as f64;
    let mass = Mass::between(&before, &mass(metrics).await);
    let undetermined = if shares.is_empty() {
        String::new()
    } else {
        let over = shares.iter().filter(|share| **share > 0.5).count();
        format!(", undetermined share mean {:.3}, over 0.5 on {over}", shares.iter().sum::<f64>() / shares.len() as f64)
    };
    println!(
        "{what} authored: {right}/{} right, balanced accuracy {balanced:.3}, top p >= 0.9 on {confident} ({confident_right} right), \
         {:.0} ms and {:.0} prompt tokens a decision (medians), mass {mass}{undetermined}",
        rows.len(),
        median(&mut millis),
        median(&mut tokens),
    );
    if right < floor {
        misses.push(format!("{what}: {right} of {} authored decisions right, below {floor}", rows.len()));
    }
    if mass.at_most(0.9) > 2 || mass.at_most(0.5) > 0 {
        misses.push(format!("{what}: the declared options lost the answer mass: {mass}"));
    }
}

/// `classify_option_ceiling_gpu.rs`'s taxonomy: 16 actions x 16 areas.
fn categories() -> Vec<String> {
    const AREAS: [&str; 16] = [
        "Billing", "Payments", "Account access", "Subscriptions", "Refunds", "Invoicing",
        "Data export", "Integrations", "API access", "Notifications", "Permissions", "Security",
        "Performance", "Mobile app", "Reporting", "Onboarding",
    ];
    const ACTIONS: [&str; 16] = [
        "duplicate charges", "failed transactions", "cancellation requests", "setup help",
        "unexpected behaviour", "missing records", "configuration changes", "upgrade requests",
        "downgrade requests", "access reviews", "outage reports", "data corrections",
        "billing disputes", "renewal questions", "migration help", "compliance requests",
    ];
    ACTIONS.iter().flat_map(|action| AREAS.iter().map(move |area| format!("{area} - {action}"))).collect()
}

/// Its tickets: the text, and the index of the category that takes it.
const TICKETS: &[(&str, usize)] = &[
    ("I was charged twice for the same invoice this month.", 0),
    ("My card payment keeps getting declined at checkout.", 17),
    ("I cannot sign in since I reset my password yesterday.", 34),
    ("Please help me set up the annual plan for my team.", 51),
    ("The refund you issued shows as pending forever, which is not right.", 68),
    ("Three invoices from March are missing from my history.", 85),
    ("I need to change which columns the CSV export includes.", 102),
    ("We would like to upgrade our Salesforce integration tier.", 119),
    ("Two API keys were created for the same service by mistake.", 8),
    ("Notification emails are failing to send to our domain.", 25),
    ("Please cancel the extra admin permission we requested.", 42),
    ("We need help configuring SSO for our security team.", 59),
    ("The mobile app crashes whenever I open the reports tab.", 77),
    ("Dashboards take over a minute to load since this morning.", 12),
    ("Walk me through connecting our first workspace, please.", 63),
    ("Two subscription renewals were billed on the same day.", 3),
];

/// The taxonomy at each width: the declared options hold at least half the
/// mass of every decision. The tickets routed to the category the 27B's test
/// names are printed and not asserted: a wider set holds categories that fit
/// a ticket as well.
async fn widths(app: &axum::Router, metrics: &axum::Router, what: &str, misses: &mut Vec<String>) {
    let all = categories();
    for width in [8, 32, 64, 128, 192, 256] {
        let options: Vec<(String, String)> = all[..width].iter().enumerate().map(|(i, c)| (format!("c{i:03}"), c.clone())).collect();
        let before = mass(metrics).await;
        let (mut asked, mut right) = (0, 0);
        let mut millis = Vec::new();
        for (text, label) in TICKETS.iter().filter(|(_, label)| *label < width) {
            let started = Instant::now();
            let (status, response) =
                decide(app, choice_body(&JsonValue::String((*text).to_owned()), "Which queue should handle this support ticket?", &options)).await;
            millis.push(started.elapsed().as_secs_f64() * 1000.0);
            assert_eq!(status, 200, "{what} width {width}: {response}");
            asked += 1;
            right += usize::from(response["answers"]["q"]["choice"] == format!("c{label:03}"));
        }
        let mass = Mass::between(&before, &mass(metrics).await);
        println!("{what} width {width}: {right}/{asked} as named, mass {mass}, {:.0} ms a decision (median)", median(&mut millis));
        if mass.at_most(0.5) > 0 {
            misses.push(format!("{what}: at {width} options the declared ones lost the answer mass: {mass}"));
        }
    }
}

/// The entailment set's cases: [`GATES`] keep their labels. Every case's
/// logit, by its id.
async fn entailment_cases(app: &axum::Router, what: &str, misses: &mut Vec<String>) -> JsonValue {
    let fixture = entailment::load_recorded();
    let mut millis = Vec::new();
    let mut right = 0;
    let mut logits = serde_json::Map::new();
    for case in &fixture.cases {
        let started = Instant::now();
        let (status, response) = decide(app, fixture.request_for(&case.state, Some(model())).to_string()).await;
        millis.push(started.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(status, 200, "{what} case {}: {response}", case.id);
        let p = response["answers"][entailment::QUESTION_ID]["noul"].as_f64().expect("a probability");
        let logit = ((p / (1.0 - p)).ln() * 1000.0).round() / 1000.0;
        let ok = (p > 0.5) == case.expected;
        right += usize::from(ok);
        println!("{what} entailment {:2} {:5} p={p:.4} logit={logit:+.3} {} {}", case.id, case.expected, if ok { "ok" } else { "WRONG" }, case.name);
        logits.insert(case.id.to_string(), logit.into());
        if GATES.contains(&case.id) && !ok {
            misses.push(format!("{what}: gate case {} ({}) lost its entailment label: p(yes)={p:.4}", case.id, case.name));
        }
    }
    println!("{what} entailment: {right}/{} labels, {:.0} ms a decision (median)", fixture.cases.len(), median(&mut millis));
    let logits = JsonValue::Object(logits);
    println!("{what} entailment logits {logits}");
    logits
}

/// The entailment set asked reasoned at `medium`, the reasoning's text
/// returned: at least [`REASONED_RIGHT`] right.
async fn reasoned_entailment(app: &axum::Router, what: &str, misses: &mut Vec<String>) {
    let fixture = entailment::load_recorded();
    let mut right = 0;
    let mut tokens = Vec::new();
    for case in &fixture.cases {
        let mut body = fixture.request(case, Some(model()));
        body["reasoning_effort"] = serde_json::json!("medium");
        body["include_reasoning"] = serde_json::json!(true);
        let started = Instant::now();
        let (status, response) = decide(app, body.to_string()).await;
        let seconds = started.elapsed().as_secs_f64();
        assert_eq!(status, 200, "{what} reasoned case {}: {response}", case.id);
        let answer = &response["answers"][entailment::QUESTION_ID];
        let p = answer["noul"].as_f64().unwrap_or_else(|| panic!("{what} reasoned case {}: {response}", case.id));
        let reasoned = response["usage"]["output_tokens_details"]["reasoning_tokens"].as_u64().expect("it reasoned");
        let ok = (p > 0.5) == case.expected;
        right += usize::from(ok);
        tokens.push(reasoned);
        println!("{what} reasoned {:2} {:5} p={p:.4} reasoned={reasoned:4} {seconds:5.2}s {}  {}", case.id, case.expected, if ok { "ok" } else { "WRONG" }, case.name);
        if !ok {
            println!("{what} reasoned {:2} reasoning: {}", case.id, answer["reasoning_content"]);
        }
    }
    let mean = tokens.iter().sum::<u64>() as f64 / tokens.len() as f64;
    println!(
        "{what} reasoned right {right}/{} at medium; reasoning tokens mean {mean:.0}, max {}",
        fixture.cases.len(),
        tokens.iter().max().copied().unwrap_or(0)
    );
    if right < REASONED_RIGHT {
        misses.push(format!("{what}: reasoned right on {right} of {}, under {REASONED_RIGHT}", fixture.cases.len()));
    }
}

const COMPLAINT: &str = "Help! My payouts have been failing for 3 days. I've emailed twice and nobody has replied.";
const BATCH: &str = "Our batch job processed 47 invoices today and rejected 128 of them. The average run took 2.5 hours and the account balance moved by -0.75 EUR.";

/// `(evidence, name, criterion, truth)`: the whole ones are asked as a
/// `number` at each width that holds them, every one as a `scalar`.
const NUMBERS: &[(&str, &str, &str, f64)] = &[
    (COMPLAINT, "days", "For how many days have the payouts been failing?", 3.0),
    (COMPLAINT, "emails", "How many emails has the customer sent?", 2.0),
    (BATCH, "invoices", "How many invoices were processed?", 47.0),
    (BATCH, "rejected", "How many invoices were rejected?", 128.0),
    (BATCH, "hours", "How many hours did the average run take?", 2.5),
    (BATCH, "balance", "By how much did the account balance move, in EUR?", -0.75),
];

/// The constrained decodes: every one reads its evidence, which states it
/// literally. Every answer as the route gave it, in the order asked.
async fn numbers(app: &axum::Router, what: &str, misses: &mut Vec<String>) -> Vec<JsonValue> {
    let mut wrong = Vec::new();
    let mut answers = Vec::new();
    let mut millis = Vec::new();
    let mut asked = 0;
    for (state, name, criterion, truth) in NUMBERS {
        if truth.fract() == 0.0 && *truth >= 0.0 {
            for digits in ignis_server::numbers::DIGITS.filter(|digits| *digits as usize >= truth.to_string().len()) {
                let body = format!(
                    r#"{{"model":{},"state":{},"questions":{{"q":{{"type":"number","instructions":{},"digits":{digits}}}}}}}"#,
                    quoted(model()),
                    quoted(state),
                    quoted(criterion),
                );
                let started = Instant::now();
                let (status, response) = decide(app, body).await;
                millis.push(started.elapsed().as_secs_f64() * 1000.0);
                assert_eq!(status, 200, "{what} {name}@{digits}: {response}");
                let answer = &response["answers"]["q"];
                let number = answer["number"].as_u64().expect("a whole number");
                let first = answer["digits"][0]["probability"].as_f64().expect("a probability");
                asked += 1;
                println!("{what} number {name}@{digits}: {number} for {truth} first={first:.3} tokens={}", response["usage"]["output_tokens"]);
                if number as f64 != *truth {
                    wrong.push(format!("{name}@{digits} read {number} for {truth}"));
                }
                answers.push(answer.clone());
            }
        }
        let body = format!(
            r#"{{"model":{},"state":{},"questions":{{"q":{{"type":"scalar","instructions":{}}}}}}}"#,
            quoted(model()),
            quoted(state),
            quoted(criterion),
        );
        let started = Instant::now();
        let (status, response) = decide(app, body).await;
        millis.push(started.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(status, 200, "{what} {name}: {response}");
        let answer = &response["answers"]["q"];
        let value = answer["value"].as_f64().expect("a number");
        asked += 1;
        println!(
            "{what} scalar {name}: {value} ({}) for {truth} unc={:.4} tokens={}",
            answer["text"],
            answer["uncertainty"].as_f64().unwrap_or(f64::NAN),
            response["usage"]["output_tokens"]
        );
        if (value - truth).abs() > 1e-9 {
            wrong.push(format!("{name} read {value} for {truth}"));
        }
        answers.push(answer.clone());
    }
    println!("{what} numbers: {}/{asked} right, {:.0} ms a decode (median)", asked - wrong.len(), median(&mut millis));
    if !wrong.is_empty() {
        misses.push(format!("{what}: a constrained decode misread its evidence: {wrong:?}"));
    }
    answers
}

/// The level of a `score` answer that holds the most probability, as the
/// caller wrote it.
fn top_level(answer: &JsonValue) -> String {
    let probabilities = answer["probabilities"].as_object().expect("the levels' probabilities");
    let (level, _) = probabilities
        .iter()
        .max_by(|a, b| a.1.as_f64().expect("a probability").total_cmp(&b.1.as_f64().expect("a probability")))
        .expect("a level");
    answer["legend"][level].as_str().unwrap_or(level).to_owned()
}

/// A `score` over a text: the complaint is not calm.
async fn score(app: &axum::Router, what: &str, misses: &mut Vec<String>) {
    let body = format!(
        r#"{{"model":{},"state":{},"questions":{{"q":{{"type":"score","instructions":"How frustrated is the customer?","criteria":["Calm","Frustrated","Very angry"]}}}}}}"#,
        quoted(model()),
        quoted(COMPLAINT),
    );
    let (status, response) = decide(app, body).await;
    let answer = &response["answers"]["q"];
    println!("{what} score: {status} {} top={:?} {}", answer["score"], top_level(answer), answer["probabilities"]);
    assert_eq!((status, answer["type"].as_str()), (200, Some("score")), "{what}: {response}");
    assert_eq!(response["usage"]["output_tokens"], 0, "{what}: a readout generates nothing: {response}");
    if top_level(answer) == "Calm" {
        misses.push(format!("{what}: the complaint reads calm: {response}"));
    }
}

fn fixture(set: &str, file: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures").join(set).join(file);
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

/// One question over one image, the image as the whole `state`.
fn image_body(png: &[u8], question: &str) -> String {
    format!(
        r#"{{"model":{},"state":[{{"type":"image_url","image_url":{{"url":{}}}}}],"questions":{{"q":{question}}}}}"#,
        quoted(model()),
        quoted(&media::data_uri(png)),
    )
}

#[derive(Deserialize)]
struct Scenes {
    scenes: Vec<Scene>,
}

#[derive(Deserialize)]
struct Scene {
    id: String,
    image: String,
    blue_box: [f64; 4],
}

/// An image as the `state`: the canaries read by a `choice`, two `number`s,
/// a `noul` each way, a `scalar` and a `score`; each pointing scene's button
/// by a `point` with no `method`, which the digit chain answers, and a `box`;
/// and a `point` and a `box` asked of the heads refused: none is calibrated
/// on this model.
async fn images(app: &axum::Router, what: &str, misses: &mut Vec<String>) {
    let mut wrong = |miss: String| misses.push(format!("{what} image: {miss}"));
    let colour = r#"{"type":"choice","instructions":"What colour is the square in the image?","criteria":{"green":"A green square","blue":"A blue square","red":"A red square","yellow":"A yellow square"}}"#;
    let started = Instant::now();
    let (status, response) = decide(app, image_body(&fixture("vision_canary", "colour.png"), colour)).await;
    let answer = &response["answers"]["q"];
    println!(
        "{what} image colour: {status} {} {} tokens={} in {:.0} ms",
        answer["choice"],
        answer["probabilities"],
        response["usage"]["input_tokens"],
        started.elapsed().as_secs_f64() * 1000.0
    );
    assert_eq!(status, 200, "{what}: {response}");
    if answer["choice"] != "red" {
        wrong(format!("the square read {}", answer["choice"]));
    }
    for (file, criterion, truth) in [("number.png", "What number is shown in the image?", 47), ("circles.png", "How many circles are in the image?", 3)] {
        let question = format!(r#"{{"type":"number","instructions":{},"digits":2}}"#, quoted(criterion));
        let (status, response) = decide(app, image_body(&fixture("vision_canary", file), &question)).await;
        println!("{what} image {file}: {status} {} for {truth} {}", response["answers"]["q"]["number"], response["answers"]["q"]["digits"]);
        assert_eq!(status, 200, "{what} {file}: {response}");
        if response["answers"]["q"]["number"].as_u64() != Some(truth) {
            wrong(format!("{file} read {} for {truth}", response["answers"]["q"]["number"]));
        }
    }
    let red = fixture("vision_canary", "colour.png");
    for (colour, expected) in [("red", true), ("blue", false)] {
        let question = format!(r#"{{"type":"noul","instructions":"Is the square in the image {colour}?"}}"#);
        let (status, response) = decide(app, image_body(&red, &question)).await;
        let p = response["answers"]["q"]["noul"].as_f64().unwrap_or(f64::NAN);
        println!("{what} image noul {colour}: {status} p={p:.4}");
        assert_eq!(status, 200, "{what} {colour}: {response}");
        if (p > 0.5) != expected {
            wrong(format!("{colour}? read p={p:.4}"));
        }
    }
    let (status, response) = decide(app, image_body(&fixture("vision_canary", "number.png"), r#"{"type":"scalar","instructions":"What number is shown in the image?"}"#)).await;
    println!("{what} image scalar: {status} {} for 47", response["answers"]["q"]["text"]);
    assert_eq!(status, 200, "{what}: {response}");
    if response["answers"]["q"]["value"].as_f64() != Some(47.0) {
        wrong(format!("the scalar read {}", response["answers"]["q"]["text"]));
    }
    let circles = r#"{"type":"score","instructions":"How many circles are in the image?","criteria":["One circle","Two circles","Three circles","Four circles"]}"#;
    let (status, response) = decide(app, image_body(&fixture("vision_canary", "circles.png"), circles)).await;
    println!("{what} image score: {status} top={:?} {}", top_level(&response["answers"]["q"]), response["answers"]["q"]["probabilities"]);
    assert_eq!(status, 200, "{what}: {response}");
    if top_level(&response["answers"]["q"]) != "Three circles" {
        wrong(format!("the circles scored {:?}", top_level(&response["answers"]["q"])));
    }
    let scenes: Scenes = serde_json::from_slice(&fixture("pointing", "manifest.json")).expect("the manifest");
    for scene in &scenes.scenes {
        let started = Instant::now();
        let (status, response) = decide(app, image_body(&fixture("pointing", &scene.image), r#"{"type":"point","instructions":"click the blue button"}"#)).await;
        let answer = &response["answers"]["q"];
        let (x, y) = (answer["pixels"]["x"].as_f64().unwrap_or(f64::NAN), answer["pixels"]["y"].as_f64().unwrap_or(f64::NAN));
        let [left, top, right, bottom] = scene.blue_box;
        println!(
            "{what} point {}: {status} ({x}, {y}) in [{left}, {top}, {right}, {bottom}] method={} in {:.0} ms, {} prompt tokens",
            scene.id,
            answer["method"],
            started.elapsed().as_secs_f64() * 1000.0,
            response["usage"]["input_tokens"],
        );
        assert_eq!((status, answer["method"].as_str()), (200, Some("chain")), "{what} {}: {response}", scene.id);
        if !(x >= left && x <= right && y >= top && y <= bottom) {
            wrong(format!("the point on {} is off its button", scene.id));
        }
    }
    // A `box` with no `method` is the chain's too: four axes from one run,
    // over the button it frames.
    let scene = &scenes.scenes[0];
    let png = fixture("pointing", &scene.image);
    let (status, response) = decide(app, image_body(&png, r#"{"type":"box","instructions":"the blue button"}"#)).await;
    let answer = &response["answers"]["q"];
    let side = |name: &str| answer["pixels"][name].as_f64().unwrap_or(f64::NAN);
    let (x0, y0, x1, y1) = (side("x0"), side("y0"), side("x1"), side("y1"));
    let [left, top, right, bottom] = scene.blue_box;
    let shared = (x1.min(right) - x0.max(left)).max(0.0) * (y1.min(bottom) - y0.max(top)).max(0.0);
    let iou = shared / ((x1 - x0) * (y1 - y0) + (right - left) * (bottom - top) - shared);
    println!("{what} box {}: {status} [{x0}, {y0}, {x1}, {y1}] over [{left}, {top}, {right}, {bottom}] IoU {iou:.3} method={}", scene.id, answer["method"]);
    assert_eq!((status, answer["method"].as_str()), (200, Some("chain")), "{what}: {response}");
    if !(iou >= 0.5) {
        wrong(format!("the box is off its button (IoU {iou:.3})"));
    }
    for kind in ["point", "box"] {
        let question = format!(r#"{{"type":"{kind}","instructions":"click the blue button","method":"head"}}"#);
        let (status, response) = decide(app, image_body(&png, &question)).await;
        println!("{what} refusal {kind} head: {status} {}", response["error"]["code"]);
        assert_eq!((status, response["error"]["code"].as_str()), (422, Some("pointing_head_unavailable")), "{what} {kind}: {response}");
    }
}

/// What the model does not serve, each refused by its code.
async fn refusals(app: &axum::Router, what: &str) {
    let bodies = [
        ("locate_uncalibrated", format!(r#"{{"model":{},"state":"Grass is green.\nThe sky is blue.","questions":{{"q":{{"type":"locate","instructions":"Which line says the sky is blue?"}}}}}}"#, quoted(model()))),
        ("thinking_unsupported", format!(r#"{{"model":{},"enable_thinking":true,"state":"The sky is blue.","questions":{{"q":{{"type":"noul","instructions":"Is the sky blue?"}}}}}}"#, quoted(model()))),
    ];
    for (code, body) in bodies {
        let (status, response) = decide(app, body).await;
        println!("{what} refusal: {status} {}", response["error"]["code"]);
        assert_eq!((status, response["error"]["code"].as_str()), (422, Some(code)), "{what}: {response}");
    }
    // Thinking turned off by name is the decision's own rendering.
    let body = format!(r#"{{"model":{},"enable_thinking":false,"state":"The sky is blue.","questions":{{"q":{{"type":"noul","instructions":"Is the sky blue?"}}}}}}"#, quoted(model()));
    let (status, response) = decide(app, body).await;
    assert_eq!((status, response["answers"]["q"]["noul"].as_f64().is_some_and(|p| p > 0.5)), (200, true), "{what}: {response}");
}

/// The constrained decodes, then the entailment readouts, on `loaded`: every
/// answer, and the verify rounds each ran, which must be none.
async fn decodes_and_readouts(loaded: &Loaded, what: &str, misses: &mut Vec<String>) -> (Vec<JsonValue>, JsonValue, String) {
    const ROUNDS: &str = "ignis_speculative_rounds_total";
    let before = scrape(&loaded.metrics).await;
    let decodes = numbers(loaded.app(), what, misses).await;
    let decoded = settled(&loaded.metrics, &before, decodes.len() as u64).await;
    let closing = counter(&decoded, ROUNDS) - counter(&before, ROUNDS);
    let readouts = entailment_cases(loaded.app(), what, misses).await;
    let asked = readouts.as_object().expect("the logits").len() as u64;
    let read = settled(&loaded.metrics, &decoded, asked).await;
    let opened = counter(&read, ROUNDS) - counter(&decoded, ROUNDS);
    println!("{what} verify rounds: {closing} over {} constrained decodes, {opened} over {asked} readouts", decodes.len());
    if closing + opened > 0 {
        misses.push(format!("{what}: {closing} verify rounds over the constrained decodes, {opened} over the readouts"));
    }
    (decodes, readouts, read)
}

/// Flash-Next answers every question read from its logits or drawn under a
/// constraint, refuses what it does not serve, and reads each decision
/// under its MTP head as on a load without it. The sets on the load without
/// a drafter first, then the numbers and the entailment readouts on the
/// head's load.
#[tokio::test]
#[ignore = "GPU profile only: Flash-Next's files, about 42 GB of host RAM, and the card exclusively"]
async fn flash_next_answers_the_decisions_read_from_its_logits_or_drawn_under_a_constraint_alike_under_its_drafter() {
    let mut misses = Vec::new();
    let plain = {
        let Some((loaded, what)) = load(&["--spec-backend", "off"], "off") else { return };
        let app = loaded.app();
        let model = loaded.model.as_ref().expect("the model is only taken by Drop");
        println!("{what} answer labels of one token: {}", model.alphabet.len());
        assert!(model.media.is_some(), "{what}: the load takes images");
        let started = Instant::now();
        refusals(app, &what).await;
        score(app, &what, &mut misses).await;
        let (decodes, readouts, _) = decodes_and_readouts(&loaded, &what, &mut misses).await;
        println!("{what} numbers and entailment in {:.0} s", started.elapsed().as_secs_f64());
        let started = Instant::now();
        authored_choices(app, &loaded.metrics, &what, AUTHORED_RIGHT, &mut misses).await;
        let default = loaded.default.as_ref().expect("the router is only taken by Drop");
        authored_choices(default, &loaded.default_metrics, &format!("{what}/hidden"), AUTHORED_RIGHT_HIDDEN, &mut misses).await;
        println!("{what} authored, twice, in {:.0} s", started.elapsed().as_secs_f64());
        let started = Instant::now();
        widths(app, &loaded.metrics, &what, &mut misses).await;
        println!("{what} widths in {:.0} s", started.elapsed().as_secs_f64());
        let started = Instant::now();
        images(app, &what, &mut misses).await;
        println!("{what} images in {:.0} s", started.elapsed().as_secs_f64());
        let started = Instant::now();
        reasoned_entailment(app, &what, &mut misses).await;
        println!("{what} reasoned in {:.0} s", started.elapsed().as_secs_f64());
        (decodes, readouts)
    };

    let Some((loaded, what)) = load(&["--spec-backend", "mtp"], "mtp") else { return };
    let (decodes, readouts, read) = decodes_and_readouts(&loaded, &what, &mut misses).await;
    if (&decodes, &readouts) != (&plain.0, &plain.1) {
        misses.push(format!("{what}: a decision reads otherwise than on a load without a drafter"));
        println!("{what} without a drafter: {:?}\n{what} with it: {:?}", plain, (&decodes, &readouts));
    }
    // The counter is this load's: a chat runs verify rounds.
    let chat = format!(r#"{{"model":{},"temperature":0,"enable_thinking":false,"max_tokens":16,"messages":[{{"role":"user","content":"Count from one to ten."}}]}}"#, quoted(model()));
    let (status, text) = send(loaded.app(), "POST", "/v1/chat/completions", Some(chat)).await;
    assert_eq!(status, 200, "{what}: {text}");
    let rounds = counter(&settled(&loaded.metrics, &read, 1).await, "ignis_speculative_rounds_total") - counter(&read, "ignis_speculative_rounds_total");
    let content: JsonValue = serde_json::from_str(&text).expect("a chat completion");
    println!("{what} verify rounds over one chat of 16 tokens: {rounds}: {}", content["choices"][0]["message"]["content"]);
    assert!(rounds > 0, "{what}: the chat ran no verify round, so the count proves nothing");
    assert!(misses.is_empty(), "{} misses:\n{}", misses.len(), misses.join("\n"));
}
