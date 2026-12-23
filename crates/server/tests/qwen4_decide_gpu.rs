//! GitHub #990: `/v1/decide` on Qwen4-35B-A3B, through the endpoint on a load
//! made the way `main` makes one (`load::prepare_model` then
//! `load::load_model`) under `--profile rtx5090`, vision on.
//!
//! The 27B's numbers say nothing about this model, so the 27B's sets are
//! read again here, through the route a caller uses, and held to what was
//! measured on the model's two files on 2026-12-19
//! (`docs/findings/2026-12-19-qwen4-35b-a3b-answers-v1-decide.md`):
//!
//! - the 144 authored decisions (`fixtures/semif/`) as `choice` questions:
//!   how many are right, and where the answer mass sits
//!   (`ignis_decision_answer_mass`, read off the metrics listener around the
//!   set);
//! - the support-desk taxonomy of `classify_option_ceiling_gpu.rs` at 8 to
//!   256 options: the mass at each width;
//! - the entailment set's twenty `noul` cases (`fixtures/entailment/`): the
//!   ones clear of the line on both files keep their labels ([`GATES`]);
//! - the `number` and `scalar` cases of `decide_number_width_gpu.rs` and
//!   `decide_scalar_gpu.rs`, on a load without a drafter and under each of
//!   the model's two, where they read the same and no draft reaches them;
//! - a `score` over a text;
//! - the canary images (`fixtures/vision_canary/`) under every kind read
//!   from the logits or drawn under a constraint, and the pointing scenes
//!   (`fixtures/pointing/`, 4,096 px) as a `point` and a `box`: the `box` by
//!   the digit chain, the `point` by the attention heads on a served file,
//!   calibrated past these scenes' size (GitHub #1011), and by the chain on
//!   one nobody calibrated (the `.ninfer` source in `IGNIS_QWEN4_DIR`);
//! - what the model does not serve, each refused by its code: a `locate`
//!   over prose (GitHub #1012: refused as a kind its study did not pass on a
//!   served file, as uncalibrated on the `.ninfer` source), a
//!   `box` asked of the heads, a `point` asked of them on an image under the
//!   file's size or on a file nobody calibrated, thinking.
//!
//! Every line a set prints is what the finding records. Under
//! `IGNIS_TEST_QWEN4_EXPERTS=nvfp4` the file is the one whose experts are
//! NVFP4. The routers answer under `undetermined: off`
//! (`decide_arms::recorded_decide`, GitHub #1000), the prompt the finding was
//! measured on, whatever the server's default.
//!
//! Machine-local: CI has neither the model's files nor a card. Explicit GPU
//! profile (ADR 0006): a missing artifact or GPU is a skip outside it, a
//! failure under it.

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
    ModelFamily::Qwen4_35bA3b.model_id()
}

/// The entailment cases asserted: right by at least one logit on both files,
/// the trellis one and the NVFP4 one, on 2026-12-19. Cases 8 and 17 are each
/// right on one file alone, 6 on neither, and 13 on neither as on the 27B.
const GATES: [u32; 16] = [1, 2, 3, 4, 5, 7, 9, 10, 11, 12, 14, 15, 16, 18, 19, 20];

/// The authored decisions read right, at least: 128 of 144 on the trellis
/// file and 130 on the NVFP4 one as measured. Below this the read is broken,
/// not moved.
const AUTHORED_RIGHT: usize = 120;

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

/// `main`'s load of the file under `--profile rtx5090` with `drafter`'s
/// options, no config file read; `None` where the profile allows a skip.
fn load(drafter: &[&str], drafts: &str) -> Option<(Loaded, String)> {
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
    let loaded = match ignis_server::load::prepare_model(&config, &path).and_then(ignis_server::load::load_model) {
        Ok(loaded) => loaded,
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("load {}: {e}", path.display()));
            return None;
        }
    };
    let server = ignis_server::Server::from_active(loaded.model.clone())
        .with_metrics()
        .with_request_timeout(Duration::from_secs(180))
        .with_decide(decide_arms::recorded_decide());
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

/// The 144 authored decisions as `choice` questions: at least
/// [`AUTHORED_RIGHT`] read right, and the declared options hold the answer:
/// at most two decisions with 0.9 of the mass or less, and none with half.
async fn authored_choices(app: &axum::Router, metrics: &axum::Router, what: &str) {
    let rows = authored();
    let before = mass(metrics).await;
    let mut per_class: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
    let (mut right, mut confident, mut confident_right) = (0, 0, 0);
    let mut millis = Vec::new();
    let mut tokens = Vec::new();
    for row in &rows {
        let options: Vec<(String, String)> = row.options.iter().map(|o| (o.id.clone(), o.description.clone())).collect();
        let started = Instant::now();
        let (status, response) = decide(app, choice_body(&row.state, &row.question, &options)).await;
        millis.push(started.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(status, 200, "{}: {response}", row.id);
        let answer = &response["answers"]["q"];
        assert_eq!(answer["type"], "choice", "{}: {response}", row.id);
        assert_eq!(response["usage"]["output_tokens"], 0, "{}: a readout generates nothing: {response}", row.id);
        tokens.push(response["usage"]["input_tokens"].as_f64().expect("a count"));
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
    println!(
        "{what} authored: {right}/{} right, balanced accuracy {balanced:.3}, top p >= 0.9 on {confident} ({confident_right} right), \
         {:.0} ms and {:.0} prompt tokens a decision (medians), mass {mass}",
        rows.len(),
        median(&mut millis),
        median(&mut tokens),
    );
    assert!(right >= AUTHORED_RIGHT, "{what}: {right} of {} authored decisions right, below {AUTHORED_RIGHT}", rows.len());
    assert!(mass.at_most(0.9) <= 2 && mass.at_most(0.5) == 0, "{what}: the declared options lost the answer mass: {mass}");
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
async fn widths(app: &axum::Router, metrics: &axum::Router, what: &str) {
    let all = categories();
    for width in [8, 32, 64, 128, 192, 256] {
        let options: Vec<(String, String)> = all[..width].iter().enumerate().map(|(i, c)| (format!("c{i:03}"), c.clone())).collect();
        let before = mass(metrics).await;
        let (mut asked, mut right) = (0, 0);
        for (text, label) in TICKETS.iter().filter(|(_, label)| *label < width) {
            let (status, response) =
                decide(app, choice_body(&JsonValue::String((*text).to_owned()), "Which queue should handle this support ticket?", &options)).await;
            assert_eq!(status, 200, "width {width}: {response}");
            asked += 1;
            right += usize::from(response["answers"]["q"]["choice"] == format!("c{label:03}"));
        }
        let mass = Mass::between(&before, &mass(metrics).await);
        println!("{what} width {width}: {right}/{asked} as named, mass {mass}");
        assert_eq!(mass.at_most(0.5), 0, "{what}: at {width} options the declared ones lost the answer mass: {mass}");
    }
}

/// The entailment set's cases: [`GATES`] keep their labels. Every case's
/// logit, by its id.
async fn entailment_cases(app: &axum::Router, what: &str) -> JsonValue {
    let fixture = entailment::load_recorded();
    let mut millis = Vec::new();
    let mut right = 0;
    let mut wrong = Vec::new();
    let mut logits = serde_json::Map::new();
    for case in &fixture.cases {
        let started = Instant::now();
        let (status, response) = decide(app, fixture.request_for(&case.state, Some(model())).to_string()).await;
        millis.push(started.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(status, 200, "case {}: {response}", case.id);
        let p = response["answers"][entailment::QUESTION_ID]["noul"].as_f64().expect("a probability");
        let logit = ((p / (1.0 - p)).ln() * 1000.0).round() / 1000.0;
        let ok = (p > 0.5) == case.expected;
        right += usize::from(ok);
        println!("{what} entailment {:2} {:5} p={p:.4} logit={logit:+.3} {} {}", case.id, case.expected, if ok { "ok" } else { "WRONG" }, case.name);
        logits.insert(case.id.to_string(), logit.into());
        if GATES.contains(&case.id) && !ok {
            wrong.push(format!("{} ({}): p(yes)={p:.4}", case.id, case.name));
        }
    }
    println!("{what} entailment: {right}/{} labels, {:.0} ms a decision (median)", fixture.cases.len(), median(&mut millis));
    let logits = JsonValue::Object(logits);
    println!("{what} entailment logits {logits}");
    assert!(wrong.is_empty(), "{what}: a gate case lost its entailment label: {wrong:?}");
    logits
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
async fn numbers(app: &axum::Router, what: &str) -> Vec<JsonValue> {
    let mut wrong = Vec::new();
    let mut answers = Vec::new();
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
                let (status, response) = decide(app, body).await;
                assert_eq!(status, 200, "{name}@{digits}: {response}");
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
        let (status, response) = decide(app, body).await;
        assert_eq!(status, 200, "{name}: {response}");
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
    println!("{what} numbers: {}/{asked} right", asked - wrong.len());
    assert!(wrong.is_empty(), "{what}: a constrained decode misread its evidence: {wrong:?}");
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
async fn score(app: &axum::Router, what: &str) {
    let body = format!(
        r#"{{"model":{},"state":{},"questions":{{"q":{{"type":"score","instructions":"How frustrated is the customer?","criteria":["Calm","Frustrated","Very angry"]}}}}}}"#,
        quoted(model()),
        quoted(COMPLAINT),
    );
    let (status, response) = decide(app, body).await;
    let answer = &response["answers"]["q"];
    println!("{what} score: {status} {} top={:?} {}", answer["score"], top_level(answer), answer["probabilities"]);
    assert_eq!((status, answer["type"].as_str()), (200, Some("score")), "{what}: {response}");
    assert_ne!(top_level(answer), "Calm", "{what}: {response}");
    assert_eq!(response["usage"]["output_tokens"], 0, "{what}: a readout generates nothing: {response}");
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

/// An image as the `state`: the canaries read by a `choice` and two
/// `number`s, each pointing scene's button by a `point` with no `method` —
/// on a `calibrated` file the heads' on these 4,096 px scenes (GitHub #1011),
/// the chain's on another — a `box` by the digit chain, a `box` asked of the
/// heads refused (no file serves one), and a `point` asked of them on a
/// canary, under a calibrated file's size.
async fn images(app: &axum::Router, what: &str, calibrated: bool) {
    let colour = r#"{"type":"choice","instructions":"What colour is the square in the image?","criteria":{"green":"A green square","blue":"A blue square","red":"A red square","yellow":"A yellow square"}}"#;
    let (status, response) = decide(app, image_body(&fixture("vision_canary", "colour.png"), colour)).await;
    let answer = &response["answers"]["q"];
    println!("{what} image colour: {status} {} {} tokens={}", answer["choice"], answer["probabilities"], response["usage"]["input_tokens"]);
    assert_eq!((status, answer["choice"].as_str()), (200, Some("red")), "{what}: {response}");
    for (file, criterion, truth) in [("number.png", "What number is shown in the image?", 47), ("circles.png", "How many circles are in the image?", 3)] {
        let question = format!(r#"{{"type":"number","instructions":{},"digits":2}}"#, quoted(criterion));
        let (status, response) = decide(app, image_body(&fixture("vision_canary", file), &question)).await;
        println!("{what} image {file}: {status} {} for {truth} {}", response["answers"]["q"]["number"], response["answers"]["q"]["digits"]);
        assert_eq!((status, response["answers"]["q"]["number"].as_u64()), (200, Some(truth)), "{what} {file}: {response}");
    }
    let red = fixture("vision_canary", "colour.png");
    for (colour, expected) in [("red", true), ("blue", false)] {
        let question = format!(r#"{{"type":"noul","instructions":"Is the square in the image {colour}?"}}"#);
        let (status, response) = decide(app, image_body(&red, &question)).await;
        let p = response["answers"]["q"]["noul"].as_f64().unwrap_or(f64::NAN);
        println!("{what} image noul {colour}: {status} p={p:.4}");
        assert_eq!((status, p > 0.5), (200, expected), "{what} {colour}: {response}");
    }
    let (status, response) = decide(app, image_body(&fixture("vision_canary", "number.png"), r#"{"type":"scalar","instructions":"What number is shown in the image?"}"#)).await;
    println!("{what} image scalar: {status} {} for 47", response["answers"]["q"]["text"]);
    assert_eq!((status, response["answers"]["q"]["value"].as_f64()), (200, Some(47.0)), "{what}: {response}");
    let circles = r#"{"type":"score","instructions":"How many circles are in the image?","criteria":["One circle","Two circles","Three circles","Four circles"]}"#;
    let (status, response) = decide(app, image_body(&fixture("vision_canary", "circles.png"), circles)).await;
    println!("{what} image score: {status} top={:?} {}", top_level(&response["answers"]["q"]), response["answers"]["q"]["probabilities"]);
    assert_eq!((status, top_level(&response["answers"]["q"]).as_str()), (200, "Three circles"), "{what}: {response}");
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
        let method = if calibrated { "head" } else { "chain" };
        assert_eq!((status, answer["method"].as_str()), (200, Some(method)), "{what} {}: {response}", scene.id);
        assert_eq!(answer["extent"].is_object(), calibrated, "{what} {}: {response}", scene.id);
        assert!(x >= left && x <= right && y >= top && y <= bottom, "{what} {}: the point is off its button: {response}", scene.id);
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
    assert!(iou >= 0.5, "{what}: the box is off its button (IoU {iou:.3}): {response}");
    let small = if calibrated { "image_outside_head_size" } else { "pointing_head_unavailable" };
    for (png, kind, code) in [(&png, "box", "pointing_head_unavailable"), (&red, "point", small)] {
        let question = format!(r#"{{"type":"{kind}","instructions":"click the blue button","method":"head"}}"#);
        let (status, response) = decide(app, image_body(png, &question)).await;
        println!("{what} refusal {kind} head: {status} {}", response["error"]["code"]);
        assert_eq!((status, response["error"]["code"].as_str()), (422, Some(code)), "{what} {kind}: {response}");
    }
}

/// What the model does not serve, each refused by its code: a `locate`
/// over prose, by its kind on a file calibrated for `locate`.
async fn refusals(app: &axum::Router, what: &str, locates: bool) {
    let prose = if locates { "locate_kind_unserved" } else { "locate_uncalibrated" };
    let bodies = [
        (prose, format!(r#"{{"model":{},"state":"Grass is green.\nThe sky is blue.","questions":{{"q":{{"type":"locate","instructions":"Which line says the sky is blue?"}}}}}}"#, quoted(model()))),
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

#[tokio::test]
#[ignore = "GPU profile only: Qwen4-35B-A3B's file, and the card exclusively"]
async fn qwen4_answers_the_questions_read_from_its_logits_or_drawn_under_a_constraint() {
    let Some((loaded, what)) = load(&["--spec-backend", "off"], "off") else { return };
    let app = loaded.app();
    let model = loaded.model.as_ref().expect("the model is only taken by Drop");
    println!("{what} answer labels of one token: {}", model.alphabet.len());
    // What the file under test serves, by its studies (GitHub #1018, #1019),
    // and never from the load under test: the NVFP4 leg loads the served
    // file, which answers a head `point` and a `locate` over logs; the
    // trellis leg loads the `.ninfer` source in `IGNIS_QWEN4_DIR`, whose
    // content nobody calibrated, so the chain answers and a `locate` is
    // refused as uncalibrated.
    let (points, locates) = match ignis_core::flash_next::qwen4_test_experts_nvfp4() {
        true => (true, true),
        false => (false, false),
    };
    refusals(app, &what, locates).await;
    score(app, &what).await;
    authored_choices(app, &loaded.metrics, &what).await;
    widths(app, &loaded.metrics, &what).await;
    assert!(model.media.is_some(), "{what}: the profile's load takes images");
    images(app, &what, points).await;
}

/// The time one constrained decode takes through the route, asked ten times
/// on a load: the median and the spread, in ms. GitHub #996 reads the round
/// that closed a decode by it.
async fn decode_time(app: &axum::Router) -> (f64, f64, f64) {
    let body = format!(
        r#"{{"model":{},"state":{},"questions":{{"q":{{"type":"number","instructions":"How many invoices were rejected?","digits":3}}}}}}"#,
        quoted(model()),
        quoted(BATCH),
    );
    let mut ms = Vec::new();
    for _ in 0..10 {
        let start = Instant::now();
        let (status, response) = decide(app, body.clone()).await;
        ms.push(start.elapsed().as_secs_f64() * 1e3);
        assert_eq!(status, 200, "{response}");
    }
    ms.sort_by(f64::total_cmp);
    (ms[ms.len() / 2], ms[0], ms[ms.len() - 1])
}

/// The constrained decodes and the entailment readouts on a load without a
/// drafter, then under each of the model's two: the same answers, to the
/// last digit of each probability, and no verify round. A readout ends at
/// its prefill, and a constrained decode draws every token under its step's
/// set, which takes no draft, and ends on the round that draws its last
/// token (GitHub #996): until then the round after it, which held no set,
/// ran as a verify round on 14 of the 27 decodes with the MTP head and 19
/// with DFlash2. A chat on the same load runs verify rounds for its few
/// tokens, which is what makes the count a reading.
#[tokio::test]
#[ignore = "GPU profile only: Qwen4-35B-A3B's file, and the card exclusively"]
async fn under_each_drafter_a_decision_reads_as_on_a_load_without_one_and_no_draft_reaches_its_answer() {
    const ROUNDS: &str = "ignis_speculative_rounds_total";
    let window = format!("--{}-spec-draft-tokens", ignis_server::config::field::scope(ModelFamily::Qwen4_35bA3b));
    let mut plain = None;
    let mut verified = Vec::new();
    for (drafter, drafts) in [
        (vec!["--spec-backend", "off"], "off"),
        (vec!["--spec-backend", "mtp"], "mtp"),
        (vec!["--spec-backend", "dflash2", window.as_str(), "7"], "dflash2"),
    ] {
        let Some((loaded, what)) = load(&drafter, drafts) else { return };
        let before = scrape(&loaded.metrics).await;
        let decodes = numbers(loaded.app(), &what).await;
        let decoded = settled(&loaded.metrics, &before, decodes.len() as u64).await;
        let closing = counter(&decoded, ROUNDS) - counter(&before, ROUNDS);
        let readouts = entailment_cases(loaded.app(), &what).await;
        let asked = readouts.as_object().expect("the logits").len() as u64;
        let read = settled(&loaded.metrics, &decoded, asked).await;
        assert_eq!(counter(&read, ROUNDS), counter(&decoded, ROUNDS), "{what}: a readout ran a verify round");
        let (median, low, high) = decode_time(loaded.app()).await;
        println!("{what} one number of three digits, ten times: median {median:.1} ms, {low:.1} to {high:.1}");
        let timed = settled(&loaded.metrics, &read, 10).await;
        let closing = closing + counter(&timed, ROUNDS) - counter(&read, ROUNDS);
        if closing > 0 {
            verified.push(format!("{what}: {closing} verify rounds over {} constrained decodes", decodes.len() + 10));
        }
        let Some(plain) = &plain else {
            plain = Some((decodes, readouts));
            continue;
        };
        assert_eq!(&(decodes, readouts), plain, "{what}: a decision reads otherwise than on a load without a drafter");
        // The counter is this load's: a chat runs verify rounds.
        let chat = format!(r#"{{"model":{},"temperature":0,"enable_thinking":false,"max_tokens":16,"messages":[{{"role":"user","content":"Count from one to ten."}}]}}"#, quoted(model()));
        let (status, text) = send(loaded.app(), "POST", "/v1/chat/completions", Some(chat)).await;
        assert_eq!(status, 200, "{what}: {text}");
        let rounds = counter(&settled(&loaded.metrics, &timed, 1).await, ROUNDS) - counter(&timed, ROUNDS);
        let content: JsonValue = serde_json::from_str(&text).expect("a chat completion");
        println!("{what} verify rounds: {closing} over {} constrained decodes, 0 over {asked} readouts, {rounds} over one chat of 16 tokens: {}", plain.0.len() + 10, content["choices"][0]["message"]["content"]);
        assert!(rounds > 0, "{what}: the chat ran no verify round, so the count proves nothing");
    }
    assert!(verified.is_empty(), "a constrained decode ran a verify round: {verified:?}");
}

/// GitHub #1004: on this model's program the decision temperature moves
/// what a decision reports and never what it answers. One load, its own
/// temperature 2 from the flag scoped to this model, read as it loaded and
/// as the same model read at 2, 1 and 0.5 named
/// (`ActiveModel::with_decision_temperature`): the load's answers are those
/// at 2 named, to the last digit; a `choice` among the first authored
/// decisions short of certain keeps its winner, its confidence falling at 2
/// and rising at 0.5 against 1; each whole `number` keeps its digits, and
/// each digit's share of its step's set short of 1, from the prefill's draw
/// and from the rounds, falls at 2 and rises at 0.5.
#[tokio::test]
#[ignore = "GPU profile only: Qwen4-35B-A3B's file, and the card exclusively"]
async fn a_decision_read_at_a_temperature_keeps_its_answer_and_moves_its_shares() {
    let scoped = format!("--{}-model-decision-temperature", ignis_server::config::field::scope(ModelFamily::Qwen4_35bA3b));
    let Some((loaded, what)) = load(&["--spec-backend", "off", scoped.as_str(), "2"], "off") else { return };
    let active = loaded.model.clone().expect("the model is only taken by Drop");
    assert_eq!(active.decision_temperature, 2.0, "{what}: the load read its own model's temperature");
    let at = |temperature: f64| {
        ignis_server::Server::from_active(active.clone().with_decision_temperature(temperature))
            .with_request_timeout(Duration::from_secs(180))
            .with_decide(decide_arms::recorded_decide())
            .app()
    };
    let apps = [loaded.app().clone(), at(2.0), at(1.0), at(0.5)];

    let mut asked = Vec::new();
    for row in authored().iter().take(24) {
        let options: Vec<(String, String)> = row.options.iter().map(|o| (o.id.clone(), o.description.clone())).collect();
        asked.push(choice_body(&row.state, &row.question, &options));
    }
    for (state, _, criterion, truth) in NUMBERS {
        if truth.fract() == 0.0 && *truth >= 0.0 {
            asked.push(format!(
                r#"{{"model":{},"state":{},"questions":{{"q":{{"type":"number","instructions":{},"digits":{}}}}}}}"#,
                quoted(model()),
                quoted(state),
                quoted(criterion),
                truth.to_string().len(),
            ));
        }
    }
    let (mut choices, mut digits) = (0, 0);
    for body in asked {
        let mut answers = Vec::new();
        for app in &apps {
            let (status, response) = decide(app, body.clone()).await;
            assert_eq!(status, 200, "{what}: {response}");
            answers.push(response["answers"]["q"].clone());
        }
        let [as_loaded, soft, at_1, sharp] = &answers[..] else { unreachable!() };
        assert_eq!(as_loaded, soft, "{what}: the load reads at its own temperature, to the last digit");
        match at_1["type"].as_str() {
            Some("choice") => {
                assert_eq!((&soft["choice"], &sharp["choice"]), (&at_1["choice"], &at_1["choice"]), "{what}: the winner moved: {answers:?}");
                let confidence = |answer: &JsonValue| answer["confidence"].as_f64().expect("a confidence");
                if confidence(at_1) < 0.999 {
                    choices += 1;
                    assert!(confidence(soft) < confidence(at_1) && confidence(at_1) < confidence(sharp), "{what}: {answers:?}");
                }
            }
            Some("number") => {
                assert_eq!((&soft["number"], &sharp["number"]), (&at_1["number"], &at_1["number"]), "{what}: the value moved: {answers:?}");
                let shares = |answer: &JsonValue| -> Vec<f64> {
                    answer["digits"].as_array().expect("digits").iter().map(|d| d["probability"].as_f64().expect("a share")).collect()
                };
                for ((p_1, p_soft), p_sharp) in shares(at_1).into_iter().zip(shares(soft)).zip(shares(sharp)) {
                    if p_1 < 1.0 {
                        digits += 1;
                        assert!(p_soft < p_1 && p_1 < p_sharp, "{what}: a digit at {p_soft} / {p_1} / {p_sharp}: {answers:?}");
                    }
                }
            }
            other => panic!("{what}: {other:?}: {answers:?}"),
        }
    }
    println!("{what} temperature: {choices} choices short of certain and {digits} digits short of 1 moved, every answer kept");
    assert!(choices > 0 && digits > 0, "{what}: nothing short of certain to move: {choices} choices, {digits} digits");
}
