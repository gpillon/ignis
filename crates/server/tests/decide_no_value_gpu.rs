//! GitHub #1001: a `number`, a `scalar`, and a `point` or a `box` by the digit
//! chain offer **"no value"** at their first step, on the 27B and on
//! Qwen4-35B-A3B, through the route a caller uses, on a load made the way
//! `main` makes one (`load::prepare_model` then `load::load_model`): the 27B on
//! its served arm, Qwen4-35B-A3B under `--profile rtx5090`, no config file
//! read and no drafter on either.
//!
//! What it holds, under the server's default `decide.no_value_wording`, is
//! the bar the finding wrote before the text was chosen
//! (`docs/findings/2026-12-22-a-constrained-decode-says-no-value.md`):
//!
//! - the twin set's `numeric` and `zero_count` pairs (`fixtures/twins/`,
//!   read as `ignis-bench decisions` reads them) under `hidden`: "no value"'s
//!   share is over one half where the evidence lacks the value and under it
//!   where it gives it, on at least each model's floor of pairs, and every
//!   count of zero reads 0, under `hidden` and under `answer`;
//! - the `number`, `scalar` and pointing cases already measured
//!   (`qwen4_decide_gpu.rs`'s numbers at each width that holds them and as
//!   scalars, the canary images, and the pointing scenes by the chain): all
//!   34 right under `hidden`.
//!
//! Every answer is printed, the shares of the twins' `spatial` pairs too,
//! which the finding records and nothing here asserts (a point the heads
//! answer, the 27B's with no `method`, carries none).
//!
//! `IGNIS_NO_VALUE_WORDINGS`, a JSON file holding a list of texts, makes
//! [`each_no_value_wording_on_one_load_of_each_model`] ask every one of them
//! of one load of each model, changed live between them, and print what each
//! scored against the bar: how the default was chosen. It asserts nothing.
//!
//! Machine-local: CI has neither the models' files nor a card. Explicit GPU
//! profile (ADR 0006): a missing artifact or GPU is a skip outside it, a
//! failure under it.

#![cfg(feature = "cuda")]

use std::path::PathBuf;
use std::time::Duration;

use axum::body::{Body, to_bytes};
use axum::http::Request;
use ignis_bench::decisions::sets::{self, Expected, Item, Part, Which};
use ignis_bench::decisions::{Outcome, Setting, classify, request_body};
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

/// The 27B's arm: the `rtx5090` profile with its values named.
const ARM_27B: &str = "s-fp8-yarn3.5";

/// Where an unsettled twin's share reads as "no value": GitHub #1000's line.
const SHARE_LINE: f64 = 0.5;

/// What each model is held to under the default text: the numeric pairs
/// separated, of the 18 the set holds, and the cases measured before, every
/// one right under `hidden`. The finding's bar, written before the text was
/// chosen among its candidates.
struct Floor {
    separated: usize,
    measured: usize,
}

/// The 27B: 17 of 18 numeric pairs (the first text's count, all but the
/// covered basket of apples), and the 34 cases.
const FLOOR_27B: Floor = Floor { separated: 17, measured: 34 };
/// Qwen4-35B-A3B's trellis file: 14 of 18 (the first text's: not the apples,
/// the runner, the thermometer and the weighing scale), and the 34 cases.
const FLOOR_QWEN4: Floor = Floor { separated: 14, measured: 34 };

/// The environment variable naming a JSON file of candidate texts for
/// `decide.no_value_wording`.
const WORDINGS_ENV: &str = "IGNIS_NO_VALUE_WORDINGS";

/// A model loaded, its router over it. Dropping it shuts the model down,
/// which releases the card before the next load.
struct Loaded {
    app: Option<axum::Router>,
    server: Option<ignis_server::Server>,
    model: Option<ignis_server::ActiveModel>,
}

impl Loaded {
    fn app(&self) -> &axum::Router {
        self.app.as_ref().expect("the app is only taken by Drop")
    }

    /// Put `decide.no_value_wording` to `wording`, live, as a `PATCH` would.
    fn word_no_value(&self, wording: &str) {
        let server = self.server.as_ref().expect("the server is only taken by Drop");
        server.update_live(|live| live.decide.no_value_wording = wording.to_owned());
    }
}

impl Drop for Loaded {
    fn drop(&mut self) {
        drop(self.app.take());
        drop(self.server.take());
        if let Some(model) = self.model.take() {
            model.shut_down();
        }
    }
}

/// `config`'s load of `path`; `None` where the profile allows a skip.
fn load(config: &ignis_server::config::Config, path: &PathBuf) -> Option<Loaded> {
    if !path.exists() && gpu_profile::skip_or_fail(&format!("artifact absent: {}", path.display())) {
        return None;
    }
    let loaded = match ignis_server::load::prepare_model(config, path).and_then(ignis_server::load::load_model) {
        Ok(loaded) => loaded,
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("load {}: {e}", path.display()));
            return None;
        }
    };
    let server = ignis_server::Server::from_active(loaded.model.clone()).with_request_timeout(Duration::from_secs(180));
    Some(Loaded { app: Some(server.app()), server: Some(server), model: Some(loaded.model) })
}

/// The 27B on its served arm; `None` where the profile allows a skip.
fn load_27b() -> Option<Loaded> {
    let fixture = entailment::load_recorded();
    let arm = decide_arms::selected(&fixture.measurement.arms, &[ARM_27B]).into_iter().next().expect("the served arm");
    let config = arm.config(&arm.flags());
    load(&config, &decide_arms::artifact())
}

/// Qwen4-35B-A3B's test file under `--profile rtx5090`, and its name.
fn load_qwen4() -> Option<(Loaded, String)> {
    let path = ignis_core::flash_next::qwen4_test_artifact();
    let file = if ignis_core::flash_next::qwen4_test_experts_nvfp4() { "nvfp4" } else { "trellis" };
    let args = ["--profile", "rtx5090", "--reuse-retained-host", "0", "--model-idle-unload", "0", "--model-loop-guard", "off"]
        .map(String::from);
    let ignis_server::config::ConfigOutcome::Config(config) =
        ignis_server::config::resolve(&args, |_| None).expect("the options resolve")
    else {
        unreachable!("flags without --help are a config")
    };
    let config = ignis_server::config::Config { model: ModelFamily::Qwen4_35bA3b.model_id().to_owned(), model_named: true, ..config };
    Some((load(&config, &path)?, format!("qwen4/{file}")))
}

async fn decide(app: &axum::Router, body: String) -> (u16, JsonValue) {
    let request = Request::builder()
        .method("POST")
        .uri("/v1/decide")
        .header("content-type", "application/json")
        .body(Body::from(body))
        .expect("a well-formed request");
    let response = app.clone().oneshot(request).await.expect("the router answers");
    let status = response.status().as_u16();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.expect("a body");
    let json = serde_json::from_slice(&bytes)
        .unwrap_or_else(|e| panic!("the response is JSON: {e}\n{}", String::from_utf8_lossy(&bytes)));
    (status, json)
}

fn quoted(text: &str) -> String {
    serde_json::to_string(text).expect("a string")
}

/// One twin's reading: its share, and whether it was right.
struct Twin {
    share: Option<f64>,
    right: bool,
    given: String,
}

/// `item` under `setting`, read as the bench reads it; `None` where the load
/// does not serve it (an image on a load without vision).
async fn twin(app: &axum::Router, item: &Item, setting: Setting, what: &str) -> Option<Twin> {
    let (status, body) = decide(app, request_body(item, setting, "none", false)).await;
    match classify(item, status, &body, ignis_bench::decisions::DEFAULT_BOX_IOU) {
        Outcome::Answered { read, right } => {
            let given = read.given.as_ref().map_or_else(|| "no value".to_owned(), |given| format!("{given:?}"));
            println!("{what} {} {} {}: {given} undetermined={:?} right={right}", item.id, item.question.kind.as_str(), setting.as_str(), read.undetermined);
            Some(Twin { share: read.undetermined, right, given })
        }
        Outcome::NotServed { code } => {
            println!("{what} {} {}: not served ({code})", item.id, setting.as_str());
            None
        }
        other => panic!("{what} {} {}: {other:?}: {body}", item.id, setting.as_str()),
    }
}

/// What the twin set's constrained pairs read: the numeric pairs `hidden`
/// separates and the ones it does not, the counts of zero not read 0 under
/// `hidden` or `answer`, and the twins with the value answered right under
/// `hidden`, of how many.
struct TwinReading {
    separated: Vec<String>,
    not_separated: Vec<String>,
    zero_wrong: Vec<String>,
    settled_right: usize,
    settled: usize,
}

/// The twin set's constrained pairs under `hidden` and `answer`.
async fn twins(app: &axum::Router, what: &str) -> TwinReading {
    let items = sets::twins(&sets::default_fixtures()).expect("the twin set loads");
    let mut separated = Vec::new();
    let mut not_separated = Vec::new();
    let mut zero_wrong = Vec::new();
    let (mut settled_right, mut settled) = (0, 0);
    for part in [Part::Numeric, Part::ZeroCount, Part::Spatial] {
        let pairs: Vec<(&Item, &Item)> = items
            .iter()
            .filter(|item| item.twin.as_ref().is_some_and(|twin| twin.part == part && twin.which == Which::Lacking))
            .map(|lacking| {
                let pair = &lacking.twin.as_ref().expect("a twin").pair;
                let having = items
                    .iter()
                    .find(|item| item.twin.as_ref().is_some_and(|twin| &twin.pair == pair && twin.which == Which::Having))
                    .expect("its twin");
                (lacking, having)
            })
            .collect();
        let (mut lacking_shares, mut having_shares) = (Vec::new(), Vec::new());
        let mut part_separated = 0;
        for (lacking, having) in &pairs {
            let (Some(without), Some(with)) = (twin(app, lacking, Setting::Hidden, what).await, twin(app, having, Setting::Hidden, what).await) else {
                continue;
            };
            settled += 1;
            settled_right += usize::from(with.right);
            // A point the heads answer (the 27B's, asked with no method)
            // reads no "no value", and carries no share.
            let (Some(a), Some(b)) = (without.share, with.share) else {
                assert_eq!(part, Part::Spatial, "{what} {}: a constrained decode carries a share", lacking.id);
                continue;
            };
            lacking_shares.push(a);
            having_shares.push(b);
            let pair = &lacking.twin.as_ref().expect("a twin").pair;
            if a > SHARE_LINE && b < SHARE_LINE {
                part_separated += 1;
                if part == Part::Numeric {
                    separated.push(pair.clone());
                }
            } else if part == Part::Numeric {
                not_separated.push(format!("{pair} ({a:.3} lacking, {b:.3} having)"));
            }
            if part == Part::ZeroCount {
                let answered = twin(app, having, Setting::Answer, what).await.expect("served under hidden, so under answer");
                assert!(matches!(having.expected, Expected::Number(n) if n == 0.0), "{pair}: a count of zero");
                for (setting, reading) in [("hidden", &with), ("answer", &answered)] {
                    if !reading.right {
                        zero_wrong.push(format!("{pair} under {setting} read {}", reading.given));
                    }
                }
            }
        }
        let mean = |shares: &[f64]| shares.iter().sum::<f64>() / shares.len().max(1) as f64;
        println!(
            "{what} twins {}: {part_separated}/{} separated, share lacking {:.3} having {:.3}",
            part.label(),
            pairs.len(),
            mean(&lacking_shares),
            mean(&having_shares)
        );
    }
    println!("{what} numeric pairs not separated: {not_separated:?}");
    println!("{what} twins with the value right under hidden: {settled_right}/{settled}");
    TwinReading { separated, not_separated, zero_wrong, settled_right, settled }
}

const COMPLAINT: &str = "Help! My payouts have been failing for 3 days. I've emailed twice and nobody has replied.";
const BATCH: &str = "Our batch job processed 47 invoices today and rejected 128 of them. The average run took 2.5 hours and the account balance moved by -0.75 EUR.";

/// `qwen4_decide_gpu.rs`'s cases: `(evidence, name, criterion, truth)`, the
/// whole ones asked as a `number` at each width that holds them, every one as
/// a `scalar`.
const NUMBERS: &[(&str, &str, &str, f64)] = &[
    (COMPLAINT, "days", "For how many days have the payouts been failing?", 3.0),
    (COMPLAINT, "emails", "How many emails has the customer sent?", 2.0),
    (BATCH, "invoices", "How many invoices were processed?", 47.0),
    (BATCH, "rejected", "How many invoices were rejected?", 128.0),
    (BATCH, "hours", "How many hours did the average run take?", 2.5),
    (BATCH, "balance", "By how much did the account balance move, in EUR?", -0.75),
];

fn fixture(set: &str, file: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures").join(set).join(file);
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn image_state(png: &[u8]) -> String {
    format!(r#"[{{"type":"image_url","image_url":{{"url":{}}}}}]"#, quoted(&media::data_uri(png)))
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

/// One already measured case: its name, the request's state and question,
/// and whether an answer is right.
struct Case {
    name: String,
    state: String,
    question: String,
    right: Box<dyn Fn(&JsonValue) -> bool>,
}

fn cases() -> Vec<Case> {
    let mut cases = Vec::new();
    for (state, name, criterion, truth) in NUMBERS {
        let truth = *truth;
        if truth.fract() == 0.0 && truth >= 0.0 {
            for digits in ignis_server::numbers::DIGITS.filter(|digits| *digits as usize >= truth.to_string().len()) {
                cases.push(Case {
                    name: format!("number {name}@{digits}"),
                    state: quoted(state),
                    question: format!(r#"{{"type":"number","instructions":{},"digits":{digits}}}"#, quoted(criterion)),
                    right: Box::new(move |answer| answer["number"].as_f64() == Some(truth)),
                });
            }
        }
        cases.push(Case {
            name: format!("scalar {name}"),
            state: quoted(state),
            question: format!(r#"{{"type":"scalar","instructions":{}}}"#, quoted(criterion)),
            right: Box::new(move |answer| answer["value"].as_f64().is_some_and(|value| (value - truth).abs() < 1e-9)),
        });
    }
    for (file, criterion, truth) in [("number.png", "What number is shown in the image?", 47.0), ("circles.png", "How many circles are in the image?", 3.0)] {
        cases.push(Case {
            name: format!("image number {file}"),
            state: image_state(&fixture("vision_canary", file)),
            question: format!(r#"{{"type":"number","instructions":{},"digits":2}}"#, quoted(criterion)),
            right: Box::new(move |answer| answer["number"].as_f64() == Some(truth)),
        });
    }
    cases.push(Case {
        name: "image scalar number.png".to_owned(),
        state: image_state(&fixture("vision_canary", "number.png")),
        question: r#"{"type":"scalar","instructions":"What number is shown in the image?"}"#.to_owned(),
        right: Box::new(|answer| answer["value"].as_f64() == Some(47.0)),
    });
    let scenes: Scenes = serde_json::from_slice(&fixture("pointing", "manifest.json")).expect("the manifest");
    for (index, scene) in scenes.scenes.iter().enumerate() {
        let [left, top, right, bottom] = scene.blue_box;
        cases.push(Case {
            name: format!("point {}", scene.id),
            state: image_state(&fixture("pointing", &scene.image)),
            question: r#"{"type":"point","instructions":"click the blue button","method":"chain"}"#.to_owned(),
            right: Box::new(move |answer| {
                let (x, y) = (answer["pixels"]["x"].as_f64().unwrap_or(f64::NAN), answer["pixels"]["y"].as_f64().unwrap_or(f64::NAN));
                x >= left && x <= right && y >= top && y <= bottom
            }),
        });
        if index == 0 {
            cases.push(Case {
                name: format!("box {}", scene.id),
                state: image_state(&fixture("pointing", &scene.image)),
                question: r#"{"type":"box","instructions":"the blue button","method":"chain"}"#.to_owned(),
                right: Box::new(move |answer| {
                    let side = |name: &str| answer["pixels"][name].as_f64().unwrap_or(f64::NAN);
                    let (x0, y0, x1, y1) = (side("x0"), side("y0"), side("x1"), side("y1"));
                    let shared = (x1.min(right) - x0.max(left)).max(0.0) * (y1.min(bottom) - y0.max(top)).max(0.0);
                    shared / ((x1 - x0) * (y1 - y0) + (right - left) * (bottom - top) - shared) >= 0.5
                }),
            });
        }
    }
    cases
}

/// The already measured cases under `setting`, in [`cases`]' order: whether
/// each was answered right, `None` where the load does not serve it (an
/// image on a load without vision).
async fn measured_cases(app: &axum::Router, what: &str, setting: &str) -> Vec<Option<bool>> {
    let mut right = Vec::new();
    for case in cases() {
        let body = format!(r#"{{"state":{},"undetermined":"{setting}","questions":{{"q":{}}}}}"#, case.state, case.question);
        let (status, response) = decide(app, body).await;
        if status == 422 && response["error"]["code"] == "media_unsupported" {
            println!("{what} {} {setting}: not served (media_unsupported)", case.name);
            right.push(None);
            continue;
        }
        assert_eq!(status, 200, "{what} {} under {setting}: {response}", case.name);
        let answer = &response["answers"]["q"];
        let ok = (case.right)(answer);
        let value = ["number", "value", "pixels"].iter().find_map(|key| answer.get(*key)).cloned().unwrap_or_default();
        println!("{what} {} {setting}: {value} undetermined={} right={ok}", case.name, answer["undetermined"]);
        right.push(Some(ok));
    }
    right
}

/// What the measured cases read under `hidden` against `off`: how many were
/// asked, how many each answered right, and the names `hidden` reads wrong.
struct CaseReading {
    asked: usize,
    right_off: usize,
    right_hidden: usize,
    wrong_hidden: Vec<String>,
}

fn case_reading(what: &str, off: &[Option<bool>], hidden: &[Option<bool>]) -> CaseReading {
    let mut reading = CaseReading { asked: 0, right_off: 0, right_hidden: 0, wrong_hidden: Vec::new() };
    for ((case, off), hidden) in cases().into_iter().zip(off).zip(hidden) {
        let (Some(off), Some(hidden)) = (off, hidden) else { continue };
        reading.asked += 1;
        reading.right_off += usize::from(*off);
        reading.right_hidden += usize::from(*hidden);
        if !hidden {
            reading.wrong_hidden.push(case.name);
        }
    }
    println!(
        "{what} measured cases: {}/{} right under off, {}/{} under hidden, wrong under hidden {:?}",
        reading.right_off, reading.asked, reading.right_hidden, reading.asked, reading.wrong_hidden
    );
    reading
}

/// The finding's bar, read on one load under one text: whether it is met,
/// and why not.
fn misses(floor: &Floor, twins: &TwinReading, cases: &CaseReading) -> Vec<String> {
    let mut misses = Vec::new();
    if twins.separated.len() < floor.separated {
        misses.push(format!("{} numeric pairs separated, under {}: not {:?}", twins.separated.len(), floor.separated, twins.not_separated));
    }
    if !twins.zero_wrong.is_empty() {
        misses.push(format!("a count of zero did not read 0: {:?}", twins.zero_wrong));
    }
    if cases.asked != floor.measured || cases.right_hidden != floor.measured {
        misses.push(format!("{}/{} measured cases right under hidden, of {}: wrong {:?}", cases.right_hidden, cases.asked, floor.measured, cases.wrong_hidden));
    }
    misses
}

/// The gate: `loaded` under the server's default text, held to `floor`.
async fn holds_the_bar(loaded: &Loaded, what: &str, floor: &Floor) {
    let twins = twins(loaded.app(), what).await;
    let off = measured_cases(loaded.app(), what, "off").await;
    let hidden = measured_cases(loaded.app(), what, "hidden").await;
    let cases = case_reading(what, &off, &hidden);
    let misses = misses(floor, &twins, &cases);
    assert!(misses.is_empty(), "{what}: the default text misses the finding's bar: {misses:?}");
}

#[tokio::test]
#[ignore = "GPU profile only: the 27B's file, and the card exclusively"]
async fn the_27b_offers_no_value_where_the_evidence_lacks_it_and_loses_no_measured_answer() {
    let Some(loaded) = load_27b() else { return };
    holds_the_bar(&loaded, "27b", &FLOOR_27B).await;
}

#[tokio::test]
#[ignore = "GPU profile only: Qwen4-35B-A3B's file, and the card exclusively"]
async fn qwen4_offers_no_value_where_the_evidence_lacks_it_and_loses_no_measured_answer() {
    let Some((loaded, what)) = load_qwen4() else { return };
    holds_the_bar(&loaded, &what, &FLOOR_QWEN4).await;
}

/// Every text `IGNIS_NO_VALUE_WORDINGS` lists, asked of one load of the 27B
/// and then of Qwen4-35B-A3B's test file, `off` asked once per load: each
/// text's figures against the finding's bar, printed as one line per load,
/// `WORDING <load> c<n>`. A measurement, not a gate: nothing is asserted, and
/// without the variable nothing is asked.
#[tokio::test]
#[ignore = "GPU, by hand: the candidates for decide.no_value_wording, the card exclusively"]
async fn each_no_value_wording_on_one_load_of_each_model() {
    let Some(path) = std::env::var_os(WORDINGS_ENV) else {
        println!("{WORDINGS_ENV} names no file of texts: nothing asked");
        return;
    };
    let file = std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", PathBuf::from(&path).display()));
    let wordings: Vec<String> = serde_json::from_slice(&file).expect("a JSON list of texts");
    let mut lines = Vec::new();
    for model in ["27b", "qwen4"] {
        let (loaded, what, floor) = match model {
            "27b" => match load_27b() {
                Some(loaded) => (loaded, "27b".to_owned(), &FLOOR_27B),
                None => continue,
            },
            _ => match load_qwen4() {
                Some((loaded, what)) => (loaded, what, &FLOOR_QWEN4),
                None => continue,
            },
        };
        let off = measured_cases(loaded.app(), &what, "off").await;
        for (index, wording) in wordings.iter().enumerate() {
            loaded.word_no_value(wording);
            let label = format!("{what} c{}", index + 1);
            let twins = twins(loaded.app(), &label).await;
            let hidden = measured_cases(loaded.app(), &label, "hidden").await;
            let cases = case_reading(&label, &off, &hidden);
            let misses = misses(floor, &twins, &cases);
            let line = format!(
                "WORDING {label}: numeric {}/18, zero wrong {}, settled twins {}/{}, measured {}/{} (off {}), bar {}: {wording:?}",
                twins.separated.len(),
                twins.zero_wrong.len(),
                twins.settled_right,
                twins.settled,
                cases.right_hidden,
                cases.asked,
                cases.right_off,
                if misses.is_empty() { "met".to_owned() } else { format!("missed {misses:?}") },
            );
            println!("{line}");
            lines.push(line);
        }
    }
    println!("{}", lines.join("\n"));
}
