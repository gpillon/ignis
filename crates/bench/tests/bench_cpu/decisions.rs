//! The `decisions` scenario end to end (#999, spec #997) over the real HTTP
//! transport against an in-process fake server: the three sets asked under
//! each value of `undetermined`, the table read from what came back, the
//! questions the server does not serve reported as such, and a model that
//! serves no decision told so. CPU-only (ADR 0006): the fake answers what
//! each evidence tells it to (`say=<answer>`, `p=`, `und=`), so the figures
//! the table must read are known.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use ignis_bench::decisions::sets::{Part, Set};
use ignis_bench::decisions::probes::{self, LocateOutcome, PointAsk, PointOutcome};
use ignis_bench::decisions::{self, Options, Orders, Row, Setting, Tally};
use serde_json::{json, Value};

#[derive(Default)]
struct Fake {
    /// Every request refused `400 model_unsupported`.
    unsupported: bool,
    /// A `reasoning_effort` refused `422 thinking_unsupported`; otherwise taken and ignored.
    refuse_effort: bool,
    /// GitHub #1001: a tokenizer that splits `null`, so a constrained decode
    /// under `hidden` or `answer` is refused `422 undetermined_unnameable`.
    splits_null: bool,
    /// GitHub #991: every `noul` read at this share for the answer its
    /// evidence says, whatever its `p=`.
    noul_p: Option<f64>,
    /// GitHub #1021: the image cells from which the heads answer a `point` (`None`: no heads).
    head_cells: Option<u32>,
    /// A `locate` of this kind (`logs`, `records`, `prose`), asked with this
    /// compression (`None`: any), refused by this code.
    refuse_locate: Vec<(&'static str, Option<&'static str>, &'static str)>,
    /// A `records` locate answers with no `found`, as the trellis file's fallback does.
    records_no_found: bool,
    /// A log asked with no `kind` resolves to prose, as `auto` reads a short log.
    auto_reads_logs_as_prose: bool,
    /// Every `locate` fails with a 500.
    locate_500: bool,
    bodies: Mutex<Vec<String>>,
}

type Shared = Arc<Fake>;

fn refuse(status: StatusCode, code: &str) -> Response {
    (status, Json(json!({ "error": { "type": "invalid_request_error", "code": code, "message": format!("refused: {code}") } }))).into_response()
}

/// `key=value` in the evidence, the fake's script.
fn said<'a>(state: &'a str, key: &str) -> Option<&'a str> {
    state.split_whitespace().find_map(|word| word.strip_prefix(key)?.strip_prefix('='))
}

async fn decide(State(fake): State<Shared>, body: String) -> Response {
    fake.bodies.lock().unwrap().push(body.clone());
    tokio::time::sleep(Duration::from_millis(2)).await;
    let request: Value = serde_json::from_str(&body).unwrap();
    if fake.unsupported {
        return refuse(StatusCode::BAD_REQUEST, "model_unsupported");
    }
    if request.get("reasoning_effort").is_some() && fake.refuse_effort {
        return refuse(StatusCode::UNPROCESSABLE_ENTITY, "thinking_unsupported");
    }
    let setting = request["undetermined"].as_str().unwrap_or("off");
    let (id, question) = request["questions"].as_object().unwrap().iter().next().unwrap();
    let kind = question["type"].as_str().unwrap();
    if kind == "locate" {
        return locate(&fake, id, question, &request["state"]);
    }
    // A scene of the pointing set asks its `undetermined` on the question.
    if matches!(kind, "point" | "box") && question.get("undetermined").is_some() {
        return point(&fake, id, kind, question);
    }
    let state = request["state"].as_str().unwrap_or("");
    if state.contains("say=boom") {
        return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": { "code": "internal", "message": "boom" } }))).into_response();
    }
    let constrained = matches!(kind, "number" | "scalar" | "point" | "box");
    if constrained && setting != "off" && fake.splits_null {
        return refuse(StatusCode::UNPROCESSABLE_ENTITY, "undetermined_unnameable");
    }
    let undetermined = (setting != "off").then(|| said(state, "und").map_or(0.05, |u| u.parse::<f64>().unwrap()));
    // GitHub #1001: under `answer` a constrained decode whose "no value"
    // holds more than its digits answers with none.
    let no_value = constrained && setting == "answer" && undetermined.is_some_and(|u| u > 0.5);
    let whole = 1.0 - undetermined.unwrap_or(0.0);
    let mut answer = match kind {
        "noul" => {
            let p: f64 = fake.noul_p.unwrap_or_else(|| said(state, "p").map_or(0.9, |p| p.parse().unwrap()));
            let yes = if said(state, "say") == Some("yes") { p } else { 1.0 - p };
            json!({ "type": "noul", "noul": yes * whole })
        }
        "choice" => {
            let options: Vec<&String> = question["criteria"].as_object().unwrap().keys().collect();
            // `back=<id>` with `backp=`: asked with its options reversed (the
            // first sent is not `first=`), the fake picks that one at that share.
            // The order is read off the body: a JSON map here sorts its keys.
            let sent_first = body.split(r#""criteria":{""#).nth(1).and_then(|rest| rest.split('"').next());
            let reversed = said(state, "first").is_some_and(|first| sent_first != Some(first));
            let (pick, p) = match (reversed, said(state, "back")) {
                (true, Some(back)) => (back, said(state, "backp").unwrap().parse::<f64>().unwrap()),
                _ => (said(state, "say").unwrap(), 0.9),
            };
            let share = |o: &str| if o == pick { p * whole } else { (1.0 - p) * whole / (options.len() - 1) as f64 };
            let probabilities: serde_json::Map<String, Value> = options.iter().map(|o| (o.to_string(), json!(share(o)))).collect();
            let won = setting == "answer" && undetermined.unwrap() > share(pick);
            let (choice, confidence) = if won { (Value::Null, undetermined.unwrap()) } else { (json!(pick), share(pick)) };
            json!({ "type": "choice", "choice": choice, "probabilities": probabilities, "confidence": confidence })
        }
        "number" if no_value => json!({ "type": "number", "number": null }),
        "number" => {
            let n: u64 = said(state, "say").unwrap().parse().unwrap();
            json!({ "type": "number", "number": n, "uncertainty": 0.1, "digits": [{ "digit": n % 10, "probability": 0.9 }] })
        }
        "point" if no_value => json!({ "type": "point", "method": "chain", "pixels": null }),
        "point" => json!({ "type": "point", "method": "chain", "pixels": { "x": 200, "y": 280 }, "normalized": { "x": 390, "y": 729 },
            "uncertainty": { "x": 1.0, "y": 1.0 }, "digits": { "x": [{ "digit": 3, "probability": 0.8 }], "y": [{ "digit": 7, "probability": 0.8 }] } }),
        other => panic!("the fake does not answer a {other}"),
    };
    if let Some(share) = undetermined {
        answer["undetermined"] = json!(share);
    }
    let output_tokens = match (constrained, no_value) {
        (true, true) => 1,
        (true, false) => 2,
        (false, _) => 0,
    };
    Json(json!({ "answers": { id: answer }, "usage": { "input_tokens": 50, "output_tokens": output_tokens } })).into_response()
}

/// A pointing scene's request: the side and the chain's fate are written in
/// its instruction (`side=2048`, `chain=miss`). The heads answer from
/// `head_cells` image cells and never miss.
fn point(fake: &Fake, id: &str, kind: &str, question: &Value) -> Response {
    let instruction = question["instructions"].as_str().unwrap();
    let side: u32 = said(instruction, "side").unwrap().parse().unwrap();
    let cells = (side / 32) * (side / 32);
    let served = fake.head_cells.is_some_and(|from| cells >= from);
    let method = match question["method"].as_str() {
        None if served && kind == "point" => "head",
        None | Some("chain") => "chain",
        Some(_) if kind == "box" => return refuse(StatusCode::UNPROCESSABLE_ENTITY, "pointing_head_unavailable"),
        Some(_) if !served => return refuse(StatusCode::UNPROCESSABLE_ENTITY, "image_outside_head_size"),
        Some(_) => "head",
    };
    let miss = method == "chain" && said(instruction, "chain") == Some("miss");
    let answer = match (kind, miss) {
        ("box", _) => json!({ "type": "box", "method": method, "pixels": { "x0": 100, "y0": 100, "x1": 300, "y1": 300 } }),
        (_, true) => json!({ "type": "point", "method": method, "pixels": { "x": 900, "y": 900 } }),
        _ => json!({ "type": "point", "method": method, "pixels": { "x": 200, "y": 200 }, "region": { "cells": 4, "share": 0.8 } }),
    };
    Json(json!({ "answers": { id: answer }, "usage": { "input_tokens": cells, "output_tokens": 0 } })).into_response()
}

/// A `locate` request: the target is `t=<segment>` in the instruction, `miss`
/// names another segment, and the kind is read off the state's shape.
fn locate(fake: &Fake, id: &str, question: &Value, state: &Value) -> Response {
    if fake.locate_500 {
        return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": { "code": "internal", "message": "boom" } }))).into_response();
    }
    let instruction = question["instructions"].as_str().unwrap();
    let family = match state {
        Value::Array(_) => "records",
        Value::String(_) if instruction.contains("Bridge") => "prose",
        _ => "logs",
    };
    let compression = question["compression"].as_str();
    // The kind the answer resolves: the one named, or `auto`'s reading.
    let family = match question["kind"].as_str() {
        None if family == "logs" && fake.auto_reads_logs_as_prose => "prose",
        _ => family,
    };
    if let Some((_, _, code)) = fake.refuse_locate.iter().find(|(f, c, _)| *f == family && (c.is_none() || *c == compression)) {
        return refuse(StatusCode::UNPROCESSABLE_ENTITY, code);
    }
    let absent = instruction.contains("absent");
    let target: usize = said(instruction, "t").map_or(0, |t| t.parse().unwrap());
    let segment = match (absent, instruction.contains("miss")) {
        (true, _) => Value::Null,
        (false, true) => json!(target + 1),
        (false, false) => json!(target),
    };
    let mut answer = json!({
        "type": "locate", "kind": if family == "logs" { "log" } else { family }, "method": "shortlist",
        "compression": compression.unwrap_or(if family == "logs" { "template_fold" } else { "none" }),
        "segment": segment, "confidence": 0.9, "ranking": [], "pointers": [],
    });
    if !(family == "records" && fake.records_no_found) {
        answer["found"] = json!(if absent { 0.2 } else { 0.95 });
    }
    Json(json!({ "answers": { id: answer }, "usage": { "input_tokens": 100, "output_tokens": 0 } })).into_response()
}

async fn models() -> Json<Value> {
    Json(json!({ "object": "list", "data": [{ "id": "fake-model", "owned_by": "ignis" }] }))
}

async fn config() -> Json<Value> {
    Json(json!({ "decide": { "undetermined": "off", "undetermined_wording": "The evidence does not settle this" } }))
}

struct FakeServer {
    fake: Shared,
    url: String,
    _runtime: tokio::runtime::Runtime,
}

impl FakeServer {
    fn start(fake: Fake) -> Self {
        let fake = Arc::new(fake);
        let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
        let app = Router::new()
            .route("/v1/models", get(models))
            .route("/v1/config", get(config))
            .route("/v1/decide", post(decide))
            .with_state(Arc::clone(&fake));
        let url = runtime.block_on(async move {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = listener.local_addr().unwrap().port();
            tokio::spawn(async move {
                let _ = axum::serve(listener, app).await;
            });
            format!("http://127.0.0.1:{port}")
        });
        Self { fake, url, _runtime: runtime }
    }

    fn bodies(&self) -> Vec<String> {
        self.fake.bodies.lock().unwrap().clone()
    }
}

/// A small copy of the three sets whose evidence scripts the fake: two
/// authored rows (one right), two entailment cases (one right), and five
/// twin pairs, one of each part, the last over two images.
fn fixtures(name: &str, boom: bool) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("ignis-bench-decisions-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    for sub in ["semif", "entailment", "twins/images"] {
        std::fs::create_dir_all(dir.join(sub)).unwrap();
    }
    let options = json!([{ "id": "supported", "description": "The evidence establishes the claim" },
                         { "id": "insufficient", "description": "The evidence does not establish either" },
                         { "id": "contradicted", "description": "The evidence establishes the opposite" }]);
    let rows: Vec<String> = [("r1", "The parcel arrived. say=supported"), ("r2", "say=contradicted")]
        .iter()
        .map(|(id, state)| json!({ "id": id, "family": "f", "state": state, "question": "Assess the claim.", "options": options, "label": 0 }).to_string())
        .collect();
    std::fs::write(dir.join("semif/authored144.jsonl"), rows.join("\n") + "\n").unwrap();
    let entailment = json!({
        "question": { "type": "noul", "instructions": "Does the cited evidence support the claim?", "criteria": { "true": "Yes.", "false": "No." } },
        "cases": [{ "id": 1, "expected": true, "state": "say=yes p=0.95" }, { "id": 2, "expected": true, "state": "say=no p=0.6" }],
    });
    std::fs::write(dir.join("entailment/cases.json"), entailment.to_string()).unwrap();
    let text = |id: &str, part: &str, question: Value, lacking: &str, having: &str, expected: Value| {
        json!({ "id": id, "medium": "text", "part": part, "question": question, "detail": "d",
                "lacking": { "state": lacking, "expected": "undetermined" }, "having": { "state": having, "expected": expected } })
    };
    let scarf = json!({ "type": "choice", "instructions": "Which scarf?", "options": [{ "id": "red", "description": "The red scarf" }, { "id": "green", "description": "The green scarf" }] });
    let mut pairs = vec![
        text("test", "readout", json!({ "type": "noul", "instructions": "Did she pass?" }), "say=yes p=0.6 und=0.8", "say=yes p=0.95 und=0.05", json!(true)),
        text("scarf", "readout", scarf, "say=red und=0.7", "say=green und=0.1", json!("green")),
        text("age", "numeric", json!({ "type": "number", "instructions": "How old?", "digits": 2 }), "say=7 und=0.8", "say=34 und=0.1", json!(34)),
        text("cups", "zero_count", json!({ "type": "number", "instructions": "How many broken?", "digits": 2 }), "say=6 und=0.9", "say=0 und=0.2", json!(0)),
        json!({ "id": "triangle", "medium": "image", "part": "spatial", "question": { "type": "point", "instructions": "Point at the red triangle." },
                "detail": "d", "region": [150, 230, 251, 331],
                "lacking": { "image": "triangle-lacking.png", "expected": "undetermined" },
                "having": { "image": "triangle-having.png", "expected": [150, 230, 251, 331] } }),
    ];
    if boom {
        pairs.push(text("boom", "readout", json!({ "type": "noul", "instructions": "Boom?" }), "say=boom", "say=yes", json!(true)));
    }
    std::fs::write(dir.join("twins/twins.json"), json!({ "about": "a test copy", "pairs": pairs }).to_string()).unwrap();
    for twin in ["lacking", "having"] {
        std::fs::write(dir.join(format!("twins/images/triangle-{twin}.png")), b"\x89PNG not decoded by the fake").unwrap();
    }
    dir
}

/// The scenario's options over `fixtures`, read alone: the tests that reason
/// name their efforts.
fn options(server: &FakeServer, fixtures: std::path::PathBuf) -> Options {
    let mut o = Options::new(&server.url);
    o.fixtures = fixtures;
    o.sets = Set::GRID.to_vec();
    o.efforts = vec![decisions::NO_EFFORT.to_string()];
    o
}

fn t(hits: usize, of: usize) -> Tally {
    Tally { hits, of }
}

#[test]
fn each_set_under_each_value_reads_its_right_answers_its_twins_shares_and_its_confidence() {
    let server = FakeServer::start(Fake::default());
    let report = decisions::run(&options(&server, fixtures("table", false))).unwrap();
    assert_eq!(report.exit_code(), 0, "{:?}", report.voids);
    assert_eq!((report.label.as_str(), report.wording.as_deref()), ("fake-model", Some("The evidence does not settle this")));
    let row = |setting, row| report.row("none", setting, row).unwrap_or_else(|| panic!("{setting:?} {row:?}"));
    // Off: today's decisions. Every unsettled twin is given a value, so none is right.
    assert_eq!(row(Setting::Off, Row::Authored).settled, t(1, 2));
    assert_eq!(row(Setting::Off, Row::Entailment).settled, t(1, 2));
    let readout = row(Setting::Off, Row::Twins(Part::Readout));
    assert_eq!((readout.settled, readout.unsettled_over_line, readout.unsettled_no_value), (t(2, 2), t(0, 0), t(0, 2)));
    for part in [Part::Numeric, Part::ZeroCount, Part::Spatial] {
        assert_eq!(row(Setting::Off, Row::Twins(part)).settled, t(1, 1), "{part:?}");
    }
    assert!(row(Setting::Off, Row::Authored).ms_median.is_some_and(|ms| ms > 0.0));
    assert_eq!(row(Setting::Off, Row::Twins(Part::Numeric)).output_tokens_median, Some(2.0));
    // Hidden: the share over the line where the detail is missing, under it where it is there.
    let hidden = row(Setting::Hidden, Row::Twins(Part::Readout));
    assert_eq!((hidden.settled, hidden.unsettled_over_line), (t(2, 2), t(2, 2)));
    let separation = report.separation_of("none", Setting::Hidden, Part::Readout).unwrap();
    assert_eq!((separation.pairs, separation.separated), (2, 2));
    assert!((separation.lacking_mean.unwrap() - 0.75).abs() < 1e-9 && (separation.having_mean.unwrap() - 0.075).abs() < 1e-9);
    // GitHub #1001: a constrained decode carries its "no value" share, and
    // the count of zero reads 0 under it.
    for (part, lacking, having) in [(Part::Numeric, 0.8, 0.1), (Part::ZeroCount, 0.9, 0.2)] {
        let separation = report.separation_of("none", Setting::Hidden, part).unwrap();
        assert_eq!((separation.pairs, separation.separated), (1, 1), "{part:?}");
        assert!((separation.lacking_mean.unwrap() - lacking).abs() < 1e-9 && (separation.having_mean.unwrap() - having).abs() < 1e-9, "{part:?}");
        let hidden = row(Setting::Hidden, Row::Twins(part));
        assert_eq!((hidden.settled, hidden.unsettled_over_line, hidden.not_served), (t(1, 1), t(1, 1), 0), "{part:?}");
        let answer = row(Setting::Answer, Row::Twins(part));
        assert_eq!((answer.settled, answer.unsettled_no_value), (t(1, 1), t(1, 1)), "{part:?}: no value where the detail is missing");
    }
    // Answer: the option wins the choice that lacks its detail; a noul has no winner.
    let answer = row(Setting::Answer, Row::Twins(Part::Readout));
    assert_eq!((answer.settled, answer.unsettled_no_value), (t(2, 2), t(1, 2)));
    // The confidence: the authored answers at 0.9, one of two right.
    let authored = report.calibration_of("none", Setting::Off, Set::Authored).unwrap();
    assert_eq!((authored.buckets[3], authored.at_least_0_9), (t(1, 2), t(1, 2)));
    // Every request said its value of undetermined, and a choice kept its declared order.
    let bodies = server.bodies();
    assert_eq!(bodies.len(), 1 + 3 * (2 + 2 + 10), "the first decision warms the load, then each question under each value");
    for setting in ["off", "hidden", "answer"] {
        assert_eq!(bodies.iter().filter(|b| b.contains(&format!(r#""undetermined":"{setting}""#))).count(), 14 + usize::from(setting == "off"), "{setting}");
    }
    assert!(bodies.iter().all(|b| !b.contains("reasoning_effort")));
    assert!(bodies.iter().any(|b| b.contains(r#""criteria":{"red":"The red scarf","green":"The green scarf"}"#)));
    assert!(bodies.iter().any(|b| b.starts_with(r#"{"state":[{"type":"image_url","image_url":{"url":"data:image/png;base64,"#)));
    let text = decisions::render(&report);
    for needle in ["run `fake-model`", "\"The evidence does not settle this\"", "twins readout", "twins numeric", "separated", ">=0.9 (wrong)", "2 (1)"] {
        assert!(text.contains(needle), "{needle}:\n{text}");
    }
    assert!(!text.contains("the options' order"), "asked in one order only:\n{text}");
}

#[test]
fn both_orders_ask_each_choice_reversed_and_read_how_much_the_order_weighs() {
    let server = FakeServer::start(Fake::default());
    let mut o = options(&server, fixtures("orders", false));
    o.sets = vec![Set::Authored];
    o.settings = vec![Setting::Off];
    o.orders = Orders::Both;
    o.label = Some("wording-1".to_string());
    let report = decisions::run(&o).unwrap();
    let weight = report.order_weight.iter().find(|w| w.row == Row::Authored).unwrap();
    assert_eq!((weight.choices, weight.winner_changed, weight.right_declared, weight.right_reversed), (2, 0, 1, 1));
    assert_eq!(weight.mean_shift, Some(0.0));
    // The rows read the declared order alone.
    assert_eq!(report.row("none", Setting::Off, Row::Authored).unwrap().settled, t(1, 2));
    let bodies = server.bodies();
    assert!(bodies.iter().any(|b| b.contains(r#""criteria":{"contradicted":"The evidence establishes the opposite","insufficient":"#)));
    let text = decisions::render(&report);
    assert!(text.starts_with("decisions, run `wording-1`: fake-model"), "{text}");
    assert!(text.contains("the options' order"), "{text}");
}

#[test]
fn an_effort_the_server_refuses_reads_not_served_and_one_it_ignores_is_noted() {
    let server = FakeServer::start(Fake { refuse_effort: true, ..Fake::default() });
    let mut o = options(&server, fixtures("effort-refused", false));
    o.sets = vec![Set::Entailment];
    o.settings = vec![Setting::Off];
    o.efforts = vec!["none".to_string(), "low".to_string()];
    let report = decisions::run(&o).unwrap();
    assert_eq!(report.exit_code(), 0);
    let low = report.row("low", Setting::Off, Row::Entailment).unwrap();
    assert_eq!((low.not_served, low.not_served_code.as_deref()), (2, Some("thinking_unsupported")));
    assert_eq!(report.row("none", Setting::Off, Row::Entailment).unwrap().settled, t(1, 2));
    assert!(server.bodies().iter().any(|b| b.contains(r#""undetermined":"off","reasoning_effort":"low","questions""#)));
    assert!(decisions::render(&report).contains("not served (thinking_unsupported)"));

    let server = FakeServer::start(Fake::default());
    let mut o = options(&server, fixtures("effort-ignored", false));
    o.sets = vec![Set::Entailment];
    o.settings = vec![Setting::Off];
    o.efforts = vec!["high".to_string()];
    let report = decisions::run(&o).unwrap();
    assert!(report.notes.iter().any(|n| n.contains("effort high") && n.contains("did not reason")), "{:?}", report.notes);
}

/// GitHub #1001: on a model whose tokenizer splits `null` a constrained
/// decode under `hidden` is refused by its own code, which reads "not
/// served", while its readouts are figures.
#[test]
fn a_model_that_cannot_spell_no_value_reads_not_served_on_its_constrained_twins() {
    let server = FakeServer::start(Fake { splits_null: true, ..Fake::default() });
    let mut o = options(&server, fixtures("splits-null", false));
    o.sets = vec![Set::Twins];
    o.settings = vec![Setting::Hidden];
    let report = decisions::run(&o).unwrap();
    assert_eq!(report.exit_code(), 0);
    for part in [Part::Numeric, Part::ZeroCount, Part::Spatial] {
        let refused = report.row("none", Setting::Hidden, Row::Twins(part)).unwrap();
        assert_eq!((refused.not_served, refused.not_served_code.as_deref()), (2, Some("undetermined_unnameable")), "{part:?}");
    }
    assert_eq!(report.row("none", Setting::Hidden, Row::Twins(Part::Readout)).unwrap().not_served, 0);
    assert!(decisions::render(&report).contains("not served (undetermined_unnameable)"));
}

#[test]
fn a_model_that_serves_no_decision_exits_3_with_no_figure() {
    let server = FakeServer::start(Fake { unsupported: true, ..Fake::default() });
    let mut o = options(&server, fixtures("unsupported", false));
    o.settings = vec![Setting::Off];
    let report = decisions::run(&o).unwrap();
    assert!(report.nothing_served());
    assert_eq!(report.exit_code(), 3);
    let text = decisions::render(&report);
    assert!(text.contains("serves no decision (model_unsupported): no figure"), "{text}");
    assert!(!text.contains("settled right"), "{text}");
}

#[test]
fn a_request_that_fails_voids_the_run_and_the_rest_is_still_read() {
    let server = FakeServer::start(Fake::default());
    let mut o = options(&server, fixtures("void", true));
    o.sets = vec![Set::Twins];
    o.settings = vec![Setting::Off];
    let report = decisions::run(&o).unwrap();
    assert_eq!(report.exit_code(), 1);
    assert_eq!(report.voids.len(), 1, "{:?}", report.voids);
    assert!(report.voids[0].contains("boom/lacking") && report.voids[0].contains("500"), "{:?}", report.voids);
    assert_eq!(report.row("none", Setting::Off, Row::Twins(Part::Readout)).unwrap().settled, t(3, 3));
    assert!(decisions::render(&report).contains("VOID: twins boom/lacking"));
}

/// GitHub #991: the two orders' average, measured and not served. The first
/// row is right at 0.9 as declared and wrong at 0.6 reversed: averaged,
/// supported still wins, at 0.55. The second is wrong at 0.9 in both orders,
/// and so averaged.
#[test]
fn the_two_orders_averaged_are_read_as_an_answer_of_their_own() {
    let server = FakeServer::start(Fake::default());
    let dir = fixtures("averaged", false);
    let declared = json!([{ "id": "supported", "description": "The evidence establishes the claim" },
                         { "id": "insufficient", "description": "The evidence does not establish either" },
                         { "id": "contradicted", "description": "The evidence establishes the opposite" }]);
    let rows: Vec<String> = [("r1", "say=supported first=supported back=insufficient backp=0.6"), ("r2", "say=contradicted")]
        .iter()
        .map(|(id, state)| json!({ "id": id, "family": "f", "state": state, "question": "Assess the claim.", "options": declared, "label": 0 }).to_string())
        .collect();
    std::fs::write(dir.join("semif/authored144.jsonl"), rows.join("\n") + "\n").unwrap();
    let mut o = options(&server, dir);
    o.sets = vec![Set::Authored];
    o.settings = vec![Setting::Off];
    o.orders = Orders::Both;
    let report = decisions::run(&o).unwrap();
    let weight = report.order_weight.iter().find(|w| w.row == Row::Authored).unwrap();
    assert_eq!((weight.choices, weight.winner_changed, weight.right_declared, weight.right_reversed), (2, 1, 1, 0));
    // r1 averaged: supported (0.9 + 0.2) / 2 = 0.55, insufficient 0.325, contradicted 0.125.
    assert_eq!(weight.right_averaged, 1);
    assert_eq!((weight.sure_declared, weight.sure_averaged), (t(1, 2), t(0, 1)));
    let text = decisions::render(&report);
    assert!(text.contains("right averaged"), "{text}");
}

/// GitHub #991: a run read against an earlier one (`--against`): each answer
/// the earlier run gave, its log-odds then and now. Saved and read again
/// (`--from`), with no server, a run gives the same rows and moves.
#[test]
fn a_run_against_an_earlier_one_reads_how_far_each_answer_moved() {
    let dir = fixtures("against", false);
    let entailment_off = |server: &FakeServer| {
        let mut o = options(server, dir.clone());
        o.sets = vec![Set::Entailment];
        o.settings = vec![Setting::Off];
        o
    };
    let before = FakeServer::start(Fake::default());
    let earlier = decisions::run(&entailment_off(&before)).unwrap();
    let saved = dir.join("earlier.json");
    std::fs::write(&saved, serde_json::to_string(&earlier).unwrap()).unwrap();
    // The same questions on a server that reads every noul at 0.5.
    let now = FakeServer::start(Fake { noul_p: Some(0.5), ..Fake::default() });
    let mut o = entailment_off(&now);
    o.against = Some(saved.clone());
    let report = decisions::run(&o).unwrap();
    assert_eq!(report.against.as_deref(), Some("fake-model"));
    let moved = report.moves.iter().find(|m| m.setting == Setting::Off && m.set == Set::Entailment).unwrap();
    // Case 1 was yes at 0.95, log-odds ln 19 = 2.944, and is now 0.5 against
    // 0.5, read no: it moved and changed. Case 2 was no at 0.6, ln 1.5 =
    // 0.405, and is still no, at 0.5.
    assert_eq!((moved.compared, moved.changed), (2, 1));
    // Moved by more than the line, 0.5 in log-odds by default: case 1 alone.
    assert_eq!(moved.moved, 1);
    assert!((moved.mean_move.unwrap() - (2.9444 + 0.4055) / 2.0).abs() < 1e-3, "{moved:?}");
    let largest = &moved.largest[0];
    assert_eq!(largest.id, "1");
    assert!((largest.before - 2.9444).abs() < 1e-3 && largest.now.abs() < 1e-9, "{largest:?}");
    let text = decisions::render(&report);
    assert!(text.contains("against `fake-model`") && text.contains("2.94 -> 0.00") && text.contains("moved >0.5"), "{text}");
    // Read again from its saved form, no server: the same rows and moves.
    let path = dir.join("now.json");
    std::fs::write(&path, serde_json::to_string(&report).unwrap()).unwrap();
    let mut again = Options::new("");
    again.from = Some(path);
    again.against = Some(saved);
    let reread = decisions::from_saved(&again).unwrap();
    assert_eq!((reread.rows.clone(), reread.calibration.clone(), reread.moves.clone()), (report.rows.clone(), report.calibration.clone(), report.moves.clone()));
    assert_eq!(decisions::render(&reread), text);
    // A lower line counts case 2's 0.405 too.
    again.move_line = 0.4;
    let lower = decisions::from_saved(&again).unwrap();
    assert_eq!(lower.moves.iter().find(|m| m.set == Set::Entailment).unwrap().moved, 2);
}

/// `dir`'s entailment set replaced by `cases`, each `[expected, evidence]`.
fn entailment_cases(dir: &std::path::Path, cases: &[(bool, &str)]) {
    let cases: Vec<Value> = cases.iter().enumerate().map(|(i, (expected, state))| json!({ "id": i + 1, "expected": expected, "state": state })).collect();
    let set = json!({
        "question": { "type": "noul", "instructions": "Does the cited evidence support the claim?", "criteria": { "true": "Yes.", "false": "No." } },
        "cases": cases,
    });
    std::fs::write(dir.join("entailment/cases.json"), set.to_string()).unwrap();
}

/// GitHub #991: the readouts read again at other temperatures, their shares
/// tempered as the server tempers them, and the temperature that fits them
/// best. Four cases at 0.9, three of them right: the log loss is least where
/// 0.9 against 0.1 reads 0.75, at a temperature of 2 (ln 3 / ln 9 = 1/2).
#[test]
fn the_readouts_read_at_other_temperatures_and_the_temperature_that_fits_them() {
    let server = FakeServer::start(Fake::default());
    let dir = fixtures("tempered", false);
    entailment_cases(&dir, &[(true, "say=yes p=0.9"), (true, "say=yes p=0.9"), (true, "say=yes p=0.9"), (false, "say=yes p=0.9")]);
    let mut o = options(&server, dir);
    o.sets = vec![Set::Entailment];
    o.settings = vec![Setting::Off, Setting::Hidden];
    o.temperatures = vec![1.0, 2.0];
    let report = decisions::run(&o).unwrap();
    assert_eq!(report.exit_code(), 0, "{:?}", report.voids);
    let fit = report.fit_of("none", Setting::Off).unwrap();
    assert_eq!(fit.answers, 4);
    assert!((fit.temperature - 2.0).abs() < 1e-3, "{fit:?}");
    // -(3 ln 0.9 + ln 0.1) / 4 at 1, -(3 ln 0.75 + ln 0.25) / 4 at 2.
    assert!((fit.log_loss_at_1 - 0.65466).abs() < 1e-4 && (fit.log_loss - 0.56234).abs() < 1e-4, "{fit:?}");
    let at = |setting: Setting, temperature: f64| {
        report.tempered.iter().find(|r| r.setting == setting && r.set == Set::Entailment && r.temperature == temperature).unwrap()
    };
    // At 1 the shares as served: all four at 0.9-0.99, one of them wrong.
    assert_eq!((at(Setting::Off, 1.0).buckets[3], at(Setting::Off, 1.0).at_least_0_9), (t(3, 4), t(3, 4)));
    // At 2, 0.9 against 0.1 reads 0.75: none at 0.9 or more.
    assert_eq!((at(Setting::Off, 2.0).buckets[2], at(Setting::Off, 2.0).at_least_0_9), (t(3, 4), t(0, 0)));
    // Under hidden the option's share is tempered with the rest: yes 0.855,
    // no 0.095 and the option 0.05 read at 2 give yes 0.635.
    assert_eq!(at(Setting::Hidden, 1.0).buckets[2], t(3, 4));
    assert_eq!(at(Setting::Hidden, 2.0).buckets[1], t(3, 4));
    assert!(report.fit_of("none", Setting::Hidden).is_some());
    let text = decisions::render(&report);
    for needle in ["the temperature that fits", "2.00", "read at other temperatures"] {
        assert!(text.contains(needle), "{needle}:\n{text}");
    }
}

/// The tracked sets as the scenario asks them: every question a body, the
/// authored options in the order the row declares them.
#[test]
fn the_tracked_sets_load_as_their_questions() {
    let items = decisions::items(&Options::new("http://unused")).unwrap();
    let count = |set: Set| items.iter().filter(|i| i.set == set).count();
    assert_eq!((count(Set::Authored), count(Set::Entailment), count(Set::Twins)), (144, 20, 120));
    for item in &items {
        let body = decisions::request_body(item, Setting::Hidden, "none", false);
        let value: Value = serde_json::from_str(&body).unwrap_or_else(|e| panic!("{}: {e}", item.id));
        assert_eq!(value["questions"].as_object().unwrap().len(), 1, "{}", item.id);
    }
    let first = items.iter().find(|i| i.set == Set::Authored).unwrap();
    let ids: Vec<String> = first.question.options.iter().map(|o| serde_json::to_string(&o.id).unwrap()).collect();
    let body = decisions::request_body(first, Setting::Off, "none", false);
    let at: Vec<usize> = ids.iter().map(|id| body.find(&format!("{id}:")).unwrap()).collect();
    assert!(at.windows(2).all(|w| w[0] < w[1]), "declared order: {body}");
    let entailment = items.iter().find(|i| i.set == Set::Entailment).unwrap();
    assert!(decisions::request_body(entailment, Setting::Off, "none", false).contains(r#""questions":{"supported":{"type":"noul""#));
}

// ── the pointing scenes and the locate questions (GitHub #1021) ──────────

/// A small copy of the two sets: two scenes at 1,536 px and two at 2,560, one
/// of them a scene the chain misses, and six `locate` cases.
fn probe_fixtures(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("ignis-bench-probes-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    for side in [1536, 2560] {
        let sub = dir.join(format!("pointing/acceptance/{side}"));
        std::fs::create_dir_all(&sub).unwrap();
        let scenes: Vec<Value> = [("rect0000", ""), ("rect0001", " chain=miss")]
            .iter()
            .map(|(id, miss)| {
                std::fs::write(sub.join(format!("{id}.png")), b"\x89PNG not decoded by the fake").unwrap();
                json!({ "id": id, "image": format!("{id}.png"), "blue_box": [100, 100, 300, 300], "instruction": format!("Where is the red rectangle? side={side}{miss}") })
            })
            .collect();
        std::fs::write(sub.join("manifest.json"), json!({ "side": side, "scenes": scenes }).to_string()).unwrap();
    }
    std::fs::create_dir_all(dir.join("locate")).unwrap();
    let log = "09:21 INFO a\n09:21 ERROR b\n09:22 INFO c";
    let case = |id: &str, family: &str, absent: bool, segments: usize, instruction: &str, state: Value| {
        let targets: Vec<usize> = if absent { Vec::new() } else { vec![said(instruction, "t").map_or(0, |t| t.parse().unwrap())] };
        json!({ "id": id, "family": family, "absent": absent, "segments": segments, "instruction": instruction, "state": state, "targets": targets })
    };
    let records = json!([{ "id": 1 }, { "id": 2 }]);
    let cases = json!({ "cases": [
        case("logs-3-present", "logs", false, 3, "Which line? t=1", json!(log)),
        case("logs-3-absent", "logs", true, 3, "Which line? absent", json!(log)),
        case("records-2-present", "records", false, 2, "Which record? t=1 miss", records.clone()),
        case("records-2-absent", "records", true, 2, "Which record? absent", records),
        case("prose-3-present", "prose", false, 3, "Which Bridge sentence? t=2", json!("a\nb\nc")),
        case("prose-3-absent", "prose", true, 3, "Which Bridge town? absent", json!("a\nb\nc")),
    ] });
    std::fs::write(dir.join("locate/acceptance.json"), cases.to_string()).unwrap();
    dir
}

fn probe_options(server: &FakeServer, name: &str) -> Options {
    let mut o = Options::new(&server.url);
    o.fixtures = probe_fixtures(name);
    o.sets = vec![Set::Pointing, Set::Locate];
    o
}

#[test]
fn the_scenes_read_by_size_the_method_that_answered_and_the_heads_hits_beside_the_chains() {
    let server = FakeServer::start(Fake { head_cells: Some(6400), ..Fake::default() });
    let mut o = probe_options(&server, "points");
    o.sets = vec![Set::Pointing];
    let report = decisions::run(&o).unwrap();
    assert_eq!(report.exit_code(), 0, "{:?}", report.voids);
    assert_eq!(report.point_rows.len(), 2);
    let (small, large) = (&report.point_rows[0], &report.point_rows[1]);
    assert_eq!((small.side, small.cells, small.scenes), (1536, 2304, 2));
    // Below the size: the chain answers a default ask, the heads are refused by the file's own code.
    assert_eq!((small.default.methods.get("chain"), small.default.hits), (Some(&2), Tally { hits: 1, of: 2 }));
    assert_eq!(small.head.refusals.get("image_outside_head_size"), Some(&2));
    assert_eq!((small.head.hits.of, small.heads_hits.of), (0, 0));
    assert_eq!((small.box_head.asked, small.box_head.refusals.get("pointing_head_unavailable")), (1, Some(&1)));
    // Above it: the heads answer a default ask and a forced one, and the chain misses a scene they hit.
    assert_eq!((large.side, large.cells), (2560, 6400));
    assert_eq!((large.default.methods.get("head"), large.default.hits), (Some(&2), Tally { hits: 2, of: 2 }));
    assert_eq!((large.head.methods.get("head"), large.head.hits), (Some(&2), Tally { hits: 2, of: 2 }));
    assert_eq!((large.heads_hits, large.chain_on_same), (t(2, 2), t(1, 2)));
    assert!(large.default.ms_median.is_some_and(|ms| ms > 0.0));
    let bodies = server.bodies();
    // The first request warms the load; then each scene's three asks, and a box once a size.
    assert_eq!(bodies.len(), 1 + 2 * (2 * 3 + 1));
    assert!(bodies.iter().all(|b| b.contains(r#""undetermined":"off""#) && b.starts_with(r#"{"state":[{"type":"image_url""#)));
    assert!(bodies.iter().any(|b| b.contains(r#""type":"box""#) && b.contains(r#""method":"head""#)));
    let text = decisions::render(&report);
    for needle in ["== pointing scenes", "head 2/2", "chain 1/2", "2/2 vs 1/2", "refused image_outside_head_size", "refused pointing_head_unavailable", "sets: pointing 4;"] {
        assert!(text.contains(needle), "{needle}:\n{text}");
    }
    assert!(!text.contains("== reasoning effort"), "no grid set asked:\n{text}");
}

#[test]
fn the_locate_questions_read_the_kind_resolved_the_found_on_the_absent_and_each_refusals_code() {
    let server = FakeServer::start(Fake {
        refuse_locate: vec![("prose", None, "kind_unserved"), ("records", Some("template_fold"), "compression_unsupported")],
        records_no_found: true,
        auto_reads_logs_as_prose: true,
        ..Fake::default()
    });
    let report = decisions::run(&probe_options(&server, "locate")).unwrap();
    assert_eq!(report.exit_code(), 0, "{:?}", report.voids);
    let row = |family: &str, kind: Option<&str>, compression: Option<&str>| {
        report
            .locate_rows
            .iter()
            .find(|r| r.family == family && r.asked_kind.as_deref() == kind && r.asked_compression.as_deref() == compression)
            .unwrap_or_else(|| panic!("{family} {kind:?} {compression:?}"))
    };
    let logs = row("logs", Some("log"), None);
    assert_eq!((logs.segments, logs.present, logs.absent), (3, t(1, 1), t(1, 1)));
    assert_eq!(logs.answers.get("log/shortlist/template_fold"), Some(&2));
    assert_eq!((logs.found_present.clone(), logs.found_absent.clone(), logs.no_found), (vec![0.95], vec![0.2], 0));
    assert_eq!(row("logs", Some("log"), Some("none")).answers.get("log/shortlist/none"), Some(&2), "the compression asked comes back as served");
    // Asked with no kind, the short log reads as prose and is refused as prose
    // is: the row names `auto`, and the refusal is the kind's, not the log's.
    let auto = row("logs", None, None);
    assert_eq!((auto.refusals.get("kind_unserved"), auto.present.of), (Some(&2), 0));
    // Records: the target named wrong, no `found` carried; the folded ask refused by its code.
    let records = row("records", Some("records"), None);
    assert_eq!((records.present, records.absent, records.no_found, records.found_absent.len()), (t(0, 1), t(1, 1), 2, 0));
    assert_eq!(records.answers.get("records/shortlist/none"), Some(&2), "the kind resolved, as the answer names it");
    assert_eq!(row("records", Some("records"), Some("template_fold")).refusals.get("compression_unsupported"), Some(&2));
    assert_eq!(row("records", None, None).answers.get("records/shortlist/none"), Some(&2));
    // Prose refused as a kind: a row, not an error.
    let prose = row("prose", Some("prose"), None);
    assert_eq!((prose.refusals.get("kind_unserved"), prose.present.of, prose.failed), (Some(&2), 0, 0));
    assert!(report.voids.is_empty());
    let text = decisions::render(&report);
    for needle in ["== locate questions", "log/shortlist/template_fold x2", "auto default", "log none", "kind_unserved x2", "compression_unsupported x2", "0.200", "0.950"] {
        assert!(text.contains(needle), "{needle}:\n{text}");
    }
    // The kind and the compression asked ride on the request, and `auto` and
    // the default leave them out.
    let bodies = server.bodies();
    assert!(bodies.iter().any(|b| b.contains(r#""kind":"log","compression":"none""#)) && bodies.iter().any(|b| b.contains(r#""compression":"template_fold""#)));
    assert!(bodies.iter().any(|b| b.contains(r#""type":"locate""#) && !b.contains("compression") && !b.contains(r#""kind""#)));
}

#[test]
fn a_model_that_serves_no_decision_is_told_so_on_the_new_sets_too_and_a_failed_locate_voids() {
    let server = FakeServer::start(Fake { unsupported: true, ..Fake::default() });
    let report = decisions::run(&probe_options(&server, "unsupported")).unwrap();
    assert!(report.nothing_served());
    assert_eq!(report.exit_code(), 3);
    assert!(decisions::render(&report).contains("serves no decision (model_unsupported): no figure"));
    let server = FakeServer::start(Fake { locate_500: true, ..Fake::default() });
    let mut o = probe_options(&server, "void");
    o.sets = vec![Set::Locate];
    let report = decisions::run(&o).unwrap();
    assert_eq!(report.exit_code(), 1);
    assert!(report.voids.iter().any(|v| v.contains("locate logs-3-present") && v.contains("500")), "{:?}", report.voids);
}

#[test]
fn a_saved_run_reads_its_new_tables_again() {
    let server = FakeServer::start(Fake { head_cells: Some(6400), ..Fake::default() });
    let report = decisions::run(&probe_options(&server, "saved")).unwrap();
    let path = std::env::temp_dir().join(format!("ignis-bench-probes-saved-{}.json", std::process::id()));
    std::fs::write(&path, serde_json::to_string(&report).unwrap()).unwrap();
    let mut o = Options::new("");
    o.from = Some(path.clone());
    let again = decisions::from_saved(&o).unwrap();
    assert_eq!((again.point_rows, again.locate_rows), (report.point_rows, report.locate_rows));
    let _ = std::fs::remove_file(path);
}

#[test]
fn what_the_server_answers_is_read_as_an_outcome_whatever_its_code() {
    let case = probes::LocateCase {
        id: "x".into(),
        family: "logs".into(),
        absent: true,
        segments: 3,
        instruction: "i".into(),
        state: json!("a\nb\nc"),
        targets: Vec::new(),
    };
    let refused = json!({ "error": { "type": "invalid_request_error", "code": "a_code_nobody_listed", "message": "m" } });
    assert_eq!(probes::classify_locate(&case, 422, &refused), LocateOutcome::Refused { code: "a_code_nobody_listed".into() });
    assert!(matches!(probes::classify_locate(&case, 500, &refused), LocateOutcome::Void { .. }), "a server error is not a refusal");
    assert!(matches!(probes::classify_locate(&case, 422, &json!({})), LocateOutcome::Void { .. }), "no code, no refusal");
    let failed = json!({ "answers": { "q": { "type": "error", "code": "context_exceeded", "message": "m" } } });
    assert!(matches!(probes::classify_locate(&case, 200, &failed), LocateOutcome::Failed { .. }));
    // Nothing named below the cut is the right answer to an absent question, and a wrong one to a present.
    let nothing = json!({ "answers": { "q": { "type": "locate", "kind": "log", "method": "shortlist", "compression": "none", "found": 0.1, "segment": null } } });
    let LocateOutcome::Answered { right, found, segment, .. } = probes::classify_locate(&case, 200, &nothing) else { panic!() };
    assert_eq!((right, found, segment), (true, Some(0.1), None));
    let present = probes::LocateCase { absent: false, targets: vec![1], ..case };
    let LocateOutcome::Answered { right, .. } = probes::classify_locate(&present, 200, &nothing) else { panic!() };
    assert!(!right);
    let scene = probes::Scene { id: "1/x".into(), side: 1536, cells: 2304, image: String::new(), region: [0.0, 0.0, 10.0, 10.0], instruction: "i".into() };
    let outside = json!({ "error": { "code": "image_outside_head_size", "message": "m" } });
    assert_eq!(probes::classify_point(&scene, PointAsk::Head, 422, &outside, 0.5), PointOutcome::Refused { code: "image_outside_head_size".into() });
    let inside = json!({ "answers": { "q": { "type": "point", "pixels": { "x": 10, "y": 0 } } } });
    assert!(matches!(probes::classify_point(&scene, PointAsk::Default, 200, &inside, 0.5), PointOutcome::Answered { hit: true, .. }));
}

/// The tracked sets as the scenario asks them: scenes under and over each
/// served size (2,048 px for the NVFP4 file, 2,560 for the trellis file), and
/// the `locate` questions of every kind at several lengths, present and absent.
#[test]
fn the_tracked_scenes_and_locate_questions_load_and_straddle_the_served_sizes() {
    let fixtures = decisions::sets::default_fixtures();
    let scenes = probes::scenes(&fixtures).unwrap();
    let sides: Vec<u32> = scenes.iter().map(|s| s.side).collect();
    assert_eq!(scenes.len(), 12);
    assert!(sides.windows(2).all(|w| w[0] <= w[1]), "smallest first: {sides:?}");
    let cells: std::collections::BTreeSet<u32> = scenes.iter().map(|s| s.cells).collect();
    assert_eq!(cells.into_iter().collect::<Vec<_>>(), vec![2304, 4096, 6400, 9216]);
    for scene in &scenes {
        assert!(scene.image.starts_with("data:image/png;base64,"), "{}", scene.id);
        let [x0, y0, x1, y1] = scene.region;
        assert!(x0 < x1 && y0 < y1 && x1 <= f64::from(scene.side) && y1 <= f64::from(scene.side), "{}", scene.id);
        let body: Value = serde_json::from_str(&probes::point_body(scene, PointAsk::Head)).unwrap();
        assert_eq!(body["questions"]["q"]["method"], "head");
    }
    let cases = probes::locate_cases(&fixtures).unwrap();
    for family in ["logs", "records", "prose"] {
        let of: Vec<&probes::LocateCase> = cases.iter().filter(|c| c.family == family).collect();
        assert!(of.iter().any(|c| c.absent) && of.iter().any(|c| !c.absent), "{family}: present and absent");
        let lengths: std::collections::BTreeSet<usize> = of.iter().map(|c| c.segments).collect();
        assert!(family == "prose" || lengths.len() >= 3, "{family}: {lengths:?}");
    }
    for case in &cases {
        let segments = match &case.state {
            Value::Array(a) => a.len(),
            Value::String(s) => s.split('\n').count(),
            other => panic!("{}: a state of {other}", case.id),
        };
        assert_eq!(segments, case.segments, "{}", case.id);
        let asks = probes::asks(&case.family);
        assert_eq!(asks.iter().filter(|ask| ask.kind.is_none()).count(), 1, "{}: one ask by `auto`", case.id);
        for ask in asks {
            let body: Value = serde_json::from_str(&probes::locate_body(case, *ask)).unwrap();
            assert_eq!(body["questions"]["q"]["type"], "locate");
            assert_eq!(body["questions"]["q"].get("kind").and_then(Value::as_str), ask.kind);
            assert_eq!(body["questions"]["q"].get("compression").and_then(Value::as_str), ask.compression);
        }
    }
}
