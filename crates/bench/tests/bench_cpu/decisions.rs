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
