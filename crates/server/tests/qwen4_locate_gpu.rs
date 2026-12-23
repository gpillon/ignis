//! GitHub #1012: a `locate` on Qwen4-35B-A3B, through the endpoint on a load
//! made the way `main` makes one (`load::prepare_model` then
//! `load::load_model`) under `--profile rtx5090`, on each of its two served
//! files, held to the floors its study judged it by (GitHub #1019,
//! `docs/findings/2026-12-23-qwen4-35b-a3b-locate-with-a-found-rule-measured-on-it.md`)
//! on questions no study read.
//!
//! **The questions** (`fixtures/locate/qwen4-fresh.json.gz`) were made with
//! the locate sets' tool (`tools/locate-sets`), seeds no study used, by
//! `tools/locate-sets/qwen4_fresh_set.py` (`generate.py`'s log and record makers,
//! seed 20261243; `locate_found.log_hosts`, 20261244: two logs of 3,000
//! lines, two of 10,500 and one of 30,000, six asked events each, their
//! removed twins and three written-absent questions each;
//! `zd_records.build`, 20261245: arrays of 1,000 and 3,300 records of each
//! kind, four targets and two absent values each): each state once, a
//! removed twin as the lines it changes. The first set, seeds 20261240 to
//! 20261242, was read once with the host's retained slots off, and is not
//! read again (the finding has its figures).
//!
//! **The load is the server's default** but for its idle unload and loop
//! guard: with the host's retained slots on, every question over a state
//! claims the prefix its content-free baseline keeps, the reading the study
//! measured. With them off each question reads its whole prompt, another
//! reading of the heads, several times slower.
//!
//! **What is asked**, for each kind the loaded file serves, by its
//! calibration's route: a log read whole over the logs of 3,000 and 10,500
//! lines (its served length) and the short logs; a log folded over every
//! log, to 30,000 lines, and the short logs; records, where the file serves
//! them (the trellis file: the NVFP4 file's missed here and are refused),
//! over every array, to 3,300, and the short records. One request per
//! state, all its questions in it, as a caller asks several of one text.
//!
//! **The floors**, registered before this test first ran (the finding's
//! "Held on fresh questions" section): the study's, as proportions, each
//! judged on at least 10 questions — right (the pick names a target and,
//! where the route reads `found`, it is at or above the cut, which is what
//! naming a segment means) on the long present questions, logs 85% and
//! records 90%; right on the short states' present questions, logs 39 of 43
//! and records 44 of 46 as rates; where the route reads `found`, `found`
//! kept on 95% of the present questions whose pick names a target, and the
//! absent questions flagged (no segment named) at logs 60% with the target
//! removed and 65% written absent, records 90%. A route with no `found`
//! names a segment on every question; its absent records are asked and
//! counted, with no floor. A floor missed is a failed test: a finding, never
//! a floor moved.
//!
//! **GitHub #1022's arm** for the NVFP4 file's records, measured before any
//! file serves it: the shortlist's last step picked by the plain labelled
//! `choice`, `found` read apart from it by the same `choice` under `hidden`
//! ([`FoundRule::UndeterminedApart`]), at the cut chosen on GitHub #1019's
//! calibration. Its own fresh questions (`fixtures/locate/qwen4-records-fresh.json.gz`,
//! `qwen4_fresh_set.py --kinds records`: 160 short records states, seed
//! 20261246; arrays of 1,000 and 3,300 records of each kind, eight targets
//! and two absent values each, 20261247), the same floors.
//!
//! Prints, per file and route, each floor's hits over its questions and the
//! wall time. Machine-local: CI has neither the model's files nor a card.
//! The served files are read from `IGNIS_QWEN4_NVFP4_DIR`, which holds both
//! `.ignis` containers whose content hashes the calibrations are keyed to.
//! Explicit GPU profile (ADR 0006): a missing artifact or GPU is a skip
//! outside it, a failure under it.
//! `cargo test -p ignis-server --features cuda --test qwen4_locate_gpu -- --ignored --nocapture --test-threads=1`.

#![cfg(feature = "cuda")]

use std::collections::BTreeMap;
use std::io::Read;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use axum::body::{Body, to_bytes};
use axum::http::Request;
use ignis_core::compute::ModelFamily;
use ignis_core::gpu_profile;
use ignis_core::locate::{Compression, FoundRule, Kind, Narrowing, Route};
use serde_json::{Value as JsonValue, json};
use tower::ServiceExt;

/// The served trellis container, beside the NVFP4 one.
const TRELLIS_FILE: &str = "qwen4_35b_a3b.ignis";

/// The study's floors (`tools/locate-sets/found_rules.py`).
const RIGHT_LOGS: f64 = 0.85;
const RIGHT_RECORDS: f64 = 0.90;
const SHORT_LOGS: f64 = 39.0 / 43.0;
const SHORT_RECORDS: f64 = 44.0 / 46.0;
const KEPT: f64 = 0.95;
const FLAGGED_REMOVED: f64 = 0.60;
const FLAGGED_AUTHORED: f64 = 0.65;
const FLAGGED_RECORDS: f64 = 0.90;
/// A floor is judged on at least this many questions.
const LEAST: usize = 10;

/// GitHub #1012's fresh questions: every kind of both files.
const FRESH: &str = "qwen4-fresh.json.gz";
/// GitHub #1022's: the NVFP4 file's records alone, a second arm's.
const RECORDS_FRESH: &str = "qwen4-records-fresh.json.gz";

/// GitHub #1022's arm for the NVFP4 file's records, registered before its
/// run (`docs/findings/2026-12-23-qwen4-35b-a3b-nvfp4-records-picked-by-the-plain-choice.md`):
/// the shortlist to 3,300 records narrowed by the end and sum readings, the
/// plain `choice` picking, `found` read apart from it, at the cut chosen on
/// GitHub #1019's calibration (`tools/locate-sets/records_apart.py`).
const RECORDS_APART: Route = Route {
    found: FoundRule::UndeterminedApart,
    cut: 0.11007376298083899,
    most_segments: Some(3_300),
    narrowing: Narrowing::EndPlusSum,
    whole_prompt: false,
};

/// The model loaded; dropping it shuts the model down, which releases the
/// card before the next load.
struct Loaded {
    app: Option<axum::Router>,
    model: Option<ignis_server::ActiveModel>,
}

impl Drop for Loaded {
    fn drop(&mut self) {
        drop(self.app.take());
        if let Some(model) = self.model.take() {
            model.shut_down();
        }
    }
}

/// `main`'s load of `path` under `--profile rtx5090`, its reuse the
/// default's, no config file read, its records served by `records` where
/// given (GitHub #1022's arm, measured before any file serves it);
/// `None` where the profile allows a skip.
fn load(path: &PathBuf, records: Option<Route>) -> Option<Loaded> {
    if !path.exists() && gpu_profile::skip_or_fail(&format!("artifact absent: {}", path.display())) {
        return None;
    }
    let args: Vec<String> = ["--profile", "rtx5090", "--model-idle-unload", "0", "--model-loop-guard", "off"]
        .map(String::from)
        .to_vec();
    let ignis_server::config::ConfigOutcome::Config(config) = ignis_server::config::resolve(&args, |_| None).expect("the options resolve")
    else {
        unreachable!("flags without --help are a config")
    };
    let config = ignis_server::config::Config { model: ModelFamily::Qwen4_35bA3b.model_id().to_owned(), model_named: true, ..config };
    let loaded = match ignis_server::load::prepare_model(&config, path).and_then(ignis_server::load::load_model) {
        Ok(loaded) => loaded,
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("load {}: {e}", path.display()));
            return None;
        }
    };
    let mut model = loaded.model;
    if let Some(route) = records {
        model.locate = model.locate.map(|calibration| ignis_core::locate::LocateCalibration {
            routes: ignis_core::locate::Routes { records: Some(route), ..calibration.routes },
            ..calibration
        });
    }
    let server = ignis_server::Server::from_active(model.clone()).with_request_timeout(Duration::from_secs(1800));
    Some(Loaded { app: Some(server.app()), model: Some(model) })
}

async fn decide(app: &axum::Router, body: String) -> (u16, JsonValue) {
    let request =
        Request::builder().method("POST").uri("/v1/decide").header("content-type", "application/json").body(Body::from(body)).unwrap();
    let response = app.clone().oneshot(request).await.expect("the router answers");
    let status = response.status().as_u16();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.expect("a body");
    (status, serde_json::from_slice(&bytes).unwrap_or(JsonValue::Null))
}

/// One fresh question.
#[derive(Debug, Clone)]
struct Question {
    set: String,
    id: String,
    family: String,
    variant: String,
    segments: u64,
    state: usize,
    instruction: String,
    targets: Vec<u64>,
}

/// The fixture `name`: every state, a removed twin rebuilt from its log, and
/// the questions.
fn fixture(name: &str) -> (Vec<JsonValue>, Vec<Question>) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/locate").join(name);
    let mut text = String::new();
    flate2::read::GzDecoder::new(std::fs::File::open(&path).expect("the fixture")).read_to_string(&mut text).expect("gzip JSON");
    let doc: JsonValue = serde_json::from_str(&text).expect("JSON");
    let raw = doc["states"].as_array().expect("states");
    let mut states: Vec<JsonValue> = Vec::with_capacity(raw.len());
    for state in raw {
        states.push(match state.get("twin") {
            Some(twin) => {
                let base = states[twin.as_u64().unwrap() as usize].as_str().expect("a log").to_owned();
                let mut lines: Vec<String> = base.split('\n').map(str::to_owned).collect();
                for (at, line) in state["lines"].as_object().unwrap() {
                    lines[at.parse::<usize>().unwrap()] = line.as_str().unwrap().to_owned();
                }
                JsonValue::String(lines.join("\n"))
            }
            None => state.clone(),
        });
    }
    let questions = doc["questions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|q| Question {
            set: q["set"].as_str().unwrap().to_owned(),
            id: q["id"].as_str().unwrap().to_owned(),
            family: q["family"].as_str().unwrap().to_owned(),
            variant: q["variant"].as_str().unwrap().to_owned(),
            segments: q["segments"].as_u64().unwrap_or(0),
            state: q["state"].as_u64().unwrap() as usize,
            instruction: q["instruction"].as_str().unwrap().to_owned(),
            targets: q["targets"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap()).collect(),
        })
        .collect();
    (states, questions)
}

/// What one answer said: the pick (the ranking's first, named or not) and
/// whether a segment was named.
#[derive(Debug)]
struct Said {
    pick: Option<u64>,
    named: bool,
}

/// One floor's tally.
#[derive(Default)]
struct Tally {
    hits: usize,
    n: usize,
}

impl Tally {
    fn add(&mut self, hit: bool) {
        self.n += 1;
        self.hits += usize::from(hit);
    }

    /// Held, or not judged under [`LEAST`] questions.
    fn holds(&self, rate: f64) -> bool {
        self.n < LEAST || self.hits as f64 >= rate * self.n as f64 - 1e-9
    }

    /// Questions it held by (negative: missed by).
    fn held_by(&self, rate: f64) -> i64 {
        self.hits as i64 - (rate * self.n as f64 - 1e-9).ceil() as i64
    }
}

/// Ask every question of `questions` over its state by `fields`, one request
/// per state: what each answer said, by question id.
async fn ask(app: &axum::Router, states: &[JsonValue], questions: &[&Question], fields: &str) -> BTreeMap<String, Said> {
    let mut by_state: BTreeMap<usize, Vec<&Question>> = BTreeMap::new();
    for q in questions {
        by_state.entry(q.state).or_default().push(q);
    }
    let mut said = BTreeMap::new();
    for (state, asked) in by_state {
        let mut entries = Vec::new();
        for (n, q) in asked.iter().enumerate() {
            entries.push(format!(r#""q{n}":{{"type":"locate","instructions":{}{fields}}}"#, json!(q.instruction)));
        }
        let body = format!(r#"{{"state":{},"questions":{{{}}}}}"#, states[state], entries.join(","));
        let (status, response) = decide(app, body).await;
        assert_eq!(status, 200, "state {state}: {response}");
        for (n, q) in asked.iter().enumerate() {
            let answer = &response["answers"][format!("q{n}")];
            assert_eq!(answer["type"], "locate", "{}: {answer}", q.id);
            said.insert(
                q.id.clone(),
                Said { pick: answer["ranking"][0]["segment"].as_u64(), named: answer["segment"].as_u64().is_some() },
            );
        }
    }
    said
}

/// Ask `kind` read with `compression` by its `route` on the loaded file and
/// hold it to the floors; the floors' lines, and whether every one held.
async fn judge(
    app: &axum::Router,
    file: &str,
    states: &[JsonValue],
    questions: &[Question],
    (kind, compression, route): (Kind, Compression, Route),
) -> bool {
    let family = match kind {
        Kind::Log => "logs",
        Kind::Records => "records",
        Kind::Prose => unreachable!("prose is served on no file"),
    };
    let most = route.most_segments.expect("a served length") as u64;
    let long: Vec<&Question> = questions.iter().filter(|q| q.set == family && q.segments <= most).collect();
    let short: Vec<&Question> = questions.iter().filter(|q| q.set == "short" && q.family == family && q.variant == "present").collect();
    let fields = format!(r#","kind":"{}","compression":"{}""#, kind.label(), compression.label());
    let started = Instant::now();
    let said_long = ask(app, states, &long, &fields).await;
    let said_short = ask(app, states, &short, &fields).await;
    let seconds = started.elapsed().as_secs_f64();
    let finds = route.found != FoundRule::Unmeasured;
    let picks = |q: &Question, said: &Said| said.pick.is_some_and(|pick| q.targets.contains(&pick));
    let (mut right, mut short_right, mut kept, mut removed, mut authored, mut absent) =
        (Tally::default(), Tally::default(), Tally::default(), Tally::default(), Tally::default(), Tally::default());
    for q in &long {
        let said = &said_long[&q.id];
        match q.variant.as_str() {
            "present" => {
                right.add(picks(q, said) && said.named);
                if picks(q, said) {
                    kept.add(said.named);
                }
            }
            "removed" => removed.add(!said.named),
            "authored" => authored.add(!said.named),
            "absent" => absent.add(!said.named),
            other => panic!("{}: variant {other}", q.id),
        }
        if !finds {
            assert!(said.named, "{}: a route with no found always names a segment", q.id);
        }
    }
    for q in &short {
        let said = &said_short[&q.id];
        short_right.add(picks(q, said) && said.named);
    }
    let (right_rate, short_rate) = match kind {
        Kind::Log => (RIGHT_LOGS, SHORT_LOGS),
        _ => (RIGHT_RECORDS, SHORT_RECORDS),
    };
    let mut floors = vec![("right", &right, right_rate), ("short states right", &short_right, short_rate)];
    if finds {
        floors.push(("found kept", &kept, KEPT));
        match kind {
            Kind::Log => {
                floors.push(("removed flagged", &removed, FLAGGED_REMOVED));
                floors.push(("authored flagged", &authored, FLAGGED_AUTHORED));
            }
            _ => floors.push(("absent flagged", &absent, FLAGGED_RECORDS)),
        }
    }
    let mut holds = true;
    let mut line = format!(
        "{file} {} {} ({}, cut {}, to {most}):",
        kind.label(),
        compression.label(),
        route.found.label(),
        route.cut
    );
    for (name, tally, rate) in floors {
        let held = tally.holds(rate);
        holds &= held;
        line.push_str(&format!(
            " {name} {}/{} ({:+}){};",
            tally.hits,
            tally.n,
            tally.held_by(rate),
            if held { "" } else { " MISS" }
        ));
    }
    if !finds {
        line.push_str(&format!(" absent named {}/{} (no floor);", absent.n - absent.hits, absent.n));
    }
    println!("{line} {seconds:.0} s");
    holds
}

/// Load `path`, ask every kind its calibration serves, and hold each to the
/// floors.
async fn file(name: &str, path: PathBuf) {
    let started = Instant::now();
    let Some(loaded) = load(&path, None) else {
        return;
    };
    println!("{name}: loaded in {:.0} s", started.elapsed().as_secs_f64());
    let calibration = loaded.model.as_ref().unwrap().locate.expect("the served file is calibrated for locate");
    let (states, questions) = fixture(FRESH);
    let app = loaded.app.as_ref().unwrap();
    let mut holds = true;
    for route in calibration.routes.served() {
        holds &= judge(app, name, &states, &questions, route).await;
    }
    println!("{name}: {:.0} s in all", started.elapsed().as_secs_f64());
    assert!(holds, "{name}: a floor missed on fresh questions (above)");
}

/// GitHub #1022: load `path` with its records served by [`RECORDS_APART`],
/// ask its own fresh questions ([`RECORDS_FRESH`]) by that route alone, and
/// hold it to the floors.
async fn records_apart(name: &str, path: PathBuf) {
    let started = Instant::now();
    let Some(loaded) = load(&path, Some(RECORDS_APART)) else {
        return;
    };
    println!("{name}: loaded in {:.0} s", started.elapsed().as_secs_f64());
    let (states, questions) = fixture(RECORDS_FRESH);
    let holds = judge(loaded.app.as_ref().unwrap(), name, &states, &questions, (Kind::Records, Compression::None, RECORDS_APART)).await;
    println!("{name}: {:.0} s in all", started.elapsed().as_secs_f64());
    assert!(holds, "{name}: a floor missed on fresh questions (above)");
}

#[tokio::test]
#[ignore = "GPU: Qwen4-35B-A3B's served trellis file (machine-local)"]
async fn the_trellis_files_locate_holds_its_studys_floors_on_fresh_questions() {
    file("trellis", ignis_core::flash_next::qwen4_nvfp4_dir().join(TRELLIS_FILE)).await;
}

#[tokio::test]
#[ignore = "GPU: Qwen4-35B-A3B's served NVFP4 file (machine-local)"]
async fn the_nvfp4_files_locate_holds_its_studys_floors_on_fresh_questions() {
    file("nvfp4", ignis_core::flash_next::qwen4_nvfp4_dir().join(ignis_artifact::packer::QWEN4_35B_A3B_NVFP4_ARTIFACT_FILE_NAME)).await;
}

/// GitHub #1022: the NVFP4 file's records by the plain `choice`, `found`
/// read apart, on questions no study and no test read.
#[tokio::test]
#[ignore = "GPU: Qwen4-35B-A3B's served NVFP4 file (machine-local)"]
async fn the_nvfp4_files_records_picked_by_the_plain_choice_hold_the_floors_on_their_own_fresh_questions() {
    records_apart("nvfp4", ignis_core::flash_next::qwen4_nvfp4_dir().join(ignis_artifact::packer::QWEN4_35B_A3B_NVFP4_ARTIFACT_FILE_NAME))
        .await;
}

/// The floors' rule (GitHub #1022 registers it as GitHub #1012 ran it): a
/// rate held at the questions it asks for, rounded up, and not judged under
/// ten questions; on GitHub #1012's NVFP4 records, both misses by one.
#[test]
fn a_floor_holds_at_its_rate_rounded_up_and_says_by_how_many() {
    let tally = |hits, n| Tally { hits, n };
    assert_eq!((tally(43, 48).holds(RIGHT_RECORDS), tally(43, 48).held_by(RIGHT_RECORDS)), (false, -1));
    assert_eq!((tally(44, 48).holds(RIGHT_RECORDS), tally(44, 48).held_by(RIGHT_RECORDS)), (true, 0));
    assert_eq!((tally(64, 67).holds(SHORT_RECORDS), tally(64, 67).held_by(SHORT_RECORDS)), (false, -1));
    assert_eq!((tally(65, 67).holds(SHORT_RECORDS), tally(65, 67).held_by(SHORT_RECORDS)), (true, 0));
    // GitHub #1022's set: 96 long present, 133 short present, 24 absent.
    assert_eq!((tally(87, 96).held_by(RIGHT_RECORDS), tally(86, 96).held_by(RIGHT_RECORDS)), (0, -1));
    assert_eq!((tally(128, 133).held_by(SHORT_RECORDS), tally(127, 133).held_by(SHORT_RECORDS)), (0, -1));
    assert_eq!((tally(22, 24).held_by(FLAGGED_RECORDS), tally(21, 24).held_by(FLAGGED_RECORDS)), (0, -1));
    assert_eq!((tally(84, 88).holds(KEPT), tally(83, 88).holds(KEPT)), (true, false));
    assert!(tally(0, 9).holds(RIGHT_RECORDS), "not judged under ten questions");
}
