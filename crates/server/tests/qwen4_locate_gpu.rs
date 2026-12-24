//! GitHub #1012: a `locate` on Qwen4-35B-A3B, through the endpoint on a load
//! made the way `main` makes one (`load::prepare_model` then
//! `load::load_model`) under `--profile rtx5090`, on each of its two served
//! files, held to the floors its study judged it by (GitHub #1019,
//! `docs/findings/2026-12-23-qwen4-35b-a3b-locate-with-a-found-rule-measured-on-it.md`)
//! on questions no study read.
//!
//! **The questions** were made with the locate sets' tool
//! (`tools/locate-sets/qwen4_fresh_set.py`), seeds no study used, each state
//! once, a removed twin as the lines it changes. Logs are GitHub #1029's set
//! (`fixtures/locate/qwen4-logs-fresh.json.gz`, `--kinds logs`: 80 short log
//! states, seed 20261248; thirteen logs of 3,000 lines, thirteen of 10,500
//! and four of 30,000, six asked events each, their removed twins and two
//! written-absent questions each, 20261249); each file's records have a set
//! of their own (below).
//!
//! **Of the logs, the first [`REGRESSION_LOGS`] in the file's order are
//! asked** (the thirteen of 3,000 lines and seven of 10,500; every short
//! log), at the same floors. Their number was chosen for a margin of 3
//! answers on every log floor on the saved answers of the whole set's run, so
//! they are a regression check and no measurement: the measurement is that
//! run, GitHub #1029's verdict, recorded in its finding. The whole set takes
//! about 550 s more than these; the file's tests take about 1,710 s, estimated
//! (one run of 1,584 s with 10 short states on the trellis file, and the 124 s
//! its other 197 took in the whole set's run).
//! `IGNIS_QWEN4_LOCATE_ALL_LOGS=1` asks the whole log set, the one that reads a
//! folded log of 30,000 lines. The finding says what these logs gave of the
//! whole set's run.
//!
//! **Of each file's records, the first rounds of arrays and the first short
//! states are asked** ([`REGRESSION_NVFP4_RECORDS`],
//! [`REGRESSION_TRELLIS_RECORDS`]; GitHub #1033), chosen as the logs were on
//! the whole sets' runs, the measurement. On the NVFP4 file the short states'
//! floor holds by 3 there and by 2 on the whole set, its rate, 481 of 500
//! against 44 of 46, sitting at its bar: more questions give it little margin,
//! and it can turn this test red with no change in the code
//! (`docs/findings/2026-12-24-qwen4-35b-a3b-records-floors-held-by-a-margin.md`).
//! `IGNIS_QWEN4_LOCATE_RECORDS=all` asks the whole set, `2,200` its first two
//! rounds and first 200 short states; a part that leaves a floor under its 10
//! questions is refused.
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
//! log, to 30,000 lines, and the short logs; records over every array, to
//! 3,300, and the short records. One request per state, all its questions in
//! it, as a caller asks several of one text.
//!
//! **The floors**, registered before this test first ran (the finding's
//! "Held on fresh questions" section): the study's, as proportions, each
//! judged on at least 10 questions — right (the pick names a target and,
//! where the route reads `found`, it is at or above the cut, which is what
//! naming a segment means) on the long present questions, logs 85% and
//! records 90%; right on the short states' present questions, logs 39 of 43
//! and records 44 of 46 as rates; where the route reads `found`, `found`
//! kept on 95% of the present questions whose pick names a target, and the
//! absent questions flagged (no segment named) at logs 80% with the target
//! removed and 75% written absent (GitHub #1029, raised from the study's 60%
//! and 65%), records 90%, but for the trellis file's records, held to bars of
//! their own (below). A route with no `found`
//! names a segment on every question; its absent records are asked and
//! counted, with no floor. A floor missed is a failed test: a finding, never
//! a floor moved. The floors and their rule are `support/locate_floors.rs`'s,
//! the rule held on CPU by the CPU suite's `locate_floors.rs`.
//!
//! **The NVFP4 file's records** are GitHub #1022's arm: the shortlist's last
//! step picked by the plain labelled `choice`, `found` read apart from it by
//! the same `choice` under `hidden` ([`FoundRule::UndeterminedApart`]), at
//! the cut chosen on GitHub #1019's calibration. Their first arm, `found` and
//! the pick both by the `choice` under `hidden`, missed on GitHub
//! #1012's set; this one held the same floors on fresh questions of its own
//! (`fixtures/locate/qwen4-records-fresh.json.gz`), and is held to them here
//! on GitHub #1033's larger set (`qwen4-nvfp4-records-margin.json.gz`,
//! `qwen4_fresh_set.py --kinds nvfp4-records-margin`: 600 short records
//! states, seed 20261254; four rounds of an array of 1,000 and of 3,300
//! records of each kind, four targets and two absent values each, 20261255).
//!
//! **The trellis file's records** are that arm at the cut chosen on this file
//! (GitHub #1028). On fresh questions of its own
//! (`fixtures/locate/qwen4-trellis-records-fresh.json.gz`, not read again) it
//! missed two of the NVFP4 file's floors
//! (`docs/findings/2026-12-24-qwen4-35b-a3b-trellis-records-with-found-read-apart.md`);
//! on a second set (`qwen4-trellis-records-found.json.gz`,
//! `qwen4_fresh_set.py --kinds trellis-records-found`) it held the bars
//! written for this file, which judge what `found` adds to the picks
//! ([`TRELLIS_RECORDS`]: absent flagged 75%, `found` kept 95% over short and
//! long arrays together, long arrays right 90%), and it is held to them here
//! (`docs/findings/2026-12-24-qwen4-35b-a3b-trellis-records-found-under-its-own-bars.md`).
//! Beside them, no part of that verdict, its short states are held at 44 of 46
//! by the pick alone, whether or not `found` names it: `found` kept counts the
//! right picks and would pass if every short state's pick were wrong.
//!
//! **The logs' cuts** are GitHub #1029's: each route's `found` rule as GitHub
//! #1019 chose it, its cut moved from the smallest that flags the study's
//! rates to the largest that keeps every right pick of the same calibration
//! (`tools/locate-sets/log_cuts.py`). Registered with the floors before their
//! run on these questions, they held every one on both files
//! (`docs/findings/2026-12-24-qwen4-35b-a3b-logs-found-cut-that-keeps-every-right-pick.md`).
//!
//! `IGNIS_QWEN4_LOCATE_ANSWERS` names a file each answer is appended to, one
//! JSON line a question (its pick, its `found`, whether a segment was named),
//! so that a miss is looked into without asking again.
//!
//! Prints the loaded file's content hash, the one its calibration is looked
//! up by, then, per file and route, each floor's hits over its questions and
//! the wall time, and how many of the route's **follower steps** claimed the
//! prompt an earlier request of their question kept (GitHub #1025), which
//! every one must: a floor is held on the readings its study made. `IGNIS_QWEN4_LOCATE_KINDS` (a comma list of `log` and
//! `records`) asks those kinds alone; unset, every kind the file serves. So
//! GitHub #1022 checked the uncensored NVFP4 file, loaded under the standard
//! file's name, on its records alone. Each kept answer carries the
//! seconds its state's request took. Machine-local: CI has neither the
//! model's files nor a card.
//! The served files are read from `IGNIS_QWEN4_NVFP4_DIR`, which holds both
//! `.ignis` containers whose content hashes the calibrations are keyed to.
//! Explicit GPU profile (ADR 0006): a missing artifact or GPU is a skip
//! outside it, a failure under it.
//! `cargo test -p ignis-server --features cuda --test qwen4_locate_gpu -- --ignored --nocapture --test-threads=1`.

#![cfg(feature = "cuda")]

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use axum::body::{Body, to_bytes};
use axum::http::Request;
use ignis_core::compute::ModelFamily;
use ignis_core::gpu_profile;
use ignis_core::locate::{Compression, FoundRule, Kind, Narrowing, Route};
use serde_json::{Value as JsonValue, json};
use tower::ServiceExt;

#[path = "support/locate_floors.rs"]
mod locate_floors;
use locate_floors::{
    FLAGGED_AUTHORED, FLAGGED_REMOVED, KEPT, NVFP4_RECORDS, REGRESSION_LOGS, REGRESSION_NVFP4_RECORDS, REGRESSION_TRELLIS_RECORDS,
    RIGHT_LOGS, RecordsBars, RecordsPart, RecordsRead, SHORT_LOGS, TRELLIS_RECORDS, Tally, first_logs, first_rounds, log_of, records_floors, refuse_unjudged,
    round_of,
};

#[path = "support/follower_steps.rs"]
mod follower_steps;
use follower_steps::FollowerSteps;

/// The served trellis container, beside the NVFP4 one.
const TRELLIS_FILE: &str = "qwen4_35b_a3b.ignis";

/// GitHub #1029's fresh questions: both files' logs, read whole and folded.
const LOGS_FRESH: &str = "qwen4-logs-fresh.json.gz";

/// A file's records: the fresh questions they are held on, the part of them
/// asked, the route registered for them and what it is held to.
struct Records {
    fixture: &'static str,
    part: RecordsPart,
    route: Route,
    bars: RecordsBars,
}

/// GitHub #1033's: the NVFP4 file's records on a set large enough to hold its
/// floors by a margin.
const NVFP4: Records = Records {
    fixture: "qwen4-nvfp4-records-margin.json.gz",
    part: REGRESSION_NVFP4_RECORDS,
    route: RECORDS_APART,
    bars: NVFP4_RECORDS,
};
/// GitHub #1028's second set and arm for the trellis file's records.
const TRELLIS: Records = Records {
    fixture: "qwen4-trellis-records-found.json.gz",
    part: REGRESSION_TRELLIS_RECORDS,
    route: TRELLIS_RECORDS_APART,
    bars: TRELLIS_RECORDS,
};

/// GitHub #1022's arm for the NVFP4 file's records, as registered before its
/// run (`docs/findings/2026-12-23-qwen4-35b-a3b-nvfp4-records-picked-by-the-plain-choice.md`):
/// the shortlist to 3,300 records narrowed by the end and sum readings, the
/// plain `choice` picking, `found` read apart from it, at the cut chosen on
/// GitHub #1019's calibration (`tools/locate-sets/records_apart.py`). The
/// file serves it as registered.
const RECORDS_APART: Route = Route {
    found: FoundRule::UndeterminedApart,
    cut: 0.11007376298083899,
    most_segments: Some(3_300),
    narrowing: Narrowing::EndPlusSum,
    whole_prompt: None,
};

/// GitHub #1028's arm for the trellis file's records, as registered before its
/// second run (`docs/findings/2026-12-24-qwen4-35b-a3b-trellis-records-found-under-its-own-bars.md`):
/// [`RECORDS_APART`] at the cut the same tool chose on this file's
/// calibration. The file serves it as registered.
const TRELLIS_RECORDS_APART: Route = Route { cut: 0.003027506314926154, ..RECORDS_APART };

/// The model loaded; dropping it shuts the model down, which releases the
/// card before the next load.
struct Loaded {
    app: Option<axum::Router>,
    /// Kept for its counts; its app is `app`.
    server: Option<ignis_server::Server>,
    model: Option<ignis_server::ActiveModel>,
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

/// `main`'s load of `path` under `--profile rtx5090`, its reuse the
/// default's, no config file read;
/// `None` where the profile allows a skip.
fn load(path: &PathBuf) -> Option<Loaded> {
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
    let server = ignis_server::Server::from_active(loaded.model.clone()).with_request_timeout(Duration::from_secs(1800)).with_metrics();
    Some(Loaded { app: Some(server.app()), server: Some(server), model: Some(loaded.model) })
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
/// whether a segment was named, with the `found` it was named by.
#[derive(Debug)]
struct Said {
    pick: Option<u64>,
    found: Option<f64>,
    named: bool,
    /// The seconds its state's request took, all its questions in it.
    seconds: f64,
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
        let started = Instant::now();
        let (status, response) = decide(app, body).await;
        let seconds = started.elapsed().as_secs_f64();
        assert_eq!(status, 200, "state {state}: {response}");
        for (n, q) in asked.iter().enumerate() {
            let answer = &response["answers"][format!("q{n}")];
            assert_eq!(answer["type"], "locate", "{}: {answer}", q.id);
            said.insert(
                q.id.clone(),
                Said {
                    pick: answer["ranking"][0]["segment"].as_u64(),
                    found: answer["found"].as_f64(),
                    named: answer["segment"].as_u64().is_some(),
                    seconds,
                },
            );
        }
    }
    said
}

/// Append what each of `questions` was answered to the file
/// `IGNIS_QWEN4_LOCATE_ANSWERS` names, where it names one.
fn keep_answers(file: &str, (kind, compression): (Kind, Compression), questions: &[&Question], said: &BTreeMap<String, Said>) {
    let Ok(path) = std::env::var("IGNIS_QWEN4_LOCATE_ANSWERS") else {
        return;
    };
    let mut out = std::fs::OpenOptions::new().create(true).append(true).open(&path).expect("IGNIS_QWEN4_LOCATE_ANSWERS opens");
    for q in questions {
        let answer = &said[&q.id];
        let line = json!({"file": file, "kind": kind.label(), "compression": compression.label(), "set": q.set, "id": q.id,
            "variant": q.variant, "segments": q.segments, "state": q.state, "targets": q.targets, "pick": answer.pick,
            "found": answer.found, "named": answer.named, "request_seconds": answer.seconds});
        writeln!(out, "{line}").expect("an answer is written");
    }
}

/// Ask `kind` read with `compression` by its `route` on the loaded file and
/// hold it to the floors; the floors' lines, and whether every one held.
async fn judge(
    app: &axum::Router,
    server: &ignis_server::Server,
    file: &str,
    states: &[JsonValue],
    questions: &[Question],
    (kind, compression, route): (Kind, Compression, Route),
    bars: RecordsBars,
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
    let before = FollowerSteps::of(server);
    let started = Instant::now();
    let said_long = ask(app, states, &long, &fields).await;
    let said_short = ask(app, states, &short, &fields).await;
    let seconds = started.elapsed().as_secs_f64();
    keep_answers(file, (kind, compression), &long, &said_long);
    keep_answers(file, (kind, compression), &short, &said_short);
    let finds = route.found != FoundRule::Unmeasured;
    let picks = |q: &Question, said: &Said| said.pick.is_some_and(|pick| q.targets.contains(&pick));
    let (mut right, mut short_right, mut kept, mut removed, mut authored) =
        (Tally::default(), Tally::default(), Tally::default(), Tally::default(), Tally::default());
    let (mut absent_named, mut absent, mut reads) = (0, 0, Vec::new());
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
            "absent" => {
                absent += 1;
                absent_named += usize::from(said.named);
            }
            other => panic!("{}: variant {other}", q.id),
        }
        if !finds {
            assert!(said.named, "{}: a route with no found always names a segment", q.id);
        }
        reads.push(RecordsRead { short: false, absent: q.variant == "absent", picked: picks(q, said), named: said.named });
    }
    for q in &short {
        let said = &said_short[&q.id];
        short_right.add(picks(q, said) && said.named);
        reads.push(RecordsRead { short: true, absent: false, picked: picks(q, said), named: said.named });
    }
    let floors = match kind {
        Kind::Log => {
            let mut floors = vec![("right", right, RIGHT_LOGS), ("short states right", short_right, SHORT_LOGS)];
            if finds {
                floors.push(("found kept", kept, KEPT));
                floors.push(("removed flagged", removed, FLAGGED_REMOVED));
                floors.push(("authored flagged", authored, FLAGGED_AUTHORED));
            }
            floors
        }
        _ => records_floors(bars, finds, &reads),
    };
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
        line.push_str(&format!(" absent named {absent_named}/{absent} (no floor);"));
    }
    if kind == Kind::Records {
        let picked = |short: bool| {
            let present = reads.iter().filter(|read| read.short == short && !read.absent);
            format!("{}/{}", present.clone().filter(|read| read.picked).count(), present.count())
        };
        line.push_str(&format!(" the picks alone: long {}, short {};", picked(false), picked(true)));
    }
    println!("{line} {seconds:.0} s");
    let followed = FollowerSteps::of(server).since(before);
    println!("{file} {} {}: {}", kind.label(), compression.label(), followed.line());
    assert!(followed.locates_all_claimed(), "{file} {}: a follower step read its whole prompt: {}", kind.label(), followed.line());
    holds
}

/// [`LOGS_FRESH`]'s states and the questions asked: its short logs and its
/// first [`REGRESSION_LOGS`] long ones, or, under
/// `IGNIS_QWEN4_LOCATE_ALL_LOGS=1`, every one.
fn logs_asked() -> (Vec<JsonValue>, Vec<Question>) {
    let (states, mut questions) = fixture(LOGS_FRESH);
    match std::env::var("IGNIS_QWEN4_LOCATE_ALL_LOGS").as_deref() {
        Err(_) => {}
        Ok("1") => return (states, questions),
        Ok(other) => panic!("IGNIS_QWEN4_LOCATE_ALL_LOGS: {other:?} is not 1"),
    }
    let ids: Vec<String> = questions.iter().filter(|q| q.set == "logs").map(|q| q.id.clone()).collect();
    let first = first_logs(ids.iter().map(String::as_str), REGRESSION_LOGS);
    questions.retain(|q| q.set != "logs" || first.contains(&log_of(&q.id)));
    (states, questions)
}

/// `records`' states and the questions asked: its regression part, or what
/// `IGNIS_QWEN4_LOCATE_RECORDS` names, every one (`all`) or other first
/// rounds of arrays and short states (`2,200`), refused where a floor would
/// go unjudged.
fn records_asked(records: &Records) -> (Vec<JsonValue>, Vec<Question>) {
    let (states, mut questions) = fixture(records.fixture);
    let part = match std::env::var("IGNIS_QWEN4_LOCATE_RECORDS").as_deref() {
        Err(_) => records.part,
        Ok(part) => RecordsPart::named(part)
            .unwrap_or_else(|| panic!("IGNIS_QWEN4_LOCATE_RECORDS: {part:?} is neither all nor <rounds>,<short states>")),
    };
    questions.retain(|q| q.variant != "absent" || q.set != "short");
    let ids: Vec<String> = questions.iter().filter(|q| q.set == "records").map(|q| q.id.clone()).collect();
    let first = first_rounds(ids.iter().map(String::as_str), part.rounds);
    let mut shorts = 0;
    questions.retain(|q| match q.set.as_str() {
        "short" => {
            shorts += 1;
            shorts <= part.shorts
        }
        _ => first.contains(&round_of(&q.id)),
    });
    let count = |set: &str, variant: &str| questions.iter().filter(|q| q.set == set && q.variant == variant).count();
    let asked = (count("records", "present"), count("records", "absent"), count("short", "present"));
    if let Err(refused) = refuse_unjudged(records.bars, records.route.finds(), asked) {
        panic!("IGNIS_QWEN4_LOCATE_RECORDS: {refused}");
    }
    (states, questions)
}

/// Load `path`, ask every kind its calibration serves (or those
/// `IGNIS_QWEN4_LOCATE_KINDS` names), and hold each to the floors: its logs
/// on [`logs_asked`]'s questions, its records, by the route registered for
/// them, on [`records_asked`]'s.
async fn file(name: &str, path: PathBuf, file_records: Records) {
    let started = Instant::now();
    let Some(loaded) = load(&path) else {
        return;
    };
    println!("{name}: loaded in {:.0} s", started.elapsed().as_secs_f64());
    let model = loaded.model.as_ref().unwrap();
    let hash: String = model.text_engine().artifact().as_bytes().iter().map(|byte| format!("{byte:02x}")).collect();
    println!("{name}: content hash {hash}");
    let server = loaded.server.as_ref().unwrap();
    let calibration = model.locate.expect("the served file is calibrated for locate");
    let kinds = std::env::var("IGNIS_QWEN4_LOCATE_KINDS").ok();
    if let Some(kinds) = &kinds {
        for kind in kinds.split(',') {
            assert!(matches!(kind, "log" | "records"), "IGNIS_QWEN4_LOCATE_KINDS: {kind:?} is no kind a file serves");
        }
        println!("{name}: {kinds} alone (IGNIS_QWEN4_LOCATE_KINDS)");
    }
    let asked = |kind: Kind| kinds.as_deref().is_none_or(|kinds| kinds.split(',').any(|named| named == kind.label()));
    let logs = logs_asked();
    let records = records_asked(&file_records);
    let app = loaded.app.as_ref().unwrap();
    let mut holds = true;
    let routes: Vec<_> = calibration.routes.served().filter(|&(kind, ..)| asked(kind)).collect();
    assert!(!routes.is_empty(), "{name}: it serves none of the kinds asked");
    for route in routes {
        let (states, questions) = match route {
            (Kind::Records, _, served) => {
                assert_eq!(served, file_records.route, "{name}: its records' route as registered");
                &records
            }
            _ => &logs,
        };
        holds &= judge(app, server, name, states, questions, route, file_records.bars).await;
    }
    println!("{name}: {:.0} s in all", started.elapsed().as_secs_f64());
    assert!(holds, "{name}: a floor missed on fresh questions (above)");
}

/// GitHub #1025: three small records, their evidence under one KV page, so
/// that no slot keeps any of it: every reading reads its whole prompt, and
/// the array is answered, the same when asked again, where it was refused
/// `locate_prefix_lost` each time. Machine-local as the file's other tests
/// are; the CPU suite's `qwen4_locate_http.rs` holds the rule over the mock.
#[tokio::test]
#[ignore = "GPU: Qwen4-35B-A3B's served NVFP4 file (machine-local)"]
async fn a_records_array_under_one_page_is_answered_and_names_its_record() {
    let path = ignis_core::flash_next::qwen4_nvfp4_dir().join(ignis_artifact::packer::QWEN4_35B_A3B_NVFP4_ARTIFACT_FILE_NAME);
    let Some(loaded) = load(&path) else {
        return;
    };
    let (app, server) = (loaded.app.as_ref().unwrap(), loaded.server.as_ref().unwrap());
    let body = json!({
        "state": [{"id": 1, "name": "Ana"}, {"id": 2, "name": "Bo"}, {"id": 3, "name": "Cy"}],
        "questions": {
            "bo": {"type": "locate", "instructions": "Which employee is named Bo?"},
            "three": {"type": "locate", "instructions": "Which employee has the id 3?"},
            "absent": {"type": "locate", "instructions": "Which employee is named Dmitri?"},
        },
    })
    .to_string();
    for ask in ["first", "again"] {
        let (status, response) = decide(app, body.clone()).await;
        assert_eq!(status, 200, "{response}");
        println!("{ask}: {}", response["answers"]);
        assert_eq!((&response["answers"]["bo"]["segment"], &response["answers"]["three"]["segment"]), (&json!(1), &json!(2)), "{ask}: {response}");
        assert_eq!(response["answers"]["absent"]["type"], "locate", "{ask}: {response}");
    }
    let followed = FollowerSteps::of(server);
    println!("an array under one page: {}", followed.line());
    assert!(followed.line().starts_with("readings 0 claimed, 0 lost, 6 unkept"), "{}", followed.line());
    assert!(followed.none_lost(), "{}", followed.line());
}

#[tokio::test]
#[ignore = "GPU: Qwen4-35B-A3B's served trellis file (machine-local)"]
async fn the_trellis_files_locate_holds_its_studys_floors_on_fresh_questions() {
    file("trellis", ignis_core::flash_next::qwen4_nvfp4_dir().join(TRELLIS_FILE), TRELLIS).await;
}

#[tokio::test]
#[ignore = "GPU: Qwen4-35B-A3B's served NVFP4 file (machine-local)"]
async fn the_nvfp4_files_locate_holds_its_studys_floors_on_fresh_questions() {
    let path = ignis_core::flash_next::qwen4_nvfp4_dir().join(ignis_artifact::packer::QWEN4_35B_A3B_NVFP4_ARTIFACT_FILE_NAME);
    file("nvfp4", path, NVFP4).await;
}
