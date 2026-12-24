//! GitHub #1012 — Qwen4-35B-A3B answers a `locate`, through `POST
//! /v1/decide` on a real `ConcreteScheduler` over the deterministic
//! `MockCompute` (ADR 0006), whose backend reports each of the model's
//! files' content hash, so the server's own lookup finds the calibration a
//! real load would (`ignis_core::locate::calibration`).
//!
//! What a caller sees: each kind a file's study passed (GitHub #1019)
//! answered by its route with the 27B's answer shape, `found` read by the
//! rule chosen for it and the segment named only at or above its cut, a kind
//! served with no `found` always naming a segment; every way of reading the
//! file does not serve refused by its code before any prefill, naming what
//! it does serve or the limit; a configuration field moving a cut or a
//! length on the file that has one and doing nothing on one that has none.
//! The 27B's answers are `decide_http.rs`'s, unchanged. Whether the heads
//! find the right line is the card's (`qwen4_locate_gpu.rs`).

use std::sync::Arc;

use axum::body::{Body, to_bytes};
use axum::http::Request;
use serde_json::Value as JsonValue;
use tower::ServiceExt;

use ignis_core::compute::ModelFamily;
use ignis_core::identity::ArtifactHash;
use ignis_core::locate::LocateSettings;
use ignis_core::mock::MockCompute;
use ignis_core::{ConcreteScheduler, SchedulerConfig};
use ignis_server::Server;
use ignis_server::config::schema::DecideGroup;
use ignis_server::engine::Engine;

use crate::reasoning_template::ReasoningTemplate;

/// The files' content hashes, as GitHub #1019's finding keys them.
const TRELLIS: &str = "c6e645474d9e5c20c127cb497c43d70dab47ae5211752297b6546be683d40508";
const NVFP4: &str = "a090c0140040e45d099bf668772e6a742db34bbdcbd5312dce57d9a3b8b957e5";
const UNCENSORED_TRELLIS: &str = "c05fa615d8e360ac80ba7a65f489ce5c6eea96f8e9f494e90633f409f834654e";
const UNCENSORED_NVFP4: &str = "6aa9216c2da81ea13c1968c930b62f18819351aba7be4aa8ff7da394a200453f";

fn hash(hex: &str) -> ArtifactHash {
    ArtifactHash::from_hex(hex).expect("a content hash")
}

/// A mock whose backend reports `file`'s content hash.
fn compute(file: &str) -> Arc<MockCompute> {
    Arc::new(MockCompute::with_blob_identity(ignis_core::BlobIdentity { artifact: hash(file), ..ignis_core::BlobIdentity::UNSET }))
}

/// Qwen4-35B-A3B's load over `compute`, the undetermined option `off` by the
/// server's default, as a `locate` ignores it.
fn server(compute: Arc<MockCompute>) -> Server {
    server_with(compute, SchedulerConfig::default().retained_slots)
}

/// [`server`] on an engine keeping `retained_slots` retained slots.
fn server_with(compute: Arc<MockCompute>, retained_slots: u32) -> Server {
    let scheduler = ConcreteScheduler::with_config(
        SchedulerConfig { model: "test-model".into(), retained_slots, ..SchedulerConfig::default() },
        compute as Arc<dyn ignis_core::Compute>,
    );
    Server::new(Engine::new(Box::new(scheduler)), Box::new(ReasoningTemplate))
        .with_decide(DecideGroup { undetermined: ignis_server::decide::Undetermined::Off, ..DecideGroup::default() })
        .with_family(ModelFamily::Qwen4_35bA3b)
}

/// [`server`] under `settings`, as a load that read them applies them.
fn set(server: Server, settings: LocateSettings) -> Server {
    server.update_active(|model| *model = model.clone().with_locate_settings(settings));
    server
}

async fn decide(app: &axum::Router, body: &str) -> (u16, JsonValue) {
    let request = Request::builder()
        .method("POST")
        .uri("/v1/decide")
        .header("content-type", "application/json")
        .body(Body::from(body.to_owned()))
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status().as_u16();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    (status, serde_json::from_str(&text).unwrap_or_else(|e| panic!("the response is JSON ({e}): {text}")))
}

fn body(state: &str, fields: &str) -> String {
    format!(r#"{{"state":{state},"questions":{{"q":{{"type":"locate","instructions":"which one failed on node2"{fields}}}}}}}"#)
}

/// A log of `kinds` kinds of line, `each` of each, and one disk full on
/// node2: lines that fold into templates, as `auto` tells a log.
fn log(kinds: usize, each: usize) -> String {
    let verbs = ["started", "stopped", "ready", "evicted", "scaled", "drained", "retried"];
    let mut lines = Vec::new();
    for r in 0..each {
        for verb in &verbs[..kinds] {
            lines.push(format!("10:{:02} pod-{r} {verb} on node{}", r % 60, r % 3));
        }
    }
    lines.push("10:59 disk on node2 is full".to_owned());
    serde_json::to_string(&lines.join("\n")).unwrap()
}

/// Sentences no template shares, as `auto` tells prose.
fn prose() -> String {
    let lines = [
        "The river runs north past the old mill.",
        "Snow fell early that winter in the valley.",
        "A ferry crosses the strait twice a day.",
        "Her first novel was printed in a small edition.",
        "Copper wire carries the signal to the tower.",
        "The orchard behind the school grows pears.",
    ];
    serde_json::to_string(&lines.join("\n")).unwrap()
}

/// `n` records, one of them failed on node2, each a few words: the
/// placeholder template's tokens are words.
fn records(n: usize) -> String {
    let items: Vec<String> = (0..n)
        .map(|i| {
            let status = if i == n / 2 { "failed on node2" } else { "ran on a node" };
            format!(r#"{{"id":{i},"name":"worker number {i}","status":"it {status} today"}}"#)
        })
        .collect();
    format!("[{}]", items.join(","))
}

/// The labelled `choice`s and yes/nos a request read: each prefill that read
/// answer tokens, by how many.
fn readouts(compute: &MockCompute) -> Vec<usize> {
    compute.prefill_calls().into_iter().flatten().filter_map(|job| job.readout.map(|ids| ids.len())).collect()
}

/// The heads each reading prefill read rows of.
fn rows_read(compute: &MockCompute) -> Vec<usize> {
    compute
        .prefill_calls()
        .into_iter()
        .flatten()
        .filter_map(|job| job.attention.and_then(|query| query.set).map(|set| set.heads.len()))
        .collect()
}

/// The 27B's answer shape, held: the kind, method and compression read, a
/// ranking into the target, and — named — a segment, its value, a confidence
/// and the pick first among the pointers; unnamed, none of them.
fn check_shape(answer: &JsonValue, kind: &str, compression: &str, cut: Option<f64>) {
    assert_eq!(answer["type"], "locate", "{answer}");
    assert_eq!((answer["kind"].as_str(), answer["method"].as_str(), answer["compression"].as_str()),
        (Some(kind), Some("shortlist"), Some(compression)), "{answer}");
    assert!(!answer["ranking"].as_array().expect("a ranking").is_empty(), "{answer}");
    let named = match cut {
        None => {
            assert!(answer.get("found").is_none(), "a kind served with no found carries none: {answer}");
            true
        }
        Some(cut) => answer["found"].as_f64().expect("found") >= cut,
    };
    match named {
        true => {
            let segment = answer["segment"].as_u64().expect("a segment");
            assert!(answer["value"].is_string() || answer["value"].is_object(), "{answer}");
            assert_eq!(answer["pointers"][0]["segment"], segment, "{answer}");
            assert_eq!(answer["ranking"][0]["segment"], segment, "{answer}");
            assert_eq!(answer["confidence"], answer["ranking"][0]["share"], "{answer}");
        }
        false => {
            assert_eq!((&answer["segment"], &answer["value"], &answer["confidence"]), (&JsonValue::Null, &JsonValue::Null, &JsonValue::Null), "{answer}");
            assert_eq!(answer["pointers"], serde_json::json!([]), "{answer}");
        }
    }
}

/// On each standard file, every kind its study passed is answered by the
/// shortlist with the 27B's shape, `found` read by the rule chosen for it:
/// the undetermined option's share in one `choice` that also picks (its
/// sixteen or fewer candidates and the option, one readout), or the yes/no
/// asked once that `choice` has picked; the trellis file's records with no
/// `found`, naming a segment always; the NVFP4 file's records picked by the
/// plain `choice` over the twelve, then `found` read from the same `choice`
/// under `hidden` (the twelve and the option), after it (GitHub #1022).
/// Nothing generates. Records are read by the end and sum heads in one
/// prefill (eleven heads on either file), a log by the end heads (eight).
#[tokio::test]
async fn each_kind_a_file_serves_is_answered_by_its_route_with_the_27bs_shape() {
    let log = log(3, 4);
    let records = records(12);
    // (file, state, fields, kind, compression, cut, the last request's
    // readouts — a fold's, the yes/no's two last or the rows and the
    // option in one — and the rows each reading read). A log of thirteen
    // lines is all candidates; folded, its few templates and rows read no
    // heads.
    let cases: [(&str, &str, &str, &str, &str, Option<f64>, &[usize], Vec<usize>); 6] = [
        (TRELLIS, &log, r#","kind":"log","compression":"none""#, "log", "none", Some(0.002994983996525924), &[14], vec![8, 8]),
        (TRELLIS, &log, "", "log", "template_fold", Some(0.02763479397457661), &[2], vec![]),
        (TRELLIS, &records, "", "records", "none", None, &[12], vec![11, 11]),
        (NVFP4, &log, r#","compression":"none""#, "log", "none", Some(0.01172991646640631), &[14], vec![8, 8]),
        (NVFP4, &log, r#","kind":"log""#, "log", "template_fold", Some(0.015374822204839489), &[], vec![]),
        (NVFP4, &records, "", "records", "none", Some(0.11007376298083899), &[12, 13], vec![11, 11]),
    ];
    for (file, state, fields, kind, compression, cut, last, rows) in cases {
        let compute = compute(file);
        let (status, response) = decide(&server(compute.clone()).app(), &body(state, fields)).await;
        assert_eq!(status, 200, "{file} {kind} {compression}: {response}");
        let answer = &response["answers"]["q"];
        check_shape(answer, kind, compression, cut);
        let asked = readouts(&compute);
        match compression {
            // Under the yes/no on the pick, the plain `choice` and then the
            // yes/no; under the undetermined option, one readout of the
            // rows and the option, after the level-1 `choice`.
            "template_fold" if last == [2] => {
                assert_eq!(asked[asked.len() - 1], 2, "{file}: the yes/no last: {asked:?}");
                assert!(asked[asked.len() - 2] >= answer["ranking"].as_array().unwrap().len(), "{file}: after the choice: {asked:?}");
            }
            "template_fold" => {
                assert!(asked[asked.len() - 1] > answer["ranking"].as_array().unwrap().len(), "{file}: the rows and the option: {asked:?}");
            }
            _ => assert_eq!(asked, last, "{file} {kind} {compression}: the last request's steps"),
        }
        assert_eq!(rows_read(&compute), rows, "{file} {kind} {compression}: its baseline's and its own reading");
        assert!(compute.decode_calls().is_empty(), "nothing generated");
        assert_eq!(response["usage"]["output_tokens"], 0, "{response}");
    }
}

/// `auto` resolves first, and the kind it resolves to takes its route — or,
/// where the file serves it no way, the refusal that names the kinds it
/// serves, as a kind named is refused.
#[tokio::test]
async fn the_kind_auto_resolves_takes_its_route_or_the_refusal_naming_the_kinds_served() {
    let compute = compute(TRELLIS);
    let app = server(compute.clone()).app();
    let (status, response) = decide(&app, &body(&log(3, 4), "")).await;
    assert_eq!(status, 200, "{response}");
    assert_eq!((response["answers"]["q"]["kind"].as_str(), response["answers"]["q"]["compression"].as_str()), (Some("log"), Some("template_fold")));
    let before = compute.prefill_calls().len();
    for fields in ["", r#","kind":"prose""#] {
        let (status, response) = decide(&app, &body(&prose(), fields)).await;
        assert_eq!((status, response["error"]["code"].as_str()), (422, Some("locate_kind_unserved")), "{fields}: {response}");
        let message = response["error"]["message"].as_str().unwrap();
        assert!(message.contains("prose"), "{message}");
        for served in [r#"log with compression "none" to 10500 lines"#, r#"log with compression "template_fold" to 30000 lines"#, r#"records with compression "none" to 3300 records"#] {
            assert!(message.contains(served), "names {served}: {message}");
        }
        if fields.is_empty() {
            assert!(message.contains("`auto` reads its target as prose"), "says auto told it: {message}");
        }
    }
    assert_eq!(compute.prefill_calls().len(), before, "refused before any prefill");
}

/// Every way of reading a file does not serve is refused by its own code
/// before any prefill: a kind it serves no way, a compression it does not
/// serve that kind with, the head vote, a reasoning effort; and
/// `undetermined` on a `locate` stays refused.
#[tokio::test]
async fn every_way_of_reading_a_file_does_not_serve_is_refused_before_any_prefill() {
    let log = log(3, 4);
    let records = records(6);
    let cases: [(&str, &str, String, &str); 8] = [
        (TRELLIS, "folded records", body(&records, r#","compression":"template_fold""#), "compression_unsupported"),
        (TRELLIS, "the vote", body(&log, r#","method":"vote","compression":"none""#), "locate_vote_unserved"),
        (NVFP4, "the vote with a reasoning", body(&log, r#","method":"vote","reasoning_effort":"low""#), "locate_vote_unserved"),
        (TRELLIS, "a reasoning", body(&log, r#","reasoning_effort":"low""#), "locate_uncalibrated_after_reasoning"),
        (NVFP4, "undetermined", body(&log, r#","undetermined":"hidden""#), "undetermined_unsupported"),
        (UNCENSORED_TRELLIS, "a log", body(&log, r#","kind":"log""#), "locate_kind_unserved"),
        (UNCENSORED_NVFP4, "a log read whole", body(&log, r#","compression":"none""#), "compression_unsupported"),
        (UNCENSORED_NVFP4, "a reasoning on the request", format!(r#"{{"state":{log},"reasoning_effort":"medium","questions":{{"q":{{"type":"locate","instructions":"b"}}}}}}"#), "locate_uncalibrated_after_reasoning"),
    ];
    for (file, what, body, code) in cases {
        let compute = compute(file);
        let (status, response) = decide(&server(compute.clone()).app(), &body).await;
        assert_eq!((status, response["error"]["code"].as_str()), (422, Some(code)), "{file} {what}: {response}");
        assert!(compute.prefill_calls().is_empty(), "{what}: refused before any prefill");
    }
    // What the uncensored files do serve is answered: the NVFP4 one's
    // records too, from GitHub #1022.
    for (file, state, kind) in [(UNCENSORED_TRELLIS, &records, "records"), (UNCENSORED_NVFP4, &log, "log"), (UNCENSORED_NVFP4, &records, "records")] {
        let (status, response) = decide(&server(compute(file)).app(), &body(state, "")).await;
        assert_eq!((status, response["answers"]["q"]["kind"].as_str()), (200, Some(kind)), "{file}: {response}");
    }
}

/// A target with more segments with content than its kind is served to is
/// refused naming the limit and the field that moves it; one at the limit is
/// answered. A target past one window is refused too: this model's heads
/// were read in one.
#[tokio::test]
async fn a_target_past_its_served_length_or_one_window_is_refused_naming_the_limit() {
    let lines = |n: usize| serde_json::to_string(&(0..n).map(|i| format!("10:{:02} pod-{i} ready", i % 60)).collect::<Vec<_>>().join("\n")).unwrap();
    let compute = compute(TRELLIS);
    let app = server(compute.clone()).app();
    let (status, response) = decide(&app, &body(&lines(10_501), r#","compression":"none""#)).await;
    assert_eq!((status, response["error"]["code"].as_str()), (422, Some("locate_too_long")), "{response}");
    let message = response["error"]["message"].as_str().unwrap();
    assert!(message.contains("10501") && message.contains("10500") && message.contains("model.locate_log_lines"), "{message}");
    let (status, response) = decide(&app, &body(&records(3_301), "")).await;
    assert_eq!((status, response["error"]["code"].as_str()), (422, Some("locate_too_long")), "{response}");
    assert!(response["error"]["message"].as_str().unwrap().contains("model.locate_records_count"), "{response}");
    assert!(compute.prefill_calls().is_empty(), "refused before any prefill");

    // Past one window: a window of 60 keys, the placeholder's tokens words.
    let server = server(compute.clone());
    let calibration = server.active().locate.expect("calibrated");
    server.update_active(|model| model.locate = Some(ignis_core::locate::LocateCalibration { window_keys: 60, ..calibration }));
    let (status, response) = decide(&server.app(), &body(&lines(40), r#","compression":"none""#)).await;
    assert_eq!((status, response["error"]["code"].as_str()), (422, Some("locate_too_long")), "{response}");
    let message = response["error"]["message"].as_str().unwrap();
    assert!(message.contains("no second one") && message.contains("model.max_context"), "names what bounds the window: {message}");
    assert!(compute.prefill_calls().is_empty(), "refused before any prefill");
}

/// GitHub #1012 (spec #1017's review): a folded log whose level 2 spans
/// more than one window is refused before any prefill, as a text read whole
/// is: the fold says every template's rows before anything is read. The
/// review's input, scaled to a window of 200 keys: one template of access
/// lines, each a unique id, so its level 2 holds a row per line.
#[tokio::test]
async fn a_folded_log_whose_level_2_spans_past_one_window_is_refused_before_any_prefill() {
    let lines: Vec<String> =
        (0..120).map(|i| format!("10:{:02}:{:02} GET /api/v1/items/{:08x}-{i:04x} 200", i / 60, i % 60, i * 2_654_435_761u64 % (1 << 32))).collect();
    let state = serde_json::to_string(&lines.join("\n")).unwrap();
    let compute = compute(TRELLIS);
    let server = server(compute.clone());
    let calibration = server.active().locate.expect("calibrated");
    server.update_active(|model| model.locate = Some(ignis_core::locate::LocateCalibration { window_keys: 200, ..calibration }));
    let (status, response) = decide(&server.app(), &body(&state, r#","kind":"log","compression":"template_fold""#)).await;
    assert_eq!((status, response["error"]["code"].as_str()), (422, Some("locate_too_long")), "{response}");
    assert!(response["error"]["message"].as_str().unwrap().contains("model.max_context"), "{response}");
    assert!(compute.prefill_calls().is_empty(), "refused before any prefill");
}

/// GitHub #1012 (spec #1017's review): with no retained slot every question
/// reads its whole prompt, under which records missed and logs held. On such
/// a load a `locate` on records is refused before any prefill, naming the
/// logs this file serves there, and a log is answered.
#[tokio::test]
async fn a_load_with_no_retained_slot_refuses_records_and_answers_logs() {
    let compute = compute(TRELLIS);
    let server = server_with(compute.clone(), 0);
    server.update_active(|model| *model = model.clone().with_retained_slots(0));
    let app = server.app();
    let (status, response) = decide(&app, &body(&records(12), r#","kind":"records""#)).await;
    assert_eq!((status, response["error"]["code"].as_str()), (422, Some("locate_kind_unserved")), "{response}");
    let message = response["error"]["message"].as_str().unwrap();
    assert!(message.contains(r#"log with compression "none""#) && !message.contains("records with"), "names the logs alone: {message}");
    assert!(compute.prefill_calls().is_empty(), "refused before any prefill");
    let (status, response) = decide(&app, &body(&log(3, 4), r#","compression":"none""#)).await;
    assert_eq!(status, 200, "{response}");
    check_shape(&response["answers"]["q"], "log", "none", Some(0.002994983996525924));
}

/// GitHub #1022: the NVFP4 file's records were measured over their
/// baseline's prefix alone, as the trellis file's: a load with no retained
/// slot refuses them before any prefill, naming the logs, and a records
/// question that finds no baseline prefix to claim fails.
#[tokio::test]
async fn the_nvfp4_files_records_keep_the_retained_slot_rules_of_the_trellis_files() {
    let refused = compute(NVFP4);
    let server = server_with(refused.clone(), 0);
    server.update_active(|model| *model = model.clone().with_retained_slots(0));
    let (status, response) = decide(&server.app(), &body(&records(12), r#","kind":"records""#)).await;
    assert_eq!((status, response["error"]["code"].as_str()), (422, Some("locate_kind_unserved")), "{response}");
    let message = response["error"]["message"].as_str().unwrap();
    assert!(message.contains(r#"log with compression "none""#) && !message.contains("records with"), "names the logs alone: {message}");
    assert!(refused.prefill_calls().is_empty(), "refused before any prefill");
    let (status, response) = decide(&server_with(compute(NVFP4), 0).app(), &body(&records(12), r#","kind":"records""#)).await;
    assert_eq!((status, response["answers"]["q"]["code"].as_str()), (200, Some("locate_prefix_lost")), "{response}");
}

/// GitHub #1012 (spec #1017's review): a records question that finds no
/// prefix its baseline kept to claim — here an engine that keeps none, as a
/// slot given up between the baseline and the question would leave it —
/// reads its whole prompt, a reading records missed under, and fails rather
/// than answer from it. A log, which held under that reading, is answered.
#[tokio::test]
async fn a_records_question_that_claims_no_baseline_prefix_fails_rather_than_answer_from_its_whole_prompt() {
    let held = compute(TRELLIS);
    let (status, response) = decide(&server(held.clone()).app(), &body(&records(12), r#","kind":"records""#)).await;
    assert_eq!(status, 200, "{response}");
    check_shape(&response["answers"]["q"], "records", "none", None);

    let lost = compute(TRELLIS);
    let (status, response) = decide(&server_with(lost.clone(), 0).app(), &body(&records(12), r#","kind":"records""#)).await;
    assert_eq!(status, 200, "{response}");
    let answer = &response["answers"]["q"];
    assert_eq!(answer["code"], "locate_prefix_lost", "{answer}");
    assert!(answer.get("segment").is_none() && answer.get("ranking").is_none(), "no answer from the whole prompt: {answer}");
    let (status, response) = decide(&server_with(compute(TRELLIS), 0).app(), &body(&log(3, 4), r#","compression":"none""#)).await;
    assert_eq!(status, 200, "{response}");
    check_shape(&response["answers"]["q"], "log", "none", Some(0.002994983996525924));
}

/// GitHub #1025: every request a decision asks after one of its own is
/// counted by whether it claimed the prompt that one kept: a records
/// question's reading over its baseline, and its `found` over its `choice`'s
/// records on the NVFP4 file (the trellis file's, with no `found`, asks
/// none); a folded log's yes/no on its pick. A load that keeps no prefix
/// counts them as reading a prompt never kept.
#[tokio::test]
async fn a_decisions_follower_steps_are_counted_by_what_they_claimed() {
    use ignis_server::metrics::{FollowerPrefix, FollowerStep};
    let counts = |server: &Server| {
        let metrics = server.metrics.clone().expect("metrics on");
        [FollowerStep::Reading, FollowerStep::Found]
            .map(|step| [FollowerPrefix::Claimed, FollowerPrefix::Lost, FollowerPrefix::Unkept].map(|prefix| metrics.follower_steps(step, prefix)))
    };
    let (records, log) = (records(12), log(3, 4));
    let slots = SchedulerConfig::default().retained_slots;
    for (what, file, slots, state, expected) in [
        ("NVFP4 records", NVFP4, slots, &records, [[1, 0, 0], [1, 0, 0]]),
        ("trellis records", TRELLIS, slots, &records, [[1, 0, 0], [0, 0, 0]]),
        ("a trellis folded log", TRELLIS, slots, &log, [[0, 0, 0], [1, 0, 0]]),
        ("a trellis folded log, nothing kept", TRELLIS, 0, &log, [[0, 0, 0], [0, 0, 1]]),
    ] {
        let server = server_with(compute(file), slots).with_metrics();
        let (status, response) = decide(&server.app(), &body(state, "")).await;
        assert_eq!((status, response["answers"]["q"]["type"].as_str()), (200, Some("locate")), "{what}: {response}");
        assert_eq!(counts(&server), expected, "{what}: [reading, found] by [claimed, lost, unkept]");
    }
}

/// A field moves its file's value: a length shorter than the target
/// refuses it, a cut of 1 leaves every answer unnamed with its ranking kept.
/// On a route with no `found`, a cut does nothing; on the 27B, which keeps
/// spec 22's rule and reads any length, every field does nothing; on a load
/// with no calibration, nothing either.
#[tokio::test]
async fn a_field_moves_its_files_cut_or_length_and_does_nothing_where_the_file_has_none() {
    let every = LocateSettings {
        log_cut: Some(1.0),
        folded_log_cut: Some(1.0),
        records_cut: Some(1.0),
        log_lines: Some(5),
        folded_log_lines: Some(5),
        records_count: Some(5),
    };
    let log = log(3, 4);
    let nvfp4 = compute(NVFP4);
    let app = set(server(nvfp4.clone()), every).app();
    let (status, response) = decide(&app, &body(&log, "")).await;
    assert_eq!((status, response["error"]["code"].as_str()), (422, Some("locate_too_long")), "13 lines past 5: {response}");
    assert!(response["error"]["message"].as_str().unwrap().contains("past the 5"), "{response}");
    let app = set(server(nvfp4.clone()), LocateSettings { log_lines: None, ..every }).app();
    let (status, response) = decide(&app, &body(&log, r#","compression":"none""#)).await;
    assert_eq!(status, 200, "{response}");
    let answer = &response["answers"]["q"];
    assert!(answer["found"].as_f64().unwrap() < 1.0, "{answer}");
    check_shape(answer, "log", "none", Some(1.0));
    assert_eq!(answer["segment"], JsonValue::Null, "a cut of 1 names nothing: {answer}");

    // GitHub #1022: the NVFP4 file's records read `found` apart; a cut of 1
    // names nothing, the plain `choice`'s ranking kept.
    let app = set(server(nvfp4.clone()), LocateSettings { records_count: None, ..every }).app();
    let (status, response) = decide(&app, &body(&records(12), "")).await;
    assert_eq!(status, 200, "{response}");
    check_shape(&response["answers"]["q"], "records", "none", Some(1.0));
    assert_eq!(response["answers"]["q"]["segment"], JsonValue::Null, "{response}");

    // The trellis file's records carry no `found`: a cut does nothing.
    let app = set(server(compute(TRELLIS)), LocateSettings { records_count: None, ..every }).app();
    let (status, response) = decide(&app, &body(&records(12), "")).await;
    assert_eq!(status, 200, "{response}");
    check_shape(&response["answers"]["q"], "records", "none", None);

    // The 27B: spec 22's rule and any length, whatever the fields say.
    let the_27b = ignis_core::locate::calibrated_artifacts().next().expect("the 27B");
    let mock = || Arc::new(MockCompute::with_blob_identity(ignis_core::BlobIdentity { artifact: the_27b, ..ignis_core::BlobIdentity::UNSET }));
    let plain = server(mock()).with_family(ModelFamily::Qwen38_27b);
    let moved = set(server(mock()).with_family(ModelFamily::Qwen38_27b), every);
    assert_eq!(moved.active().locate, plain.active().locate, "the 27B's calibration is its own");
    let (_, unmoved) = decide(&plain.app(), &body(&log, "")).await;
    let (status, response) = decide(&moved.app(), &body(&log, "")).await;
    assert_eq!(status, 200, "{response}");
    assert_eq!(response["answers"], unmoved["answers"], "the 27B answers as without the fields");

    // No calibration: nothing to move, a `locate` refused as before.
    let bare = set(server(Arc::new(MockCompute::new())), every);
    assert!(bare.active().locate.is_none());
    let (status, response) = decide(&bare.app(), &body(&log, "")).await;
    assert_eq!((status, response["error"]["code"].as_str()), (422, Some("locate_uncalibrated")), "{response}");
}

/// The load's start event says, for each kind, its arm, its `found` rule and
/// cut and its length, or that it is refused.
#[test]
fn the_start_event_names_each_kinds_route() {
    use ignis_server::decide::route_summary;
    let trellis = ignis_core::locate::calibration(hash(TRELLIS)).expect("calibrated");
    assert_eq!(route_summary(trellis.routes.log), "shortlist found=undetermined cut=0.002994983996525924 segments=10500");
    assert_eq!(route_summary(trellis.routes.folded_log), "shortlist found=picked cut=0.02763479397457661 segments=30000");
    assert_eq!(route_summary(trellis.routes.records), "shortlist found=none segments=3300");
    assert_eq!(route_summary(trellis.routes.prose), "refused");
    let nvfp4 = ignis_core::locate::calibration(hash(NVFP4)).expect("calibrated");
    assert_eq!(route_summary(nvfp4.routes.records), "shortlist found=undetermined_apart cut=0.11007376298083899 segments=3300");
    let the_27b = ignis_core::locate::calibration(ignis_core::locate::calibrated_artifacts().next().unwrap()).unwrap();
    assert_eq!(route_summary(the_27b.routes.prose), "shortlist found=none_option cut=0.5");
}
