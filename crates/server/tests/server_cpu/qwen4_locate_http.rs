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

use crate::reasoning_template::{OpenerTemplate, ReasoningTemplate};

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

/// A mock whose backend reports the 27B's content hash.
fn the_27b() -> Arc<MockCompute> {
    let artifact = ignis_core::locate::calibrated_artifacts().next().expect("the 27B");
    Arc::new(MockCompute::with_blob_identity(ignis_core::BlobIdentity { artifact, ..ignis_core::BlobIdentity::UNSET }))
}

/// `server`'s follower steps, [reading, found, reasoned] by [claimed, lost,
/// unkept]; it has its metrics on.
fn follower_steps(server: &Server) -> [[u64; 3]; 3] {
    use ignis_server::metrics::{FollowerPrefix, FollowerStep};
    let metrics = server.metrics.as_ref().expect("metrics on");
    [FollowerStep::Reading, FollowerStep::Found, FollowerStep::Reasoned]
        .map(|step| [FollowerPrefix::Claimed, FollowerPrefix::Lost, FollowerPrefix::Unkept].map(|prefix| metrics.follower_steps(step, prefix)))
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
    let read = |field: &str| answer["shortlist"][field].as_u64().unwrap_or_else(|| panic!("shortlist.{field}: {answer}"));
    assert!((1..=16).contains(&read("candidates")) && read("candidates") <= read("rows") && read("rows") <= read("segments"), "{answer}");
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
/// asked once that `choice` has picked; both files' records picked by the
/// plain `choice` over the twelve, then `found` read from the same `choice`
/// under `hidden` (the twelve and the option), after it (GitHub #1022,
/// #1028).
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
        (TRELLIS, &log, r#","kind":"log","compression":"none""#, "log", "none", Some(0.9929252313509408), &[14], vec![8, 8]),
        (TRELLIS, &log, "", "log", "template_fold", Some(0.3924370344220374), &[2], vec![]),
        (TRELLIS, &records, "", "records", "none", Some(0.003027506314926154), &[12, 13], vec![11, 11]),
        (NVFP4, &log, r#","compression":"none""#, "log", "none", Some(0.999148033621232), &[14], vec![8, 8]),
        (NVFP4, &log, r#","kind":"log""#, "log", "template_fold", Some(0.19656610558203003), &[], vec![]),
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
/// logs this file serves there, and a log is answered, at the cut that
/// reading held at (GitHub #1029: the higher one was read over kept prefixes
/// alone), under which the mock's line is named.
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
    check_shape(&response["answers"]["q"], "records", "none", Some(0.003027506314926154));

    let lost = compute(TRELLIS);
    let (status, response) = decide(&server_with(lost.clone(), 0).app(), &body(&records(12), r#","kind":"records""#)).await;
    assert_eq!(status, 200, "{response}");
    let answer = &response["answers"]["q"];
    assert_eq!(answer["code"], "locate_prefix_lost", "{answer}");
    assert!(answer.get("segment").is_none() && answer.get("ranking").is_none(), "no answer from the whole prompt: {answer}");
    let (status, response) = decide(&server_with(compute(TRELLIS), 0).app(), &body(&log(3, 4), r#","compression":"none""#)).await;
    assert_eq!(status, 200, "{response}");
    check_shape(&response["answers"]["q"], "log", "none", Some(0.9929252313509408));
}

/// GitHub #1025: every request a decision asks after one of its own is
/// counted by whether it claimed the prompt that one kept: a records
/// question's reading over its baseline, and its `found` over its `choice`'s
/// records on either file; a folded log's yes/no on its pick. A load that keeps no prefix
/// counts them as reading a prompt never kept.
#[tokio::test]
async fn a_decisions_follower_steps_are_counted_by_what_they_claimed() {
    let (records, log) = (records(12), log(3, 4));
    let slots = SchedulerConfig::default().retained_slots;
    for (what, file, slots, state, expected) in [
        ("NVFP4 records", NVFP4, slots, &records, [[1, 0, 0], [1, 0, 0]]),
        ("trellis records", TRELLIS, slots, &records, [[1, 0, 0], [1, 0, 0]]),
        ("a trellis folded log", TRELLIS, slots, &log, [[0, 0, 0], [1, 0, 0]]),
        ("a trellis folded log, nothing kept", TRELLIS, 0, &log, [[0, 0, 0], [0, 0, 1]]),
    ] {
        let server = server_with(compute(file), slots).with_metrics();
        let (status, response) = decide(&server.app(), &body(state, "")).await;
        assert_eq!((status, response["answers"]["q"]["type"].as_str()), (200, Some("locate")), "{what}: {response}");
        assert_eq!(follower_steps(&server)[..2], expected, "{what}: [reading, found] by [claimed, lost, unkept]");
    }
}

/// Twenty records questions of one request, each over an array of its own, so
/// each asks its `choice` over records no other question's does.
fn twenty() -> String {
    let array = |n: usize| {
        let items: Vec<String> =
            (0..12).map(|i| format!(r#"{{"id":{i},"name":"worker {i} of team {n}","status":"it ran on node{n} today"}}"#)).collect();
        format!(r#""a{n}":[{}]"#, items.join(","))
    };
    let state: Vec<String> = (0..20).map(array).collect();
    let questions: Vec<String> = (0..20)
        .map(|n| format!(r#""q{n}":{{"type":"locate","instructions":"which one failed","kind":"records","within":"/a{n}"}}"#))
        .collect();
    format!(r#"{{"state":{{{}}},"questions":{{{}}}}}"#, state.join(","), questions.join(","))
}

/// GitHub #1025: a request of twenty questions, over the lanes and retained
/// slots this model loads with, and over as few slots as two, does not lose
/// its own prefixes: every question's `found` claims the records its
/// `choice` kept, whatever its other questions keep meanwhile.
#[tokio::test]
async fn twenty_questions_of_one_request_do_not_lose_each_others_prefixes() {
    let family = ModelFamily::Qwen4_35bA3b;
    let lanes = family.default_decode_lanes();
    for slots in [family.default_retained_host_slots(lanes), 2] {
        let scheduler = ConcreteScheduler::with_config(
            SchedulerConfig { model: "test-model".into(), max_in_flight: lanes as usize, retained_slots: slots, ..SchedulerConfig::default() },
            compute(NVFP4) as Arc<dyn ignis_core::Compute>,
        );
        let server = Server::new(Engine::new(Box::new(scheduler)), Box::new(ReasoningTemplate)).with_family(family).with_metrics();
        let (status, response) = decide(&server.app(), &twenty()).await;
        assert_eq!(status, 200, "{response}");
        assert_eq!(follower_steps(&server)[..2], [[20, 0, 0]; 2], "{slots} slots: every step claimed");
        for n in 0..20 {
            assert_eq!(response["answers"][format!("q{n}")]["type"], "locate", "{slots} slots: {response}");
        }
    }
}

/// Twenty folded logs of one request, each of its own, every question's
/// instruction longer than a KV page, so that a request keeps its prompt's
/// last page apart from the lines it is asked over, as on the card.
fn twenty_logs(fields: &str) -> String {
    let log = |n: usize| {
        let lines: Vec<String> = (0..60).map(|i| format!("10:{i:02} pod-{n}-{i} {} on node{n}", ["started", "stopped", "evicted"][i % 3])).collect();
        format!(r#""l{n}":{}"#, serde_json::to_string(&lines.join("\n")).unwrap())
    };
    let state: Vec<String> = (0..20).map(log).collect();
    let instruction = format!("which one failed {}", vec!["word"; 80].join(" "));
    let questions: Vec<String> = (0..20)
        .map(|n| format!(r#""q{n}":{{"type":"locate","instructions":"{instruction}","kind":"log","compression":"template_fold","within":"/l{n}"}}"#))
        .collect();
    format!(r#"{{"state":{{{}}},"questions":{{{}}}{fields}}}"#, state.join(","), questions.join(","))
}

/// GitHub #1025: whatever the load's lanes and retained slots, one included,
/// twenty questions of one request keep every prompt their own later requests
/// come to claim. The 27B's folded log asks two of them, its "none" variant
/// and its yes/no, so a question keeps its slot through more running requests
/// than a question of one follower does; asked with an effort, it keeps each
/// step's reasoning prompt too, which each read claims to its last whole page:
/// it does not prefill the eighty repeated words of its instruction again.
#[tokio::test]
async fn the_questions_of_one_request_keep_their_own_prompts_at_any_lanes_and_slots() {
    for (lanes, slots, effort) in
        [(8, 16, ""), (8, 12, ""), (5, 7, ""), (2, 3, ""), (8, 1, ""), (8, 16, "low"), (8, 12, "low"), (3, 6, "low")]
    {
        let what = format!("{lanes} lanes, {slots} slots, effort {effort:?}");
        let compute = the_27b();
        let scheduler = ConcreteScheduler::with_config(
            SchedulerConfig {
                model: "test-model".into(),
                max_in_flight: lanes,
                retained_slots: slots,
                kv_capacity_pages: 1_000_000,
                ..SchedulerConfig::default()
            },
            compute.clone() as Arc<dyn ignis_core::Compute>,
        );
        let server = Server::new(Engine::new(Box::new(scheduler)), Box::new(OpenerTemplate))
            .with_family(ModelFamily::Qwen38_27b)
            .with_decide(DecideGroup { thinking_budget: 3, ..DecideGroup::default() })
            .with_metrics();
        let fields = if effort.is_empty() { String::new() } else { format!(r#","reasoning_effort":"{effort}""#) };
        let (status, response) = decide(&server.app(), &twenty_logs(&fields)).await;
        assert_eq!(status, 200, "{what}: {response}");
        for n in 0..20 {
            let answer = &response["answers"][format!("q{n}")];
            assert_eq!(answer["type"], "locate", "{what}: q{n}: {answer}");
        }
        let [_, found, reasoned] = follower_steps(&server);
        assert_eq!(found, [40, 0, 0], "{what}: the none variants and the yes/nos, claimed, lost, unkept");
        if !effort.is_empty() {
            assert_eq!(reasoned, [60, 0, 0], "{what}: every step's read");
            let repeated = |tokens: &[u32]| {
                let mut times = std::collections::HashMap::new();
                tokens.iter().for_each(|&token| *times.entry(token).or_insert(0usize) += 1);
                times.into_values().max().unwrap_or(0)
            };
            let reads: Vec<usize> = compute
                .prefill_calls()
                .into_iter()
                .flatten()
                .filter(|job| job.readout.is_some() && job.start_position > 0)
                .map(|job| repeated(&job.tokens))
                .collect();
            assert_eq!(reads.len(), 60, "{what}");
            assert!(reads.iter().all(|&repeated| repeated < 80), "{what}: a read whose reasoning's prompt is gone prefills its instruction again: {reads:?}");
        }
    }
}

/// The 27B's load over the mock, with `lanes` lanes (it loads with eight) and
/// `slots` retained slots.
fn the_27bs_server(lanes: usize, slots: u32) -> Server {
    the_27bs_server_over(the_27b(), lanes, slots)
}

/// The mock, each of its prefills failing while the flag is up.
struct Failing(Arc<MockCompute>, std::sync::atomic::AtomicBool);

impl ignis_core::Compute for Failing {
    fn prefill_step(&self, jobs: &[ignis_core::PrefillJob]) -> Result<Vec<ignis_core::PrefillOutcome>, ignis_core::ComputeError> {
        if self.1.load(std::sync::atomic::Ordering::SeqCst) {
            return Err(ignis_core::ComputeError::Kernel(-1));
        }
        self.0.prefill_step(jobs)
    }

    fn decode_step(&self, jobs: &[ignis_core::DecodeJob]) -> Result<Vec<ignis_core::DecodeOutcome>, ignis_core::ComputeError> {
        self.0.decode_step(jobs)
    }

    fn blob_identity(&self) -> ignis_core::BlobIdentity {
        self.0.blob_identity()
    }
}

fn the_27bs_server_over(compute: Arc<dyn ignis_core::Compute>, lanes: usize, slots: u32) -> Server {
    let scheduler = ConcreteScheduler::with_config(
        SchedulerConfig {
            model: "test-model".into(),
            max_in_flight: lanes,
            retained_slots: slots,
            kv_capacity_pages: 1_000_000,
            ..SchedulerConfig::default()
        },
        compute,
    );
    Server::new(Engine::new(Box::new(scheduler)), Box::new(OpenerTemplate)).with_family(ModelFamily::Qwen38_27b).with_metrics()
}

/// `n` finished interactive conversations, each leaving its system block
/// retained: tokens no other prompt has, the same ones each time it is
/// called. How many found no slot for it, and how many found it still kept.
async fn interactive_prompts(server: &Server, n: u32) -> [usize; 2] {
    let [mut skipped, mut found] = [0, 0];
    let engine = server.active().text_engine().clone();
    for prompt in 0..n {
        let input = ignis_core::types::RequestInput {
            decision: None,
            constrained: None,
            forced_literal: None,
            grammar: None,
            warm_up: false,
            multimodal: None,
            opener_tokens: None,
            user_turn_tokens: None,
            system_block_tokens: Some(48),
            reuse_boundaries: Vec::new(),
            model: "test-model".into(),
            tokens: (0..64).map(|t| 1_000_000 + prompt * 64 + t).collect(),
            params: ignis_core::types::DecodeParams { max_tokens: Some(1), ..Default::default() },
        };
        // A decision's own requests may hold every place for now.
        let (_, mut events) = loop {
            match engine.submit(input.clone(), ignis_core::types::RequestClass::Interactive).await {
                Err(ignis_core::SubmitError::Full) => tokio::task::yield_now().await,
                submitted => break submitted.expect("admitted"),
            }
        };
        while let Some(event) = events.recv().await {
            skipped += usize::from(matches!(event, ignis_core::types::SchedEvent::RetainedSlotSkipped { .. }));
            found += usize::from(matches!(event, ignis_core::types::SchedEvent::PrefixReused { retained: true, .. }));
        }
    }
    [skipped, found]
}

/// Whether `n` interactive prompts all take slots and hold them together.
async fn hold_slots(server: &Server, n: u32) -> bool {
    interactive_prompts(server, n).await == [0, 0] && interactive_prompts(server, n).await == [0, n as usize]
}

/// GitHub #1030 (ADR 0023): earlier interactive prompts hold every retained
/// slot, and a decision, of the `agent` class by default, still finds every
/// prompt it kept: what it keeps is not given up to others, whatever the
/// class of what was there, until no step of it follows. Asked again it loses
/// none either.
#[tokio::test]
async fn a_decision_keeps_its_prompts_over_the_interactive_ones_that_fill_the_slots() {
    let server = the_27bs_server(8, 16);
    assert!(hold_slots(&server, 16).await);
    let app = server.app();
    for (what, found) in [("the first try", [40, 0, 0]), ("a retry", [80, 0, 0])] {
        let (status, response) = decide(&app, &twenty_logs("")).await;
        assert_eq!(status, 200, "{what}: {response}");
        assert_eq!(follower_steps(&server)[1], found, "{what}: claimed, lost, unkept, so far");
        for n in 0..20 {
            assert_eq!(response["answers"][format!("q{n}")]["type"], "locate", "{what}: q{n}: {response}");
        }
    }
}

/// GitHub #1030: what a decision kept is given up like any other prompt once
/// it ended: here answered, or with its questions half asked its client gone,
/// or every later step ended by an error on the card.
#[tokio::test]
async fn a_decision_that_ended_gives_its_slots_up_to_interactive_prompts() {
    let server = the_27bs_server(8, 2);
    let (status, response) = decide(&server.app(), &twenty_logs("")).await;
    assert_eq!((status, follower_steps(&server)[1]), (200, [40, 0, 0]), "{response}");
    assert!(hold_slots(&server, 2).await, "after an answer");

    for failed in [false, true] {
        let compute = Arc::new(Failing(the_27b(), false.into()));
        let server = the_27bs_server_over(compute.clone(), 8, 2);
        let app = server.app();
        let asked = twenty_logs("");
        let mut decision = Box::pin(decide(&app, &asked));
        until_found(&server, 1, &mut decision).await;
        if failed {
            compute.1.store(true, std::sync::atomic::Ordering::SeqCst);
            let (status, response) = decision.await;
            assert_eq!((status, response["answers"]["q19"]["code"].as_str()), (200, Some("engine_gave_up")), "{response}");
            compute.1.store(false, std::sync::atomic::Ordering::SeqCst);
        } else {
            drop(decision);
        }
        assert!(hold_slots(&server, 2).await, "failed: {failed}");
    }
}

/// Run `decision` until `server` counts `steps` of its `found` steps as having
/// claimed their prompt: it is still in flight, and goes no further until it
/// is polled again.
async fn until_found(server: &Server, steps: u64, decision: &mut std::pin::Pin<Box<impl Future<Output = (u16, JsonValue)>>>) {
    let reached = async {
        while follower_steps(server)[1][0] < steps {
            tokio::task::yield_now().await;
        }
    };
    tokio::select! {
        biased;
        () = reached => {}
        (status, response) = decision => panic!("ended before it was stopped: {status} {response}"),
    }
}

/// GitHub #1030: what a group of a decision's questions kept is given up like
/// any other prompt once that group's steps are answered, the decision still
/// in flight: over two lanes its questions go two at a time, and halfway
/// through, what they kept would hold all eight slots were it kept to the
/// end. The decision, taken up again, loses none of its own.
#[tokio::test]
async fn the_slots_a_finished_group_of_questions_held_go_to_others_while_the_decision_runs() {
    let server = the_27bs_server(2, 8);
    let app = server.app();
    let asked = twenty_logs("");
    let mut decision = Box::pin(decide(&app, &asked));
    until_found(&server, 20, &mut decision).await;
    assert!(hold_slots(&server, 4).await, "beside what the group being asked keeps");
    let (status, response) = decision.await;
    assert_eq!((status, follower_steps(&server)[1]), (200, [40, 0, 0]), "{response}");
}

/// GitHub #1030: two decisions at once, each wider than the slots, neither
/// wait for one another nor hang: a question whose prompt found no slot is
/// refused for a retry, as one that lost it, and the next request finds all
/// it needs.
#[tokio::test]
async fn decisions_that_fill_the_slots_between_them_answer_or_refuse_and_never_wait() {
    let server = the_27bs_server(8, 2);
    let app = server.app();
    let asked = twenty_logs("");
    let other = asked.replace("which one failed", "which one was evicted").replace("on node", "at host");
    let (one, two) = tokio::time::timeout(std::time::Duration::from_secs(60), async {
        tokio::join!(decide(&app, &asked), decide(&app, &other))
    })
    .await
    .expect("both end");
    for (status, response) in [one, two] {
        assert_eq!(status, 200, "{response}");
        for n in 0..20 {
            let answer = &response["answers"][format!("q{n}")];
            assert!(answer["type"] == "locate" || answer["code"] == "locate_prefix_lost", "q{n}: {answer}");
        }
    }
    let [claimed, lost, unkept] = follower_steps(&server)[1];
    let (_, response) = decide(&app, &other).await;
    assert_eq!(follower_steps(&server)[1], [claimed + 40, lost, unkept], "{response}");
}

/// GitHub #1025: a records array whose evidence is under one KV page has
/// nothing a slot can keep: its reading reads its whole prompt every time, as
/// its baseline did, so it is answered, each time it is asked, and counted as a prompt never kept rather than as one lost. Every file that
/// serves records.
#[tokio::test]
async fn a_records_array_under_one_page_is_answered_each_time_and_never_counted_lost() {
    for file in [TRELLIS, NVFP4, UNCENSORED_TRELLIS, UNCENSORED_NVFP4] {
        let server = server(compute(file)).with_metrics();
        let app = server.app();
        let (status, first) = decide(&app, &body(&records(2), "")).await;
        assert_eq!((status, first["answers"]["q"]["type"].as_str()), (200, Some("locate")), "{file}: {first}");
        let (status, again) = decide(&app, &body(&records(2), "")).await;
        assert_eq!((status, again["answers"]["q"]["type"].as_str()), (200, Some("locate")), "{file}, asked again: {again}");
        let [reading, found, _] = follower_steps(&server);
        assert_eq!(reading, [0, 0, 2], "{file}: claimed, lost, unkept");
        assert_eq!(found[1], 0, "{file}: none lost");
    }
}

/// GitHub #1032: on a load as it serves, with 64-token pages and a chunk under
/// 64 rows read by other kernels, every step claims what the one before it kept, however
/// short its own turn is and wherever its evidence ends in a page. The
/// evidence is kept where any question over it can resume, so none is
/// refused as lost, one that reasons first included.
#[tokio::test]
async fn a_step_of_any_length_claims_what_the_one_before_it_kept_at_the_served_widths() {
    let mut claimed = 0;
    for (file, family, effort) in [
        (compute(TRELLIS), ModelFamily::Qwen4_35bA3b, ""),
        (compute(NVFP4), ModelFamily::Qwen4_35bA3b, ""),
        (the_27b(), ModelFamily::Qwen38_27b, ""),
        (the_27b(), ModelFamily::Qwen38_27b, r#","reasoning_effort":"low""#),
    ] {
        let scheduler = ConcreteScheduler::with_config(
            SchedulerConfig {
                model: "test-model".into(),
                kv_page_tokens: 64,
                gdn_prefill_min_tokens: 64,
                kv_capacity_pages: 1_000_000,
                ..SchedulerConfig::default()
            },
            file as Arc<dyn ignis_core::Compute>,
        );
        let server = Server::new(Engine::new(Box::new(scheduler)), Box::new(OpenerTemplate))
            .with_family(family)
            .with_decide(DecideGroup { thinking_budget: 3, ..DecideGroup::default() })
            .with_metrics();
        for state in (8..40).map(records).chain((3..20).map(|each| log(3, each))) {
            let (status, response) = decide(&server.app(), &body(&state, effort)).await;
            assert_eq!((status, response["answers"]["q"]["type"].as_str()), (200, Some("locate")), "{family:?}{effort}: {response}");
        }
        let [reading, found, _] = follower_steps(&server);
        assert_eq!([reading[1], found[1]], [0, 0], "{family:?}{effort}: none lost of {reading:?} and {found:?}");
        claimed += reading[0] + found[0];
    }
    assert!(claimed > 100, "the steps claim what is kept: {claimed}");
}

/// A server of `family` over `compute` with one retained slot, and that slot
/// held by a request still generating: nothing a decision asks is kept for
/// its next request until [`Held::let_go`].
struct Held {
    server: Server,
    holder: ignis_core::types::RequestId,
    events: ignis_server::engine::EventStream,
}

impl Held {
    async fn over(compute: Arc<MockCompute>, family: ModelFamily) -> Self {
        Self::holding(compute, family, (0..64).collect()).await
    }

    /// [`Held::over`], the slot held by a request whose prompt is `tokens`.
    async fn holding(compute: Arc<MockCompute>, family: ModelFamily, tokens: Vec<u32>) -> Self {
        let scheduler = ConcreteScheduler::with_config(
            SchedulerConfig {
                model: "test-model".into(),
                retained_slots: 1,
                max_sequence_tokens: 8_000_000,
                kv_capacity_pages: 1_000_000,
                ..SchedulerConfig::default()
            },
            compute as Arc<dyn ignis_core::Compute>,
        );
        let server = Server::new(Engine::new(Box::new(scheduler)), Box::new(ReasoningTemplate))
            .with_family(family)
            .with_decide(DecideGroup { thinking_budget: 3, ..DecideGroup::default() })
            .with_metrics();
        let input = ignis_core::types::RequestInput {
            decision: None,
            constrained: None,
            forced_literal: None,
            grammar: None,
            warm_up: false,
            multimodal: None,
            opener_tokens: None,
            user_turn_tokens: None,
            system_block_tokens: Some(48),
            reuse_boundaries: Vec::new(),
            model: "test-model".into(),
            tokens,
            params: ignis_core::types::DecodeParams { max_tokens: Some(7_000_000), ..Default::default() },
        };
        let engine = server.active().text_engine().clone();
        let (holder, mut events) = engine.submit(input, ignis_core::types::RequestClass::Interactive).await.expect("admitted");
        while !matches!(events.recv().await.expect("it generates"), ignis_core::types::SchedEvent::Token { .. }) {}
        Self { server, holder, events }
    }

    fn lost(&self) -> u64 {
        follower_steps(&self.server)[1][1]
    }

    async fn let_go(&mut self) {
        self.server.active().text_engine().cancel(self.holder);
        while self.events.recv().await.is_some() {}
    }
}

/// GitHub #1025: a follower step that finds the prompt kept for it gone
/// refuses its question by name, retryable, rather than read its whole
/// prompt: here the `choice` that picks finds no slot to keep its text in for
/// the yes/no on its pick. The same question is answered once a slot is free.
#[tokio::test]
async fn a_follower_step_whose_prefix_is_gone_is_refused_by_name_and_answers_on_a_retry() {
    let mut held = Held::over(compute(TRELLIS), ModelFamily::Qwen4_35bA3b).await;
    let app = held.server.app();
    let asked = body(&log(3, 4), "");
    let (status, response) = decide(&app, &asked).await;
    let answer = &response["answers"]["q"];
    assert_eq!((status, answer["code"].as_str()), (200, Some("locate_prefix_lost")), "{response}");
    assert!(answer["message"].as_str().unwrap().contains("retry"), "{answer}");
    assert!(answer.get("segment").is_none() && answer.get("found").is_none(), "no answer from the whole prompt: {answer}");
    assert_eq!(held.lost(), 1);

    held.let_go().await;
    let (status, response) = decide(&app, &asked).await;
    assert_eq!((status, response["answers"]["q"]["type"].as_str()), (200, Some("locate")), "{response}");
}

/// GitHub #1025: a prompt claimed in part is lost as one claimed not at all
/// is. Here another request holds the first pages of a records question's
/// evidence and the one slot, so its baseline keeps nothing past them: the
/// reading claims those pages, reads the rest of its prompt whole, and is
/// refused and counted lost, not counted lost and answered.
#[tokio::test]
async fn a_reading_that_claims_part_of_its_baselines_prefix_is_refused_as_lost() {
    let asked = body(&records(30), "");
    let whole = compute(TRELLIS);
    decide(&server(whole.clone()).app(), &asked).await;
    let first_pages = whole.prefill_calls()[0][0].tokens[..64].to_vec();

    let mut held = Held::holding(compute(TRELLIS), ModelFamily::Qwen4_35bA3b, first_pages).await;
    let (status, response) = decide(&held.server.app(), &asked).await;
    assert_eq!(follower_steps(&held.server)[0], [0, 1, 0], "claimed, lost, unkept");
    assert_eq!((status, response["answers"]["q"]["code"].as_str()), (200, Some("locate_prefix_lost")), "{response}");
    held.let_go().await;
}

/// GitHub #1025: `ignis_locates_total` has the series a log read whole
/// reports on this model, where the 27B's reports none measured: its line
/// named, or nothing found under the cut.
#[tokio::test]
async fn a_log_read_whole_is_counted_by_whether_its_line_was_found() {
    for (cut, found) in [(0.0, "true"), (1.0, "false")] {
        let settings = LocateSettings { log_cut: Some(cut), ..LocateSettings::default() };
        let server = set(server(compute(TRELLIS)), settings).with_metrics();
        let (status, response) = decide(&server.app(), &body(&log(3, 4), r#","compression":"none""#)).await;
        assert_eq!((status, response["answers"]["q"]["type"].as_str()), (200, Some("locate")), "{response}");
        let text = server.metrics.as_ref().unwrap().render();
        let series = format!(r#"ignis_locates_total{{kind="log",method="shortlist",compression="none",found="{found}"}} 1"#);
        assert!(text.contains(&series), "{series}: {text}");
    }
}

/// The 27B's too, and asked with an effort: the reasoning of its "none"
/// variant and of its yes/no is what reads the text the `choice` kept, so
/// each is stopped as it begins, and what was written is billed.
#[tokio::test]
async fn a_reasoned_follower_step_whose_prefix_is_gone_is_refused_as_its_reasoning_begins() {
    let mut held = Held::over(the_27b(), ModelFamily::Qwen38_27b).await;
    let app = held.server.app();
    let asked = body(&log(3, 4), r#","reasoning_effort":"low""#);
    let (status, response) = decide(&app, &asked).await;
    assert_eq!((status, response["answers"]["q"]["code"].as_str()), (200, Some("locate_prefix_lost")), "{response}");
    assert_eq!(held.lost(), 2, "the none variant and the yes/no");
    let written = response["usage"]["output_tokens_details"]["reasoning_tokens"].as_u64().expect("the choice reasoned");
    assert!((3..=5).contains(&written), "the choice's reasoning, and a token at most of each stopped one: {response}");

    held.let_go().await;
    let (status, response) = decide(&app, &asked).await;
    assert_eq!((status, response["answers"]["q"]["type"].as_str()), (200, Some("locate")), "{response}");
}

/// A field moves its file's value: a length shorter than the target
/// refuses it, a cut of 1 leaves every answer unnamed with its ranking kept.
/// On the 27B, which keeps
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

    // GitHub #1022, #1028: both files' records read `found` apart; a cut of 1
    // names nothing, the plain `choice`'s ranking kept.
    for file in [NVFP4, TRELLIS] {
        let app = set(server(compute(file)), LocateSettings { records_count: None, ..every }).app();
        let (status, response) = decide(&app, &body(&records(12), "")).await;
        assert_eq!(status, 200, "{file}: {response}");
        check_shape(&response["answers"]["q"], "records", "none", Some(1.0));
        assert_eq!(response["answers"]["q"]["segment"], JsonValue::Null, "{file}: {response}");
    }

    // The 27B: spec 22's rule and any length, whatever the fields say.
    let plain = server(the_27b()).with_family(ModelFamily::Qwen38_27b);
    let moved = set(server(the_27b()).with_family(ModelFamily::Qwen38_27b), every);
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
    assert_eq!(route_summary(trellis.routes.log), "shortlist found=undetermined cut=0.9929252313509408 segments=10500");
    assert_eq!(route_summary(trellis.routes.folded_log), "shortlist found=picked cut=0.3924370344220374 segments=30000");
    assert_eq!(route_summary(trellis.routes.records), "shortlist found=undetermined_apart cut=0.003027506314926154 segments=3300");
    assert_eq!(route_summary(trellis.routes.prose), "refused");
    let nvfp4 = ignis_core::locate::calibration(hash(NVFP4)).expect("calibrated");
    assert_eq!(route_summary(nvfp4.routes.records), "shortlist found=undetermined_apart cut=0.11007376298083899 segments=3300");
    let the_27b = ignis_core::locate::calibration(ignis_core::locate::calibrated_artifacts().next().unwrap()).unwrap();
    assert_eq!(route_summary(the_27b.routes.prose), "shortlist found=none_option cut=0.5");
}
