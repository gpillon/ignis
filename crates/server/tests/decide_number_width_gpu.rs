//! Spec 09 acceptance 3: a width that can hold the value reads it (GitHub
//! #254) -- never wrong with confidence, and wrong at most twice in 21.
//!
//! The fix for #254 is a **clause in a prompt** and nothing else — there is
//! no padding code, only an instruction that was missing. `numbers.rs` pins
//! the clause's presence at every width, which catches a reword; only the
//! card catches the thing that actually matters, which is whether the model
//! obeys it.
//!
//! What this walks is the failure as it was reported: `digits: 3` over
//! evidence saying "failing for 3 days" answering **300**, with the first
//! digit at p = 0.998 so that nothing in the trace flagged it. Before the
//! clause, 11 of these 21 cells read their truth; after it, all 21 do
//! (`docs/findings/2026-09-21-the-number-prompt-declares-an-alignment.md`).
//!
//! What is asserted is that failure's signature, not every cell's value
//! (GitHub #259). A miss whose first digit the model held at p >= 0.9 is
//! the clause gone, and fails on its own. Otherwise at most two of the 21
//! fitting cells may miss: the clause took the count from 10 misses to 0,
//! and a cell on a near-tie can flip on roundings that are each correct --
//! "47 invoices" at two digits reads 47 under BF16 (p = 0.94) and 4 under
//! hq-e8-2b with prompt reuse (p = 0.68), on an engine whose hq reads agree
//! with BF16 to one rounding
//! (`docs/findings/2026-09-22-decide-number-width-47-is-a-near-tie.md`).
//! The test runs the served shape, hq with reuse, like its siblings.
//!
//! Widths **narrower** than the truth are asked and printed but not
//! asserted: a three-digit value in a two-digit field can only be
//! truncated, and that is not a fault to fix.
//!
//! Every truth is stated literally in its own evidence — none of these asks
//! the model to compute — because what is under test is the *rendering* of a
//! number and not the model's arithmetic, which this change does not touch.
//!
//! Four questions at six widths is twenty-four prefills of a couple of
//! hundred tokens with one to six decoded tokens each: a few seconds of card
//! time.
//!
//! Every request is asked with `"undetermined": "off"` (GitHub #1001): the
//! prompt these figures were measured on, whatever the server's default.
//!
//! Explicit GPU profile (ADR 0006, GitHub #38): outside `IGNIS_GPU_PROFILE=1`
//! a missing artifact or an unavailable GPU is a **skip**; under the profile
//! the same condition is a **hard failure**.

#![cfg(feature = "cuda")]

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use axum::body::{Body, to_bytes};
use axum::http::Request;
use serde_json::Value as JsonValue;
use tower::ServiceExt;

use ignis_artifact::{FrontendSet, Reader};
use ignis_artifact::machine_path;
use ignis_core::gpu_profile;
use ignis_server::Server;
use ignis_server::engine::Engine;
use ignis_server::numbers::DIGITS;
use ignis_server::runtime::{EngineShape, cuda_scheduler};
use ignis_server::telemetry::SystemClock;

fn artifact() -> PathBuf { machine_path("IGNIS_ARTIFACT_27B") }
const MODEL: &str = "qwen3.8-27b";

/// A live server over the real GPU-backed scheduler, text only.
///
/// The model thread owns the GPU-resident state and frees it only when it
/// exits, so the router is dropped before the thread is joined — the shape
/// `decide_point_gpu.rs` uses, and for the same reason.
struct Harness {
    app: Option<axum::Router>,
    metrics: axum::Router,
    driver: Option<std::thread::JoinHandle<()>>,
}

impl Harness {
    fn app(&self) -> &axum::Router {
        self.app.as_ref().expect("the app is only taken by Drop")
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        drop(self.app.take());
        if let Some(driver) = self.driver.take() {
            let _ = driver.join();
        }
    }
}

fn harness(speculation: Option<ignis_core::Speculation>) -> Option<Harness> {
    let path = &artifact();
    if !path.exists() && gpu_profile::skip_or_fail(&format!("artifact absent: {}", path.display())) {
        return None;
    }
    let reader = Reader::open(path).unwrap_or_else(|e| panic!("open artifact: {e}"));
    let frontend = FrontendSet::from_reader(&reader).unwrap_or_else(|e| panic!("frontend: {e}"));
    let eos = frontend
        .eos_token_id()
        .unwrap_or_else(|| panic!("qwen3.8-27b generation config must carry eos_token_id"));
    let scheduler = match cuda_scheduler(path, MODEL.into(), eos, EngineShape { speculation, ..EngineShape::default() }) {
        Ok((scheduler, _reservations)) => scheduler,
        Err(e) => {
            if gpu_profile::skip_or_fail(&format!("cuda_scheduler: {e}")) {
                return None;
            }
            unreachable!("skip_or_fail panics under the profile");
        }
    };
    let (engine, driver) = Engine::with_clock_and_driver(Box::new(scheduler), Arc::new(SystemClock));
    let provider = ignis_server::artifact_template::ArtifactTemplateProvider::new(frontend);
    let server = Server::new(engine, Box::new(provider))
        .with_metrics()
        .with_request_timeout(Duration::from_secs(180));
    let metrics = server.metrics_app().expect("metrics are on");
    Some(Harness { app: Some(server.app()), metrics, driver: Some(driver) })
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

/// The counter `name` on the metrics listener, 0 where the series is not
/// there yet: `ignis_speculative_rounds_total` appears at the load's first
/// verify round.
async fn counter(metrics: &axum::Router, name: &str) -> u64 {
    let (status, text) = send(metrics, "GET", "/metrics", None).await;
    assert_eq!(status, 200, "{text}");
    text.lines()
        .find_map(|line| line.strip_prefix(name).and_then(|rest| rest.strip_prefix(' ')))
        .map_or(0, |value| value.trim().parse::<f64>().expect("a count") as u64)
}

/// The counter `name` once `ignis_requests_completed_total` has reached
/// `completed`: a request's rounds land after the response that ends it.
async fn settled(metrics: &axum::Router, name: &str, completed: u64) -> u64 {
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    while counter(metrics, "ignis_requests_completed_total").await < completed {
        assert!(std::time::Instant::now() < deadline, "{completed} requests never completed");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    counter(metrics, name).await
}

/// The evidence that produced the report, and one whose truths are two and
/// three digits wide so that "the width that fits" is not a constant.
const COMPLAINT: &str = "Help! My payouts have been failing for 3 days. I've emailed twice and \
                         nobody has replied. If this isn't fixed by Friday I'm moving to another \
                         provider.";
const BATCH: &str = "Our batch job processed 47 invoices today and rejected 128 of them. It has \
                     been running for 6 days.";

const CASES: &[(&str, &str, &str, u64)] = &[
    (COMPLAINT, "days", "For how many days have the payouts been failing?", 3),
    (COMPLAINT, "emails", "How many emails has the customer sent?", 2),
    (BATCH, "invoices", "How many invoices were processed?", 47),
    (BATCH, "rejected", "How many invoices were rejected?", 128),
];

/// A miss at or above this first-digit probability is #254's failure (300
/// for 3 at p = 0.998), not a near-tie.
const CONFIDENT: f64 = 0.9;
/// Misses tolerated among the 21 fitting cells, all below [`CONFIDENT`]:
/// the clause took 10 to 0, so 2 sits far from both.
const MAX_MISSES: usize = 2;

#[tokio::test]
#[ignore = "GPU"]
async fn a_width_that_holds_the_value_is_never_read_wrong_with_confidence() {
    let Some(harness) = harness(None) else { return };
    let mut wrong = Vec::new();
    let mut fitting = 0;
    for (state, name, criterion, truth) in CASES {
        let own_width = truth.to_string().len() as u32;
        for digits in DIGITS {
            let body = format!(
                r#"{{"state":"{state}","model":"{MODEL}","undetermined":"off","questions":{{"q":{{"type":"number","instructions":"{criterion}","digits":{digits}}}}}}}"#
            );
            let (status, response) = decide(harness.app(), body).await;
            assert_eq!(status, 200, "{name}@{digits}: {response}");
            let answer = &response["answers"]["q"];
            assert_eq!(answer["type"], "number", "{name}@{digits}: {response}");
            let number = answer["number"].as_u64().expect("a whole number");
            let first = answer["digits"][0]["probability"].as_f64().expect("a probability");
            println!(
                "{name:9} truth={truth:4} width={digits} -> {number:7}{} first={first:.3}",
                if number == *truth { " *" } else { "  " }
            );
            // A field narrower than the value can only truncate, which is
            // the one thing this change does not claim to fix.
            if digits >= own_width {
                fitting += 1;
                if number != *truth {
                    wrong.push((
                        first,
                        format!("{name} read {number} for {truth} at {digits} digits (first={first:.3})"),
                    ));
                }
            }
        }
    }
    assert_eq!(fitting, 21, "the widths that can hold each truth");
    let confident: Vec<&String> =
        wrong.iter().filter(|(first, _)| *first >= CONFIDENT).map(|(_, cell)| cell).collect();
    let misses: Vec<&String> = wrong.iter().map(|(_, cell)| cell).collect();
    assert!(
        confident.is_empty() && wrong.len() <= MAX_MISSES,
        "a field that can hold the value was read wrong: {} confidently (first digit p >= \
         {CONFIDENT}): {confident:?}; {} of {fitting} in all (at most {MAX_MISSES}): {misses:?}\n\
         The clause in `number_system` is the whole fix for this — there is no padding code — so \
         a failure here means the model stopped obeying it, which is \
         docs/findings/2026-09-21-the-number-prompt-declares-an-alignment.md moving.",
        confident.len(),
        wrong.len(),
    );
}

/// GitHub #996: under each of the 27B's drafters every cell above, and each
/// truth asked as a `scalar`, reads as on a load without a drafter, every
/// digit's probability included, and runs no verify round. A constrained
/// decode draws each token under its step's set, which takes no draft, and
/// ends on the round that draws its last token; the round after it held no
/// set, and the leaf ran it as a verify round, drafting for a token nobody
/// reads. A chat on the same load runs verify rounds, which is what makes the
/// count a reading. Ten more decodes of one cell are timed on each load.
#[tokio::test]
#[ignore = "GPU"]
async fn under_each_drafter_a_constrained_decode_reads_as_without_one_and_runs_no_verify_round() {
    const ROUNDS: &str = "ignis_speculative_rounds_total";
    let mut plain: Option<Vec<JsonValue>> = None;
    let mut verified = Vec::new();
    for (drafts, backend) in [
        ("off", None),
        ("mtp", Some(ignis_core::SpeculativeBackend::Mtp)),
        ("dflash2", Some(ignis_core::SpeculativeBackend::Dflash2)),
    ] {
        let speculation = backend.map(|backend| ignis_core::Speculation::new(backend, 7).expect("a window of 7"));
        let Some(harness) = harness(speculation) else { return };
        let mut answers = Vec::new();
        for (state, name, criterion, _) in CASES {
            let mut questions: Vec<String> = DIGITS
                .map(|digits| format!(r#"{{"type":"number","instructions":"{criterion}","digits":{digits}}}"#))
                .collect();
            questions.push(format!(r#"{{"type":"scalar","instructions":"{criterion}"}}"#));
            for question in questions {
                let body = format!(r#"{{"state":"{state}","model":"{MODEL}","undetermined":"off","questions":{{"q":{question}}}}}"#);
                let (status, response) = decide(harness.app(), body).await;
                assert_eq!(status, 200, "{drafts} {name}: {response}");
                answers.push(response["answers"]["q"].clone());
            }
        }
        let cell = format!(
            r#"{{"state":"{BATCH}","model":"{MODEL}","undetermined":"off","questions":{{"q":{{"type":"number","instructions":"How many invoices were rejected?","digits":3}}}}}}"#
        );
        let mut ms = Vec::new();
        for _ in 0..10 {
            let start = std::time::Instant::now();
            let (status, response) = decide(harness.app(), cell.clone()).await;
            ms.push(start.elapsed().as_secs_f64() * 1e3);
            assert_eq!(status, 200, "{drafts}: {response}");
        }
        ms.sort_by(f64::total_cmp);
        println!("{drafts} one number of three digits, ten times: median {:.1} ms, {:.1} to {:.1}", ms[5], ms[0], ms[9]);
        let decodes = answers.len() as u64 + 10;
        let closing = settled(&harness.metrics, ROUNDS, decodes).await;
        if closing > 0 {
            verified.push(format!("{drafts}: {closing} verify rounds over {decodes} constrained decodes"));
        }
        let Some(plain) = &plain else {
            plain = Some(answers);
            continue;
        };
        assert_eq!(&answers, plain, "{drafts}: a constrained decode reads otherwise than on a load without a drafter");
        // The counter is this load's: a chat runs verify rounds.
        let chat = format!(r#"{{"model":"{MODEL}","temperature":0,"enable_thinking":false,"max_tokens":16,"messages":[{{"role":"user","content":"Count from one to ten."}}]}}"#);
        let (status, text) = send(harness.app(), "POST", "/v1/chat/completions", Some(chat)).await;
        assert_eq!(status, 200, "{drafts}: {text}");
        let rounds = settled(&harness.metrics, ROUNDS, decodes + 1).await - closing;
        let content: JsonValue = serde_json::from_str(&text).expect("a chat completion");
        println!("{drafts} verify rounds: {closing} over {decodes} constrained decodes, {rounds} over one chat of 16 tokens: {}", content["choices"][0]["message"]["content"]);
        assert!(rounds > 0, "{drafts}: the chat ran no verify round, so the count proves nothing");
    }
    assert!(verified.is_empty(), "a constrained decode ran a verify round: {verified:?}");
}
