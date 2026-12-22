//! GitHub #1002: the **reasoned decision** on the card — the entailment set
//! (`fixtures/entailment/`) asked through `/v1/decide` with a
//! `reasoning_effort`, on the 27B and on Qwen4-35B-A3B, each loaded the way
//! `main` loads it (`load::prepare_model` then `load::load_model`) under
//! `--profile rtx5090`.
//!
//! Before #997, read from the logits, the 27B was right on 17 of the twenty
//! cases and Qwen4-35B-A3B on 18; answering in a chat with thinking on, both
//! were right on 20 of 20, in about two hundred tokens of reasoning a case on
//! the 27B and about a hundred on Qwen4-35B-A3B (GitHub #991). Each case here
//! is asked at the effort the chat measurement ran at, the model's template
//! default (`medium` on the 27B, `high` on Qwen4-35B-A3B), under
//! `undetermined: off`, with the reasoning's text returned; every line prints
//! the case, its probability of yes, the tokens it reasoned and the time it
//! took. The floor, [`REASONED_RIGHT`], was written before the first run and
//! is not moved by one.
//!
//! The reasoning is sampled as a chat's is, from a seed the server gives
//! every request ([`SEED`]), so a run is a reading of one draw. Under
//! `IGNIS_TEST_QWEN4_EXPERTS=nvfp4` Qwen4-35B-A3B's file is the one whose
//! experts are NVFP4, the file the chat measurement was taken on.
//!
//! Machine-local: CI has neither the models' files nor a card. Explicit GPU
//! profile (ADR 0006): a missing artifact or GPU is a skip outside it, a
//! failure under it.

#![cfg(feature = "cuda")]

use std::path::PathBuf;
use std::time::{Duration, Instant};

use axum::body::{Body, to_bytes};
use axum::http::Request;
use ignis_core::compute::ModelFamily;
use ignis_core::gpu_profile;
use serde_json::{Value as JsonValue, json};
use tower::ServiceExt;

#[path = "support/decide_arms.rs"]
mod decide_arms;
#[path = "support/entailment.rs"]
mod entailment;

/// The cases a reasoned decision answers right, at least, on each model:
/// written before the first run. Both models were right on all twenty with
/// thinking on in a chat; one case is left for a reasoning sampled from
/// another seed under the decision's own prompt, and at nineteen the reasoned
/// decision is still right where the readout is not (17 on the 27B, 18 on
/// Qwen4-35B-A3B).
const REASONED_RIGHT: usize = 19;

/// The seed every reasoning is sampled from (`Server::with_seedless_seed`).
const SEED: u64 = 1002;

/// The 27B's arm: the `rtx5090` profile with its values named.
const ARM_27B: &str = "s-fp8-yarn3.5";

/// A model loaded, its router over it. Dropping it shuts the model down,
/// which releases the card before the next load.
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

/// `config`'s load of `path`, served with every reasoning sampled from
/// [`SEED`]; `None` where the profile allows a skip.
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
    let server = ignis_server::Server::from_active(loaded.model.clone())
        .with_request_timeout(Duration::from_secs(300))
        .with_seedless_seed(SEED);
    Some(Loaded { app: Some(server.app()), model: Some(loaded.model) })
}

async fn decide(app: &axum::Router, body: &JsonValue) -> (u16, JsonValue) {
    let request = Request::builder()
        .method("POST")
        .uri("/v1/decide")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .expect("a well-formed request");
    let response = app.clone().oneshot(request).await.expect("the router answers");
    let status = response.status().as_u16();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.expect("a body");
    let json = serde_json::from_slice(&bytes)
        .unwrap_or_else(|e| panic!("the response is JSON: {e}\n{}", String::from_utf8_lossy(&bytes)));
    (status, json)
}

/// Every case asked reasoned at `effort`, in the file's order: how many are
/// right.
async fn reasoned_entailment(app: &axum::Router, model: &str, effort: &str, what: &str) -> usize {
    let fixture = entailment::load_recorded();
    let mut right = 0;
    let mut tokens = Vec::new();
    for case in &fixture.cases {
        let mut body = fixture.request(case, Some(model));
        body["reasoning_effort"] = json!(effort);
        body["undetermined"] = json!("off");
        body["include_reasoning"] = json!(true);
        let started = Instant::now();
        let (status, response) = decide(app, &body).await;
        let seconds = started.elapsed().as_secs_f64();
        assert_eq!(status, 200, "{what} case {}: {response}", case.id);
        let answer = &response["answers"][entailment::QUESTION_ID];
        let p = answer["noul"].as_f64().unwrap_or_else(|| panic!("{what} case {}: {response}", case.id));
        let reasoned = response["usage"]["output_tokens_details"]["reasoning_tokens"].as_u64().expect("it reasoned");
        let ok = (p > 0.5) == case.expected;
        right += usize::from(ok);
        tokens.push(reasoned);
        println!(
            "{what} {:2} {:5} p={p:.4} reasoned={reasoned:4} {seconds:5.2}s {}  {}",
            case.id,
            case.expected,
            if ok { "ok" } else { "WRONG" },
            case.name
        );
        if !ok {
            println!("{what} {:2} reasoning: {}", case.id, answer["reasoning_content"]);
        }
    }
    let mean = tokens.iter().sum::<u64>() as f64 / tokens.len() as f64;
    println!(
        "{what} reasoned right {right}/{} at {effort}; reasoning tokens mean {mean:.0}, max {}",
        fixture.cases.len(),
        tokens.iter().max().copied().unwrap_or(0)
    );
    right
}

#[tokio::test]
#[ignore = "GPU profile only: the 27B's file, and the card exclusively"]
async fn the_27b_answers_the_entailment_set_reasoned() {
    let fixture = entailment::load_recorded();
    let arm = decide_arms::selected(&fixture.measurement.arms, &[ARM_27B]).into_iter().next().expect("the served arm");
    let config = arm.config(&arm.flags());
    let Some(loaded) = load(&config, &decide_arms::artifact()) else { return };
    let app = loaded.app.as_ref().expect("the app is only taken by Drop");
    let right = reasoned_entailment(app, decide_arms::MODEL, "medium", "27b").await;
    assert!(right >= REASONED_RIGHT, "the 27B reasoned right on {right} of 20, under the floor of {REASONED_RIGHT}");
}

#[tokio::test]
#[ignore = "GPU profile only: Qwen4-35B-A3B's file, and the card exclusively"]
async fn qwen4_answers_the_entailment_set_reasoned() {
    let path = ignis_core::flash_next::qwen4_test_artifact();
    let file = if ignis_core::flash_next::qwen4_test_experts_nvfp4() { "nvfp4" } else { "trellis" };
    let model = ModelFamily::Qwen4_35bA3b.model_id();
    let args = ["--profile", "rtx5090", "--reuse-retained-host", "0", "--model-idle-unload", "0", "--model-loop-guard", "off"]
        .map(String::from);
    let ignis_server::config::ConfigOutcome::Config(config) =
        ignis_server::config::resolve(&args, |_| None).expect("the options resolve")
    else {
        unreachable!("flags without --help are a config")
    };
    let config = ignis_server::config::Config { model: model.to_owned(), model_named: true, ..config };
    let Some(loaded) = load(&config, &path) else { return };
    let app = loaded.app.as_ref().expect("the app is only taken by Drop");
    let right = reasoned_entailment(app, model, "high", &format!("qwen4/{file}")).await;
    assert!(right >= REASONED_RIGHT, "Qwen4-35B-A3B reasoned right on {right} of 20, under the floor of {REASONED_RIGHT}");
}
