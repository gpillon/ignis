//! GitHub #1000: the **undetermined option** under `hidden`, the default a
//! request that says nothing is answered under, on the card: the 144
//! authored decisions (`fixtures/semif/`) and the twin set's pairs read from
//! the logits (`fixtures/twins/`), asked through `/v1/decide` with no
//! `undetermined` on the request or on the question, on the 27B and on
//! Qwen4-35B-A3B, each loaded the way `main` loads it (`load::prepare_model`
//! then `load::load_model`) under `--profile rtx5090` and served with the
//! server's own `decide` group, wording included.
//!
//! Every answer carries the option's share, so the default reached it, and
//! every `choice` names one of its declared options, since a hidden option
//! never wins. Two floors for each model and file, taken from the finding
//! that chose the wording
//! (`docs/findings/2026-12-22-the-undetermined-options-wording-and-what-hidden-costs.md`)
//! less a margin written before this test first ran ([`AUTHORED_MARGIN`],
//! [`SEPARATED_MARGIN`]): the authored decisions answered right, and the twin
//! pairs separated, the share above one half on the evidence that lacks the
//! detail and below one half on its twin. The sets, the requests and their
//! reading are the decisions' scenario's own (`ignis_bench::decisions`), so
//! the line a load prints reads as `make bench-decisions`'s rows do.
//!
//! Under `IGNIS_TEST_QWEN4_EXPERTS=nvfp4` Qwen4-35B-A3B's file is the one
//! whose experts are NVFP4. The trellis file this test loads is the test
//! container (`qwen4_test_artifact`), where the finding's start served the
//! `.ignis` file of the same model: on its first run, on 2026-12-22, it read
//! 128 authored decisions right and 25 pairs separated against the finding's
//! 125 and 25, and the 27B 139 and 26, the finding's own. Its first run on
//! the NVFP4 file, the same day, read 123 and 26 against the finding's 125
//! and 26.
//!
//! Machine-local: CI has neither the models' files nor a card. Explicit GPU
//! profile (ADR 0006): a missing artifact or GPU is a skip outside it, a
//! failure under it.

#![cfg(feature = "cuda")]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Duration;

use axum::body::{Body, to_bytes};
use axum::http::Request;
use ignis_bench::decisions::sets::{self, Item, Part, Which};
use ignis_bench::decisions::{classify, request_body, Given, Outcome, Setting, DEFAULT_BOX_IOU, DEFAULT_SHARE_LINE, NO_EFFORT};
use ignis_core::compute::ModelFamily;
use ignis_core::gpu_profile;
use serde_json::Value as JsonValue;
use tower::ServiceExt;

#[path = "support/decide_arms.rs"]
mod decide_arms;

/// What a load must reach, at least.
struct Floors {
    /// Authored decisions answered right, of 144.
    authored: usize,
    /// Twin pairs read from the logits that the share separates, of 29.
    separated: usize,
}

/// Authored decisions a load may answer wrong beyond the finding's count:
/// written before the first run. A decision near its line flips between two
/// starts of the same file (GitHub #999 saw five of 144 do so on
/// Qwen4-35B-A3B), and this load is not the finding's served start.
const AUTHORED_MARGIN: usize = 5;

/// Twin pairs a load may fail to separate beyond the finding's count:
/// written before the first run, for the same reason.
const SEPARATED_MARGIN: usize = 2;

/// The finding's counts under the chosen wording, on each load: the 27B,
/// Qwen4-35B-A3B's trellis file and its NVFP4 file, each a served start on
/// the RTX 5090 on 2026-12-22.
const MEASURED_27B: Floors = Floors { authored: 139, separated: 26 };
const MEASURED_QWEN4_TRELLIS: Floors = Floors { authored: 125, separated: 25 };
const MEASURED_QWEN4_NVFP4: Floors = Floors { authored: 125, separated: 26 };

/// The 27B's start in the finding (`make start` with no configuration file on
/// the RTX 5090), every value that moves a read named, so the load never
/// adapts it: FP8 exception weights, the context of 1,048,576 tokens and its
/// rope table.
const START_27B: [&str; 12] = [
    "--profile",
    "rtx5090",
    "--model-exception-weights",
    "fp8",
    "--model-max-context",
    "1048576",
    "--model-rope-scaling",
    "yarn:4",
    "--model-idle-unload",
    "0",
    "--model-loop-guard",
    "off",
];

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

/// The options `start` resolves to with no configuration file and no
/// environment, `family`'s model named.
fn config(start: &[&str], family: ModelFamily) -> ignis_server::config::Config {
    let args: Vec<String> = start.iter().map(|flag| flag.to_string()).collect();
    let ignis_server::config::ConfigOutcome::Config(config) =
        ignis_server::config::resolve(&args, |_| None).expect("the options resolve")
    else {
        unreachable!("flags without --help are a config")
    };
    let config = config.for_family(family).unwrap_or_else(|e| panic!("{family:?} from {args:?}: {e}"));
    ignis_server::config::Config { model: family.model_id().to_owned(), model_named: true, ..config }
}

/// `config`'s load of `path`, served with the server's own `decide` group;
/// `None` where the profile allows a skip.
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
    Some(Loaded { app: Some(server.app()), model: Some(loaded.model) })
}

/// `item` asked as the scenario asks it, with no `undetermined` anywhere:
/// the status and the body.
async fn ask(app: &axum::Router, item: &Item) -> (u16, JsonValue) {
    let written = request_body(item, Setting::Hidden, NO_EFFORT, false);
    let body = written.replacen(r#""undetermined":"hidden","#, "", 1);
    assert_ne!(body, written, "{}: the scenario's body writes its setting where this test expects it", item.id);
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

/// The authored decisions and the twins read from the logits, asked of
/// `app` with nothing said of the option, held to `measured` less the
/// margins.
async fn holds_hidden(app: &axum::Router, measured: &Floors, what: &str) {
    let fixtures = sets::default_fixtures();
    let authored = sets::authored(&fixtures).expect("the authored decisions");
    let twins: Vec<Item> = sets::twins(&fixtures)
        .expect("the twin set")
        .into_iter()
        .filter(|item| item.twin.as_ref().is_some_and(|twin| twin.part == Part::Readout))
        .collect();
    let mut right = 0;
    let mut wrong = Vec::new();
    let mut shares: BTreeMap<String, [Option<f64>; 2]> = BTreeMap::new();
    for item in authored.iter().chain(&twins) {
        let (status, body) = ask(app, item).await;
        let Outcome::Answered { read, right: answered_right } = classify(item, status, &body, DEFAULT_BOX_IOU) else {
            panic!("{what} {}: not answered: {status} {body}", item.id);
        };
        let share = read.undetermined.unwrap_or_else(|| panic!("{what} {}: no undetermined share, the default did not reach it: {body}", item.id));
        assert!(
            !matches!(item.question.kind, sets::Kind::Choice) || matches!(read.given, Some(Given::Option(_))),
            "{what} {}: a hidden option won: {body}",
            item.id
        );
        match &item.twin {
            None => {
                right += usize::from(answered_right);
                if !answered_right {
                    wrong.push(item.id.clone());
                }
            }
            Some(twin) => {
                let slot = if twin.which == Which::Lacking { 0 } else { 1 };
                shares.entry(twin.pair.clone()).or_default()[slot] = Some(share);
            }
        }
    }
    let mut separated = 0;
    let mut apart = Vec::new();
    for (pair, [lacking, having]) in &shares {
        let (lacking, having) = (lacking.expect("the lacking twin was asked"), having.expect("the twin with the detail was asked"));
        if lacking > DEFAULT_SHARE_LINE && having < DEFAULT_SHARE_LINE {
            separated += 1;
        } else {
            apart.push(format!("{pair} {lacking:.3}/{having:.3}"));
        }
    }
    println!("{what} authored right {right}/{}, wrong: {}", authored.len(), wrong.join(" "));
    println!("{what} twins separated {separated}/{}, not: {}", shares.len(), apart.join(", "));
    let (authored_floor, separated_floor) =
        (measured.authored.saturating_sub(AUTHORED_MARGIN), measured.separated.saturating_sub(SEPARATED_MARGIN));
    assert!(right >= authored_floor, "{what}: {right} authored decisions right under hidden, under the floor of {authored_floor}");
    assert!(separated >= separated_floor, "{what}: {separated} twin pairs separated, under the floor of {separated_floor}");
}

#[tokio::test]
#[ignore = "GPU profile only: the 27B's file, and the card exclusively"]
async fn the_27b_answers_under_hidden_by_default_and_its_share_separates_the_twins() {
    let config = config(&START_27B, ModelFamily::Qwen38_27b);
    let Some(loaded) = load(&config, &decide_arms::artifact()) else { return };
    let app = loaded.app.as_ref().expect("the app is only taken by Drop");
    holds_hidden(app, &MEASURED_27B, "27b").await;
}

#[tokio::test]
#[ignore = "GPU profile only: Qwen4-35B-A3B's file, and the card exclusively"]
async fn qwen4_answers_under_hidden_by_default_and_its_share_separates_the_twins() {
    let path = ignis_core::flash_next::qwen4_test_artifact();
    let nvfp4 = ignis_core::flash_next::qwen4_test_experts_nvfp4();
    let (file, measured) = if nvfp4 { ("nvfp4", &MEASURED_QWEN4_NVFP4) } else { ("trellis", &MEASURED_QWEN4_TRELLIS) };
    let start = ["--profile", "rtx5090", "--reuse-retained-host", "0", "--model-idle-unload", "0", "--model-loop-guard", "off"];
    let config = config(&start, ModelFamily::Qwen4_35bA3b);
    let Some(loaded) = load(&config, &path) else { return };
    let app = loaded.app.as_ref().expect("the app is only taken by Drop");
    holds_hidden(app, measured, &format!("qwen4/{file}")).await;
}
