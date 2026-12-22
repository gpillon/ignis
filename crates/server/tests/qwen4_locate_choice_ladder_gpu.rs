//! GitHub #1009: the measurement behind `decide.locate_choice_segments` —
//! Qwen4-35B-A3B's `locate` by a labelled `choice`, asked over windows of
//! 4 to 623 segments cut from the sets the 27B's `locate` was admitted on
//! (`tools/locate-sets/choice_ladder.py build`), through the server's own
//! route on a load `main` makes under `--profile rtx5090`, no drafter, with
//! the limit lifted past every rung. Every answer is written for
//! `choice_ladder.py judge`
//! (`docs/findings/2026-12-22-qwen4-35b-a3b-locate-by-labelled-choice.md`).
//!
//! A measurement run by hand, not a gate: it reads the ladder from
//! `IGNIS_LOCATE_LADDER` (the directory `build` wrote, an absolute path:
//! cargo runs a test from its crate's directory) and returns at once
//! without it. `IGNIS_LOCATE_LADDER_RUNGS` names the rungs to ask, in order
//! (`4,8,16`); `IGNIS_LOCATE_LADDER_OUT` the directory each rung's
//! `rung-<n>.answers.jsonl` goes to, appended a question at a time, a rerun
//! skipping what it holds; `IGNIS_TEST_QWEN4_EXPERTS=nvfp4` the NVFP4 file.
//!
//! ```text
//! make gpu-run CMD='IGNIS_LOCATE_LADDER=<abs> IGNIS_LOCATE_LADDER_RUNGS=4,8 IGNIS_LOCATE_LADDER_OUT=<abs> \
//!   cargo test -p ignis-server --features cuda --test qwen4_locate_choice_ladder_gpu -- --ignored --nocapture'
//! ```

#![cfg(feature = "cuda")]

use std::collections::BTreeSet;
use std::io::Write;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use axum::body::{Body, to_bytes};
use axum::http::Request;
use ignis_core::compute::ModelFamily;
use serde_json::{Value as JsonValue, json};
use tower::ServiceExt;

async fn decide(app: &axum::Router, body: String) -> (u16, JsonValue) {
    let request = Request::builder().method("POST").uri("/v1/decide").header("content-type", "application/json");
    let response = app.clone().oneshot(request.body(Body::from(body)).expect("a request")).await.expect("the router answers");
    let status = response.status().as_u16();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.expect("a body");
    (status, serde_json::from_slice(&bytes).unwrap_or(JsonValue::Null))
}

#[tokio::test]
#[ignore = "a measurement run by hand: Qwen4-35B-A3B's file, the card, and IGNIS_LOCATE_LADDER"]
async fn qwen4_locate_by_choice_ladder() {
    let Ok(ladder) = std::env::var("IGNIS_LOCATE_LADDER").map(PathBuf::from) else {
        println!("IGNIS_LOCATE_LADDER unset: nothing to ask");
        return;
    };
    let out = PathBuf::from(std::env::var("IGNIS_LOCATE_LADDER_OUT").expect("IGNIS_LOCATE_LADDER_OUT names where the answers go"));
    let rungs: Vec<u32> = std::env::var("IGNIS_LOCATE_LADDER_RUNGS")
        .expect("IGNIS_LOCATE_LADDER_RUNGS names the rungs to ask")
        .split(',')
        .map(|rung| rung.trim().parse().expect("a rung is a number"))
        .collect();
    std::fs::create_dir_all(&out).expect("the answers' directory");

    let path = ignis_core::flash_next::qwen4_test_artifact();
    let args = ["--profile", "rtx5090", "--reuse-retained-host", "0", "--model-idle-unload", "0", "--model-loop-guard", "off", "--spec-backend", "off"]
        .map(String::from)
        .to_vec();
    let ignis_server::config::ConfigOutcome::Config(config) = ignis_server::config::resolve(&args, |_| None).expect("the options resolve")
    else {
        unreachable!("flags without --help are a config")
    };
    let config = ignis_server::config::Config { model: ModelFamily::Qwen4_35bA3b.model_id().to_owned(), model_named: true, ..config };
    let loaded = ignis_server::load::prepare_model(&config, &path)
        .and_then(ignis_server::load::load_model)
        .unwrap_or_else(|e| panic!("load {}: {e}", path.display()));
    let server = ignis_server::Server::from_active(loaded.model.clone())
        .with_request_timeout(Duration::from_secs(600))
        .with_decide(ignis_server::config::schema::DecideGroup {
            locate_choice_segments: u32::MAX,
            ..ignis_server::config::schema::DecideGroup::default()
        });
    let app = server.app();
    println!("{} ({}), {} answer labels of one token", path.display(), if ignis_core::flash_next::qwen4_test_experts_nvfp4() { "nvfp4" } else { "trellis" }, loaded.model.alphabet.len());

    for rung in rungs {
        let questions = std::fs::read_to_string(ladder.join(format!("rung-{rung}.jsonl"))).expect("the rung's questions");
        let answers = out.join(format!("rung-{rung}.answers.jsonl"));
        let done: BTreeSet<String> = std::fs::read_to_string(&answers)
            .unwrap_or_default()
            .lines()
            .filter_map(|line| serde_json::from_str::<JsonValue>(line).ok())
            .filter_map(|row| row["key"].as_str().map(str::to_owned))
            .collect();
        let mut file = std::fs::OpenOptions::new().create(true).append(true).open(&answers).expect("the answers' file");
        let started = Instant::now();
        let (mut asked, mut tokens) = (0usize, 0u64);
        for line in questions.lines().filter(|line| !line.trim().is_empty()) {
            let question: JsonValue = serde_json::from_str(line).expect("a question row");
            let key = question["key"].as_str().expect("a key").to_owned();
            if done.contains(&key) {
                continue;
            }
            let body = question["body"].as_str().expect("a body").to_owned();
            let at = Instant::now();
            let (status, response) = decide(&app, body).await;
            let ms = at.elapsed().as_secs_f64() * 1e3;
            let mut row = json!({"key": key, "status": status, "ms": ms});
            match status {
                200 => {
                    row["answer"] = response["answers"][&key].clone();
                    row["input_tokens"] = response["usage"]["input_tokens"].clone();
                    tokens += response["usage"]["input_tokens"].as_u64().unwrap_or(0);
                }
                _ => {
                    row["code"] = response["error"]["code"].clone();
                    row["message"] = response["error"]["message"].clone();
                }
            }
            writeln!(file, "{row}").expect("an answer written");
            asked += 1;
            if asked % 100 == 0 {
                println!("rung {rung}: {asked} asked, {:.0} s, {tokens} prompt tokens", started.elapsed().as_secs_f64());
            }
        }
        println!("rung {rung}: {asked} asked in {:.0} s, {tokens} prompt tokens", started.elapsed().as_secs_f64());
    }
    drop(app);
    drop(server);
    loaded.model.shut_down();
}
