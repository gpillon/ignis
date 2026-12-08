//! `ignis-bench qwen4` (#807) against a fake server: the in-process mock
//! engine with the server's `/v1/tokenize` and `/metrics`, and a fake in place
//! of `ignis-server` that writes the log lines its load would. CPU-only (ADR
//! 0006).
//!
//! What the unit tests cannot give: which launches run and with which flags,
//! that a context the card refuses is tried shorter and any other refusal is
//! not, and that a launch that did not load leaves its figures unmeasured. The
//! figures off a mock's timers say nothing; no test reads a ratio here.

use crate::common;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use axum::routing::{get, post};
use axum::{Json, Router};
use common::{MockEngine, MAX_MODEL_LEN};
use ignis_bench::expert_cache::Launched;
use ignis_bench::qwen4::{self, Options, Record, Server, Sixteen, Thresholds, CHOSEN, OFF, ON, SIM16, SIM16_LONGEST};
use serde_json::{json, Value};

async fn tokenize(Json(body): Json<Value>) -> Json<Value> {
    let ids: Vec<u32> = body["messages"][0]["content"]
        .as_str()
        .unwrap_or("")
        .split_whitespace()
        .map(|w| w.bytes().fold(7u32, |a, b| a.wrapping_mul(131).wrapping_add(b as u32)))
        .collect();
    Json(json!({ "count": ids.len(), "max_model_len": MAX_MODEL_LEN, "token_ids": ids }))
}

async fn metrics() -> String {
    "ignis_expert_cache_hits_total{class=\"down_k2\",phase=\"decode\"} 50\n".to_string()
}

/// `ignis-server` in place: it refuses what its load would, in its log.
struct FakeServer {
    url: String,
    starts: Arc<Mutex<Vec<Vec<String>>>>,
    /// The longest context the card holds.
    holds: u32,
    /// No MTP companion beside the artifact.
    no_companion: bool,
    /// The start that finds a port taken, before it writes any log.
    port_taken_at: Option<usize>,
}

fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter().position(|a| a == name).map(|i| args[i + 1].as_str())
}

impl Server for FakeServer {
    fn start(&mut self, args: &[String], dir: &Path) -> Result<Launched, String> {
        let start = {
            let mut starts = self.starts.lock().unwrap();
            starts.push(args.to_vec());
            starts.len() - 1
        };
        if self.port_taken_at == Some(start) {
            return Err("port 18787 is taken: nothing started".to_string());
        }
        let refused = |error: &str| {
            let line = json!({ "event_name": "ignis.model.load_failed", "attributes": { "error": error } });
            std::fs::write(dir.join("server.log"), line.to_string()).unwrap();
            Err("the server exited (exit code: 1) before it served".to_string())
        };
        if self.no_companion && flag(args, "--spec-backend") == Some("mtp") {
            return refused("the MTP companion is missing");
        }
        if flag(args, "--model-max-context").unwrap().parse::<u32>().unwrap() > self.holds {
            return refused("the VRAM plan needs more; shrink it with a smaller --model-max-context");
        }
        let pool = if flag(args, "--vram-budget-bytes").is_some() { 12u64 << 30 } else { 0 };
        let log = [
            json!({ "event_name": "ignis.runtime.flash_next_host_plan",
                "attributes": { "planned_bytes": 14u64 << 30, "margin_bytes": 4u64 << 30, "expert_pool_bytes": pool } }),
            json!({ "event_name": "ignis.runtime.flash_next_plan", "attributes": { "expert_cache_bytes": 9u64 << 30 } }),
        ];
        std::fs::write(dir.join("server.log"), log.map(|l| l.to_string()).join("\n")).unwrap();
        Ok(Launched { base: self.url.clone(), metrics: self.url.clone() })
    }

    fn stop(&mut self) {}
}

/// The scenario's run at lengths a mock answers quickly.
fn options(name: &str) -> Options {
    let out: PathBuf = std::env::temp_dir().join(format!("ignis-qwen4-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out);
    Options {
        out,
        lanes: vec![1, 2],
        chunks: vec![1024, 2048],
        context: 131_072 + MAX_MODEL_LEN,
        ttft_tokens: 200,
        long_ttft_tokens: 400,
        samples: 1,
        reply_tokens: 16,
        ..Options::new("server".to_string(), "qwen4.ninfer".to_string())
    }
}

fn run(name: &str, holds: u32, no_companion: bool) -> (Record, Vec<Vec<String>>) {
    run_with(name, holds, no_companion, None)
}

fn run_with(name: &str, holds: u32, no_companion: bool, port_taken_at: Option<usize>) -> (Record, Vec<Vec<String>>) {
    run_of(options(name), holds, no_companion, port_taken_at)
}

fn run_of(opts: Options, holds: u32, no_companion: bool, port_taken_at: Option<usize>) -> (Record, Vec<Vec<String>>) {
    let engine = MockEngine::start_with(Router::new().route("/v1/tokenize", post(tokenize)).route("/metrics", get(metrics)));
    let starts = Arc::new(Mutex::new(Vec::new()));
    let mut server = FakeServer { url: engine.url().to_string(), starts: Arc::clone(&starts), holds, no_companion, port_taken_at };
    let record = qwen4::run(&opts, &mut server);
    let saved: Record = serde_json::from_str(&std::fs::read_to_string(opts.out.join("qwen4.json")).unwrap()).unwrap();
    assert_eq!(saved, record, "the record is on disk");
    let starts = starts.lock().unwrap().clone();
    (record, starts)
}

fn names(record: &Record) -> Vec<&str> {
    record.launches.iter().map(|l| l.name.as_str()).collect()
}

#[test]
fn a_run_measures_every_launch_and_the_chosen_defaults_answer_a_request_near_the_context() {
    let (record, starts) = run("whole", 1 << 20, false);
    assert_eq!(names(&record), [OFF, ON, "chunk 2048", CHOSEN, SIM16, SIM16_LONGEST]);
    for launch in &record.launches {
        assert!(launch.errors.is_empty(), "{}: {:?}", launch.name, launch.errors);
    }
    let off = record.launch(OFF).unwrap();
    assert_eq!(off.cells.iter().map(|c| c.lanes).collect::<Vec<_>>(), [1, 2]);
    assert!(off.cells.iter().all(|c| c.decode_tok_s.is_some() && c.ttft_ms.is_some()) && off.long_ttft_ms.is_some());
    assert_eq!(off.setting.context, MAX_MODEL_LEN, "the context the server says it runs, not the one asked");

    let long = record.launch(CHOSEN).unwrap().long_request.clone().unwrap();
    assert!((MAX_MODEL_LEN * 95 / 100..MAX_MODEL_LEN).contains(&long.prompt_tokens), "{long:?}");

    let sim = record.launch(SIM16).unwrap();
    assert_eq!(sim.plan.as_ref().unwrap().experts_in_ram(), 0.25);
    assert!(matches!(qwen4::sixteen(&record, &Thresholds { decode_16gb_min: 0.1, context_16gb_min: 1, ..Thresholds::default() }), Sixteen::Usable(_)));

    let backends: Vec<_> = starts.iter().map(|args| (flag(args, "--profile").unwrap(), flag(args, "--spec-backend").unwrap())).collect();
    assert_eq!(backends[..3], [("rtx5090", "off"), ("rtx5090", "mtp"), ("rtx5090", "off")]);
    assert_eq!(backends[4..], [("none", "off"), ("none", "off")]);
    assert_eq!(flag(&starts[4], "--vram-budget-bytes"), Some("15753940042"));
    assert_eq!(flag(&starts[2], "--model-prefill-chunk"), Some("2048"));
}

#[test]
fn a_context_the_card_refuses_is_tried_shorter() {
    let (record, starts) = run("ladder", 131_072, false);
    let chosen = record.launch(CHOSEN).unwrap();
    assert_eq!(chosen.refused_contexts, [131_072 + MAX_MODEL_LEN]);
    assert!(chosen.long_request.is_some(), "{:?}", chosen.errors);
    let asked: Vec<_> = starts[3..5].iter().map(|args| flag(args, "--model-max-context").unwrap()).collect();
    assert_eq!(asked, ["151072", "85536"]);
}

#[test]
fn a_launch_refused_for_another_reason_is_not_measured_and_says_why() {
    let (record, starts) = run("companion", 1 << 20, true);
    let on = record.launch(ON).unwrap();
    assert_eq!(on.errors, ["the MTP companion is missing"]);
    assert!(on.cells.is_empty() && on.refused_contexts.is_empty());
    assert_eq!(qwen4::choose(&record, &Thresholds::default()).speculation.value, None);
    // What was not chosen stays as the profile has it.
    assert_eq!(flag(&starts[3], "--spec-backend"), Some("off"));
}

#[test]
fn a_start_that_wrote_no_log_is_not_judged_by_the_one_before_it() {
    // The fourth launch's first context is refused; its second start never ran.
    let (record, _) = run_with("port", 131_072, false, Some(4));
    let chosen = record.launch(CHOSEN).unwrap();
    assert_eq!(chosen.refused_contexts, [131_072 + MAX_MODEL_LEN]);
    assert_eq!(chosen.errors, ["port 18787 is taken: nothing started"]);
}

#[test]
fn a_prompt_length_that_cannot_be_measured_leaves_the_others_their_figures() {
    let (record, _) = run_of(Options { long_ttft_tokens: 0, ..options("one-length") }, 1 << 20, false, None);
    let off = record.launch(OFF).unwrap();
    assert!(off.cells.iter().all(|c| c.ttft_ms.is_some()), "{off:?}");
    assert_eq!(off.long_ttft_ms, None);
    assert!(off.errors[0].starts_with("time to first token of 0, 1 at once: "), "{:?}", off.errors);
}
