//! `ignis-bench qwen4-compare` (#811) against a fake server: the in-process
//! mock engine with the server's `/v1/tokenize`, and a fake in place of
//! `ignis-server` that writes the lines a load would. CPU-only (ADR 0006).
//!
//! What the unit tests cannot give: which builds start in which order on which
//! flags, what is skipped, what voids a run, and that the requests of a
//! recorded session are sent and not kept. The figures off a mock's timers say
//! nothing; no test reads a ratio here.

use crate::common;

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::routing::{get, post};
use axum::{Json, Router};
use common::{MockEngine, MockState, MAX_MODEL_LEN};
use ignis_bench::chain_budget::{Class, KernelShares, Read, Stage, PARTS};
use ignis_bench::expert_cache::Launched;
use ignis_bench::qwen4_compare::{self, exit_code, render, Arm, Drafting, Options, Prompts, Record, Servers};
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

/// The drafts counted, and (GitHub #929) the VRAM plan of a 16 GB card's
/// load on a host whose CUDA context is 450,000,000 bytes.
async fn drafted() -> String {
    let plan = "ignis_vram_budget_bytes 15315334272\nignis_vram_reserved_bytes{line=\"cuda_context\"} 450000000\n\
                ignis_vram_reserved_bytes{line=\"expert_cache\"} 7768344336\n";
    "ignis_speculative_rounds_total 10\nignis_speculative_drafted_tokens_total 20\nignis_speculative_accepted_tokens_total 15\n".to_string() + plan
}

async fn drafted_nothing() -> String {
    String::new()
}

/// The server's clock, as the fake writes it: a request's first token
/// [`WRITING_US`] before its end.
const WRITING_US: u64 = 10_000;

/// Writes the marks of a request every few milliseconds, whoever asks.
fn keep_time(path: PathBuf, stop: Arc<AtomicBool>) {
    std::thread::spawn(move || {
        let mut log = std::fs::OpenOptions::new().create(true).append(true).open(path).unwrap();
        let mut at = 1_000_000u64;
        while !stop.load(Ordering::SeqCst) {
            let parts: BTreeMap<&str, u64> = PARTS.iter().map(|p| (p.0, 1)).collect();
            at += 2 * WRITING_US;
            let lines: String = [("submitted", at), ("first_token", at + 1000), ("done", at + 1000 + WRITING_US)]
                .map(|(mark, unix_us)| format!("ignis chain timing {}\n", json!({ "mark": mark, "unix_us": unix_us, "gpu_us": 1, "parts": parts })))
                .concat();
            log.write_all(lines.as_bytes()).unwrap();
            std::thread::sleep(Duration::from_millis(2));
        }
    });
}

struct Fake {
    url: String,
    /// The second build has no DFlash2.
    config_source: &'static str,
    /// The compilers that run beside the first start.
    beside: Vec<String>,
    /// The first build's clock.
    clock: bool,
    /// The n-gram rows each start's load reports, (hot_bytes, whole_table), by start number; the last repeats.
    rows: Vec<(u64, bool)>,
    /// GitHub #850: the plan line a start's load writes, by build and start
    /// number: (KV pool tokens, expert cache bytes, adapted); none for `None`.
    plan: fn(usize, usize) -> Option<(u64, u64, &'static str)>,
    /// GitHub #863: the host plan line a start's load writes, by build and
    /// start number: (the bytes it pins, the expert pool's); none for `None`.
    host: fn(usize, usize) -> Option<(u64, u64)>,
    /// GitHub #929: the CUDA context a load measures, by start number, which
    /// its plan line gives beside the budget it was started with; none for
    /// `None`, a plan line as #850's.
    context: fn(usize) -> Option<u64>,
    /// GitHub #929: the bursts of kernels its trace holds.
    bursts: Vec<Read>,
    started: Vec<(usize, Vec<String>)>,
    /// The starts under the profiler.
    traced: Vec<(usize, Vec<String>)>,
    stop: Arc<AtomicBool>,
}

fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter().position(|a| a == name).map(|i| args[i + 1].as_str())
}

/// A flag's value as the server reads it: the last one given.
fn last_flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter().rposition(|a| a == name).map(|i| args[i + 1].as_str())
}

impl Servers for Fake {
    fn start(&mut self, build: usize, args: &[String], dir: &Path) -> Result<Launched, String> {
        self.started.push((build, args.to_vec()));
        if build == 1 && flag(args, "--spec-backend") == Some("dflash2") {
            std::fs::write(dir.join("server.log.err"), "error: --spec-backend dflash2: Qwen4-35B-A3B drafts with mtp\n").unwrap();
            return Err("the server exited (exit code: 2) before it served".to_string());
        }
        let source = json!({ "event_name": "ignis.config.source", "attributes": { "source": self.config_source, "path": "config.yaml" } });
        let n = self.started.len() - 1;
        let mut log = match self.rows.get(n).or(self.rows.last()) {
            Some((hot_bytes, whole_table)) => {
                let rows = json!({ "event_name": "ignis.ngram.hot_rows", "attributes": { "hot_bytes": hot_bytes, "whole_table": whole_table } });
                format!("{source}\n{rows}\n")
            }
            None => source.to_string(),
        };
        if let Some((tokens, experts, adapted)) = (self.plan)(build, n) {
            let mut attributes = json!({
                "model": "qwen4-35b-a3b", "budget_bytes": 29_843_910_656u64, "kv_pool_policy": "resident", "kv_pool_pages": tokens / 64,
                "kv_pool_tokens": tokens, "kv_pool_bytes": tokens * 3520, "expert_cache_bytes": experts, "adapted": adapted,
            });
            if let Some(context) = (self.context)(n) {
                let whole = |name: &str| last_flag(args, name).and_then(|v| v.parse::<u64>().ok());
                attributes["cuda_context_bytes"] = context.into();
                attributes["budget_bytes"] = whole("--vram-budget-bytes").unwrap_or(29_843_910_656).into();
                attributes["max_context"] = whole("--model-max-context").into();
                attributes["lanes"] = whole("--spec-decode-lanes").into();
                let loaded = json!({ "event_name": "ignis.model.loaded", "attributes": { "prefill_chunk_solo": whole("--model-prefill-chunk-solo") } });
                log = format!("{}\n{loaded}\n", log.trim_end());
            }
            let plan = json!({ "event_name": "ignis.runtime.flash_next_plan", "attributes": attributes });
            log = format!("{}\n{plan}\n", log.trim_end());
        }
        if let Some((planned, experts)) = (self.host)(build, n) {
            let attributes = json!({ "model": "qwen4-35b-a3b", "planned_bytes": planned, "margin_bytes": 4_294_967_296u64, "expert_pool_bytes": experts });
            let host = json!({ "event_name": "ignis.runtime.flash_next_host_plan", "attributes": attributes });
            log = format!("{}\n{host}\n", log.trim_end());
        }
        std::fs::write(dir.join("server.log"), log).unwrap();
        if self.clock {
            self.stop = Arc::new(AtomicBool::new(false));
            keep_time(dir.join("server.log.err"), Arc::clone(&self.stop));
        }
        Ok(Launched { base: self.url.clone(), metrics: self.url.clone() })
    }

    fn stop(&mut self) -> Vec<String> {
        self.stop.store(true, Ordering::SeqCst);
        std::mem::take(&mut self.beside)
    }

    fn kernels(&mut self, build: usize, args: &[String], _: &Path, drive: &mut dyn FnMut(&Launched) -> usize) -> Result<KernelShares, String> {
        self.traced.push((build, args.to_vec()));
        drive(&Launched { base: self.url.clone(), metrics: self.url.clone() });
        Ok(KernelShares { reading: vec![("attention".to_string(), 1.0)], writing: vec![("experts".to_string(), 1.0)], reads: self.bursts.clone(), ..KernelShares::default() })
    }
}

/// A recorded session of three requests, one secret in each.
fn session(dir: &Path) -> PathBuf {
    let lines: String = (0..3)
        .map(|i| {
            let body = json!({ "messages": [{ "role": "user", "content": format!("the secret {i}") }] });
            let line = json!({ "id": format!("req-{i}"), "t_arrive_ms": i, "prompt": body.to_string(), "max_tokens": 32000, "stream": true });
            format!("{line}\n")
        })
        .collect();
    let path = dir.join("session.jsonl");
    std::fs::write(&path, lines).unwrap();
    path
}

/// The run at lengths a mock answers quickly, its long prompts the filler
/// generator's: the mock's tokenizer cannot spell an id back.
fn options(name: &str) -> Options {
    let out = std::env::temp_dir().join(format!("ignis-qwen4-compare-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out);
    std::fs::create_dir_all(&out).unwrap();
    let trace = session(&out);
    let builds = ["before", "after"].map(|b| (b.to_string(), format!("{b}.exe sha256 0123")));
    Options {
        drafting: vec![Drafting::Mtp.into()],
        at_once: vec![2],
        reply_tokens: 16,
        long_tokens: 200,
        longest_tokens: 0,
        samples: 1,
        agent_requests: 2,
        read_tokens: Vec::new(),
        prompts: Prompts::Synthetic,
        ..Options::new(out, "qwen4.ninfer".to_string(), builds.to_vec(), trace)
    }
}

struct Ran {
    record: Record,
    started: Vec<(usize, Vec<String>)>,
    traced: Vec<(usize, Vec<String>)>,
    /// The bodies the engine was sent.
    bodies: Vec<Value>,
    text: String,
}

fn run(opts: &Options, change: impl FnOnce(&mut Fake)) -> Ran {
    run_drafting(opts, true, change)
}

fn run_drafting(opts: &Options, drafts: bool, change: impl FnOnce(&mut Fake)) -> Ran {
    run_paced(opts, drafts, |_| {}, change)
}

/// [`run_drafting`] on a mock `pace` sets the prefill and the tokens' cadence of.
fn run_paced(opts: &Options, drafts: bool, pace: impl FnOnce(&MockState), change: impl FnOnce(&mut Fake)) -> Ran {
    run_on(opts, if drafts { get(drafted) } else { get(drafted_nothing) }, pace, change)
}

/// [`run_paced`] on a mock whose metrics `metrics` serves.
fn run_on(opts: &Options, metrics: axum::routing::MethodRouter, pace: impl FnOnce(&MockState), change: impl FnOnce(&mut Fake)) -> Ran {
    let engine = MockEngine::start_with(Router::new().route("/v1/tokenize", post(tokenize)).route("/metrics", metrics));
    pace(&engine.state);
    let mut fake = Fake {
        url: engine.url().to_string(),
        config_source: "explicit",
        beside: Vec::new(),
        clock: true,
        rows: vec![(11_500_000_000, true)],
        plan: |_, _| None,
        host: |_, _| None,
        context: |_| None,
        bursts: Vec::new(),
        started: Vec::new(),
        traced: Vec::new(),
        stop: Arc::default(),
    };
    change(&mut fake);
    let record = qwen4_compare::run(opts, &mut fake);
    let saved = std::fs::read_to_string(opts.out.join("qwen4-compare.json")).unwrap();
    assert_eq!(serde_json::from_str::<Record>(&saved).unwrap(), record, "the record is on disk");
    assert!(!saved.contains("the secret"), "the recorded requests stay where they are");
    Ran { text: render(&record), record, started: std::mem::take(&mut fake.started), traced: std::mem::take(&mut fake.traced), bodies: engine.state.bodies() }
}

#[test]
fn each_build_starts_twice_in_mirrored_order_and_every_measure_has_a_figure() {
    let ran = run(&options("whole"), |_| {});
    assert_eq!(ran.started.iter().map(|s| s.0).collect::<Vec<_>>(), [0, 1, 1, 0]);
    for start in &ran.record.starts {
        assert!(start.errors.is_empty() && start.void.is_empty() && start.no_budget.is_none(), "{start:?}");
        let measures: Vec<&str> = start.figures.iter().map(|f| f.measure.as_str()).collect();
        assert_eq!(
            measures,
            [
                "writing code",
                "writing JSON",
                "writing conversation",
                "writing prose",
                "writing, 2 requests at once, temperature 0",
                "writing, 2 requests at once, temperature 1",
                "first token of a short prompt",
                "first token of 200 tokens, one request",
                "first token of 200 tokens, 2 requests at once",
                "writing, agent requests by the server's clock, temperature 0",
                "first token, agent requests",
                "writing, agent requests by the server's clock, temperature 1",
                "first token, agent requests sent again, their prompts reused",
            ]
        );
    }
    let sampled: Vec<f64> = ran.bodies.iter().filter(|b| b.to_string().contains("the secret")).map(|b| b["temperature"].as_f64().unwrap()).collect();
    assert_eq!(sampled, [0.0, 0.0, 1.0, 1.0].repeat(4));
    for section in ["| experts |", "| attention |", "| writing code, tok/s |", "| what these do not explain |"] {
        assert!(ran.text.contains(section), "{section}: {}", ran.text);
    }
    assert_eq!(exit_code(&ran.record), 0, "{}", ran.text);
}

/// GitHub #832: where the longest prompt is timed, a short request is sent
/// while one lane reads another prompt of that length, and its first token
/// and the longest wait between its tokens are each start's figures.
#[test]
fn a_short_request_sent_while_a_long_prompt_is_read_is_timed_on_each_build() {
    let opts = Options { longest_tokens: 300, reading_head_start: Duration::from_millis(15), ..options("reading") };
    // Every request waits 60 ms for its first token, then one every 3 ms.
    let pace = |mock: &MockState| {
        mock.set_prefill(Duration::from_millis(60));
        mock.set_token_interval(Duration::from_millis(3));
    };
    let ran = run_paced(&opts, true, pace, |_| {});
    for start in &ran.record.starts {
        assert!(start.errors.is_empty() && start.void.is_empty(), "{start:?}");
        let figure = |measure: &str| start.figures.iter().find(|f| f.measure == measure).map(|f| f.value);
        let first = figure("first token of a short request while 300 tokens are read").expect("its first token");
        let gap = figure("longest wait between a short request's tokens while 300 tokens are read").expect("its longest wait");
        assert!((0.06..1.0).contains(&first), "{first}");
        assert!((0.003..0.5).contains(&gap), "{gap}");
    }
    for row in ["| first token of a short request while 300 tokens are read, s |", "| longest wait between a short request's tokens while 300 tokens are read, s |"] {
        assert!(ran.text.contains(row), "{row}: {}", ran.text);
    }
    // The prompt it waits beside is one no other request sent: each start reads it whole.
    let long: Vec<String> = ran.bodies.iter().map(|b| b["messages"][0]["content"].as_str().unwrap_or("").to_string()).filter(|c| (280..=320).contains(&c.split_whitespace().count())).collect();
    let distinct: std::collections::BTreeSet<&String> = long.iter().collect();
    assert_eq!(long.len(), 2 * ran.record.starts.len(), "the 300-token prompt timed alone and the one read beside the short request, each start");
    assert_eq!(distinct.len(), 2, "one prompt of each, the same on every start");
    assert_eq!(exit_code(&ran.record), 0, "{}", ran.text);
}

/// GitHub #832: a long prompt read before the short request was sent beside it
/// times nothing, and says so.
#[test]
fn a_long_prompt_read_before_the_short_request_was_sent_times_no_wait() {
    let opts = Options { longest_tokens: 300, reading_head_start: Duration::from_millis(150), ..options("read-before") };
    let ran = run_paced(&opts, true, |mock| mock.set_prefill(Duration::from_millis(20)), |_| {});
    for start in &ran.record.starts {
        assert_eq!(start.errors, ["while 300 tokens are read: the 300-token prompt was read before the short request was sent"], "{start:?}");
        assert!(!start.figures.iter().any(|f| f.measure.contains("while 300 tokens are read")), "{start:?}");
    }
    assert_eq!(exit_code(&ran.record), 1, "{}", ran.text);
}

#[test]
fn every_start_pins_vision_off_in_the_spelling_both_builds_know() {
    let ran = run(&Options { kernels: false, ..options("vision-pin") }, |_| {});
    assert!(!ran.started.is_empty());
    for (build, args) in &ran.started {
        assert_eq!(flag(args, "--vision-enabled"), Some("false"), "build {build}: {args:?}");
        assert!(args.iter().all(|a| !a.contains("qwen435ba3b")), "a build without the vision companion refuses the model's own flag: {args:?}");
    }
}

#[test]
fn a_drafter_a_build_does_not_have_is_skipped_by_name_and_not_started_again() {
    let ran = run(&Options { drafting: vec![Drafting::Off.into(), Drafting::Dflash2.into()], kernels: false, ..options("drafters") }, |_| {});
    let backends: Vec<_> = ran.started.iter().map(|(build, args)| (*build, flag(args, "--spec-backend").unwrap())).collect();
    assert_eq!(
        backends,
        [(0, "off"), (1, "off"), (1, "off"), (0, "off"), (0, "dflash2"), (1, "dflash2"), (0, "dflash2")],
        "the second build's refusal is enough"
    );
    let skipped = "after does not have it, so it was skipped: error: --spec-backend dflash2: Qwen4-35B-A3B drafts with mtp";
    assert!(ran.text.contains(skipped), "{}", ran.text);
    assert_eq!(exit_code(&ran.record), 0, "a drafter that is not there is no failure: {}", ran.text);
}

#[test]
fn a_compiler_beside_a_start_or_another_config_file_voids_the_run_and_the_tables_say_so() {
    for (name, change, why) in [
        ("compiler", (|f: &mut Fake| f.beside = vec!["rustc.exe".to_string()]) as fn(&mut Fake), "before: a build ran beside it: rustc.exe"),
        ("config", |f| f.config_source = "discovered", "the load read a config file that is not the run's"),
    ] {
        let ran = run(&Options { kernels: false, ..options(name) }, change);
        assert!(ran.text.contains("VOID") && ran.text.contains(why), "{}", ran.text);
        assert!(ran.text.contains("| writing code, tok/s |"), "its tables are still there");
        assert_eq!(exit_code(&ran.record), 1);
    }
}

#[test]
fn starts_that_held_different_n_gram_rows_void_the_run_and_the_tables_say_what_each_held() {
    let same = run(&Options { kernels: false, ..options("rows-same") }, |_| {});
    assert!(!same.text.contains("VOID"), "{}", same.text);
    assert!(same.text.contains("n-gram rows in RAM, by start:") && same.text.contains("before: 2 starts, the whole table, 11.50 GB"), "{}", same.text);
    assert_eq!(exit_code(&same.record), 0);

    let ran = run(&Options { kernels: false, ..options("rows-differ") }, |f| f.rows = vec![(1_170_000_000, false), (11_500_000_000, true)]);
    assert!(ran.text.contains("VOID") && ran.text.contains("did not hold the same n-gram rows"), "{}", ran.text);
    assert!(ran.text.contains("before: 1.17 GB of the table, then the whole table, 11.50 GB"), "{}", ran.text);
    assert_eq!(exit_code(&ran.record), 1);
}

#[test]
fn a_load_that_does_not_report_its_n_gram_rows_voids_the_run() {
    let ran = run(&Options { kernels: false, ..options("rows-none") }, |f| f.rows = Vec::new());
    assert!(ran.text.contains("does not say how many n-gram rows"), "{}", ran.text);
    assert_eq!(exit_code(&ran.record), 1);
}

#[test]
fn without_the_recorded_requests_the_rest_is_measured() {
    let opts = options("no-session");
    let opts = Options { agent_trace: opts.out.join("gone.jsonl"), kernels: false, ..opts };
    let ran = run(&opts, |_| {});
    assert!(ran.text.contains("no recorded agent requests at") && ran.text.contains("gone.jsonl"), "{}", ran.text);
    assert!(!ran.text.contains("writing, agent requests") && ran.text.contains("| writing prose, tok/s |"), "{}", ran.text);
}

#[test]
fn a_build_without_the_clock_is_compared_has_no_budget_and_is_not_profiled() {
    let ran = run(&options("no-clock"), |f| f.clock = false);
    assert!(ran.text.contains("before does not say where its time goes"), "{}", ran.text);
    assert!(ran.text.contains("| writing code, tok/s |"));
    assert!(ran.record.builds.iter().all(|b| b.kernels.is_none() && b.no_kernels.as_deref().is_some_and(|e| e.contains("no budget"))));
    assert_eq!(exit_code(&ran.record), 0, "an older build is no failure");
}

#[test]
fn a_load_that_drafts_nothing_is_not_measuring_its_drafter() {
    let ran = run_drafting(&Options { kernels: false, ..options("drafted-nothing") }, false, |_| {});
    assert!(ran.text.contains("the load drafted nothing with the MTP head"), "{}", ran.text);
    assert_eq!(exit_code(&ran.record), 1);
}

#[test]
fn each_count_at_once_writes_every_kind_of_text_alike_at_temperature_0_and_1_on_lanes_for_the_most() {
    let ran = run(&Options { at_once: vec![2, 3], kernels: false, ..options("at-once") }, |_| {});
    for (_, args) in &ran.started {
        assert_eq!(flag(args, "--spec-decode-lanes"), Some("8"), "the whole card keeps its 8 lanes: {args:?}");
    }
    for start in &ran.record.starts {
        let measures: Vec<&str> = start.figures.iter().map(|f| f.measure.as_str()).collect();
        for n in [2, 3] {
            for t in [0, 1] {
                let measure = format!("writing, {n} requests at once, temperature {t}");
                assert!(measures.contains(&measure.as_str()), "{measure}: {measures:?}");
            }
        }
        assert!(measures.contains(&"first token of 200 tokens, 3 requests at once"), "the most at once read a long prompt: {measures:?}");
    }
    // At temperature 1 and with no recorded request in it: 2 at once in two
    // rounds and 3 at once in four, so each kind is a quarter of the requests
    // whatever the count, code among them (its ask names a usage example).
    let warm: Vec<&Value> = ran.bodies.iter().filter(|b| b["temperature"].as_f64() == Some(1.0) && !b.to_string().contains("the secret")).collect();
    assert_eq!(warm.len(), 4 * (2 * 2 + 4 * 3), "four starts");
    assert_eq!(warm.iter().filter(|b| b.to_string().contains("usage example")).count(), 4 * (1 + 3));
    assert_eq!(exit_code(&ran.record), 0, "{}", ran.text);

    // GitHub #929: a 16 GB card's plan has its own 4 lanes, whatever the counts at once.
    let small = Options { at_once: vec![2, 3], simulated_16gb: true, ..options("at-once-16gb") };
    assert_eq!(flag(&qwen4_compare::launch_args(&small, Drafting::Mtp.into(), 452_595_712), "--spec-decode-lanes"), Some("4"));
}

#[test]
fn a_drafter_at_a_row_budget_of_its_own_is_started_with_it_and_reported_apart() {
    let rows = Arm::parse("mtp:rows=4").unwrap();
    let ran = run(&Options { drafting: vec![Drafting::Mtp.into(), rows], kernels: false, ..options("rows") }, |_| {});
    let budgets: Vec<Option<&str>> = ran.started.iter().map(|(_, args)| flag(args, "--spec-draft-rows")).collect();
    assert_eq!(budgets, [None, None, None, None, Some("4"), Some("4"), Some("4"), Some("4")]);
    assert!(ran.text.contains("## Drafting: the MTP head\n"), "{}", ran.text);
    assert!(ran.text.contains("## Drafting: the MTP head, a row budget of 4\n"), "{}", ran.text);
    assert_eq!(ran.record.starts.iter().filter(|s| s.rows == Some(4)).count(), 4);
}

/// GitHub #882: the MTP head at a window of its own (`mtp:drafts=3`) is
/// started with it, where the plain arm keeps the profiles' 7 (GitHub #972),
/// and reported apart, so that one run sets a window of 3 against 7.
#[test]
fn an_mtp_head_at_a_window_of_its_own_is_started_with_it_and_reported_apart() {
    let three = Arm::parse("mtp:drafts=3").unwrap();
    let ran = run(&Options { drafting: vec![Drafting::Mtp.into(), three], kernels: false, ..options("drafts") }, |_| {});
    let windows: Vec<Option<&str>> = ran.started.iter().map(|(_, args)| flag(args, "--spec-draft-tokens")).collect();
    assert_eq!(windows, [Some("7"), Some("7"), Some("7"), Some("7"), Some("3"), Some("3"), Some("3"), Some("3")]);
    assert!(ran.text.contains("## Drafting: the MTP head\n"), "{}", ran.text);
    assert!(ran.text.contains("## Drafting: the MTP head, 3 drafts\n"), "{}", ran.text);
    assert_eq!(ran.record.starts.iter().filter(|s| s.drafts == Some(3)).count(), 4);
}

/// An agent's answer is mostly a tool call, which the server sends whole at
/// its end and the client times as no token: the recorded requests are written
/// at the server's clock, from its first token to its end (GitHub #817), and a
/// build that writes no clock does not say how fast it writes them.
#[test]
fn the_recorded_agent_requests_are_written_at_the_servers_clock_or_not_at_all() {
    let ran = run(&Options { kernels: false, ..options("agent-clock") }, |_| {});
    for start in &ran.record.starts {
        for t in [0, 1] {
            let measure = format!("writing, agent requests by the server's clock, temperature {t}");
            let figure = start.figures.iter().find(|f| f.measure == measure).unwrap_or_else(|| panic!("{measure}: {:?}", start.figures));
            // 16 tokens each, the 15 after the first in the 10 ms the fake's clock gives every request.
            let expected = 15.0 * 1e6 / WRITING_US as f64;
            assert!((figure.value - expected).abs() < 1e-6, "{measure}: {} against {expected}", figure.value);
        }
    }
    let unclocked = run(&Options { kernels: false, ..options("agent-no-clock") }, |f| f.clock = false);
    assert!(!unclocked.text.contains("| writing, agent requests"), "{}", unclocked.text);
    assert!(unclocked.text.contains("| writing code, tok/s |"), "the rest is measured");
    assert_eq!(exit_code(&unclocked.record), 0, "an older build is no failure");
}

/// GitHub #867: each way of drafting a build was measured with is started
/// under the profiler, the budget's first, so that a drafted round's extra
/// cost is split by kernels; the MTP head there drafts its whole window, as a
/// node trace stalls on the conditional nodes of the chain that decides how
/// far it drafts.
#[test]
fn each_way_of_drafting_is_traced_and_the_mtp_head_drafts_its_whole_window_there() {
    let ran = run(&Options { drafting: vec![Drafting::Off.into(), Drafting::Mtp.into()], ..options("traces") }, |_| {});
    let traced: Vec<(usize, &str, Option<&str>)> =
        ran.traced.iter().map(|(build, args)| (*build, flag(args, "--spec-backend").unwrap(), flag(args, "--spec-draft-column-cost"))).collect();
    assert_eq!(traced, [(0, "mtp", Some("0")), (0, "off", None), (1, "mtp", Some("0")), (1, "off", None)]);
    for build in &ran.record.builds {
        assert_eq!(build.traces.keys().collect::<Vec<_>>(), ["mtp", "off"], "{build:?}");
        assert_eq!(build.kernels.as_ref(), build.traces["mtp"].as_ref().ok(), "the budget's trace is the MTP head's");
    }
    assert_eq!(exit_code(&ran.record), 0, "{}", ran.text);
}

/// GitHub #867: each request sent alone at temperature 0 keeps the sha256 of
/// its answer and its tokens, never its text, and the tables say how many are
/// the baseline's, and on a drafter no drafting's.
#[test]
fn each_request_sent_alone_at_temperature_0_keeps_its_answers_sha256_and_the_tables_compare_them() {
    let ran = run(&Options { drafting: vec![Drafting::Off.into(), Drafting::Mtp.into()], kernels: false, ..options("answers") }, |_| {});
    for start in &ran.record.starts {
        let requests: Vec<&str> = start.answers.iter().map(|a| a.request.as_str()).collect();
        assert_eq!(
            requests,
            ["code 1", "JSON 1", "conversation 1", "prose 1", "short prompt 1", "200-token prompt 1", "agent request 1", "agent request 2"],
            "{start:?}"
        );
        assert!(start.answers.iter().all(|a| a.sha256.len() == 64 && a.tokens > 0), "{:?}", start.answers);
    }
    // The mock answers every request alike, whichever build asks.
    let alike = "each request sent alone at temperature 0: before 8 of 8; after 16 of 16.";
    assert!(ran.text.contains(&format!("Answers identical to the baseline's (its first start), {alike}")), "{}", ran.text);
    assert!(
        ran.text.contains("Answers identical to no drafting's (the build's own first start without drafting), each request sent alone at temperature 0: before 16 of 16; after 16 of 16."),
        "{}",
        ran.text
    );
    assert!(!ran.text.contains("ANSWERS DIFFER"), "{}", ran.text);
}

/// GitHub #850: each build may load an artifact of its own
/// (`--baseline-artifact`, `--candidate-artifact`): the record holds each
/// build's, and where they differ the tables name it beside the build, which
/// is all that tells two starts of one server apart.
#[test]
fn each_build_names_the_artifact_it_loads_where_they_differ() {
    let own = Options { build_artifacts: vec!["trellis.ignis".to_string(), "nvfp4.ignis".to_string()], kernels: false, ..options("artifacts") };
    let ran = run(&own, |_| {});
    let artifacts: Vec<Option<&str>> = ran.record.builds.iter().map(|b| b.artifact.as_deref()).collect();
    assert_eq!(artifacts, [Some("trellis.ignis"), Some("nvfp4.ignis")]);
    let named = "\nEach build on its own artifact.\nbefore: before.exe sha256 0123, on trellis.ignis\nafter: after.exe sha256 0123, on nvfp4.ignis\n";
    assert!(ran.text.contains(named), "{}", ran.text);

    // One artifact for both, the run's: named once, as before #850.
    let same = run(&Options { kernels: false, ..options("artifacts-same") }, |_| {});
    assert_eq!(same.record.builds.iter().map(|b| b.artifact.as_deref()).collect::<Vec<_>>(), [Some("qwen4.ninfer"); 2]);
    assert!(same.text.contains("\nqwen4.ninfer\nbefore: before.exe sha256 0123\nafter: after.exe sha256 0123\n"), "{}", same.text);
}

/// GitHub #850: the room each build's load leaves for conversations, off its
/// plan line: the KV pool's tokens by way of drafting, each start's in order
/// where they differ, held against the baseline as the figures are; the
/// expert cache beside it, and any context the load lowered. A room is no
/// figure: it moves with the card's free memory, and voids nothing.
#[test]
fn the_tables_say_the_room_each_load_planned_for_conversations() {
    let opts = Options { drafting: vec![Drafting::Off.into(), Drafting::Mtp.into()], kernels: false, ..options("room") };
    let ran = run(&opts, |f| {
        f.plan = |build, n| match (build, n) {
            (0, _) => Some((2_516_992, 12_079_595_520, "")),
            (_, 2) => Some((998_400, 18_124_636_160, "")),
            (_, 5) => Some((1_003_520, 18_124_636_160, "max_context 262144 -> 196608")),
            _ => Some((1_003_520, 18_124_636_160, "")),
        }
    });
    let room = ran.record.starts.iter().map(|s| s.room.as_ref().map(|r| (r.kv_pool_tokens, r.kv_pool_bytes, r.expert_cache_bytes))).collect::<Vec<_>>();
    assert_eq!(room[2], Some((998_400, 998_400 * 3520, 18_124_636_160)), "{room:?}");
    let section = [
        "\n## Room for conversations\n\n",
        "The KV pool each load planned, in tokens: a build's starts in order where they differ.\n\n",
        "| drafting | before | after | after against before |\n",
        "|---|--:|--:|--:|\n",
        "| no drafting | 2,516,992 | 1,003,520 / 998,400 | -60.2% |\n",
        "| the MTP head | 2,516,992 | 1,003,520 | -60.1% |\n",
        "\nThe expert cache in VRAM: before 12.08 GB; after 18.12 GB.\n",
        "after, the MTP head, its start 1: the load adapted max_context 262144 -> 196608.\n",
    ]
    .concat();
    assert!(ran.text.contains(&section), "{}", ran.text);
    assert!(!ran.text.contains("VOID"), "{}", ran.text);
    assert_eq!(exit_code(&ran.record), 0, "{}", ran.text);
    assert!(!run(&Options { kernels: false, ..options("room-none") }, |_| {}).text.contains("Room for conversations"), "no plan line, no room");
}

/// GitHub #863: the host RAM each load pinned, off its host plan line, and
/// of it the expert pool's: what an offloaded load costs the host beside the
/// room it leaves on the card, each start's in order where they differ. A
/// load whose log has no host plan line says nothing of it.
#[test]
fn the_tables_say_the_host_ram_each_load_pinned_and_its_expert_pool() {
    let opts = Options { drafting: vec![Drafting::Off.into(), Drafting::Mtp.into()], kernels: false, ..options("host") };
    let ran = run(&opts, |f| {
        f.plan = |build, _| Some(if build == 0 { (2_516_992, 12_130_058_240, "") } else { (524_288, 6_420_000_000, "") });
        f.host = |build, n| match (build, n) {
            (0, _) => Some((1_160_000_000, 0)),
            (_, 2) => Some((24_870_000_000, 12_130_058_240)),
            _ => Some((24_880_000_000, 12_130_058_240)),
        }
    });
    let host = ran.record.starts.iter().map(|s| s.room.as_ref().map(|r| (r.host_pinned_bytes, r.expert_pool_bytes))).collect::<Vec<_>>();
    assert_eq!(host[1], Some((Some(24_880_000_000), Some(12_130_058_240))), "{host:?}");
    let said = "\nThe host RAM each load pinned, its expert pool's in brackets: before 1.16 GB (0.00 GB); after 24.88 GB / 24.87 GB / 24.88 GB / 24.88 GB (12.13 GB).\n";
    assert!(ran.text.contains(said), "{}", ran.text);
    let none = run(&Options { kernels: false, ..options("host-none") }, |f| f.plan = |_, _| Some((2_516_992, 12_130_058_240, "")));
    assert!(none.text.contains("Room for conversations") && !none.text.contains("host RAM"), "no host plan line, no host RAM: {}", none.text);
}

/// GitHub #850: a record saved before #850, its builds without their
/// artifacts and its starts without their room, is read again
/// (`--from`) and printed as it was.
#[test]
fn a_record_saved_before_each_build_had_its_artifact_prints_as_it_did() {
    let ran = run(&Options { kernels: false, ..options("older") }, |f| f.plan = |_, _| Some((2_516_992, 12_079_595_520, "")));
    let mut saved: Value = serde_json::to_value(&ran.record).unwrap();
    for build in saved["builds"].as_array_mut().unwrap() {
        build.as_object_mut().unwrap().remove("artifact").expect("a new record names each build's artifact");
    }
    for start in saved["starts"].as_array_mut().unwrap() {
        start.as_object_mut().unwrap().remove("room").expect("a new record holds each start's room");
    }
    let older: Record = serde_json::from_value(saved).unwrap();
    assert!(older.builds.iter().all(|b| b.artifact.is_none()) && older.starts.iter().all(|s| s.room.is_none()));
    let mut now = ran.record.clone();
    now.starts.iter_mut().for_each(|s| s.room = None);
    assert_eq!(render(&older), render(&now), "the artifact named once, as the run's");
    assert!(render(&older).contains("\nqwen4.ninfer\nbefore: before.exe sha256 0123\n"), "{}", render(&older));
}

/// GitHub #929: at `--16gb` each start runs a 16 GB card's plan: the
/// `rtx-16gb` profile, the whole context, 4 lanes, KV-disk under the run's
/// directory, vision as the profile has it, and the card's budget less its
/// CUDA context plus this host's. The first load, given the server's own
/// figure, measured another: it starts again on the one it measured, once,
/// and every later start, the profiler's too, has it; the tables print the
/// plan each load ran.
#[test]
fn at_16gb_each_start_plans_the_cards_budget_for_the_cuda_context_its_load_measured() {
    let opts = Options { simulated_16gb: true, ..options("sixteen") };
    let ran = run(&opts, |fake| {
        fake.plan = |_, _| Some((524_288, 7_768_344_336, ""));
        fake.context = |_| Some(450_000_000);
    });
    let budget = |args: &[String]| flag(args, "--vram-budget-bytes").unwrap().to_string();
    let (guessed, measured) = ("15317929984".to_string(), "15315334272".to_string());
    let started: Vec<(usize, String)> = ran.started.iter().map(|(b, a)| (*b, budget(a))).collect();
    assert_eq!(started, [(0, guessed), (0, measured.clone()), (1, measured.clone()), (1, measured.clone()), (0, measured.clone())]);
    assert_eq!(ran.traced.len(), 2);
    for (build, args) in ran.started.iter().chain(&ran.traced) {
        let pairs = [("--profile", "rtx-16gb"), ("--model-max-context", "262144"), ("--spec-decode-lanes", "4"), ("--spec-draft-tokens", "7")];
        let pairs = [pairs.as_slice(), &[("--ngram-hot-bytes", "auto")]].concat();
        for (name, value) in pairs {
            assert_eq!(flag(args, name), Some(value), "build {build}: {args:?}");
        }
        assert!(flag(args, "--kv-disk-path").is_some_and(|p| Path::new(p).starts_with(&opts.out)), "{args:?}");
        assert!(!args.iter().any(|a| a == "--vram-allow-expert-cache-below-floor" || a == "--vision-enabled"), "{args:?}");
    }
    for start in &ran.record.starts {
        assert!(start.void.is_empty() && start.errors.is_empty(), "{start:?}");
    }
    let plan = "- before: a budget of 15,315,334,272 B (its CUDA context 450,000,000 B), 262,144 tokens of context, 4 lanes, a solo width of 2,048, an expert cache of 7,768,344,336 B\n";
    assert!(ran.text.contains(plan), "{}", ran.text);
    // Its start under the profiler, whose log is the profiler's, by the server's metrics.
    let traced = "- after, under the profiler: a budget of 15,315,334,272 B (its CUDA context 450,000,000 B), an expert cache of 7,768,344,336 B\n";
    assert!(ran.text.contains(traced), "{}", ran.text);
    assert!(ran.text.contains("A 16 GB card's plan, simulated by a VRAM budget"), "{}", ran.text);

    // A load whose context moves from one start to the next misses the plan again, and voids the run.
    let opts = Options { simulated_16gb: true, kernels: false, ..options("sixteen-moving") };
    let ran = run(&opts, |fake| {
        fake.plan = |_, _| Some((524_288, 7_768_344_336, ""));
        fake.context = |n| Some(450_000_000 + n as u64);
    });
    let missed = "the load did not plan a 16 GB card's budget: its budget less its CUDA context of 450000001 bytes is not 14865334272 bytes";
    assert_eq!(ran.record.starts[0].void, [missed], "{:?}", ran.record.starts[0]);
    assert_eq!(exit_code(&ran.record), 1, "{}", ran.text);
}

/// GitHub #936: at `--12gb` each start runs a 12 GB card's plan, the analog
/// of `--16gb`: the `rtx-12gb` profile, the whole context, the class's 4
/// lanes and its 4,096-token chunk, the solo width pinned to it on both
/// builds, and the RTX 5070's budget (11.81 GB, spec #853's rental) less its
/// CUDA context plus this host's: 11,670,408,320 bytes for the rest, a load
/// that measured another context starting again on it, once.
#[test]
fn at_12gb_each_start_plans_a_12_gb_cards_budget_at_its_lanes_and_chunk() {
    let opts = Options { simulated_12gb: true, kernels: false, ..options("twelve") };
    let ran = run(&opts, |fake| {
        fake.plan = |_, _| Some((262_656, 5_240_000_000, ""));
        fake.context = |_| Some(450_000_000);
    });
    let budget = |args: &[String]| flag(args, "--vram-budget-bytes").unwrap().to_string();
    let (guessed, measured) = ("12123004032".to_string(), "12120408320".to_string());
    let started: Vec<(usize, String)> = ran.started.iter().map(|(b, a)| (*b, budget(a))).collect();
    assert_eq!(started, [(0, guessed), (0, measured.clone()), (1, measured.clone()), (1, measured.clone()), (0, measured)]);
    for (build, args) in &ran.started {
        let pairs = [
            ("--profile", "rtx-12gb"),
            ("--model-max-context", "262144"),
            ("--spec-decode-lanes", "4"),
            ("--spec-draft-tokens", "7"),
            ("--model-prefill-chunk", "4096"),
            ("--model-prefill-chunk-solo", "4096"),
        ];
        for (name, value) in pairs {
            assert_eq!(flag(args, name), Some(value), "build {build}: {args:?}");
        }
        assert!(flag(args, "--kv-disk-path").is_some_and(|p| Path::new(p).starts_with(&opts.out)), "{args:?}");
        assert!(!args.iter().any(|a| a == "--vision-enabled"), "{args:?}");
    }
    for start in &ran.record.starts {
        assert!(start.void.is_empty() && start.errors.is_empty(), "{start:?}");
    }
    let plan = "- before: a budget of 12,120,408,320 B (its CUDA context 450,000,000 B), 262,144 tokens of context, 4 lanes, a solo width of 4,096, an expert cache of 5,240,000,000 B\n";
    assert!(ran.text.contains(plan), "{}", ran.text);
    assert!(ran.text.contains("A 12 GB card's plan, simulated by a VRAM budget"), "{}", ran.text);

    // A load whose context moves from one start to the next misses the 12 GB card's plan, by its name.
    let opts = Options { simulated_12gb: true, kernels: false, ..options("twelve-missed") };
    let ran = run(&opts, |fake| {
        fake.plan = |_, _| Some((262_656, 5_240_000_000, ""));
        fake.context = |n| Some(450_000_000 + n as u64);
    });
    let missed = "the load did not plan a 12 GB card's budget: its budget less its CUDA context of 450000001 bytes is not 11670408320 bytes";
    assert_eq!(ran.record.starts[0].void, [missed], "{:?}", ran.record.starts[0]);
}

/// A burst of a read the fake's trace holds, `span_ms` long: 40 ms of the
/// router and of a dense matrix product each, projected onto the RTX 5060 Ti
/// at four and five times, 10 ms idle with a copy in flight and 10 with
/// nothing.
fn burst(span_ms: f64) -> Read {
    let stage = |name: &str, class: Class, projected: f64| Stage { name: name.to_string(), classes: vec![class], ms: 40.0, projected_ms: Some(projected), kernels: Vec::new() };
    Read {
        tokens: 0,
        prompt_tokens: None,
        cached_tokens: None,
        first_token_ms: None,
        expert_bytes: None,
        card: "NVIDIA GeForce RTX 5090 (0)".to_string(),
        onto: Some("RTX 5060 Ti 16 GB".to_string()),
        start_ns: 0,
        span_ms,
        stages: vec![stage("dense matrices in FP8", Class::Compute, 200.0), stage("router", Class::Memory, 160.0)],
        idle_copies_ms: 10.0,
        idle_card_copies_ms: 4.0,
        idle_ms: 6.0,
        copies_ms: 20.0,
        copies: 3,
        graphs: None,
    }
}

/// GitHub #929: the start under the profiler reads each cold prompt of
/// `read_tokens` alone after its warm-up, asking for its first token alone;
/// the trace's last bursts are those reads, named with what was asked, and
/// the tables give each read stage by stage beside its projection. A trace
/// with fewer bursts than prompts read names none, and says so.
#[test]
fn the_start_under_the_profiler_reads_each_cold_prompt_alone_and_the_tables_give_it_stage_by_stage() {
    let opts = Options { read_tokens: vec![300], read_gap: Duration::from_millis(5), ..options("stages") };
    let ran = run(&opts, |fake| fake.bursts = vec![burst(1.0), burst(100.0)]);
    let read: Vec<&Value> = ran
        .bodies
        .iter()
        .filter(|b| b["max_tokens"] == 1 && (280..=320).contains(&b["messages"][0]["content"].as_str().unwrap_or("").split_whitespace().count()))
        .collect();
    assert_eq!(read.len(), 2, "one read alone on each build's start under the profiler");
    for build in &ran.record.builds {
        let reads = &build.kernels.as_ref().expect("its trace").reads;
        assert_eq!(reads.len(), 1, "{reads:?}");
        assert_eq!((reads[0].tokens, reads[0].span_ms), (300, 100.0), "the last burst is the read: {reads:?}");
        assert!(reads[0].first_token_ms.is_some(), "{reads:?}");
    }
    let rows = [
        "\n## The prompt read, stage by stage: 300 tokens, cold\n",
        "| stage | class | before, ms | before on the RTX 5060 Ti 16 GB, ms | after, ms | after on the RTX 5060 Ti 16 GB, ms |\n",
        "| dense matrices in FP8 | compute | 40 (40%) | 200 | 40 (40%) | 200 |\n",
        "| router | memory | 40 (40%) | 160 | 40 (40%) | 160 |\n",
        "| idle, waiting on the expert copies | copies | 10 (10%) | - | 10 (10%) | - |\n",
        "| idle, the card's own copies and memsets in flight | fixed | 4 (4%) | 4 | 4 (4%) | 4 |\n",
        "| idle, nothing in flight | fixed | 6 (6%) | 6 | 6 (6%) | 6 |\n",
        "| the work: the stages, the card's own copies and the idle time with nothing in flight |  | 90 | 370 | 90 | 370 |\n",
        "| **the read** |  | **100** | **370** | **100** | **370** |\n",
    ];
    for row in rows {
        assert!(ran.text.contains(row), "{row}: {}", ran.text);
    }
    assert_eq!(exit_code(&ran.record), 0, "{}", ran.text);

    let opts = Options { read_tokens: vec![300, 400], read_gap: Duration::from_millis(5), ..options("stages-short") };
    let ran = run(&opts, |fake| fake.bursts = vec![burst(100.0)]);
    assert!(ran.record.builds.iter().all(|b| b.kernels.as_ref().is_some_and(|k| k.reads.is_empty())), "{:?}", ran.record.builds);
    assert!(ran.text.contains("before: no prompt read stage by stage: the trace holds 1 bursts of kernels, fewer than the 2 prompts read alone"), "{}", ran.text);
}

/// GitHub #929: a load under the profiler whose plan, by its metrics, is not a
/// 16 GB card's budget (the profiler takes its part of the CUDA context) is
/// asked nothing and started again, once, on the context it measured; one
/// that misses again is measured as it is, and the tables flag its plan.
#[test]
fn at_16gb_a_load_under_the_profiler_that_misses_the_cards_budget_starts_again_on_its_context() {
    async fn profiled() -> String {
        drafted().await.replace("450000000", "533950464")
    }
    let opts = Options { simulated_16gb: true, read_tokens: vec![300], read_gap: Duration::from_millis(5), ..options("sixteen-profiled") };
    let ran = run_on(&opts, get(profiled), |_| {}, |fake| {
        fake.plan = |_, _| Some((524_288, 7_768_344_336, ""));
        fake.context = |_| Some(450_000_000);
        fake.bursts = vec![burst(100.0)];
    });
    let budgets: Vec<(usize, &str)> = ran.traced.iter().map(|(b, args)| (*b, flag(args, "--vram-budget-bytes").unwrap())).collect();
    let (timed, measured) = ("15315334272", "15399284736");
    assert_eq!(budgets, [(0, timed), (0, measured), (1, timed), (1, measured)], "each start under the profiler, then again on what it measured");
    let read: Vec<&Value> = ran.bodies.iter().filter(|b| b["max_tokens"] == 1).collect();
    assert_eq!(read.len(), 2, "the start that missed was asked nothing; the one again read its prompt");
    assert!(ran.record.builds.iter().all(|b| b.kernels.as_ref().is_some_and(|k| k.reads.len() == 1)), "{:?}", ran.record.builds);
    assert!(ran.text.contains("- before, under the profiler: a budget of 15,315,334,272 B (its CUDA context 533,950,464 B), an expert cache of 7,768,344,336 B: not a 16 GB card's budget\n"), "{}", ran.text);
}

/// GitHub #947: a tokenizer of whole words for the text bank's run, the same
/// id for a word whoever asks.
#[derive(Default)]
struct Vocabulary {
    words: Vec<String>,
    ids: std::collections::HashMap<String, u32>,
}

static VOCABULARY: std::sync::Mutex<Option<Vocabulary>> = std::sync::Mutex::new(None);

fn word_ids(text: &str) -> Vec<u32> {
    let mut vocabulary = VOCABULARY.lock().unwrap();
    let Vocabulary { words, ids } = vocabulary.get_or_insert_with(Vocabulary::default);
    text.split_whitespace()
        .map(|word| {
            *ids.entry(word.to_string()).or_insert_with(|| {
                words.push(word.to_string());
                words.len() as u32 - 1
            })
        })
        .collect()
}

/// `/v1/tokenize`, a raw prompt or a user message's words.
async fn tokenize_words(Json(body): Json<Value>) -> Json<Value> {
    let text = body["prompt"].as_str().or(body["messages"][0]["content"].as_str()).unwrap_or("");
    let ids = word_ids(text);
    Json(json!({ "count": ids.len(), "max_model_len": MAX_MODEL_LEN, "token_ids": ids }))
}

/// `/v1/detokenize`: the words, a space between.
async fn detokenize_words(Json(body): Json<Value>) -> Json<Value> {
    let vocabulary = VOCABULARY.lock().unwrap();
    let words = &vocabulary.as_ref().expect("ids were handed out").words;
    let text: Vec<&str> = body["token_ids"].as_array().unwrap().iter().map(|id| words[id.as_u64().unwrap() as usize].as_str()).collect();
    Json(json!({ "text": text.join(" ") }))
}

/// GitHub #947: by default the long prompts are windows of the text bank,
/// cut once for the run, so that every start of every build reads the same
/// text and the record keeps each prompt's sha256; the tables say where the
/// prompts came from and the expert bytes each read moved per prompt token,
/// the long prompts sent alone, the recorded agent requests and the cold
/// prompts read alone under the profiler. `--prompts synthetic` takes the
/// filler generator's.
#[test]
fn the_long_prompts_are_windows_of_the_text_bank_and_each_read_says_its_expert_bytes_per_prompt_token() {
    // Each reading of the counters finds 1,000,000 more expert bytes copied in the prompts' reads.
    let readings = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let counted = Arc::clone(&readings);
    let metrics = get(move || {
        let n = counted.fetch_add(1, Ordering::SeqCst);
        async move {
            let expert = format!("ignis_expert_cache_hits_total{{phase=\"prefill\"}} 1\nignis_expert_bytes_moved_total{{phase=\"prefill\"}} {}\n", n * 1_000_000);
            drafted().await + &expert
        }
    });
    let opts = Options { read_tokens: vec![300], read_gap: Duration::from_millis(5), prompts: Prompts::Bank, ..options("bank") };
    let engine = MockEngine::start_with(
        Router::new()
            .route("/v1/tokenize", post(tokenize_words))
            .route("/v1/detokenize", post(detokenize_words))
            // The bank tokenized whole is past axum's own 2 MiB, as the server's limit is (16 MiB).
            .layer(axum::extract::DefaultBodyLimit::max(16 << 20))
            .route("/metrics", metrics),
    );
    let mut fake = Fake {
        url: engine.url().to_string(),
        config_source: "explicit",
        beside: Vec::new(),
        clock: true,
        rows: vec![(11_500_000_000, true)],
        plan: |_, _| None,
        host: |_, _| None,
        context: |_| None,
        bursts: vec![burst(100.0)],
        started: Vec::new(),
        traced: Vec::new(),
        stop: Arc::default(),
    };
    let record = qwen4_compare::run(&opts, &mut fake);
    let text = render(&record);
    assert_eq!(record.prompts, Prompts::Bank);
    let bank = ignis_bench::bank::text().unwrap().split_whitespace().collect::<Vec<_>>().join(" ");
    let long: Vec<String> = engine
        .state
        .bodies()
        .iter()
        .filter(|b| b["max_tokens"] == 8 || b["max_tokens"] == 1)
        .filter_map(|b| b["messages"][0]["content"].as_str().map(str::to_string))
        .filter(|content| content.split_whitespace().count() >= 150)
        .collect();
    // Each build's start, then each one's start under the profiler: the 200-token prompt alone, two at once; the 300 read alone.
    assert_eq!(long.len(), 4 * 3 + 2, "{}", long.len());
    for content in &long {
        assert!(bank.contains(content.as_str()), "a window of the bank: {}", &content[..80]);
    }
    let sent: BTreeSet<&String> = long.iter().collect();
    assert_eq!(sent.len(), 4, "every start reads the same four prompts: {}", sent.len());
    let named: Vec<(&str, u32)> = record.long_prompts.iter().map(|p| (p.what.as_str(), p.tokens)).collect();
    assert_eq!(
        named,
        [("alone, prompt 1", 200), ("at once, prompt 1", 200), ("at once, prompt 2", 200), ("warm-up under the profiler, prompt 1", 100), ("read alone, prompt 1", 300)]
    );
    assert!(record.long_prompts.iter().all(|p| p.sha256.len() == 64), "{:?}", record.long_prompts);
    assert!(text.contains("The long prompts are windows of the text bank, 260 files of ignis's source and docs at 9dd6d52d, 821,595 tokens"), "{text}");
    let rows = [
        "\n## Expert bytes moved per prompt token\n",
        "| prompts read | before | after |\n",
        // 1,000,000 bytes between the readings around a 200-token prompt read alone, and a 300-token one.
        "| 200-token prompts alone | 5,000 B | 5,000 B |\n",
        "| the cold 300-token prompt read alone under the profiler | 3,333 B | 3,333 B |\n",
        "| the expert bytes moved per prompt token |  | 3,333 B | - | 3,333 B | - |\n",
    ];
    for row in rows {
        assert!(text.contains(row), "{row}: {text}");
    }
    assert!(text.contains("| agent requests | "), "{text}");
    assert!(record.starts.iter().all(|s| s.moved.iter().any(|m| m.what == "agent requests" && m.tokens > 0)), "{:?}", record.starts);
    assert_eq!(exit_code(&record), 0, "{text}");

    let synthetic = run(&Options { kernels: false, ..options("synthetic") }, |_| {});
    assert_eq!(synthetic.record.prompts, Prompts::Synthetic);
    assert!(synthetic.text.contains("The long prompts are the filler generator's words.\n"), "{}", synthetic.text);
}

/// GitHub #951: each read says how its server ran its prompt chunks, by the
/// counters around it: as one captured graph or eagerly, and the host's time
/// taking the graphs before their launches. The long prompts sent alone, a
/// build's starts together, and the cold prompts read alone under the
/// profiler, in a section of their own and in the read's stage table; a
/// server without the counters prints neither.
#[test]
fn each_read_says_how_its_prompt_chunks_ran_and_the_graphs_host_time() {
    // Each reading of the counters finds three more chunks graphed, two of them from execs readied
    // ahead, and one eager, 10 ms more capturing, 2 ms more updating and 30 ms more readying; the
    // instantiations were the load's, the execs' reported peak 20 MiB.
    let readings = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let counted = Arc::clone(&readings);
    let metrics = get(move || {
        let n = counted.fetch_add(1, Ordering::SeqCst);
        async move {
            let expert = format!("ignis_expert_cache_hits_total{{phase=\"prefill\"}} 1\nignis_expert_bytes_moved_total{{phase=\"prefill\"}} {n}\n");
            let graphs = format!(
                "ignis_prefill_chunks_total{{way=\"graphed\"}} {}\nignis_prefill_chunks_total{{way=\"eager\"}} {n}\n\
                 ignis_prefill_graph_failures_total 0\nignis_prefill_graph_execs_total{{how=\"instantiated\"}} 2\n\
                 ignis_prefill_graph_execs_total{{how=\"updated\"}} {n}\nignis_prefill_graph_host_seconds_total{{part=\"capture\"}} {}\n\
                 ignis_prefill_graph_host_seconds_total{{part=\"update\"}} {}\nignis_prefill_graph_host_seconds_total{{part=\"instantiate\"}} 0.02\n\
                 ignis_prefill_graph_ahead_total{{outcome=\"launched\"}} {}\nignis_prefill_graph_host_seconds_total{{part=\"ahead\"}} {}\n\
                 ignis_prefill_graph_exec_bytes{{at=\"peak\"}} 20971520\n",
                3 * n,
                n as f64 * 0.010,
                n as f64 * 0.002,
                2 * n,
                n as f64 * 0.030
            );
            drafted().await + &expert + &graphs
        }
    });
    let opts = Options { read_tokens: vec![300], read_gap: Duration::from_millis(5), ..options("graphs") };
    let ran = run_on(&opts, metrics, |_| {}, |fake| fake.bursts = vec![burst(100.0)]);
    let one = "3 graphed (2 readied ahead), 1 eager; 12 ms (10 + 2 + 0), 30 ms ahead; execs' reported peak 20 MiB";
    let rows = [
        "\n## The prompt chunks: graphed or eager\n".to_string(),
        "| prompts read | before | after |\n".to_string(),
        // Each build's two starts, one 200-token prompt alone in each.
        "| 200-token prompts alone | 6 graphed (4 readied ahead), 2 eager; 24 ms (20 + 4 + 0), 60 ms ahead; execs' reported peak 20 MiB \
         | 6 graphed (4 readied ahead), 2 eager; 24 ms (20 + 4 + 0), 60 ms ahead; execs' reported peak 20 MiB |\n"
            .to_string(),
        format!("| the cold 300-token prompt read alone under the profiler | {one} | {one} |\n"),
        format!("| its prompt chunks, and the graphs' host time: capture + update + instantiation |  | {one} | - | {one} | - |\n"),
    ];
    for row in &rows {
        assert!(ran.text.contains(row.as_str()), "{row}: {}", ran.text);
    }
    assert!(ran.text.contains("| agent requests | "), "{}", ran.text);
    assert!(ran.record.starts.iter().all(|s| s.moved.iter().all(|m| m.graphs.is_some())), "{:?}", ran.record.starts);

    let without = run(&Options { kernels: false, ..options("graphs-none") }, |_| {});
    assert!(!without.text.contains("graphed or eager") && !without.text.contains("graphs' host time"), "{}", without.text);
}
