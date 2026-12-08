//! GitHub #847 (spec #842): Qwen4-35B-A3B's file whose routed experts are
//! NVFP4, loaded by its path the way `main` loads a model
//! (`load::prepare_model` then `load::load_model`), answers over HTTP with
//! its MTP head off and on. Its load places every expert on the device and
//! stages none (ADR 0054): `ignis.runtime.flash_next_plan` says the plan
//! took the resident branch, an expert cache of the 18,124,636,160 bytes of
//! its 10,240 records of each projection (1,179,904 bytes a gate/up record,
//! 590,080 a down one) and no prefill staging ring. Each answer is the
//! greedy text, thinking off, the loop guard off, held to the word a correct
//! answer holds and printed beside its verdict; the plan names the head's
//! drafts on the load that drafts.
//!
//! Machine-local: the directory `IGNIS_QWEN4_NVFP4_DIR` names, with
//! `qwen4_35b_a3b_nvfp4.ignis` in it (its MTP head a part of it). Explicit GPU
//! profile (ADR 0006): a missing artifact or GPU is a skip outside it, a
//! failure under it. Run via `scripts/gpu-profile.ps1`.

#![cfg(feature = "cuda")]

use std::sync::{Arc, OnceLock};

use ignis_artifact::packer::QWEN4_35B_A3B_NVFP4_ARTIFACT_FILE_NAME;
use ignis_core::compute::ModelFamily;
use ignis_core::gpu_profile;
use serde_json::{json, Value};

#[path = "support/mod.rs"]
mod support;

use support::live_server::SwitchingLiveServer;

/// Every NVFP4 expert record of the file: 40 layers of 256 experts, each a
/// gate/up record of 1,179,904 bytes and a down one of 590,080.
const EVERY_EXPERT_BYTES: u64 = 40 * 256 * (1_179_904 + 590_080);

/// The questions, and the word a correct answer holds.
const QUESTIONS: [(&str, &str); 2] = [
    ("What is the capital of France? Answer in one word.", "paris"),
    ("What is 6 times 7? Answer with the number only.", "42"),
];

/// The events this binary's loads emit, as JSON lines, beside the usual
/// console output: the subscriber is the process's, so a load's event on any
/// thread is read.
fn events() -> &'static Arc<ignis_logging::MemorySink> {
    static SINK: OnceLock<Arc<ignis_logging::MemorySink>> = OnceLock::new();
    SINK.get_or_init(|| {
        use tracing_subscriber::layer::SubscriberExt;
        let sink = Arc::new(ignis_logging::MemorySink::new());
        let subscriber = tracing_subscriber::registry()
            .with(ignis_logging::JsonLayer::new(sink.clone()))
            .with(tracing_subscriber::fmt::layer());
        tracing::subscriber::set_global_default(subscriber).expect("this binary's only subscriber");
        sink
    })
}

/// The last `ignis.runtime.flash_next_plan` event from line `from` of the
/// sink on.
fn plan_since(from: usize) -> Value {
    events().lines()[from..]
        .iter()
        .map(|line| serde_json::from_str::<Value>(line).expect("a JSON line"))
        .rfind(|event| event["event_name"] == "ignis.runtime.flash_next_plan")
        .unwrap_or_else(|| panic!("no flash_next_plan event since line {from}"))
}

/// A field of an event, top-level or among its attributes.
fn field(event: &Value, name: &str) -> Value {
    event.get(name).or_else(|| event["attributes"].get(name)).cloned().unwrap_or_else(|| panic!("no `{name}` in {event}"))
}

fn count(event: &Value, name: &str) -> u64 {
    field(event, name).as_u64().unwrap_or_else(|| panic!("`{name}` is no count in {event}"))
}

/// The start options: a context of 16,384 tokens, no retained host slots
/// and no idle unload, the loop guard off; and `extra`. No config file is
/// read: the lookup names no directory to find one in.
fn options(extra: &[&str]) -> ignis_server::config::Config {
    let mut args: Vec<String> =
        ["--model-max-context", "16384", "--reuse-retained-host", "0", "--model-idle-unload", "0", "--model-loop-guard", "off"]
            .map(String::from)
            .to_vec();
    args.extend(extra.iter().map(|flag| flag.to_string()));
    match ignis_server::config::resolve(&args, |_| None).expect("the options resolve") {
        ignis_server::config::ConfigOutcome::Config(config) => config,
        _ => unreachable!("flags without --help are a config"),
    }
}

/// The greedy answer of the served model to `question`, thinking off.
fn ask(live: &SwitchingLiveServer, model: &str, question: &str) -> String {
    let url = format!("{}/v1/chat/completions", live.url);
    let body = json!({
        "model": model,
        "temperature": 0,
        "enable_thinking": false,
        "max_tokens": 32,
        "messages": [{ "role": "user", "content": question }]
    });
    let (status, text) = live.block_on(async {
        let response = reqwest::Client::new()
            .post(&url)
            .header("content-type", "application/json")
            .body(body.to_string())
            .send()
            .await
            .expect("the request");
        let status = response.status();
        (status, response.text().await.expect("the body"))
    });
    assert!(status.is_success(), "{url}: {status}: {text}");
    let body: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("not JSON ({e}): {text}"));
    body["choices"][0]["message"]["content"].as_str().unwrap_or_else(|| panic!("no answer in {body}")).to_owned()
}

/// A load of the file with `extra` options: its plan held to every expert
/// on the device and nothing staged, and its answers; the wrong ones.
fn load_and_ask(artifact: &std::path::Path, extra: &[&str], what: &str) -> Option<(Value, Vec<String>)> {
    let model = ModelFamily::Qwen4_35bA3b.model_id();
    let from = events().lines().len();
    let live = SwitchingLiveServer::start(options(extra), &artifact.to_string_lossy(), model)?;
    let plan = plan_since(from);
    eprintln!("{what}: {plan}");
    assert_eq!(field(&plan, "kv_pool_policy"), "resident", "{what}: every expert on the device: {plan}");
    assert_eq!(count(&plan, "expert_cache_bytes"), EVERY_EXPERT_BYTES, "{what}: a cache of every NVFP4 expert: {plan}");
    assert_eq!(count(&plan, "prefill_staging_bytes"), 0, "{what}: nothing stages: {plan}");
    let mut wrong = Vec::new();
    for (question, needle) in QUESTIONS {
        let answer = ask(&live, model, question);
        let right = answer.to_lowercase().contains(needle);
        println!("{what}: {question} -> {answer:?}: {}", if right { "right" } else { "WRONG" });
        if !right {
            wrong.push(format!("{what}: {question} -> {answer:?}, wanted {needle:?}"));
        }
    }
    Some((plan, wrong))
}

#[test]
#[ignore = "GPU profile only: Qwen4-35B-A3B's NVFP4 file, and the card exclusively"]
fn qwen4_nvfp4_loads_every_expert_on_the_device_and_answers_with_mtp_off_and_on() {
    events();
    let artifact = ignis_core::flash_next::qwen4_nvfp4_dir().join(QWEN4_35B_A3B_NVFP4_ARTIFACT_FILE_NAME);
    if !artifact.exists() && gpu_profile::skip_or_fail(&format!("no NVFP4 file at {}", artifact.display())) {
        return;
    }
    let Some((off, mut wrong)) = load_and_ask(&artifact, &["--spec-backend", "off"], "MTP off") else { return };
    assert_eq!(field(&off, "speculation"), "off", "{off}");
    let Some((on, wrong_on)) =
        load_and_ask(&artifact, &["--spec-backend", "mtp", "--spec-draft-tokens", "2"], "MTP on")
    else {
        return;
    };
    let drafts = field(&on, "speculation");
    assert!(drafts.as_str().is_some_and(|text| text.starts_with("mtp draft tokens 2")), "the head drafts: {on}");
    wrong.extend(wrong_on);
    assert!(wrong.is_empty(), "answered wrongly: {wrong:#?}");
}
