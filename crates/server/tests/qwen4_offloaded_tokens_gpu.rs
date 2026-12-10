//! GitHub #857 (spec #853, ADR 0054, ADR 0055): an offloaded expert model
//! generates the tokens a device-only one does. Qwen4-35B-A3B under
//! `--profile rtx5090`, served as the server builds it
//! (`runtime::flash_next_scheduler`), at 65,536 tokens of context, a KV pool
//! of 131,072 tokens and text only:
//!
//! - **Device-only** on the card's own budget: every expert in VRAM, no
//!   expert pool, the split ignored.
//! - **Offloaded** under a VRAM budget of 15 GiB, a 16 GB card's: the expert
//!   cache split by the profile's LRU bytes (rtx5090's 4 GiB) into a fixed part (the pinned hot
//!   set, no copy in host RAM) and an LRU, the expert pool in host RAM holding
//!   every projection outside the fixed part. The plan line names the three.
//!
//! Two prompts, one at a time, greedy, generate the same tokens on both.
//!
//! GitHub #864: the same of the file whose routed experts are NVFP4, whose
//! load #847 kept on the device alone: offloaded under the same 15 GiB, its
//! cache, fixed part and pool in NVFP4 records.
//!
//! Machine-local: the directories `IGNIS_QWEN4_DIR` and
//! `IGNIS_QWEN4_NVFP4_DIR` name, with the trellis and the NVFP4 artifact.
//! Explicit GPU profile (ADR 0006): a missing artifact or GPU is a skip
//! outside it, a failure under it. Run via `scripts/gpu-profile.ps1`.

#![cfg(feature = "cuda")]

use std::sync::Arc;

use std::path::{Path, PathBuf};

use ignis_artifact::packer::{QWEN4_35B_A3B_ARTIFACT_FILE_NAME, QWEN4_35B_A3B_NVFP4_ARTIFACT_FILE_NAME};
use ignis_artifact::{FrontendSet, Reader};
use ignis_core::compute::ModelFamily;
use ignis_core::types::{DecodeParams, RequestClass, RequestInput, SchedEvent};
use ignis_core::{gpu_profile, KvPoolSize, Scheduler, VramMode};
use ignis_server::runtime::{flash_next_scheduler, EngineShape};
use tracing_subscriber::layer::SubscriberExt;

const MODEL: &str = "qwen4-35b-a3b";
const CONTEXT: u32 = 65_536;
/// A 16 GB card's budget, simulated on the RTX 5090.
const BUDGET: u64 = 15 << 30;
const GENERATED: u32 = 48;

/// Qwen4-35B-A3B's shape under `--profile rtx5090` at [`CONTEXT`], text only,
/// with a KV pool that both plans hold, its solo width named at the prefill
/// chunk: the offloaded plan's LRU is then the one asked whole (GitHub #935's
/// `auto` would lend it 4,096's scratch, `qwen4_solo_loan_gpu`'s case).
fn rtx5090() -> EngineShape {
    let args: Vec<String> = ["--profile", "rtx5090"].iter().map(|flag| flag.to_string()).collect();
    let ignis_server::config::ConfigOutcome::Config(config) =
        ignis_server::config::resolve(&args, |_| None).expect("resolve")
    else {
        panic!("expected a runnable config");
    };
    let shape = EngineShape::from(&config.for_family(ModelFamily::Qwen4_35bA3b).expect("Qwen4-35B-A3B"));
    EngineShape {
        adaptable: ignis_server::adaptation::Adaptable::NONE,
        kv_pool: Some(KvPoolSize::Tokens(131_072)),
        vision: None,
        prefill_chunk_solo: ignis_server::config::SoloWidth::Tokens(shape.prefill_chunk),
        ..shape.at_context(ModelFamily::Qwen4_35bA3b, CONTEXT)
    }
}

/// The last plan event a load wrote on this thread, and what it returned.
fn planned<T>(run: impl FnOnce() -> T) -> (T, serde_json::Value) {
    let sink = Arc::new(ignis_logging::MemorySink::new());
    let subscriber = tracing_subscriber::registry().with(ignis_logging::JsonLayer::new(sink.clone()));
    let value = tracing::subscriber::with_default(subscriber, run);
    let events: Vec<serde_json::Value> = sink.lines().iter().map(|line| serde_json::from_str(line).expect("json")).collect();
    let plan = events
        .into_iter()
        .rfind(|event| event["event_name"] == "ignis.runtime.flash_next_plan")
        .unwrap_or(serde_json::Value::Null);
    (value, plan)
}

fn field(event: &serde_json::Value, name: &str) -> serde_json::Value {
    event.get(name).or_else(|| event["attributes"].get(name)).cloned().unwrap_or_else(|| panic!("no `{name}` in {event}"))
}

fn bytes(event: &serde_json::Value, name: &str) -> u64 {
    field(event, name).as_u64().unwrap_or_else(|| panic!("`{name}` is no count in {event}"))
}

fn input(tokens: Vec<u32>) -> RequestInput {
    RequestInput {
        decision: None,
        model: MODEL.into(),
        tokens,
        params: DecodeParams { max_tokens: Some(GENERATED), ..DecodeParams::default() },
        multimodal: None,
        opener_tokens: None,
        user_turn_tokens: None,
        system_block_tokens: None,
        reuse_boundaries: Vec::new(),
        constrained: None,
        forced_literal: None,
        grammar: None,
        warm_up: false,
    }
}

fn prompt(len: u32, salt: u32) -> Vec<u32> {
    (0..len).map(|i| 1000 + (i * 7919 + salt * 104_729) % 60_000).collect()
}

/// The tokens each prompt generates, one request at a time, on a load of
/// the artifact at `path` of `shape`; its plan event; `None` on a skip.
fn generate(path: &Path, shape: EngineShape, eos: u32, prompts: &[Vec<u32>]) -> Option<(Vec<Vec<u32>>, serde_json::Value)> {
    let (loaded, plan) = planned(|| flash_next_scheduler(path, MODEL.into(), eos, shape, None));
    let (mut sched, _reserved) = match loaded {
        Ok(loaded) => loaded,
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("load Qwen4-35B-A3B under {:?}: {e}", shape.vram));
            return None;
        }
    };
    let mut generated = Vec::new();
    for prompt in prompts {
        let request = sched.submit(input(prompt.clone()), RequestClass::Interactive).expect("submit");
        let mut tokens = Vec::new();
        while !sched.is_idle() {
            for event in sched.advance() {
                if let SchedEvent::Token { request: r, token } = event {
                    if r == request {
                        tokens.push(token);
                    }
                }
            }
        }
        assert!(!tokens.is_empty(), "the prompt generated nothing");
        generated.push(tokens);
    }
    Some((generated, plan))
}

/// The device-only load of the artifact at `path` against the offloaded one
/// under [`BUDGET`], as the module says, whose experts are `every_expert`
/// bytes.
fn offloaded_against_device_only(path: PathBuf, every_expert: u64) {
    if !path.exists() && gpu_profile::skip_or_fail(&format!("no Qwen4-35B-A3B artifact at {}", path.display())) {
        return;
    }
    let reader = Reader::open(&path).expect("open the Qwen4-35B-A3B artifact");
    let eos = FrontendSet::from_reader(&reader).expect("frontend").eos_token_id().expect("an eos token");
    drop(reader);
    let prompts = [prompt(300, 1), prompt(700, 2)];

    let shape = rtx5090();
    let Some((resident, plan)) = generate(&path, shape, eos, &prompts) else { return };
    if field(&plan, "kv_pool_policy") != "resident" {
        gpu_profile::skip_or_fail(&format!("the card does not hold every expert: {plan}"));
        return;
    }
    assert_eq!(bytes(&plan, "expert_cache_bytes"), every_expert, "device-only: {plan}");
    assert_eq!((bytes(&plan, "expert_pool_bytes"), bytes(&plan, "expert_lru_planned_bytes")), (0, 0), "device-only: {plan}");

    let offloaded = EngineShape { vram: VramMode::Explicit { budget_bytes: BUDGET, allow_oversubscription: false }, ..shape };
    let Some((streamed, plan)) = generate(&path, offloaded, eos, &prompts) else { return };
    eprintln!("offloaded plan: {plan}");
    assert_eq!(field(&plan, "kv_pool_policy"), "offloaded", "{plan}");
    let (fixed, lru, pool) = (bytes(&plan, "expert_fixed_bytes"), bytes(&plan, "expert_lru_planned_bytes"), bytes(&plan, "expert_pool_bytes"));
    assert_eq!(field(&plan, "expert_split"), "expert_lru_bytes 4294967296", "the profile's LRU: {plan}");
    assert!(fixed > 0 && lru >= 4 << 30, "a fixed part and the LRU asked: {plan}");
    assert!(fixed + lru <= bytes(&plan, "expert_cache_bytes"), "{plan}");
    assert_eq!(pool + fixed, every_expert, "the expert pool holds every projection outside the fixed part: {plan}");

    for (i, (a, b)) in resident.iter().zip(&streamed).enumerate() {
        assert_eq!(a, b, "prompt {i}: the offloaded load's tokens differ from the device-only one's");
    }
}

#[test]
#[ignore = "GPU profile only: scripts/gpu-profile.ps1"]
fn an_offloaded_qwen4_load_generates_the_tokens_of_a_device_only_one() {
    offloaded_against_device_only(ignis_core::flash_next::qwen4_dir().join(QWEN4_35B_A3B_ARTIFACT_FILE_NAME), 12_130_058_240);
}

/// GitHub #864: the NVFP4 file's experts, 10,240 gate/up records of
/// 1,179,904 bytes and as many down ones of 590,080, offload too. The
/// kernels read a record from the slot the residency gives, wherever it
/// came from, so the tokens are the device-only load's, drafting or not.
#[test]
#[ignore = "GPU profile only: scripts/gpu-profile.ps1"]
fn an_offloaded_nvfp4_qwen4_load_generates_the_tokens_of_a_device_only_one() {
    offloaded_against_device_only(
        ignis_core::flash_next::qwen4_nvfp4_dir().join(QWEN4_35B_A3B_NVFP4_ARTIFACT_FILE_NAME),
        40 * 256 * (1_179_904 + 590_080),
    );
}
