//! GitHub #942 (spec #937): the server's VRAM plan holds Qwen4-35B-A3B's INT8
//! copies. A load whose prompt runs its dense products and hyper-connection
//! mixes INT8 by INT8 (`--model-prefill-dense-format int8` with 8-bit prompt
//! activations on; GitHub #944: `--model-prefill-hc-activations int8`) keeps
//! INT8 copies of the mixes (#943), 338,247,680 bytes beside the 8-bit
//! weights; GitHub #971: the five dense matrices' and the shared experts'
//! copies, 1,386,741,760 bytes it kept beside them before, are each call's
//! own, in its workspace. The plan the server builds for it
//! (`runtime::flash_next_scheduler`) charges the mixes' on its
//! `trellis_dense` line, which the start's `ignis.runtime.flash_next_plan`
//! line gives as `trellis_dense_bytes`, and under a 16 GB card's budget the
//! expert cache has at least that much less than a load of BF16 activations.
//! Planned with a host margin no host has, so each load stops at its host
//! plan, past the VRAM plan and before it pins anything.
//!
//! Machine-local: the directory `IGNIS_QWEN4_DIR` names (`make`: the owner's).
//! The real artifact is on the owner's machine only, so CI cannot have it.
//! Explicit GPU profile (ADR 0006): a missing artifact or GPU is a skip
//! outside `IGNIS_GPU_PROFILE=1` and a failure under it.

#![cfg(feature = "cuda")]

use std::sync::Arc;

use ignis_artifact::packer::QWEN4_35B_A3B_ARTIFACT_FILE_NAME;
use ignis_artifact::{FrontendSet, Reader};
use ignis_core::compute::ModelFamily;
use ignis_core::{gpu_profile, KvPoolSize, PrefillDenseFormat, PrefillDenseSwitch, PrefillHcActivations, VramMode};
use ignis_server::runtime::{flash_next_scheduler, EngineShape};
use tracing_subscriber::layer::SubscriberExt;

const MODEL: &str = "qwen4-35b-a3b";
/// A 16 GB card's budget, simulated on the RTX 5090.
const BUDGET: u64 = 15 << 30;
/// The mixes' INT8 copies' bytes, from the model's shapes (the notes of
/// #943): the copies a load holds.
const INT8_COPIES: u64 = 338_247_680;

/// Qwen4-35B-A3B's shape under `--profile rtx5090` at 65,536 tokens under
/// [`BUDGET`], its prompt's dense products and hyper-connection mixes INT8 by
/// INT8 (`int8`) or on BF16 activations.
fn shape(int8: bool) -> EngineShape {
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
        vram: VramMode::Explicit { budget_bytes: BUDGET, allow_oversubscription: false },
        // As the bench's 16 GB plan starts it: a cache below its floor starts with a warning.
        allow_expert_cache_below_floor: true,
        prefill_chunk: 2048,
        prefill_dense_activations: if int8 { PrefillDenseSwitch::Fp8 } else { PrefillDenseSwitch::Bf16 },
        prefill_dense_format: if int8 { PrefillDenseFormat::Int8 } else { PrefillDenseFormat::Auto },
        prefill_hc_activations: if int8 { PrefillHcActivations::Int8 } else { PrefillHcActivations::Bf16 },
        host_margin_bytes: 1 << 40,
        ..shape.at_context(ModelFamily::Qwen4_35bA3b, 65_536)
    }
}

/// The plan's `ignis.runtime.flash_next_plan` line of a load of `shape`,
/// which stops at its host plan; `None` on a skip.
fn planned(path: &std::path::Path, eos: u32, shape: EngineShape) -> Option<serde_json::Value> {
    let sink = Arc::new(ignis_logging::MemorySink::new());
    let subscriber = tracing_subscriber::registry().with(ignis_logging::JsonLayer::new(sink.clone()));
    let loaded = tracing::subscriber::with_default(subscriber, || flash_next_scheduler(path, MODEL.into(), eos, shape, None));
    match loaded {
        Err(e) if e.contains("not enough RAM") => {}
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("plan Qwen4-35B-A3B: {e}"));
            return None;
        }
        Ok(_) => panic!("a 1 TiB host margin holds no load"),
    }
    let events: Vec<serde_json::Value> = sink.lines().iter().map(|line| serde_json::from_str(line).expect("json")).collect();
    events.iter().rfind(|event| event["event_name"] == "ignis.runtime.flash_next_plan").cloned()
}

fn bytes(event: &serde_json::Value, name: &str) -> u64 {
    event.get(name).or_else(|| event["attributes"].get(name)).and_then(serde_json::Value::as_u64).unwrap_or_else(|| panic!("no count `{name}` in {event}"))
}

#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifact"]
fn the_plan_charges_the_int8_copies_and_the_expert_cache_gives_them_up() {
    let path = ignis_core::flash_next::qwen4_dir().join(QWEN4_35B_A3B_ARTIFACT_FILE_NAME);
    if !path.exists() && gpu_profile::skip_or_fail(&format!("no Qwen4-35B-A3B artifact at {}", path.display())) {
        return;
    }
    let reader = Reader::open(&path).expect("open the Qwen4-35B-A3B artifact");
    let eos = FrontendSet::from_reader(&reader).expect("frontend").eos_token_id().expect("an eos token");
    let Some(bf16) = planned(&path, eos, shape(false)) else { return };
    let Some(int8) = planned(&path, eos, shape(true)) else { return };
    assert_eq!(bytes(&bf16, "trellis_dense_bytes"), 0, "BF16 activations hold no INT8 copy: {bf16}");
    assert_eq!(bytes(&int8, "trellis_dense_bytes"), INT8_COPIES, "the mixes' INT8 copies alone on the plan's line: {int8}");
    let (cache_bf16, cache_int8) = (bytes(&bf16, "expert_cache_bytes"), bytes(&int8, "expert_cache_bytes"));
    println!("expert cache under {BUDGET} bytes: BF16 activations {cache_bf16}, INT8 {cache_int8}");
    assert!(
        cache_bf16 >= cache_int8 + INT8_COPIES,
        "the expert cache gives up the INT8 copies' bytes: {cache_bf16} against {cache_int8}"
    );
}
