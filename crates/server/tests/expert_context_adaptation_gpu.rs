//! #843 (spec #842, ADR 0063): an expert model's load lowers the context its
//! profile gave until every expert fits on the device. Qwen4-35B-A3B's
//! trellis artifact under `--profile rtx5090` asks for 1,048,576 tokens; under
//! an explicit VRAM budget that holds every expert beside one full sequence
//! only at 917,504 tokens, it starts at 917,504, every expert resident, says
//! so in `ignis.runtime.flash_next_plan`'s `adapted`, and refuses a prompt
//! longer than the context it kept by that limit.
//!
//! The budget comes from the load's own plan: a first load at a named
//! 917,504 tokens, resident on the RTX 5090, says what its pool took and
//! with how many pages; everything else it planned is the budget less the
//! pool. The budget of the second load is that, and the pool of 917,504
//! tokens and half a step of pages more: room for every expert at 917,504
//! tokens and for none at 983,040, whose plan charges a step of pages more
//! and lines no smaller.
//!
//! GitHub #862: under `--profile rtx-24gb` and the 24 GB class's budget of 24
//! GiB the same file loads at the profile's 1,048,576 tokens, nothing
//! adapted, every expert resident. GitHub #863: under `--profile rtx-16gb`
//! and `--profile rtx-12gb`, at their classes' whole memory, it loads at the
//! profiles' 524,288 and 262,144 tokens, nothing adapted, part of its experts
//! off the card.
//!
//! Machine-local: the directory `IGNIS_QWEN4_DIR` names, with the trellis
//! artifact and the companions the profile's load opens. Explicit GPU
//! profile (ADR 0006): a missing artifact or GPU is a skip outside it, a
//! failure under it. Run via `scripts/gpu-profile.ps1`.

#![cfg(feature = "cuda")]

use std::sync::Arc;

use ignis_artifact::packer::QWEN4_35B_A3B_ARTIFACT_FILE_NAME;
use ignis_artifact::{FrontendSet, Reader};
use ignis_core::compute::ModelFamily;
use ignis_core::types::{DecodeParams, RequestClass, RequestInput, SubmitError};
use ignis_core::{gpu_profile, Scheduler, VramMode};
use ignis_server::runtime::{flash_next_scheduler, EngineShape};
use tracing_subscriber::layer::SubscriberExt;

const MODEL: &str = "qwen4-35b-a3b";
/// The context the budget below holds every expert at.
const KEPT: u32 = 917_504;
const PAGE_TOKENS: u64 = 64;

/// Qwen4-35B-A3B's shape under `--profile rtx5090`, as a start resolves it:
/// the context the profile's, so it may adapt.
fn rtx5090() -> EngineShape {
    let args: Vec<String> = ["--profile", "rtx5090"].iter().map(|flag| flag.to_string()).collect();
    let ignis_server::config::ConfigOutcome::Config(config) =
        ignis_server::config::resolve(&args, |_| None).expect("resolve")
    else {
        panic!("expected a runnable config");
    };
    EngineShape::from(&config.for_family(ModelFamily::Qwen4_35bA3b).expect("Qwen4-35B-A3B"))
}

/// GitHub #862: the simulated 24 GB class's budget, an RTX 3090's or RTX
/// 4090's whole memory (`ignis_server::config::profile::RTX_24GB_SIMULATED_BUDGET_BYTES`).
const BUDGET_24GB: u64 = 25_769_803_776;

/// The plan event a load wrote on this thread, and what it returned.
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

/// A field of a plan event, top-level or among its attributes.
fn field(event: &serde_json::Value, name: &str) -> serde_json::Value {
    event.get(name).or_else(|| event["attributes"].get(name)).cloned().unwrap_or_else(|| panic!("no `{name}` in {event}"))
}

fn bytes(event: &serde_json::Value, name: &str) -> u64 {
    field(event, name).as_u64().unwrap_or_else(|| panic!("`{name}` is no count in {event}"))
}

#[test]
#[ignore = "GPU profile only: scripts/gpu-profile.ps1"]
fn qwen4_trellis_lowers_its_profile_context_until_every_expert_is_resident() {
    let path = ignis_core::flash_next::qwen4_dir().join(QWEN4_35B_A3B_ARTIFACT_FILE_NAME);
    if !path.exists() && gpu_profile::skip_or_fail(&format!("no Qwen4-35B-A3B artifact at {}", path.display())) {
        return;
    }
    let reader = Reader::open(&path).expect("open the Qwen4-35B-A3B artifact");
    let eos = FrontendSet::from_reader(&reader).expect("frontend").eos_token_id().expect("an eos token");
    drop(reader);

    let shape = rtx5090();
    assert_eq!(shape.max_context, 1_048_576, "the profile's context");
    assert!(shape.experts_adapt_context(), "the profile's context adapts");

    // The plan at a named 917,504 tokens, on the budget the card leaves.
    let named = EngineShape { adaptable: ignis_server::adaptation::Adaptable::NONE, ..shape.at_context(ModelFamily::Qwen4_35bA3b, KEPT) };
    let (loaded, plan) = planned(|| flash_next_scheduler(&path, MODEL.into(), eos, named, None));
    if let Err(e) = &loaded {
        gpu_profile::skip_or_fail(&format!("load Qwen4-35B-A3B at {KEPT} tokens: {e}"));
        return;
    }
    drop(loaded);
    if field(&plan, "kv_pool_policy") != "resident" {
        gpu_profile::skip_or_fail(&format!("the card does not hold every expert at {KEPT} tokens: {plan}"));
        return;
    }
    let every_expert = bytes(&plan, "expert_cache_bytes");
    let (pool, pages) = (bytes(&plan, "kv_pool_bytes"), bytes(&plan, "kv_pool_pages"));
    let page = pool / pages;
    let others = bytes(&plan, "budget_bytes") - pool;
    let budget = others + page * (u64::from(KEPT) / PAGE_TOKENS + 512);
    eprintln!("at {KEPT} tokens: {pages} pages of {page} bytes, {others} bytes beside them; budget {budget}");

    // The profile's 1,048,576 tokens under that budget.
    let held = EngineShape { vram: VramMode::Explicit { budget_bytes: budget, allow_oversubscription: false }, ..shape };
    let (loaded, plan) = planned(|| flash_next_scheduler(&path, MODEL.into(), eos, held, None));
    let (mut sched, _reserved) = loaded.unwrap_or_else(|e| panic!("the load under {budget} bytes: {e}"));
    assert_eq!(
        field(&plan, "adapted"),
        format!("max_context 1048576 -> {KEPT} (adapt_context_step 65536, every expert in VRAM)").as_str(),
        "{plan}"
    );
    assert_eq!(field(&plan, "kv_pool_policy"), "resident", "{plan}");
    assert_eq!(bytes(&plan, "expert_cache_bytes"), every_expert, "every expert on the device: {plan}");
    assert_eq!(bytes(&plan, "prefill_staging_bytes"), 0, "nothing streams: {plan}");
    assert!(bytes(&plan, "kv_pool_tokens") >= u64::from(KEPT), "one full sequence: {plan}");

    // The context it kept is the one the scheduler admits up to.
    let input = RequestInput {
        decision: None,
        model: MODEL.into(),
        tokens: vec![1000; KEPT as usize],
        params: DecodeParams { max_tokens: Some(1), ..DecodeParams::default() },
        multimodal: None,
        opener_tokens: None,
        user_turn_tokens: None,
        system_block_tokens: None,
        reuse_boundaries: Vec::new(),
        constrained: None,
        forced_literal: None,
        grammar: None,
        warm_up: false,
    };
    match sched.submit(input, RequestClass::Interactive) {
        Err(SubmitError::ContextExceeded { limit, .. }) => assert_eq!(limit, KEPT),
        other => panic!("a prompt of {KEPT} tokens at a context of {KEPT}: {other:?}"),
    }
}

/// GitHub #862: under `--profile rtx-24gb` and the 24 GB class's budget of 24
/// GiB (`--vram-budget-bytes 25769803776`) Qwen4-35B-A3B's trellis file loads
/// at the profile's 1,048,576 tokens with nothing adapted, device-only: every
/// expert in VRAM (the cache the 5090's own load holds, 12,130,058,240
/// bytes), nothing staged, a KV pool past one full sequence. The server's
/// plan test of the profile (`runtime`'s) puts the pool at about 27,354
/// pages; this load's own figures are printed for the record.
#[test]
#[ignore = "GPU profile only: scripts/gpu-profile.ps1"]
fn qwen4_trellis_loads_device_only_at_1048576_tokens_under_the_rtx_24gb_profile_and_24_gib() {
    let path = ignis_core::flash_next::qwen4_dir().join(QWEN4_35B_A3B_ARTIFACT_FILE_NAME);
    if !path.exists() && gpu_profile::skip_or_fail(&format!("no Qwen4-35B-A3B artifact at {}", path.display())) {
        return;
    }
    let reader = Reader::open(&path).expect("open the Qwen4-35B-A3B artifact");
    let eos = FrontendSet::from_reader(&reader).expect("frontend").eos_token_id().expect("an eos token");
    drop(reader);

    let args: Vec<String> = ["--profile", "rtx-24gb", "--vram-budget-bytes", "25769803776"].iter().map(|flag| flag.to_string()).collect();
    let ignis_server::config::ConfigOutcome::Config(config) = ignis_server::config::resolve(&args, |_| None).expect("resolve") else {
        panic!("expected a runnable config");
    };
    let shape = EngineShape::from(&config.for_family(ModelFamily::Qwen4_35bA3b).expect("Qwen4-35B-A3B"));
    assert_eq!((shape.max_context, shape.vram), (1_048_576, VramMode::Explicit { budget_bytes: BUDGET_24GB, allow_oversubscription: false }));
    let (loaded, plan) = planned(|| flash_next_scheduler(&path, MODEL.into(), eos, shape, None));
    if let Err(e) = &loaded {
        gpu_profile::skip_or_fail(&format!("load Qwen4-35B-A3B under rtx-24gb and {BUDGET_24GB} bytes: {e}"));
        return;
    }
    drop(loaded);
    eprintln!("rtx-24gb at 24 GiB: {plan}");
    assert_eq!(bytes(&plan, "budget_bytes"), BUDGET_24GB, "{plan}");
    assert_eq!(field(&plan, "adapted"), "", "nothing adapted: {plan}");
    assert_eq!(field(&plan, "kv_pool_policy"), "resident", "device-only: {plan}");
    assert_eq!(bytes(&plan, "expert_cache_bytes"), 12_130_058_240, "every expert on the device: {plan}");
    assert_eq!(bytes(&plan, "prefill_staging_bytes"), 0, "nothing streams: {plan}");
    assert!(bytes(&plan, "kv_pool_tokens") >= 1_048_576, "one full sequence: {plan}");
}

/// GitHub #863: under `--profile rtx-16gb` and `--profile rtx-12gb`, each at
/// its class's whole memory
/// (`ignis_server::config::profile::RTX_16GB_SIMULATED_BUDGET_BYTES` and
/// `RTX_12GB_SIMULATED_BUDGET_BYTES`), Qwen4-35B-A3B's trellis file loads at
/// the profile's context, 524,288 and 262,144 tokens, with nothing adapted
/// and part of its experts off the card: an offloaded plan whose expert cache
/// is below every expert and above the family's 3.5 GiB floor, a ring
/// staging the rest, and a KV pool of at least one full sequence. The
/// server's plan test of the profiles (`runtime`'s) puts the caches at
/// 9,091,798,800 and 6,510,424,592 bytes; this load's own figures are
/// printed for the record.
#[test]
#[ignore = "GPU profile only: scripts/gpu-profile.ps1"]
fn qwen4_trellis_loads_offloaded_at_the_profile_context_under_the_16_and_12gb_profiles() {
    let path = ignis_core::flash_next::qwen4_dir().join(QWEN4_35B_A3B_ARTIFACT_FILE_NAME);
    if !path.exists() && gpu_profile::skip_or_fail(&format!("no Qwen4-35B-A3B artifact at {}", path.display())) {
        return;
    }
    let reader = Reader::open(&path).expect("open the Qwen4-35B-A3B artifact");
    let eos = FrontendSet::from_reader(&reader).expect("frontend").eos_token_id().expect("an eos token");
    drop(reader);

    for (profile, budget, context) in [("rtx-16gb", 17_179_869_184u64, 524_288u32), ("rtx-12gb", 12_884_901_888, 262_144)] {
        let args: Vec<String> = vec!["--profile".into(), profile.into(), "--vram-budget-bytes".into(), budget.to_string()];
        let ignis_server::config::ConfigOutcome::Config(config) = ignis_server::config::resolve(&args, |_| None).expect("resolve") else {
            panic!("expected a runnable config");
        };
        let shape = EngineShape::from(&config.for_family(ModelFamily::Qwen4_35bA3b).expect("Qwen4-35B-A3B"));
        let explicit = VramMode::Explicit { budget_bytes: budget, allow_oversubscription: false };
        assert_eq!((shape.max_context, shape.vram), (context, explicit), "{profile}");
        let (loaded, plan) = planned(|| flash_next_scheduler(&path, MODEL.into(), eos, shape, None));
        if let Err(e) = &loaded {
            gpu_profile::skip_or_fail(&format!("load Qwen4-35B-A3B under {profile} and {budget} bytes: {e}"));
            return;
        }
        drop(loaded);
        eprintln!("{profile} at {budget} bytes: {plan}");
        assert_eq!(bytes(&plan, "budget_bytes"), budget, "{profile}: {plan}");
        assert_eq!(field(&plan, "adapted"), "", "{profile}: nothing adapted: {plan}");
        assert_eq!(bytes(&plan, "max_context"), u64::from(context), "{profile}: the profile's context: {plan}");
        assert_eq!(field(&plan, "kv_pool_policy"), "offloaded", "{profile}: {plan}");
        let cache = bytes(&plan, "expert_cache_bytes");
        assert!((7u64 << 29..12_130_058_240).contains(&cache), "{profile}: part of the experts, above the floor: {plan}");
        assert!(bytes(&plan, "prefill_staging_bytes") > 0, "{profile}: the rest stream: {plan}");
        assert!(bytes(&plan, "kv_pool_tokens") >= u64::from(context), "{profile}: one full sequence: {plan}");
    }
}
