//! GitHub #934 (ADR 0113): the solo read's loan. Qwen4-35B-A3B offloaded
//! under a 16 GB card's budget, served as the server builds it
//! (`runtime::flash_next_scheduler`), its prefill chunk 2,048 and its solo
//! width 8,192 named:
//!
//! - **The plan's expert cache is the one at the chunk.** With the loan the
//!   workspace line holds the program's buffers at 2,048 and the expert cache
//!   holds what 8,192 adds, lent to its LRU with the staging ring: the cache
//!   and the ring are the plan's at a solo width of 2,048 less the residency
//!   tables' 64 bytes a token of the wider width, its fixed part the same.
//!   `ignis.runtime.solo_loan` says what the loan takes, all of it from the
//!   cache's LRU slots and none from the KV pool's free pages.
//! - **The same tokens as the scratch planned for the whole load**
//!   (`IGNIS_SOLO_LOAN=0`, main's plan): two prompts one after the other,
//!   each read in chunks wider than the chunk -- on the loan, taken back from
//!   the cache by the hand-back before the span -- then written, the loan
//!   lent to the cache again from the first round. The spans run the same
//!   kernels at the same width either way, so the tokens are equal.
//! - **`auto` widens on the loan** (GitHub #935): the solo width unnamed is
//!   4,096, the widest within the default bound on a short request's wait
//!   whose plan keeps the loan, the cache the chunk's.
//! - **The device is prepared at load alone** (GitHub #934's review): with
//!   `IGNIS_ROUTER_MMA` set to a value the MoE ops' prepare refuses once
//!   each load is up, the spans carved at the solo width still run.
//!
//! Vision is on, as the profile has it: the loads keep its rounds' rope
//! deltas and an encode's room, which the loan carves beside its buffers.
//!
//! Machine-local: the directory `IGNIS_QWEN4_DIR` names (`make`: the owner's),
//! with the trellis artifact. The real artifact is on the owner's machine
//! only, so CI cannot have it, nor the card the loads need. Explicit GPU
//! profile (ADR 0006): a missing artifact or GPU is a
//! skip outside it, a failure under it. Run via `scripts/gpu-profile.ps1`.
//! One test: it sets the process's `IGNIS_SOLO_LOAN`, which each load reads.

#![cfg(feature = "cuda")]

use std::path::Path;
use std::sync::Arc;

use ignis_artifact::packer::QWEN4_35B_A3B_ARTIFACT_FILE_NAME;
use ignis_artifact::{FrontendSet, Reader};
use ignis_core::compute::ModelFamily;
use ignis_core::types::{DecodeParams, RequestClass, RequestInput, SchedEvent};
use ignis_core::{gpu_profile, KvPoolSize, Scheduler, VramMode};
use ignis_server::config::SoloWidth;
use ignis_server::runtime::{flash_next_scheduler, EngineShape};
use tracing_subscriber::layer::SubscriberExt;

const MODEL: &str = "qwen4-35b-a3b";
const CONTEXT: u32 = 65_536;
/// A 16 GB card's budget, simulated on the RTX 5090.
const BUDGET: u64 = 15 << 30;
const GENERATED: u32 = 32;
const CHUNK: u32 = 2048;
const SOLO: u32 = 8192;

/// Qwen4-35B-A3B's shape under `--profile rtx5090` at [`CONTEXT`], under
/// [`BUDGET`], at the solo width `solo`.
fn shape(solo: SoloWidth) -> EngineShape {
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
        prefill_chunk: CHUNK,
        prefill_chunk_solo: solo,
        ..shape.at_context(ModelFamily::Qwen4_35bA3b, CONTEXT)
    }
}

/// What a load wrote on this thread, its plan and its solo loan's line, and
/// what it returned.
fn logged<T>(run: impl FnOnce() -> T) -> (T, serde_json::Value, serde_json::Value) {
    let sink = Arc::new(ignis_logging::MemorySink::new());
    let subscriber = tracing_subscriber::registry().with(ignis_logging::JsonLayer::new(sink.clone()));
    let value = tracing::subscriber::with_default(subscriber, run);
    let events: Vec<serde_json::Value> = sink.lines().iter().map(|line| serde_json::from_str(line).expect("json")).collect();
    let last = |name: &str| events.iter().rfind(|event| event["event_name"] == name).cloned().unwrap_or(serde_json::Value::Null);
    (value, last("ignis.runtime.flash_next_plan"), last("ignis.runtime.solo_loan"))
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

/// What a load ran: the tokens each prompt generated, the widest chunk each
/// was read in at the solo width, its plan and its solo loan's line.
struct Ran {
    tokens: Vec<Vec<u32>>,
    widest_solo: Vec<u32>,
    plan: serde_json::Value,
    loan: serde_json::Value,
}

/// A load of `shape` with `IGNIS_SOLO_LOAN` at `switch`, generating for each
/// of `prompts`, one request at a time (none asked: the load alone); `None`
/// on a skip.
fn run(path: &Path, eos: u32, shape: EngineShape, switch: &str, prompts: &[Vec<u32>]) -> Option<Ran> {
    // SAFETY: this file's one test, on its one thread, sets it before each load reads it.
    unsafe { std::env::set_var(ignis_server::config::arch::SOLO_LOAN_SWITCH, switch) };
    let (loaded, plan, loan) = logged(|| flash_next_scheduler(path, MODEL.into(), eos, shape, None));
    let (mut sched, _reserved) = match loaded {
        Ok(loaded) => loaded,
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("load Qwen4-35B-A3B (IGNIS_SOLO_LOAN={switch}): {e}"));
            return None;
        }
    };
    // A value the MoE ops' prepare refuses, once loaded: the device is prepared at load alone, so a
    // span carved at another width (the loan's) reads no switch again.
    // SAFETY: as above; removed before the next load reads it.
    unsafe { std::env::set_var("IGNIS_ROUTER_MMA", "refused-after-load") };
    let (mut generated, mut widest_solo) = (Vec::new(), Vec::new());
    for prompt in prompts {
        let request = sched.submit(input(prompt.clone()), RequestClass::Interactive).expect("submit");
        let (mut tokens, mut widest) = (Vec::new(), 0);
        while !sched.is_idle() {
            for event in sched.advance() {
                match event {
                    SchedEvent::Token { request: r, token } if r == request => tokens.push(token),
                    SchedEvent::PrefillChunk { request: r, chunk_tokens, solo: true, .. } if r == request => {
                        widest = widest.max(chunk_tokens);
                    }
                    _ => {}
                }
            }
        }
        assert!(!tokens.is_empty(), "the prompt generated nothing");
        generated.push(tokens);
        widest_solo.push(widest);
    }
    // SAFETY: as above.
    unsafe { std::env::remove_var("IGNIS_ROUTER_MMA") };
    Some(Ran { tokens: generated, widest_solo, plan, loan })
}

#[test]
#[ignore = "GPU profile only: scripts/gpu-profile.ps1"]
fn a_solo_read_on_the_loan_keeps_the_chunk_s_expert_cache_and_the_tokens_of_the_scratch_planned_at_load() {
    let path = ignis_core::flash_next::qwen4_dir().join(QWEN4_35B_A3B_ARTIFACT_FILE_NAME);
    if !path.exists() && gpu_profile::skip_or_fail(&format!("no Qwen4-35B-A3B artifact at {}", path.display())) {
        return;
    }
    let reader = Reader::open(&path).expect("open the Qwen4-35B-A3B artifact");
    let eos = FrontendSet::from_reader(&reader).expect("frontend").eos_token_id().expect("an eos token");
    drop(reader);
    // Each read in spans wider than the chunk: 8,192 and the rest, then 8,192 and the rest.
    let prompts = [prompt(12_000, 1), prompt(9_000, 2)];

    let Some(Ran { tokens: lent, widest_solo, plan, loan }) = run(&path, eos, shape(SoloWidth::Tokens(SOLO)), "", &prompts)
    else {
        return;
    };
    eprintln!("loan: {loan}");
    eprintln!("plan: {plan}");
    assert_eq!(widest_solo, [SOLO, SOLO], "each prompt read in a chunk at the solo width, on the loan");
    assert_eq!(field(&plan, "kv_pool_policy"), "offloaded", "{plan}");
    assert_eq!(field(&loan, "solo_loan"), "on", "{loan}");
    assert_eq!((bytes(&loan, "prefill_chunk"), bytes(&loan, "solo_width")), (u64::from(CHUNK), u64::from(SOLO)), "{loan}");
    let lent_bytes = bytes(&loan, "lent_bytes");
    assert!(lent_bytes > 256 << 20, "8,192 adds hundreds of MB over 2,048: {loan}");
    assert_eq!((bytes(&loan, "from_lru_bytes"), bytes(&loan, "from_kv_pages_bytes")), (lent_bytes, 0), "{loan}");

    let Some(Ran { tokens: planned, widest_solo, plan: before, loan: off }) =
        run(&path, eos, shape(SoloWidth::Tokens(SOLO)), "0", &prompts)
    else {
        return;
    };
    assert_eq!(field(&off, "solo_loan"), "off", "IGNIS_SOLO_LOAN=0: {off}");
    assert_eq!(widest_solo, [SOLO, SOLO], "main's plan reads at the solo width too");
    // The expert cache and the ring (which the plan's settle trades between
    // them as the fixed part moves) hold what the solo width adds over the
    // chunk, which main's plan reserved beside them, but for the block's 256
    // bytes.
    let cache_and_ring = |plan: &serde_json::Value| bytes(plan, "expert_cache_bytes") + bytes(plan, "prefill_staging_bytes");
    let gained = cache_and_ring(&plan) - cache_and_ring(&before);
    assert!(gained <= lent_bytes && lent_bytes - gained < 256, "the cache and the ring gained {gained} for a {lent_bytes}-byte loan");
    for (i, (a, b)) in lent.iter().zip(&planned).enumerate() {
        assert_eq!(a, b, "prompt {i}: the tokens on the loan differ from the scratch planned at load's");
    }

    // At the chunk's own solo width: the same cache and ring but for the
    // residency tables of the wider width (64 bytes a token) and the 256
    // bytes the narrow buffers round to, and the same fixed part, within the
    // few experts those bytes move.
    let Some(Ran { plan: narrow, loan: none, .. }) = run(&path, eos, shape(SoloWidth::Tokens(CHUNK)), "", &[]) else { return };
    assert_eq!(field(&none, "solo_loan"), "off", "no wider width, no loan: {none}");
    let tables = 64 * u64::from(SOLO - CHUNK);
    let (at_chunk, at_solo) = (cache_and_ring(&narrow), cache_and_ring(&plan));
    assert!(
        at_chunk >= at_solo + tables && at_chunk - at_solo - tables < 256,
        "the cache and the ring at {SOLO} on the loan ({at_solo}) are those at {CHUNK} ({at_chunk}) less {tables} bytes of tables"
    );
    for name in ["expert_cache_bytes", "expert_fixed_bytes"] {
        let (chunk, solo) = (bytes(&narrow, name), bytes(&plan, name));
        assert!(chunk.abs_diff(solo) < 16 << 20, "{name}: {solo} at {SOLO} on the loan, {chunk} at {CHUNK}");
    }

    // GitHub #935: `auto` here is the widest width within the default bound
    // on a short request's wait, 200 percent of the chunk's, whose plan keeps
    // the loan: 4,096, on the loan, the cache and the ring the chunk's but
    // for 4,096's tables.
    let Some(Ran { plan: auto, loan: widened, .. }) = run(&path, eos, shape(SoloWidth::Auto), "", &[]) else { return };
    assert_eq!(field(&widened, "solo_loan"), "on", "`auto` widens on the loan: {widened}");
    assert_eq!((bytes(&widened, "prefill_chunk"), bytes(&widened, "solo_width")), (u64::from(CHUNK), 4096), "{widened}");
    let (tables, at_auto) = (64 * u64::from(4096 - CHUNK), cache_and_ring(&auto));
    assert!(
        at_chunk >= at_auto + tables && at_chunk - at_auto - tables < 256,
        "the cache and the ring of `auto` ({at_auto}) are those at {CHUNK} ({at_chunk}) less {tables} bytes of tables"
    );
}
