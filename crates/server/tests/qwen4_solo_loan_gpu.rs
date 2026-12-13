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
//! - **The same tokens and logits as the scratch planned for the whole load**
//!   (`IGNIS_SOLO_LOAN=0`, main's plan): two prompts one after the other,
//!   each read in chunks wider than the chunk -- on the loan, taken back from
//!   the cache by the hand-back before the span -- then written, the loan
//!   lent to the cache again from the first round. The spans run the same
//!   kernels at the same width either way, so the tokens are equal. GitHub
//!   #952: then a decision over the whole vocabulary on a third prompt, read
//!   at the solo width after the writing lent the loan: its last logits, the
//!   vocabulary's log-sum-exp and argmax are equal bit for bit. At 8,192
//!   and at 16,384, the 16 GB class's width.
//! - **`auto` widens on the loan** (GitHub #935): the solo width unnamed is
//!   the widest proven width whose plan keeps the loan, the cache the
//!   chunk's but for that width's tables. GitHub #946: a prompt read under it
//!   alone takes its first span at the chunk, timed, and each wider span from
//!   the 2,048-token grid, as wide as its timed spans allow within the wait
//!   bound, up to that width, on the loan.
//! - GitHub #946: a solo read's first span is the chunk, at a named width
//!   too, so each prompt here is read at most the solo width a span past its
//!   first 2,048 tokens.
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

use ignis_artifact::flash_next::FlashNextGeometry;
use ignis_artifact::packer::QWEN4_35B_A3B_ARTIFACT_FILE_NAME;
use ignis_artifact::{FrontendSet, Reader};
use ignis_core::compute::ModelFamily;
use ignis_core::decision::Readout;
use ignis_core::types::{DecisionRead, DecodeParams, RequestClass, RequestInput, SchedEvent};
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
/// GitHub #952: the 16 GB class's solo width.
const WIDEST: u32 = 16_384;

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

/// What a load ran: the tokens each prompt generated, then GitHub #952's
/// readout of each decision, the widest chunk each prompt and each decision
/// was read in at the solo width, its plan and its solo loan's line.
struct Ran {
    tokens: Vec<Vec<u32>>,
    readouts: Vec<Readout>,
    widest_solo: Vec<u32>,
    /// Each prompt's prefill spans, `(start, tokens)` in order (GitHub #946).
    spans: Vec<Vec<(u32, u32)>>,
    plan: serde_json::Value,
    loan: serde_json::Value,
}

/// A decision over every token of a vocabulary of `vocab`: its readout is
/// the prompt's last logits whole.
fn every_token(vocab: u32) -> DecisionRead {
    DecisionRead::Answers((0..vocab).collect::<Vec<u32>>().into())
}

/// `on`'s readout against `off`'s, bit for bit: the logits, the whole
/// vocabulary's log-sum-exp and its argmax; where the logits first differ.
fn same_readout(on: &Readout, off: &Readout) -> Result<(), String> {
    let differing: Vec<usize> =
        on.logits.iter().zip(&off.logits).enumerate().filter(|(_, (a, b))| a.to_bits() != b.to_bits()).map(|(i, _)| i).collect();
    if let Some(&column) = differing.first() {
        return Err(format!(
            "{} of {} logits differ, the first at column {column}: {} on the loan, {} without",
            differing.len(),
            on.logits.len(),
            on.logits[column],
            off.logits[column]
        ));
    }
    if on.logits.len() != off.logits.len()
        || on.full_log_sum_exp.to_bits() != off.full_log_sum_exp.to_bits()
        || on.full_argmax != off.full_argmax
    {
        return Err(format!(
            "{} logits, log-sum-exp {} and argmax {} on the loan; {}, {} and {} without",
            on.logits.len(),
            on.full_log_sum_exp,
            on.full_argmax,
            off.logits.len(),
            off.full_log_sum_exp,
            off.full_argmax
        ));
    }
    Ok(())
}

/// A load of `shape` with `IGNIS_SOLO_LOAN` at `switch`, generating for each
/// of `prompts`, then reading each of `readouts` as a decision over every
/// token of the vocabulary of `vocab` (GitHub #952), one request at a time
/// (none asked: the load alone); `None` on a skip.
fn run(
    path: &Path,
    eos: u32,
    shape: EngineShape,
    switch: &str,
    prompts: &[Vec<u32>],
    readouts: &[Vec<u32>],
    vocab: u32,
) -> Option<Ran> {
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
    let (mut generated, mut widest_solo, mut spans) = (Vec::new(), Vec::new(), Vec::new());
    for prompt in prompts {
        let request = sched.submit(input(prompt.clone()), RequestClass::Interactive).expect("submit");
        let (mut tokens, mut widest, mut read) = (Vec::new(), 0, Vec::new());
        while !sched.is_idle() {
            for event in sched.advance() {
                match event {
                    SchedEvent::Token { request: r, token } if r == request => tokens.push(token),
                    SchedEvent::PrefillChunk { request: r, chunk_tokens, prefilled_tokens, solo, .. } if r == request => {
                        read.push((prefilled_tokens - chunk_tokens, chunk_tokens));
                        if solo {
                            widest = widest.max(chunk_tokens);
                        }
                    }
                    _ => {}
                }
            }
        }
        assert!(!tokens.is_empty(), "the prompt generated nothing");
        generated.push(tokens);
        widest_solo.push(widest);
        spans.push(read);
    }
    // GitHub #952: each read after the writing lent the loan to the cache, so its span takes it back.
    let mut read = Vec::new();
    for prompt in readouts {
        let decision = RequestInput { decision: Some(every_token(vocab)), ..input(prompt.clone()) };
        let request = sched.submit(decision, RequestClass::Interactive).expect("submit the decision");
        let (mut readout, mut widest) = (None, 0);
        while !sched.is_idle() {
            for event in sched.advance() {
                match event {
                    SchedEvent::Done { request: r, readout: answer, .. } if r == request => readout = answer,
                    SchedEvent::PrefillChunk { request: r, chunk_tokens, solo: true, .. } if r == request => {
                        widest = widest.max(chunk_tokens);
                    }
                    _ => {}
                }
            }
        }
        let readout = readout.expect("the decision finished with its readout");
        assert_eq!(readout.logits.len(), vocab as usize, "the readout holds the whole vocabulary");
        read.push(readout);
        widest_solo.push(widest);
    }
    // SAFETY: as above.
    unsafe { std::env::remove_var("IGNIS_ROUTER_MMA") };
    Some(Ran { tokens: generated, readouts: read, widest_solo, spans, plan, loan })
}

/// The loan against the scratch planned at load at the solo width `solo`:
/// the same tokens for `prompts` and the same readouts, bit for bit, for
/// `readouts`, each read at the solo width; the loan's run and the other.
fn same_on_the_loan(
    path: &Path,
    eos: u32,
    solo: u32,
    prompts: &[Vec<u32>],
    readouts: &[Vec<u32>],
    vocab: u32,
) -> Option<(Ran, Ran)> {
    let lent = run(path, eos, shape(SoloWidth::Tokens(solo)), "", prompts, readouts, vocab)?;
    assert_eq!(field(&lent.loan, "solo_loan"), "on", "{}", lent.loan);
    assert_eq!(bytes(&lent.loan, "solo_width"), u64::from(solo), "{}", lent.loan);
    let planned = run(path, eos, shape(SoloWidth::Tokens(solo)), "0", prompts, readouts, vocab)?;
    assert_eq!(field(&planned.loan, "solo_loan"), "off", "IGNIS_SOLO_LOAN=0: {}", planned.loan);
    // GitHub #946: past a first span at the chunk, wider spans up to the solo width, the same cuts either way.
    assert!(lent.widest_solo.iter().all(|&widest| widest > CHUNK && widest <= solo), "{:?}: read wider than the chunk, on the loan", lent.widest_solo);
    assert_eq!(planned.widest_solo, lent.widest_solo, "main's plan reads at the same widths");
    for (i, (a, b)) in lent.tokens.iter().zip(&planned.tokens).enumerate() {
        assert_eq!(a, b, "at {solo}, prompt {i}: the tokens on the loan differ from the scratch planned at load's");
    }
    for (i, (on, off)) in lent.readouts.iter().zip(&planned.readouts).enumerate() {
        if let Err(moved) = same_readout(on, off) {
            panic!("at {solo}, readout {i}: the loan moves the logits: {moved}");
        }
    }
    eprintln!("at {solo}: {} readouts bit for bit with and without the loan", lent.readouts.len());
    Some((lent, planned))
}

#[test]
#[ignore = "GPU profile only: scripts/gpu-profile.ps1"]
fn a_solo_read_on_the_loan_keeps_the_chunk_s_expert_cache_and_the_tokens_and_logits_of_the_scratch_planned_at_load() {
    let path = ignis_core::flash_next::qwen4_dir().join(QWEN4_35B_A3B_ARTIFACT_FILE_NAME);
    if !path.exists() && gpu_profile::skip_or_fail(&format!("no Qwen4-35B-A3B artifact at {}", path.display())) {
        return;
    }
    let reader = Reader::open(&path).expect("open the Qwen4-35B-A3B artifact");
    let eos = FrontendSet::from_reader(&reader).expect("frontend").eos_token_id().expect("an eos token");
    let vocab = u32::try_from(FlashNextGeometry::of(&reader).expect("the geometry").vocab).expect("a vocabulary of u32 ids");
    drop(reader);
    // Each read in spans wider than the chunk past its first 2,048 tokens: 8,192 and the rest, then the rest;
    // then the decision's.
    let prompts = [prompt(12_000, 1), prompt(9_000, 2)];

    let Some((Ran { plan, loan, .. }, Ran { plan: before, .. })) =
        same_on_the_loan(&path, eos, SOLO, &prompts, &[prompt(10_000, 3)], vocab)
    else {
        return;
    };
    eprintln!("loan: {loan}");
    eprintln!("plan: {plan}");
    assert_eq!(field(&plan, "kv_pool_policy"), "offloaded", "{plan}");
    assert_eq!((bytes(&loan, "prefill_chunk"), bytes(&loan, "solo_width")), (u64::from(CHUNK), u64::from(SOLO)), "{loan}");
    let lent_bytes = bytes(&loan, "lent_bytes");
    assert!(lent_bytes > 256 << 20, "8,192 adds hundreds of MB over 2,048: {loan}");
    assert_eq!((bytes(&loan, "from_lru_bytes"), bytes(&loan, "from_kv_pages_bytes")), (lent_bytes, 0), "{loan}");
    // The expert cache and the ring (which the plan's settle trades between
    // them as the fixed part moves) hold what the solo width adds over the
    // chunk, which main's plan reserved beside them, but for the block's 256
    // bytes.
    let cache_and_ring = |plan: &serde_json::Value| bytes(plan, "expert_cache_bytes") + bytes(plan, "prefill_staging_bytes");
    let gained = cache_and_ring(&plan) - cache_and_ring(&before);
    assert!(gained <= lent_bytes && lent_bytes - gained < 256, "the cache and the ring gained {gained} for a {lent_bytes}-byte loan");

    // At the chunk's own solo width: the same cache and ring but for the
    // residency tables of the wider width (64 bytes a token) and the 256
    // bytes the narrow buffers round to, and the same fixed part, within the
    // few experts those bytes move.
    let Some(Ran { plan: narrow, loan: none, .. }) = run(&path, eos, shape(SoloWidth::Tokens(CHUNK)), "", &[], &[], vocab) else {
        return;
    };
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

    // GitHub #935, #946: `auto` here is the widest proven width whose plan
    // keeps the loan, on the loan, the cache and the ring the chunk's but for
    // its tables; a prompt read under it alone starts at the chunk and widens
    // from the 2,048-token grid, each span within the wait bound.
    let Some(Ran { plan: auto, loan: widened, spans, .. }) = run(&path, eos, shape(SoloWidth::Auto), "", &[prompt(40_000, 4)], &[], vocab)
    else {
        return;
    };
    let spans = &spans[0];
    assert_eq!(field(&widened, "solo_loan"), "on", "`auto` widens on the loan: {widened}");
    let kept = u32::try_from(bytes(&widened, "solo_width")).expect("a width");
    assert_eq!(bytes(&widened, "prefill_chunk"), u64::from(CHUNK), "{widened}");
    assert!(ignis_core::compute::QWEN4_PROVEN_SOLO_WIDTHS.contains(&kept), "`auto` keeps a proven width: {widened}");
    let (tables, at_auto) = (64 * u64::from(kept - CHUNK), cache_and_ring(&auto));
    assert!(
        at_chunk >= at_auto + tables && at_chunk - at_auto - tables < 256,
        "the cache and the ring of `auto` ({at_auto}) are those at {CHUNK} ({at_chunk}) less {tables} bytes of tables"
    );
    eprintln!("`auto` kept {kept}; a 40,000-token prompt alone read in spans (start, tokens): {spans:?}");
    assert_eq!(spans.first(), Some(&(0, CHUNK)), "the read's first span is the chunk");
    assert!(spans.iter().any(|&(_, tokens)| tokens > CHUNK), "the read widens: {spans:?}");
    for &(start, tokens) in spans {
        assert!(tokens <= kept, "no span past the width kept: {spans:?}");
        assert!(tokens <= CHUNK || (start >= CHUNK && start % CHUNK == 0), "a wide span starts on the grid: {spans:?}");
    }

    // GitHub #952: at the 16 GB class's width, a prompt and a decision past it.
    let Some((Ran { loan: wide, .. }, _)) =
        same_on_the_loan(&path, eos, WIDEST, &[prompt(17_500, 5)], &[prompt(17_000, 6)], vocab)
    else {
        return;
    };
    eprintln!("loan at {WIDEST}: {wide}");
}
