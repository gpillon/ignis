//! The review of #866 (#880) and #891: a Qwen4-35B-A3B prompt's bits do not
//! depend on where its chunks are cut: one prompt prefilled under other cuts
//! -- a prefix reused from the cache, a chunk cut narrower while a lane
//! decodes -- ends on the same last logits and the same sequence state, bit
//! for bit, with its prompt chunks on FP8 activations
//! (`--model-prefill-dense-activations fp8`) as without, on INT8 activations
//! (GitHub #942, `--model-prefill-dense-format int8`), and on the served
//! `hq-e8-2b` KV as on BF16 KV.
//!
//! The control is the BF16 load on BF16 KV: each cut is held to the served
//! 2,048-token one under every load; a held cut must hold the control's bits,
//! and then the FP8 activations' and the hq-e8-2b KV's. On hq-e8-2b a row reads
//! each key as the decode row at its position does (#891: qsa_sparse.h's
//! PromptRows), its own key as it computed it, the sinks and the 512 keys
//! before it as the residual window keeps them, every older one as the codec
//! stores it, whichever chunk computed them; until #891 a chunk read its own
//! rows' keys as it computed them and an earlier chunk's as the cache held
//! them, so every cut moved the bits on hq-e8-2b, whatever the activations.
//! And on every KV a chunk of 9 to 127 rows split each row's list over
//! several CTAs and merged them, other bits than a wider chunk's one split
//! (#891: a 64-token last chunk moved the control's bits).
//!
//! The cuts are whole 64-token GDN chunks of more than the GEMV's 8 rows,
//! every row on the same side of the attention's dense threshold as in the
//! served cut; at least one must hold the control's bits, or the comparison
//! has no power. A cut off the GDN's 64-token grid is printed only: the
//! recurrence's chunks move there with BF16 activations too, and a chunk of
//! 8 tokens or fewer, which keeps BF16 activations (the GEMV's rows, another
//! route under BF16 activations as well), puts a cut off that grid. So does
//! a chunk of 1,024 rows and 1 to 8 more (GitHub #944), whose
//! hyper-connection mixes run its last 1,024-row wave on those rows alone, on
//! the call's 8-bit products as its first wave (#943): printed only too.
//!
//! GitHub #960: on FP8 activations the products read the codes their
//! activations' producers wrote (the GDN's gated norm, the attention's gate):
//! a load that keeps the passes of before (`IGNIS_PREFILL_PRODUCER_CODES=0`),
//! one whose GDN layers' mixes write x's codes too (`gdn`) and one whose every
//! mix does (`all`) end the served cut on the same last logits and state, bit
//! for bit, on BF16 and on `hq-e8-2b` KV.
//!
//! GitHub #933: each load runs ignis's own GDN prefill, Qwen4-35B-A3B's route
//! by default (the vendored kernels when `IGNIS_GDN_PREFILL=vendored` names
//! them), whose 32-token chunks the cuts on the 64-token grid keep whole; and
//! on the first load the served cut prefilled with its chunks captured as
//! graphs is the eager cut's bits, no graph failing: that route under a prompt
//! chunk's capture.
//!
//! GitHub #945: `IGNIS_TEST_QWEN4_CUTS_TOKENS` sets the prompt's length, 6,464
//! (three chunks and 320 tokens) unset; a longer one adds served chunks before
//! every cut, so 65,856 (64K and 320) holds a reused prefix of 60,800 tokens
//! and every other cut there against the control. It must be 6,464 and a
//! whole number of 2,048-token chunks; the load's context follows it.
//!
//! Machine-local: the directory `IGNIS_QWEN4_DIR` names (`make`: the owner's).
//! The real artifact is on the owner's machine only, so CI cannot have it,
//! and the option runs on a card of compute capability 12.0. Explicit GPU
//! profile (ADR 0006): outside `IGNIS_GPU_PROFILE=1` a missing artifact or GPU
//! is a skip, under it a failure.

#![cfg(feature = "cuda")]

use ignis_core::flash_next::{artifact_in, qwen4_dir, DeferredRows, EngineOptions, FlashNextEngine};
use ignis_core::gpu_profile;
use ignis_core::kv_format::KvFormat;
use ignis_core::prefill_attention::PrefillDenseActivations;
use ignis_core::GdnPrefill;

/// The served chunk (the `rtx5090` profile's Qwen4-35B-A3B `prefill_chunk`).
const CHUNK: usize = 2048;
/// Three chunks and a last one of 320 tokens: the cuts below, each after
/// [`extra_chunks`] served chunks.
const PROMPT: usize = 3 * CHUNK + 320;

/// GitHub #945: the served chunks `IGNIS_TEST_QWEN4_CUTS_TOKENS` adds before
/// every cut, 0 unset.
fn extra_chunks() -> usize {
    let Ok(raw) = std::env::var("IGNIS_TEST_QWEN4_CUTS_TOKENS") else { return 0 };
    let tokens: usize = raw.trim().parse().unwrap_or_else(|_| panic!("IGNIS_TEST_QWEN4_CUTS_TOKENS={raw}: not a token count"));
    assert!(
        tokens >= PROMPT && (tokens - PROMPT) % CHUNK == 0,
        "IGNIS_TEST_QWEN4_CUTS_TOKENS={tokens}: {PROMPT} and a whole number of {CHUNK}-token chunks"
    );
    (tokens - PROMPT) / CHUNK
}

fn prompt() -> Vec<u32> {
    let tokens = PROMPT + extra_chunks() * CHUNK;
    (0..tokens as u32).map(|i| 1000 + (i * 7919 + 3 * 104_729) % 60_000).collect()
}

/// The cuts: span widths summing to the prompt, and whether the cut is held.
fn cuts() -> Vec<(&'static str, Vec<usize>, bool)> {
    let extra = extra_chunks();
    let mut cuts = cuts_of_the_last(PROMPT);
    for (_, widths, _) in &mut cuts {
        widths.splice(0..0, std::iter::repeat_n(CHUNK, extra));
    }
    cuts
}

/// The cuts of the prompt's last `last` tokens, [`PROMPT`] of them.
fn cuts_of_the_last(last: usize) -> Vec<(&'static str, Vec<usize>, bool)> {
    let mut narrow = vec![256; (last - 320) / 256];
    narrow.push(320);
    vec![
        // The served cut, which every other is held to.
        ("served", vec![CHUNK, CHUNK, CHUNK, 320], true),
        // Every chunk under 512 rows, the last the served one: a chunk cut narrow while lanes decode.
        ("256-token spans", narrow, true),
        // A reused prefix of 1,408 tokens, then the served chunks from there, narrow ones among them.
        ("a reused prefix", vec![1024, 384, 640, 128, 1920, CHUNK, 320], true),
        // A last chunk of 64 rows: one split a row as a wider chunk's (#891).
        ("a 64-token last chunk", vec![CHUNK, CHUNK, CHUNK, 256, 64], true),
        // Off the GDN's 64-token grid: printed only.
        ("off the GDN grid", vec![1000, 1048, CHUNK, CHUNK, 320], false),
        // A last chunk of 5 tokens, under the GEMV's 8 rows, which keeps BF16 activations: a chunk that
        // narrow puts a cut off the GDN's grid. Printed only.
        ("a 5-token last chunk", vec![CHUNK, CHUNK, CHUNK, 315, 5], false),
        // A first chunk of 1,029 tokens, the mixes' last wave of 5 rows on the 8-bit products: off the GDN's
        // grid. Printed only.
        ("a 1,029-token chunk", vec![1029, 1019, CHUNK, CHUNK, 320], false),
    ]
}

/// The last logits and the sequence's state after `tokens` prefilled in spans of `widths`.
fn prefill(engine: &FlashNextEngine, tokens: &[u32], widths: &[usize], what: &str) -> (Vec<f32>, Vec<u8>) {
    assert_eq!(widths.iter().sum::<usize>(), tokens.len(), "{what}: the cut covers the prompt");
    let (mut seq, mut context) = engine.sequence().unwrap_or_else(|e| panic!("{what}: {e}"));
    let mut first = 0;
    let mut logits = Vec::new();
    for &width in widths {
        logits = engine
            .span_at(&mut seq, &mut context, &tokens[first..first + width], DeferredRows::default())
            .unwrap_or_else(|e| panic!("{what}: the span at {first}: {e}"));
        first += width;
    }
    let state = seq.snapshot().unwrap_or_else(|e| panic!("{what}: snapshot: {e:?}"));
    (logits, state)
}

/// The served cut's last logits and state.
type Served = (Vec<f32>, Vec<u8>);

/// A load of the artifact for these cuts, or None (a skip, or a failure under the profile).
fn load(activations: PrefillDenseActivations, kv_format: KvFormat, what: &str) -> Option<FlashNextEngine> {
    let options = EngineOptions {
        prefill_chunk_tokens: CHUNK as u32,
        // GitHub #945: the prompt's whole context, whatever its length.
        max_context_tokens: (PROMPT + extra_chunks() * CHUNK).div_ceil(1024).max(8) as u32 * 1024,
        kv_format,
        decode_lanes: 1,
        capture_graphs: false,
        prefill_dense_activations: activations,
        ..EngineOptions::default()
    };
    match FlashNextEngine::load_artifact(&artifact_in(&qwen4_dir()), options) {
        Ok(engine) => Some(engine),
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("load {what}: {e}"));
            None
        }
    }
}

/// For each cut, whether it ends on the served cut's last logits and state, under `activations`; and the
/// served cut's own.
fn held(activations: PrefillDenseActivations, kv_format: KvFormat, tokens: &[u32]) -> Option<(Vec<(bool, bool)>, Served)> {
    let what = format!("Qwen4-35B-A3B, {activations:?} activations, {kv_format:?} KV");
    let engine = load(activations, kv_format, &what)?;
    // #933: the load's GDN prefill route, ignis's own unless the switch names the vendored kernels.
    let route = if std::env::var("IGNIS_GDN_PREFILL").as_deref() == Ok("vendored") { GdnPrefill::Vendored } else { GdnPrefill::Ours };
    assert_eq!(engine.gdn_prefill(), route, "{what}: the GDN prefill route the load reports");
    // Eager chunks: a graphed chunk is the eager one's bits (#878's test), one route fewer here.
    engine.prefill_graphs(Some(false)).expect("the switch");
    let cuts = cuts();
    let (logits, state) = prefill(&engine, tokens, &cuts[0].1, &format!("{what}, {}", cuts[0].0));
    let again = prefill(&engine, tokens, &cuts[0].1, &format!("{what}, {} again", cuts[0].0));
    assert!(again == (logits.clone(), state.clone()), "{what}: the served cut twice gives other bits");
    if activations == PrefillDenseActivations::Bf16 && kv_format == KvFormat::Bf16 {
        // #933: the served cut with its chunks captured as graphs, the GDN prefill's route among them.
        engine.prefill_graphs(Some(true)).expect("the switch");
        let graphed = prefill(&engine, tokens, &cuts[0].1, &format!("{what}, {} graphed", cuts[0].0));
        let counters = engine.prefill_graphs(Some(false)).expect("the switch");
        assert!(counters.graphed > 0 && counters.failed == 0, "{what}: the graphed cut's chunks: {counters:?}");
        assert!(graphed == (logits.clone(), state.clone()), "{what}: the graphed served cut gives other bits");
    }
    let mut out = Vec::new();
    for (name, widths, _) in &cuts[1..] {
        let (l, s) = prefill(&engine, tokens, widths, &format!("{what}, {name}"));
        let differing = l.iter().zip(&logits).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let bytes = s.iter().zip(&state).filter(|(a, b)| a != b).count() + s.len().abs_diff(state.len());
        println!("{what}, {name} against the served cut: {differing} of {} last logits differ, {bytes} state bytes", l.len());
        out.push((differing == 0, bytes == 0));
    }
    Some((out, (logits, state)))
}

#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifact"]
fn a_prompts_bits_do_not_depend_on_its_cuts() {
    if !artifact_in(&qwen4_dir()).exists() {
        gpu_profile::skip_or_fail(&format!("no Qwen4-35B-A3B artifact in {}", qwen4_dir().display()));
        return;
    }
    let tokens = prompt();
    let Some((bf16, _)) = held(PrefillDenseActivations::Bf16, KvFormat::Bf16, &tokens) else { return };
    let mut loads = Vec::new();
    let mut fp8_served = Vec::new();
    for (activations, kv_format) in [
        (PrefillDenseActivations::Fp8, KvFormat::Bf16),
        (PrefillDenseActivations::Bf16, KvFormat::HqE8_2b),
        (PrefillDenseActivations::Fp8, KvFormat::HqE8_2b),
        // GitHub #942: the INT8 route, every card's below compute capability 12.
        (PrefillDenseActivations::Int8, KvFormat::Bf16),
        (PrefillDenseActivations::Int8, KvFormat::HqE8_2b),
    ] {
        let Some((load, served)) = held(activations, kv_format, &tokens) else { return };
        if activations == PrefillDenseActivations::Fp8 {
            fp8_served.push((kv_format, served));
        }
        loads.push((format!("{activations:?} activations, {kv_format:?} KV"), load));
    }
    // GitHub #960: the FP8 loads again with the passes of before, and with x's codes from the GDN mixes and
    // from every mix: the served cut's bits.
    for (kv_format, served) in &fp8_served {
        for codes in ["0", "gdn", "all"] {
            let what = format!("Qwen4-35B-A3B, FP8 activations, {kv_format:?} KV, IGNIS_PREFILL_PRODUCER_CODES={codes}");
            unsafe { std::env::set_var("IGNIS_PREFILL_PRODUCER_CODES", codes) };
            let engine = load(PrefillDenseActivations::Fp8, *kv_format, &what);
            unsafe { std::env::remove_var("IGNIS_PREFILL_PRODUCER_CODES") };
            let Some(engine) = engine else { return };
            engine.prefill_graphs(Some(false)).expect("the switch");
            let other = prefill(&engine, &tokens, &cuts()[0].1, &what);
            assert!(
                other == *served,
                "{what}: the served cut on other bits than the default load's ({} of {} last logits differ)",
                other.0.iter().zip(&served.0).filter(|(a, b)| a.to_bits() != b.to_bits()).count(),
                served.0.len()
            );
        }
    }
    let mut failures = Vec::new();
    let mut controlled = 0;
    for (i, (name, _, on_grid)) in cuts().iter().skip(1).enumerate() {
        if !on_grid {
            continue;
        }
        if bf16[i] != (true, true) {
            failures.push(format!("{name}: the BF16 load on BF16 KV moves the bits ({:?})", bf16[i]));
            continue;
        }
        controlled += 1;
        for (load, measured) in &loads {
            if measured[i] != (true, true) {
                failures.push(format!("{name}: the BF16 load on BF16 KV holds the bits, {load} moves them ({:?})", measured[i]));
            }
        }
    }
    assert!(controlled > 0, "no cut on the GDN grid holds the BF16 load's bits on BF16 KV: the comparison has no power: {bf16:?}");
    assert!(failures.is_empty(), "{failures:#?}");
}
