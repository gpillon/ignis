//! GitHub #942 (spec #937): Qwen4-35B-A3B's dense prompt products INT8 by
//! INT8 on a real load. A load whose prompt runs INT8
//! (`--model-prefill-dense-format int8`) converts the five dense matrices of
//! #880 (each GDN layer's qkv, z and out projections, each attention layer's
//! q and o), every layer's shared expert and (#943) its two hyper-connection
//! mixes to INT8 once, and holds what its plan laid out, the copies on the
//! plan's `trellis_dense` line: 1,724,989,440 bytes, the five's codes
//! 1,258,291,200 and fp32 row scales 2,129,920, the shared experts'
//! 125,829,120 and 491,520, the 80 mixes' 338,247,680 (every copy a multiple
//! of 256 bytes already). A prompt of two chunks and a last one of
//! 320 tokens, prefilled on INT8 activations, ends on finite last logits. So
//! does a load with the dense matrices in six bits (`--model-dense-six-bit`,
//! what `--speed-options on` loads), whose copies are made from the six-bit
//! form's rounded codes staged back as E4M3. A load of BF16 activations holds
//! no copy.
//!
//! Machine-local: the directory `IGNIS_QWEN4_DIR` names (`make`: the owner's).
//! The real artifact is on the owner's machine only, so CI cannot have it.
//! Explicit GPU profile (ADR 0006): outside `IGNIS_GPU_PROFILE=1` a missing
//! artifact or GPU is a skip, under it a failure.

#![cfg(feature = "cuda")]

use ignis_core::flash_next::{artifact_in, qwen4_dir, DeferredRows, EngineOptions, FlashNextEngine};
use ignis_core::gpu_profile;
use ignis_core::kv_format::KvFormat;
use ignis_core::prefill_attention::PrefillDenseActivations;

/// The served chunk.
const CHUNK: usize = 2048;
/// The INT8 copies' bytes, from the model's shapes (the notes of #942).
const INT8_COPIES: u64 = 1_724_989_440;

fn load(activations: PrefillDenseActivations, dense_six_bit: bool) -> Option<FlashNextEngine> {
    let options = EngineOptions {
        prefill_chunk_tokens: CHUNK as u32,
        max_context_tokens: 8 * 1024,
        kv_format: KvFormat::HqE8_2b,
        decode_lanes: 1,
        capture_graphs: false,
        prefill_dense_activations: activations,
        dense_six_bit,
        ..EngineOptions::default()
    };
    match FlashNextEngine::load_artifact(&artifact_in(&qwen4_dir()), options) {
        Ok(engine) => Some(engine),
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("load Qwen4-35B-A3B, {activations:?} activations, six-bit {dense_six_bit}: {e}"));
            None
        }
    }
}

#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifact"]
fn an_int8_prompt_load_holds_its_planned_copies_and_reads_a_prompt() {
    if !artifact_in(&qwen4_dir()).exists() {
        gpu_profile::skip_or_fail(&format!("no Qwen4-35B-A3B artifact in {}", qwen4_dir().display()));
        return;
    }
    for six_bit in [false, true] {
        let Some(engine) = load(PrefillDenseActivations::Int8, six_bit) else { return };
        let planned = engine.planned();
        assert_eq!(planned, engine.reserved(), "six-bit {six_bit}: the INT8 load holds what its plan laid out");
        assert_eq!(planned.trellis_dense_bytes, INT8_COPIES, "six-bit {six_bit}: the INT8 copies on the plan's line");
        let tokens: Vec<u32> = (0..(2 * CHUNK + 320) as u32).map(|i| 1000 + (i * 7919 + 3 * 104_729) % 60_000).collect();
        let (mut seq, mut context) = engine.sequence().expect("a sequence");
        let mut logits = Vec::new();
        for span in tokens.chunks(CHUNK) {
            logits = engine.span_at(&mut seq, &mut context, span, DeferredRows::default()).expect("a prompt chunk on INT8 activations");
        }
        assert!(!logits.is_empty() && logits.iter().all(|v| v.is_finite()), "six-bit {six_bit}: finite last logits");
        let top = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i);
        println!("INT8 prompt, six-bit {six_bit}: {} last logits, top token {top:?}", logits.len());
    }
    let Some(engine) = load(PrefillDenseActivations::Bf16, false) else { return };
    assert_eq!(engine.planned(), engine.reserved(), "the BF16 load holds what its plan laid out");
    assert_eq!(engine.planned().trellis_dense_bytes, 0, "a load of BF16 activations holds no INT8 copy");
}
