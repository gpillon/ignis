//! GitHub #1032: how far a Qwen4-35B-A3B prompt read in one chunk is from the
//! same prompt cut where a decision cut it until then -- at the page floor of
//! its generation opener, where it left or claimed a kept prefix. The cuts a
//! question's prompt takes since (`ignis_core::question_cuts`) stand on what
//! is held here.
//!
//! One text prompt a tail width: the prompt is a whole number of 64-token
//! pages and `tail` tokens. It is prefilled whole, whole again (the control of
//! nondeterminism), cut at the page floor, and from a claimed prefix published
//! there. Held: whole twice is the same bits, a claimed prefix is the cut's
//! bits (what is kept is the state itself), and a tail of
//! `ignis::gdn_prefill::kMinTokens` rows (64, read from the leaf) or more is
//! the whole read's bits.
//! A shorter tail runs the gated delta net's recurrent kernel where the whole
//! read runs the prompt's, and one of 1 to 8 rows the matrices' GEMV on BF16
//! activations as well: other bits, printed with their size and never held.
//!
//! Prints, for the last row at each layer's attention input, the difference's
//! norm over the whole read's row norm, beside the same measure against another
//! prompt's last row (the control: a cosine of raw states reads near 1 between
//! unrelated ones), and the last logits' largest move.
//!
//! `IGNIS_TEST_QWEN4_EXPERTS=nvfp4` runs the file with NVFP4 experts, unset the
//! trellis one. Machine-local, explicit GPU profile (ADR 0006), and the
//! `residual-tap` feature:
//! `cargo test -p ignis-core --features cuda,residual-tap --test qwen4_resumed_prompt_gpu -- --ignored --nocapture`.

#![cfg(all(feature = "cuda", feature = "residual-tap"))]

use ignis_artifact::flash_next::FlashNextGeometry;
use ignis_artifact::{FrontendSet, Reader};
use ignis_core::flash_next::{qwen4_test_artifact, qwen4_test_options, DeferredRows, EngineOptions, FlashNextEngine};
use ignis_core::gpu_profile;
use ignis_core::kv_format::KvFormat;
use ignis_core::prefill_attention::PrefillDenseActivations;
use ignis_core::residual_tap::with_attention_input_tap;

const PAGE: usize = 64;
const CHUNK: usize = 2048;
const HIDDEN: usize = 2048;

struct Read {
    logits: Vec<f32>,
    /// `[layers][HIDDEN]`: the last row's attention input of each layer.
    last: Vec<f32>,
}

fn last_row(rows: &[u16], layers: usize) -> Vec<f32> {
    let width = layers * HIDDEN;
    rows[rows.len() - width..].iter().map(|&b| f32::from_bits(u32::from(b) << 16)).collect()
}

/// `tokens` in spans of `widths`, from position 0 or, with `claim`, from a
/// prefix of the first span published by one sequence and claimed by another.
fn read(engine: &FlashNextEngine, tokens: &[u32], widths: &[usize], claim: bool, layers: &[usize]) -> Read {
    assert_eq!(widths.iter().sum::<usize>(), tokens.len());
    let run = || -> Result<Vec<f32>, String> {
        let (mut seq, mut context) = engine.sequence()?;
        let mut first = 0;
        let mut logits = Vec::new();
        let mut publisher = None;
        let mut prefix = None;
        for (n, &width) in widths.iter().enumerate() {
            if claim && n == 1 {
                let kept = seq.publish_prefix(first as u32, 0).map_err(|e| format!("publish: {e:?}"))?;
                let claimant = engine.claimant(&kept)?;
                publisher = Some(std::mem::replace(&mut seq, claimant));
                prefix = Some(kept);
            }
            logits = engine.span_at(&mut seq, &mut context, &tokens[first..first + width], DeferredRows::default())?;
            first += width;
        }
        drop(seq);
        drop(publisher);
        drop(prefix);
        Ok(logits)
    };
    let (logits, rows, _) = with_attention_input_tap(0, tokens.len(), HIDDEN, layers, run).expect("the tap");
    Read { logits: logits.expect("the read"), last: last_row(&rows, layers.len()) }
}

fn moved(a: &Read, b: &Read) -> Vec<f64> {
    a.last
        .chunks_exact(HIDDEN)
        .zip(b.last.chunks_exact(HIDDEN))
        .map(|(a, b)| {
            let norm = a.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>().sqrt();
            let gap = a.iter().zip(b).map(|(&a, &b)| f64::from(a - b).powi(2)).sum::<f64>().sqrt();
            gap / norm
        })
        .collect()
}

fn same(a: &Read, b: &Read) -> bool {
    a.logits.iter().zip(&b.logits).all(|(a, b)| a.to_bits() == b.to_bits())
        && a.last.iter().zip(&b.last).all(|(a, b)| a.to_bits() == b.to_bits())
}

fn largest(a: &Read, b: &Read) -> f32 {
    a.logits.iter().zip(&b.logits).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
}

#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifact"]
fn a_prompt_cut_at_a_page_reads_as_the_whole_when_its_tail_is_a_page_or_more() {
    let path = qwen4_test_artifact();
    if !path.exists() {
        gpu_profile::skip_or_fail(&format!("no Qwen4-35B-A3B artifact at {}", path.display()));
        return;
    }
    let frontend = FrontendSet::from_reader(&Reader::open(&path).expect("open the artifact")).expect("frontend");
    let text = |first: usize, len: usize| -> Vec<u32> {
        let mut ids = Vec::new();
        for line in first.. {
            let line = format!("{{\"id\": {line}, \"berth\": {}, \"cargo\": \"{} crates\", \"late\": {}}}\n", line * 7 % 31, line * 13 % 97, line % 3 == 0);
            ids.extend(frontend.tokenizer().encode(&line).expect("tokenize"));
            if ids.len() >= len {
                break;
            }
        }
        ids.truncate(len);
        ids
    };
    let mut failures = Vec::new();
    let activations = PrefillDenseActivations::Fp8;
    let options = qwen4_test_options(EngineOptions {
        prefill_chunk_tokens: CHUNK as u32,
        max_context_tokens: 8192,
        kv_format: KvFormat::HqE8_2b,
        decode_lanes: 2,
        capture_graphs: false,
        retained_device_slots: 1,
        prefill_dense_activations: activations,
        ..EngineOptions::default()
    });
    let engine = match FlashNextEngine::load_artifact(&path, options) {
        Ok(engine) => engine,
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("load Qwen4-35B-A3B on {activations:?}: {e}"));
            return;
        }
    };
    engine.prefill_graphs(Some(false)).expect("the switch");
    let layers: Vec<usize> = (0..FlashNextGeometry::qwen4_35b_a3b().layers as usize).collect();
    for pages in [4usize, 24] {
        for tail in [1usize, 5, 8, 9, 20, 50, 63, 64, 65, 72, 100, 127] {
            let len = pages * PAGE + tail;
            let what = format!("{activations:?}, {} + {tail} tokens", pages * PAGE);
            let tokens = text(100, len);
            let whole = read(&engine, &tokens, &[len], false, &layers);
            let again = read(&engine, &tokens, &[len], false, &layers);
            let cut = read(&engine, &tokens, &[len - tail, tail], false, &layers);
            let claimed = read(&engine, &tokens, &[len - tail, tail], true, &layers);
            let other = read(&engine, &text(5_000, len), &[len], false, &layers);
            let (gap, control) = (moved(&whole, &cut), moved(&whole, &other));
            let at = |v: &[f64]| {
                v[..6].iter().chain(v[6..].iter().step_by(6)).chain(v.last()).map(|g| format!("{g:.5}")).collect::<Vec<_>>().join(" ")
            };
            println!(
                "{what}: whole twice {}, cut {} (logits move {:.3}), claimed {} the cut; by layer {} | another prompt {}",
                if same(&whole, &again) { "same" } else { "OTHER BITS" },
                if same(&whole, &cut) { "same" } else { "OTHER BITS" },
                largest(&whole, &cut),
                if same(&cut, &claimed) { "same as" } else { "OTHER BITS THAN" },
                at(&gap),
                at(&control),
            );
            if !same(&whole, &again) {
                failures.push(format!("{what}: the whole read twice gives other bits"));
            }
            if !same(&cut, &claimed) {
                failures.push(format!("{what}: a claimed prefix reads otherwise than the cut that made it"));
            }
            if tail >= ignis_core::gdn_layer::prompt_route_tokens() as usize && !same(&whole, &cut) {
                failures.push(format!("{what}: a tail on the prompt's routes moves the bits"));
            }
        }
    }
    // The cuts a server makes of a prompt past one chunk: 2,048 tokens a
    // chunk, with the system block's page or the opener's cut out of it.
    for (len, widths) in [
        (2185, vec![64, 2048, 73]),
        (2185, vec![1984, 201]),
        (4300, vec![64, 2048, 2048, 140]),
        (7095, vec![64, 2048, 2048, 2048, 768, 119]),
        (7095, vec![2048, 2048, 2048, 832, 119]),
    ] {
        let tokens = text(100, len);
        let mut served = vec![CHUNK; len / CHUNK];
        served.push(len % CHUNK);
        let whole = read(&engine, &tokens, &served, false, &layers);
        let cut = read(&engine, &tokens, &widths, false, &layers);
        println!(
            "{len} tokens, {widths:?} for {served:?}: {} (logits move {:.3})",
            if same(&whole, &cut) { "same" } else { "OTHER BITS" },
            largest(&whole, &cut),
        );
        if !same(&whole, &cut) {
            failures.push(format!("{len} tokens: {widths:?} reads otherwise than {served:?}"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
