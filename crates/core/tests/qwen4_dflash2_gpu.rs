//! Qwen4-35B-A3B's DFlash2 drafter on the card (GitHub #813), on the real
//! artifacts: the trellis main container and the drafter's container beside
//! it (`tools/27b-nvfp4-converter/convert.py drafter`, then
//! `ignis-artifact-pack --family dflash2`), or, under
//! `IGNIS_TEST_QWEN4_EXPERTS=nvfp4` (GitHub #847), the file whose routed
//! experts are NVFP4, its drafter a part of the file (GitHub #851).
//!
//! - The drafter loads beside its model and takes on the device the bytes
//!   its load says.
//! - The attention-input tap fills every position of the five layers the
//!   drafter reads, and only reads: the picks of a tapped span are those of
//!   the same span untapped, and a span of the first chunk alone gives its
//!   first chunk's rows bit for bit.
//!
//! CI cannot have the artifacts (26.6 GB and 0.22 GB). Machine-local, explicit
//! GPU profile (ADR 0006), the non-default `residual-tap` feature:
//! `cargo test -p ignis-core --features cuda,residual-tap --test qwen4_dflash2_gpu -- --ignored`.
//! The directory is the one `IGNIS_QWEN4_DIR` names, and the NVFP4 file's the
//! one `IGNIS_QWEN4_NVFP4_DIR` names.

#![cfg(all(feature = "cuda", feature = "residual-tap"))]

use ignis_artifact::flash_next::{dflash2, FlashNextGeometry};
use ignis_artifact::Reader;
use ignis_core::flash_next::{qwen4_test_artifact, qwen4_test_options, EngineOptions, FlashNextEngine};
use ignis_core::flash_next_dflash2::Dflash2Drafter;
use ignis_core::gpu_profile;

const CHUNK: usize = 256;

/// A deterministic prompt of ordinary token ids (the low vocab is text).
fn prompt(len: usize) -> Vec<u32> {
    (0..len as u32).map(|i| 1000 + (i * 7919) % 60_000).collect()
}

#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifacts"]
fn the_drafter_loads_beside_its_model_and_takes_the_bytes_it_says() {
    let main_path = qwen4_test_artifact();
    let main = Reader::open(&main_path).expect("the main container");
    if !dflash2::companion_path(&main_path, &main).unwrap().exists() {
        gpu_profile::skip_or_fail("no DFlash2 drafter beside the Qwen4-35B-A3B artifact");
        return;
    }
    let target = FlashNextGeometry::of(&main).unwrap();
    let drafter = Dflash2Drafter::load(&main_path, &main, &target).expect("the drafter loads");
    let opened = drafter.opened();
    assert_eq!(opened.companion.tapped_layers(&opened.geometry), [20, 24, 28, 32, 36]);
    assert_eq!(opened.plan.handles.len(), 66);
    assert!((222_431_880..222_431_880 + 66 * 256).contains(&drafter.device_bytes()), "{}", drafter.device_bytes());
    let projection = drafter.view("dflash2/feature_projection").unwrap();
    assert_eq!(projection.bytes, 2048 * 10_240 / 2 + 2048 * 10_240 / 16 + 4);
}

#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifacts"]
fn the_attention_input_tap_fills_the_drafters_layers_and_only_reads() {
    let path = qwen4_test_artifact();
    if !path.exists() {
        gpu_profile::skip_or_fail(&format!("no Qwen4-35B-A3B artifact at {}", path.display()));
        return;
    }
    let options = qwen4_test_options(EngineOptions {
        prefill_chunk_tokens: CHUNK as u32,
        max_context_tokens: 2048,
        decode_lanes: 1,
        capture_graphs: false,
        ..EngineOptions::default()
    });
    let mut engine = match FlashNextEngine::load_artifact(&path, options) {
        Ok(engine) => engine,
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("load the Qwen4-35B-A3B engine: {e}"));
            return;
        }
    };
    let layers = [20, 24, 28, 32, 36];
    let tokens = prompt(3 * CHUNK - 40);
    let span = engine.tapped_attention_inputs(&tokens, &layers).expect("tapped span");
    let width = span.width;
    assert_eq!(width, 5 * 2048);
    assert_eq!(span.rows.len(), tokens.len() * width);
    for (p, row) in span.rows.chunks_exact(width).enumerate() {
        for (slot, layer) in row.chunks_exact(2048).enumerate() {
            let finite = layer.iter().all(|&b| f32::from_bits(u32::from(b) << 16).is_finite());
            assert!(finite && layer.iter().any(|&b| b & 0x7fff != 0), "position {p}, layer {} is not written", layers[slot]);
        }
        let (first, last) = (&row[..2048], &row[4 * 2048..]);
        assert!(first != last, "position {p}: two layers gave the same row");
    }

    let first = engine.tapped_attention_inputs(&tokens[..CHUNK], &layers).expect("one-chunk span");
    assert!(first.rows == span.rows[..CHUNK * width], "the first chunk's rows moved");
    let one = engine.tapped_attention_inputs(&tokens, &[28]).expect("one layer");
    let third: Vec<u16> = span.rows.chunks_exact(width).flat_map(|row| row[2 * 2048..3 * 2048].iter().copied()).collect();
    assert!(one.rows == third, "a layer armed alone is not its slot of the five");

    let mut untapped = Vec::new();
    let vocab = engine.vocab();
    engine
        .span_logits(&tokens, &mut |_, rows| {
            for row in rows.chunks_exact(vocab) {
                let best = (0..vocab).max_by(|&a, &b| {
                    let (x, y) = (f32::from_bits(u32::from(row[a]) << 16), f32::from_bits(u32::from(row[b]) << 16));
                    x.total_cmp(&y).then(b.cmp(&a))
                });
                untapped.push(best.unwrap() as u32);
            }
            Ok(())
        })
        .expect("untapped span");
    assert_eq!(untapped, span.argmax, "the tap changed a pick");
    let err = engine.tapped_attention_inputs(&tokens, &[40]).err().expect("no layer 40");
    assert!(err.contains("layer 40"), "{err}");
}
