//! Lending at the leaf seam (`vram.expert_lend`): a Flash-Next leaf asked to
//! lend lends its prefill staging ring to the expert cache at the first
//! decode round after a prefill, and hands it back before the next prefill
//! span and before an image encode, as the lending counters its source reads
//! count them. The hooks fire where the schedule says on a real load, and
//! the device takes every call they make. Past the schedule, through the
//! leaf's test-only seams, the device itself refuses what the schedule never
//! lets a step do while lent: a prefill step with no hand-back before it,
//! and the ring taken as an encode takes it; neither refusal lends or hands
//! back anything.
//!
//! One vision load (the `host` residency, the RTX 5090 profile's), lending at
//! the config's defaults (the first round, 64 MiB extents); two sequences;
//! one image of 16 x 16 merged tokens of synthetic patches.
//!
//! ```text
//! cargo test -p ignis-runtime --features cuda --test flash_next_lend_gpu -- --ignored --nocapture
//! ```
//!
//! Machine-local: `F:/ai/models/Qwen3.8-Flash-Next-ignis/` with its vision
//! companion (or `IGNIS_FLASH_NEXT_DIR`). Explicit GPU profile (ADR 0006):
//! outside `IGNIS_GPU_PROFILE=1` a missing artifact or GPU is a skip, under it
//! a failure. Needs ~40 GB of free RAM: the pinned expert pool, the tower and
//! the embedding pool.

#![cfg(feature = "cuda")]

use std::path::PathBuf;

use ignis_artifact::packer::ARTIFACT_FILE_NAME;
use ignis_artifact::vision::PATCH_FEATURES;
use ignis_core::flash_next::EngineOptions;
use ignis_core::gpu_profile;
use ignis_core::residency::{ExpertLend, LendingCounters};
use ignis_core::vision::{Grid, MediaItem, TokenSpan};
use ignis_core::{DecodeParams, Vision, VisionResidency};
use ignis_runtime::{DecodeLane, FlashNextLeaf, FlashNextModel, FlashNextSequence, StepLeaf};

const MODEL_DIR: &str = "F:/ai/models/Qwen3.8-Flash-Next-ignis";
const MAX_CONTEXT: u32 = 4096;
const PROMPT: usize = 300;
/// The image's merged grid side: 256 tokens.
const SIDE: u32 = 16;

/// Deterministic ordinary token ids (the low vocabulary is text).
fn text(len: usize, salt: u32) -> Vec<u32> {
    (0..len as u32).map(|i| 1000 + (i * 7919 + salt * 104_729) % 60_000).collect()
}

/// An image of synthetic patches in the tower's value range.
fn image() -> MediaItem {
    let grid = Grid { t: 1, h: 2 * SIDE, w: 2 * SIDE };
    let values = grid.raw_patches() as usize * PATCH_FEATURES;
    let patches = (0..values as u32)
        .map(|i| {
            let unit = (i.wrapping_mul(2_654_435_761) >> 8) as f32 / (1u32 << 24) as f32;
            ((unit * 2.0 - 1.0).to_bits() >> 16) as u16
        })
        .collect();
    MediaItem { grid, token_span: TokenSpan { begin: 0, count: (SIDE * SIDE) as usize }, patches, content_digest: [0x4C; 32] }
}

fn prefill(leaf: &FlashNextLeaf, model: &FlashNextModel, seq: &mut FlashNextSequence, salt: u32) {
    let prompt = text(PROMPT, salt);
    leaf.prefill(model, seq, &prompt, 0, 0, None, false, false, DecodeParams::default(), &[], None, None, None).expect("prefill");
}

fn round(leaf: &FlashNextLeaf, model: &FlashNextModel, seq: &mut FlashNextSequence) {
    let lane = DecodeLane {
        params: DecodeParams::default(),
        remaining_tokens: 64,
        stop_ids: &[],
        permitted: &[],
        reasoning_close: None,
        checked: false,
    };
    leaf.decode(model, &mut [seq], std::slice::from_ref(&lane)).unwrap_or_else(|code| panic!("decode round: leaf code {code}"));
}

#[test]
#[ignore = "GPU profile only: the real Flash-Next artifact"]
fn the_leaf_lends_at_a_round_and_hands_back_before_a_prefill_and_an_encode() {
    let dir = std::env::var_os("IGNIS_FLASH_NEXT_DIR").map_or_else(|| PathBuf::from(MODEL_DIR), PathBuf::from);
    let path = dir.join(ARTIFACT_FILE_NAME);
    if !path.exists() {
        gpu_profile::skip_or_fail(&format!("no Flash-Next artifact at {}", path.display()));
        return;
    }
    let options = EngineOptions {
        max_context_tokens: MAX_CONTEXT,
        vision: Some(Vision::new(MAX_CONTEXT).expect("an envelope").with_residency(VisionResidency::Host)),
        lend: Some(ExpertLend { after_rounds: 0, extent_bytes: 64 << 20 }),
        ..EngineOptions::default()
    };
    let leaf = match FlashNextLeaf::open(&path, options) {
        Ok(leaf) => leaf,
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("open the Flash-Next leaf with vision: {e}"));
            return;
        }
    };
    let source = leaf.counter_source();
    let lending = || source.read().lending;
    let model = leaf.load_model().expect("load the model");
    assert_eq!(lending(), LendingCounters::default(), "nothing lent at load");

    // Nothing is lent before the first round: the prefill hands nothing back.
    let mut first = leaf.allocate_sequence(&model, MAX_CONTEXT).expect("a free lane");
    prefill(&leaf, &model, &mut first, 1);
    assert_eq!(lending(), LendingCounters::default(), "a prefill with nothing lent");

    // The first round lends the ring; the next one finds it lent.
    round(&leaf, &model, &mut first);
    let lent = lending();
    assert_eq!((lent.lends, lent.hand_backs), (1, 0), "{lent:?}");
    assert!(lent.lent_bytes > 0, "{lent:?}");
    round(&leaf, &model, &mut first);
    assert_eq!(lending(), lent, "lent already: the second round lends nothing");

    // The device refuses a prefill step and the ring's take while lent.
    let mut refused = leaf.allocate_sequence(&model, MAX_CONTEXT).expect("a lane for the refused prefill");
    let err = leaf
        .prefill_without_hand_back_test_only(&model, &mut refused, &text(PROMPT, 3))
        .expect_err("a prefill step while the ring is lent");
    assert!(err.contains("while the staging ring is lent would stage over lent slots"), "{err}");
    leaf.release_sequence(&model, refused);
    let err = leaf.take_ring_without_hand_back_test_only(&model).expect_err("the ring taken while lent");
    assert!(err.contains("the staging ring is lent to the class pools"), "{err}");
    assert_eq!(lending(), lent, "a refusal lends and hands back nothing");

    // Another lane's prefill span hands the ring back before it stages.
    let mut second = leaf.allocate_sequence(&model, MAX_CONTEXT).expect("a second lane");
    prefill(&leaf, &model, &mut second, 2);
    let back = lending();
    assert_eq!((back.lends, back.hand_backs, back.lent_bytes), (1, 1, 0), "{back:?}");

    // Lent again at the next round, and handed back before an image encode.
    round(&leaf, &model, &mut first);
    assert_eq!((lending().lends, lending().hand_backs), (2, 1));
    let media = leaf.encode_media(&model, &image()).expect("encode the image");
    let encoded = lending();
    assert_eq!((encoded.lends, encoded.hand_backs, encoded.lent_bytes), (2, 2, 0), "{encoded:?}");
    println!("lending after two lends and two hand-backs: {encoded:?}");

    // The encode left the ring as it found it: the lanes go on, and lend again.
    round(&leaf, &model, &mut second);
    assert_eq!(lending().lends, 3);
    drop(media);
    leaf.release_sequence(&model, first);
    leaf.release_sequence(&model, second);
    leaf.release_model(model);
}
