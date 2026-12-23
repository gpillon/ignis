//! GitHub #1023: the rule, the mapping, the median and the enlargement of the
//! study of Qwen4-35B-A3B's heads asked a `point` on an enlarged image
//! (`crate::qwen4_enlarged_point_support`, which the hand-run harness
//! `tests/qwen4_enlarged_point_gpu.rs` reads), held on the CPU.

use std::time::Duration;

use ignis_artifact::vision::ProcessorOptions;

use crate::qwen4_enlarged_point_support::{enlarge, floor, inside, median_ms, native_point, rgb_png, verdict, Kind, Tally};
use crate::support::media;

fn tally(kind: Kind, heads: usize, chain: usize) -> Tally {
    Tally { scenes: 240, kind, heads, chain }
}

#[test]
fn the_floors_are_the_studys_at_the_head_size() {
    assert_eq!((floor(Kind::Buttons, 240), floor(Kind::Rectangles, 240)), (230, 216));
}

#[test]
fn a_size_passes_on_both_floors_and_over_the_chain() {
    // #1011's trellis figures at 3,072 px, and #1018's NVFP4 ones at 4,096 px:
    // level with the chain on one set, over it on the two together.
    assert_eq!(verdict(&tally(Kind::Buttons, 231, 209), &tally(Kind::Rectangles, 239, 233)).word(), "PASS");
    assert_eq!(verdict(&tally(Kind::Buttons, 235, 210), &tally(Kind::Rectangles, 240, 240)).word(), "PASS");
    assert!(verdict(&tally(Kind::Buttons, 230, 229), &tally(Kind::Rectangles, 216, 216)).pass());
}

#[test]
fn a_size_misses_under_a_floor_or_level_with_the_chain() {
    // #1018's trellis file at 2,048 px: two buttons under the floor, over the chain.
    assert_eq!(verdict(&tally(Kind::Buttons, 228, 216), &tally(Kind::Rectangles, 237, 237)).word(), "MISS (floors)");
    // Level with the chain over the two sets is not beating it.
    assert_eq!(verdict(&tally(Kind::Buttons, 232, 232), &tally(Kind::Rectangles, 240, 240)).word(), "MISS (the chain)");
    // Under the chain on one set, over it on the two together.
    assert_eq!(verdict(&tally(Kind::Buttons, 240, 230), &tally(Kind::Rectangles, 230, 235)).word(), "MISS (the chain)");
    assert_eq!(
        verdict(&tally(Kind::Buttons, 200, 220), &tally(Kind::Rectangles, 210, 236)).word(),
        "MISS (floors and the chain)"
    );
}

#[test]
fn a_clear_miss_is_both_sets_twelve_scenes_under_their_floors() {
    assert!(verdict(&tally(Kind::Buttons, 218, 200), &tally(Kind::Rectangles, 204, 200)).clear_miss);
    assert!(!verdict(&tally(Kind::Buttons, 219, 200), &tally(Kind::Rectangles, 204, 200)).clear_miss);
    assert!(!verdict(&tally(Kind::Buttons, 218, 200), &tally(Kind::Rectangles, 205, 200)).clear_miss);
    // #1018's NVFP4 file at 1,536 px: thirteen buttons under, rectangles over.
    assert!(!verdict(&tally(Kind::Buttons, 217, 209), &tally(Kind::Rectangles, 240, 237)).clear_miss);
}

#[test]
fn the_heads_point_maps_back_by_the_scale() {
    assert_eq!(native_point((1280.0, 640.0), 2560, 1024), (512.0, 256.0));
    assert_eq!(native_point((2560.0, 0.0), 2560, 2048), (2048.0, 0.0));
    assert_eq!(native_point((2047.0, 1024.0), 2048, 1536), (1535.25, 768.0));
}

#[test]
fn a_point_on_the_targets_edge_is_inside() {
    let target = [10.0, 20.0, 30.0, 40.0];
    assert!(inside(Some((10.0, 20.0)), target));
    assert!(inside(Some((30.0, 40.0)), target));
    assert!(!inside(Some((30.5, 40.0)), target));
    assert!(!inside(Some((20.0, 19.9)), target));
    assert!(!inside(None, target));
}

#[test]
fn the_median_of_an_even_count_is_the_middle_twos_mean() {
    let ms = |v: &[u64]| v.iter().map(|&m| Duration::from_millis(m)).collect::<Vec<_>>();
    assert_eq!(median_ms(&ms(&[3, 1, 2])), 2.0);
    assert_eq!(median_ms(&ms(&[4, 1, 3, 2])), 2.5);
}

/// A native RGB PNG `side` px square with edges the cubic overshoots: flat
/// blocks of opposite colours under a deterministic noise.
fn native_png(side: u32) -> Vec<u8> {
    let mut state = 0x2026_1223_u64;
    let mut rgb = Vec::with_capacity((side * side * 3) as usize);
    for y in 0..side {
        for x in 0..side {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            let block = if (x / 37 + y / 53) % 2 == 0 { 250u8 } else { 5 };
            let noise = (state >> 59) as u8;
            rgb.extend([block.wrapping_add(noise), (x % 256) as u8, block ^ noise]);
        }
    }
    rgb_png(side, side, &rgb)
}

/// The enlargement gives the image encoder the patches the server's own
/// processor gives when it resizes the native image to the same size (its
/// lower pixel bound raised to the head size's area): the enlarged PNG is
/// lossless and on the grid, so the processor resizes it no further.
#[test]
fn the_enlargement_is_the_processors_own_resize() {
    for (native, head) in [(2048, 2560), (1536, 2560), (1024, 2560), (1536, 2048), (1024, 2048)] {
        let processor = media::processor(ProcessorOptions {
            min_pixels: u64::from(head) * u64::from(head),
            max_pixels: 1 << 28,
            max_encoded_media_bytes: 1 << 30,
            max_decoded_pixels: 1 << 28,
            max_raw_patches: 1 << 24,
            max_vision_tokens: 1 << 20,
        });
        let png = native_png(native);
        let (enlarged, _) = enlarge(&png, head);
        let by_processor = processor.prepare_media(0, &png).expect("the processor resizes the native image");
        let by_enlargement = processor.prepare_media(0, &enlarged).expect("the processor takes the enlarged image");
        let cells = u64::from(head / 32) * u64::from(head / 32);
        assert_eq!(
            (by_processor.grid.vision_tokens(), by_enlargement.grid.vision_tokens()),
            (cells, cells),
            "{native} -> {head} px: both at the head size"
        );
        assert!(by_processor.patches == by_enlargement.patches, "{native} -> {head} px: the same patches");
    }
}
