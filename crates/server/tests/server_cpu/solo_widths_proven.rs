//! GitHub #952 (decision F of spec #954): Qwen4-35B-A3B's solo ladder takes
//! only widths proven to end a prompt on the bits of the served cut, the
//! prompt read in 2,048-token chunks (`ignis_core::compute`'s proven
//! sets, which `crates/core/tests/qwen4_solo_widths_gpu.rs` holds on the
//! card): a width that is not proven would answer the same prompt otherwise
//! under another load. GitHub #946: a solo read's first span is the prefill
//! chunk and a wider one starts on the grid the widths are proven on
//! (`ignis_core::solo_read`), so the ladder's widths are held to those proven
//! after a first span at the chunk, on every KV format, and the grid to the
//! proof's chunk.

use ignis_core::compute::{ModelFamily, QWEN4_PROVEN_SOLO_GRID, QWEN4_PROVEN_SOLO_WIDTHS};
use ignis_server::config::arch::{solo_ladder, GpuGeneration};

/// The served chunk the widths are proven against: a width at it or below
/// is a cut the served one already holds (`qwen4_prompt_cuts_gpu`'s
/// `a_prompts_bits_do_not_depend_on_its_cuts`).
const CHUNK: u32 = 2048;

#[test]
fn qwen4s_solo_ladder_takes_only_widths_proven_to_keep_the_served_cut_s_bits() {
    use GpuGeneration::*;
    assert_eq!(QWEN4_PROVEN_SOLO_GRID, CHUNK, "the grid is the proof's first chunk");
    for generation in [Some(Ampere), Some(Ada), Some(Blackwell), None] {
        for &width in solo_ladder(ModelFamily::Qwen4_35bA3b, generation) {
            assert!(
                width <= CHUNK || QWEN4_PROVEN_SOLO_WIDTHS.contains(&width),
                "{width} on {generation:?} is not proven after a first span at the chunk: {QWEN4_PROVEN_SOLO_WIDTHS:?}"
            );
        }
    }
}
