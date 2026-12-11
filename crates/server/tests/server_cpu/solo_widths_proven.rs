//! GitHub #952 (decision F of spec #954): Qwen4-35B-A3B's solo ladder takes
//! only widths proven to end a prompt on the bits of the served cut, the
//! prompt read in 2,048-token chunks (`ignis_core::flash_next`'s proven
//! sets, which `crates/core/tests/qwen4_solo_widths_gpu.rs` holds on the
//! card): a width that is not proven would answer the same prompt otherwise
//! under another load. The scheduler reads a prompt's first span at the solo
//! width while no lane decodes, so the ladder's widths are held to those
//! proven from the prompt's first token, on hq-e8-2b KV.

use ignis_core::compute::ModelFamily;
use ignis_core::flash_next::QWEN4_PROVEN_FIRST_SOLO_WIDTHS_HQ_E8_2B;
use ignis_server::config::arch::{solo_ladder, GpuGeneration};

/// The served chunk the widths are proven against: a width at it or below
/// is a cut the served one already holds (`qwen4_prompt_cuts_gpu`'s
/// `a_prompts_bits_do_not_depend_on_its_cuts`).
const CHUNK: u32 = 2048;

#[test]
fn qwen4s_solo_ladder_takes_only_widths_proven_to_keep_the_served_cut_s_bits() {
    use GpuGeneration::*;
    for generation in [Some(Ampere), Some(Ada), Some(Blackwell), None] {
        for &width in solo_ladder(ModelFamily::Qwen4_35bA3b, generation) {
            assert!(
                width <= CHUNK || QWEN4_PROVEN_FIRST_SOLO_WIDTHS_HQ_E8_2B.contains(&width),
                "{width} on {generation:?} is not proven from a prompt's first token: {QWEN4_PROVEN_FIRST_SOLO_WIDTHS_HQ_E8_2B:?}"
            );
        }
    }
}
