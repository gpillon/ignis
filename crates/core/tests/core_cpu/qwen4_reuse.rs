//! GitHub #805: the reuse policy at the sizes of Qwen4-35B-A3B's state, its suites mounted as
//! `flash_next_reuse.rs` mounts them at Flash-Next's: an idle conversation leaves the card for
//! KV-RAM and comes back, whatever a blob of it weighs.

use ignis_artifact::flash_next::FlashNextGeometry;
use ignis_core::compute::{ModelConfig, ModelFamily};
use ignis_core::{KvFormat, MockSections};

/// The model's blob sizes in the format it is served in: what every mounted suite's mock charges.
fn sections() -> MockSections {
    let config = ModelConfig::flash_next_from(ModelFamily::Qwen4_35bA3b, &FlashNextGeometry::qwen4_35b_a3b());
    MockSections::of(&config, KvFormat::HqE8_2b)
}

#[path = "prompt_checkpoint.rs"]
mod prompt_checkpoint;

#[path = "kv_ram_spill.rs"]
mod kv_ram_spill;

#[path = "retained_prefix.rs"]
mod retained_prefix;

#[path = "retained_slots.rs"]
mod retained_slots;

#[test]
fn the_mounted_suites_charge_qwen4_35b_a3b_blobs() {
    let sections = sections();
    assert_eq!((sections.image_bytes, sections.bytes_per_token), (76_678_912, 3_520));
}
