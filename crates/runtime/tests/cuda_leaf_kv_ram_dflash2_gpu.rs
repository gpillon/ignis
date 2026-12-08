//! GitHub #190's KV-RAM legs on a DFlash2 load: the drafter's window and
//! checkpoint sections travel in the blob too, so a restored sequence drafts
//! from the same window it would have had on the device and generates the
//! same text. Same body as `cuda_leaf_kv_ram_gpu.rs`.
//!
//! And where serving allocates (GitHub #211, #215, ADR 0030; #901 folded its
//! own test binary in here, which made the identical load): the leaf's
//! allocation counter read around #190's three legs, a fixed request mix with
//! prompt reuse on. Between them they publish prefixes, capture checkpoints
//! and write KV-RAM blobs, and each still asserts its own tokens. #211
//! recorded 9 prefix images, 1 checkpoint image with its tail page and 4
//! KV-RAM blobs over this mix. Since #215 a publish and a capture put their
//! images in retained slots reserved at load and a checkpoint's tail page in a
//! KV page of the pool; since #213 the four blobs are placed in the arena the
//! load pinned. So every count there is zero -- the mix still does all of it,
//! and none of it asks the driver for memory. The counts over all five legs
//! print at the end, held to nothing.
//!
//! Its own test binary: it materializes the artifact, and the card fits one
//! at a time.

#![cfg(feature = "cuda")]

mod kv_ram_gpu_common;

use ignis_core::seq::{AllocCount, AllocKind, alloc_count};
use ignis_core::{Speculation, SpeculativeBackend};

#[test]
#[ignore = "GPU profile only: scripts/gpu-profile.ps1"]
fn retained_state_restored_from_kv_ram_continues_bit_exactly_on_a_dflash2_load() {
    let speculation = Speculation::new(SpeculativeBackend::Dflash2, 7).unwrap();
    let Some(loaded) = kv_ram_gpu_common::load(Some(speculation)) else {
        return;
    };
    let before = AllocKind::ALL.map(alloc_count);
    let since_before = || -> Vec<(AllocKind, AllocCount)> {
        AllocKind::ALL
            .iter()
            .zip(&before)
            .map(|(&kind, earlier)| (kind, alloc_count(kind).since(earlier)))
            .collect()
    };

    kv_ram_gpu_common::an_idle_conversation_resumes_from_kv_ram_exactly(&loaded);
    kv_ram_gpu_common::a_retained_prefix_claimant_evicted_mid_decode_continues_exactly(&loaded);
    kv_ram_gpu_common::a_burst_block_brought_back_from_kv_ram_serves_exactly(&loaded);

    // GitHub #211: serving allocates nothing at all over the baseline request mix.
    let counts = since_before();
    eprintln!("allocation counts over the mix: {counts:#?}");
    let of = |kind: AllocKind| counts.iter().find(|(k, _)| *k == kind).unwrap().1;

    // Every scheduler of the mix has been dropped: whatever it retained went
    // with it, so every allocation was freed.
    for (kind, count) in &counts {
        assert_eq!(count.allocs, count.frees, "{kind:?} leaked: {count:?}");
    }
    assert_eq!(of(AllocKind::Device), AllocCount::default(), "no device arena while serving");

    // GitHub #215: the same mix publishes and captures, and allocates for
    // neither. GitHub #213: it still spills to KV-RAM the same four times,
    // and now places each blob in the arena the load pinned, so the last
    // kind that moved here reads zero as well.
    for kind in AllocKind::ALL {
        assert_eq!(of(kind), AllocCount::default(), "{kind:?} allocated while serving");
    }

    // Zero because the blobs are placed in the arena, not because the mix
    // stopped spilling: each leg asserts its own KV-RAM spill and restore, so
    // a mix that spilled nothing fails above this line, not here.
    let (capacity, used) = ignis_core::seq::host_pool_stats();
    assert_eq!(
        capacity,
        kv_ram_gpu_common::HOST_POOL_BYTES,
        "the arena the load pinned is the tier's whole budget"
    );
    assert_eq!(used, 0, "every blob the mix placed went back to the arena");

    // GitHub #215: the same legs with retained state in retained slots.
    kv_ram_gpu_common::a_turn_from_a_retained_slot_generates_what_a_split_cold_prefill_generates(&loaded);
    kv_ram_gpu_common::a_checkpoint_given_up_for_a_slot_resumes_from_kv_ram_exactly(&loaded);
    eprintln!("allocation counts over all five legs, held to nothing: {:#?}", since_before());
}
