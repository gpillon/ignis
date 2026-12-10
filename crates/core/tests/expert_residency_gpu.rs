//! Expert residency's device side (`kernel/include/ignis_residency.h`,
//! `crates/core/src/residency/device.rs`) against the CPU policy model it
//! implements (spec flash-next/03, acceptance 4, GitHub #301).
//!
//! - The leaf's own plan line for the tables stays within the CPU plan's
//!   upper bound, its descriptor refuses a prefill width past the decode
//!   width, and its layout is the Rust mirror's (host arithmetic, no GPU:
//!   runs with `--features cuda`). So does the random traces' host side:
//!   each load's descriptor against the leaf's checks, and the policy model
//!   alone on their steps.
//! - On random traces -- decode of one to three lanes, prefill chunks, a
//!   lookahead with holes, a budget or none, a warm start, refused steps,
//!   forwards restarted at a layer --
//!   every step's outcome on the device equals `ResidencyModel::step`'s, and
//!   the counters agree at the end. Half the steps hand the lookahead over as
//!   the next router's logits, so the device's own ranking (BF16-rounded,
//!   ties to the lower id) is held to the CPU's. The same again with a pinned
//!   hot set beside the host pool (GitHub #329 item 12): the device's pinned
//!   keys against `ResidencyModel::pin`.
//! - The committed recorded trace (`kernel/tests/fixtures/residency/trace_v1.txt`)
//!   replayed with its favourite experts pinned, step for step against
//!   `ResidencyModel::pin` (acceptance 4 on a recorded trace, with pins);
//!   and again with the cache split into a fixed part and an LRU by the
//!   LRU's bytes, as a load splits it (GitHub #857). Both stage through a
//!   ring of two layers of the projections outside the fixed part, as a
//!   load sizes it (GitHub #858). And split so again with its records NVFP4
//!   ones, their slot tag and two classes (GitHub #864).
//! - Rebalancing at production sizes: Flash-Next's geometry at its record
//!   sizes over 256, classes of thousands of slots and more than 1024
//!   extents, at the shipped period, ratio and floor, step for step against
//!   the model (its host side, the model alone, runs without a GPU); and a
//!   transfer that evicts more projections than a step's report keeps, whose
//!   report the leaf refuses by name.
//!
//! The kernel leaf's residency CTest replays the committed fixture unpinned
//! with the copy and slot-table checks; this test covers what one fixed
//! trace cannot.
//! Explicit GPU profile (ADR 0006, GitHub #38): outside `IGNIS_GPU_PROFILE=1`
//! a missing GPU is a skip, under it a hard failure (`ignis_core::gpu_profile`).

#![cfg(feature = "cuda")]

use std::os::raw::c_void;
use std::sync::Arc;

use ignis_artifact::{CudaDevice, Device, DeviceBuffer};
use ignis_core::gpu_profile;
use ignis_core::residency::device::{self, DeviceReport, DeviceResidency, LendDesc, NO_BUDGET, RebalanceDesc, ResidencyDesc};
use ignis_core::residency::{
    Admission, ExpertCatalog, ExpertSplit, ExpertTraffic, KBits, KClass, LayerStep, Lend, LendCounts, LendSchedule,
    LendingCounters, Phase, PinnedExperts, PolicyConfig, PrefetchBudget, ProjectionId, Projection, Rebalance, ResidencyMirror,
    ResidencyModel, StepError, StepOutcome, default_prefetch_budget, fixed_part, min_slots_per_class,
    residency_table_bytes, staging_ring_bytes_outside,
};

const TOP_K: usize = 10;

#[test]
fn the_leaf_s_tables_line_stays_within_the_cpu_plan_s_upper_bound() {
    // Flash-Next's geometry, every projection given a slot (the bound's own
    // worst case), an 8192-token chunk and W = 16.
    let record_bytes = [827_392, 1_032_192, 1_236_992, 1_646_592, 417_792, 520_192, 622_592, 827_392];
    let desc = ResidencyDesc {
        layers: 48,
        experts: 512,
        capacity: [6144; 8],
        record_bytes,
        max_tokens: 8192,
        lookahead_width: 16,
        prefill_lookahead_width: 10,
        top_k: 10,
        prefetch_budget_one_row_bytes: NO_BUDGET,
        prefetch_budget_per_row_bytes: 0,
        staging_half_bytes: 800_000_000,
        host_pool_bytes: 38_000_000_000,
        copy_blocks: 16,
        report: 0,
        pinned: [0; 8],
        rebalance: RebalanceDesc::OFF,
        lend: LendDesc::OFF,
        solo_narrow_bytes: 0,
        solo_lent_bytes: 0,
        solo_lent_slots: [0; 8],
    };
    let plan = device::plan_bytes(&desc).expect("plan");
    let bound = residency_table_bytes(48, 512, 8192, 16);
    assert!(plan.tables <= bound, "leaf {} B, CPU bound {bound} B", plan.tables);
    assert!(plan.tables * 10 >= bound * 8, "a loose bound: leaf {} B, CPU {bound} B", plan.tables);
    let round = |b: u64| b.div_ceil(256) * 256;
    let pools: u64 = record_bytes.iter().map(|&b| round(6144 * b)).sum();
    assert_eq!(plan.pools, pools);
    assert_eq!(plan.staging, round(1_600_000_000));
    assert_eq!(plan.total, plan.pools + plan.staging + plan.tables);
    // Rebalancing at every extent the config takes, MiB by MiB from its
    // floor (32 MiB, `MIN_EXPERT_EXTENT_BYTES`) to its ceiling
    // (256 MiB, `MAX_EXPERT_EXTENT_BYTES`), every class able to
    // grow to all its projections (6144 each here): the extents' tables
    // shrink and the relocation lists grow with the extent (a slot of the
    // smallest record per byte of the largest extent), and together with
    // the larger slot tables they stay within the same bound, which the
    // relocation lists alone cross past about 768 MiB; the pools are the same
    // bytes.
    let rebalancing = |extent_bytes: u64| ResidencyDesc {
        rebalance: RebalanceDesc {
            period_rounds: 16,
            ratio_permille: 3000,
            extent_bytes,
            min_slots: 78,
            max_slots: [6144; 8],
            min_gain_permille: 100,
        },
        ..desc
    };
    // Lending the whole ring besides, at the same extents (a served load cuts
    // its lent extents to the rebalance's extent bytes), every class its
    // share: the lent extents' tables stay within the same bound, and the
    // pools and the ring are the same bytes (the ring is lent, not grown).
    let per_class = 1_600_000_000 / record_bytes.iter().sum::<u64>() as u32;
    let lending = |extent_bytes: u64| ResidencyDesc { lend: LendDesc { slots: [per_class; 8], extent_bytes }, ..rebalancing(extent_bytes) };
    for mib in 32u64..=256 {
        let moving = device::plan_bytes(&rebalancing(mib << 20)).expect("plan");
        assert!(moving.tables <= bound, "leaf {} B rebalancing at {mib} MiB extents, CPU bound {bound} B", moving.tables);
        assert!(moving.tables > plan.tables, "the extents' tables are counted");
        assert_eq!((moving.pools, moving.staging), (plan.pools, plan.staging));
        let lent = device::plan_bytes(&lending(mib << 20)).expect("plan");
        assert!(lent.tables <= bound, "leaf {} B lending at {mib} MiB extents, CPU bound {bound} B", lent.tables);
        assert!(lent.tables > moving.tables, "the lent extents' tables are counted");
        assert_eq!((lent.pools, lent.staging), (plan.pools, plan.staging));
    }
    // Why the ceiling: by 1 GiB the relocation lists outgrow the bound.
    assert!(device::plan_bytes(&rebalancing(1 << 30)).expect("plan").tables > bound, "the bound covers 1 GiB extents now");
    // Lending alone, rebalancing off: the pools' own slots are extents too.
    let alone = device::plan_bytes(&ResidencyDesc { rebalance: RebalanceDesc::OFF, ..lending(32 << 20) }).expect("plan");
    assert!(alone.tables <= bound && alone.tables > plan.tables, "leaf {} B lending alone", alone.tables);
    assert_eq!((alone.pools, alone.staging), (plan.pools, plan.staging));
}

/// Lending is refused where it cannot run, by name: on a device-only
/// residency, with lent slots past the ring, and with no extent bytes.
#[test]
fn a_lend_the_leaf_cannot_run_is_refused_by_name() {
    let desc = ResidencyDesc {
        layers: 2,
        experts: 16,
        capacity: [4; 8],
        record_bytes: [4096; 8],
        max_tokens: 4,
        lookahead_width: 3,
        prefill_lookahead_width: 3,
        top_k: TOP_K as u32,
        prefetch_budget_one_row_bytes: NO_BUDGET,
        prefetch_budget_per_row_bytes: 0,
        staging_half_bytes: 4096 * 32,
        host_pool_bytes: 4096 * 64,
        copy_blocks: 4,
        report: 0,
        pinned: [0; 8],
        rebalance: RebalanceDesc::OFF,
        lend: LendDesc { slots: [8; 8], extent_bytes: 8192 },
        solo_narrow_bytes: 0,
        solo_lent_bytes: 0,
        solo_lent_slots: [0; 8],
    };
    // 64 lent slots of 4 KiB: the whole 256 KiB ring.
    device::plan_bytes(&desc).expect("a lend that runs");
    let refused = |d: ResidencyDesc| device::plan_bytes(&d).expect_err("refused");
    assert!(refused(ResidencyDesc { host_pool_bytes: 0, capacity: [16; 8], ..desc }).contains("device-only"));
    assert!(refused(ResidencyDesc { lend: LendDesc { slots: [9; 8], ..desc.lend }, ..desc }).contains("staging ring"));
    assert!(refused(ResidencyDesc { lend: LendDesc { extent_bytes: 0, ..desc.lend }, ..desc }).contains("extent_bytes"));
    // Nothing lent is the descriptor without lending, byte for byte in its plan.
    let off = device::plan_bytes(&ResidencyDesc { lend: LendDesc::OFF, ..desc }).expect("plan");
    let none = device::plan_bytes(&ResidencyDesc { lend: LendDesc { slots: [0; 8], extent_bytes: 8192 }, ..desc }).expect("plan");
    assert_eq!(off, none);
    // GitHub #934: the solo read's block before the ring: its loan cut into
    // lent slots of its own, each group within its own bytes, its narrow
    // part none; the staging line holds the three. Without lending, off 256
    // bytes, or with loan slots and no block, it is refused by name.
    let solo = ResidencyDesc { solo_narrow_bytes: 4096 * 64, solo_lent_bytes: 4096 * 64, solo_lent_slots: [8; 8], ..desc };
    let block = device::plan_bytes(&solo).expect("a loan that runs");
    let ring = device::plan_bytes(&desc).expect("plan");
    assert_eq!(block.staging, ring.staging + 2 * 4096 * 64, "the block before the ring");
    assert!(block.tables > ring.tables, "the loan's extents in the tables");
    assert!(refused(ResidencyDesc { solo_lent_slots: [9; 8], ..solo }).contains("loan they are cut from"));
    assert!(refused(ResidencyDesc { lend: LendDesc { slots: [9; 8], ..desc.lend }, ..solo }).contains("staging ring they are cut from"));
    assert!(refused(ResidencyDesc { lend: LendDesc::OFF, ..solo }).contains("needs lending"));
    assert!(refused(ResidencyDesc { solo_lent_bytes: 4096 * 64 + 16, ..solo }).contains("multiples of 256"));
    // Loan slots with no block: no loan's bytes to cut them from, and without lending no block at all.
    assert!(refused(ResidencyDesc { solo_lent_slots: [1; 8], ..desc }).contains("0-byte loan they are cut from"));
    assert!(refused(ResidencyDesc { solo_lent_slots: [1; 8], lend: LendDesc::OFF, ..desc }).contains("no block"));
}

#[test]
fn a_prefill_width_past_the_decode_width_is_refused_by_name() {
    // The ranked lookahead's scratch is sized for the decode width.
    let desc = ResidencyDesc {
        layers: 2,
        experts: 16,
        capacity: [4; 8],
        record_bytes: [4096; 8],
        max_tokens: 4,
        lookahead_width: 3,
        prefill_lookahead_width: 4,
        top_k: TOP_K as u32,
        prefetch_budget_one_row_bytes: NO_BUDGET,
        prefetch_budget_per_row_bytes: 0,
        staging_half_bytes: 4096 * 32,
        host_pool_bytes: 4096 * 64,
        copy_blocks: 4,
        report: 0,
        pinned: [0; 8],
        rebalance: RebalanceDesc::OFF,
        lend: LendDesc::OFF,
        solo_narrow_bytes: 0,
        solo_lent_bytes: 0,
        solo_lent_slots: [0; 8],
    };
    let refused = device::plan_bytes(&desc).expect_err("a prefill width past the decode width");
    assert!(refused.contains("prefill_lookahead_width exceeds lookahead_width"), "{refused}");
    device::plan_bytes(&ResidencyDesc { prefill_lookahead_width: 3, ..desc }).expect("equal widths");
}

/// GitHub #846: a residency of NVFP4 records takes their slot tag, each
/// projection's records in its projection's first class slot; a residency
/// whose records are in two expert formats is refused, naming both.
#[test]
#[ignore = "GPU: run under scripts/gpu-profile.ps1"]
fn a_residency_holds_one_expert_format_and_refuses_two_by_name() {
    use ignis_core::expert_format::NVFP4_SLOT_TAG;
    let desc = ResidencyDesc {
        layers: 2,
        experts: 16,
        // Device-only: every projection holds a slot, gate/up's at class 0, down's at 4.
        capacity: [32, 0, 0, 0, 32, 0, 0, 0],
        record_bytes: [4096; 8],
        max_tokens: 4,
        lookahead_width: 3,
        prefill_lookahead_width: 3,
        top_k: TOP_K as u32,
        prefetch_budget_one_row_bytes: NO_BUDGET,
        prefetch_budget_per_row_bytes: 0,
        staging_half_bytes: 0,
        host_pool_bytes: 0,
        copy_blocks: 4,
        report: 0,
        pinned: [0; 8],
        rebalance: RebalanceDesc::OFF,
        lend: LendDesc::OFF,
        solo_narrow_bytes: 0,
        solo_lent_bytes: 0,
        solo_lent_slots: [0; 8],
    };
    let mut tags = vec![NVFP4_SLOT_TAG; 2 * 16 * 2];
    match DeviceResidency::new(&desc, &tags, &[]) {
        Ok(residency) => assert_eq!(residency.classes(), ignis_core::residency::ClassSet::Nvfp4),
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("ignis_residency_create: {e}"));
            return;
        }
    }
    tags[17] = 4;
    let refused = DeviceResidency::new(&desc, &tags, &[]).err().expect("two expert formats");
    assert!(refused.contains("two expert formats, trellis and nvfp4 (key 17)"), "{refused}");
}

/// `struct ignis_residency_desc` has no `size` field, so both sides pin its
/// layout: kernel/include/ignis_residency.h static_asserts the same.
#[test]
fn the_residency_descriptor_is_the_leaf_s_layout() {
    use std::mem::{offset_of, size_of};
    assert_eq!(offset_of!(ResidencyDesc, prefill_lookahead_width), 112);
    assert_eq!(offset_of!(ResidencyDesc, prefetch_budget_one_row_bytes), 120);
    assert_eq!(offset_of!(ResidencyDesc, prefetch_budget_per_row_bytes), 128);
    assert_eq!(offset_of!(ResidencyDesc, copy_blocks), 152);
    assert_eq!(offset_of!(ResidencyDesc, pinned), 160);
    assert_eq!(offset_of!(ResidencyDesc, rebalance), 192);
    assert_eq!(offset_of!(ResidencyDesc, lend), 248);
    // GitHub #934: the solo read's block after it.
    assert_eq!(offset_of!(ResidencyDesc, solo_narrow_bytes), 288);
    assert_eq!(offset_of!(ResidencyDesc, solo_lent_bytes), 296);
    assert_eq!(offset_of!(ResidencyDesc, solo_lent_slots), 304);
    assert_eq!(size_of::<ResidencyDesc>(), 336);
    assert_eq!(offset_of!(RebalanceDesc, extent_bytes), 8);
    assert_eq!(offset_of!(RebalanceDesc, max_slots), 20);
    assert_eq!(size_of::<RebalanceDesc>(), 56);
    assert_eq!(offset_of!(LendDesc, extent_bytes), 32);
    assert_eq!(size_of::<LendDesc>(), 40);
    assert_eq!(size_of::<device::DeviceLending>(), 64);
}

/// Rebalancing is refused where it cannot run, by name: on a device-only
/// residency, below a 1x ratio, and with a class allowed 2^20 slots. A class
/// allowed fewer slots than it starts with (spare slots it never fills) is
/// no refusal, as in the policy model: its slot arrays are its capacity's.
#[test]
fn a_rebalance_the_leaf_cannot_run_is_refused_by_name() {
    let desc = ResidencyDesc {
        layers: 2,
        experts: 16,
        capacity: [4; 8],
        record_bytes: [4096; 8],
        max_tokens: 4,
        lookahead_width: 3,
        prefill_lookahead_width: 3,
        top_k: TOP_K as u32,
        prefetch_budget_one_row_bytes: NO_BUDGET,
        prefetch_budget_per_row_bytes: 0,
        staging_half_bytes: 4096 * 32,
        host_pool_bytes: 4096 * 64,
        copy_blocks: 4,
        report: 0,
        pinned: [0; 8],
        rebalance: RebalanceDesc {
            period_rounds: 4,
            ratio_permille: 1500,
            extent_bytes: 8192,
            min_slots: 2,
            max_slots: [8; 8],
            min_gain_permille: 0,
        },
        lend: LendDesc::OFF,
        solo_narrow_bytes: 0,
        solo_lent_bytes: 0,
        solo_lent_slots: [0; 8],
    };
    device::plan_bytes(&desc).expect("a rebalance that runs");
    let refused = |d: ResidencyDesc| device::plan_bytes(&d).expect_err("refused");
    assert!(refused(ResidencyDesc { host_pool_bytes: 0, ..desc }).contains("device-only"));
    assert!(refused(ResidencyDesc { rebalance: RebalanceDesc { ratio_permille: 999, ..desc.rebalance }, ..desc }).contains("ratio_permille"));
    assert!(refused(ResidencyDesc { rebalance: RebalanceDesc { max_slots: [1 << 20; 8], ..desc.rebalance }, ..desc }).contains("max_slots"));
    // Slots enough that the tables' 256-byte rounding shows the slot arrays.
    let wide = ResidencyDesc { layers: 4, experts: 512, capacity: [300; 8], ..desc };
    let tables = |max_slots| {
        device::plan_bytes(&ResidencyDesc { rebalance: RebalanceDesc { max_slots, ..wide.rebalance }, ..wide }).map(|p| p.tables)
    };
    let spare = tables([200; 8]).expect("300 slots a class, 200 it can use");
    assert_eq!(spare, tables([300; 8]).expect("as many as it holds"), "slot arrays of the capacity");
    assert!(spare < tables([500; 8]).expect("room to grow"));
}

/// GitHub #329 item 12: a class's pinned slots are pool bytes past its LRU's
/// in the leaf's plan line.
#[test]
fn the_leaf_s_pools_line_holds_the_pinned_slots() {
    let desc = ResidencyDesc {
        layers: 2,
        experts: 16,
        capacity: [4; 8],
        record_bytes: [4096; 8],
        max_tokens: 4,
        lookahead_width: 3,
        prefill_lookahead_width: 3,
        top_k: TOP_K as u32,
        prefetch_budget_one_row_bytes: NO_BUDGET,
        prefetch_budget_per_row_bytes: 0,
        staging_half_bytes: 4096 * 32,
        host_pool_bytes: 4096 * 64,
        copy_blocks: 4,
        report: 0,
        pinned: [0; 8],
        rebalance: RebalanceDesc::OFF,
        lend: LendDesc::OFF,
        solo_narrow_bytes: 0,
        solo_lent_bytes: 0,
        solo_lent_slots: [0; 8],
    };
    let unpinned = device::plan_bytes(&desc).expect("plan").pools;
    let pinned = device::plan_bytes(&ResidencyDesc { pinned: [3, 0, 0, 0, 1, 0, 0, 0], ..desc }).expect("plan").pools;
    assert_eq!(unpinned, 8 * 4 * 4096);
    assert_eq!(pinned, unpinned + 4 * 4096);
}

#[test]
fn a_policy_budget_becomes_the_descriptor_s_two_words() {
    assert_eq!(device::budget_words(None), (NO_BUDGET, 0));
    let budget = PrefetchBudget { one_row_bytes: 1_172_500, per_row_bytes: 726_250 };
    assert_eq!(device::budget_words(Some(budget)), (1_172_500, 726_250));
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// f32 rounded to BF16 (nearest, ties to even) and back, as the router ranks.
fn bf16(x: f32) -> f32 {
    let bits = x.to_bits();
    let rounded = bits.wrapping_add(0x7FFF + ((bits >> 16) & 1)) & 0xFFFF_0000;
    f32::from_bits(rounded)
}

/// The router's ranking of one row of logits: BF16-rounded, ties to the
/// lower id, best first.
fn rank(logits: &[f32], width: usize) -> Vec<u16> {
    let mut order: Vec<u16> = (0..logits.len() as u16).collect();
    order.sort_by(|&a, &b| {
        bf16(logits[usize::from(b)])
            .total_cmp(&bf16(logits[usize::from(a)]))
            .then(a.cmp(&b))
    });
    order.truncate(width);
    order
}

fn as_bytes<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

fn ptr(buf: &DeviceBuffer) -> *mut c_void {
    buf.base_ptr() as *mut c_void
}

#[test]
#[ignore = "GPU: run under scripts/gpu-profile.ps1"]
fn the_device_steps_equal_the_policy_model_on_random_traces() {
    if let Some(steps) = replay_random_traces(false, false, false, false) {
        println!("{steps} steps equal on the device and in the policy model");
    }
}

/// GitHub #329 item 12: the same with a pinned hot set beside the host pool
/// -- the routing's favourite experts whole, and a few projections alone.
#[test]
#[ignore = "GPU: run under scripts/gpu-profile.ps1"]
fn the_device_steps_equal_the_policy_model_with_pinned_keys() {
    if let Some(steps) = replay_random_traces(true, false, false, false) {
        println!("{steps} steps with pinned keys equal on the device and in the policy model");
    }
}

/// Rebalancing (`ResidencyModel::set_rebalance`): the same random traces
/// with the class pools following the traffic -- small extents and a short
/// period, so extents move many times, with and without a pinned hot set --
/// step for step against the model, the LRU slots per class after every
/// step, and the extents moved at the end. The leaf's CTest
/// (`ignis_kernel_residency_rebalance_test`) holds the relocated records'
/// bytes and the slot table's invariants.
#[test]
#[ignore = "GPU: run under scripts/gpu-profile.ps1"]
fn the_device_steps_equal_the_policy_model_while_rebalancing() {
    for pin in [false, true] {
        if let Some(steps) = replay_random_traces(pin, true, false, false) {
            println!("{steps} rebalancing steps (pinned: {pin}) equal on the device and in the policy model");
        }
    }
}

/// Lending the staging ring (`ResidencyModel::set_lend`): the same random
/// traces lending before a decode round once a round has run since the last
/// prefill, and handing back before every prefill round, with rebalancing on
/// and off and with and without a pinned hot set -- step for step against
/// the model, the LRU slots and the lent slots per class after every lend
/// and hand-back, and each hand-back's evictions. The leaf's CTest
/// (`ignis_kernel_residency_lend_test`) holds the copied-out records' bytes
/// and the slot table's invariants with the ring overwritten.
#[test]
#[ignore = "GPU: run under scripts/gpu-profile.ps1"]
fn the_device_steps_equal_the_policy_model_while_lending() {
    for (pin, rebalance) in [(false, false), (true, false), (false, true), (true, true)] {
        if let Some(steps) = replay_random_traces(pin, rebalance, true, false) {
            println!("{steps} lending steps (pinned: {pin}, rebalancing: {rebalance}) equal on the device and in the policy model");
        }
    }
}

/// GitHub #934 (ADR 0113): the same with the solo read's loan, cut in the
/// block before the ring into lent slots of its own: lent at load, taken
/// before every other prefill round (a span wider than the chunk) with the
/// ring maybe still lent, lent again after it, and left lent by the ring's
/// hand-back before the prefill rounds at the chunk, the pools full -- step
/// for step against the model, which knows nothing of where a lent slot
/// lies, each take's evictions too. No lent slot is a pinned one: the
/// model's rule, which the steps' equality holds the device to.
#[test]
#[ignore = "GPU: run under scripts/gpu-profile.ps1"]
fn the_device_steps_equal_the_policy_model_lending_the_solo_read_s_loan() {
    for (pin, rebalance) in [(false, false), (true, true)] {
        if let Some(steps) = replay_random_traces(pin, rebalance, true, true) {
            println!("{steps} steps lending the solo loan (pinned: {pin}, rebalancing: {rebalance}) equal on the device and in the policy model");
        }
    }
}

/// One step's report on the device against the policy model's outcome.
/// Returns how many of its hits were pinned keys.
fn assert_step_equal(report: &DeviceReport, outcome: Result<StepOutcome, StepError>, pinned: &[ProjectionId], at: &str) -> usize {
    match outcome {
        Ok(o) => {
            assert_eq!(report.status, 0, "{at}");
            assert_eq!(report.hits, o.hits, "{at}: hits");
            assert_eq!(report.prefetch_hits, o.prefetch_hits, "{at}: prefetch hits");
            assert_eq!(report.misses, o.misses, "{at}: misses");
            assert_eq!(report.evictions, o.evictions, "{at}: evictions");
            assert_eq!(report.prefetches, o.prefetches, "{at}: prefetches");
            assert_eq!(report.prefetch_dropped, o.prefetch_dropped, "{at}: dropped");
            assert_eq!(report.bytes_moved, o.bytes_moved, "{at}: bytes");
            o.hits.iter().filter(|id| pinned.contains(id)).count()
        }
        Err(StepError::NoEvictableSlot { class, .. }) => {
            assert_eq!(report.status, 1 + class.index() as u32, "{at}: refused");
            0
        }
        Err(e) => panic!("{at}: {e}"),
    }
}

/// The device's counters against the model's at the end of a replay. The
/// device times its demand copies, and a hand-back's copies out of the ring
/// into the prefill stall; the model has no clock. A phase that copied a miss
/// in waited for it, the prefill phase for a hand-back that copied survivors
/// out too, one that copied none did not.
fn assert_counters_equal(gpu: &DeviceResidency, model: &ResidencyModel, at: &str) {
    let mut counters = gpu.counters().expect("counters");
    let handed_back = gpu.lending().expect("lending").relocated_bytes > 0;
    for phase in [Phase::Decode, Phase::Prefill] {
        let copied = KClass::ALL.iter().any(|c| model.counters().misses[c.index()][phase.index()] > 0)
            || (phase == Phase::Prefill && handed_back);
        assert_eq!(counters.stall_nanos[phase.index()] > 0, copied, "{at}: {phase:?} stall");
    }
    counters.stall_nanos = [0, 0];
    assert_eq!(&counters, model.counters(), "{at}: counters");
}

/// Spec flash-next/03 acceptance 4 on a recorded trace, with a pinned hot set
/// (GitHub #329 item 12, review 2026-10-18): the committed fixture the leaf's
/// residency CTest replays unpinned, through the device with the trace's
/// favourite experts pinned out of the pools' slots (as a load pins them),
/// step for step against `ResidencyModel::pin`. The fixture's expectations
/// are the unpinned model's, so only its inputs are read.
#[test]
#[ignore = "GPU: run under scripts/gpu-profile.ps1"]
fn the_recorded_trace_replays_pinned_as_in_the_policy_model() {
    if let Some((steps, pinned_hits, staged)) = replay_recorded_trace_pinned(read_recorded_trace(), hand_pinned) {
        println!(
            "{steps} recorded steps with pinned keys equal on the device and in the policy model ({pinned_hits} pinned hits, {staged} staged)"
        );
    }
}

/// GitHub #857 (spec #853): the same recorded trace with the expert cache
/// split into a fixed part and an LRU as a load splits it by the LRU's bytes
/// ([`fixed_part`]): half the pools for the LRU, the trace's own selections
/// its calibration order, each class keeping half its slots. The device and
/// the policy model count the same hits, misses and evictions, and admit
/// the same projections to the staging ring, prompt chunks and lookahead
/// alike, the ring two layers of the projections outside the fixed part
/// (GitHub #858).
#[test]
#[ignore = "GPU: run under scripts/gpu-profile.ps1"]
fn the_recorded_trace_replays_its_fixed_part_and_lru_as_in_the_policy_model() {
    if let Some((steps, pinned_hits, staged)) = replay_recorded_trace_pinned(read_recorded_trace(), lru_split) {
        println!(
            "{steps} recorded steps with a fixed part and an LRU equal on the device and in the policy model ({pinned_hits} fixed hits, {staged} staged)"
        );
    }
}

/// GitHub #864 (spec #853): the same split with the trace's records NVFP4
/// ones ([`as_nvfp4`]): every gate/up record in class slot 0 and every down
/// one in slot 4, at half its bytes as Qwen4-35B-A3B's are, each with the
/// NVFP4 slot tag. The device and the policy model count the same hits,
/// misses and evictions and stage the same projections: an NVFP4 load
/// offloads through the trellis one's residency.
#[test]
#[ignore = "GPU: run under scripts/gpu-profile.ps1"]
fn the_recorded_trace_replays_nvfp4_records_split_as_in_the_policy_model() {
    let trellis = read_recorded_trace();
    let keep = smallest_class_slots(&trellis);
    if let Some((steps, pinned_hits, staged)) = replay_recorded_trace_pinned(as_nvfp4(trellis), |trace| lru_split_keeping(trace, keep)) {
        println!(
            "{steps} recorded steps of NVFP4 records with a fixed part and an LRU equal on the device and in the policy model ({pinned_hits} fixed hits, {staged} staged)"
        );
    }
}

/// `trace` with its records NVFP4 ones: gate/up's 8,192 bytes and down's
/// 4,096 (Qwen4-35B-A3B's two to one, the trace's own scale, so its
/// prefetch budget still admits some), in NVFP4's two classes, each holding
/// the slots the trace's four trellis classes of its projection held.
fn as_nvfp4(trace: RecordedTrace) -> RecordedTrace {
    use ignis_artifact::flash_next::ExpertFormat;
    let [gate_up, down] = KClass::NVFP4;
    let mut record_bytes = [4096u64; KClass::COUNT];
    let mut capacity = [0u32; KClass::COUNT];
    for (class, bytes) in [(gate_up, 8_192), (down, 4_096)] {
        record_bytes[class.index()] = bytes;
    }
    for (c, trellis) in KClass::ALL.iter().enumerate() {
        capacity[KClass::of(trellis.projection, ExpertFormat::Nvfp4).index()] += trace.capacity[c];
    }
    let (layers, experts) = (trace.catalog.layers(), trace.catalog.experts());
    let formats = vec![(ExpertFormat::Nvfp4, ExpertFormat::Nvfp4); usize::from(layers) * usize::from(experts)];
    let catalog = ExpertCatalog::with_formats(layers, experts, formats, record_bytes).expect("the NVFP4 catalog");
    assert_eq!(catalog.class_set(), ignis_core::residency::ClassSet::Nvfp4);
    assert!(capacity[gate_up.index()] < u32::from(layers) * u32::from(experts), "the trace offloads");
    RecordedTrace { catalog, record_bytes, capacity, ..trace }
}

/// The trace's favourite experts pinned by hand: experts 0-2 of every layer
/// whole (the trace routes the low experts most, a quarter of the ids two
/// times in three), as long as each class keeps at least half its slots for
/// the LRU.
fn hand_pinned(trace: &RecordedTrace) -> Vec<ProjectionId> {
    let catalog = &trace.catalog;
    let mut pinned: Vec<ProjectionId> = Vec::new();
    let mut taken = [0u32; 8];
    for expert in 0..3u16 {
        for layer in 0..catalog.layers() {
            let both = Projection::ALL.map(|p| ProjectionId::new(layer, expert, p));
            let mut after = taken;
            for id in both {
                after[catalog.class_of(id).index()] += 1;
            }
            if (0..8).all(|c| after[c] <= trace.capacity[c] / 2) {
                taken = after;
                pinned.extend(both);
            }
        }
    }
    pinned
}

/// The fixed part a load keeps with half the pools' bytes asked for its LRU
/// ([`fixed_part`], `ExpertSplit::Lru`), the trace's selections as the
/// calibration traffic, each class keeping the smallest class's slots: the
/// policy model refuses the same 3 steps of 163 as with nothing pinned (half
/// those slots left the smallest class 4 and 35 steps refused).
fn lru_split(trace: &RecordedTrace) -> Vec<ProjectionId> {
    lru_split_keeping(trace, smallest_class_slots(trace))
}

/// The slots of `trace`'s smallest class that has any. [`as_nvfp4`]'s trace
/// splits keeping the trellis trace's (8): its own smallest, down's 120,
/// would leave down no slot to fix.
fn smallest_class_slots(trace: &RecordedTrace) -> u32 {
    trace.capacity.iter().copied().filter(|&n| n > 0).min().expect("a class with slots")
}

/// The fixed part of [`lru_split`], each class keeping `keep` slots.
fn lru_split_keeping(trace: &RecordedTrace, keep: u32) -> Vec<ProjectionId> {
    let catalog = &trace.catalog;
    let mut counts = vec![0u64; usize::from(catalog.layers()) * usize::from(catalog.experts())];
    for s in &trace.steps {
        for &e in s.ids.iter().filter(|&&e| e >= 0) {
            counts[usize::from(s.layer) * usize::from(catalog.experts()) + e as usize] += 1;
        }
    }
    let traffic = ExpertTraffic::new(catalog, counts).expect("the trace's traffic");
    let pooled: u64 = (0..KClass::COUNT).map(|c| u64::from(trace.capacity[c]) * catalog.slot_bytes_at(c)).sum();
    let fixed = fixed_part(catalog, &traffic, trace.capacity, keep, ExpertSplit::Lru(pooled / 2)).expect("never refused");
    let lru: u64 = (0..KClass::COUNT).map(|c| u64::from(fixed.lru_capacity(trace.capacity)[c]) * catalog.slot_bytes_at(c)).sum();
    assert!(lru >= pooled / 2, "the LRU keeps at least its bytes: {lru} of {pooled}");
    fixed.projections
}

/// One `step` record of the fixture: its selection and its lookahead rows
/// (`-1` a hole), as the CTest uploads them.
struct RecordedStep {
    layer: u16,
    prefill: bool,
    tokens: usize,
    ids: Vec<i32>,
    rows: usize,
    stride: usize,
    lookahead: Vec<i32>,
}

/// The inputs of `kernel/tests/fixtures/residency/trace_v1.txt`
/// (`crates/core/tests/expert_residency_fixture.rs` documents the format).
struct RecordedTrace {
    catalog: ExpertCatalog,
    record_bytes: [u64; KClass::COUNT],
    capacity: [u32; KClass::COUNT],
    width: usize,
    prefill_width: usize,
    budget: Option<PrefetchBudget>,
    warm: Vec<ProjectionId>,
    steps: Vec<RecordedStep>,
}

fn read_recorded_trace() -> RecordedTrace {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../kernel/tests/fixtures/residency/trace_v1.txt");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let (mut layers, mut experts) = (0u16, 0u16);
    let (mut record_bytes, mut capacity) = ([0u64; KClass::COUNT], [0u32; KClass::COUNT]);
    let (mut width, mut prefill_width, mut budget) = (0, 0, None);
    let (mut k2, mut warm_keys, mut steps) = (Vec::new(), Vec::new(), Vec::new());
    for line in text.lines() {
        let w: Vec<&str> = line.split_whitespace().collect();
        let n = |i: usize| -> u64 { w[i].parse().unwrap_or_else(|e| panic!("{line}: {e}")) };
        match w.first().copied() {
            Some("ignis-residency-fixture") => assert_eq!(n(1), 3, "fixture version"),
            Some("layers") => {
                (layers, experts) = (n(1) as u16, n(3) as u16);
                assert_eq!(n(5), TOP_K as u64, "top_k");
            }
            Some("record_bytes") => record_bytes = std::array::from_fn(|i| n(1 + i)),
            Some("capacity") => capacity = std::array::from_fn(|i| n(1 + i) as u32),
            Some("width") => {
                (width, prefill_width) = (n(1) as usize, n(3) as usize);
                budget = (n(5) != u64::MAX).then(|| PrefetchBudget { one_row_bytes: n(5), per_row_bytes: n(7) });
            }
            Some("k2") => k2 = (1..w.len()).map(|i| n(i) as u32).collect(),
            Some("warm") => warm_keys = (2..w.len()).map(|i| n(i) as u32).collect(),
            Some("step") => {
                let tokens = n(3) as usize;
                let ids: Vec<i32> = (4..4 + tokens * TOP_K).map(|i| n(i) as i32).collect();
                let at = 4 + tokens * TOP_K;
                let (rows, stride) = (n(at) as usize, n(at + 1) as usize);
                let lookahead = w[at + 2..at + 2 + rows * stride].iter().map(|v| v.parse().expect("lookahead")).collect();
                steps.push(RecordedStep { layer: n(1) as u16, prefill: n(2) == 1, tokens, ids, rows, stride, lookahead });
            }
            _ => {}
        }
    }
    let k_of = |half_bits: u32| *KBits::ALL.iter().find(|k| k.half_bits() == half_bits).expect("a K the catalog knows");
    let map = k2.chunks_exact(2).map(|pair| (k_of(pair[0]), k_of(pair[1]))).collect();
    let catalog = ExpertCatalog::new(layers, experts, map, record_bytes).expect("the fixture's catalog");
    let id_of = |key: u32| {
        let expert = key / 2;
        ProjectionId::new((expert / u32::from(experts)) as u16, (expert % u32::from(experts)) as u16, Projection::ALL[(key % 2) as usize])
    };
    let warm = warm_keys.iter().map(|&key| id_of(key)).collect();
    RecordedTrace { catalog, record_bytes, capacity, width, prefill_width, budget, warm, steps }
}

/// The recorded trace through the device and the policy model with a pinned
/// hot set, staging through the ring a load reserves beside it (GitHub #858):
/// the steps run, the pinned keys they hit and the projections they staged,
/// or `None` on a skip.
fn replay_recorded_trace_pinned(trace: RecordedTrace, fix: impl FnOnce(&RecordedTrace) -> Vec<ProjectionId>) -> Option<(usize, usize, usize)> {
    let mut dev = match CudaDevice::create(0) {
        Ok(d) => d,
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("no CUDA device: {e}"));
            return None;
        }
    };
    let catalog = &trace.catalog;
    let experts = catalog.experts();
    let pinned = fix(&trace);
    assert!(pinned.len() >= 8, "a pinned set to test: {pinned:?}");
    let mut taken = [0u32; 8];
    for &id in &pinned {
        taken[catalog.class_of(id).index()] += 1;
    }
    // A load pins out of the pools' slots: the LRU keeps the rest.
    let lru: [u32; 8] = std::array::from_fn(|c| trace.capacity[c] - taken[c]);
    let mut model = ResidencyModel::new(
        catalog.clone(),
        PolicyConfig {
            capacity: lru,
            prefetch_width: trace.width,
            prefill_prefetch_width: trace.prefill_width,
            prefetch_budget: trace.budget,
        },
    );
    assert_eq!(model.pin(&pinned), pinned.len());
    assert_eq!(model.pinned_counts(), taken);
    let (k2, offsets, pool_bytes) = device::packed_layout_without(catalog, |id| pinned.contains(&id));
    // GitHub #858: half the ring two layers of the projections outside the
    // pinned set make, as a load sizes it; the device refuses less, and traps
    // on a stage past it.
    let fixed = PinnedExperts { projections: pinned.clone(), per_class: taken, bytes: pinned.iter().map(|&id| catalog.bytes(id)).sum() };
    let half = staging_ring_bytes_outside(catalog, &fixed) / 2;
    let heaviest = (0..catalog.layers()).map(|l| catalog.layer_bytes(l)).max().unwrap();
    assert!(half < heaviest, "the pinned set takes part of the heaviest layer: {half} of {heaviest}");
    let max_rows = trace.steps.iter().map(|s| s.tokens.max(s.rows)).max().unwrap();
    let (one_row, per_row) = device::budget_words(trace.budget);
    let desc = ResidencyDesc {
        layers: u32::from(catalog.layers()),
        experts: u32::from(experts),
        capacity: lru,
        record_bytes: trace.record_bytes,
        max_tokens: max_rows as u32,
        lookahead_width: trace.width as u32,
        prefill_lookahead_width: trace.prefill_width as u32,
        top_k: TOP_K as u32,
        prefetch_budget_one_row_bytes: one_row,
        prefetch_budget_per_row_bytes: per_row,
        staging_half_bytes: half,
        host_pool_bytes: pool_bytes,
        copy_blocks: 4,
        report: 1,
        pinned: model.pinned_counts(),
        rebalance: RebalanceDesc::OFF,
        lend: LendDesc::OFF,
        solo_narrow_bytes: 0,
        solo_lent_bytes: 0,
        solo_lent_slots: [0; 8],
    };
    let mut gpu = match DeviceResidency::new(&desc, &k2, &offsets) {
        Ok(g) => g,
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("ignis_residency_create: {e}"));
            return None;
        }
    };
    for (i, b) in gpu.host_pool_mut().expect("host pool").iter_mut().enumerate() {
        *b = (i * 7 + 3) as u8;
    }
    // The pinned records, from a buffer of their own: the pool has no copy.
    let keys: Vec<u32> = pinned.iter().map(|&id| device::key(experts, id)).collect();
    let (mut src, mut at) = (Vec::new(), Vec::new());
    for &id in &pinned {
        at.push(src.len() as u64);
        src.extend((0..catalog.bytes(id)).map(|i| (i * 5 + 1) as u8));
    }
    gpu.admit(&keys, &src, &at).expect("admit the pinned keys");
    gpu.admit_finish().expect("finish the pinned admission");
    assert_eq!(gpu.warm_start(&trace.warm).expect("warm start"), model.warm_start(&trace.warm), "warm start");
    assert_eq!(gpu.slots_in_use().expect("occupancy"), model.occupancy(), "warm occupancy");

    let widest_ranking = trace.steps.iter().map(|s| s.rows * s.stride).max().unwrap();
    let ids_buf = dev.allocate((max_rows * TOP_K * 4) as u64).expect("ids");
    let look_buf = dev.allocate((widest_ranking.max(1) * 4) as u64).expect("lookahead");
    let (mut pinned_hits, mut staged) = (0, 0);
    for (i, s) in trace.steps.iter().enumerate() {
        dev.copy_h2d(&ids_buf, 0, as_bytes(&s.ids)).expect("ids upload");
        if s.rows > 0 {
            dev.copy_h2d(&look_buf, 0, as_bytes(&s.lookahead)).expect("lookahead upload");
        }
        dev.synchronize().expect("uploads");
        let phase = if s.prefill { Phase::Prefill } else { Phase::Decode };
        let result = unsafe {
            if s.rows == 0 {
                gpu.step(u32::from(s.layer), phase, ptr(&ids_buf) as *const i32, s.tokens as u32, std::ptr::null(), std::ptr::null_mut())
            } else {
                gpu.step_ranked(
                    u32::from(s.layer),
                    phase,
                    ptr(&ids_buf) as *const i32,
                    s.tokens as u32,
                    ptr(&look_buf) as *const i32,
                    s.rows as u32,
                    s.stride as u32,
                    std::ptr::null_mut(),
                )
            }
        };
        if let Err(e) = result {
            gpu_profile::skip_or_fail(&format!("ignis_residency_step: {e}"));
            return None;
        }
        let report = gpu.last_report(u32::from(s.layer)).expect("report");
        let selected: Vec<u16> = s.ids.iter().map(|&e| e as u16).collect();
        // The model takes a lane's ranking without its holes, as the device's walk skips them.
        let lanes: Vec<Vec<u16>> = s
            .lookahead
            .chunks(s.stride.max(1))
            .map(|row| row.iter().filter(|&&e| e >= 0).map(|&e| e as u16).collect())
            .collect();
        let lane_refs: Vec<&[u16]> = lanes.iter().map(Vec::as_slice).collect();
        let step = if s.prefill { LayerStep::prefill(s.layer, &selected) } else { LayerStep::decode(s.layer, &selected) };
        let at = format!("recorded step {i} (layer {})", s.layer);
        let outcome = model.step(&step.lookahead(&lane_refs));
        if let Ok(o) = &outcome {
            staged += o.misses.iter().chain(&o.prefetches).filter(|&&(_, a)| a == Admission::Staging).count();
        }
        pinned_hits += assert_step_equal(&report, outcome, &pinned, &at);
        assert_eq!(gpu.slots_in_use().expect("occupancy"), model.occupancy(), "{at}: occupancy");
    }
    assert_counters_equal(&gpu, &model, "recorded trace");
    assert!(pinned_hits > 0, "the trace selected no pinned key: the replay proves nothing about pins");
    assert!(staged > 0, "the trace staged nothing: the replay proves nothing about the ring");
    Some((trace.steps.len(), pinned_hits, staged))
}

const LAYERS: u16 = 3;
const EXPERTS: u16 = 32;
const WIDTH: usize = 3;
// A chunk's own, narrower width: the device must take it from the same rankings.
const PREFILL_WIDTH: usize = 2;
const MAX_ROWS: usize = 8;
/// The random traces' seeds.
const SEEDS: u64 = 6;

/// One random trace's load: its catalog, the policy model pinned and
/// rebalancing as asked (not yet warm-started), the pinned projections, the
/// leaf's descriptor with its K map and pool offsets, and the warm start.
struct RandomLoad {
    catalog: ExpertCatalog,
    model: ResidencyModel,
    pinned: Vec<ProjectionId>,
    desc: ResidencyDesc,
    k2: Vec<u8>,
    offsets: Vec<u64>,
    warm: Vec<ProjectionId>,
}

/// Seed `seed`'s load, drawn from `rng`, which then draws its steps
/// ([`random_steps`]): a pinned hot set when `pin`, rebalancing when
/// `rebalance`, the staging ring lent as one to six slots a class when
/// `lend` (drawn last, so the other loads draw as before). Host arithmetic
/// alone.
fn random_load(seed: u64, pin: bool, rebalance: bool, lend: bool, solo: bool, rng: &mut Rng) -> RandomLoad {
    let record_bytes = [4096, 8192, 8192, 12288, 4096, 4096, 8192, 8192];
    let map = (0..usize::from(LAYERS) * usize::from(EXPERTS))
        .map(|_| (KBits::ALL[rng.below(4) as usize], KBits::ALL[rng.below(4) as usize]))
        .collect();
    let catalog = ExpertCatalog::new(LAYERS, EXPERTS, map, record_bytes).expect("catalog");
    // Up to 25 slots for about 24 projections a class: some classes start
    // with spare slots they can never fill, more of them once pinned keys
    // leave the LRU (which the leaf refused while rebalancing until
    // 2026-11-11).
    let capacity: [u32; 8] = std::array::from_fn(|_| 6 + rng.below(20) as u32);
    // Even seeds budget the decode steps, by their rows on two of the three (GitHub #306).
    let budget = (seed % 2 == 0).then(|| PrefetchBudget {
        one_row_bytes: 10_000 + rng.below(30_000),
        per_row_bytes: if seed == 0 { 0 } else { 2_000 + rng.below(10_000) },
    });
    let mut model = ResidencyModel::new(
        catalog.clone(),
        PolicyConfig { capacity, prefetch_width: WIDTH, prefill_prefetch_width: PREFILL_WIDTH, prefetch_budget: budget },
    );
    // The pinned hot set: the routing's favourite experts (it picks ids
    // under 12 two times in three) whole, and a few projections alone.
    let mut pinned = Vec::new();
    if pin {
        for l in 0..LAYERS {
            for e in 0..2u16 {
                pinned.extend(Projection::ALL.map(|p| ProjectionId::new(l, e, p)));
            }
        }
        for _ in 0..4 {
            let layer = rng.below(u64::from(LAYERS)) as u16;
            let expert = 2 + rng.below(u64::from(EXPERTS) - 2) as u16;
            let id = ProjectionId::new(layer, expert, Projection::ALL[rng.below(2) as usize]);
            if !pinned.contains(&id) {
                pinned.push(id);
            }
        }
    }
    assert_eq!(model.pin(&pinned), pinned.len(), "seed {seed}");
    // Extents of three 4 KiB slots, one 8 KiB slot (a third of it left
    // over) or one 12 KiB slot, so an extent is cut again with waste; a
    // check every second round, a ratio of 1 and a class minimum of 4,
    // so extents move often; odd seeds a 5-round period; every third seed a
    // floor of 0.4 of an extent's bytes, which one ghost hit of 4 KiB does
    // not reach.
    let settings = rebalance.then(|| Rebalance {
        period_rounds: if seed % 2 == 0 { 2 } else { 5 },
        extent_bytes: 12288,
        ratio_permille: 1000,
        min_gain_permille: if seed % 3 == 0 { 400 } else { 0 },
        min_slots: 4,
    });
    if let Some(settings) = settings {
        model.set_rebalance(settings).expect("rebalance");
    }
    // Lent extents of one or two slots (8 KiB), so a hand-back copies out
    // extent after extent; a class near its projections is lent fewer.
    let lent = lend.then(|| Lend { slots: std::array::from_fn(|_| 1 + rng.below(6) as u32) });
    if let Some(lent) = lent {
        model.set_lend(lent).expect("lend");
    }
    // GitHub #934: the solo read's loan, one to four slots a class of its own
    // (drawn after the ring's, so the other loads draw as before).
    let loan = (solo && lend).then(|| Lend { slots: std::array::from_fn(|_| 1 + rng.below(4) as u32) });
    if let Some(loan) = loan {
        model.set_solo_lend(loan).expect("the loan");
    }
    let (k2, offsets, pool_bytes) = device::packed_layout_without(&catalog, |id| pinned.contains(&id));
    let heaviest = (0..LAYERS).map(|l| catalog.layer_bytes(l)).max().unwrap();
    let (one_row, per_row) = device::budget_words(budget);
    let desc = ResidencyDesc {
        layers: u32::from(LAYERS),
        experts: u32::from(EXPERTS),
        capacity,
        record_bytes,
        max_tokens: MAX_ROWS as u32,
        lookahead_width: WIDTH as u32,
        prefill_lookahead_width: PREFILL_WIDTH as u32,
        top_k: TOP_K as u32,
        prefetch_budget_one_row_bytes: one_row,
        prefetch_budget_per_row_bytes: per_row,
        staging_half_bytes: heaviest,
        host_pool_bytes: pool_bytes,
        copy_blocks: 4,
        report: 1,
        pinned: model.pinned_counts(),
        rebalance: RebalanceDesc::new(settings, &catalog, model.pinned_counts()),
        lend: LendDesc::new(lent, 8192),
        // GitHub #934: the solo read's block before the ring, its loan its
        // lent slots' bytes; a narrow part the lent slots never reach before it.
        solo_narrow_bytes: if solo { 4096 } else { 0 },
        solo_lent_bytes: loan.map_or(0, |l| l.bytes(&catalog).div_ceil(256) * 256),
        solo_lent_slots: loan.unwrap_or_default().slots,
    };
    let warm: Vec<ProjectionId> = (0..6u16)
        .flat_map(|e| (0..LAYERS).map(move |l| (l, e)))
        .flat_map(|(l, e)| Projection::ALL.map(|p| ProjectionId::new(l, e, p)))
        .collect();
    RandomLoad { catalog, model, pinned, desc, k2, offsets, warm }
}

/// What the device is handed as a random step's lookahead.
enum Ahead {
    /// The last layer looks ahead at nothing.
    None,
    /// The next router's logits, `[rows][EXPERTS]`, which the device ranks.
    Logits(Vec<f32>),
    /// Ranked rows of `WIDTH + 1`, `-1` a hole.
    Ranked(Vec<i32>),
}

/// One layer step of a random trace: the selection the device is handed, the
/// lanes the policy model takes, and the device's lookahead.
struct RandomStep {
    round: usize,
    layer: u16,
    prefill: bool,
    rows: usize,
    ids: Vec<i32>,
    lanes: Vec<Vec<u16>>,
    ahead: Ahead,
}

/// A random trace's 30 rounds, drawn from `rng` after its load.
fn random_steps(rng: &mut Rng) -> Vec<RandomStep> {
    let mut steps = Vec::new();
    for round in 0..30 {
        let prefill = round % 4 == 3;
        let rows = if prefill { 4 + rng.below(5) as usize } else { 1 + rng.below(3) as usize };
        // Now and then a forward restarted at a layer: the same layer twice in a row.
        let mut order = Vec::new();
        for layer in 0..LAYERS {
            order.push(layer);
            if rng.below(8) == 0 {
                order.push(layer);
            }
        }
        for layer in order {
            let mut ids = Vec::with_capacity(rows * TOP_K);
            for _ in 0..rows {
                let mut row: Vec<u16> = Vec::new();
                while row.len() < TOP_K {
                    let e = if rng.below(3) == 0 { rng.below(u64::from(EXPERTS)) } else { rng.below(12) } as u16;
                    if !row.contains(&e) {
                        row.push(e);
                    }
                }
                ids.extend(row.iter().map(|&e| i32::from(e)));
            }
            let last = layer + 1 == LAYERS;
            let by_logits = rng.below(2) == 0;
            // The CPU model's lanes, and what the device is given.
            let (lanes, ahead) = if last {
                (Vec::new(), Ahead::None)
            } else if by_logits {
                // A few distinct values, so BF16 ties are common.
                let logits: Vec<f32> = (0..rows * usize::from(EXPERTS))
                    .map(|_| (rng.below(9) as f32 - 4.0) * 0.375 + (rng.below(3) as f32) * 1e-4)
                    .collect();
                let lanes = logits.chunks(usize::from(EXPERTS)).map(|row| rank(row, WIDTH)).collect();
                (lanes, Ahead::Logits(logits))
            } else {
                let stride = WIDTH + 1;
                let mut raw = vec![-1i32; rows * stride];
                let mut lanes = Vec::new();
                for r in 0..rows {
                    let mut lane = Vec::new();
                    for j in 0..stride {
                        if rng.below(6) == 0 {
                            continue; // a hole
                        }
                        let e = rng.below(u64::from(EXPERTS)) as u16;
                        raw[r * stride + j] = i32::from(e);
                        lane.push(e);
                    }
                    lanes.push(lane);
                }
                (lanes, Ahead::Ranked(raw))
            };
            steps.push(RandomStep { round, layer, prefill, rows, ids, lanes, ahead });
        }
    }
    steps
}

/// The policy model's outcome of a random step.
fn model_step(model: &mut ResidencyModel, s: &RandomStep) -> Result<StepOutcome, StepError> {
    let selected: Vec<u16> = s.ids.iter().map(|&e| e as u16).collect();
    let lane_refs: Vec<&[u16]> = s.lanes.iter().map(Vec::as_slice).collect();
    let step = if s.prefill { LayerStep::prefill(s.layer, &selected) } else { LayerStep::decode(s.layer, &selected) };
    model.step(&step.lookahead(&lane_refs))
}

/// The random traces' host side, no GPU: every load's descriptor passes the
/// leaf's descriptor checks (`ignis_residency_plan_bytes`, which `create`
/// runs first: the check the rebalancing replay once failed under the GPU
/// profile, on a class that starts with more LRU slots than projections
/// outside the pinned hot set) and the K-map checks `create` makes before it
/// allocates; and the policy model alone, on the same steps, hits pinned keys
/// and moves extents, from such a class among others, as the device replays
/// require at their end.
#[test]
fn the_random_traces_load_and_replay_on_the_host() {
    let combos = [(false, false, false), (true, false, false), (false, true, false), (true, true, false)];
    let lending = [(false, false, true), (true, false, true), (false, true, true), (true, true, true)];
    // GitHub #934: and lending with the solo read's block before the ring.
    let lending = lending.map(|(pin, rebalance, lend)| [(pin, rebalance, lend, false), (pin, rebalance, lend, true)]).concat();
    for (pin, rebalance, lend, solo) in combos.map(|(pin, rebalance, lend)| (pin, rebalance, lend, false)).into_iter().chain(lending) {
        let (mut pinned_hits, mut transfers, mut spare, mut spare_given) = (0, 0, 0, 0);
        let (mut lends, mut hand_back_evictions, mut capped) = (0, 0, 0);
        for seed in 0..SEEDS {
            let at = format!("seed {seed} (pinned: {pin}, rebalancing: {rebalance}, lending: {lend})");
            let mut rng = Rng(1000 + seed);
            let RandomLoad { mut model, pinned, desc, k2, offsets, warm, .. } = random_load(seed, pin, rebalance, lend, solo, &mut rng);
            device::plan_bytes(&desc).unwrap_or_else(|e| panic!("{at}: {e}"));
            // create's checks against the K map, counted as create counts
            // them before it allocates: a key with no host copy per pinned
            // slot, and no class allowed more LRU slots than its projections
            // outside the pinned hot set.
            let (mut per_class, mut marked) = ([0u32; 8], [0u32; 8]);
            for (key, (&k, &offset)) in k2.iter().zip(&offsets).enumerate() {
                let c = (key % 2) * 4 + match k { 4 => 0, 5 => 1, 6 => 2, _ => 3 };
                per_class[c] += 1;
                marked[c] += u32::from(offset == device::NO_HOST_COPY);
            }
            assert_eq!(marked, desc.pinned, "{at}");
            let max_slots = desc.rebalance.max_slots;
            if rebalance {
                assert_eq!(max_slots, std::array::from_fn::<u32, 8, _>(|c| per_class[c] - marked[c]), "{at}");
                spare += (0..8).filter(|&c| desc.capacity[c] > max_slots[c]).count();
            }
            // The descriptor carries the model's lent slots (all 0 without lending).
            assert_eq!(desc.lend.slots, model.lend_settings().unwrap_or_default().slots, "{at}");
            assert_eq!(desc.solo_lent_slots, model.solo_lend_settings().unwrap_or_default().slots, "{at}");
            model.warm_start(&warm);
            if solo {
                lends += usize::from(!model.lend_solo().iter().all(|&n| n == 0));
            }
            let mut schedule = LendSchedule::new(1);
            let mut round = usize::MAX;
            for s in random_steps(&mut rng) {
                if solo && s.round != round {
                    match solo_op(&mut model, s.round) {
                        Some(LendOp::HandBack(evicted)) => hand_back_evictions += evicted.len(),
                        Some(LendOp::Lend(_)) => lends += 1,
                        None => {}
                    }
                }
                if lend && s.round != round {
                    match lend_or_hand_back(&mut model, &mut schedule, s.prefill) {
                        Some(LendOp::Lend(gained)) => {
                            lends += 1;
                            capped += usize::from(gained != model.lend_settings().expect("lending").slots);
                        }
                        Some(LendOp::HandBack(evicted)) => hand_back_evictions += evicted.len(),
                        None => {}
                    }
                }
                round = s.round;
                let before = model.capacity();
                match model_step(&mut model, &s) {
                    Ok(o) => {
                        pinned_hits += o.hits.iter().filter(|id| pinned.contains(id)).count();
                        if let Some(t) = o.transfer {
                            spare_given += usize::from(before[t.from.index()] > max_slots[t.from.index()]);
                        }
                    }
                    Err(StepError::NoEvictableSlot { .. }) => {}
                    Err(e) => panic!("{at}: {e}"),
                }
            }
            transfers += model.transfers();
        }
        assert_eq!(pinned_hits > 0, pin, "pinned: {pin}, rebalancing: {rebalance}: {pinned_hits} pinned hits");
        assert_eq!(transfers > 0, rebalance, "pinned: {pin}, rebalancing: {rebalance}: {transfers} extents moved");
        if rebalance {
            assert!(spare > 0 && spare_given > 0, "pinned: {pin}: {spare} classes start with spare slots, {spare_given} extents given from one");
        }
        // A lending replay must lend, hand back with evictions, and meet a
        // class it cannot lend all its slots to, or it says nothing of them.
        if lend {
            assert!(lends > 10 && hand_back_evictions > 0 && capped > 0, "pinned: {pin}, rebalancing: {rebalance}: {lends} lends, {hand_back_evictions} evicted, {capped} capped");
        }
    }
}

/// What [`lend_or_hand_back`] did.
enum LendOp {
    /// The slots each class gained.
    Lend([u32; KClass::COUNT]),
    /// The hand-back's evictions.
    HandBack(Vec<ProjectionId>),
}

/// The random traces' lending, at the first step of a round: a hand-back
/// before a prefill round when lent, a lend before a decode round once one
/// has run since the last prefill (`schedule` after one round).
fn lend_or_hand_back(model: &mut ResidencyModel, schedule: &mut LendSchedule, prefill: bool) -> Option<LendOp> {
    if prefill {
        schedule.prefill().then(|| LendOp::HandBack(model.hand_back().evictions))
    } else {
        schedule.round().then(|| LendOp::Lend(model.lend()))
    }
}

/// GitHub #934: whether the random traces' round `round` is a prefill
/// ([`random_steps`]: every fourth) read as a span wider than the chunk
/// (rounds 3, 11, 19, 27), which takes the solo read's loan; the others
/// (7, 15, 23) read at the chunk, which leaves it lent.
fn wide(round: usize) -> bool {
    round % 4 == 3 && (round / 4) % 2 == 0
}

/// GitHub #934: the random traces' solo read's loan, at the first step of a
/// round, before the ring's [`lend_or_hand_back`]: lent again after a wide
/// round (the program gives it back when the span ends), its hand-back
/// before one (the program's take) -- the ring's hand-back runs after it,
/// so the loan goes back with the ring still lent, as it may on the device.
fn solo_op(model: &mut ResidencyModel, round: usize) -> Option<LendOp> {
    if wide(round) {
        Some(LendOp::HandBack(model.hand_back_solo().evictions))
    } else if round > 0 && wide(round - 1) {
        Some(LendOp::Lend(model.lend_solo()))
    } else {
        None
    }
}

/// Random traces through the device and the policy model, step for step,
/// with a pinned hot set when `pin`, rebalancing when `rebalance`, and the
/// staging ring lent and handed back between rounds when `lend`; the host
/// mirror's LRU slots per class and extents moved after every step, which
/// the device writes at a transfer, a lend and a hand-back and at no other
/// step (ADR 0107). With `solo` (GitHub #934), the lent slots are cut from
/// the solo read's loan before the ring: the device steps the same, its block
/// is where the descriptor says, and the loan is the program's to take
/// (`take_solo`) only once a hand-back has run. The steps run, or `None` on a
/// skip.
fn replay_random_traces(pin: bool, rebalance: bool, lend: bool, solo: bool) -> Option<usize> {
    let mut dev = match CudaDevice::create(0) {
        Ok(d) => d,
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("no CUDA device: {e}"));
            return None;
        }
    };
    let ids_buf = dev.allocate((MAX_ROWS * TOP_K * 4) as u64).expect("ids");
    let look_buf = dev.allocate((MAX_ROWS * usize::from(EXPERTS) * 4) as u64).expect("lookahead");
    let (mut steps_run, mut pinned_hits, mut transfers, mut hand_backs, mut solo_takes) = (0, 0, 0, 0, 0);

    for seed in 0..SEEDS {
        let mut rng = Rng(1000 + seed);
        let RandomLoad { catalog, mut model, pinned, desc, k2, offsets, warm } =
            random_load(seed, pin, rebalance, lend, solo, &mut rng);
        let mut gpu = match DeviceResidency::new(&desc, &k2, &offsets) {
            Ok(g) => g,
            Err(e) => {
            gpu_profile::skip_or_fail(&format!("ignis_residency_create: {e}"));
            return None;
        }
        };
        for (i, b) in gpu.host_pool_mut().expect("host pool").iter_mut().enumerate() {
            *b = (i * 7 + 3) as u8;
        }
        if solo {
            // The block: its narrow part, then the loan, then the ring the layout names.
            let (base, narrow, wide) = gpu.solo_block().expect("the solo read's block");
            assert_eq!((narrow, wide), (desc.solo_narrow_bytes, desc.solo_narrow_bytes + desc.solo_lent_bytes), "seed {seed}");
            let ring = gpu.layout().expect("layout").ring;
            assert_eq!(ring as usize, base as usize + wide as usize, "seed {seed}: the ring follows the loan");
            gpu.take_solo(std::ptr::null_mut()).expect("nothing lent: the take hands nothing back");
        } else {
            assert!(gpu.solo_block().is_err_and(|e| e.contains("no solo")), "seed {seed}: no block");
        }
        if !pinned.is_empty() {
            // The pinned records, from a buffer of their own: the pool has no copy.
            let keys: Vec<u32> = pinned.iter().map(|&id| device::key(EXPERTS, id)).collect();
            let (mut src, mut at) = (Vec::new(), Vec::new());
            for &id in &pinned {
                at.push(src.len() as u64);
                src.extend((0..catalog.bytes(id)).map(|i| (i * 5 + 1) as u8));
            }
            gpu.admit(&keys, &src, &at).expect("admit the pinned keys");
            gpu.admit_finish().expect("finish the pinned admission");
        }
        assert_eq!(gpu.warm_start(&warm).expect("warm start"), model.warm_start(&warm), "seed {seed}");
        assert_eq!(gpu.slots_in_use().expect("occupancy"), model.occupancy(), "seed {seed}: warm occupancy");
        // The host mirror, its split and lending's totals overwritten with
        // marks the device never writes: only a transfer writes the split and
        // the count, only a lend and a hand-back the split and lending's
        // totals (ADR 0107).
        let mirror = Arc::new(ResidencyMirror::new());
        gpu.mirror(Arc::clone(&mirror)).expect("mirror");
        assert_eq!((mirror.slots_capacity(), mirror.transfers()), (model.capacity(), 0), "seed {seed}: the mirror at load");
        assert_eq!(mirror.lending(), LendingCounters::default(), "seed {seed}: nothing lent at load");
        let mark: [u32; KClass::COUNT] = std::array::from_fn(|c| 0xdead_0000 + c as u32);
        mirror.store_capacity(&mark, 0);
        let mut lending_mark = LendingCounters { lent_bytes: 0xdead, lends: 0xdead, hand_backs: 0xdead, ..LendingCounters::default() };
        mirror.store_lending(&lending_mark);

        let mut schedule = LendSchedule::new(1);
        let mut round = usize::MAX;
        // Whether a lend or a hand-back has written the mirror's split.
        let mut lent_once = false;
        // GitHub #934: the solo read's loan lent from the start, as the program lends it at load.
        if solo {
            model.lend_solo();
            if let Err(e) = gpu.lend_solo(std::ptr::null_mut()) {
                gpu_profile::skip_or_fail(&format!("seed {seed}: lend the solo read's loan: {e}"));
                return None;
            }
            lent_once = true;
            lending_mark = assert_lent_equal(&gpu, &model, &mirror, &catalog, &format!("seed {seed}: the loan lent at load"));
        }
        for s in random_steps(&mut rng) {
            // GitHub #934: the loan taken before a wide prefill round, the ring possibly still lent,
            // and lent again before the round after it.
            if solo && s.round != round {
                let at = format!("seed {seed} before round {}, the solo read's loan", s.round);
                let op = solo_op(&mut model, s.round);
                let done = match &op {
                    Some(LendOp::Lend(_)) => gpu.lend_solo(std::ptr::null_mut()),
                    Some(LendOp::HandBack(_)) => gpu.take_solo(std::ptr::null_mut()),
                    None => Ok(()),
                };
                if let Err(e) = done {
                    gpu_profile::skip_or_fail(&format!("{at}: lend or take: {e}"));
                    return None;
                }
                if let Some(LendOp::HandBack(evicted)) = &op {
                    let report = gpu.last_report(0).expect("the take's report");
                    assert_eq!(&report.evictions, evicted, "{at}: the take's evictions");
                    solo_takes += 1;
                }
                if op.is_some() {
                    lending_mark = assert_lent_equal(&gpu, &model, &mirror, &catalog, &at);
                }
            }
            if lend && s.round != round {
                let at = format!("seed {seed} before round {}", s.round);
                let op = lend_or_hand_back(&mut model, &mut schedule, s.prefill);
                if let Some(LendOp::HandBack(_)) = &op {
                    // Still lent: the device refuses a prefill step, as the model
                    // does, and the checks after the hand-back see it changed nothing.
                    let ids = ptr(&ids_buf) as *const i32;
                    let refused = unsafe { gpu.step(0, Phase::Prefill, ids, 1, std::ptr::null(), std::ptr::null_mut()) };
                    assert!(refused.as_ref().is_err_and(|e| e.contains("lent")), "{at}: a prefill step while lent: {refused:?}");
                }
                let done = match &op {
                    Some(LendOp::Lend(_)) => gpu.lend(std::ptr::null_mut()),
                    Some(LendOp::HandBack(_)) => gpu.hand_back(std::ptr::null_mut()),
                    None => Ok(()),
                };
                if let Err(e) = done {
                    gpu_profile::skip_or_fail(&format!("{at}: lend or hand back: {e}"));
                    return None;
                }
                if let Some(LendOp::HandBack(evicted)) = &op {
                    let report = gpu.last_report(0).expect("the hand-back's report");
                    assert_eq!(&report.evictions, evicted, "{at}: the hand-back's evictions");
                    hand_backs += 1;
                }
                if op.is_some() {
                    lent_once = true;
                    lending_mark = assert_lent_equal(&gpu, &model, &mirror, &catalog, &at);
                }
            }
            round = s.round;
            let (layer, rows) = (s.layer, s.rows);
            dev.copy_h2d(&ids_buf, 0, as_bytes(&s.ids)).expect("ids upload");
            match &s.ahead {
                Ahead::None => {}
                Ahead::Logits(logits) => dev.copy_h2d(&look_buf, 0, as_bytes(logits)).expect("logits upload"),
                Ahead::Ranked(raw) => dev.copy_h2d(&look_buf, 0, as_bytes(raw)).expect("lookahead upload"),
            }
            dev.synchronize().expect("uploads");
            let phase = if s.prefill { Phase::Prefill } else { Phase::Decode };
            let result = unsafe {
                match &s.ahead {
                    Ahead::None => {
                        gpu.step(u32::from(layer), phase, ptr(&ids_buf) as *const i32, rows as u32, std::ptr::null(), std::ptr::null_mut())
                    }
                    Ahead::Logits(_) => gpu.step(
                        u32::from(layer),
                        phase,
                        ptr(&ids_buf) as *const i32,
                        rows as u32,
                        ptr(&look_buf) as *const f32,
                        std::ptr::null_mut(),
                    ),
                    Ahead::Ranked(_) => gpu.step_ranked(
                        u32::from(layer),
                        phase,
                        ptr(&ids_buf) as *const i32,
                        rows as u32,
                        ptr(&look_buf) as *const i32,
                        rows as u32,
                        (WIDTH + 1) as u32,
                        std::ptr::null_mut(),
                    ),
                }
            };
            if let Err(e) = result {
                gpu_profile::skip_or_fail(&format!("ignis_residency_step: {e}"));
                return None;
            }
            let report = gpu.last_report(u32::from(layer)).expect("report");
            let at = format!("seed {seed} round {} layer {layer}", s.round);
            pinned_hits += assert_step_equal(&report, model_step(&mut model, &s), &pinned, &at);
            assert_eq!(gpu.slots_in_use().expect("occupancy"), model.occupancy(), "{at}: occupancy");
            let (capacity, moved) = gpu.capacity().expect("capacity");
            assert_eq!(capacity, model.capacity(), "{at}: LRU slots per class");
            assert_eq!(moved, model.transfers(), "{at}: extents moved");
            let mirrored = if moved == 0 && !lent_once { (mark, 0) } else { (capacity, moved) };
            assert_eq!((mirror.slots_capacity(), mirror.transfers()), mirrored, "{at}: the mirror's split and transfers");
            assert_eq!(mirror.lending(), lending_mark, "{at}: a step writes none of lending's totals");
            steps_run += 1;
        }
        assert_counters_equal(&gpu, &model, &format!("seed {seed}"));
        transfers += model.transfers();
    }
    // The pinned replay must select its pinned keys, or it says nothing about them.
    assert_eq!(pinned_hits > 0, pin, "{pinned_hits} pinned hits");
    // A rebalancing replay must move extents, or it says nothing about them.
    assert_eq!(transfers > 0, rebalance, "{transfers} extents moved");
    // A lending replay must hand back, or it says nothing about it; one with the loan, take it.
    assert_eq!(hand_backs > 0, lend, "{hand_backs} hand-backs");
    assert_eq!(solo_takes > 0, solo, "{solo_takes} takes of the solo read's loan");
    Some(steps_run)
}

/// After a lend or a hand-back on the device and in the model, the ring's or
/// the loan's: the lent and LRU slots per class and the slots in use agree,
/// and the mirror holds the split, the slots in use and lending's totals,
/// which a lend and a hand-back write (ADR 0107). Returns lending's totals,
/// which no step writes after it.
fn assert_lent_equal(
    gpu: &DeviceResidency,
    model: &ResidencyModel,
    mirror: &ResidencyMirror,
    catalog: &ExpertCatalog,
    at: &str,
) -> LendingCounters {
    assert_eq!(gpu.lending().expect("lending").lent, model.lent_slots(), "{at}: lent slots per class");
    assert_eq!(gpu.capacity().expect("capacity").0, model.capacity(), "{at}: LRU slots per class");
    assert_eq!(gpu.slots_in_use().expect("occupancy"), model.occupancy(), "{at}: occupancy");
    assert_eq!(mirror.slots_capacity(), model.capacity(), "{at}: the mirror's split");
    assert_eq!(mirror.slots_in_use(), model.occupancy(), "{at}: the mirror's slots in use");
    let lending = mirror.lending();
    let lent_bytes: u64 = model.lent_slots().iter().zip(KClass::ALL).map(|(&n, c)| u64::from(n) * catalog.slot_bytes(c)).sum();
    assert_eq!(lending.lent_bytes, lent_bytes, "{at}: the mirror's lent bytes");
    let counts = LendCounts { lends: lending.lends, hand_backs: lending.hand_backs };
    assert_eq!(counts, model.lend_counts(), "{at}: the mirror's lends and hand-backs");
    lending
}

// ---------------------------------------------------------------------------
// A report list past its 4 x experts entries (review of 2026-11-11): a
// rebalance can evict a whole extent of more slots than a step's report
// keeps. The report is the tests' (production loads keep none); the leaf
// counts every eviction and `ignis_residency_last_report` refuses the count
// by name instead of copying the next list's words as this one's.

const OVERFLOW_LAYERS: u16 = 16;
const OVERFLOW_EXPERTS: u16 = 4;

/// Experts 0 and 1 at K = 2, 2 and 3 with gate/up at K = 3, every record
/// 4 KiB: the K = 2 gate/up pool 4 slots, the K = 3 one 34 (two spare) warm
/// with its 32 projections, down 64 slots for its 64. Extents of 32 slots;
/// a check every second round, one slot kept: the round that moves the K = 3
/// pool's 32-slot extent evicts 30 of its projections at once, past the 16
/// entries a list keeps at four experts.
fn overflow_load() -> RandomLoad {
    let map = (0..usize::from(OVERFLOW_LAYERS) * usize::from(OVERFLOW_EXPERTS))
        .map(|i| if i % 4 < 2 { (KBits::K2, KBits::K2) } else { (KBits::K3, KBits::K2) })
        .collect();
    let record_bytes = [4096; 8];
    let catalog = ExpertCatalog::new(OVERFLOW_LAYERS, OVERFLOW_EXPERTS, map, record_bytes).expect("catalog");
    let capacity = [4, 0, 34, 0, 64, 0, 0, 0];
    let mut model = ResidencyModel::new(catalog.clone(), PolicyConfig { capacity, prefetch_width: 0, prefill_prefetch_width: 0, prefetch_budget: None });
    let settings = Rebalance { period_rounds: 2, extent_bytes: 32 * 4096, ratio_permille: 1000, min_gain_permille: 0, min_slots: 1 };
    model.set_rebalance(settings).expect("rebalance");
    let (k2, offsets, pool_bytes) = device::packed_layout(&catalog);
    let desc = ResidencyDesc {
        layers: u32::from(OVERFLOW_LAYERS),
        experts: u32::from(OVERFLOW_EXPERTS),
        capacity,
        record_bytes,
        max_tokens: 1,
        lookahead_width: 0,
        prefill_lookahead_width: 0,
        top_k: TOP_K as u32,
        prefetch_budget_one_row_bytes: NO_BUDGET,
        prefetch_budget_per_row_bytes: 0,
        staging_half_bytes: 4096 * 8,
        host_pool_bytes: pool_bytes,
        copy_blocks: 4,
        report: 1,
        pinned: [0; 8],
        rebalance: RebalanceDesc::new(Some(settings), &catalog, [0; 8]),
        lend: LendDesc::OFF,
        solo_narrow_bytes: 0,
        solo_lent_bytes: 0,
        solo_lent_slots: [0; 8],
    };
    let warm = (0..OVERFLOW_LAYERS).flat_map(|l| [2, 3].map(|e| (l, e))).flat_map(|(l, e)| Projection::ALL.map(|p| ProjectionId::new(l, e, p))).collect();
    RandomLoad { catalog, model, pinned: Vec::new(), desc, k2, offsets, warm }
}

/// Three rounds of one lane selecting experts 0 and 1 at every layer, then
/// the fourth round's step of layer 0: the K = 2 gate/up pool misses its way
/// through 32 projections in 4 slots, and the fourth round's check moves the
/// idle K = 3 pool's extent to it.
fn overflow_steps() -> Vec<RandomStep> {
    let step = |round: usize, layer: u16| RandomStep {
        round,
        layer,
        prefill: false,
        rows: 1,
        ids: (0..TOP_K as i32).map(|i| i % 2).collect(),
        lanes: Vec::new(),
        ahead: Ahead::None,
    };
    let mut steps: Vec<RandomStep> = (0..3).flat_map(|round| (0..OVERFLOW_LAYERS).map(move |layer| step(round, layer))).collect();
    steps.push(step(3, 0));
    steps
}

/// The overflow's host side, no GPU: the leaf takes the descriptor, and the
/// policy model's last step, the round-4 check, moves the K = 3 pool's
/// extent and evicts more projections than a report list keeps.
#[test]
fn a_transfer_can_evict_more_than_a_report_list_keeps() {
    let RandomLoad { mut model, desc, warm, .. } = overflow_load();
    device::plan_bytes(&desc).expect("the leaf takes the descriptor");
    assert_eq!(model.warm_start(&warm), 64);
    let steps = overflow_steps();
    let (last, before) = steps.split_last().expect("steps");
    for s in before {
        assert_eq!(model_step(&mut model, s).expect("step").transfer, None, "round {} layer {}", s.round, s.layer);
    }
    let out = model_step(&mut model, last).expect("the check");
    let t = out.transfer.expect("the round-4 check moves an extent");
    assert_eq!((t.from.index(), t.to.index(), t.from_slots), (2, 0, 32));
    assert_eq!(out.evictions.len(), 30, "the K = 3 pool's 32 projections less the 2 slots it keeps");
    assert!(out.evictions.len() > 4 * usize::from(OVERFLOW_EXPERTS));
}

/// The overflow on the device: every step before the check equals the
/// model's, and the check's report, whose eviction list counts 30 entries
/// for the 16 the leaf keeps, is refused by name.
#[test]
#[ignore = "GPU: run under scripts/gpu-profile.ps1"]
fn a_report_list_past_its_entries_is_refused_by_name() {
    let mut dev = match CudaDevice::create(0) {
        Ok(d) => d,
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("no CUDA device: {e}"));
            return;
        }
    };
    let ids_buf = dev.allocate((TOP_K * 4) as u64).expect("ids");
    let RandomLoad { mut model, desc, k2, offsets, warm, .. } = overflow_load();
    let mut gpu = match DeviceResidency::new(&desc, &k2, &offsets) {
        Ok(g) => g,
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("ignis_residency_create: {e}"));
            return;
        }
    };
    assert_eq!(gpu.warm_start(&warm).expect("warm start"), model.warm_start(&warm));
    let steps = overflow_steps();
    for (i, s) in steps.iter().enumerate() {
        dev.copy_h2d(&ids_buf, 0, as_bytes(&s.ids)).expect("ids upload");
        dev.synchronize().expect("upload");
        let result = unsafe {
            gpu.step(u32::from(s.layer), Phase::Decode, ptr(&ids_buf) as *const i32, 1, std::ptr::null(), std::ptr::null_mut())
        };
        if let Err(e) = result {
            gpu_profile::skip_or_fail(&format!("ignis_residency_step: {e}"));
            return;
        }
        let outcome = model_step(&mut model, s);
        let at = format!("round {} layer {}", s.round, s.layer);
        if i + 1 < steps.len() {
            assert_step_equal(&gpu.last_report(u32::from(s.layer)).expect("report"), outcome, &[], &at);
            continue;
        }
        let refused = gpu.last_report(0).expect_err("an eviction list past its 16 entries");
        assert!(refused.contains("past the 16 (4 x experts) it keeps"), "{refused}");
        assert_eq!(gpu.capacity().expect("capacity"), (model.capacity(), 1), "{at}: the move itself stands");
    }
}

// ---------------------------------------------------------------------------
// Rebalancing at production sizes (review of 2026-11-11): the random traces'
// pools hold 6 to 25 slots a class and a handful of extents, so the leaf's
// loops that stride by its 1024 threads (the donor's shift, the eviction
// threshold's search, the extent's pick) never ran past one stride. This
// load has Flash-Next's 48 layers of 512 experts at its record sizes over
// 256, classes of thousands of slots, more than 1024 extents of 10 to 40
// slots, and the shipped rebalancing but for the extent: 16 rounds, a ratio
// of 3, a floor of 0.1.

const PROD_LAYERS: u16 = 48;
const PROD_EXPERTS: u16 = 512;
const PROD_WIDTH: usize = 8;
const PROD_PREFILL_WIDTH: usize = 4;
const PROD_PREFILL_ROWS: usize = 32;
const PROD_ROUNDS: usize = 480;
/// Flash-Next's record bytes over 256, multiples of 16 as the copies need.
const PROD_RECORD_BYTES: [u64; 8] = [3232, 4032, 4832, 6432, 1632, 2032, 2432, 3232];
/// 10 (gate/up at K = 4) to 40 (down at K = 2) slots an extent.
const PROD_EXTENT_BYTES: u64 = 64 << 10;
/// `vram.expert_rebalance_min_gain`'s default, in thousandths.
const PROD_MIN_GAIN_PERMILLE: u32 = 100;

/// The production-shaped load, rebalancing with a floor of
/// `min_gain_permille`: a K map drawn as the converter spends its bits
/// (gate/up mostly at K = 2 to 3, at K = 4 on one expert of half the layers;
/// down 40% at K = 2, 20% at 2.5, 30% at 3, 10% at 4), 55% of every class's
/// projections in its pool, the prefetch budget over 256 too, three lanes'
/// class minimum, and a warm start of every layer's 64 lowest experts.
fn production_load(min_gain_permille: u32) -> RandomLoad {
    let mut rng = Rng(0x5eed_2026_1111);
    let map = (0..usize::from(PROD_LAYERS) * usize::from(PROD_EXPERTS))
        .map(|i| {
            let (layer, expert) = (i / usize::from(PROD_EXPERTS), i % usize::from(PROD_EXPERTS));
            let gate_up = match rng.below(10) {
                _ if expert == 7 && layer < 24 => KBits::K4,
                0..=3 => KBits::K2,
                4..=6 => KBits::K2_5,
                _ => KBits::K3,
            };
            (gate_up, KBits::ALL[[0, 0, 0, 0, 1, 1, 2, 2, 2, 3][rng.below(10) as usize]])
        })
        .collect();
    let catalog = ExpertCatalog::new(PROD_LAYERS, PROD_EXPERTS, map, PROD_RECORD_BYTES).expect("catalog");
    let counts = catalog.class_counts();
    let capacity: [u32; 8] = std::array::from_fn(|c| (counts[c] * 55 / 100) as u32);
    let budget = default_prefetch_budget();
    let budget = PrefetchBudget { one_row_bytes: budget.one_row_bytes / 256, per_row_bytes: budget.per_row_bytes / 256 };
    let mut model = ResidencyModel::new(
        catalog.clone(),
        PolicyConfig { capacity, prefetch_width: PROD_WIDTH, prefill_prefetch_width: PROD_PREFILL_WIDTH, prefetch_budget: Some(budget) },
    );
    let settings = Rebalance {
        period_rounds: 16,
        extent_bytes: PROD_EXTENT_BYTES,
        ratio_permille: 3000,
        min_gain_permille,
        min_slots: min_slots_per_class(3, TOP_K as u32, PROD_WIDTH as u32),
    };
    model.set_rebalance(settings).expect("rebalance");
    let (k2, offsets, pool_bytes) = device::packed_layout(&catalog);
    let heaviest = (0..PROD_LAYERS).map(|l| catalog.layer_bytes(l)).max().unwrap();
    let (one_row, per_row) = device::budget_words(Some(budget));
    let desc = ResidencyDesc {
        layers: u32::from(PROD_LAYERS),
        experts: u32::from(PROD_EXPERTS),
        capacity,
        record_bytes: PROD_RECORD_BYTES,
        max_tokens: PROD_PREFILL_ROWS as u32,
        lookahead_width: PROD_WIDTH as u32,
        prefill_lookahead_width: PROD_PREFILL_WIDTH as u32,
        top_k: TOP_K as u32,
        prefetch_budget_one_row_bytes: one_row,
        prefetch_budget_per_row_bytes: per_row,
        staging_half_bytes: heaviest,
        host_pool_bytes: pool_bytes,
        copy_blocks: 8,
        report: 1,
        pinned: [0; 8],
        rebalance: RebalanceDesc::new(Some(settings), &catalog, [0; 8]),
        lend: LendDesc::OFF,
        solo_narrow_bytes: 0,
        solo_lent_bytes: 0,
        solo_lent_slots: [0; 8],
    };
    let warm: Vec<ProjectionId> = (0..64u16)
        .flat_map(|e| (0..PROD_LAYERS).map(move |l| (l, e)))
        .flat_map(|(l, e)| Projection::ALL.map(|p| ProjectionId::new(l, e, p)))
        .collect();
    RandomLoad { catalog, model, pinned: Vec::new(), desc, k2, offsets, warm }
}

/// The production-shaped trace: `PROD_ROUNDS` decode rounds of one to three
/// lanes through every layer, each lane's ten experts drawn mostly from a
/// favoured set of the layer's, skewed toward its first ones as routing
/// leans on its hot experts; the lookahead mostly the next layer's own draw,
/// ranked rows of `PROD_WIDTH + 1`; every 64th round a 32-token prefill
/// chunk instead. The first half favours the experts whose gate/up is at
/// K = 3, the second those at K = 2: that pool then misses, and takes
/// extents from the pools gone idle.
fn production_steps(catalog: &ExpertCatalog) -> Vec<RandomStep> {
    let mut rng = Rng(0x2026_1111_0002);
    let favoured = |k: KBits| -> Vec<Vec<u16>> {
        (0..PROD_LAYERS)
            .map(|l| (0..PROD_EXPERTS).filter(|&e| catalog.class_of(ProjectionId::new(l, e, Projection::GateUp)).k() == Some(k)).collect())
            .collect()
    };
    let (k3, k2) = (favoured(KBits::K3), favoured(KBits::K2));
    let mut steps = Vec::new();
    for round in 0..PROD_ROUNDS {
        let prefill = round % 64 == 63;
        let rows = if prefill { PROD_PREFILL_ROWS } else { 1 + rng.below(3) as usize };
        let lists = if round < PROD_ROUNDS / 2 { &k3 } else { &k2 };
        let draw = |rng: &mut Rng, layer: usize, row: &mut Vec<u16>, n: usize| {
            while row.len() < n {
                let list = &lists[layer];
                let e = if rng.below(5) == 0 || list.is_empty() {
                    rng.below(u64::from(PROD_EXPERTS)) as u16
                } else {
                    let n = list.len() as u64;
                    list[(rng.below(n) * rng.below(n) / n) as usize]
                };
                if !row.contains(&e) {
                    row.push(e);
                }
            }
        };
        let picks: Vec<Vec<Vec<u16>>> = (0..usize::from(PROD_LAYERS))
            .map(|layer| {
                (0..rows)
                    .map(|_| {
                        let mut row = Vec::new();
                        draw(&mut rng, layer, &mut row, TOP_K);
                        row
                    })
                    .collect()
            })
            .collect();
        for layer in 0..usize::from(PROD_LAYERS) {
            let ids: Vec<i32> = picks[layer].iter().flatten().map(|&e| i32::from(e)).collect();
            let (lanes, ahead) = if layer + 1 == usize::from(PROD_LAYERS) {
                (Vec::new(), Ahead::None)
            } else {
                // Six of the next layer's own experts, the rest drawn as it draws.
                let lanes: Vec<Vec<u16>> = picks[layer + 1]
                    .iter()
                    .map(|next| {
                        let mut lane: Vec<u16> = next[..6].to_vec();
                        draw(&mut rng, layer + 1, &mut lane, PROD_WIDTH + 1);
                        lane
                    })
                    .collect();
                let raw = lanes.iter().flatten().map(|&e| i32::from(e)).collect();
                (lanes, Ahead::Ranked(raw))
            };
            steps.push(RandomStep { round, layer: layer as u16, prefill, rows, ids, lanes, ahead });
        }
    }
    steps
}

/// The production-shaped trace's host side, no GPU: its descriptor passes
/// the leaf's checks; it holds classes of more than two strides of slots and
/// more than one stride of extents; and the policy model alone, on its steps,
/// moves extents into the K = 2 gate/up pool from more than one donor, each
/// move evicting the donor's oldest. Its checks all see far more missed bytes
/// than the floor, so the floor's refusals are held to the device by the
/// leaf's fixture and the random traces, not here.
#[test]
fn the_production_shaped_trace_rebalances_on_the_host() {
    let RandomLoad { catalog, mut model, desc, warm, .. } = production_load(PROD_MIN_GAIN_PERMILLE);
    device::plan_bytes(&desc).expect("the leaf takes the descriptor");
    let per: [u32; 8] = std::array::from_fn(|c| (PROD_EXTENT_BYTES / PROD_RECORD_BYTES[c]) as u32);
    assert!(per.iter().all(|&p| (10..=40).contains(&p)), "{per:?} slots an extent");
    let extents: u32 = (0..8).map(|c| desc.capacity[c].div_ceil(per[c].min(desc.capacity[c]).max(1))).sum();
    assert!(extents > 1024, "{extents} extents: one stride of the leaf's 1024 threads");
    assert!(desc.capacity.iter().filter(|&&c| c > 2048).count() >= 4, "{:?}: few classes past two strides", desc.capacity);
    model.warm_start(&warm);
    let (mut donors, mut into_k2, mut evicting) = (std::collections::BTreeSet::new(), 0, 0);
    for s in production_steps(&catalog) {
        let before = model.clone();
        match model_step(&mut model, &s) {
            Ok(o) => {
                if let Some(t) = o.transfer {
                    donors.insert(t.from.index());
                    into_k2 += usize::from(t.to.index() == 0);
                    let gone = o.evictions.iter().filter(|id| catalog.class_of(**id) == t.from).count() as u32;
                    evicting += usize::from(gone > 0 && before.occupancy()[t.from.index()] > model.capacity()[t.from.index()]);
                }
            }
            Err(StepError::NoEvictableSlot { .. }) => {}
            Err(e) => panic!("round {} layer {}: {e}", s.round, s.layer),
        }
    }
    assert!(model.transfers() >= 20, "{} extents moved", model.transfers());
    assert!(into_k2 > 0 && donors.len() >= 2, "{into_k2} extents into the K = 2 gate/up pool, from {donors:?}");
    assert!(evicting > 0, "no move evicted the donor's oldest");
}

/// The production-shaped trace through the device and the policy model, step
/// for step: every outcome, the slots in use and the LRU slots per class
/// after every step, the extents moved, and the counters at the end.
#[test]
#[ignore = "GPU: run under scripts/gpu-profile.ps1"]
fn the_device_steps_equal_the_policy_model_at_production_sizes() {
    let mut dev = match CudaDevice::create(0) {
        Ok(d) => d,
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("no CUDA device: {e}"));
            return;
        }
    };
    let ids_buf = dev.allocate((PROD_PREFILL_ROWS * TOP_K * 4) as u64).expect("ids");
    let look_buf = dev.allocate((PROD_PREFILL_ROWS * (PROD_WIDTH + 1) * 4) as u64).expect("lookahead");
    let RandomLoad { catalog, mut model, desc, k2, offsets, warm, .. } = production_load(PROD_MIN_GAIN_PERMILLE);
    let mut gpu = match DeviceResidency::new(&desc, &k2, &offsets) {
        Ok(g) => g,
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("ignis_residency_create: {e}"));
            return;
        }
    };
    for (i, b) in gpu.host_pool_mut().expect("host pool").iter_mut().enumerate() {
        *b = (i * 7 + 3) as u8;
    }
    assert_eq!(gpu.warm_start(&warm).expect("warm start"), model.warm_start(&warm));
    let steps = production_steps(&catalog);
    for s in &steps {
        dev.copy_h2d(&ids_buf, 0, as_bytes(&s.ids)).expect("ids upload");
        if let Ahead::Ranked(raw) = &s.ahead {
            dev.copy_h2d(&look_buf, 0, as_bytes(raw)).expect("lookahead upload");
        }
        dev.synchronize().expect("uploads");
        let phase = if s.prefill { Phase::Prefill } else { Phase::Decode };
        let ids = ptr(&ids_buf) as *const i32;
        let result = unsafe {
            match &s.ahead {
                Ahead::Ranked(_) => gpu.step_ranked(
                    u32::from(s.layer),
                    phase,
                    ids,
                    s.rows as u32,
                    ptr(&look_buf) as *const i32,
                    s.rows as u32,
                    (PROD_WIDTH + 1) as u32,
                    std::ptr::null_mut(),
                ),
                _ => gpu.step(u32::from(s.layer), phase, ids, s.rows as u32, std::ptr::null(), std::ptr::null_mut()),
            }
        };
        if let Err(e) = result {
            gpu_profile::skip_or_fail(&format!("ignis_residency_step: {e}"));
            return;
        }
        let at = format!("round {} layer {}", s.round, s.layer);
        let report = gpu.last_report(u32::from(s.layer)).expect("report");
        assert_step_equal(&report, model_step(&mut model, s), &[], &at);
        assert_eq!(gpu.slots_in_use().expect("occupancy"), model.occupancy(), "{at}: occupancy");
        let (capacity, moved) = gpu.capacity().expect("capacity");
        assert_eq!(capacity, model.capacity(), "{at}: LRU slots per class");
        assert_eq!(moved, model.transfers(), "{at}: extents moved");
    }
    assert_counters_equal(&gpu, &model, "the production-shaped trace");
    assert!(model.transfers() >= 20, "{} extents moved", model.transfers());
    println!("{} production-shaped steps, {} extents moved, equal on the device and in the policy model", steps.len(), model.transfers());
}
