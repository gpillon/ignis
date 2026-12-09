//! Qwen4-35B-A3B's NVFP4 experts at load (GitHub #864, spec #853): they
//! offload as trellis ones do, where #847 loaded them on the device alone.
//! Without a GPU, a load's plan at the 12, 16 and 24 GB classes' budgets, the
//! 16 GB load's lines at each class's context (256K, 512K and 1M) and the
//! ring settled on the fixed part as a load settles it (#858): the expert
//! cache splits into a fixed part and an LRU by the LRU's bytes (#857), its
//! slots in NVFP4's two classes at their records' bytes, the ring two layers
//! of the NVFP4 records outside the fixed part, the expert pool every record
//! outside it; and the start is refused only below the family's floor.

use ignis_artifact::flash_next::{nvfp4, FlashNextGeometry, Projection as ArtifactProjection};
use ignis_core::compute::ModelFamily;
use ignis_core::residency::{
    expert_cache_floor_bytes, plan_expert_cache, residency_table_bytes, settle_staging_ring, staging_ring_bytes_outside,
    ExpertCachePlanError, ExpertCacheRequest, ExpertCatalog, ExpertSplit, ExpertTraffic, KClass, LayerStep, PolicyConfig,
    Rebalance, ResidencyModel, DEFAULT_PREFETCH_WIDTH,
};
use ignis_core::{KvPoolPolicy, VramPlan};

use crate::residency_replay::{card_budget_bytes, qwen4_nvfp4_catalog, Split, StepShape, CARD_16GB_BUDGET_BYTES, QWEN4_16GB_PLAN};

/// Qwen4-35B-A3B's experts in NVFP4: 40 layers of 256, each a gate/up
/// record and a down one, every one of a kind the same bytes.
fn nvfp4_catalog() -> ExpertCatalog {
    qwen4_nvfp4_catalog(40, 256)
}

/// Calibration traffic a fixed part can be ranked by: uneven, each expert's
/// count its own.
fn traffic(catalog: &ExpertCatalog) -> ExpertTraffic {
    ExpertTraffic::new(catalog, (0..40 * 256u64).map(|i| 1 + i * 7_919 % 1_009).collect()).expect("every expert's count")
}

/// gate/up's record, down's, and both of a layer's 256 experts: two layers
/// of them are the most a ring is.
const GATE_UP: u64 = 1_179_904;
const DOWN: u64 = 590_080;
const LAYER: u64 = 256 * (GATE_UP + DOWN);

/// The 16 GB load's step: 4 lanes undrafted, its 2,048-token chunk, top 8.
const SHAPE: StepShape = StepShape { rows: 4, step_tokens: 2_048, top_k: 8 };

/// An NVFP4 record is its codes, its swizzled block scales and its two FP32
/// words, rounded up to 256 bytes: gate/up's 1,048,576 + 131,072 + 8 and
/// down's 524,288 + 65,536 + 8 bytes; 10,240 experts of both are
/// 18,124,636,160 bytes.
#[test]
fn an_nvfp4_record_is_its_codes_scales_and_words() {
    let geometry = FlashNextGeometry::qwen4_35b_a3b();
    let gate_up = nvfp4::record_bytes(&geometry, ArtifactProjection::GateUp).unwrap();
    let down = nvfp4::record_bytes(&geometry, ArtifactProjection::Down).unwrap();
    assert_eq!((gate_up, down), (GATE_UP, DOWN));
    assert_eq!(nvfp4_catalog().total_bytes(), 18_124_636_160);
}

/// A load's plan at `budget_bytes` and `context`, its LRU asked `lru`: the
/// VRAM plan with its ring settled on the fixed part its cache's split
/// gives, the start's check of that cache against the family's floor, and
/// the split.
fn planned(budget_bytes: u64, context: u32, lru: u64, allow_below_floor: bool) -> (VramPlan, Result<(), ExpertCachePlanError>, Split) {
    let (catalog, traffic) = (nvfp4_catalog(), traffic(&nvfp4_catalog()));
    let vram = QWEN4_16GB_PLAN.plan_at(budget_bytes, QWEN4_16GB_PLAN.residency(&catalog), context).expect("the plan");
    let split_at = |cache: u64| Split::split(&catalog, &traffic, SHAPE, cache, ExpertSplit::Lru(lru));
    let settled = settle_staging_ring(&vram, |cache| Some(split_at(cache).cache.staging_ring_bytes));
    let tables = residency_table_bytes(40, 256, u64::from(SHAPE.step_tokens), DEFAULT_PREFETCH_WIDTH as u64);
    let checked = plan_expert_cache(&ExpertCacheRequest {
        budget_bytes: settled.total_bytes,
        planned_bytes: settled.total_bytes - settled.residency_bytes - settled.expert_cache_bytes,
        staging_ring_bytes: settled.staging_ring_bytes,
        table_bytes: tables,
        floor_bytes: expert_cache_floor_bytes(ModelFamily::Qwen4_35bA3b),
        allow_below_floor,
        catalog: &catalog,
        traffic: &traffic,
        min_slots: SHAPE.min_slots(),
    });
    let split = split_at(settled.expert_cache_bytes);
    (settled, checked.map(|_| ()), split)
}

/// GitHub #864: under the 12, 16 and 24 GB classes' budgets, at their
/// contexts and the LRU their profiles give Qwen4-35B-A3B (12 GiB, the whole
/// cache, on 12 and 16 GB; 4 GiB on 24 GB), and at half the cache's LRU, an
/// NVFP4 load plans the offloaded branch: a ring of at most two NVFP4 layers,
/// smaller where the fixed part holds part of the heaviest; a cache above the
/// family's floor whose slots are NVFP4's two classes at their records'
/// bytes; a fixed part the size the LRU leaves, none where the LRU takes the
/// whole cache; and an expert pool of every record outside the fixed part.
#[test]
fn an_nvfp4_load_under_12_16_and_24_gb_plans_a_fixed_part_an_lru_and_a_ring_of_nvfp4_records() {
    let [gate_up, down] = KClass::NVFP4.map(KClass::index);
    for (class, budget, context, profile_lru) in [
        ("12 GB", card_budget_bytes(12), 262_144, 12u64 << 30),
        ("16 GB", CARD_16GB_BUDGET_BYTES, 524_288, 12 << 30),
        ("24 GB", card_budget_bytes(24), 1_048_576, 4 << 30),
    ] {
        let (_, _, whole) = planned(budget, context, u64::MAX, false);
        for lru in [profile_lru, whole.pooled_bytes() / 2] {
            let at = format!("{class} at {context} tokens, LRU {lru}");
            let (vram, checked, split) = planned(budget, context, lru, false);
            assert_eq!(vram.kv_pool_policy, KvPoolPolicy::Offloaded, "{at}");
            assert_eq!(checked, Ok(()), "{at}: above the floor");
            assert!(vram.expert_cache_bytes >= 4 << 30 && vram.expert_cache_bytes < 18_124_636_160, "{at}: {}", vram.expert_cache_bytes);
            assert!(vram.staging_ring_bytes > 0 && vram.staging_ring_bytes <= 2 * LAYER, "{at}: ring {}", vram.staging_ring_bytes);
            // GitHub #858: the plan's ring is the one the load reserves, two
            // layers outside the fixed part it splits off at that cache.
            assert_eq!(vram.staging_ring_bytes, staging_ring_bytes_outside(&nvfp4_catalog(), &split.fixed), "{at}: the load's ring");
            for (c, pool) in split.cache.pools.iter().enumerate() {
                let record = [(gate_up, GATE_UP), (down, DOWN)].into_iter().find(|&(of, _)| of == c).map(|(_, bytes)| bytes);
                match record {
                    Some(bytes) => assert!(pool.slots > 0 && pool.bytes == u64::from(pool.slots) * bytes, "{at}: class {c} {pool:?}"),
                    None => assert_eq!(pool.slots, 0, "{at}: class {c} is no NVFP4 class"),
                }
            }
            let fixed = split.fixed_bytes();
            assert_eq!(fixed % (GATE_UP + DOWN), 0, "{at}: whole experts fixed");
            assert_eq!(split.host_pool_bytes(&nvfp4_catalog()), 18_124_636_160 - fixed, "{at}: the pool, every record outside the fixed part");
            if lru >= split.pooled_bytes() {
                assert_eq!(fixed, 0, "{at}: the LRU takes the whole cache");
                assert_eq!(vram.staging_ring_bytes, 2 * LAYER, "{at}: nothing fixed, two whole layers");
            } else {
                assert!(fixed > 0 && split.lru_bytes() >= lru, "{at}: a fixed part and the LRU asked: {} + {}", fixed, split.lru_bytes());
                assert!(vram.staging_ring_bytes < 2 * LAYER, "{at}: the fixed part holds part of the heaviest layer");
            }
        }
    }
}

/// GitHub #864: below the family's floor (Qwen4-35B-A3B's 3.5 GiB, #863),
/// and only there, the start is refused by the bytes the cache misses; the
/// floor's flag lets it start. On the offloaded branch with nothing fixed
/// the cache follows the budget byte for byte.
#[test]
fn an_nvfp4_load_is_refused_only_below_the_family_floor() {
    let floor = expert_cache_floor_bytes(ModelFamily::Qwen4_35bA3b);
    assert_eq!(floor, 7 << 29);
    let budget = card_budget_bytes(12);
    let (vram, _, _) = planned(budget, 262_144, 12 << 30, false);
    let at_floor = budget - (vram.expert_cache_bytes - floor);
    let (vram, checked, _) = planned(at_floor, 262_144, 12 << 30, false);
    assert_eq!((vram.expert_cache_bytes, checked), (floor, Ok(())), "at the floor");
    let (vram, checked, _) = planned(at_floor - 1, 262_144, 12 << 30, false);
    assert_eq!(vram.expert_cache_bytes, floor - 1);
    assert!(
        matches!(checked, Err(ExpertCachePlanError::BelowFloor { cache_bytes, floor_bytes, .. }) if (cache_bytes, floor_bytes) == (floor - 1, floor)),
        "a byte below: {checked:?}"
    );
    assert_eq!(planned(at_floor - 1, 262_144, 12 << 30, true).1, Ok(()), "--vram-allow-expert-cache-below-floor");
}

/// GitHub #864, the review of #853's part 1b: an offloaded NVFP4 load
/// rebalances as a trellis one does, its two classes of different shapes
/// trading extents. A decode whose 13 experts a layer pass the gate/up pool
/// (24 slots for 26 projections) and fit the down pool (48) moves an extent
/// from down to gate/up first; extents move only between the two, the six
/// classes no NVFP4 projection uses never gain a slot, and each of the two
/// keeps its minimum.
#[test]
fn an_nvfp4_load_rebalances_between_its_two_classes_alone() {
    let [gate_up, down] = KClass::NVFP4.map(KClass::index);
    let mut capacity = [0u32; KClass::COUNT];
    (capacity[gate_up], capacity[down]) = (24, 48);
    let min_slots = 8;
    let config = PolicyConfig { capacity, prefetch_width: 0, prefill_prefetch_width: 0, prefetch_budget: None };
    let mut model = ResidencyModel::new(qwen4_nvfp4_catalog(2, 64), config);
    let rebalance = Rebalance { period_rounds: 1, extent_bytes: 16 * GATE_UP, ratio_permille: 1000, min_gain_permille: 0, min_slots };
    model.set_rebalance(rebalance).expect("the settings");
    let mut moved = Vec::new();
    for round in 0..200u16 {
        let selected: Vec<u16> = (0..8).map(|i| (round * 8 + i) % 13).collect();
        for layer in 0..2 {
            let out = model.step(&LayerStep::decode(layer, &selected)).expect("a decode step");
            moved.extend(out.transfer);
            for (c, slots) in model.capacity().into_iter().enumerate() {
                if c == gate_up || c == down {
                    assert!(slots >= min_slots, "round {round}: class {c} keeps its minimum: {slots}");
                } else {
                    assert_eq!(slots, 0, "round {round}: class {c} is no NVFP4 class");
                }
            }
        }
    }
    assert!(!moved.is_empty(), "the pools traded extents");
    assert_eq!((moved[0].from, moved[0].to), (KClass::NVFP4[1], KClass::NVFP4[0]), "down gives gate/up its first extent");
    for t in &moved {
        assert!(KClass::NVFP4.contains(&t.from) && KClass::NVFP4.contains(&t.to) && t.from != t.to, "{t:?}");
    }
}

/// GitHub #864: lending, on by default (`vram.expert_lend`), lends the 16 GB
/// load's ring to NVFP4's two classes alone, in no more bytes than the ring,
/// and the hand-back gives the pools back the slots they had.
#[test]
fn an_nvfp4_load_lends_its_ring_to_its_two_classes_alone() {
    let (vram, _, split) = planned(CARD_16GB_BUDGET_BYTES, 524_288, 12 << 30, false);
    let catalog = nvfp4_catalog();
    let lend = split.lend.expect("the 16 GB load lends its ring");
    assert!(lend.bytes(&catalog) <= vram.staging_ring_bytes, "{} of a {}-byte ring", lend.bytes(&catalog), vram.staging_ring_bytes);
    let [gate_up, down] = KClass::NVFP4.map(KClass::index);
    for (c, slots) in lend.slots.into_iter().enumerate() {
        if c == gate_up || c == down {
            assert!(slots > 0, "class {c} is lent slots");
        } else {
            assert_eq!(slots, 0, "class {c} is no NVFP4 class");
        }
    }
    let config = PolicyConfig { capacity: split.lru_capacity(), prefetch_width: 0, prefill_prefetch_width: 0, prefetch_budget: None };
    let mut model = ResidencyModel::new(catalog, config);
    model.pin(&split.fixed.projections);
    model.set_lend(lend).expect("lend");
    let before = model.capacity();
    assert_eq!(model.lend(), lend.slots, "every lent slot has a projection to hold");
    assert_eq!(model.hand_back().slots, lend.slots);
    assert_eq!(model.capacity(), before);
}
