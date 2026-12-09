//! Qwen4-35B-A3B's NVFP4 experts at load (GitHub #864, spec #853): they
//! offload as trellis ones do, where #847 loaded them on the device alone.
//! Without a GPU, a load's plan at the 12, 16 and 24 GB classes' budgets, the
//! 16 GB load's lines at each class's context (256K, 512K and 1M) and the
//! ring settled on the fixed part as a load settles it (#858): the expert
//! cache splits into a fixed part and an LRU by the LRU's bytes (#857), its
//! slots in NVFP4's two classes at their records' bytes, the ring two layers
//! of the NVFP4 records outside the fixed part, the expert pool every record
//! outside it; and the start is refused only below the family's floor.

use ignis_artifact::flash_next::{nvfp4, ExpertFormat, FlashNextGeometry, Projection as ArtifactProjection};
use ignis_core::compute::ModelFamily;
use ignis_core::residency::{
    expert_cache_floor_bytes, plan_expert_cache, residency_table_bytes, settle_staging_ring, ExpertCachePlanError,
    ExpertCacheRequest, ExpertCatalog, ExpertSplit, ExpertTraffic, KClass, Projection, DEFAULT_PREFETCH_WIDTH,
};
use ignis_core::{KvPoolPolicy, VramPlan};

use crate::residency_replay::{card_budget_bytes, Split, StepShape, CARD_16GB_BUDGET_BYTES, QWEN4_16GB_PLAN};

/// Qwen4-35B-A3B's experts in NVFP4: 40 layers of 256, each a gate/up
/// record and a down one, every one of a kind the same bytes.
fn nvfp4_catalog() -> ExpertCatalog {
    let geometry = FlashNextGeometry::qwen4_35b_a3b();
    let mut slot_bytes = [16; KClass::COUNT];
    for (projection, of) in [(Projection::GateUp, ArtifactProjection::GateUp), (Projection::Down, ArtifactProjection::Down)] {
        slot_bytes[KClass::of(projection, ExpertFormat::Nvfp4).index()] = nvfp4::record_bytes(&geometry, of).unwrap();
    }
    ExpertCatalog::with_formats(40, 256, vec![(ExpertFormat::Nvfp4, ExpertFormat::Nvfp4); 40 * 256], slot_bytes)
        .expect("one format's catalog")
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
    let gate_up = KClass::of(Projection::GateUp, ExpertFormat::Nvfp4).index();
    let down = KClass::of(Projection::Down, ExpertFormat::Nvfp4).index();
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
