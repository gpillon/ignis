//! An offloaded expert model's expert cache split into its **fixed part** and
//! its **LRU** (GitHub #857, spec #853, ADR 0055), and each family's floor
//! (ADR 0045). One field decides the split: the pinned hot set's bytes, which
//! keep their meaning (the fixed part is those bytes of whole experts, the
//! LRU the rest), or the LRU's bytes, which the LRU keeps at least while the
//! fixed part takes the rest in calibration order. Pure arithmetic over the
//! class pools a split made.

use ignis_core::compute::ModelFamily;
use ignis_core::residency::{
    ClassPool, ExpertCachePlan, ExpertCachePlanError, ExpertCacheRequest, ExpertCatalog, ExpertSplit, ExpertTraffic,
    FixedPartShort, KBits, KClass, Projection, ProjectionId, expert_cache_floor_bytes, fixed_part, min_slots_per_class,
    plan_expert_cache,
};

const GIB: u64 = 1 << 30;

/// 128 experts over two layers, every projection K = 2 (gate/up 200 bytes,
/// down 100: 300 an expert), selected 1 to 7 times by their index; and a split
/// of `slots` slots in each of their two classes.
fn two_classes(slots: u32) -> (ExpertCatalog, ExpertTraffic, ExpertCachePlan) {
    let catalog = ExpertCatalog::new(2, 64, vec![(KBits::K2, KBits::K2); 128], [200, 250, 300, 400, 100, 125, 150, 200])
        .expect("catalog");
    let traffic = ExpertTraffic::new(&catalog, (0..128).map(|i| 1 + i % 7).collect()).expect("traffic");
    let mut pools = [ClassPool::default(); KClass::COUNT];
    let n = u64::from(slots);
    (pools[0], pools[4]) = (ClassPool { slots, bytes: n * 200 }, ClassPool { slots, bytes: n * 100 });
    let cache = ExpertCachePlan {
        cache_bytes: n * 300,
        pools,
        staging_ring_bytes: 0,
        table_bytes: 0,
        expected_hit_rate: 0.0,
        below_floor: false,
        classes: Default::default(),
    };
    (catalog, traffic, cache)
}

/// One lane's widest decode step on Flash-Next: its 10 selected experts and
/// 16 looked ahead, in each class.
const ONE_LANE: u32 = 26;

/// Both projections of `(layer, expert)` for each pair, in order.
fn experts(pairs: &[(u16, u16)]) -> Vec<ProjectionId> {
    pairs.iter().flat_map(|&(layer, expert)| Projection::ALL.map(|p| ProjectionId::new(layer, expert, p))).collect()
}

/// The pinned hot set's bytes keep their meaning: the numbers this split gave
/// before the LRU's field existed (Flash-Next's engine tests, GitHub #329
/// item 12), so a load that sets them plans as it did.
#[test]
fn the_pinned_hot_set_s_bytes_fix_what_they_fixed_before() {
    let (catalog, traffic, cache) = two_classes(40);
    let fix = |split| fixed_part(&catalog, &traffic, cache.capacity(), ONE_LANE, split);
    assert!(fix(ExpertSplit::Fixed(0)).expect("0").is_empty(), "0 fixes nothing: the whole cache is the LRU");
    let fixed = fix(ExpertSplit::Fixed(1_000)).expect("1,000 bytes fit");
    assert_eq!((fixed.experts(), fixed.bytes), (4, 1_200), "whole experts until the budget is reached");
    assert_eq!(cache.lru_bytes(&fixed), 12_000 - 1_200);
    // Each class keeps 26 LRU slots of 40: at most 14 experts, 4,200 bytes.
    assert_eq!(fix(ExpertSplit::Fixed(4_200)).expect("the most").per_class, [14, 0, 0, 0, 14, 0, 0, 0]);
    assert_eq!(fix(ExpertSplit::Fixed(4_201)), Err(FixedPartShort { asked: 4_201, most: 4_200 }));
    // A 3-row verify round keeps 78 of 100: 22 experts, 6,600 bytes.
    let (catalog, traffic, cache) = two_classes(100);
    let three_rows = min_slots_per_class(3, 10, 16);
    let short = fixed_part(&catalog, &traffic, cache.capacity(), three_rows, ExpertSplit::Fixed(7_000));
    assert_eq!(short, Err(FixedPartShort { asked: 7_000, most: 6_600 }));
}

/// The LRU's bytes: the LRU keeps at least them, and the fixed part takes the
/// rest of the pools, the calibration-hottest whole experts first, ending at
/// the first that would take the LRU below them.
#[test]
fn the_lru_keeps_its_bytes_and_the_fixed_part_takes_the_hottest_rest() {
    let (catalog, traffic, cache) = two_classes(40);
    assert_eq!(cache.pooled_bytes(), 12_000);
    let fix = |split| fixed_part(&catalog, &traffic, cache.capacity(), ONE_LANE, split).expect("never refused");
    // 2,000 bytes left to the fixed part: six experts of 300, a seventh would pass it.
    let fixed = fix(ExpertSplit::Lru(10_000));
    assert_eq!(fixed.bytes, 1_800);
    assert_eq!(cache.lru_bytes(&fixed), 10_200, "at least what was asked");
    // The hottest, selected 7 times (index 6 mod 7), ties in key order.
    assert_eq!(fixed.projections, experts(&[(0, 6), (0, 13), (0, 20), (0, 27), (0, 34), (0, 41)]));
    assert_eq!(fixed.lru_capacity(cache.capacity()), [34, 0, 0, 0, 34, 0, 0, 0]);
    // The whole pools, or more, for the LRU fix nothing.
    for lru in [12_000, 12_001, u64::MAX] {
        assert!(fix(ExpertSplit::Lru(lru)).is_empty(), "{lru}");
    }
}

/// The LRU's minimum is the class minimum, the slots of the widest decode
/// step: an LRU asked for less gets that, and the start is not refused.
#[test]
fn an_lru_below_the_widest_decode_step_gets_the_step_s_slots() {
    let (catalog, traffic, cache) = two_classes(40);
    let fixed = fixed_part(&catalog, &traffic, cache.capacity(), ONE_LANE, ExpertSplit::Lru(0)).expect("never refused");
    assert_eq!(fixed.per_class, [14, 0, 0, 0, 14, 0, 0, 0]);
    assert_eq!(fixed.lru_capacity(cache.capacity()), [ONE_LANE, 0, 0, 0, ONE_LANE, 0, 0, 0]);
    assert_eq!(cache.lru_bytes(&fixed), u64::from(ONE_LANE) * 300);
    // A class with no room past its minimum fixes nothing.
    let (catalog, traffic, cache) = two_classes(ONE_LANE);
    assert!(fixed_part(&catalog, &traffic, cache.capacity(), ONE_LANE, ExpertSplit::Lru(0)).expect("never").is_empty());
}

/// The load's events name the split by the field that decided it.
#[test]
fn a_split_is_named_by_the_field_that_decided_it() {
    assert_eq!(ExpertSplit::default(), ExpertSplit::Fixed(0));
    assert_eq!(ExpertSplit::Fixed(2 * GIB).to_string(), "pinned_expert_bytes 2147483648");
    assert_eq!(ExpertSplit::Lru(8 * GIB).to_string(), "expert_lru_bytes 8589934592");
    assert!(!ExpertSplit::Fixed(0).fixes_any());
    assert!(ExpertSplit::Fixed(1).fixes_any() && ExpertSplit::Lru(u64::MAX).fixes_any());
    // The field, its bytes and the pinned hot set's budget, one place each.
    assert_eq!((ExpertSplit::Fixed(3).field_name(), ExpertSplit::Fixed(3).bytes()), ("pinned_expert_bytes", 3));
    assert_eq!((ExpertSplit::Lru(5).field_name(), ExpertSplit::Lru(5).bytes()), ("expert_lru_bytes", 5));
    // The field that did not decide it, which the effective document resets.
    assert_eq!((ExpertSplit::Fixed(3).other_field_name(), ExpertSplit::Lru(5).other_field_name()), ("expert_lru_bytes", "pinned_expert_bytes"));
    assert_eq!(ExpertSplit::Fixed(3).pinned_budget(), 3);
    assert_eq!(ExpertSplit::Lru(5).pinned_budget(), 0, "the LRU's bytes decide that split, not a pinned budget");
}

/// Each family has its floor: Flash-Next keeps its 12 GiB; Qwen4-35B-A3B's,
/// measured (GitHub #863), is 3.5 GiB, where an offloaded load writes alone at
/// about half the device-only speed, below the expert cache a 12 GB card's
/// plan leaves it (about 6 GB).
#[test]
fn each_family_has_its_own_expert_cache_floor() {
    assert_eq!(expert_cache_floor_bytes(ModelFamily::FlashNext), 12 * GIB);
    assert_eq!(expert_cache_floor_bytes(ModelFamily::Qwen4_35bA3b), 7 * GIB / 2);
    assert_eq!(expert_cache_floor_bytes(ModelFamily::Qwen38_27b), 0, "no experts, no floor");
    let qwen4 = expert_cache_floor_bytes(ModelFamily::Qwen4_35bA3b);
    assert!(qwen4 < 12_130_058_240 / 2 && qwen4 < 6_000_000_000, "{qwen4}");
}

/// A cache below its family's floor is refused, naming the bytes missing.
#[test]
fn a_cache_below_its_floor_is_refused_naming_the_bytes_missing() {
    let catalog = ExpertCatalog::new(1, 20, vec![(KBits::K2, KBits::K2); 20], [100; 8]).expect("catalog");
    let traffic = ExpertTraffic::new(&catalog, vec![1; 20]).expect("traffic");
    let request = ExpertCacheRequest {
        budget_bytes: 3_000,
        planned_bytes: 1_000,
        staging_ring_bytes: 500,
        table_bytes: 300,
        floor_bytes: 1_500,
        allow_below_floor: false,
        catalog: &catalog,
        traffic: &traffic,
        min_slots: 0,
    };
    let err = plan_expert_cache(&request).expect_err("1,200 bytes against 1,500");
    assert!(matches!(err, ExpertCachePlanError::BelowFloor { cache_bytes: 1_200, floor_bytes: 1_500, .. }));
    let message = err.to_string();
    for needle in ["1200 bytes, 300 bytes below its 1500-byte floor", "--vram-expert-cache-floor-bytes"] {
        assert!(message.contains(needle), "{needle} missing: {message}");
    }
}
