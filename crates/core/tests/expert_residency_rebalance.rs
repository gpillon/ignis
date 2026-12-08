//! Rebalancing the expert cache's class pools at run time, on the CPU policy
//! model (`ResidencyModel::set_rebalance`): an extent of a class's slots
//! moves to the class whose decode demand misses one more extent would have
//! saved the most bytes of.
//!
//! The synthetic tests run everywhere. The study (the kill experiment) is
//! `#[ignore]` and machine-local: it reads the converter's traces from
//! `IGNIS_FLASH_NEXT_TRACES` (the artifact directory; flash-next-layout.md
//! §9, §12), as `expert_residency_study_replay.rs` does, and holds the
//! policy to what it showed: on a stream leaning on the K = 2 experts it
//! recovers at least half of the hits the fixed split loses to a split made
//! for that stream, and on the study's own domains it moves no more demand
//! bytes than the fixed split, at one lane and at three; and its floor moves
//! no more extents than none (fewer at one lane), for no more demand bytes on
//! the study's domains.

use std::collections::BTreeSet;
use std::path::PathBuf;

use ignis_core::residency::{
    DEFAULT_PREFETCH_WIDTH, ExpertCatalog, ExpertCacheRequest, ExpertRebalance, ExpertTraffic, KBits, KClass,
    LayerStep, Phase, PolicyConfig, Projection, ProjectionId, Rebalance, ResidencyModel, StepError, Transfer,
    default_prefetch_budget, min_slots_per_class, pin_hot_experts, plan_expert_cache, prefill_staging_ring_bytes,
    residency_table_bytes, warm_start_order,
};

#[path = "support/flash_next_traces.rs"]
mod flash_next_traces;
use flash_next_traces::{load, Study, TOP_K};

// ---------------------------------------------------------------------------
// Synthetic: the policy's rules, without traces.

/// One layer of 64 experts: experts 0-31 at K = 2 (both planes), 32-63 at
/// K = 4. Slot bytes are round numbers.
fn two_class_catalog() -> ExpertCatalog {
    let map = (0..64).map(|e| if e < 32 { (KBits::K2, KBits::K2) } else { (KBits::K4, KBits::K4) }).collect();
    ExpertCatalog::new(1, 64, map, [1000, 1250, 1500, 2000, 500, 625, 750, 1000]).expect("catalog")
}

const GU_K2: usize = 0;
const GU_K4: usize = 3;
const DN_K2: usize = 4;
const DN_K4: usize = 7;

/// 8 slots for each K = 2 class, 24 for each K = 4 one: a split that suits
/// traffic on the K = 4 experts.
fn two_class_capacity() -> [u32; KClass::COUNT] {
    let mut capacity = [0; KClass::COUNT];
    capacity[GU_K2] = 8;
    capacity[DN_K2] = 8;
    capacity[GU_K4] = 24;
    capacity[DN_K4] = 24;
    capacity
}

fn no_prefetch(capacity: [u32; KClass::COUNT]) -> PolicyConfig {
    PolicyConfig { capacity, prefetch_width: 0, prefill_prefetch_width: 0, prefetch_budget: None }
}

/// Every 4th round, extents of 4000 bytes (4 K = 2 gate/up slots, 2 K = 4
/// gate/up slots), any recipient cost above the donor's, no floor, 4 slots
/// kept.
const SMALL: Rebalance =
    Rebalance { period_rounds: 4, extent_bytes: 4000, ratio_permille: 1000, min_gain_permille: 0, min_slots: 4 };

/// One decode round (one layer) of `experts`, its outcome.
fn round(model: &mut ResidencyModel, experts: &[u16]) -> ignis_core::residency::StepOutcome {
    model.step(&LayerStep::decode(0, experts)).expect("step")
}

/// A deterministic skewed routing: `count` distinct experts of
/// `base..base + span`, the low ones hot, as real routing is toward its hot
/// experts (so reuse distances spread, as on real traces).
struct Routing(u64);

impl Routing {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn pick(&mut self, base: u16, span: u16, count: usize) -> Vec<u16> {
        let mut out: Vec<u16> = Vec::new();
        while out.len() < count {
            let (a, b) = (self.next() % u64::from(span), self.next() % u64::from(span));
            let e = base + (a * b / u64::from(span)) as u16;
            if !out.contains(&e) {
                out.push(e);
            }
        }
        out
    }
}

/// The bytes the LRU slots hold now, every class's slots at its slot bytes.
fn lru_bytes(model: &ResidencyModel) -> u64 {
    let catalog = model.catalog();
    model.capacity().iter().zip(KClass::ALL).map(|(&slots, c)| u64::from(slots) * catalog.slot_bytes(c)).sum()
}

#[test]
fn settings_that_cannot_run_are_refused() {
    assert!(SMALL.validate().is_ok());
    assert!(Rebalance { period_rounds: 0, ..SMALL }.validate().unwrap_err().contains("period"));
    assert!(Rebalance { extent_bytes: 0, ..SMALL }.validate().unwrap_err().contains("extent"));
    assert!(Rebalance { ratio_permille: 999, ..SMALL }.validate().unwrap_err().contains("below 1000"));
    let mut model = ResidencyModel::new(two_class_catalog(), no_prefetch(two_class_capacity()));
    assert!(model.set_rebalance(Rebalance { ratio_permille: 10, ..SMALL }).is_err());
    assert_eq!(model.rebalance(), None);
    // A load's settings take its own class minimum.
    let asked = ExpertRebalance { period_rounds: 16, extent_bytes: 64 << 20, ratio_permille: 3000, min_gain_permille: 50 };
    assert_eq!(
        asked.keeping(78),
        Rebalance { period_rounds: 16, extent_bytes: 64 << 20, ratio_permille: 3000, min_gain_permille: 50, min_slots: 78 }
    );
}

/// The K = 2 gate/up pool takes `hits` ghost hits (1000 bytes each) against
/// idle K = 4 donors, whose 4000-byte extents it would take, and the next
/// round checks: the extent that check moves, if any.
fn check_after_ghost_hits(min_gain_permille: u32, hits: u16) -> Option<Transfer> {
    let mut model = ResidencyModel::new(two_class_catalog(), no_prefetch(two_class_capacity()));
    let period_rounds = 8 + 2 * u32::from(hits) + 1;
    model.set_rebalance(Rebalance { period_rounds, min_gain_permille, ..SMALL }).expect("rebalance");
    // Experts 0-7 fill both K = 2 pools (8 slots each); 8.. evict 0.. in turn,
    // and 0.. selected again are ghost hits, well within the window.
    for e in (0..8).chain(8..8 + hits).chain(0..hits) {
        assert_eq!(round(&mut model, &[e]).transfer, None, "no check before round {period_rounds}");
    }
    round(&mut model, &[20]).transfer
}

/// The floor (`min_gain_permille`): an extent moves only when the
/// recipient's ghost hits since the last check cost at least that share of
/// the extent's bytes. Against an idle donor the ratio gates nothing, so
/// without a floor a single ghost hit moves an extent. On skewed traffic a
/// floor moves fewer extents, and still some.
#[test]
fn the_floor_holds_back_a_move_its_ghost_hits_do_not_pay_for() {
    let moved = Transfer { from: KClass::ALL[GU_K4], to: KClass::ALL[GU_K2], bytes: 4000, from_slots: 2, to_slots: 4 };
    assert_eq!(check_after_ghost_hits(0, 1), Some(moved), "no floor: one ghost hit moves an extent");
    assert_eq!(check_after_ghost_hits(250, 1), Some(moved), "one hit is a quarter of the extent's bytes");
    assert_eq!(check_after_ghost_hits(251, 1), None);
    assert_eq!(check_after_ghost_hits(500, 1), None);
    assert_eq!(check_after_ghost_hits(500, 2), Some(moved), "two hits are half of them");

    let mut routing = Routing(41);
    let traffic: Vec<Vec<u16>> =
        (0..1500).map(|r| if r < 100 { routing.pick(32, 32, 4) } else { routing.pick(0, 24, 4) }).collect();
    let mut free = ResidencyModel::new(two_class_catalog(), no_prefetch(two_class_capacity()));
    let mut held = free.clone();
    free.set_rebalance(SMALL).expect("rebalance");
    held.set_rebalance(Rebalance { min_gain_permille: 1000, ..SMALL }).expect("rebalance");
    for experts in &traffic {
        round(&mut free, experts);
        round(&mut held, experts);
    }
    assert!(held.transfers() > 0, "the floor still moves extents the traffic pays for");
    assert!(held.transfers() < free.transfers(), "floor {} moves, none {}", held.transfers(), free.transfers());
}

/// A decode step of layer 0 the model refuses for an expert outside the
/// catalog, its lookahead's included, changes nothing, the round count
/// included: the check comes one valid round later. The leaf's whole step
/// refuses it the same way (its lookahead validated with the selection,
/// before the rebalance). Its split step cannot see the lookahead before the
/// demand half runs: that half stands (`ignis_residency_step_demand`), which
/// is the model's step of the selection alone, and that step counts the
/// round as the demand half does.
#[test]
fn a_step_refused_for_its_lookahead_counts_no_round() {
    let map = (0..128).map(|i| if i % 64 < 32 { (KBits::K2, KBits::K2) } else { (KBits::K4, KBits::K4) }).collect();
    let catalog = ExpertCatalog::new(2, 64, map, [1000, 1250, 1500, 2000, 500, 625, 750, 1000]).expect("catalog");
    let config = PolicyConfig { prefetch_width: 2, ..no_prefetch(two_class_capacity()) };
    let mut model = ResidencyModel::new(catalog, config);
    // As `check_after_ghost_hits` with one hit: the 11th round checks.
    model.set_rebalance(Rebalance { period_rounds: 11, ..SMALL }).expect("rebalance");
    for e in (0..9).chain([0]) {
        assert_eq!(round(&mut model, &[e]).transfer, None);
    }
    let mut demand_half = model.clone();
    let outside: &[u16] = &[64];
    let refused = model.step(&LayerStep::decode(0, &[20]).lookahead(&[outside]));
    assert_eq!(refused.err(), Some(StepError::OutOfCatalog { layer: 0, expert: 64 }));
    assert!(round(&mut model, &[20]).transfer.is_some(), "the refused step counted no round: this one checks");
    assert!(round(&mut demand_half, &[20]).transfer.is_some(), "the selection alone is the 11th round");
    assert_eq!(model.capacity(), demand_half.capacity());
}

/// The kill experiment in miniature: a split made for the K = 4 experts, then
/// traffic on twenty K = 2 experts. Fixed, the K = 2 pools keep missing;
/// rebalancing, they take extents from the idle K = 4 ones, which keep their
/// minimum, and miss far less. The pools' bytes never grow.
#[test]
fn the_pools_follow_traffic_that_moved_to_one_class() {
    let catalog = two_class_catalog();
    let mut routing = Routing(0x9e37_79b9_7f4a_7c15);
    // The K = 4 experts first, so their pools are full, then the K = 2 ones.
    let traffic: Vec<Vec<u16>> =
        (0..1500).map(|r| if r < 100 { routing.pick(32, 32, 4) } else { routing.pick(0, 20, 4) }).collect();
    let mut fixed = ResidencyModel::new(catalog, no_prefetch(two_class_capacity()));
    let mut moving = fixed.clone();
    moving.set_rebalance(SMALL).expect("rebalance");
    let start = lru_bytes(&moving);
    let (mut fixed_misses, mut moving_misses) = (0, 0);
    for (r, experts) in traffic.iter().enumerate() {
        let f = round(&mut fixed, experts);
        let m = round(&mut moving, experts);
        if r >= 1000 {
            fixed_misses += f.misses.len();
            moving_misses += m.misses.len();
        }
        assert!(lru_bytes(&moving) <= start, "round {r}: the pools hold {} bytes, {start} at load", lru_bytes(&moving));
    }
    assert_eq!(fixed.capacity(), two_class_capacity(), "the fixed split never moves");
    assert_eq!(fixed.transfers(), 0);
    assert!(moving_misses * 2 < fixed_misses, "rebalanced {moving_misses} misses, fixed {fixed_misses}");
    let capacity = moving.capacity();
    // The twenty K = 2 experts fit; every class keeps its minimum.
    assert!(capacity[GU_K2] >= 20 && capacity[DN_K2] >= 20, "{capacity:?}");
    assert!(capacity.iter().zip(two_class_capacity()).all(|(&now, was)| was == 0 || now >= SMALL.min_slots), "{capacity:?}");
    assert!(moving.transfers() > 0);
}

/// The donor's oldest projections leave, by (stamp, key): K = 4 pools
/// warm-started hottest first and never touched again give their least hot
/// projections, and nothing else of theirs, to the K = 2 traffic.
#[test]
fn a_transfer_evicts_the_donor_s_oldest_projections() {
    let catalog = two_class_catalog();
    let mut model = ResidencyModel::new(catalog.clone(), no_prefetch(two_class_capacity()));
    model.set_rebalance(SMALL).expect("rebalance");
    // Experts 32-63 hottest first: the pools keep 32-55, 55 the oldest.
    let warm: Vec<ProjectionId> = (32..64u16).flat_map(|e| Projection::ALL.map(|p| ProjectionId::new(0, e, p))).collect();
    model.warm_start(&warm);
    let mut routing = Routing(5);
    let mut first = None;
    for _ in 0..400 {
        let out = round(&mut model, &routing.pick(0, 20, 4));
        if let Some(t) = out.transfer.filter(|t| t.from.index() == GU_K4 || t.from.index() == DN_K4) {
            first = Some((t, out.evictions));
            break;
        }
    }
    let (t, evictions) = first.expect("a K = 4 pool gives an extent");
    // The step selected K = 2 experts alone: its K = 4 evictions are the transfer's.
    let gone: Vec<u16> = evictions.iter().filter(|id| catalog.class_of(**id) == t.from).map(|id| id.expert).collect();
    // A full 24-slot pool giving an extent of `from_slots` keeps 24 - from_slots: the oldest leave.
    let n = t.from_slots as u16;
    assert_eq!(gone, (56 - n..56).collect::<Vec<u16>>(), "{t:?}");
}

/// A transfer: the donor's capacity drops by the extent's slots, its oldest
/// projections by (stamp, key) leave until the rest fit, and the recipient
/// gains the extent's bytes in its own slots. Checked at every transfer of
/// a mixed trace against a copy of the model taken before the step.
#[test]
fn a_transfer_evicts_the_donor_s_oldest_and_gives_the_recipient_the_extent_s_bytes() {
    let catalog = two_class_catalog();
    let mut model = ResidencyModel::new(catalog.clone(), no_prefetch(two_class_capacity()));
    model.set_rebalance(SMALL).expect("rebalance");
    // Fill the K = 4 pools first, then move to the K = 2 experts, and back.
    let mut routing = Routing(7);
    let mut seen = 0;
    for r in 0..1500u64 {
        let experts = if r < 100 || (700..900).contains(&r) { routing.pick(32, 32, 4) } else { routing.pick(0, 24, 4) };
        let before = model.clone();
        let out = round(&mut model, &experts);
        let Some(t) = out.transfer else { continue };
        seen += 1;
        let (from, to) = (t.from.index(), t.to.index());
        assert_ne!(from, to);
        assert_eq!(model.capacity()[from], before.capacity()[from] - t.from_slots);
        assert_eq!(model.capacity()[to], before.capacity()[to] + t.to_slots);
        assert_eq!(u64::from(t.to_slots), t.bytes / catalog.slot_bytes(t.to), "the extent's bytes in the recipient's slots");
        assert!(u64::from(t.from_slots) * catalog.slot_bytes(t.from) <= t.bytes);
        assert!(model.capacity()[from] >= SMALL.min_slots);
        // The donor's evictions: at least as many residents as no longer fit
        // (the step itself may evict more of the class after the transfer).
        let gone: Vec<ProjectionId> = out.evictions.iter().copied().filter(|id| catalog.class_of(*id) == t.from).collect();
        let held = before.occupancy()[from];
        assert!(gone.len() as u32 >= held.saturating_sub(model.capacity()[from]), "transfer {seen}");
        assert!(model.occupancy()[from] <= model.capacity()[from], "transfer {seen}");
        // Each was resident before the step (the step may have selected it again since).
        for id in &gone {
            assert!(before.is_resident(*id), "{id:?}");
        }
    }
    assert!(seen >= 3, "{seen} transfers");
}

/// Only decode steps of layer 0 count rounds, and only every period-th one
/// may move an extent: a layer-1 decode step or a prefill step of either
/// layer never moves one.
#[test]
fn checks_come_only_at_decode_rounds() {
    let map = (0..128).map(|i| if i % 64 < 32 { (KBits::K2, KBits::K2) } else { (KBits::K4, KBits::K4) }).collect();
    let catalog = ExpertCatalog::new(2, 64, map, [1000, 1250, 1500, 2000, 500, 625, 750, 1000]).expect("catalog");
    let mut model = ResidencyModel::new(catalog, no_prefetch(two_class_capacity()));
    model.set_rebalance(Rebalance { period_rounds: 3, ..SMALL }).expect("rebalance");
    let mut routing = Routing(11);
    let mut moved = Vec::new();
    for step in 0..3000 {
        // A round: layer 0 and layer 1 decode; then a prefill step of layer 0.
        let (layer, phase) = match step % 3 {
            0 => (0, Phase::Decode),
            1 => (1, Phase::Decode),
            _ => (0, Phase::Prefill),
        };
        let experts = routing.pick(0, 20, 4);
        if model.step(&LayerStep { layer, phase, selected: &experts, lookahead: &[] }).expect("step").transfer.is_some() {
            moved.push(step);
        }
    }
    // Round n is step 3 (n - 1); every third round checks: steps 6, 15, 24, ...
    assert!(!moved.is_empty());
    assert!(moved.iter().all(|s| s % 9 == 6), "{moved:?}");
}

/// A class never takes more LRU slots than it has projections outside the
/// pinned hot set, and the pinned projections stay where they are: none is
/// evicted, by a step or by a transfer, and every one is still pinned after
/// thousands of rounds of transfers.
#[test]
fn a_class_holds_at_most_its_unpinned_projections() {
    let catalog = two_class_catalog();
    let mut model = ResidencyModel::new(catalog.clone(), no_prefetch(two_class_capacity()));
    let pinned: Vec<ProjectionId> = (0..4u16).flat_map(|e| Projection::ALL.map(|p| ProjectionId::new(0, e, p))).collect();
    assert_eq!(model.pin(&pinned), 8);
    model.set_rebalance(SMALL).expect("rebalance");
    // All 32 K = 2 experts, round after round: more than any split holds.
    let mut routing = Routing(23);
    for _ in 0..3000 {
        let experts = routing.pick(0, 32, 4);
        let out = round(&mut model, &experts);
        assert!(out.misses.iter().all(|(id, _)| !pinned.contains(id)), "a pinned projection never misses");
        assert!(out.evictions.iter().all(|id| !pinned.contains(id)), "a pinned projection is never evicted");
    }
    assert!(pinned.iter().all(|id| model.is_pinned(*id)), "the pinned projections stay pinned");
    let capacity = model.capacity();
    assert!(capacity[GU_K2] <= 28 && capacity[DN_K2] <= 28, "32 projections less 4 pinned: {capacity:?}");
    assert!(model.transfers() > 0);
}

/// A class that starts with more LRU slots than projections outside the
/// pinned hot set, spare slots it can never fill, is accepted: it gives
/// extents like any other class and is never the recipient while it holds
/// that many, and a class given extents never holds more slots than such
/// projections. The leaf takes the same pools (`expert_residency_gpu.rs`).
#[test]
fn a_class_with_spare_slots_gives_them_and_never_receives_past_its_projections() {
    let catalog = two_class_catalog();
    // The K = 4 pools 40 slots each for 32 projections, 4 of each pinned: 28 usable.
    let mut capacity = two_class_capacity();
    (capacity[GU_K4], capacity[DN_K4]) = (40, 40);
    let mut model = ResidencyModel::new(catalog.clone(), no_prefetch(capacity));
    let pinned: Vec<ProjectionId> = (32..36u16).flat_map(|e| Projection::ALL.map(|p| ProjectionId::new(0, e, p))).collect();
    assert_eq!(model.pin(&pinned), 8);
    model.set_rebalance(SMALL).expect("a class past its projections is accepted");
    let counts = catalog.class_counts();
    let usable: [u32; KClass::COUNT] = std::array::from_fn(|c| counts[c] as u32 - model.pinned_counts()[c]);
    assert_eq!((usable[GU_K4], usable[DN_K4]), (28, 28));
    // The K = 2 experts first, so the idle K = 4 pools give; then the K = 4
    // ones, so they take extents back.
    let mut routing = Routing(31);
    let (mut spare_given, mut k4_received) = (0, 0);
    for r in 0..3000 {
        let experts = if r < 1500 { routing.pick(0, 32, 4) } else { routing.pick(36, 28, 4) };
        let before = model.capacity();
        let Some(t) = round(&mut model, &experts).transfer else { continue };
        let (from, to) = (t.from.index(), t.to.index());
        assert!(before[to] < usable[to], "round {r}: {t:?} went to a class holding {before:?} for {usable:?}");
        assert!(model.capacity()[to] <= usable[to], "round {r}: {t:?} left {:?} for {usable:?}", model.capacity());
        spare_given += usize::from(before[from] > usable[from]);
        k4_received += usize::from(to == GU_K4 || to == DN_K4);
    }
    assert!(spare_given > 0, "a class with spare slots gave an extent");
    assert!(k4_received > 0, "the K = 4 classes, once below their projections, took extents back");
}

// ---------------------------------------------------------------------------
// The study over the converter's traces (machine-local, `--ignored`).

fn root() -> Option<PathBuf> {
    let path = PathBuf::from(std::env::var_os("IGNIS_FLASH_NEXT_TRACES")?);
    (path.join("work/converter.json").is_file() && path.join("traces").is_dir()).then_some(path)
}

/// The rtx5090 profile's expert cache (`expert_residency_partial_exclusive.rs`):
/// the median of the served plans at its shape (589,824 tokens, 3 lanes).
const RTX5090_CACHE_BYTES: u64 = 18_443_439_440;
/// The rtx5090 profile's pinned hot set.
const RTX5090_PINNED_BYTES: u64 = 2 << 30;

/// The served load's pools: the plan's split of `cache_bytes` by `traffic`,
/// three lanes' class minimum, the pinned hot set of `pinned_bytes` out of
/// them. Returns the LRU capacity and the pinned projections.
fn pools(study: &Study, traffic: &ExpertTraffic, cache_bytes: u64, pinned_bytes: u64) -> ([u32; KClass::COUNT], Vec<ProjectionId>) {
    let catalog = &study.catalog;
    let ring = prefill_staging_ring_bytes(catalog);
    let tables = residency_table_bytes(u64::from(catalog.layers()), u64::from(catalog.experts()), 8192, DEFAULT_PREFETCH_WIDTH as u64);
    let min = min_slots_per_class(3, TOP_K as u32, DEFAULT_PREFETCH_WIDTH as u32);
    let plan = plan_expert_cache(&ExpertCacheRequest {
        budget_bytes: cache_bytes + ring + tables,
        planned_bytes: 0,
        staging_ring_bytes: ring,
        table_bytes: tables,
        floor_bytes: 0,
        allow_below_floor: false,
        catalog,
        traffic,
        min_slots: min,
    })
    .expect("plan");
    let pinned = pin_hot_experts(catalog, &study.traffic, plan.capacity(), min, pinned_bytes);
    (pinned.lru_capacity(plan.capacity()), pinned.projections)
}

fn served_config(capacity: [u32; KClass::COUNT]) -> PolicyConfig {
    PolicyConfig {
        capacity,
        prefetch_width: DEFAULT_PREFETCH_WIDTH,
        prefill_prefetch_width: TOP_K,
        prefetch_budget: Some(default_prefetch_budget()),
    }
}

/// A warm-started model on `capacity` with `pinned`, rebalancing as asked.
fn served_model(study: &Study, capacity: [u32; KClass::COUNT], pinned: &[ProjectionId], rebalance: Option<Rebalance>) -> ResidencyModel {
    let mut model = ResidencyModel::new(study.catalog.clone(), served_config(capacity));
    model.pin(pinned);
    if let Some(r) = rebalance {
        model.set_rebalance(r).expect("rebalance settings");
    }
    model.warm_start(&warm_start_order(&study.traffic));
    model
}

/// A token of a stream: its chunk and its position there.
#[derive(Clone, Copy)]
struct Token {
    chunk: usize,
    at: usize,
}

#[derive(Default, Clone, Copy, Debug)]
struct Tally {
    uses: [u64; KClass::COUNT],
    hits: [u64; KClass::COUNT],
    demand_bytes: u64,
    prefetch_bytes: u64,
    tokens: u64,
}

impl Tally {
    fn rate(&self) -> f64 {
        self.hits.iter().sum::<u64>() as f64 / self.uses.iter().sum::<u64>().max(1) as f64
    }

    fn class_rate(&self, c: usize) -> f64 {
        self.hits[c] as f64 / self.uses[c].max(1) as f64
    }

    fn hits(&self) -> u64 {
        self.hits.iter().sum()
    }

    fn add(&mut self, other: &Tally) {
        for c in 0..KClass::COUNT {
            self.uses[c] += other.uses[c];
            self.hits[c] += other.hits[c];
        }
        self.demand_bytes += other.demand_bytes;
        self.prefetch_bytes += other.prefetch_bytes;
        self.tokens += other.tokens;
    }
}

/// Per layer, a relabeling of expert ids (`map[layer][expert]`), or none.
type Relabel = Option<Vec<Vec<u16>>>;

/// Decode `lanes` streams side by side for the shortest's length, one step
/// per layer per round: the tally of every round, of the last half, and the
/// round and capacities of each extent moved.
fn decode(model: &mut ResidencyModel, study: &Study, lanes: &[Vec<Token>], relabel: &Relabel) -> (Tally, Tally, Vec<(u64, [u32; KClass::COUNT])>) {
    let rounds = lanes.iter().map(Vec::len).min().unwrap();
    let layers = usize::from(model.catalog().layers());
    let (mut all, mut late) = (Tally::default(), Tally::default());
    let mut capacities = Vec::new();
    let label = |layer: usize, e: u16| -> u16 {
        match relabel {
            Some(map) => map[layer][usize::from(e)],
            None => e,
        }
    };
    for round in 0..rounds {
        for layer in 0..layers {
            let picks: Vec<Vec<u16>> = lanes
                .iter()
                .map(|lane| {
                    let t = lane[round];
                    study.chunks[t.chunk].selected(t.at, layer).into_iter().map(|e| label(layer, e)).collect()
                })
                .collect();
            let ahead: Vec<Vec<u16>> = if layer + 1 < layers {
                lanes
                    .iter()
                    .map(|lane| {
                        let t = lane[round];
                        study.chunks[t.chunk]
                            .lookahead(t.at, layer, DEFAULT_PREFETCH_WIDTH)
                            .into_iter()
                            .map(|e| label(layer + 1, e))
                            .collect()
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let refs: Vec<&[u16]> = ahead.iter().map(Vec::as_slice).collect();
            let union: Vec<u16> = picks.iter().flatten().copied().collect::<BTreeSet<u16>>().into_iter().collect();
            let out = model.step(&LayerStep::decode(layer as u16, &union).lookahead(&refs)).expect("step");
            if out.transfer.is_some() {
                capacities.push((round as u64, model.capacity()));
            }
            let missed: BTreeSet<ProjectionId> = out.misses.iter().map(|(p, _)| *p).collect();
            let catalog = model.catalog();
            let mut step = Tally {
                demand_bytes: out.misses.iter().map(|(p, _)| catalog.bytes(*p)).sum(),
                prefetch_bytes: out.prefetches.iter().map(|(p, _)| catalog.bytes(*p)).sum(),
                ..Tally::default()
            };
            for pick in &picks {
                for e in pick.iter().copied().collect::<BTreeSet<u16>>() {
                    for projection in Projection::ALL {
                        let id = ProjectionId::new(layer as u16, e, projection);
                        let c = catalog.class_of(id).index();
                        step.uses[c] += 1;
                        step.hits[c] += u64::from(!missed.contains(&id));
                    }
                }
            }
            all.add(&step);
            if round >= rounds / 2 {
                late.add(&step);
            }
        }
        all.tokens += lanes.len() as u64;
        if round >= rounds / 2 {
            late.tokens += lanes.len() as u64;
        }
    }
    (all, late, capacities)
}

/// Every token of `chunks` in order, cut into `lanes` streams of equal length.
fn streams(study: &Study, chunks: &[usize], lanes: usize) -> Vec<Vec<Token>> {
    let all: Vec<Token> = chunks
        .iter()
        .flat_map(|&chunk| (0..study.chunks[chunk].tokens).map(move |at| Token { chunk, at }))
        .collect();
    let per = all.len() / lanes;
    (0..lanes).map(|l| all[l * per..(l + 1) * per].to_vec()).collect()
}

/// The selections per (layer, expert) of `chunks`, relabeled: what a split
/// sized for this very text is planned from.
fn own_traffic(study: &Study, chunks: &[usize], relabel: &Relabel) -> ExpertTraffic {
    let catalog = &study.catalog;
    let (layers, experts) = (usize::from(catalog.layers()), usize::from(catalog.experts()));
    let mut counts = vec![0u64; layers * experts];
    for &chunk in chunks {
        let c = &study.chunks[chunk];
        for t in 0..c.tokens {
            for layer in 0..layers {
                for e in c.selected(t, layer) {
                    let e = match relabel {
                        Some(map) => map[layer][usize::from(e)],
                        None => e,
                    };
                    counts[layer * experts + usize::from(e)] += 1;
                }
            }
        }
    }
    ExpertTraffic::new(catalog, counts).expect("traffic")
}

/// A relabeling that moves the stream's routing toward the K = 2 experts:
/// per layer, the `share` most selected experts of `chunks` trade ids with
/// K = 2 experts (both projections at K = 2) that calibration ranked cold,
/// hottest of the stream onto the coldest of calibration. The routing's
/// shape (which experts go together, and when) is the stream's own; only
/// which experts they are moves, as on text the calibration did not cover.
fn toward_k2(study: &Study, chunks: &[usize], share: f64) -> Vec<Vec<u16>> {
    let catalog = &study.catalog;
    let (layers, experts) = (usize::from(catalog.layers()), usize::from(catalog.experts()));
    let calibration: Vec<u64> = {
        let order = warm_start_order(&study.traffic);
        let mut rank = vec![u64::MAX; layers * experts];
        for (i, p) in order.iter().enumerate().step_by(2) {
            rank[usize::from(p.layer) * experts + usize::from(p.expert)] = i as u64;
        }
        rank
    };
    let mut maps = Vec::new();
    for layer in 0..layers {
        let mut counts = vec![0u64; experts];
        for &chunk in chunks {
            let c = &study.chunks[chunk];
            for t in 0..c.tokens {
                for e in c.selected(t, layer) {
                    counts[usize::from(e)] += 1;
                }
            }
        }
        let mut hot: Vec<usize> = (0..experts).collect();
        hot.sort_by_key(|&e| (std::cmp::Reverse(counts[e]), e));
        let is_k2 = |e: usize| {
            let id = |p| ProjectionId::new(layer as u16, e as u16, p);
            catalog.class_of(id(Projection::GateUp)).k() == Some(KBits::K2) && catalog.class_of(id(Projection::Down)).k() == Some(KBits::K2)
        };
        // Calibration-cold K = 2 experts, coldest first.
        let mut cold: Vec<usize> = (0..experts).filter(|&e| is_k2(e)).collect();
        cold.sort_by_key(|&e| (std::cmp::Reverse(calibration[layer * experts + e]), e));
        let n = ((experts as f64 * share) as usize).min(cold.len());
        let mut map: Vec<u16> = (0..experts as u16).collect();
        let mut taken = vec![false; experts];
        let mut moved = 0;
        for &h in &hot {
            if moved == n {
                break;
            }
            if is_k2(h) || taken[h] {
                continue;
            }
            let Some(&c) = cold.iter().find(|&&c| !taken[c] && c != h) else { break };
            taken[c] = true;
            taken[h] = true;
            map.swap(h, c);
            moved += 1;
        }
        maps.push(map);
    }
    maps
}

/// The share of selections per class, in percent.
fn mix(study: &Study, chunks: &[usize], relabel: &Relabel) -> [f64; KClass::COUNT] {
    let catalog = &study.catalog;
    let mut per = [0f64; KClass::COUNT];
    let mut total = 0f64;
    for &chunk in chunks {
        let c = &study.chunks[chunk];
        for t in 0..c.tokens {
            for layer in 0..usize::from(catalog.layers()) {
                for e in c.selected(t, layer) {
                    let e = match relabel {
                        Some(map) => map[layer][usize::from(e)],
                        None => e,
                    };
                    for projection in Projection::ALL {
                        per[catalog.class_of(ProjectionId::new(layer as u16, e, projection)).index()] += 1.0;
                    }
                    total += 2.0;
                }
            }
        }
    }
    // Per projection shape: each shape is half the selections.
    per.map(|x| x / total * 200.0)
}

fn row(label: &str, t: &Tally) -> String {
    let classes: Vec<String> = (0..KClass::COUNT).map(|c| format!("{:5.1}", t.class_rate(c) * 100.0)).collect();
    format!(
        "{label:34} hit {:6.2}% | by class {} | demand {:6.1} + prefetch {:5.1} MB/token",
        t.rate() * 100.0,
        classes.join(" "),
        t.demand_bytes as f64 / t.tokens as f64 / 1e6,
        t.prefetch_bytes as f64 / t.tokens as f64 / 1e6,
    )
}

#[test]
#[ignore = "machine-local: IGNIS_FLASH_NEXT_TRACES, minutes of CPU"]
fn rebalancing_study() {
    let Some(root) = root() else {
        // Under the GPU profile a missing fixture fails (ADR 0006): returning here counted a pass that ran nothing (GitHub #901).
        ignis_core::gpu_profile::skip_or_fail("IGNIS_FLASH_NEXT_TRACES names no converter traces (work/converter.json and traces/)");
        return;
    };
    let study = load(&root);
    let (capacity, pinned) = pools(&study, &study.traffic, RTX5090_CACHE_BYTES, RTX5090_PINNED_BYTES);
    println!("traces {} ({} test chunks); rtx5090 LRU slots {capacity:?}, {} pinned projections", root.display(), study.chunks.len(), pinned.len());
    let min = min_slots_per_class(3, TOP_K as u32, DEFAULT_PREFETCH_WIDTH as u32);
    let r = |period_rounds, extent_bytes, ratio_permille, min_gain_permille| Rebalance {
        period_rounds,
        extent_bytes,
        ratio_permille,
        min_gain_permille,
        min_slots: min,
    };
    // The server's defaults first (`vram.expert_rebalance_*`), then the rule
    // without a floor and the floors beside the default's. 2026-11-11: at
    // one lane a floor of 0.1 moved 42% fewer extents than none on the
    // study's domains, 58-64% fewer on the others, and the fewest demand
    // bytes of 0, 0.025, 0.05, 0.1 and 0.2 but on the K = 2 stream (0.4% over
    // 0.05's there); 0.2 moved 78% fewer and gave back some of the K = 2
    // stream's recovery (+3% demand bytes). At three lanes a check sees
    // enough ghost hits that a floor up to 0.1 moves within 3% of the same
    // extents. The
    // other defaults were chosen on 2026-11-10 without a floor: 8 rounds
    // moved more demand bytes at one lane; 32 MiB saved less on the K = 2
    // stream, 128 MiB on the study's domains; a ratio of 1.5 saved what 3
    // did with more moves.
    let settings: Vec<(&str, Rebalance)> = vec![
        ("p16 64M r3 g100 (the default)", r(16, 64 << 20, 3000, 100)),
        ("p16 64M r3 g0 (no floor)", r(16, 64 << 20, 3000, 0)),
        ("p16 64M r3 g50", r(16, 64 << 20, 3000, 50)),
        ("p16 64M r3 g200", r(16, 64 << 20, 3000, 200)),
    ];
    let by_domain = |names: &[&str]| -> Vec<usize> {
        (0..study.chunks.len()).filter(|&i| names.contains(&study.chunks[i].domain.as_str())).collect()
    };
    let all: Vec<usize> = (0..study.chunks.len()).collect();
    let shifted = by_domain(&["de", "ja"]);
    let json_like = toward_k2(&study, &shifted, 0.15);
    let cases: Vec<(&str, Vec<usize>, Relabel)> = vec![
        ("every domain", all.clone(), None),
        ("de + ja", shifted.clone(), None),
        ("de + ja toward K2", shifted.clone(), Some(json_like)),
    ];
    for (name, chunks, relabel) in &cases {
        let m = mix(&study, chunks, relabel);
        println!("{name:20} class mix % {:?}", m.map(|x| (x * 10.0).round() / 10.0));
    }
    // Every run, in report order.
    let mut jobs = Vec::new();
    for (case, (_, chunks, relabel)) in cases.iter().enumerate() {
        let own = own_traffic(&study, chunks, relabel);
        let (own_capacity, _) = pools(&study, &own, RTX5090_CACHE_BYTES, RTX5090_PINNED_BYTES);
        for lanes in [1usize, 3] {
            let mut arms: Vec<(String, [u32; KClass::COUNT], Option<Rebalance>)> =
                vec![("fixed (today)".into(), capacity, None), ("fixed, split from this text".into(), own_capacity, None)];
            for (label, r) in &settings {
                arms.push((format!("rebalance {label}"), capacity, Some(*r)));
            }
            for (arm, cap, r) in arms {
                jobs.push((case, lanes, arm, cap, r));
            }
        }
    }
    // At most six threads: the box is someone's desktop.
    let next = std::sync::atomic::AtomicUsize::new(0);
    let done = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..6 {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some((case, lanes, arm, cap, r)) = jobs.get(i) else { break };
                let (_, chunks, relabel) = &cases[*case];
                let mut model = served_model(&study, *cap, &pinned, *r);
                let (all, late, moves) = decode(&mut model, &study, &streams(&study, chunks, *lanes), relabel);
                done.lock().unwrap().push((i, (cases[*case].0.to_string(), *lanes, arm.clone(), all, late, moves.len(), model.capacity())));
            });
        }
    });
    let mut results = done.into_inner().unwrap();
    results.sort_by_key(|(i, _)| *i);
    let results: Vec<_> = results.into_iter().map(|(_, r)| r).collect();
    let mut last = (String::new(), 0);
    let mut base: Option<(Tally, Tally)> = None;
    let mut oracle: Option<(Tally, Tally)> = None;
    // Per (case, lanes), the default's share of the lost hits it recovered
    // and its demand bytes against the fixed split's.
    let mut verdicts: Vec<(String, usize, f64, f64)> = Vec::new();
    // Per (case, lanes, arm): the extents moved, demand MB/token, hit rate.
    let mut table: Vec<(String, usize, String, usize, f64, f64)> = Vec::new();
    for (name, lanes, arm, all, late, moves, cap) in &results {
        table.push((name.clone(), *lanes, arm.clone(), *moves, all.demand_bytes as f64 / all.tokens as f64 / 1e6, all.rate() * 100.0));
        if (name.clone(), *lanes) != last {
            println!("\n== {name}, {lanes} lane(s), {} tokens", all.tokens);
            last = (name.clone(), *lanes);
            base = None;
            oracle = None;
        }
        println!("{}", row(&format!("{arm}"), all));
        println!("{}", row("   last half", late));
        if base.is_none() {
            base = Some((*all, *late));
        } else if oracle.is_none() {
            oracle = Some((*all, *late));
        } else {
            let (b, o) = (base.unwrap(), oracle.unwrap());
            let lost = o.0.hits() as f64 - b.0.hits() as f64;
            let got = all.hits() as f64 - b.0.hits() as f64;
            let lost_late = o.1.hits() as f64 - b.1.hits() as f64;
            let got_late = late.hits() as f64 - b.1.hits() as f64;
            let demand = |t: &Tally| t.demand_bytes as f64 / t.tokens as f64;
            let moved = |t: &Tally| (t.demand_bytes + t.prefetch_bytes) as f64 / t.tokens as f64;
            println!(
                "   {moves} extents moved, slots now {cap:?}; recovered {:.0}% of the hits the fixed split loses to a split from this text ({:.0}% over the last half); {:+.2} points; demand bytes {:+.1}% (split from this text {:+.1}%), all bytes {:+.1}%",
                got / lost * 100.0,
                got_late / lost_late * 100.0,
                (all.rate() - b.0.rate()) * 100.0,
                (demand(all) / demand(&b.0) - 1.0) * 100.0,
                (demand(&o.0) / demand(&b.0) - 1.0) * 100.0,
                (moved(all) / moved(&b.0) - 1.0) * 100.0,
            );
            if arm.contains("(the default)") {
                verdicts.push((name.clone(), *lanes, got / lost, demand(all) / demand(&b.0)));
            }
        }
    }
    println!("\n| traffic | lanes | arm | extents moved | demand MB/token | hit |\n|---|---|---|---|---|---|");
    for (name, lanes, arm, moves, demand, hit) in &table {
        println!("| {name} | {lanes} | {arm} | {moves} | {demand:.2} | {hit:.2}% |");
    }
    // The floor's verdict: the default moves no more extents than the rule
    // without a floor anywhere, fewer at one lane, and on the study's own
    // domains (calibration-like traffic) no more demand bytes.
    let arm_of = |name: &str, lanes: usize, label: &str| {
        table.iter().find(|t| t.0 == name && t.1 == lanes && t.2.contains(label)).map(|t| (t.3, t.4)).expect("an arm")
    };
    for (name, _, _) in &cases {
        for lanes in [1, 3] {
            let (moves, demand) = arm_of(name, lanes, "(the default)");
            let (free_moves, free_demand) = arm_of(name, lanes, "(no floor)");
            assert!(moves <= free_moves, "{name}, {lanes} lane(s): {moves} extents moved, {free_moves} without a floor");
            if lanes == 1 {
                assert!(moves < free_moves, "{name}, one lane: {moves} extents moved, {free_moves} without a floor");
            }
            if *name == "every domain" {
                assert!(demand <= free_demand, "{name}, {lanes} lane(s): {demand:.2} MB/token, {free_demand:.2} without a floor");
            }
        }
    }
    // The kill experiment's verdict, on the defaults.
    for (name, lanes, recovered, demand) in &verdicts {
        if name.ends_with("toward K2") {
            assert!(*recovered >= 0.5, "{name}, {lanes} lane(s): {:.0}% of the lost hits recovered", recovered * 100.0);
        }
        assert!(*demand <= 1.0, "{name}, {lanes} lane(s): {:+.1}% demand bytes against the fixed split", (demand - 1.0) * 100.0);
    }
    assert_eq!(verdicts.len(), 6, "three cases at one lane and at three");
}
