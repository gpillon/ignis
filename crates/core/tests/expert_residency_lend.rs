//! Lending the prefill staging ring to the expert cache while no prefill
//! runs, on the CPU policy model (`ResidencyModel::lend`, `hand_back`): the
//! lent slots join the class pools during decode, and before a prefill each
//! class gives them back by evicting its oldest projections.
//!
//! The synthetic tests run everywhere. The study (the kill experiment) is
//! `#[ignore]` and machine-local: it reads the converter's traces from
//! `IGNIS_FLASH_NEXT_TRACES`, as `expert_residency_rebalance.rs` does, and
//! replays turns -- a prefill of the prompt, then N decoded tokens, repeated
//! -- at one lane and at three lanes whose turns are staggered, today's cache
//! against the same cache lending the ring. It holds the default settings to
//! the verdict rule the experiment was run under: lending cuts the demand
//! bytes per decoded token by at least 15% at N >= 300 and raises them by at
//! most 3% at N = 50.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use ignis_core::residency::{
    DEFAULT_LEND_AFTER_ROUNDS, DEFAULT_PREFETCH_WIDTH, ExpertCacheRequest, ExpertCatalog, ExpertTraffic, KBits,
    KClass, LayerStep, Lend, LendCounts, LendSchedule, PolicyConfig, Projection, ProjectionId, Rebalance, ResidencyModel,
    StepError, default_prefetch_budget, lend_slots, min_slots_per_class, pin_hot_experts, plan_expert_cache,
    prefill_staging_ring_bytes, residency_table_bytes, warm_start_order,
};

const TOP_K: usize = 10;
const LOOKAHEAD: usize = 20;

// ---------------------------------------------------------------------------
// Synthetic: the model's rules, without traces.

/// One layer of 64 experts: 0-31 at K = 2 (both planes), 32-63 at K = 4.
fn two_class_catalog() -> ExpertCatalog {
    let map = (0..64).map(|e| if e < 32 { (KBits::K2, KBits::K2) } else { (KBits::K4, KBits::K4) }).collect();
    ExpertCatalog::new(1, 64, map, [1000, 1250, 1500, 2000, 500, 625, 750, 1000]).expect("catalog")
}

const GU_K2: usize = 0;
const GU_K4: usize = 3;
const DN_K2: usize = 4;
const DN_K4: usize = 7;

/// 12 slots for each of the four populated classes.
fn capacity() -> [u32; KClass::COUNT] {
    let mut capacity = [0; KClass::COUNT];
    for c in [GU_K2, GU_K4, DN_K2, DN_K4] {
        capacity[c] = 12;
    }
    capacity
}

/// 8 more slots for each populated class.
fn lend() -> Lend {
    let mut slots = [0; KClass::COUNT];
    for c in [GU_K2, GU_K4, DN_K2, DN_K4] {
        slots[c] = 8;
    }
    Lend { slots }
}

fn no_prefetch(capacity: [u32; KClass::COUNT]) -> PolicyConfig {
    PolicyConfig { capacity, prefetch_width: 0, prefill_prefetch_width: 0, prefetch_budget: None }
}

/// A deterministic skewed routing: `count` distinct experts of
/// `base..base + span`, the low ones hot.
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

fn round(model: &mut ResidencyModel, experts: &[u16]) -> ignis_core::residency::StepOutcome {
    model.step(&LayerStep::decode(0, experts)).expect("step")
}

/// Every projection of the one-layer catalog that is resident now.
fn resident(model: &ResidencyModel) -> BTreeSet<ProjectionId> {
    (0..64u16)
        .flat_map(|e| Projection::ALL.map(|p| ProjectionId::new(0, e, p)))
        .filter(|&id| model.is_resident(id))
        .collect()
}

/// A lend raises each class's capacity by its lent slots; the next misses
/// take them before any victim; a hand-back takes the capacity back and
/// evicts each class's oldest projections, exactly as many as no longer fit.
#[test]
fn a_lend_adds_free_slots_and_a_hand_back_evicts_each_class_s_oldest() {
    let mut model = ResidencyModel::new(two_class_catalog(), no_prefetch(capacity()));
    model.set_lend(lend()).expect("lend");
    assert!(!model.is_lent());
    assert_eq!(model.hand_back(), Default::default(), "nothing lent, nothing handed back");
    let mut routing = Routing(3);
    for _ in 0..200 {
        round(&mut model, &routing.pick(0, 64, 4));
    }
    assert_eq!(model.occupancy(), capacity(), "warm: every pool full");
    let gained = model.lend();
    assert_eq!(gained, lend().slots);
    assert!(model.is_lent());
    assert_eq!(model.lend(), [0; KClass::COUNT], "a second lend gives nothing");
    let lent: Vec<u32> = capacity().iter().zip(lend().slots).map(|(a, b)| a + b).collect();
    assert_eq!(model.capacity().to_vec(), lent);
    assert_eq!(model.lent_slots(), lend().slots);
    // The lent slots are free: the next misses evict nothing until they fill.
    let out = round(&mut model, &[60, 61, 62, 63]);
    assert!(out.evictions.is_empty(), "{out:?}");
    for _ in 0..300 {
        round(&mut model, &routing.pick(0, 64, 4));
    }
    let before = model.clone();
    let hand_back = model.hand_back();
    assert_eq!(hand_back.slots, lend().slots);
    assert_eq!(model.capacity(), capacity());
    assert_eq!(model.lent_slots(), [0; KClass::COUNT]);
    assert_eq!(model.lend_counts(), LendCounts { lends: 1, hand_backs: 1 });
    // Per class, the evictions are the oldest of what it held, by (stamp, key).
    let catalog = model.catalog().clone();
    for c in [GU_K2, GU_K4, DN_K2, DN_K4] {
        let gone: Vec<ProjectionId> =
            hand_back.evictions.iter().copied().filter(|&id| catalog.class_of(id).index() == c).collect();
        assert_eq!(gone.len() as u32, before.occupancy()[c] - capacity()[c], "class {c}");
        assert_eq!(model.occupancy()[c], capacity()[c]);
        for id in &gone {
            assert!(before.is_resident(*id) && !model.is_resident(*id));
        }
    }
}

/// The hand-back keeps what a cache that never lent holds: on an LRU
/// with no prefetch, after every hand-back the two models hold the same
/// projections, and while lent the lending one misses only what the other
/// misses too.
#[test]
fn a_hand_back_leaves_what_a_cache_that_never_lent_holds() {
    let mut plain = ResidencyModel::new(two_class_catalog(), no_prefetch(capacity()));
    let mut lending = plain.clone();
    lending.set_lend(lend()).expect("lend");
    let mut routing = Routing(17);
    let (mut plain_misses, mut lent_misses) = (0, 0);
    for turn in 0..40 {
        // A turn: a hand-back (a prefill would follow), then rounds, lent after the third.
        lending.hand_back();
        assert_eq!(resident(&lending), resident(&plain), "turn {turn}: after the hand-back");
        assert_eq!(lending.capacity(), plain.capacity());
        let mut schedule = LendSchedule::new(3);
        for r in 0..(10 + turn * 7) {
            if schedule.round() {
                lending.lend();
            }
            let experts = routing.pick(if turn % 3 == 0 { 0 } else { 16 }, 48, 4);
            let p = round(&mut plain, &experts);
            let l = round(&mut lending, &experts);
            let missed = |o: &ignis_core::residency::StepOutcome| o.misses.iter().map(|(id, _)| *id).collect::<BTreeSet<_>>();
            assert!(missed(&l).is_subset(&missed(&p)), "turn {turn} round {r}: the larger cache missed what the smaller held");
            plain_misses += p.misses.len();
            lent_misses += l.misses.len();
        }
    }
    assert!(lent_misses < plain_misses, "lent {lent_misses} misses, never lent {plain_misses}");
}

/// A prefill step while lent is refused before anything changes; after the
/// hand-back it runs.
#[test]
fn a_prefill_step_while_lent_is_refused_and_changes_nothing() {
    let mut model = ResidencyModel::new(two_class_catalog(), no_prefetch(capacity()));
    model.set_lend(lend()).expect("lend");
    model.lend();
    let before = format!("{model:?}");
    assert_eq!(model.step(&LayerStep::prefill(0, &[1, 2, 3])), Err(StepError::PrefillWhileLent { layer: 0 }));
    assert_eq!(format!("{model:?}"), before, "nothing changed");
    model.hand_back();
    model.step(&LayerStep::prefill(0, &[1, 2, 3])).expect("a prefill once handed back");
}

/// GitHub #934 (ADR 0113): 4 more slots for each populated class, the solo
/// read's loan, beside the ring's 8.
fn loan() -> Lend {
    let mut slots = [0; KClass::COUNT];
    for c in [GU_K2, GU_K4, DN_K2, DN_K4] {
        slots[c] = 4;
    }
    Lend { slots }
}

/// `capacity()` plus the slots of each of `lends`, per class.
fn plus(lends: &[Lend]) -> [u32; KClass::COUNT] {
    std::array::from_fn(|c| capacity()[c] + lends.iter().map(|l| l.slots[c]).sum::<u32>())
}

/// GitHub #934 (ADR 0113): the solo read's loan is lent on its own, beside
/// the ring: the ring's hand-back before a prefill at the chunk leaves the
/// loan's slots lent, evicting only what no longer fits the ring's slots
/// gone, and the prefill runs; only the loan's own hand-back, which a solo
/// read wider than the chunk takes, gives its slots back, and its lend adds
/// them again, free.
#[test]
fn the_ring_s_hand_back_leaves_the_solo_read_s_loan_lent_and_only_its_own_takes_it() {
    let mut model = ResidencyModel::new(two_class_catalog(), no_prefetch(capacity()));
    assert!(model.set_solo_lend(loan()).is_err(), "the loan rides lending");
    model.set_lend(lend()).expect("lend");
    model.set_solo_lend(loan()).expect("the loan");
    assert_eq!(model.lend_solo(), loan().slots);
    assert!(model.is_solo_lent() && !model.is_lent(), "the loan lent, the ring not");
    assert_eq!(model.lend_solo(), [0; KClass::COUNT], "a second lend of the loan gives nothing");
    assert_eq!(model.lend(), lend().slots);
    assert_eq!(model.capacity(), plus(&[lend(), loan()]));
    let mut routing = Routing(5);
    for _ in 0..400 {
        round(&mut model, &routing.pick(0, 64, 4));
    }
    assert_eq!(model.occupancy(), plus(&[lend(), loan()]), "warm: every pool full");
    let before = model.clone();
    let ring = model.hand_back();
    assert_eq!(ring.slots, lend().slots);
    assert_eq!((model.capacity(), model.lent_slots()), (plus(&[loan()]), loan().slots), "the loan stays lent");
    assert!(!model.is_lent() && model.is_solo_lent());
    let catalog = model.catalog().clone();
    for c in [GU_K2, GU_K4, DN_K2, DN_K4] {
        let gone = ring.evictions.iter().filter(|&&id| catalog.class_of(id).index() == c).count() as u32;
        assert_eq!(gone, lend().slots[c], "class {c}: the ring's slots' worth of its oldest");
        assert_eq!(model.occupancy()[c], plus(&[loan()])[c]);
    }
    assert!(ring.evictions.iter().all(|&id| before.is_resident(id) && !model.is_resident(id)));
    model.step(&LayerStep::prefill(0, &[1, 2, 3])).expect("a prefill at the chunk, the loan lent");
    assert_eq!(model.set_lend(lend()), Err("lending is set while memory is lent".to_owned()));

    let solo = model.hand_back_solo();
    assert_eq!(solo.slots, loan().slots);
    assert_eq!((model.capacity(), model.lent_slots()), (capacity(), [0; KClass::COUNT]));
    assert!(!model.is_solo_lent());
    assert_eq!(model.hand_back_solo(), Default::default(), "nothing lent, nothing handed back");
    assert_eq!(model.occupancy(), capacity(), "each class its own slots, full");
    assert_eq!(model.lend_solo(), loan().slots);
    let out = round(&mut model, &[60, 61, 62, 63]);
    assert!(out.evictions.is_empty(), "the loan's slots come back free: {out:?}");
    assert_eq!(model.lend_counts(), LendCounts { lends: 3, hand_backs: 2 });
}

/// GitHub #934: the loan and the ring share a class's room to fill, the one
/// lent first taking it first; a class near its projections is lent fewer.
#[test]
fn the_loan_and_the_ring_share_a_class_s_room_to_fill() {
    let mut cap = capacity();
    cap[GU_K2] = 25;
    let mut model = ResidencyModel::new(two_class_catalog(), no_prefetch(cap));
    let pinned: Vec<ProjectionId> = (0..2u16).flat_map(|e| Projection::ALL.map(|p| ProjectionId::new(0, e, p))).collect();
    assert_eq!(model.pin(&pinned), 4);
    model.set_lend(lend()).expect("lend");
    model.set_solo_lend(loan()).expect("the loan");
    // 32 K = 2 gate/up projections, 2 pinned: 30 usable, 25 held, 5 more.
    assert_eq!(model.lend_solo()[GU_K2], 4);
    assert_eq!(model.lend()[GU_K2], 1);
    assert_eq!(model.capacity()[GU_K2], 30);
    model.hand_back();
    assert_eq!(model.capacity()[GU_K2], 29, "the ring's one slot back");
    model.hand_back_solo();
    assert_eq!(model.capacity(), cap);
}

/// A class never gets more lent slots than it has projections outside the
/// pinned hot set beyond its capacity.
#[test]
fn a_class_is_lent_no_more_slots_than_it_has_projections_to_fill() {
    let mut cap = capacity();
    cap[GU_K2] = 28;
    let mut model = ResidencyModel::new(two_class_catalog(), no_prefetch(cap));
    let pinned: Vec<ProjectionId> = (0..2u16).flat_map(|e| Projection::ALL.map(|p| ProjectionId::new(0, e, p))).collect();
    assert_eq!(model.pin(&pinned), 4);
    model.set_lend(lend()).expect("lend");
    // 32 K = 2 gate/up projections, 2 pinned: 30 usable, 28 held, 2 more.
    let gained = model.lend();
    assert_eq!(gained[GU_K2], 2);
    assert_eq!(gained[DN_K2], 8);
    assert_eq!(model.capacity()[GU_K2], 30);
    model.hand_back();
    assert_eq!(model.capacity(), cap);
}

/// With rebalancing, lending never moves a lent slot between classes and
/// never lets a donor give its own slots below its minimum: through lend and
/// hand-back cycles, every class keeps `min_slots` of its own, and after
/// every hand-back the pools hold no more bytes than at load.
#[test]
fn with_rebalancing_a_hand_back_keeps_every_class_s_minimum() {
    let catalog = two_class_catalog();
    let mut model = ResidencyModel::new(catalog.clone(), no_prefetch(capacity()));
    let rebalance = Rebalance { period_rounds: 3, extent_bytes: 4000, ratio_permille: 1000, min_gain_permille: 0, min_slots: 4 };
    model.set_rebalance(rebalance).expect("rebalance");
    model.set_lend(lend()).expect("lend");
    let bytes = |m: &ResidencyModel| -> u64 {
        m.capacity().iter().zip(KClass::ALL).map(|(&s, c)| u64::from(s) * catalog.slot_bytes(c)).sum()
    };
    let start = bytes(&model);
    let lent_bytes = lend().bytes(&catalog);
    let mut routing = Routing(29);
    let mut schedule = LendSchedule::new(5);
    for r in 0..6000u32 {
        if r % 97 == 0 {
            if schedule.prefill() {
                model.hand_back();
            }
            assert!(bytes(&model) <= start, "round {r}: {} bytes after the hand-back, {start} at load", bytes(&model));
            model.step(&LayerStep::prefill(0, &routing.pick(0, 64, 6))).expect("a prefill once handed back");
        }
        if schedule.round() {
            model.lend();
        }
        // The K = 2 experts for a while, then the K = 4 ones, so extents move both ways.
        let experts = if (r / 1500) % 2 == 0 { routing.pick(0, 32, 4) } else { routing.pick(32, 32, 4) };
        round(&mut model, &experts);
        let own: Vec<u32> = model.capacity().iter().zip(model.lent_slots()).map(|(c, l)| c - l).collect();
        for c in [GU_K2, GU_K4, DN_K2, DN_K4] {
            assert!(own[c] >= rebalance.min_slots, "round {r}: class {c} keeps {} own slots", own[c]);
        }
        assert!(bytes(&model) <= start + lent_bytes, "round {r}");
    }
    assert!(model.transfers() > 0, "extents moved");
    assert!(model.lend_counts().hand_backs > 10, "{:?}", model.lend_counts());
}

/// GitHub #784 (spec #781, ADR 0055): a pinned projection is never evicted,
/// by a step, a transfer or a hand-back, and stays resident through every
/// lend and hand-back, with lending, with rebalancing and with both on.
#[test]
fn pinned_projections_are_never_evicted_with_lending_rebalancing_or_both() {
    let catalog = two_class_catalog();
    // Two experts of each K, both their projections: the hottest of the routing.
    let pinned: Vec<ProjectionId> =
        [0u16, 1, 32, 33].iter().flat_map(|&e| Projection::ALL.map(|p| ProjectionId::new(0, e, p))).collect();
    let rebalance = Rebalance { period_rounds: 3, extent_bytes: 4000, ratio_permille: 1000, min_gain_permille: 0, min_slots: 4 };
    for (lends, rebalances) in [(true, false), (false, true), (true, true)] {
        let at = format!("lending {lends}, rebalancing {rebalances}");
        let mut model = ResidencyModel::new(catalog.clone(), no_prefetch(capacity()));
        assert_eq!(model.pin(&pinned), pinned.len(), "{at}");
        if rebalances {
            model.set_rebalance(rebalance).expect("rebalance");
        }
        if lends {
            model.set_lend(lend()).expect("lend");
        }
        let never_pinned = |evicted: &[ProjectionId]| evicted.iter().all(|id| !pinned.contains(id));
        let mut routing = Routing(53);
        let mut schedule = LendSchedule::new(2);
        let (mut evicted, mut handed_back) = (0, 0);
        for r in 0..6000u32 {
            if r % 89 == 0 {
                if schedule.prefill() {
                    let back = model.hand_back();
                    assert!(never_pinned(&back.evictions), "{at}, round {r}: a hand-back evicted a pinned projection");
                    handed_back += back.evictions.len();
                }
                let out = model.step(&LayerStep::prefill(0, &routing.pick(0, 64, 6))).expect("a prefill once handed back");
                assert!(never_pinned(&out.evictions), "{at}, round {r}: a prefill evicted a pinned projection");
            }
            if schedule.round() {
                model.lend();
            }
            // The pinned experts among the K = 2 ones for a while, then the K = 4 ones.
            let experts = if (r / 1500) % 2 == 0 { routing.pick(0, 32, 4) } else { routing.pick(32, 32, 4) };
            let out = round(&mut model, &experts);
            evicted += out.evictions.len();
            assert!(never_pinned(&out.evictions), "{at}, round {r}: {out:?}");
            assert!(pinned.iter().all(|&id| model.is_pinned(id) && model.is_resident(id)), "{at}, round {r}");
        }
        assert!(evicted > 0, "{at}: the pools evict");
        assert_eq!(handed_back > 0, lends, "{at}: the hand-backs evict");
        assert_eq!(model.transfers() > 0, rebalances, "{at}: extents move");
    }
}

/// Lending set but never lent changes no step: the same outcomes, step for
/// step, as a model without it, rebalancing on.
#[test]
fn lending_set_but_never_lent_changes_no_step() {
    let mut plain = ResidencyModel::new(two_class_catalog(), no_prefetch(capacity()));
    plain.set_rebalance(Rebalance { period_rounds: 3, extent_bytes: 4000, ratio_permille: 1000, min_gain_permille: 0, min_slots: 4 }).expect("rebalance");
    let mut lending = plain.clone();
    lending.set_lend(lend()).expect("lend");
    let mut routing = Routing(41);
    for r in 0..3000 {
        let experts = if r < 1500 { routing.pick(0, 32, 4) } else { routing.pick(32, 32, 4) };
        assert_eq!(round(&mut lending, &experts), round(&mut plain, &experts), "round {r}");
        assert_eq!(lending.hand_back(), Default::default());
    }
}

// ---------------------------------------------------------------------------
// The study over the converter's traces (machine-local, `--ignored`).

fn root() -> Option<PathBuf> {
    let path = PathBuf::from(std::env::var_os("IGNIS_FLASH_NEXT_TRACES")?);
    (path.join("work/converter.json").is_file() && path.join("traces").is_dir()).then_some(path)
}

struct Chunk {
    id: u64,
    layers: usize,
    experts: Vec<i16>,
    lookahead: Vec<i16>,
    tokens: usize,
}

impl Chunk {
    fn selected(&self, token: usize, layer: usize) -> &[i16] {
        let at = (token * self.layers + layer) * TOP_K;
        &self.experts[at..at + TOP_K]
    }

    fn lookahead(&self, token: usize, layer: usize, width: usize) -> &[i16] {
        let at = (token * self.layers + layer) * LOOKAHEAD;
        &self.lookahead[at..at + width.min(LOOKAHEAD)]
    }
}

struct Study {
    catalog: ExpertCatalog,
    traffic: ExpertTraffic,
    chunks: Vec<Chunk>,
}

fn read_i16(path: &Path) -> Vec<i16> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    bytes.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect()
}

fn k_of(k2: &serde_json::Value) -> KBits {
    let k2 = k2.as_u64().expect("k2 is an integer");
    KBits::from_half_bits(k2 as u32).unwrap_or_else(|| panic!("k2 {k2} is not a K class"))
}

/// `expert_residency_rebalance.rs`'s loader: the test set's chunks, every
/// domain, in index order.
fn load(root: &Path) -> Study {
    let text = std::fs::read_to_string(root.join("work/converter.json")).expect("converter.json");
    let json: serde_json::Value = serde_json::from_str(&text).expect("json");
    let k_layers = json["k_map"]["layers"].as_array().expect("k_map");
    let mut map = Vec::new();
    for layer in k_layers {
        let gu = layer["gu"].as_array().expect("gu");
        let dn = layer["dn"].as_array().expect("dn");
        map.extend(gu.iter().zip(dn).map(|(g, d)| (k_of(g), k_of(d))));
    }
    let layers = k_layers.len();
    let experts = map.len() / layers;
    let mut slot_bytes = [0u64; KClass::COUNT];
    for class in json["k_classes"].as_array().expect("k_classes") {
        let name = class["class"].as_str().expect("class");
        let (proj, k) = name.split_once('-').expect("gu-K or dn-K");
        let projection = if proj == "gu" { Projection::GateUp } else { Projection::Down };
        let k: f64 = k.parse().expect("K");
        let k = KBits::from_half_bits((2.0 * k) as u32).expect("a K class");
        slot_bytes[KClass::new(projection, k).index()] = class["record_bytes"].as_u64().expect("record_bytes");
    }
    let catalog = ExpertCatalog::new(layers as u16, experts as u16, map, slot_bytes).expect("catalog");
    let counts = json["expert_traffic"]["layers"]
        .as_array()
        .expect("expert_traffic")
        .iter()
        .flat_map(|l| l["counts"].as_array().expect("counts").iter().map(|c| c.as_u64().expect("count")))
        .collect();
    let traffic = ExpertTraffic::new(&catalog, counts).expect("expert_traffic covers the K map");
    let mut chunks = Vec::new();
    for entry in std::fs::read_dir(root.join("traces")).expect("traces") {
        let dir = entry.expect("entry").path();
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).expect("manifest")).expect("manifest json");
        if manifest["set"].as_str() != Some("test") {
            continue;
        }
        let all_experts = read_i16(&dir.join("experts.i16"));
        let all_lookahead = read_i16(&dir.join("lookahead.i16"));
        let ids = manifest["chunks"].as_array().expect("chunks");
        let valid = manifest["valid"].as_array().expect("valid");
        let mut start = 0usize;
        for (id, valid) in ids.iter().zip(valid) {
            let tokens = valid.as_u64().expect("valid") as usize;
            let span = |per: usize, all: &[i16]| all[start * layers * per..(start + tokens) * layers * per].to_vec();
            chunks.push(Chunk {
                id: id.as_u64().expect("chunk index"),
                layers,
                experts: span(TOP_K, &all_experts),
                lookahead: span(LOOKAHEAD, &all_lookahead),
                tokens,
            });
            start += tokens;
        }
    }
    chunks.sort_by_key(|c| c.id);
    Study { catalog, traffic, chunks }
}

/// The served expert cache the VRAM analysis replayed as tonight's
/// (`analysis-4-vram.md`: these bytes give the served log's LRU slots
/// exactly, MTP on, 2 GiB pinned).
const SERVED_CACHE_BYTES: u64 = 17_402_912_848;
const PINNED_BYTES: u64 = 2 << 30;
/// The widest decode step's rows at that load: 3 lanes x (k + 1), k = 1.
const MIN_ROWS: u32 = 6;
/// The prompt each turn prefills before it decodes: what a turn of an agent
/// conversation with prompt reuse sends new (a tool result, a message).
const PROMPT_TOKENS: usize = 512;

/// The plan's request at `cache_bytes` of expert cache.
fn request(study: &Study, cache_bytes: u64) -> ExpertCacheRequest<'_> {
    let catalog = &study.catalog;
    let ring = prefill_staging_ring_bytes(catalog);
    let tables = residency_table_bytes(u64::from(catalog.layers()), u64::from(catalog.experts()), 8192, DEFAULT_PREFETCH_WIDTH as u64);
    ExpertCacheRequest {
        budget_bytes: cache_bytes + ring + tables,
        planned_bytes: 0,
        staging_ring_bytes: ring,
        table_bytes: tables,
        floor_bytes: 0,
        allow_below_floor: false,
        catalog,
        traffic: &study.traffic,
        min_slots: min_slots_per_class(MIN_ROWS, TOP_K as u32, DEFAULT_PREFETCH_WIDTH as u32),
    }
}

/// The served load's LRU pools at `cache_bytes` and the pinned hot set.
fn pools(study: &Study, cache_bytes: u64) -> ([u32; KClass::COUNT], Vec<ProjectionId>) {
    let req = request(study, cache_bytes);
    let plan = plan_expert_cache(&req).expect("plan");
    let pinned = pin_hot_experts(&study.catalog, &study.traffic, plan.capacity(), req.min_slots, PINNED_BYTES);
    (pinned.lru_capacity(plan.capacity()), pinned.projections)
}

/// A warm-started served model: rebalancing at the server's defaults, and
/// lending `lend` if given.
fn served_model(study: &Study, cache_bytes: u64, lend: Option<Lend>) -> ResidencyModel {
    let (capacity, pinned) = pools(study, cache_bytes);
    let mut model = ResidencyModel::new(
        study.catalog.clone(),
        PolicyConfig {
            capacity,
            prefetch_width: DEFAULT_PREFETCH_WIDTH,
            prefill_prefetch_width: TOP_K,
            prefetch_budget: Some(default_prefetch_budget()),
        },
    );
    model.pin(&pinned);
    let min = min_slots_per_class(MIN_ROWS, TOP_K as u32, DEFAULT_PREFETCH_WIDTH as u32);
    model.set_rebalance(Rebalance { period_rounds: 16, extent_bytes: 64 << 20, ratio_permille: 3000, min_gain_permille: 100, min_slots: min }).expect("rebalance");
    if let Some(lend) = lend {
        model.set_lend(lend).expect("lend");
    }
    model.warm_start(&warm_start_order(&study.traffic));
    model
}

#[derive(Clone, Copy)]
struct Token {
    chunk: usize,
    at: usize,
}

/// Every token of the study in chunk order, cut into `lanes` streams.
fn streams(study: &Study, lanes: usize) -> Vec<Vec<Token>> {
    let all: Vec<Token> = (0..study.chunks.len())
        .flat_map(|chunk| (0..study.chunks[chunk].tokens).map(move |at| Token { chunk, at }))
        .collect();
    let per = all.len() / lanes;
    (0..lanes).map(|l| all[l * per..(l + 1) * per].to_vec()).collect()
}

#[derive(Default, Clone, Copy, Debug)]
struct Tally {
    decoded: u64,
    rounds: u64,
    lent_rounds: u64,
    demand_bytes: u64,
    prefetch_bytes: u64,
    prefill_tokens: u64,
    prefill_bytes: u64,
    prefills: u64,
    lends: u64,
    hand_backs: u64,
    /// The bytes of the projections the hand-backs evicted.
    hand_back_evicted_bytes: u64,
    /// The lent slots' bytes at each hand-back: at most what its copy moves,
    /// VRAM to VRAM (the survivors in the lent memory).
    hand_back_lent_bytes: u64,
}

/// One lane's prefill of `tokens`: a prefill step per layer, the union of
/// the tokens' selections, each token's lookahead row for the next layer.
fn prefill(model: &mut ResidencyModel, study: &Study, tokens: &[Token], tally: &mut Tally) {
    let layers = usize::from(model.catalog().layers());
    for layer in 0..layers {
        let union: Vec<u16> = tokens
            .iter()
            .flat_map(|t| study.chunks[t.chunk].selected(t.at, layer).iter().map(|&e| e as u16))
            .collect::<BTreeSet<u16>>()
            .into_iter()
            .collect();
        let ahead: Vec<Vec<u16>> = if layer + 1 < layers {
            tokens
                .iter()
                .map(|t| study.chunks[t.chunk].lookahead(t.at, layer, TOP_K).iter().filter(|&&e| e >= 0).map(|&e| e as u16).collect())
                .collect()
        } else {
            Vec::new()
        };
        let refs: Vec<&[u16]> = ahead.iter().map(Vec::as_slice).collect();
        let out = model.step(&LayerStep::prefill(layer as u16, &union).lookahead(&refs)).expect("prefill step");
        tally.prefill_bytes += out.bytes_moved;
    }
    tally.prefill_tokens += tokens.len() as u64;
    tally.prefills += 1;
}

/// One decode round of `tokens`, one per lane.
fn decode(model: &mut ResidencyModel, study: &Study, tokens: &[Token], tally: &mut Tally) {
    let layers = usize::from(model.catalog().layers());
    for layer in 0..layers {
        let union: Vec<u16> = tokens
            .iter()
            .flat_map(|t| study.chunks[t.chunk].selected(t.at, layer).iter().map(|&e| e as u16))
            .collect::<BTreeSet<u16>>()
            .into_iter()
            .collect();
        let ahead: Vec<Vec<u16>> = if layer + 1 < layers {
            tokens
                .iter()
                .map(|t| {
                    study.chunks[t.chunk]
                        .lookahead(t.at, layer, DEFAULT_PREFETCH_WIDTH)
                        .iter()
                        .filter(|&&e| e >= 0)
                        .map(|&e| e as u16)
                        .collect()
                })
                .collect()
        } else {
            Vec::new()
        };
        let refs: Vec<&[u16]> = ahead.iter().map(Vec::as_slice).collect();
        let out = model.step(&LayerStep::decode(layer as u16, &union).lookahead(&refs)).expect("decode step");
        let catalog = model.catalog();
        tally.demand_bytes += out.misses.iter().map(|(p, _)| catalog.bytes(*p)).sum::<u64>();
        tally.prefetch_bytes += out.prefetches.iter().map(|(p, _)| catalog.bytes(*p)).sum::<u64>();
    }
    tally.decoded += tokens.len() as u64;
    tally.rounds += 1;
    tally.lent_rounds += u64::from(model.is_lent());
}

/// Turns of a prompt of [`PROMPT_TOKENS`] and `decodes` decoded tokens on
/// every lane, lane `l`'s first turn `l / lanes` of a turn shorter so the
/// lanes' prefills interleave with the others' rounds; a lane's prefill runs
/// between two rounds. `schedule` lends and hands back.
fn turns(model: &mut ResidencyModel, study: &Study, lanes: &[Vec<Token>], decodes: usize, mut schedule: Option<LendSchedule>) -> Tally {
    let n = lanes.len();
    let mut at = vec![0usize; n];
    let mut left: Vec<usize> = vec![0; n];
    let mut first = vec![true; n];
    let mut tally = Tally::default();
    let catalog = model.catalog().clone();
    loop {
        for l in 0..n {
            if left[l] > 0 {
                continue;
            }
            if at[l] + PROMPT_TOKENS + decodes > lanes[l].len() {
                return tally;
            }
            if let Some(s) = schedule.as_mut() {
                if s.prefill() {
                    let lent = model.lent_slots();
                    let r = model.hand_back();
                    tally.hand_backs += 1;
                    tally.hand_back_evicted_bytes += r.evictions.iter().map(|id| catalog.bytes(*id)).sum::<u64>();
                    tally.hand_back_lent_bytes += Lend { slots: lent }.bytes(&catalog);
                }
            }
            prefill(model, study, &lanes[l][at[l]..at[l] + PROMPT_TOKENS], &mut tally);
            at[l] += PROMPT_TOKENS;
            left[l] = if first[l] { decodes - l * decodes / n } else { decodes };
            first[l] = false;
        }
        if let Some(s) = schedule.as_mut() {
            if s.round() {
                model.lend();
                tally.lends += 1;
            }
        }
        let round: Vec<Token> = (0..n).map(|l| lanes[l][at[l]]).collect();
        decode(model, study, &round, &mut tally);
        for l in 0..n {
            at[l] += 1;
            left[l] -= 1;
        }
    }
}

#[test]
#[ignore = "machine-local: IGNIS_FLASH_NEXT_TRACES, minutes of CPU"]
fn lending_study() {
    let Some(root) = root() else {
        // Under the GPU profile a missing fixture fails (ADR 0006): returning here counted a pass that ran nothing (GitHub #901).
        ignis_core::gpu_profile::skip_or_fail("IGNIS_FLASH_NEXT_TRACES names no converter traces (work/converter.json and traces/)");
        return;
    };
    let study = load(&root);
    let catalog = &study.catalog;
    let ring = prefill_staging_ring_bytes(catalog);
    let lend = lend_slots(&request(&study, SERVED_CACHE_BYTES), ring).expect("lent slots");
    let (capacity, _) = pools(&study, SERVED_CACHE_BYTES);
    println!(
        "traces {} ({} test chunks); cache {SERVED_CACHE_BYTES} bytes, LRU slots {capacity:?}; ring {ring} bytes lent as {:?} ({} bytes)",
        root.display(),
        study.chunks.len(),
        lend.slots,
        lend.bytes(catalog)
    );
    let decodes = [50usize, 150, 300, 1000, 4000];
    // (arm, cache bytes, lending: the schedule's quiet rounds)
    // The default (`DEFAULT_LEND_AFTER_ROUNDS`, 0) and the waits that chose it.
    let mut arms: Vec<(String, u64, Option<u32>)> = vec![("today".into(), SERVED_CACHE_BYTES, None)];
    for k in [0u32, 32, 128] {
        arms.push((format!("lend after {k}"), SERVED_CACHE_BYTES, Some(k)));
    }
    assert!(arms.iter().any(|a| a.2 == Some(DEFAULT_LEND_AFTER_ROUNDS)), "the default is among the arms");
    arms.push(("cache + ring, never handed back".into(), SERVED_CACHE_BYTES + ring, None));
    let mut jobs = Vec::new();
    for lanes in [1usize, 3] {
        for &n in &decodes {
            for (a, _) in arms.iter().enumerate() {
                jobs.push((lanes, n, a));
            }
        }
    }
    // Longest first, at most six threads: timing runs share this machine.
    jobs.sort_by_key(|&(lanes, n, _)| std::cmp::Reverse(n * 10 + lanes));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let done = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..6 {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(&(lanes, n, a)) = jobs.get(i) else { break };
                let (_, cache, after) = &arms[a];
                let mut model = served_model(&study, *cache, after.map(|_| lend));
                let tally = turns(&mut model, &study, &streams(&study, lanes), n, after.map(LendSchedule::new));
                eprintln!("done: {lanes} lane(s), N {n}, {}", arms[a].0);
                done.lock().unwrap().push(((lanes, n, a), tally));
            });
        }
    });
    let results = done.into_inner().unwrap();
    let get = |lanes: usize, n: usize, a: usize| results.iter().find(|(k, _)| *k == (lanes, n, a)).expect("ran").1;
    let per_token = |x: u64, t: &Tally| x as f64 / t.decoded as f64 / 1e6;
    let mut verdicts = Vec::new();
    for lanes in [1usize, 3] {
        println!("\n== {lanes} lane(s), prompt {PROMPT_TOKENS} tokens per turn");
        println!(
            "{:6} | {:34} | {:>9} {:>8} | {:>9} {:>9} | {:>8} {:>7} | {:>9} {:>11} {:>11}",
            "N", "arm", "demand", "vs today", "prefetch", "prefill", "lent", "hand-", "evicted", "lent bytes", "ms/token"
        );
        println!(
            "{:6} | {:34} | {:>9} {:>8} | {:>9} {:>9} | {:>8} {:>7} | {:>9} {:>11} {:>11}",
            "", "", "MB/token", "", "MB/token", "MB/turn", "rounds", "backs", "MB/back", "MB/token", "link+copy"
        );
        for &n in &decodes {
            let today = get(lanes, n, 0);
            for (a, (arm, _, after)) in arms.iter().enumerate() {
                let t = get(lanes, n, a);
                let demand = per_token(t.demand_bytes, &t);
                let change = demand / per_token(today.demand_bytes, &today) - 1.0;
                // The link at 12.3 GB/s, the hand-back's copy VRAM to VRAM at
                // an assumed 900 GB/s (both its reads and writes on the card).
                let ms = (t.demand_bytes as f64 / 12.3e9 + t.hand_back_lent_bytes as f64 / 900e9) / t.decoded as f64 * 1e3;
                println!(
                    "{n:6} | {arm:34} | {demand:9.2} {:>+7.1}% | {:9.2} {:9.1} | {:7.1}% {:7} | {:9.1} {:11.2} {:11.3}",
                    change * 100.0,
                    per_token(t.prefetch_bytes, &t),
                    t.prefill_bytes as f64 / t.prefills.max(1) as f64 / 1e6,
                    t.lent_rounds as f64 / t.rounds as f64 * 100.0,
                    t.hand_backs,
                    t.hand_back_evicted_bytes as f64 / t.hand_backs.max(1) as f64 / 1e6,
                    per_token(t.hand_back_lent_bytes, &t),
                    ms,
                );
                if *after == Some(DEFAULT_LEND_AFTER_ROUNDS) {
                    verdicts.push((lanes, n, change));
                }
            }
        }
    }
    println!();
    for &(lanes, n, change) in &verdicts {
        println!("verdict input: {lanes} lane(s), N {n}: demand bytes {:+.1}% against today", change * 100.0);
    }
    for &(lanes, n, change) in &verdicts {
        if n >= 300 {
            assert!(change <= -0.15, "{lanes} lane(s), N {n}: lending cut demand bytes by {:.1}%, short of 15%", -change * 100.0);
        }
        if n == 50 {
            assert!(change <= 0.03, "{lanes} lane(s), N 50: lending raised demand bytes by {:.1}%", change * 100.0);
        }
    }
    assert_eq!(verdicts.len(), 2 * decodes.len());
}
