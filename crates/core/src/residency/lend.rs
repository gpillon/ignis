//! **Lending** the prefill staging ring to the expert cache while no prefill
//! runs (the policy model's [`ResidencyModel::lend`](super::ResidencyModel::lend)
//! and [`hand_back`](super::ResidencyModel::hand_back)): what it is cut into at
//! load ([`lend_slots`]) and when a load lends and hands back
//! ([`LendSchedule`]).
//!
//! The ring holds two layers' worth of expert projections, read only by a
//! prefill chunk and an image encode (ADR 0087); a decode miss takes an LRU
//! victim and never stages. So during decode its bytes can hold LRU slots of
//! the class pools, and before a prefill or an encode they go back, the
//! coldest projections of each class evicted and the survivors copied out of
//! the ring. The ring's bytes are the same bytes at both times: no line of
//! the VRAM plan changes size.

use super::class::{ExpertCatalog, KClass};
use super::plan::{expected_hit_rate, plan_expert_cache, ClassPool, ExpertCachePlan, ExpertCacheRequest, ExpertCachePlanError};
use super::policy::Lend;

/// The decode rounds with no prefill a load waits before it lends by
/// default (`vram.expert_lend_after_rounds`): none, the first round after a
/// prefill lends. A hand-back evicts each class's coldest projections, what
/// a cache that never lent would not hold either, so it re-fetches
/// nothing over the link that such a cache would not; it costs the
/// device-to-device copy of the survivors. On the converter's traces
/// (`crates/core/tests/expert_residency_lend.rs`, a 512-token prompt per
/// turn) lending at once cut demand bytes per decoded token by 8% at 50
/// tokens a turn and 18-21% from 300 at one lane, 17% and 21-22% at three
/// lanes whose prefills interleave; waiting 32 rounds kept three lanes'
/// staggered prefills from ever lending at 50 tokens a turn and cut only
/// 13% at 300.
pub const DEFAULT_LEND_AFTER_ROUNDS: u32 = 0;

/// How a load asks to lend its staging ring (`vram.expert_lend*`): the
/// decode rounds with no prefill before it lends ([`LendSchedule`]) and the
/// bytes its lent slots are cut into extents of (the device's hand-back
/// copies one extent at a time).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertLend {
    pub after_rounds: u32,
    pub extent_bytes: u64,
}

/// The LRU slots per class `lent_bytes` are cut into: the slots the expert
/// cache's split ([`plan_expert_cache`]) would add to each class were the
/// cache `lent_bytes` larger -- the split of `request` with that much more
/// budget, less the split of `request` -- in no more bytes than `lent_bytes`
/// (a class whose share does not fit gives up slots, the class lending the
/// most bytes first, ties to the lower class).
pub fn lend_slots(request: &ExpertCacheRequest<'_>, lent_bytes: u64) -> Result<Lend, ExpertCachePlanError> {
    let now = plan_expert_cache(request)?;
    let larger = plan_expert_cache(&ExpertCacheRequest { budget_bytes: request.budget_bytes + lent_bytes, ..*request })?;
    Ok(fit_slots(request.catalog, now.capacity(), larger.capacity(), lent_bytes))
}

/// `larger` less `now`, per class, trimmed to `bytes`.
fn fit_slots(catalog: &ExpertCatalog, now: [u32; KClass::COUNT], larger: [u32; KClass::COUNT], bytes: u64) -> Lend {
    let mut lend = Lend { slots: std::array::from_fn(|c| larger[c].saturating_sub(now[c])) };
    while lend.bytes(catalog) > bytes {
        let most = most_bytes(catalog, |c| lend.slots[c]).expect("some class lends bytes");
        lend.slots[most] -= 1;
    }
    lend
}

/// The class whose `slots(c)` slots weigh the most bytes over `catalog`, of
/// those with any; ties to the lower class.
fn most_bytes(catalog: &ExpertCatalog, slots: impl Fn(usize) -> u32) -> Option<usize> {
    (0..KClass::COUNT)
        .filter(|&c| slots(c) > 0)
        .max_by_key(|&c| (u64::from(slots(c)) * catalog.slot_bytes_at(c), std::cmp::Reverse(c)))
}

/// GitHub #1016 (ADR 0113): a load's own pools on the solo read's loan, and
/// the LRU slots per class the loan is lent as. `request` asks for the cache
/// less the loan's `lent_bytes`, every class first given its widest decode
/// step's slots (its `min_slots`); `whole` is the split of the cache with the
/// loan, and `pinned` the fixed part it holds per class, which the own pools
/// keep expert for expert.
///
/// The own pools are `request`'s split, each class holding beside its fixed
/// experts `selection` LRU slots (that step's selection, its lookahead aside)
/// or every projection it has outside them: a class short of that takes the
/// slots, one at a time, from the class with the most bytes above it. Their
/// expected hit rate is their own, and they are short of their cache by less
/// than two slots. With the loan out only a prefill runs, which stages what
/// finds no free slot, and a decode step after the loan's lend failed finds
/// its selection's room ([`ResidencyModel::step`](super::ResidencyModel::step)
/// refuses one that does not).
///
/// The loan is lent as the slots that give each class back its pool of
/// `whole`, in no more than `lent_bytes`. Where they take more, a slot of the
/// class lending the most bytes goes: dropped where the class still writes
/// with its step's slots, else moved into the own pools where their bytes
/// hold it. `None` where the loan is not held: the cache less the loan cannot
/// hold the fixed part with each class's selection beside it, or the loan's
/// slots cannot give every class back its step.
pub fn solo_loan_pools(
    request: &ExpertCacheRequest<'_>,
    lent_bytes: u64,
    whole: [u32; KClass::COUNT],
    pinned: [u32; KClass::COUNT],
    selection: u32,
) -> Result<Option<(ExpertCachePlan, Lend)>, ExpertCachePlanError> {
    let smaller = plan_expert_cache(request)?;
    let catalog = request.catalog;
    let (slot, counts) = (|c: usize| catalog.slot_bytes_at(c), catalog.class_counts());
    // The slots a class holds for its pins and `lru` LRU slots, or every projection it has outside the pins.
    let holding = |c: usize, lru: u32| pinned[c] + (counts[c] - u64::from(pinned[c])).min(u64::from(lru)) as u32;
    let (read, step) = (|c: usize| holding(c, selection), |c: usize| holding(c, request.min_slots));
    let mut own = smaller.capacity();
    let mut pooled = smaller.pooled_bytes();
    for c in 0..KClass::COUNT {
        if own[c] < read(c) {
            pooled += u64::from(read(c) - own[c]) * slot(c);
            own[c] = read(c);
        }
    }
    while pooled > smaller.pooled_bytes() {
        let Some(donor) = most_bytes(catalog, |c| own[c] - read(c)) else { return Ok(None) };
        own[donor] -= 1;
        pooled -= slot(donor);
    }
    let mut lend = Lend { slots: std::array::from_fn(|c| whole[c].saturating_sub(own[c])) };
    while lend.bytes(catalog) > lent_bytes {
        let room = smaller.cache_bytes - pooled;
        if let Some(c) = most_bytes(catalog, |c| if own[c] + lend.slots[c] > step(c) { lend.slots[c] } else { 0 }) {
            lend.slots[c] -= 1;
        } else if let Some(c) = most_bytes(catalog, |c| if slot(c) <= room { lend.slots[c] } else { 0 }) {
            lend.slots[c] -= 1;
            own[c] += 1;
            pooled += slot(c);
        } else {
            return Ok(None);
        }
    }
    let slots: [u64; KClass::COUNT] = std::array::from_fn(|c| u64::from(own[c]));
    let pools = std::array::from_fn(|c| ClassPool { slots: own[c], bytes: slots[c] * slot(c) });
    let expected_hit_rate = expected_hit_rate(catalog, request.traffic, &slots);
    Ok(Some((ExpertCachePlan { pools, expected_hit_rate, ..smaller }, lend)))
}

/// When a load lends and hands back: it lends before a decode round once
/// `after_rounds` rounds have run since the last prefill (or since the load;
/// 0, before the first one), and hands back before the next prefill or image
/// encode. Each lane's prefill interleaves with the other lanes' rounds, so
/// with several lanes every prefill hands back, and each hand-back copies up
/// to the whole ring device to device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LendSchedule {
    after_rounds: u32,
    /// Decode rounds since the last prefill, saturating.
    quiet: u32,
    lent: bool,
}

impl LendSchedule {
    pub fn new(after_rounds: u32) -> Self {
        Self { after_rounds, quiet: 0, lent: false }
    }

    pub fn after_rounds(&self) -> u32 {
        self.after_rounds
    }

    /// Whether memory is lent now, as this schedule decided.
    pub fn is_lent(&self) -> bool {
        self.lent
    }

    /// A decode round is about to run: whether to lend before it.
    pub fn round(&mut self) -> bool {
        if self.lent {
            return false;
        }
        self.quiet = self.quiet.saturating_add(1);
        self.lent = self.quiet > self.after_rounds;
        self.lent
    }

    /// A prefill or an image encode is about to run: whether to hand back
    /// before it.
    pub fn prefill(&mut self) -> bool {
        self.quiet = 0;
        std::mem::replace(&mut self.lent, false)
    }

    /// [`Self::round`] around the device's lend, `lend`, called when the
    /// round lends: a lend that fails counts as lent, since the device may
    /// hold lent slots after it (a lend whose wait failed), so the next
    /// prefill or encode hands back, which does nothing on a device that
    /// lent nothing, and the host and the device agree again.
    pub fn round_with<E>(&mut self, lend: impl FnOnce() -> Result<(), E>) -> Result<bool, E> {
        let lends = self.round();
        if lends {
            lend()?;
        }
        Ok(lends)
    }

    /// [`Self::prefill`] around the device's hand-back, `hand_back`, called
    /// when memory is lent: the schedule moves only once it succeeded, so a
    /// failed hand-back leaves the memory lent and the next prefill or encode
    /// hands back again, never staging over lent slots.
    pub fn prefill_with<E>(&mut self, hand_back: impl FnOnce() -> Result<(), E>) -> Result<bool, E> {
        if self.lent {
            hand_back()?;
        }
        Ok(self.prefill())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::residency::KBits;

    #[test]
    fn a_schedule_lends_after_its_quiet_rounds_and_hands_back_at_a_prefill() {
        let mut s = LendSchedule::new(2);
        assert_eq!([s.round(), s.round(), s.round(), s.round()], [false, false, true, false]);
        assert!(s.is_lent());
        assert!(s.prefill(), "the prefill hands back");
        assert!(!s.prefill(), "nothing lent, nothing handed back");
        // The count restarts at every prefill.
        assert_eq!([s.round(), s.round()], [false, false]);
        assert!(!s.prefill());
        assert_eq!([s.round(), s.round(), s.round()], [false, false, true]);
        // 0: the first round after a prefill lends.
        let mut s = LendSchedule::new(0);
        assert!(s.round());
        assert!(s.prefill());
        assert!(s.round());
    }

    /// The leaf's calls: whatever a failed device call left on the device,
    /// the next prefill or encode hands back. A failed hand-back leaves the
    /// schedule lent, so the prefill after it hands back again instead of
    /// staging over lent slots; a failed lend counts as lent, since the
    /// device may hold lent slots after it, so the next prefill hands back (a
    /// hand-back with nothing lent does nothing on the device).
    #[test]
    fn a_failed_device_call_leaves_the_schedule_lent() {
        let unreached = || -> Result<(), &'static str> { panic!("no device call") };
        let mut s = LendSchedule::new(1);
        assert_eq!(s.round_with(unreached), Ok(false), "a quiet round lends nothing");
        assert_eq!(s.round_with(|| Err("lend failed")), Err("lend failed"));
        assert!(s.is_lent(), "a failed lend counts as lent");
        assert_eq!(s.round_with(unreached), Ok(false), "lent already: no lend until a prefill hands back");
        assert_eq!(s.prefill_with(|| Ok::<(), &str>(())), Ok(true), "the next prefill hands back");
        assert!(!s.is_lent());
        assert_eq!(s.round_with(unreached), Ok(false), "the quiet rounds restart at the prefill");
        assert_eq!(s.round_with(|| Ok::<(), &str>(())), Ok(true));
        assert!(s.is_lent());
        assert_eq!(s.round_with(unreached), Ok(false), "lent already");

        assert_eq!(s.prefill_with(|| Err("hand-back failed")), Err("hand-back failed"));
        assert!(s.is_lent(), "a failed hand-back leaves the memory lent");
        assert_eq!(s.prefill_with(|| Ok::<(), &str>(())), Ok(true), "the next prefill hands back");
        assert!(!s.is_lent());
        assert_eq!(s.prefill_with(unreached), Ok(false), "nothing lent, nothing handed back");
        // The quiet rounds restart at the prefill, as the plain calls count them.
        assert_eq!(s.round_with(unreached), Ok(false));
        assert_eq!(s.round_with(|| Ok::<(), &str>(())), Ok(true));
    }

    #[test]
    fn lent_slots_fit_the_bytes_lent() {
        let map = (0..64).map(|e| if e < 32 { (KBits::K2, KBits::K2) } else { (KBits::K4, KBits::K4) }).collect();
        let catalog = ExpertCatalog::new(1, 64, map, [1000, 1250, 1500, 2000, 500, 625, 750, 1000]).expect("catalog");
        let mut now = [0; KClass::COUNT];
        let mut larger = [0; KClass::COUNT];
        (now[0], now[3], now[4], now[7]) = (10, 10, 10, 10);
        (larger[0], larger[3], larger[4], larger[7]) = (13, 12, 14, 9);
        // 3 x 1000 + 2 x 2000 + 4 x 500 = 9000 bytes; class 7 shrank, so lends none.
        assert_eq!(fit_slots(&catalog, now, larger, 9000).slots, [3, 0, 0, 2, 4, 0, 0, 0]);
        // 8000: class 3 lends the most bytes (4000), then class 0 (3000).
        assert_eq!(fit_slots(&catalog, now, larger, 8000).slots, [3, 0, 0, 1, 4, 0, 0, 0]);
        // 5000: then class 0 (3000), then a three-way tie at 2000, to the lowest class.
        assert_eq!(fit_slots(&catalog, now, larger, 5000).slots, [1, 0, 0, 1, 4, 0, 0, 0]);
        assert!(fit_slots(&catalog, now, larger, 0).is_empty());
    }

    /// GitHub #1016 (ADR 0113): the loan's slots never leave a class writing
    /// below its widest decode step. Two classes of 64 projections, 1,500 and
    /// 750 bytes a slot, each with 10 fixed experts, a decode step of 4 slots
    /// and a selection of 2: the cache with the loan, 31,500 bytes, gives
    /// each class 14 slots, its fixed experts and that step exactly, and the
    /// own pools keep 12, the fixed experts and the selection. A loan of
    /// 4,500 bytes is lent as 2 slots a class, and writing has 14. One byte
    /// moved from the loan to the own pools, the 2 slots a class no longer
    /// fit the loan, no class writes above its step, and the own pools have
    /// no room for a slot: the loan is not held, rather than one class
    /// writing with 13.
    #[test]
    fn the_loan_s_slots_never_leave_a_class_writing_below_its_decode_step() {
        let catalog = ExpertCatalog::new(1, 64, vec![(KBits::K3, KBits::K3); 64], [1000, 1250, 1500, 2000, 500, 625, 750, 1000])
            .expect("catalog");
        let traffic = crate::residency::ExpertTraffic::new(&catalog, vec![1; 64]).expect("traffic");
        let (step, selection) = (4, 2);
        let mut pinned = [0; KClass::COUNT];
        (pinned[2], pinned[6]) = (10, 10);
        let request = |budget_bytes: u64| ExpertCacheRequest {
            budget_bytes,
            planned_bytes: 0,
            staging_ring_bytes: 0,
            table_bytes: 0,
            floor_bytes: 0,
            allow_below_floor: false,
            catalog: &catalog,
            traffic: &traffic,
            min_slots: step,
        };
        let whole = plan_expert_cache(&request(31_500)).expect("the cache with the loan").capacity();
        assert_eq!((whole[2], whole[6]), (14, 14), "each class its fixed experts and its decode step");
        for (own_bytes, lent_bytes) in [(27_000, 4500), (27_001, 4499)] {
            let pools = solo_loan_pools(&request(own_bytes), lent_bytes, whole, pinned, selection).expect("the splits");
            if lent_bytes == 4500 {
                let (own, lend) = pools.expect("held");
                assert_eq!((own.pools[2].slots, own.pools[6].slots, lend.slots[2], lend.slots[6]), (12, 12, 2, 2));
                assert_eq!(own.cache_bytes - own.pooled_bytes(), 0, "{own:?}");
                let slots = std::array::from_fn(|c| u64::from(own.pools[c].slots));
                assert_eq!(own.expected_hit_rate, expected_hit_rate(&catalog, &traffic, &slots), "its own pools' rate");
            } else {
                assert_eq!(pools, None, "not held: one class would write with 13 slots");
            }
        }
    }
}
