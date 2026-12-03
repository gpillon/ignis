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
use super::plan::{plan_expert_cache, ExpertCacheRequest, ExpertCachePlanError};
use super::policy::Lend;

/// The decode rounds with no prefill a load waits before it lends by
/// default (`vram.expert_lend_after_rounds`): none, the first round after a
/// prefill lends. A hand-back evicts each class's coldest projections, what
/// a cache that never borrowed would not hold either, so it re-fetches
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
    let slot = |c: usize| catalog.slot_bytes(KClass::ALL[c]);
    while lend.bytes(catalog) > bytes {
        let most = (0..KClass::COUNT)
            .filter(|&c| lend.slots[c] > 0)
            .max_by_key(|&c| (u64::from(lend.slots[c]) * slot(c), std::cmp::Reverse(c)))
            .expect("some class lends bytes");
        lend.slots[most] -= 1;
    }
    lend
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
}
