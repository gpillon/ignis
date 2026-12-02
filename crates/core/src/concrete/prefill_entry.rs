//! How waiting requests enter the prefill (GitHub #768): the claim of their
//! reuse, the over-wide cut and the admission's gate, the steps a fresh
//! prefill batch takes, for a set of waiting requests chosen anywhere.
//!
//! The prefill phase (`ConcreteScheduler::advance_with`) deals each advance's
//! call to the prefill lane's holder alone or, when nothing holds it, to a
//! fresh batch from the queue, which enters through
//! [`ConcreteScheduler::claim_and_admit`]. Nothing here asks whether the
//! prefill lane has a holder: the set is the caller's.

use crate::admission::AdmissionResources;
use crate::checkpoint::{
    CheckpointLookup, CheckpointMatch, KV_RAM_RESTORE_FLOOR_TOKENS, RetainedKind, ReuseSource, TiersByKind,
};
use crate::host::RetainedBlob;
use crate::identity::PromptKeys;
use crate::prefix::{PrefixCache, SpilledPrefixId};
use crate::request::PrefixReuse;
use crate::types::{RequestId, SchedEvent};

use super::{ConcreteScheduler, chunk_take};

/// What a set of waiting requests may do to enter (GitHub #768).
#[derive(Debug, Clone, Copy)]
pub(super) struct EntryRules {
    /// Whether the gate may make room for a member that does not fit as
    /// things stand: retained state given up, then the claims waiting below
    /// it and the live sequences that may move for it (ADR 0045). Without it,
    /// a member that does not fit in the room free now is refused, and the
    /// gate gives up and moves nothing for it. The claim is not the gate's: a
    /// choice that brings a spilled block back from KV-RAM gives retained
    /// state up for the block's pages and slot either way (GitHub #190).
    pub(super) make_room: bool,
}

impl EntryRules {
    /// A fresh prefill batch's: room is made as the admission makes it.
    pub(super) const FRESH_BATCH: Self = Self { make_room: true };
    /// An overtake's (GitHub #769): it enters only where there is room, and
    /// nothing is given up or moved for it.
    pub(super) const OVERTAKE: Self = Self { make_room: false };
}

/// What a request stands on once its claim is taken, read before (GitHub
/// #769): [`ClaimChoice::predicted`] for a choice, the request itself for a
/// claim it already holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PredictedClaim {
    /// Where the claimed state is, `None` for no claim.
    pub(super) source: Option<ReuseSource>,
    /// The leading prompt tokens it covers: where the prefill starts.
    pub(super) tokens: u32,
    /// The pages it shares on the device, which the request's own
    /// reservation sheds when it claims them.
    pub(super) shared_pages: u32,
    /// Whether a retained prefix only KV-RAM holds comes back to the device
    /// first (GitHub #190, #773): its copy runs in the claim, before any
    /// prefill call, and retained state is given up where the block needs
    /// the room.
    pub(super) returns: bool,
}

/// The reuse a waiting request's claim selection chose, read without taking
/// it (GitHub #768): [`ConcreteScheduler::choose_claim`] reads it,
/// [`ConcreteScheduler::take_claim`] takes it.
///
/// It is the state of the pools when it was read: any claim, return or
/// release after that can change what the selection would choose.
pub(super) struct ClaimChoice {
    /// The prompt's reuse keys.
    keys: PromptKeys,
    /// The checkpoint pool's matches, by tier.
    lookup: CheckpointLookup,
    /// The requests alive when it was read, sorted: a publisher missing from
    /// them has finished, and what it left is retained.
    live: Vec<RequestId>,
    /// What the look found nothing retained of in each tier (GitHub #222).
    misses: TiersByKind,
    /// The retained checkpoint the selection takes over the device's
    /// prefixes, if any.
    retained: Option<CheckpointMatch>,
    /// A retained prefix only KV-RAM still holds, and its length, when it
    /// comes back to the device before the claim (GitHub #190).
    returns: Option<(SpilledPrefixId, u32)>,
}

impl ClaimChoice {
    /// What [`ConcreteScheduler::take_claim`] would claim with this choice,
    /// taking nothing (GitHub #769): a spilled prefix's return is a claim from
    /// KV-RAM, its copy made before the claim; then the longest of a device
    /// prefix past the retained checkpoint, the checkpoint, or nothing.
    pub(super) fn predicted(&self, prefix: &PrefixCache) -> PredictedClaim {
        if let Some((_, length)) = self.returns {
            return PredictedClaim {
                source: Some(ReuseSource::KvRam),
                tokens: length,
                shared_pages: 0,
                returns: true,
            };
        }
        let floor = self.retained.as_ref().map_or(0, |m| m.tokens);
        if let Some((tokens, pages)) = prefix.match_longer_than(&self.keys, floor) {
            return PredictedClaim {
                source: Some(ReuseSource::Device),
                tokens,
                shared_pages: pages,
                returns: false,
            };
        }
        match &self.retained {
            Some(m) => PredictedClaim {
                source: Some(m.source),
                tokens: m.tokens,
                shared_pages: if m.source == ReuseSource::Device { m.pages } else { 0 },
                returns: false,
            },
            None => PredictedClaim {
                source: None,
                tokens: 0,
                shared_pages: 0,
                returns: false,
            },
        }
    }
}

impl ConcreteScheduler {
    /// Claim and admit `chosen`, waiting requests in the order they are to
    /// enter (GitHub #768): the steps a fresh prefill batch takes, whoever
    /// chose the set and whether or not the prefill lane has a holder.
    ///
    /// 1. **The claim.** Each member holding no claim yet takes what its
    ///    claim selection chooses, in order, each choice read just before it
    ///    is taken.
    /// 2. **The over-wide cut.** The first member whose remaining prompt,
    ///    after its claim, outgrows its chunk at `width` is the set's last.
    /// 3. **The gate.** In order, each member has to fit (KV pages and a
    ///    resident slot), with room made for it as `rules` allow, and no
    ///    moved sequence may outrank it (ADR 0045). A refused member stops
    ///    the set: it and every member after it wait. A member whose claim is
    ///    on KV-disk starts its restore and is left out; one whose restore
    ///    has landed is admitted as it is.
    ///
    /// Returns the members admitted, in order, each materialized: this
    /// advance's prefill call has to carry them. Every member keeps the claim
    /// it took, admitted or not: one cut or refused holds a waiting claim.
    /// Lanes are not checked: the lane deal comes after the call.
    pub(super) fn claim_and_admit(
        &mut self,
        mut chosen: Vec<usize>,
        width: u32,
        rules: EntryRules,
        events: &mut Vec<SchedEvent>,
    ) -> Vec<usize> {
        // core-07 — sibling prefix claim: a *fresh* candidate
        // claims the longest cached prefix of its prompt (skipping
        // the redundant prefill — its first job carries only the
        // tail, and its own reservation shrinks to the tail + max:
        // the shared entry's pages are charged to the pool once,
        // for every claimant). Runs *before* the P4-07 gating loop
        // below, which must see this reduced reservation — not the
        // unclaimed one — or it would charge (and evict for) pages
        // the claimant was never actually going to reserve.
        for &i in &chosen {
            // A request that already holds a claim (from a prior
            // advance, whose prefill failed and is retried) keeps
            // it: re-claiming would double-count the entry's
            // refcount and the `sibling_prefix_reused_tok` counter,
            // and pin the entry forever (the release happens once,
            // at completion).
            // GitHub #190: a KV-RAM claimant holds no prefix, so the
            // checkpoint claim is what says it already chose.
            // Spec vram-budget/03: and one whose state came back from
            // the disk already stands on its own sequence.
            if self.requests[i].prefix_entry.is_some()
                || self.requests[i].checkpoint_publisher.is_some()
                || self.requests[i].resident
            {
                continue;
            }
            let choice = self.choose_claim(i);
            self.take_claim(i, choice, events);
        }

        // A fresh batch (no active carry-over) may still pack
        // several requests into this one call, but only while each
        // finishes within its own single chunk (P3-01: nothing
        // beyond this call may leave more than one request
        // `Prefilling` and incomplete). The moment one candidate's
        // remaining span exceeds the chunk width, it is included
        // (it becomes this tick's chunk) and the batch stops there
        // — whatever queued behind it waits for its turn. Also
        // before the gating loop, for the same reason the claim
        // loop is: a candidate cut here is never materialized this
        // tick at all.
        // GitHub #178: "exceeds" is decided by the chunk the request
        // would actually be dealt, which a second media item can cut
        // short of the serving width.
        if let Some(cut) = chosen.iter().position(|&i| {
            let r = &self.requests[i];
            chunk_take(r, width)
                < r.input.tokens.len() as u32 - r.prefill_progress
        }) {
            chosen.truncate(cut + 1);
        }

        // P4-07 (GitHub #125): a fresh candidate materializes a
        // real device-resident sequence (KV pages, GDN slot, conv
        // taps) the moment its first chunk lands — admission has to
        // agree there is room *before* that happens, evicting on
        // this same admission-refusal path if not, rather than
        // letting a real leaf allocation fail (which would surface
        // page pressure as a raw kernel error instead of a
        // refusal the tier can act on). `chosen` is final by now (the
        // claim and the over-wide-chunk cut above already ran), so
        // every candidate's `resources.kv_pages` is exactly what it
        // will actually reserve.
        //
        // `Self::materialize` runs *inside* this loop, immediately
        // once a candidate is confirmed to fit or room was made for
        // it — not deferred to the per-job success loop below. Two
        // fresh candidates batched together both read
        // `fits_for_materialization` against the *same* counters if
        // neither has actually charged yet; charging eagerly here is
        // what makes the second one see the first one's charge
        // (`RuntimeCompute::prefill_step`'s own per-job allocation
        // order is exactly this sequential — a real leaf never
        // reserves both without noticing the first). The later
        // per-job call stays as a no-op safety net (idempotent) for
        // the one path that skips this loop entirely: a continuing
        // (already-`Prefilling`) request re-materializing after an
        // earlier chunk's failure unmaterialized it.
        let mut admitted = Vec::with_capacity(chosen.len());
        for i in chosen {
            // Spec vram-budget/03: a checkpoint claimant whose state
            // came back from the disk is charged already, its
            // sequence built; this is its first chunk.
            if self.requests[i].resident {
                admitted.push(i);
                continue;
            }
            // ADR 0045: entries are taken in rank order. A moved
            // sequence that outranks `i` comes back first, even when
            // `i` would fit now -- so `i`, and everything sorted after
            // it, waits.
            if self.outranked_by_a_moved_sequence(i) {
                break;
            }
            // GitHub #186 (ADR 0023): retained
            // state is the first victim, so it goes back *before*
            // anything else is considered. A live request never waits
            // for a bet and is never refused because of one. GitHub
            // #764 (ADR 0045): but only once free room, retained
            // state, the claims waiting below `i` and the moves it may
            // make could cover its need together; otherwise nothing is
            // given up.
            if !self.fits_for_materialization(&self.requests[i]) {
                // GitHub #768: or nothing at all, where the rules make no
                // room.
                if !rules.make_room {
                    break;
                }
                let needed = AdmissionResources {
                    lanes: 0,
                    kv_pages: self.requests[i].resources.kv_pages,
                    backend_pages: 0,
                    resident_slots: 1,
                };
                if !self.room_can_be_made(i, &needed) {
                    break;
                }
                self.reclaim_retained(i, events);
                if !self.fits_for_materialization(&self.requests[i])
                    && !self.make_room(i, &needed, events)
                {
                    // No room, and none could be made: stop the
                    // batch here — `i` (and anything sorted after
                    // it) waits for a later tick.
                    break;
                }
            }
            // Spec vram-budget/03: a disk checkpoint comes back into
            // the claimant's own sequence first, over the advances
            // that takes; its first chunk runs once it has landed.
            if self.requests[i].disk_claim.is_some() {
                self.restore_checkpoint_from_disk(i, events);
                continue;
            }
            self.materialize(i);
            admitted.push(i);
        }
        admitted
    }

    /// What waiting request `i`'s claim selection chooses, read without
    /// taking it (GitHub #768): the pools are only looked at. The request's
    /// reuse keys are walked and remembered on it, as every look does
    /// (GitHub #200).
    pub(super) fn choose_claim(&mut self, i: usize) -> ClaimChoice {
        // GitHub #186 (ADR 0029) — longest reuse wins. A retained
        // prompt checkpoint reaches all the way to a finished
        // conversation's generation opener; a sibling prefix
        // stops at a page boundary. The checkpoint is *peeked*
        // first and used as the floor the prefix claim has to
        // beat, because claiming a prefix is not free — it pins
        // the entry and counts a skip — so a prefix that reaches
        // no further must never be claimed at all.
        // One walk of the prompt answers all four questions below.
        let keys = self.reuse_keys(i);
        let lookup = self.checkpoints.lookup(&keys);
        // GitHub #222: a publisher's liveness, read once for this
        // look rather than per entry, and by one test for the
        // prefix walk's misses and the claim's hit below.
        let live = self.live_requests();
        let finished = |publisher: RequestId| live.binary_search(&publisher).is_err();
        let peek = self.prefix.peek(&keys, &finished);
        // A KV-RAM checkpoint has to beat every device reuse by
        // its restore floor, a prefix's included (GitHub #190).
        let device_prefix = peek.device_tokens;
        let spilled = peek.spilled.map(|s| (s.id, s.length_tokens));
        // GitHub #222: each lookup's misses, in the tiers its kind
        // can be hit in on this load; the prefix walk's from before
        // a block comes back from KV-RAM below.
        let tiers = self.hit_tiers();
        let misses = TiersByKind::new(
            lookup.misses(tiers.of(RetainedKind::Checkpoint)),
            peek.misses(tiers.of(RetainedKind::Prefix)),
        );
        let retained = self.claimable(self.checkpoints.select(&lookup, device_prefix));
        // GitHub #190: a retained prefix only KV-RAM still holds
        // comes back to the device when it beats every device
        // reuse by the restore floor and every KV-RAM checkpoint
        // outright — and from then on the burst shares it there.
        let returns = spilled.filter(|&(_, length)| {
            let device_checkpoint =
                lookup.longest_in(ReuseSource::Device).map_or(0, |m| m.tokens);
            let kv_ram_checkpoint = retained
                .as_ref()
                .filter(|m| m.source == ReuseSource::KvRam)
                .map_or(0, |m| m.tokens);
            let best_on_device = device_prefix.max(device_checkpoint);
            length >= best_on_device.saturating_add(KV_RAM_RESTORE_FLOOR_TOKENS)
                && length > kv_ram_checkpoint
        });
        ClaimChoice {
            keys,
            lookup,
            live,
            misses,
            retained,
            returns,
        }
    }

    /// Take `choice`, waiting request `i`'s claim selection (GitHub #768):
    /// bring its retained prefix back from KV-RAM first when it chose that,
    /// then claim the longest reuse, a prefix or a retained checkpoint, or
    /// nothing. Everything a claim holds is set on the request here.
    pub(super) fn take_claim(&mut self, i: usize, choice: ClaimChoice, events: &mut Vec<SchedEvent>) {
        let ClaimChoice {
            keys,
            lookup,
            live,
            misses,
            mut retained,
            returns,
        } = choice;
        let finished = |publisher: RequestId| live.binary_search(&publisher).is_err();
        self.requests[i].pending_misses = misses;
        // GitHub #190: the block comes back first, when it can, and the
        // checkpoint is chosen again against it; what the return gave up may
        // have moved what the first choice stood on.
        let mut returned_from_kv_ram = false;
        if let Some((spilled, length)) = returns
            && self.return_prefix(spilled, events)
        {
            returned_from_kv_ram = true;
            retained = self.claimable(self.checkpoints.select(&lookup, length));
        }
        let floor = retained.as_ref().map_or(0, |m| m.tokens);
        let claimed = self
            .prefix
            .claim_longer_than(&keys, floor);
        if let Some(claim) = claimed {
            // GitHub #188: a claim moves a *retained* prefix to
            // the back of the LRU order (a no-op on a live
            // sibling's). A system block a burst is still arriving
            // against must not be the first victim merely because
            // it was published long ago.
            let now = self.now();
            self.prefix.touch_retained(claim.id, self.tick, now);
            let r = &mut self.requests[i];
            r.prefix_entry = Some(claim.id);
            r.prefix_publisher = Some(claim.publisher);
            r.shared_prefix_tokens = claim.tokens;
            r.shared_pages = claim.pages;
            r.prefill_progress = claim.tokens; // the shared head is already warm
            r.gdn = claim.gdn; // core-02: resume at the shared boundary
            // Shrink the claimant's own reservation by the
            // shared prefix's pages (the entry now owns them —
            // charged once, for every claimant). `ceil((prompt
            // + max) / pt) - shared_pages` equals `ceil((tail +
            // max) / pt)`: the shared head is page-aligned, so
            // subtracting its whole pages is exact.
            r.resources.kv_pages = r.resources.kv_pages.saturating_sub(claim.pages);
            // GitHub #445: reported by the chunk that lands the
            // claim, as a checkpoint's reuse is, so a claim given
            // up while its request waits for room reports nothing.
            r.prefix_reuse = Some(PrefixReuse {
                tokens: claim.tokens,
                retained: finished(claim.publisher),
                source: if returned_from_kv_ram { ReuseSource::KvRam } else { ReuseSource::Device },
            });
        } else if let Some(m) = retained {
            // Resume from an *earlier, finished* request's state.
            // The claimant takes a holder's reference on the
            // shared pages under the checkpoint exactly as a
            // sibling would, so those pages are charged to the
            // pool once however many live requests and retained
            // entries stand on them. It does **not** set
            // `prefix_publisher`: what its first job carries is
            // the checkpoint, which the backend claims by copying
            // the mutable image and the partial tail page on top
            // of the shared pages — a prefix claim would stop a
            // whole page short and lose the opener.
            let now = self.now();
            self.checkpoints.record_claim(m.id, self.tick, now);
            let on_device = m.source == ReuseSource::Device;
            match m.source {
                ReuseSource::Device => {
                    self.prefix.retain(m.prefix);
                }
                // GitHub #190: held until the restore lands, so
                // nothing discards the only copy in between.
                ReuseSource::KvRam => {
                    let held = self.host.claim_retained(RetainedBlob::Checkpoint(m.id));
                    debug_assert!(held, "a KV-RAM match is a held KV-RAM blob");
                }
                // Spec vram-budget/03: and a disk file the same way.
                ReuseSource::Disk => {
                    let held = self.disk.as_mut().is_some_and(|disk| {
                        disk.held_mut().claim_retained(RetainedBlob::Checkpoint(m.id))
                    });
                    debug_assert!(held, "a disk match is a held disk file");
                }
            }
            let r = &mut self.requests[i];
            r.prefix_entry = on_device.then_some(m.prefix);
            if !on_device {
                match m.source {
                    ReuseSource::Disk => r.disk_claim = Some(m.id),
                    _ => r.kv_ram_claim = Some(m.id),
                }
                r.standalone_tokens = m.tokens;
            }
            r.checkpoint_publisher = Some(m.publisher);
            // GitHub #187 — the claim edge, kept so this request's
            // own capture knows which conversation it continues
            // and which entry it is entitled to supersede.
            r.checkpoint_entry = Some(m.id);
            r.checkpoint_tokens = m.tokens;
            r.reuse_source = Some(m.source);
            r.shared_pages = if on_device { m.pages } else { 0 };
            r.prefill_progress = m.tokens; // warm all the way to the opener
            r.gdn = m.gdn;
            // A device claimant shares the checkpoint's whole
            // prefix pages and subtracts their existing charge.
            // KV-RAM restores a standalone materialized blob into
            // fresh pages, so it keeps the full reservation.
            if on_device {
                r.resources.kv_pages = r.resources.kv_pages.saturating_sub(m.pages);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    //! The entry point has no caller with a holder yet (#769 adds it), so these
    //! call it directly, beside a holder set up through the public interface.

    use std::sync::Arc;

    use super::*;
    use crate::concrete::SchedulerConfig;
    use crate::mock::MockCompute;
    use crate::scheduler::Scheduler;
    use crate::types::{DecodeParams, RequestClass, RequestInput, TokenId};

    const MODEL: &str = "qwen3.8-27b";

    fn tokens(start: u32, n: u32) -> Vec<TokenId> {
        (start..start + n).collect()
    }

    fn input(prompt: Vec<TokenId>, opener: Option<u32>) -> RequestInput {
        RequestInput {
            decision: None,
            model: MODEL.into(),
            tokens: prompt,
            params: DecodeParams {
                max_tokens: Some(4),
                ..DecodeParams::default()
            },
            multimodal: None,
            opener_tokens: opener,
            user_turn_tokens: None,
            system_block_tokens: None,
            reuse_boundaries: Vec::new(),
            constrained: None,
            forced_literal: None,
            grammar: None,
            warm_up: false,
        }
    }

    /// A 64-token chunk over a pool of `pages`.
    fn scheduler(pages: u32) -> (ConcreteScheduler, Arc<MockCompute>) {
        let compute = Arc::new(MockCompute::new());
        let config = SchedulerConfig {
            model: MODEL.into(),
            serving_chunk_tokens: 64,
            kv_capacity_pages: pages,
            ..SchedulerConfig::default()
        };
        (ConcreteScheduler::with_config(config, compute.clone()), compute)
    }

    fn run_to_idle(sched: &mut ConcreteScheduler) {
        while !sched.is_idle() {
            sched.advance();
        }
    }

    fn index(sched: &ConcreteScheduler, request: RequestId) -> usize {
        sched.requests.iter().position(|r| r.id == request).expect("a request the scheduler holds")
    }

    /// A conversation's turn of 100 tokens, opener at 90, retained on the
    /// device; then a holder of 300 tokens past its first chunk.
    fn holder_beside_a_retained_turn(sched: &mut ConcreteScheduler) -> RequestId {
        sched.submit(input(tokens(10_000, 100), Some(90)), RequestClass::Interactive).unwrap();
        run_to_idle(sched);
        let holder = sched.submit(input(tokens(200_000, 300), None), RequestClass::Agent).unwrap();
        sched.advance();
        assert_eq!(sched.prefill_progress(holder), Some(64), "the holder is past its first chunk");
        holder
    }

    #[test]
    fn a_waiting_claimant_enters_while_the_prefill_lane_has_a_holder() {
        let (mut sched, compute) = scheduler(512);
        let holder = holder_beside_a_retained_turn(&mut sched);
        // The conversation's next turn: its opener, then 23 new tokens.
        let claimant = sched
            .submit(
                input([tokens(10_000, 90), tokens(10_500, 23)].concat(), Some(110)),
                RequestClass::Interactive,
            )
            .unwrap();
        let calls = compute.prefill_calls().len();

        let i = index(&sched, claimant);
        let width = sched.chunk_width();
        let mut events = Vec::new();
        let admitted = sched.claim_and_admit(vec![i], width, EntryRules { make_room: false }, &mut events);
        assert_eq!(admitted, vec![i]);
        assert_eq!(sched.prefill_progress(claimant), Some(90), "it claimed the turn's checkpoint");
        assert_eq!(sched.prefill_progress(holder), Some(64), "the holder is where it was");
        assert_eq!(compute.prefill_calls().len(), calls, "and nothing ran");

        // Nothing makes its call yet, so the holder goes on at its offset and
        // the claimant's first job starts at its claim.
        run_to_idle(&mut sched);
        let jobs: Vec<(RequestId, u32, usize, bool)> = compute.prefill_calls()[calls..]
            .iter()
            .flatten()
            .map(|j| (j.request, j.start_position, j.tokens.len(), j.checkpoint.is_some()))
            .collect();
        assert_eq!(
            jobs,
            vec![
                (holder, 64, 64, false),
                (holder, 128, 64, false),
                (holder, 192, 64, false),
                (holder, 256, 32, false),
                (holder, 288, 12, false),
                (claimant, 90, 6, true),
                (claimant, 96, 14, false),
                (claimant, 110, 3, false),
            ]
        );
    }

    #[test]
    fn without_room_making_a_member_that_does_not_fit_waits_and_nothing_is_given_up() {
        // The holder's 19 pages and the retained turn's 6 leave 12 of 37 free.
        let (mut sched, _compute) = scheduler(37);
        holder_beside_a_retained_turn(&mut sched);
        let device_entries = |sched: &ConcreteScheduler| {
            sched.checkpoint_pool().entries().iter().filter(|e| e.tier == ReuseSource::Device).count()
        };
        assert_eq!(device_entries(&sched), 1);
        let used = sched.kv_used_pages();
        assert_eq!(used, 25);
        // 200 tokens and 4 to generate: 13 pages.
        let waiter = sched.submit(input(tokens(300_000, 200), None), RequestClass::Interactive).unwrap();
        let i = index(&sched, waiter);
        let width = sched.chunk_width();
        let mut events = Vec::new();

        let admitted = sched.claim_and_admit(vec![i], width, EntryRules { make_room: false }, &mut events);
        assert!(admitted.is_empty(), "it waits");
        assert_eq!(sched.kv_used_pages(), used, "charged nothing");
        assert_eq!(device_entries(&sched), 1, "and the retained turn stays");
        assert!(events.is_empty(), "{events:?}");

        // The fresh batch's rules give the retained turn up for it.
        let admitted = sched.claim_and_admit(vec![i], width, EntryRules::FRESH_BATCH, &mut events);
        assert_eq!(admitted, vec![i]);
        assert_eq!(device_entries(&sched), 0);
    }
}
