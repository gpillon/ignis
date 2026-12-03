//! **Overtakes** (spec #767, GitHub #769): at a chunk boundary of the prefill
//! lane's holder, a short waiting request runs its whole remaining prefill in
//! the next prefill call instead of the holder's next chunk, and then decodes
//! on a lane, while the holder keeps its state on the device and resumes at
//! its exact offset. The design starts from #740's.
//!
//! - **Who may.** A waiting request that passes
//!   [`ConcreteScheduler::overtake_waiter`], the one test, each exclusion at a
//!   site of its own: fresh, its uncached tail within one chunk at this
//!   advance's width after the normal claim selection, and fitting without
//!   anything evicted: KV pages, a resident slot, and a lane when it decodes.
//!   A tail with a media item also waits while a request on the device
//!   holds an item part-way in the embedding pool (GitHub #774).
//! - **When.** While the overtake share allows it ([`Ledger`]), the holder is
//!   on the device, no move off the device is making room for another
//!   request, and no moved live sequence waits to come back or is coming
//!   back. Never during a decode-share hold: the prefill phase finds no holder
//!   to overtake while one is on.
//! - **Who first.** A waiter passed `overtake_max_passes` times, by arrival;
//!   then Interactive before Agent, the smallest uncached tail, arrival.
//! - **How many** (GitHub #772). The head of that order, up to one chunk's
//!   width in all and the prefill batch limit, with room for all of them
//!   together and a lane for each that decodes: a burst of short prompts
//!   costs one call. The first that does not fit ends the members
//!   ([`ConcreteScheduler::overtake_members`]). An overtake passes each
//!   waiter it leaves out that arrived before a member once, however many
//!   members it has.
//! - **How it enters.** Through [`ConcreteScheduler::claim_and_admit`], the
//!   steps a fresh batch's members take, under [`EntryRules::OVERTAKE`]: the
//!   claim is the one the normal selection takes, and no room is made.
//! - **What its calls carry.** Its members alone, so a failed call fails
//!   them and leaves the holder as it was. An overtaker publishes its
//!   retained prefix at its reuse boundaries and captures its prompt
//!   checkpoint at its generation opener as any request does (GitHub #771),
//!   each taking a retained slot as any capture does; the cuts those points
//!   need split its prefill into calls that run back to back
//!   ([`ConcreteScheduler::overtake_remainder`]), every member's remainder in
//!   each, before the holder's next chunk and with no other overtake between
//!   them. The overtake ends when its members finished their prefill, and the
//!   share counts every call.
//! - **From KV-disk** (GitHub #775). A waiter that could overtake but for
//!   its claim being on KV-disk starts its restore at the holder's chunk
//!   boundary, whatever the share's account, while no other move onto the
//!   device is under way and its whole reservation fits beside the room held
//!   for the entries ranked above it. It holds that room while restoring,
//!   and once its state landed it overtakes under the same rules, or enters
//!   as any request when the holder finished first. An entry ranked above it
//!   that cannot enter without that room takes it back at a fresh batch's
//!   gate, as it takes a waiting claim's (GitHub #789, ADR 0045): while the
//!   holder prefills, the entry waits for that prefill, since an overtake
//!   makes no room, and the claimant, once landed, may overtake first. The
//!   share counts its overtaking call, not the restore: that ran beside the
//!   holder's chunks.

use std::cmp::Ordering;
use std::time::{Duration, Instant};

use crate::checkpoint::ReuseSource;
use crate::types::{RequestClass, RequestId, RequestState, SchedEvent};

use super::prefill_entry::{EntryRules, PredictedClaim};
use super::{ConcreteScheduler, Restore, chunk_take, chunk_take_from};

/// The overtake share's account against the prefill lane's holder: its own
/// prefill time so far, and the wall time overtakes spent against it. It
/// starts again when the holder changes or leaves the device.
#[derive(Debug, Clone, Copy)]
struct Ledger {
    holder: RequestId,
    holder_time: Duration,
    spent: Duration,
}

impl Ledger {
    fn new(holder: RequestId) -> Self {
        Self {
            holder,
            holder_time: Duration::ZERO,
            spent: Duration::ZERO,
        }
    }

    /// What the share still allows against the holder at `share`, in
    /// seconds: the holder's own time times `share / (1 - share)` less what
    /// overtakes spent. Negative while an overrun is paid back by the
    /// holder's chunks. The difference is taken before the division, so its
    /// sign is exact.
    fn balance(&self, share: f64) -> f64 {
        (self.holder_time.as_secs_f64() * share - self.spent.as_secs_f64() * (1.0 - share)) / (1.0 - share)
    }

    /// Whether an overtake may start against the holder at `share`: the
    /// share has some time left. An overtake that ran over is paid back by
    /// the holder's chunks before the next one.
    fn allows(&self, share: f64) -> bool {
        self.balance(share) > 0.0
    }
}

/// An overtake under way: the requests its calls carry, in order, and the
/// holder they pass.
#[derive(Debug, Clone)]
pub(super) struct Overtake {
    pub(super) holder: RequestId,
    pub(super) members: Vec<RequestId>,
    /// The wall time of the calls so far (GitHub #770): the one event of the
    /// overtake carries the total, however many calls it takes.
    call_time: Duration,
}

/// The scheduler's overtakes: the share's account against the current
/// holder, and the overtake under way.
#[derive(Debug, Default)]
pub(super) struct Overtakes {
    ledger: Option<Ledger>,
    running: Option<Overtake>,
}

impl Overtakes {
    /// The overtake under way, from the call that starts it until its
    /// members finished their prefill (GitHub #771): every call between is
    /// one of its own.
    pub(super) fn running(&self) -> Option<&Overtake> {
        self.running.as_ref()
    }

    /// `request` left the device: if it held the prefill lane, the overtakes
    /// against it end with its account.
    pub(super) fn left_device(&mut self, request: RequestId) {
        if self.ledger.is_some_and(|ledger| ledger.holder == request) {
            self.ledger = None;
        }
    }
}

/// A waiting request that may overtake, as
/// [`ConcreteScheduler::overtake_waiter`] found it.
#[derive(Debug, Clone, Copy)]
struct Waiter {
    index: usize,
    id: RequestId,
    class: RequestClass,
    /// The prompt tokens its claim leaves it to prefill.
    tail: u32,
    /// The KV pages it reserves once its claim is taken.
    pages: u32,
    /// Whether it takes a decode lane once prefilled.
    decodes: bool,
    /// Whether it was passed `overtake_max_passes` times.
    capped: bool,
    /// Whether its claim is on KV-disk and not back on the device yet
    /// (GitHub #775): it restores before it may overtake.
    on_disk: bool,
}

/// The overtake order: a waiter at the pass cap first, by arrival; then
/// Interactive before Agent, the smallest uncached tail, arrival.
fn overtake_order(a: &Waiter, b: &Waiter) -> Ordering {
    match (a.capped, b.capped) {
        (true, true) => a.id.cmp(&b.id),
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (false, false) => (a.class, a.tail, a.id).cmp(&(b.class, b.tail, b.id)),
    }
}

impl ConcreteScheduler {
    /// How many overtakes passed `request` while it waited and could have
    /// overtaken too, having arrived before them (GitHub #769). `None` when
    /// `request` is unknown.
    pub fn overtake_passes(&self, request: RequestId) -> Option<u32> {
        self.requests.iter().find(|r| r.id == request).map(|r| r.queue.passed)
    }

    /// A prefill call carrying request `i` starts at `began`, an overtake's
    /// when `overtaking` (GitHub #770): its first call sets its wait, the
    /// time from its submission, whether that call lands or fails, and any
    /// call says whether it overtakes. Reported when either changed.
    pub(super) fn prefill_call_starts(&mut self, i: usize, began: Instant, overtaking: bool, events: &mut Vec<SchedEvent>) {
        let r = &mut self.requests[i];
        let before = r.queue;
        if let Some(at) = r.submitted_at.take() {
            r.queue.wait_micros = Some(began.saturating_duration_since(at).as_micros() as u64);
        }
        r.queue.overtook = overtaking;
        if r.queue != before {
            self.report_queue(i, events);
        }
    }

    /// Report request `i`'s queue for the prefill lane as it stands (GitHub
    /// #770).
    fn report_queue(&self, i: usize, events: &mut Vec<SchedEvent>) {
        let r = &self.requests[i];
        events.push(SchedEvent::PrefillQueue { request: r.id, queue: r.queue });
    }

    /// The overtake this advance's prefill call runs instead of the next
    /// chunk of `holder`, the prefill lane's holder, at `width`, if one may
    /// (GitHub #769): its members, admitted and materialized, in order, one
    /// or several in the one call (GitHub #772). With the share at 0 nothing
    /// here runs.
    pub(super) fn overtake_at(&mut self, holder: usize, width: u32, events: &mut Vec<SchedEvent>) -> Option<Vec<usize>> {
        let share = self.config.overtake_share;
        if share == 0.0 {
            return None;
        }
        // Overtakes are always against the current holder: a new one starts
        // a new account.
        let holder_id = self.requests[holder].id;
        if self.overtakes.ledger.is_none_or(|ledger| ledger.holder != holder_id) {
            self.overtakes.ledger = Some(Ledger::new(holder_id));
        }
        // The holder resumes from its state on the device.
        if !self.requests[holder].resident
            // No room a move under way is making for another request.
            || self.moving_out()
            // Live sequences first.
            || self.a_moved_live_sequence_waits()
        {
            return None;
        }
        let allows = self.overtakes.ledger.is_some_and(|ledger| ledger.allows(share));
        if !allows && !self.a_restore_may_start_beside_the_holder() {
            return None;
        }
        let mut eligible = self.overtake_waiters(width);
        if self.restore_beside_the_holder(&eligible, events) {
            // Its room is charged now: who else fits is read again.
            eligible = self.overtake_waiters(width);
        }
        if !allows {
            return None;
        }
        // Only a waiter whose state is on the device overtakes.
        eligible.retain(|w| !w.on_disk);
        let chosen = self.overtake_members(&eligible, width, self.lanes_for_newcomers());
        if chosen.is_empty() {
            return None;
        }
        // GitHub #775: members whose restore from KV-disk landed, on their
        // own sequences already.
        let restored: Vec<usize> = chosen.iter().copied().filter(|&i| self.requests[i].resident).collect();
        let mut admitted = self.claim_and_admit(chosen, width, EntryRules::OVERTAKE, events);
        // An overtake is one chunk at this width in all, its reuse cuts
        // aside. A member's claim is the one read above unless an earlier
        // member's claim changed what its selection takes: the first member
        // whose claim left it more than its chunk, or that takes the members
        // past the width, waits with every member after it, as behind a
        // member the gate refused, keeping their claims; those before it
        // overtake.
        let mut tokens = 0;
        let stale = admitted.iter().position(|&i| {
            let r = &self.requests[i];
            let left = r.input.tokens.len() as u32 - r.prefill_progress;
            tokens += left;
            chunk_take(r, width) < left || tokens > width
        });
        if let Some(stale) = stale {
            for &i in &admitted[stale..] {
                // One whose restore from KV-disk landed keeps its sequence.
                if !restored.contains(&i) {
                    self.unmaterialize(i);
                }
            }
            admitted.truncate(stale);
        }
        if admitted.is_empty() {
            return None;
        }
        // A pass, one per overtake: an eligible waiter that arrived before a
        // member, left out.
        let members: Vec<RequestId> = admitted.iter().map(|&i| self.requests[i].id).collect();
        let latest = members.iter().copied().max().unwrap_or(0);
        for waiter in &eligible {
            if waiter.id < latest && !members.contains(&waiter.id) {
                self.requests[waiter.index].queue.passed += 1;
                self.report_queue(waiter.index, events);
            }
        }
        self.overtakes.running = Some(Overtake {
            holder: holder_id,
            members,
            call_time: Duration::ZERO,
        });
        Some(admitted)
    }

    /// Who goes in an overtake (GitHub #772): the head of `eligible`, in the
    /// overtake order, up to `width` tokens in all and the prefill batch
    /// limit, with room for all of them together without anything evicted
    /// and a lane, of the `lanes` free, for each that decodes. The first that
    /// does not fit ends them, so none ranked after it goes ahead of it.
    fn overtake_members(&self, eligible: &[Waiter], width: u32, lanes: usize) -> Vec<usize> {
        let (mut tokens, mut pages, mut sequences, mut lanes) = (0, 0, 0, lanes);
        let mut members = Vec::new();
        for waiter in eligible {
            // The room a new sequence takes: none for one whose restore from
            // KV-disk landed, which holds its room already (GitHub #775).
            let (new_pages, new_sequences) =
                if self.requests[waiter.index].resident { (0, 0) } else { (waiter.pages, 1) };
            let lane = usize::from(waiter.decodes);
            if members.len() == self.config.max_prefill_batch
                || tokens + waiter.tail > width
                || !self.sequences_fit(pages + new_pages, sequences + new_sequences)
                || lanes < lane
            {
                break;
            }
            tokens += waiter.tail;
            pages += new_pages;
            sequences += new_sequences;
            lanes -= lane;
            members.push(waiter.index);
        }
        members
    }

    /// The members of the overtake under way that have prefill left, in
    /// order: the next call is theirs, whatever the share's account (GitHub
    /// #771). A started overtake finishes: its reuse cuts split its prefill
    /// into calls that run back to back, before the holder's next chunk and
    /// with no other overtake between them. Every member's remainder is in
    /// each (GitHub #772): together they are within the batch limit and the
    /// width the overtake started at, each job cut at this advance's width,
    /// and stay in one call where that is narrower, the solo width having
    /// given way to the prefill chunk once a member decodes. `None` when no
    /// overtake is under way; one none of whose members has prefill left (a
    /// cancel, a move off the device) ends here.
    pub(super) fn overtake_remainder(&mut self, events: &mut Vec<SchedEvent>) -> Option<Vec<usize>> {
        let left = self.overtake_members_left()?;
        if left.is_empty() {
            self.end_overtake(false, events);
            return None;
        }
        Some(left)
    }

    /// The overtake under way ended (GitHub #770, #771): its members
    /// finished their prefill, none of them has prefill left, or one of its
    /// calls failed, `failed`. Its one event names the holder and the
    /// members, with the time of all its calls, the share's balance after
    /// them and whether it failed: every overtake ran a call, so spent share
    /// time.
    pub(super) fn end_overtake(&mut self, failed: bool, events: &mut Vec<SchedEvent>) {
        let Some(overtake) = self.overtakes.running.take() else {
            return;
        };
        let share = self.config.overtake_share;
        let balance = self.overtakes.ledger.filter(|ledger| ledger.holder == overtake.holder).map(|ledger| ledger.balance(share));
        events.push(SchedEvent::Overtake {
            holder: overtake.holder,
            members: overtake.members,
            call_micros: overtake.call_time.as_micros() as u64,
            balance_micros: (balance.unwrap_or(0.0) * 1e6).round() as i64,
            failed,
        });
    }

    /// The indices of the overtake under way's members still prefilling on
    /// the device, in order, or `None` when no overtake is under way.
    fn overtake_members_left(&self) -> Option<Vec<usize>> {
        let overtake = self.overtakes.running.as_ref()?;
        Some(
            overtake
                .members
                .iter()
                .filter_map(|&id| self.requests.iter().position(|r| r.id == id))
                .filter(|&i| self.requests[i].mid_prefill() && self.requests[i].resident)
                .collect(),
        )
    }

    /// Whether waiting request `i` may overtake at `width` with `lanes` free
    /// for newcomers, and what it would prefill (GitHub #769): the one test of
    /// a waiter, each exclusion at a site of its own.
    fn overtake_waiter(&mut self, i: usize, width: u32, lanes: usize) -> Option<Waiter> {
        let r = &self.requests[i];
        // Fresh: waiting to enter, with no prefill progress of its own.
        if r.state != RequestState::Admitted || r.moving {
            return None;
        }
        // A warm-up waits in the normal order: nobody waits on its answer.
        if r.input.warm_up {
            return None;
        }
        let claim = self.overtake_claim(i);
        // A KV-RAM prompt checkpoint overtakes, its copy back inside the
        // overtaking call (GitHub #773). A retained prefix that comes back
        // from KV-RAM waits as today: its copy runs in the claim, outside the
        // call and the share, and it may give retained state up for its room.
        if claim.returns {
            return None;
        }
        let r = &self.requests[i];
        // A claim on KV-disk comes back before its overtake (GitHub #775):
        // one not back yet restores beside the holder's prefill, under the
        // tests below; one whose restore landed stands on its own sequence,
        // its room held since the restore started.
        let on_disk = claim.source == Some(ReuseSource::Disk) && !r.resident;
        // Its whole uncached tail in this one call, by the chunk's own cut: a
        // chunk carries one media item, so a tail with two does not fit.
        let tail = r.input.tokens.len() as u32 - claim.tokens;
        if chunk_take_from(r, claim.tokens, width) < tail {
            return None;
        }
        // A media item in its tail is encoded in its call (GitHub #774), and
        // has room in the embedding pool for sure only while no request on
        // the device holds an item there.
        if r.input.multimodal.as_ref().is_some_and(|m| m.chunk_media(claim.tokens, tail).is_some())
            && self.a_media_item_is_held()
        {
            return None;
        }
        // Room without eviction: KV pages and a resident slot now, by the
        // admission's own check, unless a restore landed in its own, and a
        // lane once it decodes.
        let pages = r.resources.kv_pages.saturating_sub(claim.shared_pages);
        if (!r.resident && !self.fits_for_materialization_of(pages)) || (!r.input.ends_at_prefill() && lanes == 0) {
            return None;
        }
        Some(Waiter {
            index: i,
            id: r.id,
            class: r.class,
            tail,
            pages,
            decodes: !r.input.ends_at_prefill(),
            capped: r.queue.passed >= self.config.overtake_max_passes,
            on_disk,
        })
    }

    /// The waiting requests that may overtake at `width`, or restore from
    /// KV-disk to, in overtake order (GitHub #769, #775).
    fn overtake_waiters(&mut self, width: u32) -> Vec<Waiter> {
        let lanes = self.lanes_for_newcomers();
        let mut eligible: Vec<Waiter> =
            (0..self.requests.len()).filter_map(|i| self.overtake_waiter(i, width, lanes)).collect();
        eligible.sort_by(overtake_order);
        eligible
    }

    /// Whether waiting request `i`'s whole reservation and a resident slot
    /// fit the device now beside the room held for the entries that outrank
    /// it and still wait (ADR 0045's entry rule, GitHub #775). A restore that
    /// started holds its room until its request enters, unless an entry ranked
    /// above it takes the room back (GitHub #789), and nothing moves a
    /// request waiting on the device: a waiter ranked above it, waiting for
    /// the holder, would otherwise find its room gone and stop every entry
    /// below it.
    fn fits_beside_those_above(&self, i: usize) -> bool {
        let r = &self.requests[i];
        let above = self.waiting_above(Self::rank_of(r));
        self.resident_slots_used + above.slots < self.capacity.resident_slots
            && self.kv_used_pages + above.pages + r.resources.kv_pages <= self.capacity.kv_pages
    }

    /// Whether a claim on KV-disk may start coming back beside the holder at
    /// this boundary (GitHub #775), whatever the share's account, its restore
    /// taking none of the holder's time: only while the disk channel is idle,
    /// no restore and no write, not even one for retained state, under way.
    fn a_restore_may_start_beside_the_holder(&self) -> bool {
        self.disk.is_some() && !self.disk_busy()
    }

    /// Start the restore from KV-disk of the first of `eligible`, in the
    /// overtake order, whose claim is on the disk and that fits beside those
    /// ranked above it, while the holder prefills (GitHub #775), if a
    /// restore may start: the claim its selection takes, unless it holds
    /// one, then the restore into its own sequence, charged now as a restore
    /// is. It overtakes once its state landed, or enters as any request when
    /// the holder finished first. A file that fails its check is discarded
    /// and its request prefills, as any failed restore's. Whether one
    /// started.
    fn restore_beside_the_holder(&mut self, eligible: &[Waiter], events: &mut Vec<SchedEvent>) -> bool {
        if !self.a_restore_may_start_beside_the_holder() {
            return false;
        }
        let Some(i) = eligible.iter().find(|w| w.on_disk && self.fits_beside_those_above(w.index)).map(|w| w.index)
        else {
            return false;
        };
        if !self.requests[i].holds_claim() {
            let choice = self.choose_claim(i);
            self.take_claim(i, choice, events);
        }
        self.restore_checkpoint_from_disk(i, events);
        true
    }

    /// The claim waiting request `i` stands on (GitHub #769): the one it
    /// holds, kept from a batch that cut or refused it or from a failed call,
    /// or the one its claim selection would take.
    fn overtake_claim(&mut self, i: usize) -> PredictedClaim {
        let r = &self.requests[i];
        // A claim held: the prefill starts at it, and the reservation already
        // shed what it shares. A KV-disk claim whose state has landed stands
        // on its own sequence already.
        if r.holds_claim() {
            let source = if r.resident || r.disk_claim.is_some() {
                ReuseSource::Disk
            } else if r.kv_ram_claim.is_some() {
                ReuseSource::KvRam
            } else {
                ReuseSource::Device
            };
            return PredictedClaim {
                source: Some(source),
                tokens: r.prefill_progress,
                shared_pages: 0,
                returns: false,
            };
        }
        let choice = self.choose_claim(i);
        choice.predicted(&self.prefix)
    }

    /// Whether a request on the device stopped inside one of its media items
    /// (GitHub #774). Its chunks keep that item's encoding held in the
    /// embedding pool until one covers the item's last placeholder, and an
    /// encode makes room only by letting go of encodings nobody holds. With
    /// none held, a new item always fits, the load sizing the pool for one;
    /// with one held, a pool of that size has no room, and an overtaker's
    /// encode would fail its call.
    fn a_media_item_is_held(&self) -> bool {
        self.requests.iter().filter(|r| r.resident).any(|r| {
            let at = r.prefill_progress as usize;
            r.input.multimodal.as_ref().is_some_and(|m| {
                m.media.iter().any(|item| {
                    let span = item.token_span;
                    span.begin < at && at < span.begin + span.count
                })
            })
        })
    }

    /// Whether a moved live sequence waits to come back, or is coming back
    /// (ADR 0045: an overtake never goes ahead of one).
    fn a_moved_live_sequence_waits(&self) -> bool {
        !self.moved_in_rank_order().is_empty()
            || self.kv_ram_in.is_some()
            || matches!(self.restoring, Some((_, Restore::Live { .. })))
    }

    /// The prefill lane's holder (ADR 0018): the first request part-way
    /// through its prefill and staying put, the one overtakes pass (GitHub
    /// #769).
    pub(super) fn prefill_lane_holder(&self) -> Option<usize> {
        self.requests.iter().position(|r| r.mid_prefill())
    }

    /// The free decode lanes beyond those already promised (GitHub #769):
    /// one to every prefilled request queued for one that decodes, and one
    /// to the prefill lane's holder when it will decode, so that an
    /// overtake leaves it its lane (spec #767).
    fn lanes_for_newcomers(&self) -> usize {
        let queued = self
            .requests
            .iter()
            .filter(|r| r.state == RequestState::Prefilling && r.prefill_complete() && !r.input.ends_at_prefill())
            .count();
        let holder = self.prefill_lane_holder().is_some_and(|i| !self.requests[i].input.ends_at_prefill());
        self.free_lanes.len().saturating_sub(queued + usize::from(holder))
    }

    /// Account the wall time `took` of an overtaking call, failed or not, to
    /// the share against the holder it passed (GitHub #769).
    pub(super) fn overtake_spent(&mut self, took: Duration) {
        let Some(overtake) = &mut self.overtakes.running else {
            return;
        };
        overtake.call_time += took;
        if let Some(ledger) = self.overtakes.ledger.as_mut().filter(|ledger| ledger.holder == overtake.holder) {
            ledger.spent += took;
        }
    }

    /// A prefill call of `batch` that took `took` landed (GitHub #769): an
    /// overtake's call ends it once its members finished their prefill, and
    /// leaves it under way while a reuse cut left them a remainder (GitHub
    /// #771), the holder's account untouched either way; any other call is
    /// the time of the holder it leaves holding the prefill lane, the one the
    /// next advance's chunk goes to, when the call carried it.
    pub(super) fn prefill_call_landed(&mut self, took: Duration, batch: &[usize], events: &mut Vec<SchedEvent>) {
        if self.config.overtake_share == 0.0 {
            return;
        }
        if self.overtakes.running.is_some() {
            // GitHub #771: a remainder left keeps the overtake under way; its
            // one event comes after its last call (GitHub #770).
            if self.overtake_members_left().is_none_or(|left| left.is_empty()) {
                self.end_overtake(false, events);
            }
            return;
        }
        self.overtakes.ledger = self.prefill_lane_holder().map(|i| {
            let id = self.requests[i].id;
            let mut ledger = self.overtakes.ledger.filter(|ledger| ledger.holder == id).unwrap_or(Ledger::new(id));
            if batch.contains(&i) {
                ledger.holder_time += took;
            }
            ledger
        });
    }
}
