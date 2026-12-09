//! Spec vram-budget/03 P3, the fixed branch (ADR 0045, GitHub #309): live
//! moves under pool pressure, through the concrete scheduler on a CPU
//! (`MockCompute`, ADR 0006).
//!
//! P0 chose the fixed branch (`docs/findings/2026-10-08-kv-page-growth-gate.md`):
//! a request reserves its whole bound -- prompt plus its cap -- when it is
//! admitted, and only an admission ever moves a sequence. When an admission
//! finds too few pages, retained state goes first, then the lowest-ranked live
//! sequence *below the requester* moves down a tier, mid-generation if need
//! be, and resumes later where it stopped. Rank is class, then submission
//! order; a moved sequence keeps it, and entries onto the device -- restores
//! and admissions alike -- are taken in that order.
//!
//! The mock's token streams are pure functions of the request, so "its output
//! continues unbroken" is checked against the stream it would have emitted had
//! it never moved. That the bytes that come back are the right bytes needs the
//! card: `crates/server/tests/live_moves_gpu.rs`.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use ignis_core::checkpoint::{RetainedKind, RetainedStateOperation, ReuseSource};
use ignis_core::disk::disk_file_bytes;
use ignis_core::scheduler::{DiskBlob, DiskOp, DiskSource};
use ignis_core::types::{DecodeParams, RequestClass, RequestId, RequestInput, RequestState, SchedEvent};
use ignis_core::{ConcreteScheduler, FakeDisk, MockCompute, MockSections, Scheduler, SchedulerConfig};

const MODEL: &str = "qwen3.8-27b";
const PAGE: u32 = 16;

fn input(prompt: Vec<u32>, max_tokens: Option<u32>) -> RequestInput {
    RequestInput {
        decision: None,
        model: MODEL.into(),
        tokens: prompt,
        params: DecodeParams { max_tokens, ..DecodeParams::default() },
        multimodal: None,
        opener_tokens: None,
        user_turn_tokens: None,
        system_block_tokens: None,
        reuse_boundaries: Vec::new(),
        constrained: None,
        forced_literal: None,
        grammar: None,
        warm_up: false,
    }
}

/// A prompt of `n` tokens from `start`, so prompts differ.
fn tokens(start: u32, n: u32) -> Vec<u32> {
    (start..start + n).collect()
}

/// A four-token prompt and `max` tokens to generate: `ceil((4 + max) / 16)`
/// pages.
fn live(start: u32, max: u32) -> RequestInput {
    input(tokens(start, 4), Some(max))
}

/// A pool of 64 pages -- one 1,024-token sequence -- with KV-RAM for `host`
/// nominal blobs and no disk. Prompt reuse off: these scenarios are about live
/// work, and retained state would only move pages around them.
fn pool(host: u64) -> SchedulerConfig {
    SchedulerConfig {
        model: MODEL.into(),
        max_in_flight: 8,
        max_sequence_tokens: 1024,
        kv_capacity_pages: 64,
        kv_page_tokens: PAGE,
        host_capacity_bytes: host,
        prompt_reuse: false,
        retained_slots: 0,
        ..SchedulerConfig::default()
    }
}

/// Every event of a run, the advance each one came in, and a check run on
/// every advance: no sequence on the device is ever held out of a round for
/// pages (AC 35, fixed bullet). A request `Running` before an advance and
/// still `Running` after it, that did not leave the device in it and is not
/// mid-transfer to or from the disk, emitted a token in it.
struct Run {
    sched: ConcreteScheduler,
    tracked: Vec<RequestId>,
    events: Vec<(usize, SchedEvent)>,
    advances: usize,
}

impl Run {
    fn new(sched: ConcreteScheduler) -> Self {
        Self { sched, tracked: Vec::new(), events: Vec::new(), advances: 0 }
    }

    fn submit(&mut self, input: RequestInput, class: RequestClass) -> RequestId {
        let id = self.sched.submit(input, class).expect("admitted to the queue");
        self.tracked.push(id);
        id
    }

    fn step(&mut self) -> Vec<SchedEvent> {
        let running: Vec<RequestId> = self
            .tracked
            .iter()
            .copied()
            .filter(|&r| self.sched.request_state(r) == Some(RequestState::Running) && !self.sched.in_transfer(r))
            .collect();
        let out = self.sched.advance();
        for r in running {
            let left = out.iter().any(|e| {
                matches!(e, SchedEvent::Evicted { request, .. } | SchedEvent::DiskSpilled { request, .. } if *request == r)
            });
            if self.sched.request_state(r) == Some(RequestState::Running) && !self.sched.in_transfer(r) && !left {
                assert!(
                    out.iter().any(|e| matches!(e, SchedEvent::Token { request, .. } if *request == r)),
                    "request {r} stayed on its lane through advance {} and decoded nothing",
                    self.advances
                );
            }
        }
        for e in &out {
            self.events.push((self.advances, e.clone()));
        }
        self.advances += 1;
        out
    }

    fn steps(&mut self, n: usize) {
        for _ in 0..n {
            self.step();
        }
    }

    fn to_idle(&mut self) {
        while !self.sched.is_idle() {
            self.step();
            assert!(self.advances < 100_000, "the scheduler never went idle");
        }
    }

    /// [`Run::to_idle`] within `bound` advances of the run's start, so that a
    /// run that would never end fails at once, naming what still waits.
    fn to_idle_within(&mut self, bound: usize) {
        while !self.sched.is_idle() {
            let waiting: Vec<(RequestId, Option<RequestState>)> = self
                .tracked
                .iter()
                .map(|&r| (r, self.state(r)))
                .filter(|(_, state)| *state != Some(RequestState::Done))
                .collect();
            assert!(
                self.advances < bound,
                "the run is not idle after {bound} advances: {waiting:?} still wait, {} pages in use",
                self.sched.kv_used_pages()
            );
            self.step();
        }
    }

    fn until(&mut self, mut done: impl FnMut(&Self) -> bool) {
        while !done(self) {
            assert!(!self.sched.is_idle(), "the run went idle first");
            assert!(self.advances < 100_000, "the run never got there");
            self.step();
        }
    }

    fn state(&self, r: RequestId) -> Option<RequestState> {
        self.sched.request_state(r)
    }

    fn tokens(&self, r: RequestId) -> Vec<u32> {
        self.events
            .iter()
            .filter_map(|(_, e)| match e {
                SchedEvent::Token { request, token } if *request == r => Some(*token),
                _ => None,
            })
            .collect()
    }

    fn first(&self, f: impl Fn(&SchedEvent) -> bool) -> Option<usize> {
        self.events.iter().find(|(_, e)| f(e)).map(|(at, _)| *at)
    }

    fn has(&self, f: impl Fn(&SchedEvent) -> bool) -> bool {
        self.first(f).is_some()
    }

    /// Where the first event `f` holds of is among the run's events: two
    /// events of one advance come in the order they happened.
    fn event_index(&self, f: impl Fn(&SchedEvent) -> bool) -> Option<usize> {
        self.events.iter().position(|(_, e)| f(e))
    }

    /// Any sequence leaving the device, to KV-RAM or to the disk.
    fn moved_any(&self) -> bool {
        self.has(|e| {
            matches!(e, SchedEvent::Evicted { .. } | SchedEvent::DiskSpilled { from: DiskSource::Device, .. })
        })
    }

    fn evicted(&self, r: RequestId) -> bool {
        self.has(|e| matches!(e, SchedEvent::Evicted { request, .. } if *request == r))
    }

    fn done(&self, r: RequestId) -> bool {
        self.has(|e| matches!(e, SchedEvent::Done { request, .. } if *request == r))
    }

    fn assert_no_work_lost(&self) {
        assert!(!self.has(|e| matches!(e, SchedEvent::Requeued { .. })), "no request lost its work");
        assert!(!self.has(|e| matches!(e, SchedEvent::SnapshotDropped { .. })), "no snapshot was dropped");
    }
}

/// `request`'s stream as the mock emits it had it never moved.
fn expected(compute: &MockCompute, request: RequestId, n: u32) -> Vec<u32> {
    (0..n).map(|step| compute.token_for(request, step)).collect()
}

// ── AC 28 (fixed): the reservation is the bound, from admission ─────────────

#[test]
fn a_request_reserves_its_whole_bound_at_admission_and_never_grows() {
    // Flash-Next's page and context: the default cap, not the context, binds.
    const CONTEXT: u32 = 262_144;
    const PROMPT: u32 = 1_000;
    let pages = |tokens: u32| tokens.div_ceil(64);
    for (default_max_tokens, max_tokens, bound) in [
        // Without a cap: prompt plus the flag's value, at its default and at
        // another value.
        (38_912, None, PROMPT + 38_912),
        (8_192, None, PROMPT + 8_192),
        // `0` is no default: the whole context, today's rule.
        (0, None, CONTEXT),
        // An explicit cap is today's reservation, whatever the flag says.
        (8_192, Some(500), PROMPT + 500),
        (38_912, Some(100_000), PROMPT + 100_000),
    ] {
        let mut sched = ConcreteScheduler::with_config(
            SchedulerConfig {
                model: MODEL.into(),
                kv_page_tokens: 64,
                max_sequence_tokens: CONTEXT,
                kv_capacity_pages: 8_192,
                default_max_tokens,
                ..SchedulerConfig::default()
            },
            Arc::new(MockCompute::new()),
        );
        let id = sched
            .submit(input(tokens(1, PROMPT), max_tokens), RequestClass::Agent)
            .expect("admitted");
        sched.advance();
        assert_ne!(sched.request_state(id), Some(RequestState::Admitted), "materialized at its first chunk");
        let label = format!("default {default_max_tokens}, max_tokens {max_tokens:?}");
        assert_eq!(sched.kv_used_pages(), pages(bound), "{label}: the whole bound at admission");
        for _ in 0..64 {
            sched.advance();
            assert_eq!(sched.kv_used_pages(), pages(bound), "{label}: and it never grows");
        }
    }
}

// ── AC 33: an admission is the trigger ──────────────────────────────────────

#[test]
fn an_interactive_admission_moves_a_decoding_agent_which_resumes_on_a_lane_unbroken() {
    let compute = Arc::new(MockCompute::new());
    let mut run = Run::new(ConcreteScheduler::with_config(pool(4), compute.clone()));
    let a = run.submit(live(1, 600), RequestClass::Agent); // 38 pages
    run.steps(3);
    assert!(!run.tokens(a).is_empty(), "A decodes alone first");

    // B needs 38 pages beside A's 38 of 64: A moves, mid-generation.
    let b = run.submit(live(100, 600), RequestClass::Interactive);
    run.step();
    assert!(run.evicted(a), "A left the device for KV-RAM, at the round boundary");
    assert_eq!(run.state(a), Some(RequestState::Evicted));
    assert_eq!(run.state(b), Some(RequestState::Running), "B took its pages in the same advance");

    run.until(|run| run.has(|e| matches!(e, SchedEvent::Restored { request, .. } if *request == a)));
    assert!(
        run.has(|e| matches!(e, SchedEvent::Restored { request, lane: Some(_), .. } if *request == a)),
        "a victim that held a lane comes back on one"
    );
    assert_eq!(run.state(a), Some(RequestState::Running));
    run.to_idle();
    assert!(run.done(a) && run.done(b));
    assert_eq!(run.tokens(a), expected(&compute, a, 600), "A's output continues unbroken across the move");
    run.assert_no_work_lost();
    assert_eq!(run.sched.kv_used_pages(), 0);
}

#[test]
fn an_interactive_admission_moves_a_lane_less_agent_which_resumes_prefilling_from_its_progress() {
    // A lane-less victim is one waiting for a lane: in this loop a fresh
    // admission never runs beside a half-prefilled prompt (the prefill lane
    // serves that one alone), so a sequence at a chunk boundary is never an
    // admission's victim. Eight Interactive lanes hold every lane, each with a
    // blob larger than the disk -- so the head's lane deal cannot move one --
    // and an Agent finishes its prompt and waits for a lane. No KV-RAM: there
    // a lane holder's refused move would give up what the tier holds.
    let compute = Arc::new(
        MockCompute::with_sections(MockSections { image_bytes: 0, bytes_per_token: 100 })
            .with_disk(FakeDisk::with_room(1 << 30)),
    );
    let mut run = Run::new(ConcreteScheduler::with_config(
        SchedulerConfig {
            max_in_flight: 16,
            resident_slot_capacity: 16,
            kv_capacity_pages: 80,
            // One file of up to 40 tokens: P's, never a lane holder's.
            kv_disk_capacity_bytes: disk_file_bytes(4_000),
            ..pool(0)
        },
        compute.clone(),
    ));
    let lanes: Vec<RequestId> =
        (0..8).map(|i| run.submit(input(tokens(1000 + 100 * i, 40), Some(100)), RequestClass::Interactive)).collect(); // 9 pages each
    run.step();
    assert!(lanes.iter().all(|&l| run.state(l) == Some(RequestState::Running)), "every lane is held");
    let p = run.submit(live(5000, 12), RequestClass::Agent); // 1 page
    run.steps(2);
    assert_eq!(run.state(p), Some(RequestState::Prefilling), "P finished its prompt and waits for a lane");
    assert_eq!(run.sched.prefill_progress(p), Some(4));
    assert!(!run.moved_any(), "no lane holder could be moved for P's lane");

    // I needs 8 pages, and 73 of 80 are held: P, the Agent not decoding, goes.
    let i = run.submit(live(6000, 120), RequestClass::Interactive);
    run.until(|run| run.has(|e| matches!(e, SchedEvent::DiskSpilled { request, .. } if *request == p)));
    assert_eq!(compute.disk_spills(), vec![(DiskBlob::Live(p), DiskSource::Device)], "P, and only P, left the device");

    run.until(|run| run.has(|e| matches!(e, SchedEvent::Restored { request, .. } if *request == p)));
    assert!(
        run.has(|e| matches!(e, SchedEvent::Restored { request, lane: None, .. } if *request == p)),
        "a lane-less victim comes back without one"
    );
    // It resumed as Prefilling, from its progress: a lane deal is all it
    // waited for, and none of its prompt was sent again.
    assert_eq!(run.sched.prefill_progress(p), Some(4), "from its progress, not from zero");
    let chunks = |run: &Run| {
        run.events
            .iter()
            .filter(|(_, e)| matches!(e, SchedEvent::PrefillChunk { request, .. } if *request == p))
            .count()
    };
    assert_eq!(chunks(&run), 1);
    run.to_idle();
    assert_eq!(chunks(&run), 1, "P never prefilled again");
    assert!(run.done(p) && run.done(i));
    assert_eq!(run.tokens(p), expected(&compute, p, 12), "P's output continues unbroken");
    run.assert_no_work_lost();
}

#[test]
fn an_agent_admission_behind_a_resident_agent_moves_nothing_and_waits() {
    // KV-RAM and the disk both have room: the wait is the rank, not the tiers.
    let compute = Arc::new(MockCompute::new().with_disk(FakeDisk::with_room(1 << 30)));
    let mut run = Run::new(ConcreteScheduler::with_config(
        SchedulerConfig { kv_disk_capacity_bytes: 1 << 20, ..pool(4) },
        compute.clone(),
    ));
    let a = run.submit(live(1, 600), RequestClass::Agent); // 38 pages
    run.steps(3);
    let n = run.submit(live(100, 600), RequestClass::Agent); // 38 pages: never both
    for _ in 0..50 {
        run.step();
        assert_eq!(run.state(n), Some(RequestState::Admitted), "N waits, held in Admitted");
    }
    assert!(!run.moved_any(), "an Agent admission moves no older Agent");
    assert!(run.tokens(a).len() >= 50, "A keeps decoding meanwhile");

    // A completes: N is admitted at the next advance.
    run.until(|run| run.done(a));
    let finished = run.advances - 1;
    run.to_idle();
    let admitted = run.first(|e| matches!(e, SchedEvent::Admitted { request, .. } if *request == n));
    assert_eq!(admitted, Some(finished + 1), "N enters when room returns");
    assert!(!run.moved_any());
    assert_eq!(run.tokens(n), expected(&compute, n, 600));
    run.assert_no_work_lost();
}

// ── AC 32: the rank gate ────────────────────────────────────────────────────

#[test]
fn an_agent_need_never_moves_an_interactive_sequence_nor_a_newer_interactive_an_older_one() {
    for newcomer in [RequestClass::Agent, RequestClass::Interactive] {
        let compute = Arc::new(MockCompute::new().with_disk(FakeDisk::with_room(1 << 30)));
        let mut run = Run::new(ConcreteScheduler::with_config(
            SchedulerConfig { kv_disk_capacity_bytes: 1 << 20, ..pool(4) },
            compute.clone(),
        ));
        let resident = run.submit(live(1, 600), RequestClass::Interactive);
        run.steps(3);
        let n = run.submit(live(100, 600), newcomer);
        for _ in 0..50 {
            run.step();
            assert_eq!(run.state(n), Some(RequestState::Admitted), "a {newcomer:?} newcomer waits");
        }
        assert!(!run.moved_any(), "the older Interactive is never moved for a {newcomer:?}");
        run.to_idle();
        assert_eq!(run.tokens(resident), expected(&compute, resident, 600));
        assert_eq!(run.tokens(n), expected(&compute, n, 600));
        run.assert_no_work_lost();
    }
}

#[test]
fn an_interactive_newcomer_moves_the_youngest_agent_first() {
    // Two Agents decode; an Interactive needs one of them out: the
    // latest-submitted goes, the older stays and keeps decoding.
    let compute = Arc::new(MockCompute::new());
    let mut run = Run::new(ConcreteScheduler::with_config(pool(4), compute.clone()));
    let older = run.submit(live(1, 380), RequestClass::Agent); // 24 pages
    let younger = run.submit(live(100, 380), RequestClass::Agent); // 24 pages
    run.steps(3);
    let i = run.submit(live(200, 300), RequestClass::Interactive); // 19 pages: one Agent out
    run.step();
    assert!(run.evicted(younger) && !run.evicted(older));
    run.to_idle();
    for (r, n) in [(older, 380), (younger, 380), (i, 300)] {
        assert_eq!(run.tokens(r), expected(&compute, r, n), "{r} generated all of it, unbroken");
    }
    run.assert_no_work_lost();
}

// ── AC 34 (fixed): the entry rule ───────────────────────────────────────────

#[test]
fn a_moved_agent_comes_back_before_a_later_agent_newcomer_that_would_fit_sooner() {
    let compute = Arc::new(MockCompute::new());
    let mut run = Run::new(ConcreteScheduler::with_config(pool(4), compute.clone()));
    let a = run.submit(live(1, 380), RequestClass::Agent); // 24 pages
    run.steps(3);
    let i = run.submit(live(100, 700), RequestClass::Interactive); // 44 pages: A out
    run.step();
    assert!(run.evicted(a));

    // N would fit in the 20 pages I leaves, now: it waits for A all the same.
    let n = run.submit(live(200, 300), RequestClass::Agent); // 19 pages
    while run.state(a) == Some(RequestState::Evicted) {
        assert_eq!(run.state(n), Some(RequestState::Admitted), "N waits while A, which outranks it, is off the device");
        run.step();
    }
    let restored = run.first(|e| matches!(e, SchedEvent::Restored { request, .. } if *request == a));
    let entered = run.first(|e| matches!(e, SchedEvent::PrefillChunk { request, .. } if *request == n));
    assert!(restored.is_some());
    assert!(entered.is_none() || entered >= restored, "A came back before N entered");
    run.to_idle();
    for (r, max) in [(a, 380), (i, 700), (n, 300)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max), "{r} generated all of it, unbroken");
    }
    run.assert_no_work_lost();
}

#[test]
fn a_restore_never_moves_anything_and_waits_for_its_whole_reservation() {
    let compute = Arc::new(MockCompute::new());
    let mut run = Run::new(ConcreteScheduler::with_config(pool(4), compute.clone()));
    let a = run.submit(live(1, 600), RequestClass::Agent); // 38 pages
    run.steps(3);
    let i1 = run.submit(live(100, 420), RequestClass::Interactive); // 27 pages: A out
    run.step();
    assert!(run.evicted(a));
    // I2 outranks A: it enters into the room I1 left, before A is back.
    let i2 = run.submit(live(200, 500), RequestClass::Interactive); // 32 pages
    run.steps(2);
    assert_eq!(run.state(i2), Some(RequestState::Running));

    // I1 ends: its 27 pages and the 5 free are short of A's 38. A waits for
    // free room and moves nothing to make it.
    run.until(|run| run.done(i1));
    let moves = |run: &Run| run.events.iter().filter(|(_, e)| matches!(e, SchedEvent::Evicted { .. })).count();
    let before = moves(&run);
    while !run.done(i2) {
        assert_eq!(run.state(a), Some(RequestState::Evicted), "A is not back while its reservation does not fit");
        run.step();
    }
    assert_eq!(moves(&run), before, "nothing was moved for A's restore");
    run.to_idle();
    for (r, max) in [(a, 600), (i1, 420), (i2, 500)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max), "{r} generated all of it, unbroken");
    }
    run.assert_no_work_lost();
}

#[test]
fn restores_are_taken_in_rank_order() {
    // Two Agents moved out by one Interactive need. While it runs, the room
    // it leaves would take the younger and not the older: the younger waits
    // all the same, and comes back with the older once there is room for
    // both.
    let compute = Arc::new(MockCompute::new());
    let mut run = Run::new(ConcreteScheduler::with_config(pool(4), compute.clone()));
    let older = run.submit(live(1, 600), RequestClass::Agent); // 38 pages
    let younger = run.submit(live(100, 380), RequestClass::Agent); // 24 pages
    run.steps(3);
    let i = run.submit(live(200, 600), RequestClass::Interactive); // 38 pages: both out
    run.step();
    assert!(run.evicted(older) && run.evicted(younger));
    while !run.done(i) {
        assert_eq!(
            run.state(younger),
            Some(RequestState::Evicted),
            "the 26 pages beside I would take the younger, which waits for the older"
        );
        run.step();
    }
    run.to_idle();
    let at = |r: RequestId| run.first(|e| matches!(e, SchedEvent::Restored { request, .. } if *request == r));
    assert!(at(older).is_some() && at(older) <= at(younger), "the older Agent came back first");
    for (r, max) in [(older, 600), (younger, 380), (i, 600)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max));
    }
    run.assert_no_work_lost();
}

#[test]
fn rank_order_holds_across_kv_ram_and_the_disk() {
    // The older Agent's blob is too large for KV-RAM and goes to the disk;
    // the younger's lands in KV-RAM, a synchronous restore away. While the
    // Interactive need runs, the younger would fit and the older would not:
    // the younger waits for the older, whichever tier each is in.
    let compute = Arc::new(
        MockCompute::with_sections(MockSections { image_bytes: 0, bytes_per_token: 1 })
            .with_disk(FakeDisk::with_room(1 << 30)),
    );
    let mut run = Run::new(ConcreteScheduler::with_config(
        SchedulerConfig {
            host_capacity_bytes: 100,
            kv_disk_capacity_bytes: 4 * disk_file_bytes(1_000),
            ..pool(0)
        },
        compute.clone(),
    ));
    let older = run.submit(input(tokens(1, 300), Some(300)), RequestClass::Agent); // 38 pages, a ~300-byte blob
    let younger = run.submit(live(1_000, 380), RequestClass::Agent); // 24 pages, a ~10-byte blob
    run.steps(3);
    let i = run.submit(live(2_000, 600), RequestClass::Interactive); // 38 pages: both out
    run.until(|run| run.has(|e| matches!(e, SchedEvent::DiskSpilled { request, .. } if *request == older)));
    assert!(run.evicted(younger), "the younger went to KV-RAM");
    while !run.done(i) {
        assert_eq!(run.state(younger), Some(RequestState::Evicted), "the younger waits for the older");
        run.step();
    }
    run.to_idle();
    for (r, max) in [(older, 300), (younger, 380), (i, 600)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max));
    }
    run.assert_no_work_lost();
}

#[test]
fn a_victim_already_on_the_disk_does_not_come_back_into_the_room_it_left() {
    // An Interactive need two Agents have to leave, one spill at a time. The
    // first is on the disk while the second's spill runs: its pages are free,
    // and it would fit back into them, but the need it left for outranks it.
    // Without that, the two would trade places on the disk forever.
    let compute = Arc::new(MockCompute::new().with_disk(FakeDisk::with_room(1 << 30)));
    let mut run = Run::new(ConcreteScheduler::with_config(
        SchedulerConfig { kv_disk_capacity_bytes: 4 * disk_file_bytes(1), ..pool(0) },
        compute.clone(),
    ));
    let a1 = run.submit(live(1, 380), RequestClass::Agent); // 24 pages
    let a2 = run.submit(live(100, 380), RequestClass::Agent); // 24 pages
    run.steps(3);
    let i = run.submit(live(200, 700), RequestClass::Interactive); // 44 pages: both out
    run.until(|run| run.has(|e| matches!(e, SchedEvent::PrefillChunk { request, .. } if *request == i)));
    let entered = run.first(|e| matches!(e, SchedEvent::PrefillChunk { request, .. } if *request == i)).unwrap();
    for a in [a1, a2] {
        assert!(
            run.has(|e| matches!(e, SchedEvent::DiskSpilled { request, .. } if *request == a)),
            "{a} went to the disk"
        );
        assert!(
            !run.has(|e| matches!(e, SchedEvent::Restored { request, .. } if *request == a)),
            "{a} did not come back before I entered (advance {entered})"
        );
    }
    run.to_idle();
    let spills = run.events.iter().filter(|(_, e)| matches!(e, SchedEvent::DiskSpilled { .. })).count();
    assert_eq!(spills, 2, "each went to the disk once");
    for (r, max) in [(a1, 380), (a2, 380), (i, 700)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max));
    }
    run.assert_no_work_lost();
}

#[test]
fn a_need_the_eligible_victims_cannot_cover_moves_nothing() {
    // An older Interactive and an Agent hold 57 of 64 pages. A newer
    // Interactive needs 38: the Agent's 19 and the 7 free fall short, and the
    // older Interactive ranks above it. Nothing moves -- the Agent would only
    // come back into its own room -- and the newcomer waits for the older one
    // to finish.
    let compute = Arc::new(MockCompute::new());
    let mut run = Run::new(ConcreteScheduler::with_config(pool(4), compute.clone()));
    let j = run.submit(live(1, 600), RequestClass::Interactive); // 38 pages
    let a = run.submit(live(100, 300), RequestClass::Agent); // 19 pages
    run.steps(3);
    let i = run.submit(live(200, 600), RequestClass::Interactive); // 38 pages
    run.until(|run| run.done(j));
    assert!(!run.moved_any(), "nothing moved for a need it could not meet");
    run.to_idle();
    for (r, max) in [(j, 600), (a, 300), (i, 600)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max));
    }
    assert!(!run.moved_any());
    run.assert_no_work_lost();
}

// ── AC 33 (fixed) and AC 35 (fixed) ─────────────────────────────────────────

#[test]
fn nothing_but_an_admission_moves_a_sequence() {
    // Two Agents fill 62 of 64 pages and decode to their ends; nothing else
    // arrives, so nothing moves, and every round takes both lanes (the
    // per-advance check in `Run::step`).
    let compute = Arc::new(MockCompute::new().with_disk(FakeDisk::with_room(1 << 30)));
    let mut run = Run::new(ConcreteScheduler::with_config(
        SchedulerConfig { kv_disk_capacity_bytes: 1 << 20, ..pool(4) },
        compute.clone(),
    ));
    let a = run.submit(live(1, 600), RequestClass::Agent); // 38 pages
    let b = run.submit(live(100, 380), RequestClass::Agent); // 24 pages
    run.to_idle();
    assert!(!run.moved_any(), "no admission, no move");
    let lengths: HashMap<RequestId, usize> = [a, b].into_iter().map(|r| (r, run.tokens(r).len())).collect();
    assert_eq!(lengths[&a], 600);
    assert_eq!(lengths[&b], 380);
}

// ── GitHub #444: a move counts the pages it leaves to retained state alone ──

/// [`pool`] with prompt reuse on, and retained slots for the checkpoints and
/// prefixes the turns below leave.
fn reuse_pool() -> SchedulerConfig {
    SchedulerConfig { prompt_reuse: true, retained_slots: 4, ..pool(4) }
}

/// An Agent conversation's turn: 70 prompt tokens whose generation opener ends
/// at 66, so its checkpoint stands on the four whole pages below the opener,
/// and 300 tokens to generate: 24 pages in all.
fn agent_turn() -> RequestInput {
    let mut turn = input(tokens(1, 70), Some(300));
    turn.opener_tokens = Some(66);
    turn
}

/// [`agent_turn`] with a picture whose placeholders run from token 4 to 64,
/// across its opener's page floor at 64. No claimable prefix may end inside
/// it (#193), so the turn's capture lends the pages below the opener to a
/// pages-only link (ADR 0029, #306; on the 27B since #249) instead of
/// publishing them.
fn agent_image_turn() -> RequestInput {
    use ignis_core::vision::{Grid, MediaItem, Multimodal, TokenSpan};
    let mut turn = agent_turn();
    turn.multimodal = Some(Arc::new(Multimodal {
        positions: (0..3).flat_map(|_| 0..70).collect(),
        rope_delta: 0,
        media: vec![MediaItem {
            grid: Grid { t: 1, h: 2, w: 2 * 61 },
            token_span: TokenSpan { begin: 4, count: 61 },
            patches: Vec::new(),
            content_digest: [0xAA; 32],
        }],
    }));
    turn
}

/// The turn's prompt up to its opener's page floor, then a question of its
/// own: a sibling that claims the head the turn published.
fn sibling_of_agent_turn(max: u32) -> RequestInput {
    input(tokens(1, 64).into_iter().chain(900..906).collect(), Some(max))
}

#[test]
fn an_interactive_need_moves_an_agent_that_published_its_prefix_in_the_same_advance() {
    // A's system block, two pages, is a retained prefix; the two pages above
    // it, up to its opener's page floor, are a prefix chained over it, which
    // A's checkpoint stands on. A's own reservation is the 20 pages left. I
    // needs 63 of 64: A's 20 fall short, and A's 20 with its 4 published
    // pages do not. Moving A leaves the chained prefix to nothing and the
    // system block to its retention alone, so both come back -- the retention
    // given up for I, as retained state always is -- and I takes its pages in
    // the advance A moves.
    let compute = Arc::new(MockCompute::new());
    let mut run = Run::new(ConcreteScheduler::with_config(reuse_pool(), compute.clone()));
    let mut turn = agent_turn();
    turn.system_block_tokens = Some(2 * PAGE);
    let a = run.submit(turn, RequestClass::Agent);
    run.steps(4);
    assert!(!run.tokens(a).is_empty(), "A decodes alone first");
    assert_eq!(run.sched.prefix_pinned_pages(), 4, "A published its system block and the pages up to its floor");

    let i = run.submit(live(500, 1000), RequestClass::Interactive); // 63 pages
    run.step();
    assert!(run.evicted(a), "A left the device for KV-RAM, its published pages with it");
    assert_eq!(run.state(i), Some(RequestState::Running), "I took its pages in the same advance");
    run.to_idle();
    for (r, max) in [(a, 300), (i, 1000)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max), "{r} generated all of it, unbroken");
    }
    run.assert_no_work_lost();
}

#[test]
fn an_interactive_need_moves_an_agent_that_lent_its_pages_to_a_link() {
    // A's picture spans its opener's page floor, so its capture lends the four
    // pages below its opener to a pages-only link, and its reservation shrinks
    // to 20 pages. I needs 63 of 64: only A's 20 and its 4 lent pages cover it.
    //
    // It lends on either load: where the opener's page rides the capture
    // (Flash-Next, #306), and on the 27B because its picture spans the floor
    // (#249).
    for rides_capture in [true, false] {
        let compute = Arc::new(MockCompute::new());
        let mut run = Run::new(ConcreteScheduler::with_config(
            SchedulerConfig { opener_page_rides_capture: rides_capture, ..reuse_pool() },
            compute.clone(),
        ));
        let a = run.submit(agent_image_turn(), RequestClass::Agent);
        run.steps(4);
        assert!(!run.tokens(a).is_empty(), "A decodes alone first");
        assert_eq!(
            run.sched.prefix_pinned_pages(),
            4,
            "rides the capture: {rides_capture}: A lent the four pages below its opener to a link"
        );

        let i = run.submit(live(500, 1000), RequestClass::Interactive); // 63 pages
        run.step();
        assert!(run.evicted(a), "rides the capture: {rides_capture}: A left the device, its lent pages with it");
        assert_eq!(run.state(i), Some(RequestState::Running), "I took its pages in the same advance");
        run.to_idle();
        for (r, max) in [(a, 300), (i, 1000)] {
            assert_eq!(run.tokens(r), expected(&compute, r, max), "{r} generated all of it, unbroken");
        }
        run.assert_no_work_lost();
    }
}

#[test]
fn a_move_counts_no_page_a_live_claimant_stands_on() {
    // S, an Interactive request older than I, claimed the four pages A
    // published and decodes on them, with three pages of its own above them;
    // it ends long before A does. I needs 61 pages beside A's 20, S's 3 and
    // the 4 they share: moving A would free its 20 and leave the 4 to S,
    // short of I's need. Nothing moves until S is done; then A's 20 and the 4
    // it alone holds cover I, its 20 alone do not, and A moves.
    let compute = Arc::new(MockCompute::new());
    let mut run = Run::new(ConcreteScheduler::with_config(reuse_pool(), compute.clone()));
    let a = run.submit(agent_turn(), RequestClass::Agent);
    run.steps(4);
    let s = run.submit(sibling_of_agent_turn(40), RequestClass::Interactive); // 7 pages, 4 of them A's
    run.steps(2);
    assert_eq!(run.sched.shared_prefix_of(s).map(|(_, tokens)| tokens), Some(64), "S stands on A's head");

    let i = run.submit(live(500, 960), RequestClass::Interactive); // 61 pages
    run.until(|run| run.done(s));
    assert!(!run.moved_any(), "A did not move while S stood on its pages");
    assert_eq!(run.state(i), Some(RequestState::Admitted), "I waited");
    run.step();
    assert!(run.evicted(a), "once S was done, A moved for I");
    assert_eq!(run.state(i), Some(RequestState::Running), "and I took its pages in the same advance");
    run.to_idle();
    for (r, max) in [(a, 300), (s, 40), (i, 960)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max), "{r} generated all of it, unbroken");
    }
    run.assert_no_work_lost();
}

#[test]
fn a_move_counts_the_pages_a_claim_waiting_below_the_need_holds() {
    // R continues A's conversation: it claimed A's checkpoint, which holds the
    // four pages under it and its tail page for R's first chunk, and R waits
    // for room behind A, which outranks it. I needs 63 of 64: A's 20 fall
    // short, and so do A's 20 and the four while R's claim keeps them. That
    // claim is a bet R has not cashed yet, and R ranks below I, so it goes as
    // retained state goes (GitHub #445): I moves A, and the four and the tail
    // page come back with R's claim and the checkpoint, in the advance I
    // arrives. R prefills its whole prompt later. Until #445 this test
    // cancelled R to get I in: without the cancel, nothing ever ran again.
    let compute = Arc::new(MockCompute::new());
    let mut run = Run::new(ConcreteScheduler::with_config(reuse_pool(), compute.clone()));
    let a = run.submit(agent_turn(), RequestClass::Agent);
    run.steps(4);
    // 45 pages past the 4 it shares with A's checkpoint: they do not fit beside
    // A's 25.
    let r = run.submit(next_turn(), RequestClass::Agent);
    run.step();
    assert_eq!(run.state(r), Some(RequestState::Admitted), "R waits for room");
    assert!(run.sched.shared_prefix_of(r).is_some(), "R holds the pages under A's checkpoint");

    let i = run.submit(live(500, 1000), RequestClass::Interactive); // 63 pages
    run.step();
    assert!(run.evicted(a), "A moved for I");
    assert_eq!(run.state(i), Some(RequestState::Running), "and I took its pages in the same advance");
    assert!(run.sched.shared_prefix_of(r).is_none(), "R's claim went for them");
    run.to_idle_within(3_000);
    for (r, max) in [(a, 300), (i, 1000), (r, 700)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max), "{r} generated all of it, unbroken");
    }
    run.assert_no_work_lost();
}

// ── GitHub #445: a claim a waiting request holds yields to a need above it ──

/// The next turn of [`agent_turn`]'s conversation: its prompt up to the
/// opener, then ten tokens of its own, so it claims the turn's checkpoint.
/// 776 tokens in all: 49 pages, 45 past the four it shares with the turn.
fn next_turn() -> RequestInput {
    input(tokens(1, 66).into_iter().chain(700..710).collect(), Some(700))
}

#[test]
fn a_waiting_claim_yields_once_it_is_what_keeps_a_need_out() {
    // A is an Interactive turn; R continues its conversation as an Agent: it
    // claimed A's checkpoint, which holds the four pages under it and its tail
    // page for R's first chunk, and it waits for room. I, Interactive and
    // after A, needs 63 of 64 and can move nothing, since A outranks it.
    // While A decodes, giving R's claim up would free the tail page alone,
    // short of I's need, so it stays. Once A is done, R's claim is all that
    // keeps I out: it ranks below I and goes as retained state goes, and I
    // enters in the next advance. R prefills its whole prompt later.
    let compute = Arc::new(MockCompute::new());
    let mut run = Run::new(ConcreteScheduler::with_config(reuse_pool(), compute.clone()));
    let a = run.submit(agent_turn(), RequestClass::Interactive);
    run.steps(4);
    let r = run.submit(next_turn(), RequestClass::Agent);
    run.step();
    assert_eq!(run.state(r), Some(RequestState::Admitted), "R waits for room");
    assert!(run.sched.shared_prefix_of(r).is_some(), "R holds the pages under A's checkpoint");

    let i = run.submit(live(500, 1000), RequestClass::Interactive); // 63 pages
    run.until(|run| run.done(a));
    assert_eq!(run.state(i), Some(RequestState::Admitted), "I waited for A, which it cannot move");
    assert!(run.sched.shared_prefix_of(r).is_some(), "R's claim stayed while it could not make I's room");
    assert_eq!(run.sched.retained_tail_pages(), 1, "and so did the checkpoint's tail page");
    run.step();
    assert_eq!(run.state(i), Some(RequestState::Running), "I took its pages in the next advance");
    assert!(run.sched.shared_prefix_of(r).is_none(), "R's claim went for them");
    assert!(!run.moved_any(), "nothing moved");
    run.to_idle_within(3_000);
    for (r, max) in [(a, 300), (i, 1000), (r, 700)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max), "{r} generated all of it, unbroken");
    }
    run.assert_no_work_lost();
}

#[test]
fn a_waiting_claim_yields_to_a_moved_sequence_it_keeps_out() {
    // The entry rule's side. I's need moved M, an Agent of 60 pages, to
    // KV-RAM. P, an Interactive turn, then left a checkpoint, and R, an Agent
    // continuing P's conversation and ranked below M, claimed it: R waits
    // behind M, as entries are taken in rank order. Once I and P are done, M
    // needs 60 pages and R's claim keeps five of the 64. It ranks below M and
    // goes as retained state goes, M comes back in the advance I ends, and R
    // prefills its whole prompt once M is done.
    let compute = Arc::new(MockCompute::new());
    let mut run = Run::new(ConcreteScheduler::with_config(reuse_pool(), compute.clone()));
    let m = run.submit(live(10, 956), RequestClass::Agent); // 60 pages
    run.steps(3);
    let i = run.submit(live(500, 476), RequestClass::Interactive); // 30 pages
    run.step();
    assert!(run.evicted(m), "I moved M");
    let p = run.submit(agent_turn(), RequestClass::Interactive); // 24 pages and a tail page
    run.steps(4);
    let r = run.submit(next_turn(), RequestClass::Agent);
    run.step();
    assert!(run.sched.shared_prefix_of(r).is_some(), "R holds the pages under P's checkpoint");

    run.until(|run| run.done(p));
    assert!(run.sched.shared_prefix_of(r).is_some(), "R's claim stays while I holds the room M needs");
    run.until(|run| run.done(i));
    let restored = run.first(|e| matches!(e, SchedEvent::Restored { request, .. } if *request == m));
    assert_eq!(restored, run.first(|e| matches!(e, SchedEvent::Done { request, .. } if *request == i)), "M came back in the advance I ended");
    assert!(run.sched.shared_prefix_of(r).is_none(), "R's claim went for its room");
    run.to_idle_within(3_000);
    for (r, max) in [(m, 956), (i, 476), (p, 300), (r, 700)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max), "{r} generated all of it, unbroken");
    }
    run.assert_no_work_lost();
}

#[test]
fn a_waiting_claim_yields_to_a_moved_sequence_coming_back_from_the_disk() {
    // As above with no KV-RAM: I's need moved M, an Agent of 60 pages, to the
    // disk. P left a checkpoint and R, ranked below M, claimed it. Once I and
    // P are done, M needs 60 pages and R's claim keeps five of the 64: it goes
    // as retained state goes, and M's restore from the disk starts in the
    // advance I ends. A disk restore lands a window at a time.
    let compute = Arc::new(MockCompute::new().with_disk(FakeDisk::with_room(1 << 30)));
    let mut run = Run::new(ConcreteScheduler::with_config(
        SchedulerConfig { kv_disk_capacity_bytes: 1 << 20, ..SchedulerConfig { prompt_reuse: true, retained_slots: 4, ..pool(0) } },
        compute.clone(),
    ));
    let m = run.submit(live(10, 956), RequestClass::Agent); // 60 pages
    run.steps(3);
    let i = run.submit(live(500, 476), RequestClass::Interactive); // 30 pages
    run.until(|run| run.state(i) == Some(RequestState::Running));
    assert_eq!(compute.disk_spills(), vec![(DiskBlob::Live(m), DiskSource::Device)], "I moved M to the disk");
    let p = run.submit(agent_turn(), RequestClass::Interactive); // 24 pages and a tail page
    run.steps(4);
    let r = run.submit(next_turn(), RequestClass::Agent);
    run.step();
    assert!(run.sched.shared_prefix_of(r).is_some(), "R holds the pages under P's checkpoint, on the device");

    run.until(|run| run.done(p));
    assert!(run.sched.shared_prefix_of(r).is_some(), "R's claim stays while I holds the room M needs");
    assert!(compute.disk_restores().is_empty(), "and M stays on the disk");
    run.until(|run| run.done(i));
    assert_eq!(compute.disk_restores(), vec![DiskBlob::Live(m)], "M's restore started in the advance I ended");
    assert!(run.sched.shared_prefix_of(r).is_none(), "R's claim went for its room");
    run.to_idle_within(3_000);
    for (r, max) in [(m, 956), (i, 476), (p, 300), (r, 700)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max), "{r} generated all of it, unbroken");
    }
    run.assert_no_work_lost();
}

#[test]
fn a_waiting_claim_never_yields_to_an_entry_below_its_claimant() {
    // H, Interactive, decodes on 38 pages to the end. P, an Interactive turn,
    // moved M, an Agent of 3 pages, for its room and left a checkpoint. C, an
    // Interactive request continuing P's conversation, claimed it and waits
    // for H: its 23 pages past the four do not fit beside H once P is done.
    // M's room comes after C's; giving C's claim up would make it, but C
    // outranks M, so the claim stays, and C resumes from P's checkpoint once
    // H is done.
    let compute = Arc::new(MockCompute::new());
    let mut run = Run::new(ConcreteScheduler::with_config(reuse_pool(), compute.clone()));
    let h = run.submit(live(600, 604), RequestClass::Interactive); // 38 pages
    let m = run.submit(live(10, 40), RequestClass::Agent); // 3 pages
    run.steps(2);
    let p = run.submit(agent_turn(), RequestClass::Interactive); // 24 pages and a tail page
    run.step();
    assert!(run.evicted(m), "P moved M");
    run.steps(4);
    let c = run.submit(input(tokens(1, 66).into_iter().chain(700..710).collect(), Some(356)), RequestClass::Interactive); // 27 pages
    run.step();
    assert_eq!(run.state(c), Some(RequestState::Admitted), "C waits for room");
    assert!(run.sched.shared_prefix_of(c).is_some(), "C holds the pages under P's checkpoint");

    run.until(|run| run.done(p));
    run.steps(10);
    assert!(run.sched.shared_prefix_of(c).is_some(), "C's claim stayed for a sequence below it");
    assert_eq!(run.sched.retained_tail_pages(), 1, "and so did the checkpoint's tail page");
    assert!(!run.has(|e| matches!(e, SchedEvent::Restored { request, .. } if *request == m)), "M waits behind C");
    run.to_idle_within(3_000);
    assert!(
        run.has(|e| matches!(
            e,
            SchedEvent::StateReused { request, source: ReuseSource::Device, tokens: 66, .. } if *request == c
        )),
        "C resumed from P's checkpoint"
    );
    for (r, max) in [(h, 604), (m, 40), (p, 300), (c, 356)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max), "{r} generated all of it, unbroken");
    }
    run.assert_no_work_lost();
}

#[test]
fn a_need_that_fits_takes_no_claim_and_is_not_overtaken() {
    // A, an Interactive turn, decodes beside its checkpoint, and R, an Agent
    // continuing its conversation, claimed it and waits: its 45 pages past
    // the four do not fit beside A's 25. I, Interactive, needs 30 of the 39
    // free: it enters at once, ahead of R, and R keeps its claim. R enters
    // once A and I are done, resuming from A's checkpoint.
    let compute = Arc::new(MockCompute::new());
    let mut run = Run::new(ConcreteScheduler::with_config(reuse_pool(), compute.clone()));
    let a = run.submit(agent_turn(), RequestClass::Interactive);
    run.steps(4);
    let r = run.submit(next_turn(), RequestClass::Agent);
    run.step();
    let i = run.submit(live(500, 476), RequestClass::Interactive); // 30 pages
    run.step();
    assert_eq!(run.state(i), Some(RequestState::Running), "I entered at once");
    assert_eq!(run.state(r), Some(RequestState::Admitted), "R still waits");
    assert!(run.sched.shared_prefix_of(r).is_some(), "with its claim");
    assert_eq!(run.sched.retained_tail_pages(), 1, "and the checkpoint's tail page");
    run.to_idle_within(3_000);
    let entered = |x: RequestId| run.first(|e| matches!(e, SchedEvent::PrefillChunk { request, .. } if *request == x));
    assert!(entered(i) < entered(r), "R did not enter before I");
    assert!(
        run.has(|e| matches!(
            e,
            SchedEvent::StateReused { request, source: ReuseSource::Device, tokens: 66, .. } if *request == r
        )),
        "R resumed from A's checkpoint"
    );
    assert!(!run.moved_any(), "nothing moved");
    for (r, max) in [(a, 300), (i, 476), (r, 700)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max), "{r} generated all of it, unbroken");
    }
    run.assert_no_work_lost();
}

#[test]
fn a_waiting_claim_on_a_retained_prefix_yields_too() {
    // A, an Interactive turn, published its two-page system block as a
    // retained prefix, and the two pages above it, to its opener's floor, as a
    // prefix chained over the block, which its checkpoint stands on. R, an
    // Agent opening with the same system block and nothing more of A's,
    // claimed the block and waits. I, Interactive and after A, needs 63 of
    // the 64 pages and cannot move A. Once A is done the checkpoint and the
    // link above the block go for I, which is then one page short: the
    // block's two pages, which R's claim keeps beside its retention. R's
    // claim goes, the retention with it, and I enters.
    let compute = Arc::new(MockCompute::new());
    let mut run = Run::new(ConcreteScheduler::with_config(reuse_pool(), compute.clone()));
    let mut turn = agent_turn();
    turn.system_block_tokens = Some(2 * PAGE);
    let a = run.submit(turn, RequestClass::Interactive);
    run.steps(4);
    // 782 tokens: 49 pages, 47 past the block.
    let r = run.submit(input(tokens(1, 32).into_iter().chain(800..850).collect(), Some(700)), RequestClass::Agent);
    run.step();
    assert_eq!(run.state(r), Some(RequestState::Admitted), "R waits for room");
    assert_eq!(run.sched.shared_prefix_of(r).map(|(_, tokens)| tokens), Some(32), "R stands on A's system block");

    let i = run.submit(live(500, 1000), RequestClass::Interactive); // 63 pages
    run.until(|run| run.done(a));
    assert_eq!(run.state(i), Some(RequestState::Admitted), "I waited for A");
    run.step();
    assert_eq!(run.state(i), Some(RequestState::Running), "I took its pages in the next advance");
    assert!(run.sched.shared_prefix_of(r).is_none(), "R's claim on the block went for them");
    assert_eq!(run.sched.prefix_pinned_pages(), 0, "and so did the block");
    run.to_idle_within(3_000);
    assert!(
        !run.has(|e| matches!(e, SchedEvent::PrefixReused { request, .. } if *request == r)),
        "R prefilled from its first token and reports no reuse of the block it let go of"
    );
    for (r, max) in [(a, 300), (i, 1000), (r, 700)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max), "{r} generated all of it, unbroken");
    }
    run.assert_no_work_lost();
}

/// [`agent_turn`], opening with a two-page system block it publishes as a
/// retained prefix; the two pages above it, to its opener's floor, become a
/// prefix chained over the block, which its checkpoint stands on.
fn agent_turn_with_block() -> RequestInput {
    let mut turn = agent_turn();
    turn.system_block_tokens = Some(2 * PAGE);
    turn
}

/// An Agent's prompt opening with [`agent_turn_with_block`]'s block and
/// nothing more of it, then 50 tokens of its own from `own`: 782 tokens, 49
/// pages, 47 past the block.
fn block_then(own: u32) -> RequestInput {
    input(tokens(1, 32).into_iter().chain(own..own + 50).collect(), Some(700))
}

#[test]
fn a_waiting_claim_whose_going_alone_frees_nothing_stays() {
    // A, an Interactive turn, left its block, the link over it and its
    // checkpoint. K, an Agent continuing A's conversation, claimed the
    // checkpoint; J, an Agent after K, claimed the block. Both wait. I,
    // Interactive, needs 60 of the 64 pages and cannot move A. Once A is done
    // I is one page short. K's claim, let go, gives back the checkpoint's tail
    // page and the link under it; J's gives back nothing while K's checkpoint
    // chains over the block. J ranks lowest, but only K's claim goes, and I
    // enters. J resumes from the block once I is done.
    let compute = Arc::new(MockCompute::new());
    let mut run = Run::new(ConcreteScheduler::with_config(reuse_pool(), compute.clone()));
    let a = run.submit(agent_turn_with_block(), RequestClass::Interactive);
    run.steps(4);
    let k = run.submit(next_turn(), RequestClass::Agent);
    run.step();
    let j = run.submit(block_then(800), RequestClass::Agent);
    run.step();
    let (k_link, j_block) = (run.sched.shared_prefix_of(k), run.sched.shared_prefix_of(j));
    assert!(k_link.is_some(), "K stands on the link under A's checkpoint");
    assert_eq!(j_block.map(|(_, tokens)| tokens), Some(32), "J stands on A's block");
    assert_ne!(k_link.map(|(link, _)| link), j_block.map(|(block, _)| block), "two links, one over the other");

    let i = run.submit(live(500, 956), RequestClass::Interactive); // 60 pages
    run.until(|run| run.done(a));
    assert_eq!(run.state(i), Some(RequestState::Admitted), "I waited for A");
    run.step();
    assert_eq!(run.state(i), Some(RequestState::Running), "I took its pages in the next advance");
    assert!(run.sched.shared_prefix_of(k).is_none(), "K's claim went for them");
    assert_eq!(
        run.sched.shared_prefix_of(j).map(|(_, tokens)| tokens),
        Some(32),
        "J's claim, which would have freed nothing, stayed"
    );
    run.to_idle_within(3_000);
    assert!(
        run.has(|e| matches!(e, SchedEvent::PrefixReused { request, tokens: 32, .. } if *request == j)),
        "J resumed from the block it kept"
    );
    for (r, max) in [(a, 300), (k, 700), (j, 700), (i, 956)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max), "{r} generated all of it, unbroken");
    }
    run.assert_no_work_lost();
}

#[test]
fn two_waiting_claims_that_free_a_block_only_together_both_go() {
    // J1 and J2, Agents opening with A's block and nothing more of it, each
    // claimed the block and wait. I, Interactive, needs 63 of the 64 pages and
    // cannot move A. Once A is done the checkpoint and the link over the block
    // go for I, which is then the block's two pages short. Neither claim alone
    // gives the block back, since the other still stands on it; together they
    // do, so both go, J2's first, and I enters.
    let compute = Arc::new(MockCompute::new());
    let mut run = Run::new(ConcreteScheduler::with_config(reuse_pool(), compute.clone()));
    let a = run.submit(agent_turn_with_block(), RequestClass::Interactive);
    run.steps(4);
    let j1 = run.submit(block_then(800), RequestClass::Agent);
    let j2 = run.submit(block_then(900), RequestClass::Agent);
    run.step();
    for j in [j1, j2] {
        assert_eq!(run.sched.shared_prefix_of(j).map(|(_, tokens)| tokens), Some(32), "{j} stands on A's block");
    }

    let i = run.submit(live(500, 1000), RequestClass::Interactive); // 63 pages
    run.until(|run| run.done(a));
    assert_eq!(run.state(i), Some(RequestState::Admitted), "I waited for A");
    run.step();
    assert_eq!(run.state(i), Some(RequestState::Running), "I took its pages in the next advance");
    assert!(run.sched.shared_prefix_of(j1).is_none() && run.sched.shared_prefix_of(j2).is_none(), "both claims went");
    assert_eq!(run.sched.prefix_pinned_pages(), 0, "and the block with them");
    run.to_idle_within(3_000);
    for (r, max) in [(a, 300), (j1, 700), (j2, 700), (i, 1000)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max), "{r} generated all of it, unbroken");
    }
    run.assert_no_work_lost();
}

// ── GitHub #764: nothing is given up for an admission that waits anyway ─────

/// Retained state leaving the device: spilled to KV-RAM or discarded.
fn retained_state_given_up(e: &SchedEvent) -> bool {
    matches!(
        e,
        SchedEvent::RetainedState { operation: RetainedStateOperation::Spill | RetainedStateOperation::Discard, .. }
    )
}

#[test]
fn an_admission_that_waits_anyway_leaves_the_retained_state_on_the_device() {
    // H, Interactive, decodes on 38 pages to its end. P, an Interactive turn,
    // is done and left its checkpoint on the device: the four pages below its
    // opener and its tail page. E, an Agent with nothing to reuse, needs 30
    // pages: the 21 free and the checkpoint's 5 fall short, and H outranks E,
    // so no move can make the rest. E waits for H, and the checkpoint stays
    // on the device all the while: giving it up would buy E nothing. Once H
    // is done E fits in the free pages alone. Before #764 the checkpoint went
    // in E's first advance, spilled to KV-RAM when there is one and discarded
    // when there is none.
    for host in [4, 0] {
        let compute = Arc::new(MockCompute::new());
        let mut run = Run::new(ConcreteScheduler::with_config(
            SchedulerConfig { host_capacity_bytes: host, ..reuse_pool() },
            compute.clone(),
        ));
        let h = run.submit(live(600, 604), RequestClass::Interactive); // 38 pages
        let p = run.submit(agent_turn(), RequestClass::Interactive); // 24 pages and a tail page
        run.until(|run| run.done(p));
        assert_eq!(run.sched.retained_tail_pages(), 1, "KV-RAM {host}: P left its checkpoint's tail page");
        assert_eq!(run.sched.prefix_pinned_pages(), 4, "KV-RAM {host}: and the four pages below its opener");

        let e = run.submit(live(10, 476), RequestClass::Agent); // 30 pages
        let mut waited = 0;
        while !run.done(h) {
            run.step();
            assert_eq!(run.state(e), Some(RequestState::Admitted), "KV-RAM {host}: E waits for H");
            assert_eq!(run.sched.retained_tail_pages(), 1, "KV-RAM {host}: the checkpoint's tail page stays");
            assert_eq!(run.sched.prefix_pinned_pages(), 4, "KV-RAM {host}: and so do the pages below it");
            waited += 1;
        }
        assert!(waited > 100, "KV-RAM {host}: E waited {waited} advances");
        run.to_idle();
        assert!(!run.has(retained_state_given_up), "KV-RAM {host}: no retained state was spilled or discarded");
        assert_eq!(run.sched.retained_tail_pages(), 1, "KV-RAM {host}: P's checkpoint is still on the device");
        assert!(!run.moved_any(), "KV-RAM {host}: nothing moved");
        for (r, max) in [(h, 604), (p, 300), (e, 476)] {
            assert_eq!(run.tokens(r), expected(&compute, r, max), "KV-RAM {host}: {r} generated all of it, unbroken");
        }
        run.assert_no_work_lost();
    }
}

#[test]
fn an_admission_that_fits_with_the_retained_state_takes_it_in_the_advance_it_arrives() {
    // As above, but E needs 24 pages: the 21 free and the checkpoint's 5 cover
    // it. The checkpoint goes for E and E enters in the advance it arrives,
    // moving nothing.
    for host in [4, 0] {
        let compute = Arc::new(MockCompute::new());
        let mut run = Run::new(ConcreteScheduler::with_config(
            SchedulerConfig { host_capacity_bytes: host, ..reuse_pool() },
            compute.clone(),
        ));
        let h = run.submit(live(600, 604), RequestClass::Interactive); // 38 pages
        let p = run.submit(agent_turn(), RequestClass::Interactive); // 24 pages and a tail page
        run.until(|run| run.done(p));
        assert_eq!(run.sched.retained_tail_pages(), 1, "KV-RAM {host}: P left its checkpoint");

        let e = run.submit(live(10, 380), RequestClass::Agent); // 24 pages
        run.step();
        assert_eq!(run.state(e), Some(RequestState::Running), "KV-RAM {host}: E entered in the advance it arrived");
        assert!(run.has(retained_state_given_up), "KV-RAM {host}: the checkpoint went for it");
        assert_eq!(run.sched.retained_tail_pages(), 0, "KV-RAM {host}: its tail page with it");
        run.to_idle();
        assert!(!run.moved_any(), "KV-RAM {host}: nothing moved");
        for (r, max) in [(h, 604), (p, 300), (e, 380)] {
            assert_eq!(run.tokens(r), expected(&compute, r, max), "KV-RAM {host}: {r} generated all of it, unbroken");
        }
        run.assert_no_work_lost();
    }
}

#[test]
fn an_admission_that_needs_the_retained_state_and_a_move_gives_up_the_retained_state_first() {
    // A, an Agent, decodes on 30 pages. P, an Interactive turn, is done and
    // left its checkpoint on the device: 5 pages. I, Interactive, needs 63:
    // the 29 free and A's 30 fall short, and so do the 29 and the
    // checkpoint's 5. The three together cover it, so the checkpoint goes
    // first, then A moves to KV-RAM, and I enters in the advance it arrives.
    let compute = Arc::new(MockCompute::new());
    let mut run = Run::new(ConcreteScheduler::with_config(reuse_pool(), compute.clone()));
    let a = run.submit(live(100, 476), RequestClass::Agent); // 30 pages
    let p = run.submit(agent_turn(), RequestClass::Interactive); // 24 pages and a tail page
    run.until(|run| run.done(p));
    assert_eq!(run.sched.retained_tail_pages(), 1, "P left its checkpoint");
    assert!(!run.moved_any(), "A and P fit together");

    let i = run.submit(live(500, 1000), RequestClass::Interactive); // 63 pages
    run.step();
    assert_eq!(run.state(i), Some(RequestState::Running), "I entered in the advance it arrived");
    let moved = run.event_index(|e| matches!(e, SchedEvent::Evicted { request, .. } if *request == a));
    let given_up = run.event_index(retained_state_given_up);
    assert!(moved.is_some(), "A moved for I");
    assert!(given_up.is_some() && given_up < moved, "the checkpoint went before A moved");
    assert_eq!(run.sched.retained_tail_pages(), 0, "its tail page with it");
    run.to_idle();
    for (r, max) in [(a, 476), (p, 300), (i, 1000)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max), "{r} generated all of it, unbroken");
    }
    run.assert_no_work_lost();
}

#[test]
fn a_need_counts_the_block_a_victim_frees_once_the_retained_link_beside_it_goes() {
    // P, an Interactive turn, is done and left its two-page system block as a
    // retained prefix, the two-page link over it that its checkpoint stands
    // on, and the checkpoint's tail page. V, an Agent opening with the block,
    // claimed it and decodes on 47 pages of its own; 12 are free. I,
    // Interactive, needs 63. The link and the tail page are retained state
    // alone: 3 pages. Moving V frees its 47, and the block once the link
    // over it has gone, since nothing but the block's retention holds it
    // then: 12 + 3 + 47 + 2 = 64 cover I. Counted with the link still
    // standing over the block, the block stays with it and 62 fall short.
    // The retained state goes first, V moves, and I enters in the advance it
    // arrives.
    let compute = Arc::new(MockCompute::new());
    let mut run = Run::new(ConcreteScheduler::with_config(reuse_pool(), compute.clone()));
    let p = run.submit(agent_turn_with_block(), RequestClass::Interactive);
    run.until(|run| run.done(p));
    assert_eq!(run.sched.prefix_pinned_pages(), 4, "P left its block and the link over it");
    assert_eq!(run.sched.retained_tail_pages(), 1, "and its checkpoint's tail page");
    let v = run.submit(block_then(800), RequestClass::Agent);
    run.steps(2);
    assert_eq!(run.sched.shared_prefix_of(v).map(|(_, tokens)| tokens), Some(32), "V stands on P's block");
    assert_eq!(run.state(v), Some(RequestState::Running), "V decodes");

    let i = run.submit(live(500, 1000), RequestClass::Interactive); // 63 pages
    run.step();
    assert!(run.evicted(v), "V moved for I");
    assert_eq!(run.state(i), Some(RequestState::Running), "I entered in the advance it arrived");
    let moved = run.event_index(|e| matches!(e, SchedEvent::Evicted { request, .. } if *request == v));
    let given_up = run.event_index(retained_state_given_up);
    assert!(given_up.is_some() && given_up < moved, "the retained state went before V moved");
    assert_eq!(run.sched.prefix_pinned_pages(), 0, "the block went too");
    run.to_idle_within(3_000);
    for (r, max) in [(p, 300), (v, 700), (i, 1000)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max), "{r} generated all of it, unbroken");
    }
    run.assert_no_work_lost();
}

#[test]
fn an_admission_that_retained_state_and_every_move_together_cannot_cover_gives_up_nothing() {
    // P, an Interactive turn, is done and left its checkpoint on the device:
    // 5 pages. J, Interactive, decodes on 20 pages and A, an Agent, on 30; 9
    // are free. I, Interactive and after J, needs 45: the 9 free, the
    // checkpoint's 5 and A's 30, all of them, fall short, and J outranks I.
    // While J decodes nothing is given up and nothing moves. Once J is done
    // the 29 free and the checkpoint fall short alone, so the checkpoint goes
    // first, A moves, and I enters in the next advance.
    let compute = Arc::new(MockCompute::new());
    let mut run = Run::new(ConcreteScheduler::with_config(reuse_pool(), compute.clone()));
    let p = run.submit(agent_turn(), RequestClass::Interactive); // 24 pages and a tail page
    run.until(|run| run.done(p));
    assert_eq!(run.sched.retained_tail_pages(), 1, "P left its checkpoint");
    let j = run.submit(live(600, 316), RequestClass::Interactive); // 20 pages
    let a = run.submit(live(100, 476), RequestClass::Agent); // 30 pages
    run.steps(2);
    assert_eq!(run.state(a), Some(RequestState::Running), "A decodes beside J");

    let i = run.submit(live(500, 716), RequestClass::Interactive); // 45 pages
    while !run.done(j) {
        run.step();
        assert_eq!(run.state(i), Some(RequestState::Admitted), "I waits for J");
        assert_eq!(run.sched.retained_tail_pages(), 1, "the checkpoint's tail page stays");
        assert_eq!(run.sched.prefix_pinned_pages(), 4, "and so do the pages below it");
    }
    assert!(!run.has(retained_state_given_up), "no retained state was spilled or discarded while I waited");
    assert!(!run.moved_any(), "and nothing moved");
    run.step();
    assert_eq!(run.state(i), Some(RequestState::Running), "I entered in the advance after J's end");
    assert!(run.evicted(a), "A moved for it");
    let moved = run.event_index(|e| matches!(e, SchedEvent::Evicted { request, .. } if *request == a));
    let given_up = run.event_index(retained_state_given_up);
    assert!(given_up.is_some() && given_up < moved, "the checkpoint went before A moved");
    run.to_idle();
    for (r, max) in [(p, 300), (j, 316), (a, 476), (i, 716)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max), "{r} generated all of it, unbroken");
    }
    run.assert_no_work_lost();
}

// ── GitHub #765: a move counts only where it can happen ────────────────────

#[test]
fn a_move_with_no_tier_below_to_take_its_victim_counts_for_no_admission() {
    // As in the advance-it-arrives case above, on a load with neither KV-RAM
    // nor a disk: A, an Agent, decodes on 30 pages, P left its checkpoint on
    // the device, 5 pages, and I, Interactive, needs 63, which the 29 free,
    // the checkpoint and A's 30 would cover. A has nowhere to go, so I waits
    // for A and the checkpoint stays on the device all the while. Once A is
    // done the 59 free and the checkpoint cover I: the checkpoint goes for
    // it and I enters. Before #765 the checkpoint went in I's first advance,
    // for a move that could not happen.
    let compute = Arc::new(MockCompute::new());
    let mut run = Run::new(ConcreteScheduler::with_config(
        SchedulerConfig { host_capacity_bytes: 0, ..reuse_pool() },
        compute.clone(),
    ));
    let a = run.submit(live(100, 476), RequestClass::Agent); // 30 pages
    let p = run.submit(agent_turn(), RequestClass::Interactive); // 24 pages and a tail page
    run.until(|run| run.done(p));
    assert_eq!(run.sched.retained_tail_pages(), 1, "P left its checkpoint");

    let i = run.submit(live(500, 1000), RequestClass::Interactive); // 63 pages
    while !run.done(a) {
        run.step();
        assert_eq!(run.state(i), Some(RequestState::Admitted), "I waits for A");
        assert_eq!(run.sched.retained_tail_pages(), 1, "the checkpoint's tail page stays");
        assert_eq!(run.sched.prefix_pinned_pages(), 4, "and so do the pages below it");
    }
    assert!(!run.has(retained_state_given_up), "no retained state was discarded while I waited");
    run.until(|run| run.state(i) == Some(RequestState::Running));
    assert!(run.has(retained_state_given_up), "the checkpoint went for I once A was done");
    assert!(!run.moved_any(), "nothing moved");
    run.to_idle();
    for (r, max) in [(a, 476), (p, 300), (i, 1000)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max), "{r} generated all of it, unbroken");
    }
    run.assert_no_work_lost();
}

#[test]
fn a_need_counts_the_block_two_victims_free_only_together() {
    // P, an Interactive turn, is done and left its two-page system block as a
    // retained prefix, the two-page link over it that its checkpoint stands
    // on, and the checkpoint's tail page. V and W, Agents opening with the
    // block, claimed it and decode on 20 pages of their own each; 19 are
    // free. I, Interactive, needs 63. The link and the tail page are retained
    // state alone: 3 pages. Moving V and W frees their 40, and the block once
    // both have gone and its retention with them: 19 + 3 + 40 + 2 = 64 cover
    // I. Counted a victim at a time, each sees the other's reference on the
    // block and 62 fall short. The retained state goes first, V and W move,
    // and I enters in the advance it arrives. Before #765 the retained state
    // went and nothing moved: I waited for V and W to end.
    let compute = Arc::new(MockCompute::new());
    let mut run = Run::new(ConcreteScheduler::with_config(reuse_pool(), compute.clone()));
    let p = run.submit(agent_turn_with_block(), RequestClass::Interactive);
    run.until(|run| run.done(p));
    assert_eq!(run.sched.prefix_pinned_pages(), 4, "P left its block and the link over it");
    let on_the_block = |own: u32| input(tokens(1, 32).into_iter().chain(own..own + 50).collect(), Some(270)); // 22 pages
    let v = run.submit(on_the_block(800), RequestClass::Agent);
    let w = run.submit(on_the_block(900), RequestClass::Agent);
    run.steps(3);
    for r in [v, w] {
        assert_eq!(run.sched.shared_prefix_of(r).map(|(_, tokens)| tokens), Some(32), "{r} stands on P's block");
        assert_eq!(run.state(r), Some(RequestState::Running), "{r} decodes");
    }

    let i = run.submit(live(500, 1000), RequestClass::Interactive); // 63 pages
    run.step();
    assert_eq!(run.state(i), Some(RequestState::Running), "I entered in the advance it arrived");
    assert!(run.evicted(v) && run.evicted(w), "V and W moved for it");
    let moved = run.event_index(|e| matches!(e, SchedEvent::Evicted { .. }));
    let given_up = run.event_index(retained_state_given_up);
    assert!(given_up.is_some() && given_up < moved, "the retained state went before anything moved");
    assert_eq!(run.sched.prefix_pinned_pages(), 0, "the block went too");
    run.to_idle_within(3_000);
    for (r, max) in [(p, 300), (v, 270), (w, 270), (i, 1000)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max), "{r} generated all of it, unbroken");
    }
    run.assert_no_work_lost();
}

// ── GitHub #765: a write for retained state holds back no live move ─────────

/// An Agent turn's checkpoint left in KV-RAM: X's turn ends, and W's need
/// takes the checkpoint's pages, which sends it there. Returns X.
fn agent_checkpoint_in_kv_ram(run: &mut Run) -> RequestId {
    let x = run.submit(agent_turn(), RequestClass::Agent);
    run.until(|run| run.done(x));
    let w = run.submit(live(9000, 1000), RequestClass::Interactive); // 63 pages
    run.until(|run| run.done(w));
    assert_eq!(run.sched.host().retained_count(), 1, "X's checkpoint is in KV-RAM");
    assert_eq!(run.sched.kv_used_pages(), 0, "and nothing is on the device");
    x
}

/// An Interactive turn of 70 prompt tokens from `start`, opener at 66, and
/// `max` tokens to generate.
fn turn_from(start: u32, max: u32) -> RequestInput {
    let mut turn = input(tokens(start, 70), Some(max));
    turn.opener_tokens = Some(66);
    turn
}

#[test]
fn a_write_for_retained_state_gives_way_to_a_live_move_that_needs_the_disk() {
    // KV-RAM holds 100 bytes: X's checkpoint, an Agent's, takes 67 of them,
    // and a live blob of A's length is larger than all of it. A, an Agent,
    // decodes on 30 pages, P left its checkpoint on the device, 5 pages, and
    // I, Interactive, needs 63: P's checkpoint and A's move cover it. P's
    // checkpoint goes first, and KV-RAM starts sending X's blob to the disk
    // to take it, too late for it. A can only go to the disk: the write for
    // retained state gives way, A's file starts in the advance I arrives, and
    // I enters once it commits. X's blob stays in KV-RAM. Before #765 A waited
    // for X's file, and I entered a write later; before #828 X's blob went
    // with the write. The disk writes from KV-RAM at a byte a second, every
    // window of X's write handed over at once, so it would land 67 s on: a
    // live move does not wait behind those windows, which the withdrawal
    // drops. That they never reach the writer's queue is the runtime's
    // (`kv_disk_transfers.rs`, a withdrawn spill's queued windows).
    let compute = Arc::new(
        MockCompute::with_sections(MockSections { image_bytes: 1, bytes_per_token: 1 })
            .with_virtual_time(Duration::from_millis(250), Duration::from_millis(3))
            .with_disk(FakeDisk::with_room(1 << 30))
            .with_disk_speed(1),
    );
    let mut run = Run::new(ConcreteScheduler::with_config(
        SchedulerConfig { host_capacity_bytes: 100, kv_disk_capacity_bytes: 1 << 20, ..reuse_pool() },
        compute.clone(),
    ));
    let x = agent_checkpoint_in_kv_ram(&mut run);
    let a = run.submit(live(2000, 476), RequestClass::Agent); // 30 pages
    let p = run.submit(turn_from(3000, 100), RequestClass::Interactive); // 11 pages and a tail page
    run.until(|run| run.done(p));
    run.until(|run| run.tokens(a).len() >= 100);
    assert_eq!(run.sched.retained_tail_pages(), 1, "P left its checkpoint");

    let i = run.submit(live(500, 1000), RequestClass::Interactive); // 63 pages
    run.step();
    assert_eq!(
        compute.disk_spills(),
        vec![(DiskBlob::Checkpoint(x), DiskSource::KvRam), (DiskBlob::Live(a), DiskSource::Device)],
        "X's write started for P's checkpoint, and A's in the advance I arrived"
    );
    assert_eq!(compute.disk_withdrawals(), vec![DiskBlob::Checkpoint(x)], "X's write gave way to A's");
    assert!(compute.disk_discards().is_empty(), "nothing was deleted for it");
    assert_eq!(run.sched.host().retained_count(), 1, "and X's blob stays in KV-RAM");
    run.step();
    assert_eq!(run.state(i), Some(RequestState::Running), "I entered once A's file committed");
    assert!(!compute.disk_files().contains_key(&DiskBlob::Checkpoint(x)), "long before X's write would have landed");
    run.to_idle();
    let x_held = run.sched.checkpoint_pool().entries().iter().any(|e| e.publisher == x);
    assert!(x_held, "X's checkpoint is still held");
    for (r, max) in [(a, 476), (p, 100), (i, 1000)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max), "{r} generated all of it, unbroken");
    }
    run.assert_no_work_lost();
}

#[test]
fn a_move_into_kv_ram_waits_for_a_write_for_retained_state_and_counts_for_no_admission_meanwhile() {
    // KV-RAM holds two blobs, X's and Y's checkpoints, both an Agent's and X
    // the older, and the disk takes 200 advances to write a file. A, an
    // Agent, decodes on 30 pages beside L, an Interactive turn opening with a
    // two-page system block it published. I, Interactive, needs 38: L's
    // checkpoint goes for it, and KV-RAM starts sending X's blob to the disk
    // to take it, too late for it. A's move into KV-RAM could only demote Y,
    // a write that would wait behind X's, whose commit gives the room back:
    // A waits for it. L ends meanwhile, its link with it, and its block is
    // retained state, 2 pages: the 32 free and the block fall short of I's
    // need, so the block stays on the device while X's file is written, and
    // Y stays in KV-RAM. Once the file has committed the block goes first,
    // then A moves, and I enters.
    let slow = FakeDisk { room_bytes: 1 << 30, window_bytes: u64::MAX, advances_per_window: 200 };
    let compute = Arc::new(MockCompute::new().with_disk(slow));
    let mut run = Run::new(ConcreteScheduler::with_config(
        SchedulerConfig { host_capacity_bytes: 2, kv_disk_capacity_bytes: 1 << 20, ..reuse_pool() },
        compute.clone(),
    ));
    let x = agent_checkpoint_in_kv_ram(&mut run);
    let y = run.submit(turn_from(7000, 300), RequestClass::Agent);
    run.until(|run| run.done(y));
    let w = run.submit(live(9100, 1000), RequestClass::Interactive); // 63 pages
    run.until(|run| run.done(w));
    assert_eq!(run.sched.host().retained_count(), 2, "X's and Y's checkpoints are in KV-RAM");
    let a = run.submit(live(100, 476), RequestClass::Agent); // 30 pages
    let l = run.submit(RequestInput { system_block_tokens: Some(2 * PAGE), ..turn_from(5000, 30) }, RequestClass::Interactive);
    run.until(|run| run.state(l) == Some(RequestState::Running));
    assert_eq!(run.sched.retained_tail_pages(), 1, "L captured its checkpoint");

    let i = run.submit(live(500, 600), RequestClass::Interactive); // 38 pages
    run.step();
    assert_eq!(compute.disk_spills(), vec![(DiskBlob::Checkpoint(x), DiskSource::KvRam)], "X's write started");
    assert!(!run.moved_any(), "and nothing moved");
    run.until(|run| run.done(l));
    let ended = run.advances;
    while !compute.disk_files().contains_key(&DiskBlob::Checkpoint(x)) {
        assert_eq!(run.state(i), Some(RequestState::Admitted), "I waits for the room");
        assert_eq!(run.sched.prefix_pinned_pages(), 2, "L's block stays on the device");
        assert_eq!(run.sched.host().retained_count(), 2, "and Y in KV-RAM, beside X on its way out");
        run.step();
    }
    let committed = run.advances - 1;
    let block_given_up = |e: &SchedEvent| {
        matches!(
            e,
            SchedEvent::RetainedState {
                operation: RetainedStateOperation::Spill | RetainedStateOperation::Discard,
                kind: RetainedKind::Prefix,
                ..
            }
        )
    };
    assert!(
        !run.events.iter().any(|(at, e)| (ended..committed).contains(at) && retained_state_given_up(e)),
        "no retained state went while X's file was written"
    );
    run.until(|run| run.state(i) == Some(RequestState::Running));
    let moved = run.event_index(|e| matches!(e, SchedEvent::Evicted { request, .. } if *request == a));
    let given_up = run.events.iter().position(|(at, e)| *at >= ended && block_given_up(e));
    assert!(moved.is_some() && given_up.is_some() && given_up < moved, "the block went before A moved");
    run.to_idle();
    for (r, max) in [(a, 476), (l, 30), (i, 600)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max), "{r} generated all of it, unbroken");
    }
    run.assert_no_work_lost();
}

#[test]
fn a_move_the_disk_cannot_take_counts_for_no_admission_and_nothing_gives_way_to_it() {
    // As in the case above where the write for retained state gives way,
    // with a disk whose ceiling holds X's file and never a live blob of A's
    // length. A can go nowhere: while it decodes I waits, P's checkpoint
    // stays on the device and X's in KV-RAM, and nothing is written. Before
    // #765's second pass P's checkpoint went, X's write started for it and
    // then gave way to a write of A's the disk refused, so both were lost.
    let sections = MockSections { image_bytes: 1, bytes_per_token: 64 };
    let compute = Arc::new(MockCompute::with_sections(sections).with_disk(FakeDisk::with_room(1 << 30)));
    let mut run = Run::new(ConcreteScheduler::with_config(
        SchedulerConfig {
            host_capacity_bytes: 6000,
            kv_disk_capacity_bytes: disk_file_bytes(sections.blob_bytes(66)),
            ..reuse_pool()
        },
        compute.clone(),
    ));
    agent_checkpoint_in_kv_ram(&mut run);
    let a = run.submit(live(2000, 476), RequestClass::Agent); // 30 pages
    let p = run.submit(turn_from(3000, 100), RequestClass::Interactive); // 11 pages and a tail page
    run.until(|run| run.done(p));
    run.until(|run| run.tokens(a).len() >= 200);
    assert!(disk_file_bytes(sections.blob_bytes(204)) > disk_file_bytes(sections.blob_bytes(66)), "A's file is X's and more");
    assert_eq!(run.sched.retained_tail_pages(), 1, "P left its checkpoint");

    let i = run.submit(live(500, 1000), RequestClass::Interactive); // 63 pages
    let arrived = run.advances;
    while !run.done(a) {
        run.step();
        assert_eq!(run.state(i), Some(RequestState::Admitted), "I waits for A");
        assert_eq!(run.sched.retained_tail_pages(), 1, "P's checkpoint stays on the device");
        assert_eq!(run.sched.host().retained_count(), 1, "and X's in KV-RAM");
    }
    assert!(compute.disk_spills().is_empty(), "nothing was written");
    assert!(
        !run.events.iter().any(|(at, e)| *at >= arrived && retained_state_given_up(e)),
        "nor given up while I waited"
    );
    run.to_idle();
    for (r, max) in [(a, 476), (p, 100), (i, 1000)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max), "{r} generated all of it, unbroken");
    }
    run.assert_no_work_lost();
}

#[test]
fn a_live_move_the_volume_turns_away_is_told_once_and_counts_for_no_admission() {
    // As in the case above where the write for retained state gives way, on a
    // volume with room for X's file and never for A's. A can only go to the
    // disk, and the admission's count asks the volume: I waits for A, the
    // refusal is told once, and nothing goes for a move the volume turns
    // away: P's checkpoint stays on the device and X's in KV-RAM, and nothing
    // is written. Before #766 the count read the disk's ledger alone: P's
    // checkpoint went in I's first advance, KV-RAM started sending X's blob to
    // the disk to take it, and only then was A's write turned away.
    let sections = MockSections { image_bytes: 1, bytes_per_token: 64 };
    let x_file = disk_file_bytes(sections.blob_bytes(66));
    let volume = FakeDisk { room_bytes: x_file + 4096, window_bytes: u64::MAX, advances_per_window: 1 };
    let compute = Arc::new(MockCompute::with_sections(sections).with_disk(volume));
    let mut run = Run::new(ConcreteScheduler::with_config(
        SchedulerConfig { host_capacity_bytes: 6000, kv_disk_capacity_bytes: 1 << 20, ..reuse_pool() },
        compute.clone(),
    ));
    agent_checkpoint_in_kv_ram(&mut run);
    let a = run.submit(live(2000, 476), RequestClass::Agent); // 30 pages
    let p = run.submit(turn_from(3000, 100), RequestClass::Interactive); // 11 pages and a tail page
    run.until(|run| run.done(p));
    run.until(|run| run.tokens(a).len() >= 200);
    assert!(disk_file_bytes(sections.blob_bytes(204)) > x_file + 4096, "A's file never fits the volume");
    assert_eq!(run.sched.retained_tail_pages(), 1, "P left its checkpoint");

    let i = run.submit(live(500, 1000), RequestClass::Interactive); // 63 pages
    let arrived = run.advances;
    while !run.done(a) {
        run.step();
        assert_eq!(run.state(i), Some(RequestState::Admitted), "I waits for A");
        assert_eq!(run.sched.retained_tail_pages(), 1, "P's checkpoint stays on the device");
        assert_eq!(run.sched.host().retained_count(), 1, "and X's in KV-RAM");
    }
    assert!(compute.disk_spills().is_empty(), "nothing was written");
    assert!(
        !run.events.iter().any(|(at, e)| *at >= arrived && retained_state_given_up(e)),
        "nor given up while I waited"
    );
    let refused = run
        .events
        .iter()
        .filter(|(at, e)| *at >= arrived && matches!(e, SchedEvent::DiskFailure { op: DiskOp::Write }))
        .count();
    assert_eq!(refused, 1, "the volume's refusal was told once");
    run.to_idle();
    for (r, max) in [(a, 476), (p, 100), (i, 1000)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max), "{r} generated all of it, unbroken");
    }
    run.assert_no_work_lost();
}

#[test]
fn a_move_whose_kv_ram_room_only_a_refused_demotion_would_make_counts_for_no_admission() {
    // KV-RAM holds one blob and the disk's ledger takes no live file. J,
    // Interactive, moved M, an Agent of 10 pages, into KV-RAM, and decodes
    // on 38 beside A, an Agent on 20; P, an Interactive turn, left its
    // checkpoint on the device, 5 pages. I, Interactive, needs 19: the free
    // page and the checkpoint fall short, and A's move into KV-RAM needs M's
    // snapshot sent to the disk, which takes neither it nor A. While A
    // decodes I waits and the checkpoint stays on the device; once A is done
    // I fits.
    let compute = Arc::new(MockCompute::new().with_disk(FakeDisk::with_room(1 << 30)));
    let mut run = Run::new(ConcreteScheduler::with_config(
        SchedulerConfig { host_capacity_bytes: 1, kv_disk_capacity_bytes: 1, ..reuse_pool() },
        compute.clone(),
    ));
    let a = run.submit(live(100, 316), RequestClass::Agent); // 20 pages
    let m = run.submit(live(200, 156), RequestClass::Agent); // 10 pages
    run.steps(2);
    let j = run.submit(live(300, 600), RequestClass::Interactive); // 38 pages
    run.until(|run| run.evicted(m));
    let p = run.submit(turn_from(3000, 4), RequestClass::Interactive); // 5 pages and a tail page
    run.until(|run| run.done(p));
    assert_eq!(run.sched.retained_tail_pages(), 1, "P left its checkpoint");

    let i = run.submit(live(500, 300), RequestClass::Interactive); // 19 pages
    let arrived = run.advances;
    while !run.done(a) {
        run.step();
        assert_eq!(run.state(i), Some(RequestState::Admitted), "I waits for A");
        assert_eq!(run.sched.retained_tail_pages(), 1, "the checkpoint stays on the device");
        assert_eq!(run.sched.prefix_pinned_pages(), 4, "and so do the pages below it");
    }
    assert!(!run.events.iter().any(|(at, e)| *at >= arrived && retained_state_given_up(e)), "nothing was given up");
    assert!(compute.disk_spills().is_empty(), "and nothing was written");
    run.to_idle();
    for (r, max) in [(a, 316), (m, 156), (j, 600), (p, 4), (i, 300)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max), "{r} generated all of it, unbroken");
    }
    run.assert_no_work_lost();
}

// ── GitHub #766: a write holds back a move into KV-RAM only for its room ────

/// The advances the disk of [`kv_ram_writing_beside_a_live_snapshot`] takes
/// to write a file, whatever its size.
const WRITE: u32 = 16;

/// The sections of [`mock_writing_beside_a_live_snapshot`]: a byte a token,
/// and the image's.
const SECTIONS: MockSections = MockSections { image_bytes: 1, bytes_per_token: 1 };

/// KV-RAM, 230 bytes, holds X's checkpoint, an Agent's, 67 of them, and M's
/// live snapshot, 125: H, Interactive, moved M, an Agent, there. A, an Agent
/// older than M that decoded alone for `lead` advances before M came, decodes
/// on 22 pages beside H on 36, and P, an Interactive turn, left its
/// checkpoint on the device, 5 pages: its prefix and its checkpoint fill the
/// load's two retained slots, so KV-RAM keeps room standing for the
/// checkpoint, and it is writing X's blob to a disk that takes [`WRITE`]
/// advances a file. Returns the run once P is done, X's write still under
/// way, and X, A, M, H and P.
fn kv_ram_writing_beside_a_live_snapshot(compute: &Arc<MockCompute>, lead: usize) -> (Run, [RequestId; 5]) {
    let mut run = Run::new(ConcreteScheduler::with_config(
        SchedulerConfig { host_capacity_bytes: 230, kv_disk_capacity_bytes: 1 << 20, retained_slots: 2, ..reuse_pool() },
        compute.clone(),
    ));
    let x = agent_checkpoint_in_kv_ram(&mut run);
    let a = run.submit(live(2000, 348), RequestClass::Agent); // 22 pages
    run.steps(lead);
    let m = run.submit(live(200, 476), RequestClass::Agent); // 30 pages
    run.until(|run| run.tokens(m).len() >= 120);
    let h = run.submit(live(500, 572), RequestClass::Interactive); // 36 pages
    run.until(|run| run.evicted(m));
    assert_eq!(run.sched.host().used_bytes(), compute.host_arena_used(), "X and M are in KV-RAM");
    let p = run.submit(turn_from(3000, 4), RequestClass::Interactive); // 5 pages and a tail page
    run.until(|run| run.done(p));
    assert_eq!(run.sched.retained_tail_pages(), 1, "P left its checkpoint");
    assert_eq!(compute.disk_spills(), vec![(DiskBlob::Checkpoint(x), DiskSource::KvRam)], "KV-RAM is writing X's blob");
    assert!(!compute.disk_files().contains_key(&DiskBlob::Checkpoint(x)), "and has not committed it");
    (run, [x, a, m, h, p])
}

/// The bytes of X's and M's blobs in KV-RAM, and of A's snapshot, as they
/// stand in [`kv_ram_writing_beside_a_live_snapshot`]'s run: the sizes the
/// room for A's move is read from.
fn x_m_and_a_bytes(run: &Run, [_, a, m, _, _]: [RequestId; 5]) -> (u64, u64, u64) {
    let live_bytes = |r: RequestId| SECTIONS.blob_bytes(4 + run.tokens(r).len() as u32);
    let m_bytes = live_bytes(m);
    (run.sched.host().used_bytes() - m_bytes, m_bytes, live_bytes(a))
}

/// The mock of [`kv_ram_writing_beside_a_live_snapshot`]: a byte a token, a
/// 230-byte arena, and its disk.
fn mock_writing_beside_a_live_snapshot() -> MockCompute {
    let disk = FakeDisk { room_bytes: 1 << 30, window_bytes: u64::MAX, advances_per_window: WRITE };
    MockCompute::with_sections(SECTIONS).with_disk(disk).with_arena(230)
}

#[test]
fn a_write_for_retained_state_gives_way_to_the_demotion_that_makes_a_move_into_kv_ram_room() {
    // I, Interactive, needs 19 pages: P's checkpoint and A's move cover it.
    // A's snapshot, about 132 bytes, does not fit KV-RAM beside X and M. X's
    // commit would not make its room (M and A are more than 230), and M's
    // demotion with X staying would: X's write gives way, M's file starts in
    // the advance I arrives, and I enters once it commits. X's blob stays in
    // KV-RAM, its span with it, and the backend reports the withdrawal only
    // once its window in flight has drained, here long after M's file: I
    // waits for that no more than for X's commit. Before #766 A waited for
    // X's file, then for M's.
    let compute = Arc::new(mock_writing_beside_a_live_snapshot().with_withdrawal_drain(3 * WRITE));
    let (mut run, ids @ [x, a, m, h, p]) = kv_ram_writing_beside_a_live_snapshot(&compute, 0);
    let (x_bytes, m_bytes, a_bytes) = x_m_and_a_bytes(&run, ids);
    assert!(m_bytes + a_bytes > 230, "X's commit would not make A's room");
    // A may decode a token more before its move is read.
    assert!(x_bytes + a_bytes + 1 <= 230, "M's demotion with X staying would");

    let i = run.submit(live(600, 300), RequestClass::Interactive); // 19 pages
    let arrived = run.advances;
    run.step();
    assert_eq!(
        compute.disk_spills(),
        vec![(DiskBlob::Checkpoint(x), DiskSource::KvRam), (DiskBlob::Live(m), DiskSource::KvRam)],
        "M's write started in the advance I arrived"
    );
    assert_eq!(compute.disk_withdrawals(), vec![DiskBlob::Checkpoint(x)], "X's write gave way to it");
    assert_eq!(run.sched.host().retained_count(), 1, "X's blob stays in KV-RAM");
    assert_eq!(run.sched.host().used_bytes(), compute.host_arena_used(), "its span with it");
    run.until(|run| run.state(i) == Some(RequestState::Running));
    assert!(run.evicted(a), "A moved into KV-RAM for I");
    assert!(compute.disk_files().contains_key(&DiskBlob::Live(m)), "once M's file committed");
    assert_eq!(compute.disk_spills().len(), 2, "and nothing else was written");
    assert!(run.advances - arrived < 2 * WRITE as usize, "I waited for one write, not two");
    assert!(run.sched.host().is_moving(), "while X's withdrawal still drains");
    assert_eq!(run.sched.host().used_bytes(), compute.host_arena_used(), "X and A are in KV-RAM");
    run.to_idle();
    for (r, max) in [(a, 348), (m, 476), (h, 572), (p, 4), (i, 300)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max), "{r} generated all of it, unbroken");
    }
    run.assert_no_work_lost();
}

#[test]
fn with_no_room_standing_the_write_for_retained_state_an_admission_starts_gives_way_to_the_demotion_that_makes_its_room() {
    // As above, on a load with four retained slots: P's prefix and its
    // checkpoint leave two free, so KV-RAM keeps no room standing and writes
    // nothing before I arrives. I's need gives P's checkpoint up, and KV-RAM
    // starts sending X's blob to the disk to take it. A's move into KV-RAM
    // then finds that write under way: its commit would not make A's room
    // and M's demotion with X staying would, so the write gives way, and I
    // waits for M's file alone. X's blob stays in KV-RAM. The hold on writes
    // for retained state tried on #766 sent X's blob down first, which alone
    // does not make the room, then M's: I waited for two files, and X left
    // KV-RAM.
    let compute = Arc::new(mock_writing_beside_a_live_snapshot().with_withdrawal_drain(3 * WRITE));
    let mut run = Run::new(ConcreteScheduler::with_config(
        SchedulerConfig { host_capacity_bytes: 230, kv_disk_capacity_bytes: 1 << 20, retained_slots: 4, ..reuse_pool() },
        compute.clone(),
    ));
    let x = agent_checkpoint_in_kv_ram(&mut run);
    let a = run.submit(live(2000, 348), RequestClass::Agent); // 22 pages
    let m = run.submit(live(200, 476), RequestClass::Agent); // 30 pages
    run.until(|run| run.tokens(m).len() >= 120);
    let h = run.submit(live(500, 572), RequestClass::Interactive); // 36 pages
    run.until(|run| run.evicted(m));
    let p = run.submit(turn_from(3000, 4), RequestClass::Interactive); // 5 pages and a tail page
    run.until(|run| run.done(p));
    assert_eq!(run.sched.retained_tail_pages(), 1, "P left its checkpoint");
    assert!(compute.disk_spills().is_empty(), "and KV-RAM writes nothing for it");

    let i = run.submit(live(600, 300), RequestClass::Interactive); // 19 pages
    let arrived = run.advances;
    run.until(|run| run.state(i) == Some(RequestState::Running));
    assert_eq!(
        compute.disk_spills(),
        vec![(DiskBlob::Checkpoint(x), DiskSource::KvRam), (DiskBlob::Live(m), DiskSource::KvRam)],
        "X's write started for P's checkpoint, and M's for A's move"
    );
    assert_eq!(compute.disk_withdrawals(), vec![DiskBlob::Checkpoint(x)], "X's write gave way to M's");
    assert!(run.evicted(a), "A moved into KV-RAM for I");
    assert!(run.advances - arrived < 2 * WRITE as usize, "I waited for one write, not two");
    assert_eq!(run.sched.host().retained_count(), 1, "one blob of retained state is in KV-RAM");
    let x_in_kv_ram = run
        .sched
        .checkpoint_pool()
        .entries()
        .iter()
        .any(|e| e.publisher == x && e.tier == ReuseSource::KvRam);
    assert!(x_in_kv_ram, "and it is X's");
    run.to_idle();
    for (r, max) in [(a, 348), (m, 476), (h, 572), (p, 4), (i, 300)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max), "{r} generated all of it, unbroken");
    }
    run.assert_no_work_lost();
}

#[test]
fn a_move_into_kv_ram_whose_room_needs_the_write_for_retained_state_and_a_demotion_waits_for_the_write() {
    // As above, with A decoding alone for 64 advances before M comes, so its
    // snapshot is about 196 bytes when I arrives: X's commit would not make
    // its room, and nor would M's demotion with X staying (X and A are more
    // than 230), so the room needs both. X's write carries on: giving way
    // would buy a demotion that does not make the room, and X would have to
    // go after it. I waits, and P's checkpoint stays on the device while X's
    // file is written.
    let compute = Arc::new(mock_writing_beside_a_live_snapshot());
    let (mut run, ids @ [x, a, m, h, p]) = kv_ram_writing_beside_a_live_snapshot(&compute, 64);
    let (x_bytes, m_bytes, a_bytes) = x_m_and_a_bytes(&run, ids);
    assert!(m_bytes + a_bytes > 230, "X's commit would not make A's room");
    assert!(x_bytes + a_bytes > 230, "nor M's demotion with X staying");
    assert!(a_bytes + 1 <= 230, "both would");

    let i = run.submit(live(600, 300), RequestClass::Interactive); // 19 pages
    run.step();
    // Up to the advance X's file commits in, where the admission may act.
    while !compute.disk_files().contains_key(&DiskBlob::Checkpoint(x)) {
        assert_eq!(run.state(i), Some(RequestState::Admitted), "I waits");
        assert_eq!(run.sched.retained_tail_pages(), 1, "P's checkpoint stays on the device");
        assert_eq!(compute.disk_spills().len(), 1, "and X's is the one write");
        run.step();
    }
    assert!(compute.disk_withdrawals().is_empty(), "X's write carried on to its commit");
    run.until(|run| run.state(i) == Some(RequestState::Running));
    run.to_idle();
    for (r, max) in [(a, 348), (m, 476), (h, 572), (p, 4), (i, 300)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max), "{r} generated all of it, unbroken");
    }
    run.assert_no_work_lost();
}

// ── GitHub #920: the counted room ───────────────────────────────────────────

#[test]
fn a_write_for_retained_state_into_the_counted_room_does_not_start_and_its_blob_is_given_up_for_the_live_move() {
    // As in the case above where the write for retained state gives way, on a
    // volume with room for A's file alone and not beside X's. A can only go
    // to the disk, and the admission's count finds the volume takes it: A's
    // file is the counted room. P's checkpoint goes for I, and KV-RAM's room
    // for it would send X's blob to the disk, a write into the counted room:
    // it does not start, and X's blob is given up instead, as one the disk
    // ranks below its lowest file is. A's file starts in the advance I
    // arrives, I enters once it commits, and no refusal is told. Before, X's
    // write started, the volume then turned A's file away beside it, and I
    // waited with P's checkpoint gone.
    let sections = MockSections { image_bytes: 1, bytes_per_token: 64 };
    let x_file = disk_file_bytes(sections.blob_bytes(66));
    let room = disk_file_bytes(sections.blob_bytes(244));
    let compute = Arc::new(MockCompute::with_sections(sections).with_disk(FakeDisk::with_room(room)));
    let mut run = Run::new(ConcreteScheduler::with_config(
        SchedulerConfig { host_capacity_bytes: 6000, kv_disk_capacity_bytes: 1 << 20, ..reuse_pool() },
        compute.clone(),
    ));
    let x = agent_checkpoint_in_kv_ram(&mut run);
    let a = run.submit(live(2000, 476), RequestClass::Agent); // 30 pages
    let p = run.submit(turn_from(3000, 100), RequestClass::Interactive); // 11 pages and a tail page
    run.until(|run| run.done(p));
    run.until(|run| run.tokens(a).len() >= 200);
    let a_file = |run: &Run, more: u32| disk_file_bytes(sections.blob_bytes(4 + run.tokens(a).len() as u32 + more));
    assert!(a_file(&run, 2) <= room, "the volume takes A's file alone");
    assert!(x_file + a_file(&run, 0) > room, "and not beside X's");
    assert_eq!(run.sched.retained_tail_pages(), 1, "P left its checkpoint");

    let i = run.submit(live(500, 1000), RequestClass::Interactive); // 63 pages
    let arrived = run.advances;
    run.step();
    assert_eq!(
        compute.disk_spills(),
        vec![(DiskBlob::Live(a), DiskSource::Device)],
        "A's write started in the advance I arrived, and none for X's blob"
    );
    let held = |run: &Run, r: RequestId| run.sched.checkpoint_pool().entries().iter().find(|e| e.publisher == r).map(|e| e.tier);
    assert_eq!(held(&run, x), None, "X's blob was given up");
    let discarded = run.events.iter().any(|(at, e)| {
        *at == arrived
            && matches!(
                e,
                SchedEvent::RetainedState {
                    operation: RetainedStateOperation::Discard,
                    source: ReuseSource::KvRam,
                    kind: RetainedKind::Checkpoint,
                }
            )
    });
    assert!(discarded, "from KV-RAM, in that advance");
    assert_eq!(held(&run, p), Some(ReuseSource::KvRam), "and P's checkpoint took its room");
    run.until(|run| run.state(i) == Some(RequestState::Running));
    assert!(compute.disk_files().contains_key(&DiskBlob::Live(a)), "I entered once A's file committed");
    assert_eq!(compute.disk_spills().len(), 1, "and nothing else was written");
    let refused = run
        .events
        .iter()
        .filter(|(at, e)| *at >= arrived && matches!(e, SchedEvent::DiskFailure { op: DiskOp::Write }))
        .count();
    assert_eq!(refused, 0, "no write refusal was told");
    run.to_idle();
    for (r, max) in [(a, 476), (p, 100), (i, 1000)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max), "{r} generated all of it, unbroken");
    }
    run.assert_no_work_lost();
}

#[test]
fn two_files_the_volume_takes_singly_and_not_together_make_no_room_and_nothing_is_given_up_for_them() {
    // KV-RAM is smaller than any live blob, so a move can only go to the
    // disk, and the volume has room for one file of B's or C's length, not
    // for both. B and C, Agents, decode on 13 pages each, and P, an
    // Interactive turn, left its checkpoint on the device, 5 pages. I,
    // Interactive, needs 63: the checkpoint and both moves cover it, and
    // nothing less does. The count holds C's file, the first to move, and
    // reads B's beside it: the volume turns the pair away, so nothing moves
    // and nothing is given up, I waits, and the refusal is told once. Before,
    // the count read each file on its own: P's checkpoint went, C moved, and
    // B's file was turned away beside C's, so I waited all the same.
    let sections = MockSections { image_bytes: 1, bytes_per_token: 64 };
    let room = disk_file_bytes(sections.blob_bytes(200));
    let compute = Arc::new(MockCompute::with_sections(sections).with_disk(FakeDisk::with_room(room)));
    let mut run = Run::new(ConcreteScheduler::with_config(
        SchedulerConfig { host_capacity_bytes: 100, kv_disk_capacity_bytes: 1 << 20, ..reuse_pool() },
        compute.clone(),
    ));
    let b = run.submit(live(2000, 200), RequestClass::Agent); // 13 pages
    let c = run.submit(live(100, 200), RequestClass::Agent); // 13 pages
    let p = run.submit(turn_from(3000, 4), RequestClass::Interactive); // 5 pages and a tail page
    run.until(|run| run.done(p));
    run.until(|run| run.tokens(c).len() >= 100);
    let file = |run: &Run, r: RequestId| disk_file_bytes(sections.blob_bytes(4 + run.tokens(r).len() as u32));
    assert!(disk_file_bytes(sections.blob_bytes(204)) <= room, "the volume takes either file alone, to its end");
    assert!(file(&run, b) + file(&run, c) > room, "and not both");
    assert_eq!(run.sched.retained_tail_pages(), 1, "P left its checkpoint");

    let i = run.submit(live(500, 1000), RequestClass::Interactive); // 63 pages
    let arrived = run.advances;
    while !run.done(b) && !run.done(c) {
        run.step();
        assert_eq!(run.state(i), Some(RequestState::Admitted), "I waits for B or C");
        assert_eq!(run.sched.retained_tail_pages(), 1, "P's checkpoint stays on the device");
    }
    assert!(!run.moved_any(), "nothing moved");
    assert!(compute.disk_spills().is_empty(), "and nothing was written");
    assert!(
        !run.events.iter().any(|(at, e)| *at >= arrived && retained_state_given_up(e)),
        "nor given up while I waited"
    );
    let refused = run
        .events
        .iter()
        .filter(|(at, e)| *at >= arrived && matches!(e, SchedEvent::DiskFailure { op: DiskOp::Write }))
        .count();
    assert_eq!(refused, 1, "the volume's refusal was told once");
    run.to_idle();
    for (r, max) in [(b, 200), (c, 200), (p, 4), (i, 1000)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max), "{r} generated all of it, unbroken");
    }
    run.assert_no_work_lost();
}

#[test]
fn two_files_the_disk_budget_takes_singly_and_not_together_make_no_room_and_nothing_is_given_up_for_them() {
    // As above, on a volume with room for anything and a disk budget with
    // room for one file of B's or C's length, not for both: the count holds
    // C's file in the budget too, so nothing moves and nothing is given up,
    // I waits, and no write is refused. Before, P's checkpoint went, C moved,
    // and the budget then had no room for B's file beside C's.
    let sections = MockSections { image_bytes: 1, bytes_per_token: 64 };
    let budget = disk_file_bytes(sections.blob_bytes(200));
    let compute = Arc::new(MockCompute::with_sections(sections).with_disk(FakeDisk::with_room(1 << 30)));
    let mut run = Run::new(ConcreteScheduler::with_config(
        SchedulerConfig { host_capacity_bytes: 100, kv_disk_capacity_bytes: budget, ..reuse_pool() },
        compute.clone(),
    ));
    let b = run.submit(live(2000, 200), RequestClass::Agent); // 13 pages
    let c = run.submit(live(100, 200), RequestClass::Agent); // 13 pages
    let p = run.submit(turn_from(3000, 4), RequestClass::Interactive); // 5 pages and a tail page
    run.until(|run| run.done(p));
    run.until(|run| run.tokens(c).len() >= 100);
    let file = |run: &Run, r: RequestId| disk_file_bytes(sections.blob_bytes(4 + run.tokens(r).len() as u32));
    assert!(disk_file_bytes(sections.blob_bytes(204)) <= budget, "the budget takes either file alone, to its end");
    assert!(file(&run, b) + file(&run, c) > budget, "and not both");
    assert_eq!(run.sched.retained_tail_pages(), 1, "P left its checkpoint");

    let i = run.submit(live(500, 1000), RequestClass::Interactive); // 63 pages
    let arrived = run.advances;
    while !run.done(b) && !run.done(c) {
        run.step();
        assert_eq!(run.state(i), Some(RequestState::Admitted), "I waits for B or C");
        assert_eq!(run.sched.retained_tail_pages(), 1, "P's checkpoint stays on the device");
    }
    assert!(!run.moved_any(), "nothing moved");
    assert!(compute.disk_spills().is_empty(), "and nothing was written");
    assert!(
        !run.events.iter().any(|(at, e)| *at >= arrived && retained_state_given_up(e)),
        "nor given up while I waited"
    );
    assert!(
        !run.events.iter().any(|(at, e)| *at >= arrived && matches!(e, SchedEvent::DiskFailure { .. })),
        "and no write was refused"
    );
    run.to_idle();
    for (r, max) in [(b, 200), (c, 200), (p, 4), (i, 1000)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max), "{r} generated all of it, unbroken");
    }
    run.assert_no_work_lost();
}

// ── GitHub #918: an admission's count and its moves part ───────────────────

/// The bytes of `publisher`'s retained checkpoint, wherever it is held.
fn checkpoint_bytes(run: &Run, publisher: RequestId) -> u64 {
    let tokens = run.sched.checkpoint_pool().entries().iter().find(|e| e.publisher == publisher).map(|e| e.tokens);
    SECTIONS.blob_bytes(tokens.expect("the checkpoint is held"))
}

/// Whether `publisher`'s retained checkpoint is held in KV-RAM.
fn checkpoint_in_kv_ram(run: &Run, publisher: RequestId) -> bool {
    run.sched.checkpoint_pool().entries().iter().any(|e| e.publisher == publisher && e.tier == ReuseSource::KvRam)
}

/// A's snapshot as it stands: its four-token prompt and what it generated.
fn live_snapshot_bytes(run: &Run, a: RequestId) -> u64 {
    SECTIONS.blob_bytes(4 + run.tokens(a).len() as u32)
}

/// KV-RAM, 230 bytes, holds two retained checkpoints, both an Agent's: X's,
/// 67 bytes and the older, and Y's, 131. A, an Agent, decodes on 30 pages
/// for `lead` tokens before P, an Interactive turn, comes and leaves its
/// checkpoint on the device, 5 pages and 67 bytes: its prefix and its
/// checkpoint fill the load's two retained slots, so KV-RAM keeps room
/// standing for the checkpoint, and it is writing X's blob, the lower ranked,
/// to a disk that takes [`WRITE`] advances a file. Returns the run once P is
/// done, X's write still under way, and X, Y, A and P.
fn kv_ram_writing_beside_retained_state(compute: &Arc<MockCompute>, lead: usize) -> (Run, [RequestId; 4]) {
    let mut run = Run::new(ConcreteScheduler::with_config(
        SchedulerConfig { host_capacity_bytes: 230, kv_disk_capacity_bytes: 1 << 20, retained_slots: 2, ..reuse_pool() },
        compute.clone(),
    ));
    let x = agent_checkpoint_in_kv_ram(&mut run);
    let mut y_turn = input(tokens(7000, 134), Some(300)); // 28 pages
    y_turn.opener_tokens = Some(130);
    let y = run.submit(y_turn, RequestClass::Agent);
    run.until(|run| run.done(y));
    let w = run.submit(live(9100, 1000), RequestClass::Interactive); // 63 pages
    run.until(|run| run.done(w));
    assert_eq!(run.sched.host().retained_count(), 2, "X's and Y's checkpoints are in KV-RAM");
    assert_eq!(run.sched.host().used_bytes(), compute.host_arena_used(), "and nothing else");
    let a = run.submit(live(2000, 476), RequestClass::Agent); // 30 pages
    run.until(|run| run.tokens(a).len() >= lead);
    let p = run.submit(turn_from(3000, 4), RequestClass::Interactive); // 5 pages and a tail page
    run.until(|run| run.done(p));
    assert_eq!(run.sched.retained_tail_pages(), 1, "P left its checkpoint");
    assert_eq!(compute.disk_spills(), vec![(DiskBlob::Checkpoint(x), DiskSource::KvRam)], "KV-RAM is writing X's blob");
    assert!(!compute.disk_files().contains_key(&DiskBlob::Checkpoint(x)), "and has not committed it");
    (run, [x, y, a, p])
}

/// The bytes of X's and Y's blobs in KV-RAM, and of A's snapshot, as they
/// stand in [`kv_ram_writing_beside_retained_state`]'s run.
fn x_y_and_a_bytes(run: &Run, [x, y, a, _]: [RequestId; 4]) -> (u64, u64, u64) {
    let (x_bytes, y_bytes, a_bytes) = (checkpoint_bytes(run, x), checkpoint_bytes(run, y), live_snapshot_bytes(run, a));
    assert_eq!(x_bytes + y_bytes, run.sched.host().used_bytes(), "X and Y are what KV-RAM holds");
    (x_bytes, y_bytes, a_bytes)
}

#[test]
fn a_write_for_retained_state_gives_way_to_a_retained_next_victim_whose_departure_makes_a_move_into_kv_ram_room() {
    // I, Interactive, needs 63 pages: P's checkpoint and A's move cover it.
    // A's snapshot, about 110 bytes, does not fit KV-RAM beside X and Y. X's
    // commit would not make its room (Y and A are more than 230), and Y's
    // departure with X staying would, with what A decodes while Y's file is
    // written: X's write gives way, Y's file starts, X's blob stays in KV-RAM,
    // and I enters once Y's file commits, one file. Before #922 the write gave
    // way only to a live next victim: A waited for X's file, then for Y's.
    let compute = Arc::new(mock_writing_beside_a_live_snapshot());
    let (mut run, ids @ [x, y, a, p]) = kv_ram_writing_beside_retained_state(&compute, 100);
    let (x_bytes, y_bytes, a_bytes) = x_y_and_a_bytes(&run, ids);
    assert!(y_bytes + a_bytes > 230, "X's commit would not make A's room: Y {y_bytes} B, A {a_bytes} B");
    assert!(x_bytes + a_bytes + u64::from(WRITE) + 2 <= 230, "Y's departure with X staying would, all the while: X {x_bytes} B");

    let i = run.submit(live(500, 1000), RequestClass::Interactive); // 63 pages
    let arrived = run.advances;
    run.until(|run| run.state(i) == Some(RequestState::Running));
    let files: Vec<DiskBlob> = compute.disk_files().into_keys().collect();
    assert!(
        files.len() <= 1,
        "I waited for one file at most, not two: {files:?} committed in the {} advances before it entered",
        run.advances - arrived
    );
    assert_eq!(compute.disk_withdrawals(), vec![DiskBlob::Checkpoint(x)], "X's write gave way");
    assert!(compute.disk_spills().contains(&(DiskBlob::Checkpoint(y), DiskSource::KvRam)), "to Y's");
    assert!(checkpoint_in_kv_ram(&run, x), "X's blob stays in KV-RAM");
    assert!(run.evicted(a), "A moved into KV-RAM for I");
    run.to_idle();
    for (r, max) in [(x, 300), (y, 300), (a, 476), (p, 4), (i, 1000)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max), "{r} generated all of it, unbroken");
    }
    run.assert_no_work_lost();
}

#[test]
fn a_move_into_kv_ram_whose_room_needs_the_write_for_retained_state_and_a_retained_departure_waits_for_both() {
    // As above, with A decoding 160 tokens before P comes, so its snapshot is
    // about 170 bytes when I arrives: X's commit would not make its room, and
    // nor would Y's departure with X staying (X and A are more than 230), so
    // the room needs both. X's write carries on: giving way would buy a
    // departure that does not make the room, and X would have to go after it.
    // I waits, P's checkpoint stays on the device while X's file is written,
    // and A moves once Y has gone as well.
    let compute = Arc::new(mock_writing_beside_a_live_snapshot());
    let (mut run, ids @ [x, y, a, p]) = kv_ram_writing_beside_retained_state(&compute, 160);
    let (x_bytes, y_bytes, a_bytes) = x_y_and_a_bytes(&run, ids);
    assert!(y_bytes + a_bytes > 230, "X's commit would not make A's room: Y {y_bytes} B, A {a_bytes} B");
    assert!(x_bytes + a_bytes > 230, "nor Y's departure with X staying: X {x_bytes} B");
    assert!(a_bytes + 3 * u64::from(WRITE) + 4 <= 230, "both would, with what A decodes while files are written");

    let i = run.submit(live(500, 1000), RequestClass::Interactive); // 63 pages
    run.step();
    // Up to the advance X's file commits in, where the admission may act.
    while !compute.disk_files().contains_key(&DiskBlob::Checkpoint(x)) {
        assert_eq!(run.state(i), Some(RequestState::Admitted), "I waits");
        assert_eq!(run.sched.retained_tail_pages(), 1, "P's checkpoint stays on the device");
        assert_eq!(compute.disk_spills().len(), 1, "and X's is the one write");
        run.step();
    }
    assert!(compute.disk_withdrawals().is_empty(), "X's write carried on to its commit");
    run.until(|run| run.state(i) == Some(RequestState::Running));
    assert!(
        compute.disk_spills().contains(&(DiskBlob::Checkpoint(y), DiskSource::KvRam)),
        "A's move waited for Y's departure too"
    );
    assert!(run.evicted(a), "A moved into KV-RAM for I");
    run.to_idle();
    for (r, max) in [(x, 300), (y, 300), (a, 476), (p, 4), (i, 1000)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max), "{r} generated all of it, unbroken");
    }
    run.assert_no_work_lost();
}

/// A load with KV-RAM of `kv_ram` bytes, its arena as large, and the disk of
/// [`mock_writing_beside_a_live_snapshot`], with A, an Agent, decoding on 30
/// pages for 100 tokens before P, an Interactive turn of `p_turn`, comes and
/// leaves its checkpoint on the device; `in_kv_ram` first puts an Agent turn's
/// checkpoint, Z, in KV-RAM. Returns the run once P is done, and Z, if any,
/// A and P.
fn kv_ram_beside_a_device_checkpoint(
    compute: &Arc<MockCompute>,
    kv_ram: u64,
    in_kv_ram: bool,
    p_turn: RequestInput,
) -> (Run, Option<RequestId>, RequestId, RequestId) {
    let mut run = Run::new(ConcreteScheduler::with_config(
        SchedulerConfig { host_capacity_bytes: kv_ram, kv_disk_capacity_bytes: 1 << 20, ..reuse_pool() },
        compute.clone(),
    ));
    let z = in_kv_ram.then(|| agent_checkpoint_in_kv_ram(&mut run));
    let a = run.submit(live(2000, 476), RequestClass::Agent); // 30 pages
    run.until(|run| run.tokens(a).len() >= 100);
    let p = run.submit(p_turn, RequestClass::Interactive);
    run.until(|run| run.done(p));
    assert_eq!(run.sched.retained_tail_pages(), 1, "P left its checkpoint");
    assert!(compute.disk_spills().is_empty(), "nothing is written");
    assert_eq!(run.sched.host().retained_count(), usize::from(in_kv_ram), "KV-RAM holds Z's checkpoint, if any");
    assert_eq!(run.sched.host().used_bytes(), compute.host_arena_used(), "and nothing else");
    (run, z, a, p)
}

/// The mock of [`kv_ram_beside_a_device_checkpoint`]: a byte a token, an
/// arena of `kv_ram` bytes, and a disk that takes [`WRITE`] advances a file.
fn mock_beside_a_device_checkpoint(kv_ram: u64) -> MockCompute {
    let disk = FakeDisk { room_bytes: 1 << 30, window_bytes: u64::MAX, advances_per_window: WRITE };
    MockCompute::with_sections(SECTIONS).with_disk(disk).with_arena(kv_ram)
}

#[test]
fn a_checkpoint_the_first_victim_pass_gives_up_takes_no_kv_ram_room_a_move_counted_on() {
    // KV-RAM holds 150 bytes and nothing yet. A, an Agent, decodes on 30
    // pages, and P, an Interactive turn, left its checkpoint on the device, 5
    // pages and 67 bytes. I, Interactive, needs 63: P's checkpoint and A's
    // move cover it, and A's snapshot, about 110 bytes, fits KV-RAM now,
    // though not beside P's checkpoint. The admission counts A's move into
    // KV-RAM and gives P's checkpoint up first, which moves into KV-RAM only
    // beside the bytes A's move counted on: they leave it no room, so it is
    // given up, A moves, and I enters in the advance it arrives, nothing
    // written. Before #921 the checkpoint spilled into that room, A's move
    // found KV-RAM short and sent it on to the disk, and I waited for its
    // file.
    let compute = Arc::new(mock_beside_a_device_checkpoint(150));
    let (mut run, _, a, p) = kv_ram_beside_a_device_checkpoint(&compute, 150, false, turn_from(3000, 4));
    let (p_bytes, a_bytes) = (checkpoint_bytes(&run, p), live_snapshot_bytes(&run, a));
    // A may decode a token more before its move is read.
    assert!(a_bytes + 1 <= 150, "A's move fits KV-RAM now: A {a_bytes} B");
    assert!(p_bytes + a_bytes > 150, "and not beside P's checkpoint: P {p_bytes} B");

    let i = run.submit(live(500, 1000), RequestClass::Interactive); // 63 pages
    run.step();
    let written = compute.disk_spills();
    assert_eq!(run.state(i), Some(RequestState::Running), "I entered in the advance it arrived; written: {written:?}");
    assert!(run.evicted(a), "A moved into KV-RAM for it");
    assert!(written.is_empty(), "nothing was written");
    assert_eq!(run.sched.host().retained_count(), 0, "P's checkpoint was given up: no room beside A");
    run.to_idle();
    for (r, max) in [(a, 476), (p, 4), (i, 1000)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max), "{r} generated all of it, unbroken");
    }
    run.assert_no_work_lost();
}

#[test]
fn a_push_the_bytes_a_move_counted_on_leave_no_room_for_gives_up_no_retained_state_in_kv_ram() {
    // KV-RAM holds 200 bytes: Z's checkpoint, an Agent's, takes 67 of them. A,
    // an Agent, decodes on 30 pages, and P, an Interactive turn of 150 prompt
    // tokens, left its checkpoint on the device, 10 pages and 147 bytes. I,
    // Interactive, needs 63: P's checkpoint and A's move cover it, and A's
    // snapshot, about 110 bytes, fits KV-RAM beside Z now. P's checkpoint goes
    // first. Its push would make its room by sending Z down, and the bytes
    // A's move counted on leave it none, Z gone or not: it gives nothing up
    // and is given up itself. A moves, I enters in the advance it arrives,
    // and Z stays in KV-RAM, nothing written. Before #921 Z's write started
    // for that push (ADR 0045: no cascade).
    let compute = Arc::new(mock_beside_a_device_checkpoint(200));
    let mut p_turn = input(tokens(3000, 150), Some(4)); // 10 pages
    p_turn.opener_tokens = Some(146);
    let (mut run, z, a, p) = kv_ram_beside_a_device_checkpoint(&compute, 200, true, p_turn);
    let z = z.expect("Z's checkpoint is in KV-RAM");
    let (z_bytes, p_bytes, a_bytes) = (checkpoint_bytes(&run, z), checkpoint_bytes(&run, p), live_snapshot_bytes(&run, a));
    assert!(z_bytes + a_bytes + 1 <= 200, "A's move fits KV-RAM beside Z now: Z {z_bytes} B, A {a_bytes} B");
    assert!(z_bytes + p_bytes > 200 && p_bytes <= 200, "P's push makes its room only with Z gone: P {p_bytes} B");
    assert!(a_bytes + p_bytes > 200, "and not beside the bytes A's move counts on, Z gone or not");

    let i = run.submit(live(500, 1000), RequestClass::Interactive); // 63 pages
    run.step();
    assert_eq!(run.state(i), Some(RequestState::Running), "I entered in the advance it arrived");
    assert!(run.evicted(a), "A moved into KV-RAM for it");
    let written = compute.disk_spills();
    assert!(written.is_empty(), "nothing was sent down for P's push: {written:?}");
    assert!(checkpoint_in_kv_ram(&run, z), "Z stays in KV-RAM");
    assert!(!checkpoint_in_kv_ram(&run, p), "and P's checkpoint was given up");
    run.to_idle();
    for (r, max) in [(z, 300), (a, 476), (p, 4), (i, 1000)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max), "{r} generated all of it, unbroken");
    }
    run.assert_no_work_lost();
}

#[test]
fn the_retained_state_a_move_leaves_behind_takes_kv_ram_room_beside_the_moved_snapshot_in_that_advance() {
    // As where I moves an Agent that published its prefix in the same
    // advance (#444), with KV-RAM for three nominal blobs and no disk. A's
    // checkpoint, given up first for I, moves into KV-RAM beside the byte A's
    // move counted on there. A's snapshot takes that byte when it moves, and
    // the counted room lets it go: the system block A's move left to its
    // retention, given up for I in the same advance, takes the last byte.
    // Were the byte still held beside A's snapshot, the block's push would
    // find no room.
    let compute = Arc::new(MockCompute::new());
    let mut run = Run::new(ConcreteScheduler::with_config(
        SchedulerConfig { host_capacity_bytes: 3, ..reuse_pool() },
        compute.clone(),
    ));
    let mut turn = agent_turn();
    turn.system_block_tokens = Some(2 * PAGE);
    let a = run.submit(turn, RequestClass::Agent);
    run.steps(4);
    assert_eq!(run.sched.retained_tail_pages(), 1, "A left its checkpoint on the device");
    assert_eq!(run.sched.prefix_pinned_pages(), 4, "and published its system block and the pages up to its floor");

    let i = run.submit(live(500, 1000), RequestClass::Interactive); // 63 pages
    let arrived = run.advances;
    run.step();
    assert!(run.evicted(a), "A moved into KV-RAM for I");
    assert_eq!(run.state(i), Some(RequestState::Running), "and I took its pages in the same advance");
    assert!(checkpoint_in_kv_ram(&run, a), "A's checkpoint moved into KV-RAM beside the byte A's move counted on");
    let block_spilled = run.events.iter().any(|(at, e)| {
        *at == arrived
            && matches!(
                e,
                SchedEvent::RetainedState {
                    operation: RetainedStateOperation::Spill,
                    source: ReuseSource::KvRam,
                    kind: RetainedKind::Prefix,
                }
            )
    });
    assert!(block_spilled, "the system block moved into KV-RAM after A's snapshot");
    assert_eq!(run.sched.host().retained_count(), 2, "beside A's checkpoint");
    run.to_idle();
    for (r, max) in [(a, 300), (i, 1000)] {
        assert_eq!(run.tokens(r), expected(&compute, r, max), "{r} generated all of it, unbroken");
    }
    run.assert_no_work_lost();
}
