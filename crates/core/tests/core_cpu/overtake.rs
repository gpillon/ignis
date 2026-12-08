//! Spec #767, GitHub #769 — the overtake: at a chunk boundary of the prefill
//! lane's holder, a short waiting request runs its whole remaining prefill in
//! the next prefill call, and then decodes on a lane, while the holder keeps
//! its state on the device and resumes at its exact offset; within the
//! overtake share of the holder's prefill time, in the order Interactive
//! before Agent, smallest uncached tail, arrival, with a cap on how often a
//! waiter is passed. GitHub #771: the overtaker leaves its retained prefix
//! and its prompt checkpoint as any request does, its reuse cuts running back
//! to back before the holder's next chunk. GitHub #772: one overtake carries
//! several waiters in its one call, in that order, up to the chunk width in
//! all and the prefill batch limit, and their remainders together.
//!
//! Seams (ADR 0006): the `Scheduler` trait driven with a `MockCompute` whose
//! calls take virtual time — a prefill call a second, a decode round 10 ms —
//! read through the prefill calls it received, when each started, and the
//! events and states the scheduler reports.

use std::sync::Arc;
use std::time::Duration;

use ignis_core::types::{
    DecodeParams, FinishReason, PrefillQueue, RequestClass, RequestId, RequestInput, RequestState, SchedEvent, TokenId,
};
use ignis_core::checkpoint::{RetainedStateOperation, ReuseSource};
use ignis_core::disk::disk_file_bytes;
use ignis_core::host::RetainedBlob;
use ignis_core::scheduler::{DiskBlob, DiskOp};
use ignis_core::retained_slot::RetainedSkip;
use ignis_core::vision::{Grid, MediaItem, Multimodal, TokenSpan};
use ignis_core::residency::{
    ExpertCatalog, KBits, KClass, LayerStep, Lend, LendSchedule, PolicyConfig, ResidencyModel, StepError,
};
use ignis_core::{ConcreteScheduler, DecisionRead, FakeDisk, MockCall, MockCompute, Scheduler, SchedulerConfig};

const MODEL: &str = "qwen3.8-27b";
/// The prefill chunk: narrow, so a short prompt still takes several.
const CHUNK: u32 = 4;
/// What a prefill call takes on the mock's clock.
const CALL: Duration = Duration::from_secs(1);
/// What a decode round takes on it.
const ROUND: Duration = Duration::from_millis(10);

fn tokens(start: u32, n: u32) -> Vec<TokenId> {
    (start..start + n).collect()
}

fn input(prompt: Vec<TokenId>, max: u32) -> RequestInput {
    RequestInput {
        decision: None,
        model: MODEL.into(),
        tokens: prompt,
        params: DecodeParams {
            max_tokens: Some(max),
            ..DecodeParams::default()
        },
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

/// A scheduler at a `CHUNK`-token prefill chunk and an overtake share of
/// `share`, over a mock whose calls take virtual time.
fn scheduler(share: f64) -> (ConcreteScheduler, Arc<MockCompute>) {
    scheduler_with(SchedulerConfig {
        overtake_share: share,
        ..config()
    })
}

fn config() -> SchedulerConfig {
    SchedulerConfig {
        model: MODEL.into(),
        serving_chunk_tokens: CHUNK,
        max_in_flight: 16,
        ..SchedulerConfig::default()
    }
}

fn scheduler_with(config: SchedulerConfig) -> (ConcreteScheduler, Arc<MockCompute>) {
    let compute = Arc::new(MockCompute::new().with_virtual_time(CALL, ROUND));
    let sched = ConcreteScheduler::with_config(config, compute.clone()).with_clock(compute.clock());
    (sched, compute)
}

/// Every prefill call from the `from`th, each job as (request, start, tokens).
fn calls_from(compute: &MockCompute, from: usize) -> Vec<Vec<(RequestId, u32, usize)>> {
    compute.prefill_calls()[from..]
        .iter()
        .map(|call| call.iter().map(|job| (job.request, job.start_position, job.tokens.len())).collect())
        .collect()
}

fn advance_until_done(sched: &mut ConcreteScheduler, request: RequestId) -> Vec<SchedEvent> {
    let mut events = Vec::new();
    let mut advances = 0;
    while sched.request_state(request) != Some(RequestState::Done) {
        events.extend(sched.advance());
        advances += 1;
        assert!(advances < 10_000, "request {request} never finished");
    }
    events
}

/// The tokens `request` emitted, in order.
fn emitted(events: &[SchedEvent], request: RequestId) -> Vec<TokenId> {
    events
        .iter()
        .filter_map(|e| match e {
            SchedEvent::Token { request: r, token } if *r == request => Some(*token),
            _ => None,
        })
        .collect()
}

#[test]
fn a_short_prompt_overtakes_at_a_chunk_boundary_and_the_holder_resumes_at_its_offset() {
    let (mut sched, compute) = scheduler(0.5);
    let holder = sched.submit(input(tokens(1_000, 16), 2), RequestClass::Agent).unwrap();
    sched.advance();
    assert_eq!(sched.prefill_progress(holder), Some(4), "the holder is past its first chunk");
    let short = sched.submit(input(tokens(2_000, 3), 3), RequestClass::Interactive).unwrap();

    let mut events = advance_until_done(&mut sched, short);
    events.extend(advance_until_done(&mut sched, holder));

    assert_eq!(
        calls_from(&compute, 0),
        vec![
            vec![(holder, 0, 4)],
            // The short prompt's whole prefill, in the next call.
            vec![(short, 0, 3)],
            // The holder from its exact offset.
            vec![(holder, 4, 4)],
            vec![(holder, 8, 4)],
            vec![(holder, 12, 4)],
        ]
    );
    // Its first token once, then the rest of its answer.
    assert_eq!(emitted(&events, short).len(), 3, "{:?}", emitted(&events, short));
    assert_eq!(emitted(&events, holder).len(), 2);
}

#[test]
fn with_the_share_at_0_a_short_prompt_waits_for_the_holder() {
    let (mut sched, compute) = scheduler(0.0);
    let holder = sched.submit(input(tokens(1_000, 16), 2), RequestClass::Agent).unwrap();
    sched.advance();
    let short = sched.submit(input(tokens(2_000, 3), 3), RequestClass::Interactive).unwrap();
    advance_until_done(&mut sched, short);

    assert_eq!(
        calls_from(&compute, 0),
        vec![
            vec![(holder, 0, 4)],
            vec![(holder, 4, 4)],
            vec![(holder, 8, 4)],
            vec![(holder, 12, 4)],
            vec![(short, 0, 3)],
        ]
    );
}

/// The prefill calls from the `from`th as a string: `H` for one that carried
/// `holder`, `O` for any other.
fn pattern(compute: &MockCompute, holder: RequestId, from: usize) -> String {
    compute.prefill_calls()[from..]
        .iter()
        .map(|call| if call.iter().any(|job| job.request == holder) { 'H' } else { 'O' })
        .collect()
}

fn advance_until_idle(sched: &mut ConcreteScheduler) -> Vec<SchedEvent> {
    let mut events = Vec::new();
    let mut advances = 0;
    while !sched.is_idle() {
        events.extend(sched.advance());
        advances += 1;
        assert!(advances < 100_000, "the scheduler never went idle");
    }
    events
}

#[test]
fn overtakes_stay_within_the_share_and_an_overrun_is_paid_back_first() {
    // A share of 25%: overtakes may spend a third of the holder's own time.
    // Each call takes a second: after the holder's first chunk an overtake
    // may start, and its second overruns the third of a second allowed; the
    // holder's next three chunks pay it back before the next one starts.
    let (mut sched, compute) = scheduler(0.25);
    let holder = sched.submit(input(tokens(1_000, 4 * 30), 2), RequestClass::Agent).unwrap();
    sched.advance();
    let shorts: Vec<RequestId> = (0..10)
        .map(|n| sched.submit(input(tokens(10_000 + 100 * n, 3), 2), RequestClass::Interactive).unwrap())
        .collect();
    advance_until_idle(&mut sched);

    assert_eq!(pattern(&compute, holder, 0), format!("HO{}HH", "HHHO".repeat(9)));
    // In arrival order, each in one call.
    let overtakers: Vec<RequestId> =
        calls_from(&compute, 0).into_iter().filter(|call| call[0].0 != holder).map(|call| call[0].0).collect();
    assert_eq!(overtakers, shorts);
    // At every overtake's start, what overtakes spent so far was below a
    // third of the holder's time so far.
    let times = compute.prefill_call_times();
    let calls = compute.prefill_calls();
    for (k, call) in calls.iter().enumerate() {
        if call[0].request == holder {
            continue;
        }
        let spent: Duration = (0..k).filter(|&j| calls[j][0].request != holder).map(|_| CALL).sum();
        let held: Duration = (0..k).filter(|&j| calls[j][0].request == holder).map(|_| CALL).sum();
        assert!(spent * 3 < held, "the overtake at {:?} started with {spent:?} spent against {held:?}", times[k]);
    }
}

#[test]
fn overtakes_keep_their_share_under_the_decode_share_hold() {
    // A lane decoding with the decode share at 50%: every prefill call, an
    // overtake's too, holds the next one for as long as it took; the
    // overtakes' pattern is the one without the hold.
    let (mut sched, compute) = scheduler_with(SchedulerConfig {
        overtake_share: 0.25,
        decode_share: 0.5,
        ..config()
    });
    let decoder = sched.submit(input(tokens(500, 3), 8_000), RequestClass::Interactive).unwrap();
    sched.advance();
    let from = compute.prefill_calls().len();
    let holder = sched.submit(input(tokens(1_000, 4 * 20), 2), RequestClass::Agent).unwrap();
    sched.advance();
    for n in 0..7 {
        sched.submit(input(tokens(10_000 + 100 * n, 3), 2), RequestClass::Interactive).unwrap();
    }
    advance_until_done(&mut sched, holder);
    assert_eq!(sched.request_state(decoder), Some(RequestState::Running), "it decoded throughout");

    assert_eq!(pattern(&compute, holder, from), format!("HO{}H", "HHHO".repeat(6)));
    // No prefill call started inside the hold the one before it left.
    let times = compute.prefill_call_times();
    for pair in times[from..].windows(2) {
        assert!(pair[1] - pair[0] >= CALL * 2, "a call at {:?} inside the hold after {:?}", pair[1], pair[0]);
    }
}

/// The requests the overtakes carried, in order.
fn overtakers(compute: &MockCompute, holder: RequestId) -> Vec<RequestId> {
    calls_from(compute, 0).into_iter().filter(|call| call[0].0 != holder).map(|call| call[0].0).collect()
}

#[test]
fn interactive_goes_before_agent_then_the_smallest_tail_then_arrival() {
    let (mut sched, compute) = scheduler_with(SchedulerConfig {
        overtake_share: 0.99,
        overtake_max_passes: 10,
        ..config()
    });
    let holder = sched.submit(input(tokens(1_000, 4 * 10), 2), RequestClass::Agent).unwrap();
    sched.advance();
    // No two fit one call together, so each overtakes alone.
    let a1 = sched.submit(input(tokens(10_000, 3), 2), RequestClass::Agent).unwrap();
    let i1 = sched.submit(input(tokens(11_000, 4), 2), RequestClass::Interactive).unwrap();
    let i2 = sched.submit(input(tokens(12_000, 3), 2), RequestClass::Interactive).unwrap();
    let i3 = sched.submit(input(tokens(13_000, 3), 2), RequestClass::Interactive).unwrap();
    advance_until_idle(&mut sched);

    assert_eq!(overtakers(&compute, holder), vec![i2, i3, i1, a1]);
    assert_eq!(pattern(&compute, holder, 0), "HOOOOHHHHHHHHH");
}

#[test]
fn a_waiter_passed_overtake_max_passes_times_goes_first() {
    // A1 and I1 arrived first and are passed by I2 and I3: at two passes
    // each, they go first, by arrival.
    let (mut sched, compute) = scheduler_with(SchedulerConfig {
        overtake_share: 0.99,
        overtake_max_passes: 2,
        ..config()
    });
    let holder = sched.submit(input(tokens(1_000, 4 * 10), 2), RequestClass::Agent).unwrap();
    sched.advance();
    // No two fit one call together, so each overtakes alone.
    let a1 = sched.submit(input(tokens(10_000, 3), 2), RequestClass::Agent).unwrap();
    let i1 = sched.submit(input(tokens(11_000, 4), 2), RequestClass::Interactive).unwrap();
    let i2 = sched.submit(input(tokens(12_000, 3), 2), RequestClass::Interactive).unwrap();
    let i3 = sched.submit(input(tokens(13_000, 3), 2), RequestClass::Interactive).unwrap();
    sched.advance();
    assert_eq!(overtakers(&compute, holder), vec![i2]);
    assert_eq!(
        [a1, i1, i2, i3].map(|r| sched.overtake_passes(r)),
        [Some(1), Some(1), Some(0), Some(0)],
        "I2 passed the two that arrived before it, I3 arrived after it"
    );
    sched.advance();
    assert_eq!(overtakers(&compute, holder), vec![i2, i3]);
    assert_eq!([a1, i1].map(|r| sched.overtake_passes(r)), [Some(2), Some(2)]);
    advance_until_idle(&mut sched);

    assert_eq!(overtakers(&compute, holder), vec![i2, i3, a1, i1]);
}

#[test]
fn a_waiter_too_long_for_one_call_does_not_overtake_and_is_not_passed() {
    let (mut sched, compute) = scheduler(0.5);
    let holder = sched.submit(input(tokens(1_000, 4 * 4), 2), RequestClass::Agent).unwrap();
    sched.advance();
    let long = sched.submit(input(tokens(10_000, CHUNK + 1), 2), RequestClass::Interactive).unwrap();
    let short = sched.submit(input(tokens(11_000, CHUNK), 2), RequestClass::Interactive).unwrap();
    sched.advance();
    assert_eq!(overtakers(&compute, holder), vec![short]);
    assert_eq!(sched.overtake_passes(long), Some(0), "it could not have overtaken");
    advance_until_idle(&mut sched);
    assert_eq!(pattern(&compute, holder, 0), "HOHHHOO", "it waited for the holder's last chunk");
}

#[test]
fn an_agent_overtakes_an_interactive_holder() {
    let (mut sched, compute) = scheduler(0.5);
    let holder = sched.submit(input(tokens(1_000, 4 * 4), 2), RequestClass::Interactive).unwrap();
    sched.advance();
    let agent = sched.submit(input(tokens(10_000, 3), 2), RequestClass::Agent).unwrap();
    advance_until_idle(&mut sched);
    assert_eq!(overtakers(&compute, holder), vec![agent]);
    assert_eq!(pattern(&compute, holder, 0), "HOHHH");
}

/// Whether any event in `events` moved a sequence off the device.
fn anything_moved(events: &[SchedEvent]) -> bool {
    events.iter().any(|e| matches!(e, SchedEvent::Evicted { .. } | SchedEvent::DiskSpilled { .. }))
}

#[test]
fn a_waiter_without_room_for_its_pages_does_not_overtake_and_nothing_moves_for_it() {
    // Ten pages: the holder reserves eight (16 + 100 tokens), the waiter
    // would need three (3 + 40).
    let (mut sched, compute) = scheduler_with(SchedulerConfig {
        overtake_share: 0.5,
        kv_capacity_pages: 10,
        max_sequence_tokens: 160,
        ..config()
    });
    let holder = sched.submit(input(tokens(1_000, 16), 100), RequestClass::Agent).unwrap();
    sched.advance();
    let waiter = sched.submit(input(tokens(10_000, 3), 40), RequestClass::Agent).unwrap();
    let mut events = Vec::new();
    while sched.prefill_progress(holder).is_some_and(|p| p < 16) {
        events.extend(sched.advance());
    }
    assert_eq!(pattern(&compute, holder, 0), "HHHH");
    assert!(!anything_moved(&events));
    assert_eq!(sched.request_state(waiter), Some(RequestState::Admitted));
}

#[test]
fn a_waiter_that_fits_only_by_giving_up_retained_state_does_not_overtake_and_nothing_is_given_up() {
    // Twelve pages: a turn's checkpoint retained on the device holds three,
    // the holder reserves eight (16 + 100 tokens), and the waiter's three
    // (3 + 40) fit only were the checkpoint given up, which an overtake never
    // does. Once the holder is prefilled the waiter enters as it would have,
    // the checkpoint given up for it.
    let (mut sched, compute) = scheduler_with(SchedulerConfig {
        overtake_share: 0.5,
        kv_capacity_pages: 12,
        max_sequence_tokens: 160,
        ..config()
    });
    sched.submit(turn(tokens(20_000, 40), 36), RequestClass::Interactive).unwrap();
    advance_until_idle(&mut sched);
    assert_eq!(sched.kv_used_pages(), 3, "the checkpoint's two pages and its tail page");
    let from = compute.prefill_calls().len();
    let holder = sched.submit(input(tokens(1_000, 16), 100), RequestClass::Agent).unwrap();
    sched.advance();
    let waiter = sched.submit(input(tokens(10_000, 3), 40), RequestClass::Interactive).unwrap();
    let mut events = Vec::new();
    while sched.prefill_progress(holder).is_some_and(|p| p < 16) {
        events.extend(sched.advance());
    }
    assert_eq!(pattern(&compute, holder, from), "HHHH");
    assert!(!anything_given_up(&events), "{events:?}");
    assert_eq!(sched.kv_used_pages(), 3 + 8, "the checkpoint stayed beside the holder");
    assert_eq!(sched.request_state(waiter), Some(RequestState::Admitted));

    let events = advance_until_idle(&mut sched);
    assert!(anything_given_up(&events));
    assert_eq!(emitted(&events, waiter).len(), 40);
}

#[test]
fn a_waiter_without_a_resident_slot_does_not_overtake() {
    let (mut sched, compute) = scheduler_with(SchedulerConfig {
        overtake_share: 0.5,
        resident_slot_capacity: 1,
        ..config()
    });
    let holder = sched.submit(input(tokens(1_000, 16), 2), RequestClass::Agent).unwrap();
    sched.advance();
    sched.submit(input(tokens(10_000, 3), 2), RequestClass::Interactive).unwrap();
    // Up to the holder's last chunk: once it decodes, the waiter's admission
    // is an ordinary one, which may move the Agent (ADR 0045).
    let mut events = Vec::new();
    while sched.prefill_progress(holder).is_some_and(|p| p < 12) {
        events.extend(sched.advance());
    }
    assert_eq!(pattern(&compute, holder, 0), "HHH");
    assert!(!anything_moved(&events));
}

/// Eight lanes decoding, then a holder prefilling beside them.
fn lanes_full(config: SchedulerConfig) -> (ConcreteScheduler, Arc<MockCompute>, RequestId, usize) {
    let (mut sched, compute) = scheduler_with(SchedulerConfig {
        resident_slot_capacity: 16,
        ..config
    });
    let decoders: Vec<RequestId> = (0..8)
        .map(|n| sched.submit(input(tokens(500 + 10 * n, 2), 1_000), RequestClass::Interactive).unwrap())
        .collect();
    while !decoders.iter().all(|&r| sched.request_state(r) == Some(RequestState::Running)) {
        sched.advance();
    }
    let from = compute.prefill_calls().len();
    let holder = sched.submit(input(tokens(1_000, 16), 2), RequestClass::Agent).unwrap();
    sched.advance();
    (sched, compute, holder, from)
}

#[test]
fn a_waiter_that_decodes_does_not_overtake_while_every_lane_is_taken() {
    let (mut sched, compute, holder, from) = lanes_full(SchedulerConfig {
        overtake_share: 0.5,
        ..config()
    });
    sched.submit(input(tokens(10_000, 3), 2), RequestClass::Interactive).unwrap();
    // Up to the holder's last chunk: once it is prefilled, its own wait for
    // a lane is an ordinary one.
    let mut events = Vec::new();
    while sched.prefill_progress(holder).is_some_and(|p| p < 12) {
        events.extend(sched.advance());
    }
    assert_eq!(pattern(&compute, holder, from), "HHH");
    assert!(!anything_moved(&events));
}

#[test]
fn a_decision_overtakes_with_every_lane_taken_it_needs_none() {
    let (mut sched, compute, holder, from) = lanes_full(SchedulerConfig {
        overtake_share: 0.5,
        ..config()
    });
    let decision = sched
        .submit(
            RequestInput {
                decision: Some(DecisionRead::Answers(Arc::from(vec![32, 33]))),
                ..input(tokens(10_000, 3), 2)
            },
            RequestClass::Interactive,
        )
        .unwrap();
    while sched.prefill_progress(holder).is_some_and(|p| p < 16) {
        sched.advance();
    }
    assert_eq!(pattern(&compute, holder, from), "HOHHH");
    assert_eq!(sched.request_state(decision), Some(RequestState::Done), "it answered in its one call");
}

/// A pool of 64 pages, one 1,024-token sequence, with KV-RAM for `host`
/// nominal blobs and prompt reuse off, as the live-move suites have it.
fn live_pool(share: f64, host: u64) -> SchedulerConfig {
    SchedulerConfig {
        overtake_share: share,
        max_in_flight: 8,
        max_sequence_tokens: 1024,
        kv_capacity_pages: 64,
        kv_page_tokens: 16,
        host_capacity_bytes: host,
        prompt_reuse: false,
        retained_slots: 0,
        ..config()
    }
}

#[test]
fn no_overtake_goes_ahead_of_a_moved_live_sequence_waiting_to_come_back() {
    let (mut sched, compute) = scheduler_with(live_pool(0.5, 4));
    let agent = sched.submit(input(tokens(1, 4), 600), RequestClass::Agent).unwrap(); // 38 pages
    for _ in 0..3 {
        sched.advance();
    }
    let from = compute.prefill_calls().len();
    // 37 pages: the Agent moves to KV-RAM, and waits there for 38.
    let holder = sched.submit(input(tokens(1_000, 32), 560), RequestClass::Interactive).unwrap();
    sched.advance();
    assert_eq!(sched.request_state(agent), Some(RequestState::Evicted));
    let waiter = sched.submit(input(tokens(10_000, 3), 2), RequestClass::Interactive).unwrap();
    while sched.prefill_progress(holder).is_some_and(|p| p < 32) {
        sched.advance();
        assert_eq!(sched.request_state(agent), Some(RequestState::Evicted));
    }
    assert_eq!(pattern(&compute, holder, from), "HHHHHHHH");
    assert_eq!(sched.request_state(waiter), Some(RequestState::Admitted));
}

#[test]
fn no_overtake_runs_while_a_move_off_the_device_makes_room() {
    // Eight lanes decode, the Agent among them on the last. D, prefilled in
    // the call that starts the holder's prompt, finds no lane: the Agent's
    // moves out to KV-RAM over three advances to make it one, while the
    // holder prefills. A decision, needing no lane, waits for the move.
    let compute = Arc::new(MockCompute::with_host_arena(4).with_windowed_kv_ram(3).with_virtual_time(CALL, ROUND));
    let config = SchedulerConfig {
        max_in_flight: 16,
        resident_slot_capacity: 16,
        ..live_pool(0.5, 4)
    };
    let mut sched = ConcreteScheduler::with_config(config, compute.clone()).with_clock(compute.clock());
    let mut lanes: Vec<RequestId> = (0..7)
        .map(|n| sched.submit(input(tokens(100 * n + 100, 2), 100), RequestClass::Interactive).unwrap())
        .collect();
    lanes.push(sched.submit(input(tokens(1, 2), 100), RequestClass::Agent).unwrap());
    while !lanes.iter().all(|&r| sched.request_state(r) == Some(RequestState::Running)) {
        sched.advance();
    }
    let from = compute.prefill_calls().len();
    let d = sched.submit(input(tokens(5_000, 2), 2), RequestClass::Interactive).unwrap();
    let holder = sched.submit(input(tokens(1_000, 40), 2), RequestClass::Interactive).unwrap();
    sched.advance();
    assert_eq!(calls_from(&compute, from), vec![vec![(d, 0, 2), (holder, 0, CHUNK as usize)]]);
    assert!(sched.transfer_busy(), "D's lane is being made");
    let decision = sched
        .submit(
            RequestInput {
                decision: Some(DecisionRead::Answers(Arc::from(vec![32, 33]))),
                ..input(tokens(10_000, 3), 2)
            },
            RequestClass::Interactive,
        )
        .unwrap();
    let agent = lanes[7];
    let mut during = 0;
    while sched.request_state(agent) != Some(RequestState::Evicted) {
        sched.advance();
        during += 1;
    }
    assert_eq!(during, 3, "the move took its three advances");
    assert_eq!(pattern(&compute, holder, from), "HHHH");
    assert_eq!(sched.request_state(decision), Some(RequestState::Admitted));
}

// ── What waits as today ─────────────────────────────────────────────────────

/// A device pool of one 1,280-token sequence plus a checkpoint's tail page,
/// with KV-RAM of `host` nominal blobs, as the reuse suites have it.
fn tight(host: u64) -> SchedulerConfig {
    SchedulerConfig {
        overtake_share: 0.5,
        max_sequence_tokens: 1280,
        kv_capacity_pages: 80 + 1,
        kv_page_tokens: 16,
        host_capacity_bytes: host,
        ..config()
    }
}

/// A scheduler over `compute` whose calls take a millisecond, so that the
/// long set-ups below leave no retained state idle for long.
fn quick(config: SchedulerConfig, compute: MockCompute) -> (ConcreteScheduler, Arc<MockCompute>) {
    let compute = Arc::new(compute.with_virtual_time(Duration::from_millis(1), Duration::from_micros(10)));
    let sched = ConcreteScheduler::with_config(config, compute.clone()).with_clock(compute.clock());
    (sched, compute)
}

/// `prompt` as a conversation's turn, its checkpoint at `opener`.
fn turn(prompt: Vec<TokenId>, opener: u32) -> RequestInput {
    RequestInput {
        opener_tokens: Some(opener),
        ..input(prompt, 4)
    }
}

/// A request needing the whole device pool, so every retained page leaves.
fn whole_pool(start: u32) -> RequestInput {
    input(tokens(start, 1272), 8)
}

/// Submit `waiter` while `holder`, submitted first, prefills its 16 tokens:
/// the prefill calls from the holder's first, and the waiter's id.
fn while_a_holder_prefills(sched: &mut ConcreteScheduler, compute: &MockCompute, waiter: RequestInput) -> (String, RequestId) {
    let from = compute.prefill_calls().len();
    let holder = sched.submit(input(tokens(200_000, 16), 2), RequestClass::Agent).unwrap();
    sched.advance();
    let waiter = sched.submit(waiter, RequestClass::Interactive).unwrap();
    advance_until_idle(sched);
    (pattern(compute, holder, from), waiter)
}

// ── KV-RAM (GitHub #773) ────────────────────────────────────────────────────

/// A conversation's turn of 1,100 tokens whose checkpoint, at 1,060, the
/// device gave up to KV-RAM.
fn checkpoint_in_kv_ram(sched: &mut ConcreteScheduler) {
    sched.submit(turn(tokens(1, 1100), 1060), RequestClass::Interactive).unwrap();
    advance_until_idle(sched);
    sched.submit(whole_pool(100_000), RequestClass::Interactive).unwrap();
    advance_until_idle(sched);
    assert!(in_kv_ram(sched, 1060), "the turn's checkpoint is in KV-RAM");
}

/// Whether KV-RAM holds a prompt checkpoint of `tokens`.
fn in_kv_ram(sched: &ConcreteScheduler, tokens: u32) -> bool {
    sched.checkpoint_pool().entries().iter().any(|e| e.tier == ReuseSource::KvRam && e.tokens == tokens)
}

/// Its next turn: the history up to the opener, then three new tokens.
fn next_turn() -> RequestInput {
    input([tokens(1, 1060), tokens(50_000, 3)].concat(), 2)
}

/// Where each job of `request` started, and what checkpoint it claimed.
fn claims_of(compute: &MockCompute, request: RequestId) -> Vec<(u32, Option<(ReuseSource, u32)>)> {
    compute
        .prefill_calls()
        .iter()
        .flatten()
        .filter(|job| job.request == request)
        .map(|job| (job.start_position, job.checkpoint.map(|claim| (claim.source, claim.tokens))))
        .collect()
}

/// What `request` resumed from, as the scheduler reported it.
fn reused(events: &[SchedEvent], request: RequestId) -> Vec<(ReuseSource, u32)> {
    events
        .iter()
        .filter_map(|e| match e {
            SchedEvent::StateReused { request: r, source, tokens, .. } if *r == request => Some((*source, *tokens)),
            _ => None,
        })
        .collect()
}

#[test]
fn a_waiter_whose_claim_is_a_kv_ram_checkpoint_overtakes_and_its_copy_runs_inside_its_call() {
    let (mut sched, compute) = quick(tight(4), MockCompute::new());
    checkpoint_in_kv_ram(&mut sched);
    let from = compute.prefill_calls().len();
    let holder = sched.submit(input(tokens(200_000, 16), 2), RequestClass::Agent).unwrap();
    sched.advance();
    let waiter = sched.submit(next_turn(), RequestClass::Interactive).unwrap();

    let events = sched.advance();
    // The overtaking call is the waiter's alone, and its one job restores
    // the checkpoint from KV-RAM: the copy runs inside the call.
    assert_eq!(calls_from(&compute, from + 1), vec![vec![(waiter, 1060, 3)]]);
    assert_eq!(claims_of(&compute, waiter), vec![(1060, Some((ReuseSource::KvRam, 1060)))]);
    assert_eq!(reused(&events, waiter), vec![(ReuseSource::KvRam, 1060)], "restored by the call that overtook");
    assert_eq!(sched.prefill_progress(waiter), Some(1063), "its whole prompt");
    assert_eq!(sched.prefill_progress(holder), Some(4), "the holder is where it was");
    assert!(compute.returned_prefixes().is_empty(), "nothing came back before the call");

    advance_until_idle(&mut sched);
    assert_eq!(pattern(&compute, holder, from), "HOHHH");
}

#[test]
fn the_share_counts_an_overtaking_call_with_its_kv_ram_copy() {
    // A call takes 1 ms and a KV-RAM copy 2 ms more, so the overtake that
    // restores the checkpoint takes 3 ms. At a share of 50% overtakes may
    // spend what the holder did: after the holder's first chunk the copy's
    // overtake starts, and the holder's chunks bring its own time to 4 ms
    // before the plain waiter's 1 ms overtake may start. Were the copy left
    // out, that would be after its second.
    let compute = Arc::new(
        MockCompute::new()
            .with_virtual_time(Duration::from_millis(1), Duration::from_micros(10))
            .with_kv_ram_copy(Duration::from_millis(2)),
    );
    let mut sched = ConcreteScheduler::with_config(tight(4), compute.clone()).with_clock(compute.clock());
    checkpoint_in_kv_ram(&mut sched);
    let from = compute.prefill_calls().len();
    let holder = sched.submit(input(tokens(200_000, 4 * 10), 2), RequestClass::Agent).unwrap();
    sched.advance();
    let restoring = sched.submit(next_turn(), RequestClass::Interactive).unwrap();
    let plain = sched.submit(input(tokens(60_000, 4), 2), RequestClass::Interactive).unwrap();
    advance_until_idle(&mut sched);

    assert_eq!(pattern(&compute, holder, from), "HOHHHOHHHHHH");
    let overtakers: Vec<RequestId> =
        calls_from(&compute, from).into_iter().filter(|call| call[0].0 != holder).map(|call| call[0].0).collect();
    assert_eq!(overtakers, [restoring, plain]);
    let times = compute.prefill_call_times();
    assert!(
        times[from + 2] - times[from + 1] >= Duration::from_millis(3),
        "the overtaking call took its copy's time: {:?}",
        times[from + 2] - times[from + 1]
    );
}

/// A waiter whose prompt KV-RAM holds a checkpoint of, to 1,058 tokens, and a
/// live sibling on the device shares 1,056 of, within KV-RAM's restore floor:
/// submitted while a holder prefills, at `share`. Returns the holder's
/// pattern, the waiter's first job (start, tokens, checkpoint claimed, prefix
/// shared) and what it was reported to resume from.
fn waiter_beside_a_kv_ram_copy_and_a_device_match(
    share: f64,
) -> (String, (u32, usize, Option<ReuseSource>, Option<u32>), Vec<(ReuseSource, u32)>) {
    let (mut sched, compute) = quick(
        SchedulerConfig {
            overtake_share: share,
            ..tight(4)
        },
        MockCompute::new(),
    );
    sched.submit(turn([tokens(1, 1056), tokens(50_000, 44)].concat(), 1058), RequestClass::Interactive).unwrap();
    advance_until_idle(&mut sched);
    sched.submit(whole_pool(100_000), RequestClass::Interactive).unwrap();
    advance_until_idle(&mut sched);
    assert!(in_kv_ram(&sched, 1058));
    let sibling = sched.submit(input(tokens(1, 1060), 100), RequestClass::Interactive).unwrap();
    while sched.request_state(sibling) != Some(RequestState::Running) {
        sched.advance();
    }
    let from = compute.prefill_calls().len();

    let holder = sched.submit(input(tokens(200_000, 16), 2), RequestClass::Agent).unwrap();
    sched.advance();
    let waiter = sched.submit(input([tokens(1, 1056), tokens(50_000, 3)].concat(), 2), RequestClass::Interactive).unwrap();
    let events = advance_until_done(&mut sched, holder);
    assert!(in_kv_ram(&sched, 1058), "the KV-RAM copy stayed where it was");
    let first = compute.prefill_calls().iter().flatten().find(|job| job.request == waiter).map(|job| {
        (
            job.start_position,
            job.tokens.len(),
            job.checkpoint.map(|claim| claim.source),
            job.shared_prefix.map(|prefix| prefix.tokens),
        )
    });
    (pattern(&compute, holder, from), first.expect("the waiter prefilled"), reused(&events, waiter))
}

#[test]
fn a_waiter_with_a_better_device_match_than_its_kv_ram_copy_overtakes_from_the_device() {
    // KV-RAM's checkpoint would leave one token, the sibling's prefix three;
    // the copy is two tokens longer, short of the restore floor, so the
    // normal selection shares the prefix, and so does the overtake.
    let (waited, normal, _) = waiter_beside_a_kv_ram_copy_and_a_device_match(0.0);
    assert_eq!(waited, "HHHHO");
    assert_eq!(normal, (1056, 3, None, Some(1056)), "the device's prefix, as the normal path takes it");

    let (overtook, first, reused) = waiter_beside_a_kv_ram_copy_and_a_device_match(0.5);
    assert_eq!(overtook, "HOHHH");
    assert_eq!(first, normal, "the same claim");
    assert!(reused.is_empty(), "nothing restored from KV-RAM: {reused:?}");
}

/// Whether `e` gave retained state up: spilled it or discarded it.
fn gives_retained_state_up(e: &SchedEvent) -> bool {
    matches!(
        e,
        SchedEvent::RetainedState {
            operation: RetainedStateOperation::Spill | RetainedStateOperation::Discard,
            ..
        }
    )
}

/// Whether any event in `events` gave retained state up or moved a sequence
/// off the device.
fn anything_given_up(events: &[SchedEvent]) -> bool {
    anything_moved(events) || events.iter().any(gives_retained_state_up)
}

#[test]
fn a_kv_ram_claimant_with_no_room_beside_the_device_s_retained_state_does_not_overtake_and_nothing_is_given_up() {
    // Its claim restores into pages of its own: 67 for 1,063 tokens and 2 to
    // generate. Beside the holder's 2 and another turn's checkpoint of 16
    // there are 63 free; giving the checkpoint up would make room, which an
    // overtake never does.
    let (mut sched, compute) = quick(tight(4), MockCompute::new());
    checkpoint_in_kv_ram(&mut sched);
    sched.submit(turn(tokens(500_000, 246), 242), RequestClass::Interactive).unwrap();
    advance_until_idle(&mut sched);
    assert_eq!(sched.kv_used_pages(), 16, "the other turn's checkpoint holds 15 pages and its tail page");
    let from = compute.prefill_calls().len();
    let holder = sched.submit(input(tokens(200_000, 16), 2), RequestClass::Agent).unwrap();
    sched.advance();
    let waiter = sched.submit(next_turn(), RequestClass::Interactive).unwrap();

    let mut events = Vec::new();
    while sched.prefill_progress(holder).is_some_and(|p| p < 16) {
        events.extend(sched.advance());
    }
    assert_eq!(pattern(&compute, holder, from), "HHHH");
    assert!(!anything_given_up(&events), "{events:?}");
    assert_eq!(sched.kv_used_pages(), 18, "the checkpoint stayed beside the holder");
    assert!(in_kv_ram(&sched, 1060));
    assert_eq!(sched.request_state(waiter), Some(RequestState::Admitted));
    assert_eq!(sched.prefill_progress(waiter), Some(0), "it claimed nothing");

    // Then it enters as it would have, the checkpoint given up for it.
    let events = advance_until_idle(&mut sched);
    assert!(anything_given_up(&events));
    assert_eq!(reused(&events, waiter), vec![(ReuseSource::KvRam, 1060)]);
}

#[test]
fn a_kv_ram_claimant_does_not_overtake_ahead_of_a_moved_live_sequence_waiting_to_come_back() {
    // The Agent's 80 pages left the device for the holder's 2, and wait for
    // 80 free; the waiter's 67 fit in the 79 there are.
    let (mut sched, compute) = quick(tight(4), MockCompute::new());
    checkpoint_in_kv_ram(&mut sched);
    let agent = sched.submit(input(tokens(300_000, 4), 1270), RequestClass::Agent).unwrap();
    while sched.request_state(agent) != Some(RequestState::Running) {
        sched.advance();
    }
    let from = compute.prefill_calls().len();
    let holder = sched.submit(input(tokens(200_000, 16), 2), RequestClass::Interactive).unwrap();
    sched.advance();
    assert_eq!(sched.request_state(agent), Some(RequestState::Evicted));
    let waiter = sched.submit(next_turn(), RequestClass::Interactive).unwrap();
    while sched.prefill_progress(holder).is_some_and(|p| p < 16) {
        sched.advance();
        assert_eq!(sched.request_state(agent), Some(RequestState::Evicted));
        assert!(in_kv_ram(&sched, 1060), "the checkpoint stays in KV-RAM beside the Agent's snapshot");
    }
    assert_eq!(pattern(&compute, holder, from), "HHHH");
    assert_eq!(sched.request_state(waiter), Some(RequestState::Admitted));

    let events = advance_until_idle(&mut sched);
    assert_eq!(reused(&events, waiter), vec![(ReuseSource::KvRam, 1060)], "then it resumed from KV-RAM");
}

#[test]
fn a_waiter_still_holding_its_kv_ram_claim_after_a_failed_call_overtakes_from_it() {
    let (mut sched, compute) = quick(tight(4), MockCompute::new());
    checkpoint_in_kv_ram(&mut sched);
    let from = compute.prefill_calls().len();
    let holder = sched.submit(input(tokens(200_000, 16), 2), RequestClass::Agent).unwrap();
    sched.advance();
    let waiter = sched.submit(next_turn(), RequestClass::Interactive).unwrap();
    compute.fail_prefill(waiter);
    sched.advance();
    assert_eq!(sched.request_state(waiter), Some(RequestState::Admitted), "its overtake failed");
    assert_eq!(sched.prefill_progress(waiter), Some(1060), "and it kept its claim");

    advance_until_idle(&mut sched);
    assert_eq!(pattern(&compute, holder, from), "HHOHH");
    assert_eq!(claims_of(&compute, waiter), vec![(1060, Some((ReuseSource::KvRam, 1060)))], "from the claim it kept");
}

/// A system block past KV-RAM's restore floor, then `question`'s three tokens:
/// a member of a burst, its block retained as a prefix and no checkpoint.
fn burst_member(question: u32) -> RequestInput {
    RequestInput {
        system_block_tokens: Some(1088),
        ..input([tokens(1, 1088), tokens(question, 3)].concat(), 2)
    }
}

#[test]
fn a_waiter_whose_claim_brings_a_retained_prefix_back_from_kv_ram_waits_for_the_holder() {
    // The block comes back to the device in the claim, before any call:
    // that copy is not the overtaking call's, and room is made for the block.
    let (mut sched, compute) = quick(tight(4), MockCompute::new());
    let first = sched.submit(burst_member(10_000), RequestClass::Agent).unwrap();
    advance_until_idle(&mut sched);
    sched.submit(whole_pool(100_000), RequestClass::Interactive).unwrap();
    advance_until_idle(&mut sched);
    assert_eq!(compute.spilled_prefixes(), vec![(first, 1088)], "the device gave the block to KV-RAM");
    let from = compute.prefill_calls().len();

    let holder = sched.submit(input(tokens(200_000, 16), 2), RequestClass::Agent).unwrap();
    sched.advance();
    let waiter = sched.submit(burst_member(20_000), RequestClass::Interactive).unwrap();
    while sched.prefill_progress(holder).is_some_and(|p| p < 16) {
        sched.advance();
        assert!(compute.returned_prefixes().is_empty(), "the block stays in KV-RAM while the holder prefills");
    }
    advance_until_idle(&mut sched);
    assert_eq!(pattern(&compute, holder, from), "HHHHO");
    assert_eq!(compute.returned_prefixes(), vec![(first, 1088)], "then it came back");
    assert_eq!(calls_from(&compute, from + 4), vec![vec![(waiter, 1088, 3)]], "and the waiter shares it");
}

#[test]
fn a_waiter_whose_claim_is_on_the_device_overtakes_from_it() {
    let (mut sched, compute) = quick(tight(0), MockCompute::new());
    sched.submit(turn(tokens(1, 40), 32), RequestClass::Interactive).unwrap();
    advance_until_idle(&mut sched);
    let from = compute.prefill_calls().len();

    let next = input([tokens(1, 32), tokens(50_000, 3)].concat(), 2);
    let (pattern, waiter) = while_a_holder_prefills(&mut sched, &compute, next);
    assert_eq!(pattern, "HOHHH");
    assert_eq!(calls_from(&compute, from + 1)[0], vec![(waiter, 32, 3)], "from the checkpoint the device retained");
}

#[test]
fn a_waiter_sharing_a_live_prefix_overtakes_from_it() {
    let (mut sched, compute) = quick(tight(0), MockCompute::new());
    let sibling = sched.submit(input(tokens(1, 36), 1_000), RequestClass::Interactive).unwrap();
    while sched.request_state(sibling) != Some(RequestState::Running) {
        sched.advance();
    }
    let from = compute.prefill_calls().len();

    let next = input([tokens(1, 32), tokens(50_000, 3)].concat(), 2);
    let holder = sched.submit(input(tokens(200_000, 16), 2), RequestClass::Agent).unwrap();
    sched.advance();
    let waiter = sched.submit(next, RequestClass::Interactive).unwrap();
    advance_until_done(&mut sched, holder);
    assert_eq!(pattern(&compute, holder, from), "HOHHH");
    assert_eq!(calls_from(&compute, from + 1)[0], vec![(waiter, 32, 3)], "from the two pages its sibling published");
}

#[test]
fn a_waiter_still_holding_its_claim_after_a_failed_call_overtakes_from_it() {
    let (mut sched, compute) = quick(tight(0), MockCompute::new());
    let sibling = sched.submit(input(tokens(1, 36), 1_000), RequestClass::Interactive).unwrap();
    while sched.request_state(sibling) != Some(RequestState::Running) {
        sched.advance();
    }
    let from = compute.prefill_calls().len();

    let next = input([tokens(1, 32), tokens(50_000, 3)].concat(), 2);
    let holder = sched.submit(input(tokens(200_000, 16), 2), RequestClass::Agent).unwrap();
    sched.advance();
    let waiter = sched.submit(next, RequestClass::Interactive).unwrap();
    compute.fail_prefill(waiter);
    sched.advance();
    assert_eq!(sched.request_state(waiter), Some(RequestState::Admitted), "its overtake failed");
    advance_until_done(&mut sched, holder);
    assert_eq!(pattern(&compute, holder, from), "HHOHH");
    assert_eq!(calls_from(&compute, from + 2)[0], vec![(waiter, 32, 3)], "from the claim it kept");
}

#[test]
fn a_warm_up_waits_for_the_holder() {
    let (mut sched, compute) = scheduler(0.5);
    let warm_up = RequestInput {
        warm_up: true,
        ..input(tokens(10_000, 3), 2)
    };
    let (pattern, _) = while_a_holder_prefills(&mut sched, &compute, warm_up);
    assert_eq!(pattern, "HHHHO");
}

// ── Images (GitHub #774) ────────────────────────────────────────────────────

/// An image of `count` merged tokens at prompt tokens `begin..begin+count`.
fn image(begin: usize, count: usize) -> MediaItem {
    MediaItem {
        grid: Grid { t: 1, h: 2, w: 2 * count as u32 },
        token_span: TokenSpan { begin, count },
        patches: vec![0; 4 * count * 1536],
        content_digest: [begin as u8; 32],
    }
}

/// `prompt` carrying `media`, generating up to `max` tokens.
fn with_media(prompt: Vec<TokenId>, media: Vec<MediaItem>, max: u32) -> RequestInput {
    let n = prompt.len() as i32;
    RequestInput {
        multimodal: Some(Arc::new(Multimodal {
            positions: (0..3).flat_map(|_| 0..n).collect(),
            rope_delta: -2,
            media,
        })),
        ..input(prompt, max)
    }
}

#[test]
fn a_waiter_with_an_image_whose_whole_prompt_fits_one_chunk_overtakes() {
    let (mut sched, compute) = scheduler(0.5);
    let holder = sched.submit(input(tokens(1_000, 16), 2), RequestClass::Agent).unwrap();
    sched.advance();
    let (progress, gdn) = (sched.prefill_progress(holder), sched.gdn_position(holder));
    let waiter = sched.submit(with_media(tokens(0, 3), vec![image(1, 1)], 2), RequestClass::Interactive).unwrap();

    sched.advance();
    assert_eq!(calls_from(&compute, 1), vec![vec![(waiter, 0, 3)]], "its whole prompt, image included, in one call");
    assert!(compute.prefill_calls()[1][0].multimodal.is_some(), "the call carries its image");
    // The holder as it stood at its chunk boundary.
    assert_eq!(sched.request_state(holder), Some(RequestState::Prefilling));
    assert_eq!((sched.prefill_progress(holder), sched.gdn_position(holder)), (progress, gdn));

    advance_until_idle(&mut sched);
    assert_eq!(pattern(&compute, holder, 0), "HOHHH");
    assert_eq!(calls_from(&compute, 2)[0], vec![(holder, 4, 4)], "the holder from its exact offset");
}

#[test]
fn a_waiter_with_two_images_waits_though_its_tokens_would_fit_one_chunk() {
    // Three tokens, as the one that overtakes above, but a chunk carries one
    // image: its prompt takes two calls.
    let (mut sched, compute) = scheduler(0.5);
    let two_images = with_media(tokens(0, 3), vec![image(0, 1), image(2, 1)], 2);
    let (pattern, waiter) = while_a_holder_prefills(&mut sched, &compute, two_images);
    assert_eq!(pattern, "HHHHOO");
    assert_eq!(calls_from(&compute, 4), vec![vec![(waiter, 0, 2)], vec![(waiter, 2, 1)]]);
}

#[test]
fn a_waiter_with_an_image_waits_while_a_prompt_on_the_device_stops_inside_its_own() {
    // The holder's first chunk ends inside its image, whose encoding it keeps
    // in the embedding pool until its next chunk covers the rest, and a pool
    // of one image has no room for another: a text waiter overtakes there,
    // the image waiter, first in the order, only past the holder's image.
    let (mut sched, compute) = scheduler(0.99);
    let holder = sched.submit(with_media(tokens(1_000, 16), vec![image(2, 6)], 2), RequestClass::Agent).unwrap();
    sched.advance();
    let pictured = sched.submit(with_media(tokens(0, 3), vec![image(1, 1)], 2), RequestClass::Interactive).unwrap();
    let text = sched.submit(input(tokens(2_000, 3), 2), RequestClass::Interactive).unwrap();

    let events = advance_until_idle(&mut sched);
    assert_eq!(
        calls_from(&compute, 0),
        vec![
            vec![(holder, 0, 4)],
            vec![(text, 0, 3)],
            vec![(holder, 4, 4)],
            vec![(pictured, 0, 3)],
            vec![(holder, 8, 4)],
            vec![(holder, 12, 4)],
        ]
    );
    // It waited, and answered.
    assert!(!events.iter().any(|e| matches!(e, SchedEvent::Done { reason: FinishReason::Error, .. })));
    assert_eq!(emitted(&events, pictured).len(), 2);
}

#[test]
fn a_follow_up_whose_image_the_device_retained_overtakes_a_prompt_inside_its_own() {
    // Its claim covers its image: what is left to prefill is text, and
    // encodes nothing.
    let (mut sched, compute) = quick(tight(0), MockCompute::new());
    let first = RequestInput {
        opener_tokens: Some(32),
        ..with_media(tokens(1, 40), vec![image(5, 10)], 4)
    };
    sched.submit(first, RequestClass::Interactive).unwrap();
    advance_until_idle(&mut sched);
    let from = compute.prefill_calls().len();

    let holder = sched.submit(with_media(tokens(200_000, 16), vec![image(2, 6)], 2), RequestClass::Agent).unwrap();
    sched.advance();
    let next = with_media([tokens(1, 32), tokens(50_000, 3)].concat(), vec![image(5, 10)], 2);
    let waiter = sched.submit(next, RequestClass::Interactive).unwrap();
    advance_until_idle(&mut sched);
    assert_eq!(pattern(&compute, holder, from), "HOHHH");
    assert_eq!(calls_from(&compute, from + 1)[0], vec![(waiter, 32, 3)], "from the checkpoint past its image");
}

#[test]
fn the_share_counts_an_overtakers_image_encode() {
    // At 50% overtakes may spend as much as the holder's own time. A call
    // takes a second and an image's encode two more: the first overtake
    // spends three, so the next waits for the holder's fourth second, where
    // after a text overtake it would wait for its second.
    let compute = Arc::new(MockCompute::new().with_virtual_time(CALL, ROUND).with_encode_time(CALL * 2));
    let mut sched = ConcreteScheduler::with_config(SchedulerConfig { overtake_share: 0.5, ..config() }, compute.clone())
        .with_clock(compute.clock());
    let holder = sched.submit(input(tokens(1_000, 24), 2), RequestClass::Agent).unwrap();
    sched.advance();
    let waiters: Vec<RequestId> = (0..2)
        .map(|n| {
            let prompt = with_media(tokens(10_000 + 100 * n, 3), vec![image(1, 1)], 2);
            sched.submit(prompt, RequestClass::Interactive).unwrap()
        })
        .collect();

    let events = advance_until_idle(&mut sched);
    assert_eq!(pattern(&compute, holder, 0), "HOHHHOHH");
    assert_eq!(overtakers(&compute, holder), waiters);
    // Each encode ran inside its overtaking call.
    let encodes: Vec<(RequestId, u64)> = events
        .iter()
        .filter_map(|e| match e {
            SchedEvent::PrefillChunk { request, encode_micros, .. } if *encode_micros > 0 => Some((*request, *encode_micros)),
            _ => None,
        })
        .collect();
    assert_eq!(encodes, waiters.iter().map(|&w| (w, 2_000_000)).collect::<Vec<_>>());
}

// ── Failures and cancels ────────────────────────────────────────────────────

#[test]
fn a_failed_overtaking_call_leaves_the_holder_untouched_and_counts_its_time() {
    let (mut sched, compute) = scheduler(0.5);
    let holder = sched.submit(input(tokens(1_000, 16), 2), RequestClass::Agent).unwrap();
    sched.advance();
    let short = sched.submit(input(tokens(2_000, 3), 3), RequestClass::Interactive).unwrap();
    compute.fail_prefill(short);
    let failed = sched.advance();
    assert_eq!(calls_from(&compute, 0).len(), 1, "the overtaking call failed");
    assert_eq!(sched.prefill_progress(holder), Some(4));
    assert_eq!(sched.request_state(holder), Some(RequestState::Prefilling));
    assert_eq!(sched.request_state(short), Some(RequestState::Admitted), "it waits again");

    let mut events = advance_until_done(&mut sched, short);
    events.extend(advance_until_done(&mut sched, holder));
    // The failed call's second counts against the share: the holder's chunk
    // comes before the retry.
    assert_eq!(
        calls_from(&compute, 0),
        vec![
            vec![(holder, 0, 4)],
            vec![(holder, 4, 4)],
            vec![(short, 0, 3)],
            vec![(holder, 8, 4)],
            vec![(holder, 12, 4)],
        ]
    );
    assert_eq!(compute.prefill_call_times()[1], CALL * 2, "a second went to the failed call");
    assert_eq!(emitted(&events, short).len(), 3);
    assert_eq!(emitted(&events, holder).len(), 2);
    // Each overtake spent share time, so each has its event, the failed one
    // saying so: 50 % of the holder's 1 s allowed 1 s, all spent; its 2 s
    // then allowed the retry's 1 s too.
    assert_eq!(overtake_events(&failed), vec![(holder, vec![short], 1_000_000, 0)]);
    assert_eq!(overtake_failures(&failed), vec![true], "its one call failed");
    assert_eq!(overtake_events(&events), vec![(holder, vec![short], 1_000_000, 0)]);
    assert_eq!(overtake_failures(&events), vec![false]);
}

#[test]
fn a_cancelled_overtaker_leaves_as_any_request() {
    let (mut sched, compute) = scheduler(0.5);
    let holder = sched.submit(input(tokens(1_000, 16), 2), RequestClass::Agent).unwrap();
    sched.advance();
    let short = sched.submit(input(tokens(2_000, 3), 100), RequestClass::Interactive).unwrap();
    sched.advance();
    assert_eq!(calls_from(&compute, 1), vec![vec![(short, 0, 3)]]);
    assert!(sched.cancel(short));
    let events = advance_until_done(&mut sched, holder);
    assert!(emitted(&events, short).is_empty(), "nothing after the cancel");
    assert_eq!(pattern(&compute, holder, 0), "HOHHH");
    advance_until_idle(&mut sched);
    assert_eq!(sched.kv_used_pages(), 0, "its pages went back");
}

#[test]
fn a_holder_that_leaves_ends_the_overtakes_against_it() {
    // Once the holder is cancelled, the waiters enter as one fresh batch, as
    // with nobody prefilling, rather than one overtake at a time.
    let (mut sched, compute) = scheduler(0.99);
    let holder = sched.submit(input(tokens(1_000, 16), 2), RequestClass::Agent).unwrap();
    sched.advance();
    let first = sched.submit(input(tokens(2_000, 3), 2), RequestClass::Interactive).unwrap();
    sched.advance();
    assert!(sched.cancel(holder));
    let second = sched.submit(input(tokens(3_000, 2), 2), RequestClass::Interactive).unwrap();
    let third = sched.submit(input(tokens(4_000, 2), 2), RequestClass::Interactive).unwrap();
    advance_until_idle(&mut sched);
    assert_eq!(
        calls_from(&compute, 0),
        vec![vec![(holder, 0, 4)], vec![(first, 0, 3)], vec![(second, 0, 2), (third, 0, 2)]]
    );
    assert_eq!(sched.kv_used_pages(), 0);
}

// ── What an overtaker leaves (GitHub #771) ──────────────────────────────────

/// The prefill chunk of the reuse tests: wide enough that a turn's whole
/// uncached tail fits one, so its reuse cuts fall inside the overtake.
const WIDE: u32 = 64;

/// A scheduler at a `WIDE`-token chunk, an overtake share of `share` and
/// `retained_slots` slots, over a mock whose calls take virtual time.
fn reuse_scheduler(share: f64, retained_slots: u32) -> (ConcreteScheduler, Arc<MockCompute>) {
    scheduler_with(SchedulerConfig {
        overtake_share: share,
        serving_chunk_tokens: WIDE,
        retained_slots,
        ..config()
    })
}

/// A holder of `chunks` whole chunks at `WIDE`.
fn long_prompt(chunks: u32) -> RequestInput {
    input(tokens(200_000, WIDE * chunks), 2)
}

/// One subagent of a burst: a 35-token system block starting at `block`, then
/// its own 25-token question and an opener at 57. A fresh request publishes
/// the retained block, chains the opener's page over it and captures at the
/// opener.
fn subagent(block: u32, query: u32) -> RequestInput {
    RequestInput {
        system_block_tokens: Some(35),
        ..turn([tokens(block, 35), tokens(query, 25)].concat(), 57)
    }
}

/// Each prefill job of `request`, as (start, tokens, publish point, capture
/// point).
fn jobs_of(compute: &MockCompute, request: RequestId) -> Vec<(u32, usize, Option<u32>, Option<u32>)> {
    compute
        .prefill_calls()
        .iter()
        .flatten()
        .filter(|job| job.request == request)
        .map(|job| {
            (
                job.start_position,
                job.tokens.len(),
                job.publish_prefix.map(|p| p.tokens),
                job.capture_checkpoint.map(|c| c.tokens),
            )
        })
        .collect()
}

/// The publishers of the prompt checkpoints retained on the device.
fn device_checkpoints(sched: &ConcreteScheduler) -> Vec<RequestId> {
    sched
        .checkpoint_pool()
        .entries()
        .iter()
        .filter(|e| e.tier == ReuseSource::Device)
        .map(|e| e.publisher)
        .collect()
}

#[test]
fn an_overtaker_captures_its_prompt_checkpoint_and_the_next_turn_claims_it() {
    let (mut sched, compute) = reuse_scheduler(0.9, 8);
    // Turn N, alone: it leaves its checkpoint at its opener, 37.
    sched.submit(turn(tokens(1, 40), 37), RequestClass::Interactive).unwrap();
    advance_until_idle(&mut sched);
    let from = compute.prefill_calls().len();

    let holder = sched.submit(long_prompt(8), RequestClass::Agent).unwrap();
    sched.advance();
    // Turn N+1: turn N to its opener, then the reply and the next message,
    // its own opener at 57.
    let n1 = sched.submit(turn([tokens(1, 37), tokens(500, 23)].concat(), 57), RequestClass::Interactive).unwrap();
    advance_until_done(&mut sched, n1);
    // From turn N's checkpoint, cut at its own opener's page and at its
    // opener, back to back before the holder's next chunk.
    assert_eq!(
        calls_from(&compute, from)[..5],
        [vec![(holder, 0, 64)], vec![(n1, 37, 11)], vec![(n1, 48, 9)], vec![(n1, 57, 3)], vec![(holder, 64, 64)]]
    );
    assert_eq!(jobs_of(&compute, n1).iter().filter_map(|job| job.3).collect::<Vec<_>>(), vec![57]);
    assert!(device_checkpoints(&sched).contains(&n1), "it left its checkpoint");

    // Turn N+2, while the holder still prefills: it claims turn N+1's
    // checkpoint, and overtakes again from there.
    assert!(sched.prefill_progress(holder).is_some_and(|p| p < WIDE * 8));
    let from = compute.prefill_calls().len();
    let next = [tokens(1, 37), tokens(500, 20), tokens(700, 13)].concat();
    let n2 = sched.submit(turn(next, 67), RequestClass::Interactive).unwrap();
    let events = advance_until_done(&mut sched, n2);
    let first = compute.prefill_calls()[from][0].clone();
    assert_eq!((first.request, first.start_position), (n2, 57), "its uncached tail starts at the checkpoint");
    assert_eq!(first.checkpoint.map(|c| (c.publisher, c.tokens, c.source)), Some((n1, 57, ReuseSource::Device)));
    assert!(events.iter().any(|e| matches!(
        e,
        SchedEvent::StateReused { request, source: ReuseSource::Device, tokens: 57, .. } if *request == n2
    )));
    let calls = jobs_of(&compute, n2).len();
    assert_eq!(pattern(&compute, holder, from)[..calls + 1], format!("{}H", "O".repeat(calls)), "it overtook");
}

#[test]
fn an_overtaker_publishes_at_its_reuse_boundaries_as_a_fresh_request_would() {
    // The same subagent, alone: the jobs a fresh request takes.
    let (mut alone, alone_compute) = reuse_scheduler(0.9, 8);
    let fresh = alone.submit(subagent(1, 500), RequestClass::Agent).unwrap();
    advance_until_idle(&mut alone);
    let fresh_jobs = jobs_of(&alone_compute, fresh);
    assert!(fresh_jobs.iter().any(|job| job.2 == Some(32)), "it publishes the block: {fresh_jobs:?}");

    let (mut sched, compute) = reuse_scheduler(0.9, 8);
    let holder = sched.submit(long_prompt(8), RequestClass::Agent).unwrap();
    sched.advance();
    let overtaker = sched.submit(subagent(1, 500), RequestClass::Agent).unwrap();
    advance_until_done(&mut sched, overtaker);
    assert_eq!(jobs_of(&compute, overtaker), fresh_jobs);
    let calls = fresh_jobs.len();
    assert_eq!(pattern(&compute, holder, 0)[..calls + 2], format!("H{}H", "O".repeat(calls)), "back to back");

    // The retained block outlives it: the burst's next subagent claims it.
    let sibling = sched.submit(subagent(1, 700), RequestClass::Agent).unwrap();
    let events = advance_until_done(&mut sched, sibling);
    assert!(events.iter().any(|e| matches!(
        e,
        SchedEvent::PrefixReused { request, tokens: 32, retained: true, .. } if *request == sibling
    )));
}

#[test]
fn every_call_of_an_overtake_counts_in_the_share() {
    // At 50%, overtakes may spend the holder's own time. The turn's three
    // calls spend three seconds against the holder's one: the holder's next
    // three chunks pay them back before the Agent's overtake starts. Its 25
    // tokens and the turn's 40 do not fit one call together; it publishes its
    // first page, so it takes two calls.
    let (mut sched, compute) = reuse_scheduler(0.5, 8);
    let holder = sched.submit(long_prompt(8), RequestClass::Agent).unwrap();
    sched.advance();
    let turn = sched.submit(turn(tokens(1, 40), 37), RequestClass::Interactive).unwrap();
    let short = sched.submit(input(tokens(10_000, 25), 2), RequestClass::Agent).unwrap();
    advance_until_idle(&mut sched);

    assert_eq!(pattern(&compute, holder, 0), "HOOOHHHOOHHHH");
    assert_eq!(overtakers(&compute, holder), vec![turn, turn, turn, short, short]);
}

#[test]
fn no_overtake_starts_between_the_calls_of_one() {
    // An Agent turn that arrived before an Interactive holder overtakes it.
    // A short prompt arriving after its first call waits for its last.
    let (mut sched, compute) = reuse_scheduler(0.9, 8);
    let first = sched.submit(turn(tokens(1, 40), 37), RequestClass::Agent).unwrap();
    let holder = sched.submit(long_prompt(8), RequestClass::Interactive).unwrap();
    sched.advance();
    assert_eq!(calls_from(&compute, 0), vec![vec![(holder, 0, 64)]], "the holder enters first");
    sched.advance();
    assert_eq!(calls_from(&compute, 1), vec![vec![(first, 0, 32)]], "the turn overtakes");
    let short = sched.submit(input(tokens(10_000, 3), 2), RequestClass::Interactive).unwrap();
    advance_until_idle(&mut sched);
    assert_eq!(
        calls_from(&compute, 0)[..6],
        [
            vec![(holder, 0, 64)],
            vec![(first, 0, 32)],
            vec![(first, 32, 5)],
            vec![(first, 37, 3)],
            vec![(short, 0, 3)],
            vec![(holder, 64, 64)],
        ]
    );
}

#[test]
fn the_calls_of_one_overtake_wait_out_the_decode_share_hold_with_no_holder_chunk_between() {
    // A lane decoding with the decode share at 50%: each of the turn's calls
    // holds the next for as long as it took, as a holder chunk does, and the
    // next prefill call is still the turn's.
    let (mut sched, compute) = scheduler_with(SchedulerConfig {
        overtake_share: 0.9,
        serving_chunk_tokens: WIDE,
        decode_share: 0.5,
        ..config()
    });
    let decoder = sched.submit(input(tokens(500, 3), 8_000), RequestClass::Interactive).unwrap();
    sched.advance();
    let from = compute.prefill_calls().len();
    let holder = sched.submit(long_prompt(4), RequestClass::Agent).unwrap();
    sched.advance();
    let turn = sched.submit(turn(tokens(1, 40), 37), RequestClass::Interactive).unwrap();
    advance_until_done(&mut sched, holder);
    assert_eq!(sched.request_state(decoder), Some(RequestState::Running), "it decoded throughout");

    assert_eq!(pattern(&compute, holder, from), "HOOOHHH");
    assert_eq!(jobs_of(&compute, turn).len(), 3);
    let times = compute.prefill_call_times();
    for pair in times[from..].windows(2) {
        assert!(pair[1] - pair[0] >= CALL * 2, "a call at {:?} inside the hold after {:?}", pair[1], pair[0]);
    }
}

#[test]
fn an_overtaker_cancelled_between_its_calls_ends_its_overtake() {
    let (mut sched, compute) = reuse_scheduler(0.9, 8);
    let holder = sched.submit(long_prompt(4), RequestClass::Agent).unwrap();
    sched.advance();
    let turn = sched.submit(turn(tokens(1, 40), 37), RequestClass::Interactive).unwrap();
    sched.advance();
    assert_eq!(calls_from(&compute, 1), vec![vec![(turn, 0, 32)]]);
    assert!(sched.cancel(turn));
    // The holder's next chunk follows, and the next overtake is another's.
    let short = sched.submit(input(tokens(10_000, 3), 2), RequestClass::Interactive).unwrap();
    let events = advance_until_idle(&mut sched);
    // Each its one event: the cancelled turn's with its one call. At 90 %
    // the holder's 1 s allows 9 s.
    assert_eq!(
        overtake_events(&events),
        vec![(holder, vec![turn], 1_000_000, 8_000_000), (holder, vec![short], 1_000_000, 7_000_000)]
    );
    assert_eq!(
        calls_from(&compute, 0),
        vec![
            vec![(holder, 0, 64)],
            vec![(turn, 0, 32)],
            vec![(short, 0, 3)],
            vec![(holder, 64, 64)],
            vec![(holder, 128, 64)],
            vec![(holder, 192, 64)],
        ]
    );
    assert_eq!(sched.kv_used_pages(), 0, "its pages went back");
}

#[test]
fn a_failed_remainder_call_ends_its_overtake_and_the_holder_resumes_at_its_offset() {
    // The turn's second call fails: having no claim to rebuild its sequence
    // from past its first, it ends as any prefill that fails there does, and
    // the holder's next chunk follows.
    let (mut sched, compute) = reuse_scheduler(0.9, 8);
    let holder = sched.submit(long_prompt(4), RequestClass::Agent).unwrap();
    sched.advance();
    let turn = sched.submit(turn(tokens(1, 40), 37), RequestClass::Interactive).unwrap();
    sched.advance();
    assert_eq!(calls_from(&compute, 1), vec![vec![(turn, 0, 32)]]);
    compute.fail_prefill(turn);
    let events = sched.advance();
    assert_eq!(sched.request_state(turn), Some(RequestState::Done));
    assert_eq!(sched.prefill_progress(holder), Some(WIDE), "untouched");
    // Its one event, with both calls' time, the failed one's included, and
    // saying it failed.
    assert_eq!(overtake_events(&events), vec![(holder, vec![turn], 2_000_000, 7_000_000)]);
    assert_eq!(overtake_failures(&events), vec![true]);
    advance_until_idle(&mut sched);
    assert_eq!(pattern(&compute, holder, 0), "HOHHH");
    assert_eq!(sched.kv_used_pages(), 0);
}

#[test]
fn with_no_free_retained_slot_an_overtakers_capture_gives_up_the_lowest_ranked_retained_state() {
    // Four slots, full: an Interactive turn's prefix and checkpoint, then an
    // Agent turn's. The overtaker's publish and capture give the Agent's up,
    // to KV-RAM, as any capture would; no live sequence moves for them.
    let (mut sched, compute) = reuse_scheduler(0.9, 4);
    let interactive = sched.submit(turn(tokens(1, 40), 37), RequestClass::Interactive).unwrap();
    advance_until_idle(&mut sched);
    let agent = sched.submit(turn(tokens(1_000, 40), 37), RequestClass::Agent).unwrap();
    advance_until_idle(&mut sched);
    assert_eq!(sched.retained_slots_in_use(), 4, "full");
    let decoder = sched.submit(input(tokens(5_000, 3), 1_000), RequestClass::Agent).unwrap();
    while sched.request_state(decoder) != Some(RequestState::Running) {
        sched.advance();
    }
    let from = compute.prefill_calls().len();
    let holder = sched.submit(long_prompt(8), RequestClass::Agent).unwrap();
    sched.advance();
    let overtaker = sched.submit(turn(tokens(2_000, 40), 37), RequestClass::Interactive).unwrap();
    let mut events = Vec::new();
    while sched.prefill_progress(overtaker).is_some_and(|p| p < 40) {
        events.extend(sched.advance());
    }

    assert_eq!(pattern(&compute, holder, from), "HOOO");
    assert_eq!(jobs_of(&compute, overtaker), vec![(0, 32, Some(32), None), (32, 5, None, Some(37)), (37, 3, None, None)]);
    assert_eq!(compute.spilled_checkpoints(), vec![agent], "spilled to KV-RAM");
    assert_eq!(device_checkpoints(&sched), vec![interactive, overtaker]);
    assert!(!anything_moved(&events));
    assert_eq!(sched.request_state(decoder), Some(RequestState::Running));
    assert_eq!(sched.prefill_progress(holder), Some(WIDE));
}

#[test]
fn an_overtakers_capture_with_nothing_to_give_up_is_skipped_and_its_prefill_runs_uncut() {
    // One slot: its publish takes it, and its capture finds nothing to give
    // up, the prefix under it being its own and live.
    let (mut sched, compute) = reuse_scheduler(0.9, 1);
    let holder = sched.submit(long_prompt(4), RequestClass::Agent).unwrap();
    sched.advance();
    let overtaker = sched.submit(turn(tokens(1, 40), 37), RequestClass::Interactive).unwrap();
    let events = advance_until_done(&mut sched, overtaker);

    assert_eq!(jobs_of(&compute, overtaker), vec![(0, 32, Some(32), None), (32, 8, None, None)]);
    assert_eq!(pattern(&compute, holder, 0)[..4], *"HOOH");
    assert!(events.iter().any(|e| matches!(
        e,
        SchedEvent::RetainedSlotSkipped { request, skip: RetainedSkip::CaptureNoSlot, .. } if *request == overtaker
    )));
    assert!(!anything_moved(&events));
}

/// What the scheduler reported of `request`'s queue for the prefill lane, each
/// change in order (GitHub #770).
fn queue_log(events: &[SchedEvent], request: RequestId) -> Vec<PrefillQueue> {
    events
        .iter()
        .filter_map(|e| match e {
            SchedEvent::PrefillQueue { request: r, queue } if *r == request => Some(*queue),
            _ => None,
        })
        .collect()
}

/// The last of them: what `request`'s line in the request log says.
fn queue_of(events: &[SchedEvent], request: RequestId) -> PrefillQueue {
    queue_log(events, request).last().copied().unwrap_or_default()
}

fn queue(wait_micros: Option<u64>, overtook: bool, passed: u32) -> PrefillQueue {
    PrefillQueue { wait_micros, overtook, passed }
}

#[test]
fn every_request_reports_its_queue_time_with_the_share_at_0_too() {
    // GitHub #770: submitted at 1 s, the short prompt's first call starts
    // once the holder's three more chunks and the decode rounds between are through.
    let (mut sched, _compute) = scheduler(0.0);
    let holder = sched.submit(input(tokens(1_000, 16), 2), RequestClass::Agent).unwrap();
    let first = sched.advance();
    let short = sched.submit(input(tokens(2_000, 3), 3), RequestClass::Interactive).unwrap();
    let mut events = first;
    events.extend(advance_until_done(&mut sched, short));
    events.extend(advance_until_done(&mut sched, holder));

    assert_eq!(queue_log(&events, short), vec![queue(Some(3_010_000), false, 0)]);
    assert_eq!(
        queue_log(&events, holder),
        vec![queue(Some(0), false, 0)],
        "the holder's first call is at once, and its later chunks change nothing"
    );
}

#[test]
fn an_overtaker_logs_that_it_overtook_and_a_request_passed_logs_how_often() {
    let (mut sched, _compute) = scheduler(0.99);
    let holder = sched.submit(input(tokens(1_000, 16), 2), RequestClass::Agent).unwrap();
    let mut events = sched.advance();
    // Too many tokens together for one call: they overtake one at a time.
    let agent = sched.submit(input(tokens(2_000, 3), 2), RequestClass::Agent).unwrap();
    let chat = sched.submit(input(tokens(3_000, 2), 2), RequestClass::Interactive).unwrap();
    events.extend(advance_until_done(&mut sched, holder));
    events.extend(advance_until_done(&mut sched, agent));

    // The chat goes first and passes the agent, which arrived before it; it
    // is queued 0 s, the agent 1.01 s (the chat's call and a decode round).
    assert_eq!(queue_log(&events, chat), vec![queue(Some(0), true, 0)]);
    assert_eq!(queue_log(&events, agent), vec![queue(None, false, 1), queue(Some(1_010_000), true, 1)]);
    assert_eq!(queue_log(&events, holder), vec![queue(Some(0), false, 0)]);
}

#[test]
fn a_waiter_passed_twice_then_cancelled_reports_both_passes_and_no_wait() {
    // A1 is passed by I2 and by I3, which rank before it and do not fit one
    // call together, and is cancelled before its turn: no prefill call of it
    // ever ran, so what it reports comes from the passes alone.
    let (mut sched, compute) = scheduler(0.99);
    let holder = sched.submit(input(tokens(1_000, 4 * 10), 2), RequestClass::Agent).unwrap();
    let mut events = sched.advance();
    let a1 = sched.submit(input(tokens(10_000, 3), 2), RequestClass::Agent).unwrap();
    sched.submit(input(tokens(12_000, 3), 2), RequestClass::Interactive).unwrap();
    sched.submit(input(tokens(13_000, 3), 2), RequestClass::Interactive).unwrap();
    events.extend(sched.advance());
    events.extend(sched.advance());
    assert!(sched.cancel(a1));
    events.extend(advance_until_done(&mut sched, holder));

    assert!(compute.prefill_calls().iter().flatten().all(|job| job.request != a1), "it never ran");
    assert_eq!(queue_log(&events, a1), vec![queue(None, false, 1), queue(None, false, 2)]);
}

#[test]
fn the_queue_time_runs_to_the_start_of_the_first_prefill_call_even_one_that_fails() {
    // Submitted at 1 s, the short prompt overtakes at once and its call
    // fails; it lands after the holder's next chunk, at 3 s. Its wait is the
    // time to the call that failed.
    let (mut sched, compute) = scheduler(0.5);
    let holder = sched.submit(input(tokens(1_000, 16), 2), RequestClass::Agent).unwrap();
    let mut events = sched.advance();
    let short = sched.submit(input(tokens(2_000, 3), 3), RequestClass::Interactive).unwrap();
    compute.fail_prefill(short);
    events.extend(advance_until_done(&mut sched, short));
    events.extend(advance_until_done(&mut sched, holder));

    assert_eq!(pattern(&compute, holder, 0), "HHOHH", "the failed call left no trace, then it landed");
    assert_eq!(compute.prefill_call_times()[2], CALL * 3, "it landed at 3 s");
    assert_eq!(queue_log(&events, short), vec![queue(Some(0), true, 0)]);
}

fn overtake_events(events: &[SchedEvent]) -> Vec<(RequestId, Vec<RequestId>, u64, i64)> {
    events
        .iter()
        .filter_map(|e| match e {
            SchedEvent::Overtake { holder, members, call_micros, balance_micros, .. } => {
                Some((*holder, members.clone(), *call_micros, *balance_micros))
            }
            _ => None,
        })
        .collect()
}

/// Whether each overtake event of `events` says the overtake ended on a
/// failed call (GitHub #770).
fn overtake_failures(events: &[SchedEvent]) -> Vec<bool> {
    events
        .iter()
        .filter_map(|e| match e {
            SchedEvent::Overtake { failed, .. } => Some(*failed),
            _ => None,
        })
        .collect()
}

#[test]
fn one_event_per_overtake_names_the_holder_the_members_the_call_time_and_the_balance() {
    // Share 60 %: after the holder's 1 s chunk the share allows 1.5 s; the
    // overtake's call takes 1 s, which leaves 0.5 s.
    let (mut sched, _compute) = scheduler(0.6);
    let holder = sched.submit(input(tokens(1_000, 16), 2), RequestClass::Agent).unwrap();
    let mut events = sched.advance();
    let short = sched.submit(input(tokens(2_000, 3), 2), RequestClass::Interactive).unwrap();
    events.extend(advance_until_done(&mut sched, holder));
    events.extend(advance_until_done(&mut sched, short));

    assert_eq!(overtake_events(&events), vec![(holder, vec![short], 1_000_000, 500_000)]);
}

#[test]
fn a_server_with_the_share_at_0_reports_no_overtake() {
    let (mut sched, _compute) = scheduler(0.0);
    let holder = sched.submit(input(tokens(1_000, 16), 2), RequestClass::Agent).unwrap();
    sched.advance();
    sched.submit(input(tokens(2_000, 3), 3), RequestClass::Interactive).unwrap();
    let events = advance_until_done(&mut sched, holder);
    assert!(overtake_events(&events).is_empty());
}

#[test]
fn an_overtake_of_several_calls_is_one_event_after_its_last_with_their_whole_time() {
    // GitHub #771: share 90 %, so after the holder's 1 s chunk the share
    // allows 9 s; the turn's three calls take 3 s, which leaves 6 s.
    let (mut sched, _compute) = reuse_scheduler(0.9, 8);
    let holder = sched.submit(long_prompt(4), RequestClass::Agent).unwrap();
    let mut events = sched.advance();
    let turn = sched.submit(turn(tokens(1, 40), 37), RequestClass::Interactive).unwrap();
    events.extend(advance_until_done(&mut sched, turn));
    events.extend(advance_until_done(&mut sched, holder));

    assert_eq!(overtake_events(&events), vec![(holder, vec![turn], 3_000_000, 6_000_000)]);
    let at = |pred: &dyn Fn(&SchedEvent) -> bool| events.iter().position(|e| pred(e)).unwrap();
    let event = at(&|e| matches!(e, SchedEvent::Overtake { .. }));
    let last_call =
        events.iter().rposition(|e| matches!(e, SchedEvent::PrefillChunk { request, .. } if *request == turn)).unwrap();
    let holder_next =
        at(&|e| matches!(e, SchedEvent::PrefillChunk { request, prefilled_tokens, .. } if *request == holder && *prefilled_tokens > WIDE));
    assert!(last_call < event && event < holder_next, "after its last call, before the holder's next chunk");
    assert_eq!(queue_log(&events, turn), vec![queue(Some(0), true, 0)], "it overtook from its first call on");
}

// ── KV-disk (GitHub #775) ───────────────────────────────────────────────────

/// A scheduler at `share` over a fake disk of `disk`'s shape, with KV-RAM of
/// one blob and a disk of eight files, as the KV-disk suite has it.
fn on_disk(share: f64, disk: FakeDisk) -> (ConcreteScheduler, Arc<MockCompute>) {
    let config = SchedulerConfig {
        overtake_share: share,
        kv_disk_capacity_bytes: 8 * disk_file_bytes(1),
        kv_disk_restore_floor_tokens: 1024,
        ..tight(1)
    };
    quick(config, MockCompute::new().with_disk(disk))
}

/// A disk whose every transfer lands `advances` advances after it started.
fn disk_of(advances: u32) -> FakeDisk {
    FakeDisk {
        advances_per_window: advances,
        ..FakeDisk::with_room(1 << 30)
    }
}

/// A conversation's turn of 1,200 tokens whose checkpoint, at 1,150, went to
/// the disk: KV-RAM holds one blob, and a second conversation's checkpoint
/// pushes the first's on.
fn checkpoint_on_disk(sched: &mut ConcreteScheduler) {
    for (start, pressure) in [(1, 100_000), (20_000, 300_000)] {
        sched.submit(turn(tokens(start, 1200), 1150), RequestClass::Interactive).unwrap();
        advance_until_idle(sched);
        sched.submit(whole_pool(pressure), RequestClass::Interactive).unwrap();
        advance_until_idle(sched);
    }
    assert!(on_the_disk(sched), "the turn's checkpoint is on the disk");
}

fn on_the_disk(sched: &ConcreteScheduler) -> bool {
    sched.checkpoint_pool().entries().iter().any(|e| e.tier == ReuseSource::Disk && e.tokens == 1150)
}

/// Its next turn: the history up to the opener, then three new tokens; 73
/// pages with the two it generates.
fn next_turn_on_disk() -> RequestInput {
    input([tokens(1, 1150), tokens(50_000, 3)].concat(), 2)
}

#[test]
fn a_waiter_whose_claim_is_on_kv_disk_restores_while_the_holder_prefills_and_overtakes_once_landed() {
    let (mut sched, compute) = on_disk(0.5, FakeDisk::with_room(1 << 30));
    checkpoint_on_disk(&mut sched);
    let from = compute.prefill_calls().len();
    let holder = sched.submit(input(tokens(200_000, 16), 2), RequestClass::Agent).unwrap();
    let mut events = sched.advance();
    let waiter = sched.submit(next_turn_on_disk(), RequestClass::Interactive).unwrap();
    let used = sched.kv_used_pages();

    // At the holder's next chunk boundary its restore starts, holding its
    // whole bound, and the holder's chunk runs beside it.
    events.extend(sched.advance());
    assert!(sched.in_transfer(waiter), "its checkpoint is on its way back from the disk");
    assert_eq!(sched.kv_used_pages(), used + 73, "its room is held while it restores");
    assert_eq!(calls_from(&compute, from + 1), vec![vec![(holder, 4, 4)]]);

    // Landed, it overtakes at the next one, from the sequence its restore
    // built.
    let landed = sched.advance();
    assert_eq!(reused(&landed, waiter), vec![(ReuseSource::Disk, 1150)]);
    assert_eq!(calls_from(&compute, from + 2), vec![vec![(waiter, 1150, 3)]]);
    assert_eq!(claims_of(&compute, waiter), vec![(1150, None)]);
    events.extend(landed);

    events.extend(advance_until_idle(&mut sched));
    assert_eq!(
        calls_from(&compute, from),
        vec![
            vec![(holder, 0, 4)],
            vec![(holder, 4, 4)],
            vec![(waiter, 1150, 3)],
            vec![(holder, 8, 4)],
            vec![(holder, 12, 4)],
        ]
    );
    assert!(queue_of(&events, waiter).overtook);
    assert_eq!(emitted(&events, waiter).len(), 2);
    assert_eq!(compute.disk_restores().len(), 1, "one restore");
}

#[test]
fn with_the_share_at_0_a_kv_disk_claim_comes_back_only_after_the_holder() {
    let (mut sched, compute) = on_disk(0.0, FakeDisk::with_room(1 << 30));
    checkpoint_on_disk(&mut sched);
    let from = compute.prefill_calls().len();
    let holder = sched.submit(input(tokens(200_000, 16), 2), RequestClass::Agent).unwrap();
    sched.advance();
    let waiter = sched.submit(next_turn_on_disk(), RequestClass::Interactive).unwrap();
    while sched.prefill_progress(holder).is_some_and(|p| p < 16) {
        sched.advance();
        assert!(!sched.disk_busy() && !sched.in_transfer(waiter), "nothing comes off the disk for it yet");
    }
    advance_until_idle(&mut sched);
    assert_eq!(pattern(&compute, holder, from), "HHHHO");
    assert_eq!(calls_from(&compute, from + 4), vec![vec![(waiter, 1150, 3)]], "its claim, from the disk, left it three tokens");
}

#[test]
fn a_kv_disk_restore_beside_the_holder_leaves_the_room_a_waiter_ranked_above_it_needs() {
    // A waits for the holder, too long to overtake: its 13 pages and the
    // claimant's 73 never fit the pool together. Were the claimant's restore
    // to start beside the holder, landing after it, A could never enter, nor
    // the claimant behind it.
    let (mut sched, compute) = on_disk(0.5, disk_of(8));
    checkpoint_on_disk(&mut sched);
    let from = compute.prefill_calls().len();
    let holder = sched.submit(input(tokens(200_000, 16), 2), RequestClass::Agent).unwrap();
    sched.advance();
    let above = sched.submit(input(tokens(300_000, 200), 2), RequestClass::Interactive).unwrap();
    let waiter = sched.submit(next_turn_on_disk(), RequestClass::Interactive).unwrap();
    while sched.prefill_progress(holder).is_some_and(|p| p < 16) {
        sched.advance();
        assert!(!sched.in_transfer(waiter), "nothing comes off the disk ahead of A");
    }
    let mut advances = 0;
    let mut events = Vec::new();
    while !sched.is_idle() {
        events.extend(sched.advance());
        advances += 1;
        assert!(advances < 10_000, "the scheduler never went idle");
    }
    assert_eq!(pattern(&compute, holder, from)[..4].to_string(), "HHHH");
    assert_eq!(sched.request_state(above), Some(RequestState::Done));
    assert_eq!(reused(&events, waiter), vec![(ReuseSource::Disk, 1150)], "it came back from the disk after A");
}

#[test]
fn the_share_counts_the_overtaking_call_and_not_the_restore_beside_the_holder() {
    // At 25 % overtakes may spend a third of the holder's time. The restore
    // runs over the holder's second to fourth chunks and lands at the fifth
    // boundary: had its three chunks' time counted, it would be past the
    // share there. Its overtake spends its one call, 1 ms of the 4/3 ms.
    let (mut sched, compute) = on_disk(0.25, disk_of(3));
    checkpoint_on_disk(&mut sched);
    let from = compute.prefill_calls().len();
    let holder = sched.submit(input(tokens(200_000, 4 * 10), 2), RequestClass::Agent).unwrap();
    let mut events = sched.advance();
    let waiter = sched.submit(next_turn_on_disk(), RequestClass::Interactive).unwrap();
    events.extend(advance_until_idle(&mut sched));

    assert_eq!(pattern(&compute, holder, from), "HHHHOHHHHHH");
    assert_eq!(calls_from(&compute, from + 4)[0], vec![(waiter, 1150, 3)]);
    assert_eq!(overtake_events(&events), vec![(holder, vec![waiter], 1_000, 333)]);
}

#[test]
fn a_kv_disk_claim_comes_back_beside_the_holder_only_while_the_disk_is_idle() {
    // KV-RAM holds one blob, and a device checkpoint that finds it full sends
    // the one there to the disk and is given up. Four short conversations:
    // B's checkpoint sends A's to the disk, C's goes to KV-RAM, and D's sends
    // C's to the disk, eight advances of writing, for a request needing the
    // whole pool, cancelled once it entered. The holder starts while that
    // write is under way: A's next turn, its claim on the disk, starts coming
    // back only once the write is done, never two transfers at once.
    let config = SchedulerConfig {
        overtake_share: 0.5,
        kv_disk_capacity_bytes: 8 * disk_file_bytes(1),
        kv_disk_restore_floor_tokens: 16,
        ..tight(1)
    };
    let (mut sched, compute) = quick(config, MockCompute::new().with_disk(disk_of(8)));
    for (start, pressure) in [(1, 100_000), (20_000, 300_000), (40_000, 500_000)] {
        sched.submit(turn(tokens(start, 70), 66), RequestClass::Interactive).unwrap();
        advance_until_idle(&mut sched);
        sched.submit(whole_pool(pressure), RequestClass::Interactive).unwrap();
        advance_until_idle(&mut sched);
    }
    let a = DiskBlob::Checkpoint(0);
    assert_eq!(compute.disk_files().keys().copied().collect::<Vec<_>>(), vec![a], "A's checkpoint is on the disk");
    sched.submit(turn(tokens(60_000, 70), 66), RequestClass::Interactive).unwrap();
    advance_until_idle(&mut sched);
    let pressure = sched.submit(whole_pool(700_000), RequestClass::Interactive).unwrap();
    sched.advance();
    assert_eq!(compute.disk_transfers(), 1, "C's checkpoint is on its way to the disk");
    assert!(sched.cancel(pressure));

    let holder = sched.submit(input(tokens(200_000, 4 * 24), 2), RequestClass::Agent).unwrap();
    sched.advance();
    let waiter = sched.submit(input([tokens(1, 66), tokens(80_000, 3)].concat(), 2), RequestClass::Interactive).unwrap();
    let mut events = Vec::new();
    let mut restored_beside = false;
    while sched.prefill_progress(holder).is_some_and(|p| p < 4 * 24) {
        events.extend(sched.advance());
        assert!(compute.disk_transfers() <= 1, "one transfer at a time");
        restored_beside |= sched.in_transfer(waiter);
    }
    events.extend(advance_until_idle(&mut sched));
    assert!(restored_beside, "its restore started beside the holder once the write was done");
    assert_eq!(compute.disk_restores(), vec![a]);
    assert_eq!(reused(&events, waiter), vec![(ReuseSource::Disk, 66)]);
    assert!(queue_of(&events, waiter).overtook, "and it overtook once landed");
}

#[test]
fn a_kv_disk_claimant_whose_holder_finishes_first_enters_as_any_request() {
    let (mut sched, compute) = on_disk(0.5, disk_of(8));
    checkpoint_on_disk(&mut sched);
    let from = compute.prefill_calls().len();
    let holder = sched.submit(input(tokens(200_000, 16), 2), RequestClass::Agent).unwrap();
    sched.advance();
    let waiter = sched.submit(next_turn_on_disk(), RequestClass::Interactive).unwrap();
    sched.advance();
    assert!(sched.in_transfer(waiter), "its restore started beside the holder's prefill");

    let events = advance_until_idle(&mut sched);
    assert_eq!(pattern(&compute, holder, from), "HHHHO", "the holder's prefill ended before it landed");
    assert_eq!(calls_from(&compute, from + 4), vec![vec![(waiter, 1150, 3)]]);
    assert_eq!(reused(&events, waiter), vec![(ReuseSource::Disk, 1150)]);
    assert!(!queue_of(&events, waiter).overtook, "it did not overtake");
    assert_eq!(compute.disk_restores().len(), 1);
}

/// The holder's four chunks, each from where the one before stopped.
fn holder_untouched(holder: RequestId) -> Vec<Vec<(RequestId, u32, usize)>> {
    (0..4).map(|n| vec![(holder, 4 * n, 4)]).collect()
}

#[test]
fn a_kv_disk_restore_that_fails_beside_the_holder_leaves_it_untouched_and_its_request_prefills() {
    let (mut sched, compute) = on_disk(0.5, FakeDisk::with_room(1 << 30));
    checkpoint_on_disk(&mut sched);
    let file = *compute.disk_files().keys().find(|blob| matches!(blob, DiskBlob::Checkpoint(_))).unwrap();
    compute.corrupt_disk_file(file);
    let from = compute.prefill_calls().len();
    let holder = sched.submit(input(tokens(200_000, 16), 2), RequestClass::Agent).unwrap();
    let mut events = sched.advance();
    let waiter = sched.submit(next_turn_on_disk(), RequestClass::Interactive).unwrap();
    events.extend(sched.advance());
    assert!(sched.in_transfer(waiter));
    events.extend(advance_until_idle(&mut sched));

    assert!(events.iter().any(|e| matches!(e, SchedEvent::DiskFailure { op: DiskOp::Read })));
    assert!(!on_the_disk(&sched), "the refused checkpoint is discarded");
    assert!(reused(&events, waiter).is_empty(), "nothing was restored");
    let calls = calls_from(&compute, from);
    assert_eq!(calls[..4], holder_untouched(holder));
    // Then, as any claimant whose restore failed, it prefills its whole
    // prompt.
    assert_eq!(calls[4], vec![(waiter, 0, 4)]);
    assert!(calls[4..].iter().flatten().all(|job| job.0 == waiter));
    assert_eq!(calls[4..].iter().flatten().map(|job| job.2).sum::<usize>(), 1153);
    assert_eq!(sched.request_state(waiter), Some(RequestState::Done));
}

#[test]
fn a_kv_disk_claimant_cancelled_mid_restore_leaves_the_holder_untouched() {
    let (mut sched, compute) = on_disk(0.5, disk_of(8));
    checkpoint_on_disk(&mut sched);
    let from = compute.prefill_calls().len();
    let holder = sched.submit(input(tokens(200_000, 16), 2), RequestClass::Agent).unwrap();
    sched.advance();
    let waiter = sched.submit(next_turn_on_disk(), RequestClass::Interactive).unwrap();
    let used = sched.kv_used_pages();
    sched.advance();
    assert!(sched.in_transfer(waiter));

    assert!(sched.cancel(waiter));
    sched.advance();
    assert_eq!(sched.request_state(waiter), Some(RequestState::Done));
    assert_eq!(compute.disk_transfers(), 0, "its restore is abandoned");
    assert!(!sched.disk_busy());
    assert_eq!(sched.kv_used_pages(), used, "its room went back");
    assert!(on_the_disk(&sched), "the retained file stays");
    let events = advance_until_idle(&mut sched);
    assert!(emitted(&events, waiter).is_empty());
    assert_eq!(calls_from(&compute, from), holder_untouched(holder));
}

#[test]
fn a_moved_live_sequence_waiting_to_come_back_keeps_the_disk_channel() {
    // The Agent's 80 pages left the device for the holder's 2, and wait for
    // 80 free; the claimant's 73 fit in the 79 there are, and the Agent ranks
    // below it.
    let (mut sched, compute) = on_disk(0.5, FakeDisk::with_room(1 << 30));
    checkpoint_on_disk(&mut sched);
    let agent = sched.submit(input(tokens(400_000, 4), 1270), RequestClass::Agent).unwrap();
    while sched.request_state(agent) != Some(RequestState::Running) {
        sched.advance();
    }
    let from = compute.prefill_calls().len();
    let holder = sched.submit(input(tokens(200_000, 16), 2), RequestClass::Interactive).unwrap();
    sched.advance();
    let waiter = sched.submit(next_turn_on_disk(), RequestClass::Interactive).unwrap();
    let checkpoint_restores =
        |compute: &MockCompute| compute.disk_restores().iter().filter(|b| matches!(b, DiskBlob::Checkpoint(_))).count();
    while sched.prefill_progress(holder).is_some_and(|p| p < 16) {
        sched.advance();
        assert_eq!(sched.request_state(agent), Some(RequestState::Evicted));
        assert_eq!(checkpoint_restores(&compute), 0, "no restore starts ahead of the Agent's");
    }
    assert_eq!(pattern(&compute, holder, from), "HHHH");

    // Then it enters as it would have, outranking the Agent.
    let events = advance_until_idle(&mut sched);
    assert_eq!(reused(&events, waiter), vec![(ReuseSource::Disk, 1150)]);
    assert!(!queue_of(&events, waiter).overtook, "it did not overtake");
}

#[test]
fn a_kv_disk_claimant_with_no_room_beside_the_device_s_retained_state_restores_only_after_the_holder() {
    // Beside the holder's 2 pages and another turn's checkpoint of 16 there
    // are 63 free of the claimant's 73; giving the checkpoint up would make
    // room, which a restore beside the holder never does.
    let (mut sched, compute) = on_disk(0.5, FakeDisk::with_room(1 << 30));
    checkpoint_on_disk(&mut sched);
    sched.submit(turn(tokens(500_000, 246), 242), RequestClass::Interactive).unwrap();
    advance_until_idle(&mut sched);
    assert_eq!(sched.kv_used_pages(), 16);
    let from = compute.prefill_calls().len();
    let holder = sched.submit(input(tokens(200_000, 16), 2), RequestClass::Agent).unwrap();
    sched.advance();
    let waiter = sched.submit(next_turn_on_disk(), RequestClass::Interactive).unwrap();
    let mut events = Vec::new();
    while sched.prefill_progress(holder).is_some_and(|p| p < 16) {
        events.extend(sched.advance());
        assert!(!sched.in_transfer(waiter), "nothing comes off the disk for it yet");
    }
    assert!(!anything_given_up(&events), "{events:?}");
    assert_eq!(sched.kv_used_pages(), 18, "the checkpoint stayed beside the holder");
    assert_eq!(sched.prefill_progress(waiter), Some(0), "it claimed nothing");

    let events = advance_until_idle(&mut sched);
    assert_eq!(pattern(&compute, holder, from), "HHHHO");
    assert_eq!(reused(&events, waiter), vec![(ReuseSource::Disk, 1150)], "then it came back as before");
}

#[test]
fn a_kv_disk_claimant_too_long_for_one_call_restores_only_after_the_holder() {
    let (mut sched, compute) = on_disk(0.5, FakeDisk::with_room(1 << 30));
    checkpoint_on_disk(&mut sched);
    let from = compute.prefill_calls().len();
    let holder = sched.submit(input(tokens(200_000, 16), 2), RequestClass::Agent).unwrap();
    sched.advance();
    let five_new = input([tokens(1, 1150), tokens(50_000, 5)].concat(), 2);
    let waiter = sched.submit(five_new, RequestClass::Interactive).unwrap();
    while sched.prefill_progress(holder).is_some_and(|p| p < 16) {
        sched.advance();
        assert!(!sched.in_transfer(waiter), "nothing comes off the disk for it yet");
    }
    advance_until_idle(&mut sched);
    assert_eq!(pattern(&compute, holder, from), "HHHHOO");
    assert_eq!(calls_from(&compute, from + 4), vec![vec![(waiter, 1150, 4)], vec![(waiter, 1154, 1)]]);
}

#[test]
fn a_second_kv_disk_claimant_restores_once_the_first_landed() {
    // Short turns, the disk's floor below them. KV-RAM holds one checkpoint
    // and takes no second while the first is on its way to the disk, so the
    // first and the third conversations' checkpoints, at 30, end there.
    let config = SchedulerConfig {
        overtake_share: 0.5,
        kv_disk_capacity_bytes: 8 * disk_file_bytes(1),
        kv_disk_restore_floor_tokens: 16,
        ..tight(1)
    };
    let (mut sched, compute) = quick(config, MockCompute::new().with_disk(FakeDisk::with_room(1 << 30)));
    for (n, start) in [1, 10_000, 20_000, 30_000].into_iter().enumerate() {
        sched.submit(turn(tokens(start, 40), 30), RequestClass::Interactive).unwrap();
        advance_until_idle(&mut sched);
        sched.submit(whole_pool(100_000 + 10_000 * n as u32), RequestClass::Interactive).unwrap();
        advance_until_idle(&mut sched);
    }
    let on_disk = sched.checkpoint_pool().entries().iter().filter(|e| e.tier == ReuseSource::Disk && e.tokens == 30).count();
    assert_eq!(on_disk, 2);
    let from = compute.prefill_calls().len();
    let holder = sched.submit(input(tokens(200_000, 16), 2), RequestClass::Agent).unwrap();
    let mut events = sched.advance();
    let next = |start: u32| input([tokens(start, 30), tokens(start + 50_000, 3)].concat(), 2);
    let first = sched.submit(next(1), RequestClass::Interactive).unwrap();
    let second = sched.submit(next(20_000), RequestClass::Interactive).unwrap();

    // One restore at a time: the second starts at the boundary where the
    // first, landed, overtakes, and overtakes in turn once it landed.
    let mut advances = 0;
    while !sched.is_idle() {
        events.extend(sched.advance());
        assert!(compute.disk_transfers() <= 1, "one transfer at a time");
        advances += 1;
        assert!(advances < 10_000);
    }
    assert_eq!(pattern(&compute, holder, from), "HHOOHH");
    assert_eq!(calls_from(&compute, from + 2)[..2], [vec![(first, 30, 3)], vec![(second, 30, 3)]]);
    assert_eq!(reused(&events, first), vec![(ReuseSource::Disk, 30)]);
    assert_eq!(reused(&events, second), vec![(ReuseSource::Disk, 30)]);
    assert_eq!(compute.disk_restores().len(), 2);
    // Not passed while its state was on the disk: it could not have overtaken.
    let second_queue = queue_of(&events, second);
    assert_eq!((second_queue.overtook, second_queue.passed), (true, 0));
}

/// A prefill job as (start, tokens, publishes, captures).
type CutJob = (u32, usize, bool, bool);

/// The next turn on the disk with four new tokens and its own opener at
/// 1,153, past the page that ends at 1,152, submitted while a holder
/// prefills, at `share`: the holder's pattern, the holder's jobs, and the
/// waiter's jobs.
fn kv_disk_claimant_with_an_opener(share: f64) -> (String, Vec<(u32, usize)>, Vec<CutJob>) {
    let (mut sched, compute) = on_disk(share, FakeDisk::with_room(1 << 30));
    checkpoint_on_disk(&mut sched);
    let from = compute.prefill_calls().len();
    let holder = sched.submit(input(tokens(200_000, 16), 2), RequestClass::Agent).unwrap();
    sched.advance();
    let waiter = sched.submit(turn([tokens(1, 1150), tokens(50_000, 4)].concat(), 1153), RequestClass::Interactive).unwrap();
    advance_until_idle(&mut sched);
    let jobs = |request: RequestId| compute.prefill_calls()[from..].iter().flatten().filter(|job| job.request == request).cloned().collect::<Vec<_>>();
    (
        pattern(&compute, holder, from),
        jobs(holder).iter().map(|job| (job.start_position, job.tokens.len())).collect(),
        jobs(waiter)
            .iter()
            .map(|job| (job.start_position, job.tokens.len(), job.publish_prefix.is_some(), job.capture_checkpoint.is_some()))
            .collect(),
    )
}

#[test]
fn a_kv_disk_claimant_overtakes_with_the_calls_and_the_capture_it_would_have_had() {
    let (waited, _, normal) = kv_disk_claimant_with_an_opener(0.0);
    assert_eq!(waited, "HHHHOOO");
    assert_eq!(
        normal,
        vec![(1150, 2, true, false), (1152, 1, false, true), (1153, 1, false, false)],
        "it publishes at its opener's page and captures at its opener"
    );

    let (overtook, holder, jobs) = kv_disk_claimant_with_an_opener(0.5);
    assert_eq!(overtook, "HHOOOHH", "back to back once landed");
    assert_eq!(jobs, normal, "the same calls, earlier");
    assert_eq!(holder, vec![(0, 4), (4, 4), (8, 4), (12, 4)]);
}

// ── Several waiters in one overtake (GitHub #772) ───────────────────────────

#[test]
fn several_waiters_overtake_in_one_call_in_the_overtake_order_up_to_the_chunk_width() {
    // The order is I2 (1 token), I1 (2), I3 (2), A1 (1). The first overtake
    // takes I2 and I1, 3 of the chunk's 4 tokens: I3 would make 5, so the
    // members stop there, and A1, ranked after I3, does not go ahead of it.
    let (mut sched, compute) = scheduler(0.9);
    let holder = sched.submit(input(tokens(1_000, 16), 2), RequestClass::Agent).unwrap();
    let mut events = sched.advance();
    let a1 = sched.submit(input(tokens(10_000, 1), 2), RequestClass::Agent).unwrap();
    let i1 = sched.submit(input(tokens(11_000, 2), 2), RequestClass::Interactive).unwrap();
    let i2 = sched.submit(input(tokens(12_000, 1), 2), RequestClass::Interactive).unwrap();
    let i3 = sched.submit(input(tokens(13_000, 2), 2), RequestClass::Interactive).unwrap();
    events.extend(advance_until_idle(&mut sched));

    assert_eq!(
        calls_from(&compute, 0),
        vec![
            vec![(holder, 0, 4)],
            vec![(i2, 0, 1), (i1, 0, 2)],
            vec![(i3, 0, 2), (a1, 0, 1)],
            vec![(holder, 4, 4)],
            vec![(holder, 8, 4)],
            vec![(holder, 12, 4)],
        ]
    );
    // One event per overtake, naming every member in order. At 90 % the
    // holder's 1 s allows 9 s; each overtake's one call takes 1 s.
    assert_eq!(
        overtake_events(&events),
        vec![(holder, vec![i2, i1], 1_000_000, 8_000_000), (holder, vec![i3, a1], 1_000_000, 7_000_000)]
    );
    for request in [a1, i1, i2, i3] {
        assert_eq!(emitted(&events, request).len(), 2, "request {request} answered");
    }
}

#[test]
fn an_overtake_carries_at_most_the_prefill_batch_limit() {
    // Three 1-token prompts fit one chunk together, but a call carries two.
    let (mut sched, compute) = scheduler_with(SchedulerConfig {
        overtake_share: 0.9,
        max_prefill_batch: 2,
        ..config()
    });
    let holder = sched.submit(input(tokens(1_000, 16), 2), RequestClass::Agent).unwrap();
    sched.advance();
    let waiters: Vec<RequestId> = (0..3)
        .map(|n| sched.submit(input(tokens(10_000 + 100 * n, 1), 2), RequestClass::Interactive).unwrap())
        .collect();
    advance_until_idle(&mut sched);

    assert_eq!(
        calls_from(&compute, 0)[..4],
        [
            vec![(holder, 0, 4)],
            vec![(waiters[0], 0, 1), (waiters[1], 0, 1)],
            vec![(waiters[2], 0, 1)],
            vec![(holder, 4, 4)],
        ]
    );
}

#[test]
fn several_waiters_that_decode_overtake_together_only_with_a_free_lane_each() {
    // Five of the eight lanes decode, and the holder, which decodes too, will
    // need one: two of three short prompts overtake together, and the third
    // waits, as no lane would be left for it.
    let (mut sched, compute) = scheduler_with(SchedulerConfig {
        overtake_share: 0.9,
        resident_slot_capacity: 16,
        ..config()
    });
    let decoders: Vec<RequestId> = (0..5)
        .map(|n| sched.submit(input(tokens(500 + 10 * n, 2), 1_000), RequestClass::Interactive).unwrap())
        .collect();
    while !decoders.iter().all(|&r| sched.request_state(r) == Some(RequestState::Running)) {
        sched.advance();
    }
    let from = compute.prefill_calls().len();
    let holder = sched.submit(input(tokens(1_000, 16), 2), RequestClass::Agent).unwrap();
    sched.advance();
    let waiters: Vec<RequestId> = (0..3)
        .map(|n| sched.submit(input(tokens(10_000 + 100 * n, 1), 100), RequestClass::Interactive).unwrap())
        .collect();
    // Up to the holder's last chunk: once it is prefilled, its own wait for
    // a lane is an ordinary one.
    let mut events = Vec::new();
    while sched.prefill_progress(holder).is_some_and(|p| p < 12) {
        events.extend(sched.advance());
    }

    assert_eq!(calls_from(&compute, from)[1], vec![(waiters[0], 0, 1), (waiters[1], 0, 1)]);
    assert_eq!(pattern(&compute, holder, from), "HOHH");
    assert_eq!(sched.request_state(waiters[2]), Some(RequestState::Admitted), "it waits");
    assert!(!anything_moved(&events));
}

#[test]
fn an_overtake_leaves_a_lane_for_the_holder_that_decodes() {
    // Six of the eight lanes decode, Agents with a long way to go: two are
    // free. Of two short prompts that decode, one overtakes and the other
    // waits, as the holder, an Interactive prompt that decodes too, needs the
    // last lane once prefilled; it then takes it, nothing moved off the device
    // for it.
    let (mut sched, compute) = scheduler_with(SchedulerConfig {
        overtake_share: 0.9,
        resident_slot_capacity: 16,
        ..config()
    });
    let decoders: Vec<RequestId> = (0..6)
        .map(|n| sched.submit(input(tokens(500 + 10 * n, 2), 1_000), RequestClass::Agent).unwrap())
        .collect();
    while !decoders.iter().all(|&r| sched.request_state(r) == Some(RequestState::Running)) {
        sched.advance();
    }
    let from = compute.prefill_calls().len();
    let holder = sched.submit(input(tokens(1_000, 16), 2), RequestClass::Interactive).unwrap();
    sched.advance();
    let waiters: Vec<RequestId> = (0..2)
        .map(|n| sched.submit(input(tokens(10_000 + 100 * n, 1), 100), RequestClass::Interactive).unwrap())
        .collect();
    let mut events = Vec::new();
    let mut advances = 0;
    while sched.request_state(holder) != Some(RequestState::Running) {
        events.extend(sched.advance());
        advances += 1;
        assert!(advances < 100, "the holder never took a lane");
    }

    assert_eq!(calls_from(&compute, from)[1], vec![(waiters[0], 0, 1)], "one overtakes");
    assert_eq!(pattern(&compute, holder, from), "HOHHH");
    assert_eq!(sched.request_state(waiters[1]), Some(RequestState::Admitted), "the other waits");
    assert!(!anything_moved(&events), "the holder took the lane left for it");
}

#[test]
fn an_overtake_passes_each_earlier_waiter_once_and_one_at_its_cap_is_a_member_of_the_next() {
    // A and B (3 tokens each) arrived first; I1 to I4 (2 each) rank before
    // them, two to a call. Each of those overtakes passes both A and B once,
    // whatever its number of members. At their cap they go first, by
    // arrival: A alone, as B beside it would overrun the chunk, then B with
    // I5 (1 token), which arrived meanwhile and would otherwise go first.
    let (mut sched, _compute) = scheduler_with(SchedulerConfig {
        overtake_share: 0.99,
        overtake_max_passes: 2,
        ..config()
    });
    let holder = sched.submit(input(tokens(1_000, 16), 2), RequestClass::Agent).unwrap();
    let mut events = sched.advance();
    let a = sched.submit(input(tokens(10_000, 3), 2), RequestClass::Agent).unwrap();
    let b = sched.submit(input(tokens(11_000, 3), 2), RequestClass::Agent).unwrap();
    let i: Vec<RequestId> = (0..4)
        .map(|n| sched.submit(input(tokens(20_000 + 100 * n, 2), 2), RequestClass::Interactive).unwrap())
        .collect();
    events.extend(sched.advance());
    assert_eq!([a, b].map(|r| sched.overtake_passes(r)), [Some(1), Some(1)], "one pass each");
    events.extend(sched.advance());
    assert_eq!([a, b].map(|r| sched.overtake_passes(r)), [Some(2), Some(2)]);
    let i5 = sched.submit(input(tokens(30_000, 1), 2), RequestClass::Interactive).unwrap();
    events.extend(advance_until_done(&mut sched, holder));

    let members: Vec<Vec<RequestId>> = overtake_events(&events).into_iter().map(|e| e.1).collect();
    assert_eq!(members, vec![vec![i[0], i[1]], vec![i[2], i[3]], vec![a], vec![b, i5]]);
    assert_eq!([a, b, i5].map(|r| queue_of(&events, r).passed), [2, 2, 0]);
}

#[test]
fn with_captures_the_remainders_of_all_members_run_in_one_call_before_the_holders_next_chunk() {
    // Two conversations' next turns, each from its own checkpoint at 37 with
    // 23 new tokens, and a 3-token prompt: 49 tokens, one overtake. Each turn
    // is cut at its own opener's page and at its opener, as alone; their
    // remainders run together, call after call, before the holder's next
    // chunk.
    let (mut sched, compute) = reuse_scheduler(0.9, 16);
    sched.submit(turn(tokens(1, 40), 37), RequestClass::Interactive).unwrap();
    sched.submit(turn(tokens(1_000, 40), 37), RequestClass::Interactive).unwrap();
    advance_until_idle(&mut sched);
    let from = compute.prefill_calls().len();

    let holder = sched.submit(long_prompt(8), RequestClass::Agent).unwrap();
    let mut events = sched.advance();
    let n1 = sched.submit(turn([tokens(1, 37), tokens(500, 23)].concat(), 57), RequestClass::Interactive).unwrap();
    let n2 =
        sched.submit(turn([tokens(1_000, 37), tokens(1_500, 23)].concat(), 57), RequestClass::Interactive).unwrap();
    let short = sched.submit(input(tokens(10_000, 3), 2), RequestClass::Interactive).unwrap();
    events.extend(advance_until_done(&mut sched, holder));

    assert_eq!(
        calls_from(&compute, from)[..5],
        [
            vec![(holder, 0, 64)],
            vec![(short, 0, 3), (n1, 37, 11), (n2, 37, 11)],
            vec![(n1, 48, 9), (n2, 48, 9)],
            vec![(n1, 57, 3), (n2, 57, 3)],
            vec![(holder, 64, 64)],
        ]
    );
    for turn in [n1, n2] {
        assert_eq!(jobs_of(&compute, turn).iter().filter_map(|job| job.3).collect::<Vec<_>>(), vec![57]);
        assert!(device_checkpoints(&sched).contains(&turn), "{turn} left its checkpoint");
    }
    // One event, after the last call, with all three calls' time: at 90 %
    // the holder's 1 s allows 9 s, and 6 s are left.
    assert_eq!(overtake_events(&events), vec![(holder, vec![short, n1, n2], 3_000_000, 6_000_000)]);
}

#[test]
fn the_remainders_stay_in_one_call_when_the_width_narrows_after_the_overtakes_first() {
    // No lane decodes, so the holder prefills at the solo width, 64, and so
    // does the overtake's first call. The short prompt then decodes, and the
    // chunks narrow to 16: the turns' remainders, 9 tokens each, still run
    // together, within what the overtake started with.
    let (mut sched, compute) = scheduler_with(SchedulerConfig {
        overtake_share: 0.9,
        serving_chunk_tokens: 16,
        solo_chunk_tokens: Some(WIDE),
        retained_slots: 16,
        ..config()
    });
    sched.submit(turn(tokens(1, 40), 37), RequestClass::Interactive).unwrap();
    sched.submit(turn(tokens(1_000, 40), 37), RequestClass::Interactive).unwrap();
    advance_until_idle(&mut sched);
    let from = compute.prefill_calls().len();

    let holder = sched.submit(long_prompt(2), RequestClass::Agent).unwrap();
    sched.advance();
    let n1 = sched.submit(turn([tokens(1, 37), tokens(500, 23)].concat(), 57), RequestClass::Interactive).unwrap();
    let n2 =
        sched.submit(turn([tokens(1_000, 37), tokens(1_500, 23)].concat(), 57), RequestClass::Interactive).unwrap();
    let short = sched.submit(input(tokens(10_000, 3), 100), RequestClass::Interactive).unwrap();
    while sched.prefill_progress(holder).is_some_and(|p| p <= WIDE) {
        sched.advance();
    }

    assert_eq!(
        calls_from(&compute, from)[..5],
        [
            vec![(holder, 0, 64)],
            vec![(short, 0, 3), (n1, 37, 11), (n2, 37, 11)],
            vec![(n1, 48, 9), (n2, 48, 9)],
            vec![(n1, 57, 3), (n2, 57, 3)],
            vec![(holder, 64, 16)],
        ]
    );
}

#[test]
fn a_kv_disk_claimant_whose_state_landed_overtakes_beside_another_waiter() {
    // Its restore holds its 73 pages of the 81 from the start: once landed,
    // the room already charged is not asked for again, and a 1-token prompt
    // that arrived meanwhile joins it in one call, ranked first.
    let (mut sched, compute) = on_disk(0.5, FakeDisk::with_room(1 << 30));
    checkpoint_on_disk(&mut sched);
    let from = compute.prefill_calls().len();
    let holder = sched.submit(input(tokens(200_000, 16), 2), RequestClass::Agent).unwrap();
    let mut events = sched.advance();
    let waiter = sched.submit(next_turn_on_disk(), RequestClass::Interactive).unwrap();
    events.extend(sched.advance());
    assert!(sched.in_transfer(waiter), "its checkpoint is on its way back from the disk");
    let short = sched.submit(input(tokens(60_000, 1), 2), RequestClass::Interactive).unwrap();
    events.extend(advance_until_idle(&mut sched));

    assert_eq!(
        calls_from(&compute, from),
        vec![
            vec![(holder, 0, 4)],
            vec![(holder, 4, 4)],
            vec![(short, 0, 1), (waiter, 1150, 3)],
            vec![(holder, 8, 4)],
            vec![(holder, 12, 4)],
        ]
    );
    assert_eq!(reused(&events, waiter), vec![(ReuseSource::Disk, 1150)]);
    assert_eq!(overtake_events(&events).into_iter().map(|e| e.1).collect::<Vec<_>>(), vec![vec![short, waiter]]);
    assert_eq!([waiter, short].map(|r| emitted(&events, r).len()), [2, 2]);
}

// ── A KV-disk claim yields to an entry ranked above it (GitHub #789) ────────

/// A KV-disk claimant's run (GitHub #789): the scheduler, its mock, the first
/// prefill call of the run, the claimant, an older request decoding beside it
/// if one does, the arrival ranked above it if one came, every event and the
/// advances it took.
struct Run {
    sched: ConcreteScheduler,
    compute: Arc<MockCompute>,
    from: usize,
    waiter: RequestId,
    older: Option<RequestId>,
    above: Option<RequestId>,
    events: Vec<SchedEvent>,
    advances: usize,
}

impl Run {
    /// Submit the arrival, `input` of `class`.
    fn arrive(mut self, input: RequestInput, class: RequestClass) -> Self {
        self.above = Some(self.sched.submit(input, class).unwrap());
        self
    }

    /// One advance, its events kept: at most 10,000 in a run.
    fn advance(&mut self) {
        self.events.extend(self.sched.advance());
        self.advances += 1;
        assert!(self.advances < 10_000, "the scheduler never went idle");
    }

    /// Advance to idle.
    fn to_idle(mut self) -> Self {
        while !self.sched.is_idle() {
            self.advance();
        }
        self
    }

    /// The indices of the prefill calls of the run that carried `request`.
    fn calls_of(&self, request: RequestId) -> Vec<usize> {
        calls_from(&self.compute, self.from)
            .iter()
            .enumerate()
            .filter(|(_, call)| call.iter().any(|job| job.0 == request))
            .map(|(n, _)| n)
            .collect()
    }

    /// The index of the first prefill call of the run that carried `request`.
    fn first_call_of(&self, request: RequestId) -> usize {
        *self.calls_of(request).first().unwrap_or_else(|| panic!("request {request} never prefilled"))
    }

    /// The restores of the claimant's checkpoint the disk ran.
    fn checkpoint_restores(&self) -> usize {
        self.compute.disk_restores().iter().filter(|blob| matches!(blob, DiskBlob::Checkpoint(_))).count()
    }

    /// How often the mock was told to release `request`: once when it ends,
    /// and once for each claim it gave back after its restore had started.
    fn releases_of(&self, request: RequestId) -> usize {
        self.compute.released_requests().iter().filter(|&&r| r == request).count()
    }

    /// The claimant's state is back where it came from, and nothing is held
    /// for it: no sequence on the device, every KV page held by retained
    /// state alone, no transfer under way, and nobody holding the
    /// checkpoint's file on the disk.
    fn assert_at_rest(&self) {
        let sched = &self.sched;
        assert_eq!(sched.resident_slots_in_use(), 0, "no resident slot is held");
        assert_eq!(
            sched.kv_used_pages(),
            sched.prefix_pinned_pages() + sched.retained_tail_pages(),
            "only retained state holds KV pages"
        );
        assert!(!sched.transfer_busy() && self.compute.disk_transfers() == 0, "no transfer is under way");
        let checkpoint = sched
            .checkpoint_pool()
            .entries()
            .iter()
            .find(|e| e.tier == ReuseSource::Disk && e.tokens == 1150)
            .expect("the checkpoint stays on the disk")
            .id;
        let file = sched.disk_tier().unwrap().held().retained(RetainedBlob::Checkpoint(checkpoint)).unwrap();
        assert_eq!(file.claimants(), 0, "nobody holds its file");
    }
}

/// The hits on retained state from the disk in `events`.
fn disk_hits(events: &[SchedEvent]) -> usize {
    events
        .iter()
        .filter(|e| {
            matches!(
                e,
                SchedEvent::RetainedState { operation: RetainedStateOperation::Hit, source: ReuseSource::Disk, .. }
            )
        })
        .count()
}

/// A KV-disk claimant at `share`, up to the start of its restore (GitHub
/// #789): an Agent prompt of `holder` tokens takes the prefill lane, then the
/// Agent's next turn on the disk comes, whose restore holds its 73 pages of
/// the 81. At 0.5 the restore starts beside the holder's prefill, at its next
/// chunk boundary; at 0 once that prefill ended. `older`, if any, is
/// submitted first, as Interactive, and decodes throughout: nothing after it
/// may take its pages. Returns the run and the holder.
fn restoring(share: f64, holder: u32, older: Option<RequestInput>) -> (Run, RequestId) {
    let (mut sched, compute) = on_disk(share, disk_of(8));
    checkpoint_on_disk(&mut sched);
    let older = older.map(|older| {
        let older = sched.submit(older, RequestClass::Interactive).unwrap();
        while sched.request_state(older) != Some(RequestState::Running) {
            sched.advance();
        }
        older
    });
    let from = compute.prefill_calls().len();
    let holder = sched.submit(input(tokens(200_000, holder), 2), RequestClass::Agent).unwrap();
    let events = sched.advance();
    let waiter = sched.submit(next_turn_on_disk(), RequestClass::Agent).unwrap();
    let mut run = Run { sched, compute, from, waiter, older, above: None, events, advances: 0 };
    while !run.sched.in_transfer(waiter) {
        run.advance();
    }
    (run, holder)
}

/// The issue's late arrival at `share`, run to idle: [`restoring`] behind a
/// 16-token holder, whose prefill at 0.5 ends before the restore lands, and,
/// when `arrival` names a class, a prompt of that class and 13 pages
/// submitted once the restore is under way.
fn late_arrival(share: f64, arrival: Option<RequestClass>) -> Run {
    let (run, _) = restoring(share, 16, None);
    match arrival {
        Some(class) => run.arrive(input(tokens(300_000, 200), 2), class),
        None => run,
    }
    .to_idle()
}

/// [`restoring`] at share 0 behind a 16-token holder, then a later Agent
/// prompt of 64 tokens and `max` to generate takes the prefill lane, and the
/// restore lands while it prefills: the claimant waits on the device, before
/// its first chunk.
fn landed(max: u32) -> Run {
    let (mut run, _) = restoring(0.0, 16, None);
    let lane = run.sched.submit(input(tokens(400_000, 64), max), RequestClass::Agent).unwrap();
    while run.sched.in_transfer(run.waiter) {
        run.advance();
    }
    assert!(run.sched.prefill_progress(lane).is_some_and(|p| 0 < p && p < 64), "it landed while the later prompt prefills");
    run
}

#[test]
fn a_kv_disk_claim_whose_restore_is_under_way_yields_to_an_entry_ranked_above_it() {
    // The issue's two repros: at 0, an Interactive prompt arriving during an
    // ordinary restore once the holder finished; at 0.5, one arriving while
    // the restore runs beside the holder's prefill. Before, neither request
    // entered and the scheduler never went idle.
    for share in [0.0, 0.5] {
        let quiet = late_arrival(share, None);
        let run = late_arrival(share, Some(RequestClass::Interactive));
        let above = run.above.unwrap();
        assert_eq!(quiet.checkpoint_restores(), 1);

        // The restore was abandoned for the arrival, which prefilled first,
        // and its claimant read the same file again once it came up.
        let (first_above, first_waiter) = (run.first_call_of(above), run.first_call_of(run.waiter));
        assert!(first_above < first_waiter, "at {share}: the arrival's first chunk runs first");
        assert_eq!(run.checkpoint_restores(), 2, "at {share}: one restore abandoned, one landed, no more");
        assert_eq!(claims_of(&run.compute, run.waiter), vec![(1150, None)], "at {share}: it resumed from its checkpoint");
        assert_eq!(reused(&run.events, run.waiter), vec![(ReuseSource::Disk, 1150)], "at {share}: counted once");

        assert_eq!(run.sched.request_state(above), Some(RequestState::Done));
        assert_eq!(emitted(&run.events, above).len(), 2);
        assert_eq!(emitted(&run.events, run.waiter), emitted(&quiet.events, quiet.waiter), "at {share}: the same tokens");
        run.assert_at_rest();
        quiet.assert_at_rest();
    }
}

#[test]
fn a_kv_disk_claim_whose_state_landed_yields_to_an_entry_ranked_above_it() {
    // An Interactive prompt arrives once the claimant's state landed, before
    // its first chunk.
    let quiet = landed(2).to_idle();
    let run = landed(2).arrive(input(tokens(300_000, 200), 2), RequestClass::Interactive).to_idle();
    let (above, waiter) = (run.above.unwrap(), run.waiter);
    assert_eq!([quiet.checkpoint_restores(), quiet.releases_of(quiet.waiter), disk_hits(&quiet.events)], [1, 1, 1]);

    assert!(run.first_call_of(above) < run.first_call_of(waiter), "the arrival's first chunk runs first");
    assert_eq!(run.releases_of(waiter), 2, "the sequence its restore built left the device before it ended");
    assert_eq!(run.checkpoint_restores(), 2, "it read its checkpoint again, once");
    assert_eq!(claims_of(&run.compute, waiter), vec![(1150, None)]);
    assert_eq!(reused(&run.events, waiter), vec![(ReuseSource::Disk, 1150)], "its reuse counted once");
    assert_eq!(disk_hits(&run.events), 1, "and its hit");
    assert_eq!(emitted(&run.events, waiter), emitted(&quiet.events, quiet.waiter), "the same tokens");
    assert_eq!(emitted(&run.events, waiter).len(), 2);
    assert_eq!(run.sched.request_state(above), Some(RequestState::Done));
    run.assert_at_rest();
    quiet.assert_at_rest();
}

#[test]
fn a_kv_disk_claim_never_yields_to_an_arrival_of_its_rank_or_below() {
    for share in [0.0, 0.5] {
        let run = late_arrival(share, Some(RequestClass::Agent));
        let later = run.above.unwrap();
        assert_eq!(run.checkpoint_restores(), 1, "at {share}: its restore ran once, untouched");
        assert!(run.first_call_of(run.waiter) < run.first_call_of(later), "at {share}: the later Agent waited");
        assert_eq!(reused(&run.events, run.waiter), vec![(ReuseSource::Disk, 1150)]);
        assert_eq!(run.sched.request_state(later), Some(RequestState::Done));
        run.assert_at_rest();
    }
}

#[test]
fn a_kv_disk_claim_keeps_its_room_until_it_and_the_rest_make_the_whole_need() {
    // An older Interactive request decodes on 4 pages, which nothing after it
    // may take, and the claimant's restore holds 73. The arrival needs 78 of
    // the 81, and all the rest makes 77: so the gate of every fresh batch,
    // where an admission makes room (at 0.5 too, once the holder's prefill
    // ended), refuses it, and the claimant keeps its room, landing and
    // waiting behind the arrival, until the older request ends. Then its room
    // makes the need, and it gives it up.
    for share in [0.0, 0.5] {
        let (run, _) = restoring(share, 16, Some(input(tokens(100_000, 4), 60)));
        let older = run.older.unwrap();
        // The older request's 4, the claimant's 73 and, at 0.5, the holder's
        // 2 while it prefills: nothing else, so 81 less the older's 4 is one
        // short of the arrival's 78.
        let holder = if share > 0.0 { 2 } else { 0 };
        assert_eq!(run.sched.kv_used_pages(), 4 + 73 + holder, "at {share}");
        let mut run = run.arrive(input(tokens(300_000, 200), 1048), RequestClass::Interactive);
        let above = run.above.unwrap();
        while run.sched.request_state(older) != Some(RequestState::Done) {
            assert!(run.sched.kv_used_pages() >= 4 + 73, "at {share}: the claimant holds its room while the older request decodes");
            assert!(run.calls_of(above).is_empty(), "at {share}: the arrival waits");
            run.advance();
        }
        assert!(!run.sched.in_transfer(run.waiter), "at {share}: its state landed meanwhile");
        assert_eq!(run.checkpoint_restores(), 1);
        let run = run.to_idle();

        assert!(run.first_call_of(above) < run.first_call_of(run.waiter), "at {share}: then the arrival entered first");
        assert_eq!(run.checkpoint_restores(), 2, "at {share}: and the claimant read its checkpoint again");
        assert_eq!(reused(&run.events, run.waiter), vec![(ReuseSource::Disk, 1150)]);
        assert!(!anything_moved(&run.events), "at {share}: nothing moved for the arrival");
        run.assert_at_rest();
    }
}

#[test]
fn a_landed_kv_disk_claimant_overtakes_a_holder_that_outlasts_its_restore_and_the_arrival_enters_after_it() {
    // At 0.5 the claimant's restore runs beside a holder of 64 tokens and
    // lands before its prefill ends. An Interactive prompt of 13 pages
    // arrives during the restore, too large for the 3 pages beside the two.
    // The claimant's 73 would make its room, but while the holder prefills
    // an entry can only overtake, which makes no room: so the arrival waits
    // for the holder's prefill either way, and the claimant, once landed,
    // overtakes the holder meanwhile. The arrival enters at the first fresh
    // batch after the holder's last chunk.
    let (run, holder) = restoring(0.5, 64, None);
    assert_eq!(run.sched.kv_used_pages(), 5 + 73, "the holder's pages and the claimant's");
    let run = run.arrive(input(tokens(300_000, 200), 2), RequestClass::Interactive).to_idle();
    let (above, waiter) = (run.above.unwrap(), run.waiter);

    let holder_last = *run.calls_of(holder).last().unwrap();
    assert!(queue_of(&run.events, waiter).overtook, "the claimant overtook the holder");
    assert!(run.first_call_of(waiter) < holder_last);
    assert_eq!(run.first_call_of(above), holder_last + 1, "the arrival entered at the first fresh batch after the holder");
    assert_eq!(run.checkpoint_restores(), 1, "the claim never gave its room up");
    assert_eq!(reused(&run.events, waiter), vec![(ReuseSource::Disk, 1150)]);
    assert_eq!(run.sched.request_state(above), Some(RequestState::Done));
    run.assert_at_rest();
}

#[test]
fn a_kv_disk_claim_that_yielded_does_not_enter_in_the_pass_that_took_its_room() {
    // As in the landed case, but the arrival is short enough to share the
    // call with the claimant, needing 4 pages beside the later prompt's 7,
    // which then decodes. The claimant's 73 make the arrival's room; left
    // with the 70 after it, the claimant could make its own by moving the
    // later prompt, ranked below it, and enter cold in the same call. It
    // waits for its turn instead, and reads its checkpoint again.
    let run = landed(40).arrive(input(tokens(300_000, 3), 61), RequestClass::Interactive).to_idle();
    let (above, waiter) = (run.above.unwrap(), run.waiter);

    let entry = run.first_call_of(above);
    assert_eq!(calls_from(&run.compute, run.from)[entry], vec![(above, 0, 3)], "the arrival's call carries it alone");
    assert_eq!(claims_of(&run.compute, waiter), vec![(1150, None)], "the claimant never prefilled from the start");
    assert_eq!(run.checkpoint_restores(), 2);
    assert_eq!(reused(&run.events, waiter), vec![(ReuseSource::Disk, 1150)]);
    run.assert_at_rest();
}

#[test]
fn an_entry_short_only_of_a_resident_slot_takes_a_kv_disk_claim_before_retained_state_or_a_device_claim() {
    // Two resident slots, at share 0: an older Interactive request decodes
    // in one, and the claimant's restore holds the other. A later Agent turn
    // waits for a slot with its claim on the device checkpoint a finished
    // turn left, and another finished turn's checkpoint is retained beside
    // it, claimed by nobody. The arrival's page fits; only a slot is short,
    // which neither retained state nor a device claim holds, so the KV-disk
    // claim goes and both stay.
    let config = SchedulerConfig {
        overtake_share: 0.0,
        kv_disk_capacity_bytes: 8 * disk_file_bytes(1),
        kv_disk_restore_floor_tokens: 1024,
        resident_slot_capacity: 2,
        ..tight(1)
    };
    let (mut sched, compute) = quick(config, MockCompute::new().with_disk(disk_of(8)));
    checkpoint_on_disk(&mut sched);
    let older = sched.submit(input(tokens(100_000, 4), 44), RequestClass::Interactive).unwrap();
    while sched.request_state(older) != Some(RequestState::Running) {
        sched.advance();
    }
    for finished in [turn(tokens(400_000, 40), 32), turn(tokens(500_000, 24), 20)] {
        let finished = sched.submit(finished, RequestClass::Agent).unwrap();
        while sched.request_state(finished) != Some(RequestState::Done) {
            sched.advance();
        }
    }
    let device_checkpoints = |sched: &ConcreteScheduler| {
        let entries = sched.checkpoint_pool().entries();
        entries.iter().filter(|e| e.tier == ReuseSource::Device).map(|e| e.tokens).collect::<Vec<_>>()
    };
    assert_eq!(device_checkpoints(&sched), vec![32, 20]);
    let from = compute.prefill_calls().len();
    let waiter = sched.submit(next_turn_on_disk(), RequestClass::Agent).unwrap();
    let mut events = Vec::new();
    while !sched.in_transfer(waiter) {
        events.extend(sched.advance());
    }
    let device = sched.submit(input([tokens(400_000, 32), tokens(60_000, 3)].concat(), 2), RequestClass::Agent).unwrap();
    events.extend(sched.advance());
    assert_eq!(sched.resident_slots_in_use(), 2, "every resident slot is taken");
    assert_eq!(sched.kv_used_pages(), 80, "a page is free");
    let above = sched.submit(input(tokens(300_000, 3), 2), RequestClass::Interactive).unwrap();
    let mut arrival = Vec::new();
    while calls_from(&compute, from).iter().all(|call| call.iter().all(|job| job.0 != above)) {
        arrival.extend(sched.advance());
    }
    assert!(!anything_given_up(&arrival), "nothing on the device went for the slot: {arrival:?}");
    assert_eq!(device_checkpoints(&sched), vec![32, 20], "both checkpoints stayed");
    events.extend(arrival);
    let run = Run { sched, compute, from, waiter, older: Some(older), above: Some(above), events, advances: 0 }.to_idle();

    assert!(run.first_call_of(above) < run.first_call_of(waiter), "the arrival entered first");
    assert_eq!(reused(&run.events, device), vec![(ReuseSource::Device, 32)], "the device claim held");
    assert_eq!(run.checkpoint_restores(), 2, "the claimant read its checkpoint again");
    assert_eq!(reused(&run.events, waiter), vec![(ReuseSource::Disk, 1150)]);
    run.assert_at_rest();
}

// ── A move frees the slot retained state cannot (GitHub #790) ───────────────

/// What an Interactive arrival short of a resident slot gave up (GitHub
/// #790): the events from its submission to its first prefill call, the
/// checkpoints still on the device then, of the two finished turns, the
/// Agent below it, and how many of the arrival's advances ended with the
/// Agent's move under way.
struct SlotShort {
    arrival: Vec<SchedEvent>,
    kept: Vec<RequestId>,
    turns: [RequestId; 2],
    agent: RequestId,
    moving: usize,
}

impl SlotShort {
    /// The position in the arrival's events of the first that `f` holds of.
    fn position_where(&self, f: impl Fn(&SchedEvent) -> bool) -> Option<usize> {
        self.arrival.iter().position(f)
    }

    /// The position of the Agent's leaving the device, once its move landed.
    fn moved_at(&self) -> Option<usize> {
        self.position_where(|e| matches!(e, SchedEvent::Evicted { request, .. } if *request == self.agent))
    }

    /// The position of the first retained state given up.
    fn given_up_at(&self) -> Option<usize> {
        self.position_where(gives_retained_state_up)
    }
}

/// Two resident slots, at share 0, over `compute`. Two finished Agent turns
/// left their checkpoints on the device, of 32 and 20 tokens, claimed by
/// nobody: 4 pages, the first's 2 its own. Then an older Interactive request
/// decodes on 13 pages in one slot and an Agent on 26 in the other; 38 are
/// free. An Interactive prompt of 3 tokens and `max` to generate arrives: no
/// slot is free, which no retained state holds, so only a move lets it in,
/// and the Agent, ranked below it, can move. While that move is under way
/// both checkpoints stay on the device and nothing is given up. Run to idle,
/// every request generates all of its tokens, unbroken.
fn slot_short(max: u32, compute: MockCompute) -> SlotShort {
    let config = SchedulerConfig {
        overtake_share: 0.0,
        resident_slot_capacity: 2,
        ..tight(4)
    };
    let (mut sched, compute) = quick(config, compute);
    let turns = [turn(tokens(400_000, 40), 32), turn(tokens(500_000, 24), 20)].map(|finished| {
        let finished = sched.submit(finished, RequestClass::Agent).unwrap();
        advance_until_done(&mut sched, finished);
        finished
    });
    let older = sched.submit(input(tokens(100_000, 4), 200), RequestClass::Interactive).unwrap();
    let agent = sched.submit(input(tokens(600_000, 4), 400), RequestClass::Agent).unwrap();
    let mut events = Vec::new();
    for advances in 0.. {
        if [older, agent].iter().all(|&r| sched.request_state(r) == Some(RequestState::Running)) {
            break;
        }
        assert!(advances < 10_000, "the two never both decoded");
        events.extend(sched.advance());
    }
    assert_eq!(sched.resident_slots_in_use(), 2, "every resident slot is taken");
    assert!(!sched.in_transfer(agent));
    assert_eq!(sched.kv_used_pages(), 4 + 13 + 26);
    assert_eq!(device_checkpoints(&sched), turns.to_vec());
    let from = compute.prefill_calls().len();
    let above = sched.submit(input(tokens(300_000, 3), max), RequestClass::Interactive).unwrap();
    let mut arrival = Vec::new();
    let mut moving = 0;
    for advances in 0.. {
        if calls_from(&compute, from).iter().any(|call| call.iter().any(|job| job.0 == above)) {
            break;
        }
        assert!(advances < 10_000, "the arrival never prefilled");
        arrival.extend(sched.advance());
        if sched.in_transfer(agent) {
            moving += 1;
            assert_eq!(device_checkpoints(&sched), turns.to_vec(), "both checkpoints stay while the Agent moves");
            assert!(!arrival.iter().any(gives_retained_state_up), "nothing went before the move landed: {arrival:?}");
        }
    }
    let kept = device_checkpoints(&sched);
    events.extend(arrival.iter().cloned());
    events.extend(advance_until_idle(&mut sched));
    for (r, generated) in [(older, 200), (agent, 400), (above, max)] {
        assert_eq!(sched.request_state(r), Some(RequestState::Done));
        let expected: Vec<TokenId> = (0..generated).map(|step| compute.token_for(r, step)).collect();
        assert_eq!(emitted(&events, r), expected, "{r} generated all of it, unbroken");
    }
    SlotShort { arrival, kept, turns, agent, moving }
}

#[test]
fn an_entry_short_only_of_a_resident_slot_moves_a_sequence_below_it_and_keeps_the_retained_state() {
    // The arrival's page fits beside the 38 free: only a slot is short, so
    // the Agent moves to KV-RAM and both checkpoints stay.
    let run = slot_short(2, MockCompute::new());
    assert!(run.moved_at().is_some(), "the Agent moved for the slot: {:?}", run.arrival);
    assert_eq!(run.given_up_at(), None, "no retained state went for the slot: {:?}", run.arrival);
    assert_eq!(run.kept, run.turns.to_vec(), "both checkpoints stayed on the device");
}

#[test]
fn an_entry_short_of_a_resident_slot_and_pages_gives_up_retained_state_only_for_the_pages_its_move_leaves_short() {
    // The arrival's 66 pages are 2 past the 38 free and the Agent's 26. The
    // Agent moves first, for the slot, and then retained state goes only for
    // those 2: the first turn's checkpoint, the least recently used, while
    // the second's stays.
    let run = slot_short(1050, MockCompute::new());
    let (moved, given_up) = (run.moved_at(), run.given_up_at());
    assert!(moved.is_some(), "the Agent moved: {:?}", run.arrival);
    assert!(given_up.is_some_and(|g| moved < Some(g)), "retained state went after the move: {:?}", run.arrival);
    assert_eq!(run.kept, vec![run.turns[1]], "the second turn's checkpoint stayed on the device");
}

#[test]
fn a_windowed_move_for_a_resident_slot_gives_nothing_up_until_it_lands_then_only_the_pages_still_short() {
    // As above, on a mock that moves through KV-RAM a window at a time, as
    // both leaves do: the Agent's move lands three advances after it
    // started. While it is under way the arrival waits and gives nothing up;
    // once it has landed, with the slot free, the first turn's checkpoint
    // goes for the 2 pages still short, and the second's stays.
    let run = slot_short(1050, MockCompute::new().with_windowed_kv_ram(3));
    assert_eq!(run.moving, 3, "the move took its three advances");
    let (moved, given_up) = (run.moved_at(), run.given_up_at());
    assert!(moved.is_some(), "the Agent moved: {:?}", run.arrival);
    assert!(given_up.is_some_and(|g| moved < Some(g)), "retained state went after the move: {:?}", run.arrival);
    assert_eq!(run.kept, vec![run.turns[1]], "the second turn's checkpoint stayed on the device");
}

#[test]
fn a_windowed_move_for_a_resident_slot_alone_keeps_the_retained_state() {
    // The windowed move for a slot alone: both checkpoints stay, before the
    // move lands and after it.
    let run = slot_short(2, MockCompute::new().with_windowed_kv_ram(3));
    assert_eq!(run.moving, 3, "the move took its three advances");
    assert!(run.moved_at().is_some(), "the Agent moved for the slot: {:?}", run.arrival);
    assert_eq!(run.given_up_at(), None, "no retained state went for the slot: {:?}", run.arrival);
    assert_eq!(run.kept, run.turns.to_vec(), "both checkpoints stayed on the device");
}

// ---- the expert staging ring lent between prefills (GitHub #784) -----------

/// One layer of 64 experts, 0-31 at K = 2 and 32-63 at K = 4, 12 LRU slots
/// in each of the four populated classes and 8 more lent to each.
fn lending_model() -> ResidencyModel {
    let map = (0..64).map(|e| if e < 32 { (KBits::K2, KBits::K2) } else { (KBits::K4, KBits::K4) }).collect();
    let catalog = ExpertCatalog::new(1, 64, map, [1000, 1250, 1500, 2000, 500, 625, 750, 1000]).expect("catalog");
    let mut capacity = [0; KClass::COUNT];
    let mut lent = [0; KClass::COUNT];
    for c in [0, 3, 4, 7] {
        capacity[c] = 12;
        lent[c] = 8;
    }
    let config = PolicyConfig { capacity, prefetch_width: 0, prefill_prefetch_width: 0, prefetch_budget: None };
    let mut model = ResidencyModel::new(catalog, config);
    model.set_lend(Lend { slots: lent }).expect("lend");
    model
}

/// The experts call `call` selects for `request`: three per lane of a round,
/// six per job of a prefill call, spread over both K classes.
fn experts_of(request: RequestId, call: usize, count: u64) -> Vec<u16> {
    (0..count).map(|i| ((request * 7 + call as u64 * 13 + i * 11) % 64) as u16).collect()
}

/// The mock's calls replayed through the leaf's lending on the CPU policy
/// model, as `FlashNextLeaf` makes them: before each decode round
/// `LendSchedule::round_with` (the lend, at the first round after a prefill),
/// before each prefill call `prefill_with` (the hand-back), unless the call
/// is `skipped`. Each call's prefill steps and its round's decode step run on
/// the model. Returns, per call, whether a hand-back ran before it, or the
/// step the model refused.
fn replay_lending(calls: &[MockCall], skipped: Option<usize>) -> Result<Vec<bool>, (usize, StepError)> {
    let mut model = lending_model();
    let mut schedule = LendSchedule::new(0);
    let mut handed_back = Vec::with_capacity(calls.len());
    for (at, call) in calls.iter().enumerate() {
        match call {
            MockCall::Prefill(jobs) => {
                let handed = if skipped == Some(at) {
                    false
                } else {
                    schedule
                        .prefill_with(|| {
                            model.hand_back();
                            Ok::<(), ()>(())
                        })
                        .expect("a hand-back on the CPU")
                };
                handed_back.push(handed);
                for &request in jobs {
                    model.step(&LayerStep::prefill(0, &experts_of(request, at, 6))).map_err(|e| (at, e))?;
                }
            }
            MockCall::Decode(lanes) => {
                schedule
                    .round_with(|| {
                        model.lend();
                        Ok::<(), ()>(())
                    })
                    .expect("a lend on the CPU");
                handed_back.push(false);
                let selected: Vec<u16> = lanes.iter().flat_map(|&request| experts_of(request, at, 3)).collect();
                model.step(&LayerStep::decode(0, &selected)).map_err(|e| (at, e))?;
            }
        }
    }
    Ok(handed_back)
}

/// GitHub #784 (spec #781): Flash-Next lends its expert staging ring to the
/// expert cache at a decode round and hands it back before every prefill
/// call. An overtake runs its prefill call between decode rounds, while the
/// prefill lane's holder is part-way through its prompt, so it must find the
/// ring handed back like any other. The scheduler's own call order -- a lane
/// decoding throughout, a holder prefilling chunk by chunk, a short prompt
/// overtaking it -- replayed through the leaf's lend schedule over the CPU
/// policy model: the overtaker's call follows a round that lent the ring, a
/// hand-back runs before it, and its prefill step is taken; with that one
/// hand-back left out, the model refuses the step (`PrefillWhileLent`), as
/// the device refuses a prefill step while the ring is lent. The leaf's own
/// hooks on the card are `crates/runtime/tests/flash_next_lend_gpu.rs`'s
/// (another lane's prefill span between rounds).
#[test]
fn an_overtake_s_prefill_call_finds_the_staging_ring_handed_back() {
    let (mut sched, compute) = scheduler(0.5);
    let decoder = sched.submit(input(tokens(3_000, 3), 40), RequestClass::Interactive).unwrap();
    while sched.request_state(decoder) != Some(RequestState::Running) {
        sched.advance();
    }
    let holder = sched.submit(input(tokens(1_000, 16), 2), RequestClass::Agent).unwrap();
    while sched.prefill_progress(holder) != Some(4) {
        sched.advance();
    }
    let short = sched.submit(input(tokens(2_000, 3), 3), RequestClass::Interactive).unwrap();
    advance_until_done(&mut sched, short);
    advance_until_done(&mut sched, holder);

    let calls = compute.call_order();
    let carries = |call: &MockCall, request: RequestId| matches!(call, MockCall::Prefill(jobs) if jobs.contains(&request));
    let overtake = calls.iter().position(|call| carries(call, short)).expect("the short prompt's prefill call");
    // An overtake: the holder's chunks on both sides of it, a decode round
    // of the other lane between the holder's last chunk and it.
    let holder_calls: Vec<usize> = (0..calls.len()).filter(|&i| carries(&calls[i], holder)).collect();
    assert!(holder_calls.first().is_some_and(|&i| i < overtake) && holder_calls.last().is_some_and(|&i| i > overtake), "{calls:?}");
    assert_eq!(calls[overtake], MockCall::Prefill(vec![short]), "its members alone: {calls:?}");
    let last_chunk = *holder_calls.iter().filter(|&&i| i < overtake).max().expect("a chunk before it");
    assert!(
        calls[last_chunk + 1..overtake].iter().any(|call| matches!(call, MockCall::Decode(lanes) if lanes.contains(&decoder))),
        "a decode round between the holder's chunk and the overtake: {calls:?}"
    );

    let handed_back = replay_lending(&calls, None).unwrap_or_else(|(at, e)| panic!("call {at} refused: {e:?}; {calls:?}"));
    assert!(handed_back[overtake], "the overtake's call was preceded by a hand-back: {calls:?}");
    // Every prefill call right after a round finds the ring lent and hands it back.
    for (at, call) in calls.iter().enumerate().skip(1) {
        if matches!(call, MockCall::Prefill(_)) && matches!(calls[at - 1], MockCall::Decode(_)) {
            assert!(handed_back[at], "call {at}: {calls:?}");
        }
    }
    // The negative control: the overtake without its hand-back stages over lent slots.
    assert_eq!(replay_lending(&calls, Some(overtake)), Err((overtake, StepError::PrefillWhileLent { layer: 0 })));
}
