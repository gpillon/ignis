//! GitHub #768 (spec #767) — the sequence of prefill calls a mixed workload
//! makes, held as literal values.
//!
//! The prefill phase decides, at every advance, who takes its one prefill call:
//! the prefill lane's holder alone, or a fresh batch from the queue whose
//! members claim their reuse, pass the admission's fit checks and materialize.
//! This test drives every kind of request through that decision at once — a
//! holder over several chunks with a queue forming behind it, a fresh batch
//! of plain requests, claimants of a prompt checkpoint on the device and of
//! one in KV-RAM (its restore floor passed), a decision and a warm-up request
//! — and holds the calls it makes: which requests, from which position, how
//! many tokens. A refactor of the phase keeps them; a change of schedule shows
//! up here as a diff of literals.
//!
//! Seams (ADR 0006): the `Scheduler` trait driven with a `MockCompute` that
//! records every prefill call behind the `Compute` seam.

use std::sync::Arc;

use ignis_core::checkpoint::ReuseSource;
use ignis_core::types::{
    DecodeParams, RequestClass, RequestId, RequestInput, SchedEvent, TokenId,
};
use ignis_core::{
    ConcreteScheduler, DecisionRead, FinishReason, MockCompute, MockSections, Scheduler,
    SchedulerConfig,
};

const MODEL: &str = "qwen3.8-27b";
const PAGE: u32 = 16;
/// The serving chunk: narrow, so a few hundred tokens take several chunks
/// while a lane decodes.
const CHUNK: u32 = 64;
/// The solo chunk, while no lane is decode-ready: a whole sequence.
const SOLO: u32 = 1280;

fn tokens(start: u32, n: u32) -> Vec<TokenId> {
    (start..start + n).collect()
}

fn input(prompt: Vec<TokenId>, opener: Option<u32>, max: u32) -> RequestInput {
    RequestInput {
        decision: None,
        model: MODEL.into(),
        tokens: prompt,
        params: DecodeParams {
            max_tokens: Some(max),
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

/// A decision over `prompt`: answered at the end of its prefill, never decoded.
fn decision(prompt: Vec<TokenId>) -> RequestInput {
    let opener = prompt.len() as u32;
    RequestInput {
        decision: Some(DecisionRead::Answers(Arc::from(vec![32, 33, 34]))),
        params: DecodeParams::default(),
        ..input(prompt, Some(opener), 0)
    }
}

/// A warm-up: prefilled, published and captured, never decoded.
fn warm_up(prompt: Vec<TokenId>, opener: u32) -> RequestInput {
    RequestInput {
        warm_up: true,
        ..input(prompt, Some(opener), 1)
    }
}

/// A device pool of one full sequence and sixty pages more, so a request
/// needing the whole sequence takes the retained pages of an earlier turn back
/// (into KV-RAM, which holds four blobs), while the rest of the workload fits
/// beside a KV-RAM claimant's full reservation.
fn config() -> SchedulerConfig {
    SchedulerConfig {
        model: MODEL.into(),
        max_in_flight: 16,
        max_sequence_tokens: 1280,
        kv_capacity_pages: 80 + 1 + 60,
        kv_page_tokens: PAGE,
        serving_chunk_tokens: CHUNK,
        solo_chunk_tokens: Some(SOLO),
        host_capacity_bytes: MockSections::NOMINAL.capacity_for(4, 1280),
        ..MockSections::NOMINAL.scale(SchedulerConfig::default())
    }
}

fn run_to_idle(sched: &mut ConcreteScheduler) -> Vec<SchedEvent> {
    let mut events = Vec::new();
    let mut advances = 0;
    while !sched.is_idle() {
        events.extend(sched.advance());
        advances += 1;
        assert!(advances < 500, "the engine never went idle");
    }
    events
}

/// The `StateReused` events for `request`, as (source, skipped tokens).
fn reuses(events: &[SchedEvent], request: RequestId) -> Vec<(ReuseSource, u32)> {
    events
        .iter()
        .filter_map(|e| match e {
            SchedEvent::StateReused {
                request: r,
                source,
                tokens,
                ..
            } if *r == request => Some((*source, *tokens)),
            _ => None,
        })
        .collect()
}

/// How `request` finished, as (reason, whether it carried a readout).
fn finish(events: &[SchedEvent], request: RequestId) -> (FinishReason, bool) {
    events
        .iter()
        .find_map(|e| match e {
            SchedEvent::Done {
                request: r,
                reason,
                readout,
                ..
            } if *r == request => Some((*reason, readout.is_some())),
            _ => None,
        })
        .unwrap_or_else(|| panic!("request {request} never finished"))
}

/// Every prefill call, each job as (request's name, start position, tokens).
fn calls(compute: &MockCompute, names: &[(RequestId, &'static str)]) -> Vec<Vec<(&'static str, u32, usize)>> {
    let name = |request: RequestId| {
        names
            .iter()
            .find(|(id, _)| *id == request)
            .map(|(_, name)| *name)
            .unwrap_or_else(|| panic!("request {request} has no name"))
    };
    compute
        .prefill_calls()
        .iter()
        .map(|call| {
            call.iter()
                .map(|job| (name(job.request), job.start_position, job.tokens.len()))
                .collect()
        })
        .collect()
}

#[test]
fn a_mixed_workload_makes_the_same_prefill_calls_in_the_same_order() {
    let compute = Arc::new(MockCompute::with_sections(MockSections::NOMINAL));
    let mut sched = ConcreteScheduler::with_config(config(), compute.clone());

    // A conversation's first turn, retained on the device and then pushed to
    // KV-RAM by a request that needs the whole sequence: 1200 tokens, opener
    // at 1150, past KV-RAM's 1024-token restore floor.
    let spilled = sched
        .submit(input(tokens(1, 1200), Some(1150), 4), RequestClass::Interactive)
        .unwrap();
    run_to_idle(&mut sched);
    let pressure = sched
        .submit(input(tokens(100_000, 1272), None, 8), RequestClass::Interactive)
        .unwrap();
    run_to_idle(&mut sched);
    // Another conversation's first turn, retained on the device: 100 tokens,
    // opener at 90.
    let kept = sched
        .submit(input(tokens(10_000, 100), Some(90), 4), RequestClass::Interactive)
        .unwrap();
    run_to_idle(&mut sched);

    // A lane decoding through everything below, so the prefill runs at the
    // serving width.
    let decoder = sched
        .submit(input(tokens(600_000, 10), None, 100), RequestClass::Interactive)
        .unwrap();
    sched.advance();
    // The holder: 300 tokens, several chunks, nothing to reuse.
    let holder = sched
        .submit(input(tokens(200_000, 300), None, 4), RequestClass::Agent)
        .unwrap();
    sched.advance();
    // The queue that forms behind it.
    let plain_interactive = sched
        .submit(input(tokens(300_000, 10), None, 4), RequestClass::Interactive)
        .unwrap();
    let plain_agent = sched
        .submit(input(tokens(300_100, 12), None, 4), RequestClass::Agent)
        .unwrap();
    // The kept conversation's next turn: its opener, then 23 new tokens. Its
    // prompt is wider than a chunk, its tail past the claim is not.
    let device_claimant = sched
        .submit(
            input([tokens(10_000, 90), tokens(10_500, 23)].concat(), Some(110), 4),
            RequestClass::Interactive,
        )
        .unwrap();
    // The spilled conversation's next turn: its opener, then 100 new tokens.
    let kv_ram_claimant = sched
        .submit(
            input([tokens(1, 1150), tokens(50_001, 100)].concat(), Some(1240), 4),
            RequestClass::Agent,
        )
        .unwrap();
    let question = sched
        .submit(decision(tokens(400_000, 20)), RequestClass::Interactive)
        .unwrap();
    let warm = sched
        .submit(warm_up(tokens(500_000, 30), 28), RequestClass::Interactive)
        .unwrap();
    // Sorted behind the KV-RAM claimant, whose tail is wider than a chunk and
    // so ends the fresh batch.
    let late_agent = sched
        .submit(input(tokens(700_000, 8), None, 4), RequestClass::Agent)
        .unwrap();
    let events = run_to_idle(&mut sched);

    let names = [
        (spilled, "spilled"),
        (pressure, "pressure"),
        (kept, "kept"),
        (decoder, "decoder"),
        (holder, "holder"),
        (plain_interactive, "plain_interactive"),
        (plain_agent, "plain_agent"),
        (device_claimant, "device_claimant"),
        (kv_ram_claimant, "kv_ram_claimant"),
        (question, "question"),
        (warm, "warm"),
        (late_agent, "late_agent"),
    ];
    let expected: Vec<Vec<(&str, u32, usize)>> = vec![
        // The setup, at the solo width: cut at the publish point and at the
        // opener; the pressure at its publish point.
        vec![("spilled", 0, 1136)],
        vec![("spilled", 1136, 14)],
        vec![("spilled", 1150, 50)],
        vec![("pressure", 0, 1264)],
        vec![("pressure", 1264, 8)],
        vec![("kept", 0, 80)],
        vec![("kept", 80, 10)],
        vec![("kept", 90, 10)],
        vec![("decoder", 0, 10)],
        // The holder, alone, at the serving width while the queue waits; its
        // last chunks cut at its publish point.
        vec![("holder", 0, 64)],
        vec![("holder", 64, 64)],
        vec![("holder", 128, 64)],
        vec![("holder", 192, 64)],
        vec![("holder", 256, 32)],
        vec![("holder", 288, 12)],
        // The fresh batch: Interactive before Agent, then arrival; the
        // claimants from their claims, the device claimant's tail within a
        // chunk; ended by the KV-RAM claimant's, which is not.
        vec![
            ("plain_interactive", 0, 10),
            ("device_claimant", 90, 6),
            ("question", 0, 16),
            ("warm", 0, 16),
            ("plain_agent", 0, 12),
            ("kv_ram_claimant", 1150, 64),
        ],
        // Its members cut at a publish point or an opener, one an advance, in
        // arrival order.
        vec![("device_claimant", 96, 14)],
        vec![("device_claimant", 110, 3)],
        vec![("kv_ram_claimant", 1214, 18)],
        vec![("kv_ram_claimant", 1232, 8)],
        vec![("kv_ram_claimant", 1240, 10)],
        vec![("question", 16, 4)],
        vec![("warm", 16, 12)],
        vec![("warm", 28, 2)],
        // What the batch's cut left behind.
        vec![("late_agent", 0, 8)],
    ];
    assert_eq!(calls(&compute, &names), expected);

    // What the workload exercised, so the sequence above covers it.
    assert_eq!(compute.spilled_checkpoints(), vec![spilled], "the pressure's room came from retained state");
    assert_eq!(reuses(&events, device_claimant), vec![(ReuseSource::Device, 90)]);
    assert_eq!(reuses(&events, kv_ram_claimant), vec![(ReuseSource::KvRam, 1150)]);
    assert_eq!(finish(&events, question), (FinishReason::Stop, true));
    assert_eq!(finish(&events, warm), (FinishReason::Stop, false));
}
