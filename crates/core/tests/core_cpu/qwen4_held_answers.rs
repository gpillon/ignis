//! The scheduler's check and repair with Qwen4-35B-A3B's identity (GitHub
//! #1006, spec #997): the mock answers as this model's leaf does from #1006
//! on -- a prefill's draw and a plain round's keep the scores a repair reads,
//! and no verify run is cut by the host, so a round with a held lane is a
//! plain round for every lane in it, its drafts dropped, until #994 keeps
//! them ([`MockCompute::without_host_cut`]). A held answer comes out as it
//! does with the 27B's identity, whose verify rounds the host cuts
//! (`structured_verify_cut.rs`): the same text, the same misses repaired.
//!
//! Over `MockCompute::with_runs`, as a load with a drafter commits runs, and
//! its scripted "model" ([`MockCompute::script`]). The vocabulary is ASCII,
//! one character a token; the mock's repair ranks what the script was going
//! to write next above the rest, then the vocabulary in order.

use std::sync::Arc;

use ignis_core::structured::{AnswerGrammar, StructuredKind};
use ignis_core::{
    ConcreteScheduler, DecodeParams, FinishReason, MockCompute, RequestClass, RequestId, RequestInput, SchedEvent,
    Scheduler, SchedulerConfig, SpecCounters, TokenId,
};
use ignis_grammar::{Grammar, GrammarCache, Vocab, VocabEntry, DEFAULT_CACHE_BYTES};

/// The model's EOS, a control token.
const STOP: TokenId = 5;
const VOCAB: TokenId = 128;
/// The runs a drafter load's verify rounds commit.
const RUNS: [u32; 3] = [4, 2, 6];

/// Printable ASCII and the line break, each its own code point.
fn json_object() -> Arc<Grammar> {
    let entries = (0..VOCAB)
        .map(|id| match id {
            STOP => VocabEntry::Control,
            10 | 32..=126 => VocabEntry::Text(vec![id as u8]),
            _ => VocabEntry::Absent,
        })
        .collect();
    GrammarCache::new(Vocab::new(entries, &[STOP]), DEFAULT_CACHE_BYTES).json_object()
}

/// The mock as Qwen4-35B-A3B's leaf answers on a load with a drafter.
fn qwen4() -> MockCompute {
    MockCompute::with_runs(&RUNS).without_host_cut()
}

fn encode(text: &str) -> Vec<TokenId> {
    text.bytes().map(TokenId::from).collect()
}

fn text(tokens: &[TokenId]) -> String {
    tokens.iter().map(|&t| char::from(t as u8)).collect()
}

fn scheduler(mock: &Arc<MockCompute>) -> ConcreteScheduler {
    ConcreteScheduler::with_config(SchedulerConfig { model: "m".into(), ..SchedulerConfig::default() }, mock.clone())
}

fn submit(sched: &mut ConcreteScheduler, grammar: Option<&Arc<Grammar>>, max_tokens: u32) -> RequestId {
    sched
        .submit(
            RequestInput {
                decision: None,
                multimodal: None,
                opener_tokens: None,
                user_turn_tokens: None,
                system_block_tokens: None,
                reuse_boundaries: Vec::new(),
                model: "m".into(),
                tokens: vec![1, 2, 3],
                params: DecodeParams { max_tokens: Some(max_tokens), ..DecodeParams::default() },
                constrained: None,
                forced_literal: None,
                grammar: grammar.map(|g| AnswerGrammar::new(g.clone(), StructuredKind::JsonObject)),
                warm_up: false,
            },
            RequestClass::Interactive,
        )
        .expect("submit")
}

fn run_to_idle(sched: &mut ConcreteScheduler) -> Vec<SchedEvent> {
    let mut events = Vec::new();
    for _ in 0..1000 {
        if sched.is_idle() {
            return events;
        }
        events.extend(sched.advance());
    }
    panic!("the scheduler never went idle: {events:?}");
}

fn emitted(events: &[SchedEvent], id: RequestId) -> Vec<TokenId> {
    events
        .iter()
        .filter_map(|e| match e {
            SchedEvent::Token { request, token } if *request == id => Some(*token),
            _ => None,
        })
        .collect()
}

fn done(events: &[SchedEvent], id: RequestId) -> (FinishReason, Option<SpecCounters>) {
    events
        .iter()
        .find_map(|e| match e {
            SchedEvent::Done { request, reason, spec, .. } if *request == id => Some((*reason, *spec)),
            _ => None,
        })
        .unwrap_or_else(|| panic!("request {id} never finished: {events:?}"))
}

/// The request's misses, and how many of them were repaired.
fn misses(events: &[SchedEvent], id: RequestId) -> (usize, usize) {
    let repairs: Vec<Option<u32>> = events
        .iter()
        .filter_map(|e| match e {
            SchedEvent::Miss { request, repair_micros } if *request == id => Some(*repair_micros),
            _ => None,
        })
        .collect();
    (repairs.len(), repairs.iter().flatten().count())
}

/// The script's first token misses (the prefill's draw: an object opens with
/// its brace), and so does its `x` after the 4, a plain round's draw. Each is
/// repaired from the scores its call kept, the answer goes on from the
/// repaired token, and it is the answer the 27B's identity writes with its
/// verify runs cut by the host. The held request's rounds are all plain.
#[test]
fn a_held_answers_misses_are_repaired_on_plain_rounds_into_the_answer_the_27b_writes() {
    let grammar = json_object();
    let script = "Sure: {\"name\": \"Tom\", \"legs\": 4x, \"toys\": [1, 2]}\n\nDone.";
    let answer = |mock: MockCompute| {
        let mock = Arc::new(mock);
        let mut sched = scheduler(&mock);
        let id = submit(&mut sched, Some(&grammar), 128);
        mock.script(id, &encode(script));
        let events = run_to_idle(&mut sched);
        let (reason, spec) = done(&events, id);
        (text(&emitted(&events, id)), reason, misses(&events, id), mock.repair_calls(), mock.cut_calls().len(), spec)
    };
    let (qwen4_text, qwen4_reason, qwen4_misses, repairs, cuts, spec) = answer(qwen4());
    let (text_27b, reason_27b, misses_27b, repairs_27b, cuts_27b, _) = answer(MockCompute::with_runs(&RUNS));

    assert_eq!((&qwen4_text, qwen4_reason, qwen4_misses), (&text_27b, reason_27b, misses_27b), "the answer, its finish, its misses");
    assert_eq!(repairs.len(), repairs_27b.len(), "the same misses repaired");
    assert!(!repairs[0].permitted.permits(TokenId::from(b'S')), "the first repair is the prefill's draw's, an S");
    assert!(qwen4_text.trim_start().starts_with('{'), "the prefill's draw was repaired: {qwen4_text:?}");
    assert!(qwen4_misses.0 >= 2 && qwen4_misses.0 == qwen4_misses.1, "every miss repaired: {qwen4_misses:?}");
    assert_eq!(qwen4_reason, FinishReason::Stop);
    let object: serde_json::Value =
        serde_json::from_str(&qwen4_text).unwrap_or_else(|e| panic!("not JSON ({e}): {qwen4_text:?}"));
    assert!(object.is_object(), "{qwen4_text:?}");
    assert!(cuts_27b > 0, "the 27B's identity cuts its verify runs");
    assert_eq!(cuts, 0, "no run is shown to a host that cuts none");
    assert_eq!(spec, None, "a held lane decodes without drafts until #994: {spec:?}");
}

/// Beside a held answer a free request writes what it writes alone: the
/// rounds it shares with the held lane are plain, and its text is the same.
#[test]
fn beside_a_held_answer_a_free_request_writes_what_it_writes_alone() {
    let grammar = json_object();
    let alone = {
        let mock = Arc::new(qwen4());
        let mut sched = scheduler(&mock);
        let id = submit(&mut sched, None, 24);
        let events = run_to_idle(&mut sched);
        let (reason, spec) = done(&events, id);
        assert!(spec.is_some_and(|spec| spec.drafted > 0), "alone it drafts: {spec:?}");
        (emitted(&events, id), reason)
    };
    let mock = Arc::new(qwen4());
    let mut sched = scheduler(&mock);
    let free = submit(&mut sched, None, 24);
    let held = submit(&mut sched, Some(&grammar), 24);
    mock.script(held, &encode("{\"a\": [1, 2, 3x]}"));
    let events = run_to_idle(&mut sched);

    assert_eq!((emitted(&events, free), done(&events, free).0), alone, "the free request's tokens and finish");
    assert_eq!(text(&emitted(&events, held)), "{\"a\": [1, 2, 3]}", "the held answer, its misses repaired");
    let (missed, repaired) = misses(&events, held);
    assert!(missed >= 1 && repaired == missed, "{missed} misses, {repaired} repaired");
    assert!(mock.cut_calls().is_empty());
}
