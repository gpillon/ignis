//! GitHub #1032 — a question's prompt is cut the same way whatever the host
//! keeps of it.
//!
//! The leaf reads a chunk under the prompt route's width on other kernels, and
//! the route sums in spans counted from the chunk's first row, so where a
//! prompt is cut decides the bits of its answer. These tests hold the
//! scheduler to a reading of what the leaf is measured to do
//! (`qwen4_resumed_prompt_gpu`, `qwen4_prompt_cuts_gpu`): two chunks read as
//! one where the cut between them is on a page and both, from a page, are the
//! width or more ([`reading`]). A question's reading must then be the same
//! with nothing kept, on its first ask, on its repeats, over a state other
//! questions kept, and in chunks narrowed while others write.
//!
//! Seams (ADR 0006): the `Scheduler` trait over a `MockCompute`; no GPU.

use std::collections::HashMap;
use std::sync::Arc;

use ignis_core::constrained::Schedule;
use ignis_core::forced_literal::ForcedLiteral;
use ignis_core::pointing::{AttentionQuery, PointingHead};
use ignis_core::structured::{AnswerGrammar, StructuredKind};
use ignis_core::types::{DecodeParams, RequestClass, RequestId, RequestInput, ReuseBoundary, SchedEvent, TokenId};
use ignis_core::vision::{Grid, MediaItem, Multimodal, TokenSpan};
use ignis_core::{ConcreteScheduler, DecisionRead, MockCompute, Scheduler, SchedulerConfig};
use ignis_grammar::{GrammarCache, Vocab, VocabEntry, DEFAULT_CACHE_BYTES};

const MODEL: &str = "qwen4-35b-a3b";
const PAGE: u32 = 64;
/// `ignis::gdn_prefill::kMinTokens`, the leaf's own.
const ROUTE: u32 = 64;
/// The tokens of a template after its generation opener with thinking off.
const CLOSED_THINKING: u32 = 4;

fn config(retained_slots: u32) -> SchedulerConfig {
    SchedulerConfig {
        model: MODEL.into(),
        kv_page_tokens: PAGE,
        prompt_route_tokens: ROUTE,
        kv_capacity_pages: 4096,
        max_sequence_tokens: 32_768,
        serving_chunk_tokens: 2048,
        opener_page_rides_capture: true,
        retained_slots,
        ..SchedulerConfig::default()
    }
}

/// What a question reads at its prompt's end.
#[derive(Clone, Copy, Debug)]
enum Reads {
    Choice,
    Heads,
    Number,
}

/// A question of `turn` tokens numbered `asked` over the evidence `evidence`,
/// `block` tokens in the system block, as `/v1/decide` renders one over a JSON
/// state: the evidence, the question, the opener and the closed thinking.
fn question(reads: Reads, evidence: u32, block: u32, asked: u32, turn: u32) -> RequestInput {
    let mut tokens: Vec<TokenId> = (0..block).map(|t| 1_000_000 * evidence + t).collect();
    tokens.extend((0..turn).map(|t| 500_000_000 + 1_000 * asked + t));
    let len = tokens.len() as u32;
    let (decision, constrained) = match reads {
        Reads::Choice => (Some(DecisionRead::Answers(Arc::from(vec![32, 33, 34]))), None),
        Reads::Heads => (
            Some(DecisionRead::Attention(AttentionQuery {
                head: PointingHead { gqa_ordinal: 0, query_head: 0 },
                key_begin: 0,
                key_count: 1,
                set: None,
            })),
            None,
        ),
        Reads::Number => (None, Some(Arc::new(Schedule::new(vec![vec![10, 11], vec![12]]).expect("a schedule")))),
    };
    RequestInput {
        model: MODEL.into(),
        tokens,
        params: DecodeParams::default(),
        multimodal: None,
        opener_tokens: Some(len - CLOSED_THINKING),
        user_turn_tokens: Some(block),
        system_block_tokens: Some(block),
        reuse_boundaries: Vec::new(),
        decision,
        constrained,
        forced_literal: None,
        grammar: None,
        warm_up: false,
    }
}

/// The same prompt asked by a chat: it generates.
fn chat(like: &RequestInput, max_tokens: u32) -> RequestInput {
    RequestInput {
        params: DecodeParams { max_tokens: Some(max_tokens), ..DecodeParams::default() },
        decision: None,
        constrained: None,
        ..like.clone()
    }
}

/// [`question`] with images of `images` (first token, tokens) in its prompt.
fn over_images(mut asked: RequestInput, images: &[(u32, u32)]) -> RequestInput {
    let len = asked.tokens.len();
    let media = images
        .iter()
        .map(|&(begin, count)| MediaItem {
            grid: Grid { t: 1, h: 2, w: 2 * count },
            token_span: TokenSpan { begin: begin as usize, count: count as usize },
            patches: vec![0; 4 * count as usize * 1536],
            content_digest: [begin as u8; 32],
        })
        .collect();
    let positions = (0..3).flat_map(|_| 0..len as i32).collect();
    asked.multimodal = Some(Arc::new(Multimodal { positions, rope_delta: 0, media }));
    asked
}

struct Engine {
    sched: ConcreteScheduler,
    compute: Arc<MockCompute>,
}

impl Engine {
    fn new(config: SchedulerConfig) -> Self {
        let compute = Arc::new(MockCompute::new());
        Self { sched: ConcreteScheduler::with_config(config, compute.clone()), compute }
    }

    fn submit(&mut self, input: RequestInput) -> RequestId {
        self.sched.submit(input, RequestClass::Agent).expect("admitted")
    }

    fn finish(&mut self) -> Vec<SchedEvent> {
        let mut events = Vec::new();
        for _ in 0..2_000 {
            if self.sched.is_idle() {
                return events;
            }
            events.extend(self.sched.advance());
        }
        panic!("the engine never went idle");
    }

    fn ask(&mut self, input: RequestInput) -> RequestId {
        let id = self.submit(input);
        self.finish();
        id
    }

    /// The chunks a request's prompt was read in, those of the state it
    /// resumed from included: `(start, end)`, in order.
    fn chunks(&self) -> HashMap<RequestId, Vec<(u32, u32)>> {
        let mut chunks: HashMap<RequestId, Vec<(u32, u32)>> = HashMap::new();
        for job in self.compute.prefill_calls().iter().flatten() {
            let claim = job
                .shared_prefix
                .as_ref()
                .map(|claim| (claim.publisher, claim.tokens))
                .or(job.checkpoint.as_ref().map(|claim| (claim.publisher, claim.tokens)));
            if let Some((publisher, tokens)) = claim {
                let kept: Vec<_> = chunks[&publisher].iter().copied().filter(|&(_, end)| end <= tokens).collect();
                assert_eq!(kept.last().map(|&(_, end)| end), Some(tokens), "kept where a chunk ended");
                chunks.insert(job.request, kept);
            }
            let end = job.start_position + job.tokens.len() as u32;
            chunks.entry(job.request).or_default().push((job.start_position, end));
        }
        chunks
    }

    /// The first token `request` prefilled: what it resumed from before it.
    fn resumed(&self, request: RequestId) -> u32 {
        self.compute.prefill_calls().iter().flatten().find(|job| job.request == request).expect("prefilled").start_position
    }

    fn reading(&self, request: RequestId) -> Vec<(u32, u32)> {
        reading(&self.chunks()[&request])
    }
}

/// What the leaf computes of a prompt read in `chunks`, as the cuts that move
/// its bits: two chunks read as one where both count their spans from a page
/// and both are the prompt route's width or more.
fn reading(chunks: &[(u32, u32)]) -> Vec<(u32, u32)> {
    let mut read: Vec<(u32, u32)> = Vec::new();
    for &(start, end) in chunks {
        match read.last_mut() {
            Some(last)
                if last.0 % PAGE == 0 && start % PAGE == 0 && start - last.0 >= ROUTE && end - start >= ROUTE =>
            {
                last.1 = end;
            }
            _ => read.push((start, end)),
        }
    }
    read
}

/// `input` read with nothing kept, in chunks wider than it.
fn whole(input: &RequestInput) -> Vec<(u32, u32)> {
    let mut engine = Engine::new(SchedulerConfig { serving_chunk_tokens: 16_384, ..config(0) });
    let id = engine.ask(input.clone());
    engine.reading(id)
}

const KINDS: [Reads; 3] = [Reads::Choice, Reads::Heads, Reads::Number];

#[test]
fn a_question_reads_the_same_on_every_ask_and_with_nothing_kept() {
    for reads in KINDS {
        for block in [40, 64, 127, 128, 190, 700, 2040, 5000] {
            for turn in [20, 50, 63, 64, 65, 90, 130, 200] {
                let what = format!("{reads:?} over {block} tokens of evidence and {turn} of question");
                let asked = question(reads, 1, block, 1, turn);
                let len = block + turn;
                assert_eq!(whole(&asked), [(0, len)], "{what}: nothing imposes a cut of it");
                let mut engine = Engine::new(config(8));
                for pass in 0..3 {
                    let id = engine.ask(asked.clone());
                    assert_eq!(engine.reading(id), [(0, len)], "{what}, pass {pass}: {:?}", engine.chunks()[&id]);
                }
            }
        }
    }
}

#[test]
fn a_question_over_kept_evidence_still_resumes_from_it() {
    for reads in KINDS {
        for (block, turn, kept) in [(700, 130, 640), (700, 90, 640), (2040, 20, 1984), (704, 70, 704)] {
            let mut engine = Engine::new(config(8));
            engine.ask(question(reads, 1, block, 1, turn));
            let next = engine.ask(question(reads, 1, block, 2, turn));
            assert_eq!(engine.resumed(next), kept, "{reads:?} over {block} tokens of evidence, {turn} of question");
        }
    }
}

#[test]
fn questions_of_every_length_over_one_evidence_read_as_each_would_alone() {
    for block in [100, 700, 2040, 4100] {
        let asked: Vec<RequestInput> = [20, 45, 63, 64, 90, 130, 200, 30]
            .iter()
            .enumerate()
            .map(|(n, &turn)| question(KINDS[n % 3], 1, block, n as u32, turn))
            .collect();
        let mut engine = Engine::new(config(8));
        // Together, so what one publishes is claimed by its live siblings;
        // then twice more over what they left.
        for pass in 0..3 {
            let ids: Vec<RequestId> = asked.iter().map(|input| engine.submit(input.clone())).collect();
            engine.finish();
            for (input, id) in asked.iter().zip(ids) {
                let len = input.tokens.len() as u32;
                assert_eq!(engine.reading(id), [(0, len)], "{block} tokens of evidence, pass {pass}, {len} in all");
            }
        }
    }
}

#[test]
fn a_question_in_chunks_narrowed_while_a_chat_writes_reads_as_it_does_alone() {
    // 128 is the narrowest chunk the server takes. With no slot nothing is
    // published, so the chunks alone cut the prompt.
    for (chunk, slots) in [(128, 0), (128, 8), (256, 0), (256, 8), (1024, 0), (1024, 8)] {
        for reads in KINDS {
            for turn in [20, 63, 65, 129, 190] {
                let narrow =
                    SchedulerConfig { serving_chunk_tokens: chunk, solo_chunk_tokens: Some(2048), ..config(slots) };
                let mut engine = Engine::new(narrow);
                engine.submit(chat(&question(reads, 9, 300, 9, 40), 400));
                for _ in 0..8 {
                    engine.sched.advance();
                }
                let asked = question(reads, 1, 1100, 1, turn);
                let id = engine.submit(asked.clone());
                engine.finish();
                assert!(engine.chunks()[&id].len() > 1, "read in chunks of {chunk}");
                let len = asked.tokens.len() as u32;
                assert_eq!(engine.reading(id), [(0, len)], "{reads:?}, chunks of {chunk}, {slots} slots: {:?}", engine.chunks()[&id]);
            }
        }
    }
}

#[test]
fn a_number_leaves_no_checkpoint_at_its_opener() {
    let mut engine = Engine::new(config(8));
    engine.ask(question(Reads::Number, 1, 700, 1, 130));
    let captured = engine.compute.prefill_calls().iter().flatten().any(|job| job.capture_checkpoint.is_some());
    assert!(!captured, "its opener is four tokens before its end");
}

#[test]
fn a_question_resumes_at_an_opener_only_with_the_routes_width_after_it() {
    // A chat over the question's own text keeps a checkpoint at its opener,
    // which is off the page grid.
    for (after, resumes) in [(CLOSED_THINKING, false), (63, false), (64, true), (300, true)] {
        let asked = question(Reads::Choice, 1, 40, 1, 90);
        let opener = asked.opener_tokens.unwrap();
        let mut engine = Engine::new(config(8));
        engine.ask(chat(&asked, 2));
        let mut read = asked.clone();
        read.tokens.truncate(opener as usize);
        read.tokens.extend((0..after).map(|t| 700_000_000 + t));
        let id = engine.ask(read);
        assert_eq!(engine.resumed(id) == opener, resumes, "{after} tokens after the opener: {:?}", engine.chunks()[&id]);
        let (start, end) = *engine.chunks()[&id].last().unwrap();
        assert!(end - start >= ROUTE, "no last chunk is under the width");
    }
}

/// A grammar over one-character tokens, for a chat held to a JSON schema.
fn json_schema() -> AnswerGrammar {
    let entries = (0..128)
        .map(|id| match id {
            5 => VocabEntry::Control,
            32..=126 => VocabEntry::Text(vec![id as u8]),
            _ => VocabEntry::Absent,
        })
        .collect();
    let cache = GrammarCache::new(Vocab::new(entries, &[5]), DEFAULT_CACHE_BYTES);
    let schema = r#"{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}"#;
    AnswerGrammar::new(cache.json_schema(schema, true).unwrap(), StructuredKind::JsonSchema)
}

#[test]
fn a_chat_held_to_a_schema_or_to_a_tool_call_keeps_its_checkpoint() {
    let free = chat(&question(Reads::Choice, 1, 700, 1, 130), 8);
    let held = RequestInput { grammar: Some(json_schema()), ..free.clone() };
    let forced = RequestInput {
        forced_literal: Some(Arc::new(ForcedLiteral::at_generation(vec![40, 41]).unwrap())),
        ..free.clone()
    };
    for (what, input) in [("free", free), ("a schema", held), ("a forced call", forced)] {
        assert!(!input.is_question(), "{what}");
        let opener = input.opener_tokens.unwrap();
        let mut engine = Engine::new(config(8));
        engine.ask(input.clone());
        let repeat = engine.ask(input);
        assert_eq!(engine.resumed(repeat), opener, "{what}: the repeat resumes at the opener");
    }
}

/// A question numbered `asked` over a state in the user's turn: 12 tokens of
/// system block, the images at `images`, and `text` tokens after the last,
/// with a reuse marker at the end of them, then `turn` of its own.
fn question_over_images(reads: Reads, images: &[(u32, u32)], text: u32, asked: u32, turn: u32) -> RequestInput {
    let state = images.last().map(|&(begin, count)| begin + count).unwrap() + 1 + text;
    let mut asked = question(reads, 1, state, asked, turn);
    asked.system_block_tokens = Some(12);
    asked.reuse_boundaries = vec![ReuseBoundary::retained(state)];
    over_images(asked, images)
}

#[test]
fn a_question_over_images_reads_the_same_whatever_is_kept_of_it() {
    let states: [&[(u32, u32)]; 7] = [
        &[(16, 1000)],
        &[(16, 47)],
        // Two images as a template puts them, a few tokens apart.
        &[(16, 1000), (1018, 1000)],
        // A page boundary between them, and exactly before the second.
        &[(16, 1000), (1100, 1000)],
        &[(16, 1000), (1088, 1000)],
        &[(16, 300), (320, 50), (375, 700)],
        &[(16, 100), (118, 100), (220, 100), (322, 100)],
    ];
    for (images, text) in states.into_iter().flat_map(|images| [(images, 0), (images, 90)]) {
        let asked: Vec<RequestInput> = [14, 40, 63, 64, 70, 130, 200]
            .iter()
            .enumerate()
            .map(|(n, &turn)| question_over_images(KINDS[n % 3], images, text, n as u32, turn))
            .collect();
        for chunk in [256, 2048] {
            let mut engine = Engine::new(SchedulerConfig { serving_chunk_tokens: chunk, ..config(8) });
            for pass in 0..3 {
                let ids: Vec<RequestId> = asked.iter().map(|input| engine.submit(input.clone())).collect();
                engine.finish();
                for (input, id) in asked.iter().zip(ids) {
                    let what = format!("{images:?}, chunks of {chunk}, pass {pass}, {} tokens", input.tokens.len());
                    let read = engine.reading(id);
                    assert_eq!(read, whole(input), "{what}: {:?}", engine.chunks()[&id]);
                    if images.len() == 1 {
                        assert_eq!(read, [(0, input.tokens.len() as u32)], "{what}: one image imposes no cut");
                    }
                }
            }
        }
    }
}

#[test]
fn a_question_over_images_resumes_after_them_where_its_width_is_left() {
    let one: &[(u32, u32)] = &[(16, 1000)];
    // The second begins two tokens after the first, off the page grid, and
    // the chunk after that cut ends on it again, at 1,088.
    let two: &[(u32, u32)] = &[(16, 1000), (1018, 1000)];
    // A state ends 91 tokens past its last image: at 1,107 and at 2,109.
    for (images, turn, kept) in [(one, 130, 1088), (one, 40, 1024), (two, 130, 2048), (two, 14, 2048)] {
        let mut engine = Engine::new(config(8));
        engine.ask(question_over_images(Reads::Choice, images, 90, 1, turn));
        let next = engine.ask(question_over_images(Reads::Choice, images, 90, 2, turn));
        assert_eq!(engine.resumed(next), kept, "{images:?}, a turn of {turn}");
    }
}

#[test]
fn a_backend_that_reads_every_width_alike_moves_no_cut() {
    let mut engine = Engine::new(SchedulerConfig { prompt_route_tokens: 1, ..config(8) });
    let id = engine.ask(question(Reads::Choice, 1, 700, 1, 69));
    assert_eq!(engine.chunks()[&id], [(0, 640), (640, 704), (704, 769)]);
}
