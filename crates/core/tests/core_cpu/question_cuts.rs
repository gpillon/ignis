//! GitHub #1032 — a question's prompt is cut the same way whatever the host
//! keeps of it.
//!
//! The leaf reads a chunk under a width ([`WIDTH`]) on other kernels, and the
//! kernels past it sum in spans counted from the chunk's first row, so where
//! a prompt is cut decides the bits of its answer. These tests hold the
//! scheduler to a reading of what the leaf is measured to do
//! (`qwen4_resumed_prompt_gpu`, `qwen4_prompt_cuts_gpu`, and over pictures
//! `decide_repeats_gpu`): two chunks read as one where the cut between them is
//! on a page and both, from a page, are the width or more ([`reading`]),
//! inside a picture as anywhere else. A question's reading must then be the
//! same with nothing kept, on its first ask, on its repeats, over a state
//! other questions kept, and in chunks narrowed while others write.
//!
//! Where the prompt attention reads a key by the chunk it falls in, the 27B's
//! and Flash-Next's, that holds of a question over text alone: one over a
//! picture is cut and kept as before questions had cuts.
//!
//! Seams (ADR 0006): the `Scheduler` trait over a `MockCompute`; no GPU.

use std::collections::HashMap;
use std::sync::Arc;

use ignis_core::compute::ModelFamily;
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
const WIDTH: u32 = 64;
/// The tokens of a template after its generation opener with thinking off.
const CLOSED_THINKING: u32 = 4;

fn config(retained_slots: u32) -> SchedulerConfig {
    SchedulerConfig {
        model: MODEL.into(),
        kv_page_tokens: PAGE,
        gdn_prefill_min_tokens: WIDTH,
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

    /// The chunks `request` prefilled itself, the first from where it resumed.
    fn prefilled(&self, request: RequestId) -> String {
        let jobs = self.compute.prefill_calls();
        let own = jobs.iter().flatten().filter(|job| job.request == request);
        own.map(|job| format!("{}-{}", job.start_position, job.start_position + job.tokens.len() as u32)).collect::<Vec<_>>().join(" ")
    }
}

/// What the leaf computes of a prompt read in `chunks`, as the cuts that move
/// its bits: two chunks read as one where both count their spans from a page
/// and both are the width or more.
fn reading(chunks: &[(u32, u32)]) -> Vec<(u32, u32)> {
    let mut read: Vec<(u32, u32)> = Vec::new();
    for &(start, end) in chunks {
        match read.last_mut() {
            Some(last)
                if last.0 % PAGE == 0 && start % PAGE == 0 && start - last.0 >= WIDTH && end - start >= WIDTH =>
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

/// Held to resume at `kept`, or past it on a number, whose own head is kept
/// beside its evidence.
fn assert_resumed(reads: Reads, resumed: u32, kept: u32, what: &str) {
    match reads {
        Reads::Number => assert!(resumed >= kept, "{what}: {resumed}, not {kept}"),
        Reads::Choice | Reads::Heads => assert_eq!(resumed, kept, "{what}"),
    }
}

#[test]
fn a_question_over_kept_evidence_still_resumes_from_it() {
    for reads in KINDS {
        // The width short of the evidence's end, in whole pages, where the
        // shortest question over it may resume too.
        for (block, turn, kept) in [(700, 130, 576), (700, 90, 576), (2040, 20, 1920), (704, 5, 640)] {
            let mut engine = Engine::new(config(8));
            engine.ask(question(reads, 1, block, 1, turn));
            let next = engine.ask(question(reads, 1, block, 2, turn));
            let what = format!("{reads:?} over {block} tokens of evidence, {turn} of question");
            assert_resumed(reads, engine.resumed(next), kept, &what);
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
fn a_number_leaves_no_checkpoint_at_its_opener_and_resumes_from_its_own_head() {
    let evidence = question(Reads::Number, 1, 700, 1, 130);
    let mut picture = question(Reads::Number, 1, 1017, 1, 40);
    picture.system_block_tokens = Some(12);
    let picture = over_images(picture, &[(16, 1000)]);
    // The last page with 64 tokens left before its end, at 830, and before the
    // picture's, at 1,016.
    for (asked, kept) in [(evidence, 704), (picture, 896)] {
        let mut engine = Engine::new(config(8));
        engine.ask(asked.clone());
        let captured = engine.compute.prefill_calls().iter().flatten().any(|job| job.capture_checkpoint.is_some());
        assert!(!captured, "its opener is four tokens before its end");
        let again = engine.ask(asked.clone());
        assert_eq!((engine.resumed(again), engine.reading(again)), (kept, whole(&asked)));
    }
}

#[test]
fn a_question_resumes_at_an_opener_only_with_the_width_after_it() {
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
        assert!(end - start >= WIDTH, "no last chunk is under the width");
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
        for chunk in [128, 256, 2048] {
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
fn a_question_over_a_picture_rereads_no_more_than_its_last_rows() {
    // The picture ends 1 token before the state does, 91 or 201: a state
    // whose text after it leaves a page of it on both sides is kept there.
    for (images, text, kept) in [
        (&[(16, 4000)][..], 0, 3904),
        (&[(16, 4000)][..], 90, 3904),
        (&[(16, 4000)][..], 200, 4096),
        // The second begins two tokens after the first, off the page grid, and
        // the chunk after that cut ends on it again, at 1,088.
        (&[(16, 1000), (1018, 1000)][..], 0, 1920),
        (&[(16, 1000), (1018, 1000)][..], 90, 1920),
    ] {
        for reads in KINDS {
            for turn in [6, 14, 40, 130] {
                let mut engine = Engine::new(config(8));
                engine.ask(question_over_images(reads, images, text, 1, turn));
                for asked in [2, 1] {
                    let input = question_over_images(reads, images, text, asked, turn);
                    let id = engine.ask(input.clone());
                    let what = format!("{reads:?} over {images:?}, {text} tokens of text, a turn of {turn}");
                    assert_resumed(reads, engine.resumed(id), kept, &what);
                    assert_eq!(engine.reading(id), whole(&input), "{what}");
                }
            }
        }
    }
}

#[test]
fn a_picture_is_cut_at_one_place_whatever_is_kept_of_it() {
    // The text after a picture is most often too short to keep a state in, so
    // it is kept inside the picture, at the cut always made there: a question
    // read whole ends a chunk where another resumes.
    for images in [&[(16, 4000)][..], &[(45, 4000)], &[(70, 100)], &[(16, 1000), (1018, 1000)], &[(16, 1000), (1100, 300)]] {
        for reads in KINDS {
            for turn in [6, 14, 40, 100] {
                let input = question_over_images(reads, images, 0, 1, turn);
                let mut cold = Engine::new(config(0));
                let id = cold.ask(input.clone());
                let alone = cold.chunks()[&id].clone();
                let mut engine = Engine::new(config(8));
                // Its siblings' state, one of them read past the picture's page.
                engine.ask(question_over_images(reads, images, 0, 2, 126));
                engine.ask(question_over_images(reads, images, 0, 3, 6));
                for ask in 0..3 {
                    let id = engine.ask(input.clone());
                    let what = format!("{reads:?} over {images:?}, a turn of {turn}, ask {ask}");
                    assert_eq!(engine.chunks()[&id], alone, "{what}");
                    assert_eq!(engine.resumed(id), alone[alone.len() - 2].1, "{what}");
                }
            }
        }
    }
}

/// The prompt a question's reasoning is written after, over `like`'s evidence:
/// kept at its opener for the read, as the server asks it.
fn reasoning(like: &RequestInput) -> RequestInput {
    let mut asked = chat(like, 4);
    asked.params.question_reasoning = true;
    asked.reuse_boundaries.push(ReuseBoundary::fan_out(asked.opener_tokens.unwrap(), 7));
    asked
}

/// `like` read `tail` tokens after its opener, once it has reasoned.
fn read_after(like: &RequestInput, tail: u32) -> RequestInput {
    let mut read = like.clone();
    let added = tail - (like.tokens.len() as u32 - like.opener_tokens.unwrap());
    read.tokens.extend((0..added).map(|t| 800_000_000 + t));
    read.reuse_boundaries.clear();
    if let Some(multimodal) = &mut read.multimodal {
        assert!(Arc::make_mut(multimodal).append_text(added as usize));
    }
    read
}

#[test]
fn a_reasoned_questions_read_claims_what_its_reasoning_kept_however_short_it_is() {
    for rides in [true, false] {
        for images in [&[][..], &[(16, 1000)][..], &[(16, 1000), (1018, 1000)][..]] {
            let asked = match images {
                [] => question(Reads::Choice, 1, 700, 1, 30),
                images => question_over_images(Reads::Choice, images, 0, 1, 30),
            };
            let opener = asked.opener_tokens.unwrap();
            // The width before the picture's end, or before the prompt's.
            let read_up_to = images.last().map_or(asked.tokens.len() as u32, |&(begin, count)| begin + count);
            let kept = (read_up_to - WIDTH) / PAGE * PAGE;
            for tail in [6, 40, 63, 64, 300] {
                let what = format!("{images:?}, {tail} tokens after the opener, the opener's page rides: {rides}");
                let mut engine = Engine::new(SchedulerConfig { opener_page_rides_capture: rides, ..config(8) });
                engine.ask(reasoning(&asked));
                let read = engine.ask(read_after(&asked, tail));
                let resumed = engine.resumed(read);
                assert_eq!(resumed, if tail < WIDTH { kept } else { opener }, "{what}");
                let (start, end) = *engine.chunks()[&read].last().unwrap();
                assert!(end - start >= WIDTH, "{what}: its last chunk is {} tokens", end - start);
            }
        }
    }
}

#[test]
fn a_question_beside_a_reasoned_one_over_the_same_images_reads_as_it_does_alone() {
    let images: &[(u32, u32)] = &[(16, 300), (318, 200), (700, 700)];
    let asked = question_over_images(Reads::Choice, images, 0, 1, 30);
    let beside = question_over_images(Reads::Number, images, 0, 2, 20);
    for chunk in [128, 2048] {
        let mut engine = Engine::new(SchedulerConfig { serving_chunk_tokens: chunk, ..config(8) });
        engine.ask(reasoning(&asked));
        for input in [&beside, &asked] {
            let id = engine.ask(input.clone());
            assert!(engine.resumed(id) > 700, "it resumes inside the last picture");
            assert_eq!(engine.reading(id), whole(input), "chunks of {chunk}: {:?}", engine.chunks()[&id]);
        }
    }
}

#[test]
fn no_chunk_of_a_question_is_under_the_width_at_any_chunk_the_server_takes() {
    // Pictures of 64 tokens and more, the fewest a picture is resized to, laid
    // at random: a template's few tokens apart, or some text.
    let mut state = 1032u64;
    let mut draw = |least: u32, most: u32| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        least + ((state >> 33) as u32) % (most - least + 1)
    };
    for case in 0..300u32 {
        let mut images = Vec::new();
        let mut at = draw(3, 90);
        for _ in 0..draw(1, 5) {
            let count = draw(64, 260);
            images.push((at, count));
            at += count + if draw(0, 1) == 0 { 2 } else { draw(2, 150) };
        }
        let input = question_over_images(KINDS[case as usize % 3], &images, 0, case, draw(6, 90));
        for (chunk, slots) in [(128, 8), (128, 0), (256, 8), (2048, 8)] {
            let mut engine = Engine::new(SchedulerConfig { serving_chunk_tokens: chunk, ..config(slots) });
            for pass in 0..2 {
                let id = engine.ask(input.clone());
                let chunks = &engine.chunks()[&id];
                let what = format!("{images:?}, {} tokens, chunks of {chunk}, pass {pass}: {chunks:?}", input.tokens.len());
                assert!(chunks.iter().all(|&(start, end)| (WIDTH..=chunk).contains(&(end - start))), "{what}");
                assert_eq!(engine.reading(id), whole(&input), "{what}");
            }
        }
    }
}

/// The load of a model whose prompt attention reads a key by the chunk it
/// falls in: the 27B's and Flash-Next's.
fn keys_by_chunk(retained_slots: u32) -> SchedulerConfig {
    SchedulerConfig { prompt_keys_by_chunk: true, ..config(retained_slots) }
}

#[test]
fn the_27b_and_flash_next_read_a_key_by_the_chunk_it_falls_in_and_qwen4_does_not() {
    assert!(ModelFamily::Qwen38_27b.prompt_keys_by_chunk());
    assert!(ModelFamily::FlashNext.prompt_keys_by_chunk());
    assert!(!ModelFamily::Qwen4_35bA3b.prompt_keys_by_chunk());
}

#[test]
fn where_keys_are_read_by_their_chunk_a_question_over_a_picture_is_cut_and_kept_as_before_it_had_cuts() {
    // Each case's requests one after another, and the chunks each prefilled.
    // Not worked out from the rule: recorded from the scheduler at 83d0e3656,
    // before a question had cuts of its own, by this test.
    let large = [(16, 4000)];
    let choice = |turn: u32| question_over_images(Reads::Choice, &large, 0, 1, turn);
    let scalar = |asked: u32| {
        let mut scalar = question_over_images(Reads::Number, &[(104, 4000)], 0, asked, 20);
        scalar.system_block_tokens = Some(100);
        scalar
    };
    let cases: Vec<(&str, Vec<RequestInput>, &[&str])> = vec![
        ("a readout", vec![choice(14); 3],
            &["0-2048 2048-4031", "0-2048 2048-4031", "0-2048 2048-4031"]),
        ("a readout of the heads, a long question", vec![question_over_images(Reads::Heads, &large, 0, 1, 90); 3],
            &["0-2048 2048-4096 4096-4107", "0-2048 2048-4096 4096-4107", "0-2048 2048-4096 4096-4107"]),
        ("a number", vec![question_over_images(Reads::Number, &large, 0, 1, 14); 3],
            &["0-2048 2048-4027 4027-4031", "4027-4031", "4027-4031"]),
        ("a scalar, whose instructions fill a page", vec![scalar(1), scalar(2), scalar(1)],
            &["0-64 64-2112 2112-4121 4121-4125", "64-2112 2112-4121 4121-4125", "4121-4125"]),
        ("a readout with text after the picture", vec![question_over_images(Reads::Choice, &[(16, 1000)], 200, 1, 130); 3],
            &["0-1216 1216-1280 1280-1347", "1216-1280 1280-1347", "1216-1280 1280-1347"]),
        ("a readout over two pictures", vec![question_over_images(Reads::Choice, &[(16, 1000), (1018, 1000)], 0, 1, 14); 3],
            &["0-1018 1018-2033", "0-1018 1018-2033", "0-1018 1018-2033"]),
        ("a number over two pictures", vec![question_over_images(Reads::Number, &[(16, 1000), (1018, 1000)], 0, 1, 14); 3],
            &["0-1018 1018-2029 2029-2033", "2029-2033", "2029-2033"]),
        ("a readout over a small picture", vec![question_over_images(Reads::Choice, &[(70, 200)], 0, 1, 14); 3],
            &["0-64 64-285", "64-285", "64-285"]),
        ("a number over a small picture", vec![question_over_images(Reads::Number, &[(70, 200)], 0, 1, 14); 3],
            &["0-64 64-281 281-285", "281-285", "281-285"]),
        ("a reasoned readout, its reading short", vec![reasoning(&choice(30)), read_after(&choice(30), 6)],
            &["0-2048 2048-4032 4032-4043 4043-4047", "4043-4049"]),
        ("a reasoned readout, its reading long", vec![reasoning(&choice(30)), read_after(&choice(30), 300)],
            &["0-2048 2048-4032 4032-4043 4043-4047", "4043-4343"]),
    ];
    for (what, asked, prefilled) in &cases {
        let mut engine = Engine::new(keys_by_chunk(8));
        let got: Vec<String> = asked.iter().map(|input| engine.ask(input.clone())).collect::<Vec<_>>().into_iter().map(|id| engine.prefilled(id)).collect();
        assert_eq!(got, *prefilled, "{what}");
        let mut held = Engine::new(config(8));
        let ids: Vec<RequestId> = asked.iter().map(|input| held.ask(input.clone())).collect();
        assert_ne!(ids.iter().map(|&id| held.prefilled(id)).collect::<Vec<_>>(), got, "{what}: a model that does not is cut by the rule");
    }

    // Four at once, the first leaving the others the head of their prompts.
    let mut engine = Engine::new(keys_by_chunk(8));
    let mut together: Vec<RequestInput> = [20, 45, 14, 130]
        .iter()
        .enumerate()
        .map(|(n, &turn)| {
            let mut asked = question_over_images(KINDS[n % 3], &large, 0, n as u32, turn);
            asked.reuse_boundaries.clear();
            asked
        })
        .collect();
    together[0].reuse_boundaries.push(ReuseBoundary::fan_out(4017, 7));
    let ids: Vec<RequestId> = together.into_iter().map(|input| engine.submit(input)).collect();
    engine.finish();
    let got: Vec<String> = ids.into_iter().map(|id| engine.prefilled(id)).collect();
    assert_eq!(got, &["0-2048 2048-4032 4032-4037", "0-2048 2048-4032 4032-4062", "0-2048 2048-4027 4027-4031", "0-2048 2048-4096 4096-4147"], "a fan-out");
}

#[test]
fn where_keys_are_read_by_their_chunk_a_question_over_text_keeps_its_cuts() {
    for (chunk, slots) in [(128, 0), (128, 8), (2048, 0), (2048, 8)] {
        for block in [40, 127, 700, 2040, 5000] {
            for turn in [20, 63, 64, 130] {
                let text = KINDS.map(|reads| question(reads, 1, block, 1, turn));
                let asked: Vec<RequestInput> = text.iter().flat_map(|input| [input.clone(), reasoning(input), read_after(input, 40), input.clone()]).collect();
                let [by_chunk, by_position] = [keys_by_chunk(slots), config(slots)].map(|config| {
                    let mut engine = Engine::new(SchedulerConfig { serving_chunk_tokens: chunk, ..config });
                    let ids: Vec<RequestId> = asked.iter().map(|input| engine.ask(input.clone())).collect();
                    ids.into_iter().map(|id| engine.prefilled(id)).collect::<Vec<_>>()
                });
                assert_eq!(by_chunk, by_position, "{block} tokens of evidence, {turn} of question, chunks of {chunk}, {slots} slots");
            }
        }
    }
}

#[test]
fn a_backend_that_reads_every_width_alike_moves_no_cut() {
    let mut engine = Engine::new(SchedulerConfig { gdn_prefill_min_tokens: 1, ..config(8) });
    let id = engine.ask(question(Reads::Choice, 1, 700, 1, 69));
    assert_eq!(engine.chunks()[&id], [(0, 640), (640, 704), (704, 769)]);
}
