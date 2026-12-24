//! GitHub #878: a prompt chunk's forward as one captured graph
//! (`kernel/src/flash_next/prefill_graph.h`), held to the eager chunk on the
//! real artifacts, Qwen4-35B-A3B's and Flash-Next's, at the served chunk of
//! 2,048 tokens, each span on the leaf's route (its n-gram rows gathered when
//! its first chunk asks for them):
//!
//! - **A graphed chunk prefills as an eager one**, bit for bit: each span's
//!   last position's logits and the sequences' state, spans of one chunk as
//!   the server sends them and a span of several, on a load whose experts all
//!   fit and (Qwen4-35B-A3B) on one whose expert cache moves experts during
//!   the prompt.
//! - **Overtakes and prompt reuse behave as before**: two sequences' spans
//!   alternating chunk by chunk, and spans after a restored snapshot, prefill
//!   as their eager twins do.
//! - **The next span's exec readied ahead** (GitHub #951): spans as the
//!   server sends a prompt (each with the prompt's next token, drawing
//!   nothing, but the last) run each later full span on the exec its
//!   predecessor readied while the card ran it, which checking holds to the
//!   span's own capture node for node; a prompt's first span captures at its
//!   call; its ragged last one, a shape no kept exec has, runs eagerly, and
//!   the load counts it so; two sequences' spans alternating, a round between
//!   two spans and the switch turned between them leave the exec readied
//!   unlaunched, the span capturing at its call; no graph fails.
//! - **A graphed chunk's n-gram rows come after its launch** (GitHub #951):
//!   the graph waits for them at its n-gram layer, so a fill slower than the
//!   launches before that layer (the fill sleeping first) still gives the
//!   eager chunk's bits; and a launch that returns only once the card has run
//!   its graph (GitHub #961) ends, the graph's node running the fill itself.
//! - **The execs' memory is within the plan's line**
//!   (`ignis_core::vram::prefill_graph_bytes`), read two ways (GitHub #1024):
//!   what the leaf plans them at by their node counts, on every load, and what
//!   the process's own device memory grew by while the process's first load,
//!   Qwen4-35B-A3B's solo read of the widest spans, made its own ([`the_execs_took_no_more_than_planned`]), so execs that
//!   outgrow their plan fail here.
//! - **A load with a DFlash2 drafter** (GitHub #974) runs as graphs the chunks
//!   its drafter's window keeps nothing of, by the floor each span carries, and
//!   the tapped ones eagerly, with the eager read's state and window.
//! - **A fill that fails fails its span with its error**, after its graph's
//!   launch, which its gate lets run on, and the graphs serve on.
//! - **A chunk whose capture fails runs eagerly, its host side once**: a
//!   forward that fails under capture at its last layer (a test tap that
//!   copies to pageable memory) leaves nothing a second run sees twice -- the
//!   residency's steps are device work and the joins its capture rules name,
//!   the n-gram rows are filled only after a launch -- so the chunk and the
//!   eager chunks after it prefill as the eager twin does, the tap writing its
//!   rows once, and the load's graphs are off, naming why.
//!
//! It prints what the graphs cost and saved (capture, update, instantiation,
//! a chunk's time graphed and eager) for #878's finding; the served speed is
//! #811's command's.
//!
//! Qwen4-35B-A3B's loads are one test, Flash-Next's another (GitHub #951), so
//! that either runs alone. Machine-local: the directory `IGNIS_QWEN4_DIR`
//! names and the directory `IGNIS_FLASH_NEXT_DIR` names; the
//! real artifacts are on the owner's machine only, so CI cannot have these.
//! Explicit GPU profile (ADR 0006): outside `IGNIS_GPU_PROFILE=1` a missing
//! artifact or GPU is a skip, under it a failure.

#![cfg(feature = "cuda")]

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use ignis_artifact::{machine_path, CudaDevice};
use ignis_core::flash_next::{artifact_in, qwen4_dir, qwen4_test_artifact, qwen4_test_options, DeferredRows, EngineOptions, FlashNextEngine};
use ignis_core::gpu_profile;
use ignis_core::ngram::NgramContext;
use ignis_core::seq::Seq;
use ignis_core::speculation::{FlashNextSpeculation, SpeculativeBackend};
use ignis_core::step::PrefillGraphsSwitch;

#[path = "support/process_vram.rs"]
mod process_vram;
use process_vram::process_vram_bytes;

/// The served chunk (the `rtx5090` profile's Qwen4-35B-A3B `prefill_chunk`).
const CHUNK: usize = 2048;

fn flash_next_dir() -> PathBuf {
    machine_path("IGNIS_FLASH_NEXT_DIR")
}

fn prompt(len: usize, salt: u32) -> Vec<u32> {
    (0..len as u32).map(|i| 1000 + (i * 7919 + salt * 104_729) % 60_000).collect()
}

fn median(mut times: Vec<Duration>) -> Duration {
    times.sort();
    times.get(times.len() / 2).copied().unwrap_or_default()
}

/// GitHub #1024: the measured side of the plan's line, which the leaf's own
/// `peak_exec_bytes` (its plan) cannot give: what the process's device memory
/// grew by since `before` ([`process_vram_bytes`], read with the load's buffers
/// in use and no exec made). Not the card's free memory, which other programs
/// move. It counts whatever else the process took meanwhile, so it errs above
/// the execs' own; and it holds for the process's first load alone, since the
/// driver makes a later one's execs out of what the loads before it gave back
/// (0 bytes read for execs planned at 24 MiB, after another load). Held to the
/// plan's own figure, `planned`, and to the line. Nothing is held where the
/// system tells no figure for the process.
fn the_execs_took_no_more_than_planned(before: Option<u64>, planned: u64, what: &str) {
    let (Some(before), Some(after)) = (before, process_vram_bytes()) else {
        println!("{what}: the execs planned at {planned} bytes at most; the process's own memory is not told here, nothing measured");
        return;
    };
    let took = after as i64 - before as i64;
    let line = ignis_core::vram::prefill_graph_bytes();
    println!("{what}: the process took {took} bytes making its execs, planned at {planned} at most (the line {line})");
    assert!(took > 0, "{what}: the process took {took} bytes for its execs: the reading measured nothing");
    assert!(took as u64 <= planned, "{what}: the process took {took} bytes for its execs, planned at {planned} at most");
    assert!(took as u64 <= line, "{what}: the process took {took} bytes for its execs, past the plan's line of {line}");
}

/// What a sequence's spans gave: each span's last logits and time, and the
/// state after each span.
struct Spans {
    logits: Vec<Vec<f32>>,
    times: Vec<Duration>,
    states: Vec<Vec<u8>>,
    contexts: Vec<NgramContext>,
}

impl Spans {
    fn new() -> Self {
        Self { logits: Vec::new(), times: Vec::new(), states: Vec::new(), contexts: Vec::new() }
    }

    /// One span of `tokens` on `seq`, kept.
    fn span(&mut self, engine: &FlashNextEngine, seq: &mut Seq<'_>, context: &mut NgramContext, tokens: &[u32], what: &str) {
        self.span_with(engine, seq, context, tokens, DeferredRows::default(), what);
    }

    /// GitHub #951: one span of `tokens` on `seq` as the server sends a
    /// prompt's ([`FlashNextEngine::span_served`]), the span after it named
    /// `next_span` tokens (0: none named): the state after it, and its logits
    /// when it draws (`next` none).
    #[allow(clippy::too_many_arguments)]
    fn served(
        &mut self, engine: &FlashNextEngine, seq: &mut Seq<'_>, context: &mut NgramContext, tokens: &[u32], next: Option<u32>,
        next_span: u32, deferred: DeferredRows, what: &str,
    ) {
        let began = Instant::now();
        let logits =
            engine.span_served(seq, context, tokens, next, next_span, 0, deferred).unwrap_or_else(|e| panic!("{what}: {e}"));
        self.times.push(began.elapsed());
        self.logits.extend(logits);
        self.states.push(seq.snapshot().unwrap_or_else(|e| panic!("{what}: snapshot: {e:?}")));
        self.contexts.push(context.clone());
    }

    /// [`Self::span`] with its fill acting as `deferred` says.
    fn span_with(
        &mut self, engine: &FlashNextEngine, seq: &mut Seq<'_>, context: &mut NgramContext, tokens: &[u32], deferred: DeferredRows,
        what: &str,
    ) {
        let began = Instant::now();
        let logits = engine.span_at(seq, context, tokens, deferred).unwrap_or_else(|e| panic!("{what}: {e}"));
        self.times.push(began.elapsed());
        self.logits.push(logits);
        self.states.push(seq.snapshot().unwrap_or_else(|e| panic!("{what}: snapshot: {e:?}")));
        self.contexts.push(context.clone());
    }
}

/// `tokens` in spans of one chunk on a fresh sequence, as the server sends a
/// prompt.
fn chunked(engine: &FlashNextEngine, tokens: &[u32], what: &str) -> Spans {
    let (mut seq, mut context) = engine.sequence().unwrap_or_else(|e| panic!("{what}: {e}"));
    let mut spans = Spans::new();
    for (i, span) in tokens.chunks(CHUNK).enumerate() {
        spans.span(engine, &mut seq, &mut context, span, &format!("{what}: span {i}"));
    }
    spans
}

/// Where two snapshots of one geometry first differ: the section's kind
/// (`kernel/include/ignis_seq_sections.h`) and the byte within it, read from
/// the blob's own header and section records; `None` when they are equal.
fn first_difference(x: &[u8], y: &[u8]) -> Option<String> {
    let at = x.iter().zip(y).position(|(a, b)| a != b).or((x.len() != y.len()).then_some(x.len().min(y.len())))?;
    let word = |offset: usize| u32::from_le_bytes(x[offset..offset + 4].try_into().unwrap()) as usize;
    let long = |offset: usize| u64::from_le_bytes(x[offset..offset + 8].try_into().unwrap()) as usize;
    let (header, record, count) = (word(12), word(16), word(20));
    let section = (0..count).map(|i| header + i * record).find(|&r| (long(r + 8)..long(r + 8) + long(r + 16)).contains(&at));
    Some(match section {
        Some(r) => format!("section kind {} at byte {} of {}", word(r), at - long(r + 8), long(r + 16)),
        None => format!("byte {at}, in no section (the header)"),
    })
}

/// The graphs' counters, read without moving the switch.
fn graphs(engine: &FlashNextEngine) -> ignis_core::step::PrefillGraphs {
    engine.prefill_graphs(PrefillGraphsSwitch::Leave).expect("the graphs' counters")
}

fn check(path: &Path, cache: Option<u64>, last: LastLayer) {
    let what = match cache {
        Some(bytes) => format!("{} (expert cache {} GiB)", path.display(), bytes >> 30),
        None => path.display().to_string(),
    };
    let defaults = EngineOptions::default();
    let options = EngineOptions {
        prefill_chunk_tokens: CHUNK as u32,
        max_context_tokens: 16 * 1024,
        decode_lanes: 2,
        expert_cache_bytes: cache.unwrap_or(defaults.expert_cache_bytes),
        ..defaults
    };
    let engine = match FlashNextEngine::load_artifact(path, options) {
        Ok(engine) => engine,
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("load {what}: {e}"));
            return;
        }
    };
    let loaded = engine.prefill_graphs(Some(false)).expect("the switch");
    assert!(loaded.on, "{what}: on from the load");
    assert_eq!((loaded.graphed, loaded.instantiated, loaded.failed), (0, 0, 0), "{what}: nothing ran yet");

    // Two prompts of 3 and 2 full chunks and a ragged one, which ends inside
    // a KV page (64 tokens) and inside an indexer block (4): a snapshot
    // carries its last page whole, past the frontier, which alloc zeroes, the
    // indexer's block keys with the KV planes (the review of #866), so twins
    // on other pages hold the same bytes there.
    let a = prompt(3 * CHUNK + 11 * 64 + 37, 1);
    let b = prompt(2 * CHUNK + 5 * 64 + 13, 2);
    let full = |tokens: &[u32]| (tokens.len() / CHUNK) as u64;
    let chunks = |tokens: &[u32]| tokens.len().div_ceil(CHUNK) as u64;
    let spans_a: Vec<&[u32]> = a.chunks(CHUNK).collect();
    let spans_b: Vec<&[u32]> = b.chunks(CHUNK).collect();
    let quiet = |_: usize| DeferredRows::default();

    // The eager twins: graphs off.
    let eager_a = served(&engine, &a, quiet, |_| {}, &format!("{what}: eager a"));
    let eager_b = served(&engine, &b, quiet, |_| {}, &format!("{what}: eager b"));
    let drawn_a = chunked(&engine, &a, &format!("{what}: eager a, each span drawing"));
    let (mut seq, mut context) = engine.sequence().unwrap();
    let eager_whole = engine.span_at(&mut seq, &mut context, &a, DeferredRows::default()).expect("eager whole span");
    let eager_whole_state = seq.snapshot().unwrap();
    drop(seq);
    assert_eq!(graphs(&engine).graphed, 0, "{what}: the eager spans ran no graph");
    // GitHub #951: and the load counted every chunk of them eager: a's three times, b's once.
    let eager = graphs(&engine).eager - loaded.eager;
    assert_eq!(eager, 3 * chunks(&a) + chunks(&b), "{what}: every chunk eager: {:?}", graphs(&engine));

    // GitHub #951: one sequence's spans as the server sends a prompt, the graphs checking each exec
    // readied ahead against the chunk's own capture. The first span (dense attention) captures at its
    // call, of the load's widest width, and readies the next span's exec while the card runs it; each
    // later full span launches the exec its predecessor readied; the ragged last span is a shape no
    // kept exec has, and runs eagerly.
    let on = engine.prefill_graphs(PrefillGraphsSwitch::Checking).expect("the switch");
    let graphed_a = served(&engine, &a, quiet, |_| {}, &format!("{what}: graphed a"));
    let graphed_b = served(&engine, &b, quiet, |_| {}, &format!("{what}: graphed b"));
    for (name, graphed, eager) in [("a", &graphed_a, &eager_a), ("b", &graphed_b, &eager_b)] {
        same_spans(graphed, eager, &format!("{what}: {name}, graphed against eager"), &engine);
    }
    let readied = graphs(&engine);
    let ahead = (full(&a) - 1) + (full(&b) - 1);
    assert_eq!(readied.ahead - on.ahead, ahead, "{what}: every later full span ran the exec readied for it: {readied:?}");
    assert_eq!(readied.graphed - on.graphed, full(&a) + full(&b), "{what}: and each first span at its call: {readied:?}");
    assert_eq!(readied.eager - on.eager, 2, "{what}: each prompt's ragged last span eager: {readied:?}");
    assert_eq!(readied.ahead_missed - on.ahead_missed, 2, "{what}: the exec readied for a ragged span missed: {readied:?}");
    assert_eq!(
        (readied.ahead_checked - on.ahead_checked, readied.ahead_mismatched - on.ahead_mismatched),
        (ahead, 0),
        "{what}: each exec readied ahead was the chunk's own capture, node for node: {readied:?}"
    );
    assert!(readied.ahead_time > Duration::ZERO, "{what}: the host's time readying them counted apart: {readied:?}");

    // GitHub #951: a solo read's spans of mixed widths, each naming the span after it as the scheduler
    // does: every span after the first launches the exec readied for it while the card ran the one
    // before -- a new shape instantiated beside the card's work, within the plan's line, the ragged
    // last span's too -- held node for node to its own capture, with the eager cut's bits.
    let cut = [CHUNK / 2, CHUNK, CHUNK / 2, CHUNK, a.len() - 3 * CHUNK];
    engine.prefill_graphs(Some(false)).expect("the switch");
    let eager_cut = served_cut(&engine, &a, &cut, false, &format!("{what}: a in mixed widths, eager"));
    let before = engine.prefill_graphs(PrefillGraphsSwitch::Checking).expect("the switch");
    let named = served_cut(&engine, &a, &cut, true, &format!("{what}: a in mixed widths, each naming the next"));
    same_spans(&named, &eager_cut, &format!("{what}: a in mixed widths, named, against eager"), &engine);
    let after = graphs(&engine);
    let later = cut.len() as u64 - 1;
    assert_eq!(after.ahead - before.ahead, later, "{what}: every span after the first on the exec readied for it: {after:?}");
    assert_eq!(
        (after.ahead_checked - before.ahead_checked, after.ahead_mismatched - before.ahead_mismatched),
        (later, 0),
        "{what}: each the span's own capture, node for node: {after:?}"
    );

    // Overtakes: two sequences' spans alternating chunk by chunk, so the exec each span readies is the
    // other sequence's chunk's to miss; each full span captures at its call, updating a kept exec of
    // its node count in place or, of the load's widest width, instantiating one.
    let before = graphs(&engine);
    let (mut seq_a, mut context_a) = engine.sequence().unwrap();
    let (mut seq_b, mut context_b) = engine.sequence().unwrap();
    let mut alternated_a = Spans::new();
    let mut alternated_b = Spans::new();
    for i in 0..spans_a.len().max(spans_b.len()) {
        if let Some(span) = spans_a.get(i) {
            let next = a.get((i + 1) * CHUNK).copied();
            alternated_a.served(&engine, &mut seq_a, &mut context_a, span, next, 0, DeferredRows::default(), &format!("{what}: alternated a, span {i}"));
        }
        if let Some(span) = spans_b.get(i) {
            let next = b.get((i + 1) * CHUNK).copied();
            alternated_b.served(&engine, &mut seq_b, &mut context_b, span, next, 0, DeferredRows::default(), &format!("{what}: alternated b, span {i}"));
        }
    }
    drop((seq_a, seq_b));
    same_spans(&alternated_a, &eager_a, &format!("{what}: a alternated with b against eager"), &engine);
    same_spans(&alternated_b, &eager_b, &format!("{what}: b alternated with a against eager"), &engine);
    let alternated = graphs(&engine);
    assert_eq!(alternated.ahead - before.ahead, 0, "{what}: no exec readied ahead served another sequence: {alternated:?}");
    assert_eq!(alternated.graphed - before.graphed, full(&a) + full(&b), "{what}: every full span ran as a graph: {alternated:?}");

    // Prompt reuse: a's state after its second span restored into a fresh sequence, its later spans
    // graphed: the first at its call, as no exec was readied for it.
    let (mut seq, _) = engine.sequence().unwrap();
    seq.restore(&eager_a.states[1]).unwrap_or_else(|e| panic!("{what}: restore: {e:?}"));
    let mut context = eager_a.contexts[1].clone();
    let mut reused = Spans::new();
    for (i, span) in spans_a.iter().enumerate().skip(2) {
        let next = a.get((i + 1) * CHUNK).copied();
        reused.served(&engine, &mut seq, &mut context, span, next, 0, DeferredRows::default(), &format!("{what}: reused a, span {i}"));
    }
    drop(seq);
    assert!(reused.logits == eager_a.logits, "{what}: reused a: the last span's logits, graphed against eager");
    for (i, (r, e)) in reused.states.iter().zip(&eager_a.states[2..]).enumerate() {
        assert!(r == e, "{what}: reused a's state after span {}, graphed against eager: {:?}", i + 2, first_difference(r, e));
    }

    // GitHub #951: what drops an exec readied ahead: a round between two of a prompt's spans (another
    // sequence's), and the switch turned again; the next span captures at its call, the same bits.
    let (mut other, mut other_context) = engine.sequence().unwrap();
    engine.span_at(&mut other, &mut other_context, &b[..CHUNK], DeferredRows::default()).expect("the other sequence's span");
    let before = graphs(&engine);
    let between = |i: usize| match i {
        1 => {
            let lanes = [(ignis_core::step::SamplingParams::greedy(), &[][..])];
            engine
                .decode_standing(std::slice::from_mut(&mut other), std::slice::from_mut(&mut other_context), &lanes, None)
                .expect("a round between two spans");
        }
        2 => {
            engine.prefill_graphs(PrefillGraphsSwitch::Checking).expect("the switch");
        }
        _ => {}
    };
    let dropped = served(&engine, &a, quiet, between, &format!("{what}: a, a round and the switch between its spans"));
    same_spans(&dropped, &eager_a, &format!("{what}: a, a round and the switch between its spans, against eager"), &engine);
    let after = graphs(&engine);
    assert_eq!(after.ahead - before.ahead, 0, "{what}: neither exec readied ahead was launched: {after:?}");
    assert!(after.ahead_missed - before.ahead_missed >= 2, "{what}: both were dropped: {after:?}");
    assert_eq!(after.graphed - before.graphed, full(&a), "{what}: every full span captured at its call: {after:?}");
    drop(other);

    // A span of several chunks: its first chunk's rows taken in its forward, the later ones staged;
    // each full chunk captured at its call.
    let before_whole = graphs(&engine);
    let (mut seq, mut context) = engine.sequence().unwrap();
    let whole = engine.span_at(&mut seq, &mut context, &a, DeferredRows::default()).expect("graphed whole span");
    assert!(whole == eager_whole, "{what}: a span of several chunks: its last logits, graphed against eager");
    let whole_state = seq.snapshot().unwrap();
    assert!(
        whole_state == eager_whole_state,
        "{what}: a span of several chunks: the state, graphed against eager: {:?}",
        first_difference(&whole_state, &eager_whole_state)
    );
    drop(seq);
    assert_eq!(graphs(&engine).graphed - before_whole.graphed, full(&a), "{what}: the span's full chunks ran as graphs");

    // GitHub #951: a graphed chunk's rows come after its launch, the graph waiting for them at its
    // n-gram layer: a fill that sleeps 30 ms first, past the launches before that layer at this
    // chunk, still gives the eager chunk's bits, on the execs readied ahead.
    let before = graphs(&engine);
    let slow = |_: usize| DeferredRows { delay: Duration::from_millis(30), ..DeferredRows::default() };
    let late = served(&engine, &a, slow, |_| {}, &format!("{what}: a, its rows late"));
    same_spans(&late, &eager_a, &format!("{what}: a, its rows late, against eager"), &engine);
    assert_eq!(graphs(&engine).ahead - before.ahead, full(&a) - 1, "{what}: its later full spans on the execs readied ahead");

    // GitHub #961: a launch may wait for the card, as one whose graph's nodes a profiler traces does.
    // The graph's node at the n-gram layer then runs the fill itself, the launch still out: the spans
    // end (before, the node waited for rows the host would fill after the launch, for good), with the
    // eager chunk's bits.
    engine.prefill_graphs(PrefillGraphsSwitch::LaunchWaits).expect("the switch");
    let before = graphs(&engine);
    let waited = served(&engine, &a, quiet, |_| {}, &format!("{what}: a, its launches waiting"));
    same_spans(&waited, &eager_a, &format!("{what}: a, its launches waiting, against eager"), &engine);
    assert_eq!(graphs(&engine).ahead - before.ahead, full(&a) - 1, "{what}: its later full spans on the execs readied ahead");
    engine.prefill_graphs(PrefillGraphsSwitch::Checking).expect("the switch");

    // A fill that fails, on the span the exec readied ahead runs: the span fails with its error, after
    // the launch its gate lets run on; the graphs serve on.
    let before = graphs(&engine);
    let (mut seq, mut context) = engine.sequence().unwrap();
    engine.span_served(&mut seq, &mut context, spans_a[0], Some(a[CHUNK]), 0, 0, DeferredRows::default()).expect("a's first span");
    let failing = DeferredRows { fail_round: Some(0), ..DeferredRows::default() };
    let err = engine.span_served(&mut seq, &mut context, spans_a[1], Some(a[2 * CHUNK]), 0, 0, failing).map(|_| ()).expect_err("a span with no rows fails");
    assert!(err.starts_with("the n-gram rows: round 0 has no rows"), "{what}: the fill's error first: {err}");
    drop(seq);
    let after_failure = graphs(&engine);
    assert_eq!(after_failure.ahead - before.ahead, 1, "{what}: the failing span ran the exec readied for it: {after_failure:?}");
    assert!(after_failure.on && after_failure.failed == 0, "{what}: a failed fill is no graph's failure: {after_failure:?}");
    let again = served(&engine, &a, quiet, |_| {}, &format!("{what}: after the failure"));
    same_spans(&again, &eager_a, &format!("{what}: after a failed fill, against eager"), &engine);

    let end = graphs(&engine);
    assert!(end.on && end.failed == 0 && end.off_reason.is_empty(), "{what}: no graph failed: {end:?}");
    assert_eq!(end.ahead_mismatched, 0, "{what}: no exec readied ahead differed from its chunk's capture: {end:?}");
    assert!(
        end.peak_exec_bytes <= ignis_core::vram::prefill_graph_bytes(),
        "{what}: the execs were planned at {} bytes, past the plan's line of {}",
        end.peak_exec_bytes,
        ignis_core::vram::prefill_graph_bytes()
    );
    let mean = |total: Duration, n: u64| total / u32::try_from(n.max(1)).unwrap();
    // The later full chunks' spans (sparse attention), of both prompts.
    let sparse = |x: &Spans, y: &Spans| median([&x.times[1..full(&a) as usize], &y.times[1..full(&b) as usize]].concat());
    println!(
        "{what}: {} graphed chunks ({} on execs readied ahead, {} checked, {} missed), {} execs instantiated, {} updated \
         (mean {:?} at a call), capture mean {:?} at a call, readying mean {:?}; execs' planned bytes {} now, {} at most (the line {}); \
         a later full chunk's span: eager {:?}, graphed {:?}",
        end.graphed,
        end.ahead,
        end.ahead_checked,
        end.ahead_missed,
        end.instantiated,
        end.updated,
        mean(end.update, end.updated),
        mean(end.capture, end.graphed - end.ahead + end.ahead_checked),
        mean(end.ahead_time, end.ahead + end.ahead_missed),
        end.exec_bytes,
        end.peak_exec_bytes,
        ignis_core::vram::prefill_graph_bytes(),
        sparse(&eager_a, &eager_b),
        sparse(&graphed_a, &graphed_b),
    );

    // A chunk whose capture fails runs eagerly, its host side once (the review of #866): the
    // attention-input tap armed on the last layer for a's second chunk copies to pageable memory,
    // which no capture takes, so the forward under capture fails there, after every earlier layer's
    // residency step and its experts' staging on an expert cache that moves them; the chunk then
    // runs eagerly, the tap writing its rows once, and the load's later chunks run eagerly too. Each
    // span draws, as the drawn twins', so none readies the next one's exec: the second captures at its
    // call.
    let before = engine.prefill_graphs(Some(true)).expect("the switch");
    let (mut seq, mut context) = engine.sequence().unwrap();
    let mut failing = Spans::new();
    let mut written = 0i64;
    let mut tapped = vec![0u16; CHUNK * last.hidden];
    for (i, span) in spans_a.iter().enumerate() {
        let what = format!("{what}: a's span {i}, its capture failing at span 1");
        if i != 1 {
            failing.span(&engine, &mut seq, &mut context, span, &what);
            continue;
        }
        let layer = [last.layer];
        let armed = unsafe {
            ignis_fn_attention_input_tap_arm(tapped.as_mut_ptr(), CHUNK as i64, CHUNK as i64, last.hidden as i32, layer.as_ptr(), 1)
        };
        assert_eq!(armed, 0, "{what}: the tap arms");
        failing.span(&engine, &mut seq, &mut context, span, &what);
        assert_eq!(unsafe { ignis_fn_attention_input_tap_disarm(&mut written) }, 0, "{what}: the tap disarms");
    }
    drop(seq);
    for (i, (f, e)) in failing.logits.iter().zip(&drawn_a.logits).enumerate() {
        assert!(f == e, "{what}: a's span {i} after a failed capture: the last position's logits against eager");
    }
    let (f, e) = (failing.states.last().unwrap(), drawn_a.states.last().unwrap());
    assert!(f == e, "{what}: a's state after a failed capture, against eager: {:?}", first_difference(f, e));
    assert_eq!(written, CHUNK as i64, "{what}: the failed chunk's host side ran once: the tap wrote its rows once");
    assert!(tapped.iter().any(|&b| b & 0x7fff != 0), "{what}: the tap's rows are the eager run's");
    let after = graphs(&engine);
    assert_eq!(after.failed - before.failed, 1, "{what}: the one capture failed: {after:?}");
    assert!(!after.on && after.off_reason.contains("tap"), "{what}: the load's graphs are off, naming why: {after:?}");
    assert_eq!(after.graphed - before.graphed, 1, "{what}: the first chunk ran as a graph, the rest eagerly: {after:?}");
    engine.prefill_graphs(Some(true)).expect("the switch");
    let again = graphs(&engine);
    assert!(again.on && again.off_reason.is_empty(), "{what}: turned on again, the failure forgotten: {again:?}");
}

/// GitHub #951: `tokens` on a fresh sequence in spans of one chunk, as the
/// server sends a prompt: each with the prompt's next token, drawing nothing,
/// but the last, which draws; span `i`'s fill acting as `fills(i)` says, and
/// `between(i)` run before span `i`.
fn served(
    engine: &FlashNextEngine, tokens: &[u32], fills: impl Fn(usize) -> DeferredRows, mut between: impl FnMut(usize), what: &str,
) -> Spans {
    let (mut seq, mut context) = engine.sequence().unwrap_or_else(|e| panic!("{what}: {e}"));
    let mut spans = Spans::new();
    for (i, span) in tokens.chunks(CHUNK).enumerate() {
        between(i);
        let next = tokens.get((i + 1) * CHUNK).copied();
        spans.served(engine, &mut seq, &mut context, span, next, 0, fills(i), &format!("{what}: span {i}"));
    }
    spans
}

/// GitHub #951: `tokens` on a fresh sequence in spans of `cut`'s widths, as
/// the server sends a solo read's: each with the prompt's next token but the
/// last, and, when `named`, the span after it named as the scheduler names it
/// (`ignis_prefill_options::next_span_tokens`).
fn served_cut(engine: &FlashNextEngine, tokens: &[u32], cut: &[usize], named: bool, what: &str) -> Spans {
    assert_eq!(cut.iter().sum::<usize>(), tokens.len(), "{what}: the cut covers the prompt");
    let (mut seq, mut context) = engine.sequence().unwrap_or_else(|e| panic!("{what}: {e}"));
    let mut spans = Spans::new();
    let mut at = 0;
    for (i, &width) in cut.iter().enumerate() {
        let next = tokens.get(at + width).copied();
        let next_span = if named { cut.get(i + 1).copied().unwrap_or(0) as u32 } else { 0 };
        let span = &tokens[at..at + width];
        spans.served(engine, &mut seq, &mut context, span, next, next_span, DeferredRows::default(), &format!("{what}: span {i}"));
        at += width;
    }
    spans
}

/// Two runs of one prompt's served spans hold the same state after each span
/// and the same last logits.
fn same_spans(x: &Spans, y: &Spans, what: &str, engine: &FlashNextEngine) {
    assert_eq!(x.states.len(), y.states.len(), "{what}: the spans");
    for (i, (a, b)) in x.states.iter().zip(&y.states).enumerate() {
        assert!(a == b, "{what}: the state after span {i}: {:?}; {:?}", first_difference(a, b), graphs(engine));
    }
    assert!(x.logits == y.logits, "{what}: the last span's logits");
}

/// The last layer and the hidden width of a load, where the forced capture
/// failure arms the attention-input tap.
#[derive(Clone, Copy)]
struct LastLayer {
    layer: i32,
    hidden: usize,
}

// The attention-input tap's ABI (`kernel/include/ignis_fn_residual_tap.h`), test-only and in every
// build of the leaf; ignis_core binds it behind its `residual-tap` feature, which this test does
// not take, so it is declared here.
unsafe extern "C" {
    fn ignis_fn_attention_input_tap_arm(
        out_rows: *mut u16,
        first_position: i64,
        max_rows: i64,
        hidden: i32,
        layers: *const i32,
        layer_count: i32,
    ) -> i32;
    fn ignis_fn_attention_input_tap_disarm(rows_written: *mut i64) -> i32;
}

/// GitHub #974: a load with a DFlash2 drafter runs as a graph each chunk its
/// drafter's window keeps nothing of, and the others eagerly. A prompt of five
/// chunks and a ragged one, sent as the server sends it: each span with the
/// floor the scheduler gives it, the prompt's end less the window. The first
/// four lie below the floor: the first captures at its call, each of the
/// others launches the exec readied for it, held node for node to its own
/// capture. The fifth holds the floor and the ragged one lies past it: both
/// are tapped and run eagerly, no exec readied for either. The state after
/// every span, the drafter's window in it, and the last logits are the eager
/// read's at the same floors; the state at the prompt's end, where decode
/// reads the window, is also that of the read without floors, which taps
/// every chunk and graphs none.
fn a_dflash2_load_graphs_the_chunks_its_window_keeps_nothing_of(path: &Path) {
    const BELOW: u64 = 4;
    let what = format!("{} with DFlash2", path.display());
    let speculation = FlashNextSpeculation::new(SpeculativeBackend::Dflash2, 7, 0).expect("a DFlash2 speculation");
    let options = EngineOptions {
        prefill_chunk_tokens: CHUNK as u32,
        max_context_tokens: 16 * 1024,
        decode_lanes: 2,
        speculation: Some(speculation),
        ..EngineOptions::default()
    };
    let engine = match FlashNextEngine::load_artifact(path, qwen4_test_options(options)) {
        Ok(engine) => engine,
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("load {what}: {e}"));
            return;
        }
    };
    let tokens = prompt(5 * CHUNK + 11 * 64 + 37, 3);
    let cut: Vec<&[u32]> = tokens.chunks(CHUNK).collect();
    let end = tokens.len() as u64;
    let floor = end - ignis_core::speculation::DFLASH2_WINDOW_TOKENS as u64;
    let read = |floor: u64, named: bool, what: &str| {
        let (mut seq, mut context) = engine.sequence().unwrap_or_else(|e| panic!("{what}: {e}"));
        let mut spans = Spans::new();
        for (i, span) in cut.iter().enumerate() {
            let next = cut.get(i + 1).map(|next| next[0]);
            let next_span = if named { cut.get(i + 1).map_or(0, |next| next.len() as u32) } else { 0 };
            let began = Instant::now();
            let logits = engine
                .span_served(&mut seq, &mut context, span, next, next_span, floor, DeferredRows::default())
                .unwrap_or_else(|e| panic!("{what}: span {i}: {e}"));
            spans.times.push(began.elapsed());
            spans.logits.extend(logits);
            spans.states.push(seq.snapshot().unwrap_or_else(|e| panic!("{what}: snapshot: {e:?}")));
        }
        spans
    };

    engine.prefill_graphs(Some(false)).expect("the switch");
    let every_chunk = read(0, false, &format!("{what}: eager, every chunk tapped"));
    let eager = read(floor, false, &format!("{what}: eager, at the floor"));
    let (x, y) = (eager.states.last().unwrap(), every_chunk.states.last().unwrap());
    assert!(x == y, "{what}: the state at the prompt's end, at the floor against every chunk tapped: {:?}", first_difference(x, y));
    assert!(eager.logits == every_chunk.logits, "{what}: the last span's logits, at the floor against every chunk tapped");

    for named in [false, true] {
        let what = format!("{what}, the next span {}", if named { "named" } else { "not named" });
        let before = engine.prefill_graphs(PrefillGraphsSwitch::Checking).expect("the switch");
        let graphed = read(floor, named, &format!("{what}: graphed"));
        same_spans(&graphed, &eager, &format!("{what}: graphed against eager"), &engine);
        let after = graphs(&engine);
        assert_eq!(after.graphed - before.graphed, BELOW, "{what}: each chunk below the floor a graph: {after:?}");
        assert_eq!(after.eager - before.eager, cut.len() as u64 - BELOW, "{what}: each tapped chunk eager: {after:?}");
        assert_eq!(after.ahead - before.ahead, BELOW - 1, "{what}: each but the first on the exec readied for it: {after:?}");
        assert_eq!(after.ahead_missed, before.ahead_missed, "{what}: none readied for a tapped chunk: {after:?}");
        assert_eq!(
            (after.ahead_checked - before.ahead_checked, after.ahead_mismatched - before.ahead_mismatched),
            (BELOW - 1, 0),
            "{what}: each the chunk's own capture, node for node: {after:?}"
        );
        assert!(after.on && after.failed == 0, "{what}: no graph failed: {after:?}");
        println!(
            "{what}: a later chunk below the floor: eager {:?}, graphed {:?}, tapped {:?}",
            median(eager.times[1..BELOW as usize].to_vec()),
            median(graphed.times[1..BELOW as usize].to_vec()),
            median(every_chunk.times[1..BELOW as usize].to_vec()),
        );
    }

    let before = graphs(&engine);
    let tapped = read(0, false, &format!("{what}: every chunk tapped, the graphs on"));
    same_spans(&tapped, &every_chunk, &format!("{what}: every chunk tapped, the graphs on against off"), &engine);
    let after = graphs(&engine);
    assert_eq!(after.graphed, before.graphed, "{what}: no tapped chunk runs as a graph: {after:?}");
    assert!(
        after.peak_exec_bytes <= ignis_core::vram::prefill_graph_bytes(),
        "{what}: the execs were planned at {} bytes, past the plan's line of {}",
        after.peak_exec_bytes,
        ignis_core::vram::prefill_graph_bytes()
    );
}

#[test]
#[ignore = "GPU profile only: the real artifacts"]
fn a_graphed_chunk_prefills_as_an_eager_one() {
    let qwen4 = artifact_in(&qwen4_dir());
    if !qwen4.exists() {
        gpu_profile::skip_or_fail(&format!("no artifact at {}", qwen4.display()));
        return;
    }
    // Every Qwen4-35B-A3B expert on the card, as the model is served; and a cache of under half of
    // them, which stages experts through the prompt.
    let qwen4_last = LastLayer { layer: 39, hidden: 2048 };
    // GitHub #951: first, so the driver's memory for execs the test's process holds is this load's
    // alone and the line is held against all of it. GitHub #1024: before the file's other tests too,
    // which libtest runs in their names' order.
    a_solo_read_s_spans_launch_the_execs_readied_within_the_line(&qwen4);
    check(&qwen4, Some(14 << 30), qwen4_last);
    check(&qwen4, Some(6 << 30), qwen4_last);
}

/// GitHub #951: a solo read at the 16 GB plan's solo width, cut as the
/// adaptive width cuts one (#946: the chunk, 4,096, 12,288, 16,384, the
/// rest), each span naming the next: every span after the first launches the
/// exec readied for it while the card ran the one before, held node for node
/// to its own capture, with the eager cut's bits -- but one whose exec would
/// not fit the plan's line beside the exec running, which runs eagerly at its
/// call (the 16,384-token span's beside the 12,288-token one's, at most) --
/// and the execs take no more of the card than the line at any time, by the
/// leaf's plan and by the process's own memory.
fn a_solo_read_s_spans_launch_the_execs_readied_within_the_line(path: &Path) {
    const WIDEST: usize = 16_384;
    let cut = [CHUNK, 4096, 12_288, WIDEST, CHUNK];
    let what = format!("{} at {WIDEST}", path.display());
    assert!(!CudaDevice::context_created(), "{what}: the process's first load, or its execs' memory cannot be read");
    let options = EngineOptions {
        prefill_chunk_tokens: WIDEST as u32,
        max_context_tokens: cut.iter().sum::<usize>() as u32,
        decode_lanes: 1,
        expert_cache_bytes: 14 << 30,
        ..EngineOptions::default()
    };
    let engine = match FlashNextEngine::load_artifact(path, options) {
        Ok(engine) => engine,
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("load {what}: {e}"));
            return;
        }
    };
    let tokens = prompt(cut.iter().sum(), 4);
    engine.prefill_graphs(Some(false)).expect("the switch");
    let eager = served_cut(&engine, &tokens, &cut, false, &format!("{what}: eager"));
    let own = process_vram_bytes();
    let before = engine.prefill_graphs(PrefillGraphsSwitch::Checking).expect("the switch");
    let named = served_cut(&engine, &tokens, &cut, true, &format!("{what}: each span naming the next"));
    same_spans(&named, &eager, &format!("{what}: named against eager"), &engine);
    let after = graphs(&engine);
    let later = cut.len() as u64 - 1;
    let (ahead, eagerly) = (after.ahead - before.ahead, after.eager - before.eager);
    assert!(ahead >= later - 1, "{what}: every span after the first on the exec readied for it, one at most short: {after:?}");
    assert_eq!(ahead + eagerly, cut.len() as u64, "{what}: the others eager, the first among them: {after:?}");
    assert_eq!(
        (after.ahead_checked - before.ahead_checked, after.ahead_mismatched - before.ahead_mismatched),
        (ahead, 0),
        "{what}: each the span's own capture, node for node: {after:?}"
    );
    assert!(after.on && after.failed == 0, "{what}: no graph failed: {after:?}");
    assert!(
        after.peak_exec_bytes <= ignis_core::vram::prefill_graph_bytes(),
        "{what}: the execs were planned at {} bytes, past the plan's line of {}",
        after.peak_exec_bytes,
        ignis_core::vram::prefill_graph_bytes()
    );
    the_execs_took_no_more_than_planned(own, after.peak_exec_bytes, &what);
    println!(
        "{what}: spans {cut:?}: {} on execs readied ahead, {} instantiated ({:?} at calls), {} updated, readying {:?}; \
         execs' planned bytes {} now, {} at most (the line {}); spans eager {:?}, graphed {:?}",
        after.ahead - before.ahead,
        after.instantiated - before.instantiated,
        after.instantiate - before.instantiate,
        after.updated - before.updated,
        after.ahead_time - before.ahead_time,
        after.exec_bytes,
        after.peak_exec_bytes,
        ignis_core::vram::prefill_graph_bytes(),
        eager.times,
        named.times,
    );
}

/// Flash-Next's load, apart from Qwen4-35B-A3B's (GitHub #951).
#[test]
#[ignore = "GPU profile only: the real artifacts"]
fn a_graphed_flash_next_chunk_prefills_as_an_eager_one() {
    let flash_next = artifact_in(&flash_next_dir());
    if !flash_next.exists() {
        gpu_profile::skip_or_fail(&format!("no artifact at {}", flash_next.display()));
        return;
    }
    check(&flash_next, None, LastLayer { layer: 47, hidden: 2560 });
}

/// GitHub #974: on the file `IGNIS_TEST_QWEN4_EXPERTS` names, the trellis file
/// by default.
#[test]
#[ignore = "GPU profile only: the real artifacts"]
fn a_load_with_dflash2_graphs_the_chunks_below_its_drafter_floor() {
    let path = qwen4_test_artifact();
    if !path.exists() {
        gpu_profile::skip_or_fail(&format!("no artifact at {}", path.display()));
        return;
    }
    a_dflash2_load_graphs_the_chunks_its_window_keeps_nothing_of(&path);
}
