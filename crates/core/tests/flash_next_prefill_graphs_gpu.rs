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
//! - **One exec a shape**: a prompt's first chunk (dense attention) and its
//!   later ones (sparse) take two, every later chunk updating its shape's in
//!   place; the ragged last chunk runs eagerly, and (GitHub #951) the load
//!   counts it so; no graph fails.
//! - **A graphed chunk's n-gram rows come after its launch** (GitHub #951):
//!   the graph waits for them at its n-gram layer, so a fill slower than the
//!   launches before that layer (the fill sleeping first) still gives the
//!   eager chunk's bits.
//! - **The execs' memory is within the plan's line**
//!   (`ignis_core::vram::prefill_graph_bytes`); a load with a DFlash2 drafter,
//!   whose plan has none, graphs no chunk.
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

use ignis_artifact::machine_path;
use ignis_core::flash_next::{artifact_in, qwen4_dir, DeferredRows, EngineOptions, FlashNextEngine};
use ignis_core::gpu_profile;
use ignis_core::ngram::NgramContext;
use ignis_core::seq::Seq;
use ignis_core::speculation::{FlashNextSpeculation, SpeculativeBackend};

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
    engine.prefill_graphs(None).expect("the graphs' counters")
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

    // The eager twins: graphs off.
    let eager_a = chunked(&engine, &a, &format!("{what}: eager a"));
    let eager_b = chunked(&engine, &b, &format!("{what}: eager b"));
    let (mut seq, mut context) = engine.sequence().unwrap();
    let eager_whole = engine.span_at(&mut seq, &mut context, &a, DeferredRows::default()).expect("eager whole span");
    let eager_whole_state = seq.snapshot().unwrap();
    drop(seq);
    assert_eq!(graphs(&engine).graphed, 0, "{what}: the eager spans ran no graph");
    // GitHub #951: and the load counted every chunk of them eager: a's twice, chunk by chunk and whole.
    let eager = graphs(&engine).eager - loaded.eager;
    assert_eq!(eager, 2 * chunks(&a) + chunks(&b), "{what}: every chunk eager: {:?}", graphs(&engine));

    // Graphed: the two sequences' spans alternating chunk by chunk, as an overtake interleaves them.
    let on = engine.prefill_graphs(Some(true)).expect("the switch");
    let (mut seq_a, mut context_a) = engine.sequence().unwrap();
    let (mut seq_b, mut context_b) = engine.sequence().unwrap();
    let mut graphed_a = Spans::new();
    let mut graphed_b = Spans::new();
    let spans_a: Vec<&[u32]> = a.chunks(CHUNK).collect();
    let spans_b: Vec<&[u32]> = b.chunks(CHUNK).collect();
    for i in 0..spans_a.len().max(spans_b.len()) {
        if let Some(span) = spans_a.get(i) {
            graphed_a.span(&engine, &mut seq_a, &mut context_a, span, &format!("{what}: graphed a, span {i}"));
        }
        if let Some(span) = spans_b.get(i) {
            graphed_b.span(&engine, &mut seq_b, &mut context_b, span, &format!("{what}: graphed b, span {i}"));
        }
    }
    drop((seq_a, seq_b));
    for (name, graphed, eager) in [("a", &graphed_a, &eager_a), ("b", &graphed_b, &eager_b)] {
        for (i, (g, e)) in graphed.logits.iter().zip(&eager.logits).enumerate() {
            assert!(g == e, "{what}: {name}'s span {i}: the last position's logits, graphed against eager");
        }
        let (g, e) = (graphed.states.last().unwrap(), eager.states.last().unwrap());
        assert!(g == e, "{what}: {name}'s state, graphed against eager: {:?}; {:?}", first_difference(g, e), graphs(&engine));
    }
    let alternated = graphs(&engine);
    assert_eq!(alternated.graphed - on.graphed, full(&a) + full(&b), "{what}: every full chunk ran as a graph, the ragged ones eagerly");
    assert_eq!(alternated.eager - on.eager, 2, "{what}: the two ragged chunks counted eager: {alternated:?}");
    assert!(alternated.instantiated - on.instantiated <= 2, "{what}: one exec a shape, the first chunk's and the later ones': {alternated:?}");
    assert_eq!(
        alternated.updated - on.updated,
        alternated.graphed - on.graphed - (alternated.instantiated - on.instantiated),
        "{what}: every other chunk updated its shape's exec in place"
    );

    // Prompt reuse: a's state after its second span restored into a fresh sequence, its later spans graphed.
    let (mut seq, _) = engine.sequence().unwrap();
    seq.restore(&eager_a.states[1]).unwrap_or_else(|e| panic!("{what}: restore: {e:?}"));
    let mut context = eager_a.contexts[1].clone();
    let mut reused = Spans::new();
    for (i, span) in spans_a.iter().enumerate().skip(2) {
        reused.span(&engine, &mut seq, &mut context, span, &format!("{what}: reused a, span {i}"));
    }
    drop(seq);
    for (i, (g, e)) in reused.logits.iter().zip(&eager_a.logits[2..]).enumerate() {
        assert!(g == e, "{what}: reused a's span {}: the last position's logits, graphed against eager", i + 2);
    }
    let (g, e) = (reused.states.last().unwrap(), eager_a.states.last().unwrap());
    assert!(g == e, "{what}: reused a's state, graphed against eager: {:?}", first_difference(g, e));

    // A span of several chunks: its first chunk's rows taken before the capture, the later ones staged.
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
    // chunk, still gives the eager chunk's bits.
    let (mut seq, mut context) = engine.sequence().unwrap();
    let mut late = Spans::new();
    let slow = DeferredRows { delay: Duration::from_millis(30), ..DeferredRows::default() };
    for (i, span) in spans_a.iter().enumerate() {
        late.span_with(&engine, &mut seq, &mut context, span, slow, &format!("{what}: a's span {i}, its rows late"));
    }
    drop(seq);
    for (i, (l, e)) in late.logits.iter().zip(&eager_a.logits).enumerate() {
        assert!(l == e, "{what}: a's span {i}, its rows late: the last position's logits, graphed against eager");
    }
    let (l, e) = (late.states.last().unwrap(), eager_a.states.last().unwrap());
    assert!(l == e, "{what}: a's state, its rows late, graphed against eager: {:?}", first_difference(l, e));

    // A fill that fails: the span fails with its error, after the launch its gate lets run on; the
    // graphs serve on.
    let (mut seq, mut context) = engine.sequence().unwrap();
    let failing = DeferredRows { fail_round: Some(0), ..DeferredRows::default() };
    let err = engine.span_at(&mut seq, &mut context, &a[..CHUNK], failing).map(|_| ()).expect_err("a span with no rows fails");
    assert!(err.starts_with("the n-gram rows: round 0 has no rows"), "{what}: the fill's error first: {err}");
    drop(seq);
    let after_failure = graphs(&engine);
    assert!(after_failure.on && after_failure.failed == 0, "{what}: a failed fill is no graph's failure: {after_failure:?}");
    let again = chunked(&engine, &a[..CHUNK], &format!("{what}: after the failure"));
    assert!(again.logits[0] == eager_a.logits[0], "{what}: after a failed fill, a graphed span prefills as an eager one");

    let end = graphs(&engine);
    assert!(end.on && end.failed == 0 && end.off_reason.is_empty(), "{what}: no graph failed: {end:?}");
    assert!(
        end.peak_exec_bytes <= ignis_core::vram::prefill_graph_bytes(),
        "{what}: the execs took {} bytes, past the plan's line of {}",
        end.peak_exec_bytes,
        ignis_core::vram::prefill_graph_bytes()
    );
    let mean = |total: Duration, n: u64| total / u32::try_from(n.max(1)).unwrap();
    // The later full chunks' spans (sparse attention), of both prompts.
    let sparse = |x: &Spans, y: &Spans| {
        median([&x.times[1..full(&a) as usize], &y.times[1..full(&b) as usize]].concat())
    };
    println!(
        "{what}: {} graphed chunks, {} execs instantiated (mean {:?}), {} updated (mean {:?}), capture mean {:?}; \
         execs' bytes {} now, {} at most (the line {}); a later full chunk's span: eager {:?}, graphed {:?}",
        end.graphed,
        end.instantiated,
        mean(end.instantiate, end.instantiated),
        end.updated,
        mean(end.update, end.updated),
        mean(end.capture, end.graphed),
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
    // runs eagerly, the tap writing its rows once, and the load's later chunks run eagerly too.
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
    for (i, (f, e)) in failing.logits.iter().zip(&eager_a.logits).enumerate() {
        assert!(f == e, "{what}: a's span {i} after a failed capture: the last position's logits against eager");
    }
    let (f, e) = (failing.states.last().unwrap(), eager_a.states.last().unwrap());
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

/// The review of #866: a load with a DFlash2 drafter graphs no chunk, a span
/// of several full chunks (whose earlier chunks its window does not keep)
/// among them, so the plan's line for the graphs is none there
/// (`ignis_core::vram::prefill_graphs_line`).
fn a_dflash2_load_graphs_no_chunk(path: &Path) {
    let what = format!("{} with DFlash2", path.display());
    let speculation = FlashNextSpeculation::new(SpeculativeBackend::Dflash2, 7, 0).expect("a DFlash2 speculation");
    let options = EngineOptions {
        prefill_chunk_tokens: CHUNK as u32,
        max_context_tokens: 16 * 1024,
        decode_lanes: 2,
        speculation: Some(speculation),
        ..EngineOptions::default()
    };
    let engine = match FlashNextEngine::load_artifact(path, options) {
        Ok(engine) => engine,
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("load {what}: {e}"));
            return;
        }
    };
    let tokens = prompt(3 * CHUNK + 11 * 64, 3);
    let (mut seq, mut context) = engine.sequence().unwrap();
    engine.span_at(&mut seq, &mut context, &tokens, DeferredRows::default()).unwrap_or_else(|e| panic!("{what}: {e}"));
    drop(seq);
    let _ = chunked(&engine, &tokens, &what);
    let end = graphs(&engine);
    assert_eq!((end.graphed, end.instantiated, end.failed), (0, 0, 0), "{what}: no chunk ran as a graph: {end:?}");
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
    check(&qwen4, Some(14 << 30), qwen4_last);
    check(&qwen4, Some(6 << 30), qwen4_last);
    a_dflash2_load_graphs_no_chunk(&qwen4);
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
