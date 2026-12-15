//! GitHub #952 (decision F of #954): a Qwen4-35B-A3B prompt read alone at a
//! solo width ends on the bits of the served cut, the prompt read in
//! 2,048-token chunks, as a lane-decoding read cuts it -- the last logits and
//! the sequence's state, bit for bit -- so a width the server picks never
//! changes an answer. The solo widths' sibling of `qwen4_prompt_cuts_gpu.rs`,
//! whose cuts are at most the served chunk wide.
//!
//! A load at the widest, 16,384 tokens, its prefill chunk (the leaf cuts a
//! span at the load's chunk, so a narrower load would read a wide span as
//! served chunks), reads an 18,752-token prompt in the served cut and in
//! spans of each solo width of 4,096, 8,192, 12,288 and 16,384 tokens and the
//! rest, the solo read's cut: from the prompt's first token, as a fixed solo
//! width reads it, and after a first span at 2,048, which keeps every row on
//! the served cut's side of the attention's dense threshold. Each span's last
//! logits are kept by the position it ends at, each a span end of the served
//! cut too, so a cut that moves says where. A width
//! [`QWEN4_PROVEN_SOLO_WIDTHS`] names is held to the served cut on every load
//! after a chunk, and one [`QWEN4_PROVEN_FIRST_SOLO_WIDTHS_HQ_E8_2B`] names
//! from the first token on the hq-e8-2b loads, where a prompt row attends on
//! one kernel whether its call is dense or selects (BF16 KV's first span
//! moves the bits at every width, its dense and selecting calls attending on
//! two kernels: printed only). Every other cut is printed, with the first
//! span end its logits move at, never asserted: a width that misses is not a
//! rung of the adaptive solo width (#946), not a red test. The control's
//! widest cut is read once more with its chunks graphed, as the server reads
//! it: one chunk graphed, the 16,384-token span as one chunk of the load's
//! width, the eager cut's bits. Under `IGNIS_TEST_QWEN4_EXPERTS=nvfp4` it
//! runs on the NVFP4 file.
//!
//! GitHub #946: the adaptive solo width cuts a read alone into spans of
//! several widths, each from the 2,048-token grid after a first span at the
//! chunk (or a narrow one to the grid after a reused prefix), or on hq-e8-2b
//! from a first span of a width proven from the first token: those cuts are
//! held to the served cut too, on the control and two served routes.
//!
//! Machine-local: the directory `IGNIS_QWEN4_DIR` names (`make`: the owner's),
//! or under `IGNIS_TEST_QWEN4_EXPERTS=nvfp4` the one `IGNIS_QWEN4_NVFP4_DIR`
//! names. The real artifact is on the owner's machine only, so CI cannot have
//! it, and the FP8 route runs on a card of compute capability 12.0. Explicit
//! GPU profile (ADR 0006): outside `IGNIS_GPU_PROFILE=1` a missing artifact
//! or GPU is a skip, under it a failure.

#![cfg(feature = "cuda")]

use ignis_core::compute::{QWEN4_PROVEN_FIRST_SOLO_WIDTHS_HQ_E8_2B, QWEN4_PROVEN_SOLO_WIDTHS};
use ignis_core::flash_next::{qwen4_test_artifact, qwen4_test_options, DeferredRows, EngineOptions, FlashNextEngine};
use ignis_core::gpu_profile;
use ignis_core::kv_format::KvFormat;
use ignis_core::prefill_attention::{PrefillDenseActivations, PrefillHcActivations};

/// The served chunk (the 16 GB class's Qwen4-35B-A3B `prefill_chunk`, and the `rtx5090` profile's).
const CHUNK: usize = 2048;
/// The solo widths held to the served cut: the ladder's above the chunk, and 12,288.
const SOLO_WIDTHS: [usize; 4] = [4096, 8192, 12_288, 16_384];
/// The widest, the load's prefill chunk: a span up to it runs as one chunk.
const WIDEST: usize = 16_384;
/// A chunk, the widest span and a last one of 320 tokens: past each width after a first span at the chunk.
const SOLO_PROMPT: usize = CHUNK + WIDEST + 320;

fn prompt(len: usize) -> Vec<u32> {
    (0..len as u32).map(|i| 1000 + (i * 7919 + 3 * 104_729) % 60_000).collect()
}

/// GitHub #952: the solo read's cut of the solo widths' prompt at `width`: `first` tokens at the served chunk
/// (none, or one chunk), then spans of `width` and the rest, as the scheduler cuts a prompt read alone.
fn solo_cut(width: usize, first: usize) -> Vec<usize> {
    let mut cut: Vec<usize> = (first > 0).then_some(first).into_iter().collect();
    let mut left = SOLO_PROMPT - first;
    while left > 0 {
        let span = width.min(left);
        cut.push(span);
        left -= span;
    }
    cut
}

/// What a cut ended on: each span's last logits, by the position the span ends at, and the sequence's state.
#[derive(PartialEq)]
struct Ended {
    spans: Vec<(usize, Vec<f32>)>,
    state: Vec<u8>,
}

/// `tokens` prefilled in spans of `widths`, the last logits of each kept.
fn read_in_spans(engine: &FlashNextEngine, tokens: &[u32], widths: &[usize], what: &str) -> Ended {
    assert_eq!(widths.iter().sum::<usize>(), tokens.len(), "{what}: the cut covers the prompt");
    let (mut seq, mut context) = engine.sequence().unwrap_or_else(|e| panic!("{what}: {e}"));
    let mut spans = Vec::new();
    let mut first = 0;
    for &width in widths {
        let logits = engine
            .span_at(&mut seq, &mut context, &tokens[first..first + width], DeferredRows::default())
            .unwrap_or_else(|e| panic!("{what}: the span at {first}: {e}"));
        first += width;
        spans.push((first, logits));
    }
    let state = seq.snapshot().unwrap_or_else(|e| panic!("{what}: snapshot: {e:?}"));
    Ended { spans, state }
}

/// Where a cut moved off the served cut: the first span end the two share whose last logits differ, with how many
/// differ and the first that does (its column, the served cut's bits and the cut's); and the state bytes that
/// differ.
#[derive(Debug)]
struct Moved {
    logits: Option<(usize, usize, usize, u32, u32)>,
    state_bytes: usize,
}

impl Moved {
    fn of(cut: &Ended, served: &Ended) -> Self {
        let logits = cut.spans.iter().find_map(|(end, logits)| {
            let (_, at_served) = served.spans.iter().find(|(e, _)| e == end)?;
            let differing: Vec<usize> =
                logits.iter().zip(at_served).enumerate().filter(|(_, (a, b))| a.to_bits() != b.to_bits()).map(|(i, _)| i).collect();
            let &column = differing.first()?;
            Some((*end, differing.len(), column, at_served[column].to_bits(), logits[column].to_bits()))
        });
        let state_bytes =
            cut.state.iter().zip(&served.state).filter(|(a, b)| a != b).count() + cut.state.len().abs_diff(served.state.len());
        Self { logits, state_bytes }
    }

    fn held(&self) -> bool {
        self.logits.is_none() && self.state_bytes == 0
    }
}

impl std::fmt::Display for Moved {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.logits {
            None if self.state_bytes == 0 => write!(f, "held"),
            None => write!(f, "moved: the logits at every span end held, {} state bytes differ", self.state_bytes),
            Some((end, count, column, served, cut)) => write!(
                f,
                "moved at the span ending at {end}: {count} last logits differ, the first column {column} ({} served, {} here; \
                 bits {served:#010x}, {cut:#010x}); {} state bytes differ at the end",
                f32::from_bits(served),
                f32::from_bits(cut),
                self.state_bytes
            ),
        }
    }
}

/// One width on one load: where the cut from the prompt's first token and the cut after a first chunk moved.
struct WidthRead {
    width: usize,
    first: Moved,
    after: Moved,
}

/// One load at [`WIDEST`] of the solo widths' test, its dense products on `activations` and its hyper-connection
/// mixes on `mixes`: each width's two cuts against the served cut, and on the control the widest cut's graphed read
/// held to its eager one, a miss of which `failures` takes; `None` on a skip.
fn solo_widths_read(
    activations: PrefillDenseActivations,
    mixes: PrefillHcActivations,
    kv_format: KvFormat,
    tokens: &[u32],
    failures: &mut Vec<String>,
) -> Option<Vec<WidthRead>> {
    let what = format!("Qwen4-35B-A3B at {WIDEST}, {activations:?} activations, {mixes:?} mixes, {kv_format:?} KV");
    let options = qwen4_test_options(EngineOptions {
        prefill_chunk_tokens: WIDEST as u32,
        max_context_tokens: 20 * 1024,
        kv_format,
        decode_lanes: 1,
        capture_graphs: false,
        prefill_dense_activations: activations,
        prefill_hc_activations: mixes,
        ..EngineOptions::default()
    });
    let engine = match FlashNextEngine::load_artifact(&qwen4_test_artifact(), options) {
        Ok(engine) => engine,
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("load {what}: {e}"));
            return None;
        }
    };
    engine.prefill_graphs(Some(false)).expect("the switch");
    let served = read_in_spans(&engine, tokens, &solo_cut(CHUNK, 0), &format!("{what}, the served cut"));
    let again = read_in_spans(&engine, tokens, &solo_cut(CHUNK, 0), &format!("{what}, the served cut again"));
    assert!(again == served, "{what}: the served cut twice gives other bits");
    let mut out = Vec::new();
    for width in SOLO_WIDTHS {
        let first = read_in_spans(&engine, tokens, &solo_cut(width, 0), &format!("{what}, {width} from the first token"));
        let after = read_in_spans(&engine, tokens, &solo_cut(width, CHUNK), &format!("{what}, {width} after a chunk"));
        let read = WidthRead { width, first: Moved::of(&first, &served), after: Moved::of(&after, &served) };
        println!("{what}, {width} from the first token against the served cut: {}", read.first);
        println!("{what}, {width} after a chunk against the served cut: {}", read.after);
        if width == WIDEST && activations == PrefillDenseActivations::Bf16 && kv_format == KvFormat::Bf16 {
            // As the server reads it: the chunk of the load's width graphed, one chunk for the widest span.
            engine.prefill_graphs(Some(true)).expect("the switch");
            let graphed = read_in_spans(&engine, tokens, &solo_cut(width, 0), &format!("{what}, {width} graphed"));
            let counters = engine.prefill_graphs(Some(false)).expect("the switch");
            println!("{what}, {width} from the first token graphed: {counters:?}");
            if counters.graphed != 1 || counters.failed != 0 {
                failures.push(format!("{what}: the widest cut graphed one chunk of {WIDEST}: {counters:?}"));
            }
            if graphed != first {
                failures.push(format!("{what}: the widest cut graphed gives other bits than eager: {}", Moved::of(&graphed, &first)));
            }
        }
        out.push(read);
    }
    Some(out)
}

#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifact"]
fn each_proven_solo_width_gives_the_served_cut_s_bits() {
    let artifact = qwen4_test_artifact();
    if !artifact.exists() {
        gpu_profile::skip_or_fail(&format!("no Qwen4-35B-A3B artifact at {}", artifact.display()));
        return;
    }
    let tokens = prompt(SOLO_PROMPT);
    let mut failures = Vec::new();
    let mut loads = Vec::new();
    let (follow, auto) = (PrefillHcActivations::Follow, PrefillHcActivations::Auto);
    for (activations, mixes, kv_format) in [
        // The control.
        (PrefillDenseActivations::Bf16, follow, KvFormat::Bf16),
        // The served KV under each route of the dense products and the mixes: the trellis file's default, BF16
        // products with the mixes' own default (FP8 on compute capability 12, the RTX 5090's and the 16 GB
        // class's; INT8 on 8 to 11, from GitHub #971; `follow` is their BF16); FP8 products and mixes (the NVFP4 file's
        // default, the trellis file's speed option); INT8 (the products' 8-bit route below compute capability 12).
        (PrefillDenseActivations::Bf16, auto, KvFormat::HqE8_2b),
        (PrefillDenseActivations::Bf16, follow, KvFormat::HqE8_2b),
        (PrefillDenseActivations::Fp8, follow, KvFormat::HqE8_2b),
        (PrefillDenseActivations::Int8, follow, KvFormat::HqE8_2b),
    ] {
        let Some(load) = solo_widths_read(activations, mixes, kv_format, &tokens, &mut failures) else { return };
        loads.push((kv_format, format!("{activations:?} activations, {mixes:?} mixes, {kv_format:?} KV"), load));
    }
    println!("Qwen4-35B-A3B's solo widths against the served cut, a {SOLO_PROMPT}-token prompt ({}):", artifact.display());
    for (i, &width) in SOLO_WIDTHS.iter().enumerate() {
        // Each form, the list that names its proven widths, the loads it holds them on and the cut it reads: from
        // the first token on hq-e8-2b KV alone, where a prompt row attends on one kernel whether its call is dense
        // or selects (BF16 KV's dense and selecting calls attend on two: printed only).
        let forms: [(&str, &[u32], fn(KvFormat) -> bool, fn(&WidthRead) -> &Moved); 2] = [
            ("from the first token", QWEN4_PROVEN_FIRST_SOLO_WIDTHS_HQ_E8_2B, |kv| kv == KvFormat::HqE8_2b, |read| &read.first),
            ("after a chunk", QWEN4_PROVEN_SOLO_WIDTHS, |_| true, |read| &read.after),
        ];
        for (form, proven, held_on, moved) in forms {
            let listed = proven.contains(&(width as u32));
            let missed: Vec<&str> =
                loads.iter().filter(|(_, _, reads)| !moved(&reads[i]).held()).map(|(_, load, _)| load.as_str()).collect();
            let verdict = if missed.is_empty() { "held on every load".to_string() } else { format!("moved on {missed:?}") };
            println!("  {width} {form}: {verdict}, {}", if listed { "proven" } else { "not a rung" });
            if listed {
                for (_, load, reads) in loads.iter().filter(|(kv, _, _)| held_on(*kv)) {
                    assert_eq!(reads[i].width, width);
                    if !moved(&reads[i]).held() {
                        failures.push(format!("{width} {form}, proven: {load} {}", moved(&reads[i])));
                    }
                }
            }
        }
    }
    for width in QWEN4_PROVEN_SOLO_WIDTHS.iter().chain(QWEN4_PROVEN_FIRST_SOLO_WIDTHS_HQ_E8_2B) {
        assert!(SOLO_WIDTHS.contains(&(*width as usize)), "{width} is proven by no cut this test reads");
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// GitHub #946: the cuts the adaptive solo width makes of a prompt read
/// alone, each span's width chosen from the read's timed spans, so a span
/// may be wider or narrower than the one before it: its first span at the
/// chunk, or a narrow span cut to end on the 2,048-token grid (after a reused
/// prefix of 1,408 tokens), then spans of proven widths from the grid, the
/// narrow span a read that does not climb times once a load among them
/// (`WidthTimes::copies_once`), the rest last.
const ADAPTIVE_CUTS: [(&str, &[usize]); 6] = [
    ("widening", &[CHUNK, 4096, 12_288, 320]),
    ("widening, then narrowing", &[CHUNK, 8192, 4096, 4096, 320]),
    ("narrowed back to the chunk", &[CHUNK, 12_288, CHUNK, CHUNK, 320]),
    ("after a reused prefix, to the grid", &[1408, 640, WIDEST, 320]),
    ("half a chunk timed after the chunk, then wide", &[CHUNK, 1024, 1024, 12_288, CHUNK, 320]),
    ("the chunk timed after a wider span, then wide", &[CHUNK, 4096, CHUNK, 8192, CHUNK, 320]),
];

/// GitHub #946, the owner's option (b): on hq-e8-2b KV a later read's first
/// span takes a width proven from the prompt's first token, the load's timed
/// spans putting it within the bound, and the read goes on in spans of the
/// widths its own times allow, wider or narrower.
const FIRST_WIDE_CUTS: [(&str, &[usize]); 2] = [
    ("wide from the first token, then narrowing", &[12_288, 4096, CHUNK, 320]),
    ("wide from the first token, narrowed to the chunk, wide again", &[8192, CHUNK, 8192, 320]),
];

/// GitHub #946 (decision F of spec #954): a prompt read alone under the
/// adaptive solo width ends on the bits of the served cut whatever widths its
/// spans took, as each proven width alone does: the control on BF16 KV, and
/// the served hq-e8-2b KV under the trellis file's default products and
/// mixes and under FP8 ones, each cut of [`ADAPTIVE_CUTS`] held to the served
/// cut on every load, and each of [`FIRST_WIDE_CUTS`] on the hq-e8-2b ones,
/// the last logits at every span end the two share and the state at the end.
#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifact"]
fn an_adaptive_read_s_mixed_widths_give_the_served_cut_s_bits() {
    let artifact = qwen4_test_artifact();
    if !artifact.exists() {
        gpu_profile::skip_or_fail(&format!("no Qwen4-35B-A3B artifact at {}", artifact.display()));
        return;
    }
    let tokens = prompt(SOLO_PROMPT);
    let (follow, auto) = (PrefillHcActivations::Follow, PrefillHcActivations::Auto);
    let mut failures = Vec::new();
    for (activations, mixes, kv_format) in [
        (PrefillDenseActivations::Bf16, follow, KvFormat::Bf16),
        (PrefillDenseActivations::Bf16, auto, KvFormat::HqE8_2b),
        (PrefillDenseActivations::Fp8, follow, KvFormat::HqE8_2b),
    ] {
        let what = format!("Qwen4-35B-A3B at {WIDEST}, {activations:?} activations, {mixes:?} mixes, {kv_format:?} KV");
        let options = qwen4_test_options(EngineOptions {
            prefill_chunk_tokens: WIDEST as u32,
            max_context_tokens: 20 * 1024,
            kv_format,
            decode_lanes: 1,
            capture_graphs: false,
            prefill_dense_activations: activations,
            prefill_hc_activations: mixes,
            ..EngineOptions::default()
        });
        let engine = match FlashNextEngine::load_artifact(&qwen4_test_artifact(), options) {
            Ok(engine) => engine,
            Err(e) => {
                gpu_profile::skip_or_fail(&format!("load {what}: {e}"));
                return;
            }
        };
        engine.prefill_graphs(Some(false)).expect("the switch");
        let served = read_in_spans(&engine, &tokens, &solo_cut(CHUNK, 0), &format!("{what}, the served cut"));
        let first_wide: &[(&str, &[usize])] = if kv_format == KvFormat::HqE8_2b { &FIRST_WIDE_CUTS } else { &[] };
        for &(name, cut) in ADAPTIVE_CUTS.iter().chain(first_wide) {
            let moved = Moved::of(&read_in_spans(&engine, &tokens, cut, &format!("{what}, {name}")), &served);
            println!("{what}, {name} {cut:?} against the served cut: {moved}");
            if !moved.held() {
                failures.push(format!("{what}, {name} {cut:?}: {moved}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// GitHub #946 (spec #954, decision F): the calls an overtake's members share,
/// each member's job a first span from its prompt's first token, the call's
/// widths in all at most the solo width: two of 8,192, one of 12,288 beside
/// one of 4,096, four of 4,096. The backend runs a call's jobs one after the
/// other, each on its own sequence (`RuntimeCompute::prefill_step_next`, a
/// sequence allocated as its job comes), so what a job shares with the others
/// is the load: the order of its calls, the sequences alive beside it and
/// what one call leaves the next.
const SHARED_CALLS: [(&str, &[usize]); 3] =
    [("two of 8,192", &[8192, 8192]), ("12,288 beside 4,096", &[12_288, 4096]), ("four of 4,096", &[4096, 4096, 4096, 4096])];

/// The tokens each shared job reads after its first span, in a second call shared as the first was.
const SHARED_TAIL: usize = 320;

/// A job's own prompt of `len` tokens: other tokens than any other job's at the same positions.
fn job_prompt(len: usize, job: usize) -> Vec<u32> {
    (0..len as u32).map(|i| 1000 + (i * 7919 + (5 + job as u32) * 104_729) % 60_000).collect()
}

/// `len` tokens cut in spans of `width` and the rest.
fn spans_of(len: usize, width: usize) -> Vec<usize> {
    let mut cut = Vec::new();
    let mut left = len;
    while left > 0 {
        cut.push(width.min(left));
        left -= width.min(left);
    }
    cut
}

/// `prompts` read as calls shared by their jobs: round by round, each job's next span of `cuts` in turn, a job's
/// sequence allocated as its first span comes, every sequence alive to the end; what each ended on.
fn read_shared(engine: &FlashNextEngine, prompts: &[Vec<u32>], cuts: &[Vec<usize>], what: &str) -> Vec<Ended> {
    let mut jobs = Vec::new();
    let rounds = cuts.iter().map(Vec::len).max().unwrap_or(0);
    for round in 0..rounds {
        for (j, (tokens, cut)) in prompts.iter().zip(cuts).enumerate() {
            if round == 0 {
                jobs.push((engine.sequence().unwrap_or_else(|e| panic!("{what}: job {j}: {e}")), Vec::new(), 0usize));
            }
            let Some(&width) = cut.get(round) else { continue };
            let ((seq, context), spans, first) = &mut jobs[j];
            let logits = engine
                .span_at(seq, context, &tokens[*first..*first + width], DeferredRows::default())
                .unwrap_or_else(|e| panic!("{what}: job {j}, the span at {first}: {e}"));
            *first += width;
            spans.push((*first, logits));
        }
    }
    jobs.into_iter()
        .enumerate()
        .map(|(j, ((seq, _), spans, _))| Ended { spans, state: seq.snapshot().unwrap_or_else(|e| panic!("{what}: job {j}: snapshot: {e:?}")) })
        .collect()
}

/// GitHub #946 (spec #954, decision F): jobs sharing a call from their
/// prompts' first tokens, each a first span of a width proven from the first
/// token, the call's widths in all at most the solo width, as the overtake's
/// members' did before #946, end each on the bits of its prompt read alone in
/// the served cut and in the same spans: the last logits at every span end
/// and the state, on hq-e8-2b KV under the trellis file's default products
/// and mixes and under FP8 ones (the NVFP4 file's default). Under
/// `IGNIS_TEST_QWEN4_EXPERTS=nvfp4` it runs on the NVFP4 file. Every
/// comparison is printed before any is asserted.
#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifact"]
fn jobs_sharing_a_wide_call_give_each_its_own_read_s_bits() {
    let artifact = qwen4_test_artifact();
    if !artifact.exists() {
        gpu_profile::skip_or_fail(&format!("no Qwen4-35B-A3B artifact at {}", artifact.display()));
        return;
    }
    println!("jobs sharing a wide call, on {}", artifact.display());
    let mut failures = Vec::new();
    for (activations, mixes) in [(PrefillDenseActivations::Bf16, PrefillHcActivations::Auto), (PrefillDenseActivations::Fp8, PrefillHcActivations::Follow)] {
        let what = format!("Qwen4-35B-A3B at {WIDEST}, {activations:?} activations, {mixes:?} mixes, HqE8_2b KV");
        let options = qwen4_test_options(EngineOptions {
            prefill_chunk_tokens: WIDEST as u32,
            max_context_tokens: WIDEST as u32,
            kv_format: KvFormat::HqE8_2b,
            decode_lanes: 4,
            capture_graphs: false,
            prefill_dense_activations: activations,
            prefill_hc_activations: mixes,
            ..EngineOptions::default()
        });
        let engine = match FlashNextEngine::load_artifact(&artifact, options) {
            Ok(engine) => engine,
            Err(e) => {
                gpu_profile::skip_or_fail(&format!("load {what}: {e}"));
                return;
            }
        };
        engine.prefill_graphs(Some(false)).expect("the switch");
        for (name, firsts) in SHARED_CALLS {
            let prompts: Vec<Vec<u32>> = firsts.iter().enumerate().map(|(j, &first)| job_prompt(first + SHARED_TAIL, j)).collect();
            let cuts: Vec<Vec<usize>> = firsts.iter().map(|&first| vec![first, SHARED_TAIL]).collect();
            // The oracles first, each job alone on a fresh sequence, the last job first.
            let mut alone = Vec::new();
            for j in (0..prompts.len()).rev() {
                let served = read_in_spans(&engine, &prompts[j], &spans_of(prompts[j].len(), CHUNK), &format!("{what}, {name}, job {j} served"));
                let wide = read_in_spans(&engine, &prompts[j], &cuts[j], &format!("{what}, {name}, job {j} alone"));
                alone.push((j, served, wide));
            }
            alone.reverse();
            let shared = read_shared(&engine, &prompts, &cuts, &format!("{what}, {name}, shared"));
            for ((j, served, wide), shared) in alone.iter().zip(&shared) {
                let (to_served, to_alone, alone_to_served) = (Moved::of(shared, served), Moved::of(shared, wide), Moved::of(wide, served));
                println!("{what}, {name}, job {j} {:?}: shared against served {to_served}; shared against alone {to_alone}; alone against served {alone_to_served}", cuts[*j]);
                if !to_served.held() || !to_alone.held() {
                    failures.push(format!("{what}, {name}, job {j}: shared against served {to_served}; against alone {to_alone}"));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
