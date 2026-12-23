//! Qwen4-35B-A3B's attention readout (GitHub #1020, spec #1017; ADR 0038,
//! ADR 0041), through the production `RuntimeCompute` over `FlashNextLeaf`:
//! **the readout returns the scores the attention computed, and a prefill
//! that names none is the prefill it was.**
//!
//! A prompt is prefilled as the scheduler cuts a decision's: its head, then a
//! reading chunk of [`TAIL`] tokens at its end (the tail rule keeps it above
//! eight), which carries the attention readout and, beside it, the logits of
//! every vocabulary id at the last position. The test-only attention-score
//! tap (`ignis_core::fn_attn_tap`, #1010) is armed on the reading chunk: it
//! scores every head's query row over the span in its own launch, and its
//! `read` reading -- the scores of the keys the row's attention read, `-inf`
//! on the others -- is the oracle. On each load (BF16 KV, and hq-e8-2b, the
//! served format) and each prompt -- a text below 2,051 keys and one past
//! them, a 1,024 px image (below) and a 4,096 px one (past; 1,536 px under
//! BF16, [`BF16_IMAGE_TOKENS`]) -- held, the bars
//! written before the first run:
//!
//! - the pointing head's scores over the span, and over a text each head of
//!   a set read in rows, are the tap's `read` reading **bit for bit**, `-inf`
//!   included: the readout scores the keys the row read in the tap's
//!   arithmetic. Past 2,051 keys the row read at most 2,051 (the tap's count
//!   of them), so a key its indexer did not list carries no mass;
//! - over an image each head of a set read in peaks lands on the tap's
//!   argmax over the span less the excluded cells (the larger index on a
//!   tie), with the tap's score there and its four neighbours' (absent off
//!   the grid, and absent where the row read no key);
//! - the logits at the last position are the same bits as a prefill of the
//!   same prompt that names no readout.
//!
//! On the hq-e8-2b load, too: a readout whose span reaches past the query
//! (keys no attention read) comes back unread while its prefill stands, the
//! same logits again; one naming a head the model does not have is refused
//! by name, and the load then prefills the next prompt as before. And the
//! readout's cost: the reading chunk timed with and without it, in pairs, on
//! a 2,600-token text, a 32,768-token one and the 4,096 px image -- printed,
//! not asserted (a timing is an error detector, ADR 0082).
//!
//! Machine-local: the trellis artifact in the directory `IGNIS_QWEN4_DIR`
//! names, or under `IGNIS_TEST_QWEN4_EXPERTS=nvfp4` the NVFP4 file in
//! `IGNIS_QWEN4_NVFP4_DIR`'s; CI has neither the files nor a card. The
//! non-default `attn-tap` feature, outside the GPU profile
//! (`mk/gpu-tests.txt`: exempt); under the lock, one test at a time:
//! `make gpu-run CMD='IGNIS_GPU_PROFILE=1 ./target/x86_64-pc-windows-msvc/debug/deps/qwen4_attention_readout_gpu-<hash>.exe --ignored --nocapture --test-threads=1'`,
//! built by `cargo test -p ignis-runtime --features cuda,attn-tap --test qwen4_attention_readout_gpu --no-run`.

#![cfg(all(feature = "cuda", feature = "attn-tap"))]

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ignis_artifact::vision::VisionProcessor;
use ignis_artifact::{qwen4_chat, ChatMessage, ChatRenderOptions, ContentPart, FrontendSet, MessageContent, Reader, Role};
use ignis_core::compute::ModelFamily;
use ignis_core::flash_next::{qwen4_test_artifact, qwen4_test_experts_nvfp4, qwen4_test_options, EngineOptions};
use ignis_core::fn_attn_tap::{with_score_tap, AttentionScores as Tapped, ScoreTap, DENSE_KEYS, QWEN4_ATTENTION_LAYERS};
use ignis_core::pointing::{AttentionQuery, AttentionScores, PointingHead, SetQuery, SetRead};
use ignis_core::residency::ClassSet;
use ignis_core::vision::Multimodal;
use ignis_core::{
    gpu_profile, Compute, DecodeParams, KvFormat, PrefillDenseFormat, PrefillDenseSwitch, PrefillHcActivations,
    PrefillJob, PrefillOutcome, TokenId, Vision, VisionResidency,
};
use ignis_runtime::{FlashNextLeaf, Model, RuntimeCompute};

/// The served load's context on the RTX 5090, which sizes the prefill scratch
/// a 4,096 px image encodes in (as the pointing dump's harness loads,
/// `qwen4_attention_head_point_gpu.rs`).
const ENGINE_CONTEXT: u32 = 1 << 20;
/// The vision envelope: a 4,096 px image's prompt, about 16.5K tokens.
const VISION_CONTEXT: u32 = 20_480;
/// Under BF16 KV the image past 2,051 keys is the 4,096 px scene bounded to
/// this many image keys, 1,536 px (48 x 48), the size the pointing study's
/// ladder first passes the threshold at. This test's BF16 load encodes no
/// 4,096 px item: its vision item bound is 10,938 merged tokens, the prefill
/// scratch an item encodes in being smaller without hq-e8-2b's prompt rows, and
/// the media encode refuses 16,384 by name. The served load, hq-e8-2b, reads
/// the 4,096 px one.
const BF16_IMAGE_TOKENS: u64 = 2304;
/// The KV pool: one request's sequence at a time, the longest prompt's 32,784
/// tokens, where a pool of the engine's whole context would not fit beside
/// the experts under BF16.
const POOL_TOKENS: u32 = 40_960;
const CHUNK: u32 = 2048;
/// The reading chunk: past the tail rule's eight tokens.
const TAIL: usize = 16;
/// Unread: no prefill here draws past its prompt.
const NO_EOS: TokenId = TokenId::MAX;
const TEXT: &str = "The harbour master kept a ledger of every ship that came in. ";
/// A pointing head and a head set over both KV heads of three layers, the
/// pointing head outside it: an image's set, read in peaks.
const POINT: PointingHead = PointingHead { gqa_ordinal: 4, query_head: 5 };
/// A text's: the trellis file's end heads (the `locate` study's), read in rows.
const ROWS: [PointingHead; 8] = [
    PointingHead { gqa_ordinal: 5, query_head: 2 },
    PointingHead { gqa_ordinal: 7, query_head: 10 },
    PointingHead { gqa_ordinal: 5, query_head: 15 },
    PointingHead { gqa_ordinal: 5, query_head: 7 },
    PointingHead { gqa_ordinal: 5, query_head: 5 },
    PointingHead { gqa_ordinal: 5, query_head: 4 },
    PointingHead { gqa_ordinal: 4, query_head: 4 },
    PointingHead { gqa_ordinal: 6, query_head: 1 },
];
const TEXT_POINT: PointingHead = PointingHead { gqa_ordinal: 8, query_head: 3 };

fn image_set() -> Vec<PointingHead> {
    let mut set = Vec::new();
    for gqa_ordinal in [2, 5, 9] {
        for query_head in [0, 3, 7, 8, 12, 15] {
            set.push(PointingHead { gqa_ordinal, query_head });
        }
    }
    set
}

fn vision() -> Vision {
    Vision::new(VISION_CONTEXT).expect("an envelope").with_residency(VisionResidency::Host)
}

struct Load {
    compute: RuntimeCompute<FlashNextLeaf>,
    frontend: FrontendSet,
    processor: VisionProcessor,
    /// The same, bounded at [`BF16_IMAGE_TOKENS`].
    smaller: VisionProcessor,
    /// Every id the output head writes: the readout reads the whole row.
    vocab: Arc<[TokenId]>,
    next_request: u64,
}

/// One load of `kv_format`, as the served one: the served prompt activations,
/// vision with an item bound of a 4,096 px image, the staging ring that item
/// encodes beside. `None` where the profile allows a skip.
fn load(kv_format: KvFormat) -> Option<Load> {
    let path = qwen4_test_artifact();
    if !path.exists() && gpu_profile::skip_or_fail(&format!("no Qwen4-35B-A3B artifact at {}", path.display())) {
        return None;
    }
    let reader = Reader::open(&path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    let frontend = FrontendSet::from_reader(&reader).unwrap_or_else(|e| panic!("frontend: {e}"));
    let geometry = ignis_artifact::flash_next::FlashNextGeometry::of(&reader).expect("the geometry");
    let plan = ignis_artifact::flash_next::bind_as(&reader, ModelFamily::Qwen4_35bA3b.model_id(), &geometry)
        .unwrap_or_else(|e| panic!("bind the artifact: {e:?}"));
    let catalog = ignis_core::residency::load::catalog(&plan.experts).unwrap_or_else(|e| panic!("the experts: {e}"));
    let ring = ignis_core::residency::prefill_staging_ring_bytes(&catalog);
    drop((plan, reader));
    let bounded = |tokens: u64| {
        let mut options = frontend.vision_processor().expect("the vision processor").options().clone();
        options.max_vision_tokens = tokens;
        options.max_raw_patches = tokens * 4;
        VisionProcessor::new(frontend.tokenizer(), options).expect("the bounded processor")
    };
    let processor = bounded(u64::from(vision().envelope_tokens(VISION_CONTEXT)));
    let smaller = bounded(BF16_IMAGE_TOKENS);
    let experts = if qwen4_test_experts_nvfp4() { ClassSet::Nvfp4 } else { ClassSet::Trellis };
    let family = ModelFamily::Qwen4_35bA3b;
    let options = qwen4_test_options(EngineOptions {
        prefill_chunk_tokens: CHUNK,
        max_context_tokens: ENGINE_CONTEXT,
        kv_format,
        decode_lanes: 1,
        kv_pool_pages: Some(POOL_TOKENS / 64),
        vision: Some(vision().with_item_max_tokens(
            u32::try_from(processor.options().max_item_tokens()).expect("an item bound is at most the envelope"),
        )),
        prefill_dense_activations: PrefillDenseSwitch::default().route(PrefillDenseFormat::default(), family, experts),
        prefill_hc_activations: PrefillHcActivations::Auto.for_family(family),
        ..EngineOptions::default()
    });
    let options = EngineOptions {
        expert_cache_bytes: options.expert_cache_bytes.min(catalog.total_bytes().saturating_sub(ring)),
        planned_staging_ring_bytes: ring,
        ..options
    };
    let leaf = match FlashNextLeaf::open(&path, options) {
        Ok(leaf) => leaf,
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("open the Qwen4-35B-A3B leaf ({kv_format:?}): {e}"));
            return None;
        }
    };
    let model = Arc::new(Model::load(Arc::new(leaf)).unwrap_or_else(|e| panic!("model load: {e:?}")));
    // A leaf error's message is a tracing event: printed, so a failure says what failed.
    let _ = tracing_subscriber::fmt().with_max_level(tracing::Level::ERROR).try_init();
    let vocab: Arc<[TokenId]> = (0..geometry.vocab as TokenId).collect();
    Some(Load { compute: RuntimeCompute::new(model, NO_EOS), frontend, processor, smaller, vocab, next_request: 1 })
}

/// `len` tokens of ordinary text, numbered lines so no two are alike.
fn text(frontend: &FrontendSet, len: usize) -> Vec<TokenId> {
    let mut ids = Vec::new();
    let mut line = 0;
    while ids.len() < len {
        ids.extend(frontend.tokenizer().encode(&format!("{line}. {TEXT}")).expect("tokenize"));
        line += 1;
    }
    ids.truncate(len);
    ids
}

/// A prompt and what its reading chunk asks.
#[derive(Clone)]
struct Case {
    label: String,
    tokens: Vec<TokenId>,
    multimodal: Option<Arc<Multimodal>>,
    query: AttentionQuery,
}

impl Case {
    /// A text of `len` tokens: the pointing head and the rows over its keys
    /// but the first and the reading chunk's.
    fn text(frontend: &FrontendSet, len: usize) -> Self {
        let tokens = text(frontend, len);
        let key_begin = 16u32;
        let key_count = (len - TAIL) as u32 - key_begin;
        Self {
            label: format!("a text of {len} tokens"),
            tokens,
            multimodal: None,
            query: AttentionQuery {
                head: TEXT_POINT,
                key_begin,
                key_count,
                set: Some(SetQuery::rows(ROWS.to_vec())),
            },
        }
    }

    /// The image at `path`, prepared by `processor`, and an instruction, as a
    /// `point` asks it, thinking off, the forced `{"x":` after it: the
    /// pointing head and the set over the image's keys, its first and last
    /// cells excluded.
    fn image(load: &Load, processor: &VisionProcessor, path: &str) -> Self {
        let file = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../server/tests/fixtures/pointing").join(path);
        let image = std::fs::read(&file).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
        let messages = [ChatMessage {
            role: Role::User,
            content: MessageContent::Parts(vec![
                ContentPart::Image { url: None },
                ContentPart::Text("{\"instruction\": \"click the blue button\"}".to_owned()),
            ]),
            tool_calls: Vec::new(),
            reasoning_content: None,
        }];
        let options = ChatRenderOptions { enable_thinking: false, ..Default::default() };
        let tokenizer = load.frontend.tokenizer();
        let encoded = qwen4_chat::encode(tokenizer, &messages, &[], &options).expect("encode the prompt");
        let media = processor.prepare_media(0, &image).expect("prepare the image");
        let prepared = processor.place_media(&encoded.tokens, vec![media], &[]).expect("place the image");
        let (mut tokens, mut prompt) = Multimodal::from_prepared(prepared);
        let forced = tokenizer.encode("{\"x\":").expect("encode the forced opening");
        assert!(prompt.append_text(forced.len()), "the forced opening extends the prompt");
        tokens.extend_from_slice(&forced);
        let item = &prompt.media[0];
        let (begin, count) = (item.token_span.begin, item.token_span.count);
        let (rows, cols) = ((item.grid.h / 2) as usize, (item.grid.w / 2) as usize);
        assert_eq!(rows * cols, count, "{path}: the span is the merged grid");
        assert!(begin + count + TAIL <= tokens.len(), "{path}: the reading chunk is text after the image");
        let set = SetQuery {
            heads: image_set().into(),
            read: SetRead::Peaks { excluded: vec![0, count as u32 - 1].into(), grid_cols: cols as u32 },
        };
        Self {
            label: format!("{path}, {count} image keys ({rows}x{cols}) in {} tokens", tokens.len()),
            tokens,
            multimodal: Some(Arc::new(prompt)),
            query: AttentionQuery { head: POINT, key_begin: begin as u32, key_count: count as u32, set: Some(set) },
        }
    }

    fn span(&self) -> std::ops::Range<u64> {
        let begin = u64::from(self.query.key_begin);
        begin..begin + u64::from(self.query.key_count)
    }
}

impl Load {
    fn job(&self, case: &Case, request: u64, start: usize, len: usize) -> PrefillJob {
        PrefillJob {
            request,
            tokens: case.tokens[start..start + len].to_vec(),
            context_tokens: case.tokens.len() as u32,
            start_position: start as u32,
            params: DecodeParams::default(),
            shared_prefix: None,
            publish_prefix: None,
            checkpoint: None,
            capture_checkpoint: None,
            multimodal: case.multimodal.clone(),
            readout: None,
            permitted: None,
            attention: None,
            reasoning_close: None,
            drafter_floor: 0,
            next_prompt_token: None,
            checked: false,
        }
    }

    /// A fresh request's head, then its reading chunk as `read` runs it (with
    /// `attention`, if any, and every id's logits): the head's and the
    /// chunk's times, and what `read` gave back. The request is released.
    fn prefill<T>(
        &mut self,
        case: &Case,
        attention: Option<AttentionQuery>,
        read: impl FnOnce(&RuntimeCompute<FlashNextLeaf>, PrefillJob) -> T,
    ) -> (Duration, Duration, T) {
        let request = self.next_request;
        self.next_request += 1;
        let n = case.tokens.len();
        let began = Instant::now();
        self.compute.prefill_step(&[self.job(case, request, 0, n - TAIL)]).unwrap_or_else(|e| panic!("{}: the head: {e:?}", case.label));
        let head = began.elapsed();
        let tail = PrefillJob { readout: Some(self.vocab.clone()), attention, ..self.job(case, request, n - TAIL, TAIL) };
        let began = Instant::now();
        let value = read(&self.compute, tail);
        let chunk = began.elapsed();
        self.compute.release(request);
        (head, chunk, value)
    }

    /// The reading chunk's outcome; panics on an error.
    fn outcome(compute: &RuntimeCompute<FlashNextLeaf>, job: PrefillJob, label: &str) -> PrefillOutcome {
        compute.prefill_step(&[job]).unwrap_or_else(|e| panic!("{label}: the reading chunk: {e:?}")).remove(0)
    }

    /// The logits of a prefill of `case` that names no readout.
    fn plain(&mut self, case: &Case) -> Vec<f32> {
        let label = case.label.clone();
        let (_, _, outcome) = self.prefill(case, None, |compute, job| Self::outcome(compute, job, &label));
        logits(&outcome, &label)
    }
}

fn logits(outcome: &PrefillOutcome, label: &str) -> Vec<f32> {
    outcome.readout.as_ref().unwrap_or_else(|| panic!("{label}: no logits")).logits.clone()
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Armed layer `head.gqa_ordinal`'s row of the tap's `read` reading (the tap
/// arms every layer, in order).
fn tap_row<'t>(tapped: &'t Tapped, head: PointingHead) -> &'t [f32] {
    tapped.read(head.gqa_ordinal as usize, head.query_head as usize)
}

/// The readout against the tap, every bar of the module's doc.
fn check_against_tap(case: &Case, scores: &AttentionScores, tapped: &Tapped) {
    let label = &case.label;
    let visible = case.tokens.len();
    assert!(tapped.seen.iter().all(|&s| s), "{label}: the tap scored every layer");
    let listed = visible > DENSE_KEYS;
    for (layer, &read) in tapped.read_keys.iter().enumerate() {
        if listed {
            assert!(
                read > 0 && read <= DENSE_KEYS as i64,
                "{label}: layer {layer} read {read} of {visible} keys, past {DENSE_KEYS} at most {DENSE_KEYS}"
            );
        } else {
            assert_eq!(read, visible as i64, "{label}: layer {layer} reads every key below {DENSE_KEYS}");
        }
    }
    let point = tap_row(tapped, case.query.head);
    assert!(same_bits(&scores.scores, point), "{label}: the pointing head {} is not the tap's read reading", case.query.head);
    let finite = scores.scores.iter().filter(|s| s.is_finite()).count();
    if listed {
        assert!(finite <= DENSE_KEYS, "{label}: {finite} keys carry mass, past the {DENSE_KEYS} a row reads");
    } else {
        assert_eq!(finite, scores.scores.len(), "{label}: below {DENSE_KEYS} keys every key is scored");
    }
    let set = case.query.set.as_ref().expect("a set");
    match &set.read {
        SetRead::Rows => {
            let rows = scores.set_rows.as_deref().expect("the rows");
            let span = scores.scores.len();
            for (i, &head) in set.heads.iter().enumerate() {
                assert!(same_bits(&rows[i * span..(i + 1) * span], tap_row(tapped, head)), "{label}: {head}'s row is not the tap's");
            }
            eprintln!("  {label}: the pointing head and {} rows of {span} keys are the tap's, {finite} keys read", set.heads.len());
        }
        SetRead::Peaks { excluded, grid_cols } => {
            let argmax = scores.set_argmax.as_deref().expect("the argmax");
            let peak = scores.set_peak.as_deref().expect("the peaks");
            let neighbours = scores.set_neighbours.as_deref().expect("the neighbours");
            let cols = *grid_cols as i64;
            for (i, &head) in set.heads.iter().enumerate() {
                let row = tap_row(tapped, head);
                // The tap's argmax over its finite scores less the excluded keys, the larger index on a tie.
                let mut best: Option<usize> = None;
                for (k, &s) in row.iter().enumerate() {
                    if s.is_finite() && !excluded.contains(&(k as u32)) && best.is_none_or(|b| s >= row[b]) {
                        best = Some(k);
                    }
                }
                let best = best.unwrap_or_else(|| panic!("{label}: {head} read no key of the span"));
                assert_eq!(argmax[i] as usize, best, "{label}: {head}'s peak");
                assert_eq!(peak[i].to_bits(), row[best].to_bits(), "{label}: {head}'s score at its peak");
                let (k, count) = (best as i64, row.len() as i64);
                let (col, grid_row, rows) = (k % cols, k / cols, (count + cols - 1) / cols);
                let around = [
                    (col > 0).then_some(k - 1),
                    (col + 1 < cols).then_some(k + 1),
                    (grid_row > 0).then_some(k - cols),
                    (grid_row + 1 < rows).then_some(k + cols),
                ];
                for (n, key) in around.into_iter().enumerate() {
                    let expected = key.filter(|&key| key < count).map(|key| row[key as usize]).filter(|s| s.is_finite());
                    assert_eq!(
                        neighbours[4 * i + n].map(f32::to_bits),
                        expected.map(f32::to_bits),
                        "{label}: {head}'s neighbour {n}"
                    );
                }
            }
            eprintln!(
                "  {label}: the pointing head's {} scores are the tap's ({finite} read), {} heads peak where it peaks",
                scores.scores.len(),
                set.heads.len()
            );
        }
    }
}

/// Each case: a prefill that names no readout, then the same prompt with the
/// readout and the tap on its reading chunk -- the logits the same bits, the
/// scores the tap's.
fn read_as_the_tap(load: &mut Load, case: &Case, kv: &str) {
    let plain = load.plain(case);
    let label = format!("{} [{kv}]", case.label);
    let tap = ScoreTap::qwen4(case.tokens.len() as u64 - 1, case.span());
    assert_eq!(tap.ordinals.len(), QWEN4_ATTENTION_LAYERS);
    let (_, _, (outcome, tapped)) = load.prefill(case, Some(case.query.clone()), |compute, job| {
        with_score_tap(&tap, || Load::outcome(compute, job, &label)).unwrap_or_else(|e| panic!("{label}: the tap: {e}"))
    });
    assert!(same_bits(&logits(&outcome, &label), &plain), "{label}: the readout moved the prefill's logits");
    let scores = outcome.attention.as_ref().unwrap_or_else(|| panic!("{label}: the readout came back unread"));
    check_against_tap(&Case { label, ..case.clone() }, scores, &tapped);
}

fn the_readout_reads_what_the_tap_reads(kv_format: KvFormat) -> Option<(Load, Vec<Case>)> {
    let mut load = load(kv_format)?;
    let kv = format!("{kv_format:?}");
    let past = match kv_format {
        KvFormat::Bf16 => &load.smaller,
        _ => &load.processor,
    };
    let cases = vec![
        Case::text(&load.frontend, 300),
        Case::text(&load.frontend, 2600),
        Case::image(&load, &load.processor, "1024/scene0000.png"),
        Case::image(&load, past, "medium.png"),
    ];
    assert!(cases[0].tokens.len() <= DENSE_KEYS && cases[1].tokens.len() > DENSE_KEYS, "a text below and one past");
    assert!(cases[2].tokens.len() <= DENSE_KEYS && cases[3].tokens.len() > DENSE_KEYS, "an image below and one past");
    eprintln!("Qwen4-35B-A3B's attention readout, {kv} KV:");
    for case in &cases {
        read_as_the_tap(&mut load, case, &kv);
    }
    Some((load, cases))
}

#[test]
#[ignore = "GPU, the real Qwen4-35B-A3B artifact, --features attn-tap"]
fn under_bf16_keys_the_readout_returns_the_taps_scores_and_keeps_the_prefill() {
    the_readout_reads_what_the_tap_reads(KvFormat::Bf16);
}

#[test]
#[ignore = "GPU, the real Qwen4-35B-A3B artifact, --features attn-tap"]
fn under_hq_keys_the_readout_returns_the_taps_scores_keeps_the_prefill_and_fails_only_its_question() {
    let Some((mut load, cases)) = the_readout_reads_what_the_tap_reads(KvFormat::HqE8_2b) else { return };
    let short = &cases[0];
    let plain = load.plain(short);

    // A span that reaches past the query: keys no attention read. The
    // question fails; the prefill stands, its logits the same bits.
    let n = short.tokens.len() as u32;
    let past = AttentionQuery { key_begin: n - 8, key_count: 16, ..short.query.clone() };
    let (_, _, (outcome, live)) = load.prefill(short, Some(past), |compute, job| {
        (Load::outcome(compute, job, "past the query"), compute.live_sequences())
    });
    assert!(outcome.attention.is_none(), "a span past the query comes back unread");
    assert!(same_bits(&logits(&outcome, "past the query"), &plain), "the unread readout's prefill is the plain one");
    assert_eq!(live, 1, "the prefill stands");

    // A head the model does not have: refused by name, before any device
    // work; the load prefills the next prompt as before.
    let absent = AttentionQuery { head: PointingHead { gqa_ordinal: 0, query_head: 16 }, ..short.query.clone() };
    let (_, _, refused) = load.prefill(short, Some(absent), |compute, job| compute.prefill_step(&[job]).map(|_| ()));
    assert!(refused.is_err(), "a head the model does not have is refused");
    assert!(same_bits(&load.plain(short), &plain), "after a refused readout the load prefills as before");
    eprintln!("  a span past the query: unread, the prefill standing; a head the model has not: refused");

    // The readout's cost: the reading chunk with and without it, in pairs.
    let timed = [cases[1].clone(), Case::text(&load.frontend, 32_768), cases[3].clone()];
    eprintln!("the readout's cost, hq-e8-2b, the reading chunk of {TAIL} tokens (median of 3 pairs):");
    for case in &timed {
        let (mut heads, mut plain_chunks, mut read_chunks) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..3 {
            let label = case.label.clone();
            let (head, chunk, _) = load.prefill(case, None, |compute, job| Load::outcome(compute, job, &label));
            heads.push(head);
            plain_chunks.push(chunk);
            let (head, chunk, outcome) =
                load.prefill(case, Some(case.query.clone()), |compute, job| Load::outcome(compute, job, &label));
            assert!(outcome.attention.is_some(), "{label}: read");
            heads.push(head);
            read_chunks.push(chunk);
        }
        let median = |mut v: Vec<Duration>| {
            v.sort();
            v[v.len() / 2]
        };
        let (head, plain_chunk, read_chunk) = (median(heads), median(plain_chunks.clone()), median(read_chunks.clone()));
        let added = read_chunk.as_secs_f64() - plain_chunk.as_secs_f64();
        eprintln!(
            "  {}: the prefill {:.1} ms; the reading chunk {:.2} ms plain ({:?}), {:.2} ms read ({:?}): +{:.2} ms, {:.2}% of the prefill",
            case.label,
            (head + plain_chunk).as_secs_f64() * 1e3,
            plain_chunk.as_secs_f64() * 1e3,
            plain_chunks.iter().map(|d| (d.as_secs_f64() * 1e4).round() / 10.0).collect::<Vec<_>>(),
            read_chunk.as_secs_f64() * 1e3,
            read_chunks.iter().map(|d| (d.as_secs_f64() * 1e4).round() / 10.0).collect::<Vec<_>>(),
            added * 1e3,
            100.0 * added / (head + plain_chunk).as_secs_f64()
        );
    }
}
