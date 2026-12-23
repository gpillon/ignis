//! Qwen4-35B-A3B's attention-score tap on the card (GitHub #1010, spec
//! #997; `kernel/include/ignis_fn_attention_tap.h`, `ignis_core::fn_attn_tap`).
//!
//! At a prefill's last position, the tap scores each of the model's 160
//! heads -- 10 attention layers of 16 -- over a named span of keys, in two
//! readings: on the keys the attention read (`-inf` on the others) and on
//! every key of the span. Held here, under each KV format, on three prompts:
//!
//! - a short text (300 tokens): the two readings are the same bits, every
//!   key read, and the scores agree with the host's `q . k / 16` from the
//!   query row and the keys before the cache the tap copied -- a reference
//!   outside the program, in f64;
//! - a text of exactly 2,051 tokens, the most a row reads densely: the two
//!   readings are still the same bits;
//! - a text of 2,600 tokens, past it: the attention read only the keys its
//!   indexer listed (at most 2,051 of them), the read reading has exactly
//!   those finite and equal to the every reading's, and the every reading
//!   still agrees with the reference;
//! - an image with its question: the scores over the image's keys, at their
//!   prompt positions, agree with the reference.
//!
//! The bars, written before the first run. BF16 KV: the attention reads the
//! keys before the cache bit for bit, so the scores differ from the host's by
//! the sum's order alone: `|d| <= 2e-3 + 1e-4 |ref|`. hq-e8-2b: the row's own
//! key is read plain, the 512 before it through the residual window's round
//! trip (a rotation and two BF16 roundings), the sinks from the side planes:
//! on those `|d| <= 0.05 + 0.01 |ref|`; every other key comes from the codec,
//! where the median over the heads of the scores' correlation with the
//! reference is at least 0.5 (a key read from the wrong row correlates near
//! 0).
//!
//! Machine-local, the non-default `attn-tap` feature, outside the GPU
//! profile (`mk/gpu-tests.txt`: exempt); under the lock:
//! `make gpu-run CMD='cargo test -p ignis-core --features cuda,attn-tap --test qwen4_attention_tap_gpu -- --ignored --test-threads=1 --nocapture'`.
//! `IGNIS_TEST_QWEN4_EXPERTS=nvfp4` runs it on the NVFP4 file.

#![cfg(all(feature = "cuda", feature = "attn-tap"))]

use std::path::PathBuf;

use ignis_artifact::vision::VisionProcessor;
use ignis_artifact::{qwen4_chat, ChatMessage, ChatRenderOptions, ContentPart, FrontendSet, MessageContent, Reader, Role};
use ignis_core::flash_next::{qwen4_test_artifact, qwen4_test_options, EngineOptions, FlashNextEngine, PrefixKeep};
use ignis_core::fn_attn_tap::{AttentionScores, ScoreTap, DENSE_KEYS, QWEN4_ATTENTION_LAYERS, QWEN4_Q_HEADS};
use ignis_core::kv_format::KvFormat;
use ignis_core::step::{MultimodalPrefill, SpanMediaColumns};
use ignis_core::vision::Multimodal;
use ignis_core::{gpu_profile, Vision, VisionResidency};

const MAX_CONTEXT: u32 = 8192;
/// The serving default: the long prompts cross three chunks.
const PREFILL_CHUNK: u32 = 1024;
/// The image's tokens at most: a small image keeps its prompt inside the
/// residual window.
const IMAGE_TOKENS: u64 = 256;
/// The residual window and its sinks (`kGqaHqRecentKeys`, `kGqaHqSinkKeys`).
const RECENT: usize = 512;
const SINKS: usize = 32;

const TEXT: &str = "The harbour master kept a ledger of every ship that came in. ";

fn vision() -> Vision {
    Vision::new(MAX_CONTEXT).expect("an envelope").with_residency(VisionResidency::Host)
}

fn engine(kv_format: KvFormat) -> Option<FlashNextEngine> {
    engine_with(kv_format, 0)
}

/// [`engine`] with `retained` device retained slots (a shared prefix's
/// checkpoint takes one).
fn engine_with(kv_format: KvFormat, retained: u32) -> Option<FlashNextEngine> {
    let path = qwen4_test_artifact();
    if !path.exists() {
        gpu_profile::skip_or_fail(&format!("no Qwen4-35B-A3B artifact at {}", path.display()));
        return None;
    }
    let options = qwen4_test_options(EngineOptions {
        prefill_chunk_tokens: PREFILL_CHUNK,
        max_context_tokens: MAX_CONTEXT,
        kv_format,
        decode_lanes: 1,
        capture_graphs: false,
        vision: Some(vision()),
        retained_device_slots: retained,
        ..EngineOptions::default()
    });
    match FlashNextEngine::load_artifact(&path, options) {
        Ok(engine) => Some(engine),
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("load Qwen4-35B-A3B with vision ({kv_format:?}): {e}"));
            None
        }
    }
}

fn frontend() -> FrontendSet {
    let reader = Reader::open(&qwen4_test_artifact()).expect("open the artifact");
    FrontendSet::from_reader(&reader).expect("frontend")
}

/// `len` tokens of ordinary text, numbered lines so no two are alike.
fn text(frontend: &FrontendSet, len: usize) -> Vec<u32> {
    let mut ids = Vec::new();
    let mut line = 0;
    while ids.len() < len {
        ids.extend(frontend.tokenizer().encode(&format!("{line}. {TEXT}")).expect("tokenize"));
        line += 1;
    }
    ids.truncate(len);
    ids
}

/// The bar a key's score is held to against the host's reference.
#[derive(Clone, Copy)]
enum Bar {
    /// The attention read the key before the cache, bit for bit.
    Exact,
    /// Through the residual window's round trip.
    Window,
}

impl Bar {
    fn holds(self, score: f32, reference: f64) -> bool {
        let d = (f64::from(score) - reference).abs();
        match self {
            Self::Exact => d <= 2e-3 + 1e-4 * reference.abs(),
            Self::Window => d <= 0.05 + 0.01 * reference.abs(),
        }
    }
}

/// Every head of every layer seen, the span's scores of each reading in its
/// place: 160 heads, each over the span.
fn check_shape(what: &str, scores: &AttentionScores) {
    assert_eq!(scores.tap.ordinals.len(), QWEN4_ATTENTION_LAYERS, "{what}: the layers armed");
    assert!(scores.seen.iter().all(|&s| s), "{what}: a layer never scored the query row: {:?}", scores.seen);
    assert_eq!(scores.read.len(), QWEN4_ATTENTION_LAYERS * QWEN4_Q_HEADS * scores.keys(), "{what}: the read reading's size");
    assert_eq!(scores.every.len(), scores.read.len(), "{what}: the every reading's size");
    assert!(scores.every.iter().all(|s| s.is_finite()), "{what}: a key of the span unscored in the every reading");
}

/// Both readings the same bits, every key read.
fn check_read_every_key(what: &str, scores: &AttentionScores, visible: usize) {
    assert!(
        scores.read_keys.iter().all(|&n| n == visible as i64),
        "{what}: every one of the {visible} visible keys is read, not {:?}",
        scores.read_keys
    );
    let same = scores.read.iter().zip(&scores.every).all(|(r, e)| r.to_bits() == e.to_bits());
    assert!(same, "{what}: below {DENSE_KEYS} keys the two readings must be the same bits");
}

/// The every reading against the host's reference, key by key, each key's
/// position (`span.start + i`) naming its bar; `None` leaves a key to
/// [`check_codec_keys`].
fn check_reference(what: &str, scores: &AttentionScores, bar: impl Fn(usize) -> Option<Bar>) {
    let start = scores.tap.span.start as usize;
    let (mut held, mut worst) = (0usize, 0f64);
    for layer in 0..QWEN4_ATTENTION_LAYERS {
        for head in 0..QWEN4_Q_HEADS {
            let reference = scores.reference(layer, head);
            for (i, (&s, &r)) in scores.every(layer, head).iter().zip(&reference).enumerate() {
                let Some(bar) = bar(start + i) else { continue };
                assert!(
                    bar.holds(s, r),
                    "{what}: layer {layer} head {head} key {}: the tap scored {s}, the host {r}",
                    start + i
                );
                held += 1;
                worst = worst.max((f64::from(s) - r).abs());
            }
        }
    }
    eprintln!("{what}: {held} scores within the bar of the host's, the largest gap {worst:.2e}");
    assert!(held > 0, "{what}: no key held to the reference");
}

/// The codec's keys: the median over the heads of the every reading's
/// correlation with the reference.
fn check_codec_keys(what: &str, scores: &AttentionScores, codec: impl Fn(usize) -> bool) {
    let start = scores.tap.span.start as usize;
    let mut correlations = Vec::new();
    for layer in 0..QWEN4_ATTENTION_LAYERS {
        for head in 0..QWEN4_Q_HEADS {
            let reference = scores.reference(layer, head);
            let pairs: Vec<(f64, f64)> = scores
                .every(layer, head)
                .iter()
                .zip(&reference)
                .enumerate()
                .filter(|(i, _)| codec(start + i))
                .map(|(_, (&s, &r))| (f64::from(s), r))
                .collect();
            let n = pairs.len() as f64;
            let (ms, mr) = (pairs.iter().map(|p| p.0).sum::<f64>() / n, pairs.iter().map(|p| p.1).sum::<f64>() / n);
            let cov: f64 = pairs.iter().map(|p| (p.0 - ms) * (p.1 - mr)).sum();
            let (vs, vr): (f64, f64) =
                (pairs.iter().map(|p| (p.0 - ms).powi(2)).sum(), pairs.iter().map(|p| (p.1 - mr).powi(2)).sum());
            correlations.push(cov / (vs * vr).sqrt());
        }
    }
    correlations.sort_by(f64::total_cmp);
    let median = correlations[correlations.len() / 2];
    eprintln!(
        "{what}: the codec's keys correlate with the host's at a median of {median:.4} (lowest {:.4})",
        correlations[0]
    );
    assert!(median >= 0.5, "{what}: the codec's keys' scores correlate at a median of {median}, under 0.5");
}

/// Past 2,051 keys: the attention read its indexer's list, the read reading
/// holds those keys' scores and `-inf` on the rest.
fn check_read_listed_keys(what: &str, scores: &AttentionScores, visible: usize) {
    for (layer, &read) in scores.read_keys.iter().enumerate() {
        assert!(
            read > 0 && read <= DENSE_KEYS as i64 && read < visible as i64,
            "{what}: layer {layer} read {read} of {visible} keys; past {DENSE_KEYS} it reads its list, at most {DENSE_KEYS}"
        );
        for head in 0..QWEN4_Q_HEADS {
            let (read_row, every_row) = (scores.read(layer, head), scores.every(layer, head));
            let finite = read_row.iter().filter(|s| s.is_finite()).count();
            assert_eq!(finite as i64, read, "{what}: layer {layer} head {head}: one finite score a key read");
            for (i, (&r, &e)) in read_row.iter().zip(every_row).enumerate() {
                assert!(
                    r.to_bits() == e.to_bits() || r == f32::NEG_INFINITY,
                    "{what}: layer {layer} head {head} key {i}: read {r}, every {e}"
                );
            }
        }
    }
    // The own key is always in its row's list (its incomplete block, or its
    // complete one picked or not): not asserted -- the list is the indexer's.
    eprintln!("{what}: the attention read {:?} of {visible} keys", scores.read_keys);
}

fn tapped_text(engine: &FlashNextEngine, tokens: &[u32], what: &str) -> AttentionScores {
    let query = tokens.len() as u64 - 1;
    let tap = ScoreTap::qwen4(query, 0..query + 1).with_reference();
    let (_, scores) = engine.tapped_prompt(tokens, None, &tap).unwrap_or_else(|e| panic!("{what}: {e}"));
    check_shape(what, &scores);
    scores
}

/// The image and its question, as the model's encoder writes them, thinking
/// off: its tokens and its prompt, the image's span in it.
fn image_prompt(frontend: &FrontendSet) -> (Vec<u32>, Multimodal) {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../server/tests/fixtures/vision_canary");
    let fixture: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("fixture.json")).expect("the canary fixture")).expect("json");
    let canary = &fixture["canaries"][0];
    let image = std::fs::read(dir.join(canary["image"].as_str().expect("an image"))).expect("the canary image");
    let mut options = frontend.vision_processor().expect("the vision processor").options().clone();
    options.max_vision_tokens = IMAGE_TOKENS;
    options.max_raw_patches = IMAGE_TOKENS * 4;
    let processor = VisionProcessor::new(frontend.tokenizer(), options).expect("the bounded processor");
    let messages = [ChatMessage {
        role: Role::User,
        content: MessageContent::Parts(vec![
            ContentPart::Image { url: None },
            ContentPart::Text(canary["question"].as_str().expect("a question").to_owned()),
        ]),
        tool_calls: Vec::new(),
        reasoning_content: None,
    }];
    // Qwen4-35B-A3B's own encoder, then the image's placeholder expanded among its
    // ids, as the server's template provider prepares it.
    let options = ChatRenderOptions { enable_thinking: false, ..Default::default() };
    let encoded = qwen4_chat::encode(frontend.tokenizer(), &messages, &[], &options).expect("encode the prompt");
    let media = processor.prepare_media(0, &image).expect("prepare the image");
    let prepared = processor.place_media(&encoded.tokens, vec![media], &[]).expect("place the image");
    let (tokens, multimodal) = Multimodal::from_prepared(prepared);
    assert_eq!(multimodal.media.len(), 1, "one image");
    (tokens, multimodal)
}

fn tapped_image(engine: &FlashNextEngine, frontend: &FrontendSet, what: &str) -> (AttentionScores, usize) {
    let (tokens, multimodal) = image_prompt(frontend);
    let span = multimodal.media[0].token_span;
    let embedding = engine.encode_media(&multimodal.media[0]).unwrap_or_else(|e| panic!("{what}: encode: {e}"));
    let scatter: Vec<i32> = (span.begin as i32..(span.begin + span.count) as i32).collect();
    let prefill = MultimodalPrefill {
        positions: &multimodal.positions,
        rope_delta: multimodal.rope_delta,
        media: Some(SpanMediaColumns { embedding: &embedding, first_column: 0, scatter_indices: &scatter }),
        previous: None,
    };
    let query = tokens.len() as u64 - 1;
    let keys = span.begin as u64..(span.begin + span.count) as u64;
    eprintln!("{what}: {} prompt tokens, the image at {keys:?}", tokens.len());
    let tap = ScoreTap::qwen4(query, keys).with_reference();
    let (_, scores) = engine.tapped_prompt(&tokens, Some(prefill), &tap).unwrap_or_else(|e| panic!("{what}: {e}"));
    check_shape(what, &scores);
    (scores, tokens.len())
}

#[test]
#[ignore = "GPU, the real Qwen4-35B-A3B artifact, --features attn-tap"]
fn under_bf16_keys_the_tap_scores_every_head_twice_as_the_host_does() {
    let Some(engine) = engine(KvFormat::Bf16) else { return };
    let frontend = frontend();

    let short = tapped_text(&engine, &text(&frontend, 300), "bf16, 300 keys");
    check_read_every_key("bf16, 300 keys", &short, 300);
    check_reference("bf16, 300 keys", &short, |_| Some(Bar::Exact));

    let edge = tapped_text(&engine, &text(&frontend, DENSE_KEYS), "bf16, 2,051 keys");
    check_read_every_key("bf16, 2,051 keys", &edge, DENSE_KEYS);

    let long = tapped_text(&engine, &text(&frontend, 2600), "bf16, 2,600 keys");
    check_read_listed_keys("bf16, 2,600 keys", &long, 2600);
    check_reference("bf16, 2,600 keys", &long, |_| Some(Bar::Exact));

    let (image, prompt) = tapped_image(&engine, &frontend, "bf16, an image");
    check_read_every_key("bf16, an image", &image, prompt);
    check_reference("bf16, an image", &image, |_| Some(Bar::Exact));
}

#[test]
#[ignore = "GPU, the real Qwen4-35B-A3B artifact, --features attn-tap"]
fn under_hq_keys_the_tap_scores_the_keys_where_the_attention_read_them() {
    let Some(engine) = engine(KvFormat::HqE8_2b) else { return };
    let frontend = frontend();

    // Within the window, every key comes through it.
    let short = tapped_text(&engine, &text(&frontend, 300), "hq, 300 keys");
    check_read_every_key("hq, 300 keys", &short, 300);
    check_reference("hq, 300 keys", &short, |_| Some(Bar::Window));

    let edge = tapped_text(&engine, &text(&frontend, DENSE_KEYS), "hq, 2,051 keys");
    check_read_every_key("hq, 2,051 keys", &edge, DENSE_KEYS);

    // The window, the sinks, and the codec's keys between them.
    let long = tapped_text(&engine, &text(&frontend, 2600), "hq, 2,600 keys");
    check_read_listed_keys("hq, 2,600 keys", &long, 2600);
    let query = 2599;
    let exact = |p: usize| p < SINKS || p + RECENT >= query;
    check_reference("hq, 2,600 keys", &long, |p| exact(p).then_some(Bar::Window));
    check_codec_keys("hq, 2,600 keys", &long, |p| !exact(p));

    let (image, prompt) = tapped_image(&engine, &frontend, "hq, an image");
    assert!(prompt <= RECENT, "hq, an image: {prompt} prompt tokens leave the window");
    check_read_every_key("hq, an image", &image, prompt);
    check_reference("hq, an image", &image, |_| Some(Bar::Window));
}

/// GitHub #1019: a prompt over a shared prefix -- the served shortlist's
/// question over the prefix its baseline keeps, which the `locate` study's
/// dumps read (`FlashNextEngine::tapped_prefix`, `tapped_prompt_after`) -- is
/// tapped as the attention read it: the read reading holds the listed keys
/// alone; its own tokens' keys agree with the host's reference through the
/// residual window; the prefix's keys, which the prefill before it wrote and
/// no reference copied, score as the whole prompt's do (each head's every
/// reading over them correlating at a median of at least 0.9: a key read
/// from another row correlates near 0); and the prefix kept as a prompt
/// checkpoint or as a host snapshot gives the same bits.
#[test]
#[ignore = "GPU, the real Qwen4-35B-A3B artifact, --features attn-tap"]
fn under_hq_keys_a_prompt_over_a_shared_prefix_is_tapped_where_it_read_the_keys() {
    let Some(engine) = engine_with(KvFormat::HqE8_2b, 1) else { return };
    let frontend = frontend();
    let tokens = text(&frontend, 2600);
    let (cut, query) = (2500usize, 2599usize);
    let whole = tapped_text(&engine, &tokens, "hq, 2,600 keys whole");
    let tap = ScoreTap::qwen4(query as u64, 0..query as u64 + 1).with_reference();
    let mut kept = Vec::new();
    for keep in [PrefixKeep::Checkpoint, PrefixKeep::Snapshot] {
        let what = format!("hq, 2,600 keys over a {keep:?} prefix of {cut}");
        let prefix = engine.tapped_prefix(&tokens[..cut], Some(tokens[cut]), keep).unwrap_or_else(|e| panic!("{what}: {e}"));
        let (_, scores) =
            engine.tapped_prompt_after(&prefix, &tokens[cut..], &tap).unwrap_or_else(|e| panic!("{what}: {e}"));
        check_shape(&what, &scores);
        check_read_listed_keys(&what, &scores, 2600);
        check_reference(&what, &scores, |p| (p >= cut).then_some(Bar::Window));
        let mut correlations = Vec::new();
        for layer in 0..QWEN4_ATTENTION_LAYERS {
            for head in 0..QWEN4_Q_HEADS {
                let pairs: Vec<(f64, f64)> = scores.every(layer, head)[..cut]
                    .iter()
                    .zip(&whole.every(layer, head)[..cut])
                    .map(|(&a, &b)| (f64::from(a), f64::from(b)))
                    .collect();
                let n = pairs.len() as f64;
                let (ma, mb) = (pairs.iter().map(|p| p.0).sum::<f64>() / n, pairs.iter().map(|p| p.1).sum::<f64>() / n);
                let cov: f64 = pairs.iter().map(|p| (p.0 - ma) * (p.1 - mb)).sum();
                let (va, vb): (f64, f64) =
                    (pairs.iter().map(|p| (p.0 - ma).powi(2)).sum(), pairs.iter().map(|p| (p.1 - mb).powi(2)).sum());
                correlations.push(cov / (va * vb).sqrt());
            }
        }
        correlations.sort_by(f64::total_cmp);
        let median = correlations[correlations.len() / 2];
        eprintln!("{what}: the prefix's keys score as the whole prompt's at a median correlation of {median:.4} (lowest {:.4})", correlations[0]);
        assert!(median >= 0.9, "{what}: the prefix's keys correlate with the whole prompt's at a median of {median}");
        kept.push(scores);
    }
    assert!(kept[0].read == kept[1].read && kept[0].every == kept[1].every, "a checkpoint and a snapshot read other bits");
}
