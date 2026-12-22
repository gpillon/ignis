//! Where does Qwen4-35B-A3B's attention point on an **image**? The pointing
//! calibration's dump on this model (GitHub #1010, for the study #993), as
//! `attention_head_point_gpu.rs` writes the 27B's.
//!
//! For every scene of a set (`tools/pointing-scenes`: `scenes.py`,
//! `rectangles.py`, a `manifest.json` with each target's box), the prompt is
//! written as `/v1/decide` writes a point -- the system message
//! `point_system(3)`, the user message the image and `{"instruction": …}`,
//! thinking off, by the model's own encoder -- the forced `{"x":` appended, and prefilled once with the
//! program's attention-score tap (`ignis_core::fn_attn_tap`) armed on all 10
//! attention layers: each of their 16 query heads' scores `q . k / 16` at the
//! last position -- after `{"x":`, where the digit chain reads x's first
//! digit -- over the image's positions. Then the digit chain, continued from
//! the same prefill: three digits of x, each the most likely of the ten,
//! `,"y":` forced, three of y -- the chain the scorers guard the heads with.
//!
//! **Two readings, two dumps**, as the locate dump's
//! (`qwen4_attention_head_locate_gpu.rs`): `<stem>.json` on the keys the
//! attention read (`-inf` where its indexer listed none, past 2,051 visible
//! keys), `<stem>-every.json` on every key; the scenes' rows are in both.
//! Below 2,051 keys -- a 1,024 px scene's prompt -- the two are the same
//! bits.
//!
//! **The keys are the ones attention read**: the BF16 pages, or under
//! hq-e8-2b the rows the prompt route decoded for the query row (its own key
//! plain, the 512 before it through the residual window, the rest from the
//! codec). Positions are the image tokens' prompt indices.
//!
//! `IGNIS_POINT_SCENES=<dir with manifest.json>` (default: the committed
//! 1,024 px fixture, `tests/fixtures/pointing/1024`), `IGNIS_POINT_KV=hq|bf16`
//! (default hq, the served cache), `IGNIS_POINT_CHUNK=<tokens>` (default
//! 2,048, the served load's on the RTX 5090), `IGNIS_POINT_LIMIT=<n>`,
//! `IGNIS_POINT_OUT=<dir>` (default: the OS temp dir). The dump:
//! `<set>-qwen4-served-<kv>.bin` (and `-every.bin`), f16 little-endian,
//! `[scene][attention layer 0..10][query head 0..16][image position]`, and
//! the `.json` beside each with what `tools/pointing-scenes/engine_score.py`
//! and `ensemble_score.py` read: `shape`, `layers` (the backbone layers of
//! the attention ones), `q_heads`, `grid`, `side`, and a row per scene with
//! its box, centre and chain. `IGNIS_TEST_QWEN4_EXPERTS=nvfp4` dumps the
//! NVFP4 file.
//!
//! Nothing is asserted about where the heads point; what is asserted is the
//! measurement: the image's span from two sources, every head scored.
//!
//! The non-default `attn-tap` feature, outside the GPU profile; under the
//! lock: `make gpu-run CMD='cargo test -p ignis-server --features cuda,attn-tap
//! --test qwen4_attention_head_point_gpu -- --ignored --nocapture'`.

#![cfg(all(feature = "cuda", feature = "attn-tap"))]

#[path = "support/locate_tap.rs"]
mod locate_tap;

use std::path::PathBuf;

use ignis_artifact::vision::VisionProcessor;
use ignis_artifact::{qwen4_chat, ChatMessage, ChatRenderOptions, ContentPart, FrontendSet, MessageContent, Reader, Role};
use ignis_core::compute::ModelFamily;
use ignis_core::flash_next::{
    qwen4_test_artifact, qwen4_test_experts_nvfp4, qwen4_test_options, DeferredRows, EngineOptions, FlashNextEngine,
};
use ignis_core::fn_attn_tap::{ScoreTap, QWEN4_ATTENTION_LAYERS, QWEN4_Q_HEADS};
use ignis_core::residency::ClassSet;
use ignis_core::step::{MultimodalPrefill, SpanMediaColumns};
use ignis_core::vision::Multimodal;
use ignis_core::{gpu_profile, KvFormat, Vision, VisionResidency};
use ignis_server::decide::OrderedValue;
use ignis_server::numbers::point_system;
use ignis_server::runtime::EngineShape;
use serde::Deserialize;

use locate_tap::f32_to_f16;

/// A 1,024 px scene's prompt is about 1.2K tokens; a 4,096 px one 16.5K.
const MAX_CONTEXT: u32 = 20_480;
/// The served load's chunk on the RTX 5090 (#990's runs: `chunk=2048`).
const DEFAULT_PREFILL_CHUNK: u32 = 2048;
const DIGITS: usize = 3;
const DEFAULT_INSTRUCTION: &str = "click the blue button";

#[derive(Deserialize)]
struct Manifest {
    side: u32,
    #[serde(default)]
    seed: Option<u64>,
    scenes: Vec<Scene>,
}

#[derive(Deserialize)]
struct Scene {
    id: String,
    image: String,
    blue_box: [i64; 4],
    blue_centre: [i64; 2],
    #[serde(default)]
    instruction: Option<String>,
    #[serde(default)]
    kind: Option<String>,
}

fn vision() -> Vision {
    Vision::new(MAX_CONTEXT).expect("an envelope").with_residency(VisionResidency::Host)
}

/// The vision processor of the load's envelope, as the leaf bounds it.
fn processor(frontend: &FrontendSet) -> VisionProcessor {
    let mut options = frontend.vision_processor().expect("the vision processor").options().clone();
    options.max_vision_tokens = u64::from(vision().envelope_tokens(MAX_CONTEXT));
    options.max_raw_patches = options.max_vision_tokens * 4;
    VisionProcessor::new(frontend.tokenizer(), options).expect("the bounded processor")
}

/// The one id `text` tokenizes to.
fn single_id(frontend: &FrontendSet, text: &str) -> u32 {
    let ids = frontend.tokenizer().encode(text).unwrap_or_else(|e| panic!("tokenize {text}: {e}"));
    assert_eq!(ids.len(), 1, "{text} is one token: {ids:?}");
    ids[0]
}

fn messages(system: &str, instruction: &str) -> [ChatMessage; 2] {
    [
        ChatMessage {
            role: Role::System,
            content: MessageContent::Text(system.to_owned()),
            tool_calls: Vec::new(),
            reasoning_content: None,
        },
        ChatMessage {
            role: Role::User,
            content: MessageContent::Parts(vec![
                ContentPart::Image { url: None },
                // The endpoint's own serializer, so the bytes are the endpoint's.
                ContentPart::Text(format!(
                    "{{\"instruction\":{}}}",
                    OrderedValue::String(instruction.to_owned()).to_text()
                )),
            ]),
            tool_calls: Vec::new(),
            reasoning_content: None,
        },
    ]
}

/// The most likely of `slots` in `logits`, and its probability among them.
fn constrained_pick(logits: &[f32], slots: &[u32]) -> (usize, f64) {
    let restricted: Vec<f64> = slots.iter().map(|&slot| f64::from(logits[slot as usize])).collect();
    let top = restricted.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let total: f64 = restricted.iter().map(|v| (v - top).exp()).sum();
    let index = restricted.iter().position(|&v| v == top).expect("a slot");
    (index, 1.0 / total)
}

/// The chain's digits of one coordinate from `logits`, each the most likely
/// of the ten, prefilled after the one before: the value, its first digit's
/// probability among the ten, and the logits after its last digit.
fn chain_digits(
    engine: &FlashNextEngine,
    seq: &mut ignis_core::seq::Seq<'_>,
    context: &mut ignis_core::ngram::NgramContext,
    mut logits: Vec<f32>,
    digit_slots: &[u32],
    what: &str,
) -> (i64, f64, Vec<f32>) {
    let (mut value, mut first_p) = (0i64, 0.0);
    for place in 0..DIGITS {
        let (digit, p) = constrained_pick(&logits, digit_slots);
        if place == 0 {
            first_p = p;
        }
        value = value * 10 + digit as i64;
        logits = engine
            .span_at(seq, context, &[digit_slots[digit]], DeferredRows::default())
            .unwrap_or_else(|e| panic!("{what}: digit {place}: {e}"));
    }
    (value, first_p, logits)
}

fn f16_le(scores: &[f32], what: &str) -> Vec<u8> {
    assert!(scores.iter().all(|s| !s.is_nan()), "{what}: a layer never scored");
    scores.iter().flat_map(|&s| f32_to_f16(s).to_le_bytes()).collect()
}

#[test]
#[ignore = "GPU, the real Qwen4-35B-A3B artifact, --features attn-tap"]
fn qwen4_attention_over_an_image_is_dumped_for_calibration() {
    let (kv_name, kv_format) = match std::env::var("IGNIS_POINT_KV").as_deref() {
        Err(_) | Ok("hq") => ("hq", KvFormat::HqE8_2b),
        Ok("bf16") => ("bf16", KvFormat::Bf16),
        Ok(other) => panic!("IGNIS_POINT_KV must be hq or bf16, not {other:?}"),
    };
    let chunk: u32 = std::env::var("IGNIS_POINT_CHUNK")
        .map(|v| v.parse().unwrap_or_else(|e| panic!("IGNIS_POINT_CHUNK={v}: {e}")))
        .unwrap_or(DEFAULT_PREFILL_CHUNK);
    let (dir, set_name) = match std::env::var("IGNIS_POINT_SCENES") {
        Ok(dir) => {
            let dir = PathBuf::from(dir);
            let name = dir.file_name().and_then(|n| n.to_str()).unwrap_or("scenes").to_owned();
            (dir, name)
        }
        Err(_) => (PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pointing/1024"), "fixture1024".to_owned()),
    };
    let manifest: Manifest = serde_json::from_str(
        &std::fs::read_to_string(dir.join("manifest.json"))
            .unwrap_or_else(|e| panic!("read {}: {e}", dir.join("manifest.json").display())),
    )
    .unwrap_or_else(|e| panic!("parse the manifest: {e}"));
    let limit = std::env::var("IGNIS_POINT_LIMIT")
        .ok()
        .map(|v| v.parse::<usize>().unwrap_or_else(|e| panic!("IGNIS_POINT_LIMIT: {e}")));
    let scenes: Vec<&Scene> = manifest.scenes.iter().take(limit.unwrap_or(usize::MAX)).collect();

    let path = qwen4_test_artifact();
    if !path.exists() && gpu_profile::skip_or_fail(&format!("no Qwen4-35B-A3B artifact at {}", path.display())) {
        return;
    }
    let reader = Reader::open(&path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    let frontend = FrontendSet::from_reader(&reader).unwrap_or_else(|e| panic!("frontend: {e}"));
    let geometry = ignis_artifact::flash_next::FlashNextGeometry::of(&reader).expect("the geometry");
    let layers: Vec<usize> = (0..geometry.layers).filter(|&l| geometry.is_attention_layer(l)).collect();
    assert_eq!(layers.len(), QWEN4_ATTENTION_LAYERS, "Qwen4-35B-A3B's attention layers");
    drop(reader);
    let processor = processor(&frontend);
    let encode = |text: &str| frontend.tokenizer().encode(text).unwrap_or_else(|e| panic!("encode {text:?}: {e}"));
    let digit_slots: Vec<u32> = (0..10).map(|digit| single_id(&frontend, &digit.to_string())).collect();
    let image_pad = single_id(&frontend, "<|image_pad|>");
    let x_prefix = encode("{\"x\":");
    let y_literal = encode(",\"y\":");
    let system = point_system(DIGITS as u32);
    let render_options = || ChatRenderOptions { enable_thinking: false, ..Default::default() };

    let experts = if qwen4_test_experts_nvfp4() { ClassSet::Nvfp4 } else { ClassSet::Trellis };
    let (prefill_dense_activations, prefill_hc_activations) =
        EngineShape::default().prompt_activations(ModelFamily::Qwen4_35bA3b, experts);
    let options = qwen4_test_options(EngineOptions {
        prefill_chunk_tokens: chunk,
        max_context_tokens: MAX_CONTEXT,
        kv_format,
        decode_lanes: 1,
        capture_graphs: false,
        vision: Some(vision()),
        prefill_dense_activations,
        prefill_hc_activations,
        ..EngineOptions::default()
    });
    let engine = match FlashNextEngine::load_artifact(&path, options) {
        Ok(engine) => engine,
        Err(e) => {
            if gpu_profile::skip_or_fail(&format!("load Qwen4-35B-A3B with vision: {e}")) {
                return;
            }
            unreachable!("skip_or_fail panics under the profile");
        }
    };
    eprintln!("qwen4 attention head point: set {set_name} ({} scenes), KV {kv_name}, chunk {chunk}", scenes.len());

    let (mut dumps, mut rows) = ([Vec::<u8>::new(), Vec::new()], Vec::new());
    let mut grid: Option<(usize, usize)> = None;
    let mut first_render: Option<String> = None;
    for scene in &scenes {
        let bytes = std::fs::read(dir.join(&scene.image)).unwrap_or_else(|e| panic!("{}: read image: {e}", scene.id));
        let instruction = scene.instruction.as_deref().unwrap_or(DEFAULT_INSTRUCTION);
        let messages = messages(&system, instruction);
        // Qwen4-35B-A3B's own encoder, thinking off, then the image's
        // placeholder expanded among its ids, as the server's template
        // provider prepares a request's prompt.
        let encoded = qwen4_chat::encode(frontend.tokenizer(), &messages, &[], &render_options())
            .unwrap_or_else(|e| panic!("{}: encode: {e}", scene.id));
        assert!(encoded.text.contains("Reasoning effort is set to off."), "{}: thinking is not off", scene.id);
        first_render.get_or_insert(encoded.text);
        let media = processor.prepare_media(0, &bytes).unwrap_or_else(|e| panic!("{}: prepare the image: {e}", scene.id));
        let prepared = processor
            .place_media(&encoded.tokens, vec![media], &[])
            .unwrap_or_else(|e| panic!("{}: place the image: {e}", scene.id));
        let (token_ids, mut prompt) = Multimodal::from_prepared(prepared);

        // ── the image's span, from two sources ───────────────────────────
        assert_eq!(prompt.media.len(), 1, "{}: one image", scene.id);
        let item = prompt.media[0].clone();
        let (begin, count) = (item.token_span.begin as usize, item.token_span.count as usize);
        assert_eq!(item.grid.t, 1, "{}: a still image has one temporal patch", scene.id);
        let (gh, gw) = (item.grid.h as usize / 2, item.grid.w as usize / 2);
        assert_eq!(count, gh * gw, "{}: span {count} != merged grid {gh}x{gw}", scene.id);
        assert!(
            token_ids[begin..begin + count].iter().all(|&t| t == image_pad),
            "{}: the media span holds a token that is not <|image_pad|>",
            scene.id
        );
        match grid {
            None => grid = Some((gh, gw)),
            Some(g) => assert_eq!(g, (gh, gw), "{}: every scene of a dump shares one grid", scene.id),
        }

        // ── the forced prefix, then one armed prefill ────────────────────
        assert!(prompt.append_text(x_prefix.len()), "{}: the prompt cannot take the forced prefix", scene.id);
        let mut tokens = token_ids.clone();
        tokens.extend_from_slice(&x_prefix);
        assert!(tokens.len() + 2 * DIGITS + 16 < MAX_CONTEXT as usize, "{}: {} tokens do not fit", scene.id, tokens.len());
        let embedding = engine.encode_media(&item).unwrap_or_else(|e| panic!("{}: encode: {e}", scene.id));
        let scatter: Vec<i32> = (begin as i32..(begin + count) as i32).collect();
        let prefill = MultimodalPrefill {
            positions: &prompt.positions,
            rope_delta: prompt.rope_delta,
            media: Some(SpanMediaColumns { embedding: &embedding, first_column: 0, scatter_indices: &scatter }),
            previous: None,
        };
        let query = tokens.len() as u64 - 1;
        let tap = ScoreTap::qwen4(query, begin as u64..(begin + count) as u64);
        let (standing, scores) =
            engine.tapped_prompt(&tokens, Some(prefill), &tap).unwrap_or_else(|e| panic!("{}: the armed prefill: {e}", scene.id));
        assert!(scores.seen.iter().all(|&s| s), "{}: a layer never scored the query", scene.id);
        assert!(scores.every.iter().all(|s| s.is_finite()), "{}: an image key unscored", scene.id);
        dumps[0].extend(f16_le(&scores.read, &scene.id));
        dumps[1].extend(f16_le(&scores.every, &scene.id));

        // ── the chain, continued from the same prefill ───────────────────
        let (mut seq, mut context) = (standing.seq, standing.context);
        let (x, x_p, logits) = chain_digits(&engine, &mut seq, &mut context, standing.logits, &digit_slots, &scene.id);
        let mut logits = logits;
        for &token in &y_literal {
            logits = engine
                .span_at(&mut seq, &mut context, &[token], DeferredRows::default())
                .unwrap_or_else(|e| panic!("{}: force ,\"y\": {e}", scene.id));
        }
        let (y, y_p, _) = chain_digits(&engine, &mut seq, &mut context, logits, &digit_slots, &scene.id);
        drop(seq);
        eprintln!(
            "  {} {:>7}: {} prompt tokens, chain ({x},{y}) p1 {x_p:.3}/{y_p:.3}, read {:?}",
            scene.id,
            scene.kind.as_deref().unwrap_or("-"),
            tokens.len(),
            scores.read_keys
        );
        rows.push(serde_json::json!({
            "id": scene.id,
            "kind": scene.kind,
            "instruction": instruction,
            "box": scene.blue_box,
            "centre": scene.blue_centre,
            "prompt_tokens": tokens.len(),
            "image": [begin, count],
            "read_keys": scores.read_keys,
            "chain": [x, y],
            "first_digit_p": [x_p, y_p],
        }));
    }

    // ── the dump, one per reading ────────────────────────────────────────
    let out_dir = std::env::var("IGNIS_POINT_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir().join("ignis-qwen4-attention-head-point"));
    std::fs::create_dir_all(&out_dir).unwrap_or_else(|e| panic!("create {}: {e}", out_dir.display()));
    let stem = match chunk {
        DEFAULT_PREFILL_CHUNK => format!("{set_name}-qwen4-served-{kv_name}"),
        _ => format!("{set_name}-qwen4-served-{kv_name}-chunk{chunk}"),
    };
    let (gh, gw) = grid.expect("at least one scene");
    for (reading, dump) in ["read", "every"].iter().zip(&dumps) {
        let stem = match *reading {
            "read" => stem.clone(),
            _ => format!("{stem}-every"),
        };
        let meta = serde_json::json!({
            "set": set_name,
            "model": "qwen4-35b-a3b",
            "artifact": path.file_name().and_then(|n| n.to_str()),
            "render": "served",
            "kv": kv_name,
            "kv_format": kv_format.as_str(),
            "prefill_chunk": chunk,
            "seed": manifest.seed,
            "side": manifest.side,
            "grid": [gh, gw],
            "n_image": gh * gw,
            "layers": layers,
            "q_heads": QWEN4_Q_HEADS,
            "dtype": "f16-le",
            "shape": [rows.len(), QWEN4_ATTENTION_LAYERS, QWEN4_Q_HEADS, gh * gw],
            "reading": reading,
            "scores": match *reading {
                "read" => "q . k / 16 over the image positions, before softmax, on the keys the attention read \
                           (-inf on the keys its indexer did not list, past 2,051)",
                _ => "q . k / 16 over every image position, before softmax",
            },
            "keys": match kv_format {
                KvFormat::Bf16 => "the BF16 keys attention reads",
                _ => "the rows the hq prompt route decoded for the query row, as the attention read them",
            },
            "verify_failures": Vec::<String>::new(),
            "first_render": first_render,
            "rows": rows,
        });
        std::fs::write(out_dir.join(format!("{stem}.bin")), dump).unwrap_or_else(|e| panic!("write the dump: {e}"));
        std::fs::write(out_dir.join(format!("{stem}.json")), serde_json::to_string_pretty(&meta).expect("serialize"))
            .unwrap_or_else(|e| panic!("write the dump's metadata: {e}"));
    }
    eprintln!("qwen4 attention head point: {set_name}: dump {}", out_dir.join(&stem).display());
}
