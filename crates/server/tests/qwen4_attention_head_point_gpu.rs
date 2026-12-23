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
//! **The study's knobs** (GitHub #993, do the heads point):
//! `IGNIS_POINT_KINDS=point,box` dumps each scene's `box` question too, under
//! `box_system(3)` and its forced `{"x0":`, its chain four coordinates
//! (`x0`, `y0`, `x1`, `y1`), in `<stem>-box.json`; the image is encoded once
//! for both. `IGNIS_POINT_REASONING=<effort>` (`low`, `high` or `xhigh`, the
//! efforts Qwen4-35B-A3B takes) renders the question with thinking on, lets
//! the model write its reasoning greedily from an untapped prefill, closes it
//! -- by the model's own `</think>`, or at `IGNIS_POINT_REASONING_BUDGET`
//! tokens (default 512) by the close the server forces at a thinking budget
//! -- and taps the prompt that ends after that close and the forced opening,
//! prefilled whole: the heads and the chain read after a reasoning (stem
//! `-reasoned-<effort>`, each row the reasoning's text and length).
//! `IGNIS_POINT_SKIP=<n>` starts at the set's scene `n` (stem `-from<n>`),
//! so that a set is dumped in parts that each hold the card a short while.
//! The dumps are written scene by scene, their `.json` rewritten after each,
//! so a part cut short keeps the scenes it finished.
//!
//! **The sizes study's knobs** (GitHub #1018, from what image size the heads
//! beat the chain): `IGNIS_POINT_READINGS=read` writes the `read` dump alone
//! (`every`, or both, the default), the one reading a served readout makes;
//! `IGNIS_POINT_ARTIFACT=<path>` dumps that file instead of
//! `qwen4_test_artifact()` (an uncensored file read with its standard file's
//! calibration), `IGNIS_TEST_QWEN4_EXPERTS` still naming its experts' class.
//! Every `.json` names the file's content hash, the key a calibration is
//! recorded under.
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

use std::io::Write;
use std::path::PathBuf;

use ignis_artifact::vision::VisionProcessor;
use ignis_artifact::{
    qwen4_chat, ChatFormat, ChatMessage, ChatRenderOptions, ContentPart, FrontendSet, MessageContent, Reader,
    ReasoningEffort, Role,
};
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
use ignis_server::numbers::{box_system, point_system, Layout, BOX_LAYOUT, POINT_LAYOUT};
use ignis_server::runtime::EngineShape;
use serde::Deserialize;

use locate_tap::f32_to_f16;

/// A 1,024 px scene's prompt is about 1.2K tokens; a 4,096 px one 16.5K.
const MAX_CONTEXT: u32 = 20_480;
/// The served load's chunk on the RTX 5090 (#990's runs: `chunk=2048`).
const DEFAULT_PREFILL_CHUNK: u32 = 2048;
/// The served load's context on the RTX 5090 (the `rtx5090` profile's), which
/// sizes the prefill scratch a 4,096 px scene's image encodes in (GitHub
/// #993); a sequence takes its pages whole, one such context.
const ENGINE_CONTEXT: u32 = 1 << 20;
const DIGITS: usize = 3;
const DEFAULT_INSTRUCTION: &str = "click the blue button";
/// The most tokens a reasoning may take before it is closed, unless
/// `IGNIS_POINT_REASONING_BUDGET` says otherwise: a short reasoning, about
/// five times what Qwen4-35B-A3B reasoned a decision in (#991).
const DEFAULT_REASONING_BUDGET: usize = 512;

/// What a dump's prompt asks (GitHub #993): a `point`, or a `box` under its
/// own system text and forced opening, its chain four coordinates.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Ask {
    Point,
    Box,
}

impl Ask {
    fn parse(name: &str) -> Self {
        match name {
            "point" => Self::Point,
            "box" => Self::Box,
            other => panic!("IGNIS_POINT_KINDS takes point and box, not {other:?}"),
        }
    }

    fn system(self) -> String {
        match self {
            Self::Point => point_system(DIGITS as u32),
            Self::Box => box_system(DIGITS as u32),
        }
    }

    /// The endpoint's own layout: the first axis's literal is the forced
    /// opening, every other one is forced between the coordinates.
    fn layout(self) -> Layout {
        match self {
            Self::Point => POINT_LAYOUT,
            Self::Box => BOX_LAYOUT,
        }
    }

    fn suffix(self) -> &'static str {
        match self {
            Self::Point => "",
            Self::Box => "-box",
        }
    }
}

/// A reasoning written before the answer is read: the effort the question
/// is rendered at, and the most tokens it may take before it is closed.
struct Reasoning {
    effort: ReasoningEffort,
    budget: usize,
}

/// The two readings a dump may hold: the keys the attention read, and every
/// key.
const READINGS: [&str; 2] = ["read", "every"];

/// One kind's dumps, one per reading written (`read`, `every`), scene by
/// scene.
struct Dump {
    stem: String,
    bins: Vec<(&'static str, std::fs::File)>,
    rows: Vec<serde_json::Value>,
    first_render: Option<String>,
}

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

/// The chain of every axis of `layout` from `logits` (the forced opening's
/// last position): each coordinate's digits as [`chain_digits`] reads
/// them, the literal between two coordinates forced a token at a time. The
/// values, and each one's first digit's probability among the ten.
fn chain_axes(
    engine: &FlashNextEngine,
    seq: &mut ignis_core::seq::Seq<'_>,
    context: &mut ignis_core::ngram::NgramContext,
    mut logits: Vec<f32>,
    digit_slots: &[u32],
    literals: &[Vec<u32>],
    what: &str,
) -> (Vec<i64>, Vec<f64>) {
    let (mut values, mut first_p) = (Vec::new(), Vec::new());
    for (axis, literal) in literals.iter().enumerate() {
        if axis > 0 {
            for &token in literal {
                logits = engine
                    .span_at(seq, context, &[token], DeferredRows::default())
                    .unwrap_or_else(|e| panic!("{what}: force axis {axis}'s literal: {e}"));
            }
        }
        let (value, p, next) = chain_digits(engine, seq, context, logits, digit_slots, what);
        values.push(value);
        first_p.push(p);
        logits = next;
    }
    (values, first_p)
}

/// The model's reasoning after `tokens`, a prompt rendered with thinking on
/// (it ends in `<think>`), prefilled without the tap's scores and drawn
/// greedily a token at a time, then closed: by the model's own `</think>`
/// (`think_end`), or once it has written `budget` tokens by `close`, the
/// server's forced close at a thinking budget, which ends in `</think>`.
/// The tokens to append (the reasoning and its close), how many the model
/// wrote, and whether the budget closed it.
fn reason(
    engine: &FlashNextEngine,
    tokens: &[u32],
    prefill: MultimodalPrefill<'_>,
    think_end: u32,
    close: &[u32],
    budget: usize,
    what: &str,
) -> (Vec<u32>, usize, bool) {
    // `tapped_prompt` is the one prefill of a multimodal prompt that hands
    // back only its last position's logits; the tap scores one key there.
    let last = tokens.len() as u64 - 1;
    let (standing, _) = engine
        .tapped_prompt(tokens, Some(prefill), &ScoreTap::qwen4(last, last..last + 1))
        .unwrap_or_else(|e| panic!("{what}: the reasoning's prefill: {e}"));
    let (mut seq, mut context, mut logits) = (standing.seq, standing.context, standing.logits);
    let mut written = Vec::new();
    loop {
        let next = logits
            .iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |best, (id, &v)| if v > best.1 { (id, v) } else { best })
            .0 as u32;
        if next == think_end {
            let count = written.len();
            written.push(think_end);
            return (written, count, false);
        }
        if written.len() == budget {
            written.extend_from_slice(close);
            return (written, budget, true);
        }
        written.push(next);
        logits = engine
            .span_at(&mut seq, &mut context, &[next], DeferredRows::default())
            .unwrap_or_else(|e| panic!("{what}: reasoning token {}: {e}", written.len()));
    }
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
    let skip = std::env::var("IGNIS_POINT_SKIP")
        .map(|v| v.parse::<usize>().unwrap_or_else(|e| panic!("IGNIS_POINT_SKIP={v}: {e}")))
        .unwrap_or(0);
    let scenes: Vec<&Scene> = manifest.scenes.iter().skip(skip).take(limit.unwrap_or(usize::MAX)).collect();
    assert!(!scenes.is_empty(), "no scene of {} from {skip} on", dir.display());
    let asks: Vec<Ask> = std::env::var("IGNIS_POINT_KINDS")
        .map(|v| v.split(',').map(Ask::parse).collect())
        .unwrap_or_else(|_| vec![Ask::Point]);
    let reasoning = std::env::var("IGNIS_POINT_REASONING").ok().map(|name| Reasoning {
        effort: ReasoningEffort::parse(&name).unwrap_or_else(|| panic!("IGNIS_POINT_REASONING={name}: no such effort")),
        budget: std::env::var("IGNIS_POINT_REASONING_BUDGET")
            .map(|v| v.parse().unwrap_or_else(|e| panic!("IGNIS_POINT_REASONING_BUDGET={v}: {e}")))
            .unwrap_or(DEFAULT_REASONING_BUDGET),
    });
    let readings: Vec<&'static str> = match std::env::var("IGNIS_POINT_READINGS") {
        Err(_) => READINGS.to_vec(),
        Ok(v) => v
            .split(',')
            .map(|name| {
                *READINGS
                    .iter()
                    .find(|&&reading| reading == name)
                    .unwrap_or_else(|| panic!("IGNIS_POINT_READINGS takes read and every, not {name:?}"))
            })
            .collect(),
    };

    let path = std::env::var_os("IGNIS_POINT_ARTIFACT").map_or_else(qwen4_test_artifact, PathBuf::from);
    if !path.exists() && gpu_profile::skip_or_fail(&format!("no Qwen4-35B-A3B artifact at {}", path.display())) {
        return;
    }
    let reader = Reader::open(&path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    let content_hash: String = reader.content_hash().iter().map(|byte| format!("{byte:02x}")).collect();
    let frontend = FrontendSet::from_reader(&reader).unwrap_or_else(|e| panic!("frontend: {e}"));
    let geometry = ignis_artifact::flash_next::FlashNextGeometry::of(&reader).expect("the geometry");
    let layers: Vec<usize> = (0..geometry.layers).filter(|&l| geometry.is_attention_layer(l)).collect();
    assert_eq!(layers.len(), QWEN4_ATTENTION_LAYERS, "Qwen4-35B-A3B's attention layers");
    // The VRAM plan's staging ring of two whole layers, which the served load
    // keeps for an image item (`runtime::flash_next_load`, GitHub #858): a
    // 4,096 px scene's item encodes in the prefill scratch and that ring.
    let plan = ignis_artifact::flash_next::bind_as(&reader, ModelFamily::Qwen4_35bA3b.model_id(), &geometry)
        .unwrap_or_else(|e| panic!("bind the artifact: {e:?}"));
    let catalog = ignis_core::residency::load::catalog(&plan.experts).unwrap_or_else(|e| panic!("the experts: {e}"));
    let ring = ignis_core::residency::prefill_staging_ring_bytes(&catalog);
    drop((plan, reader));
    let processor = processor(&frontend);
    let encode = |text: &str| frontend.tokenizer().encode(text).unwrap_or_else(|e| panic!("encode {text:?}: {e}"));
    let digit_slots: Vec<u32> = (0..10).map(|digit| single_id(&frontend, &digit.to_string())).collect();
    let image_pad = single_id(&frontend, "<|image_pad|>");
    let think_end = match frontend.chat_format() {
        ChatFormat::Qwen4 { think_end, .. } => think_end,
        ChatFormat::Template => panic!("Qwen4-35B-A3B's frontend writes its own chat format"),
    };
    // The close the server forces on a reasoning at its thinking budget.
    let close = encode(ignis_server::thinking::close_text(frontend.chat_format()));
    assert_eq!(close.last(), Some(&think_end), "the forced close ends in </think>");
    let render_options = || match &reasoning {
        None => ChatRenderOptions { enable_thinking: false, ..Default::default() },
        Some(reasoning) => {
            ChatRenderOptions { enable_thinking: true, reasoning_effort: Some(reasoning.effort), ..Default::default() }
        }
    };
    let effort_line = format!("Reasoning effort is set to {}.", reasoning.as_ref().map_or("off", |r| r.effort.as_str()));

    let experts = if qwen4_test_experts_nvfp4() { ClassSet::Nvfp4 } else { ClassSet::Trellis };
    let (prefill_dense_activations, prefill_hc_activations) =
        EngineShape::default().prompt_activations(ModelFamily::Qwen4_35bA3b, experts);
    let options = qwen4_test_options(EngineOptions {
        prefill_chunk_tokens: chunk,
        max_context_tokens: ENGINE_CONTEXT,
        kv_format,
        decode_lanes: 1,
        capture_graphs: false,
        // The encoder sized for one item of the processor's bound, as the
        // server's load is (`load::load_shape`): a 4,096 px scene's 16,384
        // merged tokens, which the envelope alone does not reserve for.
        vision: Some(vision().with_item_max_tokens(
            u32::try_from(processor.options().max_item_tokens()).expect("an item bound is at most the envelope"),
        )),
        prefill_dense_activations,
        prefill_hc_activations,
        ..EngineOptions::default()
    });
    // A cache that leaves the ring its bytes, so that the load stages as the
    // served one does (a cache of every expert stages nothing and has no ring);
    // where an expert is read from changes no bit.
    let options = EngineOptions {
        expert_cache_bytes: options.expert_cache_bytes.min(catalog.total_bytes().saturating_sub(ring)),
        planned_staging_ring_bytes: ring,
        ..options
    };
    let engine = match FlashNextEngine::load_artifact(&path, options) {
        Ok(engine) => engine,
        Err(e) => {
            if gpu_profile::skip_or_fail(&format!("load Qwen4-35B-A3B with vision: {e}")) {
                return;
            }
            unreachable!("skip_or_fail panics under the profile");
        }
    };
    eprintln!(
        "qwen4 attention head point: set {set_name} (scenes {skip}..{}), KV {kv_name}, chunk {chunk}, {}, {} ({content_hash}), readings {readings:?}",
        skip + scenes.len(),
        effort_line,
        path.display()
    );

    // ── the dumps, one per kind and reading, written scene by scene ──────
    let out_dir = std::env::var("IGNIS_POINT_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir().join("ignis-qwen4-attention-head-point"));
    std::fs::create_dir_all(&out_dir).unwrap_or_else(|e| panic!("create {}: {e}", out_dir.display()));
    let stem = match chunk {
        DEFAULT_PREFILL_CHUNK => format!("{set_name}-qwen4-served-{kv_name}"),
        _ => format!("{set_name}-qwen4-served-{kv_name}-chunk{chunk}"),
    };
    let reasoned = reasoning.as_ref().map_or(String::new(), |r| format!("-reasoned-{}", r.effort.as_str()));
    let part = if skip > 0 { format!("-from{skip}") } else { String::new() };
    let mut dumps: Vec<(Ask, Dump)> = asks
        .iter()
        .map(|&ask| {
            let stem = format!("{stem}{reasoned}{}{part}", ask.suffix());
            let bins = readings
                .iter()
                .map(|&reading| {
                    let suffix = if reading == "read" { "" } else { "-every" };
                    let bin = out_dir.join(format!("{stem}{suffix}.bin"));
                    (reading, std::fs::File::create(&bin).unwrap_or_else(|e| panic!("create {}: {e}", bin.display())))
                })
                .collect();
            (ask, Dump { stem, bins, rows: Vec::new(), first_render: None })
        })
        .collect();
    let mut grid: Option<(usize, usize)> = None;
    for scene in &scenes {
        let bytes = std::fs::read(dir.join(&scene.image)).unwrap_or_else(|e| panic!("{}: read image: {e}", scene.id));
        let instruction = scene.instruction.as_deref().unwrap_or(DEFAULT_INSTRUCTION);
        let media = processor.prepare_media(0, &bytes).unwrap_or_else(|e| panic!("{}: prepare the image: {e}", scene.id));
        // The image is encoded once, for every kind's prompts.
        let mut embedding = None;
        for (ask, dump) in dumps.iter_mut() {
            let began = std::time::Instant::now();
            let what = format!("{}{}", scene.id, ask.suffix());
            let messages = messages(&ask.system(), instruction);
            // Qwen4-35B-A3B's own encoder, thinking off (or on, at the
            // reasoning's effort), then the image's placeholder expanded
            // among its ids, as the server's template provider prepares a
            // request's prompt.
            let encoded = qwen4_chat::encode(frontend.tokenizer(), &messages, &[], &render_options())
                .unwrap_or_else(|e| panic!("{what}: encode: {e}"));
            assert!(encoded.text.contains(&effort_line), "{what}: the prompt does not say {effort_line:?}");
            let prepared = processor
                .place_media(&encoded.tokens, vec![media.clone()], &[])
                .unwrap_or_else(|e| panic!("{what}: place the image: {e}"));
            dump.first_render.get_or_insert(encoded.text);
            let (token_ids, mut prompt) = Multimodal::from_prepared(prepared);

            // ── the image's span, from two sources ───────────────────────
            assert_eq!(prompt.media.len(), 1, "{what}: one image");
            let item = prompt.media[0].clone();
            let (begin, count) = (item.token_span.begin as usize, item.token_span.count as usize);
            assert_eq!(item.grid.t, 1, "{what}: a still image has one temporal patch");
            let (gh, gw) = (item.grid.h as usize / 2, item.grid.w as usize / 2);
            assert_eq!(count, gh * gw, "{what}: span {count} != merged grid {gh}x{gw}");
            assert!(
                token_ids[begin..begin + count].iter().all(|&t| t == image_pad),
                "{what}: the media span holds a token that is not <|image_pad|>"
            );
            match grid {
                None => grid = Some((gh, gw)),
                Some(g) => assert_eq!(g, (gh, gw), "{what}: every scene of a dump shares one grid"),
            }
            let embedding = &*embedding
                .get_or_insert_with(|| engine.encode_media(&item).unwrap_or_else(|e| panic!("{what}: encode: {e}")));
            let scatter: Vec<i32> = (begin as i32..(begin + count) as i32).collect();
            let columns = || SpanMediaColumns { embedding, first_column: 0, scatter_indices: &scatter };

            // ── the reasoning, when asked, closed before the answer ──────
            let mut tokens = token_ids.clone();
            let mut wrote = None;
            if let Some(reasoning) = &reasoning {
                assert_eq!(encoded.tokens.last(), Some(&single_id(&frontend, "<think>")), "{what}: thinking is not open");
                let prefill = MultimodalPrefill {
                    positions: &prompt.positions,
                    rope_delta: prompt.rope_delta,
                    media: Some(columns()),
                    previous: None,
                };
                let (appended, written, at_budget) =
                    reason(&engine, &tokens, prefill, think_end, &close, reasoning.budget, &what);
                let text = frontend
                    .tokenizer()
                    .decode(&appended[..written])
                    .unwrap_or_else(|e| panic!("{what}: decode the reasoning: {e}"));
                assert_eq!(appended.last(), Some(&think_end), "{what}: the reasoning is not closed");
                assert!(prompt.append_text(appended.len()), "{what}: the prompt cannot take the reasoning");
                tokens.extend_from_slice(&appended);
                wrote = Some(serde_json::json!({ "tokens": written, "at_budget": at_budget, "text": text }));
            }

            // ── the forced opening, then one armed prefill ───────────────
            let literals: Vec<Vec<u32>> = ask.layout().axes.iter().map(|(_, literal)| encode(literal)).collect();
            assert!(prompt.append_text(literals[0].len()), "{what}: the prompt cannot take the forced opening");
            tokens.extend_from_slice(&literals[0]);
            assert!(tokens.len() + 4 * (DIGITS + 4) + 16 < MAX_CONTEXT as usize, "{what}: {} tokens do not fit", tokens.len());
            let prefill = MultimodalPrefill {
                positions: &prompt.positions,
                rope_delta: prompt.rope_delta,
                media: Some(columns()),
                previous: None,
            };
            let query = tokens.len() as u64 - 1;
            let tap = ScoreTap::qwen4(query, begin as u64..(begin + count) as u64);
            let (standing, scores) =
                engine.tapped_prompt(&tokens, Some(prefill), &tap).unwrap_or_else(|e| panic!("{what}: the armed prefill: {e}"));
            assert!(scores.seen.iter().all(|&s| s), "{what}: a layer never scored the query");
            assert!(scores.every.iter().all(|s| s.is_finite()), "{what}: an image key unscored");
            for (reading, bin) in dump.bins.iter_mut() {
                let scored = if *reading == "read" { &scores.read } else { &scores.every };
                bin.write_all(&f16_le(scored, &what)).unwrap_or_else(|e| panic!("{what}: write the dump: {e}"));
            }

            // ── the chain, continued from the same prefill ───────────────
            let (mut seq, mut context) = (standing.seq, standing.context);
            let (chain, first_p) =
                chain_axes(&engine, &mut seq, &mut context, standing.logits, &digit_slots, &literals, &what);
            drop(seq);
            let seconds = began.elapsed().as_secs_f64();
            eprintln!(
                "  {what} {:>9}: {} prompt tokens{}, chain {chain:?} p1 {first_p:.3?}, read {:?}, {seconds:.1} s",
                scene.kind.as_deref().unwrap_or("-"),
                tokens.len(),
                wrote.as_ref().map_or(String::new(), |w| format!(" ({} reasoned)", w["tokens"])),
                scores.read_keys
            );
            dump.rows.push(serde_json::json!({
                "id": scene.id,
                "kind": scene.kind,
                "instruction": instruction,
                "box": scene.blue_box,
                "centre": scene.blue_centre,
                "prompt_tokens": tokens.len(),
                "image": [begin, count],
                "read_keys": scores.read_keys,
                "chain": chain,
                "first_digit_p": first_p,
                "reasoning": wrote,
                "seconds": seconds,
            }));

            // ── the dumps' metadata, rewritten after every scene ─────────
            for &reading in &readings {
                let stem = match reading {
                    "read" => dump.stem.clone(),
                    _ => format!("{}-every", dump.stem),
                };
                let meta = serde_json::json!({
                    "set": set_name,
                    "model": "qwen4-35b-a3b",
                    "artifact": path.file_name().and_then(|n| n.to_str()),
                    "content_hash": content_hash,
                    "render": "served",
                    "ask": match ask { Ask::Point => "point", Ask::Box => "box" },
                    "reasoning": reasoning.as_ref().map(|r| serde_json::json!({ "effort": r.effort.as_str(), "budget": r.budget })),
                    "first_scene": skip,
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
                    "shape": [dump.rows.len(), QWEN4_ATTENTION_LAYERS, QWEN4_Q_HEADS, gh * gw],
                    "reading": reading,
                    "scores": match reading {
                        "read" => "q . k / 16 over the image positions, before softmax, on the keys the attention read \
                                   (-inf on the keys its indexer did not list, past 2,051)",
                        _ => "q . k / 16 over every image position, before softmax",
                    },
                    "keys": match kv_format {
                        KvFormat::Bf16 => "the BF16 keys attention reads",
                        _ => "the rows the hq prompt route decoded for the query row, as the attention read them",
                    },
                    "verify_failures": Vec::<String>::new(),
                    "first_render": dump.first_render,
                    "rows": dump.rows,
                });
                std::fs::write(out_dir.join(format!("{stem}.json")), serde_json::to_string_pretty(&meta).expect("serialize"))
                    .unwrap_or_else(|e| panic!("write the dump's metadata: {e}"));
            }
        }
    }
    for (_, dump) in &dumps {
        eprintln!("qwen4 attention head point: {set_name}: dump {}", out_dir.join(&dump.stem).display());
    }
}
