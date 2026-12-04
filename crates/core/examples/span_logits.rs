//! Dump the engine's BF16 logits for every position of a set of token
//! windows (the KLD against the BF16 checkpoint, 2026-09-24).
//!
//! ```text
//! cargo run --release -p ignis-core --features cuda --example span_logits -- \
//!     ARTIFACT KV_FORMAT WINDOWS_JSON OUT_DIR [PREFILL_CHUNK [TAIL]]
//! ```
//!
//! `WINDOWS_JSON` is a JSON array of token-id arrays. Each window is
//! prefilled on a fresh sequence through the serving route (1024-token
//! chunks unless `PREFILL_CHUNK` says otherwise -- the chunk width picks the
//! GEMM routes, so it moves the distribution; engine default policy) and its `[len][vocab]` little-endian BF16
//! logits land in `OUT_DIR/wNNN.bin`. Row `i` is the distribution of the
//! token after `window[i]`. With `TAIL`, only the last `TAIL` rows are read
//! (a long window's head is prefilled first, without logits, so a 32K window
//! costs 1 GB of host memory rather than 16); `TAIL` must be a multiple of
//! the chunk so the chunks are the ones a whole-window prefill cuts.
//! `IGNIS_MODEL_EXCEPTION_WEIGHTS=fp8`, the server's own variable for
//! `--model-exception-weights`, holds the BF16 exception tensors in FP8
//! (GitHub #341); unset, they are held as stored, the engine's default (the
//! server's `auto` is `fp8` on compute capability 12.0, ADR 0065), and a
//! KLD leg names them either way.
//! `IGNIS_MODEL_PREFILL_ATTENTION=fp16`, the server's own variable for
//! `--model-prefill-attention`, prefills on the FP16 band (GitHub #335): the
//! band a card below compute capability 12.0 runs, where the 8-bit band traps
//! (GitHub #456); unset, the 8-bit default.
//! `IGNIS_MODEL_PREFILL_LINEAR=int8`, the variable of `--model-prefill-linear`,
//! prefills the trellis body on the dense prefill (GitHub #509); unset, the
//! fused prefill, the default. An NVFP4 artifact refuses `int8` at load.
//! `IGNIS_MODEL_MAX_CONTEXT`, the variable of `--model-max-context`, is the
//! context the model and the window's pool are loaded at (GitHub #682: a
//! served shape's, 1,048,576 on the RTX 5090); unset, the longest window and
//! one page. `IGNIS_MODEL_ROPE_SCALING`, the variable of
//! `--model-rope-scaling`, is the rotary table: `auto`, the default, decides
//! it from that context as a served load does (no scaling up to 262,144,
//! YaRN at `context / 262,144` past it), or a table spelled out (`none`,
//! `yarn:3`).

use std::io::Write;
use std::path::{Path, PathBuf};

use ignis_artifact::{CudaDevice, ModelScope, VisionResidency, Reader, bind_model_scope_27b_with, materialize};
use ignis_core::{ExceptionWeights, KvFormat};
use ignis_core::compute::{ModelConfig, ModelFamily};
use ignis_core::model_load::load_qwen38_27b_with_decode_lanes;
use ignis_core::rope_scaling::RopeSetting;
use ignis_core::{PrefillAttention, PrefillLinear};
use ignis_core::seq::{SeqPool, SeqPoolBudget};
use ignis_core::step::{prefill_program, prefill_program_span_logits};

const SERVING_PREFILL_CHUNK: u32 = 1024;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if !(5..=7).contains(&args.len()) {
        eprintln!("usage: span_logits ARTIFACT KV_FORMAT WINDOWS_JSON OUT_DIR [PREFILL_CHUNK [TAIL]]");
        std::process::exit(2);
    }
    let prefill_chunk: u32 = args
        .get(5)
        .map_or(SERVING_PREFILL_CHUNK, |v| v.parse().unwrap_or_else(|e| panic!("prefill chunk: {e}")));
    let tail: Option<usize> = args.get(6).map(|v| v.parse().unwrap_or_else(|e| panic!("tail: {e}")));
    if let Some(tail) = tail {
        assert!(tail % prefill_chunk as usize == 0, "TAIL {tail} is not a multiple of the chunk {prefill_chunk}");
    }
    let kv_format = KvFormat::parse(&args[2]).unwrap_or_else(|e| panic!("kv format: {e}"));
    let windows: Vec<Vec<i32>> = serde_json::from_str(
        &std::fs::read_to_string(&args[3]).unwrap_or_else(|e| panic!("read {}: {e}", args[3])),
    )
    .unwrap_or_else(|e| panic!("parse windows: {e}"));
    let out_dir = PathBuf::from(&args[4]);
    std::fs::create_dir_all(&out_dir).unwrap_or_else(|e| panic!("create {}: {e}", out_dir.display()));
    let longest = windows.iter().map(Vec::len).max().unwrap_or(0) as u32;
    let max_context = std::env::var("IGNIS_MODEL_MAX_CONTEXT")
        .map_or(Ok(longest.div_ceil(64) * 64 + 64), |v| v.parse::<u32>())
        .unwrap_or_else(|e| panic!("IGNIS_MODEL_MAX_CONTEXT: {e}"));
    assert!(max_context >= longest, "IGNIS_MODEL_MAX_CONTEXT {max_context} is shorter than the longest window, {longest}");
    let rope_scaling = std::env::var("IGNIS_MODEL_ROPE_SCALING")
        .map_or(Ok(RopeSetting::Auto), |v| RopeSetting::parse(&v))
        .and_then(|setting| setting.resolve(max_context, ModelFamily::Qwen38_27b.trained_positions()))
        .unwrap_or_else(|e| panic!("IGNIS_MODEL_ROPE_SCALING: {e}"));
    eprintln!("context: {max_context}, rope scaling: {rope_scaling}");

    let reader = Reader::open(Path::new(&args[1])).unwrap_or_else(|e| panic!("open artifact: {e}"));
    let exceptions = std::env::var("IGNIS_MODEL_EXCEPTION_WEIGHTS")
        .map_or(Ok(ExceptionWeights::default()), |v| ExceptionWeights::parse(&v))
        .unwrap_or_else(|e| panic!("IGNIS_MODEL_EXCEPTION_WEIGHTS: {e}"));
    eprintln!("exception weights: {exceptions}");
    let prefill_attention = std::env::var("IGNIS_MODEL_PREFILL_ATTENTION")
        .map_or(Ok(PrefillAttention::default()), |v| PrefillAttention::parse(&v))
        .unwrap_or_else(|e| panic!("IGNIS_MODEL_PREFILL_ATTENTION: {e}"));
    eprintln!("prefill attention: {prefill_attention}");
    let prefill_linear = std::env::var("IGNIS_MODEL_PREFILL_LINEAR")
        .map_or(Ok(PrefillLinear::default()), |v| PrefillLinear::parse(&v))
        .unwrap_or_else(|e| panic!("IGNIS_MODEL_PREFILL_LINEAR: {e}"));
    eprintln!("prefill linear: {prefill_linear}");
    let scope = ModelScope { draft: None, vision: false, vision_residency: VisionResidency::Device, fp8_exceptions: exceptions.is_fp8() };
    let (plan, handles) = bind_model_scope_27b_with(&reader, scope).unwrap_or_else(|e| panic!("bind: {e}"));
    let mut device = CudaDevice::create(0).unwrap_or_else(|e| panic!("CUDA: {e}"));
    let artifact = materialize(&reader, &plan, &mut device, None).unwrap_or_else(|e| panic!("materialize: {e}"));
    let model = load_qwen38_27b_with_decode_lanes(
        &reader,
        &artifact,
        &handles,
        prefill_chunk,
        max_context,
        kv_format,
        None,
        None,
        rope_scaling,
        prefill_attention,
        prefill_linear,
        ignis_core::N_DECODE_LANES as u32,
    )
    .unwrap_or_else(|e| panic!("model load: {e}"));
    let pool = SeqPool::create(
        &ModelConfig::qwen38_27b(),
        &SeqPoolBudget {
            kv_format,
            kv_page_group_count: max_context.div_ceil(64),
            max_context_tokens: max_context,
            slot_count: 1,
            retained_slot_count: 0,
            retained_host_slot_count: 0,
        },
    )
    .unwrap_or_else(|e| panic!("pool: {e}"));
    let vocab = ModelConfig::qwen38_27b().vocab as usize;

    for (index, window) in windows.iter().enumerate() {
        let began = std::time::Instant::now();
        let head = tail.map_or(0, |tail| window.len().saturating_sub(tail));
        let mut rows = vec![0u16; (window.len() - head) * vocab];
        {
            let mut sequence = pool.alloc(max_context).unwrap_or_else(|e| panic!("alloc: {e}"));
            if head > 0 {
                prefill_program(&model, &pool, &mut sequence, &window[..head], 0, None)
                    .unwrap_or_else(|e| panic!("window {index} head: {e}"));
            }
            prefill_program_span_logits(&model, &pool, &mut sequence, &window[head..], head as u64, &mut rows)
                .unwrap_or_else(|e| panic!("window {index}: {e}"));
        }
        let path = out_dir.join(format!("w{index:03}.bin"));
        let mut file = std::io::BufWriter::new(
            std::fs::File::create(&path).unwrap_or_else(|e| panic!("create {}: {e}", path.display())),
        );
        let bytes: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
        file.write_all(&bytes).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
        println!("window {index}: {} tokens in {:.2}s -> {}", window.len(), began.elapsed().as_secs_f64(), path.display());
    }
}
