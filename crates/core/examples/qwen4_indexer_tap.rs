//! GitHub #950: the QSA indexer's inputs from real text, for its kernel bench
//! (`kernel/tests/bench_flash_next_indexer_prompt.cu`, which times the
//! indexer's prompt stage on them, where the select's time depends on the
//! scores' values).
//!
//! ```text
//! qwen4_indexer_tap <text-file> <out-dir> [tokens] [attention-ordinal...]
//! ```
//!
//! The text is tokenized with the model's own tokenizer and its first
//! `tokens` tokens (253,952 by default) prefilled once a named attention layer
//! (its place among the model's attention layers; 4 by default) in prompt
//! chunks of 2,048, with the indexer tap armed on that layer. Writes
//! `indexer_l<ordinal>.qk.bf16` (`[tokens][640]`, the `index_qk_proj` output:
//! the four query heads, then the key), `indexer_l<ordinal>.norms.bf16`
//! (`q_norm` then `k_norm`, 128 each), `indexer_l<ordinal>.rope.f32` (the 32
//! inverse frequencies, then the attention factor), `tokens.u32` and
//! `manifest.json`.
//!
//! Machine-local: the directory `IGNIS_QWEN4_DIR` names. Needs the GPU lock.

use std::fs;
use std::path::Path;

use ignis_artifact::frontend::FrontendSet;
use ignis_artifact::Reader;
use ignis_core::flash_next::{artifact_in, EngineOptions, FlashNextEngine};

fn write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    fs::write(path, bytes).map_err(|e| format!("write {}: {e}", path.display()))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn run(text: &Path, out: &Path, count: usize, ordinals: &[usize]) -> Result<(), String> {
    let dir = ignis_core::flash_next::qwen4_dir();
    let main_path = artifact_in(&dir);
    let main = Reader::open(&main_path).map_err(|e| e.to_string())?;
    let frontend = FrontendSet::from_reader(&main).map_err(|e| e.to_string())?;
    let source = fs::read_to_string(text).map_err(|e| format!("read {}: {e}", text.display()))?;
    let mut tokens = frontend.tokenizer().encode(&source).map_err(|e| e.to_string())?;
    if tokens.len() < count {
        return Err(format!("{} holds {} tokens, fewer than the {count} asked", text.display(), tokens.len()));
    }
    tokens.truncate(count);
    let options = EngineOptions {
        prefill_chunk_tokens: 2048,
        max_context_tokens: (count as u32).next_multiple_of(2048),
        decode_lanes: 1,
        capture_graphs: false,
        ..EngineOptions::default()
    };
    let kv_format = options.kv_format.as_str();
    let mut engine = FlashNextEngine::load_artifact(&main_path, options)?;
    fs::create_dir_all(out).map_err(|e| format!("create {}: {e}", out.display()))?;
    write(&out.join("tokens.u32"), &tokens.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
    for &ordinal in ordinals {
        let started = std::time::Instant::now();
        let inputs = engine.tapped_indexer_inputs(&tokens, ordinal)?;
        let stem = format!("indexer_l{ordinal}");
        write(&out.join(format!("{stem}.qk.bf16")), &inputs.qk.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        write(&out.join(format!("{stem}.norms.bf16")), &inputs.norms.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        write(&out.join(format!("{stem}.rope.f32")), &inputs.rope.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        eprintln!("attention layer {ordinal}: {} rows of {}, {:.1} s", inputs.rows_written, inputs.row_elems, started.elapsed().as_secs_f64());
    }
    let json = serde_json::json!({
        "what": "the QSA indexer's index_qk_proj output BF16 [tokens][640] (four query heads, then the key), its \
                 q_norm then k_norm BF16 [2][128], its rope fp32 [33] (inverse frequencies, then the attention \
                 factor), per attention layer named",
        "text": text.display().to_string(),
        "text_bytes": source.len(),
        "tokens": tokens.len(),
        "attention_ordinals": ordinals,
        "main": {"file": main_path.file_name().and_then(|f| f.to_str()), "model_id": main.identity().model_id,
                 "weights_id": main.identity().weights_id, "content_hash": hex(&main.content_hash())},
        "kv_format": kv_format,
    });
    write(&out.join("manifest.json"), serde_json::to_string_pretty(&json).unwrap().as_bytes())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("usage: qwen4_indexer_tap <text-file> <out-dir> [tokens] [attention-ordinal...]");
        std::process::exit(2);
    }
    let count = args.get(2).map_or(Ok(253_952), |v| v.parse::<usize>()).unwrap_or_else(|e| {
        eprintln!("tokens: {e}");
        std::process::exit(2);
    });
    let mut ordinals: Vec<usize> = args[3.min(args.len())..].iter().filter_map(|v| v.parse().ok()).collect();
    if ordinals.is_empty() {
        ordinals.push(4);
    }
    if let Err(e) = run(Path::new(&args[0]), Path::new(&args[1]), count, &ordinals) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
