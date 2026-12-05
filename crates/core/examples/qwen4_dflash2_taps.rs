//! GitHub #813: what Qwen4-35B-A3B's DFlash2 drafter reads, from the engine's
//! own prefill, for the comparison with the drafter's publisher's code.
//!
//! ```text
//! qwen4_dflash2_taps <texts-dir> <out-dir>
//! ```
//!
//! For each text of `<texts-dir>` (`manifest.json` and `<name>.tokens.u32`,
//! as `flash_next_mtp_phase_a corpus` writes them: a prompt and its greedy
//! continuation), one prefill with the attention-input tap armed on the
//! layers the drafter reads ([`dflash2::Companion::tapped_layers`], from the
//! drafter's own config): `<name>.taps.bf16` (`[tokens][layers][hidden]`, a
//! position's layers concatenated in the drafter's order), `<name>.tokens.u32`
//! and `<name>.argmax.u32` (the engine's own greedy pick after every
//! position), and `manifest.json` (the layers, the containers, the texts).
//!
//! Machine-local: `F:/ai/models/Qwen4-35B-A3B-ignis/` or `IGNIS_QWEN4_DIR`,
//! the drafter's container beside the main one. Needs the GPU lock.

use std::fs;
use std::path::{Path, PathBuf};

use ignis_artifact::flash_next::{dflash2, FlashNextGeometry};
use ignis_artifact::Reader;
use ignis_core::flash_next::{artifact_in, EngineOptions, FlashNextEngine};

const QWEN4_DIR: &str = "F:/ai/models/Qwen4-35B-A3B-ignis";

fn read_u32s(path: &Path) -> Result<Vec<u32>, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    Ok(bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    fs::write(path, bytes).map_err(|e| format!("write {}: {e}", path.display()))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn run(texts: &Path, out: &Path) -> Result<(), String> {
    let dir = std::env::var_os("IGNIS_QWEN4_DIR").map_or_else(|| PathBuf::from(QWEN4_DIR), PathBuf::from);
    let main_path = artifact_in(&dir);
    let main = Reader::open(&main_path).map_err(|e| e.to_string())?;
    let target = FlashNextGeometry::of(&main).map_err(|e| e.to_string())?;
    let drafter = dflash2::open(&main_path, &main, &target).map_err(|e| e.to_string())?;
    let layers = drafter.companion.tapped_layers(&drafter.geometry);
    let manifest: serde_json::Value = serde_json::from_slice(
        &fs::read(texts.join("manifest.json")).map_err(|e| format!("read {}: {e}", texts.display()))?,
    )
    .map_err(|e| e.to_string())?;
    let names: Vec<String> = manifest["texts"]
        .as_array()
        .ok_or("the texts' manifest lists no texts")?
        .iter()
        .filter_map(|text| text["name"].as_str().map(str::to_owned))
        .collect();
    let mut all = Vec::new();
    for name in &names {
        all.push((name.clone(), read_u32s(&texts.join(format!("{name}.tokens.u32")))?));
    }
    let longest = all.iter().map(|(_, tokens)| tokens.len()).max().ok_or("no text")?;
    let options = EngineOptions {
        prefill_chunk_tokens: 2048,
        max_context_tokens: (longest as u32).next_multiple_of(2048),
        decode_lanes: 1,
        capture_graphs: false,
        ..EngineOptions::default()
    };
    let options_kv_format = options.kv_format.as_str();
    let mut engine = FlashNextEngine::load_artifact(&main_path, options)?;
    fs::create_dir_all(out).map_err(|e| format!("create {}: {e}", out.display()))?;
    let mut written = Vec::new();
    for (name, tokens) in &all {
        let started = std::time::Instant::now();
        let span = engine.tapped_attention_inputs(tokens, &layers)?;
        let rows: Vec<u8> = span.rows.iter().flat_map(|v| v.to_le_bytes()).collect();
        write(&out.join(format!("{name}.taps.bf16")), &rows)?;
        write(&out.join(format!("{name}.tokens.u32")), &tokens.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        write(&out.join(format!("{name}.argmax.u32")), &span.argmax.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        eprintln!("{name}: {} tokens, {} bytes, {:.1} s", tokens.len(), rows.len(), started.elapsed().as_secs_f64());
        written.push(serde_json::json!({"name": name, "tokens": tokens.len()}));
    }
    let json = serde_json::json!({
        "what": "the attention input of each layer (its hyper-connection read's mixed row, before attention), \
                 BF16 [tokens][layers][hidden], a position's layers in the order below",
        "layers": layers,
        "hidden": target.hidden,
        "main": {"file": main_path.file_name().and_then(|f| f.to_str()), "model_id": main.identity().model_id,
                 "weights_id": main.identity().weights_id, "content_hash": hex(&main.content_hash())},
        "drafter": {"model_id": drafter.reader.identity().model_id, "weights_id": drafter.reader.identity().weights_id,
                    "target_layer_ids": drafter.geometry.target_layer_ids},
        "kv_format": options_kv_format,
        "texts": written,
    });
    write(&out.join("manifest.json"), serde_json::to_string_pretty(&json).unwrap().as_bytes())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [texts, out] = args.as_slice() else {
        eprintln!("usage: qwen4_dflash2_taps <texts-dir> <out-dir>");
        std::process::exit(2);
    };
    if let Err(e) = run(Path::new(texts), Path::new(out)) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
