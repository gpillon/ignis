//! GitHub #829: what Qwen4-35B-A3B's DFlash2 drafts are worth by the chance
//! the drafter stated for each, and what the draft length rule makes of them.
//!
//! ```text
//! qwen4_dflash2_lengths <out-dir> [--cost <milli>] [--tokens 256]
//! ```
//!
//! On a DFlash2 load at 7 drafts, its drafter on the model's draft vocabulary
//! as served, greedy, hq-e8-2b, one lane, each text below is written
//! `--tokens` tokens after its prompt. With `--cost 0` (the default) every
//! round verifies the drafter's whole block. Each round's verified drafts'
//! stated chances and how many of them were committed go to
//! `<out>/rounds.csv`, one row a round: with the whole block, the calibration
//! of the rule's acceptance by stated chance. `<out>/summary.csv` says, text
//! by text, the rounds, the tokens a round and the drafts verified a round:
//! with a cost, what the rule makes of them. Nothing is timed.
//!
//! The texts: the G1 references' four chat prompts, the converter's
//! reference windows (two code, two prose, 1,536 tokens each), and the
//! #813 dump's texts (code, chat and English prose, `IGNIS_QWEN4_TEXTS`,
//! `H:/qwen4-dflash2/taps` by default, their first 1,536 tokens) where it is
//! there. Machine-local: `F:/ai/models/Qwen4-35B-A3B-ignis/` or
//! `IGNIS_QWEN4_DIR`, the drafter's container beside the main one; needs the
//! GPU lock.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use ignis_artifact::flash_next::FlashNextGeometry;
use ignis_artifact::Reader;
use ignis_core::draft_vocab::DraftVocab;
use ignis_core::flash_next::{artifact_in, EngineOptions, FlashNextEngine};
use ignis_core::kv_format::KvFormat;
use ignis_core::speculation::{DraftLength, FlashNextSpeculation, SpeculativeBackend};

const QWEN4_DIR: &str = "F:/ai/models/Qwen4-35B-A3B-ignis";
const TEXTS: &str = "H:/qwen4-dflash2/taps";
const PROMPT_TOKENS: usize = 1536;

fn read_u32s(path: &Path) -> Result<Vec<u32>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    Ok(bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn texts(dir: &Path) -> Result<Vec<(String, Vec<u32>)>, String> {
    let refs = dir.join("references");
    let mut out = Vec::new();
    let g1: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(refs.join("g1_qwen4_35b_a3b.json")).map_err(|e| format!("the G1 references: {e}"))?,
    )
    .map_err(|e| e.to_string())?;
    for (i, p) in g1["prompts"].as_array().ok_or("G1: no prompts")?.iter().enumerate() {
        let ids = p["prompt_token_ids"].as_array().ok_or("G1: no ids")?.iter().map(|x| x.as_u64().unwrap_or(0) as u32).collect();
        out.push((format!("g1-chat{i}"), ids));
    }
    let windows = read_u32s(&refs.join("test2048").join("tokens.u32"))?;
    for (name, window) in [("ref-code0", 0usize), ("ref-code32", 32), ("ref-prose2", 2), ("ref-prose8", 8)] {
        let start = window * 2048;
        out.push((name.to_string(), windows.get(start..start + PROMPT_TOKENS).ok_or(format!("{name}: short"))?.to_vec()));
    }
    let taps = std::env::var_os("IGNIS_QWEN4_TEXTS").map_or_else(|| PathBuf::from(TEXTS), PathBuf::from);
    for name in ["code0", "code1", "code6", "code7", "chat4", "chat5", "en8", "en9"] {
        if let Ok(tokens) = read_u32s(&taps.join(format!("{name}.tokens.u32"))) {
            out.push((format!("dump-{name}"), tokens[..tokens.len().min(PROMPT_TOKENS)].to_vec()));
        }
    }
    Ok(out)
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out = PathBuf::from(args.first().ok_or("usage: qwen4_dflash2_lengths <out-dir> [--cost milli] [--tokens n]")?);
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let cost: u32 = flag("--cost").map_or(Ok(0), |v| v.parse().map_err(|e| format!("--cost: {e}")))?;
    let tokens: usize = flag("--tokens").map_or(Ok(256), |v| v.parse().map_err(|e| format!("--tokens: {e}")))?;
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let dir = std::env::var_os("IGNIS_QWEN4_DIR").map_or_else(|| PathBuf::from(QWEN4_DIR), PathBuf::from);
    let path = artifact_in(&dir);
    let main = Reader::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let vocab = FlashNextGeometry::of(&main).map_err(|e| e.to_string())?.vocab as u32;
    let list = DraftVocab::of_model(&main.identity().model_id, vocab)?;
    let speculation = FlashNextSpeculation::new(SpeculativeBackend::Dflash2, 7, 0)?
        .with_draft_vocab(list)
        .with_draft_length(DraftLength::new(cost));
    let options = EngineOptions {
        max_context_tokens: 8192,
        kv_format: KvFormat::HqE8_2b,
        decode_lanes: 1,
        speculation: Some(speculation),
        ..EngineOptions::default()
    };
    let engine = FlashNextEngine::load_artifact(&path, options)?;
    let mut rounds_csv = String::from("text,round,extent,accepted,chances\n");
    let mut summary = String::from("text,rounds,tokens,tokens_a_round,verified_a_round\n");
    for (name, prompt) in &texts(&dir)? {
        let run = engine.generate_speculative(std::slice::from_ref(prompt), tokens, None)?;
        // Round r verifies the drafts round r - 1 handed the lane, at the chances stated for them.
        let (mut verified, mut drafted_rounds) = (0u64, 0u64);
        for (r, round) in run.rounds.iter().enumerate().skip(1) {
            let (Some(outcome), Some(chances)) = (round.first(), run.head_chances[r - 1].first()) else { continue };
            if chances.is_empty() {
                continue;
            }
            drafted_rounds += 1;
            verified += u64::from(outcome.extent);
            let accepted = (outcome.committed - 1).min(outcome.extent);
            let listed: Vec<String> = chances.iter().map(|c| format!("{c:.5}")).collect();
            let _ = writeln!(rounds_csv, "{name},{r},{},{accepted},{}", outcome.extent, listed.join(" "));
        }
        let (written, rounds) = (run.tokens[0].len() as f64, run.rounds.len() as f64);
        let verified = verified as f64 / drafted_rounds.max(1) as f64;
        let _ = writeln!(summary, "{name},{rounds},{written},{:.3},{verified:.3}", written / rounds.max(1.0));
        println!("{name}: {rounds} rounds, {:.3} tokens a round, {verified:.2} drafts verified a round", written / rounds.max(1.0));
    }
    std::fs::write(out.join("rounds.csv"), rounds_csv).map_err(|e| e.to_string())?;
    std::fs::write(out.join("summary.csv"), summary).map_err(|e| e.to_string())?;
    Ok(())
}
