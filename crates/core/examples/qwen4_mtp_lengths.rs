//! GitHub #833: what Qwen4-35B-A3B's MTP head drafts are worth by the chance
//! the head stated for each, and what its draft length makes of them.
//!
//! ```text
//! qwen4_mtp_lengths <out-dir> [--drafts 2] [--lanes 1] [--kv hq|bf16] [--tokens 256] [--cost <milli>]
//!                   [--step <milli>] [--threshold <milli>]
//! ```
//!
//! On an MTP load at `--drafts` drafts, the head on the model's draft
//! vocabulary as served, greedy, each text below is written `--tokens` tokens
//! after its prompt, `--lanes` texts at a time. `--cost` is the draft length's
//! column cost (`spec.draft_column_cost`; 0, the default, verifies every
//! draft the head made, as before the rule); `--step` the chain step's cost
//! (`spec.draft_step_cost`, the measured one by default), at which a lane
//! alone stops the head's chain; `--threshold` the measurement's arm in its
//! place, another open-source engine's joint-chance cut. Each lane's round goes to
//! `<out>/rounds.csv`: the drafts it verified, how many it committed, the
//! drafts the head handed its next round and their stated chances (with
//! every draft verified, the calibration of the rule's acceptance by stated
//! chance). `<out>/summary.csv` says, text by text, the rounds, the tokens a
//! round and the drafts verified a round. `<out>/digest.txt` holds every
//! lane's text and the head's drafts round by round, for a comparison of two
//! builds bit for bit. Nothing is timed.
//!
//! The texts: the G1 references' four chat prompts and the converter's
//! reference windows (two code, two prose, 1,536 tokens each), and the #813
//! dump's texts (code, chat and English prose, `IGNIS_QWEN4_TEXTS`,
//! `H:/qwen4-dflash2/taps` by default, their first 1,536 tokens) where it is
//! there. Machine-local: `F:/ai/models/Qwen4-35B-A3B-ignis/` or
//! `IGNIS_QWEN4_DIR`, the MTP head's container beside the main one; needs the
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
    let out = PathBuf::from(
        args.first().ok_or(
            "usage: qwen4_mtp_lengths <out-dir> [--drafts n] [--lanes n] [--kv hq|bf16] [--tokens n] [--cost milli] [--step milli] [--threshold milli]",
        )?,
    );
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let number = |name: &str, default: u32| -> Result<u32, String> {
        flag(name).map_or(Ok(default), |v| v.parse().map_err(|e| format!("{name}: {e}")))
    };
    let drafts = number("--drafts", 2)?;
    let lanes = number("--lanes", 1)?.max(1) as usize;
    let tokens = number("--tokens", 256)? as usize;
    let cost = number("--cost", 0)?;
    let step = number("--step", ignis_core::speculation::MTP_CHAIN_STEP_COST_MILLI)?;
    let threshold = number("--threshold", 0)?;
    let kv_format = match flag("--kv").as_deref() {
        None | Some("hq") => KvFormat::HqE8_2b,
        Some("bf16") => KvFormat::Bf16,
        Some(other) => return Err(format!("--kv: {other} is neither hq nor bf16")),
    };
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let dir = std::env::var_os("IGNIS_QWEN4_DIR").map_or_else(|| PathBuf::from(QWEN4_DIR), PathBuf::from);
    let path = artifact_in(&dir);
    let main = Reader::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let vocab = FlashNextGeometry::of(&main).map_err(|e| e.to_string())?.vocab as u32;
    let list = DraftVocab::of_model(&main.identity().model_id, vocab)?;
    let speculation = FlashNextSpeculation::new(SpeculativeBackend::Mtp, drafts, 0)?
        .with_draft_vocab(list)
        .with_draft_length(DraftLength::new(cost))
        .with_chain_step_cost(step)
        .with_chain_threshold(threshold);
    let options = EngineOptions {
        max_context_tokens: 8192,
        kv_format,
        decode_lanes: lanes as u32,
        speculation: Some(speculation),
        ..EngineOptions::default()
    };
    let engine = FlashNextEngine::load_artifact(&path, options)?;
    let mut rounds_csv = String::from("text,round,lane,extent,accepted,next_drafts,next_chances\n");
    let mut summary = String::from("text,rounds,tokens,tokens_a_round,verified_a_round\n");
    let mut digest = String::new();
    let all = texts(&dir)?;
    for group in all.chunks(lanes) {
        let name = group.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>().join("+");
        let prompts: Vec<Vec<u32>> = group.iter().map(|(_, p)| p.clone()).collect();
        let run = engine.generate_speculative(&prompts, tokens, None)?;
        let (mut verified, mut drafted_rounds) = (0u64, 0u64);
        for (r, round) in run.rounds.iter().enumerate() {
            for (a, outcome) in round.iter().enumerate() {
                let next: Vec<String> = run.head_drafts[r].get(a).map_or_else(Vec::new, |d| d.iter().map(u32::to_string).collect());
                let chances: Vec<String> =
                    run.head_chances[r].get(a).map_or_else(Vec::new, |c| c.iter().map(|c| format!("{c:.5}")).collect());
                let accepted = outcome.committed.saturating_sub(1).min(outcome.extent);
                if outcome.extent > 0 {
                    drafted_rounds += 1;
                    verified += u64::from(outcome.extent);
                }
                let _ = writeln!(rounds_csv, "{name},{r},{a},{},{accepted},{},{}", outcome.extent, next.join(" "), chances.join(" "));
                let _ = writeln!(digest, "{name} round {r} lane {a}: extent {} committed {} drafts {}", outcome.extent, outcome.committed, next.join(" "));
            }
        }
        for (a, text) in run.tokens.iter().enumerate() {
            let ids: Vec<String> = text.iter().map(u32::to_string).collect();
            let _ = writeln!(digest, "{name} lane {a} text {}", ids.join(" "));
        }
        let written: usize = run.tokens.iter().map(Vec::len).sum();
        let lane_rounds: usize = run.rounds.iter().map(Vec::len).sum();
        let tokens_a_round = written as f64 / lane_rounds.max(1) as f64;
        let verified = verified as f64 / drafted_rounds.max(1) as f64;
        let _ = writeln!(summary, "{name},{lane_rounds},{written},{tokens_a_round:.3},{verified:.3}");
        println!("{name}: {lane_rounds} lane rounds, {tokens_a_round:.3} tokens a round, {verified:.2} drafts verified a round");
    }
    std::fs::write(out.join("rounds.csv"), rounds_csv).map_err(|e| e.to_string())?;
    std::fs::write(out.join("summary.csv"), summary).map_err(|e| e.to_string())?;
    std::fs::write(out.join("digest.txt"), digest).map_err(|e| e.to_string())?;
    Ok(())
}
