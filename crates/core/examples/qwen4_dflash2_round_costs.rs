//! GitHub #834: what a Qwen4-35B-A3B DFlash2 verify round costs by its total
//! rows, at one to four lanes, on the build at hand.
//!
//! ```text
//! qwen4_dflash2_round_costs <out-dir> [--budgets 4,6,8,9,10,12,15,16,20] [--tokens 96]
//! ```
//!
//! For each row budget, a DFlash2 load at 7 drafts, four lanes, hq-e8-2b, its
//! drafter on the model's draft vocabulary as served: each width from one to
//! four lanes runs at the window the budget gives it (`lanes * (window + 1)`
//! rows), every lane writing `--tokens` tokens after a 1,536-token prompt
//! (the converter's reference windows, two code and two prose). Two
//! drafters: `none` hands no drafts, so every round commits one token a lane
//! and the lanes keep together; `oracle` hands each lane the text speculation
//! off wrote, so a round commits about its window, as a sure drafter's does,
//! and only the rounds all lanes ran count. A round costs what its columns do
//! whatever they carry, the drafter's append and proposal riding it either
//! way. And speculation off at one to four lanes, on a load with no drafter.
//!
//! Each round's wall time includes the host's n-gram staging, as a serving
//! loop pays it; the first `WARMUP` rounds of each run are dropped.
//! `<out>/rounds.csv` has one line per (budget, drafter, lanes): the window,
//! the rows, the rounds counted, their mean and median in ms. Machine-local:
//! `F:/ai/models/Qwen4-35B-A3B-ignis/` or `IGNIS_QWEN4_DIR`, the drafter's
//! container beside the main one; needs the GPU lock, and a card no other
//! work shares for the times to mean anything.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Duration;

use ignis_artifact::flash_next::FlashNextGeometry;
use ignis_artifact::Reader;
use ignis_core::draft_vocab::DraftVocab;
use ignis_core::flash_next::{artifact_in, EngineOptions, FlashNextEngine, LaneRound};
use ignis_core::kv_format::KvFormat;
use ignis_core::speculation::{DraftLength, FlashNextSpeculation, SpeculativeBackend};

const QWEN4_DIR: &str = "F:/ai/models/Qwen4-35B-A3B-ignis";
const PROMPT_TOKENS: usize = 1536;
const WARMUP: usize = 4;
const LANES: u32 = 4;

fn read_u32s(path: &Path) -> Result<Vec<u32>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    Ok(bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// The converter's reference windows: code, prose, code, prose.
fn prompts(dir: &Path) -> Result<Vec<Vec<u32>>, String> {
    let windows = read_u32s(&dir.join("references").join("test2048").join("tokens.u32"))?;
    [0usize, 2, 32, 8]
        .iter()
        .map(|&w| windows.get(w * 2048..w * 2048 + PROMPT_TOKENS).map(<[u32]>::to_vec).ok_or(format!("window {w}: short")))
        .collect()
}

/// The mean and median of the rounds `keep` admits, past the warm-up, in ms.
fn summary(times: &[Duration], rounds: &[Vec<LaneRound>], keep: impl Fn(&[LaneRound]) -> bool) -> (usize, f64, f64) {
    let mut ms: Vec<f64> = times
        .iter()
        .zip(rounds)
        .skip(WARMUP)
        .filter(|(_, round)| keep(round))
        .map(|(t, _)| t.as_secs_f64() * 1e3)
        .collect();
    if ms.is_empty() {
        return (0, f64::NAN, f64::NAN);
    }
    ms.sort_by(f64::total_cmp);
    let mean = ms.iter().sum::<f64>() / ms.len() as f64;
    (ms.len(), mean, ms[ms.len() / 2])
}

fn options(speculation: Option<FlashNextSpeculation>) -> EngineOptions {
    EngineOptions {
        max_context_tokens: 8192,
        kv_format: KvFormat::HqE8_2b,
        decode_lanes: LANES,
        speculation,
        ..EngineOptions::default()
    }
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage = "usage: qwen4_dflash2_round_costs <out-dir> [--budgets 4,6,8,...] [--tokens n]";
    let out = PathBuf::from(args.first().ok_or(usage)?);
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let budgets: Vec<u32> = flag("--budgets")
        .unwrap_or_else(|| "4,6,8,9,10,12,15,16,20".to_string())
        .split(',')
        .map(|b| b.trim().parse().map_err(|e| format!("--budgets {b}: {e}")))
        .collect::<Result<_, _>>()?;
    let tokens: usize = flag("--tokens").map_or(Ok(96), |v| v.parse().map_err(|e| format!("--tokens: {e}")))?;
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let dir = std::env::var_os("IGNIS_QWEN4_DIR").map_or_else(|| PathBuf::from(QWEN4_DIR), PathBuf::from);
    let path = artifact_in(&dir);
    let main = Reader::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let vocab = FlashNextGeometry::of(&main).map_err(|e| e.to_string())?.vocab as u32;
    let list = DraftVocab::of_model(&main.identity().model_id, vocab)?;
    drop(main);
    let prompts = prompts(&dir)?;
    let mut csv = String::from("budget,drafter,lanes,window,rows,rounds,mean_ms,median_ms\n");

    // Speculation off: the plain rounds, and the oracle's text.
    let mut oracle_text: Vec<Vec<u32>> = Vec::new();
    {
        let mut engine = FlashNextEngine::load_artifact(&path, options(None))?;
        for lanes in 1..=LANES as usize {
            let (text, times) = engine.generate_timed(&prompts[..lanes], tokens + 8)?;
            let rounds: Vec<Vec<LaneRound>> = times.iter().map(|_| vec![LaneRound { extent: 0, committed: 1 }; lanes]).collect();
            let (n, mean, median) = summary(&times, &rounds, |_| true);
            let _ = writeln!(csv, "0,off,{lanes},0,{lanes},{n},{mean:.3},{median:.3}");
            println!("off, {lanes} lane(s): {n} rounds, mean {mean:.3} ms, median {median:.3} ms");
            if lanes == LANES as usize {
                oracle_text = text;
            }
        }
    }

    let mut seen = std::collections::BTreeSet::new();
    for &budget in &budgets {
        let speculation = FlashNextSpeculation::new(SpeculativeBackend::Dflash2, 7, budget)?
            .with_draft_vocab(list)
            .with_draft_length(DraftLength::new(0));
        let windows: Vec<u32> = (1..=LANES).map(|lanes| speculation.window(lanes)).collect();
        if (1..=LANES).all(|lanes| windows[lanes as usize - 1] == 0 || seen.contains(&(lanes, windows[lanes as usize - 1]))) {
            continue;
        }
        let engine = FlashNextEngine::load_artifact(&path, options(Some(speculation)))?;
        for lanes in 1..=LANES {
            let window = windows[lanes as usize - 1];
            if window == 0 || !seen.insert((lanes, window)) {
                continue;
            }
            let set = &prompts[..lanes as usize];
            let rows = lanes * (window + 1);
            let mut none = |_: usize, _: &[u32], _: u32| Vec::new();
            let mut oracle = |lane: usize, emitted: &[u32], window: u32| -> Vec<u32> {
                let text = &oracle_text[lane];
                let next = emitted.len() + 1;
                text[next.min(text.len())..(next + window as usize).min(text.len())].to_vec()
            };
            for (name, drafter) in [
                ("none", &mut none as &mut dyn FnMut(usize, &[u32], u32) -> Vec<u32>),
                ("oracle", &mut oracle as &mut dyn FnMut(usize, &[u32], u32) -> Vec<u32>),
            ] {
                let run = engine.generate_speculative(set, tokens, Some(drafter))?;
                let (n, mean, median) = summary(&run.times, &run.rounds, |round| round.len() == lanes as usize);
                let committed: u32 = run.rounds.iter().skip(WARMUP).filter(|r| r.len() == lanes as usize).flatten().map(|l| l.committed).sum();
                let _ = writeln!(csv, "{budget},{name},{lanes},{window},{rows},{n},{mean:.3},{median:.3}");
                println!(
                    "budget {budget}, {name}, {lanes} lane(s) at window {window} ({rows} rows): {n} rounds, mean {mean:.3} ms, median {median:.3} ms, {:.2} tokens a lane a round",
                    f64::from(committed) / (n.max(1) as f64 * f64::from(lanes))
                );
            }
        }
        drop(engine);
    }
    std::fs::write(out.join("rounds.csv"), csv).map_err(|e| e.to_string())?;
    Ok(())
}
