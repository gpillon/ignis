//! GitHub #834: what a Qwen4-35B-A3B DFlash2 verify round costs by its total
//! rows, at one to four lanes, on the build at hand; GitHub #882: and an MTP
//! head's round by its verified columns and its chain steps.
//!
//! ```text
//! qwen4_dflash2_round_costs <out-dir> [--budgets 4,6,8,9,10,12,15,16,20] [--tokens 96] [--shaped] [--mtp 1,2,3] [--nvfp4]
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
//! GitHub #882: `--shaped` runs each width of a budget's load at every window
//! from 1 to its own, on the narrower windows' graphs the load captured, as
//! the draft length's rounds run; `--mtp` adds MTP head loads at each of the
//! windows it lists, the head on the draft vocabulary at the default 8 rows
//! with the draft length off (so its chain drafts the width's window), each
//! width shaped the same way: a round verifies `window` columns past its
//! anchor and the head's chain takes `drafts - 1` steps, so the rounds of
//! the loads split a round's time into its columns and its steps. An empty
//! `--budgets ""` runs no DFlash2 load.
//!
//! GitHub #984: `--nvfp4` loads the file whose routed experts are NVFP4, in
//! the directory `IGNIS_QWEN4_NVFP4_DIR` names, in place of the trellis one;
//! the prompts stay `IGNIS_QWEN4_DIR`'s. Its rounds there are not the served
//! ones (speculation off took 4.7 ms at one lane and 18.5 at four on the RTX
//! 5090, where the trellis file takes 3.8 and 5.8): good for a before and
//! after of the same kernels, not for a table.
//!
//! Each round's wall time includes the host's n-gram staging, as a serving
//! loop pays it; the first `WARMUP` rounds of each run are dropped.
//! `<out>/rounds.csv` has one line per (backend, drafts, budget, drafter,
//! lanes, window): the rows, the rounds counted (those all the lanes ran at
//! that window), their mean and median in ms, and the tokens a lane a round.
//! Machine-local: the directory `IGNIS_QWEN4_DIR` names
//!, the drafter's container
//! beside the main one; needs the GPU lock, and a card no other work shares
//! for the times to mean anything.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Duration;

use ignis_artifact::flash_next::FlashNextGeometry;
use ignis_artifact::Reader;
use ignis_core::draft_vocab::DraftVocab;
use ignis_core::flash_next::{artifact_in, EngineOptions, FlashNextEngine};
use ignis_core::kv_format::KvFormat;
use ignis_core::speculation::{DraftLength, FlashNextSpeculation, SpeculativeBackend};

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

/// The mean and median of the rounds `keep` admits (by index), past the
/// warm-up, in ms.
fn summary(times: &[Duration], keep: impl Fn(usize) -> bool) -> (usize, f64, f64) {
    let mut ms: Vec<f64> =
        times.iter().enumerate().skip(WARMUP).filter(|&(r, _)| keep(r)).map(|(_, t)| t.as_secs_f64() * 1e3).collect();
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

/// A comma-separated list of numbers; an empty one is no number.
fn numbers(raw: &str, name: &str) -> Result<Vec<u32>, String> {
    raw.split(',').filter(|n| !n.trim().is_empty()).map(|n| n.trim().parse().map_err(|e| format!("{name} {n}: {e}"))).collect()
}

/// The widths and windows a load runs that no load before it ran: each
/// width's own window, or with `shaped` every one from 1 to it.
fn windows(speculation: &FlashNextSpeculation, shaped: bool, seen: &mut std::collections::BTreeSet<(u32, u32)>) -> Vec<(u32, u32)> {
    (1..=LANES)
        .flat_map(|lanes| {
            let own = speculation.window(lanes);
            let from = if shaped { 1 } else { own.max(1) };
            (from..=own).map(move |window| (lanes, window))
        })
        .filter(|&run| seen.insert(run))
        .collect()
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage = "usage: qwen4_dflash2_round_costs <out-dir> [--budgets 4,6,8,...] [--tokens n] [--shaped] [--mtp 1,2,3] [--nvfp4]";
    let out = PathBuf::from(args.first().ok_or(usage)?);
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let budgets = numbers(&flag("--budgets").unwrap_or_else(|| "4,6,8,9,10,12,15,16,20".to_string()), "--budgets")?;
    let mtp = numbers(&flag("--mtp").unwrap_or_default(), "--mtp")?;
    let shaped = args.iter().any(|a| a == "--shaped");
    let tokens: usize = flag("--tokens").map_or(Ok(96), |v| v.parse().map_err(|e| format!("--tokens: {e}")))?;
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let dir = ignis_core::flash_next::qwen4_dir();
    let path = if args.iter().any(|a| a == "--nvfp4") {
        ignis_core::flash_next::qwen4_nvfp4_dir().join(ignis_artifact::packer::QWEN4_35B_A3B_NVFP4_ARTIFACT_FILE_NAME)
    } else {
        artifact_in(&dir)
    };
    let main = Reader::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let vocab = FlashNextGeometry::of(&main).map_err(|e| e.to_string())?.vocab as u32;
    let list = DraftVocab::of_model(&main.identity().model_id, vocab)?;
    drop(main);
    let prompts = prompts(&dir)?;
    let mut csv = String::from("backend,drafts,budget,drafter,lanes,window,rows,rounds,mean_ms,median_ms,tokens_a_lane\n");
    let save = |csv: &str| std::fs::write(out.join("rounds.csv"), csv).map_err(|e| e.to_string());

    // Speculation off: the plain rounds, and the oracle's text.
    let mut oracle_text: Vec<Vec<u32>> = Vec::new();
    {
        let mut engine = FlashNextEngine::load_artifact(&path, options(None))?;
        for lanes in 1..=LANES as usize {
            let (text, times) = engine.generate_timed(&prompts[..lanes], tokens + 8)?;
            let (n, mean, median) = summary(&times, |_| true);
            let _ = writeln!(csv, "off,0,0,off,{lanes},0,{lanes},{n},{mean:.3},{median:.3},1");
            println!("off, {lanes} lane(s): {n} rounds, mean {mean:.3} ms, median {median:.3} ms");
            if lanes == LANES as usize {
                oracle_text = text;
            }
        }
    }
    save(&csv)?;

    // DFlash2 at each budget, then (GitHub #882) the MTP head at each window.
    let mut loads: Vec<(&str, FlashNextSpeculation, u32, bool)> = Vec::new();
    for &budget in &budgets {
        let speculation = FlashNextSpeculation::new(SpeculativeBackend::Dflash2, 7, budget)?
            .with_draft_vocab(list)
            .with_draft_length(DraftLength::new(0));
        loads.push(("dflash2", speculation, budget, shaped));
    }
    for &drafts in &mtp {
        let speculation = FlashNextSpeculation::new(SpeculativeBackend::Mtp, drafts, 0)?
            .with_draft_vocab(list)
            .with_draft_length(DraftLength::new(0));
        loads.push(("mtp", speculation, 0, true));
    }
    let mut seen = std::collections::BTreeMap::new();
    for (backend, speculation, budget, shaped) in loads {
        let drafts = speculation.draft_tokens();
        let runs = windows(&speculation, shaped, seen.entry((backend, drafts)).or_default());
        if runs.is_empty() {
            continue;
        }
        let engine = FlashNextEngine::load_artifact(&path, options(Some(speculation)))?;
        for (lanes, window) in runs {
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
                let run = engine.generate_speculative_shaped(set, tokens, Some(drafter), &mut |_| window)?;
                let full = |r: usize| run.rounds[r].len() == lanes as usize && run.windows[r] == window;
                let (n, mean, median) = summary(&run.times, full);
                let committed: u32 =
                    (WARMUP..run.rounds.len()).filter(|&r| full(r)).flat_map(|r| &run.rounds[r]).map(|l| l.committed).sum();
                let per_lane = f64::from(committed) / (n.max(1) as f64 * f64::from(lanes));
                let _ = writeln!(csv, "{backend},{drafts},{budget},{name},{lanes},{window},{rows},{n},{mean:.3},{median:.3},{per_lane:.3}");
                println!(
                    "{backend} at {drafts} drafts, budget {budget}, {name}, {lanes} lane(s) at window {window} ({rows} rows): {n} rounds, mean {mean:.3} ms, median {median:.3} ms, {per_lane:.2} tokens a lane a round"
                );
            }
            save(&csv)?;
        }
        drop(engine);
    }
    Ok(())
}
