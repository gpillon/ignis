//! GitHub #817: the sampled draft priced on Qwen4-35B-A3B without building
//! it ([`ignis_core::sampled_draft::price`]), as #574's study priced it on the
//! 27B: the tokens a DFlash2 round commits in expectation at temperature 1
//! (top_p 0.95, top_k 20) under the fixed draft, which this model's sampling
//! lanes verify, and under the sampled draft, from the target's and the
//! drafter's distributions along chains the target sampled.
//!
//! ```text
//! qwen4_dflash2_sampled_price <texts-dir> <out-dir> [--tokens 1024] [--stride 1]
//! ```
//!
//! For each text of `<texts-dir>` (#813's dump: `manifest.json` and
//! `<name>.tokens.u32`), on a DFlash2 load of one lane:
//! - the target samples `--tokens` more tokens after the text at temperature
//!   1, top_p 0.95, top_k 20 (verified rounds keep the target's distribution,
//!   whatever the drafts): the chain;
//! - one prefill of the text and its chain hands the target's top 20 logits
//!   at each position of the chain, another the drafter's taps (the attention
//!   inputs of the layers it reads) at every position;
//! - at every `--stride`-th token of the chain, the anchor, the drafter on the
//!   card proposes from the taps of the 2,048 positions before it: each draft
//!   column's 16 candidates and the selector's scores
//!   ([`FlashNextEngine::dflash2_proposal_from_taps`], the served drafter);
//! - each anchor is priced along the 7 chain tokens after it, the fixed draft
//!   and the sampled draft at the drafter temperatures of `TEMPERATURES`
//!   (the 27B's default is 0.9 times the request's), the drafter top-p 0.95.
//!
//! Writes `<out>/<name>.csv` (one row an anchor) and `<out>/summary.json`, and
//! prints each text's and the pooled tokens a round, with the sampled draft's
//! gain and its 95% interval over the texts (a bootstrap of whole texts,
//! seeded). Machine-local: `F:/ai/models/Qwen4-35B-A3B-ignis/` or
//! `IGNIS_QWEN4_DIR`, the drafter's container beside the main one. Needs the
//! GPU lock; nothing is timed.

use std::fs;
use std::path::{Path, PathBuf};

use ignis_artifact::flash_next::{dflash2, FlashNextGeometry};
use ignis_artifact::Reader;
use ignis_core::dflash2_readout::TOP_K;
use ignis_core::flash_next::{artifact_in, EngineOptions, FlashNextEngine};
use ignis_core::sampled_draft::price::{fixed_draft_tokens, sampled_draft_tokens, target_distribution, Column};
use ignis_core::sampled_draft::Distribution;
use ignis_core::speculation::{FlashNextSpeculation, SpeculativeBackend};
use ignis_core::step::SamplingParams;

const QWEN4_DIR: &str = "F:/ai/models/Qwen4-35B-A3B-ignis";
/// The drafts a round verifies: the drafter's block less its anchor.
const WINDOW: usize = 7;
/// The drafter's window, the positions before the anchor it reads.
const DRAFTER_WINDOW: usize = 2048;
/// The target's sampler: its top-k, and the request's top-p and temperature.
const TARGET_TOP_K: usize = 20;
const TOP_P: f32 = 0.95;
const TEMPERATURE: f32 = 1.0;
/// The drafter temperatures priced, as factors of the request's (the 27B's
/// default first), and its top-p.
const TEMPERATURES: [f32; 4] = [0.9, 0.7, 0.8, 1.0];
const DRAFTER_TOP_P: f32 = 0.95;

fn read_u32s(path: &Path) -> Result<Vec<u32>, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    Ok(bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn bf16(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// A row's top `TARGET_TOP_K` ids and logits, descending, ties to the lower id.
fn top(row: &[u16]) -> (Vec<i32>, Vec<f32>) {
    let mut best: Vec<(f32, i32)> = Vec::with_capacity(TARGET_TOP_K + 1);
    for (id, &bits) in row.iter().enumerate() {
        let v = bf16(bits);
        if best.len() == TARGET_TOP_K && v <= best[TARGET_TOP_K - 1].0 {
            continue;
        }
        let at = best.iter().position(|&(b, _)| v > b).unwrap_or(best.len());
        best.insert(at, (v, id as i32));
        best.truncate(TARGET_TOP_K);
    }
    (best.iter().map(|b| b.1).collect(), best.iter().map(|b| b.0).collect())
}

/// One text's priced anchors: the fixed draft's tokens a round, then the
/// sampled draft's at each of `TEMPERATURES`.
struct Priced {
    name: String,
    rows: Vec<(usize, f64, Vec<f64>)>,
    /// Chain tokens outside the support of the target's distribution as the
    /// prefill read it (the decode that drew them reads in another order).
    outside: usize,
}

fn price_text(engine: &mut FlashNextEngine, layers: &[usize], name: &str, text: &[u32], tokens: usize, stride: usize, seed: u64) -> Result<Priced, String> {
    let sampling = SamplingParams { temperature: TEMPERATURE, top_k: TARGET_TOP_K as i32, top_p: TOP_P, seed, ..SamplingParams::greedy() };
    let chain: Vec<u32> = {
        let run = engine.generate_speculative_sampling(&[text.to_vec()], tokens, sampling, None)?;
        run.tokens[0].iter().copied().take(tokens).collect()
    };
    if chain.len() < WINDOW + 1 {
        return Err(format!("{name}: the run sampled {} tokens", chain.len()));
    }
    let whole: Vec<u32> = text.iter().chain(&chain).copied().collect();
    let at = text.len();
    // The target's distribution of the token after each position from the
    // text's last on: chain token c is drawn from row at + c - 1.
    let vocab = engine.vocab();
    let mut targets: Vec<(Vec<i32>, Vec<f32>)> = Vec::with_capacity(chain.len());
    engine.span_logits(&whole, &mut |first, logits| {
        for (i, row) in logits.chunks_exact(vocab).enumerate() {
            if first + i + 1 >= at && first + i + 1 < whole.len() {
                let (ids, top_logits) = top(row);
                targets.push((ids, target_distribution(&top_logits, TEMPERATURE, TOP_P)));
            }
        }
        Ok(())
    })?;
    let outside = chain.iter().zip(&targets).filter(|(c, (ids, p))| Distribution::new(ids, p).prob(**c as i32) <= 0.0).count();
    let taps = engine.tapped_attention_inputs(&whole, layers)?;
    let mut rows = Vec::new();
    for anchor in (0..chain.len() - WINDOW).step_by(stride.max(1)) {
        let position = at + anchor;
        let first = position.saturating_sub(DRAFTER_WINDOW);
        let window = &taps.rows[first * taps.width..position * taps.width];
        let proposal = engine.dflash2_proposal_from_taps(window, first as u64, chain[anchor])?;
        let recorded: Vec<i32> = chain[anchor + 1..=anchor + WINDOW].iter().map(|&t| t as i32).collect();
        // Draft i's target: the distribution chain token anchor + i was drawn from.
        let column_targets: Vec<Distribution<'_>> =
            (1..=WINDOW).map(|i| Distribution::new(&targets[anchor + i].0, &targets[anchor + i].1)).collect();
        let fixed = fixed_draft_tokens(&recorded, &proposal.drafts, &column_targets);
        let columns: Vec<Column<'_>> = (0..WINDOW)
            .map(|s| Column {
                target: column_targets[s],
                candidates: &proposal.candidate_ids[s * TOP_K..(s + 1) * TOP_K],
                scores: &proposal.scores[s * TOP_K * TOP_K..(s + 1) * TOP_K * TOP_K],
            })
            .collect();
        let sampled = TEMPERATURES.iter().map(|&f| sampled_draft_tokens(&recorded, &columns, f * TEMPERATURE, DRAFTER_TOP_P)).collect();
        rows.push((anchor, fixed, sampled));
    }
    Ok(Priced { name: name.to_string(), rows, outside })
}

fn mean(values: impl Iterator<Item = f64>) -> f64 {
    let (sum, n) = values.fold((0.0, 0usize), |(s, n), v| (s + v, n + 1));
    if n == 0 { f64::NAN } else { sum / n as f64 }
}

/// The pooled tokens a round of the fixed draft and of the sampled draft at
/// `TEMPERATURES[t]` over `texts` (each anchor once), and the gain.
fn pooled(texts: &[&Priced], t: usize) -> (f64, f64, f64) {
    let fixed = mean(texts.iter().flat_map(|p| p.rows.iter().map(|r| r.1)));
    let sampled = mean(texts.iter().flat_map(|p| p.rows.iter().map(|r| r.2[t])));
    (fixed, sampled, sampled / fixed - 1.0)
}

/// The gain's 95% interval over 2,000 resamples of whole texts.
fn interval(priced: &[Priced], t: usize) -> (f64, f64) {
    let mut state = 0x817_u64;
    let mut next = |n: usize| {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) % n as u64) as usize
    };
    let mut gains: Vec<f64> = (0..2000)
        .map(|_| {
            let pick: Vec<&Priced> = (0..priced.len()).map(|_| &priced[next(priced.len())]).collect();
            pooled(&pick, t).2
        })
        .collect();
    gains.sort_by(f64::total_cmp);
    (gains[50], gains[1949])
}

fn run(texts: &Path, out: &Path, tokens: usize, stride: usize) -> Result<(), String> {
    let dir = std::env::var_os("IGNIS_QWEN4_DIR").map_or_else(|| PathBuf::from(QWEN4_DIR), PathBuf::from);
    let main_path = artifact_in(&dir);
    let main = Reader::open(&main_path).map_err(|e| e.to_string())?;
    let target = FlashNextGeometry::of(&main).map_err(|e| e.to_string())?;
    let drafter = dflash2::open(&main_path, &main, &target).map_err(|e| e.to_string())?;
    let layers = drafter.companion.tapped_layers(&drafter.geometry);
    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(texts.join("manifest.json")).map_err(|e| format!("read {}: {e}", texts.display()))?)
            .map_err(|e| e.to_string())?;
    let names: Vec<String> =
        manifest["texts"].as_array().ok_or("the texts' manifest lists no texts")?.iter().filter_map(|t| t["name"].as_str().map(str::to_owned)).collect();
    let mut all = Vec::new();
    for name in &names {
        all.push((name.clone(), read_u32s(&texts.join(format!("{name}.tokens.u32")))?));
    }
    let longest = all.iter().map(|(_, t)| t.len()).max().ok_or("no text")? + tokens;
    let speculation = FlashNextSpeculation::new(SpeculativeBackend::Dflash2, WINDOW as u32, 0)?;
    let options = EngineOptions {
        prefill_chunk_tokens: 2048,
        max_context_tokens: (longest as u32).next_multiple_of(2048),
        decode_lanes: 1,
        speculation: Some(speculation),
        ..EngineOptions::default()
    };
    let mut engine = FlashNextEngine::load_artifact(&main_path, options)?;
    fs::create_dir_all(out).map_err(|e| format!("create {}: {e}", out.display()))?;
    let mut priced = Vec::new();
    for (i, (name, text)) in all.iter().enumerate() {
        let started = std::time::Instant::now();
        let p = price_text(&mut engine, &layers, name, text, tokens, stride, 817 + i as u64)?;
        let csv: String = std::iter::once(format!("anchor,fixed,{}\n", TEMPERATURES.map(|f| format!("sampled_{f}")).join(",")))
            .chain(p.rows.iter().map(|(a, f, s)| format!("{a},{f:.6},{}\n", s.iter().map(|v| format!("{v:.6}")).collect::<Vec<_>>().join(","))))
            .collect();
        fs::write(out.join(format!("{name}.csv")), csv).map_err(|e| e.to_string())?;
        let (fixed, sampled, gain) = pooled(&[&p], 0);
        eprintln!(
            "{name}: {} anchors, fixed {fixed:.3}, sampled {sampled:.3} ({:+.1}%), {} chain tokens outside the support, {:.0} s",
            p.rows.len(),
            100.0 * gain,
            p.outside,
            started.elapsed().as_secs_f64()
        );
        priced.push(p);
    }
    let every: Vec<&Priced> = priced.iter().collect();
    let mut summary = Vec::new();
    for (t, &factor) in TEMPERATURES.iter().enumerate() {
        let (fixed, sampled, gain) = pooled(&every, t);
        let (low, high) = interval(&priced, t);
        println!(
            "drafter temperature {factor} x the request's: fixed draft {fixed:.3}, sampled draft {sampled:.3} tokens a round, {:+.1}% (95% over texts {:+.1}% to {:+.1}%)",
            100.0 * gain,
            100.0 * low,
            100.0 * high
        );
        summary.push(serde_json::json!({"drafter_temperature_factor": factor, "fixed": fixed, "sampled": sampled, "gain": gain, "interval": [low, high]}));
    }
    let texts_json: Vec<serde_json::Value> = priced
        .iter()
        .map(|p| {
            let (fixed, sampled, gain) = pooled(&[p], 0);
            serde_json::json!({"name": p.name, "anchors": p.rows.len(), "fixed": fixed, "sampled": sampled, "gain": gain, "outside": p.outside})
        })
        .collect();
    let json = serde_json::json!({
        "what": "tokens a DFlash2 round commits in expectation at temperature 1 (top_p 0.95, top_k 20), fixed draft against sampled draft, along chains the target sampled (GitHub #817)",
        "main": {"model_id": main.identity().model_id, "weights_id": main.identity().weights_id},
        "drafter": {"model_id": drafter.reader.identity().model_id, "weights_id": drafter.reader.identity().weights_id},
        "tokens": tokens, "stride": stride, "drafter_top_p": DRAFTER_TOP_P,
        "pooled": summary, "texts": texts_json,
    });
    fs::write(out.join("summary.json"), serde_json::to_string_pretty(&json).unwrap()).map_err(|e| e.to_string())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let value = |key: &str, default: usize| -> usize {
        args.iter().position(|a| a == key).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
    };
    let (Some(texts), Some(out)) = (args.first(), args.get(1)) else {
        eprintln!("usage: qwen4_dflash2_sampled_price <texts-dir> <out-dir> [--tokens 1024] [--stride 1]");
        std::process::exit(2);
    };
    if let Err(e) = run(Path::new(texts), Path::new(out), value("--tokens", 1024), value("--stride", 1)) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
