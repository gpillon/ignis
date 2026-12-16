//! GitHub #976: Qwen4-35B-A3B's MTP head draws its drafts from its own
//! distribution on lanes that sample (ADR 0090), through the captured verify
//! round of the real model:
//!
//! - **Greedy lanes are the fixed draft's**: alone and two at once, a load
//!   under the sampled draft writes the tokens, makes the drafts and states
//!   the chances a load under the fixed draft does.
//! - **The text is the target's**: at temperature 1, top-p 0.95 and top-k 20,
//!   every token written lies in the support of the distribution the round's
//!   own logits give its column, and over the run the tokens are the target's
//!   first choice as often as that distribution says, and as surprising as its
//!   entropy says, within four standard deviations (each token's deviation has
//!   mean 0 given the text before it, so the sums are martingales). Under the
//!   sampled draft's length rule, which leaves drafts out of rounds, alone and
//!   two at once.
//! - **A seed's text is the same on two runs of a load.**
//!
//! Machine-local: the file `qwen4_test_artifact` names (`IGNIS_TEST_QWEN4_EXPERTS=nvfp4`
//! for the NVFP4 one), its MTP head and `references/g1_qwen4_35b_a3b.json` in the
//! directory `IGNIS_QWEN4_DIR` names, on the owner's machine only, so CI cannot
//! have them. Explicit GPU profile (ADR 0006): outside
//! `IGNIS_GPU_PROFILE=1` a missing artifact or GPU is a skip, under it a
//! failure.

#![cfg(feature = "cuda")]

use std::path::Path;

use ignis_artifact::flash_next::FlashNextGeometry;
use ignis_artifact::Reader;
use ignis_core::draft_vocab::DraftVocab;
use ignis_core::flash_next::{qwen4_dir, qwen4_test_artifact, qwen4_test_options, EngineOptions, FlashNextEngine, RoundLogits};
use ignis_core::gpu_profile;
use ignis_core::sampled_draft::price::target_distribution;
use ignis_core::speculation::{DraftLength, FlashNextSpeculation, SpeculativeBackend};
use ignis_core::step::SamplingParams;
use ignis_core::{DraftRule, DrafterSampling};

const TOP_K: usize = 20;
const TOP_P: f32 = 0.95;
const GREEDY_TOKENS: usize = 96;
const SAMPLED_TOKENS: usize = 640;

fn load(path: &Path, rule: DraftRule) -> FlashNextEngine {
    let main = Reader::open(path).expect("open the artifact");
    let vocab = FlashNextGeometry::of(&main).expect("its geometry").vocab as u32;
    let list = DraftVocab::of_model(&main.identity().model_id, vocab).expect("its draft vocabulary");
    assert!(list.is_some(), "the model has a draft vocabulary");
    let speculation = FlashNextSpeculation::new(SpeculativeBackend::Mtp, 7, 0)
        .unwrap()
        .with_draft_vocab(list)
        .with_draft_length(DraftLength::new(200))
        .with_chain_step_cost(200)
        .with_draft_rule(rule, DrafterSampling::default());
    let options = EngineOptions { max_context_tokens: 4096, decode_lanes: 2, speculation: Some(speculation), ..EngineOptions::default() };
    FlashNextEngine::load_artifact(path, qwen4_test_options(options)).unwrap_or_else(|e| panic!("load under {rule:?}: {e}"))
}

fn prompts(dir: &Path) -> Option<Vec<Vec<u32>>> {
    let path = dir.join("references").join("g1_qwen4_35b_a3b.json");
    let Ok(text) = std::fs::read_to_string(&path) else {
        gpu_profile::skip_or_fail(&format!("no prompts at {}", path.display()));
        return None;
    };
    let json: serde_json::Value = serde_json::from_str(&text).expect("the references");
    let ids = |p: &serde_json::Value| p["prompt_token_ids"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect();
    Some(json["prompts"].as_array().unwrap().iter().take(2).map(ids).collect())
}

/// A row's target distribution: its ids, best first, and their probabilities.
fn target(row: &[u16]) -> (Vec<i32>, Vec<f32>) {
    let mut best: Vec<(f32, i32)> = Vec::with_capacity(TOP_K + 1);
    for (id, &bits) in row.iter().enumerate() {
        let v = f32::from_bits(u32::from(bits) << 16);
        if best.len() == TOP_K && v <= best[TOP_K - 1].0 {
            continue;
        }
        let at = best.iter().position(|b| v > b.0).unwrap_or(best.len());
        best.insert(at, (v, id as i32));
        best.truncate(TOP_K);
    }
    let logits: Vec<f32> = best.iter().map(|b| b.0).collect();
    (best.iter().map(|b| b.1).collect(), target_distribution(&logits, 1.0, TOP_P))
}

struct Written {
    tokens: Vec<Vec<u32>>,
    tokens_a_round: f64,
}

/// Samples from `prompts` and holds every token a round drew to the
/// distribution its logits gave the column.
fn sampled(engine: &FlashNextEngine, prompts: &[Vec<u32>], seed: u64, what: &str) -> Written {
    let vocab = engine.vocab();
    let sampling = SamplingParams { temperature: 1.0, top_k: TOP_K as i32, top_p: TOP_P, seed, ..SamplingParams::greedy() };
    // Round by round: its lanes, and each lane's columns' distributions.
    let mut read: Vec<(Vec<usize>, Vec<Vec<(Vec<i32>, Vec<f32>)>>)> = Vec::new();
    let run = engine
        .generate_speculative_sampling_with_logits(prompts, SAMPLED_TOKENS, sampling, &mut |round: RoundLogits<'_>| {
            let lanes = round.rows.chunks_exact(round.columns * vocab);
            read.push((round.lanes.to_vec(), lanes.map(|lane| lane.chunks_exact(vocab).map(target).collect()).collect()));
        })
        .unwrap_or_else(|e| panic!("{what}: {e}"));
    let mut at = vec![0usize; prompts.len()];
    let (mut best, mut best_var, mut surprise, mut surprise_var, mut n) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0usize);
    let (mut drafted, mut cut) = (0usize, 0usize);
    for (round, (lanes, rows)) in run.rounds.iter().zip(&read) {
        for ((outcome, &lane), columns) in round.iter().zip(lanes).zip(rows) {
            drafted += usize::from(outcome.extent > 0);
            cut += usize::from(outcome.extent > 0 && outcome.extent < 7);
            for (column, (ids, p)) in columns.iter().take(outcome.committed as usize).enumerate() {
                // Column i's row is the distribution of the token after it.
                let Some(&token) = run.tokens[lane].get(at[lane] + column + 1) else { continue };
                let pt = ids.iter().position(|&id| id == token as i32).map_or(0.0, |i| f64::from(p[i]));
                assert!(pt > 0.0, "{what}: lane {lane} wrote {token} after {} tokens, outside the target's support", at[lane] + column + 1);
                let top = f64::from(p[0]);
                best += f64::from(u8::from(token as i32 == ids[0])) - top;
                best_var += top * (1.0 - top);
                let logs = p.iter().filter(|&&q| q > 0.0).map(|&q| (f64::from(q), -f64::from(q).ln()));
                let (h, h2) = logs.fold((0.0, 0.0), |(h, h2), (q, l)| (h + q * l, h2 + q * l * l));
                surprise += -pt.ln() - h;
                surprise_var += h2 - h * h;
                n += 1;
            }
            at[lane] += outcome.committed as usize;
        }
    }
    let (z_best, z_surprise) = (best / best_var.sqrt(), surprise / surprise_var.sqrt());
    let rounds: usize = run.rounds.iter().map(Vec::len).sum();
    let tokens_a_round = at.iter().sum::<usize>() as f64 / rounds as f64;
    println!("{what}: {n} tokens, {tokens_a_round:.3} a round, {drafted} rounds drafted, {cut} of them cut; first choice {z_best:+.2} sd, surprise {z_surprise:+.2} sd");
    assert!(n > SAMPLED_TOKENS / 2 && cut > 0, "{what}: {n} tokens held, {cut} rounds cut: nothing was shown");
    assert!(z_best.abs() < 4.0 && z_surprise.abs() < 4.0, "{what}: the text left the target's distribution");
    Written { tokens: run.tokens.clone(), tokens_a_round }
}

/// Greedy tokens, drafts and chances, one lane and two.
#[allow(clippy::type_complexity)]
fn greedy(engine: &FlashNextEngine, prompts: &[Vec<u32>]) -> Vec<(Vec<Vec<u32>>, Vec<Vec<Vec<u32>>>, Vec<Vec<Vec<f32>>>)> {
    [1, 2]
        .into_iter()
        .map(|lanes| {
            let run = engine.generate_speculative(&prompts[..lanes], GREEDY_TOKENS, None).expect("greedy rounds");
            (run.tokens.clone(), run.head_drafts.clone(), run.head_chances.clone())
        })
        .collect()
}

#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifact"]
fn a_lane_that_samples_draws_its_drafts_and_writes_the_targets_text() {
    let path = qwen4_test_artifact();
    if !path.exists() {
        gpu_profile::skip_or_fail(&format!("no artifact at {}", path.display()));
        return;
    }
    let Some(prompts) = prompts(&qwen4_dir()) else { return };

    let engine = load(&path, DraftRule::Fixed);
    let fixed = greedy(&engine, &prompts);
    let before = sampled(&engine, &prompts, 1, "the fixed draft, two lanes");
    drop(engine);

    let engine = load(&path, DraftRule::Sampled);
    assert!(greedy(&engine, &prompts) == fixed, "a greedy lane's tokens, drafts or chances moved under the sampled draft");
    let first = sampled(&engine, &prompts, 1, "the sampled draft, two lanes");
    assert_ne!(first.tokens, before.tokens, "the rules' draws are not each other's: the sampled draft did not run");
    sampled(&engine, &prompts[..1], 2, "the sampled draft, a lane alone");
    sampled(&engine, &prompts[1..], 3, "the sampled draft, another alone");
    let again = sampled(&engine, &prompts, 1, "the same seed again");
    assert_eq!(first.tokens, again.tokens, "a seed's text on one load");
    println!("tokens a round, two lanes: {:.3} fixed, {:.3} sampled", before.tokens_a_round, first.tokens_a_round);
}
