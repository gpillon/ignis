//! Does Qwen4-35B-A3B's program keep the scores a held request's draw came
//! from, and repair a miss from them? (GitHub #1006, spec #997.)
//!
//! Check-first decoding checks each draw against a grammar on the host and,
//! on a **miss**, asks the leaf to draw that position again restricted to
//! what the grammar allows (`StepLeaf::repair`, `ignis_program_repair`). The
//! scores live on the device, so only the card can check it. At the leaf
//! seam, greedy, on a load with the MTP head -- a held lane's round with no
//! host cut is plain, without drafts (the host cut's own test is
//! `qwen4_verify_cut_gpu.rs`) -- each part pins:
//!
//! 1. **The prefill's draw** (a held request's prompt keeps its draw's
//!    scores, `keeps_scores`): a repair is the masked argmax of the logits the
//!    same call read out, under a mask near the top of the distribution and
//!    under a sparse one far below it; the second repair reads the scores the
//!    draw read, not the first repair's token; the next round consumes the
//!    repaired token.
//! 2. **A plain round's draw**: repairing a free draw to a set is drawing
//!    under that set -- the control is the same sequence, its prefill's draw
//!    pinned to the subject's repaired token, drawing its round under the
//!    set as a short permitted set (the leaf's own masked draw, from scores
//!    bit for bit the subject's: a graph replays what eager computes,
//!    `crates/core/tests/flash_next_forward_gpu.rs`). The next round consumes
//!    the repaired token.
//! 3. **Each lane's own column**: after a round of two lanes, each lane's
//!    repair under a mask of both lanes' draws gives back its own draw.
//! 4. **Under a temperature** a repair never leaves its mask, and eight
//!    seeds draw more than one token: a sampler, not an argmax.
//! 5. **The refusals, never served from other scores**: a draw whose column
//!    a later round wrote over, a prefill that kept no scores (a request with
//!    no grammar, whose prefill makes no copy), a verify round's draw, and a
//!    prefill's kept scores after a verify round, which writes every column.
//!
//! Machine-local: the trellis artifact in the directory `IGNIS_QWEN4_DIR`
//! names, or under `IGNIS_TEST_QWEN4_EXPERTS=nvfp4` the NVFP4 file in
//! `IGNIS_QWEN4_NVFP4_DIR`'s. Explicit GPU profile (ADR 0006): outside
//! `IGNIS_GPU_PROFILE=1` a missing artifact or GPU is a skip, under it a
//! failure.

#![cfg(feature = "cuda")]

use std::collections::BTreeSet;

use ignis_core::constrained::PermittedMask;
use ignis_core::flash_next::{qwen4_test_artifact, qwen4_test_options, EngineOptions};
use ignis_core::gpu_profile;
use ignis_core::speculation::{FlashNextSpeculation, SpeculativeBackend};
use ignis_core::{DecodeParams, TokenId};
use ignis_runtime::{DecodeLane, FlashNextLeaf, FlashNextModel, FlashNextSequence, LaneRun, StepLeaf};

const MAX_CONTEXT: u32 = 4096;
const PROMPT: usize = 300;
const DRAFTS: u32 = 2;

fn leaf() -> Option<FlashNextLeaf> {
    let path = qwen4_test_artifact();
    if !path.exists() {
        gpu_profile::skip_or_fail(&format!("no Qwen4-35B-A3B artifact at {}", path.display()));
        return None;
    }
    let options = qwen4_test_options(EngineOptions {
        max_context_tokens: MAX_CONTEXT,
        // Every expert on the card, as the model is served: 14 GiB holds trellis's, and
        // qwen4_test_options raises it to NVFP4's.
        expert_cache_bytes: 14 << 30,
        // A verify round's rows past the eight lanes' columns: 4 lanes of 3 columns.
        decode_lanes: 4,
        speculation: Some(FlashNextSpeculation::new(SpeculativeBackend::Mtp, DRAFTS, 0).expect("valid")),
        ..EngineOptions::default()
    });
    match FlashNextLeaf::open(&path, options) {
        Ok(leaf) => Some(leaf),
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("open the Qwen4-35B-A3B leaf: {e}"));
            None
        }
    }
}

/// Deterministic ordinary token ids (the low vocabulary is text).
fn text(salt: u32) -> Vec<TokenId> {
    (0..PROMPT as u32).map(|i| 1000 + (i * 7919 + salt * 104_729) % 60_000).collect()
}

fn hot(seed: u64) -> DecodeParams {
    DecodeParams { temperature: 2.0, seed, ..DecodeParams::default() }
}

/// The host's masked argmax over a readout: the highest permitted logit, the
/// lower id on a tie -- the sampler's own greedy rule.
fn masked_argmax(logits: &[f32], mask: &PermittedMask) -> TokenId {
    let mut best: Option<TokenId> = None;
    for id in mask.ids() {
        if best.is_none_or(|b| logits[id as usize] > logits[b as usize]) {
            best = Some(id);
        }
    }
    best.expect("a mask permits a token")
}

/// The readout's ids, best first, the lower id on a tie.
fn ranked(logits: &[f32]) -> Vec<TokenId> {
    let mut ids: Vec<TokenId> = (0..logits.len() as TokenId).collect();
    ids.sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]).then(a.cmp(&b)));
    ids
}

struct Session<'a> {
    leaf: &'a FlashNextLeaf,
    model: &'a FlashNextModel,
    vocab: u32,
}

impl Session<'_> {
    fn mask(&self, ids: &[TokenId]) -> PermittedMask {
        PermittedMask::from_ids(self.vocab, ids).unwrap_or_else(|e| panic!("mask: {e}"))
    }

    /// A fresh sequence with `prompt` prefilled: a held request's when
    /// `keeps_scores`, its draw under `params` and `permitted`. Returns it
    /// and the logits its draw was made from.
    fn prefill(
        &self,
        prompt: &[TokenId],
        keeps_scores: bool,
        params: DecodeParams,
        permitted: &[TokenId],
    ) -> (FlashNextSequence, Vec<f32>) {
        let mut sequence = self.leaf.allocate_sequence(self.model, MAX_CONTEXT).expect("a free lane");
        let mut logits = vec![0f32; self.vocab as usize];
        self.leaf
            .prefill(self.model, &mut sequence, prompt, 0, 0, None, false, keeps_scores, params, permitted, None, Some(&mut logits), None)
            .unwrap_or_else(|code| panic!("prefill: leaf code {code}"));
        (sequence, logits)
    }

    fn pending(&self, sequence: &FlashNextSequence) -> TokenId {
        self.leaf.pending_token(sequence).expect("a pending token")
    }

    /// One round over `sequences`: held lanes (each with its permitted set)
    /// run a plain round for every lane; with none held, a verify round.
    fn round(&self, sequences: &mut [&mut FlashNextSequence], held: bool, permitted: &[&[TokenId]]) -> Vec<LaneRun> {
        let lanes: Vec<DecodeLane<'_>> = (0..sequences.len())
            .map(|i| DecodeLane {
                params: DecodeParams::default(),
                remaining_tokens: 64,
                stop_ids: &[],
                permitted: permitted.get(i).copied().unwrap_or(&[]),
                reasoning_close: None,
                checked: held,
            })
            .collect();
        self.leaf.decode(self.model, sequences, &lanes).unwrap_or_else(|code| panic!("round: leaf code {code}"))
    }

    fn repair(&self, sequence: &mut FlashNextSequence, params: DecodeParams, ids: &[TokenId]) -> Result<TokenId, i32> {
        self.leaf.repair(self.model, sequence, params, &self.mask(ids))
    }
}

#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifact"]
fn a_held_draw_is_repaired_from_the_scores_its_call_kept_on_a_plain_round_and_after_a_prefill() {
    let Some(leaf) = leaf() else {
        return;
    };
    let model = leaf.load_model().unwrap_or_else(|code| panic!("model load: leaf code {code}"));
    let s = Session { leaf: &leaf, model: &model, vocab: leaf.vocab(&model) };
    let greedy = DecodeParams::default();
    let prompt = text(1);

    // 1. The prefill's draw.
    let (mut subject, row) = s.prefill(&prompt, true, greedy, &[]);
    let order = ranked(&row);
    assert_eq!(s.pending(&subject), order[0], "a greedy draw is the readout's argmax");
    let near = [order[1], order[2], order[9]];
    let expected = masked_argmax(&row, &s.mask(&near));
    assert_eq!(s.repair(&mut subject, greedy, &near), Ok(expected), "near the top, the draw left out");
    let far = [order[5_000], order[100_000], 7];
    let repaired = masked_argmax(&row, &s.mask(&far));
    assert_eq!(
        s.repair(&mut subject, greedy, &far),
        Ok(repaired),
        "a second repair reads the scores the draw read, not the first repair's token"
    );
    assert_eq!(s.pending(&subject), repaired);

    // 2. A plain round's draw, against the leaf's own draw under the set: two
    // controls stand where the subject stands, its prefill's draw pinned to
    // the repaired token; the first's round shows the draw the subject's will
    // make, the second's draws under a set that leaves it out. Both run before
    // the subject's round, whose draw a repair must follow.
    let control = |set: &[TokenId]| {
        let (mut twin, _) = s.prefill(&prompt, false, greedy, &[repaired]);
        assert_eq!(s.pending(&twin), repaired, "the control's draw pinned to the subject's repaired token");
        let run = s.round(&mut [&mut twin], true, &[set]);
        assert_eq!(run[0].tokens, vec![repaired]);
        let drawn = s.pending(&twin);
        leaf.release_sequence(&model, twin);
        drawn
    };
    let free_draw = control(&[]);
    let set: Vec<TokenId> = order.iter().copied().filter(|&id| id != free_draw).take(24).collect();
    let under_the_set = control(&set);
    assert!(set.contains(&under_the_set));
    let run = s.round(&mut [&mut subject], true, &[]);
    assert_eq!(run[0].tokens, vec![repaired], "the first round consumes the prefill's repaired token");
    assert!(run[0].spec.is_none(), "a held lane's round with no host cut is plain: {:?}", run[0].spec);
    assert_eq!(s.pending(&subject), free_draw, "the subject's round draws what the first control's drew");
    let repaired = s.repair(&mut subject, greedy, &set).expect("a plain round's draw keeps its scores");
    assert_eq!(repaired, under_the_set, "repairing the free draw to the set is drawing under the set");
    let run = s.round(&mut [&mut subject], true, &[]);
    assert_eq!(run[0].tokens, vec![repaired], "the next round consumes the repaired token");

    // 3. Each lane's own column: the subject in lane 0, a neighbour in lane 1.
    let (mut neighbour, _) = s.prefill(&text(2), false, greedy, &[]);
    s.round(&mut [&mut subject, &mut neighbour], true, &[]);
    let draws = [s.pending(&subject), s.pending(&neighbour)];
    assert_ne!(draws[0], draws[1], "the two lanes' draws differ, so a mask of both tells their columns apart");
    assert_eq!(s.repair(&mut subject, greedy, &draws), Ok(draws[0]), "lane 0 reads its own column");
    assert_eq!(s.repair(&mut neighbour, greedy, &draws), Ok(draws[1]), "lane 1 reads its own column");

    // 5a. A round of the neighbour alone writes lane 0's column over.
    s.round(&mut [&mut neighbour], true, &[]);
    assert!(s.repair(&mut subject, greedy, &draws).is_err(), "the subject's column was written over");
    assert_eq!(s.pending(&subject), draws[0], "a refused repair leaves the draw as it was");
    let own = s.pending(&neighbour);
    assert_eq!(s.repair(&mut neighbour, greedy, &[own]), Ok(own), "the round's own draw is repaired");
    leaf.release_sequence(&model, neighbour);
    leaf.release_sequence(&model, subject);

    // 5b. A prefill that kept no scores.
    let (mut free, _) = s.prefill(&text(3), false, greedy, &[]);
    let own = s.pending(&free);
    assert!(s.repair(&mut free, greedy, &[own]).is_err(), "a request with no grammar kept none");

    // 5c. A verify round's draw, and 5d. a prefill's kept scores after a verify round.
    let (mut held, _) = s.prefill(&text(4), true, greedy, &[]);
    let run = s.round(&mut [&mut free], false, &[]);
    assert!(run[0].spec.is_some(), "a free lane's round verifies its drafts on this load");
    let own = s.pending(&free);
    assert!(s.repair(&mut free, greedy, &[own]).is_err(), "a verify round's draw keeps no scores");
    let own = s.pending(&held);
    assert!(s.repair(&mut held, greedy, &[own]).is_err(), "a verify round writes every column over");
    leaf.release_sequence(&model, free);
    leaf.release_sequence(&model, held);

    // 4. Under a temperature, a repair stays in its mask and is drawn.
    let hot_prompt = text(5);
    let (mut sampled, row) = s.prefill(&hot_prompt, true, hot(1), &[]);
    let order = ranked(&row);
    let drawn = s.pending(&sampled);
    let mask: Vec<TokenId> = order.iter().copied().filter(|&id| id != drawn).take(8).collect();
    let mut tokens = BTreeSet::new();
    for seed in 0..8u64 {
        let token = s.repair(&mut sampled, hot(seed), &mask).unwrap_or_else(|code| panic!("seed {seed}: leaf code {code}"));
        assert!(mask.contains(&token), "seed {seed}: {token} is outside the mask");
        tokens.insert(token);
    }
    assert!(tokens.len() > 1, "eight seeds drew one token, {tokens:?}: an argmax, not a sampler");

    leaf.release_sequence(&model, sampled);
    leaf.release_model(model);
}
