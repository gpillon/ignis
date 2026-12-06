//! GitHub #817: the sampled draft priced offline on a model that does not
//! run it, from the target's and the drafter's distributions along a chain
//! the target sampled, as #574's study priced it on the 27B before it was
//! built (`examples/qwen4_dflash2_sampled_price.rs` runs it on
//! Qwen4-35B-A3B).
//!
//! Along a recorded chain `r` drawn from the target's sampling distributions
//! `p_i`, the tokens a round commits in expectation are estimated without
//! the paths the chain did not take (a Rao-Blackwellized estimate, unbiased
//! over the chains the target samples):
//!
//! ```text
//! 1 + sum_i prod_{j<i} a_j * m_i
//! ```
//!
//! with `m_i` the probability that column `i`'s draft is taken and `a_j` the
//! probability that column `j`'s was, given the chain's token there. Under
//! the **fixed draft** `x` (the selector walk's, taken when the target's own
//! draw is it) `m_i = p_i(x_i)` and `a_j = 1[r_j = x_j]`. Under the
//! **sampled draft** (the drafter draws from q, the accept takes the draft
//! with probability `min(1, p/q)`), `m_i = sum_x min(p_i(x), q_i(x))` and
//! `a_j = min(1, q_j(r_j) / p_j(r_j))`, q being the drafter distribution of
//! the selector's scores after the chain's token at the column before
//! ([`super::drafter_distribution`]).

use super::{drafter_distribution, Distribution};
use crate::dflash2_geometry::SELECTOR_TOP_K as TOP_K;

/// The target's sampling distribution over its top logits in descending
/// order, as its sampler draws: the logits over `temperature`, the smallest
/// prefix whose share of their mass reaches `top_p` (inclusive), renormalized;
/// 0 past it.
pub fn target_distribution(top_logits: &[f32], temperature: f32, top_p: f32) -> Vec<f32> {
    let Some(&top) = top_logits.first() else { return Vec::new() };
    let weights: Vec<f64> = top_logits.iter().map(|&l| ((f64::from(l) - f64::from(top)) / f64::from(temperature)).exp()).collect();
    let total: f64 = weights.iter().sum();
    let mut cum = 0.0;
    let kept = weights
        .iter()
        .position(|w| {
            cum += w;
            cum >= f64::from(top_p) * total
        })
        .map_or(weights.len(), |i| i + 1);
    let mass: f64 = weights[..kept].iter().sum();
    weights.iter().enumerate().map(|(i, w)| if i < kept { (w / mass) as f32 } else { 0.0 }).collect()
}

/// A draft column as the price reads it: the target's sampling distribution
/// at it, the drafter's 16 candidates, and the selector's transition scores
/// `[pred][succ]` after the column before's candidates (`Dflash2Proposal`'s).
pub struct Column<'a> {
    pub target: Distribution<'a>,
    pub candidates: &'a [i32],
    pub scores: &'a [f32],
}

/// The tokens a round commits in expectation under the fixed draft `drafts`
/// along the recorded `chain` (the target's tokens after the anchor), each
/// column's target distribution in `targets`.
pub fn fixed_draft_tokens(chain: &[i32], drafts: &[i32], targets: &[Distribution<'_>]) -> f64 {
    let (mut tokens, mut reached) = (1.0, 1.0);
    for ((&draft, &token), target) in drafts.iter().zip(chain).zip(targets) {
        tokens += reached * f64::from(target.prob(draft));
        reached *= f64::from(u8::from(token == draft));
    }
    tokens
}

/// The tokens a round commits in expectation under the sampled draft along
/// the recorded `chain`, the drafter drawing at `drafter_temperature` cut by
/// `drafter_top_p`.
pub fn sampled_draft_tokens(chain: &[i32], columns: &[Column<'_>], drafter_temperature: f32, drafter_top_p: f32) -> f64 {
    let (mut tokens, mut reached, mut pred) = (1.0, 1.0, 0usize);
    for (&token, column) in chain.iter().zip(columns) {
        let q = drafter_distribution(&column.scores[pred * TOP_K..(pred + 1) * TOP_K], drafter_temperature, drafter_top_p);
        let drafter = Distribution::new(column.candidates, &q);
        let overlap: f64 = column.candidates.iter().zip(&q).map(|(&id, &qi)| f64::from(qi.min(column.target.prob(id)))).sum();
        tokens += reached * overlap;
        let (p, q) = (f64::from(column.target.prob(token)), f64::from(drafter.prob(token)));
        reached *= if p > 0.0 { (q / p).min(1.0) } else { 0.0 };
        // A chain token outside the candidates ends what is reached: its
        // successor row is never read.
        pred = column.candidates.iter().position(|&id| id == token).unwrap_or(0);
    }
    tokens
}
