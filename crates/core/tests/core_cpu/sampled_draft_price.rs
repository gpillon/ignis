//! GitHub #817: the sampled draft priced offline on a chain the target
//! sampled, without building it (`ignis_core::sampled_draft::price`): the
//! target's sampling distribution over its top logits, and the tokens a
//! round commits in expectation under the fixed draft and under the sampled
//! draft along the recorded chain. Every expected value is worked by hand
//! below, and the sampled draft's estimate, averaged over the chains the
//! target samples, is its exact expectation.

use ignis_core::dflash2_readout::TOP_K;
use ignis_core::sampled_draft::price::{fixed_draft_tokens, sampled_draft_tokens, target_distribution, Column};
use ignis_core::sampled_draft::Distribution;

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-5
}

#[test]
fn the_target_samples_from_its_top_logits_by_temperature_then_inclusive_top_p() {
    // e^0, e^-1, e^-2 over 1.5032: 0.665, 0.245, 0.090; the running share
    // passes 0.95 only at the third, and 0.9 at the second.
    let p = target_distribution(&[2.0, 1.0, 0.0], 1.0, 0.95);
    assert!(p.iter().zip([0.665_241, 0.244_728, 0.090_031]).all(|(&a, b)| close(f64::from(a), b)), "{p:?}");
    let p = target_distribution(&[2.0, 1.0, 0.0], 1.0, 0.9);
    assert!(p.iter().zip([0.731_059, 0.268_941, 0.0]).all(|(&a, b)| close(f64::from(a), b)), "{p:?}");
    // At temperature 0.5 the logits double: 0.867 and 0.984 of the mass.
    let p = target_distribution(&[2.0, 1.0, 0.0], 0.5, 0.95);
    assert!(p.iter().zip([0.880_797, 0.119_203, 0.0]).all(|(&a, b)| close(f64::from(a), b)), "{p:?}");
}

const P1_IDS: [i32; 2] = [5, 9];
const P1: [f32; 2] = [0.8, 0.2];
const P2_IDS: [i32; 2] = [6, 7];
const P2: [f32; 2] = [0.75, 0.25];

#[test]
fn the_fixed_draft_is_taken_with_the_targets_probability_of_it_while_the_chain_agrees() {
    let targets = [Distribution::new(&P1_IDS, &P1), Distribution::new(&P2_IDS, &P2)];
    // The anchor's token, then 0.8 for draft 5, and the chain went on with 5,
    // so 0.25 or 0.75 for the second draft.
    assert!(close(fixed_draft_tokens(&[5, 6], &[5, 7], &targets), 2.05));
    assert!(close(fixed_draft_tokens(&[5, 6], &[5, 6], &targets), 2.55));
    // The chain left draft 9 at the first column: nothing past it counts.
    assert!(close(fixed_draft_tokens(&[5, 6], &[9, 6], &targets), 1.2));
}

/// Column 1's candidates 5 and 9, equally scored after the anchor; column 2's
/// 6 after candidate 5 and 7 after candidate 9, each alone.
fn columns() -> (Vec<i32>, Vec<f32>, Vec<i32>, Vec<f32>) {
    let mut first_ids: Vec<i32> = (100..100 + TOP_K as i32).collect();
    first_ids[..2].copy_from_slice(&[5, 9]);
    let mut first_scores = vec![-1e9f32; TOP_K * TOP_K];
    for pred in 0..TOP_K {
        first_scores[pred * TOP_K] = 0.5f32.ln();
        first_scores[pred * TOP_K + 1] = 0.5f32.ln();
    }
    let mut second_ids: Vec<i32> = (200..200 + TOP_K as i32).collect();
    second_ids[..2].copy_from_slice(&[6, 7]);
    let mut second_scores = vec![-1e9f32; TOP_K * TOP_K];
    second_scores[0] = 0.0;
    second_scores[TOP_K + 1] = 0.0;
    (first_ids, first_scores, second_ids, second_scores)
}

#[test]
fn the_sampled_draft_takes_the_overlap_of_the_two_distributions_along_the_chain() {
    let (first_ids, first_scores, second_ids, second_scores) = columns();
    let column = |target, candidates, scores| Column { target, candidates, scores };
    let cols = [
        column(Distribution::new(&P1_IDS, &P1), &first_ids[..], &first_scores[..]),
        column(Distribution::new(&P2_IDS, &P2), &second_ids[..], &second_scores[..]),
    ];
    // q1 = {5: 0.5, 9: 0.5} overlaps p1 by 0.7. The chain's 5 is the
    // drafter's with 0.5 / 0.8 of its probability; after 5 the drafter
    // proposes 6 alone, which p2 takes with 0.75: 1 + 0.7 + 0.625 x 0.75.
    let after_5 = sampled_draft_tokens(&[5, 6], &cols, 1.0, 1.0);
    assert!(close(after_5, 2.168_75), "{after_5}");
    // The chain's 9 is the drafter's whenever the target's is (0.5 > 0.2),
    // and after it the drafter proposes 7, which p2 takes with 0.25.
    let after_9 = sampled_draft_tokens(&[9, 6], &cols, 1.0, 1.0);
    assert!(close(after_9, 1.95), "{after_9}");
    // Over the chains the target samples, the exact expectation of the
    // coupling: 1 + 0.7 + (min(0.8, 0.5) x 0.75 + min(0.2, 0.5) x 0.25).
    assert!(close(0.8 * after_5 + 0.2 * after_9, 2.125));
    // At a drafter temperature of 0 the sampled draft is the fixed one.
    let targets = [Distribution::new(&P1_IDS, &P1), Distribution::new(&P2_IDS, &P2)];
    assert!(close(sampled_draft_tokens(&[5, 6], &cols, 0.0, 1.0), fixed_draft_tokens(&[5, 6], &[5, 6], &targets)));
}
