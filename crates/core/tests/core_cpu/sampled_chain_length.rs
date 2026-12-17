//! GitHub #976: the sampled draft on Qwen4-35B-A3B's MTP head, whose draft
//! length decides how many of a lane's drawn drafts a round verifies. The
//! text must stay distributed as the target's whatever the length does, and
//! it does only where a draft's stated chance is a function of the drafter's
//! distribution and not of the draft drawn: a draft left out of the round has
//! its column's token drawn from the target, so a length that reads what was
//! drawn at that column picks which drafts get to be taken.
//!
//! A toy target and drafter over three tokens, each distribution a function
//! of the token before, are run through whole rounds in exact arithmetic: every
//! draft the drafter can draw, the length the served rule
//! ([`DraftLength::allot`]) gives it, the accept's verdicts. The joint
//! distribution of the first two tokens written is held to the target's. The
//! same walk with the drawn draft's own probability as its chance is the
//! counter-example, which the test shows to fail.
//!
//! GitHub #986: the head's rounds are priced by their rows, a price that steps
//! up past 8 rows, and the chain stops on the device for the round's lanes
//! together. The same walk runs one lane beside another there.

use ignis_core::speculation::{DraftLength, Proposed, RowCosts};

const P: [[f64; 3]; 3] = [[0.50, 0.30, 0.20], [0.10, 0.60, 0.30], [0.34, 0.33, 0.33]];
const Q: [[f64; 3]; 3] = [[0.70, 0.10, 0.20], [0.30, 0.30, 0.40], [0.05, 0.90, 0.05]];

/// What the accept emits at a column whose draft is `d`: the draft with
/// min(1, p/q), else a token of max(p - q, 0).
fn verdict(p: &[f64; 3], q: &[f64; 3], d: usize) -> (f64, [f64; 3]) {
    let taken = (p[d] / q[d]).min(1.0);
    let left: Vec<f64> = (0..3).map(|x| (p[x] - q[x]).max(0.0)).collect();
    let mass: f64 = left.iter().sum();
    (taken, std::array::from_fn(|x| (1.0 - taken) * left[x] / mass))
}

/// The joint distribution of the first two tokens written after `anchor`,
/// the rounds verifying up to two drafts, `chance(q, d)` a draft's stated
/// chance. After a first round that writes one token, the second is written by
/// rounds of their own, which by induction draw it from `first(x)`.
fn written(anchor: usize, rule: DraftLength, chance: impl Fn(&[f64; 3], usize) -> f64) -> [[f64; 3]; 3] {
    // One token after `at`, by a round of its own (its marginal).
    let first = |at: usize| -> [f64; 3] {
        let mut out = [0.0; 3];
        each_round(at, rule, &chance, |w, t| out[t[0]] += w);
        out
    };
    let mut joint = [[0.0; 3]; 3];
    each_round(anchor, rule, &chance, |w, t| match t {
        [x] => first(*x).iter().enumerate().for_each(|(y, f)| joint[*x][y] += w * f),
        [x, y, ..] => joint[*x][*y] += w,
        [] => unreachable!("a round writes a token"),
    });
    joint
}

/// Every outcome of one round after `at`: its probability and the tokens it
/// writes, its drafts drawn from Q, its length the rule's.
fn each_round(at: usize, rule: DraftLength, chance: &impl Fn(&[f64; 3], usize) -> f64, mut hand: impl FnMut(f64, &[usize])) {
    for d1 in 0..3 {
        for d2 in 0..3 {
            let w = Q[at][d1] * Q[d1][d2];
            let chances = [chance(&Q[at], d1) as f32, chance(&Q[d1], d2) as f32];
            let k = rule.allot(&[Proposed { drafts: 2, chances: &chances, drawn: true }])[0];
            let (taken, refused) = verdict(&P[at], &Q[at], d1);
            (0..3).for_each(|x| hand(w * refused[x], &[x]));
            let w = w * taken;
            if k == 1 {
                (0..3).for_each(|y| hand(w * P[d1][y], &[d1, y]));
                continue;
            }
            let (taken, refused) = verdict(&P[d1], &Q[d1], d2);
            (0..3).for_each(|y| hand(w * refused[y], &[d1, y]));
            (0..3).for_each(|z| hand(w * taken * P[d2][z], &[d1, d2, z]));
        }
    }
}

fn furthest(joint: [[f64; 3]; 3], anchor: usize) -> f64 {
    let off = |x: usize, y: usize| (joint[x][y] - P[anchor][x] * P[x][y]).abs();
    (0..9).map(|i| off(i / 3, i % 3)).fold(0.0, f64::max)
}

/// The chance the leaf states: a root of the drafter's best share.
fn stated(q: &[f64; 3], _drawn: usize) -> f64 {
    q.iter().copied().fold(0.0, f64::max).sqrt()
}

#[test]
fn a_length_that_reads_the_drafters_distribution_leaves_the_text_the_targets() {
    for cost in [0, 75, 200, 350, 500, 700] {
        for anchor in 0..3 {
            let off = furthest(written(anchor, DraftLength::new(cost), stated), anchor);
            assert!(off < 1e-12, "cost {cost}, after {anchor}: {off} off the target");
        }
    }
    // Some of those costs cut some rounds and not others, or nothing was shown.
    let rule = DraftLength::new(500);
    let lengths: Vec<usize> = (0..3)
        .map(|d1| {
            let chances = [stated(&Q[0], 0) as f32, stated(&Q[d1], 0) as f32];
            rule.allot(&[Proposed { drafts: 2, chances: &chances, drawn: true }])[0]
        })
        .collect();
    assert!(lengths.contains(&1) && lengths.contains(&2), "{lengths:?}");
}

#[test]
fn a_length_that_reads_the_draft_drawn_would_not() {
    let biased = (0..3).map(|anchor| furthest(written(anchor, DraftLength::new(350), |q, d| q[d]), anchor)).fold(0.0, f64::max);
    assert!(biased > 0.01, "the counter-example is off by {biased} alone");
}

/// GitHub #986: the chain's stop, `goes_on` of `kernel/src/flash_next/mtp.cu`:
/// whether lanes with these chances so far draft one more.
fn goes_on(rule: DraftLength, lanes: &[&[f32]], width: usize) -> bool {
    let price = rule.price().expect("a price by rows");
    let (n, drafted) = (lanes.len(), lanes[0].len());
    let widest = width.min(rule.rows() as usize / n - 1);
    let mut joint = vec![1.0f32; n];
    let (mut tokens, mut best) = (n as f32, 0.0f32);
    for w in 1..=widest.max(drafted) {
        for (l, chances) in lanes.iter().enumerate() {
            joint[l] *= chances[w.min(drafted) - 1];
            tokens += joint[l];
        }
        let rate = tokens / price.round((n * (w + 1)) as u32, w.max(drafted) as u32 - 1);
        if w <= drafted {
            best = if w == 1 || w <= widest { best.max(rate) } else { best };
        } else if rate > best {
            return true;
        }
    }
    false
}

const WIDTH: usize = 5;

/// How far the first WIDTH + 1 tokens of a lane after `anchor` are from the
/// target's joint distribution, beside a lane that states `beside`: the
/// chain drafts one at a time while the device's rule goes on, the host's
/// keeps what it keeps, and the target writes what the round did not.
fn beside_a_lane(anchor: usize, rule: DraftLength, beside: [f32; WIDTH], drawn: bool) -> f64 {
    fn chain(rule: DraftLength, beside: &[f32; WIDTH], drawn: bool, text: &[usize], chances: &[f32], w: f64, joint: &mut [f64]) {
        let d = chances.len();
        if d == WIDTH || (d > 0 && !goes_on(rule, &[chances, &beside[..d]], WIDTH)) {
            let lanes = [chances, &beside[..d]].map(|chances| Proposed { drafts: d, chances, drawn });
            return verify(text, 1, rule.allot(&lanes)[0], w, joint);
        }
        let q = &Q[text[d]];
        let chances = [chances, &[stated(q, 0) as f32]].concat();
        (0..3).for_each(|x| chain(rule, beside, drawn, &[text, &[x]].concat(), &chances, w * q[x], joint));
    }
    // Column `at` of a round that verifies `keep` drafts of `text`.
    fn verify(text: &[usize], at: usize, keep: usize, w: f64, joint: &mut [f64]) {
        let before = text[at - 1];
        if at > keep {
            return target(&text[..at], w, joint);
        }
        let (taken, refused) = verdict(&P[before], &Q[before], text[at]);
        (0..3).for_each(|x| target(&[&text[..at], &[x]].concat(), w * refused[x], joint));
        verify(text, at + 1, keep, w * taken, joint);
    }
    fn target(text: &[usize], w: f64, joint: &mut [f64]) {
        if text.len() == WIDTH + 2 {
            joint[text[1..].iter().fold(0, |at, x| at * 3 + x)] += w;
        } else if w > 0.0 {
            (0..3).for_each(|x| target(&[text, &[x]].concat(), w * P[text[text.len() - 1]][x], joint));
        }
    }
    let cells = 3usize.pow(WIDTH as u32 + 1);
    let (mut written, mut wanted) = (vec![0.0; cells], vec![0.0; cells]);
    chain(rule, &beside, drawn, &[anchor], &[], 1.0, &mut written);
    target(&[anchor], 1.0, &mut wanted);
    written.iter().zip(&wanted).map(|(a, b)| (a - b).abs()).sum::<f64>() / 2.0
}

/// GitHub #986: two lanes' rounds step up in price past 8 rows (3 drafts), so
/// the best window there can turn on a chance that an earlier draft's draw
/// moved. A lane whose drafts are drawn keeps all but its last, and its text
/// stays the target's; the best window for drafts not drawn would not.
#[test]
fn lanes_together_past_8_rows_leave_the_text_the_targets() {
    let costs = |row, wide, wide_row, step| {
        DraftLength::new(row).with_rows(32).with_row_costs(Some(RowCosts { wide_milli: wide, wide_row_milli: wide_row, step_milli: step }))
    };
    let rules = [costs(200, 2300, 70, 73), costs(200, 2300, 70, 10), costs(100, 1700, 20, 10), costs(50, 1500, 10, 5)];
    let mut best_window = 0.0f64;
    for rule in rules {
        for beside in [[1.0; WIDTH], [0.9; WIDTH], [0.7; WIDTH], [0.4; WIDTH]] {
            for anchor in 0..3 {
                let off = beside_a_lane(anchor, rule, beside, true);
                assert!(off < 1e-12, "{rule:?} beside {beside:?}, after {anchor}: {off} off the target");
                best_window = best_window.max(beside_a_lane(anchor, rule, beside, false));
            }
        }
    }
    println!("the best window's text is up to {best_window} off the target's");
    assert!(best_window > 1e-4, "the counter-example is off by {best_window} alone");
}
