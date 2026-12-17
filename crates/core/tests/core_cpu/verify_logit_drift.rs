//! The rules the Flash-Next GPU test holds a verify budget past 8 rows to
//! (`support/logit_drift.rs`, GitHub #329 item 5, ADR 0056), on synthetic
//! BF16 rows, and the route its near-tie rule judges on (GitHub #847): no GPU.

use crate::logit_drift;

use logit_drift::{
    acceptance_within_band, argmax, bf16, bf16_ulp, budget_acceptance_within_band, commit_follows_argmax, log_prob,
    mean_gain, near_tie_route, past_isolated_rows, row_drift, within, Divergence, LaneCommit, NearTieRoute, PromptExperts, ACCEPTANCE_BAND, HEAD_ACCEPTANCE_FLOOR, MEAN_LOG_PROB_NATS,
    PICK_GAP_ULPS, QWEN4_ISOLATED_ROWS, TOLERANCE_ULPS,
};

/// GitHub #983: rows outside the drift rule pass while they are a small share
/// of the cell's, and stand together, every one named, past it.
#[test]
fn isolated_rows_pass_and_more_of_them_stand() {
    let rows = |n: usize| (0..n).map(|i| format!("row {i}")).collect::<Vec<_>>();
    assert_eq!(past_isolated_rows(rows(3), 120, QWEN4_ISOLATED_ROWS), Vec::<String>::new(), "3 of 120 is the share");
    assert_eq!(past_isolated_rows(rows(4), 120, QWEN4_ISOLATED_ROWS), rows(4), "4 of 120 is past it");
    assert_eq!(past_isolated_rows(rows(1), 120, 0.0), rows(1), "no share, no isolated row");
    assert_eq!(past_isolated_rows(rows(0), 120, 0.0), Vec::<String>::new());
    assert!(QWEN4_ISOLATED_ROWS < 0.1 * 0.89, "far under the 89 in 100 a row on another context fails at");
}

/// GitHub #847, #940: the near-tie rule judges a divergence on the route that
/// computed the two picks, by how each route reads the routed experts. Where
/// the prompt route reads them with the 16-bit activations a round reads them
/// with (trellis experts on the f16 prefill route), that is the prompt route,
/// as before. Where it reads them with fewer bits than a round -- NVFP4
/// experts with 4-bit activations, trellis experts on the integer route with
/// 8-bit weights and activations (GitHub #825), Qwen4-35B-A3B's default since
/// #940 -- its logits are not the round's, and a divergence is judged on the
/// writing route, one lane's one-token rounds with speculation off; the first
/// token alone is still the prompt route's, the prefill having drawn it for
/// both texts.
#[test]
fn the_near_tie_rule_judges_on_the_route_that_computed_the_picks() {
    for at in [0, 1, 39, 159] {
        assert_eq!(near_tie_route(PromptExperts::Sixteen, at), NearTieRoute::Prompt, "16-bit prompt experts at {at}");
    }
    assert_eq!(near_tie_route(PromptExperts::FewerBits, 0), NearTieRoute::Prompt, "fewer bits at the first token");
    for at in [1, 32, 39, 159] {
        assert_eq!(near_tie_route(PromptExperts::FewerBits, at), NearTieRoute::Writing, "fewer bits at {at}");
    }
}

/// GitHub #849: a divergence passes where the route's row rates the two picks
/// within the near tie, and on the prompt route also where it sides with the
/// other text (the reference's own decode drifted). The writing route's row is
/// speculation off's own, so there speculation off's pick is the row's: a row
/// that rates the other text higher is a walk that read another row, which
/// passing would leave unseen.
#[test]
fn on_the_writing_route_a_row_that_sides_with_the_other_text_fails() {
    // The row's pick is id 0 at 20, one ulp 0.125.
    let row = [20.0, 19.875, 0.5, 19.0];
    let off_first = Divergence::of(&row, 0, 1);
    assert_eq!((off_first.top, off_first.ulp, off_first.gap), (0, 0.125, 0.125));
    let on_first = Divergence::of(&row, 1, 0);
    assert_eq!((on_first.top, on_first.ulp, on_first.gap), (0, 0.125, -0.125));

    for route in [NearTieRoute::Prompt, NearTieRoute::Writing] {
        assert_eq!(off_first.judge(route, 1.0), Ok(()), "{route:?}: one ulp apart, within one");
        let past = off_first.judge(route, 0.5).expect_err("one ulp apart, past half of one");
        assert!(past.contains("sides with speculation off"), "{route:?}: {past}");
        // Eight ulps apart: within the 16 Qwen4-35B-A3B's rule allows.
        assert_eq!(Divergence::of(&row, 0, 3).judge(route, PICK_GAP_ULPS), Ok(()), "{route:?}");
    }
    assert_eq!(on_first.judge(NearTieRoute::Prompt, 1.0), Ok(()), "the prompt route may side with the other text");
    let walked = on_first.judge(NearTieRoute::Writing, PICK_GAP_ULPS).expect_err("the writing route's row is spec-off's");
    assert!(walked.contains("not speculation off's own row"), "{walked}");
}

fn row(values: &[f32]) -> Vec<u16> {
    values
        .iter()
        .map(|&v| {
            let bits = (v.to_bits() >> 16) as u16;
            assert_eq!(bf16(bits), v, "{v} is not a BF16 value");
            bits
        })
        .collect()
}

/// The engine draws the lowest id among equal maxima; the ulp is BF16's at
/// the value's binade.
#[test]
fn the_pick_is_the_first_maximum_and_the_ulp_is_bf16s() {
    assert_eq!(argmax(&row(&[1.0, 3.0, -2.0, 3.0])), (1, 3.0));
    assert_eq!(argmax(&row(&[-5.0, -4.0])), (1, -4.0));
    assert_eq!(bf16_ulp(1.0), 1.0 / 128.0);
    assert_eq!(bf16_ulp(-20.0), 0.125);
    assert_eq!(bf16_ulp(31.9), 0.125);
    assert_eq!(bf16_ulp(32.0), 0.25);
}

/// The drift is the largest |on - off| in ulps at the plain row's largest
/// magnitude -- a large negative logit sets the scale as a large positive
/// one does -- and the pick gap is the plain row's lead of its pick over
/// the wide row's.
#[test]
fn the_drift_counts_ulps_at_the_rows_scale_and_the_picks_gap() {
    let off = row(&[20.0, 19.75, -40.0, 0.5]);
    let same = row_drift(&off, &off);
    assert_eq!((same.max_abs, same.ulps, same.pick_off, same.pick_on, same.gap_ulps), (0.0, 0.0, 0, 0, 0.0));

    // Scale 40 (ulp 0.25): -40 -> -39.5 is 2 ulps, the pick unmoved.
    let on = row(&[20.0, 19.75, -39.5, 0.5]);
    let d = row_drift(&off, &on);
    assert_eq!((d.max_abs, d.ulps, d.worst, d.pick_on, d.gap_ulps), (0.5, 2.0, 2, 0, 0.0));

    // The wide row picks id 1, which the plain row rates 0.25 (1 ulp) below.
    let on = row(&[19.75, 20.0, -40.0, 0.5]);
    let d = row_drift(&off, &on);
    assert_eq!((d.max_abs, d.ulps, d.pick_off, d.pick_on, d.gap_ulps), (0.25, 1.0, 0, 1, 1.0));
}

/// Within the tolerance every logit stays inside it and a pick moves only
/// where the plain row calls the two picks a tie inside it.
#[test]
fn a_row_passes_inside_the_tolerance_and_names_the_excess_outside_it() {
    let off = row(&[20.0, 19.75, -40.0, 0.5]);
    let near_flip = row_drift(&off, &row(&[19.75, 20.0, -40.0, 0.5]));
    assert_eq!(within(&near_flip, 1.0, 1.0), Ok(()));
    assert!(within(&near_flip, 0.5, 1.0).unwrap_err().contains("a logit moved"));

    // Every logit within 2 ulps (scale 20, ulp 0.125), but the pick moved
    // where the plain row leads by 3: the pick rule refuses it at 2.
    let off = row(&[20.0, 19.625, 0.0]);
    let on = row(&[19.75, 19.875, 0.0]);
    let d = row_drift(&off, &on);
    assert_eq!((d.ulps, d.pick_on, d.gap_ulps), (2.0, 1, 3.0));
    assert_eq!(within(&d, 3.0, 3.0), Ok(()));
    assert!(within(&d, 3.0, 2.0).unwrap_err().contains("the pick moved from 0 to 1"));
}

/// A moved pick is held to its own near-tie bound, not to the logit
/// tolerance: at the policy's 64 ulps a top logit of 20 may move 8 logits,
/// which is no near tie. The plain row leads its pick by 17 ulps here and
/// every logit stays within 17: past [`PICK_GAP_ULPS`], refused.
#[test]
fn a_moved_pick_is_held_to_the_near_tie_bound_not_to_the_logit_tolerance() {
    // Scale 20: one ulp is 0.125, 17 ulps 2.125.
    let off = row(&[20.0, 17.875, 0.0]);
    let on = row(&[17.875, 20.0, 0.0]);
    let d = row_drift(&off, &on);
    assert_eq!((d.ulps, d.pick_off, d.pick_on, d.gap_ulps), (17.0, 0, 1, 17.0));
    assert!(d.ulps <= TOLERANCE_ULPS, "every logit inside the tolerance");
    let err = within(&d, TOLERANCE_ULPS, PICK_GAP_ULPS).unwrap_err();
    assert!(err.contains("the pick moved from 0 to 1, 17 ulps apart"), "{err}");
    // At the bound itself the move is a near tie.
    let off = row(&[20.0, 18.0, 0.0]);
    let d = row_drift(&off, &row(&[18.0, 20.0, 0.0]));
    assert_eq!(d.gap_ulps, PICK_GAP_ULPS);
    assert_eq!(within(&d, TOLERANCE_ULPS, PICK_GAP_ULPS), Ok(()));
}

/// The head's first-draft acceptance at a wide budget stays within the band
/// of the same prompts' at 8 rows, either way; no first draft offered is no
/// acceptance to compare.
#[test]
fn the_wide_budgets_acceptance_stays_in_the_band_around_the_defaults() {
    assert_eq!(acceptance_within_band((80, 100), (85, 100), ACCEPTANCE_BAND), Ok(()));
    assert_eq!(acceptance_within_band((90, 100), (85, 100), ACCEPTANCE_BAND), Ok(()));
    let err = acceptance_within_band((70, 100), (85, 100), ACCEPTANCE_BAND).unwrap_err();
    assert!(err.contains("0.700") && err.contains("0.850"), "{err}");
    assert!(acceptance_within_band((99, 100), (85, 100), ACCEPTANCE_BAND).is_err(), "two-sided");
    assert!(acceptance_within_band((0, 0), (85, 100), ACCEPTANCE_BAND).unwrap_err().contains("no first draft"));
    assert!(acceptance_within_band((80, 100), (0, 0), ACCEPTANCE_BAND).unwrap_err().contains("no first draft"));
}

/// The band is read over a budget's cells together: a cell whose texts parted
/// may sit past it on its own (the 16-row budget's on hq-e8-2b, 2026-12-12),
/// and cells that all lose as much may not.
#[test]
fn the_band_is_read_over_a_budgets_cells_together() {
    let parted = [((41, 48), (43, 50)), ((60, 87), (55, 65)), ((131, 178), (88, 120))];
    assert!(acceptance_within_band(parted[1].0, parted[1].1, ACCEPTANCE_BAND).is_err());
    assert_eq!(budget_acceptance_within_band(&parted, ACCEPTANCE_BAND), Ok(()));

    let lost = [((35, 48), (43, 50)), ((60, 87), (55, 65)), ((105, 178), (88, 120))];
    let err = budget_acceptance_within_band(&lost, ACCEPTANCE_BAND).unwrap_err();
    assert!(err.contains("0.639") && err.contains("0.791"), "{err}");
    let idle = [((41, 48), (43, 50)), ((0, 0), (55, 65))];
    assert!(budget_acceptance_within_band(&idle, ACCEPTANCE_BAND).unwrap_err().contains("no first draft"));
    assert!(budget_acceptance_within_band(&[], ACCEPTANCE_BAND).unwrap_err().contains("no first draft"));
}

/// A log-softmax: uniform rows give -ln n, and the probabilities sum to one.
#[test]
fn the_log_probability_is_a_log_softmax() {
    let uniform = row(&[2.0; 4]);
    assert!((log_prob(&uniform, 3) + 4f64.ln()).abs() < 1e-12);
    let r = row(&[3.0, 1.0, -2.0, 0.5]);
    let total: f64 = (0..4).map(|t| log_prob(&r, t).exp()).sum();
    assert!((total - 1.0).abs() < 1e-12, "{total}");
    assert!(log_prob(&r, 0) > log_prob(&r, 3));
}

/// The commit is the round's own argmax: drafts accepted while each is the
/// pick after the column before it, the anchor and those drafts committed,
/// and the pick after the last committed column pending.
#[test]
fn a_round_commits_its_own_picks_and_nothing_else() {
    let picks = [11, 12, 99, 14];
    let ok = |drafts: &[u32], committed: &[u32], next: Option<u32>| {
        commit_follows_argmax(&LaneCommit { anchor: 10, drafts, committed, next, picks: &picks })
    };
    // Two drafts accepted, the third refused; 99 pending.
    assert_eq!(ok(&[11, 12, 13], &[10, 11, 12], Some(99)), Ok(()));
    // Every draft accepted: the last column's pick pending, or none when the budget is spent.
    assert_eq!(ok(&[11, 12, 99], &[10, 11, 12, 99], Some(14)), Ok(()));
    assert_eq!(ok(&[11, 12, 99], &[10, 11, 12, 99], None), Ok(()));
    // Extent 0: the anchor alone, the first column's pick pending.
    assert_eq!(ok(&[], &[10], Some(11)), Ok(()));
    // A refused draft committed, an accepted one dropped, a wrong successor.
    assert!(ok(&[11, 7, 13], &[10, 11, 7], Some(12)).unwrap_err().contains("committed [10, 11, 7]"));
    assert!(ok(&[11, 12, 13], &[10, 11], Some(12)).unwrap_err().contains("accept [10, 11, 12]"));
    assert!(ok(&[11, 12, 13], &[10, 11, 12], Some(13)).unwrap_err().contains("13 stands pending"));
    // Fewer rows than columns.
    let short = LaneCommit { anchor: 10, drafts: &[11, 12, 99, 14], committed: &[10], next: None, picks: &picks };
    assert!(commit_follows_argmax(&short).unwrap_err().contains("4 rows for 4 drafts"));
}

/// GitHub #986: a greedy text is its own route's likeliest, so two routes of
/// the same quality each read the other's text as less likely: one text alone
/// shows that as a loss, half the sum over both texts does not.
#[test]
fn the_mean_gain_of_two_equal_routes_cancels_over_both_their_texts() {
    let on_spec_offs = mean_gain(&[(-0.10, -0.14), (-0.20, -0.20)]);
    let on_the_rounds_own = mean_gain(&[(-0.14, -0.10), (-0.20, -0.20)]);
    assert!((on_spec_offs + 0.02).abs() < 1e-12 && (on_the_rounds_own - 0.02).abs() < 1e-12);
    assert!(((on_spec_offs + on_the_rounds_own) / 2.0).abs() < 1e-12);
}

/// The policy's tolerance admits a row moved by exactly it and refuses one
/// ulp more; the log-probability epsilon is a fraction of a nat and the
/// acceptance floor a share.
#[test]
fn the_policy_admits_its_tolerance_and_refuses_an_ulp_past_it() {
    // Scale 16: one ulp is 0.125.
    let off = row(&[16.0, 8.0, 0.0]);
    let moved = |ulps: f32| row_drift(&off, &row(&[16.0, 8.0 + ulps * 0.125, 0.0]));
    assert_eq!(moved(TOLERANCE_ULPS).ulps, TOLERANCE_ULPS);
    assert_eq!(within(&moved(TOLERANCE_ULPS), TOLERANCE_ULPS, PICK_GAP_ULPS), Ok(()));
    assert!(within(&moved(TOLERANCE_ULPS + 1.0), TOLERANCE_ULPS, PICK_GAP_ULPS).is_err());
    assert!(PICK_GAP_ULPS < TOLERANCE_ULPS, "a moved pick's bound is the tighter one");
    assert!(MEAN_LOG_PROB_NATS > 0.0 && MEAN_LOG_PROB_NATS < 0.1, "{MEAN_LOG_PROB_NATS}");
    assert!(HEAD_ACCEPTANCE_FLOOR > 0.0 && HEAD_ACCEPTANCE_FLOOR < 1.0, "{HEAD_ACCEPTANCE_FLOOR}");
    assert!(ACCEPTANCE_BAND > 0.0 && ACCEPTANCE_BAND < HEAD_ACCEPTANCE_FLOOR, "{ACCEPTANCE_BAND}");
}
