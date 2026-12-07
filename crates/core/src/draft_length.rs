//! GitHub #829: the **draft length** of a Qwen4-35B-A3B DFlash2 lane, how many
//! of the drafts its drafter proposed a verify round checks.
//!
//! The drafter proposes its whole block (the draft window, 7 drafts) every
//! round and states a chance for each (`kernel/src/flash_next/draft_chance.h`):
//! the share its candidate held of the selector's scores at its column. A round
//! at window k costs more the more columns it carries, and a draft past the
//! first one the target refuses is a column paid for nothing. So a lane alone
//! in its rounds verifies the drafts that pay: the `k` in `1..=` its drafts
//! that makes the most tokens a unit of round time,
//!
//! ```text
//! E(k) = 1 + sum_{j=1..k} prod_{i=1..j} q(c_i)      the tokens a round commits
//! C(k) = 1 + cost * k                                its time, in rounds of none
//! ```
//!
//! `q` the acceptance of a draft by the chance its drafter stated
//! ([`accepted`]: the chance itself, which the RTX 5090's measurement found
//! within about 0.1 of it) and `cost` the time a verified draft column adds to
//! a round ([`DraftLength::column_cost_milli`], measured there too). The round
//! runs at that length ([`DraftLength::round_window`]).
//!
//! GitHub #834: a round of several lanes runs one window for all of them (the
//! program's batch is uniform), and a column costs each lane's row, so its
//! rows go to the window that commits the most tokens a unit of round time
//! over all its lanes' chances ([`DraftLength::allot`]): `sum_i E_i(k)` over
//! `1 + cost * lanes * k`, the row budget still the widest window a width
//! runs. Rounds of different widths and windows carry different rows, which
//! until GitHub #831 (#838 under hq-e8-2b and past 8 rows) moved a lane's
//! attention in its last bits: the state a lane's rounds leave is the one
//! draft-free rounds of the same shapes leave, and since #838 of any shape.
//!
//! Only what is verified changes: every draft is still the drafter's, and every
//! committed token the target's. A round's width was ADR 0056's numerical
//! class until GitHub #838 (its logits moved in their last bits with it);
//! since, every row has spec-off's bits at any width, so the text is
//! spec-off's at any length, as at the whole window (the tests hold it to
//! the near-tie rule still). The length
//! is decided when the drafts are handed back, from them
//! alone (those of all the round's lanes, GitHub #834), and the lane keeps
//! that many: the drafts are what its next round
//! verifies and what a moved conversation carries (ADR 0110), so a lane drafts
//! and verifies as one never moved. No clock is read, so the same text gives
//! the same lengths, and the same bits, on every run.

use crate::speculation::FLASH_NEXT_DEFAULT_VERIFY_ROWS;

/// How a DFlash2 load's rounds choose their draft length. The rule reads two
/// settings, the cost of a verified draft column, at 0 every round verifying
/// the width's whole window, as before #829, and (GitHub #869) the rows a
/// round of several lanes is allotted within.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftLength {
    column_cost_milli: u32,
    rows: u32,
}

impl DraftLength {
    /// The cost measured on the RTX 5090 (#829), and again on 0.11.3's
    /// writing route (GitHub #882, `qwen4_dflash2_round_costs --shaped`, the
    /// drafter's whole block every round): one lane, about 5.0 ms plus 0.37
    /// ms a verified column over windows 3 to 7 (0.074), the first columns
    /// dearer (about 0.5 ms each, 0.083 over windows 1 to 7); two lanes, 0.070
    /// of the base a row. The MTP head's own column measures about 0.10 of
    /// its one-draft round; it is priced at this one.
    pub const DEFAULT_COLUMN_COST_MILLI: u32 = 75;

    /// The rows a round is allotted within unless a load names others
    /// (GitHub #869): the decode route's one-launch width.
    pub const DEFAULT_ROWS: u32 = FLASH_NEXT_DEFAULT_VERIFY_ROWS;

    /// The time a round's verified draft column adds, in thousandths of a
    /// round that verifies none; 0 verifies every draft. Allotted within
    /// [`Self::DEFAULT_ROWS`].
    pub const fn new(column_cost_milli: u32) -> Self {
        Self { column_cost_milli, rows: Self::DEFAULT_ROWS }
    }

    /// This rule with a round's window allotted within `rows` rows
    /// ([`DraftLength::allot`]; GitHub #869, `spec.draft_length_rows`).
    pub const fn with_rows(self, rows: u32) -> Self {
        Self { rows, ..self }
    }

    pub fn column_cost_milli(&self) -> u32 {
        self.column_cost_milli
    }

    /// The rows a round is allotted within.
    pub fn rows(&self) -> u32 {
        self.rows
    }

    /// Whether rounds verify fewer drafts than the window: off at a cost of 0.
    pub fn chooses(&self) -> bool {
        self.column_cost_milli > 0
    }

    /// The drafts a lane verifies of those its drafter proposed, given the
    /// chances it stated for them, after a round of `lanes` lanes: at least one
    /// where there is one, and every one with the rule off, past one lane, or
    /// with no chance stated. A round of several lanes allots its drafts
    /// across them all ([`DraftLength::allot`]).
    pub fn drafts(&self, chances: &[f32], proposed: usize, lanes: u32) -> usize {
        if !self.chooses() || lanes != 1 || proposed == 0 || chances.len() < proposed {
            return proposed;
        }
        let cost = |k: usize| 1.0 + f64::from(self.column_cost_milli) / 1000.0 * k as f64;
        let (mut best, mut best_rate) = (1, 0.0);
        let (mut tokens, mut all) = (1.0, 1.0);
        for (k, &chance) in chances[..proposed].iter().enumerate().map(|(j, c)| (j + 1, c)) {
            all *= accepted(chance);
            tokens += all;
            let rate = tokens / cost(k);
            if rate > best_rate {
                (best, best_rate) = (k, rate);
            }
        }
        best
    }

    /// GitHub #834: the drafts each lane of a round verifies of those its
    /// drafter handed back, given the chances it stated for them. The round's
    /// lanes run one window (the program's batch is uniform), so its rows go
    /// to the window `k`, from 1 to the most any lane proposed, that commits
    /// the most tokens a unit of round time over all its lanes,
    ///
    /// ```text
    /// sum over lanes i of E_i(min(k, proposed_i))  /  (1 + cost * lanes * k)
    /// ```
    ///
    /// `E_i` the tokens lane i's round commits at its chances (the module's
    /// `E`) and a verified column costing each lane's row, a lane with no
    /// drafts too. The window keeps the round within [`DraftLength::rows`]
    /// (`lanes * (k + 1)`; a width whose one-draft round is past them takes
    /// that one), by default the decode route's 8 rows: past them a round took the tensor-core routes (ADR 0056),
    /// which cost the RTX 5090 about twice a round of 8, more than any draft
    /// past 8 rows commits (finding
    /// 2026-12-06-qwen4-35b-a3bs-dflash2-round-cost-by-rows-across-lanes);
    /// since GitHub #838 it runs in launches of 8 rows, about 1.6 times a
    /// round of 8 since #866's writing changes (GitHub #882): every fixed
    /// window past them commits less a unit of time at two to four lanes, even
    /// on code, and this rule, which prices every column alike, verifies past
    /// them more often than pays (2 to 3% slower overall replayed on #829's
    /// rounds), so the default stays at the decode route's rows (GitHub #869:
    /// a setting, for a card or a build where a wider window pays). Each
    /// lane verifies its drafts up to that window: within it a draft rides a
    /// column the round computes anyway. A lane alone is allotted what
    /// [`DraftLength::drafts`] gives it, within the rows; with the rule off, or a lane whose
    /// drafter stated no chance for its drafts, every lane keeps every draft.
    pub fn allot(&self, lanes: &[Proposed<'_>]) -> Vec<usize> {
        let every: Vec<usize> = lanes.iter().map(|lane| lane.drafts).collect();
        let longest = every.iter().copied().max().unwrap_or(0);
        if !self.chooses() || longest == 0 || lanes.iter().any(|lane| lane.chances.len() < lane.drafts) {
            return every;
        }
        let per_row = f64::from(self.column_cost_milli) / 1000.0 * lanes.len() as f64;
        // Each lane's tokens a round at windows 0 ..= longest: 1, then each
        // draft's joint chance on top, flat past its proposed drafts.
        let tokens: Vec<Vec<f64>> = lanes
            .iter()
            .map(|lane| {
                let (mut sum, mut all) = (1.0, 1.0);
                let mut at = vec![1.0];
                for k in 1..=longest {
                    if k <= lane.drafts {
                        all *= accepted(lane.chances[k - 1]);
                        sum += all;
                    }
                    at.push(sum);
                }
                at
            })
            .collect();
        let route = self.rows as usize;
        let widest = (route / lanes.len()).saturating_sub(1).clamp(1, longest);
        let (mut best, mut best_rate) = (1, 0.0);
        for k in 1..=widest {
            let rate = tokens.iter().map(|at| at[k]).sum::<f64>() / (1.0 + per_row * k as f64);
            if rate > best_rate {
                (best, best_rate) = (k, rate);
            }
        }
        every.iter().map(|&drafts| drafts.min(best)).collect()
    }

    /// The window a round of `lanes` lanes whose longest draft length is
    /// `longest` runs at, within the width's `window`: its lanes' longest
    /// length (GitHub #834: alone or beside other lanes), and with no drafts
    /// still one column of them, which drafts the next round. With the rule
    /// off, the width's window.
    pub fn round_window(&self, window: u32, longest: usize, lanes: u32) -> u32 {
        if !self.chooses() || window == 0 || lanes == 0 {
            return window;
        }
        (longest as u32).clamp(1, window)
    }
}

/// GitHub #834: what a lane's drafter handed back for its next round, as the
/// draft length reads it: how many drafts it proposed, and the chance it
/// stated for each (empty where it stated none).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Proposed<'a> {
    pub drafts: usize,
    pub chances: &'a [f32],
}

impl Default for DraftLength {
    fn default() -> Self {
        Self::new(Self::DEFAULT_COLUMN_COST_MILLI)
    }
}

/// The share of drafts a greedy target accepts after every draft before them,
/// by the chance the drafter stated: the chance itself, which the RTX 5090's
/// measurement found within about 0.1 of the share over 1,254 rounds (#829).
pub fn accepted(chance: f32) -> f64 {
    f64::from(chance.clamp(0.0, 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With no cost a verified draft is free: every round verifies the whole
    /// window, as before the rule, and so does a lane whose drafter stated no
    /// chance.
    #[test]
    fn at_no_cost_or_with_no_chance_a_lane_verifies_every_draft() {
        let off = DraftLength::new(0);
        assert!(!off.chooses());
        assert_eq!(off.drafts(&[0.01; 7], 7, 1), 7);
        assert_eq!(off.round_window(7, 0, 1), 7, "the width's window, drafts or none");
        assert_eq!(DraftLength::default().drafts(&[], 7, 1), 7, "no chance stated: the whole block");
        assert_eq!(DraftLength::default().drafts(&[0.5; 3], 0, 1), 0, "nothing proposed, nothing verified");
    }

    /// Drafts the drafter is sure of all pay; drafts it is not sure of do not,
    /// but one always rides the round, which drafts the next.
    #[test]
    fn a_lane_verifies_the_drafts_its_drafter_is_sure_of_and_at_least_one() {
        let rule = DraftLength::default();
        assert_eq!(rule.drafts(&[1.0; 7], 7, 1), 7);
        assert_eq!(rule.drafts(&[0.02; 7], 7, 1), 1);
        assert_eq!(rule.drafts(&[1.0, 1.0, 1.0, 0.02, 1.0, 1.0, 1.0], 7, 1), 3, "the run stops at the first unlikely draft");
        assert_eq!(rule.drafts(&[1.0; 7], 5, 1), 5, "no more than were proposed");
    }

    /// The dearer a column, the fewer drafts pay at the same chances: at the
    /// measured cost a run of falling chances is cut before its tail.
    #[test]
    fn the_dearer_a_column_the_fewer_drafts_pay() {
        let chances = [0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65];
        let measured = DraftLength::default().drafts(&chances, 7, 1);
        let dearer = DraftLength::new(4 * DraftLength::DEFAULT_COLUMN_COST_MILLI).drafts(&chances, 7, 1);
        assert!(measured < 7 && dearer < measured, "measured {measured}, dearer {dearer}");
    }

    /// A round runs at its lanes' longest length, within the width's window,
    /// and with no drafts at one column of them, which drafts the next round,
    /// alone or beside other lanes (GitHub #834). With the rule off, the
    /// width's window.
    #[test]
    fn a_round_runs_at_its_lanes_longest_length() {
        let rule = DraftLength::default();
        assert_eq!(rule.round_window(7, 3, 1), 3);
        assert_eq!(rule.round_window(3, 7, 1), 3);
        assert_eq!(rule.round_window(7, 0, 1), 1);
        assert_eq!(rule.round_window(0, 2, 1), 0, "a width that runs one-token rounds keeps them");
        assert_eq!(rule.round_window(3, 1, 2), 1, "two lanes: their longest length");
        assert_eq!(rule.round_window(3, 0, 4), 1, "lanes with no drafts: one column");
        assert_eq!(rule.round_window(1, 5, 4), 1, "within the width's window");
        assert_eq!(DraftLength::new(0).round_window(3, 1, 2), 3, "the rule off: the width's window");
    }

    fn lane(chances: &[f32]) -> Proposed<'_> {
        Proposed { drafts: chances.len(), chances }
    }

    /// A lane alone is allotted what #829's rule gives it.
    #[test]
    fn a_lane_alone_is_allotted_the_drafts_that_pay() {
        let rule = DraftLength::default();
        assert_eq!(rule.allot(&[lane(&[1.0; 7])]), [7]);
        assert_eq!(rule.allot(&[lane(&[0.02; 7])]), [1]);
        assert_eq!(rule.allot(&[lane(&[1.0, 1.0, 1.0, 0.02, 1.0, 1.0, 1.0])]), [3]);
        assert_eq!(rule.allot(&[lane(&[0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3])]), [4]);
        assert_eq!(rule.allot(&[Proposed { drafts: 0, chances: &[] }]), [0], "nothing proposed, nothing verified");
    }

    /// Lanes together run one window, the one that commits the most tokens a
    /// unit of round time over all of them, a verified column costing each
    /// lane's row; every lane verifies its drafts up to it, which ride columns
    /// the round computes anyway. One sure lane beside an unsure one takes the
    /// whole window; two unsure lanes one draft each.
    #[test]
    fn lanes_together_are_allotted_one_window_by_all_their_chances() {
        let rule = DraftLength::default();
        assert_eq!(rule.allot(&[lane(&[1.0; 3]), lane(&[0.02; 3])]), [3, 3]);
        assert_eq!(rule.allot(&[lane(&[0.02; 3]), lane(&[0.02; 3])]), [1, 1]);
        assert_eq!(rule.allot(&[lane(&[1.0; 3]), lane(&[0.9])]), [3, 1], "no more than a lane proposed");
    }

    /// A column costs every lane of the round: the same chances pay for fewer
    /// drafts the more lanes share the round (at the measured cost and a
    /// chance of 0.65 a draft, 4 alone and 3 at two lanes), and a lane with no
    /// drafts still takes its row of every column (2 beside one).
    #[test]
    fn the_more_lanes_share_a_round_the_fewer_drafts_pay() {
        let rule = DraftLength::default();
        let even = [0.65; 7];
        assert_eq!(rule.allot(&[lane(&even)]), [4]);
        assert_eq!(rule.allot(&[lane(&even), lane(&even)]), [3, 3]);
        assert_eq!(rule.allot(&[Proposed { drafts: 0, chances: &[] }, lane(&even)]), [0, 2]);
    }

    /// A round past the decode route's 8 rows cost the RTX 5090 about twice a
    /// round of 8 on the tensor-core routes, more than its drafts were
    /// measured to pay (about 1.6 times in launches of 8 since GitHub #838
    /// and #866's writing changes, where this rule still loses, GitHub #882):
    /// lanes sure of
    /// every draft under a wider budget stay at the widest
    /// window within 8 rows, and a width whose narrowest round is past them
    /// takes that one.
    #[test]
    fn a_round_stays_within_the_decode_routes_rows() {
        let rule = DraftLength::default();
        assert_eq!(rule.allot(&[lane(&[1.0; 7]), lane(&[1.0; 7])]), [3, 3]);
        assert_eq!(rule.allot(&[lane(&[1.0; 3]); 4]), [1; 4]);
        assert_eq!(rule.allot(&[lane(&[1.0; 2]); 5]), [1; 5]);
        assert_eq!(rule.allot(&[lane(&[1.0; 7])]), [7], "a lane alone: 8 rows at its widest");
    }

    /// GitHub #869: the rows a round is allotted within are a setting, 8 by
    /// default (the decode route's): a wider cap lets two lanes sure of every
    /// draft verify their whole window, a narrower one cuts a lane alone, and
    /// at any cap a lane keeps one draft.
    #[test]
    fn the_rows_a_round_is_allotted_within_are_a_setting() {
        assert_eq!(DraftLength::default().rows(), 8);
        let wider = DraftLength::default().with_rows(16);
        assert_eq!(wider.rows(), 16);
        assert_eq!(wider.allot(&[lane(&[1.0; 7]), lane(&[1.0; 7])]), [7, 7]);
        assert_eq!(wider.allot(&[lane(&[1.0; 3]); 4]), [3; 4]);
        let narrower = DraftLength::default().with_rows(4);
        assert_eq!(narrower.allot(&[lane(&[1.0; 7])]), [3]);
        assert_eq!(narrower.allot(&[lane(&[1.0; 7]), lane(&[1.0; 7])]), [1, 1]);
        assert_eq!(narrower.allot(&[lane(&[1.0; 2]); 3]), [1; 3], "one draft a lane past the cap");
        assert_eq!(DraftLength::default().with_rows(8), DraftLength::default(), "8 is the default");
    }

    /// With the rule off, or a lane whose drafter stated no chance for its
    /// drafts, every lane verifies every draft it proposed.
    #[test]
    fn at_no_cost_or_with_a_chance_unstated_lanes_verify_every_draft() {
        assert_eq!(DraftLength::new(0).allot(&[lane(&[0.02; 3]), lane(&[0.02; 2])]), [3, 2]);
        let unstated = Proposed { drafts: 3, chances: &[] };
        assert_eq!(DraftLength::default().allot(&[unstated, lane(&[0.02; 3])]), [3, 3]);
    }
}
