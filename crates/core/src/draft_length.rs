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
//! A round of two lanes or more keeps the width's window, as before the rule:
//! there the row budget already cuts each lane's drafts (3 at two lanes, 1 at
//! three and four), and two lanes at a narrower window leave a state, and at 6
//! rows a text, the same rounds with no drafts do not, the fault three lanes
//! show at their window (finding 2026-12-05-qwen4-35b-a3bs-dflash2-draft-length).
//!
//! Only what is verified changes: every draft is still the drafter's, and every
//! committed token the target's. A round's width is ADR 0056's numerical class
//! (its logits move in their last bits with it), so the text is spec-off's
//! under the near-tie rule at any length, as at the whole window. The length
//! is decided when the drafts are handed back, from them
//! alone, and the lane keeps that many: the drafts are what its next round
//! verifies and what a moved conversation carries (ADR 0110), so a lane drafts
//! and verifies as one never moved. No clock is read, so the same text gives
//! the same lengths, and the same bits, on every run.

/// How a DFlash2 load's rounds choose their draft length. The rule reads one
/// setting, the cost of a verified draft column; at 0 every round verifies
/// the width's whole window, as before #829.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftLength {
    column_cost_milli: u32,
}

impl DraftLength {
    /// The cost measured on the RTX 5090 (#829).
    pub const DEFAULT_COLUMN_COST_MILLI: u32 = 75;

    /// The time a round's verified draft column adds, in thousandths of a
    /// round that verifies none; 0 verifies every draft.
    pub const fn new(column_cost_milli: u32) -> Self {
        Self { column_cost_milli }
    }

    pub fn column_cost_milli(&self) -> u32 {
        self.column_cost_milli
    }

    /// Whether rounds verify fewer drafts than the window: off at a cost of 0.
    pub fn chooses(&self) -> bool {
        self.column_cost_milli > 0
    }

    /// The drafts a lane verifies of those its drafter proposed, given the
    /// chances it stated for them, after a round of `lanes` lanes: at least one
    /// where there is one, and every one with the rule off, past one lane, or
    /// with no chance stated.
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

    /// The window a round of `lanes` lanes whose longest draft length is
    /// `longest` runs at, within the width's `window`: a lane alone runs at its
    /// length, and with no drafts still at one column of them, which drafts
    /// the next round. With the rule off, or two lanes or more, the width's
    /// window.
    pub fn round_window(&self, window: u32, longest: usize, lanes: u32) -> u32 {
        if !self.chooses() || window == 0 || lanes != 1 {
            return window;
        }
        (longest as u32).clamp(1, window)
    }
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

    /// A lane alone runs at its length, within the width's window, and with
    /// no drafts at one column of them, which drafts the next round. With two
    /// lanes or more every lane keeps its drafts and the round the width's
    /// window, as before the rule.
    #[test]
    fn a_lane_alone_runs_at_its_length_and_lanes_together_at_the_window() {
        let rule = DraftLength::default();
        assert_eq!(rule.round_window(7, 3, 1), 3);
        assert_eq!(rule.round_window(3, 7, 1), 3);
        assert_eq!(rule.round_window(7, 0, 1), 1);
        assert_eq!(rule.round_window(0, 2, 1), 0, "a width that runs one-token rounds keeps them");
        assert_eq!(rule.round_window(3, 1, 2), 3, "two lanes: the width's window");
        assert_eq!(rule.drafts(&[0.02; 3], 3, 2), 3, "two lanes: every draft kept");
    }
}
