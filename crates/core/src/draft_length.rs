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
//! until GitHub #831 (#838 under hq-e8-2b) moved a lane's attention in its
//! last bits: the state a lane's rounds leave is the one draft-free rounds of
//! the same shapes leave, and since #838 of any shape on the same side of 8
//! rows (GitHub #983: past them
//! a round's FP8 dense products take all its rows in one launch, whose sums
//! give a row other last bits than a round within 8 does).
//!
//! GitHub #890: a round of several lanes does not cost `1 + cost * lanes * k`
//! on the RTX 5090: past the decode route's 8 rows its time takes a step,
//! past which a row costs less than within them, and a round of more lanes
//! takes longer at the same rows (GitHub #984). A load that names the rounds measured there
//! ([`RoundCosts`], `spec.draft_round_costs`) prices each window of each
//! width at its measured time in place of the column cost: `sum_i E_i(k)`
//! over `T(lanes, k)`, among the windows measured.
//!
//! GitHub #986: the MTP head's rounds are priced by their rows ([`RowPrice`]):
//! a cost a row up to 8 rows, past them a base and a smaller cost a row, as
//! one launch a product takes them, and the steps its chain took, `sum_i E_i(k)` over
//! `P(lanes * (k + 1), steps)`. The head's chances come corrected to the share
//! of drafts a round takes (`kernel/src/flash_next/mtp_length.h`), so neither
//! this rule nor the chain's stop corrects them again.
//!
//! Only what is verified changes: every draft is still the drafter's, and every
//! committed token the target's. A round's width was ADR 0056's numerical
//! class until GitHub #838 (its logits moved in their last bits with it);
//! since, every row of a round within 8 rows has spec-off's bits, so a length
//! that keeps its rounds within them, as the default does, writes spec-off's
//! text, as the whole window does (the tests hold it to the near-tie rule
//! still); past 8 rows a row has GitHub #983's bits, and the text is
//! spec-off's up to the near-tie rule (ADR 0056). The length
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
/// round of several lanes is allotted within; and (GitHub #890) the rounds
/// measured on the load's card, where it names them, which price the widths
/// they hold in place of both.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftLength {
    column_cost_milli: u32,
    rows: u32,
    round_costs: Option<&'static RoundCosts>,
    row_costs: Option<RowCosts>,
}

/// GitHub #986: what the MTP head's rounds cost beside the column cost, in
/// thousandths of a round of one row: a round past 8 rows' base and each of
/// its rows (`spec.draft_wide_round_cost`, `spec.draft_wide_row_cost`), and a
/// step of the head's chain (`spec.draft_step_cost`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowCosts {
    pub wide_milli: u32,
    pub wide_row_milli: u32,
    pub step_milli: u32,
}

/// GitHub #986: what a verify round of `rows` rows after `steps` steps of
/// the MTP head's chain costs, as shares of a round of one row: `1 + row *
/// (rows - 1)` up to 8 rows, `wide + wide_row * rows` past them, plus `step`
/// a step. The twin of `kernel/src/flash_next/mtp_length.h`'s `round_price`,
/// which the chain's stop prices a round with: the same f32 fused
/// multiply-adds on the same floats ([`DraftLength::price`]), so the same
/// bits, which the tests here and `kernel/tests/test_flash_next_mtp.cu` hold
/// to the same worked values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RowPrice {
    pub row: f32,
    pub wide: f32,
    pub wide_row: f32,
    pub step: f32,
}

impl RowPrice {
    pub fn round(&self, rows: u32, steps: u32) -> f32 {
        let r = rows as f32;
        let round = if rows <= FLASH_NEXT_DEFAULT_VERIFY_ROWS { self.row.mul_add(r - 1.0, 1.0) } else { self.wide_row.mul_add(r, self.wide) };
        self.step.mul_add(steps as f32, round)
    }
}

/// A cost in thousandths as the leaf takes it.
fn share(milli: u32) -> f32 {
    milli as f32 / 1000.0
}

/// GitHub #890: what a DFlash2 verify round of Qwen4-35B-A3B costs, measured
/// on a card at each width (lanes) and each window within 16 rows, in
/// microseconds: the time the draft length divides a round's tokens by, in
/// place of `1 + cost * lanes * k`. Only the ratios between a width's
/// windows count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoundCosts {
    /// `micros[lanes - 1][window - 1]`, each width's windows up to the widest
    /// measured.
    micros: &'static [&'static [u32]],
}

impl RoundCosts {
    /// The RTX 5090's (GitHub #882, read again for GitHub #984 once a round
    /// past 8 rows took its FP8 dense products and its mixes in one launch,
    /// GitHub #983 and #986): `qwen4_dflash2_round_costs --shaped --budgets
    /// 8,16 --tokens 128` on the trellis file, a DFlash2 load at 7 drafts
    /// under row budgets of 8 and 16, hq-e8-2b, the drafter's whole block
    /// every round and the verify at each window, each lane writing 128
    /// tokens after one of the converter's reference windows (1,536 tokens,
    /// code and prose), the rounds of the drafter that hands no draft (every
    /// lane in every round), the median round of each window after 4 warm-up
    /// rounds, the median of five passes' medians with no build on the host
    /// (four passes within about 2% of it at every window, one with two
    /// windows 9 and 14% up). The step past 8 rows is still there, smaller:
    /// two lanes at 3 drafts (8 rows) 8.49 ms, at 4 (10 rows) 9.84, which
    /// launches of 8 took in 11.54; three lanes at 1 draft (6 rows) 7.93, at
    /// 2 (9 rows) 10.28.
    pub const QWEN4_DFLASH2_RTX5090: RoundCosts = RoundCosts {
        micros: &[
            &[5435, 5915, 6300, 6783, 7109, 7466, 7709],
            &[6809, 7654, 8486, 9842, 10135, 10348, 10807],
            &[7933, 10283, 10832, 11277],
            &[9443, 11588, 12227],
        ],
    };

    /// The windows measured for a round of `lanes` lanes, from 1: each one's
    /// time in microseconds; none at a width not measured.
    pub fn windows(&self, lanes: usize) -> &'static [u32] {
        lanes.checked_sub(1).and_then(|width| self.micros.get(width)).copied().unwrap_or(&[])
    }
}

/// GitHub #890: the rounds a Qwen4-35B-A3B DFlash2 load's draft length
/// prices a round at (`spec.draft_round_costs`): the column cost's, or the
/// rounds measured on a card, which the card's profile names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DraftRoundCosts {
    /// Every width at the column cost, `1 + cost * lanes * k`.
    #[default]
    Linear,
    /// The RTX 5090's ([`RoundCosts::QWEN4_DFLASH2_RTX5090`]).
    Rtx5090,
}

impl DraftRoundCosts {
    /// The operator's spellings (`--spec-draft-round-costs`).
    pub const NAMES: [&'static str; 2] = ["linear", "rtx5090"];

    /// Parse the operator's spelling, naming every one on a refusal.
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim() {
            "linear" => Ok(Self::Linear),
            "rtx5090" => Ok(Self::Rtx5090),
            other => Err(format!("unknown draft round costs `{other}` (expected linear or rtx5090)")),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Rtx5090 => "rtx5090",
        }
    }

    /// The measured rounds these name, none at the column cost.
    pub fn table(&self) -> Option<&'static RoundCosts> {
        match self {
            Self::Linear => None,
            Self::Rtx5090 => Some(&RoundCosts::QWEN4_DFLASH2_RTX5090),
        }
    }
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
        Self { column_cost_milli, rows: Self::DEFAULT_ROWS, round_costs: None, row_costs: None }
    }

    /// This rule with a round's window allotted within `rows` rows
    /// ([`DraftLength::allot`]; GitHub #869, `spec.draft_length_rows`).
    pub const fn with_rows(self, rows: u32) -> Self {
        Self { rows, ..self }
    }

    /// GitHub #890: this rule with the widths `round_costs` holds priced at
    /// its measured rounds ([`DraftLength::allot`]), or every width at the
    /// column cost with `None`.
    pub const fn with_round_costs(self, round_costs: Option<&'static RoundCosts>) -> Self {
        Self { round_costs, ..self }
    }

    /// GitHub #986: this rule with its rounds priced by their rows
    /// ([`RowPrice`]) at the column cost and `row_costs`, or at the column
    /// cost alone with `None`.
    pub const fn with_row_costs(self, row_costs: Option<RowCosts>) -> Self {
        Self { row_costs, ..self }
    }

    /// GitHub #986: the price of a round by its rows, where the rule names
    /// one: the column cost a row up to 8 rows and its [`RowCosts`].
    pub fn price(&self) -> Option<RowPrice> {
        self.row_costs.map(|c| RowPrice {
            row: share(self.column_cost_milli),
            wide: share(c.wide_milli),
            wide_row: share(c.wide_row_milli),
            step: share(c.step_milli),
        })
    }

    pub fn column_cost_milli(&self) -> u32 {
        self.column_cost_milli
    }

    /// The measured rounds this rule prices the widths they hold at, if any.
    pub fn round_costs(&self) -> Option<&'static RoundCosts> {
        self.round_costs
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
    /// with no chance stated. At the column cost, whatever rounds the rule
    /// names: a round allots its drafts across its lanes, a lane alone too,
    /// at the measured rounds where it names them ([`DraftLength::allot`]).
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
    /// from GitHub #838 it ran in launches of 8 rows, about 1.6 times a
    /// round of 8 after #866's writing changes (GitHub #882, measured before
    /// GitHub #983 took a round's FP8 dense products in one launch): every
    /// fixed window past them committed less a unit of time at two to four
    /// lanes, even on code, and this rule, which prices every column alike,
    /// verified past them more often than paid (2 to 3% slower overall
    /// replayed on #829's rounds), so the default stays at the decode route's
    /// rows (GitHub #869: a setting, for a card or a build where a wider
    /// window pays). Each
    /// lane verifies its drafts up to that window: within it a draft rides a
    /// column the round computes anyway. A lane alone is allotted what
    /// [`DraftLength::drafts`] gives it, within the rows; with the rule off, or a lane whose
    /// drafter stated no chance for its drafts, every lane keeps every draft.
    ///
    /// GitHub #890: at a width the rule's [`RoundCosts`] hold, a lane alone
    /// among them, the window is the one that commits the most tokens a unit
    /// of its measured round time, `sum_i E_i(k) / T(lanes, k)`, among the
    /// windows measured: past 8 rows where the drafts pay for the step in a
    /// round's time there, whatever [`DraftLength::rows`] says (the cap
    /// stood for that step, which the column cost cannot see).
    ///
    /// GitHub #986: a rule that prices its rounds by their rows (the MTP
    /// head's, [`DraftLength::price`]) divides by `P(lanes * (k + 1), longest
    /// - 1)`, the steps its chain took to draft the longest lane's drafts
    /// counted in every window, within [`DraftLength::rows`]. Beside a lane
    /// whose drafts are drawn ([`Proposed::drawn`]) it leaves out the longest
    /// lane's last draft or none. That price steps up past 8 rows, so the best
    /// window can read a later draft's chance to keep or leave out an earlier
    /// one, which the earlier draft's own draw moved: a draft kept for what
    /// was drawn is emitted too often. The chain went on past every draft but
    /// the last on the chances up to it, none of which its draw moves.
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
        // GitHub #890: the rounds measured at this width, if the rule names them.
        let measured = self.round_costs.map_or(&[][..], |costs| costs.windows(lanes.len()));
        let widest = if measured.is_empty() {
            (self.rows as usize / lanes.len()).saturating_sub(1).clamp(1, longest)
        } else {
            measured.len().min(longest)
        };
        let price = self.price();
        let steps = longest.saturating_sub(1) as u32;
        let time = |k: usize| match price {
            Some(price) => f64::from(price.round((lanes.len() * (k + 1)) as u32, steps)),
            None if measured.is_empty() => 1.0 + per_row * k as f64,
            None => f64::from(measured[k - 1]),
        };
        let shortest = if price.is_some() && lanes.iter().any(|lane| lane.drawn) { widest.min(longest - 1).max(1) } else { 1 };
        let (mut best, mut best_rate) = (shortest, 0.0);
        for k in shortest..=widest {
            let rate = tokens.iter().map(|at| at[k]).sum::<f64>() / time(k);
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
/// stated for each (empty where it stated none). `drawn`: the lane samples,
/// so the MTP head drew its drafts from its distribution (GitHub #976).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Proposed<'a> {
    pub drafts: usize,
    pub chances: &'a [f32],
    pub drawn: bool,
}

impl Default for DraftLength {
    fn default() -> Self {
        Self::new(Self::DEFAULT_COLUMN_COST_MILLI)
    }
}

/// The share of drafts a greedy target accepts after every draft before them,
/// by the chance the drafter stated: the chance itself, which the RTX 5090's
/// measurement found within about 0.1 of the share over 1,254 rounds (#829).
/// GitHub #986: the MTP head's chances arrive as that share already, corrected
/// where the leaf makes them.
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
        Proposed { drafts: chances.len(), chances, drawn: false }
    }

    /// A lane alone is allotted what #829's rule gives it.
    #[test]
    fn a_lane_alone_is_allotted_the_drafts_that_pay() {
        let rule = DraftLength::default();
        assert_eq!(rule.allot(&[lane(&[1.0; 7])]), [7]);
        assert_eq!(rule.allot(&[lane(&[0.02; 7])]), [1]);
        assert_eq!(rule.allot(&[lane(&[1.0, 1.0, 1.0, 0.02, 1.0, 1.0, 1.0])]), [3]);
        assert_eq!(rule.allot(&[lane(&[0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3])]), [4]);
        assert_eq!(rule.allot(&[Proposed { drafts: 0, chances: &[], drawn: false }]), [0], "nothing proposed, nothing verified");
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
        assert_eq!(rule.allot(&[Proposed { drafts: 0, chances: &[], drawn: false }, lane(&even)]), [0, 2]);
    }

    /// A round past the decode route's 8 rows cost the RTX 5090 about twice a
    /// round of 8 on the tensor-core routes, more than its drafts were
    /// measured to pay (about 1.6 times in GitHub #838's launches of 8 after
    /// #866's writing changes, where this rule still lost, GitHub #882; both
    /// measured before GitHub #983):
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

    /// `lanes` lanes, each with these chances for its 7 drafts.
    fn every(lanes: usize, chances: &'static [f32]) -> Vec<Proposed<'static>> {
        vec![Proposed { drafts: chances.len(), chances, drawn: false }; lanes]
    }

    const SURE: [f32; 7] = [1.0; 7];
    const UNSURE: [f32; 7] = [0.02; 7];

    /// GitHub #890: priced at the rounds measured on the RTX 5090, a lane
    /// alone chooses what the column cost chooses where the two agree (sure,
    /// unsure and falling chances), and where the measured first columns
    /// cost more than the column cost says and its last ones less, it stops
    /// one draft sooner on even chances of 0.65 and verifies the whole block
    /// on 0.75, where the column cost stops at 5 (worked at the cells
    /// measured for GitHub #984 and at 0.075).
    #[test]
    fn a_lane_alone_chooses_by_the_measured_rounds() {
        let measured = DraftLength::default().with_round_costs(Some(&RoundCosts::QWEN4_DFLASH2_RTX5090));
        let linear = DraftLength::default();
        for (chances, both) in [(&SURE, 7), (&UNSURE, 1), (&[0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3], 4)] {
            assert_eq!(measured.allot(&every(1, chances)), [both], "{chances:?}");
            assert_eq!(linear.allot(&every(1, chances)), [both], "{chances:?}");
        }
        assert_eq!(measured.allot(&every(1, &[0.65; 7])), [3]);
        assert_eq!(linear.allot(&every(1, &[0.65; 7])), [4]);
        assert_eq!(measured.allot(&every(1, &[0.75; 7])), [7]);
        assert_eq!(linear.allot(&every(1, &[0.75; 7])), [5]);
    }

    /// GitHub #890: two to four lanes priced at the measured rounds go past
    /// the decode route's 8 rows where the drafts pay for the step there,
    /// sure lanes to the widest window measured (7, 4 and 3 drafts, 16, 15
    /// and 16 rows), and stay within them where the drafts do not (2 lanes
    /// at 0.7: 3, and 4 at 0.5: 1, as the column cost has them; 3 lanes at
    /// 0.55: 1, where the column cost priced past them goes to 2). GitHub #984: a
    /// round past 8 rows reads its dense matrices once, so past the step a
    /// row costs less than the column cost says and lanes less sure go to
    /// the widest window, further than the column cost takes them (2 lanes
    /// at 0.8: 7, not 5; 3 at 0.65: 4, not 2; 4 at 0.6: 3, not 1). Lanes sure
    /// of two drafts go to the widest window at three and four lanes.
    #[test]
    fn two_to_four_lanes_choose_by_the_measured_rounds_past_8_rows_where_they_pay() {
        let measured = DraftLength::default().with_round_costs(Some(&RoundCosts::QWEN4_DFLASH2_RTX5090));
        let past8 = DraftLength::default().with_rows(16);
        assert_eq!(measured.allot(&every(2, &SURE)), [7; 2]);
        assert_eq!(measured.allot(&every(3, &SURE)), [4; 3]);
        assert_eq!(measured.allot(&every(4, &SURE)), [3; 4]);
        assert_eq!(measured.allot(&every(2, &UNSURE)), [1; 2]);
        assert_eq!(measured.allot(&every(4, &UNSURE)), [1; 4]);
        assert_eq!(measured.allot(&every(2, &[0.7; 7])), [3; 2]);
        assert_eq!(measured.allot(&every(3, &[0.55; 7])), [1; 3]);
        assert_eq!(past8.allot(&every(3, &[0.55; 7])), [2; 3]);
        assert_eq!(measured.allot(&every(4, &[0.5; 7])), [1; 4]);
        assert_eq!(measured.allot(&every(2, &[0.8; 7])), [7; 2]);
        assert_eq!(past8.allot(&every(2, &[0.8; 7])), [5; 2]);
        assert_eq!(measured.allot(&every(3, &[0.65; 7])), [4; 3]);
        assert_eq!(past8.allot(&every(3, &[0.65; 7])), [2; 3]);
        assert_eq!(measured.allot(&every(4, &[0.6; 7])), [3; 4]);
        assert_eq!(past8.allot(&every(4, &[0.6; 7])), [1; 4]);
        let two_sure = &[0.97, 0.97, 0.4, 0.4, 0.4, 0.4, 0.4];
        assert_eq!(measured.allot(&every(3, two_sure)), [4; 3]);
        assert_eq!(measured.allot(&every(4, two_sure)), [3; 4]);
        assert_eq!(DraftLength::default().allot(&every(4, two_sure)), [1; 4], "the column cost within 8 rows");
    }

    /// GitHub #890: the measured rounds choose within the drafts handed back,
    /// the width's window under the row budget (3, 1 and 1 at two to four
    /// lanes under 8 rows), and within the widest window measured (4 at three
    /// lanes, whatever a wider budget hands back); five lanes and more, which
    /// were not measured, and a lane count of none, keep the column cost
    /// within its rows, and a column cost of 0 still verifies every draft.
    #[test]
    fn the_measured_rounds_choose_only_among_the_rounds_measured_and_handed_back() {
        let measured = DraftLength::default().with_round_costs(Some(&RoundCosts::QWEN4_DFLASH2_RTX5090));
        assert_eq!(measured.allot(&[lane(&[1.0; 3]); 2]), [3; 2]);
        assert_eq!(measured.allot(&[lane(&[1.0; 1]); 3]), [1; 3]);
        assert_eq!(measured.allot(&[lane(&[1.0; 1]); 4]), [1; 4]);
        assert_eq!(measured.allot(&every(3, &SURE)), [4; 3], "no window past those measured");
        assert_eq!(measured.allot(&[lane(&[1.0; 2]); 5]), [1; 5], "five lanes: the column cost within 8 rows");
        assert_eq!(measured.with_rows(16).allot(&[lane(&[1.0; 2]); 5]), [2; 5]);
        assert_eq!(measured.allot(&[]), Vec::<usize>::new());
        let off = DraftLength::new(0).with_round_costs(Some(&RoundCosts::QWEN4_DFLASH2_RTX5090));
        assert!(!off.chooses());
        assert_eq!(off.allot(&every(2, &UNSURE)), [7; 2]);
    }

    /// GitHub #890: the table holds a round's time at every window measured
    /// within 16 rows at one to four lanes, each window dearer than the one
    /// before, and no other.
    #[test]
    fn the_measured_rounds_are_each_widths_windows_within_16_rows() {
        let costs = RoundCosts::QWEN4_DFLASH2_RTX5090;
        assert_eq!((1..=5).map(|lanes| costs.windows(lanes).len()).collect::<Vec<_>>(), [7, 7, 4, 3, 0]);
        assert!(costs.windows(0).is_empty());
        for lanes in 1..=4 {
            let row = costs.windows(lanes);
            assert!(row.windows(2).all(|pair| pair[0] < pair[1]), "{lanes} lanes: {row:?}");
            assert!(lanes as usize * (row.len() + 1) <= 16);
        }
        assert_eq!(DraftLength::default().round_costs(), None, "the column cost unless a load names a table");
    }

    /// GitHub #986: the price of a round by its rows is the leaf's
    /// (`kernel/src/flash_next/mtp_length.h`), held bit for bit to the worked
    /// values `kernel/tests/test_flash_next_mtp.cu` holds that one to, at the
    /// prototype's costs, which a rule's thousandths give as the leaf takes
    /// them.
    #[test]
    fn a_rounds_price_by_its_rows_is_the_leafs() {
        let price = RowPrice { row: 0.2, wide: 2.3, wide_row: 0.07, step: 0.073 };
        let worked = [(1, 0, 1.0f32), (2, 0, 1.2), (8, 0, 2.4), (9, 0, 2.93), (4, 2, 1.746), (12, 1, 3.2129998), (16, 6, 3.858), (32, 6, 4.978)];
        for (rows, steps, want) in worked {
            assert_eq!(price.round(rows, steps).to_bits(), want.to_bits(), "{rows} rows after {steps} steps");
        }
        assert_eq!(MTP_HEAD.price(), Some(price));
        assert_eq!(DraftLength::new(200).price(), None, "the column cost alone unless the rule names its row costs");
    }

    /// The prototype's costs (GitHub #986): a row 0.2, past 8 rows 2.3 and
    /// 0.07 a row, a chain step 0.073.
    const MTP_HEAD: DraftLength =
        DraftLength::new(200).with_row_costs(Some(RowCosts { wide_milli: 2300, wide_row_milli: 70, step_milli: 73 }));

    /// GitHub #986: priced by their rows, lanes sure of their drafts go past 8
    /// rows where a round there costs less a row (two lanes to 7 drafts, 16
    /// rows; eight to 3, 32 rows), less sure ones stop where the step past 8
    /// rows outweighs what they commit (two lanes at 0.7: 2 drafts), and
    /// within 8 rows the same lanes keep 3, 1 and 1. A lane alone counts the
    /// steps its chain took: on even chances of 0.65 after 7 drafts it verifies
    /// 3, where the column cost alone gives 2.
    #[test]
    fn rounds_priced_by_their_rows_go_past_8_rows_where_they_pay() {
        let wide = MTP_HEAD.with_rows(32);
        assert_eq!(wide.allot(&every(1, &SURE)), [7]);
        assert_eq!(wide.allot(&every(1, &UNSURE)), [1]);
        assert_eq!(wide.allot(&every(1, &[0.65; 7])), [3]);
        assert_eq!(DraftLength::new(200).allot(&every(1, &[0.65; 7])), [2], "the column cost alone");
        assert_eq!(wide.allot(&every(2, &SURE)), [7; 2]);
        assert_eq!(wide.allot(&every(2, &[0.85; 7])), [7; 2]);
        assert_eq!(wide.allot(&every(2, &[0.7; 7])), [2; 2]);
        assert_eq!(wide.allot(&every(3, &[0.7; 7])), [5; 3]);
        assert_eq!(wide.allot(&every(4, &[0.8; 7])), [6; 4]);
        assert_eq!(wide.allot(&every(8, &SURE)), [3; 8], "8 lanes: 32 rows");
        assert_eq!(wide.allot(&every(8, &[0.5; 7])), [2; 8]);
        assert_eq!(MTP_HEAD.allot(&every(2, &SURE)), [3; 2], "within 8 rows");
        assert_eq!(MTP_HEAD.allot(&every(3, &SURE)), [1; 3]);
        assert_eq!(MTP_HEAD.with_rows(16).allot(&every(8, &SURE)), [1; 8]);
        let off = DraftLength::new(0).with_row_costs(MTP_HEAD.row_costs);
        assert_eq!(off.allot(&every(2, &UNSURE)), [7; 2], "a column cost of 0 verifies every draft");
    }

    /// With the rule off, or a lane whose drafter stated no chance for its
    /// drafts, every lane verifies every draft it proposed.
    #[test]
    fn at_no_cost_or_with_a_chance_unstated_lanes_verify_every_draft() {
        assert_eq!(DraftLength::new(0).allot(&[lane(&[0.02; 3]), lane(&[0.02; 2])]), [3, 2]);
        let unstated = Proposed { drafts: 3, chances: &[], drawn: false };
        assert_eq!(DraftLength::default().allot(&[unstated, lane(&[0.02; 3])]), [3, 3]);
    }
}
