//! Speculation past 8 verify rows against speculation off, row by row
//! (GitHub #329 item 5, ADR 0056). Included by path from the Flash-Next GPU
//! test that holds a wide budget to the plain decode route, and from the CPU
//! test of these rules; the server's round shapes
//! (`crates/server/tests/support/round_shapes.rs`) read its BF16 helpers.
//!
//! Past 8 rows a verify round's linears and mixes take their tensor-core
//! routes, so its logits are the plain round's up to summation order, not bit
//! for bit: a free-running greedy text can flip at a near-tie and never come
//! back. So the comparison is teacher-forced -- the same tokens through both
//! routes, logits row by row -- and its tolerance is a count of BF16 ulps at
//! the reference row's largest magnitude ([`TOLERANCE_ULPS`]). What stays
//! exact at any budget is the commit: a round commits its own argmax
//! ([`commit_follows_argmax`]).
//!
//! Up to 8 rows the near-tie rule judges a free-running text's divergence on
//! the logits of the route [`near_tie_route`] names (GitHub #847),
//! [`near_tie_row`]'s, by [`Divergence::judge`].

// Each including test reads the rules it needs.
#![allow(dead_code)]

use ignis_core::speculation::FLASH_NEXT_DEFAULT_VERIFY_ROWS;

/// The teacher-forced tolerance, in BF16 ulps at the reference row's largest
/// magnitude: no logit of a verify round's row may sit further than this from
/// the plain round's. Measured on the RTX 5090 (2026-10-18, ADR 0056): the
/// default's own 8-row rounds reach 40.2 ulps from spec-off, 16-32 rows 58.3
/// (one tail logit, 32 rows hq-e8-2b); 64 is the next power of two above
/// both -- a margin of 1.1x over the wide budgets' widest on this card, 1.6x
/// over the default's. Kept that tight because the discriminator is close:
/// rows on another context (a lane one moved pick off the text) reach 33-202,
/// 89% of them past 64 but only 59% past 96. Another card's tensor-core
/// tiling may move the drift: the RTX PRO 6000 run re-derives it before a
/// profile takes a budget past 8 (the finding's follow-up).
pub const TOLERANCE_ULPS: f32 = 64.0;

/// The near tie a moved pick must sit inside, in the same ulps: a verify
/// round's pick may differ from the plain round's only where the plain row
/// rates the two within this. Measured moved picks sat at gaps of 0-8 ulps in
/// every cell (ADR 0056); 16 is the next power of two above, 2x. Not
/// [`TOLERANCE_ULPS`], which bounds how far any logit may move: 64 ulps at a
/// top logit of 20 is 8 logits, no near tie.
pub const PICK_GAP_ULPS: f32 = 16.0;

/// GitHub #983: the share of a cell's compared rows that may sit outside
/// [`within`] on Qwen4-35B-A3B, whose rows jump one at a time where another
/// order of the sums turns a choice inside the model. Measured on its NVFP4
/// file, RTX 5090: 2 rows of 144 outside (159 and 67 ulps, the first with its
/// pick 82 ulps away), the median row at 8 and the cell's mean
/// log-probability within its bound; the dense products on the prompt route's
/// tensor-core kernels instead gave the same picture on another row (1 of
/// 100, 115 ulps), so the jump is the model's and not one kernel's. The
/// trellis file had none. A row on another context sits past the tolerance 89
/// times in 100, so a share this small still tells it. Flash-Next takes none.
pub const QWEN4_ISOLATED_ROWS: f64 = 0.025;

/// The refusals of [`within`] that stand: none where they are at most `share`
/// of the `compared` rows, isolated rows the cell's other rules answer for;
/// else all of them.
pub fn past_isolated_rows(refused: Vec<String>, compared: usize, share: f64) -> Vec<String> {
    if refused.len() as f64 <= share * compared as f64 { Vec::new() } else { refused }
}

/// The teacher-forced mean log-probability's tolerance, in nats a token: the
/// wide route's mean against the plain route's, either way. On spec-off's
/// greedy text alone it measured from -0.0117 to +0.0077 over the rows up to
/// each lane's first moved pick, 0.02 being 1.7x the widest. Over every row
/// the text itself pulls it down, as a greedy text is its own route's
/// likeliest (GitHub #986, RTX 5090, 8 lanes at 32 rows: -0.025 and -0.018 on
/// spec-off's text and +0.015 and +0.006 on the wide rounds' own, with a KL
/// divergence against BF16 equal to the launches of 8's), so a Flash-Next
/// program's budget is read over both texts, half the sum of the two, and over
/// its cells together: one cell's 156 to 312 rows reached 0.022 on rounds whose
/// KL divergence is their reference's.
pub const MEAN_LOG_PROB_NATS: f64 = 0.02;

/// GitHub #986: how far apart two routes may read each other's greedy text, in
/// nats a token: half of what each loses on the other's text, summed. Half
/// the sum over both texts ([`MEAN_LOG_PROB_NATS`]) does not see a route made
/// worse by noise alone, which reads both texts alike; this does. Measured on
/// Qwen4-35B-A3B on the RTX 5090, from 0.003 to 0.028 a cell, as wide for the
/// launches of 8 as for the one-launch rounds: the bound is 1.8 times the widest.
pub const ROUTES_APART_NATS: f64 = 0.05;

/// The mean of `wide - plain` over a text's (plain, wide) log-probabilities.
pub fn mean_gain(log_probs: &[(f64, f64)]) -> f64 {
    log_probs.iter().map(|(plain, wide)| wide - plain).sum::<f64>() / log_probs.len() as f64
}

/// The head's first-position acceptance under which a budget's cell is
/// refused: a wide round's rows or the head's entries gone wrong show as
/// drafts no longer accepted. Measured 0.74-0.94 on these prompts.
pub const HEAD_ACCEPTANCE_FLOOR: f64 = 0.5;

/// The band a wide budget's first-draft acceptance keeps around the same
/// prompts' at the default's 8 rows (the head run on them two lanes at a
/// time, rounds of 8 rows): the owner's "acceptance within a band" (ADR
/// 0056), either way, over a budget's cells together
/// ([`budget_acceptance_within_band`]). One cell's texts part after a moved
/// pick, and its 50-180 first drafts then differ by the texts alone: at 87
/// against 65 drafts the difference's standard error is 0.07.
pub const ACCEPTANCE_BAND: f64 = 0.1;

/// A cell's first drafts, `(accepted, offered)`: at the wide budget, and on
/// the same prompts at 8 rows.
pub type CellAcceptance = ((u32, u32), (u32, u32));

/// The route whose logits ADR 0056's near-tie rule reads at a divergence
/// ([`near_tie_route`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NearTieRoute {
    /// The prompt route: the prompt and the agreed text prefilled afresh, the
    /// last position's row.
    Prompt,
    /// The route a round runs: one lane's one-token rounds, speculation off,
    /// walked along the agreed text, the row of the round that consumed its
    /// last token.
    Writing,
}

impl NearTieRoute {
    pub fn name(self) -> &'static str {
        match self {
            NearTieRoute::Prompt => "prompt route",
            NearTieRoute::Writing => "writing route",
        }
    }
}

/// How a load's prompt route reads its routed experts, against a round
/// (GitHub #847, #940): [`near_tie_route`]'s key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptExperts {
    /// With the 16-bit activations a round reads them with: trellis experts
    /// on the f16 prefill route (Flash-Next's, or `IGNIS_MOE_PREFILL=f16`).
    Sixteen,
    /// With fewer bits than a round: NVFP4 experts, with 4-bit activations,
    /// or trellis experts on the integer route, 8-bit weights and activations
    /// (GitHub #825), Qwen4-35B-A3B's default since #940.
    FewerBits,
}

/// How `engine`'s prompt route reads its routed experts: their format
/// (`engine.residency().classes()`) and the prefill route the load chose
/// (`FlashNextEngine::moe_prefill_route`).
#[cfg(feature = "cuda")]
pub fn prompt_experts(engine: &ignis_core::flash_next::FlashNextEngine) -> PromptExperts {
    let trellis = engine.residency().classes() == ignis_core::residency::ClassSet::Trellis;
    let route = engine.moe_prefill_route().unwrap_or_else(|e| panic!("the load's prefill route: {e}"));
    if trellis && route == ignis_core::moe::PREFILL_F16 { PromptExperts::Sixteen } else { PromptExperts::FewerBits }
}

/// The route that judges a divergence `at` tokens into the agreed text on a
/// load whose prompt route reads the routed experts as `experts` says. With
/// a round's 16-bit activations: the prompt route. With fewer bits (NVFP4
/// experts, or trellis ones on the integer route), its logits would lay that
/// arithmetic at a round's door; the writing route judges, but at the first
/// token, which the prefill drew for both texts.
pub fn near_tie_route(experts: PromptExperts, at: usize) -> NearTieRoute {
    match experts {
        PromptExperts::Sixteen => NearTieRoute::Prompt,
        PromptExperts::FewerBits if at == 0 => NearTieRoute::Prompt,
        PromptExperts::FewerBits => NearTieRoute::Writing,
    }
}

/// A free-running text's first divergence from speculation off's, as the
/// near-tie route's row after the agreed text rates it: speculation off drew
/// `off` there, the other text `on`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Divergence {
    /// The row's pick (the lowest id among equal maxima) and one BF16 ulp at
    /// its value.
    pub top: u32,
    pub ulp: f32,
    /// The row's rating of `off` over `on`, in logits.
    pub gap: f32,
}

impl Divergence {
    pub fn of(row: &[f32], off: u32, on: u32) -> Self {
        let (mut top, mut first) = (0u32, f32::NEG_INFINITY);
        for (id, &v) in row.iter().enumerate() {
            if v > first {
                (top, first) = (id as u32, v);
            }
        }
        Divergence { top, ulp: bf16_ulp(first), gap: row[off as usize] - row[on as usize] }
    }

    /// ADR 0056's near-tie rule on `route`'s row: the two picks within
    /// `tie_ulps` ulps, or the row siding with `on`, where the prompt route
    /// says the reference's own decode drifted. Not so on the writing route,
    /// which is speculation off's own row, so `off` is its pick: siding with
    /// `on` there, it is another row, a round's row that depends on its width
    /// (GitHub #849), and passing would leave that unseen. A line naming the
    /// failure otherwise.
    pub fn judge(&self, route: NearTieRoute, tie_ulps: f32) -> Result<(), String> {
        if route == NearTieRoute::Writing && self.gap < 0.0 {
            return Err(format!(
                "the {} rates the other text {} above speculation off's pick, its own pick {}: not speculation off's own row",
                route.name(),
                -self.gap,
                self.top
            ));
        }
        if self.gap > tie_ulps * self.ulp {
            return Err(format!("the {} sides with speculation off past a near tie of {tie_ulps} ulps", route.name()));
        }
        Ok(())
    }
}

/// The row `route` reads after `prompt` and the agreed text `agreed`: the
/// prompt route's last row, the text prefilled afresh, or the writing route's
/// (`FlashNextEngine::writing_logits`).
#[cfg(feature = "cuda")]
pub fn near_tie_row(
    engine: &mut ignis_core::flash_next::FlashNextEngine,
    route: NearTieRoute,
    prompt: &[u32],
    agreed: &[u32],
) -> Vec<f32> {
    match route {
        NearTieRoute::Prompt => {
            let mut text = prompt.to_vec();
            text.extend_from_slice(agreed);
            engine.last_logits(&text)
        }
        NearTieRoute::Writing => engine.writing_logits(prompt, agreed),
    }
    .unwrap_or_else(|e| panic!("near-tie probe on the {}: {e}", route.name()))
}

pub fn bf16(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// One BF16 ulp at `x`'s magnitude (`flash_next_forward_gpu.rs`'s rule).
pub fn bf16_ulp(x: f32) -> f32 {
    let exponent = ((x.abs().to_bits() >> 23) & 0xff) as i32 - 127;
    2f32.powi(exponent - 7)
}

/// A row's pick as the engine draws it -- the lowest id among equal maxima
/// (the vendored argmax's rule) -- and its value.
pub fn argmax(row: &[u16]) -> (u32, f32) {
    let (mut best, mut first) = (0u32, f32::NEG_INFINITY);
    for (id, &bits) in row.iter().enumerate() {
        let v = bf16(bits);
        if v > first {
            first = v;
            best = id as u32;
        }
    }
    (best, first)
}

/// `target`'s log-probability under `row` (a log-softmax, accumulated in
/// f64).
pub fn log_prob(row: &[u16], target: u32) -> f64 {
    let (_, top) = argmax(row);
    let sum: f64 = row.iter().map(|&b| (f64::from(bf16(b)) - f64::from(top)).exp()).sum();
    f64::from(bf16(row[target as usize])) - f64::from(top) - sum.ln()
}

/// One teacher-forced row pair: the plain route's (`off`) and the wide
/// verify round's (`on`) after the same tokens.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RowDrift {
    /// The largest |on - off| over the vocabulary, in logits.
    pub max_abs: f32,
    /// `max_abs` in BF16 ulps at `off`'s largest magnitude.
    pub ulps: f32,
    /// The id that moved most (the lowest among equals).
    pub worst: u32,
    pub pick_off: u32,
    pub pick_on: u32,
    /// `off[pick_off] - off[pick_on]` in the same ulps: 0 when the picks agree.
    pub gap_ulps: f32,
}

pub fn row_drift(off: &[u16], on: &[u16]) -> RowDrift {
    assert_eq!(off.len(), on.len(), "rows of different vocabularies");
    let scale = off.iter().map(|&b| bf16(b).abs()).fold(0f32, f32::max);
    let ulp = bf16_ulp(scale);
    let (mut worst, mut max_abs) = (0u32, 0f32);
    for (id, (&a, &b)) in off.iter().zip(on).enumerate() {
        let moved = (bf16(a) - bf16(b)).abs();
        if moved > max_abs {
            (worst, max_abs) = (id as u32, moved);
        }
    }
    let (pick_off, top) = argmax(off);
    let (pick_on, _) = argmax(on);
    RowDrift { max_abs, ulps: max_abs / ulp, worst, pick_off, pick_on, gap_ulps: (top - bf16(off[pick_on as usize])) / ulp }
}

/// Within `tolerance_ulps` every logit, and a different pick only where the
/// plain row rates the two picks within `pick_gap_ulps` (a near tie). A line
/// naming the excess otherwise.
pub fn within(drift: &RowDrift, tolerance_ulps: f32, pick_gap_ulps: f32) -> Result<(), String> {
    if drift.ulps > tolerance_ulps {
        return Err(format!("a logit moved {} ({} ulps, past {tolerance_ulps})", drift.max_abs, drift.ulps));
    }
    if drift.pick_off != drift.pick_on && drift.gap_ulps > pick_gap_ulps {
        return Err(format!(
            "the pick moved from {} to {}, {} ulps apart in the plain row (past {pick_gap_ulps})",
            drift.pick_off, drift.pick_on, drift.gap_ulps
        ));
    }
    Ok(())
}

/// The head's first-draft acceptance at a wide budget, `(accepted, offered)`,
/// within `band` of the same prompts' at 8 rows (`narrow`), either way. A
/// line naming both otherwise, or when either offered no first draft.
pub fn acceptance_within_band(wide: (u32, u32), narrow: (u32, u32), band: f64) -> Result<(), String> {
    if wide.1 == 0 || narrow.1 == 0 {
        return Err(format!(
            "no first draft to compare: {wide:?} against {FLASH_NEXT_DEFAULT_VERIFY_ROWS} rows' {narrow:?}"
        ));
    }
    let (w, n) = (f64::from(wide.0) / f64::from(wide.1), f64::from(narrow.0) / f64::from(narrow.1));
    if (w - n).abs() > band {
        return Err(format!(
            "first-draft acceptance {w:.3} against {FLASH_NEXT_DEFAULT_VERIFY_ROWS} rows' {n:.3} on the same prompts, past {band}"
        ));
    }
    Ok(())
}

/// [`acceptance_within_band`] over a budget's cells in one KV format, their
/// first drafts summed on either side, the same prompts on both. Every cell
/// must have offered a first draft.
pub fn budget_acceptance_within_band(cells: &[CellAcceptance], band: f64) -> Result<(), String> {
    let mut total: CellAcceptance = ((0, 0), (0, 0));
    for &(wide, narrow) in cells {
        if wide.1 == 0 || narrow.1 == 0 {
            return acceptance_within_band(wide, narrow, band);
        }
        total.0 = (total.0 .0 + wide.0, total.0 .1 + wide.1);
        total.1 = (total.1 .0 + narrow.0, total.1 .1 + narrow.1);
    }
    acceptance_within_band(total.0, total.1, band)
}

/// One lane's share of a verify round: its anchor, the drafts it verified
/// (its extent of them), the run it committed, the token that stood pending
/// after it (`None` once the lane's budget is spent), and the picks of its
/// rows, one a column, `picks[j]` after the column holding the anchor (j = 0)
/// or draft j.
pub struct LaneCommit<'a> {
    pub anchor: u32,
    pub drafts: &'a [u32],
    pub committed: &'a [u32],
    pub next: Option<u32>,
    pub picks: &'a [u32],
}

/// The greedy accept, exact at any budget whatever the routes' numerics: the
/// drafts accepted are the longest prefix each of which is the pick after the
/// column before it, the run is the anchor and those drafts, and what stands
/// pending after it is the pick after the run's last column. A line naming
/// the first disagreement otherwise.
pub fn commit_follows_argmax(lane: &LaneCommit<'_>) -> Result<(), String> {
    if lane.picks.len() <= lane.drafts.len() {
        return Err(format!("{} rows for {} drafts", lane.picks.len(), lane.drafts.len()));
    }
    let accepted = lane.drafts.iter().zip(lane.picks).take_while(|(d, p)| d == p).count();
    let mut run = vec![lane.anchor];
    run.extend_from_slice(&lane.drafts[..accepted]);
    if lane.committed != run.as_slice() {
        return Err(format!(
            "committed {:?} where the rows' picks {:?} accept {run:?} of anchor {} and drafts {:?}",
            lane.committed, lane.picks, lane.anchor, lane.drafts
        ));
    }
    match lane.next {
        Some(next) if next != lane.picks[accepted] => Err(format!(
            "{next} stands pending after the run where its last column's pick is {}",
            lane.picks[accepted]
        )),
        _ => Ok(()),
    }
}
