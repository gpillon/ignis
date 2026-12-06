//! The DFlash2 proposal readout (GitHub #267, `kernel/include/ignis_dflash2_readout.h`):
//! what the drafter would propose if a verify round started at a sequence's
//! current state, read without running the round.
//!
//! A measurement seam, not a serving one -- the `out_span_logits` precedent
//! ([`crate::step::prefill_program_span_logits`]). The replay of recorded agent
//! turns (`crates/runtime/examples/dflash2_replay.rs`) walks a turn's recorded
//! text: it reads the drafter's proposals here, counts how many of them the
//! recorded text accepts, and advances the sequence by a teacher-forced round
//! ([`crate::step::decode_program_verify_forced`]) that commits the recorded
//! text. A live round cannot do that walk, because it commits what the
//! target samples, not what the recording says.
//!
//! Beside the drafts it returns what the selector read to choose them -- each
//! draft column's 16 candidates, their proposal-head logits and the lattice's
//! transition scores -- so a different selection rule can be walked over the
//! same lattice on the host ([`Dflash2Proposal::walk`] is today's rule).
//!
//! GitHub #577: under the sampled draft (ADR 0090) a sampling lane draws its
//! drafts, so [`propose_sampled`] reads them as the lane's next round draws
//! them, with the distribution q each was drawn from
//! ([`Dflash2Proposal::q`]); [`propose`] reads a greedy lane's, the walk's,
//! with q one-hot on them.

/// The selector's candidates per draft column (`kDflash2SelectorTopK`).
pub const TOP_K: usize = crate::dflash2_geometry::SELECTOR_TOP_K;

/// One readout: the drafter's proposals at a sequence's frontier for one
/// anchor, and the lattice the selector walked to choose them. `k` is the
/// load's draft window; every per-column table has `k` rows.
#[derive(Debug, Clone, PartialEq)]
pub struct Dflash2Proposal {
    /// The drafts the round verifies, `[k]`: the selector walk's, or a
    /// sampling lane's drawn ones under the sampled draft.
    pub drafts: Vec<i32>,
    /// Each draft column's top-16 token ids, `[k][16]`, in the proposal
    /// head's descending order.
    pub candidate_ids: Vec<i32>,
    /// Their proposal-head logits (the selector's unary term), `[k][16]`.
    pub candidate_logits: Vec<f32>,
    /// The transition scores, `[k][16 pred][16 succ]`: successor candidate
    /// `succ` of column `s` after predecessor candidate `pred` of column
    /// `s - 1` (column 0 follows the anchor, so its `pred` rows are equal).
    pub scores: Vec<f32>,
    /// The proposal head's logits over the vocabulary, BF16 `[k][vocab]`,
    /// when asked for.
    pub drafter_logits: Option<Vec<u16>>,
    /// GitHub #577: the drafter's distribution q over each column's 16
    /// candidates, `[k][16]` in the candidates' order, that the column's
    /// draft was drawn from (after the draft drawn at the column before it);
    /// one-hot on the draft where nothing is drawn -- the fixed draft, a
    /// greedy lane.
    pub q: Vec<f32>,
}

impl Dflash2Proposal {
    /// The draft window `k` the readout was taken at.
    pub fn window(&self) -> usize {
        self.drafts.len()
    }

    /// Column `column`'s 16 candidate ids.
    pub fn candidates(&self, column: usize) -> &[i32] {
        &self.candidate_ids[column * TOP_K..(column + 1) * TOP_K]
    }

    /// Column `column`'s q over its 16 candidates ([`Self::q`]).
    pub fn q(&self, column: usize) -> &[f32] {
        &self.q[column * TOP_K..(column + 1) * TOP_K]
    }

    /// The probability q gives column `column`'s draft.
    pub fn draft_q(&self, column: usize) -> f32 {
        crate::sampled_draft::Distribution::new(self.candidates(column), self.q(column)).prob(self.drafts[column])
    }

    /// The transition score of successor `succ` at `column` after predecessor
    /// `pred`.
    pub fn score(&self, column: usize, pred: usize, succ: usize) -> f32 {
        self.scores[(column * TOP_K + pred) * TOP_K + succ]
    }

    /// The selector's walk over these scores, as the vendored
    /// `dflash2_selector_walk` states it: from predecessor 0, each column
    /// takes the successor with the highest score after the previous
    /// column's choice, ties toward the smaller index. Returns the chosen
    /// candidate index per column; the drafts are the candidates at them.
    pub fn walk(&self) -> Vec<usize> {
        let mut pred = 0usize;
        (0..self.window())
            .map(|column| {
                let mut best = 0usize;
                let mut best_score = f32::NEG_INFINITY;
                for succ in 0..TOP_K {
                    let score = self.score(column, pred, succ);
                    if score > best_score {
                        best_score = score;
                        best = succ;
                    }
                }
                pred = best;
                best
            })
            .collect()
    }
}

/// The leaf's struct, plain `repr(C)` with no kernel behind it, so its layout
/// pin runs in the CPU suite.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
mod abi {
    /// 1:1 with `struct ignis_dflash2_readout`.
    #[repr(C)]
    pub struct IgnisDflash2Readout {
        pub size: u32,
        pub window: u32,
        pub extent: u32,
        pub out_drafts: *mut i32,
        pub out_candidate_ids: *mut i32,
        pub out_candidate_logits: *mut f32,
        pub out_scores: *mut f32,
        pub out_drafter_logits: *mut u16,
        /// GitHub #577: a `struct ignis_sampling_params` (the step ABI's,
        /// `crate::step`), or null: a greedy lane.
        pub sampling: *const std::ffi::c_void,
        pub out_q: *mut f32,
    }
}

#[cfg(feature = "cuda")]
mod ffi {
    use std::os::raw::c_char;

    use super::abi::IgnisDflash2Readout;
    use crate::model_load::ffi::IgnisModel;
    use crate::seq::ffi::{IgnisSeq, IgnisSeqPool};

    unsafe extern "C" {
        pub fn ignis_dflash2_readout(
            model: *mut IgnisModel,
            pool: *mut IgnisSeqPool,
            seq: *const IgnisSeq,
            readout: *const IgnisDflash2Readout,
        ) -> i32;
        pub fn ignis_dflash2_readout_taps(
            model: *mut IgnisModel,
            pool: *mut IgnisSeqPool,
            seq: *mut IgnisSeq,
            taps: *const u16,
            count: u32,
            first_position: u64,
            anchor: i32,
            readout: *const IgnisDflash2Readout,
        ) -> i32;
        pub fn ignis_verify_readout_logits(model: *mut IgnisModel, lanes: u32, window: u32, out_logits: *mut u16) -> i32;
        pub fn ignis_verify_readout_mixed_logits(
            model: *mut IgnisModel,
            window: u32,
            extended_lanes: u32,
            base_lanes: u32,
            out_logits: *mut u16,
        ) -> i32;
        pub fn ignis_decode_readout_logits(model: *mut IgnisModel, lanes: u32, out_logits: *mut u16) -> i32;
        pub fn ignis_dflash2_readout_last_error() -> *const c_char;
    }
}

#[cfg(feature = "cuda")]
fn last_error() -> String {
    let message = unsafe { std::ffi::CStr::from_ptr(ffi::ignis_dflash2_readout_last_error()) };
    message.to_string_lossy().into_owned()
}

/// The drafter's proposals for `sequence` at its frontier, as its next verify
/// round with `extent` draft columns would compute them for a greedy lane:
/// the proposals that round verifies.
///
/// `window` is the load's draft window ([`crate::Speculation::draft_tokens`]),
/// which sizes the outputs; the leaf refuses any other. GitHub #692: on a
/// DFlash2 load past [`crate::speculation::BASE_SHAPE_DRAFT_TOKENS`] drafts it names
/// the round shape read: the load's window, its extended shape, or the base
/// shape's window, the forward its base rounds run. `extent` is at most
/// that. With `with_logits`, the proposal head's whole logits come back too
/// (4 MB a readout at window 7). Nothing the sequence or any other one reads
/// is written; the leaf refuses a sequence whose window does not stand at its
/// frontier.
#[cfg(feature = "cuda")]
pub fn propose(
    model: &crate::model_load::Model,
    pool: &crate::seq::SeqPool,
    sequence: &crate::seq::Seq<'_>,
    extent: u32,
    window: u32,
    with_logits: bool,
) -> Result<Dflash2Proposal, String> {
    read(model, pool, sequence, extent, window, with_logits, None)
}

/// [`propose`] for a lane that samples with `sampling` (GitHub #577): under
/// the sampled draft its next round draws its drafts, from the drafter's
/// distribution at its temperature times the load's factor with the uniforms
/// of its seed at its frontier, and these are those draws, each with its q.
/// Under the fixed draft, or at temperature 0, the walk's drafts, as
/// [`propose`] reads them.
#[cfg(feature = "cuda")]
pub fn propose_sampled(
    model: &crate::model_load::Model,
    pool: &crate::seq::SeqPool,
    sequence: &crate::seq::Seq<'_>,
    extent: u32,
    window: u32,
    with_logits: bool,
    sampling: crate::step::SamplingParams,
) -> Result<Dflash2Proposal, String> {
    read(model, pool, sequence, extent, window, with_logits, Some(sampling))
}

#[cfg(feature = "cuda")]
fn read(
    model: &crate::model_load::Model,
    pool: &crate::seq::SeqPool,
    sequence: &crate::seq::Seq<'_>,
    extent: u32,
    window: u32,
    with_logits: bool,
    sampling: Option<crate::step::SamplingParams>,
) -> Result<Dflash2Proposal, String> {
    let k = window as usize;
    let vocab = crate::compute::ModelConfig::qwen38_27b().vocab as usize;
    let mut drafts = vec![-1i32; k];
    let mut candidate_ids = vec![-1i32; k * TOP_K];
    let mut candidate_logits = vec![0f32; k * TOP_K];
    let mut scores = vec![0f32; k * TOP_K * TOP_K];
    let mut drafter_logits = with_logits.then(|| vec![0u16; k * vocab]);
    let mut q = vec![0f32; k * TOP_K];
    let sampling = sampling.map(crate::step::SamplingParams::to_ffi);
    let readout = abi::IgnisDflash2Readout {
        size: std::mem::size_of::<abi::IgnisDflash2Readout>() as u32,
        window,
        extent,
        out_drafts: drafts.as_mut_ptr(),
        out_candidate_ids: candidate_ids.as_mut_ptr(),
        out_candidate_logits: candidate_logits.as_mut_ptr(),
        out_scores: scores.as_mut_ptr(),
        out_drafter_logits: drafter_logits.as_mut().map_or(std::ptr::null_mut(), |v| v.as_mut_ptr()),
        sampling: sampling.as_ref().map_or(std::ptr::null(), |s| (s as *const crate::step::ffi::IgnisSamplingParams).cast()),
        out_q: q.as_mut_ptr(),
    };
    if extent > window {
        return Err(format!("dflash2 readout: extent {extent} is past the window {window}"));
    }
    let rc = unsafe { ffi::ignis_dflash2_readout(model.handle(), pool.handle(), sequence.handle(), &readout) };
    if rc != 0 {
        return Err(last_error());
    }
    Ok(Dflash2Proposal {
        drafts,
        candidate_ids,
        candidate_logits,
        scores,
        drafter_logits,
        q,
    })
}

/// GitHub #814 (test-only): the drafter of a Flash-Next program's DFlash2
/// load fed recorded feature taps (`taps`, BF16 `[count][tap_width]`, a
/// column's taps concatenated, at positions `first_position..`) in a fresh
/// `sequence`'s window, then its
/// proposals from `anchor` at the window's end, at the load's `window`: the
/// drafter alone on a reference's inputs. `sequence` keeps only its window:
/// release it after.
#[cfg(feature = "cuda")]
pub fn propose_from_taps(
    model: &crate::model_load::Model,
    pool: &crate::seq::SeqPool,
    sequence: &mut crate::seq::Seq<'_>,
    taps: &[u16],
    tap_width: usize,
    first_position: u64,
    anchor: i32,
    window: u32,
) -> Result<Dflash2Proposal, String> {
    let k = window as usize;
    let mut drafts = vec![-1i32; k];
    let mut candidate_ids = vec![-1i32; k * TOP_K];
    let mut candidate_logits = vec![0f32; k * TOP_K];
    let mut scores = vec![0f32; k * TOP_K * TOP_K];
    let readout = abi::IgnisDflash2Readout {
        size: std::mem::size_of::<abi::IgnisDflash2Readout>() as u32,
        window,
        extent: window,
        out_drafts: drafts.as_mut_ptr(),
        out_candidate_ids: candidate_ids.as_mut_ptr(),
        out_candidate_logits: candidate_logits.as_mut_ptr(),
        out_scores: scores.as_mut_ptr(),
        out_drafter_logits: std::ptr::null_mut(),
        sampling: std::ptr::null(),
        out_q: std::ptr::null_mut(),
    };
    if tap_width == 0 || taps.is_empty() || taps.len() % tap_width != 0 {
        return Err(format!("dflash2 readout: {} tap values are no whole columns of {tap_width}", taps.len()));
    }
    let count = (taps.len() / tap_width) as u32;
    let rc = unsafe {
        ffi::ignis_dflash2_readout_taps(
            model.handle(),
            pool.handle(),
            sequence.handle(),
            taps.as_ptr(),
            count,
            first_position,
            anchor,
            &readout,
        )
    };
    if rc != 0 {
        return Err(last_error());
    }
    let q = (0..k * TOP_K).map(|i| if candidate_ids[i] == drafts[i / TOP_K] { 1.0 } else { 0.0 }).collect();
    Ok(Dflash2Proposal { drafts, candidate_ids, candidate_logits, scores, drafter_logits: None, q })
}

/// The most recent verify round's target logits for its first `lanes` lanes,
/// BF16 `[lanes][window + 1][vocab]`: row `j` of a lane is the target's
/// distribution after its column `j` (its anchor, then its drafts), as the
/// round's accept read it. Valid until the model's next verify round.
/// `window` sizes the copy and must be the load's: the leaf refuses another.
///
/// GitHub #692: `window` names the round shape read. On a DFlash2 load past
/// [`crate::speculation::BASE_SHAPE_DRAFT_TOKENS`] drafts it is the load's window, the
/// extended shape's (at most its lanes), or the base shape's; the two shapes
/// write one buffer at their own strides, so the leaf refuses the read unless
/// the latest verify round ran the shape named.
#[cfg(feature = "cuda")]
pub fn verify_logits(model: &crate::model_load::Model, lanes: u32, window: u32) -> Result<Vec<u16>, String> {
    let vocab = crate::compute::ModelConfig::qwen38_27b().vocab as usize;
    let mut logits = vec![0u16; lanes as usize * (window as usize + 1) * vocab];
    let rc = unsafe { ffi::ignis_verify_readout_logits(model.handle(), lanes, window, logits.as_mut_ptr()) };
    if rc != 0 {
        return Err(last_error());
    }
    Ok(logits)
}

/// GitHub #717 (spec #711, test-only): the most recent verify round's target
/// logits where it was a mixed round whose mix the caller forced, `extended[i]`
/// lane `i`'s round shape as [`crate::step::TeacherForcing::lane_shapes`] or
/// [`crate::step::decode_program_verify_mixed`] named it: each lane's rows in
/// the caller's order, BF16 `[its shape's window + 1][vocab]`, row `j` the
/// target's distribution after its column `j`, as the round's accept read it.
/// The leaf gives the round's rows, its extended lanes first and its base
/// lanes after them, each group in the caller's order, as a forced mix lays
/// them out (`kernel/include/ignis_dflash2_readout.h`); it refuses unless the
/// most recent verify round was mixed and of the mix `extended` makes.
/// `window` is the load's draft window, the extended shape's. Valid until the
/// model's next verify round.
#[cfg(feature = "cuda")]
pub fn mixed_verify_logits(model: &crate::model_load::Model, window: u32, extended: &[bool]) -> Result<Vec<Vec<u16>>, String> {
    let vocab = crate::compute::ModelConfig::qwen38_27b().vocab as usize;
    let rows_of = |lane_extended: bool| {
        if lane_extended { window as usize + 1 } else { crate::speculation::BASE_SHAPE_DRAFT_TOKENS as usize + 1 }
    };
    let extended_lanes = extended.iter().filter(|&&lane| lane).count();
    let base_lanes = extended.len() - extended_lanes;
    let columns: usize = extended.iter().map(|&lane| rows_of(lane)).sum();
    let mut logits = vec![0u16; columns * vocab];
    let rc = unsafe {
        ffi::ignis_verify_readout_mixed_logits(
            model.handle(),
            window,
            extended_lanes as u32,
            base_lanes as u32,
            logits.as_mut_ptr(),
        )
    };
    if rc != 0 {
        return Err(last_error());
    }
    // The round's rows: the extended lanes in the caller's order, then the
    // base lanes in it.
    let order = (0..extended.len()).filter(|&i| extended[i]).chain((0..extended.len()).filter(|&i| !extended[i]));
    let mut lanes: Vec<Vec<u16>> = vec![Vec::new(); extended.len()];
    let mut row = 0;
    for i in order {
        let count = rows_of(extended[i]);
        lanes[i] = logits[row * vocab..(row + count) * vocab].to_vec();
        row += count;
    }
    Ok(lanes)
}

/// GitHub #692 (test-only): the most recent plain round's logits for its first
/// `lanes` lanes, BF16 `[lanes][vocab]`: lane `i`'s distribution of its
/// successor, as the round's draw read it -- speculation off's rows, which the
/// verify round's numerical class is measured against. Valid until the
/// model's next round or prefill draw; `lanes` at most the load's decode lanes.
#[cfg(feature = "cuda")]
pub fn plain_round_logits(model: &crate::model_load::Model, lanes: u32) -> Result<Vec<u16>, String> {
    let vocab = crate::compute::ModelConfig::qwen38_27b().vocab as usize;
    let mut logits = vec![0u16; lanes as usize * vocab];
    let rc = unsafe { ffi::ignis_decode_readout_logits(model.handle(), lanes, logits.as_mut_ptr()) };
    if rc != 0 {
        return Err(last_error());
    }
    Ok(logits)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A two-column lattice worked by hand: column 0's best successor is
    /// candidate 3; after it, column 1's best is candidate 5, though after
    /// predecessor 0 it would have been candidate 1.
    fn two_column_lattice() -> Dflash2Proposal {
        let mut scores = vec![0f32; 2 * TOP_K * TOP_K];
        for pred in 0..TOP_K {
            scores[pred * TOP_K + 3] = 2.0;
        }
        scores[(TOP_K + 0) * TOP_K + 1] = 9.0;
        scores[(TOP_K + 3) * TOP_K + 5] = 4.0;
        scores[(TOP_K + 3) * TOP_K + 1] = 1.0;
        Dflash2Proposal {
            drafts: vec![103, 205],
            candidate_ids: (0..2 * TOP_K as i32).map(|i| (i / TOP_K as i32 + 1) * 100 + i % TOP_K as i32).collect(),
            candidate_logits: vec![0.0; 2 * TOP_K],
            scores,
            drafter_logits: None,
            q: vec![0.0; 2 * TOP_K],
        }
    }

    #[test]
    fn the_walk_follows_the_previous_columns_choice() {
        let proposal = two_column_lattice();
        let path = proposal.walk();
        assert_eq!(path, vec![3, 5]);
        let drafts: Vec<i32> = path.iter().enumerate().map(|(s, &i)| proposal.candidates(s)[i]).collect();
        assert_eq!(drafts, proposal.drafts);
    }

    #[test]
    fn the_walk_breaks_ties_toward_the_smaller_index() {
        let mut proposal = two_column_lattice();
        proposal.scores.iter_mut().for_each(|s| *s = 1.5);
        assert_eq!(proposal.walk(), vec![0, 0]);
    }

    /// uint32 size, window and extent, padding, then five pointers, and
    /// GitHub #577's two after them; the leaf pins the same numbers
    /// (kernel/include/ignis_dflash2_readout.h) and refuses any other `size`.
    #[test]
    fn the_readout_mirror_is_the_leaf_structs_layout() {
        assert_eq!(std::mem::size_of::<abi::IgnisDflash2Readout>(), 72);
        assert_eq!(std::mem::offset_of!(abi::IgnisDflash2Readout, window), 4);
        assert_eq!(std::mem::offset_of!(abi::IgnisDflash2Readout, out_drafts), 16);
        assert_eq!(std::mem::offset_of!(abi::IgnisDflash2Readout, out_drafter_logits), 48);
        assert_eq!(std::mem::offset_of!(abi::IgnisDflash2Readout, sampling), 56);
        assert_eq!(std::mem::offset_of!(abi::IgnisDflash2Readout, out_q), 64);
    }

    #[test]
    fn a_drafts_q_is_its_candidates_entry() {
        let mut proposal = two_column_lattice();
        proposal.q[3] = 0.75;
        proposal.q[4] = 0.25;
        proposal.q[TOP_K + 5] = 1.0;
        assert_eq!((proposal.draft_q(0), proposal.draft_q(1)), (0.75, 1.0));
        assert_eq!(proposal.q(1)[5], 1.0);
    }
}
