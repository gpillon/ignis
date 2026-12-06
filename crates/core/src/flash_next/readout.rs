//! GitHub #814 (test-only): what a DFlash2 load's drafter proposes, read
//! through [`crate::dflash2_readout`]. No serving path calls these; they
//! sit apart from the engine's serving code so that the seam guard
//! (`crates/core/tests/replay_seams_test_only.rs`) holds.

use super::*;

impl FlashNextEngine {
    /// GitHub #814 (test-only): what a DFlash2 load's drafter proposes along
    /// `tokens`, prefilled from position 0 on a fresh sequence, greedy, in
    /// pieces ending at each of `cuts` (ascending, each in 1..tokens.len()):
    /// at each cut the readout of the next round's drafts
    /// ([`crate::dflash2_readout::propose`]) for the sequence's pending token
    /// at its frontier, with that token. The drafter's window is the one the
    /// program's own prefill fed. No serving path calls it.
    #[doc(hidden)]
    #[cfg(feature = "cuda")]
    pub fn dflash2_proposals(
        &mut self,
        tokens: &[u32],
        cuts: &[usize],
    ) -> Result<Vec<(u32, crate::dflash2_readout::Dflash2Proposal)>, String> {
        let speculation = self.options.speculation.filter(|s| s.backend() == SpeculativeBackend::Dflash2);
        let window = speculation.ok_or("this engine was loaded without the DFlash2 drafter")?.draft_tokens();
        if cuts.windows(2).any(|pair| pair[0] >= pair[1]) || cuts.iter().any(|&cut| cut == 0 || cut >= tokens.len()) {
            return Err(format!("cuts {cuts:?} are not ascending in 1..{}", tokens.len()));
        }
        let mut seq = self.pool.alloc(self.options.max_context_tokens)?;
        let mut context = self.table.new_context();
        let mut from = 0usize;
        let mut out = Vec::with_capacity(cuts.len());
        for &cut in cuts {
            let piece = &tokens[from..cut];
            let mut rows = vec![0u8; piece.len() * self.table.token_bytes()];
            self.table.stage(&mut context, piece, &mut rows)?;
            let ids: Vec<i32> = piece.iter().map(|&t| t as i32).collect();
            prefill_flash_next(&self.model, &self.pool, &mut seq, &ids, from as u64, None, false, SamplingParams::greedy(), &[], Redirect::NONE, &rows, None, None, None)?;
            let anchor = seq.pending_token().ok_or("the prefill drew no pending token")? as u32;
            out.push((anchor, crate::dflash2_readout::propose(&self.model, &self.pool, &seq, window, window, false)?));
            from = cut;
        }
        Ok(out)
    }

    /// GitHub #814 (test-only): what this DFlash2 load's drafter proposes
    /// from `anchor` fed the recorded feature taps `taps` (BF16
    /// `[count][taps x hidden]`) at positions `first_position..` in place of
    /// the program's: the drafter alone, on a reference's inputs
    /// ([`crate::dflash2_readout::propose_from_taps`]), in a sequence of its
    /// own, released after.
    #[doc(hidden)]
    #[cfg(feature = "cuda")]
    pub fn dflash2_proposal_from_taps(
        &self,
        taps: &[u16],
        first_position: u64,
        anchor: u32,
    ) -> Result<crate::dflash2_readout::Dflash2Proposal, String> {
        let speculation = self.options.speculation.filter(|s| s.backend() == SpeculativeBackend::Dflash2);
        let window = speculation.ok_or("this engine was loaded without the DFlash2 drafter")?.draft_tokens();
        let geometry = self._dflash2.as_ref().ok_or("this engine holds no DFlash2 drafter")?.leaf().geometry();
        let tap_width = (geometry.taps * geometry.hidden) as usize;
        let mut seq = self.pool.alloc(self.options.max_context_tokens)?;
        crate::dflash2_readout::propose_from_taps(&self.model, &self.pool, &mut seq, taps, tap_width, first_position, anchor as i32, window)
    }

    /// GitHub #814 (test-only): the readout of the next round's drafts of a
    /// sequence a run of this DFlash2 load left standing, at its frontier.
    #[doc(hidden)]
    #[cfg(feature = "cuda")]
    pub fn dflash2_proposal_of(&self, seq: &crate::seq::Seq<'_>) -> Result<crate::dflash2_readout::Dflash2Proposal, String> {
        let speculation = self.options.speculation.filter(|s| s.backend() == SpeculativeBackend::Dflash2);
        let window = speculation.ok_or("this engine was loaded without the DFlash2 drafter")?.draft_tokens();
        crate::dflash2_readout::propose(&self.model, &self.pool, seq, window, window, false)
    }
}
