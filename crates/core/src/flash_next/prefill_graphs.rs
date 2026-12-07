//! GitHub #878 (test-only): what `tests/flash_next_prefill_graphs_gpu.rs`
//! drives to hold a prompt chunk run as a captured graph to the eager one: a
//! fresh sequence, spans prefilled at its frontier, and the load's graphs
//! turned on or off. No serving path calls these; they sit apart from the
//! engine's serving code, as the readouts (`readout.rs`, #814) and the
//! writing route (`writing.rs`, #872) do.

use super::*;

impl FlashNextEngine {
    /// GitHub #878: a fresh sequence of this load and its n-gram context, for
    /// a test that prefills it span by span ([`Self::span_at`]). Test-only:
    /// `tests/flash_next_prefill_graphs_gpu.rs`. No serving path calls it.
    #[doc(hidden)]
    pub fn sequence(&self) -> Result<(crate::seq::Seq<'_>, NgramContext), String> {
        Ok((self.pool.alloc(self.options.max_context_tokens)?, self.table.new_context()))
    }

    /// GitHub #878: `tokens` prefilled as one span at `seq`'s frontier on the
    /// leaf's route (`step::prefill_flash_next_deferred`, its n-gram rows
    /// gathered on `context` when its first chunk asks for them, the fill
    /// acting as `deferred`'s round 0 first), drawing greedily at its last
    /// position: that position's logits. Test-only, as [`Self::span`] is:
    /// `tests/flash_next_prefill_graphs_gpu.rs`. No serving path calls it.
    #[doc(hidden)]
    pub fn span_at(
        &self,
        seq: &mut crate::seq::Seq<'_>,
        context: &mut NgramContext,
        tokens: &[u32],
        deferred: DeferredRows,
    ) -> Result<Vec<f32>, String> {
        let start = seq.stats().position;
        let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let mut logits = vec![0f32; self.vocab()];
        let table = &self.table;
        let mut fill = |out: &mut [u8]| {
            deferred.before(0)?;
            table.stage(context, tokens, out)
        };
        prefill_flash_next_deferred(
            &self.model,
            &self.pool,
            seq,
            &ids,
            start,
            None,
            false,
            SamplingParams::greedy(),
            &[],
            Redirect::NONE,
            &mut fill,
            None,
            None,
            Some(&mut logits),
        )?;
        Ok(logits)
    }

    /// GitHub #878: what this load's prompt chunk graphs did
    /// (`step::flash_next_prefill_graphs`), then `on` turns them on or off.
    /// Test-only: `tests/flash_next_prefill_graphs_gpu.rs` holds the graphed
    /// chunks to the eager ones. No serving path calls it.
    #[doc(hidden)]
    pub fn prefill_graphs(&self, on: Option<bool>) -> Result<crate::step::PrefillGraphs, String> {
        crate::step::flash_next_prefill_graphs(&self.model, on)
    }
}
