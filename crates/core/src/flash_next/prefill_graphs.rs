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

    /// GitHub #1032: a sequence standing at the end of `prefix`, as a request
    /// that claims it does. Test-only: `tests/qwen4_resumed_prompt_gpu.rs`. No
    /// serving path calls it.
    #[doc(hidden)]
    pub fn claimant<'a>(&'a self, prefix: &crate::seq::SeqPrefix<'a>) -> Result<crate::seq::Seq<'a>, String> {
        self.pool.alloc_shared(self.options.max_context_tokens, prefix)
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
            false,
            0,
            0,
            LaneDraw::free(SamplingParams::greedy()),
            &mut fill,
            None,
            None,
            Some(&mut logits),
        )?;
        Ok(logits)
    }

    /// GitHub #951: `tokens` prefilled as one span at `seq`'s frontier as
    /// the server sends a long prompt's spans: with the prompt's `next`
    /// token, drawing nothing (`step::prefill_flash_next_deferred`'s
    /// `next_prompt_token`), or, with `None`, drawing greedily at its last
    /// position, whose logits it returns. Its n-gram rows as
    /// [`Self::span_at`]'s; `next_span` the tokens of the span the server
    /// sends next, or 0 (`step::prefill_flash_next_deferred`'s, a hint the
    /// program readies that span's graph by); `drafter_floor` the first
    /// position a later DFlash2 window reads, or 0. Test-only:
    /// `tests/flash_next_prefill_graphs_gpu.rs`. No serving path calls it.
    #[doc(hidden)]
    pub fn span_served(
        &self,
        seq: &mut crate::seq::Seq<'_>,
        context: &mut NgramContext,
        tokens: &[u32],
        next: Option<u32>,
        next_span: u32,
        drafter_floor: u64,
        deferred: DeferredRows,
    ) -> Result<Option<Vec<f32>>, String> {
        if next.is_none() {
            return self.span_at(seq, context, tokens, deferred).map(Some);
        }
        let start = seq.stats().position;
        let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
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
            next,
            false,
            false,
            next_span,
            drafter_floor,
            LaneDraw::free(SamplingParams::greedy()),
            &mut fill,
            None,
            None,
            None,
        )?;
        Ok(None)
    }

    /// GitHub #878: what this load's prompt chunk graphs did
    /// (`step::flash_next_prefill_graphs`), then `on` turns them on or off
    /// (or, GitHub #951, on checking each exec readied ahead).
    /// Test-only: `tests/flash_next_prefill_graphs_gpu.rs` holds the graphed
    /// chunks to the eager ones. No serving path calls it.
    #[doc(hidden)]
    pub fn prefill_graphs(&self, on: impl Into<crate::step::PrefillGraphsSwitch>) -> Result<crate::step::PrefillGraphs, String> {
        crate::step::flash_next_prefill_graphs(&self.model, on)
    }
}
