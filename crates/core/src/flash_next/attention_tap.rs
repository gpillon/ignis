//! GitHub #1010 (test-only): a prompt prefilled from position 0 with the
//! program's attention-score tap armed ([`crate::fn_attn_tap`]), what the
//! tap's GPU tests and the calibration's dump tools read. No serving path
//! calls it; it sits apart from the engine's serving code, as the readouts
//! (`readout.rs`) and the prompt chunk graphs' test (`prefill_graphs.rs`) do.

use super::*;
use crate::fn_attn_tap::{with_score_tap, AttentionScores, ScoreTap};

/// A prompt [`FlashNextEngine::tapped_prompt`] left standing: its sequence
/// after its last token, its n-gram context, and its last position's logits.
pub struct TappedPrompt<'e> {
    pub seq: crate::seq::Seq<'e>,
    pub context: NgramContext,
    pub logits: Vec<f32>,
}

impl FlashNextEngine {
    /// `tokens` prefilled from position 0 on a fresh sequence with the
    /// attention-score tap armed as `tap` names, drawing greedily at the last
    /// position: the standing prompt and the scores.
    ///
    /// A text prompt takes the leaf's route, its n-gram rows gathered when
    /// its first chunk asks for them; a multimodal one (`multimodal`) its
    /// three axes and its media columns. The program cuts the prompt in
    /// chunks of the load's width. A text prompt whose last chunk would be
    /// one token is sent as two spans, its last two tokens apart: a one-token
    /// chunk past the dense threshold under hq-e8-2b reads its keys by list,
    /// where no key it does not list is read, and the tap refuses it by name.
    ///
    /// Test-only: `tests/qwen4_attention_tap_gpu.rs` and the server's
    /// calibration dumps. No serving path calls it.
    #[doc(hidden)]
    pub fn tapped_prompt(
        &self,
        tokens: &[u32],
        multimodal: Option<MultimodalPrefill<'_>>,
        tap: &ScoreTap,
    ) -> Result<(TappedPrompt<'_>, AttentionScores), String> {
        if tokens.is_empty() || tap.query >= tokens.len() as u64 {
            return Err(format!("the tap's query {} is not a position of the {}-token prompt", tap.query, tokens.len()));
        }
        let mut seq = self.pool.alloc(self.options.max_context_tokens)?;
        let mut context = self.table.new_context();
        let (prefilled, scores) = with_score_tap(tap, || -> Result<Vec<f32>, String> {
            if let Some(span) = multimodal {
                let mut rows = vec![0u8; tokens.len() * self.table.token_bytes()];
                self.table.stage(&mut context, tokens, &mut rows)?;
                let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
                let mut logits = vec![0f32; self.vocab()];
                prefill_flash_next(
                    &self.model,
                    &self.pool,
                    &mut seq,
                    &ids,
                    0,
                    None,
                    false,
                    SamplingParams::greedy(),
                    &[],
                    Redirect::NONE,
                    &rows,
                    Some(span),
                    None,
                    Some(&mut logits),
                )?;
                return Ok(logits);
            }
            let chunk = self.options.prefill_chunk_tokens as usize;
            let cut = if tokens.len() > chunk && tokens.len() % chunk == 1 { tokens.len() - 2 } else { tokens.len() };
            let mut logits = self.tapped_text_span(&mut seq, &mut context, &tokens[..cut])?;
            if cut < tokens.len() {
                logits = self.tapped_text_span(&mut seq, &mut context, &tokens[cut..])?;
            }
            Ok(logits)
        })?;
        let logits = prefilled?;
        Ok((TappedPrompt { seq, context, logits }, scores))
    }

    /// `tokens` as one span at `seq`'s frontier on the leaf's route, drawing
    /// greedily at its last position: that position's logits.
    fn tapped_text_span(
        &self,
        seq: &mut crate::seq::Seq<'_>,
        context: &mut NgramContext,
        tokens: &[u32],
    ) -> Result<Vec<f32>, String> {
        let start = seq.stats().position;
        let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let mut logits = vec![0f32; self.vocab()];
        let table = &self.table;
        let mut fill = |out: &mut [u8]| table.stage(context, tokens, out);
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
}
