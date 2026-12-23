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

/// GitHub #1019 (test-only): a prefix [`FlashNextEngine::tapped_prefix`]
/// prefilled once, kept as `kept`, and its n-gram context at its end.
pub struct TappedPrefix<'e> {
    kept: Kept<'e>,
    context: NgramContext,
    tokens: usize,
}

/// How a [`TappedPrefix`] keeps its prefilled sequence for the prompts over it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefixKeep {
    /// A prompt checkpoint in retained slot 0, each prompt claiming it.
    Checkpoint,
    /// A host snapshot of the whole sequence, each prompt restoring it.
    Snapshot,
}

enum Kept<'e> {
    Checkpoint(crate::seq::SeqCheckpoint<'e>),
    Snapshot(Vec<u8>),
}

impl TappedPrefix<'_> {
    /// The prefix's length in tokens.
    pub fn tokens(&self) -> usize {
        self.tokens
    }
}

/// The KV pool's page, in tokens: a prefix must reach past its first.
const PAGE_TOKENS: usize = 64;
/// What a sequence over a prefix reserves past its own tokens.
const RESERVE_PAST: usize = 2 * PAGE_TOKENS;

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

    /// GitHub #1019 (test-only): `tokens` prefilled once on a fresh sequence,
    /// nothing tapped, and kept as a **prompt checkpoint** in retained slot
    /// 0, so that each prompt extending it ([`Self::tapped_prompt_after`])
    /// prefills only its own tokens — as the served shortlist reads a
    /// window's questions and its content-free baseline over one prefix.
    /// `next`, when given, is the token every such prompt holds right after
    /// `tokens`; `keep` says how the prefilled sequence is kept for them.
    ///
    /// The load needs a retained slot (`retained_device_slots` or
    /// `retained_host_slots` at least 1), and one prefix stands at a time:
    /// drop it before the next.
    #[doc(hidden)]
    pub fn tapped_prefix(&self, tokens: &[u32], next: Option<u32>, keep: PrefixKeep) -> Result<TappedPrefix<'_>, String> {
        if tokens.len() <= PAGE_TOKENS {
            return Err(format!("a shared prefix of {} tokens sits inside its first page", tokens.len()));
        }
        let mut seq = self.pool.alloc((tokens.len() + RESERVE_PAST) as u32)?;
        let mut context = self.table.new_context();
        let start = seq.stats().position;
        let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let table = &self.table;
        let mut fill = |out: &mut [u8]| table.stage(&mut context, tokens, out);
        prefill_flash_next_deferred(
            &self.model,
            &self.pool,
            &mut seq,
            &ids,
            start,
            next,
            false,
            false,
            0,
            0,
            LaneDraw::free(SamplingParams::greedy()),
            &mut fill,
            None,
            None,
            None,
        )?;
        let kept = match keep {
            PrefixKeep::Snapshot => Kept::Snapshot(seq.snapshot().map_err(|e| format!("snapshot the shared prefix: {e}"))?),
            PrefixKeep::Checkpoint => Kept::Checkpoint(
                seq.capture_checkpoint(tokens.len() as u32, 0)
                    .map_err(|e| format!("capture the shared prefix's checkpoint: {e}"))?,
            ),
        };
        drop(seq);
        Ok(TappedPrefix { kept, context, tokens: tokens.len() })
    }

    /// GitHub #1019 (test-only): a prompt that extends `prefix` by `suffix`,
    /// prefilled from the prefix's checkpoint with the attention-score tap
    /// armed as `tap` names (its query and span count from position 0 of the
    /// whole prompt): the standing prompt and the scores, as
    /// [`Self::tapped_prompt`] gives them for the whole prompt.
    #[doc(hidden)]
    pub fn tapped_prompt_after<'e>(
        &'e self,
        prefix: &TappedPrefix<'e>,
        suffix: &[u32],
        tap: &ScoreTap,
    ) -> Result<(TappedPrompt<'e>, AttentionScores), String> {
        let total = prefix.tokens + suffix.len();
        if suffix.len() < 2 || tap.query < prefix.tokens as u64 || tap.query >= total as u64 {
            return Err(format!(
                "the tap's query {} is not a position of the {}-token suffix after the {}-token prefix",
                tap.query,
                suffix.len(),
                prefix.tokens
            ));
        }
        let reserve = (total + RESERVE_PAST) as u32;
        let mut seq = match &prefix.kept {
            Kept::Checkpoint(checkpoint) => self.pool.alloc_from_checkpoint(reserve, checkpoint)?,
            Kept::Snapshot(blob) => {
                let mut seq = self.pool.alloc(reserve)?;
                seq.restore(blob).map_err(|e| format!("restore the shared prefix: {e}"))?;
                seq
            }
        };
        let mut context = prefix.context.clone();
        let (prefilled, scores) = with_score_tap(tap, || self.tapped_text_span(&mut seq, &mut context, suffix))?;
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
            LaneDraw::free(SamplingParams::greedy()),
            &mut fill,
            None,
            None,
            Some(&mut logits),
        )?;
        Ok(logits)
    }
}
