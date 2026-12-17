//! GitHub #872 (test-only): the KLD gate's writing route on the engine. Lanes
//! walk held-out texts teacher-forced through the load's own rounds -- its
//! plain rounds on a load without speculation, its verify rounds on a
//! verify-only one -- every position's logits copied out as the round read
//! them, whatever the target would have picked there
//! ([`crate::step::decode_flash_next_forced`],
//! [`crate::step::decode_flash_next_verify_forced`]). No serving path calls
//! these; they sit apart from the engine's serving code so that the seam guard
//! (`crates/core/tests/core_cpu/replay_seams_test_only.rs`) holds.
//!
//! GitHub #847: so does the row the drafting suite's near-tie rule reads on a
//! file whose prompt route reads the experts otherwise than its rounds
//! ([`FlashNextEngine::writing_logits`]): one lane walked through one-token
//! rounds on any load, a drafter's included, its draws pinned by permitted
//! sets rather than forced.

use super::*;
use crate::step::{decode_flash_next_forced, decode_flash_next_verify_forced};

/// One lane's share of a forced round: the text's token the lane's pending
/// one must be (its anchor), then the text after it -- the drafts the round
/// verifies after the anchor, all but its last token, and that last token,
/// the lane's next pending one. A plain round's run is that one token.
#[derive(Debug, Clone, Copy)]
pub struct ForcedStep<'a> {
    /// The walk's lane, as [`FlashNextEngine::forced_walk`] opened it.
    pub lane: usize,
    pub anchor: u32,
    pub run: &'a [u32],
}

/// Lanes standing on a text between forced rounds: their sequences, each
/// with the text's next token pending, and their n-gram contexts.
pub struct ForcedWalk<'p> {
    engine: &'p FlashNextEngine,
    sequences: Vec<crate::seq::Seq<'p>>,
    contexts: Vec<NgramContext>,
}

impl FlashNextEngine {
    /// The drafts a forced round of `width` lanes verifies each lane at most:
    /// the load's window at that width, 0 -- plain rounds -- without
    /// speculation.
    #[doc(hidden)]
    pub fn forced_window(&self, width: usize) -> usize {
        self.options.speculation.map_or(0, |s| s.window(width as u32) as usize)
    }

    /// Opens a walk of `openings.len()` lanes: lane `i`'s text so far,
    /// `openings[i].0`, prefilled from position 0 on a fresh sequence as
    /// [`FlashNextEngine::span_logits`] reads a span, a chunk of the load at
    /// a time (GitHub #938: a prompt longer than a chunk), the last chunk's
    /// draw pinned to the text's next token `openings[i].1` by a permitted
    /// set of that one id, and the logits row of its last position -- the
    /// prefill's, which no round reads -- into `rows`, `[lanes][vocab]`. Only
    /// the last chunk hands out logits; an opening of one chunk is that one
    /// call.
    #[doc(hidden)]
    pub fn forced_walk(&self, openings: &[(&[u32], u32)], rows: &mut [u16]) -> Result<ForcedWalk<'_>, String> {
        let vocab = self.vocab();
        if openings.is_empty() || openings.len() > self.options.decode_lanes as usize {
            return Err(format!("{} lanes on a load of {}", openings.len(), self.options.decode_lanes));
        }
        if rows.len() != openings.len() * vocab {
            return Err(format!("{} logits for {} rows of {vocab}", rows.len(), openings.len()));
        }
        let chunk = self.options.prefill_chunk_tokens as usize;
        let mut sequences = Vec::with_capacity(openings.len());
        let mut contexts = Vec::with_capacity(openings.len());
        for (lane, (&(text, next), row)) in openings.iter().zip(rows.chunks_exact_mut(vocab)).enumerate() {
            if text.is_empty() || text.len() > self.options.max_context_tokens as usize {
                return Err(format!("lane {lane}: an opening of {} tokens past the load's {} context", text.len(), self.options.max_context_tokens));
            }
            let mut seq = self.pool.alloc(self.options.max_context_tokens)?;
            let mut context = self.table.new_context();
            // Where the last chunk starts, as `span_logits` cuts the text.
            let last = (text.len() - 1) / chunk * chunk;
            for (index, piece) in text.chunks(chunk).enumerate() {
                let start = index * chunk;
                let mut ngram = vec![0u8; piece.len() * self.table.token_bytes()];
                self.table.stage(&mut context, piece, &mut ngram)?;
                let ids: Vec<i32> = piece.iter().map(|&t| t as i32).collect();
                if start < last {
                    prefill_flash_next(&self.model, &self.pool, &mut seq, &ids, start as u64, None, false, SamplingParams::greedy(), &[], Redirect::NONE, &ngram, None, None, None)?;
                    continue;
                }
                let pinned = [next as i32];
                let mut span = vec![0u16; piece.len() * vocab];
                prefill_flash_next(
                    &self.model,
                    &self.pool,
                    &mut seq,
                    &ids,
                    start as u64,
                    None,
                    false,
                    SamplingParams::greedy(),
                    &pinned,
                    Redirect::NONE,
                    &ngram,
                    None,
                    Some(&mut span),
                    None,
                )?;
                row.copy_from_slice(&span[(piece.len() - 1) * vocab..]);
            }
            if seq.pending_token() != Some(next as i32) {
                return Err(format!("lane {lane}: the opening drew {:?}, not the pinned {next}", seq.pending_token()));
            }
            sequences.push(seq);
            contexts.push(context);
        }
        Ok(ForcedWalk { engine: self, sequences, contexts })
    }

    /// The logits row the writing route reads after `prompt` and `text`, as
    /// floats: `prompt` prefilled on a fresh sequence as a generate prefills
    /// it, then one lane's one-token rounds, speculation off, along `text`,
    /// each draw but the last pinned to the text's next token by a permitted
    /// set of that one id, so the lane walks the text whatever it would have
    /// picked; the row is the last round's, which consumed the text's last
    /// token and drew free (a permitted set refuses the copy). The prompt
    /// route's counterpart is [`FlashNextEngine::last_logits`]. Fails on an
    /// empty `text`, the row after `prompt` being the prefill's, and where the
    /// prefill drew another token than the text's first.
    ///
    /// Test-only: its caller, `tests/flash_next_speculative_gpu.rs`, is an
    /// integration test outside the crate. No serving path calls it.
    #[doc(hidden)]
    pub fn writing_logits(&self, prompt: &[u32], text: &[u32]) -> Result<Vec<f32>, String> {
        let Some(&first) = text.first() else {
            return Err("an empty text: the row after the prompt alone is the prefill's".into());
        };
        let mut seq = self.pool.alloc(self.options.max_context_tokens)?;
        let mut context = self.table.new_context();
        let mut ngram = vec![0u8; prompt.len() * self.table.token_bytes()];
        self.table.stage(&mut context, prompt, &mut ngram)?;
        let ids: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        prefill_flash_next(&self.model, &self.pool, &mut seq, &ids, 0, None, false, SamplingParams::greedy(), &[], Redirect::NONE, &ngram, None, None, None)?;
        if seq.pending_token() != Some(first as i32) {
            return Err(format!("the prompt drew {:?}, not the text's first token {first}", seq.pending_token()));
        }
        let mut rows = vec![0u8; self.table.token_bytes()];
        let mut row = vec![0u16; self.vocab()];
        for at in 1..=text.len() {
            let pending = [text[at - 1]];
            self.table.begin_batch(&mut [(&mut context, &pending[..])])?.finish(&mut rows)?;
            let pin = text.get(at).map(|&t| t as i32);
            let permitted = pin.map_or(Vec::new(), |t| vec![t]);
            let out = if pin.is_none() { Some(&mut row[..]) } else { None };
            decode_flash_next(&self.model, &self.pool, &mut [&mut seq], &[(SamplingParams::greedy(), &permitted[..])], &rows, out)?;
            if pin.is_some() && seq.pending_token() != pin {
                return Err(format!("at {at}: the round drew {:?}, not the pinned {}", seq.pending_token(), text[at]));
            }
        }
        Ok(row.iter().map(|&bits| f32::from_bits(u32::from(bits) << 16)).collect())
    }
}

impl ForcedWalk<'_> {
    /// One forced round over the lanes `steps` names (ascending, each once),
    /// a plain one where the load's window at this width is 0, else a verify
    /// round at it: each lane's columns are its anchor and its run's drafts,
    /// padded with the anchor up to the window. Every column's logits go to
    /// `rows`, `[steps.len()][window + 1][vocab]` (`window` 0 in a plain
    /// round); a padding column's row is no position of the text. Fails
    /// unless each lane's pending token was its anchor and is its run's last
    /// token after the round: the forcing held.
    pub fn round(&mut self, steps: &[ForcedStep<'_>], rows: &mut [u16]) -> Result<(), String> {
        self.round_at(self.engine.forced_window(steps.len()), steps, rows)
    }

    /// [`ForcedWalk::round`] as a plain round, speculation off's, whatever
    /// the load's window at this width: each run is one token (GitHub #986).
    pub fn plain_round(&mut self, steps: &[ForcedStep<'_>], rows: &mut [u16]) -> Result<(), String> {
        self.round_at(0, steps, rows)
    }

    fn round_at(&mut self, window: usize, steps: &[ForcedStep<'_>], rows: &mut [u16]) -> Result<(), String> {
        let engine = self.engine;
        let vocab = engine.vocab();
        let width = steps.len();
        if width == 0 || steps.windows(2).any(|pair| pair[0].lane >= pair[1].lane) {
            return Err("a forced round names its lanes once each, ascending".into());
        }
        if steps[width - 1].lane >= self.sequences.len() {
            return Err(format!("lane {} of a walk of {}", steps[width - 1].lane, self.sequences.len()));
        }
        let columns = window + 1;
        if rows.len() != width * columns * vocab {
            return Err(format!("{} logits for {width} lanes of {columns} columns of {vocab}", rows.len()));
        }
        for step in steps {
            if step.run.is_empty() || step.run.len() > columns {
                return Err(format!("lane {}: a run of {} tokens in a round of {columns} columns", step.lane, step.run.len()));
            }
            let pending = self.sequences[step.lane].pending_token();
            if pending != Some(step.anchor as i32) {
                return Err(format!("lane {}: its pending token is {pending:?}, not the text's {}", step.lane, step.anchor));
            }
        }
        let token_bytes = engine.table.token_bytes();
        let mut handles: Vec<&mut crate::seq::Seq<'_>> = Vec::with_capacity(width);
        let mut contexts: Vec<&mut NgramContext> = Vec::with_capacity(width);
        let mut wanted = steps.iter().map(|step| step.lane).peekable();
        for (lane, (seq, context)) in self.sequences.iter_mut().zip(self.contexts.iter_mut()).enumerate() {
            if wanted.peek() == Some(&lane) {
                wanted.next();
                handles.push(seq);
                contexts.push(context);
            }
        }
        if window == 0 {
            let anchors: Vec<[u32; 1]> = steps.iter().map(|step| [step.anchor]).collect();
            let mut ngram = vec![0u8; width * token_bytes];
            {
                let mut batch: Vec<(&mut NgramContext, &[u32])> =
                    contexts.into_iter().zip(&anchors).map(|(c, t)| (c, &t[..])).collect();
                engine.table.begin_batch(&mut batch)?.finish(&mut ngram)?;
            }
            let forced: Vec<i32> = steps.iter().map(|step| step.run[0] as i32).collect();
            decode_flash_next_forced(&engine.model, &engine.pool, &mut handles, &ngram, &forced, Some(rows))?;
        } else {
            let drafts: Vec<Vec<i32>> =
                steps.iter().map(|step| step.run[..step.run.len() - 1].iter().map(|&t| t as i32).collect()).collect();
            // Each lane's columns hashed as if committed in order: the anchor,
            // its drafts, then the anchor again up to the window.
            let mut ngram = vec![0u8; width * columns * token_bytes];
            {
                let column_tokens: Vec<Vec<u32>> = steps
                    .iter()
                    .map(|step| {
                        let mut tokens = vec![step.anchor];
                        tokens.extend_from_slice(&step.run[..step.run.len() - 1]);
                        tokens.resize(columns, step.anchor);
                        tokens
                    })
                    .collect();
                let mut scratch: Vec<NgramContext> = contexts.iter().map(|c| (**c).clone()).collect();
                let mut batch: Vec<(&mut NgramContext, &[u32])> =
                    scratch.iter_mut().zip(&column_tokens).map(|(c, t)| (c, &t[..])).collect();
                engine.table.begin_batch(&mut batch)?.finish(&mut ngram)?;
            }
            let forced: Vec<Vec<i32>> = steps
                .iter()
                .map(|step| {
                    let mut run: Vec<i32> = step.run.iter().map(|&t| t as i32).collect();
                    run.resize(columns, -1);
                    run
                })
                .collect();
            let forced: Vec<&[i32]> = forced.iter().map(Vec::as_slice).collect();
            let lanes: Vec<VerifyLane<'_>> = drafts.iter().map(|d| VerifyLane::greedy(d)).collect();
            let runs = decode_flash_next_verify_forced(
                &engine.model,
                &engine.pool,
                &mut handles,
                &lanes,
                window as u32,
                &ngram,
                &forced,
                Some(rows),
            )?;
            // The context after the run: its last tokens.
            let context_tokens = engine.table.new_context().recent().len();
            for (((step, run), context), drafts) in steps.iter().zip(runs).zip(contexts).zip(&drafts) {
                let mut text = vec![step.anchor as i32];
                text.extend_from_slice(drafts);
                if run.tokens != text {
                    return Err(format!("lane {}: the round committed {:?}, not the text's {text:?}", step.lane, run.tokens));
                }
                let mut history = context.recent().to_vec();
                history.extend(run.tokens.iter().map(|&t| t as u32));
                *context = NgramContext::from_recent(engine.table.hasher(), &history[history.len() - context_tokens..])?;
            }
        }
        for step in steps {
            let pending = self.sequences[step.lane].pending_token();
            let next = step.run[step.run.len() - 1];
            if pending != Some(next as i32) {
                return Err(format!("lane {}: its pending token is {pending:?} after the round, not the text's {next}", step.lane));
            }
        }
        Ok(())
    }
}
