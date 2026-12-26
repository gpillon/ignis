//! The engine's scheduling contract.
//!
//! Two traits define the public surface:
//!
//! - [`Scheduler`] — what the *server* drives: submit requests, advance the
//!   engine, stream events. This is the stable contract the `ignis-server`
//!   crate codes against.
//! - [`Compute`] — the *compute seam*: the only GPU-coupled step (prefill /
//!   decode). Production is the kernel leaf (C ABI, see `ffi.rs`); tests use
//!   a deterministic mock. Keeping this seam narrow is what makes the whole
//!   scheduler (admission, lanes, batched prefill, eviction) CPU-testable
//!   without a GPU (ADR 0006).

use crate::decision::Readout;
use crate::types::{
    ComputeError, DecodeParams, FinishReason, LaneId, RequestClass, RequestId, RequestInput,
    SchedEvent, SpecCounters, SubmitError, TokenId,
};

/// The shared prefix a prefill job claims (P4-10, GitHub #126, ADR 0024):
/// which request published it, and how many leading prompt tokens it covers.
///
/// The backend needs the publisher's identity rather than the scheduler's own
/// entry id because the leaf's prefix is what actually owns the pages, and
/// the publisher is the request whose prefill produced it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SharedPrefixClaim {
    /// The request whose prefill published the prefix.
    pub publisher: RequestId,
    /// The leading prompt tokens the prefix covers — always a whole number
    /// of KV pages, and always equal to this job's `start_position`.
    pub tokens: u32,
}

/// The retained **prompt checkpoint** a prefill job claims (GitHub #186, ADR
/// 0029): which request captured it, and how many leading prompt tokens it
/// covers.
///
/// Shaped like [`SharedPrefixClaim`] and for the same reason — the backend
/// needs a name for the device-resident thing, and the request that captured
/// it is that name. The difference is what the number means: a shared
/// prefix's `tokens` is always whole KV pages, a checkpoint's is the
/// generation opener **wherever it falls**, so the claimant copies the
/// partial tail page rather than sharing it (GLOSSARY.md, "publish point").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckpointClaim {
    /// The request whose prefill captured the checkpoint. It is long
    /// finished; its id is never reused, so it stays a valid name for the
    /// bytes it left behind.
    pub publisher: RequestId,
    /// The leading prompt tokens the checkpoint covers — always equal to this
    /// job's `start_position`.
    pub tokens: u32,
    /// Where the retained bytes live. Device claims clone an image and share
    /// pages; KV-RAM claims restore one materialized blob into a fresh slot.
    pub source: crate::checkpoint::ReuseSource,
}

/// Where a prefill job leaves retained state (GitHub #215, ADR 0030): after
/// `tokens` of the prompt, into retained slot `slot`.
///
/// The scheduler takes the slot before it builds the job, so the backend
/// never allocates device memory for a publish or a capture: it copies the
/// sequence's mutable state into the slot it is named.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetainedAt {
    /// The prompt position the state is taken at.
    pub tokens: u32,
    /// The retained slot the image goes into (`0..retained_slots`).
    pub slot: u32,
}

/// One prefill job handed to the compute backend (batched prefill groups
/// several of these into one GPU batch to saturate the GPU and cut burst TTFT).
#[derive(Debug, Clone)]
pub struct PrefillJob {
    /// The request being prefilled.
    pub request: RequestId,
    /// The prompt tokens to warm the KV for. A request that reuses a
    /// cached sibling prefix (core-07) carries only its *tail* — the
    /// leading shared tokens are already warm in the pool (the shared
    /// prefix's blocks are bound read-only by the kernel leaf). An empty
    /// tail (a full-prompt match) warms nothing: the job only sets up the
    /// decode state.
    pub tokens: Vec<TokenId>,
    /// Total sequence reservation, including the prompt and effective
    /// generation cap. The runtime uses it when it first allocates a leaf
    /// sequence for this request.
    pub context_tokens: u32,
    /// Position of `tokens[0]` in the sequence (nonzero after shared-prefix
    /// reuse).
    pub start_position: u32,
    /// The request's generation parameters (carried so the backend can set
    /// up the decode state; prefill only warms the KV).
    pub params: DecodeParams,
    /// The shared prefix this request claims (P4-10, GitHub #126), if any.
    /// Set on the request's **first** job: the backend allocates its
    /// sequence against the prefix, which shares the leading KV pages in
    /// place and clones the mutable state device-to-device, so the sequence
    /// begins at `start_position` with the publisher's state.
    pub shared_prefix: Option<SharedPrefixClaim>,
    /// Publish this request's first `tokens` tokens as a shared prefix once
    /// this chunk lands (P4-10, GitHub #126), its image in the retained slot
    /// named (GitHub #215). Set only on the chunk that ends exactly there: the
    /// mutable state a claimant clones is the state at the prefix's end, so
    /// the publish happens at that boundary and nowhere else.
    pub publish_prefix: Option<RetainedAt>,
    /// The retained prompt checkpoint this request claims (GitHub #186), if
    /// any. Set on the request's **first** job, exactly as `shared_prefix` is:
    /// the backend allocates its sequence against the checkpoint, sharing the
    /// whole KV pages under it, cloning its mutable state and copying its
    /// partial tail page, so the sequence begins at `start_position` — the
    /// generation opener — with the captured state.
    ///
    /// Never set together with `shared_prefix`: a checkpoint claim subsumes
    /// one (the checkpoint sits on a shared prefix of its own), and longest
    /// reuse wins between the two.
    pub checkpoint: Option<CheckpointClaim>,
    /// Capture this request's state as a prompt checkpoint once this chunk
    /// lands (GitHub #186), its image in the retained slot named (GitHub
    /// #215). Set only on the chunk that ends exactly at the generation
    /// opener: the state a claimant receives is the state *there*, and a chunk
    /// that overshot it would have moved that state on — the same reason
    /// `publish_prefix` exists.
    ///
    /// The capture is a pure read of the live sequence: it perturbs nothing,
    /// and the request goes on prefilling its last few prompt tokens and
    /// decoding as if it had not been asked.
    pub capture_checkpoint: Option<RetainedAt>,
    /// The request's multimodal part (GitHub #178), whole-prompt: the
    /// backend reads this job's span of it at `start_position`. The chunk
    /// holds at most one media item's placeholders
    /// ([`crate::vision::Multimodal::cap_chunk`]).
    pub multimodal: Option<std::sync::Arc<crate::vision::Multimodal>>,
    /// The **answer tokens** this job reads out (GitHub #237, ADR 0034):
    /// the vocabulary entries naming the options of a decision, whose
    /// logits at this chunk's last position are the answer. `None` on every
    /// job that is not a decision's last chunk — which is every job the
    /// engine has today — and a job that asks for no readout pays for none:
    /// the backend allocates no logits buffer and gathers nothing.
    ///
    /// Set only on the chunk that ends at the prompt's **last position**,
    /// because that is the position whose next-token distribution holds the
    /// decision. The chunk must also carry at least one token: a chunk with
    /// nothing to prefill runs no forward pass, so there would be no logits
    /// to read (GitHub #238 trims a reuse claim for exactly this reason).
    ///
    /// The order is the answer's order — [`PrefillOutcome::readout`]'s
    /// `logits[i]` is the logit of `readout[i]`.
    pub readout: Option<std::sync::Arc<[TokenId]>>,
    /// The **permitted token set** this chunk's own draw is restricted to
    /// (GitHub #242, ADR 0034), if this is a **constrained decode** request's last
    /// chunk.
    ///
    /// Set for the same reason and on the same chunk as
    /// [`PrefillJob::readout`], and for one more: a prefill *draws the first
    /// token of the run that follows it*, which leaves with the prefill (#518)
    /// ([`crate::constrained`]). A constrained decode that constrained only its
    /// rounds would commit the prompt's own free successor as the first
    /// token of its forced text.
    ///
    /// `None` on every other job, and an ordinary job pays a borrow for it:
    /// the backend reads it as an empty slice rather than building one
    /// (`RuntimeCompute::prefill_step`), masks nothing, and takes whatever
    /// path it would have taken. The measured claim is only that — no
    /// allocation and no device work — not that the field is free to name.
    pub permitted: Option<crate::constrained::PermittedSet>,
    /// The **attention readout** this chunk asks for (GitHub #260, ADR 0038),
    /// if this is a head-point or `locate` decision's last chunk: one query
    /// head of one GQA layer — and the heads of a set — at the chunk's last
    /// position, over the keys of one span.
    ///
    /// The third thing this seam carries, beside [`PrefillJob::readout`] and
    /// [`PrefillJob::permitted`], set on the same chunk for the same reason —
    /// the query sits at the prompt's last position — and shaped like the
    /// readout: the job names what to read, [`PrefillOutcome::attention`]
    /// carries back one score per key of the span and nothing else.
    ///
    /// The span is an image's for a head point, and a text state's for a
    /// `locate` (GitHub #275, ADR 0041). The chunk carries at least
    /// [`crate::pointing::ATTENTION_MIN_CHUNK_TOKENS`] tokens, which
    /// [`crate::types::RequestInput::prefill_tail`] keeps.
    /// `None` on every other job, and such a job costs nothing for it: no
    /// allocation, and no device work the leaf would not have done anyway.
    pub attention: Option<crate::pointing::AttentionQuery>,
    /// The `</think>` this chunk's own draw is redirected to when it is the
    /// request's stop id (GitHub #315, ADR 0048): set on the chunk that ends
    /// at the prompt's last position -- whose draw is the request's first
    /// token (#518) -- for a request that starts inside its reasoning block. `None`
    /// on every other job ([`DecodeJob::reasoning_close`]).
    pub reasoning_close: Option<TokenId>,
    /// The **drafter floor** (GitHub #506): the first prompt position whose
    /// feature taps a later DFlash2 drafter window reads. It is the earliest
    /// retained-image point at or past this job's end — a prefix the request
    /// may publish, its prompt checkpoint, or the prompt's end, where decode
    /// reads the window — minus the window's 2048 positions.
    ///
    /// The job taps from the later of its own last 2048 positions and this,
    /// so a job whose span lies wholly below it taps nothing; 0 is the span
    /// rule alone. Unread on a load without the drafter.
    pub drafter_floor: u32,
    /// The **next prompt token** (GitHub #519): the request's prompt token at
    /// `start_position + tokens.len()`, right after this job's span, or `None`
    /// on the job that ends at the prompt's last position -- the job whose
    /// draw is the sequence's pending token. Filled on every job.
    ///
    /// Only that job's draw is read, so the leaf runs the output head and
    /// samples only where this is `None`, and a job with a next token leaves
    /// no pending token. Flash-Next's MTP head builds its entry at the job's
    /// last position from this token (GitHub #520). One exception lives in
    /// `RuntimeCompute::prefill_step`: a job whose state a prefix or a prompt
    /// checkpoint retains keeps its draw, which the image carries to a
    /// full-prompt claimant, and still hands the leaf this token.
    ///
    /// The job with `None` reports its pending token on its outcome, for the
    /// request to emit at the end of the prefill phase
    /// ([`PrefillOutcome::emitted`], #518).
    pub next_prompt_token: Option<TokenId>,
    /// The host **checks** the draw this job makes before the first round
    /// consumes it (GitHub #587, #287): the job ends the prompt of a request
    /// whose answer, held to a **grammar**, starts at its first token. The
    /// draw keeps the scores a repair reads ([`Compute::repair`]). `false` on
    /// every other job, whose prefill keeps none and does no device work for
    /// them -- the [`DecodeJob::checked`] of a prefill.
    pub checked: bool,
}

impl PrefillJob {
    /// Whether the backend builds this job's sequence rather than finding it
    /// already built: a request's first job, at position 0 or carrying the
    /// reuse claim it is allocated against. A failed batch releases every
    /// job's sequence (P4-07, GitHub #125), so this is also whether a failed
    /// job can be retried at all (GitHub #296): any other job would get a
    /// fresh sequence at position 0 under a span that starts mid-prompt.
    pub fn builds_its_sequence(&self) -> bool {
        self.start_position == 0 || self.shared_prefix.is_some() || self.checkpoint.is_some()
    }

    /// Whether the leaf draws at this job's end although it has a next
    /// prompt token (GitHub #520): a prefix it publishes or a prompt
    /// checkpoint it captures retains its state, and the image carries the
    /// draw as its pending token, which a claimant matching the whole of it
    /// emits as its first token.
    pub fn keeps_draw(&self) -> bool {
        self.publish_prefix.is_some() || self.capture_checkpoint.is_some()
    }
}

/// One decode job: a single lane step for a running request.
#[derive(Debug, Clone)]
pub struct DecodeJob {
    /// The request decoding.
    pub request: RequestId,
    /// The resident lane it holds (used for KV block mapping).
    pub lane: LaneId,
    /// The request's generation parameters (sampler setup, `max_tokens` /
    /// EOS handling, fixed seed — ADR 0007).
    pub params: DecodeParams,
    /// Tokens the request may still emit, `>= 1` (P5-06, GitHub #154): the
    /// scheduler's remaining reservation, which a speculative round clamps
    /// its lane's extent to so the sequence never commits past the text the
    /// request can emit.
    pub remaining_tokens: u32,
    /// The **permitted token set for the draw this round makes** (GitHub
    /// #242) — whose token this lane returns **next** round, not this one.
    ///
    /// The lag is the leaf's, and the seam states it rather than hiding it
    /// ([`crate::constrained`]): a round returns the token the previous call
    /// drew. So a K-step run's round `i` carries step `i`'s set and
    /// returns step `i-1`'s token; its first round carries step 1 and
    /// returns nothing, since the token [`PrefillJob::permitted`] drew left
    /// with the prefill (#518). A constrained decode's round also emits its
    /// own draw ([`DecodeJob::emits_draw`], GitHub #996), so the run ends on
    /// the round that draws its last step, and no round carries `None`.
    ///
    /// [`DecodeOutcome::probabilities`] is paired with the tokens the round
    /// *emits*, so it is the backend that holds the lag — a `Compute`
    /// implementation that reported this round's draw probability beside
    /// the previous round's token would be off by one step, which on a
    /// number is off by a factor of ten.
    pub permitted: Option<crate::constrained::PermittedSet>,
    /// The **reasoning redirect** for the draw this round makes (GitHub #315,
    /// ADR 0048): the `</think>` id while the request's reasoning block is
    /// open as far as the scheduler has seen, `None` otherwise -- thinking
    /// off, the block already closed, `ignore_eos`, or no close configured.
    ///
    /// A stop id the round draws, or a speculative round accepts, with the
    /// block open becomes this id, which the lane emits **next** round (the
    /// same lag as [`DecodeJob::permitted`]); [`DecodeOutcome::reasoning_redirected`]
    /// says it happened. The scheduler's view lags by the round it cannot see
    /// yet, so the leaf also closes the block for the rest of a round that
    /// commits a `</think>`.
    pub reasoning_close: Option<TokenId>,
    /// The round's anchor -- the sequence's pending token -- already left
    /// with the prefill ([`PrefillOutcome::emitted`], #518). The backend
    /// commits it as on any round but does not emit it again, and
    /// `remaining_tokens` does not count it: a plain round then emits
    /// nothing, a verify round its accepted drafts.
    pub anchor_emitted: bool,
    /// The round **emits its own draw** (GitHub #996), as the prompt's last
    /// job emits its pending token (#518): the token it draws under
    /// [`DecodeJob::permitted`] leaves with the round, after its anchor where
    /// the round emits one, with its probability, and the next round takes
    /// it as an anchor already emitted ([`DecodeJob::anchor_emitted`]). An
    /// EOS drawn ends the request unemitted.
    ///
    /// Set on a constrained decode's rounds, each of which draws a step of
    /// its schedule: the run ends on the round that draws its last step or
    /// its terminator. The round after it would only emit that token and
    /// draw one nobody reads, with no set, so that a load with a drafter ran
    /// it as a verify round; it is never asked for. `false` on every other
    /// lane, a chat's included, whose draw the next round emits as before.
    pub emits_draw: bool,
    /// The host **checks** the draw this round makes before the next round
    /// consumes it (GitHub #587, spec #287): the request's answer is held to
    /// a **grammar** ([`crate::structured`]), and [`DecodeOutcome::pending`]
    /// reports the draw, which keeps the scores a repair reads.
    ///
    /// Through [`Compute::decode_step_cut`] the lane keeps speculation
    /// (GitHub #590): a verify round's run is checked before it is committed,
    /// cut at its first draft that does not pass, and that draft waits. Through
    /// [`Compute::decode_step`], or on a backend with no host cut, the lane
    /// runs a plain round -- one token, no drafts. `false` on every other
    /// lane, which pays nothing for the field.
    pub checked: bool,
}

/// A request's **pending token**, as a round reports it for a
/// [`DecodeJob::checked`] lane (GitHub #587): the token the round drew for
/// the next one, which the next round consumes as its anchor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PendingToken {
    /// An ordinary token.
    Token(TokenId),
    /// The model's EOS: the next round would end the request on it. The
    /// prefill's own reports it the way it always has, as an emitted
    /// [`FinishReason::Stop`] ([`PrefillOutcome::emitted`]).
    Stop,
}

/// The host's cut of a verify round (GitHub #590, [`Compute::decode_step_cut`]):
/// shown a checked lane's index among the round's jobs and its run -- the
/// anchor, then the drafts the target accepted -- it returns how many of the
/// run's tokens the commit keeps, `1..=run.len()`.
pub type HostCut<'a> = dyn FnMut(usize, &[PendingToken]) -> usize + 'a;

/// One **repair** handed to the compute backend (GitHub #586, spec #287): the
/// position of `request`'s **pending token** — what its last prefill or plain
/// round drew, which the next round consumes as its anchor — drawn again
/// from the scores that call kept, restricted to `permitted`
/// ([`Compute::repair`]).
#[derive(Debug, Clone)]
pub struct RepairJob {
    /// The request whose pending token is repaired.
    pub request: RequestId,
    /// The sampler the draw was made under, and the repair is: greedy takes
    /// the mask's argmax, a temperature draws from the mask with a random
    /// stream of its own, and the penalties read the counts the draw read.
    pub params: DecodeParams,
    /// What the position may be: the permitted set's second form, a mask over
    /// the whole vocabulary — every token the grammar allows there.
    pub permitted: crate::constrained::PermittedMask,
}

/// One job's result from a prefill step (GitHub #192): what the chunk cost
/// beyond warming its KV. Today that is the media encode alone — everything
/// else a prefill does is already attributable from the chunk event itself.
///
/// `encode_micros` is the wall time the leaf's media encode took for this
/// chunk, and is 0 on every chunk that encoded nothing: a text chunk, a
/// chunk that reuses the embedding an earlier chunk of the same item
/// encoded, and a full-prefix match that warms nothing at all.
///
/// A failed prefill batch reports nothing at all — it emits no chunk event,
/// so an encode the failure discarded is never counted. Its retry
/// (`MAX_PREFILL_ATTEMPTS`, of a job that
/// [builds its sequence](PrefillJob::builds_its_sequence)) re-encodes whatever the batch dropped, and *that* encode is
/// counted. What a request's total answers is "how much encode work did
/// this request cause", not "what did this image cost to encode".
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PrefillOutcome {
    /// Wall time this chunk spent encoding a media item, in microseconds.
    pub encode_micros: u64,
    /// Wall time this job spent restoring retained state, in microseconds
    /// (GitHub #186): the device-to-device clone of a claimed prompt
    /// checkpoint into this request's slot. 0 on every job that claimed
    /// nothing. It is measured rather than assumed (ADR 0024) and it is the
    /// `restore_ms` the request log reports, so the TTFT a reuse bought is
    /// attributable against what the reuse itself cost.
    pub restore_micros: u64,
    /// Whether this job's `capture_checkpoint` actually produced a retained
    /// image (GitHub #186).
    ///
    /// A capture is a **bet**, never certain work: a backend that cannot take
    /// one — a sequence the leaf refuses to capture — says so here and
    /// completes the chunk normally. The scheduler records the retained entry
    /// only on `true`, and gives the slot back on `false`, so its ledger and
    /// the device never disagree about what exists.
    pub checkpoint_captured: bool,
    /// The whole pages below the opener that capture lent to a pages-only
    /// link (GitHub #306, ADR 0029), as the leaf
    /// counts them: 0 for a capture standing on a prefix. The scheduler
    /// releases a checkpoint whose loan is larger than the charge it moves to
    /// the link, so the ledger never frees pages the leaf still holds.
    pub checkpoint_lent_pages: u32,
    /// The **readout** this job asked for (GitHub #237, ADR 0034), if it
    /// asked for one: the logits of its [`PrefillJob::readout`] answer
    /// tokens at the chunk's last position, the full-vocabulary log-sum-exp
    /// behind them, and the unrestricted argmax.
    ///
    /// This is the only thing a decision ever produces — no token is
    /// sampled for it and none is emitted. What does *not* cross this seam
    /// is the buffer it was read from: one f32 per vocabulary column, near
    /// a megabyte per decision, gathered on the backend's side and dropped
    /// there.
    pub readout: Option<Readout>,
    /// The **attention readout** this job asked for (GitHub #260, ADR 0038):
    /// one `q · k / sqrt(head_dim)` per key of its
    /// [`PrefillJob::attention`] span, in order, before any softmax — and,
    /// when the job named a head set (GitHub #263, ADR 0038), one argmax key
    /// index per head of it.
    ///
    /// `None` when the job asked for none — and when it asked and the leaf
    /// could not read the keys an armed layer's attention read (a route that
    /// materialized none, a span outside the band it materialized). The
    /// scheduler then ends the request with [`crate::types::FinishReason::Error`]:
    /// a head point the leaf could not read is a failed question, never a
    /// point read off some other copy of the keys, and never a partial set.
    pub attention: Option<crate::pointing::AttentionScores>,
    /// The chunk's draw was a stop id the leaf turned into its
    /// [`PrefillJob::reasoning_close`] (GitHub #315): the pending token is
    /// that `</think>`.
    pub reasoning_redirected: bool,
    /// What the prompt's last job emits (#518): its **pending token** as a
    /// run of one, with its probability within a constrained decode's set,
    /// or no token and [`FinishReason::Stop`] when the pending token is the
    /// EOS. `None` on every other job, and from a backend that emits nothing
    /// at the prefill: the first decode round then emits the token.
    ///
    /// The scheduler emits it at the end of the prefill phase, through the
    /// same pipeline as a round's run; the round that follows takes the
    /// token as its anchor and does not emit it again
    /// ([`DecodeJob::anchor_emitted`]).
    pub emitted: Option<DecodeOutcome>,
    /// The share the job's **measured token** held beside its draw (GitHub
    /// #1001, [`crate::types::DecodeParams::measured`]): over the draw's set
    /// and that token, at the job's permitted temperature. `None` on every
    /// job that measured none.
    pub measured: Option<f32>,
}

impl PrefillOutcome {
    /// One outcome per job, none of which encoded anything — what every
    /// text-only backend returns.
    pub fn nothing_encoded(jobs: usize) -> Vec<Self> {
        vec![Self::default(); jobs]
    }
}

/// One job's result from a decode step (GitHub #61 / P1-25; a run since
/// P5-06, GitHub #154): the tokens the round committed for the lane, in
/// order, and whether the request finished.
///
/// Today's round commits one token ([`DecodeOutcome::token`]); a speculative
/// round commits 1..=k+1 ([`DecodeOutcome::run`]). A request that finishes
/// carries the reason — the scheduler forwards it straight into the
/// [`SchedEvent::Done`] it emits, which the server maps to `finish_reason` —
/// after whatever tokens preceded it in the round: a run cut at EOS is the
/// tokens before the EOS plus [`FinishReason::Stop`]. `tokens` is empty only
/// on a finished outcome, and on the round after the prefill emitted its
/// anchor ([`DecodeJob::anchor_emitted`]) when it accepted no draft (#518).
/// The prefill's own emission takes this shape too
/// ([`PrefillOutcome::emitted`]).
///
/// `Eq` is deliberately absent: `probabilities` is `f32`, and a decode
/// outcome is compared for equality in tests and nowhere else.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodeOutcome {
    /// The committed tokens to emit, in order.
    pub tokens: Vec<TokenId>,
    /// The probability of each token in `tokens`, within the permitted set
    /// **that token** was drawn from (GitHub #242): parallel to `tokens`,
    /// and **empty** for every lane that drew unconstrained — which is every
    /// lane the engine has apart from a run's.
    ///
    /// A backend fills this from the draw one round earlier than the one
    /// reporting it, because that is the round the token came from
    /// ([`DecodeJob::permitted`]).
    pub probabilities: Vec<f32>,
    /// Why the request finished this round, after `tokens`; `None` while it
    /// keeps running.
    pub finish: Option<FinishReason>,
    /// The round's speculative counters, when it was a verify round.
    pub spec: Option<SpecCounters>,
    /// The token this round drew for the next one was a stop id the leaf
    /// turned into the job's [`DecodeJob::reasoning_close`] (GitHub #315): the
    /// next round's first token is that `</think>`.
    pub reasoning_redirected: bool,
    /// The round's **pending token** (GitHub #587), reported for a
    /// [`DecodeJob::checked`] lane that goes on running: what the host checks
    /// before the next round consumes it, and repairs on a miss
    /// ([`Compute::repair`]). `None` on every other lane, and on an outcome
    /// that finished the request.
    pub pending: Option<PendingToken>,
}

impl DecodeOutcome {
    /// One committed token; the request keeps running.
    pub fn token(token: TokenId) -> Self {
        Self::run(vec![token])
    }

    /// A run of committed tokens (`tokens.len() >= 1`); the request keeps
    /// running.
    pub fn run(tokens: Vec<TokenId>) -> Self {
        Self {
            tokens,
            probabilities: Vec::new(),
            finish: None,
            spec: None,
            reasoning_redirected: false,
            pending: None,
        }
    }

    /// A run of constrained tokens, each with its own probability within
    /// the set it was drawn from (GitHub #242).
    pub fn constrained_run(tokens: Vec<TokenId>, probabilities: Vec<f32>) -> Self {
        debug_assert_eq!(
            tokens.len(),
            probabilities.len(),
            "a probability belongs to a token, so there is one of each"
        );
        Self {
            probabilities,
            ..Self::run(tokens)
        }
    }

    /// The request finished without committing a token to emit.
    pub fn finished(reason: FinishReason) -> Self {
        Self::run_then_finished(Vec::new(), reason)
    }

    /// `tokens`, then the request finished.
    pub fn run_then_finished(tokens: Vec<TokenId>, reason: FinishReason) -> Self {
        Self {
            finish: Some(reason),
            ..Self::run(tokens)
        }
    }

    /// The same outcome, from a verify round with these counters.
    pub fn with_spec(self, spec: SpecCounters) -> Self {
        Self {
            spec: Some(spec),
            ..self
        }
    }

    /// The same outcome, reporting `token` as the round's pending token
    /// (GitHub #587).
    pub fn with_pending(self, token: PendingToken) -> Self {
        Self {
            pending: Some(token),
            ..self
        }
    }
}

/// The [`ComputeError::Kernel`] code a backend reports when KV-RAM has no
/// free span long enough for a blob (GitHub #213): the leaf's
/// `IGNIS_SEQ_ERR_NO_HOST_ROOM`, restated here because the scheduler and its
/// mock are CPU-only and the leaf's ABI constants are not.
///
/// The scheduler asks [`Compute::host_blob_fits`] before it spills or
/// evicts, so it does not branch on this — it is what a backend returns when
/// the arena changed hands between the probe and the call, and the refusal
/// path is the same one every other failed spill takes.
pub const NO_HOST_ROOM: i32 = -6;

/// A blob the KV-disk tier moves (spec vram-budget/03, ADR 0045): an evicted
/// live sequence, named by its request, or retained state, named as the
/// backend names it on the device and in KV-RAM — a checkpoint by its
/// publisher, a prefix by its publisher and its length.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DiskBlob {
    Live(RequestId),
    Checkpoint(RequestId),
    Prefix(RequestId, u32),
}

/// Where a spill to KV-disk reads its blob from (spec vram-budget/03). The
/// source keeps the bytes until the file commits: a device victim its pages,
/// a KV-RAM blob its span. So a write that fails leaves the blob where it was.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiskSource {
    /// A live sequence on the device, copied a window at a time.
    Device,
    /// A blob KV-RAM holds, written straight from its span.
    KvRam,
}

impl DiskSource {
    /// The wire spelling (`device` / `kv_ram`): `ignis_kv_disk_spills_total`'s
    /// `from` label.
    pub fn as_str(self) -> &'static str {
        match self {
            DiskSource::Device => "device",
            DiskSource::KvRam => "kv_ram",
        }
    }
}

/// Which way a KV-disk transfer that failed was going.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiskOp {
    /// A spill refused or failed: nothing was lost, the blob is where it was.
    Write,
    /// A file that failed its check (torn, corrupt or foreign) or its read:
    /// never restored.
    Read,
}

impl DiskOp {
    /// The wire spelling (`write` / `read`): `ignis_kv_disk_failures_total`'s
    /// `op` label.
    pub fn as_str(self) -> &'static str {
        match self {
            DiskOp::Write => "write",
            DiskOp::Read => "read",
        }
    }
}

/// What a KV-disk file says about the blob in it beyond the load's identity
/// (ADR 0045, GitHub #205): the content it covers — a retained blob's match
/// key, the empty key for a live sequence nothing can match — and the prompt
/// tokens behind it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiskBlobMeta {
    pub key: crate::identity::MatchKey,
    pub tokens: u32,
}

/// Where a restore from KV-disk lands. Never KV-RAM: a blob comes back from
/// the disk straight to the device (ADR 0045).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiskTarget {
    /// A fresh sequence for `request`, reserving `context_tokens`: a live
    /// sequence's own, or a checkpoint claimant's, which resumes there.
    Sequence { request: RequestId, context_tokens: u32 },
    /// The blob's prefix, published again under its own name with its image
    /// in retained slot `slot`.
    Prefix { slot: u32 },
}

/// How a KV-disk transfer ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiskOutcome {
    /// The file committed (its header written last), holding `bytes` of the
    /// volume. The source has given its bytes up.
    Spilled { bytes: u64 },
    /// The blob is on the device, `micros` after the restore started.
    Restored { micros: u64 },
    /// It did not happen. A write leaves the blob where it was; a read leaves
    /// nothing on the device, and the file is gone.
    Failed { op: DiskOp },
}

/// What a backend calls when a KV-disk transfer has moved on between
/// advances and wants the next one (GitHub #828): one of its IO requests
/// ended, a window of a write from KV-RAM or its header page among them, or a
/// request whose end frees a staging slot another waits for. The engine
/// advances once on it, so a write that outlives its request lands with no
/// request running and no poll. Called on the backend's own IO thread.
pub type TransferWaker = std::sync::Arc<dyn Fn() + Send + Sync>;

/// One KV-disk transfer that ended, as [`Compute::disk_advance`] reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiskEvent {
    pub blob: DiskBlob,
    pub outcome: DiskOutcome,
}

/// How a live move into or out of KV-RAM stood when it started (spec
/// vram-budget/03 AC 37, GitHub #309).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvRamMove {
    /// It happened in the call: the sequence left the device, or is back on
    /// it ([`Compute::evict`] / [`Compute::restore`]'s way).
    Done,
    /// It moves a window at a time between steps, and
    /// [`Compute::kv_ram_advance`] reports its end. Until then a move out's
    /// sequence keeps its pages on the device, and a move in's is being
    /// built: neither may be stepped.
    Started,
}

/// How a windowed KV-RAM move ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvRamOutcome {
    /// Every window landed, `micros` after the move started: a move out's
    /// blob is in KV-RAM and its sequence released; a move in's sequence is
    /// the request's.
    Landed { micros: u64 },
    /// A copy failed. A move out leaves its sequence on the device and keeps
    /// no blob; a move in leaves nothing on the device and its blob where it
    /// was, as a refused [`Compute::restore`] does.
    Failed,
}

/// One windowed KV-RAM move that ended, as [`Compute::kv_ram_advance`]
/// reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvRamEvent {
    pub request: RequestId,
    pub outcome: KvRamOutcome,
}

/// The [`ComputeError::Kernel`] code a backend reports when a job asked for
/// a [`PrefillJob::readout`] on a chunk that carries no tokens (GitHub
/// #237): no forward pass runs, so there are no logits at that position to
/// read.
///
/// Numbered far outside the leaf ABI's own codes (`-1..-6`) because nothing
/// in the leaf produces it: it is the adapter refusing an incoherent job,
/// the way it refuses a claim on a prefix it holds no handle for. The
/// scheduler does not branch on it — the job is deterministic, so the
/// `MAX_PREFILL_ATTEMPTS` retries fail identically and the request ends with
/// [`FinishReason::Error`], which is the right end for a request that can
/// never be served. GitHub #238 owes the trim that keeps it from arising.
pub const READOUT_WITHOUT_TOKENS: i32 = -1001;

/// The compute seam the scheduler drives for actual token generation.
///
/// This is the *only* GPU-coupled step in the engine. The scheduler's logic —
/// admission, lane assignment, batched prefill grouping, eviction, state
/// machine — never touches the GPU directly; it only calls this trait. That
/// is the seam that keeps the engine testable on a CPU-only machine (ADR
/// 0006: GPU testing is exclusive; a mock stands in for the kernel leaf).
pub trait Compute: Send + Sync {
    /// Prefill a batch of prompts, warming their KV (fills the block tables).
    /// No tokens are emitted; this only sets the request up for decode.
    ///
    /// Returns one [`PrefillOutcome`] per job, in order (GitHub #192) — the
    /// same shape [`Compute::decode_step`] returns its outcomes in. A failed
    /// batch returns none of them: the scheduler retries the whole batch, so
    /// a partial answer would be attributed to a chunk that never landed.
    ///
    /// A failed batch also releases every job's sequence (P4-07, GitHub
    /// #125); see [`PrefillJob::builds_its_sequence`] for what that means
    /// for a retry.
    fn prefill_step(&self, jobs: &[PrefillJob]) -> Result<Vec<PrefillOutcome>, ComputeError>;

    /// [`Compute::prefill_step`] with, for each job, its request's **next
    /// span** (GitHub #951): the tokens of the job that request's next call
    /// carries if the scheduler sends it alone next, as it would cut it now
    /// (the solo read's width, the publish point), or 0 for none known.
    /// A hint: a backend may ready that span's work while it runs this one,
    /// and the span that comes is the one it runs. `next_spans` may be
    /// shorter than `jobs` (no hint for the rest). By default dropped.
    fn prefill_step_next(&self, jobs: &[PrefillJob], next_spans: &[u32]) -> Result<Vec<PrefillOutcome>, ComputeError> {
        let _ = next_spans;
        self.prefill_step(jobs)
    }

    /// Run one decode round over every running lane. Returns, per job in
    /// order, the [`DecodeOutcome`]: the tokens the round committed for that
    /// lane (one, or a run under speculation) and, when the request finished
    /// (EOS or `max_tokens`), why.
    fn decode_step(&self, jobs: &[DecodeJob]) -> Result<Vec<DecodeOutcome>, ComputeError>;

    /// [`Compute::decode_step`] with a **verify commit whose cut the host
    /// decides** (GitHub #590, spec #287, ADR 0089) on every
    /// [`DecodeJob::checked`] lane, which then keeps speculation. After a
    /// verify round's pass and before anything is committed, `cut(job, run)`
    /// sees that lane's run -- its anchor, then the drafts the target
    /// accepted, each as the host checks a pending token (the EOS as
    /// [`PendingToken::Stop`]) -- and returns how many of its tokens the commit
    /// keeps, `1..=run.len()`. The draft after them is the round's pending
    /// token ([`DecodeOutcome::pending`]), kept with the scores of its column,
    /// so [`Compute::repair`] repairs it as it repairs a plain round's; kept
    /// whole, the run's own successor waits. A stop or the reasoning redirect
    /// still cut where they fall. `job` indexes `jobs`.
    ///
    /// A checked lane in a plain round is never shown to `cut`. No other
    /// lane's round changes: an unchecked lane keeps its drafts and the round
    /// its graph. The default is a backend with no host cut, whose
    /// [`Compute::decode_step`] runs a checked lane's round plain (the mock
    /// wrappers').
    fn decode_step_cut(
        &self,
        jobs: &[DecodeJob],
        _cut: &mut HostCut<'_>,
    ) -> Result<Vec<DecodeOutcome>, ComputeError> {
        self.decode_step(jobs)
    }

    /// **Repair** a request's position (GitHub #586, spec #287): its pending
    /// token — what its last prefill (the prompt's last job, whose draw
    /// [`PrefillOutcome::emitted`] reports) or its last plain round drew, and
    /// the next round consumes as its anchor — is drawn again from the scores
    /// that call kept, restricted to [`RepairJob::permitted`], and the result
    /// **replaces** it. The next round consumes the repaired token exactly as
    /// if it had been drawn, and the request's penalty counts count the
    /// position once. Returns the repaired token, the request's pending token
    /// from now on.
    ///
    /// This is check-first's other half: the scheduler checks each draw with
    /// its grammar on the host and calls this on a **miss** only. Greedy
    /// takes the mask's argmax over the kept scores; a temperature draws from
    /// the model's distribution restricted to the mask (but for the sampler's
    /// top-k cut) with a random stream of its own. Only a mask goes down; no
    /// logits come up (ADR 0034).
    ///
    /// The kept scores last until the backend's next prefill or round, so a
    /// caller repairs right after the call that drew. A verify round's draw
    /// keeps them only on a lane whose cut the host decided
    /// ([`Compute::decode_step_cut`], #590), and a redirected draw never
    /// does. Refused then, as on a request with no pending token and on a
    /// backend that keeps no scores — the default — with the request's
    /// state as it was.
    fn repair(&self, _job: &RepairJob) -> Result<TokenId, ComputeError> {
        Err(ComputeError::Kernel(-1))
    }

    /// Release leaf-owned state for a request that completed or was
    /// cancelled (never a request being evicted to the host tier — that
    /// goes through [`Compute::evict`], which snapshots before releasing).
    /// CPU-only compute implementations need no lifecycle bookkeeping.
    fn release(&self, _request: RequestId) {}

    /// Release the backend's own handle on the `tokens`-long shared prefix
    /// `publisher` published (P4-10, GitHub #126), once the scheduler's last
    /// claimant has gone. The leaf's pages return to the pool when every
    /// sequence holding them has been released too, so this is a handle drop
    /// and not a free. A head is named by both: one request may publish its
    /// system block and then a chained head over it (#187 x #188).
    /// CPU-only compute implementations hold no such handle.
    fn release_prefix(&self, _publisher: RequestId, _tokens: u32) {}

    // ── core-06: the KV-RAM host tier (P4-07, GitHub #125, ADR 0024) ────
    //
    // The host tier itself (`crate::host::HostTier`) is pure CPU bookkeeping
    // — tier membership, byte-budget accounting, LRU order — so it stays
    // testable without a GPU (ADR 0006). The four methods below are where
    // that bookkeeping meets real device state: production (`RuntimeCompute`)
    // moves bytes through the kernel leaf's snapshot/restore ABI over pinned
    // host memory; every CPU-only `Compute` (the mock, test stubs) keeps the
    // safe zero-byte default, which preserves today's behavior exactly —
    // those backends hold no real per-sequence device state for eviction to
    // move in the first place.

    /// Bytes a snapshot of `request` would need right now (ADR 0024): a
    /// cheap query, no bytes moved and no leaf-owned state released — the
    /// scheduler calls this *before* deciding whether the host tier's byte
    /// budget can hold the snapshot, so a tier that cannot make room never
    /// pays for (or discards) a snapshot it cannot use. `Err` while
    /// `request` is mid-chunk (the leaf's `NOT_AT_BOUNDARY`) — unreachable
    /// in production by construction (only a `Running`, chunk-complete
    /// request is ever an eviction candidate), but still a `Result` rather
    /// than an infallible query since the leaf's ABI is.
    fn snapshot_size(&self, _request: RequestId) -> Result<u64, ComputeError> {
        Ok(0)
    }

    /// Whether KV-RAM has anywhere to put a blob of `bytes` right now
    /// (GitHub #213, ADR 0030). See [`NO_HOST_ROOM`], the code a backend
    /// that was asked anyway reports.
    ///
    /// [`HostTier`](crate::host::HostTier)'s byte ledger says whether the
    /// tier may *hold* the blob; this says whether the one pinned arena the
    /// blobs live in has a free span long enough to *place* it, which a
    /// ledger's worth of free bytes scattered across holes does not. The
    /// scheduler asks before it spills or evicts, so a refusal costs no
    /// device work — and when the answer is no, the tier's victim order runs
    /// exactly as it does for a full budget.
    ///
    /// A backend whose blobs are ordinary allocations has no arena to
    /// fragment and always fits, which is the default.
    fn host_blob_fits(&self, _bytes: u64) -> bool {
        true
    }

    /// Snapshot `request`'s device state into pinned host memory and
    /// release its GPU-resident sequence — its KV pages, GDN slot and conv
    /// taps (ADR 0024): the host tier's evict-to-tier transport. Returns
    /// the snapshot's byte size (normally identical to
    /// [`Compute::snapshot_size`]'s answer moments earlier — nothing else
    /// runs between the two calls on this single-threaded scheduler). The
    /// caller (the scheduler) times the call itself for the request log.
    fn evict(&self, _request: RequestId) -> Result<u64, ComputeError> {
        Ok(0)
    }

    /// Restore `request` from the snapshot [`Compute::evict`] took:
    /// re-acquire a GPU sequence reserving `context_tokens` and write the
    /// blob back into it. The request resumes decoding from exactly where
    /// it was evicted — no re-prefill. `Err` (`BAD_SNAPSHOT` at the leaf, or
    /// allocation failure) leaves the snapshot in place; the caller falls
    /// back to discarding it and re-prefilling, the same fallback the
    /// tier's own byte-budget discard uses.
    fn restore(&self, _request: RequestId, _context_tokens: u32) -> Result<(), ComputeError> {
        Ok(())
    }

    /// Discard `request`'s pending snapshot without restoring it (the host
    /// tier's byte budget could not hold it, or a restore attempt failed):
    /// frees the pinned buffer. The request re-prefills from scratch later.
    /// A request with no pending snapshot is a no-op.
    fn discard_snapshot(&self, _request: RequestId) {}

    // ── Live moves through KV-RAM (spec vram-budget/03 AC 37, GitHub #309) ─
    //
    // The scheduler moves a live sequence into and out of KV-RAM through
    // these two calls. A backend either moves it in the call -- the
    // defaults, through `evict` and `restore` -- or a window at a time on the
    // leaf's transfer stream, pumped by `kv_ram_advance` between steps like a
    // KV-disk transfer, so that no decode round waits on a whole-blob copy.

    /// Start moving live `request` off the device into KV-RAM, which has room
    /// for it. Returns the blob's bytes, held in KV-RAM from now on, and
    /// whether the move is done.
    fn kv_ram_move_out(&self, request: RequestId) -> Result<(u64, KvRamMove), ComputeError> {
        self.evict(request).map(|bytes| (bytes, KvRamMove::Done))
    }

    /// Start bringing `request`'s snapshot back from KV-RAM into a sequence
    /// reserving `context_tokens`, drawn now. `Err` leaves the snapshot where
    /// it was, as [`Compute::restore`]'s does.
    fn kv_ram_move_in(&self, request: RequestId, context_tokens: u32) -> Result<KvRamMove, ComputeError> {
        self.restore(request, context_tokens).map(|()| KvRamMove::Done)
    }

    /// Advance every windowed KV-RAM move under way, and report the ones that
    /// ended.
    fn kv_ram_advance(&self) -> Vec<KvRamEvent> {
        Vec::new()
    }

    /// Abandon `request`'s windowed move, once the copy in flight has landed:
    /// a move out frees the span it was writing and leaves the sequence
    /// live; a move in releases the sequence it was building and leaves the
    /// snapshot where it was.
    fn kv_ram_abandon(&self, _request: RequestId) {}

    // ── Prompt checkpoints on the device (GitHub #186, ADR 0029) ─────────
    //
    // Retained state's *policy* — which checkpoints exist, which one a
    // prompt matches, and which one a live request takes back — is CPU
    // bookkeeping in `crate::checkpoint`, testable without a GPU exactly as
    // the host tier's is, and what bounds it is the scheduler's retained slots
    // (GitHub #215). The methods below are where that bookkeeping meets device
    // memory. Capture and claim are not here at all: they ride on
    // [`PrefillJob`], because a claim has to happen at the moment the backend
    // builds the sequence and a capture at the moment the chunk ending on the
    // opener lands.

    /// The compatibility identity of the state this backend produces
    /// (GitHub #189, ADR 0029): the artifact it loaded, the KV format its
    /// pages are written in, the blob layout version its sequence pool
    /// writes, and the drafter bound at load.
    ///
    /// Read from the backend rather than assembled here, because only the
    /// backend knows two of the four. The blob layout version in particular
    /// belongs to the leaf — its state-section table is internal by design
    /// (ADR 0024), so a version this crate held its own copy of would not
    /// move when the table did, and a stale blob would restore garbage
    /// instead of being refused.
    ///
    /// The default is [`BlobIdentity::UNSET`]: a backend that retains nothing
    /// has no blobs to hand anybody, and an identity that matches no real
    /// load is the right answer for one.
    fn blob_identity(&self) -> crate::identity::BlobIdentity {
        crate::identity::BlobIdentity::UNSET
    }

    /// Release the device image `publisher`'s prompt checkpoint left behind,
    /// and the backend's own hold on the KV pages under it.
    ///
    /// Called when the scheduler discards a retained entry — a live request
    /// taking the pages back (retained state is the first victim, ADR 0023),
    /// or, from #187 on, a successor superseding it. The pages come
    /// back to the pool when every other holder has released too, so this is a
    /// handle drop and not a free, exactly like
    /// [`Compute::release_prefix`].
    fn release_checkpoint(&self, _publisher: RequestId) {}

    /// Bytes a materialized KV-RAM blob of a retained checkpoint needs.
    fn checkpoint_snapshot_size(&self, _publisher: RequestId) -> Result<u64, ComputeError> {
        Err(ComputeError::Kernel(-1))
    }

    /// Lazily materialize a retained checkpoint into pinned host memory and
    /// release its device image. Returns the host allocation's byte size.
    fn spill_checkpoint(&self, _publisher: RequestId) -> Result<u64, ComputeError> {
        Err(ComputeError::Kernel(-1))
    }

    // ── retained prefixes in KV-RAM (GitHub #190) ───────────────────────
    //
    // A retained prefix is named as a published head is: its publisher and
    // its length (one request may publish two heads, #187 x #188).

    /// Bytes a materialized KV-RAM blob of the prefix needs.
    fn prefix_snapshot_size(&self, _publisher: RequestId, _tokens: u32) -> Result<u64, ComputeError> {
        Err(ComputeError::Kernel(-1))
    }

    /// Write the prefix's blob into pinned host memory. The device prefix is
    /// left as it is: the scheduler releases it the usual way, through
    /// [`Compute::release_prefix`], once the blob exists. Returns its size.
    fn spill_prefix(&self, _publisher: RequestId, _tokens: u32) -> Result<u64, ComputeError> {
        Err(ComputeError::Kernel(-1))
    }

    /// Bring a spilled prefix back onto the device as a published prefix
    /// under the same name, its image in retained slot `slot` (GitHub #215),
    /// from its blob, which stays in KV-RAM. Returns the restore's wall time
    /// in microseconds.
    fn restore_prefix(
        &self,
        _publisher: RequestId,
        _tokens: u32,
        _slot: u32,
    ) -> Result<u64, ComputeError> {
        Err(ComputeError::Kernel(-1))
    }

    /// Free a spilled prefix's blob.
    fn discard_spilled_prefix(&self, _publisher: RequestId, _tokens: u32) {}

    // ── KV-disk, Tier 2 (spec vram-budget/03, ADR 0045) ─────────────────
    //
    // The tier's policy — what it holds, what goes first, when a request
    // waits — is the scheduler's, over `crate::disk::DiskTier`, testable on a
    // CPU like KV-RAM's. These calls are where it meets the files. A transfer
    // is never one call: it is started, then advanced by `disk_advance`
    // between steps (a window at a time, but for a write from KV-RAM, whose
    // windows go to the writer together, GitHub #828), so the model thread
    // waits on neither the disk nor a copy. The defaults are a backend with
    // no disk, which takes nothing.

    /// Whether the volume can take a file holding a blob of `bytes` now:
    /// room above its margin, and a store not refusing writes. The tier's own
    /// byte budget is the scheduler's ledger, not this. `freed_file_bytes` are
    /// the bytes of the files the write deletes first to make its room, which
    /// the volume gets back before the write lands (ADR 0045): it is asked
    /// only for the write's net growth.
    fn disk_fits(&self, _bytes: u64, _freed_file_bytes: u64) -> bool {
        false
    }

    /// Start writing `blob` to a file of its own from `from`, the header
    /// naming `meta`. Returns the blob's length, which the file's header
    /// records. Nothing is given up yet: the source keeps its bytes until
    /// [`Compute::disk_advance`] reports the spill. A spill from KV-RAM hands
    /// the writer its windows here (GitHub #828), so it moves with no advance
    /// and calls the waker ([`Compute::set_transfer_waker`]) as it lands.
    fn disk_spill(&self, _blob: DiskBlob, _from: DiskSource, _meta: DiskBlobMeta) -> Result<u64, ComputeError> {
        Err(ComputeError::Kernel(-1))
    }

    /// Start bringing `blob` back from its file into `into`. A live blob's
    /// file goes once it has landed; a retained blob's stays, since a claim
    /// never consumes (ADR 0029). A [`DiskTarget::Sequence`] allocates its
    /// sequence now, at the reservation the scheduler has charged.
    fn disk_restore(&self, _blob: DiskBlob, _into: DiskTarget) -> Result<(), ComputeError> {
        Err(ComputeError::Kernel(-1))
    }

    /// Advance every transfer under way, by at most one new window but a
    /// write from KV-RAM, which issues every window it can (GitHub #828), and
    /// report the ones that ended.
    fn disk_advance(&self) -> Vec<DiskEvent> {
        Vec::new()
    }

    /// Delete `blob`'s file, abandoning any transfer of it under way: a
    /// spill's source keeps its bytes, a restore's half-built sequence goes.
    fn disk_discard(&self, _blob: DiskBlob) {}

    /// Abandon the restore into `request` under way, leaving the file it
    /// reads: a checkpoint claimant cancelled before its state landed.
    fn disk_abandon_restore(&self, _request: RequestId) {}

    /// Withdraw the spill of `blob` from KV-RAM under way, its file deleted,
    /// its windows not yet written dropped (GitHub #828): a write for retained
    /// state giving way to a live move. Unlike [`Compute::disk_discard`] the
    /// source keeps its bytes. They are back where they came from once the
    /// windows already being written have drained, and
    /// [`Compute::disk_advance`] then reports the spill as one that failed.
    fn disk_withdraw(&self, _blob: DiskBlob) {}

    /// Call `waker` whenever a transfer moves on between advances
    /// ([`TransferWaker`], GitHub #828). A backend whose transfers move only
    /// at advances, the default, has nothing to call it for.
    fn set_transfer_waker(&self, _waker: TransferWaker) {}
}

/// The engine's scheduling interface — what the server drives.
///
/// The server submits requests and calls [`Scheduler::advance`] in a loop,
/// streaming the emitted [`SchedEvent`]s back to clients (SSE) and into the
/// telemetry writer. Production is the real engine (kernel leaf via FFI);
/// tests use a mock.
pub trait Scheduler: Send {
    /// Enqueue a new request. `class` is the admission / backfill class the
    /// server assigns at submission time (a foreground interactive request vs
    /// a background agent subtask); it drives admission priority + eviction
    /// order (ADR 0004). Returns the request's id. Fails with
    /// [`SubmitError::Full`] when the engine cannot admit it right now — the
    /// caller should retry or queue.
    fn submit(
        &mut self,
        input: RequestInput,
        class: RequestClass,
    ) -> Result<RequestId, SubmitError>;

    /// Whether [`Scheduler::submit`] would refuse `input` for good — an
    /// unknown model, a request past the context, one the pool can never
    /// hold — whatever else is in flight (GitHub #282). `None` when only
    /// room could keep it out: what a caller that queues on
    /// [`SubmitError::Full`] asks before it queues, since `submit` answers
    /// `Full` first and would hide a permanent refusal behind it.
    ///
    /// The default refuses nothing, so a scheduler without one queues
    /// everything its `submit` calls full.
    fn refusal(&self, input: &RequestInput) -> Option<SubmitError> {
        let _ = input;
        None
    }

    /// Draw request ids from `ids` from now on, instead of a count of the
    /// scheduler's own from 0: what a server hands every load's scheduler
    /// before its first submission. No default, so no scheduler leaves it by
    /// omission and counts from 0 on every load again; a wrapper hands it to
    /// the scheduler it wraps.
    fn share_request_ids(&mut self, ids: crate::types::RequestIds);

    /// Abort an in-flight request. The scheduler must stop dealing it work
    /// and release its resources no later than the next [`Scheduler::advance`].
    /// Returns `false` when the request is unknown or already complete.
    fn cancel(&mut self, request: RequestId) -> bool;

    /// A `/v1/decide` fan-out has ended (GitHub #270): every question
    /// answered or failed, or its caller gone. The **fan-out head** it kept
    /// is given up; nothing else is. Returns what that changed, for the
    /// caller to route like a step's events.
    ///
    /// The default keeps nothing, so it gives up nothing: a scheduler with no
    /// reuse boundaries has no fan-out head to hold.
    fn end_fan_out(&mut self, owner: crate::types::FanOutId) -> Vec<SchedEvent> {
        let _ = owner;
        Vec::new()
    }

    /// `request`, just submitted, is asked in the scope `kept_for` names: the
    /// retained state its prompt leaves or resumes from is not given up for a
    /// retained slot while that scope is open (GitHub #1030, ADR 0023).
    ///
    /// The default keeps nothing for it: a scheduler with no retained state
    /// has none to give up.
    fn keep_for(&mut self, request: RequestId, kept_for: crate::kept::KeptFor) {
        let _ = (request, kept_for);
    }

    /// Advance the engine by one scheduling step:
    /// - run **batched prefill** for queued requests (grouped into one GPU
    ///   batch to saturate the GPU and cut burst TTFT),
    /// - decode one token on each resident decode lane.
    ///
    /// Returns the events emitted this step (new tokens, completions,
    /// evictions, admissions).
    fn advance(&mut self) -> Vec<SchedEvent>;

    /// [`Scheduler::advance`], handing `prefilled` the events the step has
    /// emitted by the end of its prefill phase **before** its decode round
    /// runs (#518), and returning the rest.
    ///
    /// What the prefill phase emits is final when the phase ends: a prompt's
    /// chunks, a decision's answer, and a prompt's first token. A caller that
    /// streams them on at once makes none of them wait for the round. The
    /// default hands nothing early, so a scheduler without phases streams its
    /// step whole, as [`Scheduler::advance`] does.
    ///
    /// `prefilled` answers with the requests it ends on the first token it
    /// was just handed, a stop sequence that token completed: each ends with
    /// [`FinishReason::Stop`] before the lane deal, so it takes no lane and
    /// no decode round. An id whose first token was not in that hand-off is
    /// ignored.
    fn advance_with(&mut self, prefilled: &mut dyn FnMut(Vec<SchedEvent>) -> Vec<RequestId>) -> Vec<SchedEvent> {
        let _ = prefilled;
        self.advance()
    }

    /// True when no request is in flight (nothing to schedule).
    fn is_idle(&self) -> bool;

    /// Hand the backend `waker`, which it calls when a transfer to or from
    /// the disk moves on with no advance to move it (GitHub #828): the engine
    /// advances once on each call, idle or not. The default has no such
    /// transfer.
    fn set_transfer_waker(&mut self, waker: TransferWaker) {
        let _ = waker;
    }

    /// The loaded model id (for `GET /v1/models`).
    fn model_id(&self) -> &str;

    /// The model's context for one sequence, prompt plus generation, in
    /// tokens (for `GET /v1/models`; `submit` refuses anything over it).
    fn max_sequence_tokens(&self) -> u32;

    /// How many requests this scheduler holds in flight at once (GitHub
    /// #336): past it, [`Scheduler::submit`] answers [`SubmitError::Full`].
    /// What a caller that fans out sizes its waves by -- a load's decode
    /// lanes, since the 27B's are a load setting. The default is the most
    /// any load serves, [`crate::N_DECODE_LANES`]: a wave that wide is
    /// slower to admit on a narrower engine, never wrong.
    fn max_in_flight(&self) -> usize {
        crate::N_DECODE_LANES
    }

    /// How many retained slots hold this load's **retained prefixes** (GitHub
    /// #1025), the state one request leaves for a later one: 0 where it keeps
    /// none -- no slot, or prompt reuse off -- and from a scheduler that says
    /// nothing of them (the default).
    fn retained_prefix_slots(&self) -> u32 {
        0
    }

    /// The tokens of one KV page, whole pages of which a retained prefix
    /// covers.
    fn kv_page_tokens(&self) -> u32 {
        crate::KV_PAGE_TOKENS
    }

    /// The fewest rows of a prefill chunk on the GDN's prefill kernels
    /// (GitHub #1032, [`crate::question_cuts::QuestionCuts`]): 1 from a
    /// scheduler whose backend reads every width alike (the default).
    fn gdn_prefill_min_tokens(&self) -> u32 {
        1
    }

    /// Whether the prompt attention reads a key by the chunk it falls in
    /// (GitHub #1032, [`crate::question_cuts::QuestionCuts`]): no from a
    /// scheduler that says nothing of it (the default).
    fn prompt_keys_by_chunk(&self) -> bool {
        false
    }

    /// The load's **solo width** (GitHub #489), for `GET /v1/models`: the
    /// prefill chunk a prompt takes while no lane is decode-ready -- the
    /// prefill chunk itself on a load with no wider one. `None` from a
    /// scheduler that says nothing of its chunks (the default).
    fn prefill_chunk_solo(&self) -> Option<u32> {
        None
    }

    /// The operating mode (reported by telemetry interval lines).
    fn mode(&self) -> crate::types::EngineMode;

    /// What this scheduler has occupied right now (GitHub #216, ADR 0030).
    ///
    /// Plain reads of fields the admission machine already maintains for its
    /// own decisions — no allocation, no clock, no call into the leaf. The
    /// server reads it once per step, on the thread that owns the scheduler,
    /// and carries the answer along the fact channel it already sends after
    /// every step, so nothing downstream ever reaches across a thread for it.
    fn occupancy(&self) -> Occupancy;

    /// The content hash of the artifact this scheduler's backend runs on
    /// (GitHub #260) — what the server keys the **pointing head** on.
    ///
    /// [`crate::identity::ArtifactHash::UNKNOWN`] for a scheduler whose
    /// backend opened no artifact, which no calibration names: `point` then
    /// answers with the digit chain, as it does on any load nobody
    /// calibrated a head for.
    fn artifact(&self) -> crate::identity::ArtifactHash {
        crate::identity::ArtifactHash::UNKNOWN
    }
}

/// What a scheduler has occupied, at one instant (GitHub #216, ADR 0030).
///
/// `kv_used_pages` and `kv_pool_pages` are the two terms of the same pool, so
/// a reader has both on the same reading and never a ratio that hides which of
/// them moved. The pool's capacity rides along for exactly that reason;
/// nothing else constant does, because a constant read on every step is a
/// constant the load already knew before the first one.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Occupancy {
    /// Main-pool KV pages reserved by running requests, shared prefixes and
    /// retained tail pages.
    pub kv_used_pages: u32,
    /// The main pool's page capacity — constant for the process's life.
    pub kv_pool_pages: u32,
    /// The host KV-RAM tier's bytes in use: live snapshots and retained
    /// blobs together.
    pub kv_ram_used_bytes: u64,
    /// The KV-disk tier's bytes in use, files being written included (spec
    /// vram-budget/03); 0 on a load without the tier.
    pub kv_disk_used_bytes: u64,
}
