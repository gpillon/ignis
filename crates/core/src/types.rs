//! Shared types for the ignis engine's scheduling & state layer.
//!
//! This is the **stable public contract** between the engine (`ignis-core`)
//! and its consumers (the server crate, tests, the kernel leaf). The types
//! here are deliberately small and `Send + Sync` friendly. See
//! `records-2026-11-27:docs/archive/ignis-v1.md` §2 and `GLOSSARY.md` for the domain vocabulary.

/// Opaque id for a request admitted by the scheduler.
pub type RequestId = u64;

/// One count of request ids, shared by every scheduler it is handed
/// ([`crate::Scheduler::share_request_ids`]): the server's loads each build
/// a scheduler, and sharing one count makes a request id name one request
/// for the process's life rather than for one load's (ADR 0012).
#[derive(Clone, Debug, Default)]
pub struct RequestIds(std::sync::Arc<std::sync::atomic::AtomicU64>);

impl RequestIds {
    /// The next id of the count.
    pub fn next(&self) -> RequestId {
        self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    }
}

/// Index of a resident decode lane (0..`N_DECODE_LANES`).
pub type LaneId = usize;

/// A single model token, in the loaded model's tokenizer id-space.
pub type TokenId = u32;

/// Fixed number of resident decode lanes (v1: 8, sized for a ~10-subagent
/// concurrent coding workload; overflow goes to the host KV-RAM tier).
pub const N_DECODE_LANES: usize = 8;

/// Why a request's generation stopped (GitHub #61 / P1-25) — the reasons
/// the OpenAI surface reports as `finish_reason`: `stop` (the model's own
/// EOS token), `length` (`max_tokens`, or a scheduler-side reservation cap,
/// reached first), or `error` (the engine gave up on the request).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// The model generated its end-of-sequence token.
    Stop,
    /// `max_tokens` or the engine's KV reservation cap was reached before
    /// EOS.
    Length,
    /// The compute backend failed the request's prefill
    /// `MAX_PREFILL_ATTEMPTS` times in a row (GitHub #166): the request is
    /// ended rather than retried on every advance — or once, when the failed
    /// job cannot build its sequence again (GitHub #296,
    /// `PrefillJob::builds_its_sequence`).
    Error,
}

/// The engine's operating mode (what the scheduler + telemetry report).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineMode {
    /// Normal operation: decode lanes + admission active.
    Serving,
    /// No requests in flight.
    Idle,
}

/// A request as submitted to the scheduler: the prompt is **already
/// tokenized and chat-templated** (the server does that from the artifact's
/// frontend objects). The scheduler works on tokens, not raw messages.
#[derive(Debug, Clone)]
pub struct RequestInput {
    /// Model to route to. v1 loads a single model; validated against
    /// `Scheduler::model_id`.
    pub model: String,
    /// Tokenized + templated prompt.
    pub tokens: Vec<TokenId>,
    /// Generation parameters.
    pub params: DecodeParams,
    /// The prompt's positions, `rope_delta` and media items (GitHub #178),
    /// or `None` for a text-only request — today's path, unchanged.
    pub multimodal: Option<std::sync::Arc<crate::vision::Multimodal>>,
    /// The **generation opener** (GitHub #186, ADR 0029): how many leading
    /// prompt tokens end at the rendered prompt's last
    /// `<|im_start|>assistant\n`, the point where the prompt hands over to the
    /// model, and the last position every later turn of the conversation
    /// provably shares.
    ///
    /// `None` when the frontend could not report one — a prompt with no
    /// opener, or an opener whose byte offset does not tokenize to an exact
    /// token prefix of the prompt. In that case no checkpoint is taken at all,
    /// rather than one taken at a point the tokenizer disagrees about.
    ///
    /// It is a *structural* fact about the rendered prompt, known only to
    /// whoever rendered it and not recoverable from token ids. #188 adds the
    /// end of the system-and-tools block beside it for the same reason.
    pub opener_tokens: Option<u32>,
    /// The **last real user query** (GitHub #187, ADR 0029): how many leading
    /// prompt tokens end where the rendered prompt's last genuine
    /// `<|im_start|>user\n` message *begins* — genuine meaning not a
    /// `<tool_response>`, exactly the distinction the chat template's own
    /// `last_query_index` scan makes.
    ///
    /// It answers one question, at capture time: does a real user message lie
    /// between the checkpoint this request resumed from and the one it is
    /// taking? If it does, this capture opens a new turn and becomes its
    /// conversation's **turn-opening checkpoint**; if it does not, the request
    /// is another iteration of the same tool loop and supersedes what it
    /// claimed ([`crate::checkpoint::CheckpointPool::retain`]).
    ///
    /// `None` when the frontend could not report one — no user message in the
    /// render, or an offset that does not tokenize to an exact token prefix.
    /// A capture then counts as *not* turn-opening, because a wrong `true`
    /// retires the very entry a new user message would have matched.
    pub user_turn_tokens: Option<u32>,
    /// The **system block boundary** (GitHub #188, ADR 0029): how many leading
    /// prompt tokens end the rendered prompt's first
    /// `<|im_start|>system … <|im_end|>\n` — the reasoning instructions, the
    /// tools and the system message, which the template renders as one block.
    ///
    /// The mirror of [`Self::opener_tokens`], and the point a **retained
    /// prefix** is published at. The opener is the last position a
    /// conversation's own later turns share; this is the first position two
    /// *unrelated* requests share, which is all a burst of subagents has: no
    /// subagent's prompt extends its sibling's, so no prompt checkpoint can
    /// ever match between them.
    ///
    /// `None` when the frontend could not report one — a render that does not
    /// open with a system block, or a boundary whose byte offset does not
    /// tokenize to an exact token prefix of the prompt. Then nothing is
    /// published there, rather than a prefix published at a point the
    /// tokenizer disagrees about.
    pub system_block_tokens: Option<u32>,
    /// The **reuse boundaries** this request carries beside the system block
    /// (GitHub #270, ADR 0029): more prompt positions where its
    /// prefill is cut and the shared prefix ending there is published, each
    /// with how long it is kept.
    ///
    /// The server predicts them — a decision fan-out's head, an observed fork,
    /// a caller's reuse marker — and each is an **exact** token prefix of the
    /// prompt, not yet floored: the scheduler floors it to whole KV pages,
    /// walks it out of any media item, caps it at the publish reach and merges
    /// it with the others ([`crate::request::Request::reuse_boundaries`]).
    /// Empty for every request nobody predicted anything for.
    pub reuse_boundaries: Vec<ReuseBoundary>,
    /// What this request is a **decision** over (GitHub #238, ADR 0034): the
    /// **answer tokens** whose logits it reads, or — a `point` answered in
    /// one pass (GitHub #260, ADR 0038) — the one attention head it reads
    /// over an image span. `None` for every ordinary request.
    ///
    /// Carrying it here is what makes a decision a *kind* of request
    /// rather than a mode of the engine: the scheduler reads this to decide
    /// that the request ends where its prefill ends. A decision never takes
    /// a decode lane, never enters [`RequestState::Running`], generates
    /// nothing, and finishes with what it read at its prompt's last
    /// position: the **readout** of the answer tokens' logits, or the
    /// **attention readout**'s scores.
    ///
    /// It also changes what the request reserves. [`DecodeParams::max_tokens`]
    /// is meaningless here — nothing is generated — so the whole-sequence
    /// reservation is the prompt alone, and a decision is admitted on a
    /// prompt that fits however large a `max_tokens` came with it.
    pub decision: Option<DecisionRead>,
    /// The **constrained decode** this request generates under (GitHub #242, ADR
    /// 0034), or `None` for every request that generates freely.
    ///
    /// One permitted token set per token it will emit, in order
    /// ([`crate::constrained::Schedule`]). It is the request's whole generation
    /// budget and its whole stopping condition: a constrained decode ends when its
    /// schedule is exhausted, with [`FinishReason::Stop`], and **never on
    /// EOS** — a token drawn from a set of digits cannot be the EOS token,
    /// and [`DecodeParams::max_tokens`] is ignored, since a number with
    /// fewer digits than the caller asked for is not a shorter answer but a
    /// wrong one.
    ///
    /// Never set together with [`RequestInput::decision`]: a decision reads
    /// one position and generates nothing, a constrained decode generates from one.
    /// They are the two halves of ADR 0034, and a request is one or the
    /// other.
    pub constrained: Option<std::sync::Arc<crate::constrained::Schedule>>,
    /// The **forced literal** this request generates first (GitHub #286,
    /// spec server/11), or `None` for every request that does not force
    /// one: tokens forced one per round, at the generation's first token or
    /// right after the reasoning block, after which the request generates
    /// freely ([`crate::forced_literal`]). The opening of a tool call is
    /// what `tool_choice` forces this way.
    ///
    /// Never set together with [`RequestInput::constrained`], whose schedule
    /// owns every draw of its run.
    pub forced_literal: Option<std::sync::Arc<crate::forced_literal::ForcedLiteral>>,
    /// The **grammar** this request's answer is held to (GitHub #587, spec
    /// #287, ADR 0089): **structured output**. The model samples freely, the
    /// scheduler checks each draw of the answer before the next round
    /// consumes it, and a **miss** is **repaired** ([`crate::structured`]).
    /// `None` for every request whose answer is free.
    ///
    /// Never set together with [`RequestInput::constrained`], whose schedule
    /// owns every draw of its run. A turn whose tool call is forced is a
    /// call, and the server holds it to no answer's grammar; one that may
    /// call a tool admits the call's opener until its answer starts (#592,
    /// [`crate::structured::AnswerGrammar::admitting_tool_call`]). A request
    /// with **held tools** (#611) holds their calls to their tool calls'
    /// grammar, beside a [`RequestInput::forced_literal`] too (#615): the
    /// literal's tokens are the server's, fed to the grammar and never
    /// checked, and one the grammar does not take is not forced.
    pub grammar: Option<crate::structured::AnswerGrammar>,
    /// Whether this request is a **warm-up** (GitHub #282, the Responses
    /// WebSocket mode's `generate: false`): like a decision it ends where its
    /// prefill ends and generates nothing; unlike one it reads nothing out,
    /// and it publishes the retained state an ordinary request of the same
    /// prompt would — the retained prefix at the system block, the prompt
    /// checkpoint at the generation opener — for the turn that follows it.
    pub warm_up: bool,
}

/// Names one `/v1/decide` fan-out (GitHub #270): the owner of a **fan-out
/// head**, minted by the server and told to the scheduler again when the
/// fan-out ends ([`crate::scheduler::Scheduler::end_fan_out`]).
pub type FanOutId = u64;

/// How long the shared prefix published at a **reuse boundary** is kept once
/// nothing live stands on it (GitHub #270).
///
/// Ordered by how long that is: where two boundaries floor to one position,
/// the longer lifetime wins.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum BoundaryLifetime {
    /// Kept until its fan-out ends — the one departure from "free until the
    /// room is needed" (ADR 0029): nobody is expected to send that state
    /// again, and a slot per decision is more than the device has.
    FanOut(FanOutId),
    /// Kept until the device needs the room: a **retained prefix** (#188).
    Retained,
}

/// A prompt position a request's state is kept at for a later request to
/// resume from, and how long (GitHub #270, `GLOSSARY.md`'s **reuse boundary**).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReuseBoundary {
    /// Leading prompt tokens: an exact token prefix of the prompt, before any
    /// flooring.
    pub tokens: u32,
    pub lifetime: BoundaryLifetime,
}

impl ReuseBoundary {
    /// A boundary kept until the device needs the room: an observed fork's or
    /// a reuse marker's.
    pub fn retained(tokens: u32) -> Self {
        Self { tokens, lifetime: BoundaryLifetime::Retained }
    }

    /// A fan-out's head, kept until fan-out `owner` ends.
    pub fn fan_out(tokens: u32, owner: FanOutId) -> Self {
        Self { tokens, lifetime: BoundaryLifetime::FanOut(owner) }
    }
}

/// What a **decision** reads at its prompt's last position — the two
/// readout-class things the `Compute` seam carries in (ADR 0034, ADR 0038).
///
/// One or the other, never both: a decision is answered by one reading, and
/// the request kind is the same either way — it ends where its prefill ends.
#[derive(Debug, Clone, PartialEq)]
pub enum DecisionRead {
    /// The logits of these **answer tokens**: the **readout** (GitHub #237,
    /// #238).
    Answers(std::sync::Arc<[TokenId]>),
    /// One head's attention over one span of the prompt: the **attention
    /// readout** a `point` is answered from in one pass (GitHub #260).
    Attention(crate::pointing::AttentionQuery),
}

impl DecisionRead {
    /// The answer tokens, for a readout.
    pub fn answers(&self) -> Option<&std::sync::Arc<[TokenId]>> {
        match self {
            Self::Answers(answers) => Some(answers),
            Self::Attention(_) => None,
        }
    }

    /// The attention query, for an attention readout.
    pub fn attention(&self) -> Option<&crate::pointing::AttentionQuery> {
        match self {
            Self::Answers(_) => None,
            Self::Attention(query) => Some(query),
        }
    }
}

impl RequestInput {
    /// Whether this request is a **decision** (GitHub #238): it reads its
    /// answer out at the end of prefill and generates nothing.
    pub fn is_decision(&self) -> bool {
        self.decision.is_some()
    }

    /// Whether this request asks the model a **question** of `/v1/decide` and
    /// reads its answer at its prompt's end: a decision, or a constrained
    /// decode, the two halves of ADR 0034. Its prompt is cut the same way
    /// whatever is kept of it ([`crate::question_cuts::QuestionCuts`], GitHub
    /// #1032). A chat's answer held to a grammar or opened by a forced
    /// literal is none, nor is a reasoned question's reasoning, which
    /// generates.
    pub fn is_question(&self) -> bool {
        self.is_decision() || self.is_constrained()
    }

    /// Whether this request ends where its prefill ends: a decision, or a
    /// warm-up (GitHub #282). Either generates nothing.
    pub fn ends_at_prefill(&self) -> bool {
        self.is_decision() || self.warm_up
    }

    /// The attention readout this request is a decision over, if it is one
    /// (GitHub #260).
    pub fn attention(&self) -> Option<&crate::pointing::AttentionQuery> {
        self.decision.as_ref().and_then(DecisionRead::attention)
    }

    /// The fewest prompt tokens this request must leave itself to prefill:
    /// what [`RequestInput::reuse_reach`] and [`RequestInput::publish_reach`]
    /// hold back, and what the scheduler keeps its last chunk above.
    ///
    /// One token for any request that reads or draws at its last position
    /// (see [`RequestInput::reuse_reach`]); an **attention readout** needs
    /// more, [`crate::pointing::ATTENTION_MIN_CHUNK_TOKENS`], because the
    /// leaf reads the keys where the layer's prompt route materialized them
    /// and a chunk narrower than that takes a route that materializes none.
    pub fn prefill_tail(&self) -> usize {
        if self.attention().is_some() {
            crate::pointing::ATTENTION_MIN_CHUNK_TOKENS as usize
        } else if self.is_decision()
            || self.draws_forced_at_prefill()
            || self.checks_prefill_draw()
            || self.multimodal.is_some()
        {
            1
        } else {
            0
        }
    }

    /// Whether this request's grammar checks the draw its prefill makes
    /// (GitHub #587): the answer starts at the generation's first token,
    /// which the prefill draws, and a repair of it reads the scores that
    /// draw kept. A claimed state that covered the whole prompt would carry
    /// a draw with none, so such a request is left a token to prefill, for
    /// the reason [`RequestInput::reuse_reach`] gives. A request's held tool
    /// calls (#611) start in free text, where the first draw cannot miss
    /// unless a token holds the call's opener with more after it
    /// ([`crate::structured::AnswerGrammar::checks_first_draw`]). A first
    /// token a forced literal draws (#615) is the server's, fed to the
    /// grammar and never checked.
    pub fn checks_prefill_draw(&self) -> bool {
        self.grammar.as_ref().is_some_and(|grammar| grammar.checks_first_draw())
            && !self.params.starts_in_reasoning
            && !self.draws_forced_at_prefill()
    }

    /// Whether this request is a **constrained decode** (GitHub #242,
    /// `GLOSSARY.md`): it emits exactly its schedule's length in tokens, each
    /// drawn from that step's permitted set.
    pub fn is_constrained(&self) -> bool {
        self.constrained.is_some()
    }

    /// Whether this request's prefill draws its first token from a permitted
    /// set: a **constrained decode**, or a **forced literal** that starts at
    /// the generation (GitHub #286). Either must be left a token to prefill,
    /// for the reason [`RequestInput::reuse_reach`] gives.
    pub fn draws_forced_at_prefill(&self) -> bool {
        self.prefill_permitted().is_some()
    }

    /// The set this request's prefill draws its first generated token from:
    /// a constrained decode's first step, or a forced literal's first token
    /// when it starts at the generation (GitHub #286); `None` for a free
    /// draw, which is every other request's.
    pub fn prefill_permitted(&self) -> Option<crate::constrained::PermittedSet> {
        match &self.constrained {
            Some(schedule) => schedule.step(0),
            None => self.forced_literal.as_deref().and_then(crate::forced_literal::ForcedLiteral::prefill_step),
        }
    }

    /// The token the prefill's draw measures beside its set (GitHub #1001):
    /// the "no value" a constrained decode's first step offers, if it offers
    /// one ([`DecodeParams::measured`]).
    pub fn prefill_measured(&self) -> Option<TokenId> {
        self.constrained.as_ref()?.no_value().map(|no_value| no_value.token)
    }

    /// How many leading prompt tokens this request may **match** retained
    /// state over: all of them, or [`RequestInput::prefill_tail`] short of
    /// the prompt for a request that must be left something to prefill —
    /// one token, except an attention readout's nine.
    ///
    /// Two kinds of request must, for the same shape of reason. A
    /// **multimodal** claimant learns its own rope delta only from a prefill
    /// span (ADR 0029), and a **decision** (GitHub #238) reads its answer
    /// off a forward pass — a chunk with nothing left to prefill runs none,
    /// so there would be no logits at the last position to read. That is the
    /// empty-last-chunk trap, prevented rather than repaired, at the cost of
    /// one token's prefill.
    ///
    /// A **constrained decode** (GitHub #242) is in the set for the same reason wearing
    /// a different hat: its first token is *drawn by its prefill*, so a
    /// chunk with nothing to prefill draws nothing and the run would begin
    /// with whatever the claimed state left pending — a free token in the
    /// middle of forced text, which is the failure
    /// `crates/core/tests/permitted_decode_gpu.rs` was written after. So is
    /// a **forced literal** that starts at the generation (GitHub #286),
    /// whose first token is drawn the same way.
    ///
    /// Whether an entry *could* have covered the whole prompt depends on the
    /// chat template, which is exactly why this does not: the 27B's appends
    /// a closed, empty think block after the generation opener with thinking
    /// off, so its decision prompts run four tokens past the opener and
    /// nothing reaches their end anyway
    /// (`crates/server/tests/server_cpu/decide_prompt_tail.rs`). A template that *did*
    /// stop at the opener would walk straight into the trap, and the trim is
    /// what means nobody has to check which kind they have.
    ///
    /// Not to be confused with [`RequestInput::publish_reach`], which
    /// answers the other half of the same picture and does **not** have the
    /// same membership.
    pub fn reuse_reach(&self) -> usize {
        self.tokens.len().saturating_sub(self.prefill_tail())
    }

    /// How many leading prompt tokens this request may **publish** as a
    /// shared prefix: all of them, or [`RequestInput::prefill_tail`] short of
    /// the prompt for a **decision** (GitHub #238) or a constrained decode.
    ///
    /// The same arithmetic as [`RequestInput::reuse_reach`] over a
    /// deliberately different set, which is why they are two functions. A
    /// multimodal request publishes its whole head — it is a *claimant* that
    /// needs a tail to prefill, not a publisher — and folding the two
    /// together silently cut every multimodal prefix by a page.
    ///
    /// A decision is in this set because the two halves compose: what it
    /// publishes must be something it can also claim, and it may claim only
    /// `reuse_reach`. Publishing at its own prompt length would create an
    /// entry no decision could ever match, and — through the capture that
    /// rides a page-aligned publish — a prompt checkpoint covering the whole
    /// prompt.
    ///
    /// A forced literal that starts at the generation (GitHub #286) is in it
    /// for a reason of its own: a prefix published over its whole prompt
    /// would carry the token its prefill drew under the literal's first set,
    /// and hand that forced `<tool_call>` to the next request that claimed
    /// the prompt whole and never asked for a call.
    pub fn publish_reach(&self) -> usize {
        match self.is_decision() || self.draws_forced_at_prefill() {
            true => self.tokens.len().saturating_sub(self.prefill_tail()),
            false => self.tokens.len(),
        }
    }

    /// The last whole-page boundary at or before `at` that a prefix of this
    /// prompt may end at: the plain page floor, walked back out of any media
    /// item it would land inside (GitHub #193,
    /// [`crate::vision::Multimodal::floor_outside_media`]).
    pub fn prefix_floor(&self, at: u32, page_tokens: u32) -> u32 {
        match &self.multimodal {
            Some(multimodal) => multimodal.floor_outside_media(at, page_tokens),
            None if page_tokens == 0 => 0,
            None => (at / page_tokens) * page_tokens,
        }
    }

    /// The last position at or before `at` where this prompt's state may be
    /// kept: a question's by its `cuts` (GitHub #1032), and any other's in
    /// whole pages outside every media item, never past what the request may
    /// publish at all (GitHub #260). A head point holds back an attention
    /// readout's tail, and a head published inside it would both be an entry
    /// no head point can claim and cut this request's own reading chunk below
    /// what the leaf can read. `publish_reach` is the whole prompt for every
    /// request that holds nothing back.
    pub fn kept_floor(&self, at: u32, page_tokens: u32, cuts: Option<&crate::question_cuts::QuestionCuts>) -> u32 {
        match cuts {
            Some(cuts) => cuts.floor(self, at),
            None => {
                let reach = u32::try_from(self.publish_reach()).unwrap_or(u32::MAX);
                self.prefix_floor(at.min(reach), page_tokens)
            }
        }
    }

    /// Where this prompt's system block is kept as a retained prefix, in whole
    /// pages, or 0 where none is ([`crate::request::Request::retained_prefix_point`]
    /// says when): what a later prompt with the same block claims of it. `cuts`
    /// are a question's ([`crate::question_cuts::QuestionCuts::of`]).
    pub fn retained_block(&self, page_tokens: u32, cuts: Option<&crate::question_cuts::QuestionCuts>) -> u32 {
        self.system_block_tokens.map_or(0, |block| self.kept_floor(block, page_tokens, cuts))
    }

    /// Whether a media item spans the generation opener's page floor
    /// (GitHub #249): the floor lies inside it, so no prefix may end there and
    /// [`RequestInput::prefix_floor`] walks it back. The common case whenever
    /// a short question follows a picture. `false` without an opener.
    pub fn image_spans_opener_floor(&self, page_tokens: u32) -> bool {
        match self.opener_tokens {
            Some(opener) if page_tokens > 0 => {
                let floor = (opener / page_tokens) * page_tokens;
                self.prefix_floor(floor, page_tokens) < floor
            }
            _ => false,
        }
    }
}

/// Sampling / decoding parameters for a request.
///
/// The default remains **greedy + fixed seed** (ADR 0007). Positive
/// temperature enables the leaf's stochastic sampler, where the remaining
/// fields are applied per request (P3-04, GitHub #101).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecodeParams {
    /// Cap on generated tokens (`None` = until EOS / model max).
    pub max_tokens: Option<u32>,
    /// Sampling temperature (`0` = greedy).
    pub temperature: f32,
    /// Nucleus-sampling probability mass (`1` disables top-p filtering).
    pub top_p: f32,
    /// Candidate cap (`0` selects the leaf's 20-candidate default). This is
    /// an ignis extension, not part of the OpenAI Chat Completions standard.
    pub top_k: i32,
    /// One-time penalty for tokens already present in this sequence.
    pub presence_penalty: f32,
    /// Per-occurrence penalty for tokens already present in this sequence.
    pub frequency_penalty: f32,
    /// Sampling seed (fixed for reproducibility / the self-check).
    pub seed: u64,
    /// Keep decoding when the model emits its EOS token. This is reserved
    /// for bounded measurement streams that are cancelled by their window.
    pub ignore_eos: bool,
    /// The **thinking budget** (2026-09-24, [`crate::thinking_budget`]):
    /// the most tokens this request may emit with its reasoning block still
    /// open before the scheduler forces the model's own close. `None` never
    /// forces. Only meaningful for a generation that starts inside the block,
    /// and inert on a scheduler configured without a close sequence.
    pub thinking_budget: Option<u32>,
    /// The generation starts inside its reasoning block (GitHub #315, ADR
    /// 0048): the server's `decoder_starts_in_reasoning`, on chat completions
    /// and `/v1/responses`. While the block is open the scheduler hands the
    /// leaf its `</think>`, so an EOS drawn there becomes the close instead
    /// of a turn with no answer. Inert on a scheduler configured without a
    /// close sequence.
    pub starts_in_reasoning: bool,
    /// The temperature a **permitted draw's probability** is read at (GitHub
    /// #1004): the share the drawn token holds of its step's set, which is
    /// what a constrained decode reports for each digit, computed from the
    /// set's logits divided by it. Not the sampling temperature: the draw
    /// itself is `temperature`'s, and this moves only the number reported
    /// beside it. 1, the default, is the model's own share, the leaf's
    /// arithmetic before the field existed; a request with no permitted set
    /// never reads it.
    pub permitted_temperature: f32,
    /// The **measured token** of a permitted draw (GitHub #1001): a
    /// constrained decode's "no value", whose share of the step's set and
    /// itself is read beside the draw whether or not the set names it
    /// ([`crate::constrained::Draw::measured`]). The scheduler sets it on the
    /// prefill that draws a run's first step, from its schedule
    /// ([`crate::constrained::Schedule::no_value`]); `None` everywhere else,
    /// and a decode round never reads it.
    pub measured: Option<TokenId>,
}

impl Default for DecodeParams {
    fn default() -> Self {
        Self {
            max_tokens: None,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 0,
            ignore_eos: false,
            thinking_budget: None,
            starts_in_reasoning: false,
            permitted_temperature: 1.0,
            measured: None,
        }
    }
}

/// The lifecycle of a request inside the engine: admit → prefill → decode →
/// done / evict (`GLOSSARY.md`: "Prefill progress", "Lane", "KV-RAM").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestState {
    /// Accepted, queued, no lane yet.
    Admitted,
    /// Prefill in progress (global prefill lane / batched prefill).
    Prefilling,
    /// Holds a resident decode lane, generating.
    Running,
    /// Evicted to the host KV-RAM tier (core-06, GitHub #125): suspended
    /// with its state retained in host RAM. Reachable from `Running`
    /// (restores back onto a lane, no re-prefill) and from `Prefilling`
    /// (a half-prefilled request — GPU-resident but holding no decode
    /// lane — restores back into `Prefilling` at the chunk boundary it
    /// was snapshotted at, and re-earns a lane the normal way once its
    /// prefill completes).
    Evicted,
    /// Finished (reached `max_tokens` / EOS).
    Done,
}

/// Admission / backfill class for the admission state machine (ADR 0004).
/// Drives protection, backfill priority, and eviction ordering.
///
/// GitHub #120: reachable from HTTP as the **Lane tag** (`GLOSSARY.md`: "the
/// request's own statement of its class"), the `class` ignis extension field
/// (an unrecognized or absent wire value maps to `Interactive` — [`Default`]
/// mirrors that so every call site that has not yet heard otherwise gets the
/// same safe default).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum RequestClass {
    /// Foreground interactive request — highest priority, protected from
    /// eviction while active.
    #[default]
    Interactive,
    /// Background agent subtask — the backfill class that fills lanes left
    /// free by interactive traffic.
    Agent,
}

impl RequestClass {
    /// Parse the `class` ignis extension's wire value (GitHub #120):
    /// `"agent"` (case-insensitive) is [`RequestClass::Agent`]; anything
    /// else — including a value nobody has defined yet — maps to
    /// [`RequestClass::Interactive`], the documented safe default. Same
    /// mapping for the "@<lane>" suffix on the `model` field, ignis's second
    /// entry point for this same class.
    pub fn from_extension(value: &str) -> Self {
        if value.eq_ignore_ascii_case("agent") {
            RequestClass::Agent
        } else {
            RequestClass::Interactive
        }
    }

    /// The class a **decision** request is admitted under (GitHub #238,
    /// ADR 0034): the **Lane tag** it stated, or [`RequestClass::Agent`]
    /// when it stated none — where every other route defaults to
    /// [`RequestClass::Interactive`].
    ///
    /// ADR 0034 carries why, and carries it once:
    /// the short of it is that a decision has no residency an **eviction
    /// priority** could take and no decode lane to protect, so
    /// `Interactive` would spend a protection it cannot use on behalf of a
    /// conversation that could.
    ///
    /// A **constrained decode** question (GitHub #242) takes this default too, and the
    /// reasoning above is not why. It *does* hold a decode lane, for as many
    /// rounds as its number has digits. It takes `Agent` because it arrives
    /// on the same route as its siblings — a fan-out of questions over one
    /// `state` is agent-shaped work whichever primitive answers each one, and
    /// splitting the class by primitive would make a `point` outrank the
    /// `choice` beside it in the same request.
    ///
    /// `stated` is the tag the request carried, already read by
    /// [`RequestClass::from_extension`] — a tag that was stated but not
    /// understood is `Interactive` before it reaches here, because that
    /// rule belongs to the tag and not to the route. Only a request that
    /// stated *nothing* takes the decision's own default.
    pub fn for_decision(stated: Option<RequestClass>) -> Self {
        stated.unwrap_or(RequestClass::Agent)
    }

    /// The wire string for the `class` extension and the canonical
    /// `ignis.request.*` events (GitHub #120) — the inverse of
    /// [`RequestClass::from_extension`] for the two recognized classes.
    pub fn as_extension_str(&self) -> &'static str {
        match self {
            RequestClass::Interactive => "interactive",
            RequestClass::Agent => "agent",
        }
    }

    /// The class's rank in the **eviction** ordering (ADR 0023): lower ranks
    /// first, so `Agent` (the backfill class — a better victim) is `0` and
    /// `Interactive` is `1`. This is the single definition of "class" in
    /// "request class" for both eviction levels
    /// ([`crate::admission::retained_lane_is_better_victim`] on the GPU,
    /// [`crate::host::HostTier`]'s discard ordering on the host tier) — it
    /// is the *opposite* direction from the derived [`Ord`] on this type,
    /// which orders `Interactive` first for lane-dealing *admission*
    /// priority ([`crate::request::admit_candidates`]); the two orderings
    /// answer different questions and are not interchangeable.
    #[must_use]
    pub fn eviction_rank(&self) -> u8 {
        match self {
            RequestClass::Agent => 0,
            RequestClass::Interactive => 1,
        }
    }
}

/// The backfill class a request was admitted under by the admission state
/// machine (ADR 0004: "the port must preserve invariant behavior
/// (protection promotion, credit decay, frontier distance)").
///
/// A request is only admitted with a non-`None` class while a protection is
/// active (the protected head is blocked by the active set): the class says
/// *how* the request may use the donor's future capacity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BackfillClass {
    /// Admitted without borrowing a protection's future — a normal lane
    /// deal (the head of a blocked queue, or any deal with no protection).
    #[default]
    None,
    /// A *permanent* backfill: it fits the protected head's **future**
    /// capacity (head + non-donor incumbents + all persistent backfills
    /// admitted under this protection + this candidate ≤ pool capacity).
    /// It never borrows the donor's reserved pages.
    Persistent,
    /// A *temporary* borrower: it does not fit the head's future capacity,
    /// but its own service work fits within the protected head's
    /// **frontier distance** (the projected distance to the last still-active
    /// frozen donor) and the protection's **temporal credit**, so it
    /// completes before the donor's future capacity is needed.
    Temporal,
}

/// A request's speculative decode rounds (P5-06, GitHub #154, spec 05): how
/// many verify rounds it ran, how many drafts those rounds proposed, and how
/// many of them were committed. The reference's counters, same names.
///
/// One round is [`SpecCounters::round`]; a request's total is the sum of its
/// rounds. Carried per round on [`crate::DecodeOutcome`] and per request on
/// [`SchedEvent::Done`] — never per token.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpecCounters {
    /// Verify rounds run.
    pub rounds: u32,
    /// Draft tokens proposed to those rounds.
    pub drafted: u32,
    /// Draft tokens committed (the run past its anchor).
    pub accepted: u32,
    /// Rounds that proposed a draft at position `j + 1` (GitHub #160): the
    /// reference's per-slot acceptance profile (`pos=[...]` on its request
    /// log line). A block drafter decaying toward the end of its block and
    /// one that is simply wrong show the same `accepted / drafted`; these
    /// two tell them apart.
    pub drafted_at: [u32; DRAFT_POSITIONS],
    /// Rounds that committed the draft at position `j + 1`.
    pub accepted_at: [u32; DRAFT_POSITIONS],
    /// GitHub #689: of `rounds`, those that ran at the load's extended round
    /// shape; the rest ran at its base shape, the only one of a load at 7
    /// drafts or fewer.
    pub extended_rounds: u32,
    /// GitHub #690: of `rounds`, those of two lanes or more some but not all
    /// of whose lanes asked the extended shape going into them
    /// ([`splits_shape_asks`]), whichever shape they then ran at.
    pub split_rounds: u32,
    /// GitHub #719 (spec #711): of `rounds`, those of a mixed round, one whose
    /// lanes ran at both round shapes. Counted at neither `extended_rounds`
    /// nor the base shape's, whose rounds are the rest of `rounds`; each
    /// lane's drafted and accepted counts are its own.
    pub mixed_rounds: u32,
}

/// GitHub #690: whether a verify round of `lanes` lanes, `asking` of which
/// asked the extended shape going into it, split its lanes' asks: two lanes
/// or more, some of them asking and some not. A round of one lane runs at
/// the shape it asks, and in a round whose lanes all ask, or none do, no
/// lane's shape is another's choice.
pub fn splits_shape_asks(lanes: usize, asking: u32) -> bool {
    lanes >= 2 && asking > 0 && (asking as usize) < lanes
}

/// Draft positions the counters can carry: those a load at the widest
/// window any drafter takes reports (`WIDEST_DRAFT_TOKENS`, GitHub #685).
/// Each load reports its own ([`crate::speculation::draft_positions`]); the
/// positions past a round's window stay at zero.
pub const DRAFT_POSITIONS: usize =
    crate::speculation::draft_positions(crate::speculation::WIDEST_DRAFT_TOKENS) as usize;

impl SpecCounters {
    /// One verify round that proposed `drafted` tokens and committed
    /// `accepted` of them (the first `accepted` of the `drafted`, a run).
    pub fn round(drafted: u32, accepted: u32) -> Self {
        let mut drafted_at = [0; DRAFT_POSITIONS];
        let mut accepted_at = [0; DRAFT_POSITIONS];
        for (j, slot) in drafted_at.iter_mut().enumerate() {
            *slot = u32::from((j as u32) < drafted);
        }
        for (j, slot) in accepted_at.iter_mut().enumerate() {
            *slot = u32::from((j as u32) < accepted);
        }
        Self {
            rounds: 1,
            drafted,
            accepted,
            drafted_at,
            accepted_at,
            extended_rounds: 0,
            split_rounds: 0,
            mixed_rounds: 0,
        }
    }

    /// The same counters with every round at the extended round shape where
    /// `extended` (GitHub #689): a verify round's own, read off its run.
    pub fn at_shape(self, extended: bool) -> Self {
        Self { extended_rounds: if extended { self.rounds } else { 0 }, ..self }
    }

    /// The same counters with every round one of a mixed round where `mixed`
    /// (GitHub #719): a verify round's own, read off its run. A mixed round's
    /// lanes are counted here and not at a shape, so a round is at one of the
    /// base shape, the extended shape and the mixed round.
    pub fn in_mixed_round(self, mixed: bool) -> Self {
        Self { mixed_rounds: if mixed { self.rounds } else { 0 }, extended_rounds: if mixed { 0 } else { self.extended_rounds }, ..self }
    }

    /// The same counters with every round one that split its lanes' asks of
    /// the extended shape where `split` (GitHub #690): a verify round's own,
    /// read off its run.
    pub fn in_split_round(self, split: bool) -> Self {
        Self { split_rounds: if split { self.rounds } else { 0 }, ..self }
    }

    /// The per-position acceptance as the reference prints it: the
    /// percentage of rounds that committed position `j + 1` among those that
    /// proposed it, slot 1 first, `-` for a slot never proposed, trailing
    /// never-proposed slots dropped (`"94,72,46"` at a window of 3).
    pub fn acceptance_profile(&self) -> String {
        let proposed = self
            .drafted_at
            .iter()
            .rposition(|&drafted| drafted > 0)
            .map_or(0, |last| last + 1);
        (0..proposed)
            .map(|j| {
                if self.drafted_at[j] == 0 {
                    "-".to_string()
                } else {
                    let percent = 100.0 * f64::from(self.accepted_at[j]) / f64::from(self.drafted_at[j]);
                    format!("{}", percent.round() as u32)
                }
            })
            .collect::<Vec<_>>()
            .join(",")
    }
}

impl std::ops::Add for SpecCounters {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        let mut drafted_at = self.drafted_at;
        let mut accepted_at = self.accepted_at;
        for (mine, theirs) in drafted_at.iter_mut().zip(other.drafted_at) {
            *mine = mine.saturating_add(theirs);
        }
        for (mine, theirs) in accepted_at.iter_mut().zip(other.accepted_at) {
            *mine = mine.saturating_add(theirs);
        }
        Self {
            rounds: self.rounds.saturating_add(other.rounds),
            drafted: self.drafted.saturating_add(other.drafted),
            accepted: self.accepted.saturating_add(other.accepted),
            drafted_at,
            accepted_at,
            extended_rounds: self.extended_rounds.saturating_add(other.extended_rounds),
            split_rounds: self.split_rounds.saturating_add(other.split_rounds),
            mixed_rounds: self.mixed_rounds.saturating_add(other.mixed_rounds),
        }
    }
}

/// An event emitted by a scheduler step. This is what the server streams to
/// clients and what the telemetry writer logs (ADR 0007: the telemetry
/// counters are derived from these events).
#[derive(Debug, Clone)]
pub enum SchedEvent {
    /// A token was committed for a request — one event per token of a
    /// round's run, in order (P5-06, GitHub #154).
    Token { request: RequestId, token: TokenId },
    /// A request completed (`tokens` = total generated this request).
    Done {
        request: RequestId,
        tokens: u32,
        /// Why generation stopped (GitHub #61 / P1-25) — the server maps
        /// this straight to the OpenAI `finish_reason` field.
        reason: FinishReason,
        /// The request's speculative rounds, summed (P5-06, GitHub #154):
        /// `None` when it ran none — a load without speculation — so the
        /// request log never reports placeholder zeros.
        spec: Option<SpecCounters>,
        /// The **readout** a **decision** finished with (GitHub #238, ADR
        /// 0034), and `None` for every other request.
        ///
        /// This is the whole answer. A decision emits no
        /// [`SchedEvent::Token`] and its `tokens` is 0, so without this
        /// field its completion would carry nothing at all — which is why
        /// the readout rides the finish event rather than a second one.
        readout: Option<crate::decision::Readout>,
        /// The **attention readout** a head-point decision finished with
        /// (GitHub #260, ADR 0038): one pre-softmax score per key of the span
        /// it named, in order, and one key index per head of its head set
        /// when it named one (GitHub #263, ADR 0038) — `None` for every other
        /// request, and for a head point whose leaf could not read the keys,
        /// which then finishes with [`FinishReason::Error`].
        attention: Option<crate::pointing::AttentionScores>,
        /// The **trace** a **constrained decode** finished with (GitHub #242, ADR
        /// 0034), and `None` for every other request: one
        /// [`crate::constrained::Draw`] per emitted token, in order, each with
        /// its probability inside that step's permitted set.
        ///
        /// It rides the finish event beside the readout, and for the same
        /// reason: a run's answer is the whole run — the digits *and*
        /// the confidences that make it a reading rather than a guess — and
        /// there is no useful partial form of it. A per-token field on
        /// [`SchedEvent::Token`] would instead put a `None` on every token
        /// event this engine emits, forever, to carry a number that only
        /// means anything six at a time.
        ///
        /// `Some` with fewer draws than the constrained decode has steps is a run the
        /// engine cut short; the tokens are still the `SchedEvent::Token`s
        /// that preceded it, and this says how far it got.
        drawn: Option<Vec<crate::constrained::Draw>>,
        /// What the request's **thinking budget** did (spec server/08): the
        /// budget it ran under and, when the close was forced, how many
        /// tokens it had emitted by then. `None` when no budget was in
        /// effect — none asked for, no room above the answer reserve, or a
        /// scheduler without a close sequence — so a report never says
        /// "not forced" about a budget that could not have been.
        thinking: Option<crate::thinking_budget::BudgetOutcome>,
        /// The output index of the `</think>` the leaf drew in place of an
        /// EOS inside the request's reasoning block (GitHub #315, ADR 0048),
        /// and `None` on every request it did not happen to. Apart from
        /// `thinking`, which only a budget has: a redirect needs none.
        reasoning_redirected_at: Option<u32>,
    },
    /// A **miss** of a request held to a **grammar** (#593): a sampled token
    /// the grammar rejected, reported where the scheduler repairs it, with the
    /// **repair**'s time in microseconds -- `None` when the miss could not be
    /// repaired, and the request then ends with an error. The telemetry
    /// consumer sums them per request, so the line a request ends with --
    /// `done`, or `cancelled` for one cut by its deadline or let go -- says
    /// what its grammar did, whichever way it ended. A request with no grammar
    /// never has one.
    Miss {
        request: RequestId,
        repair_micros: Option<u32>,
    },
    /// A request was admitted onto a decode lane. `backfill` is the class
    /// the admission state machine admitted it under (ADR 0004): `None` for
    /// a normal deal, `Persistent` / `Temporal` for a backfill admitted
    /// while a protection is active (see [`BackfillClass`]).
    Admitted {
        request: RequestId,
        lane: LaneId,
        backfill: BackfillClass,
    },
    /// The admission state machine froze a protection (ADR 0004): the
    /// `head` request is blocked by the active set, so the machine froze
    /// the active incumbents and selected `donors` — the earliest-completion
    /// prefix whose release makes the head feasible. No donor is evicted
    /// while the protection is open; backfills admitted under it may not
    /// borrow the donor's reserved pages (see [`BackfillClass`]).
    Protected {
        epoch: u64,
        head: RequestId,
        donors: Vec<RequestId>,
    },
    /// A request was evicted from a decode lane to the host KV-RAM tier
    /// (sibling prefix reuse will restore it instead of re-prefilling).
    /// `snapshot_micros` is the wall time [`Compute::evict`](crate::scheduler::Compute::evict)
    /// took (GitHub #125) — the request log's own attribution of the
    /// tier's cost, alongside [`SchedEvent::Restored::restore_micros`]. For a
    /// move a window at a time (GitHub #309) it is the move's whole span,
    /// start to landing, during which the other lanes kept decoding: not a
    /// stall.
    Evicted {
        request: RequestId,
        snapshot_micros: u64,
    },
    /// A request was restored from the host KV-RAM tier (its KV + GDN state
    /// came back from host RAM — no re-prefill, core-06). `lane` is the
    /// decode lane it was restored onto, or `None` for a half-prefilled
    /// request restored back into `Prefilling` (P4-07, GitHub #125), which
    /// holds no lane until its prefill completes. `restore_micros` is the
    /// wall time [`Compute::restore`](crate::scheduler::Compute::restore)
    /// took -- or, for a move a window at a time (GitHub #309), its span,
    /// start to landing.
    Restored {
        request: RequestId,
        lane: Option<LaneId>,
        restore_micros: u64,
    },
    /// A request was re-queued for re-prefill (core-06): its host-tier
    /// snapshot was discarded (the tier was full), so it goes back to
    /// `Admitted` and re-prefills from the start.
    Requeued { request: RequestId },
    /// A **live** snapshot was dropped out of the KV-RAM tier to make room
    /// for another one (GitHub #224): the tier's own eviction, the mirror of
    /// [`SchedEvent::Evicted`]'s departure from the device. The owning
    /// request loses every prefilled token and re-prefills from the start.
    ///
    /// A [`SchedEvent::Requeued`] always accompanies this one, but requeue
    /// is *not* the same fact: it also fires when a restore fails, which
    /// costs the same re-prefill without KV-RAM having evicted anything. The
    /// tier's eviction counter is projected from this event and never from
    /// `Requeued`, so the two causes stay apart.
    SnapshotDropped { request: RequestId },
    /// A request's prefill reused a cached prefix (core-07): the `tokens`
    /// leading prompt tokens were skipped — the shared KV prefix is already
    /// warm, so no redundant prefill. Telemetry accumulates these into the
    /// `sibling_prefix_reused_tok` counter (design §5, `server-02`).
    ///
    /// Since GitHub #188 the entry may be a **retained prefix**, whose
    /// publisher has already finished, rather than a live sibling's. The claim
    /// is the same act on the same object, so it is the same event; `retained`
    /// is what tells the two apart (GitHub #190), so sibling reuse and
    /// cross-request reuse are never summed into one number.
    ///
    /// Emitted on the chunk that lands the claim, as
    /// [`SchedEvent::StateReused`] is (GitHub #445): a claim whose request
    /// gave it up while waiting for room, and then prefilled the prefix
    /// itself, never reports one.
    PrefixReused {
        request: RequestId,
        tokens: u32,
        /// The claimed entry's publisher had already finished: this was
        /// reuse of retained state, not of a concurrent sibling's prefix.
        retained: bool,
        /// The tier a retained prefix came from (GitHub #325): `device` for
        /// one that never left the card, `kv_ram` for one this very claim
        /// brought back. Meaningless for a live sibling's.
        source: crate::checkpoint::ReuseSource,
    },
    /// A request's prefill resumed from **retained state** left by an earlier,
    /// already-finished request (GitHub #186, ADR 0029): the `tokens` leading
    /// prompt tokens — everything up to that state's generation opener — were
    /// not prefilled at all.
    ///
    /// Emitted once per request, on the chunk that actually landed the claim,
    /// so a claim whose prefill batch failed and was retried is reported when
    /// it succeeds and never twice. This is where the request log's
    /// `reuse_source`, `reused_prompt_tokens` and `restore_ms` come from; a
    /// request that reused nothing emits none of it, which is what "source
    /// `none`" means.
    StateReused {
        request: RequestId,
        /// The residency tier the state came from (`device`; #190 adds
        /// `kv_ram`).
        source: crate::checkpoint::ReuseSource,
        /// Leading prompt tokens skipped.
        tokens: u32,
        /// What the restore itself cost — the device-to-device clone of the
        /// checkpoint into this request's slot, measured by the backend.
        restore_micros: u64,
        /// Which kind of retained state the prefill resumed from (GitHub
        /// #216), named by the site that holds the claim rather than left to
        /// be guessed from the tier it came out of.
        kind: crate::checkpoint::RetainedKind,
    },
    /// Something happened to retained state in one residency tier (GitHub
    /// #190) — a hit, a miss, a spill, a discard or a restore, as
    /// [`crate::checkpoint::RetainedStateOperation`] defines each. It names
    /// no request: a spill or a discard happens to state no live request
    /// owns, usually while making room for some other request. `kind` names
    /// which of the two kinds of retained state moved (GitHub #216) — a
    /// prompt checkpoint or a shared prefix — so the two are not read back as
    /// one thing. Every site that reports one holds the blob or entry the
    /// kind comes from, so it is never inferred from `source` or `operation`.
    RetainedState {
        operation: crate::checkpoint::RetainedStateOperation,
        source: crate::checkpoint::ReuseSource,
        kind: crate::checkpoint::RetainedKind,
    },
    /// A publish or a capture `request` would have left was not taken (GitHub
    /// #215, ADR 0030): no retained slot was free and no retained state could
    /// give one up, or a checkpoint's tail page found no KV page. The request
    /// runs regardless; it only leaves no reuse behind.
    RetainedSlotSkipped {
        request: RequestId,
        skip: crate::retained_slot::RetainedSkip,
        /// The retained slots held when it was skipped, of `capacity`.
        in_use: u32,
        capacity: u32,
    },
    /// How many of the load's retained slots are held (GitHub #215), reported
    /// on the step it changed.
    RetainedSlots { in_use: u32, capacity: u32 },
    /// A **live** snapshot was written to KV-disk (spec vram-budget/03, ADR
    /// 0045): straight from the device (`from` [`DiskSource::Device`], a
    /// victim KV-RAM could not take) or demoted from KV-RAM to make room
    /// there. Reported when the file commits, the moment its source gives
    /// its bytes up. `ignis_kv_disk_spills_total{from}` counts these; a
    /// device-to-KV-RAM move stays [`SchedEvent::Evicted`], and retained
    /// state moving to the disk is a [`SchedEvent::RetainedState`] spill.
    ///
    /// [`DiskSource::Device`]: crate::scheduler::DiskSource::Device
    DiskSpilled {
        request: RequestId,
        from: crate::scheduler::DiskSource,
    },
    /// A KV-disk transfer failed (spec vram-budget/03): a write refused or
    /// failed — nothing lost, the blob stays where it was — or a file that
    /// failed its check on the way back, never restored.
    /// `ignis_kv_disk_failures_total{op}` counts these.
    DiskFailure { op: crate::scheduler::DiskOp },
    /// One chunked-prefill step landed for `request` (P3-01, ADR 0018;
    /// P3-06 request log): `chunk_tokens` is this chunk's width,
    /// `prefilled_tokens` the cumulative prompt tokens sent to the compute
    /// backend so far (`== prompt_tokens` once prefill completes).
    /// Diagnosis-only, like `PrefixReused` — never a scheduling signal, and
    /// never a substitute for the live/live gate measurement (ADR 0011).
    PrefillChunk {
        request: RequestId,
        chunk_tokens: u32,
        prefilled_tokens: u32,
        /// Wall time this chunk spent encoding a media item (GitHub #192),
        /// in microseconds — 0 on a text chunk and on one that reuses a
        /// live embedding. Telemetry sums it per request, so a slow
        /// multimodal TTFT is attributable to the encode and not only to
        /// preprocessing.
        encode_micros: u64,
        /// Whether the scheduler chose the solo width for this chunk (GitHub
        /// #489): no lane was decode-ready. Always `false` on a load whose
        /// solo width is its prefill chunk. A prompt's last chunk, shorter
        /// than either width, still says which one it was cut at.
        solo: bool,
    },
    /// `request`'s queue for the prefill lane changed (spec #767, GitHub
    /// #770): an overtake passed it, its first prefill call started, or a
    /// call of it started that differs from the one before in whether it
    /// overtakes. Every request has one when its first call starts, with the
    /// overtake share at 0 too; a request passed and then cancelled before
    /// any call still has its passes. The last one says what the request log
    /// reports.
    PrefillQueue { request: RequestId, queue: PrefillQueue },
    /// An overtake ended (spec #767, GitHub #770): its members finished
    /// their prefill, passing `holder`, the prompt holding the prefill lane,
    /// or a call of it failed, or none of them has prefill left (a cancel, a
    /// move off the device). One per overtake, however many calls it took:
    /// `call_micros` is the wall time of all of them, which the share
    /// counted.
    Overtake {
        holder: RequestId,
        members: Vec<RequestId>,
        /// Wall time of the overtake's calls, in microseconds.
        call_micros: u64,
        /// The overtake share's balance against the holder after it, in
        /// microseconds: what the share still allows (the holder's own
        /// prefill time times `share / (1 - share)`) less what overtakes
        /// spent. Negative while an overrun is paid back by the holder's
        /// next chunks.
        balance_micros: i64,
        /// Whether it ended on a failed call, its first or a later one.
        failed: bool,
    },
}

/// How a request queued for the prefill lane (spec #767, GitHub #770): what
/// [`SchedEvent::PrefillQueue`] reports and the request log's prefill fields
/// say.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefillQueue {
    /// Time from the request's submission to the start of its first prefill
    /// call, in microseconds, whether that call lands or fails; `None` until
    /// it starts.
    pub wait_micros: Option<u64>,
    /// Whether its latest prefill call is an overtake's: it passed the
    /// prefill lane's holder.
    pub overtook: bool,
    /// How many overtakes passed it while it waited and could have overtaken
    /// too, having arrived before them.
    pub passed: u32,
}

/// Errors from submitting a request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SubmitError {
    /// The engine cannot admit the request right now (all lanes + admission
    /// capacity in use). The caller should retry or queue.
    Full,
    /// The request named a model the engine does not load.
    UnknownModel(String),
    /// The request's KV reservation (prompt + token budget in pages)
    /// exceeds the whole pool — it can never be admitted, even alone.
    /// Rejected at submit rather than left to block the queue forever.
    Oversized,
    /// The request's sequence (prompt + `max_tokens`, or a prompt that
    /// leaves no room to generate when `max_tokens` is absent) is longer
    /// than the engine's per-sequence limit, `max_context` (GitHub #166).
    /// The leaf cannot reserve more than that for one sequence however
    /// empty the pool is, so it is rejected at submit.
    ContextExceeded {
        /// Prompt tokens plus the requested generation budget.
        requested: u64,
        /// The per-sequence limit (`SchedulerConfig::max_sequence_tokens`).
        limit: u32,
    },
}

impl std::fmt::Display for SubmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SubmitError::Full => write!(f, "engine cannot admit the request (full)"),
            SubmitError::UnknownModel(m) => write!(f, "unknown model: {m}"),
            SubmitError::Oversized => write!(
                f,
                "request KV reservation exceeds the whole pool (oversized)"
            ),
            SubmitError::ContextExceeded { requested, limit } => write!(
                f,
                "request needs {requested} tokens (prompt + max_tokens), over the {limit}-token context limit"
            ),
        }
    }
}

impl std::error::Error for SubmitError {}

/// Errors from a compute step (prefill / decode) driven by the scheduler.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ComputeError {
    /// The kernel leaf reported a CUDA / argument error (return code).
    Kernel(i32),
    /// A request was asked to generate beyond its `max_tokens` / EOS while
    /// still scheduled (a soft stop, not a fault).
    Stopped,
}

impl std::fmt::Display for ComputeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ComputeError::Kernel(rc) => write!(f, "kernel error (rc = {rc})"),
            ComputeError::Stopped => write!(f, "request stopped (max_tokens / EOS)"),
        }
    }
}

impl std::error::Error for ComputeError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognized_extension_values_parse_case_insensitively() {
        assert_eq!(RequestClass::from_extension("agent"), RequestClass::Agent);
        assert_eq!(RequestClass::from_extension("Agent"), RequestClass::Agent);
        assert_eq!(RequestClass::from_extension("AGENT"), RequestClass::Agent);
        assert_eq!(
            RequestClass::from_extension("interactive"),
            RequestClass::Interactive
        );
    }

    #[test]
    fn an_unrecognized_or_empty_value_maps_to_the_safe_default() {
        assert_eq!(
            RequestClass::from_extension("classifier"),
            RequestClass::Interactive
        );
        assert_eq!(RequestClass::from_extension(""), RequestClass::Interactive);
    }

    #[test]
    fn default_is_interactive() {
        assert_eq!(RequestClass::default(), RequestClass::Interactive);
    }

    #[test]
    fn as_extension_str_round_trips_through_from_extension() {
        for class in [RequestClass::Interactive, RequestClass::Agent] {
            assert_eq!(RequestClass::from_extension(class.as_extension_str()), class);
        }
    }

    /// Per-position counts whose first positions are `first`, every later
    /// position the counters carry at zero (GitHub #685: the counters carry
    /// the widest window any drafter takes, whatever a round's own).
    fn at_positions(first: &[u32]) -> [u32; DRAFT_POSITIONS] {
        let mut counts = [0; DRAFT_POSITIONS];
        counts[..first.len()].copy_from_slice(first);
        counts
    }

    #[test]
    fn a_round_marks_the_positions_it_proposed_and_the_run_it_committed() {
        // GitHub #160: seven drafts, the first three committed.
        let round = SpecCounters::round(7, 3);
        assert_eq!(round.rounds, 1);
        assert_eq!(round.drafted_at, at_positions(&[1; 7]));
        assert_eq!(round.accepted_at, at_positions(&[1, 1, 1]));
        // A short lane at extent 2, nothing accepted.
        let short = SpecCounters::round(2, 0);
        assert_eq!(short.drafted_at, at_positions(&[1, 1]));
        assert_eq!(short.accepted_at, [0; DRAFT_POSITIONS]);
        // Extent 0: proposes nothing, so no position is counted.
        assert_eq!(SpecCounters::round(0, 0).drafted_at, [0; DRAFT_POSITIONS]);
    }

    #[test]
    fn rounds_add_per_position_and_print_the_reference_profile() {
        // GitHub #160: two full rounds committing 7 and 1, one round at
        // extent 3 committing 2 -- the sum's profile is what the reference's
        // request log prints as `pos=[...]`, rounded, slot 1 first.
        let total = SpecCounters::round(7, 7) + SpecCounters::round(7, 1) + SpecCounters::round(3, 2);
        assert_eq!(total.rounds, 3);
        assert_eq!(total.drafted, 17);
        assert_eq!(total.accepted, 10);
        assert_eq!(total.drafted_at, at_positions(&[3, 3, 3, 2, 2, 2, 2]));
        assert_eq!(total.accepted_at, at_positions(&[3, 2, 1, 1, 1, 1, 1]));
        assert_eq!(total.acceptance_profile(), "100,67,33,50,50,50,50");
        // A window of 3 prints three slots, never the unused tail.
        let narrow = SpecCounters::round(3, 3) + SpecCounters::round(3, 0);
        assert_eq!(narrow.acceptance_profile(), "50,50,50");
        // A request that ran no drafting round has no profile.
        assert_eq!(SpecCounters::round(0, 0).acceptance_profile(), "");
        assert_eq!(SpecCounters::default().acceptance_profile(), "");
    }
}
