//! A **constrained decode**: a decision whose answer is *generated*, one constrained
//! token at a time (GitHub #242, ADR 0034, spec 06).
//!
//! The readout primitives ([`crate::decision`]) read one position and name
//! their answer with one vocabulary entry, so they can only ever produce one
//! symbol. A **number** is the primitive they cannot express: K positions,
//! each restricted to the digit alphabet, read in order. A point is two of
//! them and a box is four.
//!
//! What crosses the `Compute` seam for this is a **permitted token set per
//! step** — never logits. The leaf masks everything outside the set and
//! samples normally, so the constraint composes with temperature, top-k,
//! seeds and penalties, and the answer comes back as a token id exactly as
//! an unconstrained one does. ADR 0034 rejects the alternative (a
//! full-vocabulary row back per step: 248,320 f32 on the 27B, six
//! synchronisations for a three-digit number) and it must not creep back.
//!
//! # The one-round lag, which is a property of the leaf and not of this type
//!
//! A decode round **returns the token the previous call drew** and draws the
//! next one. The first token of a run is therefore drawn by the *prefill*,
//! which is why [`crate::scheduler::PrefillJob::permitted`] exists at all:
//! a run that constrained only its rounds would commit the prompt's own free
//! successor as the first token of its forced text. That cost a failed GPU
//! test to learn (`crates/core/tests/permitted_decode_gpu.rs`), and the seam
//! keeps it visible rather than hiding it — a backend that hid it would let
//! a scheduler with exactly that bug pass on CPU.
//!
//! Round `i` draws step `i`'s token, and since GitHub #996 the round emits
//! it too ([`crate::scheduler::DecodeJob::emits_draw`]), as the prefill
//! emits its own (#518). So a K-step run costs one constrained prefill and
//! K-1 rounds, and ends on the round that draws its last step: the round
//! after it would draw nothing anybody wants, under no set, which on a load
//! with a drafter made it a verify round.

use std::sync::Arc;

use crate::types::TokenId;

/// The most tokens one step may permit.
///
/// Restated here rather than imported from [`crate::step`], which is
/// `#![cfg(feature = "cuda")]` — the same reason
/// [`crate::scheduler::NO_HOST_ROOM`] restates a leaf ABI constant. The
/// scheduler, the mock and the wire types are all CPU-only and all need to
/// refuse an over-wide set *before* a GPU is involved; the leaf checks it
/// again on its own side, because a cap enforced in one place only is a cap
/// that a second caller walks past.
pub const MAX_PERMITTED_TOKENS: usize = 32;

/// The tokens one step of a constrained decode may draw from.
///
/// An `Arc` because a constrained decode is cloned onto every job of the request that
/// carries it, and a step's set is the same handful of digit ids each time.
pub type PermittedSet = Arc<[TokenId]>;

/// The permitted set's **second form** (GitHub #586, spec #287): a mask over
/// the whole vocabulary, one bit per logits column, which is what a **repair**
/// restricts a position to ([`crate::scheduler::Compute::repair`]).
///
/// A grammar's permitted set runs to any number of ids — almost the whole
/// vocabulary inside a free string — so it cannot be a [`PermittedSet`], whose
/// cap is what lets the leaf stage it in a fixed row. The short form stays for
/// schedules and forced literals; this one crosses the seam only on a repair.
/// Either way only a mask goes down, and no logits come up (ADR 0034).
///
/// Column `v` is bit `v % 64`, least significant first, of word `v / 64` —
/// the leaf's layout (`ignis_program_repair`), so the words cross as they
/// are. A mask is built for one vocabulary and never permits a column past
/// it, and it permits at least one token: a set that permits nothing is a
/// grammar that stranded its answer, and is refused here rather than handed
/// to the leaf to refuse.
#[derive(Clone, PartialEq, Eq)]
pub struct PermittedMask {
    vocab: u32,
    words: Arc<[u64]>,
}

impl PermittedMask {
    /// The mask whose words are `words` over a vocabulary of `vocab` columns,
    /// or why it is not one: `ceil(vocab / 64)` words, no bit past the
    /// vocabulary, at least one bit set.
    pub fn from_words(vocab: u32, words: Vec<u64>) -> Result<Self, String> {
        let expected = (vocab as usize).div_ceil(64);
        if words.len() != expected {
            return Err(format!(
                "a mask of {} words for a vocabulary of {vocab} columns, which takes {expected}",
                words.len()
            ));
        }
        let tail = vocab % 64;
        if tail != 0 && words[expected - 1] >> tail != 0 {
            return Err(format!("the mask permits a column past the vocabulary of {vocab}"));
        }
        if words.iter().all(|&word| word == 0) {
            return Err("the mask permits no token".to_owned());
        }
        Ok(Self {
            vocab,
            words: words.into(),
        })
    }

    /// The mask permitting exactly `ids` over a vocabulary of `vocab`
    /// columns, or why it is not one (an id past the vocabulary, or none).
    pub fn from_ids(vocab: u32, ids: &[TokenId]) -> Result<Self, String> {
        let mut words = vec![0u64; (vocab as usize).div_ceil(64)];
        for &id in ids {
            if id >= vocab {
                return Err(format!("token {id} is outside the vocabulary of {vocab}"));
            }
            words[id as usize / 64] |= 1 << (id % 64);
        }
        Self::from_words(vocab, words)
    }

    /// The vocabulary the mask was built for.
    pub fn vocab(&self) -> u32 {
        self.vocab
    }

    /// The words as the leaf reads them.
    pub fn words(&self) -> &[u64] {
        &self.words
    }

    /// Whether the mask permits `id`; never an id past its vocabulary.
    pub fn permits(&self, id: TokenId) -> bool {
        id < self.vocab && self.words[id as usize / 64] >> (id % 64) & 1 == 1
    }

    /// The permitted ids, in ascending order.
    pub fn ids(&self) -> impl Iterator<Item = TokenId> + '_ {
        self.words.iter().enumerate().flat_map(|(index, &word)| {
            let mut rest = word;
            std::iter::from_fn(move || {
                (rest != 0).then(|| {
                    let bit = rest.trailing_zeros();
                    rest &= rest - 1;
                    index as TokenId * 64 + bit
                })
            })
        })
    }

    /// How many ids the mask permits.
    pub fn count(&self) -> usize {
        self.words.iter().map(|word| word.count_ones() as usize).sum()
    }
}

/// A mask's 3,880 words would bury every log line it appears in; its size
/// says what a reader needs.
impl std::fmt::Debug for PermittedMask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PermittedMask")
            .field("vocab", &self.vocab)
            .field("permitted", &self.count())
            .finish()
    }
}

/// The schedule of permitted sets a **constrained request** generates under:
/// one set per token it will emit, in order.
///
/// Its length is the request's whole generation **budget**, and for a
/// schedule with no [`Schedule::terminator`] it is also the whole stopping
/// condition: the run ends when the schedule is spent and **never on EOS**,
/// because a token drawn from a set of digits cannot be the EOS token.
///
/// A schedule **with** a terminator ends on whichever comes first. That is
/// not EOS by another name and the distinction is the point: EOS is the
/// model deciding it has nothing more to say, while a terminator is a token
/// the *caller* put in the alphabet because it closes the shape the caller
/// asked for. `scalar` (GitHub #255) puts `}` there, so a number that is
/// complete closes its own object instead of filling a field, and the
/// length becomes a maximum.
///
/// **A short run is then not automatically a fault**, which is the one
/// thing a reader must get right. Three outcomes, distinguished by the last
/// token and not by the length: ended on the terminator (complete), spent
/// its schedule without one (at the cap, complete), or stopped without one
/// and short (the engine cut it off, an error).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Schedule {
    steps: Vec<PermittedSet>,
    terminator: Option<TokenId>,
    no_value: Option<NoValue>,
}

/// The **"no value"** a constrained decode's first step offers beside its
/// own tokens (GitHub #1001): the undetermined option of a `number`, a
/// `scalar`, a `point` or a `box` ([`Schedule::offering_no_value`]).
///
/// Its share of the first step's set and itself is **measured** whether or
/// not the run may draw it, and comes back beside the first draw
/// ([`Draw::measured`]): that share is the answer's undetermined one. A
/// `drawable` "no value" is also in the first step's set and ends the run
/// when drawn; one that is not stays out of every set, so the value is drawn
/// from the step's own tokens all the same.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NoValue {
    /// The token that spells it: one vocabulary entry.
    pub token: TokenId,
    /// Whether the run may draw it, and so end on it.
    pub drawable: bool,
}

impl Schedule {
    /// Build a constrained decode from its steps, or refuse it.
    ///
    /// A step is refused rather than truncated or widened, for the reason
    /// the leaf refuses one: a constraint silently dropped is a wrong answer
    /// that looks like a right one — a digit read off an unconstrained
    /// position is still a digit.
    ///
    /// A **step of one** is legal and load-bearing: that is how a literal is
    /// forced mid-generation (spec 06's `,"y":`), and its probability is 1
    /// by construction, so it contributes nothing to the answer's
    /// uncertainty.
    pub fn new(steps: Vec<Vec<TokenId>>) -> Result<Self, String> {
        if steps.is_empty() {
            return Err("a constrained decode must carry at least one step".to_owned());
        }
        for (index, step) in steps.iter().enumerate() {
            if step.is_empty() {
                return Err(format!("schedule step {index} permits no token at all"));
            }
            if step.len() > MAX_PERMITTED_TOKENS {
                return Err(format!(
                    "schedule step {index} permits {} tokens; {MAX_PERMITTED_TOKENS} is the leaf's cap, \
                     and a set past it is refused, never truncated",
                    step.len()
                ));
            }
        }
        Ok(Self {
            steps: steps.into_iter().map(PermittedSet::from).collect(),
            terminator: None,
            no_value: None,
        })
    }

    /// The same schedule, its first step offering `token` as **"no value"**
    /// (GitHub #1001): measured beside the first draw, and, when
    /// `drawable`, added to the first step's set as a token that ends the
    /// run.
    ///
    /// Refused where it could not be told apart or could not be offered: a
    /// token some step already permits would read as that step's own, and a
    /// drawable one past the first step's cap would be a set the leaf
    /// refuses.
    pub fn offering_no_value(mut self, token: TokenId, drawable: bool) -> Result<Self, String> {
        if self.steps.iter().any(|step| step.contains(&token)) {
            return Err(format!(
                "token {token} would read as \"no value\", but a step already permits it, so a draw of it could not be told apart"
            ));
        }
        if drawable {
            let mut first = self.steps[0].to_vec();
            first.push(token);
            if first.len() > MAX_PERMITTED_TOKENS {
                return Err(format!(
                    "the first step permits {} tokens with \"no value\"; {MAX_PERMITTED_TOKENS} is the leaf's cap, \
                     and a set past it is refused, never truncated",
                    first.len()
                ));
            }
            self.steps[0] = first.into();
        }
        self.no_value = Some(NoValue { token, drawable });
        Ok(self)
    }

    /// The "no value" the first step offers, if it offers one.
    pub fn no_value(&self) -> Option<NoValue> {
        self.no_value
    }

    /// The same schedule, ending early when `terminator` is drawn.
    ///
    /// The token must be permitted by some step, or it could never be drawn
    /// and the schedule would silently be the one without it — a terminator
    /// that cannot fire is a caller who believes their run can stop early
    /// and is wrong about it.
    pub fn ending_on(mut self, terminator: TokenId) -> Result<Self, String> {
        if !self.steps.iter().any(|step| step.contains(&terminator)) {
            return Err(format!(
                "token {terminator} would end this run, but no step permits it, so it can never be drawn"
            ));
        }
        self.terminator = Some(terminator);
        Ok(self)
    }

    /// The token that ends this run early, if it has one.
    pub fn terminator(&self) -> Option<TokenId> {
        self.terminator
    }

    /// Whether `token` ends this run: its terminator, or a "no value" it may
    /// draw (GitHub #1001).
    pub fn ends_on(&self, token: TokenId) -> bool {
        self.terminator == Some(token) || self.no_value.is_some_and(|no_value| no_value.drawable && no_value.token == token)
    }

    /// How many tokens this constrained decode may emit — its generation
    /// budget, and the exact count only when it has no terminator.
    pub fn len(&self) -> usize {
        self.steps.len()
    }

    /// Never true: [`Schedule::new`] refuses an empty schedule. Present
    /// because `len` without it is a clippy lint and a reader's question.
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// The set step `index` draws from, or `None` past the end, where a
    /// schedule that has no [`Schedule::terminator`] stops.
    pub fn step(&self, index: usize) -> Option<PermittedSet> {
        self.steps.get(index).cloned()
    }

    /// The steps, in order.
    pub fn steps(&self) -> &[PermittedSet] {
        &self.steps
    }
}

/// One token a constrained decode drew, and how much of its own permitted set stood
/// behind it.
///
/// The probability is the **restricted softmax** over that step's set alone,
/// temperature-free on purpose: it is the model's own confidence in the
/// digit, not the chance the sampler happened to draw it. That distinction
/// is what makes the trace readable — a units digit at 0.15 says the reading
/// is good to the tens place, whatever temperature the caller asked for
/// (`docs/findings/2026-09-19-constrained-digit-readout-points.md`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Draw {
    /// The token emitted, always a member of its step's permitted set.
    pub token: TokenId,
    /// Its probability within that set, in `(0, 1]`. Exactly 1 for a step
    /// of one.
    pub probability: f32,
    /// The share the step's **"no value"** held (GitHub #1001,
    /// [`Schedule::offering_no_value`]): over the step's set and "no value"
    /// itself, read at the draw's permitted temperature. Measured on the
    /// first step of a run that offers it, `None` on every other draw.
    pub measured: Option<f32>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_schedule_refuses_what_the_leaf_would_refuse() {
        assert!(Schedule::new(Vec::new()).is_err(), "an empty schedule");
        assert!(
            Schedule::new(vec![vec![1, 2], Vec::new()]).is_err(),
            "a step that permits nothing"
        );
        let too_wide: Vec<TokenId> = (0..=MAX_PERMITTED_TOKENS as TokenId).collect();
        let refusal = Schedule::new(vec![too_wide]).expect_err("a step past the cap");
        assert!(
            refusal.contains("refused, never truncated"),
            "and says so rather than quietly cutting it: {refusal}"
        );
    }

    /// The cap is written down three times — here, in `step.rs`'s FFI
    /// block, and in `ignis_step.h` — and a restatement nobody checks is a
    /// restatement that drifts. This ties the two Rust copies together; the
    /// C copy is tied to `step.rs`'s by the size-prefixed struct the leaf
    /// validates (ADR 0016).
    ///
    /// Drift here does not fail loudly: the wide side would build a set the
    /// narrow side refuses, and the refusal would name a cap the caller
    /// cannot see.
    #[cfg(feature = "cuda")]
    #[test]
    fn the_cap_is_the_leafs_cap() {
        assert_eq!(MAX_PERMITTED_TOKENS, crate::step::ffi::MAX_PERMITTED_TOKENS);
    }

    /// GitHub #586: the second form's layout is the leaf's, bit `v % 64` of
    /// word `v / 64`, at the edges a word index gets wrong.
    #[test]
    fn a_mask_permits_exactly_its_ids_in_the_leafs_layout() {
        let mask = PermittedMask::from_ids(130, &[0, 63, 64, 129]).expect("four ids inside 130 columns");
        assert_eq!(mask.words(), &[1 | 1 << 63, 1, 1 << 1]);
        assert_eq!(mask.ids().collect::<Vec<_>>(), vec![0, 63, 64, 129]);
        assert_eq!(mask.count(), 4);
        assert!(mask.permits(64) && !mask.permits(65));
        assert!(!mask.permits(130) && !mask.permits(TokenId::MAX), "nothing past the vocabulary");
        assert_eq!(
            format!("{mask:?}"),
            "PermittedMask { vocab: 130, permitted: 4 }",
            "a log line says its size, not its words"
        );
        let full = PermittedMask::from_words(128, vec![u64::MAX; 2]).expect("every column");
        assert_eq!(full.count(), 128);
    }

    /// GitHub #586: what the leaf would refuse is refused before it gets there.
    #[test]
    fn a_mask_refuses_what_the_leaf_would_refuse() {
        let short = PermittedMask::from_words(130, vec![1, 0]).expect_err("130 columns take 3 words");
        assert!(short.contains("takes 3"), "{short}");
        let past = PermittedMask::from_words(130, vec![0, 0, 1 << 2]).expect_err("bit 130 is past the row");
        assert!(past.contains("past the vocabulary"), "{past}");
        let none = PermittedMask::from_words(130, vec![0; 3]).expect_err("an empty mask");
        assert!(none.contains("permits no token"), "{none}");
        assert!(PermittedMask::from_ids(130, &[]).is_err(), "no ids is an empty mask");
        let outside = PermittedMask::from_ids(130, &[130]).expect_err("an id past the vocabulary");
        assert!(outside.contains("outside the vocabulary"), "{outside}");
    }

    /// GitHub #1001: "no value" is offered at the first step alone. Drawable,
    /// it joins that step's set and ends the run; not drawable, every set is
    /// the one before, and it ends nothing.
    #[test]
    fn no_value_joins_the_first_step_only_when_it_may_be_drawn() {
        let steps = vec![vec![1, 2], vec![3, 4]];
        let hidden = Schedule::new(steps.clone()).expect("two steps").offering_no_value(9, false).expect("9 is no step's");
        assert_eq!(hidden.steps(), Schedule::new(steps.clone()).expect("two steps").steps(), "every set as it was");
        assert_eq!(hidden.no_value(), Some(NoValue { token: 9, drawable: false }));
        assert!(!hidden.ends_on(9), "a run that may not draw it never ends on it");

        let answer = Schedule::new(steps).expect("two steps").offering_no_value(9, true).expect("9 is no step's");
        assert_eq!(answer.step(0).as_deref(), Some(&[1, 2, 9][..]), "the first step offers it beside its own");
        assert_eq!(answer.step(1).as_deref(), Some(&[3, 4][..]), "and no other step does");
        assert!(answer.ends_on(9) && !answer.ends_on(1));
        assert_eq!(answer.len(), 2, "it is no step of its own");
    }

    #[test]
    fn no_value_a_step_already_permits_or_past_the_cap_is_refused() {
        let error = Schedule::new(vec![vec![1, 2], vec![3]]).expect("two steps").offering_no_value(3, false).expect_err("3 is step 1's");
        assert!(error.contains("could not be told apart"), "{error}");
        let full: Vec<TokenId> = (0..MAX_PERMITTED_TOKENS as TokenId).collect();
        let error = Schedule::new(vec![full.clone()]).expect("a full step").offering_no_value(99, true).expect_err("one past the cap");
        assert!(error.contains("refused, never truncated"), "{error}");
        assert!(Schedule::new(vec![full]).expect("a full step").offering_no_value(99, false).is_ok(), "measured, it takes no room");
    }

    #[test]
    fn a_schedule_hands_out_its_steps_and_then_stops() {
        let schedule = Schedule::new(vec![vec![1, 2], vec![3]]).expect("two steps");
        assert_eq!(schedule.len(), 2);
        assert_eq!(schedule.step(0).as_deref(), Some(&[1, 2][..]));
        assert_eq!(schedule.step(1).as_deref(), Some(&[3][..]));
        assert_eq!(schedule.step(2), None, "the last round draws nothing wanted");
    }
}
