//! Where a **question**'s prompt is cut (GitHub #1032): the same way whatever
//! the host keeps of it.
//!
//! A question of `/v1/decide` ([`RequestInput::is_question`]) is read at its
//! prompt's end, so its answer is that prompt's arithmetic. The leaf runs a
//! chunk under a **width** (`ignis::gdn_prefill::kMinTokens`) on other GDN
//! kernels than a wider one, which sum in another order, and the wider ones'
//! sum in spans counted from the chunk's first row: a prompt cut under that
//! width, or off the grid of those spans, reads in other bits than the same
//! prompt whole. What cut it there was what happened to be kept: a prefix
//! published near its end, one claimed, a checkpoint at its opener.
//!
//! So a cut of a question's prompt is one of two kinds:
//!
//! - one **always made**, whatever is kept: the prompt's end, what a chunk
//!   that carries one media item at most imposes, and one inside the last
//!   picture, the width before its end ([`QuestionCuts::of`]);
//! - one that moves no bit, on the grid with the width on both sides: the only
//!   place a chunk ends otherwise. The question's state is kept, or a kept one
//!   resumed from, at one of these or at an always made one on the grid.
//!
//! The second kind moves no bit on Qwen4-35B-A3B. The 27B's attention and
//! Flash-Next's read a key by the chunk it falls in
//! ([`ModelFamily::prompt_keys_by_chunk`]), so a cut moves some of theirs, on
//! the 27B past 480 tokens of prompt
//! (`docs/findings/2026-12-26-a-decision-asked-again-answers-in-the-same-bits.md`).
//! **A question over a picture is held to no cuts there**, whatever its kind
//! and the picture's size: it is cut and kept as any other request's prompt,
//! since one cut inside the picture answered worse on the 27B, its last rows
//! reading the picture from the KV codec. A question over text is held to them
//! on every model.
//!
//! Where one over a picture is held to them, the text after the picture is
//! most often too short to keep a state in, so none of the second kind is made
//! in one or within the width of its end: the state is kept at the cut always
//! made there. The rows left of the picture are read from the encoder's
//! output, kept or made again, at the positions they have in the whole prompt.
//!
//! A prompt with no room for the second kind, one under two widths, is read
//! whole. A reasoned question's reasoning ([`DecodeParams::question_reasoning`])
//! is cut so too, since questions resume from what it leaves; it is sampled, so
//! it alone also resumes, and is captured, at its generation opener. No other
//! request is held to this: what a chat keeps at its opener is worth more to
//! its next turn than the last bits of a sampled text.
//!
//! [`DecodeParams::question_reasoning`]: crate::types::DecodeParams::question_reasoning
//! [`ModelFamily::prompt_keys_by_chunk`]: crate::compute::ModelFamily::prompt_keys_by_chunk

use crate::types::{BoundaryLifetime, RequestInput, ReuseBoundary};

/// Where one question's prompt may be cut. `None` from [`QuestionCuts::of`]
/// for one held to no cuts: any other request, a question over a picture where
/// the prompt attention reads a key by the chunk it falls in, and any on a
/// backend that reads every width alike.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuestionCuts {
    /// The width in whole KV pages, and the grid of every cut that is not
    /// always made: a kept prefix covers whole pages, and two of them are
    /// never nearer than the width.
    grid: u32,
    /// The fewest rows of a chunk on the kernels a whole prompt is read by.
    width: u32,
    /// The cuts always made, ascending; the last is the prompt's end.
    always: Vec<u32>,
    /// Each media item's first placeholder and the token after its last.
    media: Vec<(u32, u32)>,
    /// The generation opener, off the grid, where the prompt may resume from
    /// there all the same: a reasoning's, and a read's with the width after
    /// it, which only one that reasoned has.
    opener: Option<u32>,
}

impl QuestionCuts {
    /// The cuts of `input` on KV pages of `page_tokens`, the leaf reading a
    /// chunk of `min_tokens` rows and more as it reads a whole prompt, but for
    /// its attention's keys where `keys_by_chunk`.
    ///
    /// A chunk carries one media item at most, so a prompt of several is
    /// always cut between two of them: on the grid where a point of it falls
    /// there, else at the second's first placeholder, off the grid. After
    /// that one the spans count from a row no page begins at, so the next
    /// chunk always ends on the grid again, the width on, where the width is
    /// left before the cut after it. Where it is not and the narrowest chunk
    /// served cannot reach that cut, the next chunk always ends the width on.
    ///
    /// The last item is always cut too, at the last point of the grid with the
    /// width left in it: where its rows, and what is kept of the prompt for
    /// other questions, end. An item under the width is cut before it.
    pub fn of(input: &RequestInput, page_tokens: u32, min_tokens: u32, keys_by_chunk: bool) -> Option<Self> {
        let reasoning = input.params.question_reasoning;
        if !(input.is_question() || reasoning) || min_tokens <= 1 || page_tokens == 0 {
            return None;
        }
        if keys_by_chunk && input.multimodal.as_ref().is_some_and(|multimodal| !multimodal.media.is_empty()) {
            return None;
        }
        let width = min_tokens;
        let grid = width.next_multiple_of(page_tokens);
        let end = input.tokens.len() as u32;
        let spans = input.multimodal.iter().flat_map(|multimodal| &multimodal.media).map(|item| item.token_span);
        let media: Vec<(u32, u32)> = spans.map(|span| (span.begin as u32, (span.begin + span.count) as u32)).collect();
        let mut between = Vec::new();
        for (&(_, free), &(begin, _)) in media.iter().zip(media.iter().skip(1)) {
            let on_grid = begin / grid * grid;
            let last = between.last().copied().unwrap_or(0);
            between.push(if on_grid >= free && on_grid > last { on_grid } else { begin });
        }
        let mut always = Vec::with_capacity(2 * between.len() + 1);
        for (n, &cut) in between.iter().enumerate() {
            always.push(cut);
            let next = between.get(n + 1).copied().unwrap_or(end);
            let on_grid = (cut + width).next_multiple_of(grid);
            if cut % grid == 0 {
                continue;
            }
            if on_grid + width <= next {
                always.push(on_grid);
            } else if next - cut > 2 * width {
                always.push(cut + width);
            }
        }
        if let Some(&(_, item_end)) = media.last() {
            let at = item_end.saturating_sub(width) / grid * grid;
            let last = always.last().copied().unwrap_or(0);
            if at > last && last % grid == 0 {
                always.push(at);
            }
        }
        always.push(end);
        let mut cuts = Self { grid, width, always, media, opener: None };
        cuts.opener = input.opener_tokens.filter(|&at| reasoning || cuts.next(at) >= at + width);
        Some(cuts)
    }

    /// The first cut always made past `at`: the prompt's end from there on.
    fn next(&self, at: u32) -> u32 {
        self.always.iter().copied().find(|&cut| cut > at).unwrap_or(at)
    }

    /// Whether the prompt's state may be kept at `at`, or a kept one resumed
    /// from there, without moving a bit of what is read past it: on the grid,
    /// the width before the next cut always made, and past the last one only
    /// where that was on the grid; in a media item, or within the width of its
    /// end, at a cut always made alone.
    pub fn keeps_at(&self, at: u32) -> bool {
        let last = self.always.iter().copied().rev().find(|&cut| cut <= at).unwrap_or(0);
        let in_media = self.media.iter().any(|&(begin, end)| begin < at && at < end + self.width);
        at > 0
            && at % self.grid == 0
            && last % self.grid == 0
            && self.next(at) >= at + self.width
            && (!in_media || last == at)
    }

    /// The last position at or before `at` where the prompt's state may be
    /// kept ([`QuestionCuts::keeps_at`]); 0 for none.
    fn floor(&self, at: u32) -> u32 {
        let mut at = at / self.grid * self.grid;
        while at > 0 && !self.keeps_at(at) {
            at -= self.grid;
        }
        at
    }

    /// Whether the prompt may resume from state kept at `at`: where it could
    /// be kept, or at its generation opener where that is one it may resume
    /// from.
    pub fn resumes_at(&self, at: u32) -> bool {
        self.keeps_at(at) || self.opener == Some(at)
    }

    /// Where the chunk from `start` of at most `width` tokens ends: at the
    /// next cut always made where it reaches it, else on the grid with the
    /// width left before that cut. Every chunk the server takes is two widths
    /// or more ([`crate::SchedulerConfig::serving_chunk_tokens`]), which is
    /// enough for one of the two; a narrower one ends where its own does.
    pub fn chunk_end(&self, start: u32, width: u32) -> u32 {
        let next = self.next(start);
        if next - start <= width {
            return next;
        }
        let end = (start + width).min(next.saturating_sub(self.width)) / self.grid * self.grid;
        if end > start { end } else { start + width }
    }
}

/// Where one prompt's state is kept for others to resume from, a question's
/// by its [`QuestionCuts`] and any other's in whole KV pages outside every
/// media item: the one rule of the scheduler that keeps it and of a server
/// that asks what will be.
pub struct KeptPoints<'a> {
    pub input: &'a RequestInput,
    pub page_tokens: u32,
    pub cuts: Option<&'a QuestionCuts>,
}

impl KeptPoints<'_> {
    /// The last position at or before `at` where the state may be kept, 0 for
    /// none.
    ///
    /// A request that is no question is never kept past what it may publish at
    /// all (GitHub #260). A head point holds back an attention readout's tail,
    /// and a head published inside it would both be an entry no head point can
    /// claim and cut this request's own reading chunk below what the leaf can
    /// read. `publish_reach` is the whole prompt for every request that holds
    /// nothing back.
    pub fn floor(&self, at: u32) -> u32 {
        match self.cuts {
            Some(cuts) => cuts.floor(at),
            None => {
                let reach = u32::try_from(self.input.publish_reach()).unwrap_or(u32::MAX);
                self.input.prefix_floor(at.min(reach), self.page_tokens)
            }
        }
    }

    /// [`KeptPoints::floor`] for prompts not known yet, which share this one's
    /// first `at` tokens: the width short of `at`, so a question that adds one
    /// token to them resumes there as the longest does.
    fn floor_for_any(&self, at: u32) -> u32 {
        self.floor(at.saturating_sub(self.cuts.map_or(0, |cuts| cuts.width)))
    }

    /// Where `boundary` is kept, 0 for nowhere: a fan-out's as far as it says,
    /// since the prompts it is for were all known when it was placed, and one
    /// kept for later requests where any of them may resume.
    pub fn boundary(&self, boundary: &ReuseBoundary) -> u32 {
        match boundary.lifetime {
            BoundaryLifetime::FanOut(_) => self.floor(boundary.tokens),
            BoundaryLifetime::Retained => self.floor_for_any(boundary.tokens),
        }
    }

    /// Where the prompt's system block is kept as a retained prefix, or 0
    /// where none is ([`crate::request::Request::retained_prefix_point`] says
    /// when): what a later prompt with the same block claims of it.
    pub fn block(&self) -> u32 {
        self.input.system_block_tokens.map_or(0, |block| self.floor_for_any(block))
    }
}
