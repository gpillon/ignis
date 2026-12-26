//! Where a **question**'s prompt is cut (GitHub #1032): the same way whatever
//! the host keeps of it.
//!
//! A question of `/v1/decide` ([`RequestInput::is_question`]) is read at its
//! prompt's end, so its answer is that prompt's arithmetic. The leaf runs a
//! chunk under the **prompt route's width** (`ignis::gdn_prefill::kMinTokens`)
//! on other kernels than a wider one, which sum in another order, and the
//! route itself sums in spans counted from the chunk's first row: a prompt cut
//! under that width, or off the grid of those spans, reads in other bits than
//! the same prompt whole. What cut it there was what happened to be kept: a
//! prefix published near its end, one claimed, a checkpoint at its opener.
//!
//! So a cut of a question's prompt is one of two kinds:
//!
//! - one **always made**, whatever is kept: the prompt's end, and what a chunk
//!   that carries one media item at most imposes ([`QuestionCuts::of`]);
//! - one that moves no bit, on the grid with the route's width on both sides:
//!   the only place a chunk ends otherwise, and the only one where the
//!   question's state is kept or a kept one resumed from.
//!
//! The second kind moves no bit on Qwen4-35B-A3B. The 27B's attention and
//! Flash-Next's still read a key by the chunk that computed it, or split a
//! row's keys by the chunk's width, so a cut moves some of theirs, on the 27B
//! past 480 tokens of prompt
//! (`docs/findings/2026-12-26-a-decision-asked-again-answers-in-the-same-bits.md`).
//!
//! A prompt with no room for the second kind, one under two widths, is read
//! whole. No other request is held to this: what a chat keeps at its generation
//! opener is worth more to its next turn than the last bits of a sampled text.

use crate::types::RequestInput;

/// Where one question's prompt may be cut. `None` from [`QuestionCuts::of`]
/// for any other request, and on a backend that reads every width alike.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuestionCuts {
    /// The route's width in whole KV pages, and the grid of every cut that is
    /// not always made: a kept prefix covers whole pages, and two of them are
    /// never nearer than the width.
    grid: u32,
    /// The fewest rows of a chunk on the prompt route.
    width: u32,
    /// The cuts always made, ascending; the last is the prompt's end.
    always: Vec<u32>,
}

impl QuestionCuts {
    /// The cuts of `input` on KV pages of `page_tokens` under a prompt route
    /// of `route_tokens` rows and more.
    ///
    /// A chunk carries one media item at most, so a prompt of several is
    /// always cut between two of them: on the grid where a point of it falls
    /// there, else at the second's first placeholder, off the grid. After
    /// that one the spans count from a row no page begins at, so the next
    /// chunk always ends on the grid again, the route's width on, where the
    /// width is left before the cut after it.
    pub fn of(input: &RequestInput, page_tokens: u32, route_tokens: u32) -> Option<Self> {
        if !input.is_question() || route_tokens <= 1 || page_tokens == 0 {
            return None;
        }
        let grid = route_tokens.next_multiple_of(page_tokens);
        let end = input.tokens.len() as u32;
        let mut between = Vec::new();
        if let Some(multimodal) = &input.multimodal {
            let spans = multimodal.media.iter().map(|item| item.token_span);
            for (before, item) in spans.clone().zip(spans.skip(1)) {
                let (free, begin) = ((before.begin + before.count) as u32, item.begin as u32);
                let on_grid = begin / grid * grid;
                let last = between.last().copied().unwrap_or(0);
                between.push(if on_grid >= free && on_grid > last { on_grid } else { begin });
            }
        }
        let mut always = Vec::with_capacity(2 * between.len() + 1);
        for (n, &cut) in between.iter().enumerate() {
            always.push(cut);
            let next = between.get(n + 1).copied().unwrap_or(end);
            let on_grid = (cut + route_tokens).next_multiple_of(grid);
            if cut % grid != 0 && on_grid + route_tokens <= next {
                always.push(on_grid);
            }
        }
        always.push(end);
        Some(Self { grid, width: route_tokens, always })
    }

    /// The first cut always made past `at`: the prompt's end from there on.
    fn next(&self, at: u32) -> u32 {
        self.always.iter().copied().find(|&cut| cut > at).unwrap_or(at)
    }

    /// Whether the prompt's state may be kept at `at`, or a kept one resumed
    /// from there, without moving a bit of what is read past it: on the grid,
    /// the route's width before the next cut always made, and past the last
    /// one only where that was on the grid.
    pub fn keeps_at(&self, at: u32) -> bool {
        let last = self.always.iter().copied().rev().find(|&cut| cut <= at).unwrap_or(0);
        at > 0 && at % self.grid == 0 && last % self.grid == 0 && self.next(at) >= at + self.width
    }

    /// The last position at or before `at` where `input`'s state may be kept
    /// ([`QuestionCuts::keeps_at`]), outside every media item; 0 for none.
    pub fn floor(&self, input: &RequestInput, at: u32) -> u32 {
        let mut at = input.prefix_floor(at, self.grid);
        while at > 0 && !self.keeps_at(at) {
            at = input.prefix_floor(at - 1, self.grid);
        }
        at
    }

    /// Whether `input` may resume from state kept at `at`: where it could be
    /// kept, or at its generation opener with the route's width after it. The
    /// opener is off the grid, and only a reasoned question's read has that
    /// much after its own: a reasoning, which is sampled, so no two are the
    /// same prompt.
    pub fn resumes_at(&self, input: &RequestInput, at: u32) -> bool {
        self.keeps_at(at) || (input.opener_tokens == Some(at) && self.next(at) >= at + self.width)
    }

    /// Where the chunk from `start` of at most `width` tokens ends: at the
    /// next cut always made where it reaches it, else on the grid with the
    /// route's width left before that cut. A chunk too narrow for both, which
    /// no served width is ([`crate::SchedulerConfig::serving_chunk_tokens`]
    /// is twice the route's or more), ends where its width does.
    pub fn chunk_end(&self, start: u32, width: u32) -> u32 {
        let next = self.next(start);
        if next - start <= width {
            return next;
        }
        let end = (start + width).min(next.saturating_sub(self.width)) / self.grid * self.grid;
        if end > start { end } else { start + width }
    }
}
