//! GitHub #946 (spec #954, decisions D and F): the widths of a **solo
//! read**'s spans, a prompt's prefill while no lane is decode-ready (GitHub
//! #489, ADR 0018), on a load whose spans wider than the prefill chunk are
//! proven to give the served cut's bits only after a first span at the chunk
//! and from a grid (Qwen4-35B-A3B,
//! [`crate::compute::QWEN4_PROVEN_SOLO_WIDTHS`]).
//!
//! [`SoloRead`] cuts such a read: its first span at the prefill chunk; a span
//! wider than the chunk only from a positive multiple of [`SoloRead::grid`];
//! a narrow span that starts off the grid ending on it where the read goes on
//! past it, so the next may be wide. Under `auto` ([`SoloAdapt`]) each span
//! after the first takes the widest proven width, up to the solo width the
//! load planned its scratch and its loan for, whose time predicted from the
//! read's own timed spans ([`SpanTimes`]) fits the wait bound: a request that
//! arrives during the read waits for the span in flight, so no span is
//! planned longer than the bound, the first request to arrive's wait
//! included.
//!
//! The prediction ([`SoloAdapt::admits`]): a span's time is the wall time of
//! its prefill call, the copies of the experts it misses included. A width at
//! least the latest span's is admitted when that span's time a token times
//! the width fits (the most it takes: the span's copies counted again for
//! every token). Where the read has timed two widths of its ladder, the line
//! through its latest span and the latest of the other width (the time a
//! token adds, copies once a span) predicts the others, up to one width past
//! the widest timed: a width the read has not timed is never predicted
//! further than that from what it has. Every span is timed, so the width
//! follows the read: it narrows as the context grows and the indexer and the
//! attention cost more a token. Before the read has timed a span wider than
//! the chunk, the widths #935's ratio held ([`SoloAdapt::fallback`]) are
//! admitted while the latest span's own time fits.

use std::time::Duration;

/// How a solo read's spans are cut (GitHub #946); `None` in
/// [`crate::SchedulerConfig::solo_read`] is every solo span at the solo
/// width, a read's first one included (the 27B, Flash-Next).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SoloRead {
    /// The grid a span wider than the prefill chunk starts on, at a positive
    /// multiple of it: [`crate::compute::QWEN4_PROVEN_SOLO_GRID`], the
    /// served chunk the proof's first span was read at.
    pub grid: u32,
    /// The width adapting to the read's speed (`auto`); `None`: every span
    /// that may be wide is the solo width (a width the operator named).
    pub adapt: Option<SoloAdapt>,
}

/// The adaptive solo width (GitHub #946): the widths a span may take and the
/// bound its time is held to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SoloAdapt {
    /// The widths a span may take above the prefill chunk, ascending, each
    /// proven and at most the solo width (`model.prefill_chunk_solo`'s, the
    /// one the load planned its scratch and loan for).
    pub widths: Vec<u32>,
    /// The longest a span is planned to take (`model.prefill_solo_wait_ms`):
    /// the most a request that arrives during the read waits for it.
    pub wait: Duration,
    /// The widest width admitted before the read has timed a span wider
    /// than the prefill chunk, while its latest span fits the bound: #935's
    /// ratio (`model.prefill_chunk_solo_wait`), a chunk's wait counted as
    /// its tokens'; the prefill chunk when it holds none of
    /// [`SoloAdapt::widths`].
    pub fallback: u32,
}

/// One timed prefill call of a read: its tokens and its wall time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimedSpan {
    pub tokens: u32,
    pub took: Duration,
}

/// What a read has timed of its own spans (GitHub #946): the latest span,
/// the latest of another width, and the widest timed. Each call that carries
/// the request's job alone is recorded; one shared with other requests'
/// jobs is not, its time being theirs too.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpanTimes {
    latest: Option<TimedSpan>,
    other: Option<TimedSpan>,
    widest: u32,
}

impl SpanTimes {
    /// `tokens` read in `took`.
    pub fn record(&mut self, tokens: u32, took: Duration) {
        if tokens == 0 {
            return;
        }
        if let Some(latest) = self.latest
            && latest.tokens != tokens
        {
            self.other = Some(latest);
        }
        self.latest = Some(TimedSpan { tokens, took });
        self.widest = self.widest.max(tokens);
    }

    /// The latest span timed, if any.
    pub fn latest(&self) -> Option<TimedSpan> {
        self.latest
    }

    /// The widest span timed, 0 for none.
    pub fn widest(&self) -> u32 {
        self.widest
    }
}

/// GitHub #951: the latest time a lone call of each width took, any read's:
/// what the hint of a read's next span ([`SoloRead::next_width`]) takes for
/// the span in flight, whose own time is known only when it ends.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WidthTimes {
    latest: Vec<TimedSpan>,
}

impl WidthTimes {
    /// A lone call of `tokens` took `took`.
    pub fn record(&mut self, tokens: u32, took: Duration) {
        match self.latest.iter_mut().find(|span| span.tokens == tokens) {
            Some(span) => span.took = took,
            None => self.latest.push(TimedSpan { tokens, took }),
        }
    }

    /// The latest time a lone call of `tokens` took, if one did.
    pub fn of(&self, tokens: u32) -> Option<Duration> {
        self.latest.iter().find(|span| span.tokens == tokens).map(|span| span.took)
    }

    /// The time a lone call of `tokens` is taken to take where none of its
    /// width was timed: on the line through the latest calls of the two
    /// timed widths nearest it (none below 0); `None` with fewer than two.
    pub fn line(&self, tokens: u32) -> Option<Duration> {
        let mut near: Vec<TimedSpan> = self.latest.clone();
        near.sort_by_key(|span| span.tokens.abs_diff(tokens));
        let (a, b) = (near.first()?, near.get(1)?);
        let slope = (b.took.as_secs_f64() - a.took.as_secs_f64()) / (f64::from(b.tokens) - f64::from(a.tokens));
        Some(Duration::from_secs_f64((a.took.as_secs_f64() + slope * (f64::from(tokens) - f64::from(a.tokens))).max(0.0)))
    }
}

impl SoloRead {
    /// The width of a solo read's next span (GitHub #946): at `position`,
    /// `remaining` tokens left, the prefill chunk `chunk`, the solo width
    /// `solo`, the read's spans timed so far `times`. The prefill chunk for
    /// a read that has timed no span, or at a position a wide span may not
    /// start at, cut to end on the grid where the read goes on past it;
    /// otherwise the solo width, or under `auto` the widest width
    /// [`SoloAdapt::admits`], else the chunk.
    pub fn span_width(&self, chunk: u32, solo: u32, position: u32, remaining: u32, times: &SpanTimes) -> u32 {
        let wide_here = position >= self.grid && position % self.grid == 0;
        match &self.adapt {
            _ if times.latest.is_none() || !wide_here => self.narrow(chunk, position, remaining),
            None => solo,
            Some(adapt) => adapt
                .widths
                .iter()
                .rev()
                .copied()
                .find(|&width| width <= solo && adapt.admits(chunk, times, width))
                .unwrap_or_else(|| self.narrow(chunk, position, remaining)),
        }
    }

    /// GitHub #951: the width of a read's span after the one in flight --
    /// `width` tokens from `position`, `remaining` tokens left from there --
    /// as [`SoloRead::span_width`] takes it once the span in flight is timed,
    /// its time taken as `took`: the same rule, the span in flight recorded
    /// at a time guessed before it ends. A hint (the program readies that
    /// span's work while the card runs this one), not a width: the next span
    /// is cut when it comes, from the time the span in flight really took.
    #[allow(clippy::too_many_arguments)]
    pub fn next_width(
        &self, chunk: u32, solo: u32, position: u32, width: u32, remaining: u32, times: &SpanTimes, took: Duration,
    ) -> u32 {
        let mut times = *times;
        times.record(width, took);
        self.span_width(chunk, solo, position + width, remaining.saturating_sub(width), &times)
    }

    /// GitHub #951: the time a span of `width` tokens in flight is taken to
    /// take for [`SoloRead::next_width`]: the latest lone call of its width's
    /// (`widths`, any read's: a read's spans of a width take about the same at
    /// the same context), else on the line through the two timed widths
    /// nearest it ([`WidthTimes::line`]: a read's first chunk, which moves its
    /// experts in cold, overstates the time a token of the wider spans after
    /// it), else [`SoloAdapt::predicted`] from the read's own spans; for a
    /// width the operator named, any time (its widths do not follow times).
    /// `None` when nothing predicts it.
    pub fn in_flight(&self, chunk: u32, width: u32, times: &SpanTimes, widths: &WidthTimes) -> Option<Duration> {
        match &self.adapt {
            None => Some(Duration::ZERO),
            Some(adapt) => widths.of(width).or_else(|| widths.line(width)).or_else(|| adapt.predicted(chunk, times, width)),
        }
    }

    /// The prefill chunk from `position`, cut to end on the farthest grid
    /// point it reaches past `position` when the read goes on past the
    /// chunk; the chunk itself when it ends on the grid or reaches none.
    fn narrow(&self, chunk: u32, position: u32, remaining: u32) -> u32 {
        let end = position.saturating_add(chunk);
        let on_grid = end / self.grid * self.grid;
        if remaining > chunk && on_grid > position && on_grid < end { on_grid - position } else { chunk }
    }
}

impl SoloAdapt {
    /// The time a span of `width` tokens is predicted to take from `times`:
    /// the latest span's, plus the time a token adds over the width between
    /// them -- read off the line through the latest span and the latest of
    /// another width where both are widths of the ladder (the prefill chunk
    /// or [`SoloAdapt::widths`]), else the latest span's time a token.
    /// `None` before any span is timed.
    pub fn predicted(&self, chunk: u32, times: &SpanTimes, width: u32) -> Option<Duration> {
        let latest = times.latest?;
        let ladder = |tokens: u32| tokens == chunk || self.widths.contains(&tokens);
        let (tokens, took) = (f64::from(latest.tokens), latest.took.as_secs_f64());
        let per_token = match times.other {
            Some(other) if ladder(other.tokens) && ladder(latest.tokens) => {
                ((took - other.took.as_secs_f64()) / (tokens - f64::from(other.tokens))).max(0.0)
            }
            _ => took / tokens,
        };
        Some(Duration::from_secs_f64((took + per_token * (f64::from(width) - tokens)).max(0.0)))
    }

    /// Whether a span of `width` tokens may run next (GitHub #946): at least
    /// the latest span's width and within the bound at its time a token; or
    /// within it as [`SoloAdapt::predicted`], at most one width past the
    /// widest timed; or, before a span wider than the chunk `chunk` is
    /// timed, within [`SoloAdapt::fallback`] while the latest span's time is
    /// within the bound.
    pub fn admits(&self, chunk: u32, times: &SpanTimes, width: u32) -> bool {
        let Some(latest) = times.latest else { return false };
        let within = |took: Duration| took <= self.wait;
        let at_most = width >= latest.tokens
            && within(latest.took.mul_f64(f64::from(width) / f64::from(latest.tokens)));
        let next = self.widths.iter().copied().find(|&each| each > times.widest).unwrap_or(times.widest);
        let line = width <= next && self.predicted(chunk, times, width).is_some_and(within);
        let fallback = times.widest <= chunk && width <= self.fallback && within(latest.took);
        at_most || line || fallback
    }
}
