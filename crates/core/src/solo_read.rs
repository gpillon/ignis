//! GitHub #946 (spec #954, decisions D and F): the widths of a **solo
//! read**'s spans, a prompt's prefill while no lane is decode-ready (GitHub
//! #489, ADR 0018), on a load whose spans wider than the prefill chunk are
//! proven to give the served cut's bits only after a first span at the chunk
//! and from a grid (Qwen4-35B-A3B,
//! [`crate::compute::QWEN4_PROVEN_SOLO_WIDTHS`]).
//!
//! [`SoloRead`] cuts such a read: its first span from the prompt's first
//! token at the prefill chunk, or (#946, the owner's option (b)) on a KV
//! format where wider first spans are proven too ([`SoloRead::first`],
//! [`crate::compute::QWEN4_PROVEN_FIRST_SOLO_WIDTHS_HQ_E8_2B`], hq-e8-2b) at
//! one of those; a span wider than the chunk otherwise only from a positive
//! multiple of [`SoloRead::grid`]; a narrow span that starts off the grid
//! ending on it where the read goes on past it, so the next may be wide.
//! Under `auto` ([`SoloAdapt`]) each span takes the widest proven width, up
//! to the solo width the load planned its scratch and its loan for, whose
//! time the read's own timed spans ([`SpanTimes`]) or the load's
//! ([`WidthTimes`], every read's, kept across reads) put within the wait
//! bound: a request that arrives during the read waits for the span in
//! flight, so no span is planned longer than the bound, the first request to
//! arrive's wait included.
//!
//! GitHub #969, the one span taken untimed ([`SoloRead::untimed`]): on a KV
//! format with widths proven from the first token a load's first read starts at
//! the widest of them, as a fixed solo width reads it, since who tries a model
//! starts it once and times it once. It stays so until a span that wide is
//! timed (a warm-up, a chat or an 8,192-token prompt cannot fill it, and leaves
//! it to the read that can, from its first grid point where it reuses a
//! prefix), or until a lone call wider than the chunk took longer than the
//! bound: so a load's reads pass it untimed once at most, and its calls shared
//! by several prompts, whose time is no lone span's, once at most. From that span on the read
//! follows its times: the same width where it came within the bound; where it
//! did not, the chunk, whose line with it gives the next width. The call that
//! came in over the bound may only have been cold, the load's first wide one:
//! it does not count among the first spans a later read is refused for, so the
//! width comes back as soon as the spans timed after it put it within the
//! bound, and on a card it is too slow for they never do. On BF16 KV, where no
//! first span is wide, the first span is the chunk and the read climbs.
//!
//! The prediction ([`SoloAdapt::admits`]): a span's time is the wall time of
//! its prefill call, the copies of the experts it misses included. A span
//! takes no less time for being wider or deeper in the prompt, and a span's
//! time a token is no less for being narrower (its copies and launches
//! counted over fewer tokens): so a timed span of `L` tokens that took `t`,
//! at a context no shallower than the one asked about, bounds a span of `w`
//! tokens there by `t` times `max(1, w / L)`. The read's latest span bounds
//! its next one so (its context grows by one span only), and every lone call
//! the load timed, of any width (a span cut at a publish point included),
//! that started no earlier in its prompt than the span asked about bounds it
//! too: a later read's first span takes the width the
//! earlier reads' spans put within the bound, and a read after a reused
//! prefix, or on a KV format whose first span is the chunk, its widest width
//! from its first span on the grid. The guard: a width is refused when the
//! read's latest span, no wider, took longer than the bound, or when a
//! prompt's first span no wider did, of any width where it was plain (a call
//! that carried an image is evidence only at a width of the ladder: the chunk
//! or [`SoloAdapt::widths`]), the shallowest context there is (one
//! wide first span that came in over the bound is not tried again from the
//! warm spans of its width). Where the read has timed two widths of its
//! ladder, the line through its latest span and the latest of the other
//! width (the time a token adds, copies once a span) predicts the others, up
//! to one width past the widest timed: a width the read has not timed is
//! never predicted further than that from what it has, since a line through a
//! cold first chunk understates the time a token adds. On a copy-bound plan
//! (the 16 GB plan: most of a span's time the experts it copies, the same
//! for a span of 4,096 tokens or 16,384) the time-a-token bound overstates a
//! wide span's time from a narrow one's, which is what makes it safe and
//! what slows a climb from the chunk, the load's first read's on BF16 KV:
//! 2,048, 4,096, 12,288, then 16,384 at the RTX 5090's speed on the trellis
//! file. It cannot tell copies
//! from work, and where a span's copies take near half the bound (the NVFP4
//! file there) it admits nothing past 4,096, or past the chunk. Two spans of
//! one read, one right after the other, the second at most half as wide, do
//! ([`WidthTimes::copies_once`]): the copies are in both, so the difference
//! is the time a token adds, and a wider span takes the first one's time plus
//! that for the tokens past it, at any width. The second span comes after the
//! first, so a cold first chunk is never the one subtracted. A read leaves
//! such a pair where its tail is that wide; a read that does not climb, on a
//! load with none yet, times one: the chunk after a wider span, half the
//! chunk after the chunk, once a load, at the cost of one span's copies.
//! That narrow span is for the reads that start narrow, BF16 KV's, where the
//! NVFP4 file's chunk takes half the 2 s bound (0.98 s): after a wide start
//! its pair is the 16,384-token span's, which predicts no width below it.
//! Every span is timed, so the width follows the read: it narrows as the
//! context grows and the indexer and the attention cost more a token. No
//! width is admitted on less: #935's ratio of the chunk, once admitted before
//! the read had timed a span wider than the chunk, let a compute-bound card's
//! span run past the bound (GitHub #954's review).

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
    /// GitHub #946, the owner's option (b): the widths, ascending, above the
    /// prefill chunk and at most the solo width, a read's first span from the
    /// prompt's first token may take and keep the served cut's bits:
    /// [`crate::compute::QWEN4_PROVEN_FIRST_SOLO_WIDTHS_HQ_E8_2B`] on
    /// hq-e8-2b; none on BF16 KV, whose first span is the chunk.
    pub first: Vec<u32>,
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
/// the span in flight, whose own time is known only when it ends. GitHub
/// #946: with where in its prompt each started, and apart the latest of each
/// width that started at the prompt's first token: what bounds a read's span
/// from the load's ([`SoloAdapt::admits`]), kept across reads.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WidthTimes {
    latest: Vec<(TimedSpan, u32)>,
    first: Vec<FirstSpan>,
    /// GitHub #969: the widest lone call timed, and the longest a call wider
    /// than the prefill chunk took, of one job and shared by several
    /// ([`WidthTimes::record_call`]): what ends the load's untimed wide span
    /// ([`SoloRead::untimed`]).
    widest: u32,
    longest_lone: Duration,
    longest_shared: Duration,
    /// GitHub #946: the plain call recorded last and where it started, and
    /// the latest [`Halved`] of each wide width.
    last: Option<(TimedSpan, u32)>,
    halved: Vec<Halved>,
}

/// The latest call of a width that started at its prompt's first token.
#[derive(Debug, Clone, Copy, PartialEq)]
struct FirstSpan {
    span: TimedSpan,
    /// It encoded no image and restored nothing.
    plain: bool,
    /// GitHub #969: the load's first call wider than the prefill chunk, which
    /// a cold card makes slower than the same span later.
    cold: bool,
}

/// GitHub #946: two spans of one read, one right after the other, the second
/// at most half as wide as the first and at least half the prefill chunk:
/// what tells a span's copies from its tokens' work.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Halved {
    wide: TimedSpan,
    /// Where the second span ended.
    end: u32,
    /// The time a token adds, in seconds: the slope between the two.
    per_token: f64,
}

impl WidthTimes {
    /// A lone call of `tokens` from position `start` took `took`, the
    /// prefill chunk `chunk`; `plain` where it encoded no image and restored
    /// nothing, its time the span's alone.
    pub fn record(&mut self, chunk: u32, tokens: u32, start: u32, took: Duration, plain: bool) {
        if tokens == 0 {
            return;
        }
        let span = TimedSpan { tokens, took };
        let cold = tokens > chunk && self.widest <= chunk;
        match self.latest.iter_mut().find(|(each, _)| each.tokens == tokens) {
            Some(each) => *each = (span, start),
            None => self.latest.push((span, start)),
        }
        if start == 0 {
            let first = FirstSpan { span, plain, cold };
            match self.first.iter_mut().find(|each| each.span.tokens == tokens) {
                Some(each) => *each = first,
                None => self.first.push(first),
            }
        }
        self.widest = self.widest.max(tokens);
        if let Some((wide, at)) = self.last
            && plain
            && start == at + wide.tokens
            && tokens >= chunk / 2
            && tokens <= wide.tokens / 2
        {
            let per_token = (wide.took.as_secs_f64() - took.as_secs_f64()) / f64::from(wide.tokens - tokens);
            let pair = Halved { wide, end: start + tokens, per_token: per_token.max(0.0) };
            match self.halved.iter_mut().find(|each| each.wide.tokens == wide.tokens) {
                Some(each) => *each = pair,
                None => self.halved.push(pair),
            }
        }
        self.last = plain.then_some((span, start));
    }

    /// GitHub #969: a call of one job, or `shared` by several, the widest of
    /// `tokens` tokens, took `took` without what it encoded and restored:
    /// where it is wider than the prefill chunk `chunk` it may have passed the
    /// bound.
    pub fn record_call(&mut self, chunk: u32, tokens: u32, shared: bool, took: Duration) {
        if tokens > chunk {
            let longest = if shared { &mut self.longest_shared } else { &mut self.longest_lone };
            *longest = (*longest).max(took);
        }
    }

    /// GitHub #946: the time a span of `tokens` from `position` is predicted
    /// to take with its copies counted once: from a [`Halved`] pair that
    /// ended no more than the chunk `chunk` before `position`, its wide
    /// span's time plus the time a token adds over the tokens past it; the
    /// least over the pairs, `None` without one. A span of half the chunk
    /// already touches near every expert, so both of a pair copy the same
    /// and their difference is their tokens' work. What can differ raises
    /// the prediction: the second span, right after the first, finds the
    /// experts no colder, and a narrower span copies no more. What lowers it
    /// is the context: the second span starts one span deeper, and a wider
    /// span's own rows attend to more (about 2% on a 36-SM card's projected
    /// speed), which the refusal after a span over the bound holds.
    pub fn copies_once(&self, chunk: u32, position: u32, tokens: u32) -> Option<Duration> {
        self.halved
            .iter()
            .filter(|pair| position <= pair.end + chunk && pair.wide.tokens < tokens)
            .map(|pair| pair.wide.took.as_secs_f64() + pair.per_token * f64::from(tokens - pair.wide.tokens))
            .reduce(f64::min)
            .map(Duration::from_secs_f64)
    }

    /// GitHub #946: the width that times a [`Halved`] pair, for a read at
    /// `position` whose next span would be `width`, `remaining` tokens left:
    /// once a load, while it has no pair, where the span before it in the
    /// read was a full chunk or wider and the next would be no wider, so the
    /// read is not climbing. The chunk after a span of at least two, else
    /// half the chunk. It costs the read one span's copies.
    fn probe(&self, chunk: u32, position: u32, width: u32, remaining: u32) -> Option<u32> {
        let (wide, start) = self.last?;
        let stuck = start + wide.tokens == position && wide.tokens >= chunk && width <= wide.tokens && remaining > width;
        (self.halved.is_empty() && stuck).then(|| if wide.tokens >= 2 * chunk { chunk } else { chunk / 2 })
    }

    /// The latest time a lone call of `tokens` took, if one did.
    pub fn of(&self, tokens: u32) -> Option<Duration> {
        self.latest.iter().find(|(span, _)| span.tokens == tokens).map(|(span, _)| span.took)
    }

    /// The time a lone call of `tokens` is taken to take where none of its
    /// width was timed: on the line through the latest calls of the two
    /// timed widths nearest it (none below 0); `None` with fewer than two.
    pub fn line(&self, tokens: u32) -> Option<Duration> {
        let mut near: Vec<TimedSpan> = self.latest.iter().map(|&(span, _)| span).collect();
        near.sort_by_key(|span| span.tokens.abs_diff(tokens));
        let (a, b) = (near.first()?, near.get(1)?);
        let slope = (b.took.as_secs_f64() - a.took.as_secs_f64()) / (f64::from(b.tokens) - f64::from(a.tokens));
        Some(Duration::from_secs_f64((a.took.as_secs_f64() + slope * (f64::from(tokens) - f64::from(a.tokens))).max(0.0)))
    }
}

impl SoloRead {
    /// GitHub #969: whether the load's one untimed wide span is still to be
    /// taken: under `auto`, on a KV format with widths proven from the
    /// prompt's first token ([`SoloRead::first`]), until the load timed a lone
    /// call as wide as the widest of them or one wider than the prefill chunk
    /// took longer than the bound. Every width is then taken to fit it. For a
    /// call `shared` by several jobs, until a shared one took longer too; that
    /// one does not end it for a lone read, whose span it does not time: its
    /// jobs run one after the other, each copying experts of its own (on the
    /// NVFP4 file at the 16 GB plan two of 8,192 tokens take near 2 s, one of
    /// 16,384 about 1.2 s).
    fn untimed(&self, widths: &WidthTimes, shared: bool) -> bool {
        match (&self.adapt, self.first.last()) {
            (Some(adapt), Some(&widest)) => {
                widths.widest < widest && widths.longest_lone <= adapt.wait && (!shared || widths.longest_shared <= adapt.wait)
            }
            _ => false,
        }
    }

    /// The width of a solo read's next span (GitHub #946): at `position`,
    /// `remaining` tokens left, the prefill chunk `chunk`, the solo width
    /// `solo`, the read's spans timed so far `times`, the load's lone calls
    /// `widths`. The widths a span may take: at the prompt's first token
    /// [`SoloRead::first`], on the grid the proven ones; at a named width
    /// that width where it is among them, under `auto` the widest of them
    /// [`SoloAdapt::admits`], or the widest there is where the load has timed
    /// none that wide and the read goes on past the chunk (GitHub #969,
    /// [`SoloRead::untimed`]); else the prefill chunk, cut to end on the grid
    /// where the read goes on past it; once a load, where the read does not
    /// climb, the narrow span that tells copies from work. The one rule: the hint of a read's
    /// next span ([`SoloRead::next_width`]) is this, with the span in flight
    /// recorded.
    pub fn span_width(&self, chunk: u32, solo: u32, position: u32, remaining: u32, times: &SpanTimes, widths: &WidthTimes) -> u32 {
        let on_grid = position >= self.grid && position % self.grid == 0;
        let narrow = || self.narrow(chunk, position, remaining);
        match &self.adapt {
            None if (position == 0 && self.first.contains(&solo)) || on_grid => solo,
            None => narrow(),
            Some(adapt) => {
                let untimed = remaining > chunk && self.untimed(widths, false);
                let proven: &[u32] = if position == 0 { &self.first } else if on_grid { &adapt.widths } else { &[] };
                let width = proven
                    .iter()
                    .rev()
                    .copied()
                    .find(|&width| width <= solo && (untimed || adapt.admits(chunk, position, times, widths, width)))
                    .unwrap_or_else(narrow);
                let widest = proven.iter().rev().copied().find(|&each| each <= solo).unwrap_or(width);
                if width < widest { widths.probe(chunk, position, width, remaining).unwrap_or(width) } else { width }
            }
        }
    }

    /// GitHub #946: the width of a call several jobs share, each from its
    /// prompt's first token, `remaining` each job's tokens left: on a KV
    /// format with widths proven from the first token ([`SoloRead::first`]),
    /// each job a first span of its own read, its bits its read's alone
    /// (the backend runs a call's jobs one after the other, each on its own
    /// sequence), the widest of them at most `solo` whose spans in all are
    /// at most `solo` and, under `auto`, within the bound as a lone first
    /// span of their tokens from the load's times `widths`
    /// ([`SoloAdapt::admits`]), or untimed as a load's first read's span is
    /// (GitHub #969, [`SoloRead::untimed`]); else the prefill chunk `chunk`, as where
    /// every job ends within it.
    pub fn shared_first_width(&self, chunk: u32, solo: u32, remaining: &[u32], widths: &WidthTimes) -> u32 {
        if remaining.iter().all(|&left| left <= chunk) {
            return chunk;
        }
        let untimed = self.untimed(widths, true);
        self.first
            .iter()
            .rev()
            .copied()
            .find(|&width| {
                let tokens: u32 = remaining.iter().map(|&left| left.min(width)).sum();
                width <= solo
                    && tokens <= solo
                    && self.adapt.as_ref().is_none_or(|adapt| untimed || adapt.admits(chunk, 0, &SpanTimes::default(), widths, tokens))
            })
            .unwrap_or(chunk)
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
        &self, chunk: u32, solo: u32, position: u32, width: u32, remaining: u32, times: &SpanTimes, widths: &WidthTimes,
        took: Duration,
    ) -> u32 {
        let (mut times, mut widths) = (*times, widths.clone());
        times.record(width, took);
        widths.record(chunk, width, position, took, true);
        self.span_width(chunk, solo, position + width, remaining.saturating_sub(width), &times, &widths)
    }

    /// GitHub #951: the time a span of `width` tokens in flight is taken to
    /// take for [`SoloRead::next_width`]: the bound itself while the load's
    /// untimed wide span is to be taken (GitHub #969: it is taken as within the
    /// bound, so the span after it is as wide); else the latest lone call of its width's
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
            Some(adapt) if self.untimed(widths, false) => Some(adapt.wait),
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
    /// or [`SoloAdapt::widths`]), else the latest span's time a token, and for
    /// a narrower width all its time (GitHub #969: its copies may be most of
    /// it, so a span over the bound says nothing of a narrower one until the
    /// chunk is timed beside it). `None` before any span is timed.
    pub fn predicted(&self, chunk: u32, times: &SpanTimes, width: u32) -> Option<Duration> {
        let latest = times.latest?;
        let ladder = |tokens: u32| tokens == chunk || self.widths.contains(&tokens);
        let (tokens, took) = (f64::from(latest.tokens), latest.took.as_secs_f64());
        let per_token = match times.other {
            Some(other) if ladder(other.tokens) && ladder(latest.tokens) => {
                ((took - other.took.as_secs_f64()) / (tokens - f64::from(other.tokens))).max(0.0)
            }
            _ if width < latest.tokens => 0.0,
            _ => took / tokens,
        };
        Some(Duration::from_secs_f64((took + per_token * (f64::from(width) - tokens)).max(0.0)))
    }

    /// Whether a span of `width` tokens from `position` may run next (GitHub
    /// #946), from the read's spans timed so far `times` and the load's lone
    /// calls `widths`. Refused when the read's latest span, no wider, took
    /// longer than the bound, or, at the prompt's first token, a plain first
    /// span no wider did (one that encoded an image or restored a prefix
    /// only at a width of the ladder: the chunk `chunk` or
    /// [`SoloAdapt::widths`]), the load's first wide call excepted, which may
    /// only have been cold, and any narrower than the chunk, a warm-up's or a
    /// chat's (GitHub #969). Otherwise admitted when a span of any
    /// width the load timed from no earlier in its prompt, or the read's
    /// latest span, puts it within the bound at its time a token where
    /// `width` is wider, its own time where not; or its copies counted
    /// once do ([`WidthTimes::copies_once`]); or within it as
    /// [`SoloAdapt::predicted`], at most one width past the widest the read
    /// timed.
    pub fn admits(&self, chunk: u32, position: u32, times: &SpanTimes, widths: &WidthTimes, width: u32) -> bool {
        let within = |took: Duration| took <= self.wait;
        let ladder = |span: &TimedSpan| span.tokens == chunk || self.widths.contains(&span.tokens);
        let bounds = |span: &TimedSpan| within(span.took.mul_f64((f64::from(width) / f64::from(span.tokens)).max(1.0)));
        let over = |span: &TimedSpan| span.tokens <= width && !within(span.took);
        let first_over = widths.first.iter().any(|first| !first.cold && ((first.plain && first.span.tokens > chunk) || ladder(&first.span)) && over(&first.span));
        if times.latest.as_ref().is_some_and(over) || (position == 0 && first_over) {
            return false;
        }
        let load = widths.latest.iter().any(|(span, start)| *start >= position && bounds(span))
            || (position == 0 && widths.first.iter().any(|first| bounds(&first.span)))
            || widths.copies_once(chunk, position, width).is_some_and(within);
        let Some(latest) = times.latest else { return load };
        let next = self.widths.iter().copied().find(|&each| each > times.widest).unwrap_or(times.widest);
        let line = width <= next && self.predicted(chunk, times, width).is_some_and(within);
        load || (width >= latest.tokens && bounds(&latest)) || line
    }
}
