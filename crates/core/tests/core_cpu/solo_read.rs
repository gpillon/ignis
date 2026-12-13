//! GitHub #946 (spec #954, decisions D and F): Qwen4-35B-A3B's solo read. A
//! read's first span is the prefill chunk on BF16 KV and a proven width on
//! hq-e8-2b, the widest on a load that has timed none (GitHub #969), a span
//! wider than the chunk starts on the 2,048-token grid its widths are proven
//! on, and under `auto` each span takes the widest proven width whose time,
//! predicted from the timed spans, fits the wait bound
//! (`ignis_core::solo_read`).
//!
//! The speeds are the measured ones of a Qwen4-35B-A3B read at the 16 GB
//! plan, as a span's time `a + n * (r0 + r1 * context)` for `n` tokens:
//! - **the RTX 5090** (trellis, 170 SMs): #926's finding, main, 65,536
//!   tokens in 2,048-token chunks in 5.695 s, 178 ms a chunk; #947's
//!   baseline (`.scratch/954/report-947.md`, 9dd6d52d, at 16,384), its
//!   65,536-token read 3,477 ms and its 254,000-token one 13,881 ms, 869
//!   and 896 ms a 16,384-token span: `a` 80 ms, `r0` 48 us, `r1` 0.0173 ns;
//! - **a 36-SM card** (the RTX 5060 Ti 16 GB, #926's finding's projection
//!   for the candidate): 65,536 tokens at 2,048 in 18.7 s, 584 ms a chunk,
//!   at 4,096 in 16.0 s, 1,000 ms a span; 254,000 tokens at 4,096 in 71.3 s,
//!   1,150 ms a span: `a` 168 ms, `r0` 190.7 us, `r1` 0.385 ns;
//! - **the RTX 5090 at the 16 GB plan, served** (#951 round 3's run 6, the
//!   integrated tip, its 65,536- and 254,000-token reads on the card: 2,048
//!   tokens 487-518 ms, 4,096 553-582, 12,288 681-815, 16,384 778-853 from
//!   26,000 to 250,000 tokens of context): copy-bound, most of a span's time
//!   the experts it copies, `a` 540 ms (the call's wall time), `r0` 20 us,
//!   `r1` 0.0208 ns.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use ignis_core::compute::{QWEN4_PROVEN_FIRST_SOLO_WIDTHS_HQ_E8_2B, QWEN4_PROVEN_SOLO_GRID, QWEN4_PROVEN_SOLO_WIDTHS};
use ignis_core::scheduler::{Compute, DecodeJob, DecodeOutcome, PrefillJob, PrefillOutcome};
use ignis_core::solo_read::{SoloAdapt, SoloRead, SpanTimes, WidthTimes};
use ignis_core::types::{ComputeError, DecodeParams, RequestClass, RequestInput, RequestState, SchedEvent};
use ignis_core::{Clock, ConcreteScheduler, MockCompute, Scheduler, SchedulerConfig};

/// The served prefill chunk, and the 16 GB plan's solo width.
const CHUNK: u32 = 2048;
const SOLO: u32 = 16_384;
/// Decision D: the wait bound's default, 1 s.
const WAIT: Duration = Duration::from_millis(1000);

/// A card's speed reading a Qwen4-35B-A3B prompt at the 16 GB plan: a
/// span's fixed time (the copies of the experts it misses, its launches)
/// and its time a token at a context of `context` tokens.
#[derive(Debug, Clone, Copy)]
struct Speed {
    fixed_us: f64,
    per_token_us: f64,
    per_token_per_context_us: f64,
    /// What a token of a span from the prompt's first token adds (none but
    /// where a test makes a first span slower than the later ones).
    first_per_token_us: f64,
}

/// The RTX 5090 held to the 16 GB plan, the trellis file.
const RTX_5090: Speed = Speed { fixed_us: 80_000.0, per_token_us: 48.0, per_token_per_context_us: 0.0173e-3, first_per_token_us: 0.0 };
/// A 36-SM 16 GB card, projected.
const SM_36: Speed = Speed { fixed_us: 168_000.0, per_token_us: 190.7, per_token_per_context_us: 0.385e-3, first_per_token_us: 0.0 };
/// The RTX 5090 at the 16 GB plan as served: copy-bound.
const COPY_BOUND: Speed = Speed { fixed_us: 540_000.0, per_token_us: 20.0, per_token_per_context_us: 0.0208e-3, first_per_token_us: 0.0 };
/// The owner's amended default bound, 2 s.
const WAIT_2S: Duration = Duration::from_millis(2000);

impl Speed {
    /// A span of `tokens` tokens from `start`, its rows at the span's middle context.
    fn span(&self, start: u32, tokens: u32) -> Duration {
        let middle = f64::from(start) + f64::from(tokens) / 2.0;
        let first = if start == 0 { self.first_per_token_us } else { 0.0 };
        // A call of a few tokens touches few experts: about 0.2 s of copies at
        // most, a short prompt's first token as served on the NVFP4 file.
        let fixed_us = if tokens < 256 { self.fixed_us.min(200_000.0) } else { self.fixed_us };
        let us = fixed_us + f64::from(tokens) * (self.per_token_us + self.per_token_per_context_us * middle + first);
        Duration::from_secs_f64(us / 1e6)
    }
}

/// `auto`'s rule at the 16 GB plan: the proven widths and the bound `wait`.
fn auto(wait: Duration) -> SoloRead {
    let widths: Vec<u32> = QWEN4_PROVEN_SOLO_WIDTHS.iter().copied().filter(|&w| w > CHUNK && w <= SOLO).collect();
    SoloRead { grid: QWEN4_PROVEN_SOLO_GRID, first: Vec::new(), adapt: Some(SoloAdapt { widths, wait }) }
}

/// `rule` on hq-e8-2b KV: a read's first span may take the widths proven
/// from the prompt's first token (the owner's option (b) of #946).
fn on_hq(rule: SoloRead) -> SoloRead {
    SoloRead { first: QWEN4_PROVEN_FIRST_SOLO_WIDTHS_HQ_E8_2B.iter().copied().filter(|&w| w > CHUNK && w <= SOLO).collect(), ..rule }
}

/// The spans `(start, tokens)` timed at `speed`.
fn timed(speed: Speed, spans: &[(u32, u32)]) -> SpanTimes {
    let mut times = SpanTimes::default();
    for &(start, tokens) in spans {
        times.record(tokens, speed.span(start, tokens));
    }
    times
}

#[test]
fn a_read_starts_at_the_chunk_and_a_wide_span_starts_on_the_grid() {
    let rule = auto(WAIT);
    let none = SpanTimes::default();
    let load = WidthTimes::default();
    // A read's first span: the chunk, whatever the bound would allow.
    assert_eq!(rule.span_width(CHUNK, SOLO, 0, 65_536, &none, &load), CHUNK);
    // After a reused prefix of 59,968 tokens: the chunk cut to the grid, so the next may be wide.
    assert_eq!(rule.span_width(CHUNK, SOLO, 59_968, 5_000, &none, &load), 61_440 - 59_968);
    // One that ends within the chunk is not cut.
    assert_eq!(rule.span_width(CHUNK, SOLO, 59_968, 2_000, &none, &load), CHUNK);
    // Timed, but off the grid (an image cut the span before): narrow, to the grid.
    let times = timed(RTX_5090, &[(0, CHUNK)]);
    assert_eq!(rule.span_width(CHUNK, SOLO, 3_000, 30_000, &times, &load), 4_096 - 3_000);
    // A 1,024-token chunk: no span is wide before the grid's first point.
    assert_eq!(rule.span_width(1024, SOLO, 1024, 30_000, &timed(RTX_5090, &[(0, 1024)]), &load), 1024);
    // A 4,096-token chunk ends on the grid uncut.
    assert_eq!(rule.span_width(4096, SOLO, 0, 30_000, &none, &load), 4096);
    // A width the operator named: the chunk first, then the named width from the grid on.
    let named = SoloRead { grid: QWEN4_PROVEN_SOLO_GRID, first: Vec::new(), adapt: None };
    assert_eq!(named.span_width(CHUNK, 8192, 0, 30_000, &none, &load), CHUNK);
    assert_eq!(named.span_width(CHUNK, 8192, CHUNK, 28_000, &times, &load), 8192);
    assert_eq!(named.span_width(CHUNK, 8192, 3_000, 27_000, &times, &load), 4_096 - 3_000);
}

#[test]
fn the_width_follows_the_measured_speed_the_context_and_the_bound() {
    let rule = auto(WAIT);
    let adapt = rule.adapt.clone().expect("auto");
    let load = WidthTimes::default();
    let width = |times: &SpanTimes, at: u32| rule.span_width(CHUNK, SOLO, at, 200_000, times, &load);

    // The RTX 5090: its first chunk in 178 ms. 8,192 at that time a token
    // (712 ms) fits the bound, 12,288 (1,068 ms) does not.
    let first = timed(RTX_5090, &[(0, CHUNK)]);
    assert_eq!(width(&first, CHUNK), 8192);
    // 8,192 timed: the line through both spans says 12,288 takes 671 ms,
    // and 16,384 at 8,192's time a token 948 ms: 16,384.
    let second = timed(RTX_5090, &[(0, CHUNK), (CHUNK, 8192)]);
    let line = adapt.predicted(CHUNK, &second, 12_288).unwrap();
    assert!(line > Duration::from_millis(650) && line < Duration::from_millis(690), "{line:?}");
    assert_eq!(width(&second, 10_240), SOLO);
    // At 16,384 from then on, to 250,000 tokens of context: 935 ms there.
    let late = timed(RTX_5090, &[(0, CHUNK), (CHUNK, 8192), (229_376, SOLO)]);
    assert!(late.latest().unwrap().took < WAIT, "{late:?}");
    assert_eq!(width(&late, 245_760), SOLO);
    // A tighter bound, 500 ms: 8,192 (474 ms) and never wider.
    let tight = auto(Duration::from_millis(500));
    assert_eq!(tight.span_width(CHUNK, SOLO, CHUNK, 200_000, &first, &load), 4096, "at the first chunk's time a token");
    assert_eq!(tight.span_width(CHUNK, SOLO, 10_240, 200_000, &second, &load), 8192);

    // A 36-SM card: its first chunk in 559 ms, 4,096 at that time a token
    // 1,118 ms: refused, past the 1 s bound (GitHub #954's review: #935's
    // ratio no longer admits it on the chunk's own time).
    let first = timed(SM_36, &[(0, CHUNK)]);
    assert_eq!(width(&first, CHUNK), CHUNK);
    // 4,096 timed (955 ms): 8,192 on the line 1,750 ms. 4,096 again.
    let second = timed(SM_36, &[(0, CHUNK), (CHUNK, 4096)]);
    assert_eq!(width(&second, 6144), 4096);
    // Past about 32,000 tokens of context a 4,096-token span outgrows the
    // bound: the width narrows to the chunk, 756 ms at 250,000 tokens.
    let late = timed(SM_36, &[(0, CHUNK), (CHUNK, 4096), (34_816, 4096)]);
    assert!(late.latest().unwrap().took > WAIT, "{late:?}");
    assert_eq!(width(&late, 38_912), CHUNK);
    let narrowed = timed(SM_36, &[(0, CHUNK), (34_816, 4096), (38_912, CHUNK)]);
    assert_eq!(width(&narrowed, 40_960), CHUNK, "the line through 4,096's span holds it at the chunk");
    assert!(SM_36.span(247_808, CHUNK) < WAIT);
    // A bound of 2 s: 8,192 (1,750 ms) one width past the widest timed, 12,288 not.
    assert_eq!(auto(Duration::from_secs(2)).span_width(CHUNK, SOLO, 6144, 200_000, &second, &load), 8192);
    // The default bound, 2 s (decision D as amended by the owner): the RTX 5090
    // takes 16,384 (1,424 ms at the first chunk's time a token) from its first
    // chunk, where 1 s holds it to 8,192; the 36-SM card still 4,096.
    let two = auto(Duration::from_secs(2));
    let first = timed(RTX_5090, &[(0, CHUNK)]);
    assert_eq!(two.span_width(CHUNK, SOLO, CHUNK, 200_000, &first, &load), SOLO);
    assert_eq!(two.span_width(CHUNK, SOLO, CHUNK, 200_000, &timed(SM_36, &[(0, CHUNK)]), &load), 4096);
}

/// GitHub #954's review of #946: a compute-bound plan, its time a token near
/// all of a span's (20 ms fixed, 280 us a token): its chunk takes 593 ms,
/// within the 1 s bound, and 4,096 tokens 1,167 ms, past it. No span is
/// planned past the bound, so the read stays at the chunk, half a chunk timed
/// once; at 2 s it takes 4,096, at the chunk's time a token (1,186 ms), a
/// chunk timed once after it, and every span within.
#[test]
fn a_compute_bound_read_takes_no_span_past_the_bound() {
    const COMPUTE_BOUND: Speed = Speed { fixed_us: 20_000.0, per_token_us: 280.0, per_token_per_context_us: 0.0, first_per_token_us: 0.0 };
    assert!(COMPUTE_BOUND.span(0, CHUNK) < WAIT && COMPUTE_BOUND.span(CHUNK, 4096) > WAIT);
    let (mut sched, compute) = served(COMPUTE_BOUND, Some(auto(WAIT)));
    let mut spans = vec![(CHUNK, false), (1024, false), (1024, false)];
    spans.extend([(CHUNK, false); 8]);
    assert_eq!(read_alone(&mut sched, 20_480), spans, "half a chunk timed once a load, then the chunk");
    assert!(compute.calls.lock().unwrap().iter().all(|&took| took <= WAIT), "{:?}", compute.calls.lock().unwrap());
    let (mut sched, compute) = served(COMPUTE_BOUND, Some(auto(WAIT_2S)));
    assert_eq!(read_alone(&mut sched, 20_480), [(CHUNK, false), (4096, true), (CHUNK, false), (4096, true), (4096, true), (4096, true)]);
    assert!(compute.calls.lock().unwrap().iter().all(|&took| took <= WAIT_2S), "{:?}", compute.calls.lock().unwrap());
}

/// A `Compute` whose prefill calls take a card's [`Speed`] on a hand-driven
/// clock, recording each call's time, and whose rounds take 10 ms.
struct SpanCompute {
    inner: MockCompute,
    speed: Speed,
    micros: Arc<AtomicU64>,
    calls: Mutex<Vec<Duration>>,
    /// GitHub #951: each call's lone job's tokens and the next span it named.
    hints: Mutex<Vec<(u32, u32)>>,
    /// What the load's first call adds, its experts moved in cold.
    cold: Duration,
}

impl Compute for SpanCompute {
    fn prefill_step(&self, jobs: &[PrefillJob]) -> Result<Vec<PrefillOutcome>, ComputeError> {
        // A shared call moves its experts in once, for all its jobs.
        let fixed = Speed { per_token_us: 0.0, per_token_per_context_us: 0.0, first_per_token_us: 0.0, ..self.speed };
        let shared: Duration = jobs.iter().skip(1).map(|job| fixed.span(job.start_position, job.tokens.len() as u32)).sum();
        let mut took: Duration = jobs.iter().map(|job| self.speed.span(job.start_position, job.tokens.len() as u32)).sum::<Duration>() - shared;
        if self.calls.lock().unwrap().is_empty() {
            took += self.cold;
        }
        self.micros.fetch_add(took.as_micros() as u64, Ordering::SeqCst);
        self.calls.lock().unwrap().push(took);
        self.inner.prefill_step(jobs)
    }
    fn prefill_step_next(&self, jobs: &[PrefillJob], next_spans: &[u32]) -> Result<Vec<PrefillOutcome>, ComputeError> {
        if let [job] = jobs {
            self.hints.lock().unwrap().push((job.tokens.len() as u32, next_spans.first().copied().unwrap_or(0)));
        }
        self.prefill_step(jobs)
    }
    fn decode_step(&self, jobs: &[DecodeJob]) -> Result<Vec<DecodeOutcome>, ComputeError> {
        self.micros.fetch_add(10_000, Ordering::SeqCst);
        self.inner.decode_step(jobs)
    }
}

/// A scheduler at the 16 GB plan's widths under `read`, over a card of `speed`.
fn served(speed: Speed, read: Option<SoloRead>) -> (ConcreteScheduler, Arc<SpanCompute>) {
    served_with(speed, read, 0.0)
}

/// [`served`] at an overtake share of `overtake_share`.
fn served_with(speed: Speed, read: Option<SoloRead>, overtake_share: f64) -> (ConcreteScheduler, Arc<SpanCompute>) {
    served_as(speed, read, overtake_share, false)
}

/// [`served`] with a retained slot for prompt reuse's images (GitHub #951).
fn served_reusing(speed: Speed, read: Option<SoloRead>) -> (ConcreteScheduler, Arc<SpanCompute>) {
    served_as(speed, read, 0.0, true)
}

/// [`served_with`], prompt reuse on with one retained slot when `reuse`.
fn served_as(speed: Speed, read: Option<SoloRead>, overtake_share: f64, reuse: bool) -> (ConcreteScheduler, Arc<SpanCompute>) {
    served_cold(speed, read, overtake_share, u32::from(reuse), Duration::ZERO)
}

/// [`served_as`] with `retained` slots for prompt reuse (none: reuse off),
/// the load's first call `cold` slower.
fn served_cold(speed: Speed, read: Option<SoloRead>, overtake_share: f64, retained: u32, cold: Duration) -> (ConcreteScheduler, Arc<SpanCompute>) {
    let micros = Arc::new(AtomicU64::new(0));
    let compute = Arc::new(SpanCompute {
        inner: MockCompute::new(),
        speed,
        micros: micros.clone(),
        calls: Mutex::new(Vec::new()),
        hints: Mutex::new(Vec::new()),
        cold,
    });
    let base = Instant::now();
    let clock: Clock = Arc::new(move || base + Duration::from_micros(micros.load(Ordering::SeqCst)));
    let sched = ConcreteScheduler::with_config(
        SchedulerConfig {
            model: "qwen4-35b-a3b".into(),
            kv_page_tokens: 64,
            max_sequence_tokens: 1 << 20,
            kv_capacity_pages: 1 << 14,
            serving_chunk_tokens: CHUNK,
            solo_chunk_tokens: Some(SOLO),
            solo_read: read,
            overtake_share,
            // No publish or capture cuts: the spans are the read's alone.
            prompt_reuse: retained > 0,
            retained_slots: retained,
            ..SchedulerConfig::default()
        },
        compute.clone(),
    )
    .with_clock(clock);
    (sched, compute)
}

/// The calls `compute` ran that took longer than the 2 s bound, in order.
fn over_the_bound(compute: &SpanCompute) -> Vec<Duration> {
    compute.calls.lock().unwrap().iter().copied().filter(|&took| took > WAIT_2S).collect()
}

fn prompt(tokens: u32) -> RequestInput {
    salted(tokens, 0)
}

/// A prompt of `tokens` tokens of its own, `salt` apart from another's.
fn salted(tokens: u32, salt: u32) -> RequestInput {
    RequestInput {
        decision: None,
        multimodal: None,
        opener_tokens: None,
        user_turn_tokens: None,
        system_block_tokens: None,
        reuse_boundaries: Vec::new(),
        model: "qwen4-35b-a3b".into(),
        tokens: (0..tokens).map(|i| 1 + (i + 7 * salt) % 1000 + 1000 * salt).collect(),
        params: DecodeParams { max_tokens: Some(1), ..DecodeParams::default() },
        constrained: None,
        forced_literal: None,
        grammar: None,
        warm_up: false,
    }
}

/// The spans a lone prompt of `tokens` tokens is read in, as `(width, solo)`.
fn read_alone(sched: &mut ConcreteScheduler, tokens: u32) -> Vec<(u32, bool)> {
    read_input(sched, prompt(tokens))
}

/// [`read_alone`] of `input`.
fn read_input(sched: &mut ConcreteScheduler, input: RequestInput) -> Vec<(u32, bool)> {
    let id = sched.submit(input, RequestClass::Agent).unwrap();
    let mut spans = Vec::new();
    while sched.request_state(id) != Some(RequestState::Done) {
        for event in sched.advance() {
            if let SchedEvent::PrefillChunk { request, chunk_tokens, solo, .. } = event
                && request == id
            {
                spans.push((chunk_tokens, solo));
            }
        }
    }
    spans
}

#[test]
fn a_lone_read_widens_from_its_first_chunk_as_its_spans_are_timed() {
    // The RTX 5090: 2,048, 8,192, then 16,384 to the end, every span within the bound.
    let (mut sched, compute) = served(RTX_5090, Some(auto(WAIT)));
    let spans = read_alone(&mut sched, 65_536);
    assert_eq!(
        spans,
        [(CHUNK, false), (8192, true), (SOLO, true), (SOLO, true), (SOLO, true), (6144, true)],
        "{:?}",
        compute.calls.lock().unwrap()
    );
    assert!(compute.calls.lock().unwrap().iter().all(|&took| took <= WAIT));

    // A 36-SM card at 1 s: its chunk's time a token (559 ms) puts no wider
    // span within the bound; half a chunk timed after it, its copies counted
    // once put 4,096 tokens within, until the context outgrows it.
    let (mut sched, compute) = served(SM_36, Some(auto(WAIT)));
    let mut spans = vec![(CHUNK, false), (1024, false), (1024, false)];
    spans.extend([(4096, true); 8]);
    spans.extend([(CHUNK, false); 14]);
    assert_eq!(read_alone(&mut sched, 65_536), spans);
    // The 4,096-token span that outgrows it crosses by one span's context, 0.4%.
    assert!(compute.calls.lock().unwrap().iter().all(|&took| took <= WAIT.mul_f64(1.01)), "{:?}", compute.calls.lock().unwrap());

    // A width the operator named: the chunk first, then the named width, the
    // last span the rest of the prompt.
    let (mut sched, _) = served(SM_36, Some(SoloRead { grid: QWEN4_PROVEN_SOLO_GRID, first: Vec::new(), adapt: None }));
    assert_eq!(read_alone(&mut sched, 20_480), [(CHUNK, false), (SOLO, true), (CHUNK, true)]);
    // With no solo read's rules (the 27B, Flash-Next): the solo width from the first token, as before.
    let (mut sched, _) = served(SM_36, None);
    assert_eq!(read_alone(&mut sched, 20_480), [(SOLO, true), (4096, true)]);
}

#[test]
#[should_panic(expected = "adaptive solo widths")]
fn an_adaptive_width_past_the_solo_width_is_refused() {
    let mut read = auto(WAIT);
    read.adapt.as_mut().unwrap().widths.push(32_768);
    served(RTX_5090, Some(read));
}

#[test]
fn a_request_that_arrives_during_a_read_overtakes_it_from_its_first_chunk() {
    // A 5,000-token prompt that arrives while 65,536 are read on the RTX 5090,
    // after the read's first two spans: it overtakes at the read's next span
    // boundary, its first span at the chunk and the rest as a span of its own
    // read, timed from that first one; the long read resumes after it.
    let (mut sched, _) = served_with(RTX_5090, Some(auto(WAIT)), 0.25);
    let long = sched.submit(prompt(65_536), RequestClass::Agent).unwrap();
    sched.advance();
    sched.advance();
    let short = sched.submit(salted(5_000, 1), RequestClass::Interactive).unwrap();
    let mut spans = Vec::new();
    while sched.request_state(short) != Some(RequestState::Done) {
        for event in sched.advance() {
            if let SchedEvent::PrefillChunk { request, chunk_tokens, solo, .. } = event
                && request == short
            {
                spans.push((chunk_tokens, solo));
            }
        }
    }
    assert_eq!(spans, [(CHUNK, false), (2952, true)]);
    assert_ne!(sched.request_state(long), Some(RequestState::Done), "the long read resumes after it");
}

/// GitHub #951: each call that reads a prompt alone names the span its read
/// takes next, as the scheduler cuts it if the read is alone then too: the
/// solo read's rule with the span in flight timed as the latest call of its
/// width took, then the prompt's own cuts; the prompt's last call names none.
/// A read's first spans have nothing to time them by on a fresh load, and the
/// next read's take the times the first one's spans left.
#[test]
fn a_lone_read_s_call_names_the_span_it_takes_next() {
    let (mut sched, compute) = served(RTX_5090, Some(auto(WAIT)));
    let first = read_alone(&mut sched, 65_536);
    let named = |hints: &[(u32, u32)]| hints.iter().map(|&(_, next)| next).collect::<Vec<_>>();
    let hints = std::mem::take(&mut *compute.hints.lock().unwrap());
    assert_eq!(hints.iter().map(|&(tokens, _)| tokens).collect::<Vec<_>>(), first.iter().map(|&(w, _)| w).collect::<Vec<_>>());
    assert_eq!(named(&hints)[0], 0, "nothing times a fresh load's first chunk: {hints:?}");
    assert_eq!(*named(&hints).last().unwrap(), 0, "the prompt's last call names none: {hints:?}");

    // GitHub #946: the later read widens from its first span on the grid, at
    // the time a token the first read's 8,192-token span from there took.
    let second = read_alone(&mut sched, 65_536);
    assert_eq!(second, [(CHUNK, false), (SOLO, true), (SOLO, true), (SOLO, true), (14_336, true)], "{first:?}");
    let hints = std::mem::take(&mut *compute.hints.lock().unwrap());
    let next: Vec<u32> = second.iter().skip(1).map(|&(w, _)| w).chain([0]).collect();
    assert_eq!(named(&hints), next, "each call names the span after it: {hints:?}");

    // Cut at a publish point: 50,000 tokens, read with a retained slot, its
    // prefix published at the last page boundary before its end.
    let (mut sched, compute) = served_reusing(RTX_5090, Some(auto(WAIT)));
    read_input(&mut sched, salted(50_001, 1));
    compute.hints.lock().unwrap().clear();
    let spans = read_input(&mut sched, salted(50_001, 2));
    let hints = std::mem::take(&mut *compute.hints.lock().unwrap());
    let next: Vec<u32> = spans.iter().skip(1).map(|&(w, _)| w).chain([0]).collect();
    let ends: Vec<u32> = spans.iter().scan(0, |at, &(w, _)| {
        *at += w;
        Some(*at)
    }).collect();
    assert!(ends.contains(&49_984), "a span ends at the publish point: {spans:?}");
    assert_eq!(named(&hints), next, "each call names the span after it, cut where its job is: {hints:?}");

    // A width no lone call has taken yet is timed on the line through the two
    // timed widths nearest it.
    let mut widths = WidthTimes::default();
    assert_eq!(widths.line(4096), None, "nothing timed");
    widths.record(CHUNK, CHUNK, 0, Duration::from_millis(300), true);
    assert_eq!(widths.line(4096), None, "one width timed");
    widths.record(CHUNK, SOLO, 16_384, Duration::from_millis(1000), true);
    widths.record(CHUNK, 8192, 2048, Duration::from_millis(600), true);
    let ms = |d: Option<Duration>| d.map(|d| (d.as_secs_f64() * 1000.0).round() as u64);
    assert_eq!(ms(widths.line(4096)), Some(400), "between 2,048 and 8,192");
    assert_eq!(ms(widths.line(12_288)), Some(800), "between 8,192 and 16,384");

    // On hq-e8-2b a later read's first span is wide, and names its next.
    let (mut sched, compute) = served(COPY_BOUND, Some(on_hq(auto(WAIT_2S))));
    read_alone(&mut sched, 65_536);
    compute.hints.lock().unwrap().clear();
    let spans = read_alone(&mut sched, 65_536);
    assert_eq!(spans[0], (SOLO, true), "{spans:?}");
    let hints = std::mem::take(&mut *compute.hints.lock().unwrap());
    let next: Vec<u32> = spans.iter().skip(1).map(|&(w, _)| w).chain([0]).collect();
    assert_eq!(named(&hints), next, "{hints:?}");

    // A width the operator named: the solo width after the first chunk.
    let (mut sched, compute) = served(SM_36, Some(SoloRead { grid: QWEN4_PROVEN_SOLO_GRID, first: Vec::new(), adapt: None }));
    read_alone(&mut sched, 20_480);
    assert_eq!(*compute.hints.lock().unwrap(), [(CHUNK, SOLO), (SOLO, CHUNK), (CHUNK, 0)]);
    // With no solo read's rules (the 27B, Flash-Next): the solo width, the rest last.
    let (mut sched, compute) = served(SM_36, None);
    read_alone(&mut sched, 20_480);
    assert_eq!(*compute.hints.lock().unwrap(), [(SOLO, 4096), (4096, 0)]);
}

/// GitHub #946, the owner's option (b), at the 16 GB plan as served (copy-bound,
/// 2 s): on hq-e8-2b a read's first span is the widest width proven from the
/// prompt's first token, on the load's first read untimed (GitHub #969) and on
/// a later one by the load's timed spans, so a 65,536-token read is four spans,
/// as a fixed 16,384 reads it. On BF16 KV the first span stays the chunk: the
/// load's first read climbs from its time, a later one widens from its second
/// span, at the load's times.
#[test]
fn a_read_starts_at_a_proven_width_on_hq_e8_2b_and_at_the_chunk_on_bf16() {
    for (kv, rule) in [("hq-e8-2b", on_hq(auto(WAIT_2S))), ("BF16", auto(WAIT_2S))] {
        let (mut sched, compute) = served(COPY_BOUND, Some(rule));
        // A short call first, as a client's hello: no width of the ladder.
        assert_eq!(read_alone(&mut sched, 20), [(20, false)], "{kv}");
        let first = read_alone(&mut sched, 65_536);
        if kv == "hq-e8-2b" {
            assert_eq!(first, [(SOLO, true); 4], "{kv}: the load's first read");
        } else {
            assert_eq!(
                first,
                [(CHUNK, false), (4096, true), (12_288, true), (SOLO, true), (SOLO, true), (14_336, true)],
                "{kv}: the load's first read, from its chunk's time a token"
            );
        }
        let later = read_alone(&mut sched, 65_536);
        let short = read_alone(&mut sched, 8192);
        if kv == "hq-e8-2b" {
            assert_eq!(later, [(SOLO, true); 4], "{kv}: as a fixed 16,384");
            assert_eq!(short, [(8192, true)], "{kv}: one span");
        } else {
            assert_eq!(later, [(CHUNK, false), (SOLO, true), (SOLO, true), (SOLO, true), (14_336, true)], "{kv}");
            assert_eq!(short, [(CHUNK, false), (6144, true)], "{kv}");
        }
        assert!(compute.calls.lock().unwrap().iter().all(|&took| took <= WAIT_2S), "{kv}: {:?}", compute.calls.lock().unwrap());
    }
    // Prompts cut at a publish point (a retained slot): an 8,192-token read's
    // first span of 8,128 tokens, no width of the ladder, bounds a later read's
    // first span too, as served (#946b's run: 8,192-token prompts, then 65,536).
    let (mut sched, _) = served_reusing(COPY_BOUND, Some(on_hq(auto(WAIT_2S))));
    read_input(&mut sched, salted(8150, 1));
    assert_eq!(read_input(&mut sched, salted(8150, 2)), [(8128, true), (22, false)]);
    assert_eq!(read_input(&mut sched, salted(65_536, 3))[0], (SOLO, true));
    // A width the operator named, proven from the first token: wide from it on hq-e8-2b, the chunk first on BF16.
    let named = SoloRead { grid: QWEN4_PROVEN_SOLO_GRID, first: Vec::new(), adapt: None };
    let (mut sched, _) = served(COPY_BOUND, Some(on_hq(named.clone())));
    assert_eq!(read_alone(&mut sched, 20_480), [(SOLO, true), (4096, true)]);
    let (mut sched, _) = served(COPY_BOUND, Some(named));
    assert_eq!(read_alone(&mut sched, 20_480), [(CHUNK, false), (SOLO, true), (2048, true)]);
}

/// GitHub #946 at 2 s on the RTX 5090 (its whole-card speed) and a 36-SM
/// card: the load's first read starts at 16,384 on both (GitHub #969), which
/// the RTX 5090 keeps. On the 36-SM card that span takes 3.4 s, the one call
/// of the load past the bound: the read times the chunk after it, the two
/// tell 8,192 fits, and every later read starts there; a long read's deep
/// spans over the bound at 8,192 do not hold a later short read's first span
/// below the width a first span took within it.
#[test]
fn the_first_span_follows_the_load_s_times_on_both_cards() {
    let (mut sched, _) = served(RTX_5090, Some(on_hq(auto(WAIT_2S))));
    assert_eq!(read_alone(&mut sched, 65_536), [(SOLO, true); 4]);
    assert_eq!(read_alone(&mut sched, 65_536), [(SOLO, true); 4]);

    let (mut sched, compute) = served(SM_36, Some(on_hq(auto(WAIT_2S))));
    let mut first = vec![(SOLO, true), (CHUNK, false)];
    first.extend([(8192, true); 5]);
    first.push((6144, true));
    assert_eq!(read_alone(&mut sched, 65_536), first);
    assert_eq!(read_alone(&mut sched, 65_536), [(8192, true); 8]);
    let over = over_the_bound(&compute);
    assert_eq!(over, [SM_36.span(0, SOLO)], "once a load");
    // 254,000 tokens: 8,192 until its context outgrows the bound, narrower after.
    let long = read_alone(&mut sched, 254_000);
    assert_eq!(long[0], (8192, true));
    assert!(long.iter().skip_while(|&&(w, _)| w == 8192).all(|&(w, _)| w < 8192), "{long:?}");
    assert_eq!(read_alone(&mut sched, 8192), [(8192, true)], "{long:?}");
}

/// GitHub #946: a wide first span that came in over the bound (here every
/// first span slower than the warm spans of its width) is not tried again
/// from the prompt's first token: the next reads start one width narrower,
/// within it. The load's first wide call alone does not count (GitHub #969):
/// a cold card is slower there, so its width is tried once more where the
/// warm spans put it within the bound.
#[test]
fn a_first_span_over_the_bound_is_not_tried_again() {
    let cold_first = Speed { first_per_token_us: 80.0, ..COPY_BOUND };
    let (mut sched, compute) = served(cold_first, Some(on_hq(auto(WAIT_2S))));
    assert_eq!(read_alone(&mut sched, 65_536)[0], (SOLO, true), "the load's first, untimed");
    assert_eq!(read_alone(&mut sched, 65_536)[0], (SOLO, true), "once more, by the warm spans");
    assert_eq!(over_the_bound(&compute).len(), 2);
    compute.calls.lock().unwrap().clear();
    for _ in 0..2 {
        let spans = read_alone(&mut sched, 65_536);
        assert_eq!(spans[0], (12_288, true), "{spans:?}");
    }
    assert!(compute.calls.lock().unwrap().iter().all(|&took| took <= WAIT_2S), "{:?}", compute.calls.lock().unwrap());
}

/// GitHub #946: requests that overtake a read together share a call from
/// their prompts' first tokens. On hq-e8-2b each job is a first span of its
/// own read, as wide as its prompt (two of 8,192 in one call, as main read
/// them), its bits its read's alone (`qwen4_solo_widths_gpu.rs`,
/// `jobs_sharing_a_wide_call_give_each_its_own_read_s_bits`), the call held
/// to the bound by the load's times as a lone first span of its tokens; on
/// BF16 KV, whose first span is the chunk, each job at the chunk.
#[test]
fn requests_that_overtake_together_share_a_wide_call_from_their_first_tokens_on_hq_e8_2b() {
    for (kv, rule, first) in [("hq-e8-2b", on_hq(auto(WAIT_2S)), (8192, true)), ("BF16", auto(WAIT_2S), (CHUNK, false))] {
        let (mut sched, _) = served_with(COPY_BOUND, Some(rule), 0.25);
        // An earlier read, so the load has its times, then a long read the two overtake.
        read_alone(&mut sched, 65_536);
        let long = sched.submit(salted(65_536, 3), RequestClass::Agent).unwrap();
        sched.advance();
        let pair = [
            sched.submit(salted(8192, 1), RequestClass::Interactive).unwrap(),
            sched.submit(salted(8192, 2), RequestClass::Interactive).unwrap(),
        ];
        let mut calls: Vec<Vec<(u64, u32, bool)>> = Vec::new();
        while pair.iter().any(|&id| sched.request_state(id) != Some(RequestState::Done)) {
            let call: Vec<(u64, u32, bool)> = sched
                .advance()
                .into_iter()
                .filter_map(|event| match event {
                    SchedEvent::PrefillChunk { request, chunk_tokens, solo, .. } if pair.contains(&request) => {
                        Some((request, chunk_tokens, solo))
                    }
                    _ => None,
                })
                .collect();
            if !call.is_empty() {
                calls.push(call);
            }
        }
        assert_eq!(calls[0], [(pair[0], first.0, first.1), (pair[1], first.0, first.1)], "{kv}: {calls:?}");
        if kv == "hq-e8-2b" {
            assert_eq!(calls.len(), 1, "{kv}: one call: {calls:?}");
        }
        assert_ne!(sched.request_state(long), Some(RequestState::Done), "{kv}: the long read resumes after them");
    }
}


/// The RTX 5090 at the 16 GB plan as served, the NVFP4 file (#954's L0c and
/// L0d runs): a span's experts' copies near a second whatever its width,
/// 2,048 tokens about 0.98 s, 4,096 1.0 s, 16,384 1.15 s.
const NVFP4: Speed = Speed { fixed_us: 950_000.0, per_token_us: 12.0, per_token_per_context_us: 0.0208e-3, first_per_token_us: 0.0 };

/// A prompt's calls under `sched` until `ids` are all read, each call's
/// `(request, tokens)`.
fn calls_until_read(sched: &mut ConcreteScheduler, ids: &[u64]) -> Vec<Vec<(u64, u32)>> {
    let mut calls = Vec::new();
    while ids.iter().any(|&id| sched.request_state(id) != Some(RequestState::Done)) {
        let call: Vec<(u64, u32)> = sched
            .advance()
            .into_iter()
            .filter_map(|event| match event {
                SchedEvent::PrefillChunk { request, chunk_tokens, .. } => Some((request, chunk_tokens)),
                _ => None,
            })
            .collect();
        if !call.is_empty() {
            calls.push(call);
        }
    }
    calls
}

/// GitHub #946 at the 16 GB plan as served on the NVFP4 file, a span's copies
/// near half the 2 s bound: a 4,096-token span's time a token puts 8,192 at
/// the bound, and an 8,128-token one's 16,384 past it. On hq-e8-2b every read
/// takes the widest width from its first token, the load's first and the first
/// one long enough to fill it among them (GitHub #969), as main's fixed 16,384
/// reads; a warm-up, two chats and an 8,192-token prompt before it, as the
/// bench's profiled start reads them, leave it that. On BF16 KV, whose first
/// span is the chunk, two spans of one read, one right after the other, tell
/// the copies from the work.
#[test]
fn a_copy_bound_load_reads_at_the_widest_width_the_bound_allows() {
    let (mut sched, compute) = served_cold(NVFP4, Some(on_hq(auto(WAIT_2S))), 0.25, 16, Duration::from_millis(2500));
    assert_eq!(read_input(&mut sched, salted(1, 99)), [(1, false)], "a warm-up, over the bound on a cold card");
    for k in 0..2 {
        read_input(&mut sched, salted(80, 100 + k));
    }
    assert_eq!(read_input(&mut sched, salted(8150, 10)), [(8128, true), (22, false)], "the load's first 8,192-token read");
    assert_eq!(read_input(&mut sched, salted(65_536, 31)), [(SOLO, true); 4], "the load's first long read");
    for k in 1..3 {
        assert_eq!(read_input(&mut sched, salted(8150, 10 + k)), [(8128, true), (22, false)], "as main reads it");
    }
    // The 4x8K case: one read alone, then three that arrive during its first
    // span, the first two overtaking together in one call of 8,128 each.
    let lone = sched.submit(salted(8150, 20), RequestClass::Interactive).unwrap();
    sched.advance();
    let ids: Vec<u64> = (21..24).map(|k| sched.submit(salted(8150, k), RequestClass::Interactive).unwrap()).collect();
    let calls = calls_until_read(&mut sched, &[&[lone][..], &ids].concat());
    assert_eq!(calls, [vec![(ids[0], 8128), (ids[1], 8128)], vec![(ids[0], 22), (ids[1], 22)], vec![(lone, 22)], vec![(ids[2], 8128)], vec![(ids[2], 22)]]);
    assert_eq!(read_input(&mut sched, salted(65_536, 30)), [(SOLO, true); 4]);
    assert!(compute.calls.lock().unwrap().iter().skip(1).all(|&took| took <= WAIT_2S), "{:?}", compute.calls.lock().unwrap());

    // Prompts that overtake together from the load's times: four of 8,192 at
    // 4,096 each (16,384 tokens, 1.15 s), two whole.
    let mut load = WidthTimes::default();
    load.record(CHUNK, 4096, CHUNK, NVFP4.span(CHUNK, 4096), true);
    load.record(CHUNK, 1984, 6144, NVFP4.span(6144, 1984), true);
    let rule = on_hq(auto(WAIT_2S));
    assert_eq!(rule.shared_first_width(CHUNK, SOLO, &[8192; 4], &load), 4096);
    assert_eq!(rule.shared_first_width(CHUNK, SOLO, &[8192; 2], &load), SOLO, "each job its whole prompt");

    // A span's copies past half the bound on BF16 KV: the chunk's time a
    // token admits nothing wider, so the read times half a chunk after its
    // chunk, once a load, and takes 16,384 from the next grid point.
    for fixed_us in [1_050_000.0, 1_500_000.0] {
        let (mut sched, compute) = served(Speed { fixed_us, ..NVFP4 }, Some(auto(WAIT_2S)));
        assert_eq!(
            read_alone(&mut sched, 65_536),
            [(CHUNK, false), (1024, false), (1024, false), (SOLO, true), (SOLO, true), (SOLO, true), (12_288, true)],
            "{fixed_us}"
        );
        assert_eq!(
            read_alone(&mut sched, 65_536),
            [(CHUNK, false), (SOLO, true), (SOLO, true), (SOLO, true), (14_336, true)],
            "{fixed_us}: once a load"
        );
        assert!(compute.calls.lock().unwrap().iter().all(|&took| took <= WAIT_2S), "{:?}", compute.calls.lock().unwrap());
    }
    // Reads of 7,000 tokens leave no pair: the long read after them times one
    // at its second span rather than stay at 4,096.
    let (mut sched, _) = served(Speed { fixed_us: 1_000_000.0 - 30_000.0, ..NVFP4 }, Some(auto(WAIT_2S)));
    for _ in 0..2 {
        read_alone(&mut sched, 7000);
    }
    let long = read_alone(&mut sched, 65_536);
    assert!(long.len() <= 7 && long.contains(&(SOLO, true)), "{long:?}");
}

/// GitHub #946: copies counted once stay a bound where a span's work binds,
/// a cold first chunk included (no pair's second span, so it does not
/// flatten the time a token adds), and across reads of different depths (a
/// pair is two spans of one read, one after the other: a deep tail says
/// nothing of a shallow span of another read). No call is planned past the
/// bound but the load's first wide one, untimed (GitHub #969).
#[test]
fn copies_counted_once_stay_a_bound_where_the_work_binds() {
    let cold = Duration::from_millis(600);
    let mut load = WidthTimes::default();
    load.record(CHUNK, CHUNK, 0, SM_36.span(0, CHUNK) + cold, true);
    load.record(CHUNK, 4096, CHUNK, SM_36.span(CHUNK, 4096), true);
    assert_eq!(load.copies_once(CHUNK, 0, SOLO), None, "a wider span after a cold chunk is no pair");
    load.record(CHUNK, CHUNK, 6144, SM_36.span(6144, CHUNK), true);
    let time = load.copies_once(CHUNK, 0, SOLO).unwrap();
    assert!(time >= SM_36.span(0, SOLO).mul_f64(0.98) && time <= SM_36.span(6144, SOLO), "{time:?}");
    assert_eq!(load.copies_once(CHUNK, 6144 + 2 * CHUNK + 1, SOLO), None, "a pair more than a chunk shallower");
    // No pair: a few tokens' tail (its copies are not a span's), a call that
    // encoded an image, a span of another read.
    for (tokens, start, plain) in [(64, 4096, true), (CHUNK, 4096, false), (CHUNK, 0, true), (CHUNK, 251_904, true)] {
        let mut load = WidthTimes::default();
        load.record(CHUNK, 4096, 0, SM_36.span(0, 4096), true);
        load.record(CHUNK, tokens, start, SM_36.span(start, tokens), plain);
        assert_eq!(load.copies_once(CHUNK, 0, SOLO), None, "{tokens} from {start}");
    }

    const COMPUTE_BOUND: Speed = Speed { fixed_us: 20_000.0, per_token_us: 280.0, per_token_per_context_us: 0.0, first_per_token_us: 0.0 };
    for speed in [SM_36, COMPUTE_BOUND] {
        for lengths in [&[20_480, 80, 8150, 80, 8150, 65_536, 65_536][..], &[253_952, 4096, 65_536], &[8192, 4096, 5000, 7000, 12_000, 65_536, 6144, 30_000]] {
            for retained in [0, 16] {
                let (mut sched, compute) = served_cold(speed, Some(on_hq(auto(WAIT_2S))), 0.0, retained, cold);
                for (k, &tokens) in (0..).zip(lengths) {
                    read_input(&mut sched, salted(tokens, k));
                }
                // A span of the width before it, one span deeper, may cross
                // the bound by that span's context, as before: 26 ms at
                // 8,192 tokens on the 36-SM card, 1.3%.
                let past: Vec<Duration> = over_the_bound(&compute).into_iter().filter(|&took| took > WAIT_2S.mul_f64(1.013)).collect();
                assert!(past.len() <= 1, "{speed:?} {lengths:?} {retained}: {past:?} of {:?}", compute.calls.lock().unwrap());
            }
        }
    }
}

/// GitHub #969: a load's first read starts wide with nothing timed, and its
/// calls name the spans it takes next (#951) from the first: the width is
/// held to be within the bound until its span has been timed.
#[test]
fn a_load_s_first_read_names_the_spans_it_takes() {
    for speed in [RTX_5090, COPY_BOUND, NVFP4] {
        let (mut sched, compute) = served(speed, Some(on_hq(auto(WAIT_2S))));
        // Two short prompts first: the line through their calls says nothing of a wide span.
        read_alone(&mut sched, 1);
        read_alone(&mut sched, 22);
        compute.hints.lock().unwrap().clear();
        assert_eq!(read_alone(&mut sched, 65_536), [(SOLO, true); 4], "{speed:?}");
        assert_eq!(*compute.hints.lock().unwrap(), [(SOLO, SOLO), (SOLO, SOLO), (SOLO, SOLO), (SOLO, 0)], "{speed:?}");
    }
}

/// GitHub #969: a load's first wide span over the bound because the card was
/// cold holds no later read narrow. The chunk right after it, warm, bounds the
/// next one; the next read starts at the widest width again, by the warm spans'
/// times. At a 36-SM card's speed it starts at 8,192, the widest within the
/// bound there, cold first span or not. The bound is passed once a load.
#[test]
fn a_cold_first_span_over_the_bound_holds_no_later_read_narrow() {
    let cold = |speed, added| served_cold(speed, Some(on_hq(auto(WAIT_2S))), 0.0, 0, Duration::from_millis(added));
    let (mut sched, compute) = cold(NVFP4, 1000);
    assert_eq!(
        read_alone(&mut sched, 65_536),
        [(SOLO, true), (CHUNK, false), (12_288, true), (SOLO, true), (SOLO, true), (2048, true)]
    );
    for _ in 0..2 {
        assert_eq!(read_alone(&mut sched, 65_536), [(SOLO, true); 4]);
    }
    assert_eq!(over_the_bound(&compute).len(), 1);

    // An 8,192-token prompt first, then only such prompts: the second read climbs, and those after it are one span.
    let (mut sched, compute) = cold(NVFP4, 1000);
    assert_eq!(read_alone(&mut sched, 8192), [(8192, true)]);
    read_alone(&mut sched, 8192);
    for _ in 0..2 {
        assert_eq!(read_alone(&mut sched, 8192), [(8192, true)]);
    }
    assert_eq!(over_the_bound(&compute).len(), 1);

    let (mut sched, compute) = cold(SM_36, 600);
    assert_eq!(read_alone(&mut sched, 65_536)[..2], [(SOLO, true), (CHUNK, false)]);
    for _ in 0..2 {
        assert_eq!(read_alone(&mut sched, 65_536), [(8192, true); 8]);
    }
    assert_eq!(over_the_bound(&compute).len(), 1);
}

/// GitHub #969: the load's first long read may follow a short one whose prefix
/// it reuses: its narrow span to the grid, then the widest width, as the first
/// span that may be wide; on BF16 KV it climbs, as before.
#[test]
fn a_load_s_first_long_read_after_a_reused_prefix_is_wide_from_the_grid_on_hq_e8_2b() {
    for (kv, rule) in [("hq-e8-2b", on_hq(auto(WAIT_2S))), ("BF16", auto(WAIT_2S))] {
        let (mut sched, _) = served_reusing(NVFP4, Some(rule));
        // One system block of 1,500 tokens, published at its last page boundary.
        let shares = |tokens| RequestInput { system_block_tokens: Some(1500), ..salted(tokens, 1) };
        assert_eq!(read_input(&mut sched, shares(1600))[0], (1472, false), "{kv}");
        let long = read_input(&mut sched, shares(51_200));
        assert_eq!(long[0], (576, false), "{kv}: to the grid: {long:?}");
        assert_eq!(long[1], if kv == "BF16" { (CHUNK, false) } else { (SOLO, true) }, "{kv}: {long:?}");
    }
}

/// GitHub #969: a fresh load's first call may be one several prompts share, a
/// short one and a long one that arrived together: as wide as a first read's
/// span, its tokens in all. It times no lone span, so the load's first long
/// read alone is still wide. On a 36-SM card the shared call passes the bound
/// and so does the load's first wide span alone (the second pair's long
/// prompt, past the chunk they share), and no later call does.
#[test]
fn a_fresh_load_s_shared_call_is_wide_and_leaves_its_first_long_read_wide() {
    for (speed, over) in [(NVFP4, 0), (SM_36, 2)] {
        let (mut sched, compute) = served(speed, Some(on_hq(auto(WAIT_2S))));
        let pair = |sched: &mut ConcreteScheduler, salt: u32| {
            let ids = [(1000, salt), (15_000, salt + 1)].map(|(tokens, k)| sched.submit(salted(tokens, k), RequestClass::Agent).unwrap());
            calls_until_read(sched, &ids).into_iter().map(|call| call.into_iter().map(|(_, tokens)| tokens).collect()).collect::<Vec<Vec<u32>>>()
        };
        assert_eq!(pair(&mut sched, 1), [[1000, 15_000]], "{speed:?}");
        pair(&mut sched, 3);
        let alone = read_alone(&mut sched, 65_536);
        assert!(over > 0 || alone[0] == (SOLO, true), "{speed:?}: {alone:?}");
        pair(&mut sched, 5);
        assert_eq!(over_the_bound(&compute).len(), over, "{speed:?}: {:?}", compute.calls.lock().unwrap());
    }
}

/// GitHub #969, as served on the NVFP4 file at the 16 GB plan where the host
/// copies slowly: an 8,192-token prompt in 1.31 s, two that share a call in
/// 2.1 s, over the bound. The load's first long read after them is wide all
/// the same; a later shared call is held to the bound by the lone spans' times.
#[test]
fn a_shared_call_over_the_bound_leaves_the_first_long_read_wide() {
    let rule = on_hq(auto(WAIT_2S));
    let none = SpanTimes::default();
    let mut load = WidthTimes::default();
    load.record(CHUNK, 8128, 0, Duration::from_millis(1310), true);
    load.record_call(CHUNK, 8128, false, Duration::from_millis(1310));
    assert_eq!(rule.shared_first_width(CHUNK, SOLO, &[8192; 2], &load), SOLO);
    load.record_call(CHUNK, 8128, true, Duration::from_millis(2100));
    assert_eq!(rule.span_width(CHUNK, SOLO, 0, 65_536, &none, &load), SOLO);
    assert_eq!(rule.shared_first_width(CHUNK, SOLO, &[8192; 2], &load), 4096);
    // A lone wide call over the bound ends it for both.
    load.record_call(CHUNK, 8128, false, Duration::from_millis(2100));
    assert_ne!(rule.span_width(CHUNK, SOLO, 0, 65_536, &none, &load), SOLO);
}
