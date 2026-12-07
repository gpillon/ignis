//! Where the model thread's time goes (GitHub #811), under the measurement
//! switch `IGNIS_ROUND_TIMING=1`: the thread is always in one [`Part`], and
//! each [`lap`] gives the time since the last one to the part it names, so the
//! parts add up to the thread's wall time and leave no hole. At a request's
//! submission, its first token and its end the thread writes the totals on its
//! standard error, one line, with the wall clock, how long the GPU has worked
//! by its own clock ([`gpu_worked`]) and how long it waited for the rounds'
//! launches ([`launch_waited`]); `ignis-bench qwen4-compare` reads them
//! (`crates/bench/src/chain_budget.rs`).
//!
//! The clock is the thread's own: nothing is shared, and a thread that never
//! laps writes nothing. Unset, or any other value than `1`, every call is one
//! test of a bool.

use std::cell::RefCell;
use std::fmt::Write as _;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// What the model thread is doing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    /// Blocked until a request comes.
    Waiting,
    /// Taking a request in, or letting one go.
    Requests,
    /// The scheduler's work before and between rounds, and the leaf's own
    /// before it calls the program.
    Scheduler,
    /// The n-gram rows a call stages: those already in RAM, and the wait for
    /// those read from disk.
    NgramMemory,
    NgramDisk,
    /// The expert cache lending its staging ring, or handing it back.
    ExpertCache,
    /// A call that runs a round or a prompt's chunks, the GPU's work in it.
    Round,
    /// The tokens a step made, on their way to their requests.
    Tokens,
}

const PARTS: [(Part, &str); 8] = [
    (Part::Waiting, "waiting"),
    (Part::Requests, "requests"),
    (Part::Scheduler, "scheduler"),
    (Part::NgramMemory, "ngram_memory"),
    (Part::NgramDisk, "ngram_disk"),
    (Part::ExpertCache, "expert_cache"),
    (Part::Round, "round"),
    (Part::Tokens, "tokens"),
];

fn slot(part: Part) -> usize {
    PARTS.iter().position(|p| p.0 == part).expect("every part has a slot")
}

/// Which graph a launch replays (GitHub #836): a plain round's, a verify
/// round's pass, or its commit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaunchKind {
    Round,
    Pass,
    Commit,
}

const LAUNCH_KINDS: [(LaunchKind, &str); 3] = [(LaunchKind::Round, "round"), (LaunchKind::Pass, "pass"), (LaunchKind::Commit, "commit")];

/// The graph launches of one kind since the load, and the time around them
/// (GitHub #836). On the GPU's clock, of its work: from the round's first
/// input copy to its graph's first node (`card`), and of it from the copies'
/// end (`staged`). On the host's: the input copies' calls (`copies`), the
/// launch's call (`call`), and the queue's flush after it (`flush`). GitHub
/// #867: on the GPU's clock, the whole piece of work each launch was in, from
/// the round's first input copy to its end (`worked`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Launches {
    pub n: u64,
    pub card: Duration,
    pub staged: Duration,
    pub copies: Duration,
    pub call: Duration,
    pub flush: Duration,
    pub worked: Duration,
}

/// Each kind's [`Launches`], by [`LaunchKind`].
pub type LaunchWait = [Launches; 3];

/// One thread's clock.
#[derive(Debug, Clone)]
pub struct Clock {
    on: bool,
    last: Instant,
    spent: [Duration; PARTS.len()],
    gpu: Duration,
    launch: LaunchWait,
}

impl Clock {
    pub fn new(on: bool) -> Self {
        Self { on, last: Instant::now(), spent: [Duration::ZERO; PARTS.len()], gpu: Duration::ZERO, launch: LaunchWait::default() }
    }

    /// The time since the last lap, up to `now`, was `part`'s.
    pub fn lap_at(&mut self, part: Part, now: Instant) {
        if self.on {
            self.spent[slot(part)] += now.saturating_duration_since(self.last);
            self.last = now;
        }
    }

    /// The line a mark writes, at `unix` on the wall clock.
    pub fn line(&self, mark: &str, unix: Duration) -> String {
        let mut parts = String::new();
        for (i, (_, name)) in PARTS.iter().enumerate() {
            let _ = write!(parts, "{}\"{name}\":{}", if i == 0 { "" } else { "," }, self.spent[i].as_micros());
        }
        let mut launch = String::new();
        for (i, (kind, name)) in LAUNCH_KINDS.iter().enumerate() {
            let l = &self.launch[*kind as usize];
            let _ = write!(
                launch,
                "{}\"{name}\":{{\"n\":{},\"card_us\":{},\"staged_us\":{},\"copies_us\":{},\"call_us\":{},\"flush_us\":{},\"worked_us\":{}}}",
                if i == 0 { "" } else { "," },
                l.n,
                l.card.as_micros(),
                l.staged.as_micros(),
                l.copies.as_micros(),
                l.call.as_micros(),
                l.flush.as_micros(),
                l.worked.as_micros()
            );
        }
        format!(
            "ignis chain timing {{\"mark\":\"{mark}\",\"unix_us\":{},\"gpu_us\":{},\"launch\":{{{launch}}},\"parts\":{{{parts}}}}}",
            unix.as_micros(),
            self.gpu.as_micros()
        )
    }
}

fn switched_on() -> bool {
    std::env::var("IGNIS_ROUND_TIMING").is_ok_and(|v| v == "1")
}

thread_local! {
    static CLOCK: RefCell<Clock> = RefCell::new(Clock::new(switched_on()));
}

/// Whether this thread's clock runs.
pub fn on() -> bool {
    CLOCK.with(|c| c.borrow().on)
}

/// The time since the last lap was `part`'s.
pub fn lap(part: Part) {
    CLOCK.with(|c| {
        let mut clock = c.borrow_mut();
        if clock.on {
            clock.lap_at(part, Instant::now());
        }
    });
}

/// How long the GPU has worked since the load, by its own clock.
pub fn gpu_worked(total: Duration) {
    CLOCK.with(|c| c.borrow_mut().gpu = total);
}

/// How long the GPU has waited for the rounds' launches since the load.
pub fn launch_waited(wait: LaunchWait) {
    CLOCK.with(|c| c.borrow_mut().launch = wait);
}

/// Writes the totals on standard error, `mark` naming the moment.
pub fn mark(mark: &str) {
    CLOCK.with(|c| {
        let clock = c.borrow();
        if clock.on {
            let unix = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
            eprintln!("{}", clock.line(mark, unix));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_parts_take_the_time_between_laps_and_leave_no_hole() {
        let start = Instant::now();
        let mut clock = Clock { last: start, ..Clock::new(true) };
        let at = |ms: u64| start + Duration::from_millis(ms);
        clock.lap_at(Part::Waiting, at(100));
        clock.lap_at(Part::Scheduler, at(102));
        clock.lap_at(Part::NgramDisk, at(110));
        clock.lap_at(Part::Round, at(115));
        clock.lap_at(Part::Scheduler, at(116));
        clock.gpu = Duration::from_micros(4_500);
        let us = Duration::from_micros;
        clock.launch[LaunchKind::Commit as usize] =
            Launches { n: 12, card: us(300), staged: us(40), copies: us(200), call: us(90), flush: us(10), worked: us(4_000) };
        assert_eq!(
            clock.line("first_token", Duration::from_micros(1_700_000_000_000_001)),
            "ignis chain timing {\"mark\":\"first_token\",\"unix_us\":1700000000000001,\"gpu_us\":4500,\"launch\":{\
             \"round\":{\"n\":0,\"card_us\":0,\"staged_us\":0,\"copies_us\":0,\"call_us\":0,\"flush_us\":0,\"worked_us\":0},\
             \"pass\":{\"n\":0,\"card_us\":0,\"staged_us\":0,\"copies_us\":0,\"call_us\":0,\"flush_us\":0,\"worked_us\":0},\
             \"commit\":{\"n\":12,\"card_us\":300,\"staged_us\":40,\"copies_us\":200,\"call_us\":90,\"flush_us\":10,\"worked_us\":4000}},\
             \"parts\":{\"waiting\":100000,\"requests\":0,\"scheduler\":3000,\"ngram_memory\":0,\"ngram_disk\":8000,\"expert_cache\":0,\"round\":5000,\"tokens\":0}}"
        );
    }

    #[test]
    fn a_clock_that_is_off_counts_nothing() {
        let start = Instant::now();
        let mut clock = Clock { last: start, ..Clock::new(false) };
        clock.lap_at(Part::Round, start + Duration::from_millis(5));
        assert!(clock.line("done", Duration::ZERO).contains("\"round\":0"));
    }
}
