//! Flash-Next's acceptance scorers (spec `flash-next/04`, acceptance 4-6
//! and 8): an engine's teacher-forced logits judged against the references
//! the converter recorded (`docs/formats/flash-next-layout.md` §10-11).
//!
//! - [`kld`]: the converter's top-64 KLD scorer, ported from
//!   `tools/flash-next-converter/scoring.py`, per domain, on the 2048-token
//!   test windows (acceptance 5) and the 8192-token windows (acceptance 6),
//!   with each domain's limit taken from the converter's own
//!   quantization-only figure.
//! - [`mmlu`]: the MMLU-Pro proxy (acceptance 8): the 281 questions' answers
//!   read at their rows of the same pass, paired against the BF16 and the
//!   quantized streams' answers.
//! - [`g1`]: the G1 run (acceptance 4) on the fixture's expected-argmax
//!   column, through [`crate::oracle::score_canary`].
//!
//! The engine is reached through one narrow seam, [`SpanLogits`]: the BF16
//! logits of every position of a teacher-forced token window. It is the
//! 27B's measurement readout (`ignis_core::step::prefill_program_span_logits`,
//! `crates/core/examples/span_logits.rs`, the 2026-09-24 KLD finding), so
//! the Flash-Next program implements it the same way and the scorers here
//! run on a mock until it does. [`run_acceptance`] runs all four on one
//! engine and [`Acceptance::render`] prints the verdicts.
//!
//! That seam is the **prompt route**: every row comes from a prefill. GitHub
//! #872 adds the **writing route**, [`run_set_writing`] through the seam
//! [`WritingRounds`]: the same windows walked teacher-forced through the
//! engine's decode or verify rounds, several lanes at once, scored the same
//! way, so a change to those rounds is held by the KLD too. GitHub #938 adds
//! the **after-prompt route**, [`run_set_after_prompt`] through the same
//! seam: each window's first half read as one prompt by prefill, its second
//! half written through the rounds, the tokens a user receives after a long
//! prompt scored alone.

pub mod g1;
pub mod kld;
pub mod mmlu;
pub mod references;

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use crate::oracle::Fixture;
use g1::G1Run;
use kld::{DenseRow, DomainVerdict, KldReport, KldTally};
use mmlu::{AcceptedFloorMiss, MmluReport, MmluSet};
use references::{ConverterRecord, ReferenceSet, Window};

/// Where an engine hands its rows: `(first_row, rows)`.
pub type RowSink<'a> = dyn FnMut(usize, &[u16]) -> Result<(), String> + 'a;

/// The engine as the scorers see it: the BF16 logits of every position of a
/// token window prefilled teacher-forced on a fresh sequence.
pub trait SpanLogits {
    /// Columns of one logits row.
    fn vocab(&self) -> usize;

    /// Prefill `tokens` from position 0 on a fresh sequence and hand every
    /// position's logits to `sink`, in order: row `i` is the distribution
    /// after `tokens[..=i]`. `sink(first_row, rows)` receives whole
    /// little-endian BF16 rows (`rows.len()` a multiple of [`Self::vocab`]),
    /// as many at a time as the engine produces; an error from `sink` ends
    /// the window and is returned.
    fn span_logits(&mut self, tokens: &[u32], sink: &mut RowSink<'_>) -> Result<(), String>;
}

/// Feeds `tokens` to `engine` and hands `each` every chunk of rows with its
/// first row, after checking the engine delivers whole rows, in order, one
/// per token, no more and no fewer.
pub fn for_each_chunk(
    engine: &mut dyn SpanLogits,
    tokens: &[u32],
    mut each: impl FnMut(usize, &[u16]) -> Result<(), String>,
) -> Result<(), String> {
    let vocab = engine.vocab();
    if vocab == 0 {
        return Err("the engine reports a vocabulary of 0 columns".into());
    }
    let mut next = 0usize;
    engine.span_logits(tokens, &mut |first, rows| {
        if first != next {
            return Err(format!("the engine sent rows from {first}, expected row {next}"));
        }
        if rows.len() % vocab != 0 {
            return Err(format!("the engine sent {} values, not whole rows of {vocab}", rows.len()));
        }
        let count = rows.len() / vocab;
        if next + count > tokens.len() {
            return Err(format!("the engine sent rows up to {} for {} tokens", next + count, tokens.len()));
        }
        each(first, rows)?;
        next += count;
        Ok(())
    })?;
    if next != tokens.len() {
        return Err(format!("the engine sent {next} rows for {} tokens", tokens.len()));
    }
    Ok(())
}

/// What one pass of an engine over a reference set measured: the KLD per
/// domain and, when the pass carried the MMLU questions, the engine's
/// answer to each, in [`MmluSet::questions`] order.
#[derive(Debug, Clone, PartialEq)]
pub struct SetRun {
    pub kld: KldReport,
    pub answers: Vec<u8>,
}

/// One row's measurements.
struct RowOutcome {
    kl: f64,
    top1: bool,
    answer: Option<(usize, u8)>,
}

/// Runs `engine` over every window of `set` and scores it: each window is
/// fed its tokens up to the last scored position (`valid - 1` of them: the
/// converter scores the positions that have a next token), every row is
/// scored against the BF16 reference's top-64, and the rows of `questions`
/// (the MMLU set of this reference set, if any) give the engine's answers.
pub fn run_set(
    engine: &mut dyn SpanLogits,
    set: &ReferenceSet,
    questions: Option<&MmluSet>,
) -> Result<SetRun, String> {
    let vocab = engine.vocab();
    let mut tally = KldTally::default();
    let mut answers: Vec<Option<u8>> = vec![None; questions.map_or(0, |q| q.questions.len())];
    for window in set.windows.iter().filter(|w| w.valid >= 2) {
        let fed = &set.tokens(window)[..window.valid - 1];
        let asked: BTreeMap<usize, usize> = questions
            .map(|q| q.at_window(window.index))
            .unwrap_or_default();
        for_each_chunk(engine, fed, |first, rows| {
            let outcomes = score_chunk(set, window.first_position + first, first, rows, vocab, &asked, questions)?;
            for outcome in outcomes {
                tally.add(&window.kind, outcome.kl, outcome.top1);
                if let Some((question, answer)) = outcome.answer {
                    answers[question] = Some(answer);
                }
            }
            Ok(())
        })
        .map_err(|e| format!("{}: window {} ({}): {e}", set.dir.display(), window.index, window.kind))?;
    }
    let answers = answers
        .into_iter()
        .enumerate()
        .map(|(i, a)| a.ok_or_else(|| format!("MMLU question {i}: its row was never scored")))
        .collect::<Result<Vec<u8>, String>>()?;
    Ok(SetRun { kld: tally.report(), answers })
}

/// The engine as the writing route sees it (GitHub #872): lanes walked along
/// texts through its own rounds, each lane's next round fed the text's next
/// token whatever the engine would have picked -- teacher-forced -- so every
/// row is a round's at a position of the text.
pub trait WritingRounds {
    /// Columns of one logits row.
    fn vocab(&self) -> usize;

    /// The most lanes one walk runs.
    fn lanes(&self) -> usize;

    /// The drafts a round of `width` lanes verifies each lane at most, the
    /// load's window at that width: 0 runs plain (decode) rounds, one
    /// position a lane.
    fn window(&self, width: usize) -> usize;

    /// Opens a walk of `openings.len()` lanes, ending any before it: lane
    /// `i`'s text so far `openings[i].0` read on a fresh sequence by prefill
    /// as the prompt route reads a span (a chunk of the load at a time), the
    /// text's next token `openings[i].1` its pending one, and the logits row
    /// of the text's last token into `rows` (`[lanes][vocab]`): the one row
    /// of a walk no round produces.
    fn open(&mut self, openings: &[(&[u32], u32)], rows: &mut [u16]) -> Result<(), String>;

    /// One round over the walk's lanes `steps` names, ascending: a lane
    /// consumes its pending token, which must be its step's `anchor`, and the
    /// drafts of its `run` (all but its last token, at most the window), and
    /// takes the run's last token as its next pending one. Every column's
    /// BF16 logits go to `rows`, `[steps.len()][window + 1][vocab]` with the
    /// window at this width: column `j` is the distribution after the anchor
    /// and `j` drafts; a column past a lane's drafts is padding, no position.
    fn round(&mut self, steps: &[WritingStep<'_>], rows: &mut [u16]) -> Result<(), String>;
}

/// One lane's share of a writing round ([`WritingRounds::round`]).
#[derive(Debug, Clone, Copy)]
pub struct WritingStep<'a> {
    /// The walk's lane, as [`WritingRounds::open`] numbered them.
    pub lane: usize,
    /// The text's token at the position the round reads first.
    pub anchor: u32,
    /// The text after the anchor: the round's drafts, then its next token.
    pub run: &'a [u32],
}

/// Rows a lane of the writing route holds before they are scored together.
const WRITING_SCORE_ROWS: usize = 32;

/// GitHub #872: [`run_set`] through the writing route. The windows with a
/// next token are walked [`WritingRounds::lanes`] at a time, each on a lane
/// of its own, from its first token to its last scored position; a round of
/// `w` lanes verifies each lane's next `min(window(w), left)` tokens as
/// drafts (none on plain rounds), and its columns up to them are scored, each
/// position once, against the BF16 reference as the prompt route's rows are.
/// A window's first row is its opening's, the one read before any round. A
/// lane whose text ends leaves the walk; the rest go on at their own width.
pub fn run_set_writing(engine: &mut dyn WritingRounds, set: &ReferenceSet) -> Result<KldReport, String> {
    run_walks(engine, set, |_| 1)
}

/// GitHub #938: where the after-prompt route cuts a window of `valid` tokens
/// (at least 2): its prompt is the first `valid / 2`, rounded down, so an odd
/// window writes one token more than it reads; a window of 2,048 reads
/// 1,024, one of 8,192 reads 4,096, two chunks of the load's 2,048.
pub fn after_prompt_split(valid: usize) -> usize {
    valid / 2
}

/// GitHub #938: [`run_set_writing`] after a prompt, what a user receives
/// after a long prompt. Each window's first [`after_prompt_split`] tokens
/// open its lane as one prompt, read by prefill a chunk of the load at a
/// time ([`WritingRounds::open`]); the rest of the window is written through
/// the rounds, teacher-forced. Its positions are the rows of the second
/// half's tokens, `valid - after_prompt_split(valid)` a window: the prompt's
/// last row, the one the first written token is drawn from (it counts: the
/// user's first token comes from it), then every round's row up to the last
/// position with a next token. Each is scored as the prompt route's rows
/// are, against the BF16 reference at its position; the first half's
/// positions are not scored.
pub fn run_set_after_prompt(engine: &mut dyn WritingRounds, set: &ReferenceSet) -> Result<KldReport, String> {
    run_walks(engine, set, after_prompt_split)
}

/// The windows with a next token walked [`WritingRounds::lanes`] at a time,
/// each lane opened on its window's first `prompt(valid)` tokens.
fn run_walks(engine: &mut dyn WritingRounds, set: &ReferenceSet, prompt: fn(usize) -> usize) -> Result<KldReport, String> {
    let (vocab, lanes) = (engine.vocab(), engine.lanes());
    if vocab == 0 || lanes == 0 {
        return Err(format!("the engine reports {vocab} vocabulary columns and {lanes} lanes"));
    }
    let mut tally = KldTally::default();
    let windows: Vec<&Window> = set.windows.iter().filter(|w| w.valid >= 2).collect();
    for group in windows.chunks(lanes) {
        walk(engine, set, group, prompt, &mut tally).map_err(|e| {
            let indices: Vec<String> = group.iter().map(|w| w.index.to_string()).collect();
            format!("{}: windows {}: {e}", set.dir.display(), indices.join(", "))
        })?;
    }
    Ok(tally.report())
}

/// One lane's rows waiting to be scored: the position of the first.
struct LaneRows {
    first: usize,
    rows: Vec<u16>,
}

/// Walks `group`, one window a lane opened on its first `prompt(valid)`
/// tokens, scoring its rows from the opening's last into `tally`.
fn walk(
    engine: &mut dyn WritingRounds,
    set: &ReferenceSet,
    group: &[&Window],
    prompt: fn(usize) -> usize,
    tally: &mut KldTally,
) -> Result<(), String> {
    let vocab = engine.vocab();
    // Each lane's text: its window's tokens up to the next token of its last
    // scored position, `valid - 2`.
    let texts: Vec<&[u32]> = group.iter().map(|w| &set.tokens(w)[..w.valid]).collect();
    let prompts: Vec<usize> = group.iter().map(|w| prompt(w.valid)).collect();
    if let Some((lane, &cut)) = prompts.iter().enumerate().find(|&(lane, &cut)| cut == 0 || cut >= texts[lane].len()) {
        return Err(format!("lane {lane}: a prompt of {cut} tokens in a text of {}", texts[lane].len()));
    }
    let none = BTreeMap::new();
    let mut held: Vec<LaneRows> = prompts.iter().map(|&cut| LaneRows { first: cut - 1, rows: Vec::new() }).collect();
    let flush = |lane: usize, held: &mut LaneRows, tally: &mut KldTally| -> Result<(), String> {
        let window = group[lane];
        let outcomes = score_chunk(set, window.first_position + held.first, held.first, &held.rows, vocab, &none, None)?;
        held.first += outcomes.len();
        held.rows.clear();
        for outcome in outcomes {
            tally.add(&window.kind, outcome.kl, outcome.top1);
        }
        Ok(())
    };
    let mut opening = vec![0u16; texts.len() * vocab];
    let openings: Vec<(&[u32], u32)> = texts.iter().zip(&prompts).map(|(t, &cut)| (&t[..cut], t[cut])).collect();
    engine.open(&openings, &mut opening)?;
    for (lane, row) in opening.chunks_exact(vocab).enumerate() {
        held[lane].rows.extend_from_slice(row);
    }
    // The position each lane's next round reads first: its anchor's.
    let mut next = prompts;
    // One buffer for every round's rows (up to tens of MB a round, every
    // column written by the round).
    let mut rows: Vec<u16> = Vec::new();
    loop {
        let active: Vec<usize> = (0..texts.len()).filter(|&lane| next[lane] + 1 < texts[lane].len()).collect();
        if active.is_empty() {
            break;
        }
        let window = engine.window(active.len());
        let columns = window + 1;
        let steps: Vec<WritingStep<'_>> = active
            .iter()
            .map(|&lane| {
                let (text, p) = (texts[lane], next[lane]);
                let drafts = window.min(text.len() - 2 - p);
                WritingStep { lane, anchor: text[p], run: &text[p + 1..=p + drafts + 1] }
            })
            .collect();
        rows.resize(steps.len() * columns * vocab, 0);
        engine.round(&steps, &mut rows)?;
        for (step, lane_rows) in steps.iter().zip(rows.chunks_exact(columns * vocab)) {
            let read = step.run.len();
            held[step.lane].rows.extend_from_slice(&lane_rows[..read * vocab]);
            next[step.lane] += read;
            if held[step.lane].rows.len() >= WRITING_SCORE_ROWS * vocab {
                flush(step.lane, &mut held[step.lane], tally)?;
            }
        }
    }
    for (lane, held) in held.iter_mut().enumerate() {
        flush(lane, held, tally)?;
        if held.first != texts[lane].len() - 1 {
            return Err(format!("lane {lane} scored up to position {} of {}", held.first, texts[lane].len() - 1));
        }
    }
    Ok(())
}

/// Scores a chunk of rows in parallel (the log-sum-exp over the whole
/// vocabulary is the cost): `first_global` is the chunk's first row in the
/// reference set, `first` its first position in the window.
fn score_chunk(
    set: &ReferenceSet,
    first_global: usize,
    first: usize,
    rows: &[u16],
    vocab: usize,
    asked: &BTreeMap<usize, usize>,
    questions: Option<&MmluSet>,
) -> Result<Vec<RowOutcome>, String> {
    let count = rows.len() / vocab;
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 8);
    let per = count.div_ceil(threads).max(1);
    let score = |i: usize| -> Result<RowOutcome, String> {
        let position = first + i;
        let row = DenseRow::new(&rows[i * vocab..(i + 1) * vocab])
            .map_err(|e| format!("position {position}: {e}"))?;
        let reference = set.bf16(first_global + i);
        let score = kld::score_dense(reference, &row).map_err(|e| format!("position {position}: {e}"))?;
        let answer = match (asked.get(&position), questions) {
            (Some(&q), Some(set)) => {
                let question = &set.questions[q];
                Some((q, mmlu::answer_dense(&row, &set.letters, question.options)))
            }
            _ => None,
        };
        Ok(RowOutcome { kl: score.kl, top1: score.top1, answer })
    };
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..count)
            .step_by(per)
            .map(|start| {
                let score = &score;
                scope.spawn(move || (start..(start + per).min(count)).map(score).collect::<Result<Vec<_>, String>>())
            })
            .collect();
        let mut out = Vec::with_capacity(count);
        for handle in handles {
            out.extend(handle.join().map_err(|_| "a scoring thread panicked".to_string())??);
        }
        Ok(out)
    })
}

/// Acceptance 4-6 and 8 for one engine configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct Acceptance {
    /// Acceptance 4: the G1 run on the expected-argmax column.
    pub g1: G1Run,
    /// Acceptance 5: the 2048-token test windows, per domain.
    pub kld_2048: Vec<DomainVerdict>,
    /// Acceptance 6: the 8192-token windows (the sparse QSA path), per domain.
    pub kld_8192: Vec<DomainVerdict>,
    /// Acceptance 8: the MMLU-Pro proxy, from the 2048-token pass.
    pub mmlu: MmluReport,
}

impl Acceptance {
    pub fn pass(&self) -> bool {
        self.pass_with(None)
    }

    /// [`Self::pass`], acceptance 8 judged by [`MmluReport::verdict`] with
    /// the owner's accepted floor miss, if any.
    pub fn pass_with(&self, accepted: Option<AcceptedFloorMiss>) -> bool {
        self.g1.pass
            && self.kld_2048.iter().chain(&self.kld_8192).all(|v| v.pass)
            && self.mmlu.verdict(accepted)
    }

    /// The verdicts as plain text: every domain, every G1 mismatch.
    pub fn render(&self) -> String {
        self.render_with(None)
    }

    /// [`Self::render`], with acceptance 8 as [`Self::pass_with`] judges it.
    pub fn render_with(&self, accepted: Option<AcceptedFloorMiss>) -> String {
        let verdict = |pass: bool| if pass { "pass" } else { "FAIL" };
        let mut out = String::new();
        let compared: usize = self.g1.results.iter().map(|r| r.compared).sum();
        let agree: usize = self.g1.results.iter().map(|r| r.agree).sum();
        let _ = writeln!(
            out,
            "G1 (acceptance 4): {agree}/{compared} = {:.2}% against the quantized reference's argmax, floor 95%: {}",
            100.0 * self.g1.overall,
            verdict(self.g1.pass)
        );
        for r in &self.g1.results {
            let _ = writeln!(out, "  {}: {}/{}", r.id, r.agree, r.compared);
            for m in &r.mismatches {
                let _ = writeln!(out, "    position {}: expected {}, engine {:?}", m.position, m.expected, m.predicted);
            }
        }
        for (title, verdicts) in [
            ("KLD on the 2048-token windows (acceptance 5)", &self.kld_2048),
            ("KLD on the 8192-token windows (acceptance 6)", &self.kld_8192),
        ] {
            let _ = writeln!(out, "{title}: engine / quantization-only / limit, top-64 scorer, nats");
            for v in verdicts {
                let _ = writeln!(
                    out,
                    "  {:8} {:7} positions  {:.5} / {:.5} / {:.5}  {}",
                    v.domain,
                    v.positions,
                    v.engine,
                    v.quantized,
                    v.limit,
                    verdict(v.pass)
                );
            }
        }
        let m = &self.mmlu;
        let floor = if m.pass {
            "pass"
        } else if m.floor_miss_accepted(accepted) {
            "missed by the artifact itself, accepted by the owner; judged against the quantized reference"
        } else {
            "FAIL"
        };
        let _ = writeln!(
            out,
            "MMLU-Pro proxy (acceptance 8): {:.2}% of {} (BF16 {:.2}%, quantized {:.2}%), floor 71%: {floor}",
            100.0 * m.accuracy,
            m.n,
            100.0 * m.bf16_accuracy,
            100.0 * m.quantized_accuracy,
        );
        let _ = writeln!(
            out,
            "  vs BF16: lost {} gained {} p {:.4}{}; vs quantized: lost {} gained {} p {:.4}{}",
            m.vs_bf16.lost,
            m.vs_bf16.gained,
            m.vs_bf16.p,
            if m.significantly_below_bf16 { " (significantly below)" } else { "" },
            m.vs_quantized.lost,
            m.vs_quantized.gained,
            m.vs_quantized.p,
            if m.significantly_below_quantized { " (significantly below)" } else { "" },
        );
        let _ = writeln!(out, "acceptance 8: {}", verdict(m.verdict(accepted)));
        out
    }
}

/// Runs acceptance 4-6 and 8 on `engine` from the converter's output:
/// `references` (`<out>/references`, with `test2048/`, `long8192/` and the
/// G1 fixture), its record (`work/converter.json` or the sidecar) and the
/// corpus file holding the MMLU marks (`chunks.json`).
pub fn run_acceptance(
    engine: &mut dyn SpanLogits,
    references: &Path,
    record: &ConverterRecord,
    chunks_json: &Path,
) -> Result<Acceptance, String> {
    let fixture = Fixture::read(&references.join("g1_flash_next.json"))?;
    let g1 = g1::run(engine, &fixture)?;
    let test = ReferenceSet::read(&references.join("test2048"))?;
    let questions = MmluSet::from_chunks(chunks_json, &test)?;
    if questions.questions.len() != record.mmlu.n {
        return Err(format!("{} MMLU questions here, the converter scored {}", questions.questions.len(), record.mmlu.n));
    }
    let run = run_set(engine, &test, Some(&questions))?;
    let kld_2048 = kld::judge(&run.kld, &record.kld.quantized)?;
    let mmlu = mmlu::judge(
        &questions,
        &run.answers,
        &questions.stored_answers(&test, false)?,
        &questions.stored_answers(&test, true)?,
    )?;
    drop(test);
    let long = ReferenceSet::read(&references.join("long8192"))?;
    let kld_8192 = kld::judge(&run_set(engine, &long, None)?.kld, &record.kld_long8192.q)?;
    Ok(Acceptance { g1, kld_2048, kld_8192, mmlu })
}
