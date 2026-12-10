//! GitHub #872: Qwen4-35B-A3B's KLD against its BF16 reference windows
//! (ADR 0082's quality rule, the sets #804's conversion recorded), on one
//! route of one load:
//!
//! ```text
//! qwen4_kld --route prompt|decode|verify|after-prompt [--kv hq-e8-2b|bf16] [--lanes 1] [--drafts 7] [--rows 0]
//!           [--sets test2048,long8192] [--expert-cache-gib 14] [--artifact PATH]
//!           [--prefill-dense-activations bf16|fp8] [--prefill-dense-format auto|fp8|int8] [--dense-six-bit]
//!           [--prefill-chunk 2048]
//! ```
//!
//! - `--prefill-chunk` (GitHub #935): the tokens a prompt is read in a chunk
//!   of, the solo width a served load reads it at with no lane decoding
//!   (4,096 is Qwen4-35B-A3B's `auto` on a 16 GB card's plan); `long8192`'s
//!   windows read in two chunks of 4,096 against four of 2,048.
//!
//! - `prompt`: every window prefilled, every row a prefill's
//!   (`FlashNextEngine::span_logits`, the route the quality rule read until
//!   #872), with the G1 agreement before it.
//! - `decode`: every window walked teacher-forced through plain rounds, on a
//!   load without speculation, `--lanes` windows at once.
//! - `verify`: the same through verify rounds, on a verify-only load at
//!   `--drafts` drafts and a row budget of `--rows` (0: the default's 8): a
//!   round of `w` lanes verifies the text's next `min(window(w), left)`
//!   tokens as its drafts, so every column up to them is a position of the
//!   text.
//! - `after-prompt` (GitHub #938): what a user receives after a long prompt.
//!   Each window's first half, its first `valid / 2` tokens rounded down
//!   (`ignis_bench::flash_next::after_prompt_split`), is read as one prompt
//!   by prefill, a chunk of the load's 2,048 tokens at a time as the prompt
//!   route reads it, its draw pinned to the text's next token; the second
//!   half is then walked teacher-forced through plain rounds, on a load
//!   without speculation, `--lanes` windows at once, as `decode` walks it.
//!   Its positions are the rows of the second half's tokens,
//!   `valid - valid / 2` a window, about half of `prompt`'s: the prompt's
//!   last row, the one the first written token is drawn from, counts, since
//!   the user's first token comes from it; the first half's do not. The
//!   KV the rounds read is the one the prompt route wrote, at its precision.
//! - `--dense-six-bit` (GitHub #881): the load's dense matrices in six bits.
//!
//! Each walk's first row is its opening prefill's; every other row of the
//! writing routes is a round's, on the round graphs the load captured: the
//! run stops if a width it runs has none, since an eager round is not the
//! served one. Prints, per set and domain, #821's `RESULT` lines (positions,
//! the top-64 KLD and top-1 against BF16, the conversion's own figure and
//! #796's limit, which `judge.py`-style comparisons of two builds read), a
//! pooled line per set and one over every position. Judges nothing: the
//! quality rule compares two builds' lines (1.05x KLD over the whole set,
//! top-1 within 0.5 points, each domain reported), each route's to the same
//! route's. The conversion's figure, the limit and `pass` are the whole
//! windows' on every route, so on `after-prompt`'s half windows they are not
//! its own: compare its `kld` and `top1` with another build's.
//!
//! `--prefill-dense-activations fp8` (GitHub #880) loads the engine with
//! the prompt chunks' dense FP8 matrices on FP8 activations
//! (`model.prefill_dense_activations`); BF16 unless named.
//! `--prefill-dense-format int8` beside it (GitHub #942, `model.prefill_dense_format`) runs those
//! products INT8 by INT8 instead, on any card; `auto` by the card's capability; unnamed, FP8 as
//! before. Without `--prefill-dense-activations fp8` it changes nothing, as the field does.
//!
//! Machine-local: the artifact (`--artifact`, else the main container
//! `artifact_in` finds), its `references/` and its record in the directory
//! `IGNIS_QWEN4_DIR` names,
//! every expert on the card (14 GiB of expert cache, `--expert-cache-gib`) as
//! the prompt route's runs held them on the RTX 5090.

use std::path::PathBuf;
use std::time::Instant;

use ignis_artifact::packer::sidecar_path;
use ignis_bench::flash_next::kld::{self, KldReport};
use ignis_bench::flash_next::references::{ConverterRecord, ReferenceSet};
use ignis_bench::flash_next::{
    g1, run_set, run_set_after_prompt, run_set_writing, RowSink, SpanLogits, WritingRounds, WritingStep,
};
use ignis_bench::oracle::Fixture;
use ignis_core::flash_next::writing::{ForcedStep, ForcedWalk};
use ignis_core::flash_next::{artifact_in, qwen4_dir, EngineOptions, FlashNextEngine};
use ignis_core::kv_format::KvFormat;
use ignis_core::prefill_attention::{PrefillDenseActivations, PrefillDenseFormat};
use ignis_core::speculation::{FlashNextSpeculation, SpeculativeBackend};

/// The longest window a set holds (`long8192`): the prompt route's context.
const PROMPT_CONTEXT_TOKENS: u32 = 8192;

/// That, and the room past it a verify round's columns write: the writing
/// routes' context.
const CONTEXT_TOKENS: u32 = PROMPT_CONTEXT_TOKENS + 64;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Route {
    Prompt,
    Decode,
    Verify,
    /// GitHub #938.
    AfterPrompt,
}

struct Args {
    route: Route,
    kv: KvFormat,
    lanes: u32,
    drafts: u32,
    rows: u32,
    sets: Vec<String>,
    expert_cache_gib: u64,
    artifact: Option<PathBuf>,
    /// GitHub #881: the dense matrices in six bits.
    dense_six_bit: bool,
    prefill_dense_activations: PrefillDenseActivations,
    /// GitHub #935: the prompt's chunk, the load's.
    prefill_chunk: u32,
}

fn parse() -> Result<Args, String> {
    let mut args = Args {
        route: Route::Prompt,
        kv: KvFormat::HqE8_2b,
        lanes: 1,
        drafts: 7,
        rows: 0,
        sets: vec!["test2048".into(), "long8192".into()],
        expert_cache_gib: 14,
        artifact: None,
        dense_six_bit: false,
        prefill_dense_activations: PrefillDenseActivations::Bf16,
        prefill_chunk: EngineOptions::default().prefill_chunk_tokens,
    };
    let mut route = None;
    let mut format = None;
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--route" => {
                route = Some(match value()?.as_str() {
                    "prompt" => Route::Prompt,
                    "decode" => Route::Decode,
                    "verify" => Route::Verify,
                    "after-prompt" => Route::AfterPrompt,
                    other => return Err(format!("--route {other}: prompt, decode, verify or after-prompt")),
                })
            }
            "--kv" => args.kv = KvFormat::parse(&value()?)?,
            "--lanes" => args.lanes = value()?.parse().map_err(|e| format!("--lanes: {e}"))?,
            "--drafts" => args.drafts = value()?.parse().map_err(|e| format!("--drafts: {e}"))?,
            "--rows" => args.rows = value()?.parse().map_err(|e| format!("--rows: {e}"))?,
            "--sets" => args.sets = value()?.split(',').map(str::to_string).collect(),
            "--artifact" => args.artifact = Some(PathBuf::from(value()?)),
            "--dense-six-bit" => args.dense_six_bit = true,
            "--prefill-dense-activations" => {
                args.prefill_dense_activations = PrefillDenseActivations::parse(&value()?)?
            }
            "--prefill-dense-format" => format = Some(PrefillDenseFormat::parse(&value()?)?),
            "--expert-cache-gib" => {
                args.expert_cache_gib = value()?.parse().map_err(|e| format!("--expert-cache-gib: {e}"))?
            }
            "--prefill-chunk" => {
                let aligned = |&tokens: &u32| tokens > 0 && tokens % ignis_runtime::PREFILL_CHUNK_ALIGNMENT == 0;
                args.prefill_chunk = value()?.parse().ok().filter(aligned).ok_or(format!(
                    "--prefill-chunk: a nonzero multiple of {}",
                    ignis_runtime::PREFILL_CHUNK_ALIGNMENT
                ))?
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    args.route = route.ok_or("--route is required: prompt, decode, verify or after-prompt")?;
    // GitHub #942: the format picks the route the switch turns on, as the config's pair does.
    if let Some(format) = format {
        args.prefill_dense_activations = args.prefill_dense_activations.in_format(format);
    }
    if args.lanes == 0 {
        return Err("--lanes 0".into());
    }
    // A chunk wider than the route's context reads no window at its width: the load would refuse it.
    let context = context_tokens(args.route);
    if args.prefill_chunk > context {
        return Err(format!("--prefill-chunk {}: wider than the {:?} route's {context}-token context", args.prefill_chunk, args.route));
    }
    Ok(args)
}

/// The context a load of `route` runs at: the longest window, and on a
/// writing route the room a verify round's columns write past it.
fn context_tokens(route: Route) -> u32 {
    if route == Route::Prompt { PROMPT_CONTEXT_TOKENS } else { CONTEXT_TOKENS }
}

/// The prompt route's view of the engine.
struct Prompt<'e>(&'e mut FlashNextEngine);

impl SpanLogits for Prompt<'_> {
    fn vocab(&self) -> usize {
        self.0.vocab()
    }

    fn span_logits(&mut self, tokens: &[u32], sink: &mut RowSink<'_>) -> Result<(), String> {
        self.0.span_logits(tokens, sink)
    }
}

/// The writing route's view of the engine: its forced walk.
struct Writing<'e> {
    engine: &'e FlashNextEngine,
    walk: Option<ForcedWalk<'e>>,
}

impl WritingRounds for Writing<'_> {
    fn vocab(&self) -> usize {
        self.engine.vocab()
    }

    fn lanes(&self) -> usize {
        self.engine.options().decode_lanes as usize
    }

    fn window(&self, width: usize) -> usize {
        self.engine.forced_window(width)
    }

    fn open(&mut self, openings: &[(&[u32], u32)], rows: &mut [u16]) -> Result<(), String> {
        // The walk before frees its lanes first.
        self.walk = None;
        self.walk = Some(self.engine.forced_walk(openings, rows)?);
        Ok(())
    }

    fn round(&mut self, steps: &[WritingStep<'_>], rows: &mut [u16]) -> Result<(), String> {
        let walk = self.walk.as_mut().ok_or("a round before any walk opened")?;
        let steps: Vec<ForcedStep<'_>> =
            steps.iter().map(|s| ForcedStep { lane: s.lane, anchor: s.anchor, run: s.run }).collect();
        walk.round(&steps, rows)
    }
}

/// The widths a writing route runs that replay no graph, with the load's
/// capture error.
fn eager_widths(engine: &FlashNextEngine, route: Route) -> Result<Vec<u32>, String> {
    let lanes = engine.options().decode_lanes;
    let plain = engine.graphs_ready();
    let verify = engine.verify_graphs_ready()?;
    Ok((1..=lanes)
        .filter(|&w| {
            let bit = 1u32 << (w - 1);
            match route {
                Route::Verify if engine.forced_window(w as usize) > 0 => verify & bit == 0,
                _ => plain & bit == 0,
            }
        })
        .collect())
}

fn print_report(set: &str, report: &KldReport, figures: &std::collections::BTreeMap<String, ignis_bench::flash_next::references::DomainFigures>) {
    let verdicts = kld::judge(report, figures).unwrap_or_else(|e| panic!("{set}: {e}"));
    for (domain, d) in &report.domains {
        let v = verdicts.iter().find(|v| &v.domain == domain).expect("a verdict per domain");
        println!(
            "RESULT {set} {domain:6} positions {:6} kld {:.6} top1 {:.5} | converter {:.6} limit {:.6} pass {}",
            d.positions, d.kld_top64, d.top1, v.quantized, v.limit, v.pass
        );
    }
    let all = report.pooled();
    println!("RESULT {set} pooled positions {} kld {:.6} top1 {:.5}", all.positions, all.kld_top64, all.top1);
}

fn main() {
    let args = parse().unwrap_or_else(|e| {
        eprintln!("qwen4_kld: {e}");
        std::process::exit(2);
    });
    let dir = qwen4_dir();
    let artifact = args.artifact.clone().unwrap_or_else(|| artifact_in(&dir));
    let references = dir.join("references");
    let work = dir.join("work").join("converter.json");
    let record =
        ConverterRecord::read(&if work.exists() { work } else { sidecar_path(&artifact) }).unwrap_or_else(|e| panic!("{e}"));
    let speculation = match args.route {
        Route::Verify => Some(
            FlashNextSpeculation::new(SpeculativeBackend::VerifyOnly, args.drafts, args.rows).unwrap_or_else(|e| panic!("{e}")),
        ),
        _ => None,
    };
    let options = EngineOptions {
        max_context_tokens: context_tokens(args.route),
        prefill_chunk_tokens: args.prefill_chunk,
        kv_format: args.kv,
        decode_lanes: args.lanes,
        expert_cache_bytes: args.expert_cache_gib << 30,
        // The prompt route runs no round; the writing routes run the served ones.
        capture_graphs: args.route != Route::Prompt,
        speculation,
        dense_six_bit: args.dense_six_bit,
        prefill_dense_activations: args.prefill_dense_activations,
        ..EngineOptions::default()
    };
    let began = Instant::now();
    let mut engine = FlashNextEngine::load_artifact(&artifact, options).unwrap_or_else(|e| panic!("load {}: {e}", artifact.display()));
    println!(
        "=== route {:?} kv {} prefill dense activations {} prefill chunk {} lanes {} drafts {} rows {} six-bit {} artifact {} loaded in {:.1} s",
        args.route,
        args.kv.as_str(),
        args.prefill_dense_activations,
        args.prefill_chunk,
        args.lanes,
        if args.route == Route::Verify { args.drafts } else { 0 },
        args.rows,
        args.dense_six_bit,
        artifact.display(),
        began.elapsed().as_secs_f64()
    );
    if args.route != Route::Prompt {
        let windows: Vec<String> = (1..=args.lanes as usize).map(|w| format!("{w}:{}", engine.forced_window(w))).collect();
        println!("=== window by width {}", windows.join(" "));
        // A verify load's round of all its lanes at window 0 would be a plain round.
        assert!(
            args.route != Route::Verify || engine.forced_window(args.lanes as usize) > 0,
            "--lanes {} at --rows {} verifies no draft (window 0): raise --rows",
            args.lanes,
            args.rows
        );
        let eager = eager_widths(&engine, args.route).unwrap_or_else(|e| panic!("{e}"));
        assert!(
            eager.is_empty(),
            "widths {eager:?} have no round graph ({:?}): an eager round is not the served one",
            engine.graph_error()
        );
    }
    if args.route == Route::Prompt {
        let fixture = Fixture::read(&references.join("g1_qwen4_35b_a3b.json")).unwrap_or_else(|e| panic!("{e}"));
        let agreement = g1::run(&mut Prompt(&mut engine), &fixture).unwrap_or_else(|e| panic!("{e}"));
        println!("RESULT agreement {:.4}", agreement.overall);
    }
    let mut all = KldReport::default();
    for set in &args.sets {
        let figures = match set.as_str() {
            "test2048" => &record.kld.quantized,
            "long8192" => &record.kld_long8192.q,
            other => panic!("--sets {other}: test2048 or long8192"),
        };
        let reference = ReferenceSet::read(&references.join(set)).unwrap_or_else(|e| panic!("{e}"));
        let started = Instant::now();
        let report = match args.route {
            Route::Prompt => run_set(&mut Prompt(&mut engine), &reference, None).map(|run| run.kld),
            Route::AfterPrompt => run_set_after_prompt(&mut Writing { engine: &engine, walk: None }, &reference),
            _ => run_set_writing(&mut Writing { engine: &engine, walk: None }, &reference),
        }
        .unwrap_or_else(|e| panic!("{e}"));
        print_report(set, &report, figures);
        println!("=== {set} in {:.1} s", started.elapsed().as_secs_f64());
        for (domain, d) in report.domains {
            all.domains.insert(format!("{set}/{domain}"), d);
        }
    }
    let pooled = all.pooled();
    println!("RESULT all positions {} kld {:.6} top1 {:.5}", pooled.positions, pooled.kld_top64, pooled.top1);
    println!("done in {:.1} s", began.elapsed().as_secs_f64());
}
