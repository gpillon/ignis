//! The verify round on Flash-Next's state (spec flash-next/07 phase C,
//! GitHub #307), proven with fake drafters on the real artifact before the
//! MTP head drafts.
//!
//! The load is `SpeculativeBackend::VerifyOnly` at 3 draft tokens and the
//! default's 8 rows: one lane verifies 3 drafts a round, three lanes 1.
//! Four drafters run the same prompts for the same number of tokens:
//! - **none** (every lane at extent 0): one committed token a round, through
//!   the verify pass's k + 1 columns;
//! - **reject** (a constant id no greedy step picks): every draft rejected;
//! - **random**: rejected at the first divergence, by chance accepted;
//! - **oracle** (none's own text): every draft accepted.
//!
//! A column's computation does not depend on what the other columns of its
//! round hold -- each op is row-independent at a fixed round shape -- so a
//! rejected column is a column never drafted: **reject and random commit
//! none's text bit for bit, and leave every lane's state as none leaves it**.
//! The state is probed where a later step reads it: one more token prefilled
//! at each lane's frontier, its logits compared bit for bit (KV and pooled
//! indexer blocks, the indexer tail, the GDN states and conv taps, the n-gram
//! conv, the hq residual window). Any component the commit restored wrongly
//! moves that row. The oracle commits several columns a round: in BF16 KV
//! the window's earlier columns are read exactly as the pages would hold
//! them, so it too commits none's text and state bit for bit; under
//! hq-e8-2b a column reads the window's own rows fresh where a later round
//! reads them back from the residual ring, so there it is held to the
//! near-tie rule instead.
//!
//! The MTP head's drafts obey the same rule: its alignment runs over all
//! k + 1 columns, the rejected ones included, and leaves rows in the head's
//! own section (its hq ring slots, its indexer tail) that its chain steps
//! past the frontier must not read, so none and reject leave the head
//! proposing the same drafts bit for bit, in both KV formats, on one lane
//! and on two.
//!
//! Spec-on against spec-off (one-token rounds, the plain decode graphs) is
//! held to the near-tie rule: the verify pass runs k + 1 columns per lane
//! through other kernel shapes (attention splits on Flash-Next, the indexer's
//! prefill scoring), so its logits differ by summation order.
//!
//! Past the default's 8 verify rows (GitHub #329 item 5, ADR 0056) the
//! linears and mixes take their tensor-core routes and the text is no longer
//! held to spec-off's: a budget's rounds are held instead to spec-off's
//! logits row by row on spec-off's own text (forced through every round, a
//! tolerance in BF16 ulps), to their own rows' picks (the commit, exact), to none's state
//! (exact), to themselves run to run, and to spec-off's mean log-probability
//! and a floor of the head's acceptance (`support/logit_drift.rs`).
//!
//! GitHub #831: on Qwen4-35B-A3B a lane's attention gives the same bits
//! whatever its round carries, up to the default's 8 rows, so a lane the
//! head's drafts leave alone in a narrower round than a draft-free run's
//! still commits none's text and leaves none's state; Flash-Next's attention
//! splits by the round's rows until #826.
//!
//! GitHub #838: on Qwen4-35B-A3B every row of a round of up to 8 rows has
//! the bits of spec-off's row at its text index: under hq-e8-2b a row reads
//! its round's earlier columns as the residual ring returns them to the
//! one-row call at its position, and its attention splits as one-row calls.
//! Teacher-forced, each compared row of the default's budget is held to
//! spec-off's bit for bit (short prompts and past the dense threshold).
//! GitHub #983: past 8 rows, with
//! the dense matrices in FP8, a round's dense products take all its rows in
//! one tensor-core launch, so there a row's bits are that route's: the same
//! at any column and any width past 8 rows, its one-row call's up to
//! summation order, and the state the round commits is that route's too. At
//! 16, 24 and 32 rows those rows are held by the budgets' rules above, and a
//! drafted run is held bit for bit to draft-free rounds only where each of
//! its tokens is written on the same side of 8 rows in both runs, elsewhere
//! to spec-off's text by the near-tie rule. A six-bit load's dense matrices
//! keep the launches of 8 past 8 rows, so there every row stays spec-off's
//! ([`wide_rounds_move_bits`]).
//!
//! GitHub #815: the fake drafters run on a DFlash2 load too, Qwen4-35B-A3B's
//! drafter proposing every round beside them, its proposals set aside for
//! theirs: their rules hold there, and the drafter's own state is held too --
//! none, reject and random leave it proposing the same drafts, bit for bit,
//! every round, as the commit appends a lane's committed columns alone. Its
//! own drafts keep the text as the MTP head's do, at one lane and at several
//! sharing the round's 8 verify rows (7, 3, 1 and 1 drafts at one to four
//! lanes); past four lanes its rounds are one-token rounds that still feed
//! its window, and the text is spec-off's under the near-tie rule there too.
//! Flash-Next has no DFlash2 drafter: those tests run on Qwen4-35B-A3B's
//! directory whatever `IGNIS_FLASH_NEXT_DIR` names ([`Qwen4Only`]), its
//! refusal by name being the configuration's and the drafter's file's.
//!
//! GitHub #829: on Qwen4-35B-A3B's draft vocabulary both drafters score the
//! list's and the context rows of the head alone and keep the text by the same
//! rules; their tokens a round with the list and without are printed.
//!
//! GitHub #880: `IGNIS_TEST_PREFILL_DENSE_ACTIVATIONS=fp8` loads every
//! engine of the suite with Qwen4-35B-A3B's prompt chunks on FP8 activations
//! (`model.prefill_dense_activations`), spec-off's and spec-on's alike: the
//! suite's rules held on a load with the option on. Unset, or `bf16`, the
//! served default. GitHub #942: `IGNIS_TEST_PREFILL_DENSE_FORMAT=int8` beside
//! it runs those chunks INT8 by INT8 instead (`model.prefill_dense_format`,
//! `auto` by the card, unset FP8 as before); it changes nothing while the
//! activations are BF16.
//!
//! GitHub #886: `IGNIS_TEST_SPEED_OPTIONS=on` loads every engine of the suite
//! as `--speed-options on` loads the model the directory holds: on
//! Qwen4-35B-A3B, each member of the speed options on (the prompt chunks on
//! FP8 activations, #880, and the dense matrices in six bits, #881), so one
//! run of the suite holds its rules on the whole group; on Flash-Next, which
//! takes none, nothing. `IGNIS_TEST_PREFILL_DENSE_ACTIVATIONS`, named, wins
//! over it for its option, as a named field wins over the switch. Unset, or
//! `off`, each option its own default. The members are the server's
//! (`crates/server/src/config/speed_options.rs`): one added there is added
//! here.
//!
//! GitHub #847: `IGNIS_TEST_QWEN4_EXPERTS=nvfp4` runs the whole suite on
//! Qwen4-35B-A3B's file whose routed experts are NVFP4, in
//! `ignis_core::flash_next::qwen4_nvfp4_dir`, its references in [`model_dir`],
//! with a cache of every expert: whatever `IGNIS_FLASH_NEXT_DIR` names, as
//! [`Qwen4Only`] does. A round's rows and spec-off's one row read the experts
//! through the same row route, with 16-bit activations, so the bit-for-bit
//! rules hold there as on the trellis file. The near-tie rule's arbiter reads
//! the route that computed the two picks ([`assert_near_tie`],
//! `support/logit_drift.rs`'s `near_tie_route`): where the prompt route reads
//! the experts with a round's 16-bit activations (trellis experts on the f16
//! prefill route, `IGNIS_MOE_PREFILL=f16`), its logits after the agreed text,
//! as before; where it reads them with fewer bits -- the NVFP4 file's 4-bit
//! activations, the trellis file's integer route with 8-bit weights and
//! activations, its default since GitHub #940 -- the writing route's, one
//! lane's one-token rounds with speculation off walked along the agreed text,
//! which
//! [`the_near_tie_rules_writing_route_reads_speculation_offs_own_rows`] and
//! [`on_a_dflash2_load_the_near_tie_rules_writing_route_reads_speculation_offs_own_rows`]
//! hold to spec-off's rows. Its DFlash2 drafter is a part of the file
//! (GitHub #851), so the DFlash2 tests run there too.
//!
//! Machine-local: the directory
//! `IGNIS_FLASH_NEXT_DIR` names (which may also name Qwen4-35B-A3B's directory: the
//! same program, held to the same rules, GitHub #806), and for the tests that
//! need Qwen4-35B-A3B (its DFlash2 drafter, its draft vocabulary, its rows) the
//! directory `IGNIS_QWEN4_DIR` names (GitHub #901). Explicit GPU profile
//! (ADR 0006): outside `IGNIS_GPU_PROFILE=1` a missing artifact or GPU is a
//! skip, under it a failure. Flash-Next needs ~38 GB of free RAM for the
//! pinned expert pool.

#![cfg(feature = "cuda")]

use std::path::PathBuf;

use ignis_artifact::packer::{QWEN4_35B_A3B_ARTIFACT_FILE_NAME, QWEN4_35B_A3B_NVFP4_ARTIFACT_FILE_NAME};
use ignis_artifact::machine_path;
use ignis_artifact::{flash_next, Reader};
use ignis_core::flash_next::{
    artifact_in, qwen4_test_artifact, qwen4_test_experts_nvfp4, qwen4_test_options, EngineOptions, FlashNextEngine,
    LaneRound, RoundLogits, SpeculativeRun,
};
use ignis_core::draft_vocab::DraftVocab;
use ignis_core::flash_next::writing::ForcedStep;
use ignis_core::gpu_profile;
use ignis_core::kv_format::KvFormat;
use ignis_core::prefill_attention::{PrefillDenseActivations, PrefillDenseFormat};
use ignis_core::speculation::{
    DraftLength, FlashNextSpeculation, RoundCosts, SpeculativeBackend, FLASH_NEXT_DEFAULT_DRAFT_TOKENS,
    FLASH_NEXT_DEFAULT_VERIFY_ROWS, MTP_CHAIN_STEP_COST_MILLI,
};
use ignis_core::step::SamplingParams;

#[path = "support/logit_drift.rs"]
mod logit_drift;

use logit_drift::{
    budget_acceptance_within_band, commit_follows_argmax, log_prob, near_tie_route, near_tie_row, prompt_experts,
    row_drift, CellAcceptance, Divergence, LaneCommit, RowDrift, ACCEPTANCE_BAND, HEAD_ACCEPTANCE_FLOOR,
    MEAN_LOG_PROB_NATS, PICK_GAP_ULPS, QWEN4_ISOLATED_ROWS, ROUTES_APART_NATS, TOLERANCE_ULPS,
};

const DRAFT_TOKENS: u32 = 3;
const TOKENS: usize = 40;
/// A draft no greedy step picks: the vocabulary's last id, a reserved token.
const REJECTED: u32 = 248_319;

/// The options every engine of the suite loads with beside its own: the
/// defaults, with the speed options on where `IGNIS_TEST_SPEED_OPTIONS` is
/// `on` and the model takes them (GitHub #886), and the prompt activations
/// `IGNIS_TEST_PREFILL_DENSE_ACTIVATIONS` names over them (GitHub #880).
fn base_options() -> EngineOptions {
    let switched = speed_options_on() && qwen4();
    let prefill_dense_activations = std::env::var("IGNIS_TEST_PREFILL_DENSE_ACTIVATIONS").map_or_else(
        |_| if switched { PrefillDenseActivations::Fp8 } else { PrefillDenseActivations::default() },
        |raw| PrefillDenseActivations::parse(&raw).unwrap_or_else(|e| panic!("IGNIS_TEST_PREFILL_DENSE_ACTIVATIONS: {e}")),
    );
    // GitHub #942: the format picks the route the activations turn on, as the config's pair does.
    let prefill_dense_activations = match std::env::var("IGNIS_TEST_PREFILL_DENSE_FORMAT") {
        Ok(raw) => prefill_dense_activations
            .in_format(PrefillDenseFormat::parse(&raw).unwrap_or_else(|e| panic!("IGNIS_TEST_PREFILL_DENSE_FORMAT: {e}"))),
        Err(_) => prefill_dense_activations,
    };
    qwen4_test_options(EngineOptions { prefill_dense_activations, dense_six_bit: switched, ..EngineOptions::default() })
}

/// GitHub #886: whether `IGNIS_TEST_SPEED_OPTIONS` turns the speed options
/// on: `on`, or `off` and unset, as `--speed-options` spells them.
fn speed_options_on() -> bool {
    match std::env::var("IGNIS_TEST_SPEED_OPTIONS") {
        Err(_) => false,
        Ok(raw) => match raw.as_str() {
            "on" => true,
            "off" => false,
            other => panic!("IGNIS_TEST_SPEED_OPTIONS: `{other}` is neither on nor off"),
        },
    }
}

thread_local! {
    /// Whether the running test holds a [`Qwen4Only`].
    static QWEN4_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// GitHub #901: held for the length of a test that needs Qwen4-35B-A3B (its
/// DFlash2 drafter, its draft vocabulary, its attention and verify rows):
/// [`model_dir`] is then the directory `IGNIS_QWEN4_DIR` names, which the
/// profile sets, so the test runs there whichever model `IGNIS_FLASH_NEXT_DIR`
/// names, and fails under the profile where it finds no such model. On
/// `IGNIS_FLASH_NEXT_DIR`'s directory, Flash-Next's in the profile, these
/// tests returned at once: passes that ran nothing.
struct Qwen4Only;

impl Qwen4Only {
    fn enter() -> Self {
        QWEN4_ONLY.set(true);
        Self
    }
}

impl Drop for Qwen4Only {
    fn drop(&mut self) {
        QWEN4_ONLY.set(false);
    }
}

/// The directory of the model the running test reads its references in:
/// Qwen4-35B-A3B's under a [`Qwen4Only`] or its NVFP4 file (GitHub #847),
/// else the one `IGNIS_FLASH_NEXT_DIR` names.
fn model_dir() -> PathBuf {
    if QWEN4_ONLY.get() || qwen4_test_experts_nvfp4() {
        ignis_core::flash_next::qwen4_dir()
    } else {
        machine_path("IGNIS_FLASH_NEXT_DIR")
    }
}

/// The main container the running test loads: the main container in
/// [`model_dir`], or Qwen4-35B-A3B's NVFP4 file (GitHub #847).
fn artifact_path() -> PathBuf {
    if qwen4_test_experts_nvfp4() { qwen4_test_artifact() } else { artifact_in(&model_dir()) }
}

/// [`artifact_path`], of either model Flash-Next's program runs, with its
/// MTP companion beside it when `mtp`; None with a skip.
fn artifact(mtp: bool) -> Option<PathBuf> {
    let path = artifact_path();
    if !path.exists() {
        gpu_profile::skip_or_fail(&format!("no artifact at {}", path.display()));
        return None;
    }
    if mtp {
        let main = Reader::open(&path).expect("open the artifact");
        let companion = flash_next::mtp::companion_path(&path, &main).expect("a model with an MTP head");
        if !companion.exists() {
            gpu_profile::skip_or_fail(&format!("no MTP companion at {}", companion.display()));
            return None;
        }
    }
    Some(path)
}

/// GitHub #815: the main container in [`model_dir`] with its DFlash2 drafter
/// beside it, or None: where the model has none (Flash-Next) or its drafter's
/// file is missing, a skip outside the profile and a failure under it (its
/// tests hold a [`Qwen4Only`], GitHub #901).
fn dflash2_artifact() -> Option<PathBuf> {
    let path = artifact(false)?;
    let main = Reader::open(&path).expect("open the artifact");
    let Ok(companion) = flash_next::dflash2::companion_path(&path, &main) else {
        gpu_profile::skip_or_fail(&format!("{} has no DFlash2 drafter", main.identity().model_id));
        return None;
    };
    if !companion.exists() {
        gpu_profile::skip_or_fail(&format!("no DFlash2 drafter at {}", companion.display()));
        return None;
    }
    Some(path)
}

/// A DFlash2 load of `decode_lanes` lanes at `draft_tokens` drafts and the
/// default's 8 verify rows, or None with a skip.
fn dflash2_engine(kv_format: KvFormat, draft_tokens: u32, decode_lanes: u32) -> Option<FlashNextEngine> {
    dflash2_engine_rows(kv_format, draft_tokens, decode_lanes, 0)
}

/// [`dflash2_engine`] at a row budget of `rows` (0: the default's 8).
fn dflash2_engine_rows(kv_format: KvFormat, draft_tokens: u32, decode_lanes: u32, rows: u32) -> Option<FlashNextEngine> {
    let path = dflash2_artifact()?;
    let speculation = FlashNextSpeculation::new(SpeculativeBackend::Dflash2, draft_tokens, rows).expect("valid");
    let options = EngineOptions {
        max_context_tokens: 8192,
        kv_format,
        decode_lanes,
        speculation: Some(speculation),
        ..base_options()
    };
    match FlashNextEngine::load_artifact(&path, options) {
        Ok(engine) => Some(engine),
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("load Qwen4-35B-A3B with its DFlash2 drafter: {e}"));
            None
        }
    }
}

fn engine(kv_format: KvFormat) -> Option<FlashNextEngine> {
    engine_with(kv_format, SpeculativeBackend::VerifyOnly)
}

fn engine_with(kv_format: KvFormat, backend: SpeculativeBackend) -> Option<FlashNextEngine> {
    engine_with_context(kv_format, backend, 8192)
}

fn engine_with_context(kv_format: KvFormat, backend: SpeculativeBackend, max_context_tokens: u32) -> Option<FlashNextEngine> {
    let path = artifact(backend == SpeculativeBackend::Mtp)?;
    let speculation = FlashNextSpeculation::new(backend, DRAFT_TOKENS, 0).expect("valid");
    let options =
        EngineOptions { max_context_tokens, kv_format, speculation: Some(speculation), ..base_options() };
    match FlashNextEngine::load_artifact(&path, options) {
        Ok(engine) => Some(engine),
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("load the Flash-Next engine: {e}"));
            None
        }
    }
}

/// Every width's bit: at `DRAFT_TOKENS` under the default 8-row budget each
/// width of the default lanes drafts at least one token, so each captures
/// its verify pass and commit graphs.
fn every_width_verifies() -> u32 {
    (1u32 << ignis_core::flash_next::DEFAULT_DECODE_LANES) - 1
}

/// The first `len` tokens of reference set `set` (real text), or None with a
/// skip.
fn reference(set: &str, len: usize) -> Option<Vec<u32>> {
    let path = model_dir().join("references").join(set).join("tokens.u32");
    let Ok(bytes) = std::fs::read(&path) else {
        gpu_profile::skip_or_fail(&format!("no reference tokens at {}", path.display()));
        return None;
    };
    let tokens: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    Some(tokens.get(..len).expect("the reference set holds the prompt").to_vec())
}

/// `len` tokens of window `window` of the test2048 reference set (windows
/// 2,048 apart), or None with a skip.
fn test2048_window(window: usize, len: usize) -> Option<Vec<u32>> {
    let set = reference("test2048", (window + 1) * 2048)?;
    Some(set[window * 2048..window * 2048 + len].to_vec())
}

/// The converter's G1 prompts (real text), or None with a skip.
fn g1_prompts() -> Option<Vec<Vec<u32>>> {
    let refs = model_dir().join("references");
    let Some(text) =
        ["g1_flash_next.json", "g1_qwen4_35b_a3b.json"].iter().find_map(|name| std::fs::read_to_string(refs.join(name)).ok())
    else {
        gpu_profile::skip_or_fail(&format!("no G1 references in {}", refs.display()));
        return None;
    };
    let g1: serde_json::Value = serde_json::from_str(&text).expect("the G1 references parse");
    Some(
        g1["prompts"]
            .as_array()
            .expect("prompts")
            .iter()
            .map(|p| {
                p["prompt_token_ids"].as_array().expect("ids").iter().map(|x| x.as_u64().expect("an id") as u32).collect()
            })
            .collect(),
    )
}

/// A prompt past the dense threshold (2051 visible tokens), so every column
/// attends through the indexer's sparse selection: the G1 prompts and their
/// reference continuations, repeated.
fn long_prompt(prompts: &[Vec<u32>]) -> Vec<u32> {
    let mut out = Vec::new();
    while out.len() < 2600 {
        for p in prompts {
            out.extend_from_slice(p);
        }
    }
    out.truncate(2600);
    out
}

/// What one drafter's run left: each lane's tokens, its rounds and their
/// windows, the head's drafts each round made, and the probe row after them.
struct Outcome {
    tokens: Vec<Vec<u32>>,
    rounds: Vec<Vec<LaneRound>>,
    windows: Vec<u32>,
    head_drafts: Vec<Vec<Vec<u32>>>,
    probes: Vec<Vec<f32>>,
}

fn run(engine: &FlashNextEngine, prompts: &[Vec<u32>], drafter: Option<&mut dyn FnMut(usize, &[u32], u32) -> Vec<u32>>) -> Outcome {
    run_with(engine, prompts, drafter, None)
}

/// [`run`], every round's logits handed to `on_round`.
fn run_with(
    engine: &FlashNextEngine,
    prompts: &[Vec<u32>],
    drafter: Option<&mut dyn FnMut(usize, &[u32], u32) -> Vec<u32>>,
    on_round: Option<&mut dyn FnMut(RoundLogits<'_>)>,
) -> Outcome {
    let run = engine
        .generate_speculative_with_logits(prompts, TOKENS, drafter, on_round)
        .unwrap_or_else(|e| panic!("generate_speculative on {} lanes: {e}", prompts.len()));
    outcome_of(engine, run)
}

/// GitHub #983: [`run`] with no drafts, every round at the window `shape`
/// names for it, given each running lane's tokens so far
/// (`generate_speculative_shaped`): draft-free rounds of another run's
/// shapes.
fn run_shaped(engine: &FlashNextEngine, prompts: &[Vec<u32>], shape: &mut dyn FnMut(&[usize]) -> u32) -> Outcome {
    let run = engine
        .generate_speculative_shaped(prompts, TOKENS, Some(&mut |_, _, _| Vec::new()), shape)
        .unwrap_or_else(|e| panic!("generate_speculative_shaped on {} lanes: {e}", prompts.len()));
    outcome_of(engine, run)
}

/// What `run` left, each lane's probe row taken after it.
fn outcome_of(engine: &FlashNextEngine, mut run: SpeculativeRun<'_>) -> Outcome {
    let mut probes = Vec::new();
    for (seq, context) in run.sequences.iter_mut().zip(run.contexts.iter_mut()) {
        probes.push(engine.probe_logits(seq, context).unwrap_or_else(|e| panic!("probe: {e}")));
    }
    Outcome { tokens: run.tokens, rounds: run.rounds, windows: run.windows, head_drafts: run.head_drafts, probes }
}

fn same_bits(a: &[f32], b: &[f32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
}

/// How far apart, in BF16 ulps, the arbiter's route ([`assert_near_tie`]) may
/// rate the two picks at which a free-running text parts from its reference.
/// One on Flash-Next. On
/// Qwen4-35B-A3B a text parted at three (GitHub #806, 2026-12-05), where its
/// rounds' logits sat a median of 7-10 ulps from speculation off's, as
/// Flash-Next's do (since GitHub #838 none within 8 rows, every row
/// speculation off's; past them GitHub #983's one-launch dense products move
/// a row's last bits again): its picks are held to [`PICK_GAP_ULPS`], the
/// near tie ADR 0056 measured for a moved pick.
fn near_tie_ulps() -> f32 {
    if qwen4() { PICK_GAP_ULPS } else { 1.0 }
}

/// Whether [`artifact_path`] is Qwen4-35B-A3B rather than Flash-Next.
fn qwen4() -> bool {
    artifact_path()
        .file_name()
        .is_some_and(|f| f == QWEN4_35B_A3B_ARTIFACT_FILE_NAME || f == QWEN4_35B_A3B_NVFP4_ARTIFACT_FILE_NAME)
}

/// GitHub #983: whether a Qwen4-35B-A3B round past 8 rows on `engine` may
/// give a row other bits than a round within 8: its dense matrices in FP8,
/// whose products past 8 rows take all the round's rows in one launch. In six bits (GitHub #881) they keep the launches of 8 on every
/// card, and every row has spec-off's bits at any width.
fn wide_rounds_move_bits(engine: &FlashNextEngine) -> bool {
    !engine.options().dense_six_bit
}

/// Whether a round of `rows` rows (its lanes x its columns) is past the
/// decode route's 8.
fn past_eight_rows(rows: usize) -> bool {
    rows > FLASH_NEXT_DEFAULT_VERIFY_ROWS as usize
}

/// `on` against `off`, lane by lane: identical, or identical up to a first
/// divergence where the logits after the agreed text put the two picks within
/// [`near_tie_ulps`], or side with `on` (the reference's own decode drifted).
/// The logits are the route's that computed the picks (`near_tie_route`):
/// the prompt route's, the text prefilled afresh, where it reads the experts
/// with a round's 16-bit activations (trellis experts on the f16 prefill
/// route); past the first token where it reads them with fewer bits (NVFP4
/// experts' 4-bit activations, the trellis experts' integer route, GitHub
/// #940), the writing route's (`FlashNextEngine::writing_logits`). The writing
/// route is spec-off's own row, so it never sides with `on`
/// (`Divergence::judge`). Returns a line per divergence; panics on a
/// divergence that route lays at `on`'s door.
fn assert_near_tie(engine: &mut FlashNextEngine, prompts: &[Vec<u32>], off: &[Vec<u32>], on: &[Vec<u32>], what: &str) -> Vec<String> {
    let mut report = Vec::new();
    for (lane, ((prompt, a), b)) in prompts.iter().zip(off).zip(on).enumerate() {
        let Some(at) = a.iter().zip(b).position(|(x, y)| x != y) else {
            assert_eq!(a.len(), b.len(), "{what} lane {lane}: lengths");
            continue;
        };
        let route = near_tie_route(prompt_experts(engine), at);
        let d = Divergence::of(&near_tie_row(engine, route, prompt, &a[..at]), a[at], b[at]);
        let line = format!(
            "{what} lane {lane}: diverges at {at}: off {} on {} ({} pick {}), gap off - on = {} (ulp {})",
            a[at],
            b[at],
            route.name(),
            d.top,
            d.gap,
            d.ulp
        );
        println!("{line}");
        if let Err(why) = d.judge(route, near_tie_ulps()) {
            panic!("{line}: {why}");
        }
        report.push(line);
    }
    report
}

/// GitHub #847: the near-tie rule's writing route
/// (`FlashNextEngine::writing_logits`, [`assert_near_tie`] on the NVFP4
/// file) reads, after spec-off's own text, spec-off's own rows bit for bit:
/// one lane's one-token rounds, its draws pinned along the text, are the
/// rounds spec-off ran, on a load with a drafter, in both KV formats, dense
/// and past the dense threshold. Pinned off that text it walks the text it
/// is given: a reserved token at one position, and the row after it is
/// another. Qwen4-35B-A3B, the trellis file or the NVFP4 one
/// (`IGNIS_TEST_QWEN4_EXPERTS`): a card and the real model, which CI has not.
#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifact and its MTP head"]
fn the_near_tie_rules_writing_route_reads_speculation_offs_own_rows() {
    let _qwen4 = Qwen4Only::enter();
    let Some(g1) = g1_prompts() else { return };
    let long = long_prompt(&g1);
    for kv_format in [KvFormat::Bf16, KvFormat::HqE8_2b] {
        let Some(mut engine) = engine_with(kv_format, SpeculativeBackend::Mtp) else { return };
        let prompts = [(&g1[0], format!("{kv_format:?} dense")), (&long, format!("{kv_format:?} sparse"))];
        writing_route_reads_spec_off(&mut engine, &prompts);
        drop(engine);
    }
}

/// GitHub #847: [`the_near_tie_rules_writing_route_reads_speculation_offs_own_rows`]
/// on a DFlash2 load, whose one-token rounds also feed the drafter's window,
/// under hq-e8-2b: the near-tie rule's writing route on the DFlash2 tests'
/// loads. Qwen4-35B-A3B with its DFlash2 drafter, the trellis file or the
/// NVFP4 one (`IGNIS_TEST_QWEN4_EXPERTS`): a card and the real model, which
/// CI has not.
#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifact and its DFlash2 drafter"]
fn on_a_dflash2_load_the_near_tie_rules_writing_route_reads_speculation_offs_own_rows() {
    let _qwen4 = Qwen4Only::enter();
    let Some(g1) = g1_prompts() else { return };
    let long = long_prompt(&g1);
    let lanes = ignis_core::flash_next::DEFAULT_DECODE_LANES;
    let Some(mut engine) = dflash2_engine(KvFormat::HqE8_2b, DRAFT_TOKENS, lanes) else { return };
    let prompts = [(&g1[0], "HqE8_2b DFlash2 dense".to_owned()), (&long, "HqE8_2b DFlash2 sparse".to_owned())];
    writing_route_reads_spec_off(&mut engine, &prompts);
}

/// The writing route's row against spec-off's own, one prompt at a time on
/// one lane: after 1, half and all but one of [`TOKENS`] of spec-off's text
/// bit for bit, and after a text pinned through a reserved token another.
fn writing_route_reads_spec_off(engine: &mut FlashNextEngine, prompts: &[(&Vec<u32>, String)]) {
    for (prompt, what) in prompts {
        let mut rows: Vec<Vec<u16>> = Vec::with_capacity(TOKENS);
        let off = engine
            .generate_with_logits(std::slice::from_ref(*prompt), TOKENS, &mut |round| rows.push(round.rows.to_vec()))
            .unwrap_or_else(|e| panic!("{what}: spec-off generate: {e}"));
        let off = &off[0];
        for at in [1, TOKENS / 2, TOKENS - 1] {
            let walked = engine.writing_logits(prompt, &off[..at]).unwrap_or_else(|e| panic!("{what}: walk {at}: {e}"));
            let row: Vec<f32> = rows[at - 1].iter().map(|&bits| logit_drift::bf16(bits)).collect();
            assert_eq!(same_bits(&walked, &row), 0, "{what}: the writing route's row after {at} tokens is not spec-off's");
        }
        let mut other = off[..TOKENS / 2].to_vec();
        other[2] = REJECTED;
        let walked = engine.writing_logits(prompt, &other).unwrap_or_else(|e| panic!("{what}: walk off the text: {e}"));
        let row: Vec<f32> = rows[TOKENS / 2 - 1].iter().map(|&bits| logit_drift::bf16(bits)).collect();
        assert_ne!(same_bits(&walked, &row), 0, "{what}: a walk through a reserved token read spec-off's row");
        println!("{what}: the writing route read spec-off's rows after 1, {} and {} tokens", TOKENS / 2, TOKENS - 1);
    }
}

/// Every drafter on one set of prompts, in one KV format.
fn exercise(engine: &mut FlashNextEngine, kv_format: KvFormat, prompts: &[Vec<u32>], what: &str) {
    let lanes = prompts.len() as u32;
    let window = engine.options().speculation.expect("speculation").window(lanes);
    assert!(window > 0, "{what}: a width that verifies");
    let none = run(engine, prompts, Some(&mut |_, _, _| Vec::new()));
    for round in &none.rounds {
        assert!(round.iter().all(|l| l.extent == 0 && l.committed == 1), "{what}: none committed a draft");
    }
    let reject = run(engine, prompts, Some(&mut |_, _, w| vec![REJECTED; w as usize]));
    let mut seed = 0x9e37_79b9_u32;
    let random = run(
        engine,
        prompts,
        Some(&mut |_, _, w| {
            (0..w)
                .map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    1000 + seed % 60_000
                })
                .collect()
        }),
    );
    let reference = none.tokens.clone();
    let oracle = run(
        engine,
        prompts,
        Some(&mut |lane, emitted, w| {
            let next = emitted.len() + 1;
            reference[lane][next.min(TOKENS)..(next + w as usize).min(TOKENS)].to_vec()
        }),
    );

    for (name, outcome) in [("reject", &reject), ("random", &random)] {
        assert_eq!(outcome.tokens, none.tokens, "{what}: the {name} drafter committed other text than none");
        for (lane, (p, q)) in outcome.probes.iter().zip(&none.probes).enumerate() {
            assert_eq!(same_bits(p, q), 0, "{what}: lane {lane}'s state after the {name} drafter's rounds is not none's");
        }
        // GitHub #815: and the load's own drafter's state (none on the verify substrate alone): a
        // DFlash2 load's drafter proposes beside the fake drafter every round, from a window the
        // commit fed with the committed columns alone.
        assert_eq!(outcome.head_drafts, none.head_drafts, "{what}: the load's drafter proposed otherwise after the {name} drafter's rounds");
    }
    let drafted: u32 = reject.rounds.iter().flatten().map(|l| l.extent).sum();
    assert!(drafted > 0, "{what}: the reject drafter's drafts were never verified");
    assert!(reject.rounds.iter().flatten().all(|l| l.committed == 1), "{what}: a rejected draft was committed");

    // The oracle's drafts are none's text: every one is accepted while the
    // oracle's own text is none's.
    let accepted: u32 = oracle.rounds.iter().flatten().map(|l| l.committed - 1).sum();
    let proposed: u32 = oracle.rounds.iter().flatten().map(|l| l.extent).sum();
    println!(
        "{what} ({kv_format:?}): oracle {} rounds for {} tokens per lane, {accepted}/{proposed} drafts accepted",
        oracle.rounds.len(),
        TOKENS
    );
    if kv_format == KvFormat::Bf16 {
        assert_eq!(accepted, proposed, "{what}: an oracle draft was rejected");
        assert_eq!(oracle.tokens, none.tokens, "{what}: the oracle committed other text than none");
        for (lane, (p, q)) in oracle.probes.iter().zip(&none.probes).enumerate() {
            assert_eq!(same_bits(p, q), 0, "{what}: lane {lane}'s state after the oracle's rounds is not none's");
        }
    } else {
        assert_near_tie(engine, prompts, &none.tokens, &oracle.tokens, &format!("{what} oracle vs none"));
    }

    // Spec-on (the verify round) against spec-off (one-token rounds).
    let off = engine.generate(prompts, TOKENS).unwrap_or_else(|e| panic!("{what}: spec-off generate: {e}"));
    assert_near_tie(engine, prompts, &off, &none.tokens, &format!("{what} spec-on vs spec-off"));
}

#[test]
#[ignore = "GPU profile only: the real Flash-Next artifact"]
fn a_rejected_draft_is_a_draft_never_made_on_every_state_component() {
    let Some(g1) = g1_prompts() else { return };
    let long = long_prompt(&g1);
    for kv_format in [KvFormat::Bf16, KvFormat::HqE8_2b] {
        let Some(mut engine) = engine(kv_format) else { return };
        assert_ne!(engine.graphs_ready(), 0, "{kv_format:?}: no round graph captured: {:?}", engine.graph_error());
        assert_eq!(
            engine.verify_graphs_ready(),
            Ok(every_width_verifies()),
            "{kv_format:?}: a verify graph did not capture: {:?}",
            engine.graph_error()
        );
        exercise(&mut engine, kv_format, &g1[..1], &format!("{kv_format:?} one lane, dense"));
        exercise(&mut engine, kv_format, &g1[..3], &format!("{kv_format:?} three lanes, dense"));
        exercise(&mut engine, kv_format, std::slice::from_ref(&long), &format!("{kv_format:?} one lane, sparse"));
        drop(engine);
    }
}

/// GitHub #815: the fake drafters on a DFlash2 load, Qwen4-35B-A3B's drafter
/// proposing beside them every round: their rules hold, and the drafter is
/// left proposing what it proposes after none's rounds.
#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifact and its DFlash2 drafter"]
fn on_a_dflash2_load_a_rejected_draft_is_a_draft_never_made_and_leaves_the_drafter_as_none_does() {
    let _qwen4 = Qwen4Only::enter();
    let Some(g1) = g1_prompts() else { return };
    let long = long_prompt(&g1);
    for kv_format in [KvFormat::Bf16, KvFormat::HqE8_2b] {
        let Some(mut engine) = dflash2_engine(kv_format, DRAFT_TOKENS, ignis_core::flash_next::DEFAULT_DECODE_LANES)
        else {
            return;
        };
        assert_eq!(
            engine.verify_graphs_ready(),
            Ok(every_width_verifies()),
            "{kv_format:?}: a DFlash2 verify graph did not capture: {:?}",
            engine.graph_error()
        );
        exercise(&mut engine, kv_format, &g1[..1], &format!("{kv_format:?} DFlash2 one lane, dense"));
        exercise(&mut engine, kv_format, &g1[..3], &format!("{kv_format:?} DFlash2 three lanes, dense"));
        exercise(&mut engine, kv_format, std::slice::from_ref(&long), &format!("{kv_format:?} DFlash2 one lane, sparse"));
        drop(engine);
    }
}

/// GitHub #815: Qwen4-35B-A3B's DFlash2 drafter drafts every round, and the
/// verify round keeps the text, as the MTP head's drafts do: bit for bit what
/// the same load commits without drafts in BF16 KV, up to the near-tie rule
/// under hq-e8-2b and against spec-off. At its 7 drafts a lane, one to four
/// lanes share the round's 8 verify rows (7, 3, 1 and 1 drafts each); the
/// load's eight lanes run five at once in one-token rounds, which still feed
/// the window, and the text is spec-off's there too. Prints each draft
/// position's acceptance.
#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifact and its DFlash2 drafter"]
fn the_dflash2_drafter_drafts_and_the_text_is_kept_as_lanes_share_the_verify_rows() {
    let _qwen4 = Qwen4Only::enter();
    const DRAFTS: u32 = 7;
    let (Some(g1), Some(eight)) = (g1_prompts(), eight_prompts()) else { return };
    let long = long_prompt(&g1);
    for kv_format in [KvFormat::Bf16, KvFormat::HqE8_2b] {
        let Some(mut engine) = dflash2_engine(kv_format, DRAFTS, 8) else { return };
        // GitHub #829: every round at the width's window here; the draft length's own test is below.
        engine.set_draft_length(DraftLength::new(0));
        let speculation = engine.options().speculation.expect("speculation");
        assert_eq!((1..=8).map(|w| speculation.window(w)).collect::<Vec<_>>(), [7, 3, 1, 1, 0, 0, 0, 0]);
        assert_eq!(engine.verify_graphs_ready(), Ok(0b1111), "{kv_format:?}: {:?}", engine.graph_error());
        for (prompts, what) in [
            (g1[..1].to_vec(), format!("{kv_format:?} DFlash2 one lane, dense")),
            (g1[..2].to_vec(), format!("{kv_format:?} DFlash2 two lanes, dense")),
            (g1[..4].to_vec(), format!("{kv_format:?} DFlash2 four lanes, dense")),
            (vec![long.clone()], format!("{kv_format:?} DFlash2 one lane, sparse")),
            (eight[..5].to_vec(), format!("{kv_format:?} DFlash2 five lanes, stepping aside")),
        ] {
            let none = run(&engine, &prompts, Some(&mut |_, _, _| Vec::new()));
            let own = run(&engine, &prompts, None);
            // The round's window as it starts; lanes that finish first leave the rest a wider one.
            let window = speculation.window(prompts.len() as u32);
            let mut at = vec![(0u32, 0u32); DRAFTS as usize];
            for lane in own.rounds.iter().flatten() {
                let accepted = lane.committed - 1;
                for j in 0..lane.extent.min(accepted + 1) {
                    at[j as usize].1 += 1;
                    if j < accepted {
                        at[j as usize].0 += 1;
                    }
                }
            }
            let tokens: u32 = own.rounds.iter().flatten().map(|l| l.committed).sum();
            println!(
                "{what}: {} rounds for {tokens} tokens, acceptance per position (accepted/reached) {at:?}",
                own.rounds.len()
            );
            if window == 0 {
                assert!(own.rounds.iter().flatten().all(|l| l.extent == 0 && l.committed == 1), "{what}: drafted past the rows");
            } else {
                assert!(at[0].0 > 0, "{what}: the drafter's first drafts were never accepted: {at:?}");
            }
            if kv_format == KvFormat::Bf16 {
                assert_eq!(own.tokens, none.tokens, "{what}: the drafter's drafts changed the committed text");
                for (lane, (p, q)) in own.probes.iter().zip(&none.probes).enumerate() {
                    assert_eq!(same_bits(p, q), 0, "{what}: lane {lane}'s state after the drafter's rounds is not none's");
                }
            } else {
                assert_near_tie(&mut engine, &prompts, &none.tokens, &own.tokens, &format!("{what} drafter vs none"));
            }
            let off = engine.generate(&prompts, TOKENS).unwrap_or_else(|e| panic!("{what}: spec-off generate: {e}"));
            assert_near_tie(&mut engine, &prompts, &off, &own.tokens, &format!("{what} spec-on vs spec-off"));
        }
        drop(engine);
    }
}

/// GitHub #829: a DFlash2 round at each narrower window a lane's draft
/// length runs it at keeps the state ADR 0056 keeps at every width: one
/// lane's rounds with the drafter's drafts commit, bit for bit in BF16 KV, the
/// text and leave the state the same load's rounds with no drafts do, at
/// windows 1 to 6, every shape the rule runs beside the whole window the test
/// above holds. Across widths the rule's text is held below to the near-tie
/// rule (a round's width was ADR 0056's numerical class until GitHub #838,
/// since which a row has its one-row call's bits at any width within 8 rows,
/// this load's budget). Two lanes at windows 1 and 2, which only
/// a row budget of 4 or 6 runs (the rule keeps two lanes at the width's
/// window), are printed, not held: where their text or state parts from
/// none's, the fault #829 found three lanes to show at their window (held
/// since #871 by the draft length's test across lanes), as `FAULT`.
#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifact and its DFlash2 drafter"]
fn at_a_narrower_window_a_dflash2_round_keeps_the_text_and_the_state_of_one_with_no_drafts() {
    let _qwen4 = Qwen4Only::enter();
    let Some(g1) = g1_prompts() else { return };
    for window in 1..=6 {
        let Some(mut engine) = dflash2_engine(KvFormat::Bf16, window, 2) else { return };
        engine.set_draft_length(DraftLength::new(0));
        let lanes: &[usize] = if window <= 2 { &[1, 2] } else { &[1] };
        for &count in lanes {
            let prompts = g1[..count].to_vec();
            let what = format!("window {window}, {count} lane(s)");
            let none = run(&engine, &prompts, Some(&mut |_, _, _| Vec::new()));
            let own = run(&engine, &prompts, None);
            let drafted = own.rounds.iter().flatten().filter(|l| l.extent > 0).count();
            println!("{what}: {} rounds, {drafted} lane rounds with drafts", own.rounds.len());
            assert!(drafted > 0, "{what}: the drafter drafted");
            if count > 1 {
                for (lane, ((a, b), (p, q))) in own.tokens.iter().zip(&none.tokens).zip(own.probes.iter().zip(&none.probes)).enumerate() {
                    let (at, moved) = (a.iter().zip(b).position(|(x, y)| x != y), same_bits(p, q));
                    if at.is_some() || moved != 0 {
                        println!("FAULT {what}: lane {lane} parts from none's text at {at:?}, its state by {moved} logits");
                    }
                }
                continue;
            }
            assert_eq!(own.tokens, none.tokens, "{what}: the drafter's drafts changed the committed text");
            assert_eq!(same_bits(&own.probes[0], &none.probes[0]), 0, "{what}: the state after the drafts is not none's");
        }
        drop(engine);
    }
}

/// GitHub #829: a DFlash2 lane alone verifies the drafts its draft length
/// rule chooses of the drafter's block, the round at that length, on graphs
/// captured at every window. The text is the model's: up to the near-tie rule
/// the text every round verifying the whole window writes, and spec-off's, in
/// BF16 KV and under hq-e8-2b; the same text and state on a second run (no
/// clock is read). At one lane the rule verifies fewer drafts a round than the
/// window, and the drafts each round handed on are the drafter's, each with
/// the chance it stated, in (0, 1]. GitHub #834: two to four lanes are
/// allotted one window by all their chances, within the width's (3 drafts at
/// two lanes, where the rule verifies fewer too, 1 at three and four, where
/// it can only keep it); their text too is held to the near-tie rule. Prints
/// the tokens a round and the drafts verified a round both ways.
#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifact and its DFlash2 drafter"]
fn the_draft_length_rule_verifies_the_drafts_that_pay_and_keeps_the_text() {
    let _qwen4 = Qwen4Only::enter();
    const WRITTEN: usize = 160;
    let (Some(g1), Some(eight)) = (g1_prompts(), eight_prompts()) else { return };
    for kv_format in [KvFormat::Bf16, KvFormat::HqE8_2b] {
        let Some(mut engine) = dflash2_engine(kv_format, 7, 4) else { return };
        assert_eq!(engine.verify_graphs_ready(), Ok(0b1111), "{kv_format:?}: every window of every width: {:?}", engine.graph_error());
        for (prompts, what) in [
            (g1[..1].to_vec(), format!("{kv_format:?} one lane")),
            (vec![eight[4].clone()], format!("{kv_format:?} one lane, a reference window")),
            (g1[..2].to_vec(), format!("{kv_format:?} two lanes")),
            (eight[2..5].to_vec(), format!("{kv_format:?} three lanes")),
            (g1[..4].to_vec(), format!("{kv_format:?} four lanes")),
        ] {
            let mut written = |draft_length: DraftLength| {
                engine.set_draft_length(draft_length);
                let mut run = engine
                    .generate_speculative(&prompts, WRITTEN, None)
                    .unwrap_or_else(|e| panic!("{what}: generate_speculative: {e}"));
                let mut probes = Vec::new();
                for (seq, context) in run.sequences.iter_mut().zip(run.contexts.iter_mut()) {
                    probes.push(engine.probe_logits(seq, context).unwrap_or_else(|e| panic!("{what}: probe: {e}")));
                }
                let drafted: Vec<&LaneRound> = run.rounds.iter().flatten().filter(|l| l.extent > 0).collect();
                let verified = drafted.iter().map(|l| l.extent).sum::<u32>() as f64 / drafted.len().max(1) as f64;
                let rounds = run.rounds.len();
                let handed = run.head_drafts.iter().flatten().zip(run.head_chances.iter().flatten());
                for (drafts, chances) in handed {
                    assert_eq!(drafts.len(), chances.len(), "{what}: a chance for every draft handed on");
                    assert!(chances.iter().all(|&c| c > 0.0 && c <= 1.0), "{what}: chances in (0, 1]: {chances:?}");
                }
                (run.tokens.clone(), probes, rounds, verified)
            };
            let (whole, _, whole_rounds, whole_verified) = written(DraftLength::new(0));
            let (chosen, chosen_probes, chosen_rounds, chosen_verified) = written(DraftLength::default());
            let (again, again_probes, _, _) = written(DraftLength::default());
            let (whole_tokens, chosen_tokens): (usize, usize) =
                (whole.iter().map(Vec::len).sum(), chosen.iter().map(Vec::len).sum());
            println!(
                "{what}: whole window {:.2} tokens a round, {whole_verified:.2} drafts verified a round; the rule {:.2} and {chosen_verified:.2}",
                whole_tokens as f64 / whole_rounds as f64,
                chosen_tokens as f64 / chosen_rounds as f64
            );
            if prompts.len() <= 2 {
                assert!(chosen_verified < whole_verified, "{what}: the rule verified no fewer drafts a round ({chosen_verified:.2})");
            }
            assert_eq!(again, chosen, "{what}: the rule's text again");
            for (lane, (p, q)) in again_probes.iter().zip(&chosen_probes).enumerate() {
                assert_eq!(same_bits(p, q), 0, "{what}: lane {lane}'s state after the rule's rounds, again");
            }
            assert_near_tie(&mut engine, &prompts, &whole, &chosen, &format!("{what} the rule vs the whole window"));
            let off = engine.generate(&prompts, WRITTEN).unwrap_or_else(|e| panic!("{what}: spec-off generate: {e}"));
            assert_near_tie(&mut engine, &prompts, &off, &chosen, &format!("{what} the rule vs spec-off"));
        }
        drop(engine);
    }
}

/// GitHub #834: the draft length across lanes keeps ADR 0056's state. Its
/// rounds run at the windows their lanes' chances choose, and the rows a
/// round carries moved a lane's attention in its last bits until GitHub #831,
/// and past 8 rows move its dense products' since GitHub #983, so
/// a drafted run's state is held, bit for bit in BF16 KV, to draft-free
/// rounds of the same shapes: the same prompt on every lane keeps the lanes
/// together, so each token is written by a round of one width and one
/// window, and a run with no drafts whose rounds take those windows
/// (`generate_speculative_shaped`) commits the rule's text and leaves its
/// state. At the default 8 rows (two lanes: windows 1 to 3; three: 1) and at 16, where
/// the width's windows are 7, 4 and 3 at two to four lanes and the rule's stay
/// within the decode route's 8 rows (up to 3, 1 and 1); where the width's
/// window is wider than 1, the rule must verify drafts at a narrower window
/// than the width's at least once. Against draft-free rounds at the width's
/// window the shapes differ: where both runs' rounds lie on one side of 8
/// rows, the same, they move no row (#831 within them, #983 past them), and
/// what parts there, `DRIFT`, fails the test too (GitHub #871); where they lie
/// on both sides (at 16 rows the width's windows are past 8 and the rule's
/// within them, or on both sides at the measured rounds), each run's text is
/// held to spec-off's by the near-tie rule and the state to nothing (on a
/// six-bit load, [`wide_rounds_move_bits`], bit for bit still). GitHub #829's case
/// (#871): three lanes at the default 8 rows, whose width's window, 1, is the
/// rule's too: of one prompt, held as above; of three prompts, whose lanes
/// finish apart and leave the rest in rounds of fewer lanes, held to the
/// draft-free rounds at the width's window, bit for bit. GitHub #890: at 16
/// rows again with the rule priced at the RTX 5090's measured rounds
/// (`RoundCosts`), whose rounds go past 8 rows at windows narrower than the
/// width's where their drafts pay for it, held the same ways.
#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifact and its DFlash2 drafter"]
fn across_lanes_the_draft_length_leaves_the_state_draft_free_rounds_of_its_shapes_leave() {
    let _qwen4 = Qwen4Only::enter();
    const WRITTEN: usize = 160;
    let Some(g1) = g1_prompts() else { return };
    let mut drift = Vec::new();
    for (rows, measured) in [(0u32, false), (16, false), (16, true)] {
        let Some(mut engine) = dflash2_engine_rows(KvFormat::Bf16, 7, 4, rows) else { break };
        if measured {
            engine.set_draft_length(DraftLength::default().with_round_costs(Some(&RoundCosts::QWEN4_DFLASH2_RTX5090)));
        }
        let speculation = engine.options().speculation.expect("speculation");
        let lanes: &[usize] = if rows == 0 { &[2, 3] } else { &[2, 3, 4] };
        let mut cases: Vec<Vec<Vec<u32>>> = lanes.iter().map(|&count| vec![g1[0].clone(); count]).collect();
        if rows == 0 {
            cases.push(g1[..3].to_vec());
        }
        for prompts in cases {
            let count = prompts.len();
            let together = prompts.iter().all(|p| p == &prompts[0]);
            let what = format!(
                "{} rows{}, {count} lanes{}",
                if rows == 0 { 8 } else { rows },
                if measured { " at the measured rounds" } else { "" },
                if together { "" } else { " of as many prompts" }
            );
            let finished = |mut run: SpeculativeRun<'_>| {
                let mut probes = Vec::new();
                for (seq, context) in run.sequences.iter_mut().zip(run.contexts.iter_mut()) {
                    probes.push(engine.probe_logits(seq, context).unwrap_or_else(|e| panic!("{what}: probe: {e}")));
                }
                (run.tokens, run.rounds, run.windows, probes)
            };
            let (tokens, rounds, windows, probes) =
                finished(engine.generate_speculative(&prompts, WRITTEN, None).unwrap_or_else(|e| panic!("{what}: the rule: {e}")));
            let widest = speculation.window(count as u32);
            let drafted = rounds.iter().flatten().filter(|l| l.extent > 0).count();
            println!("{what}: the rule's {} rounds ran at windows {windows:?} (the width's {widest}), {drafted} lane rounds with drafts", windows.len());
            assert!(drafted > 0, "{what}: the drafter's drafts were never verified");
            if together {
                assert!(tokens.iter().all(|t| t == &tokens[0]), "{what}: the lanes of one prompt kept together");
                let narrower = rounds.iter().zip(&windows).filter(|(round, w)| **w < widest && round.iter().any(|l| l.extent > 0)).count();
                assert!(widest == 1 || narrower > 0, "{what}: the rule never verified drafts at a window narrower than the width's");
                // Each token's round's window, by the token's index in its lane.
                let mut written_at = Vec::new();
                for (round, &window) in rounds.iter().zip(&windows) {
                    written_at.extend(std::iter::repeat(window).take(round[0].committed as usize));
                }
                let mut shape = |emitted: &[usize]| {
                    assert!(emitted.iter().all(|&e| e == emitted[0]), "{what}: the draft-free lanes kept together");
                    written_at[emitted[0]]
                };
                let (free_tokens, free_rounds, free_windows, free_probes) = finished(
                    engine
                        .generate_speculative_shaped(&prompts, WRITTEN, Some(&mut |_, _, _| Vec::new()), &mut shape)
                        .unwrap_or_else(|e| panic!("{what}: draft-free rounds of the rule's shapes: {e}")),
                );
                assert!(free_rounds.iter().flatten().all(|l| l.extent == 0 && l.committed == 1), "{what}: draft-free");
                assert_eq!(free_windows, written_at[..free_windows.len()], "{what}: the draft-free rounds took the rule's shapes");
                assert_eq!(free_tokens, tokens, "{what}: the rule's text is not draft-free rounds' of its shapes");
                for (lane, (p, q)) in probes.iter().zip(&free_probes).enumerate() {
                    assert_eq!(same_bits(p, q), 0, "{what}: lane {lane}'s state is not draft-free rounds' of the rule's shapes");
                }
            } else {
                // GitHub #829: a lane that finishes first leaves the others rounds of fewer lanes.
                let apart = rounds.iter().filter(|round| round.len() < count).count();
                println!("{what}: {apart} rounds without every lane");
                assert!(apart > 0, "{what}: the lanes finished together, so no lane ran in a round of fewer lanes");
            }
            // The width's window throughout: other shapes, which move no row where both runs' rounds
            // lie on one side of 8 rows, the same (#831 within them, #983 past them), or on a six-bit
            // load; on both sides, a row past 8 rows has the one-launch products' bits (#983).
            let (wide_tokens, wide_rounds, wide_windows, wide_probes) = finished(
                engine.generate_speculative(&prompts, WRITTEN, Some(&mut |_, _, _| Vec::new())).unwrap_or_else(|e| panic!("{what}: draft-free: {e}")),
            );
            let sides: Vec<bool> = rounds
                .iter()
                .zip(&windows)
                .chain(wide_rounds.iter().zip(&wide_windows))
                .map(|(round, &window)| past_eight_rows(round.len() * (window as usize + 1)))
                .collect();
            let (within, past, moves) = (sides.iter().all(|&p| !p), sides.iter().all(|&p| p), wide_rounds_move_bits(&engine));
            if within || past || !moves {
                let why = if within { "#831" } else if moves { "#983 past 8 rows" } else { "#838 past 8 rows, six bits" };
                for (lane, ((a, b), (p, q))) in tokens.iter().zip(&wide_tokens).zip(probes.iter().zip(&wide_probes)).enumerate() {
                    let (at, moved) = (a.iter().zip(b).position(|(x, y)| x != y), same_bits(p, q));
                    if at.is_some() || moved != 0 {
                        let line = format!("DRIFT ({why}) {what}: lane {lane} parts from draft-free rounds at the width's window at {at:?}, its state by {moved} logits");
                        println!("{line}");
                        drift.push(line);
                    }
                }
            } else {
                println!("{what}: the rule's rounds and the width's window's lie on both sides of 8 rows: each text held to spec-off's by the near-tie rule");
                let off = engine.generate(&prompts, WRITTEN).unwrap_or_else(|e| panic!("{what}: spec-off generate: {e}"));
                assert_near_tie(&mut engine, &prompts, &off, &tokens, &format!("{what} the rule vs spec-off"));
                assert_near_tie(&mut engine, &prompts, &off, &wide_tokens, &format!("{what} the width's window vs spec-off"));
            }
        }
        drop(engine);
    }
    assert!(drift.is_empty(), "{} lane(s) parted from draft-free rounds at the width's window:\n{}", drift.len(), drift.join("\n"));
}

/// GitHub #869 (`spec.draft_length_rows`): two DFlash2 lanes at a 16-row
/// budget (`spec.draft_rows`), the draft length allotting a round's window
/// within the same 16 rows, keep the text as ADR 0056 holds every drafted
/// round to: the drafter's rounds commit, bit for bit in BF16 KV, the text
/// and leave the state of the same load's rounds with no drafts and the same
/// shapes, and the same text up to the near-tie rule under hq-e8-2b;
/// spec-off's up to the near-tie rule on both. The width's window there is 7
/// drafts a lane (two lanes of 8 rows), the rule's up to it: rounds past the
/// decode route's 8 rows, whose rows have the bits of GitHub #983's one-launch dense products, not a
/// round's within 8, so the draft-free rounds take the rule's windows
/// (`generate_speculative_shaped`), each token written at its round's, the
/// two lanes one prompt so that they keep together. Prints the rounds, the
/// drafts verified and the rounds past 8 rows, which the rule's chances
/// decide (not held).
#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifact and its DFlash2 drafter"]
fn two_dflash2_lanes_keep_the_text_with_the_draft_length_allotted_within_a_sixteen_row_budget() {
    let _qwen4 = Qwen4Only::enter();
    const DRAFTS: u32 = 7;
    const ROWS: u32 = 16;
    let Some(g1) = g1_prompts() else { return };
    let prompts = vec![g1[0].clone(); 2];
    for kv_format in [KvFormat::Bf16, KvFormat::HqE8_2b] {
        let Some(mut engine) = dflash2_engine_rows(kv_format, DRAFTS, 2, ROWS) else { return };
        engine.set_draft_length(DraftLength::default().with_rows(ROWS));
        let speculation = engine.options().speculation.expect("speculation");
        assert_eq!(speculation.window(2), DRAFTS, "{kv_format:?}: two lanes' window at {ROWS} rows");
        assert_eq!(speculation.draft_length().rows(), ROWS, "{kv_format:?}: the draft length's rows");
        let what = format!("{kv_format:?} DFlash2 two lanes, {ROWS} rows, the draft length within {ROWS}");
        let own = run(&engine, &prompts, None);
        assert!(own.tokens.iter().all(|t| t == &own.tokens[0]), "{what}: the lanes of one prompt kept together");
        // Each token's round's window, by the token's index in its lane.
        let mut written_at = Vec::new();
        for (round, &window) in own.rounds.iter().zip(&own.windows) {
            written_at.extend(std::iter::repeat(window).take(round[0].committed as usize));
        }
        let none = run_shaped(&engine, &prompts, &mut |emitted: &[usize]| {
            assert!(emitted.iter().all(|&e| e == emitted[0]), "{what}: the draft-free lanes kept together");
            written_at[emitted[0]]
        });
        assert!(none.rounds.iter().flatten().all(|l| l.extent == 0 && l.committed == 1), "{what}: draft-free");
        assert_eq!(none.windows, written_at[..none.windows.len()], "{what}: the draft-free rounds took the rule's shapes");
        let drafted: Vec<&LaneRound> = own.rounds.iter().flatten().filter(|l| l.extent > 0).collect();
        let verified = drafted.iter().map(|l| l.extent).sum::<u32>() as f64 / drafted.len().max(1) as f64;
        let tokens: u32 = own.rounds.iter().flatten().map(|l| l.committed).sum();
        // Two lanes pass the decode route's 8 rows from 4 drafts a lane up.
        let past_eight =
            own.rounds.iter().zip(&own.windows).filter(|(round, window)| past_eight_rows(round.len() * (**window as usize + 1))).count();
        println!(
            "{what}: {} rounds for {tokens} tokens, {} lane rounds with drafts, {verified:.2} drafts verified a lane round, {past_eight} rounds past 8 rows",
            own.rounds.len(),
            drafted.len()
        );
        assert!(!drafted.is_empty(), "{what}: the drafter's drafts were never verified");
        if kv_format == KvFormat::Bf16 {
            assert_eq!(own.tokens, none.tokens, "{what}: the drafter's drafts changed the committed text");
            for (lane, (p, q)) in own.probes.iter().zip(&none.probes).enumerate() {
                assert_eq!(same_bits(p, q), 0, "{what}: lane {lane}'s state after the drafter's rounds is not none's");
            }
        } else {
            assert_near_tie(&mut engine, &prompts, &none.tokens, &own.tokens, &format!("{what} drafter vs none"));
        }
        let off = engine.generate(&prompts, TOKENS).unwrap_or_else(|e| panic!("{what}: spec-off generate: {e}"));
        assert_near_tie(&mut engine, &prompts, &off, &own.tokens, &format!("{what} spec-on vs spec-off"));
        drop(engine);
    }
}

/// GitHub #816 (#815's "a request that samples uses the fixed draft"): a lane
/// that samples, at temperature 1 as the model's authors advise, verifies the
/// DFlash2 drafter's fixed draft. The drafts a round hands it are the
/// selector's walk (GitHub #829: those of it its draft length keeps), which
/// the readout proposes at the state the lane stands
/// at (the sampled draft would draw them from the drafter's distribution at
/// the lane's temperature), and the accept takes each with the target's
/// probability of it, so its drafts land, its text is not the greedy one,
/// and its seed writes the same text again.
#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifact and its DFlash2 drafter"]
fn on_a_dflash2_load_a_sampling_lane_verifies_the_fixed_draft() {
    let _qwen4 = Qwen4Only::enter();
    let Some(g1) = g1_prompts() else { return };
    let Some(engine) = dflash2_engine(KvFormat::Bf16, 7, 1) else { return };
    let sampling = SamplingParams { temperature: 1.0, top_k: 20, top_p: 0.95, seed: 0x816, ..SamplingParams::greedy() };
    let mut differs_from_greedy = false;
    for (i, prompt) in g1.iter().take(3).enumerate() {
        let prompts = std::slice::from_ref(prompt);
        // The run's text and counters, its lane given back before the next run.
        let (tokens, drafted, accepted) = {
            let run = engine
                .generate_speculative_sampling(prompts, TOKENS, sampling, None)
                .unwrap_or_else(|e| panic!("prompt {i}: a sampled run: {e}"));
            // What the lane's next round would verify, against the walk at the state it stands at.
            let handed: Vec<i32> =
                run.head_drafts.last().and_then(|lanes| lanes.first()).expect("the last round's drafts").iter().map(|&t| t as i32).collect();
            let walk = engine.dflash2_proposal_of(&run.sequences[0]).unwrap_or_else(|e| panic!("prompt {i}: the readout: {e}")).drafts;
            assert!(!handed.is_empty(), "prompt {i}: the sampling lane is handed drafts");
            // GitHub #829: as many of them as its draft length keeps.
            assert_eq!(handed[..], walk[..handed.len()], "prompt {i}: the sampling lane is handed the selector's walk, the fixed draft");
            let (drafted, accepted) = run
                .rounds
                .iter()
                .flatten()
                .fold((0, 0), |(d, a), lane| (d + lane.extent, a + (lane.committed - 1).min(lane.extent)));
            (run.tokens.clone(), drafted, accepted)
        };
        assert!(drafted > 0 && accepted > 0, "prompt {i}: the sampling lane's drafts land ({accepted} of {drafted})");
        let again = engine
            .generate_speculative_sampling(prompts, TOKENS, sampling, None)
            .unwrap_or_else(|e| panic!("prompt {i}: the sampled run again: {e}"))
            .tokens;
        assert_eq!(again, tokens, "prompt {i}: the seed writes the same text again");
        let greedy = engine
            .generate_speculative(prompts, TOKENS, None)
            .unwrap_or_else(|e| panic!("prompt {i}: the greedy run: {e}"))
            .tokens;
        differs_from_greedy |= greedy != tokens;
        println!("prompt {i}: sampled at temperature 1, {accepted} of {drafted} fixed drafts accepted");
    }
    assert!(differs_from_greedy, "the lane sampled: its text is not the greedy one on every prompt");
}

/// Each draft position's acceptance over `rounds`: of the rounds that
/// verified a draft at position j with every draft before it accepted, the
/// share that accepted it too (a run cut by its budget counts as far as it
/// committed).
fn acceptance(rounds: &[Vec<LaneRound>]) -> Vec<(u32, u32)> {
    let mut at = vec![(0u32, 0u32); DRAFT_TOKENS as usize];
    for lane in rounds.iter().flatten() {
        let accepted = lane.committed - 1;
        for j in 0..lane.extent.min(accepted + 1) {
            at[j as usize].1 += 1;
            if j < accepted {
                at[j as usize].0 += 1;
            }
        }
    }
    at
}

/// Spec flash-next/07 phase D: the MTP head drafts every round from its
/// own entries (prefill's, then each round's alignment and chain), and the
/// verify round keeps the text -- bit for bit what the same load commits
/// without drafts in BF16 KV (a draft-free run of the same load: the trunk
/// never sees the head), up to the near-tie rule under hq-e8-2b and against
/// spec-off. Prints each draft position's acceptance.
#[test]
#[ignore = "GPU profile only: the real Flash-Next artifact and its MTP companion"]
fn the_mtp_head_drafts_and_the_text_is_kept() {
    let Some(g1) = g1_prompts() else { return };
    let long = long_prompt(&g1);
    for kv_format in [KvFormat::Bf16, KvFormat::HqE8_2b] {
        let Some(mut engine) = engine_with(kv_format, SpeculativeBackend::Mtp) else { return };
        assert_eq!(
            engine.verify_graphs_ready(),
            Ok(every_width_verifies()),
            "{kv_format:?}: an MTP verify graph did not capture: {:?}",
            engine.graph_error()
        );
        for (prompts, what) in [
            (g1[..1].to_vec(), format!("{kv_format:?} MTP one lane, dense")),
            (g1[..3].to_vec(), format!("{kv_format:?} MTP three lanes, dense")),
            (vec![long.clone()], format!("{kv_format:?} MTP one lane, sparse")),
        ] {
            let none = run(&engine, &prompts, Some(&mut |_, _, _| Vec::new()));
            let head = run(&engine, &prompts, None);
            let alpha = acceptance(&head.rounds);
            let tokens: u32 = head.rounds.iter().flatten().map(|l| l.committed).sum();
            println!(
                "{what}: {} rounds for {tokens} tokens, acceptance per position (accepted/reached) {alpha:?}",
                head.rounds.len()
            );
            assert!(alpha[0].0 > 0, "{what}: the head's first drafts were never accepted: {alpha:?}");
            if kv_format == KvFormat::Bf16 {
                assert_eq!(head.tokens, none.tokens, "{what}: the head's drafts changed the committed text");
                for (lane, (p, q)) in head.probes.iter().zip(&none.probes).enumerate() {
                    assert_eq!(same_bits(p, q), 0, "{what}: lane {lane}'s state after the head's rounds is not none's");
                }
            } else {
                assert_near_tie(&mut engine, &prompts, &none.tokens, &head.tokens, &format!("{what} head vs none"));
            }
            let off = engine.generate(&prompts, TOKENS).unwrap_or_else(|e| panic!("{what}: spec-off generate: {e}"));
            assert_near_tie(&mut engine, &prompts, &off, &head.tokens, &format!("{what} spec-on vs spec-off"));
        }
        drop(engine);
    }
}

/// GitHub #831: the MTP head at the load's default window (2 drafts: 3 rows
/// on one lane, 6 on two and on three) drafting for two and three lanes, one
/// of them past the dense threshold in two of the four runs. The head's lanes
/// finish apart, so a lane writes part of its text in rounds of another width
/// than a draft-free run's, whose rounds all carry every lane; a lane's
/// attention gives the same bits whatever its round carries, so the head
/// commits none's text and leaves none's state, bit for bit in BF16 KV, up to
/// the near-tie rule under hq-e8-2b and against spec-off: ADR 0056's promise
/// at the windows a served load runs. Qwen4-35B-A3B only: Flash-Next's
/// attention splits by the round's rows until #826, so the test runs on
/// Qwen4-35B-A3B's directory ([`Qwen4Only`]).
#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifact and its MTP head"]
fn the_mtp_heads_default_window_keeps_the_text_and_the_state_as_lanes_finish_apart() {
    let _qwen4 = Qwen4Only::enter();
    if !qwen4() {
        gpu_profile::skip_or_fail(&format!("no Qwen4-35B-A3B in {}: Flash-Next's attention splits by the round's rows until #826", model_dir().display()));
        return;
    }
    let Some(g1) = g1_prompts() else { return };
    let Some(path) = artifact(true) else { return };
    let long = long_prompt(&g1);
    for kv_format in [KvFormat::Bf16, KvFormat::HqE8_2b] {
        let speculation =
            FlashNextSpeculation::new(SpeculativeBackend::Mtp, FLASH_NEXT_DEFAULT_DRAFT_TOKENS, 0).expect("valid");
        let options =
            EngineOptions { max_context_tokens: 8192, kv_format, speculation: Some(speculation), ..base_options() };
        let mut engine = FlashNextEngine::load_artifact(&path, options).expect("load Qwen4-35B-A3B with its MTP head");
        assert_eq!((1..=3).map(|w| speculation.window(w)).collect::<Vec<_>>(), [2, 2, 1], "the default windows");
        // Whether a pairing's lanes finish apart is the model's acceptance, not
        // the code's: on the NVFP4 file under hq-e8-2b the long prompt beside
        // g1[1] finished with it (2026-12-08), so a case takes the first of its
        // pairings whose lanes finish apart.
        for (pairings, what) in [
            (vec![g1[..2].to_vec()], format!("{kv_format:?} MTP two lanes")),
            (vec![g1[..3].to_vec()], format!("{kv_format:?} MTP three lanes")),
            (
                vec![vec![long.clone(), g1[1].clone()], vec![long.clone(), g1[2].clone()], vec![long.clone(), g1[0].clone()]],
                format!("{kv_format:?} MTP two lanes, one sparse"),
            ),
            (vec![vec![g1[2].clone(), long.clone(), g1[0].clone()]], format!("{kv_format:?} MTP three lanes, one sparse")),
        ] {
            let mut apart = None;
            for prompts in pairings {
                let none = run(&engine, &prompts, Some(&mut |_, _, _| Vec::new()));
                let head = run(&engine, &prompts, None);
                assert!(none.rounds.iter().all(|r| r.len() == prompts.len()), "{what}: none's rounds carry every lane");
                let narrower = head.rounds.iter().filter(|r| r.len() < prompts.len()).count();
                let alpha = acceptance(&head.rounds);
                println!(
                    "{what}: {} rounds, {narrower} of them without every lane; acceptance per position (accepted/reached) {alpha:?}",
                    head.rounds.len()
                );
                if narrower > 0 {
                    apart = Some((prompts, none, head));
                    break;
                }
            }
            let Some((prompts, none, head)) = apart else {
                panic!("{what}: the head's lanes finished together in every pairing, so no lane ran in a narrower round")
            };
            if kv_format == KvFormat::Bf16 {
                assert_eq!(head.tokens, none.tokens, "{what}: the head's drafts changed the committed text");
                for (lane, (p, q)) in head.probes.iter().zip(&none.probes).enumerate() {
                    assert_eq!(same_bits(p, q), 0, "{what}: lane {lane}'s state after the head's rounds is not none's");
                }
            } else {
                assert_near_tie(&mut engine, &prompts, &none.tokens, &head.tokens, &format!("{what} head vs none"));
            }
            let off = engine.generate(&prompts, TOKENS).unwrap_or_else(|e| panic!("{what}: spec-off generate: {e}"));
            assert_near_tie(&mut engine, &prompts, &off, &head.tokens, &format!("{what} spec-on vs spec-off"));
        }
        drop(engine);
    }
}

/// GitHub #307 (2c87e4c): the last prefill chunk's draw block has its own
/// arena scope, so the MTP head's entries after it reuse the arena within the
/// prefill scratch the plan sized (the arena is exactly that size and throws
/// past it). The load is cut to a long hq prompt of whole chunks, so the last
/// chunk is exactly the plan's chunk size and the head's attention peaks at
/// nearly the plan's attention term, the case the draw block's 16 MiB would
/// stack on. Measured on the real artifact at this size (arena peak after the
/// last chunk, plan 323_309_568): 305_332_224 without the scope, so the
/// scope's margin here is the 18 MB the plan keeps over the head's own peak,
/// and this guard does not go red without 2c87e4c; it holds the full-chunk
/// MTP prefill inside the plan (a bad_alloc fails the generate).
#[test]
#[ignore = "GPU profile only: the real Flash-Next artifact and its MTP companion"]
fn the_mtp_heads_entries_after_a_full_chunks_draw_fit_the_planned_arena() {
    let Some(g1) = g1_prompts() else { return };
    let chunk = EngineOptions::default().prefill_chunk_tokens as usize;
    let prompt_tokens = 40 * chunk;
    // A page (64) multiple past the prompt: room for the generated tokens.
    let Some(engine) =
        engine_with_context(KvFormat::HqE8_2b, SpeculativeBackend::Mtp, (prompt_tokens + 2 * 64) as u32)
    else {
        return;
    };
    assert_eq!(engine.options().prefill_chunk_tokens as usize, chunk);
    let mut prompt = Vec::new();
    while prompt.len() < prompt_tokens {
        for p in &g1 {
            prompt.extend_from_slice(p);
        }
    }
    prompt.truncate(prompt_tokens);
    let head = run(&engine, &[prompt], None);
    assert_eq!(head.tokens[0].len(), TOKENS, "the full-chunk prompt generated through the head");
}

/// GitHub #307: the MTP head drafts from the committed text only. A verify
/// round's head writes its alignment at every column; under hq-e8-2b a
/// chain step at q read the rejected columns' ring rows as positions
/// q - 512 + i (a ring slot carries no position), and in both formats it
/// pooled a block from the alignment's indexer tail. Two drafters that commit
/// the same text -- none (extent 0) and reject (every draft rejected) -- must
/// leave the head proposing the same drafts, bit for bit, every round. The
/// prompts are past the ring (1,536 tokens, dense: every visible row read)
/// and past the dense threshold (2,051 visible tokens, the indexer's sparse selection; 3,072 is past it),
/// one lane each, then both as two lanes of one round (window 3 at the
/// 8-row budget: three lanes would run at window 1, where the head's chain
/// has no step and nothing is restored before it).
#[test]
#[ignore = "GPU profile only: the real Flash-Next artifact and its MTP companion"]
fn the_heads_drafts_never_read_a_rejected_column() {
    const HEAD_TOKENS: usize = 64;
    let (Some(dense), Some(sparse)) = (reference("test2048", 1536), reference("long8192", 3072)) else { return };
    let cases = [
        (vec![dense.clone()], "dense, 1536 tokens"),
        (vec![sparse.clone()], "sparse, 3072 tokens"),
        (vec![dense, sparse], "two lanes, dense and sparse"),
    ];
    for kv_format in [KvFormat::HqE8_2b, KvFormat::Bf16] {
        let Some(engine) = engine_with(kv_format, SpeculativeBackend::Mtp) else { return };
        for (prompts, what) in &cases {
            let what = format!("{kv_format:?} {what}");
            let mut none = |_: usize, _: &[u32], _: u32| Vec::new();
            let mut reject = |_: usize, _: &[u32], window: u32| vec![REJECTED; window as usize];
            let mut a = engine
                .generate_speculative(prompts, HEAD_TOKENS, Some(&mut none))
                .unwrap_or_else(|e| panic!("{what}: none: {e}"));
            // Its lanes' slots back before the next run takes as many: the pool holds the load's three.
            a.sequences.clear();
            let b = engine
                .generate_speculative(prompts, HEAD_TOKENS, Some(&mut reject))
                .unwrap_or_else(|e| panic!("{what}: reject: {e}"));
            assert_eq!(a.tokens, b.tokens, "{what}: none and reject committed different text");
            assert!(a.rounds.iter().chain(&b.rounds).flatten().all(|l| l.committed == 1), "{what}: a round committed a draft");
            assert!(a.head_drafts.iter().flatten().all(|d| d.len() == DRAFT_TOKENS as usize), "{what}: a round made no drafts");
            let differ: Vec<usize> = (0..a.head_drafts.len()).filter(|&r| a.head_drafts[r] != b.head_drafts[r]).collect();
            assert!(
                differ.is_empty(),
                "{what}: the head drafted differently after {} of {} rounds (first at round {}: {:?} vs {:?})",
                differ.len(),
                a.head_drafts.len(),
                differ[0],
                a.head_drafts[differ[0]],
                b.head_drafts[differ[0]]
            );
        }
    }
}

/// A load of eight decode lanes with `backend`, the MTP head or the verify
/// substrate alone, at a verify budget of `rows`, or None with a skip.
fn budget_engine(kv_format: KvFormat, backend: SpeculativeBackend, rows: u32) -> Option<FlashNextEngine> {
    budget_engine_from(kv_format, backend, rows, ignis_core::speculation::VERIFY_LAUNCH_FROM_ROWS)
}

/// GitHub #987: [`budget_engine`] whose verify rounds take their dense
/// matrices and mixes in one launch from `launch_from` rows.
fn budget_engine_from(kv_format: KvFormat, backend: SpeculativeBackend, rows: u32, launch_from: u32) -> Option<FlashNextEngine> {
    let path = artifact(backend == SpeculativeBackend::Mtp)?;
    let speculation = FlashNextSpeculation::new(backend, DRAFT_TOKENS, rows).expect("valid").with_launch_from(launch_from);
    let options = EngineOptions {
        max_context_tokens: 8192,
        kv_format,
        decode_lanes: 8,
        speculation: Some(speculation),
        ..base_options()
    };
    match FlashNextEngine::load_artifact(&path, options) {
        Ok(engine) => Some(engine),
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("load the Flash-Next engine at {rows} rows: {e}"));
            None
        }
    }
}

/// The G1 prompts and test2048 windows 3, 9, 17 and 33 (40 tokens each):
/// one a lane, or None with a skip.
fn eight_prompts() -> Option<Vec<Vec<u32>>> {
    let mut prompts = g1_prompts()?;
    for window in [3, 9, 17, 33] {
        prompts.push(test2048_window(window, 40)?);
    }
    assert_eq!(prompts.len(), 8, "eight prompts, one a lane");
    Some(prompts)
}

/// One round's picks, kept small: its lanes, columns a lane, each row's
/// pick (`[lanes][columns]`) and a hash of its bits.
#[derive(Debug, PartialEq)]
struct RoundPicks {
    lanes: Vec<usize>,
    columns: usize,
    picks: Vec<u32>,
    bits: u64,
}

fn picks_of(round: &RoundLogits<'_>, vocab: usize) -> RoundPicks {
    let picks = round.rows.chunks_exact(vocab).map(|row| logit_drift::argmax(row).0).collect();
    // FNV-1a over the rows' bits: two runs' rows compared without keeping them.
    let bits = round.rows.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3));
    RoundPicks { lanes: round.lanes.to_vec(), columns: round.columns, picks, bits }
}

/// Exact at any budget (ADR 0056): every lane of every round committed its
/// own rows' picks -- `offered(round, lane, position)` the drafts the lane
/// was offered at its anchor's position, cut to its extent here. A line per
/// lane that did not.
fn commits_follow_picks(
    run: &Outcome,
    picked: &[RoundPicks],
    offered: &dyn Fn(usize, usize, usize) -> Vec<u32>,
    what: &str,
) -> Vec<String> {
    assert_eq!(run.rounds.len(), picked.len(), "{what}: one round's picks a round");
    let mut at = vec![0usize; run.tokens.len()];
    let mut refused = Vec::new();
    for (r, (round, round_picks)) in run.rounds.iter().zip(picked).enumerate() {
        assert_eq!(round.len(), round_picks.lanes.len(), "{what}: round {r}'s lanes");
        for (a, (lane_round, &lane)) in round.iter().zip(&round_picks.lanes).enumerate() {
            let (p, committed) = (at[lane], lane_round.committed as usize);
            let drafts = offered(r, lane, p);
            assert!(lane_round.extent as usize <= drafts.len(), "{what}: round {r} lane {lane} verified more than it was offered");
            let commit = LaneCommit {
                anchor: run.tokens[lane][p],
                drafts: &drafts[..lane_round.extent as usize],
                committed: &run.tokens[lane][p..p + committed],
                next: run.tokens[lane].get(p + committed).copied(),
                picks: &round_picks.picks[a * round_picks.columns..(a + 1) * round_picks.columns],
            };
            if let Err(e) = commit_follows_argmax(&commit) {
                refused.push(format!("{what} round {r} lane {lane}: {e}"));
            }
            at[lane] = p + committed;
        }
    }
    refused
}

/// One verify row on the teacher's text: its round, lane, column and the
/// text index its column held, its drift from the plain route's row there,
/// whether it has that row's bits, and both routes' log-probability of the
/// text's next token (plain, wide).
struct Forced {
    round: usize,
    lane: usize,
    column: usize,
    at: usize,
    drift: RowDrift,
    same_bits: bool,
    worst: String,
    log_probs: (f64, f64),
}

impl Forced {
    fn named(&self, what: &str) -> String {
        format!("{what} round {} lane {} column {} (text index {})", self.round, self.lane, self.column, self.at)
    }
}

/// A set's lanes walked along speculation off's own greedy text through the
/// verify rounds of `engine`, a verify-only load: every round's rows, its
/// lanes x its columns, and a digest of speculation off's rows, which no
/// change of a verify round may move. `own`: the log-probabilities (plain,
/// wide) of the text the verify rounds write themselves.
struct Taught {
    rows: Vec<Forced>,
    own: Vec<(f64, f64)>,
    round_rows: usize,
    off_digest: u64,
}

impl Taught {
    fn on_spec_offs(&self) -> Vec<(f64, f64)> {
        self.rows.iter().map(|f| f.log_probs).collect()
    }
}

/// The mean log-probability of the wide rounds against speculation off's, over
/// `cells` together, within [`MEAN_LOG_PROB_NATS`] (ADR 0056). A greedy text
/// is the likeliest of the route that wrote it, so any other route reads it
/// less likely: half the sum over both routes' texts says which reads worse,
/// and half the difference how far apart they read, within
/// [`ROUTES_APART_NATS`], which a route worse by noise alone moves too.
/// One cell's 156 to 312 rows are too few, as one isolated row moves them.
fn mean_refusal(cells: &[Taught], what: &str) -> Option<String> {
    let off: Vec<(f64, f64)> = cells.iter().flat_map(Taught::on_spec_offs).collect();
    let own: Vec<(f64, f64)> = cells.iter().flat_map(|cell| cell.own.iter().copied()).collect();
    let (on_off, on_own) = (logit_drift::mean_gain(&off), logit_drift::mean_gain(&own));
    let (gain, apart) = ((on_off + on_own) / 2.0, (on_own - on_off) / 2.0);
    let line = format!(
        "{what}: mean log-probability {gain:.3e} from spec-off's over both texts, the routes {apart:.3e} apart ({on_off:.3e} \
         on spec-off's, {on_own:.3e} on the rounds' own)"
    );
    println!("{line}");
    let past = gain.abs() > MEAN_LOG_PROB_NATS || apart > ROUTES_APART_NATS;
    past.then(|| format!("{line}, past {MEAN_LOG_PROB_NATS} or {ROUTES_APART_NATS}"))
}

/// Speculation off's rows on its own text, then the same text forced through
/// the load's verify rounds ([`FlashNextEngine::forced_walk`]): each round
/// commits the text whatever its rows pick, so a lane whose pick moves at a
/// near tie stays in the comparison and every lane is compared at every token
/// it wrote but the last (GitHub #986; offering the text as drafts, a lane
/// left at its first moved pick). The lanes keep together, so every round has
/// the set's width.
fn teacher_forced(engine: &mut FlashNextEngine, set: &[Vec<u32>], what: &str) -> Taught {
    let vocab = engine.vocab();
    let lanes = set.len();
    let mut off_rows: Vec<Vec<u16>> = Vec::with_capacity(TOKENS);
    let off = engine
        .generate_with_logits(set, TOKENS, &mut |round| {
            assert_eq!((round.lanes.len(), round.columns), (lanes, 1), "{what}: a spec-off round's shape");
            off_rows.push(round.rows.to_vec());
        })
        .unwrap_or_else(|e| panic!("{what}: spec-off generate: {e}"));
    for (t, rows) in off_rows.iter().enumerate().take(TOKENS - 1) {
        for (lane, row) in rows.chunks_exact(vocab).enumerate() {
            assert_eq!(off[lane][t + 1], logit_drift::argmax(row).0, "{what}: spec-off lane {lane} drew past its row at {t}");
        }
    }
    let off_digest =
        off_rows.iter().flatten().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3));
    let columns = engine.forced_window(lanes) + 1;
    assert!(columns > 1, "{what}: no round verifies a draft");
    let openings: Vec<(&[u32], u32)> = set.iter().zip(&off).map(|(p, t)| (&p[..], t[0])).collect();
    let mut opening = vec![0u16; lanes * vocab];
    let mut walk = engine.forced_walk(&openings, &mut opening).unwrap_or_else(|e| panic!("{what}: open the walk: {e}"));
    let mut rows = Vec::with_capacity(lanes * (TOKENS - 1));
    let mut round_rows = vec![0u16; lanes * columns * vocab];
    for (round, from) in (0..TOKENS - 1).step_by(columns).enumerate() {
        let read = columns.min(TOKENS - 1 - from);
        let steps: Vec<ForcedStep<'_>> = off
            .iter()
            .enumerate()
            .map(|(lane, text)| ForcedStep { lane, anchor: text[from], run: &text[from + 1..=from + read] })
            .collect();
        walk.round(&steps, &mut round_rows).unwrap_or_else(|e| panic!("{what}: round {round}: {e}"));
        for lane in 0..lanes {
            for column in 0..read {
                let at = from + column;
                let on = &round_rows[(lane * columns + column) * vocab..][..vocab];
                let plain = &off_rows[at][lane * vocab..][..vocab];
                let next = off[lane][at + 1];
                let drift = row_drift(plain, on);
                let worst = format!(
                    "id {} moved {} -> {} (pick {} at {})",
                    drift.worst,
                    logit_drift::bf16(plain[drift.worst as usize]),
                    logit_drift::bf16(on[drift.worst as usize]),
                    drift.pick_off,
                    logit_drift::bf16(plain[drift.pick_off as usize])
                );
                let log_probs = (log_prob(plain, next), log_prob(on, next));
                rows.push(Forced { round, lane, column, at, drift, same_bits: plain == on, worst, log_probs });
            }
        }
    }
    drop(walk);
    let own = on_the_rounds_own_text(engine, set, what);
    Taught { rows, own, round_rows: lanes * columns, off_digest }
}

/// GitHub #986: the greedy text `engine`'s verify rounds write with no drafts
/// to verify, then forced through its plain rounds: each token's
/// log-probability on the (plain, wide) row before it.
fn on_the_rounds_own_text(engine: &FlashNextEngine, set: &[Vec<u32>], what: &str) -> Vec<(f64, f64)> {
    let vocab = engine.vocab();
    let mut wide: Vec<Vec<Vec<u16>>> = vec![Vec::new(); set.len()];
    let texts = run_with(
        engine,
        set,
        Some(&mut |_, _, _| Vec::new()),
        Some(&mut |round| {
            for (lane_rows, &lane) in round.rows.chunks_exact(round.columns * vocab).zip(round.lanes) {
                wide[lane].push(lane_rows[..vocab].to_vec());
            }
        }),
    )
    .tokens;
    let openings: Vec<(&[u32], u32)> = set.iter().zip(&texts).map(|(p, t)| (&p[..], t[0])).collect();
    let mut rows = vec![0u16; set.len() * vocab];
    let mut walk = engine.forced_walk(&openings, &mut rows).unwrap_or_else(|e| panic!("{what}: open the plain walk: {e}"));
    let mut read = Vec::with_capacity(set.len() * (TOKENS - 1));
    for at in 0..TOKENS - 1 {
        let steps: Vec<ForcedStep<'_>> = texts
            .iter()
            .enumerate()
            .map(|(lane, text)| ForcedStep { lane, anchor: text[at], run: &text[at + 1..at + 2] })
            .collect();
        walk.plain_round(&steps, &mut rows).unwrap_or_else(|e| panic!("{what}: plain round {at}: {e}"));
        for (lane, plain) in rows.chunks_exact(vocab).enumerate() {
            let next = texts[lane][at + 1];
            read.push((log_prob(plain, next), log_prob(&wide[lane][at], next)));
        }
    }
    read
}

/// Every row of `taught` under ADR 0056's rule of a round past 8 rows: each
/// logit within [`TOLERANCE_ULPS`] of speculation off's row, a moved pick
/// within [`PICK_GAP_ULPS`], a cell's isolated rows apart on Qwen4-35B-A3B
/// ([`QWEN4_ISOLATED_ROWS`], GitHub #983; Flash-Next takes none). A line for
/// each refusal; prints the drift.
fn drift_refusals(taught: &Taught, what: &str) -> Vec<String> {
    let rows = &taught.rows;
    let outside: Vec<String> = rows
        .iter()
        .filter_map(|f| {
            let e = logit_drift::within(&f.drift, TOLERANCE_ULPS, PICK_GAP_ULPS).err()?;
            Some(format!("{}: {e}; {}", f.named(what), f.worst))
        })
        .collect();
    outside.iter().for_each(|line| println!("outside the drift rule: {line}"));
    let past = outside.len();
    let share = if qwen4() { QWEN4_ISOLATED_ROWS } else { 0.0 };
    let refused = logit_drift::past_isolated_rows(outside, rows.len(), share);
    let (on_off, on_own) = (logit_drift::mean_gain(&taught.on_spec_offs()), logit_drift::mean_gain(&taught.own));
    let mut ulps: Vec<f32> = rows.iter().map(|f| f.drift.ulps).collect();
    ulps.sort_by(f32::total_cmp);
    let widest = rows.iter().max_by(|a, b| a.drift.ulps.total_cmp(&b.drift.ulps)).expect("a row");
    let moved: Vec<String> = rows
        .iter()
        .filter(|f| f.drift.pick_off != f.drift.pick_on)
        .map(|f| format!("lane {}@{} gap {}", f.lane, f.at, f.drift.gap_ulps))
        .collect();
    println!(
        "{what}: {} teacher-forced rows in rounds of {}, {past} outside, drift ulps max {} (lane {}@{}: {}) p99 {} median {}, \
         picks moved [{}], mean log-prob wide minus spec-off {on_off:.3e} on spec-off's text, {on_own:.3e} on the rounds' own; \
         spec-off rows digest {:016x}",
        rows.len(),
        taught.round_rows,
        widest.drift.ulps,
        widest.lane,
        widest.at,
        widest.worst,
        ulps[ulps.len() * 99 / 100],
        ulps[ulps.len() / 2],
        moved.join(", "),
        taught.off_digest
    );
    refused
}

/// The band's runs so far, by KV format, the window the pair's lanes draft
/// at and the pair: each run's first drafts' (accepted, offered).
static BAND: std::sync::Mutex<Vec<((KvFormat, u32, Vec<Vec<u32>>), (u32, u32))>> = std::sync::Mutex::new(Vec::new());

/// GitHub #901: the head on one pair of the band (or a lone last prompt), its
/// first drafts' (accepted, offered), run once a process: its rounds take at
/// most 8 rows, the default's shape at any budget, so the same pair in the
/// same KV format at the same window is the same run at every budget, and the
/// four budget tests share it (10 distinct runs where they ran 46). A budget
/// that moved rounds of at most 8 rows would show in the band only at the
/// budget that ran the pair first; the cells' own checks still hold such a
/// round wherever a cell runs one, as its lanes finish apart.
fn band_run(engine: &FlashNextEngine, kv_format: KvFormat, pair: &[Vec<u32>]) -> (u32, u32) {
    let window = engine.options().speculation.expect("speculation").window(pair.len() as u32);
    let key = (kv_format, window, pair.to_vec());
    if let Some((_, alpha)) = BAND.lock().expect("the band's runs").iter().find(|(k, _)| *k == key) {
        return *alpha;
    }
    let alpha = acceptance(&run(engine, pair, None).rounds)[0];
    BAND.lock().expect("the band's runs").push((key, alpha));
    alpha
}

/// One cell of a budget: `set` on the load's lanes, the checks of ADR 0056's
/// policy that the head's own rounds carry (the rows against speculation
/// off's are [`teacher_forced`]'s). Panics on an exact check; returns a line
/// per lane outside a tolerance, or per commit that is not its rows' picks,
/// and the head's first drafts, which the budget reads over its cells together.
fn budget_cell(
    engine: &mut FlashNextEngine,
    kv_format: KvFormat,
    set: &[Vec<u32>],
    what: &str,
) -> (Vec<String>, CellAcceptance) {
    let vocab = engine.vocab();
    let mut refused = Vec::new();

    // The state, exact: a rejected draft is a draft never made, and so in
    // BF16 KV is an accepted one (the oracle: none's own text as drafts).
    let none = run(engine, set, Some(&mut |_, _, _| Vec::new()));
    let reject = run(engine, set, Some(&mut |_, _, w| vec![REJECTED; w as usize]));
    assert_eq!(reject.tokens, none.tokens, "{what}: the reject drafter committed other text than none");
    for (lane, (p, q)) in reject.probes.iter().zip(&none.probes).enumerate() {
        assert_eq!(same_bits(p, q), 0, "{what}: lane {lane}'s state after the reject drafter's rounds is not none's");
    }
    assert!(reject.rounds.iter().flatten().any(|l| l.extent > 0), "{what}: the reject drafter's drafts were never verified");
    if kv_format == KvFormat::Bf16 {
        let reference = none.tokens.clone();
        let oracle = run(
            engine,
            set,
            Some(&mut |lane, emitted, w| {
                let next = emitted.len() + 1;
                reference[lane][next.min(TOKENS)..(next + w as usize).min(TOKENS)].to_vec()
            }),
        );
        let accepted: u32 = oracle.rounds.iter().flatten().map(|l| l.committed - 1).sum();
        let proposed: u32 = oracle.rounds.iter().flatten().map(|l| l.extent).sum();
        assert_eq!(accepted, proposed, "{what}: an oracle draft was rejected");
        assert_eq!(oracle.tokens, none.tokens, "{what}: the oracle committed other text than none");
        for (lane, (p, q)) in oracle.probes.iter().zip(&none.probes).enumerate() {
            assert_eq!(same_bits(p, q), 0, "{what}: lane {lane}'s state after the oracle's rounds is not none's");
        }
    }

    // The head: it drafts and is accepted, its commits are its rows' picks,
    // and the same budget gives the same text, rounds, drafts, rows and
    // state run to run.
    let mut head_picks = Vec::new();
    let head = run_with(engine, set, None, Some(&mut |round| head_picks.push(picks_of(&round, vocab))));
    let mut again_picks = Vec::new();
    let again = run_with(engine, set, None, Some(&mut |round| again_picks.push(picks_of(&round, vocab))));
    assert_eq!((&again.tokens, &again.rounds, &again.head_drafts), (&head.tokens, &head.rounds, &head.head_drafts), "{what}: the head's run is not deterministic");
    assert!(again_picks == head_picks, "{what}: the head's rows differ run to run");
    for (lane, (p, q)) in again.probes.iter().zip(&head.probes).enumerate() {
        assert_eq!(same_bits(p, q), 0, "{what}: lane {lane}'s state after the head's run differs run to run");
    }
    let head_offered = |r: usize, lane: usize, _: usize| -> Vec<u32> {
        let Some(before) = r.checked_sub(1) else { return Vec::new() };
        let at = head_picks[before].lanes.iter().position(|&l| l == lane).expect("a lane runs every round until it ends");
        head.head_drafts[before][at].clone()
    };
    refused.extend(commits_follow_picks(&head, &head_picks, &head_offered, &format!("{what} head")));
    let alpha = acceptance(&head.rounds);
    let first = f64::from(alpha[0].0) / f64::from(alpha[0].1.max(1));
    if first < HEAD_ACCEPTANCE_FLOOR {
        refused.push(format!("{what}: the head's first drafts accepted {first:.3} ({alpha:?}), under {HEAD_ACCEPTANCE_FLOOR}"));
    }
    // The band: the head on the same prompts two lanes at a time, whose
    // rounds take 8 rows at any budget of 8 or more -- two lanes of 4
    // columns, the default's widest shape (a lone last lane, 4 rows).
    let speculation = engine.options().speculation.expect("speculation");
    assert!(
        2 * (speculation.window(2) + 1) <= FLASH_NEXT_DEFAULT_VERIFY_ROWS,
        "{what}: two lanes verify within {FLASH_NEXT_DEFAULT_VERIFY_ROWS} rows"
    );
    let mut narrow = (0u32, 0u32);
    for pair in set.chunks(2) {
        let (accepted, offered) = band_run(engine, kv_format, pair);
        narrow = (narrow.0 + accepted, narrow.1 + offered);
    }

    println!(
        "{what}: head {} rounds, acceptance {alpha:?} ({first:.3}), two lanes at a time {narrow:?} ({:.3})",
        head.rounds.len(),
        f64::from(narrow.0) / f64::from(narrow.1.max(1))
    );
    (refused, (alpha[0], narrow))
}

/// GitHub #329 item 5: a round's logits copy cannot ride a permitted set
/// (its mask writes into the rows), so the leaf refuses the pair by name
/// (`program.cu`) -- and the same round without the copy runs.
fn a_permitted_set_refuses_the_logits_copy(engine: &FlashNextEngine, prompt: &[u32]) {
    let mut standing = engine
        .generate_speculative(&[prompt.to_vec()], 2, None)
        .unwrap_or_else(|e| panic!("generate_speculative: {e}"));
    let permitted = [0i32, 1];
    let lanes = [(SamplingParams::greedy(), &permitted[..])];
    let mut logits = vec![0u16; engine.vocab()];
    let err = engine
        .decode_standing(&mut standing.sequences, &mut standing.contexts, &lanes, Some(&mut logits))
        .expect_err("a permitted set with a logits copy is refused");
    assert!(err.contains("out_logits cannot ride a round with a permitted set"), "{err}");
    engine
        .decode_standing(&mut standing.sequences, &mut standing.contexts, &lanes, None)
        .unwrap_or_else(|e| panic!("the same round without the copy: {e}"));
    // A round emits the token the last draw left pending; its own draw, from
    // the set, now stands pending.
    let pending = standing.sequences[0].pending_token().expect("a pending token");
    assert!(permitted.contains(&pending), "the round drew {pending}, outside its permitted set");
}

/// Every cell of one verify budget, in both KV formats: `lane_sets` the
/// lanes of each cell, each a width whose window drafts.
fn budget(rows: u32, lane_sets: &[usize]) {
    let Some(prompts) = eight_prompts() else { return };
    let mut refused = Vec::new();
    for kv_format in [KvFormat::Bf16, KvFormat::HqE8_2b] {
        // A load that skips outside the profile ends the cells, not the
        // refusals already collected in the other format.
        let Some(mut engine) = budget_engine(kv_format, SpeculativeBackend::Mtp, rows) else { break };
        let speculation = engine.options().speculation.expect("speculation");
        let verifying = (1..=8u32).filter(|&w| speculation.window(w) > 0).fold(0, |mask, w| mask | 1 << (w - 1));
        assert_eq!(
            engine.verify_graphs_ready(),
            Ok(verifying),
            "{kv_format:?}: a verify graph did not capture at {rows} rows: {:?}",
            engine.graph_error()
        );
        a_permitted_set_refuses_the_logits_copy(&engine, &prompts[0]);
        let mut first_drafts = Vec::new();
        for &lanes in lane_sets {
            let window = speculation.window(lanes as u32) as usize;
            assert!(window > 0 && lanes * (window + 1) <= rows as usize, "{lanes} lanes draft within {rows} rows");
            let what = format!("{kv_format:?} {lanes} lanes x {} columns at a budget of {rows} rows", window + 1);
            let (cell, drafts) = budget_cell(&mut engine, kv_format, &prompts[..lanes], &what);
            refused.extend(cell);
            first_drafts.push(drafts);
        }
        if let Err(e) = budget_acceptance_within_band(&first_drafts, ACCEPTANCE_BAND) {
            refused.push(format!("{kv_format:?} at a budget of {rows} rows, lanes {lane_sets:?} together: {e}"));
        }
        drop(engine);
        // The rows, on a load of the same rounds that a teacher may force: one without a drafter.
        let Some(mut engine) = budget_engine(kv_format, SpeculativeBackend::VerifyOnly, rows) else { break };
        let mut cells = Vec::new();
        for &lanes in lane_sets {
            let what = format!("{kv_format:?} {lanes} lanes at a budget of {rows} rows");
            let taught = teacher_forced(&mut engine, &prompts[..lanes], &what);
            refused.extend(drift_refusals(&taught, &what));
            cells.push(taught);
        }
        refused.extend(mean_refusal(&cells, &format!("{kv_format:?} at a budget of {rows} rows, lanes {lane_sets:?} together")));
        drop(engine);
    }
    assert!(refused.is_empty(), "{} refusal(s) under ADR 0056's policy:\n{}", refused.len(), refused.join("\n"));
}

/// GitHub #329 item 5, ADR 0056: the default's 8 rows (two lanes of 4
/// columns, four of 2) against the same rules as a wider budget -- where the
/// tolerance's floor is measured; its text is held bit for bit and to the
/// near-tie rule by the tests above.
#[test]
#[ignore = "GPU profile only: the real Flash-Next artifact and its MTP companion"]
fn the_default_budgets_rounds_keep_the_wide_budgets_rules() {
    budget(8, &[2, 4]);
}

/// GitHub #329 item 5, ADR 0056: past 8 rows a Flash-Next verify round's
/// linears, mixes and shared expert take their tensor-core routes and its MoE
/// runs in launches of 8 (on Qwen4-35B-A3B its FP8 dense products take its rows in one launch, GitHub
/// #983, and the rest of its round keeps the bits of a round within 8, GitHub
/// #838), so its logits are spec-off's up to summation order: held
/// row by row to spec-off's within `TOLERANCE_ULPS` on spec-off's own text,
/// its commits to its own rows' picks, its state to none's, its runs to
/// themselves, its quality to spec-off's and its head's acceptance to a
/// floor. Four lanes verify 3 drafts (16 rows), five 2 (15), eight 1 (16).
#[test]
#[ignore = "GPU profile only: the real Flash-Next artifact and its MTP companion"]
fn a_sixteen_row_budget_is_numerically_equivalent_to_speculation_off() {
    budget(16, &[4, 5, 8]);
}

/// As at 16 rows: six lanes verify 3 drafts (24 rows), eight 2 (24).
#[test]
#[ignore = "GPU profile only: the real Flash-Next artifact and its MTP companion"]
fn a_twenty_four_row_budget_is_numerically_equivalent_to_speculation_off() {
    budget(24, &[6, 8]);
}

/// As at 16 rows: eight lanes verify 3 drafts (32 rows).
#[test]
#[ignore = "GPU profile only: the real Flash-Next artifact and its MTP companion"]
fn a_thirty_two_row_budget_is_numerically_equivalent_to_speculation_off() {
    budget(32, &[8]);
}

/// GitHub #829: what a load's drafter scores: the whole head, its draft
/// vocabulary (the server's), or the list with the load's context rows and
/// whole-head mode (a measurement's arm).
#[derive(Debug, Clone, Copy, PartialEq)]
enum Head {
    Whole,
    List,
    ListAndContext,
}

/// A load of `backend` at `draft_tokens` drafts scoring `head`; None where
/// the model has no list or no such drafter, a skip outside the profile and a
/// failure under it (its test holds a [`Qwen4Only`]).
fn listed_engine(kv_format: KvFormat, backend: SpeculativeBackend, draft_tokens: u32, head: Head) -> Option<FlashNextEngine> {
    let path = if backend == SpeculativeBackend::Dflash2 { dflash2_artifact()? } else { artifact(true)? };
    let main = Reader::open(&path).expect("open the artifact");
    let vocab = flash_next::FlashNextGeometry::of(&main).expect("the geometry").vocab as u32;
    let Some(list) = DraftVocab::of_model(&main.identity().model_id, vocab).expect("the list reads") else {
        gpu_profile::skip_or_fail(&format!("{} has no draft vocabulary", main.identity().model_id));
        return None;
    };
    let speculation = FlashNextSpeculation::new(backend, draft_tokens, 0)
        .expect("valid")
        .with_draft_vocab((head != Head::Whole).then_some(list))
        .with_draft_context(head == Head::ListAndContext)
        // GitHub #829: every round at the width's window, the list's measurement and seam as #829's
        // first part took them; the draft length has tests of its own.
        .with_draft_length(DraftLength::new(0));
    let options =
        EngineOptions { max_context_tokens: 8192, kv_format, speculation: Some(speculation), ..base_options() };
    match FlashNextEngine::load_artifact(&path, options) {
        Ok(engine) => {
            // The list's rows, ring and selection are on the plan's drafter line, byte for byte.
            assert_eq!(engine.reserved(), engine.planned(), "{backend:?} {head:?}: the load holds what its plan laid out");
            Some(engine)
        }
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("load {} with its {backend:?} drafter: {e}", path.display()));
            None
        }
    }
}

/// Requests written for this test, so that no token of theirs is the list's
/// by construction (the G1 prompts and the reference windows may be the
/// conversion corpus's own text): code, conversation, JSON, and prose in
/// Italian, German and Japanese, each in the model's chat markup.
fn written_prompts() -> Option<Vec<(&'static str, Vec<u32>)>> {
    let path = artifact(false)?;
    let reader = Reader::open(&path).expect("open the artifact");
    let frontend = ignis_artifact::FrontendSet::from_reader(&reader).expect("the frontend");
    let asks = [
        ("code", "Write a Rust function that merges two sorted vectors of integers into one sorted vector, with tests."),
        ("conversation", "My sister is moving to a new city next month. How can I help her settle in, and what should she do first?"),
        ("json", "Return a JSON array of four cities, each an object with name, country, population and a list of three landmarks."),
        ("italian", "Raccontami in qualche paragrafo come si prepara il risotto alla milanese e quali errori evitare."),
        ("german", "Erkläre in einigen Absätzen, wie ein Kühlschrank funktioniert und warum er Wärme nach außen abgibt."),
        ("japanese", "日本の四季について、それぞれの季節の特徴と代表的な行事を説明してください。"),
    ];
    Some(
        asks.iter()
            .map(|(name, ask)| {
                let text = format!("<|im_start|>user\n{ask}<|im_end|>\n<|im_start|>assistant\n");
                (*name, frontend.tokenizer().encode(&text).expect("the prompt tokenizes"))
            })
            .collect(),
    )
}

/// GitHub #829: on Qwen4-35B-A3B's draft vocabulary both drafters keep the
/// text as on the whole head (ADR 0056): their drafts against none's, bit for
/// bit in BF16 KV and up to the near-tie rule under hq-e8-2b, and spec-on
/// against spec-off up to the near-tie rule, at one lane, at three sharing
/// the verify rows and on a Japanese request; in BF16 KV the whole head runs
/// the same cases beside the list, so a fault that is the round's and not
/// the list's names itself. First the tokens a round of each head, one
/// request at a time, 256 tokens each, on written requests and on the G1
/// prompts and reference windows, printed: a list that loses acceptance costs
/// the speed it saves.
#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifact, its MTP head and its DFlash2 drafter"]
fn on_the_draft_vocabulary_both_drafters_keep_the_text() {
    let _qwen4 = Qwen4Only::enter();
    let (Some(g1), Some(eight), Some(written)) = (g1_prompts(), eight_prompts(), written_prompts()) else { return };
    // BF16 state faults by (backend, case, lane) and head: the list may show only those the whole
    // head shows (GitHub #829 found three lanes at the served windows parting from none's state on
    // the whole head too: the round's, not the list's).
    let mut faults: Vec<(String, Head, String)> = Vec::new();
    for (backend, drafts) in [(SpeculativeBackend::Mtp, 2), (SpeculativeBackend::Dflash2, 7)] {
        // Tokens a round, the served KV format, one request at a time, each head.
        for head in [Head::Whole, Head::List, Head::ListAndContext] {
            let Some(engine) = listed_engine(KvFormat::HqE8_2b, backend, drafts, head) else { return };
            let rows = engine.options().speculation.and_then(|s| s.draft_vocab()).map_or(248_320, |v| v.len());
            let sets: [(&str, Vec<(&str, Vec<u32>)>); 2] = [
                ("written", written.clone()),
                ("G1 and reference windows", eight.iter().map(|p| ("", p.clone())).collect()),
            ];
            let list: std::collections::HashSet<u32> = engine
                .options()
                .speculation
                .and_then(|s| s.draft_vocab())
                .or_else(|| DraftVocab::of_model("qwen4-35b-a3b", 248_320).ok().flatten())
                .map_or_else(Default::default, |v| v.ids().iter().map(|&id| id as u32).collect());
            for (set, prompts) in sets {
                let (mut rounds, mut tokens, mut outside) = (0usize, 0u32, 0usize);
                let mut each = Vec::new();
                for (name, prompt) in &prompts {
                    let run = engine
                        .generate_speculative_with_logits(std::slice::from_ref(prompt), 256, None, None)
                        .unwrap_or_else(|e| panic!("{backend:?} {head:?}: {e}"));
                    let (r, t) = (run.rounds.len(), run.rounds.iter().flatten().map(|l| l.committed).sum::<u32>());
                    let out = run.tokens[0].iter().filter(|id| !list.contains(id)).count();
                    if !name.is_empty() {
                        each.push(format!("{name} {:.2} ({out} outside)", f64::from(t) / r as f64));
                    }
                    rounds += r;
                    tokens += t;
                    outside += out;
                }
                println!(
                    "tokens a round: {backend:?} at {drafts} drafts, {head:?} ({rows} rows), {set}: {:.3} ({tokens} tokens in {rounds} rounds, {outside} written tokens outside its list) {}",
                    f64::from(tokens) / rounds as f64,
                    each.join(", ")
                );
            }
        }
        for (kv_format, head) in [(KvFormat::Bf16, Head::Whole), (KvFormat::Bf16, Head::List), (KvFormat::HqE8_2b, Head::List)] {
            let Some(mut engine) = listed_engine(kv_format, backend, drafts, head) else { return };
            for (prompts, what) in [
                (g1[..1].to_vec(), format!("{kv_format:?} {backend:?} {head:?}, one lane")),
                (g1[..3].to_vec(), format!("{kv_format:?} {backend:?} {head:?}, three lanes")),
                (vec![written[5].1.clone()], format!("{kv_format:?} {backend:?} {head:?}, Japanese")),
            ] {
                let none = run(&engine, &prompts, Some(&mut |_, _, _| Vec::new()));
                let own = run(&engine, &prompts, None);
                let drafted: u32 = own.rounds.iter().flatten().map(|l| l.committed - 1).sum();
                let mut alpha = vec![(0u32, 0u32); drafts as usize];
                for lane in own.rounds.iter().flatten() {
                    for j in 0..lane.extent.min(lane.committed) {
                        alpha[j as usize].1 += 1;
                        alpha[j as usize].0 += u32::from(j + 1 < lane.committed);
                    }
                }
                println!("{what}: {} rounds, {drafted} drafts accepted, per position {alpha:?}", own.rounds.len());
                let case = format!("{backend:?} {}", what.rsplit(", ").next().unwrap_or(""));
                assert!(drafted > 0, "{what}: no draft was accepted");
                if kv_format == KvFormat::Bf16 {
                    assert_eq!(own.tokens, none.tokens, "{what}: the drafts changed the committed text");
                    for (lane, (p, q)) in own.probes.iter().zip(&none.probes).enumerate() {
                        let moved = same_bits(p, q);
                        if moved != 0 {
                            println!("FAULT {what}: lane {lane}'s state after the drafts is not none's ({moved} logits)");
                            faults.push((case.clone(), head, format!("lane {lane}")));
                        }
                    }
                } else {
                    assert_near_tie(&mut engine, &prompts, &none.tokens, &own.tokens, &format!("{what} drafter vs none"));
                }
                let off = engine.generate(&prompts, TOKENS).unwrap_or_else(|e| panic!("{what}: spec-off generate: {e}"));
                assert_near_tie(&mut engine, &prompts, &off, &own.tokens, &format!("{what} spec-on vs spec-off"));
            }
            drop(engine);
        }
    }
    let listed_only: Vec<_> = faults
        .iter()
        .filter(|(case, head, lane)| *head != Head::Whole && !faults.iter().any(|f| f.0 == *case && f.1 == Head::Whole && f.2 == *lane))
        .collect();
    assert!(listed_only.is_empty(), "state faults the list shows and the whole head does not: {listed_only:#?}");
}

/// GitHub #833: an MTP load on Qwen4-35B-A3B's draft vocabulary at
/// `draft_tokens` drafts, the default's lanes and 8 verify rows, its rounds'
/// draft length at `column_cost_milli` (0 verifies every draft the head made)
/// and its chain's step at `step_cost_milli`, both taken at the load, which
/// bakes the chain's stop into its commit graphs; None where the model has
/// no list, a skip outside the profile and a failure under it (its tests hold
/// a [`Qwen4Only`]).
fn listed_mtp_engine(kv_format: KvFormat, draft_tokens: u32, column_cost_milli: u32, step_cost_milli: u32) -> Option<FlashNextEngine> {
    let path = artifact(true)?;
    let main = Reader::open(&path).expect("open the artifact");
    let vocab = flash_next::FlashNextGeometry::of(&main).expect("the geometry").vocab as u32;
    let Some(list) = DraftVocab::of_model(&main.identity().model_id, vocab).expect("the list reads") else {
        gpu_profile::skip_or_fail(&format!("{} has no draft vocabulary", main.identity().model_id));
        return None;
    };
    let speculation = FlashNextSpeculation::new(SpeculativeBackend::Mtp, draft_tokens, 0)
        .expect("valid")
        .with_draft_vocab(Some(list))
        .with_draft_length(DraftLength::new(column_cost_milli))
        .with_chain_step_cost(step_cost_milli);
    let options =
        EngineOptions { max_context_tokens: 8192, kv_format, speculation: Some(speculation), ..base_options() };
    match FlashNextEngine::load_artifact(&path, options) {
        Ok(engine) => {
            assert_eq!(engine.reserved(), engine.planned(), "the load holds what its plan laid out");
            assert_eq!(engine.verify_graphs_ready(), Ok(every_width_verifies()), "every width captured: {:?}", engine.graph_error());
            Some(engine)
        }
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("load {} with its MTP head: {e}", path.display()));
            None
        }
    }
}

/// GitHub #833: an MTP round at a window narrower than the width's aligns
/// the head over its own columns and then drafts the width's window past
/// them, and a lane alone stops the head's chain on the device. A load of 3
/// drafts whose chain stops after every first draft (a chain step costing a
/// whole round) and whose rule verifies what the head made (a column all but
/// free) runs every round of one lane at window 1 from its captured graphs,
/// the chain's steps conditional nodes that never run: so it is held to a
/// load of 1 draft, whose rounds are window 1 too: the same first draft every
/// round, bit for bit, the same text and the same state after it, in both KV
/// formats -- the alignment over two columns, the skipped steps and the save
/// and restore of the positions a longer chain would write leave nothing a
/// round of window 1 does not.
#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifact and its MTP companion"]
fn at_a_narrower_window_the_mtp_head_drafts_as_a_round_of_that_window() {
    let _qwen4 = Qwen4Only::enter();
    let (Some(g1), Some(eight)) = (g1_prompts(), eight_prompts()) else { return };
    for kv_format in [KvFormat::Bf16, KvFormat::HqE8_2b] {
        let cases = [(g1[0].clone(), format!("{kv_format:?} a G1 prompt")), (eight[4].clone(), format!("{kv_format:?} a reference window"))];
        let mut stopped = Vec::new();
        {
            let Some(narrow) = listed_mtp_engine(kv_format, 3, 1, 1000) else { return };
            for (prompt, what) in &cases {
                let a = run(&narrow, std::slice::from_ref(prompt), None);
                assert!(a.rounds.iter().flatten().all(|l| l.extent <= 1), "{what}: a round verified more than one draft");
                assert!(a.head_drafts.iter().flatten().all(|d| d.len() <= 1), "{what}: the chain went past a first draft");
                stopped.push(a);
            }
        }
        let Some(one) = listed_mtp_engine(kv_format, 1, 0, 0) else { return };
        for ((prompt, what), a) in cases.iter().zip(&stopped) {
            let b = run(&one, std::slice::from_ref(prompt), None);
            assert_eq!(a.tokens, b.tokens, "{what}: the text of rounds at window 1");
            assert_eq!(same_bits(&a.probes[0], &b.probes[0]), 0, "{what}: the state after them");
            assert_eq!(a.head_drafts, b.head_drafts, "{what}: every round's first draft");
            println!("{what}: {} rounds at window 1, the chain stopped after every first draft", a.rounds.len());
        }
    }
}

/// GitHub #833: an MTP head on the draft vocabulary states a chance for each
/// draft, its pick's share of the rows it scored; a lane alone stops its
/// chain where one more draft stops paying (the commit graph's conditional
/// steps, at the measured column and step costs) and verifies the drafts that
/// pay by the draft length rule, the round at that length. The text is the
/// model's: up to the near-tie rule the text of a load that drafts and
/// verifies every draft (costs 0), and spec-off's, in BF16 KV and under
/// hq-e8-2b; the same text and state on a second run (no clock is read). At
/// one lane it verifies fewer drafts a round, and every draft handed on
/// carries a chance in (0, 1]. Two lanes stop their chain together (GitHub
/// #986), within the width's window (3 drafts; 1 at three lanes, 8 rows).
#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifact and its MTP companion"]
fn the_mtp_heads_draft_length_verifies_the_drafts_that_pay_and_keeps_the_text() {
    let _qwen4 = Qwen4Only::enter();
    const WRITTEN: usize = 160;
    let (Some(g1), Some(eight)) = (g1_prompts(), eight_prompts()) else { return };
    for kv_format in [KvFormat::Bf16, KvFormat::HqE8_2b] {
        let cases = [
            (g1[..1].to_vec(), format!("{kv_format:?} MTP one lane")),
            (vec![eight[4].clone()], format!("{kv_format:?} MTP one lane, a reference window")),
            (g1[..2].to_vec(), format!("{kv_format:?} MTP two lanes")),
            (eight[2..5].to_vec(), format!("{kv_format:?} MTP three lanes")),
        ];
        let written = |engine: &FlashNextEngine, prompts: &[Vec<u32>], what: &str| {
            let mut run = engine.generate_speculative(prompts, WRITTEN, None).unwrap_or_else(|e| panic!("{what}: generate_speculative: {e}"));
            let mut probes = Vec::new();
            for (seq, context) in run.sequences.iter_mut().zip(run.contexts.iter_mut()) {
                probes.push(engine.probe_logits(seq, context).unwrap_or_else(|e| panic!("{what}: probe: {e}")));
            }
            let drafted: Vec<&LaneRound> = run.rounds.iter().flatten().filter(|l| l.extent > 0).collect();
            let verified = drafted.iter().map(|l| l.extent).sum::<u32>() as f64 / drafted.len().max(1) as f64;
            for (drafts, chances) in run.head_drafts.iter().flatten().zip(run.head_chances.iter().flatten()) {
                assert_eq!(drafts.len(), chances.len(), "{what}: a chance for every draft handed on");
                assert!(chances.iter().all(|&c| c > 0.0 && c <= 1.0), "{what}: chances in (0, 1]: {chances:?}");
            }
            (run.tokens.clone(), probes, run.rounds.len(), verified)
        };
        let mut every = Vec::new();
        {
            let Some(engine) = listed_mtp_engine(kv_format, 3, 0, 0) else { return };
            for (prompts, what) in &cases {
                every.push(written(&engine, prompts, what));
            }
        }
        let Some(mut engine) = listed_mtp_engine(kv_format, 3, DraftLength::DEFAULT_COLUMN_COST_MILLI, MTP_CHAIN_STEP_COST_MILLI) else {
            return;
        };
        for ((prompts, what), (whole, _, whole_rounds, whole_verified)) in cases.iter().zip(&every) {
            let (chosen, chosen_probes, chosen_rounds, chosen_verified) = written(&engine, prompts, what);
            let (again, again_probes, _, _) = written(&engine, prompts, what);
            let (whole_tokens, chosen_tokens): (usize, usize) =
                (whole.iter().map(Vec::len).sum(), chosen.iter().map(Vec::len).sum());
            println!(
                "{what}: every draft {:.2} tokens a round, {whole_verified:.2} drafts verified a round; the rule {:.2} and {chosen_verified:.2}",
                whole_tokens as f64 / *whole_rounds as f64,
                chosen_tokens as f64 / chosen_rounds as f64
            );
            if prompts.len() == 1 {
                assert!(chosen_verified < *whole_verified, "{what}: the rule verified no fewer drafts a round ({chosen_verified:.2})");
            }
            assert_eq!(again, chosen, "{what}: the rule's text again");
            for (lane, (p, q)) in again_probes.iter().zip(&chosen_probes).enumerate() {
                assert_eq!(same_bits(p, q), 0, "{what}: lane {lane}'s state after the rule's rounds, again");
            }
            assert_near_tie(&mut engine, prompts, whole, &chosen, &format!("{what} the rule vs every draft"));
            let off = engine.generate(prompts, WRITTEN).unwrap_or_else(|e| panic!("{what}: spec-off generate: {e}"));
            assert_near_tie(&mut engine, prompts, &off, &chosen, &format!("{what} the rule vs spec-off"));
        }
        drop(engine);
    }
}

/// GitHub #838: on Qwen4-35B-A3B under hq-e8-2b a verify row reads its
/// round's earlier columns back as the residual ring returns them, rotated
/// and rounded, and ends its residual window at its own position, as the
/// one-row call at that position does: so every row of a round of the
/// default's 8 rows has the bits of spec-off's row at its text index,
/// whatever its column -- one lane of 4 columns, two of 4 and four of 2, at a
/// short prompt and past the dense threshold (2,051 visible tokens).
/// Qwen4-35B-A3B only: Flash-Next keeps its rule until #826, so the test
/// runs on Qwen4-35B-A3B's directory ([`Qwen4Only`]).
#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifact and its MTP head"]
fn under_hq_a_qwen4_verify_row_has_the_bits_of_its_one_row_call_at_any_column() {
    let _qwen4 = Qwen4Only::enter();
    if !qwen4() {
        gpu_profile::skip_or_fail(&format!("no Qwen4-35B-A3B in {}: Flash-Next's verify rows keep their rule until #826", model_dir().display()));
        return;
    }
    let Some(short) = eight_prompts() else { return };
    let mut long = Vec::new();
    for window in [3, 9, 17, 33] {
        let Some(prompt) = test2048_window(window, 2040) else { return };
        long.push(prompt);
    }
    let Some(mut engine) = budget_engine(KvFormat::HqE8_2b, SpeculativeBackend::VerifyOnly, 0) else { return };
    let mut moved = Vec::new();
    for (prompts, kind) in [(&short, "a short prompt"), (&long, "past the dense threshold")] {
        for lanes in [1usize, 2, 4] {
            let what = format!("HqE8_2b {lanes} lane(s) at 8 rows, {kind}");
            let taught = teacher_forced(&mut engine, &prompts[..lanes], &what);
            assert!(!past_eight_rows(taught.round_rows), "{what}: a round of {} rows", taught.round_rows);
            println!("{what}: {} rows; spec-off rows digest {:016x}", taught.rows.len(), taught.off_digest);
            moved.extend(not_spec_offs(&taught, &what));
        }
    }
    assert!(moved.is_empty(), "{} verify row(s) not spec-off's bits:\n{}", moved.len(), moved.join("\n"));
}

/// GitHub #987: a Qwen4-35B-A3B load whose verify rounds take one launch from
/// 2 rows (what an 8.x card's load names) runs a round within 8 rows as one
/// past them: with the dense matrices in FP8 its rows are spec-off's up to
/// summation order, held by ADR 0056's rule ([`drift_refusals`],
/// [`mean_refusal`]), and some row's bits do move, which is how the test
/// knows the round took the one launch; on a six-bit load
/// ([`wide_rounds_move_bits`]), whose matrices take none, every row keeps
/// spec-off's bits. The cells of the test above, which holds a load that
/// names no rows to spec-off's bits: one lane of 4 columns, two of 4 and four
/// of 2, at a short prompt and past the dense threshold, under hq-e8-2b.
#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifact and its MTP head"]
fn a_qwen4_round_within_eight_rows_in_one_launch_is_numerically_equivalent_to_speculation_off() {
    let _qwen4 = Qwen4Only::enter();
    if !qwen4() {
        gpu_profile::skip_or_fail(&format!("no Qwen4-35B-A3B in {}: Flash-Next's verify rounds read no launch rows", model_dir().display()));
        return;
    }
    let Some(short) = eight_prompts() else { return };
    let mut long = Vec::new();
    for window in [3, 9, 17, 33] {
        let Some(prompt) = test2048_window(window, 2040) else { return };
        long.push(prompt);
    }
    let from = ignis_core::speculation::VERIFY_LAUNCH_FROM_ROWS_8X;
    let Some(mut engine) = budget_engine_from(KvFormat::HqE8_2b, SpeculativeBackend::VerifyOnly, 0, from) else { return };
    let moves = wide_rounds_move_bits(&engine);
    let (mut refused, mut read) = (Vec::new(), Vec::new());
    for (prompts, kind) in [(&short, "a short prompt"), (&long, "past the dense threshold")] {
        for lanes in [1usize, 2, 4] {
            let what = format!("HqE8_2b {lanes} lane(s) at 8 rows in one launch from {from}, {kind}");
            let taught = teacher_forced(&mut engine, &prompts[..lanes], &what);
            assert!(!past_eight_rows(taught.round_rows), "{what}: a round of {} rows", taught.round_rows);
            if moves {
                let moved = taught.rows.iter().filter(|f| !f.same_bits).count();
                println!("{what}: {moved} of {} rows not spec-off's bits", taught.rows.len());
                assert!(moved > 0, "{what}: every row has spec-off's bits, so the round took no one launch");
                refused.extend(drift_refusals(&taught, &what));
            } else {
                refused.extend(not_spec_offs(&taught, &what));
            }
            read.push(taught);
        }
    }
    if moves {
        refused.extend(mean_refusal(&read, "HqE8_2b over the cells within 8 rows together"));
    }
    assert!(refused.is_empty(), "{} verify row(s) outside their rule:\n{}", refused.len(), refused.join("\n"));
}

/// A line for each row of `taught` without the bits of speculation off's.
fn not_spec_offs(taught: &Taught, what: &str) -> Vec<String> {
    let moved = taught.rows.iter().filter(|f| !f.same_bits);
    moved.map(|f| format!("{} is not spec-off's row: {} ulps; {}", f.named(what), f.drift.ulps, f.worst)).collect()
}

/// GitHub #983, #986: on Qwen4-35B-A3B a verify round past 8 rows, with the dense matrices in FP8, takes
/// all its rows in one tensor-core launch a dense product and a mix, so its
/// rows are spec-off's up to summation order, and so is the state it commits.
/// Forced along spec-off's text ([`teacher_forced`]), every row is held to
/// spec-off's at its text index by ADR 0056's rule ([`drift_refusals`],
/// [`mean_refusal`]); on a
/// six-bit load ([`wide_rounds_move_bits`]) to its bits. Budgets of 16, 24
/// and 32 rows at the lanes their tests above run, and 4 lanes of 4 columns
/// past the dense threshold (2,051 visible tokens), in BF16 and hq-e8-2b KV.
/// Qwen4-35B-A3B only: Flash-Next's budgets are held by their own tests
/// above, so the test runs on Qwen4-35B-A3B's directory ([`Qwen4Only`]).
#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifact and its MTP head"]
fn a_qwen4_round_past_eight_rows_is_numerically_equivalent_to_speculation_off() {
    let _qwen4 = Qwen4Only::enter();
    if !qwen4() {
        gpu_profile::skip_or_fail(&format!("no Qwen4-35B-A3B in {}: Flash-Next's budgets have their own tests", model_dir().display()));
        return;
    }
    let Some(short) = eight_prompts() else { return };
    let mut long = Vec::new();
    for window in [3, 9, 17, 33] {
        let Some(prompt) = test2048_window(window, 2040) else { return };
        long.push(prompt);
    }
    let mut refused = Vec::new();
    for kv_format in [KvFormat::Bf16, KvFormat::HqE8_2b] {
        let mut read = Vec::new();
        for (rows, cells) in [
            (16u32, vec![(&short, 4usize, "short"), (&short, 5, "short"), (&short, 8, "short"), (&long, 4, "long")]),
            (24, vec![(&short, 6, "short"), (&short, 8, "short")]),
            (32, vec![(&short, 8, "short")]),
        ] {
            let Some(mut engine) = budget_engine(kv_format, SpeculativeBackend::VerifyOnly, rows) else { return };
            for (prompts, lanes, kind) in cells {
                let what = format!("{kv_format:?} {lanes} lanes at a budget of {rows} rows, {kind} prompts");
                let taught = teacher_forced(&mut engine, &prompts[..lanes], &what);
                assert!(past_eight_rows(taught.round_rows), "{what}: a round of {} rows", taught.round_rows);
                refused.extend(if wide_rounds_move_bits(&engine) { drift_refusals(&taught, &what) } else { not_spec_offs(&taught, &what) });
                read.push(taught);
            }
            drop(engine);
        }
        refused.extend(mean_refusal(&read, &format!("{kv_format:?} over the budgets' cells together")));
    }
    assert!(refused.is_empty(), "{} verify row(s) outside their rule:\n{}", refused.len(), refused.join("\n"));
}
