//! Two builds of the server compared on Qwen4-35B-A3B (GitHub #811,
//! `make bench-qwen4-compare`): which writes faster and answers sooner, and
//! where the time of each goes ([`crate::chain_budget`]).
//!
//! The tables are functions of the [`Record`], so their tests need no card and
//! a saved record is rendered again. The recorded agent requests never leave
//! the machine: the record holds no text of theirs, and no error's.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::chain_budget::{self, Budget, KernelShares, PromptGraphs, Read, Shares, Spent, Timed};
use crate::client::{Endpoint, HttpEndpoint, Outcome, Request};
use crate::expert_cache::Launched;
use crate::round_arms::{compare, short_messages, ArmStat, Text};
use crate::sampling::Sampling;
use crate::small_card::{Metrics, ServerTemplate, LONG_REPLIES};
use crate::trace::{RequestClass, Trace};
use crate::ttft::{generate_run_prompt_sets, median, PromptSet, PromptSetSpec, PromptTemplate};

mod client;
mod servers;
mod tables;

pub use servers::{find_nsys, listener_of, IgnisServers};
pub use tables::{exit_code, render};
use tables::budget_drafting;
use client::{profiled, Asked, Client, LongPrompts};
#[cfg(test)]
use tables::{drafts_table, figures};

/// What a load drafts with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Drafting {
    Off,
    Mtp,
    Dflash2,
}

impl Drafting {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "off" => Ok(Self::Off),
            "mtp" => Ok(Self::Mtp),
            "dflash2" => Ok(Self::Dflash2),
            other => Err(format!("--drafting {other}: one of off, mtp, dflash2")),
        }
    }

    /// The `--spec-backend` value.
    fn flag(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Mtp => "mtp",
            Self::Dflash2 => "dflash2",
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Off => "no drafting",
            Self::Mtp => "the MTP head",
            Self::Dflash2 => "DFlash2",
        }
    }
}

/// One way of drafting a run measures (GitHub #817): the drafter, and the
/// row budget a round's lanes share when it names one of its own
/// (`--spec-draft-rows`), so that one build tries how many lanes draft; and
/// (GitHub #882) the drafts a round may verify when it names a window of its
/// own (`--spec-draft-tokens`), so that one build tries the MTP head's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Arm {
    pub drafting: Drafting,
    pub rows: Option<u32>,
    pub drafts: Option<u32>,
}

impl From<Drafting> for Arm {
    fn from(drafting: Drafting) -> Self {
        Self { drafting, rows: None, drafts: None }
    }
}

impl Arm {
    /// `off`, `mtp`, `dflash2`, or a drafter at a row budget, a window or
    /// both: `dflash2:rows=7`, `mtp:drafts=3`, `mtp:drafts=3:rows=8` (a run's
    /// arms are a list with commas).
    pub fn parse(raw: &str) -> Result<Self, String> {
        let (drafter, settings) = raw.split_once(':').map_or((raw, None), |(d, b)| (d, Some(b)));
        let mut arm: Self = Drafting::parse(drafter)?.into();
        let Some(settings) = settings else { return Ok(arm) };
        if arm.drafting == Drafting::Off {
            return Err(format!("--drafting {raw}: no drafter, no row budget and no window"));
        }
        for setting in settings.split(':') {
            let (slot, value) = match setting.split_once('=') {
                Some(("rows", n)) => (&mut arm.rows, n),
                Some(("drafts", n)) => (&mut arm.drafts, n),
                _ => return Err(format!("--drafting {raw}: a drafter takes `:rows=<n>`, `:drafts=<n>` or both, and nothing else")),
            };
            match value.parse::<u32>() {
                Ok(n) if n > 0 && slot.is_none() => *slot = Some(n),
                _ => return Err(format!("--drafting {raw}: `{setting}` is not a count of 1 or more named once")),
            }
        }
        Ok(arm)
    }

    fn name(self) -> String {
        let mut name = self.drafting.name().to_string();
        if let Some(drafts) = self.drafts {
            name.push_str(&format!(", {drafts} drafts"));
        }
        if let Some(rows) = self.rows {
            name.push_str(&format!(", a row budget of {rows}"));
        }
        name
    }

    /// The start's directory name.
    fn dir(self) -> String {
        let mut dir = self.drafting.flag().to_string();
        if let Some(drafts) = self.drafts {
            dir.push_str(&format!("-drafts{drafts}"));
        }
        if let Some(rows) = self.rows {
            dir.push_str(&format!("-rows{rows}"));
        }
        dir
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Unit {
    /// Higher is better.
    TokensPerSecond,
    /// Lower is better.
    Seconds,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Figure {
    pub measure: String,
    pub unit: Unit,
    pub value: f64,
}

/// One start of one build.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Start {
    /// Its place in [`Record::builds`].
    pub build: usize,
    pub drafting: Drafting,
    pub figures: Vec<Figure>,
    /// Where the time went, request by request, each sent alone: writing the
    /// short requests' answers, the first token of a long prompt, and of a
    /// short one.
    pub writing: Vec<Spent>,
    pub reading: Vec<Spent>,
    pub short: Vec<Spent>,
    /// Why it does not say where its time went.
    pub no_budget: Option<String>,
    /// Why this build cannot draft so.
    pub skipped: Option<String>,
    pub errors: Vec<String>,
    /// What makes its figures no measurement.
    pub void: Vec<String>,
    /// The n-gram rows it held in RAM, from its `ignis.ngram.hot_rows` event.
    #[serde(default)]
    pub ngram_rows: Option<NgramRows>,
    /// The row budget it was started with, when its arm names one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rows: Option<u32>,
    /// GitHub #882: the window it was started with, when its arm names one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drafts: Option<u32>,
    /// GitHub #829: what each phase's verify rounds drafted, position by
    /// position.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub drafted: Vec<Drafted>,
    /// GitHub #867: what each request sent alone at temperature 0 was
    /// answered, in the order they were sent.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub answers: Vec<Answer>,
    /// GitHub #850: the room its load planned for conversations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub room: Option<Room>,
    /// GitHub #947: the expert bytes its server copied while it read the
    /// long prompts sent alone and the agent requests at temperature 0.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub moved: Vec<Moved>,
}

/// GitHub #947: the expert bytes a server copied host to device while it
/// read some prompts, by its prefill counters around them, and the prompt
/// tokens it read (those it served from prompts read before left out): the
/// expert bytes moved per prompt token, which shows a text that routes to
/// fewer distinct experts than a user's.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Moved {
    /// What was read: `8,192-token prompts alone`, `agent requests`.
    pub what: String,
    pub expert_bytes: u64,
    pub tokens: u64,
    /// GitHub #951: how its server ran their prompt chunks, graphed or
    /// eagerly; none from a server without the counters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graphs: Option<PromptGraphs>,
}

/// GitHub #947: where a run's long prompts come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Prompts {
    /// Windows of the text bank, ignis's own source and docs ([`crate::bank`]).
    Bank,
    /// The filler generator's words; a record saved before #947 read its
    /// prompts so.
    #[default]
    Synthetic,
}

impl Prompts {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "bank" => Ok(Self::Bank),
            "synthetic" => Ok(Self::Synthetic),
            other => Err(format!("--prompts {other}: bank or synthetic")),
        }
    }
}

/// GitHub #947: one long prompt of a run, as it was cut: its set, its
/// tokens, its place in the set and the sha256 of its text, never the text,
/// so that a later run is seen to read the same prompts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LongPrompt {
    pub what: String,
    pub tokens: u32,
    pub sha256: String,
}

/// GitHub #850: the room a load leaves for conversations, from its
/// `ignis.runtime.flash_next_plan` event: the KV pool it planned, the expert
/// cache beside it, and the steps it adapted to fit (#843), empty for none.
/// It moves with the card's free memory and with what the drafter takes, so
/// it is reported, never a [`Figure`] held to a spread.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Room {
    pub kv_pool_tokens: u64,
    pub kv_pool_bytes: u64,
    pub expert_cache_bytes: u64,
    pub budget_bytes: u64,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub adapted: String,
    /// GitHub #863: what the load pins in host RAM, from its
    /// `ignis.runtime.flash_next_host_plan` event (`planned_bytes`), and of
    /// it the expert pool's; `None` where it wrote none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_pinned_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert_pool_bytes: Option<u64>,
    /// GitHub #929: the CUDA context the load measured and charged its
    /// budget, the context it kept, its lanes, and from its
    /// `ignis.model.loaded` event the solo width it resolved: with the
    /// budget and the expert cache, the plan it ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cuda_context_bytes: Option<u64>,
    /// `measured`, or `fallback` where the load could not measure it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cuda_context_source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_context: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lanes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_chunk_solo: Option<u64>,
}

impl Start {
    pub fn arm(&self) -> Arm {
        Arm { drafting: self.drafting, rows: self.rows, drafts: self.drafts }
    }
}

/// GitHub #867: what one request sent alone at temperature 0 was answered,
/// with no text of it: the sha256 of its answer, its reasoning and its tool
/// calls' names and arguments ([`answer_sha256`]), and the tokens it wrote. A
/// change that keeps the bits answers as its baseline does, and on
/// Qwen4-35B-A3B a load that drafts answers as one that does not, within 8
/// rows a round (ADR 0056).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Answer {
    /// The request, by its kind and its place among them: `code 2`, `agent
    /// request 3`; never its text.
    pub request: String,
    pub sha256: String,
    pub tokens: u32,
}

/// The sha256 of an answer: its text, its reasoning, and each tool call's name
/// and arguments, each field's length before it, so that no text moved from
/// one field to the next hashes alike.
pub fn answer_sha256(outcome: &Outcome, calls: &[ToolCall]) -> String {
    let mut hasher = Sha256::new();
    let fields = [outcome.output.as_str(), &outcome.reasoning_output].into_iter().chain(calls.iter().flat_map(|c| [c.name.as_str(), &c.arguments]));
    for field in fields {
        hasher.update((field.len() as u64).to_le_bytes());
        hasher.update(field.as_bytes());
    }
    format!("{:x}", hasher.finalize())
}

/// One tool call of a streamed answer, as its chunks give it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolCall {
    pub name: String,
    pub arguments: String,
}

/// The tool calls of a streamed answer: each chunk's `delta.tool_calls`, their
/// names and arguments joined by their index.
pub fn tool_calls_in(chunk: &Value, calls: &mut Vec<ToolCall>) {
    for call in chunk.pointer("/choices/0/delta/tool_calls").and_then(Value::as_array).into_iter().flatten() {
        // A call's index is its place among the answer's few.
        let Some(index) = call.get("index").and_then(Value::as_u64).map(|i| i as usize).filter(|&i| i < 64) else { continue };
        if calls.len() <= index {
            calls.resize(index + 1, ToolCall::default());
        }
        let text = |pointer: &str| call.pointer(pointer).and_then(Value::as_str).unwrap_or("");
        calls[index].name.push_str(text("/function/name"));
        calls[index].arguments.push_str(text("/function/arguments"));
    }
}

/// GitHub #829: the drafts a phase's verify rounds verified and committed at
/// each position, from the server's counters before and after it
/// (`ignis_speculative_position_*_total`): how many of a round's drafts pass,
/// by position, on what was written.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Drafted {
    /// The phase: a kind of text written alone, requests at once, the agent
    /// requests.
    pub what: String,
    pub rounds: u64,
    /// Rounds that verified a draft at position `j + 1`, and those that
    /// committed it.
    pub verified_at: Vec<u64>,
    pub committed_at: Vec<u64>,
}

impl Drafted {
    /// The change across a phase; `None` when the read after it has no
    /// counters (no verify round has run). A counter the read before lacks
    /// counts from zero.
    pub fn between(what: &str, before: &Metrics, after: &Metrics) -> Option<Self> {
        let rounds = after.speculative_rounds()?;
        let change = |name: &str| -> Vec<u64> {
            let (b, a) = (before.by_position(name), after.by_position(name));
            a.iter().enumerate().map(|(j, &n)| (n - b.get(j).copied().unwrap_or(0.0)).max(0.0) as u64).collect()
        };
        Some(Self {
            what: what.to_string(),
            rounds: (rounds - before.speculative_rounds().unwrap_or(0.0)).max(0.0) as u64,
            verified_at: change("ignis_speculative_position_drafted_total"),
            committed_at: change("ignis_speculative_position_accepted_total"),
        })
    }
}

/// What a start's load put of the n-gram table in RAM: `--ngram-hot-bytes auto`
/// sizes it from the free RAM at that moment, so two starts of one run can differ.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct NgramRows {
    pub hot_bytes: u64,
    pub whole_table: bool,
}

impl NgramRows {
    fn say(self) -> String {
        let gb = self.hot_bytes as f64 / 1e9;
        if self.whole_table { format!("the whole table, {gb:.2} GB") } else { format!("{gb:.2} GB of the table") }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Build {
    pub name: String,
    /// The server's file name and the start of its sha256.
    pub server: String,
    /// How its kernels share the GPU's time, from a launch of its own under
    /// the profiler, drafting as its budget's requests do.
    pub kernels: Option<KernelShares>,
    /// Why it has none.
    pub no_kernels: Option<String>,
    /// GitHub #867: each way of drafting's own launch under the profiler, by
    /// its arm's name (`off`, `mtp`, `dflash2-rows7`), the budget's among
    /// them, or why it has none: how its rounds' graphs share the GPU's time.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub traces: BTreeMap<String, Result<KernelShares, String>>,
    /// GitHub #886: the place in [`Record::builds`] of the build this one is,
    /// started with the speed options on ([`SPEED_OPTIONS_WORDS`]): what its
    /// figures are held against. `None` for a build run exact.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed_options_of: Option<usize>,
    /// GitHub #850: the artifact it loads; `None` in a record saved before
    /// a build could load its own, whose builds all load [`Record::artifact`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact: Option<String>,
    /// GitHub #929: why its start under the profiler gives no prompt read
    /// stage by stage ([`KernelShares::reads`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub no_reads: Option<String>,
    /// GitHub #929: the plan its start under the profiler ran, by the
    /// server's metrics (its log is the profiler's there).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub traced_plan: Option<TracedPlan>,
}

/// GitHub #929: a load's plan by its metrics: the VRAM budget, and of it the
/// CUDA context and the expert cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TracedPlan {
    pub budget_bytes: u64,
    pub cuda_context_bytes: u64,
    pub expert_cache_bytes: u64,
}

impl TracedPlan {
    /// Off the metrics; `None` where they give no plan.
    pub fn of(metrics: &Metrics) -> Option<Self> {
        let lines = metrics.vram_plan();
        Some(Self { budget_bytes: metrics.vram_budget_bytes()?, cuda_context_bytes: *lines.get("cuda_context")?, expert_cache_bytes: *lines.get("expert_cache")? })
    }

    /// Whether it is `card`'s budget (GitHub #929, #936).
    pub fn is_of(self, card: SmallCard) -> bool {
        self.budget_bytes.checked_sub(self.cuda_context_bytes) == Some(card.rest_bytes())
    }
}

impl Build {
    /// The artifact it loads.
    pub fn artifact<'r>(&'r self, record: &'r Record) -> &'r str {
        self.artifact.as_deref().unwrap_or(&record.artifact)
    }
}

/// GitHub #886: the words that start a build with every speed option on.
pub const SPEED_OPTIONS_WORDS: [&str; 2] = ["--speed-options", "on"];

pub const SCHEMA: &str = "ignis-qwen4-compare/1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Record {
    pub schema: String,
    pub started_at: String,
    pub finished_at: String,
    /// The run's artifact, which a build without one of its own loads
    /// ([`Build::artifact`]).
    pub artifact: String,
    /// A 16 GB card's plan, simulated by a VRAM budget (GitHub #929:
    /// [`launch_args`]).
    pub simulated_16gb: bool,
    /// A 12 GB card's plan, the same way (GitHub #936).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub simulated_12gb: bool,
    /// A run to see that the command works: never a measurement.
    pub smoke: bool,
    pub long_tokens: u32,
    /// The recorded agent requests, or why none was sent.
    pub agent_requests: Result<usize, String>,
    pub builds: Vec<Build>,
    pub starts: Vec<Start>,
    /// GitHub #947: where its long prompts came from, and each one as cut.
    #[serde(default)]
    pub prompts: Prompts,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub long_prompts: Vec<LongPrompt>,
}

impl Record {
    /// The small card whose plan the run simulated; none for the whole card.
    pub fn small_card(&self) -> Option<SmallCard> {
        SmallCard::of(self.simulated_16gb, self.simulated_12gb)
    }
}

// ── the run's order ───────────────────────────────────────────────────────

/// The builds' starts in order, every other turn reversed, so that a drift of
/// the card falls on both alike.
pub fn mirrored(builds: usize, starts: usize) -> Vec<usize> {
    (0..starts).flat_map(|turn| (0..builds).map(move |b| if turn % 2 == 0 { b } else { builds - 1 - b })).collect()
}

#[derive(Debug, Clone)]
pub struct Options {
    pub out: PathBuf,
    pub artifact: String,
    /// The builds' names and servers, the one compared against first.
    pub builds: Vec<(String, String)>,
    /// GitHub #850: the artifact each build loads, in `builds`' order; a
    /// build past its end loads `artifact`.
    pub build_artifacts: Vec<String>,
    pub drafting: Vec<Arm>,
    /// How often each build is started for each way of drafting.
    pub starts: usize,
    /// How many requests "at once" is, each count written at temperature 0
    /// and 1; the most of them sets the lanes and reads long prompts at once.
    pub at_once: Vec<usize>,
    pub simulated_16gb: bool,
    /// GitHub #936: a 12 GB card's plan.
    pub simulated_12gb: bool,
    pub smoke: bool,
    /// What an answer may be long.
    pub reply_tokens: u32,
    pub long_tokens: u32,
    /// The longest prompt whose first token is timed; 0 for none.
    pub longest_tokens: u32,
    /// How many requests a figure of one request at a time is made of.
    pub samples: usize,
    /// The recorded agent session, and how many of its requests are sent.
    pub agent_trace: PathBuf,
    pub agent_requests: usize,
    /// Say which kernels share the GPU's time, from a launch a build under the
    /// profiler.
    pub kernels: bool,
    /// GitHub #886: the last build is the one before it started with the
    /// speed options on ([`SPEED_OPTIONS_WORDS`]), the comparison's second way.
    pub speed_options: bool,
    /// GitHub #832: how long after a lane began reading a prompt of
    /// [`Options::longest_tokens`] a short request is sent beside it.
    pub reading_head_start: Duration,
    /// GitHub #929: the cold prompts the start under the profiler reads
    /// alone, each after [`Options::read_gap`], for the prompt read stage by
    /// stage; none for no such table.
    pub read_tokens: Vec<u32>,
    pub read_gap: Duration,
    /// GitHub #947: where the long prompts come from, the text bank unless
    /// named.
    pub prompts: Prompts,
}

impl Options {
    pub fn new(out: PathBuf, artifact: String, builds: Vec<(String, String)>, agent_trace: PathBuf) -> Self {
        Self {
            out,
            artifact,
            builds,
            build_artifacts: Vec::new(),
            drafting: vec![Drafting::Off.into(), Drafting::Mtp.into(), Drafting::Dflash2.into()],
            starts: 2,
            at_once: vec![4],
            simulated_16gb: false,
            simulated_12gb: false,
            smoke: false,
            reply_tokens: 512,
            long_tokens: 8192,
            longest_tokens: 65_536,
            samples: 3,
            agent_trace,
            agent_requests: 6,
            kernels: true,
            speed_options: false,
            reading_head_start: Duration::from_secs(1),
            read_tokens: vec![16_384, 65_536],
            read_gap: Duration::from_nanos(2 * chain_budget::READ_GAP_NS),
            prompts: Prompts::Bank,
        }
    }

    /// The smallest run that uses every part of the command.
    pub fn smallest(mut self) -> Self {
        self.smoke = true;
        self.drafting = vec![Drafting::Mtp.into()];
        self.starts = 1;
        self.at_once = vec![2];
        self.reply_tokens = 128;
        self.long_tokens = 2048;
        self.longest_tokens = 0;
        self.samples = 1;
        self.agent_requests = 1;
        self.read_tokens = vec![2048];
        self
    }
}

/// Starts the builds' servers and stops them: `ignis-server`, or a test's
/// fake.
pub trait Servers {
    /// The load of `build` with `args`, once it serves, with the server's clock
    /// on; its output is `server.log` and `server.log.err` in `dir`.
    fn start(&mut self, build: usize, args: &[String], dir: &Path) -> Result<Launched, String>;
    /// The compilers seen at work while it ran.
    fn stop(&mut self) -> Vec<String>;
    /// How the kernels share the GPU's time while `drive` asks, from a start
    /// under the profiler; `drive` returns how many prompts it read alone
    /// last, which the shares leave out (GitHub #929).
    fn kernels(&mut self, build: usize, args: &[String], dir: &Path, drive: &mut dyn FnMut(&Launched) -> usize) -> Result<KernelShares, String>;
}

/// The context of every load: a recorded agent request is long.
const CONTEXT: u32 = 262_144;

/// GitHub #929: a 16 GB card's plan, the RTX 5060 Ti 16 GB's load of
/// Qwen4-35B-A3B's trellis file under Linux on the `rtx-16gb` profile at
/// 262,144 tokens, 4 lanes and the MTP head at 2 drafts: the VRAM budget it
/// planned in, and of it the CUDA context it measured. The budget counts the
/// context, which is larger on another host (about 452 MB on the RTX 5090
/// under Windows), so a load here plans in this budget less that context plus
/// its own: the bytes for everything else, the expert cache among them, are
/// the card's.
pub const CARD_16GB_BUDGET_BYTES: u64 = 15_004_925_952;
pub const CARD_16GB_CUDA_CONTEXT_BYTES: u64 = 139_591_680;
/// The lanes of a 16 GB card's plan.
pub const CARD_16GB_LANES: usize = 4;
/// The CUDA context a load is first given before one of the run's loads has
/// measured it: the server's own figure for the RTX 5090 under Windows.
pub const CUDA_CONTEXT_GUESS_BYTES: u64 = 452_595_712;

/// GitHub #936: a 12 GB card's plan, the RTX 5070's load of Qwen4-35B-A3B's
/// trellis file under Linux on the `rtx-12gb` profile at 262,144 tokens, 4
/// lanes, a 4,096-token chunk and the MTP head at 2 drafts (spec #853's
/// rental, 2026-12-09): the VRAM budget it planned in, 11.81 GB as the
/// rental's record kept it, to 10 MB. Its CUDA context was not recorded: the
/// RTX 5060 Ti 16 GB's under Linux stands for it, so the bytes for
/// everything else are 11,670,408,320.
pub const CARD_12GB_BUDGET_BYTES: u64 = 11_810_000_000;
pub const CARD_12GB_CUDA_CONTEXT_BYTES: u64 = CARD_16GB_CUDA_CONTEXT_BYTES;

/// GitHub #929, #936: a small card whose plan a run simulates by a VRAM
/// budget: the card's budget less its CUDA context plus this host's, on its
/// class's profile at the whole context, with the class's lanes and prompt
/// chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmallCard {
    Gb16,
    Gb12,
}

impl SmallCard {
    /// The card a run's flags name, the 16 GB one where both are.
    pub fn of(gb16: bool, gb12: bool) -> Option<Self> {
        if gb16 {
            Some(Self::Gb16)
        } else {
            gb12.then_some(Self::Gb12)
        }
    }

    /// "16 GB" or "12 GB".
    pub fn name(self) -> &'static str {
        match self {
            Self::Gb16 => "16 GB",
            Self::Gb12 => "12 GB",
        }
    }

    fn profile(self) -> &'static str {
        match self {
            Self::Gb16 => "rtx-16gb",
            Self::Gb12 => "rtx-12gb",
        }
    }

    /// The bytes of the card's budget past its CUDA context.
    pub fn rest_bytes(self) -> u64 {
        match self {
            Self::Gb16 => CARD_16GB_BUDGET_BYTES - CARD_16GB_CUDA_CONTEXT_BYTES,
            Self::Gb12 => CARD_12GB_BUDGET_BYTES - CARD_12GB_CUDA_CONTEXT_BYTES,
        }
    }

    /// The budget a load of the card's plan is given where its CUDA context
    /// is `context` bytes.
    pub fn budget(self, context: u64) -> u64 {
        self.rest_bytes() + context
    }

    /// Its class's lanes: both profiles' 4.
    fn lanes(self) -> usize {
        CARD_16GB_LANES
    }

    /// Its class's prompt chunk, which both builds' solo width is pinned to.
    fn prefill_chunk(self) -> u32 {
        match self {
            Self::Gb16 => 2048,
            Self::Gb12 => 4096,
        }
    }
}

impl Options {
    /// The most requests the run sends at once.
    fn most_at_once(&self) -> usize {
        self.at_once.iter().copied().max().unwrap_or(2)
    }

    /// The small card whose plan the run simulates; none for the whole card.
    pub fn small_card(&self) -> Option<SmallCard> {
        SmallCard::of(self.simulated_16gb, self.simulated_12gb)
    }
}

/// The flags of a load. Both builds run on the same ones, whatever their
/// profiles say; a build's own words come after them, and the server keeps the
/// last of a flag given twice, so a build may set its own solo width (GitHub
/// #929). A small card's plan (GitHub #929, #936) is its class's profile's,
/// at its lanes, its prompt chunk and the whole context, in
/// [`SmallCard::budget`] of `context`, the CUDA context this host's load
/// charges, with vision as the profile has it and KV-disk's files under the
/// run's directory.
pub fn launch_args(opts: &Options, arm: Arm, context: u64) -> Vec<String> {
    let (card, drafting) = (opts.small_card(), arm.drafting);
    let chunk = card.map_or(2048, SmallCard::prefill_chunk).to_string();
    let mut args: Vec<String> = [
        ("--profile", card.map_or("rtx5090", SmallCard::profile).to_string()),
        ("--model-max-context", CONTEXT.to_string()),
        ("--model-kv-format", "hq-e8-2b".to_string()),
        ("--model-prefill-chunk", chunk.clone()),
        ("--model-prefill-chunk-solo", chunk),
        ("--spec-decode-lanes", card.map_or_else(|| opts.most_at_once().max(8), SmallCard::lanes).to_string()),
        ("--spec-backend", drafting.flag().to_string()),
        // Every profile holds the whole table in RAM where the host has room (GitHub #929: a 16 GB card's
        // plan too, as its profile has it).
        ("--ngram-hot-bytes", "auto".to_string()),
        ("--server-request-timeout", "0".to_string()),
        ("--server-stream-timeout", "0".to_string()),
    ]
    .into_iter()
    .flat_map(|(flag, value)| [flag.to_string(), value])
    .collect();
    if card.is_none() {
        // The rtx5090 profile turns Qwen4-35B-A3B's vision on when its companion is beside the artifact; the
        // baseline has no vision there. The flag for every model is one both builds know, where the model's
        // own (`--qwen435ba3b-vision-enabled`) is unrecognized by a build older than the vision companion.
        args.extend(["--vision-enabled".to_string(), "false".to_string()]);
    }
    let window = match drafting {
        Drafting::Off => None,
        // GitHub #972: the profiles' window since Qwen's updated head.
        Drafting::Mtp => Some(arm.drafts.unwrap_or(7)),
        Drafting::Dflash2 => Some(arm.drafts.unwrap_or(7)),
    };
    if let Some(window) = window {
        args.extend(["--spec-draft-tokens".to_string(), window.to_string()]);
    }
    if let Some(rows) = arm.rows {
        args.extend(["--spec-draft-rows".to_string(), rows.to_string()]);
    }
    if let Some(card) = card {
        args.extend(["--vram-budget-bytes".to_string(), card.budget(context).to_string()]);
        args.extend(["--kv-disk-path".to_string(), opts.out.join("kv-disk").display().to_string()]);
    }
    args
}

/// GitHub #929: the CUDA context each build's loads measured, which its next
/// load's budget is set for; a build none of whose loads measured one yet
/// takes the last measured, else [`CUDA_CONTEXT_GUESS_BYTES`].
#[derive(Debug, Default)]
struct Contexts {
    of: BTreeMap<usize, u64>,
    last: Option<u64>,
    /// What a load under the profiler measured, the profiler's part in it.
    profiled: Option<u64>,
}

impl Contexts {
    fn of(&self, build: usize) -> u64 {
        self.of.get(&build).copied().or(self.last).unwrap_or(CUDA_CONTEXT_GUESS_BYTES)
    }

    fn measured(&mut self, build: usize, context: u64) {
        self.of.insert(build, context);
        self.last = Some(context);
    }
}

/// GitHub #929: whether a load planned `card`'s plan: its budget less the
/// CUDA context it measured is the card's, or what it measured instead.
fn context_of_plan(dir: &Path, card: SmallCard) -> Result<u64, Option<u64>> {
    let room = room(dir).ok_or(None)?;
    let context = room.cuda_context_bytes.ok_or(None)?;
    if room.budget_bytes.checked_sub(context) == Some(card.rest_bytes()) {
        Ok(context)
    } else {
        Err(Some(context))
    }
}

fn say(msg: &str) {
    eprintln!("{} qwen4-compare: {msg}", crate::time::utc_timestamp(crate::time::unix_now()));
}

/// Every start in turn, then each build's kernels; the record is on disk after
/// each.
pub fn run(opts: &Options, servers: &mut dyn Servers) -> Record {
    let now = || crate::time::utc_timestamp(crate::time::unix_now());
    let agent = agent_requests(opts);
    if let Err(e) = &agent {
        say(&format!("{e}: the rest is measured"));
    }
    let mut record = Record {
        schema: SCHEMA.to_string(),
        started_at: now(),
        finished_at: now(),
        artifact: opts.artifact.clone(),
        simulated_16gb: opts.small_card() == Some(SmallCard::Gb16),
        simulated_12gb: opts.small_card() == Some(SmallCard::Gb12),
        smoke: opts.smoke,
        long_tokens: opts.long_tokens,
        agent_requests: agent.as_ref().map(Vec::len).map_err(String::clone),
        builds: opts
            .builds
            .iter()
            .enumerate()
            .map(|(i, (name, server))| {
                let speed_options_of = (opts.speed_options && i + 1 == opts.builds.len()).then(|| i.checked_sub(1)).flatten();
                let artifact = Some(opts.build_artifacts.get(i).unwrap_or(&opts.artifact).clone());
                Build { name: name.clone(), server: server.clone(), kernels: None, no_kernels: None, traces: BTreeMap::new(), speed_options_of, artifact, no_reads: None, traced_plan: None }
            })
            .collect(),
        starts: Vec::new(),
        prompts: opts.prompts,
        long_prompts: Vec::new(),
    };
    let save = |record: &mut Record| {
        record.finished_at = now();
        let json = serde_json::to_string_pretty(record).expect("a record is JSON");
        if let Err(e) = std::fs::write(opts.out.join("qwen4-compare.json"), json + "\n") {
            say(&format!("the record was not written: {e}"));
        }
    };
    let agent = agent.unwrap_or_default();
    let mut contexts = Contexts::default();
    let mut long = LongPrompts::default();
    for &arm in &opts.drafting {
        for (turn, build) in mirrored(opts.builds.len(), opts.starts).into_iter().enumerate() {
            if record.starts.iter().any(|s| s.build == build && s.drafting == arm.drafting && s.skipped.is_some()) {
                continue;
            }
            // GitHub #886: a build older than the speed options refuses their switch, whatever it drafts with.
            if record.starts.iter().any(|s| s.build == build && s.skipped.as_deref().is_some_and(names_the_switch)) {
                continue;
            }
            let dir = opts.out.join(format!("{}-{}-{}", arm.dir(), turn + 1, opts.builds[build].0));
            say(&format!("{}, {}, start {}", opts.builds[build].0, arm.name(), turn + 1));
            let start = measure(opts, servers, build, arm, &dir, &agent, &mut contexts, &mut long);
            record.starts.push(start);
            record.long_prompts = long.named();
            save(&mut record);
        }
    }
    for build in 0..opts.builds.len() {
        let Some(budget) = budget_drafting(&record, build).filter(|_| opts.kernels) else { continue };
        // GitHub #886: the smallest run starts its second way once, and not under the profiler.
        if opts.smoke && record.builds[build].speed_options_of.is_some() {
            record.builds[build].no_kernels = Some("the smallest run does not start the speed options' way under the profiler".to_string());
            save(&mut record);
            continue;
        }
        // A build without the clock has no budget to split.
        let of_build = || record.starts.iter().filter(|s| s.build == build);
        if of_build().all(|s| s.writing.is_empty() && s.reading.is_empty() && s.short.is_empty()) {
            record.builds[build].no_kernels = Some("it has no budget to split, so it was not started under the profiler".to_string());
            save(&mut record);
            continue;
        }
        // GitHub #867: each other way of drafting it was measured with, so
        // that a drafted round's extra cost is split by kernels.
        let measured = |arm: Arm| of_build().any(|s| s.arm() == arm && !s.figures.is_empty());
        let arms: Vec<Arm> = std::iter::once(budget).chain(opts.drafting.iter().copied().filter(|&arm| arm != budget && measured(arm))).collect();
        for arm in arms {
            say(&format!("{}, {}, under the profiler", opts.builds[build].0, arm.name()));
            let dir = opts.out.join(format!("kernels-{}-{}", arm.dir(), opts.builds[build].0));
            // GitHub #929: the budget's start reads the cold prompts alone, for the read stage by stage.
            let reads: &[u32] = if arm == budget { &opts.read_tokens } else { &[] };
            // GitHub #929: a load under the profiler measures a CUDA context of its own (the profiler's
            // part in it): one that missed a small card's budget stops before its requests and starts again on
            // the context it measured, once, which the later builds' starts under the profiler are given.
            let (mut context, mut again) = (contexts.profiled.unwrap_or_else(|| contexts.of(build)), false);
            let (mut shares, asked, plan) = loop {
                let (mut asked, mut plan) = (Ok(Vec::new()), None);
                let args = traced_args(opts, arm, context);
                let shares = std::fs::create_dir_all(&dir).map_err(|e| e.to_string()).and_then(|()| {
                    servers.kernels(build, &args, &dir, &mut |launched| {
                        (plan, asked) = profiled(opts, launched, reads, opts.small_card().filter(|_| !again), &mut long);
                        asked.as_ref().map_or(0, Vec::len)
                    })
                });
                match plan.filter(|plan| opts.small_card().is_some_and(|card| !plan.is_of(card))) {
                    Some(missed) if !again => {
                        say(&format!("{}: the load under the profiler measured a CUDA context of {} bytes: started again on it", opts.builds[build].0, missed.cuda_context_bytes));
                        (context, again) = (missed.cuda_context_bytes, true);
                    }
                    _ => break (shares, asked, plan),
                }
            };
            if let Some(plan) = plan.filter(|plan| opts.small_card().is_some_and(|card| plan.is_of(card))) {
                contexts.profiled = Some(plan.cuda_context_bytes);
            }
            if arm == budget {
                record.builds[build].traced_plan = plan;
            }
            if let Ok(shares) = &mut shares {
                match named_reads(std::mem::take(&mut shares.reads), asked) {
                    Ok(named) => shares.reads = named,
                    Err(e) => record.builds[build].no_reads = Some(e),
                }
            }
            if arm == budget {
                match &shares {
                    Ok(shares) => record.builds[build].kernels = Some(shares.clone()),
                    Err(e) => record.builds[build].no_kernels = Some(e.clone()),
                }
            }
            record.builds[build].traces.insert(arm.dir(), shares);
            record.long_prompts = long.named();
            save(&mut record);
        }
    }
    record
}

/// GitHub #929: the trace's last bursts are the cold prompts the start under
/// the profiler read alone, in order, each named with what the bench asked
/// and the server counted; none where it read none.
fn named_reads(bursts: Vec<Read>, asked: Result<Vec<Asked>, String>) -> Result<Vec<Read>, String> {
    let asked = asked?;
    let Some(skip) = bursts.len().checked_sub(asked.len()) else {
        return Err(format!("the trace holds {} bursts of kernels, fewer than the {} prompts read alone", bursts.len(), asked.len()));
    };
    let named = bursts.into_iter().skip(skip).zip(asked).map(|(read, asked)| Read {
        tokens: asked.tokens,
        prompt_tokens: asked.prompt_tokens,
        cached_tokens: asked.cached_tokens,
        first_token_ms: Some(asked.first_token_ms),
        expert_bytes: asked.expert_bytes,
        graphs: asked.graphs,
        ..read
    });
    Ok(named.collect())
}

/// The flags of a load under the profiler: the MTP head's drafts its whole
/// window every round (`--spec-draft-column-cost 0`), because a node trace
/// stalls on the conditional nodes of the chain that decides how far it
/// drafts.
pub fn traced_args(opts: &Options, arm: Arm, context: u64) -> Vec<String> {
    let mut args = launch_args(opts, arm, context);
    if arm.drafting == Drafting::Mtp {
        args.extend(["--spec-draft-column-cost".to_string(), "0".to_string()]);
    }
    args
}

/// The requests of the recorded session a run sends, spread over the whole of
/// it.
fn agent_requests(opts: &Options) -> Result<Vec<Request>, String> {
    if !opts.agent_trace.is_file() {
        return Err(format!("no recorded agent requests at {}", opts.agent_trace.display()));
    }
    // A parse error quotes the line it fails on.
    let trace = Trace::from_path(&opts.agent_trace).map_err(|_| format!("{} is no trace", opts.agent_trace.display()))?;
    let (lines, wanted) = (trace.lines(), opts.agent_requests.min(trace.len()));
    Ok((0..wanted).map(|i| Request { max_tokens: opts.reply_tokens, stream: true, ..lines[i * lines.len() / wanted].request() }).collect())
}

#[allow(clippy::too_many_arguments)]
fn measure(opts: &Options, servers: &mut dyn Servers, build: usize, arm: Arm, dir: &Path, agent: &[Request], contexts: &mut Contexts, long: &mut LongPrompts) -> Start {
    let drafting = arm.drafting;
    let mut start = Start {
        build,
        drafting,
        rows: arm.rows,
        drafts: arm.drafts,
        figures: Vec::new(),
        writing: Vec::new(),
        reading: Vec::new(),
        short: Vec::new(),
        no_budget: None,
        skipped: None,
        errors: Vec::new(),
        void: Vec::new(),
        ngram_rows: None,
        drafted: Vec::new(),
        answers: Vec::new(),
        room: None,
        moved: Vec::new(),
    };
    // A start that never ran writes no log: an earlier run's is not its.
    let _ = std::fs::remove_dir_all(dir);
    if let Err(e) = std::fs::create_dir_all(dir) {
        start.errors.push(format!("{}: {e}", dir.display()));
        return start;
    }
    let mut started = servers.start(build, &launch_args(opts, arm, contexts.of(build)), dir);
    // GitHub #929: a load of a small card's plan that measured another CUDA context than its budget was set
    // for starts again on the one it measured, once.
    let card = opts.small_card();
    if let (Some(card), Ok(_)) = (card, &started) {
        if let Err(Some(measured)) = context_of_plan(dir, card) {
            start.void.extend(servers.stop().into_iter().map(|build| format!("a build ran beside it: {build}")));
            contexts.measured(build, measured);
            say(&format!("{}: the load measured a CUDA context of {measured} bytes: started again on it", opts.builds[build].0));
            started = servers.start(build, &launch_args(opts, arm, measured), dir);
        }
    }
    match started {
        Ok(launched) => {
            if let Some(card) = card {
                match context_of_plan(dir, card) {
                    Ok(context) => contexts.measured(build, context),
                    Err(measured) => start.void.push(format!(
                        "the load did not plan a {} card's budget: its budget less its CUDA context{} is not {} bytes",
                        card.name(),
                        measured.map_or(String::new(), |m| format!(" of {m} bytes")),
                        card.rest_bytes()
                    )),
                }
            }
            if let Err(e) = own_config(dir) {
                start.void.push(e);
            }
            match ngram_rows(dir) {
                Some(rows) => start.ngram_rows = Some(rows),
                None => start.void.push("the load does not say how many n-gram rows it held in RAM".to_string()),
            }
            start.room = room(dir);
            Client::new(&launched, dir).measure(opts, agent, &mut start, long);
        }
        Err(e) => match refused_drafter(dir).filter(|_| drafting == Drafting::Dflash2).or_else(|| refused_switch(dir)) {
            Some(refusal) => start.skipped = Some(refusal),
            None => start.errors.push(e),
        },
    }
    start.void.extend(servers.stop().into_iter().map(|build| format!("a build ran beside it: {build}")));
    start
}

/// The server's refusal to draft with DFlash2, when its output holds one: an
/// event's error, or a line of its standard error, that names it.
fn refused_drafter(dir: &Path) -> Option<String> {
    let read = |log: &str| std::fs::read_to_string(dir.join(log)).unwrap_or_default();
    let names = |text: &str| text.to_ascii_lowercase().contains("dflash2");
    let logged = crate::qwen4::events(&read("server.log")).into_iter().find_map(|(_, attributes)| attributes["error"].as_str().filter(|e| names(e)).map(str::to_string));
    logged.or_else(|| read("server.log.err").lines().find(|l| names(l)).map(|l| l.trim().to_string()))
}

/// GitHub #886: a server's refusal of the speed options' switch, a build older
/// than it: the line of its standard error that names it.
fn refused_switch(dir: &Path) -> Option<String> {
    let err = std::fs::read_to_string(dir.join("server.log.err")).unwrap_or_default();
    err.lines().find(|line| names_the_switch(line)).map(|line| line.trim().to_string())
}

fn names_the_switch(text: &str) -> bool {
    text.contains(SPEED_OPTIONS_WORDS[0])
}

/// The n-gram rows the load held in RAM, from its `ignis.ngram.hot_rows` event.
fn ngram_rows(dir: &Path) -> Option<NgramRows> {
    let log = std::fs::read_to_string(dir.join("server.log")).unwrap_or_default();
    let event = crate::qwen4::events(&log).into_iter().find(|e| e.0 == "ignis.ngram.hot_rows")?.1;
    Some(NgramRows { hot_bytes: event["hot_bytes"].as_u64()?, whole_table: event["whole_table"].as_bool()? })
}

/// GitHub #850: the room the load planned, from its last
/// `ignis.runtime.flash_next_plan` event; `None` where it wrote none. GitHub
/// #863: with what its last `ignis.runtime.flash_next_host_plan` event pins.
fn room(dir: &Path) -> Option<Room> {
    let log = std::fs::read_to_string(dir.join("server.log")).unwrap_or_default();
    let events = crate::qwen4::events(&log);
    let last = |name: &str| events.iter().rev().find(|e| e.0 == name).map(|e| &e.1);
    let plan = last("ignis.runtime.flash_next_plan")?;
    let host = last("ignis.runtime.flash_next_host_plan");
    let loaded = last("ignis.model.loaded");
    let bytes = |key: &str| plan[key].as_u64();
    Some(Room {
        cuda_context_bytes: bytes("cuda_context_bytes"),
        cuda_context_source: plan["cuda_context_source"].as_str().map(str::to_string),
        max_context: bytes("max_context"),
        lanes: bytes("lanes"),
        prefill_chunk_solo: loaded.and_then(|loaded| loaded["prefill_chunk_solo"].as_u64()),
        kv_pool_tokens: bytes("kv_pool_tokens")?,
        kv_pool_bytes: bytes("kv_pool_bytes")?,
        expert_cache_bytes: bytes("expert_cache_bytes")?,
        budget_bytes: bytes("budget_bytes")?,
        adapted: plan["adapted"].as_str().unwrap_or("").to_string(),
        host_pinned_bytes: host.and_then(|host| host["planned_bytes"].as_u64()),
        expert_pool_bytes: host.and_then(|host| host["expert_pool_bytes"].as_u64()),
    })
}

/// The load read the run's own config file, and no other.
fn own_config(dir: &Path) -> Result<(), String> {
    let log = std::fs::read_to_string(dir.join("server.log")).unwrap_or_default();
    let source = crate::qwen4::events(&log).into_iter().find(|e| e.0 == "ignis.config.source").map(|e| e.1);
    match source {
        Some(source) if source["source"] == "explicit" => Ok(()),
        Some(source) => Err(format!("the load read a config file that is not the run's: {}", source["path"])),
        None => Err("the load does not say which config file it read".to_string()),
    }
}

fn unix_us() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_micros() as u64)
}

fn chat(id: String, messages: Value, max_tokens: u32) -> Request {
    Request {
        id,
        class: RequestClass::Main,
        prompt: serde_json::json!({ "messages": messages }).to_string(),
        max_tokens,
        stream: true,
        include_usage: true,
        enable_thinking: Some(false),
        images: Vec::new(),
    }
}

fn one_message(text: &str) -> Value {
    serde_json::json!([{ "role": "user", "content": text }])
}

/// The short requests a run writes answers to; each `variant` is a text of its
/// own.
const WRITTEN: [&str; 4] = ["code", "JSON", "conversation", "prose"];

fn written(kind: &str, variant: usize) -> Value {
    match kind {
        "code" => {
            let ask = LONG_REPLIES[variant % LONG_REPLIES.len()].1.trim();
            one_message(&format!("{ask}\n\nEnd with usage example {}.", variant + 1))
        }
        "JSON" => short_messages(Text::Json, variant + 1),
        "conversation" => short_messages(Text::Conv, variant + 1),
        _ => short_messages(Text::Prose, variant + 1),
    }
}

/// Every token after the first over the time they took, of requests each sent
/// alone.
fn speed(outcomes: &[Outcome]) -> Option<f64> {
    let last = |o: &Outcome| o.token_times_ms.last().copied().unwrap_or(o.ttft_ms);
    let tokens: f64 = outcomes.iter().map(|o| f64::from(o.n_tokens.saturating_sub(1))).sum();
    let ms: f64 = outcomes.iter().map(|o| last(o) - o.ttft_ms).sum();
    (ms > 0.0 && tokens > 0.0).then(|| tokens * 1000.0 / ms)
}

/// The tokens after each reply's first, and the seconds from the first reply's
/// first chunk to the last one's last, of requests written together.
fn written_together(outcomes: &[Outcome]) -> (f64, f64) {
    let last = |o: &Outcome| o.token_times_ms.last().copied().unwrap_or(o.ttft_ms);
    let tokens: f64 = outcomes.iter().map(|o| f64::from(o.n_tokens.saturating_sub(1))).sum();
    let ms = outcomes.iter().map(last).fold(0.0, f64::max) - outcomes.iter().map(|o| o.ttft_ms).fold(f64::INFINITY, f64::min);
    (tokens, ms.max(0.0) / 1000.0)
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// What a request's failure may say: a server's error can quote the prompt.
fn status_of(error: &str) -> String {
    let code = error.split_once("-> ").and_then(|(_, rest)| rest.get(..3)).filter(|code| code.bytes().all(|b| b.is_ascii_digit()));
    code.map_or("it did not answer".to_string(), |code| format!("the server answered {code}"))
}


#[cfg(test)]
mod tests {
    use super::*;

    /// A reply streamed as the server sends it, read by the client's reader,
    /// and its tool calls.
    fn streamed(chunks: &[Value]) -> (Outcome, Vec<ToolCall>) {
        let sse: String = chunks.iter().map(|c| format!("data: {c}\n\n")).collect::<String>() + "data: [DONE]\n\n";
        let mut calls = Vec::new();
        let outcome = crate::client::read_sse_stream_with(sse.as_bytes(), "test", std::time::Instant::now(), &mut |_| true, &mut |chunk, _| {
            tool_calls_in(chunk, &mut calls)
        })
        .unwrap();
        (outcome, calls)
    }

    fn delta(delta: Value) -> Value {
        serde_json::json!({ "choices": [{ "index": 0, "delta": delta }] })
    }

    fn call(index: u64, name: Option<&str>, arguments: &str) -> Value {
        let mut function = serde_json::json!({ "arguments": arguments });
        if let Some(name) = name {
            function["name"] = name.into();
        }
        delta(serde_json::json!({ "tool_calls": [{ "index": index, "function": function }] }))
    }

    #[test]
    fn an_answers_sha256_holds_its_text_its_reasoning_and_its_tool_calls_each_apart() {
        let sha = |chunks: &[Value]| {
            let (outcome, calls) = streamed(chunks);
            answer_sha256(&outcome, &calls)
        };
        let text = |reasoning: &str, content: &str| [delta(serde_json::json!({ "reasoning_content": reasoning })), delta(serde_json::json!({ "content": content }))];
        let [thought, said] = text("b", "a");
        // A call's arguments in two chunks are the call's arguments.
        let answer = sha(&[thought.clone(), said.clone(), call(0, Some("read"), "{\"path\":"), call(0, None, "\"a\"}")]);
        assert_eq!(answer, sha(&[thought.clone(), said.clone(), call(0, Some("read"), "{\"path\":\"a\"}")]));
        assert_eq!(streamed(&[call(0, Some("read"), "{\"path\":"), call(0, None, "\"a\"}")]).1, [ToolCall { name: "read".to_string(), arguments: "{\"path\":\"a\"}".to_string() }]);
        // Text moved from the reasoning to the answer, another argument,
        // another tool, a second call: each another answer.
        let [none, both] = text("", "ab");
        let others = [
            sha(&[none, both, call(0, Some("read"), "{\"path\":\"a\"}")]),
            sha(&[thought.clone(), said.clone(), call(0, Some("read"), "{\"path\":\"b\"}")]),
            sha(&[thought.clone(), said.clone(), call(0, Some("write"), "{\"path\":\"a\"}")]),
            sha(&[thought, said, call(0, Some("read"), "{\"path\":\"a\"}"), call(1, Some("read"), "{}")]),
        ];
        let distinct: BTreeSet<&String> = others.iter().chain([&answer]).collect();
        assert_eq!(distinct.len(), 5, "{others:?}");
    }

    /// `start` drafting so, with its answers: (request, sha256).
    fn answered(mut start: Start, drafting: Drafting, answers: &[(&str, &str)]) -> Start {
        start.drafting = drafting;
        start.answers = answers.iter().map(|&(request, sha256)| Answer { request: request.to_string(), sha256: sha256.to_string(), tokens: 512 }).collect();
        start
    }

    #[test]
    fn answers_are_held_to_the_baselines_and_a_drafters_to_no_draftings_and_a_difference_is_flagged_before_any_timing() {
        let same = [("code 1", "aa"), ("agent request 1", "bb")];
        let starts = vec![
            answered(start(0, 100.0, 1.0), Drafting::Off, &same),
            answered(start(1, 100.0, 1.0), Drafting::Off, &same),
            // This one's agent request failed.
            answered(start(1, 100.0, 1.0), Drafting::Off, &same[..1]),
            answered(start(0, 100.0, 1.0), Drafting::Off, &same),
            answered(start(0, 100.0, 1.0), Drafting::Mtp, &same),
            answered(start(1, 100.0, 1.0), Drafting::Mtp, &[("code 1", "aa"), ("agent request 1", "cc")]),
        ];
        let text = render(&record(starts));
        let line = |against: &str, of: &str| format!("\nAnswers identical to {against}, each request sent alone at temperature 0: {of}.\n");
        let (plain, drafted) = text.split_once("## Drafting: the MTP head").expect("two ways of drafting");
        assert!(plain.contains(&line("the baseline's (its first start)", "A 2 of 2; B 3 of 4, not agent request 1, answered by one alone")), "{text}");
        assert!(!plain.contains("Answers identical to no drafting's"), "no drafting is not held to itself: {text}");
        // A's only start with the MTP head is the baseline's own.
        assert!(drafted.contains(&line("the baseline's (its first start)", "B 1 of 2, not agent request 1")), "{text}");
        assert!(drafted.contains(&line("no drafting's (the build's own first start without drafting)", "A 2 of 2; B 1 of 2, not agent request 1")), "{text}");
        let flag = text.find("ANSWERS DIFFER, read before any timing").expect("flagged");
        assert!(flag < text.find("## Drafting").unwrap(), "{text}");
        let flagged = [
            "- B, no drafting, against the baseline's: agent request 1, answered by one alone\n",
            "- B, the MTP head, against the baseline's: agent request 1\n",
            "- B, the MTP head, against no drafting's: agent request 1\n",
        ];
        let named = text.find(&flagged.concat()).expect("each request that differs, by name");
        assert!(flag < named && named < text.find("## Drafting").unwrap(), "{text}");

        // A record saved before #867 keeps none, and its tables are as they were.
        let older = render(&record(vec![start(0, 100.0, 1.0), start(1, 110.0, 1.0)]));
        for added in ["Answers identical", "ANSWERS DIFFER", "A verify round against"] {
            assert!(!older.contains(added), "{added}: {older}");
        }
    }

    /// A request's rounds' graphs: (kind, launches, ms of their pieces' work,
    /// ms of it to their first nodes).
    fn rounds(graphs: &[(&str, u64, f64, f64)]) -> Spent {
        let graphs = graphs.iter().map(|&(kind, n, worked_ms, card_ms)| (kind.to_string(), chain_budget::Graphs { n, worked_ms, card_ms })).collect();
        Spent { wall_ms: 1.0, units: 1.0, gpu_ms: 1.0, parts: BTreeMap::new(), graphs }
    }

    #[test]
    fn a_drafters_section_sets_its_verify_round_against_a_plain_round_split_by_each_ways_trace() {
        use chain_budget::{COMMIT, PASS, ROUND};
        let mut off = start(0, 100.0, 1.0);
        off.drafting = Drafting::Off;
        off.writing = vec![rounds(&[(ROUND, 60, 198.0, 6.0)]), rounds(&[(ROUND, 40, 132.0, 4.0)])];
        let mut mtp = start(0, 100.0, 1.0);
        mtp.writing = vec![rounds(&[(PASS, 50, 230.0, 5.0), (COMMIT, 50, 35.0, 5.0)])];
        let mut record = record(vec![off, mtp]);
        let plain = KernelShares { graphs: BTreeMap::from([(ROUND.to_string(), vec![("experts".to_string(), 1.0)])]), ..KernelShares::default() };
        record.builds[0].traces =
            BTreeMap::from([("off".to_string(), Ok(plain)), ("mtp".to_string(), Err("the profiler wrote no capture within 300 s".to_string()))]);
        let text = render(&record);
        let (plain, drafted) = text.split_once("## Drafting: the MTP head").expect("two ways of drafting");
        assert!(!plain.contains("A verify round against"), "no drafted round without drafting: {text}");
        // The pass's trace is not there, so its columns are not split by stage.
        for row in [
            "| verify columns, not split by kernels | +1.300 | - |",
            "| the drafter and the commit, not split by kernels | +0.600 | - |",
            "| extra over a plain round | +2.000 | - |",
            "| verify rounds | 50 | - |",
        ] {
            assert!(drafted.contains(row), "{row}: {text}");
        }
        assert!(drafted.contains("A, the MTP head: not split by kernels: the profiler wrote no capture within 300 s\n"), "{text}");
    }

    #[test]
    fn the_starts_go_in_mirrored_order() {
        assert_eq!(mirrored(2, 2), [0, 1, 1, 0]);
        assert_eq!(mirrored(2, 3), [0, 1, 1, 0, 0, 1]);
        assert_eq!(mirrored(1, 2), [0, 0]);
    }

    fn start(build: usize, writing: f64, first_token: f64) -> Start {
        Start {
            build,
            drafting: Drafting::Mtp,
            figures: vec![
                Figure { measure: "writing code".to_string(), unit: Unit::TokensPerSecond, value: writing },
                Figure { measure: "first token of a short prompt".to_string(), unit: Unit::Seconds, value: first_token },
            ],
            writing: Vec::new(),
            reading: Vec::new(),
            short: Vec::new(),
            no_budget: None,
            skipped: None,
            errors: Vec::new(),
            void: Vec::new(),
            ngram_rows: None,
            rows: None,
            drafts: None,
            drafted: Vec::new(),
            answers: Vec::new(),
            room: None,
            moved: Vec::new(),
        }
    }

    fn record(starts: Vec<Start>) -> Record {
        Record {
            schema: SCHEMA.to_string(),
            started_at: "2026-12-05T08:00:00Z".to_string(),
            finished_at: "2026-12-05T09:00:00Z".to_string(),
            artifact: "qwen4.ninfer".to_string(),
            simulated_16gb: false,
            simulated_12gb: false,
            smoke: false,
            long_tokens: 8192,
            agent_requests: Ok(6),
            builds: ["A", "B"]
                .map(|name| Build { name: name.to_string(), server: format!("{name}.exe"), kernels: None, no_kernels: None, traces: BTreeMap::new(), speed_options_of: None, artifact: None, no_reads: None, traced_plan: None })
                .to_vec(),
            starts,
            prompts: Prompts::Bank,
            long_prompts: Vec::new(),
        }
    }

    /// GitHub #886: the last build again with the speed options on has a
    /// column of its own, held against the build it is of; its answers, whose
    /// bits the options move, are held to its own no drafting's alone.
    #[test]
    fn the_speed_options_way_has_its_own_column_held_against_the_build_it_is_of() {
        let mut starts = Vec::new();
        for (build, writing, sha) in [(0, 100.0, "aa"), (1, 110.0, "aa"), (2, 130.0, "ff"), (2, 132.0, "ff"), (1, 112.0, "aa"), (0, 104.0, "aa")] {
            starts.push(answered(start(build, writing, 1.0), Drafting::Mtp, &[("code 1", sha)]));
            starts.push(answered(start(build, writing, 1.0), Drafting::Off, &[("code 1", sha)]));
        }
        let mut record = record(starts);
        let twin = Build { name: "B-speed-options".to_string(), server: "B.exe with --speed-options on".to_string(), speed_options_of: Some(1), ..record.builds[1].clone() };
        record.builds.push(twin);
        let table = figures(&record, Drafting::Mtp.into());
        let rows: Vec<&str> = table.lines().collect();
        assert_eq!(rows[2], "| measure | A | B | B-speed-options | B against A | B-speed-options against B |");
        assert_eq!(rows[3], "|---|--:|--:|--:|--:|--:|");
        assert!(rows[4].starts_with("| writing code, tok/s | 102.0 (3.9%) | 111.0 (1.8%) | 131.0 (1.5%) | **faster**, +8.8% | **faster**, +18.0% |"), "{table}");
        let text = render(&record);
        assert!(!text.contains("ANSWERS DIFFER"), "the speed options move bits by design: {text}");
        assert!(text.contains("Answers identical to the baseline's (its first start), each request sent alone at temperature 0: A 1 of 1; B 2 of 2.\n"), "{text}");
        assert!(text.contains("no drafting's (the build's own first start without drafting), each request sent alone at temperature 0: A 2 of 2; B 2 of 2; B-speed-options 2 of 2.\n"), "{text}");
        // A record saved before #886 has no such build.
        let older: Build = serde_json::from_str(r#"{"name":"A","server":"A.exe","kernels":null,"no_kernels":null}"#).unwrap();
        assert_eq!(older.speed_options_of, None);
    }

    /// GitHub #886: a build older than the switch refuses it at its start, by
    /// the flag, which skips its starts with the refusal rather than failing
    /// the run; a start that failed otherwise is not that refusal.
    #[test]
    fn a_build_older_than_the_switch_is_skipped_with_its_refusal() {
        let dir = std::env::temp_dir().join(format!("ignis-bench-qwen4-switch-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let refusal = "error: unrecognized flag `--speed-options` (`ignis-server help --fields` lists every one)";
        std::fs::write(dir.join("server.log.err"), format!("\n{refusal}\n")).unwrap();
        assert_eq!(refused_switch(&dir).as_deref(), Some(refusal));
        std::fs::write(dir.join("server.log.err"), "error: the artifact is not there\n").unwrap();
        assert_eq!(refused_switch(&dir), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_figure_is_the_mean_of_a_builds_starts_and_says_how_far_apart_they_were() {
        // A B B A: A writes 100 and 104 tok/s, B 110 and 112; B's first token
        // takes 1.2 s against A's 1.0.
        let table = figures(&record(vec![start(0, 100.0, 1.0), start(1, 110.0, 1.2), start(1, 112.0, 1.2), start(0, 104.0, 1.0)]), Drafting::Mtp.into());
        let rows: Vec<&str> = table.lines().collect();
        assert_eq!(rows[2], "| measure | A | B | B against A |");
        // The spread is the larger of the 95% interval (4.3%) and the starts'
        // ranges (3.9%).
        assert_eq!(rows[4], "| writing code, tok/s | 102.0 (3.9%) | 111.0 (1.8%) | **faster**, +8.8% |");
        assert_eq!(rows[5], "| first token of a short prompt, s | 1.000 (0.0%) | 1.200 (0.0%) | **slower**, +20.0% |");
    }

    /// GitHub #829: what a phase drafted, position by position, is the change
    /// of the server's per-position counters across it; a server that has run
    /// no verify round yet exports none, and its phase starts from zero.
    #[test]
    fn a_phase_counts_the_drafts_each_position_verified_and_committed() {
        let read = |rounds: u64, verified: [u64; 3], committed: [u64; 3]| {
            let mut text = format!("ignis_speculative_rounds_total {rounds}\n");
            for (j, (v, c)) in verified.iter().zip(&committed).enumerate() {
                text.push_str(&format!("ignis_speculative_position_drafted_total{{position=\"{}\"}} {v}\n", j + 1));
                text.push_str(&format!("ignis_speculative_position_accepted_total{{position=\"{}\"}} {c}\n", j + 1));
            }
            Metrics::parse(&text)
        };
        let before = read(10, [10, 10, 10], [8, 5, 2]);
        let after = read(30, [30, 30, 20], [24, 15, 6]);
        let code = Drafted { what: "code".to_string(), rounds: 20, verified_at: vec![20, 20, 10], committed_at: vec![16, 10, 4] };
        assert_eq!(Drafted::between("code", &before, &after), Some(code));
        let fresh = Drafted::between("JSON", &Metrics::parse(""), &after).expect("counted from zero");
        assert_eq!((fresh.rounds, fresh.committed_at), (30, vec![24, 15, 6]));
        assert_eq!(Drafted::between("prose", &before, &Metrics::parse("")), None, "no counters after the phase: nothing to say");
    }

    /// The drafts table: by phase and build, the rounds, the tokens a round
    /// commits (its own and the drafts), and the share of the rounds that
    /// verified a draft at each position which committed it, a build's starts
    /// summed.
    #[test]
    fn the_drafts_table_gives_tokens_a_round_and_each_positions_share() {
        let drafted = |what: &str| Drafted { what: what.to_string(), rounds: 20, verified_at: vec![20, 20, 10], committed_at: vec![16, 10, 4] };
        let mut starts = vec![start(0, 100.0, 1.0), start(0, 100.0, 1.0), start(1, 100.0, 1.0)];
        starts[0].drafted = vec![drafted("code"), drafted("prose")];
        starts[1].drafted = vec![drafted("code")];
        let table = drafts_table(&record(starts), Drafting::Mtp.into());
        let rows: Vec<&str> = table.lines().collect();
        assert_eq!(rows[2], "| written | build | rounds | tokens a round | 1 | 2 | 3 |", "{table}");
        assert_eq!(rows[4], "| code | A | 40 | 2.50 | 0.80 | 0.50 | 0.40 |", "{table}");
        assert_eq!(rows[5], "| prose | A | 20 | 2.50 | 0.80 | 0.50 | 0.40 |", "{table}");
        assert_eq!(rows.len(), 6, "B drafted nothing it counted: no row of its own\n{table}");
        assert_eq!(drafts_table(&record(vec![start(0, 100.0, 1.0)]), Drafting::Mtp.into()), "", "no counts, no table");
    }

    #[test]
    fn a_difference_the_starts_spread_covers_is_none() {
        let table = figures(&record(vec![start(0, 100.0, 1.0), start(1, 104.0, 1.0), start(1, 106.0, 1.0), start(0, 110.0, 1.0)]), Drafting::Mtp.into());
        assert!(table.contains("| writing code, tok/s | 105.0 (9.5%) | 105.0 (1.9%) | +0.0%, the same within 9.5% |"), "{table}");
        let one = figures(&record(vec![start(0, 100.0, 1.0), start(1, 120.0, 1.0)]), Drafting::Mtp.into());
        assert!(one.contains("| 100.0 (one start) | 120.0 (one start) | +20.0%, too few starts to say |"), "{one}");
    }

    /// GitHub #972: the MTP head's arm drafts the profiles' window unless it
    /// names its own, and the round costs stay the profile's.
    #[test]
    fn the_mtp_arm_drafts_the_profiles_window_unless_it_names_its_own() {
        let opts = Options::new(PathBuf::from("out"), "a.ignis".into(), Vec::new(), PathBuf::from("trace.jsonl"));
        let window = |arm: &str| {
            let args = launch_args(&opts, Arm::parse(arm).unwrap(), 0);
            let at = args.iter().position(|a| a == "--spec-draft-tokens");
            assert!(!args.iter().any(|a| a.contains("cost")), "{args:?}");
            at.map(|i| args[i + 1].clone())
        };
        assert_eq!(window("mtp").as_deref(), Some("7"));
        assert_eq!(window("mtp:drafts=2").as_deref(), Some("2"));
        assert_eq!(window("off"), None);
    }

    #[test]
    fn an_arm_names_its_drafter_and_may_name_a_row_budget() {
        assert_eq!(Arm::parse("dflash2"), Ok(Arm { drafting: Drafting::Dflash2, rows: None, drafts: None }));
        assert_eq!(Arm::parse("dflash2:rows=7"), Ok(Arm { drafting: Drafting::Dflash2, rows: Some(7), drafts: None }));
        assert_eq!(Arm::parse("off"), Ok(Drafting::Off.into()));
        // GitHub #882: a window of its own, alone or beside a row budget.
        assert_eq!(Arm::parse("mtp:drafts=3"), Ok(Arm { drafting: Drafting::Mtp, rows: None, drafts: Some(3) }));
        assert_eq!(Arm::parse("mtp:drafts=3:rows=8"), Ok(Arm { drafting: Drafting::Mtp, rows: Some(8), drafts: Some(3) }));
        for refused in ["dflash2:rows=x", "off:rows=4", "mtp:window=3", "eagle", "off:drafts=2", "mtp:drafts=0", "mtp:drafts=3:drafts=4", "mtp:drafts=3:", "mtp:drafts=3,rows=8"] {
            assert!(Arm::parse(refused).is_err(), "{refused}");
        }
    }

    /// GitHub #854: a build's own `IGNIS_` variables reach its timed starts,
    /// beside the server's clock, and its start under the profiler, alone;
    /// another build's do not.
    #[test]
    fn a_builds_own_variables_reach_both_its_starts() {
        let launcher = || {
            crate::expert_cache::ServerLauncher::of_model(
                "qwen4-35b-a3b",
                PathBuf::from("ignis-server.exe"),
                PathBuf::from("q.ninfer"),
                PathBuf::from("config.yaml"),
                18811,
                19811,
                Vec::new(),
                std::time::Duration::from_secs(1),
            )
        };
        let fixed = vec![("IGNIS_FN_FIXED_SLOTS".to_string(), "0".to_string())];
        let servers = IgnisServers::new(vec![launcher(), launcher()], None).with_env(vec![fixed.clone(), Vec::new()]);
        let clock = ("IGNIS_ROUND_TIMING".to_string(), "1".to_string());
        assert_eq!(servers.timed_env(0), vec![clock.clone(), fixed[0].clone()]);
        assert_eq!(servers.profiled_env(0), fixed);
        assert_eq!(servers.timed_env(1), vec![clock]);
        assert!(servers.profiled_env(1).is_empty());
        // A run that names no variable gives every build none of its own.
        assert!(IgnisServers::new(vec![launcher()], None).profiled_env(0).is_empty());
    }

    #[test]
    fn the_profiled_server_is_found_by_its_port() {
        let netstat = "
  Proto  Local Address          Foreign Address        State           PID
  TCP    0.0.0.0:135            0.0.0.0:0              LISTENING       1208
  TCP    127.0.0.1:18811        127.0.0.1:50001        ESTABLISHED     77
  TCP    127.0.0.1:18811        0.0.0.0:0              LISTENING       4242
  TCP    127.0.0.1:188111       0.0.0.0:0              LISTENING       9
";
        assert_eq!(listener_of(netstat, 18811), Some(4242));
        assert_eq!(listener_of(netstat, 19811), None);
    }

    #[test]
    fn a_failed_request_says_its_status_and_never_what_the_server_quoted() {
        assert_eq!(status_of("POST http://127.0.0.1:1/v1/chat/completions -> 400 Bad Request: the prompt was 'secret'"), "the server answered 400");
        assert_eq!(status_of("POST http://127.0.0.1:1/v1/chat/completions failed: connection refused"), "it did not answer");
    }
}
