//! Two builds of the server compared on Qwen4-35B-A3B (GitHub #811,
//! `make bench-qwen4-compare`): which writes faster and answers sooner, and
//! where the time of each goes ([`crate::chain_budget`]).
//!
//! The tables are functions of the [`Record`], so their tests need no card and
//! a saved record is rendered again. The recorded agent requests never leave
//! the machine: the record holds no text of theirs, and no error's.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::chain_budget::{self, Budget, KernelShares, Shares, Spent, Timed};
use crate::client::{Endpoint, HttpEndpoint, Outcome, Request};
use crate::expert_cache::{Launched, BUDGET_16GB_BYTES};
use crate::round_arms::{compare, short_messages, ArmStat, Text};
use crate::sampling::Sampling;
use crate::small_card::{Metrics, ServerTemplate, LONG_REPLIES};
use crate::trace::{RequestClass, Trace};
use crate::ttft::{generate_run_prompt_sets, median, PromptSetSpec};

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
/// (`--spec-draft-rows`), so that one build tries how many lanes draft.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Arm {
    pub drafting: Drafting,
    pub rows: Option<u32>,
}

impl From<Drafting> for Arm {
    fn from(drafting: Drafting) -> Self {
        Self { drafting, rows: None }
    }
}

impl Arm {
    /// `off`, `mtp`, `dflash2`, or a drafter at a row budget: `dflash2:rows=7`.
    pub fn parse(raw: &str) -> Result<Self, String> {
        let (drafter, budget) = raw.split_once(':').map_or((raw, None), |(d, b)| (d, Some(b)));
        let drafting = Drafting::parse(drafter)?;
        let Some(budget) = budget else { return Ok(drafting.into()) };
        let rows = budget.strip_prefix("rows=").and_then(|n| n.parse::<u32>().ok());
        match rows {
            Some(_) if drafting == Drafting::Off => Err(format!("--drafting {raw}: no drafter, no row budget")),
            Some(rows) => Ok(Self { drafting, rows: Some(rows) }),
            None => Err(format!("--drafting {raw}: a drafter takes `:rows=<n>` and nothing else")),
        }
    }

    fn name(self) -> String {
        match self.rows {
            Some(rows) => format!("{}, a row budget of {rows}", self.drafting.name()),
            None => self.drafting.name().to_string(),
        }
    }

    /// The start's directory name.
    fn dir(self) -> String {
        match self.rows {
            Some(rows) => format!("{}-rows{rows}", self.drafting.flag()),
            None => self.drafting.flag().to_string(),
        }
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
    /// GitHub #829: what each phase's verify rounds drafted, position by
    /// position.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub drafted: Vec<Drafted>,
}

impl Start {
    pub fn arm(&self) -> Arm {
        Arm { drafting: self.drafting, rows: self.rows }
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
    /// the profiler.
    pub kernels: Option<KernelShares>,
    /// Why it has none.
    pub no_kernels: Option<String>,
}

pub const SCHEMA: &str = "ignis-qwen4-compare/1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Record {
    pub schema: String,
    pub started_at: String,
    pub finished_at: String,
    pub artifact: String,
    /// A 16 GB card simulated by a VRAM budget.
    pub simulated_16gb: bool,
    /// A run to see that the command works: never a measurement.
    pub smoke: bool,
    pub long_tokens: u32,
    /// The recorded agent requests, or why none was sent.
    pub agent_requests: Result<usize, String>,
    pub builds: Vec<Build>,
    pub starts: Vec<Start>,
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
    pub drafting: Vec<Arm>,
    /// How often each build is started for each way of drafting.
    pub starts: usize,
    /// How many requests "at once" is, each count written at temperature 0
    /// and 1; the most of them sets the lanes and reads long prompts at once.
    pub at_once: Vec<usize>,
    pub simulated_16gb: bool,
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
}

impl Options {
    pub fn new(out: PathBuf, artifact: String, builds: Vec<(String, String)>, agent_trace: PathBuf) -> Self {
        Self {
            out,
            artifact,
            builds,
            drafting: vec![Drafting::Off.into(), Drafting::Mtp.into(), Drafting::Dflash2.into()],
            starts: 2,
            at_once: vec![4],
            simulated_16gb: false,
            smoke: false,
            reply_tokens: 512,
            long_tokens: 8192,
            longest_tokens: 65_536,
            samples: 3,
            agent_trace,
            agent_requests: 6,
            kernels: true,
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
    /// under the profiler.
    fn kernels(&mut self, build: usize, args: &[String], dir: &Path, drive: &mut dyn FnMut(&Launched)) -> Result<KernelShares, String>;
}

/// The context of every load: a recorded agent request is long.
const CONTEXT: u32 = 262_144;
/// And of the simulated 16 GB card, as #807 measured it.
const CONTEXT_16GB: u32 = 131_072;

impl Options {
    /// The most requests the run sends at once.
    fn most_at_once(&self) -> usize {
        self.at_once.iter().copied().max().unwrap_or(2)
    }
}

/// The flags of a load. Both builds run on the same ones, whatever their
/// profiles say.
pub fn launch_args(opts: &Options, arm: Arm) -> Vec<String> {
    let (sim, drafting) = (opts.simulated_16gb, arm.drafting);
    let mut args: Vec<String> = [
        ("--profile", if sim { "none" } else { "rtx5090" }.to_string()),
        ("--model-max-context", if sim { CONTEXT_16GB } else { CONTEXT }.to_string()),
        ("--model-kv-format", "hq-e8-2b".to_string()),
        ("--model-prefill-chunk", "2048".to_string()),
        ("--model-prefill-chunk-solo", "2048".to_string()),
        ("--spec-decode-lanes", if sim { opts.most_at_once() } else { opts.most_at_once().max(8) }.to_string()),
        ("--spec-backend", drafting.flag().to_string()),
        // The rtx5090 profile turns Qwen4-35B-A3B's vision on when its companion is beside the artifact; the
        // baseline has no vision there. The flag for every model is one both builds know, where the model's
        // own (`--qwen435ba3b-vision-enabled`) is unrecognized by a build older than the vision companion.
        ("--vision-enabled", "false".to_string()),
        // A 16 GB card's host is not asked to hold the whole table.
        ("--ngram-hot-bytes", if sim { "1G" } else { "auto" }.to_string()),
        ("--server-request-timeout", "0".to_string()),
        ("--server-stream-timeout", "0".to_string()),
    ]
    .into_iter()
    .flat_map(|(flag, value)| [flag.to_string(), value])
    .collect();
    match drafting {
        Drafting::Off => {}
        Drafting::Mtp => args.extend(["--spec-draft-tokens".to_string(), "2".to_string()]),
        Drafting::Dflash2 => args.extend(["--spec-draft-tokens".to_string(), "7".to_string()]),
    }
    if let Some(rows) = arm.rows {
        args.extend(["--spec-draft-rows".to_string(), rows.to_string()]);
    }
    if sim {
        args.extend(["--vram-budget-bytes".to_string(), BUDGET_16GB_BYTES.to_string()]);
        args.extend(["--vram-allow-expert-cache-below-floor".to_string(), "true".to_string()]);
    }
    args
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
        simulated_16gb: opts.simulated_16gb,
        smoke: opts.smoke,
        long_tokens: opts.long_tokens,
        agent_requests: agent.as_ref().map(Vec::len).map_err(String::clone),
        builds: opts.builds.iter().map(|(name, server)| Build { name: name.clone(), server: server.clone(), kernels: None, no_kernels: None }).collect(),
        starts: Vec::new(),
    };
    let save = |record: &mut Record| {
        record.finished_at = now();
        let json = serde_json::to_string_pretty(record).expect("a record is JSON");
        if let Err(e) = std::fs::write(opts.out.join("qwen4-compare.json"), json + "\n") {
            say(&format!("the record was not written: {e}"));
        }
    };
    let agent = agent.unwrap_or_default();
    for &arm in &opts.drafting {
        for (turn, build) in mirrored(opts.builds.len(), opts.starts).into_iter().enumerate() {
            if record.starts.iter().any(|s| s.build == build && s.drafting == arm.drafting && s.skipped.is_some()) {
                continue;
            }
            let dir = opts.out.join(format!("{}-{}-{}", arm.dir(), turn + 1, opts.builds[build].0));
            say(&format!("{}, {}, start {}", opts.builds[build].0, arm.name(), turn + 1));
            let start = measure(opts, servers, build, arm, &dir, &agent);
            record.starts.push(start);
            save(&mut record);
        }
    }
    for build in 0..opts.builds.len() {
        let Some(arm) = budget_drafting(&record, build).filter(|_| opts.kernels) else { continue };
        // A build without the clock has no budget to split.
        let of_build = || record.starts.iter().filter(|s| s.build == build);
        if of_build().all(|s| s.writing.is_empty() && s.reading.is_empty() && s.short.is_empty()) {
            record.builds[build].no_kernels = Some("it has no budget to split, so it was not started under the profiler".to_string());
            save(&mut record);
            continue;
        }
        say(&format!("{}, under the profiler", opts.builds[build].0));
        let dir = opts.out.join(format!("kernels-{}", opts.builds[build].0));
        let shares = std::fs::create_dir_all(&dir).map_err(|e| e.to_string()).and_then(|()| {
            servers.kernels(build, &launch_args(opts, arm), &dir, &mut |launched| warm_and_ask_once(opts, launched))
        });
        match shares {
            Ok(shares) => record.builds[build].kernels = Some(shares),
            Err(e) => record.builds[build].no_kernels = Some(e),
        }
        save(&mut record);
    }
    record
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

fn measure(opts: &Options, servers: &mut dyn Servers, build: usize, arm: Arm, dir: &Path, agent: &[Request]) -> Start {
    let drafting = arm.drafting;
    let mut start = Start {
        build,
        drafting,
        rows: arm.rows,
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
    };
    // A start that never ran writes no log: an earlier run's is not its.
    let _ = std::fs::remove_dir_all(dir);
    if let Err(e) = std::fs::create_dir_all(dir) {
        start.errors.push(format!("{}: {e}", dir.display()));
        return start;
    }
    match servers.start(build, &launch_args(opts, arm), dir) {
        Ok(launched) => {
            if let Err(e) = own_config(dir) {
                start.void.push(e);
            }
            match ngram_rows(dir) {
                Some(rows) => start.ngram_rows = Some(rows),
                None => start.void.push("the load does not say how many n-gram rows it held in RAM".to_string()),
            }
            Client::new(&launched, dir).measure(opts, agent, &mut start);
        }
        Err(e) => match refused_drafter(dir).filter(|_| drafting == Drafting::Dflash2) {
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

/// The n-gram rows the load held in RAM, from its `ignis.ngram.hot_rows` event.
fn ngram_rows(dir: &Path) -> Option<NgramRows> {
    let log = std::fs::read_to_string(dir.join("server.log")).unwrap_or_default();
    let event = crate::qwen4::events(&log).into_iter().find(|e| e.0 == "ignis.ngram.hot_rows")?.1;
    Some(NgramRows { hot_bytes: event["hot_bytes"].as_u64()?, whole_table: event["whole_table"].as_bool()? })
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

/// What a load is measured with.
struct Client {
    api: HttpEndpoint,
    metrics: HttpEndpoint,
    template: ServerTemplate,
    /// Where the server writes its clock's marks, and how far it was read.
    clock: PathBuf,
    read: u64,
}

impl Client {
    fn new(launched: &Launched, dir: &Path) -> Self {
        Self {
            api: HttpEndpoint::with_timeout(&launched.base, Some(Duration::from_secs(1800))).as_recorded(true),
            metrics: HttpEndpoint::with_timeout(&launched.metrics, Some(Duration::from_secs(30))),
            template: ServerTemplate::new(&launched.base),
            clock: dir.join("server.log.err"),
            read: 0,
        }
    }

    /// The server's metrics now; empty when the read fails.
    fn counters(&self) -> Metrics {
        self.metrics.get_text("/metrics").map(|text| Metrics::parse(&text)).unwrap_or_default()
    }

    /// GitHub #829: what `phase` drafted since `before`, kept on the start.
    fn count_drafts(&self, start: &mut Start, what: &str, before: &Metrics) {
        if start.drafting == Drafting::Off {
            return;
        }
        start.drafted.extend(Drafted::between(what, before, &self.counters()));
    }

    /// What the server wrote on its standard error since the last call.
    fn written_since(&mut self) -> String {
        let (text, read) = crate::round_arms::read_from(&self.clock, self.read);
        self.read = read;
        text
    }

    /// One request with nothing beside it, as its client timed it, and what the
    /// server wrote of it.
    fn alone(&mut self, request: &Request, sampling: Option<Sampling>) -> Result<(Outcome, Timed, String), String> {
        self.written_since();
        let sent_us = unix_us();
        let outcome = self.api.clone().with_sampling(sampling).complete(request)?;
        let at = |ms: f64| sent_us + (ms * 1000.0) as u64;
        let last = outcome.token_times_ms.last().copied().unwrap_or(outcome.ttft_ms);
        let timed = Timed { sent_us, first_us: at(outcome.ttft_ms), last_us: at(last), tokens: outcome.n_tokens };
        // The end of a request is marked after its last chunk left.
        let (mut log, asked) = (self.written_since(), std::time::Instant::now());
        while log.contains("ignis chain timing ") && !log.contains("\"done\"") && asked.elapsed() < Duration::from_secs(2) {
            std::thread::sleep(Duration::from_millis(5));
            log.push_str(&self.written_since());
        }
        Ok((outcome, timed, log))
    }

    fn measure(&mut self, opts: &Options, agent: &[Request], start: &mut Start) {
        // A cold server's first request pays one-off costs.
        let _ = self.api.complete(&chat("warm-up".to_string(), one_message("Say hello."), 16));
        self.write_alone(opts, start);
        self.write_together(opts, start);
        self.first_tokens(opts, start);
        self.agent(agent, start);
        // A load that takes a drafter and drafts nothing is not measuring it.
        if start.drafting != Drafting::Off {
            let drafted = self.metrics.get_text("/metrics").ok().and_then(|text| Metrics::parse(&text).speculative()).map_or(0.0, |s| s.drafted);
            if drafted <= 0.0 {
                start.errors.push(format!("the load drafted nothing with {}", start.drafting.name()));
            }
        }
    }

    fn write_alone(&mut self, opts: &Options, start: &mut Start) {
        for kind in WRITTEN {
            let mut outcomes = Vec::new();
            let before = self.counters();
            for variant in 0..opts.samples {
                match self.alone(&chat(format!("{kind}-{variant}"), written(kind, variant), opts.reply_tokens), None) {
                    Ok((outcome, timed, log)) => {
                        note(&mut start.writing, chain_budget::writing(&chain_budget::marks_in(&log), &timed), &mut start.no_budget);
                        outcomes.push(outcome);
                    }
                    Err(e) => start.errors.push(format!("writing {kind}: {}", status_of(&e))),
                }
            }
            self.count_drafts(start, kind, &before);
            push(start, format!("writing {kind}"), Unit::TokensPerSecond, speed(&outcomes));
        }
    }

    /// Each count of requests at once, at temperature 0 and 1: as many
    /// rounds of that many as make every kind of text a quarter of them (two
    /// rounds of 2, four of 3, one of 4 or 8), the tokens over the rounds'
    /// time, so that the counts write the same mix.
    fn write_together(&mut self, opts: &Options, start: &mut Start) {
        let warm = Sampling { temperature: 1.0, top_p: 0.95, top_k: 20, base_seed: 817 };
        for &n in &opts.at_once {
            let rounds = WRITTEN.len() / gcd(n, WRITTEN.len());
            for (temperature, sampling) in [(0, None), (1, Some(warm))] {
                let (mut tokens, mut seconds) = (0.0, 0.0);
                let before = self.counters();
                for round in 0..rounds {
                    // Texts that no request alone was answered to.
                    let asked: Vec<Request> = (round * n..(round + 1) * n)
                        .map(|i| chat(format!("together-{i}"), written(WRITTEN[i % WRITTEN.len()], opts.samples + i), opts.reply_tokens))
                        .collect();
                    match self.together(&asked, sampling) {
                        Ok(outcomes) => {
                            let (t, s) = written_together(&outcomes);
                            (tokens, seconds) = (tokens + t, seconds + s);
                        }
                        Err(e) => start.errors.push(format!("writing, {n} at once: {}", status_of(&e))),
                    }
                }
                if temperature == 0 {
                    self.count_drafts(start, &format!("{n} requests at once"), &before);
                }
                let value = (tokens > 0.0 && seconds > 0.0).then(|| tokens / seconds);
                push(start, format!("writing, {n} requests at once, temperature {temperature}"), Unit::TokensPerSecond, value);
            }
        }
    }

    fn together(&self, asked: &[Request], sampling: Option<Sampling>) -> Result<Vec<Outcome>, String> {
        let api = self.api.clone().with_sampling(sampling);
        std::thread::scope(|scope| {
            let sent: Vec<_> = asked.iter().map(|request| scope.spawn(|| api.complete(request))).collect();
            sent.into_iter().map(|s| s.join().expect("a request's thread")).collect()
        })
    }

    fn first_tokens(&mut self, opts: &Options, start: &mut Start) {
        let mut short = Vec::new();
        for i in 0..opts.samples {
            match self.alone(&chat(format!("short-{i}"), one_message(&format!("Say hello to guest {i}.")), 8), None) {
                Ok((outcome, timed, log)) => {
                    note(&mut start.short, chain_budget::reading(&chain_budget::marks_in(&log), &timed), &mut start.no_budget);
                    short.push(outcome.ttft_ms);
                }
                Err(e) => start.errors.push(format!("a short prompt: {}", status_of(&e))),
            }
        }
        push(start, "first token of a short prompt".to_string(), Unit::Seconds, median(&short).map(|ms| ms / 1000.0));

        // (requests at once, the prompt's tokens, how often).
        let mut asked = vec![(1, opts.long_tokens, opts.samples), (opts.most_at_once(), opts.long_tokens, 1)];
        if opts.longest_tokens > 0 {
            asked.push((1, opts.longest_tokens, 1));
        }
        let specs: Vec<PromptSetSpec<'_>> = asked
            .iter()
            .map(|&(at_once, tokens, times)| PromptSetSpec { label: "ttft", count: at_once * times, target_tokens: tokens as usize, suffix: "" })
            .collect();
        let sets = match generate_run_prompt_sets(&self.template, None, &specs) {
            Ok(sets) => sets,
            Err(_) => return start.errors.push("the long prompts could not be made to length".to_string()),
        };
        for (&(at_once, tokens, _), set) in asked.iter().zip(sets) {
            let how = if at_once > 1 { format!("{at_once} requests at once") } else { "one request".to_string() };
            let Ok(set) = set else {
                start.errors.push(format!("first token of {tokens} tokens, {how}: no prompt could be made to length"));
                continue;
            };
            let requests: Vec<Request> = set.prompts.iter().enumerate().map(|(i, p)| chat(format!("long-{tokens}-{at_once}-{i}"), one_message(p), 8)).collect();
            let outcomes: Result<Vec<Outcome>, String> = if at_once > 1 {
                self.together(&requests, None)
            } else {
                requests.iter().map(|request| {
                    let (outcome, timed, log) = self.alone(request, None)?;
                    if tokens == opts.long_tokens {
                        note(&mut start.reading, chain_budget::reading(&chain_budget::marks_in(&log), &timed), &mut start.no_budget);
                    }
                    Ok(outcome)
                }).collect()
            };
            match outcomes {
                Ok(outcomes) if outcomes.iter().any(|o| o.cached_prompt_tokens.unwrap_or(0) > 0) => {
                    start.errors.push(format!("first token of {tokens} tokens, {how}: part of the prompt was not read again"));
                }
                Ok(outcomes) => {
                    let times: Vec<f64> = outcomes.iter().map(|o| o.ttft_ms / 1000.0).collect();
                    push(start, format!("first token of {tokens} tokens, {how}"), Unit::Seconds, median(&times));
                }
                Err(e) => start.errors.push(format!("first token of {tokens} tokens, {how}: {}", status_of(&e))),
            }
        }
    }

    /// The recorded agent requests, each alone, at temperature 0 then 1. An
    /// agent's answer is mostly a tool call, which the server sends whole at its
    /// end and the client times as no token, so the answers are written at the
    /// server's clock, from its first token to its end (GitHub #817); a build
    /// without the clock does not say how fast it writes them.
    fn agent(&mut self, requests: &[Request], start: &mut Start) {
        let warm = Sampling { temperature: 1.0, top_p: 0.95, top_k: 20, base_seed: 811 };
        for (temperature, sampling) in [(0, None), (1, Some(warm))] {
            let mut outcomes = Vec::new();
            let (mut tokens, mut us, mut clocked) = (0.0, 0u64, true);
            let before = self.counters();
            for request in requests {
                match self.alone(request, sampling) {
                    Ok((outcome, _, log)) => {
                        match chain_budget::writing_us(&chain_budget::marks_in(&log)) {
                            Ok(span) => (tokens, us) = (tokens + f64::from(outcome.n_tokens.saturating_sub(1)), us + span),
                            Err(_) => clocked = false,
                        }
                        outcomes.push(outcome);
                    }
                    Err(e) => start.errors.push(format!("agent request {}: {}", request.id, status_of(&e))),
                }
            }
            if temperature == 0 {
                self.count_drafts(start, "agent requests", &before);
            }
            let writing = (clocked && us > 0 && tokens > 0.0).then(|| tokens * 1e6 / us as f64);
            // A name of its own: a record saved before #817 holds the client's span under the old one.
            push(start, format!("writing, agent requests by the server's clock, temperature {temperature}"), Unit::TokensPerSecond, writing);
            let times: Vec<f64> = outcomes.iter().map(|o| o.ttft_ms / 1000.0).collect();
            // The second pass sends the prompts the first one left behind.
            let measure = match temperature {
                0 => "first token, agent requests".to_string(),
                _ => "first token, agent requests sent again, their prompts reused".to_string(),
            };
            push(start, measure, Unit::Seconds, median(&times));
        }
    }
}

fn push(start: &mut Start, measure: String, unit: Unit, value: Option<f64>) {
    start.figures.extend(value.map(|value| Figure { measure, unit, value }));
}

/// Keeps `spent`, or why there is none.
fn note(into: &mut Vec<Spent>, spent: Result<Spent, String>, no_budget: &mut Option<String>) {
    match spent {
        Ok(spent) => into.push(spent),
        Err(e) => *no_budget = Some(e),
    }
}

/// What the profiler watches: a warm-up whose rounds end the load's own work,
/// then one long prompt and its answer.
fn warm_and_ask_once(opts: &Options, launched: &Launched) {
    let api = HttpEndpoint::with_timeout(&launched.base, Some(Duration::from_secs(600))).as_recorded(true);
    let _ = api.complete(&chat("warm-up".to_string(), one_message("Say hello."), 16));
    let notes = crate::round_arms::soup_text(811, opts.long_tokens as usize / 2, 0);
    let ask = format!("{notes}\n\n{}", LONG_REPLIES[0].1.trim());
    let _ = api.complete(&chat("traced".to_string(), one_message(&ask), opts.reply_tokens.min(256)));
}

// ── ignis-server, and the profiler ────────────────────────────────────────

/// The builds' `ignis-server`s on one load, the real [`Servers`]: each start
/// with the server's clock on and no other `IGNIS_` variable, the compilers
/// at work watched while it runs, and a start under Nsight Systems for the
/// kernels.
pub struct IgnisServers {
    /// One a build, in [`Options::builds`]' order.
    pub launchers: Vec<crate::expert_cache::ServerLauncher>,
    /// Nsight Systems' `nsys`; `None` where none was found.
    pub nsys: Option<PathBuf>,
    running: Option<usize>,
    watch: Option<(std::sync::Arc<std::sync::atomic::AtomicBool>, std::thread::JoinHandle<Vec<String>>)>,
}

/// The switch the server's clock runs under (`ignis_core::chain_timing`).
const CLOCK: (&str, &str) = ("IGNIS_ROUND_TIMING", "1");

impl IgnisServers {
    pub fn new(launchers: Vec<crate::expert_cache::ServerLauncher>, nsys: Option<PathBuf>) -> Self {
        Self { launchers, nsys, running: None, watch: None }
    }
}

/// The compilers at work now, seen every 15 s until `stop`.
fn watch_builds(stop: std::sync::Arc<std::sync::atomic::AtomicBool>) -> std::thread::JoinHandle<Vec<String>> {
    std::thread::spawn(move || {
        let mut seen = BTreeSet::new();
        let mut looked = std::time::Instant::now() - Duration::from_secs(15);
        while !stop.load(std::sync::atomic::Ordering::SeqCst) {
            if looked.elapsed() >= Duration::from_secs(15) {
                looked = std::time::Instant::now();
                seen.extend(crate::round_arms::build_processes(&crate::round_arms::tasklist()));
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        seen.into_iter().collect()
    })
}

impl Servers for IgnisServers {
    fn start(&mut self, build: usize, args: &[String], dir: &Path) -> Result<Launched, String> {
        use crate::expert_cache::Launcher;
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        self.watch = Some((std::sync::Arc::clone(&stop), watch_builds(stop)));
        self.running = Some(build);
        let launcher = &mut self.launchers[build];
        launcher.load_args = args.to_vec();
        launcher.env = vec![(CLOCK.0.to_string(), CLOCK.1.to_string())];
        launcher.start(0, dir)
    }

    fn stop(&mut self) -> Vec<String> {
        use crate::expert_cache::Launcher;
        if let Some(build) = self.running.take() {
            self.launchers[build].stop();
        }
        match self.watch.take() {
            Some((stop, seen)) => {
                stop.store(true, std::sync::atomic::Ordering::SeqCst);
                seen.join().unwrap_or_default()
            }
            None => Vec::new(),
        }
    }

    fn kernels(&mut self, build: usize, args: &[String], dir: &Path, drive: &mut dyn FnMut(&Launched)) -> Result<KernelShares, String> {
        let nsys = self.nsys.clone().ok_or("Nsight Systems was not found (--nsys names it)")?;
        let launcher = &mut self.launchers[build];
        launcher.load_args = args.to_vec();
        traced(&nsys, launcher, dir, drive)
    }
}

/// Where Nsight Systems' `nsys` is: the newest under its default install on
/// Windows, else the one on the path.
pub fn find_nsys() -> Option<PathBuf> {
    let root = Path::new("C:/Program Files/NVIDIA Corporation");
    let mut found: Vec<PathBuf> = std::fs::read_dir(root)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with("Nsight Systems"))
        .map(|e| e.path().join("target-windows-x64").join("nsys.exe"))
        .filter(|p| p.is_file())
        .collect();
    found.sort();
    found.pop().or_else(|| {
        let on_path = std::process::Command::new("nsys").arg("--version").output().is_ok_and(|o| o.status.success());
        on_path.then(|| PathBuf::from("nsys"))
    })
}

/// The variables a profiled server is given: a capture holds its whole
/// environment, so nothing else goes in (keys, tokens).
const PROFILED_ENV: [&str; 16] = [
    "SystemRoot", "windir", "SystemDrive", "PATH", "PATHEXT", "TEMP", "TMP", "ComSpec", "ProgramData", "ProgramFiles",
    "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "USERPROFILE", "LOCALAPPDATA", "APPDATA", "CUDA_PATH",
];

/// A capture's files, gone however the run ends.
struct Capture(PathBuf);

impl Drop for Capture {
    fn drop(&mut self) {
        for end in [".nsys-rep", ".qdstrm", ".sqlite", "_cuda_gpu_trace.csv"] {
            let _ = std::fs::remove_file(format!("{}{end}", self.0.display()));
        }
    }
}

/// Runs `program` and waits for it at most `limit`, killing it past that.
fn run_within(mut command: std::process::Command, limit: Duration, what: &str) -> Result<(), String> {
    let mut child = command.stdin(std::process::Stdio::null()).spawn().map_err(|e| format!("{what}: {e}"))?;
    let began = std::time::Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => return Ok(()),
            Ok(Some(status)) => return Err(format!("{what}: {status}")),
            Ok(None) if began.elapsed() > limit => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("{what}: no end after {} s", limit.as_secs()));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(250)),
            Err(e) => return Err(format!("{what}: {e}")),
        }
    }
}

/// The process listening on `port` on the loopback, off `netstat -ano`.
pub fn listener_of(netstat: &str, port: u16) -> Option<u32> {
    let local = format!(":{port}");
    netstat
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>())
        .find(|f| f.len() >= 5 && f[0] == "TCP" && f[1].ends_with(&local) && f[3] == "LISTENING")
        .and_then(|f| f[4].parse().ok())
}

/// `launcher`'s load under the profiler while `drive` asks: its CUDA trace,
/// flushed twice a second, so that the server can be stopped hard; the
/// kernels' shares read off it, and the capture deleted.
fn traced(nsys: &Path, launcher: &crate::expert_cache::ServerLauncher, dir: &Path, drive: &mut dyn FnMut(&Launched)) -> Result<KernelShares, String> {
    use std::process::{Command, Stdio};
    let others = crate::round_arms::gpu_processes(&crate::round_arms::tasklist());
    if !others.is_empty() {
        return Err(format!("another GPU process runs ({}): nothing started", others.join(", ")));
    }
    std::fs::write(&launcher.config, "").map_err(|e| format!("{}: {e}", launcher.config.display()))?;
    let capture = Capture(dir.join("capture"));
    let mut command = Command::new(nsys);
    command
        .args(["profile", "--trace=cuda", "--cuda-graph-trace=node", "--sample=none", "--cpuctxsw=none", "--cuda-flush-interval=500"])
        .arg("--force-overwrite=true")
        .arg("-o")
        .arg(&capture.0)
        .arg(&launcher.exe)
        .args(launcher.args())
        .current_dir(dir)
        .env_clear()
        .envs(PROFILED_ENV.iter().filter_map(|key| Some((key, std::env::var_os(key)?))));
    command.stdout(std::fs::File::create(dir.join("server.log")).map_err(|e| e.to_string())?);
    command.stderr(std::fs::File::create(dir.join("server.log.err")).map_err(|e| e.to_string())?);
    let mut profiler = command.stdin(Stdio::null()).spawn().map_err(|e| format!("{}: {e}", nsys.display()))?;
    let base = format!("http://127.0.0.1:{}", launcher.port);
    let probe = HttpEndpoint::with_timeout(&base, Some(Duration::from_secs(5)));
    let began = std::time::Instant::now();
    let served = loop {
        if probe.get_json("/v1/models").is_ok_and(|m| m["status"] == "serving") {
            break Ok(());
        }
        if let Ok(Some(status)) = profiler.try_wait() {
            break Err(format!("the profiled server exited ({status}) before it served"));
        }
        if began.elapsed() > launcher.ready_timeout {
            break Err(format!("the profiled server did not serve within {} s", launcher.ready_timeout.as_secs()));
        }
        std::thread::sleep(Duration::from_secs(1));
    };
    if served.is_ok() {
        drive(&Launched { base, metrics: format!("http://127.0.0.1:{}", launcher.metrics_port) });
        // Two flushes of the trace.
        std::thread::sleep(Duration::from_millis(1500));
    }
    let netstat = crate::round_arms::system_tool("netstat").args(["-ano", "-p", "TCP"]).output().map(|o| String::from_utf8_lossy(&o.stdout).into_owned());
    if let Some(pid) = netstat.ok().and_then(|n| listener_of(&n, launcher.port)) {
        let _ = crate::round_arms::system_tool("taskkill").args(["/PID", &pid.to_string(), "/F"]).output();
    }
    let began = std::time::Instant::now();
    let finished = loop {
        match profiler.try_wait() {
            Ok(Some(_)) => break true,
            _ if began.elapsed() > Duration::from_secs(300) => break false,
            _ => std::thread::sleep(Duration::from_millis(500)),
        }
    };
    if !finished {
        let _ = profiler.kill();
        let _ = profiler.wait();
        return Err("the profiler wrote no capture within 300 s".to_string());
    }
    served?;
    let mut stats = Command::new(nsys);
    stats.args(["stats", "-q", "-r", "cuda_gpu_trace", "-f", "csv", "--force-export=true", "-o"]).arg(&capture.0).arg(format!("{}.nsys-rep", capture.0.display()));
    stats.stdout(Stdio::null()).stderr(Stdio::null());
    run_within(stats, Duration::from_secs(900), "nsys stats")?;
    let csv = format!("{}_cuda_gpu_trace.csv", capture.0.display());
    let file = std::fs::File::open(&csv).map_err(|e| format!("{csv}: {e}"))?;
    chain_budget::shares(std::io::BufReader::new(file))
}

// ── the tables ────────────────────────────────────────────────────────────

/// The drafting whose requests make the build's budget: the MTP head's, which
/// is the profile's, else the first measured.
fn budget_drafting(record: &Record, build: usize) -> Option<Arm> {
    let measured = |arm: Arm| record.starts.iter().any(|s| s.build == build && s.arm() == arm && !s.figures.is_empty());
    [Drafting::Mtp, Drafting::Off, Drafting::Dflash2].into_iter().map(Arm::from).find(|&arm| measured(arm))
}

/// Everything the run says: what spoils it, which build is faster at what, and
/// where the time goes.
pub fn render(record: &Record) -> String {
    let mut out = format!("Qwen4-35B-A3B, {} to {}\n{}\n", record.started_at, record.finished_at, record.artifact);
    for build in &record.builds {
        out.push_str(&format!("{}: {}\n", build.name, build.server));
    }
    out.push_str(if record.simulated_16gb { "A 16 GB card, simulated by a VRAM budget.\n" } else { "The whole card.\n" });
    match &record.agent_requests {
        Ok(sent) => out.push_str(&format!("{sent} recorded agent requests.\n")),
        Err(e) => out.push_str(&format!("{e}: they were not measured.\n")),
    }
    let void = voids(record);
    if !void.is_empty() {
        out.push_str(&format!("\nVOID, the figures are no measurement:\n{}\n", void.iter().map(|v| format!("- {v}\n")).collect::<String>()));
    }
    let rows = ngram_lines(record);
    let mut arms: Vec<Arm> = record.starts.iter().map(Start::arm).collect();
    arms.sort_unstable();
    arms.dedup();
    for arm in arms {
        out.push_str(&format!("\n## Drafting: {}\n\n{}", arm.name(), figures(record, arm)));
        let drafts = drafts_table(record, arm);
        if !drafts.is_empty() {
            out.push_str(&format!("\n{drafts}"));
        }
    }
    if !rows.is_empty() {
        out.push_str(&format!("\nn-gram rows in RAM, by start:\n{rows}"));
    }
    for (of, title) in BUDGETS {
        out.push_str(&format!("\n## {title}\n\n"));
        let budgets: Vec<(String, Option<Budget>)> = record.builds.iter().enumerate().map(|(i, b)| (b.name.clone(), budget(record, i, of))).collect();
        if budgets.iter().any(|b| b.1.is_some()) {
            out.push_str(&chain_budget::table(&budgets));
        } else {
            out.push_str("No build says.\n");
        }
    }
    for (i, build) in record.builds.iter().enumerate() {
        if let Some(e) = record.starts.iter().filter(|s| s.build == i).find_map(|s| s.no_budget.as_ref()) {
            out.push_str(&format!("\n{} does not say where its time goes: {e}\n", build.name));
        }
        if let Some(e) = &build.no_kernels {
            out.push_str(&format!("\n{}: the GPU's work is not split by kernels: {e}\n", build.name));
        }
    }
    let errors: BTreeSet<String> = record
        .starts
        .iter()
        .flat_map(|s| s.errors.iter().map(|e| format!("{}, {}: {e}\n", record.builds[s.build].name, s.arm().name())))
        .collect();
    if !errors.is_empty() {
        out.push_str(&format!("\nNot measured:\n{}", errors.into_iter().collect::<String>()));
    }
    out
}

/// Each build's n-gram rows in RAM, one line a build: the rows of its starts in order.
fn ngram_lines(record: &Record) -> String {
    record
        .builds
        .iter()
        .enumerate()
        .filter_map(|(i, build)| {
            let mut rows: Vec<String> = record.starts.iter().filter(|s| s.build == i).filter_map(|s| s.ngram_rows).map(NgramRows::say).collect();
            let all = rows.len();
            rows.dedup();
            (all > 0).then(|| format!("- {}: {}\n", build.name, if rows.len() == 1 { format!("{all} starts, {}", rows[0]) } else { rows.join(", then ") }))
        })
        .collect()
}

fn voids(record: &Record) -> BTreeSet<String> {
    let mut void: BTreeSet<String> =
        record.starts.iter().flat_map(|s| s.void.iter().map(|v| format!("{}: {v}", record.builds[s.build].name))).collect();
    let held: BTreeSet<(u64, bool)> = record.starts.iter().filter_map(|s| s.ngram_rows).map(|r| (r.hot_bytes, r.whole_table)).collect();
    if held.len() > 1 {
        void.insert("the starts did not hold the same n-gram rows in RAM, so some read rows from disk that others had in RAM".to_string());
    }
    if record.smoke {
        void.insert("the smallest run, to see that the command works".to_string());
    }
    void
}

/// What a budget is of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Of {
    Writing,
    Reading,
    ShortPrompt,
}

const BUDGETS: [(Of, &str); 3] = [
    (Of::Writing, "Where the time goes: writing, a token"),
    (Of::Reading, "Where the time goes: the first token of a long prompt"),
    (Of::ShortPrompt, "Where the time goes: the first token of a short prompt"),
];

/// The build's budget, its starts together.
fn budget(record: &Record, build: usize, of: Of) -> Option<Budget> {
    let arm = budget_drafting(record, build)?;
    let spent: Vec<&Spent> = record
        .starts
        .iter()
        .filter(|s| s.build == build && s.arm() == arm)
        .flat_map(|s| match of {
            Of::Writing => &s.writing,
            Of::Reading => &s.reading,
            Of::ShortPrompt => &s.short,
        })
        .collect();
    // The trace's prompt is a long one: a short prompt's kernels are not
    // assumed to share the GPU as a long one's do.
    let kernels = record.builds[build].kernels.clone().unwrap_or_default();
    let shares = match of {
        Of::Writing => kernels.writing,
        Of::Reading => kernels.reading,
        Of::ShortPrompt => Shares::new(),
    };
    (!spent.is_empty()).then(|| Budget::new(&spent, &shares))
}

/// One way of drafting: each measure's figure by build, the mean of its
/// starts, and how far apart they were.
fn figures(record: &Record, arm: Arm) -> String {
    let starts: Vec<&Start> = record.starts.iter().filter(|s| s.arm() == arm).collect();
    let mut out = String::new();
    for start in &starts {
        if let Some(refusal) = &start.skipped {
            out.push_str(&format!("{} does not have it, so it was skipped: {refusal}
", record.builds[start.build].name));
        }
    }
    let mut measures: Vec<(&str, Unit)> = Vec::new();
    for figure in starts.iter().flat_map(|s| &s.figures) {
        if !measures.iter().any(|m| m.0 == figure.measure) {
            measures.push((&figure.measure, figure.unit));
        }
    }
    if measures.is_empty() {
        return out;
    }
    let names: Vec<&str> = record.builds.iter().map(|b| b.name.as_str()).collect();
    let pair = names.len() == 2;
    out.push_str("In brackets, how far apart a build's starts were.

| measure |");
    names.iter().for_each(|name| out.push_str(&format!(" {name} |")));
    out.push_str(&if pair { format!(" {} against {} |
", names[1], names[0]) } else { "
".to_string() });
    out.push_str(&format!("|---|{}
", "--:|".repeat(names.len() + usize::from(pair))));
    for (measure, unit) in measures {
        let stats: Vec<Option<ArmStat>> = (0..names.len())
            .map(|build| {
                let of_build = starts.iter().enumerate().filter(|(_, s)| s.build == build);
                let values: Vec<(usize, f64)> =
                    of_build.flat_map(|(turn, s)| s.figures.iter().filter(|f| f.measure == measure).map(move |f| (turn, f.value))).collect();
                ArmStat::of(&values)
            })
            .collect();
        out.push_str(&format!("| {measure}, {} |", if unit == Unit::Seconds { "s" } else { "tok/s" }));
        for stat in &stats {
            out.push_str(&stat.as_ref().map_or(" - |".to_string(), |stat| format!(" {} |", shown(stat, unit))));
        }
        if pair {
            out.push_str(&match &stats[..] {
                [Some(base), Some(new)] => format!(" {} |", verdict(new, base, unit)),
                _ => " - |".to_string(),
            });
        }
        out.push('\n');
    }
    out
}

/// GitHub #829: one way of drafting's drafts, by phase and build, a build's
/// starts summed: the rounds, the tokens a round commits, and of the rounds
/// that verified a draft at each position, the share that committed it.
/// Empty where no start counted any.
fn drafts_table(record: &Record, arm: Arm) -> String {
    let starts: Vec<&Start> = record.starts.iter().filter(|s| s.arm() == arm).collect();
    let mut phases: Vec<&str> = Vec::new();
    for d in starts.iter().flat_map(|s| &s.drafted) {
        if !phases.contains(&d.what.as_str()) {
            phases.push(&d.what);
        }
    }
    if phases.is_empty() {
        return String::new();
    }
    let positions =
        starts.iter().flat_map(|s| &s.drafted).map(|d| d.verified_at.iter().rposition(|&n| n > 0).map_or(0, |j| j + 1)).max().unwrap_or(0);
    let mut out = "Drafts by position: of the rounds that verified a draft there, the share that committed it.\n\n| written | build | rounds | tokens a round |".to_string();
    (1..=positions).for_each(|j| out.push_str(&format!(" {j} |")));
    out.push_str(&format!("\n|---|---|--:|--:|{}\n", "--:|".repeat(positions)));
    for what in phases {
        for (b, build) in record.builds.iter().enumerate() {
            let of: Vec<&Drafted> = starts.iter().filter(|s| s.build == b).flat_map(|s| &s.drafted).filter(|d| d.what == what).collect();
            let rounds: u64 = of.iter().map(|d| d.rounds).sum();
            if rounds == 0 {
                continue;
            }
            let sum = |pick: fn(&Drafted) -> &Vec<u64>, j: usize| -> u64 { of.iter().map(|d| pick(d).get(j).copied().unwrap_or(0)).sum() };
            let committed: u64 = (0..positions).map(|j| sum(|d| &d.committed_at, j)).sum();
            out.push_str(&format!("| {what} | {} | {rounds} | {:.2} |", build.name, 1.0 + committed as f64 / rounds as f64));
            for j in 0..positions {
                let verified = sum(|d| &d.verified_at, j);
                out.push_str(&if verified == 0 { " - |".to_string() } else { format!(" {:.2} |", sum(|d| &d.committed_at, j) as f64 / verified as f64) });
            }
            out.push('\n');
        }
    }
    out
}

fn shown(stat: &ArmStat, unit: Unit) -> String {
    let value = if unit == Unit::Seconds { format!("{:.3}", stat.mean) } else { format!("{:.1}", stat.mean) };
    match stat.legs.len() {
        1 => format!("{value} (one start)"),
        _ => format!("{value} ({:.1}%)", 100.0 * stat.leg_range() / stat.mean),
    }
}

/// Whether `new` is faster: a difference the starts' own spread covers is none.
fn verdict(new: &ArmStat, base: &ArmStat, unit: Unit) -> String {
    let c = compare(new, base);
    let change = format!("{:+.1}%", 100.0 * c.change);
    if new.legs.len() < 2 || base.legs.len() < 2 {
        return format!("{change}, too few starts to say");
    }
    match (c.change.abs() > c.spread, (c.change > 0.0) == (unit == Unit::TokensPerSecond)) {
        (false, _) => format!("{change}, the same within {:.1}%", 100.0 * c.spread),
        (true, true) => format!("**faster**, {change}"),
        (true, false) => format!("**slower**, {change}"),
    }
}

/// 0 for a run whose figures count and are all there, 1 otherwise.
pub fn exit_code(record: &Record) -> u8 {
    u8::from(!voids(record).is_empty() || record.starts.iter().any(|s| !s.errors.is_empty()))
}

#[cfg(test)]
mod tests {
    use super::*;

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
            drafted: Vec::new(),
        }
    }

    fn record(starts: Vec<Start>) -> Record {
        Record {
            schema: SCHEMA.to_string(),
            started_at: "2026-12-05T08:00:00Z".to_string(),
            finished_at: "2026-12-05T09:00:00Z".to_string(),
            artifact: "qwen4.ninfer".to_string(),
            simulated_16gb: false,
            smoke: false,
            long_tokens: 8192,
            agent_requests: Ok(6),
            builds: ["A", "B"].map(|name| Build { name: name.to_string(), server: format!("{name}.exe"), kernels: None, no_kernels: None }).to_vec(),
            starts,
        }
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

    #[test]
    fn an_arm_names_its_drafter_and_may_name_a_row_budget() {
        assert_eq!(Arm::parse("dflash2"), Ok(Arm { drafting: Drafting::Dflash2, rows: None }));
        assert_eq!(Arm::parse("dflash2:rows=7"), Ok(Arm { drafting: Drafting::Dflash2, rows: Some(7) }));
        assert_eq!(Arm::parse("off"), Ok(Drafting::Off.into()));
        for refused in ["dflash2:rows=x", "off:rows=4", "mtp:window=3", "eagle"] {
            assert!(Arm::parse(refused).is_err(), "{refused}");
        }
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
