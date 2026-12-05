//! Qwen4-35B-A3B measured on the card, and the defaults that follow (GitHub
//! #807, `make bench-qwen4`): the launches and their cells, the one table they
//! print, the `rtx5090` profile's lanes, context, prefill chunk and
//! speculation, and whether a simulated 16 GB card can use the model.
//!
//! Everything that decides a default is a function of the [`Record`]
//! ([`choose`], [`sixteen`]), so its tests need no card, and a saved record
//! can be judged again with other [`Thresholds`].

use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::client::{Endpoint, HttpEndpoint, Request};
use crate::expert_cache::{Launched, Launcher, ServerLauncher, BUDGET_16GB_BYTES};
use crate::small_card::{expert_between, speculative_delta, ExpertPhase, Metrics, ServerTemplate, LONG_REPLIES};
use crate::trace::RequestClass;
use crate::ttft::{PromptSetSpec, PromptTemplate};

/// The id the model is served under.
pub const MODEL_ID: &str = "qwen4-35b-a3b";
/// Its section in the config and the profiles.
pub const FAMILY: &str = "qwen435ba3b";

/// The launches' names, the table's columns.
pub const OFF: &str = "spec off";
pub const ON: &str = "spec on";
/// With its prefill chunk after it.
const CHUNK: &str = "chunk ";
pub const CHOSEN: &str = "chosen";
pub const SIM16: &str = "16 GB";
pub const SIM16_LONGEST: &str = "16 GB longest";

/// How a launch was set.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Setting {
    /// The model's own MTP head drafts.
    pub speculation: bool,
    pub lanes: u32,
    pub chunk: u32,
    pub context: u32,
    /// The simulated card's VRAM budget; `None` on the whole card.
    pub budget_bytes: Option<u64>,
}

/// What one number of requests at once measured.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LaneCell {
    pub lanes: u32,
    /// Every lane's tokens over the time they decoded together.
    pub decode_tok_s: Option<f64>,
    /// The median time to first token of a prompt of [`Record::ttft_tokens`],
    /// as many at once.
    pub ttft_ms: Option<f64>,
}

/// One request near the launch's context, answered alone.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LongRequest {
    pub prompt_tokens: u32,
    pub ttft_ms: f64,
    pub decode_tok_s: Option<f64>,
}

/// Where the launch put the experts, off its plan's log lines.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Plan {
    /// The experts' bytes on the card, when the load streams them.
    pub expert_cache_bytes: u64,
    /// The experts' bytes in RAM: every one of them, or none on a load that
    /// holds them all on the card.
    pub expert_pool_bytes: u64,
    /// What the load needs free in RAM: what it pins and its margin.
    pub host_needed_bytes: u64,
}

impl Plan {
    /// The share of the experts the card has no room for, which a round reads
    /// from RAM.
    pub fn experts_in_ram(&self) -> f64 {
        if self.expert_pool_bytes == 0 {
            return 0.0;
        }
        (1.0 - self.expert_cache_bytes as f64 / self.expert_pool_bytes as f64).max(0.0)
    }
}

/// One launch and what it measured.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Launch {
    pub name: String,
    pub setting: Setting,
    /// The contexts the card refused before the one it loaded.
    pub refused_contexts: Vec<u32>,
    /// Why it measured nothing, or not everything.
    pub errors: Vec<String>,
    pub cells: Vec<LaneCell>,
    /// The median time to first token of a prompt of
    /// [`Record::long_ttft_tokens`] alone.
    pub long_ttft_ms: Option<f64>,
    pub long_request: Option<LongRequest>,
    pub plan: Option<Plan>,
    /// The share of expert reads the card answered while decoding.
    pub decode_hit_rate: Option<f64>,
    /// The share of drafted tokens kept.
    pub draft_acceptance: Option<f64>,
}

impl Launch {
    fn cell(&self, lanes: u32) -> Option<&LaneCell> {
        self.cells.iter().find(|c| c.lanes == lanes)
    }

    fn decode(&self, lanes: u32) -> Option<f64> {
        self.cell(lanes)?.decode_tok_s
    }

    /// What to say of a figure that is missing.
    fn why(&self) -> String {
        self.errors.first().cloned().unwrap_or_else(|| "its cells gave no figure".to_string())
    }
}

pub const SCHEMA: &str = "ignis-qwen4/1";

/// A run of the scenario.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Record {
    pub schema: String,
    pub started_at: String,
    pub finished_at: String,
    /// The server's file name and the start of its sha256.
    pub server: String,
    pub artifact: String,
    pub ttft_tokens: u32,
    pub long_ttft_tokens: u32,
    pub launches: Vec<Launch>,
}

impl Record {
    pub fn launch(&self, name: &str) -> Option<&Launch> {
        self.launches.iter().find(|l| l.name == name)
    }
}

/// What decides a default, and when a 16 GB card can use the model.
#[derive(Debug, Clone, PartialEq)]
pub struct Thresholds {
    /// Speculation is on when it decodes this many times faster at one lane...
    pub spec_gain_min: f64,
    /// ...and at least this many times as fast at every other lane count.
    pub spec_keep_min: f64,
    /// One more step of lanes is worth it when the lanes decode together this
    /// many times faster than the step before.
    pub lanes_gain_min: f64,
    /// A wider prefill chunk is worth it when the smaller one takes more than
    /// this many times the best time to first token.
    pub chunk_slower_max: f64,
    pub decode_16gb_min: f64,
    pub context_16gb_min: u32,
    pub host_ram_gib_max: f64,
}

impl Default for Thresholds {
    fn default() -> Self {
        Self {
            spec_gain_min: 1.03,
            spec_keep_min: 0.97,
            lanes_gain_min: 1.05,
            chunk_slower_max: 1.10,
            decode_16gb_min: 20.0,
            context_16gb_min: 65_536,
            host_ram_gib_max: 24.0,
        }
    }
}

/// A default the run chose, or why it chose none.
#[derive(Debug, Clone, PartialEq)]
pub struct Choice<T> {
    pub value: Option<T>,
    pub why: String,
}

impl<T> Choice<T> {
    fn of(value: T, why: String) -> Self {
        Self { value: Some(value), why }
    }

    fn none(why: String) -> Self {
        Self { value: None, why: format!("not measured: {why}") }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Choices {
    pub speculation: Choice<bool>,
    pub lanes: Choice<u32>,
    pub chunk: Choice<u32>,
    pub context: Choice<u32>,
}

/// The defaults `record` measured best, each with its reason; a default one of
/// whose figures is missing is not chosen.
pub fn choose(record: &Record, t: &Thresholds) -> Choices {
    let speculation = choose_speculation(record, t);
    let lanes = match record.launch(if speculation.value == Some(true) { ON } else { OFF }) {
        Some(launch) => choose_lanes(launch, t),
        None => Choice::none("no launch decoded".to_string()),
    };
    Choices { speculation, lanes, chunk: choose_chunk(record, t), context: choose_context(record) }
}

fn choose_speculation(record: &Record, t: &Thresholds) -> Choice<bool> {
    let (Some(off), Some(on)) = (record.launch(OFF), record.launch(ON)) else {
        return Choice::none(format!("{OFF} and {ON} were not both launched"));
    };
    let mut ratios = Vec::new();
    for cell in &off.cells {
        match (cell.decode_tok_s, on.decode(cell.lanes)) {
            (Some(off), Some(on)) => ratios.push((cell.lanes, on / off)),
            (None, _) => return Choice::none(format!("{OFF} at {} lanes: {}", cell.lanes, off.why())),
            _ => return Choice::none(format!("{ON}: {}", on.why())),
        }
    }
    if ratios.first().map(|r| r.0) != Some(1) {
        return Choice::none(format!("{OFF}: {}", off.why()));
    }
    let faster = ratios[0].1 >= t.spec_gain_min && ratios.iter().all(|r| r.1 >= t.spec_keep_min);
    let shown: Vec<String> = ratios.iter().map(|(lanes, r)| format!("x{r:.2} at {lanes}")).collect();
    Choice::of(
        faster,
        format!("its decode against off, by lanes: {} (on takes x{:.2} alone and x{:.2} elsewhere)", shown.join(", "), t.spec_gain_min, t.spec_keep_min),
    )
}

fn choose_lanes(launch: &Launch, t: &Thresholds) -> Choice<u32> {
    let mut best: Option<(u32, f64)> = None;
    for cell in &launch.cells {
        let Some(speed) = cell.decode_tok_s else {
            return Choice::none(format!("{} at {} lanes: {}", launch.name, cell.lanes, launch.why()));
        };
        match best {
            Some((_, before)) if speed < before * t.lanes_gain_min => break,
            _ => best = Some((cell.lanes, speed)),
        }
    }
    match best {
        Some((lanes, speed)) => {
            Choice::of(lanes, format!("{speed:.1} tok/s together; the next step up gives less than x{:.2}", t.lanes_gain_min))
        }
        None => Choice::none(format!("{}: {}", launch.name, launch.why())),
    }
}

/// The launches that differ in the chunk alone are [`OFF`] and the [`CHUNK`]
/// ones.
fn choose_chunk(record: &Record, t: &Thresholds) -> Choice<u32> {
    let (mut arms, mut left_out) = (Vec::new(), Vec::new());
    for launch in record.launches.iter().filter(|l| l.name == OFF || l.name.starts_with(CHUNK)) {
        match (launch.cell(1).and_then(|c| c.ttft_ms), launch.long_ttft_ms) {
            (Some(short), Some(long)) => arms.push((launch.setting.chunk, short, long)),
            _ => left_out.push(format!("{} not measured ({})", launch.setting.chunk, launch.why())),
        }
    }
    if arms.len() < 2 {
        return Choice::none(left_out.first().cloned().unwrap_or_else(|| "one chunk alone was launched".to_string()));
    }
    arms.sort_by_key(|arm| arm.0);
    let best = |of: fn(&(u32, f64, f64)) -> f64| arms.iter().map(of).fold(f64::INFINITY, f64::min);
    let (short, long) = (best(|a| a.1), best(|a| a.2));
    let within = |a: &&(u32, f64, f64)| a.1 <= short * t.chunk_slower_max && a.2 <= long * t.chunk_slower_max;
    match arms.iter().find(within) {
        Some(arm) => {
            let mut why = format!("the smallest within x{:.2} of the best time to first token at both prompt lengths", t.chunk_slower_max);
            if !left_out.is_empty() {
                why.push_str(&format!("; {}", left_out.join("; ")));
            }
            Choice::of(arm.0, why)
        }
        None => Choice { value: None, why: "no chunk is within reach of the best at both prompt lengths".to_string() },
    }
}

fn choose_context(record: &Record) -> Choice<u32> {
    let Some(launch) = record.launch(CHOSEN) else { return Choice::none(format!("{CHOSEN} was not launched")) };
    match &launch.long_request {
        Some(long) => {
            let refused = match launch.refused_contexts.len() {
                0 => String::new(),
                n => format!("; the card refused {n} longer"),
            };
            Choice::of(launch.setting.context, format!("loaded with the other defaults and answered a request of {} tokens{refused}", long.prompt_tokens))
        }
        None => Choice::none(format!("{CHOSEN}: {}", launch.why())),
    }
}

/// The `rtx5090` profile's values for the model, when all four were chosen.
pub fn profile_entry(choices: &Choices) -> Option<Value> {
    Some(json!({
        "model": { FAMILY: { "max_context": choices.context.value?, "prefill_chunk": choices.chunk.value? } },
        "spec": { FAMILY: { "backend": if choices.speculation.value? { "mtp" } else { "off" }, "decode_lanes": choices.lanes.value? } },
    }))
}

/// Whether a simulated 16 GB card can use the model.
#[derive(Debug, Clone, PartialEq)]
pub enum Sixteen {
    /// What it does with the model.
    Usable(String),
    /// Why it cannot: the owner decides before anything is uploaded.
    NotUsable(Vec<String>),
    /// A figure is missing, which is never usable.
    NotMeasured(String),
}

const GIB: f64 = (1u64 << 30) as f64;

pub fn sixteen(record: &Record, t: &Thresholds) -> Sixteen {
    let (Some(run), Some(longest)) = (record.launch(SIM16), record.launch(SIM16_LONGEST)) else {
        return Sixteen::NotMeasured("it was not launched".to_string());
    };
    let (Some(decode), Some(plan)) = (run.decode(1), &run.plan) else {
        return Sixteen::NotMeasured(format!("{SIM16}: {}", run.why()));
    };
    if longest.plan.is_none() {
        return Sixteen::NotMeasured(format!("{SIM16_LONGEST}: {}", longest.why()));
    }
    let (context, ram) = (run.setting.context, plan.host_needed_bytes as f64 / GIB);
    let mut why = Vec::new();
    if decode < t.decode_16gb_min {
        why.push(format!("it decodes {decode:.1} tok/s, under {:.1}", t.decode_16gb_min));
    }
    if context < t.context_16gb_min {
        why.push(format!("its context is {context} tokens, under {}", t.context_16gb_min));
    }
    if ram > t.host_ram_gib_max {
        why.push(format!("it needs {ram:.1} GiB of free RAM, over {:.1}", t.host_ram_gib_max));
    }
    if why.is_empty() {
        Sixteen::Usable(format!("at a context of {context} tokens it decodes {decode:.1} tok/s and needs {ram:.1} GiB of free RAM"))
    } else {
        Sixteen::NotUsable(why)
    }
}

// ── the run ───────────────────────────────────────────────────────────────

/// The model's native context, the longest the run asks for.
pub const NATIVE_CONTEXT: u32 = 1_048_576;
/// How much shorter a context the card refused is tried again.
const CONTEXT_STEP: u32 = 65_536;
/// The context of the launches that measure speed, and of the 16 GB card's.
const CELL_CONTEXT: u32 = 131_072;
/// The lanes a load has when the run chose none: the program's default.
const DEFAULT_LANES: u32 = 3;
/// What the request near the context answers.
const LONG_REQUEST_TOKENS: u32 = 128;
/// The fewest requests a decode cell sends, as many at once as it has lanes.
const DECODE_REQUESTS: usize = 8;

#[derive(Debug, Clone)]
pub struct Options {
    pub out: PathBuf,
    pub server: String,
    pub artifact: String,
    /// The numbers of requests at once measured, 1 first.
    pub lanes: Vec<u32>,
    /// The prefill chunks measured; the first is every other launch's until
    /// one is chosen.
    pub chunks: Vec<u32>,
    pub context: u32,
    pub ttft_tokens: u32,
    pub long_ttft_tokens: u32,
    /// How many prompts a time to first token alone is the median of.
    pub samples: usize,
    /// What a decode cell's request answers, under what its prompt asks for.
    pub reply_tokens: u32,
    pub thresholds: Thresholds,
}

impl Options {
    pub fn new(server: String, artifact: String) -> Self {
        Self {
            out: PathBuf::from(".scratch/qwen4"),
            server,
            artifact,
            lanes: vec![1, 2, 4, 8],
            chunks: vec![1024, 2048, 4096, 8192],
            context: NATIVE_CONTEXT,
            ttft_tokens: 8192,
            long_ttft_tokens: 65_536,
            samples: 3,
            reply_tokens: 384,
            thresholds: Thresholds::default(),
        }
    }
}

/// Starts a launch and stops it: `ignis-server`, or a test's fake.
pub trait Server {
    /// The load with `args`, once it serves; its log is `server.log` in `dir`.
    fn start(&mut self, args: &[String], dir: &Path) -> Result<Launched, String>;
    fn stop(&mut self);
}

impl Server for ServerLauncher {
    fn start(&mut self, args: &[String], dir: &Path) -> Result<Launched, String> {
        self.load_args = args.to_vec();
        Launcher::start(self, 0, dir)
    }

    fn stop(&mut self) {
        Launcher::stop(self);
    }
}

/// The server's flags for a launch; the request deadlines are off, since a
/// prompt near the native context reads for minutes.
pub fn launch_args(setting: &Setting) -> Vec<String> {
    let chunk = setting.chunk.to_string();
    let mut args = vec!["--profile".to_string(), if setting.budget_bytes.is_some() { "none" } else { "rtx5090" }.to_string()];
    for (flag, value) in [
        ("--model-max-context", setting.context.to_string()),
        ("--model-prefill-chunk", chunk.clone()),
        ("--model-prefill-chunk-solo", chunk),
        ("--spec-decode-lanes", setting.lanes.to_string()),
        ("--spec-backend", if setting.speculation { "mtp" } else { "off" }.to_string()),
        ("--server-request-timeout", "0".to_string()),
        ("--server-stream-timeout", "0".to_string()),
    ] {
        args.extend([flag.to_string(), value]);
    }
    if let Some(budget) = setting.budget_bytes {
        args.extend(["--vram-budget-bytes".to_string(), budget.to_string()]);
        args.extend(["--vram-allow-expert-cache-below-floor".to_string(), "true".to_string()]);
    }
    args
}

/// One launch to make, and what to measure on it.
#[derive(Debug, Clone)]
struct Step {
    name: String,
    setting: Setting,
    /// A context the card refuses is tried shorter.
    shorter: bool,
    decode: Vec<u32>,
    ttft: Vec<u32>,
    long_ttft: bool,
    long_request: bool,
}

/// The launches the choices are made from.
fn first_steps(opts: &Options) -> Vec<Step> {
    let lanes = opts.lanes.iter().copied().max().unwrap_or(1);
    let setting = Setting { speculation: false, lanes, chunk: opts.chunks[0], context: CELL_CONTEXT, budget_bytes: None };
    let off = Step {
        name: OFF.to_string(),
        setting: setting.clone(),
        shorter: false,
        decode: opts.lanes.clone(),
        ttft: opts.lanes.clone(),
        long_ttft: true,
        long_request: false,
    };
    let on = Step { name: ON.to_string(), setting: Setting { speculation: true, ..setting.clone() }, ..off.clone() };
    let chunks = opts.chunks[1..].iter().map(|&chunk| Step {
        name: format!("{CHUNK}{chunk}"),
        setting: Setting { chunk, ..setting.clone() },
        decode: Vec::new(),
        ttft: vec![1],
        ..off.clone()
    });
    [off.clone(), on].into_iter().chain(chunks).collect()
}

/// The launch that checks the chosen defaults load together, and the simulated
/// 16 GB card's: at one context, then at the longest that fits.
fn last_steps(opts: &Options, choices: &Choices) -> Vec<Step> {
    let chosen = Step {
        name: CHOSEN.to_string(),
        setting: Setting {
            speculation: choices.speculation.value.unwrap_or(false),
            lanes: choices.lanes.value.unwrap_or(DEFAULT_LANES),
            chunk: choices.chunk.value.unwrap_or(opts.chunks[0]),
            context: opts.context,
            budget_bytes: None,
        },
        shorter: true,
        decode: Vec::new(),
        ttft: Vec::new(),
        long_ttft: false,
        long_request: true,
    };
    let sim = Step {
        name: SIM16.to_string(),
        setting: Setting { speculation: false, lanes: 1, chunk: 2048, context: CELL_CONTEXT, budget_bytes: Some(BUDGET_16GB_BYTES) },
        decode: vec![1],
        ttft: vec![1],
        long_request: false,
        ..chosen.clone()
    };
    let longest = Step {
        name: SIM16_LONGEST.to_string(),
        setting: Setting { context: opts.context, ..sim.setting.clone() },
        ttft: Vec::new(),
        ..sim.clone()
    };
    vec![chosen, sim, longest]
}

fn say(msg: &str) {
    eprintln!("{} qwen4: {msg}", crate::time::utc_timestamp(crate::time::unix_now()));
}

/// Make every launch and measure it, one after the other; the record is on
/// disk after each.
pub fn run(opts: &Options, server: &mut dyn Server) -> Record {
    let now = || crate::time::utc_timestamp(crate::time::unix_now());
    let mut record = Record {
        schema: SCHEMA.to_string(),
        started_at: now(),
        finished_at: now(),
        server: opts.server.clone(),
        artifact: opts.artifact.clone(),
        ttft_tokens: opts.ttft_tokens,
        long_ttft_tokens: opts.long_ttft_tokens,
        launches: Vec::new(),
    };
    let mut make = |record: &mut Record, steps: Vec<Step>| {
        for step in steps {
            let launch = measure(opts, server, &step);
            record.launches.push(launch);
            record.finished_at = now();
            if let Err(e) = save(record, &opts.out) {
                say(&format!("the record was not written: {e}"));
            }
        }
    };
    make(&mut record, first_steps(opts));
    let choices = choose(&record, &opts.thresholds);
    make(&mut record, last_steps(opts, &choices));
    record
}

fn save(record: &Record, out: &Path) -> Result<(), String> {
    let json = serde_json::to_string_pretty(record).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(out).and_then(|()| std::fs::write(out.join("qwen4.json"), json + "\n")).map_err(|e| e.to_string())
}

fn measure(opts: &Options, server: &mut dyn Server, step: &Step) -> Launch {
    let mut launch = Launch {
        name: step.name.clone(),
        setting: step.setting.clone(),
        refused_contexts: Vec::new(),
        errors: Vec::new(),
        cells: Vec::new(),
        long_ttft_ms: None,
        long_request: None,
        plan: None,
        decode_hit_rate: None,
        draft_acceptance: None,
    };
    let dir = opts.out.join(step.name.replace(' ', "-"));
    if let Err(e) = std::fs::create_dir_all(&dir) {
        launch.errors.push(format!("{}: {e}", dir.display()));
        return launch;
    }
    let launched = loop {
        say(&format!("{}: {} tokens of context", step.name, launch.setting.context));
        // A start that never ran writes no log: the one before it is not its.
        let _ = std::fs::remove_file(dir.join("server.log"));
        let started = server.start(&launch_args(&launch.setting), &dir);
        let log = std::fs::read_to_string(dir.join("server.log")).unwrap_or_default();
        match (started, refusal_in(&log)) {
            (Ok(launched), _) => {
                launch.plan = plan_in(&log);
                break launched;
            }
            (Err(_), Some(refusal)) if refusal.context_too_long && step.shorter && launch.setting.context > CONTEXT_STEP => {
                launch.refused_contexts.push(launch.setting.context);
                launch.setting.context -= CONTEXT_STEP;
            }
            (Err(e), refusal) => {
                launch.errors.push(refusal.map_or(e, |r| r.error));
                return launch;
            }
        }
    };
    cells(opts, step, &launched, &mut launch);
    server.stop();
    launch
}

/// What `step` measures on the load that serves, each figure that cannot be
/// read named in the launch's errors.
fn cells(opts: &Options, step: &Step, launched: &Launched, launch: &mut Launch) {
    let api = HttpEndpoint::with_timeout(&launched.base, Some(Duration::from_secs(3600)));
    match api.get_json("/v1/models").map(|models| models.pointer("/data/0/max_model_len").and_then(Value::as_u64)) {
        Ok(Some(context)) => launch.setting.context = context as u32,
        _ => launch.errors.push("GET /v1/models names no context for the load".to_string()),
    }
    if launch.plan.is_none() {
        launch.errors.push("the load's log has no plan".to_string());
    }
    // A cold server's first request pays one-off costs.
    let _ = api.complete(&request("warmup", "Say hello.".to_string(), 16));

    let template = ServerTemplate::new(&launched.base);
    let metrics = || HttpEndpoint::new(&launched.metrics).get_text("/metrics").ok().map(|text| Metrics::parse(&text));
    let before = metrics();
    let mut decoded: Vec<LaneCell> = Vec::new();
    for &lanes in &step.decode {
        let speed = decode_together(&api, lanes as usize, opts.reply_tokens).map_err(|e| launch.errors.push(format!("decode at {lanes}: {e}")));
        decoded.push(LaneCell { lanes, decode_tok_s: speed.ok(), ttft_ms: None });
    }
    let after = metrics();
    launch.decode_hit_rate = expert_between(before.as_ref(), after.as_ref(), ExpertPhase::Decode).and_then(|e| e.hit_rate);
    launch.draft_acceptance =
        after.as_ref().and_then(Metrics::speculative).and_then(|now| speculative_delta(before.as_ref().and_then(Metrics::speculative), now).acceptance);
    launch.cells = decoded;

    first_tokens(opts, step, &api, &template, launch);
    if step.long_request {
        match long_request(&api, &template, launch.setting.context) {
            Ok(long) => launch.long_request = Some(long),
            Err(e) => launch.errors.push(format!("the request near the context: {e}")),
        }
    }
}

fn request(id: &str, prompt: String, max_tokens: u32) -> Request {
    Request {
        id: id.to_string(),
        class: RequestClass::Main,
        prompt,
        max_tokens,
        stream: true,
        include_usage: true,
        enable_thinking: Some(false),
        images: Vec::new(),
    }
}

/// The requests a decode cell sends: whole groups of `lanes`.
fn decode_requests(lanes: usize) -> usize {
    DECODE_REQUESTS.next_multiple_of(lanes)
}

/// The tokens a second `lanes` requests for code decode together, `lanes` at
/// once.
fn decode_together(api: &HttpEndpoint, lanes: usize, reply_tokens: u32) -> Result<f64, String> {
    let prompts: Vec<String> = (0..decode_requests(lanes))
        .map(|i| format!("{}\n\nEnd with usage example {}.", LONG_REPLIES[i % LONG_REPLIES.len()].1.trim(), i + 1))
        .collect();
    let (mut tokens, mut ms) = (0.0, 0.0);
    for group in prompts.chunks(lanes) {
        let outcomes = std::thread::scope(|scope| {
            let sent: Vec<_> =
                group.iter().map(|prompt| scope.spawn(|| api.complete(&request("decode", prompt.clone(), reply_tokens)))).collect();
            sent.into_iter().map(|s| s.join().expect("a request's thread")).collect::<Result<Vec<_>, _>>()
        })
        .map_err(|e| e.to_string())?;
        let first = outcomes.iter().map(|o| o.ttft_ms).fold(f64::INFINITY, f64::min);
        let last = outcomes.iter().map(|o| o.total_ms).fold(0.0, f64::max);
        tokens += outcomes.iter().map(|o| f64::from(o.n_tokens.saturating_sub(1))).sum::<f64>();
        ms += last - first;
    }
    if ms > 0.0 { Ok(tokens * 1000.0 / ms) } else { Err("the replies came whole: no time to divide by".to_string()) }
}

/// The step's times to first token, on prompts numbered across the launch so
/// that none is warm from another. A prompt length that cannot be measured is
/// named in the launch's errors and leaves the others their figures.
fn first_tokens(opts: &Options, step: &Step, api: &HttpEndpoint, template: &dyn PromptTemplate, launch: &mut Launch) {
    // (lanes at once, the prompt's tokens); one alone is sampled more.
    let mut asked: Vec<(u32, u32)> = Vec::new();
    for &lanes in &step.ttft {
        asked.extend(std::iter::repeat_n((lanes, opts.ttft_tokens), if lanes == 1 { opts.samples } else { 1 }));
    }
    if step.long_ttft {
        asked.extend(std::iter::repeat_n((1, opts.long_ttft_tokens), opts.samples));
    }
    if asked.is_empty() {
        return;
    }
    let specs: Vec<PromptSetSpec<'_>> = asked
        .iter()
        .map(|&(lanes, tokens)| PromptSetSpec { label: "ttft", count: lanes as usize, target_tokens: tokens as usize, suffix: "" })
        .collect();
    let sets = match crate::ttft::generate_run_prompt_sets(template, None, &specs) {
        Ok(sets) => sets,
        Err(e) => return launch.errors.push(format!("time to first token: {e}")),
    };
    let mut measured: Vec<((u32, u32), f64)> = Vec::new();
    for (&(lanes, tokens), set) in asked.iter().zip(sets) {
        let cell = crate::g3::measure_throughput_cell_with(api, tokens, crate::ttft::DEFAULT_MAX_TOKENS, lanes as usize, || set);
        let void = cell.bad_samples().first().map(|bad| bad.void_reason.clone().unwrap_or_default());
        match cell.error.clone().or(void) {
            Some(e) => launch.errors.push(format!("time to first token of {tokens}, {lanes} at once: {e}")),
            None => measured.extend(cell.samples.iter().map(|s| ((lanes, tokens), s.ttft_ms))),
        }
    }
    let median = |lanes: u32, tokens: u32| {
        crate::ttft::median(&measured.iter().filter(|m| m.0 == (lanes, tokens)).map(|m| m.1).collect::<Vec<_>>())
    };
    for &lanes in &step.ttft {
        let ttft_ms = median(lanes, opts.ttft_tokens);
        match launch.cells.iter_mut().find(|c| c.lanes == lanes) {
            Some(cell) => cell.ttft_ms = ttft_ms,
            None => launch.cells.push(LaneCell { lanes, decode_tok_s: None, ttft_ms }),
        }
    }
    launch.long_ttft_ms = if step.long_ttft { median(1, opts.long_ttft_tokens) } else { None };
}

/// One request whose prompt all but fills the context.
fn long_request(api: &HttpEndpoint, template: &dyn PromptTemplate, context: u32) -> Result<LongRequest, String> {
    let room = context.saturating_sub(LONG_REQUEST_TOKENS) as usize;
    let text = |words: usize| format!("{}\n\nWhat are these notes about?", crate::round_arms::soup_text(807, words, 0));
    let words = words_for(room, &mut |words| Ok(template.encode_user_message(&text(words))?.len()))?;
    say(&format!("a request of {words} words, near the context of {context} tokens"));
    let outcome = api.complete(&request("near-context", text(words), LONG_REQUEST_TOKENS)).map_err(|e| e.to_string())?;
    let decode_ms = outcome.total_ms - outcome.ttft_ms;
    Ok(LongRequest {
        prompt_tokens: outcome.prompt_tokens.ok_or("the server counted no prompt tokens")?,
        ttft_ms: outcome.ttft_ms,
        decode_tok_s: (decode_ms > 0.0 && outcome.n_tokens > 1).then(|| f64::from(outcome.n_tokens - 1) * 1000.0 / decode_ms),
    })
}

/// A number of words whose prompt is at most `room` tokens and within a
/// twentieth of it; `count` is a prompt's length.
fn words_for(room: usize, count: &mut dyn FnMut(usize) -> Result<usize, String>) -> Result<usize, String> {
    let aim = room - room / 50;
    let mut words = 1000;
    for _ in 0..6 {
        let tokens = count(words)?;
        if tokens <= room && tokens + room / 20 >= room {
            return Ok(words);
        }
        words = (words as f64 * aim as f64 / tokens.max(1) as f64) as usize;
    }
    Err(format!("no prompt lands near {room} tokens"))
}

// ── the server's log ──────────────────────────────────────────────────────

/// The events of a server's log (one JSON object a line when its output is no
/// terminal) in order: each one's name and attributes.
pub(crate) fn events(log: &str) -> Vec<(String, Value)> {
    log.lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .filter_map(|mut event| Some((event["event_name"].as_str()?.to_string(), event["attributes"].take())))
        .collect()
}

/// The plans a load made, off its log; `None` when it reports none.
pub fn plan_in(log: &str) -> Option<Plan> {
    let events = events(log);
    let last = |name: &str| events.iter().rev().find(|e| e.0 == name).map(|e| &e.1);
    let vram = last("ignis.runtime.flash_next_plan")?;
    let host = last("ignis.runtime.flash_next_host_plan")?;
    Some(Plan {
        expert_cache_bytes: vram["expert_cache_bytes"].as_u64()?,
        expert_pool_bytes: host["expert_pool_bytes"].as_u64()?,
        host_needed_bytes: host["planned_bytes"].as_u64()? + host["margin_bytes"].as_u64()?,
    })
}

/// Why a load did not start.
pub struct Refusal {
    pub error: String,
    /// The card has no room for the context asked: a shorter one may load.
    pub context_too_long: bool,
}

/// The last error a start that did not serve logged.
pub fn refusal_in(log: &str) -> Option<Refusal> {
    let events = events(log);
    let (name, error) = events.iter().rev().find_map(|(name, attributes)| Some((name, attributes["error"].as_str()?.to_string())))?;
    let vram = error.contains("--model-max-context") || error.contains("the VRAM expert cache would get");
    let ram = events.iter().any(|e| e.0 == "ignis.runtime.flash_next_host_plan_refused");
    Some(Refusal { context_too_long: name == "ignis.model.load_failed" && vram && !ram, error })
}

/// The processes that compute on the card, off `nvidia-smi pmon -c 1`: type
/// `C`, where an application that also draws is `C+G`.
pub fn computing(pmon: &str) -> Vec<String> {
    pmon.lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| line.split_whitespace().collect::<Vec<_>>())
        .filter(|fields| fields.get(2) == Some(&"C"))
        .map(|fields| format!("{} (pid {})", fields.last().unwrap_or(&""), fields[1]))
        .collect()
}

// ── the table ─────────────────────────────────────────────────────────────

/// The run's one table, the defaults it chose and whether a 16 GB card can use
/// the model.
pub fn render(record: &Record, t: &Thresholds) -> String {
    let seconds = |ms: Option<f64>| ms.map(|ms| format!("{:.2}", ms / 1000.0));
    let mut rows: Vec<(String, Vec<Option<String>>)> = Vec::new();
    let mut row = |label: String, of: &dyn Fn(&Launch) -> Option<String>| {
        let cells: Vec<_> = record.launches.iter().map(of).collect();
        if cells.iter().any(Option::is_some) {
            rows.push((label, cells));
        }
    };
    row("context, tokens".to_string(), &|l| Some(l.setting.context.to_string()));
    row("lanes".to_string(), &|l| Some(l.setting.lanes.to_string()));
    row("prefill chunk".to_string(), &|l| Some(l.setting.chunk.to_string()));
    row("speculation".to_string(), &|l| Some(if l.setting.speculation { "on" } else { "off" }.to_string()));
    let mut lanes: Vec<u32> = record.launches.iter().flat_map(|l| l.cells.iter().map(|c| c.lanes)).collect();
    lanes.sort_unstable();
    lanes.dedup();
    for &n in &lanes {
        let label = if n == 1 { "decode, alone, tok/s".to_string() } else { format!("decode, {n} lanes together, tok/s") };
        row(label, &|l| l.decode(n).map(|speed| format!("{speed:.1}")));
    }
    for &n in &lanes {
        let at_once = if n == 1 { "alone".to_string() } else { format!("{n} at once") };
        row(format!("first token of {}, {at_once}, s", record.ttft_tokens), &|l| seconds(l.cell(n)?.ttft_ms));
    }
    row(format!("first token of {}, alone, s", record.long_ttft_tokens), &|l| seconds(l.long_ttft_ms));
    row("request near the context, tokens".to_string(), &|l| Some(l.long_request.as_ref()?.prompt_tokens.to_string()));
    row("its first token, s".to_string(), &|l| seconds(Some(l.long_request.as_ref()?.ttft_ms)));
    row("its decode, tok/s".to_string(), &|l| Some(format!("{:.1}", l.long_request.as_ref()?.decode_tok_s?)));
    row("drafts accepted".to_string(), &|l| Some(format!("{:.0}%", l.draft_acceptance? * 100.0)));
    row("experts kept in RAM, off the card".to_string(), &|l| Some(format!("{:.0}%", l.plan.as_ref()?.experts_in_ram() * 100.0)));
    row("expert reads the card answers, decoding".to_string(), &|l| Some(format!("{:.1}%", l.decode_hit_rate? * 100.0)));
    row("free RAM needed, GiB".to_string(), &|l| Some(format!("{:.1}", l.plan.as_ref()?.host_needed_bytes as f64 / GIB)));

    let mut out = format!("Qwen4-35B-A3B, {} to {}\n{}\n{}\n\n", record.started_at, record.finished_at, record.server, record.artifact);
    let names: Vec<_> = record.launches.iter().map(|l| Some(l.name.clone())).collect();
    let rule = vec![Some("--:".to_string()); names.len()];
    let table = [("measure".to_string(), names), ("---".to_string(), rule)].into_iter().chain(rows);
    for (label, cells) in table {
        out.push_str(&format!("| {label} |"));
        for cell in cells {
            out.push_str(&format!(" {} |", cell.unwrap_or_else(|| "-".to_string())));
        }
        out.push('\n');
    }
    out.push('\n');
    for launch in &record.launches {
        if !launch.refused_contexts.is_empty() {
            let refused: Vec<String> = launch.refused_contexts.iter().map(u32::to_string).collect();
            out.push_str(&format!("{}: the card has no room for a context of {}\n", launch.name, refused.join(", ")));
        }
        for error in &launch.errors {
            out.push_str(&format!("{}: {error}\n", launch.name));
        }
    }

    let choices = choose(record, t);
    out.push_str("\nThe rtx5090 profile's defaults, as measured:\n");
    let mut choice = |name: &str, value: Option<String>, why: &str| {
        out.push_str(&format!("{name}: {} -- {why}\n", value.unwrap_or_else(|| "no default chosen".to_string())));
    };
    let on_off = |on| if on { "on" } else { "off" }.to_string();
    choice("speculation", choices.speculation.value.map(on_off), &choices.speculation.why);
    choice("lanes", choices.lanes.value.map(|n| n.to_string()), &choices.lanes.why);
    choice("prefill chunk", choices.chunk.value.map(|n| n.to_string()), &choices.chunk.why);
    choice("context", choices.context.value.map(|n| n.to_string()), &choices.context.why);
    match profile_entry(&choices) {
        Some(entry) => out.push_str(&format!("{entry}\n")),
        None => out.push_str("No profile entry: a default was not chosen.\n"),
    }

    const STOPS: &str = "The ticket stops here: the owner decides before anything is uploaded.";
    out.push_str(&match sixteen(record, t) {
        Sixteen::Usable(how) => format!("\nThe simulated 16 GB run is usable: {how}.\n"),
        Sixteen::NotUsable(why) => format!("\nThe simulated 16 GB run is NOT usable: {}.\n{STOPS}\n", why.join("; ")),
        Sixteen::NotMeasured(why) => format!("\nThe simulated 16 GB run was not measured, so it is NOT usable: {why}.\n{STOPS}\n"),
    });
    out
}

/// 0 for a run that chose every default and found the 16 GB card usable, 2 for
/// one that found it is not, 1 for one that left something unmeasured.
pub fn exit_code(record: &Record, t: &Thresholds) -> u8 {
    match sixteen(record, t) {
        Sixteen::NotUsable(_) => 2,
        Sixteen::Usable(_) if profile_entry(&choose(record, t)).is_some() => 0,
        _ => 1,
    }
}

/// The processes that compute on the card now; an error when nothing can say.
pub fn card_users() -> Result<Vec<String>, String> {
    let out = crate::round_arms::system_tool("nvidia-smi").args(["pmon", "-c", "1"]).output().map_err(|e| format!("nvidia-smi pmon: {e}"))?;
    if !out.status.success() {
        return Err(format!("nvidia-smi pmon: {}", out.status));
    }
    Ok(computing(&String::from_utf8_lossy(&out.stdout)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn launch(name: &str, speculation: bool, chunk: u32, decode: &[(u32, f64)]) -> Launch {
        Launch {
            name: name.to_string(),
            setting: Setting { speculation, lanes: 8, chunk, context: 131_072, budget_bytes: None },
            refused_contexts: Vec::new(),
            errors: Vec::new(),
            cells: decode.iter().map(|&(lanes, t)| LaneCell { lanes, decode_tok_s: Some(t), ttft_ms: Some(1000.0) }).collect(),
            long_ttft_ms: Some(9000.0),
            long_request: None,
            plan: None,
            decode_hit_rate: None,
            draft_acceptance: None,
        }
    }

    fn record(launches: Vec<Launch>) -> Record {
        Record {
            schema: SCHEMA.to_string(),
            started_at: "2026-12-05T08:00:00Z".to_string(),
            finished_at: "2026-12-05T09:00:00Z".to_string(),
            server: "ignis-server.exe sha256 0123456789ab".to_string(),
            artifact: "qwen4.ninfer".to_string(),
            ttft_tokens: 8192,
            long_ttft_tokens: 65_536,
            launches,
        }
    }

    fn speculation(off: &[(u32, f64)], on: &[(u32, f64)]) -> Option<bool> {
        let r = record(vec![launch(OFF, false, 1024, off), launch(ON, true, 1024, on)]);
        choose(&r, &Thresholds::default()).speculation.value
    }

    #[test]
    fn speculation_is_on_only_where_it_decodes_faster_and_costs_the_other_lane_counts_nothing() {
        assert_eq!(speculation(&[(1, 100.0), (4, 250.0)], &[(1, 104.0), (4, 245.0)]), Some(true));
        // A gain inside the noise.
        assert_eq!(speculation(&[(1, 100.0), (4, 250.0)], &[(1, 102.0), (4, 260.0)]), Some(false));
        // Faster alone, slower together.
        assert_eq!(speculation(&[(1, 100.0), (4, 250.0)], &[(1, 130.0), (4, 240.0)]), Some(false));
    }

    #[test]
    fn speculation_that_did_not_load_is_no_choice_and_names_why() {
        let mut on = launch(ON, true, 1024, &[]);
        on.errors.push("the MTP companion is missing".to_string());
        let r = record(vec![launch(OFF, false, 1024, &[(1, 100.0)]), on]);
        let choice = choose(&r, &Thresholds::default()).speculation;
        assert_eq!(choice.value, None);
        assert_eq!(choice.why, "not measured: spec on: the MTP companion is missing");
    }

    #[test]
    fn the_lanes_are_the_last_step_that_still_decodes_faster_together() {
        let lanes = |decode: &[(u32, f64)]| choose(&record(vec![launch(OFF, false, 1024, decode)]), &Thresholds::default()).lanes.value;
        assert_eq!(lanes(&[(1, 100.0), (2, 170.0), (4, 250.0), (8, 255.0)]), Some(4));
        assert_eq!(lanes(&[(1, 100.0), (2, 170.0), (4, 250.0), (8, 300.0)]), Some(8));
        assert_eq!(lanes(&[(1, 100.0), (2, 101.0), (4, 250.0)]), Some(1), "a step that gains nothing ends it");
    }

    #[test]
    fn the_lanes_are_read_where_speculation_was_chosen() {
        let off = launch(OFF, false, 1024, &[(1, 100.0), (2, 190.0), (4, 350.0)]);
        let on = launch(ON, true, 1024, &[(1, 180.0), (2, 345.0), (4, 350.0)]);
        let choices = choose(&record(vec![off, on]), &Thresholds::default());
        assert_eq!((choices.speculation.value, choices.lanes.value), (Some(true), Some(2)));
    }

    fn chunk_arm(chunk: u32, short: f64, long: f64) -> Launch {
        let mut arm = launch(&format!("chunk {chunk}"), false, chunk, &[(1, 100.0)]);
        arm.cells[0].ttft_ms = Some(short);
        arm.long_ttft_ms = Some(long);
        arm
    }

    #[test]
    fn the_chunk_is_the_smallest_within_a_tenth_of_the_best_at_both_prompt_lengths() {
        let mut off = chunk_arm(1024, 1300.0, 9500.0);
        off.name = OFF.to_string();
        // The speculative launch has another chunk's figures to give and is no arm.
        let on = launch(ON, true, 512, &[(1, 100.0)]);
        let arms = vec![off, on, chunk_arm(8192, 1000.0, 9000.0), chunk_arm(2048, 1090.0, 9800.0), chunk_arm(4096, 1000.0, 9100.0)];
        assert_eq!(choose(&record(arms.clone()), &Thresholds::default()).chunk.value, Some(2048));

        let mut slower = arms.clone();
        slower[3].long_ttft_ms = Some(10_000.0);
        assert_eq!(choose(&record(slower), &Thresholds::default()).chunk.value, Some(4096));

        let mut refused = arms;
        refused[2] = chunk_arm(8192, 1.0, 1.0);
        (refused[2].cells, refused[2].long_ttft_ms) = (Vec::new(), None);
        refused[2].errors.push("the VRAM plan needs more".to_string());
        let choice = choose(&record(refused), &Thresholds::default()).chunk;
        assert_eq!(choice.value, Some(2048));
        assert!(choice.why.ends_with("; 8192 not measured (the VRAM plan needs more)"), "{}", choice.why);
    }

    #[test]
    fn only_the_chunk_launches_choose_the_chunk() {
        let mut off = chunk_arm(1024, 1300.0, 9500.0);
        off.name = OFF.to_string();
        let mut chosen = chunk_arm(512, 1.0, 1.0);
        chosen.name = CHOSEN.to_string();
        let choice = choose(&record(vec![off, chunk_arm(2048, 1000.0, 9000.0), chosen]), &Thresholds::default()).chunk;
        assert_eq!(choice.value, Some(2048));
    }

    #[test]
    fn every_group_of_a_decode_cell_has_as_many_requests_as_lanes() {
        assert_eq!([1, 2, 4, 8].map(decode_requests), [8, 8, 8, 8]);
        assert_eq!((decode_requests(3), decode_requests(16)), (9, 16));
    }

    /// A run with everything measured: speculation on, 4 lanes, chunk 1024,
    /// the whole native context, a 16 GB card that serves.
    fn whole() -> Record {
        let off = launch(OFF, false, 1024, &[(1, 100.0), (2, 170.0), (4, 250.0)]);
        let on = launch(ON, true, 1024, &[(1, 150.0), (2, 220.0), (4, 300.0)]);
        let mut chosen = launch(CHOSEN, true, 1024, &[]);
        chosen.setting.context = 983_040;
        chosen.refused_contexts = vec![1_048_576];
        chosen.long_request = Some(LongRequest { prompt_tokens: 965_000, ttft_ms: 180_000.0, decode_tok_s: Some(90.0) });
        let mut sim = launch(SIM16, false, 2048, &[(1, 42.0)]);
        sim.setting.budget_bytes = Some(15_753_940_042);
        sim.plan = Some(Plan { expert_cache_bytes: 9 << 30, expert_pool_bytes: 12 << 30, host_needed_bytes: 20 << 30 });
        let mut longest = sim.clone();
        longest.name = SIM16_LONGEST.to_string();
        longest.setting.context = 524_288;
        record(vec![off, on, chunk_arm(2048, 1000.0, 9000.0), chosen, sim, longest])
    }

    #[test]
    fn the_context_is_the_longest_that_loaded_and_answered() {
        let mut r = whole();
        let choice = choose(&r, &Thresholds::default()).context;
        assert_eq!(choice.value, Some(983_040));
        assert_eq!(choice.why, "loaded with the other defaults and answered a request of 965000 tokens; the card refused 1 longer");

        let chosen = r.launches.iter_mut().find(|l| l.name == CHOSEN).unwrap();
        chosen.long_request = None;
        chosen.errors.push("the long request: timed out".to_string());
        let choices = choose(&r, &Thresholds::default());
        assert_eq!(choices.context.why, "not measured: chosen: the long request: timed out");
        assert_eq!(profile_entry(&choices), None, "a profile entry needs every default");
    }

    #[test]
    fn the_chosen_defaults_are_the_profiles_values() {
        assert_eq!(
            profile_entry(&choose(&whole(), &Thresholds::default())).unwrap(),
            json!({
                "model": { "qwen435ba3b": { "max_context": 983040, "prefill_chunk": 1024 } },
                "spec": { "qwen435ba3b": { "backend": "mtp", "decode_lanes": 4 } },
            })
        );
    }

    #[test]
    fn a_16_gb_card_is_usable_when_it_decodes_fits_a_context_and_fits_the_ram() {
        let t = Thresholds::default();
        assert_eq!(
            sixteen(&whole(), &t),
            Sixteen::Usable("at a context of 131072 tokens it decodes 42.0 tok/s and needs 20.0 GiB of free RAM".to_string())
        );
        assert_eq!(whole().launch(SIM16).unwrap().plan.as_ref().unwrap().experts_in_ram(), 0.25);

        let stricter = Thresholds { decode_16gb_min: 42.5, context_16gb_min: 131_073, host_ram_gib_max: 19.5, ..t.clone() };
        assert_eq!(
            sixteen(&whole(), &stricter),
            Sixteen::NotUsable(vec![
                "it decodes 42.0 tok/s, under 42.5".to_string(),
                "its context is 131072 tokens, under 131073".to_string(),
                "it needs 20.0 GiB of free RAM, over 19.5".to_string(),
            ])
        );
        // On the thresholds themselves it passes.
        let edge = Thresholds { decode_16gb_min: 42.0, context_16gb_min: 131_072, host_ram_gib_max: 20.0, ..t };
        assert!(matches!(sixteen(&whole(), &edge), Sixteen::Usable(_)));
    }

    /// The speed and the context are one load's: the longest context that fits
    /// has a speed of its own in the table, and lends the verdict neither.
    #[test]
    fn the_longest_context_a_16_gb_card_fits_does_not_stand_in_for_the_one_it_decodes_at() {
        let mut r = whole();
        r.launches.iter_mut().find(|l| l.name == SIM16).unwrap().setting.context = 32_768;
        assert_eq!(sixteen(&r, &Thresholds::default()), Sixteen::NotUsable(vec!["its context is 32768 tokens, under 65536".to_string()]));
    }

    #[test]
    fn a_16_gb_run_that_did_not_load_is_never_usable() {
        let mut r = whole();
        let sim = r.launches.iter_mut().find(|l| l.name == SIM16).unwrap();
        (sim.cells, sim.plan) = (Vec::new(), None);
        sim.errors.push("not enough RAM".to_string());
        assert_eq!(sixteen(&r, &Thresholds::default()), Sixteen::NotMeasured("16 GB: not enough RAM".to_string()));
        r.launches.retain(|l| l.name != SIM16);
        assert_eq!(sixteen(&r, &Thresholds::default()), Sixteen::NotMeasured("it was not launched".to_string()));
    }

    const PLAN_LOG: &str = r#"not a log line
{"event_name":"ignis.runtime.flash_next_host_plan","attributes":{"planned_bytes":14000000000,"margin_bytes":4294967296,"expert_pool_bytes":12079595520,"available_bytes":50000000000}}
{"event_name":"ignis.runtime.flash_next_plan","attributes":{"expert_cache_bytes":9059696640,"kv_pool_policy":"offloaded"}}
"#;

    #[test]
    fn the_plan_is_read_off_the_servers_log() {
        let plan = plan_in(PLAN_LOG).unwrap();
        assert_eq!(plan, Plan { expert_cache_bytes: 9_059_696_640, expert_pool_bytes: 12_079_595_520, host_needed_bytes: 18_294_967_296 });
        assert_eq!(plan.experts_in_ram(), 0.25);
        assert_eq!(plan_in("starting"), None);
    }

    fn load_failed(error: &str) -> String {
        json!({ "event_name": "ignis.model.load_failed", "attributes": { "artifact": "q.ninfer", "error": error } }).to_string() + "
"
    }

    #[test]
    fn only_a_refusal_a_shorter_context_lifts_lowers_the_context() {
        let too_long = load_failed("the VRAM plan needs 9 bytes; shrink it with a smaller --model-max-context (now 1048576)");
        assert_eq!(refusal_in(&too_long).map(|r| r.context_too_long), Some(true));
        let cache = load_failed("the VRAM expert cache would get 5 bytes, short of the 9 its K-class pools need");
        assert_eq!(refusal_in(&cache).map(|r| r.context_too_long), Some(true));

        let companion = load_failed("the MTP companion is missing: qwen4_35b_a3b_mtp_3p0-v2.ninfer");
        let refused = refusal_in(&companion).unwrap();
        assert!(!refused.context_too_long);
        assert_eq!(refused.error, "the MTP companion is missing: qwen4_35b_a3b_mtp_3p0-v2.ninfer");

        // A start refused before its load says why in an event of its own.
        let config = json!({ "event_name": "ignis.config.invalid", "attributes": { "error": "--model-max-context 9: too small" } }).to_string();
        let refused = refusal_in(&config).unwrap();
        assert!(!refused.context_too_long && refused.error == "--model-max-context 9: too small");

        // A load short of RAM names the context among the ways out: it is not
        // the card that refuses it.
        let ram = "{\"event_name\":\"ignis.runtime.flash_next_host_plan_refused\",\"attributes\":{}}
".to_string()
            + &load_failed("not enough RAM: lower --model-max-context");
        assert_eq!(refusal_in(&ram).map(|r| r.context_too_long), Some(false));
        assert!(refusal_in(PLAN_LOG).is_none());
    }

    /// `nvidia-smi pmon -c 1` beside a conversion (2026-12-04): a desktop
    /// application is `C+G`, a process that computes is `C`.
    const PMON: &str = "# gpu         pid   type     sm    mem    enc    dec    jpg    ofa    command 
# Idx           #    C/G      %      %      %      %      %      %    name 
    0      31900   C+G      3      0      -      -      -      -    slack.exe      
    0      54516     C     84     40      -      -      -      -    python.exe     
";

    #[test]
    fn what_computes_on_the_card_is_named_and_the_desktop_is_not() {
        assert_eq!(computing(PMON), ["python.exe (pid 54516)"]);
        assert!(computing(&PMON.replace("     C     84", "   C+G     84")).is_empty());
    }

    #[test]
    fn the_table_has_a_column_a_launch_and_a_row_a_measure() {
        let text = render(&whole(), &Thresholds::default());
        let row = |label: &str| text.lines().find(|l| l.starts_with(&format!("| {label} "))).unwrap_or_else(|| panic!("no `{label}` in\n{text}"));
        let cells = |label: &str| row(label).split('|').map(str::trim).filter(|c| !c.is_empty()).skip(1).map(str::to_string).collect::<Vec<_>>();
        assert_eq!(cells("measure"), ["spec off", "spec on", "chunk 2048", "chosen", "16 GB", "16 GB longest"]);
        assert_eq!(cells("context, tokens"), ["131072", "131072", "131072", "983040", "131072", "524288"]);
        assert_eq!(cells("decode, 4 lanes together, tok/s"), ["250.0", "300.0", "-", "-", "-", "-"]);
        assert_eq!(cells("first token of 8192, alone, s"), ["1.00", "1.00", "1.00", "-", "1.00", "1.00"]);
        assert_eq!(cells("first token of 65536, alone, s"), ["9.00", "9.00", "9.00", "9.00", "9.00", "9.00"]);
        assert_eq!(cells("request near the context, tokens"), ["-", "-", "-", "965000", "-", "-"]);
        assert_eq!(cells("experts kept in RAM, off the card"), ["-", "-", "-", "-", "25%", "25%"]);
        assert_eq!(cells("free RAM needed, GiB"), ["-", "-", "-", "-", "20.0", "20.0"]);
        assert!(!text.contains("drafts accepted"), "a measure no launch has is no row:\n{text}");
    }

    #[test]
    fn the_report_names_the_defaults_and_why_and_what_was_not_measured() {
        let text = render(&whole(), &Thresholds::default());
        assert!(text.contains("\nspeculation: on -- "), "{text}");
        assert!(text.contains("\nlanes: 4 -- "), "{text}");
        assert!(text.contains("\nprefill chunk: 1024 -- "), "{text}");
        assert!(text.contains("\ncontext: 983040 -- loaded with the other defaults"), "{text}");
        assert!(text.contains(r#"{"model":{"qwen435ba3b":{"max_context":983040,"prefill_chunk":1024}},"#), "{text}");
        assert!(text.ends_with("\nThe simulated 16 GB run is usable: at a context of 131072 tokens it decodes 42.0 tok/s and needs 20.0 GiB of free RAM.\n"), "{text}");

        let mut r = whole();
        let on = r.launches.iter_mut().find(|l| l.name == ON).unwrap();
        (on.cells, on.errors) = (Vec::new(), vec!["the MTP companion is missing".to_string()]);
        let text = render(&r, &Thresholds::default());
        assert!(text.contains("\nspec on: the MTP companion is missing\n"), "{text}");
        assert!(text.contains("\nspeculation: no default chosen -- not measured: spec on: the MTP companion is missing\n"), "{text}");
        assert!(text.contains("No profile entry: a default was not chosen.\n"), "{text}");
        assert_eq!(exit_code(&r, &Thresholds::default()), 1);
    }

    #[test]
    fn a_16_gb_run_that_is_not_usable_stops_the_ticket_in_so_many_words() {
        let t = Thresholds { decode_16gb_min: 50.0, ..Thresholds::default() };
        let text = render(&whole(), &t);
        assert!(
            text.ends_with(
                "\nThe simulated 16 GB run is NOT usable: it decodes 42.0 tok/s, under 50.0.\n\
                 The ticket stops here: the owner decides before anything is uploaded.\n"
            ),
            "{text}"
        );
        assert_eq!((exit_code(&whole(), &Thresholds::default()), exit_code(&whole(), &t)), (0, 2));

        let mut r = whole();
        r.launches.retain(|l| l.name != SIM16);
        let text = render(&r, &t);
        assert!(text.contains("The simulated 16 GB run was not measured, so it is NOT usable: it was not launched.\nThe ticket stops here"), "{text}");
        assert_eq!(exit_code(&r, &t), 1);
    }
}
