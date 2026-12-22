//! `ignis-bench structured` (GitHub #1005, spec #997): the scripted acceptance
//! scenario of structured output, played against a running server.
//!
//! **The scene.** The same JSON answer is asked free (the schema in the
//! prompt, no `response_format`) and held (the same prompt under
//! `response_format` `json_schema`), and the same tool call free (`strict:
//! false`) and held (`strict: true`). Each of the four is asked alone, one
//! lane, and beside other requests: [`Options::neighbours`] free chat streams
//! that decode for as long as the cell runs. The free JSON prompt carries the
//! schema in its text, as the findings' "told" variant does: a prompt that
//! does not name the schema answers in prose and drafts worse, which is not a
//! baseline for a JSON answer. The held one asks the server to describe no
//! schema of its own (`ignis_describe_schema: false`), so the two render one
//! prompt and differ in the grammar alone (`server_cpu`'s
//! `the_benchs_free_and_held_json_answers_render_the_same_prompt` holds it);
//! the table gives each answer's tokens, so a reader sees where the grammar
//! made the held text another.
//!
//! **What the table reads.** Per cell: tokens per second, tokens an answer,
//! the held cell's rate over its free twin's, the sampled tokens the grammar
//! rejected (the server's `ignis_structured_misses_total` and
//! `_repairs_total`) per 100 tokens, how many answers parsed, and, beside
//! other requests, the neighbours' own tokens per second. The server's
//! counters, the drafts among them (`ignis_speculative_*`), are read over the
//! measured requests' window alone, after the neighbours' entry gap and
//! before their tail, and so are the neighbours' tokens. The drafts are the
//! server's, not per request: **drafted a token** is the tokens drafted over
//! every token the window wrote, the measured request's and the neighbours',
//! and **drafts kept** is that figure beside the held request over beside the
//! free one: a held request that turns its batch's rounds plain drafts nothing
//! beside it, which accepted over drafted cannot show, and the run is flagged
//! (exit 2) under [`Options::drafts_kept_floor`]. A text answer's rate is its
//! decode rate (tokens after the first over the time after it); a tool call
//! arrives whole, so its rate is timed over the whole request, prefill
//! included, free and held alike.
//!
//! **The drafter** is whatever the server was started with, read from
//! `GET /v1/config` (`spec.<family>.backend` or `spec.backend`, and its
//! window). One run is one server start: `--label` names the run, and "each
//! drafter and none" is one run per start.
//!
//! **A model that does not serve it.** A held request the server refuses
//! `model_unsupported` is not a figure: the kind is reported as not served,
//! and a run in which every kind is exits 3 without a table of figures.
//!
//! Exit 0 ok, 1 a void scenario (a request failed, an answer came back
//! empty), 2 a flag (drafts lost beside a held request), 3 the model serves
//! neither held kind.

use std::io::BufRead;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use serde::Serialize;
use serde_json::{json, Value};

use crate::client::{read_sse_stream_with, HttpEndpoint, Queueing, RetryPolicy};
use crate::small_card::{loaded_family, metrics_url_from_config, Metrics};

/// How many requests each cell measures.
pub const DEFAULT_REPEATS: usize = 3;
/// How many free chat streams run beside the measured request.
pub const DEFAULT_NEIGHBOURS: usize = 3;
/// The tokens a neighbour is asked for per request; it asks again until the cell ends.
pub const DEFAULT_NEIGHBOUR_TOKENS: u32 = 256;
/// The most tokens a measured answer may run to.
pub const DEFAULT_ANSWER_TOKENS: u32 = 512;
/// How long the neighbours decode before the measured request enters.
pub const DEFAULT_ENTRY_GAP: Duration = Duration::from_millis(1500);
/// The most one request may wait in all over its `engine_full` resends.
pub const DEFAULT_RETRY_TOTAL_WAIT: Duration = Duration::from_secs(300);
/// The refusal code of a model that does not serve the request.
pub const UNSUPPORTED_CODE: &str = "model_unsupported";
/// The drafts a token beside the held request over beside the free one below
/// which the run is flagged: a held request that turns its batch's rounds
/// plain leaves its neighbours next to none, and the noise between two cells
/// stays well above it.
pub const DEFAULT_DRAFTS_KEPT_FLOOR: f64 = 0.5;

const TOOL_NAME: &str = "create_task";
const JSON_PROMPT: &str = "Plan the release of a small web application. Give a title, a priority and the tasks to do, each with an id, a short text and whether it is done.";
const TOOL_PROMPT: &str = "Add a task to the board: write the release notes for the next version, high priority, tagged docs and release. Call the tool.";
const NEIGHBOUR_PROMPT: &str = "Write a long, plain-prose essay about the history of the printing press, in many paragraphs.";

#[derive(Debug, Clone)]
pub struct Options {
    pub endpoint: String,
    /// The run's name in the table; `None`: the drafter the server reports.
    pub label: Option<String>,
    pub repeats: usize,
    pub neighbours: usize,
    pub neighbour_tokens: u32,
    pub answer_tokens: u32,
    pub entry_gap: Duration,
    /// Where the metrics listener is; `None`: where `GET /v1/config` says.
    pub metrics: Option<String>,
    pub retry: RetryPolicy,
    /// The drafts kept beside a held request below which the run is flagged
    /// ([`DEFAULT_DRAFTS_KEPT_FLOOR`]).
    pub drafts_kept_floor: f64,
}

impl Options {
    pub fn new(endpoint: impl Into<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
            label: None,
            repeats: DEFAULT_REPEATS,
            neighbours: DEFAULT_NEIGHBOURS,
            neighbour_tokens: DEFAULT_NEIGHBOUR_TOKENS,
            answer_tokens: DEFAULT_ANSWER_TOKENS,
            entry_gap: DEFAULT_ENTRY_GAP,
            metrics: None,
            retry: RetryPolicy { total_wait: DEFAULT_RETRY_TOTAL_WAIT, ..RetryPolicy::default() },
            drafts_kept_floor: DEFAULT_DRAFTS_KEPT_FLOOR,
        }
    }
}

/// What is asked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    JsonAnswer,
    ToolCall,
}

impl Kind {
    pub const ALL: [Kind; 2] = [Kind::JsonAnswer, Kind::ToolCall];

    pub fn label(self) -> &'static str {
        match self {
            Self::JsonAnswer => "JSON answer",
            Self::ToolCall => "tool call",
        }
    }
}

/// Free or held to a grammar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    Free,
    Held,
}

impl Mode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Free => "free",
            Self::Held => "held",
        }
    }
}

// ── the requests ─────────────────────────────────────────────────────────

/// The answer's schema: a title, a priority, and tasks.
pub fn answer_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "title": { "type": "string" },
            "priority": { "type": "string", "enum": ["low", "medium", "high"] },
            "tasks": { "type": "array", "items": {
                "type": "object",
                "properties": {
                    "id": { "type": "integer" },
                    "text": { "type": "string" },
                    "done": { "type": "boolean" },
                },
                "required": ["id", "text", "done"],
                "additionalProperties": false,
            } },
        },
        "required": ["title", "priority", "tasks"],
        "additionalProperties": false,
    })
}

fn tool_parameters() -> Value {
    json!({
        "type": "object",
        "properties": {
            "title": { "type": "string" },
            "priority": { "type": "string", "enum": ["low", "medium", "high"] },
            "tags": { "type": "array", "items": { "type": "string" } },
        },
        "required": ["title", "priority", "tags"],
        "additionalProperties": false,
    })
}

fn chat_body(prompt: &str, max_tokens: u32) -> Value {
    json!({
        "messages": [{ "role": "user", "content": prompt }],
        "max_tokens": max_tokens,
        "temperature": 0,
        "seed": 0,
        "stream": true,
        "stream_options": { "include_usage": true },
        "enable_thinking": false,
    })
}

/// The request of one cell's measured stream. The free and the held JSON
/// answers carry the same prompt, the schema in its text; the held one adds
/// `response_format` and asks the server not to describe the schema again
/// (`ignis_describe_schema: false`), so both render one prompt. The free and
/// the held tool call differ in `strict` only.
pub fn request_body(kind: Kind, mode: Mode, max_tokens: u32) -> Value {
    match kind {
        Kind::JsonAnswer => {
            let schema = answer_schema();
            let prompt = format!("{JSON_PROMPT}\nAnswer with one JSON object and nothing else, matching this JSON schema:\n{schema}");
            let mut body = chat_body(&prompt, max_tokens);
            if mode == Mode::Held {
                body["response_format"] = json!({ "type": "json_schema", "json_schema": { "name": "release_plan", "strict": true, "schema": schema } });
                body["ignis_describe_schema"] = json!(false);
            }
            body
        }
        Kind::ToolCall => {
            let mut body = chat_body(TOOL_PROMPT, max_tokens);
            body["tools"] = json!([{ "type": "function", "function": {
                "name": TOOL_NAME,
                "description": "Add a task to the board.",
                "parameters": tool_parameters(),
                "strict": mode == Mode::Held,
            } }]);
            body["tool_choice"] = json!("required");
            body
        }
    }
}

fn neighbour_body(tokens: u32) -> Value {
    chat_body(NEIGHBOUR_PROMPT, tokens)
}

// ── the stream ───────────────────────────────────────────────────────────

/// One streamed reply as the scenario needs it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Reply {
    /// The tokens the engine reported (`usage.completion_tokens`).
    pub tokens: u32,
    pub total_ms: f64,
    /// The first text chunk, `None` when the reply is a call that arrived whole.
    pub first_text_ms: Option<f64>,
    pub text: String,
    /// The tool call's arguments, fragments joined.
    pub arguments: String,
    pub called: bool,
    /// When the request was sent, and when each chunk with text arrived,
    /// from then: what [`Reply::tokens_between`] counts.
    pub started: Option<Instant>,
    pub chunk_times_ms: Vec<f64>,
}

impl Reply {
    /// Tokens per second: a text reply's decode rate, a call's whole-request rate.
    pub fn rate(&self) -> Option<(f64, f64)> {
        let (tokens, ms) = match self.first_text_ms {
            Some(first) => (self.tokens.saturating_sub(1), self.total_ms - first),
            None => (self.tokens, self.total_ms),
        };
        (tokens > 0 && ms > 0.0).then_some((f64::from(tokens), ms / 1000.0))
    }

    /// The tokens this reply wrote between `from` and `to`: its `tokens`
    /// shared out over its chunks (one chunk may carry a run of tokens), as
    /// many shares as chunks arrived in the window.
    pub fn tokens_between(&self, from: Instant, to: Instant) -> f64 {
        let (Some(started), false) = (self.started, self.chunk_times_ms.is_empty()) else {
            return 0.0;
        };
        let inside = self
            .chunk_times_ms
            .iter()
            .map(|&ms| started + Duration::from_secs_f64(ms.max(0.0) / 1000.0))
            .filter(|&at| at >= from && at <= to)
            .count();
        f64::from(self.tokens) * inside as f64 / self.chunk_times_ms.len() as f64
    }

    /// Whether the answer is what was asked: a JSON object, or a call whose arguments are.
    pub fn parses(&self, kind: Kind) -> bool {
        let text = match kind {
            Kind::JsonAnswer => self.text.trim(),
            Kind::ToolCall if !self.called => return false,
            Kind::ToolCall => self.arguments.trim(),
        };
        serde_json::from_str::<Value>(text).is_ok_and(|v| v.is_object())
    }
}

pub fn read_reply<R: BufRead>(reader: R, start: Instant) -> Result<Reply, String> {
    let mut arguments = String::new();
    let mut called = false;
    let outcome = read_sse_stream_with(reader, "/v1/chat/completions", start, &mut |_| true, &mut |chunk, _| {
        if let Some(calls) = chunk.pointer("/choices/0/delta/tool_calls").and_then(Value::as_array) {
            for call in calls {
                called = true;
                if let Some(fragment) = call.pointer("/function/arguments").and_then(Value::as_str) {
                    arguments.push_str(fragment);
                }
            }
        }
    })?;
    Ok(Reply {
        tokens: outcome.n_tokens,
        total_ms: outcome.total_ms,
        first_text_ms: outcome.token_times_ms.first().copied(),
        text: outcome.output,
        arguments,
        called,
        started: Some(start),
        chunk_times_ms: outcome.token_times_ms,
    })
}

fn stream_chat(ep: &HttpEndpoint, body: &Value) -> (Result<Reply, String>, Queueing) {
    let (opened, queueing) = ep.open_stream_queued("/v1/chat/completions", body);
    (opened.and_then(|(start, reader)| read_reply(reader, start)), queueing)
}

/// Whether a refusal is the model's not serving what the request asked.
pub fn is_unsupported(error: &str) -> bool {
    error.contains(&format!("[{UNSUPPORTED_CODE}]"))
}

// ── the cells ────────────────────────────────────────────────────────────

/// What the server's counters did over one cell.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub struct Counters {
    pub misses: f64,
    pub repairs: f64,
    pub drafted: f64,
    pub accepted: f64,
    pub rounds: f64,
}

/// The counters at one instant, `None` for a family the server does not export (yet).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Reading {
    pub misses: f64,
    pub repairs: f64,
    pub drafted: f64,
    pub accepted: f64,
    pub rounds: f64,
}

impl Reading {
    /// Absent families read 0: the server exports each only once it has counted one.
    pub fn of(metrics: &Metrics) -> Self {
        let total = |name: &str| metrics.total(name).unwrap_or(0.0);
        Self {
            misses: total("ignis_structured_misses_total"),
            repairs: total("ignis_structured_repairs_total"),
            drafted: total("ignis_speculative_drafted_tokens_total"),
            accepted: total("ignis_speculative_accepted_tokens_total"),
            rounds: total("ignis_speculative_rounds_total"),
        }
    }

    pub fn since(self, before: Self) -> Counters {
        let d = |a: f64, b: f64| (a - b).max(0.0);
        Counters {
            misses: d(self.misses, before.misses),
            repairs: d(self.repairs, before.repairs),
            drafted: d(self.drafted, before.drafted),
            accepted: d(self.accepted, before.accepted),
            rounds: d(self.rounds, before.rounds),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Cell {
    pub kind: Option<Kind>,
    pub mode: Option<Mode>,
    pub beside: bool,
    pub requests: usize,
    pub parsed: usize,
    pub tokens: u64,
    pub tok_per_s: Option<f64>,
    /// The neighbours' tokens per second each over the measured window;
    /// beside only.
    pub neighbour_tok_per_s: Option<f64>,
    /// The tokens the neighbours wrote over the measured window.
    pub neighbour_tokens: f64,
    /// The server's counters over the measured window; `None`: the server
    /// exports no metrics.
    pub counters: Option<Counters>,
    pub errors: Vec<String>,
}

impl Cell {
    pub fn misses_per_100_tokens(&self) -> Option<f64> {
        let counters = self.counters?;
        (self.tokens > 0).then(|| counters.misses * 100.0 / self.tokens as f64)
    }

    /// accepted / drafted over the cell; `None` with nothing drafted.
    pub fn acceptance(&self) -> Option<f64> {
        let counters = self.counters?;
        (counters.drafted > 0.0).then(|| counters.accepted / counters.drafted)
    }

    /// The tokens the server drafted over every token the window wrote, the
    /// measured requests' and the neighbours'; `None` with nothing written.
    pub fn drafted_per_token(&self) -> Option<f64> {
        let counters = self.counters?;
        let written = self.tokens as f64 + self.neighbour_tokens;
        (written > 0.0).then(|| counters.drafted / written)
    }

    /// The tokens of one answer, on average.
    pub fn tokens_per_answer(&self) -> Option<f64> {
        (self.requests > 0).then(|| self.tokens as f64 / self.requests as f64)
    }
}

/// The rate of many replies: their tokens over their time, not a mean of rates.
pub fn pooled_rate(replies: &[Reply]) -> Option<f64> {
    let (tokens, seconds) = replies.iter().filter_map(Reply::rate).fold((0.0, 0.0), |(t, s), (rt, rs)| (t + rt, s + rs));
    (seconds > 0.0).then(|| tokens / seconds)
}

#[derive(Debug, Clone, Serialize)]
pub struct KindReport {
    pub kind: Kind,
    /// What the server refused, when it does not serve this held kind.
    pub unsupported: Option<String>,
    pub cells: Vec<Cell>,
}

impl KindReport {
    pub fn cell(&self, mode: Mode, beside: bool) -> Option<&Cell> {
        self.cells.iter().find(|c| c.mode == Some(mode) && c.beside == beside)
    }

    /// The held cell's rate over its free twin's, `None` without both.
    pub fn ratio(&self, beside: bool) -> Option<f64> {
        let held = self.cell(Mode::Held, beside)?.tok_per_s?;
        let free = self.cell(Mode::Free, beside)?.tok_per_s?;
        (free > 0.0).then(|| held / free)
    }

    /// The drafts a token beside the held request over beside the free one:
    /// what the requests beside a held one kept of their drafts. `None`
    /// without both, or with nothing drafted beside the free one (no
    /// drafter).
    pub fn drafts_kept(&self) -> Option<f64> {
        let held = self.cell(Mode::Held, true)?.drafted_per_token()?;
        let free = self.cell(Mode::Free, true)?.drafted_per_token()?;
        (free > 0.0).then(|| held / free)
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Report {
    pub schema: &'static str,
    pub endpoint: String,
    pub label: String,
    /// The drafter the server reports: `dflash2 (7 drafts)`, `mtp`, `off`.
    pub drafter: String,
    pub kinds: Vec<KindReport>,
    pub voids: Vec<String>,
    /// What lost its drafts beside a held request, under the floor.
    pub flags: Vec<String>,
}

impl Report {
    /// Whether the model serves neither held kind.
    pub fn nothing_served(&self) -> bool {
        !self.kinds.is_empty() && self.kinds.iter().all(|k| k.unsupported.is_some())
    }

    pub fn exit_code(&self) -> u8 {
        if !self.voids.is_empty() {
            1
        } else if self.nothing_served() {
            3
        } else if !self.flags.is_empty() {
            2
        } else {
            0
        }
    }
}

/// What `kinds` flag: a kind whose requests beside the held one kept less of
/// their drafts than `floor` of what they kept beside the free one.
pub fn flags(kinds: &[KindReport], floor: f64) -> Vec<String> {
    kinds
        .iter()
        .filter_map(|k| {
            let kept = k.drafts_kept()?;
            (kept < floor).then(|| {
                format!(
                    "{}: beside the held request the server drafted {:.3} a token, beside the free one {:.3}: {kept:.2} kept, under {floor}",
                    k.kind.label(),
                    k.cell(Mode::Held, true).and_then(Cell::drafted_per_token).unwrap_or(0.0),
                    k.cell(Mode::Free, true).and_then(Cell::drafted_per_token).unwrap_or(0.0),
                )
            })
        })
        .collect()
}

/// The drafter `GET /v1/config` says the loaded model runs: the family's own
/// `spec.<family>.backend` beats the group's `spec.backend`, a `null` being
/// none. No backend is no speculation: `off`.
pub fn drafter_in(config: &Value, family: Option<&str>) -> String {
    let spec = config.get("spec");
    let set = |v: &&Value| !v.is_null();
    let value = |key: &str| {
        let scoped = family.and_then(|f| spec?.get(f)).and_then(|s| s.get(key)).filter(set);
        scoped.or_else(|| spec?.get(key).filter(set))
    };
    match value("backend").and_then(Value::as_str) {
        None | Some("off") => "off".to_string(),
        Some(backend) => match value("draft_tokens").and_then(Value::as_u64) {
            Some(tokens) => format!("{backend} ({tokens} drafts)"),
            None => backend.to_string(),
        },
    }
}

fn read_metrics(ep: &Option<HttpEndpoint>) -> Option<Reading> {
    let text = ep.as_ref()?.get_text("/metrics").ok()?;
    Some(Reading::of(&Metrics::parse(&text)))
}

/// One cell: `repeats` measured requests one after the other, beside
/// `neighbours` free streams when `beside`. The counters and the neighbours'
/// tokens are read over the measured requests' window: from after the entry
/// gap to the last measured reply, the neighbours' tail left out.
fn play_cell(ep: &HttpEndpoint, metrics: &Option<HttpEndpoint>, opts: &Options, kind: Kind, mode: Mode, beside: bool) -> Cell {
    let body = request_body(kind, mode, opts.answer_tokens);
    let stop = AtomicBool::new(false);
    let (measured, neighbour_replies, before, after, window) = std::thread::scope(|scope| {
        let neighbours: Vec<_> = (0..if beside { opts.neighbours } else { 0 })
            .map(|_| {
                scope.spawn(|| {
                    let mut replies = Vec::new();
                    while !stop.load(Ordering::Relaxed) {
                        match stream_chat(ep, &neighbour_body(opts.neighbour_tokens)).0 {
                            Ok(reply) => replies.push(reply),
                            Err(_) => break,
                        }
                    }
                    replies
                })
            })
            .collect();
        if beside {
            std::thread::sleep(opts.entry_gap);
        }
        let before = read_metrics(metrics);
        let from = Instant::now();
        let measured: Vec<_> = (0..opts.repeats).map(|_| stream_chat(ep, &body).0).collect();
        let to = Instant::now();
        let after = read_metrics(metrics);
        stop.store(true, Ordering::Relaxed);
        let replies: Vec<Reply> = neighbours.into_iter().flat_map(|n| n.join().unwrap_or_default()).collect();
        (measured, replies, before, after, (from, to))
    });
    let mut cell = Cell { kind: Some(kind), mode: Some(mode), beside, ..Cell::default() };
    let mut replies = Vec::new();
    for result in measured {
        match result {
            Ok(reply) => replies.push(reply),
            Err(e) => cell.errors.push(e),
        }
    }
    cell.requests = replies.len();
    cell.parsed = replies.iter().filter(|r| r.parses(kind)).count();
    cell.tokens = replies.iter().map(|r| u64::from(r.tokens)).sum();
    cell.tok_per_s = pooled_rate(&replies);
    if beside {
        let (from, to) = window;
        cell.neighbour_tokens = neighbour_replies.iter().map(|r| r.tokens_between(from, to)).sum();
        let seconds = to.duration_since(from).as_secs_f64() * opts.neighbours as f64;
        cell.neighbour_tok_per_s = (seconds > 0.0).then(|| cell.neighbour_tokens / seconds);
    }
    cell.counters = after.zip(before).map(|(after, before)| after.since(before));
    cell
}

pub fn run(opts: &Options) -> Result<Report, String> {
    let ep = HttpEndpoint::new(&opts.endpoint).with_retry(opts.retry);
    ep.get_json("/v1/models")?;
    let family = ep.get_json("/v1/models/catalog").ok().and_then(|c| loaded_family(&c));
    let config = ep.get_json("/v1/config")?;
    let drafter = drafter_in(&config, family.as_deref());
    let metrics_url = match &opts.metrics {
        Some(url) if url == "off" => None,
        Some(url) => Some(url.clone()),
        None => metrics_url_from_config(&opts.endpoint, Some(&config)).ok(),
    };
    let metrics = metrics_url.map(HttpEndpoint::new);
    if metrics.is_some() && read_metrics(&metrics).is_none() {
        eprintln!("structured: the metrics listener does not answer: the misses and the drafts are left out");
    }
    let mut report = Report {
        schema: "ignis-structured/2",
        endpoint: crate::small_card::redact_url(&ep.base_url),
        label: opts.label.clone().unwrap_or_else(|| drafter.clone()),
        drafter,
        kinds: Vec::new(),
        voids: Vec::new(),
        flags: Vec::new(),
    };
    for kind in Kind::ALL {
        // A held request the model does not serve is refused outright: ask a short one first.
        if let Err(e) = stream_chat(&ep, &request_body(kind, Mode::Held, 8)).0 {
            if is_unsupported(&e) {
                report.kinds.push(KindReport { kind, unsupported: Some(e), cells: Vec::new() });
            } else {
                report.voids.push(format!("{}: {e}", kind.label()));
            }
            continue;
        }
        let mut cells = Vec::new();
        for beside in [false, true] {
            for mode in [Mode::Free, Mode::Held] {
                eprintln!("structured: {} {} {}", kind.label(), mode.label(), if beside { "beside other requests" } else { "alone" });
                let cell = play_cell(&ep, &metrics, opts, kind, mode, beside);
                for e in &cell.errors {
                    report.voids.push(format!("{} {} {}: {e}", kind.label(), mode.label(), if beside { "beside" } else { "alone" }));
                }
                if cell.requests > 0 && cell.tok_per_s.is_none() {
                    report.voids.push(format!("{} {}: no tokens came back", kind.label(), mode.label()));
                }
                cells.push(cell);
            }
        }
        report.kinds.push(KindReport { kind, unsupported: None, cells });
    }
    report.flags = flags(&report.kinds, opts.drafts_kept_floor);
    Ok(report)
}

// ── the table ────────────────────────────────────────────────────────────

fn num(value: Option<f64>, digits: usize) -> String {
    value.map_or("-".to_string(), |v| format!("{v:.digits$}"))
}

pub fn render(report: &Report) -> String {
    let mut out = format!("structured output, run `{}`: drafter {}, {}\n", report.label, report.drafter, report.endpoint);
    if report.nothing_served() {
        out.push_str("\nthis model does not serve structured output: no figure.\n");
        for k in &report.kinds {
            out.push_str(&format!("  {}: {}\n", k.kind.label(), k.unsupported.as_deref().unwrap_or("")));
        }
        return out;
    }
    out.push_str(
        "\nkind        placement  mode  requests  parsed  tok/answer  tok/s   held/free  misses/100tok  neighbours tok/s  drafted/tok  accepted\n",
    );
    for k in &report.kinds {
        if let Some(refused) = &k.unsupported {
            out.push_str(&format!("{:<11} not served: {refused}\n", k.kind.label()));
            continue;
        }
        for beside in [false, true] {
            for mode in [Mode::Free, Mode::Held] {
                let Some(c) = k.cell(mode, beside) else { continue };
                let ratio = if mode == Mode::Held { num(k.ratio(beside), 3) } else { "-".to_string() };
                out.push_str(&format!(
                    "{:<11} {:<10} {:<5} {:>8}  {:>6}  {:>10}  {:>6}  {:>9}  {:>13}  {:>16}  {:>11}  {:>8}\n",
                    k.kind.label(),
                    if beside { "beside" } else { "alone" },
                    mode.label(),
                    c.requests,
                    c.parsed,
                    num(c.tokens_per_answer(), 1),
                    num(c.tok_per_s, 1),
                    ratio,
                    num(c.misses_per_100_tokens(), 2),
                    num(c.neighbour_tok_per_s, 1),
                    num(c.drafted_per_token(), 3),
                    c.acceptance().map_or("-".to_string(), |a| format!("{:.1}%", a * 100.0)),
                ));
            }
        }
        if let Some(kept) = k.drafts_kept() {
            out.push_str(&format!("{:<11} drafts kept beside the held request: {kept:.2} of beside the free one\n", k.kind.label()));
        }
    }
    for flag in &report.flags {
        out.push_str(&format!("FLAG: {flag}\n"));
    }
    for void in &report.voids {
        out.push_str(&format!("VOID: {void}\n"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_free_and_the_held_answer_share_a_prompt_and_differ_in_the_response_format() {
        let free = request_body(Kind::JsonAnswer, Mode::Free, 64);
        let held = request_body(Kind::JsonAnswer, Mode::Held, 64);
        assert_eq!(free["messages"], held["messages"]);
        assert!(free.get("response_format").is_none());
        assert_eq!(held["response_format"]["type"], "json_schema");
        assert_eq!(held["response_format"]["json_schema"]["schema"], answer_schema());
        assert_eq!(held["ignis_describe_schema"], false, "the prompt already carries the schema");
        assert!(free.get("ignis_describe_schema").is_none());
    }

    #[test]
    fn the_free_and_the_held_call_differ_in_strict_only() {
        let free = request_body(Kind::ToolCall, Mode::Free, 64);
        let mut held = request_body(Kind::ToolCall, Mode::Held, 64);
        assert_eq!(free["tools"][0]["function"]["strict"], false);
        assert_eq!(held["tools"][0]["function"]["strict"], true);
        held["tools"][0]["function"]["strict"] = json!(false);
        assert_eq!(free, held);
    }

    #[test]
    fn a_text_answer_is_timed_after_its_first_token_and_a_call_over_the_whole_request() {
        let text = Reply { tokens: 101, total_ms: 1500.0, first_text_ms: Some(500.0), ..Reply::default() };
        assert_eq!(text.rate(), Some((100.0, 1.0)));
        let call = Reply { tokens: 20, total_ms: 400.0, first_text_ms: None, called: true, arguments: "{}".into(), ..Reply::default() };
        assert_eq!(call.rate(), Some((20.0, 0.4)));
        assert_eq!(Reply::default().rate(), None);
    }

    #[test]
    fn a_pooled_rate_is_tokens_over_time_not_a_mean_of_rates() {
        let a = Reply { tokens: 101, total_ms: 1000.0, first_text_ms: Some(0.0), ..Reply::default() };
        let b = Reply { tokens: 11, total_ms: 1000.0, first_text_ms: Some(0.0), ..Reply::default() };
        let rate = pooled_rate(&[a, b]).unwrap();
        assert!((rate - 55.0).abs() < 0.01, "{rate}");
    }

    #[test]
    fn an_answer_parses_when_it_is_a_json_object() {
        let ok = Reply { text: " {\"a\": 1}\n".into(), ..Reply::default() };
        assert!(ok.parses(Kind::JsonAnswer));
        let fenced = Reply { text: "```json\n{\"a\": 1}\n```".into(), ..Reply::default() };
        assert!(!fenced.parses(Kind::JsonAnswer));
        let call = Reply { called: true, arguments: "{\"title\":\"x\"}".into(), ..Reply::default() };
        assert!(call.parses(Kind::ToolCall));
        let none = Reply { called: false, arguments: "{}".into(), ..Reply::default() };
        assert!(!none.parses(Kind::ToolCall));
    }

    #[test]
    fn the_counters_are_what_moved_over_the_cell_and_an_absent_family_reads_zero() {
        let before = Reading::of(&Metrics::parse("ignis_structured_misses_total{type=\"json_schema\"} 2\nignis_structured_misses_total{type=\"tool_call\"} 1\n"));
        let after = Reading::of(&Metrics::parse(
            "ignis_structured_misses_total{type=\"json_schema\"} 5\nignis_structured_misses_total{type=\"tool_call\"} 1\nignis_speculative_drafted_tokens_total 40\nignis_speculative_accepted_tokens_total 30\n",
        ));
        let moved = after.since(before);
        assert_eq!((moved.misses, moved.drafted, moved.accepted), (3.0, 40.0, 30.0));
        let cell = Cell { tokens: 150, counters: Some(moved), ..Cell::default() };
        assert_eq!(cell.misses_per_100_tokens(), Some(2.0));
        assert_eq!(cell.acceptance(), Some(0.75));
    }

    #[test]
    fn the_drafter_is_the_familys_backend_over_the_groups_and_none_is_off() {
        let config = json!({ "spec": { "backend": "mtp", "draft_tokens": 2, "qwen38": { "backend": "dflash2", "draft_tokens": 7 } } });
        assert_eq!(drafter_in(&config, Some("qwen38")), "dflash2 (7 drafts)");
        assert_eq!(drafter_in(&config, Some("qwen4")), "mtp (2 drafts)");
        assert_eq!(drafter_in(&json!({ "spec": { "qwen38": { "backend": null } } }), Some("qwen38")), "off");
        assert_eq!(drafter_in(&json!({}), None), "off");
        assert_eq!(drafter_in(&json!({ "spec": { "backend": "off", "draft_tokens": 7 } }), None), "off");
    }

    /// A reply's tokens in a window are its share of them per chunk that
    /// arrived in it, so a chunk that carries a run counts its run.
    #[test]
    fn a_replys_tokens_in_a_window_are_its_chunks_shares_that_arrived_in_it() {
        let start = Instant::now();
        let reply = Reply { tokens: 8, started: Some(start), chunk_times_ms: vec![0.0, 100.0, 200.0, 300.0], ..Reply::default() };
        let at = |ms: u64| start + Duration::from_millis(ms);
        assert_eq!(reply.tokens_between(at(50), at(250)), 4.0, "two chunks of four, eight tokens");
        assert_eq!(reply.tokens_between(at(400), at(500)), 0.0);
        assert_eq!(Reply::default().tokens_between(at(0), at(500)), 0.0);
    }

    /// Drafts kept is drafted a token beside the held request over beside
    /// the free one, every token of the window counted; a kind under the
    /// floor is flagged, and none with nothing drafted beside the free one.
    #[test]
    fn drafts_lost_beside_a_held_request_are_flagged_under_the_floor() {
        let cell = |mode, drafted: f64| Cell {
            mode: Some(mode),
            beside: true,
            requests: 2,
            tokens: 40,
            neighbour_tokens: 60.0,
            counters: Some(Counters { drafted, ..Counters::default() }),
            ..Cell::default()
        };
        let kind = |held: f64, free: f64| KindReport { kind: Kind::JsonAnswer, unsupported: None, cells: vec![cell(Mode::Free, free), cell(Mode::Held, held)] };
        assert_eq!(kind(90.0, 100.0).cell(Mode::Free, true).unwrap().drafted_per_token(), Some(1.0));
        assert_eq!(kind(90.0, 100.0).drafts_kept(), Some(0.9));
        assert!(flags(&[kind(90.0, 100.0)], DEFAULT_DRAFTS_KEPT_FLOOR).is_empty());
        let lost = flags(&[kind(5.0, 100.0)], DEFAULT_DRAFTS_KEPT_FLOOR);
        assert_eq!(lost.len(), 1, "{lost:?}");
        assert!(lost[0].contains("JSON answer") && lost[0].contains("0.05 kept"), "{lost:?}");
        assert_eq!(kind(0.0, 0.0).drafts_kept(), None, "no drafter, nothing to keep");
        assert!(flags(&[kind(0.0, 0.0)], DEFAULT_DRAFTS_KEPT_FLOOR).is_empty());
    }

    #[test]
    fn the_held_over_free_ratio_needs_both_cells() {
        let cell = |mode, rate| Cell { mode: Some(mode), tok_per_s: rate, ..Cell::default() };
        let kind = KindReport { kind: Kind::JsonAnswer, unsupported: None, cells: vec![cell(Mode::Free, Some(200.0)), cell(Mode::Held, Some(190.0))] };
        assert_eq!(kind.ratio(false), Some(0.95));
        assert_eq!(kind.ratio(true), None);
    }

    #[test]
    fn a_run_with_nothing_served_exits_3_and_a_void_outranks_it() {
        let refused = |kind| KindReport { kind, unsupported: Some("POST x -> 400: no [model_unsupported]".into()), cells: Vec::new() };
        let mut report = Report {
            schema: "ignis-structured/2",
            endpoint: "http://h".into(),
            label: "mtp".into(),
            drafter: "mtp (2 drafts)".into(),
            kinds: vec![refused(Kind::JsonAnswer), refused(Kind::ToolCall)],
            voids: Vec::new(),
            flags: Vec::new(),
        };
        assert_eq!(report.exit_code(), 3);
        let text = render(&report);
        assert!(text.contains("does not serve structured output: no figure"), "{text}");
        assert!(!text.contains("tok/s"), "{text}");
        report.voids.push("x".into());
        assert_eq!(report.exit_code(), 1);
    }
}
