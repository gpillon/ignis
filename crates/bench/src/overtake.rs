//! `ignis-bench overtake` (GitHub #776, spec #767): the scripted acceptance
//! scenario of the overtake share, played against a running server.
//!
//! **The scene.** One long prompt (about 120K tokens, with an image) enters
//! first. A moment later a short conversation sends its first turn; the
//! server answers with a tool call, the harness plays the tool itself
//! (returns [`FILE_CONTENT`] as the tool result) and waits for the final reply.
//! Two neighbour requests of fixed work follow at once and wait in the queue:
//! one too big to overtake, its prompt wider than a prefill chunk, and one
//! short.
//!
//! **Two runs.** The share is set to 0, the scene played; then set to the
//! configured share (or `--share`) and played again. The share is switched by
//! `PATCH /v1/config` (`model.overtake_share`), waiting out the reload the
//! patch begins, and read back from `GET /v1/config` before the scene, so a
//! run states the share it measured. A share the server does not take voids
//! the scenario. Once a `PATCH` went out, the key is put back as the server's
//! file held it, on every way out: its value when the file set it, removed
//! (`null`) when it did not, so no run leaves a key behind.
//!
//! **Measured client-side.** Every time is a timestamp of the harness: the long
//! prompt's prefill is its time to first token, the short conversation's full
//! reply time is its first send to its final reply, the tool round trip
//! included. Nothing is read from the request log.
//!
//! **A refusal is waited out.** The HTTP API never queues: a request the
//! engine has no lane for is refused `503 engine_full` with a `Retry-After`,
//! and the client's retry is the admission (#327). Every request of the scene
//! is resent so, within [`Options::retry`], and its time runs from its first
//! send, the waits included; the run records which requests were refused.
//! One refused past the policy is a failed request.
//!
//! **Flags.** An error detector, not a gate: a long prompt slowed beyond what
//! the shares allow plus a margin, and a short conversation that did not
//! improve. At overtake share `s` the long prompt's prefill is stretched by
//! at most `1 / (1 - s)`, since overtakes may take `s` of its prefill time,
//! and by `1 / (1 - d)` more, `d` the server's decode share, which each
//! overtaking call waits out while lanes decode. Exit 0 ok, 2 a flag, 1 a void
//! scenario.

use std::io::BufRead;
use std::time::{Duration, Instant};

use serde::Serialize;
use serde_json::{json, Value};

use crate::client::{ms_since, read_sse_stream_with, HttpEndpoint, Queueing, RetryPolicy};
use crate::small_card::{loaded_family, profile_name};
use crate::ttft::{generate_prompt, generate_prompt_with_suffix, png_data_uri, sample_image, PromptTemplate};

/// The long prompt's length in tokens, before its image.
pub const DEFAULT_LONG_TOKENS: usize = 120_000;
/// How long the long prompt is alone before the short conversation enters.
pub const DEFAULT_ENTRY_GAP: Duration = Duration::from_secs(3);
/// How long the short conversation's first turn is ahead of the neighbours.
pub const DEFAULT_STAGGER: Duration = Duration::from_millis(200);
/// The margin over the share's allowance a long prompt may be slowed by, percent.
pub const DEFAULT_MARGIN_PCT: f64 = 10.0;
/// How much shorter the short conversation's full reply must be at the share
/// than at 0 to count as improved, percent.
pub const DEFAULT_IMPROVE_PCT: f64 = 5.0;
/// How long a reload may take before the scenario gives up.
pub const DEFAULT_RELOAD_TIMEOUT: Duration = Duration::from_secs(900);
/// The tokens a neighbour is asked for: its fixed work.
pub const NEIGHBOUR_TOKENS: u32 = 128;
/// How far the big neighbour's prompt runs past the widest prefill chunk the
/// server names, in tokens.
pub const BIG_NEIGHBOUR_MARGIN_TOKENS: usize = 512;
/// The most one request of the scene may wait in all, over its `engine_full`
/// resends: at share 0 on two lanes a neighbour waits out the whole long
/// prefill, about 40 s under `rtx-16gb` on the RTX 5090, longer on a slower
/// card.
pub const DEFAULT_RETRY_TOTAL_WAIT: Duration = Duration::from_secs(300);
/// The decode share a server runs with when `model.decode_share` is unset:
/// both catalog families' own, 25 percent.
pub const DEFAULT_DECODE_SHARE: u8 = 25;
/// The file the harness's tool returns.
pub const FILE_CONTENT: &str = "fn main() {\n    println!(\"hello from the overtake bench\");\n}\n";
/// The tool the short conversation is offered.
const TOOL_NAME: &str = "read_file";
/// How often the server is asked whether a reload has landed.
const POLL: Duration = Duration::from_millis(200);

#[derive(Debug, Clone)]
pub struct Options {
    pub endpoint: String,
    /// The share of the second run; `None`: the one the server runs with.
    pub share: Option<u8>,
    pub long_tokens: usize,
    pub entry_gap: Duration,
    pub stagger: Duration,
    pub margin_pct: f64,
    pub improve_pct: f64,
    pub reload_timeout: Duration,
    /// The long prompt's image (PNG bytes); `None`: a synthetic one.
    pub image: Option<Vec<u8>>,
    /// How each request of the scene waits out and resends a `503`
    /// `engine_full`: the replay's policy, on by default here with its own
    /// budget, [`DEFAULT_RETRY_TOTAL_WAIT`]; `max_retries: 0` turns it off.
    pub retry: RetryPolicy,
}

impl Options {
    pub fn new(endpoint: impl Into<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
            share: None,
            long_tokens: DEFAULT_LONG_TOKENS,
            entry_gap: DEFAULT_ENTRY_GAP,
            stagger: DEFAULT_STAGGER,
            margin_pct: DEFAULT_MARGIN_PCT,
            improve_pct: DEFAULT_IMPROVE_PCT,
            reload_timeout: DEFAULT_RELOAD_TIMEOUT,
            image: None,
            retry: RetryPolicy { total_wait: DEFAULT_RETRY_TOTAL_WAIT, ..RetryPolicy::default() },
        }
    }
}

/// One played scene, at one share. A time is `None` when its request failed,
/// the reason in `errors`.
#[derive(Debug, Clone, Default, Serialize)]
pub struct RunRecord {
    /// The share asked for.
    pub share: u8,
    /// The share `GET /v1/config` reported before the scene (`None`: it
    /// reports none).
    pub measured_share: Option<u8>,
    pub long_prefill_ms: Option<f64>,
    pub long_total_ms: Option<f64>,
    /// The tokens the engine reported cached for the long prompt.
    pub long_cached_tokens: Option<u32>,
    /// The short conversation, its tool round trip included.
    pub short_full_ms: Option<f64>,
    /// Its first turn, up to the tool call.
    pub short_first_turn_ms: Option<f64>,
    pub neighbour_ms: [Option<f64>; 2],
    /// The requests refused `engine_full` and resent, in the scene's order;
    /// one never refused is left out. Its time above holds the waits.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub refused: Vec<Refused>,
    pub errors: Vec<String>,
}

/// A request of the scene.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SceneRequest {
    LongPrompt,
    ShortFirstTurn,
    ShortSecondTurn,
    #[serde(rename = "neighbour_1")]
    Neighbour1,
    #[serde(rename = "neighbour_2")]
    Neighbour2,
}

impl SceneRequest {
    /// Its name in the table.
    pub fn label(self) -> &'static str {
        match self {
            Self::LongPrompt => "long prompt",
            Self::ShortFirstTurn => "short conversation, first turn",
            Self::ShortSecondTurn => "short conversation, second turn",
            Self::Neighbour1 => "neighbour 1",
            Self::Neighbour2 => "neighbour 2",
        }
    }
}

/// A request refused `503 engine_full` and resent after its `Retry-After`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Refused {
    pub request: SceneRequest,
    /// How many times it was refused and resent.
    pub retries: u32,
    /// The time slept before the resends (ms), the refused round trips left
    /// out, as the replay counts it.
    pub retry_wait_ms: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Report {
    pub schema: &'static str,
    pub endpoint: String,
    pub profile: Option<String>,
    pub long_tokens: usize,
    pub margin_pct: f64,
    pub improve_pct: f64,
    /// What the server said of its prefill before the runs.
    pub prefill: Prefill,
    /// The big neighbour's prompt, in tokens.
    pub big_neighbour_tokens: usize,
    /// The runs, share 0 first.
    pub runs: Vec<RunRecord>,
    pub flags: Vec<String>,
    /// What made the scenario void: a failed request, a share not taken.
    pub voids: Vec<String>,
}

impl Report {
    /// The exit code: 1 void, 2 flagged, 0 ok.
    pub fn exit_code(&self) -> u8 {
        if !self.voids.is_empty() {
            1
        } else if !self.flags.is_empty() {
            2
        } else {
            0
        }
    }
}

// ── the stream ───────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// A streamed chat reply as the scenario needs it.
#[derive(Debug, Clone, Default)]
pub struct Reply {
    /// The first token of any channel, or the first tool-call chunk.
    pub first_ms: Option<f64>,
    pub total_ms: f64,
    pub text: String,
    pub tool_calls: Vec<ToolCall>,
    pub cached_tokens: Option<u32>,
}

/// Read one SSE `chat.completion.chunk` stream, through the replay's reader.
/// Unlike the replay, a `tool_calls` delta counts as the reply's first token
/// and is collected, fragments joined by their index: the harness plays the
/// tool.
pub fn read_reply<R: BufRead>(reader: R, start: Instant) -> Result<Reply, String> {
    let mut tool_calls: Vec<ToolCall> = Vec::new();
    let mut first_call_ms: Option<f64> = None;
    let outcome = read_sse_stream_with(reader, "/v1/chat/completions", start, &mut |_| true, &mut |chunk, ms| {
        let Some(calls) = chunk.pointer("/choices/0/delta/tool_calls").and_then(Value::as_array) else {
            return;
        };
        for call in calls {
            first_call_ms.get_or_insert(ms);
            let index = call.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
            while tool_calls.len() <= index {
                tool_calls.push(ToolCall { id: String::new(), name: String::new(), arguments: String::new() });
            }
            let slot = &mut tool_calls[index];
            if let Some(id) = call.get("id").and_then(Value::as_str) {
                slot.id.push_str(id);
            }
            if let Some(name) = call.pointer("/function/name").and_then(Value::as_str) {
                slot.name.push_str(name);
            }
            if let Some(arguments) = call.pointer("/function/arguments").and_then(Value::as_str) {
                slot.arguments.push_str(arguments);
            }
        }
    })?;
    let first_token_ms = outcome.token_times_ms.first().copied();
    let first_ms = match (first_token_ms, first_call_ms) {
        (Some(token), Some(call)) => Some(token.min(call)),
        (token, call) => token.or(call),
    };
    Ok(Reply {
        first_ms,
        total_ms: outcome.total_ms,
        text: outcome.output,
        tool_calls,
        cached_tokens: outcome.cached_prompt_tokens,
    })
}

/// One streamed request through to its reply, timed from its first send,
/// with the `engine_full` refusals it was resent after. A failure says how
/// many there were.
fn stream_chat(ep: &HttpEndpoint, body: &Value) -> (Result<Reply, String>, Queueing) {
    let (opened, queueing) = ep.open_stream_queued("/v1/chat/completions", body);
    let reply = opened.and_then(|(start, reader)| read_reply(reader, start)).map_err(|e| match queueing.retries {
        0 => e,
        n => format!("{e} (after {n} resends on engine_full, {:.0} ms of waiting)", queueing.wait_ms),
    });
    (reply, queueing)
}

// ── the requests ─────────────────────────────────────────────────────────

fn chat_body(messages: Value, max_tokens: u32) -> Value {
    json!({
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "seed": 0,
        "stream": true,
        "stream_options": { "include_usage": true },
        "enable_thinking": false,
    })
}

fn long_body(text: &str, image_uri: &str) -> Value {
    chat_body(
        json!([{ "role": "user", "content": [
            { "type": "text", "text": text },
            { "type": "image_url", "image_url": { "url": image_uri } },
        ] }]),
        16,
    )
}

fn read_file_tool() -> Value {
    json!([{ "type": "function", "function": {
        "name": TOOL_NAME,
        "description": "Read a file of the project and return its content.",
        "parameters": { "type": "object", "properties": { "path": { "type": "string" } }, "required": ["path"] },
    } }])
}

const SHORT_ASK: &str = "Use the read_file tool to read src/main.rs, then say in one sentence what the program prints.";

fn short_first_turn() -> Value {
    let mut body = chat_body(json!([{ "role": "user", "content": SHORT_ASK }]), 128);
    body["tools"] = read_file_tool();
    body
}

/// The second turn: the first, the call the model made, and the file the
/// harness's tool returns.
fn short_second_turn(call: &ToolCall) -> Value {
    let mut body = chat_body(
        json!([
            { "role": "user", "content": SHORT_ASK },
            { "role": "assistant", "content": "", "tool_calls": [{
                "id": call.id, "type": "function",
                "function": { "name": call.name, "arguments": call.arguments },
            }] },
            { "role": "tool", "tool_call_id": call.id, "content": FILE_CONTENT },
        ]),
        128,
    );
    body["tools"] = read_file_tool();
    body
}

/// A neighbour's ask: its fixed work.
const NEIGHBOUR_ASK: &str = "Write the whole numbers from one to forty, separated by commas, and nothing else.";

/// The short neighbour: its ask alone, short enough to overtake.
fn short_neighbour_body() -> Value {
    chat_body(json!([{ "role": "user", "content": format!("Neighbour 2: {NEIGHBOUR_ASK}") }]), NEIGHBOUR_TOKENS)
}

/// The big neighbour: `text`, a prompt of its own wider than a prefill chunk
/// that ends with the ask, so it can never overtake.
fn big_neighbour_body(text: &str) -> Value {
    chat_body(json!([{ "role": "user", "content": text }]), NEIGHBOUR_TOKENS)
}

/// The big neighbour's prompt length: past the widest chunk the server names
/// by [`BIG_NEIGHBOUR_MARGIN_TOKENS`], so its uncached tail fits no chunk.
pub fn big_neighbour_tokens(prefill: &Prefill) -> usize {
    let solo = prefill.solo.unwrap_or(0);
    prefill.chunk.max(solo) as usize + BIG_NEIGHBOUR_MARGIN_TOKENS
}

/// The short conversation's two times: its first turn, and its full reply;
/// each turn's refusals in `queueing`.
fn play_short_conversation(ep: &HttpEndpoint, queueing: &mut [Queueing; 2]) -> Result<(f64, f64), String> {
    let start = Instant::now();
    let (first, waited) = stream_chat(ep, &short_first_turn());
    queueing[0] = waited;
    let first = first?;
    let first_turn_ms = ms_since(start);
    let call = first
        .tool_calls
        .iter()
        .find(|call| !call.name.is_empty())
        .ok_or_else(|| format!("the short conversation made no tool call (it answered: {:?})", first.text))?;
    let (second, waited) = stream_chat(ep, &short_second_turn(call));
    queueing[1] = waited;
    let second = second?;
    if second.first_ms.is_none() {
        return Err("the short conversation's final reply carried no token".to_string());
    }
    Ok((first_turn_ms, ms_since(start)))
}

fn joined<T, Q: Default>(name: &str, thread: std::thread::Result<(Result<T, String>, Q)>) -> (Result<T, String>, Q) {
    thread.unwrap_or_else(|_| (Err(format!("the {name} thread panicked")), Q::default()))
}

/// Play the scene once, `big` the big neighbour's request.
fn play_scene(ep: &HttpEndpoint, opts: &Options, long: &Value, big: &Value, record: &mut RunRecord) {
    let ((long_result, long_q), (short_result, short_q), (n0, n0_q), (n1, n1_q)) = std::thread::scope(|scope| {
        let long = scope.spawn(|| stream_chat(ep, long));
        std::thread::sleep(opts.entry_gap);
        let short = scope.spawn(|| {
            let mut queueing = [Queueing::default(); 2];
            (play_short_conversation(ep, &mut queueing), queueing)
        });
        std::thread::sleep(opts.stagger);
        let neighbour = |body: Value| {
            scope.spawn(move || {
                let (reply, queueing) = stream_chat(ep, &body);
                (reply.map(|reply| reply.total_ms), queueing)
            })
        };
        let (n0, n1) = (neighbour(big.clone()), neighbour(short_neighbour_body()));
        (joined("long", long.join()), joined("short", short.join()), joined("neighbour 1", n0.join()), joined("neighbour 2", n1.join()))
    });
    let waits = [
        (SceneRequest::LongPrompt, long_q),
        (SceneRequest::ShortFirstTurn, short_q[0]),
        (SceneRequest::ShortSecondTurn, short_q[1]),
        (SceneRequest::Neighbour1, n0_q),
        (SceneRequest::Neighbour2, n1_q),
    ];
    for (request, queueing) in waits {
        if queueing.retries > 0 {
            record.refused.push(Refused { request, retries: queueing.retries, retry_wait_ms: queueing.wait_ms });
        }
    }
    match long_result {
        Ok(reply) => {
            record.long_prefill_ms = reply.first_ms;
            record.long_total_ms = Some(reply.total_ms);
            record.long_cached_tokens = reply.cached_tokens;
            if reply.first_ms.is_none() {
                record.errors.push("the long prompt's reply carried no token".to_string());
            }
        }
        Err(e) => record.errors.push(format!("long prompt: {e}")),
    }
    match short_result {
        Ok((first, full)) => {
            record.short_first_turn_ms = Some(first);
            record.short_full_ms = Some(full);
        }
        Err(e) => record.errors.push(format!("short conversation: {e}")),
    }
    for (i, result) in [n0, n1].into_iter().enumerate() {
        match result {
            Ok(ms) => record.neighbour_ms[i] = Some(ms),
            Err(e) => record.errors.push(format!("neighbour {}: {e}", i + 1)),
        }
    }
}

// ── the share ────────────────────────────────────────────────────────────

/// The value of `model.<key>` a `GET /v1/config` document gives the loaded
/// model: its family's own beats the group's, a `null` being none.
fn model_value<'a>(config: &'a Value, family: Option<&str>, key: &str) -> Option<&'a Value> {
    let model = config.get("model")?;
    let set = |v: &&Value| !v.is_null();
    let scoped = family.and_then(|f| model.get(f)).and_then(|s| s.get(key)).filter(set);
    scoped.or_else(|| model.get(key).filter(set))
}

fn percent_in(config: &Value, family: Option<&str>, key: &str) -> Option<u8> {
    model_value(config, family, key).and_then(Value::as_u64).and_then(|n| u8::try_from(n).ok())
}

/// The overtake share a `GET /v1/config` document says the loaded model runs
/// with: its family's own value beats the group's. `None`: it says none.
pub fn share_in(config: &Value, family: Option<&str>) -> Option<u8> {
    percent_in(config, family, "overtake_share")
}

/// What the server says of its prefill, read before the runs: what the
/// allowance and the big neighbour are sized by.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Prefill {
    /// `model.decode_share`, [`DEFAULT_DECODE_SHARE`] when unset.
    pub decode_share: u8,
    /// `model.prefill_chunk`, the width while a lane decodes.
    pub chunk: u64,
    /// The solo width, while no lane decodes: the one the load runs, as
    /// `GET /v1/models` reports it for the loaded model (a number even when
    /// configured `auto`), else a number `GET /v1/config` configures. `None`:
    /// neither says.
    pub solo: Option<u64>,
}

impl Prefill {
    /// Read from a `GET /v1/config` document, the loaded family's own values
    /// first, and `loaded`, the loaded model's `GET /v1/models` entry. `Err`:
    /// it names no prefill chunk.
    pub fn read(config: &Value, loaded: Option<&Value>, family: Option<&str>) -> Result<Self, String> {
        let chunk = model_value(config, family, "prefill_chunk")
            .and_then(Value::as_u64)
            .ok_or("GET /v1/config reports no model.prefill_chunk: the big neighbour cannot be sized")?;
        let run = loaded.and_then(|m| m.get("prefill_chunk_solo")).and_then(Value::as_u64);
        let configured = model_value(config, family, "prefill_chunk_solo").and_then(Value::as_u64);
        Ok(Self {
            decode_share: percent_in(config, family, "decode_share").unwrap_or(DEFAULT_DECODE_SHARE),
            chunk,
            solo: run.or(configured),
        })
    }

    /// Whether the long prompt's chunks may change width under the scene:
    /// the solo width is other than the prefill chunk, or unknown.
    pub fn width_switches(&self) -> bool {
        self.solo != Some(self.chunk)
    }
}

fn read_share(ep: &HttpEndpoint, family: Option<&str>) -> Result<Option<u8>, String> {
    Ok(share_in(&ep.get_json("/v1/config")?, family))
}

/// `PATCH /v1/config` with `model.overtake_share`, `None` removing the key,
/// then wait for the reload it begins (a 202) to serve.
fn patch_share(ep: &HttpEndpoint, share: Option<u8>, timeout: Duration) -> Result<(), String> {
    let (status, _) = ep.patch_json("/v1/config", &json!({ "model": { "overtake_share": share } }))?;
    if status != 202 {
        return Ok(());
    }
    let deadline = Instant::now() + timeout;
    loop {
        if let Ok(models) = ep.get_json("/v1/models") {
            if models["status"] == "serving" {
                return Ok(());
            }
        }
        if Instant::now() >= deadline {
            let asked = share.map_or("null".to_string(), |s| s.to_string());
            return Err(format!("the reload for overtake_share {asked} did not serve again within {} s", timeout.as_secs()));
        }
        std::thread::sleep(POLL);
    }
}

/// `model.overtake_share` as the server's file held it before the first
/// `PATCH` (`GET /v1/config/origins`, the row shared by every family): what
/// the scenario puts back at its end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileShare {
    /// Set by the file (or an earlier `PATCH`, which the file keeps): put back
    /// its value.
    Set(u8),
    /// Not in the file: removed again, `null`.
    Unset,
    /// The origins do not say: the share the server ran with is put back, as
    /// a value.
    Unknown(u8),
}

impl FileShare {
    /// Read from a `GET /v1/config/origins` document and the `GET /v1/config`
    /// one; `configured` the share the server runs with.
    pub fn read(origins: Option<&Value>, config: &Value, configured: u8) -> Self {
        let row = origins.and_then(|o| o["data"].as_array()).and_then(|rows| {
            rows.iter().find(|row| row["key"] == "model.overtake_share" && row["scope"].is_null())
        });
        let shared = config.pointer("/model/overtake_share").and_then(Value::as_u64).and_then(|n| u8::try_from(n).ok());
        match (row.and_then(|row| row["source"].as_str()), shared) {
            (Some("file" | "live"), Some(share)) => Self::Set(share),
            (Some("file" | "live"), None) | (None, _) => Self::Unknown(configured),
            (Some(_), _) => Self::Unset,
        }
    }

    /// The `PATCH` that puts the key back after the scenario's last one
    /// asked for `last`; `None` when the file already holds what it held.
    pub fn restore_after(self, last: u8) -> Option<Option<u8>> {
        match self {
            Self::Set(share) | Self::Unknown(share) => (last != share).then_some(Some(share)),
            Self::Unset => Some(None),
        }
    }
}

// ── the flags ────────────────────────────────────────────────────────────

/// How far the long prompt's prefill may stretch at overtake share `share`
/// and decode share `decode_share`, percent: overtakes take at most `share`
/// of its prefill time, `1 / (1 - share)`, and each overtaking call waits out
/// the decode share while lanes decode, `1 / (1 - decode_share)` more.
pub fn prefill_stretch(share: u8, decode_share: u8) -> f64 {
    1.0 / (1.0 - f64::from(share) / 100.0) / (1.0 - f64::from(decode_share) / 100.0)
}

/// The longest the long prompt's prefill may take at `share` percent, given
/// `base_ms` at 0: its [`prefill_stretch`] at `decode_share`, plus
/// `margin_pct` percent.
pub fn prefill_allowance_ms(base_ms: f64, share: u8, decode_share: u8, margin_pct: f64) -> f64 {
    base_ms * prefill_stretch(share, decode_share) * (1.0 + margin_pct / 100.0)
}

/// What the two runs flag: the long prompt slowed beyond its allowance at
/// `decode_share`, the short conversation not improved by `improve_pct`. A
/// missing time is the run's void, not a flag.
pub fn flags(base: &RunRecord, on: &RunRecord, decode_share: u8, margin_pct: f64, improve_pct: f64) -> Vec<String> {
    let mut out = Vec::new();
    if let (Some(base_ms), Some(on_ms)) = (base.long_prefill_ms, on.long_prefill_ms) {
        let allowed = prefill_allowance_ms(base_ms, on.share, decode_share, margin_pct);
        if on_ms > allowed {
            out.push(format!(
                "long prompt slowed beyond the share: prefill {on_ms:.0} ms at share {} against {base_ms:.0} ms at 0 ({:+.1}%); the share allows {allowed:.0} ms (x{:.2} at decode share {decode_share}, plus {margin_pct}%)",
                on.share,
                (on_ms / base_ms - 1.0) * 100.0,
                prefill_stretch(on.share, decode_share),
            ));
        }
    }
    if let (Some(base_ms), Some(on_ms)) = (base.short_full_ms, on.short_full_ms) {
        if on_ms > base_ms * (1.0 - improve_pct / 100.0) {
            out.push(format!(
                "short conversation did not improve: {on_ms:.0} ms at share {} against {base_ms:.0} ms at 0 ({:+.1}%; an improvement of {improve_pct}% is asked)",
                on.share,
                (on_ms / base_ms - 1.0) * 100.0,
            ));
        }
    }
    out
}

/// What voids the scenario: a failed request, a share the server did not
/// take, a long prompt the server did not prefill cold.
fn voids_of(run: &RunRecord, long_tokens: usize) -> Vec<String> {
    let mut out: Vec<String> = run.errors.iter().map(|e| format!("share {}: {e}", run.share)).collect();
    if let Some(cached) = run.long_cached_tokens {
        // more than 1% of the prompt: the template's own head may be cached
        if cached as usize * 100 > long_tokens {
            out.push(format!("share {}: the long prompt was not cold, the server reports {cached} cached tokens", run.share));
        }
    }
    out
}

// ── the scenario ─────────────────────────────────────────────────────────

fn gradient_png() -> Result<Vec<u8>, String> {
    let (width, height) = (256u32, 256u32);
    let mut pixels = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        for x in 0..width {
            pixels.extend_from_slice(&[x as u8, y as u8, (x ^ y) as u8]);
        }
    }
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, width, height);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().map_err(|e| format!("encode the image: {e}"))?;
        writer.write_image_data(&pixels).map_err(|e| format!("encode the image: {e}"))?;
    }
    Ok(out)
}

/// Run the scenario against `opts.endpoint`: share 0, then the configured
/// share. `template` sizes the long prompt (the server's own tokenizer in a
/// real run). `Err`: nothing could be measured.
pub fn run(opts: &Options, template: &dyn PromptTemplate, session: u64) -> Result<Report, String> {
    let ep = HttpEndpoint::new(&opts.endpoint).with_retry(opts.retry);
    let models = ep.get_json("/v1/models")?;
    let data = models.get("data").and_then(Value::as_array).map(Vec::as_slice).unwrap_or_default();
    // The loaded model's entry, `active: true`, which the server lists first.
    let Some(loaded) = data.iter().find(|m| m.get("active") == Some(&Value::Bool(true))).or(data.first()) else {
        return Err(format!("no model answers at {}/v1/models", ep.base_url));
    };
    let origins = ep.get_json("/v1/config/origins").ok();
    let profile = origins.as_ref().and_then(profile_name);
    let family = ep.get_json("/v1/models/catalog").ok().and_then(|c| loaded_family(&c));
    let config = ep.get_json("/v1/config")?;
    let configured = share_in(&config, family.as_deref())
        .ok_or("GET /v1/config reports no model.overtake_share: this server has no overtake share")?;
    let target = opts.share.unwrap_or(configured);
    if target == 0 || target > 99 {
        return Err(if opts.share.is_none() {
            "the configured overtake share is 0 (off): pass --share <1..99> for the second run".to_string()
        } else {
            format!("--share {target}: the share is 1..=99 percent")
        });
    }
    let prefill = Prefill::read(&config, Some(loaded), family.as_deref())?;
    let png = match &opts.image {
        Some(bytes) => bytes.clone(),
        None => gradient_png()?,
    };
    let file_share = FileShare::read(origins.as_ref(), &config, configured);
    let retry = &opts.retry;
    eprintln!(
        "overtake: a request refused engine_full is resent after its Retry-After (up to {} times, each wait at most {} s, {} s of waiting in all)",
        retry.max_retries,
        retry.max_wait.as_secs_f64(),
        retry.total_wait.as_secs_f64()
    );
    let mut last_patch = None;
    let played = play_runs(&ep, opts, template, session, target, &prefill, &png, family.as_deref(), &mut last_patch);
    // Every way out, once a PATCH went out: the key as the file held it.
    let restored = match last_patch.and_then(|last| file_share.restore_after(last)) {
        None => Ok(()),
        Some(share) => {
            eprintln!("overtake: putting model.overtake_share back ({})", share.map_or("removed".to_string(), |s| s.to_string()));
            patch_share(&ep, share, opts.reload_timeout)
                .map_err(|e| format!("model.overtake_share was not put back as the file held it ({file_share:?}): {e}"))
        }
    };
    let (runs, voids) = match (played, restored) {
        (Ok(played), Ok(())) => played,
        (Ok((runs, mut voids)), Err(e)) => {
            voids.push(e);
            (runs, voids)
        }
        (Err(e), Ok(())) => return Err(e),
        (Err(e), Err(restore)) => return Err(format!("{e}; {restore}")),
    };
    let flags = if voids.is_empty() {
        flags(&runs[0], &runs[1], prefill.decode_share, opts.margin_pct, opts.improve_pct)
    } else {
        Vec::new()
    };
    Ok(Report {
        schema: "ignis-overtake/1",
        endpoint: crate::small_card::redact_url(&ep.base_url),
        profile,
        long_tokens: opts.long_tokens,
        margin_pct: opts.margin_pct,
        improve_pct: opts.improve_pct,
        big_neighbour_tokens: big_neighbour_tokens(&prefill),
        prefill,
        runs,
        flags,
        voids,
    })
}

/// The two runs, share 0 then `target`, with what voids them; `last_patch`
/// the share of the last `PATCH` sent, for the caller to put the key back.
#[allow(clippy::too_many_arguments)]
fn play_runs(
    ep: &HttpEndpoint,
    opts: &Options,
    template: &dyn PromptTemplate,
    session: u64,
    target: u8,
    prefill: &Prefill,
    png: &[u8],
    family: Option<&str>,
    last_patch: &mut Option<u8>,
) -> Result<(Vec<RunRecord>, Vec<String>), String> {
    let mut runs = Vec::new();
    let mut voids = Vec::new();
    for (index, share) in [0u8, target].into_iter().enumerate() {
        eprintln!("overtake: share {share}: switching (a reload)");
        *last_patch = Some(share);
        patch_share(ep, Some(share), opts.reload_timeout)?;
        let measured = read_share(ep, family)?;
        if measured != Some(share) {
            return Err(format!("asked for overtake_share {share}, the server reports {measured:?}: the share was not taken"));
        }
        // A prompt of its own per run and per invocation: nothing of an earlier
        // one may be reused, the big neighbour's included.
        let nonce = format!("{}{:08x}", (b'a' + index as u8) as char, session as u32);
        eprintln!("overtake: share {share}: building the {}-token long prompt", opts.long_tokens);
        let text = generate_prompt(template, opts.long_tokens, &nonce, session.wrapping_add(index as u64))?;
        let image = sample_image(png, ((session % 60_000) as usize) + index)?;
        let body = long_body(&text, &png_data_uri(&image));
        let big_nonce = format!("n{nonce}");
        let big_text = generate_prompt_with_suffix(
            template,
            big_neighbour_tokens(prefill),
            &big_nonce,
            session.wrapping_add(100 + index as u64),
            &format!("Neighbour 1: {NEIGHBOUR_ASK}"),
        )?;
        eprintln!("overtake: share {share}: playing the scene");
        let mut record = RunRecord { share, measured_share: measured, ..Default::default() };
        play_scene(ep, opts, &body, &big_neighbour_body(&big_text), &mut record);
        voids.extend(voids_of(&record, opts.long_tokens));
        runs.push(record);
    }
    Ok((runs, voids))
}

// ── the table ────────────────────────────────────────────────────────────

/// A time, marked `*` when `waited`: it holds the wait after a refusal.
fn cell(ms: Option<f64>, waited: bool) -> String {
    let mark = if waited { "*" } else { "" };
    ms.map_or_else(|| "-".to_string(), |ms| format!("{ms:.0} ms{mark}"))
}

fn change(base: Option<f64>, on: Option<f64>) -> String {
    match (base, on) {
        (Some(b), Some(o)) if b > 0.0 => format!("{:+.1}%", (o / b - 1.0) * 100.0),
        _ => "-".to_string(),
    }
}

/// The table and the flags, as printed.
pub fn render(report: &Report) -> String {
    let mut out = String::new();
    let profile = report.profile.as_deref().unwrap_or("unknown");
    out.push_str(&format!(
        "overtake: {} (card profile: {profile}), a ~{}-token prompt with an image, then a short conversation with one tool call and two neighbours\n\n",
        report.endpoint, report.long_tokens
    ));
    let [base, on] = match report.runs.as_slice() {
        [base, on] => [base, on],
        _ => return out,
    };
    use SceneRequest::*;
    let rows: [(&str, Option<f64>, Option<f64>, &[SceneRequest]); 6] = [
        ("short conversation, full reply", base.short_full_ms, on.short_full_ms, &[ShortFirstTurn, ShortSecondTurn]),
        ("  its first turn (to the tool call)", base.short_first_turn_ms, on.short_first_turn_ms, &[ShortFirstTurn]),
        ("neighbour 1 (too big to overtake)", base.neighbour_ms[0], on.neighbour_ms[0], &[Neighbour1]),
        ("neighbour 2 (short)", base.neighbour_ms[1], on.neighbour_ms[1], &[Neighbour2]),
        ("long prompt, prefill (first token)", base.long_prefill_ms, on.long_prefill_ms, &[LongPrompt]),
        ("long prompt, total", base.long_total_ms, on.long_total_ms, &[LongPrompt]),
    ];
    let waited = |run: &RunRecord, requests: &[SceneRequest]| run.refused.iter().any(|r| requests.contains(&r.request));
    let (h0, h1) = (format!("share {}", base.share), format!("share {}", on.share));
    out.push_str(&format!("{:<38} {:>12} {:>12} {:>9}\n", "", h0, h1, "change"));
    for (label, a, b, requests) in rows {
        let (ca, cb) = (cell(a, waited(base, requests)), cell(b, waited(on, requests)));
        out.push_str(&format!("{label:<38} {ca:>12} {cb:>12} {:>9}\n", change(a, b)));
    }
    if !base.refused.is_empty() || !on.refused.is_empty() {
        out.push_str("* holds the wait after engine_full refusals, each resent after its Retry-After (the HTTP API never queues: the retry is the admission):\n");
        for run in [base, on].into_iter().filter(|run| !run.refused.is_empty()) {
            let each: Vec<String> = run
                .refused
                .iter()
                .map(|r| {
                    let times = if r.retries == 1 { "time" } else { "times" };
                    format!("{} refused {} {times}, {:.0} ms waited", r.request.label(), r.retries, r.retry_wait_ms)
                })
                .collect();
            out.push_str(&format!("  share {}: {}\n", run.share, each.join("; ")));
        }
    }
    out.push_str(&format!(
        "\nmeasured shares: {} then {} (read back from /v1/config)\n",
        base.measured_share.map_or("?".to_string(), |s| s.to_string()),
        on.measured_share.map_or("?".to_string(), |s| s.to_string()),
    ));
    let prefill = &report.prefill;
    out.push_str(&format!(
        "allowance: x{:.2} the long prompt's prefill at share {} and decode share {}, plus {}%\n",
        prefill_stretch(on.share, prefill.decode_share),
        on.share,
        prefill.decode_share,
        report.margin_pct,
    ));
    let solo = prefill.solo.map_or("not reported".to_string(), |solo| solo.to_string());
    out.push_str(&format!(
        "neighbour 1: {} tokens, past the prefill chunk ({}) and the solo width ({solo})\n",
        report.big_neighbour_tokens, prefill.chunk,
    ));
    if prefill.width_switches() {
        let unknown = if prefill.solo.is_none() { ", and neighbour 1 may fit a solo width the server did not report" } else { "" };
        out.push_str(&format!(
            "note: the long prompt's chunks run at the solo width ({solo}) while no lane decodes and at the prefill chunk ({}) while one does; the allowance holds no term for that switch{unknown}\n",
            prefill.chunk,
        ));
    }
    for void in &report.voids {
        out.push_str(&format!("VOID: {void}\n"));
    }
    for flag in &report.flags {
        out.push_str(&format!("FLAG: {flag}\n"));
    }
    if report.voids.is_empty() && report.flags.is_empty() {
        out.push_str("no flag\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn run(share: u8, prefill: f64, short: f64) -> RunRecord {
        RunRecord { share, measured_share: Some(share), long_prefill_ms: Some(prefill), short_full_ms: Some(short), ..Default::default() }
    }

    #[test]
    fn the_allowance_is_the_shares_stretch_plus_the_margin() {
        // share 20: overtakes take at most 20% of the prefill time: x1.25
        assert!((prefill_allowance_ms(1000.0, 20, 0, 0.0) - 1250.0).abs() < 1e-9);
        assert!((prefill_allowance_ms(1000.0, 20, 0, 10.0) - 1375.0).abs() < 1e-9);
        assert!((prefill_allowance_ms(1000.0, 50, 0, 0.0) - 2000.0).abs() < 1e-9);
    }

    #[test]
    fn the_decode_share_stretches_the_allowance_by_its_own_factor() {
        // decode share 25: each overtaking call waits out a third of itself more: x4/3
        assert!((prefill_allowance_ms(1000.0, 20, 25, 0.0) - 1250.0 * 4.0 / 3.0).abs() < 1e-9);
        assert!((prefill_allowance_ms(1000.0, 50, 50, 10.0) - 4400.0).abs() < 1e-9);
        // 1400 ms is past 1375 at decode share 0, within 1833 at 25
        assert!(flags(&run(0, 1000.0, 5000.0), &run(20, 1400.0, 1500.0), 25, 10.0, 5.0).is_empty());
    }

    #[test]
    fn a_long_prompt_within_the_allowance_and_a_faster_short_conversation_flag_nothing() {
        assert!(flags(&run(0, 1000.0, 5000.0), &run(20, 1300.0, 1500.0), 0, 10.0, 5.0).is_empty());
    }

    #[test]
    fn a_long_prompt_slowed_beyond_the_allowance_is_flagged() {
        let found = flags(&run(0, 1000.0, 5000.0), &run(20, 1400.0, 1500.0), 0, 10.0, 5.0);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].starts_with("long prompt slowed beyond the share"), "{found:?}");
        assert!(found[0].contains("1375"), "names the allowance: {found:?}");
        assert!(found[0].contains("decode share 0"), "and the decode share: {found:?}");
    }

    #[test]
    fn a_short_conversation_that_did_not_improve_is_flagged() {
        let found = flags(&run(0, 1000.0, 5000.0), &run(20, 1200.0, 4900.0), 0, 10.0, 5.0);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].starts_with("short conversation did not improve"), "{found:?}");
        // an improvement of exactly the asked percent passes
        assert!(flags(&run(0, 1000.0, 5000.0), &run(20, 1200.0, 4750.0), 0, 10.0, 5.0).is_empty());
    }

    #[test]
    fn the_prefill_is_the_familys_values_the_decode_share_25_when_unset() {
        let config = json!({ "model": {
            "decode_share": null, "prefill_chunk": 1024, "prefill_chunk_solo": "auto",
            "qwen38flashnext": { "decode_share": 40, "prefill_chunk": 2048, "prefill_chunk_solo": 4096 },
        } });
        let loaded = json!({ "id": "qwen3.8-27b", "active": true, "prefill_chunk_solo": 8192 });
        let ours = Prefill::read(&config, Some(&loaded), Some("qwen38")).unwrap();
        assert_eq!((ours.decode_share, ours.chunk, ours.solo), (DEFAULT_DECODE_SHARE, 1024, Some(8192)), "auto is the width the load resolved");
        assert!(ours.width_switches());
        let theirs = Prefill::read(&config, None, Some("qwen38flashnext")).unwrap();
        assert_eq!((theirs.decode_share, theirs.chunk, theirs.solo), (40, 2048, Some(4096)), "a numeric solo width the load did not report");
        let unknown = Prefill::read(&config, None, Some("qwen38")).unwrap();
        assert_eq!(unknown.solo, None, "auto, and no load reports it");
        assert!(unknown.width_switches(), "an unknown solo width may differ");
        assert!(Prefill::read(&json!({ "model": {} }), Some(&loaded), None).is_err(), "no chunk, no big neighbour");
        let one_width = Prefill { decode_share: 25, chunk: 1024, solo: Some(1024) };
        assert!(!one_width.width_switches());
    }

    #[test]
    fn the_big_neighbour_runs_past_the_widest_chunk() {
        let wide = Prefill { decode_share: 25, chunk: 1024, solo: Some(8192) };
        assert_eq!(big_neighbour_tokens(&wide), 8192 + BIG_NEIGHBOUR_MARGIN_TOKENS);
        let one_width = Prefill { decode_share: 25, chunk: 2048, solo: Some(2048) };
        assert_eq!(big_neighbour_tokens(&one_width), 2048 + BIG_NEIGHBOUR_MARGIN_TOKENS);
        let unknown = Prefill { decode_share: 25, chunk: 1024, solo: None };
        assert_eq!(big_neighbour_tokens(&unknown), 1024 + BIG_NEIGHBOUR_MARGIN_TOKENS);
    }

    #[test]
    fn the_share_goes_back_as_the_file_held_it() {
        let origins = |source: &str| {
            json!({ "data": [
                { "key": "model.overtake_share", "scope": "qwen38", "source": "file" },
                { "key": "model.overtake_share", "scope": null, "source": source },
            ] })
        };
        let config = json!({ "model": { "overtake_share": 20 } });
        let set = FileShare::read(Some(&origins("file")), &config, 20);
        assert_eq!(set, FileShare::Set(20));
        assert_eq!(set.restore_after(20), None, "the file holds it already");
        assert_eq!(set.restore_after(30), Some(Some(20)));
        let unset = FileShare::read(Some(&origins("profile")), &config, 20);
        assert_eq!(unset, FileShare::Unset);
        assert_eq!(unset.restore_after(20), Some(None), "the key the runs wrote is removed");
        assert_eq!(FileShare::read(None, &config, 20).restore_after(30), Some(Some(20)));
    }

    #[test]
    fn a_missing_time_flags_nothing_it_is_a_voids_matter() {
        let mut on = run(20, 1200.0, 100.0);
        on.long_prefill_ms = None;
        on.short_full_ms = None;
        assert!(flags(&run(0, 1000.0, 5000.0), &on, 0, 10.0, 5.0).is_empty());
    }

    #[test]
    fn the_share_is_the_familys_value_over_the_groups() {
        let config = json!({ "model": { "overtake_share": 10, "qwen38flashnext": { "overtake_share": 30 } } });
        assert_eq!(share_in(&config, Some("qwen38flashnext")), Some(30));
        assert_eq!(share_in(&config, Some("qwen38")), Some(10));
        assert_eq!(share_in(&config, None), Some(10));
        assert_eq!(share_in(&json!({ "model": {} }), None), None);
        assert_eq!(share_in(&json!({ "model": { "overtake_share": null } }), None), None);
    }

    #[test]
    fn a_stream_with_a_tool_call_in_fragments_is_read_whole() {
        let stream = "\
data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_7\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"pa\"}}]}}]}\n\n\
data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"th\\\":\\\"a\\\"}\"}}]}}]}\n\n\
data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n\
data: {\"choices\":[],\"usage\":{\"prompt_tokens\":9,\"prompt_tokens_details\":{\"cached_tokens\":3}}}\n\n\
data: [DONE]\n\n";
        let reply = read_reply(Cursor::new(stream), Instant::now()).unwrap();
        assert_eq!(reply.tool_calls, vec![ToolCall { id: "call_7".into(), name: "read_file".into(), arguments: "{\"path\":\"a\"}".into() }]);
        assert!(reply.first_ms.is_some(), "a tool call is a first token");
        assert_eq!(reply.cached_tokens, Some(3));
        assert!(reply.text.is_empty());
    }

    #[test]
    fn a_text_stream_has_its_first_token_and_text() {
        let stream = "data: {\"choices\":[{\"delta\":{\"content\":\"\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\" there\"}}]}\n\ndata: [DONE]\n\n";
        let reply = read_reply(Cursor::new(stream), Instant::now()).unwrap();
        assert_eq!(reply.text, "Hi there");
        assert!(reply.first_ms.unwrap() <= reply.total_ms);
        assert!(reply.tool_calls.is_empty());
    }

    #[test]
    fn the_second_turn_carries_the_call_and_the_files_content() {
        let call = ToolCall { id: "call_1".into(), name: "read_file".into(), arguments: "{\"path\":\"src/main.rs\"}".into() };
        let body = short_second_turn(&call);
        assert_eq!(body["messages"][1]["tool_calls"][0]["id"], "call_1");
        assert_eq!(body["messages"][2]["role"], "tool");
        assert_eq!(body["messages"][2]["tool_call_id"], "call_1");
        assert_eq!(body["messages"][2]["content"], FILE_CONTENT);
    }

    #[test]
    fn the_table_names_each_run_the_shares_measured_and_the_flags() {
        let report = Report {
            schema: "ignis-overtake/1",
            endpoint: "http://127.0.0.1:8000".into(),
            profile: Some("rtx-16gb".into()),
            long_tokens: 120_000,
            margin_pct: 10.0,
            improve_pct: 5.0,
            prefill: Prefill { decode_share: 25, chunk: 1024, solo: None },
            big_neighbour_tokens: 1536,
            runs: vec![run(0, 1000.0, 5000.0), run(20, 1400.0, 5000.0)],
            flags: vec!["long prompt slowed beyond the share: x".into()],
            voids: vec![],
        };
        let text = render(&report);
        assert!(text.contains("card profile: rtx-16gb"), "{text}");
        assert!(text.contains("share 0") && text.contains("share 20"), "{text}");
        assert!(text.contains("short conversation, full reply"), "{text}");
        assert!(text.contains("+40.0%"), "{text}");
        assert!(text.contains("measured shares: 0 then 20"), "{text}");
        assert!(text.contains("FLAG: long prompt slowed"), "{text}");
        assert!(text.contains("allowance: x1.67") && text.contains("decode share 25"), "{text}");
        assert!(text.contains("neighbour 1 (too big to overtake)") && text.contains("1536 tokens"), "{text}");
        assert!(text.contains("the allowance holds no term for that switch"), "a solo width other than the chunk is noted: {text}");
        assert!(text.contains("solo width (not reported)") && text.contains("neighbour 1 may fit a solo width"), "{text}");
        assert_eq!(report.exit_code(), 2);
    }

    #[test]
    fn the_scene_resends_an_engine_full_by_default_within_its_own_wait_budget() {
        let options = Options::new("http://h:1");
        assert_eq!(options.retry, RetryPolicy { total_wait: DEFAULT_RETRY_TOTAL_WAIT, ..RetryPolicy::default() });
        assert!(options.retry.max_retries > 0);
    }

    #[test]
    fn a_run_names_only_the_requests_that_were_refused() {
        let quiet = serde_json::to_value(run(0, 1000.0, 5000.0)).unwrap();
        assert!(quiet.get("refused").is_none(), "no refusal, no field: {quiet}");
        let mut refused = run(0, 1000.0, 5000.0);
        refused.refused.push(Refused { request: SceneRequest::Neighbour1, retries: 3, retry_wait_ms: 3010.0 });
        let json = serde_json::to_value(&refused).unwrap();
        assert_eq!(json["refused"], json!([{ "request": "neighbour_1", "retries": 3, "retry_wait_ms": 3010.0 }]));
    }

    #[test]
    fn a_void_outranks_a_flag_in_the_exit_code() {
        let mut report = Report {
            schema: "ignis-overtake/1",
            endpoint: String::new(),
            profile: None,
            long_tokens: 1,
            margin_pct: 0.0,
            improve_pct: 0.0,
            prefill: Prefill::default(),
            big_neighbour_tokens: 0,
            runs: vec![],
            flags: vec!["f".into()],
            voids: vec![],
        };
        assert_eq!(report.exit_code(), 2);
        report.voids.push("v".into());
        assert_eq!(report.exit_code(), 1);
        report.voids.clear();
        report.flags.clear();
        assert_eq!(report.exit_code(), 0);
    }
}
