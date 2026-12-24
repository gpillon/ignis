//! `ignis-server`'s configuration: every field declared once (ADR 0046,
//! spec config-v2/01), resolved from the command line, the environment, a
//! config file and a profile (spec config-v2/02) in one precedence order,
//! per model family.
//!
//! The module is in layers, each in its own file:
//!
//! - `field.rs` / `kind.rs` — what a field is (its [`field::FieldMeta`]) and
//!   how a value of each kind is read and written;
//! - `schema.rs` — every field, declared once per group by a `macro_rules!`
//!   block, giving the grouped [`schema::Settings`];
//! - `source.rs` — the sources, gathered into layers, and the resolver that
//!   walks them in precedence order.
//!
//! This file turns resolved settings into the [`Config`] the rest of the
//! server reads — the composite values (`VramMode`, `Speculation`,
//! `Vision`, …) and the rules that tie one field to another (a vision
//! envelope needs vision on) — and fits a config to the model family an
//! artifact names.
//!
//! [`resolve`] is the seam: pure (no `std::env`, no filesystem, no process
//! exit), so precedence and validation are covered by fast unit tests
//! instead of only end-to-end runs.
//!
//! The card is an input like the environment (ADR 0063): with no profile
//! named, `auto` takes the built-in profile of the class of the card the
//! start read ([`profile::auto`]), and [`resolve_on`] is where a caller says
//! which card that is. A [`Config`] also says what a 27B load may do with it
//! when its VRAM plan refuses its values ([`crate::adaptation`]): which of
//! them may adapt, those the profile or the hardcoded default gave and none
//! the operator named ([`Config::adaptable`]), and the ladder's step and
//! spare reservation, two fields of their own ([`Config::adapt_ladder`]),
//! since a threshold that decides whether or how a load starts is a field.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use ignis_core::image::ImageSize;

use crate::instruction::InstructionPolicy;
use crate::thinking::ReasoningEffort;

pub mod arch;
pub mod cli;
pub mod field;
pub mod file;
pub mod kind;
pub mod profile;
pub mod schema;
pub mod source;
pub mod speed_options;

#[cfg(test)]
mod tests;

use source::{FileSource, Fit, Resolution, Sources};

/// The default loaded-model id (the v1 specialization: Qwen 3.8-27B —
/// `GLOSSARY.md`).
pub const DEFAULT_MODEL: &str = "qwen3.8-27b";

/// The default bind address: localhost, port 8000 (OpenAI convention).
pub const DEFAULT_BIND: &str = "127.0.0.1:8000";

/// Where `--server-metrics` serves Prometheus when `--server-metrics-bind`
/// names nowhere else (GitHub #89, ADR 0017): localhost, on the port
/// OpenTelemetry's Prometheus exporter uses — its own listener, never the
/// API's.
pub const DEFAULT_METRICS_BIND: &str = "127.0.0.1:9464";

/// Whether Prometheus metrics are served without anyone saying so (ADR 0017,
/// the owner's call): on. #90 showed they cost the
/// inference path nothing; the listener stays on loopback, keyless and never
/// exposed, and a start that finds its default address taken goes on without
/// it.
pub const DEFAULT_METRICS: bool = true;

/// The server-wide thinking budget a request that sets none runs under, in
/// reasoning tokens (spec server/08): 32,768, the owner's call of 2026-10-09.
/// It sits inside the 38,912 default cap less the 2,048-token answer reserve
/// (36,864), so a turn at the default cap is forced closed at 32,768 and
/// answers instead of reasoning past its cap; a smaller `max_tokens` clamps
/// it to that cap less the reserve. The 6,144 it replaced cost ~8-9 points
/// on GPQA Diamond (82.8% against ~91% unbudgeted on the first 22 questions).
/// `--model-thinking-budget off` turns it off.
pub const DEFAULT_THINKING_BUDGET: u32 = 32_768;

/// `--model-decision-temperature`'s default, in thousandths (GitHub #1004):
/// 1, the model's own logits, so a decision reports what it reported before
/// the field existed. #997's study proposes a value for each model; the
/// default stays 1 whatever it reads.
pub const DEFAULT_DECISION_TEMPERATURE_MILLI: u32 = 1_000;

/// `--model-default-max-tokens`' default (ADR 0045, GitHub #309): what a
/// request that names no `max_tokens` may generate, its reasoning included,
/// on both models -- Qwen's recommended output length for complex tasks. `0`
/// is no default: such a request may generate to the end of the context.
pub const DEFAULT_MAX_TOKENS: u32 = 38_912;

/// The default deadline of a request answered whole, in seconds
/// (`--server-request-timeout`, GitHub #95). 2400 since ADR 0058: at 120 an
/// agent's long reasoning step was cut at two minutes, while an inference
/// engine is expected to let a request run to its own end; forty minutes
/// still ends one a wedged engine holds. 0 is no deadline.
pub const DEFAULT_REQUEST_TIMEOUT_SECS: u32 = 2400;

/// The default deadline of a request that streams, in seconds
/// (`--server-stream-timeout`, ADR 0058): the non-streaming one's, since a
/// stream is the same generation read sooner. 0 is no deadline.
pub const DEFAULT_STREAM_TIMEOUT_SECS: u32 = 2400;

/// Whether the Playground is served without anyone saying so (GitHub #163,
/// ADR 0026). On: a route, and no cost to a server nobody opens in a browser.
pub const DEFAULT_UI: bool = true;

/// Whether a missing model may be fetched (GitHub #234, ADR 0033). On: a
/// server that cannot find its weights is useless, and the one machine that
/// must never spend the bandwidth says so with `--download-enabled false`.
pub const DEFAULT_MODEL_DOWNLOAD: bool = true;

/// Where a fetched model lands (`--download-path`): the same `./models`
/// every other instruction in this repo names, so a `hf download --local-dir
/// models` done by hand and a download the server did are the same file.
pub const DEFAULT_MODEL_DOWNLOAD_PATH: &str = "./models";

/// Where a fetched model's files come from unless `--download-endpoint`
/// names a mirror (spec model-download/02): Hugging Face, whose
/// `{repo}/resolve/{revision}/{file}` route every mirror also answers.
pub const DEFAULT_DOWNLOAD_ENDPOINT: &str = "https://huggingface.co";

/// What a download must leave free on the models folder's volume beyond the
/// bytes it still misses (`--download-free-margin`, GitHub #378): 1 GiB, so
/// a download never fills the disk the server, its logs and its caches
/// write to.
pub const DEFAULT_DOWNLOAD_FREE_MARGIN: u64 = 1 << 30;

/// How long a model switch waits for the requests already running on the
/// old model before it cuts them, in seconds (`--switch-drain-timeout`,
/// spec model-switch/01): the grace window that gives a switch a finite
/// upper bound whatever the load.
pub const DEFAULT_SWITCH_DRAIN_TIMEOUT_SECS: u32 = 30;

/// The upper bound `--switch-drain-timeout` accepts: a ceiling against a
/// fat-fingered value, as [`MAX_REQUEST_TIMEOUT_SECS`] is for its flag.
pub const MAX_SWITCH_DRAIN_TIMEOUT_SECS: u32 = 3600;

/// How long the loaded model may go unused before it is unloaded, in seconds
/// (`--model-idle-unload`, spec model-switch/02, ADR 0049): five minutes
/// gives the card back to whoever else needs it without paying a cold load
/// between the turns of one conversation. 0 never unloads.
pub const DEFAULT_MODEL_IDLE_UNLOAD_SECS: u32 = 300;

/// `speech.model`'s default (spec speech/02, Q49): the 1.7B Q4_K_M catalog
/// entry, the recommended artifact of its size.
pub const DEFAULT_SPEECH_MODEL: &str = "auto";

/// The catalog id `speech.model: auto` resolves to (spec speech/02, Q49).
pub const AUTO_SPEECH_MODEL_ID: &str = "qwen3-asr-1.7b";

/// `diarizer.model`'s default (spec speech/08, Q118): the catalog's diarizer
/// entry.
pub const DEFAULT_DIARIZER_MODEL: &str = "auto";

/// `speech.compat_names`' default (Q24): the names OpenAI clients send for
/// a transcription, which the speech model answers to.
pub const DEFAULT_SPEECH_COMPAT_NAMES: [&str; 5] =
    ["whisper-1", "gpt-4o-transcribe", "gpt-4o-mini-transcribe", "gpt-transcribe", "gpt-live-transcribe"];

/// The upper bound `--model-idle-unload` accepts: a week, a ceiling against a
/// fat-fingered value as [`MAX_SWITCH_DRAIN_TIMEOUT_SECS`] is for its flag —
/// whoever wants the model never unloaded says 0.
pub const MAX_MODEL_IDLE_UNLOAD_SECS: u32 = 7 * 24 * 3600;

/// How long a Responses WebSocket may sit idle before the server closes it,
/// in seconds (`--server-socket-idle-close`, GitHub #329): five minutes is
/// longer than a person pauses between the turns of one session, and lets a
/// tab left open release a Knative pod, whose drain waits on every open
/// socket, within minutes. A client's next request reconnects. 0 never
/// closes.
pub const DEFAULT_SOCKET_IDLE_CLOSE_SECS: u32 = 300;

/// The upper bound `--server-socket-idle-close` accepts: a week, a ceiling
/// against a fat-fingered value as [`MAX_MODEL_IDLE_UNLOAD_SECS`] is for its
/// flag — whoever wants a socket never closed says 0.
pub const MAX_SOCKET_IDLE_CLOSE_SECS: u32 = 7 * 24 * 3600;

/// Whether a request naming another model may switch the server to it
/// without anyone saying so (`--switch-allow-implicit`, spec model-switch/01
/// §Implicit switch). On: the owner's clients name the model they want and
/// expect it served, and only a model `--switch-known-models` lists can be
/// loaded this way, so the default moves the server to nothing the operator
/// did not name.
pub const DEFAULT_ALLOW_MODEL_SWITCH: bool = true;

/// The upper bound `--server-request-timeout` and `--server-stream-timeout`
/// accept: an hour, a ceiling against a fat-fingered value above the
/// forty-minute default; whoever wants no deadline says 0 (ADR 0058).
pub const MAX_REQUEST_TIMEOUT_SECS: u32 = 3600;

/// The upper bound `--vision-embedding-pool-mib` accepts (GitHub #243): a
/// ceiling against a fat-fingered value, not the real limit. The real limit
/// is the VRAM plan — a pool the budget cannot hold fails the load by name
/// (ADR 0030) — and 64 GiB is past the largest card this engine runs on, so
/// this only catches a unit mistake.
pub const MAX_VISION_EMBEDDING_POOL_MIB: u64 = 64 * 1024;

/// The longest side `image.sizes` takes, in pixels: 1,024 latent cells, so a
/// size is at most 2^20 cells, the most the image leaf's arena is sized for,
/// and its RoPE block within the table's reach (2,048 cells a side). Far past
/// any size the checkpoint was trained at (2752 at most); against a typo.
pub const MAX_IMAGE_SIDE: u32 = 16_384;

/// The sizes an image request may ask for unless the operator names others
/// (`--image-sizes`, spec image-model/05 §Sizes): the checkpoint card's
/// presets, then 1024x1024, diffusers' own default output, which OpenAI
/// clients often send.
pub const DEFAULT_IMAGE_SIZES: [ImageSize; 8] = [
    ImageSize::new(2048, 2048),
    ImageSize::new(2400, 1792),
    ImageSize::new(1792, 2400),
    ImageSize::new(2528, 1696),
    ImageSize::new(1696, 2528),
    ImageSize::new(2752, 1536),
    ImageSize::new(1536, 2752),
    ImageSize::new(1024, 1024),
];

// The prefill-chunk and per-sequence-context defaults live in
// `ignis_runtime` (re-exported below), the same numbers `CudaLeafConfig`
// falls back to — one source of truth for what `ignis-server` runs with
// when the operator passes no flags, rather than two constants that have
// to be kept in sync by hand across the crate boundary.
pub use ignis_runtime::{DEFAULT_MAX_CONTEXT, DEFAULT_PREFILL_CHUNK, PREFILL_CHUNK_ALIGNMENT};

pub use ignis_core::{
    ExceptionWeights, KvFormat, KvPoolSize, PrefillAttention, PrefillAttentionPairs, PrefillDenseActivations, PrefillDenseFormat,
    PrefillDenseSwitch, PrefillHcActivations, PrefillLinear, VramMode,
};
use ignis_core::compute::ModelFamily;

/// `--vram-headroom-bytes`' default: what a derived VRAM budget leaves to the
/// desktop and every other process on the card (GitHub #210). 1.5 GiB since
/// 2026-10-09: at 1 GiB a browser drawing a page made WDDM page the model out
/// (the 27B 19 -> 70 ms a decode round, Flash-Next 4.6 tok/s), at 1.5 GiB
/// neither moved (finding 2026-10-09-vram-headroom-wddm-paging).
pub const DEFAULT_VRAM_HEADROOM_BYTES: u64 = 1536 * 1024 * 1024;

/// `--vram-expert-rebalance`'s default: Flash-Next's class pools follow the
/// decode traffic. On the converter's routing traces (the rtx5090 profile's
/// cache and pinned set, `crates/core/tests/expert_residency_rebalance.rs`)
/// it moved fewer demand bytes than the fixed split on every mix replayed, at
/// one lane and at three: 2-4% on the study's domains, half on a stream
/// leaning on the K = 2 experts. Served on the RTX 5090 (2026-11-11, one
/// binary, MTP with 2 drafts, before the floor existed): a 7,229-token greedy
/// JSON prompt decoded at 137.8 tok/s against 83.9 with the split made at
/// load (the decode stall 2.52 against 6.94 ms a token, the hit rate 94.4%
/// against 83.9%; 107.3 against 67.8 without MTP), a conversation at 114.3
/// against 110.3, prose at 112.9 against 113.9; the greedy text the same.
pub const DEFAULT_EXPERT_REBALANCE: bool = true;
/// `--vram-expert-rebalance-rounds`' default: at 8 rounds the same replays
/// moved more demand bytes on one lane than the fixed split; 16 and 32 fewer.
pub const DEFAULT_EXPERT_REBALANCE_ROUNDS: u32 = 16;
/// `--vram-expert-extent-bytes`' default: 32 MiB saved less on the K = 2
/// stream, 128 MiB less on the study's own domains.
pub const DEFAULT_EXPERT_EXTENT_BYTES: u64 = 64 << 20;
/// The smallest extent accepted: the leaf's tables count an extent's entries
/// within the plan's bound of them only down to it (at 16 MiB they pass it
/// by 12 KB when every class may hold all its projections,
/// `the_leaf_s_tables_line_stays_within_the_cpu_plan_s_upper_bound`).
pub const MIN_EXPERT_EXTENT_BYTES: u64 = 32 << 20;
/// The largest extent accepted. The leaf's relocation lists grow with the
/// extent (one entry per slot of the smallest class it can be cut into), and
/// its tables stay within the plan's bound of them only up to about 768 MiB
/// when every class may hold all its projections; at 256 MiB they keep 37 KB
/// of it (`the_leaf_s_tables_line_stays_within_the_cpu_plan_s_upper_bound`
/// sweeps the whole range). The study found nothing past 64 MiB.
pub const MAX_EXPERT_EXTENT_BYTES: u64 = 256 << 20;
/// `--vram-expert-rebalance-ratio`'s default, in thousandths: 3 saved what
/// 1.5 did with two thirds of the moves at three lanes.
pub const DEFAULT_EXPERT_REBALANCE_RATIO_PERMILLE: u32 = 3_000;
/// `--vram-expert-rebalance-min-gain`'s default, in thousandths of the
/// extent's bytes: 0.1, at 64 MiB extents 6.7 MB of missed experts a check.
/// On the same replays at one lane it moved 42% fewer extents than no floor
/// on the study's domains (4,736 against 8,145 in 132K rounds) and 58-64%
/// fewer on de + ja and on the K = 2 stream; of the floors 0, 0.05, 0.1 and
/// 0.2 it moved the fewest demand bytes on the study's domains (0.8% fewer
/// than none) and on de + ja, and within 0.4% of the fewest on the K = 2
/// stream, whose lost hits it still recovers at 98%. At three lanes a check sees enough misses that it
/// moves within 3% of the same extents. At 0.2 the K = 2 stream gave back 3%.
pub const DEFAULT_EXPERT_REBALANCE_MIN_GAIN_PERMILLE: u32 = 100;

/// `--vram-expert-lend`'s default: Flash-Next lends its staging ring to the
/// expert cache between prefills. On the converter's routing traces (the
/// served cache and pinned set, turns of a 512-token prompt and N decoded
/// tokens, `crates/core/tests/expert_residency_lend.rs`) it moved 8-22% fewer
/// demand bytes per decoded token than keeping the ring, at one lane and at
/// three, hand-backs counted. Served on the RTX 5090 (2026-11-11, one binary,
/// one lane, MTP with 2 drafts): a conversation, a 7,229-token greedy JSON
/// answer and prose decoded at 129.0 / 156.4 / 121.7 tok/s against 115.2 /
/// 137.7 / 114.0 keeping the ring, the time to first token unchanged and the
/// greedy text the same. Several lanes, whose prefills each hand back, are
/// not yet measured served.
pub const DEFAULT_EXPERT_LEND: bool = true;
/// `--vram-expert-lend-after-rounds`' default: lending at the first round
/// after a prefill (0) kept what a larger cache saves on every turn length;
/// waiting 32 rounds lost it on three lanes whose prefills interleave.
pub const DEFAULT_EXPERT_LEND_AFTER_ROUNDS: u32 = ignis_core::residency::DEFAULT_LEND_AFTER_ROUNDS;

/// The lending a config that names none of `vram.expert_lend*` asks for:
/// what `EngineShape::default` carries too, its extents
/// `vram.expert_extent_bytes`.
pub fn default_expert_lend() -> Option<ignis_core::residency::ExpertLend> {
    DEFAULT_EXPERT_LEND.then_some(ignis_core::residency::ExpertLend {
        after_rounds: DEFAULT_EXPERT_LEND_AFTER_ROUNDS,
        extent_bytes: DEFAULT_EXPERT_EXTENT_BYTES,
    })
}

/// The rebalancing a config that names none of `vram.expert_rebalance*` asks
/// for: what `EngineShape::default` carries too.
pub fn default_expert_rebalance() -> Option<ignis_core::residency::ExpertRebalance> {
    DEFAULT_EXPERT_REBALANCE.then_some(ignis_core::residency::ExpertRebalance {
        period_rounds: DEFAULT_EXPERT_REBALANCE_ROUNDS,
        extent_bytes: DEFAULT_EXPERT_EXTENT_BYTES,
        ratio_permille: DEFAULT_EXPERT_REBALANCE_RATIO_PERMILLE,
        min_gain_permille: DEFAULT_EXPERT_REBALANCE_MIN_GAIN_PERMILLE,
    })
}
pub use ignis_core::{ProposalHead, ProposalHeadSetting, Speculation, SpeculativeBackend};
use ignis_core::{DraftRule, DrafterSampling};
use ignis_core::speculation::{FLASH_NEXT_DEFAULT_DRAFT_TOKENS, QWEN38_MTP_DEFAULT_DRAFT_TOKENS};

pub use ignis_core::{MAX_YARN_FACTOR, RopeScaling};
pub use ignis_core::{DEFAULT_VISION_MAX_TOKENS, VISION_MAX_TOKENS_LIMIT, Vision, VisionResidency};

pub use crate::expose::Expose;

/// `--media-cache-mib`'s default (the reference's 1 GiB).
pub const DEFAULT_MEDIA_CACHE_MIB: u32 = 1024;

/// The largest `--media-cache-mib` accepted: a ceiling against a
/// fat-fingered value (64 GiB of host memory for prepared patches).
pub const MEDIA_CACHE_MIB_LIMIT: u32 = 64 * 1024;

/// `--reuse-kv-host-pool-bytes`' default (P4-07, GitHub #125): comfortably
/// holds several full-context snapshots (about half a gigabyte each,
/// `docs/findings/2026-09-12-sequence-snapshot-transfer-cost.md`) without an
/// operator having to reason about the format's per-snapshot cost just to
/// start the server.
///
/// Since GitHub #213 (ADR 0030) it is page-locked whole at start rather than
/// blob by blob while serving, so it is RAM the process holds even idle.
pub const DEFAULT_HOST_POOL_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// `--model-host-margin-bytes`'s default: what Flash-Next's host plan
/// leaves of the physical memory available at load (4 GiB since
/// 2026-10-12, the owner's call; spec flash-next/03 set 6).
pub const DEFAULT_HOST_MARGIN_BYTES: u64 = ignis_core::residency::DEFAULT_HOST_MARGIN_BYTES;

/// `--model-grammar-cache-bytes`' default (GitHub #588): 256 MiB of compiled
/// grammars, room for hundreds of SDK-sized schemas with their masks.
pub const DEFAULT_GRAMMAR_CACHE_BYTES: u64 = ignis_grammar::DEFAULT_CACHE_BYTES as u64;

/// The grammar's own limits' defaults (spec #287, CODING_STANDARDS: limits
/// are config fields): `--model-grammar-max-pattern-states`, `-max-depth`,
/// `-max-ref-chain` and `-max-whitespace`, the values the grammar was
/// measured with (docs/findings/2026-11-12-structured-output-grammar-measured-on-the-27b.md).
pub const DEFAULT_GRAMMAR_MAX_PATTERN_STATES: u32 = ignis_grammar::DEFAULT_MAX_PATTERN_STATES as u32;
pub const DEFAULT_GRAMMAR_MAX_DEPTH: u32 = ignis_grammar::DEFAULT_MAX_DEPTH as u32;
pub const DEFAULT_GRAMMAR_MAX_REF_CHAIN: u32 = ignis_grammar::DEFAULT_MAX_REF_CHAIN as u32;
pub const DEFAULT_GRAMMAR_MAX_WHITESPACE: u32 = ignis_grammar::DEFAULT_MAX_WS_RUN as u32;

/// `--model-adapt-context-step`'s default (ADR 0063): a 27B context the
/// load adapts goes down 65,536 tokens at a time, and never below 65,536 --
/// spec 27b-16gb/04's 262,144 -> 196,608 -> 131,072 -> 65,536 on the 16 GB
/// card, generalized to any profile's value.
pub const DEFAULT_ADAPT_CONTEXT_STEP: u32 = 65_536;

/// `--vram-adapt-spare-tokens`' default (ADR 0063): at more than one
/// decode lane, a context the 27B's load adapts is kept when its KV pool
/// holds it and one more 65,536-token reservation, room for a second
/// request beside a full one.
pub const DEFAULT_ADAPT_SPARE_TOKENS: u32 = 65_536;

/// `--vram-context-priority`'s default (#861, ADR 0063): 100, the experts
/// pay the whole shortfall and the context is never lowered, so that a start
/// without a profile plans an expert model as before #843. The profiles set
/// the others (`rtx5090` and `rtxpro6000` give Qwen4-35B-A3B 0, `dgx-spark`
/// both expert models).
pub const DEFAULT_CONTEXT_PRIORITY: u32 = 100;

/// `vram.prefill_graph_slots`' default (GitHub #878, #951): the shapes of a
/// prompt chunk a Flash-Next program's load keeps a graph's exec of, every
/// one the leaf keeps.
pub const DEFAULT_PREFILL_GRAPH_SLOTS: u32 = ignis_core::vram::PREFILL_GRAPH_SLOTS_MAX;

/// `vram.prefill_graph_exec_bytes`' default (GitHub #878): an exec's planned
/// bytes on the line
/// (`ignis_core::vram::DEFAULT_PREFILL_GRAPH_EXEC_BYTES`).
pub const DEFAULT_PREFILL_GRAPH_EXEC_BYTES: u64 = ignis_core::vram::DEFAULT_PREFILL_GRAPH_EXEC_BYTES;

/// `vram.prefill_graph_node_bytes`' default (GitHub #1024): what a node of
/// an exec is planned to take of the line
/// (`ignis_core::vram::DEFAULT_PREFILL_GRAPH_NODE_BYTES`).
pub const DEFAULT_PREFILL_GRAPH_NODE_BYTES: u64 = ignis_core::vram::DEFAULT_PREFILL_GRAPH_NODE_BYTES;

/// `vram.prefill_graph_margin_bytes`' default (GitHub #1024): what the
/// execs kept at once are planned to take of the line past their nodes
/// (`ignis_core::vram::DEFAULT_PREFILL_GRAPH_MARGIN_BYTES`).
pub const DEFAULT_PREFILL_GRAPH_MARGIN_BYTES: u64 = ignis_core::vram::DEFAULT_PREFILL_GRAPH_MARGIN_BYTES;

/// `--model-prefill-chunk-solo-wait`'s default (GitHub #935), a field no
/// load reads since GitHub #954's review of #946: it was the width ratio of a
/// prefill chunk a Qwen4-35B-A3B read under the `auto` solo width took before
/// it had timed a span wider than the chunk, which let a compute-bound card's
/// span run past `prefill_solo_wait_ms`; the spans' times alone set the width
/// now. Kept so a configuration that names it still starts.
pub const RETIRED_SOLO_FALLBACK_PERCENT: u32 = 200;

/// `--model-prefill-solo-wait-ms`'s default (GitHub #946, decision D of spec
/// #954): the longest a request that arrives while Qwen4-35B-A3B reads a
/// prompt under the `auto` solo width waits for the span in progress, 2 s
/// (the owner's amendment of decision D, 2026-12-11). At 1 s the NVFP4 file
/// at the 16 GB plan, whose 16,384-token span takes about 1.15 s, would fall
/// to 4,096-token spans (a 65,536-token read about 15 s instead of 5.2 s); at
/// 2 s both files keep the 16,384-token spans on the RTX 5090, so a request
/// waits about 0.94 s and 1.15 s, as before (#946's table; 869-896 ms a span
/// in #947's baseline), and a slower card, a 36-SM 16 GB one, takes wider
/// spans than at 1 s.
pub const DEFAULT_SOLO_WAIT_MS: u32 = 2000;

/// `--reuse-prompt`'s default (GitHub #186, ADR 0029): on. Cross-request
/// reuse is the owner's workload — an agent's tool loop re-sends its whole
/// history every iteration — so it is what the engine does unless asked not
/// to.
pub const DEFAULT_PROMPT_REUSE: bool = true;

/// `--reuse-retained-device`'s and `--reuse-retained-host`'s defaults with
/// prompt reuse on (GitHub #281): no slot in VRAM, two per decode lane in the
/// pinned host block. With prompt reuse off both default to 0.
pub use ignis_runtime::{DEFAULT_RETAINED_DEVICE_SLOTS, DEFAULT_RETAINED_HOST_SLOTS};

/// `--reuse-retained-interactive-ttl`'s default, in seconds (GitHub #190):
/// the scheduler's own starting value, restated as a flag default rather
/// than chosen twice.
pub const DEFAULT_RETAINED_INTERACTIVE_TTL_SECS: u32 =
    ignis_core::host::DEFAULT_RETAINED_INTERACTIVE_TTL.as_secs() as u32;

/// The fully-resolved config `main` needs to start the server: the
/// declared fields of [`schema::Settings`], with the ones that only mean
/// something together already combined (`vram`, `speculation`, `vision`,
/// `media`, `metrics`, `instruction_policy`, `ngram_cache`) and checked
/// against each other.
///
/// Built only by resolution ([`resolve`], [`Config::for_family`],
/// [`fit_to_family`]), never field by field, so its combined values always
/// agree with the [`Config::basis`] they were derived from. A copy made with
/// struct-update syntax (`Config { kv_format, ..base }`, as tests do to vary
/// one knob) keeps its base's basis: it is a fine input to anything that
/// reads its fields, and re-resolving it starts again from the base's
/// sources.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    /// The id the model is served under: the operator's (`--model-id`), the
    /// loaded model's own once a family is known, or [`DEFAULT_MODEL`]
    /// before.
    pub model: String,
    /// Whether the operator named [`Config::model`] (`--model-id`).
    /// Unnamed, a load is served under its own model's id
    /// ([`served_model_for`]), not the 27B's default.
    pub model_named: bool,
    pub bind: String,
    pub artifact: Option<PathBuf>,
    /// May the server fetch [`Config::model`] when no artifact is on disk
    /// (`--download-enabled`, GitHub #234)? On by default. Off never refuses
    /// a start: it falls back to the placeholder template, exactly as an
    /// unfetchable model always did. Only consulted when `artifact` is
    /// `None` — a named path is the operator's word.
    pub model_download: bool,
    /// Where a fetched model lands, and where one fetched earlier is looked
    /// for (`--download-path`, GitHub #234). Flat, one file per model: the
    /// artifact and its sidecar keep the names the repo publishes them under.
    pub model_download_path: PathBuf,
    /// Where a fetched model's files come from (`--download-endpoint`, spec
    /// model-download/02): Hugging Face, or a mirror answering its route.
    pub download_endpoint: String,
    /// The token sent to [`Config::download_endpoint`] (`--download-token`).
    /// `None`: `HF_TOKEN` for Hugging Face itself, nothing for a mirror
    /// ([`crate::download::bearer_token`]). Its `Debug` never shows it.
    pub download_token: Option<ApiKey>,
    /// The operator catalog (`--download-catalog`, ADR 0047): the path
    /// resolved, a relative one against the directory of the config file
    /// that named it. Loaded at start and by every `model` subcommand, not
    /// here: resolution reads no file but the config.
    pub download_catalog: Option<PathBuf>,
    /// Flash-Next's n-gram hot-row cache between loads (`--ngram-persist` /
    /// `--ngram-persist-path`): on, beside the model, unless the operator
    /// says otherwise.
    pub ngram_cache: ignis_core::ngram_cache::PersistenceOptions,
    /// Flash-Next's n-gram hot-row budget (`--ngram-hot-bytes`, GitHub
    /// #306): a size, or `auto` for what the host plan leaves. `None`: the
    /// 1 GiB default. The 27B has no n-gram table and refuses it.
    pub ngram_hot_bytes: Option<ignis_core::ngram_table::HotBudget>,
    /// How long an n-gram gather waits while the artifact's disk answers
    /// none of its reads, in seconds (`--ngram-read-timeout`, GitHub #820):
    /// past it the step fails naming the disk.
    pub ngram_read_timeout_secs: u32,
    /// KV-disk, Tier 2 (spec vram-budget/03): its budget in bytes
    /// (`--kv-disk-bytes`), a ceiling cut at start to the volume's free space
    /// above its 10 GiB margin. `None`: the model family's (4 GiB on
    /// Flash-Next, 0 = off on the 27B).
    pub kv_disk_bytes: Option<u64>,
    /// The fewest tokens a restore from KV-disk must save
    /// (`--kv-disk-restore-floor-tokens`). `None`: the model family's.
    pub kv_disk_restore_floor_tokens: Option<u32>,
    /// Where KV-disk's files go (`--kv-disk-path`): the n-gram cache's rule
    /// -- beside the model (the default), `auto`'s per-user cache directory
    /// under `kv-disk`, or a named directory.
    pub kv_disk_location: ignis_core::ngram_cache::CacheLocation,
    pub enable_thinking: bool,
    pub reasoning_effort: Option<ReasoningEffort>,
    /// The server-wide thinking budget (`--model-thinking-budget`, default
    /// [`DEFAULT_THINKING_BUDGET`]): the reasoning tokens a request may spend
    /// before the model's close is forced. `None` = no budget (`off`).
    pub thinking_budget: Option<u32>,
    /// Whether a `json_schema` request's schema is described to the model
    /// unless the request says otherwise (`--model-describe-schema`, GitHub
    /// #589).
    pub describe_schema: bool,
    /// The operator's switch for the tools a request does not send strict
    /// (`--model-tool-arguments`, GitHub #616).
    pub tool_arguments: crate::api::ToolArguments,
    /// The loop guard (`--model-loop-guard` and its knobs, ADR 0052).
    pub loop_guard: crate::loop_guard::LoopGuardParams,
    /// The prefill chunk width, in tokens (a nonzero multiple of
    /// [`PREFILL_CHUNK_ALIGNMENT`]).
    pub prefill_chunk: u32,
    /// The solo width as configured (`--model-prefill-chunk-solo`, GitHub
    /// #489): `auto`, resolved at load, or a width of at most `max_context`.
    /// Below `prefill_chunk` it is refused when both are named, and otherwise
    /// runs as `prefill_chunk` (`runtime::EngineShape::solo_width`).
    pub prefill_chunk_solo: SoloWidth,
    /// `--model-prefill-chunk-solo-wait` (GitHub #935), read by no load
    /// since GitHub #954's review of #946 ([`RETIRED_SOLO_FALLBACK_PERCENT`]).
    pub prefill_chunk_solo_wait: u32,
    /// The longest a span of a Qwen4-35B-A3B read under the `auto` solo
    /// width is planned to take, in milliseconds
    /// (`--model-prefill-solo-wait-ms`, GitHub #946): the most a request that
    /// arrives during the read waits for it.
    pub prefill_solo_wait_ms: u32,
    /// The **decode share** (`--model-decode-share`, GitHub #306): the
    /// percent of the model's time decoding lanes keep while a prompt
    /// prefills, 0-99. `None`: the model family's own.
    pub decode_share_percent: Option<u32>,
    /// The **overtake share** (`--model-overtake-share`, GitHub #769): the
    /// percent of a prompt's prefill time short requests may spend
    /// overtaking it, 0-99; 0, the default, is none.
    pub overtake_share_percent: u32,
    /// How many overtakes may pass a waiting request that could have
    /// overtaken too (`--model-overtake-max-passes`, GitHub #769), at least 1.
    pub overtake_max_passes: u32,
    /// The temperature `/v1/decide` reads this model's answers at, in
    /// thousandths (`--model-decision-temperature`, GitHub #1004): 1,000 is
    /// the model's own.
    pub decision_temperature_milli: u32,
    /// The image size `/v1/decide` reads a `point` off the attention heads
    /// from, in image cells (`--model-point-head-cells`, GitHub #1011):
    /// `None` keeps the loaded file's calibrated size.
    pub point_head_cells: Option<u32>,
    /// The same for a head `box` (`--model-box-head-cells`, GitHub #1011).
    pub box_head_cells: Option<u32>,
    /// The smallest image, in image cells, `/v1/decide` enlarges to the
    /// loaded file's head size for its heads to answer a `point` on
    /// (`--model-point-enlarge-cells`, GitHub #1027): `None` keeps the loaded
    /// file's calibrated floor.
    pub point_enlarge_cells: Option<u32>,
    /// The maximum per-sequence context, in tokens (the largest prompt +
    /// generation budget a single request may reserve).
    pub max_context: u32,
    /// The **default `max_tokens`** (`--model-default-max-tokens`, ADR
    /// 0045): the generation cap of a request that sends none, clamped by
    /// the scheduler to what its prompt leaves of the context.
    /// [`DEFAULT_MAX_TOKENS`] unless named; `0` is none.
    pub default_max_tokens: u32,
    /// The KV storage format this load runs on (ADR 0022, GitHub #122),
    /// fixed for the life of the load.
    pub kv_format: KvFormat,
    /// The KV pool the operator named (`--vram-kv-pool-bytes`, ADR 0045): a
    /// byte count, or a token count (`512Ktok`). Only parsed here: the load's
    /// plan, which knows the model's bytes per token, turns it into pages and
    /// refuses one smaller than a full context and a page per retained slot.
    /// `None` (the default) takes the KV pool policy's size.
    pub kv_pool: Option<KvPoolSize>,
    /// How the load's **VRAM budget** is chosen (GitHub #210, ADR 0030):
    /// derived from `--vram-headroom-bytes` (the default, with
    /// [`DEFAULT_VRAM_HEADROOM_BYTES`]) or named by `--vram-budget-bytes`,
    /// with `--vram-allow-oversubscription` only beside the latter.
    pub vram: VramMode,
    /// Start an offloaded expert model with an expert cache below its floor,
    /// with a warning (`--vram-allow-expert-cache-below-floor`, ADR 0045): on
    /// unless turned off (GitHub #923), when such a start is refused. The
    /// 27B, which has no expert cache, ignores it.
    pub allow_expert_cache_below_floor: bool,
    /// The expert cache floor the operator or the profile named
    /// (`--vram-expert-cache-floor-bytes`, GitHub #857). `None`: the model
    /// family's (12 GiB on Flash-Next, 3.5 GiB on Qwen4-35B-A3B).
    pub expert_cache_floor_bytes: Option<u64>,
    /// How an offloaded expert model's expert cache splits into its fixed
    /// part and its LRU (GitHub #857, ADR 0055): `--vram-expert-lru-bytes`
    /// when it is set and the pinned hot set's bytes were not written
    /// beside it, else `--vram-pinned-expert-bytes`. Both written is refused.
    pub expert_split: ignis_core::residency::ExpertSplit,
    /// Flash-Next's expert cache rebalancing (`--vram-expert-rebalance` and
    /// its `-rounds`, `-ratio`, `-min-gain`; its extents
    /// `--vram-expert-extent-bytes`): its class pools follow the decode
    /// traffic. `None` keeps the split made at load.
    pub expert_rebalance: Option<ignis_core::residency::ExpertRebalance>,
    /// Flash-Next lends its staging ring to the expert cache between
    /// prefills (`--vram-expert-lend` and its `-after-rounds`; its extents
    /// `--vram-expert-extent-bytes`). `None` lends nothing.
    pub expert_lend: Option<ignis_core::residency::ExpertLend>,
    /// The KV-RAM host tier's budget, in bytes (P4-07, GitHub #125): pinned
    /// host memory for evicted (suspended) request snapshots. `0` disables
    /// the tier (admission refuses instead of evicting once the resident
    /// lanes are full). A byte budget, not a page or lane count, because a
    /// snapshot's fixed GDN floor (~145 MiB) is paid regardless of prompt
    /// length.
    pub host_pool_bytes: u64,
    /// What a text model's host plan must leave of the physical memory
    /// available at load (`--model-host-margin-bytes`,
    /// [`DEFAULT_HOST_MARGIN_BYTES`]): a load whose pinned lines leave less
    /// is refused, naming the line to shrink -- Flash-Next's, and the 27B's
    /// since its token embedding lives in pinned host memory (ADR 0062). The
    /// image model makes no host plan: its start carries it for a switch.
    pub host_margin_bytes: u64,
    /// Structured output's grammar limits: the memory its compiled grammars
    /// may hold (`--model-grammar-cache-bytes`, [`DEFAULT_GRAMMAR_CACHE_BYTES`],
    /// GitHub #588), one per distinct schema, the least recently used dropped
    /// past it; and what a schema may compile to and the model may write
    /// (`--model-grammar-max-*`, spec #287).
    pub grammar: ignis_grammar::GrammarLimits,
    /// Cross-request state reuse (`--reuse-prompt`, GitHub #186, ADR 0029).
    /// On by default. Off means a request captures no prompt checkpoint and
    /// claims none, so a cold bench measures a cold engine and a correctness
    /// oracle prefills every prompt it is given.
    pub prompt_reuse: bool,
    /// The load's retained slots (GitHub #215, #281, ADR 0030): places for
    /// one mutable-state image each, reserved at load, where every prompt
    /// checkpoint and shared prefix keeps its image. Device slots
    /// (`--reuse-retained-device`, [`DEFAULT_RETAINED_DEVICE_SLOTS`]) sit in
    /// the device state arenas and are handed out first; host slots
    /// (`--reuse-retained-host`, [`DEFAULT_RETAINED_HOST_SLOTS`]) sit in one
    /// pinned host block and cost a PCIe copy per capture and per claim. Both
    /// 0 with prompt reuse off unless named. Unnamed, the host slots are two
    /// per decode lane of the 27B (GitHub #336): 16 at its default 8.
    pub retained_device_slots: u32,
    pub retained_host_slots: u32,
    /// Whether [`Config::retained_host_slots`] was given at all — by the
    /// operator or by a profile. Ungiven, a Flash-Next load takes its own
    /// default (spec flash-next/05), not the 27B's.
    pub retained_host_named: bool,
    /// How long a retained Interactive checkpoint in KV-RAM keeps its class's
    /// priority after its conversation last used it, in seconds
    /// (`--reuse-retained-interactive-ttl`, GitHub #190). Past it the entry
    /// ranks as an Agent's would.
    pub retained_interactive_ttl_secs: u32,
    /// Where `system` and `developer` messages go before the conversation is
    /// templated (`--server-system-message-policy` /
    /// `--server-developer-message-policy`, GitHub #209).
    pub instruction_policy: InstructionPolicy,
    /// Speculative decoding, chosen at load (`--spec-backend` /
    /// `--spec-draft-tokens`, P5-02 GitHub #150). `None` loads nothing of the
    /// drafter; Flash-Next's MTP head too is off unless `--spec-backend mtp`
    /// names it (spec flash-next/07).
    pub speculation: Option<Speculation>,
    /// `--spec-backend off`: no speculation, the default one included
    /// (GitHub #307).
    pub speculation_off: bool,
    /// Flash-Next's draft row budget (`--spec-draft-rows`, GitHub #307): a
    /// round of w lanes verifies min(draft tokens, rows / w - 1) drafts per
    /// lane. `None`: the default's 8 rows; up to 32 (GitHub #329).
    pub draft_rows: Option<u32>,
    /// Qwen4-35B-A3B's draft length (`--spec-draft-column-cost`, GitHub
    /// #829, #833): what a verified draft column adds to a round's time, in
    /// thousandths of a round that verifies none; 0 verifies the whole window.
    pub draft_column_cost: u32,
    /// Qwen4-35B-A3B's MTP head (`--spec-draft-step-cost`, GitHub #833): what
    /// a chain step adds to a round's time, in thousandths of a round of one
    /// row.
    pub draft_step_cost: u32,
    /// Qwen4-35B-A3B's MTP head (`--spec-draft-wide-round-cost`,
    /// `--spec-draft-wide-row-cost`, GitHub #986): a round past 8 rows' base
    /// and each of its rows, in thousandths of a round of one row.
    pub draft_wide_round_cost: u32,
    pub draft_wide_row_cost: u32,
    /// Qwen4-35B-A3B's verify rounds (`--spec-draft-launch-rows`, GitHub
    /// #987): the rows from which a round takes its dense matrices and mixes
    /// in one launch, 2..=9.
    pub draft_launch_rows: u32,
    /// Qwen4-35B-A3B's draft length (`--spec-draft-length-rows`, GitHub
    /// #869): the rows a round is allotted within, 2..=32.
    pub draft_length_rows: u32,
    /// Qwen4-35B-A3B's DFlash2 draft length (`--spec-draft-round-costs`,
    /// GitHub #890): the rounds it prices a round at, the column cost's or
    /// those measured on a card.
    pub draft_round_costs: ignis_core::speculation::DraftRoundCosts,
    /// Qwen4-35B-A3B's draft vocabulary (`--spec-draft-vocab`, GitHub
    /// #869): off, both drafters score the whole head.
    pub draft_vocab: bool,
    /// Qwen4-35B-A3B's dense matrices in six bits (`model.dense_six_bit`,
    /// GitHub #881); ignored on other models.
    pub dense_six_bit: bool,
    /// A `locate`'s cuts and lengths in place of the loaded file's
    /// calibrated ones (`model.locate_*`, GitHub #1012); `None` each keeps
    /// the file's own.
    pub locate: LocateFields,
    /// The decode lanes (`--spec-decode-lanes`, GitHub #306; the 27B's too
    /// since GitHub #336), 1..=[`ignis_core::N_DECODE_LANES`], family-scoped.
    /// `None`: the model's own default
    /// ([`ignis_core::compute::ModelFamily::default_decode_lanes`]), 8 on the
    /// 27B and 3 on Flash-Next.
    pub decode_lanes: Option<u32>,
    /// Vision, chosen at load (`--vision-enabled` / `--vision-max-tokens`,
    /// GitHub #177). `None` binds and reserves nothing of the vision tower.
    pub vision: Option<Vision>,
    /// The text rotary table the load runs (`--model-rope-scaling`, GitHub
    /// #227): the setting [`Self::settings`] holds, resolved for the family
    /// against [`Self::max_context`] when it is `auto` (ADR
    /// 0057). [`RopeScaling::NONE`] is the linear table the engine has always
    /// used; a YaRN factor rescales the positions the model is trained over
    /// ([`ModelFamily::trained_positions`]), which is what a context past them
    /// needs. Both models run it (ADR 0059).
    pub rope_scaling: RopeScaling,
    /// The 27B's prompt attention precision (`--model-prefill-attention`,
    /// GitHub #335): the 8-bit band by default, or the FP16-accumulate fallback. Fixed
    /// for the life of the load; the 27B's alone, so a Flash-Next start
    /// refuses an explicit value.
    pub prefill_attention: PrefillAttention,
    /// The 27B's trellis prefill route (`--model-prefill-linear`, GitHub
    /// #505): the fused prefill by default, or the dense one. Fixed for the
    /// life of the load; the 27B's alone.
    pub prefill_linear: PrefillLinear,
    /// How the 27B holds its BF16 exception tensors (`--model-exception-weights`,
    /// GitHub #341): as stored by default, or converted to FP8 at load. Fixed
    /// for the life of the load; the 27B's alone.
    pub exception_weights: ExceptionWeights,
    /// The switch of 8-bit activations on Qwen4-35B-A3B's dense prompt
    /// products (`--model-prefill-dense-activations`, GitHub #880): `auto` by
    /// default (GitHub #944: on for an NVFP4 file, off for a trellis one,
    /// which the load decides from the file it binds), `bf16` or `fp8`.
    /// Fixed for the life of the load; Qwen4-35B-A3B's alone, so another
    /// model's start refuses an explicit value.
    pub prefill_dense_activations: PrefillDenseSwitch,
    /// The format of the 8-bit dense prompt products (`--model-prefill-dense-format`,
    /// GitHub #941): `auto` by default, read where `prefill_dense_activations`
    /// turns them on. Fixed for the life of the load; Qwen4-35B-A3B's alone.
    pub prefill_dense_format: PrefillDenseFormat,
    /// The activations Qwen4-35B-A3B's prompt chunks feed the
    /// hyper-connection mixes (`--model-prefill-hc-activations`, GitHub
    /// #944): `auto` by default (the leaf runs it FP8 on compute capability
    /// 12 and, from GitHub #971, INT8 on 8 to 11), whatever
    /// `prefill_dense_activations` says.
    /// Fixed for the life of the load; Qwen4-35B-A3B's alone.
    pub prefill_hc_activations: PrefillHcActivations,
    /// Whether Qwen4-35B-A3B's prompt chunks attend their rows in pairs
    /// (`--model-prefill-attention-pairs`, GitHub #949): `auto` by default,
    /// the card's plan. Fixed for the life of the load; Qwen4-35B-A3B's
    /// alone; one of the speed options.
    pub prefill_attention_pairs: PrefillAttentionPairs,
    /// Media acquisition (`--media-allow-private-network`,
    /// `--media-cache-mib`, GitHub #179). Only nameable with vision on.
    pub media: MediaOptions,
    /// The deadline of a request answered whole (`--server-request-timeout`,
    /// GitHub #95, ADR 0058). In `[0, MAX_REQUEST_TIMEOUT_SECS]`; 0 is none.
    pub request_timeout_secs: u32,
    /// The deadline of a request that streams (`--server-stream-timeout`,
    /// ADR 0058). In `[0, MAX_REQUEST_TIMEOUT_SECS]`; 0 is none.
    pub stream_timeout_secs: u32,
    /// What a request past its deadline is answered
    /// (`--server-timeout-reply`, ADR 0058).
    pub timeout_reply: crate::deadline::TimeoutReply,
    /// How long a model switch (spec model-switch/01) waits for the old
    /// model's in-flight requests before it cancels them
    /// (`--switch-drain-timeout`). In `[0, MAX_SWITCH_DRAIN_TIMEOUT_SECS]`;
    /// 0 cuts them at once.
    pub switch_drain_timeout_secs: u32,
    /// How long the loaded model may go unused before it is unloaded, the
    /// server staying up (`--model-idle-unload`, spec model-switch/02). In
    /// `[0, MAX_MODEL_IDLE_UNLOAD_SECS]`; 0 never unloads.
    pub idle_unload_secs: u32,
    /// How long a Responses WebSocket may sit idle before the server closes
    /// it (`--server-socket-idle-close`, GitHub #329). In
    /// `[0, MAX_SOCKET_IDLE_CLOSE_SECS]`; 0 never closes.
    pub socket_idle_close_secs: u32,
    /// Whether a request whose `model` names another model listed in
    /// [`Config::known_models`] switches the server to it, and is then
    /// served on it (`--switch-allow-implicit`, spec model-switch/01
    /// §Implicit switch; [`DEFAULT_ALLOW_MODEL_SWITCH`]).
    pub allow_model_switch: bool,
    /// The models a request may switch to by naming them, each with the
    /// artifact it loads from (`--switch-known-models <id>=<path>`,
    /// repeatable). The operator's entries only: the model the server starts
    /// on joins them once its load has said which id it serves under.
    pub known_models: BTreeMap<String, PathBuf>,
    /// Serve the Playground under `/ui/` (GitHub #163, ADR 0026). On unless
    /// `--server-ui false` turns it off: a binary that embedded the build
    /// serves it, and one that did not serves the page saying how to build
    /// it, so the default costs a route and nothing else.
    pub ui: bool,
    /// The metrics listener's address when `--server-metrics` is on — the
    /// default, [`DEFAULT_METRICS`] (GitHub #89, ADR 0017):
    /// `--server-metrics-bind`, else [`DEFAULT_METRICS_BIND`]. `None` =
    /// metrics off.
    pub metrics: Option<String>,
    /// Whether the operator named an address other than the default for the
    /// metrics listener (flag, env or file). One they named that cannot be
    /// bound refuses the start; the default, which a second server on the
    /// host already holds, only warns, and the start goes on without the
    /// listener (ADR 0017).
    pub metrics_bind_named: bool,
    /// The key every `/v1` request must present as `Authorization: Bearer
    /// <key>` (`--server-api-key`). `None` (the default) keeps the API open,
    /// as it has always been on localhost.
    pub api_key: Option<ApiKeySetting>,
    /// How the server is exposed beyond its bind address (`--server-expose`,
    /// ADR 0028). `Some` always comes with an API key: without one,
    /// resolution sets `api_key` to [`ApiKeySetting::Generate`].
    pub expose: Option<Expose>,
    /// What this config was resolved from: the gathered sources, the
    /// settings resolved from them, and the family they were resolved for.
    /// [`Config::for_family`], [`fit_to_family`] and [`Config::with_patch`]
    /// start again from here; `GET /v1/config` shows its settings.
    pub basis: Basis,
}

/// What a [`Config`] was resolved from (see [`Config::basis`]). Shared, so a
/// config clones in O(1) whatever its sources hold.
#[derive(Clone, PartialEq, Eq)]
pub struct Basis(Arc<BasisInner>);

#[derive(PartialEq, Eq)]
struct BasisInner {
    sources: Sources,
    resolution: Resolution,
    family: Option<ModelFamily>,
}

impl Basis {
    /// The sources gathered at start, with any live patch on top.
    pub fn sources(&self) -> &Sources {
        &self.0.sources
    }

    /// Every declared field's resolved value — spec config-v2/01's
    /// "resolved Config".
    pub fn settings(&self) -> &schema::Settings {
        &self.0.resolution.settings
    }

    /// Where each field's value came from.
    pub fn resolution(&self) -> &Resolution {
        &self.0.resolution
    }

    /// The family the settings were resolved for; `None` before an artifact
    /// named one.
    pub fn family(&self) -> Option<ModelFamily> {
        self.0.family
    }
}

impl std::fmt::Debug for Basis {
    /// The family and which spellings each source set, never a value (the
    /// sources hold the API key's raw text).
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Basis").field("family", &self.0.family).field("sources", &self.0.sources).finish()
    }
}

/// The **solo width** a config names (`--model-prefill-chunk-solo`, GitHub
/// #489, ADR 0018): the prefill chunk while no lane is
/// decode-ready. `auto`, the default, is resolved at load, where the VRAM
/// plan and the card are known ([`crate::config::arch::solo_ladder`]); a
/// width is a nonzero multiple of 128, and a load never runs it narrower than
/// the prefill chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SoloWidth {
    /// The widest of the card's ladder the plan holds with nothing else
    /// adapted and, at more than one lane, the spare reservation left beside
    /// the context; else the prefill chunk.
    #[default]
    Auto,
    /// This many tokens.
    Tokens(u32),
}

impl std::fmt::Display for SoloWidth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Tokens(tokens) => write!(f, "{tokens}"),
        }
    }
}

/// The speculative backend a config names (`--spec-backend`): one, or `off`
/// — which is not the same as naming none, since `off` also turns off a
/// backend a family would otherwise start by default (GitHub #307).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecChoice {
    /// No speculation, a family's default one included.
    Off,
    /// This backend.
    Backend(SpeculativeBackend),
}

impl SpecChoice {
    /// The backend named, `None` for `off`.
    pub fn backend(self) -> Option<SpeculativeBackend> {
        match self {
            Self::Off => None,
            Self::Backend(backend) => Some(backend),
        }
    }
}

/// Whether `backend` on `family` is the 27B's MTP head (GitHub #623), the one
/// load whose window, settings and load line differ from both Flash-Next's
/// head and DFlash2: what the config, its document and the load each ask.
pub(crate) fn the_27bs_mtp(family: Option<ModelFamily>, backend: Option<SpeculativeBackend>) -> bool {
    family == Some(ModelFamily::Qwen38_27b) && backend == Some(SpeculativeBackend::Mtp)
}

/// Whether `backend` is a drafter of `family` other than its default (GitHub
/// #815): the 27B's MTP head and Qwen4-35B-A3B's DFlash2 drafter, each beside
/// the one its profile chooses. Such a drafter takes a profile's window only
/// where the profile chose it too ([`mtp_takes_window`]).
fn second_drafter(family: Option<ModelFamily>, backend: SpeculativeBackend) -> bool {
    family.is_some_and(|family| family.drafts_with(backend) && family.drafters().first() != Some(&backend))
}

/// GitHub #815: whether `resolution` names, for `family`, a second drafter
/// that has no default window and takes none it resolved: Qwen4-35B-A3B's
/// DFlash2 with no window, or only the one its profile gave its head.
fn without_its_window(resolution: &Resolution, family: Option<ModelFamily>) -> bool {
    let s = &resolution.settings.spec;
    let Some(SpecChoice::Backend(backend)) = s.backend else { return false };
    second_drafter(family, backend)
        && !the_27bs_mtp(family, Some(backend))
        && !(s.draft_tokens.is_some() && mtp_takes_window(resolution))
}

/// GitHub #815: whether a switch to `family` drops the drafter `resolution`
/// names: Qwen4-35B-A3B's DFlash2 with no window of its own
/// ([`without_its_window`]), or with one past what Flash-Next's program
/// verifies, which only the 27B's drafter takes. Either was named for the
/// 27B (make's start names an unscoped `dflash2`, at the profile's window),
/// so a switch drops it, as it did before Qwen4-35B-A3B had a drafter; a
/// start refuses the one and the load the other, each by name.
fn dropped_on_switch(resolution: &Resolution, family: Option<ModelFamily>) -> bool {
    let s = &resolution.settings.spec;
    let past_the_program = family.is_some_and(ModelFamily::runs_flash_next)
        && s.draft_tokens.is_some_and(|tokens| tokens > ignis_core::speculation::FLASH_NEXT_MAX_DRAFT_TOKENS);
    without_its_window(resolution, family)
        || (past_the_program && s.backend == Some(SpecChoice::Backend(SpeculativeBackend::Dflash2)))
}

/// How image parts are acquired (GitHub #179).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MediaOptions {
    /// Fetch image URLs that resolve to private, loopback, link-local,
    /// multicast or CGNAT addresses. Off by default, so an exposed server
    /// cannot be used to probe the operator's LAN.
    pub allow_private_network: bool,
    /// Host memory for prepared image patches kept for reuse, in bytes
    /// (0 retains nothing).
    pub cache_bytes: u64,
}

impl Default for MediaOptions {
    fn default() -> Self {
        Self { allow_private_network: false, cache_bytes: (DEFAULT_MEDIA_CACHE_MIB as u64) << 20 }
    }
}

/// What `--server-api-key` asked for: a key the operator chose, or `auto` —
/// one `main` generates at start and prints, the only time a key is printed.
/// Resolved here, generated in `main`, so [`resolve`] stays pure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ApiKeySetting {
    Fixed(ApiKey),
    Generate,
}

/// An API key. Its `Debug` never prints the value, so a `Config` dumped
/// into a log line or a test failure does not leak the secret.
#[derive(Clone, PartialEq, Eq)]
pub struct ApiKey(String);

impl ApiKey {
    pub fn new(key: impl Into<String>) -> Self {
        Self(key.into())
    }

    /// A fresh key from the OS random source: `sk-ignis-` and 256 random
    /// bits in hex.
    pub fn generate() -> Result<Self, getrandom::Error> {
        let mut bytes = [0u8; 32];
        getrandom::fill(&mut bytes)?;
        let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
        Ok(Self(format!("sk-ignis-{hex}")))
    }

    /// The key itself — for the one place that has to show it.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Whether `presented` is this key. Compares every byte whatever the
    /// first mismatch, so the time taken does not reveal a correct prefix.
    pub fn matches(&self, presented: &str) -> bool {
        let (a, b) = (self.0.as_bytes(), presented.as_bytes());
        a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
    }
}

impl std::fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ApiKey([REDACTED])")
    }
}

/// What [`resolve`] produced: a runnable config, or what to do instead of
/// serving — print text, or write a file (`config generate` / `patch`) —
/// before exiting. `resolve` never prints, writes or exits itself; that
/// stays in `main`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigOutcome {
    Config(Config),
    Help(String),
    Version(String),
    /// Text for stdout (`help --fields`, `config print`, `config generate`
    /// to stdout or `--dry-run`).
    Print(String),
    /// A config file to write (`config generate --out`, `config patch`).
    Write { path: PathBuf, contents: String },
    /// A model to fetch, or the catalog to list (`model download` / `model
    /// list`, spec model-download/02), for `main` to run.
    Model(crate::download::ModelCommand),
}

/// A configuration the server refuses: an unrecognized flag, a value that
/// does not parse or validate, two fields that contradict each other. The
/// message names the spelling the bad value arrived under and is suitable
/// for `eprintln!("ignis-server: {err}")` before exit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigError(pub String);

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Resolve `args` (argv without the program name) and `env` (injected so
/// tests never touch the real process environment) into a [`ConfigOutcome`],
/// with no filesystem: a config file is neither found nor read
/// ([`file::NoFiles`]). [`resolve_with`] is the same with one.
pub fn resolve(args: &[String], env: impl Fn(&str) -> Option<String>) -> Result<ConfigOutcome, ConfigError> {
    resolve_with(args, env, &file::NoFiles)
}

/// The env var naming the config file, as `--config` does.
pub const CONFIG_ENV: &str = "IGNIS_CONFIG";

/// The env var naming the hardware profile, as `--profile` does.
pub const PROFILE_ENV: &str = "IGNIS_PROFILE";

/// Resolve the command line against `env` and `files`.
///
/// A first word that is not a flag is a verb (`help`, `version`, `config
/// generate|print|patch`, `model download|list`, [`cli`]); otherwise the
/// server starts — the bare invocation is unchanged, so `make start`'s
/// command line needs no leading word. `--help`/`-h` and `--version`/`-V`
/// short-circuit before any other flag is parsed or validated —
/// `ignis-server --help --nonsense` just prints help.
///
/// Every family-scoped value is resolved here too, for each family, so a
/// mistake in one (`--qwen38flashnext-model-max-context lots`) is refused at
/// start rather than at the first load of that family. The family checks
/// that depend on which artifact loads (the 27B's attention envelope) wait
/// for [`Config::for_family`].
///
/// Not for a caller that has a card: it injects a fixed RTX 5090 total
/// ([`profile::RTX_5090_TOTAL_BYTES`]) in place of reading one, so `auto`
/// resolves `rtx5090` whatever the machine. Test helpers and callers with no
/// card go through it; the binary goes through [`resolve_on`].
pub fn resolve_with(
    args: &[String],
    env: impl Fn(&str) -> Option<String>,
    files: &dyn file::Files,
) -> Result<ConfigOutcome, ConfigError> {
    resolve_on(args, env, files, &|| profile::Card::blackwell(profile::RTX_5090_TOTAL_BYTES))
}

/// [`resolve_with`] on the card `card` reads (ADR 0063): what `--profile
/// auto` chooses by, and what the start's catalog checks fit entries to. The
/// binary's probe reads NVML's total on a CUDA build; [`resolve`] and
/// [`resolve_with`], which every CPU test goes through, inject a 5090's, so
/// they resolve `rtx5090` as they always have.
pub fn resolve_on(
    args: &[String],
    env: impl Fn(&str) -> Option<String>,
    files: &dyn file::Files,
    card: &dyn Fn() -> profile::Card,
) -> Result<ConfigOutcome, ConfigError> {
    match args.first().map(String::as_str) {
        Some("help") => return cli::help(&args[1..]),
        Some("version") => return Ok(ConfigOutcome::Version(version_text())),
        Some("config") => return cli::config(&args[1..], &env, files, card),
        Some("model") => return cli::model(&args[1..], &env, files, card),
        Some(word) if !word.starts_with('-') => {
            return Err(ConfigError(format!(
                "unknown command `{word}` (the commands are help, version, config and model; with none, the server starts)"
            )));
        }
        _ => {}
    }
    for arg in args {
        match arg.as_str() {
            "--help" | "-h" => return Ok(ConfigOutcome::Help(help_text())),
            "--version" | "-V" => return Ok(ConfigOutcome::Version(version_text())),
            _ => {}
        }
    }
    // GitHub #457: a start on a card this build's kernels do not run on is
    // refused first, whatever the profile -- before a card class or anything
    // else is asked of it. The verbs, which load nothing, read it as before.
    let read = card();
    if let Some(refusal) = read.refusal() {
        return Err(ConfigError(refusal));
    }
    start_config(args, &env, files, &|| read.clone()).map(ConfigOutcome::Config)
}

/// The configuration a start reads from `args` (field flags, `--config`,
/// `--profile`): the config file `--config` / `IGNIS_CONFIG` names or
/// discovery finds, the environment, the profile — shared with the `model`
/// subcommands, which act on exactly what a start would.
pub(crate) fn start_config(
    args: &[String],
    env: &dyn Fn(&str) -> Option<String>,
    files: &dyn file::Files,
    card: &dyn Fn() -> profile::Card,
) -> Result<Config, ConfigError> {
    let parsed = source::parse_args(args)?;
    let named = parsed.config.clone().or_else(|| env(CONFIG_ENV).filter(|path| !path.is_empty()));
    let choice = match named {
        Some(path) => FileChoice::Explicit(PathBuf::from(path)),
        None => FileChoice::Discover,
    };
    let (mut sources, _) = gather(parsed, env, files, choice, card)?;
    // A start reads the card's total whichever way its profile was chosen,
    // so the catalog can check what fits it (ADR 0064).
    if sources.card.is_none() {
        sources.card = card().reading().cloned();
    }
    Config::from_sources(sources)
}

/// Which config file a resolution reads.
#[derive(Debug, Clone)]
pub(crate) enum FileChoice {
    /// None.
    None,
    /// The one `--config` / `IGNIS_CONFIG` named: it must exist — an
    /// operator who named a file meant it to.
    Explicit(PathBuf),
    /// The first of the conventional places that holds one, if any (spec
    /// config-v2/02 §Config-file auto-discovery). Only when nothing named a
    /// file: a named one short-circuits discovery entirely, never even
    /// looking at the candidates.
    Discover,
    /// This one if it exists (`config print`).
    IfPresent(PathBuf),
    /// This one, which must exist (`config patch`, which changes a file and
    /// does not make one).
    Required(PathBuf),
}

/// Gather every source of a resolution: the flags parsed, the environment,
/// the config file `choice` picks, and the hardware profile (spec
/// config-v2/02 §`--profile`) — named by `--profile`, `IGNIS_PROFILE` or the
/// file's own `profile:`, in that order, else [`profile::DEFAULT_PROFILE`];
/// looked up among the file's `profiles:` first and the built-in ones after,
/// by one function. Returns the file's document as written too, for a
/// caller that merges a change into it.
///
/// With no profile named, `auto` (ADR 0063) chooses by the total `card`
/// reads ([`profile::auto`]); a named profile, `none` included, reads none.
pub(crate) fn gather(
    parsed: source::ParsedArgs,
    env: &dyn Fn(&str) -> Option<String>,
    files: &dyn file::Files,
    choice: FileChoice,
    card: &dyn Fn() -> profile::Card,
) -> Result<(Sources, Option<serde_json::Value>), ConfigError> {
    let (file_source, loaded) = match choice {
        FileChoice::None => (FileSource::None, None),
        FileChoice::Explicit(path) => {
            let loaded = file::load(files, &path)?;
            (FileSource::Explicit(path), Some(loaded))
        }
        FileChoice::Discover => match file::discovery_candidates(env).into_iter().find(|path| files.exists(path)) {
            Some(path) => {
                let loaded = file::load(files, &path)?;
                (FileSource::Discovered(path), Some(loaded))
            }
            None => (FileSource::None, None),
        },
        FileChoice::IfPresent(path) if files.exists(&path) => {
            let loaded = file::load(files, &path)?;
            (FileSource::Explicit(path), Some(loaded))
        }
        FileChoice::IfPresent(_) => (FileSource::None, None),
        FileChoice::Required(path) => {
            if !files.exists(&path) {
                return Err(ConfigError(format!(
                    "no config file at {}: `config patch` changes a file; `config generate --out {}` makes one",
                    path.display(),
                    path.display()
                )));
            }
            let loaded = file::load(files, &path)?;
            (FileSource::Explicit(path), Some(loaded))
        }
    };
    let (value, document) = match loaded {
        Some((value, document)) => (Some(value), document),
        None => (None, file::Document::default()),
    };
    let named = parsed
        .profile
        .or_else(|| env(PROFILE_ENV).filter(|name| !name.is_empty()))
        .or(document.profile)
        .unwrap_or_else(|| profile::DEFAULT_PROFILE.to_owned());
    let named = profile::canonical(&named).to_owned();
    let profile_auto = named == profile::AUTO_PROFILE;
    let mut card_read = None;
    let profile_name = if profile_auto {
        let card = card();
        card_read = card.reading().cloned();
        // No card (a build without CUDA) resolves as `none` would.
        profile::auto(card)?.unwrap_or(profile::NONE_PROFILE).to_owned()
    } else {
        named
    };
    let profile = if profile_name == profile::NONE_PROFILE {
        source::Layer::default()
    } else {
        profile::lookup(&profile_name, &document.profiles)?
    };
    let sources = Sources {
        patch: source::Layer::default(),
        flags: parsed.flags,
        env: source::env_layer(env)?,
        file: document.values,
        file_source,
        profile,
        profile_name,
        profile_auto,
        card: card_read,
    };
    Ok((sources, value))
}

impl Config {
    /// The config `sources` resolve to before any family is known, every
    /// family's scoped values checked on the way.
    pub fn from_sources(sources: Sources) -> Result<Config, ConfigError> {
        for family in field::FAMILIES {
            derive(&sources, Some(family), Fit::Switch, false)?;
        }
        derive(&sources, None, Fit::Start, false).map(|(config, _)| config)
    }

    /// The settings every field resolved to (`GET /v1/config`'s source).
    pub fn settings(&self) -> &schema::Settings {
        self.basis.settings()
    }

    /// The card's total memory in bytes, as NVML reports it, when the start
    /// read it: always for `--profile auto` on a CUDA build (the `config` and
    /// `model` verbs included, which resolve as a start would: on a card of
    /// no class they refuse the same way, naming `--profile`, and so do the
    /// `config` verbs on a total NVML cannot read, which the `model` verbs
    /// take for no card), and for a start whichever way its profile was
    /// named; `None` without a card (a build without CUDA, or NVML unread by
    /// a `model` verb), or when a verb resolved under a named profile, which
    /// reads none.
    pub fn card_total_bytes(&self) -> Option<u64> {
        self.card().map(|card| card.total)
    }

    /// The card the start read, when it read one ([`Config::card_total_bytes`]
    /// says when): its name and compute capability beside its total, and
    /// what the build's kernels were compiled for.
    pub fn card(&self) -> Option<&profile::CardReading> {
        self.basis.sources().card.as_ref()
    }

    /// The [`profile::CardClass`] of [`Config::card`]: what the
    /// catalog fits an entry to (ADR 0064). `None` when no card was read or
    /// it is of no class (a named profile may run on any card).
    pub fn card_class(&self) -> Option<profile::CardClass> {
        self.card().and_then(profile::CardReading::class)
    }

    /// The adaptation's ladder (ADR 0063): its context step
    /// (`--model-adapt-context-step`, every adapting model's, #843) and the
    /// 27B's spare reservation (`--vram-adapt-spare-tokens`). The load's
    /// shape carries it
    /// ([`crate::runtime::EngineShape::adapt_ladder`]).
    pub fn adapt_ladder(&self) -> crate::adaptation::Ladder {
        let settings = self.settings();
        crate::adaptation::Ladder {
            context_step: settings.model.adapt_context_step,
            spare_tokens: settings.vram.adapt_spare_tokens,
        }
    }

    /// Which of the 27B's load values its **adaptation** may lower (ADR
    /// 0063): the context, the decode lanes and the drafter's head, each when
    /// the profile or the hardcoded default gave it; of them, an expert
    /// model's load reads the context's (#843). The load's shape carries it
    /// ([`crate::runtime::EngineShape::adaptable`]).
    pub fn adaptable(&self) -> crate::adaptation::Adaptable {
        let resolution = self.basis.resolution();
        crate::adaptation::Adaptable {
            max_context: resolution.adapts("model", "max_context"),
            decode_lanes: resolution.adapts("spec", "decode_lanes"),
            draft_head: resolution.adapts("spec", "draft_head"),
        }
    }

    /// The config file this configuration was read from — where a change to
    /// it is written down (spec config-v2/02) — or `None` without one.
    pub fn file_path(&self) -> Option<&std::path::Path> {
        self.basis.sources().file_source.path()
    }

    /// This config's sources resolved again for an artifact of `family`, at
    /// **start** (spec flash-next/04): the family-scoped values apply, and an
    /// explicit value for a field `family` cannot take is refused by name —
    /// the operator named it for this load. Also refused: a served id naming
    /// the other model, a speculative backend the family does not draft
    /// with, and on the 27B a context past its attention's envelope.
    ///
    /// The returned config's [`Config::model`] is the id the load is served
    /// under.
    pub fn for_family(&self, family: ModelFamily) -> Result<Config, ConfigError> {
        derive(self.basis.sources(), Some(family), Fit::Start, true).map(|(config, _)| config)
    }

    /// This config's sources with `patch`'s values over them, resolved for no
    /// family in particular: the starting point of a switch to another model,
    /// whose family the switch fits it to ([`fit_to_family`]).
    ///
    /// A field only some families take is applied in the own section of one of
    /// them, the running one's where it takes it, whatever key the patch named
    /// it at ([`source::Layer::homed`]), as the
    /// config file is written: so the configuration running and a start from
    /// the rewritten file agree on it (spec playground/05 follow-up 2).
    pub fn general_with(&self, patch: &source::Layer) -> Result<Config, ConfigError> {
        patched(self.basis.sources().clone(), patch, self.basis.family())
    }

    /// This config with `patch`'s values over everything else, and its
    /// removals taken out ([`Config::general_with`]) — a live `PATCH
    /// /v1/config`, or a switch target's own artifact and id — and resolved
    /// again from the same sources for the same family.
    ///
    /// Always from the sources, never from this config's fitted values, and
    /// only `patch` itself is judged against the family running: one of its
    /// entries the family cannot take, or a backend it does not draft with,
    /// refuses the whole patch, as a start would refuse it. Everything else
    /// — the start's values, and what earlier patches set, possibly for the
    /// other family before a switch — is fitted as a switch fits it,
    /// dropping what the family cannot take ([`fit_to_family`]): a value a
    /// switch dropped on the way here is neither brought back nor refused
    /// now. Every family's values are validated as at start; the patch is
    /// refused whole if any of it is wrong. The patch is judged at the keys
    /// it named, before a family-only field is moved to its family's section
    /// ([`Config::general_with`]): a value at the group key of a field only
    /// the other family takes is still refused, as a start would refuse it.
    pub fn with_patch(&self, patch: &source::Layer) -> Result<Config, ConfigError> {
        let config = self.general_with(patch)?;
        match self.basis.family() {
            Some(family) => {
                refuse_for_family(patch, family)?;
                let (fitted, dropped) = fit_to_family(&config, family)?;
                let window = schema::field("spec", "draft_tokens").expect("declared");
                // GitHub #815: a backend or a window the patch names, where the fit
                // dropped the backend, is Qwen4-35B-A3B's DFlash2 with no window of
                // its own, or the 27B's ([`dropped_on_switch`]): refused naming what
                // it needs, never accepted to run nothing.
                let backend = schema::field("spec", "backend").expect("declared");
                let named = [backend, window]
                    .into_iter()
                    .find_map(|meta| patch.get(meta, None).or_else(|| patch.get(meta, Some(family))));
                if let Some(named) = named.filter(|_| dropped.contains(&backend.flag())) {
                    return Err(ConfigError(format!(
                        "`{} {}`: {} drafts with {} at a window of its own, 1..={}: `{} {} {} N`",
                        named.spelling,
                        named.raw.trim(),
                        family.name(),
                        SpeculativeBackend::Dflash2.as_str(),
                        ignis_core::speculation::FLASH_NEXT_MAX_DRAFT_TOKENS,
                        backend.scoped_flag(family),
                        SpeculativeBackend::Dflash2.as_str(),
                        window.scoped_flag(family)
                    )));
                }
                match patch.get(window, None).zip(fitted.speculation).filter(|_| dropped.contains(&window.flag())) {
                    Some((named, speculation)) => Err(ConfigError(format!(
                        "`{} {}`: {} drafts 1..={} tokens a round with {}",
                        named.spelling,
                        named.raw.trim(),
                        family.name(),
                        speculation.backend().max_draft_tokens(),
                        speculation.backend().as_str()
                    ))),
                    None => Ok(fitted),
                }
            }
            None => Ok(config),
        }
    }
}

/// `sources` with `patch` over them, named while `running` is served, resolved
/// for no family in particular ([`Config::general_with`]).
fn patched(mut sources: Sources, patch: &source::Layer, running: Option<ModelFamily>) -> Result<Config, ConfigError> {
    let patch = patch.homed(running);
    sources.patch.overlay(&patch);
    // A removal (`null`) takes the key out of the config file as well as
    // out of the patches before it, as the rewritten file will not hold
    // it: what runs after it is what a start from that file resolves —
    // the profile or the default, or a flag or an env var that sets the
    // field, which outranks the file (spec playground/05 §Decisions).
    for (meta, family, _) in patch.removals() {
        sources.file.unset(meta, family);
    }
    Config::from_sources(sources)
}

/// Refuse `patch` if one of its own entries is one `family` cannot take — a
/// field only the other family has, at a value other than its default, or a
/// speculative backend the family does not draft with — naming it as a
/// start would. An entry scoped to the other family is that family's
/// business and passes.
fn refuse_for_family(patch: &source::Layer, family: ModelFamily) -> Result<(), ConfigError> {
    for (meta, scope, candidate) in patch.entries() {
        if scope.is_some_and(|scope| scope != family) {
            continue;
        }
        let raw = candidate.raw.trim();
        let value = (meta.canonical)(raw).map_err(|reason| ConfigError(format!("`{}` {reason}", candidate.spelling)))?;
        // GitHub #729: a draft setting only another model's drafter reads is
        // ignored, as a start ignores it, and so are the rest the model
        // ignores ([`field::FieldMeta::ignored_by`]).
        if meta.applies.refused_by(family) && value != (meta.default)() && !meta.ignored_by(family) {
            return Err(ConfigError(format!(
                "`{} {raw}`: {} does not take it (a {} option)",
                candidate.spelling,
                family.name(),
                meta.applies.describe()
            )));
        }
        if (meta.group, meta.name) == ("spec", "backend") {
            if let Ok(SpecChoice::Backend(backend)) = <kind::SpecBackend as kind::FieldKind>::parse(raw) {
                if !family.drafts_with(backend) {
                    return Err(ConfigError(format!(
                        "`{} {}`: {} {}",
                        candidate.spelling,
                        backend.as_str(),
                        family.name(),
                        drafts_with(family)
                    )));
                }
            }
        }
    }
    Ok(())
}

/// How a refusal says what `family` drafts with: its backends (the 27B's
/// two since GitHub #623), or that it has none (the image model decodes no
/// tokens).
fn drafts_with(family: ModelFamily) -> String {
    match family.drafters() {
        [] => "has no drafter".to_owned(),
        backends => format!("drafts with {}", backends.iter().map(|b| b.as_str()).collect::<Vec<_>>().join(" or ")),
    }
}

/// The patch naming a model switch's target (spec model-switch/01): its
/// artifact and the id it is served under, over everything else — the form
/// [`Config::with_patch`] takes, so the target's options are resolved again
/// from their sources like any other change rather than set on a struct.
pub fn target_patch(artifact: &std::path::Path, model: &str) -> Result<source::Layer, ConfigError> {
    let mut patch = source::Layer::default();
    let field = |name| schema::field("model", name).expect("a declared field");
    patch.set(field("artifact"), None, source::Candidate { raw: artifact.display().to_string(), spelling: "the switch target's artifact".to_owned() })?;
    patch.set(field("id"), None, source::Candidate { raw: model.to_owned(), spelling: "the switch target's model".to_owned() })?;
    Ok(patch)
}

/// The spelling a switch's carried vision is given under (ADR 0087): what
/// tells it from a value the operator set. `GET /v1/config/origins` shows it
/// as the target's own `live` value, as it shows the target's artifact and id.
const CARRIED_VISION: &str = "the vision of the model switched from";

/// `base` with a model switch's target over it (spec model-switch/01): its
/// artifact and id ([`target_patch`]) and, when the model switched from has
/// vision on (`carry_vision`), vision on for `family`, the target's (ADR
/// 0087). Vision is each model's, and a built-in profile turns it on for the
/// 27B, and `rtx5090` for Qwen4-35B-A3B too, never for Flash-Next: a switch
/// from a model serving images would otherwise leave a target whose own
/// vision is off without it. Vision named off for the
/// target itself wins ([`named_off_for`]). The carry is a value of the
/// target's own section, as a live change would set it, so it survives
/// [`fit_to_family`], which resolves the options again from their sources,
/// and the target's own vision settings (envelope, residency, media) apply
/// with it.
pub fn switch_target(
    base: &Config,
    carry_vision: bool,
    artifact: &std::path::Path,
    model: &str,
    family: ModelFamily,
) -> Result<Config, ConfigError> {
    let enabled = schema::field("vision", "enabled").expect("a declared field");
    let mut sources = base.basis.sources().clone();
    // A vision an earlier switch carried was that switch's, not the model's
    // own: this one decides again, from the model it replaces.
    for carried in ModelFamily::WITH_VISION.iter().copied() {
        if sources.patch.get(enabled, Some(carried)).is_some_and(|candidate| candidate.spelling == CARRIED_VISION) {
            sources.patch.unset(enabled, Some(carried));
        }
    }
    let mut patch = target_patch(artifact, model)?;
    if carry_vision && family.takes_images() {
        let resolved = source::resolve_settings(&sources, Some(family), Fit::Switch)?;
        if !resolved.settings.vision.enabled && !named_off_for(&resolved) {
            patch.set(enabled, Some(family), source::Candidate { raw: "true".to_owned(), spelling: CARRIED_VISION.to_owned() })?;
        }
    }
    patched(sources, &patch, Some(family))
}

/// Whether `resolution`'s vision is off because the operator named it off
/// for the family resolved for itself (ADR 0087): its own flag
/// (`--qwen38flashnext-vision-enabled false`), env var, config file section
/// or live value. Off for every model is not that: a file `config generate`
/// wrote names `vision.enabled: false` whatever the profile turns on, and
/// naming the default says nothing ([`source::Origin::at_default`]).
fn named_off_for(resolution: &Resolution) -> bool {
    !resolution.settings.vision.enabled
        && resolution.origin("vision", "enabled").is_some_and(|origin| origin.source.explicit() && origin.scoped)
}

/// The id a load of `family` is served under, or why `config` cannot start
/// on it ([`Config::for_family`]).
pub fn served_model_for(config: &Config, family: ModelFamily) -> Result<String, ConfigError> {
    config.for_family(family).map(|fitted| fitted.model)
}

/// `config` fitted to an artifact of `family` for a **model switch** (spec
/// model-switch/01), and the flags it dropped to get there.
///
/// One process serves the 27B and Flash-Next in turn on the options it was
/// started with, and some of those name a capability only one of the two
/// has: vision (the 27B's tower), a speculative backend (DFlash2 is the
/// 27B's alone, `mtp` both models', GitHub #623; each model drafts
/// with its own), the Flash-Next-only knobs. At start such a value on the
/// wrong model is refused ([`Config::for_family`]) because the operator
/// named it for that load; on a switch it was named for the *other* model,
/// and refusing it would make the switch impossible on the options the owner
/// starts with. So it is dropped for this load — and returned, so the switch
/// says which. Which fields those are is each field's own
/// [`field::Applicability`], not a list kept here. A value both models take
/// but bound differently (`--model-max-context` past the 27B's attention
/// envelope) is not dropped: it is refused, as at start.
///
/// The family's scoped values apply here as at start: a switch is how the
/// 27B and Flash-Next each keep their own resource shape (spec
/// config-v2/01).
pub fn fit_to_family(config: &Config, family: ModelFamily) -> Result<(Config, Vec<String>), ConfigError> {
    derive(config.basis.sources(), Some(family), Fit::Switch, true)
}

/// Resolve `sources` for `family` and combine the result into a [`Config`]:
/// the cross-field rules first, then — `family_checks` — what the artifact's
/// family decides (the served id, the drafter, the attention envelope).
fn derive(
    sources: &Sources,
    family: Option<ModelFamily>,
    fit: Fit,
    family_checks: bool,
) -> Result<(Config, Vec<String>), ConfigError> {
    let resolution = source::resolve_settings(sources, family, fit)?;
    let mut dropped = resolution.dropped.clone();
    let s = &resolution.settings;
    // The spelling a field's value came under, for an error that names it;
    // its flag when it is at its default.
    let spelled = |group: &str, name: &str| resolution.spelled(group, name);
    let explicit = |group: &str, name: &str| resolution.explicit(group, name);

    let vram = derive_vram(&resolution, &spelled)?;
    let expert_split = derive_expert_split(&resolution, &spelled)?;

    let prompt_reuse = s.reuse.prompt;
    if explicit("reuse", "retained_interactive_ttl") && !prompt_reuse {
        return Err(ConfigError(format!(
            "`{} {}` requires `--reuse-prompt on` (nothing is retained without it)",
            spelled("reuse", "retained_interactive_ttl"),
            s.reuse.retained_interactive_ttl
        )));
    }

    let drafters = drafters_window(sources, &resolution, family, fit)?;
    // GitHub #815: on a switch, Qwen4-35B-A3B's DFlash2 without a window of
    // its own or at the 27B's (make's unscoped `dflash2`) is dropped, as a
    // backend the model does not draft with is ([`dropped_on_switch`]); a
    // start refuses it, by name ([`derive_speculation`], the load).
    let (speculation, speculation_off) = if fit == Fit::Switch && dropped_on_switch(&resolution, family) {
        dropped.push(schema::field("spec", "backend").expect("declared").flag());
        dropped.extend(DRAFT_FIELDS.into_iter().filter(|name| explicit("spec", name)).map(|name| {
            schema::field("spec", name).expect("declared").flag()
        }));
        (None, false)
    } else {
        derive_speculation(&resolution, family, &spelled, drafters)?
    };
    let vision = derive_vision(&resolution, sources, family, &spelled)?;
    let media = derive_media(&resolution, sources, family, vision.is_some())?;

    // `--server-metrics` (GitHub #89, ADR 0017, on by default) opens its own
    // listener; naming its address while turning metrics off is refused
    // rather than ignored, and a named address can never share the API's (the
    // default one, taken by the API, costs the listener, not the start).
    let metrics_bind_named = explicit("server", "metrics_bind");
    if metrics_bind_named && !s.server.metrics {
        return Err(ConfigError(format!(
            "`{}` names a metrics listener, but metrics are off (`{}` is false)",
            spelled("server", "metrics_bind"),
            spelled("server", "metrics")
        )));
    }
    let metrics = s.server.metrics.then(|| s.server.metrics_bind.clone());
    if metrics_bind_named && metrics.as_deref() == Some(s.server.bind.as_str()) {
        return Err(ConfigError(format!(
            "`{} {}` is the API's `--server-bind`: metrics need their own listener",
            spelled("server", "metrics_bind"),
            s.server.bind
        )));
    }
    // An exposed API is never open: the operator's key if they named one,
    // otherwise the same generated key `--server-api-key auto` gives.
    let api_key = match (&s.server.expose, &s.server.api_key) {
        (Some(_), None) => Some(ApiKeySetting::Generate),
        (_, api_key) => api_key.clone(),
    };

    let download_catalog = derive_download(sources, &resolution, &spelled)?;
    derive_speech(&resolution, &spelled)?;
    derive_diarizer(&resolution, &spelled)?;

    let mut model = s.model.id.clone().unwrap_or_else(|| DEFAULT_MODEL.to_owned());
    let mut speculation = speculation;
    if let (true, Some(family)) = (family_checks, family) {
        let fitted = FamilyFit { model: &mut model, speculation: &mut speculation, dropped: &mut dropped };
        fit_family(fitted, &resolution, family, fit, &spelled)?;
    }
    // With no family yet (a start reads its artifact's identity next and
    // resolves again for it), the default model's trained positions.
    let trained_positions = family.unwrap_or(ModelFamily::Qwen38_27b).trained_positions();
    let rope_scaling = s.model.rope_scaling.resolve(s.model.max_context, trained_positions).map_err(|e| {
        ConfigError(format!("`{} {}`: {e}", spelled("model", "max_context"), s.model.max_context))
    })?;
    derive_solo_width(&resolution, &spelled)?;
    // GitHub #456: the band and the route the card runs, whatever the fields
    // resolved to (`source::decide_by_card` decided them already; here a
    // named value the card or the build cannot run is refused).
    let prefill_attention = arch::prefill_attention(
        s.model.prefill_attention,
        arch::GivenBy::of(resolution.origin("model", "prefill_attention")),
        sources.card.as_ref(),
        &spelled("model", "prefill_attention"),
    )
    .map_err(ConfigError)?;
    let prefill_linear = arch::prefill_linear(
        s.model.prefill_linear,
        arch::GivenBy::of(resolution.origin("model", "prefill_linear")),
        sources.card.as_ref(),
        &spelled("model", "prefill_linear"),
    )
    .map_err(ConfigError)?;
    let exception_weights =
        arch::exception_weights(s.model.exception_weights, sources.card.as_ref(), &spelled("model", "exception_weights"))
            .map_err(ConfigError)?;

    let config = Config {
        model,
        model_named: s.model.id.is_some(),
        bind: s.server.bind.clone(),
        artifact: s.model.artifact.clone(),
        model_download: s.download.enabled,
        model_download_path: s.download.path.clone(),
        download_endpoint: s.download.endpoint.clone(),
        download_token: s.download.token.clone(),
        download_catalog,
        ngram_cache: ignis_core::ngram_cache::PersistenceOptions {
            enabled: s.ngram.persist,
            location: s.ngram.persist_path.clone(),
        },
        ngram_hot_bytes: s.ngram.hot_bytes,
        ngram_read_timeout_secs: s.ngram.read_timeout,
        kv_disk_bytes: s.kv_disk.bytes,
        kv_disk_restore_floor_tokens: s.kv_disk.restore_floor_tokens,
        kv_disk_location: s.kv_disk.path.clone(),
        enable_thinking: s.model.enable_thinking,
        reasoning_effort: s.model.reasoning_effort,
        thinking_budget: s.model.thinking_budget,
        describe_schema: s.model.describe_schema,
        tool_arguments: s.model.tool_arguments,
        loop_guard: crate::loop_guard::LoopGuardParams {
            mode: s.model.loop_guard,
            ratio_permille: s.model.loop_guard_ratio,
            window_chars: s.model.loop_guard_window,
            normalize: s.model.loop_guard_normalize,
            raw_gate_permille: s.model.loop_guard_raw_gate,
            clean_permille: s.model.loop_guard_clean,
            margin_chars: s.model.loop_guard_margin,
            retries: s.model.loop_guard_retries,
            persist_checks: s.model.loop_guard_persist,
            min_kept_chars: s.model.loop_guard_min_kept,
            holdback_chars: s.model.loop_guard_holdback,
            check_every_chars: s.model.loop_guard_check_every,
            snap_chars: s.model.loop_guard_snap,
            min_continuation_tokens: s.model.loop_guard_min_continuation,
            submit_wait_secs: s.model.loop_guard_submit_wait,
            repeat_min_chars: s.model.loop_guard_repeat_min,
            repeat_max_chars: s.model.loop_guard_repeat_max,
            repeat_copies: s.model.loop_guard_repeat_copies,
            repeat_varying: s.model.loop_guard_repeat_varying,
            nudge: s.model.loop_guard_nudge.clone(),
            nudge_again: s.model.loop_guard_nudge_again.clone(),
        },
        prefill_chunk: s.model.prefill_chunk,
        prefill_chunk_solo: s.model.prefill_chunk_solo,
        prefill_chunk_solo_wait: s.model.prefill_chunk_solo_wait,
        prefill_solo_wait_ms: s.model.prefill_solo_wait_ms,
        decode_share_percent: s.model.decode_share,
        overtake_share_percent: s.model.overtake_share,
        overtake_max_passes: s.model.overtake_max_passes,
        decision_temperature_milli: s.model.decision_temperature,
        point_head_cells: s.model.point_head_cells,
        box_head_cells: s.model.box_head_cells,
        point_enlarge_cells: s.model.point_enlarge_cells,
        max_context: s.model.max_context,
        default_max_tokens: s.model.default_max_tokens,
        kv_format: s.model.kv_format,
        kv_pool: s.vram.kv_pool_bytes,
        vram,
        allow_expert_cache_below_floor: s.vram.allow_expert_cache_below_floor,
        expert_cache_floor_bytes: s.vram.expert_cache_floor_bytes,
        expert_split,
        expert_rebalance: s.vram.expert_rebalance.then_some(ignis_core::residency::ExpertRebalance {
            period_rounds: s.vram.expert_rebalance_rounds,
            extent_bytes: s.vram.expert_extent_bytes,
            ratio_permille: s.vram.expert_rebalance_ratio,
            min_gain_permille: s.vram.expert_rebalance_min_gain,
        }),
        expert_lend: s.vram.expert_lend.then_some(ignis_core::residency::ExpertLend {
            after_rounds: s.vram.expert_lend_after_rounds,
            extent_bytes: s.vram.expert_extent_bytes,
        }),
        host_pool_bytes: s.reuse.kv_host_pool_bytes,
        host_margin_bytes: s.model.host_margin_bytes,
        grammar: ignis_grammar::GrammarLimits {
            max_pattern_states: s.model.grammar_max_pattern_states as usize,
            max_depth: s.model.grammar_max_depth as usize,
            max_ref_chain: s.model.grammar_max_ref_chain as usize,
            // 1..=255 by its rule.
            max_whitespace: s.model.grammar_max_whitespace as u8,
            cache_bytes: usize::try_from(s.model.grammar_cache_bytes).unwrap_or(usize::MAX),
        },
        prompt_reuse,
        // A profile's device slots serve prompt reuse (`rtx-24gb`'s, GitHub
        // #508): with it off they are not reserved; a count the operator
        // names still shares heads between live siblings.
        retained_device_slots: match s.reuse.retained_device {
            Some(slots) if prompt_reuse || !resolution.adapts("reuse", "retained_device") => slots,
            _ if prompt_reuse => DEFAULT_RETAINED_DEVICE_SLOTS,
            _ => 0,
        },
        // The 27B's default, two per decode lane, from the lanes as named;
        // Flash-Next's own replaces it at load (`EngineShape::for_family`,
        // which asks the same function).
        retained_host_slots: s.reuse.retained_host.unwrap_or(if prompt_reuse {
            ModelFamily::Qwen38_27b.default_retained_host_slots(s.spec.decode_lanes.unwrap_or(0))
        } else {
            0
        }),
        retained_host_named: s.reuse.retained_host.is_some(),
        retained_interactive_ttl_secs: s.reuse.retained_interactive_ttl,
        instruction_policy: InstructionPolicy {
            system: s.server.system_message_policy,
            developer: s.server.developer_message_policy,
        },
        speculation,
        speculation_off,
        draft_rows: s.spec.draft_rows,
        draft_column_cost: s.spec.draft_column_cost,
        draft_step_cost: s.spec.draft_step_cost,
        draft_wide_round_cost: s.spec.draft_wide_round_cost,
        draft_wide_row_cost: s.spec.draft_wide_row_cost,
        draft_launch_rows: s.spec.draft_launch_rows,
        draft_length_rows: s.spec.draft_length_rows,
        draft_round_costs: s.spec.draft_round_costs,
        draft_vocab: s.spec.draft_vocab,
        dense_six_bit: s.model.dense_six_bit,
        locate: locate_settings(&s.model),
        decode_lanes: s.spec.decode_lanes,
        vision,
        rope_scaling,
        prefill_attention,
        prefill_linear,
        exception_weights,
        prefill_dense_activations: s.model.prefill_dense_activations,
        prefill_dense_format: s.model.prefill_dense_format,
        prefill_hc_activations: s.model.prefill_hc_activations,
        prefill_attention_pairs: s.model.prefill_attention_pairs,
        media,
        request_timeout_secs: s.server.request_timeout,
        stream_timeout_secs: s.server.stream_timeout,
        timeout_reply: s.server.timeout_reply,
        switch_drain_timeout_secs: s.switch.drain_timeout,
        idle_unload_secs: s.model.idle_unload,
        socket_idle_close_secs: s.server.socket_idle_close,
        allow_model_switch: s.switch.allow_implicit,
        known_models: s.switch.known_models.clone(),
        ui: s.server.ui,
        metrics,
        metrics_bind_named,
        api_key,
        expose: s.server.expose,
        basis: Basis(Arc::new(BasisInner { sources: sources.clone(), resolution: resolution.clone(), family })),
    };
    Ok((config, dropped))
}

/// Say where the configuration came from (spec config-v2/02 AC 12):
/// `ignis.config.source`, naming `explicit` (the path `--config` /
/// `IGNIS_CONFIG` gave), `discovered` (the conventional path it was found
/// at) or `none`, with the profile in use. `main` logs it before the model
/// load begins, so it is there even when the load then fails — "why is this
/// value what it is" is answered by the first lines of the log.
pub fn log_source(config: &Config) {
    let sources = config.basis.sources();
    let path = sources.file_source.path().map(|path| path.display().to_string());
    tracing::info!(
        name: "ignis.config.source",
        source = sources.file_source.kind(),
        path = path.as_deref().unwrap_or("none"),
        profile = %sources.profile_name,
        profile_by = if sources.profile_auto { "auto" } else { "named" },
        card_total_bytes = config.card_total_bytes(),
        "configuration source"
    );
}

/// The values [`fit_family`] may change: the served id, the speculation a
/// switch drops, and the list of what it dropped.
struct FamilyFit<'a> {
    model: &'a mut String,
    speculation: &'a mut Option<Speculation>,
    dropped: &'a mut Vec<String>,
}

/// The `model.locate_*` fields as resolved (GitHub #1012): the cuts in
/// billionths, as [`kind::Probability`] keeps them; `None` each keeps the
/// loaded file's calibrated value.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LocateFields {
    pub log_cut: Option<u32>,
    pub folded_log_cut: Option<u32>,
    pub records_cut: Option<u32>,
    pub log_lines: Option<u32>,
    pub folded_log_lines: Option<u32>,
    pub records_count: Option<u32>,
}

impl LocateFields {
    /// As a load's calibration reads them.
    pub fn settings(&self) -> ignis_core::locate::LocateSettings {
        let cut = |billionths: Option<u32>| billionths.map(|cut| f64::from(cut) / f64::from(kind::Probability::ONE));
        ignis_core::locate::LocateSettings {
            log_cut: cut(self.log_cut),
            folded_log_cut: cut(self.folded_log_cut),
            records_cut: cut(self.records_cut),
            log_lines: self.log_lines,
            folded_log_lines: self.folded_log_lines,
            records_count: self.records_count,
        }
    }
}

/// The load's `model.locate_*` fields (GitHub #1012).
fn locate_settings(model: &schema::ModelGroup) -> LocateFields {
    LocateFields {
        log_cut: model.locate_log_cut,
        folded_log_cut: model.locate_folded_log_cut,
        records_cut: model.locate_records_cut,
        log_lines: model.locate_log_lines,
        folded_log_lines: model.locate_folded_log_lines,
        records_count: model.locate_records_count,
    }
}

/// The solo width against the prefill chunk and the context (GitHub #489): a
/// width is refused, never clamped, when the operator named both it and a
/// prefill chunk wider than it -- the error names both -- or when it is wider
/// than one sequence. Below a chunk a profile or the default gave, as below
/// Flash-Next's 8,192 for a width named for every model, it follows the
/// chunk, and the load's `ignis.runtime.prefill_chunk_solo` line says so
/// (`EngineShape::solo_width`). `auto` refuses nothing: it is resolved at
/// load.
fn derive_solo_width(resolution: &Resolution, spelled: &impl Fn(&str, &str) -> String) -> Result<(), ConfigError> {
    let model = &resolution.settings.model;
    let SoloWidth::Tokens(solo) = model.prefill_chunk_solo else {
        return Ok(());
    };
    let named = |name| resolution.explicit("model", name);
    if solo < model.prefill_chunk && named("prefill_chunk") && named("prefill_chunk_solo") {
        return Err(ConfigError(format!(
            "`{} {solo}` is narrower than `{} {}`: the solo width is the prefill chunk while no lane decodes, at least \
             the one while a lane does; name a wider one, or leave it `auto`",
            spelled("model", "prefill_chunk_solo"),
            spelled("model", "prefill_chunk"),
            model.prefill_chunk
        )));
    }
    if solo > model.max_context {
        return Err(ConfigError(format!(
            "`{} {solo}` exceeds `{} {}`: a chunk is never wider than one sequence",
            spelled("model", "prefill_chunk_solo"),
            spelled("model", "max_context"),
            model.max_context
        )));
    }
    Ok(())
}

/// The VRAM budget's mode (GitHub #210, ADR 0030): `--vram-headroom-bytes`
/// derives it, `--vram-budget-bytes` names it, `--vram-allow-oversubscription`
/// accepts a named one above free memory.
///
/// A headroom and a budget are two answers to one question, so both named
/// by the operator — from any mix of flags, env and file — is refused rather
/// than one silently winning. A profile's value is a default: an operator's
/// headroom wins over a profile's budget, and an operator's budget over a
/// profile's headroom. Oversubscription without a budget is refused too: a
/// derived budget is below free memory by construction.
fn derive_vram(resolution: &Resolution, spelled: &impl Fn(&str, &str) -> String) -> Result<VramMode, ConfigError> {
    let s = &resolution.settings.vram;
    let headroom_named = resolution.explicit("vram", "headroom_bytes");
    let budget_named = resolution.explicit("vram", "budget_bytes");
    if headroom_named && budget_named {
        return Err(ConfigError(format!(
            "`{}` and `{}` are mutually exclusive: a headroom derives the VRAM budget, a budget names it",
            spelled("vram", "headroom_bytes"),
            spelled("vram", "budget_bytes")
        )));
    }
    let budget = s.budget_bytes.filter(|_| !headroom_named);
    match budget {
        None => {
            if s.allow_oversubscription {
                return Err(ConfigError(format!(
                    "`{}` requires `--vram-budget-bytes` (a budget derived from free memory never exceeds it)",
                    spelled("vram", "allow_oversubscription")
                )));
            }
            Ok(VramMode::Derived { headroom_bytes: s.headroom_bytes })
        }
        Some(budget_bytes) => Ok(VramMode::Explicit { budget_bytes, allow_oversubscription: s.allow_oversubscription }),
    }
}

/// The expert cache's split (GitHub #857, ADR 0055): one field decides it.
/// The pinned hot set's bytes and the LRU's both written by the operator are
/// refused; the one the operator wrote beats the profile's other; between a
/// profile's two, the LRU's, which a profile names only for the model it
/// splits that way. Neither: the pinned hot set's bytes, 0 by default, the
/// whole cache the LRU. A pinned hot set's 0 written is its default, as a
/// written headroom at its default is beside a budget: it names nothing, so
/// a file `config generate` wrote, which writes it beside the LRU's bytes,
/// reads back the split that ran.
fn derive_expert_split(
    resolution: &Resolution,
    spelled: &impl Fn(&str, &str) -> String,
) -> Result<ignis_core::residency::ExpertSplit, ConfigError> {
    use ignis_core::residency::ExpertSplit;
    let s = &resolution.settings.vram;
    let pin_named = resolution.explicit("vram", "pinned_expert_bytes");
    let lru_named = !resolution.adapts("vram", "expert_lru_bytes") && s.expert_lru_bytes.is_some();
    if pin_named && lru_named {
        return Err(ConfigError(format!(
            "`{}` and `{}` are mutually exclusive: one decides the expert cache's split, the fixed part's bytes or the LRU's",
            spelled("vram", "pinned_expert_bytes"),
            spelled("vram", "expert_lru_bytes")
        )));
    }
    Ok(match s.expert_lru_bytes.filter(|_| !pin_named) {
        Some(lru_bytes) => ExpertSplit::Lru(lru_bytes),
        None => ExpertSplit::Fixed(s.pinned_expert_bytes),
    })
}

/// `--download-endpoint` and `--download-catalog` (spec model-download/02):
/// the endpoint must be an http(s) URL, refused here rather than at the
/// first fetch; the catalog's path is returned resolved.
///
/// A relative catalog path is the config file's word about a file beside
/// it, so it is read from that file's directory — a config file and its
/// catalog are copied between machines together. One named by a flag or an
/// env var is the shell's, and stays relative to the working directory. The
/// settings keep the path as written, so `config print` and a written-back
/// file never turn it into another machine's absolute path.
fn derive_download(
    sources: &Sources,
    resolution: &Resolution,
    spelled: &impl Fn(&str, &str) -> String,
) -> Result<Option<PathBuf>, ConfigError> {
    let s = &resolution.settings.download;
    // The endpoint is a visible field: it reaches `GET /v1/config`, `config
    // print`, logs and errors, so a credential, a query or a fragment in it
    // is refused, and the refusal never echoes the URL it refuses.
    let endpoint = reqwest::Url::parse(&s.endpoint).ok();
    if !endpoint.as_ref().is_some_and(|url| matches!(url.scheme(), "http" | "https") && url.has_host()) {
        return Err(ConfigError(format!(
            "`{}` must be an http(s) URL, such as the default {DEFAULT_DOWNLOAD_ENDPOINT}",
            spelled("download", "endpoint")
        )));
    }
    if endpoint.is_some_and(|url| !url.username().is_empty() || url.password().is_some() || url.query().is_some() || url.fragment().is_some()) {
        return Err(ConfigError(format!(
            "`{}` must not carry a username, password, query or fragment: it is shown by `config print` and `GET /v1/config`; the token goes in `{}`",
            spelled("download", "endpoint"),
            spelled("download", "token")
        )));
    }
    let from_file = resolution
        .origin("download", "catalog")
        .is_some_and(|origin| matches!(origin.source, source::Source::File | source::Source::Profile));
    Ok(s.catalog.as_ref().map(|path| match sources.file_source.path().and_then(std::path::Path::parent) {
        Some(dir) if from_file && path.is_relative() => dir.join(path),
        _ => path.clone(),
    }))
}

/// `speech.model` and `speech.compat_names` against the ids the server
/// serves (spec speech/02), at start and on every `PATCH /v1/config`: a
/// model that is a text or image model (a built-in entry of another kind, or
/// a model family's id) is refused, since it would be listed and served as
/// speech; a compat name equal to a served id is refused, since a request
/// naming it would be two models' at once. The ids it knows here are the
/// built-in catalog's, the model families' own, the start model's and the
/// speech model's; an operator catalog's are checked where it is read
/// (`speech::check_names`: at start, and by the `PATCH`).
fn derive_speech(resolution: &Resolution, spelled: &impl Fn(&str, &str) -> String) -> Result<(), ConfigError> {
    let s = &resolution.settings;
    let speech_id = match s.speech.model.as_str() {
        "auto" => Some(AUTO_SPEECH_MODEL_ID),
        "off" => None,
        id => Some(id),
    };
    if let Some(id) = speech_id {
        let other_kind = crate::download::Catalog::built_in().entry(id).is_some_and(|entry| !entry.is_speech())
            || ModelFamily::of_model_id(id).is_some_and(|family| family.kind() != ignis_core::compute::ModelKind::Speech);
        if other_kind {
            return Err(ConfigError(format!(
                "`{}` names `{id}`, which is not a speech model: name a speech entry of the catalog, `auto` or `off`",
                spelled("speech", "model")
            )));
        }
    }
    for name in &s.speech.compat_names {
        let served = crate::download::Catalog::built_in().ids().contains(&name.as_str())
            || ModelFamily::of_model_id(name).is_some()
            || s.model.id.as_deref() == Some(name.as_str())
            || speech_id == Some(name.as_str());
        if served {
            return Err(ConfigError(format!(
                "`{}` names `{name}`, which is a served model id: a compat name is for a name no served model has",
                spelled("speech", "compat_names")
            )));
        }
    }
    Ok(())
}

/// `diarizer.model` against the ids the server knows (spec speech/08, Q118),
/// at start and on every `PATCH /v1/config`, as `speech.model` is: an id of a
/// built-in entry or a model family that is not a diarizer is refused. An
/// operator catalog's entries are checked where it is read
/// (`speech::check_diarizer_name`).
fn derive_diarizer(resolution: &Resolution, spelled: &impl Fn(&str, &str) -> String) -> Result<(), ConfigError> {
    let id = match resolution.settings.diarizer.model.as_str() {
        "auto" | "off" => return Ok(()),
        id => id,
    };
    let other_kind = crate::download::Catalog::built_in().entry(id).is_some_and(|entry| !entry.is_diarizer())
        || ModelFamily::of_model_id(id).is_some_and(|family| family.kind() != ignis_core::compute::ModelKind::Diarizer);
    if other_kind {
        return Err(ConfigError(format!(
            "`{}` names `{id}`, which is not a diarizer: name a diarizer entry of the catalog, `auto` or `off`",
            spelled("diarizer", "model")
        )));
    }
    Ok(())
}

/// `--spec-backend`, `--spec-draft-tokens` and `--spec-draft-head` (P5-02,
/// GitHub #150, #307). No backend means off. GitHub #729: a draft setting
/// counts only where the speculation that reads it runs, so under `off`, with
/// no backend, and (DFlash2's own) beside an MTP head, each is ignored rather
/// than refused. `dflash2` requires its window — there is no default to
/// guess — while `mtp` has a measured one. The MTP head proposes from its
/// own logits: there is no second head to choose. GitHub #576 (ADR 0090):
/// `--spec-draft-rule` and the drafter's two settings ride the speculation
/// the same way; Flash-Next ignores them by their scope before this runs,
/// and Qwen4-35B-A3B's MTP head reads them on its draft vocabulary (#976) ([`field::FieldMeta::is_draft_setting`]).
///
/// GitHub #623: `mtp` on the 27B (`family`) takes its own default window,
/// and a window of 0 there is a load with no speculation, the one `off`
/// makes. What else only the family decides -- Flash-Next's head refusing 0
/// -- is [`fit_family`]'s, which runs only for the artifact that loads.
/// Every `spec.` field that shapes a draft beside the backend: the window,
/// the drafter's head, and DFlash2's own -- its draft rule and its drafter's
/// sampling (GitHub #576), the shape rule's thresholds (GitHub #689) and the
/// shape policy's three (GitHub #690). What a switch drops with a backend its
/// model does not draft with; with Flash-Next's draft rows, the draft
/// settings a load whose drafter does not read them ignores (GitHub #729,
/// [`field::FieldMeta::is_draft_setting`]).
pub(crate) const DRAFT_FIELDS: [&str; 10] = [
    "draft_tokens",
    "draft_head",
    "draft_rule",
    "drafter_temperature_factor",
    "drafter_top_p",
    "shape_enter_accepted",
    "shape_stay_accepted",
    "shape_policy",
    "shape_estimate_rounds",
    "shape_period_ratios",
];

/// The `vram.` fields of the expert cache's levers (GitHub #783, #784), its
/// floor and split (GitHub #329 item 12, #857) and the context priority
/// (#861): what only a load whose experts stream runs, and what the 27B
/// and a load whose cache holds every expert ignore, neither refused nor
/// dropped ([`field::FieldMeta::is_expert_cache_lever`]).
pub(crate) const EXPERT_CACHE_LEVERS: [&str; 12] = [
    "expert_rebalance",
    "expert_rebalance_rounds",
    "expert_extent_bytes",
    "expert_rebalance_ratio",
    "expert_rebalance_min_gain",
    "expert_lend",
    "expert_lend_after_rounds",
    "allow_expert_cache_below_floor",
    "expert_cache_floor_bytes",
    "pinned_expert_bytes",
    "expert_lru_bytes",
    "context_priority",
];

/// GitHub #733: the window an unscoped backend takes where `resolution`,
/// for `family` or for none, resolved none: the one the resolution of the
/// model that drafts with it gives, where that resolution ends at the same
/// backend. DFlash2 is the 27B's alone, so `--spec-backend dflash2` takes
/// the window a profile gives the 27B (`spec.qwen38.draft_tokens`) before
/// the family is known and on Flash-Next, where `fit_family` then drops or
/// refuses the backend as it does beside a named window. `None` where the
/// family drafts with the backend itself, its own resolution deciding; for a
/// backend named for this family alone (`--qwen38flashnext-spec-backend
/// dflash2`), which is not the 27B's; and for an MTP head, which has a
/// default window of its own.
fn drafters_window(
    sources: &Sources,
    resolution: &Resolution,
    family: Option<ModelFamily>,
    fit: Fit,
) -> Result<Option<u32>, ConfigError> {
    let s = &resolution.settings.spec;
    let Some(backend) = s.backend.and_then(SpecChoice::backend) else {
        return Ok(None);
    };
    let scoped = resolution.origin("spec", "backend").is_some_and(|origin| origin.scoped);
    if backend == SpeculativeBackend::Mtp
        || scoped
        || s.draft_tokens.is_some()
        || family.is_some_and(|family| family.drafts_with(backend))
    {
        return Ok(None);
    }
    for drafter in field::FAMILIES.into_iter().filter(|drafter| drafter.drafts_with(backend)) {
        let theirs = source::resolve_settings(sources, Some(drafter), fit)?.settings.spec;
        if theirs.backend.and_then(SpecChoice::backend) == Some(backend) && theirs.draft_tokens.is_some() {
            return Ok(theirs.draft_tokens);
        }
    }
    Ok(None)
}

fn derive_speculation(
    resolution: &Resolution,
    family: Option<ModelFamily>,
    spelled: &impl Fn(&str, &str) -> String,
    drafters: Option<u32>,
) -> Result<(Option<Speculation>, bool), ConfigError> {
    let s = &resolution.settings.spec;
    // GitHub #729: a draft setting counts only where its speculation runs;
    // under `off`, and with no backend, which reads as `off`, every one is
    // ignored, whoever named it.
    let backend = match s.backend {
        Some(SpecChoice::Off) => return Ok((None, true)),
        None => return Ok((None, false)),
        Some(SpecChoice::Backend(backend)) => backend,
    };
    // GitHub #623: the 27B's MTP window is the operator's, or a profile's that
    // chose MTP too; the window a profile gives beside its own DFlash2
    // is that drafter's, not the head's. GitHub #815: and Qwen4-35B-A3B's
    // DFlash2 window, beside the head its profile chose.
    let the_27bs_mtp = the_27bs_mtp(family, Some(backend));
    let second = second_drafter(family, backend);
    let window = s.draft_tokens.filter(|_| !second || mtp_takes_window(resolution));
    let tokens = match window {
        Some(tokens) => tokens,
        None if the_27bs_mtp => QWEN38_MTP_DEFAULT_DRAFT_TOKENS,
        // GitHub #307: Flash-Next's head has a measured default window.
        None if backend == SpeculativeBackend::Mtp => FLASH_NEXT_DEFAULT_DRAFT_TOKENS,
        // GitHub #815: Qwen4-35B-A3B's drafter has no window but one named for it.
        None if second => {
            return Err(ConfigError(format!(
                "`{} {}` on {}: name its window, `{} N` (N from 1 to the drafts its drafter proposes a round){}",
                spelled("spec", "backend"),
                backend.as_str(),
                family.map_or("this model", ModelFamily::name),
                family.map_or_else(
                    || "--spec-draft-tokens".to_owned(),
                    |family| schema::field("spec", "draft_tokens").expect("declared").scoped_flag(family)
                ),
                s.draft_tokens.map_or_else(String::new, |tokens| format!(
                    ": `{} {tokens}` is the window of the drafter its profile chose",
                    spelled("spec", "draft_tokens")
                ))
            )));
        }
        // GitHub #733: DFlash2's, the window of the model that drafts with it.
        None => drafters.ok_or_else(|| {
            ConfigError(format!(
                "`{} {}` requires `--spec-draft-tokens N` (N in 1..={})",
                spelled("spec", "backend"),
                backend.as_str(),
                backend.max_draft_tokens()
            ))
        })?,
    };
    // GitHub #623: a window of 0 is the 27B's MTP head drafting nothing, a
    // load with no speculation (`fit_family` refuses it on Flash-Next's
    // head). DFlash2 drafts 1 to its cap a round on every model (GitHub
    // #685: each range is the drafter's own).
    if tokens == 0 {
        if backend != SpeculativeBackend::Mtp {
            return Err(ConfigError(format!(
                "`{} 0`: `--spec-backend {}` drafts 1..={} tokens a round (a window of 0 is the 27B's \
                 MTP head's, which then loads no speculation)",
                spelled("spec", "draft_tokens"),
                backend.as_str(),
                backend.max_draft_tokens()
            )));
        }
        return Ok((None, true));
    }
    // GitHub #685: a window inside the field's bound (the widest any drafter
    // takes) but past this drafter's own cap, refused naming the drafter and
    // its range (from 0 on the 27B's MTP head, a load with no speculation).
    let speculation = Speculation::new(backend, tokens).map_err(|_| {
        ConfigError(format!(
            "`{} {tokens}`: `{} {}` drafts {}..={} tokens a round",
            spelled("spec", "draft_tokens"),
            spelled("spec", "backend"),
            backend.as_str(),
            u32::from(!the_27bs_mtp),
            backend.max_draft_tokens()
        ))
    })?;
    // GitHub #729: an MTP head drafts with none of DFlash2's own settings
    // (the shortlist head, the draft rule and the drafter's sampling, the
    // shape rule, the shape policy's three): beside `mtp` each is ignored, at
    // any value, and the head drafts the fixed draft from its own logits.
    // GitHub #815: so does Qwen4-35B-A3B's DFlash2 drafter, those settings
    // being the 27B's alone: a lane that samples verifies its fixed draft.
    // GitHub #976: Qwen4-35B-A3B's head reads the draft rule and the drafter's
    // sampling, on the draft vocabulary it draws from.
    let drafter = DrafterSampling {
        temperature_factor_milli: s.drafter_temperature_factor,
        top_p_milli: s.drafter_top_p,
    };
    if backend == SpeculativeBackend::Mtp && family == Some(ModelFamily::Qwen4_35bA3b) && s.draft_vocab {
        return Ok((Some(speculation.with_draft_rule(s.draft_rule, drafter)), false));
    }
    if backend == SpeculativeBackend::Mtp || family.is_some_and(ModelFamily::runs_flash_next) {
        return Ok((Some(speculation.with_draft_rule(DraftRule::Fixed, DrafterSampling::default())), false));
    }
    // ADR 0063: `auto` resolves here, where the load's speculation is
    // built, as `auto` rope scaling does: to the full head.
    let head = s.draft_head.map_or(ProposalHead::Full, |setting| setting.resolve());
    // GitHub #689: the shape rule's thresholds, each in its field's range. On
    // a load of two round shapes a stay threshold past the window could never
    // keep a lane at the extended shape, refused naming the field and the
    // window; every other load never reads them.
    let shape_rule = ignis_core::ShapeRule::new(s.shape_enter_accepted, s.shape_stay_accepted).map_err(ConfigError)?;
    let speculation = speculation.with_shape_rule(shape_rule).map_err(|_| {
        ConfigError(format!(
            "`{} {}`: an extended round of `{} {tokens}` takes at most {tokens} drafts, so no lane would stay at the \
             extended shape (1..={tokens})",
            spelled("spec", "shape_stay_accepted"),
            s.shape_stay_accepted,
            spelled("spec", "draft_tokens"),
        ))
    })?;
    // GitHub #690: the shape policy, its estimate window and its period
    // ratios, each in its field's range; every load without an extended shape
    // never reads them.
    let estimate = ignis_core::ShapeEstimate::new(s.shape_estimate_rounds, s.shape_period_ratios).map_err(ConfigError)?;
    let speculation = speculation.with_shape_policy(s.shape_policy, estimate);
    Ok((Some(speculation.with_proposal_head(head).with_draft_rule(s.draft_rule, drafter)), false))
}

/// Whether the 27B's MTP load takes the window `resolution` resolved
/// (GitHub #623), or Qwen4-35B-A3B's DFlash2 load (GitHub #815,
/// [`second_drafter`]): one the operator named, or a profile's when the
/// profile chose the backend too. A profile's window beside a backend the operator
/// named is the profile's own drafter's, and the load takes the head's
/// default.
fn mtp_takes_window(resolution: &Resolution) -> bool {
    let source = |name: &str| resolution.origin("spec", name).map(|origin| origin.source);
    match source("draft_tokens") {
        Some(source::Source::Profile) => source("backend") == Some(source::Source::Profile),
        Some(given) => given.explicit(),
        None => false,
    }
}

/// A decimal field's value as its flag would spell it (thousandths to `0.9`):
/// what an error and the load's log write.
pub(crate) fn decimal_text(thousandths: u32) -> String {
    (f64::from(thousandths) / 1000.0).to_string()
}

/// GitHub #690: the shape policy's cost table as its flag would spell it
/// (GitHub #715: its seven rows, `1.128/1.159,1.29/...`).
pub(crate) fn ratios_text(table: ignis_core::PeriodTable) -> String {
    table.rows().iter().map(|row| row.iter().map(|&milli| decimal_text(milli)).collect::<Vec<_>>().join(",")).collect::<Vec<_>>().join("/")
}

/// GitHub #720: `spec.shape_period_ratios` as its flag would spell it:
/// `auto`, the four-value form's four ratios, or the table's rows.
pub(crate) fn setting_text(setting: ignis_core::PeriodTableSetting) -> String {
    match setting {
        ignis_core::PeriodTableSetting::Auto => "auto".to_owned(),
        ignis_core::PeriodTableSetting::Uniform(uniform) => uniform.map(decimal_text).join(","),
        ignis_core::PeriodTableSetting::Table(table) => ratios_text(table),
    }
}

/// `--vision-enabled`, `--vision-max-tokens`,
/// `--vision-embedding-pool-mib` and `--vision-residency` (GitHub #177,
/// #243, #414). Vision is off unless asked for; none of the other three has
/// anything to size or place with it off, so naming one is refused rather
/// than ignored ([`refuse_without_vision`], GitHub #557: unless it is named
/// for every model and another model's vision is on). With vision on, the
/// envelope
/// defaults to [`DEFAULT_VISION_MAX_TOKENS`] and the pool to one
/// envelope-wide embedding — exactly what GitHub #177 always reserved, so a
/// load that says nothing does not move the VRAM plan. The pool's floor is
/// the leaf's: a pool below one envelope-wide embedding is raised there
/// rather than refused here.
fn derive_vision(
    resolution: &Resolution,
    sources: &Sources,
    family: Option<ModelFamily>,
    spelled: &impl Fn(&str, &str) -> String,
) -> Result<Option<Vision>, ConfigError> {
    let s = &resolution.settings.vision;
    if !s.enabled {
        for (name, value) in [
            ("max_tokens", resolution.explicit("vision", "max_tokens").then(|| s.max_tokens.to_string())),
            ("embedding_pool_mib", s.embedding_pool_mib.filter(|_| resolution.explicit("vision", "embedding_pool_mib")).map(|n| n.to_string())),
            ("residency", resolution.explicit("vision", "residency").then(|| s.residency.as_str().to_owned())),
        ] {
            if let Some(value) = value {
                refuse_without_vision(resolution, sources, family, ("vision", name), &value)?;
            }
        }
        return Ok(None);
    }
    let vision = Vision::new(s.max_tokens).map_err(|_| {
        ConfigError(format!(
            "`{}` must be in 1..={VISION_MAX_TOKENS_LIMIT}, got {}",
            spelled("vision", "max_tokens"),
            s.max_tokens
        ))
    })?;
    let vision = vision.with_residency(s.residency);
    Ok(Some(match s.embedding_pool_mib {
        Some(mib) => vision.with_pool_bytes(mib * 1024 * 1024),
        None => vision,
    }))
}

/// A vision or media knob (`group`, `name`) the operator named at `value`
/// (empty for a flag that takes none) for a load of `family` whose vision is
/// off (GitHub #177, #179, #557): refused rather than ignored unless it
/// reaches a model whose vision is on. One named for a model alone
/// (`--qwen38flashnext-vision-max-tokens`, `vision.qwen38flashnext.*`) is
/// that model's, so it is refused naming the model and how to turn its
/// vision on. One named for every model is refused only when no model that
/// takes images has vision on; otherwise it applies where vision is on --
/// under a built-in profile the 27B, and under `rtx5090` Qwen4-35B-A3B too --
/// and the start says so
/// ([`log_vision_options`]). A profile's own values are never named.
fn refuse_without_vision(
    resolution: &Resolution,
    sources: &Sources,
    family: Option<ModelFamily>,
    (group, name): (&str, &str),
    value: &str,
) -> Result<(), ConfigError> {
    let spelling = resolution.spelled(group, name);
    let shown = if value.is_empty() { format!("`{spelling}`") } else { format!("`{spelling} {value}`") };
    let scoped = resolution.origin(group, name).is_some_and(|origin| origin.scoped);
    match family.filter(|_| scoped) {
        Some(family) => Err(ConfigError(format!(
            "{shown} requires vision on for {} (`--vision-enabled`, or `{}` for it alone): its vision is off",
            family.name(),
            schema::field("vision", "enabled").expect("declared").scoped_flag(family)
        ))),
        None if !vision_on_for_a_model(sources) => {
            Err(ConfigError(format!("{shown} requires `--vision-enabled` (vision is off without it)")))
        }
        None => Ok(()),
    }
}

/// Whether vision resolves on for a load of any model that takes it (GitHub
/// #557, ADR 0087): a built-in profile turns it on for the 27B (and
/// `rtx5090` for Qwen4-35B-A3B), so a vision or media knob named for every
/// model beside it -- which a resolution for Flash-Next, or for no family,
/// sees with vision off -- is theirs, not a mistake to refuse.
fn vision_on_for_a_model(sources: &Sources) -> bool {
    !vision_by_model(sources).0.is_empty()
}

/// The models that take images with vision on for `sources`, and those with
/// it off, in [`ModelFamily::WITH_VISION`]'s order.
fn vision_by_model(sources: &Sources) -> (Vec<ModelFamily>, Vec<ModelFamily>) {
    ModelFamily::WITH_VISION.iter().copied().partition(|family| {
        source::resolve_settings(sources, Some(*family), Fit::Switch).is_ok_and(|resolved| resolved.settings.vision.enabled)
    })
}

/// `--media-allow-private-network` and `--media-cache-mib` (GitHub #179).
/// Without vision there is no media to acquire, so turning the private
/// network on or sizing the cache is refused rather than ignored, as the
/// vision envelope is ([`refuse_without_vision`]).
fn derive_media(
    resolution: &Resolution,
    sources: &Sources,
    family: Option<ModelFamily>,
    vision: bool,
) -> Result<MediaOptions, ConfigError> {
    let s = &resolution.settings.media;
    if vision {
        return Ok(MediaOptions { allow_private_network: s.allow_private_network, cache_bytes: s.cache_mib << 20 });
    }
    for (name, value) in [
        ("allow_private_network", (s.allow_private_network && resolution.explicit("media", "allow_private_network")).then(String::new)),
        ("cache_mib", resolution.explicit("media", "cache_mib").then(|| s.cache_mib.to_string())),
    ] {
        if let Some(value) = value {
            refuse_without_vision(resolution, sources, family, ("media", name), &value)?;
        }
    }
    Ok(MediaOptions::default())
}

/// Say which models the vision and media knobs named for every model apply
/// to (GitHub #557): `ignis.config.vision_options`, naming the knobs as the
/// operator spelled them, the models with vision on (`applies_to`) and those
/// with it off (`vision_off`, `none` when every one has it on), which leave
/// them unused. Such a knob is taken when some model has vision on
/// ([`refuse_without_vision`]): under a built-in profile, which turns vision
/// on for the 27B (and `rtx5090` for Qwen4-35B-A3B) and not for Flash-Next,
/// a Flash-Next start says it applies to those.
/// Nothing is said when none is named; a knob named for one model is that
/// model's. `main` logs it beside [`log_source`], before the load begins.
pub fn log_vision_options(config: &Config) {
    let sources = config.basis.sources();
    let Ok(general) = source::resolve_settings(sources, None, Fit::Switch) else {
        return;
    };
    let options: Vec<String> = schema::all_fields()
        .filter(|meta| matches!(meta.group, "vision" | "media") && meta.name != "enabled")
        .filter(|meta| general.explicit(meta.group, meta.name))
        .map(|meta| general.spelled(meta.group, meta.name))
        .collect();
    if options.is_empty() {
        return;
    }
    let (on, off) = vision_by_model(sources);
    let ids = |families: &[ModelFamily]| match families {
        [] => "none".to_owned(),
        families => families.iter().map(|family| family.model_id()).collect::<Vec<_>>().join(","),
    };
    tracing::info!(
        name: "ignis.config.vision_options",
        options = %options.join(","),
        applies_to = %ids(&on),
        vision_off = %ids(&off),
        "vision and media options named for every model apply to the models with vision on"
    );
}

/// What an artifact's family decides about a config (spec flash-next/04),
/// once the per-field applicability has been applied by the resolver: the
/// id the load is served under, whether the named backend is one this family
/// drafts with, and — Flash-Next attends with its own QSA, not the GQA op —
/// the 27B's attention envelope (GitHub #228).
///
/// GitHub #623: what `mtp` takes differs by model, and a value named for the
/// model that loads is judged as it is named, on a switch as at start (a
/// bound, not a drop): Flash-Next's head drafts 1 to 7 tokens, so a window of
/// 0, the 27B's no-speculation load, is refused there (GitHub #729: DFlash2's
/// own settings beside either head are ignored, [`derive_speculation`]). It
/// takes vision as DFlash2's does (GitHub #624).
fn fit_family(
    fitted: FamilyFit<'_>,
    resolution: &Resolution,
    family: ModelFamily,
    fit: Fit,
    spelled: &impl Fn(&str, &str) -> String,
) -> Result<(), ConfigError> {
    let s = &resolution.settings;
    match &s.model.id {
        Some(id) if ModelFamily::of_model_id(id).is_some_and(|named| named != family) => {
            return Err(ConfigError(format!(
                "`{} {id}` names another model than the artifact's, which is {}",
                spelled("model", "id"),
                family.name()
            )));
        }
        Some(_) => {}
        None => *fitted.model = family.model_id().to_owned(),
    }
    if let Some(speculation) = fitted.speculation.filter(|s| !family.drafts_with(s.backend())) {
        if fit == Fit::Start {
            return Err(ConfigError(format!(
                "`{} {}`: {} {}",
                spelled("spec", "backend"),
                speculation.backend().as_str(),
                family.name(),
                drafts_with(family)
            )));
        }
        *fitted.speculation = None;
        fitted.dropped.push(schema::field("spec", "backend").expect("declared").flag());
        for name in DRAFT_FIELDS {
            if resolution.explicit("spec", name) {
                fitted.dropped.push(schema::field("spec", name).expect("declared").flag());
            }
        }
    }
    if s.spec.backend == Some(SpecChoice::Backend(SpeculativeBackend::Mtp)) {
        match family {
            family if family.runs_flash_next() && s.spec.draft_tokens == Some(0) => {
                return Err(ConfigError(format!(
                    "`{} 0`: {}'s MTP head drafts 1..={} tokens a round; a window of 0 is the \
                     27B's MTP load with no speculation (`{} 0` names it for the 27B alone)",
                    spelled("spec", "draft_tokens"),
                    family.name(),
                    SpeculativeBackend::Mtp.max_draft_tokens(),
                    schema::field("spec", "draft_tokens").expect("declared").scoped_flag(ModelFamily::Qwen38_27b)
                )));
            }
            _ => {}
        }
    }
    let (max_context, kv_format) = (s.model.max_context, s.model.kv_format);
    if family == ModelFamily::Qwen38_27b && max_context > kv_format.gqa_max_context() {
        return Err(ConfigError(format!(
            "`{} {max_context}`: the 27B's attention serves at most {} keys on `{}`",
            spelled("model", "max_context"),
            kv_format.gqa_max_context(),
            kv_format.as_str()
        )));
    }
    Ok(())
}

fn version_text() -> String {
    format!("ignis-server {}", env!("CARGO_PKG_VERSION"))
}

/// `--help`: how to run the server, and every field's flag, env var and
/// default, one line each, from the field table itself.
pub fn help_text() -> String {
    let mut text = format!(
        "ignis-server: the OpenAI-compatible HTTP entrypoint\n\
         \n\
         USAGE:\n    ignis-server [--config <path>] [--profile <name>] [FIELD FLAGS]\n\
         \x20   ignis-server help [--fields [--format text|json]]\n\
         \x20   ignis-server version\n\
         \x20   ignis-server config generate [--format json|yaml] [--out <path>] [--force] [--dry-run] [FIELD FLAGS]\n\
         \x20   ignis-server config print [--file <path>] [--format json|yaml] [FIELD FLAGS]\n\
         \x20   ignis-server config patch [--file <path>] [--out <path>] [FIELD FLAGS]\n\
         \x20   ignis-server model download [<id>...] [--all] [--out <dir>] [FIELD FLAGS]\n\
         \x20   ignis-server model list [--format text|json] [FIELD FLAGS]\n\
         \n\
         Every field has a flag (--<group>-<field>), an env var (IGNIS_<GROUP>_<FIELD>)\n\
         and a config-file key (<group>.<field>). Precedence, highest first: flag, env\n\
         var, config file, profile, built-in default; a field's qwen38 / qwen38flashnext /\n\
         qwen435ba3b value wins within each. `help --fields` prints every field in full.\n\
         \n\
         --profile defaults to `auto`: the built-in profile of the card's total memory\n\
         ({}); a card of no class is refused, naming --profile. A named profile\n\
         (or `none`) always wins.\n",
        profile::classes_text(),
    );
    for (group, fields) in schema::GROUPS {
        text.push_str(&format!("\n{}:\n", group.to_ascii_uppercase()));
        for meta in *fields {
            let default = cli::default_text(meta);
            text.push_str(&format!(
                "    {} <{}>  env: {}  (default: {default}{})\n        {}\n",
                meta.flag(),
                meta.kind,
                meta.env(),
                match meta.validator.describe() {
                    rule if rule.is_empty() => String::new(),
                    rule => format!("; {rule}"),
                },
                meta.summary()
            ));
        }
    }
    text.push_str("\n    -h, --help        print this help and exit\n    -V, --version     print the version and exit\n");
    text
}
