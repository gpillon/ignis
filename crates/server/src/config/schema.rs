//! Every configurable field, each declared once (ADR 0046, spec
//! config-v2/01).
//!
//! One [`config_group!`] invocation per group lists that group's fields; one
//! entry per field expands to both the struct field and its [`FieldMeta`] —
//! the flag, env var, file key, default, validator, applicability, the
//! `GET`/`PATCH /v1/config` attributes and the help text all come from that
//! one written entry, so none of them can drift from the others. One
//! invocation per group rather than per field because `macro_rules!` cannot
//! gather separate invocations into one table; inside it, a field is still
//! written exactly once.
//!
//! A field's entry reads:
//!
//! ```text
//! /// Operator-facing description (rustdoc and `help --fields` alike).
//! name: Kind = default, validator, applicability, [Attr, ...];
//! ```
//!
//! `Kind` is a [`FieldKind`] (`kind.rs`) — it decides the Rust type, the
//! grammar and the written form; the attributes ([`Attr`]) are all off
//! unless listed. The field's flag is `--<group>-<name>`, its env var
//! `IGNIS_<GROUP>_<NAME>`, its file key `<group>.<name>`.
//!
//! Names follow today's flags, with the group's own word dropped where it
//! would repeat (`--vram-headroom-bytes`, not `--vram-vram-headroom-bytes`;
//! `--reuse-prompt`, not `--reuse-prompt-reuse`).

use std::collections::BTreeMap;
use std::path::PathBuf;

use ignis_core::compute::ModelFamily;
use ignis_core::ngram_cache::CacheLocation;
use ignis_core::{DraftRule, ExceptionWeightsSetting, KvFormat, PrefillAttention, PrefillAttentionPairs, PrefillDenseFormat, PrefillDenseSwitch, PrefillHcActivations, PrefillLinear, RopeSetting};
use serde_json::{Map, Value};

use super::field::{Applicability, Attr, FieldMeta, Validator};
use super::kind::*;
use super::source::Resolver;
use super::ConfigError;
use crate::instruction::{DeveloperMessagePolicy, SystemMessagePolicy};
use crate::images::job::PngCompression;

/// Expand one group's field list into its settings struct, its `FIELDS`
/// table, and the resolve/render functions the rest of the module reads
/// them through. See the module doc for the entry syntax.
macro_rules! config_group {
    (
        $(#[doc = $gdoc:literal])*
        $Group:ident = $gname:literal {
            $(
                $(#[doc = $doc:literal])*
                $field:ident: $kind:ty = $default:expr, $validator:expr, $applies:expr $(, [$($attr:ident),* $(,)?])?;
            )*
        }
    ) => {
        $(#[doc = $gdoc])*
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct $Group {
            $(
                $(#[doc = $doc])*
                pub $field: <$kind as FieldKind>::Value,
            )*
        }

        impl Default for $Group {
            /// Every field at its hardcoded default.
            fn default() -> Self {
                Self { $( $field: $default, )* }
            }
        }

        impl $Group {
            /// The group's name, as the file key and the env var spell it.
            pub const NAME: &'static str = $gname;

            /// One entry per struct field, in declaration order.
            pub const FIELDS: &'static [FieldMeta] = &[
                $(
                    FieldMeta {
                        group: $gname,
                        name: stringify!($field),
                        kind: <$kind as FieldKind>::TAG,
                        nullable: <$kind as FieldKind>::NULLABLE,
                        default: || <$kind as FieldKind>::render(&$default),
                        file_text: <$kind as FieldKind>::file_text,
                        canonical: |raw| <$kind as FieldKind>::parse(raw).map(|value| <$kind as FieldKind>::render(&value)),
                        description: concat!($($doc, "\n",)*),
                        validator: $validator,
                        applies: $applies,
                        visible: Attr::listed(&[$($(Attr::$attr),*)?], Attr::Visible),
                        patchable: Attr::listed(&[$($(Attr::$attr),*)?], Attr::Patchable),
                        reload_required: Attr::listed(&[$($(Attr::$attr),*)?], Attr::ReloadRequired),
                        scoped: Attr::listed(&[$($(Attr::$attr),*)?], Attr::Scoped),
                        switch: <$kind as FieldKind>::SWITCH,
                        repeatable: <$kind as FieldKind>::REPEATABLE,
                    },
                )*
            ];

            /// The entry for the field called `name`.
            fn meta(name: &str) -> &'static FieldMeta {
                Self::FIELDS.iter().find(|meta| meta.name == name).expect("a field the macro declared")
            }

            /// Every field resolved through `resolver`'s sources, in
            /// declaration order (the first refusal wins, so it is the
            /// first field written here that is wrong).
            pub(super) fn resolve(resolver: &Resolver<'_>) -> Result<Self, ConfigError> {
                Ok(Self {
                    $( $field: resolver.field::<$kind>(Self::meta(stringify!($field)), $default)?, )*
                })
            }

            /// Every field as the file format writes it.
            pub fn render(&self) -> Map<String, Value> {
                let mut fields = Map::new();
                $( fields.insert(stringify!($field).to_owned(), <$kind as FieldKind>::render(&self.$field)); )*
                fields
            }
        }
    };
}

// The tests that pin the attributes' closed defaults declare throwaway
// groups with it, beside the fields they test.
#[cfg(test)]
pub(crate) use config_group;

/// Every group, in the order `help --fields`, a written file and the
/// resolver visit them: builds [`Settings`], [`GROUPS`] and their two
/// whole-config functions from one list, as `config_group!` does per field.
macro_rules! settings {
    ($( $(#[doc = $doc:literal])* $group:ident: $Group:ident, )*) => {
        /// The resolved value of every declared field, grouped as the config
        /// file nests them — spec config-v2/01's "resolved Config". What `GET
        /// /v1/config` shows (filtered to [`FieldMeta::visible`]), what
        /// `config generate` writes, and what [`super::Config`] is derived from.
        #[derive(Debug, Clone, PartialEq, Eq, Default)]
        pub struct Settings {
            $( $(#[doc = $doc])* pub $group: $Group, )*
        }

        /// Every group's name and field table, in declaration order.
        pub const GROUPS: &[(&str, &[FieldMeta])] = &[ $( ($Group::NAME, $Group::FIELDS), )* ];

        impl Settings {
            /// Every group resolved through `resolver`.
            pub(super) fn resolve(resolver: &Resolver<'_>) -> Result<Self, ConfigError> {
                Ok(Self { $( $group: $Group::resolve(resolver)?, )* })
            }

            /// Every field, nested by group, as the file format writes it.
            pub fn render(&self) -> Map<String, Value> {
                let mut groups = Map::new();
                $( groups.insert($Group::NAME.to_owned(), Value::Object(self.$group.render())); )*
                groups
            }
        }

        impl serde::Serialize for Settings {
            /// Nested by group, every field as the file format writes it.
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                serde::Serialize::serialize(&Value::Object(self.render()), serializer)
            }
        }

        impl<'de> serde::Deserialize<'de> for Settings {
            /// A whole config document, read as a file is — so an unknown
            /// field or a bad value is refused by name — over the hardcoded
            /// defaults.
            fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                let value = <Value as serde::Deserialize>::deserialize(deserializer)?;
                settings_from_document(&value).map_err(serde::de::Error::custom)
            }
        }

        $(
            impl serde::Serialize for $Group {
                /// Every field as the file format writes it.
                fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                    serde::Serialize::serialize(&Value::Object(self.render()), serializer)
                }
            }

            impl<'de> serde::Deserialize<'de> for $Group {
                /// The group's own section of a config document, read as
                /// [`Settings`] reads a whole one.
                fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                    let value = <Value as serde::Deserialize>::deserialize(deserializer)?;
                    let mut document = Map::new();
                    document.insert($Group::NAME.to_owned(), value);
                    settings_from_document(&Value::Object(document))
                        .map(|settings| settings.$group)
                        .map_err(serde::de::Error::custom)
                }
            }
        )*
    };
}

/// A config document read on its own over the hardcoded defaults: through
/// the file reader and the resolver, the one path every value takes, so a
/// group's `Deserialize` cannot read a field differently from a start. The
/// general values only — a family section waits for a family.
fn settings_from_document(value: &Value) -> Result<Settings, String> {
    let document = super::file::read_document(value, "the document").map_err(|e| e.0)?;
    let sources = super::source::Sources { file: document.values, ..Default::default() };
    super::source::resolve_settings(&sources, None, super::source::Fit::Start)
        .map(|resolution| resolution.settings)
        .map_err(|e| e.0)
}

/// Every field of every group, in declaration order.
pub fn all_fields() -> impl Iterator<Item = &'static FieldMeta> {
    GROUPS.iter().flat_map(|(_, fields)| fields.iter())
}

/// The field `<group>.<name>`, if one is declared.
pub fn field(group: &str, name: &str) -> Option<&'static FieldMeta> {
    all_fields().find(|meta| meta.group == group && meta.name == name)
}

const ALL: Applicability = Applicability::AllFamilies;
const QWEN38_ONLY: Applicability = Applicability::Only(&[ModelFamily::Qwen38_27b]);
/// The models whose lanes that sample may draw their drafts (ADR 0090): the 27B with its DFlash2,
/// Qwen4-35B-A3B with its MTP head (GitHub #976).
const DRAWN_DRAFT_MODELS: Applicability = Applicability::Only(&[ModelFamily::Qwen38_27b, ModelFamily::Qwen4_35bA3b]);
const QWEN4_ONLY: Applicability = Applicability::Only(&[ModelFamily::Qwen4_35bA3b]);
/// The models with routed experts and an n-gram table ([`ModelFamily::WITH_EXPERTS`]).
const EXPERT_MODELS: Applicability = Applicability::Only(ModelFamily::WITH_EXPERTS);
/// The models with a vision tower ([`ModelFamily::WITH_VISION`]).
const VISION_MODELS: Applicability = Applicability::Only(ModelFamily::WITH_VISION);
/// The models whose load adapts its context to the VRAM budget (ADR 0063):
/// the 27B, and the models with routed experts (#843).
const ADAPTING_MODELS: Applicability =
    Applicability::Only(&[ModelFamily::Qwen38_27b, ModelFamily::FlashNext, ModelFamily::Qwen4_35bA3b]);
const NEMOTRON_DIARIZATION_ONLY: Applicability = Applicability::Only(&[ModelFamily::Nemotron3Diarization]);
const NO_RULE: Validator = Validator::None;

const fn between(min: i64, max: i64) -> Validator {
    Validator::Range { min: Some(min), max: Some(max) }
}

const fn at_least(min: i64) -> Validator {
    Validator::Range { min: Some(min), max: None }
}

/// A decimal field's range, in its own units: `decimal(0.0, 4.0)`.
const fn decimal(min: f64, max: f64) -> Validator {
    Validator::DecimalRange { min: (min * 1000.0) as i64, max: (max * 1000.0) as i64 }
}

config_group! {
    /// The HTTP server itself: where it listens, who may call it, what else
    /// it serves beside `/v1`.
    ServerGroup = "server" {
        /// The API's listen address (host:port). Localhost on the OpenAI port
        /// by default; never changed at runtime — a rebind is a restart.
        bind: Text = super::DEFAULT_BIND.to_owned(), NO_RULE, ALL, [Visible];
        /// The key every `/v1` request must present as `Authorization: Bearer
        /// <key>`; `auto` generates one at start and prints it (the only time
        /// a key is printed). Unset keeps the API open, as it has always been
        /// on localhost. Never shown by `GET /v1/config`.
        api_key: Opt<ApiKeyKind> = None, NO_RULE, ALL;
        /// Expose the server beyond its bind address: `cloudflare-quick` opens
        /// a public https://*.trycloudflare.com URL, printed at start. An
        /// exposed server always requires an API key — `auto` when none is
        /// set.
        expose: Opt<ExposeKind> = None, Validator::OneOf(super::Expose::NAMES), ALL, [Visible];
        /// Serve Prometheus metrics on their own listener (`metrics_bind`),
        /// and at /ui/metrics unless the Playground is off. On by default;
        /// `false` serves neither.
        metrics: Bool = super::DEFAULT_METRICS, NO_RULE, ALL, [Visible];
        /// The metrics listener's address: loopback by default, no API key,
        /// never exposed, never the API's `bind`; refused with `metrics` off.
        /// The default address taken (a second server on the host) is a
        /// warning, and the server starts without the listener; another
        /// address that cannot be bound refuses the start.
        metrics_bind: Text = super::DEFAULT_METRICS_BIND.to_owned(), NO_RULE, ALL, [Visible];
        /// Serve the Playground at /ui/. A binary built without web/dist
        /// serves a page saying how to build it.
        ui: Bool = super::DEFAULT_UI, NO_RULE, ALL, [Visible];
        /// Seconds a request answered whole may run, from its admission (an
        /// image job's from its start), before its deadline ends it as
        /// `timeout_reply` says: chat completions, the Responses API over
        /// HTTP, each question of a decision, an image job, and a request's
        /// media acquisition. 0 is no deadline.
        request_timeout: Secs = super::DEFAULT_REQUEST_TIMEOUT_SECS, between(0, super::MAX_REQUEST_TIMEOUT_SECS as i64), ALL, [Visible, Patchable];
        /// Seconds a request that streams may run, from its admission (an
        /// image job's from its start), before its deadline ends it as
        /// `timeout_reply` says: chat completions and the Responses API
        /// streamed, a Responses WebSocket's response, a streamed image job.
        /// 0 is no deadline.
        stream_timeout: Secs = super::DEFAULT_STREAM_TIMEOUT_SECS, between(0, super::MAX_REQUEST_TIMEOUT_SECS as i64), ALL, [Visible, Patchable];
        /// What a request past its deadline is answered: `partial`, what was
        /// generated by then as an answer a length limit cut
        /// (`finish_reason: "length"`, or a response `incomplete` with
        /// `max_output_tokens`); `error`, a 504 `request_timeout` or a
        /// stream's error ending. A decision's question and an image job are
        /// an error either way.
        timeout_reply: TimeoutReplyKind = crate::deadline::TimeoutReply::Partial, Validator::OneOf(&["partial", "error"]), ALL,
            [Visible, Patchable];
        /// Seconds a Responses WebSocket may sit idle — no frame from the
        /// client and no response running or queued on it — before the
        /// server closes it with a normal close frame saying why; the
        /// client's next request opens another. An open socket holds a
        /// Knative pod, and its GPU, from scaling down. 0 never closes.
        socket_idle_close: Secs = super::DEFAULT_SOCKET_IDLE_CLOSE_SECS, between(0, super::MAX_SOCKET_IDLE_CLOSE_SECS as i64), ALL,
            [Visible, Patchable];
        /// Where `system` messages go: `merge` joins a leading run into the
        /// system prompt and keeps a later one as its own block in place;
        /// `strict` answers 400 for a system message that is not first.
        system_message_policy: SystemPolicy = SystemMessagePolicy::Merge, Validator::OneOf(&["merge", "strict"]), ALL, [Visible, Patchable];
        /// Where `developer` messages go: `inplace`, `into-system`,
        /// `after-system`, `one-after-system` or `reject`. A leading developer
        /// message is the system prompt except under `reject`.
        developer_message_policy: DeveloperPolicy = DeveloperMessagePolicy::Inplace,
            Validator::OneOf(&["inplace", "into-system", "after-system", "one-after-system", "reject"]), ALL, [Visible, Patchable];
    }
}

config_group! {
    /// The model being served and the shape of its load: context, KV
    /// format, prefill, thinking defaults, the rotary table.
    ModelGroup = "model" {
        /// The id the model is served under. Unset, a load is served under
        /// its own model's id (qwen3.8-27b or qwen3.8-flash-next); without an
        /// artifact, qwen3.8-27b. An id naming the other model than the
        /// artifact's is refused.
        id: Opt<Text> = None, NO_RULE, ALL, [Visible];
        /// The .ninfer artifact to load. Unset, the model is looked for under
        /// `download.path`, and fetched when it is not there.
        artifact: Opt<Path> = None, NO_RULE, ALL, [Visible];
        /// The largest prompt + generation a single request may reserve, in
        /// tokens. On the 27B, bounded by its attention's envelope for the KV
        /// format.
        max_context: Tokens = super::DEFAULT_MAX_CONTEXT, at_least(1), ALL, [Visible, Patchable, ReloadRequired, Scoped];
        /// The max_tokens of a request that sends none, its reasoning
        /// included, never past what its prompt leaves of `max_context`; an
        /// explicit cap always wins. 0 = none, up to the context.
        default_max_tokens: Tokens = super::DEFAULT_MAX_TOKENS, NO_RULE, ALL, [Visible, Patchable, ReloadRequired, Scoped];
        /// The KV storage format: `hq-e8-2b` (the serving default) or `bf16`
        /// (the retained oracle format).
        kv_format: KvFormatKind = KvFormat::default(), Validator::OneOf(&["bf16", "hq-e8-2b", "hq_e8_2b", "hq"]), ALL,
            [Visible, Patchable, ReloadRequired, Scoped];
        /// The 27B's prompt attention band (GitHub #335): `fp8` or `8bit`,
        /// two spellings of the 8-bit band and the default, which is the
        /// block-scaled FP8 band on an RTX 50 or RTX PRO card (it reads
        /// `fp8`) and the integer band on an RTX 30 or RTX 40 card, below
        /// compute capability 12.0 (it reads `int8`, its origin the card
        /// unless named); `fp16`, the FP16-accumulate fallback, kept from
        /// every source, a profile's too; or `int8`, the integer band by
        /// name, which an RTX 50 or RTX PRO card runs only when named (spec
        /// #503, GitHub #477, #505, #510, #515). Flash-Next's attention is
        /// QSA and has no such pass.
        prefill_attention: PrefillAttentionKind = PrefillAttention::default(), Validator::OneOf(&PrefillAttention::NAMES), QWEN38_ONLY,
            [Visible, Patchable, ReloadRequired];
        /// The 27B's trellis prefill route (spec #503, GitHub #505): `fp16`
        /// (the fused prefill, the trellis decoded inside the GEMM) or `int8`
        /// (the dense prefill, each matrix decoded once per chunk and
        /// multiplied on the integer MMA). Left unset it is `fp16` on an RTX
        /// 50 or RTX PRO card and `int8` on an RTX 30 or RTX 40 card, where
        /// it reads `int8` with the card as its origin (GitHub #515); a
        /// profile's or a named `fp16` keeps the fused prefill there. On a
        /// Blackwell card `int8` runs only when named, and the NVFP4
        /// artifact refuses a named `int8`. A value the build cannot run
        /// falls back to `fp16` when it comes from a profile and is refused
        /// when named. Flash-Next has its own prefill.
        prefill_linear: PrefillLinearKind = PrefillLinear::default(), Validator::OneOf(&PrefillLinear::NAMES), QWEN38_ONLY,
            [Visible, Patchable, ReloadRequired];
        /// How the 27B holds its nine BF16 exception tensors on the device
        /// (GitHub #341, #682): `fp8`, converted at load to FP8 row-scale for
        /// the FP8 tensor cores, or `bf16`, as the artifact stores them.
        /// `auto`, the default, is `fp8` on a card of compute capability 12.0
        /// (the RTX 50 and RTX PRO cards), which runs the block-scaled FP8
        /// MMA, and `bf16` on any other card and when no card is read. A
        /// named `bf16` is kept on every card; a named `fp8` is refused below
        /// 12.0. FP8 holds 534.6 MB less, which the KV pool takes, and
        /// changes greedy text against a BF16 load (ADR 0065). The load's
        /// `ignis.runtime.exception_weights` line names the value it runs and
        /// where it came from. A trellis artifact holds no BF16 exception
        /// tensor, so the field changes nothing there; Flash-Next has none.
        exception_weights: ExceptionWeightsKind = ExceptionWeightsSetting::default(), Validator::OneOf(&ExceptionWeightsSetting::NAMES), QWEN38_ONLY,
            [Visible, Patchable, ReloadRequired];
        /// The activations Qwen4-35B-A3B's prompt chunks feed their dense
        /// FP8 matrices (GitHub #880): `fp8`, each call's activations
        /// quantized per token to 8 bits on any chunk of more than 8 tokens,
        /// on the matrices where that runs faster (the GDN's qkv, z and out
        /// projections and the attention's q and o) and the shared expert's
        /// gate, up and down; `bf16`, the FP8 weights times BF16
        /// activations; `auto`, the default (GitHub #944), `fp8` on the
        /// NVFP4 file; on the trellis file `bf16` on a card of compute
        /// capability 12.0 (the RTX 50 and RTX PRO cards), where on FP8
        /// beside its W8A8 experts the prompt goes past the quality rule,
        /// and 8-bit on one of 8.0 to 11 (the RTX 30 and RTX 40 cards,
        /// GitHub #971), INT8 by INT8, inside the rule beside the INT8
        /// mixes with both operands coded after a rotation: on an RTX 3090
        /// the first token of a 16K prompt 35% sooner, the writing held.
        /// `prefill_dense_format` picks the 8-bit format: by default FP8 on
        /// a card of compute capability 12.0 and INT8 by INT8 below it.
        /// 8-bit moves the
        /// prompt's bits, and with them the answer's; the decode and verify
        /// rounds and the MTP head keep BF16 either way.
        /// `--speed-options on` turns `fp8` on on compute capability 12.0
        /// alone. The 27B and Flash-Next refuse a named value.
        prefill_dense_activations: PrefillDenseSwitchKind = PrefillDenseSwitch::default(),
            Validator::OneOf(&PrefillDenseSwitch::NAMES), QWEN4_ONLY, [Visible, Patchable, ReloadRequired];
        /// The activations Qwen4-35B-A3B's prompt chunks feed the
        /// hyper-connection mixes' two products (GitHub #943, #944), on any
        /// chunk of more than 8 tokens, whatever
        /// `prefill_dense_activations` says: `auto`, the default, FP8 on a
        /// card of compute capability 12.0 (the RTX 50 and RTX PRO cards)
        /// and INT8 by INT8 on one of 8.0 to 11 (the RTX 30 and RTX 40
        /// cards, GitHub #971), each where its quality was measured within
        /// the rule; `bf16`; `fp8`, refused by the load on a card below
        /// compute capability 12.0, by name; `int8`, INT8 by INT8 on every
        /// card, on copies of the mixes made once at load (0.34 GB on the
        /// VRAM plan's `trellis_dense` line). 8-bit
        /// moves the prompt's bits; the decode and verify rounds and the
        /// MTP head keep BF16 either way. The 27B and Flash-Next refuse a
        /// named value.
        prefill_hc_activations: PrefillHcActivationsKind = PrefillHcActivations::Auto,
            Validator::OneOf(&PrefillHcActivations::NAMES), QWEN4_ONLY, [Visible, Patchable, ReloadRequired];
        /// Whether Qwen4-35B-A3B's prompt chunks attend their selected rows
        /// in pairs past the attention's dense threshold (GitHub #949): each
        /// pair reads the keys of both rows' lists once, so a long prompt's
        /// attention gathers fewer bytes a row. `auto`, the default, the
        /// card's plan: the pairs on compute capability 12.0 (the RTX 50 and
        /// RTX PRO cards); `on`, the pairs there; `off`, one row at a time,
        /// as before. Below compute capability 12.0 one row at a time,
        /// whatever it says. The pairs move the prompt's bits; the decode
        /// and verify rounds attend one row either way. One of the speed
        /// options. The 27B and Flash-Next refuse a named value.
        prefill_attention_pairs: PrefillAttentionPairsKind = PrefillAttentionPairs::Auto,
            Validator::OneOf(&PrefillAttentionPairs::NAMES), QWEN4_ONLY, [Visible, Patchable, ReloadRequired];
        /// The format of Qwen4-35B-A3B's 8-bit dense prompt products
        /// (GitHub #941), read where `prefill_dense_activations` turns
        /// 8-bit prompt activations on: `auto`, the default, picks by the
        /// card's capability, FP8 on compute capability 12.0 (the RTX 50 and
        /// RTX PRO cards) and INT8 below it; `fp8` and `int8` force one.
        /// INT8 runs on every card, each call on an INT8 copy of its matrix
        /// it converts first, in the prefill workspace; `fp8` is refused by
        /// the load on a card below compute capability 12.0, by name. With
        /// 8-bit dense activations off the field changes nothing; the
        /// hyper-connection mixes take their own, `prefill_hc_activations`.
        /// The 27B and Flash-Next refuse a named value.
        prefill_dense_format: PrefillDenseFormatKind = PrefillDenseFormat::default(),
            Validator::OneOf(&PrefillDenseFormat::NAMES), QWEN4_ONLY, [Visible, Patchable, ReloadRequired];
        /// The prefill chunk width, in tokens, while a lane is decoding.
        prefill_chunk: Tokens = super::DEFAULT_PREFILL_CHUNK, Validator::MultipleOf(super::PREFILL_CHUNK_ALIGNMENT as u64), ALL,
            [Visible, Patchable, ReloadRequired, Scoped];
        /// The prefill chunk width, in tokens, while no lane is decoding (the
        /// solo width), its prefill scratch planned at load. `auto` is the
        /// widest of 8192, 4096 and 2048 above `prefill_chunk` that the VRAM
        /// plan holds with nothing else adapted and, at more than one lane,
        /// `vram.adapt_spare_tokens` left beside the context, for the 27B on
        /// an RTX 30 or RTX 40 card; for Qwen4-35B-A3B on any card, the
        /// widest of 16384, 12288, 8192, 4096 and 2048 above `prefill_chunk`
        /// whose plan leaves part of the experts in host memory and lends the
        /// expert cache the scratch the width adds, which the cache holds
        /// beside every class's widest decode step, each of its reads then
        /// adapting below it within `prefill_solo_wait_ms`; otherwise
        /// `prefill_chunk`. A width below `prefill_chunk` is `prefill_chunk`,
        /// and refused when both are named. On Qwen4-35B-A3B a span wider than
        /// `prefill_chunk` starts at the prompt's first token on hq-e8-2b KV
        /// (under `auto` once the load has timed a span) or on the 2048-token
        /// grid, named or `auto`; on BF16 KV a read's first span is
        /// `prefill_chunk`.
        prefill_chunk_solo: SoloTokens = super::SoloWidth::Auto, Validator::MultipleOf(super::PREFILL_CHUNK_ALIGNMENT as u64), ALL,
            [Visible, Patchable, ReloadRequired, Scoped];
        /// The longest, in milliseconds, a request that arrives while
        /// Qwen4-35B-A3B reads a prompt under the `auto` solo width waits for
        /// the span in progress: each span takes the widest width up to the
        /// solo width whose time the spans timed so far predict within this
        /// bound, so the width narrows as the context grows. On hq-e8-2b KV
        /// the first wide span after a load has nothing timed and takes the
        /// solo width: on a slow card it may pass the bound, once a load. On
        /// BF16 KV a read's first span is `prefill_chunk`.
        prefill_solo_wait_ms: Millis = super::DEFAULT_SOLO_WAIT_MS, between(1, 60_000), QWEN4_ONLY,
            [Visible, Patchable, ReloadRequired];
        /// Read by no load: the spans' times alone set Qwen4-35B-A3B's
        /// `auto` solo width. The field is accepted so a configuration that
        /// names it still starts.
        prefill_chunk_solo_wait: Percent = super::RETIRED_SOLO_FALLBACK_PERCENT, at_least(100), QWEN4_ONLY,
            [Visible, Patchable, ReloadRequired];
        /// The percent of the model's time decoding lanes keep while a prompt
        /// prefills. Unset, the model's own: 25 on both. 0 is one decode
        /// round per chunk, 50 splits time evenly.
        decode_share: Opt<Percent> = None, between(0, 99), ALL, [Visible, Patchable, ReloadRequired, Scoped];
        /// The percent of a prompt's prefill time that short requests may
        /// spend overtaking it: at a chunk boundary of the prompt, a waiting
        /// request whose whole uncached prompt fits one chunk prefills in the
        /// next call and then decodes, and the prompt resumes where it
        /// stopped. 0 is none: the prompt prefills to its end first.
        overtake_share: Percent = ignis_core::concrete::DEFAULT_OVERTAKE_SHARE_PERCENT, between(0, 99), ALL, [Visible, Patchable, ReloadRequired, Scoped];
        /// How many overtakes may pass a waiting request that could have
        /// overtaken too and arrived before them; then it goes first.
        overtake_max_passes: Passes = ignis_core::concrete::DEFAULT_OVERTAKE_MAX_PASSES, at_least(1), ALL, [Visible, Patchable, ReloadRequired, Scoped];
        /// Whether a request that says nothing thinks.
        enable_thinking: Bool = true, NO_RULE, ALL, [Visible, Patchable];
        /// The reasoning_effort of a request that names none. Unset, the
        /// template's own default.
        reasoning_effort: Opt<Effort> = None, Validator::OneOf(&["none", "minimal", "low", "medium", "high", "xhigh", "max"]), ALL,
            [Visible, Patchable];
        /// The reasoning tokens a request may spend before the model's close
        /// is forced; `off` = no budget. A request's own thinking_budget
        /// overrides it.
        thinking_budget: ThinkingBudget = Some(super::DEFAULT_THINKING_BUDGET), NO_RULE, ALL, [Visible, Patchable];
        /// The temperature `/v1/decide` reads this model's answers at: every
        /// probability a decision reports — its options' shares, its
        /// confidence, a number's digits and their uncertainty — comes from
        /// the logits divided by it. Above 1 softens a model too sure of its
        /// answers, below 1 sharpens one; a winner never changes. 1 is the
        /// model's own, to the last digit. A `locate` reads its candidates at
        /// 1 whatever it says.
        decision_temperature: Decimal = super::DEFAULT_DECISION_TEMPERATURE_MILLI, decimal(0.1, 10.0), ALL,
            [Visible, Patchable, ReloadRequired, Scoped];
        /// The image size, in image cells (merged image tokens: a 2,560 px
        /// square is 6,400), from which `/v1/decide` reads a `point` off the
        /// loaded file's attention heads, by default and by `"method":
        /// "head"`; a smaller image is enlarged to the file's own size first
        /// where `model.point_enlarge_cells` says so, and on any other the
        /// digit chain answers, and a `point` asked of the heads is refused. Unset, the file's calibrated size:
        /// on Qwen4-35B-A3B 6,400 for its trellis file, 4,096 for its NVFP4
        /// file, 6,400 for each uncensored file. The largest image the heads
        /// answer on is the file's own, the largest size measured (16,384 on
        /// Qwen4-35B-A3B), and no field moves it: a value past it refuses
        /// the load. The 27B's heads answer every image unset; set, from
        /// this size up, with no largest. A file with no calibrated heads,
        /// and a load without vision, ignore it.
        point_head_cells: Opt<ImageCells> = None, at_least(1), VISION_MODELS, [Visible, Patchable, ReloadRequired, Scoped];
        /// The same for a `box` read off the heads, in the `point`'s pass,
        /// on a file whose calibration serves one: it moves a size measured,
        /// never serves a box nobody measured. No Qwen4-35B-A3B file serves
        /// one, its head box having missed its floors, so there it does
        /// nothing and a `box` stays the chain's. The 27B's answers every
        /// image by `"method": "head"` unset, and from this size up set. A
        /// file with no calibrated heads, and a load without vision, ignore
        /// it.
        box_head_cells: Opt<ImageCells> = None, at_least(1), VISION_MODELS, [Visible, Patchable, ReloadRequired, Scoped];
        /// The smallest image, in image cells, that `/v1/decide` enlarges to
        /// the loaded file's calibrated head size for its attention heads to
        /// answer a `point` on, the point given in the pixels of the image
        /// sent; the image is enlarged for that question alone. Unset, the
        /// smallest size the file's heads were measured to pass on enlarged:
        /// on Qwen4-35B-A3B 2,304 (a 1,536 px square) for its trellis file
        /// and 2,040 (1,920 by 1,080 px) for its NVFP4 file, and the same for the
        /// uncensored file of each. It only raises that size: a value under it
        /// refuses the load. At the head size or over, and where
        /// `model.point_head_cells` is set past the file's own size, nothing
        /// is enlarged and the digit chain answers a smaller image. A file
        /// whose heads answer no enlarged image (the 27B's answer every image
        /// as it is), and a load without vision, ignore it.
        point_enlarge_cells: Opt<ImageCells> = None, at_least(1), VISION_MODELS, [Visible, Patchable, ReloadRequired, Scoped];
        /// Whether structured output describes a `json_schema` request's
        /// schema to the model, in a block after the conversation where the
        /// assistant's turn opens (ADR 0089): a model that has not read the
        /// schema misses on nearly every key. A request's own
        /// ignis_describe_schema overrides it.
        describe_schema: Bool = true, NO_RULE, ALL, [Visible, Patchable];
        /// How the 27B and Qwen4-35B-A3B serve a tool a request does not
        /// send `strict: true` (spec #582, ADR 0094, GitHub #1008), on chat
        /// completions and `/v1/responses`:
        /// `as-sent`, each tool as sent (a tool sent without `strict` free on
        /// chat completions and normalized on `/v1/responses`, as OpenAI
        /// serves them, one sent `strict: false` free); `held`, every such
        /// tool, `strict: false` included, normalized into strict form and
        /// its calls held where its schema allows it: its objects closed, so
        /// no parameter it does not declare, an optional parameter left out
        /// of the arguments when the model leaves it out. A schema that
        /// cannot be normalized stays free, never refused, and a strict tool
        /// stays strict either way. On Flash-Next, whose start accepts it
        /// too, it changes nothing until it holds tool calls (#581).
        tool_arguments: ToolArgumentsKind = crate::api::ToolArguments::AsSent, Validator::OneOf(crate::api::ToolArguments::NAMES), ALL,
            [Visible, Patchable];
        /// The loop guard (ADR 0052): `rewind`, a loop in a request's
        /// reasoning (chat completions, `/v1/responses`) is taken back and
        /// the model nudged, then closed after `loop_guard_retries` nudges;
        /// `log`, it is only logged; `off`, no guard, as benches and gates
        /// run for reference parity.
        loop_guard: LoopGuard = crate::loop_guard::LoopGuardMode::Rewind, Validator::OneOf(crate::loop_guard::LoopGuardMode::NAMES), ALL,
            [Visible, Patchable];
        /// A window of scored reasoning whose zlib ratio is under this many
        /// thousandths is a loop.
        loop_guard_ratio: Permille = crate::loop_guard::DEFAULT_RATIO_PERMILLE, between(1, 999), ALL, [Visible, Patchable];
        /// The loop guard's window, in characters of scored reasoning.
        loop_guard_window: Chars = crate::loop_guard::DEFAULT_WINDOW_CHARS, between(500, 100_000), ALL, [Visible, Patchable];
        /// Whether the loop guard scores the reasoning normalized: fenced
        /// and inline code taken out, every run of digits read as one `0`.
        /// `off` scores it as written, which at this window and ratio
        /// flags far more than the raw prototype did (3,000 and 120).
        loop_guard_normalize: Bool = crate::loop_guard::DEFAULT_NORMALIZE, NO_RULE, ALL, [Visible, Patchable];
        /// The loop guard's raw gate, in thousandths: a loop's last
        /// `loop_guard_window` characters as written must score under it
        /// too, which a table of numbers (a template once its digits fold)
        /// does not. 0, no gate.
        loop_guard_raw_gate: Permille = crate::loop_guard::DEFAULT_RAW_GATE_PERMILLE, between(0, 999), ALL, [Visible, Patchable];
        /// A window of scored reasoning at or over this many thousandths is
        /// clean: a rewind goes back to the start of the last one before
        /// the loop (no clean one since the last nudge: to its end).
        loop_guard_clean: Permille = crate::loop_guard::DEFAULT_CLEAN_PERMILLE, between(1, 999), ALL, [Visible, Patchable];
        /// How many characters before that clean window's start a rewind
        /// cuts.
        loop_guard_margin: Chars = crate::loop_guard::DEFAULT_MARGIN_CHARS, between(0, 100_000), ALL, [Visible, Patchable];
        /// The nudges a looping reasoning gets before the guard closes it.
        loop_guard_retries: Retries = crate::loop_guard::DEFAULT_RETRIES, between(0, 10), ALL, [Visible, Patchable];
        /// How many checks in a row must score a loop before the guard
        /// acts: a loop persists, a list or a log transcribed into the
        /// reasoning ends with its content. 1, at the first.
        loop_guard_persist: Checks = crate::loop_guard::DEFAULT_PERSIST_CHECKS, between(1, 100), ALL, [Visible, Patchable];
        /// A rewind that would keep fewer characters of reasoning than this
        /// is only logged, and that run of loop scores, or that repeat, is
        /// not acted on: a
        /// reasoning that opens in a loop, or in an enumeration scored as
        /// one, would otherwise be dropped whole. 0, always rewind.
        loop_guard_min_kept: Chars = crate::loop_guard::DEFAULT_MIN_KEPT_CHARS, between(0, 100_000), ALL, [Visible, Patchable];
        /// In `rewind` mode, the characters of reasoning held back from the
        /// client: a rewind whose cut falls in them reaches it with no tag
        /// and none of the loop. 0, none; under ~2,000 it hides almost no
        /// rewind.
        loop_guard_holdback: Chars = crate::loop_guard::DEFAULT_HOLDBACK_CHARS, between(0, 100_000), ALL, [Visible, Patchable];
        /// The loop guard scores the window again after this many
        /// characters of new reasoning.
        loop_guard_check_every: Chars = crate::loop_guard::DEFAULT_CHECK_EVERY_CHARS, between(1, 100_000), ALL, [Visible, Patchable];
        /// A rewind's cut moves back to the line break before it when one
        /// is within this many characters. 0, never.
        loop_guard_snap: Chars = crate::loop_guard::DEFAULT_SNAP_CHARS, between(0, 100_000), ALL, [Visible, Patchable];
        /// The least of a request's `max_tokens` a continuation must have
        /// left after the cut and the nudge: with less, the loop is only
        /// logged.
        loop_guard_min_continuation: Tokens = crate::loop_guard::DEFAULT_MIN_CONTINUATION_TOKENS, at_least(1), ALL, [Visible, Patchable];
        /// How long a continuation the engine refuses as full waits for
        /// room, in seconds, before the loop is left as it is; 0 tries
        /// once. A WebSocket request's continuation waits in the socket's
        /// admission queue instead, as the socket's own requests do.
        loop_guard_submit_wait: Secs = crate::loop_guard::DEFAULT_SUBMIT_WAIT_SECS, between(0, 3600), ALL, [Visible, Patchable];
        /// The loop guard's repeat signal: the least a copy of a block the
        /// reasoning repeats back to back must repeat verbatim, in characters
        /// of scored reasoning, its sentences that vary left out. A loop
        /// whose block is too long for `loop_guard_window` to hold two copies
        /// of it scores like prose; this signal sees it.
        loop_guard_repeat_min: Chars = crate::loop_guard::DEFAULT_REPEAT_MIN_CHARS, between(1, 100_000), ALL, [Visible, Patchable];
        /// The longest copy the repeat signal looks for, in characters of
        /// scored reasoning. 0, no repeat signal.
        loop_guard_repeat_max: Chars = crate::loop_guard::DEFAULT_REPEAT_MAX_CHARS, between(0, 1_000_000), ALL, [Visible, Patchable];
        /// The copies back to back, the last one complete, that make a
        /// repeat: the guard acts at the end of the last one, and a rewind
        /// keeps the first and cuts at the start of the second.
        loop_guard_repeat_copies: Copies = crate::loop_guard::DEFAULT_REPEAT_COPIES, between(2, 100), ALL, [Visible, Patchable];
        /// The sentences a copy may have that the copy before it does not,
        /// and still count as a copy. 0, every copy verbatim.
        loop_guard_repeat_varying: Sentences = crate::loop_guard::DEFAULT_REPEAT_VARYING, between(0, 10), ALL, [Visible, Patchable];
        /// The sentence, in the model's own voice, the loop guard's first
        /// rewind puts after the kept reasoning, on a paragraph of its own.
        loop_guard_nudge: Text = crate::loop_guard::DEFAULT_NUDGE.to_owned(), NO_RULE, ALL, [Visible, Patchable];
        /// The sentence every later rewind puts there, until
        /// `loop_guard_retries` nudges close the reasoning.
        loop_guard_nudge_again: Text = crate::loop_guard::DEFAULT_NUDGE_AGAIN.to_owned(), NO_RULE, ALL, [Visible, Patchable];
        /// The text rotary table: `auto` (the default), `none` (the linear
        /// table) or `yarn:F[,t=..][,bf=..][,bs=..]`, which rescales the
        /// checkpoint's trained 262,144-position envelope — what a context
        /// past it needs. `auto` decides per model from its
        /// `model.max_context`: none up to 262,144, else YaRN at
        /// `max_context / 262,144`. Both models run the table.
        rope_scaling: Rope = RopeSetting::Auto, NO_RULE, ALL, [Visible, Patchable, ReloadRequired, Scoped];
        /// Seconds with no request using the model after which it is unloaded
        /// — VRAM, pinned host memory and KV-RAM given back — while the server
        /// stays up; the next request loads it again and waits for it. 0 never
        /// unloads.
        idle_unload: Secs = super::DEFAULT_MODEL_IDLE_UNLOAD_SECS, between(0, super::MAX_MODEL_IDLE_UNLOAD_SECS as i64), ALL,
            [Visible, Patchable];
        /// What a text model's host plan must leave of the physical memory
        /// available at load (free plus standby): a load whose pinned lines
        /// — the 27B's token embedding, Flash-Next's experts and n-gram hot
        /// rows, staging, retained host slots, the KV-RAM arena — leave less
        /// is refused, naming the line to shrink, so the desktop is never
        /// paged out. The image model makes no host plan: its start carries
        /// it for a switch to a text model.
        host_margin_bytes: Bytes = super::DEFAULT_HOST_MARGIN_BYTES, NO_RULE, ALL, [Visible, Patchable, ReloadRequired, Scoped];
        /// The memory structured output's compiled grammars may hold, for the
        /// loaded model: one per distinct `json_schema` and `strict` flag, so a
        /// schema sent again is not compiled again, and past this the least
        /// recently used are dropped (a request still holding one keeps it).
        /// Ordinary RAM, taken as schemas arrive. 0 keeps only the last one.
        grammar_cache_bytes: Bytes = super::DEFAULT_GRAMMAR_CACHE_BYTES, NO_RULE, ALL, [Visible];
        /// The most states a `json_schema`'s `pattern` or `format` may compile
        /// to: a larger one is refused under `strict` (`pattern_too_large`)
        /// and left inert without it. Each state is 1 KiB of the compiled
        /// grammar.
        grammar_max_pattern_states: States = super::DEFAULT_GRAMMAR_MAX_PATTERN_STATES, between(1, 1_000_000), ALL, [Visible];
        /// How deep structured output's answer may nest, in levels: a value is
        /// opened only where it can still be closed within it, and a schema
        /// whose shortest answer nests deeper is refused (`exceeds_max_depth`).
        /// At most the call parser's own bound, so that a held tool's typed
        /// value is always read back as the JSON it was held to.
        grammar_max_depth: Levels = super::DEFAULT_GRAMMAR_MAX_DEPTH, between(3, ignis_grammar::json::MAX_DEPTH as i64), ALL, [Visible];
        /// How deep a `json_schema` may chain its subschemas and `$ref`s while
        /// it compiles: deeper is refused (`references_too_deep`).
        grammar_max_ref_chain: Levels = super::DEFAULT_GRAMMAR_MAX_REF_CHAIN, between(1, 1024), ALL, [Visible];
        /// The longest run of whitespace structured output lets the model
        /// write between two of the answer's tokens, and between the tags of
        /// a held tool's call, so an answer never streams whitespace
        /// without end.
        grammar_max_whitespace: Chars = super::DEFAULT_GRAMMAR_MAX_WHITESPACE, between(1, 255), ALL, [Visible];
        /// The adaptation's context step (ADR 0063): when the 27B's VRAM plan
        /// refuses a `max_context` the profile or the default gave, the load
        /// lowers it this many tokens at a time, never below this many -- a
        /// start whose plan does not hold one step is refused; when an expert
        /// model's every expert and one full sequence do not fit together,
        /// its load lowers such a context the same way, by as many steps as
        /// `vram.context_priority` gives it. A whole number of KV pages (64
        /// tokens).
        adapt_context_step: Tokens = super::DEFAULT_ADAPT_CONTEXT_STEP, Validator::MultipleOf(ignis_core::KV_PAGE_TOKENS as u64),
            ADAPTING_MODELS, [Visible, Patchable, ReloadRequired];
        /// Qwen4-35B-A3B's dense matrices in six bits (GitHub #881): on, the
        /// load rewrites the attention, GDN, indexer, shared-expert, n-gram
        /// and output-head matrices from 8 bits to 6 where they lie, each 16
        /// values sharing one shift, the small values of a group rounded to
        /// its step. Decode reads a quarter fewer bytes of them; a prompt
        /// reads the same rounded values. The VRAM a load holds is what it
        /// was. It moves the model's outputs a little (its quality is
        /// measured against the 8-bit load), so it is off by default; one of
        /// the speed options, `speed.options` turns it on where this field
        /// is not set. On other models it is ignored.
        dense_six_bit: Bool = false, NO_RULE, QWEN4_ONLY, [Visible, Patchable, ReloadRequired];
        /// The cut on `found` under which a `locate` over a log read whole
        /// (`compression: none`) names no segment, where the loaded file's
        /// study chose one (GitHub #1019, #1029). Unset, the file's own: on
        /// Qwen4-35B-A3B 0.9929 on the trellis file and 0.9991 on the
        /// NVFP4 file. On a load that keeps no retained slot, where every
        /// question reads its whole prompt, they are 0.002995 and 0.01173.
        /// Set, it is the cut on either load. A file whose rule chose none
        /// ignores it: the 27B keeps spec 22's 0.5, and a route that
        /// carries no `found` has no cut.
        locate_log_cut: Opt<Probability> = None, NO_RULE, ALL, [Visible, Patchable, ReloadRequired, Scoped];
        /// The same for a folded log (`template_fold`): on Qwen4-35B-A3B
        /// 0.3924 on the trellis file, read on the yes/no on the pick, and
        /// 0.1966 on the NVFP4 file and its uncensored twin; with no
        /// retained slot, 0.02763 and 0.01537. Set, it is the cut on either
        /// load.
        locate_folded_log_cut: Opt<Probability> = None, NO_RULE, ALL, [Visible, Patchable, ReloadRequired, Scoped];
        /// The same for a records array, where the loaded file's study chose
        /// one: on Qwen4-35B-A3B 0.003028 on the trellis file and 0.1101 on
        /// the NVFP4 file, each its uncensored twin's too, read on the
        /// undetermined option asked apart from the pick (GitHub #1022,
        /// #1028). 0 names every pick, as the trellis files did before they
        /// read a `found`.
        locate_records_cut: Opt<Probability> = None, NO_RULE, ALL, [Visible, Patchable, ReloadRequired, Scoped];
        /// The most lines with content a `locate` reads a log whole over; a
        /// longer one is refused (`locate_too_long`). Unset, the longest its
        /// study read on the loaded file: 10,500 on Qwen4-35B-A3B. Raised,
        /// a log past the one window this model's heads read in (the
        /// window its study measured, less where `model.max_context` leaves
        /// less room beside the prompt) is still refused, by that window. A
        /// file served at any length ignores it: the 27B reads one window by
        /// window.
        locate_log_lines: Opt<Segments> = None, at_least(2), ALL, [Visible, Patchable, ReloadRequired, Scoped];
        /// The same for a folded log: 30,000 on Qwen4-35B-A3B; raised, a
        /// template whose rows are past the one window is still refused.
        locate_folded_log_lines: Opt<Segments> = None, at_least(2), ALL, [Visible, Patchable, ReloadRequired, Scoped];
        /// The same for a records array, in records: 3,300 on
        /// Qwen4-35B-A3B; raised, an array past the one window is still
        /// refused.
        locate_records_count: Opt<Segments> = None, at_least(2), ALL, [Visible, Patchable, ReloadRequired, Scoped];
    }
}

config_group! {
    /// The speed options (GitHub #886): one switch for the options that make
    /// a model faster and move the bits of its answers.
    SpeedGroup = "speed" {
        /// Turns on every speed option: an option that makes a model faster
        /// and moves the bits of its answers, each measured against the
        /// original model and off by default (the guide's speed options page
        /// lists them, with their gain and their price). Off, the default,
        /// runs every model as it runs without the switch. On, every option
        /// its own field leaves unset runs at its faster value on the models
        /// it names, on a card that runs it (elsewhere it keeps its own
        /// value); an option's own field, from a flag, the environment, the
        /// config file or a live change, wins over the switch, its default
        /// value included. A model that takes no option runs as it does with
        /// the switch off. The load's `ignis.config.speed_options` line names
        /// each option's state, and `GET /v1/config/origins` names
        /// `speed_options` as the source of a value the switch gave. A change
        /// reloads the model only where it changes what the loaded model runs.
        options: Bool = false, NO_RULE, ALL, [Visible, Patchable];
    }
}

config_group! {
    /// The device memory a load may hold, and how the KV pool takes its
    /// share of it.
    VramGroup = "vram" {
        /// The KV pool: a byte count (K/M/G suffix read) or tokens as
        /// `<n>tok`, `<n>Ktok`, `<n>Mtok`. Unset, the KV pool policy's: the
        /// rest of the VRAM budget when every weight is on the device (the
        /// 27B); 524,288 tokens shared by the lanes when Flash-Next's experts
        /// stream, the rest to the expert cache. Refused below one
        /// `max_context` sequence and a page per retained slot.
        kv_pool_bytes: Opt<KvPool> = None, NO_RULE, ALL, [Visible, Patchable, ReloadRequired, Scoped];
        /// What a derived VRAM budget leaves to the desktop and every other
        /// process on the card: the budget is the memory free at start less
        /// this. Not with `budget_bytes`.
        headroom_bytes: Bytes = super::DEFAULT_VRAM_HEADROOM_BYTES, NO_RULE, ALL, [Visible, Patchable, ReloadRequired, Scoped];
        /// The device memory the whole process may hold, weights included;
        /// refused above free memory. Unset, derived from `headroom_bytes`.
        budget_bytes: Opt<Bytes> = None, at_least(1), ALL, [Visible, Patchable, ReloadRequired, Scoped];
        /// Start above free memory, with a warning. Needs `budget_bytes`.
        allow_oversubscription: Bool = false, NO_RULE, ALL, [Visible, Patchable, ReloadRequired, Scoped];
        /// Start with an expert cache below its floor (`expert_cache_floor_bytes`:
        /// 12 GiB on Flash-Next, 3.5 GiB on Qwen4-35B-A3B), with a warning —
        /// writing slows roughly in proportion to the bytes the cache lacks.
        /// Off, such a start is refused. A cache short of one decode step's
        /// experts in every class is refused either way; one that holds every
        /// expert has no floor.
        allow_expert_cache_below_floor: Bool = true, NO_RULE, EXPERT_MODELS, [Visible, Patchable, ReloadRequired, Scoped];
        /// The expert cache below which an offloaded load starts with a
        /// warning, or is refused with `allow_expert_cache_below_floor` off,
        /// naming the bytes missing. Unset, the model's own: 12 GiB on
        /// Flash-Next (not measured), 3.5 GiB on Qwen4-35B-A3B (measured:
        /// about half its device-only writing speed there).
        expert_cache_floor_bytes: Opt<Bytes> = None, NO_RULE, EXPERT_MODELS, [Visible, Patchable, ReloadRequired, Scoped];
        /// The expert cache's fixed part, the pinned hot set: the
        /// calibration-hottest experts held in the cache for the whole load,
        /// outside its LRU, with no copy in the expert pool in host RAM:
        /// whole experts, hottest first, until they reach this many bytes.
        /// The pool takes that much less RAM; the LRU has those slots fewer
        /// (Flash-Next on the 5090: nothing measurable at 1 GiB, ~1% of
        /// three-lane decode at 2 GiB). 0, the default, names nothing:
        /// `expert_lru_bytes` splits the cache if set, else the whole cache is
        /// the LRU. Not with `expert_lru_bytes`; the `rtx5090` profile fixes 2 GiB
        /// of Flash-Next's. A card that holds every expert keeps none in RAM
        /// anyway and ignores it.
        pinned_expert_bytes: Bytes = 0, NO_RULE, EXPERT_MODELS, [Visible, Patchable, ReloadRequired, Scoped];
        /// The expert cache's LRU: the bytes of the cache whose experts move,
        /// each with its copy in the expert pool in host RAM. The LRU keeps at
        /// least this much, and the fixed part takes the rest, hottest whole
        /// experts first; never less than the widest decode step's slots
        /// while anything writes (while a prompt is read on the loan below,
        /// that step's selection). With the solo read's loan (a solo width wider than the prefill
        /// chunk, on a load that lends its ring) a prompt read at that width
        /// while no lane decodes borrows the scratch the width adds from the
        /// LRU, for its span alone, and gives it back before any lane decodes:
        /// while anything writes the LRU holds these bytes, less what slot
        /// sizes round away, and the plan's LRU is them less the loan.
        /// Not with `pinned_expert_bytes`. Unset, the profile's for the model
        /// and the card, else the whole cache is the LRU. A card that holds
        /// every expert ignores it.
        expert_lru_bytes: Opt<Bytes> = None, NO_RULE, EXPERT_MODELS, [Visible, Patchable, ReloadRequired, Scoped];
        /// The expert cache follows the decode traffic across its
        /// eight K-class pools: an extent of slots moves from the donor, the
        /// class whose demand misses it would save the fewest bytes of, to the
        /// recipient, the class it would save the most, so a text whose routing leans on one class
        /// (a JSON array on the K = 2 experts) stops missing there while the
        /// other pools idle. The pools' bytes never change, nor does any
        /// output. `off` keeps the split made at load for the whole load. A
        /// card that holds every expert ignores it, as the 27B does.
        expert_rebalance: Bool = super::DEFAULT_EXPERT_REBALANCE, NO_RULE, EXPERT_MODELS, [Visible, Patchable, ReloadRequired, Scoped];
        /// The decode rounds from one rebalancing check to the next; a check
        /// moves at most one extent.
        expert_rebalance_rounds: Rounds = super::DEFAULT_EXPERT_REBALANCE_ROUNDS, between(1, 1_000_000), EXPERT_MODELS,
            [Visible, Patchable, ReloadRequired, Scoped];
        /// The expert cache's unit of movement, the extent: at most these
        /// bytes, as many whole slots of its class as fit. A rebalancing check
        /// moves one, and a class's evictions count toward the misses one more
        /// extent would save back over an extent's slots. The staging ring's
        /// lent slots (`expert_lend`) are cut into extents of it too, with
        /// rebalancing off as well.
        expert_extent_bytes: Bytes = super::DEFAULT_EXPERT_EXTENT_BYTES,
            between(super::MIN_EXPERT_EXTENT_BYTES as i64, super::MAX_EXPERT_EXTENT_BYTES as i64), EXPERT_MODELS,
            [Visible, Patchable, ReloadRequired, Scoped];
        /// How many times the donor class's missed bytes the recipient
        /// class's must reach for an extent to move.
        expert_rebalance_ratio: Decimal = super::DEFAULT_EXPERT_REBALANCE_RATIO_PERMILLE, decimal(1.0, 1000.0), EXPERT_MODELS,
            [Visible, Patchable, ReloadRequired, Scoped];
        /// The floor of a move, 0 to 1: the share of the extent's bytes the
        /// recipient class's missed bytes since the last check must reach for
        /// the extent to move. Against a donor that missed nothing the ratio
        /// holds nothing back, and `0` lets one miss move an extent.
        expert_rebalance_min_gain: Fraction = super::DEFAULT_EXPERT_REBALANCE_MIN_GAIN_PERMILLE, NO_RULE, EXPERT_MODELS,
            [Visible, Patchable, ReloadRequired, Scoped];
        /// The prefill staging ring (two layers of the experts outside the
        /// cache's fixed part, read only by a prefill and an image encode;
        /// 1.57 GB for Flash-Next on the RTX 5090) is lent to the expert cache while no prefill runs, and goes
        /// back before the next prefill or encode: decode then has that
        /// many bytes more of cache. A hand-back evicts each K-class pool's
        /// coldest experts, which a cache that never lent would not hold
        /// either, and copies the rest out of the ring on the card. Lending
        /// changes no output, nor any VRAM line or the KV pool. Lent slots are
        /// cut into extents of `expert_extent_bytes`. `off` keeps the ring for
        /// prefills alone, and with no lending no solo read's loan runs: on
        /// Qwen4-35B-A3B whose experts stream, `auto`'s solo width then stays
        /// at the prefill chunk (lending on, `auto` takes 16,384 over a 16 GB
        /// card's 2,048-token chunk), and its long prompts read at that width,
        /// which may move their bits. A card that holds every expert has no ring and ignores
        /// it, as the 27B does.
        expert_lend: Bool = super::DEFAULT_EXPERT_LEND, NO_RULE, EXPERT_MODELS, [Visible, Patchable, ReloadRequired, Scoped];
        /// The decode rounds with no prefill before the ring is lent; 0 lends
        /// it at the first round after every prefill.
        expert_lend_after_rounds: Rounds = super::DEFAULT_EXPERT_LEND_AFTER_ROUNDS, between(0, 1_000_000), EXPERT_MODELS,
            [Visible, Patchable, ReloadRequired, Scoped];
        /// The 27B's adaptation (ADR 0063): at more than one decode lane, a
        /// context the load lowers is kept only when the KV pool holds it and
        /// a spare reservation of this many tokens, room for a second request;
        /// 0, one sequence is enough. At one lane the plan's own floor decides.
        adapt_spare_tokens: Tokens = super::DEFAULT_ADAPT_SPARE_TOKENS, NO_RULE, QWEN38_ONLY, [Visible, Patchable, ReloadRequired];
        /// Who pays when an expert model's every expert and one full
        /// sequence do not fit the VRAM budget together (ADR 0063): of the
        /// shortfall, the bytes by which they pass it at the context the
        /// profile or the default gave, the context pays 100 less this
        /// percent, lowered `model.adapt_context_step` at a time by the
        /// fewest steps that save that share, and the experts the rest,
        /// offloaded to host memory. 0: the context pays, down to one step,
        /// then the experts; 100: the experts pay, the context is never
        /// lowered. A context or a KV pool you set is never lowered: beside
        /// either the priority is ignored, and the load's plan line says so.
        context_priority: Percent = super::DEFAULT_CONTEXT_PRIORITY, between(0, 100), EXPERT_MODELS,
            [Visible, Patchable, ReloadRequired, Scoped];
        /// The prompt chunk graphs' line of the VRAM plan (GitHub #951): the
        /// shapes of a prompt chunk the load keeps a graph's exec of, 1 or 2
        /// (the running one, and the next chunk's of a new shape), each
        /// planned at `prefill_graph_exec_bytes`. The load holds its execs
        /// within the line; one that does not fit runs its chunk eagerly.
        /// A load with a DFlash2 drafter runs the chunks its drafter's window
        /// keeps nothing of as graphs, and the others eagerly.
        prefill_graph_slots: Slots = super::DEFAULT_PREFILL_GRAPH_SLOTS,
            between(1, ignis_core::vram::PREFILL_GRAPH_SLOTS_MAX as i64), EXPERT_MODELS, [Visible, Patchable, ReloadRequired, Scoped];
        /// The device memory one exec of a prompt chunk's graph is planned to
        /// take on the VRAM plan's line (GitHub #951): 12 MiB. On the RTX
        /// 5090 one of Qwen4-35B-A3B's took 4 to 12 MiB at chunks of 2,048 to
        /// 12,288 tokens and 12 to 16 at 16,384 (GitHub #1024). Which two
        /// graphs the line holds at once goes by their kernels
        /// (`prefill_graph_node_bytes`). Counted in whole 2 MiB pages.
        prefill_graph_exec_bytes: Bytes = super::DEFAULT_PREFILL_GRAPH_EXEC_BYTES, at_least(1), EXPERT_MODELS,
            [Visible, Patchable, ReloadRequired, Scoped];
        /// What one node (one kernel launch) of a prompt chunk's graph is
        /// planned to take of that line, in bytes (GitHub #1024): the load
        /// keeps two graphs at once where they fit the line, planned at all
        /// their nodes times this and `prefill_graph_margin_bytes`, once, in
        /// whole 2 MiB pages, so it runs the same chunks as graphs at every
        /// start. 2,400 bytes, at which, with the margin's default, every
        /// reading of the RTX 5090 is planned at no less than it took; the
        /// default line then holds two graphs of 6,553 kernels in all.
        prefill_graph_node_bytes: Bytes = super::DEFAULT_PREFILL_GRAPH_NODE_BYTES, between(1, u32::MAX as i64), EXPERT_MODELS,
            [Visible, Patchable, ReloadRequired, Scoped];
        /// What the prompt chunk graphs kept at once are planned to take of
        /// that line past their nodes, together, in bytes (GitHub #1024):
        /// 9 MiB. The same first graph took 4 MiB at some starts and 10 at
        /// others on the RTX 5090. 0 plans the graphs at their nodes alone.
        prefill_graph_margin_bytes: Bytes = super::DEFAULT_PREFILL_GRAPH_MARGIN_BYTES, between(0, u32::MAX as i64), EXPERT_MODELS,
            [Visible, Patchable, ReloadRequired, Scoped];
    }
}

config_group! {
    /// Prompt reuse across requests and the KV-RAM host tier it keeps state
    /// in (the arena is prompt reuse's, not the VRAM pool's).
    ReuseGroup = "reuse" {
        /// Cross-request state reuse. Off, no prompt checkpoint is captured
        /// or claimed, and no prefix is shared unless `retained_device` or
        /// `retained_host` gives slots for it.
        prompt: Bool = super::DEFAULT_PROMPT_REUSE, NO_RULE, ALL, [Visible, Patchable, ReloadRequired, Scoped];
        /// Retained slots in VRAM, reserved in the VRAM plan and handed out
        /// first, each a device-to-device copy per capture and per claim.
        /// Unset, 0, unless a profile gives some: `rtx-24gb` does, for the
        /// 27B. With prompt reuse off a profile's count is not reserved, and
        /// a named one shares heads between live siblings only.
        retained_device: Opt<Slots> = None, NO_RULE, ALL, [Visible, Patchable, ReloadRequired, Scoped];
        /// Retained slots in one pinned host block reserved at start, ~222
        /// MiB each, a PCIe copy per capture and per claim. Unset, the
        /// model's own: two per decode lane on the 27B, 8 on Flash-Next and
        /// Qwen4-35B-A3B; 0 with prompt reuse off.
        retained_host: Opt<Slots> = None, NO_RULE, ALL, [Visible, Patchable, ReloadRequired, Scoped];
        /// Idle seconds after which a main-conversation checkpoint in KV-RAM
        /// ranks as a subagent's. Needs prompt reuse on.
        retained_interactive_ttl: Secs = super::DEFAULT_RETAINED_INTERACTIVE_TTL_SECS, NO_RULE, ALL,
            [Visible, Patchable, ReloadRequired, Scoped];
        /// The KV-RAM host tier's budget: page-locked whole at start and held
        /// for the life of the load, so it is RAM the process holds even idle
        /// (and the figure Windows reports as its shared GPU memory). 0
        /// disables the tier.
        kv_host_pool_bytes: Bytes = super::DEFAULT_HOST_POOL_BYTES, NO_RULE, ALL, [Visible, Patchable, ReloadRequired, Scoped];
    }
}

config_group! {
    /// The runtime model switch (spec model-switch/01): how a switch drains,
    /// and which models a request may switch to by naming them.
    SwitchGroup = "switch" {
        /// How long a model switch lets the old model's running requests
        /// finish before it cancels them, in seconds; 0 cancels them at once.
        drain_timeout: Secs = super::DEFAULT_SWITCH_DRAIN_TIMEOUT_SECS, between(0, super::MAX_SWITCH_DRAIN_TIMEOUT_SECS as i64), ALL,
            [Visible, Patchable];
        /// Whether a request whose model names another model `known_models`
        /// lists switches the server to it, then is served on it. Off refuses
        /// it as an unknown model is. An explicit switch is not affected.
        allow_implicit: Bool = super::DEFAULT_ALLOW_MODEL_SWITCH, NO_RULE, ALL, [Visible, Patchable];
        /// The models a request may switch to by naming them, each with the
        /// artifact it loads from: `<id>=<path>` (the flag is repeatable, the
        /// env var takes `;`-separated pairs, a file a map). The model the
        /// server starts on joins them once its load says its id.
        known_models: KnownModels = BTreeMap::new(), NO_RULE, ALL, [Visible, Patchable];
    }
}

config_group! {
    /// Speculative decoding, and the decode lanes.
    SpecGroup = "spec" {
        /// The speculative backend: `dflash2` (a DFlash2 drafter: the 27B's,
        /// every profile's but `rtx-12gb`'s, or Qwen4-35B-A3B's, opt-in, its
        /// container beside the artifact or its `.ignis` file's part; Flash-Next
        /// has none and refuses it), `mtp` (a model's own MTP head: the 27B's,
        /// `rtx-12gb`'s and opt-in elsewhere, or Flash-Next's or
        /// Qwen4-35B-A3B's, every built-in profile's for it, with its
        /// companion container beside the artifact), or `off`. Unset, no
        /// speculation.
        backend: Opt<SpecBackend> = None, Validator::OneOf(&["dflash2", "mtp", "off"]), ALL, [Visible, Patchable, ReloadRequired, Scoped];
        /// The draft window, the most drafts a lane verifies: 1..=15 with
        /// `dflash2` on the 27B, required where no profile gives the 27B one
        /// (every built-in profile does, and `dflash2` named for every model
        /// takes the 27B's); past 7 the 27B's verify rounds take a base or an
        /// extended round shape. With `dflash2` on Qwen4-35B-A3B 1..=7, named
        /// for it or for every model: a window a profile gives its MTP head is
        /// not the drafter's. With `mtp` on the 27B 0..=7 (default 7,
        /// where 0 loads no speculation), on Flash-Next and Qwen4-35B-A3B
        /// 1..=7 (default 2).
        /// Ignored with no backend and under `off`.
        draft_tokens: Opt<Tokens> = None, between(0, ignis_core::WIDEST_DRAFT_TOKENS as i64), ALL, [Visible, Patchable, ReloadRequired, Scoped];
        /// Flash-Next's and Qwen4-35B-A3B's draft row budget: the rows a
        /// verify round takes across lanes, 0 (= 8) or 2..=32, either drafter;
        /// past 8, five to eight lanes draft too, where at 8 they run
        /// one-token rounds. Unset, 8, but for Qwen4-35B-A3B's MTP head
        /// where a round past 8 rows takes its dense matrices in one
        /// launch a product (the matrices in
        /// FP8, not `model.dense_six_bit`): 32 there, its draft length
        /// allotting within them (`draft_length_rows`, GitHub #986).
        draft_rows: Opt<DraftRows> = None, between(0, ignis_core::speculation::FLASH_NEXT_MAX_VERIFY_ROWS as i64), EXPERT_MODELS,
            [Visible, Patchable, ReloadRequired, Scoped];
        /// Qwen4-35B-A3B's draft length (GitHub #829, #833): what one
        /// verified draft column adds to a round's time, as a share of the
        /// time of a round that verifies none, 0 to 1, for each lane of the
        /// round (GitHub #834: a column is a row for each). Each round its
        /// lanes verify the number of their drafters' drafts that pays for
        /// its columns at this cost over all of them, by the chance the
        /// drafter states for each, a lane alone its own, up to four lanes
        /// within `draft_length_rows` rows a round (past 8 a round cost the RTX 5090 about
        /// 1.6 times a round of 8 in the launches of 8 rows measured before
        /// GitHub #983; from five lanes, one draft each where the
        /// row budget leaves it); `0` verifies the whole window every round. The default is the RTX 5090's measurement.
        /// DFlash2 under `draft_round_costs: rtx5090` (the `rtx5090`
        /// profile's) prices a round of one to four lanes at its measured
        /// time instead, past 8 rows where it pays. The MTP head (GitHub
        /// #986) prices a round by its rows: this cost each row past the
        /// first up to 8 rows, as a share of a round of one row, and past
        /// them `draft_wide_round_cost` and `draft_wide_row_cost`. A speed
        /// setting: every length commits the target's text, a round's
        /// width below `draft_launch_rows` rows moving no bit of a row; from them a row's last bits are those of
        /// the round's one-launch FP8 products (GitHub #983, ADR 0056). Read by both of
        /// Qwen4-35B-A3B's drafters, DFlash2 and the MTP head (which also
        /// stops its chain at it, beside `draft_step_cost`); on Flash-Next,
        /// whose head scores the whole head and states no chance, it is
        /// ignored.
        draft_column_cost: Decimal = ignis_core::speculation::DraftLength::DEFAULT_COLUMN_COST_MILLI, decimal(0.0, 1.0),
            EXPERT_MODELS, [Visible, Patchable, ReloadRequired, Scoped];
        /// Qwen4-35B-A3B's MTP head (GitHub #833): what one more step of its
        /// chain adds to a round's time, as a share of the time of a round
        /// of one row (GitHub #986), 0 to 1. Each round the requests draft
        /// one more token together, one request as several, while a longer
        /// window, each request's later drafts taken as often as its last,
        /// would commit more tokens for the round's price than the best
        /// window they hold, up to the window and within
        /// `draft_length_rows`: its rows at `draft_column_cost`, past 8 rows
        /// at `draft_wide_round_cost` and `draft_wide_row_cost`, and this
        /// cost for each step the chain drafted. The default is the RTX
        /// 5090's measurement: 0.22 ms against 3.0 for a round of one row; `0` counts the rows alone, and a
        /// `draft_column_cost` of `0` drafts and verifies the whole window
        /// every round. A speed setting only. Read by the MTP head on
        /// Qwen4-35B-A3B alone: DFlash2 proposes its whole block, and on
        /// Flash-Next it is ignored.
        draft_step_cost: Decimal = ignis_core::speculation::MTP_CHAIN_STEP_COST_MILLI, decimal(0.0, 1.0),
            EXPERT_MODELS, [Visible, Patchable, ReloadRequired, Scoped];
        /// Qwen4-35B-A3B's MTP head (GitHub #986): what a verify round past
        /// 8 rows costs before its rows, as a share of the time of a round
        /// of one row, 0 to 10. Such a round takes its dense matrices in one
        /// launch a product, so
        /// its time is this base and `draft_wide_row_cost` a row, where up to
        /// 8 rows it is `draft_column_cost` a row. The default is the RTX
        /// 5090's measurement with the NVFP4 file: 6.9 ms against 3.0 for a
        /// round of one row. An RTX 30 or RTX 40 card takes 0.96 where no one
        /// names it, the RTX 3090's measurement with the trellis file. A
        /// speed setting only. Read by the MTP head on
        /// its draft vocabulary alone: with a `draft_column_cost` of `0`,
        /// beside DFlash2 and on Flash-Next it is ignored.
        draft_wide_round_cost: Decimal = ignis_core::speculation::MTP_WIDE_ROUND_COST_MILLI, decimal(0.0, 10.0),
            EXPERT_MODELS, [Visible, Patchable, ReloadRequired, Scoped];
        /// Qwen4-35B-A3B's MTP head (GitHub #986): what each row of a verify
        /// round past 8 rows adds to its time, beside
        /// `draft_wide_round_cost`, as a share of the time of a round of one
        /// row, 0 to 1. The default is the RTX 5090's measurement with the
        /// NVFP4 file: 0.21 ms a row against 3.0 for a round of one row. An
        /// RTX 30 or RTX 40 card takes 0.058 where no one names it, the RTX
        /// 3090's measurement with the trellis file. A speed setting only. Read by the MTP head on its draft vocabulary
        /// alone: with a `draft_column_cost` of `0`, beside DFlash2 and on
        /// Flash-Next it is ignored.
        draft_wide_row_cost: Decimal = ignis_core::speculation::MTP_WIDE_ROW_COST_MILLI, decimal(0.0, 1.0),
            EXPERT_MODELS, [Visible, Patchable, ReloadRequired, Scoped];
        /// Qwen4-35B-A3B's verify rounds (GitHub #987): the rows from which
        /// a round takes its dense FP8 matrices and its hyper-connection
        /// mixes in one launch a product on the tensor cores, 2 to 9 (in a
        /// round of 2 to 4 rows the mix before the MoE keeps its own). A
        /// round of fewer rows takes them a row at a time, and its rows keep
        /// the bits of the same rows decoded without speculation; from this
        /// many a row's last bits are the one launch's (GitHub #983, ADR
        /// 0056), the same at every width. The default, 9, is the rounds
        /// past the decode route's 8 rows: on an RTX 5090 a round within
        /// them is slower in one launch (8 rows: 10.0 ms against 7.8). An RTX
        /// 30 or RTX 40 card takes 2 where no one names it: its scalar cores
        /// take a row at a time far slower (an RTX 3090, 8 rows: 27.8 ms
        /// against 19.4 in one launch), and one request writes code 16%
        /// faster. A speed setting. Read under both of Qwen4-35B-A3B's
        /// drafters where its dense matrices are in FP8 (not with
        /// `model.dense_six_bit`); on Flash-Next it is ignored.
        draft_launch_rows: Rows = ignis_core::speculation::VERIFY_LAUNCH_FROM_ROWS,
            between(ignis_core::speculation::VERIFY_LAUNCH_FROM_ROWS_MIN as i64, ignis_core::speculation::VERIFY_LAUNCH_FROM_ROWS as i64), EXPERT_MODELS,
            [Visible, Patchable, ReloadRequired, Scoped];
        /// Qwen4-35B-A3B's draft length (GitHub #869): the rows a round is
        /// allotted within, 2 to 32. Each round its lanes verify, of the
        /// windows whose rows (lanes x (drafts + 1)) stay within this many,
        /// the one that pays at `draft_column_cost`, at least one draft each
        /// however many lanes share the round. The default is the decode
        /// route's 8 rows: past them a round cost the RTX 5090 about 1.6
        /// times a round of 8 in the launches of 8 rows measured before
        /// GitHub #983, so up to four lanes stay within them whatever
        /// the row budget. Unset, the MTP head where a round past 8
        /// rows takes its dense matrices in one launch a product (the
        /// matrices in FP8) takes the row budget
        /// (`draft_rows`, 32 unset), its rounds priced by their rows (GitHub
        /// #986); elsewhere it keeps 8. A round stays within the row budget
        /// (`draft_rows`) too. Rounds of one to four lanes priced at measured
        /// times (`draft_round_costs`) choose among the windows measured
        /// instead, past 8 rows where they pay. A speed setting: below `draft_launch_rows` rows a round's width moves no
        /// bit of a row; from them a row's last bits are those of the round's one-launch FP8
        /// products (GitHub #983, ADR 0056). Read by both of Qwen4-35B-A3B's drafters where they
        /// state a chance for their drafts (DFlash2, and the MTP head on its
        /// draft vocabulary); with a `draft_column_cost` of `0`, and on
        /// Flash-Next, it is ignored.
        draft_length_rows: Rows = ignis_core::speculation::DraftLength::DEFAULT_ROWS,
            between(2, ignis_core::speculation::FLASH_NEXT_MAX_VERIFY_ROWS as i64), EXPERT_MODELS,
            [Visible, Patchable, ReloadRequired, Scoped];
        /// Qwen4-35B-A3B's DFlash2 draft length (GitHub #890): what it
        /// prices a round at. `linear`, the default, prices each verified
        /// draft column at `draft_column_cost` for each lane of the round,
        /// within `draft_length_rows`. `rtx5090` prices a round of one to
        /// four lanes at the time measured on the RTX 5090 for its lanes and
        /// its drafts, within 16 rows, the `rtx5090` profile's, read again
        /// with a round past 8 rows in one launch (GitHub #984): past 8 rows a
        /// round's time still takes a step that a column cost cannot see, so rounds of two to four lanes
        /// verify past 8 rows where their drafts pay for it, whatever
        /// `draft_length_rows`, and within 8 where they do not; a round stays
        /// within the row budget (`draft_rows`), so past 8 rows only beside a
        /// wider one (`16`). From five lanes, the column cost. A speed setting:
        /// below `draft_launch_rows` rows a round's width moves no bit of a row; from them a row's last bits are
        /// those of the round's one-launch FP8 products (GitHub #983, ADR
        /// 0056). Read by DFlash2
        /// alone, where it states a chance for its drafts: with a
        /// `draft_column_cost` of `0`, beside the MTP head, whose rounds are
        /// priced by their rows, and on Flash-Next, it is ignored.
        draft_round_costs: DraftRoundCostsKind = ignis_core::speculation::DraftRoundCosts::Linear,
            Validator::OneOf(&ignis_core::speculation::DraftRoundCosts::NAMES), EXPERT_MODELS,
            [Visible, Patchable, ReloadRequired, Scoped];
        /// Qwen4-35B-A3B's draft vocabulary (GitHub #829, #869): on, a draft
        /// step of either drafter scores the head's rows of the list built
        /// into ignis for the model, 81,878 of its 248,320 tokens; off, the
        /// whole head, as Flash-Next drafts. The verify round reads the whole
        /// head either way, so every committed token is the model's own
        /// choice. Off, the MTP head states
        /// no chance for its drafts: it drafts and verifies its whole window
        /// every round, and the draft length's settings are ignored for it;
        /// DFlash2 still verifies the drafts that pay. A speed setting only,
        /// to measure the list on text it holds least, such as Japanese. On
        /// Flash-Next, which has no list, it is ignored.
        draft_vocab: Bool = true, NO_RULE, EXPERT_MODELS, [Visible, Patchable, ReloadRequired, Scoped];
        /// The decode lanes: the sequences a model decodes at once. On the
        /// 27B each lane reserves its state (~233 MB with `dflash2` under
        /// hq-e8-2b) and its share of the round buffers, and takes two of the
        /// default host retained slots. On Flash-Next they decode sharing the
        /// KV pool — min(524,288 tokens, lanes x `max_context`), never below
        /// one `max_context` and a page per retained slot. Unset, the model's
        /// own: 8 on the 27B, 3 on Flash-Next.
        decode_lanes: Opt<Lanes> = None, between(1, ignis_core::N_DECODE_LANES as i64), ALL, [Visible, Patchable, ReloadRequired, Scoped];
        /// The drafter's proposal head: `full` (the target's output head),
        /// `shortlist` (the artifact's Q4 head over the 131,072 most frequent
        /// tokens, ~357 MB more VRAM) or `auto` (`full` on every card class: the
        /// shortlist frees no VRAM and measured slower). DFlash2's alone:
        /// ignored with no backend, under `off` and beside `mtp`, whose one
        /// head is `full`, on either model. Unset, `full`.
        draft_head: Opt<DraftHead> = None, Validator::OneOf(&["full", "shortlist", "auto"]), ALL, [Visible, Patchable, ReloadRequired, Scoped];
        /// How the 27B's DFlash2 rounds and Qwen4-35B-A3B's MTP head's draft
        /// and accept for a request that samples (ADR 0090): `fixed`, the fixed draft, the drafter's single
        /// best draft taken with the target's probability of it, or
        /// `sampled`, the sampled draft, a draft drawn from the drafter's own
        /// distribution and taken by the ratio of the two distributions. Both
        /// keep the text distributed as the model's sampler draws it; a
        /// seed's text differs between them. Greedy requests draft and accept
        /// the same way under either. The default is `sampled` (GitHub #578);
        /// `fixed`, the rule of earlier releases, stays for a comparison or a
        /// way back. Read by the 27B's `dflash2` and by Qwen4-35B-A3B's `mtp`
        /// on its draft vocabulary (GitHub #976): beside any other drafter,
        /// with `draft_vocab` off, with no backend and under `off`, it and
        /// the two settings below are ignored.
        draft_rule: DraftRuleKind = DraftRule::Sampled, Validator::OneOf(&DraftRule::NAMES), DRAWN_DRAFT_MODELS,
            [Visible, Patchable, ReloadRequired];
        /// Under `sampled`, the drafter's temperature as a factor of the
        /// request's: a request at temperature T drafts at this times T, so
        /// the draft sharpens as the request does. A speed setting only.
        drafter_temperature_factor: Decimal = 900, decimal(0.0, 4.0), DRAWN_DRAFT_MODELS, [Visible, Patchable, ReloadRequired];
        /// Under `sampled`, the drafter's top-p over its candidates: the
        /// smallest set of them holding this share of its probability. A
        /// speed setting only.
        drafter_top_p: Decimal = 950, decimal(0.0, 1.0), DRAWN_DRAFT_MODELS, [Visible, Patchable, ReloadRequired];
        /// The shape rule's entry: past 7 drafts, where each of the 27B's
        /// DFlash2 verify rounds runs at the base shape (8 columns a lane) or
        /// the extended one (the window + 1), the drafts of a base round's
        /// full 7 a lane must have taken to ask the extended shape for its
        /// next round, 1..=7. Each lane takes its shape from the lanes' asks
        /// by `shape_policy`; a round of 8 lanes is never extended. A speed
        /// setting only: either shape commits the target's text.
        shape_enter_accepted: Tokens = ignis_core::ShapeRule::DEFAULT_ENTER_ACCEPTED,
            between(1, ignis_core::BASE_SHAPE_DRAFT_TOKENS as i64), QWEN38_ONLY, [Visible, Patchable, ReloadRequired];
        /// The shape rule's stay: the drafts an extended round must take for
        /// its lane to keep asking the extended shape, 1 to the draft window
        /// (a value past it is refused, naming the window: no extended round
        /// could take it). A lane that takes fewer asks the base shape again.
        /// A speed setting only.
        shape_stay_accepted: Tokens = ignis_core::ShapeRule::DEFAULT_STAY_ACCEPTED,
            between(1, ignis_core::DFLASH2_MAX_DRAFT_TOKENS as i64), QWEN38_ONLY, [Visible, Patchable, ReloadRequired];
        /// The shape policy, which turns the lanes' asks into a round's shape
        /// past 7 drafts: `aggregate` runs a round of 2 to 4 lanes extended
        /// when the drafts its asking lanes are expected to take past
        /// position 7 exceed what the wider round costs every lane in it, so
        /// a lane that does not ask pays for its neighbour when the round as
        /// a whole gains; `all` only when every lane asks, so no lane pays
        /// for another; `mixed` grants the extended shape lane by lane, at 2
        /// to 7 lanes, the highest expected gain first, each when the drafts
        /// the lane is expected to take past position 7 exceed what its 8
        /// more columns cost every lane, within 64 columns, so a round may
        /// mix both shapes (only at 15 drafts, on either artifact: any other
        /// load runs `aggregate`, as a WARN at load says). A lane alone
        /// runs at the shape it asks under each. The `rtx5090` profile gives
        /// `mixed` to the NVFP4 artifact, measured on that card (a trellis
        /// artifact runs `aggregate` under it, or under a profile of your own,
        /// unless `mixed` is named; `config generate` leaves it to the
        /// profile); every other profile gives `aggregate`. A speed setting only.
        shape_policy: ShapePolicyKind = ignis_core::ShapePolicy::Aggregate, Validator::OneOf(&ignis_core::ShapePolicy::NAMES),
            QWEN38_ONLY, [Visible, Patchable, ReloadRequired];
        /// Under `aggregate` and `mixed`, the verify rounds of its own, the most recent,
        /// a lane's expectations are read over: the tokens it takes a base
        /// round, and the drafts past position 7 its extended rounds take. A
        /// lane that asks with no extended round among them is granted one.
        /// Provisional. A speed setting only.
        shape_estimate_rounds: Rounds = ignis_core::ShapeEstimate::DEFAULT_ROUNDS,
            between(1, ignis_core::SHAPE_ESTIMATE_MAX_ROUNDS as i64), QWEN38_ONLY, [Visible, Patchable, ReloadRequired];
        /// The cost table: at 1 to 7 lanes, the period of the round with 1,
        /// 2, ... of them extended over the base round's, each 1 to 2, seven
        /// rows of 1, 2, 3, 4, 3, 2 and 1 ratios (as many extended lanes as 64
        /// columns hold), `/` between rows: what the wider round costs every
        /// lane in it. `aggregate` reads the uniform entries (every lane
        /// extended, at 1 to 4 lanes), `mixed` every one. Four ratios alone,
        /// the form before the table, are the uniform entries, the rest the
        /// loaded artifact's. `auto`, the default, is the loaded artifact's own
        /// table, which the load's `ignis.model.loaded` line names: the NVFP4
        /// artifact's and the trellis artifact's (the 16 GB and 24 GB
        /// profiles'), each measured on the RTX 5090 against base rounds
        /// measured beside it, at about 3.5-5K tokens of context (the ratio
        /// grows with context, less where the extended round decodes its
        /// window once for both chunks: at 253,440 tokens on one lane 1.265,
        /// measured served, against 1.48 with a decode a chunk, so at long
        /// context the table leans conservative at 2 to 4 lanes if they follow
        /// one lane, unmeasured),
        /// the NVFP4 artifact's uniform entries its
        /// served timing's; where a mixed entry measured below the entry
        /// before it in its row, above its row's uniform entry or under 1, it
        /// is held at that bound (ADR 0106). Unmeasured on other cards, the
        /// trellis artifact's indicative for the 16 GB and 24 GB cards.
        /// The one-lane entry is not read: a lane alone runs at the shape it
        /// asks. A speed setting only.
        shape_period_ratios: PeriodRatios = ignis_core::PeriodTableSetting::Auto, NO_RULE, QWEN38_ONLY,
            [Visible, Patchable, ReloadRequired];
    }
}

config_group! {
    /// The vision tower: the 27B's, in its container, and Flash-Next's and
    /// Qwen4-35B-A3B's, in the vision companion beside its container or a part
    /// of its `.ignis` file (ADR 0087).
    VisionGroup = "vision" {
        /// Load the vision tower and reserve its workspace. Flash-Next's and
        /// Qwen4-35B-A3B's need their vision companion beside the artifact or
        /// in its `.ignis` file, and a start without it is refused naming the
        /// file. Per family: the built-in profiles turn it on for the 27B, and
        /// `rtx5090` for Qwen4-35B-A3B too.
        enabled: Bool = false, NO_RULE, VISION_MODELS, [Visible, Patchable, ReloadRequired, Scoped];
        /// Merged vision tokens per request. An image over it is shrunk to
        /// fit, aspect kept; refused only when its aspect ratio cannot fit.
        /// Images that total over it lose the oldest, a block of half of it
        /// at a time, each read as a line of text where it was. Needs vision
        /// on.
        max_tokens: Tokens = ignis_core::DEFAULT_VISION_MAX_TOKENS, between(1, ignis_core::VISION_MAX_TOKENS_LIMIT as i64), VISION_MODELS,
            [Visible, Patchable, ReloadRequired, Scoped];
        /// Encoded images kept for reuse, in MiB, where `vision.residency`
        /// puts the pool: VRAM, or pinned host RAM under `host`. Unset, one
        /// envelope-wide embedding; a pool below that is raised to it. Needs
        /// vision on.
        embedding_pool_mib: Opt<Mib> = None, between(1, super::MAX_VISION_EMBEDDING_POOL_MIB as i64), VISION_MODELS,
            [Visible, Patchable, ReloadRequired, Scoped];
        /// Where the vision tower's weights and the embedding pool live:
        /// `device`, in VRAM for the life of the load (today's encode
        /// latency), or `host`, in pinned host RAM, the weights copied to the
        /// GPU for each image encode (the tower, ~300 MB on the 27B and ~480 MB
        /// on Flash-Next and Qwen4-35B-A3B, and the pool less VRAM, so more KV
        /// pool, a few ms more an encode). A `host` start the host RAM
        /// cannot hold is refused, never moved to the device. Needs vision on.
        residency: VisionResidencyKind = ignis_core::VisionResidency::default(), Validator::OneOf(&ignis_core::VisionResidency::NAMES), VISION_MODELS,
            [Visible, Patchable, ReloadRequired, Scoped];
    }
}

config_group! {
    /// How image parts are acquired.
    MediaGroup = "media" {
        /// Fetch image URLs on private, loopback, link-local, multicast and
        /// CGNAT addresses. Off, so an exposed server cannot be used to probe
        /// the operator's LAN. Needs vision on.
        allow_private_network: Bool = false, NO_RULE, VISION_MODELS, [Visible, Patchable, ReloadRequired, Scoped];
        /// Prepared images kept for reuse, in MiB; 0 keeps none. Needs vision
        /// on.
        cache_mib: Mib = super::DEFAULT_MEDIA_CACHE_MIB as u64, between(0, super::MEDIA_CACHE_MIB_LIMIT as i64), VISION_MODELS,
            [Visible, Patchable, ReloadRequired, Scoped];
    }
}

config_group! {
    /// The image model's serving (spec image-model/05, ADR 0050): its job
    /// queue, what one request may ask for, the condition budget, prompt
    /// enhancement. Read while any model is loaded — a text model is the
    /// enhancer — so every family takes them, and each changes live.
    ImageGroup = "image" {
        /// The image jobs that may wait behind the one running, in order; one
        /// more is refused `503 engine_full` with `Retry-After`. 0 runs one
        /// at a time with none waiting.
        queue_depth: Jobs = 4, between(0, 64), ALL, [Visible, Patchable];
        /// The most images one request may ask for (`n`), made one after
        /// another over the job's one condition prefix.
        max_n: Images = 10, between(1, 64), ALL, [Visible, Patchable];
        /// Lossless PNG compression for generated images, connector previews
        /// and prompt enhancement's condition images: fast saves host CPU
        /// time, potentially writing larger PNGs; balanced restores the
        /// previous compression. Both preserve every RGBA pixel.
        png_compression: PngCompressionKind = PngCompression::Fast, NO_RULE, ALL, [Visible, Patchable];
        /// The most condition images one edit may send. At most 10, what the
        /// image model's encoder holds.
        max_condition_images: Images = 10, between(1, 10), ALL, [Visible, Patchable];
        /// The largest a condition image may decode to, in Mi pixels
        /// (1,048,576 pixels, a 1024x1024 image, each); a larger one is
        /// refused. A condition image is encoded at 1024x1024 of area at
        /// most, so 16 — a 16-megapixel photo, 64 MiB decoded — takes any
        /// phone camera's own output and bounds what one condition image
        /// decodes to.
        max_condition_mipx: Mipx = 16, between(1, 64), ALL, [Visible, Patchable];
        /// The most edits that decode their condition images at once; the
        /// others wait their turn. Each holds one image's frames on each of
        /// its `max_condition_decode_threads` threads while it decodes, and
        /// the queue runs one job at a time, so more side by side buy
        /// memory, not throughput.
        max_condition_decodes: Jobs = 1, between(1, 16), ALL, [Visible, Patchable];
        /// The most host threads one edit decodes and resizes its condition
        /// images on, one image each, never more than it sends or the host
        /// has cores; 1 takes them one after another. Each thread holds one
        /// image at a time, about 100 MiB at the default `max_condition_mipx`,
        /// so the memory and the cores an edit takes grow with it: 2 halves
        /// a many-image edit's decode and leaves the rest of the machine to
        /// whatever else runs on it.
        max_condition_decode_threads: ThreadCount = 2, between(1, 10), ALL, [Visible, Patchable];
        /// The sizes a request may ask for, `<width>x<height>` with each side
        /// a multiple of 32: by default the checkpoint's presets and
        /// 1024x1024, the size OpenAI clients often send. `auto` picks among
        /// them.
        sizes: Sizes = super::DEFAULT_IMAGE_SIZES.to_vec(), NO_RULE, ALL, [Visible, Patchable];
        /// The largest image the image model's load makes room for, in
        /// latent cells of 16x16 pixels: 16,800, 2400x1792, the checkpoint's
        /// largest preset. The load sizes its working memory for the largest
        /// of `sizes` within it; a size past it is not served, and the load
        /// warns. Read by the load, so a change holds from the next one.
        max_target_cells: Cells = ignis_core::image_leaf::MAX_TARGET_TOKENS, between(1, 1 << 20), ALL, [Visible, Patchable];
        /// The condition budget, in condition-prefix tokens (~256 KiB each, a
        /// 1024x1024 condition image 4,096 of them). 0 is the whole budget the
        /// load planned; a value can only lower it.
        condition_budget_tokens: Tokens = 0, NO_RULE, ALL, [Visible, Patchable];
        /// The least condition budget the image model's load accepts, in
        /// condition-prefix tokens: a load whose VRAM plan leaves less is
        /// refused, naming the shortfall, rather than refuse its requests one
        /// by one. 8,191, the longest text-to-image prompt the image model's
        /// positions admit; 0 takes any. Read by the load, so a change holds
        /// from the next one.
        min_condition_budget_tokens: Tokens = ignis_core::image_leaf::DEFAULT_MIN_CONDITION_BUDGET_TOKENS, between(0, 1 << 20), ALL,
            [Visible, Patchable];
        /// The smallest the budget may scale a condition image down to, as
        /// the side of a square of the same area, in pixels; a request whose
        /// images would go below it is refused, naming the budget.
        condition_floor_px: Pixels = 512, between(32, 1024), ALL, [Visible, Patchable];
        /// Whether a request that does not say has its prompt rewritten by
        /// `prompt_enhancer` before the image model reads it.
        prompt_enhancement: Bool = false, NO_RULE, ALL, [Visible, Patchable];
        /// The text model that rewrites prompts: the served id of a model an
        /// explicit switch may name (`switch.known_models`, the start model,
        /// or a downloaded catalog entry), whatever `switch.allow_implicit`
        /// says, or the text model loaded. A `PATCH` naming any other is
        /// refused, and a start warns of it; a request that meets one anyway
        /// skips the rewrite, with a warning.
        prompt_enhancer: Text = ModelFamily::Qwen38_27b.model_id().to_owned(), NO_RULE, ALL, [Visible, Patchable];
        /// The most tokens one rewrite may take. Qwen's prompts ask for
        /// about 200 words; a longer answer is cut here and used as it is.
        prompt_enhancer_max_tokens: Tokens = 1024, between(16, 8192), ALL, [Visible, Patchable];
    }
}

config_group! {
    /// The speech model (spec speech/02, ADR 0067): Qwen3-ASR, loaded beside
    /// the active model on the CPU at first use. Read while any model is
    /// loaded, so every family takes them, and each changes live.
    SpeechGroup = "speech" {
        /// The speech model: `auto` (the 1.7B Q4_K_M catalog entry,
        /// `qwen3-asr-1.7b`), a catalog entry's id, or `off`. It is enabled
        /// when its files are on disk; nothing is ever downloaded by itself
        /// (`ignis-server model download <id>`).
        model: Text = super::DEFAULT_SPEECH_MODEL.to_owned(), NO_RULE, ALL, [Visible, Patchable];
        /// The model names OpenAI clients send that the speech model answers
        /// to, so an unmodified client works: Aider hard-codes `whisper-1`.
        /// Not catalog aliases and not listed by `GET /v1/models`; a name
        /// equal to a served id is refused at start.
        compat_names: Names = super::DEFAULT_SPEECH_COMPAT_NAMES.iter().map(|name| (*name).to_owned()).collect(), NO_RULE, ALL,
            [Visible, Patchable];
        /// The threads the speech model computes with: `auto` is the physical
        /// cores less one, counted within the CPUs the server may run on (a
        /// container's cpuset or quota). Read by the load, so a change holds
        /// from the next one; each load logs the count (`ignis.speech.threads`).
        threads: Threads = None, NO_RULE, ALL, [Visible, Patchable];
        /// The longest clip one transcription takes, in seconds; a longer one
        /// is refused and nothing is split. 1,200, the model's limit.
        max_clip_seconds: Secs = 1200, between(1, 1200), ALL, [Visible, Patchable];
        /// The most tokens of context (`prompt` and `keywords[]`) a
        /// transcription reads; over it the last ones are kept. 0 reads none.
        context_max_tokens: Tokens = 512, between(0, 4096), ALL, [Visible, Patchable];
        /// On a pause the model can write a line of its context in place of
        /// what it heard: a transcript that only repeats this many words in a
        /// row of one context line, or a whole line of two words or more, is
        /// taken for no speech and comes back empty. One word alone never is.
        /// 0 turns the guard off. Read when a session opens, so a change
        /// holds from the next one.
        context_copy_words: Words = ignis_speech::ContextCopy::DEFAULT.run as u32, between(0, 32), ALL, [Visible, Patchable];
        /// The model can also write such a line with a word or two changed,
        /// added or dropped (one inflected, the topic turned into an
        /// imperative): above 0, a transcript this many words or fewer from a
        /// whole context line, or from a piece of one between commas or
        /// sentence marks, is a copy too, while it keeps `context_copy_words`
        /// of its words. People say such lines too (a title after "So,", a
        /// term with a word inflected), and they are emptied with the copies,
        /// so 0, the default, keeps the exact rule. Read when a session opens,
        /// so a change holds from the next one.
        context_copy_edits: Words = ignis_speech::ContextCopy::DEFAULT.edits as u32, between(0, 3), ALL, [Visible, Patchable];
        /// Pin the speech model's weights in host memory instead of mapping
        /// the file. Read by the load, so a change holds from the next one.
        pinned_weights: Bool = false, NO_RULE, ALL, [Visible, Patchable];
        /// Seconds with no transcription, and no Realtime session open, after
        /// which the speech model is unloaded, its host memory given back; the
        /// next transcription loads it again. 0 never unloads.
        idle_unload: Secs = super::DEFAULT_MODEL_IDLE_UNLOAD_SECS, between(0, super::MAX_MODEL_IDLE_UNLOAD_SECS as i64), ALL,
            [Visible, Patchable];
        /// How often at most a Realtime session's live transcript is
        /// refreshed while audio arrives, in milliseconds: each refresh sends
        /// the new stable text, and the provisional tail to a session that
        /// opted in. Best effort: a refresh is skipped while the session's
        /// windows are still being computed, and waits longer after a costly
        /// one (`speech.partial_cost_factor`). Read by every open session at
        /// its next refresh.
        partial_interval_ms: Millis = 2000, between(100, 60_000), ALL, [Visible, Patchable];
        /// How long a Realtime session's next refresh waits at least, as a
        /// multiple of the compute time of its last one, from when that one
        /// was queued; never less than `speech.partial_interval_ms`. Each
        /// refresh decodes the item so far again, so it costs more as the
        /// item grows: the refreshes then take at most about one part in this
        /// many of the speech worker. 1 waits only for the last refresh to
        /// finish; 2 and 3 measured no faster commits on a 10-core or a
        /// 4-core CPU. Read by every open session at its next refresh.
        partial_cost_factor: Times = 1, between(1, 16), ALL, [Visible, Patchable];
        /// The tokens of a live transcript held back as provisional, the rest
        /// being stable: the tail a Realtime session that asks for it gets.
        /// Read by the speech executor when a session opens, so a change holds
        /// from the next session.
        rollback_tokens: Tokens = 10, between(0, 64), ALL, [Visible, Patchable];
        /// The first refreshes of a Realtime session's live transcript that
        /// make no text stable, whatever `speech.rollback_tokens` says: the
        /// language and the opening words are decided on more than one
        /// interval of audio (the official streaming's `unfixed_chunk_num`).
        /// 0 fixes text from the first refresh. Read by the speech executor
        /// when a session opens, so a change holds from the next session.
        unfixed_partials: Partials = 2, between(0, 16), ALL, [Visible, Patchable];
        /// The most Realtime transcription sessions open at once; past it
        /// the next is refused at the upgrade `503` with `Retry-After`.
        max_sessions: Sessions = 4, between(1, 64), ALL, [Visible, Patchable];
        /// The batch transcriptions that may wait behind the one running, in
        /// order; one more is refused `503 engine_full` with `Retry-After`.
        /// 0 runs one at a time with none waiting.
        max_queue: Requests = 4, between(0, 64), ALL, [Visible, Patchable];
        /// The speech probability at or over which `server_vad` hears speech
        /// in 32 ms of a Realtime session's audio: the default of its
        /// `threshold`. Read when a session opens.
        vad_threshold: Fraction = 500, NO_RULE, ALL, [Visible, Patchable];
        /// The audio from before the speech that a `server_vad` item keeps,
        /// in milliseconds: the default of its `prefix_padding_ms`. Read when
        /// a session opens.
        vad_prefix_padding_ms: Millis = 300, between(0, 10_000), ALL, [Visible, Patchable];
        /// The silence after the speech at which `server_vad` commits the
        /// item, in milliseconds: the default of its `silence_duration_ms`.
        /// Read when a session opens.
        vad_silence_duration_ms: Millis = 500, between(0, 60_000), ALL, [Visible, Patchable];
        /// The digital silence put before each `server_vad` item's audio
        /// when it is fed to the speech model, in milliseconds: the model's
        /// transcript depends on the audio before the speech, and an item
        /// starts only its prefix padding before it. No event and no `usage`
        /// counts it; it counts toward `speech.max_clip_seconds`, as the model
        /// reads it. A manual commit's item gets none. Read at each item's
        /// start.
        vad_leading_silence_ms: Millis = ignis_speech::vad::DEFAULT_LEADING_SILENCE_MS, between(0, 10_000), ALL, [Visible, Patchable];
        /// How long a loan of free KV pages to the speech model outlives its
        /// transcription, in seconds (spec speech/06), not served yet.
        loan_grace_seconds: Secs = 30, between(0, 3600), ALL, [Visible, Patchable];
        /// How long a transcription waits for a loan before it runs on the
        /// CPU, in seconds (spec speech/06), not served yet.
        loan_wait_seconds: Secs = 5, between(0, 600), ALL, [Visible, Patchable];
        /// The length guard: once a `server_vad` item holds this many seconds
        /// of audio, the server ends it at the next 32 ms the VAD hears under
        /// its threshold, a pause too short to end it, or
        /// `speech.utterance_cut_search_ms` later at the latest, and the
        /// speech goes on in a new item; so a room that never falls silent
        /// loses nothing to `speech.max_clip_seconds`. A session's own
        /// `session.ignis.max_utterance_seconds` overrides it. 0 never cuts.
        /// Read at each item's audio.
        max_utterance_seconds: Secs = 120, between(0, 1200), ALL, [Visible, Patchable];
        /// How long past `speech.max_utterance_seconds` the length guard looks
        /// for a pause, in milliseconds, before it cuts where the audio is.
        /// The search looks forward only, so no text already sent is past the
        /// cut. In fluent speech the VAD hears a pause within 10 s 95 times in
        /// 100 (spec speech/08, As built).
        utterance_cut_search_ms: Millis = 10_000, between(0, 60_000), ALL, [Visible, Patchable];
        /// The audio a Realtime session may hold that is not computed yet, in
        /// seconds: received, and still waiting for the speech model's windows
        /// or the diarizer's steps. An append past it is refused with an
        /// `error`, `ignis_audio_queue_full`, and the session stays open: a
        /// client feeding a file faster than the CPU computes it paces itself
        /// by it, and one fed at real time never reaches it. Read at each
        /// append.
        max_queued_audio_seconds: Secs = 120, between(1, 3600), ALL, [Visible, Patchable];
    }
}

config_group! {
    /// The diarizer (spec speech/08, ADR 0069): Nemotron 3 Diarization, who
    /// spoke when, beside the speech model on the CPU, for the Realtime
    /// sessions that ask for speakers. The geometries and the speaker cache's
    /// constants are Sortformer's, so only its family takes them. A session
    /// reads them when its speakers start, so each changes live from the
    /// next.
    DiarizerGroup = "diarizer" {
        /// The diarizer: `auto` (the catalog's diarizer entry), a catalog
        /// entry's id, or `off`. It is enabled when its files are on disk;
        /// nothing is ever downloaded by itself. A text, image or speech
        /// model's id is refused. Loaded by the first session that asks for
        /// speakers, unloaded with the speech model.
        model: Text = super::DEFAULT_DIARIZER_MODEL.to_owned(), NO_RULE, ALL, [Visible, Patchable];
        /// The threads the diarizer computes with, a pool of its own beside the
        /// speech model's, so its steps never wait for the speech model's work:
        /// `auto` is a third of the
        /// physical cores, at least 2 (3 on a 10-core machine), counted within the CPUs the server may run on.
        /// Read by the load, so a change holds from the next one; the load
        /// logs the count (`ignis.diarizer.load`).
        threads: Threads = None, NO_RULE, ALL, [Visible, Patchable];
        /// The ghost rule, in seconds of speech: a voice the diarizer hears is
        /// a speaker of its own once it has spoken this long, and until then
        /// its speech counts for the speaker it sounds most like, so a short
        /// mistaken voice splits no utterance. The session's first voice is a
        /// speaker at once. 0 makes every voice a speaker at its first frame.
        /// At 2 s a ghost voice of the synthetic conversations goes, and no
        /// real meeting's quiet participant is lost (spec speech/08, As built).
        min_speaker_seconds: Decimal = 2_000, decimal(0.0, 60.0), ALL, [Visible, Patchable];
        /// The live geometry's speaker cache, in 80 ms frames: what the
        /// diarizer keeps of every speaker heard so far.
        live_speaker_cache_frames: Frames = 264, between(8, 1000), NEMOTRON_DIARIZATION_ONLY, [Visible, Patchable];
        /// The live geometry's FIFO, in 80 ms frames: the latest frames each
        /// step reads beside its chunk.
        live_fifo_frames: Frames = 264, between(0, 1000), NEMOTRON_DIARIZATION_ONLY, [Visible, Patchable];
        /// The live geometry's chunk, in 80 ms frames: the frames one step
        /// scores. 25 is 2 s.
        live_chunk_frames: Frames = 25, between(1, 1000), NEMOTRON_DIARIZATION_ONLY, [Visible, Patchable];
        /// The live geometry's right context, in 80 ms frames: the look-ahead
        /// a step waits for. With the chunk, the latency: 2.32 s at 25 and 4.
        live_right_context_frames: Frames = 4, between(0, 1000), NEMOTRON_DIARIZATION_ONLY, [Visible, Patchable];
        /// The live geometry's update period, in 80 ms frames: the oldest
        /// frames an overflowing FIFO gives the speaker cache at once.
        live_update_period_frames: Frames = 222, between(1, 1000), NEMOTRON_DIARIZATION_ONLY, [Visible, Patchable];
        /// The file geometry's speaker cache, in 80 ms frames, for a session
        /// fed faster than real time (`session.ignis.diarization: "file"`).
        file_speaker_cache_frames: Frames = 264, between(8, 1000), NEMOTRON_DIARIZATION_ONLY, [Visible, Patchable];
        /// The file geometry's FIFO, in 80 ms frames.
        file_fifo_frames: Frames = 40, between(0, 1000), NEMOTRON_DIARIZATION_ONLY, [Visible, Patchable];
        /// The file geometry's chunk, in 80 ms frames: 340 is 27.2 s.
        file_chunk_frames: Frames = 340, between(1, 1000), NEMOTRON_DIARIZATION_ONLY, [Visible, Patchable];
        /// The file geometry's right context, in 80 ms frames: with the chunk,
        /// 30.4 s of latency at 340 and 40.
        file_right_context_frames: Frames = 40, between(0, 1000), NEMOTRON_DIARIZATION_ONLY, [Visible, Patchable];
        /// The file geometry's update period, in 80 ms frames.
        file_update_period_frames: Frames = 300, between(1, 1000), NEMOTRON_DIARIZATION_ONLY, [Visible, Patchable];
        /// The speaker cache's floor on a frame's probabilities when it scores
        /// the frames to keep. `auto` is the checkpoint's (0.25).
        prediction_score_threshold: AutoDecimal = None, decimal(0.001, 1.0), NEMOTRON_DIARIZATION_ONLY, [Visible, Patchable];
        /// What the speaker cache adds to the scores of the frames the FIFO
        /// just gave it. `auto` is the checkpoint's (0.05).
        latest_frames_score_boost: AutoDecimal = None, decimal(0.0, 10.0), NEMOTRON_DIARIZATION_ONLY, [Visible, Patchable];
        /// The share of each speaker's room in the speaker cache whose best
        /// frames get the strong boost. `auto` is the checkpoint's (0.75).
        strong_boost_rate: AutoDecimal = None, decimal(0.0, 4.0), NEMOTRON_DIARIZATION_ONLY, [Visible, Patchable];
        /// The share of each speaker's room in the speaker cache whose best
        /// frames get the weak boost. `auto` is the checkpoint's (1.5).
        weak_boost_rate: AutoDecimal = None, decimal(0.0, 4.0), NEMOTRON_DIARIZATION_ONLY, [Visible, Patchable];
        /// The share of each speaker's room a speaker's positive scores must
        /// fill before its other frames stop counting. `auto` is the
        /// checkpoint's (0.5).
        min_positive_scores_rate: AutoDecimal = None, decimal(0.0, 1.0), NEMOTRON_DIARIZATION_ONLY, [Visible, Patchable];
        /// The silence frames the speaker cache keeps for every speaker.
        /// `auto` is the checkpoint's (1).
        speaker_cache_silence_frames_per_speaker: AutoCount = None, between(0, 125), NEMOTRON_DIARIZATION_ONLY, [Visible, Patchable];
    }
}

config_group! {
    /// Fetching a missing model.
    DownloadGroup = "download" {
        /// Fetch the model when no artifact is on disk — asked first when
        /// stdin is a terminal, downloaded straight away when it is not. Off
        /// keeps the placeholder template, and refuses POST
        /// /v1/models/download too: the server never uses the network.
        enabled: Bool = super::DEFAULT_MODEL_DOWNLOAD, NO_RULE, ALL, [Visible];
        /// Where a fetched model lands, and where one fetched earlier is
        /// found.
        path: Path = PathBuf::from(super::DEFAULT_MODEL_DOWNLOAD_PATH), NO_RULE, ALL, [Visible];
        /// Where a fetched model's files come from: Hugging Face, or a mirror
        /// answering its {repo}/resolve/{revision}/{file} route (an
        /// Artifactory or Nexus proxy, a static server laid out the same
        /// way). The pins still say whether the bytes are the published ones.
        endpoint: Text = super::DEFAULT_DOWNLOAD_ENDPOINT.to_owned(), NO_RULE, ALL, [Visible];
        /// Sent as `Authorization: Bearer` to the endpoint, never across a
        /// redirect to another host. Unset, HF_TOKEN is sent to huggingface.co
        /// and nothing to a mirror. Never shown by GET /v1/config or `config
        /// print`.
        token: Opt<Token> = None, NO_RULE, ALL;
        /// An operator catalog: a YAML or JSON file of models fetched beside
        /// the built-in ones, in the same format; an id the built-in catalog
        /// has is refused. A relative path is read from the directory of the
        /// config file that names it.
        catalog: Opt<Path> = None, NO_RULE, ALL, [Visible];
        /// Let POST /v1/models/download, the Server view's Download, fetch a
        /// catalog entry while the server runs, under the same API key as
        /// PATCH /v1/config; it needs `enabled` too. Off refuses it, and
        /// `model download` on the server's machine still fetches. Off
        /// refuses POST /v1/models/remove too, the Server view's Remove.
        from_ui: Bool = true, NO_RULE, ALL, [Visible];
        /// What a download must leave free on the volume of `path` beyond
        /// the bytes it still misses: the Server view's Download, `model
        /// download` and the start's own fetch are refused, before any byte
        /// is written, when the free space is below the two together.
        free_margin: Bytes = super::DEFAULT_DOWNLOAD_FREE_MARGIN, NO_RULE, ALL, [Visible];
    }
}

config_group! {
    /// Flash-Next's n-gram table.
    NgramGroup = "ngram" {
        /// Persist Flash-Next's n-gram hot rows between loads.
        persist: Bool = true, NO_RULE, ALL, [Visible, Patchable, ReloadRequired];
        /// Where the n-gram cache goes: `model` (beside the artifact), `auto`
        /// (Windows LOCALAPPDATA/ignis/cache/ngram, Linux
        /// XDG_CACHE_HOME/ignis/ngram or HOME/.cache/ignis/ngram), or a
        /// directory.
        persist_path: Location = CacheLocation::Model, NO_RULE, ALL, [Visible, Patchable, ReloadRequired];
        /// The n-gram rows held in RAM, every other row read from NVMe when a
        /// step needs it: a byte count, or `auto` — what the host plan leaves
        /// after its other lines and the margin, less 256 MiB for the
        /// load, the whole ~29 GB table when that fits, never below the
        /// default. Unset, 1 GiB.
        hot_bytes: Opt<HotBytes> = None, NO_RULE, EXPERT_MODELS, [Visible, Patchable, ReloadRequired, Scoped];
        /// How long a step waits for n-gram rows from a disk that answers
        /// none of its reads, in seconds: past it the round or the prompt
        /// fails with an error naming the disk, and the model serves on. A
        /// disk that answers late within it only pauses the answer.
        read_timeout: Secs = ignis_core::ngram_table::DEFAULT_READ_TIMEOUT_SECS, between(1, 3600), ALL,
            [Visible, Patchable, ReloadRequired];
    }
}

config_group! {
    /// KV-disk, the tier below KV-RAM: evicted sequences and retained prompt
    /// checkpoints kept as files and read back instead of prefilled again.
    KvDiskGroup = "kv_disk" {
        /// KV-disk's budget: a ceiling, cut at start to the volume's free
        /// space less 10 GiB. Unset, the model's own: 4G on Flash-Next and
        /// Qwen4-35B-A3B, 0 (off) on the 27B.
        bytes: Opt<Bytes> = None, NO_RULE, ALL, [Visible, Patchable, ReloadRequired, Scoped];
        /// Where KV-disk's files go: `model` (beside the artifact), `auto`
        /// (the per-user cache directory under kv-disk), or a directory. They
        /// go in an ignis-kv-disk/<pid>-<nonce> directory there, removed at
        /// shutdown.
        path: Location = CacheLocation::Model, NO_RULE, ALL, [Visible, Patchable, ReloadRequired];
        /// The restore floor: the fewest prompt tokens a prompt checkpoint on
        /// KV-disk must save over the best match in the tiers above it to be
        /// read back instead of prefilled again. Unset, the model's own: 8192
        /// on Flash-Next and Qwen4-35B-A3B, 16384 on the 27B.
        restore_floor_tokens: Opt<Tokens> = None, at_least(1), ALL, [Visible, Patchable, ReloadRequired, Scoped];
    }
}

config_group! {
    /// The connector (spec #656): the MCP server a coding agent's harness
    /// adds as one entry, at `/v1/mcp`, behind the same API key as `/v1`.
    ConnectorGroup = "connector" {
        /// Serve the connector's MCP server at /v1/mcp and its skill at
        /// /v1/connector/skill. Off, both routes answer 404.
        enabled: Bool = true, NO_RULE, ALL, [Visible];
        /// List the connector's tools that change the server (the
        /// configuration, a model download) beside those that read it. Not
        /// a security boundary: an agent with a shell and the API key can
        /// call the routes itself.
        allow_changes: Bool = false, NO_RULE, ALL, [Visible];
    }
}

config_group! {
    /// `/v1/decide`'s answers (GitHub #998): what a decision offers beside
    /// the options its question declares. Read per request; a model that
    /// serves no decision ignores them.
    DecideGroup = "decide" {
        /// Whether a `noul`, `choice` or `score` a request leaves unset
        /// carries the undetermined option, "the evidence does not settle
        /// this", and a `number`, `scalar`, `point` or `box` by the digit
        /// chain "no value" at its first step: `hidden`, the default on every
        /// model (ADR 0116), takes its share and never wins, so the answer's
        /// probabilities sum to less than 1; `answer` may win; `off` is the
        /// decision without it, byte for byte. A request's or a question's
        /// `undetermined` wins over it; a `locate` and a `point` or `box` the
        /// heads answer are not reached by it, nor is a constrained decode on
        /// a model whose tokenizer splits `null`.
        undetermined: UndeterminedKind = crate::decide::Undetermined::Hidden, Validator::OneOf(&["hidden", "answer", "off"]), ALL,
            [Visible, Patchable];
        /// What the prompt says the undetermined option means: one option's
        /// description, beside the ones the question declares, the same for
        /// every question and every kind of evidence. The default was chosen
        /// by measurement on the twin set (GitHub #1000); another wording is
        /// an unmeasured one. A constrained decode's "no value" lists no
        /// option and is said in `no_value_wording`.
        undetermined_wording: Text = crate::decide::DEFAULT_UNDETERMINED_WORDING.to_owned(), NO_RULE, ALL, [Visible, Patchable];
        /// What the prompt of a `number`, `scalar`, `point` or `box` by the
        /// digit chain says of "no value" where it offers it, the same text
        /// for every model and kind: `{null}` stands for the answer's object
        /// with no value (`{"value":null}`, `{"x":null}`, `{"x0":null}`),
        /// `{form}` for the question's sentence giving the reply's form,
        /// which a text without `{form}` follows; empty, the prompt says
        /// nothing of it. The default was chosen by measurement (GitHub
        /// #1001); another text is an unmeasured one.
        no_value_wording: Text = crate::decide::DEFAULT_NO_VALUE_WORDING.to_owned(), NO_RULE, ALL, [Visible, Patchable];
        /// The most tokens a reasoned decision's reasoning may take, at any
        /// `reasoning_effort`: at this many with the reasoning still open,
        /// the server closes it for the model and reads the answer all the
        /// same. Also what each reasoned question reserves beside its prompt.
        thinking_budget: Tokens = crate::decide::DEFAULT_THINKING_BUDGET, at_least(1), ALL, [Visible, Patchable];
    }
}

settings! {
    /// The HTTP server.
    server: ServerGroup,
    /// The model and its load shape.
    model: ModelGroup,
    /// The speed options' switch.
    speed: SpeedGroup,
    /// Device memory.
    vram: VramGroup,
    /// Prompt reuse and KV-RAM.
    reuse: ReuseGroup,
    /// The model switch.
    switch: SwitchGroup,
    /// Speculative decoding.
    spec: SpecGroup,
    /// The vision tower.
    vision: VisionGroup,
    /// Media acquisition.
    media: MediaGroup,
    /// The image model's serving.
    image: ImageGroup,
    /// The speech model.
    speech: SpeechGroup,
    /// The diarizer.
    diarizer: DiarizerGroup,
    /// Model download.
    download: DownloadGroup,
    /// The n-gram table.
    ngram: NgramGroup,
    /// KV-disk.
    kv_disk: KvDiskGroup,
    /// The connector.
    connector: ConnectorGroup,
    /// `/v1/decide`.
    decide: DecideGroup,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// The struct's real field names, read from its derived `Debug` — which
    /// rustc writes from the struct definition, not from the macro's table —
    /// so this compares two independent lists.
    fn debug_field_names(value: &impl std::fmt::Debug) -> Vec<String> {
        format!("{value:#?}")
            .lines()
            .filter_map(|line| {
                let rest = line.strip_prefix("    ")?;
                if rest.starts_with(' ') {
                    return None;
                }
                let (name, _) = rest.split_once(':')?;
                name.chars().all(|c| c.is_ascii_lowercase() || c == '_').then(|| name.to_owned())
            })
            .collect()
    }

    /// Spec config-v2/01, Testing: every group's table has exactly one entry
    /// per struct field and no orphan — the drift `IGNIS_PROMETHEUS` was.
    #[test]
    fn every_group_table_has_exactly_one_entry_per_struct_field() {
        let groups: Vec<(&str, Vec<String>)> = vec![
            (ServerGroup::NAME, debug_field_names(&ServerGroup::default())),
            (ModelGroup::NAME, debug_field_names(&ModelGroup::default())),
            (SpeedGroup::NAME, debug_field_names(&SpeedGroup::default())),
            (VramGroup::NAME, debug_field_names(&VramGroup::default())),
            (ReuseGroup::NAME, debug_field_names(&ReuseGroup::default())),
            (SwitchGroup::NAME, debug_field_names(&SwitchGroup::default())),
            (SpecGroup::NAME, debug_field_names(&SpecGroup::default())),
            (VisionGroup::NAME, debug_field_names(&VisionGroup::default())),
            (MediaGroup::NAME, debug_field_names(&MediaGroup::default())),
            (ImageGroup::NAME, debug_field_names(&ImageGroup::default())),
            (SpeechGroup::NAME, debug_field_names(&SpeechGroup::default())),
            (DiarizerGroup::NAME, debug_field_names(&DiarizerGroup::default())),
            (DownloadGroup::NAME, debug_field_names(&DownloadGroup::default())),
            (NgramGroup::NAME, debug_field_names(&NgramGroup::default())),
            (KvDiskGroup::NAME, debug_field_names(&KvDiskGroup::default())),
            (ConnectorGroup::NAME, debug_field_names(&ConnectorGroup::default())),
            (DecideGroup::NAME, debug_field_names(&DecideGroup::default())),
        ];
        assert_eq!(groups.len(), GROUPS.len(), "a group missing from one of the two lists");
        for ((name, struct_fields), (table_name, table)) in groups.iter().zip(GROUPS) {
            assert_eq!(name, table_name);
            let table_fields: Vec<String> = table.iter().map(|meta| meta.name.to_owned()).collect();
            assert!(!struct_fields.is_empty(), "{name}: no field read from Debug");
            assert_eq!(&table_fields, struct_fields, "{name}");
        }
        assert_eq!(
            debug_field_names(&Settings::default()),
            GROUPS.iter().map(|(name, _)| name.to_string()).collect::<Vec<_>>(),
            "every group in Settings, in order"
        );
    }

    /// The eleven groups spec config-v2/01 §Groups names, the image
    /// model's (spec image-model/05), the speech model's (spec speech/02),
    /// the diarizer's (spec speech/08), the connector's (spec #656), the
    /// speed options' (GitHub #886) and `/v1/decide`'s (GitHub #998), no more.
    #[test]
    fn the_groups_are_the_specs() {
        let names: Vec<&str> = GROUPS.iter().map(|(name, _)| *name).collect();
        assert_eq!(
            names,
            ["server", "model", "speed", "vram", "reuse", "switch", "spec", "vision", "media", "image", "speech", "diarizer", "download", "ngram", "kv_disk", "connector", "decide"]
        );
    }

    /// Spec speech/08, AC 14: every field that is a concept of Sortformer, the
    /// two geometries and the speaker cache's six constants, only Nemotron 3
    /// Diarization takes, under its plain key; the model, its threads and the
    /// ghost rule every diarizer does. The geometries default to the measured
    /// ones, the constants to the checkpoint's (`auto`), each override
    /// bounded, the threads to `auto`.
    #[test]
    fn the_sortformer_fields_are_nemotron_diarizations_own() {
        let shared = ["model", "threads", "min_speaker_seconds"];
        for meta in DiarizerGroup::FIELDS {
            let only = meta.applies == NEMOTRON_DIARIZATION_ONLY;
            assert_eq!(only, !shared.contains(&meta.name), "{}", meta.name);
            assert!(meta.visible && meta.patchable && !meta.reload_required && !meta.scoped, "{}", meta.name);
            assert!(meta.homes().is_empty(), "{} keeps its plain key", meta.name);
            assert!(only == (meta.validator != NO_RULE) || meta.name == "min_speaker_seconds", "{} is bounded", meta.name);
        }
        let group = DiarizerGroup::default();
        let geometry = |speaker_cache, fifo, chunk, right_context, update_period| [speaker_cache, fifo, chunk, right_context, update_period];
        assert_eq!(
            geometry(group.live_speaker_cache_frames, group.live_fifo_frames, group.live_chunk_frames, group.live_right_context_frames, group.live_update_period_frames),
            [264, 264, 25, 4, 222]
        );
        assert_eq!(
            geometry(group.file_speaker_cache_frames, group.file_fifo_frames, group.file_chunk_frames, group.file_right_context_frames, group.file_update_period_frames),
            [264, 40, 340, 40, 300]
        );
        let constants = [
            group.prediction_score_threshold,
            group.latest_frames_score_boost,
            group.strong_boost_rate,
            group.weak_boost_rate,
            group.min_positive_scores_rate,
            group.speaker_cache_silence_frames_per_speaker,
        ];
        assert_eq!(constants, [None; 6], "auto: the checkpoint's own");
        assert_eq!((group.model.as_str(), group.threads, group.min_speaker_seconds), ("auto", None, 2_000));
        assert_eq!(field("diarizer", "weak_boost_rate").unwrap().validator.describe(), "0..=4");
    }

    /// No two fields share a spelling on any surface, family-scoped ones
    /// included, and none takes a name the CLI keeps for itself.
    #[test]
    fn every_flag_env_var_and_file_key_is_unique() {
        let mut flags = BTreeSet::new();
        let mut envs = BTreeSet::new();
        let mut keys = BTreeSet::new();
        for meta in all_fields() {
            assert!(flags.insert(meta.flag()), "{}", meta.flag());
            assert!(envs.insert(meta.env()), "{}", meta.env());
            assert!(keys.insert(meta.file_key()), "{}", meta.file_key());
            if meta.scoped {
                for family in super::super::field::FAMILIES {
                    assert!(flags.insert(meta.scoped_flag(family)), "{}", meta.scoped_flag(family));
                    assert!(envs.insert(meta.scoped_env(family)), "{}", meta.scoped_env(family));
                    assert!(keys.insert(meta.scoped_file_key(family)), "{}", meta.scoped_file_key(family));
                }
            }
        }
        for reserved in ["--config", "--profile", "--help", "--version"] {
            assert!(!flags.contains(reserved), "{reserved}");
        }
        for reserved in [super::super::CONFIG_ENV, super::super::PROFILE_ENV] {
            assert!(!envs.contains(reserved), "{reserved}");
        }
    }

    /// Spec config-v2/02 AC 2 and 6: the key is never visible nor patchable;
    /// the bind address is visible and not patchable; nothing is
    /// `ReloadRequired` without being patchable (the attribute would mean
    /// nothing).
    #[test]
    fn the_secret_is_hidden_and_the_sockets_are_not_patchable() {
        let api_key = field("server", "api_key").unwrap();
        assert!(!api_key.visible && !api_key.patchable);
        // Spec model-download/02 AC 7: the download token is hidden as the
        // key is, and no download field changes while the server runs.
        let token = field("download", "token").unwrap();
        assert!(!token.visible && !token.patchable);
        for name in ["enabled", "path", "endpoint", "catalog"] {
            let meta = field("download", name).unwrap();
            assert!(meta.visible && !meta.patchable, "{name}");
        }
        let bind = field("server", "bind").unwrap();
        assert!(bind.visible && !bind.patchable);
        for name in ["metrics_bind", "ui"] {
            assert!(!field("server", name).unwrap().patchable, "{name}");
        }
        for meta in all_fields() {
            assert!(!meta.reload_required || meta.patchable, "{}", meta.file_key());
        }
    }

    /// A field declared with no attributes at all is closed on every side:
    /// spec config-v2/02's fail-closed default, pinned on a throwaway
    /// declaration so no real field has to be made hidden to prove it.
    #[test]
    #[allow(dead_code)]
    fn a_field_given_no_attribute_is_hidden_unpatchable_and_unscoped() {
        config_group! {
            /// A throwaway group.
            Throwaway = "throwaway" {
                /// Declared with no attribute list.
                plain: Bool = false, NO_RULE, ALL;
                /// Declared visible only.
                shown: Bool = false, NO_RULE, ALL, [Visible];
            }
        }
        let plain = &Throwaway::FIELDS[0];
        assert!(!plain.visible && !plain.patchable && !plain.reload_required && !plain.scoped);
        assert!(Throwaway::FIELDS[1].visible && !Throwaway::FIELDS[1].patchable);
        assert_eq!(plain.summary(), "Declared with no attribute list.");
    }

    /// Spec config-v2/01, Testing: a pinned regression per field with a real
    /// validator today.
    #[test]
    fn the_validators_that_existed_before_are_declared() {
        assert_eq!(field("model", "prefill_chunk").unwrap().validator, Validator::MultipleOf(128));
        assert_eq!(field("spec", "decode_lanes").unwrap().validator, between(1, 8));
        assert!(matches!(field("model", "kv_format").unwrap().validator, Validator::OneOf(names) if names.contains(&"bf16") && names.contains(&"hq-e8-2b")));
        assert_eq!(field("server", "request_timeout").unwrap().validator, between(0, 3600));
    }

    /// GitHub #489: the solo width is declared as the prefill chunk is -- its
    /// rule, its tags, a section per family -- under its own names.
    #[test]
    fn the_solo_width_is_declared_as_the_prefill_chunk_is() {
        let chunk = field("model", "prefill_chunk").unwrap();
        let solo = field("model", "prefill_chunk_solo").unwrap();
        assert_eq!(solo.validator, chunk.validator);
        assert_eq!(
            (solo.visible, solo.patchable, solo.reload_required, solo.scoped, solo.applies),
            (chunk.visible, chunk.patchable, chunk.reload_required, chunk.scoped, chunk.applies)
        );
        assert_eq!(solo.flag(), "--model-prefill-chunk-solo");
        assert_eq!(solo.env(), "IGNIS_MODEL_PREFILL_CHUNK_SOLO");
        assert_eq!(solo.scoped_flag(ModelFamily::Qwen38_27b), "--qwen38-model-prefill-chunk-solo");
        assert_eq!(solo.scoped_flag(ModelFamily::FlashNext), "--qwen38flashnext-model-prefill-chunk-solo");
    }

    /// GitHub #935: `prefill_chunk_solo_wait`, read by no load since GitHub
    /// #954's review of #946, is a percent of at least 100, Qwen4-35B-A3B's
    /// alone, which lives in its section, as its other fields of its own do.
    #[test]
    fn the_solo_wait_bound_is_qwen4s_percent_of_a_prefill_chunks_wait() {
        let chunk = field("model", "prefill_chunk").unwrap();
        let wait = field("model", "prefill_chunk_solo_wait").unwrap();
        assert_eq!(wait.validator, at_least(100));
        assert_eq!(wait.applies, QWEN4_ONLY);
        assert_eq!((wait.visible, wait.patchable, wait.reload_required), (chunk.visible, chunk.patchable, chunk.reload_required));
        assert_eq!(wait.homes(), [ModelFamily::Qwen4_35bA3b]);
        assert_eq!(wait.flag(), "--model-prefill-chunk-solo-wait");
        assert_eq!(wait.env(), "IGNIS_MODEL_PREFILL_CHUNK_SOLO_WAIT");
    }

    /// GitHub #946 (decision D of spec #954): the wait bound the adaptive
    /// solo width holds a span to is Qwen4-35B-A3B's own, in milliseconds,
    /// 2 s by default, reloaded as the width it bounds is.
    #[test]
    fn the_solo_read_s_wait_bound_is_qwen4s_milliseconds() {
        let chunk = field("model", "prefill_chunk").unwrap();
        let wait = field("model", "prefill_solo_wait_ms").unwrap();
        assert_eq!(wait.validator, between(1, 60_000));
        assert_eq!(wait.applies, QWEN4_ONLY);
        assert_eq!((wait.visible, wait.patchable, wait.reload_required), (chunk.visible, chunk.patchable, chunk.reload_required));
        assert_eq!(wait.homes(), [ModelFamily::Qwen4_35bA3b]);
        assert_eq!(wait.flag(), "--model-prefill-solo-wait-ms");
        assert_eq!(wait.env(), "IGNIS_MODEL_PREFILL_SOLO_WAIT_MS");
        assert_eq!(super::super::DEFAULT_SOLO_WAIT_MS, 2000);
    }

    /// The `OneOf` lists are literal (a `const` cannot call `as_str`); each
    /// is checked here against the enum it spells, so a new variant fails a
    /// test instead of being refused by its own validator.
    #[test]
    fn every_one_of_list_names_exactly_what_its_kind_parses() {
        let names = |group, name| match field(group, name).unwrap().validator {
            Validator::OneOf(names) => names.to_vec(),
            other => panic!("{group}.{name}: {other:?}"),
        };
        assert_eq!(names("server", "system_message_policy"), SystemMessagePolicy::ALL.map(|p| p.as_str()).to_vec());
        assert_eq!(names("server", "developer_message_policy"), DeveloperMessagePolicy::ALL.map(|p| p.as_str()).to_vec());
        assert_eq!(
            names("model", "reasoning_effort"),
            crate::thinking::ReasoningEffort::ALL.map(|e| e.as_str()).to_vec()
        );
        assert_eq!(names("server", "expose"), super::super::Expose::NAMES.to_vec());
        assert_eq!(names("server", "timeout_reply"), crate::deadline::TimeoutReply::ALL.map(|r| r.as_str()).to_vec());
        assert_eq!(names("decide", "undetermined"), crate::decide::Undetermined::ALL.map(|value| value.as_str()).to_vec());
        for name in names("model", "kv_format") {
            assert!(KvFormat::parse(name).is_ok(), "{name}");
        }
        assert_eq!(names("model", "prefill_attention"), PrefillAttention::NAMES.to_vec());
        assert_eq!(names("model", "exception_weights"), ExceptionWeightsSetting::NAMES.to_vec());
        assert_eq!(names("model", "prefill_dense_activations"), PrefillDenseSwitch::NAMES.to_vec());
        assert_eq!(names("model", "prefill_hc_activations"), PrefillHcActivations::NAMES.to_vec());
        assert_eq!(names("model", "prefill_dense_format"), PrefillDenseFormat::NAMES.to_vec());
        for name in names("spec", "backend") {
            assert!(SpecBackend::parse(name).is_ok(), "{name}");
        }
        for name in names("spec", "draft_head") {
            assert!(DraftHead::parse(name).is_ok(), "{name}");
        }
    }

    /// `help --fields` prints every field's description: none may be empty.
    #[test]
    fn every_field_has_a_description() {
        for meta in all_fields() {
            assert!(!meta.summary().is_empty(), "{}", meta.file_key());
        }
    }
}
