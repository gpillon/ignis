//! Frontend object extraction (artifact-02, GitHub #7): the
//! container-carried frontend set — the tokenizer, the chat template, and
//! the four auxiliary config resources.
//!
//! Confirms the `ignis-v1` §7 risk that the container carries the frontend:
//! six resource objects ride alongside the 1,319 tensors (ADR 0002 — the
//! binder consumes every object, and the frontend is read straight from
//! the container, never re-shipped with requests).
//!
//! This module is the typed extraction layer over the generic reader:
//! [`FrontendSet`] verifies all six frontend resources are present and
//! parses the two that have a format — the HuggingFace
//! [`tokenizers`](https://crates.io/crates/tokenizers)-format tokenizer
//! ([`Tokenizer`]) and the Jinja chat template ([`ChatTemplate`],
//! compiled once with minijinja) — leaving the four config resources as
//! raw host bytes.
//!
//! The API is server-agnostic: the HTTP server (server-01) consumes
//! [`FrontendSet`] through its own `TemplateProvider` seam (the dependency
//! direction is server → artifact, never the other way).

use std::collections::BTreeSet;

use minijinja::value::{Kwargs, ValueKind};
use minijinja::{Environment, Value};
use serde_json::{json, Value as JsonValue};

use crate::{fail, Object, Reader, Result};

// ---------------------------------------------------------------------------
// Thinking controls (GitHub #68): the reasoning-effort vocabulary and the
// per-template capability set a chat template supports.
// ---------------------------------------------------------------------------

/// The thinking controls a request resolves before a render — the
/// reference's `ChatRenderOptions` (`chat_template.h`) minus the fields ignis
/// does not vary.
///
/// A struct rather than three positional arguments because two of them are
/// `bool` and they mean nearly opposite things: `enable_thinking` asks the
/// model to think *now*, `preserve_thinking` keeps what it thought *before*.
/// Passed positionally they sat one argument apart, and a swap both compiled
/// and rendered a plausible prompt — the render would simply have been the
/// wrong one, on a path whose whole job is that two turns render identically
/// (GitHub #185, ADR 0029).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChatRenderOptions {
    /// Bound to the template's `enable_thinking`: whether this turn's
    /// generation prompt opens a think block or a pre-closed empty one.
    pub enable_thinking: bool,
    /// Bound to `reasoning_effort` only when `Some` — `None` means "let the
    /// template's own default apply".
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Bound to `preserve_thinking`: `true` keeps every history assistant
    /// turn's reasoning, `false` leaves the template's own rule in force,
    /// which keeps the turns after the last real user query and strips the
    /// rest. Never left unbound — see
    /// [`ChatTemplate::render_with_thinking_and_tools`].
    pub preserve_thinking: bool,
}

impl Default for ChatRenderOptions {
    /// Thinking on, the template's own default effort, history reasoning left
    /// to the template's rule — the server's resolved default
    /// (`ThinkingOptions::default`), which is the default the reference
    /// serves too.
    fn default() -> Self {
        Self {
            enable_thinking: true,
            reasoning_effort: None,
            preserve_thinking: false,
        }
    }
}

/// The protocol's full `reasoning_effort` vocabulary (the reference's wire
/// contract). Not every value is supported by every template — see
/// [`ThinkingCapabilities`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ReasoningEffort {
    None,
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

impl ReasoningEffort {
    /// Every value in the protocol vocabulary, in wire order.
    pub const ALL: [ReasoningEffort; 7] = [
        Self::None,
        Self::Minimal,
        Self::Low,
        Self::Medium,
        Self::High,
        Self::Xhigh,
        Self::Max,
    ];

    /// The wire name (also the string the template's `reasoning_effort`
    /// variable is bound to).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Xhigh => "xhigh",
            Self::Max => "max",
        }
    }

    /// Parse a wire-name effort; `off`, Qwen4's word, is `none`. `None` for
    /// anything outside the protocol vocabulary (the caller reports the
    /// accepted-values list).
    pub fn parse(name: &str) -> Option<Self> {
        let name = if name == "off" { "none" } else { name };
        Self::ALL.into_iter().find(|e| e.as_str() == name)
    }
}

impl std::fmt::Display for ReasoningEffort {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// What a loaded chat template can actually do with the thinking controls —
/// discovered by probing the template, not hard-coded (a maintainer swapping
/// in a different model must not have to touch this code).
#[derive(Debug, Clone, Default)]
pub struct ThinkingCapabilities {
    /// Whether the template accepts `enable_thinking: false` without
    /// raising.
    pub can_disable: bool,
    /// The non-`none` efforts the template accepts without raising. `medium`
    /// belongs here even though it adds no instruction text to the system
    /// turn — support is decided by whether the render raises, never by
    /// whether the output changed.
    pub supported_efforts: BTreeSet<ReasoningEffort>,
    /// Whether the reasoning of earlier turns is kept when a request does not
    /// say (GitHub #802).
    pub preserve_thinking: bool,
}

impl ThinkingCapabilities {
    /// A template that accepts every thinking control (the built-in
    /// placeholder's stance — v1 has no jinja template to probe, so it
    /// imposes no capability limits of its own).
    pub fn permissive() -> Self {
        Self {
            can_disable: true,
            supported_efforts: ReasoningEffort::ALL
                .into_iter()
                .filter(|e| *e != ReasoningEffort::None)
                .collect(),
            preserve_thinking: false,
        }
    }

    /// Whether `effort` is usable on this template (`None` — disable
    /// thinking — is governed by [`Self::can_disable`], not this set).
    pub fn supports(&self, effort: ReasoningEffort) -> bool {
        match effort {
            ReasoningEffort::None => self.can_disable,
            other => self.supported_efforts.contains(&other),
        }
    }
}

// ---------------------------------------------------------------------------
// The six frontend resources
// ---------------------------------------------------------------------------

/// The six frontend resource base names carried in the container
/// (directory entries carry a `frontend/` scheme prefix, e.g.
/// `frontend/chat_template.jinja`).
pub const FRONTEND_RESOURCES: [&str; 6] = [
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
];

/// How a model's conversations become token ids (GitHub #802), by the model
/// its container names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatFormat {
    /// The container's chat template renders one text, which is tokenized
    /// whole.
    Template,
    /// Qwen4-35B-A3B's own encoder ([`crate::qwen4_chat`]); `think_end` is
    /// the token that ends the model's reasoning, and `call` the two a tool
    /// call stands between.
    Qwen4 { think_end: u32, call: [u32; 2] },
}

/// The complete frontend object set carried in the `.ninfer` container:
/// a parsed [`Tokenizer`] + [`ChatTemplate`], and the four config
/// resources as raw host bytes.
pub struct FrontendSet {
    tokenizer: Tokenizer,
    chat_format: ChatFormat,
    chat_template: ChatTemplate,
    thinking_capabilities: ThinkingCapabilities,
    tokenizer_config: Vec<u8>,
    generation_config: Vec<u8>,
    preprocessor_config: Vec<u8>,
    video_preprocessor_config: Vec<u8>,
}

impl std::fmt::Debug for FrontendSet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The tokenizer + template are opaque (the underlying engines'
        // debug output is noise); the config byte counts are the signal.
        f.debug_struct("FrontendSet")
            .field("tokenizer_config_bytes", &self.tokenizer_config.len())
            .field("generation_config_bytes", &self.generation_config.len())
            .field("preprocessor_config_bytes", &self.preprocessor_config.len())
            .field(
                "video_preprocessor_config_bytes",
                &self.video_preprocessor_config.len(),
            )
            .finish()
    }
}

impl FrontendSet {
    /// Extract the frontend set from an open artifact.
    ///
    /// All six frontend resources must be present — a missing or
    /// ambiguous resource is a load failure (ADR 0002). The set owns
    /// everything it needs, so the reader may be dropped afterwards.
    pub fn from_reader(reader: &Reader) -> Result<Self> {
        let tokenizer_bytes = read_resource(reader, "tokenizer.json")?;
        let tokenizer = Tokenizer::from_bytes(&tokenizer_bytes)?;
        let template = read_resource(reader, "chat_template.jinja")?;
        let chat_format = match reader.identity().model_id.as_str() {
            crate::flash_next::QWEN4_35B_A3B_MODEL_ID => ChatFormat::Qwen4 {
                think_end: tokenizer.control_token("</think>")?,
                call: [tokenizer.control_token("<tool_call>")?, tokenizer.control_token("</tool_call>")?],
            },
            _ => ChatFormat::Template,
        };
        let (chat_template, thinking_capabilities) = match chat_format {
            ChatFormat::Template => {
                let template = ChatTemplate::from_bytes(&template)?;
                let capabilities = template.probe_thinking_capabilities();
                (template, capabilities)
            }
            // A render that takes this path by mistake fails by name.
            ChatFormat::Qwen4 { .. } => (
                ChatTemplate::from_source("{{ raise_exception('Qwen4-35B-A3B has its own chat encoder, not a template') }}")?,
                crate::qwen4_chat::thinking_capabilities(),
            ),
        };
        Ok(Self {
            tokenizer,
            chat_format,
            chat_template,
            thinking_capabilities,
            tokenizer_config: read_resource(reader, "tokenizer_config.json")?,
            generation_config: read_resource(reader, "generation_config.json")?,
            preprocessor_config: read_resource(reader, "preprocessor_config.json")?,
            video_preprocessor_config: read_resource(reader, "video_preprocessor_config.json")?,
        })
    }

    /// The parsed container-carried tokenizer.
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// How this model's conversations become token ids.
    pub fn chat_format(&self) -> ChatFormat {
        self.chat_format
    }

    /// The compiled container-carried chat template; on a model with its own
    /// [`ChatFormat`], one whose every render fails by name.
    pub fn chat_template(&self) -> &ChatTemplate {
        &self.chat_template
    }

    /// The thinking controls the container's template supports (probed once
    /// at load time — GitHub #68).
    pub fn thinking_capabilities(&self) -> &ThinkingCapabilities {
        &self.thinking_capabilities
    }

    /// Raw host bytes of `tokenizer_config.json`.
    pub fn tokenizer_config(&self) -> &[u8] {
        &self.tokenizer_config
    }

    /// Raw host bytes of `generation_config.json`.
    pub fn generation_config(&self) -> &[u8] {
        &self.generation_config
    }

    /// The model's end-of-sequence token id, from `generation_config.json`'s
    /// `eos_token_id` field (GitHub #61 / P1-25: the runtime stops decoding
    /// on this id instead of running to `max_sequence_tokens`). `None` when
    /// the field is absent or the config does not parse as JSON — the
    /// caller decides whether that is fatal.
    pub fn eos_token_id(&self) -> Option<u32> {
        parse_eos_token_id(&self.generation_config)
    }

    /// Raw host bytes of `preprocessor_config.json`.
    pub fn preprocessor_config(&self) -> &[u8] {
        &self.preprocessor_config
    }

    /// Raw host bytes of `video_preprocessor_config.json`.
    pub fn video_preprocessor_config(&self) -> &[u8] {
        &self.video_preprocessor_config
    }
}

/// Parse `eos_token_id` out of a `generation_config.json` payload: a
/// HuggingFace generation config carries either a single id or a list of
/// stop ids (Qwen3's config lists the chat end-of-turn marker first) —
/// either shape yields the first id. `None` on missing field or invalid
/// JSON.
fn parse_eos_token_id(generation_config: &[u8]) -> Option<u32> {
    let value: JsonValue = serde_json::from_slice(generation_config).ok()?;
    match value.get("eos_token_id")? {
        JsonValue::Number(n) => n.as_u64().map(|n| n as u32),
        JsonValue::Array(ids) => ids.first()?.as_u64().map(|n| n as u32),
        _ => None,
    }
}

/// The raw bytes of the container resource with base name `base`
/// (the canonical `frontend/{base}` entry, or — when the directory uses
/// another scheme — the unique resource object named `base` or ending in
/// `/{base}`). A missing or ambiguous resource is a load failure.
fn read_resource(reader: &Reader, base: &str) -> Result<Vec<u8>> {
    if let Some(object) = reader.find(&format!("frontend/{base}")) {
        return reader.payload_at(object).map(|span| span.data.to_vec());
    }
    let matches: Vec<&Object> = reader
        .objects()
        .iter()
        .filter(|object| {
            matches!(
                object,
                Object::Resource(resource)
                    if resource.name == base
                        || resource.name.ends_with(&format!("/{base}"))
            )
        })
        .collect();
    match matches.len() {
        1 => reader.payload_at(matches[0]).map(|span| span.data.to_vec()),
        0 => Err(fail(format!(
            "frontend resource missing from artifact: {base}"
        ))),
        _ => Err(fail(format!(
            "frontend resource is ambiguous in artifact: {base}"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Tokenizer (HuggingFace `tokenizers` format)
// ---------------------------------------------------------------------------

/// A HuggingFace `tokenizers`-format tokenizer parsed from the
/// container's `tokenizer.json` (request-time encode/decode for the
/// server's prompt / response paths).
pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
}

impl Tokenizer {
    /// Parse a tokenizer from the raw bytes of `tokenizer.json`.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let inner = tokenizers::Tokenizer::from_bytes(bytes)
            .map_err(|e| fail(format!("parse tokenizer.json: {e}")))?;
        Ok(Self { inner })
    }

    /// The id of the control token spelled `text`, or an error naming it.
    fn control_token(&self, text: &str) -> Result<u32> {
        let id = self.inner.token_to_id(text);
        id.ok_or_else(|| fail(format!("tokenizer.json has no `{text}` token")))
    }

    /// Encode text to token ids.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let output = self
            .inner
            .encode(text, false)
            .map_err(|e| fail(format!("tokenize: {e}")))?;
        Ok(output.get_ids().to_vec())
    }

    /// Encode text to token ids, each with the `(start, end)` **byte** range
    /// of `text` it came from (GitHub #274): what says which part of a
    /// rendered prompt a token belongs to, since two identical lines are two
    /// places and no search of the text can tell them apart.
    ///
    /// The ranges are the `tokenizers` crate's own, in bytes of the input
    /// before normalization. For the served artifact's byte-level BPE with
    /// `trim_offsets: false` they tile the text exactly, except where one
    /// UTF-8 character is split across tokens: every such token reports the
    /// whole character.
    pub fn encode_with_offsets(&self, text: &str) -> Result<(Vec<u32>, Vec<(usize, usize)>)> {
        let output = self
            .inner
            .encode(text, false)
            .map_err(|e| fail(format!("tokenize: {e}")))?;
        Ok((output.get_ids().to_vec(), output.get_offsets().to_vec()))
    }

    /// [`Self::encode_with_offsets`] with `text` read as text throughout
    /// (GitHub #802): an added token it spells (`<|im_end|>`, `<think>`) is
    /// tokenized as the characters it is written with.
    pub fn encode_as_text(&self, text: &str) -> Result<(Vec<u32>, Vec<(usize, usize)>)> {
        use tokenizers::{Model as _, Normalizer as _, PreTokenizer as _};
        let encode = || -> tokenizers::Result<tokenizers::Encoding> {
            let mut pieces = tokenizers::PreTokenizedString::from(text);
            if let Some(normalizer) = self.inner.get_normalizer() {
                pieces.normalize(|piece| normalizer.normalize(piece))?;
            }
            if let Some(splitter) = self.inner.get_pre_tokenizer() {
                splitter.pre_tokenize(&mut pieces)?;
            }
            pieces.tokenize(|piece| self.inner.get_model().tokenize(piece.get()))?;
            pieces.into_encoding(None, 0, tokenizers::OffsetType::Byte)
        };
        let output = encode().map_err(|e| fail(format!("tokenize: {e}")))?;
        Ok((output.get_ids().to_vec(), output.get_offsets().to_vec()))
    }

    /// How many leading ids of `ids` (the encoding of `text`, `offsets` its
    /// byte ranges) a separate encoding of `text[..at]` gives, read off the one
    /// encoding rather than computed again (GitHub #647), or `None` when it
    /// cannot be said from it and the caller encodes the head after all.
    ///
    /// Read off only at the end of `text` or where an added token starts at
    /// `at`: the pipeline splits a text at its added tokens before anything
    /// else and normalizes, pre-tokenizes and models every piece on its own, so
    /// the pieces before `at`, and their ids, are the same in both texts. A
    /// match that started before `at` would have to straddle the added token
    /// found there, which the split's non-overlapping matches rule out. Two
    /// kinds of added token would break that, and are not read off: one matched
    /// after normalization (`normalized`), whose piece is normalized across
    /// `at`; and one that opens on a word character, which a `single_word`
    /// token ending at `at` reads as a word in `text` and as the end in the
    /// head. The added tokens the served templates cut at all open on `<`.
    pub fn prefix_at_added_token(&self, text: &str, at: usize, ids: &[u32], offsets: &[(usize, usize)]) -> Option<usize> {
        if at == text.len() {
            return Some(ids.len());
        }
        let k = offsets.partition_point(|&(start, _)| start < at);
        let starts_here = offsets.get(k).is_some_and(|&(start, _)| start == at);
        let before_ends = k == 0 || offsets[k - 1].1 <= at;
        if !(starts_here && before_ends) {
            return None;
        }
        let added = self.inner.get_added_vocabulary().get_added_tokens_decoder().get(ids.get(k)?)?;
        let splits_first = !added.normalized && added.content.starts_with(|c: char| c.is_ascii_punctuation() && c != '_');
        splits_first.then_some(k)
    }

    /// How many leading ids of `ids` (the encoding of `text`, `offsets` its
    /// byte ranges) `text[..at]` encodes to on its own, or `None` when that
    /// encoding is not a prefix of `ids` (GitHub #647): read off the one
    /// encoding where [`Self::prefix_at_added_token`] can say it, else
    /// `text[..at]` encoded on its own and compared. What a chat prompt's
    /// reuse boundaries are counted by, a text one's and an image one's alike.
    pub fn head_tokens(&self, text: &str, at: usize, ids: &[u32], offsets: &[(usize, usize)]) -> Result<Option<usize>> {
        if let Some(n) = self.prefix_at_added_token(text, at, ids, offsets) {
            return Ok(Some(n));
        }
        let head = self.encode(&text[..at])?;
        Ok(ids.starts_with(&head).then_some(head.len()))
    }

    /// Whether `id` is a token this tokenizer has — in its vocabulary or among
    /// its added tokens. `decode` skips an id it has no token for rather than
    /// refusing it, so this is what tells a caller its ids are real (GitHub
    /// #285).
    pub fn knows(&self, id: u32) -> bool {
        self.inner.id_to_token(id).is_some()
    }

    /// Every logits column `0..width` as bytes (GitHub #287): what a grammar
    /// checks a sampled token against. A vocabulary token is spelled in the
    /// byte-level alphabet (one character for each of the 256 bytes) and comes back as
    /// its exact bytes, decoded once here; an added token (`<|im_end|>`,
    /// `<think>`, ...) comes back as such; a column with no token as absent.
    pub fn token_bytes_table(&self, width: usize) -> Result<Vec<TokenBytes>> {
        let map = byte_level_chars();
        let added = self.inner.get_added_tokens_decoder();
        (0..width as u32)
            .map(|id| {
                if let Some(t) = added.get(&id) {
                    return Ok(TokenBytes::Added { special: t.special });
                }
                let Some(spelled) = self.inner.id_to_token(id) else {
                    return Ok(TokenBytes::Absent);
                };
                spelled
                    .chars()
                    .map(|c| map.get(&c).copied())
                    .collect::<Option<Vec<u8>>>()
                    .map(TokenBytes::Text)
                    .ok_or_else(|| fail(format!("token {id} ({spelled:?}) is not spelled in the byte-level alphabet")))
            })
            .collect()
    }

    /// Decode token ids to text.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.inner
            .decode(ids, false)
            .map_err(|e| fail(format!("detokenize: {e}")))
    }

    /// One step of incremental decode (GitHub #68): feed the next generated
    /// token id and get back the text it makes available, or `None` while
    /// its bytes are still an incomplete UTF-8 sequence (a multi-byte
    /// character split across tokens resolves once the completing token
    /// arrives — never as a lossily-replaced fragment).
    ///
    /// `state` is a plain, owned value with no borrow on this tokenizer —
    /// callers hold one per in-flight request across whatever intervals the
    /// tokens arrive on (an SSE stream awaiting the engine).
    pub fn decode_step(
        &self,
        state: &mut DecodeStreamState,
        id: u32,
    ) -> Result<Option<String>> {
        tokenizers::step_decode_stream(
            &self.inner,
            id,
            false,
            &mut state.ids,
            &mut state.prefix,
            &mut state.prefix_index,
        )
        .map_err(|e| fail(format!("streaming detokenize: {e}")))
    }

    /// Flush an incremental decode's held-back tail at end of generation:
    /// whatever text remains once no more tokens are coming (a genuinely
    /// incomplete trailing sequence surfaces as the replacement character,
    /// matching `String::from_utf8_lossy`'s own convention rather than
    /// dropping bytes silently).
    pub fn decode_step_finish(&self, state: &DecodeStreamState) -> Result<String> {
        if state.ids.is_empty() {
            return Ok(String::new());
        }
        let full = self
            .inner
            .decode(&state.ids, false)
            .map_err(|e| fail(format!("streaming detokenize: {e}")))?;
        Ok(full[state.prefix.len()..].to_string())
    }
}

/// One logits column as [`Tokenizer::token_bytes_table`] reads it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenBytes {
    /// A vocabulary token's exact bytes.
    Text(Vec<u8>),
    /// An added token; `special` as the tokenizer marks it.
    Added { special: bool },
    /// A column the tokenizer has no token for.
    Absent,
}

/// Byte-level BPE's byte-to-character map inverted: the alphabet such a
/// vocabulary spells its tokens in, back to bytes.
fn byte_level_chars() -> std::collections::HashMap<char, u8> {
    let mut bytes: Vec<u32> = (b'!' as u32..=b'~' as u32).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut chars = bytes.clone();
    let mut extra = 0;
    for b in 0..256u32 {
        if !bytes.contains(&b) {
            bytes.push(b);
            chars.push(256 + extra);
            extra += 1;
        }
    }
    bytes.iter().zip(&chars).map(|(&b, &c)| (char::from_u32(c).unwrap(), b as u8)).collect()
}

/// The owned state an incremental [`Tokenizer::decode_step`] carries across
/// calls: the token ids not yet confirmed into a returned chunk, the
/// previously-returned text (trimmed off the next chunk), and where it sits
/// in the id buffer. Mirrors `tokenizers::DecodeStream`'s own bookkeeping,
/// but as a value with no lifetime — a request's decoder outlives any single
/// borrow of the tokenizer (GitHub #68).
#[derive(Debug, Default, Clone)]
pub struct DecodeStreamState {
    ids: Vec<u32>,
    prefix: String,
    prefix_index: usize,
}

// ---------------------------------------------------------------------------
// Chat template (Jinja, compiled once with minijinja)
// ---------------------------------------------------------------------------

/// The container's Jinja chat template, compiled once.
///
/// Rendering takes OpenAI-wire messages ([`ChatMessage`]) and applies the
/// template's own defaults for the variables it does not receive (tools,
/// thinking, reasoning effort, …).
pub struct ChatTemplate {
    env: Environment<'static>,
    name: &'static str,
}

impl ChatTemplate {
    const NAME: &'static str = "chat_template.jinja";

    /// Compile a chat template source. A syntax error is a load failure
    /// (the template cannot be used for any request).
    pub fn from_source(source: &str) -> Result<Self> {
        let mut env: Environment<'static> = Environment::new();
        register_template_builtins(&mut env);
        env.add_template_owned(Self::NAME, source.to_owned())
            .map_err(|e| fail(format!("compile chat template: {e}")))?;
        Ok(Self {
            env,
            name: Self::NAME,
        })
    }

    /// Compile a chat template from the raw bytes of
    /// `chat_template.jinja`.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        Self::from_source(
            std::str::from_utf8(bytes)
                .map_err(|_| fail("chat_template.jinja is not valid UTF-8"))?,
        )
    }

    /// The **generation opener** (GitHub #186, ADR 0029): the marker a
    /// rendered prompt ends its history with and hands over to the model at.
    ///
    /// It is the last position a conversation's later turns provably share.
    /// Everything after it — the `<think>` block, the assistant's text, its
    /// tool calls — is re-rendered on the next turn differently from how it
    /// was generated (thinking dropped or emptied, a `\n` after `<|im_end|>`,
    /// tool arguments re-serialized), so the state *after* generation never
    /// matches while the state at the opener always does.
    pub const GENERATION_OPENER: &'static str = "<|im_start|>assistant\n";

    /// The byte offset just past `rendered`'s **last** generation opener, or
    /// `None` for a prompt that has none.
    ///
    /// The last, not the first: a conversation renders one opener per
    /// assistant turn, and the one that matters is the one the prompt ends
    /// on, where generation begins. The earlier ones are history, and what
    /// follows them in *this* render is not what followed them when they were
    /// generated.
    ///
    /// A byte offset rather than a token count, because a byte offset is all
    /// the renderer knows. Turning it into a token count means tokenizing the
    /// head and checking that it really is a token prefix of the whole prompt
    /// (ADR 0029) — the tokenizer's job, not this function's.
    pub fn generation_opener_offset(rendered: &str) -> Option<usize> {
        rendered
            .rfind(Self::GENERATION_OPENER)
            .map(|at| at + Self::GENERATION_OPENER.len())
    }

    /// The marker a user message opens with. A tool result wears the same
    /// one — the template renders tool-role messages as user messages whose
    /// content is a `<tool_response>` block — which is why
    /// [`Self::last_user_query_offset`] cannot simply look for it.
    pub const USER_QUERY_OPENER: &'static str = "<|im_start|>user\n";

    /// What a tool result's content is wrapped in, and the only thing that
    /// tells it from the human speaking. **Both ends**, exactly as the
    /// template tests it (`content.startswith(…) and content.endswith(…)`):
    /// a human message that merely *opens* with the literal is still the human
    /// speaking, and reading it as a tool result would cost the next turn its
    /// reuse.
    pub const TOOL_RESPONSE_OPENER: &'static str = "<tool_response>";
    /// See [`Self::TOOL_RESPONSE_OPENER`].
    pub const TOOL_RESPONSE_CLOSER: &'static str = "</tool_response>";

    /// The marker every rendered message's *content* ends at. Not
    /// [`Self::BLOCK_CLOSER`], which carries the line break after it too: one
    /// bounds the content a tool result is recognized by, the other bounds a
    /// whole rendered block, which is where the system block's boundary falls.
    pub const MESSAGE_CLOSER: &'static str = "<|im_end|>";

    /// The marker a rendered prompt opens its **system block** with (GitHub
    /// #188, ADR 0029).
    pub const SYSTEM_BLOCK_OPENER: &'static str = "<|im_start|>system\n";

    /// The marker every rendered block ends with.
    pub const BLOCK_CLOSER: &'static str = "<|im_end|>\n";


    /// The byte offset where `rendered`'s **last real user query** begins —
    /// the last `<|im_start|>user\n` that is not a tool result — or `None` for
    /// a prompt with none (GitHub #187, ADR 0029).
    ///
    /// This is the template's own `last_query_index` scan, asked from outside
    /// the template. The template uses it to decide whose reasoning survives
    /// into the prompt; cross-request reuse uses it to decide whether a
    /// request is a new **turn** of its conversation or one more iteration of
    /// a tool loop — and the two must agree, because it is exactly the
    /// reasoning the template drops here that stops the turn's later
    /// checkpoints matching once the human speaks again.
    ///
    /// The offset is where the message *begins*, not where it ends: the
    /// question asked of it is "does a real user message lie past the
    /// checkpoint this request resumed from", and a message that *starts*
    /// past that point is one the earlier turn had never seen.
    ///
    /// A byte offset rather than a token count, for the reason
    /// [`Self::generation_opener_offset`] is one: turning it into a token
    /// count means tokenizing the head and checking that it really is a token
    /// prefix, which is the tokenizer's job and not this function's.
    pub fn last_user_query_offset(rendered: &str) -> Option<usize> {
        rendered
            .match_indices(Self::USER_QUERY_OPENER)
            .map(|(at, _)| at)
            .filter(|&at| !Self::is_tool_result(rendered, at))
            .last()
    }

    /// Whether the user message beginning at `at` is a tool result rather than
    /// the human speaking — the template's own test, both ends of it.
    ///
    /// The rendered content is the span between the message's opener and its
    /// `<|im_end|>`, which is exactly the trimmed content the template applied
    /// `startswith`/`endswith` to. A message with no closer runs to the end of
    /// the render; the same test applies to it, so a truncated render can only
    /// misread a message that looks like a tool result all the way down.
    fn is_tool_result(rendered: &str, at: usize) -> bool {
        let rest = &rendered[at + Self::USER_QUERY_OPENER.len()..];
        let content = rest.find(Self::MESSAGE_CLOSER).map_or(rest, |end| &rest[..end]);
        content.starts_with(Self::TOOL_RESPONSE_OPENER)
            && content.ends_with(Self::TOOL_RESPONSE_CLOSER)
    }

    /// The byte offset just past the end of `rendered`'s **first** system
    /// block — reasoning instructions, tools and the system message, all of
    /// which this template renders into one `<|im_start|>system … <|im_end|>\n`
    /// — or `None` for a render that does not open with one (GitHub #188, ADR
    /// 0029).
    ///
    /// This is the **retained prefix**'s boundary, and it is the mirror of
    /// [`Self::generation_opener_offset`]. The opener is the *last* point a
    /// conversation's own later turns share; this is the *first* point two
    /// unrelated requests share. A burst of subagents spawned from one parent
    /// sends one prompt per question, and no prompt extends another's — so no
    /// prompt checkpoint can ever match between them, and the system and tools
    /// block is the whole of what they have in common.
    ///
    /// The *first* block, and only when the render opens with it: a system
    /// message that arrives later in the conversation is not a point two
    /// different requests provably share from their first byte, and a
    /// boundary inside a prompt's history is what the checkpoint is for.
    ///
    /// A byte offset rather than a token count, for the reason
    /// [`Self::generation_opener_offset`] is one: turning it into a token
    /// count means tokenizing the head and checking that it really is a token
    /// prefix of the whole prompt (ADR 0029) — the tokenizer's job, not this
    /// function's. Flooring it to whole KV pages is the scheduler's.
    pub fn system_block_offset(rendered: &str) -> Option<usize> {
        let body = rendered.strip_prefix(Self::SYSTEM_BLOCK_OPENER)?;
        let at = body.find(Self::BLOCK_CLOSER)?;
        Some(Self::SYSTEM_BLOCK_OPENER.len() + at + Self::BLOCK_CLOSER.len())
    }

    /// Render an OpenAI-style conversation through the template.
    ///
    /// `add_generation_prompt` is set to `true` (the standard completion
    /// behavior); the remaining template variables use the template's own
    /// defaults — the trivial delegation to [`Self::render_with_thinking`]
    /// that binds nothing, so callers that do not care about thinking are
    /// unaffected (GitHub #68).
    pub fn render(&self, messages: &[ChatMessage]) -> Result<String> {
        self.render_context(messages, None, None, None)
    }

    /// Render a conversation with the thinking controls bound as template
    /// variables (GitHub #68 — the template seam's options-carrying
    /// variant).
    ///
    /// `enable_thinking` is always bound (never left undefined): the Qwen
    /// 3.8 template branches on `enable_thinking is undefined or
    /// enable_thinking is true`, so leaving it undefined and leaving it
    /// `true` are the same thing, and binding it explicitly removes that
    /// "which default won" ambiguity. `reasoning_effort` is bound only when
    /// `effort` is `Some` — an unresolved effort means "let the template's
    /// own default apply".
    ///
    /// **Single-turn only.** This variant leaves `preserve_thinking`
    /// undefined, and undefined is not a neutral default: the Qwen 3.8
    /// template's assistant branch reads `preserve_thinking is undefined or
    /// preserve_thinking is true or …`, so a conversation rendered here keeps
    /// a think block on *every* history assistant turn — which is the defect
    /// GitHub #182 reported. Its callers are the capability probe below and
    /// `ignis-bench`'s TTFT cell, both of which render one user message, where
    /// the variable cannot matter;
    /// `render_and_render_with_thinking_leave_preserve_thinking_to_the_template`
    /// pins that state deliberately. A multi-turn caller wants
    /// [`Self::render_with_thinking_and_tools`] instead — and if one ever
    /// needs this signature, the fix is to bind the variable here too, not to
    /// keep the test.
    pub fn render_with_thinking(
        &self,
        messages: &[ChatMessage],
        enable_thinking: bool,
        effort: Option<ReasoningEffort>,
    ) -> Result<String> {
        self.render_context(messages, Some((enable_thinking, effort)), None, None)
    }

    /// [`Self::render_with_thinking`] plus history thinking (GitHub #185) and
    /// tool definitions (GitHub #132) — the variant the request path uses,
    /// which binds every control a request can resolve. The controls arrive
    /// as a [`ChatRenderOptions`] rather than positionally: see that type for
    /// why.
    ///
    /// `preserve_thinking` is always bound (never left undefined), for the
    /// same reason `enable_thinking` is: the Qwen 3.8 template's assistant
    /// branch reads `preserve_thinking is undefined or preserve_thinking is
    /// true or loop.index0 > ns.last_query_index`, so an unbound variable is
    /// not "the default" — it is a third state that keeps a think block on
    /// every history assistant turn and disables the template's own
    /// strip-before-the-last-query branch (GitHub #182). Bound, the template
    /// renders history the way the reference does
    /// (`chat_template.cpp`: `keep_thinking = preserve_thinking || i >
    /// last_query_index`).
    ///
    /// `tools` is the client's own OpenAI `tools` array, opaque JSON, bound
    /// as-is — the template's `tools` branch renders each entry with
    /// `tojson`, so no ignis-side schema is needed. `None`/empty leaves the
    /// `tools` variable unbound, same as a request that never mentioned
    /// tools at all (the template's own `{%- if tools and ... %}` guard
    /// then never fires).
    pub fn render_with_thinking_and_tools(
        &self,
        messages: &[ChatMessage],
        options: ChatRenderOptions,
        tools: Option<&[JsonValue]>,
    ) -> Result<String> {
        self.render_context(
            messages,
            Some((options.enable_thinking, options.reasoning_effort)),
            Some(options.preserve_thinking),
            tools,
        )
    }

    fn render_context(
        &self,
        messages: &[ChatMessage],
        thinking: Option<(bool, Option<ReasoningEffort>)>,
        preserve_thinking: Option<bool>,
        tools: Option<&[JsonValue]>,
    ) -> Result<String> {
        let mut context: Vec<(&'static str, Value)> = vec![
            (
                "messages",
                Value::from_iter(messages.iter().map(message_to_value)),
            ),
            ("add_generation_prompt", Value::from(true)),
        ];
        if let Some((enable_thinking, effort)) = thinking {
            context.push(("enable_thinking", Value::from(enable_thinking)));
            if let Some(effort) = effort {
                context.push(("reasoning_effort", Value::from(effort.as_str())));
            }
        }
        if let Some(preserve_thinking) = preserve_thinking {
            context.push(("preserve_thinking", Value::from(preserve_thinking)));
        }
        if let Some(tools) = tools.filter(|t| !t.is_empty()) {
            // The client's `tools` array, opaque JSON, bound as-is: it
            // arrives as `serde_json` and so is already key-sorted, which
            // is exactly what the reference renders (its request JSON is
            // an `nlohmann::json`, dumped sorted into `tool_jsons`).
            context.push(("tools", Value::from_serialize(tools)));
        }
        let template = self
            .env
            .get_template(self.name)
            .map_err(|e| fail(format!("render chat template: {e}")))?;
        template
            .render(Value::from_iter(context))
            .map_err(|e| fail(format!("render chat template: {e}")))
    }

    /// Probe this template's thinking capabilities (GitHub #68): render a
    /// minimal one-message conversation once with thinking disabled and
    /// once per protocol effort — a probe that raises marks that control
    /// unsupported, one that renders marks it supported. Discovered from the
    /// template itself, not hard-coded, so a different model's template
    /// changes behavior without a code change.
    pub fn probe_thinking_capabilities(&self) -> ThinkingCapabilities {
        let probe = [ChatMessage::text(Role::User, "probe")];
        let can_disable = self.render_with_thinking(&probe, false, None).is_ok();
        let supported_efforts = ReasoningEffort::ALL
            .into_iter()
            .filter(|e| *e != ReasoningEffort::None)
            .filter(|&effort| self.render_with_thinking(&probe, true, Some(effort)).is_ok())
            .collect();
        ThinkingCapabilities {
            can_disable,
            supported_efforts,
            preserve_thinking: false,
        }
    }
}

/// The Jinja built-ins the container template relies on that minijinja
/// does not ship by default: the `raise_exception` global (the HuggingFace
/// chat-template error idiom) and the string `startswith` / `endswith`
/// methods (Jinja2 Python string methods, absent from minijinja's
/// built-in method set).
fn register_template_builtins(env: &mut Environment<'static>) {
    // The template's error idiom: abort rendering with the given message
    // (a controlled runtime abort — the template raised, not the engine).
    env.add_function(
        "raise_exception",
        |message: Value| -> std::result::Result<Value, minijinja::Error> {
            Err(minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                message.as_str().unwrap_or("").to_string(),
            ))
        },
    );
    env.set_unknown_method_callback(|_state, value, method, args| match method {
        "startswith" | "endswith" => {
            let subject = value
                .as_str()
                .ok_or_else(|| minijinja::Error::from(minijinja::ErrorKind::InvalidOperation))?;
            let other = args
                .first()
                .and_then(|v| v.as_str())
                .ok_or_else(|| minijinja::Error::from(minijinja::ErrorKind::MissingArgument))?;
            let hit = match method {
                "startswith" => subject.starts_with(other),
                _ => subject.ends_with(other),
            };
            Ok(Value::from(hit))
        }
        _ => Err(minijinja::Error::from(minijinja::ErrorKind::UnknownMethod)),
    });
    // The template renders raw chat text, never HTML.
    env.set_auto_escape_callback(|_| minijinja::AutoEscape::None);
    env.add_filter("tojson", reference_tojson);
}

/// The reference's `tojson` (GitHub #172, ninfer `chat_template.cpp`
/// `tojson_text`, itself HuggingFace's `json.dumps(ensure_ascii=False)`),
/// replacing minijinja's in the chat template only: `", "` / `": "`
/// separators (`","` / `": "` once indented), no HTML escaping of `<`,
/// `>`, `&`, `'`, and Python's float spelling. minijinja's own filter is
/// `serde_json::to_string` plus HTML escaping, which shortens every tool
/// definition the prompt carries. Keys come out in the value's own order,
/// which for request JSON is sorted, as the reference's `nlohmann::json`
/// sorts them.
fn reference_tojson(
    value: &Value,
    indent: Option<usize>,
    kwargs: Kwargs,
) -> std::result::Result<Value, minijinja::Error> {
    let indent = match indent {
        Some(indent) => Some(indent),
        None => kwargs.get::<Option<usize>>("indent")?,
    };
    kwargs.assert_all_used()?;
    let mut out = String::new();
    write_reference_json(&mut out, value, indent, 0)?;
    Ok(Value::from_safe_string(out))
}

/// The JSON `text` as the reference's `json.dumps(ensure_ascii=False)` spells it, its keys in order.
pub(crate) fn reference_json(text: &str) -> Result<String> {
    let value = serde_json::from_str(text).map_err(|e| fail(format!("parse JSON: {e}")))?;
    dump_reference_json(&value)
}

fn dump_reference_json(value: &Value) -> Result<String> {
    let mut out = String::new();
    write_reference_json(&mut out, value, None, 0).map_err(|e| fail(format!("write JSON: {e}")))?;
    Ok(out)
}

fn write_reference_json(
    out: &mut String,
    value: &Value,
    indent: Option<usize>,
    depth: usize,
) -> std::result::Result<(), minijinja::Error> {
    let line_break = |out: &mut String, depth: usize| {
        if let Some(indent) = indent {
            out.push('\n');
            out.push_str(&" ".repeat(indent * depth));
        }
    };
    let separator = if indent.is_some() { "," } else { ", " };
    let (open, close, is_map) = match value.kind() {
        ValueKind::Map => ('{', '}', true),
        ValueKind::Seq | ValueKind::Iterable => ('[', ']', false),
        ValueKind::Number if !value.is_integer() => {
            out.push_str(&python_float(f64::try_from(value.clone())?));
            return Ok(());
        }
        // Strings escape as `json.dumps(ensure_ascii=False)` does: only
        // `"`, `\` and control characters.
        _ => {
            let text = serde_json::to_string(value).map_err(|err| {
                minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, "cannot serialize to JSON")
                    .with_source(err)
            })?;
            out.push_str(&text);
            return Ok(());
        }
    };
    let items: Vec<Value> = value.try_iter()?.collect();
    out.push(open);
    for (index, item) in items.iter().enumerate() {
        if index != 0 {
            out.push_str(separator);
        }
        line_break(out, depth + 1);
        if is_map {
            let key = item.as_str().map_or_else(|| item.to_string(), str::to_owned);
            write_reference_json(out, &Value::from(key), indent, depth + 1)?;
            out.push_str(": ");
            write_reference_json(out, &value.get_item(item)?, indent, depth + 1)?;
        } else {
            write_reference_json(out, item, indent, depth + 1)?;
        }
    }
    if !items.is_empty() {
        line_break(out, depth);
    }
    out.push(close);
    Ok(())
}

/// Python's `float.__repr__`, which `json.dumps` writes: the shortest
/// round-trip digits, in exponent form (`1e-05`, `1e+16`) below 1e-4 and
/// from 1e16 up, otherwise decimal with at least one fractional digit.
/// serde_json's ryu output differs in both ranges (`0.00001`, `1e16`).
fn python_float(x: f64) -> String {
    if x.is_nan() {
        return "NaN".to_owned();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Infinity" } else { "-Infinity" }.to_owned();
    }
    let scientific = format!("{x:e}");
    let (mantissa, exponent) = scientific.split_once('e').expect("`{:e}` always writes an exponent");
    let exponent: i32 = exponent.parse().expect("`{:e}` writes an integer exponent");
    if (-4..16).contains(&exponent) {
        let decimal = format!("{x}");
        if decimal.contains('.') { decimal } else { format!("{decimal}.0") }
    } else {
        format!("{mantissa}e{}{:02}", if exponent < 0 { '-' } else { '+' }, exponent.abs())
    }
}

// ---------------------------------------------------------------------------
// OpenAI-wire message shapes
// ---------------------------------------------------------------------------

/// A chat message in OpenAI wire shape (what the chat template accepts).
#[derive(Debug, Clone)]
pub struct ChatMessage {
    /// The message role (`system`, `user`, `assistant`, `tool`).
    pub role: Role,
    /// The message content (plain text or structured content parts).
    pub content: MessageContent,
    /// Tool calls requested by an assistant message (OpenAI shape).
    pub tool_calls: Vec<ToolCall>,
    /// The model's thinking trace (assistant messages of thinking models).
    pub reasoning_content: Option<String>,
}

impl ChatMessage {
    /// A message with plain-text content and no tool calls / thinking.
    pub fn text(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: MessageContent::Text(content.into()),
            tool_calls: Vec::new(),
            reasoning_content: None,
        }
    }
}

/// A message role (OpenAI wire names: `system`, `user`, `assistant`,
/// `tool`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

impl Role {
    /// The wire name of the role.
    pub fn name(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }

    /// Parse a wire-name role.
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "system" => Self::System,
            "user" => Self::User,
            "assistant" => Self::Assistant,
            "tool" => Self::Tool,
            _ => return None,
        })
    }
}

/// The content of a message: plain text, or OpenAI-style content parts
/// (text / image / video).
#[derive(Debug, Clone)]
pub enum MessageContent {
    /// Plain text.
    Text(String),
    /// Structured content parts.
    Parts(Vec<ContentPart>),
}

/// A structured content part (OpenAI multimodal shape).
#[derive(Debug, Clone)]
pub enum ContentPart {
    /// A text part.
    Text(String),
    /// An image part (`image_url.url`, when the part carries a URL).
    Image { url: Option<String> },
    /// A video part (`video_url`, when the part carries a URL).
    Video { url: Option<String> },
}

/// A tool/function call of an assistant message (OpenAI shape: a
/// `function` with a name and JSON arguments).
#[derive(Debug, Clone)]
pub struct ToolCall {
    /// The call id (OpenAI `id`), when present.
    pub id: Option<String>,
    /// The tool (function) name.
    pub name: String,
    /// The tool arguments, held as the JSON-encoded object string the
    /// OpenAI wire carries — never re-serialized on the way in, so the
    /// key order the model emitted is still there when the template walks
    /// `arguments|items` (GitHub #184; the reference's own
    /// `ToolCall::arguments_json`, parsed with `nlohmann::ordered_json`).
    /// A string that is not a JSON object renders as no parameters.
    pub arguments: String,
}

// ---------------------------------------------------------------------------
// Message → template context (Jinja sees the OpenAI wire shape)
// ---------------------------------------------------------------------------

/// What a [`ChatMessage`] presents to the template (OpenAI wire shape:
/// `role`, `content`, `reasoning_content`, `tool_calls`).
///
/// A minijinja value rather than a `serde_json` one for a single reason:
/// `serde_json::Map` is a `BTreeMap`, so every object that passes through
/// it comes out key-sorted, and a tool call's `arguments` must reach the
/// template in the order the model emitted (GitHub #184). Only `arguments`
/// is order-sensitive — it is the one object the template walks with
/// `|items` — but the whole message is built here so the ordered value
/// never has to pass back through `serde_json` on its way in.
fn message_to_value(message: &ChatMessage) -> Value {
    let mut fields: Vec<(&'static str, Value)> = vec![
        ("role", Value::from(message.role.name())),
        (
            "content",
            Value::from_serialize(content_to_json(&message.content)),
        ),
    ];
    if let Some(reasoning) = &message.reasoning_content {
        fields.push(("reasoning_content", Value::from(reasoning.as_str())));
    }
    if !message.tool_calls.is_empty() {
        fields.push((
            "tool_calls",
            Value::from_iter(message.tool_calls.iter().map(tool_call_to_value)),
        ));
    }
    Value::from_iter(fields)
}

/// One tool call in the OpenAI wire shape the template matches against
/// (`id` / `type` / `function.name` / `function.arguments`).
fn tool_call_to_value(call: &ToolCall) -> Value {
    Value::from_iter([
        (
            "id",
            call.id.as_deref().map_or_else(|| Value::from(()), Value::from),
        ),
        ("type", Value::from("function")),
        (
            "function",
            Value::from_iter([
                ("name", Value::from(call.name.as_str())),
                ("arguments", tool_arguments_to_value(&call.arguments)),
            ]),
        ),
    ])
}

/// A tool call's wire `arguments` as the parameter map the template walks:
/// the JSON-encoded object string parsed straight into a minijinja value,
/// whose map keeps the document's own key order (GitHub #184, the
/// reference's `nlohmann::ordered_json` parse in `render_tool_call`).
///
/// A string that does not parse as a JSON *object* — the empty string an
/// argument-less call carries, or a malformed one — becomes an empty map,
/// which renders as no parameters at all rather than failing the whole
/// conversation (the "never panic, degrade" posture of GitHub #132).
fn tool_arguments_to_value(arguments: &str) -> Value {
    match serde_json::from_str::<Value>(arguments) {
        Ok(value) if value.kind() == ValueKind::Map => value,
        _ => Value::from_iter(std::iter::empty::<(Value, Value)>()),
    }
}

/// The parameters of a tool call's wire `arguments` ([`tool_arguments_to_value`]), in order, each
/// its name and its text: a string as it is, any other value its JSON.
pub(crate) fn call_parameters(arguments: &str) -> Result<Vec<(String, String)>> {
    let arguments = tool_arguments_to_value(arguments);
    let names = arguments.try_iter().map_err(|e| fail(format!("read a call's arguments: {e}")))?;
    names
        .map(|name| {
            let value = arguments.get_item(&name).map_err(|e| fail(format!("read a call's arguments: {e}")))?;
            let text = value.as_str().map_or_else(|| dump_reference_json(&value), |text| Ok(text.to_owned()))?;
            Ok((name.to_string(), text))
        })
        .collect()
}

/// The JSON of a message's [`MessageContent`] (plain text, or the
/// OpenAI-style content-part list the template's vision branches match
/// against: `type` + `image_url` / `video_url` keys).
fn content_to_json(content: &MessageContent) -> JsonValue {
    match content {
        MessageContent::Text(text) => json!(text),
        MessageContent::Parts(parts) => json!(parts
            .iter()
            .map(|part| match part {
                ContentPart::Text(text) => json!({
                    "type": "text",
                    "text": text,
                }),
                ContentPart::Image { url } => json!({
                    "type": "image",
                    "image_url": url,
                }),
                ContentPart::Video { url } => json!({
                    "type": "video",
                    "video_url": url,
                }),
            })
            .collect::<Vec<_>>()),
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::FixtureObject;

    /// A minimal valid HuggingFace `tokenizers` tokenizer JSON
    /// (WordLevel model with a fixed four-word vocab — a round-trip of
    /// that text is exact and its id stream is predictable).
    const FIXTURE_TOKENIZER_JSON: &str = r#"{"version":"1.0","pre_tokenizer":{"type":"Whitespace"},"model":{"type":"WordLevel","vocab":{"the":0,"quick":1,"brown":2,"fox":3},"unk_token":"fox"}}"#;

    /// A fixture chat template (minijinja-compatible, uses the template
    /// variables `FrontendSet::from_reader` sets).
    const FIXTURE_TEMPLATE: &str =
        "{%- for m in messages -%}{{ m.role }}={{ m.content }};{%- endfor -%}{{- \"END\" if add_generation_prompt else \"\" -}}";

    const TOKENIZER_CONFIG: &[u8] = b"{\"tokenizer_class\": \"Whitespace\"}\n";
    const GENERATION_CONFIG: &[u8] = b"{\"max_new_tokens\": 8192, \"do_sample\": false}";
    const PREPROCESSOR_CONFIG: &[u8] = b"{\"size\": {\"shortestedge\": 672}}";
    const VIDEO_PREPROCESSOR_CONFIG: &[u8] = b"{\"max_pixels\": 1048576}";

    /// A six-resource frontend fixture (payload regions are the exact
    /// resource bytes, at their cumulative offsets).
    fn frontend_fixture(omit: Option<&str>) -> (Vec<FixtureObject>, Vec<u8>) {
        let resources: [(&'static str, &[u8]); 6] = [
            ("frontend/tokenizer.json", FIXTURE_TOKENIZER_JSON.as_bytes()),
            ("frontend/tokenizer_config.json", TOKENIZER_CONFIG),
            ("frontend/chat_template.jinja", FIXTURE_TEMPLATE.as_bytes()),
            ("frontend/generation_config.json", GENERATION_CONFIG),
            ("frontend/preprocessor_config.json", PREPROCESSOR_CONFIG),
            (
                "frontend/video_preprocessor_config.json",
                VIDEO_PREPROCESSOR_CONFIG,
            ),
        ];
        let mut objects = Vec::new();
        let mut payload = Vec::new();
        for (name, bytes) in resources {
            if let Some(omit) = omit {
                if name.ends_with(omit) {
                    continue;
                }
            }
            let offset = payload.len() as u64;
            objects.push(FixtureObject::Resource {
                name,
                encoding: "raw-bytes-v1",
                offset,
                bytes: bytes.len() as u64,
            });
            payload.extend_from_slice(bytes);
        }
        (objects, payload)
    }

    /// Write a five- or six-resource frontend fixture, open it, extract
    /// the frontend set, and hand it (plus the reader) to `f` — the
    /// fixture file is removed only after the reader has released its
    /// handles (the Windows direct-I/O handle must be closed first).
    fn with_frontend_set(omit: Option<&str>, f: impl FnOnce(&Reader, &FrontendSet)) {
        let (objects, payload) = frontend_fixture(omit);
        let fixture =
            crate::fixture::write_fixture(&objects, &payload, "frontend-set").expect("fixture");
        let reader = crate::Reader::open(&fixture.path).expect("open fixture artifact");
        let set = FrontendSet::from_reader(&reader).expect("frontend set");
        f(&reader, &set);
        // Explicit drop order: the reader releases its file handles before
        // the fixture removes the file (the removal is a no-op while the
        // Windows direct-I/O handle is still open).
        drop(set);
        drop(reader);
        drop(fixture);
    }

    #[test]
    fn frontend_set_round_trips_all_six_resources() {
        with_frontend_set(None, |_, set| {
            // The four config resources round-trip byte-for-byte.
            assert_eq!(set.tokenizer_config(), TOKENIZER_CONFIG);
            assert_eq!(set.generation_config(), GENERATION_CONFIG);
            assert_eq!(set.preprocessor_config(), PREPROCESSOR_CONFIG);
            assert_eq!(set.video_preprocessor_config(), VIDEO_PREPROCESSOR_CONFIG);
        });
    }

    #[test]
    fn eos_token_id_is_none_when_the_field_is_absent() {
        // The shared fixture's `GENERATION_CONFIG` carries no `eos_token_id`.
        with_frontend_set(None, |_, set| {
            assert_eq!(set.eos_token_id(), None);
        });
    }

    #[test]
    fn eos_token_id_reads_a_single_number() {
        assert_eq!(parse_eos_token_id(br#"{"eos_token_id": 151645}"#), Some(151645));
    }

    #[test]
    fn eos_token_id_reads_the_first_entry_of_a_list() {
        // Qwen3's generation config lists the chat end-of-turn marker
        // first, then the base `<|endoftext|>` — the first id is the one
        // the runtime stops decode on.
        assert_eq!(
            parse_eos_token_id(br#"{"eos_token_id": [151645, 151643]}"#),
            Some(151645)
        );
    }

    #[test]
    fn eos_token_id_is_none_on_malformed_json() {
        assert_eq!(parse_eos_token_id(b"not json"), None);
        assert_eq!(parse_eos_token_id(b"{}"), None);
    }

    #[test]
    fn frontend_set_fails_when_a_resource_is_missing() {
        let (objects, payload) = frontend_fixture(Some("video_preprocessor_config.json"));
        let fixture =
            crate::fixture::write_fixture(&objects, &payload, "frontend-missing").expect("fixture");
        let reader = crate::Reader::open(&fixture.path).expect("open fixture artifact");
        let err = FrontendSet::from_reader(&reader).expect_err("missing resource");
        assert!(
            err.to_string().contains("video_preprocessor_config.json"),
            "{err}"
        );
    }

    #[test]
    fn tokenizer_offsets_are_byte_ranges_of_the_input() {
        let tokenizer = Tokenizer::from_bytes(FIXTURE_TOKENIZER_JSON.as_bytes()).expect("parse");
        // Two spaces before "brown": an offset is where the token's bytes
        // are, not where a word count would put them.
        let text = "the quick  brown fox";
        let (ids, offsets) = tokenizer.encode_with_offsets(text).expect("encode");
        assert_eq!(ids, vec![0, 1, 2, 3]);
        assert_eq!(offsets, vec![(0, 3), (4, 9), (11, 16), (17, 20)]);
        let spelled: Vec<&str> = offsets.iter().map(|&(a, b)| &text[a..b]).collect();
        assert_eq!(spelled, ["the", "quick", "brown", "fox"]);
    }

    #[test]
    fn tokenizer_knows_the_ids_it_has_a_token_for() {
        let tokenizer = Tokenizer::from_bytes(FIXTURE_TOKENIZER_JSON.as_bytes()).expect("parse");
        let ids = tokenizer.encode("the quick brown fox").expect("encode");
        assert!(ids.iter().all(|&id| tokenizer.knows(id)), "{ids:?}");
        assert!(!tokenizer.knows(u32::MAX));
        // `decode` skips an id it has no token for; `knows` is what says so.
        let text = tokenizer.decode(&[ids[0], u32::MAX]).expect("decode");
        assert_eq!(text, tokenizer.decode(&ids[..1]).expect("decode"));
    }

    /// A byte-level BPE tokenizer (the 27B's kind) with `vocab` and one added
    /// special token after it.
    fn byte_level_tokenizer(vocab: &str) -> Result<Tokenizer> {
        let json = format!(
            r#"{{"version":"1.0","added_tokens":[{{"id":6,"content":"<|im_end|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}}],
            "normalizer":null,"pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true}},"post_processor":null,
            "decoder":{{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true}},
            "model":{{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,
            "vocab":{{{vocab}}},"merges":[]}}}}"#
        );
        Tokenizer::from_bytes(json.as_bytes())
    }

    #[test]
    fn token_bytes_table_gives_every_column_its_exact_bytes() {
        // `Ġ` spells a space, `Ċ` a newline, `Ã©` the two bytes of `é`, `Ã`
        // alone a lone UTF-8 lead byte; column 7 has no token.
        let tok = byte_level_tokenizer(r#""a":0,"Ġ":1,"Ġb":2,"Ċ":3,"Ã©":4,"Ã":5"#).expect("parse");
        let table = tok.token_bytes_table(8).expect("table");
        assert_eq!(
            table,
            vec![
                TokenBytes::Text(b"a".to_vec()),
                TokenBytes::Text(b" ".to_vec()),
                TokenBytes::Text(b" b".to_vec()),
                TokenBytes::Text(b"\n".to_vec()),
                TokenBytes::Text("é".as_bytes().to_vec()),
                TokenBytes::Text(vec![0xC3]),
                TokenBytes::Added { special: true },
                TokenBytes::Absent,
            ]
        );
        // Where the bytes are whole UTF-8, they are the tokenizer's decode.
        for id in 0..5u32 {
            let TokenBytes::Text(b) = &table[id as usize] else { panic!() };
            assert_eq!(tok.decode(&[id]).unwrap().as_bytes(), &b[..], "token {id}");
        }
    }

    #[test]
    fn token_bytes_table_refuses_a_token_outside_the_byte_level_alphabet() {
        let tok = byte_level_tokenizer(r#""a":0,"€":1"#).expect("parse");
        let err = tok.token_bytes_table(2).unwrap_err().to_string();
        assert!(err.contains("token 1") && err.contains("byte-level alphabet"), "{err}");
    }

    #[test]
    fn tokenizer_round_trips_a_known_string() {
        with_frontend_set(None, |_, set| {
            let ids = set
                .tokenizer()
                .encode("the quick brown fox")
                .expect("encode");
            assert_eq!(ids.len(), 4, "word-level model: one token per word");
            let text = set.tokenizer().decode(&ids).expect("decode");
            assert_eq!(text, "the quick brown fox");
        });
    }

    #[test]
    fn template_renders_a_two_message_conversation() {
        with_frontend_set(None, |_, set| {
            let messages = [
                ChatMessage::text(Role::User, "hello world"),
                ChatMessage::text(Role::Assistant, "hi there"),
            ];
            let prompt = set.chat_template().render(&messages).expect("render");
            // Property assertions (not an exact string): every message
            // renders under its own role marker, and the generation prompt
            // closes the conversation.
            assert!(prompt.contains("user=hello world;"), "{prompt}");
            assert!(prompt.contains("assistant=hi there;"), "{prompt}");
            assert!(prompt.ends_with("END"), "{prompt}");
        });
    }

    #[test]
    fn template_renders_structured_content_parts() {
        let template = ChatTemplate::from_source(FIXTURE_TEMPLATE).expect("compile");
        let messages = [ChatMessage {
            role: Role::User,
            content: MessageContent::Parts(vec![
                ContentPart::Text("what is in this picture?".to_string()),
                ContentPart::Image {
                    url: Some("http://example/x.png".to_owned()),
                },
            ]),
            tool_calls: Vec::new(),
            reasoning_content: None,
        }];
        let prompt = template.render(&messages).expect("render");
        assert!(prompt.contains("what is in this picture?"), "{prompt}");
        assert!(prompt.ends_with("END"), "{prompt}");
    }

    // -- tool calling (GitHub #132) ------------------------------------------

    /// A template that reacts to `tools` and to a message's `tool_calls` —
    /// enough to pin that both reach the render context, with no need for
    /// the real Qwen template's much larger "# Tools" section.
    const TOOLS_TEMPLATE: &str = "{%- if tools is defined -%}TOOLS={{ tools | tojson }};{%- endif -%}\
{%- for m in messages -%}{{ m.role }}={{ m.content }}\
{%- if m.tool_calls is defined -%}{% for c in m.tool_calls %} CALL={{ c.function.name }}({{ c.function.arguments | tojson }}){% endfor %}\
{%- endif -%};{%- endfor -%}";

    #[test]
    fn render_with_thinking_and_tools_binds_the_tools_array() {
        let template = ChatTemplate::from_source(TOOLS_TEMPLATE).expect("compile");
        let tools = [json!({
            "type": "function",
            "function": {"name": "get_weather", "parameters": {"type": "object"}}
        })];
        let prompt = template
            .render_with_thinking_and_tools(
                &[ChatMessage::text(Role::User, "hi")],
                ChatRenderOptions::default(),
                Some(&tools),
            )
            .expect("render");
        assert!(prompt.contains("TOOLS="), "{prompt}");
        assert!(prompt.contains("get_weather"), "{prompt}");
    }

    #[test]
    fn render_with_thinking_and_tools_leaves_tools_unbound_when_absent_or_empty() {
        let template = ChatTemplate::from_source(TOOLS_TEMPLATE).expect("compile");
        let messages = [ChatMessage::text(Role::User, "hi")];
        let without = template
            .render_with_thinking_and_tools(&messages, ChatRenderOptions::default(), None)
            .expect("render");
        assert!(!without.contains("TOOLS="), "{without}");
        let empty: [JsonValue; 0] = [];
        let with_empty = template
            .render_with_thinking_and_tools(&messages, ChatRenderOptions::default(), Some(&empty))
            .expect("render");
        assert!(!with_empty.contains("TOOLS="), "{with_empty}");
    }

    #[test]
    fn message_to_value_carries_tool_calls_in_the_openai_shape() {
        let template = ChatTemplate::from_source(TOOLS_TEMPLATE).expect("compile");
        let messages = [ChatMessage {
            role: Role::Assistant,
            content: MessageContent::Text(String::new()),
            tool_calls: vec![ToolCall {
                id: Some("call_0".to_owned()),
                name: "read_file".to_owned(),
                arguments: r#"{"path": "a.txt"}"#.to_owned(),
            }],
            reasoning_content: None,
        }];
        let prompt = template.render(&messages).expect("render");
        assert!(prompt.contains("CALL=read_file"), "{prompt}");
        assert!(prompt.contains("a.txt"), "{prompt}");
    }

    #[test]
    fn template_engine_registers_the_missing_jinja_builtins() {
        // `startswith` / `endswith` are string methods minijinja does not
        // ship; the registration makes the container template's usage
        // resolve.
        let template = ChatTemplate::from_source(
            "{% if 'abc'.startswith('ab') and 'abc'.endswith('bc') %}ok{% else %}no{% endif %}",
        )
        .expect("compile");
        assert_eq!(template.render(&[]).expect("render"), "ok");
    }

    #[test]
    fn template_engine_provides_the_tojson_filter() {
        // The container template serializes tool definitions / tool-call
        // arguments with `|tojson` — registered by
        // `register_template_builtins` as the reference's filter (GitHub
        // #172), not left to minijinja's own.
        let template = ChatTemplate::from_source("{{ {'a': 1} | tojson }}").expect("compile");
        let out = template.render(&[]).expect("render");
        assert!(out.contains("1"), "tojson output must carry the value: {out}");
    }

    /// Render `{{ x | <filter> }}`-style source with `x` bound to `value`.
    fn render_with_x(source: &str, value: JsonValue) -> String {
        let template = ChatTemplate::from_source(source).expect("compile");
        let context = Value::from_iter([("x", Value::from_serialize(value))]);
        template.env.get_template(template.name).unwrap().render(context).unwrap()
    }

    #[test]
    fn tojson_renders_tools_as_the_reference_does() {
        // GitHub #172: the reference renders each tool with `", "` / `": "`
        // separators, sorted keys (its request JSON is `nlohmann::json`),
        // and `<`, `>`, `&`, `'` and non-ASCII left literal.
        let template =
            ChatTemplate::from_source("{%- for tool in tools %}\n{{- tool | tojson }}{% endfor %}")
                .expect("compile");
        let tools = [json!({
            "type": "function",
            "function": {
                "name": "run",
                "description": "Run <cmd> & print 'it' — città",
                "parameters": {"type": "object", "required": ["cmd"], "properties": {"cmd": {"type": "string"}}}
            }
        })];
        let prompt = template
            .render_with_thinking_and_tools(&[], ChatRenderOptions::default(), Some(&tools))
            .expect("render");
        assert_eq!(
            prompt,
            "{\"function\": {\"description\": \"Run <cmd> & print 'it' — città\", \"name\": \"run\", \
             \"parameters\": {\"properties\": {\"cmd\": {\"type\": \"string\"}}, \"required\": [\"cmd\"], \
             \"type\": \"object\"}}, \"type\": \"function\"}"
        );
    }

    /// Walks `arguments|items` the way the real template does, rendering
    /// non-string values with `tojson` — the smallest source that shows a
    /// tool call's parameter order.
    const ARGUMENT_ITEMS_TEMPLATE: &str =
        "{%- for m in messages %}{% for c in m.tool_calls %}{% for k, v in c.function.arguments|items %}\
         <{{ k }}>{{ v if v is string else v | tojson }}{% endfor %}{% endfor %}{% endfor %}";

    /// One assistant history message carrying a single tool call whose
    /// `arguments` is the wire string `arguments`.
    fn history_tool_call(arguments: &str) -> [ChatMessage; 1] {
        [ChatMessage {
            role: Role::Assistant,
            content: MessageContent::Text(String::new()),
            tool_calls: vec![ToolCall {
                id: None,
                name: "edit".to_owned(),
                arguments: arguments.to_owned(),
            }],
            reasoning_content: None,
        }]
    }

    #[test]
    fn tojson_renders_history_tool_call_arguments_as_the_reference_does() {
        // The real template walks `arguments|items` and renders non-string
        // values with `tojson`.
        let template = ChatTemplate::from_source(ARGUMENT_ITEMS_TEMPLATE).expect("compile");
        let prompt = template
            .render(&history_tool_call(r#"{"path": "b.rs", "edits": [{"old": "x", "new": "y"}], "all": true}"#))
            .expect("render");
        assert_eq!(prompt, r#"<path>b.rs<edits>[{"old": "x", "new": "y"}]<all>true"#);
    }

    #[test]
    fn history_tool_call_arguments_keep_the_models_key_order() {
        // GitHub #184: the reference parses a resent call's `arguments`
        // with `nlohmann::ordered_json` (`chat_template.cpp`
        // `render_tool_call`), so the model's emitted order survives a
        // re-render. Sorting them — what a `serde_json::Map` would do —
        // turns every tool-loop turn into a prompt-content mismatch.
        let template = ChatTemplate::from_source(ARGUMENT_ITEMS_TEMPLATE).expect("compile");
        let prompt = template
            .render(&history_tool_call(r#"{"z": 1, "a": 2, "m": 3}"#))
            .expect("render");
        assert_eq!(prompt, "<z>1<a>2<m>3");
    }

    #[test]
    fn history_tool_call_arguments_that_are_not_a_json_object_degrade_to_an_empty_one() {
        // The provider's posture since GitHub #132: a call whose wire
        // string does not parse as a JSON object renders no parameters
        // rather than failing the whole request.
        let template = ChatTemplate::from_source(ARGUMENT_ITEMS_TEMPLATE).expect("compile");
        for arguments in ["", "not json", "[1, 2]", "\"a\"", "null"] {
            let prompt = template.render(&history_tool_call(arguments)).expect("render");
            assert_eq!(prompt, "", "{arguments} must render no parameters");
        }
    }

    #[test]
    fn tojson_writes_numbers_and_control_characters_as_python_json_dumps() {
        // json.dumps([1e-05, 1e-07, 1e16, 1.5e+300, 0.0001, 100.0, 1e15, -2.5, 7, "a<TAB>b<ESC><DEL><U+2028>"],
        //            ensure_ascii=False)
        let out = render_with_x(
            "{{ x | tojson }}",
            json!([1e-05, 1e-07, 1e16, 1.5e300, 0.0001, 100.0, 1e15, -2.5, 7, "a\tb\u{1b}\u{7f}\u{2028}"]),
        );
        assert_eq!(
            out,
            "[1e-05, 1e-07, 1e+16, 1.5e+300, 0.0001, 100.0, 1000000000000000.0, -2.5, 7, \"a\\tb\\u001b\u{7f}\u{2028}\"]"
        );
    }

    #[test]
    fn tojson_with_indent_matches_python_json_dumps() {
        // json.dumps({"a": [], "b": [1, {}]}, ensure_ascii=False, indent=2)
        let out = render_with_x("{{ x | tojson(indent=2) }}|{{ x | tojson(2) }}", json!({"b": [1, {}], "a": []}));
        let expected = "{\n  \"a\": [],\n  \"b\": [\n    1,\n    {}\n  ]\n}";
        assert_eq!(out, format!("{expected}|{expected}"));
    }

    #[test]
    fn raise_exception_aborts_the_render() {
        let template =
            ChatTemplate::from_source("{{- raise_exception('No messages provided.') -}}")
                .expect("compile");
        let err = template.render(&[]).expect_err("the template must abort");
        assert!(err.to_string().contains("No messages provided."), "{err}");
    }

    #[test]
    fn a_template_syntax_error_is_a_load_failure() {
        assert!(ChatTemplate::from_source("{{ oops").is_err());
    }

    #[test]
    fn empty_conversation_renders_only_the_generation_prompt() {
        // The fixture template's contract (mirrored by the real Qwen
        // template, which *raises* on an empty message list): the
        // context always carries `messages` — even when empty — so an
        // empty conversation renders as just the generation prompt.
        let template = ChatTemplate::from_source(FIXTURE_TEMPLATE).expect("compile");
        let prompt = template.render(&[]).expect("render");
        assert_eq!(prompt, "END");
    }

    // -- thinking controls (GitHub #68) --------------------------------------

    #[test]
    fn reasoning_effort_round_trips_the_protocol_vocabulary() {
        for effort in ReasoningEffort::ALL {
            assert_eq!(ReasoningEffort::parse(effort.as_str()), Some(effort));
        }
        assert_eq!(ReasoningEffort::parse("bogus"), None);
    }

    /// A template that mimics the Qwen 3.8 shape closely enough to exercise
    /// capability probing: it raises when asked to disable thinking, and it
    /// raises on a `reasoning_effort` outside a small supported set — so a
    /// probe must decide support by whether the render raises, not by
    /// scanning the output text (a probe naively checking "did the output
    /// change" would misjudge `medium`, which is deliberately silent here
    /// too).
    const THINKING_TEMPLATE: &str = r#"
{%- if not enable_thinking -%}
  {{- raise_exception("this template cannot disable thinking") -}}
{%- endif -%}
{%- if reasoning_effort is defined -%}
  {%- if reasoning_effort not in ["low", "medium", "xhigh"] -%}
    {{- raise_exception("Unexpected reasoning effort " ~ reasoning_effort) -}}
  {%- elif reasoning_effort == "low" -%}
    {{- "brief. " -}}
  {%- elif reasoning_effort == "xhigh" -%}
    {{- "careful. " -}}
  {%- endif -%}
{%- endif -%}
enable_thinking={{ enable_thinking }};done"#;

    #[test]
    fn render_with_thinking_binds_enable_thinking_unconditionally() {
        let template = ChatTemplate::from_source(THINKING_TEMPLATE).expect("compile");
        let out = template
            .render_with_thinking(&[], true, None)
            .expect("render");
        assert!(out.contains("enable_thinking=True"), "{out}");
    }

    #[test]
    fn render_with_thinking_binds_reasoning_effort_only_when_resolved() {
        let template = ChatTemplate::from_source(THINKING_TEMPLATE).expect("compile");
        // No effort resolved: the template's own default instruction (none
        // here) applies — no "brief."/"careful." prefix.
        let out = template
            .render_with_thinking(&[], true, None)
            .expect("render");
        assert!(!out.contains("brief.") && !out.contains("careful."), "{out}");
        let out = template
            .render_with_thinking(&[], true, Some(ReasoningEffort::Low))
            .expect("render");
        assert!(out.starts_with("brief."), "{out}");
    }

    #[test]
    fn render_with_thinking_disabled_raises_on_a_template_that_cannot() {
        let template = ChatTemplate::from_source(THINKING_TEMPLATE).expect("compile");
        assert!(template.render_with_thinking(&[], false, None).is_err());
    }

    // -- preserve_thinking reaches the template (GitHub #185) ----------------

    /// Reports which of the three states `preserve_thinking` reached the
    /// template in. The real Qwen 3.8 template's assistant branch keys on
    /// exactly that three-way distinction (`is undefined` / `is true` /
    /// else), so a variable left unbound silently takes the "keep the think
    /// block" path (GitHub #182).
    const PRESERVE_PROBE_TEMPLATE: &str =
        "{%- if preserve_thinking is undefined -%}UNDEF{%- elif preserve_thinking is true -%}TRUE\
{%- else -%}FALSE{%- endif -%}";

    #[test]
    fn render_with_thinking_and_tools_binds_preserve_thinking() {
        // GitHub #185: the request's resolved `preserve_thinking` reaches the
        // template as a bound variable in both states, never as "undefined" —
        // the state in which the template keeps history thinking whatever the
        // request asked for.
        let template = ChatTemplate::from_source(PRESERVE_PROBE_TEMPLATE).expect("compile");
        assert_eq!(
            template
                .render_with_thinking_and_tools(&[], ChatRenderOptions::default(), None)
                .expect("render"),
            "FALSE"
        );
        assert_eq!(
            template
                .render_with_thinking_and_tools(&[], ChatRenderOptions { preserve_thinking: true, ..Default::default() }, None)
                .expect("render"),
            "TRUE"
        );
    }

    #[test]
    fn render_and_render_with_thinking_leave_preserve_thinking_to_the_template() {
        // The two option-free entry points bind nothing they were not told:
        // `render` is the "I do not care" delegation, and the capability
        // probe renders a single user message, where the variable cannot
        // matter. Both leave the template's own default in force.
        //
        // This pins a limitation, not a guarantee. Undefined is the state
        // that keeps a think block on every history assistant turn (#182), so
        // if a multi-turn caller ever reaches one of these, the fix is to
        // bind the variable there and change this test — not to route the
        // caller around it. `render_with_thinking`'s doc comment says the
        // same, where a caller will actually read it.
        let template = ChatTemplate::from_source(PRESERVE_PROBE_TEMPLATE).expect("compile");
        assert_eq!(template.render(&[]).expect("render"), "UNDEF");
        assert_eq!(
            template.render_with_thinking(&[], true, None).expect("render"),
            "UNDEF"
        );
    }

    /// The real Qwen 3.8 template's history rendering, copied verbatim from
    /// `frontend/chat_template.jinja` — the last-real-user-query scan (its
    /// lines 88-101) and the assistant branch's think-block decision (its
    /// lines 110-120) — with only what these conversations never reach
    /// trimmed. A test against it exercises the exact branch production
    /// takes, not an analogue of it (the same posture as
    /// `REAL_TOOL_DIALECT_TEMPLATE` in `crates/server`).
    const REAL_HISTORY_DIALECT_TEMPLATE: &str = r##"
{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}
{%- for message in messages[::-1] %}
    {%- set index = (messages|length - 1) - loop.index0 %}
    {%- if ns.multi_step_tool and message.role == "user" %}
        {%- set content = message.content|trim %}
        {%- if not(content.startswith('<tool_response>') and content.endswith('</tool_response>')) %}
            {%- set ns.multi_step_tool = false %}
            {%- set ns.last_query_index = index %}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- for message in messages %}
    {%- set content = message.content|trim %}
    {%- if message.role == "user" %}
        {{- '<|im_start|>' + message.role + '\n' + content + '<|im_end|>' + '\n' }}
    {%- elif message.role == "assistant" %}
        {%- set reasoning_content = '' %}
        {%- if message.reasoning_content is string %}
            {%- set reasoning_content = message.reasoning_content %}
        {%- endif %}
        {%- set reasoning_content = reasoning_content|trim %}
        {%- if preserve_thinking is undefined or preserve_thinking is true or loop.index0 > ns.last_query_index %}
            {{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content + '\n</think>\n\n' + content }}
        {%- else %}
            {{- '<|im_start|>' + message.role + '\n' + content }}
        {%- endif %}
        {{- '<|im_end|>\n' }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n<think>\n' }}
{%- endif %}"##;

    /// GitHub #182's repro conversation: `user, assistant(content +
    /// reasoning), user`. The assistant turn sits *before* the last real user
    /// query, so the reference omits its think block entirely.
    fn history_conversation() -> [ChatMessage; 3] {
        let mut assistant = ChatMessage::text(Role::Assistant, "A gradient with a disc.");
        assistant.reasoning_content = Some("Looks like a gradient.".to_owned());
        [
            ChatMessage::text(Role::User, "What is in this picture?"),
            assistant,
            ChatMessage::text(Role::User, "And the colours?"),
        ]
    }

    #[test]
    fn preserve_thinking_false_strips_history_thinking_before_the_last_query() {
        // AC1 (GitHub #185): with `preserve_thinking` false the real
        // template's strip branch runs, so a history assistant turn before
        // the last real user query carries no think block at all — not the
        // emptied one ignis rendered while the variable stayed unbound
        // (#182).
        let template = ChatTemplate::from_source(REAL_HISTORY_DIALECT_TEMPLATE).expect("compile");
        let prompt = template
            .render_with_thinking_and_tools(&history_conversation(), ChatRenderOptions::default(), None)
            .expect("render");
        assert_eq!(
            prompt,
            "<|im_start|>user\nWhat is in this picture?<|im_end|>\n\
             <|im_start|>assistant\nA gradient with a disc.<|im_end|>\n\
             <|im_start|>user\nAnd the colours?<|im_end|>\n\
             <|im_start|>assistant\n<think>\n"
        );
    }

    #[test]
    fn preserve_thinking_true_keeps_history_thinking() {
        // AC2 (GitHub #185): with `preserve_thinking` true the same turn
        // keeps its reasoning, exactly as the reference keeps it.
        let template = ChatTemplate::from_source(REAL_HISTORY_DIALECT_TEMPLATE).expect("compile");
        let prompt = template
            .render_with_thinking_and_tools(&history_conversation(), ChatRenderOptions { preserve_thinking: true, ..Default::default() }, None)
            .expect("render");
        assert_eq!(
            prompt,
            "<|im_start|>user\nWhat is in this picture?<|im_end|>\n\
             <|im_start|>assistant\n<think>\nLooks like a gradient.\n</think>\n\n\
             A gradient with a disc.<|im_end|>\n\
             <|im_start|>user\nAnd the colours?<|im_end|>\n\
             <|im_start|>assistant\n<think>\n"
        );
    }

    #[test]
    fn preserve_thinking_false_keeps_thinking_after_the_last_query() {
        // The other half of the reference's rule (`chat_template.cpp`:
        // `keep_thinking = preserve_thinking || i > last_query_index`): an
        // assistant turn *after* the last real user query — a tool loop's
        // in-flight turns — keeps its reasoning even with `preserve_thinking`
        // false.
        let template = ChatTemplate::from_source(REAL_HISTORY_DIALECT_TEMPLATE).expect("compile");
        let mut assistant = ChatMessage::text(Role::Assistant, "Reading the file.");
        assistant.reasoning_content = Some("I should read it.".to_owned());
        let messages = [
            ChatMessage::text(Role::User, "Summarize a.txt"),
            assistant,
            ChatMessage::text(Role::User, "<tool_response>\nok\n</tool_response>"),
        ];
        let prompt = template
            .render_with_thinking_and_tools(&messages, ChatRenderOptions::default(), None)
            .expect("render");
        assert!(
            prompt.contains("<think>\nI should read it.\n</think>\n\nReading the file."),
            "{prompt}"
        );
    }

    #[test]
    fn probe_thinking_capabilities_decides_support_by_whether_the_render_raises() {
        let template = ChatTemplate::from_source(THINKING_TEMPLATE).expect("compile");
        let caps = template.probe_thinking_capabilities();
        assert!(!caps.can_disable, "the template raises on disable");
        assert!(caps.supports(ReasoningEffort::Low));
        assert!(caps.supports(ReasoningEffort::Medium), "silent but supported");
        assert!(caps.supports(ReasoningEffort::Xhigh));
        assert!(!caps.supports(ReasoningEffort::Minimal));
        assert!(!caps.supports(ReasoningEffort::High));
        assert!(!caps.supports(ReasoningEffort::Max));
        assert!(!caps.supports(ReasoningEffort::None), "can_disable governs None");
    }

    #[test]
    fn permissive_capabilities_accept_every_effort_and_disable() {
        let caps = ThinkingCapabilities::permissive();
        assert!(caps.can_disable);
        for effort in ReasoningEffort::ALL {
            assert!(caps.supports(effort), "{effort:?}");
        }
    }

    #[test]
    fn decode_step_assembles_a_multi_token_word_and_finish_is_idle_when_confirmed() {
        with_frontend_set(None, |_, set| {
            // The fixture's word-level vocab: "the"=0, "quick"=1.
            let mut state = DecodeStreamState::default();
            let mut out = String::new();
            for id in [0u32, 1] {
                if let Some(chunk) = set.tokenizer().decode_step(&mut state, id).expect("step") {
                    out.push_str(&chunk);
                }
            }
            assert_eq!(out, "the quick");
            // Every token was already confirmed into a chunk — nothing left
            // to flush.
            assert_eq!(set.tokenizer().decode_step_finish(&state).expect("finish"), "");
        });
    }
}
