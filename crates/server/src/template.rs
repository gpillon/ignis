//! The chat-template / tokenizer seam (server-01).
//!
//! The OpenAI surface talks in *text*, the engine talks in *tokens*. This
//! module is the only place where the two worlds meet: the server applies
//! the chat template to the request's messages (producing the templated
//! prompt tokens the scheduler consumes) and renders the generated tokens
//! back into the `content` / `text` fields of the responses.
//!
//! v1 ships a **minimal built-in provider** ([`SimpleTemplateProvider`]):
//! a deterministic, tokenizer-free stand-in so the endpoints stay fully
//! functional and testable without the artifact's frontend object set.
//! The artifact's real tokenizer + chat template (artifact-02, GitHub
//! #7) plug into the same seam through the [`crate::artifact_template`]
//! module (`Server::with_artifact_template`). When no artifact is
//! available the built-in placeholder is used instead, and its rendered
//! text is the token id-space (a decimal id per token), not human
//! language; clients of a dev build should not treat `content` as
//! natural text.

use ignis_artifact::vision::{layout, MediaItem, PreparedMedia, ProcessorError, IMAGE_PAD_ID};
use ignis_artifact::Role;
use ignis_core::vision::Multimodal;
use ignis_core::TokenId;
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;

use crate::decoder::TokenDecoder;
use crate::thinking::{ThinkingCapabilities, ThinkingOptions};

/// One conversation message in OpenAI wire shape (`role` + `content`).
///
/// `content` is a plain string or an array of OpenAI content parts
/// (GitHub #175). The parts are parsed permissively so a malformed or
/// unknown part reaches [`check_content_parts`] and is refused with a 400
/// naming it, rather than failing deserialization. A `content` of `null`
/// (or absent) is parsed the same way (GitHub #312): [`MessageContent::Null`]
/// is the OpenAI replay shape of an assistant turn that only called tools,
/// and [`check_content_parts`] refuses it on any other role.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct ChatMessage {
    /// The message role (`system`, `user`, `assistant`, `tool`, …).
    pub role: String,
    /// The message content.
    #[serde(default)]
    pub content: MessageContent,
    /// A prior assistant turn's thinking trace (GitHub #68). Handed to the
    /// chat template whole (GitHub #185), which keeps it on turns after the
    /// last real user query — or on all of them when the request sets
    /// `preserve_thinking: true` — and strips the rest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// A prior assistant turn's tool calls (GitHub #132) — the OpenAI wire
    /// shape, `function.arguments` a JSON-encoded string, matching what
    /// this server's own response side emits (#121). Absent on every role
    /// but a prior assistant turn that called a tool.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallIn>>,
    /// A `role: "tool"` message's correlation id (OpenAI wire field). The
    /// chat templates correlate a tool result to its call sequentially, not
    /// by id; Qwen4-35B-A3B's encoder puts the results of one turn in the
    /// order of its calls by it (GitHub #803).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    /// A message with plain content and no prior reasoning or tool calls.
    pub fn text(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: MessageContent::Text(content.into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
        }
    }
}

/// A message's `content`: the plain string, or OpenAI content parts.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(untagged)]
pub enum MessageContent {
    /// `null` or absent (GitHub #312): renders as the empty string, valid
    /// on an assistant message only.
    #[default]
    Null,
    /// The plain-string form.
    Text(String),
    /// The content-parts form, in wire order.
    Parts(Vec<ContentPart>),
}

impl MessageContent {
    /// The text the chat template renders for this content once
    /// [`check_content_parts`] has passed it: the string itself, or the
    /// parts' [`template_text_parts`] joined.
    pub fn text(&self) -> String {
        match self {
            Self::Null => String::new(),
            Self::Text(text) => text.clone(),
            Self::Parts(parts) => template_text_parts(parts).concat(),
        }
    }
}

/// The text runs a parts array hands the chat template, the reference's
/// way (ninfer `serve/translate.cpp` `to_prompt_input`): each text part in
/// order, with a `"\n"` inserted before a non-empty text part that directly
/// follows another text part. So `[{"text":"a"},{"text":"b"}]` renders as
/// the string `"a\nb"`, not `"ab"`. A non-text part breaks the run (no
/// newline across it) and contributes nothing here: only text parts
/// survive [`check_content_parts`] until media is served.
pub fn template_text_parts(parts: &[ContentPart]) -> Vec<&str> {
    let mut out = Vec::with_capacity(parts.len());
    let mut after_text = false;
    for part in parts {
        match (part.kind.as_deref(), part.text.as_deref()) {
            (Some("text"), Some(text)) => {
                if after_text && !text.is_empty() {
                    out.push("\n");
                }
                out.push(text);
                after_text = true;
            }
            _ => after_text = false,
        }
    }
    out
}

/// One OpenAI content part, parsed permissively: every field is optional
/// and unknown fields are ignored (the `image_url` object's `detail` among
/// them), so what a part *is* gets decided by [`check_content_parts`] with
/// an error that names it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "JsonValue", into = "JsonValue")]
pub struct ContentPart {
    /// The part's `type`, when it is a string.
    pub kind: Option<String>,
    /// A `text` part's text, when it is a string.
    pub text: Option<String>,
    /// An `image_url` / `video_url` part's `url`, when it is a string
    /// inside the object OpenAI's wire shape nests it in.
    pub url: Option<String>,
    /// The part's `cache_control`, as sent, when it is present and not
    /// `null` (GitHub #270): a **reuse marker** on a `/v1/decide` `state`
    /// part, which `crate::decide` checks is exactly `{"type": "ephemeral"}`.
    /// Kept raw so a malformed one can be refused rather than read as absent.
    /// Read, never written back: no chat template sees it, and the chat and
    /// Responses routes neither honour nor refuse it.
    pub cache_control: Option<JsonValue>,
}

impl From<ContentPart> for JsonValue {
    fn from(part: ContentPart) -> Self {
        let mut object = serde_json::Map::new();
        if let Some(text) = part.text {
            object.insert("text".to_owned(), JsonValue::String(text));
        }
        if let Some(kind) = part.kind {
            if let Some(url) = part.url {
                object.insert(kind.clone(), serde_json::json!({ "url": url }));
            }
            object.insert("type".to_owned(), JsonValue::String(kind));
        }
        JsonValue::Object(object)
    }
}

/// The wire shape of a content part, which is not this type's fields:
/// `#[serde(from = "JsonValue", into = "JsonValue")]` above flattens
/// `{"type":"image_url","image_url":{"url":...}}` into `kind` + `url` on
/// the way in and rebuilds it on the way out. A derived schema would
/// publish the parsed shape and mislead every reader of the document, so
/// the wire one is stated here.
impl utoipa::PartialSchema for ContentPart {
    fn schema() -> utoipa::openapi::RefOr<utoipa::openapi::schema::Schema> {
        use utoipa::openapi::schema::{ObjectBuilder, SchemaType, Type};
        let url_object = ObjectBuilder::new()
            .schema_type(SchemaType::Type(Type::Object))
            .property(
                "url",
                ObjectBuilder::new()
                    .schema_type(SchemaType::Type(Type::String))
                    .description(Some(
                        "A `data:` URI carrying base64 bytes, or an `http(s)` URL the server fetches.",
                    )),
            )
            .required("url");
        ObjectBuilder::new()
            .schema_type(SchemaType::Type(Type::Object))
            .description(Some(
                "One OpenAI content part. A `text` part carries `text`; an `image_url` part carries an `image_url` object with a `url` (accepted only by a server started with `--vision-enabled`, else a 400 naming the part).",
            ))
            .property(
                "type",
                ObjectBuilder::new()
                    .schema_type(SchemaType::Type(Type::String))
                    .description(Some("`text` or `image_url`.")),
            )
            .property(
                "text",
                ObjectBuilder::new().schema_type(SchemaType::Type(Type::String)),
            )
            .property("image_url", url_object)
            .into()
    }
}

impl utoipa::ToSchema for ContentPart {
    fn name() -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Borrowed("ContentPart")
    }
}

impl From<JsonValue> for ContentPart {
    fn from(value: JsonValue) -> Self {
        let string = |v: Option<&JsonValue>| v.and_then(JsonValue::as_str).map(str::to_owned);
        let kind = string(value.get("type"));
        let url = kind
            .as_deref()
            .and_then(|kind| value.get(kind))
            .and_then(|media| string(media.get("url")));
        Self {
            text: string(value.get("text")),
            kind,
            url,
            cache_control: value.get("cache_control").filter(|marker| !marker.is_null()).cloned(),
        }
    }
}

/// Why a request's content parts were refused (GitHub #175): the OpenAI
/// error `code` — the reference's name — and a message naming the offending
/// message and part index. Always an HTTP 400, raised before admission.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContentRejection {
    /// The error `code` (`vision_disabled`, `video_unsupported`,
    /// `invalid_media`, `modality_not_supported` or `invalid_request_error`).
    pub code: &'static str,
    /// The human-readable message.
    pub message: String,
}

/// Why the chat template could not turn a conversation into a prompt.
///
/// This is distinct from [`ContentRejection`]: malformed media remains an
/// `invalid_media` response, while a text template or tokenizer failure is a
/// `render_failed` request rejection before the engine sees any tokens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TemplateRejection {
    /// The OpenAI-compatible error code (`render_failed` or `invalid_role`).
    pub code: &'static str,
    /// The human-readable cause supplied to the client.
    pub message: String,
}

/// Refuse a role no chat message can have. `developer` is accepted: the
/// developer message policy (`crate::instruction`, GitHub #209) places it
/// before the conversation is templated.
pub fn check_roles(messages: &[ChatMessage]) -> Result<(), TemplateRejection> {
    for (index, message) in messages.iter().enumerate() {
        if message.role != "developer" && Role::parse(&message.role).is_none() {
            return Err(TemplateRejection {
                code: "invalid_role",
                message: format!("message at index {index} has unknown role '{}'", message.role),
            });
        }
    }
    Ok(())
}

/// Validate every message's content parts. Text parts pass; media parts are
/// recognised but not served yet, so each is refused with the reference's
/// error code:
///
/// - media in a `system` message → `invalid_media` (the reference's
///   processor refuses it as invalid input; the template cannot render
///   media there). Checked first: it is wrong on any server, with or
///   without vision.
/// - `video_url` → `video_unsupported` (images only, spec §Scope).
/// - `image_url` → `vision_disabled`, unless `vision` (a `--vision-enabled` load,
///   GitHub #179), where it passes to media acquisition.
/// - an unknown part type → `modality_not_supported` (the reference's code
///   and wording).
/// - an empty array, a part without a string `type`, a `text` part without
///   string text, or a media part without a string `url` →
///   `invalid_request_error` (the reference's schema checks; its body leaves
///   `code` empty, this server's error body always carries one).
///
/// Media parts are recognised on `user`, `assistant` and `tool` messages
/// alike — unlike the reference's OpenAI schema, which refuses non-text
/// parts on a tool message: a browser tool's screenshot result must reach
/// the model the way its text does (spec user story 6).
///
/// Checked in the reference's order, each pass over the whole conversation:
/// shape errors (its schema), then media (its vision check), then unknown
/// types (its prompt translation) — so a malformed request is told it is
/// malformed rather than that vision is off.
pub fn check_content_parts(messages: &[ChatMessage], vision: bool) -> Result<(), ContentRejection> {
    let refuse = |code, message: String| Err(ContentRejection { code, message });
    let parts = messages.iter().enumerate().filter_map(|(i, message)| match &message.content {
        MessageContent::Parts(parts) => Some((i, message, parts)),
        MessageContent::Text(_) | MessageContent::Null => None,
    });
    if let Some((i, message)) =
        messages.iter().enumerate().find(|(_, m)| m.content == MessageContent::Null && m.role != "assistant")
    {
        return refuse(
            "invalid_request_error",
            format!("message {i} content must be a string or an array of content parts, not null (role '{}')", message.role),
        );
    }
    for (i, _, parts) in parts.clone() {
        if parts.is_empty() {
            return refuse("invalid_request_error", format!("message {i} content must not be empty"));
        }
        for (j, part) in parts.iter().enumerate() {
            let at = format!("message {i} content part {j}");
            match part.kind.as_deref() {
                None => {
                    return refuse("invalid_request_error", format!("{at} must have a string 'type'"))
                }
                Some("text") if part.text.is_none() => {
                    return refuse(
                        "invalid_request_error",
                        format!("{at}: text content part must contain a string 'text'"),
                    )
                }
                Some("text") => {}
                Some(media @ ("image_url" | "video_url")) if part.url.is_none() => {
                    return refuse(
                        "invalid_request_error",
                        format!("{at}: {media} must be an object containing a string url"),
                    )
                }
                Some(_) => {}
            }
        }
    }
    for (i, message, parts) in parts.clone() {
        for (j, part) in parts.iter().enumerate() {
            let at = format!("message {i} content part {j}");
            let video = match part.kind.as_deref() {
                Some("image_url") => false,
                Some("video_url") => true,
                _ => continue,
            };
            if matches!(message.role.as_str(), "system" | "developer") {
                return refuse(
                    "invalid_media",
                    format!("{at}: {} messages cannot contain images or videos", message.role),
                );
            }
            if video {
                return refuse("video_unsupported", format!("{at}: video input is not supported"));
            }
            if !vision {
                return refuse("vision_disabled", format!("{at}: vision is disabled for this server"));
            }
        }
    }
    for (i, _, parts) in parts {
        for (j, part) in parts.iter().enumerate() {
            let kind = part.kind.as_deref().unwrap_or_default();
            if !matches!(kind, "text" | "image_url" | "video_url") {
                return refuse(
                    "modality_not_supported",
                    format!("message {i} content part {j}: content type '{kind}' is not supported"),
                );
            }
        }
    }
    Ok(())
}

/// One tool call an assistant history message carries (OpenAI wire shape).
/// No `type` field: OpenAI's wire shape always carries `"type": "function"`
/// here (the only tool type this protocol defines), so it is accepted and
/// ignored the same way `tool_call_id` is on a `role: "tool"` message —
/// there is nothing to branch on.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct ToolCallIn {
    /// The call's id (OpenAI `id`), when the client sends one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// The function that was called.
    pub function: FunctionIn,
}

/// A tool call's function half: name + arguments (a JSON-encoded string on
/// the wire, matching #121's own response shape).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct FunctionIn {
    /// The function name.
    pub name: String,
    /// The arguments, as the JSON-encoded object string OpenAI's wire
    /// shape carries (parsed back into an object where the template needs
    /// one — see `artifact_template.rs`'s `apply_chat_template`).
    pub arguments: String,
}

/// A templated prompt: the tokens the scheduler is submitted, plus the
/// structural boundaries of the rendered text that cross-request state reuse
/// is cut at (GitHub #186, ADR 0029).
///
/// Only the renderer knows these. By the time the prompt is a token vector
/// the structure is gone — which is why they travel with the tokens rather
/// than being recovered later. #188 adds the end of the system-and-tools
/// block here for the same reason.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RenderedPrompt {
    /// The templated prompt tokens.
    pub tokens: Vec<TokenId>,
    /// How many leading tokens end at the **generation opener**, the
    /// rendered prompt's last `<|im_start|>assistant\n`. With a schema
    /// description (GitHub #589), where the description begins instead: the
    /// end of the conversation, which is the last point the next turn shares
    /// ([`TemplateProvider::apply_chat_template_described`]).
    ///
    /// `None` when the render has no opener, or when the opener's byte
    /// offset does not tokenize to an exact token prefix of the whole prompt
    /// — in which case no checkpoint is taken at all, rather than one taken
    /// at a point the tokenizer disagrees about.
    pub opener_tokens: Option<u32>,
    /// How many leading tokens end where the **last real user query** begins,
    /// the rendered prompt's last `<|im_start|>user` marker that is not a
    /// tool result (GitHub #187, ADR 0029).
    ///
    /// It says whether this request is a new turn of its conversation or one
    /// more iteration of a tool loop, which decides whether the checkpoint it
    /// takes supersedes the one it resumed from or opens a turn beside it.
    /// `None` when the render has no user query, or when the offset does not
    /// tokenize to an exact token prefix — a capture then counts as *not*
    /// turn-opening, which costs a superseded entry rather than the entry the
    /// next user message is the only thing that still matches.
    pub user_turn_tokens: Option<u32>,
    /// How many leading tokens end the rendered prompt's **first system
    /// block** — reasoning instructions, tools and the system message, which
    /// this template renders into one `<|im_start|>system … <|im_end|>\n`
    /// (GitHub #188, ADR 0029).
    ///
    /// The mirror of [`Self::opener_tokens`]: the opener is the last point a
    /// conversation's own later turns share, this is the first point two
    /// *unrelated* requests share, and it is what a burst of subagents
    /// publishes a **retained prefix** at.
    ///
    /// When the system prompt joins several instruction messages (GitHub #209,
    /// `crate::instruction`), it ends where the second of them begins instead,
    /// inside the block: a qwen-code hook line that changes between requests
    /// then costs only the pages from the one it starts in.
    ///
    /// `None`, and no prefix is retained, when the render does not open with a
    /// system block, or when the block's byte offset does not tokenize to an
    /// exact token prefix of the whole prompt — a boundary the tokenizer
    /// disagrees about would hand a later request KV pages for history it does
    /// not have.
    pub system_block_tokens: Option<u32>,
    /// How many leading tokens end each content part of the **last message**,
    /// in order, but its last part (GitHub #270) — what a `/v1/decide`
    /// state's **reuse boundaries** are cut from: a reuse marker's part end,
    /// and every run end an observed fork is keyed at. The last part ends
    /// where the message does, which is no place to cut — the generation
    /// opener follows it — and each end costs a tokenization of everything
    /// before it.
    ///
    /// Reported only when asked for
    /// ([`TemplateProvider::apply_chat_template_with_part_ends`]), and empty
    /// otherwise or when the last message is not content parts. An entry is
    /// `None` where the end cannot be said exactly — the head does not
    /// tokenize to an exact token prefix of the whole prompt — and then no
    /// boundary is cut there, for the reason none is at an unsure system
    /// block.
    pub part_ends: Vec<Option<u32>>,
    /// The text the tokens spell and each token's byte range in it (GitHub
    /// #275): what a `locate` maps its state's segments onto keys by.
    /// Reported only when asked for
    /// ([`TemplateProvider::apply_chat_template_with_text`]), and `None`
    /// otherwise.
    pub text: Option<PromptText>,
}

/// A rendered prompt's text and where each of its tokens sits in it (GitHub
/// #275): token `i` spells `text[offsets[i].0..offsets[i].1]`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PromptText {
    pub text: String,
    pub offsets: Vec<(usize, usize)>,
}

impl From<Vec<TokenId>> for RenderedPrompt {
    /// A prompt with no reported structure: what a provider that renders no
    /// chat markers (the built-in placeholder) and every test double that
    /// does not care about reuse produce.
    fn from(tokens: Vec<TokenId>) -> Self {
        Self {
            tokens,
            opener_tokens: None,
            user_turn_tokens: None,
            system_block_tokens: None,
            part_ends: Vec::new(),
            text: None,
        }
    }
}

/// The template / tokenizer seam (artifact-02 plugs the real implementation
/// in here): apply the chat template to a conversation to get the prompt
/// tokens the scheduler submits, and render generated tokens back to the
/// response text.
///
/// Implementations must be deterministic (a fixed conversation maps to the
/// same tokens on every call) and `Send + Sync` (the router shares one
/// instance across request handlers).
pub trait TemplateProvider: Send + Sync {
    /// Apply the chat template: the templated prompt for `messages` (the
    /// scheduler prompt — role markers, delimiters, etc.), with `options`
    /// (GitHub #68) and `tools` (GitHub #132) the only other things that
    /// cross this seam. `tools` is the client's own OpenAI `tools` array,
    /// opaque JSON — empty means the request never mentioned tools at all.
    ///
    /// The answer is a [`RenderedPrompt`] rather than a bare token vector
    /// because a prompt's *structure* is knowable only here (GitHub #186):
    /// where the rendered text hands over to the model is a fact about this
    /// render, and nothing downstream could recover it from token ids.
    fn apply_chat_template(
        &self,
        messages: &[ChatMessage],
        options: &ThinkingOptions,
        tools: &[JsonValue],
    ) -> Result<RenderedPrompt, TemplateRejection>;

    /// The request's resolved `tools` as the `apply_chat_template` methods
    /// take them, `sent` the same tools as the client wrote them, key order
    /// kept. The default is `tools`: a chat template renders their keys
    /// sorted. Qwen4-35B-A3B's prompt writes each tool as sent, so there it is
    /// a JSON string, the text of the definition (GitHub #803).
    fn tools_in_prompt<'a>(&self, tools: &'a [JsonValue], _sent: &[ignis_grammar::json::Json]) -> std::borrow::Cow<'a, [JsonValue]> {
        tools.into()
    }

    /// [`TemplateProvider::apply_chat_template`], also reporting where each
    /// content part of the last message ends ([`RenderedPrompt::part_ends`],
    /// GitHub #270). A separate method because only a decision asks, and the
    /// answer costs a render and a tokenization per part.
    ///
    /// The default reports none, which fails closed: a provider that cannot
    /// say where a part ends cuts no boundary there.
    fn apply_chat_template_with_part_ends(
        &self,
        messages: &[ChatMessage],
        options: &ThinkingOptions,
        tools: &[JsonValue],
    ) -> Result<RenderedPrompt, TemplateRejection> {
        self.apply_chat_template(messages, options, tools)
    }

    /// [`TemplateProvider::apply_chat_template`], also reporting the rendered
    /// text and each token's byte range in it ([`RenderedPrompt::text`],
    /// GitHub #275). A separate method because only a `locate` asks: it maps
    /// the byte ranges its state's segments were written at onto the keys
    /// its heads are read over, and nothing is re-found by searching tokens.
    ///
    /// The default reports none, which fails closed: a `locate` over a
    /// provider that cannot say where its tokens sit is refused.
    fn apply_chat_template_with_text(
        &self,
        messages: &[ChatMessage],
        options: &ThinkingOptions,
        tools: &[JsonValue],
    ) -> Result<RenderedPrompt, TemplateRejection> {
        self.apply_chat_template(messages, options, tools)
    }

    /// [`TemplateProvider::apply_chat_template`] with a **schema
    /// description** (GitHub #589, ADR 0089) between the conversation and
    /// the generation opener: the server's own instruction block, rendered as
    /// an instruction message after the last one ([`described`]), so the
    /// model reads the schema before its turn opens.
    ///
    /// The prompt's checkpoint boundary, [`RenderedPrompt::opener_tokens`],
    /// is then where the description begins: the end of the conversation,
    /// the last point the next turn shares, since the next turn renders this
    /// turn's answer where the description stood.
    ///
    /// The default renders [`described`] and reports no such boundary, which
    /// fails closed: a provider that cannot say where its conversation ends
    /// takes no checkpoint, rather than one its next turn never matches.
    fn apply_chat_template_described(
        &self,
        messages: &[ChatMessage],
        options: &ThinkingOptions,
        tools: &[JsonValue],
        description: &str,
    ) -> Result<RenderedPrompt, TemplateRejection> {
        let rendered = self.apply_chat_template(&described(messages, description), options, tools)?;
        Ok(RenderedPrompt { opener_tokens: None, ..rendered })
    }

    /// The **answer alphabet** this provider's tokenizer can name (GitHub
    /// #237, #239): the labels `/v1/decide` gives a decision's options.
    ///
    /// It belongs here because it is a property of the loaded tokenizer and
    /// nothing else — a label is admitted only if it encodes to exactly one
    /// token that decodes back to itself — and this seam is the only place
    /// that holds one. Computed once, at the `Server` that owns the
    /// provider, never per request: it is 624 encode round-trips on the
    /// 27B's tokenizer.
    ///
    /// The default is empty, which is the honest answer for a provider with
    /// no real tokenizer: `/v1/decide` then refuses every request rather
    /// than labelling options with something it cannot read back.
    fn answer_alphabet(&self) -> ignis_core::decision::AnswerAlphabet {
        ignis_core::decision::AnswerAlphabet::default()
    }

    /// Encode `text` as the loaded tokenizer does, with no chat template
    /// around it (GitHub #242): the token ids a **constrained decode** forces.
    ///
    /// A run's prompt ends in a literal the model is made to have
    /// written — spec 06's `{"x":` — and its schedule restricts each
    /// following step to an alphabet of single tokens. Both are token ids,
    /// not text, and only a tokenizer can produce them. It is the same seam
    /// [`TemplateProvider::answer_alphabet`] exists for, asked a different
    /// question.
    ///
    /// Per request rather than precomputed at the `Server`, unlike the
    /// alphabet: that one is 624 encode round-trips and this one is a dozen
    /// — ten digits and two literals beside a prompt of hundreds, or of
    /// sixteen thousand when the evidence is a screenshot.
    ///
    /// `None` for a provider with no real tokenizer, which is the honest
    /// answer: `/v1/decide` then refuses a constrained decode rather than forcing ids
    /// it invented.
    fn encode_literal(&self, text: &str) -> Option<Vec<TokenId>> {
        let _ = text;
        None
    }

    /// The grammars **structured output** holds an answer to (GitHub #587,
    /// ADR 0089), compiled against this provider's vocabulary as bytes: one
    /// cache per loaded tokenizer, whose vocabulary is read on first use and
    /// kept, and one compiled grammar per distinct shape.
    ///
    /// `None` for a provider whose vocabulary cannot be read as bytes (the
    /// placeholder has none), and structured output is then refused rather
    /// than held to a grammar over ids nobody can spell.
    fn grammars(&self) -> Option<std::sync::Arc<ignis_grammar::GrammarCache>> {
        None
    }

    /// Whether `id` names a token of the loaded tokenizer (GitHub #285): what
    /// `/v1/detokenize` checks its ids against, since a decode would skip one
    /// with no token rather than refuse it.
    ///
    /// The default is `true`: a provider with no real tokenizer (the
    /// placeholder hashes words into ids) has no vocabulary to be outside of.
    fn is_token(&self, id: TokenId) -> bool {
        let _ = id;
        true
    }

    /// Render generated tokens to the response text (`content` / `text`) —
    /// a whole-list decode, unaware of the reasoning/content split.
    fn render_tokens(&self, tokens: &[TokenId]) -> String;

    /// The thinking controls this provider's template supports (GitHub
    /// #68). The built-in placeholder has no jinja template to probe, so it
    /// imposes no capability limits of its own.
    fn thinking_capabilities(&self) -> ThinkingCapabilities;

    /// What closes the model's reasoning when its thinking budget runs out or
    /// it loops, in the format it writes ([`crate::thinking::close_text`]).
    fn thinking_close_text(&self) -> &'static str {
        crate::thinking::THINKING_CLOSE_TEXT
    }

    /// Whether the model takes a `system` message at any index (GitHub #802):
    /// the conversation then keeps each as sent
    /// ([`crate::instruction::InstructionPolicy::place`]).
    fn takes_system_messages_anywhere(&self) -> bool {
        false
    }

    /// A fresh incremental token→text decoder for one request (GitHub #68):
    /// the byte-completeness half of the streaming split — see
    /// [`crate::decoder::OutputDecoder`] for the marker-splitting half built
    /// on top of it.
    fn token_decoder(&self) -> Box<dyn TokenDecoder>;

    /// Whether [`crate::decoder::OutputDecoder`] should start a request in
    /// the reasoning channel (GitHub #68).
    ///
    /// A real thinking-aware template opens thinking-enabled generation
    /// directly in reasoning text — the prompt already primed the opening
    /// `<think>` tag, so there is no marker to wait for before the model's
    /// first generated token is genuinely reasoning. The default answers
    /// `thinking.enable_thinking`, which is correct for such a provider.
    ///
    /// A provider whose output can never actually separate into two
    /// channels (the built-in placeholder: no jinja template, no
    /// `</think>` it could ever emit) must override this to always return
    /// `false` — otherwise a thinking-enabled request would misclassify
    /// its entire output as reasoning purely because no marker can ever
    /// arrive to prove otherwise.
    fn decoder_starts_in_reasoning(&self, thinking: &ThinkingOptions) -> bool {
        thinking.enable_thinking
    }

    /// Apply the chat template to a conversation carrying images (GitHub
    /// #179): `media` are its image parts' prepared payloads in prompt
    /// order. Each image's placeholder expands to its merged-grid run, and
    /// the prompt comes back with its three-axis positions, `rope_delta` and
    /// media items. A provider that cannot render images refuses with
    /// `vision_disabled`.
    ///
    /// The rendered prompt carries the same structural boundaries a text
    /// render does (GitHub #193), counted over the **expanded** tokens: an
    /// image before a boundary moves it by its placeholder run.
    fn prepare_multimodal(
        &self,
        messages: &[ChatMessage],
        options: &ThinkingOptions,
        tools: &[JsonValue],
        media: Vec<PreparedMedia>,
    ) -> Result<(RenderedPrompt, Multimodal), ContentRejection> {
        let _ = (messages, options, tools, media);
        Err(ContentRejection {
            code: "vision_disabled",
            message: "this server's chat template cannot render images".to_owned(),
        })
    }

    /// [`TemplateProvider::prepare_multimodal`], also reporting where each
    /// content part of the last message ends, counted over the **expanded**
    /// tokens ([`RenderedPrompt::part_ends`], GitHub #270). The default
    /// reports none, as [`TemplateProvider::apply_chat_template_with_part_ends`]'s
    /// does.
    fn prepare_multimodal_with_part_ends(
        &self,
        messages: &[ChatMessage],
        options: &ThinkingOptions,
        tools: &[JsonValue],
        media: Vec<PreparedMedia>,
    ) -> Result<(RenderedPrompt, Multimodal), ContentRejection> {
        self.prepare_multimodal(messages, options, tools, media)
    }

    /// [`TemplateProvider::prepare_multimodal`] with a schema description,
    /// as [`TemplateProvider::apply_chat_template_described`] places it and
    /// with the same default.
    fn prepare_multimodal_described(
        &self,
        messages: &[ChatMessage],
        options: &ThinkingOptions,
        tools: &[JsonValue],
        media: Vec<PreparedMedia>,
        description: &str,
    ) -> Result<(RenderedPrompt, Multimodal), ContentRejection> {
        let (rendered, multimodal) = self.prepare_multimodal(&described(messages, description), options, tools, media)?;
        Ok((RenderedPrompt { opener_tokens: None, ..rendered }, multimodal))
    }
}

/// `messages` with `description` after them as an instruction message: what
/// a provider renders for a schema description (GitHub #589). The server adds
/// it after the instruction policies have placed the client's own messages
/// (`crate::instruction`), so no policy moves it.
pub fn described(messages: &[ChatMessage], description: &str) -> Vec<ChatMessage> {
    let mut described = messages.to_vec();
    described.push(ChatMessage::text("system", description));
    described
}

/// A prepared prompt's refusal as a content rejection: the processor's own
/// wire code (`invalid_media` or `media_budget_exceeded`).
pub fn processor_rejection(error: ProcessorError) -> ContentRejection {
    let code = match &error {
        ProcessorError::Tokenize(_) | ProcessorError::Render(_) => "render_failed",
        _ => error.code(),
    };
    ContentRejection { code, message: error.to_string() }
}

/// The minimal built-in provider (v1 placeholder, replaced by artifact-02):
///
/// - **apply** — one token per whitespace-separated word of each message;
///   the token id is the FNV-1a 32-bit hash of `"{role}:{word}"` —
///   deterministic across runs (no RNG, no clocks), so tests can pin the
///   exact prompt-token stream.
/// - **render** — the token id in decimal (the tokenizer that maps ids
///   back to text lands with artifact-02).
#[derive(Debug, Default)]
pub struct SimpleTemplateProvider;

impl TemplateProvider for SimpleTemplateProvider {
    fn apply_chat_template(
        &self,
        messages: &[ChatMessage],
        _options: &ThinkingOptions,
        _tools: &[JsonValue],
    ) -> Result<RenderedPrompt, TemplateRejection> {
        // The placeholder has no jinja template to bind thinking variables
        // or tools into — it ignores both (a test-only `TemplateProvider`
        // that wants to observe them records them itself; see
        // `openai_http_thinking.rs`'s / `openai_http_toolcalls.rs`'s
        // recording doubles).
        Ok(messages
            .iter()
            .flat_map(|m| {
                let text = m.content.text();
                text.split_whitespace()
                    .map(|word| simple_token(&m.role, word))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<TokenId>>()
            // It renders no chat markers at all, so it has no generation
            // opener to report and nothing it produces is ever reused
            // (GitHub #186).
            .into())
    }

    fn render_tokens(&self, tokens: &[TokenId]) -> String {
        tokens
            .iter()
            .map(|id| id.to_string())
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn thinking_capabilities(&self) -> ThinkingCapabilities {
        ThinkingCapabilities::permissive()
    }

    fn token_decoder(&self) -> Box<dyn TokenDecoder> {
        Box::new(SimpleTokenDecoder { first: true })
    }

    fn decoder_starts_in_reasoning(&self, _thinking: &ThinkingOptions) -> bool {
        // The placeholder has no jinja template and can never emit a
        // `</think>` marker — it never produces a reasoning span, so its
        // output is always content regardless of the resolved thinking
        // options (see the trait doc for why this must not default to
        // `thinking.enable_thinking` here).
        false
    }

    /// Its text is every message's text, one line each, and each token is
    /// the byte range of the word it hashed — which is what a `locate` over
    /// this provider maps its segments by.
    fn apply_chat_template_with_text(
        &self,
        messages: &[ChatMessage],
        options: &ThinkingOptions,
        tools: &[JsonValue],
    ) -> Result<RenderedPrompt, TemplateRejection> {
        let mut rendered = self.apply_chat_template(messages, options, tools)?;
        let mut text = String::new();
        let mut offsets = Vec::with_capacity(rendered.tokens.len());
        for (index, message) in messages.iter().enumerate() {
            if index > 0 {
                text.push('\n');
            }
            let start = text.len();
            let content = message.content.text();
            text.push_str(&content);
            let mut at = 0;
            for word in content.split_whitespace() {
                let found = at + content[at..].find(word).expect("a word of the text is in the text");
                offsets.push((start + found, start + found + word.len()));
                at = found + word.len();
            }
        }
        rendered.text = Some(PromptText { text, offsets });
        Ok(rendered)
    }

    /// The words of each content part of the last message, counted as it
    /// renders them: the whole conversation's words up to that part's end. No
    /// head can disagree with the prompt about a word, but the check is the
    /// real provider's anyway, so a double built on this one fails closed the
    /// same way.
    fn apply_chat_template_with_part_ends(
        &self,
        messages: &[ChatMessage],
        options: &ThinkingOptions,
        tools: &[JsonValue],
    ) -> Result<RenderedPrompt, TemplateRejection> {
        let mut rendered = self.apply_chat_template(messages, options, tools)?;
        if let Some((last, before)) = messages.split_last()
            && let MessageContent::Parts(parts) = &last.content
        {
            let head: usize = before.iter().map(|m| m.content.text().split_whitespace().count()).sum();
            rendered.part_ends = (1..parts.len())
                .map(|n| {
                    let words: Vec<TokenId> = template_text_parts(&parts[..n])
                        .concat()
                        .split_whitespace()
                        .map(|word| simple_token(&last.role, word))
                        .collect();
                    let exact = rendered.tokens.get(head..).is_some_and(|tail| tail.starts_with(&words));
                    exact.then(|| (head + words.len()) as u32)
                })
                .collect();
        }
        Ok(rendered)
    }

    /// The placeholder's words, with each image part replaced by its
    /// merged-grid run of `<|image_pad|>` ids, laid out by the processor's
    /// own position rules.
    fn prepare_multimodal(
        &self,
        messages: &[ChatMessage],
        _options: &ThinkingOptions,
        _tools: &[JsonValue],
        media: Vec<PreparedMedia>,
    ) -> Result<(RenderedPrompt, Multimodal), ContentRejection> {
        let (rendered, multimodal) = self.expand(messages, media)?;
        // No chat markers, so no boundaries — as on its text path.
        Ok((RenderedPrompt { part_ends: Vec::new(), ..rendered }, multimodal))
    }

    /// [`Self::prepare_multimodal`], each part's end counted as it is laid
    /// out, an image's run included.
    fn prepare_multimodal_with_part_ends(
        &self,
        messages: &[ChatMessage],
        _options: &ThinkingOptions,
        _tools: &[JsonValue],
        media: Vec<PreparedMedia>,
    ) -> Result<(RenderedPrompt, Multimodal), ContentRejection> {
        self.expand(messages, media)
    }
}

impl SimpleTemplateProvider {
    /// The multimodal render: every message's words and every image's run,
    /// and where each part of the last message ended.
    fn expand(
        &self,
        messages: &[ChatMessage],
        media: Vec<PreparedMedia>,
    ) -> Result<(RenderedPrompt, Multimodal), ContentRejection> {
        let mut tokens = Vec::new();
        let mut part_ends = Vec::new();
        let mut images = media.iter();
        for (index, message) in messages.iter().enumerate() {
            let last = index + 1 == messages.len();
            let word = |word: &str| simple_token(&message.role, word);
            match &message.content {
                MessageContent::Null => {}
                MessageContent::Text(text) => tokens.extend(text.split_whitespace().map(word)),
                MessageContent::Parts(parts) => {
                    for (at, part) in parts.iter().enumerate() {
                        match (part.kind.as_deref(), &part.text) {
                            (Some("image_url"), _) => {
                                let image = images.next().ok_or_else(|| {
                                    processor_rejection(ProcessorError::PlaceholderMismatch(
                                        "more image parts than prepared media",
                                    ))
                                })?;
                                let run = image.grid.vision_tokens() as usize;
                                tokens.extend(std::iter::repeat_n(IMAGE_PAD_ID, run));
                            }
                            (_, Some(text)) => tokens.extend(text.split_whitespace().map(word)),
                            _ => {}
                        }
                        if last && at + 1 < parts.len() {
                            part_ends.push(Some(tokens.len() as u32));
                        }
                    }
                }
            }
        }
        if images.next().is_some() {
            return Err(processor_rejection(ProcessorError::PlaceholderMismatch(
                "fewer image parts than prepared media",
            )));
        }
        let grids: Vec<_> = media.iter().map(|m| m.grid).collect();
        let (positions, spans, rope_delta) =
            layout::assign_positions(&layout::token_types(&tokens), &grids).map_err(processor_rejection)?;
        let media = media
            .into_iter()
            .zip(spans)
            .map(|(m, token_span)| MediaItem {
                grid: m.grid,
                token_span,
                patches: m.patches,
                content_digest: m.content_digest,
            })
            .collect();
        let rendered = RenderedPrompt { part_ends, ..tokens.into() };
        Ok((rendered, Multimodal { positions, rope_delta, media }))
    }
}

/// The placeholder's token for `word` said by `role`: the FNV-1a 32-bit hash
/// of `"{role}:{word}"`.
fn simple_token(role: &str, word: &str) -> TokenId {
    fnv1a32(format!("{role}:{word}").as_bytes())
}

/// The placeholder's incremental decoder: the same decimal-id, space-joined
/// rendering as [`SimpleTemplateProvider::render_tokens`], but one token at
/// a time. Every token is plain ASCII, so there is no multi-byte concern to
/// hold back.
struct SimpleTokenDecoder {
    first: bool,
}

impl TokenDecoder for SimpleTokenDecoder {
    fn push(&mut self, token: TokenId) -> String {
        if std::mem::replace(&mut self.first, false) {
            token.to_string()
        } else {
            format!(" {token}")
        }
    }

    fn finish(&mut self) -> String {
        String::new()
    }
}

/// FNV-1a 32-bit — a stable, dependency-free content hash (deterministic
/// token ids without a real tokenizer / RNG).
fn fnv1a32(bytes: &[u8]) -> u32 {
    let mut hash: u32 = 0x811c_9dc5;
    for b in bytes {
        hash ^= u32::from(*b);
        hash = hash.wrapping_mul(0x0100_0193);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage::text(role, content)
    }

    fn opts() -> ThinkingOptions {
        ThinkingOptions::default()
    }

    fn no_tools() -> &'static [JsonValue] {
        &[]
    }

    #[test]
    fn template_is_deterministic() {
        let p = SimpleTemplateProvider;
        let messages = [msg("user", "hello world"), msg("assistant", "hi")];
        let a = p.apply_chat_template(&messages, &opts(), no_tools()).expect("render").tokens;
        let b = p.apply_chat_template(&messages, &opts(), no_tools()).expect("render").tokens;
        assert_eq!(a, b, "the same conversation must template identically");
    }

    #[test]
    fn one_token_per_word_and_role_scoped() {
        let p = SimpleTemplateProvider;
        let tokens = p.apply_chat_template(&[msg("user", "a b c")], &opts(), no_tools()).expect("render").tokens;
        assert_eq!(tokens.len(), 3, "one token per whitespace word");
        // The same word under a different role is a different token (the
        // role is part of the hashed key).
        let other = p.apply_chat_template(&[msg("assistant", "a")], &opts(), no_tools()).expect("render").tokens;
        let user_a = p.apply_chat_template(&[msg("user", "a")], &opts(), no_tools()).expect("render").tokens;
        assert_ne!(other, user_a);
    }

    #[test]
    fn empty_conversation_has_no_tokens() {
        let p = SimpleTemplateProvider;
        assert!(p.apply_chat_template(&[], &opts(), no_tools()).expect("render").tokens.is_empty());
        assert!(p
            .apply_chat_template(&[msg("user", " ")], &opts(), no_tools()).expect("render").tokens
            .is_empty());
    }

    #[test]
    fn a_multimodal_tokenizer_or_template_failure_is_not_reported_as_bad_media() {
        for error in [ProcessorError::Tokenize("bad token".to_owned()), ProcessorError::Render("bad template".to_owned())] {
            assert_eq!(processor_rejection(error).code, "render_failed");
        }
        assert_eq!(
            processor_rejection(ProcessorError::PlaceholderMismatch("wrong image count")).code,
            "invalid_media"
        );
    }

    #[test]
    fn null_or_absent_content_is_parsed_and_refused_on_every_role_but_assistant() {
        // GitHub #312: the deserializer accepts it (no 422); the server's own
        // check names the refusal.
        for wire in [
            serde_json::json!({ "role": "assistant", "content": null }),
            serde_json::json!({ "role": "assistant" }),
        ] {
            let message: ChatMessage = serde_json::from_value(wire).unwrap();
            assert_eq!(message.content, MessageContent::Null);
            assert_eq!(message.content.text(), "");
            assert_eq!(check_content_parts(&[message], false), Ok(()));
        }
        for role in ["user", "system", "tool", "developer"] {
            let message: ChatMessage =
                serde_json::from_value(serde_json::json!({ "role": role, "content": null })).unwrap();
            let rejection = check_content_parts(&[msg("user", "hi"), message], false).unwrap_err();
            assert_eq!(rejection.code, "invalid_request_error");
            assert!(rejection.message.contains("message 1") && rejection.message.contains(role), "{rejection:?}");
        }
    }

    #[test]
    fn content_is_a_string_or_parts_and_serializes_back_to_the_wire_shape() {
        let message: ChatMessage = serde_json::from_value(serde_json::json!({
            "role": "user",
            "content": [
                { "type": "text", "text": "a " },
                { "type": "image_url", "image_url": { "url": "https://x/a.png", "detail": "low" } },
                { "type": "text", "text": "b" }
            ]
        }))
        .unwrap();
        assert_eq!(message.content.text(), "a b");
        let MessageContent::Parts(parts) = &message.content else {
            panic!("expected parts: {message:?}");
        };
        assert_eq!(parts[1].kind.as_deref(), Some("image_url"));
        assert_eq!(parts[1].url.as_deref(), Some("https://x/a.png"));
        assert_eq!(
            serde_json::to_value(&parts[1]).unwrap(),
            serde_json::json!({ "type": "image_url", "image_url": { "url": "https://x/a.png" } })
        );
        let plain: ChatMessage =
            serde_json::from_value(serde_json::json!({ "role": "user", "content": "hi" })).unwrap();
        assert_eq!(plain, ChatMessage::text("user", "hi"));
        assert_eq!(serde_json::to_value(&plain).unwrap()["content"], "hi");
    }

    #[test]
    fn text_parts_join_the_references_way() {
        let t = |s: &str| serde_json::json!({ "type": "text", "text": s });
        let text = |parts: Vec<JsonValue>| {
            serde_json::from_value::<MessageContent>(JsonValue::Array(parts)).unwrap().text()
        };
        assert_eq!(text(vec![t("a"), t("b")]), "a\nb");
        assert_eq!(text(vec![t("a"), t(""), t("b")]), "a\nb");
        assert_eq!(text(vec![t(""), t("b")]), "\nb");
        assert_eq!(text(vec![t("a"), t("")]), "a");
    }

    #[test]
    fn render_is_the_decimal_id_stream() {
        let p = SimpleTemplateProvider;
        assert_eq!(p.render_tokens(&[7, 42, 3]), "7 42 3");
        assert_eq!(p.render_tokens(&[]), "");
    }

    #[test]
    fn the_placeholder_accepts_every_thinking_control() {
        let caps = SimpleTemplateProvider.thinking_capabilities();
        assert!(caps.can_disable);
        assert!(caps.supports(crate::thinking::ReasoningEffort::Xhigh));
    }

    #[test]
    fn the_incremental_decoder_matches_the_whole_list_render() {
        let p = SimpleTemplateProvider;
        let mut decoder = p.token_decoder();
        let mut out = String::new();
        for &t in &[7u32, 42, 3] {
            out.push_str(&decoder.push(t));
        }
        out.push_str(&decoder.finish());
        assert_eq!(out, p.render_tokens(&[7, 42, 3]));
    }
}
