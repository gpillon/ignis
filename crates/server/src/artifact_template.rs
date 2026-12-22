//! The artifact-backed [`TemplateProvider`] (the artifact-02 wiring,
//! GitHub #7 follow-up).
//!
//! The built-in [`crate::template::SimpleTemplateProvider`] is a
//! placeholder (placeholder token ids, not natural language). This module
//! plugs the artifact container's real frontend object set — the
//! [`FrontendSet`] extracted by artifact-02 — into the same
//! [`TemplateProvider`] seam: the chat template (minijinja, with the
//! Qwen3.8-specific extensions registered) renders the conversation, and
//! the container's HuggingFace tokenizer turns the rendered prompt into
//! the token ids the scheduler consumes. Generated ids are decoded back
//! to text with the same tokenizer.

use std::sync::Arc;

use ignis_artifact::vision::{PreparedMedia, VisionProcessor};
use ignis_artifact::{ChatFormat, ChatRenderOptions, ChatTemplate, DecodeStreamState, FrontendSet, Role};
use ignis_core::vision::Multimodal;
use ignis_core::TokenId;
use ignis_grammar::json::Json;
use serde_json::Value as JsonValue;

use crate::decoder::TokenDecoder;
use crate::template::{
    check_roles, processor_rejection, ChatMessage, ContentRejection, MessageContent, RenderedPrompt,
    TemplateProvider, TemplateRejection,
};
use crate::thinking::{ThinkingCapabilities, ThinkingOptions};

/// The [`TemplateProvider`] backed by the artifact's [`FrontendSet`]: the
/// real chat template + tokenizer extracted from the `.ninfer` container
/// (artifact-02, GitHub #7).
///
/// Wire-shape notes (v1):
/// - A message role that does not parse to an artifact [`Role`]
///   (`system` / `user` / `assistant` / `tool`) is templated as `user` —
///   the OpenAI surface sends only those four roles, and a foreign role
///   string must not take the server down (the provider is infallible by
///   design; the request still completes, just templated as a user
///   message).
/// - A `render` or `encode` failure (e.g. the container template raising
///   on a malformed conversation) yields an empty token list: the request
///   completes degenerate, but the process survives (logged, not
///   panicked).
#[derive(Debug)]
pub struct ArtifactTemplateProvider {
    set: Arc<FrontendSet>,
    /// The vision processor on a `--vision-enabled` load (GitHub #179); `None`
    /// renders no images.
    vision: Option<VisionProcessor>,
    /// What structured output's grammars are compiled against (GitHub #587),
    /// on a load that serves it; `None` refuses structured output.
    structured: Option<GrammarVocabulary>,
}

/// The vocabulary a load's grammars read (GitHub #587): the logits row's
/// width, the id that ends an answer, and the grammar cache built over them
/// on the first structured request -- about 160 ms and 13 MiB on the 27B's
/// tokenizer, which a load that never serves one does not pay -- compiling
/// within `limits` and holding at most their `cache_bytes` of compiled
/// grammars (`model.grammar_*`, #588).
struct GrammarVocabulary {
    width: usize,
    stop: TokenId,
    limits: ignis_grammar::GrammarLimits,
    cache: std::sync::OnceLock<Option<Arc<ignis_grammar::GrammarCache>>>,
}

impl std::fmt::Debug for GrammarVocabulary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GrammarVocabulary")
            .field("width", &self.width)
            .field("stop", &self.stop)
            .field("limits", &self.limits)
            .field("built", &self.cache.get().is_some())
            .finish()
    }
}

impl ArtifactTemplateProvider {
    /// A provider over the artifact's frontend object set. The set is
    /// built once at startup (`FrontendSet::from_reader`) and shared
    /// across handlers through the `Arc` (the router shares one
    /// `Arc<dyn TemplateProvider>`).
    pub fn new(frontend: FrontendSet) -> Self {
        Self {
            set: Arc::new(frontend),
            vision: None,
            structured: None,
        }
    }

    /// The provider a load of `family` serves: the artifact's tokenizer and
    /// template, and, for a model that serves structured output (GitHub
    /// #587) and whose artifact names its EOS, the grammars' vocabulary over
    /// its logits row of `width` columns -- the load's own: the 27B's, or
    /// (GitHub #994) the vocabulary a Flash-Next program's file names -- the EOS
    /// ending a complete answer, compiled within `limits` (`model.grammar_*`,
    /// #588). The one place a load's provider gets its grammars.
    pub fn serving(
        frontend: FrontendSet,
        family: ignis_core::compute::ModelFamily,
        width: usize,
        limits: ignis_grammar::GrammarLimits,
    ) -> Self {
        let eos = frontend.eos_token_id();
        let provider = Self::new(frontend);
        match eos.filter(|_| family.serves_structured_output()) {
            Some(eos) => provider.with_grammar_vocabulary(width, eos, limits),
            None => provider,
        }
    }

    /// Serve structured output (GitHub #587): an answer's grammar reads the
    /// tokenizer's first `width` ids as bytes -- the load's logits row --
    /// and `stop`, the model's EOS, is the token that ends a complete answer.
    /// Its grammars are compiled within `limits`, and hold at most about their
    /// `cache_bytes`, one per distinct schema (`model.grammar_*`, GitHub #588).
    pub fn with_grammar_vocabulary(mut self, width: usize, stop: TokenId, limits: ignis_grammar::GrammarLimits) -> Self {
        self.structured = Some(GrammarVocabulary { width, stop, limits, cache: std::sync::OnceLock::new() });
        self
    }

    /// Render image prompts with `processor` (a `--vision-enabled` load).
    pub fn with_vision(mut self, processor: VisionProcessor) -> Self {
        self.vision = Some(processor);
        self
    }

    /// How many leading tokens of `tokens` end at `prompt`'s generation
    /// opener (GitHub #186, ADR 0029), or `None` when that cannot be said
    /// exactly.
    ///
    /// The head must tokenize to a real token prefix of the whole prompt
    /// ([`Self::head_tokens`]). That is not paranoia about the tokenizer:
    /// a BPE merge that spans the boundary would make the head's ids differ
    /// from the prompt's own leading ids, and a checkpoint taken at a
    /// position the two disagree about would hand a later request state for
    /// history it does not have. When they disagree the answer is `None` —
    /// no checkpoint, rather than a wrong one.
    fn opener_tokens(&self, prompt: &str, tokens: &[TokenId], offsets: &[(usize, usize)]) -> Option<u32> {
        self.exact_token_prefix(prompt, ChatTemplate::generation_opener_offset(prompt)?, tokens, offsets)
    }

    /// How many leading tokens of `tokens` end `prompt`'s first system block
    /// (GitHub #188, ADR 0029), or `None` when that cannot be said exactly.
    ///
    /// Checked the same way, and refused the same way, as the generation
    /// opener above — and for a sharper reason. A checkpoint taken at a
    /// position the two tokenizations disagree about would serve one
    /// conversation its own near-miss; a *retained prefix* is claimed by
    /// requests that have nothing else in common, so the same slip would hand
    /// a subagent KV pages warmed from a block that is not the one it sent.
    fn system_block_tokens(&self, messages: &[ChatMessage], prompt: &str, tokens: &[TokenId], offsets: &[(usize, usize)]) -> Option<u32> {
        self.exact_token_prefix(prompt, retained_prefix_offset(messages, prompt)?, tokens, offsets)
    }

    /// How many leading tokens of `tokens` end at `prompt`'s byte offset `at`,
    /// or `None` when the head does not tokenize to an exact, non-empty token
    /// prefix of the whole prompt.
    ///
    /// The head must tokenize to a real token prefix ([`Self::head_tokens`]).
    /// That is not paranoia about the tokenizer: a BPE merge that
    /// spans the boundary would make the head's ids differ from the prompt's
    /// own leading ids, and state reused at a position the two disagree about
    /// would be handed to a request whose history is not the one it was built
    /// from. When they disagree the answer is `None` — no reuse, rather than
    /// wrong reuse.
    fn exact_token_prefix(&self, prompt: &str, at: usize, tokens: &[TokenId], offsets: &[(usize, usize)]) -> Option<u32> {
        self.head_tokens(prompt, at, tokens, offsets).filter(|&n| n > 0)
    }

    /// How many leading tokens of `tokens`, the prompt's one encoding with
    /// `offsets` its byte ranges, `prompt[..at]` encodes to on its own, or
    /// `None` when that encoding is not a token prefix of `tokens`.
    ///
    /// Read off the one encoding wherever an added token starts at `at`
    /// (`Tokenizer::head_tokens`, GitHub #647), which in the chat templates the
    /// server ships is so at the generation opener, the last user query and
    /// the end of the system block: there the head's own encoding is the
    /// prompt's leading ids by construction, so the prompt is tokenized once.
    /// Anywhere else the head is encoded on its own and compared.
    fn head_tokens(&self, prompt: &str, at: usize, tokens: &[TokenId], offsets: &[(usize, usize)]) -> Option<u32> {
        let n = self.set.tokenizer().head_tokens(prompt, at, tokens, offsets).ok()??;
        Some(n as u32)
    }

    /// How many leading tokens of `tokens` end where `prompt`'s **last real
    /// user query** begins (GitHub #187, ADR 0029), or `None` when that cannot
    /// be said exactly.
    ///
    /// Required to be a real token prefix ([`Self::head_tokens`]), for the
    /// reason [`Self::opener_tokens`] is: this number is compared against a
    /// retained *checkpoint's* token count, and two offsets the tokenizer
    /// disagrees about would be compared as if they were on one scale. Unlike
    /// the opener, an empty head is a legitimate answer — a conversation whose
    /// very first message is the user's puts its query at token 0.
    fn user_turn_tokens(&self, prompt: &str, tokens: &[TokenId], offsets: &[(usize, usize)]) -> Option<u32> {
        self.head_tokens(prompt, ChatTemplate::last_user_query_offset(prompt)?, tokens, offsets)
    }

    /// The byte offset in `rendered` where each content part of `messages`'
    /// last message but its last one ends ([`RenderedPrompt::part_ends`]), or
    /// `None` where that cannot be said exactly (GitHub #270) — empty when
    /// the last message is not content parts.
    ///
    /// Asked of the template rather than re-derived: the conversation is
    /// rendered again with the last message cut after each part, and that
    /// render's content ends where its user turn closes, just before
    /// `<|im_end|>\n<|im_start|>assistant\n`. The offset counts only when the
    /// whole prompt has exactly those bytes up to there. How the template
    /// joins parts, where it puts an image's placeholder and what it trims are
    /// then the template's business, and a render that does not close its last
    /// turn that way reports nothing rather than a guess.
    fn part_end_offsets(
        &self,
        messages: &[ChatMessage],
        options: &ThinkingOptions,
        tools: &[JsonValue],
        rendered: &str,
    ) -> Vec<Option<usize>> {
        let Some(MessageContent::Parts(parts)) = messages.last().map(|m| &m.content) else {
            return Vec::new();
        };
        let closing = format!("{}{}", ChatTemplate::BLOCK_CLOSER, ChatTemplate::GENERATION_OPENER);
        (1..parts.len())
            .map(|n| {
                let mut cut = messages.to_vec();
                cut.last_mut()?.content = MessageContent::Parts(parts[..n].to_vec());
                let head = self.render(&cut, options, tools).ok()?;
                let opener = ChatTemplate::generation_opener_offset(&head)?;
                let end = opener.checked_sub(closing.len())?;
                let exact = head.get(end..opener) == Some(closing.as_str())
                    && rendered.get(..end).is_some_and(|prompt| head.get(..end) == Some(prompt));
                exact.then_some(end)
            })
            .collect()
    }

    /// [`TemplateProvider::apply_chat_template`], and the last message's part
    /// ends when `part_ends` asks for them; with a schema `description`
    /// after the conversation, and the checkpoint boundary where it begins
    /// (GitHub #589).
    fn render_prompt(
        &self,
        messages: &[ChatMessage],
        options: &ThinkingOptions,
        tools: &[JsonValue],
        part_ends: bool,
        text: bool,
        description: Option<&str>,
    ) -> Result<RenderedPrompt, TemplateRejection> {
        Self::validate_roles(messages)?;
        if let ChatFormat::Qwen4 { .. } = self.set.chat_format() {
            return self.encode_qwen4(messages, options, tools, part_ends, text, description);
        }
        let rendered = match description {
            Some(description) => self.render(&crate::template::described(messages, description), options, tools),
            None => self.render(messages, options, tools),
        };
        let prompt = match rendered {
            Ok(prompt) => prompt,
            Err(err) => return Err(TemplateRejection { code: "render_failed", message: err }),
        };
        // GitHub #275: the tokens and their byte offsets come from one
        // tokenization, so they cannot disagree; GitHub #647: the heads are
        // read off it where they can be (`Self::head_tokens`), so the prompt
        // is tokenized once.
        let (tokens, offsets) = self
            .set
            .tokenizer()
            .encode_with_offsets(&prompt)
            .map_err(|err| TemplateRejection { code: "render_failed", message: err.to_string() })?;
        let opener_tokens = match description {
            Some(description) => {
                description_offset(&prompt, description).and_then(|at| self.exact_token_prefix(&prompt, at, &tokens, &offsets))
            }
            None => self.opener_tokens(&prompt, &tokens, &offsets),
        };
        let user_turn_tokens = self.user_turn_tokens(&prompt, &tokens, &offsets);
        let system_block_tokens = self.system_block_tokens(messages, &prompt, &tokens, &offsets);
        let part_ends = match part_ends {
            true => self
                .part_end_offsets(messages, options, tools, &prompt)
                .into_iter()
                .map(|at| at.and_then(|at| self.exact_token_prefix(&prompt, at, &tokens, &offsets)))
                .collect(),
            false => Vec::new(),
        };
        Ok(RenderedPrompt {
            tokens,
            opener_tokens,
            user_turn_tokens,
            system_block_tokens,
            part_ends,
            text: text.then(|| crate::template::PromptText { text: prompt, offsets }),
        })
    }

    /// [`Self::render_prompt`] on Qwen4-35B-A3B, whose prompt its own encoder
    /// writes (GitHub #802). Every block is tokenized on its own, so each
    /// boundary is an exact token prefix by construction.
    fn encode_qwen4(
        &self,
        messages: &[ChatMessage],
        options: &ThinkingOptions,
        tools: &[JsonValue],
        part_ends: bool,
        text: bool,
        description: Option<&str>,
    ) -> Result<RenderedPrompt, TemplateRejection> {
        let refused = |message: String| TemplateRejection { code: "render_failed", message };
        let tools = tools
            .iter()
            .map(|tool| tool.as_str().ok_or_else(|| refused("Qwen4-35B-A3B's prompt takes a tool as its client wrote it".to_owned())))
            .collect::<Result<Vec<_>, _>>()?;
        let described = description.map(|description| crate::template::described(messages, description));
        let sent = described.as_deref().unwrap_or(messages);
        let messages: Vec<&ChatMessage> = results_in_call_order(sent).into_iter().map(|at| &sent[at]).collect();
        let blocks = messages
            .iter()
            .map(|message| {
                let role = Role::parse(&message.role).expect("validate_roles ran");
                let mut block = ignis_artifact::ChatMessage::text(role, "");
                block.content = content_as_sent(&message.content);
                block.reasoning_content = message.reasoning_content.clone();
                block.tool_calls = message.tool_calls.iter().flatten().map(artifact_tool_call).collect();
                block
            })
            .collect::<Vec<_>>();
        let prompt = ignis_artifact::qwen4_chat::encode(self.set.tokenizer(), &blocks, &tools, &render_options(options))
            .map_err(|err| refused(err.to_string()))?;
        // The shared prefix ends after the client's first system message.
        let system = messages.first().is_some_and(|m| m.role == "system");
        let last_user = messages.iter().rposition(|m| m.role == "user");
        let parts = match messages.last() {
            Some(ChatMessage { content: MessageContent::Parts(parts), .. }) if part_ends => parts.len().saturating_sub(1),
            _ => 0,
        };
        Ok(RenderedPrompt {
            opener_tokens: Some(if description.is_some() { prompt.starts[messages.len() - 1] } else { prompt.opener } as u32),
            user_turn_tokens: last_user.map(|at| prompt.starts[at] as u32),
            system_block_tokens: Some(prompt.starts[usize::from(system)] as u32),
            part_ends: prompt.part_ends[..parts].iter().map(|&end| Some(end as u32)).collect(),
            text: text.then_some(crate::template::PromptText { text: prompt.text, offsets: prompt.offsets }),
            tokens: prompt.tokens,
        })
    }

    /// [`Self::prepare_prompt`] on Qwen4-35B-A3B (GitHub #827): its encoder
    /// gives token ids, so each image's placeholder is expanded among them.
    fn place_qwen4_media(
        &self,
        processor: &VisionProcessor,
        (messages, options, tools): (&[ChatMessage], &ThinkingOptions, &[JsonValue]),
        media: Vec<PreparedMedia>,
        part_ends: bool,
        description: Option<&str>,
    ) -> Result<(RenderedPrompt, Multimodal), ContentRejection> {
        let rendered = self
            .encode_qwen4(messages, options, tools, part_ends, false, description)
            .map_err(|rejection| ContentRejection { code: rejection.code, message: rejection.message })?;
        // The encoder writes tool results in their calls' order, their images with them.
        let mut media = media.into_iter();
        let mut of_message: Vec<Vec<PreparedMedia>> =
            messages.iter().map(|message| media.by_ref().take(images_in(&message.content)).collect()).collect();
        let media = results_in_call_order(messages).into_iter().flat_map(|at| std::mem::take(&mut of_message[at])).collect();
        let mut frontiers = vec![rendered.opener_tokens, rendered.system_block_tokens, rendered.user_turn_tokens];
        frontiers.extend(rendered.part_ends);
        let mut prompt = processor.place_media(&rendered.tokens, media, &frontiers).map_err(processor_rejection)?;
        let part_ends = prompt.frontiers.split_off(3);
        let [opener_tokens, system_block_tokens, user_turn_tokens] = prompt.frontiers[..] else {
            unreachable!("a frontier for each one given")
        };
        let (tokens, multimodal) = Multimodal::from_prepared(prompt);
        Ok((RenderedPrompt { tokens, opener_tokens, user_turn_tokens, system_block_tokens, part_ends, text: None }, multimodal))
    }

    /// [`TemplateProvider::prepare_multimodal`], and the last message's part
    /// ends when `part_ends` asks for them, carried across the placeholder
    /// expansion with the other boundaries; with a schema `description` as
    /// [`Self::render_prompt`] places it.
    fn prepare_prompt(
        &self,
        messages: &[ChatMessage],
        options: &ThinkingOptions,
        tools: &[JsonValue],
        media: Vec<PreparedMedia>,
        part_ends: bool,
        description: Option<&str>,
    ) -> Result<(RenderedPrompt, Multimodal), ContentRejection> {
        let Some(processor) = &self.vision else {
            return Err(ContentRejection {
                code: "vision_disabled",
                message: "vision is disabled for this server".to_owned(),
            });
        };
        Self::validate_roles(messages).map_err(|rejection| ContentRejection {
            code: rejection.code,
            message: rejection.message,
        })?;
        if let ChatFormat::Qwen4 { .. } = self.set.chat_format() {
            return self.place_qwen4_media(processor, (messages, options, tools), media, part_ends, description);
        }
        let rendered = match description {
            Some(description) => self.render(&crate::template::described(messages, description), options, tools),
            None => self.render(messages, options, tools),
        }
        .map_err(|err| ContentRejection {
            code: "render_failed",
            message: format!("chat template render failed: {err}"),
        })?;
        // GitHub #193: the boundaries cross-request reuse is cut at, carried
        // across the placeholder expansion by the processor, which checks each
        // for an exact token prefix of the expanded prompt the way
        // `exact_token_prefix` does for a text one.
        let user_query = ChatTemplate::last_user_query_offset(&rendered);
        let offsets = [
            match description {
                Some(description) => description_offset(&rendered, description),
                None => ChatTemplate::generation_opener_offset(&rendered),
            },
            retained_prefix_offset(messages, &rendered),
            user_query,
        ];
        // GitHub #270: and a decision's part ends after them.
        let parts = match part_ends {
            true => self.part_end_offsets(messages, options, tools, &rendered),
            false => Vec::new(),
        };
        let boundaries: Vec<usize> = offsets.iter().chain(&parts).flatten().copied().collect();
        let mut prompt = processor
            .prepare_prompt(self.set.tokenizer(), &rendered, media, &boundaries)
            .map_err(processor_rejection)?;
        let mut frontiers = std::mem::take(&mut prompt.frontiers).into_iter();
        let [opener_tokens, system_block_tokens, user_turn_tokens] =
            offsets.map(|offset| offset.and_then(|_| frontiers.next().flatten()));
        let part_ends = parts.iter().map(|at| at.and_then(|_| frontiers.next().flatten())).collect();
        let (tokens, multimodal) = Multimodal::from_prepared(prompt);
        let rendered = RenderedPrompt {
            tokens,
            opener_tokens,
            // The processor refuses an empty head, as `exact_token_prefix`
            // does; the user turn alone accepts one (`Self::user_turn_tokens`):
            // a conversation opening on the user's message has its query at 0.
            user_turn_tokens: user_turn_tokens.or(user_query.filter(|&at| at == 0).map(|_| 0)),
            system_block_tokens,
            part_ends,
            text: None,
        };
        Ok((rendered, multimodal))
    }

    /// The prompt text [`TemplateProvider::apply_chat_template`] tokenizes for
    /// `messages`, or the refusal it would answer with — what a test pins the
    /// rendering by (GitHub #209).
    pub fn render_text(
        &self,
        messages: &[ChatMessage],
        options: &ThinkingOptions,
        tools: &[JsonValue],
    ) -> Result<String, TemplateRejection> {
        Self::validate_roles(messages)?;
        self.render(messages, options, tools)
            .map_err(|message| TemplateRejection { code: "render_failed", message })
    }

    /// The chat template's text for `messages`, image parts rendered as
    /// their placeholders.
    ///
    /// A `system` message past index 0 is an instruction rendered as a system
    /// block of its own, in place (GitHub #209) — the reference's rendering,
    /// which the Qwen 3.8 template refuses ("System message must be at the
    /// beginning"). The template still renders the whole conversation: each
    /// such message reaches it as a **stand-in** user message whose content is
    /// a `<tool_response>` block, and the stand-in's rendered block is then
    /// swapped for the system block. A stand-in keeps every message index, so
    /// what the template decides by index (whose reasoning survives) is
    /// unchanged; it is skipped by the template's last-user-query scan exactly
    /// as the reference skips an instruction message; and it opens and closes
    /// a run of tool results exactly as any non-tool message does.
    fn render(
        &self,
        messages: &[ChatMessage],
        options: &ThinkingOptions,
        tools: &[JsonValue],
    ) -> Result<String, String> {
        let mut blocks = Vec::new();
        let templated: Vec<ignis_artifact::ChatMessage> = messages
            .iter()
            .enumerate()
            .map(|(index, message)| {
                let role = Role::parse(&message.role)
                    .ok_or_else(|| format!("unknown message role '{}'", message.role))?;
                if index > 0 && role == Role::System {
                    let stand_in = format!("<tool_response>\u{1}ignis:instruction:{index}\u{1}</tool_response>");
                    blocks.push((
                        format!("<|im_start|>user\n{stand_in}<|im_end|>\n"),
                        instruction_block(&message.content.text()),
                    ));
                    return Ok(ignis_artifact::ChatMessage::text(Role::User, stand_in));
                }
                let mut templated = ignis_artifact::ChatMessage::text(role, "");
                templated.content = artifact_content(&message.content);
                // Prior assistant reasoning is handed to the template
                // whole; which of it survives into the prompt is the
                // template's decision, driven by the `preserve_thinking`
                // bound below (GitHub #185). Dropping it here instead
                // (GitHub #68) pre-empted that decision and left the
                // template rendering an emptied think block on turns the
                // reference renders without one (#182). The story #68 was
                // protecting — a long conversation must not accumulate
                // traces — is now the template's own
                // strip-before-the-last-real-user-query branch, which keeps
                // only the in-flight turn's reasoning, as the reference
                // does.
                templated.reasoning_content = message.reasoning_content.clone();
                if let Some(calls) = &message.tool_calls {
                    templated.tool_calls = calls.iter().map(artifact_tool_call).collect();
                }
                Ok(templated)
            })
            .collect::<Result<_, String>>()?;
        let mut rendered = self
            .set
            .chat_template()
            .render_with_thinking_and_tools(&templated, render_options(options), Some(tools))
            .map_err(|err| err.to_string())?;
        for (stand_in, block) in blocks {
            // Exactly one: anything else means the template did not render the
            // stand-in as a plain user block, or a client sent its exact text.
            if rendered.matches(&stand_in).count() != 1 {
                return Err("an in-place system message could not be rendered".to_owned());
            }
            rendered = rendered.replacen(&stand_in, &block, 1);
        }
        Ok(rendered)
    }

    /// Refuse a role the template cannot take instead of silently rendering
    /// it as a user message. Kept ahead of both text and multimodal rendering
    /// so the HTTP error code is stable regardless of a request's content
    /// parts. A `developer` message is refused here too: the server places it
    /// under its developer message policy (`crate::instruction`) before any
    /// provider sees the conversation.
    fn validate_roles(messages: &[ChatMessage]) -> Result<(), TemplateRejection> {
        check_roles(messages)?;
        match messages.iter().position(|m| Role::parse(&m.role).is_none()) {
            None => Ok(()),
            Some(index) => Err(TemplateRejection {
                code: "invalid_role",
                message: format!(
                    "message at index {index} has role '{}', which the chat template cannot render",
                    messages[index].role
                ),
            }),
        }
    }
}

/// A tool as chat completions sends one, in its client's key order: the Responses API sends the
/// function's own fields beside the `type`.
fn definition(tool: &Json) -> Json {
    match tool {
        Json::Obj(fields) if tool.get("function").is_none() => {
            let function = fields.iter().filter(|(key, _)| key != "type").cloned().collect();
            Json::Obj(vec![("type".to_owned(), Json::Str("function".to_owned())), ("function".to_owned(), Json::Obj(function))])
        }
        _ => tool.clone(),
    }
}

/// The positions of `messages` with each run of tool results in the order of the calls it answers, by
/// id. A run with a result that answers no call of the last assistant message keeps its order.
fn results_in_call_order(messages: &[ChatMessage]) -> Vec<usize> {
    let mut ordered: Vec<usize> = Vec::with_capacity(messages.len());
    let mut calls: &[crate::template::ToolCallIn] = &[];
    for run in messages.chunk_by(|a, b| a.role == "tool" && b.role == "tool") {
        let call = |result: &ChatMessage| result.tool_call_id.as_ref().and_then(|id| calls.iter().position(|call| call.id.as_ref() == Some(id)));
        let start = ordered.len();
        ordered.extend(start..start + run.len());
        match run[0].role.as_str() {
            "assistant" => calls = run[0].tool_calls.as_deref().unwrap_or_default(),
            "tool" if run.iter().all(|result| call(result).is_some()) => ordered[start..].sort_by_key(|&at| call(&messages[at])),
            _ => {}
        }
    }
    ordered
}

impl TemplateProvider for ArtifactTemplateProvider {
    fn tools_in_prompt<'a>(&self, tools: &'a [JsonValue], sent: &[Json]) -> std::borrow::Cow<'a, [JsonValue]> {
        match self.set.chat_format() {
            ChatFormat::Template => tools.into(),
            // `tools` is empty where the request forbids calls.
            ChatFormat::Qwen4 { .. } => tools.iter().zip(sent).map(|(_, sent)| JsonValue::String(definition(sent).as_written())).collect(),
        }
    }

    fn apply_chat_template(
        &self,
        messages: &[ChatMessage],
        options: &ThinkingOptions,
        tools: &[JsonValue],
    ) -> Result<RenderedPrompt, TemplateRejection> {
        self.render_prompt(messages, options, tools, false, false, None)
    }

    fn apply_chat_template_with_part_ends(
        &self,
        messages: &[ChatMessage],
        options: &ThinkingOptions,
        tools: &[JsonValue],
    ) -> Result<RenderedPrompt, TemplateRejection> {
        self.render_prompt(messages, options, tools, true, false, None)
    }

    fn apply_chat_template_with_text(
        &self,
        messages: &[ChatMessage],
        options: &ThinkingOptions,
        tools: &[JsonValue],
    ) -> Result<RenderedPrompt, TemplateRejection> {
        self.render_prompt(messages, options, tools, false, true, None)
    }

    fn apply_chat_template_described(
        &self,
        messages: &[ChatMessage],
        options: &ThinkingOptions,
        tools: &[JsonValue],
        description: &str,
    ) -> Result<RenderedPrompt, TemplateRejection> {
        self.render_prompt(messages, options, tools, false, false, Some(description))
    }

    fn answer_alphabet(&self) -> ignis_core::decision::AnswerAlphabet {
        ignis_core::decision::AnswerAlphabet::from_tokenizer(self.set.tokenizer())
    }

    fn encode_literal(&self, text: &str) -> Option<Vec<TokenId>> {
        self.set.tokenizer().encode(text).ok()
    }

    fn is_token(&self, id: TokenId) -> bool {
        self.set.tokenizer().knows(id)
    }

    fn grammars(&self) -> Option<Arc<ignis_grammar::GrammarCache>> {
        let vocabulary = self.structured.as_ref()?;
        vocabulary
            .cache
            .get_or_init(|| {
                let table = match self.set.tokenizer().token_bytes_table(vocabulary.width) {
                    Ok(table) => table,
                    Err(error) => {
                        tracing::warn!(
                            name: "ignis.structured.vocabulary_unreadable",
                            %error,
                            "the tokenizer's vocabulary cannot be read as bytes: structured output is refused"
                        );
                        return None;
                    }
                };
                // An added token is a control token to a schema's grammar; a
                // tool call's grammar reads it as the text the decoder writes
                // for it (GitHub #611), the tags of the call among them.
                let mut added = Vec::new();
                let entries = table
                    .into_iter()
                    .enumerate()
                    .map(|(id, entry)| match entry {
                        ignis_artifact::TokenBytes::Text(bytes) => ignis_grammar::VocabEntry::Text(bytes),
                        ignis_artifact::TokenBytes::Added { .. } => {
                            if let Ok(text) = self.set.tokenizer().decode(&[id as TokenId]) {
                                added.push((id as TokenId, text.into_bytes()));
                            }
                            ignis_grammar::VocabEntry::Control
                        }
                        ignis_artifact::TokenBytes::Absent => ignis_grammar::VocabEntry::Absent,
                    })
                    .collect();
                let vocab = ignis_grammar::Vocab::new(entries, &[vocabulary.stop]);
                let cache = ignis_grammar::GrammarCache::within(vocab, vocabulary.limits).with_added_texts(added);
                // A model whose calls stand between two tokens has them held
                // in that form (GitHub #1008).
                let cache = match self.set.chat_format() {
                    ChatFormat::Qwen4 { call: [open, close], .. } => cache.with_call_tokens(open, close),
                    ChatFormat::Template => cache,
                };
                Some(Arc::new(cache))
            })
            .clone()
    }

    fn render_tokens(&self, tokens: &[TokenId]) -> String {
        // `TokenId` is a `u32` alias, so the id slice is the tokenizer's
        // own input type.
        match self.set.tokenizer().decode(tokens) {
            Ok(text) => text,
            // The engine only emits ids from the model's own vocabulary, so
            // a decode failure should not happen; fall back to the
            // placeholder's decimal stream rather than panic.
            Err(err) => {
                eprintln!("ignis-server: tokenizer decode failed: {err}");
                tokens
                    .iter()
                    .map(|id| id.to_string())
                    .collect::<Vec<_>>()
                    .join(" ")
            }
        }
    }

    fn thinking_capabilities(&self) -> ThinkingCapabilities {
        self.set.thinking_capabilities().clone()
    }

    fn thinking_close_text(&self) -> &'static str {
        crate::thinking::close_text(self.set.chat_format())
    }

    fn takes_system_messages_anywhere(&self) -> bool {
        matches!(self.set.chat_format(), ChatFormat::Qwen4 { .. })
    }

    fn token_decoder(&self) -> Box<dyn TokenDecoder> {
        Box::new(ArtifactTokenDecoder {
            set: Arc::clone(&self.set),
            state: DecodeStreamState::default(),
        })
    }

    /// Render with each image part as the template's placeholder, then lay
    /// the prepared media out exactly as the reference processor does.
    fn prepare_multimodal(
        &self,
        messages: &[ChatMessage],
        options: &ThinkingOptions,
        tools: &[JsonValue],
        media: Vec<PreparedMedia>,
    ) -> Result<(RenderedPrompt, Multimodal), ContentRejection> {
        self.prepare_prompt(messages, options, tools, media, false, None)
    }

    fn prepare_multimodal_with_part_ends(
        &self,
        messages: &[ChatMessage],
        options: &ThinkingOptions,
        tools: &[JsonValue],
        media: Vec<PreparedMedia>,
    ) -> Result<(RenderedPrompt, Multimodal), ContentRejection> {
        self.prepare_prompt(messages, options, tools, media, true, None)
    }

    fn prepare_multimodal_described(
        &self,
        messages: &[ChatMessage],
        options: &ThinkingOptions,
        tools: &[JsonValue],
        media: Vec<PreparedMedia>,
        description: &str,
    ) -> Result<(RenderedPrompt, Multimodal), ContentRejection> {
        self.prepare_prompt(messages, options, tools, media, false, Some(description))
    }
}

/// The block an instruction message past the first renders as, in place
/// (GitHub #209): the reference's rendering, which the Qwen 3.8 template
/// itself refuses.
fn instruction_block(text: &str) -> String {
    format!("{}{}{}", ChatTemplate::SYSTEM_BLOCK_OPENER, text.trim(), ChatTemplate::BLOCK_CLOSER)
}

/// The byte offset in `rendered` where a schema description's block begins
/// (GitHub #589): the end of the conversation, the last point the next turn
/// shares. The description renders as an instruction block after the last
/// message ([`crate::template::described`]), and the block must end where
/// the generation opener begins; a render that put it anywhere else reports
/// `None`, and no checkpoint is taken.
fn description_offset(rendered: &str, description: &str) -> Option<usize> {
    let opener = ChatTemplate::generation_opener_offset(rendered)? - ChatTemplate::GENERATION_OPENER.len();
    let block = instruction_block(description);
    let start = opener.checked_sub(block.len())?;
    (rendered.get(start..opener) == Some(block.as_str())).then_some(start)
}

/// The real tokenizer's incremental decoder (GitHub #68): wraps the
/// artifact tokenizer's own streaming decode (`Tokenizer::decode_step`),
/// which holds back an incomplete multi-byte character until the token that
/// completes it arrives, instead of decoding each token in isolation.
struct ArtifactTokenDecoder {
    set: Arc<FrontendSet>,
    state: DecodeStreamState,
}

impl TokenDecoder for ArtifactTokenDecoder {
    fn push(&mut self, token: TokenId) -> String {
        match self.set.tokenizer().decode_step(&mut self.state, token) {
            Ok(Some(text)) => text,
            Ok(None) => String::new(),
            Err(err) => {
                eprintln!("ignis-server: streaming tokenizer decode failed: {err}");
                String::new()
            }
        }
    }

    fn reasoning_end(&self) -> Option<TokenId> {
        match self.set.chat_format() {
            ChatFormat::Template => None,
            ChatFormat::Qwen4 { think_end, .. } => Some(think_end),
        }
    }

    fn call_tags(&self) -> Option<[TokenId; 2]> {
        match self.set.chat_format() {
            ChatFormat::Template => None,
            ChatFormat::Qwen4 { call, .. } => Some(call),
        }
    }

    fn finish(&mut self) -> String {
        match self.set.tokenizer().decode_step_finish(&std::mem::take(&mut self.state)) {
            Ok(text) => text,
            Err(err) => {
                eprintln!("ignis-server: streaming tokenizer decode failed: {err}");
                String::new()
            }
        }
    }
}

/// The byte offset in `rendered` a retained prefix is cut at (GitHub #188,
/// #209): the end of the first system block, or — when the system prompt joins
/// several instruction messages (`crate::instruction`, one text part each) —
/// just past the `"\n\n"` that ends the first of them.
///
/// qwen-code's leading run is an agent prompt then a hook line, and the hook
/// line may change between requests. Cut at the block end, a hook that
/// straddles a KV page boundary puts some of its own tokens under the published
/// page floor, and a request with another hook matches nothing there; cut where
/// the hook starts, every page before the one it starts in stays shared.
///
/// The joined text is located inside the rendered block rather than assumed:
/// when it is not where the block ends, the block end is used, as before.
fn retained_prefix_offset(messages: &[ChatMessage], rendered: &str) -> Option<usize> {
    let block_end = ChatTemplate::system_block_offset(rendered)?;
    let first = match messages.first() {
        Some(ChatMessage { role, content: MessageContent::Parts(parts), .. }) if role == "system" && parts.len() > 1 => {
            parts[0].text.as_deref().filter(|text| text.ends_with('\n'))
        }
        _ => None,
    };
    let Some(first) = first else {
        return Some(block_end);
    };
    let joined = messages[0].content.text();
    let content_end = block_end - ChatTemplate::BLOCK_CLOSER.len();
    let cut = content_end
        .checked_sub(joined.trim().len())
        .filter(|&start| rendered.get(start..content_end) == Some(joined.trim()))
        .map(|start| start + first.len() + 1)
        .filter(|&cut| rendered.get(..cut).is_some_and(|head| head.ends_with("\n\n")));
    Some(cut.unwrap_or(block_end))
}

/// What the request resolved, in the shape the template seam takes it
/// (GitHub #185). The two types carry the same three controls — the server's
/// is the one the wire resolves into, the artifact's the one the render is
/// driven by — and this is the single place they are matched up, by name.
fn render_options(options: &ThinkingOptions) -> ChatRenderOptions {
    ChatRenderOptions {
        enable_thinking: options.enable_thinking,
        reasoning_effort: options.reasoning_effort,
        preserve_thinking: options.preserve_thinking,
    }
}

/// A prior assistant turn's tool call, as the template takes it (GitHub
/// #132).
///
/// The call's `arguments` is a JSON-encoded string on the wire (matching
/// #121's own response shape) and rides to the template as that exact
/// string, never re-serialized: the template walks `arguments|items`, and
/// a `serde_json` round-trip here would sort the keys and lose the order
/// the model emitted them in, which is what a later turn has to match
/// (GitHub #184). A string that is not a JSON object renders as no
/// parameters rather than failing the whole render — the same "never
/// panic, degrade" posture as the render/encode failures — and is logged,
/// since only a client can produce one.
fn artifact_tool_call(call: &crate::template::ToolCallIn) -> ignis_artifact::ToolCall {
    let arguments = &call.function.arguments;
    if let Some(reason) = not_a_json_object(arguments) {
        eprintln!(
            "ignis-server: history tool_calls[].function.arguments is not a JSON object, degrading to {{}}: {reason}"
        );
    }
    ignis_artifact::ToolCall {
        id: call.id.clone(),
        name: call.function.name.clone(),
        arguments: arguments.clone(),
    }
}

/// Why a wire `arguments` string is not the JSON object the template can
/// walk, or `None` when it is one. Diagnostic only — the template itself
/// degrades a string that is not one to no parameters (GitHub #184) — so
/// this decides a log line, never the render, and it reports the reason
/// rather than the string, which is a client's own content.
fn not_a_json_object(arguments: &str) -> Option<String> {
    match serde_json::from_str::<JsonValue>(arguments) {
        Ok(value) if value.is_object() => None,
        Ok(value) => Some(format!("a JSON {}", json_kind(&value))),
        Err(err) => Some(err.to_string()),
    }
}

/// The name of a JSON value's kind, for the log line above.
fn json_kind(value: &JsonValue) -> &'static str {
    match value {
        JsonValue::Null => "null",
        JsonValue::Bool(_) => "boolean",
        JsonValue::Number(_) => "number",
        JsonValue::String(_) => "string",
        JsonValue::Array(_) => "array",
        JsonValue::Object(_) => "object",
    }
}

/// The template-facing content of a wire message (GitHub #175). A parts
/// array reaches the template as its text parts (the reference's `"\n"`
/// between adjacent text parts included, as `template_text_parts` places
/// it), so the real template's `render_content` loop renders it exactly as
/// the string `MessageContent::text` joins. An image part (GitHub #179,
/// only past `check_content_parts` on a `--vision-enabled` load) stays in place as
/// the template's image item and breaks the text run; every other part was
/// refused before a request is templated.
fn artifact_content(content: &MessageContent) -> ignis_artifact::MessageContent {
    use ignis_artifact::ContentPart as Part;
    match content {
        MessageContent::Null => ignis_artifact::MessageContent::Text(String::new()),
        MessageContent::Text(text) => ignis_artifact::MessageContent::Text(text.clone()),
        MessageContent::Parts(parts) => {
            let mut out = Vec::with_capacity(parts.len());
            let mut after_text = false;
            for part in parts {
                match (part.kind.as_deref(), part.text.as_deref()) {
                    (Some("text"), Some(text)) => {
                        if after_text && !text.is_empty() {
                            out.push(Part::Text("\n".to_owned()));
                        }
                        out.push(Part::Text(text.to_owned()));
                        after_text = true;
                    }
                    (Some("image_url"), _) => {
                        out.push(Part::Image { url: part.url.clone() });
                        after_text = false;
                    }
                    _ => after_text = false,
                }
            }
            ignis_artifact::MessageContent::Parts(out)
        }
    }
}

/// How many images `content` carries.
fn images_in(content: &MessageContent) -> usize {
    match content {
        MessageContent::Parts(parts) => parts.iter().filter(|part| part.kind.as_deref() == Some("image_url")).count(),
        _ => 0,
    }
}

/// The content of a wire message for a format that takes each text part as
/// sent, with nothing between them (GitHub #802).
fn content_as_sent(content: &MessageContent) -> ignis_artifact::MessageContent {
    use ignis_artifact::ContentPart as Part;
    let MessageContent::Parts(parts) = content else { return artifact_content(content) };
    let part = |part: &crate::template::ContentPart| match part.kind.as_deref() {
        Some("image_url") => Part::Image { url: part.url.clone() },
        _ => Part::Text(part.text.clone().unwrap_or_default()),
    };
    ignis_artifact::MessageContent::Parts(parts.iter().map(part).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_image_part_stays_in_place_and_breaks_the_text_run() {
        let part = |kind: &str, text: Option<&str>, url: Option<&str>| crate::template::ContentPart {
            kind: Some(kind.to_owned()),
            text: text.map(str::to_owned),
            url: url.map(str::to_owned),
            cache_control: None,
        };
        let content = MessageContent::Parts(vec![
            part("text", Some("a"), None),
            part("text", Some("b"), None),
            part("image_url", None, Some("data:x")),
            part("text", Some("c"), None),
        ]);
        let ignis_artifact::MessageContent::Parts(parts) = artifact_content(&content) else {
            panic!("parts stay parts");
        };
        let shape: Vec<String> = parts
            .iter()
            .map(|p| match p {
                ignis_artifact::ContentPart::Text(text) => format!("text:{text}"),
                ignis_artifact::ContentPart::Image { url } => format!("image:{}", url.as_deref().unwrap_or("")),
                ignis_artifact::ContentPart::Video { .. } => "video".to_owned(),
            })
            .collect();
        // "\n" joins adjacent text parts only; no newline across the image.
        assert_eq!(shape, ["text:a", "text:\n", "text:b", "image:data:x", "text:c"]);
    }

    /// GitHub #588: the compiled grammars hold what the load gives them
    /// (`model.grammar_cache_bytes`): with nothing, only the schema last sent
    /// is kept; with the default, both. And they are compiled within the
    /// load's limits (`model.grammar_max_*`): a depth of 3 opens no object
    /// past the root.
    #[test]
    fn the_compiled_grammars_hold_what_the_load_gives_them() {
        let schema = |key: &str| {
            format!(r#"{{"type":"object","properties":{{"{key}":{{"type":"string"}}}},"required":["{key}"],"additionalProperties":false}}"#)
        };
        for (bytes, kept) in [(0, 1), (ignis_grammar::DEFAULT_CACHE_BYTES, 2)] {
            let (_fixture, _reader, provider) = build_provider();
            // The fixture's five words, the last its stop.
            let limits = ignis_grammar::GrammarLimits { cache_bytes: bytes, ..Default::default() };
            let grammars = provider.with_grammar_vocabulary(5, 4, limits).grammars().expect("the words read as bytes");
            for key in ["a", "b"] {
                grammars.json_schema(&schema(key), true).expect("a strict schema");
            }
            assert_eq!(grammars.len(), kept, "{bytes} bytes");
        }
        let (_fixture, _reader, provider) = build_provider();
        let limits = ignis_grammar::GrammarLimits { max_depth: 3, ..Default::default() };
        let grammars = provider.with_grammar_vocabulary(5, 4, limits).grammars().expect("the words read as bytes");
        assert_eq!(grammars.limits(), &limits);
        let nested = r#"{"type":"object","properties":{"a":{"type":"object","properties":{"b":{"type":"string"}},"required":["b"],"additionalProperties":false}},"required":["a"],"additionalProperties":false}"#;
        assert_eq!(grammars.json_schema(nested, true).unwrap_err().code, "exceeds_max_depth");
    }

    #[test]
    fn a_provider_without_vision_refuses_to_render_images() {
        let (_fixture, _reader, provider) = build_provider_with(TEMPLATE);
        let rejection = provider
            .prepare_multimodal(&[ChatMessage::text("user", "hi")], &ThinkingOptions::default(), &[], Vec::new())
            .unwrap_err();
        assert_eq!(rejection.code, "vision_disabled");
    }
    use ignis_artifact::fixture::{self, FixtureObject};
    use ignis_artifact::Reader;
    use ignis_artifact::{
        ChatMessage as ArtifactMessage, ChatTemplate, ToolCall as ArtifactToolCall,
    };
    use serde_json::json;

    /// A minimal word-level tokenizer (the `tokenizers` 0.21 schema: a
    /// `model` with a `WordLevel` type and a fixed five-word vocab, plus
    /// a whitespace pre-tokenizer — the same shape the artifact-02
    /// fixture pins; a round-trip of the vocab words is exact).
    const TOKENIZER_JSON: &str = r#"{"version":"1.0","pre_tokenizer":{"type":"Whitespace"},"model":{"type":"WordLevel","vocab":{"hello":0,"world":1,"hi":2,"there":3,"foo":4},"unk_token":"foo"}}"#;

    /// A minimal chat template (minijinja; the same property the
    /// artifact-02 fixture pins: one `role=content;` line per message,
    /// closed by a generation marker).
    const TEMPLATE: &str =
        "{%- for m in messages -%}{{ m.role }}={{ m.content }};{%- endfor -%}{{- \"END\" if add_generation_prompt else \"\" -}}";

    /// The six frontend resources of a synthetic fixture artifact (the
    /// configs are trivial; the tokenizer + template are the interesting
    /// two — `template` is swappable so tests can probe a template with
    /// different thinking-control behavior than the plain `TEMPLATE`).
    fn frontend_fixture(template: &str) -> (Vec<FixtureObject>, Vec<u8>) {
        let resources: [(&'static str, &[u8]); 6] = [
            ("frontend/tokenizer.json", TOKENIZER_JSON.as_bytes()),
            ("frontend/tokenizer_config.json", b"{}"),
            ("frontend/chat_template.jinja", template.as_bytes()),
            ("frontend/generation_config.json", b"{}"),
            ("frontend/preprocessor_config.json", b"{}"),
            ("frontend/video_preprocessor_config.json", b"{}"),
        ];
        let mut objects = Vec::new();
        let mut payload = Vec::new();
        for (name, bytes) in resources {
            objects.push(FixtureObject::Resource {
                name,
                encoding: "raw-bytes-v1",
                offset: payload.len() as u64,
                bytes: bytes.len() as u64,
            });
            payload.extend_from_slice(bytes);
        }
        (objects, payload)
    }

    /// Open a fixture artifact built from `template`, extract its frontend
    /// set, and hand the provider back. The fixture + reader stay alive for
    /// the caller's scope (the Windows direct-I/O handle must be closed
    /// before the fixture removes the file).
    fn build_provider_with(
        template: &str,
    ) -> (fixture::TempArtifact, Reader, ArtifactTemplateProvider) {
        let (objects, payload) = frontend_fixture(template);
        let fixture =
            fixture::write_fixture(&objects, &payload, "server-template-test").expect("fixture");
        let reader = Reader::open(&fixture.path).expect("open fixture artifact");
        let frontend = FrontendSet::from_reader(&reader).expect("frontend set");
        (
            fixture,
            reader,
            ArtifactTemplateProvider::new(frontend),
        )
    }

    fn build_provider() -> (fixture::TempArtifact, Reader, ArtifactTemplateProvider) {
        build_provider_with(TEMPLATE)
    }

    fn opts() -> ThinkingOptions {
        ThinkingOptions::default()
    }

    fn no_tools() -> &'static [JsonValue] {
        &[]
    }

    /// A template that ends its render the way the real one does — history,
    /// then the generation opener, then the primed `<think>` (GitHub #186).
    const TEMPLATE_WITH_OPENER: &str = "{%- for m in messages -%}{{ m.role }} {{ m.content }}          {% endfor %}<|im_start|>assistant
<think>";

    #[test]
    fn a_render_with_no_generation_opener_reports_none() {
        // The placeholder template writes no chat markers, so there is no
        // point in its prompt that a later turn provably shares — and the
        // scheduler is told so rather than being given a guess.
        let (_fixture, _reader, provider) = build_provider();
        let rendered = provider.apply_chat_template(
            &[ChatMessage::text("user", "hello world")],
            &opts(),
            no_tools(),
        )
        .expect("render");
        assert!(!rendered.tokens.is_empty());
        assert_eq!(rendered.opener_tokens, None);
    }

    #[test]
    fn the_generation_opener_is_reported_as_an_exact_token_prefix() {
        let (_fixture, _reader, provider) = build_provider_with(TEMPLATE_WITH_OPENER);
        let rendered = provider.apply_chat_template(
            &[ChatMessage::text("user", "hello world")],
            &opts(),
            no_tools(),
        )
        .expect("render");
        let opener = rendered.opener_tokens.expect("the render has an opener");
        assert!(opener > 0);
        assert!(
            (opener as usize) < rendered.tokens.len(),
            "the prompt continues past the opener — that tail is what the next turn re-renders away"
        );
        // What was promised: the first `opener` ids really are the head's own
        // ids, not a count someone hoped lined up.
        let prompt = provider
            .render(&[ChatMessage::text("user", "hello world")], &opts(), no_tools())
            .expect("render");
        let at = ChatTemplate::generation_opener_offset(&prompt).expect("offset");
        let head = provider.set.tokenizer().encode(&prompt[..at]).expect("encode");
        assert_eq!(head.len(), opener as usize);
        assert_eq!(&rendered.tokens[..opener as usize], head.as_slice());
    }

    /// A template that opens the way the real one does — one system block
    /// holding the instructions and the tools — then the conversation and the
    /// generation opener (GitHub #188).
    /// The newline after `<|im_end|>` is deliberately *not* trimmed (`{%`, not
    /// `{%-`): it is part of the boundary the real template closes its blocks
    /// with, and a template that ate it would report no block at all.
    const TEMPLATE_WITH_SYSTEM_BLOCK: &str = "<|im_start|>system
You are a careful assistant.<|im_end|>
{% for m in messages -%}{{ m.role }} {{ m.content }}          {% endfor %}<|im_start|>assistant
<think>";

    #[test]
    fn a_render_with_no_system_block_reports_none() {
        // The placeholder template writes no chat markers at all, so there is
        // no structural point two unrelated requests provably share — and the
        // scheduler is told so rather than being given a guess. Nothing is
        // published, and no prefix is retained.
        let (_fixture, _reader, provider) = build_provider();
        let rendered = provider.apply_chat_template(
            &[ChatMessage::text("user", "hello world")],
            &opts(),
            no_tools(),
        )
        .expect("render");
        assert!(!rendered.tokens.is_empty());
        assert_eq!(rendered.system_block_tokens, None);
        // Nor does a render that has an opener but opens on the conversation:
        // the two boundaries are reported independently.
        let (_f2, _r2, with_opener) = build_provider_with(TEMPLATE_WITH_OPENER);
        let rendered = with_opener.apply_chat_template(
            &[ChatMessage::text("user", "hello world")],
            &opts(),
            no_tools(),
        )
        .expect("render");
        assert!(rendered.opener_tokens.is_some(), "this render has an opener");
        assert_eq!(rendered.system_block_tokens, None);
    }

    #[test]
    fn the_system_block_is_reported_as_an_exact_token_prefix_before_the_opener() {
        let (_fixture, _reader, provider) = build_provider_with(TEMPLATE_WITH_SYSTEM_BLOCK);
        let messages = [ChatMessage::text("user", "hello world")];
        let rendered = provider
            .apply_chat_template(&messages, &opts(), no_tools())
            .expect("render");
        let block = rendered
            .system_block_tokens
            .expect("the render opens with a system block");
        let opener = rendered.opener_tokens.expect("and ends with an opener");
        assert!(block > 0);
        assert!(
            block < opener,
            "the block ({block}) closes before the opener ({opener}) — the retained prefix is \
             the head the checkpoint's own history stands on"
        );
        // What was promised: the first `block` ids really are the head's own
        // ids, not a count someone hoped lined up.
        let prompt = provider.render(&messages, &opts(), no_tools()).expect("render");
        let at = ChatTemplate::system_block_offset(&prompt).expect("offset");
        let head = provider.set.tokenizer().encode(&prompt[..at]).expect("encode");
        assert_eq!(head.len(), block as usize);
        assert_eq!(&rendered.tokens[..block as usize], head.as_slice());
    }

    #[test]
    fn two_requests_sharing_a_system_block_report_the_same_boundary() {
        // The burst property, at this seam: the boundary is a fact about the
        // block, not about the query behind it, so two subagents that differ
        // only in their question report the same count over the same ids.
        let (_fixture, _reader, provider) = build_provider_with(TEMPLATE_WITH_SYSTEM_BLOCK);
        let first = provider
            .apply_chat_template(&[ChatMessage::text("user", "one")], &opts(), no_tools())
            .expect("render first prompt");
        let second = provider.apply_chat_template(
            &[ChatMessage::text("user", "a quite different question")],
            &opts(),
            no_tools(),
        )
        .expect("render second prompt");
        let block = first.system_block_tokens.expect("a block");
        assert_eq!(second.system_block_tokens, Some(block));
        assert_eq!(
            first.tokens[..block as usize],
            second.tokens[..block as usize],
            "the shared boundary covers the same ids in both prompts"
        );
        assert_ne!(first.tokens, second.tokens, "and the prompts really differ");
    }

    #[test]
    fn apply_chat_template_uses_the_real_template_and_tokenizer() {
        let (_fixture, _reader, provider) = build_provider();
        let messages = [
            ChatMessage::text("user", "hello world"),
            ChatMessage::text("assistant", "hi there"),
        ];
        let rendered = provider
            .apply_chat_template(&messages, &opts(), no_tools())
            .expect("render");
        assert!(!rendered.tokens.is_empty(), "the rendered prompt must tokenize");
        // Determinism: the same conversation templates identically (the
        // trait's contract).
        assert_eq!(
            rendered,
            provider
                .apply_chat_template(&messages, &opts(), no_tools())
                .expect("render again")
        );
        // Property assertion (not an exact string): the templated prompt
        // contains the user's message text, decoded by the same tokenizer.
        let text = provider.render_tokens(&rendered.tokens);
        assert!(text.contains("hello world"), "{text}");
    }

    #[test]
    fn render_tokens_decodes_with_the_real_tokenizer() {
        let (_fixture, _reader, provider) = build_provider();
        // Vocab ids: hello=0, world=1 (the fixture tokenizer's own
        // id-space — not the placeholder's decimal stream).
        assert_eq!(provider.render_tokens(&[0, 1]), "hello world");
    }

    #[test]
    fn unknown_roles_are_refused_before_the_template_renders() {
        let (_fixture, _reader, provider) = build_provider();
        let messages = [ChatMessage::text("bogus", "hello")];
        let rejection = provider.apply_chat_template(&messages, &opts(), no_tools()).unwrap_err();
        assert_eq!(rejection.code, "invalid_role");
        assert!(rejection.message.contains("bogus"), "{}", rejection.message);
    }

    /// GitHub #175: a text-parts message renders exactly as the string its
    /// parts join to (`"\n"` between adjacent text parts, the reference's
    /// rule), through a template shaped like the real one's
    /// `render_content` (string → as-is, parts → each `text` in order).
    #[test]
    fn text_parts_render_the_same_prompt_as_the_concatenated_string() {
        const PARTS_TEMPLATE: &str = "{%- for m in messages -%}{{ m.role }} {% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}{{ p.text }}{% endfor %}{% endif %} {% endfor -%}";
        let (_fixture, _reader, provider) = build_provider_with(PARTS_TEMPLATE);
        let string_form = [ChatMessage::text("user", "hello\nworld")];
        let parts: MessageContent =
            serde_json::from_value(json!([{ "type": "text", "text": "hello" }, { "type": "text", "text": "world" }]))
                .expect("parts deserialize");
        let mut parts_form = ChatMessage::text("user", "");
        parts_form.content = parts;
        let string_tokens = provider
            .apply_chat_template(&string_form, &opts(), no_tools())
            .expect("render string content")
            .tokens;
        let parts_tokens = provider
            .apply_chat_template(&[parts_form], &opts(), no_tools())
            .expect("render text parts")
            .tokens;
        assert_eq!(parts_tokens, string_tokens);
        assert!(provider.render_tokens(&parts_tokens).contains("hello world"));
    }

    // -- thinking controls (GitHub #68) --------------------------------------

    /// A template that reacts to `enable_thinking`/`reasoning_effort` (the
    /// same probing shape as `frontend.rs`'s `THINKING_TEMPLATE`), so this
    /// module's tests can pin that the provider actually threads the
    /// resolved options through, end to end. Pure whitespace-separated
    /// words only (no punctuation) — the paired `THINKING_TOKENIZER_JSON`
    /// vocab below has to cover exactly what this renders for the
    /// round-trip through `render_tokens` to be meaningful.
    const THINKING_TEMPLATE: &str = r#"
{%- if not enable_thinking -%}
  {{- raise_exception("cannot disable") -}}
{%- endif -%}
{%- for m in messages -%}{{ m.role }} {{ m.content }} {% if m.reasoning_content is defined %}{{ m.reasoning_content }} {% endif %}{%- endfor -%}
{% if enable_thinking %}true{% else %}false{% endif %} {% if reasoning_effort is defined %}{{ reasoning_effort }}{% endif %}"#;

    /// The word-level vocab covering every word `THINKING_TEMPLATE` can
    /// render for the fixed conversations these tests use.
    const THINKING_TOKENIZER_JSON: &str = r#"{"version":"1.0","pre_tokenizer":{"type":"Whitespace"},"model":{"type":"WordLevel","vocab":{"user":0,"assistant":1,"hi":2,"the":3,"answer":4,"scratch":5,"work":6,"true":7,"low":8,"xhigh":9,"unk":10},"unk_token":"unk"}}"#;

    fn build_thinking_provider(
        template: &str,
    ) -> (fixture::TempArtifact, Reader, ArtifactTemplateProvider) {
        provider_over(THINKING_TOKENIZER_JSON, template, "server-thinking-template")
    }

    /// A provider over a fixture artifact carrying `tokenizer` and `template`.
    fn provider_over(
        tokenizer: &str,
        template: &str,
        label: &str,
    ) -> (fixture::TempArtifact, Reader, ArtifactTemplateProvider) {
        let resources: [(&'static str, &[u8]); 6] = [
            ("frontend/tokenizer.json", tokenizer.as_bytes()),
            ("frontend/tokenizer_config.json", b"{}"),
            ("frontend/chat_template.jinja", template.as_bytes()),
            ("frontend/generation_config.json", b"{}"),
            ("frontend/preprocessor_config.json", b"{}"),
            ("frontend/video_preprocessor_config.json", b"{}"),
        ];
        let mut objects = Vec::new();
        let mut payload = Vec::new();
        for (name, bytes) in resources {
            objects.push(FixtureObject::Resource {
                name,
                encoding: "raw-bytes-v1",
                offset: payload.len() as u64,
                bytes: bytes.len() as u64,
            });
            payload.extend_from_slice(bytes);
        }
        let fixture = fixture::write_fixture(&objects, &payload, label).expect("fixture");
        let reader = Reader::open(&fixture.path).expect("open fixture artifact");
        let frontend = FrontendSet::from_reader(&reader).expect("frontend set");
        (fixture, reader, ArtifactTemplateProvider::new(frontend))
    }

    // -- the schema description (GitHub #589, ADR 0089) ---------------------

    /// The real template's shape where a schema description lands: the system
    /// block, user and assistant turns, then the generation opener and its
    /// think block, left open with thinking on and closed empty with it off.
    const QWEN_SHAPED_TEMPLATE: &str = r#"
{%- if messages[0].role == "system" %}{{- "<|im_start|>system\n" + messages[0].content|trim + "<|im_end|>\n" }}{%- endif %}
{%- for message in messages %}
{%- if message.role == "user" %}{{- "<|im_start|>user\n" + message.content|trim + "<|im_end|>\n" }}
{%- elif message.role == "assistant" %}{{- "<|im_start|>assistant\n" + message.content|trim + "<|im_end|>\n" }}
{%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}{{- "<|im_start|>assistant\n<think>\n" }}{%- if enable_thinking is false %}{{- "\n</think>\n\n" }}{%- endif %}{%- endif %}"#;

    /// One token per character (the line break and printable ASCII), so a
    /// prompt's ids say its bytes exactly.
    fn char_tokenizer() -> String {
        let mut vocab = serde_json::Map::new();
        for (id, c) in std::iter::once('\n').chain((b' '..=b'~').map(char::from)).enumerate() {
            vocab.insert(c.to_string(), json!(id));
        }
        vocab.insert("<unk>".to_owned(), json!(vocab.len()));
        json!({
            "version": "1.0",
            "pre_tokenizer": { "type": "Split", "pattern": { "Regex": "[\\s\\S]" }, "behavior": "Isolated", "invert": false },
            "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "<unk>" }
        })
        .to_string()
    }

    fn described_provider() -> (fixture::TempArtifact, Reader, ArtifactTemplateProvider) {
        provider_over(&char_tokenizer(), QWEN_SHAPED_TEMPLATE, "server-described-template")
    }

    /// `text`'s ids: its characters, one each.
    fn ids(provider: &ArtifactTemplateProvider, text: &str) -> Vec<TokenId> {
        let ids = provider.encode_literal(text).expect("a tokenizer");
        assert_eq!(ids.len(), text.len(), "one id per character: {text:?}");
        ids
    }

    const SYSTEM_BLOCK: &str = "<|im_start|>system\nYou are terse.<|im_end|>\n";
    const CONVERSATION: &str = "<|im_start|>system\nYou are terse.<|im_end|>\n<|im_start|>user\nDescribe a cat.<|im_end|>\n";
    const DESCRIPTION: &str = "Respond with a JSON object that matches this JSON schema:\n{\"type\":\"object\"}";

    fn first_turn() -> Vec<ChatMessage> {
        vec![ChatMessage::text("system", "You are terse."), ChatMessage::text("user", "Describe a cat.")]
    }

    #[test]
    fn a_description_sits_after_the_conversation_and_before_the_assistants_opener() {
        let (_fixture, _reader, provider) = described_provider();
        let block = format!("<|im_start|>system\n{DESCRIPTION}<|im_end|>\n");
        for (enable_thinking, opener) in
            [(false, "<|im_start|>assistant\n<think>\n\n</think>\n\n"), (true, "<|im_start|>assistant\n<think>\n")]
        {
            let options = ThinkingOptions { enable_thinking, ..opts() };
            let rendered = provider
                .apply_chat_template_described(&first_turn(), &options, no_tools(), DESCRIPTION)
                .expect("render");
            assert_eq!(rendered.tokens, ids(&provider, &format!("{CONVERSATION}{block}{opener}")), "thinking {enable_thinking}");
            // Cut where the conversation ends: the next turn writes this
            // turn's answer where the description stands.
            assert_eq!(rendered.opener_tokens, Some(CONVERSATION.len() as u32), "thinking {enable_thinking}");
            // The other boundaries do not move.
            assert_eq!(rendered.system_block_tokens, Some(SYSTEM_BLOCK.len() as u32));
            assert_eq!(rendered.user_turn_tokens, Some(SYSTEM_BLOCK.len() as u32));
        }
    }

    #[test]
    fn without_a_description_the_prompt_is_the_conversation_and_the_opener() {
        let (_fixture, _reader, provider) = described_provider();
        let options = ThinkingOptions { enable_thinking: false, ..opts() };
        let rendered = provider.apply_chat_template(&first_turn(), &options, no_tools()).expect("render");
        let opener = "<|im_start|>assistant\n";
        assert_eq!(rendered.tokens, ids(&provider, &format!("{CONVERSATION}{opener}<think>\n\n</think>\n\n")));
        assert_eq!(rendered.opener_tokens, Some((CONVERSATION.len() + opener.len()) as u32));
    }

    #[test]
    fn the_next_turn_extends_a_described_turn_up_to_the_end_of_its_conversation() {
        let (_fixture, _reader, provider) = described_provider();
        let options = ThinkingOptions { enable_thinking: false, ..opts() };
        let first = provider
            .apply_chat_template_described(&first_turn(), &options, no_tools(), DESCRIPTION)
            .expect("first turn");
        let mut next = first_turn();
        next.push(ChatMessage::text("assistant", "{\"name\":\"Tom\"}"));
        next.push(ChatMessage::text("user", "And a dog."));
        let second = provider
            .apply_chat_template_described(&next, &options, no_tools(), DESCRIPTION)
            .expect("second turn");
        let shared = first.opener_tokens.expect("a boundary") as usize;
        assert!(second.tokens.starts_with(&first.tokens[..shared]), "the conversation is the next turn's history");
        assert!(!second.tokens.starts_with(&first.tokens), "the description is not");
        assert_eq!(second.opener_tokens, Some(second.tokens.len() as u32 - (first.tokens.len() - shared) as u32));
    }

    /// GitHub #647: a head cut where no added token starts cannot be read off
    /// the prompt's one encoding, and is encoded on its own. Here
    /// `<|im_start|>` and `<|im_end|>` are added tokens but `<think>` is not, so
    /// the generation opener's head, cut where `<think>` starts, falls back,
    /// while the user turn's and the system block's, cut where `<|im_start|>`
    /// starts, are read off.
    #[test]
    fn a_head_not_cut_at_an_added_token_is_encoded_on_its_own_and_counts_the_same() {
        let mut tokenizer: JsonValue = serde_json::from_str(&char_tokenizer()).expect("a tokenizer");
        let added = |id: u32, content: &str| {
            json!({ "id": id, "content": content, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true })
        };
        tokenizer["added_tokens"] = json!([added(97, "<|im_start|>"), added(98, "<|im_end|>")]);
        let (_fixture, _reader, provider) =
            provider_over(&tokenizer.to_string(), QWEN_SHAPED_TEMPLATE, "server-one-tokenization");
        let options = ThinkingOptions { enable_thinking: true, ..opts() };
        let rendered = provider.apply_chat_template(&first_turn(), &options, no_tools()).expect("render");
        let prompt = provider.render(&first_turn(), &options, no_tools()).expect("render");
        let (ids, offsets) = provider.set.tokenizer().encode_with_offsets(&prompt).expect("encode");
        assert_eq!(rendered.tokens, ids);
        let read_off = |at: usize| provider.set.tokenizer().prefix_at_added_token(&prompt, at, &ids, &offsets);
        let own_encoding = |at: usize| provider.encode_literal(&prompt[..at]).expect("encode head").len() as u32;
        let opener = ChatTemplate::generation_opener_offset(&prompt).expect("an opener");
        assert_eq!(&prompt[opener..], "<think>\n");
        assert_eq!(read_off(opener), None, "no added token starts at the opener's cut");
        // The conversation and `<|im_start|>assistant\n`, a token per character
        // but one per marker: 24 for the system block, 23 for the user turn, 11.
        assert_eq!(rendered.opener_tokens, Some(58));
        assert_eq!(rendered.opener_tokens, Some(own_encoding(opener)));
        let user = ChatTemplate::last_user_query_offset(&prompt).expect("a user query");
        assert_eq!(read_off(user), Some(24), "an added token starts at the user turn's cut");
        assert_eq!(rendered.user_turn_tokens, Some(24));
        assert_eq!(rendered.system_block_tokens, Some(24));
    }

    #[test]
    fn apply_chat_template_threads_enable_thinking_to_the_real_template() {
        let (_fixture, _reader, provider) = build_thinking_provider(THINKING_TEMPLATE);
        let options = ThinkingOptions {
            enable_thinking: true,
            reasoning_effort: Some(ignis_artifact::ReasoningEffort::Low),
            preserve_thinking: false,
        };
        let tokens = provider
            .apply_chat_template(&[ChatMessage::text("user", "hi")], &options, no_tools())
            .expect("render")
            .tokens;
        let text = provider.render_tokens(&tokens);
        assert!(text.contains("true"), "{text}");
        assert!(text.contains("low"), "{text}");
    }

    #[test]
    fn apply_chat_template_disabled_reports_the_template_failure() {
        // `THINKING_TEMPLATE` raises when asked to disable thinking; the
        // failure must be returned to the API rather than becoming a prompt
        // with zero tokens.
        let (_fixture, _reader, provider) = build_thinking_provider(THINKING_TEMPLATE);
        let options = ThinkingOptions {
            enable_thinking: false,
            reasoning_effort: None,
            preserve_thinking: false,
        };
        let rejection = provider
            .apply_chat_template(&[ChatMessage::text("user", "hi")], &options, no_tools())
            .unwrap_err();
        assert_eq!(rejection.code, "render_failed");
        assert!(rejection.message.contains("cannot disable"), "{}", rejection.message);
    }

    #[test]
    fn apply_chat_template_forwards_reasoning_content_for_the_template_to_decide() {
        // GitHub #185: which history reasoning survives into the prompt is
        // the template's decision, not the provider's. The provider hands it
        // every turn's `reasoning_content` in both states and binds the
        // resolved `preserve_thinking` alongside it; the real template then
        // strips the turns before the last real user query and keeps a tool
        // loop's in-flight ones, exactly as the reference does
        // (`ChatTemplate`'s `preserve_thinking_*` tests pin that decision on
        // the real dialect).
        //
        // Blanking it here instead — what the provider used to do — made the
        // decision unreachable: the template never saw the text it was
        // supposed to keep.
        let (_fixture, _reader, provider) = build_thinking_provider(THINKING_TEMPLATE);
        let mut message = ChatMessage::text("assistant", "the answer");
        message.reasoning_content = Some("scratch work".to_owned());

        for options in [opts(), ThinkingOptions { preserve_thinking: true, ..opts() }] {
            let tokens = provider
                .apply_chat_template(&[message.clone()], &options, no_tools())
                .expect("render")
                .tokens;
            let text = provider.render_tokens(&tokens);
            assert!(
                text.contains("scratch") && text.contains("work"),
                "preserve_thinking={}: {text}",
                options.preserve_thinking
            );
        }
    }

    #[test]
    fn thinking_capabilities_reflect_the_real_templates_probe() {
        let (_fixture, _reader, provider) = build_provider_with(THINKING_TEMPLATE);
        let caps = provider.thinking_capabilities();
        assert!(!caps.can_disable, "THINKING_TEMPLATE raises on disable");
    }

    // -- tool calling, round-tripped against #121's own parser (#132) -------
    //
    // These render through `ignis_artifact::ChatTemplate` directly (no
    // `FrontendSet`/tokenizer fixture — the round-trip a WordLevel test
    // tokenizer would do on tag-heavy XML text is not faithful, so this is
    // the level the earlier tools tests in `frontend.rs` already picked).
    // `REAL_TOOL_DIALECT_TEMPLATE` is not a synthetic analogue: its `tools`
    // and `tool_calls` branches are copied verbatim from the real Qwen3.8
    // template's own `# Tools` system section and its assistant
    // `<tool_call>` rendering (everything else trimmed to the minimum that
    // still parses) — so a test against it exercises the exact tag dialect
    // production actually emits, not an approximation of it.

    const REAL_TOOL_DIALECT_TEMPLATE: &str = r##"
{%- if tools and tools is iterable and tools is not mapping -%}
{{- "# Tools\n\nYou have access to the following functions:\n\n<tools>" }}
{%- for tool in tools -%}
{{- "\n" }}
{{- tool | tojson }}
{%- endfor -%}
{{- "\n</tools>\n\n" }}
{%- endif -%}
{%- for m in messages -%}
{{ m.role }}={{ m.content }}
{%- if m.tool_calls and m.tool_calls is iterable and m.tool_calls is not mapping -%}
    {%- for tool_call in m.tool_calls -%}
        {%- if tool_call.function is defined -%}{%- set tool_call = tool_call.function -%}{%- endif -%}
        {{- "\n<tool_call>\n<function=" + tool_call.name + ">\n" }}
        {%- if tool_call.arguments is defined and tool_call.arguments != "" -%}
            {%- for args_name, args_value in tool_call.arguments|items -%}
                {{- "<parameter=" + args_name + ">\n" }}
                {%- set args_value = args_value if args_value is string else (args_value | tojson) -%}
                {{- args_value }}
                {{- "\n</parameter>\n" }}
            {%- endfor -%}
        {%- endif -%}
        {{- "</function>\n</tool_call>" }}
    {%- endfor -%}
{%- endif -%}
;{%- endfor -%}
"##;

    #[test]
    fn the_real_templates_tools_system_section_renders_verbatim() {
        // AC1 (GitHub #132): a well-formed `tools` array renders the real
        // "# Tools" section, not just a synthetic stand-in for it.
        let template = ChatTemplate::from_source(REAL_TOOL_DIALECT_TEMPLATE).expect("compile");
        let tools = [json!({
            "type": "function",
            "function": {"name": "get_weather", "parameters": {"type": "object"}}
        })];
        let prompt = template
            .render_with_thinking_and_tools(
                &[ArtifactMessage::text(Role::User, "hi")],
                ChatRenderOptions::default(),
                Some(&tools),
            )
            .expect("render");
        assert!(prompt.contains("# Tools\n\nYou have access to the following functions:"), "{prompt}");
        assert!(prompt.contains("<tools>"), "{prompt}");
        assert!(prompt.contains("get_weather"), "{prompt}");
        assert!(prompt.contains("</tools>"), "{prompt}");
    }

    #[test]
    fn the_real_templates_tools_section_matches_the_references_bytes() {
        // GitHub #172 AC1: the reference's `render_tools_system_block` text
        // for the same tools — `", "` / `": "`, sorted keys, `<`, `&`, `'`
        // literal — one tool per line inside `<tools>`.
        let template = ChatTemplate::from_source(REAL_TOOL_DIALECT_TEMPLATE).expect("compile");
        let tools = [
            json!({"type": "function", "function": {
                "name": "read_file",
                "description": "Read <path> & print it's text",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}
            }}),
            json!({"type": "function", "function": {
                "name": "bash",
                "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}
            }}),
        ];
        let prompt = template
            .render_with_thinking_and_tools(&[ArtifactMessage::text(Role::User, "hi")], ChatRenderOptions::default(), Some(&tools))
            .expect("render");
        let expected = "# Tools\n\nYou have access to the following functions:\n\n<tools>\n\
{\"function\": {\"description\": \"Read <path> & print it's text\", \"name\": \"read_file\", \
\"parameters\": {\"properties\": {\"path\": {\"type\": \"string\"}}, \"required\": [\"path\"], \"type\": \"object\"}}, \
\"type\": \"function\"}\n\
{\"function\": {\"name\": \"bash\", \"parameters\": {\"properties\": {\"command\": {\"type\": \"string\"}}, \
\"type\": \"object\"}}, \"type\": \"function\"}\n</tools>\n\n";
        assert!(prompt.starts_with(expected), "{prompt}");
    }

    #[test]
    fn an_assistant_history_tool_call_renders_the_real_tag_dialect_and_121_parses_it_back() {
        // AC5 (GitHub #132): a prior assistant turn's `tool_calls` renders
        // as the real `<tool_call>` block, and — closing the loop with
        // #121 — `ToolCallScanner` (the exact parser the live response
        // path uses) recovers the same call from that exact rendered text.
        let template = ChatTemplate::from_source(REAL_TOOL_DIALECT_TEMPLATE).expect("compile");
        let history = ArtifactMessage {
            role: Role::Assistant,
            content: ignis_artifact::MessageContent::Text(String::new()),
            tool_calls: vec![ArtifactToolCall {
                id: Some("call_0".to_owned()),
                name: "read_file".to_owned(),
                arguments: r#"{"path": "a.txt"}"#.to_owned(),
            }],
            reasoning_content: None,
        };
        let prompt = template.render(&[history]).expect("render");
        assert!(prompt.contains("<tool_call>\n<function=read_file>\n"), "{prompt}");
        assert!(prompt.contains("<parameter=path>\na.txt\n</parameter>"), "{prompt}");

        let mut scanner = crate::toolcall::ToolCallScanner::new();
        let mut events = scanner.feed(&prompt);
        events.extend(scanner.finish());
        let calls: Vec<_> = events
            .into_iter()
            .filter_map(|e| match e {
                crate::toolcall::ToolEvent::Call(c) => Some(c),
                _ => None,
            })
            .collect();
        assert_eq!(calls.len(), 1, "{prompt}");
        assert_eq!(calls[0].name, "read_file");
        let args: JsonValue = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(args, json!({"path": "a.txt"}));
    }

    /// One wire tool call, as a client resends it in a history message.
    fn wire_tool_call(name: &str, arguments: &str) -> crate::template::ToolCallIn {
        crate::template::ToolCallIn {
            id: Some("call_0".to_owned()),
            function: crate::template::FunctionIn {
                name: name.to_owned(),
                arguments: arguments.to_owned(),
            },
        }
    }

    #[test]
    fn a_resent_tool_calls_arguments_reach_the_template_as_the_wire_string() {
        // GitHub #184 AC1, at the server's own hop: the wire `arguments`
        // string is handed to the template untouched, so no re-encoding
        // step exists that could reorder its keys.
        let wire = r#"{"path":"b.rs","dry_run":false,"count":2}"#;
        let call = artifact_tool_call(&wire_tool_call("edit", wire));
        assert_eq!(call.arguments, wire);
        assert_eq!(call.name, "edit");
        assert_eq!(call.id.as_deref(), Some("call_0"));
    }

    #[test]
    fn a_null_content_assistant_turn_renders_the_same_prompt_as_an_empty_string() {
        // GitHub #312: `content: null` is the replay shape of a tool-only
        // assistant turn; its prompt must be byte-identical to `""` so the
        // prompt-reuse prefix does not depend on the spelling.
        let (_fixture, _reader, provider) = build_provider_with(REAL_TOOL_DIALECT_TEMPLATE);
        let calls = vec![wire_tool_call("edit", r#"{"path":"a.rs"}"#)];
        let assistant = |content: &str| {
            let message: ChatMessage = serde_json::from_value(json!({
                "role": "assistant", "content": content_json(content),
                "reasoning_content": "thinking", "tool_calls": calls,
            }))
            .expect("wire message");
            message
        };
        fn content_json(content: &str) -> JsonValue {
            if content == "null" { JsonValue::Null } else { json!(content) }
        }
        let render = |m: ChatMessage| {
            provider
                .apply_chat_template(&[ChatMessage::text("user", "go"), m], &opts(), no_tools())
                .expect("render")
                .tokens
        };
        let null = render(assistant("null"));
        assert_eq!(null, render(assistant("")));
        let absent: ChatMessage = serde_json::from_value(json!({
            "role": "assistant", "reasoning_content": "thinking", "tool_calls": calls,
        }))
        .expect("wire message");
        assert_eq!(null, render(absent));
    }

    #[test]
    fn a_resent_tool_call_renders_its_parameters_in_the_wire_order() {
        // GitHub #184 AC1, through the real tag dialect: the parameters
        // come out in the order the `arguments` document carries them —
        // `path`, `dry_run`, `edits`, `count` — not the alphabetical
        // `count`, `dry_run`, `edits`, `path` a `serde_json::Map` would
        // impose, and the nested object keeps `old` before `new` too.
        let template = ChatTemplate::from_source(REAL_TOOL_DIALECT_TEMPLATE).expect("compile");
        let history = ArtifactMessage {
            role: Role::Assistant,
            content: ignis_artifact::MessageContent::Text(String::new()),
            tool_calls: vec![artifact_tool_call(&wire_tool_call(
                "edit",
                r#"{"path":"src/b.rs","dry_run":false,"edits":[{"old":"x","new":"y"}],"count":2}"#,
            ))],
            reasoning_content: None,
        };
        let prompt = template.render(&[history]).expect("render");
        // The reference's own bytes for these arguments
        // (`chat_template.cpp` `render_tool_call`: a string parameter
        // verbatim, anything else through `tojson_text`).
        assert!(
            prompt.contains(
                "<tool_call>\n<function=edit>\n\
                 <parameter=path>\nsrc/b.rs\n</parameter>\n\
                 <parameter=dry_run>\nfalse\n</parameter>\n\
                 <parameter=edits>\n[{\"old\": \"x\", \"new\": \"y\"}]\n</parameter>\n\
                 <parameter=count>\n2\n</parameter>\n\
                 </function>\n</tool_call>"
            ),
            "{prompt}"
        );
    }

    #[test]
    fn a_resent_cut_tool_call_renders_as_a_call_with_no_parameters() {
        // GitHub #583: a cut tool call's arguments, the JSON written so far,
        // are not a JSON object; sent back in a history, the call renders as
        // one whose arguments are `{}`, its name kept.
        let template = ChatTemplate::from_source(REAL_TOOL_DIALECT_TEMPLATE).expect("compile");
        let render = |arguments: &str| {
            let history = ArtifactMessage {
                role: Role::Assistant,
                content: ignis_artifact::MessageContent::Text("Writing it.".to_owned()),
                tool_calls: vec![artifact_tool_call(&wire_tool_call("write_file", arguments))],
                reasoning_content: None,
            };
            template.render(&[history]).expect("render")
        };
        let cut = render(r#"{"path":"src/main.rs","content":"fn main() {\n    printl"#);
        assert_eq!(cut, render("{}"));
        assert!(cut.contains("<function=write_file>"), "{cut}");
    }

    #[test]
    fn a_malformed_tool_call_arguments_string_degrades_to_an_empty_object_not_a_panic() {
        // Acceptance: `ArtifactTemplateProvider::apply_chat_template`
        // parses a history tool call's wire `arguments` (a JSON-encoded
        // string) back into the object the template needs — a string that
        // is not valid JSON must degrade to `{}`, never panic or corrupt
        // the render (spec 07's documented posture).
        let (_fixture, _reader, provider) = build_provider_with(TEMPLATE);
        let mut message = ChatMessage::text("assistant", "");
        message.tool_calls = Some(vec![crate::template::ToolCallIn {
            id: Some("call_0".to_owned()),
            function: crate::template::FunctionIn {
                name: "f".to_owned(),
                arguments: "not json".to_owned(),
            },
        }]);
        // Must not panic; `TEMPLATE` has no `tool_calls` branch of its own,
        // so this only proves the degrade happens before the render call —
        // the real dialect is exercised in the round-trip test above.
        let tokens = provider
            .apply_chat_template(&[message], &opts(), no_tools())
            .expect("render")
            .tokens;
        assert!(!tokens.is_empty(), "the render must still complete");
    }
}
