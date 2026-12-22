//! A template that reasons, for `/v1/decide`'s **reasoned decision** over the
//! mock engine (GitHub #1002): [`SimpleTemplateProvider`]'s one token per
//! word, closed the way the 27B's template closes a turn. With thinking off
//! the prompt ends in an empty reasoning, `<think>`, `</think>` and the
//! answer's opening; with thinking on it ends in `<think>`, after the effort
//! the template was handed, and the model writes from there.
//!
//! `</think>` is one token, as on the real tokenizers, and every other
//! literal is one token per character, so a digit's id is its character's
//! and a scripted reasoning reads back as the text it spells; "null" alone,
//! a constrained decode's "no value" (GitHub #1001), is one token too.

// Each module that includes it reads a different part.
#![allow(dead_code)]

use ignis_core::decision::{AnswerAlphabet, LabelTokenizer};
use ignis_core::types::TokenId;
use ignis_server::decoder::TokenDecoder;
use ignis_server::template::{ChatMessage, RenderedPrompt, SimpleTemplateProvider, TemplateProvider, TemplateRejection};
use ignis_server::thinking::{ReasoningEffort, ThinkingCapabilities, ThinkingOptions};
use serde_json::Value as JsonValue;

/// `<think>`.
pub const THINK_OPEN: TokenId = 900_001;
/// `</think>`.
pub const THINK_END: TokenId = 900_002;
/// What follows `</think>` before the answer: the 27B's line break.
pub const OPENING: TokenId = 900_003;
/// "null", one token as on the served models' tokenizers (GitHub #1001).
pub const NULL: TokenId = 900_004;

/// The token the template writes for `effort`, before its `<think>`: how a
/// test sees which effort reached the template.
pub fn effort_token(effort: ReasoningEffort) -> TokenId {
    900_100 + ReasoningEffort::ALL.iter().position(|e| *e == effort).expect("an effort") as TokenId
}

/// `text` as the literal encoder writes it: one token per character, a
/// `</think>` one token.
pub fn encode(text: &str) -> Vec<TokenId> {
    let mut tokens = Vec::new();
    for (index, piece) in text.split("</think>").enumerate() {
        if index > 0 {
            tokens.push(THINK_END);
        }
        tokens.extend(piece.chars().map(|c| c as TokenId));
    }
    tokens
}

/// The 26 capital letters, one token each: the answer labels.
struct Letters;

impl LabelTokenizer for Letters {
    fn encode(&self, text: &str) -> Option<Vec<TokenId>> {
        let mut chars = text.chars();
        match (chars.next(), chars.next()) {
            (Some(c @ 'A'..='Z'), None) => Some(vec![c as TokenId]),
            _ => None,
        }
    }

    fn decode(&self, ids: &[TokenId]) -> Option<String> {
        match ids {
            [id] => char::from_u32(*id).filter(char::is_ascii_uppercase).map(String::from),
            _ => None,
        }
    }
}

/// How many of `messages`' tokens the leading system message accounts for,
/// as `decide_http.rs`'s template reports it: the retained prefix.
fn system_block_of(messages: &[ChatMessage]) -> Option<u32> {
    let first = messages.first().filter(|m| m.role == "system")?;
    let words = first.content.text().split_whitespace().count() as u32;
    (words > 0).then_some(words)
}

/// A template that reasons the way the 27B's does: its efforts are `low`,
/// `medium` and `xhigh`.
pub struct ReasoningTemplate;

impl TemplateProvider for ReasoningTemplate {
    fn apply_chat_template(
        &self,
        messages: &[ChatMessage],
        options: &ThinkingOptions,
        tools: &[JsonValue],
    ) -> Result<RenderedPrompt, TemplateRejection> {
        let mut rendered = SimpleTemplateProvider.apply_chat_template(messages, options, tools)?;
        match (options.enable_thinking, options.reasoning_effort) {
            (false, _) => rendered.tokens.extend([THINK_OPEN, THINK_END, OPENING]),
            (true, effort) => {
                rendered.tokens.extend(effort.map(effort_token));
                rendered.tokens.push(THINK_OPEN);
            }
        }
        rendered.system_block_tokens = system_block_of(messages);
        Ok(rendered)
    }

    fn answer_alphabet(&self) -> AnswerAlphabet {
        AnswerAlphabet::from_tokenizer(&Letters)
    }

    fn encode_literal(&self, text: &str) -> Option<Vec<TokenId>> {
        match text {
            "null" => Some(vec![NULL]),
            _ => Some(encode(text)),
        }
    }

    /// Each id as the character it is, `</think>` as itself: what a
    /// reasoning scripted as characters reads back as.
    fn render_tokens(&self, tokens: &[TokenId]) -> String {
        tokens
            .iter()
            .map(|&id| match id {
                THINK_END => "</think>".to_owned(),
                id => char::from_u32(id).map_or_else(|| format!("<{id}>"), String::from),
            })
            .collect()
    }

    fn thinking_capabilities(&self) -> ThinkingCapabilities {
        ThinkingCapabilities {
            can_disable: true,
            supported_efforts: [ReasoningEffort::Low, ReasoningEffort::Medium, ReasoningEffort::Xhigh].into_iter().collect(),
            preserve_thinking: false,
        }
    }

    fn token_decoder(&self) -> Box<dyn TokenDecoder> {
        SimpleTemplateProvider.token_decoder()
    }
}
