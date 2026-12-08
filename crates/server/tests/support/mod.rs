//! Shared test-only helpers (GitHub #69), included via `#[path]` by
//! individual integration test binaries (`tests/*.rs`) — this file is not
//! itself a test binary (it lives under a subdirectory of `tests/`, so
//! cargo does not compile it as one).

// Each test binary includes the whole module and uses a subset of it, so
// "never used" here means "not used by *this* binary" rather than not used.
#![allow(dead_code)]

/// The live GPU-backed server the `#[ignore]`d GPU-profile tests measure
/// through. Behind the feature gate so the CPU-only binaries that include
/// this module never compile it.
#[cfg(feature = "cuda")]
pub mod live_server;

/// Media fixtures for the image-input tests (GitHub #179).
pub mod media;

#[cfg(feature = "cuda")]
#[path = "../../../core/tests/support/flash_next_program.rs"]
mod flash_next_program;

/// The model the GPU tests of Flash-Next's program run on (GitHub #806,
/// #827): the directory `IGNIS_FLASH_NEXT_DIR` names (Flash-Next's, or
/// Qwen4-35B-A3B's), its main container -- Qwen4-35B-A3B's where the
/// directory holds that one --
/// and the model's family, whose id it is served under and whose scope its own
/// flags take (`--qwen435ba3b-vision-enabled`). Under
/// `IGNIS_TEST_QWEN4_EXPERTS=nvfp4` (GitHub #847) Qwen4-35B-A3B's file whose
/// experts are NVFP4, beside the directory `IGNIS_QWEN4_DIR` names, which
/// holds the model's references.
#[cfg(feature = "cuda")]
pub fn flash_next_program_model() -> (std::path::PathBuf, std::path::PathBuf, ignis_core::compute::ModelFamily) {
    if ignis_core::flash_next::qwen4_test_experts_nvfp4() {
        let artifact = ignis_core::flash_next::qwen4_test_artifact();
        let family = flash_next_program::family_of(&artifact);
        return (ignis_core::flash_next::qwen4_dir(), artifact, family);
    }
    let dir = ignis_artifact::machine_path("IGNIS_FLASH_NEXT_DIR");
    let artifact = ignis_core::flash_next::artifact_in(&dir);
    let family = flash_next_program::family_of(&artifact);
    (dir, artifact, family)
}

/// The id [`flash_next_program_model`]'s model is served under.
#[cfg(feature = "cuda")]
pub fn flash_next_program_model_id() -> &'static str {
    flash_next_program_model().2.model_id()
}

/// `family`'s own spelling of the flag `--<name>`: `--<scope>-<name>`.
pub fn scoped_flag(family: ignis_core::compute::ModelFamily, name: &str) -> String {
    format!("--{}-{name}", ignis_server::config::field::scope(family))
}

/// The vision canary fixture, and the multimodal prefill the GPU canary
/// binaries drive it through (GitHub #178, GitHub #195). Behind the same
/// feature gate as `live_server`: only a `cuda` binary has a model to
/// prefill.
#[cfg(feature = "cuda")]
pub mod vision_canary;

use std::sync::Arc;

use ignis_core::decision::LabelTokenizer;
use ignis_core::TokenId;
use ignis_server::decoder::TokenDecoder;
use ignis_server::template::{ChatMessage, RenderedPrompt, TemplateProvider, TemplateRejection};
use ignis_server::thinking::{ThinkingCapabilities, ThinkingOptions};

/// A few deterministic scheduling turns (never a sleep — ADR 0006) to let a
/// spawned task run up to its next await point — e.g. far enough into
/// `Engine::submit` to have enqueued its command, before the test proceeds
/// to release a gate the model thread is held on.
pub async fn nudge() {
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }
}

/// A pure-delegate `TemplateProvider` over a shared `Arc<T>` (GitHub #132):
/// `Server::new` takes ownership of a boxed provider, but a test's
/// recording double (e.g. one that captures `ThinkingOptions` or `tools`
/// for later inspection) needs its own `Arc` clone to read back from after
/// the request completes. Every `TemplateProvider` method forwards to `T`
/// unchanged — this exists purely so the harness can hand the router an
/// owned `Box<dyn TemplateProvider>` while keeping a second handle to the
/// same instance.
pub struct SharedTemplate<T>(pub Arc<T>);

impl<T: TemplateProvider> TemplateProvider for SharedTemplate<T> {
    fn apply_chat_template(
        &self,
        messages: &[ChatMessage],
        options: &ThinkingOptions,
        tools: &[serde_json::Value],
    ) -> Result<RenderedPrompt, TemplateRejection> {
        self.0.apply_chat_template(messages, options, tools)
    }

    fn is_token(&self, id: TokenId) -> bool {
        self.0.is_token(id)
    }

    fn render_tokens(&self, tokens: &[TokenId]) -> String {
        self.0.render_tokens(tokens)
    }

    fn thinking_capabilities(&self) -> ThinkingCapabilities {
        self.0.thinking_capabilities()
    }

    fn token_decoder(&self) -> Box<dyn TokenDecoder> {
        self.0.token_decoder()
    }

    fn decoder_starts_in_reasoning(&self, options: &ThinkingOptions) -> bool {
        self.0.decoder_starts_in_reasoning(options)
    }
}

/// The placeholder template standing in for a thinking-aware one (spec
/// server/08): everything is the placeholder's, except that a generation
/// with thinking on starts inside the reasoning block, as a real template's
/// does. That is what makes a thinking budget apply at all; the placeholder
/// itself never starts there.
pub struct ReasoningTemplate;

impl TemplateProvider for ReasoningTemplate {
    fn apply_chat_template(
        &self,
        messages: &[ChatMessage],
        options: &ThinkingOptions,
        tools: &[serde_json::Value],
    ) -> Result<RenderedPrompt, TemplateRejection> {
        ignis_server::template::SimpleTemplateProvider.apply_chat_template(messages, options, tools)
    }

    fn render_tokens(&self, tokens: &[TokenId]) -> String {
        ignis_server::template::SimpleTemplateProvider.render_tokens(tokens)
    }

    fn thinking_capabilities(&self) -> ThinkingCapabilities {
        ignis_server::template::SimpleTemplateProvider.thinking_capabilities()
    }

    fn token_decoder(&self) -> Box<dyn TokenDecoder> {
        ignis_server::template::SimpleTemplateProvider.token_decoder()
    }
    // `decoder_starts_in_reasoning` left at the trait default
    // (`thinking.enable_thinking`), which is the point of this type.
}

/// Just enough tokenizer to name three options, `A` to `C`: `/v1/decide`
/// refuses a load whose tokenizer can label none, and a request-log test
/// asks for no fourth.
pub struct ThreeLetters;

impl LabelTokenizer for ThreeLetters {
    fn encode(&self, text: &str) -> Option<Vec<TokenId>> {
        match text {
            "A" => Some(vec![1]),
            "B" => Some(vec![2]),
            "C" => Some(vec![3]),
            _ => None,
        }
    }

    fn decode(&self, ids: &[TokenId]) -> Option<String> {
        match ids {
            [1] => Some("A".to_owned()),
            [2] => Some("B".to_owned()),
            [3] => Some("C".to_owned()),
            _ => None,
        }
    }
}

/// The speech model's fixtures: a server over a scripted executor, the form
/// builder and the audio samples (spec speech/02, GitHub #352).
pub mod speech;

/// The Realtime transcription socket's client (spec speech/03, GitHub #353).
pub mod realtime;
