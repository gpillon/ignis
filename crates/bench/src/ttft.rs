//! The G2 measurement instrument (P2-05, GitHub #87): time to first token
//! at an **exact prompt length**, on **cold prefixes**, against any
//! OpenAI-compatible endpoint.
//!
//! Spec: GitHub #63. The verdict half lives in [`crate::g2`], and
//! [`pool_launches`] pools one engine's launches for it. This module holds
//! the cold-prefix item of the crate's measuring rule (the crate's opening
//! documentation); its [`Record`] carries the session the other items are
//! checked by.
//!
//! ## Why "cold prefix" is the whole design
//!
//! The quantity measured is **prefill**. With an engine in the profile it
//! is served in, prefix reuse on, repeating one prompt across samples turns
//! samples 2..N into prefix-cache hits, and what the stopwatch then measures
//! is a cache lookup. A cache is a real property of an engine and worth a
//! cell of its own; in a prefill cell it flatters whichever engine has one.
//! Turning prefix reuse off for the run would measure a profile nobody
//! serves, and leave the engine's other caches (a host KV tier, drafter
//! checkpoints). So every sample here — the warmup included — gets its
//! **own** prompt, differing from the *first content token*, and every
//! sample **verifies** its coldness against the engine's own reported
//! computed-prefill-token count ([`crate::client::Outcome::computed_prefill_tokens`]).
//! A sample whose computed prefill is not the prompt's own length is
//! **void** and fails its cell. Coldness is evidence here, never an
//! assumption. A run's prompts share the chat template's own tokens and
//! nothing an engine could reuse, which the run proves before its first
//! request.
//!
//! ## The instrument is one instrument
//!
//! Both engines of a comparison are driven through the same
//! [`crate::client::Endpoint`], with the same request shape (streaming,
//! greedy, thinking disabled, a small output budget) and the same prompt
//! generator. A cell's statistic is the **median of five samples after one
//! warmup**, so a single scheduling hiccup does not decide a cell.
//!
//! ## Prompts of an exact length
//!
//! A cell claims a prompt length in tokens, so it has to hit that length
//! exactly — *post-template*, since the template's own header and footer
//! are part of what the engine prefills. [`PromptTemplate`] is that seam:
//! render one user message through the artifact's chat template (thinking
//! off, the way the samples are sent) and encode it. The real
//! implementation is [`ignis_artifact::FrontendSet`]; the tests use a
//! trivial mock, so the generator, the median, the void rule and every
//! refusal are CPU-testable with no artifact and no GPU (ADR 0006).

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::client::{Endpoint, Request};
use crate::time::{unix_now, utc_timestamp};
use crate::trace::RequestClass;

/// Samples per cell, after one warmup (spec 02: "the median of five
/// samples after one warmup").
pub const DEFAULT_SAMPLES: usize = 5;

/// The generation budget a TTFT sample asks for. TTFT is the arrival of
/// the first content delta, so the engine only has to get *started*;
/// anything beyond a couple of tokens is time spent not measuring.
pub const DEFAULT_MAX_TOKENS: u32 = 8;

// ── the template seam ────────────────────────────────────────────────────

/// Renders one user message the way a sample is sent and encodes it: the
/// exact token sequence the engine will prefill.
///
/// A seam (like [`crate::oracle::Tokenize`]) so prompt generation is
/// unit-testable without a `.ninfer` artifact. The production
/// implementation is on [`ignis_artifact::FrontendSet`] below: the
/// artifact's own chat template with thinking disabled, then the
/// artifact's own tokenizer — which is what makes a cell's claimed length
/// the length the engine actually sees.
pub trait PromptTemplate: Send + Sync {
    /// The post-template token ids for a single user message carrying
    /// `content`. A human-readable error on failure (a template that
    /// raises is a failed cell, not a panic).
    fn encode_user_message(&self, content: &str) -> Result<Vec<u32>, String>;

    /// The text a run of pre-tokenized ids decodes to — the inverse of
    /// [`encode_user_message`]'s inner tokenization. The corpus path
    /// detokenizes a window of ids into the prompt text the engine then
    /// receives (and re-tokenizes with the same tokenizer).
    fn decode(&self, ids: &[u32]) -> Result<String, String>;

    /// The ids of `text` with no chat template around it (GitHub #947): a
    /// bank of text tokenized into the corpus its prompts are cut from
    /// ([`crate::bank`]). A template that cannot tokenize raw text says so.
    fn encode_text(&self, text: &str) -> Result<Vec<u32>, String> {
        let _ = text;
        Err("this template cannot tokenize raw text".to_string())
    }

    /// The model's terminal token, when the artifact exposes it. Long-lived
    /// measurement lanes suppress this token until their window closes.
    fn eos_token_ids(&self) -> Vec<u32> {
        Vec::new()
    }

    /// The post-template token ids for a single user message carrying
    /// `content` and then `image` (PNG bytes) — the placeholder expanded
    /// into the image's vision tokens, which is what an engine counts in
    /// `usage.prompt_tokens` (GitHub #181). A template that cannot render
    /// images says so, and an image cell over it fails.
    fn encode_user_message_with_image(&self, content: &str, image: &[u8]) -> Result<Vec<u32>, String> {
        let _ = (content, image);
        Err("this template cannot render an image".to_string())
    }
}

impl PromptTemplate for ignis_artifact::FrontendSet {
    fn encode_user_message(&self, content: &str) -> Result<Vec<u32>, String> {
        let messages = [ignis_artifact::ChatMessage::text(
            ignis_artifact::Role::User,
            content.to_string(),
        )];
        // `enable_thinking: false` matches what the samples send, so the
        // count a cell claims is the count the engine prefills.
        let prompt = self
            .chat_template()
            .render_with_thinking(&messages, false, None)
            .map_err(|e| format!("render the chat template: {e}"))?;
        self.tokenizer()
            .encode(&prompt)
            .map_err(|e| format!("tokenize the rendered prompt: {e}"))
    }

    fn decode(&self, ids: &[u32]) -> Result<String, String> {
        self.tokenizer()
            .decode(ids)
            .map_err(|e| format!("detokenize the corpus window: {e}"))
    }

    fn eos_token_ids(&self) -> Vec<u32> {
        eos_token_ids_from_generation_config(self.generation_config())
    }

    fn encode_user_message_with_image(&self, content: &str, image: &[u8]) -> Result<Vec<u32>, String> {
        use ignis_artifact::{ChatMessage, ChatRenderOptions, ContentPart, MessageContent, Role};
        let processor = self
            .vision_processor()
            .map_err(|e| format!("the artifact's vision processor: {e}"))?;
        // The order `client::request_body` sends: the text part, then the image.
        let messages = [ChatMessage {
            role: Role::User,
            content: MessageContent::Parts(vec![
                ContentPart::Text(content.to_string()),
                ContentPart::Image { url: None },
            ]),
            tool_calls: Vec::new(),
            reasoning_content: None,
        }];
        let options = ChatRenderOptions { enable_thinking: false, ..Default::default() };
        self.prepare_prompt(&processor, &messages, &[image], options, None)
            .map(|prepared| prepared.token_ids)
            .map_err(|e| format!("prepare the image prompt: {e}"))
    }
}

/// The `eos_token_id` entry of a HuggingFace `generation_config.json`, which
/// is a single id in some artifacts and a list in others.
///
/// Returns empty for anything else — a missing entry, unparseable JSON, an
/// id that is not a `u32`. Empty is not an error here: it means this
/// artifact tells us no terminal token, so a measurement lane cannot ask an
/// endpoint to suppress one. A caller that needs the lane to outlive EOS
/// must check the lane's token count rather than trust the request.
fn eos_token_ids_from_generation_config(bytes: &[u8]) -> Vec<u32> {
    let Ok(config) = serde_json::from_slice::<serde_json::Value>(bytes) else {
        return Vec::new();
    };
    match config.get("eos_token_id") {
        Some(serde_json::Value::Number(id)) => id
            .as_u64()
            .and_then(|id| u32::try_from(id).ok())
            .into_iter()
            .collect(),
        Some(serde_json::Value::Array(ids)) => ids
            .iter()
            .filter_map(|id| id.as_u64().and_then(|id| u32::try_from(id).ok()))
            .collect(),
        _ => Vec::new(),
    }
}

// ── deterministic prompts of an exact length ─────────────────────────────

/// The generator's word pool. Ordinary lowercase words: nothing here
/// should tokenize into anything exotic, and the pool is fixed so a seed
/// reproduces a prompt exactly.
const VOCAB: &[&str] = &[
    "system", "buffer", "kernel", "matrix", "window", "thread", "packet", "vector", "record",
    "handle", "stream", "socket", "module", "branch", "cursor", "device", "logging", "session",
    "target", "column", "bucket", "anchor", "digest", "marker", "region", "signal", "policy",
    "latency", "context", "message", "counter", "adapter",
];

/// The single-token filler the generator lands the last few tokens with.
/// A short common word preceded by a space is one BPE token in every
/// tokenizer this project meets; the generator re-measures after every
/// append regardless, so a tokenizer where it is not simply fails the cell
/// with a clear message instead of silently missing the target.
const FILLER: &str = "a";

/// The first character of sample `index`'s prompt content. Distinct first
/// characters are what make the samples differ **from the first content
/// token**: whatever token the tokenizer forms there, two samples' tokens
/// cannot be equal if their first characters differ.
fn nonce(index: usize) -> String {
    const ALPHABET: &[u8] = b"abcdefghijklmnopqrstuvwxyz";
    let letter = ALPHABET[index % ALPHABET.len()] as char;
    format!("{letter}{index:03}")
}

/// A tiny deterministic PRNG (an LCG): the same seed yields the same
/// prompt, so a recorded cell can be reproduced exactly.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

/// Generate a prompt whose **post-template** token count is exactly
/// `target_tokens`, beginning with `nonce`.
///
/// Grow with pseudorandom words until the target is reached or passed, drop
/// back under it, then land on it with single-token filler — re-measuring
/// through `template` at every step, so the count is what the tokenizer
/// says rather than what an estimate hoped.
pub fn generate_prompt(
    template: &dyn PromptTemplate,
    target_tokens: usize,
    nonce: &str,
    seed: u64,
) -> Result<String, String> {
    generate_prompt_with_suffix(template, target_tokens, nonce, seed, "")
}

/// [`generate_prompt`], ending with `suffix`: `target_tokens` counts the
/// whole message, the suffix included.
pub(crate) fn generate_prompt_with_suffix(
    template: &dyn PromptTemplate,
    target_tokens: usize,
    nonce: &str,
    seed: u64,
    suffix: &str,
) -> Result<String, String> {
    let mut rng = Lcg(seed);
    let mut words: Vec<String> = vec![nonce.to_string()];
    let content = |words: &[String]| {
        let body = words.join(" ");
        if suffix.is_empty() {
            body
        } else {
            format!("{body} {suffix}")
        }
    };
    let mut count = template.encode_user_message(&content(&words))?.len();
    if count > target_tokens {
        return Err(format!(
            "the chat template's own overhead is {count} tokens: a {target_tokens}-token cell is \
             not reachable"
        ));
    }
    // Grow to the first word count whose count reaches the target. Each word
    // is at least one token, so this terminates. The word sequence does not
    // depend on the counts (the PRNG is only drawn here), so the first
    // crossing is found by doubling and then bisecting the number of words
    // over full encodes -- O(log n) of them where a per-word walk is O(n),
    // and an encode of a 131,072-token prompt is ~0.5 s. This relies on the
    // count being monotone in the word count, which holds for a tokenizer
    // that splits at the space before each appended word; the drop and land
    // steps below are the exact per-word walk either way.
    if count < target_tokens {
        let word_at = |extra: usize, rng: &mut Lcg, pool: &mut Vec<String>| {
            while pool.len() < extra {
                pool.push(VOCAB[(rng.next() as usize) % VOCAB.len()].to_string());
            }
        };
        let mut pool: Vec<String> = Vec::new();
        let mut measure = |extra: usize, rng: &mut Lcg| -> Result<usize, String> {
            word_at(extra, rng, &mut pool);
            let mut candidate = vec![nonce.to_string()];
            candidate.extend(pool[..extra].iter().cloned());
            Ok(template.encode_user_message(&content(&candidate))?.len())
        };
        // `lo` words are under the target, `hi` reach it.
        let mut lo = 0usize;
        let mut hi = 1usize;
        let mut hi_count = measure(hi, &mut rng)?;
        while hi_count < target_tokens {
            lo = hi;
            hi *= 2;
            hi_count = measure(hi, &mut rng)?;
        }
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            let mid_count = measure(mid, &mut rng)?;
            if mid_count >= target_tokens {
                hi = mid;
                hi_count = mid_count;
            } else {
                lo = mid;
            }
        }
        words.extend(pool[..hi].iter().cloned());
        count = hi_count;
    }
    // Drop back under (the last word may have overshot by several tokens).
    while count > target_tokens && words.len() > 1 {
        words.pop();
        count = template.encode_user_message(&content(&words))?.len();
    }
    // Land exactly, one filler token at a time.
    while count < target_tokens {
        words.push(FILLER.to_string());
        let grown = template.encode_user_message(&content(&words))?.len();
        if grown > target_tokens {
            return Err(format!(
                "cannot land on {target_tokens} tokens: appending `{FILLER}` moved the count from \
                 {count} to {grown}"
            ));
        }
        if grown == count {
            return Err(format!(
                "cannot land on {target_tokens} tokens: appending `{FILLER}` did not change the \
                 count ({count})"
            ));
        }
        count = grown;
    }
    Ok(content(&words))
}

/// A cell's prompts: one per sample, plus the warmup's, each exactly
/// `target_tokens` post-template tokens and each diverging from the others
/// at the first content token.
#[derive(Debug, Clone)]
pub struct PromptSet {
    /// `[0]` is the warmup's prompt; `[1..]` are the samples', in order.
    pub prompts: Vec<String>,
    /// The post-template token ids of each prompt, same order.
    pub tokens: Vec<Vec<u32>>,
}

/// Generate `count` prompts of exactly `target_tokens` post-template
/// tokens (the warmup's first), and **prove** they are distinct where it
/// matters before any of them is sent.
///
/// The proof has three parts, and a cell that fails any of them is a
/// failed cell, not a measured one:
///
/// 1. every prompt hits the claimed length exactly;
/// 2. every pair diverges, and every pair diverges at the *same* index —
///    so all the prompts share one prefix and then part ways at once,
///    rather than some pair sharing content the others do not;
/// 3. that shared prefix is shorter than the template's own overhead, so
///    it cannot contain a content token. A shared header is unavoidable
///    (it *is* the template); a shared content token is exactly the
///    partial prefix hit this instrument exists to rule out.
pub fn generate_cell_prompts(
    template: &dyn PromptTemplate,
    target_tokens: usize,
    count: usize,
) -> Result<PromptSet, String> {
    generate_cell_prompts_with_suffix(template, target_tokens, count, "")
}

/// [`generate_cell_prompts`] with a fixed instruction appended to every
/// prompt. The suffix is part of the measured token budget: each prompt
/// still lands on `target_tokens` exactly, so a cell keeps its claimed
/// length. An empty suffix is exactly [`generate_cell_prompts`].
pub fn generate_cell_prompts_with_suffix(
    template: &dyn PromptTemplate,
    target_tokens: usize,
    count: usize,
    suffix: &str,
) -> Result<PromptSet, String> {
    generate_numbered_prompts(template, target_tokens, suffix, Numbering::alone(count))
}

/// One of a run's prompt sets, as [`generate_run_prompts`] is asked for it:
/// `count` prompts of exactly `target_tokens` post-template tokens, each
/// ending with `suffix` (empty: none), named `label` in a refusal.
#[derive(Debug, Clone, Copy)]
pub struct PromptSetSpec<'a> {
    pub label: &'a str,
    pub count: usize,
    pub target_tokens: usize,
    pub suffix: &'a str,
}

/// Generate the prompt sets one run sends to one engine, in the order it
/// sends them, cut from `corpus` when one is given and grown by the filler
/// generator otherwise (GitHub #426). Each set is what
/// [`generate_cell_prompts_with_suffix`] (or, from a corpus,
/// `cut_corpus_prompts`) generates for it, proof included, or that set's own
/// error.
///
/// What a set proves of its own prompts holds across a run only when no two
/// sets draw the same prompt: a set that numbered its prompts from 0 again
/// sent the first content of an earlier set's prompt 0, and an engine with
/// prompt reuse served it warm. So the prompts are numbered across the run,
/// each set from where the previous one ended, and every prompt starts with
/// its own nonce (or corpus offset); then the run is proven
/// (`RunNumbering::prove`) and refused, naming two prompts, where it does
/// not hold.
pub fn generate_run_prompts<const N: usize>(
    template: &dyn PromptTemplate,
    corpus: Option<&[u32]>,
    sets: [PromptSetSpec<'_>; N],
) -> Result<[Result<PromptSet, String>; N], String> {
    let generated = generate_run_prompt_sets(template, corpus, &sets)?;
    Ok(<[_; N]>::try_from(generated).unwrap_or_else(|_| unreachable!("one result per set")))
}

/// [`generate_run_prompts`] for a number of sets known at run time (a `g5`
/// run's `--depths`): one result per set, in order.
pub fn generate_run_prompt_sets(
    template: &dyn PromptTemplate,
    corpus: Option<&[u32]>,
    sets: &[PromptSetSpec<'_>],
) -> Result<Vec<Result<PromptSet, String>>, String> {
    let mut run = RunNumbering::of(sets.iter().map(|set| set.count).sum());
    let generated = sets.iter().map(|set| run.generate(template, corpus, set)).collect();
    run.prove(template)?;
    Ok(generated)
}

/// A run's prompt numbering (GitHub #426), as its sets are generated in the
/// order they are sent: the number its next prompt takes, and every prompt
/// generated so far, named as a refusal names it, which a corpus window must
/// not start with and which the run's proof compares.
struct RunNumbering {
    /// The prompts the run cuts its corpus windows for.
    total: usize,
    next: usize,
    /// Every prompt generated so far, in order, and its name.
    prompts: Vec<Vec<u32>>,
    names: Vec<String>,
}

impl RunNumbering {
    fn of(total: usize) -> Self {
        Self { total, next: 0, prompts: Vec::with_capacity(total), names: Vec::with_capacity(total) }
    }

    /// The numbering of the run's next `count` prompts.
    fn take(&mut self, count: usize) -> Numbering {
        let numbering = Numbering { first: self.next, count, total: self.total };
        self.next += count;
        numbering
    }

    /// Generate `set` as the run's next prompts, cut from `corpus` when one
    /// is given and grown by the filler generator otherwise.
    fn generate(
        &mut self,
        template: &dyn PromptTemplate,
        corpus: Option<&[u32]>,
        set: &PromptSetSpec<'_>,
    ) -> Result<PromptSet, String> {
        let numbering = self.take(set.count);
        let generated = match corpus {
            Some(ids) => cut_corpus_prompts(template, ids, set.target_tokens, set.suffix, numbering, &self.prompts),
            None => generate_numbered_prompts(template, set.target_tokens, set.suffix, numbering),
        };
        if let Ok(generated) = &generated {
            self.record(set.label, &generated.tokens);
        }
        generated
    }

    /// Generate the multimodal cell's prompts, `spec`'s warmup and samples,
    /// as the run's next.
    fn generate_image(&mut self, template: &dyn PromptTemplate, spec: &ImageCellSpec) -> Result<ImagePromptSet, String> {
        let numbering = self.take(spec.samples + 1);
        let generated = generate_numbered_image_prompts(template, &spec.png, &spec.question, numbering);
        if let Ok(generated) = &generated {
            self.record("image cell", &generated.tokens);
        }
        generated
    }

    fn record(&mut self, label: &str, tokens: &[Vec<u32>]) {
        for (index, ids) in tokens.iter().enumerate() {
            self.names.push(format!("{label} prompt {index}"));
            self.prompts.push(ids.clone());
        }
    }

    /// The run's divergence proof ([`prove_run_divergence`]) over every
    /// prompt it generated.
    fn prove(&self, template: &dyn PromptTemplate) -> Result<(), String> {
        let prompts: Vec<(&str, &[u32])> =
            self.names.iter().map(String::as_str).zip(self.prompts.iter().map(Vec::as_slice)).collect();
        prove_run_divergence(&prompts, template.encode_user_message("")?.len())
    }
}

/// A KV page in tokens (GLOSSARY: KV page), 64 on both engines: prompt
/// reuse serves whole pages, so two prompts that share less than one share
/// nothing it can serve but a prompt checkpoint.
const KV_PAGE_TOKENS: usize = 64;

/// The divergence proof across a run's prompts (GitHub #426), each named as
/// a refusal names it: no two prompts of the run share more leading tokens
/// than the chat template's own `overhead`, nor a whole [`KV_PAGE_TOKENS`]
/// page of them, so prompt reuse has nothing of one to serve another from.
/// A set's own proof ([`prove_divergence`]) holds within it, and cannot see
/// the others.
fn prove_run_divergence(prompts: &[(&str, &[u32])], overhead: usize) -> Result<(), String> {
    for (i, (a, a_ids)) in prompts.iter().enumerate() {
        for (b, b_ids) in &prompts[i + 1..] {
            let shared = common_prefix_len(a_ids, b_ids);
            if shared > overhead {
                return Err(format!(
                    "{a} and {b} share {shared} leading tokens, more than the chat template's \
                     {overhead}: they share content, which prompt reuse can serve one of them from"
                ));
            }
            if shared >= KV_PAGE_TOKENS {
                return Err(format!(
                    "{a} and {b} share {shared} leading tokens of the chat template's own, a whole \
                     {KV_PAGE_TOKENS}-token KV page, which prompt reuse can serve every prompt after \
                     the first"
                ));
            }
        }
    }
    Ok(())
}

/// Where one set's prompts sit among the prompts of its run: the run's
/// prompts `first..first + count`, and `total`, the prompts its corpus
/// windows are spread over.
#[derive(Debug, Clone, Copy)]
struct Numbering {
    first: usize,
    count: usize,
    total: usize,
}

impl Numbering {
    /// A set that is its whole run: prompts `0..count`.
    fn alone(count: usize) -> Self {
        Self { first: 0, count, total: count }
    }
}

/// [`generate_cell_prompts_with_suffix`] for a set numbered as `numbering`
/// says.
fn generate_numbered_prompts(
    template: &dyn PromptTemplate,
    target_tokens: usize,
    suffix: &str,
    numbering: Numbering,
) -> Result<PromptSet, String> {
    let count = numbering.count;
    if count == 0 {
        return Err("a cell needs at least one prompt".to_string());
    }
    let mut prompts = Vec::with_capacity(count);
    let mut tokens = Vec::with_capacity(count);
    for index in 0..count {
        let number = numbering.first + index;
        let prompt = generate_prompt_with_suffix(
            template,
            target_tokens,
            &nonce(number),
            0x9E3779B97F4A7C15 ^ (number as u64).wrapping_mul(0x100000001B3),
            suffix,
        )?;
        let ids = template.encode_user_message(&prompt)?;
        if ids.len() != target_tokens {
            return Err(format!(
                "prompt {index} came out {} tokens, not the {target_tokens} the cell claims",
                ids.len()
            ));
        }
        prompts.push(prompt);
        tokens.push(ids);
    }
    // The template's own overhead, as an upper bound on how much two
    // samples may legitimately share.
    let overhead = template.encode_user_message("")?.len();
    prove_divergence(&tokens, overhead)?;
    Ok(PromptSet { prompts, tokens })
}

/// The number of leading elements `a` and `b` have in common.
pub(crate) fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// The distinctness proof over a cell's prompts (shared by every prompt
/// generator, so the corpus path and the filler path prove the same
/// thing before any prompt is sent):
///
/// * every pair diverges, and
/// * every pair diverges at the *same* index, and
/// * that shared prefix is no longer than `overhead` — the template's own
///   tokens — so it cannot contain a content token (a shared header is
///   unavoidable; a shared content token is the partial prefix hit this
///   instrument exists to rule out).
fn prove_divergence(tokens: &[Vec<u32>], overhead: usize) -> Result<(), String> {
    let mut divergence: Option<usize> = None;
    for i in 0..tokens.len() {
        for j in (i + 1)..tokens.len() {
            let d = common_prefix_len(&tokens[i], &tokens[j]);
            if d == tokens[i].len() {
                return Err(format!("prompts {i} and {j} are identical"));
            }
            match divergence {
                None => divergence = Some(d),
                Some(expected) if expected != d => {
                    return Err(format!(
                        "prompts {i} and {j} share {d} leading tokens, but another pair shares \
                         {expected}: the samples do not all diverge at the same token"
                    ));
                }
                Some(_) => {}
            }
        }
    }
    if let Some(d) = divergence {
        if d > overhead {
            return Err(format!(
                "the samples share {d} leading tokens but the chat template's overhead is only \
                 {overhead}: they share content, so a partial prefix hit is possible"
            ));
        }
    }
    Ok(())
}

// ── the multimodal cell (GitHub #181) ────────────────────────────────────

/// The question the multimodal cell asks when the operator names none.
pub const DEFAULT_IMAGE_QUESTION: &str = "Describe what this screenshot shows in one sentence.";

/// The multimodal cell: time to first token of one fixed image plus a short
/// question — an error detector for the whole vision path (acquisition,
/// preprocessing, the encode and the image's prefill), not a gate.
///
/// Every prompt, the warmup's included, is cold in *everything* an engine
/// could cache: its text part starts with its own nonce, like a text cell's,
/// and its image is the operator's with one pixel changed ([`sample_image`]),
/// so neither a prefix cache nor a preprocessing cache keyed by the image's
/// digest (both engines have one) can serve it. The size is untouched, so
/// every sample expands to the same vision tokens.
#[derive(Debug, Clone)]
pub struct ImageCellSpec {
    /// The image, as PNG bytes.
    pub png: Vec<u8>,
    /// The question sent before the image.
    pub question: String,
    /// Samples after the warmup.
    pub samples: usize,
}

/// Which image a multimodal cell measured: what makes two engines' cells
/// comparable, since a prompt length no longer says what was sent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageIdentity {
    /// SHA-256 (hex) of the image as the operator supplied it, before any
    /// sample's pixel was changed.
    pub sha256: String,
    /// The image's width, in pixels.
    pub width: u32,
    /// The image's height, in pixels.
    pub height: u32,
    /// The question every sample asked.
    pub question: String,
}

impl ImageIdentity {
    /// The identity of `png` asked `question`.
    pub fn of(png: &[u8], question: &str) -> Result<Self, String> {
        use sha2::{Digest, Sha256};
        let (width, height, _, _) = decode_png(png)?;
        let sha256 = Sha256::digest(png).iter().map(|b| format!("{b:02x}")).collect();
        Ok(Self { sha256, width, height, question: question.to_string() })
    }
}

/// An 8-bit RGB or RGBA PNG's width, height, colour type and pixels.
fn decode_png(png: &[u8]) -> Result<(u32, u32, png::ColorType, Vec<u8>), String> {
    let decoder = png::Decoder::new(std::io::Cursor::new(png));
    let mut reader = decoder.read_info().map_err(|e| format!("decode the image: {e}"))?;
    let size = reader.output_buffer_size().ok_or("decode the image: the frame is too large")?;
    let mut pixels = vec![0u8; size];
    let info = reader.next_frame(&mut pixels).map_err(|e| format!("decode the image: {e}"))?;
    if info.bit_depth != png::BitDepth::Eight
        || !matches!(info.color_type, png::ColorType::Rgb | png::ColorType::Rgba)
    {
        return Err(format!(
            "the image must be an 8-bit RGB or RGBA PNG, not {:?} at {:?}",
            info.color_type, info.bit_depth
        ));
    }
    pixels.truncate(info.buffer_size());
    Ok((info.width, info.height, info.color_type, pixels))
}

/// `png` with its top-left pixel set to a colour unique to `index`: the same
/// size, so the same vision tokens, but different bytes and a different
/// digest for every index below 65,536.
pub fn sample_image(png: &[u8], index: usize) -> Result<Vec<u8>, String> {
    let (width, height, color_type, mut pixels) = decode_png(png)?;
    pixels[..3].copy_from_slice(&[index as u8, (index >> 8) as u8, 0x5A]);
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, width, height);
        encoder.set_color(color_type);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().map_err(|e| format!("encode the image: {e}"))?;
        writer.write_image_data(&pixels).map_err(|e| format!("encode the image: {e}"))?;
    }
    Ok(out)
}

/// `bytes` as a base64 `data:image/png` URI.
pub fn png_data_uri(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity("data:image/png;base64,".len() + bytes.len().div_ceil(3) * 4);
    out.push_str("data:image/png;base64,");
    for chunk in bytes.chunks(3) {
        let n = chunk.iter().enumerate().fold(0u32, |n, (i, b)| n | (u32::from(*b) << (16 - 8 * i)));
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(ALPHABET[(n >> (18 - 6 * i)) as usize & 63] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// A multimodal cell's prompts: one text part and one image per sample,
/// plus the warmup's, all expanding to the same post-template length.
#[derive(Debug, Clone)]
pub struct ImagePromptSet {
    /// `[0]` is the warmup's text part; `[1..]` are the samples', in order.
    pub prompts: Vec<String>,
    /// Each prompt's image (PNG bytes), same order.
    pub images: Vec<Vec<u8>>,
    /// The post-template length every prompt shares, vision tokens included.
    pub prompt_tokens: u32,
    /// The post-template token ids of each prompt, vision tokens included,
    /// same order.
    pub tokens: Vec<Vec<u32>>,
}

/// Generate `count` multimodal prompts over `png` asking `question` (the
/// warmup's first), and prove before any is sent that they are all the same
/// length and diverge at the first content token, as a text cell's do.
pub fn generate_image_cell_prompts(
    template: &dyn PromptTemplate,
    png: &[u8],
    question: &str,
    count: usize,
) -> Result<ImagePromptSet, String> {
    generate_numbered_image_prompts(template, png, question, Numbering::alone(count))
}

/// [`generate_image_cell_prompts`] for a set numbered as `numbering` says
/// (GitHub #443): each text part starts with its run number's nonce. The
/// image has only to differ from the cell's other images, since no other
/// cell sends one.
fn generate_numbered_image_prompts(
    template: &dyn PromptTemplate,
    png: &[u8],
    question: &str,
    numbering: Numbering,
) -> Result<ImagePromptSet, String> {
    let count = numbering.count;
    if count == 0 {
        return Err("a cell needs at least one prompt".to_string());
    }
    let mut prompts = Vec::with_capacity(count);
    let mut images = Vec::with_capacity(count);
    let mut tokens: Vec<Vec<u32>> = Vec::with_capacity(count);
    for index in 0..count {
        let prompt = format!("{} {question}", nonce(numbering.first + index));
        let image = sample_image(png, index)?;
        let ids = template.encode_user_message_with_image(&prompt, &image)?;
        if let Some(first) = tokens.first() {
            if ids.len() != first.len() {
                return Err(format!(
                    "prompt {index} came out {} tokens where prompt 0 came out {}: the samples \
                     would not measure one length",
                    ids.len(),
                    first.len()
                ));
            }
        }
        prompts.push(prompt);
        images.push(image);
        tokens.push(ids);
    }
    let overhead = template.encode_user_message("")?.len();
    prove_divergence(&tokens, overhead)?;
    Ok(ImagePromptSet { prompts, images, prompt_tokens: tokens[0].len() as u32, tokens })
}

// ── corpus-cut prompts of an exact length (the `--corpus` path) ──────────

/// Load a corpus of pre-tokenized ids: whitespace-separated `u32`s, one
/// window per line or a single long stream (the ninfer `bench_corpus.ids`
/// shape: a tiled rotation of a curated bank, so any rotated window of it
/// is a different, meaningful prompt).
pub fn load_corpus(path: &Path) -> Result<Vec<u32>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("read the corpus {}: {e}", path.display()))?;
    text.split_whitespace()
        .map(|id| {
            id.parse::<u32>().map_err(|_| {
                format!(
                    "the corpus {} has an id that is not a u32: `{id}`",
                    path.display()
                )
            })
        })
        .collect()
}

/// Cut `count` prompts of exactly `target_tokens` **post-template** tokens
/// out of a pre-tokenized corpus: each prompt's content is a rotated
/// window of the bank, detokenized by the template, then landed exactly on
/// the target.
///
/// Where the filler generator grows a prompt word by word (one full
/// re-encode per word — O(n²) at 32K), this path decodes a whole window
/// and searches its *length*: the re-encoded count is monotone in the
/// window length, so a bounded binary search over lengths lands exactly in
/// a handful of full encodes. If no window length lands — the tokenizer's
/// decode/encode round-trip drifts too far — the cell fails with a clear
/// message instead of falling back to the word-growth path or, worse,
/// measuring a length it does not claim.
///
/// A target longer than the bank **tiles** it: the window wraps, so a cell
/// deeper than the corpus repeats it (length fills, content does not grow).
/// A fixed instruction, `suffix`, ends every prompt when it is not empty: the
/// corpus window shortens to absorb it, so the post-template count still
/// lands on `target_tokens` exactly.
///
/// The set is numbered as `numbering` says (GitHub #426): the windows are
/// spread over all the run's prompts, `bank / total` ids apart, and the
/// set's start at its first prompt's, so no two sets cut the same window;
/// and a window that starts with the content of one of the run's `earlier`
/// prompts, or of this set's, is passed over for another. A run's sets are
/// cut through [`generate_run_prompts`].
fn cut_corpus_prompts(
    template: &dyn PromptTemplate,
    corpus: &[u32],
    target_tokens: usize,
    suffix: &str,
    numbering: Numbering,
    earlier: &[Vec<u32>],
) -> Result<PromptSet, String> {
    let count = numbering.count;
    if count == 0 {
        return Err("a cell needs at least one prompt".to_string());
    }
    if corpus.is_empty() {
        return Err("the corpus is empty: no window to cut".to_string());
    }
    // One window per prompt of the run, rotated through the bank:
    // consecutive prompts start `bank/total` ids apart, so their first
    // content tokens differ. A bank tiled from a shorter one, as the
    // reference's is, can align two windows anyway: the later one moves on
    // to the next rotation, and one that no rotation frees is caught by the
    // divergence proofs, which fail the cell or the run — never measure a
    // warm prefix.
    let stride = corpus.len() / numbering.total;
    if stride == 0 {
        return Err(format!(
            "the corpus has only {} ids, fewer than the {} prompts the run needs: the \
             windows would be identical",
            corpus.len(),
            numbering.total
        ));
    }
    let overhead = template.encode_user_message("")?.len();
    if target_tokens <= overhead {
        return Err(format!(
            "the chat template's own overhead is {overhead} tokens: a {target_tokens}-token \
             cell is not reachable"
        ));
    }
    let mut prompts = Vec::with_capacity(count);
    let mut tokens = Vec::with_capacity(count);
    for index in 0..count {
        let number = numbering.first + index;
        let offset = ((number as u64) * (stride as u64)) % corpus.len() as u64;
        let fresh = |window: &[u32]| {
            earlier.iter().chain(&tokens).all(|prompt| common_prefix_len(window, prompt) <= overhead)
        };
        let (prompt, ids) =
            land_corpus_window(template, corpus, offset as usize, target_tokens, suffix, &fresh)?;
        prompts.push(prompt);
        tokens.push(ids);
    }
    prove_divergence(&tokens, overhead)?;
    Ok(PromptSet { prompts, tokens })
}

/// Detokenize one corpus window starting at `offset` (wrapping) and land
/// it on `target_tokens` post-template tokens, returning the prompt text
/// and its post-template ids.
///
/// A real tokenizer's decode/encode round-trip drifts by a few tokens
/// (a handful of ids re-encode to two at 32K), so the exact landing may
/// sit a few ids short of the binary search's position, or be skipped
/// entirely by a double step. Each rotation of the window start (the
/// window content rotates through the bank) changes which ids fall in it,
/// so a rotation that skips the target can land where another skips.
/// After a bounded number of rotations the cell is refused, not drifted.
///
/// A landing whose ids are not `fresh` (another prompt of the run starts
/// with its content, GitHub #426) is passed over for the next rotation's,
/// and returned only when no rotation lands a fresh one, for the
/// divergence proofs to refuse.
fn land_corpus_window(
    template: &dyn PromptTemplate,
    corpus: &[u32],
    offset: usize,
    target_tokens: usize,
    suffix: &str,
    fresh: &dyn Fn(&[u32]) -> bool,
) -> Result<(String, Vec<u32>), String> {
    // A few candidate lengths around the search position (the round-trip
    // drift is a handful of tokens even at 32K), and a few window
    // rotations to try before refusing: each rotation is a different
    // rotation of the bank, and the drift shifts with it.
    const SCAN_RADIUS: usize = 64;
    const ROTATIONS: usize = 8;
    let len = corpus.len();
    let mut last: (usize, usize, usize) = (1, 0, 0); // (lo, under, over)
    let mut stale = None;
    'rotations: for rotation in 0..ROTATIONS {
        let off = (offset + rotation) % len;
        // Decode the `n`-id window at `off` (wrapping) to prompt text.
        let cut = |n: usize| -> Result<(Vec<u32>, String), String> {
            let ids: Vec<u32> = (0..n).map(|k| corpus[(off + k) % len]).collect();
            let body = template.decode(&ids)?;
            let text = if suffix.is_empty() {
                body
            } else {
                format!("{body} {suffix}")
            };
            Ok((ids, text))
        };
        // The post-template token count of the `n`-id window: decode, then
        // encode exactly what the engine will see.
        let actual = |n: usize| -> Result<usize, String> {
            let (_, text) = cut(n)?;
            Ok(template.encode_user_message(&text)?.len())
        };
        // The re-encoded count of a window is monotone non-decreasing in
        // the window length (each decoded id is at least one re-encoded
        // token, usually exactly one), so the largest length whose count
        // does not pass the target bounds every exact landing from above.
        // The upper bound is the target: a window longer than
        // `target_tokens` ids cannot land on `target_tokens` post-template
        // tokens. A window longer than the corpus tiles it (#159: G5 cuts
        // 196K from a 65,536-id bank, whose manifest says repetition fills
        // length only).
        let mut hi = target_tokens;
        let mut lo = 1usize;
        while lo < hi {
            let mid = lo + (hi - lo + 1) / 2;
            if actual(mid)? <= target_tokens {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        // The exact landing (if this rotation has one) is at or under
        // `lo`; scan a bounded neighborhood, since the drift pushes it a
        // few ids below the search position (and a double step can skip
        // it entirely).
        for n in lo.saturating_sub(SCAN_RADIUS).max(1)..=lo {
            if actual(n)? == target_tokens {
                let (_, text) = cut(n)?;
                let tokens = template.encode_user_message(&text)?;
                if fresh(&tokens) {
                    return Ok((text, tokens));
                }
                stale.get_or_insert((text, tokens));
                continue 'rotations;
            }
        }
        last = (lo, actual(lo)?, actual(lo + 1)?);
    }
    if let Some(landing) = stale {
        return Ok(landing);
    }
    // Every bounded rotation missed: refuse the cell rather than measure
    // a length the engine will not compute (the word-growth fallback is
    // the O(n²) this path exists to avoid).
    let (lo, under, over) = last;
    Err(format!(
        "cannot land on {target_tokens} tokens from a corpus window: {ROTATIONS} rotations \
         searched; the {lo}-id cut re-encodes to {under} tokens and the {next}-id cut to \
         {over} — the tokenizer's decode/encode drift is beyond what a bounded search \
         absorbs; drop --corpus to use the filler generator instead",
        next = lo + 1
    ))
}

// ── the record ───────────────────────────────────────────────────────────

/// One measured sample: its time to first token, and the evidence that it
/// was a cold prefix.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sample {
    /// The sample's index within its cell (0-based; the warmup is not a
    /// sample).
    pub index: usize,
    /// Time to first token, in ms: the arrival of the first content delta.
    pub ttft_ms: f64,
    /// The engine's own computed-prefill-token count for this sample
    /// (reported prompt tokens minus whatever it served from a cache), or
    /// `None` when the engine reported no usage at all.
    pub computed_prefill_tokens: Option<u32>,
    /// True when this sample cannot be used: its prefix was not provably
    /// cold, or the request failed. A void sample fails its cell, and the
    /// gate check refuses a verdict over it.
    pub void: bool,
    /// Why the sample is void (absent when it is not).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub void_reason: Option<String>,
}

/// One measured cell: a prompt length, its samples, and their median.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Cell {
    /// The cell's prompt length, in post-template tokens.
    pub prompt_tokens: u32,
    /// The warmup's TTFT, in ms. Recorded for diagnostics and never part
    /// of the statistic — its own prompt is distinct too, so the warmup
    /// cannot populate a prefix the samples then reuse.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warmup_ttft_ms: Option<f64>,
    /// Every sample, in order.
    pub samples: Vec<Sample>,
    /// The cell's statistic: the median of `samples`' TTFTs, or `None`
    /// when the cell has no samples at all.
    pub median_ttft_ms: Option<f64>,
    /// Set when the cell failed before it could be measured (prompt
    /// generation, or the warmup request).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// The image every prompt of this cell carries, for the multimodal cell
    /// (GitHub #181); absent for a text cell. Its `prompt_tokens` then count
    /// the image's vision tokens too.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image: Option<ImageIdentity>,
}

impl Cell {
    /// True when every sample in this cell was provably cold — the
    /// property a gate verdict may be computed over.
    pub fn all_cold(&self) -> bool {
        self.error.is_none() && !self.samples.is_empty() && self.samples.iter().all(|s| !s.void)
    }

    /// The samples that are not usable, with their reasons.
    pub fn void_samples(&self) -> Vec<&Sample> {
        self.samples.iter().filter(|s| s.void).collect()
    }
}

/// A TTFT record: what one engine measured, on which cells, in which
/// session.
///
/// The session identifier is what makes a comparison of two records
/// checkable: two records carrying the same session were produced in the
/// same measurement session, on the same machine, by the same operator
/// run. The gate check refuses to compare records that do not.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Record {
    /// The measurement session both engines' records must share.
    pub session: String,
    /// Which engine this is ("ignis", "reference", ...).
    pub label: String,
    /// The endpoint measured.
    pub endpoint: String,
    /// The engine's own identity: the model id it reports at
    /// `GET /v1/models`.
    pub engine: String,
    /// The artifact this engine was serving, as the operator named it.
    pub artifact: String,
    /// The profile the engine was running in (the reference's production
    /// profile, ignis's configured shape) — recorded because the gate
    /// compares engines *as run*, not as they might be configured.
    pub profile: String,
    /// When the record was made (UTC, RFC 3339 seconds).
    pub date: String,
    /// The generation budget every sample asked for.
    pub max_tokens: u32,
    /// The measured cells, in the order they were measured.
    pub cells: Vec<Cell>,
}

impl Record {
    /// This record's cell at `prompt_tokens`, if it has one.
    pub fn cell(&self, prompt_tokens: u32) -> Option<&Cell> {
        self.cells.iter().find(|c| c.prompt_tokens == prompt_tokens)
    }

    /// Serialize to pretty JSON (the on-disk record format).
    pub fn to_json(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self).map_err(|e| format!("serialize the record: {e}"))
    }

    /// Parse a record from JSON.
    pub fn from_json(text: &str) -> Result<Self, String> {
        serde_json::from_str(text).map_err(|e| format!("parse the record: {e}"))
    }

    /// Write the record to `path` as pretty JSON.
    pub fn write(&self, path: &Path) -> Result<(), String> {
        std::fs::write(path, self.to_json()?).map_err(|e| format!("write {}: {e}", path.display()))
    }

    /// Read a record previously written by [`Record::write`].
    pub fn read(path: &Path) -> Result<Self, String> {
        let text =
            std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::from_json(&text)
    }

    /// A one-line-per-cell rendering for the terminal.
    pub fn render(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "ttft record  session={}  label={}  engine={}  profile={}\n",
            self.session, self.label, self.engine, self.profile
        ));
        out.push_str(&format!(
            "  endpoint={}  artifact={}  date={}\n",
            self.endpoint, self.artifact, self.date
        ));
        for cell in &self.cells {
            if let Some(image) = &cell.image {
                out.push_str(&format!(
                    "  image {}x{} sha256 {}  question {:?}\n",
                    image.width, image.height, image.sha256, image.question
                ));
            }
            match (&cell.error, cell.median_ttft_ms) {
                (Some(err), _) => {
                    out.push_str(&format!("  {:>7} tokens  FAILED: {err}\n", cell.prompt_tokens));
                }
                (None, Some(median)) => {
                    let voids = cell.void_samples().len();
                    out.push_str(&format!(
                        "  {:>7} tokens  median {median:>9.1} ms  over {} samples{}\n",
                        cell.prompt_tokens,
                        cell.samples.len(),
                        if voids == 0 {
                            "  (all cold)".to_string()
                        } else {
                            format!("  ({voids} VOID)")
                        },
                    ));
                    for sample in cell.void_samples() {
                        out.push_str(&format!(
                            "            sample {}: void — {}\n",
                            sample.index,
                            sample.void_reason.as_deref().unwrap_or("(no reason)"),
                        ));
                    }
                }
                (None, None) => {
                    out.push_str(&format!("  {:>7} tokens  no samples\n", cell.prompt_tokens));
                }
            }
        }
        out
    }
}

/// The median of `values` (the mean of the two middle values when the
/// count is even). `None` for an empty slice.
pub fn median(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = sorted.len() / 2;
    Some(if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        (sorted[mid - 1] + sorted[mid]) / 2.0
    })
}

/// One engine's records from independent launches, pooled into one record
/// of the same shape: every cell's samples from every launch, numbered
/// across them, and the median taken over all of them, so [`crate::g2`]
/// compares the pooled result and not one launch against another (the
/// crate's measuring rule: a launch picks its own throughput band).
///
/// Refused: fewer than two launches; a launch that is itself a pooled record
/// (its profile ends with the mark this function writes, "(pooled over N
/// launches)"); launches that differ in session, label, engine, artifact,
/// profile or `max_tokens` (each engine as it is served, asked the same
/// request shape), or that did not measure the same cells in the same order;
/// two launches with the same `date`, which is one record given twice: a
/// record is stamped to the second when its run ends, and two independent
/// launches, the server stopped and started between them, never end in the
/// same second (the date and not the samples: the date is the one field the
/// run stamps on its record alone, while samples are measurements, which
/// this function does not judge); a launch with a failed
/// cell. A void sample is carried as it is, so the comparison still refuses
/// it.
pub fn pool_launches(launches: &[Record]) -> Result<Record, String> {
    if launches.len() < 2 {
        return Err(format!(
            "{} launch given: a pooled record takes at least two independent launches of the \
             engine, the server stopped and started again between them",
            launches.len()
        ));
    }
    for (number, launch) in launches.iter().enumerate() {
        if is_pooled(&launch.profile) {
            return Err(format!(
                "launch {}: its profile is {:?}, a pooled record: a pooled record takes the \
                 launches themselves, not a record already pooled from them",
                number + 1,
                launch.profile
            ));
        }
    }
    let first = &launches[0];
    for (number, launch) in launches.iter().enumerate().skip(1) {
        for (field, theirs, ours) in [
            ("session", &launch.session, &first.session),
            ("label", &launch.label, &first.label),
            ("engine", &launch.engine, &first.engine),
            ("artifact", &launch.artifact, &first.artifact),
            ("profile", &launch.profile, &first.profile),
        ] {
            if theirs != ours {
                return Err(format!(
                    "launch {}: its {field} is {theirs:?} and the first launch's is {ours:?}: a \
                     pooled record is one engine's launches in one session, served and asked alike",
                    number + 1
                ));
            }
        }
        if launch.max_tokens != first.max_tokens {
            return Err(format!(
                "launch {}: its max_tokens is {} and the first launch's is {}: a pooled record is \
                 one engine's launches in one session, served and asked alike",
                number + 1,
                launch.max_tokens,
                first.max_tokens
            ));
        }
        if let Some(earlier) = launches[..number].iter().position(|other| other.date == launch.date) {
            return Err(format!(
                "launch {}: its date is {:?}, as is launch {}'s: the same record given twice, and \
                 a pooled record takes independent launches",
                number + 1,
                launch.date,
                earlier + 1
            ));
        }
        // A cell is named by its length and, for an image cell, its image.
        let names = |record: &Record| -> Vec<(u32, Option<ImageIdentity>)> {
            record.cells.iter().map(|cell| (cell.prompt_tokens, cell.image.clone())).collect()
        };
        if names(launch) != names(first) {
            return Err(format!(
                "launch {}: its cells are not the first launch's: every launch measures the same \
                 cells, in the same order",
                number + 1
            ));
        }
    }
    for (number, launch) in launches.iter().enumerate() {
        for cell in &launch.cells {
            if let Some(error) = &cell.error {
                return Err(format!(
                    "launch {}: cell {} failed and was never measured: {error}",
                    number + 1,
                    cell.prompt_tokens
                ));
            }
        }
    }
    let mut pooled = first.clone();
    for (index, cell) in pooled.cells.iter_mut().enumerate() {
        cell.samples = launches
            .iter()
            .flat_map(|launch| launch.cells[index].samples.iter().cloned())
            .enumerate()
            .map(|(index, sample)| Sample { index, ..sample })
            .collect();
        let ttfts: Vec<f64> = cell.samples.iter().map(|s| s.ttft_ms).collect();
        cell.median_ttft_ms = median(&ttfts);
    }
    pooled.profile = format!("{}{}", first.profile, pooled_mark(launches.len()));
    Ok(pooled)
}

/// The mark [`pool_launches`] ends a pooled record's profile with.
fn pooled_mark(launches: usize) -> String {
    format!(" (pooled over {launches} launches)")
}

/// Whether `profile` ends with [`pooled_mark`] for some number of launches:
/// the mark itself, not the words "pooled over" anywhere in a profile.
fn is_pooled(profile: &str) -> bool {
    profile
        .strip_suffix(" launches)")
        .and_then(|rest| rest.rsplit_once(" (pooled over "))
        .is_some_and(|(_, count)| count.parse::<usize>().is_ok())
}

// ── measuring ────────────────────────────────────────────────────────────

/// One cell to measure: a prompt length and how many samples to take.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CellSpec {
    /// The prompt length in post-template tokens.
    pub prompt_tokens: u32,
    /// Samples after the warmup.
    pub samples: usize,
}

/// What a `ttft` run measures and how the record identifies it.
#[derive(Debug, Clone)]
pub struct TtftConfig {
    /// The cells, in the order they are measured.
    pub cells: Vec<CellSpec>,
    /// The generation budget every sample asks for.
    pub max_tokens: u32,
    /// Which engine this run is measuring ("ignis", "reference", ...).
    pub label: String,
    /// The profile the engine is running in.
    pub profile: String,
    /// The artifact the engine is serving, as the operator names it.
    pub artifact: String,
    /// The measurement session both engines' records must share.
    pub session: String,
    /// A pre-tokenized prompt bank (whitespace-separated ids) to cut the
    /// prompts from, when set (the `--corpus` flag): detokenized rotated
    /// windows instead of the filler generator's word growth. Absent, the
    /// filler generator is used.
    pub corpus: Option<PathBuf>,
    /// The multimodal cell (the `--image` flag, GitHub #181), measured after
    /// the text cells when set.
    pub image: Option<ImageCellSpec>,
}

/// The request one sample sends: streaming (TTFT is the first content
/// delta), greedy and fixed-seed (`HttpEndpoint` pins `temperature: 0` /
/// `seed: 0`), thinking disabled (a thinking preamble would move the first
/// *content* delta behind a reasoning stream), a small output budget, and
/// the trailing usage chunk (the cold-prefix evidence).
fn sample_request(id: String, prompt: String, images: Vec<String>, max_tokens: u32) -> Request {
    Request {
        id,
        class: RequestClass::Main,
        prompt,
        max_tokens,
        stream: true,
        include_usage: true,
        enable_thinking: Some(false),
        images,
    }
}

/// The shared measurement: one prompt set (generated however the caller
/// says), the warmup request, then the samples and their median.
fn measure_cell_with(
    ep: &dyn Endpoint,
    spec: &CellSpec,
    max_tokens: u32,
    prompts: impl FnOnce() -> Result<PromptSet, String>,
) -> Cell {
    if spec.samples == 0 {
        return failed_cell(spec.prompt_tokens, None, "a cell needs at least one sample".to_string());
    }
    // One prompt per sample plus the warmup's — all distinct from the first
    // content token, proven before anything is sent.
    match prompts() {
        Ok(set) => measure_prompts(
            ep,
            spec.prompt_tokens,
            None,
            max_tokens,
            set.prompts.into_iter().map(|prompt| (prompt, Vec::new())).collect(),
        ),
        Err(err) => failed_cell(spec.prompt_tokens, None, err),
    }
}

/// Measure the multimodal cell (GitHub #181): its prompts are generated
/// from the operator's image ([`generate_image_cell_prompts`]), each sent
/// with its own image as a `data:` URI, then the same warmup, samples, void
/// rule and median as a text cell. The cell's length is the one every prompt
/// expands to, vision tokens included, so an engine that counts the image
/// differently voids its samples rather than being compared on another
/// length.
pub fn measure_image_cell(
    ep: &dyn Endpoint,
    template: &dyn PromptTemplate,
    spec: &ImageCellSpec,
    max_tokens: u32,
) -> Cell {
    measure_image_cell_with(ep, spec, max_tokens, || {
        generate_image_cell_prompts(template, &spec.png, &spec.question, spec.samples + 1)
    })
}

/// [`measure_image_cell`] over a prompt set generated however the caller
/// says.
fn measure_image_cell_with(
    ep: &dyn Endpoint,
    spec: &ImageCellSpec,
    max_tokens: u32,
    prompts: impl FnOnce() -> Result<ImagePromptSet, String>,
) -> Cell {
    let identity = match ImageIdentity::of(&spec.png, &spec.question) {
        Ok(identity) => identity,
        Err(err) => return failed_cell(0, None, err),
    };
    if spec.samples == 0 {
        return failed_cell(0, Some(identity), "a cell needs at least one sample".to_string());
    }
    match prompts() {
        Ok(set) => measure_prompts(
            ep,
            set.prompt_tokens,
            Some(identity),
            max_tokens,
            set.prompts
                .into_iter()
                .zip(set.images.iter().map(|image| vec![png_data_uri(image)]))
                .collect(),
        ),
        Err(err) => failed_cell(0, Some(identity), err),
    }
}

/// A cell that failed before it could be measured.
fn failed_cell(prompt_tokens: u32, image: Option<ImageIdentity>, error: String) -> Cell {
    Cell {
        prompt_tokens,
        warmup_ttft_ms: None,
        samples: Vec::new(),
        median_ttft_ms: None,
        error: Some(error),
        image,
    }
}

/// Send `requests` — `[0]` the warmup's text and images, `[1..]` the
/// samples' — and reduce the samples to a cell of `prompt_tokens`.
fn measure_prompts(
    ep: &dyn Endpoint,
    prompt_tokens: u32,
    image: Option<ImageIdentity>,
    max_tokens: u32,
    requests: Vec<(String, Vec<String>)>,
) -> Cell {
    let mut requests = requests.into_iter();
    let Some((warmup_prompt, warmup_images)) = requests.next() else {
        return failed_cell(prompt_tokens, image, "a cell needs at least one prompt".to_string());
    };

    // The warmup: its own distinct prompt, so it cannot leave a prefix the
    // measured samples reuse. Its timing is recorded but never counted.
    let warmup = ep.complete(&sample_request(
        format!("ttft-{prompt_tokens}-warmup"),
        warmup_prompt,
        warmup_images,
        max_tokens,
    ));
    let warmup_ttft_ms = match warmup {
        Ok(outcome) => Some(outcome.ttft_ms),
        Err(err) => return failed_cell(prompt_tokens, image, format!("the warmup request failed: {err}")),
    };

    let mut samples = Vec::with_capacity(requests.len());
    for (index, (prompt, images)) in requests.enumerate() {
        let request = sample_request(format!("ttft-{prompt_tokens}-{index}"), prompt, images, max_tokens);
        samples.push(match ep.complete(&request) {
            Ok(outcome) => {
                let computed = outcome.computed_prefill_tokens();
                let void_reason = coldness_failure(computed, prompt_tokens);
                Sample {
                    index,
                    ttft_ms: outcome.ttft_ms,
                    computed_prefill_tokens: computed,
                    void: void_reason.is_some(),
                    void_reason,
                }
            }
            Err(err) => Sample {
                index,
                ttft_ms: 0.0,
                computed_prefill_tokens: None,
                void: true,
                void_reason: Some(format!("the request failed: {err}")),
            },
        });
    }
    let ttfts: Vec<f64> = samples.iter().map(|s| s.ttft_ms).collect();
    Cell {
        prompt_tokens,
        warmup_ttft_ms,
        median_ttft_ms: median(&ttfts),
        samples,
        error: None,
        image,
    }
}

/// Why a sample's prefix cannot be called cold, or `None` when the engine
/// computed exactly the prompt it was given.
///
/// Short means part of the prompt came from a cache — the contamination
/// this instrument exists to catch. Long means our post-template count and
/// the engine's disagree, which makes the cell's claimed length a fiction;
/// either way the sample is not evidence, so it is void (the tool holds
/// the cold-prefix rule, not the operator's discipline).
pub(crate) fn coldness_failure(computed: Option<u32>, prompt_tokens: u32) -> Option<String> {
    match computed {
        None => Some(
            "the engine reported no usage, so its computed prefill cannot be read back".to_string(),
        ),
        Some(computed) if computed < prompt_tokens => Some(format!(
            "computed prefill {computed} is short of the {prompt_tokens}-token prompt: part of it \
             was served from a cache"
        )),
        Some(computed) if computed > prompt_tokens => Some(format!(
            "the engine counted {computed} prompt tokens where the cell generated {prompt_tokens}: \
             the cell is not measuring the length it claims"
        )),
        Some(_) => None,
    }
}

/// The prompts one `ttft` run sends, a set per cell in the order the cells
/// are measured, generated together before the first is sent (GitHub #443)
/// and numbered across the run as [`generate_run_prompts`] numbers a `g3`
/// run's: no cell's prompt starts with another cell's content, so an engine
/// with prompt reuse has nothing an earlier cell left behind to serve a
/// later cell's sample from, and a run whose prompts would share more is
/// refused before it starts. The image cell's prompts come after the text
/// cells'. A set that cannot be generated fails its own cell.
struct CellPrompts {
    text: Vec<Result<PromptSet, String>>,
    image: Option<Result<ImagePromptSet, String>>,
}

impl CellPrompts {
    /// The prompts of a run of `cells`, then `image`, the text cells' cut from
    /// `corpus` when one is given and grown by the filler generator
    /// otherwise, or why the run cannot start.
    fn generate(
        template: &dyn PromptTemplate,
        corpus: Option<&[u32]>,
        cells: &[CellSpec],
        image: Option<&ImageCellSpec>,
    ) -> Result<Self, String> {
        let mut run = RunNumbering::of(cells.iter().map(|cell| cell.samples + 1).sum());
        let text = cells
            .iter()
            .map(|cell| {
                let label = format!("{}-token cell", cell.prompt_tokens);
                let set = PromptSetSpec {
                    label: &label,
                    count: cell.samples + 1,
                    target_tokens: cell.prompt_tokens as usize,
                    suffix: "",
                };
                run.generate(template, corpus, &set)
            })
            .collect();
        let image = image.map(|spec| run.generate_image(template, spec));
        run.prove(template)?;
        Ok(Self { text, image })
    }
}

/// Measure every cell in `cfg` against one endpoint and return the record.
///
/// The cells' prompts are the run's (`CellPrompts`, GitHub #443), generated
/// before the first request is sent: cut from a configured corpus (the
/// `--corpus` path), loaded once, and grown by the filler generator
/// without one. A corpus that cannot be read, or a run its prompts refuse,
/// fails every cell with that error rather than measuring some of them.
pub fn measure(
    ep: &dyn Endpoint,
    template: &dyn PromptTemplate,
    engine: String,
    endpoint: String,
    cfg: &TtftConfig,
) -> Record {
    let corpus = cfg.corpus.as_ref().map(|path| load_corpus(path)).transpose();
    let cells = measure_run(ep, template, corpus, &cfg.cells, cfg.image.as_ref(), cfg.max_tokens, &mut || {});
    Record {
        session: cfg.session.clone(),
        label: cfg.label.clone(),
        endpoint,
        engine,
        artifact: cfg.artifact.clone(),
        profile: cfg.profile.clone(),
        date: utc_timestamp(unix_now()),
        max_tokens: cfg.max_tokens,
        cells,
    }
}

/// Measure `cells` against one endpoint as the text cells of one run, in
/// order, their prompts grown by the filler generator: what a `ttft` run
/// without a corpus or an image measures (the `small-card` preset's TTFT,
/// GitHub #443).
pub(crate) fn measure_cells(
    ep: &dyn Endpoint,
    template: &dyn PromptTemplate,
    cells: &[CellSpec],
    max_tokens: u32,
    tap: &mut dyn FnMut(),
) -> Vec<Cell> {
    measure_run(ep, template, Ok(None), cells, None, max_tokens, tap)
}

/// Measure `cells`, then `image`, against one endpoint as one run's cells,
/// their prompts the run's (`CellPrompts`), the text cells' cut from
/// `corpus` when it holds one; a corpus that could not be read, or a run its
/// prompts refuse, fails every cell with that error.
fn measure_run(
    ep: &dyn Endpoint,
    template: &dyn PromptTemplate,
    corpus: Result<Option<Vec<u32>>, String>,
    cells: &[CellSpec],
    image: Option<&ImageCellSpec>,
    max_tokens: u32,
    tap: &mut dyn FnMut(),
) -> Vec<Cell> {
    match corpus.and_then(|bank| CellPrompts::generate(template, bank.as_deref(), cells, image)) {
        Err(error) => {
            let image = image.map(|spec| failed_cell(0, ImageIdentity::of(&spec.png, &spec.question).ok(), error.clone()));
            cells.iter().map(|spec| failed_cell(spec.prompt_tokens, None, error.clone())).chain(image).collect()
        }
        Ok(CellPrompts { text, image: image_set }) => {
            // `tap` runs before the first cell and after each text cell.
            tap();
            let mut measured: Vec<Cell> = cells
                .iter()
                .zip(text)
                .map(|(spec, set)| {
                    let cell = measure_cell_with(ep, spec, max_tokens, || set);
                    tap();
                    cell
                })
                .collect();
            if let (Some(spec), Some(set)) = (image, image_set) {
                measured.push(measure_image_cell_with(ep, spec, max_tokens, || set));
            }
            measured
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{PromptReuse, Steady, CHAT_FOOTER, CHAT_HEADER};

    /// A mock template: a fixed header and footer around one token per
    /// whitespace-separated word, each word hashed to an id. Enough to
    /// exercise exact-length generation, the distinctness proof and the
    /// void rule without an artifact (ADR 0006).
    struct MockTemplate {
        header: usize,
        footer: usize,
    }

    impl MockTemplate {
        fn new() -> Self {
            Self { header: 6, footer: 3 }
        }
    }

    impl PromptTemplate for MockTemplate {
        fn encode_user_message(&self, content: &str) -> Result<Vec<u32>, String> {
            let mut ids: Vec<u32> = (0..self.header).map(|i| 1_000 + i as u32).collect();
            for word in content.split_whitespace() {
                ids.push(word.bytes().fold(7u32, |a, b| a.wrapping_mul(131).wrapping_add(b as u32)));
            }
            ids.extend((0..self.footer).map(|i| 2_000 + i as u32));
            Ok(ids)
        }
        fn decode(&self, ids: &[u32]) -> Result<String, String> {
            // The filler path never decodes: a placeholder for the seam —
            // the corpus tests use the exact `CorpusMock` instead.
            Ok(crate::testutil::decode_atoms(ids))
        }
        /// The text's ids, then one placeholder per 32x32 block of the image.
        fn encode_user_message_with_image(&self, content: &str, image: &[u8]) -> Result<Vec<u32>, String> {
            let (width, height, _, _) = decode_png(image)?;
            let mut ids = self.encode_user_message(content)?;
            let footer = ids.split_off(ids.len() - self.footer);
            ids.extend(std::iter::repeat_n(151_655, (width / 32 * (height / 32)) as usize));
            ids.extend(footer);
            Ok(ids)
        }
    }

    /// A `width` x `height` RGB PNG with a gradient, so no pixel is special.
    fn gradient_png(width: u32, height: u32) -> Vec<u8> {
        let mut out = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut out, width, height);
            encoder.set_color(png::ColorType::Rgb);
            encoder.set_depth(png::BitDepth::Eight);
            let mut writer = encoder.write_header().unwrap();
            let pixels: Vec<u8> =
                (0..width * height).flat_map(|i| [(i % 251) as u8, (i % 241) as u8, (i % 239) as u8]).collect();
            writer.write_image_data(&pixels).unwrap();
        }
        out
    }

    #[test]
    fn a_sample_image_keeps_its_size_and_changes_only_its_first_pixel() {
        let png = gradient_png(64, 48);
        let (_, _, _, original) = decode_png(&png).unwrap();
        let mut seen = std::collections::HashSet::new();
        for index in [0usize, 1, 2, 255, 256, 65_535] {
            let sample = sample_image(&png, index).expect("a sample image");
            let (width, height, color, pixels) = decode_png(&sample).unwrap();
            assert_eq!((width, height, color), (64, 48, png::ColorType::Rgb));
            assert_eq!(pixels[3..], original[3..], "only the first pixel changes");
            assert!(seen.insert(pixels[..3].to_vec()), "index {index} has its own first pixel");
        }
    }

    #[test]
    fn an_image_the_cell_cannot_edit_is_refused_by_name() {
        let mut out = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut out, 4, 4);
            encoder.set_color(png::ColorType::Grayscale);
            encoder.set_depth(png::BitDepth::Eight);
            encoder.write_header().unwrap().write_image_data(&[7u8; 16]).unwrap();
        }
        assert!(sample_image(&out, 0).unwrap_err().contains("8-bit RGB or RGBA"));
        assert!(sample_image(b"not a png", 0).unwrap_err().contains("decode the image"));
    }

    #[test]
    fn a_data_uri_is_standard_padded_base64() {
        assert_eq!(png_data_uri(b""), "data:image/png;base64,");
        assert_eq!(png_data_uri(b"f"), "data:image/png;base64,Zg==");
        assert_eq!(png_data_uri(b"fo"), "data:image/png;base64,Zm8=");
        assert_eq!(png_data_uri(b"foo"), "data:image/png;base64,Zm9v");
        assert_eq!(png_data_uri(&[0xFB, 0xFF, 0xBF]), "data:image/png;base64,+/+/");
    }

    #[test]
    fn image_cell_prompts_share_one_length_and_diverge_at_the_first_content_token() {
        let template = MockTemplate::new();
        let png = gradient_png(320, 160);
        let set = generate_image_cell_prompts(&template, &png, "What is shown?", 6).expect("prompts");
        assert_eq!(set.prompts.len(), 6);
        assert_eq!(set.images.len(), 6);
        // header + nonce + three question words + 10x5 blocks + footer
        assert_eq!(set.prompt_tokens, (6 + 1 + 3 + 50 + 3) as u32);
        for i in 0..6 {
            assert!(set.prompts[i].ends_with("What is shown?"));
            for j in (i + 1)..6 {
                assert_ne!(set.images[i], set.images[j], "images {i} and {j} differ");
                let first = |p: &String| p.split_whitespace().next().unwrap().to_string();
                assert_ne!(first(&set.prompts[i]), first(&set.prompts[j]));
            }
        }
    }

    #[test]
    fn an_image_cell_over_a_template_that_cannot_render_images_fails() {
        struct TextOnly;
        impl PromptTemplate for TextOnly {
            fn encode_user_message(&self, content: &str) -> Result<Vec<u32>, String> {
                Ok(content.bytes().map(u32::from).collect())
            }
            fn decode(&self, _: &[u32]) -> Result<String, String> {
                Ok(String::new())
            }
        }
        let err = generate_image_cell_prompts(&TextOnly, &gradient_png(32, 32), "q", 2).unwrap_err();
        assert!(err.contains("cannot render an image"), "{err}");
    }

    #[test]
    fn a_generated_prompt_hits_the_requested_post_template_length_exactly() {
        let template = MockTemplate::new();
        for target in [16usize, 17, 40, 128] {
            let prompt = generate_prompt(&template, target, "a000", 1).expect("generated");
            assert_eq!(
                template.encode_user_message(&prompt).unwrap().len(),
                target,
                "target {target}"
            );
        }
    }

    /// A template whose words weigh one to three tokens (by length, the
    /// filler `a` one), so the grow step overshoots and the drop and land
    /// steps are exercised; it counts its encodes.
    struct WeighedTemplate {
        encodes: std::sync::atomic::AtomicUsize,
    }

    impl WeighedTemplate {
        fn new() -> Self {
            Self { encodes: std::sync::atomic::AtomicUsize::new(0) }
        }
        fn encodes(&self) -> usize {
            self.encodes.load(std::sync::atomic::Ordering::Relaxed)
        }
    }

    impl PromptTemplate for WeighedTemplate {
        fn encode_user_message(&self, content: &str) -> Result<Vec<u32>, String> {
            self.encodes.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let mut ids: Vec<u32> = vec![1_000; 5];
            for word in content.split_whitespace() {
                ids.extend(std::iter::repeat_n(word.len() as u32, word.len().div_ceil(3).min(3)));
            }
            ids.extend([2_000; 2]);
            Ok(ids)
        }
        fn decode(&self, _: &[u32]) -> Result<String, String> {
            Ok(String::new())
        }
    }

    /// Today's generator before the bisection, kept as the reference the
    /// text must stay byte-identical to: grow one word at a time, drop back
    /// under, land with filler, re-measuring after every append.
    fn generate_prompt_per_word(
        template: &dyn PromptTemplate,
        target_tokens: usize,
        nonce: &str,
        seed: u64,
    ) -> Result<String, String> {
        let mut rng = Lcg(seed);
        let mut words: Vec<String> = vec![nonce.to_string()];
        let mut count = template.encode_user_message(&words.join(" "))?.len();
        if count > target_tokens {
            return Err("overhead".to_string());
        }
        while count < target_tokens {
            words.push(VOCAB[(rng.next() as usize) % VOCAB.len()].to_string());
            count = template.encode_user_message(&words.join(" "))?.len();
        }
        while count > target_tokens && words.len() > 1 {
            words.pop();
            count = template.encode_user_message(&words.join(" "))?.len();
        }
        while count < target_tokens {
            words.push(FILLER.to_string());
            let grown = template.encode_user_message(&words.join(" "))?.len();
            if grown == count || grown > target_tokens {
                return Err("cannot land".to_string());
            }
            count = grown;
        }
        Ok(words.join(" "))
    }

    #[test]
    fn the_bisected_generator_writes_the_per_word_generators_text() {
        for template in [&WeighedTemplate::new() as &dyn PromptTemplate, &MockTemplate::new()] {
            for target in [9usize, 10, 16, 17, 40, 63, 64, 128, 500, 1_001, 4_096] {
                for (index, seed) in [(0usize, 1u64), (3, 42), (25, 7), (7, 99)] {
                    let nonce = nonce(index);
                    let old = generate_prompt_per_word(template, target, &nonce, seed);
                    let new = generate_prompt(template, target, &nonce, seed);
                    // The refusals word themselves differently; the text is what must match.
                    assert_eq!(new.ok(), old.ok(), "target {target} nonce {nonce} seed {seed}");
                }
            }
        }
    }

    #[test]
    fn generation_encodes_a_logarithmic_number_of_times() {
        let template = WeighedTemplate::new();
        let target = 131_072usize;
        let prompt = generate_prompt(&template, target, "a000", 1).expect("generated");
        assert_eq!(template.encode_user_message(&prompt).unwrap().len(), target);
        // Doubling (~17) + bisection (~17) + the drop and land steps; the
        // per-word walk would take ~65,000.
        let before = template.encodes();
        let _ = generate_prompt(&template, target, "a000", 1).expect("generated");
        let encodes = template.encodes() - before;
        assert!(encodes < 100, "{encodes} encodes for a {target}-token prompt");
    }

    #[test]
    fn generation_is_deterministic() {
        let template = MockTemplate::new();
        let a = generate_prompt(&template, 64, "a000", 42).expect("generated");
        let b = generate_prompt(&template, 64, "a000", 42).expect("generated");
        assert_eq!(a, b, "the same seed must reproduce the same prompt");
    }

    #[test]
    fn a_target_below_the_template_overhead_is_refused() {
        // The header + footer alone are 9 tokens; a 4-token cell cannot be
        // measured, and saying so beats generating a prompt of the wrong
        // length.
        let err = generate_prompt(&MockTemplate::new(), 4, "a000", 1).expect_err("must refuse");
        assert!(err.contains("overhead"), "{err}");
    }

    #[test]
    fn every_sample_gets_its_own_prompt_diverging_at_the_first_content_token() {
        let template = MockTemplate::new();
        let set = generate_cell_prompts(&template, 64, 6).expect("prompts");
        assert_eq!(set.prompts.len(), 6, "one warmup + five samples");
        for ids in &set.tokens {
            assert_eq!(ids.len(), 64);
        }
        // Every pair diverges, and at the header boundary — not later.
        for i in 0..set.tokens.len() {
            for j in (i + 1)..set.tokens.len() {
                assert_eq!(
                    common_prefix_len(&set.tokens[i], &set.tokens[j]),
                    template.header,
                    "prompts {i} and {j} must share the template header and nothing more"
                );
            }
        }
    }

    #[test]
    fn prompts_that_share_a_content_token_are_refused() {
        /// A template whose "tokens" ignore the content's leading word, so
        /// every prompt of a given length shares its first content token —
        /// exactly the partial-prefix-hit hazard the proof exists to catch.
        struct SharedHeadTemplate;
        impl PromptTemplate for SharedHeadTemplate {
            fn encode_user_message(&self, content: &str) -> Result<Vec<u32>, String> {
                let mut ids = vec![1u32, 2, 3];
                // The first content word always tokenizes to the same id.
                for (i, word) in content.split_whitespace().enumerate() {
                    ids.push(if i == 0 {
                        99
                    } else {
                        word.bytes().fold(7u32, |a, b| a.wrapping_mul(131).wrapping_add(b as u32))
                    });
                }
                Ok(ids)
            }
            fn decode(&self, ids: &[u32]) -> Result<String, String> {
                // A placeholder for the seam (this template is only used
                // to exercise the filler path's refusal).
                Ok(crate::testutil::decode_atoms(ids))
            }
        }
        let err = generate_cell_prompts(&SharedHeadTemplate, 40, 6).expect_err("must refuse");
        assert!(err.contains("share content"), "{err}");
    }

    #[test]
    fn the_median_is_the_middle_sample() {
        assert_eq!(median(&[5.0, 1.0, 3.0, 2.0, 4.0]), Some(3.0));
        // Even counts average the two middles.
        assert_eq!(median(&[1.0, 2.0, 3.0, 4.0]), Some(2.5));
        assert_eq!(median(&[]), None);
    }

    #[test]
    fn a_short_computed_prefill_is_void() {
        let reason = coldness_failure(Some(4_096), 8_192).expect("void");
        assert!(reason.contains("cache"), "{reason}");
    }

    #[test]
    fn a_missing_usage_report_is_void() {
        let reason = coldness_failure(None, 8_192).expect("void");
        assert!(reason.contains("no usage"), "{reason}");
    }

    #[test]
    fn a_computed_prefill_over_the_prompt_length_is_void_too() {
        let reason = coldness_failure(Some(8_200), 8_192).expect("void");
        assert!(reason.contains("not measuring the length it claims"), "{reason}");
    }

    #[test]
    fn an_exactly_computed_prefill_is_cold() {
        assert_eq!(coldness_failure(Some(8_192), 8_192), None);
    }

    // ── the corpus path ────────────────────────────────────────────────────

    /// A template whose decode is the exact inverse of its encode (each id
    /// decodes to a `t<id>` atom that encodes back to the same id), so the
    /// corpus path's round-trip is controlled by the mock: `factor` scales
    /// the id-to-tokens ratio (1: exact, 2: a stable drift), `pad` adds a
    /// constant offset.
    struct CorpusMock {
        header: usize,
        footer: usize,
        factor: usize,
        pad: usize,
    }

    impl CorpusMock {
        fn exact() -> Self {
            Self {
                header: 6,
                footer: 3,
                factor: 1,
                pad: 0,
            }
        }
    }

    impl PromptTemplate for CorpusMock {
        fn encode_user_message(&self, content: &str) -> Result<Vec<u32>, String> {
            let mut ids: Vec<u32> = (0..self.header).map(|i| 1_000 + i as u32).collect();
            for word in content.split_whitespace() {
                let id = word
                    .strip_prefix("t")
                    .and_then(|s| s.parse::<u32>().ok())
                    .ok_or_else(|| format!("the corpus mock only decodes 't<id>' atoms, got `{word}`"))?;
                for _ in 0..self.factor {
                    ids.push(id);
                }
            }
            ids.extend((0..self.footer).map(|i| 2_000 + i as u32));
            for _ in 0..self.pad {
                ids.push(9_999);
            }
            Ok(ids)
        }
        fn decode(&self, ids: &[u32]) -> Result<String, String> {
            Ok(crate::testutil::decode_atoms(ids))
        }
    }

    /// `count` prompts of exactly `target_tokens` cut from `bank`, each ending
    /// with `suffix`, as a run of that one set cuts them, or that set's error.
    fn cut(
        template: &dyn PromptTemplate,
        bank: &[u32],
        target_tokens: usize,
        count: usize,
        suffix: &str,
    ) -> Result<PromptSet, String> {
        let [set] = generate_run_prompts(template, Some(bank), [PromptSetSpec { label: "cell", count, target_tokens, suffix }])?;
        set
    }

    /// The bank the corpus tests cut from: 256 distinct-ish ids, no two
    /// window starts (stride `256/count`) colliding on their first token.
    fn corpus_bank() -> Vec<u32> {
        (0..256).map(|i| ((i * 37) % 128) as u32 + 100).collect()
    }

    #[test]
    fn a_corpus_cell_lands_exactly_on_the_target_and_diverges_at_the_first_content_token() {
        let template = CorpusMock::exact();
        let bank = corpus_bank();
        let set = cut(&template, &bank, 64, 6, "").expect("cut");
        assert_eq!(set.prompts.len(), 6, "one warmup + five samples");
        for ids in &set.tokens {
            assert_eq!(ids.len(), 64, "each prompt is exactly the claimed length");
        }
        // Every pair diverges, and at the header boundary — the same proof
        // the filler path runs, so a warm prefix is ruled out identically.
        for i in 0..set.tokens.len() {
            for j in (i + 1)..set.tokens.len() {
                assert_eq!(
                    common_prefix_len(&set.tokens[i], &set.tokens[j]),
                    template.header,
                    "prompts {i} and {j} must share the header and nothing more"
                );
            }
        }
        // The prompts really are the detokenized windows: re-encoding the
        // text yields exactly the claimed ids.
        for (prompt, ids) in set.prompts.iter().zip(&set.tokens) {
            assert_eq!(template.encode_user_message(prompt).unwrap(), *ids);
        }
    }

    /// #159: the reference's bank is 65,536 ids and G5 cuts 196K; a window
    /// longer than the bank tiles it (the bank's own manifest: "repetition
    /// fills length only").
    #[test]
    fn a_corpus_shorter_than_the_target_is_tiled_to_land_it() {
        let template = CorpusMock::exact();
        let bank = corpus_bank();
        let target = bank.len() * 3 + 17;
        let set = cut(&template, &bank, target, 1, "").expect("cut");
        assert_eq!(set.tokens[0].len(), target, "the window tiles past the bank's end");
        assert_eq!(template.encode_user_message(&set.prompts[0]).unwrap(), set.tokens[0]);
    }

    #[test]
    fn an_artifacts_eos_entry_is_read_as_either_one_id_or_a_list() {
        let one = eos_token_ids_from_generation_config(br#"{"eos_token_id": 151645}"#);
        assert_eq!(one, vec![151_645]);
        let many = eos_token_ids_from_generation_config(br#"{"eos_token_id": [151645, 151643]}"#);
        assert_eq!(many, vec![151_645, 151_643]);
    }

    #[test]
    fn an_unreadable_eos_entry_suppresses_nothing_rather_than_guessing() {
        // Each of these means "this artifact names no terminal token": a
        // measurement lane then has nothing to ask the endpoint to
        // suppress, and must fall back to checking its own token count.
        for bytes in [
            &b"not json at all"[..],
            br#"{}"#,
            br#"{"eos_token_id": "151645"}"#,
            br#"{"eos_token_id": null}"#,
            br#"{"eos_token_id": -1}"#,
            br#"{"eos_token_id": 4294967296}"#,
        ] {
            assert!(
                eos_token_ids_from_generation_config(bytes).is_empty(),
                "{}",
                String::from_utf8_lossy(bytes)
            );
        }
    }

    #[test]
    fn a_generated_cell_can_land_a_shared_suffix_without_changing_its_claimed_length() {
        let template = MockTemplate::new();
        let suffix = "do not stop early";
        let set = generate_cell_prompts_with_suffix(&template, 64, 5, suffix)
            .expect("generate with suffix");

        for (prompt, ids) in set.prompts.iter().zip(&set.tokens) {
            assert!(prompt.ends_with(suffix), "the instruction must stay at the end");
            assert_eq!(ids.len(), 64, "the suffix must not change the fixture length");
        }
        // The empty suffix is the plain generator, exactly.
        assert_eq!(
            generate_cell_prompts_with_suffix(&template, 64, 5, "").expect("empty suffix").prompts,
            generate_cell_prompts(&template, 64, 5).expect("plain").prompts,
        );
    }

    #[test]
    fn a_corpus_cell_can_land_a_shared_suffix_without_changing_its_claimed_length() {
        let template = CorpusMock::exact();
        let bank = corpus_bank();
        // CorpusMock accepts only its reversible `t<id>` atoms; these stand
        // in for the natural-language instruction used by the live G3 cell.
        let suffix = "t900 t901 t902 t903 t904 t905 t906 t907";
        let set = cut(&template, &bank, 64, 6, suffix)
            .expect("cut with suffix");

        for (prompt, ids) in set.prompts.iter().zip(&set.tokens) {
            assert!(prompt.ends_with(suffix), "the instruction must stay at the end");
            assert_eq!(ids.len(), 64, "the suffix must not change the fixture length");
            assert_eq!(template.encode_user_message(prompt).unwrap(), *ids);
        }
        for i in 0..set.tokens.len() {
            for j in (i + 1)..set.tokens.len() {
                assert_eq!(common_prefix_len(&set.tokens[i], &set.tokens[j]), template.header);
            }
        }
    }

    #[test]
    fn a_constant_round_trip_offset_is_absorbed_by_the_landing_search() {
        let template = CorpusMock {
            header: 6,
            footer: 3,
            factor: 1,
            pad: 4,
        };
        let bank = corpus_bank();
        let set = cut(&template, &bank, 64, 6, "").expect("cut");
        for ids in &set.tokens {
            assert_eq!(ids.len(), 64, "the constant offset is absorbed exactly");
        }
    }

    #[test]
    fn a_round_trip_that_never_lands_is_refused_instead_of_drifting() {
        // One corpus id re-encodes to two tokens: the count is 9 + 2n,
        // which is odd-off against any even target — no window length
        // lands, and the cell must fail with a clear message rather than
        // fall back to the O(n²) filler path.
        let template = CorpusMock {
            header: 6,
            footer: 3,
            factor: 2,
            pad: 0,
        };
        let bank = corpus_bank();
        let err = cut(&template, &bank, 64, 6, "").expect_err("must refuse");
        assert!(err.contains("cannot land"), "{err}");
        assert!(err.contains("--corpus"), "{err}");
    }

    /// A BPE-defect mock: one id (the defect) re-encodes to two tokens, so
    /// a window that starts on a stretch of defects skips a post-template
    /// count that a rotation past the stretch lands exactly.
    struct SkipMock {
        double_id: u32,
    }

    impl PromptTemplate for SkipMock {
        fn encode_user_message(&self, content: &str) -> Result<Vec<u32>, String> {
            let mut ids: Vec<u32> = (0..6).map(|i| 1_000 + i as u32).collect();
            for word in content.split_whitespace() {
                let id = word
                    .strip_prefix("t")
                    .and_then(|s| s.parse::<u32>().ok())
                    .ok_or_else(|| format!("the skip mock only decodes 't<id>' atoms, got `{word}`"))?;
                ids.push(id);
                if id == self.double_id {
                    ids.push(id); // the defect: one corpus id, two re-encoded tokens
                }
            }
            ids.extend((0..3).map(|i| 2_000 + i as u32));
            Ok(ids)
        }
        fn decode(&self, ids: &[u32]) -> Result<String, String> {
            Ok(crate::testutil::decode_atoms(ids))
        }
    }

    #[test]
    fn a_rotation_lands_where_the_first_window_rotation_skips() {
        // The bank starts with five defect ids: a window that starts on
        // them re-encodes with a double step (17 -> 19), skipping 18; a
        // rotation one id further in has four defects and lands exactly.
        // (overhead = 9: header 6 + footer 3)
        let template = SkipMock { double_id: 42 };
        let mut bank: Vec<u32> = vec![42; 5];
        bank.extend(100..400);
        let set = cut(&template, &bank, 18, 2, "").expect("cut");
        assert_eq!(set.prompts.len(), 2, "warmup + one sample");
        for ids in &set.tokens {
            assert_eq!(ids.len(), 18, "each prompt is exactly the claimed length");
        }
    }

    /// A bank of `len` ids tiled from its first `period`, as the reference's
    /// `bench_corpus.ids` is tiled from a curated bank: windows a period
    /// apart hold the same ids, and no shorter shift repeats one.
    fn self_tiled_bank(len: usize, period: usize) -> Vec<u32> {
        (0..len).map(|i| ((i % period) as u64 * 35_761 % 700_000) as u32 + 100).collect()
    }

    /// GitHub #426: on a self-tiled bank whose period puts a window of one
    /// set where another set's starts, the corpus path cuts the later set a
    /// window of its own, and no two prompts of the run share content.
    #[test]
    fn a_run_cut_from_a_self_tiled_bank_shares_no_content_across_its_sets() {
        let template = CorpusMock::exact();
        // Ten prompts 25 ids apart over a period of 125: the second set's
        // windows start where the first set's do.
        let bank = self_tiled_bank(250, 125);
        let set = |label, count| PromptSetSpec { label, count, target_tokens: 40, suffix: "" };
        let sets = generate_run_prompts(&template, Some(&bank), [set("first", 5), set("second", 5)])
            .expect("the run's proof holds");
        let tokens: Vec<&Vec<u32>> = sets.iter().flat_map(|set| &set.as_ref().expect("cut").tokens).collect();
        for (i, a) in tokens.iter().enumerate() {
            for b in &tokens[i + 1..] {
                assert_eq!(common_prefix_len(a, b), template.header, "the header and nothing more");
            }
        }
    }

    /// GitHub #426: two sets whose own proofs hold, one prompt each, but
    /// whose prompts are the same: a run of them is refused, naming both.
    #[test]
    fn a_run_whose_sets_share_content_is_refused_naming_both_prompts() {
        let template = CorpusMock::exact();
        // One id throughout: every window of it, at any rotation, is the same.
        let bank = vec![7u32; 256];
        let one = |label| PromptSetSpec { label, count: 1, target_tokens: 64, suffix: "" };
        let err = generate_run_prompts(&template, Some(&bank), [one("C=1"), one("ITL prefiller")])
            .expect_err("a run whose prompts share content must be refused");
        assert!(err.contains("C=1 prompt 0") && err.contains("ITL prefiller prompt 0"), "{err}");
    }

    #[test]
    fn a_corpus_shorter_than_the_prompt_count_is_refused() {
        let template = CorpusMock::exact();
        let bank: Vec<u32> = vec![1, 2, 3];
        let err = cut(&template, &bank, 16, 6, "").expect_err("must refuse");
        assert!(err.contains("fewer than"), "{err}");
    }

    #[test]
    fn an_empty_corpus_is_refused() {
        let template = CorpusMock::exact();
        let err = cut(&template, &[], 64, 6, "").expect_err("must refuse");
        assert!(err.contains("empty"), "{err}");
    }

    #[test]
    fn a_corpus_target_at_or_below_the_template_overhead_is_refused() {
        let template = CorpusMock::exact(); // overhead is 9
        let bank = corpus_bank();
        let err = cut(&template, &bank, 9, 6, "").expect_err("must refuse");
        assert!(err.contains("overhead"), "{err}");
    }

    #[test]
    fn a_corpus_file_round_trips_and_rejects_bad_ids() {
        let dir = std::env::temp_dir().join(format!("ignis-bench-corpus-{}", std::process::id()));
        let path = dir.join("corpus.ids");
        std::fs::create_dir_all(&dir).expect("temp dir");
        std::fs::write(&path, "10 20 30\n40  50\n").expect("write");
        assert_eq!(load_corpus(&path).unwrap(), vec![10u32, 20, 30, 40, 50]);
        std::fs::write(&path, "10 notanid\n").expect("write");
        assert!(load_corpus(&path).unwrap_err().contains("not a u32"));
        assert!(load_corpus(&dir.join("missing.ids")).unwrap_err().contains("read the corpus"));
        std::fs::remove_dir_all(&dir).ok();
    }

    // ── a whole run under prompt reuse (GitHub #443) ───────────────────────

    /// A `ttft` run of `cells`, each of `samples` samples, cut from `corpus`
    /// when one is given.
    fn run_of(cells: &[u32], samples: usize, corpus: Option<PathBuf>) -> TtftConfig {
        TtftConfig {
            cells: cells.iter().map(|&prompt_tokens| CellSpec { prompt_tokens, samples }).collect(),
            max_tokens: DEFAULT_MAX_TOKENS,
            label: "ignis".into(),
            profile: "prompt reuse on".into(),
            artifact: "mock.ninfer".into(),
            session: "S-reuse".into(),
            corpus,
            image: None,
        }
    }

    /// The G2 gate run's cells, 8,192 and 32,768 tokens, five samples each.
    fn g2_run(corpus: Option<PathBuf>) -> TtftConfig {
        run_of(&[8_192, 32_768], 5, corpus)
    }

    /// `bank` as a `--corpus` file named after `name` and this process.
    fn corpus_file(name: &str, bank: &[u32]) -> PathBuf {
        let path = std::env::temp_dir().join(format!("ignis-bench-ttft-{name}-{}.ids", std::process::id()));
        let text = bank.iter().map(u32::to_string).collect::<Vec<_>>().join(" ");
        std::fs::write(&path, text).expect("write the bank");
        path
    }

    fn run(ep: &dyn Endpoint, template: &dyn PromptTemplate, cfg: &TtftConfig) -> Record {
        measure(ep, template, "mock-engine".into(), "http://mock".into(), cfg)
    }

    /// Every sample of `record` that is void, with its reason.
    fn voided(record: &Record) -> Vec<String> {
        record
            .cells
            .iter()
            .flat_map(|cell| {
                cell.void_samples().into_iter().map(move |sample| {
                    let reason = sample.void_reason.as_deref().unwrap_or("");
                    format!("{}-token sample {}: {reason}", cell.prompt_tokens, sample.index)
                })
            })
            .collect()
    }

    fn errors(record: &Record) -> Vec<&str> {
        record.cells.iter().filter_map(|cell| cell.error.as_deref()).collect()
    }

    /// GitHub #443: the G2 run's two cells under prompt reuse come back
    /// cold, the 32,768-token cell's prompts sharing no more than the chat
    /// template's header with the 8,192-token cell's, where they started with
    /// the same nonce and seed and so the same 8,000-odd tokens.
    #[test]
    fn a_whole_run_stays_cold_under_prompt_reuse() {
        let template = MockTemplate { header: CHAT_HEADER, footer: CHAT_FOOTER };
        let ep = PromptReuse::new(Steady, &template);
        let record = run(&ep, &template, &g2_run(None));

        assert_eq!(errors(&record), Vec::<&str>::new());
        assert_eq!(voided(&record), Vec::<String>::new());
        assert_eq!(ep.sharing_more_than(CHAT_HEADER), Vec::new(), "no two prompts share content");
        // Not a vacuous mock: the run again is served from what it left.
        let again = run(&ep, &template, &g2_run(None));
        assert!(again.cells.iter().all(|cell| !cell.all_cold()), "{}", again.render());
    }

    /// GitHub #443: the same run cut from a bank tiled from a shorter one, as
    /// the reference's is, whose period puts each 32,768-token prompt's window
    /// where the 8,192-token prompt of the same number starts: the corpus path
    /// cuts the later one a window of its own, and the run comes back cold.
    #[test]
    fn a_whole_run_cut_from_a_corpus_stays_cold_under_prompt_reuse() {
        let template = CorpusMock { header: CHAT_HEADER, footer: CHAT_FOOTER, factor: 1, pad: 0 };
        // Twelve prompts 5,461 ids apart; the period is six of them.
        let path = corpus_file("run", &self_tiled_bank(65_536, 6 * 5_461));
        let ep = PromptReuse::new(Steady, &template);
        let record = run(&ep, &template, &g2_run(Some(path.clone())));
        let _ = std::fs::remove_file(&path);

        assert_eq!(errors(&record), Vec::<&str>::new());
        assert_eq!(voided(&record), Vec::<String>::new());
        assert_eq!(ep.sharing_more_than(CHAT_HEADER), Vec::new(), "no two prompts share content");
    }

    /// GitHub #443: a run with the multimodal cell under prompt reuse, the
    /// image's vision tokens counted, comes back cold: the image cell's text
    /// parts start with nonces of their own, after the text cells', and its
    /// prompts share no more than the chat template's header with any other.
    #[test]
    fn a_whole_run_with_the_image_cell_stays_cold_under_prompt_reuse() {
        let template = MockTemplate { header: CHAT_HEADER, footer: CHAT_FOOTER };
        let ep = PromptReuse::new(Steady, &template);
        let image = ImageCellSpec { png: gradient_png(320, 160), question: "What is shown?".into(), samples: 5 };
        let cfg = TtftConfig { image: Some(image), ..run_of(&[256, 1_024], 5, None) };
        let record = run(&ep, &template, &cfg);

        assert_eq!(errors(&record), Vec::<&str>::new());
        assert_eq!(voided(&record), Vec::<String>::new());
        // header + nonce + three question words + 10x5 blocks + footer
        assert_eq!(record.cells.last().map(|cell| cell.prompt_tokens), Some((CHAT_HEADER + 1 + 3 + 50 + CHAT_FOOTER) as u32));
        assert_eq!(ep.sharing_more_than(CHAT_HEADER), Vec::new(), "no two prompts share content");
        // Not a vacuous mock: the run again, the image cell included, is
        // served from what it left.
        let again = run(&ep, &template, &cfg);
        assert!(again.cells.iter().all(|cell| !cell.all_cold()), "{}", again.render());
    }

    /// GitHub #443: a chat template whose own tokens fill a whole 64-token KV
    /// page puts it at the head of every prompt, where prompt reuse serves it
    /// to every request after the first; the run refuses to start, every cell
    /// naming two prompts, and sends nothing.
    #[test]
    fn a_run_whose_prompts_share_a_whole_kv_page_refuses_to_start() {
        let template = MockTemplate { header: 64, footer: 0 };
        let ep = PromptReuse::new(Steady, &template);
        let record = run(&ep, &template, &run_of(&[96, 128], 2, None));

        assert_eq!(record.cells.len(), 2);
        for error in errors(&record) {
            assert!(error.contains("96-token cell prompt 0") && error.contains("KV page"), "{error}");
        }
        assert_eq!(errors(&record).len(), 2, "every cell refused");
        assert_eq!(ep.admitted().len(), 0, "nothing is sent");
    }

    /// GitHub #443: a run of one cell sends the prompts that cell generates
    /// alone, on both paths, as it did before its cells were numbered across
    /// the run.
    #[test]
    fn a_single_cell_run_sends_the_cells_own_prompts() {
        let template = MockTemplate::new();
        let ep = PromptReuse::new(Steady, &template);
        run(&ep, &template, &run_of(&[256], 5, None));
        assert_eq!(ep.admitted(), generate_cell_prompts(&template, 256, 6).expect("prompts").tokens);

        let template = CorpusMock::exact();
        let bank = corpus_bank();
        let path = corpus_file("one-cell", &bank);
        let ep = PromptReuse::new(Steady, &template);
        run(&ep, &template, &run_of(&[64], 5, Some(path.clone())));
        let _ = std::fs::remove_file(&path);
        assert_eq!(ep.admitted(), cut(&template, &bank, 64, 6, "").expect("cut").tokens);
    }

    /// GitHub #443: a run sends the same prompts every time, each on its
    /// cell's claimed length, on both paths.
    #[test]
    fn a_runs_prompts_are_the_same_every_time_and_land_on_their_cells_length() {
        let cells = [256, 1_024, 512];
        let lengths: Vec<usize> = cells.iter().flat_map(|&cell| [cell as usize; 6]).collect();
        let filler = MockTemplate::new();
        let corpus = CorpusMock::exact();
        let path = corpus_file("twice", &corpus_bank());
        for (template, bank) in [(&filler as &dyn PromptTemplate, None), (&corpus, Some(path.clone()))] {
            let sent = || {
                let ep = PromptReuse::new(Steady, template);
                run(&ep, template, &run_of(&cells, 5, bank.clone()));
                ep.admitted()
            };
            let (first, second) = (sent(), sent());
            assert_eq!(first, second, "the same prompts, byte for byte");
            assert_eq!(first.iter().map(Vec::len).collect::<Vec<_>>(), lengths);
        }
        let _ = std::fs::remove_file(&path);
    }
}
