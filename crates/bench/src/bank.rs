//! GitHub #947: the text bank `ignis-bench qwen4-compare` cuts its long
//! prompts from. A synthetic prompt routes Qwen4-35B-A3B's tokens to fewer
//! distinct experts than real text, so every measure of the expert copies
//! read smaller on it than on a user's prompt (a 65,536-token read at the
//! 16 GB plan moved 30 GB of experts where real text moved 53).
//!
//! The bank is ignis's own text, as an agent's context holds it: 260 files
//! of [`COMMIT`], each whole, under the line `==> <path> <==` that `head`
//! prints before each of several files, the next after a blank line. Code
//! (`crates/*/src/**/*.rs`, `kernel/src/**/*.{cu,cuh,h}`,
//! `kernel/include/**/*.h`) and prose (the user guide, `docs/user/**/*.md`
//! but its generated reference and its changelog, and the ADRs,
//! `docs/adr/*.md`) take turns, about 60% of the bytes code, each pool in the
//! order of the sha256 of `ignis-bank:<path>`; a file is left out over 64 KiB,
//! not UTF-8, or holding a carriage return, the header's `==> `, or the text
//! of one of Qwen4-35B-A3B's 33 control tokens (`<|im_end|>`, `<think>`), which
//! a tokenizer would read as the control token. It is a committed snapshot,
//! `bank/text-bank.txt.gz`, so that a run weeks of commits later reads the
//! same text; `bank/text-bank.sha256` names its files in order with the
//! sha256 of each, as `sha256sum` writes them.

use std::io::Read as _;

use crate::ttft::{generate_run_prompt_sets, PromptSet, PromptSetSpec, PromptTemplate};

/// The commit whose files the bank holds.
pub const COMMIT: &str = "9dd6d52d0c0128680eea56b66d4b9bf5cf835d5b";

/// The bank's tokens by Qwen4-35B-A3B's tokenizer, with no chat template
/// around them, when it was built.
pub const TOKENS: usize = 821_595;

/// The bank's files in order, a line each: the sha256 of the file's text, two
/// spaces, its path.
pub const MANIFEST: &str = include_str!("../bank/text-bank.sha256");

const SNAPSHOT: &[u8] = include_bytes!("../bank/text-bank.txt.gz");

/// The bank's text.
pub fn text() -> Result<String, String> {
    let mut text = String::new();
    flate2::read::GzDecoder::new(SNAPSHOT).read_to_string(&mut text).map_err(|e| format!("the text bank: {e}"))?;
    Ok(text)
}

/// The files of a bank's `text`, in order: each one's path and its text.
pub fn files(text: &str) -> Vec<(&str, &str)> {
    let starts: Vec<usize> = std::iter::once(0)
        .chain(text.match_indices("\n==> ").map(|(at, _)| at + 1))
        .filter(|&at| text[at..].starts_with("==> "))
        .collect();
    let ends = starts.iter().skip(1).copied().chain(std::iter::once(text.len()));
    starts
        .iter()
        .zip(ends)
        .filter_map(|(&start, end)| {
            let (line, rest) = text[start..end].split_once('\n')?;
            let path = line.strip_prefix("==> ")?.strip_suffix(" <==")?;
            // A blank line follows each file.
            Some((path, rest.strip_suffix('\n').unwrap_or(rest)))
        })
        .collect()
}

/// The prompt sets of a run, cut from the bank's tokens by `template`'s
/// tokenizer through [`generate_run_prompt_sets`]: each prompt a window of
/// the bank, the run's windows spread over it. A set whose prompts are longer
/// than the bank is refused, as its window would read part of the bank
/// twice; the others are cut.
pub fn prompt_sets(template: &dyn PromptTemplate, sets: &[PromptSetSpec<'_>]) -> Result<Vec<Result<PromptSet, String>>, String> {
    cut(template, &text()?, sets)
}

/// [`prompt_sets`] from the bank `text`.
pub fn cut(template: &dyn PromptTemplate, text: &str, sets: &[PromptSetSpec<'_>]) -> Result<Vec<Result<PromptSet, String>>, String> {
    let ids = template.encode_text(text)?;
    let fits = |set: &PromptSetSpec<'_>| set.target_tokens <= ids.len();
    let fitting: Vec<PromptSetSpec<'_>> = sets.iter().copied().filter(fits).collect();
    let mut cut = generate_run_prompt_sets(template, Some(&ids[..]), &fitting)?.into_iter();
    Ok(sets
        .iter()
        .map(|set| match fits(set) {
            true => cut.next().unwrap_or_else(|| Err("no prompt set was cut".to_string())),
            false => Err(format!("the text bank holds {} tokens: a {}-token prompt would read part of it twice", ids.len(), set.target_tokens)),
        })
        .collect())
}
