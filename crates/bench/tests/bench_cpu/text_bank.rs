//! GitHub #947: the text bank `ignis-bench qwen4-compare` cuts its long
//! prompts from: ignis's own files at one commit, as its manifest names them,
//! with no repeat period shorter than the longest read, and the cut that
//! refuses a prompt longer than the bank. CPU-only, the committed snapshot.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use std::sync::Mutex;

use ignis_bench::bank;
use ignis_bench::ttft::{PromptSetSpec, PromptTemplate};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// The longest read spec #954 measures, `--read-tokens 8192,65536,254000`.
const LONGEST_READ: usize = 254_000;

fn sha256(text: &str) -> String {
    format!("{:x}", Sha256::digest(text.as_bytes()))
}

/// The bank holds the files its manifest names, in its order, each the text
/// whose sha256 the manifest gives: ignis's own source (the crates' and the
/// kernel leaf's, never a vendored tree) and its docs (the user guide and the
/// ADRs), no file twice and no two alike.
#[test]
fn the_bank_is_ignis_own_files_as_its_manifest_names_them() {
    let text = bank::text().expect("the snapshot reads back");
    let files = bank::files(&text);
    let manifest: Vec<(&str, &str)> = bank::MANIFEST.lines().map(|line| line.split_once("  ").expect("`<sha256>  <path>`")).map(|(sha, path)| (path, sha)).collect();
    assert_eq!(files.len(), manifest.len(), "one file a line of the manifest");
    for ((path, body), (named, sha)) in files.iter().zip(&manifest) {
        assert_eq!((*path, sha256(body).as_str()), (*named, *sha));
    }
    let ours = |path: &str| {
        let code = (path.starts_with("crates/") && path.contains("/src/") && path.ends_with(".rs"))
            || ((path.starts_with("kernel/src/") || path.starts_with("kernel/include/")) && [".cu", ".cuh", ".h"].iter().any(|e| path.ends_with(e)));
        let prose = (path.starts_with("docs/user/") || path.starts_with("docs/adr/")) && path.ends_with(".md");
        code || prose
    };
    assert!(files.iter().all(|(path, _)| ours(path)), "only ignis's own source and docs");
    let code = files.iter().filter(|(path, _)| !path.ends_with(".md")).map(|(_, body)| body.len()).sum::<usize>();
    let share = code as f64 / text.len() as f64;
    assert!((0.5..0.7).contains(&share), "code and prose take turns: code is {share:.2} of the bytes");
    assert_eq!(files.iter().map(|f| f.0).collect::<BTreeSet<_>>().len(), files.len(), "no file twice");
    assert_eq!(files.iter().map(|f| f.1).collect::<BTreeSet<_>>().len(), files.len(), "no two files alike");
    assert!(bank::COMMIT.len() == 40 && bank::COMMIT.chars().all(|c| c.is_ascii_hexdigit()), "one commit, whole");
}

/// No read of the bench repeats any of the bank: the tokens it holds are
/// more than the longest read, counted from below without the model's
/// tokenizer (its pre-tokenizer splits at whitespace and every token is one
/// piece of a split, so each whitespace-separated word is a token at least),
/// and its text is not a shorter text tiled: its least period is its length.
#[test]
fn the_bank_has_no_repeat_period_shorter_than_the_longest_read() {
    let text = bank::text().unwrap();
    let words = text.split_whitespace().count();
    assert!(words > LONGEST_READ, "{words} words, fewer than a {LONGEST_READ}-token read");
    assert!(bank::TOKENS >= words, "the tokens counted when it was built, {}, are at least its words, {words}", bank::TOKENS);
    // The prefix function's last value is the longest proper border; the least period is the length less it.
    let bytes = text.as_bytes();
    let mut border = vec![0usize; bytes.len()];
    for i in 1..bytes.len() {
        let mut k = border[i - 1];
        while k > 0 && bytes[i] != bytes[k] {
            k = border[k - 1];
        }
        if bytes[i] == bytes[k] {
            k += 1;
        }
        border[i] = k;
    }
    let period = bytes.len() - border[bytes.len() - 1];
    assert_eq!(period, bytes.len(), "the bank is a text of {period} bytes repeated");
}

/// None of Qwen4-35B-A3B's control tokens is in the bank, which its tokenizer
/// would read as the control token in a prompt: the 33 its tokenizer adds.
#[test]
fn the_bank_holds_none_of_the_tokenizers_control_tokens() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../artifact/tests/fixtures/qwen4_35b_a3b_work/frontend/tokenizer.json");
    let tokenizer: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let controls: Vec<&str> = tokenizer["added_tokens"].as_array().unwrap().iter().map(|t| t["content"].as_str().unwrap()).collect();
    assert_eq!(controls.len(), 33);
    let text = bank::text().unwrap();
    for control in controls {
        assert!(!text.contains(control), "{control}");
    }
}

/// A tokenizer of whole words, each word an id of its own: raw text and a
/// user message alike, with no template's tokens around them.
#[derive(Default)]
struct Words {
    ids: Mutex<HashMap<String, u32>>,
    words: Mutex<Vec<String>>,
}

impl PromptTemplate for Words {
    fn encode_user_message(&self, content: &str) -> Result<Vec<u32>, String> {
        self.encode_text(content)
    }

    fn decode(&self, ids: &[u32]) -> Result<String, String> {
        let words = self.words.lock().unwrap();
        Ok(ids.iter().map(|&id| words[id as usize].as_str()).collect::<Vec<_>>().join(" "))
    }

    fn encode_text(&self, text: &str) -> Result<Vec<u32>, String> {
        let (mut ids, mut words) = (self.ids.lock().unwrap(), self.words.lock().unwrap());
        Ok(text
            .split_whitespace()
            .map(|word| {
                *ids.entry(word.to_string()).or_insert_with(|| {
                    words.push(word.to_string());
                    words.len() as u32 - 1
                })
            })
            .collect())
    }
}

/// A prompt longer than the bank is refused, naming the bank's tokens, where
/// its window would read part of the bank twice; the run's other prompts are
/// windows of the bank, each starting elsewhere.
#[test]
fn a_prompt_longer_than_the_bank_is_refused_and_the_others_are_windows_of_it() {
    let text: String = (0..1000).map(|i| format!("w{i}\n")).collect();
    let sets = [
        PromptSetSpec { label: "alone", count: 2, target_tokens: 50, suffix: "" },
        PromptSetSpec { label: "read alone", count: 1, target_tokens: 1001, suffix: "" },
        PromptSetSpec { label: "read alone", count: 1, target_tokens: 1000, suffix: "" },
    ];
    let cut = bank::cut(&Words::default(), &text, &sets).expect("the run is cut");
    assert_eq!(cut[1].as_ref().unwrap_err(), "the text bank holds 1000 tokens: a 1001-token prompt would read part of it twice");
    let alone = cut[0].as_ref().unwrap();
    let whole = cut[2].as_ref().unwrap();
    let bank: Vec<String> = (0..1000).map(|i| format!("w{i}")).collect();
    let mut firsts = BTreeSet::new();
    for prompt in alone.prompts.iter().chain(&whole.prompts) {
        let words: Vec<&str> = prompt.split_whitespace().collect();
        let first: usize = words[0][1..].parse().unwrap();
        let window: Vec<String> = (0..words.len()).map(|k| bank[(first + k) % bank.len()].clone()).collect();
        assert_eq!(words, window, "a window of the bank");
        firsts.insert(first);
    }
    assert_eq!(firsts.len(), 3, "each prompt starts elsewhere");
    assert_eq!(whole.prompts[0].split_whitespace().count(), 1000, "the whole bank, once");
}
