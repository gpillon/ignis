//! A model's draft vocabulary (GitHub #829): the token ids whose head rows a
//! draft step scores, beside the load's context rows, in place of the whole
//! head (`kernel/src/flash_next/draft_vocab.h`).
//!
//! The list is made at the model's conversion: every token id of the MTP
//! head's conversion corpus, the tokenizer's first 65,536 ids (a byte-level
//! BPE numbers its tokens in the order it learned their merges, the most
//! frequent first) and every added token of its tokenizer
//! (`tools/flash-next-mtp/draft_vocab.py`). It is kept in this crate as text
//! and built into the program for the model it was made for, which a load
//! names by its model id: a model without one drafts over the whole head, as
//! before. A list that cannot be read is refused by name at the start, never
//! taken in part.
//!
//! The text: `#` comment lines, one `vocab <n>` line naming the vocabulary the
//! ids are of, then the ids in ascending order, each as its gap from the one
//! before (the first, the id itself), decimal, separated by white space.

use std::sync::OnceLock;

/// The load's context rows beside the list (the leaf's `kContextRows`): a
/// list leaves at least these rows of the head out, or it saves nothing.
pub const CONTEXT_ROWS: u32 = 1024;
/// The fewest ids a list holds: a DFlash2 draft step's 16 candidates (the
/// leaf's `kMaxTop`).
pub const MIN_IDS: usize = 16;

/// A draft vocabulary, read and checked: its ids in the list's order.
#[derive(Clone, PartialEq, Eq)]
pub struct DraftVocab {
    name: &'static str,
    ids: Vec<i32>,
}

impl std::fmt::Debug for DraftVocab {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DraftVocab({}, {} ids)", self.name, self.ids.len())
    }
}

/// Qwen4-35B-A3B's list.
const QWEN4_35B_A3B: (&str, &str) =
    ("qwen4_35b_a3b.draft-vocab.txt", include_str!("../data/qwen4_35b_a3b.draft-vocab.txt"));

impl DraftVocab {
    /// The list `text` (named `name` in a refusal) for a head of `vocab`
    /// rows: refused by name when a token is not a number, when it names
    /// another vocabulary or none, when an id is outside the vocabulary or
    /// there twice (a gap of 0), when it holds fewer than [`MIN_IDS`] ids or
    /// leaves fewer than [`CONTEXT_ROWS`] rows of the head out.
    pub fn parse(name: &'static str, text: &str, vocab: u32) -> Result<Self, String> {
        let refused = |why: String| format!("the draft vocabulary {name}: {why}");
        let mut stated = None;
        let mut ids: Vec<i32> = Vec::new();
        for (at, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some(rest) = line.strip_prefix("vocab ") {
                if stated.is_some() || !ids.is_empty() {
                    return Err(refused(format!("line {}: a `vocab` line after the first or after an id", at + 1)));
                }
                let n: u32 = rest.trim().parse().map_err(|_| refused(format!("line {}: `{line}` names no vocabulary", at + 1)))?;
                if n != vocab {
                    return Err(refused(format!("its ids are of a vocabulary of {n}; the model's head has {vocab} rows")));
                }
                stated = Some(n);
                continue;
            }
            if stated.is_none() {
                return Err(refused(format!("line {}: an id before the `vocab` line", at + 1)));
            }
            for token in line.split_whitespace() {
                let gap: u64 =
                    token.parse().map_err(|_| refused(format!("line {}: `{token}` is not a gap between token ids", at + 1)))?;
                let id = ids.last().map_or(gap, |&last| last as u64 + gap);
                if !ids.is_empty() && gap == 0 {
                    return Err(refused(format!("line {}: token id {id} is there twice (a gap of 0)", at + 1)));
                }
                if id >= u64::from(vocab) {
                    return Err(refused(format!("line {}: token id {id} is outside the vocabulary of {vocab}", at + 1)));
                }
                ids.push(id as i32);
            }
        }
        if stated.is_none() {
            return Err(refused("no `vocab` line names the vocabulary its ids are of".to_owned()));
        }
        if ids.len() < MIN_IDS {
            return Err(refused(format!("{} token ids, fewer than the {MIN_IDS} a draft step's candidates take", ids.len())));
        }
        if ids.len() as u64 + u64::from(CONTEXT_ROWS) > u64::from(vocab) {
            return Err(refused(format!(
                "{} token ids and {CONTEXT_ROWS} context rows are more rows than the head's {vocab}: it saves nothing",
                ids.len()
            )));
        }
        Ok(Self { name, ids })
    }

    /// The list built in for the model `model_id`, checked against its head
    /// of `vocab` rows; `None` for a model that has none.
    pub fn of_model(model_id: &str, vocab: u32) -> Result<Option<&'static DraftVocab>, String> {
        // Read once, against the vocabulary it names; held to the model's below.
        static QWEN4: OnceLock<Result<(DraftVocab, u32), String>> = OnceLock::new();
        if model_id != ignis_artifact::flash_next::QWEN4_35B_A3B_MODEL_ID {
            return Ok(None);
        }
        let (name, text) = QWEN4_35B_A3B;
        let (list, of) = QWEN4
            .get_or_init(|| {
                let stated = stated_vocab(text).ok_or_else(|| format!("the draft vocabulary {name}: no `vocab` line"))?;
                Ok((Self::parse(name, text, stated)?, stated))
            })
            .as_ref()
            .map_err(Clone::clone)?;
        if *of != vocab {
            return Err(format!(
                "the draft vocabulary {name} is of a vocabulary of {of}; {model_id}'s head has {vocab} rows"
            ));
        }
        Ok(Some(list))
    }

    pub fn name(&self) -> &'static str {
        self.name
    }

    /// The ids, in the list's order.
    pub fn ids(&self) -> &[i32] {
        &self.ids
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
}

/// The vocabulary a list's `vocab` line names, if it reads.
fn stated_vocab(text: &str) -> Option<u32> {
    text.lines().map(str::trim).find_map(|line| line.strip_prefix("vocab ")).and_then(|n| n.trim().parse().ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn list(body: &str) -> String {
        format!("# a list\nvocab 2000\n{body}\n")
    }

    /// `n` ids 0, 3, 6, ... as their gaps.
    fn ids(n: u32) -> String {
        (0..n).map(|i| if i == 0 { "0" } else { "3" }).collect::<Vec<_>>().join(" ")
    }

    #[test]
    fn a_list_is_its_ids_in_order_whatever_the_lines() {
        let text = format!("# made by a tool\n\nvocab 2000\n{}\n# a comment between\n  1000   4\n", ids(16));
        let v = DraftVocab::parse("t.txt", &text, 2000).expect("a list");
        assert_eq!(v.len(), 18);
        assert_eq!(&v.ids()[..3], &[0, 3, 6]);
        assert_eq!(&v.ids()[16..], &[1045, 1049]);
    }

    #[test]
    fn a_list_that_cannot_be_read_is_refused_by_name() {
        let cases = [
            (list(&format!("{} x7", ids(16))), "`x7` is not a gap between token ids"),
            (list(&format!("{} -2", ids(16))), "`-2` is not a gap"),
            (list(&format!("{} 1955", ids(16))), "token id 2000 is outside the vocabulary of 2000"),
            (list(&format!("{} 0", ids(16))), "token id 45 is there twice"),
            (list(&ids(15)), "15 token ids, fewer than the 16"),
            (ids(16), "an id before the `vocab` line"),
            ("# nothing\n".to_owned(), "no `vocab` line"),
            (format!("vocab 1999\n{}", ids(16)), "a vocabulary of 1999; the model's head has 2000 rows"),
            (format!("vocab 2000\nvocab 2000\n{}", ids(16)), "a `vocab` line after the first"),
            (format!("vocab two\n{}", ids(16)), "names no vocabulary"),
        ];
        for (text, why) in cases {
            let err = DraftVocab::parse("t.txt", &text, 2000).expect_err(why);
            assert!(err.starts_with("the draft vocabulary t.txt: "), "{err}");
            assert!(err.contains(why), "{err} -- wanted {why}");
        }
        let most = format!("vocab 2000\n0 {}", vec!["1"; 976].join(" "));
        let err = DraftVocab::parse("t.txt", &most, 2000).expect_err("too many");
        assert!(err.contains("977 token ids and 1024 context rows"), "{err}");
    }

    #[test]
    fn qwen4_has_its_list_and_flash_next_none() {
        let v = DraftVocab::of_model("qwen4-35b-a3b", 248_320).expect("readable").expect("Qwen4-35B-A3B has one");
        assert_eq!(v.name(), "qwen4_35b_a3b.draft-vocab.txt");
        assert_eq!(v.len(), 81_878, "the conversion corpus's ids, the tokenizer's first 65,536 and its 33 added tokens");
        // The chat markup a reply writes: <|im_end|>, <tool_call>, </tool_call>, <think>, </think>.
        for id in [248_046, 248_058, 248_059, 248_068, 248_069] {
            assert!(v.ids().contains(&id), "{id}");
        }
        assert!(v.ids().windows(2).all(|w| w[0] < w[1]), "in id order");
        assert_eq!(DraftVocab::of_model("qwen3.8-flash-next", 248_320), Ok(None));
        assert_eq!(DraftVocab::of_model("qwen3.8-27b", 248_320), Ok(None));
        let other = DraftVocab::of_model("qwen4-35b-a3b", 200_000).expect_err("another vocabulary");
        assert!(other.contains("qwen4_35b_a3b.draft-vocab.txt"), "{other}");
    }
}
