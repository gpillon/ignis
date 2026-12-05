//! Reference drafts for a DFlash2 drafter, and the rule ignis's are held to
//! (GitHub #814): given the same text, ignis proposes what a reference
//! implementation of the drafter proposes, a difference allowed only at a
//! near tie.
//!
//! The reference is a file, so that any implementation can produce it: the
//! drafter's publisher's own code (owed: running it waits on the owner's
//! yes), or meanwhile ignis's FP64 oracle of the published architecture
//! (`crates/core/examples/qwen4_dflash2_reference.rs`), which is **not** the
//! publisher's code and says so in its `producer`.
//!
//! # The file (`ignis-dflash2-reference-v1`)
//!
//! One JSON object:
//!
//! ```text
//! {
//!   "format": "ignis-dflash2-reference-v1",
//!   "producer": "what computed it, in words",
//!   "publisher": false,            // true only for the publisher's own code
//!   "drafter": {"model_id": .., "weights_id": ..},   // the converted drafter it ran
//!   "target": {"model_id": .., "content_hash": ..},  // whose embedding and head it used
//!   "taps": "the recorded inputs it read (the dump's directory and its manifest's text)",
//!   "window": 7,                   // drafts a record proposes
//!   "records": [
//!     {"text": "code0", "position": 1500, "anchor": 1234,
//!      "drafts": [7 token ids],
//!      "candidates": [[16 token ids] per draft column],
//!      "scores": [[16 numbers] per draft column],
//!      "logits": [[16 numbers] per draft column],                       // optional
//!      "runners_up": [[[token id, logit, score] x 16] per draft column]} // optional
//!   ]
//! }
//! ```
//!
//! A record is one proposal: the drafter's window holds the text's taps at
//! positions before `position` (its last `sliding_window` of them), and its
//! block is `anchor` at `position` and mask tokens after it. `drafts` are
//! what it proposes; `candidates[s]` are draft column `s`'s top-16 tokens of
//! the head, in its descending order, and `scores[s][i]` is the selector's
//! score of `candidates[s][i]` after the reference's own pick at column
//! `s - 1` (after the anchor at column 0): the row its walk took `drafts[s]`
//! from. `logits[s][i]` is the head's logit of `candidates[s][i]`, and
//! `runners_up[s]` the next 16 tokens of the head's order, each with its
//! logit and the score it would have had as a candidate. All are what the
//! near-tie rule reads; a reference that leaves the optional ones out grants
//! no near tie of the head's top 16.
//!
//! # The rule
//!
//! The drafts agree, or they agree up to a first column `s` where the
//! reference rates ignis's pick within [`NEAR_TIE_ULPS`] BF16 ulps of its own
//! -- ADR 0056's near tie for a moved pick, in ulps of the larger value:
//!
//! - ignis's pick among its candidates of column `s`: `scores[s][theirs] -
//!   scores[s][ours]` at most that many ulps;
//! - ignis's pick a runner-up of the head (its top 16 holds the reference's
//!   16th candidate instead): the 16th candidate's logit at most that many
//!   ulps above the pick's, which the head's top 16 left out at a near tie,
//!   and the pick's score as a candidate within that many ulps of the
//!   reference's pick's.
//!
//! Columns after the first difference follow other predecessors, so they are
//! not compared.

use std::path::Path;

use serde_json::{json, Value};

/// The format a reference file names.
pub const FORMAT: &str = "ignis-dflash2-reference-v1";

/// The candidates of a draft column the file lists.
pub const CANDIDATES: usize = 16;

/// How far apart, in BF16 ulps of the larger score, the reference may rate
/// its pick and ignis's for them to differ: ADR 0056's near tie for a moved
/// pick on Qwen4-35B-A3B (`tests/support/logit_drift.rs` `PICK_GAP_ULPS`).
pub const NEAR_TIE_ULPS: f32 = 16.0;

/// Who made a reference and of what.
#[derive(Debug, Clone, PartialEq)]
pub struct Provenance {
    pub producer: String,
    pub publisher: bool,
    pub drafter: Value,
    pub target: Value,
    pub taps: String,
}

/// One proposal of the reference.
#[derive(Debug, Clone, PartialEq)]
pub struct Record {
    pub text: String,
    pub position: u64,
    pub anchor: u32,
    pub drafts: Vec<u32>,
    pub candidates: Vec<Vec<u32>>,
    pub scores: Vec<Vec<f32>>,
    /// The candidates' head logits, per column; empty where the file has none.
    pub logits: Vec<Vec<f32>>,
    /// The head's next 16 tokens per column, each with its logit and its score as a candidate;
    /// empty where the file has none.
    pub runners_up: Vec<Vec<(u32, f32, f32)>>,
}

/// A reference file's content.
#[derive(Debug, Clone, PartialEq)]
pub struct Reference {
    pub provenance: Provenance,
    pub window: u32,
    pub records: Vec<Record>,
}

/// How ignis's drafts stand against a record.
#[derive(Debug, Clone, PartialEq)]
pub enum Verdict {
    /// Every draft is the reference's.
    Same,
    /// The first difference, at `column`, is a near tie of the reference's:
    /// it rates the two `gap_ulps` apart.
    NearTie { column: usize, ours: u32, theirs: u32, gap_ulps: f32 },
    /// The first difference, at `column`, is no near tie, for `why`.
    Differs { column: usize, ours: u32, theirs: u32, why: String },
}

impl Verdict {
    /// Whether ignis's drafts are held to the reference: the same, or apart
    /// at a near tie.
    pub fn holds(&self) -> bool {
        !matches!(self, Verdict::Differs { .. })
    }
}

/// One BF16 ulp at `x`'s magnitude.
pub fn bf16_ulp(x: f32) -> f32 {
    let exponent = ((x.abs().to_bits() >> 23) & 0xff) as i32 - 127;
    2f32.powi(exponent - 7)
}

impl Record {
    /// ignis's `ours` drafts against this record ([module docs](self)).
    pub fn verdict(&self, ours: &[u32]) -> Verdict {
        let Some(column) = self.drafts.iter().zip(ours).position(|(a, b)| a != b) else {
            return Verdict::Same;
        };
        let (theirs, mine) = (self.drafts[column], ours[column]);
        let differs = |why: String| Verdict::Differs { column, ours: mine, theirs, why };
        let (Some(candidates), Some(scores)) = (self.candidates.get(column), self.scores.get(column)) else {
            return differs("the reference lists no candidates or scores for the column".to_owned());
        };
        let at = |token: u32| candidates.iter().position(|&c| c == token);
        let Some(t) = at(theirs) else {
            return differs(format!("the reference's pick {theirs} is not among its own candidates"));
        };
        let ulps = |high: f32, low: f32| (high - low) / bf16_ulp(high.abs().max(low.abs()));
        let st = scores[t];
        let so = match at(mine) {
            Some(o) => scores[o],
            None => {
                // A runner-up of the head: its top 16 left the pick out at a near tie.
                let runner = self.runners_up.get(column).and_then(|r| r.iter().find(|(id, _, _)| *id == mine));
                let last = self.logits.get(column).and_then(|l| l.get(CANDIDATES - 1));
                let (Some(&(_, logit, score)), Some(&last)) = (runner, last) else {
                    return differs(format!("{mine} is not among the reference's candidates of the column, nor its runners-up"));
                };
                let left_out = ulps(last, logit);
                if left_out > NEAR_TIE_ULPS {
                    return differs(format!("the reference's head rates {mine} {left_out} BF16 ulps below its 16th candidate"));
                }
                score
            }
        };
        let gap_ulps = ulps(st, so);
        if gap_ulps <= NEAR_TIE_ULPS {
            Verdict::NearTie { column, ours: mine, theirs, gap_ulps }
        } else {
            differs(format!("the reference rates its pick {gap_ulps} BF16 ulps above ignis's"))
        }
    }
}

/// The leading `drafts` of a proposal at `position` of a recorded text that
/// the target's greedy picks accept (GitHub #813): `tokens` are the text,
/// `picks[i]` the target's greedy pick after `tokens[..=i]`. A draft is judged
/// against the pick only where the text before it is the drafts' own path,
/// each accepted draft the text's next token; where the text leaves that
/// path, or ends, before a draft is refused, the count is unknown: `None`.
pub fn accepted_by_picks(drafts: &[u32], position: usize, tokens: &[u32], picks: &[u32]) -> Option<usize> {
    for (j, &draft) in drafts.iter().enumerate() {
        if j > 0 && tokens.get(position + j) != Some(&drafts[j - 1]) {
            return None;
        }
        if draft != *picks.get(position + j)? {
            return Some(j);
        }
    }
    Some(drafts.len())
}

/// Anchors of a recorded text whose proposals of `drafts` drafts the
/// target's greedy picks judge whole (GitHub #813): positions whose token is
/// the target's pick after the text before it, as a served greedy round's
/// correction is, and whose next `drafts` tokens are its picks too, so that
/// [`accepted_by_picks`] is known whatever the drafts. At most `count`, taken
/// from the text's end back at least `spacing` apart, in ascending order.
pub fn greedy_anchors(tokens: &[u32], picks: &[u32], drafts: usize, count: usize, spacing: usize) -> Vec<usize> {
    let followed = |p: usize| (0..=drafts).all(|j| p + j >= 1 && tokens.get(p + j) == picks.get(p + j - 1));
    let mut anchors = Vec::new();
    let mut p = tokens.len().saturating_sub(drafts + 1);
    while anchors.len() < count && p >= 1 {
        if followed(p) {
            anchors.push(p);
            p = p.saturating_sub(spacing.max(1));
        } else {
            p -= 1;
        }
    }
    anchors.reverse();
    anchors
}

fn field<'a>(value: &'a Value, name: &str, at: &str) -> Result<&'a Value, String> {
    value.get(name).filter(|v| !v.is_null()).ok_or_else(|| format!("{at} states no {name}"))
}

fn ids(value: &Value, name: &str, at: &str) -> Result<Vec<u32>, String> {
    field(value, name, at)?
        .as_array()
        .and_then(|a| a.iter().map(|v| v.as_u64().and_then(|n| u32::try_from(n).ok())).collect())
        .ok_or_else(|| format!("{at}'s {name} is no list of token ids"))
}

impl Reference {
    /// The reference in `text`, refused by name when it is not this format,
    /// or a record does not fit its window.
    pub fn parse(text: &str) -> Result<Self, String> {
        let root: Value = serde_json::from_str(text).map_err(|e| format!("the reference is no JSON: {e}"))?;
        let format = field(&root, "format", "the reference")?;
        if format.as_str() != Some(FORMAT) {
            return Err(format!("the reference's format is {format}, not {FORMAT}"));
        }
        let text_of = |name: &str| -> Result<String, String> {
            Ok(field(&root, name, "the reference")?.as_str().ok_or(format!("the reference's {name} is no text"))?.to_owned())
        };
        let provenance = Provenance {
            producer: text_of("producer")?,
            publisher: field(&root, "publisher", "the reference")?.as_bool().ok_or("the reference's publisher is no boolean")?,
            drafter: field(&root, "drafter", "the reference")?.clone(),
            target: field(&root, "target", "the reference")?.clone(),
            taps: text_of("taps")?,
        };
        let window = field(&root, "window", "the reference")?
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&n| n > 0)
            .ok_or("the reference's window is no count of drafts")?;
        let mut records = Vec::new();
        for (index, record) in field(&root, "records", "the reference")?.as_array().ok_or("the reference's records are no list")?.iter().enumerate() {
            let at = format!("record {index}");
            let drafts = ids(record, "drafts", &at)?;
            if drafts.len() != window as usize {
                return Err(format!("{at} proposes {} drafts, not the window's {window}", drafts.len()));
            }
            let columns = |name: &str| -> Result<&Vec<Value>, String> {
                let list = field(record, name, &at)?.as_array().ok_or(format!("{at}'s {name} is no list"))?;
                if list.len() != window as usize {
                    return Err(format!("{at} lists {} columns of {name}, not the window's {window}", list.len()));
                }
                Ok(list)
            };
            let mut candidates = Vec::new();
            for (s, column) in columns("candidates")?.iter().enumerate() {
                let row = ids(&json!({ "c": column }), "c", &format!("{at} column {s}"))?;
                if row.len() != CANDIDATES {
                    return Err(format!("{at} column {s} lists {} candidates, not {CANDIDATES}", row.len()));
                }
                candidates.push(row);
            }
            let mut scores = Vec::new();
            for (s, column) in columns("scores")?.iter().enumerate() {
                let row: Option<Vec<f32>> = column.as_array().and_then(|a| a.iter().map(|v| v.as_f64().map(|x| x as f32)).collect());
                let row = row.filter(|row| row.len() == CANDIDATES).ok_or(format!("{at} column {s}'s scores are not {CANDIDATES} numbers"))?;
                scores.push(row);
            }
            let mut logits = Vec::new();
            if record.get("logits").is_some_and(|v| !v.is_null()) {
                for (s, column) in columns("logits")?.iter().enumerate() {
                    let row: Option<Vec<f32>> = column.as_array().and_then(|a| a.iter().map(|v| v.as_f64().map(|x| x as f32)).collect());
                    logits.push(row.filter(|row| row.len() == CANDIDATES).ok_or(format!("{at} column {s}'s logits are not {CANDIDATES} numbers"))?);
                }
            }
            let mut runners_up = Vec::new();
            if record.get("runners_up").is_some_and(|v| !v.is_null()) {
                for (s, column) in columns("runners_up")?.iter().enumerate() {
                    let entry = |v: &Value| -> Option<(u32, f32, f32)> {
                        let e = v.as_array().filter(|e| e.len() == 3)?;
                        Some((u32::try_from(e[0].as_u64()?).ok()?, e[1].as_f64()? as f32, e[2].as_f64()? as f32))
                    };
                    let row: Option<Vec<(u32, f32, f32)>> = column.as_array().and_then(|a| a.iter().map(entry).collect());
                    runners_up.push(row.ok_or(format!("{at} column {s}'s runners-up are not [token, logit, score] triples"))?);
                }
            }
            records.push(Record {
                text: field(record, "text", &at)?.as_str().ok_or(format!("{at}'s text is no name"))?.to_owned(),
                position: field(record, "position", &at)?.as_u64().ok_or(format!("{at}'s position is no position"))?,
                anchor: ids(&json!({ "a": [field(record, "anchor", &at)?] }), "a", &at)?[0],
                drafts,
                candidates,
                scores,
                logits,
                runners_up,
            });
        }
        Ok(Self { provenance, window, records })
    }

    /// The reference at `path` ([`Reference::parse`]).
    pub fn read(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::parse(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// The file's text.
    pub fn to_json(&self) -> String {
        let records: Vec<Value> = self
            .records
            .iter()
            .map(|r| {
                let runners: Vec<Vec<Value>> =
                    r.runners_up.iter().map(|c| c.iter().map(|&(id, logit, score)| json!([id, logit, score])).collect()).collect();
                let mut record = json!({"text": r.text, "position": r.position, "anchor": r.anchor, "drafts": r.drafts,
                                        "candidates": r.candidates, "scores": r.scores});
                if !r.logits.is_empty() {
                    record["logits"] = json!(r.logits);
                }
                if !r.runners_up.is_empty() {
                    record["runners_up"] = json!(runners);
                }
                record
            })
            .collect();
        let p = &self.provenance;
        serde_json::to_string_pretty(&json!({
            "format": FORMAT, "producer": p.producer, "publisher": p.publisher, "drafter": p.drafter,
            "target": p.target, "taps": p.taps, "window": self.window, "records": records,
        }))
        .expect("a reference serializes")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record() -> Record {
        let candidates: Vec<Vec<u32>> = (0..3).map(|s| (0..16).map(|i| 100 * s + i).collect()).collect();
        // Column 1: candidate 0 at 20.0, candidate 1 at 20.0 - 2 ulps (one ulp at 20 is 0.125),
        // candidate 2 at 20.0 - 40 ulps.
        let mut scores = vec![vec![0.0f32; 16]; 3];
        scores[1][0] = 20.0;
        scores[1][1] = 20.0 - 2.0 * 0.125;
        scores[1][2] = 20.0 - 40.0 * 0.125;
        // Column 1's head: its 16th candidate at 10.0; runner-up 900 at 10.0 - 3 ulps (one ulp at 10 is
        // 0.0625) scoring 20.0 - 1 ulp as a candidate, 901 at 3 ulps scoring far below, 902 at 30 ulps.
        let mut logits = vec![vec![12.0f32; 16]; 3];
        logits[1][15] = 10.0;
        let mut runners_up = vec![Vec::new(); 3];
        runners_up[1] = vec![(900, 10.0 - 3.0 * 0.0625, 20.0 - 0.125), (901, 10.0 - 3.0 * 0.0625, 10.0), (902, 10.0 - 30.0 * 0.0625, 25.0)];
        Record { text: "t".into(), position: 9, anchor: 5, drafts: vec![0, 100, 200], candidates, scores, logits, runners_up }
    }

    /// The drafts agree, or part at a first column the reference rates as a
    /// near tie; past it nothing is compared, and a pick outside its
    /// candidates, or one it rates far below its own, is no near tie.
    #[test]
    fn ignis_is_held_to_the_reference_up_to_a_near_tie() {
        let r = record();
        assert_eq!(r.verdict(&[0, 100, 200]), Verdict::Same);
        let tie = r.verdict(&[0, 101, 999]);
        assert!(matches!(tie, Verdict::NearTie { column: 1, ours: 101, theirs: 100, gap_ulps } if gap_ulps == 2.0), "{tie:?}");
        assert!(tie.holds());
        let far = r.verdict(&[0, 102, 200]);
        assert!(matches!(&far, Verdict::Differs { column: 1, why, .. } if why.contains("40")), "{far:?}");
        let outside = r.verdict(&[999, 100, 200]);
        assert!(matches!(&outside, Verdict::Differs { column: 0, why, .. } if why.contains("not among")), "{outside:?}");
        assert!(!outside.holds());
        // A runner-up the head's top 16 left out at a near tie, scoring as a candidate within one.
        assert!(matches!(r.verdict(&[0, 900, 1]), Verdict::NearTie { column: 1, ours: 900, .. }));
        // Left out at a near tie, but scoring far below the reference's pick; left out far below.
        let low = r.verdict(&[0, 901, 1]);
        assert!(matches!(&low, Verdict::Differs { why, .. } if why.contains("above ignis's")), "{low:?}");
        let far_out = r.verdict(&[0, 902, 1]);
        assert!(matches!(&far_out, Verdict::Differs { why, .. } if why.contains("below its 16th")), "{far_out:?}");
    }

    /// A draft is judged against the target's greedy pick where the text
    /// before it is the drafts' own path; the count stops at the first draft
    /// the pick refuses, and is unknown where the text leaves the picks first.
    #[test]
    fn the_target_picks_accept_the_leading_drafts_along_the_text() {
        // Text 10 11 12 13 14 15; the target picks 12 after 11, 13 after 12, 99 after 13 (the text
        // goes on with 14 there), 15 after 14.
        let tokens = [10, 11, 12, 13, 14, 15];
        let picks = [11, 12, 13, 99, 15, 16];
        // At the anchor 11 (position 1): drafts 12 13 accepted, 7 refused (the target picks 99).
        assert_eq!(accepted_by_picks(&[12, 13, 7], 1, &tokens, &picks), Some(2));
        // The first draft refused.
        assert_eq!(accepted_by_picks(&[5, 13, 99], 1, &tokens, &picks), Some(0));
        // 12 13 99 all the target's picks: the third is judged after 13, the text's own path.
        assert_eq!(accepted_by_picks(&[12, 13, 99], 1, &tokens, &picks), Some(3));
        // Past 99 the text says 14, not the draft's 99: what the target picks after 99 is unknown.
        assert_eq!(accepted_by_picks(&[12, 13, 99, 15], 1, &tokens, &picks), None);
        // Past the text's end: unknown.
        assert_eq!(accepted_by_picks(&[16, 17], 5, &tokens, &picks), None);
        assert_eq!(accepted_by_picks(&[0, 17], 5, &tokens, &picks), Some(0));
    }

    /// An anchor is the target's pick, and so are the tokens its drafts
    /// stand for; anchors are taken from the end back, `spacing` apart.
    #[test]
    fn greedy_anchors_are_picks_followed_by_a_block_of_picks() {
        // Text 0..=11, each token the target's pick after the one before, but after 5 it picks 99.
        let tokens: Vec<u32> = (0..12).collect();
        let mut picks: Vec<u32> = (1..13).collect();
        picks[5] = 99;
        // Two drafts: 4 and 5 lead to 6, which is no pick; 6 is no pick itself; 10 and 11 run past the
        // text. So 1, 2, 3, 7, 8, 9.
        assert_eq!(greedy_anchors(&tokens, &picks, 2, 10, 1), vec![1, 2, 3, 7, 8, 9]);
        assert_eq!(greedy_anchors(&tokens, &picks, 2, 10, 2), vec![1, 3, 7, 9]);
        assert_eq!(greedy_anchors(&tokens, &picks, 2, 3, 2), vec![3, 7, 9]);
        assert_eq!(greedy_anchors(&tokens, &picks, 2, 0, 2), Vec::<usize>::new());
        // A text the target never follows has none.
        assert_eq!(greedy_anchors(&tokens, &[7; 12], 2, 10, 1), Vec::<usize>::new());
    }

    /// The file round-trips, and one that is not this format, or whose record
    /// does not fit its window, is refused by name.
    #[test]
    fn the_file_round_trips_and_a_wrong_one_is_refused_by_name() {
        let reference = Reference {
            provenance: Provenance {
                producer: "a test, not the publisher's code".into(),
                publisher: false,
                drafter: json!({"model_id": "d"}),
                target: json!({"model_id": "t"}),
                taps: "nowhere".into(),
            },
            window: 3,
            records: vec![record()],
        };
        let text = reference.to_json();
        assert_eq!(Reference::parse(&text).unwrap(), reference);
        let err = Reference::parse(&text.replace(FORMAT, "other-v9")).unwrap_err();
        assert!(err.contains("other-v9") && err.contains(FORMAT), "{err}");
        let err = Reference::parse(&text.replace("\"window\": 3", "\"window\": 4")).unwrap_err();
        assert!(err.contains("record 0") && err.contains("window's 4"), "{err}");
        let err = Reference::parse(&text.replace("\"publisher\": false,", "")).unwrap_err();
        assert!(err.contains("publisher"), "{err}");
    }
}
