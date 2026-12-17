//! GitHub #890: what Qwen4-35B-A3B's DFlash2 draft length writes a unit of
//! round time at one to four lanes, priced at the cost of a column and at
//! the rounds measured on the RTX 5090, replayed with the rule's own code
//! ([`DraftLength::allot`]) on recorded rounds (#882's replay, re-run).
//!
//! ```text
//! qwen4_draft_length_replay <rounds.csv> [--groups 20000] [--seed 890]
//! ```
//!
//! `<rounds.csv>` is `qwen4_dflash2_lengths`'s `rounds.csv` at `--cost 0`
//! (`text,round,extent,accepted,chances`): one lane's rounds, each verifying
//! the drafter's whole block of 7 with the chance it stated for each. A
//! lane alone replays every round; two to four lanes replay `--groups` rounds
//! of that many recorded rounds drawn at random (all texts, then code, chat
//! and prose alone, the kind by the text's name). Each round verifies the
//! window the rule allots of the drafts its width hands back under a row
//! budget of 8 or 16, commits each lane's anchor and its accepted drafts up
//! to that window, and takes the time the RTX 5090 measured for that width
//! and window ([`RoundCosts::QWEN4_DFLASH2_RTX5090`]). Nothing runs on a card.
//! The replay also counts the rounds where the rule's window is not the one
//! a plain reading of the measured times picks (`sum E / T` over the windows
//! handed back and measured): 0 is the rule priced as replayed.

use std::collections::BTreeMap;

use ignis_core::speculation::{flash_next_window, DraftLength, Proposed, RoundCosts};

struct Round {
    kind: &'static str,
    accepted: usize,
    chances: Vec<f32>,
}

/// The kind of text a recorded round's text name says.
fn kind(text: &str) -> &'static str {
    if text.contains("code") {
        "code"
    } else if text.contains("prose") || text.contains("en") {
        "prose"
    } else {
        "chat"
    }
}

fn rounds(path: &str) -> Result<Vec<Round>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut lines = text.lines();
    let header: Vec<&str> = lines.next().ok_or("an empty file")?.split(',').collect();
    let column = |name: &str| header.iter().position(|h| h.trim() == name).ok_or(format!("no `{name}` column"));
    let (text_at, extent_at, accepted_at, chances_at) = (column("text")?, column("extent")?, column("accepted")?, column("chances")?);
    let mut out = Vec::new();
    for line in lines.filter(|line| !line.trim().is_empty()) {
        let fields: Vec<&str> = line.split(',').collect();
        let field = |at: usize| fields.get(at).copied().ok_or(format!("a short line: {line}"));
        if field(extent_at)?.trim() != "7" {
            continue;
        }
        let chances =
            field(chances_at)?.split_whitespace().map(|c| c.parse::<f32>().map_err(|e| format!("{c}: {e}"))).collect::<Result<Vec<_>, _>>()?;
        let accepted = field(accepted_at)?.trim().parse().map_err(|e| format!("accepted: {e}"))?;
        out.push(Round { kind: kind(field(text_at)?), accepted, chances });
    }
    Ok(out)
}

/// splitmix64: the draws of a run, the same on every run with the same seed.
struct Draws(u64);

impl Draws {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// `count` distinct indices below `below`.
    fn sample(&mut self, below: usize, count: usize) -> Vec<usize> {
        let mut picked: Vec<usize> = Vec::with_capacity(count);
        while picked.len() < count {
            let at = (self.next() % below as u64) as usize;
            if !picked.contains(&at) {
                picked.push(at);
            }
        }
        picked
    }
}

/// A round's tokens at window `k` by its chances: 1, then each draft's joint chance.
fn expected(chances: &[f32], k: usize) -> f64 {
    let (mut sum, mut all) = (1.0, 1.0);
    for &chance in &chances[..k] {
        all *= f64::from(chance);
        sum += all;
    }
    sum
}

/// The window a plain reading of the measured times picks for `group`, of the `handed` drafts.
fn by_the_table(group: &[&Round], handed: usize) -> usize {
    let times = RoundCosts::QWEN4_DFLASH2_RTX5090.windows(group.len());
    let (mut best, mut rate) = (1, 0.0);
    for k in 1..=handed.min(times.len()) {
        let r = group.iter().map(|round| expected(&round.chances, k)).sum::<f64>() / f64::from(times[k - 1]);
        if r > rate {
            (best, rate) = (k, r);
        }
    }
    best
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = args.first().ok_or("usage: qwen4_draft_length_replay <rounds.csv> [--groups n] [--seed n]")?;
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let groups: usize = flag("--groups").map_or(Ok(20_000), |v| v.parse().map_err(|e| format!("--groups: {e}")))?;
    let seed: u64 = flag("--seed").map_or(Ok(890), |v| v.parse().map_err(|e| format!("--seed: {e}")))?;
    let all = rounds(path)?;
    println!("{} recorded rounds of 7 drafts; {groups} rounds a kind past one lane, seed {seed}", all.len());
    let table: &'static RoundCosts = &RoundCosts::QWEN4_DFLASH2_RTX5090;
    let measured = DraftLength::default().with_round_costs(Some(table));
    let policies = [
        ("column cost, budget 8 (before #890)", DraftLength::default(), 8u32),
        ("column cost, budget 16, 16 rows", DraftLength::default().with_rows(16), 16),
        ("measured rounds, budget 8", measured, 8),
        ("measured rounds, budget 16", measured, 16),
    ];
    let mut draws = Draws(seed);
    for lanes in 1..=4usize {
        let times = table.windows(lanes);
        let mut sets: BTreeMap<&str, Vec<Vec<&Round>>> = BTreeMap::new();
        for kind in ["all", "code", "chat", "prose"] {
            let pool: Vec<&Round> = all.iter().filter(|round| kind == "all" || round.kind == kind).collect();
            let set = if lanes == 1 {
                pool.iter().map(|&round| vec![round]).collect()
            } else {
                (0..groups).map(|_| draws.sample(pool.len(), lanes).into_iter().map(|at| pool[at]).collect()).collect()
            };
            sets.insert(kind, set);
        }
        let ms: Vec<String> = times.iter().enumerate().map(|(k, &t)| format!("{}:{:.2}", k + 1, f64::from(t) / 1000.0)).collect();
        println!("\n### {lanes} lane{} (ms by window: {})", if lanes == 1 { "" } else { "s" }, ms.join(" "));
        println!("| policy | all | code | chat | prose | mean window (all) | not the table's plain pick |");
        println!("|---|--:|--:|--:|--:|--:|--:|");
        let mut base: BTreeMap<&str, f64> = BTreeMap::new();
        for (name, rule, budget) in policies {
            let handed = flash_next_window(7, budget, lanes as u32) as usize;
            let mut cells = Vec::new();
            let (mut windows, mut counted, mut off_table) = (0usize, 0usize, 0usize);
            for kind in ["all", "code", "chat", "prose"] {
                let (mut tokens, mut micros) = (0.0f64, 0.0f64);
                for group in &sets[kind] {
                    let proposed: Vec<Proposed<'_>> =
                        group.iter().map(|round| Proposed { drafts: handed, chances: &round.chances[..handed], drawn: false }).collect();
                    let k = rule.allot(&proposed).into_iter().max().unwrap_or(0);
                    let window = rule.round_window(handed as u32, k, lanes as u32) as usize;
                    tokens += group.iter().map(|round| 1 + round.accepted.min(window)).sum::<usize>() as f64;
                    micros += f64::from(*times.get(window - 1).ok_or(format!("{lanes} lanes: window {window} not measured"))?);
                    if kind == "all" {
                        windows += window;
                        counted += 1;
                        if rule.round_costs().is_some() && window != by_the_table(group, handed) {
                            off_table += 1;
                        }
                    }
                }
                let rate = tokens / (micros / 1000.0);
                let first = *base.entry(kind).or_insert(rate);
                cells.push(format!("{rate:.4} ({:+.2}%)", (rate / first - 1.0) * 100.0));
            }
            let table_check = if rule.round_costs().is_some() { off_table.to_string() } else { "-".to_string() };
            println!("| {name} | {} | {:.2} | {table_check} |", cells.join(" | "), windows as f64 / counted as f64);
        }
    }
    Ok(())
}
