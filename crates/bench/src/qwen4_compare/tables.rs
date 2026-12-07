//! The tables: functions of the [`Record`] alone.

use super::*;

/// The drafting whose requests make the build's budget: the MTP head's, which
/// is the profile's, else the first measured.
pub(super) fn budget_drafting(record: &Record, build: usize) -> Option<Arm> {
    let measured = |arm: Arm| record.starts.iter().any(|s| s.build == build && s.arm() == arm && !s.figures.is_empty());
    [Drafting::Mtp, Drafting::Off, Drafting::Dflash2].into_iter().map(Arm::from).find(|&arm| measured(arm))
}

/// Everything the run says: what spoils it, which build is faster at what, and
/// where the time goes.
pub fn render(record: &Record) -> String {
    let mut out = format!("Qwen4-35B-A3B, {} to {}\n{}\n", record.started_at, record.finished_at, record.artifact);
    for build in &record.builds {
        out.push_str(&format!("{}: {}\n", build.name, build.server));
    }
    out.push_str(if record.simulated_16gb { "A 16 GB card, simulated by a VRAM budget.\n" } else { "The whole card.\n" });
    match &record.agent_requests {
        Ok(sent) => out.push_str(&format!("{sent} recorded agent requests.\n")),
        Err(e) => out.push_str(&format!("{e}: they were not measured.\n")),
    }
    let void = voids(record);
    if !void.is_empty() {
        out.push_str(&format!("\nVOID, the figures are no measurement:\n{}\n", void.iter().map(|v| format!("- {v}\n")).collect::<String>()));
    }
    let rows = ngram_lines(record);
    let mut arms: Vec<Arm> = record.starts.iter().map(Start::arm).collect();
    arms.sort_unstable();
    arms.dedup();
    for arm in arms {
        out.push_str(&format!("\n## Drafting: {}\n\n{}", arm.name(), figures(record, arm)));
        let drafts = drafts_table(record, arm);
        if !drafts.is_empty() {
            out.push_str(&format!("\n{drafts}"));
        }
    }
    if !rows.is_empty() {
        out.push_str(&format!("\nn-gram rows in RAM, by start:\n{rows}"));
    }
    for (of, title) in BUDGETS {
        out.push_str(&format!("\n## {title}\n\n"));
        let budgets: Vec<(String, Option<Budget>)> = record.builds.iter().enumerate().map(|(i, b)| (b.name.clone(), budget(record, i, of))).collect();
        if budgets.iter().any(|b| b.1.is_some()) {
            out.push_str(&chain_budget::table(&budgets));
        } else {
            out.push_str("No build says.\n");
        }
    }
    for (i, build) in record.builds.iter().enumerate() {
        if let Some(e) = record.starts.iter().filter(|s| s.build == i).find_map(|s| s.no_budget.as_ref()) {
            out.push_str(&format!("\n{} does not say where its time goes: {e}\n", build.name));
        }
        if let Some(e) = &build.no_kernels {
            out.push_str(&format!("\n{}: the GPU's work is not split by kernels: {e}\n", build.name));
        }
    }
    let errors: BTreeSet<String> = record
        .starts
        .iter()
        .flat_map(|s| s.errors.iter().map(|e| format!("{}, {}: {e}\n", record.builds[s.build].name, s.arm().name())))
        .collect();
    if !errors.is_empty() {
        out.push_str(&format!("\nNot measured:\n{}", errors.into_iter().collect::<String>()));
    }
    out
}

/// Each build's n-gram rows in RAM, one line a build: the rows of its starts in order.
fn ngram_lines(record: &Record) -> String {
    record
        .builds
        .iter()
        .enumerate()
        .filter_map(|(i, build)| {
            let mut rows: Vec<String> = record.starts.iter().filter(|s| s.build == i).filter_map(|s| s.ngram_rows).map(NgramRows::say).collect();
            let all = rows.len();
            rows.dedup();
            (all > 0).then(|| format!("- {}: {}\n", build.name, if rows.len() == 1 { format!("{all} starts, {}", rows[0]) } else { rows.join(", then ") }))
        })
        .collect()
}

fn voids(record: &Record) -> BTreeSet<String> {
    let mut void: BTreeSet<String> =
        record.starts.iter().flat_map(|s| s.void.iter().map(|v| format!("{}: {v}", record.builds[s.build].name))).collect();
    let held: BTreeSet<(u64, bool)> = record.starts.iter().filter_map(|s| s.ngram_rows).map(|r| (r.hot_bytes, r.whole_table)).collect();
    if held.len() > 1 {
        void.insert("the starts did not hold the same n-gram rows in RAM, so some read rows from disk that others had in RAM".to_string());
    }
    if record.smoke {
        void.insert("the smallest run, to see that the command works".to_string());
    }
    void
}

/// What a budget is of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Of {
    Writing,
    Reading,
    ShortPrompt,
}

const BUDGETS: [(Of, &str); 3] = [
    (Of::Writing, "Where the time goes: writing, a token"),
    (Of::Reading, "Where the time goes: the first token of a long prompt"),
    (Of::ShortPrompt, "Where the time goes: the first token of a short prompt"),
];

/// The build's budget, its starts together.
fn budget(record: &Record, build: usize, of: Of) -> Option<Budget> {
    let arm = budget_drafting(record, build)?;
    let spent: Vec<&Spent> = record
        .starts
        .iter()
        .filter(|s| s.build == build && s.arm() == arm)
        .flat_map(|s| match of {
            Of::Writing => &s.writing,
            Of::Reading => &s.reading,
            Of::ShortPrompt => &s.short,
        })
        .collect();
    // The trace's prompt is a long one: a short prompt's kernels are not
    // assumed to share the GPU as a long one's do.
    let kernels = record.builds[build].kernels.clone().unwrap_or_default();
    let shares = match of {
        Of::Writing => kernels.writing,
        Of::Reading => kernels.reading,
        Of::ShortPrompt => Shares::new(),
    };
    (!spent.is_empty()).then(|| Budget::new(&spent, &shares))
}

/// One way of drafting: each measure's figure by build, the mean of its
/// starts, and how far apart they were.
pub(super) fn figures(record: &Record, arm: Arm) -> String {
    let starts: Vec<&Start> = record.starts.iter().filter(|s| s.arm() == arm).collect();
    let mut out = String::new();
    for start in &starts {
        if let Some(refusal) = &start.skipped {
            out.push_str(&format!("{} does not have it, so it was skipped: {refusal}
", record.builds[start.build].name));
        }
    }
    let mut measures: Vec<(&str, Unit)> = Vec::new();
    for figure in starts.iter().flat_map(|s| &s.figures) {
        if !measures.iter().any(|m| m.0 == figure.measure) {
            measures.push((&figure.measure, figure.unit));
        }
    }
    if measures.is_empty() {
        return out;
    }
    let names: Vec<&str> = record.builds.iter().map(|b| b.name.as_str()).collect();
    let pair = names.len() == 2;
    out.push_str("In brackets, how far apart a build's starts were.

| measure |");
    names.iter().for_each(|name| out.push_str(&format!(" {name} |")));
    out.push_str(&if pair { format!(" {} against {} |
", names[1], names[0]) } else { "
".to_string() });
    out.push_str(&format!("|---|{}
", "--:|".repeat(names.len() + usize::from(pair))));
    for (measure, unit) in measures {
        let stats: Vec<Option<ArmStat>> = (0..names.len())
            .map(|build| {
                let of_build = starts.iter().enumerate().filter(|(_, s)| s.build == build);
                let values: Vec<(usize, f64)> =
                    of_build.flat_map(|(turn, s)| s.figures.iter().filter(|f| f.measure == measure).map(move |f| (turn, f.value))).collect();
                ArmStat::of(&values)
            })
            .collect();
        out.push_str(&format!("| {measure}, {} |", if unit == Unit::Seconds { "s" } else { "tok/s" }));
        for stat in &stats {
            out.push_str(&stat.as_ref().map_or(" - |".to_string(), |stat| format!(" {} |", shown(stat, unit))));
        }
        if pair {
            out.push_str(&match &stats[..] {
                [Some(base), Some(new)] => format!(" {} |", verdict(new, base, unit)),
                _ => " - |".to_string(),
            });
        }
        out.push('\n');
    }
    out
}

/// GitHub #829: one way of drafting's drafts, by phase and build, a build's
/// starts summed: the rounds, the tokens a round commits, and of the rounds
/// that verified a draft at each position, the share that committed it.
/// Empty where no start counted any.
pub(super) fn drafts_table(record: &Record, arm: Arm) -> String {
    let starts: Vec<&Start> = record.starts.iter().filter(|s| s.arm() == arm).collect();
    let mut phases: Vec<&str> = Vec::new();
    for d in starts.iter().flat_map(|s| &s.drafted) {
        if !phases.contains(&d.what.as_str()) {
            phases.push(&d.what);
        }
    }
    if phases.is_empty() {
        return String::new();
    }
    let positions =
        starts.iter().flat_map(|s| &s.drafted).map(|d| d.verified_at.iter().rposition(|&n| n > 0).map_or(0, |j| j + 1)).max().unwrap_or(0);
    let mut out = "Drafts by position: of the rounds that verified a draft there, the share that committed it.\n\n| written | build | rounds | tokens a round |".to_string();
    (1..=positions).for_each(|j| out.push_str(&format!(" {j} |")));
    out.push_str(&format!("\n|---|---|--:|--:|{}\n", "--:|".repeat(positions)));
    for what in phases {
        for (b, build) in record.builds.iter().enumerate() {
            let of: Vec<&Drafted> = starts.iter().filter(|s| s.build == b).flat_map(|s| &s.drafted).filter(|d| d.what == what).collect();
            let rounds: u64 = of.iter().map(|d| d.rounds).sum();
            if rounds == 0 {
                continue;
            }
            let sum = |pick: fn(&Drafted) -> &Vec<u64>, j: usize| -> u64 { of.iter().map(|d| pick(d).get(j).copied().unwrap_or(0)).sum() };
            let committed: u64 = (0..positions).map(|j| sum(|d| &d.committed_at, j)).sum();
            out.push_str(&format!("| {what} | {} | {rounds} | {:.2} |", build.name, 1.0 + committed as f64 / rounds as f64));
            for j in 0..positions {
                let verified = sum(|d| &d.verified_at, j);
                out.push_str(&if verified == 0 { " - |".to_string() } else { format!(" {:.2} |", sum(|d| &d.committed_at, j) as f64 / verified as f64) });
            }
            out.push('\n');
        }
    }
    out
}

fn shown(stat: &ArmStat, unit: Unit) -> String {
    let value = if unit == Unit::Seconds { format!("{:.3}", stat.mean) } else { format!("{:.1}", stat.mean) };
    match stat.legs.len() {
        1 => format!("{value} (one start)"),
        _ => format!("{value} ({:.1}%)", 100.0 * stat.leg_range() / stat.mean),
    }
}

/// Whether `new` is faster: a difference the starts' own spread covers is none.
fn verdict(new: &ArmStat, base: &ArmStat, unit: Unit) -> String {
    let c = compare(new, base);
    let change = format!("{:+.1}%", 100.0 * c.change);
    if new.legs.len() < 2 || base.legs.len() < 2 {
        return format!("{change}, too few starts to say");
    }
    match (c.change.abs() > c.spread, (c.change > 0.0) == (unit == Unit::TokensPerSecond)) {
        (false, _) => format!("{change}, the same within {:.1}%", 100.0 * c.spread),
        (true, true) => format!("**faster**, {change}"),
        (true, false) => format!("**slower**, {change}"),
    }
}

/// 0 for a run whose figures count and are all there, 1 otherwise.
pub fn exit_code(record: &Record) -> u8 {
    u8::from(!voids(record).is_empty() || record.starts.iter().any(|s| !s.errors.is_empty()))
}
