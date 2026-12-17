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
    // GitHub #850: a build on an artifact of its own is named with it.
    let own = record.builds.iter().any(|b| b.artifact(record) != record.artifact);
    let artifact = if own { "Each build on its own artifact." } else { record.artifact.as_str() };
    let mut out = format!("Qwen4-35B-A3B, {} to {}\n{artifact}\n", record.started_at, record.finished_at);
    for build in &record.builds {
        let on = if own { format!(", on {}", build.artifact(record)) } else { String::new() };
        out.push_str(&format!("{}: {}{on}\n", build.name, build.server));
    }
    out.push_str(match record.small_card() {
        Some(SmallCard::Gb16) => SIXTEEN_GB,
        Some(SmallCard::Gb12) => TWELVE_GB,
        None => "The whole card.\n",
    });
    match &record.agent_requests {
        Ok(sent) => out.push_str(&format!("{sent} recorded agent requests.\n")),
        Err(e) => out.push_str(&format!("{e}: they were not measured.\n")),
    }
    out.push_str(&match record.prompts {
        Prompts::Bank => format!(
            "The long prompts are windows of the text bank, {} files of ignis's source and docs at {}, {} tokens (each prompt's sha256 is in the record).\n",
            crate::bank::MANIFEST.lines().count(),
            &crate::bank::COMMIT[..8],
            grouped(crate::bank::TOKENS as u64)
        ),
        Prompts::Synthetic => "The long prompts are the filler generator's words.\n".to_string(),
    });
    let void = voids(record);
    if !void.is_empty() {
        out.push_str(&format!("\nVOID, the figures are no measurement:\n{}\n", void.iter().map(|v| format!("- {v}\n")).collect::<String>()));
    }
    let rows = ngram_lines(record);
    let mut arms: Vec<Arm> = record.starts.iter().map(Start::arm).collect();
    arms.sort_unstable();
    arms.dedup();
    let differ: String = arms
        .iter()
        .flat_map(|&arm| answers(record, arm))
        .filter(|c| !c.differ.is_empty())
        .map(|c| format!("- {}, {}, against {}: {}\n", c.build, c.arm.name(), c.against, c.differ.join(", ")))
        .collect();
    if !differ.is_empty() {
        out.push_str(&format!("\n{ANSWERS_DIFFER}\n{differ}"));
    }
    for arm in arms {
        out.push_str(&format!("\n## Drafting: {}\n\n{}", arm.name(), figures(record, arm)));
        let drafts = drafts_table(record, arm);
        if !drafts.is_empty() {
            out.push_str(&format!("\n{drafts}"));
        }
        out.push_str(&answer_lines(record, arm));
        out.push_str(&extra_section(record, arm));
    }
    out.push_str(&room_section(record));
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
    out.push_str(&stages_section(record));
    out.push_str(&moved_section(record));
    out.push_str(&graphs_section(record));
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

/// GitHub #929: what a run at `--16gb` loads.
const SIXTEEN_GB: &str = "A 16 GB card's plan, simulated by a VRAM budget: the RTX 5060 Ti 16 GB's under Linux, less its CUDA context, \
plus this host's, on the rtx-16gb profile at 262,144 tokens and 4 lanes.\n";

/// GitHub #936: what a run at `--12gb` loads.
const TWELVE_GB: &str = "A 12 GB card's plan, simulated by a VRAM budget: the RTX 5070's under Linux (11.81 GB), less its CUDA \
context (the RTX 5060 Ti 16 GB's, the RTX 5070's not recorded), plus this host's, on the rtx-12gb profile at 262,144 tokens, \
4 lanes and a 4,096-token chunk.\n";

/// GitHub #929: the prompt read stage by stage, one table for each cold
/// prompt the starts under the profiler read alone: each build's stages in ms
/// of the trace with their share of the read, and each projected onto the
/// RTX 5060 Ti 16 GB by its class. Empty where no build read one.
fn stages_section(record: &Record) -> String {
    fn read_of(build: &Build) -> &[Read] {
        build.kernels.as_ref().map_or(&[][..], |k| &k.reads[..])
    }
    let lengths: BTreeSet<u32> = record.builds.iter().flat_map(|b| read_of(b).iter().map(|r| r.tokens)).collect();
    let mut out = String::new();
    let order = chain_budget::group_names();
    for tokens in lengths {
        let reads: Vec<(&str, &Read)> =
            record.builds.iter().filter_map(|b| read_of(b).iter().find(|r| r.tokens == tokens).map(|r| (b.name.as_str(), r))).collect();
        let onto = reads.iter().find_map(|r| r.1.onto.clone()).unwrap_or_else(|| "a smaller card".to_string());
        out.push_str(&format!(
            "\n## The prompt read, stage by stage: {} tokens, cold\n\nEach build's start under the profiler, the prompt read alone: each stage's ms of the trace (each instant \
split evenly among the kernels at work in it), its share of the read, and the stage projected onto the {onto} by its class (compute: its \
grid's waves over the card's SMs at its clock; memory: at its memory's bandwidth; fixed: as it is), the expert copies at its link, beside \
the work.\n\n| stage | class |",
            grouped(u64::from(tokens))
        ));
        for (name, _) in &reads {
            out.push_str(&format!(" {name}, ms | {name} on the {onto}, ms |"));
        }
        out.push_str(&format!("\n|---|---|{}\n", "--:|--:|".repeat(reads.len())));
        let mut stages: Vec<&str> = reads.iter().flat_map(|r| r.1.stages.iter().map(|s| s.name.as_str())).collect();
        stages.sort_by_key(|name| order.iter().position(|o| o == name));
        stages.dedup();
        let ms = |ms: f64| grouped(ms.round().max(0.0) as u64);
        let share = |of: f64, read: &Read| format!("{} ({:.0}%)", ms(of), 100.0 * of / read.span_ms);
        let projected = |of: Option<f64>| of.map_or("-".to_string(), ms);
        for stage in stages {
            fn of<'r>(read: &'r Read, stage: &str) -> Option<&'r chain_budget::Stage> {
                read.stages.iter().find(|s| s.name == stage)
            }
            let classes = reads.iter().find_map(|r| of(r.1, stage)).map_or(String::new(), |s| s.classes.iter().map(|c| c.as_str()).collect::<Vec<_>>().join(" and "));
            out.push_str(&format!("| {stage} | {classes} |"));
            for (_, read) in &reads {
                out.push_str(&match of(read, stage) {
                    Some(s) => format!(" {} | {} |", share(s.ms, read), projected(s.projected_ms)),
                    None => " - | - |".to_string(),
                });
            }
            out.push('\n');
        }
        let row = |label: &str, class: &str, cell: &dyn Fn(&Read) -> String| {
            let cells: String = reads.iter().map(|(_, read)| cell(read)).collect();
            format!("| {label} | {class} |{cells}\n")
        };
        out.push_str(&row("idle, waiting on the expert copies", "copies", &|r| format!(" {} | - |", share(r.idle_copies_ms, r))));
        // GitHub #951: the card's own copies (to the host, within its memory) and memsets, apart.
        let fixed = |r: &Read, ms_of: f64| format!(" {} | {} |", share(ms_of, r), r.onto.as_ref().map_or("-".to_string(), |_| ms(ms_of)));
        out.push_str(&row("idle, the card's own copies and memsets in flight", "fixed", &|r| fixed(r, r.idle_card_copies_ms)));
        out.push_str(&row("idle, nothing in flight", "fixed", &|r| fixed(r, r.idle_ms)));
        // GitHub #951: how its chunks ran, and the graphs' host time before their launches.
        if reads.iter().any(|(_, r)| r.graphs.is_some()) {
            out.push_str(&row("its prompt chunks, and the graphs' host time: capture + update + instantiation", "", &|r| {
                format!(" {} | - |", r.graphs.map_or("-".to_string(), |g| g.say()))
            }));
        }
        let work = |r: &Read| r.stages.iter().map(|s| s.ms).sum::<f64>() + r.idle_card_copies_ms + r.idle_ms;
        out.push_str(&row(
            "the work: the stages, the card's own copies and the idle time with nothing in flight",
            "",
            &|r| format!(" {} | {} |", ms(work(r)), projected(r.projected_work_ms())),
        ));
        let gb = |bytes: Option<u64>| bytes.map_or("bytes not counted".to_string(), |b| format!("{:.1} GB", b as f64 / 1e9));
        out.push_str(&row("the expert copies host to device, beside the work", "copies", &|r| {
            format!(" {}, {} ms in flight, {} copies | {} |", gb(r.expert_bytes), ms(r.copies_ms), grouped(r.copies), projected(r.projected_copies_ms()))
        }));
        out.push_str(&row("**the read**", "", &|r| format!(" **{}** | **{}** |", ms(r.span_ms), projected(r.projected_ms()))));
        out.push_str(&row("its first token at the client, under the profiler", "", &|r| format!(" {} | - |", r.first_token_ms.map_or("-".to_string(), ms))));
        out.push_str(&row("its prompt tokens as the server counted them", "", &|r| format!(" {} | - |", r.prompt_tokens.map_or("-".to_string(), |t| grouped(u64::from(t))))));
        out.push_str(&row("the expert bytes moved per prompt token", "", &|r| format!(" {} | - |", read_moved(r).map_or("-".to_string(), |(bytes, tokens)| per_token(bytes, tokens)))));
        for (name, read) in &reads {
            if let Some(cached) = read.cached_tokens.filter(|&c| c > 0) {
                out.push_str(&format!("{name}: {} of its tokens were read before, so the read is not cold.\n", grouped(u64::from(cached))));
            }
        }
    }
    for build in &record.builds {
        if let Some(e) = &build.no_reads {
            out.push_str(&format!("\n{}: no prompt read stage by stage: {e}\n", build.name));
        }
    }
    out
}

/// GitHub #947: the expert bytes a read under the profiler copied, by the
/// server's counters, and the prompt tokens it read.
fn read_moved(read: &Read) -> Option<(u64, u64)> {
    let tokens = read.prompt_tokens.unwrap_or(read.tokens).saturating_sub(read.cached_tokens.unwrap_or(0));
    Some((read.expert_bytes?, u64::from(tokens)))
}

/// Bytes over tokens, to the byte.
fn per_token(bytes: u64, tokens: u64) -> String {
    match tokens {
        0 => "-".to_string(),
        _ => format!("{} B", grouped((bytes as f64 / tokens as f64).round() as u64)),
    }
}

/// GitHub #947: the expert bytes each build's server moved per prompt token
/// it read, its starts together: the long prompts sent alone and the
/// recorded agent requests at temperature 0, then each cold prompt its start
/// under the profiler read alone. A text that routes to fewer distinct
/// experts than a user's moves fewer. Empty where no server counted any.
fn moved_section(record: &Record) -> String {
    let mut kinds: Vec<&str> = Vec::new();
    for moved in record.starts.iter().flat_map(|s| &s.moved) {
        if !kinds.contains(&moved.what.as_str()) {
            kinds.push(&moved.what);
        }
    }
    let read_of = |build: &Build, tokens: u32| build.kernels.as_ref().and_then(|k| k.reads.iter().find(|r| r.tokens == tokens)).and_then(read_moved);
    let lengths: BTreeSet<u32> = record.builds.iter().flat_map(|b| b.kernels.iter().flat_map(|k| k.reads.iter().filter(|r| read_moved(r).is_some()).map(|r| r.tokens))).collect();
    if kinds.is_empty() && lengths.is_empty() {
        return String::new();
    }
    let mut out = "\n## Expert bytes moved per prompt token\n\nThe expert bytes each server copied host to device while it read, by its prefill counters, over the prompt \
tokens it read (those it served from prompts read before left out), a build's starts together.\n\n| prompts read |"
        .to_string();
    record.builds.iter().for_each(|b| out.push_str(&format!(" {} |", b.name)));
    out.push_str(&format!("\n|---|{}\n", "--:|".repeat(record.builds.len())));
    for kind in kinds {
        out.push_str(&format!("| {kind} |"));
        for build in 0..record.builds.len() {
            let of: Vec<&Moved> = record.starts.iter().filter(|s| s.build == build).flat_map(|s| &s.moved).filter(|m| m.what == kind).collect();
            let cell = match of.is_empty() {
                true => "-".to_string(),
                false => per_token(of.iter().map(|m| m.expert_bytes).sum(), of.iter().map(|m| m.tokens).sum()),
            };
            out.push_str(&format!(" {cell} |"));
        }
        out.push('\n');
    }
    for tokens in lengths {
        out.push_str(&format!("| the cold {}-token prompt read alone under the profiler |", grouped(u64::from(tokens))));
        for build in &record.builds {
            out.push_str(&format!(" {} |", read_of(build, tokens).map_or("-".to_string(), |(bytes, read)| per_token(bytes, read))));
        }
        out.push('\n');
    }
    out
}

/// GitHub #951: how each build's server ran the prompt chunks it read, its
/// starts together, by its counters: as one captured graph or kernel by
/// kernel, and the host's time taking the graphs before their launches;
/// then each cold prompt its start under the profiler read alone. Empty
/// where no server counted any.
fn graphs_section(record: &Record) -> String {
    let mut kinds: Vec<&str> = Vec::new();
    for moved in record.starts.iter().flat_map(|s| &s.moved).filter(|m| m.graphs.is_some()) {
        if !kinds.contains(&moved.what.as_str()) {
            kinds.push(&moved.what);
        }
    }
    let read_of = |build: &Build, tokens: u32| build.kernels.as_ref().and_then(|k| k.reads.iter().find(|r| r.tokens == tokens)).and_then(|r| r.graphs);
    let lengths: BTreeSet<u32> =
        record.builds.iter().flat_map(|b| b.kernels.iter().flat_map(|k| k.reads.iter().filter(|r| r.graphs.is_some()).map(|r| r.tokens))).collect();
    if kinds.is_empty() && lengths.is_empty() {
        return String::new();
    }
    let mut out = "\n## The prompt chunks: graphed or eager\n\nHow each server ran the prompt chunks it read, by its counters: as one captured \
graph or launched kernel by kernel, and the host's time taking the graphs before their launches (capturing, updating an exec in place, \
instantiating one), a build's starts together; on a server that readies a chunk's exec ahead, while the card runs the chunk before it, \
how many chunks it launched so and the host's time readying them, and the most device memory the kept execs took.\n\n| prompts read |"
        .to_string();
    record.builds.iter().for_each(|b| out.push_str(&format!(" {} |", b.name)));
    out.push_str(&format!("\n|---|{}\n", "--:|".repeat(record.builds.len())));
    for kind in kinds {
        out.push_str(&format!("| {kind} |"));
        for build in 0..record.builds.len() {
            let of = record.starts.iter().filter(|s| s.build == build).flat_map(|s| &s.moved).filter(|m| m.what == kind).filter_map(|m| m.graphs);
            let cell = of.reduce(PromptGraphs::plus).map_or("-".to_string(), |g| g.say());
            out.push_str(&format!(" {cell} |"));
        }
        out.push('\n');
    }
    for tokens in lengths {
        out.push_str(&format!("| the cold {}-token prompt read alone under the profiler |", grouped(u64::from(tokens))));
        for build in &record.builds {
            out.push_str(&format!(" {} |", read_of(build, tokens).map_or("-".to_string(), |g| g.say())));
        }
        out.push('\n');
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

/// GitHub #850: the room each build's loads planned for conversations, by way
/// of drafting (a drafter's weights take their share): the KV pool's tokens,
/// a build's starts in order where they differ, held against the baseline as
/// the figures are (and a build with the speed options on against the build it
/// is of); the expert cache, and any context a load lowered. Empty where no
/// start's load said.
fn room_section(record: &Record) -> String {
    let mut arms: Vec<Arm> = record.starts.iter().filter(|s| s.room.is_some()).map(Start::arm).collect();
    if arms.is_empty() {
        return String::new();
    }
    arms.sort_unstable();
    arms.dedup();
    let names: Vec<&str> = record.builds.iter().map(|b| b.name.as_str()).collect();
    let against: Vec<(usize, usize)> = (1..names.len()).map(|b| (b, record.builds[b].speed_options_of.unwrap_or(0))).collect();
    let mut out = "\n## Room for conversations\n\nThe KV pool each load planned, in tokens: a build's starts in order where they differ.\n\n| drafting |".to_string();
    names.iter().for_each(|name| out.push_str(&format!(" {name} |")));
    against.iter().for_each(|&(b, of)| out.push_str(&format!(" {} against {} |", names[b], names[of])));
    out.push_str(&format!("\n|---|{}\n", "--:|".repeat(names.len() + against.len())));
    for arm in arms {
        let tokens: Vec<Vec<u64>> = (0..names.len())
            .map(|b| record.starts.iter().filter(|s| s.build == b && s.arm() == arm).filter_map(|s| s.room.as_ref()).map(|r| r.kv_pool_tokens).collect())
            .collect();
        out.push_str(&format!("| {} |", arm.name()));
        for of_build in &tokens {
            out.push_str(&format!(" {} |", if of_build.is_empty() { "-".to_string() } else { each_or_one(of_build, |&t| grouped(t)) }));
        }
        let mean = |values: &[u64]| (!values.is_empty()).then(|| values.iter().sum::<u64>() as f64 / values.len() as f64);
        for &(b, of) in &against {
            out.push_str(&match (mean(&tokens[b]), mean(&tokens[of])) {
                (Some(new), Some(base)) if base > 0.0 => format!(" {:+.1}% |", 100.0 * (new / base - 1.0)),
                _ => " - |".to_string(),
            });
        }
        out.push('\n');
    }
    let caches: Vec<String> = record
        .builds
        .iter()
        .enumerate()
        .filter_map(|(b, build)| {
            let bytes: Vec<u64> = record.starts.iter().filter(|s| s.build == b).filter_map(|s| s.room.as_ref()).map(|r| r.expert_cache_bytes).collect();
            (!bytes.is_empty()).then(|| format!("{} {}", build.name, each_or_one(&bytes, |&b| format!("{:.2} GB", b as f64 / 1e9))))
        })
        .collect();
    out.push_str(&format!("\nThe expert cache in VRAM: {}.\n", caches.join("; ")));
    // GitHub #863: what each load pinned in host RAM, and of it the expert pool's.
    let gb = |bytes: &u64| format!("{:.2} GB", *bytes as f64 / 1e9);
    let pinned: Vec<String> = record
        .builds
        .iter()
        .enumerate()
        .filter_map(|(b, build)| {
            let rooms: Vec<&Room> = record.starts.iter().filter(|s| s.build == b).filter_map(|s| s.room.as_ref()).filter(|r| r.host_pinned_bytes.is_some()).collect();
            let host: Vec<u64> = rooms.iter().filter_map(|r| r.host_pinned_bytes).collect();
            let pool: Vec<u64> = rooms.iter().map(|r| r.expert_pool_bytes.unwrap_or(0)).collect();
            (!host.is_empty()).then(|| format!("{} {} ({})", build.name, each_or_one(&host, gb), each_or_one(&pool, gb)))
        })
        .collect();
    if !pinned.is_empty() {
        out.push_str(&format!("\nThe host RAM each load pinned, its expert pool's in brackets: {}.\n", pinned.join("; ")));
    }
    for (b, build) in record.builds.iter().enumerate() {
        let mut turns: BTreeMap<Arm, usize> = BTreeMap::new();
        for start in record.starts.iter().filter(|s| s.build == b) {
            let turn = turns.entry(start.arm()).or_default();
            *turn += 1;
            if let Some(room) = start.room.as_ref().filter(|r| !r.adapted.is_empty()) {
                out.push_str(&format!("{}, {}, its start {turn}: the load adapted {}.\n", build.name, start.arm().name(), room.adapted));
            }
        }
    }
    // GitHub #929: the plan each load ran.
    let plans: String = record
        .builds
        .iter()
        .enumerate()
        .filter_map(|(b, build)| {
            let plans: Vec<String> = record.starts.iter().filter(|s| s.build == b).filter_map(|s| s.room.as_ref()).map(plan_of).collect();
            (!plans.is_empty()).then(|| format!("- {}: {}\n", build.name, each_or_one(&plans, String::clone)))
        })
        .collect();
    // Its start under the profiler, by its metrics.
    let traced: String = record
        .builds
        .iter()
        .filter_map(|build| {
            let plan = build.traced_plan?;
            let missed = record.small_card().filter(|&card| !plan.is_of(card)).map_or(String::new(), |card| format!(": not a {} card's budget", card.name()));
            Some(format!(
                "- {}, under the profiler: a budget of {} B (its CUDA context {} B), an expert cache of {} B{missed}\n",
                build.name,
                grouped(plan.budget_bytes),
                grouped(plan.cuda_context_bytes),
                grouped(plan.expert_cache_bytes)
            ))
        })
        .collect();
    out.push_str(&format!("\nThe plan each load ran, a build's starts in order where they differ:\n{plans}{traced}"));
    out
}

/// GitHub #929: a load's plan, in what its plan line and its load line say.
fn plan_of(room: &Room) -> String {
    let mut plan = format!("a budget of {} B", grouped(room.budget_bytes));
    if let Some(context) = room.cuda_context_bytes {
        let unmeasured = room.cuda_context_source.as_deref().filter(|s| *s != "measured").map_or(String::new(), |s| format!(", {s}"));
        plan.push_str(&format!(" (its CUDA context {} B{unmeasured})", grouped(context)));
    }
    if let Some(tokens) = room.max_context {
        plan.push_str(&format!(", {} tokens of context", grouped(tokens)));
    }
    if let Some(lanes) = room.lanes {
        plan.push_str(&format!(", {lanes} lanes"));
    }
    if let Some(solo) = room.prefill_chunk_solo {
        plan.push_str(&format!(", a solo width of {}", grouped(solo)));
    }
    plan.push_str(&format!(", an expert cache of {} B", grouped(room.expert_cache_bytes)));
    plan
}

/// `values` shown one by one, `/` between, or once where they are all one.
fn each_or_one<T: PartialEq>(values: &[T], show: impl Fn(&T) -> String) -> String {
    if values.windows(2).all(|w| w[0] == w[1]) {
        values.first().map_or_else(String::new, &show)
    } else {
        values.iter().map(show).collect::<Vec<_>>().join(" / ")
    }
}

/// `n` with its thousands apart: 1,003,520.
pub(super) fn grouped(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, digit) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(digit);
    }
    out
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
    // Each build after the first held against the baseline, and one with the
    // speed options on against the build it is of (GitHub #886).
    let against: Vec<(usize, usize)> = (1..names.len()).map(|b| (b, record.builds[b].speed_options_of.unwrap_or(0))).collect();
    out.push_str("In brackets, how far apart a build's starts were.

| measure |");
    names.iter().for_each(|name| out.push_str(&format!(" {name} |")));
    against.iter().for_each(|&(b, of)| out.push_str(&format!(" {} against {} |", names[b], names[of])));
    out.push('\n');
    out.push_str(&format!("|---|{}
", "--:|".repeat(names.len() + against.len())));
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
        for &(b, of) in &against {
            out.push_str(&match (&stats[of], &stats[b]) {
                (Some(base), Some(new)) => format!(" {} |", verdict(new, base, unit)),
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

/// GitHub #867: what the run flags before any timing.
const ANSWERS_DIFFER: &str = "ANSWERS DIFFER, read before any timing: a change that keeps the bits answers as its baseline does, and on \
Qwen4-35B-A3B a load that drafts within 8 rows a round commits the text of one that does not, bit for bit (ADR 0056; past 8 rows up to a \
near tie, which a served text, without its logits, cannot show), so at the default budget each request below is answered past it:";

/// GitHub #867: one build's answers on one way of drafting, against a
/// reference's: the requests answered alike, of those either answered, and
/// the others by name.
pub(super) struct Compared {
    pub build: String,
    pub arm: Arm,
    /// Whose answers they are held to.
    pub against: &'static str,
    pub same: usize,
    pub of: usize,
    pub differ: Vec<String>,
}

/// GitHub #867: `arm`'s answers, each build's starts against the baseline's
/// first start on it, and on a drafter against the build's own first start
/// without drafting. Empty where no start kept its answers.
pub(super) fn answers(record: &Record, arm: Arm) -> Vec<Compared> {
    let answered = |build: usize, arm: Arm| -> Vec<&Start> {
        record.starts.iter().filter(|s| s.build == build && s.arm() == arm && !s.answers.is_empty()).collect()
    };
    let mut out = Vec::new();
    if let Some(&baseline) = answered(0, arm).first() {
        // GitHub #886: a build with the speed options on moves the bits by design.
        for (b, build) in record.builds.iter().enumerate().filter(|(_, build)| build.speed_options_of.is_none()) {
            let starts: Vec<&Start> = answered(b, arm).into_iter().filter(|s| !std::ptr::eq(*s, baseline)).collect();
            if !starts.is_empty() {
                out.push(compared(build, arm, "the baseline's", &starts, baseline));
            }
        }
    }
    if arm.drafting != Drafting::Off {
        for (b, build) in record.builds.iter().enumerate() {
            let starts = answered(b, arm);
            if let (Some(&plain), false) = (answered(b, Drafting::Off.into()).first(), starts.is_empty()) {
                out.push(compared(build, arm, "no drafting's", &starts, plain));
            }
        }
    }
    out
}

/// Each of `starts`' answers against `reference`'s to the same request; a
/// request one of them did not answer is no answer alike.
fn compared(build: &Build, arm: Arm, against: &'static str, starts: &[&Start], reference: &Start) -> Compared {
    let mut c = Compared { build: build.name.clone(), arm, against, same: 0, of: 0, differ: Vec::new() };
    for start in starts {
        let mut requests: Vec<&str> = reference.answers.iter().map(|a| a.request.as_str()).collect();
        for answer in &start.answers {
            if !requests.contains(&answer.request.as_str()) {
                requests.push(&answer.request);
            }
        }
        for request in requests {
            let of = |s: &Start| s.answers.iter().find(|a| a.request == request).cloned();
            c.of += 1;
            let differs = match (of(reference), of(start)) {
                (Some(theirs), Some(ours)) if theirs == ours => {
                    c.same += 1;
                    continue;
                }
                (Some(_), Some(_)) => request.to_string(),
                _ => format!("{request}, answered by one alone"),
            };
            if !c.differ.contains(&differs) {
                c.differ.push(differs);
            }
        }
    }
    c
}

/// The lines under a way of drafting's tables: how many answers are
/// identical to the baseline's, and on a drafter to no drafting's.
fn answer_lines(record: &Record, arm: Arm) -> String {
    let mut out = String::new();
    for (against, whose) in [("the baseline's", "its first start"), ("no drafting's", "the build's own first start without drafting")] {
        let of: Vec<String> = answers(record, arm)
            .into_iter()
            .filter(|c| c.against == against)
            .map(|c| {
                let differ = if c.differ.is_empty() { String::new() } else { format!(", not {}", c.differ.join(", ")) };
                format!("{} {} of {}{differ}", c.build, c.same, c.of)
            })
            .collect();
        if !of.is_empty() {
            out.push_str(&format!("\nAnswers identical to {against} ({whose}), each request sent alone at temperature 0: {}.\n", of.join("; ")));
        }
    }
    out
}

/// GitHub #867: a drafter's verify round over a plain round, each build's
/// requests written alone, its graphs split by its traces where it has them;
/// empty where no build has both.
fn extra_section(record: &Record, arm: Arm) -> String {
    if arm.drafting == Drafting::Off {
        return String::new();
    }
    let plain = Arm::from(Drafting::Off);
    let extras: Vec<(String, Option<chain_budget::RoundExtra>)> = record
        .builds
        .iter()
        .enumerate()
        .map(|(b, build)| {
            let writing = |arm: Arm| -> Vec<&Spent> { record.starts.iter().filter(|s| s.build == b && s.arm() == arm).flat_map(|s| &s.writing).collect() };
            let graphs = |arm: Arm| build.traces.get(&arm.dir()).and_then(|t| t.as_ref().ok()).map(|k| k.graphs.clone()).unwrap_or_default();
            (build.name.clone(), chain_budget::round_extra(&writing(plain), &graphs(plain), &writing(arm), &graphs(arm)))
        })
        .collect();
    if extras.iter().all(|e| e.1.is_none()) {
        return String::new();
    }
    let mut out = format!(
        "\nA verify round against a plain one, each request written alone, ms a round of the GPU's clock (the server's clock by kind, split by kernels from each way of drafting's start under the profiler):\n\n{}",
        chain_budget::extra_table(&extras)
    );
    for (b, build) in record.builds.iter().enumerate() {
        for of in [plain, arm] {
            if let Some(Err(e)) = build.traces.get(&of.dir()).filter(|_| extras[b].1.is_some()) {
                out.push_str(&format!("{}, {}: not split by kernels: {e}\n", build.name, of.name()));
            }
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
