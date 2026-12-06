//! The time budget of the whole chain (GitHub #811): where the time of a
//! request goes, from the moment it is sent to its last token.
//!
//! Two readings make it. The server's own clock, under `IGNIS_ROUND_TIMING=1`,
//! says what the model thread did and how long the GPU worked, with no tracer
//! ([`Mark`]). A profiler's trace of a launch of its own says which kernels
//! shared the GPU's time ([`shares`]), and nothing else: under a tracer the
//! GPU looks idler than it is. The items add up to the time the client
//! measured, and what they do not explain is an item of its own.

use std::collections::{BTreeMap, HashMap};
use std::io::BufRead;

use serde::{Deserialize, Serialize};

// ── the kernels' groups, off a trace ──────────────────────────────────────

/// A round's drafts, whatever their kernels: the graph that makes them is
/// theirs whole, the commit's own work in it too.
const DRAFTING: &str = "drafting, and the commit it rides with";
const OTHER: &str = "other kernels";

/// The groups and what their kernels' names hold, in order: the first that
/// matches takes the kernel.
const GROUPS: [(&str, &[&str]); 11] = [
    (DRAFTING, &["flash_next::mtp::", "first_drafts", "append_drafts", "dflash2"]),
    ("verification: keeping and undoing a draft's state", &["flash_next::verify::"]),
    ("sampling", &["sampling", "argmax"]),
    ("KV cache: encoding", &["append_hq", "append_blocks", "append_tail", "slot_copy"]),
    ("KV cache: reading", &["hq_rows"]),
    ("hyper-connections", &["::hc_"]),
    // The GDN decode chain's projections and out projection (GitHub #819) are its FP8 GEMVs, the
    // convolution and the gating riding the first one's epilogue.
    ("dense matrices in FP8", &["fp8_", "flash_next::gdn::<unnamed>::proj_", "flash_next::gdn::<unnamed>::out_"]),
    ("experts: which are on the card", &["rank_lookahead", "resolve_", "copy_jobs"]),
    ("experts", &["ignis_moe::"]),
    ("GDN layers", &["flash_next::gdn::", "gated_delta_net", "l2norm"]),
    ("attention", &["flash_next::qsa::", "flash_next::indexer::", "flash_next::sparse::"]),
];

fn group_of(kernel: &str) -> &'static str {
    GROUPS.iter().find(|(_, names)| names.iter().any(|name| kernel.contains(name))).map_or(OTHER, |(group, _)| group)
}

/// Each group's share of the time the GPU worked, the largest first; they add
/// up to 1.
pub type Shares = Vec<(String, f64)>;

/// [`Shares`] of reading a prompt and of writing.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct KernelShares {
    pub reading: Shares,
    pub writing: Shares,
}

struct Kernel {
    start: u64,
    end: u64,
    launch: u64,
    group: usize,
}

/// The fields of a CSV line; a quoted one may hold commas.
fn fields(line: &str) -> Vec<&str> {
    let (mut out, mut from, mut quoted) = (Vec::new(), 0, false);
    for (i, c) in line.char_indices() {
        match c {
            '"' => quoted = !quoted,
            ',' if !quoted => {
                out.push(&line[from..i]);
                from = i + 1;
            }
            _ => {}
        }
    }
    out.push(&line[from..]);
    out
}

/// The kernels' shares off a trace (`nsys stats -r cuda_gpu_trace -f csv`): a
/// prompt is read by kernels launched one by one, a round replays a graph,
/// whose kernels share a launch. What runs before the first round is the
/// load's own.
pub fn shares(trace: impl BufRead) -> Result<KernelShares, String> {
    let mut lines = trace.lines();
    let header = lines.next().ok_or("the trace is empty")?.map_err(|e| e.to_string())?;
    let columns = fields(header.trim_end());
    let column = |name: &str| columns.iter().position(|c| *c == name).ok_or_else(|| format!("the trace has no column `{name}`"));
    let (start, duration, launch, name) = (column("Start (ns)")?, column("Duration (ns)")?, column("CorrId")?, column("Name")?);

    // The groups by number, drafting first.
    let mut groups: Vec<&str> = GROUPS.iter().map(|g| g.0).collect();
    groups.push(OTHER);
    let mut known: HashMap<String, usize> = HashMap::new();
    let mut kernels: Vec<Kernel> = Vec::new();
    for line in lines {
        let line = line.map_err(|e| e.to_string())?;
        let row = fields(line.trim_end());
        let (Some(kernel), Some(Ok(at)), Some(Ok(took)), Some(Ok(launch))) =
            (row.get(name), row.get(start).map(|v| v.parse::<u64>()), row.get(duration).map(|v| v.parse::<u64>()), row.get(launch).map(|v| v.parse::<u64>()))
        else {
            continue;
        };
        // A copy or a memset, or a kernel too short for the trace's clock.
        if took == 0 || kernel.trim_matches('"').starts_with('[') {
            continue;
        }
        let group = match known.get(*kernel) {
            Some(&group) => group,
            None => {
                let group = groups.iter().position(|g| *g == group_of(kernel)).expect("every group is numbered");
                known.insert(kernel.to_string(), group);
                group
            }
        };
        kernels.push(Kernel { start: at, end: at + took, launch, group });
    }

    let mut launches: HashMap<u64, (usize, bool)> = HashMap::new();
    for k in &kernels {
        let launch = launches.entry(k.launch).or_default();
        launch.0 += 1;
        launch.1 |= k.group == 0;
    }
    let graph = |k: &Kernel| launches[&k.launch].0 > 1;
    let first_round = kernels.iter().filter(|k| graph(k)).map(|k| k.start).min().ok_or("the trace has no round")?;
    let (mut reading, mut writing) = (Vec::new(), Vec::new());
    for k in &kernels {
        if graph(k) {
            writing.push((k.start, k.end, if launches[&k.launch].1 { 0 } else { k.group }));
        } else if k.start > first_round {
            reading.push((k.start, k.end, k.group));
        }
    }
    Ok(KernelShares { reading: shares_of(&reading, &groups), writing: shares_of(&writing, &groups) })
}

/// The time covered by `kernels` (start, end, group), each instant split
/// between the groups at work in it, as shares of the whole.
fn shares_of(kernels: &[(u64, u64, usize)], groups: &[&str]) -> Shares {
    let mut edges: Vec<(u64, bool, usize)> = kernels.iter().flat_map(|&(start, end, group)| [(start, true, group), (end, false, group)]).collect();
    edges.sort_unstable();
    let (mut at_work, mut took, mut now) = (vec![0usize; groups.len()], vec![0.0f64; groups.len()], 0u64);
    for (at, starts, group) in edges {
        let working = at_work.iter().filter(|&&n| n > 0).count();
        if working > 0 {
            let each = (at - now) as f64 / working as f64;
            took.iter_mut().zip(&at_work).filter(|(_, n)| **n > 0).for_each(|(t, _)| *t += each);
        }
        now = at;
        // At one instant the ends sort before the starts.
        if starts { at_work[group] += 1 } else { at_work[group] -= 1 }
    }
    let whole: f64 = took.iter().sum();
    let mut shares: Shares = groups.iter().zip(&took).filter(|(_, t)| **t > 0.0).map(|(g, t)| (g.to_string(), t / whole)).collect();
    shares.sort_by(|a, b| b.1.total_cmp(&a.1));
    shares
}

// ── the server's own clock ────────────────────────────────────────────────

/// The model thread's parts as the server's lines name them
/// (`ignis_core::chain_timing`), and the budget's item each belongs to. The
/// call that runs a round or a chunk is split: what the GPU did not work of it
/// is [`WAKE`], and of what the GPU's clock counts as work, the time from a
/// round's first input copy to its graph's first node is [`LAUNCH`] (GitHub
/// #836), which the lines give beside the parts.
pub const PARTS: [(&str, &str); 9] = [
    ("waiting", "the model thread waiting for work"),
    ("requests", CPU),
    ("scheduler", CPU),
    ("ngram_memory", "n-gram rows read from RAM"),
    ("ngram_disk", "n-gram rows read from disk"),
    ("expert_cache", "the expert cache changing shape"),
    ("round", WAKE),
    ("launch", LAUNCH),
    ("tokens", TOKENS),
];
const WAY_IN: &str = "the request's way in: HTTP, chat template, tokenizer";
const CPU: &str = "the CPU's work before and between rounds";
const WAKE: &str = "starting the GPU and waking after it";
const LAUNCH: &str = "from each round's first input copy to its graph's first node";
const TOKENS: &str = "sending the tokens";
/// The GPU's work where no trace splits it.
const GPU: &str = "the GPU's work, not split by kernels";

/// Where the server's clock stood when a request was submitted to the model
/// thread, at its first token, and at its end.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Mark {
    pub mark: String,
    /// The wall clock, the client's own on one machine.
    pub unix_us: u64,
    /// How long the GPU has worked, by its own clock, since the load.
    pub gpu_us: u64,
    /// The rounds' graph launches by kind (`round`, `pass`, `commit`); a
    /// build whose lines do not give them measured none.
    #[serde(default)]
    pub launch: BTreeMap<String, Launches>,
    /// How long the model thread has spent on each part; they leave no hole.
    pub parts: BTreeMap<String, u64>,
}

/// The server's marks among the lines of its standard error, in order.
pub fn marks_in(log: &str) -> Vec<Mark> {
    log.lines().filter_map(|line| serde_json::from_str(line.split_once("ignis chain timing ")?.1).ok()).collect()
}

/// One request alone as its client timed it, on the wall clock.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Timed {
    pub sent_us: u64,
    /// Its first chunk and its last.
    pub first_us: u64,
    pub last_us: u64,
    pub tokens: u32,
}

/// Where one request's time went, in ms.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Spent {
    /// As the client measured it.
    pub wall_ms: f64,
    /// What it is counted by: the tokens written, or one first token.
    pub units: f64,
    pub gpu_ms: f64,
    /// By [`PARTS`]' names, and `way_in`; the GPU's work is out of `round`.
    pub parts: BTreeMap<String, f64>,
}

fn ms(from_us: u64, to_us: u64) -> f64 {
    (to_us as f64 - from_us as f64) / 1000.0
}

/// One kind of the rounds' graph launches at a mark
/// (`ignis_core::chain_timing::Launches`), in µs: on the GPU's clock from the
/// first input copy to the graph's first node, and of it from the copies' end;
/// on the host's the copies', the launch's and the flush's calls.
#[derive(Debug, Clone, Copy, Default, PartialEq, Deserialize)]
pub struct Launches {
    pub n: u64,
    pub card_us: u64,
    pub staged_us: u64,
    pub copies_us: u64,
    pub call_us: u64,
    pub flush_us: u64,
}

/// The marks of the one request `marks` are of, `names` in order: of its
/// submission, its first token, its end.
fn of_request<'m, const N: usize>(marks: &'m [Mark], names: [&str; N]) -> Result<[&'m Mark; N], String> {
    let mut rest = marks.iter();
    let mut found = Vec::with_capacity(N);
    for name in names {
        let mark = rest.find(|m| m.mark == name).ok_or_else(|| {
            format!("the server wrote no `{name}` mark: a build whose IGNIS_ROUND_TIMING does not time the chain has no budget")
        })?;
        found.push(mark);
    }
    Ok(found.try_into().expect("one mark a name"))
}

fn between(from: &Mark, to: &Mark, wall_ms: f64, units: f64) -> Spent {
    let mut parts: BTreeMap<String, f64> =
        to.parts.iter().map(|(name, &at)| (name.clone(), ms(from.parts.get(name).copied().unwrap_or(0), at))).collect();
    let worked_ms = ms(from.gpu_us, to.gpu_us);
    let card = |mark: &Mark| mark.launch.values().map(|l| l.card_us).sum::<u64>();
    let launch_ms = ms(card(from), card(to));
    *parts.entry("round".to_string()).or_default() -= worked_ms;
    parts.insert("launch".to_string(), launch_ms);
    Spent { wall_ms, units, gpu_ms: worked_ms - launch_ms, parts }
}

/// The server's own time from a request's first token to its end, in µs:
/// how fast it wrote an answer its client cannot time, such as a tool call the
/// server sends whole at its end (GitHub #817).
pub fn writing_us(marks: &[Mark]) -> Result<u64, String> {
    let [first, done] = of_request(marks, ["first_token", "done"])?;
    Ok(done.unix_us.saturating_sub(first.unix_us))
}

/// From the request's send to its first token.
pub fn reading(marks: &[Mark], timed: &Timed) -> Result<Spent, String> {
    let [submitted, first] = of_request(marks, ["submitted", "first_token"])?;
    let mut spent = between(submitted, first, ms(timed.sent_us, timed.first_us), 1.0);
    spent.parts.insert("way_in".to_string(), ms(timed.sent_us, submitted.unix_us));
    *spent.parts.entry("tokens".to_string()).or_default() += ms(first.unix_us, timed.first_us);
    Ok(spent)
}

/// From its first token to its last.
pub fn writing(marks: &[Mark], timed: &Timed) -> Result<Spent, String> {
    let [first, done] = of_request(marks, ["first_token", "done"])?;
    Ok(between(first, done, ms(timed.first_us, timed.last_us), f64::from(timed.tokens.saturating_sub(1).max(1))))
}

// ── the budget ────────────────────────────────────────────────────────────

/// Where the time goes, in ms a unit (a written token, or a first token).
#[derive(Debug, Clone, PartialEq)]
pub struct Budget {
    /// Measured from outside.
    pub wall_ms: f64,
    /// Of it, what the GPU did not work, by its own clock.
    pub idle_ms: f64,
    /// Ranked by size.
    pub items: Vec<(String, f64)>,
}

impl Budget {
    /// The requests' budget together, the GPU's work split by `shares` where a
    /// trace gave some.
    pub fn new(spent: &[&Spent], shares: &Shares) -> Self {
        let units: f64 = spent.iter().map(|s| s.units).sum();
        let sum = |of: &dyn Fn(&Spent) -> f64| spent.iter().map(|s| of(s)).sum::<f64>() / units;
        let gpu_ms = sum(&|s| s.gpu_ms);
        let mut items: BTreeMap<&str, f64> = BTreeMap::new();
        for (part, item) in PARTS.iter().copied().chain([("way_in", WAY_IN)]) {
            if spent.iter().any(|s| s.parts.contains_key(part)) {
                *items.entry(item).or_default() += sum(&|s| s.parts.get(part).copied().unwrap_or(0.0));
            }
        }
        let whole = [(GPU.to_string(), 1.0)];
        for (group, share) in if shares.is_empty() { &whole[..] } else { shares } {
            *items.entry(group).or_default() += gpu_ms * share;
        }
        let mut items: Vec<(String, f64)> = items.into_iter().map(|(name, ms)| (name.to_string(), ms)).collect();
        items.sort_by(|a, b| b.1.total_cmp(&a.1));
        let wall_ms = sum(&|s| s.wall_ms);
        Self { wall_ms, idle_ms: wall_ms - gpu_ms, items }
    }

    /// What the items leave of the time measured from outside.
    pub fn unexplained_ms(&self) -> f64 {
        self.wall_ms - self.items.iter().map(|i| i.1).sum::<f64>()
    }
}

/// The builds' budgets beside each other, ranked by the last one's items; a
/// build without one has `-`.
pub fn table(builds: &[(String, Option<Budget>)]) -> String {
    let budgets: Vec<Option<&Budget>> = builds.iter().map(|b| b.1.as_ref()).collect();
    let mut names: Vec<&str> = Vec::new();
    for budget in budgets.iter().rev().flatten() {
        for (name, _) in &budget.items {
            if !names.contains(&name.as_str()) {
                names.push(name);
            }
        }
    }
    let row = |label: &str, of: &dyn Fn(&Budget) -> String| {
        let cells: String = budgets.iter().map(|b| format!(" {} |", b.map_or("-".to_string(), of))).collect();
        format!("| {label} |{cells}\n")
    };
    let share = |of: f64, b: &Budget| {
        // A remainder too small to show is not "-0.00".
        let of = if of.abs() < 0.005 { 0.0 } else { of };
        format!("{of:.2} ({:.0}%)", 100.0 * of / b.wall_ms)
    };
    let mut out = format!("| where the time goes |{}\n", builds.iter().map(|b| format!(" {}, ms |", b.0)).collect::<String>());
    out.push_str(&format!("|---|{}\n", "--:|".repeat(builds.len())));
    for name in names {
        out.push_str(&row(name, &|b| share(b.items.iter().find(|i| i.0 == name).map_or(0.0, |i| i.1), b)));
    }
    out.push_str(&row("what these do not explain", &|b| share(b.unexplained_ms(), b)));
    out.push_str(&row("measured from outside", &|b| format!("{:.2}", b.wall_ms)));
    out.push_str(&row("of it, the GPU stands idle", &|b| share(b.idle_ms, b)));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEADER: &str = "Start (ns),Duration (ns),CorrId,GrdX,GrdY,GrdZ,BlkX,BlkY,BlkZ,Reg/Trd,StcSMem (MB),DymSMem (MB),Bytes (MB),Throughput (MB/s),SrcMemKd,DstMemKd,Device,Ctx,GreenCtx,Strm,Name\n";

    /// A trace row as the profiler prints it: a kernel's name has commas.
    fn row(start: u64, duration: u64, launch: u64, stream: u64, name: &str) -> String {
        format!("{start},{duration},{launch},1,1,1,256,1,1,0,0,0,,,,,NVIDIA GeForce RTX 5090 (0),1,,{stream},\"{name}(const float *, int)\"\n")
    }

    fn share(shares: &Shares, group: &str) -> f64 {
        shares.iter().find(|s| s.0 == group).map_or(0.0, |s| s.1)
    }

    #[test]
    fn the_shares_are_of_the_time_the_gpu_worked_and_kernels_side_by_side_split_it() {
        // One round's graph: 100 ns of a dense matrix, beside which an expert
        // kernel of another stream runs for its last 40; then 10 of sampling.
        let round = [
            row(1000, 100, 7, 1, "ignis_moe::<unnamed>::fp8_gemv_kernel<(int)0>"),
            row(1060, 40, 7, 2, "ignis_moe::qwen4_35b_a3b::<unnamed>::experts_decode_kernel<(bool)0>"),
            row(1100, 10, 7, 1, "ninfer::ops::sampling_partial_topk_kernel"),
        ];
        let shares = shares((HEADER.to_string() + &round.concat()).as_bytes()).unwrap().writing;
        assert_eq!(shares.iter().map(|s| s.0.as_str()).collect::<Vec<_>>(), ["dense matrices in FP8", "experts", "sampling"]);
        // Of 110 ns: 60 alone and half of 40; half of 40; 10.
        assert!((share(&shares, "dense matrices in FP8") - 80.0 / 110.0).abs() < 1e-9, "{shares:?}");
        assert!((share(&shares, "experts") - 20.0 / 110.0).abs() < 1e-9);
        assert!((shares.iter().map(|s| s.1).sum::<f64>() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn a_graph_that_drafts_is_drafting_whole_and_a_kernel_nobody_named_is_not_lost() {
        let rows = [
            row(0, 10, 1, 1, "ignis_moe::<unnamed>::fp8_gemv_kernel<(int)0>"),
            row(10, 10, 1, 1, "ignis::flash_next::<unnamed>::brand_new_kernel"),
            row(100, 30, 2, 1, "ignis_moe::<unnamed>::fp8_gemv_kernel<(int)0>"),
            row(130, 50, 2, 1, "ignis::flash_next::mtp::<unnamed>::first_drafts_kernel"),
        ];
        let shares = shares((HEADER.to_string() + &rows.concat()).as_bytes()).unwrap().writing;
        assert!((share(&shares, DRAFTING) - 0.8).abs() < 1e-9, "{shares:?}");
        assert!((share(&shares, "other kernels") - 0.1).abs() < 1e-9);
    }

    #[test]
    fn reading_is_what_runs_outside_a_graph_after_the_warm_up_and_a_copy_is_no_kernel() {
        let rows = [
            // The load's own: before the first round.
            row(0, 500, 1, 1, "ignis_moe::<unnamed>::fp8_mma_kernel<(int)0>"),
            row(1000, 10, 2, 1, "ignis_moe::<unnamed>::fp8_gemv_kernel<(int)0>"),
            row(1010, 10, 2, 1, "ignis_moe::<unnamed>::combine_kernel<(int)2048>"),
            // The prompt.
            row(2000, 75, 3, 1, "ignis_moe::<unnamed>::fp8_mma_kernel<(int)0>"),
            row(2075, 25, 4, 1, "ignis::flash_next::sparse::<unnamed>::attend_kernel<(int)8>"),
            "2100,900,5,,,,,,,,,,509.056,9163.008,Pageable,Device,NVIDIA GeForce RTX 5090 (0),1,,13,[CUDA memcpy Host-to-Device]\n".to_string(),
        ];
        let shares = shares((HEADER.to_string() + &rows.concat()).as_bytes()).unwrap();
        assert_eq!(shares.reading, [("dense matrices in FP8".to_string(), 0.75), ("attention".to_string(), 0.25)]);
        assert_eq!(shares.writing.len(), 2);
    }

    #[test]
    fn the_gdn_chains_gemvs_are_dense_matrices_and_its_recurrence_a_gdn_layer() {
        let dims = "ignis::flash_next::gdn::<unnamed>::Dims<(int)2048, (int)32>";
        assert_eq!(group_of(&format!("ignis::flash_next::gdn::<unnamed>::proj_paired_kernel<{dims}, (bool)1, (int)3, (bool)0>")), "dense matrices in FP8");
        assert_eq!(group_of(&format!("ignis::flash_next::gdn::<unnamed>::out_paired_kernel<{dims}, (int)3>")), "dense matrices in FP8");
        assert_eq!(group_of(&format!("ignis::flash_next::gdn::<unnamed>::recurrence_kernel<{dims}, (int)32>")), "GDN layers");
        assert_eq!(group_of(&format!("ignis::flash_next::gdn::<unnamed>::conv_decode_kernel<{dims}>")), "GDN layers");
        assert_eq!(group_of("ignis::flash_next::gdn::<unnamed>::gated_norm_decode_kernel"), "GDN layers");
    }

    #[test]
    fn a_trace_without_its_columns_is_an_error() {
        assert!(shares("a,b\n1,2\n".as_bytes()).unwrap_err().contains("Start (ns)"));
    }

    /// The server's clock as it stands at a mark, in µs: the model thread's
    /// parts in [`PARTS`]' order.
    fn mark(name: &str, unix_us: u64, gpu_us: u64, parts: [u64; 8]) -> String {
        let parts: BTreeMap<&str, u64> = PARTS.iter().map(|p| p.0).filter(|p| *p != "launch").zip(parts).collect();
        format!("ignis chain timing {}", serde_json::json!({ "mark": name, "unix_us": unix_us, "gpu_us": gpu_us, "parts": parts }))
    }

    /// One request of 101 tokens: sent at 1,000,000 µs, its first token 67 ms
    /// later, its last 500 ms after that. The n-gram rows come from disk.
    fn log() -> Vec<String> {
        vec![
            "ignis leaf: something else".to_string(),
            // waiting, requests, scheduler, n-gram RAM, n-gram disk, experts, round, tokens
            mark("submitted", 1_012_000, 900, [5_000_000, 10, 20, 30, 40, 50, 1_000, 60]),
            mark("first_token", 1_065_000, 25_900, [5_000_000, 1_010, 2_020, 1_030, 20_040, 50, 29_000, 1_060]),
            mark("done", 1_564_000, 425_900, [5_000_000, 1_010, 32_020, 4_030, 20_040, 50, 487_000, 9_060]),
        ]
    }

    const TIMED: Timed = Timed { sent_us: 1_000_000, first_us: 1_067_000, last_us: 1_567_000, tokens: 101 };

    fn item(budget: &Budget, name: &str) -> f64 {
        budget.items.iter().find(|i| i.0 == name).unwrap_or_else(|| panic!("no {name}: {budget:?}")).1
    }

    #[test]
    fn the_first_tokens_items_add_up_to_the_time_the_client_waited() {
        let marks = marks_in(&log().join("\n"));
        let spent = reading(&marks, &TIMED).unwrap();
        let budget = Budget::new(&[&spent], &vec![("attention".to_string(), 0.2), ("experts".to_string(), 0.8)]);
        assert_eq!(budget.wall_ms, 67.0);
        assert_eq!(item(&budget, WAY_IN), 12.0);
        assert_eq!(item(&budget, "n-gram rows read from disk"), 20.0);
        assert_eq!(item(&budget, CPU), 3.0);
        // The GPU worked 25 ms of the 28 the round took.
        assert_eq!((item(&budget, "experts"), item(&budget, "attention"), item(&budget, WAKE)), (20.0, 5.0, 3.0));
        // 1 ms on the model thread, 2 on the way to the client.
        assert_eq!(item(&budget, TOKENS), 3.0);
        assert!(budget.unexplained_ms().abs() < 1e-9, "{budget:?}");
        assert_eq!(budget.idle_ms, 42.0);
        let sizes: Vec<f64> = budget.items.iter().map(|i| i.1).collect();
        assert!(sizes.windows(2).all(|w| w[0] >= w[1]), "ranked by size: {sizes:?}");
    }

    #[test]
    fn writing_is_counted_a_token_and_what_no_item_explains_is_left() {
        let marks = marks_in(&log().join("\n"));
        let spent = writing(&marks, &TIMED).unwrap();
        let budget = Budget::new(&[&spent], &Vec::new());
        // 500 ms over the 100 tokens after the first.
        assert_eq!(budget.wall_ms, 5.0);
        assert_eq!(item(&budget, GPU), 4.0);
        assert_eq!(item(&budget, CPU), 0.3);
        assert_eq!(item(&budget, WAKE), 0.58);
        assert!((budget.unexplained_ms() - (5.0 - 4.0 - 0.3 - 0.58 - 0.03 - 0.08)).abs() < 1e-9, "{budget:?}");
        assert_eq!(budget.idle_ms, 1.0);
    }

    /// A mark's line that also gives the GPU's time from the rounds' first
    /// input copies to their graphs' first nodes, in µs, a plain round's
    /// graphs' and a verify round's commits'.
    fn launched(line: &str, round_us: u64, commit_us: u64) -> String {
        let mut mark: serde_json::Value = serde_json::from_str(line.split_once("ignis chain timing ").unwrap().1).unwrap();
        mark["launch"] = serde_json::json!({
            "round": { "n": 1, "card_us": round_us, "staged_us": 0, "copies_us": 0, "call_us": 0, "flush_us": 0 },
            "commit": { "n": 1, "card_us": commit_us, "staged_us": 0, "copies_us": 0, "call_us": 0, "flush_us": 0 },
        });
        format!("ignis chain timing {mark}")
    }

    #[test]
    fn the_wait_for_the_rounds_launches_is_its_own_line_and_no_work_of_the_gpu() {
        // Of the GPU's 25 ms before the first token, 1 ms went from rounds'
        // first input copies to their graphs' first nodes; of its 400 ms of
        // writing, 20, the plain rounds' and the commits' together.
        let log = log();
        let lines =
            [log[0].clone(), launched(&log[1], 100, 0), launched(&log[2], 600, 500), launched(&log[3], 10_600, 10_500)];
        let marks = marks_in(&lines.join("\n"));
        let reading = Budget::new(&[&reading(&marks, &TIMED).unwrap()], &vec![("experts".to_string(), 1.0)]);
        assert_eq!((item(&reading, LAUNCH), item(&reading, "experts"), item(&reading, WAKE)), (1.0, 24.0, 3.0));
        assert!(reading.unexplained_ms().abs() < 1e-9, "{reading:?}");
        assert_eq!(reading.idle_ms, 43.0);
        let writing = Budget::new(&[&writing(&marks, &TIMED).unwrap()], &Vec::new());
        // Over the 100 tokens after the first.
        let close = |a: f64, b: f64| (a - b).abs() < 1e-9;
        assert!(close(item(&writing, LAUNCH), 0.2) && close(item(&writing, GPU), 3.8), "{writing:?}");
        assert!(close(item(&writing, WAKE), 0.58), "{writing:?}");
        assert!((writing.unexplained_ms() - (5.0 - 4.0 - 0.3 - 0.58 - 0.03 - 0.08)).abs() < 1e-9, "{writing:?}");
        assert!(close(writing.idle_ms, 1.2), "{writing:?}");
        // A build whose lines do not give it waited for none it measured.
        let older = Budget::new(&[&super::writing(&marks_in(&log.join("\n")), &TIMED).unwrap()], &Vec::new());
        assert_eq!((item(&older, LAUNCH), item(&older, GPU), item(&older, WAKE)), (0.0, 4.0, 0.58));
    }

    #[test]
    fn a_build_without_the_clock_has_no_budget_and_says_so() {
        assert!(reading(&marks_in("ignis leaf: something else"), &TIMED).unwrap_err().contains("IGNIS_ROUND_TIMING"));
    }

    #[test]
    fn several_requests_are_weighed_by_what_they_wrote() {
        let spent = |wall_ms: f64, tokens: f64| Spent { wall_ms, units: tokens, gpu_ms: wall_ms, parts: BTreeMap::new() };
        assert_eq!(Budget::new(&[&spent(100.0, 100.0), &spent(900.0, 300.0)], &Vec::new()).wall_ms, 2.5);
    }

    #[test]
    fn a_budgets_table_ranks_by_the_last_build_and_closes_on_the_time_measured_outside() {
        let shares = vec![("experts".to_string(), 0.5), ("hyper-connections".to_string(), 0.5)];
        let marks = marks_in(&log().join("\n"));
        let before = Budget::new(&[&reading(&marks, &TIMED).unwrap()], &shares);
        let mut spent = reading(&marks, &TIMED).unwrap();
        spent.parts.insert("ngram_disk".to_string(), 0.0);
        spent.wall_ms = 48.0;
        let after = Budget::new(&[&spent], &shares);
        let table = table(&[("A".to_string(), Some(before)), ("B".to_string(), Some(after)), ("C".to_string(), None)]);
        let rows: Vec<&str> = table.lines().collect();
        assert_eq!(rows[0], "| where the time goes | A, ms | B, ms | C, ms |");
        assert!(rows[2].starts_with("| experts | 12.50 (19%) | 12.50 (26%) | - |"), "{table}");
        let at = |start: &str| rows.iter().position(|r| r.starts_with(start)).unwrap_or_else(|| panic!("{start}: {table}"));
        assert!(at("| n-gram rows read from disk | 20.00 (30%) | 0.00 (0%)") > at("| the CPU's work"), "{table}");
        assert_eq!(rows[at("| what these do not explain")], "| what these do not explain | 0.00 (0%) | 1.00 (2%) | - |");
        assert_eq!(rows[at("| measured from outside")], "| measured from outside | 67.00 | 48.00 | - |");
        assert_eq!(rows[at("| of it, the GPU stands idle")], "| of it, the GPU stands idle | 42.00 (63%) | 23.00 (48%) | - |");
    }
}
