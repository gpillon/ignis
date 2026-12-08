//! The expert residency's step in its parts (GitHub #854), off a profiler's
//! trace of a server writing: how long each part of the step that finds
//! which experts are on the card keeps the GPU, a token, and how much of it
//! the round waits for.
//!
//! The trace is `nsys stats -r cuda_gpu_trace -f csv` of a capture taken
//! with `--cuda-graph-trace=node`, so that a round's graph shows its kernels.
//! A decode round is a graph launch that samples; a graph cut short by the
//! capture's end samples nothing and is not one. The first `skip` rounds (a
//! warm-up's) are left out.
//!
//! The step, at each MoE layer of a round (`kernel/src/residency.cu`):
//! - on the round's path, before the layer's experts: the resolve
//!   (`resolve_demand`, `resolve_demand_routed`, which also makes the
//!   router's selection), at layer 0 of a rebalancing load the round's
//!   relocation copy, then the demand copy (both `copy_jobs_timed`, the
//!   relocation first);
//! - beside the experts, on the branch the resolve forks: the lookahead (the
//!   next layer's router on this layer's input), its ranking
//!   (`rank_lookahead`), the prefetch's placement (`resolve_prefetch`) and its
//!   copy (`copy_jobs`). The next layer's resolve joins that branch first (the
//!   whole of it before #860, its placement since, the demand copy after it
//!   joining the copy), so a prefetch copy still running when the next layer's
//!   router (since #860: its resolve) has ended holds the round: that wait is
//!   a line of its own.
//!
//! At layer 0 of a rebalancing load the resolve also checks the round's
//! rebalance: what layer 0's resolve takes past the median of the round's
//! other resolves is that check, taken out of the resolve.

use std::collections::{BTreeMap, HashMap};
use std::io::BufRead;

use serde::{Deserialize, Serialize};

/// The step's parts, in the order the tables give them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Part {
    Resolve,
    RebalanceCheck,
    RelocationCopy,
    DemandCopy,
    LookaheadRouter,
    Ranking,
    PrefetchPlacement,
    PrefetchCopy,
}

impl Part {
    pub const ALL: [Part; 8] = [
        Part::Resolve,
        Part::RebalanceCheck,
        Part::RelocationCopy,
        Part::DemandCopy,
        Part::LookaheadRouter,
        Part::Ranking,
        Part::PrefetchPlacement,
        Part::PrefetchCopy,
    ];
}

/// What one trace says, summed over its rounds, in us.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct StepParts {
    /// The decode rounds read, after the skipped ones.
    pub rounds: usize,
    /// Each part's kernels' device time.
    pub device_us: BTreeMap<Part, f64>,
    /// Each part's time with every instant split between the groups at work
    /// in it (the parts, the experts, the rest), as `chain_budget` splits a
    /// round's time between its groups.
    pub attributed_us: BTreeMap<Part, f64>,
    /// The time a layer's resolve waited, past its router's end, on the
    /// previous layer's prefetch copy.
    pub join_wait_us: f64,
    /// The routed experts' own kernels (`experts_decode`).
    pub experts_us: f64,
    /// From each round's first kernel's start to its last kernel's end.
    pub span_us: f64,
}

/// What a kernel of a round is to the step, by its name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Resolve,
    Timed,
    Copy,
    Ranking,
    Placement,
    Router,
    Experts,
    Sampling,
    Other,
}

fn kind_of(name: &str) -> Kind {
    if name.contains("resolve_prefetch") {
        Kind::Placement
    } else if name.contains("resolve_demand") {
        Kind::Resolve
    } else if name.contains("rank_lookahead") {
        Kind::Ranking
    } else if name.contains("copy_jobs_timed") {
        Kind::Timed
    } else if name.contains("copy_jobs") {
        Kind::Copy
    } else if name.contains("router") {
        Kind::Router
    } else if name.contains("experts_decode") {
        Kind::Experts
    } else if name.contains("sampling") {
        Kind::Sampling
    } else {
        Kind::Other
    }
}

#[derive(Debug, Clone, Copy)]
struct Kernel {
    start: u64,
    end: u64,
    kind: Kind,
}

impl Kernel {
    fn took(&self) -> u64 {
        self.end - self.start
    }
}

fn index(part: Part) -> usize {
    Part::ALL.iter().position(|p| *p == part).expect("every part is listed")
}

/// The groups an instant is split between: one a part, the check with the
/// resolve it is inside, then the experts and the rest.
const EXPERTS: usize = Part::ALL.len();
const REST: usize = EXPERTS + 1;

fn group_of(part: Part) -> usize {
    index(if part == Part::RebalanceCheck { Part::Resolve } else { part })
}

/// Each group's time in `kernels` (start, end, group), every instant split
/// between the groups at work in it, in ns.
fn split_instants(kernels: &[(u64, u64, usize)]) -> [f64; REST + 1] {
    let mut edges: Vec<(u64, bool, usize)> = kernels.iter().flat_map(|&(start, end, group)| [(start, true, group), (end, false, group)]).collect();
    edges.sort_unstable();
    let (mut at_work, mut took, mut now) = ([0usize; REST + 1], [0.0f64; REST + 1], 0u64);
    for (at, starts, group) in edges {
        let working = at_work.iter().filter(|&&n| n > 0).count();
        if working > 0 {
            let each = (at - now) as f64 / working as f64;
            took.iter_mut().zip(&at_work).filter(|(_, n)| **n > 0).for_each(|(t, _)| *t += each);
        }
        now = at;
        // At one instant the ends sort before the starts.
        if starts {
            at_work[group] += 1
        } else {
            at_work[group] -= 1
        }
    }
    took
}

fn median(mut values: Vec<u64>) -> u64 {
    values.sort_unstable();
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        (values[n / 2 - 1] + values[n / 2]) / 2
    }
}

/// The sums over the rounds, in ns.
#[derive(Default)]
struct Sums {
    device: [u64; Part::ALL.len()],
    attributed: [f64; Part::ALL.len()],
    join: u64,
    experts: u64,
    span: u64,
}

fn add_round(mut kernels: Vec<Kernel>, sums: &mut Sums) {
    kernels.sort_by_key(|k| (k.start, k.end));
    let all = |kind: Kind| -> Vec<usize> { (0..kernels.len()).filter(|&i| kernels[i].kind == kind).collect() };
    let (resolves, timed, ranks, copies, routers) = (all(Kind::Resolve), all(Kind::Timed), all(Kind::Ranking), all(Kind::Copy), all(Kind::Router));
    // A rebalancing load's layer 0 copies the round's relocation before its demand.
    let relocation = (!resolves.is_empty() && timed.len() == resolves.len() + 1).then(|| timed[0]);
    // A lookahead's router runs on the branch a resolve forks, before the ranking.
    let mut lookahead = vec![false; kernels.len()];
    for &rank in &ranks {
        let at = kernels[rank].start;
        if let Some(fork) = resolves.iter().map(|&r| kernels[r].start).filter(|&s| s < at).max() {
            routers.iter().filter(|&&q| fork < kernels[q].start && kernels[q].start < at).for_each(|&q| lookahead[q] = true);
        }
    }
    let part_of = |i: usize| match kernels[i].kind {
        Kind::Resolve => Some(Part::Resolve),
        Kind::Timed if Some(i) == relocation => Some(Part::RelocationCopy),
        Kind::Timed => Some(Part::DemandCopy),
        Kind::Copy => Some(Part::PrefetchCopy),
        Kind::Ranking => Some(Part::Ranking),
        Kind::Placement => Some(Part::PrefetchPlacement),
        Kind::Router if lookahead[i] => Some(Part::LookaheadRouter),
        _ => None,
    };
    // The rebalance's check: layer 0's resolve past the median of the others.
    let check = match (relocation, resolves.split_first()) {
        (Some(_), Some((&first, rest))) if !rest.is_empty() => {
            kernels[first].took().saturating_sub(median(rest.iter().map(|&r| kernels[r].took()).collect()))
        }
        _ => 0,
    };
    let mut groups = Vec::with_capacity(kernels.len());
    for (i, k) in kernels.iter().enumerate() {
        let part = part_of(i);
        if let Some(part) = part {
            sums.device[index(part)] += k.took();
        }
        if k.kind == Kind::Experts {
            sums.experts += k.took();
        }
        let group = match part {
            Some(part) => group_of(part),
            None if k.kind == Kind::Experts => EXPERTS,
            None => REST,
        };
        groups.push((k.start, k.end, group));
    }
    sums.device[index(Part::Resolve)] -= check;
    sums.device[index(Part::RebalanceCheck)] += check;
    let shared = split_instants(&groups);
    // The check's share of the resolves' split time is its share of their device time.
    let resolves_ns: u64 = resolves.iter().map(|&r| kernels[r].took()).sum();
    let check_split = if resolves_ns > 0 { shared[index(Part::Resolve)] * check as f64 / resolves_ns as f64 } else { 0.0 };
    for part in Part::ALL {
        sums.attributed[index(part)] += match part {
            Part::Resolve => shared[index(Part::Resolve)] - check_split,
            Part::RebalanceCheck => check_split,
            _ => shared[group_of(part)],
        };
    }
    // A resolve joins the previous layer's lookahead first: what of the branch
    // it joined outlasts the layer's own router is the round waiting on it.
    // Before #860 it joined the whole branch, the copy last; since, the
    // placement only (the copy still running at its start), and its demand
    // copy waits for the copy: what of the copy outlasts the resolve is the
    // round waiting too.
    let placements = all(Kind::Placement);
    let latest_before = |of: &[usize], at: u64| of.iter().copied().filter(|&i| kernels[i].start < at).max_by_key(|&i| kernels[i].start);
    for &r in &resolves {
        let (at, done) = (kernels[r].start, kernels[r].end);
        let own_router = routers.iter().copied().filter(|&q| !lookahead[q] && kernels[q].start < at).max_by_key(|&q| kernels[q].start);
        let (Some(q), Some(c)) = (own_router, latest_before(&copies, at)) else { continue };
        let joined = if kernels[c].end <= at {
            kernels[c].end
        } else {
            latest_before(&placements, at).map(|p| kernels[p].end).filter(|&end| end <= at).unwrap_or(at)
        };
        sums.join += joined.saturating_sub(kernels[q].end);
        let demand = timed.iter().copied().filter(|&t| kernels[t].start >= done).min_by_key(|&t| kernels[t].start);
        if let Some(t) = demand {
            sums.join += kernels[t].start.min(kernels[c].end).saturating_sub(done);
        }
    }
    let first = kernels.iter().map(|k| k.start).min().unwrap_or(0);
    let last = kernels.iter().map(|k| k.end).max().unwrap_or(0);
    sums.span += last - first;
}

/// The parts off `trace`, the first `skip` rounds left out.
pub fn split(trace: impl BufRead, skip: usize) -> Result<StepParts, String> {
    let mut lines = trace.lines();
    let header = lines.next().ok_or("the trace is empty")?.map_err(|e| e.to_string())?;
    let columns = crate::chain_budget::fields(header.trim_end());
    let column = |name: &str| columns.iter().position(|c| *c == name).ok_or_else(|| format!("the trace has no column `{name}`"));
    let (start, duration, launch, name) = (column("Start (ns)")?, column("Duration (ns)")?, column("CorrId")?, column("Name")?);
    let mut launches: HashMap<u64, Vec<Kernel>> = HashMap::new();
    for line in lines {
        let line = line.map_err(|e| e.to_string())?;
        let row = crate::chain_budget::fields(line.trim_end());
        let (Some(kernel), Some(Ok(at)), Some(Ok(took)), Some(Ok(launch))) =
            (row.get(name), row.get(start).map(|v| v.parse::<u64>()), row.get(duration).map(|v| v.parse::<u64>()), row.get(launch).map(|v| v.parse::<u64>()))
        else {
            continue;
        };
        // A copy or a memset, or a kernel too short for the trace's clock.
        if took == 0 || kernel.trim_matches('"').starts_with('[') {
            continue;
        }
        launches.entry(launch).or_default().push(Kernel { start: at, end: at + took, kind: kind_of(kernel) });
    }
    let mut rounds: Vec<Vec<Kernel>> =
        launches.into_values().filter(|k| k.len() > 1 && k.iter().any(|k| k.kind == Kind::Sampling)).collect();
    rounds.sort_by_key(|r| r.iter().map(|k| k.start).min());
    if rounds.len() <= skip {
        return Err(format!(
            "the trace has no decode round after the {skip} skipped: {} graph launches sample (a capture needs --cuda-graph-trace=node)",
            rounds.len()
        ));
    }
    let mut sums = Sums::default();
    let read = rounds.len() - skip;
    for round in rounds.into_iter().skip(skip) {
        add_round(round, &mut sums);
    }
    let us = |ns: f64| ns / 1000.0;
    Ok(StepParts {
        rounds: read,
        device_us: Part::ALL.iter().map(|&p| (p, us(sums.device[index(p)] as f64))).collect(),
        attributed_us: Part::ALL.iter().map(|&p| (p, us(sums.attributed[index(p)]))).collect(),
        join_wait_us: us(sums.join as f64),
        experts_us: us(sums.experts as f64),
        span_us: us(sums.span as f64),
    })
}

impl Part {
    fn label(self) -> &'static str {
        match self {
            Part::Resolve => "the resolve, the router's selection with it",
            Part::RebalanceCheck => "the rebalance's check, in layer 0's resolve",
            Part::RelocationCopy => "the rebalance's relocation copy",
            Part::DemandCopy => "the demand copy (`copy_jobs_timed`)",
            Part::LookaheadRouter => "the lookahead's router",
            Part::Ranking => "the lookahead's ranking (`rank_lookahead`)",
            Part::PrefetchPlacement => "the prefetch's placement (`resolve_prefetch`)",
            Part::PrefetchCopy => "the prefetch's copy (`copy_jobs`)",
        }
    }

    /// Whether the part runs on the round's path, before the layer's experts.
    fn on_the_path(self) -> bool {
        matches!(self, Part::Resolve | Part::RebalanceCheck | Part::RelocationCopy | Part::DemandCopy)
    }
}

/// The parts a token, in ms, over `tokens` written in the rounds read.
pub fn render(parts: &StepParts, tokens: u64) -> String {
    let ms = |us: f64| format!("{:.3}", us / tokens as f64 / 1000.0);
    let get = |of: &BTreeMap<Part, f64>, p: Part| of.get(&p).copied().unwrap_or(0.0);
    let mut out = format!("{} decode rounds, {tokens} tokens: ms a token\n\n", parts.rounds);
    out += "| part | where | device | split with the work beside it |\n|---|---|--:|--:|\n";
    for p in Part::ALL {
        let place = if p.on_the_path() { "on the round's path" } else { "beside the experts" };
        out += &format!("| {} | {place} | {} | {} |\n", p.label(), ms(get(&parts.device_us, p)), ms(get(&parts.attributed_us, p)));
    }
    let sum = |of: &BTreeMap<Part, f64>, on: fn(Part) -> bool| Part::ALL.iter().filter(|p| on(**p)).map(|&p| get(of, p)).sum::<f64>();
    out += &format!("| the step, all its parts | | {} | {} |\n", ms(sum(&parts.device_us, |_| true)), ms(sum(&parts.attributed_us, |_| true)));
    out += &format!(
        "| of it on the round's path: the resolve, the check, the relocation and demand copies | | {} | |\n",
        ms(sum(&parts.device_us, Part::on_the_path))
    );
    out += &format!("| the round waiting on the previous layer's prefetch copy | on the round's path | {} | |\n", ms(parts.join_wait_us));
    out += &format!("| the routed experts (`experts_decode`) | | {} | |\n", ms(parts.experts_us));
    out += &format!("| the rounds, first kernel to last | | {} | |\n", ms(parts.span_us));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEADER: &str = "Start (ns),Duration (ns),CorrId,GrdX,GrdY,GrdZ,BlkX,BlkY,BlkZ,Reg/Trd,StcSMem (MB),DymSMem (MB),Bytes (MB),Throughput (MB/s),SrcMemKd,DstMemKd,Device,Ctx,GreenCtx,Strm,Name";
    const ROUTER: &str = "ignis_moe::qwen4_35b_a3b::<unnamed>::router_logits_kernel(const __nv_bfloat16 *, int, const __nv_bfloat16 *, int, float *)";
    const RESOLVE: &str = "void <unnamed>::resolve_demand_routed<(int)256, (int)8>(<unnamed>::Dev, unsigned int, unsigned int, const float *, int *, float *, unsigned int)";
    const TIMED: &str = "<unnamed>::copy_jobs_timed(const <unnamed>::Job *, const unsigned int *, <unnamed>::State *, unsigned long long *, unsigned long long *)";
    const COPY: &str = "<unnamed>::copy_jobs(const <unnamed>::Job *, const unsigned int *)";
    const RANK: &str = "<unnamed>::rank_lookahead(const float *, unsigned int, unsigned int, unsigned int, int *)";
    const PLACE: &str = "<unnamed>::resolve_prefetch(<unnamed>::Dev, unsigned int, unsigned int, const int *, unsigned int, unsigned int)";
    const EXPERTS: &str = "void ignis_moe::qwen4_35b_a3b::<unnamed>::experts_decode_kernel<(bool)0, (bool)0>(ignis_moe::qwen4_35b_a3b::<unnamed>::Args)";
    const SAMPLE: &str = "ninfer::ops::sampling_partial_topk_kernel(const __nv_bfloat16 *, const ninfer::ops::SamplingConfig *, int, int)";
    const GDN: &str = "void ignis::flash_next::gdn::<unnamed>::recurrence_kernel<ignis::flash_next::gdn::<unnamed>::Dims<(int)2048, (int)16>>(int)";

    /// One CSV line: `at` and `took` in us from `base`, the grid's x.
    fn line(base: u64, corr: u64, at: u64, took: u64, grid: u32, name: &str) -> String {
        format!("{},{},{corr},{grid},1,1,256,1,1,32,0.000,0.000,,,,,NVIDIA GeForce RTX 5090 (0),1,,16,\"{name}\"", (base + at) * 1000, took * 1000)
    }

    /// A round of three MoE layers whose layer 0 rebalances, at `base` us:
    /// layer 1's resolve waits 8 us on layer 0's prefetch copy, layer 2's
    /// demand copy is a miss's.
    fn round(base: u64, corr: u64) -> Vec<String> {
        let k = |at, took, grid, name| line(base, corr, at, took, grid, name);
        vec![
            k(0, 2, 1, ROUTER),
            k(3, 5, 1, RESOLVE),
            k(8, 1, 64, TIMED),
            k(9, 1, 16, TIMED),
            k(9, 2, 1, ROUTER),
            k(10, 20, 340, EXPERTS),
            k(11, 8, 1, RANK),
            k(19, 4, 1, PLACE),
            k(23, 17, 16, COPY),
            k(30, 2, 1, ROUTER),
            k(40, 3, 1, RESOLVE),
            k(43, 1, 16, TIMED),
            k(44, 2, 1, ROUTER),
            k(44, 20, 340, EXPERTS),
            k(46, 8, 1, RANK),
            k(54, 4, 1, PLACE),
            k(58, 2, 16, COPY),
            k(64, 2, 1, ROUTER),
            k(66, 3, 1, RESOLVE),
            k(69, 10, 16, TIMED),
            k(79, 20, 340, EXPERTS),
            k(99, 2, 485, SAMPLE),
        ]
    }

    fn trace(lines: Vec<String>) -> String {
        std::iter::once(HEADER.to_string()).chain(lines).collect::<Vec<_>>().join("\n") + "\n"
    }

    /// GitHub #854: each part's device time, the rebalance's check taken out
    /// of layer 0's resolve, the relocation copy told from the demand copy,
    /// the lookahead's router from the layer's own, and the round's wait on a
    /// prefetch copy, over the rounds after the warm-up's; a graph cut short
    /// (no sampling) and the kernels launched one by one are no round.
    #[test]
    fn a_round_is_split_into_the_steps_parts() {
        let mut lines = round(0, 1); // the warm-up's round, skipped
        lines.extend(round(1_000, 2));
        lines.extend(round(2_000, 3));
        // A prompt's kernels, one launch each, and a graph the capture cut.
        lines.push(line(3_000, 4, 0, 50, 1, RESOLVE));
        lines.push(line(3_100, 5, 0, 30, 16, TIMED));
        lines.push(line(3_200, 6, 0, 2, 1, ROUTER));
        lines.push(line(3_200, 6, 3, 5, 1, RESOLVE));
        let parts = split(std::io::Cursor::new(trace(lines)), 1).unwrap();
        assert_eq!(parts.rounds, 2);
        let device = |p: Part| parts.device_us[&p];
        // Resolves 5, 3, 3 a round: layer 0's 2 us past the median is the check.
        assert_eq!(device(Part::Resolve), 2.0 * 9.0);
        assert_eq!(device(Part::RebalanceCheck), 2.0 * 2.0);
        assert_eq!(device(Part::RelocationCopy), 2.0 * 1.0);
        assert_eq!(device(Part::DemandCopy), 2.0 * 12.0);
        assert_eq!(device(Part::LookaheadRouter), 2.0 * 4.0);
        assert_eq!(device(Part::Ranking), 2.0 * 16.0);
        assert_eq!(device(Part::PrefetchPlacement), 2.0 * 8.0);
        assert_eq!(device(Part::PrefetchCopy), 2.0 * 19.0);
        // Layer 1's router ends at 32, its resolve starts at 40 when layer 0's copy ends.
        assert_eq!(parts.join_wait_us, 2.0 * 8.0);
        assert_eq!(parts.experts_us, 2.0 * 60.0);
        assert_eq!(parts.span_us, 2.0 * 101.0);
    }

    /// GitHub #860: a resolve that waits only for the previous layer's
    /// placement runs while that layer's prefetch copy still runs, and its
    /// demand copy waits for the copy instead: the round's wait is from the
    /// resolve's end to the copy's, not from the router's end.
    #[test]
    fn a_demand_copy_waiting_on_the_prefetch_copy_is_the_round_s_wait() {
        let k = |at, took, grid, name| line(0, 1, at, took, grid, name);
        let lines = vec![
            k(0, 2, 1, ROUTER),
            k(3, 5, 1, RESOLVE),
            k(8, 1, 16, TIMED),
            k(9, 2, 1, ROUTER),
            k(10, 20, 340, EXPERTS),
            k(11, 2, 1, RANK),
            k(13, 4, 1, PLACE),
            k(17, 43, 16, COPY),
            k(30, 2, 1, ROUTER),
            k(33, 3, 1, RESOLVE),
            k(61, 1, 16, TIMED),
            k(62, 20, 340, EXPERTS),
            k(82, 2, 485, SAMPLE),
        ];
        let parts = split(std::io::Cursor::new(trace(lines)), 0).unwrap();
        // Layer 1's resolve (33-36) starts after its router (30-32) and the
        // placement (13-17); its demand copy waits for the copy's end at 60.
        assert_eq!(parts.join_wait_us, 24.0);
    }

    /// GitHub #854: an instant two groups work in is half each's: layer 0's
    /// prefetch copy (23-40) shares 23-30 with the experts and 30-32 with the
    /// next router, and runs alone 32-40; layer 1's (58-60) shares it all with
    /// the experts.
    #[test]
    fn an_instant_is_split_between_the_groups_at_work() {
        let parts = split(std::io::Cursor::new(trace(round(0, 1))), 0).unwrap();
        assert_eq!(parts.attributed_us[&Part::PrefetchCopy], 3.5 + 1.0 + 8.0 + 1.0);
        // The ranking (11-19) beside the experts (10-30) all along.
        assert_eq!(parts.attributed_us[&Part::Ranking], 4.0 + 4.0);
        // Layer 2's resolve (66-69) alone.
        let resolve = parts.attributed_us[&Part::Resolve] + parts.attributed_us[&Part::RebalanceCheck];
        assert!(resolve > 3.0, "{resolve}");
    }

    /// GitHub #854: a load whose slots are fixed runs no step: every part is
    /// zero, the experts and the span are still read.
    #[test]
    fn a_fixed_load_has_no_step() {
        let k = |at, took, grid, name| line(0, 1, at, took, grid, name);
        let lines = vec![k(0, 3, 1, ROUTER), k(3, 20, 340, EXPERTS), k(23, 4, 32, GDN), k(27, 3, 1, ROUTER), k(30, 20, 340, EXPERTS), k(50, 2, 485, SAMPLE)];
        let parts = split(std::io::Cursor::new(trace(lines)), 0).unwrap();
        assert_eq!(parts.rounds, 1);
        assert!(Part::ALL.iter().all(|p| parts.device_us.get(p).copied().unwrap_or(0.0) == 0.0), "{parts:?}");
        assert_eq!(parts.join_wait_us, 0.0);
        assert_eq!(parts.experts_us, 40.0);
        assert_eq!(parts.span_us, 52.0);
    }

    /// GitHub #854: the table gives each part a token, in ms, where it runs,
    /// the step's sum, and the round's wait on the prefetch apart from it.
    #[test]
    fn the_table_gives_each_part_a_token() {
        let mut parts = StepParts { rounds: 4, join_wait_us: 400.0, experts_us: 3_200.0, span_us: 16_000.0, ..Default::default() };
        for (i, p) in Part::ALL.iter().enumerate() {
            parts.device_us.insert(*p, 100.0 * (i + 1) as f64);
            parts.attributed_us.insert(*p, 60.0 * (i + 1) as f64);
        }
        let text = render(&parts, 4);
        assert!(text.contains("4 decode rounds, 4 tokens"), "{text}");
        assert!(text.contains("| the resolve, the router's selection with it | on the round's path | 0.025 | 0.015 |"), "{text}");
        assert!(text.contains("| the prefetch's copy (`copy_jobs`) | beside the experts | 0.200 | 0.120 |"), "{text}");
        assert!(text.contains("| the step, all its parts | | 0.900 | 0.540 |"), "{text}");
        assert!(text.contains("| of it on the round's path: the resolve, the check, the relocation and demand copies | | 0.250 | |"), "{text}");
        assert!(text.contains("| the round waiting on the previous layer's prefetch copy | on the round's path | 0.100 | |"), "{text}");
        assert!(text.contains("| the routed experts (`experts_decode`) | | 0.800 | |"), "{text}");
        assert!(text.contains("| the rounds, first kernel to last | | 4.000 | |"), "{text}");
    }

    #[test]
    fn a_trace_without_a_round_is_refused() {
        let err = split(std::io::Cursor::new(trace(vec![line(0, 1, 0, 5, 1, RESOLVE)])), 0).unwrap_err();
        assert!(err.contains("no decode round"), "{err}");
    }
}
