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
/// The kernels that keep and undo a verify round's state.
const VERIFY_KERNELS: &str = "flash_next::verify::";

/// The expert copies host to device (GitHub #929): kernels that read pinned
/// host memory on the card's SMs, beside the work, never work of their own.
const EXPERT_COPIES: &str = "expert copies";

/// How a group's time on the card measured is carried to a smaller card
/// (GitHub #929, [`Read`]): by its grid's waves over the card's SMs at its
/// clock (`compute`), by the two cards' memory bandwidth (`memory`), as it is
/// (`fixed`: small kernels bound by their latency), or at the smaller card's
/// link (`copies`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Class {
    Compute,
    Memory,
    Fixed,
    Copies,
}

impl Class {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Compute => "compute",
            Self::Memory => "memory",
            Self::Fixed => "fixed",
            Self::Copies => "copies",
        }
    }
}

/// The groups, each one's class and what its kernels' names hold, in order:
/// the first that matches takes the kernel. A group whose kernels are of two
/// classes has an entry for each, side by side. A new kernel is named here
/// with its test (`each_familys_kernels_fall_in_its_group`), or it lands in
/// "other kernels".
const GROUPS: [(&str, Class, &[&str]); 20] = [
    (DRAFTING, Class::Fixed, &["flash_next::mtp::", "first_drafts", "append_drafts", "dflash2", "draft_vocab"]),
    ("verification: keeping and undoing a draft's state", Class::Fixed, &[VERIFY_KERNELS]),
    ("sampling", Class::Fixed, &["sampling", "argmax"]),
    ("KV cache: encoding", Class::Compute, &["append_hq", "append_blocks", "append_tail"]),
    ("KV cache: reading", Class::Compute, &["hq_rows"]),
    // GitHub #929: the hyper-connections' norms, reductions and injections read and write rows; their
    // products are tiles.
    // GitHub #958: the prompt waves' norm on one CTA a row (hc_row_norm) reads and writes rows too, and with
    // it the MoE combine it folds on the 8-bit route.
    ("hyper-connections", Class::Memory, &["::hc_norm", "::hc_row_norm", "::hc_reduce", "::hc_inject", "::hc_combine_inject", "::hc_down_activation"]),
    ("hyper-connections", Class::Compute, &["::hc_"]),
    // The GDN decode chain's projections and out projection (GitHub #819) are its FP8 GEMVs, the
    // convolution and the gating riding the first one's epilogue. GitHub #947: the W8A8 products on FP8
    // activations (`gemm_w8a8_kernel`, the speed options' dense route on the trellis file and the NVFP4
    // file's default: the attention's input and output projections, the dense linears and the shared
    // expert, no hyper-connection) are tiles; the per-token quantize of their activations (the shared
    // expert's own, `quantize_rows`, among them) and the six-bit matrices' GEMVs at decode widths read rows.
    ("dense matrices in FP8", Class::Memory, &["::quantize_tokens_kernel", "flash_next::<unnamed>::quantize_rows", "::f6_gemv_kernel"]),
    ("dense matrices in FP8", Class::Compute, &["fp8_", "gemm_w8a8_kernel", "flash_next::gdn::<unnamed>::proj_", "flash_next::gdn::<unnamed>::out_"]),
    // GitHub #929: the router, the lookahead's too (the next layer's router run ahead on this layer's
    // input), apart from the experts. Its logits on the tensor cores (GitHub #930, a card of compute
    // capability 12.0) are a tile product, carried by their grid's waves (the measured card's tile: a
    // smaller card picks its own from its SM count, so their waves there are an estimate); the FP32
    // route's logits and the selection read rows, carried by the memory's bandwidth.
    ("router", Class::Compute, &["::router_logits_mma"]),
    ("router", Class::Memory, &["::router_"]),
    // GitHub #929: the step that finds which experts are on the card, the lookahead's ranking, the
    // prefetch's and the demand's resolution, lending and hand-back, apart from the copies.
    ("expert management: which are on the card", Class::Fixed, &["rank_lookahead", "resolve_", "hand_back", "lend_kernel"]),
    (EXPERT_COPIES, Class::Copies, &["copy_jobs"]),
    ("experts", Class::Compute, &["ignis_moe::"]),
    // The review of spec #926: the prompt's GDN prefill apart from the layers' convolution, gating and
    // norm -- the vendored route's chunked kernels, its q and k norms and the recurrence of its tail
    // under 64 tokens, and ignis's own route (GitHub #933), with the slot copies around the vendored
    // one -- ahead of the layers' group, whose `flash_next::gdn::` would take the copies.
    ("GDN prefill", Class::Compute, &["gated_delta_net::chunked::", "gated_delta_net::recurrent_bf16_direct", "l2norm", "gdn_prefill", "::slot_copy"]),
    ("GDN layers", Class::Compute, &["flash_next::gdn::", "gated_delta_net", "gdn_split_conv"]),
    // GitHub #929: the QSA indexer apart from the sparse attend.
    ("attention: QSA indexer", Class::Compute, &["flash_next::indexer::"]),
    ("attention: QSA sparse attend", Class::Compute, &["flash_next::qsa::", "flash_next::sparse::"]),
    (
        "n-gram embedding",
        Class::Memory,
        &[
            "flash_next::<unnamed>::dequant_rows",
            "flash_next::<unnamed>::gate_rows",
            "flash_next::<unnamed>::conv_add",
            "flash_next::<unnamed>::embed_rows",
            "flash_next::<unnamed>::publish_kernel",
        ],
    ),
    // Kept last: no name above holds it.
    (OTHER, Class::Fixed, &[]),
];

/// The group of `kernel` and its class.
fn entry_of(kernel: &str) -> (&'static str, Class) {
    GROUPS.iter().find(|(_, _, names)| names.iter().any(|name| kernel.contains(name))).map_or((OTHER, Class::Fixed), |&(group, class, _)| (group, class))
}

fn group_of(kernel: &str) -> &'static str {
    entry_of(kernel).0
}

/// The groups by number, in the order their names are matched, each once.
pub fn group_names() -> Vec<&'static str> {
    let mut groups: Vec<&'static str> = GROUPS.iter().map(|g| g.0).collect();
    groups.dedup();
    groups
}

/// Each group's share of the time the GPU worked, the largest first; they add
/// up to 1.
pub type Shares = Vec<(String, f64)>;

/// [`Shares`] of reading a prompt and of writing.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct KernelShares {
    pub reading: Shares,
    pub writing: Shares,
    /// GitHub #867: the writing's graphs by the kind the server's clock counts
    /// them as ([`ROUND`], [`PASS`], [`COMMIT`]): a plain round's and a verify
    /// round's pass by the groups, its commit split into [`DRAFTER`] and
    /// [`COMMITTED`]. A record saved before has none.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub graphs: BTreeMap<String, Shares>,
    /// GitHub #929: the cold prompts read alone, stage by stage ([`reads`]);
    /// a record saved before has none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reads: Vec<Read>,
}

/// The kinds of the rounds' graphs, as the server's clock names them
/// ([`Mark::launch`]): a plain round's, a verify round's pass, its commit.
pub const ROUND: &str = "round";
pub const PASS: &str = "pass";
pub const COMMIT: &str = "commit";

/// A commit graph's two parts (GitHub #867): the drafter's kernels, which
/// make the next round's drafts, and the commit's own, which fold the state a
/// round keeps and restore what it undoes.
pub const DRAFTER: &str = "the drafter";
pub const COMMITTED: &str = "the commit";

/// What a kernel of `flash_next::verify` tells of its graph: a pass saves the
/// state a rejected draft undoes, a commit folds it and restores it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    Other,
    Saves,
    Commits,
}

fn role_of(kernel: &str) -> Role {
    if !kernel.contains(VERIFY_KERNELS) {
        Role::Other
    } else if kernel.contains("::save_") {
        Role::Saves
    } else if kernel.contains("::fold_") || kernel.contains("::restore_") {
        Role::Commits
    } else {
        Role::Other
    }
}

struct Kernel {
    start: u64,
    end: u64,
    launch: u64,
    group: usize,
    role: Role,
}

/// One graph launch: how many kernels it ran, and whether one drafts, saves or
/// commits.
#[derive(Default)]
struct Launch {
    kernels: usize,
    drafts: bool,
    saves: bool,
    commits: bool,
}

/// The fields of a CSV line; a quoted one may hold commas.
pub(crate) fn fields(line: &str) -> Vec<&str> {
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
/// load's own. Each graph is also of the kind the server's clock counts it as
/// (GitHub #867): a verify round's commit folds and restores its state, its
/// pass saves it, and a graph that does neither is a plain round's.
pub fn shares(trace: impl BufRead) -> Result<KernelShares, String> {
    shares_before(trace, u64::MAX)
}

/// [`shares`] of the kernels that start before `before`, in the trace's ns
/// (GitHub #929): the bench leaves out the prompts it read alone last, a
/// [`Read`] each, from its first kernel on.
pub fn shares_before(trace: impl BufRead, before: u64) -> Result<KernelShares, String> {
    let mut lines = trace.lines();
    let header = lines.next().ok_or("the trace is empty")?.map_err(|e| e.to_string())?;
    let columns = fields(header.trim_end());
    let column = |name: &str| columns.iter().position(|c| *c == name).ok_or_else(|| format!("the trace has no column `{name}`"));
    let (start, duration, launch, name) = (column("Start (ns)")?, column("Duration (ns)")?, column("CorrId")?, column("Name")?);

    // The groups by number, drafting first.
    let groups = group_names();
    let verification = groups.iter().position(|g| g.starts_with("verification")).expect("a group of the verify kernels");
    let mut known: HashMap<String, (usize, Role)> = HashMap::new();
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
        if took == 0 || at >= before || kernel.trim_matches('"').starts_with('[') {
            continue;
        }
        let (group, role) = match known.get(*kernel) {
            Some(&known) => known,
            None => {
                let group = groups.iter().position(|g| *g == group_of(kernel)).expect("every group is numbered");
                known.insert(kernel.to_string(), (group, role_of(kernel)));
                (group, role_of(kernel))
            }
        };
        kernels.push(Kernel { start: at, end: at + took, launch, group, role });
    }

    let mut launches: HashMap<u64, Launch> = HashMap::new();
    for k in &kernels {
        let launch = launches.entry(k.launch).or_default();
        launch.kernels += 1;
        launch.drafts |= k.group == 0;
        launch.saves |= k.role == Role::Saves;
        launch.commits |= k.role == Role::Commits;
    }
    let graph = |k: &Kernel| launches[&k.launch].kernels > 1;
    let first_round = kernels.iter().filter(|k| graph(k)).map(|k| k.start).min().ok_or("the trace has no round")?;
    let (mut reading, mut writing) = (Vec::new(), Vec::new());
    let mut by_kind: BTreeMap<&str, Vec<(u64, u64, usize)>> = BTreeMap::new();
    for k in &kernels {
        if graph(k) {
            let launch = &launches[&k.launch];
            writing.push((k.start, k.end, if launch.drafts { 0 } else { k.group }));
            let kind = match (launch.commits, launch.saves) {
                (true, _) => COMMIT,
                (false, true) => PASS,
                (false, false) => ROUND,
            };
            by_kind.entry(kind).or_default().push((k.start, k.end, k.group));
        } else if k.start > first_round {
            reading.push((k.start, k.end, k.group));
        }
    }
    let graphs = by_kind
        .into_iter()
        .map(|(kind, kernels)| {
            let shares = shares_of(&kernels, &groups);
            if kind != COMMIT {
                return (kind.to_string(), shares);
            }
            // A commit graph's instants are split between the groups at work,
            // as every graph's are; then its verify kernels are the commit's
            // own, and every other the drafter's.
            let (own, drafter): (Shares, Shares) = shares.into_iter().partition(|s| s.0 == groups[verification]);
            let sum = |of: Shares| of.iter().map(|s| s.1).sum::<f64>();
            (kind.to_string(), vec![(DRAFTER.to_string(), sum(drafter)), (COMMITTED.to_string(), sum(own))])
        })
        .collect();
    Ok(KernelShares { reading: shares_of(&reading, &groups), writing: shares_of(&writing, &groups), graphs, reads: Vec::new() })
}

/// The time covered by `kernels` (start, end, group), each instant split
/// between the groups at work in it, as shares of the whole.
fn shares_of(kernels: &[(u64, u64, usize)], groups: &[&str]) -> Shares {
    let took = split_instants(kernels, groups.len());
    let whole: f64 = took.iter().sum();
    let mut shares: Shares = groups.iter().zip(&took).filter(|(_, t)| **t > 0.0).map(|(g, t)| (g.to_string(), t / whole)).collect();
    shares.sort_by(|a, b| b.1.total_cmp(&a.1));
    shares
}

/// The time covered by `kernels` (start, end, group of `groups`), each
/// instant split between the groups at work in it: each group's time.
pub(crate) fn split_instants(kernels: &[(u64, u64, usize)], groups: usize) -> Vec<f64> {
    let mut edges: Vec<(u64, bool, usize)> = kernels.iter().flat_map(|&(start, end, group)| [(start, true, group), (end, false, group)]).collect();
    edges.sort_unstable();
    let (mut at_work, mut took, mut now) = (vec![0usize; groups], vec![0.0f64; groups], 0u64);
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
    took
}

// ── a prompt read, stage by stage ─────────────────────────────────────────

/// A gap with no kernel at work this long ends a burst of them (GitHub #929):
/// the bench leaves twice as long before each prompt it reads alone.
pub const READ_GAP_NS: u64 = 1_500_000_000;

/// A card a read is traced on or projected onto (GitHub #929): its SMs, the
/// clock it holds under a prompt's load, its memory's bandwidth and its link
/// to the host. Both are sm_120, whose SM holds 65,536 registers, 1,536
/// threads, 100 KiB of shared memory (and 1 KiB a block for the runtime) and
/// 24 blocks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Card {
    pub name: &'static str,
    pub sms: u64,
    pub clock_mhz: f64,
    pub memory_gbps: f64,
    pub link_gbps: f64,
}

/// The card the bench measures on: 2,809 to 2,850 MHz under a prompt's load
/// at 400 to 530 W, PCIe 5.0 x16.
pub const RTX_5090: Card = Card { name: "RTX 5090", sms: 170, clock_mhz: 2850.0, memory_gbps: 1792.0, link_gbps: 63.0 };
/// The 16 GB card a read is projected onto: 2,767 to 2,805 MHz under a
/// prompt's load, PCIe 4.0 x8 (16 GT/s on 8 lanes, 128b/130b).
pub const RTX_5060_TI: Card = Card { name: "RTX 5060 Ti 16 GB", sms: 36, clock_mhz: 2800.0, memory_gbps: 448.0, link_gbps: 15.75 };

const SM_REGISTERS: u64 = 65_536;
const SM_THREADS: u64 = 1_536;
const SM_SHARED: u64 = 102_400;
const BLOCK_SHARED_RESERVED: u64 = 1_024;
const SM_BLOCKS: u64 = 24;

/// The blocks of a kernel an SM holds at once: its block's threads,
/// registers and shared memory against the SM's.
fn blocks_per_sm(threads: u64, registers: u64, shared: u64) -> u64 {
    let threads = threads.max(1);
    let warps = threads.div_ceil(32);
    let by_registers = SM_REGISTERS / ((registers.max(1) * 32).div_ceil(256) * 256) / warps;
    let by_shared = if shared > 0 { SM_SHARED / (shared + BLOCK_SHARED_RESERVED) } else { SM_BLOCKS };
    (SM_THREADS / threads).min(by_registers).min(by_shared).min(SM_BLOCKS).max(1)
}

/// What one kernel's time on `from` becomes on `to`, by its class: a compute
/// kernel by its grid's waves over each card's SMs at its clock, a memory one
/// by the two memories' bandwidth, the rest as it is.
fn projected(class: Class, grid: u64, threads: u64, registers: u64, shared: u64, from: &Card, to: &Card) -> f64 {
    match class {
        Class::Compute => {
            let resident = blocks_per_sm(threads, registers, shared);
            let waves = |card: &Card| grid.max(1).div_ceil(card.sms * resident) as f64;
            waves(to) / waves(from) * from.clock_mhz / to.clock_mhz
        }
        Class::Memory => from.memory_gbps / to.memory_gbps,
        Class::Fixed | Class::Copies => 1.0,
    }
}

/// One group's time in a read.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Stage {
    pub name: String,
    /// Its kernels' classes.
    pub classes: Vec<Class>,
    /// Each instant of the read split evenly among the kernels at work in it,
    /// the copies left out.
    pub ms: f64,
    /// On the card the read is projected onto: `ms` times its kernels'
    /// projected durations over their measured ones.
    pub projected_ms: Option<f64>,
    /// GitHub #936: its kernels as the trace names them, the longest at work
    /// first, so the record says which route ran; a record saved before has
    /// none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kernels: Vec<KernelTime>,
}

/// GitHub #936: a kernel of a stage, its launches in the read and their time
/// at work, ms, beside other kernels or not.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KernelTime {
    pub name: String,
    pub launches: u64,
    pub ms: f64,
}

/// One prompt read alone, off a profiler's trace (GitHub #929): from its
/// first kernel to the end of its last that is no copy, each group's time,
/// the card standing idle while only copies run and with nothing in flight,
/// and each group projected onto [`RTX_5060_TI`] by its class. The bench
/// names the prompt it read and what the server's counters say it copied.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Read {
    /// The prompt's tokens as the bench asked for them; 0 for a burst it did
    /// not name.
    #[serde(default)]
    pub tokens: u32,
    /// As the server counted them, and of them the tokens it had read
    /// before, which a cold read has none of.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_tokens: Option<u32>,
    /// The client's wait for its first token under the profiler, ms.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_token_ms: Option<f64>,
    /// The expert bytes it copied host to device, from the server's counters
    /// around it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert_bytes: Option<u64>,
    /// The card the trace names, and the one the read is projected onto:
    /// none where the bench does not know the card's figures.
    pub card: String,
    pub onto: Option<String>,
    /// Where its first kernel starts in the trace, ns: not kept.
    #[serde(skip)]
    pub start_ns: u64,
    pub span_ms: f64,
    pub stages: Vec<Stage>,
    /// Of the span, the time no kernel but copies worked: with an expert
    /// copy in flight; (GitHub #951) with the card's own copies only -- to
    /// the host, such as a prompt's state imaged at its publish page, within
    /// its memory, and its memsets; and with nothing.
    pub idle_copies_ms: f64,
    #[serde(default)]
    pub idle_card_copies_ms: f64,
    pub idle_ms: f64,
    /// The copies' time in flight within the span, beside work or not, and
    /// how many ran: copy kernels and host-to-device copies.
    pub copies_ms: f64,
    pub copies: u64,
    /// GitHub #951: how its prompt chunks ran, by the server's counters
    /// around it; none from a server without them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graphs: Option<PromptGraphs>,
}

/// GitHub #951: how a server ran the prompt chunks of what it read, by its
/// counters around it (`ignis_prefill_chunks_total`,
/// `ignis_prefill_graph_*`): as one captured graph or launched kernel by
/// kernel, the graphs that failed, and the host's time taking the graphs
/// before their launches, ms: capturing, updating an exec in place,
/// instantiating one. The card has nothing of the chunk in flight then.
/// GitHub #951 (a server since): the chunks launched from an exec readied
/// ahead, the host's time readying them while the card ran the chunk before,
/// and the most device memory the kept execs took.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct PromptGraphs {
    pub graphed: u64,
    pub eager: u64,
    pub failed: u64,
    pub capture_ms: f64,
    pub update_ms: f64,
    pub instantiate_ms: f64,
    #[serde(default)]
    pub ahead: u64,
    #[serde(default)]
    pub ahead_ms: f64,
    /// The peak the server reports (`ignis_prefill_graph_exec_bytes`): what
    /// its execs were planned to take, or, from a server before GitHub #1024,
    /// what the card's free memory lost around their instantiations.
    #[serde(default)]
    pub peak_exec_bytes: u64,
}

impl PromptGraphs {
    /// The graphs' host time, every part.
    pub fn host_ms(&self) -> f64 {
        self.capture_ms + self.update_ms + self.instantiate_ms
    }

    /// Two readings together.
    pub fn plus(self, other: Self) -> Self {
        Self {
            graphed: self.graphed + other.graphed,
            eager: self.eager + other.eager,
            failed: self.failed + other.failed,
            capture_ms: self.capture_ms + other.capture_ms,
            update_ms: self.update_ms + other.update_ms,
            instantiate_ms: self.instantiate_ms + other.instantiate_ms,
            ahead: self.ahead + other.ahead,
            ahead_ms: self.ahead_ms + other.ahead_ms,
            peak_exec_bytes: self.peak_exec_bytes.max(other.peak_exec_bytes),
        }
    }

    /// As a table's cell: `4 graphed, 1 eager; 23 ms (18 + 4 + 1)`, the
    /// failures where there were any; from a server that readies execs
    /// ahead, `4 graphed (3 readied ahead), 1 eager; 8 ms (6 + 2 + 0), 40 ms
    /// ahead; execs' reported peak 20 MiB`.
    pub fn say(&self) -> String {
        let failed = if self.failed > 0 { format!(", {} failed", self.failed) } else { String::new() };
        let readied = self.ahead > 0 || self.ahead_ms > 0.0;
        let graphed = if readied { format!("{} graphed ({} readied ahead)", self.graphed, self.ahead) } else { format!("{} graphed", self.graphed) };
        let ahead = if readied { format!(", {:.0} ms ahead", self.ahead_ms) } else { String::new() };
        let execs = if self.peak_exec_bytes > 0 { format!("; execs' reported peak {:.0} MiB", self.peak_exec_bytes as f64 / (1u64 << 20) as f64) } else { String::new() };
        format!(
            "{graphed}, {} eager{failed}; {:.0} ms ({:.0} + {:.0} + {:.0}){ahead}{execs}",
            self.eager,
            self.host_ms(),
            self.capture_ms,
            self.update_ms,
            self.instantiate_ms
        )
    }
}

impl Read {
    /// Every stage's projected time, and the card's own copies and the idle
    /// time with nothing in flight as they are.
    pub fn projected_work_ms(&self) -> Option<f64> {
        self.stages.iter().map(|s| s.projected_ms).sum::<Option<f64>>().map(|ms| ms + self.idle_card_copies_ms + self.idle_ms)
    }

    /// The expert bytes at the projected card's link.
    pub fn projected_copies_ms(&self) -> Option<f64> {
        self.onto.as_ref()?;
        Some(self.expert_bytes? as f64 / RTX_5060_TI.link_gbps / 1e6)
    }

    /// The read projected: its work, or its copies where they take longer,
    /// since the copies run beside the work.
    pub fn projected_ms(&self) -> Option<f64> {
        let work = self.projected_work_ms()?;
        Some(self.projected_copies_ms().map_or(work, |copies| copies.max(work)))
    }
}

struct TracedKernel {
    start: u64,
    end: u64,
    /// Its name's place in the trace's names.
    name: usize,
    group: usize,
    class: Class,
    grid: u64,
    threads: u64,
    registers: u64,
    shared: u64,
}

/// The intervals of `spans` merged, in order.
fn merged(mut spans: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    spans.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for (start, end) in spans {
        match out.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => out.push((start, end)),
        }
    }
    out
}

/// The time `a` and `b`, each merged and in order, share.
fn overlap(a: &[(u64, u64)], b: &[(u64, u64)]) -> u64 {
    let (mut shared, mut j) = (0, 0);
    for &(start, end) in a {
        while j < b.len() && b[j].1 <= start {
            j += 1;
        }
        shared += b[j..].iter().take_while(|s| s.0 < end).map(|&(s, e)| end.min(e).saturating_sub(start.max(s))).sum::<u64>();
    }
    shared
}

/// Every burst of kernels off a trace (`nsys stats -r cuda_gpu_trace -f
/// csv`), in order, as a [`Read`] (GitHub #929): kernels with less than
/// [`READ_GAP_NS`] of no kernel between them, a burst of copies alone left
/// out. The bench reads its cold prompts last, each after a gap, so the last
/// bursts are theirs.
pub fn reads(trace: impl BufRead) -> Result<Vec<Read>, String> {
    let mut lines = trace.lines();
    let header = lines.next().ok_or("the trace is empty")?.map_err(|e| e.to_string())?;
    let columns = fields(header.trim_end());
    let column = |name: &str| columns.iter().position(|c| *c == name).ok_or_else(|| format!("the trace has no column `{name}`"));
    let (start, duration, name, device) = (column("Start (ns)")?, column("Duration (ns)")?, column("Name")?, column("Device")?);
    let grid = [column("GrdX")?, column("GrdY")?, column("GrdZ")?];
    let block = [column("BlkX")?, column("BlkY")?, column("BlkZ")?];
    let (registers, shared) = (column("Reg/Trd")?, [column("StcSMem (MB)")?, column("DymSMem (MB)")?]);

    let groups = group_names();
    let (mut known, mut names): (HashMap<String, (usize, Class, usize)>, Vec<String>) = (HashMap::new(), Vec::new());
    let (mut kernels, mut host_copies, mut card_copies, mut card) = (Vec::new(), Vec::new(), Vec::new(), String::new());
    for line in lines {
        let line = line.map_err(|e| e.to_string())?;
        let row = fields(line.trim_end());
        let whole = |i: usize| row.get(i).and_then(|v| v.parse::<u64>().ok());
        let (Some(kernel), Some(at), Some(took)) = (row.get(name), whole(start), whole(duration)) else { continue };
        if took == 0 {
            continue;
        }
        let kernel = kernel.trim_matches('"');
        if kernel.starts_with('[') {
            // GitHub #951: every other copy or memset is the card's own work, not idle with nothing in
            // flight.
            if kernel.contains("Host-to-Device") {
                host_copies.push((at, at + took));
            } else {
                card_copies.push((at, at + took));
            }
            continue;
        }
        if card.is_empty() {
            card = row.get(device).map_or("", |d| d.trim_matches('"')).to_string();
        }
        let (group, class, id) = *known.entry(kernel.to_string()).or_insert_with(|| {
            let (group, class) = entry_of(kernel);
            names.push(kernel.to_string());
            (groups.iter().position(|g| *g == group).expect("every group is numbered"), class, names.len() - 1)
        });
        let product = |of: &[usize; 3]| of.iter().map(|&i| whole(i).unwrap_or(1)).product::<u64>();
        // The profiler gives shared memory in MB of 10^6 bytes, to the kilobyte.
        let megabytes = |i: usize| row.get(i).and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0);
        let shared = (shared.iter().map(|&i| megabytes(i)).sum::<f64>() * 1e6).round() as u64;
        kernels.push(TracedKernel { start: at, end: at + took, name: id, group, class, grid: product(&grid), threads: product(&block), registers: whole(registers).unwrap_or(0), shared });
    }
    kernels.sort_by_key(|k| k.start);
    let from = [RTX_5090].into_iter().find(|c| card.contains(c.name));

    let mut bursts: Vec<&[TracedKernel]> = Vec::new();
    let (mut first, mut end) = (0, 0u64);
    for (i, k) in kernels.iter().enumerate() {
        if i > first && k.start > end + READ_GAP_NS {
            bursts.push(&kernels[first..i]);
            first = i;
        }
        end = if i == first { k.end } else { end.max(k.end) };
    }
    if first < kernels.len() {
        bursts.push(&kernels[first..]);
    }
    host_copies.sort_unstable();
    card_copies.sort_unstable();
    Ok(bursts.into_iter().filter_map(|burst| read_of(burst, &host_copies, &card_copies, &groups, &names, &card, from.as_ref())).collect())
}

/// One burst as a [`Read`]; `None` for one of copies alone.
fn read_of(
    burst: &[TracedKernel], host_copies: &[(u64, u64)], card_copies: &[(u64, u64)], groups: &[&str], names: &[String], card: &str,
    from: Option<&Card>,
) -> Option<Read> {
    let work: Vec<&TracedKernel> = burst.iter().filter(|k| k.class != Class::Copies).collect();
    let (t0, t1) = (burst.first()?.start, work.iter().map(|k| k.end).max()?);
    // Each instant split evenly among the kernels at work, so overlapping
    // streams are not counted twice; the instants with none are idle.
    let mut edges: Vec<(u64, bool, usize)> = work.iter().flat_map(|k| [(k.start, true, k.group), (k.end, false, k.group)]).collect();
    edges.sort_unstable();
    let (mut at_work, mut took, mut idle, mut now) = (vec![0u64; groups.len()], vec![0.0f64; groups.len()], Vec::new(), t0);
    for (at, starts, group) in edges {
        let working: u64 = at_work.iter().sum();
        if at > now {
            if working == 0 {
                idle.push((now, at));
            } else {
                let each = (at - now) as f64 / working as f64;
                took.iter_mut().zip(&at_work).for_each(|(t, &n)| *t += each * n as f64);
            }
            now = at;
        }
        // At one instant the ends sort before the starts.
        if starts { at_work[group] += 1 } else { at_work[group] -= 1 }
    }
    let clip = |(s, e): (u64, u64)| (s < t1 && e > t0).then(|| (s.max(t0), e.min(t1)));
    let own = burst.iter().filter(|k| k.class == Class::Copies).map(|k| (k.start, k.end));
    let beside = host_copies.iter().copied().skip_while(|c| c.1 <= t0).take_while(|c| c.0 < t1);
    let copy_spans: Vec<(u64, u64)> = own.chain(beside).filter_map(clip).collect();
    let copies = copy_spans.len() as u64;
    let in_flight = merged(copy_spans);
    let idle_copies = overlap(&idle, &in_flight);
    // The card's own copies, where no expert copy is in flight too: the expert copies' and theirs
    // together, less the expert copies'.
    let own: Vec<(u64, u64)> = card_copies.iter().copied().skip_while(|c| c.1 <= t0).take_while(|c| c.0 < t1).filter_map(clip).collect();
    let either = merged(in_flight.iter().copied().chain(own).collect());
    let idle_card_copies = overlap(&idle, &either) - idle_copies;
    let idle_all: u64 = idle.iter().map(|(s, e)| e - s).sum();
    let ms = |ns: f64| ns / 1e6;
    let stages = groups
        .iter()
        .enumerate()
        .filter(|&(g, _)| took[g] > 0.0)
        .map(|(g, name)| {
            let of: Vec<&&TracedKernel> = work.iter().filter(|k| k.group == g).collect();
            let mut classes: Vec<Class> = of.iter().map(|k| k.class).collect();
            classes.sort_unstable();
            classes.dedup();
            let projected_ms = from.map(|from| {
                let measured: f64 = of.iter().map(|k| (k.end - k.start) as f64).sum();
                let carried: f64 =
                    of.iter().map(|k| (k.end - k.start) as f64 * projected(k.class, k.grid, k.threads, k.registers, k.shared, from, &RTX_5060_TI)).sum();
                ms(took[g]) * carried / measured
            });
            let mut by_name: BTreeMap<usize, (u64, u64)> = BTreeMap::new();
            for k in &of {
                let kernel = by_name.entry(k.name).or_default();
                (kernel.0, kernel.1) = (kernel.0 + 1, kernel.1 + (k.end - k.start));
            }
            let mut kernels: Vec<KernelTime> =
                by_name.into_iter().map(|(id, (launches, ns))| KernelTime { name: names[id].clone(), launches, ms: ms(ns as f64) }).collect();
            kernels.sort_by(|a, b| b.ms.total_cmp(&a.ms).then_with(|| a.name.cmp(&b.name)));
            Stage { name: name.to_string(), classes, ms: ms(took[g]), projected_ms, kernels }
        })
        .collect();
    Some(Read {
        tokens: 0,
        prompt_tokens: None,
        cached_tokens: None,
        first_token_ms: None,
        expert_bytes: None,
        card: card.to_string(),
        onto: from.map(|_| RTX_5060_TI.name.to_string()),
        start_ns: t0,
        span_ms: ms((t1 - t0) as f64),
        stages,
        idle_copies_ms: ms(idle_copies as f64),
        idle_card_copies_ms: ms(idle_card_copies as f64),
        idle_ms: ms((idle_all - idle_copies - idle_card_copies) as f64),
        copies_ms: ms(in_flight.iter().map(|(s, e)| e - s).sum::<u64>() as f64),
        copies,
        graphs: None,
    })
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
    /// GitHub #867: the rounds' graphs by kind ([`ROUND`], [`PASS`],
    /// [`COMMIT`]); none where the build's lines do not give their work.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub graphs: BTreeMap<String, Graphs>,
}

/// One kind of the rounds' graph launches between two marks (GitHub #867):
/// how many, and in ms of the GPU's clock the work of the pieces they were in,
/// each from its round's first input copy to its end, and of it the time to the
/// graph's first node.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Graphs {
    pub n: u64,
    pub worked_ms: f64,
    pub card_ms: f64,
}

impl Graphs {
    fn add(self, other: Self) -> Self {
        Self { n: self.n + other.n, worked_ms: self.worked_ms + other.worked_ms, card_ms: self.card_ms + other.card_ms }
    }
}

fn ms(from_us: u64, to_us: u64) -> f64 {
    (to_us as f64 - from_us as f64) / 1000.0
}

/// One kind of the rounds' graph launches at a mark
/// (`ignis_core::chain_timing::Launches`), in µs: on the GPU's clock from the
/// first input copy to the graph's first node, and of it from the copies' end;
/// on the host's the copies', the launch's and the flush's calls; on the GPU's
/// clock the whole of the pieces the launches were in (GitHub #867), which a
/// build before gives none of.
#[derive(Debug, Clone, Copy, Default, PartialEq, Deserialize)]
pub struct Launches {
    pub n: u64,
    pub card_us: u64,
    pub staged_us: u64,
    pub copies_us: u64,
    pub call_us: u64,
    pub flush_us: u64,
    #[serde(default)]
    pub worked_us: u64,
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
    let graphs = to
        .launch
        .iter()
        .filter_map(|(kind, at)| {
            let since = from.launch.get(kind).copied().unwrap_or_default();
            // A build whose lines do not give a kind's work measured none of it.
            let n = at.n.saturating_sub(since.n);
            (n > 0 && at.worked_us > since.worked_us)
                .then(|| (kind.clone(), Graphs { n, worked_ms: ms(since.worked_us, at.worked_us), card_ms: ms(since.card_us, at.card_us) }))
        })
        .collect();
    Spent { wall_ms, units, gpu_ms: worked_ms - launch_ms, parts, graphs }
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

// ── a drafted round's extra cost ──────────────────────────────────────────

const VERIFY_COLUMNS: &str = "verify columns";
const LAUNCHES: &str = "from the first input copies to the graphs' first nodes";

/// What a drafted round costs over a plain one (GitHub #867), in ms a round of
/// the GPU's clock.
#[derive(Debug, Clone, PartialEq)]
pub struct RoundExtra {
    /// The verify rounds it is of.
    pub rounds: u64,
    /// A verify round, its pass and its commit, and a plain round.
    pub round_ms: f64,
    pub plain_ms: f64,
    /// The extra cost: its verify columns, by stage where both loads' traces
    /// split their graphs; the commit graph, as [`DRAFTER`] and [`COMMITTED`]
    /// where the drafting load's trace splits it; and the wait for the
    /// graphs' first nodes, a verify round's two against a plain round's one.
    /// They add up to [`RoundExtra::extra_ms`].
    pub verify: Vec<(String, f64)>,
    pub commit: Vec<(String, f64)>,
    pub launches_ms: f64,
}

impl RoundExtra {
    pub fn extra_ms(&self) -> f64 {
        self.round_ms - self.plain_ms
    }
}

/// The graphs of `kind` in `spent`, together.
fn graphs_of(spent: &[&Spent], kind: &str) -> Graphs {
    spent.iter().filter_map(|s| s.graphs.get(kind)).fold(Graphs::default(), |all, g| all.add(*g))
}

/// A drafted round's extra cost over a plain round (GitHub #867): `plain` a
/// load's requests that do not draft, `drafted` a drafting load's, each with
/// the shares of its own trace's graphs ([`KernelShares::graphs`], empty
/// where it has none). A verify round is its pass and its commit; a plain
/// round, its graph. `None` where either has no such graphs whose work its
/// clock gave.
pub fn round_extra(
    plain: &[&Spent],
    plain_shares: &BTreeMap<String, Shares>,
    drafted: &[&Spent],
    drafted_shares: &BTreeMap<String, Shares>,
) -> Option<RoundExtra> {
    let (round, pass, commit) = (graphs_of(plain, ROUND), graphs_of(drafted, PASS), graphs_of(drafted, COMMIT));
    if round.n == 0 || pass.n == 0 {
        return None;
    }
    let (plains, rounds) = (round.n as f64, pass.n as f64);
    // Each graph's own work, from its first node to its piece's end, a round.
    let own = |g: Graphs, n: f64| (g.worked_ms - g.card_ms) / n;
    let (plain_graph, pass_graph, commit_graph) = (own(round, plains), own(pass, rounds), own(commit, rounds));
    let split = |of: &BTreeMap<String, Shares>, kind: &str| of.get(kind).filter(|s| !s.is_empty()).cloned();
    let verify = match (split(plain_shares, ROUND), split(drafted_shares, PASS)) {
        (Some(plain), Some(pass)) => {
            let share = |shares: &Shares, stage: &str| shares.iter().find(|s| s.0 == stage).map_or(0.0, |s| s.1);
            let mut stages: Vec<&str> = pass.iter().chain(&plain).map(|s| s.0.as_str()).collect();
            stages.sort_unstable();
            stages.dedup();
            let mut verify: Vec<(String, f64)> = stages
                .into_iter()
                .map(|stage| (format!("{VERIFY_COLUMNS}: {stage}"), pass_graph * share(&pass, stage) - plain_graph * share(&plain, stage)))
                .collect();
            verify.sort_by(|a, b| b.1.total_cmp(&a.1));
            verify
        }
        _ => vec![(format!("{VERIFY_COLUMNS}, not split by kernels"), pass_graph - plain_graph)],
    };
    let commit_split = match split(drafted_shares, COMMIT) {
        Some(shares) => [DRAFTER, COMMITTED]
            .iter()
            .map(|part| (part.to_string(), commit_graph * shares.iter().find(|s| s.0 == *part).map_or(0.0, |s| s.1)))
            .collect(),
        None => vec![(format!("{DRAFTER} and {COMMITTED}, not split by kernels"), commit_graph)],
    };
    Some(RoundExtra {
        rounds: pass.n,
        round_ms: (pass.worked_ms + commit.worked_ms) / rounds,
        plain_ms: round.worked_ms / plains,
        verify,
        commit: commit_split,
        launches_ms: (pass.card_ms + commit.card_ms) / rounds - round.card_ms / plains,
    })
}

/// The builds' drafted rounds beside each other (GitHub #867), the verify
/// columns ranked by the last build's; a build without one has `-`.
pub fn extra_table(builds: &[(String, Option<RoundExtra>)]) -> String {
    let extras: Vec<Option<&RoundExtra>> = builds.iter().map(|b| b.1.as_ref()).collect();
    let mut stages: Vec<&str> = Vec::new();
    for extra in extras.iter().rev().flatten() {
        for (name, _) in extra.verify.iter().chain(&extra.commit) {
            if !stages.contains(&name.as_str()) {
                stages.push(name);
            }
        }
    }
    // The verify columns first, then the commit graph's parts.
    stages.sort_by_key(|name| !name.starts_with(VERIFY_COLUMNS));
    let row = |label: &str, of: &dyn Fn(&RoundExtra) -> String| {
        let cells: String = extras.iter().map(|e| format!(" {} |", e.map_or("-".to_string(), of))).collect();
        format!("| {label} |{cells}\n")
    };
    let item = |of: f64| format!("{:+.3}", if of.abs() < 0.0005 { 0.0 } else { of });
    let find = |e: &RoundExtra, name: &str| e.verify.iter().chain(&e.commit).find(|i| i.0 == name).map_or(0.0, |i| i.1);
    let mut out = format!("| a drafted round over a plain one |{}\n", builds.iter().map(|b| format!(" {}, ms a round |", b.0)).collect::<String>());
    out.push_str(&format!("|---|{}\n", "--:|".repeat(builds.len())));
    let verified = stages.iter().take_while(|name| name.starts_with(VERIFY_COLUMNS)).count();
    for name in &stages[..verified] {
        out.push_str(&row(name, &|e| item(find(e, name))));
    }
    out.push_str(&row(&format!("{VERIFY_COLUMNS}, all"), &|e| item(e.verify.iter().map(|i| i.1).sum())));
    for name in &stages[verified..] {
        out.push_str(&row(name, &|e| item(find(e, name))));
    }
    out.push_str(&row(LAUNCHES, &|e| item(e.launches_ms)));
    out.push_str(&row("extra over a plain round", &|e| item(e.extra_ms())));
    out.push_str(&row("a drafted round, its pass and its commit", &|e| format!("{:.3}", e.round_ms)));
    out.push_str(&row("a plain round, with no drafting", &|e| format!("{:.3}", e.plain_ms)));
    out.push_str(&row("verify rounds", &|e| e.rounds.to_string()));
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
        assert_eq!(shares.reading, [("dense matrices in FP8".to_string(), 0.75), ("attention: QSA sparse attend".to_string(), 0.25)]);
        assert_eq!(shares.writing.len(), 2);
    }

    /// GitHub #929: each family of the kernels a Qwen4-35B-A3B prompt read
    /// runs, by the names a trace gives them, in its group; a name no family
    /// holds is "other kernels". The review of spec #926: the GDN prefill is
    /// a group apart, and the router's tensor-core product is of the compute
    /// class beside the FP32 route's memory one.
    #[test]
    fn each_familys_kernels_fall_in_its_group() {
        let families: [(&str, &[&str]); 13] = [
            (
                "router",
                &[
                    "ignis_moe::qwen4_35b_a3b::<unnamed>::router_logits_wide_kernel(const __nv_bfloat16 *, int, const __nv_bfloat16 *, float *)",
                    "ignis_moe::qwen4_35b_a3b::<unnamed>::router_logits_kernel(const __nv_bfloat16 *, int, const __nv_bfloat16 *, int, float *)",
                    "ignis_moe::qwen4_35b_a3b::<unnamed>::router_select_kernel(const float *, int, int *, float *)",
                    // GitHub #930: the prompt router on the tensor cores.
                    "void ignis_moe::qwen4_35b_a3b::<unnamed>::router_logits_mma_kernel<(int)64>(const __nv_bfloat16 *, int, const __nv_bfloat16 *, float *)",
                ],
            ),
            (
                "expert management: which are on the card",
                &[
                    "<unnamed>::rank_lookahead(const float *, unsigned int, unsigned int, unsigned int, int *)",
                    "<unnamed>::resolve_prefetch(<unnamed>::Dev, unsigned int, unsigned int, const int *, unsigned int, unsigned int)",
                    "<unnamed>::resolve_demand(<unnamed>::Dev, unsigned int, unsigned int, const int *, unsigned int, const int *, unsigned int, unsigned int)",
                    "void <unnamed>::resolve_demand_routed<(int)256, (int)8>(<unnamed>::Dev, unsigned int, unsigned int, const float *, int *, float *, unsigned int)",
                    "<unnamed>::hand_back_evict_kernel(<unnamed>::Dev)",
                    "<unnamed>::hand_back_extent_kernel(<unnamed>::Dev, unsigned int)",
                    "<unnamed>::hand_back_finish_kernel(<unnamed>::Dev)",
                    "<unnamed>::lend_kernel(<unnamed>::Dev)",
                ],
            ),
            (
                "expert copies",
                &[
                    "<unnamed>::copy_jobs(const <unnamed>::Job *, const unsigned int *)",
                    "<unnamed>::copy_jobs_timed(const <unnamed>::Job *, const unsigned int *, <unnamed>::State *, unsigned long long *, unsigned long long *)",
                ],
            ),
            (
                "attention: QSA indexer",
                &[
                    "void ignis::flash_next::indexer::<unnamed>::score_kernel<(int)16, (int)4>(ignis::flash_next::indexer::<unnamed>::RowArgs, ignis::flash_next::indexer::Paged, const __nv_bfloat16 *, int, float, float *, int)",
                    "ignis::flash_next::indexer::<unnamed>::select_passes_kernel(ignis::flash_next::indexer::<unnamed>::SelectArgs)",
                    // GitHub #950: a prompt chunk's select, one read of each row's scores.
                    "ignis::flash_next::indexer::<unnamed>::select_once_kernel(ignis::flash_next::indexer::<unnamed>::SelectArgs)",
                    "ignis::flash_next::indexer::<unnamed>::queries_kernel(ignis::flash_next::indexer::<unnamed>::RowArgs, ignis::flash_next::indexer::Rope, const __nv_bfloat16 *, const __nv_bfloat16 *, int, int, float)",
                    // GitHub #931: the prompt's scores on the tensor cores.
                    "void ignis::flash_next::indexer::<unnamed>::score_mma_kernel<(int)64, (int)32, (int)16, (bool)0>(ignis::flash_next::indexer::<unnamed>::RowArgs, ignis::flash_next::indexer::Paged, const __nv_bfloat16 *, float, float *, int, int)",
                    // GitHub #950, round 2: its tiles, and its stages overlapped.
                    "void ignis::flash_next::indexer::<unnamed>::score_mma_kernel<(int)64, (int)64, (int)16, (bool)0>(ignis::flash_next::indexer::<unnamed>::RowArgs, ignis::flash_next::indexer::Paged, const __nv_bfloat16 *, float, float *, int, int)",
                    "void ignis::flash_next::indexer::<unnamed>::score_mma_kernel<(int)32, (int)32, (int)8, (bool)0>(ignis::flash_next::indexer::<unnamed>::RowArgs, ignis::flash_next::indexer::Paged, const __nv_bfloat16 *, float, float *, int, int)",
                    "void ignis::flash_next::indexer::<unnamed>::score_mma_kernel<(int)64, (int)32, (int)16, (bool)1>(ignis::flash_next::indexer::<unnamed>::RowArgs, ignis::flash_next::indexer::Paged, const __nv_bfloat16 *, float, float *, int, int)",
                ],
            ),
            (
                "attention: QSA sparse attend",
                &[
                    "void ignis::flash_next::sparse::<unnamed>::staged_prompt_attend_kernel<(int)8>(ignis::flash_next::sparse::<unnamed>::AttendArgs, ignis::flash_next::sparse::PromptRows, bool)",
                    "void ignis::flash_next::sparse::<unnamed>::dense_prompt_attend_kernel<(int)8>(ignis::flash_next::sparse::<unnamed>::PromptDenseArgs)",
                    "void ignis::flash_next::sparse::<unnamed>::prompt_rows_kernel<(bool)1>(ignis::flash_next::sparse::<unnamed>::HqArgs, int)",
                    "void ignis::flash_next::sparse::<unnamed>::combine_kernel<(int)8>(const float *, const float2 *, int, int, int, __nv_bfloat16 *, const __nv_bfloat16 *)",
                    "void ignis::flash_next::qsa::<unnamed>::prepare_kernel<(int)16>(ignis::flash_next::qsa::<unnamed>::PrepareArgs)",
                    "ignis::flash_next::qsa::<unnamed>::gate_kernel(const __nv_bfloat16 *, __nv_bfloat16 *, long long)",
                    "void ignis::flash_next::qsa::<unnamed>::dense_kernel<(int)16>(ignis::flash_next::qsa::<unnamed>::DenseArgs)",
                    // GitHub #932, #949: the prompt's query rows in pairs (the Union form of 2) walking their lists' union.
                    "void ignis::flash_next::sparse::<unnamed>::pair_prompt_attend_kernel<(int)8>(ignis::flash_next::sparse::<unnamed>::AttendArgs, ignis::flash_next::sparse::PromptRows, int)",
                    // GitHub #949: in groups of 4 or 8.
                    "void ignis::flash_next::sparse::<unnamed>::union_prompt_attend_kernel<(int)4>(ignis::flash_next::sparse::<unnamed>::AttendArgs, ignis::flash_next::sparse::PromptRows, int)",
                    "void ignis::flash_next::sparse::<unnamed>::union_prompt_attend_kernel<(int)8>(ignis::flash_next::sparse::<unnamed>::AttendArgs, ignis::flash_next::sparse::PromptRows, int)",
                    // GitHub #949, round 2: each row of a group its own products over the group's union.
                    "ignis::flash_next::sparse::<unnamed>::rows_prompt_attend_kernel(ignis::flash_next::sparse::<unnamed>::AttendArgs, ignis::flash_next::sparse::PromptRows, ignis::flash_next::sparse::<unnamed>::RowsLaunch)",
                    // GitHub #960: the gate writing the o projection's FP8 activations.
                    "void ignis::flash_next::qsa::<unnamed>::gate_codes_kernel<(int)2>(const __nv_bfloat16 *, __nv_bfloat16 *, bool, unsigned char *, float *)",
                ],
            ),
            (
                "GDN layers",
                &[
                    "void ignis::flash_next::gdn::<unnamed>::conv_kernel<(int)32>(const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *, const int *, int, int, int, bool)",
                    "ignis::flash_next::gdn::<unnamed>::gated_norm_kernel(const __nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bfloat16 *, float, __nv_bfloat16 *, int)",
                    // GitHub #960: the gated norm writing the out projection's FP8 activations.
                    "void ignis::flash_next::gdn::<unnamed>::gated_norm_codes_kernel<(int)32>(const __nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bfloat16 *, float, __nv_bfloat16 *, unsigned char *, float *)",
                    "gdn_split_conv_kernel(const __nv_bfloat16 *, const __nv_bfloat16 *)",
                    // A one-token call's recurrence, the vendored snapshot form: no prompt's prefill.
                    "void ninfer::ops::detail::gated_delta_net::recurrent_snapshot_kernel<(bool)1, (bool)0>(ninfer::ops::detail::gated_delta_net::SnapshotAccess<(bool)1, (bool)0>)",
                ],
            ),
            (
                "dense matrices in FP8",
                &[
                    "void ignis_moe::<unnamed>::fp8_mma_tiled_kernel<ignis_moe::<unnamed>::Tile<(int)128, (int)128, (int)2, (int)4, (int)3, (int)2>, (int)0>(const __nv_bfloat16 *, int, int, int)",
                    "void ignis_moe::<unnamed>::fp8_mma_kernel<(int)1>(const __nv_bfloat16 *, int, int, int, ignis_moe::<unnamed>::Fp8Weight, ignis_moe::<unnamed>::Fp8Weight, void *, int)",
                    "void ignis::flash_next::gdn::<unnamed>::proj_paired_kernel<ignis::flash_next::gdn::<unnamed>::Dims<(int)2048, (int)32>, (bool)1, (int)3, (bool)1>(ignis::flash_next::gdn::<unnamed>::ProjArgs)",
                    // GitHub #947: the W8A8 product on FP8 activations, its activations' quantize and the
                    // six-bit matrices' GEMV, as the speed options' 65,536-token read named them.
                    "void ignis_image::<unnamed>::gemm_w8a8_kernel<ignis_image::<unnamed>::TileConfig<(int)128, (int)256, (int)64, (int)4, (int)2, (int)4, (int)1>, (int)0, (bool)0>(ignis_image::<unnamed>::GemmArgs)",
                    "ignis_image::<unnamed>::quantize_tokens_kernel(const __nv_bfloat16 *, int, unsigned char *, float *)",
                    "void <unnamed>::f6_gemv_kernel<(int)0, (int)2, (int)4>(const __nv_bfloat16 *, int, <unnamed>::Segments, <unnamed>::F6Weight, int)",
                    // The shared expert's activations quantized, as the speed options' baseline read of #947 named it.
                    "ignis::flash_next::<unnamed>::quantize_rows(const __nv_bfloat16 *, int, int, unsigned char *, float *)",
                    // GitHub #957, round 2: its persistent form, the five dense products' route; round 3: on TMA
                    // boxes (the default), on the loaders' copies (IGNIS_FP8_W8A8_TMA=0) and its six-bit form, the
                    // loaders decoding the codes (behind IGNIS_FP8_W8A8_F6_LOADER=1).
                    "void ignis_image::<unnamed>::gemm_w8a8_kernel_persistent<(int)0, (int)0, (int)0, (bool)1>(ignis_image::<unnamed>::GemmPersistentArgs, ignis_image::<unnamed>::PersistentMaps)",
                    "void ignis_image::<unnamed>::gemm_w8a8_kernel_persistent<(int)0, (int)0, (int)0, (bool)0>(ignis_image::<unnamed>::GemmPersistentArgs, ignis_image::<unnamed>::PersistentMaps)",
                    "void ignis_image::<unnamed>::gemm_w8a8_kernel_persistent<(int)0, (int)0, (int)1, (bool)0>(ignis_image::<unnamed>::GemmPersistentArgs, ignis_image::<unnamed>::PersistentMaps)",
                    // GitHub #956: the 16-bit route's equal-share form, the products of one x in one launch among its calls.
                    "void ignis_moe::<unnamed>::fp8_mma_shares_kernel<(int)0>(const __nv_bfloat16 *, int, int, ignis_moe::Fp8Shares, int, int, int, int)",
                    // GitHub #956, round 3: its persistent form, one CTA an SM on TMA stages.
                    "ignis_moe::<unnamed>::fp8_mma_persistent_kernel(ignis_moe::<unnamed>::Fp8PersistentArgs, ignis_moe::<unnamed>::Fp8PersistentMaps)",
                ],
            ),
            (
                "experts",
                &[
                    "ignis_moe::qwen4_35b_a3b::<unnamed>::prepared_gate_up_kernel(ignis_moe::qwen4_35b_a3b::<unnamed>::Params)",
                    "ignis_moe::qwen4_35b_a3b::<unnamed>::prepare_down_kernel(ignis_moe::qwen4_35b_a3b::<unnamed>::Params, unsigned int)",
                    // GitHub #959: the integer route's split kernels.
                    "ignis_moe::qwen4_35b_a3b::<unnamed>::prefill_w8a8_split_gate_up_kernel(ignis_moe::qwen4_35b_a3b::<unnamed>::Params)",
                    "ignis_moe::qwen4_35b_a3b::<unnamed>::prefill_w8a8_split_down_kernel(ignis_moe::qwen4_35b_a3b::<unnamed>::Params)",
                    // GitHub #959 round 3: its 128-row tiles.
                    "ignis_moe::qwen4_35b_a3b::<unnamed>::prefill_w8a8_gate_up128_kernel(ignis_moe::qwen4_35b_a3b::<unnamed>::Params)",
                    "ignis_moe::qwen4_35b_a3b::<unnamed>::prefill_w8a8_down128_kernel(ignis_moe::qwen4_35b_a3b::<unnamed>::Params)",
                    // Round 4: its 128-row gate/up with its warps split.
                    "void ignis_moe::qwen4_35b_a3b::<unnamed>::prefill_w8a8_gate_up_split128_kernel<(int)16>(ignis_moe::qwen4_35b_a3b::<unnamed>::Params)",
                    "ignis_moe::qwen4_35b_a3b::<unnamed>::group_scan_kernel(int, unsigned int *, unsigned int *, unsigned int *, int2 *)",
                    "void ignis_moe::<unnamed>::combine_kernel<(int)2048>(long long *, const float *, const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *)",
                ],
            ),
            (
                "hyper-connections",
                &[
                    "void ignis::flash_next::hc_prefill::<unnamed>::up_kernel<ignis::flash_next::hc_prefill::<unnamed>::Tile<(int)128, (int)128, (int)2, (int)4, (int)3, (int)2, (int)32>>(const __nv_bfloat16 *, int, int, int)",
                    "void ignis::flash_next::<unnamed>::hc_overlap_up<ignis::flash_next::<unnamed>::OverlapDims<(int)2048, (int)256, (int)3, (int)4>, (int)1, (bool)0, (bool)1>(const unsigned char *, const __nv_bfloat16 *)",
                    "ignis::flash_next::<unnamed>::hc_norm_inject(__nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *, float *, const __nv_bfloat16 *, const float *, int, int, float)",
                    "void ignis::flash_next::<unnamed>::hc_row_norm<(int)2048, (int)1, (ignis::flash_next::<unnamed>::PendingKind)2, (bool)0>(ignis::flash_next::<unnamed>::RowNormArgs)",
                    // GitHub #960: the 8-bit up product writing x's FP8 activations too.
                    "void ignis::flash_next::hc_prompt8::<unnamed>::hc8_up_kernel<(bool)0, (bool)0, (bool)1>(ignis::flash_next::hc_prompt8::Up, int, int)",
                    // GitHub #958 round 3: the 8-bit down product's wide tile.
                    "void ignis::flash_next::hc_prompt8::<unnamed>::hc8_down_wide_kernel<(bool)0, (int)128>(ignis::flash_next::hc_prompt8::Down)",
                    // GitHub #958 round 4: the 8-bit up product's 128-row tile on the down's codes.
                    "void ignis::flash_next::hc_prompt8::<unnamed>::hc8_up_kernel<(bool)0, (bool)0, (bool)0, (bool)1, (int)128>(ignis::flash_next::hc_prompt8::Up, int, int)",
                ],
            ),
            (
                "KV cache: encoding",
                &[
                    "ignis::flash_next::qsa::<unnamed>::append_hq_kernel(ignis::flash_next::qsa::<unnamed>::AppendArgs)",
                    "ignis::flash_next::indexer::<unnamed>::append_blocks_kernel(ignis::flash_next::indexer::<unnamed>::KeysArgs)",
                ],
            ),
            (
                "n-gram embedding",
                &[
                    "ignis::flash_next::<unnamed>::conv_add(const __nv_bfloat16 *, const float *, const float *, const __nv_bfloat16 *, const __nv_bfloat16 *, const int *, const int *, __nv_bfloat16 *, __nv_bfloat16 *, int)",
                    "ignis::flash_next::<unnamed>::dequant_rows(const unsigned char *, int, int, int, int, int, int, __nv_bfloat16 *)",
                    "ignis::flash_next::<unnamed>::embed_rows(const unsigned char *, bool, long long, const int *, int, int, int, __nv_bfloat16 *)",
                ],
            ),
            (
                DRAFTING,
                &[
                    "ignis::flash_next::mtp::<unnamed>::rms_kernel(const __nv_bfloat16 *, long long, const __nv_bfloat16 *, float, int, int, __nv_bfloat16 *, long long)",
                    "ignis::flash_next::draft_vocab::<unnamed>::chance_kernel(const ignis::flash_next::draft_vocab::<unnamed>::Mass *, int, float *)",
                ],
            ),
            (
                // The spec's GDN prefill, apart from the layers' convolution, gating and norm: the
                // vendored route's chunked kernels, its q/k norms and its tail's recurrence, and ours
                // (#933), in both forms of its prepare, with the slot copies around the vendored one.
                "GDN prefill",
                &[
                    "void ninfer::ops::detail::gated_delta_net::chunked::prepare_wy_wu::prepare_wy_wu_kernel<(int)32, (int)16, (int)4>(const __nv_bfloat16 *, const __nv_bfloat16 *, const float *)",
                    "void ninfer::ops::detail::gated_delta_net::chunked::state_passing::state_passing_kernel<(int)32>(const __nv_bfloat16 *, const __nv_bfloat16 *)",
                    "void ninfer::ops::detail::gated_delta_net::chunked::output::output_kernel<(bool)1>(const __nv_bfloat16 *, const __nv_bfloat16 *)",
                    "void ninfer::ops::l2norm_warp_bf16x2_kernel<(int)512>(const __nv_bfloat162 *, __nv_bfloat162 *, int, long long, float)",
                    "void ninfer::ops::detail::gated_delta_net::recurrent_bf16_direct_kernel<(bool)0>(const __nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bfloat16 *, const float *, const float *)",
                    "void ignis::gdn_prefill::<unnamed>::gdn_prefill_prepare_kernel<(bool)1>(const __nv_bfloat16 *, const __nv_bfloat16 *, const float *, const float *, int, int, int)",
                    "void ignis::gdn_prefill::<unnamed>::gdn_prefill_prepare_kernel<(bool)0>(const __nv_bfloat16 *, const __nv_bfloat16 *, const float *, const float *, int, int, int)",
                    "void ignis::gdn_prefill::<unnamed>::gdn_prefill_recurrence_kernel<(int)4>(const __half *, const __half *, const __half *, const __half *)",
                    "ignis::flash_next::gdn::<unnamed>::slot_copy_kernel(uint4 *, uint4 *, long long, const int *, int, bool)",
                ],
            ),
        ];
        for (group, kernels) in families {
            for kernel in kernels {
                assert_eq!(group_of(kernel), group, "{kernel}");
            }
        }
        // The norms of the hyper-connections are carried by the memory's bandwidth, their products by waves.
        assert_eq!(entry_of("ignis::flash_next::<unnamed>::hc_reduce(const __nv_bfloat16 *, int)").1, Class::Memory);
        assert_eq!(entry_of(families[8].1[0]).1, Class::Compute);
        // GitHub #958: the norm on one CTA a row, the combine folded in, by the memory's bandwidth.
        assert_eq!(entry_of(families[8].1[3]).1, Class::Memory);
        // GitHub #930: the router's tensor-core product is carried by its waves, the FP32 route's by the
        // memory's bandwidth; one "router" in the tables either way.
        assert_eq!(entry_of(families[0].1[3]).1, Class::Compute);
        assert_eq!(entry_of(families[0].1[0]).1, Class::Memory);
        assert_eq!(group_names().iter().filter(|g| **g == "router").count(), 1);
        // GitHub #947: the W8A8 product is carried by its waves, its quantize and the six-bit GEMV by the
        // memory's bandwidth; one "dense matrices in FP8" in the tables either way.
        let dense = families[6].1;
        assert_eq!([3, 4, 5, 6].map(|i| entry_of(dense[i]).1), [Class::Compute, Class::Memory, Class::Memory, Class::Memory]);
        // GitHub #957, round 2: so is its persistent form.
        assert_eq!(entry_of(dense[7]).1, Class::Compute);
        assert_eq!(group_names().iter().filter(|g| **g == "dense matrices in FP8").count(), 1);
        // The GDN prefill's group comes before the layers' own kernels it is apart from.
        let names = group_names();
        let at = |name: &str| names.iter().position(|g| *g == name).unwrap();
        assert_eq!(at("GDN prefill") + 1, at("GDN layers"));
        assert_eq!(group_of("ignis::flash_next::<unnamed>::brand_new_kernel"), OTHER);
    }

    /// A trace row with its launch's shape: grid, block, registers, shared
    /// memory in MB; on `device`.
    fn shaped(start_ms: u64, took_ms: u64, grid: u64, block: u64, registers: u64, shared_mb: f64, device: &str, name: &str) -> String {
        let ns = 1_000_000;
        format!("{},{},9,{grid},1,1,{block},1,1,{registers},{shared_mb:.3},0.000,,,,,{device},1,,7,\"{name}(int)\"\n", start_ms * ns, took_ms * ns)
    }

    fn copied(start_ms: u64, took_ms: u64, kind: &str) -> String {
        let ns = 1_000_000;
        format!("{},{},9,,,,,,,,,,509.056,9163.008,Pinned,Device,NVIDIA GeForce RTX 5090 (0),1,,13,[CUDA memcpy {kind}]\n", start_ms * ns, took_ms * ns)
    }

    fn memset(start_ms: u64, took_ms: u64) -> String {
        let ns = 1_000_000;
        format!("{},{},9,,,,,,,,,,1.048,,,Device,NVIDIA GeForce RTX 5090 (0),1,,13,[CUDA memset]\n", start_ms * ns, took_ms * ns)
    }

    const DENSE: &str = "ignis_moe::<unnamed>::fp8_mma_tiled_kernel";
    const EXPERTS: &str = "ignis_moe::qwen4_35b_a3b::<unnamed>::prepared_gate_up_kernel";
    const ROUTER: &str = "ignis_moe::qwen4_35b_a3b::<unnamed>::router_logits_wide_kernel";
    const COPY: &str = "<unnamed>::copy_jobs";

    /// A load's kernel, then two seconds later a read: a copy first; a dense
    /// matrix product of 1,020 blocks of 256 threads (6 an SM: one wave on
    /// 170 SMs, five on 36) beside a one-block expert kernel for its last
    /// 50 ms; a host copy with nothing else; a copy back to the host, the
    /// card's own (GitHub #951), and a memset, 30 ms together; 20 ms of
    /// nothing; the router; and a copy past its last work.
    fn read_trace(device: &str) -> String {
        let at = |ms: u64, took: u64, grid: u64, name: &str| shaped(ms, took, grid, 256, 32, 0.0, device, name);
        [
            at(0, 1, 1, DENSE),
            at(3000, 10, 1, COPY),
            at(3010, 100, 1020, DENSE),
            at(3060, 100, 1, EXPERTS),
            copied(3160, 40, "Host-to-Device"),
            copied(3200, 20, "Device-to-Host"),
            memset(3220, 10),
            at(3250, 100, 1, ROUTER),
            at(3350, 50, 1, COPY),
        ]
        .concat()
    }

    #[test]
    fn a_read_is_its_burst_each_instant_split_among_its_kernels_the_idle_time_by_what_is_in_flight_and_each_stage_projected_by_its_class() {
        let traced = reads((HEADER.to_string() + &read_trace("NVIDIA GeForce RTX 5090 (0)")).as_bytes()).unwrap();
        assert_eq!(traced.len(), 2, "the load's burst and the read: {traced:?}");
        let read = &traced[1];
        // From the first copy to the router's end; the copy after it is not the read's.
        assert!(close(read.span_ms, 350.0), "{read:?}");
        let stage = |name: &str| read.stages.iter().find(|s| s.name == name).unwrap_or_else(|| panic!("{name}: {read:?}"));
        assert_eq!(read.stages.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(), ["dense matrices in FP8", "router", "experts"]);
        // 50 ms alone and half of 50 shared, each.
        assert!(close(stage("dense matrices in FP8").ms, 75.0) && close(stage("experts").ms, 75.0) && close(stage("router").ms, 100.0), "{read:?}");
        // The first copy and the host copy hold the card idle on the expert copies; the copy back and
        // the memset are the card's own; the 20 ms after them hold nothing.
        assert!(close(read.idle_copies_ms, 50.0) && close(read.copies_ms, 50.0) && read.copies == 2, "{read:?}");
        assert!(close(read.idle_card_copies_ms, 30.0) && close(read.idle_ms, 20.0), "{read:?}");
        // Onto the RTX 5060 Ti: five waves for one at 2,800 MHz for 2,850; one block for one; 448 GB/s for 1,792.
        let clocks = 2850.0 / 2800.0;
        assert!(close(stage("dense matrices in FP8").projected_ms.unwrap(), 75.0 * 5.0 * clocks), "{read:?}");
        assert!(close(stage("experts").projected_ms.unwrap(), 75.0 * clocks) && close(stage("router").projected_ms.unwrap(), 400.0), "{read:?}");
        assert_eq!(stage("router").classes, [Class::Memory]);
        let work = 75.0 * 5.0 * clocks + 75.0 * clocks + 400.0 + 50.0;
        assert!(close(read.projected_work_ms().unwrap(), work), "{read:?}");
        // The copies run beside the work: the larger of the two, at PCIe 4.0 x8.
        let with = |bytes: u64| Read { expert_bytes: Some(bytes), ..read.clone() };
        assert!(close(with(31_500_000_000).projected_ms().unwrap(), 2000.0));
        assert!(close(with(3_150_000_000).projected_ms().unwrap(), work));
        assert_eq!(read.projected_ms(), read.projected_work_ms(), "no bytes read: the work alone");
        // A card the bench has no figures of is not projected.
        let other = reads((HEADER.to_string() + &read_trace("NVIDIA GeForce RTX 4090 (0)")).as_bytes()).unwrap();
        assert!(other[1].onto.is_none() && other[1].stages.iter().all(|s| s.projected_ms.is_none()) && other[1].projected_ms().is_none(), "{other:?}");
    }

    /// GitHub #936: each stage of a read names its kernels as the trace does,
    /// with their launches and their time at work, the longest first, so the
    /// record says which route the read ran.
    #[test]
    fn each_stage_of_a_read_names_its_kernels_with_their_launches_and_time() {
        const MMA: &str = "ignis_moe::qwen4_35b_a3b::<unnamed>::router_logits_mma_kernel<(int)64>";
        let at = |ms: u64, took: u64, name: &str| shaped(ms, took, 1, 256, 32, 0.0, "NVIDIA GeForce RTX 5090 (0)", name);
        let trace = [HEADER, &at(0, 10, MMA), &at(10, 30, ROUTER), &at(40, 10, MMA), &at(50, 5, DENSE)].concat();
        let read = reads(trace.as_bytes()).unwrap().pop().unwrap();
        let kernels = |stage: &str| read.stages.iter().find(|s| s.name == stage).unwrap_or_else(|| panic!("{stage}: {read:?}")).kernels.clone();
        let router = [
            KernelTime { name: format!("{ROUTER}(int)"), launches: 1, ms: 30.0 },
            KernelTime { name: format!("{MMA}(int)"), launches: 2, ms: 20.0 },
        ];
        assert_eq!(kernels("router"), router);
        assert_eq!(kernels("dense matrices in FP8"), [KernelTime { name: format!("{DENSE}(int)"), launches: 1, ms: 5.0 }]);
    }

    /// GitHub #929: the load's own rounds, a gap, the warm-up's round and a
    /// prompt, a gap, then a cold prompt read alone: the shares leave out the
    /// read from its first kernel on, and keep the rest as before.
    #[test]
    fn the_shares_leave_out_the_prompts_read_alone_last() {
        let ns = 1_000_000;
        let round = |at: u64, launch: u64| {
            [row(at, 10, launch, 1, "ignis_moe::<unnamed>::fp8_gemv_kernel<(int)0>"), row(at + 10, 10, launch, 1, "ignis_moe::<unnamed>::combine_kernel<(int)2048>")].concat()
        };
        let rows = [
            row(0, 500, 1, 1, DENSE),
            round(1000, 2),
            round(3000 * ns, 3),
            row(3100 * ns, 100, 4, 1, "ignis::flash_next::sparse::<unnamed>::attend_kernel<(int)8>"),
            row(6100 * ns, 100, 5, 1, DENSE),
        ];
        let trace = HEADER.to_string() + &rows.concat();
        let read = reads(trace.as_bytes()).unwrap().pop().unwrap();
        assert_eq!(read.start_ns, 6100 * ns);
        let before = shares_before(trace.as_bytes(), read.start_ns).unwrap();
        assert_eq!(before.reading, [("attention: QSA sparse attend".to_string(), 1.0)]);
        assert_eq!(before.writing.iter().map(|s| s.0.as_str()).collect::<Vec<_>>(), ["dense matrices in FP8", "experts"]);
        let whole = shares(trace.as_bytes()).unwrap();
        assert!(whole.reading.iter().any(|s| s.0 == "dense matrices in FP8"), "without the cut the read is in: {whole:?}");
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
        let spent = |wall_ms: f64, tokens: f64| Spent { wall_ms, units: tokens, gpu_ms: wall_ms, parts: BTreeMap::new(), graphs: BTreeMap::new() };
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

    /// A mark's line that gives each kind of the rounds' graphs: (kind,
    /// launches, µs to the graphs' first nodes, µs of their pieces' work,
    /// which a line before #867 does not give).
    fn graphed(line: &str, kinds: &[(&str, u64, u64, Option<u64>)]) -> String {
        let mut mark: serde_json::Value = serde_json::from_str(line.split_once("ignis chain timing ").unwrap().1).unwrap();
        for &(kind, n, card_us, worked_us) in kinds {
            let mut launches = serde_json::json!({ "n": n, "card_us": card_us, "staged_us": 0, "copies_us": 0, "call_us": 0, "flush_us": 0 });
            if let Some(worked_us) = worked_us {
                launches["worked_us"] = worked_us.into();
            }
            mark["launch"][kind] = launches;
        }
        format!("ignis chain timing {mark}")
    }

    #[test]
    fn a_requests_graphs_are_counted_by_kind_and_a_build_that_does_not_give_their_work_counted_none() {
        // From its first token to its end, 40 verify rounds: their passes'
        // pieces 200 ms of the GPU's work, 4 of it to the graphs' first nodes;
        // their commits' 30 and 2.
        let log = log();
        let lines = [
            log[1].clone(),
            graphed(&log[2], &[(PASS, 10, 1_000, Some(50_000)), (COMMIT, 10, 500, Some(7_000))]),
            graphed(&log[3], &[(PASS, 50, 5_000, Some(250_000)), (COMMIT, 50, 2_500, Some(37_000))]),
        ];
        let spent = writing(&marks_in(&lines.join("\n")), &TIMED).unwrap();
        assert_eq!(spent.graphs[PASS], Graphs { n: 40, worked_ms: 200.0, card_ms: 4.0 });
        assert_eq!(spent.graphs[COMMIT], Graphs { n: 40, worked_ms: 30.0, card_ms: 2.0 });
        assert!(!spent.graphs.contains_key(ROUND), "no plain round ran: {spent:?}");
        // #836's lines count the launches but give no work by kind: their
        // marks still read, and say nothing of the graphs.
        let older = [log[1].clone(), graphed(&log[2], &[(PASS, 10, 1_000, None)]), graphed(&log[3], &[(PASS, 50, 5_000, None)])];
        let marks = marks_in(&older.join("\n"));
        assert_eq!(marks.len(), 3, "a line without the work is still a mark");
        assert!(writing(&marks, &TIMED).unwrap().graphs.is_empty());
        // A record saved before #867 has none either.
        let saved: Spent = serde_json::from_str(r#"{"wall_ms":5.0,"units":100.0,"gpu_ms":4.0,"parts":{}}"#).unwrap();
        assert!(saved.graphs.is_empty());
    }

    #[test]
    fn a_traces_graphs_are_split_by_kind_a_pass_by_stage_and_a_commit_into_its_drafter_and_its_own() {
        let verify = |name: &str| format!("ignis::flash_next::verify::<unnamed>::{name}");
        let (dense, experts) = ("ignis_moe::<unnamed>::fp8_gemv_kernel<(int)0>", "ignis_moe::qwen4_35b_a3b::<unnamed>::experts_decode_kernel<(bool)0>");
        let rows = [
            // A plain round's graph.
            row(0, 100, 1, 1, dense),
            row(100, 100, 1, 1, experts),
            // A verify round's pass: it saves the state a rejected draft undoes.
            row(300, 10, 2, 1, &verify("save_tails_kernel")),
            row(310, 100, 2, 1, dense),
            row(410, 200, 2, 1, experts),
            // Its commit: the state folded beside the MTP head's next drafts,
            // whose own matrices are FP8 too, then restored.
            row(700, 30, 3, 2, &verify("fold_kernel<(int)32>")),
            row(700, 90, 3, 1, "ignis::flash_next::mtp::<unnamed>::chain_kernel"),
            row(700, 30, 3, 3, dense),
            row(790, 10, 3, 1, &verify("restore_ring_kernel")),
        ];
        let shares = shares((HEADER.to_string() + &rows.concat()).as_bytes()).unwrap();
        assert_eq!(shares.graphs[ROUND], [("dense matrices in FP8".to_string(), 0.5), ("experts".to_string(), 0.5)]);
        let pass = &shares.graphs[PASS];
        assert!((share(pass, "experts") - 200.0 / 310.0).abs() < 1e-9 && (share(pass, "dense matrices in FP8") - 100.0 / 310.0).abs() < 1e-9, "{pass:?}");
        assert!((share(pass, "verification: keeping and undoing a draft's state") - 10.0 / 310.0).abs() < 1e-9, "{pass:?}");
        let commit = &shares.graphs[COMMIT];
        assert_eq!(commit.iter().map(|s| s.0.as_str()).collect::<Vec<_>>(), [DRAFTER, COMMITTED]);
        // Its first 30 ns split three ways, as every graph's instants are.
        assert!((share(commit, DRAFTER) - 0.8).abs() < 1e-9 && (share(commit, COMMITTED) - 0.2).abs() < 1e-9, "{commit:?}");
        // The writing's own shares are as before: the commit's graph is
        // drafting, whole.
        assert!((share(&shares.writing, DRAFTING) - 100.0 / 610.0).abs() < 1e-9, "{:?}", shares.writing);
    }

    /// A request's rounds' graphs as [`writing`] gives them: (kind, launches,
    /// ms of their pieces' work, ms of it to their first nodes).
    fn rounds(graphs: &[(&str, u64, f64, f64)]) -> Spent {
        let graphs = graphs.iter().map(|&(kind, n, worked_ms, card_ms)| (kind.to_string(), Graphs { n, worked_ms, card_ms })).collect();
        Spent { wall_ms: 0.0, units: 0.0, gpu_ms: 0.0, parts: BTreeMap::new(), graphs }
    }

    /// Without drafting, 100 rounds of 3.3 ms, 0.1 of it to the graph's first
    /// node, the graph half experts and half hyper-connections. Drafting, 50
    /// verify rounds: a pass of 4.6 ms and a commit of 0.7, 0.1 of each to its
    /// first node, the pass 60% experts, a quarter of the commit's graph its
    /// own.
    fn worked_example() -> Option<RoundExtra> {
        let plain = [&rounds(&[(ROUND, 60, 198.0, 6.0)]), &rounds(&[(ROUND, 40, 132.0, 4.0)])];
        let plain_shares = BTreeMap::from([(ROUND.to_string(), vec![("experts".to_string(), 0.5), ("hyper-connections".to_string(), 0.5)])]);
        let drafted = [&rounds(&[(PASS, 50, 230.0, 5.0), (COMMIT, 50, 35.0, 5.0)])];
        let drafted_shares = BTreeMap::from([
            (PASS.to_string(), vec![("experts".to_string(), 0.6), ("hyper-connections".to_string(), 0.4)]),
            (COMMIT.to_string(), vec![(DRAFTER.to_string(), 0.75), (COMMITTED.to_string(), 0.25)]),
        ]);
        round_extra(&plain, &plain_shares, &drafted, &drafted_shares)
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn a_drafted_rounds_extra_cost_is_its_verify_columns_by_stage_its_drafter_its_commit_and_its_launches() {
        let extra = worked_example().unwrap();
        assert!(close(extra.round_ms, 5.3) && close(extra.plain_ms, 3.3) && close(extra.extra_ms(), 2.0) && extra.rounds == 50, "{extra:?}");
        // A plain graph of 3.2 ms against a pass of 4.5: experts 2.7 against
        // 1.6, hyper-connections 1.8 against 1.6.
        let names: Vec<&str> = extra.verify.iter().map(|v| v.0.as_str()).collect();
        assert_eq!(names, ["verify columns: experts", "verify columns: hyper-connections"]);
        assert!(close(extra.verify[0].1, 1.1) && close(extra.verify[1].1, 0.2), "{extra:?}");
        // The commit's graph, 0.6 ms.
        assert_eq!(extra.commit.iter().map(|c| c.0.as_str()).collect::<Vec<_>>(), [DRAFTER, COMMITTED]);
        assert!(close(extra.commit[0].1, 0.45) && close(extra.commit[1].1, 0.15), "{extra:?}");
        assert!(close(extra.launches_ms, 0.1), "two graphs' first nodes against one: {extra:?}");
        let parts: f64 = extra.verify.iter().chain(&extra.commit).map(|i| i.1).sum::<f64>() + extra.launches_ms;
        assert!(close(parts, extra.extra_ms()), "the parts add up to the extra cost: {extra:?}");
    }

    #[test]
    fn without_a_trace_the_extra_cost_is_still_its_verify_columns_and_its_commit_graph() {
        let plain = [&rounds(&[(ROUND, 100, 330.0, 10.0)])];
        let drafted = [&rounds(&[(PASS, 50, 230.0, 5.0), (COMMIT, 50, 35.0, 5.0)])];
        let none = BTreeMap::new();
        let extra = round_extra(&plain, &none, &drafted, &none).unwrap();
        assert_eq!(extra.verify.len(), 1, "{extra:?}");
        assert!(extra.verify[0].0 == "verify columns, not split by kernels" && close(extra.verify[0].1, 1.3), "{extra:?}");
        assert_eq!(extra.commit.len(), 1, "{extra:?}");
        assert!(extra.commit[0].0 == "the drafter and the commit, not split by kernels" && close(extra.commit[0].1, 0.6), "{extra:?}");
        // No plain round, or no verify round: nothing to set it against.
        assert_eq!(round_extra(&[], &none, &drafted, &none), None);
        assert_eq!(round_extra(&plain, &none, &plain, &none), None);
    }

    #[test]
    fn the_drafted_rounds_table_ranks_its_verify_columns_and_closes_on_the_extra_cost() {
        let table = extra_table(&[("A".to_string(), worked_example()), ("B".to_string(), None)]);
        let rows: Vec<&str> = table.lines().collect();
        assert_eq!(rows[0], "| a drafted round over a plain one | A, ms a round | B, ms a round |");
        assert_eq!(
            rows[2..],
            [
                "| verify columns: experts | +1.100 | - |",
                "| verify columns: hyper-connections | +0.200 | - |",
                "| verify columns, all | +1.300 | - |",
                "| the drafter | +0.450 | - |",
                "| the commit | +0.150 | - |",
                "| from the first input copies to the graphs' first nodes | +0.100 | - |",
                "| extra over a plain round | +2.000 | - |",
                "| a drafted round, its pass and its commit | 5.300 | - |",
                "| a plain round, with no drafting | 3.300 | - |",
                "| verify rounds | 50 | - |",
            ],
            "{table}"
        );
    }
}
