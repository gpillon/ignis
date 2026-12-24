//! The load's device-memory plan within a **VRAM budget** (GitHub #210,
//! ADR 0030, `GLOSSARY.md`).
//!
//! Pure arithmetic over numbers the loader has already measured or asked the
//! leaf for: what was free at start, what each fixed reservation costs, and
//! what one KV pool of `n` pages occupies. It decides the budget, sizes the
//! KV pool by the **KV pool policy** (ADR 0045: the rest of the budget when
//! every weight is on the device, a default reserved first when experts
//! stream), and refuses a start that cannot hold one sequence at the maximum
//! context beside every retained slot's tail page — before a byte of the plan
//! is allocated. Nothing here touches a device, so every branch, refusal and
//! warning is pinned on the CPU.

use crate::kv_format::{KV_PAGE_TOKENS, KvFormat, KvGeometry};

/// The offloaded KV pool's default (ADR 0045, owner): the tokens a load whose
/// experts stream reserves before its expert cache takes the rest.
pub const OFFLOADED_KV_POOL_TOKENS: u32 = 524_288;

/// How a load's KV pool is sized (ADR 0045): by whether every weight is on
/// the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvPoolPolicy {
    /// Every weight is on the device (the 27B; Flash-Next on a card that
    /// holds every expert): the KV pool takes the rest of the budget.
    Resident,
    /// Experts stream over PCIe (Flash-Next on the 5090): the KV pool is
    /// reserved first, [`OFFLOADED_KV_POOL_TOKENS`] by default, and the
    /// expert cache takes the rest.
    Offloaded,
}

impl KvPoolPolicy {
    /// The `kv_pool_policy` field of the plan events.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Resident => "resident",
            Self::Offloaded => "offloaded",
        }
    }
}

/// A KV pool the operator named (`--vram-kv-pool-bytes`, ADR 0045): a byte count,
/// or a token count. The plan turns either into pages, since only it knows
/// what a page costs on the model it loads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvPoolSize {
    Bytes(u64),
    Tokens(u64),
}

impl KvPoolSize {
    /// The pages this size names on a load whose page costs `page_bytes`:
    /// the whole pages a byte count buys, as the leaf's pool cuts them
    /// ([`crate::plan_kv_pool`]), or enough pages to hold a token count.
    pub fn pages(&self, page_bytes: u64) -> u32 {
        let pages = match *self {
            Self::Bytes(bytes) => bytes.checked_div(page_bytes).unwrap_or(0),
            Self::Tokens(tokens) => tokens.div_ceil(u64::from(KV_PAGE_TOKENS)),
        };
        pages.min(u64::from(u32::MAX)) as u32
    }
}

impl std::fmt::Display for KvPoolSize {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Bytes(bytes) => write!(f, "{bytes} bytes"),
            Self::Tokens(tokens) => write!(f, "{tokens} tokens"),
        }
    }
}

/// Where a load's weights live, which decides its [`KvPoolPolicy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Residency {
    /// Every weight is a line of the plan (the 27B): **Resident** by
    /// construction.
    Resident,
    /// A model whose experts the device may or may not hold (Flash-Next).
    Experts(ExpertResidency),
}

/// What decides whether a load with experts is resident, and what its
/// offloaded pool is capped at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertResidency {
    /// Every expert projection, as the expert cache's class pools hold them
    /// all ([`crate::residency::ExpertCatalog::total_bytes`]).
    pub expert_pool_bytes: u64,
    /// Residency's own VRAM lines: the prefill staging ring
    /// ([`crate::residency::prefill_staging_ring_bytes`], two whole layers,
    /// the most it is: the load then settles it on its fixed part,
    /// [`crate::residency::settle_staging_ring`], GitHub #858), placed on the
    /// offloaded branch only -- a resident load's residency is device-only
    /// and never stages (ADR 0054, GitHub #329) -- and the tables
    /// ([`crate::residency::residency_table_bytes`]), placed on either.
    pub staging_ring_bytes: u64,
    pub table_bytes: u64,
    /// The decode lanes: the offloaded default never exceeds their whole
    /// contexts, since a larger pool could only hold retained pages.
    pub decode_lanes: u32,
}

/// How the budget is chosen: `--vram-headroom-bytes` (derived, the default)
/// or `--vram-budget-bytes` (explicit), never both.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VramMode {
    /// Free memory at start minus the **VRAM headroom**.
    Derived { headroom_bytes: u64 },
    /// The operator's figure, the whole process included. More than is free
    /// refuses the start unless `allow_oversubscription`
    /// (`--vram-allow-oversubscription`) turns that into a warning.
    Explicit {
        budget_bytes: u64,
        allow_oversubscription: bool,
    },
}

impl VramMode {
    /// The `mode` field of `ignis.runtime.vram_plan`.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Derived { .. } => "derived",
            Self::Explicit { .. } => "explicit",
        }
    }

    fn allows_oversubscription(&self) -> bool {
        matches!(
            self,
            Self::Explicit {
                allow_oversubscription: true,
                ..
            }
        )
    }
}

/// GitHub #878: the most shapes of a prompt chunk a Flash-Next program's
/// load keeps an exec of its graph for (`kSlots`,
/// `kernel/src/flash_next/prefill_graph.h`): GitHub #951, the running one,
/// which the next chunk of its shape finds updated for it while it runs, and
/// another (a prompt's first chunk's, or the next chunk's of a new shape).
/// `vram.prefill_graph_slots`' default and its most.
pub const PREFILL_GRAPH_SLOTS_MAX: u32 = 2;
/// `vram.prefill_graph_exec_bytes`' default, the device memory one exec of a
/// chunk's graph is planned to take on the plan's line: on the RTX 5090
/// Qwen4-35B-A3B's took 4 to 12 MiB each at chunks of 2,048 to 12,288 tokens
/// and 12 to 16 at 16,384 (GitHub #1024, by the process's own usage). Which
/// two the line holds at once goes by their nodes
/// ([`DEFAULT_PREFILL_GRAPH_NODE_BYTES`]).
pub const DEFAULT_PREFILL_GRAPH_EXEC_BYTES: u64 = 12 << 20;
/// `vram.prefill_graph_node_bytes`' default, what one node of such an exec is
/// planned to take of the line (GitHub #1024), the execs kept at once all
/// their nodes times it and [`DEFAULT_PREFILL_GRAPH_MARGIN_BYTES`], in whole
/// pages: every reading of the RTX 5090, one exec of 1,217 to 5,367 nodes or
/// two of 2,464 to 10,520 in all, is planned at no less than the process took
/// for it. With the margin the line of two holds 6,553 nodes.
pub const DEFAULT_PREFILL_GRAPH_NODE_BYTES: u64 = 2_400;
/// `vram.prefill_graph_margin_bytes`' default, what the execs kept at once
/// are planned to take past their nodes, together (GitHub #1024): two of
/// 1,217 and 1,247 nodes took 16 MiB, which asks for 8.4 MiB at least at the
/// rate above, and the two of a 65,536-token prompt at 8,192-token chunks fit the line up
/// to 9.2.
pub const DEFAULT_PREFILL_GRAPH_MARGIN_BYTES: u64 = 9 << 20;
/// The driver's pages the line is counted in, and the leaf counts an exec in
/// (`kGraphPageBytes`, `kernel/src/flash_next/graph_budget.h`).
pub const PREFILL_GRAPHS_PAGE_BYTES: u64 = 2 << 20;

/// What a Flash-Next program's load whose chunks run as graphs plans for
/// them (GitHub #951, the review of spec #954: config fields, since the leaf
/// holds its execs to the line): the shapes it keeps an exec of
/// (`vram.prefill_graph_slots`, at most [`PREFILL_GRAPH_SLOTS_MAX`]) at an
/// exec's planned bytes (`vram.prefill_graph_exec_bytes`), and what the execs
/// take of that line, a node of them (`vram.prefill_graph_node_bytes`, GitHub
/// #1024) and past their nodes (`vram.prefill_graph_margin_bytes`), by which
/// the leaf chooses the execs that fit it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillGraphBudget {
    pub slots: u32,
    pub exec_bytes: u64,
    pub node_bytes: u64,
    pub margin_bytes: u64,
}

impl Default for PrefillGraphBudget {
    fn default() -> Self {
        Self {
            slots: PREFILL_GRAPH_SLOTS_MAX,
            exec_bytes: DEFAULT_PREFILL_GRAPH_EXEC_BYTES,
            node_bytes: DEFAULT_PREFILL_GRAPH_NODE_BYTES,
            margin_bytes: DEFAULT_PREFILL_GRAPH_MARGIN_BYTES,
        }
    }
}

impl PrefillGraphBudget {
    /// The plan's `prefill_graphs` line on a Flash-Next program's load, with
    /// either drafter or none: every shape's exec, in whole pages. GitHub
    /// #951: the leaf holds the execs it keeps and readies within it at once
    /// (`ignis_model_load_options::prefill_graph_bytes`,
    /// `kernel/src/flash_next/prefill_graph.h`): the driver gives back
    /// nothing an exec took, so the line is what the execs ever need at once.
    /// GitHub #974: a DFlash2 load's too, whose chunks below the drafter
    /// floor run as graphs.
    pub fn bytes(&self) -> u64 {
        (u64::from(self.slots.min(PREFILL_GRAPH_SLOTS_MAX)) * self.exec_bytes).div_ceil(PREFILL_GRAPHS_PAGE_BYTES)
            * PREFILL_GRAPHS_PAGE_BYTES
    }
}

/// The line at the fields' defaults, [`PrefillGraphBudget::default`]'s
/// bytes: what a load that names neither field plans.
pub fn prefill_graph_bytes() -> u64 {
    PrefillGraphBudget::default().bytes()
}

/// Every reservation the plan places before the KV pool, in bytes, in plan
/// order (weights, workspaces, lanes, retained state). The KV pool takes
/// what they leave.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VramLines {
    /// The artifact's device arena.
    pub weights: u64,
    /// The CUDA context: the budget, like Task Manager, counts it.
    pub cuda_context: u64,
    /// The one scratch arena prefill chunks and media encode share (GitHub
    /// #212): one `--model-prefill-chunk` span's scratch, or with `--vision-enabled` the
    /// encoder's workspace when that is larger. The two are never live at
    /// once.
    pub workspace: u64,
    /// The trellis body's workspace (GitHub #339, spec 27b-16gb/05a): the
    /// widest of the dense trellis linears' calls, decode and prefill, on
    /// the load's one stream. 0 on the NVFP4 body and on Flash-Next.
    pub trellis_workspace: u64,
    /// The dense prefill's one buffer (GitHub #509, `--model-prefill-linear
    /// int8`): the INT8 copy of the body's largest trellis matrix, which every
    /// matrix of a prefill chunk is decoded into in turn. 0 on a load that
    /// runs the fused prefill. GitHub #943: on Qwen4-35B-A3B, whose
    /// hyper-connection mixes read the prompt INT8 by INT8, the INT8 copies
    /// of the mixes, converted once at load; 0 on its other loads. GitHub
    /// #971: the dense prompt matrices' and shared experts' INT8 copies,
    /// here from #942, are their calls' own, in the workspace.
    pub trellis_dense: u64,
    /// The NVFP4 body's W4A4 TMA descriptor slots (GitHub #650): on Windows,
    /// 512 bytes for each W4A4 product of a prefill traversal at every width
    /// the route takes up to the wider of `--model-prefill-chunk` and the solo
    /// width (a multiple of 256 from 1,024 tokens), which keep the products'
    /// tensor maps on the device. 0 on Linux, the trellis body, Flash-Next, an
    /// RTX 30 or RTX 40 card and a chunk below 1,024 tokens.
    pub tma_descriptors: u64,
    /// The media embedding pool, in whole pages (0 without `--vision-enabled`
    /// and under `--vision-residency host`, whose pool is host-mapped).
    pub media_embedding: u64,
    /// Device sampling's staging buffers and workspace.
    pub sampling: u64,
    /// The decode round's scratch and staging.
    pub decode_graph: u64,
    /// The verify round (0 without `--spec-backend`).
    pub verify_round: u64,
    /// The drafter's round buffers (0 without the DFlash2 drafter).
    pub drafter_round: u64,
    /// The mixed rounds' graphs (GitHub #714, spec #711): a verify graph and
    /// a drafter append graph for each mix of extended and base lanes the
    /// load captures when mixed rounds are asked, at one mix's measured
    /// bytes. 0 but on a DFlash2 load of the 27B at 15 drafts, of either
    /// body, with mixed rounds asked.
    pub mixed_graphs: u64,
    /// The draft length's graphs (the review of #810): the verify graph
    /// pairs a Flash-Next program's load captures at each width's narrower
    /// windows, at the bytes measured a window and a verified row (#871)
    /// ([`crate::speculation::FlashNextSpeculation::draft_length_graph_bytes`]).
    /// 0 but on a load whose drafter states its drafts' chances: DFlash2,
    /// or the MTP head on a draft vocabulary.
    pub draft_length_graphs: u64,
    /// The prompt chunk graphs (GitHub #878): the execs a Flash-Next
    /// program's load keeps of a chunk's forward, one a shape
    /// ([`prefill_graph_bytes`]). 0 on the 27B, whose chunks run eagerly.
    pub prefill_graphs: u64,
    /// Every lane's mutable state in the sequence pool: GDN recurrent and
    /// conv state, penalty counts, the drafter's window.
    pub lane_state: u64,
    /// The sequence pool's device retained slots (GitHub #211, #215,
    /// `--reuse-retained-device`): a lane's state each, reserved at load beside the
    /// lanes, holding retained prompt checkpoints' and shared prefixes'
    /// images. The host slots (`--reuse-retained-host`, GitHub #281) live in
    /// pinned host memory and are no line of this plan.
    pub retained_slots: u64,
    /// The hq-e8-2b residual window (GitHub #257, spec runtime/06): every
    /// slot's exact sink and recent-ring K/V rows and its ring validity
    /// words, lanes and retained slots alike -- about 34 MiB per slot. 0 on a
    /// BF16 load, which keeps no window.
    pub hq_residual_window: u64,
    /// What a load holds beyond every line above: allocator rounding, the
    /// decode graph captures, the kernel's lazily created handles. Measured,
    /// not derived.
    pub residual: u64,
}

impl VramLines {
    /// How many lines a plan has. The arity of [`VramLines::entries`], named
    /// so a reader of the plan does not have to write the number out again.
    pub const LINES: usize = 18;

    /// `(name, bytes)` in plan order; the names are the `*_bytes` fields of
    /// `ignis.runtime.vram_plan` without the suffix.
    pub fn entries(&self) -> [(&'static str, u64); Self::LINES] {
        [
            ("weights", self.weights),
            ("cuda_context", self.cuda_context),
            ("workspace", self.workspace),
            ("trellis_workspace", self.trellis_workspace),
            ("trellis_dense", self.trellis_dense),
            ("tma_descriptors", self.tma_descriptors),
            ("media_embedding", self.media_embedding),
            ("sampling", self.sampling),
            ("decode_graph", self.decode_graph),
            ("verify_round", self.verify_round),
            ("drafter_round", self.drafter_round),
            ("mixed_graphs", self.mixed_graphs),
            ("draft_length_graphs", self.draft_length_graphs),
            ("prefill_graphs", self.prefill_graphs),
            ("lane_state", self.lane_state),
            ("retained_slots", self.retained_slots),
            ("hq_residual_window", self.hq_residual_window),
            ("residual", self.residual),
        ]
    }

    /// Every line added up.
    pub fn total(&self) -> u64 {
        self.entries()
            .iter()
            .fold(0u64, |sum, (_, bytes)| sum.saturating_add(*bytes))
    }
}

/// What the loader knows before it allocates anything.
pub struct VramRequest<'a> {
    pub mode: VramMode,
    /// Device memory free before the first reservation.
    pub free_at_start_bytes: u64,
    pub lines: VramLines,
    /// One KV page's payload bytes on this load: what a named byte count is
    /// divided by and what the rest is cut into (the format's page on the
    /// 27B, every paged section's -- KV and indexer keys -- on Flash-Next).
    pub kv_page_bytes: u64,
    /// `--model-max-context`: the plan must hold one sequence this long.
    pub max_context_tokens: u32,
    /// Every retained slot, `--reuse-retained-device` and `--reuse-retained-host`
    /// together (GitHub #215, #281). The KV pool must also hold one page per
    /// slot, whichever kind: a prompt checkpoint keeps the page its opener
    /// ends inside, and a request claiming it cannot take that page back
    /// while it stands on the checkpoint — so a lone `--model-max-context` sequence
    /// has to fit beside every one.
    pub retained_slots: u32,
    /// The pages the scheduler's admission keeps back beside its ledger
    /// (GitHub #622, #623): on the 27B's MTP pool every holder of a frontier
    /// keeps its own copy of the page holding the frontier's last position,
    /// at most one a lane and one a retained slot
    /// ([`crate::seq::holder_page_reserve`]); 0 on every other pool. The pool
    /// holds them too, beside one `--model-max-context` sequence and the
    /// retained slots' pages, so that admission still holds that sequence.
    pub holder_pages: u32,
    /// `--vram-kv-pool-bytes`, when the operator named it, in bytes or tokens: it
    /// replaces the policy's size (ADR 0045). `None` takes the policy's.
    pub kv_pool: Option<KvPoolSize>,
    /// Whether every weight is a line ([`Residency::Resident`]) or the load has
    /// experts the budget may not hold.
    pub residency: Residency,
    /// Whether the operator named `--vision-embedding-pool-mib` (GitHub
    /// #243). Only so a refusal can name the knob they just set: telling
    /// someone who asked for a large embedding pool to run "without
    /// --vision-enabled" is the one remedy they did not mean.
    pub embedding_pool_named: bool,
    /// The device bytes a KV pool of this many pages occupies: its planes
    /// and its block tables, as the leaf lays them out.
    pub kv_arena_bytes: &'a dyn Fn(u32) -> u64,
    /// Whether an oversubscribed allocation pages (Windows WDDM) or fails.
    pub can_page: bool,
}

/// The plan the load carries out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VramPlan {
    pub mode: VramMode,
    pub free_at_start_bytes: u64,
    pub budget_bytes: u64,
    pub lines: VramLines,
    /// The branch the pool was sized by (ADR 0045).
    pub kv_pool_policy: KvPoolPolicy,
    /// Pages the KV pool holds.
    pub kv_page_count: u32,
    /// Of those, the pages the scheduler's admission keeps back for the MTP
    /// head's holders ([`VramRequest::holder_pages`], GitHub #623): what the
    /// ledger may charge is the pool less these.
    pub holder_pages: u32,
    /// The KV pool's device bytes (planes and block tables).
    pub kv_pool_bytes: u64,
    /// Residency's fixed lines: its tables, and its staging ring when the
    /// branch places one ([`VramPlan::staging_ring_bytes`]); 0 on a
    /// [`Residency::Resident`] load.
    pub residency_bytes: u64,
    /// Of those, the prefill staging ring: [`ExpertResidency::staging_ring_bytes`]
    /// on the offloaded branch, 0 on the resident one, where no step stages.
    pub staging_ring_bytes: u64,
    /// The VRAM expert cache: every expert projection on the resident
    /// branch, the rest of the budget on the offloaded one; 0 on a
    /// [`Residency::Resident`] load.
    pub expert_cache_bytes: u64,
    /// Every line, the KV pool, and residency's lines with the expert cache:
    /// what the process holds after load.
    pub total_bytes: u64,
    /// The plan holds more than was free at start.
    pub oversubscribed: bool,
    /// Why the start proceeds anyway, one message per reason.
    pub warnings: Vec<String>,
}

impl VramPlan {
    /// The payload budget that buys exactly [`VramPlan::kv_page_count`]
    /// pages under `format` — what the leaf's pool is built from.
    pub fn kv_budget_bytes(&self, format: KvFormat, geometry: KvGeometry) -> u64 {
        u64::from(self.kv_page_count) * format.page_bytes(geometry)
    }

    /// Tokens the KV pool holds.
    pub fn kv_token_capacity(&self) -> u64 {
        u64::from(self.kv_page_count) * u64::from(KV_PAGE_TOKENS)
    }
}

/// A start the plan refuses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VramPlanError {
    /// An explicit budget above the memory free at start, without
    /// `--vram-allow-oversubscription`.
    BudgetAboveFree { budget_bytes: u64, free_bytes: u64 },
    /// The budget cannot hold every reservation and one sequence at
    /// `--model-max-context` (resident), or every reservation and the KV pool
    /// before the expert cache (offloaded).
    BelowMinimum {
        mode: VramMode,
        policy: KvPoolPolicy,
        budget_bytes: u64,
        needed_bytes: u64,
        max_context_tokens: u32,
        kv_pool_named: bool,
        embedding_pool_named: bool,
    },
    /// A named KV pool smaller than one `--model-max-context` sequence plus a page
    /// per retained slot (ADR 0045's invariant), whatever the budget.
    PoolBelowFloor {
        pool: KvPoolSize,
        pool_pages: u32,
        floor_pages: u32,
        max_context_tokens: u32,
        retained_slots: u32,
        /// [`VramRequest::holder_pages`].
        holder_pages: u32,
        /// The model's own bytes per token, so a byte count can be redone.
        bytes_per_token: u64,
    },
}

impl std::fmt::Display for VramPlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::BudgetAboveFree {
                budget_bytes,
                free_bytes,
            } => write!(
                f,
                "the VRAM budget of {budget_bytes} bytes (--vram-budget-bytes) is more than the \
                 {free_bytes} bytes free at start; lower it, or pass \
                 --vram-allow-oversubscription to start anyway"
            ),
            Self::PoolBelowFloor {
                pool,
                pool_pages,
                floor_pages,
                max_context_tokens,
                retained_slots,
                holder_pages,
                bytes_per_token,
            } => {
                write!(
                    f,
                    "the KV pool of {pool} (--vram-kv-pool-bytes) holds {pool_pages} pages of {KV_PAGE_TOKENS} tokens \
                     ({bytes_per_token} bytes per token on this model), fewer than the {floor_pages} it must hold: \
                     one --model-max-context sequence ({max_context_tokens} tokens) and a page per retained slot \
                     ({retained_slots})"
                )?;
                if holder_pages > 0 {
                    write!(f, " and the {holder_pages} pages the MTP head's holders copy, one a lane and one a retained slot")?;
                }
                f.write_str(
                    "; name a larger --vram-kv-pool-bytes, or a smaller --model-max-context, \
                     --reuse-retained-device or --reuse-retained-host",
                )
            }
            Self::BelowMinimum {
                mode,
                policy: KvPoolPolicy::Offloaded,
                budget_bytes,
                needed_bytes,
                max_context_tokens,
                ..
            } => {
                write!(
                    f,
                    "the VRAM plan needs {needed_bytes} bytes for the weights, workspaces, lanes, residency's \
                     staging ring and tables and the KV pool, {} bytes more than the {budget_bytes}-byte VRAM \
                     budget before any of it goes to the expert cache; shrink it with a smaller --vram-kv-pool-bytes, \
                     a smaller --model-max-context (now {max_context_tokens}) or --model-prefill-chunk, or with ",
                    needed_bytes.saturating_sub(budget_bytes),
                )?;
                match mode {
                    VramMode::Derived { .. } => f.write_str("a smaller --vram-headroom-bytes"),
                    VramMode::Explicit { .. } => {
                        f.write_str("a larger --vram-budget-bytes (or --vram-allow-oversubscription)")
                    }
                }
            }
            Self::BelowMinimum {
                mode,
                policy: KvPoolPolicy::Resident,
                budget_bytes,
                needed_bytes,
                max_context_tokens,
                kv_pool_named,
                embedding_pool_named,
            } => {
                write!(
                    f,
                    "the VRAM plan needs {needed_bytes} bytes for the weights, workspaces, lanes, \
                     retained state and {} KV, {} bytes more than the {budget_bytes}-byte VRAM \
                     budget; shrink it with a smaller --model-max-context (now {max_context_tokens}), \
                     without --vision-enabled, with fewer --reuse-retained-device, or with ",
                    if kv_pool_named {
                        "the --vram-kv-pool-bytes"
                    } else {
                        "one --model-max-context sequence of"
                    },
                    needed_bytes.saturating_sub(budget_bytes),
                )?;
                match mode {
                    VramMode::Derived { .. } => {
                        f.write_str("a smaller --vram-headroom-bytes")?
                    }
                    VramMode::Explicit { .. } => f.write_str(
                        "a larger --vram-budget-bytes (or --vram-allow-oversubscription)",
                    )?,
                }
                if kv_pool_named {
                    f.write_str(", or name a smaller --vram-kv-pool-bytes")?;
                }
                if embedding_pool_named {
                    f.write_str(", or name a smaller --vision-embedding-pool-mib")?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for VramPlanError {}

/// The budget a plan lays out in: the free memory less the headroom, or the
/// budget named.
fn budget_of(request: &VramRequest<'_>) -> u64 {
    match request.mode {
        VramMode::Derived { headroom_bytes } => request.free_at_start_bytes.saturating_sub(headroom_bytes),
        VramMode::Explicit { budget_bytes, .. } => budget_bytes,
    }
}

/// ADR 0030's floor, on both models since ADR 0045: one `--model-max-context`
/// sequence and a page per retained slot -- and, on the 27B's MTP pool, the
/// pages admission keeps back for the holders' copies (GitHub #623), so the
/// ledger still holds that sequence beside the retained slots.
fn floor_pages(request: &VramRequest<'_>) -> u32 {
    request
        .max_context_tokens
        .div_ceil(KV_PAGE_TOKENS)
        .saturating_add(request.retained_slots)
        .saturating_add(request.holder_pages)
}

/// What the resident branch (ADR 0045) of a load with `experts` places:
/// every line, residency's tables, every expert projection and a KV pool of
/// `pool_pages`.
fn every_expert_bytes(request: &VramRequest<'_>, experts: &ExpertResidency, pool_pages: u32) -> u64 {
    request
        .lines
        .total()
        .saturating_add(experts.table_bytes)
        .saturating_add(experts.expert_pool_bytes)
        .saturating_add((request.kv_arena_bytes)(pool_pages))
}

/// Lay the plan out, or refuse the start.
pub fn plan_vram(request: &VramRequest<'_>) -> Result<VramPlan, VramPlanError> {
    let free = request.free_at_start_bytes;
    let mut warnings = Vec::new();
    let budget = budget_of(request);
    if let VramMode::Explicit { budget_bytes, allow_oversubscription } = request.mode {
        if budget_bytes > free {
            if !allow_oversubscription {
                return Err(VramPlanError::BudgetAboveFree {
                    budget_bytes,
                    free_bytes: free,
                });
            }
            warnings.push(format!(
                "the VRAM budget of {budget_bytes} bytes is more than the {free} bytes free at \
                 start (--vram-allow-oversubscription): {}",
                oversubscription_consequence(request.can_page)
            ));
        }
    }

    let page_bytes = request.kv_page_bytes;
    let min_pages = floor_pages(request);
    let fixed = request.lines.total();
    let arena = request.kv_arena_bytes;

    let named_pages = request.kv_pool.map(|pool| pool.pages(page_bytes));
    if let (Some(pool), Some(pool_pages)) = (request.kv_pool, named_pages) {
        if pool_pages < min_pages {
            return Err(VramPlanError::PoolBelowFloor {
                pool,
                pool_pages,
                floor_pages: min_pages,
                max_context_tokens: request.max_context_tokens,
                retained_slots: request.retained_slots,
                holder_pages: request.holder_pages,
                bytes_per_token: page_bytes / u64::from(KV_PAGE_TOKENS),
            });
        }
    }

    // The policy (ADR 0045): resident when the budget holds every line,
    // residency's tables, every expert projection and the pool a named size
    // or the floor asks for -- the 27B by construction -- else offloaded.
    // Offloaded, the pool's default comes with the branch, and so does the
    // staging ring: a resident load's experts all have their slots, so no
    // step misses and nothing stages (ADR 0054).
    let (policy, staging_ring_bytes, table_bytes, experts_bytes, offloaded_pages) = match request.residency {
        Residency::Resident => (KvPoolPolicy::Resident, 0, 0, 0, None),
        Residency::Experts(experts) => {
            let resident = every_expert_bytes(request, &experts, named_pages.unwrap_or(min_pages)) <= budget;
            if resident {
                (KvPoolPolicy::Resident, 0, experts.table_bytes, experts.expert_pool_bytes, None)
            } else {
                let pages = offloaded_default_pages(request.max_context_tokens, experts.decode_lanes, min_pages);
                (KvPoolPolicy::Offloaded, experts.staging_ring_bytes, experts.table_bytes, 0, Some(pages))
            }
        }
    };
    let residency_bytes = staging_ring_bytes.saturating_add(table_bytes);
    // Everything placed beside the pool before it: on a whole load, the lines.
    let held = fixed.saturating_add(residency_bytes).saturating_add(experts_bytes);

    // A named size, else the offloaded default, else the rest.
    let wanted_pages = named_pages
        .or(offloaded_pages)
        .unwrap_or_else(|| pages_fitting(budget.saturating_sub(held), arena, page_bytes));
    let fits = wanted_pages >= min_pages
        && held.saturating_add(arena(wanted_pages)) <= budget;
    let kv_page_count = if fits {
        wanted_pages
    } else {
        let pages = wanted_pages.max(min_pages);
        let needed_bytes = held.saturating_add(arena(pages));
        let refusal = VramPlanError::BelowMinimum {
            mode: request.mode,
            policy,
            budget_bytes: budget,
            needed_bytes,
            max_context_tokens: request.max_context_tokens,
            kv_pool_named: request.kv_pool.is_some(),
            embedding_pool_named: request.embedding_pool_named,
        };
        if !request.mode.allows_oversubscription() {
            return Err(refusal);
        }
        warnings.push(format!(
            "{refusal}; starting anyway (--vram-allow-oversubscription): {}",
            oversubscription_consequence(request.can_page)
        ));
        pages
    };

    let kv_pool_bytes = arena(kv_page_count);
    // Resident, the cache holds every projection (a named pool leaves the
    // rest of the budget unused, as on the 27B); offloaded, it takes the rest.
    let expert_cache_bytes = match (request.residency, policy) {
        (Residency::Resident, _) => 0,
        (Residency::Experts(_), KvPoolPolicy::Resident) => experts_bytes,
        (Residency::Experts(_), KvPoolPolicy::Offloaded) => {
            budget.saturating_sub(held.saturating_add(kv_pool_bytes))
        }
    };
    let total_bytes = fixed
        .saturating_add(kv_pool_bytes)
        .saturating_add(residency_bytes)
        .saturating_add(expert_cache_bytes);
    Ok(VramPlan {
        mode: request.mode,
        free_at_start_bytes: free,
        budget_bytes: budget,
        lines: request.lines,
        kv_pool_policy: policy,
        kv_page_count,
        holder_pages: request.holder_pages,
        kv_pool_bytes,
        residency_bytes,
        staging_ring_bytes,
        expert_cache_bytes,
        total_bytes,
        oversubscribed: total_bytes > free,
        warnings,
    })
}

/// The **shortfall** (#861, ADR 0063): the bytes by which every expert and
/// one full sequence -- the resident branch's bytes, beside the KV pool a
/// named size or the floor asks for -- pass the budget, which
/// `vram.context_priority` splits between the context and the experts. 0
/// where they fit, and on a load whose every
/// weight is a line. Read against the budget as named or derived, whether
/// or not the plan then refuses it.
pub fn expert_shortfall(request: &VramRequest<'_>) -> u64 {
    let Residency::Experts(experts) = request.residency else {
        return 0;
    };
    let pages = request.kv_pool.map_or_else(|| floor_pages(request), |pool| pool.pages(request.kv_page_bytes));
    every_expert_bytes(request, &experts, pages).saturating_sub(budget_of(request))
}

/// The offloaded pool's default pages (ADR 0045): 524,288 tokens, capped at
/// every lane's whole context -- a larger pool could hold only retained
/// pages, and one lane keeps the pool it had before the policy -- and never
/// below the floor, so a `--model-max-context` past 524,288 starts.
fn offloaded_default_pages(max_context_tokens: u32, decode_lanes: u32, floor_pages: u32) -> u32 {
    let lanes_pages = decode_lanes.saturating_mul(max_context_tokens.div_ceil(KV_PAGE_TOKENS));
    (OFFLOADED_KV_POOL_TOKENS / KV_PAGE_TOKENS).min(lanes_pages).max(floor_pages)
}

fn oversubscription_consequence(can_page: bool) -> &'static str {
    if can_page {
        "this system pages device memory to system RAM, so every step past free memory is slow \
         and erratic"
    } else {
        "this system cannot page device memory, so an allocation past free memory will fail"
    }
}

/// The most pages whose arena fits in `bytes`.
fn pages_fitting(bytes: u64, arena: &dyn Fn(u32) -> u64, page_bytes: u64) -> u32 {
    if page_bytes == 0 || arena(1) > bytes {
        return 0;
    }
    let overhead = arena(1).saturating_sub(page_bytes);
    let mut pages = ((bytes - overhead) / page_bytes).min(u64::from(u32::MAX)) as u32;
    while pages > 1 && arena(pages) > bytes {
        pages -= 1;
    }
    pages
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;
    const QWEN: KvGeometry = KvGeometry {
        gqa_layers: 16,
        num_kv_heads: 4,
        head_dim: 256,
    };
    const FORMAT: KvFormat = KvFormat::HqE8_2b;
    /// A block table that is not a whole number of pages, so a plan that
    /// forgot it would overrun the budget.
    const TABLE_BYTES: u64 = 3 * MIB + 17;

    fn page_bytes() -> u64 {
        FORMAT.page_bytes(QWEN)
    }

    fn arena(pages: u32) -> u64 {
        TABLE_BYTES + u64::from(pages) * page_bytes()
    }

    fn lines() -> VramLines {
        VramLines {
            weights: 17 * GIB,
            cuda_context: 300 * MIB,
            // max(1300 MiB of prefill scratch, 2 GiB of vision encoder).
            workspace: 2 * GIB,
            trellis_workspace: 0,
            trellis_dense: 0,
            tma_descriptors: 0,
            media_embedding: 320 * MIB,
            sampling: 10 * MIB,
            decode_graph: 200 * MIB,
            verify_round: 100 * MIB,
            drafter_round: 150 * MIB,
            mixed_graphs: 0,
            draft_length_graphs: 0,
            prefill_graphs: 0,
            lane_state: 1800 * MIB,
            retained_slots: 1800 * MIB,
            hq_residual_window: 272 * MIB,
            residual: 280 * MIB,
        }
    }

    fn request(mode: VramMode, free: u64) -> VramRequest<'static> {
        VramRequest {
            mode,
            free_at_start_bytes: free,
            lines: lines(),
            kv_page_bytes: page_bytes(),
            max_context_tokens: 262_144,
            retained_slots: SLOTS,
            holder_pages: 0,
            kv_pool: None,
            residency: Residency::Resident,
            embedding_pool_named: false,
            kv_arena_bytes: &arena,
            can_page: true,
        }
    }

    const DERIVED: VramMode = VramMode::Derived {
        headroom_bytes: GIB,
    };

    /// Retained slots, each one tail page on top of the full context.
    const SLOTS: u32 = 8;

    #[test]
    fn a_derived_budget_is_free_memory_less_the_headroom_and_kv_takes_the_rest() {
        let free = 30 * GIB;
        let plan = plan_vram(&request(DERIVED, free)).expect("fits");
        assert_eq!(plan.mode, DERIVED);
        // ADR 0045 (AC 1): the 27B is resident -- every weight is a line --
        // and nothing beyond the lines and the pool is placed.
        assert_eq!(plan.kv_pool_policy, KvPoolPolicy::Resident);
        assert_eq!((plan.residency_bytes, plan.expert_cache_bytes), (0, 0));
        assert_eq!(plan.budget_bytes, 29 * GIB);
        assert_eq!(plan.kv_pool_bytes, arena(plan.kv_page_count));
        assert_eq!(plan.total_bytes, lines().total() + plan.kv_pool_bytes);
        // The rest, to the page: one more would not fit.
        assert!(plan.total_bytes <= plan.budget_bytes);
        assert!(lines().total() + arena(plan.kv_page_count + 1) > plan.budget_bytes);
        assert!(!plan.oversubscribed);
        assert!(plan.warnings.is_empty());
        assert_eq!(plan.kv_token_capacity(), u64::from(plan.kv_page_count) * 64);
        assert_eq!(
            plan.kv_budget_bytes(FORMAT, QWEN),
            u64::from(plan.kv_page_count) * page_bytes()
        );
        assert_eq!(
            crate::kv_format::plan_kv_pool(FORMAT, QWEN, plan.kv_budget_bytes(FORMAT, QWEN)).page_count,
            plan.kv_page_count,
            "the leaf's pool, built from that budget, holds the planned pages"
        );
    }

    #[test]
    fn an_explicit_budget_is_the_figure_itself() {
        let mode = VramMode::Explicit {
            budget_bytes: 28 * GIB,
            allow_oversubscription: false,
        };
        let plan = plan_vram(&request(mode, 31 * GIB)).expect("fits");
        assert_eq!(plan.budget_bytes, 28 * GIB);
        assert!(plan.total_bytes <= 28 * GIB);
        assert!(lines().total() + arena(plan.kv_page_count + 1) > 28 * GIB);
        assert!(!plan.oversubscribed);
    }

    #[test]
    fn an_explicit_budget_above_free_memory_refuses_naming_both_and_the_flag() {
        let mode = VramMode::Explicit {
            budget_bytes: 30 * GIB,
            allow_oversubscription: false,
        };
        let err = plan_vram(&request(mode, 29 * GIB)).expect_err("more than is free");
        assert_eq!(
            err,
            VramPlanError::BudgetAboveFree {
                budget_bytes: 30 * GIB,
                free_bytes: 29 * GIB
            }
        );
        let message = err.to_string();
        assert!(message.contains(&(30 * GIB).to_string()), "{message}");
        assert!(message.contains(&(29 * GIB).to_string()), "{message}");
        assert!(message.contains("--vram-allow-oversubscription"), "{message}");
    }

    #[test]
    fn oversubscription_turns_the_refusal_into_a_warning_that_says_what_happens() {
        let mode = VramMode::Explicit {
            budget_bytes: 30 * GIB,
            allow_oversubscription: true,
        };
        let plan = plan_vram(&request(mode, 29 * GIB)).expect("allowed");
        assert_eq!(plan.budget_bytes, 30 * GIB);
        assert!(plan.oversubscribed);
        assert_eq!(plan.warnings.len(), 1);
        assert!(plan.warnings[0].contains("pages device memory"), "{:?}", plan.warnings);

        let failing = VramRequest {
            can_page: false,
            ..request(mode, 29 * GIB)
        };
        let plan = plan_vram(&failing).expect("allowed");
        assert!(plan.warnings[0].contains("will fail"), "{:?}", plan.warnings);
    }

    #[test]
    fn a_plan_that_cannot_hold_one_full_context_refuses_naming_the_shortfall_and_the_knobs() {
        // Enough for every fixed line, a few pages short of a 262K sequence
        // and a tail page per retained slot.
        let min_pages = 262_144u32.div_ceil(64) + SLOTS;
        let free = GIB + lines().total() + arena(min_pages) - 5 * page_bytes();
        let err = plan_vram(&request(DERIVED, free)).expect_err("below the minimum");
        let VramPlanError::BelowMinimum {
            budget_bytes,
            needed_bytes,
            ..
        } = err
        else {
            panic!("{err:?}");
        };
        assert_eq!(budget_bytes, free - GIB);
        assert_eq!(needed_bytes, lines().total() + arena(min_pages));
        let message = err.to_string();
        assert!(message.contains(&(5 * page_bytes()).to_string()), "{message}");
        for knob in ["--model-max-context", "--vision-enabled", "--reuse-retained-device", "--vram-headroom-bytes"] {
            assert!(message.contains(knob), "{knob} missing: {message}");
        }
    }

    #[test]
    fn the_minimum_holds_a_tail_page_for_every_retained_slot() {
        // Exactly one full context: enough before GitHub #215, one page per
        // retained slot short of it now.
        let full_context = 262_144u32.div_ceil(64);
        let free = GIB + lines().total() + arena(full_context);
        assert!(
            plan_vram(&VramRequest {
                retained_slots: 0,
                ..request(DERIVED, free)
            })
            .is_ok(),
            "no slot, no tail page"
        );
        let err = plan_vram(&request(DERIVED, free)).expect_err("a page short per slot");
        let VramPlanError::BelowMinimum { needed_bytes, .. } = err else {
            panic!("{err:?}");
        };
        assert_eq!(needed_bytes, lines().total() + arena(full_context + SLOTS));
    }

    #[test]
    fn headroom_above_free_memory_refuses_rather_than_underflowing() {
        let err = plan_vram(&request(DERIVED, GIB / 2)).expect_err("nothing left");
        assert!(matches!(err, VramPlanError::BelowMinimum { budget_bytes: 0, .. }));
    }

    #[test]
    fn below_the_minimum_with_oversubscription_warns_and_plans_one_full_context() {
        let min_pages = 262_144u32.div_ceil(64) + SLOTS;
        let budget = lines().total() + arena(min_pages) - page_bytes();
        let mode = VramMode::Explicit {
            budget_bytes: budget,
            allow_oversubscription: true,
        };
        let plan = plan_vram(&request(mode, budget)).expect("allowed");
        assert_eq!(plan.kv_page_count, min_pages);
        assert!(plan.oversubscribed);
        assert_eq!(plan.warnings.len(), 1);
        assert!(plan.warnings[0].contains("--model-max-context"), "{:?}", plan.warnings);
        assert!(plan.warnings[0].contains("--vram-budget-bytes"), "{:?}", plan.warnings);
    }

    #[test]
    fn a_named_kv_pool_is_planned_as_named_and_leaves_the_rest_free() {
        let named = 4 * GIB;
        let plan = plan_vram(&VramRequest {
            kv_pool: Some(KvPoolSize::Bytes(named)),
            ..request(DERIVED, 31 * GIB)
        })
        .expect("fits");
        // A byte count buys what the leaf's own pool arithmetic buys.
        let pages = crate::kv_format::plan_kv_pool(FORMAT, QWEN, named).page_count;
        assert_eq!(plan.kv_page_count, pages);
        assert_eq!(plan.kv_pool_bytes, arena(pages));
        assert!(plan.total_bytes < plan.budget_bytes);
    }

    #[test]
    fn a_named_kv_pool_past_the_budget_refuses_and_names_the_flag() {
        let err = plan_vram(&VramRequest {
            kv_pool: Some(KvPoolSize::Bytes(10 * GIB)),
            ..request(DERIVED, 30 * GIB)
        })
        .expect_err("past the budget");
        let message = err.to_string();
        assert!(message.contains("--vram-kv-pool-bytes"), "{message}");
    }

    #[test]
    fn a_named_embedding_pool_past_the_budget_refuses_and_names_that_flag_too() {
        // GitHub #243: the remedies an operator is offered have to include
        // the one they just reached for. Telling someone who asked for a
        // large embedding pool to run "without --vision-enabled" is the single
        // remedy they did not mean.
        let huge = || {
            let mut l = lines();
            l.media_embedding = 20 * GIB;
            l
        };
        let message = plan_vram(&VramRequest {
            lines: huge(),
            embedding_pool_named: true,
            ..request(DERIVED, 30 * GIB)
        })
        .expect_err("past the budget")
        .to_string();
        assert!(message.contains("--vision-embedding-pool-mib"), "{message}");

        // And it stays quiet when the operator did not name one: the pool is
        // then whatever the envelope implies, and shrinking it is not a knob
        // they turned.
        let quiet = plan_vram(&VramRequest { lines: huge(), ..request(DERIVED, 30 * GIB) })
            .expect_err("past the budget")
            .to_string();
        assert!(!quiet.contains("--vision-embedding-pool-mib"), "{quiet}");
    }

    // ── the KV pool policy (ADR 0045, GitHub #309) ───────────────────────

    /// Flash-Next's paged bytes per token under hq-e8-2b (KV 3,456, indexer
    /// keys 768), and a page of them.
    const FN_TOKEN_BYTES: u64 = 4_224;
    const FN_PAGE_BYTES: u64 = FN_TOKEN_BYTES * 64;
    const FN_CONTEXT: u32 = 262_144;
    /// Flash-Next's default host retained slots.
    const FN_SLOTS: u32 = 8;
    const FN_FLOOR: u32 = FN_CONTEXT / 64 + FN_SLOTS;
    /// The 5090 finding's `ignis.runtime.flash_next_plan` (2026-10-06): the
    /// budget, residency's fixed lines, and every expert projection.
    const FN_BUDGET: u64 = 31_529_590_784;
    const FN_RESIDENCY: u64 = 1_577_852_928;
    const FN_EXPERTS: u64 = 37_795_446_784;
    /// Those fixed lines apart: the tables at that run's 8,192-token chunk
    /// (`residency_table_bytes(48, 512, 8192, 16)`), and the prefill staging
    /// ring, two of the trellis-a25 artifact's heaviest layer (787,447,808
    /// bytes). The rtxpro6000 campaign's plan (chunk 1,024) logged 1,577,394,176:
    /// the same ring beside 2,498,560 bytes of tables.
    const FN_TABLES: u64 = 2_957_312;
    const FN_STAGING_RING: u64 = FN_RESIDENCY - FN_TABLES;

    /// The pool's arena: its pages, beside block tables and the indexer's
    /// per-slot tails, which are not.
    fn fn_arena(pages: u32) -> u64 {
        5 * MIB + 3 + u64::from(pages) * FN_PAGE_BYTES
    }

    /// The finding's weights and program, and the lanes' state. Held fixed
    /// across lane counts: only the pool is at stake here.
    fn fn_lines() -> VramLines {
        VramLines {
            weights: 5_022_463_744,
            cuda_context: 300 * MIB,
            workspace: 1_810_558_704,
            lane_state: 400 * MIB,
            hq_residual_window: 102 * MIB,
            ..VramLines::default()
        }
    }

    fn flash_next(lanes: u32) -> VramRequest<'static> {
        VramRequest {
            mode: VramMode::Explicit {
                budget_bytes: FN_BUDGET,
                allow_oversubscription: false,
            },
            free_at_start_bytes: FN_BUDGET + GIB,
            lines: fn_lines(),
            kv_page_bytes: FN_PAGE_BYTES,
            max_context_tokens: FN_CONTEXT,
            retained_slots: FN_SLOTS,
            holder_pages: 0,
            kv_pool: None,
            residency: Residency::Experts(ExpertResidency {
                expert_pool_bytes: FN_EXPERTS,
                staging_ring_bytes: FN_STAGING_RING,
                table_bytes: FN_TABLES,
                decode_lanes: lanes,
            }),
            embedding_pool_named: false,
            kv_arena_bytes: &fn_arena,
            can_page: true,
        }
    }

    /// [`flash_next`] on an explicit budget of `budget`, all of it free.
    fn flash_next_at(budget: u64, lanes: u32) -> VramRequest<'static> {
        VramRequest {
            mode: VramMode::Explicit {
                budget_bytes: budget,
                allow_oversubscription: false,
            },
            free_at_start_bytes: budget,
            ..flash_next(lanes)
        }
    }

    /// The cache before ADR 0045: every lane's whole context and a page per
    /// retained slot in the pool, the cache taking the rest.
    fn whole_context_cache(lanes: u32) -> u64 {
        FN_BUDGET - fn_lines().total() - fn_arena(lanes * (FN_CONTEXT / 64) + FN_SLOTS) - FN_RESIDENCY
    }

    #[test]
    fn flash_next_on_the_5090_is_offloaded_and_reserves_524288_tokens_first() {
        for lanes in 1..=8 {
            let plan = plan_vram(&flash_next(lanes)).expect("fits");
            assert_eq!(plan.kv_pool_policy, KvPoolPolicy::Offloaded, "{lanes} lanes");
            // AC 2: one lane keeps its pool; two lanes and more share 524,288
            // tokens.
            let pages = if lanes == 1 { 4_104 } else { 8_192 };
            assert_eq!(plan.kv_page_count, pages, "{lanes} lanes");
            assert_eq!(plan.kv_pool_bytes, fn_arena(pages));
            assert_eq!(plan.residency_bytes, FN_RESIDENCY);
            assert_eq!(plan.staging_ring_bytes, FN_STAGING_RING, "a miss may stage: the ring is placed");
            assert_eq!(
                plan.expert_cache_bytes,
                FN_BUDGET - fn_lines().total() - fn_arena(pages) - FN_RESIDENCY,
                "the budget less every line, the pool and residency's fixed bytes"
            );
            assert_eq!(plan.total_bytes, FN_BUDGET, "the cache takes the whole rest");
        }
        assert_eq!(plan_vram(&flash_next(1)).unwrap().expert_cache_bytes, whole_context_cache(1), "byte for byte");
        let two = plan_vram(&flash_next(2)).unwrap();
        assert_eq!(two.expert_cache_bytes - whole_context_cache(2), 8 * FN_PAGE_BYTES, "within 8 pages");
        // Three lanes: the cache gains what two more whole contexts and the
        // retained pages held, 4,104 pages -- ~1.03 GiB.
        let gain = plan_vram(&flash_next(3)).unwrap().expert_cache_bytes - whole_context_cache(3);
        assert_eq!(gain, 4_104 * FN_PAGE_BYTES);
        assert!((gain as f64 / GIB as f64 - 1.033).abs() < 0.001, "{gain}");
    }

    #[test]
    fn a_budget_that_holds_every_expert_is_resident_and_the_pool_takes_the_rest() {
        // AC 3: on the threshold -- every line, residency's tables, every
        // expert and the floor pool -- the load is resident; one byte less,
        // offloaded. A resident load stages nothing (ADR 0054: no step
        // misses), so the ring is no part of the threshold.
        let threshold = fn_lines().total() + FN_TABLES + FN_EXPERTS + fn_arena(FN_FLOOR);
        let plan = plan_vram(&flash_next_at(threshold, 3)).expect("fits");
        assert_eq!(plan.kv_pool_policy, KvPoolPolicy::Resident);
        assert_eq!(plan.expert_cache_bytes, FN_EXPERTS, "the whole expert pool");
        assert_eq!(plan.kv_page_count, FN_FLOOR, "the rest, which is the floor");
        let below = plan_vram(&flash_next_at(threshold - 1, 3)).expect("fits");
        assert_eq!(below.kv_pool_policy, KvPoolPolicy::Offloaded);
        assert_eq!(below.kv_page_count, 8_192);
        assert_eq!((expert_shortfall(&flash_next_at(threshold, 3)), expert_shortfall(&flash_next_at(threshold - 1, 3))), (0, 1));

        // A 96 GB card: the pool takes the rest, to the page.
        let card = 96_000_000_000;
        let plan = plan_vram(&flash_next_at(card, 3)).expect("fits");
        assert_eq!(plan.kv_pool_policy, KvPoolPolicy::Resident);
        assert_eq!(plan.expert_cache_bytes, FN_EXPERTS);
        let held = fn_lines().total() + FN_TABLES + FN_EXPERTS;
        assert_eq!(plan.total_bytes, held + plan.kv_pool_bytes);
        assert!(plan.total_bytes <= card);
        assert!(held + fn_arena(plan.kv_page_count + 1) > card);
    }

    /// #861: the **shortfall** a context priority splits is what every
    /// expert and one full sequence pass the budget by -- the resident
    /// branch's bytes, every line, residency's tables, every expert and the
    /// floor's pool, or a named pool's -- and none where they fit or on a
    /// load whose every weight is a line. It is read against the budget
    /// whatever its source: free memory less the headroom, or an explicit
    /// figure above what is free, which the plan alone refuses.
    #[test]
    fn the_expert_shortfall_is_what_every_expert_and_one_sequence_pass_the_budget_by() {
        // The 5090 finding's load: ~15.06 GB short of holding every expert.
        assert_eq!(expert_shortfall(&flash_next(3)), 15_057_495_539);
        assert_eq!(expert_shortfall(&flash_next_at(96_000_000_000, 3)), 0, "a 96 GB card holds them");

        let threshold = fn_lines().total() + FN_TABLES + FN_EXPERTS + fn_arena(FN_FLOOR);
        let derived = |free: u64| VramRequest {
            mode: VramMode::Derived { headroom_bytes: GIB },
            free_at_start_bytes: free,
            ..flash_next(3)
        };
        assert_eq!(expert_shortfall(&derived(threshold + GIB)), 0);
        assert_eq!(expert_shortfall(&derived(threshold + GIB - 5)), 5, "the headroom is no room");
        let above_free = VramRequest { free_at_start_bytes: 0, ..flash_next_at(threshold - 7, 3) };
        assert_eq!(expert_shortfall(&above_free), 7, "the budget named, not what is free");
        assert!(matches!(plan_vram(&above_free), Err(VramPlanError::BudgetAboveFree { .. })));

        // A named pool replaces the floor's: 1,000 pages more, that much
        // more short.
        let named = VramRequest { kv_pool: Some(KvPoolSize::Tokens(u64::from(FN_FLOOR + 1_000) * 64)), ..flash_next_at(threshold, 3) };
        assert_eq!(expert_shortfall(&named), 1_000 * FN_PAGE_BYTES);

        let whole = VramRequest { residency: Residency::Resident, ..flash_next_at(1, 3) };
        assert_eq!(expert_shortfall(&whole), 0, "no expert to fall short of");
    }

    /// GitHub #878: the prompt chunk graphs' line is a line like any other.
    /// On a resident load (Qwen4-35B-A3B on the RTX 5090) the KV pool, the
    /// room for conversations, gives up its bytes, in pages rounded one way
    /// or the other, and no more; on an offloaded one (Flash-Next) the pool
    /// keeps its 524,288 tokens and the expert cache gives them up.
    #[test]
    fn the_prefill_graphs_line_is_taken_from_the_pool_and_no_more() {
        let card = 96_000_000_000;
        let without = plan_vram(&flash_next_at(card, 3)).expect("fits");
        let mut request = flash_next_at(card, 3);
        request.lines.prefill_graphs = prefill_graph_bytes();
        let with = plan_vram(&request).expect("fits");
        assert_eq!(with.kv_pool_policy, KvPoolPolicy::Resident);
        assert_eq!(with.total_bytes - with.kv_pool_bytes, without.total_bytes - without.kv_pool_bytes + prefill_graph_bytes());
        let lost = u64::from(without.kv_page_count - with.kv_page_count);
        assert!(
            lost == prefill_graph_bytes() / FN_PAGE_BYTES || lost == prefill_graph_bytes().div_ceil(FN_PAGE_BYTES),
            "the pool gives up the pages the line's bytes are worth: {lost}"
        );
        assert_eq!(with.expert_cache_bytes, without.expert_cache_bytes, "every expert stays");

        let offloaded = plan_vram(&flash_next(3)).expect("fits");
        let mut request = flash_next(3);
        request.lines.prefill_graphs = prefill_graph_bytes();
        let with = plan_vram(&request).expect("fits");
        assert_eq!(with.kv_pool_policy, KvPoolPolicy::Offloaded);
        assert_eq!(with.kv_page_count, offloaded.kv_page_count, "the pool keeps its tokens");
        assert_eq!(offloaded.expert_cache_bytes - with.expert_cache_bytes, prefill_graph_bytes());
    }

    /// GitHub #878: the line holds the execs a load keeps, one a shape the
    /// leaf keeps (`kSlots`, `kernel/src/flash_next/prefill_graph.h`, read
    /// here as text: a count changed on one side alone goes red), at an
    /// exec's measured bytes, in whole 2 MiB pages.
    #[test]
    fn the_prefill_graphs_line_holds_every_shape_the_leaf_keeps() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../kernel/src/flash_next/prefill_graph.h");
        let header = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let line = header
            .lines()
            .find(|line| line.contains("static constexpr int32_t kSlots = "))
            .expect("prefill_graph.h declares kSlots");
        let slots: u32 = line.split_once(" = ").unwrap().1.trim_end_matches(';').trim().parse().unwrap();
        assert_eq!(slots, PREFILL_GRAPH_SLOTS_MAX, "the leaf's kSlots");
        // GitHub #1024: and the page the leaf counts an exec in is the line's.
        let path = path.with_file_name("graph_budget.h");
        let budget = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let page = format!("inline constexpr uint64_t kGraphPageBytes = {}ull << 20;", PREFILL_GRAPHS_PAGE_BYTES / MIB);
        assert!(budget.lines().any(|line| line == page), "graph_budget.h declares `{page}`");
        // And the budget its card-free test holds the readings to is the defaults'.
        let path = path.with_file_name("../../tests/test_flash_next_graph_budget.cpp");
        let test = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let (line, node, margin) =
            (prefill_graph_bytes() / MIB, DEFAULT_PREFILL_GRAPH_NODE_BYTES, DEFAULT_PREFILL_GRAPH_MARGIN_BYTES / MIB);
        assert_eq!(margin * MIB, DEFAULT_PREFILL_GRAPH_MARGIN_BYTES, "whole MiB, as the test writes them");
        let defaults = format!("constexpr GraphBudget budget{{{line} * kMiB, {node}, {margin} * kMiB}};");
        assert!(test.lines().any(|line| line.trim() == defaults), "test_flash_next_graph_budget.cpp declares `{defaults}`");
        assert_eq!(prefill_graph_bytes(), 24 * MIB);
    }

    /// The review of spec #954: the line follows its two config fields, an
    /// exec's planned bytes times the shapes kept, in whole 2 MiB pages, the
    /// shapes never more than the leaf keeps.
    #[test]
    fn the_prefill_graphs_line_follows_its_fields() {
        let line = |slots, exec_bytes| PrefillGraphBudget { slots, exec_bytes, ..PrefillGraphBudget::default() }.bytes();
        assert_eq!(line(1, 12 * MIB), 12 * MIB);
        assert_eq!(line(2, 5 * MIB), 10 * MIB);
        assert_eq!(line(1, 5 * MIB + 1), 6 * MIB, "whole pages");
        assert_eq!(line(3, 12 * MIB), 24 * MIB, "no more shapes than the leaf keeps");
    }

    /// GitHub #329 item 2: a resident load's residency is device-only, which
    /// never stages, so the plan places no prefill staging ring and the pool
    /// takes its bytes. On a 96 GB card that is 5,826 pages more than a plan
    /// that charged the ring: (96e9 - the lines, tables and experts - the
    /// arena's 5 MiB + 3) / 270,336 = 186,887 pages, against 181,061 with
    /// the ring's 1,574,895,616 bytes also taken -- 372,864 tokens.
    #[test]
    fn a_resident_load_reserves_no_staging_ring_and_the_pool_takes_its_bytes() {
        let card = 96_000_000_000;
        let plan = plan_vram(&flash_next_at(card, 3)).expect("fits");
        assert_eq!(plan.kv_pool_policy, KvPoolPolicy::Resident);
        assert_eq!(plan.staging_ring_bytes, 0, "nothing stages");
        assert_eq!(plan.residency_bytes, FN_TABLES, "residency's tables alone");
        assert_eq!(plan.kv_page_count, 186_887);
        assert_eq!(plan.kv_token_capacity(), 186_887 * 64);

        // Just above the old threshold, where the ring was charged, the
        // ring's bytes are now the pool's: as many pages more as it holds.
        let old_threshold = fn_lines().total() + FN_RESIDENCY + FN_EXPERTS + fn_arena(FN_FLOOR);
        let plan = plan_vram(&flash_next_at(old_threshold, 3)).expect("fits");
        assert_eq!(plan.kv_page_count, FN_FLOOR + (FN_STAGING_RING / FN_PAGE_BYTES) as u32);
        assert_eq!(plan.total_bytes, old_threshold - FN_STAGING_RING % FN_PAGE_BYTES);
    }

    /// ADR 0054: a load keeps its experts only in VRAM exactly when its cache
    /// holds every one (`flash_next::device_only`). Only the resident branch
    /// gives the cache that; the offloaded one gives it the budget less a pool
    /// at least the floor the resident test failed at, so always less. The
    /// staging ring follows the same line (GitHub #329 item 2): placed exactly
    /// when the residency is not device-only, the one shape that can stage.
    #[test]
    fn only_a_resident_load_gets_a_cache_that_holds_every_expert() {
        let threshold = fn_lines().total() + FN_TABLES + FN_EXPERTS + fn_arena(FN_FLOOR);
        for lanes in [1, 3, 8] {
            for budget in [FN_BUDGET, threshold - 1, threshold, threshold + GIB, 96_000_000_000] {
                let plan = plan_vram(&flash_next_at(budget, lanes)).expect("fits");
                let at = format!("{lanes} lanes, {budget} bytes");
                match plan.kv_pool_policy {
                    KvPoolPolicy::Resident => {
                        assert_eq!(plan.expert_cache_bytes, FN_EXPERTS, "{at}");
                        assert_eq!((plan.staging_ring_bytes, plan.residency_bytes), (0, FN_TABLES), "{at}");
                    }
                    KvPoolPolicy::Offloaded => {
                        assert!(plan.expert_cache_bytes < FN_EXPERTS, "{at}");
                        assert_eq!((plan.staging_ring_bytes, plan.residency_bytes), (FN_STAGING_RING, FN_RESIDENCY), "{at}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_named_pool_below_one_context_refuses_naming_the_knobs_and_the_bytes_per_token() {
        // AC 4, on either model: a whole context, but no page for the
        // retained slots.
        for residency in [flash_next(3).residency, Residency::Resident] {
            let request = VramRequest {
                kv_pool: Some(KvPoolSize::Tokens(262_144)),
                residency,
                ..flash_next(3)
            };
            let err = plan_vram(&request).expect_err("below the floor");
            assert_eq!(
                err,
                VramPlanError::PoolBelowFloor {
                    pool: KvPoolSize::Tokens(262_144),
                    pool_pages: 4_096,
                    floor_pages: FN_FLOOR,
                    max_context_tokens: FN_CONTEXT,
                    retained_slots: FN_SLOTS,
                    holder_pages: 0,
                    bytes_per_token: FN_TOKEN_BYTES,
                }
            );
            let message = err.to_string();
            for needle in ["--vram-kv-pool-bytes", "--model-max-context", "--reuse-retained-device", "--reuse-retained-host", "4224 bytes per token", "4104"] {
                assert!(message.contains(needle), "{needle} missing: {message}");
            }
        }
    }

    /// GitHub #623: on the 27B's MTP pool admission keeps back a page a lane
    /// and a page a retained slot for the holders' copies (GitHub #622), so
    /// the floor holds them beside one context and the retained slots' pages.
    /// A pool at that floor leaves admission exactly what a pool without the
    /// head has at its own; one page under it is refused, naming the copies.
    #[test]
    fn the_mtp_heads_holder_pages_join_the_floor_so_admission_still_holds_one_context() {
        const LANES: u32 = 8;
        let holder_pages = LANES + SLOTS;
        let context_pages = 262_144 / KV_PAGE_TOKENS;
        let floor = context_pages + SLOTS + holder_pages;
        let at = |pages: u32| VramRequest {
            holder_pages,
            kv_pool: Some(KvPoolSize::Tokens(u64::from(pages) * u64::from(KV_PAGE_TOKENS))),
            ..request(DERIVED, 31 * GIB)
        };
        let plan = plan_vram(&at(floor)).expect("a pool at the floor");
        assert_eq!(plan.kv_page_count, floor);
        // What the scheduler is given: the pool less the holders' pages, one
        // context and a page per retained slot, as at the floor without them.
        assert_eq!(plan.kv_page_count - holder_pages, context_pages + SLOTS);
        let err = plan_vram(&at(floor - 1)).expect_err("a page under the floor");
        let VramPlanError::PoolBelowFloor { floor_pages, holder_pages: named, .. } = err else {
            panic!("refused as below the floor: {err}");
        };
        assert_eq!((floor_pages, named), (floor, holder_pages));
        let message = err.to_string();
        assert!(message.contains("the 16 pages the MTP head's holders copy"), "{message}");
        // Without the head nothing is said of them, and the floor is as before.
        let plain = plan_vram(&VramRequest { holder_pages: 0, ..at(floor - holder_pages) }).expect("the floor without the head");
        assert_eq!(plain.kv_page_count, context_pages + SLOTS);
        let err = plan_vram(&VramRequest { holder_pages: 0, ..at(context_pages) }).expect_err("below it");
        assert!(!err.to_string().contains("holders"), "{err}");
        // On a derived pool, the floor's refusal counts them too.
        let tight = VramRequest { holder_pages, kv_pool: None, ..request(DERIVED, 31 * GIB) };
        let plan = plan_vram(&tight).expect("the derived pool");
        assert!(plan.kv_page_count >= floor, "the rest of the budget holds the floor: {}", plan.kv_page_count);
    }

    #[test]
    fn a_context_past_the_default_takes_the_floor_rather_than_refusing() {
        let plan = plan_vram(&VramRequest {
            max_context_tokens: 524_288,
            ..flash_next(3)
        })
        .expect("fits");
        assert_eq!(plan.kv_pool_policy, KvPoolPolicy::Offloaded);
        assert_eq!(plan.kv_page_count, 8_200);
    }

    #[test]
    fn a_named_pool_replaces_the_policy_s_size_in_bytes_or_tokens() {
        // AC 5: 512Ktok is 8,192 pages on either model; a token count rounds
        // up to whole pages, a byte count buys whole pages.
        assert_eq!(KvPoolSize::Tokens(512 * 1024).pages(FN_PAGE_BYTES), 8_192);
        assert_eq!(KvPoolSize::Tokens(512 * 1024).pages(page_bytes()), 8_192);
        assert_eq!(KvPoolSize::Tokens(100).pages(FN_PAGE_BYTES), 2);
        assert_eq!(KvPoolSize::Bytes(3 * FN_PAGE_BYTES - 1).pages(FN_PAGE_BYTES), 2);

        // Offloaded, a named pool replaces the default, past the lanes' cap
        // too; and a byte count is read at Flash-Next's own per-token cost.
        let named = |pool, lanes| {
            plan_vram(&VramRequest {
                kv_pool: Some(pool),
                ..flash_next(lanes)
            })
            .expect("fits")
        };
        let plan = named(KvPoolSize::Tokens(512 * 1024), 1);
        assert_eq!((plan.kv_pool_policy, plan.kv_page_count), (KvPoolPolicy::Offloaded, 8_192));
        let plan = named(KvPoolSize::Bytes(3 * GIB), 3);
        assert_eq!(plan.kv_page_count, (3 * GIB / FN_PAGE_BYTES) as u32);
        assert_eq!(plan.expert_cache_bytes, FN_BUDGET - fn_lines().total() - plan.kv_pool_bytes - FN_RESIDENCY);

        // The 27B, the same token count: its pool, the rest left unused.
        let plan = plan_vram(&VramRequest {
            kv_pool: Some(KvPoolSize::Tokens(512 * 1024)),
            ..request(DERIVED, 31 * GIB)
        })
        .expect("fits");
        assert_eq!((plan.kv_pool_policy, plan.kv_page_count), (KvPoolPolicy::Resident, 8_192));
        assert!(plan.total_bytes < plan.budget_bytes);
    }

    #[test]
    fn a_named_pool_on_a_resident_load_replaces_the_minimum_and_leaves_the_rest_unused() {
        let named = |budget| VramRequest {
            kv_pool: Some(KvPoolSize::Tokens(1 << 20)),
            ..flash_next_at(budget, 3)
        };
        let card = 96_000_000_000;
        let plan = plan_vram(&named(card)).expect("fits");
        assert_eq!(plan.kv_pool_policy, KvPoolPolicy::Resident);
        assert_eq!(plan.kv_page_count, 16_384);
        assert_eq!(plan.expert_cache_bytes, FN_EXPERTS);
        assert!(plan.total_bytes < card, "the rest of the budget stays unused");
        // The residency test charges the named pool, not the floor.
        let tight = fn_lines().total() + FN_TABLES + FN_EXPERTS + fn_arena(16_384);
        assert_eq!(plan_vram(&named(tight)).unwrap().kv_pool_policy, KvPoolPolicy::Resident);
        assert_eq!(plan_vram(&named(tight - 1)).unwrap().kv_pool_policy, KvPoolPolicy::Offloaded);
    }

    #[test]
    fn an_explicit_flash_next_budget_above_free_memory_refuses_as_on_the_27b() {
        // AC 7: Flash-Next's plan goes through the same refusal.
        let above = VramRequest {
            free_at_start_bytes: FN_BUDGET - 1,
            ..flash_next(3)
        };
        assert!(matches!(plan_vram(&above), Err(VramPlanError::BudgetAboveFree { .. })));
        let allowed = VramRequest {
            mode: VramMode::Explicit {
                budget_bytes: FN_BUDGET,
                allow_oversubscription: true,
            },
            ..above
        };
        let plan = plan_vram(&allowed).expect("allowed");
        assert!(plan.oversubscribed);
        assert_eq!(plan.warnings.len(), 1, "{:?}", plan.warnings);
    }

    #[test]
    fn an_offloaded_pool_the_budget_cannot_hold_refuses_naming_its_own_knobs() {
        let budget = fn_lines().total() + FN_RESIDENCY + fn_arena(8_192) - 1;
        let err = plan_vram(&flash_next_at(budget, 3)).expect_err("short of the pool");
        assert!(
            matches!(err, VramPlanError::BelowMinimum { policy: KvPoolPolicy::Offloaded, .. }),
            "{err:?}"
        );
        let message = err.to_string();
        for needle in ["--vram-kv-pool-bytes", "--model-max-context", "--model-prefill-chunk", "--vram-budget-bytes", "expert cache", "1 bytes more"] {
            assert!(message.contains(needle), "{needle} missing: {message}");
        }
        assert!(!message.contains("--vision-enabled"), "{message}");
    }

    /// GitHub #509: the dense prefill's buffer is a line like any other, so
    /// the KV pool loses what it holds, and a budget that held the context
    /// to the page without it is below the minimum with it -- which is what
    /// starts the server's ladder down the contexts (ADR 0063).
    #[test]
    fn the_dense_prefill_buffer_is_a_line_the_pool_and_the_context_give_way_to() {
        const DENSE: u64 = 5_120 * 17_408;  // the 27B's largest trellis matrix, in INT8
        let fused = plan_vram(&request(DERIVED, 30 * GIB)).expect("fits");
        let with = |free| {
            let mut r = request(DERIVED, free);
            r.lines.trellis_dense = DENSE;
            plan_vram(&r)
        };
        let dense = with(30 * GIB).expect("fits");
        assert_eq!(dense.total_bytes - dense.kv_pool_bytes, fused.total_bytes - fused.kv_pool_bytes + DENSE);
        // The pool is the rest in whole pages, so it gives up the buffer's
        // bytes in pages rounded one way or the other.
        let lost = u64::from(fused.kv_page_count - dense.kv_page_count);
        assert!(
            lost == DENSE / page_bytes() || lost == DENSE.div_ceil(page_bytes()),
            "the pool gives up the pages the buffer's bytes are worth: {lost}"
        );
        // The free memory that holds the 262,144-token context and one tail
        // page per retained slot exactly, without the buffer.
        let pages = 262_144 / 64 + SLOTS;
        let exact = lines().total() + arena(pages) + GIB;
        assert!(plan_vram(&request(DERIVED, exact)).is_ok());
        assert!(
            matches!(with(exact), Err(VramPlanError::BelowMinimum { .. })),
            "the context no longer fits beside the buffer: {:?}",
            with(exact)
        );
    }

    #[test]
    fn the_lines_keep_plan_order_and_add_up() {
        let names: Vec<_> = lines().entries().iter().map(|(name, _)| *name).collect();
        assert_eq!(
            names,
            [
                "weights",
                "cuda_context",
                "workspace",
                "trellis_workspace",
                "trellis_dense",
                "tma_descriptors",
                "media_embedding",
                "sampling",
                "decode_graph",
                "verify_round",
                "drafter_round",
                "mixed_graphs",
                "draft_length_graphs",
                "prefill_graphs",
                "lane_state",
                "retained_slots",
                "hq_residual_window",
                "residual",
            ]
        );
        assert_eq!(
            lines().total(),
            lines().entries().iter().map(|(_, b)| b).sum::<u64>()
        );
    }
}
