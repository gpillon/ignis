//! Hardware profiles (spec config-v2/02 §`--profile`): a named bundle of
//! field defaults for one kind of card, slotted between the config file and
//! the hardcoded defaults — a smarter default, never an override.
//!
//! The built-in profiles are written below in the config file's own
//! `profiles:` shape and read by the same [`super::file::read_document`] a
//! file's section is, so a profile an operator defines for a card the
//! maintainers do not own resolves exactly as a built-in one does: there is
//! one code path, and a built-in profile is only the default contents of it.
//!
//! With no profile named, `auto` picks the built-in profile of the card's
//! [`CardClass`], which is the card's total memory and whether the CPU shares
//! it (ADR 0063): a card of no class is refused, naming `--profile`, and a
//! named profile always wins, `none` included. Every value a profile gives is a default twice
//! over: the operator overrides it, and a 27B load whose VRAM plan refuses it
//! lowers it ([`crate::adaptation`]), where a value the operator named is
//! refused instead.

use std::collections::BTreeMap;

use super::arch::{BuiltArchitectures, ComputeCapability, GpuGeneration};
use super::file::read_document;
use super::source::Layer;
use super::ConfigError;

/// The profile used when nothing names one: [`AUTO_PROFILE`], which picks the
/// built-in profile by the card's total memory ([`CardClass::profile`]). An
/// unset `--profile` is this one, not "no profile" — for that, name
/// [`NONE_PROFILE`].
pub const DEFAULT_PROFILE: &str = AUTO_PROFILE;

/// `--profile auto` / `IGNIS_PROFILE=auto` (ADR 0063, spec 27b-16gb/04):
/// the built-in profile of the card's [`CardClass`], read from NVML's total
/// memory at the start. Not a name [`lookup`] resolves: `gather` chooses
/// the real profile first and names that one, so `GET /v1/config`, `make
/// config` and the Playground show `rtx5090`, never `auto`. It picks the
/// class's profile by NAME, through the same [`lookup`] a named profile goes
/// through: a config file's `profiles:` that redefines `rtx-12gb`,
/// `rtx-16gb`, `rtx-24gb`, `rtx5090`, `rtxpro6000` or `dgx-spark` replaces
/// what `auto` picks for that class.
pub const AUTO_PROFILE: &str = "auto";

/// What the start could read of the card `--profile auto` chooses by. Injected
/// into config resolution, like the environment: resolution runs in contexts
/// with no card (CI on Linux without NVML, the CPU tests), so the module never
/// reads one itself. The `config` and `model` verbs read it exactly as a
/// start does (`config generate|print|patch`, `model list|download`), except
/// that the `model` verbs, which need no card, take [`Card::Unreadable`] for
/// [`Card::Absent`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Card {
    /// The card the start read ([`CardReading`]).
    Read(CardReading),
    /// A build with no CUDA (the mock engine, CI): there is no card to read,
    /// and `auto` resolves as `none` would — the hardcoded defaults.
    Absent,
    /// A CUDA build that could not read the total, and why (NVML's error):
    /// `auto` refuses, naming the reason and `--profile`.
    Unreadable(String),
}

/// What the start read of a card (GitHub #457): its total memory, which
/// `--profile auto` chooses by, and what it is, which decides whether this
/// build's kernels run on it at all ([`super::arch`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CardReading {
    /// The card's total memory in bytes, as NVML reports it, or the system's
    /// where the two share it ([`CardReading::unified_memory`]).
    pub total: u64,
    /// Whether that memory is the CPU's too, one pool for both (the DGX
    /// Spark, GitHub #965): NVML has no memory figure of such a device.
    pub unified_memory: bool,
    /// Its name, as NVML reports it ("NVIDIA GeForce RTX 5090").
    pub name: String,
    /// Its compute capability, as the CUDA runtime reports it.
    pub capability: ComputeCapability,
    /// The architectures this build's kernels were compiled for.
    pub built_for: BuiltArchitectures,
}

impl CardReading {
    /// The card's class: by its total where its memory is its own
    /// ([`CardClass::of_total`]), and the 128 GB class where the CPU shares it
    /// and the total is within [`CARD_CLASS_128GB_BYTES`], since that class's
    /// profile leaves the host its part of the one memory. `None` for any
    /// other.
    pub fn class(&self) -> Option<CardClass> {
        if self.unified_memory {
            CARD_CLASS_128GB_BYTES.contains(&self.total).then_some(CardClass::Gb128)
        } else {
            CardClass::of_total(self.total)
        }
    }

    /// The card's GPU generation, by its compute capability
    /// ([`GpuGeneration::of`]); `None` for a capability of none.
    pub fn generation(&self) -> Option<GpuGeneration> {
        GpuGeneration::of(self.capability)
    }
}

impl Card {
    /// The card's total memory when it was read.
    pub fn total(&self) -> Option<u64> {
        self.reading().map(|reading| reading.total)
    }

    /// What was read of the card, when it was.
    pub fn reading(&self) -> Option<&CardReading> {
        match self {
            Self::Read(reading) => Some(reading),
            Self::Absent | Self::Unreadable(_) => None,
        }
    }

    /// A Blackwell card (compute capability 12.0) of `total` bytes under the
    /// default build, which its kernels run on: what the CPU tests and the
    /// callers with no card to read inject.
    pub fn blackwell(total: u64) -> Card {
        Card::Read(CardReading {
            total,
            unified_memory: false,
            name: "NVIDIA RTX (Blackwell)".to_owned(),
            capability: ComputeCapability::new(12, 0),
            built_for: BuiltArchitectures::default_build(),
        })
    }

    /// The refusal of a start on this card (GitHub #457): a card the build's
    /// kernels do not run on, named with its compute capability and the
    /// capabilities they do run on. Nothing to refuse on a card they run on,
    /// or with no card read (the mock build; NVML that cannot be read is
    /// `--profile auto`'s to refuse).
    pub fn refusal(&self) -> Option<String> {
        self.reading().and_then(|card| super::arch::uncovered(&card.name, card.capability, &card.built_for))
    }
}

/// The total memory of an RTX 5090 as NVML reports it (32,607 MiB): what the
/// CPU test helpers inject so that every test resolves `rtx5090` as before.
pub const RTX_5090_TOTAL_BYTES: u64 = 32_607 << 20;

/// The profile `--profile auto` chooses for `card`: its class's built-in
/// profile (`Some(name)`), no profile at all on a build with no card
/// (`None`), or a refusal naming the total and `--profile`.
pub fn auto(card: Card) -> Result<Option<&'static str>, ConfigError> {
    match card {
        Card::Absent => Ok(None),
        Card::Unreadable(why) => Err(ConfigError(format!(
            "`--profile auto` could not read the card's total memory ({why}): name a profile with `--profile` or IGNIS_PROFILE ({}, or `none`)",
            built_in_names()
        ))),
        Card::Read(card) => card.class().map(|class| Some(class.profile())).ok_or_else(|| {
            ConfigError(format!(
                "`--profile auto`: a card of {:.1} GiB{} is no card class ({}): name a profile with `--profile` or IGNIS_PROFILE ({}, or `none`)",
                card.total as f64 / (1u64 << 30) as f64,
                if card.unified_memory { " shared with the CPU" } else { "" },
                class_bounds(),
                built_in_names()
            ))
        }),
    }
}

/// The boundaries of every class, spelled from the `CARD_CLASS_*` constants:
/// "12 GB below 14 GiB, 16 GB from 14 to under 20 GiB, 24 GB from 20 to under
/// 28 GiB, 32 GB from 28 to 40 GiB, 96 GB from 88 to 104 GiB, 128 GB from 112
/// to 144 GiB shared with the CPU".
fn class_bounds() -> String {
    CardClass::ALL.into_iter().map(|class| format!("{class} {}", class.totals())).collect::<Vec<_>>().join(", ")
}

/// The sentence `--help` gives `--profile auto`: each class's profile by its
/// own name, built from [`CardClass::ALL`] and [`CardClass::profile`].
pub fn classes_text() -> String {
    CardClass::ALL.into_iter().map(|class| format!("{class}: {}", class.profile())).collect::<Vec<_>>().join(", ")
}

fn built_in_names() -> String {
    built_in().keys().cloned().collect::<Vec<_>>().join(", ")
}

/// `--profile none` / `IGNIS_PROFILE=none`: skip the profile layer
/// entirely, hardcoded defaults only. Not a name [`lookup`] resolves — a
/// config file's `profiles:` may not define one by this name either (nor one
/// called [`AUTO_PROFILE`]), since it would never be reachable (`gather`
/// checks for both first): `read_document` refuses it.
pub const NONE_PROFILE: &str = "none";

/// The built-in profiles, as a config file's `profiles:` section.
///
/// `rtx5090` is the owner's own card, measured end to end on it (2026-10-10):
/// the 27B's leg pushes context and turns vision on, found by raising
/// `model.max_context` under `--vision-enabled` until the VRAM plan refused,
/// then trading `vram.headroom_bytes` down from the 1536 MiB hardcoded
/// default against `spec.backend dflash2` staying on — the owner's own
/// choice over a `vram.headroom_bytes` trade that would have reached ~864K
/// tokens with speculation off instead. Re-measured the same way on
/// 2026-10-21 (GitHub #335), once the prompt planes were gone and the token
/// embedding had moved to host memory: 917,504 held and 950,272 was refused
/// by 59 MB (finding 2026-10-21-prefill-attention-without-prompt-planes).
/// It asks for 1,048,576, the most the 27B's attention serves
/// (`ignis_core::kv_format::GQA_MAX_VISIBLE_KEYS`), the owner's choice
/// (GitHub #778): the plan holds it unadapted with at least 29,702 MiB free
/// at start under the FP8 exception weights (planned 2026-11-30), and a start
/// with less adapts the context down (ADR 0063). The
/// 27B prefills 2,048 tokens a chunk (GitHub #341): with vision on the
/// encoder sizes the workspace arena, so the plan is the same byte for byte
/// as at 1,024, and against 1,024 it measured +1.9% / +2.2% cold prefill at
/// 46K / 105K, the same at 8K / 14K, a lower 4K KLD and decode unchanged; a
/// decoding lane's longest pause while a prompt prefills grows ~65% (finding
/// 2026-10-21-the-27b-prefill-chunk-at-2048). It drafts up to 15 tokens a
/// round with DFlash2 (spec #684, GitHub #696), each verify round at the base
/// or the extended shape the shape rule and policy choose: served on this card
/// against main at 7 drafts (2026-11-20), structured output decoded 24.6 to
/// 64.3% faster, no free-text cell fell more than 2% below main, plain decode,
/// the context and the KV pages held, and the first token of a cold 16K prompt
/// came 8 ms (0.7%) later at the edge of the legs' spread, which the owner
/// took as noise (finding 2026-11-20-the-27bs-draft-window-of-15-served-on-the-rtx-5090).
/// Its rounds take their shapes under `mixed` (spec #711, GitHub #722), so a
/// round may carry lanes of both shapes: served on this card against the
/// build of #684 under `aggregate` (2026-11-23), a JSON answer beside three
/// conversations committed 14.5% more tokens a second together, no
/// conversation more than 7.9% slower. The gate missed its 2% line by the
/// letter (a sampled conversation -2.05%, code -2.45%, a cold 16K prompt's
/// first token 7 ms later), and the owner made `mixed` the default anyway:
/// one lane forms no mix, and seeded, a request alone wrote the same text in
/// the same rounds under both builds (finding
/// 2026-11-23-the-27bs-mixed-rounds-served-on-the-rtx-5090).
/// Flash-Next's leg holds its decode
/// lanes at their own default (3), in its own section since the 27B takes the
/// field too and keeps its 8 (GitHub #336), and raises `model.max_context` to
/// 512K + 32K + 32K tokens, the floor the owner asked for on both the expert
/// cache (>= 15 GiB; it measured ~16.6 GiB) and the context. Past the
/// checkpoint's trained 262,144 positions the 27B's text rotary table needs
/// YaRN, which its leg does not spell out: `model.rope_scaling` defaults to
/// `auto`, the factor `max_context / 262,144` (4 at 1,048,576). Flash-Next
/// resolves the same way over its 589,824: 2.25 (ADR 0057, ADR 0059).
/// `vram.headroom_bytes`'s 1536 MiB hardcoded
/// default (finding 2026-10-09-vram-headroom-wddm-paging) still holds for
/// Flash-Next, which never needed to trade it down. Flash-Next also pins its
/// calibration-hottest 2 GiB of experts in the expert cache
/// (`vram.pinned_expert_bytes`, the owner's call, ADR 0055): measured on the
/// card (finding 2026-10-18-pinned-hot-set-measured-on-the-5090), that gives
/// back 2.149 GB of the host pool's RAM for 0.1-0.2% of one-lane and
/// 0.2-1.1% of three-lane decode (two sessions), greedy text unchanged; `4G`
/// would give back 4.296 GB for 4.3% and 5.9%. Qwen4-35B-A3B's section sets it
/// to 0 and splits by the LRU's bytes instead (below), and the 27B passes it
/// over. Flash-Next prefills 8,192 tokens a
/// chunk (GitHub #489), as `make` always started it: each chunk streams its
/// experts once (finding 2026-10-07-flash-next-prefill-chunk-and-decode-share),
/// and the wider scratch costs the expert cache 1.03 GiB against 1,024
/// (1,100,985,088 bytes, planned on the card on 2026-11-06), so from the ~16.6
/// GiB measured at 1,024 it keeps ~15.6, above the 15 GiB asked for.
/// Where a budget offloads Qwen4-35B-A3B's experts, its expert cache splits by
/// the LRU's bytes (`vram.expert_lru_bytes`, GitHub #857), the values #855
/// replayed on its decode routing recorded on the RTX 5090 (finding
/// 2026-12-08-qwen4-35b-a3bs-expert-cache-split-replayed-on-its-recorded-routing):
/// on `rtx-16gb` and `rtx-12gb` no fixed part kept demand within 2% of an
/// all-LRU cache's, so 12 GiB, past every expert's 12.13 GB, fixes nothing;
/// on `rtx5090` and `rtx-24gb`, which offload only when something else holds
/// the card, 4 GiB, the finding's judgement. A card that holds every expert
/// ignores the split.
/// Every built-in profile holds Qwen4-35B-A3B's whole n-gram table in RAM where
/// the host has room for it (`ngram.hot_bytes: auto`, the owner's call): 11.5 GB
/// that a long prompt would otherwise wait for.
/// Qwen4-35B-A3B's values are measured on this card (`make bench-qwen4`, GitHub
/// #807): 8 lanes, its whole trained context, 2,048 tokens a chunk. Its MTP head
/// writes the recorded agent requests faster than the model's DFlash2 drafter
/// (GitHub #817), so it stays the drafter, at the default row budget (32 on
/// this card since GitHub #986, where a round past 8 rows takes its dense
/// matrices in one launch a product).
/// Since the head Qwen published at `c93e56b8` (GitHub #972) it drafts up to 7
/// tokens a round, a column and a chain step each costing 0.2 of a round
/// (`draft_column_cost`, `draft_step_cost`): at 0.2 it wrote code 752 tok/s,
/// JSON 748, conversation 487, prose 375 and the recorded agent requests 597
/// at temperature 0, where 2 drafts at the costs' defaults wrote 553, 544,
/// 450, 372 and 490, and at 0.25 two and four requests at once the same or
/// faster. At the defaults the window of 7 drafted past what is taken on prose
/// and conversation, and at 0.4 its chain stops at its first draft on code;
/// 0.25 wrote within 3% of 0.2 either way, and 0.2 stays further from the
/// rule's step near 0.3 (`docs/findings/2026-12-14-qwen4-35b-a3bs-updated-mtp-head-and-its-draft-length.md`).
/// GitHub #986 prices its rounds by their rows, a row 0.2 of a round of one row,
/// and a chain step at 0.073, the share its prototype measured and its
/// corrected chances were fitted at.
/// DFlash2, where named,
/// prices its rounds at those this build measured on the card (GitHub #890,
/// `draft_round_costs: rtx5090`); the head keeps its column cost. Under every
/// other profile, and here from five lanes, a DFlash2 named for Qwen4-35B-A3B
/// prices its columns at the same 0.2, at which it wrote no slower than at the
/// 0.075 measured for it before, on this card whole and held to 16 GB (GitHub
/// #973, `docs/findings/2026-12-15-qwen4-35b-a3bs-dflash2-at-the-mtp-heads-column-cost.md`).
/// Where every expert and one full sequence do not fit together, the context
/// pays (`vram.context_priority` 0, #861, ADR 0063): Qwen4-35B-A3B's
/// context goes down until its experts fit, so it runs at the speed of
/// experts that never leave the card, the owner's call; Flash-Next's experts
/// pay (100, the field's default, written out), since its context is the
/// floor the owner asked for and no context holds its experts here.
///
/// `rtxpro6000` is the RTX PRO 6000 Blackwell series (Workstation, Max-Q,
/// Server Edition: 96 GB each, sm_120, the 5090's architecture). Derived
/// first (2026-10-17), then measured on a Server Edition under Linux; the
/// numbers are in the finding 2026-10-18-rtxpro6000-profile-measured. The
/// measurement kept the derived choices and added one. Both families run at
/// 1,048,576 tokens of context, the 27B's whole hq-e8-2b attention envelope
/// (the plan holds it; no request that long was run): `auto` rope scaling
/// makes both models' tables YaRN at 4 over the 262,144 trained positions
/// (ADR 0057, ADR 0059). The 27B leaves its headroom at the hardcoded
/// default, since nothing has to be traded for vision any more, and drafts
/// with DFlash2 at 7 tokens, which beat 4 in every cell measured but one,
/// and prefills 2,048 tokens a chunk, as on the 5090 (GitHub #341).
/// Flash-Next runs 8 decode lanes, where its aggregate peaks: its expert
/// cache holds nearly every expert, so a lane costs its state and its share
/// of the KV pool. It drafts with its MTP head, 3 tokens a lane, which the
/// 5090 leaves off because decode there is bound by the experts it copies
/// over PCIe (finding 2026-10-07-flash-next-mtp-speculation-is-pcie-bound);
/// here MTP pays at one to four active lanes and with simulated agents at
/// four and eight. The row budget stays the default 8, where every wider
/// one lost on this card (finding 2026-10-18-verify-rows-on-the-rtx-pro-6000),
/// so 3 drafts at one or two lanes, 1 at three or four, none from five on. Its
/// n-gram hot rows are `auto`, the measured addition: the whole table in RAM
/// keeps the disk out of every decode round, and `auto` takes it wherever
/// the host plan leaves room, never refusing a start the 1 GiB default would
/// make. The VRAM plan sizes the rest, the KV pool among it.
///
/// Qwen4-35B-A3B runs on `rtxpro6000` (spec #842) at the context it was
/// trained to, 1,048,576 tokens, 8 decode lanes, its MTP head at 7 drafts and
/// costs of 0.2 as on the 5090 (GitHub #972; a chain step 0.073 since GitHub #986), a
/// 2,048-token prompt chunk as on the 5090, and its vision tower on the device
/// as every model's is there, and the context pays where its experts do not
/// fit beside it (`vram.context_priority` 0), Flash-Next's experts (100), as
/// on the 5090. Derived from the 5090's values; no card of the class has
/// measured them.
///
/// `rtx-16gb` is the 16 GB class (ADR 0063, ADR 0064; named `rtx50-16gb` until
/// GitHub #476, a name [`canonical`] still accepts): the RTX 5060 Ti 16 GB,
/// 5070 Ti and 5080, the RTX 50 cards `--profile auto` finds from 14 GiB up to
/// 20 GiB.
/// Derived, not measured: no 16 GB card exists in the project. It serves the 27B
/// (the 16 GB catalog entry) at the 262,144 positions it was trained on, with
/// DFlash2 at 7 tokens, as every other profile but `rtx5090` (to be tuned on
/// a real card: speculation yields less on a compute-poor card), and vision
/// on, explicit
/// (ADR 0063, ADR 0075): at a 4,096-token envelope, an item bound
/// of about 2,048 x 2,048 pixels, and residency `host`, written out so the
/// profile table shows it. The envelope is no larger because encoding an item
/// at that bound, with the ring, needs 302.4 MB of prefill scratch: the
/// default scratch is 395,898,880 bytes, and the smallest seen, at a
/// 65,536-token context and one lane (GitHub #360), is 303,619,584 bytes, so
/// it fits by about 1 MB. The tower sits in pinned host RAM and the pool is
/// host-mapped, so a load with no image in flight keeps the text-only KV pool
/// (7,956 pages at 1,024 and at 4,096, measured on the 5090 on a 16 GB budget).
/// A reporter's RTX 5060 Ti under Linux (GitHub #407, #360), with the tower
/// still in VRAM, read what the envelope costs: vision at the 32,768-token
/// default adapted the context to 65,536, and at 1,024 kept all 262,144.
/// `vram.qwen38.headroom_bytes` is the 5090's 1200M
/// until a real card says otherwise, and `prefill_chunk` stays at its 1,024: the
/// prefill scratch is sized by the chunk, and 2,048 would cost ~0.4 GB of
/// KV pool. The profile names no model: a start with no artifact resolves the
/// default id `qwen3.8-27b` through the catalog's class-aware alias to the 16 GB
/// entry. The 27B decodes two lanes, where eight would leave no room for its
/// context, and leaves the drafter's head to `auto`, the full head (ADR 0063).
/// Every one of these is a default the load adapts when the free memory it
/// finds cannot hold it: the head, then the context down to 65,536, then one
/// lane (ADR 0063). On a 16 GB RTX 40 card the routes it runs unset since
/// spec #503 add the dense prefill's 89 MB buffer and take less prefill
/// scratch: on the 5090 at a 16 GB budget less 1 GiB (2026-11-05) they left the
/// KV pool 6,656 tokens smaller, 386,048 against 392,704, and the context
/// loaded with nothing adapted. The 27B's solo width (GitHub #489) is pinned
/// to the chunk, the owner's call (2026-11-06): the KV pool before a wider
/// chunk. On that load, with an RTX 4080 as the card read, `auto` would keep
/// 2,048 (4,096 leaves less than the spare reservation past the context), its
/// pool 352,768 tokens against 386,048. Flash-Next's `prefill_chunk` 2,048 is
/// a placeholder no card of the class has measured (GitHub #526).
/// Qwen4-35B-A3B's drafter on this class is in the paragraph on `rtx-16gb`
/// and `rtx-12gb` below.
///
/// `rtx-12gb` is the 12 GB class (spec #630, ADR 0098): the RTX 5070, the
/// 12 GB RTX 4070 family, the RTX 3060 12 GB and the RTX 3080 Ti, the cards
/// `--profile auto` finds below 14 GiB. Derived: no 12 GB card exists in the
/// project, and the class is simulated on the RTX 5090 under a 12 GiB budget,
/// where the 12 GB artifact loads 131,072 tokens with nothing adapted (#635,
/// 2026-11-16); the first real card, an RTX 3060 12 GB under Linux with
/// nothing else on it, kept 131,072 too, its CUDA context 114 MB against the
/// RTX 5090's 452 MB (#639, 2026-11-17). It is sized for one user with a desktop on the card: one
/// decode lane, where a second costs about 0.87 GB; the
/// 27B's MTP head as the drafter, at the window #628 measured
/// ([`ignis_core::speculation::QWEN38_MTP_DEFAULT_DRAFT_TOKENS`], ADR 0095),
/// where every other class drafts with DFlash2, which holds about 0.7 GB more,
/// on this card the context; 131,072 tokens of context that adapt 16,384 at a
/// time (`model.adapt_context_step`, 65,536 elsewhere; the owner's call of
/// 2026-11-16), so a real card keeps all but less than one step of the context
/// its desktop leaves room for: by the plan's arithmetic 131,072 with nothing
/// else on the card, 81,920 beside a desktop of about 0.5 GB (65,536 at a
/// 32,768-token step) and 32,768 beside about 1 GB (ADR 0098); 512M of
/// `vram.qwen38.headroom_bytes`, a choice, since 1200M would leave no context;
/// a 512-token prefill chunk with the solo width pinned to it, the scratch
/// before the context; and vision on as `rtx-16gb` has it, in host memory at
/// a 4,096-token envelope. Each is a default the load adapts (ADR 0063)
/// and the operator overrides: two lanes, a 256-token chunk (with the solo
/// width named too) and DFlash2 stay selectable. It names no model, and no
/// Flash-Next value: Flash-Next on a small card is not this class's.
///
/// `rtx-24gb` is the 24 GB class (GitHub #480, spec #474): the RTX 3090 and
/// RTX 4090, the cards `--profile auto` finds from 20 GiB up to 28 GiB. It
/// takes the RTX 5090 profile's 27B values but its draft window:
/// `vram.qwen38.headroom_bytes` 1200M, a 2,048-token prefill chunk, DFlash2
/// at 7 tokens where the 5090 drafts 15 (GitHub #696: no 24 GB card has
/// measured a window past 7), vision on with residency `host` at the default
/// envelope, and the decode lanes (8) and the drafter's head at their
/// defaults. Like `rtx-16gb` it names no model: of the built-in 27B entries
/// none states the 24 GB class, the 32 GB ones stay above it and the 16 GB
/// ones fit it, so a start with no artifact resolves the default id
/// `qwen3.8-27b` through the catalog's class-aware alias to the 16 GB entry.
/// Its context is measured (2026-11-04) by the simulation `rtx-16gb`'s numbers
/// came from: the 16 GB entry on the RTX 5090 under a 24 GiB budget
/// (`--vram-budget-bytes 25769803776`), with the FP16 prompt band
/// (`--model-prefill-attention fp16`, the band a card below compute capability
/// 12.0 runs), hq-e8-2b KV and the 5090 profile's 27B values. 1,048,576 tokens
/// load with nothing adapted (`adapted: ""`), 8 decode lanes and a KV pool of
/// 18,735 pages (1,199,040 tokens); 1,048,640 is refused at the start by the
/// 27B's hq-e8-2b attention envelope, so the context is capped by that
/// envelope, as on `rtxpro6000`, not by memory. `auto` rope scaling makes the
/// 27B's table YaRN at 4 over its 262,144 trained positions (ADR 0057). The
/// pool's 150,464 tokens past the context (~1.39 GB) are what a real card's
/// desktop may take before the load adapts, as it adapts every value here
/// that the free memory it finds cannot hold (ADR 0063); the closing runs
/// on an RTX 3090 and an RTX 4090 confirm the context (spec #474). The 27B
/// also keeps [`RTX_24GB_RETAINED_DEVICE_SLOTS`] retained slots on the device
/// (GitHub #508), written in the text below by that constant's name, with
/// prompt reuse on; with them the same load keeps 17,946 pages (1,148,544
/// tokens), 99,968 past the context (~0.92 GB). On the routes a card below
/// compute capability 12.0 runs unset since spec #503 (the dense prefill and
/// its 89 MB buffer, the integer band and our GDN prefill, named on the 5090:
/// `--model-prefill-linear int8 --model-prefill-attention int8` and
/// `IGNIS_GDN_PREFILL=ours`, 2026-11-05) it still loads 1,048,576 tokens on 8
/// lanes with nothing adapted, the slots beside them, and keeps 17,809 pages
/// (1,139,776 tokens), 91,200 past the context (~0.84 GB). The 27B's solo
/// width (GitHub #489) is pinned to the 2,048-token chunk, the owner's call
/// (2026-11-06); on that simulation, with an RTX 3090 as the card read, `auto`
/// would keep 4,096 for 13,312 of those tokens (8,192 does not fit), which
/// #516's session can weigh on a real card. Flash-Next's `prefill_chunk` 4,096
/// is a placeholder no card of the class has measured (GitHub #526). No other
/// card ships a profile; a config file's `profiles:` defines one for any other
/// card.
///
/// Qwen4-35B-A3B runs on `rtx-24gb` (GitHub #862: its trellis file loads
/// here, its catalog entry stating the 12 GB class and no generation) at the
/// context it was trained to, 1,048,576 tokens, with every expert in VRAM,
/// and with the RTX 5090 profile's other Qwen4 values: 8 decode lanes, a
/// 2,048-token prompt chunk, its MTP head at 7 drafts and costs of 0.2 (a
/// chain step 0.073 since GitHub #986) at the
/// default row budget (GitHub #972; the 5090's measured DFlash2 round costs
/// are that card's alone), and vision
/// on in host RAM, which takes no VRAM. They are provisional, from the
/// plan's arithmetic under
/// [`RTX_24GB_SIMULATED_BUDGET_BYTES`] (`runtime`'s test of it): the lines a
/// load of those values planned on the RTX 5090 at that context (2026-12-07)
/// hold every expert and one full sequence from 23,052,916,344 bytes, and
/// under 24 GiB leave a KV pool of 27,354 pages (1,750,656 tokens), 702,080
/// tokens past the context (~2.72 GB): what a desktop and the default 1,536
/// MiB of headroom may take on a real card before its experts start
/// streaming from host RAM (priority 100 keeps the context, ADR 0063). An RTX
/// 3090 (24 GB) has run the trellis file with these values (2026-12-08): the
/// 1,048,576-token context with nothing adapted and every expert in VRAM
/// (docs/findings/2026-12-09-qwen4-35b-a3bs-trellis-and-nvfp4-files-on-an-rtx-5070-and-an-rtx-5080.md).
/// Owed: their measurement under that budget on the RTX 5090, by GitHub
/// #811's command, and a run on any other 24 GB card.
///
/// Qwen4-35B-A3B runs on `rtx-16gb` and `rtx-12gb` too (GitHub #863, its
/// catalog entry stating the 12 GB class and no generation), with part of
/// its experts in pinned host RAM: the context is the profile's whatever
/// the experts cost (`vram.context_priority` 100), 524,288 and 262,144
/// tokens, the expert cache's LRU past every expert (GitHub #855), vision on
/// in host RAM at the class's 4,096-token envelope, which takes no VRAM, and
/// 4 decode lanes: at one, three of four requests sent at once found every
/// lane in use, and a lane costs the cache about 80 MB. Each value was
/// tuned by GitHub #811's command on the RTX 5090 under the class's whole
/// memory ([`RTX_16GB_SIMULATED_BUDGET_BYTES`],
/// [`RTX_12GB_SIMULATED_BUDGET_BYTES`]; the CI build of 5acd2dd5,
/// 2026-12-08), recorded in
/// `docs/findings/2026-12-09-qwen4-35b-a3b-on-12-and-16-gb-budgets-on-the-rtx-5090.md`.
/// On both, the MTP head at 7 drafts, a row budget of 8 and costs of 0.2
/// (GitHub #972; a chain step 0.073 since GitHub #986), measured on a rented RTX 5070 Ti under the 16 GB class's
/// plan and a rented RTX 3060 12 GB under the 12 GB class's
/// (`docs/findings/2026-12-14-qwen4-35b-a3bs-updated-mtp-head-and-its-draft-length.md`):
/// against the 2 drafts, 5 rows and default costs before it, code 21% and 22%
/// faster alone, JSON 30% and 26%, conversation 7% and 9%, prose 0.5% and 3%,
/// and four requests at once 10% and 13%, where 2 drafts had written them
/// 7% and 5% slower than no drafting and 7 drafts 2% and 7% faster. 7
/// drafts on 5 rows wrote what 4 drafts write; 8 rows take about 50 MB of the
/// expert cache past 5, the KV pool the same. The drafter takes 0.5-0.6 GB of
/// the cache in all. On 16 GB: the offloaded KV pool's
/// default, and a 2,048-token chunk, since 4,096 wrote 2-7% slower alone and
/// 12% slower four at once for a first token 7-8% sooner; a prompt read alone
/// by the `auto` solo width, up to 16,384 tokens a span, each span within the
/// default wait bound of 2 s (GitHub #946, `model.prefill_solo_wait_ms`),
/// since against 4,096 a 65,536-token prompt's first token came in 3.86 s
/// against 5.51 s on the trellis file and 5.21 s against 12.64 s on the NVFP4
/// one, for a short request that arrives during the read waiting about 0.94 s
/// and 1.15 s for a 16,384-token span to end. On 12 GB: a KV
/// pool of one full sequence and a page a host
/// slot (262,656 tokens), since the default's second sequence took 0.92 GB
/// of cache and wrote 15% slower; a 4,096-token chunk alone or beside
/// others, which got the first token 14-38% sooner for 3-5% of writing, the
/// solo width named at it until a wider one's wait and loan are measured on
/// the class (GitHub #935, #946); and the 27B's 512 MiB of headroom.
///
/// `dgx-spark` is the DGX Spark and the other machines of its chip (GB10:
/// sm_121, 48 SMs, 128 GB of LPDDR5x the CPU and the GPU share; GitHub #965).
/// Its memory values follow from that one memory. 48 GiB of headroom, for
/// every model, is what the GPU's budget leaves to the host's side of a load
/// and to the system, since the VRAM plan and the host plan each count the
/// memory free at start as theirs: Flash-Next sizes it, whose whole n-gram
/// table (28.8 GB, `ngram.hot_bytes: auto`), other host lines and margin take
/// 36.4 GB. The context pays where the experts do not fit beside it
/// (`vram.context_priority` 0, Flash-Next's too), because an expert kept in
/// host RAM there takes its bytes twice and frees none, and the vision tower
/// is resident, its host copy being the same memory. The contexts are the
/// models' whole ones. The prefill chunks, the drafters and the lanes are
/// starting points: 2,048-token chunks, so that a lane waits less for a chunk
/// on 48 SMs, and the 96 GB profile's drafters (the owner's call of
/// 2026-12-13, until a Spark's numbers): Qwen4-35B-A3B's MTP head at 7 and
/// costs of 0.2 (GitHub #972; a chain step 0.073 since GitHub #986), which verifies the drafts that pay, and Flash-Next's at 3, whose head states no
/// chance to choose by. On a Spark only
/// Qwen4-35B-A3B's trellis file has run, at this chunk, context, drafter and
/// lanes (121 tokens a second on code, 2026-12-11). No built-in profile's
/// name is a card's alone: the class is what `auto` reads
/// ([`CardReading::class`]).
///
/// Every built-in profile turns vision on for the 27B, in its `qwen38`
/// section (GitHub #557, ADR 0087), and `rtx5090` for Qwen4-35B-A3B too, in
/// its own (GitHub #827): with every expert in VRAM its encode fits the prefill
/// scratch a 1,048,576-token context already holds, a 16,384-token item at
/// any prefill chunk, and under the `host` residency its tower and pool take
/// no VRAM, so its plan is a text load's line for line. Flash-Next takes
/// images only when the operator turns vision on, and then with the
/// profile's residency and envelope, which are every model's.
const BUILT_IN: &str = r#"{
    "rtx5090": {
        "vram": {
            "headroom_bytes": "1536M",
            "pinned_expert_bytes": "2G",
            "qwen38": { "headroom_bytes": "1200M" },
            "qwen38flashnext": { "context_priority": 100 },
            "qwen435ba3b": { "pinned_expert_bytes": 0, "expert_lru_bytes": "4G", "context_priority": 0 }
        },
        "model": {
            "qwen38": { "max_context": 1048576, "prefill_chunk": 2048 },
            "qwen38flashnext": { "max_context": 589824, "prefill_chunk": 8192 },
            "qwen435ba3b": { "max_context": 1048576, "prefill_chunk": 2048 }
        },
        "vision": { "residency": "host", "qwen38": { "enabled": true }, "qwen435ba3b": { "enabled": true } },
        "ngram": { "qwen435ba3b": { "hot_bytes": "auto" } },
        "spec": {
            "qwen38": { "backend": "dflash2", "draft_tokens": 15, "shape_policy": "mixed" },
            "qwen38flashnext": { "decode_lanes": 3 },
            "qwen435ba3b": { "backend": "mtp", "draft_tokens": 7, "decode_lanes": 8, "draft_column_cost": 0.2, "draft_step_cost": 0.073, "draft_round_costs": "rtx5090" }
        }
    },
    "rtxpro6000": {
        "vram": {
            "qwen38flashnext": { "context_priority": 100 },
            "qwen435ba3b": { "context_priority": 0 }
        },
        "model": {
            "qwen38": { "max_context": 1048576, "prefill_chunk": 2048 },
            "qwen38flashnext": { "max_context": 1048576, "prefill_chunk": 8192 },
            "qwen435ba3b": { "max_context": 1048576, "prefill_chunk": 2048 }
        },
        "vision": { "residency": "device", "qwen38": { "enabled": true }, "qwen435ba3b": { "enabled": true } },
        "spec": {
            "qwen38": { "backend": "dflash2", "draft_tokens": 7 },
            "qwen38flashnext": { "backend": "mtp", "draft_tokens": 3, "decode_lanes": 8 },
            "qwen435ba3b": { "backend": "mtp", "draft_tokens": 7, "decode_lanes": 8, "draft_column_cost": 0.2, "draft_step_cost": 0.073 }
        },
        "ngram": { "hot_bytes": "auto" }
    },
    "dgx-spark": {
        "vram": {
            "headroom_bytes": "48G",
            "qwen38flashnext": { "context_priority": 0 },
            "qwen435ba3b": { "context_priority": 0 }
        },
        "model": {
            "qwen38": { "max_context": 1048576, "prefill_chunk": 2048 },
            "qwen38flashnext": { "max_context": 1048576, "prefill_chunk": 2048 },
            "qwen435ba3b": { "max_context": 1048576, "prefill_chunk": 2048 }
        },
        "vision": { "residency": "device", "qwen38": { "enabled": true }, "qwen435ba3b": { "enabled": true } },
        "spec": {
            "qwen38": { "backend": "dflash2", "draft_tokens": 7 },
            "qwen38flashnext": { "backend": "mtp", "draft_tokens": 3, "decode_lanes": 8 },
            "qwen435ba3b": { "backend": "mtp", "draft_tokens": 7, "decode_lanes": 8, "draft_column_cost": 0.2, "draft_step_cost": 0.073 }
        },
        "ngram": { "hot_bytes": "auto" }
    },
    "rtx-16gb": {
        "vram": {
            "qwen38": { "headroom_bytes": "1200M" },
            "qwen435ba3b": { "expert_lru_bytes": "12G", "context_priority": 100 }
        },
        "model": {
            "qwen38": { "max_context": 262144, "prefill_chunk_solo": 1024 },
            "qwen38flashnext": { "prefill_chunk": 2048 },
            "qwen435ba3b": { "max_context": 524288, "prefill_chunk": 2048 }
        },
        "vision": { "max_tokens": 4096, "residency": "host", "qwen38": { "enabled": true }, "qwen435ba3b": { "enabled": true } },
        "ngram": { "qwen435ba3b": { "hot_bytes": "auto" } },
        "spec": {
            "qwen38": { "backend": "dflash2", "draft_tokens": 7, "decode_lanes": 2, "draft_head": "auto" },
            "qwen435ba3b": { "backend": "mtp", "draft_tokens": 7, "draft_rows": 8, "decode_lanes": 4, "draft_column_cost": 0.2, "draft_step_cost": 0.073 }
        }
    },
    "rtx-12gb": {
        "vram": {
            "qwen38": { "headroom_bytes": "512M" },
            "qwen435ba3b": { "headroom_bytes": "512M", "kv_pool_bytes": "262656tok", "expert_lru_bytes": "12G", "context_priority": 100 }
        },
        "model": {
            "adapt_context_step": 16384,
            "qwen38": { "max_context": 131072, "prefill_chunk": 512, "prefill_chunk_solo": 512 },
            "qwen435ba3b": { "max_context": 262144, "prefill_chunk": 4096, "prefill_chunk_solo": 4096 }
        },
        "vision": { "max_tokens": 4096, "residency": "host", "qwen38": { "enabled": true }, "qwen435ba3b": { "enabled": true } },
        "ngram": { "qwen435ba3b": { "hot_bytes": "auto" } },
        "spec": {
            "qwen38": { "backend": "mtp", "draft_tokens": QWEN38_MTP_DEFAULT_DRAFT_TOKENS, "decode_lanes": 1 },
            "qwen435ba3b": { "backend": "mtp", "draft_tokens": 7, "draft_rows": 8, "decode_lanes": 4, "draft_column_cost": 0.2, "draft_step_cost": 0.073 }
        }
    },
    "rtx-24gb": {
        "vram": {
            "qwen38": { "headroom_bytes": "1200M" },
            "qwen435ba3b": { "expert_lru_bytes": "4G" }
        },
        "model": {
            "qwen38": { "max_context": 1048576, "prefill_chunk": 2048, "prefill_chunk_solo": 2048 },
            "qwen38flashnext": { "prefill_chunk": 4096 },
            "qwen435ba3b": { "max_context": 1048576, "prefill_chunk": 2048 }
        },
        "reuse": {
            "qwen38": { "retained_device": RTX_24GB_RETAINED_DEVICE_SLOTS }
        },
        "vision": { "residency": "host", "qwen38": { "enabled": true }, "qwen435ba3b": { "enabled": true } },
        "ngram": { "qwen435ba3b": { "hot_bytes": "auto" } },
        "spec": {
            "qwen38": { "backend": "dflash2", "draft_tokens": 7 },
            "qwen435ba3b": { "backend": "mtp", "draft_tokens": 7, "decode_lanes": 8, "draft_column_cost": 0.2, "draft_step_cost": 0.073 }
        }
    }
}"#;

/// A **card class** (ADR 0063, ADR 0064, `GLOSSARY.md`): the cards one
/// built-in profile serves, named by their memory, and the smallest a
/// catalog entry loads on. Ordered by size, so `entry > card` reads "the
/// entry needs a larger card than this one".
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CardClass {
    Gb12,
    Gb16,
    Gb24,
    Gb32,
    Gb96,
    /// Of memory the CPU shares, alone: the DGX Spark.
    Gb128,
}

/// The total memories each [`CardClass`] covers (spec 27b-16gb/04, spec #474,
/// spec #630), as NVML reports a card's total: below 14 GiB is the 12 GB class
/// (a 12 GB card reports ~11.9 GiB; no lower bound, so a 10 or 11 GB card is
/// read as the class and refused by its VRAM plan), from 14 GiB up to, but not
/// including, 20 GiB the 16 GB class (a 16 GB card reports ~15.9 GiB), from 20
/// GiB up to, but not including, 28 GiB the 24 GB one (the RTX 3090 and RTX
/// 4090, 24 GiB), 28-40 GiB the 32 GB one (the 5090 ~31.8 GiB), 88-104 GiB the
/// 96 GB one (the RTX PRO 6000 ~95.6 GiB). 112-144 GiB is the 128 GB one, only
/// where the CPU shares the memory (the DGX Spark, ~120 GiB of the system's
/// total, GitHub #965): a card of that size with a memory of its own is no
/// class. Any other total is none either: `--profile auto` refuses it, naming
/// `--profile`.
pub const CARD_CLASS_12GB_BELOW_BYTES: u64 = 14 << 30;
pub const CARD_CLASS_16GB_BELOW_BYTES: u64 = 20 << 30;
pub const CARD_CLASS_24GB_BYTES: std::ops::Range<u64> = CARD_CLASS_16GB_BELOW_BYTES..*CARD_CLASS_32GB_BYTES.start();
pub const CARD_CLASS_32GB_BYTES: std::ops::RangeInclusive<u64> = (28 << 30)..=(40 << 30);
pub const CARD_CLASS_96GB_BYTES: std::ops::RangeInclusive<u64> = (88 << 30)..=(104 << 30);
pub const CARD_CLASS_128GB_BYTES: std::ops::RangeInclusive<u64> = (112 << 30)..=(144 << 30);

impl CardClass {
    /// Every class, smallest first.
    pub const ALL: [CardClass; 6] = [Self::Gb12, Self::Gb16, Self::Gb24, Self::Gb32, Self::Gb96, Self::Gb128];

    /// The class a card of `total_bytes` of its own memory belongs to, by
    /// the boundaries above; `None` for a total between or past them. Never
    /// the 128 GB one, whose memory is the CPU's too ([`CardReading::class`]).
    pub fn of_total(total_bytes: u64) -> Option<Self> {
        if total_bytes < CARD_CLASS_12GB_BELOW_BYTES {
            Some(Self::Gb12)
        } else if total_bytes < CARD_CLASS_16GB_BELOW_BYTES {
            Some(Self::Gb16)
        } else if CARD_CLASS_24GB_BYTES.contains(&total_bytes) {
            Some(Self::Gb24)
        } else if CARD_CLASS_32GB_BYTES.contains(&total_bytes) {
            Some(Self::Gb32)
        } else if CARD_CLASS_96GB_BYTES.contains(&total_bytes) {
            Some(Self::Gb96)
        } else {
            None
        }
    }

    /// The total memories the class covers, spelled from the `CARD_CLASS_*`
    /// constants: "below 14 GiB", "from 14 to under 20 GiB", "from 20 to
    /// under 28 GiB", "from 28 to 40 GiB", "from 88 to 104 GiB", "from 112 to
    /// 144 GiB shared with the CPU".
    pub fn totals(self) -> String {
        let gib = |bytes: u64| bytes >> 30;
        match self {
            Self::Gb12 => format!("below {} GiB", gib(CARD_CLASS_12GB_BELOW_BYTES)),
            Self::Gb16 => format!("from {} to under {} GiB", gib(CARD_CLASS_12GB_BELOW_BYTES), gib(CARD_CLASS_16GB_BELOW_BYTES)),
            Self::Gb24 => format!("from {} to under {} GiB", gib(CARD_CLASS_24GB_BYTES.start), gib(CARD_CLASS_24GB_BYTES.end)),
            Self::Gb32 => format!("from {} to {} GiB", gib(*CARD_CLASS_32GB_BYTES.start()), gib(*CARD_CLASS_32GB_BYTES.end())),
            Self::Gb96 => format!("from {} to {} GiB", gib(*CARD_CLASS_96GB_BYTES.start()), gib(*CARD_CLASS_96GB_BYTES.end())),
            Self::Gb128 => format!("from {} to {} GiB shared with the CPU", gib(*CARD_CLASS_128GB_BYTES.start()), gib(*CARD_CLASS_128GB_BYTES.end())),
        }
    }

    /// The class's size in GB, as a catalog entry spells it (`card_class: 16`).
    pub fn gb(self) -> u32 {
        match self {
            Self::Gb12 => 12,
            Self::Gb16 => 16,
            Self::Gb24 => 24,
            Self::Gb32 => 32,
            Self::Gb96 => 96,
            Self::Gb128 => 128,
        }
    }

    /// The class a catalog entry's `card_class` names; `None` for any other
    /// number.
    pub fn from_gb(gb: u32) -> Option<Self> {
        Self::ALL.into_iter().find(|class| class.gb() == gb)
    }

    /// The built-in profile `--profile auto` picks for a card of this class.
    pub fn profile(self) -> &'static str {
        match self {
            Self::Gb12 => "rtx-12gb",
            Self::Gb16 => "rtx-16gb",
            Self::Gb24 => "rtx-24gb",
            Self::Gb32 => "rtx5090",
            Self::Gb96 => "rtxpro6000",
            Self::Gb128 => "dgx-spark",
        }
    }
}

impl std::fmt::Display for CardClass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} GB", self.gb())
    }
}

/// The 16 GB profile's name before GitHub #476: still accepted everywhere a
/// profile is named, permanently and without a warning.
pub const LEGACY_16GB_PROFILE: &str = "rtx50-16gb";

/// The name a profile is known by: [`LEGACY_16GB_PROFILE`] is `rtx-16gb`,
/// every other name is itself. `--profile`, `IGNIS_PROFILE`, a file's
/// `profile:` and the keys of its `profiles:` all go through it.
pub fn canonical(name: &str) -> &str {
    if name == LEGACY_16GB_PROFILE {
        CardClass::Gb16.profile()
    } else {
        name
    }
}

/// The device retained slots `rtx-24gb` gives the 27B (GitHub #508, spec
/// #503): its prompt checkpoints and prefix images are then copied device to
/// device, off the PCIe path a host slot's capture and claim take. A slot is a
/// lane's state and its hq-e8-2b residual window, ~232 MB at the profile's
/// shape, and the KV pool pays for it: the profile's context is capped by the
/// 27B's attention envelope, not by memory, and #474's 24 GiB load left 150,464
/// tokens (~1.39 GB) of pool past it. Measured on the RTX 5090 (2026-11-05,
/// `trellis_16g_gpu`'s 24 GiB test, #474's flags): with two slots the 16 GB
/// entry still loads at 1,048,576 tokens on 8 lanes with nothing adapted, the
/// slots a 393,760,768-byte line, the pool 17,946 pages (1,148,544 tokens),
/// 99,968 past the context. Were the context to drop, the value is 1. The
/// 16 GB profiles keep none: their context is set by memory.
pub const RTX_24GB_RETAINED_DEVICE_SLOTS: u32 = 2;

/// The 24 GB class simulated on the RTX 5090 (spec #474, GitHub #862): an
/// explicit VRAM budget of 24 GiB, `--vram-budget-bytes 25769803776`, an RTX
/// 3090's or RTX 4090's whole memory, the CUDA context included. The 27B's
/// `rtx-24gb` context was measured under it (2026-11-04), and Qwen4-35B-A3B's
/// section is planned under it.
pub const RTX_24GB_SIMULATED_BUDGET_BYTES: u64 = 24 << 30;

/// The 16 GB class simulated on the RTX 5090 for Qwen4-35B-A3B (GitHub
/// #863): an explicit VRAM budget of the class's whole memory, 16 GiB,
/// `--vram-budget-bytes 17179869184`, as the 24 GB class's
/// ([`RTX_24GB_SIMULATED_BUDGET_BYTES`]). A real card's budget is less: its
/// free memory at start, less the headroom.
pub const RTX_16GB_SIMULATED_BUDGET_BYTES: u64 = 16 << 30;

/// The 12 GB class simulated on the RTX 5090 for Qwen4-35B-A3B (GitHub
/// #863): 12 GiB, `--vram-budget-bytes 12884901888`, as the 16 GB class's
/// ([`RTX_16GB_SIMULATED_BUDGET_BYTES`]).
pub const RTX_12GB_SIMULATED_BUDGET_BYTES: u64 = 12 << 30;

/// Every built-in profile, by name: [`BUILT_IN`], its constants' names
/// replaced by their values.
pub fn built_in() -> BTreeMap<String, Layer> {
    let profiles = BUILT_IN
        .replace("RTX_24GB_RETAINED_DEVICE_SLOTS", &RTX_24GB_RETAINED_DEVICE_SLOTS.to_string())
        .replace("QWEN38_MTP_DEFAULT_DRAFT_TOKENS", &ignis_core::speculation::QWEN38_MTP_DEFAULT_DRAFT_TOKENS.to_string());
    let value = serde_json::from_str(&format!(r#"{{"profiles": {profiles}}}"#)).expect("the built-in profiles are JSON");
    read_document(&value, "the built-in profiles").expect("the built-in profiles name only declared fields").profiles
}

/// The profile called `name`: the config file's own first (an operator may
/// redefine a built-in one for their card), then the built-in ones.
pub fn lookup(name: &str, from_file: &BTreeMap<String, Layer>) -> Result<Layer, ConfigError> {
    let name = canonical(name);
    if let Some(layer) = from_file.get(name) {
        return Ok(layer.clone());
    }
    let built_in = built_in();
    built_in.get(name).cloned().ok_or_else(|| {
        let mut known: Vec<&str> = built_in.keys().map(String::as_str).collect();
        known.extend(from_file.keys().map(String::as_str));
        known.sort_unstable();
        known.dedup();
        ConfigError(format!("no profile `{name}` (the profiles are {})", known.join(", ")))
    })
}

/// The cards the CPU tests inject (spec #474), as the start reads them:
/// by total memory, name and compute capability, under the release's build
/// (`86;120a`), whose kernels run on every GPU generation. The integration
/// tests have their own copy, `tests/support/card.rs`.
#[cfg(test)]
pub(crate) mod testing {
    use super::{CardClass, CardReading, RTX_5090_TOTAL_BYTES};
    use crate::config::arch::{BuiltArchitectures, ComputeCapability};

    /// A card of `total` bytes named `name`, of compute capability
    /// `major.minor`.
    pub(crate) fn reading(total: u64, name: &str, major: u32, minor: u32) -> CardReading {
        CardReading {
            total,
            unified_memory: false,
            name: name.to_owned(),
            capability: ComputeCapability::new(major, minor),
            built_for: BuiltArchitectures::parse("86;120a").expect("the release's list parses"),
        }
    }

    /// A DGX Spark as a start reads it (GitHub #965): the system's total, of
    /// memory the CPU shares, compute capability 12.1, under a build whose
    /// kernels were compiled for `121a`.
    pub(crate) fn dgx_spark() -> CardReading {
        CardReading {
            total: 125_513_988 * 1024,
            unified_memory: true,
            name: "NVIDIA GB10".to_owned(),
            capability: ComputeCapability::new(12, 1),
            built_for: BuiltArchitectures::parse("121a").expect("the Spark build's list parses"),
        }
    }

    /// A Blackwell card (compute capability 12.0) of `class`: the card the
    /// class rule's tests are written for, whose generation every entry fits.
    /// The 128 GB one's memory is the CPU's too, which its class is.
    pub(crate) fn on(class: CardClass) -> CardReading {
        CardReading {
            unified_memory: class == CardClass::Gb128,
            ..reading(u64::from(class.gb()) << 30, "NVIDIA RTX (Blackwell)", 12, 0)
        }
    }

    /// The cards spec #474 is written for, by total memory and compute
    /// capability: an RTX 3090 (Ampere) and an RTX 4090 (Ada), both 24 GiB.
    pub(crate) fn rtx_3090() -> CardReading {
        reading(24 << 30, "NVIDIA GeForce RTX 3090", 8, 6)
    }

    pub(crate) fn rtx_4090() -> CardReading {
        reading(24 << 30, "NVIDIA GeForce RTX 4090", 8, 9)
    }

    /// A 12 GB card of each generation (spec #630, ADR 0098), 12 GiB each:
    /// an RTX 50 (Blackwell), an RTX 3060 (Ampere) and an RTX 4070 (Ada).
    pub(crate) fn twelve_gb_cards() -> [CardReading; 3] {
        [on(CardClass::Gb12), reading(12 << 30, "NVIDIA GeForce RTX 3060", 8, 6), reading(12 << 30, "NVIDIA GeForce RTX 4070", 8, 9)]
    }

    /// An RTX 5090, at the total NVML reports for it.
    pub(crate) fn rtx_5090() -> CardReading {
        reading(RTX_5090_TOTAL_BYTES, "NVIDIA GeForce RTX 5090", 12, 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::schema::field;

    #[test]
    fn the_default_profile_carries_the_rtx5090s_measured_numbers() {
        use ignis_core::compute::ModelFamily;

        let profiles = built_in();
        let rtx5090 = &profiles["rtx5090"];
        let headroom = field("vram", "headroom_bytes").unwrap();
        // Flash-Next never traded headroom down: the hardcoded default still
        // holds for it, and as the group's general (unscoped) value.
        assert_eq!((headroom.default)(), serde_json::Value::String("1536M".into()));
        assert_eq!(rtx5090.get(headroom, None).unwrap().raw, "1536M");
        assert!(rtx5090.get(headroom, Some(ModelFamily::FlashNext)).is_none(), "no override; it resolves to the general value");
        // The 27B traded it down to fit vision plus its own context.
        assert_eq!(rtx5090.get(headroom, Some(ModelFamily::Qwen38_27b)).unwrap().raw, "1200M");

        let max_context = field("model", "max_context").unwrap();
        assert_eq!(rtx5090.get(max_context, Some(ModelFamily::Qwen38_27b)).unwrap().raw, "1048576");
        // GitHub #778: the most visible keys the 27B's attention serves over hq-e8-2b.
        assert_eq!(ignis_core::kv_format::GQA_MAX_VISIBLE_KEYS.to_string(), "1048576", "the 27B's context is its envelope's");
        assert_eq!(rtx5090.get(max_context, Some(ModelFamily::FlashNext)).unwrap().raw, "589824");

        let rope = field("model", "rope_scaling").unwrap();
        assert!(rtx5090.get(rope, None).is_none(), "unset: `auto` follows the 27B's own context");

        // GitHub #557, #827: vision on for the 27B and Qwen4-35B-A3B, its
        // residency every model's.
        let vision = field("vision", "enabled").unwrap();
        assert_eq!(rtx5090.get(vision, Some(ModelFamily::Qwen38_27b)).unwrap().raw, "true");
        assert_eq!(rtx5090.get(vision, Some(ModelFamily::Qwen4_35bA3b)).unwrap().raw, "true");
        assert!(rtx5090.get(vision, None).is_none(), "Flash-Next keeps vision off here");
        assert!(rtx5090.get(vision, Some(ModelFamily::FlashNext)).is_none(), "Flash-Next keeps vision off here");
        let residency = field("vision", "residency").unwrap();
        assert_eq!(rtx5090.get(residency, None).unwrap().raw, "host", "ADR 0075: the 5090 stages the tower");

        let backend = field("spec", "backend").unwrap();
        assert_eq!(rtx5090.get(backend, Some(ModelFamily::Qwen38_27b)).unwrap().raw, "dflash2");
        assert!(rtx5090.get(backend, Some(ModelFamily::FlashNext)).is_none(), "Flash-Next keeps speculation off here");
        // GitHub #696: the served gate of spec #684 passed on this card, so the
        // 27B drafts up to 15 tokens a round here, and a start resolves it so.
        let draft = field("spec", "draft_tokens").unwrap();
        assert_eq!(rtx5090.get(draft, Some(ModelFamily::Qwen38_27b)).unwrap().raw, "15");
        assert!(rtx5090.get(draft, Some(ModelFamily::FlashNext)).is_none() && rtx5090.get(draft, None).is_none());
        // GitHub #722: after spec #711's served gate on this card the owner
        // made `mixed` its default, so the 27B's rounds take their shapes
        // under it here.
        let policy = field("spec", "shape_policy").unwrap();
        assert_eq!(rtx5090.get(policy, Some(ModelFamily::Qwen38_27b)).unwrap().raw, "mixed");
        assert!(rtx5090.get(policy, Some(ModelFamily::FlashNext)).is_none() && rtx5090.get(policy, None).is_none());
        {
            use super::super::source::{resolve_settings, Fit, Sources};
            let sources = Sources { profile: rtx5090.clone(), ..Sources::default() };
            let spec = resolve_settings(&sources, Some(ModelFamily::Qwen38_27b), Fit::Start).unwrap().settings.spec;
            let backend = Some(super::super::SpecChoice::Backend(ignis_core::SpeculativeBackend::Dflash2));
            assert_eq!((spec.backend, spec.draft_tokens, spec.shape_policy), (backend, Some(15), ignis_core::ShapePolicy::Mixed));
        }

        // GitHub #336: both models take the lanes, so the profile scopes
        // Flash-Next's 3 to its own section; the 27B keeps its own 8.
        let lanes = field("spec", "decode_lanes").unwrap();
        assert_eq!(rtx5090.get(lanes, Some(ModelFamily::FlashNext)).unwrap().raw, "3");
        assert!(rtx5090.get(lanes, None).is_none() && rtx5090.get(lanes, Some(ModelFamily::Qwen38_27b)).is_none());

        // Flash-Next pins its calibration-hottest 2 GiB of experts (the
        // owner's call, ADR 0055): the field's own default stays 0, and the
        // field is Flash-Next-only, so the 27B passes it over.
        let pinned = field("vram", "pinned_expert_bytes").unwrap();
        assert_eq!((pinned.default)(), serde_json::Value::from(0));
        assert_eq!(rtx5090.get(pinned, None).unwrap().raw, "2G");
        assert!(profiles["rtxpro6000"].get(pinned, None).is_none(), "a device-only load keeps no expert in RAM");
    }

    /// The 27B started under `rtx5090` takes the profile's Flash-Next-only
    /// pin as a default it passes over, and Flash-Next takes 2 GiB.
    #[test]
    fn under_the_rtx5090_profile_only_flash_next_pins_experts() {
        use super::super::source::{resolve_settings, Fit, Sources};
        use ignis_core::compute::ModelFamily;

        let sources = Sources { profile: built_in()["rtx5090"].clone(), ..Sources::default() };
        let qwen = resolve_settings(&sources, Some(ModelFamily::Qwen38_27b), Fit::Start).unwrap();
        assert_eq!(qwen.settings.vram.pinned_expert_bytes, 0);
        assert!(qwen.dropped.is_empty(), "passed over, not dropped: {:?}", qwen.dropped);
        let flash = resolve_settings(&sources, Some(ModelFamily::FlashNext), Fit::Start).unwrap();
        assert_eq!(flash.settings.vram.pinned_expert_bytes, 2 << 30);
    }

    /// #861: under `rtx5090` and `rtxpro6000` Qwen4-35B-A3B's context pays
    /// where its experts do not fit beside it (`vram.context_priority` 0),
    /// Flash-Next's experts do (100); the field's own default is 100, so a
    /// start with no profile, or under one that names no priority, lowers
    /// nothing. The 27B, which takes no priority, passes it over.
    #[test]
    fn the_32_and_96_gb_profiles_let_qwen4s_context_pay_and_flash_nexts_experts() {
        use super::super::source::{resolve_settings, Fit, Sources};
        use ignis_core::compute::ModelFamily;

        let priority = field("vram", "context_priority").unwrap();
        assert_eq!((priority.default)(), serde_json::Value::from(100));
        let resolved = |profile: &str, family| {
            let sources = Sources { profile: built_in().get(profile).cloned().unwrap_or_default(), ..Sources::default() };
            let resolution = resolve_settings(&sources, Some(family), Fit::Start).unwrap();
            assert!(resolution.dropped.is_empty(), "{profile} {family:?}: {:?}", resolution.dropped);
            resolution.settings.vram.context_priority
        };
        for profile in ["rtx5090", "rtxpro6000"] {
            assert_eq!(resolved(profile, ModelFamily::Qwen4_35bA3b), 0, "{profile}");
            assert_eq!(resolved(profile, ModelFamily::FlashNext), 100, "{profile}");
            assert_eq!(resolved(profile, ModelFamily::Qwen38_27b), 100, "{profile}");
        }
        for profile in ["rtx-12gb", "rtx-16gb", "rtx-24gb", "no profile"] {
            assert_eq!(resolved(profile, ModelFamily::Qwen4_35bA3b), 100, "{profile}");
            assert_eq!(resolved(profile, ModelFamily::FlashNext), 100, "{profile}");
        }
    }

    /// GitHub #858: the expert staging ring shrinks with the fixed part, and
    /// an image's encode takes the prefill scratch and the ring; the item
    /// bound grows with either (`ignis_vision_encode_placement`), so a
    /// smaller ring lowers it only where the scratch alone does not hold the
    /// image, and makes it 0 only where the scratch alone holds none. Every
    /// built-in profile, and no profile, starts each expert model, vision on
    /// as the profile gives it or as an operator turns it on, where the
    /// scratch alone was measured to hold an image: Flash-Next at a chunk of
    /// 1,024 tokens or more (5,320 under `host`, 6,543 under `device`; 16,384
    /// at 8,192:
    /// `docs/findings/2026-11-10-flash-next-images-checked-without-the-bf16-checkpoint.md`),
    /// Qwen4-35B-A3B at a chunk of 1,024 or more and a context of 40,960 or
    /// more (1,690 under `host`; 10,652 at 262,144 and 2,048:
    /// `docs/findings/2026-12-05-qwen4-35b-a3b-reads-images.md`). A context
    /// that pays (`vram.context_priority` below 100) is lowered a step at a
    /// time, never below one step (`model.adapt_context_step`), so that step
    /// is the context such a load can run at the least, with a ring where
    /// even it leaves experts off the card. The 27B has no expert cache.
    #[test]
    fn every_built_in_profile_starts_an_expert_model_where_its_prefill_scratch_alone_holds_an_image() {
        use super::super::source::{resolve_settings, Fit, Sources};
        use ignis_core::compute::ModelFamily;

        for profile in ["rtx5090", "rtxpro6000", "dgx-spark", "rtx-24gb", "rtx-16gb", "rtx-12gb", "no profile"] {
            let sources = Sources { profile: built_in().get(profile).cloned().unwrap_or_default(), ..Sources::default() };
            for (family, measured_context) in [(ModelFamily::FlashNext, None), (ModelFamily::Qwen4_35bA3b, Some(40_960))] {
                let settings = resolve_settings(&sources, Some(family), Fit::Start).unwrap().settings;
                let (chunk, context) = (settings.model.prefill_chunk, settings.model.max_context);
                assert!(chunk >= 1_024, "{profile} {family:?}: a {chunk}-token chunk, below the measured 1,024");
                let least = match settings.vram.context_priority {
                    100 => context,
                    _ => context.min(settings.model.adapt_context_step),
                };
                if let Some(measured) = measured_context {
                    assert!(least >= measured, "{profile} {family:?}: a {least}-token context at the least, below the measured {measured}");
                }
            }
        }
    }

    /// GitHub #336: the decode lanes are both models' field, so a profile
    /// value written for one model is scoped to it -- the 27B started under
    /// either built-in profile keeps its own 8, not Flash-Next's 3.
    #[test]
    fn under_the_built_in_profiles_each_model_keeps_its_own_decode_lanes() {
        use super::super::source::{resolve_settings, Fit, Sources};
        use ignis_core::compute::ModelFamily;

        for (profile, flash_next_lanes) in [("rtx5090", 3), ("rtxpro6000", 8)] {
            let sources = Sources { profile: built_in()[profile].clone(), ..Sources::default() };
            let qwen = resolve_settings(&sources, Some(ModelFamily::Qwen38_27b), Fit::Start).unwrap();
            assert_eq!(qwen.settings.spec.decode_lanes, None, "{profile}: the 27B's default");
            let flash = resolve_settings(&sources, Some(ModelFamily::FlashNext), Fit::Start).unwrap();
            assert_eq!(flash.settings.spec.decode_lanes, Some(flash_next_lanes), "{profile}");
            let general = resolve_settings(&sources, None, Fit::Start).unwrap();
            assert_eq!(general.settings.spec.decode_lanes, None, "{profile}: nothing general");
        }
    }

    /// GitHub #341: the 27B prefills 2,048 tokens a chunk under the built-in
    /// profiles that set one, free there because vision's encoder sizes the
    /// arena; a start without a profile keeps the hardcoded width. GitHub
    /// #489: Flash-Next prefills 8,192 under the two that give it a section,
    /// as `make` always started it, since each of its chunks streams its
    /// experts once.
    #[test]
    fn under_the_built_in_profiles_the_27b_prefills_2048_tokens_a_chunk() {
        use super::super::source::{resolve_settings, Fit, Sources};
        use crate::config::DEFAULT_PREFILL_CHUNK;
        use ignis_core::compute::ModelFamily;

        let sources = Sources { profile: built_in()["rtx5090"].clone(), ..Sources::default() };
        let qwen = resolve_settings(&sources, Some(ModelFamily::Qwen38_27b), Fit::Start).unwrap();
        assert_eq!(qwen.settings.model.prefill_chunk, 2048);
        let flash = resolve_settings(&sources, Some(ModelFamily::FlashNext), Fit::Start).unwrap();
        assert_eq!(flash.settings.model.prefill_chunk, 8192);
        let bare = resolve_settings(&Sources::default(), Some(ModelFamily::Qwen38_27b), Fit::Start).unwrap();
        assert_eq!(bare.settings.model.prefill_chunk, DEFAULT_PREFILL_CHUNK);
        let pro = Sources { profile: built_in()["rtxpro6000"].clone(), ..Sources::default() };
        assert_eq!(resolve_settings(&pro, Some(ModelFamily::Qwen38_27b), Fit::Start).unwrap().settings.model.prefill_chunk, 2048);
        assert_eq!(resolve_settings(&pro, Some(ModelFamily::FlashNext), Fit::Start).unwrap().settings.model.prefill_chunk, 8192);
        let rtx24 = Sources { profile: built_in()["rtx-24gb"].clone(), ..Sources::default() };
        assert_eq!(resolve_settings(&rtx24, Some(ModelFamily::Qwen38_27b), Fit::Start).unwrap().settings.model.prefill_chunk, 2048, "the 5090's");
        let small = Sources { profile: built_in()["rtx-16gb"].clone(), ..Sources::default() };
        // GitHub #489: Flash-Next's chunk on the 24 and 16 GB classes, values
        // no card of theirs has measured yet (GitHub #526).
        for (profile, chunk) in [(&rtx24, 4096), (&small, 2048)] {
            let flash = resolve_settings(profile, Some(ModelFamily::FlashNext), Fit::Start).unwrap();
            assert_eq!(flash.settings.model.prefill_chunk, chunk);
        }
    }

    /// `auto` rope scaling under each profile, as a load of each model
    /// resolves it: each model's factor is its own context over the trained
    /// position envelope (ADR 0057), Flash-Next's too (ADR 0059).
    #[test]
    fn the_profiles_rope_table_follows_each_models_context() {
        use ignis_core::compute::ModelFamily;

        let table = |profile: &str, family| {
            let args = ["--profile".to_owned(), profile.to_owned()];
            let crate::config::ConfigOutcome::Config(config) = crate::config::resolve(&args, |_| None).unwrap() else {
                panic!("a config")
            };
            let fitted = config.for_family(family).unwrap();
            assert!(fitted.settings().model.rope_scaling.is_auto());
            fitted.rope_scaling
        };
        assert_eq!(table("rtx5090", ModelFamily::Qwen38_27b).factor(), 4.0, "1,048,576 / 262,144");
        assert_eq!(table("rtx5090", ModelFamily::FlashNext).factor(), 2.25, "589,824 / 262,144");
        assert_eq!(table("rtxpro6000", ModelFamily::Qwen38_27b).factor(), 4.0);
        assert_eq!(table("rtxpro6000", ModelFamily::FlashNext).factor(), 4.0);
        assert_eq!(table("rtx-24gb", ModelFamily::Qwen38_27b).factor(), 4.0, "1,048,576 / 262,144");
    }

    /// Spec #842: the 96 GB class runs Qwen4-35B-A3B at its whole context, 8
    /// lanes, the MTP head at 7 drafts and costs of 0.2 (GitHub #972; a chain step 0.073 since GitHub #986), a
    /// 2,048-token chunk and the vision tower on the device, resolved with no
    /// GPU.
    #[test]
    fn the_rtxpro6000_profile_runs_qwen4_35b_a3b_at_its_whole_context_on_8_lanes_with_vision_on_the_device() {
        use ignis_core::compute::ModelFamily::Qwen4_35bA3b as Qwen4;
        let profiles = built_in();
        let pro = &profiles["rtxpro6000"];
        let get = |section, key| pro.get(field(section, key).unwrap(), Some(Qwen4)).unwrap_or_else(|| panic!("{section}.{key}")).raw.clone();
        assert_eq!(get("model", "max_context"), "1048576");
        assert_eq!(get("model", "prefill_chunk"), "2048");
        assert_eq!(get("spec", "decode_lanes"), "8");
        assert_eq!(get("spec", "backend"), "mtp");
        assert_eq!(get("spec", "draft_tokens"), "7");
        assert_eq!((get("spec", "draft_column_cost"), get("spec", "draft_step_cost")), ("0.2".to_string(), "0.073".to_string()));
        assert_eq!(get("vision", "enabled"), "true");
        assert_eq!(pro.get(field("vision", "residency").unwrap(), None).unwrap().raw, "device", "every model's, ADR 0075");
    }

    /// The RTX PRO 6000 Blackwell series (Workstation, Max-Q, Server Edition:
    /// 96 GB each, sm_120), measured on a Server Edition (2026-10-18).
    #[test]
    fn the_rtxpro6000_profile_gives_both_models_their_whole_context_and_flash_next_every_lane() {
        use ignis_core::compute::ModelFamily;

        let profiles = built_in();
        let pro = &profiles["rtxpro6000"];
        let max_context = field("model", "max_context").unwrap();
        // The 27B's whole hq-e8-2b envelope, YaRN at 4 under `auto`; so is
        // Flash-Next's (ADR 0057, ADR 0059).
        assert_eq!(pro.get(max_context, Some(ModelFamily::Qwen38_27b)).unwrap().raw, "1048576");
        assert_eq!(pro.get(max_context, Some(ModelFamily::FlashNext)).unwrap().raw, "1048576");
        let rope = field("model", "rope_scaling").unwrap();
        assert!(pro.get(rope, None).is_none(), "unset: `auto` makes the 27B's 1,048,576 tokens YaRN at 4");

        let lanes = field("spec", "decode_lanes").unwrap();
        assert_eq!(pro.get(lanes, Some(ModelFamily::FlashNext)).unwrap().raw, "8", "every lane: on 96 GB a lane costs its state");
        assert!(pro.get(lanes, None).is_none(), "Flash-Next's own: the 27B's are its default");

        // The 5090's choices the card's memory does not change.
        let vision = field("vision", "enabled").unwrap();
        assert_eq!(pro.get(vision, Some(ModelFamily::Qwen38_27b)).unwrap().raw, "true");
        assert!(pro.get(vision, None).is_none(), "GitHub #557: Flash-Next keeps vision off here");
        let residency = field("vision", "residency").unwrap();
        assert_eq!(pro.get(residency, None).unwrap().raw, "device", "ADR 0075: 96 GB keeps the tower resident");
        let backend = field("spec", "backend").unwrap();
        assert_eq!(pro.get(backend, Some(ModelFamily::Qwen38_27b)).unwrap().raw, "dflash2");
        let draft = field("spec", "draft_tokens").unwrap();
        assert_eq!(pro.get(draft, Some(ModelFamily::Qwen38_27b)).unwrap().raw, "7");

        // Flash-Next drafts with its MTP head, 3 tokens a lane, cut by the
        // default row budget's 8 rows (GitHub #329 item 5: measured on this
        // card, every wider budget loses to 8): on 96 GB no expert crosses
        // PCIe, the cost that made MTP lose on the 5090.
        assert_eq!(pro.get(backend, Some(ModelFamily::FlashNext)).unwrap().raw, "mtp");
        assert_eq!(pro.get(draft, Some(ModelFamily::FlashNext)).unwrap().raw, "3");
        let rows = field("spec", "draft_rows").unwrap();
        assert!(pro.get(rows, None).is_none(), "unset: the default row budget, 8 of 32");

        // No headroom traded down: the hardcoded default, for both families.
        let headroom = field("vram", "headroom_bytes").unwrap();
        assert!(pro.get(headroom, None).is_none());
        assert!(pro.get(headroom, Some(ModelFamily::Qwen38_27b)).is_none());

        // The whole n-gram table when the host plan leaves room for it, so no
        // decode round reads the disk; Flash-Next-only, the 27B passes it over.
        let hot = field("ngram", "hot_bytes").unwrap();
        assert_eq!(pro.get(hot, None).unwrap().raw, "auto");
        assert!(profiles["rtx5090"].get(hot, None).is_none(), "the 5090 keeps the 1 GiB default");
    }

    /// GitHub #480: `rtx-24gb` is the RTX 5090 profile's 27B values at the
    /// context measured for the 24 GB class, and nothing else: no Flash-Next
    /// section, no general value, the lanes and the drafter's head unset; and
    /// (GitHub #696) DFlash2 at 7 drafts where the 5090's profile drafts 15.
    #[test]
    fn the_rtx_24gb_profile_takes_the_5090s_27b_values_at_its_measured_context() {
        use ignis_core::compute::ModelFamily::{FlashNext, Qwen38_27b};

        let profiles = built_in();
        let rtx24 = &profiles["rtx-24gb"];
        let value = |group: &str, name: &str, family| rtx24.get(field(group, name).unwrap(), family).map(|candidate| candidate.raw.clone());
        assert_eq!(value("model", "max_context", Some(Qwen38_27b)).as_deref(), Some("1048576"), "measured: the hq-e8-2b envelope");
        assert_eq!(value("vram", "headroom_bytes", Some(Qwen38_27b)).as_deref(), Some("1200M"));
        assert_eq!(value("model", "prefill_chunk", Some(Qwen38_27b)).as_deref(), Some("2048"));
        assert_eq!(value("spec", "backend", Some(Qwen38_27b)).as_deref(), Some("dflash2"));
        assert_eq!(value("spec", "draft_tokens", Some(Qwen38_27b)).as_deref(), Some("7"));
        assert_eq!(value("vision", "enabled", Some(Qwen38_27b)).as_deref(), Some("true"));
        assert_eq!(value("vision", "enabled", None), None, "GitHub #557: the 27B's alone");
        assert_eq!(value("vision", "residency", None).as_deref(), Some("host"));
        // GitHub #508: one or two device retained slots, the 27B's alone.
        assert!((1..=2).contains(&RTX_24GB_RETAINED_DEVICE_SLOTS), "one or two slots (spec #503)");
        assert_eq!(value("reuse", "retained_device", Some(Qwen38_27b)), Some(RTX_24GB_RETAINED_DEVICE_SLOTS.to_string()));
        assert_eq!(value("reuse", "retained_device", None), None, "no general value");
        for (name, layer) in &profiles {
            if name != "rtx-24gb" {
                assert!(layer.entries().all(|(meta, _, _)| meta.group != "reuse"), "{name}: no reuse value");
            }
        }
        for (group, name) in [("vision", "max_tokens"), ("spec", "decode_lanes"), ("spec", "draft_head"), ("vram", "pinned_expert_bytes"), ("ngram", "hot_bytes"), ("model", "rope_scaling")] {
            assert_eq!(value(group, name, None), None, "{group}.{name}: left to its default");
            assert_eq!(value(group, name, Some(Qwen38_27b)), None, "{group}.{name}: the 27B's default");
        }
        assert_eq!(value("vram", "headroom_bytes", None), None, "the general headroom stays the default");
        // GitHub #489: Flash-Next's section holds its prefill chunk alone.
        let flash: Vec<_> = rtx24.entries().filter(|(_, family, _)| *family == Some(FlashNext)).map(|(meta, _, _)| meta.name).collect();
        assert_eq!(flash, ["prefill_chunk"], "Flash-Next's section");
        // The values the 5090's profile gives the 27B, but its context and,
        // since GitHub #696, its draft window: the 5090's 15 is measured on
        // the 5090 alone, so this class keeps 7 (asserted above).
        let rtx5090 = &profiles["rtx5090"];
        for (group, name) in [("vram", "headroom_bytes"), ("model", "prefill_chunk"), ("spec", "backend"), ("spec", "decode_lanes"), ("spec", "draft_head")] {
            let meta = field(group, name).unwrap();
            let raw = |layer: &Layer| layer.get(meta, Some(Qwen38_27b)).map(|candidate| candidate.raw.clone());
            assert_eq!(raw(rtx24), raw(rtx5090), "{group}.{name}");
        }
        for (group, name, family) in [("vision", "enabled", Some(Qwen38_27b)), ("vision", "residency", None), ("vision", "max_tokens", None)] {
            let meta = field(group, name).unwrap();
            let raw = |layer: &Layer| layer.get(meta, family).map(|candidate| candidate.raw.clone());
            assert_eq!(raw(rtx24), raw(rtx5090), "{group}.{name}");
        }
    }

    /// Spec #630 (GitHub #637): `rtx-12gb` carries the table of its spec for
    /// the 27B -- one lane, the MTP head at its measured window, 131,072
    /// tokens adapting 16,384 at a time, 512M of headroom, a 512-token chunk
    /// and solo width, vision on in host memory at 4,096 tokens -- and nothing
    /// for Flash-Next.
    #[test]
    fn the_rtx_12gb_profile_carries_the_12gb_classs_values() {
        use ignis_core::compute::ModelFamily::{FlashNext, Qwen38_27b};
        use ignis_core::speculation::QWEN38_MTP_DEFAULT_DRAFT_TOKENS;

        let profiles = built_in();
        let rtx12 = &profiles["rtx-12gb"];
        let value = |group: &str, name: &str, family| rtx12.get(field(group, name).unwrap(), family).map(|candidate| candidate.raw.clone());
        assert_eq!(value("spec", "decode_lanes", Some(Qwen38_27b)).as_deref(), Some("1"));
        assert_eq!(value("spec", "backend", Some(Qwen38_27b)).as_deref(), Some("mtp"));
        assert_eq!(QWEN38_MTP_DEFAULT_DRAFT_TOKENS, 7, "ADR 0095: the window #628 measured");
        assert_eq!(value("spec", "draft_tokens", Some(Qwen38_27b)), Some(QWEN38_MTP_DEFAULT_DRAFT_TOKENS.to_string()));
        assert_eq!(value("spec", "draft_head", Some(Qwen38_27b)), None, "MTP has only the full head");
        assert_eq!(value("model", "max_context", Some(Qwen38_27b)).as_deref(), Some("131072"));
        assert_eq!(value("model", "adapt_context_step", None).as_deref(), Some("16384"), "the 27B's field, written for every model");
        assert_eq!(value("vram", "headroom_bytes", Some(Qwen38_27b)).as_deref(), Some("512M"));
        assert_eq!(value("vram", "headroom_bytes", None), None, "the general headroom stays the default");
        assert_eq!(value("model", "prefill_chunk", Some(Qwen38_27b)).as_deref(), Some("512"));
        assert_eq!(value("model", "prefill_chunk_solo", Some(Qwen38_27b)).as_deref(), Some("512"));
        assert_eq!(value("vision", "enabled", Some(Qwen38_27b)).as_deref(), Some("true"));
        assert_eq!(value("vision", "enabled", None), None, "GitHub #557: the 27B's alone");
        assert_eq!(value("vision", "residency", None).as_deref(), Some("host"));
        assert_eq!(value("vision", "max_tokens", None).as_deref(), Some("4096"));
        let flash: Vec<_> = rtx12.entries().filter(|(_, family, _)| *family == Some(FlashNext)).collect();
        assert!(flash.is_empty(), "no Flash-Next section: Flash-Next on a small card is not this class's");
    }

    /// GitHub #695 (spec #684): a DFlash2 load may name up to 15 drafts on any
    /// card, unmeasured for speed off the RTX 5090, so every built-in profile
    /// but `rtx5090`, whose default moved to 15 on the spec's served gate
    /// (GitHub #696), gives the 27B DFlash2 at 7, the trellis body's `rtx-16gb` and `rtx-24gb`
    /// included; and the 12 GB class keeps the MTP head at its own window.
    #[test]
    fn every_profile_but_rtx5090_drafts_the_27b_at_seven() {
        use super::super::source::{resolve_settings, Fit, Sources};
        use super::super::SpecChoice;
        use ignis_core::compute::ModelFamily::Qwen38_27b;
        use ignis_core::speculation::QWEN38_MTP_DEFAULT_DRAFT_TOKENS;
        use ignis_core::SpeculativeBackend;

        let mut held = Vec::new();
        for (name, layer) in built_in() {
            if name == CardClass::Gb32.profile() {
                continue;
            }
            let sources = Sources { profile: layer, ..Sources::default() };
            let spec = resolve_settings(&sources, Some(Qwen38_27b), Fit::Start).unwrap().settings.spec;
            let (backend, window) = if name == CardClass::Gb12.profile() {
                (SpeculativeBackend::Mtp, QWEN38_MTP_DEFAULT_DRAFT_TOKENS)
            } else {
                (SpeculativeBackend::Dflash2, 7)
            };
            assert_eq!((spec.backend, spec.draft_tokens), (Some(SpecChoice::Backend(backend)), Some(window)), "{name}");
            held.push(name);
        }
        assert_eq!(held, ["dgx-spark", "rtx-12gb", "rtx-16gb", "rtx-24gb", "rtxpro6000"], "the profiles held");
    }

    /// The owner's call for Qwen4-35B-A3B: its whole n-gram table in RAM where
    /// the host has room, under every built-in profile. Flash-Next keeps its
    /// own default where a profile gives none, and the 27B passes the value over.
    #[test]
    fn every_built_in_profile_holds_qwen4_35b_a3bs_ngram_table_in_ram() {
        use super::super::source::{resolve_settings, Fit, Sources};
        use ignis_core::compute::ModelFamily::{FlashNext, Qwen38_27b, Qwen4_35bA3b};

        let hot = |profile: &Layer, family| {
            let sources = Sources { profile: profile.clone(), ..Sources::default() };
            resolve_settings(&sources, Some(family), Fit::Start).unwrap().settings.ngram.hot_bytes.map(|bytes| bytes.to_string())
        };
        for (name, profile) in built_in() {
            assert_eq!(hot(&profile, Qwen4_35bA3b).as_deref(), Some("auto"), "{name}");
            assert_eq!(hot(&profile, Qwen38_27b), None, "{name}");
        }
        assert_eq!(hot(&built_in()["rtx5090"], FlashNext), None, "Flash-Next's 1 GiB default on the 5090");
    }

    /// The 27B started under `rtxpro6000` takes the profile's Flash-Next-only
    /// n-gram budget as a default it passes over, not a value to refuse.
    #[test]
    fn the_27b_starts_under_the_rtxpro6000_profile() {
        use super::super::source::{resolve_settings, Fit, Sources};
        use ignis_core::compute::ModelFamily;

        let sources = Sources { profile: built_in()["rtxpro6000"].clone(), ..Sources::default() };
        let qwen = resolve_settings(&sources, Some(ModelFamily::Qwen38_27b), Fit::Start).unwrap();
        assert_eq!(qwen.settings.ngram.hot_bytes, None);
        let flash = resolve_settings(&sources, Some(ModelFamily::FlashNext), Fit::Start).unwrap();
        assert_eq!(flash.settings.ngram.hot_bytes.map(|b| b.to_string()).as_deref(), Some("auto"));
    }

    /// Spec 27b-16gb/04, spec #474 and spec #630: the class boundaries by
    /// NVML's total, at the totals the cards report and either side of every
    /// boundary.
    #[test]
    fn a_cards_total_memory_names_its_class() {
        const GIB: f64 = (1u64 << 30) as f64;
        let class = |gib: f64| CardClass::of_total((gib * GIB) as u64);
        assert_eq!(class(15.9), Some(CardClass::Gb16), "a 16 GB card");
        assert_eq!(class(11.9), Some(CardClass::Gb12), "a 12 GB card is its own class");
        assert_eq!(class(10.0), Some(CardClass::Gb12), "no lower bound: a 10 GB card is read as the class, its plan refuses it");
        assert_eq!(CardClass::of_total(CARD_CLASS_12GB_BELOW_BYTES - 1), Some(CardClass::Gb12));
        assert_eq!(CardClass::of_total(CARD_CLASS_12GB_BELOW_BYTES), Some(CardClass::Gb16), "14 GiB: the 16 GB class");
        assert_eq!(CARD_CLASS_12GB_BELOW_BYTES, 14 << 30);
        assert_eq!(class(31.8), Some(CardClass::Gb32), "the 5090");
        assert_eq!(class(95.5), Some(CardClass::Gb96), "the RTX PRO 6000");
        assert_eq!(CardClass::of_total(CARD_CLASS_16GB_BELOW_BYTES - 1), Some(CardClass::Gb16));
        assert_eq!(CardClass::of_total(CARD_CLASS_16GB_BELOW_BYTES), Some(CardClass::Gb24), "20 GiB: the 24 GB class");
        assert_eq!(class(24.0), Some(CardClass::Gb24), "an RTX 3090 or RTX 4090");
        assert_eq!(CardClass::of_total(*CARD_CLASS_32GB_BYTES.start() - 1), Some(CardClass::Gb24), "just below 28 GiB");
        assert_eq!(CardClass::of_total(*CARD_CLASS_32GB_BYTES.start()), Some(CardClass::Gb32));
        assert_eq!(CardClass::of_total(*CARD_CLASS_32GB_BYTES.end()), Some(CardClass::Gb32));
        assert_eq!(CardClass::of_total(*CARD_CLASS_32GB_BYTES.end() + 1), None);
        assert_eq!(class(48.0), None, "a 48 GB card");
        assert_eq!(CardClass::of_total(*CARD_CLASS_96GB_BYTES.start()), Some(CardClass::Gb96));
        assert_eq!(CardClass::of_total(*CARD_CLASS_96GB_BYTES.end() + 1), None, "past 104 GiB");
        assert_eq!(class(141.0), None, "a 141 GB card");
    }

    /// GitHub #965: the 128 GB class is a size and a shared memory, both. A
    /// Spark is it, at either end of the range too; a card of the same total
    /// with its own memory is no class, and neither is a shared memory of
    /// another class's size, whose profile would leave the host nothing.
    #[test]
    fn the_128gb_class_is_memory_the_cpu_shares() {
        let spark = testing::dgx_spark();
        assert_eq!(spark.class(), Some(CardClass::Gb128));
        assert_eq!(auto(Card::Read(spark.clone())), Ok(Some("dgx-spark")));
        let shared = |total: u64, unified_memory: bool| CardReading { total, unified_memory, ..testing::dgx_spark() };
        let (least, most) = (*CARD_CLASS_128GB_BYTES.start(), *CARD_CLASS_128GB_BYTES.end());
        for total in [least, most] {
            assert_eq!(shared(total, true).class(), Some(CardClass::Gb128), "{total} bytes");
            assert_eq!(shared(total, false).class(), None, "{total} bytes of its own");
        }
        for total in [16 << 30, 32 << 30, 96 << 30, least - 1, most + 1] {
            assert_eq!(shared(total, true).class(), None, "{total} bytes shared");
        }
        let refused = auto(Card::Read(shared(64 << 30, true))).unwrap_err().0;
        assert!(refused.contains("a card of 64.0 GiB shared with the CPU is no card class"), "{refused}");
        assert!(refused.contains("128 GB from 112 to 144 GiB shared with the CPU") && refused.contains("dgx-spark"), "{refused}");
        let own = auto(Card::Read(shared(least, false))).unwrap_err().0;
        assert!(own.contains("a card of 112.0 GiB is no card class"), "{own}");
    }

    /// GitHub #965: what `dgx-spark` gives because its memory is one: 48 GiB
    /// left out of the GPU's budget for every model, no expert kept in host
    /// RAM before the context has paid, the vision tower resident and the
    /// whole n-gram table in memory. Each model at its whole context.
    #[test]
    fn the_dgx_spark_profile_leaves_the_host_its_part_of_the_one_memory() {
        use super::super::source::{resolve_settings, Fit, Sources};
        use ignis_core::compute::ModelFamily::{FlashNext, Qwen38_27b, Qwen4_35bA3b};

        let sources = Sources { profile: built_in()["dgx-spark"].clone(), ..Sources::default() };
        for family in [Qwen38_27b, FlashNext, Qwen4_35bA3b] {
            let resolution = resolve_settings(&sources, Some(family), Fit::Start).unwrap();
            assert!(resolution.dropped.is_empty(), "{family:?}: {:?}", resolution.dropped);
            let settings = resolution.settings;
            assert_eq!(settings.vram.headroom_bytes, 48 << 30, "{family:?}");
            assert_eq!((settings.model.max_context, settings.model.prefill_chunk), (1_048_576, 2048), "{family:?}");
            if family != Qwen38_27b {
                assert_eq!(settings.vram.context_priority, 0, "{family:?}");
                assert_eq!(settings.ngram.hot_bytes.map(|bytes| bytes.to_string()).as_deref(), Some("auto"), "{family:?}");
            }
        }
        let profiles = built_in();
        assert_eq!(profiles["dgx-spark"].get(field("vision", "residency").unwrap(), None).unwrap().raw, "device");
    }

    /// GitHub #965, the owner's call of 2026-12-13 until a Spark's numbers:
    /// under `dgx-spark` both expert models draft with their MTP heads on 8
    /// lanes, as the 96 GB profile's do: Qwen4-35B-A3B at most 7 tokens a
    /// round (GitHub #972, the owner's call of 2026-12-14) and Flash-Next 3.
    /// Qwen4-35B-A3B's rounds choose how many of them to verify: its draft
    /// vocabulary is on, which states each draft's chance, and a column costs
    /// 0.2 of a round and a chain step 0.073 (GitHub #986), which that chance
    /// is weighed against.
    #[test]
    fn the_dgx_spark_profile_drafts_with_the_expert_models_mtp_heads() {
        use super::super::source::{resolve_settings, Fit, Sources};
        use super::super::SpecChoice;
        use ignis_core::compute::ModelFamily::{FlashNext, Qwen4_35bA3b};
        use ignis_core::speculation::DraftLength;
        use ignis_core::SpeculativeBackend;

        let sources = Sources { profile: built_in()["dgx-spark"].clone(), ..Sources::default() };
        let spec = |family| resolve_settings(&sources, Some(family), Fit::Start).unwrap().settings.spec;
        let mtp = Some(SpecChoice::Backend(SpeculativeBackend::Mtp));
        let flash = spec(FlashNext);
        assert_eq!((flash.backend, flash.draft_tokens, flash.decode_lanes), (mtp, Some(3), Some(8)));
        let qwen4 = spec(Qwen4_35bA3b);
        assert_eq!((qwen4.backend, qwen4.draft_tokens, qwen4.decode_lanes), (mtp, Some(7), Some(8)));
        assert!(qwen4.draft_vocab, "the head states a chance for each draft");
        assert!(DraftLength::new(qwen4.draft_column_cost).chooses(), "a column costs, so a round verifies the drafts that pay");
        assert_eq!((qwen4.draft_column_cost, qwen4.draft_step_cost), (200, 73));
    }

    #[test]
    fn a_card_class_is_named_by_its_gb_and_orders_by_size() {
        for class in CardClass::ALL {
            assert_eq!(CardClass::from_gb(class.gb()), Some(class));
        }
        assert_eq!(CardClass::from_gb(24), Some(CardClass::Gb24));
        assert_eq!(CardClass::from_gb(12), Some(CardClass::Gb12));
        assert_eq!(CardClass::from_gb(48), None);
        assert!(CardClass::Gb12 < CardClass::Gb16);
        assert!(CardClass::Gb16 < CardClass::Gb24 && CardClass::Gb24 < CardClass::Gb32 && CardClass::Gb32 < CardClass::Gb96);
        assert!(CardClass::Gb96 < CardClass::Gb128);
        assert_eq!(CardClass::Gb12.to_string(), "12 GB");
        assert_eq!(CardClass::Gb12.profile(), "rtx-12gb");
        assert_eq!(CardClass::Gb12.totals(), "below 14 GiB");
        assert_eq!(CardClass::Gb16.totals(), "from 14 to under 20 GiB");
        assert_eq!(CardClass::Gb24.to_string(), "24 GB");
        assert_eq!(CardClass::Gb32.to_string(), "32 GB");
        assert_eq!(CardClass::Gb24.profile(), "rtx-24gb");
        assert_eq!(CardClass::Gb32.profile(), "rtx5090", "the 5090's class keeps its profile");
        assert_eq!(CardClass::Gb96.profile(), "rtxpro6000");
        assert_eq!(CardClass::Gb128.profile(), "dgx-spark");
        assert_eq!(CardClass::Gb128.totals(), "from 112 to 144 GiB shared with the CPU");
    }

    #[test]
    fn the_old_16gb_name_is_the_same_profile() {
        assert_eq!(canonical("rtx50-16gb"), "rtx-16gb");
        assert_eq!(canonical("rtx5090"), "rtx5090");
        assert_eq!(CardClass::Gb16.profile(), "rtx-16gb");
        assert!(built_in().contains_key("rtx-16gb") && !built_in().contains_key("rtx50-16gb"));
        assert_eq!(lookup("rtx50-16gb", &BTreeMap::new()).unwrap(), built_in()["rtx-16gb"]);
    }

    #[test]
    fn a_file_profile_shadows_a_built_in_one_and_an_unknown_name_lists_the_known() {
        let headroom = field("vram", "headroom_bytes").unwrap();
        let mut mine = Layer::default();
        mine.set(headroom, None, super::super::source::Candidate { raw: "2G".into(), spelling: "x".into() }).unwrap();
        let from_file = BTreeMap::from([("rtx5090".to_owned(), mine.clone()), ("a4000".to_owned(), mine.clone())]);
        assert_eq!(lookup("rtx5090", &from_file).unwrap(), mine);
        assert_eq!(lookup("rtx5090", &BTreeMap::new()).unwrap(), built_in()["rtx5090"]);
        let err = lookup("no-such-card", &from_file).unwrap_err().0;
        assert!(err.contains("`no-such-card`") && err.contains("a4000, dgx-spark, rtx-12gb, rtx-16gb, rtx-24gb, rtx5090"), "{err}");
    }
}
