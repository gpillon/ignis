---
title: "VRAM budget and the KV pool"
description: "How the VRAM plan sizes the KV pool and retained state, and the knobs that move it."
sidebar:
  order: 6
---

Laid out at load and printed as the `ignis.runtime.vram_plan` event
(`ignis.runtime.flash_next_plan` on Flash-Next,
[ADR 0030](../../adr/0030-device-memory-reserved-at-load.md)). A plan that cannot
hold one full context refuses the start.

## The KV pool

The pool is sized by whether every weight is on the device
([ADR 0045](../../adr/0045-the-kv-pool-follows-residency-and-state-goes-down-to-disk.md)),
and the plan event says which branch it took (`kv_pool_policy`, with
`kv_pool_pages` and `kv_pool_tokens`; `make config` prints the same before a
start):

- **Resident** — the 27B always, and Flash-Next on a card that holds every
  expert (around 96 GB): the pool takes the rest of the VRAM budget. On
  Flash-Next that rest includes the 1.57 GB a prefill staging ring of two
  whole layers would take: every expert has its slot, so nothing stages and
  the plan reserves no ring (`prefill_staging_bytes` 0). That is ~5,825
  pages, ~373K tokens, more than a plan with the ring (arithmetic from the
  plan, not measured on the card).
- **Offloaded** — Flash-Next on a card whose experts stream over PCIe, as on
  a 32 GB 5090: the pool is reserved first, **524,288 tokens** shared by the
  lanes, and the expert cache takes the rest. The pool never holds more than
  every lane's whole context (so one lane keeps a one-context pool and the
  larger cache) and never less than one `--model-max-context` sequence and a page
  per retained slot (so a 524,288-token context starts).

`--vram-kv-pool-bytes` replaces either size. On a resident load it becomes the pool
and the rest of the budget stays unused.

**The 27B's MTP head** (`--spec-backend mtp`) changes the 27B's pool twice.
Its attention state is one more layer in every page, so a page holds the same
64 tokens in 17/16 of the bytes and the same budget buys about 6% fewer tokens
(DFlash2 keeps its own state outside the pool, in 40 MiB a lane and a retained
slot that the head does not take). And every holder of a shared prefix keeps
its own copy of the prefix's last page, so the floor holds a page a lane and a
page a retained slot more: one `--model-max-context` sequence, a page per
retained slot, and those (`kv_holder_pages` in the plan event). Requests are
admitted against the pool less them, so `kv_pool_pages` and `kv_pool_tokens`
are that many pages more than a request can reserve
([the 27B's two drafters](../concepts/speculative-decoding.md#the-27bs-two-drafters)).

A request reserves its prompt plus its cap when it is admitted: its
`max_tokens`, or `--model-default-max-tokens`. When a request cannot fit, a
lower-ranked sequence (an `agent` one, for an `interactive` request) moves to
KV-RAM or [KV-disk](kv-disk.md) and later resumes exactly where it stopped.
The move goes a window at a time between decode rounds, so the other
requests keep generating while it happens, and the request that needed the
room starts once the move has landed (on Flash-Next, about a second for a
whole-context sequence). Otherwise the request waits until room returns. No request is refused for it,
and with KV-disk on (Flash-Next's default) none loses work for it; without it
(the 27B's default) KV-RAM can still give a moved sequence up for a newer one,
which is then prefilled again, as before. Rank is the class, then the order of
arrival: an `agent` request never moves an `interactive` one, nor an older
`agent` one, and a sequence that moved comes back before anything that ranks
below it.

An expert cache below its model's floor starts the model with an
`ignis.runtime.expert_cache_below_floor` warning, carrying the cache, the
floor and the knobs that lift the cache: a smaller `--vram-kv-pool-bytes`,
`--model-prefill-chunk` or `--vram-headroom-bytes`, or fewer
`--reuse-retained-device`. Below the floor writing slows roughly in
proportion to the bytes the cache lacks; the floor is a rule of speed, not a
limit. It is 3.5 GiB on Qwen4-35B-A3B, where its writing alone falls to about
half the speed of a load with every expert on the card, falling steadily with
the cache, about 27 tokens a second a GB on the RTX 5090, with no cliff
([measured](../../findings/2026-12-09-qwen4-35b-a3b-on-12-and-16-gb-budgets-on-the-rtx-5090.md)).
It is 12 GiB on Flash-Next, not measured: Flash-Next wrote 102 tokens a
second with 15.6 GB of cache, 96 with 13.7 GB and 51-59 with 7.38 GB, about
half the speed, with no collapse and the same text
([measured](../../findings/2026-12-04-the-expert-cache-levers-served-on-the-rtx-5090-after-spec-781.md)).
`--vram-expert-cache-floor-bytes` names another floor. The start's
`ignis.runtime.flash_next_plan` line and `GET /v1/config`'s `plan` say
whether the cache is below its floor (`expert_cache_below_floor`).
`--vram-allow-expert-cache-below-floor false` refuses such a start instead,
with a message naming the
bytes missing and those knobs. A cache too small for one decode step's
experts in every class is refused whatever the setting says.

## The expert cache's split

Flash-Next's expert cache is eight pools, one per K class (gate/up and down at
K = 2, 2.5, 3 and 4 bits). The load splits the cache among them from the
artifact's calibration traffic. The split follows the decode
traffic: text whose routing leans on one class, as a JSON array leans on the
K = 2 experts, would otherwise keep missing there while the other pools sit
idle. The cache's bytes are
fixed for the load; only their split among the classes moves, inside the
memory the load reserved
([ADR 0107](../../adr/0107-the-expert-cache-changes-shape-while-serving-inside-the-loads-reservations.md)).

Every `--vram-expert-rebalance-rounds` decode rounds the cache may move one
extent, about `--vram-expert-extent-bytes` of one class's slots: to the
recipient, the class whose missed experts it would have saved the most bytes
of, from the donor, the class it would cost the fewest. The move is made only
when the recipient's missed bytes are at least `--vram-expert-rebalance-ratio`
times the donor's, and at least `--vram-expert-rebalance-min-gain` of the
extent's bytes: against a donor that missed nothing the ratio holds nothing
back, and the floor keeps a few misses from moving an extent. Every class
keeps the slots of the widest decode step, and a pinned expert never moves.
The cache's bytes, the KV pool and every output token stay as they are; only
where an expert's copy sits in VRAM changes. A prefill, an overtake's
included, is no decode round: it neither counts toward a check nor moves an
extent.

A move evicts the donor's least recently used experts and copies the rest of
the extent's experts device to device, before that round's expert copies (at
most one extent's bytes, 64 MiB by default). Served on the RTX 5090 with MTP
(2 drafts), a 7,229-token greedy JSON answer decoded at 133.8 tok/s against
88.7 with the load's split, a conversation at 120.2 against 120.5, and the
greedy text was the same. Prose run right after the JSON answer was 6-8%
slower (111.9 against 119.2) while the pools moved back: the cost of traffic
that changes. On the converter's routing traces, at the `rtx5090` profile's
cache, the floor's default of 0.1 moved 42% fewer extents at one lane than no
floor, and 0.8% fewer critical-path expert bytes; at three lanes it moved the
same extents
([the study](../../../crates/core/tests/expert_residency_rebalance.rs)).

The load logs `ignis.runtime.flash_next_expert_rebalance` with the settings
(`rebalance: off` when it keeps its split). The `ignis_expert_cache_slots`
gauge's `capacity` follows the moves, `ignis_expert_cache_transfers_total`
counts them, the move's device-to-device copy is in
`ignis_expert_residency_stall_seconds_total{phase="decode"}` with the misses'
copies, and a DEBUG `ignis.residency.rebalanced` line carries the extents
moved and every class's slots after them. `--vram-expert-rebalance off` keeps
the load's split. A card that holds every expert has
nothing to move, and the 27B has no expert cache: both ignore the five
settings, with no warning.

## The staging ring lent to the expert cache

Flash-Next's VRAM plan holds a prefill staging ring (`prefill_staging`, two
layers of the experts outside the cache's fixed part, 1.57 GB on the RTX 5090)
that only a prefill chunk and an image encode use: a decode miss takes a slot
of the cache, never the ring. A fixed expert is always in VRAM and never
passes through the ring, so a larger fixed part makes the ring smaller and
the cache larger by as much; a cache with no fixed part keeps two whole
layers. The ring is lent to the expert cache while no prefill runs,
as more slots of the K-class pools: the slots the load's split would add for
that many more bytes. Decode then misses as a cache 1.57 GB larger does. Before
the next prefill chunk or image encode the cache hands the ring back: each
class evicts its least recently used experts until the rest fit its own slots
(those a cache that never lent would not hold either) and copies the
others out of the ring, device to device, so the prefill and the encode find
the ring exactly as without lending. The VRAM plan's lines, the KV pool and
every output token stay as they are.

The lend comes `--vram-expert-lend-after-rounds` decode rounds after the last
prefill, by default at the first one. A hand-back re-reads nothing over PCIe
that a cache without lending would not, so lending at once paid on every turn
length replayed: on the converter's routing traces, at the `rtx5090` profile's
cache, turns of a 512-token prompt and N decoded tokens moved 8% fewer
critical-path expert bytes per decoded token at N = 50 and 18-21% from N = 300
at one lane, 17% and 21-22% at three lanes whose prefills interleave, against
keeping the ring for prefills
([the study](../../../crates/core/tests/expert_residency_lend.rs)). Served on
the RTX 5090 at one lane with MTP (2 drafts), a conversation, a 7,229-token
greedy JSON answer and prose decoded at 129.0, 156.4 and 121.7 tok/s against
115.2, 137.7 and 114.0 keeping the ring; the time to first token was unchanged
and the greedy text the same. Several lanes are not yet measured served.
A hand-back costs the copy of up to the whole ring, VRAM to VRAM, before the
prefill it precedes: on one lane, about 1,960 expert projections evicted and
1.42-1.49 GB copied, about 5 ms on the time to first token. With several lanes
every lane's prefill hands back, and so does an overtaking prompt's, whose
prefill runs between two decode rounds
([overtakes](context-and-speculation.md#overtakes)).

The load logs `ignis.runtime.flash_next_expert_lend` with the setting and the
lent slots per class (`lend: off` when it keeps the ring). While lent, the
`ignis_expert_cache_slots` gauge's `capacity` counts the lent slots, and
`ignis_expert_cache_lent_bytes` names their bytes; the hand-backs, what they
evicted and what they copied are counters of their own
([Metrics](../reference/metrics.md)), the hand-back's copy is in
`ignis_expert_residency_stall_seconds_total{phase="prefill"}`, and a DEBUG
`ignis.residency.lending` line marks each lend and hand-back.
`--vram-expert-lend off` keeps the ring for prefills.
A card that holds every expert has no ring, and the 27B has no expert cache:
both ignore the two settings, with no warning.

### The solo read's loan

An expert model whose experts stream and which lends its ring
borrows the scratch a [solo width](context-and-speculation.md#the-solo-width)
wider than its prefill chunk adds, instead of reserving it for the whole load:
writing keeps the expert cache of a load at the chunk, and only a prompt read
while no lane decodes pays for the wider width.

- **The plan.** The `workspace` line holds the program's buffers at the
  prefill chunk; the expert cache holds what the solo width adds over them
  (1.12 GB from 2,048 to 8,192 on Qwen4-35B-A3B under `rtx5090`, its eight
  MTP lanes and vision on), so the expert cache and the staging ring
  together are those a load at the chunk plans, less the residency tables'
  64 bytes a token of the wider width, with the same fixed part. Those bytes
  sit before the staging ring and are lent to the cache on their own, as more
  LRU slots, from the load on; under `--vram-expert-lru-bytes` the plan's
  `expert_lru_planned_bytes` is the LRU asked less them, which the lent slots
  give back from the load on: while anything writes the LRU holds the bytes
  asked, less what slot sizes round away (a few slots of a class), and only
  a solo read takes the loan out of it.
- **The solo read.** A prompt read at the solo width takes them back for its
  span alone (the same eviction of each class's least recently used experts
  as the ring's hand-back) and carves its buffers there; when the span ends
  they are lent to the cache again, before any lane decodes, whatever
  `--vram-expert-lend-after-rounds` says. The hand-back before every prefill
  gives back the ring alone, so a prompt read at the chunk while lanes write
  keeps them. Each span wider than the chunk takes them once; between the
  spans of one long read no step fills them, so taking them again evicts and
  copies nothing. The read itself runs on the cache a load with the scratch
  planned at load would have, at the same width, with the same bits.
- **Where it comes from.** All of it from the expert cache's LRU slots, never
  its fixed part, and none from the KV pool's free pages: a page's bytes are
  spread over the pool's planes, in pieces too small for the scratch's
  buffers. From 0.12.2 the fixed part is the one a load without the loan
  keeps, expert for expert (0.12.1 fixed about 211 MB less on Qwen4-35B-A3B
  at the drafter's 32 rows). While the loan is out a class may hold fewer LRU
  slots than its widest decode step takes with its lookahead, never fewer
  than that step's selection: no decode step runs then (the loan is out
  inside one prompt span, which a request that arrives waits for), and a
  prefill copies what finds no free slot through the staging ring. Lent, the
  loan gives each class back its whole step. A load whose cache cannot hold
  the loan that way is refused at that solo width
  ([the refusal](../troubleshooting.md#a-named-solo-width-is-refused-because-the-expert-cache-does-not-hold-its-loan)):
  `auto` takes a narrower one. No extent moves between classes while it is
  out: a prefill rebalances nothing.
- **Where it runs.** A load whose solo width is wider than its chunk, whose
  experts stream, and with `--vram-expert-lend on`. Otherwise the scratch is
  planned at the solo width for the whole load, as before. An image too
  large for the scratch at the chunk and the ring takes the loan to encode,
  as a solo read does, and gives it back when the encode ends, so a vision
  load's item bound is the one at the solo width, as without the loan; a
  smaller image encodes at the chunk and leaves it lent. Qwen4-35B-A3B's
  `auto` solo width widens only on a plan that keeps the loan, to the widest
  width whose loan the cache holds, 16,384 on a 16 GB card's 2,048-token
  chunk, and each span of a read adapts below it within the wait bound
  ([Qwen4-35B-A3B's `auto`](context-and-speculation.md#qwen4-35b-a3bs-auto)):
  a span wider than the chunk takes the whole loan, whatever its width.

The load logs `ignis.runtime.solo_loan`: `solo_loan` (`on` or `off`), the
`prefill_chunk` and the `solo_width`, the program's buffers at the chunk
(`narrow_bytes`) and the loan (`lent_bytes`), with what of it came from LRU
slots (`from_lru_bytes`) and from free KV pages (`from_kv_pages_bytes`, 0).
While lent, `ignis_expert_cache_lent_bytes` counts the loan with the ring,
and the lends and hand-backs counters count its lends and takes too.
Why it is built this way:
[ADR 0113](../../adr/0113-a-solo-read-borrows-the-scratch-its-width-adds-from-the-expert-caches-lru-and-gives-it-back.md).

Qwen4-35B-A3B takes the expert cache's settings too, which the
table marks Flash-Next only. On a 32 GB card its experts fit whole: it streams
none and ignores them. On a smaller card, or under a smaller
`--vram-budget-bytes`, they stream as Flash-Next's do, its cache split by the
profile's LRU bytes ([Host RAM for Qwen4-35B-A3B](host-ram.md#host-ram-for-qwen4-35b-a3b)).

| Flag | Env | Default | Meaning |
|---|---|---|---|
| `--vram-headroom-bytes <b>` | `IGNIS_VRAM_HEADROOM_BYTES` | `1536M` | Derives the budget: the device memory free at start minus this. Not with `--vram-budget-bytes`. |
| `--vram-budget-bytes <b>` | `IGNIS_VRAM_BUDGET_BYTES` | derived | The device memory the whole process may hold, weights included. More than is free refuses the start. |
| `--vram-allow-oversubscription` | `IGNIS_VRAM_ALLOW_OVERSUBSCRIPTION` | off | With `--vram-budget-bytes` only: start above free memory (or below the plan's minimum) with a warning instead of a refusal. On Windows that pages. Both models. |
| `--vram-adapt-spare-tokens <tokens>` | `IGNIS_VRAM_ADAPT_SPARE_TOKENS` | `65536` | The 27B only: at more than one decode lane, a context its load adapts is kept only when the KV pool holds it and a spare reservation of this many tokens, room for a second request ([Adaptation](index.md)); `0`, one sequence is enough. At one lane the plan's own floor decides. A Flash-Next start refuses it. |
| `--vram-allow-expert-cache-below-floor` | `IGNIS_VRAM_ALLOW_EXPERT_CACHE_BELOW_FLOOR` | on | An expert model's: start with an expert cache below its floor (12 GiB on Flash-Next, 3.5 GiB on Qwen4-35B-A3B), with a warning ([above](#the-kv-pool)); `false` refuses that start. The 27B, which has no expert cache, ignores it. (`make` knob `ALLOW_EXPERT_CACHE_BELOW_FLOOR=0` turns it off.) |
| `--vram-expert-cache-floor-bytes <b>` | `IGNIS_VRAM_EXPERT_CACHE_FLOOR_BYTES` | the model's: `12G` on Flash-Next, `3584M` (3.5 GiB) on Qwen4-35B-A3B | An expert model's: the expert cache below which an offloaded load starts with a warning, or with `--vram-allow-expert-cache-below-floor false` is refused, naming the bytes missing ([above](#the-kv-pool)). The 27B ignores it. |
| `--vram-pinned-expert-bytes <b>` | `IGNIS_VRAM_PINNED_EXPERT_BYTES` | `0`; `2G` of Flash-Next's under the `rtx5090` profile | The expert cache's fixed part, the pinned hot set: the calibration-hottest experts held in the cache for the whole load, outside its LRU, with no copy in RAM, up to these bytes: the RAM the experts take shrinks by as much ([Host RAM for Flash-Next](host-ram.md#host-ram-for-flash-next)). `0`, the default, names nothing: `--vram-expert-lru-bytes`, or a profile's, splits the cache if set, else nothing is fixed. Not with `--vram-expert-lru-bytes`. A pin that cannot leave every class the slots of the widest decode step (under MTP a verify round's lanes x (drafts + 1)) is refused, naming the most it can pin. The 27B ignores it. (`make` knob `PINNED_EXPERT_BYTES`.) |
| `--vram-expert-lru-bytes <b>` | `IGNIS_VRAM_EXPERT_LRU_BYTES` | unset: the profile's (Qwen4-35B-A3B: `4G` under `rtx5090` and `rtx-24gb`, `12G` under `rtx-16gb` and `rtx-12gb`), else the whole cache | The expert cache's LRU: the bytes whose experts move, each with its copy in RAM. The LRU keeps at least these, and the fixed part takes the rest, hottest experts first; never fewer than the widest decode step's slots while anything writes (while a prompt is read on the loan, that step's selection). Under [the solo read's loan](#the-solo-reads-loan) a prompt read at a solo width wider than the chunk while no lane decodes borrows the scratch that width adds from the LRU for its span alone: while anything writes the LRU holds these bytes, less what slot sizes round away. Not with `--vram-pinned-expert-bytes`; named, it beats the profile's pinned hot set. The 27B ignores it. |
| `--vram-expert-rebalance <on\|off>` | `IGNIS_VRAM_EXPERT_REBALANCE` | `on` | Flash-Next only: the expert cache's K-class pools follow the decode traffic ([above](#the-expert-caches-split)). `off` keeps the split made at load for the whole load. A reload applies a change. The 27B ignores it, as it does the four below. |
| `--vram-expert-rebalance-rounds <n>` | `IGNIS_VRAM_EXPERT_REBALANCE_ROUNDS` | `16` | Flash-Next only: the decode rounds from one rebalancing check to the next, 1 to 1,000,000; a check moves at most one extent. |
| `--vram-expert-extent-bytes <b>` | `IGNIS_VRAM_EXPERT_EXTENT_BYTES` | `64M` | Flash-Next only: the expert cache's unit of movement, the most an extent holds, as many whole slots of its class as fit: what one check moves, and how far back a class's evictions count toward the misses one more extent would save. It also cuts the staging ring's lent slots into extents (`--vram-expert-lend`), with rebalancing off as well. `32M` to `256M`. |
| `--vram-expert-rebalance-ratio <x>` | `IGNIS_VRAM_EXPERT_REBALANCE_RATIO` | `3` | Flash-Next only: how many times the donor class's missed bytes the recipient class's must reach for an extent to move, 1 to 1,000. |
| `--vram-expert-rebalance-min-gain <x>` | `IGNIS_VRAM_EXPERT_REBALANCE_MIN_GAIN` | `0.1` | Flash-Next only: the floor of a move, 0 to 1: the share of the extent's bytes the recipient class's missed experts since the last check must reach for it to move. `0`: one miss against a donor that missed nothing moves an extent. |
| `--vram-expert-lend <on\|off>` | `IGNIS_VRAM_EXPERT_LEND` | `on` | Flash-Next only: the prefill staging ring is lent to the expert cache while no prefill runs, and handed back before the next prefill or image encode ([above](#the-staging-ring-lent-to-the-expert-cache)); its lent slots are cut into extents of `--vram-expert-extent-bytes`. `off` keeps the ring for prefills, and with no lending no [solo read's loan](#the-solo-reads-loan) runs: on Qwen4-35B-A3B, whose experts stream on a smaller card, `auto`'s solo width then stays at the prefill chunk (lending on, `auto` keeps up to 16,384 over a 16 GB card's 2,048-token chunk, each span adapting below it), and its long prompts read at that width, which may move their bits. A reload applies a change. The 27B ignores it, as it does the setting below. |
| `--vram-expert-lend-after-rounds <n>` | `IGNIS_VRAM_EXPERT_LEND_AFTER_ROUNDS` | `0` | Flash-Next only: the decode rounds with no prefill before the ring is lent, 0 to 1,000,000; `0` lends it at the first round after every prefill. |
| `--reuse-prompt <on\|off>` | `IGNIS_REUSE_PROMPT` | `on` | `off`: no prompt checkpoint is captured or reused, and no prefix is shared unless `--reuse-retained-device` or `--reuse-retained-host` gives slots for it. |
| `--reuse-retained-device <n>` | `IGNIS_REUSE_RETAINED_DEVICE` | `0`; `2` for the 27B under the `rtx-24gb` profile, `0` there with `--reuse-prompt off` | Retained slots in VRAM: reserved in the VRAM plan, copied device to device (~0.3 ms), and handed out before any host slot. A card with VRAM to spare can take `--reuse-retained-device 16 --reuse-retained-host 0`. |
| `--reuse-retained-host <n>` | `IGNIS_REUSE_RETAINED_HOST` | two per decode lane of the 27B (16 at its 8), `8` on Flash-Next and on Qwen4-35B-A3B; `0` with `--reuse-prompt off` | Retained slots in one pinned host block reserved at start, ~222 MiB each at the default load (3.5 GiB for 16): no VRAM, so the KV pool gets it; a capture and a claim each cost a PCIe copy (~15–19 ms). Both kinds hold the images of retained checkpoints and shared prefixes. When none is free, retained state gives one up — checkpoints before prefixes, `agent` before `interactive`, then least recently used; when nothing can, the publish or capture is skipped. `--retained-slots` was replaced by these two and now refuses the start. |
| `--reuse-retained-interactive-ttl <secs>` | `IGNIS_REUSE_RETAINED_INTERACTIVE_TTL` | `300` | Idle seconds after which a main-conversation checkpoint in KV-RAM ranks as a subagent's. Needs `--reuse-prompt on`. |

## The 12 GB class

A card below 14 GiB starts on the
[`rtx-12gb` profile](../concepts/profiles.md#rtx-12gb), which derives the
27B's budget from 512 MiB of headroom (`vram.qwen38.headroom_bytes`): the
memory free at the start less 512 MiB, where the larger classes leave
1,200 MiB and the default 1,536 MiB. The load runs one lane drafting with MTP,
so the KV pool takes what the weights, the workspace and that lane leave, and
must hold one 131,072-token context. When it cannot, the load lowers the
context 16,384 tokens at a time and says so in the plan event's `adapted`:
`max_context 131072 -> 98304 (adapt_context_step 16384, one lane)`. What a
real card keeps depends on its desktop:
[on a real 12 GB card](#on-a-real-12-gb-card). A card of
10 or 11 GB is read as the class, and its plan refuses the start at every
context of the ladder, naming the bytes it misses.

The plan of a 12 GB load on the class's own artifact, measured on the RTX
5090 under an explicit 12 GiB budget
(`--profile rtx-12gb --vram-budget-bytes 12884901888`), as its
`ignis.runtime.vram_plan` event gives it:

| Line | Bytes |
|---|---:|
| `weights`: the text scope and the MTP head (the vision tower is in host RAM) | 9,651,141,632 |
| `cuda_context`, measured | 452,161,536 |
| `workspace`: at the 512-token chunk, the vision encoder's share sets it | 302,433,536 |
| `lane_state` | 154,947,584 |
| `residual` | 124,474,800 |
| `hq_residual_window` | 37,879,936 |
| `trellis_workspace` | 32,134,400 |
| `verify_round` | 19,017,436 |
| `decode_graph` | 12,802,060 |
| `sampling` | 579,048 |
| `kv_pool`: 3,346 pages, 214,144 tokens | 2,096,906,240 |
| total, nothing adapted | 12,884,478,208 |

A token of KV costs 9,792 bytes there, not 9,216: the MTP head keeps its own
attention layer in the pool. The pool's floor at 131,072 tokens is 2,053
pages: one sequence, a page for each of the lane's two retained slots, and
the three the head's copies keep back. In an 11 GiB budget the same lines
leave 1,633 pages, 104,512 tokens, so the load passes 114,688 over for
98,304, and its plan's `adapted` says
`max_context 131072 -> 98304 (adapt_context_step 16384, one lane)`. On the
routes an RTX 30 or 40 card runs
([Context and speculation](context-and-speculation.md)), the dense prefill's
89 MB buffer is one line more and takes 142 pages of the pool; the workspace
stays, since at the 512-token chunk the vision encoder's share sets it.
Planned from the RTX 5090's load, with its CUDA context and trellis
workspace, the pool is 205,056 tokens in 12 GiB, where 131,072 tokens still
load; in 11 GiB it is 50 pages, about 31 MB, short of 98,304, and the load
adapts to 81,920. A card whose CUDA context and trellis workspace come to
that much less than the 5090's keeps 98,304.

### On a real 12 GB card

A 12 GB card reads about 12 GiB in all, and `rtx-12gb` derives its budget:
the memory free before the start, as NVML and `nvidia-smi` read it, less
512 MiB. So the context is what the desktop and the other programs on the
card leave.

The first real card measured, an RTX 3060 12 GB under Linux with nothing
else on it ([its report](https://github.com/gpillon/ignis/issues/639#issuecomment-6934724053)), read 11,908 MiB
free at the start and kept 131,072 tokens with nothing adapted, a pool of
2,250 pages, 144,000 tokens. Its plan is the lines above with the dense
prefill's buffer, an RTX 30 or 40 card's one line more, and differs in one:
the CUDA context, which it measured at 114,425,856 bytes, a quarter of the RTX 5090's 452,161,536, and which is
what let 131,072 hold; at the RTX 5090's context the same free memory keeps
98,304. Right after the load the process held 74 to 88 MB less than the
plan's total.

The table is the plan's arithmetic on the RTX 5090's lines, its CUDA
context among them, read under Windows, and in its last column on the RTX
3060's context. Whether the card or the system sets the context, one
reading does not say: a card with a desktop, and cards of the other
generations, are still to report on
[issue #639](https://github.com/gpillon/ignis/issues/639).

| What else holds the card | Free at the start | Context, RTX 50 card | Context, RTX 30 or 40 card | Context at the RTX 3060's CUDA context |
|---|---:|---:|---:|---:|
| nothing: no display on it | 12,032 MiB | 131,072 | 114,688 | 131,072 |
| a light desktop, about 0.3 GB | 11,878 MiB | 114,688 | 98,304 | 131,072 |
| a desktop, about 0.5 GB | 11,704 MiB | 81,920 | 81,920 | 114,688 |
| a desktop, about 0.75 GB | 11,468 MiB | 65,536 | 49,152 | 81,920 |
| a desktop, about 1 GB | 11,233 MiB | 32,768 | 32,768 | 65,536 |
| a desktop, about 1.3 GB | 10,946 MiB | refused | refused | 32,768 |

131,072 tokens need 12,027 MiB free on an RTX 50 card and 12,112 MiB on an
RTX 30 or 40 card, whose dense prefill buffer is one line more, and
11,790 MiB at the RTX 3060's context; each 16,384-token step below needs
about 153 MiB less. The RTX 3060 read 124 MiB less free with nothing on it
than the first row says, and kept 131,072 with 118 MiB to spare. The first two rows are
within 5 MiB of what their context needs on an RTX 50 card: a few MiB more taken and each
keeps one step less; the last misses 16,384 tokens by 10 MiB. Your own figure is `nvidia-smi`'s free memory before the
start, and the load's `ignis.runtime.vram_plan` event says what it kept.

What changes the context:

- **What else is on the card.** Each 153 MiB the desktop and other programs
  give back is a step: a display on another card or on the processor's
  graphics, a browser without hardware acceleration, fewer programs open.
- **`--vram-budget-bytes`.** A budget you name replaces the derived one. A
  budget above the free memory refuses the start (unless
  `--vram-allow-oversubscription`), so it gains at most the 512 MiB of
  headroom, three steps, and gives up what the headroom is for: a desktop
  that grows after the start makes Windows page the card's memory and decode
  collapse ([the VRAM plan](../concepts/vram-plan.md)).
- **A second lane** (`--spec-decode-lanes 2`) costs about 0.87 GB, more than
  five steps, and **DFlash2** about 0.7 GB more than the MTP head
  ([the profile](../concepts/profiles.md#rtx-12gb)): choices for a card with
  room for them.
