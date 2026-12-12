/* ignis kernel leaf: Flash-Next's expert residency, the device side -- OURS (spec
 * flash-next/03, GitHub #301; ADR 0030, ADR 0043, ADR 0044).
 *
 * Every expert projection lives in one pinned, mapped host pool for the life of the model; a
 * fixed set of them lives in eight VRAM slot pools, one per K class (two projection shapes x four
 * K), replaced by recency; prefill misses that find no free slot pass through a staging ring and
 * evict nothing. With rebalancing (`struct ignis_residency_rebalance`) the pools' split follows the
 * decode traffic: their bytes stay the same, cut into extents that move between classes.
 * Residency fills each layer's slot table (`struct ignis_moe_slot`, the table the
 * MoE expert ops read) before the expert op runs, on the same stream, with no host round trip:
 * the miss path is an SM-driven copy from the mapped pool (measured at 88-112% of the copy
 * engine, docs/findings/2026-10-05-expert-miss-path-sm-copy-matches-the-copy-engine.md), so a
 * decode round stays one CUDA graph.
 *
 * The policy is crates/core/src/residency/policy.rs (`ResidencyModel::step`), exactly: a layer
 * step stamps every selected projection with the logical clock; a miss takes a free slot of its
 * class, else (decode) the unpinned slot with the smallest (stamp, key), else (prefill) the
 * staging ring; the next layer's lookahead candidates, rank-ordered, are prefetched the same way,
 * a decode prefetch held to a per-step byte budget that grows with the step's lookahead rows (a
 * candidate that would pass it is skipped) and dropped when no slot is unpinned, a prefill
 * step's taken unbudgeted to its own width. A key is (layer * experts + expert) * 2 + projection;
 * it is also the entry's index in the concatenated slot tables. kernel/tests/
 * test_residency_trace.cu holds this implementation to the policy model's outcomes.
 *
 * One departure in *when*, not *what*: the policy releases a layer's staged projections at the
 * end of its step; here the release (their table entries back to ABSENT) happens at the start of
 * the next step, because the expert op reads them after `ignis_residency_step` returns. When the
 * next step is another layer, the released keys are not its own; when it is the same layer (a
 * forward restarted at that layer), the step treats them as released before it classifies, as
 * the policy would. No outcome differs either way.
 *
 * Between forwards the staging ring holds nothing live (GitHub #558, ADR 0087), so a caller may
 * write it then -- Flash-Next's media encode does: only a prefill step stages (a decode step's
 * miss takes a victim, its prefetch a victim or nothing), a staged projection is read only by the
 * step of its own layer that follows the step that staged it, and a forward's last layer looks
 * ahead at nothing; what that layer staged is released by whichever step runs next, before it
 * classifies. Once the caller's stream has passed the last layer's expert op and
 * `ignis_residency_join` (a step joins its predecessor's fork itself), no copy into the ring is
 * in flight and none of its bytes is read again. With lending (`struct ignis_residency_lend_desc`) the
 * ring may hold LRU slots between a lend and the hand-back: the caller hands back
 * (`ignis_residency_hand_back`) before it writes the ring, and until it has, a prefill step and
 * `ignis_residency_take_ring` are refused.
 *
 * Slot-table rule: a projection that is neither resident nor staged for its layer has the entry
 * `{NULL, 0}` (ignis_moe.h's ABSENT): at creation, after an eviction (written in the same step
 * that hands the slot on) and after its staging is released. The expert ops trap on a selected
 * ABSENT entry in every build, so a stale address is never read as another projection's bytes.
 *
 * Device-only: a desc with `host_pool_bytes` 0 has no host pool. It is for a card that holds every
 * expert (ADR 0045's resident load): each class needs a slot for every projection of it, the loader
 * admits every record from its own buffers (`ignis_residency_admit`, then
 * `ignis_residency_admit_finish`) instead of filling a pool, and from then on no step misses, so
 * none copies anything. A step that would miss anyway is refused with
 * IGNIS_RESIDENCY_STATUS_NO_HOST and changes nothing (its projections stay ABSENT, so an expert op
 * run on it traps); a prefetch places nothing. Nothing stages either, so such a desc may name no
 * staging ring (`staging_half_bytes` 0, GitHub #329): none is then allocated or planned.
 *
 * Pinned keys (GitHub #329 item 12): beside a host pool, a desc may name `pinned` slots per class,
 * and its pool offsets then mark that many keys of each class IGNIS_RESIDENCY_NO_HOST_COPY: the
 * load's pinned hot set, which the host pool holds no copy of. Each class's pool has its `capacity`
 * LRU slots and then its pinned ones; the loader admits every pinned key's record to a pinned slot
 * (`ignis_residency_admit`, then `ignis_residency_admit_finish`) before the warm start and the
 * first step. From then on a pinned key is resident for the life of the residency: a selected one
 * is a hit (counted as one) and nothing else -- never stamped, evicted, staged, prefetched or
 * copied, never counted against its class's LRU, and never in the occupancy, which is the LRU's.
 * Its pool offset is never read. With no slot pinned (every desc that predates them, `pinned` all
 * 0) nothing here differs from a residency without them.
 *
 * Every structure belongs to one `struct ignis_residency`, created at load and freed with the
 * model (no process-wide state; phase 2's model switch is a reload). A step allocates nothing,
 * never synchronizes the host and is capturable in a CUDA graph: the resolve kernels and the
 * demand copy run on the caller's stream; prefetch copies run on a stream residency owns,
 * forked from the caller's stream after the demand copy and joined back by the next step, after
 * its resolve and before its own copies (a split step forks after its demand resolve and runs its
 * prefetch resolve there too, which the next step's resolve waits for; its prefetch copy still
 * waits for the demand copy). A step with a lookahead therefore
 * leaves a fork open until the next step, so call `ignis_residency_join` on the stream (a)
 * before beginning a capture, (b) before ending a capture that stops after such a step, and (c)
 * before launching a captured graph after eager steps. A full forward needs none of it: its last layer has no lookahead and joins the one
 * before.
 *
 * Return 0 on success, -1 on a refused argument or a CUDA error; the reason is in
 * `ignis_residency_last_error()`.
 */
#ifndef IGNIS_RESIDENCY_H
#define IGNIS_RESIDENCY_H

#include <stddef.h>
#include <stdint.h>

#include "ignis_moe.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Classes in crates/core's KClass order: gate/up at K = 2, 2.5, 3, 4, then down at the same. */
#define IGNIS_RESIDENCY_CLASSES 8
#define IGNIS_RESIDENCY_DECODE 0
#define IGNIS_RESIDENCY_PREFILL 1
/* `prefetch_budget_one_row_bytes` meaning "no budget". */
#define IGNIS_RESIDENCY_NO_BUDGET UINT64_MAX
/* A pool offset marking a pinned key: it has no copy in the host pool. */
#define IGNIS_RESIDENCY_NO_HOST_COPY UINT64_MAX
/* The most extents a rebalancing residency cuts its LRU slots into. */
#define IGNIS_RESIDENCY_MAX_EXTENTS 65535u

/* Rebalancing (crates/core/src/residency/policy.rs, `ResidencyModel::set_rebalance`): each class's
 * LRU slots are cut into extents of about `extent_bytes`, and at every `period_rounds`-th decode
 * round (a decode step of layer 0) one extent may move from the class whose demand misses more
 * bytes would save least to the class they would save most, the policy model's rule exactly. The
 * donor's oldest projections leave until the rest fit; those left in the moving extent are copied
 * device to device into the donor's free slots before the step's demand copy (a relocation copy
 * on the caller's stream, launched by the step of layer 0 of a decode round). An extent is the
 * same memory under another class: the pools' bytes never change. `period_rounds` 0 is the fixed
 * split, today's residency exactly: nothing below is read, no extent is made and no launch is
 * added. Not on a device-only residency. */
struct ignis_residency_rebalance {
  uint32_t period_rounds;      /* decode rounds from one check to the next; 0 = off */
  uint32_t ratio_permille;     /* the recipient's cost must reach this many thousandths of the donor's (>= 1000) */
  uint64_t extent_bytes;       /* an extent: as many whole slots of its class as fit (at least one) */
  uint32_t min_slots;          /* LRU slots every class keeps: one decode step's selection and lookahead */
  uint32_t max_slots[IGNIS_RESIDENCY_CLASSES]; /* LRU slots a class can use at most: its projections less
                                                * its pinned ones (create checks it against the K map);
                                                * < 2^20. A class whose capacity passes it (spare slots
                                                * it never fills) gives extents and receives none while
                                                * it does */
  uint32_t min_gain_permille;  /* the floor: the recipient's cost must reach this many thousandths
                                * of the moving extent's bytes (0, none) */
};

/* Lending (crates/core/src/residency/policy.rs, `ResidencyModel::set_lend`; lend.rs): between forwards
 * the staging ring holds nothing live (above), so during decode it may hold LRU slots instead.
 * `slots[c]` LRU slots of class c are cut from the ring's start, class after class, into extents of at
 * most `extent_bytes` (whole slots, at least one); their bytes fit the ring. ignis_residency_lend gives
 * each class its lent slots, free, no more than it has projections outside the pinned hot set beyond its
 * slots now; ignis_residency_hand_back (the hand-back) takes them back: each class's oldest projections by
 * (stamp, key) are evicted until the rest fit its own slots, the survivors in the lent extents are copied
 * VRAM to VRAM into its free own slots, and the lent slots leave it. A lent slot never moves between
 * classes: a rebalancing donor gives its own extents only and keeps `min_slots` of its own slots. All 0:
 * nothing is lent, no table or launch exists for it, and every step is what it was without lending.
 * Not on a device-only residency. Lending makes the pools' slots extents, as rebalancing does, also with
 * `rebalance` off. */
struct ignis_residency_lend_desc {
  uint32_t slots[IGNIS_RESIDENCY_CLASSES]; /* LRU slots per class cut from the ring; all 0 = no lending */
  uint64_t extent_bytes;                   /* a lent extent (and, with rebalance off, an own one): as many
                                            * whole slots of its class as fit, at least one */
};

struct ignis_residency_desc {
  uint32_t layers;
  uint32_t experts;                                  /* <= IGNIS_MOE_MAX_EXPERTS */
  uint32_t capacity[IGNIS_RESIDENCY_CLASSES];        /* slots per class (< 2^20) */
  uint64_t record_bytes[IGNIS_RESIDENCY_CLASSES];    /* one record, a multiple of 16 */
  uint32_t max_tokens;          /* most tokens a step serves: decode lanes or the prefill chunk */
  uint32_t lookahead_width;     /* W: experts taken from each lookahead row; 0 = none */
  uint32_t prefill_lookahead_width; /* the same for a prefill step's rows (<= W); 0 = none */
  uint32_t top_k;               /* experts a token selects: the width of a step's `ids` rows
                                 * (1..IGNIS_MOE_MAX_TOP_K) */
  uint64_t prefetch_budget_one_row_bytes; /* a one-row decode step's prefetch budget, or
                                           * IGNIS_RESIDENCY_NO_BUDGET */
  uint64_t prefetch_budget_per_row_bytes; /* added per further row of a decode step's lookahead
                                           * (a lane, or a verify round's column); the sum
                                           * saturates to no budget (GitHub #306) */
  uint64_t staging_half_bytes;  /* one half of the prefill staging ring (>= the heaviest layer's
                                 * projections outside the pinned hot set, GitHub #858; a
                                 * multiple of 16); a device-only desc may name 0 */
  uint64_t host_pool_bytes;     /* the pinned expert pool; 0: device-only (above) */
  uint32_t copy_blocks;         /* the copy kernel's CTAs; 0 = 16. A prefetch copy on a card with clusters is one
                                 * cluster of at most 8 (launch_plan.h's copy_launch, GitHub #956) */
  uint32_t report;              /* 1: keep each step's outcome for ignis_residency_last_report */
  uint32_t pinned[IGNIS_RESIDENCY_CLASSES]; /* pinned slots per class, past its `capacity` LRU
                                             * slots (above); 0 with no host pool */
  struct ignis_residency_rebalance rebalance; /* all 0: the fixed split */
  struct ignis_residency_lend_desc lend;      /* all 0: nothing lent */
  /* GitHub #934 (ADR 0113): the solo read's loan, the scratch a solo width wider than the prefill
   * chunk adds. One allocation holds [the program's buffers at its chunk | the loan | the ring]:
   * `solo_narrow_bytes`, never lent, which the program carves its call scratch, activations and MoE
   * block in between solo reads (kernel/src/flash_next/program.cu carve_solo); `solo_lent_bytes`,
   * the loan, which a span wider than the chunk carves them over beside the narrow part; then the
   * ring. The loan is lent to the class pools as a group of its own, `solo_lent_slots[c]` LRU slots of
   * class c cut from its start, class after class, as `lend.slots` are cut from the ring's (each
   * group's bytes fit its own memory): ignis_residency_lend_solo gives them, ignis_residency_take_solo
   * hands them back as the ring's hand-back does, and the ring's hand-back before every prefill and
   * encode leaves them lent. So a prompt read at the chunk while lanes write keeps them, and a solo
   * read takes them for its span alone: the program lends them at load and again when each span wider
   * than the chunk ends, before any lane is decode-ready. A loan lent first takes a class's room to
   * fill first. Both byte counts multiples of 256; all 0: no block, the ring alone. Needs lending;
   * not on a device-only residency. */
  uint64_t solo_narrow_bytes;
  uint64_t solo_lent_bytes;
  uint32_t solo_lent_slots[IGNIS_RESIDENCY_CLASSES];
};

#ifdef __cplusplus
static_assert(sizeof(struct ignis_residency_rebalance) == 56 &&
                  offsetof(struct ignis_residency_rebalance, extent_bytes) == 8 &&
                  offsetof(struct ignis_residency_rebalance, max_slots) == 20,
              "ignis_residency_rebalance drifted from crates/core/src/residency/device.rs RebalanceDesc");
static_assert(sizeof(struct ignis_residency_lend_desc) == 40 && offsetof(struct ignis_residency_lend_desc, extent_bytes) == 32,
              "ignis_residency_lend_desc drifted from crates/core/src/residency/device.rs LendDesc");
static_assert(sizeof(struct ignis_residency_desc) == 336 && offsetof(struct ignis_residency_desc, lend) == 248 &&
                  offsetof(struct ignis_residency_desc, solo_narrow_bytes) == 288 &&
                  offsetof(struct ignis_residency_desc, solo_lent_slots) == 304 &&
                  offsetof(struct ignis_residency_desc, prefill_lookahead_width) == 112 &&
                  offsetof(struct ignis_residency_desc, top_k) == 116 &&
                  offsetof(struct ignis_residency_desc, prefetch_budget_one_row_bytes) == 120 &&
                  offsetof(struct ignis_residency_desc, prefetch_budget_per_row_bytes) == 128 &&
                  offsetof(struct ignis_residency_desc, copy_blocks) == 152 &&
                  offsetof(struct ignis_residency_desc, pinned) == 160 &&
                  offsetof(struct ignis_residency_desc, rebalance) == 192,
              "ignis_residency_desc drifted from crates/core/src/residency/device.rs ResidencyDesc");
#endif

/* The device bytes a residency of `desc` reserves at load (ADR 0030 plan lines), each part
 * rounded up to 256 bytes: the class pools (LRU and pinned slots), the staging ring, and
 * everything else (slot tables, the residency map, the LRU stamps, the copy jobs, the lookahead
 * scratch, counters, report). */
struct ignis_residency_plan {
  uint64_t pools;
  uint64_t staging;
  uint64_t tables;
  uint64_t total;
};
int32_t ignis_residency_plan_bytes(const struct ignis_residency_desc *desc,
                                   struct ignis_residency_plan *plan);

struct ignis_residency;

/* Creates a residency with every pool empty and every slot-table entry ABSENT, and allocates
 * the pinned, mapped host pool (`host_pool_bytes`), which the loader then fills. `k2` is the
 * slot tags, `[layers][experts][2]`: each record's expert format's (ignis_moe.h; GitHub #846), a
 * trellis record's 2 K (4, 5, 6 or 8, class projection * 4 + its K's index) or an NVFP4 record's
 * IGNIS_MOE_SLOT_NVFP4 (class projection * 4), one format for every key, two refused by name. And
 * `pool_offsets` each record's offset in the host pool, same order (the binder's expert index);
 * a record of class c is
 * `record_bytes[c]` bytes and 16-byte aligned. An offset of IGNIS_RESIDENCY_NO_HOST_COPY marks a
 * pinned key: each class must mark exactly its `pinned` slots' worth. Device-only
 * (`host_pool_bytes` 0): no host pool, `pool_offsets` is not read (NULL is fine), a class whose
 * capacity is below its projections is refused, and so is any pinned slot. */
int32_t ignis_residency_create(const struct ignis_residency_desc *desc, const uint8_t *k2,
                               const uint64_t *pool_offsets, struct ignis_residency **out);

/* 0 when the residency was created for `experts` experts a layer and `top_k` a token, else -1 with both
 * named: a load whose model has other sizes than its residency's desc would index another layout. */
int32_t ignis_residency_check_router(const struct ignis_residency *r, uint32_t experts, uint32_t top_k);

/* Frees everything `create` reserved; waits for its work first. NULL is a no-op. */
void ignis_residency_free(struct ignis_residency *r);

/* The pinned host pool (host address), `host_pool_bytes` long. */
void *ignis_residency_host_pool(struct ignis_residency *r);

/* Layer `layer`'s slot table: `experts * 2` device entries indexed `expert * 2 + projection`,
 * what ignis_moe_experts_{decode,prefill} take as `slots`. */
const struct ignis_moe_slot *ignis_residency_slot_table(struct ignis_residency *r,
                                                        uint32_t layer);

/* GitHub #856: 1 when every layer's slot table is fixed for the rest of the residency's life: a
 * device-only residency once its admission is finished (ignis_residency_admit_finish), every
 * projection on its slot and none ever moved again. A caller may then run the expert ops on
 * ignis_residency_slot_table with no step at all; a step would only hit, stamp and count, and
 * change no entry. 0 otherwise: beside a host pool, before the admission is finished, and for
 * NULL. */
int32_t ignis_residency_slots_fixed(const struct ignis_residency *r);

/* The optional warm start (spec 03): fills each pool's LRU from `keys`, hottest first, up to its
 * capacity, the hottest admitted the most recent; a resident key (a pinned one too) is skipped.
 * Synchronous; only before the first step, and after the pinned keys' admission. Writes how many
 * were admitted to `*admitted`. */
int32_t ignis_residency_warm_start(struct ignis_residency *r, const uint32_t *keys, uint32_t n,
                                   uint32_t *admitted);

/* Admission, before the first step: device-only (`host_pool_bytes` 0), of every key; beside a
 * host pool, of the pinned keys alone (an unpinned key is refused). Each of the `n` `keys` takes
 * the next free slot of its class (a pinned key, the next pinned slot), its record copied from
 * `src + src_offsets[i]` (host memory, pageable or pinned; `record_bytes` of its class), and its
 * slot-table entry is set. Synchronous; a key already admitted is refused. A residency with
 * neither refuses it. `ignis_residency_admit_finish` then checks that every key to admit was --
 * a step, and a warm start, before it is refused -- and leaves a device-only residency as a warm
 * start of every key would: every slot filled, the earliest admitted the oldest. */
int32_t ignis_residency_admit(struct ignis_residency *r, const uint32_t *keys, uint32_t n,
                              const uint8_t *src, const uint64_t *src_offsets);
int32_t ignis_residency_admit_finish(struct ignis_residency *r);

/* One layer step. `ids` is the router's selection, device int32 `[tokens][top_k]`
 * (decode: one row per lane; prefill: one per token of the chunk). `lookahead_logits` is the
 * next layer's router applied to this layer's MoE input, device fp32 `[tokens][experts]` (the
 * `logits` scratch of ignis_moe_router), or NULL for none (the last layer, or no prefetch):
 * residency ranks each row's top `lookahead_width` experts itself (`prefill_lookahead_width` in
 * a prefill step; its width throughout below), as the router ranks (logits rounded to BF16, a NaN
 * as -inf, ties to the lower id). A step whose width is 0 has no lookahead. `phase` is
 * IGNIS_RESIDENCY_DECODE or _PREFILL. A prefill step while the ring is lent (after ignis_residency_lend,
 * before its ignis_residency_hand_back) would stage over lent slots: it is refused and changes nothing,
 * as the policy model refuses it. The check runs when the step is called, so it does not hold for a
 * prefill step replayed from a captured graph (Flash-Next's prompt chunk graphs, GitHub #878, are
 * captured anew for every chunk, so it runs for each of their steps). */
int32_t ignis_residency_step(struct ignis_residency *r, uint32_t layer, uint32_t phase,
                             const int32_t *ids, uint32_t tokens,
                             const float *lookahead_logits, void *stream);

/* The same step with the lookahead already ranked: device int32 `[rows][stride]`, best first,
 * -1 for a hole; each row's first width (the step's) non-negative entries count. Candidates are
 * taken in rank order: every row's first, then every row's second, ..., a repeat kept where it
 * first appears. NULL for none. */
int32_t ignis_residency_step_ranked(struct ignis_residency *r, uint32_t layer, uint32_t phase,
                                    const int32_t *ids, uint32_t tokens, const int32_t *lookahead,
                                    uint32_t rows, uint32_t stride, void *stream);

/* The same step split in two, so its lookahead -- and the router that computes it -- runs beside
 * the expert op instead of before it. `ignis_residency_step_demand` resolves the selection and
 * queues the demand copy on `stream`: what the expert op needs. With `lookahead_stream` non-NULL
 * and a next layer to look at, it then forks residency's prefetch stream from `stream` and
 * writes it to `*lookahead_stream` (else NULL): the caller launches the lookahead's inputs there
 * (the next layer's router on this layer's MoE input) and then calls
 * `ignis_residency_step_prefetch` (logits, ranked as `ignis_residency_step` ranks them) or
 * `_prefetch_ranked` (as `ignis_residency_step_ranked` takes them), which place the prefetches
 * on that stream and copy them after the demand copy. The outcome is the whole step's. What the
 * caller's lookahead inputs read must stay unchanged until they ran: wait on an event recorded
 * after them before rewriting it. The next step, or `ignis_residency_join`, joins the branch
 * (also when the caller never called a prefetch half). Unlike the whole step, a ranked lookahead
 * with an id outside [0, experts) does not refuse the step: the demand half stands, nothing is
 * prefetched, and the report's status is IGNIS_RESIDENCY_STATUS_INVALID over the demand half's
 * lists and bytes (the only report whose status is not 0 and whose step changed something). */
int32_t ignis_residency_step_demand(struct ignis_residency *r, uint32_t layer, uint32_t phase,
                                    const int32_t *ids, uint32_t tokens, void *stream,
                                    void **lookahead_stream);
int32_t ignis_residency_step_prefetch(struct ignis_residency *r, const float *lookahead_logits,
                                      uint32_t tokens);
int32_t ignis_residency_step_prefetch_ranked(struct ignis_residency *r, const int32_t *lookahead,
                                             uint32_t rows, uint32_t stride);

/* GitHub #306: ignis_residency_step_demand with the router's selection made in the same launch.
 * `logits` is the router's device fp32 `[tokens][experts]` (ignis_moe_router_logits,
 * enqueued just before on `stream`); the step writes the selection ignis_moe_router would write
 * -- the same `ids` and `weights`, bit for bit -- and then resolves it as
 * ignis_residency_step_demand resolves `ids`. The selection is compiled for the geometries
 * ignis_moe.h lists: a residency whose `experts` and `top_k` are another's refuses the call. Everything
 * else is that call's. */
int32_t ignis_residency_step_demand_routed(struct ignis_residency *r, uint32_t layer, uint32_t phase,
                                           const float *logits, int32_t *ids, float *weights,
                                           uint32_t tokens, void *stream, void **lookahead_stream);

/* Joins the prefetch copies of the last step into `stream` (see the capture rules above).
 * Steps do it themselves, after their resolve (GitHub #860). After a capture that failed with a fork
 * open, the caller calls it before the next step: the wait on the dead capture's event fails once
 * and the fork is forgotten either way (its copies never ran), so the steps after it run normally.
 * A step called first may fail on that event after enqueuing its resolve, which has already
 * written the tables: it returns -1 with slots naming bytes no copy wrote. */
int32_t ignis_residency_join(struct ignis_residency *r, void *stream);

/* What residency counted since creation, 1:1 with crates/core's ResidencyCounters; `[class]
 * [phase]`, `[phase]`. Waits for residency's work. `stall_nanos` is the device time of the
 * demand copies -- what the expert op waits for -- from the first block's start to the last
 * block's end, read off %globaltimer by the copy itself; a step with no miss adds nothing. With
 * rebalancing, a decode round's relocation copy, which the expert op waits for too, is timed into
 * the decode stall the same way (a step that moved an extent may add to it with no miss). */
struct ignis_residency_counters {
  uint64_t hits[IGNIS_RESIDENCY_CLASSES][2];
  uint64_t misses[IGNIS_RESIDENCY_CLASSES][2];
  uint64_t prefetch_issued;
  uint64_t prefetch_used;
  uint64_t bytes_moved[2];
  uint64_t stall_nanos[2];
};
int32_t ignis_residency_read_counters(struct ignis_residency *r, struct ignis_residency_counters *out);

/* LRU slots holding a projection, per class (`out[class]`, the order of `capacity`), warm start
 * included, pinned slots not; a filled slot stays filled, an eviction hands it on. Waits for
 * residency's work, like ignis_residency_read_counters. */
int32_t ignis_residency_read_occupancy(struct ignis_residency *r, uint32_t out[IGNIS_RESIDENCY_CLASSES]);

/* LRU slots per class now (`out[class]`): `capacity` until a rebalance moves an extent. Waits for
 * residency's work, like ignis_residency_read_occupancy. `*transfers` (may be NULL): the extents
 * moved since creation. */
int32_t ignis_residency_read_capacity(struct ignis_residency *r, uint32_t out[IGNIS_RESIDENCY_CLASSES],
                                      uint64_t *transfers);

/* Lending's state (ignis_residency_read_lending): the LRU slots each class holds lent now (within
 * its capacity; all 0 unless lent), the lends and hand-backs so far, the projections the hand-backs
 * evicted, and the bytes they copied out of the lent memory, VRAM to VRAM. */
struct ignis_residency_lending {
  uint32_t lent[IGNIS_RESIDENCY_CLASSES];
  uint64_t lends;
  uint64_t hand_backs;
  uint64_t hand_back_evicted;
  uint64_t relocated_bytes;
};
int32_t ignis_residency_read_lending(struct ignis_residency *r, struct ignis_residency_lending *out);

/* Lending (struct ignis_residency_lend_desc): gives each class the ring's lent slots, as above, on
 * `stream`, and returns once it has run. `stream` is the one the steps run on, so the lend follows the last forward
 * by construction. Between forwards only (after a forward's last layer, or before the first step),
 * never inside a capture; nothing while lent already. Refused without lending. A lend whose kernel was
 * launched counts as lent even when the wait for it fails: the ring may hold lent slots, so a prefill
 * step stays refused until a hand-back has run. */
int32_t ignis_residency_lend(struct ignis_residency *r, void *stream);

/* The hand-back: takes the ring's lent slots back, as above, on `stream` (the steps' stream, as for the
 * lend), and returns once it has run, so the ring is free to stage into or for an encode to write; the
 * solo read's loan stays lent (GitHub #934). Between
 * forwards only, never inside a capture; before a prefill step and before an encode writes the ring
 * whenever memory is lent: until it has run, both are refused (a prefill step above,
 * ignis_residency_take_ring below). Nothing while nothing is lent, and without lending. A hand-back that
 * fails leaves the memory lent. Its copies out of the ring are timed into the prefill stall, as a
 * demand copy is (the prefill or the encode it precedes waits for them). With `report`, layer 0's
 * report then holds the hand-back's evictions (in processing order), every other list empty. */
int32_t ignis_residency_hand_back(struct ignis_residency *r, void *stream);

/* Before a caller writes the staging ring between forwards (Flash-Next's media encode, ADR 0087):
 * joins the last step's prefetch copies into `stream`, as ignis_residency_join, so no copy into the
 * ring is in flight. Refused while the ring is lent (hand it back first, ignis_residency_hand_back): it
 * then joins nothing and the caller must not write the ring. */
int32_t ignis_residency_take_ring(struct ignis_residency *r, void *stream);

/* GitHub #934: the solo read's block (struct ignis_residency_desc's solo_narrow_bytes): its base, the
 * bytes the program's buffers take at its prefill chunk, never lent, and those and the loan, which
 * its buffers at the solo width take. Refused on a residency with no block. */
int32_t ignis_residency_solo_block(const struct ignis_residency *r, void **base, uint64_t *narrow_bytes,
                                   uint64_t *wide_bytes);

/* GitHub #934: before a program carves its buffers at the solo width over the block's loan (a span
 * wider than its chunk): the loan's lent slots handed back as ignis_residency_hand_back hands back the
 * ring's (its evictions, its copies, its report), when lent, then the last step's prefetch copies
 * joined into `stream`, as ignis_residency_take_ring. Between forwards only, never inside a capture.
 * Refused on a residency with no block; a hand-back that fails leaves the loan lent, and the caller
 * must not write it. */
int32_t ignis_residency_take_solo(struct ignis_residency *r, void *stream);

/* GitHub #934: the loan's slots lent to the class pools again, free, as ignis_residency_lend lends the
 * ring's: at load, and when a span the loan was taken for ends, before any lane is decode-ready.
 * Nothing while lent already. Refused on a residency with no block. A lend whose kernel was launched
 * counts as lent even when the wait for it fails. */
int32_t ignis_residency_lend_solo(struct ignis_residency *r, void *stream);

/* The counters, the slots in use, the LRU slots per class, the extents moved and lending's totals,
 * mirrored in host memory a host reader reads with no CUDA call and no wait. */
struct ignis_residency_mirror {
  struct ignis_residency_counters counters;
  uint32_t in_use[IGNIS_RESIDENCY_CLASSES];
  uint32_t capacity[IGNIS_RESIDENCY_CLASSES];
  uint64_t transfers;
  uint64_t lent_bytes;       /* the bytes of the LRU slots lent now */
  uint64_t lends;
  uint64_t hand_backs;
  uint64_t hand_back_evicted; /* projections the hand-backs evicted */
  uint64_t relocated_bytes;   /* bytes the hand-backs copied out of the lent memory */
};

/* Mirrors into `host`, which the caller owns and keeps past ignis_residency_free: the call
 * page-locks and maps it (free unregisters it) and fills it with what residency holds now, the
 * warm start included; from then on the last layer of every step that runs writes the totals and
 * the slots in use there, and every demand copy its phase's stall, each 8-byte counter whole, so
 * every counter a reader sees only grows. A refused step writes nothing. The LRU slots per class
 * and the extents moved are written by a rebalance that moves an extent alone, the slots before
 * the count; a lend and a hand-back write the slots in use, the LRU slots per class and lending's
 * fields, the counts last, and a hand-back's copies the prefill stall; nothing else writes the LRU
 * slots per class or lending's fields (ADR 0107). Only before the first step: a captured graph
 * keeps the step's arguments. */
int32_t ignis_residency_set_mirror(struct ignis_residency *r, struct ignis_residency_mirror *host);

/* The outcome of the last step of `layer` (needs `report` at creation; tests: a captured round
 * leaves one per layer). `status` is 0, 1 + the class a
 * decode step was refused for (its misses outnumber the class's free and unpinned slots; the
 * step changed nothing, so its missing projections stay ABSENT and an expert op run on it
 * traps), or
 * IGNIS_RESIDENCY_STATUS_INVALID for an expert id outside [0, experts) (the step changed nothing,
 * but for a split step's lookahead: see ignis_residency_step_demand), or
 * IGNIS_RESIDENCY_STATUS_NO_HOST for a device-only step that would miss (it changed nothing). The six lists -- hits,
 * prefetch hits, misses, evictions, prefetches, dropped -- go to `entries`, list `l` at
 * `entries + l * capacity`, each entry a key with bit 31 set for a staging admission (misses,
 * prefetches); hits, prefetch hits and misses are in key order, the rest in processing order.
 * A list longer than `capacity` is refused, and so is one longer than the 4 x experts entries
 * residency keeps a list (a rebalance evicting a whole extent of more slots than that counts
 * them all). Waits for residency's work. */
#define IGNIS_RESIDENCY_LISTS 6
#define IGNIS_RESIDENCY_STATUS_INVALID 0x100u
/* A device-only residency's step that would miss: refused, nothing changed (see above). */
#define IGNIS_RESIDENCY_STATUS_NO_HOST 0x200u
#define IGNIS_RESIDENCY_STAGING_BIT 0x80000000u
struct ignis_residency_report {
  uint32_t status;
  uint32_t count[IGNIS_RESIDENCY_LISTS];
  uint32_t reserved;
  uint64_t bytes_moved;
};
int32_t ignis_residency_last_report(struct ignis_residency *r, uint32_t layer,
                                    struct ignis_residency_report *head, uint32_t *entries,
                                    uint32_t capacity);

/* Where the pools and the ring sit (tests: every non-ABSENT entry must point inside them). */
struct ignis_residency_layout {
  const void *pool[IGNIS_RESIDENCY_CLASSES];
  uint64_t pool_bytes[IGNIS_RESIDENCY_CLASSES];
  const void *ring;
  uint64_t ring_bytes;
};
int32_t ignis_residency_get_layout(struct ignis_residency *r, struct ignis_residency_layout *out);

/* Thread-local message from the most recent failed call. Never NULL. */
const char *ignis_residency_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* IGNIS_RESIDENCY_H */
