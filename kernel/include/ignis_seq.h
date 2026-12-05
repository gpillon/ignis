/* ignis kernel leaf: sequence handle flat C ABI (ADR 0009, GitHub #55).
 *
 * A request owns real device state: KV pages from the vendored paged KV
 * pool (`core/paged_kv_cache.h`) and a GDN slot (recurrent state + conv
 * taps) from the vendored linear-attention state pool
 * (`core/linear_attention_state.h`, ADR 0010). One logical slot index
 * addresses both pools for a sequence: the KV pool's block-table row and
 * the GDN pool's state slot are the same number, so `ignis_seq_alloc`
 * hands out one slot that owns both.
 *
 * `ignis_seq_pool_create` builds the two device-resident pools once, sized
 * by `kv_page_group_count` (a physical KV page count the caller already
 * sized -- typically from `ignis_paged_kv_page_budget`, ignis_paged_kv_budget.h)
 * and `max_context_tokens` (the largest single-sequence KV reservation, via
 * the vendored `pages_for_tokens`). `ignis_seq_alloc` / `ignis_seq_release`
 * then draw from and return to that fixed pool -- no device allocation on
 * the request path.
 *
 * A freshly allocated sequence's KV pages, GDN slot (recurrent state + conv
 * taps) and penalty-count buffer (P3-03, GitHub #99: one int32 per vocab
 * entry, read and updated by device-side sampling's presence/frequency
 * penalties) are zeroed before the handle is returned, so a released and
 * re-allocated sequence never observes another request's state.
 *
 * A sequence can also leave the GPU and come back (P4-06, GitHub #124, ADR
 * 0024): `ignis_seq_snapshot_size` reports what a whole-sequence snapshot
 * costs as the sequence stands, `ignis_seq_snapshot` writes exactly that
 * many bytes of an opaque self-describing blob into a caller-provided host
 * region, and `ignis_seq_restore` validates the blob's own header before it
 * writes any of it into a sequence. What crosses this boundary is a size
 * and a format version -- the leaf's state-section table stays internal
 * (kernel/include/ignis_seq_sections.h).
 *
 * Sibling sequences that share a prompt head share its **pages** rather than
 * re-prefilling them (P4-10, GitHub #126, ADR 0024):
 * `ignis_seq_prefix_publish` hands a sequence's leading pages to a leaf-owned
 * refcount, and `ignis_seq_alloc_shared` gives a claimant those same physical
 * pages plus a device-to-device clone of the mutable state. Neither direction
 * crosses PCIe, which is what separates it from the snapshot path above.
 * Snapshotting a claimant materializes those shared pages into its standalone
 * host blob; restoring into a claimant is still refused.
 *
 * A *later* request whose prompt extends an earlier one's resumes from a
 * **prompt checkpoint** rather than re-prefilling it (GitHub #186, ADR
 * 0029): `ignis_seq_checkpoint_capture` reads a live sequence's whole state
 * at its generation opener into a device image that outlives it, and
 * `ignis_seq_alloc_from_checkpoint` stands a new sequence up on it. It is
 * the shared-prefix mechanism plus the one thing that mechanism cannot
 * carry: the opener does not fall on a page boundary, so the partial page it
 * ends inside is *copied* rather than shared, while every whole page below
 * it is the shared prefix's and is shared as always.
 *
 * Rust bindings: crates/core/src/seq.rs (keep 1:1).
 */
#ifndef IGNIS_SEQ_H
#define IGNIS_SEQ_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* A call that succeeds returns 0. A bad argument or pool exhaustion
 * returns -1 (see ignis_seq_last_error). A not-yet-implemented entry point
 * returns this instead. */
#define IGNIS_SEQ_ERR_NOT_IMPLEMENTED (-2)

/* ignis_seq_snapshot only: the sequence is mid-chunk, so its sections are
 * not mutually consistent and there is nothing coherent to capture (ADR
 * 0018 / 0024). Distinct from -1 because it is not a caller mistake about
 * arguments -- the same call succeeds once the in-flight chunk completes,
 * which is what an evicting scheduler waits for (GitHub #125). */
#define IGNIS_SEQ_ERR_NOT_AT_BOUNDARY (-3)

/* ignis_seq_restore only: the blob is not one this leaf can restore -- a
 * foreign buffer, a stale format version, a size that disagrees with the
 * blob's own header, or a geometry the target sequence does not match. The
 * target sequence is left untouched. Distinct from -1 so a host tier can
 * discard the blob and re-prefill rather than treat it as a bug in its own
 * call. */
#define IGNIS_SEQ_ERR_BAD_SNAPSHOT (-4)

/* ignis_seq_restore only: the target sequence holds a shared prefix (P4-10,
 * GitHub #126), whose pages cannot be overwritten by a standalone blob.
 * Snapshot size/write materialize shared pages since GitHub #190. Distinct
 * from -1 because the call is well formed -- it is the restore target, not
 * the arguments, that cannot accept the transfer. */
#define IGNIS_SEQ_ERR_SHARED_PREFIX (-5)

/* ignis_host_pinned_alloc only: the KV-RAM arena holds no free span long
 * enough for the request (GitHub #213). Distinct from -1 because nothing is
 * wrong -- the arena is merely full or fragmented, and the same call
 * succeeds once the host tier has given blobs back. A caller that cannot
 * free any turns the spill or evict away instead of failing the request. */
#define IGNIS_SEQ_ERR_NO_HOST_ROOM (-6)

/* Opaque device-resident pool of sequence state (never dereferenced across
 * the boundary). Allocated by ignis_seq_pool_create, destroyed by
 * ignis_seq_pool_free. */
struct ignis_seq_pool;

/* Opaque sequence handle: one slot's KV allocation + GDN state. Allocated
 * by ignis_seq_alloc, destroyed by ignis_seq_release. */
struct ignis_seq;

/* Opaque shared prefix: physical KV pages a leaf-owned refcount keeps alive,
 * plus a device-resident image of the mutable state at the prefix's end
 * (P4-10, GitHub #126, ADR 0024). Published from a live sequence by
 * ignis_seq_prefix_publish, claimed by ignis_seq_alloc_shared, released by
 * ignis_seq_prefix_release. */
struct ignis_seq_prefix;

/* Opaque prompt checkpoint: one reference to the shared prefix below a
 * generation opener, plus device images of the mutable state at the opener
 * and of the partial page the opener ends inside (GitHub #186, ADR 0029).
 * Captured from a live sequence by ignis_seq_checkpoint_capture, claimed by
 * ignis_seq_alloc_from_checkpoint, released by ignis_seq_checkpoint_release. */
struct ignis_seq_checkpoint;

/* The KV cache storage format a pool stores its rows in (ADR 0022, GitHub
 * #122). Fixed for the life of a model load: it decides the pool's planes,
 * and so how many bytes one sequence-token costs and how many tokens a byte
 * budget holds.
 *
 * Rust binding: `ignis_core::kv_format::KvFormat::abi_code` (keep 1:1). */
enum ignis_kv_format {
  /* Unquantized BF16 K/V rows: one plane per role per GQA layer, of
   * `[head_dim, kPagedKVPageSize, num_kv_heads]`. 65,536 bytes per
   * sequence-token at the 27B geometry. */
  IGNIS_KV_FORMAT_BF16 = 0,
  /* hq-e8-2b (`ops/kernel/hq_codec.cuh`): two U8 planes per role per GQA
   * layer -- a `[kHqRowBudgetBytes=64, kPagedKVPageSize, num_kv_heads]` code
   * plane and a `[kHqMetaBytes=8, ...]` metadata plane. Every (token, KV
   * head) row occupies exactly those fixed budgets, so page addressing and
   * capacity math are unchanged; 9,216 bytes per sequence-token, 7.11x
   * denser than BF16. */
  IGNIS_KV_FORMAT_HQ_E8_2B = 1
};

/* The geometry a sequence-state pool is built from. KV pages carry
 * `kv_format`'s planes per GQA layer (see enum ignis_kv_format), addressed
 * by `core/paged_kv_cache.h`'s page-major layout; the GDN pool is
 * `gdn_num_layers` layers of `[gdn_conv_channels]` conv taps (4-wide causal
 * conv, the model's fixed kernel width) and `gdn_value_heads` fp32
 * `[gdn_head_dim, gdn_head_dim]` recurrent state matrices (mirrors
 * ninfer::LinearAttentionStatePoolSpec; the reference's GDN recurrence is
 * square: value_head_dim == key_head_dim == gdn_head_dim). */
struct ignis_seq_pool_spec {
  uint32_t num_kv_heads;
  uint32_t head_dim;
  /* One of enum ignis_kv_format. Rejected if it is neither. */
  int32_t kv_format;
  /* Physical KV page count this pool holds -- the caller sizes this
   * (typically from ignis_paged_kv_page_budget against the VRAM left after
   * weights), not derived here. */
  uint32_t kv_page_group_count;
  /* The largest single sequence's KV reservation, in tokens; sets the
   * block-table's logical-page capacity (ninfer::pages_for_tokens). */
  uint32_t max_context_tokens;
  /* Max concurrent sequences: the KV pool's block-table row count and the
   * lanes of the GDN pool (the same number addresses both). The GDN pool
   * holds `retained_slot_count` more slots past them. */
  uint32_t slot_count;
  uint32_t gdn_num_layers;
  uint32_t gdn_conv_channels;
  uint32_t gdn_value_heads;
  uint32_t gdn_head_dim;
  /* The model's vocabulary size (P3-03, GitHub #99): sizes each slot's
   * presence/frequency penalty count buffer (one int32 per vocab entry).
   * Must match the model the pool's sequences are stepped with. */
  uint32_t vocab;
  /* One of enum ignis_speculative_backend (ignis_model.h; 0 = none). Under
   * IGNIS_SPECULATIVE_DFLASH2 every slot also owns the DFlash2 drafter's
   * per-sequence state (P5-03, GitHub #152): its sliding BF16 K/V window
   * (5 layers x 2048 x 8 KV heads x 128 x K+V = 40 MiB), zeroed at
   * ignis_seq_alloc. It is a state section like the GDN slot, so snapshot,
   * restore and the prefix clone carry it, and a blob taken on a pool with the drafter is
   * refused by one without it and vice versa. IGNIS_SPECULATIVE_VERIFY_ONLY
   * (P5-04, GitHub #153) owns no per-slot state and adds no section.
   * IGNIS_SPECULATIVE_MTP (GitHub #620) is the Qwen 3.8-27B's MTP head: the
   * pool stores the head's attention state as one more attention layer,
   * the last of `kv_num_layers`, and every slot owns the continuation
   * hidden (one BF16 vector of the model's hidden width), zeroed at
   * ignis_seq_alloc; under hq-e8-2b the head's layer keeps ring words of its
   * own. Snapshot, restore, a retained slot, a prefix and a checkpoint carry
   * that state (GitHub #622, the section table,
   * ignis_seq_sections.h). Flash-Next's MTP pool names no backend (0): its head's
   * layer is one more of `kv_num_layers` and nothing else. Must match the
   * speculative backend of the model the pool's sequences are stepped with. */
  int32_t speculative_backend;
  /* Retained slots beside the lanes (GitHub #211, ADR 0030): places for one
   * mutable-state image each -- a lane's own state, GDN conv and recurrent
   * state, penalty counts, under DFLASH2 the drafter's window,
   * and under hq-e8-2b the residual window (GitHub #257) -- with no KV
   * block-table row. `ignis_seq_alloc` never hands
   * one to a sequence; `ignis_seq_retained_store` / `_load` move a lane's
   * state in and out. 0 reserves none. */
  uint32_t retained_slot_count;
  /* Retained slots on the host (GitHub #281, ADR 0030): the same images,
   * kept in one pinned host block reserved at pool create -- one packed
   * clone image (`ignis_seq_prefix_clone_layout`) per slot -- instead of the
   * device state arenas. They follow the device slots: retained slot `r` is
   * a device slot for `r < retained_slot_count` and a host slot up to
   * `retained_slot_count + retained_host_slot_count`. A capture into one and
   * a claim from one cross PCIe, synchronized; the object's KV pages stay in
   * the device pool either way. 0 reserves none. */
  uint32_t retained_host_slot_count;
  /* The attention layers whose K/V the pool stores, one plane run each (the
   * topology's attention-layer count, GitHub #302): 16 on Qwen 3.8-27B, 12
   * on Flash-Next. 1..16, and 2..17 under IGNIS_SPECULATIVE_MTP, whose last
   * layer is the MTP head's (GitHub #620); the hq-e8-2b residual window and
   * a blob's geometry follow it. */
  uint32_t kv_num_layers;
  /* Flash-Next's QSA indexer section (GitHub #302), one per attention
   * layer, or 0 and 0 for none (the 27B): the BF16 elements of one
   * compressed block key, and the tokens a block compresses (a divisor of
   * the 64-token KV page). Complete blocks' keys live beside the KV pages,
   * `64 / indexer_compress_tokens` per physical page; the incomplete
   * block's raw keys, up to `indexer_compress_tokens - 1`, per slot. */
  uint32_t indexer_key_dim;
  uint32_t indexer_compress_tokens;
  /* Flash-Next's n-gram embedding conv state (GitHub #302), per slot: its
   * past input columns of `ngram_conv_channels` BF16 each, or 0 and 0 for
   * none. */
  uint32_t ngram_conv_columns;
  uint32_t ngram_conv_channels;
  /* GitHub #812: under IGNIS_SPECULATIVE_DFLASH2, the drafter whose window every slot keeps
   * (ignis_dflash2.h): its layers, positions and key heads. NULL is Qwen3.8-27B's; one no
   * operation runs is refused by name. Not read under any other backend. Not owned: read at
   * the call. Appended at the end: the struct grew by its padding and a pointer. */
  const struct ignis_dflash2_geometry *dflash2;
  /* A pool with either section holds no retained slot and takes no
   * snapshot, clone or prefix: those carry the sections the table in
   * ignis_seq_sections.h lists, and these are not in it yet (spec
   * flash-next/05). */
};
#ifdef __cplusplus
static_assert(sizeof(struct ignis_seq_pool_spec) == 88 && offsetof(struct ignis_seq_pool_spec, dflash2) == 80,
              "ignis_seq_pool_spec drifted from crates/core/src/seq.rs IgnisSeqPoolSpec");
#endif

struct ignis_seq_pool_stats {
  uint32_t kv_page_group_count;
  uint32_t kv_entitled_pages;
  uint32_t kv_free_pages;
  /* Bytes of one physical KV page across every plane of every GQA layer --
   * K and V under BF16, their code and metadata planes under hq-e8-2b. */
  uint64_t kv_page_bytes;
  uint32_t logical_page_capacity;
  uint32_t slot_count;
  uint32_t free_slot_count;
  /* The format the pool stores rows in (enum ignis_kv_format). */
  int32_t kv_format;
  /* Bytes one sequence-token costs across every GQA layer and both roles,
   * derived from the planes the pool actually planned (kv_page_bytes /
   * kPagedKVPageSize) -- not a per-format constant. */
  uint64_t kv_bytes_per_token;
  /* Resident sequence-tokens the whole pool holds: kv_page_group_count *
   * kPagedKVPageSize. Derived from the byte budget the caller sized the
   * pool with and the format in force, which is the number a load reports
   * (GitHub #122). */
  uint64_t kv_token_capacity;
  /* The KV arena's device bytes: every plane and the block tables
   * (GitHub #210). */
  uint64_t kv_arena_bytes;
  /* Every lane's mutable state on the device: the GDN state arena, the
   * penalty counts and, under DFLASH2, the drafter's window (GitHub #210), under MTP the continuation hidden (GitHub
   * #620) -- the retained slots' share of those arenas excluded. */
  uint64_t lane_state_bytes;
  /* The device retained slots (GitHub #211): how many, what one slot's state
   * occupies, and `retained_slot_count * slot_state_bytes`. The host ones
   * (GitHub #281) are counted below, apart. */
  uint32_t retained_slot_count;
  uint64_t slot_state_bytes;
  uint64_t retained_state_bytes;
  /* The hq-e8-2b residual window (GitHub #257, spec runtime/06): the exact
   * sink and recent-ring K/V rows and the ring's validity words of every
   * slot, lanes and device retained slots alike (a host slot's window rides in
   * its image) -- its own plan line, in none of the
   * lines above (`slot_state_bytes` leaves it out, so nothing counts it
   * twice). 0 on a BF16 pool. */
  uint64_t hq_residual_bytes;
  /* The host retained slots (GitHub #281): how many, and the pinned host
   * block holding their images -- host memory, in none of the device lines
   * above. */
  uint32_t retained_host_slot_count;
  uint64_t retained_host_bytes;
  /* Flash-Next's sections (GitHub #302), 0 without them: the indexer's
   * block keys and tails, and the n-gram conv state. */
  uint64_t indexer_bytes;
  uint64_t ngram_conv_bytes;
};

/* What a pool built from a spec occupies, planned without building it
 * (GitHub #210): the same layout `ignis_seq_pool_create` allocates. */
struct ignis_seq_pool_plan {
  /* = ignis_seq_pool_stats::kv_arena_bytes of the built pool. */
  uint64_t kv_bytes;
  /* = ignis_seq_pool_stats::lane_state_bytes of the built pool. */
  uint64_t lane_state_bytes;
  /* = ignis_seq_pool_stats::slot_state_bytes and ::retained_state_bytes of
   * the built pool (GitHub #211). */
  uint64_t slot_state_bytes;
  uint64_t retained_state_bytes;
  /* = ignis_seq_pool_stats::hq_residual_bytes of the built pool (GitHub
   * #257). */
  uint64_t hq_residual_bytes;
  /* = ignis_seq_pool_stats::retained_host_bytes of the built pool (GitHub
   * #281): pinned host memory, not device. */
  uint64_t retained_host_bytes;
  /* = ignis_seq_pool_stats::indexer_bytes and ::ngram_conv_bytes of the
   * built pool (GitHub #302). */
  uint64_t indexer_bytes;
  uint64_t ngram_conv_bytes;
};

struct ignis_seq_stats {
  int32_t slot;
  /* Pages, and tokens, of this sequence's whole history -- the shared
   * prefix's pages included, since its block-table row addresses those too
   * (P4-10, GitHub #126). */
  uint32_t page_entitlement;
  uint32_t mapped_pages;
  uint64_t token_capacity;
  /* How many of `mapped_pages` belong to a shared prefix rather than to this
   * sequence: 0 for a sequence that prefilled its own head. The pool is
   * charged for these once, not once per claimant. */
  uint32_t shared_pages;
  /* The program-wide frontier: tokens the sequence has consumed, prompt and
   * every committed token included (P5-04, GitHub #153: what a verify
   * round's stop-aware commit is measured against -- it equals the emitted
   * length, never runs past it). */
  uint64_t position;
};

/* Build the two device-resident pools from `spec` (and, under a speculative
 * backend, the drafter's window for every slot). Returns 0
 * and a handle in `*out_pool` on success. Returns -1 (see
 * ignis_seq_last_error) on a null argument, a non-positive geometry field,
 * or an unknown speculative backend. */
int32_t ignis_seq_pool_create(const struct ignis_seq_pool_spec *spec,
                               struct ignis_seq_pool **out_pool);

/* Plan the pool `spec` describes without allocating anything (GitHub #210):
 * the load's VRAM plan sizes the KV pool from it before any pool exists.
 * Refuses exactly the specs `ignis_seq_pool_create` refuses. Returns 0 and
 * fills `*out` on success, -1 otherwise (see ignis_seq_last_error). */
int32_t ignis_seq_pool_plan(const struct ignis_seq_pool_spec *spec,
                            struct ignis_seq_pool_plan *out);

/* Pool-wide geometry + live usage (the "runtime reports page geometry"
 * surface the scheduler's KV pool sizes from). Returns 0 on success, -1 on
 * a null argument. */
int32_t ignis_seq_pool_stats(const struct ignis_seq_pool *pool,
                              struct ignis_seq_pool_stats *out_stats);

/* Release a pool handle. Every sequence drawn from it must already be
 * released. NULL is a no-op. */
void ignis_seq_pool_free(struct ignis_seq_pool *pool);

/* Reserve a slot: KV pages for `context_tokens` (ninfer::pages_for_tokens)
 * plus the slot's GDN state, all zeroed before return. Returns 0 and a
 * handle in `*out_seq` on success. Returns -1 (no sequence produced; see
 * ignis_seq_last_error) on a null argument, `context_tokens == 0`, a
 * `context_tokens` beyond `max_context_tokens`, or pool exhaustion (no
 * free slot, or not enough free KV pages) -- the pool is left unchanged on
 * failure. */
int32_t ignis_seq_alloc(struct ignis_seq_pool *pool, uint32_t context_tokens,
                         struct ignis_seq **out_seq);

/* Release a sequence: returns its KV pages and slot to `pool`, which must
 * be the pool `seq` was allocated from. A NULL `seq` is a no-op. */
void ignis_seq_release(struct ignis_seq_pool *pool, struct ignis_seq *seq);

/* Statistics of a live sequence. Returns 0 on success, -1 on a null
 * argument. */
int32_t ignis_seq_stats(const struct ignis_seq *seq, struct ignis_seq_stats *out_stats);

/* The token the sequence's next decode round consumes and emits -- the
 * successor its prefill or its last round drew -- or -1 for a null sequence
 * or one not prefilled yet (GitHub #302: a Flash-Next round needs each
 * lane's n-gram rows for it, hashed on the host before the round). */
int32_t ignis_seq_pending_token(const struct ignis_seq *seq);

/* --- the windowed transfer (spec vram-budget/03, ADR 0045) ----------------
 *
 * ADR 0024's "partial extent": a blob moved a window at a time, so that the
 * disk tier (KV-disk) can carry it through a two-window pinned staging and
 * the model never waits on a copy. ignis_seq_snapshot, ignis_seq_restore,
 * ignis_seq_checkpoint_snapshot and ignis_seq_prefix_snapshot take one of
 * these; a NULL pointer is the whole-blob call they always were.
 *
 * The bytes are the blob's: windows laid end to end are the whole call's
 * blob, byte for byte, whatever their size. A window's copies are *issued*
 * on `stream` and the call returns: the caller fences the stream
 * (ignis_seq_pool_fence) before it reads a snapshot window or reuses a
 * restore window's source. */
struct ignis_seq_transfer {
  /* The window: `bytes` bytes of the blob from `offset`. offset + bytes must
   * not pass the blob's size. */
  uint64_t offset;
  uint64_t bytes;
  /* The whole blob's size. A restore refuses a blob whose own header says
   * otherwise (the whole call checks `src_bytes` the same way); a snapshot
   * refuses one whose size has changed since the caller asked. */
  uint64_t blob_bytes;
  /* The cudaStream_t the copies go on -- the pool's own
   * (ignis_seq_pool_transfer_stream) for a transfer the model must not wait
   * on. NULL is the default stream. */
  void *stream;
};

/* The pool's transfer stream, as `ignis_seq_transfer::stream` takes it:
 * created with the pool and non-blocking, so neither the default stream nor
 * the model's waits on a window in flight. NULL for a null pool. */
void *ignis_seq_pool_transfer_stream(const struct ignis_seq_pool *pool);

/* A fence after everything issued on `stream` so far: 0 and its id in
 * `*out_fence`, -1 on a null argument or a failed event record. */
int32_t ignis_seq_pool_fence(struct ignis_seq_pool *pool, void *stream, uint64_t *out_fence);

/* Whether `fence` has passed: 1 once every copy before it landed (the fence
 * is then retired and its id means nothing more), 0 while one has not, -1
 * for an unknown fence or a failed copy (see ignis_seq_last_error). Never
 * blocks. */
int32_t ignis_seq_pool_fence_query(struct ignis_seq_pool *pool, uint64_t fence);

/* Block until `fence` has passed and retire it: 0, or -1 as above. For a
 * caller that must not let go of memory a copy still touches. */
int32_t ignis_seq_pool_fence_wait(struct ignis_seq_pool *pool, uint64_t fence);

/* --- state transfer (P4-06, GitHub #124, ADR 0024) -----------------------
 *
 * On ADR 0016: it rules that "later phases add fields, not parameters and
 * not entry points", and names G4's snapshot controls as an example. That
 * rule is about per-call *modulation* -- a prefill route, a compute policy,
 * sampling parameters -- which is what would otherwise multiply parameters
 * or `_ex` entry points. These two additions are neither. The `pool` handle
 * is the storage the call operates on, which every other sequence entry
 * point here already takes (ignis_seq_alloc, ignis_seq_release,
 * ignis_seq_pool_stats); and a size query and a version are queries with
 * nothing to modulate, so an options struct would have no field to carry.
 * Snapshot controls, when a phase needs one, still go in a struct. Nothing
 * called either entry point before this change, so per ADR 0016 the Rust
 * binding moves with it and no wrapper is kept.
 */

/* The snapshot blob format version this leaf writes and accepts. One of the
 * two things state transfer exposes across this boundary; the other is the
 * size below. A blob written under a different version is refused by
 * ignis_seq_restore, never reinterpreted, so a caller that persists blobs
 * across builds records this alongside them. */
uint32_t ignis_seq_snapshot_format_version(void);

/* The blob layout version `pool` writes and accepts (GitHub #303): per model
 * family -- the 27B's above, or Flash-Next's own numbering for a pool with
 * its indexer and n-gram sections. 0 for a null pool. */
uint32_t ignis_seq_pool_snapshot_format_version(const struct ignis_seq_pool *pool);

/* Bytes ignis_seq_snapshot would write for `seq` as it stands now.
 *
 * A whole-sequence figure: its written KV history (not its whole
 * reservation), its GDN recurrent state and conv taps, its penalty-count
 * row and its progress scalars, plus the blob's own header. It therefore
 * grows with the sequence, and a caller sizes its host region per snapshot
 * rather than once per pool.
 *
 * Returns 0 and the size in `*out_bytes`. Returns -1 on a null argument or
 * a sequence that is not `pool`'s (see ignis_seq_last_error), and
 * IGNIS_SEQ_ERR_NOT_AT_BOUNDARY if `seq` is mid-chunk. A sequence holding a
 * shared prefix is materialized: the blob contains those shared pages too. */
int32_t ignis_seq_snapshot_size(const struct ignis_seq_pool *pool, const struct ignis_seq *seq,
                                 uint64_t *out_bytes);

/* Write `seq`'s whole device state into `dst` as an opaque, self-describing
 * blob of exactly the size ignis_seq_snapshot_size reports.
 *
 * The blob is opaque: its layout is the leaf's, it carries its own header,
 * and the only valid thing to do with it is hand it back to
 * ignis_seq_restore on a pool of the same geometry. `dst` is any host
 * region of at least that many bytes (pinned memory is faster, and is what
 * the host tier uses, GitHub #125); the call is synchronous -- it returns
 * with every byte already in `dst`.
 *
 * A snapshot is taken only at a **chunk boundary**: mid-chunk the
 * sequence's sections are not consistent with one another, so the call is
 * refused with IGNIS_SEQ_ERR_NOT_AT_BOUNDARY rather than capturing state
 * that would restore into a subtly wrong sequence. Returns -1 on a null
 * argument, a sequence that is not `pool`'s, a `dst_bytes` below the
 * reported size, or a failed device copy. `seq` is never modified.
 *
 * A sequence that claims a shared prefix is materialized into one standalone
 * blob: its leading shared pages are copied alongside its own written pages
 * (GitHub #190). */
/* With a `window` (spec vram-budget/03): `dst` receives that window of the
 * blob, `dst_bytes` at least its length, the copies issued on its stream and
 * not synchronized. The sequence must not move until the caller has fenced
 * the last window; a sequence that has, or whose size differs from
 * `window->blob_bytes`, is refused. */
int32_t ignis_seq_snapshot(const struct ignis_seq_pool *pool, const struct ignis_seq *seq,
                            void *dst, uint64_t dst_bytes, const struct ignis_seq_transfer *window);

/* Restore a sequence from a blob ignis_seq_snapshot wrote.
 *
 * Whole-sequence, one call, no partial restore: GDN state cannot be
 * recomputed without re-running the prefix a restore exists to avoid (ADR
 * 0024). `src_bytes` must be exactly the blob's own recorded size.
 *
 * Every check runs before any byte is written, so a refused restore leaves
 * `seq` exactly as it was: the magic, the format version, the recorded size,
 * the section layout, and the geometry the blob was taken at, against
 * `pool`'s own. A mismatch returns IGNIS_SEQ_ERR_BAD_SNAPSHOT. `seq` must
 * also hold at least as many mapped KV pages as the blob carries, which is
 * the one requirement on the target beyond matching geometry. Returns -1 on
 * a null argument, a sequence that is not `pool`'s, or a failed device copy;
 * IGNIS_SEQ_ERR_SHARED_PREFIX for a target that claims a shared prefix, whose
 * leading pages are not its own to overwrite (P4-10, GitHub #126). */
/* With a `window` (spec vram-budget/03): `src` holds that window of the blob
 * and `src_bytes` is its length. Windows come in order, the first at offset
 * 0, each starting where the last ended. The header and the section records
 * are checked, as above and against `window->blob_bytes`, before any byte
 * reaches the device; a refusal leaves `seq` as it was and ends the restore.
 * Each window's copies are issued on its stream and not synchronized, and
 * its source must stay put until the caller has fenced them. The progress
 * scalars are applied with the last window.
 *
 * Until that last window, the restore is **incomplete**: every step, a
 * snapshot, a publish and a capture refuse the sequence, and
 * ignis_seq_release frees it (fence its copies first). */
int32_t ignis_seq_restore(struct ignis_seq_pool *pool, struct ignis_seq *seq, const void *src,
                           uint64_t src_bytes, const struct ignis_seq_transfer *window);

/* --- device prefix reuse (P4-10, GitHub #126, ADR 0024) ------------------
 *
 * Two mechanisms, one description. **KV pages are read-only history**, so a
 * shared prefix hands a second sequence the *same physical pages*: the leaf
 * owns them and their refcount, both sequences' block-table rows address
 * them, and they return to the pool when the last holder releases. **Mutable
 * sections are cloned device-to-device** -- the GDN recurrent state, the
 * conv taps and the penalty-count row -- through the same state-section
 * table the snapshot path walks (kernel/include/ignis_seq_sections.h). No
 * step of it crosses PCIe.
 *
 * Sharing pages *without* cloning the mutable sections would save nothing,
 * because prefill has to traverse every layer to produce them. That is
 * recorded here so it is not re-proposed as an optimization.
 *
 * These four are entry points rather than fields on an options struct, which
 * ADR 0016 would otherwise ask for. The carve-out and its reasoning are
 * recorded in ADR 0024, not here.
 */

struct ignis_seq_prefix_stats {
  /* Tokens of history the prefix covers. Always a whole number of KV pages. */
  uint32_t tokens;
  /* Physical KV pages the prefix owns -- charged to the pool exactly once,
   * however many sequences hold it. */
  uint32_t pages;
  /* Live holders: the caller's own handle counts as one, and every sequence
   * allocated against it as one more. The pages return to the pool when this
   * reaches zero. */
  uint32_t refcount;
  /* Device-resident bytes of the cloned (mutable) state image: the GDN
   * recurrent state, the conv taps and the penalty-count row, in one retained
   * slot (GitHub #215) -- and on an hq-e8-2b pool the slot's residual window
   * (GitHub #257). Paid once per prefix, not per claimant; 0 once the
   * handle is released and the slot with it. */
  uint64_t clone_image_bytes;
  /* Claims served (ignis_seq_alloc_shared calls that cloned from this
   * prefix), and the wall time the most recent clone took, in microseconds
   * -- the device-to-device cost ADR 0024 asks to be measured rather than
   * assumed. 0 until the first claim. */
  uint64_t clone_count;
  double last_clone_micros;
};

/* Publish `seq`'s first `prefix_tokens` tokens of history as a shared prefix.
 *
 * `prefix_tokens` must be a whole number of KV pages and must be exactly
 * where `seq` stands: the mutable state cloned to a claimant is the state at
 * the prefix's end, and a sequence that has already run past it no longer
 * has that state to give. So this is called at the chunk boundary that lands
 * on the prefix, not at the end of a prompt.
 *
 * `seq` keeps serving: after the call its own row addresses the prefix's
 * pages for the head and its own pages for everything it writes from here
 * on, and it holds one reference to the prefix like any other claimant.
 *
 * A sequence that *already* holds a prefix publishes a **chained** entry
 * (GitHub #187): the entry owns only the pages past what `seq` already
 * shares, and takes over the reference `seq` was holding on the head below
 * it, so the chain keeps exactly one reference per link and every page is
 * still charged to the pool once. `prefix_tokens` is the whole head the entry
 * covers, and a claimant of it shares every page of that head. This is how a
 * sequence resumed from retained state reaches the state
 * ignis_seq_checkpoint_capture demands of its generation opener.
 *
 * The mutable state is captured into retained slot `retained_slot` (GitHub
 * #215, ADR 0030), which the caller chose and which must hold no other
 * prefix's or checkpoint's image. Nothing is allocated. The slot is held
 * until the handle is released.
 *
 * Returns 0 and a handle in `*out_prefix`, which the caller releases with
 * ignis_seq_prefix_release (that handle is one reference of its own, so the
 * prefix outlives `seq`). Returns -1 (see ignis_seq_last_error) on a null
 * argument, a sequence that is not `pool`'s, a `prefix_tokens` of zero, not
 * page-aligned, beyond what `seq` has written, or at or below what `seq`
 * already shares, a retained slot out of range or still held, or an exhausted
 * pool; IGNIS_SEQ_ERR_NOT_AT_BOUNDARY when `seq` is mid-chunk or its frontier
 * is not `prefix_tokens`. `seq` and the pool are unchanged on every failure. */
int32_t ignis_seq_prefix_publish(struct ignis_seq_pool *pool, struct ignis_seq *seq,
                                  uint32_t prefix_tokens, uint32_t retained_slot,
                                  struct ignis_seq_prefix **out_prefix);

/* Allocate a sequence that claims `prefix`: its first `prefix_tokens` pages
 * are the prefix's own physical pages (shared, not copied, not zeroed), the
 * rest is a fresh zeroed reservation of its own, and its mutable state is a
 * clone of the prefix's -- device to device, or from the host block when the
 * prefix's image is in a host retained slot (GitHub #281).
 *
 * The returned sequence stands exactly where the publisher stood: same
 * frontier, same pending token, same GDN state, same penalty counts. It
 * prefills its own tail from `prefix_tokens` onwards and never writes a
 * shared page -- the prefix is whole pages, so its first write lands on the
 * first page it owns.
 *
 * `context_tokens` is the whole reservation, prefix included, and must leave
 * room for at least one page of its own. Returns 0 and a handle in
 * `*out_seq`; returns -1 (see ignis_seq_last_error, nothing allocated) on a
 * null argument, a prefix that is not `pool`'s or whose handle was released
 * (its image went with it), a `context_tokens` that leaves no page of its
 * own, or pool exhaustion (no free slot, or not enough free KV pages). */
int32_t ignis_seq_alloc_shared(struct ignis_seq_pool *pool, uint32_t context_tokens,
                                struct ignis_seq_prefix *prefix, struct ignis_seq **out_seq);

/* Release the caller's handle on `prefix`, and with it the retained slot its
 * image holds (GitHub #215): nothing can claim the prefix without the handle.
 * The prefix itself lives while any sequence still holds it; its pages return
 * to the pool when the last holder releases. A NULL `prefix` is a no-op. */
void ignis_seq_prefix_release(struct ignis_seq_pool *pool, struct ignis_seq_prefix *prefix);

/* A live prefix's size, holders and measured clone cost. Returns 0 on
 * success, -1 on a null argument. */
int32_t ignis_seq_prefix_stats(const struct ignis_seq_prefix *prefix,
                                struct ignis_seq_prefix_stats *out_stats);

/* Materialize a retained prefix as the opaque whole-sequence blob
 * ignis_seq_snapshot writes for a sequence standing at the prefix's end
 * (GitHub #190): every page of its chain, its cloned state and its progress.
 * The prefix is read and stays claimable. Restoring the blob into a fresh
 * sequence and publishing there gives the prefix back to the device.
 * Returns 0; -1 on a null argument, a prefix that is not `pool`'s, a short
 * `dst_bytes`, or a failed device copy (see ignis_seq_last_error). A
 * `window` takes that window of the blob, as ignis_seq_snapshot does. */
int32_t ignis_seq_prefix_snapshot_size(const struct ignis_seq_pool *pool,
                                        const struct ignis_seq_prefix *prefix,
                                        uint64_t *out_bytes);
int32_t ignis_seq_prefix_snapshot(const struct ignis_seq_pool *pool,
                                   const struct ignis_seq_prefix *prefix, void *dst,
                                   uint64_t dst_bytes, const struct ignis_seq_transfer *window);

/* --- prompt checkpoints (GitHub #186, ADR 0029) ---------------------------
 *
 * A **prompt checkpoint** is a finished request's whole state at its
 * generation opener, kept so a later request whose prompt extends it resumes
 * there instead of prefilling the conversation again. It is made of three
 * things, and each is there because the other two cannot carry it:
 *
 *   - the **whole KV pages** below the opener, which are the shared prefix
 *     the capturing sequence published: read-only history, shared in place,
 *     charged to the pool once. The checkpoint holds one reference to that
 *     prefix, which is what keeps the pages alive after every live request
 *     has gone.
 *   - the **mutable sections** at the opener -- the GDN recurrent state, the
 *     conv taps, the penalty-count row, the drafter's window on a DFlash2
 *     pool -- in a retained slot of their own (GitHub #215). The
 *     prefix's own image stands at the page boundary, which is up to 63
 *     tokens short.
 *   - a copy of the **partial tail page**: the physical page the opener ends
 *     inside, in one KV page of the pool (GitHub #215). It is still being
 *     written by the capturing sequence, so it can never be shared; a
 *     claimant receives it into the first page it owns. An opener on a page
 *     boundary ends inside no page and takes none.
 *
 * Capture is a pure read of a live sequence. It perturbs nothing -- no
 * allocation of the sequence's moves, no reservation changes, no row rebind
 * -- so the capturing request goes on prefilling and decoding as if it had
 * not been asked, and a request cancelled after it keeps its checkpoint.
 */

struct ignis_seq_checkpoint_stats {
  /* Tokens of history the checkpoint covers: the generation opener, wherever
   * it falls. NOT a whole number of KV pages -- that is the point. */
  uint32_t tokens;
  /* Whole KV pages below the opener, owned by the shared prefix underneath
   * and charged to the pool once. */
  uint32_t pages;
  /* Device bytes this checkpoint holds of its own: one retained slot's state
   * (its hq residual window included, GitHub #257), plus one KV page when the
   * opener ends inside a page. */
  uint64_t image_bytes;
  /* Claims served (ignis_seq_alloc_from_checkpoint calls), and the wall time
   * the most recent one took, in microseconds -- the device-to-device cost
   * ADR 0024 asks to be measured rather than assumed. 0 until the first. */
  uint64_t claim_count;
  double last_claim_micros;
};

/* Capture `seq`'s state at `opener_tokens` as a prompt checkpoint.
 *
 * The whole pages below `opener_tokens` must be a prefix's for the
 * checkpoint to stand on -- that is what puts the opener inside a page `seq`
 * alone writes. Those `seq` holds as its own (it stands on no prefix, or on
 * one stopping short of the opener's page) this call lends to a **pages-only
 * link** chained over what `seq` stands on (GitHub #306, ADR 0029):
 * no image, no handle, held by `seq` and by the checkpoint. The
 * pages stay in `seq`'s allocation and block-table row; the link takes them
 * when `seq` is released. A sequence lends once: a second capture at the same
 * opener stands on the link. A caller that published an imaged prefix at
 * `floor(opener / page) * page` first (GitHub #187) lends nothing.
 * `opener_tokens` must be
 * exactly where `seq` stands, at a chunk boundary, for the same reason a
 * prefix is published where the publisher stands: what a claimant receives
 * is the state *there*.
 *
 * `seq` is left completely unchanged, including its reservation and its
 * block-table row. The checkpoint takes one reference to the prefix under
 * it, so it outlives `seq`. Its mutable state goes into retained slot
 * `retained_slot`, which the caller chose and which must hold no other
 * image, and the partial page into one page of the pool (GitHub #215): the
 * capture allocates nothing. Both are held until the checkpoint is released.
 *
 * Returns 0 and a handle in `*out_checkpoint`, released with
 * ignis_seq_checkpoint_release. Returns -1 (see ignis_seq_last_error) on a
 * null argument, a sequence that is not `pool`'s, an opener inside the first
 * page of a sequence holding no shared prefix or inside the pages it shares,
 * an opener past the pages a sequence has already lent, a retained slot out of range or still held, no KV page for the partial
 * page, or a failed device copy; IGNIS_SEQ_ERR_NOT_AT_BOUNDARY when `seq` is
 * mid-chunk or its frontier is not `opener_tokens`. Nothing is held or
 * changed on any failure -- a refused capture costs the caller nothing,
 * which is what lets a caller treat it as a bet it may lose. */
int32_t ignis_seq_checkpoint_capture(struct ignis_seq_pool *pool, struct ignis_seq *seq,
                                      uint32_t opener_tokens, uint32_t retained_slot,
                                      struct ignis_seq_checkpoint **out_checkpoint);

/* Allocate a sequence that claims `checkpoint`: the whole pages below the
 * opener are the shared prefix's own physical pages, the rest is a fresh
 * zeroed reservation, the mutable state is a clone of the checkpoint's image
 * (device to device, or from the host block for a host retained slot, GitHub
 * #281), and the partial page the opener ends inside is copied
 * into the first page the new sequence owns.
 *
 * The returned sequence stands exactly where the capturing one stood at its
 * opener: same frontier, same pending token, same GDN state, same penalty
 * counts. It prefills from `opener_tokens` onwards.
 *
 * A claim never consumes the checkpoint: N claimants all succeed, which is
 * what makes a retry, a regenerate and two forks of one history all hit.
 *
 * `context_tokens` is the whole reservation, the shared pages included, and
 * must leave room for at least one page of its own. Returns 0 and a handle
 * in `*out_seq`; returns -1 (see ignis_seq_last_error, nothing allocated) on
 * a null argument, a checkpoint that is not `pool`'s, a `context_tokens`
 * that leaves no page of its own, or pool exhaustion. */
int32_t ignis_seq_alloc_from_checkpoint(struct ignis_seq_pool *pool, uint32_t context_tokens,
                                         struct ignis_seq_checkpoint *checkpoint,
                                         struct ignis_seq **out_seq);

/* Release `checkpoint`: give back its retained slot and its tail page, and
 * let go of its reference to the shared prefix underneath (whose pages return to the pool when the last
 * holder releases). Sequences already claimed from it are unaffected -- they
 * hold their own reference to that prefix and their own copy of everything
 * else. A NULL `checkpoint` is a no-op. */
void ignis_seq_checkpoint_release(struct ignis_seq_pool *pool,
                                   struct ignis_seq_checkpoint *checkpoint);

/* A live checkpoint's size, cost and claims served. Returns 0 on success,
 * -1 on a null argument. */
int32_t ignis_seq_checkpoint_stats(const struct ignis_seq_checkpoint *checkpoint,
                                    struct ignis_seq_checkpoint_stats *out_stats);

/* Materialize a retained checkpoint as the same opaque whole-sequence blob
 * ignis_seq_snapshot writes. Shared-prefix pages are copied into the blob;
 * the checkpoint is read-only and remains claimable after either call. A
 * `window` takes that window of the blob, as ignis_seq_snapshot does. */
int32_t ignis_seq_checkpoint_snapshot_size(const struct ignis_seq_pool *pool,
                                            const struct ignis_seq_checkpoint *checkpoint,
                                            uint64_t *out_bytes);
int32_t ignis_seq_checkpoint_snapshot(const struct ignis_seq_pool *pool,
                                       const struct ignis_seq_checkpoint *checkpoint, void *dst,
                                       uint64_t dst_bytes, const struct ignis_seq_transfer *window);

/* --- retained slots (GitHub #211, ADR 0030) -------------------------------
 *
 * A retained slot is a lane's mutable state without a lane: the same
 * sections a prefix clone carries (GDN conv and recurrent state, penalty
 * counts, the drafter's window), at a slot index past every
 * lane's, reserved when the pool is built. The progress scalars and the KV
 * pages are not part of it. Which retained slot is free is the caller's
 * bookkeeping (`ignis_core::RetainedSlotLedger`); a prefix publish and a
 * checkpoint capture put their images in the slot they are named (GitHub
 * #215), and the leaf only refuses to write over one still held. These two
 * calls only move state. Both return with the copies complete: device to
 * device for a device retained slot, over PCIe for a host one (GitHub #281).
 */

/* Copy `seq`'s mutable state into retained slot `retained_slot` (0-based,
 * below `retained_slot_count + retained_host_slot_count` of the pool's spec),
 * overwriting what it held. `seq` is
 * read, never changed. Returns 0; -1 on a null argument, a sequence that is
 * not `pool`'s, a retained slot out of range or holding a prefix's or a
 * checkpoint's image, or a failed copy; IGNIS_SEQ_ERR_NOT_AT_BOUNDARY
 * when `seq` is mid-chunk. */
int32_t ignis_seq_retained_store(struct ignis_seq_pool *pool, const struct ignis_seq *seq,
                                 uint32_t retained_slot);

/* Copy retained slot `retained_slot`'s state into `seq`'s own slot. The
 * retained slot keeps it. Only the mutable sections move: `seq`'s progress
 * and KV pages are untouched. Returns and refuses as ignis_seq_retained_store
 * does. */
int32_t ignis_seq_retained_load(struct ignis_seq_pool *pool, uint32_t retained_slot,
                                struct ignis_seq *seq);

/* --- device allocation counter (GitHub #211, ADR 0030) --------------------
 *
 * Every allocation and free the leaf's own allocation points make, by what
 * made it: a test reads the counts around a request mix to show where serving
 * allocates. Process-wide and never reset; a reader takes the difference of
 * two reads, since IGNIS_ALLOC_DEVICE counts the weights' arena at load too.
 * The pool's and the model's arenas, built once at load by the vendored
 * allocator, are not counted; the KV-RAM arena is the one exception, counted
 * once under IGNIS_ALLOC_KV_RAM_ARENA so a reader can tell a load that pinned
 * it from one that was given nothing to pin.
 */
enum ignis_alloc_kind {
  /* A shared prefix's mutable-state image (ignis_seq_prefix_publish). Since
   * GitHub #215 the image lives in a retained slot and nothing counts here:
   * the kind stays so a reader of the counts sees that zero. */
  IGNIS_ALLOC_PREFIX_IMAGE = 0,
  /* A prompt checkpoint's mutable-state image (ignis_seq_checkpoint_capture);
   * zero since GitHub #215, as above. */
  IGNIS_ALLOC_CHECKPOINT_IMAGE = 1,
  /* A prompt checkpoint's copy of its partial tail page; zero since GitHub
   * #215, which takes a KV page of the pool instead. */
  IGNIS_ALLOC_CHECKPOINT_TAIL_PAGE = 2,
  /* A pinned host region. Since GitHub #213 that is the KV-RAM arena itself
   * (ignis_host_pinned_pool_create), counted once at load; the blobs placed
   * inside it are not CUDA allocations and count nothing, so this reads zero
   * over a request mix. */
  IGNIS_ALLOC_KV_RAM_ARENA = 3,
  /* A device region from ignis_device_alloc (ignis_device.h). */
  IGNIS_ALLOC_DEVICE = 4,
  IGNIS_ALLOC_KIND_COUNT = 5
};

struct ignis_alloc_count {
  uint64_t allocs;
  uint64_t frees;
  /* Bytes of every counted allocation. A free is counted, not sized:
   * ignis_host_pinned_free and ignis_device_free are not told the size. */
  uint64_t alloc_bytes;
};

/* The counts of `kind` (enum ignis_alloc_kind) since the process started.
 * Returns 0; -1 on a null `out` or an unknown kind. */
int32_t ignis_alloc_counts(int32_t kind, struct ignis_alloc_count *out);

/* --- pinned host memory (P4-07, GitHub #125; GitHub #213) -----------------
 *
 * The host tier's snapshot transport: a page-locked (`cudaHostAlloc`)
 * region, which is what makes the D2H capture and H2D restore run at
 * pinned PCIe rates rather than the pageable-memory path.
 *
 * Since GitHub #213 the page-locking happens once. The whole KV-RAM tier is
 * one arena of `--kv-host-pool-bytes`, pinned at load and held for the life
 * of the process (`ninfer::HostPinnedArena`, ADR 0030): blobs are placed
 * first-fit inside it and freed back to it, and no `cudaHostAlloc` or
 * `cudaFreeHost` happens while serving. Windows registers the arena with the
 * GPU driver, so the process's "shared GPU memory" is the arena's size and
 * does not move under load.
 *
 * The arena is process-wide, like the allocation counters above -- there is
 * one host tier, so a handle would only be a pointer every caller passes
 * back unchanged. It is created once, before any blob is allocated from it,
 * and its lock makes it safe to free a blob from whichever thread drops it.
 */

/* Pin the KV-RAM arena of `bytes`, before any blob is allocated from it.
 * `bytes` of 0 pins nothing and disables the tier: ignis_host_pinned_alloc
 * then refuses every request. Returns 0 on success, -1 when the pinned
 * allocation fails or an arena already exists (see ignis_seq_last_error).
 * Calling it is what a failed start reports on. */
int32_t ignis_host_pinned_pool_create(uint64_t bytes);

/* Release the arena and its pinned memory. Every blob taken from it must
 * already be freed; a live blob outliving this call is a use-after-free.
 * A no-op when no arena exists. */
void ignis_host_pinned_pool_destroy(void);

/* The arena's capacity and the bytes its live blobs hold (excluding the
 * padding first-fit alignment leaves behind, so this is exactly what the
 * host tier's own byte ledger counts). Both are 0 when no arena exists.
 * Returns 0; -1 on a null argument. */
int32_t ignis_host_pinned_pool_stats(uint64_t *out_capacity, uint64_t *out_used);

/* Whether a blob of `bytes` would find a free span in the arena right now.
 * `out_fits` receives 0 or 1 -- 0 both when the arena is too full and when
 * it is merely fragmented, which is the same refusal either way. Returns 0;
 * -1 on a null `out_fits` or a `bytes` of 0. A caller probes before it
 * captures, so a refusal costs no device work. */
int32_t ignis_host_pinned_can_alloc(uint64_t bytes, int32_t *out_fits);

/* Place `bytes` in the arena; `out_ptr` receives the host pointer. Returns
 * 0 on success, IGNIS_SEQ_ERR_NO_HOST_ROOM when no free span is long enough,
 * and -1 on a null `out_ptr`, a `bytes` of 0, or no arena at all (see
 * ignis_seq_last_error). */
int32_t ignis_host_pinned_alloc(uint64_t bytes, void **out_ptr);

/* Return a region ignis_host_pinned_alloc gave out to the arena. NULL is a
 * no-op. A pointer the arena never handed out is a caller bug: it is
 * reported on stderr and ignored, since a free has nowhere to return a
 * code. */
void ignis_host_pinned_free(void *ptr);

/* --- an owned KV-RAM arena (GitHub #303, spec flash-next/05) -------------
 *
 * The same first-fit pinned arena, owned by whoever creates it rather than
 * held by the process: a Flash-Next model instance pins its own and frees it
 * on its drop path, so nothing of its host tier outlives the model (spec
 * flash-next/05's no-singleton rule; the process-wide arena above stays the
 * 27B's). Each arena has its own lock, so a blob may be released from any
 * thread. */
struct ignis_host_arena;

/* Pin an arena of `bytes` (positive). Returns 0 and the arena in `out`;
 * -1 on a null `out`, a `bytes` of 0, or a pinned allocation the host
 * refuses (see ignis_seq_last_error). */
int32_t ignis_host_arena_create(uint64_t bytes, struct ignis_host_arena **out);

/* Release the arena and its pinned memory. Every region taken from it must
 * already be released. NULL is a no-op. */
void ignis_host_arena_free(struct ignis_host_arena *arena);

/* ignis_host_pinned_pool_stats, ignis_host_pinned_can_alloc,
 * ignis_host_pinned_alloc and ignis_host_pinned_free, for one arena: the
 * same codes, IGNIS_SEQ_ERR_NO_HOST_ROOM included. A null arena is -1 (and
 * a no-op for the release). */
int32_t ignis_host_arena_stats(struct ignis_host_arena *arena, uint64_t *out_capacity,
                               uint64_t *out_used);
int32_t ignis_host_arena_can_alloc(struct ignis_host_arena *arena, uint64_t bytes,
                                   int32_t *out_fits);
int32_t ignis_host_arena_alloc(struct ignis_host_arena *arena, uint64_t bytes, void **out_ptr);
void ignis_host_arena_release(struct ignis_host_arena *arena, void *ptr);

/* The message from the most recent failing call on this thread
 * (thread-local; overwritten by the next call; empty string if none failed
 * yet). Never NULL. */
const char *ignis_seq_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* IGNIS_SEQ_H */
