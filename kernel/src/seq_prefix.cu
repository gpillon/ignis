// ignis kernel leaf - P4-10 (GitHub #126, ADR 0024): device prefix reuse.
//
// One prompt head, two mechanisms. The **KV pages are read-only history**, so
// a published prefix owns them and every claimant's block-table row addresses
// those same physical pages -- one charge to the pool, however many
// claimants, and the pages come back when the last holder releases. The
// **mutable sections are cloned device-to-device** -- the GDN recurrent
// state, the conv taps, the penalty-count row -- from an image the publish
// captured at the prefix's end into a retained slot of the pool (GitHub #215,
// ADR 0030). Nothing here crosses PCIe, which is the difference between this
// and restoring a sibling's snapshot, and nothing here allocates device
// memory: the slot was reserved at load, and the caller names it.
//
// What each half is made of is not decided here: it comes from the leaf's one
// state-section table (ignis_seq_sections.h), read through
// ignis_seq_prefix_internal.h. This file moves bytes, owns lifetimes, and
// decides what to refuse -- the same division of labour kernel/src/seq.cu
// keeps for snapshot and restore.
//
// The refusals are the interesting part, because a wrong one corrupts a
// sequence silently:
//
//   * a publish demands the sequence's frontier be *exactly* the prefix. The
//     mutable state handed to a claimant is the state at the prefix's end,
//     and a sequence that has run past it no longer has that state to give.
//   * a prefix is a whole number of KV pages. That is what puts a claimant's
//     first write on the first page it owns, so no claimant ever writes a
//     shared page -- the invariant the whole mechanism rests on.
//   * a sequence claims at most one prefix, and a publisher cannot publish a
//     head it does not own.
//   * a publish never writes over a retained slot another prefix or
//     checkpoint still holds, and a claim never reads one whose handle is
//     gone (GitHub #215).

#include "ignis_seq.h"
#include "ignis_seq_checkpoint_internal.h"
#include "ignis_seq_internal.h"
#include "ignis_seq_prefix_internal.h"
#include "ignis_seq_sections.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// The whole block-table row of `seq`: the prefix chain's physical pages
// first, then the sequence's own, in logical page order.
//
// The vendored `PagedKVAllocation::bind_row` publishes an allocation's pages
// from logical index 0, which is right for a sequence that owns its whole
// history and wrong for one whose head belongs to a prefix. So the row is
// written here instead, once, after the bind -- and nothing re-publishes it
// afterwards, because a sequence materializes its whole reservation at
// allocation time and never grows it.
void publish_shared_row(ignis_seq_pool &pool, const ignis_seq &seq) {
  std::vector<std::int32_t> ids;
  ids.reserve(ignis_seq_logical_page_count(seq));
  // GitHub #187: the whole chain, oldest link first. A chained prefix owns
  // only the pages past its parent's end, so walking `parent` yields the
  // links newest-first while the row wants the other order -- a block table
  // is logical page order, and logical page 0 is the root's first page.
  std::vector<const ignis_seq_prefix *> chain;
  for (const ignis_seq_prefix *at = seq.prefix; at != nullptr; at = at->parent) {
    chain.push_back(at);
  }
  for (auto link = chain.rbegin(); link != chain.rend(); ++link) {
    const auto shared = ignis_seq_prefix_own_page_ids(**link);
    ids.insert(ids.end(), shared.begin(), shared.end());
  }
  const auto own = seq.kv.page_ids();
  ids.insert(ids.end(), own.begin(), own.end());
  if (ids.empty()) {
    return;
  }
  const ninfer::Tensor row = pool.kv_pool.block_table_row(seq.slot);
  const cudaError_t err    = cudaMemcpy(row.data, ids.data(),
                                        ids.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice);
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("cudaMemcpy(block-table row) failed: ") +
                             cudaGetErrorString(err));
  }
}

// Run `transfer` and return the wall time it took, in microseconds, with the
// device work already complete. The synchronize is inside the measurement on
// purpose: what a caller pays for a clone is the point at which the claimant
// can be stepped, not the point at which the copies were enqueued.
template <typename Work> double timed(Work &&work) {
  const auto started = std::chrono::steady_clock::now();
  work();
  const cudaError_t err = cudaStreamSynchronize(nullptr);
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("cudaStreamSynchronize after a prefix transfer failed: ") +
                             cudaGetErrorString(err));
  }
  const std::chrono::duration<double, std::micro> elapsed =
      std::chrono::steady_clock::now() - started;
  return elapsed.count();
}

// GitHub #306: whether `prefix` is a pages-only link, refused by `who` -- the
// entry points below that take a publish handle. A link has none: every
// reference to it is its lender's, its checkpoint's, a claimant's or a chained
// child's, so a release would drop one of theirs, and its `kv` holds nothing
// while its pages are on loan.
bool refuses_a_link(const ignis_seq_prefix &prefix, const char *who) {
  if (!prefix.pages_only) {
    return false;
  }
  ignis_seq_set_last_error(std::string(who) +
                           ": the prefix is a pages-only link, which has no handle; it goes with "
                           "its last holder");
  return true;
}

} // namespace

void ignis_seq_settle_loan(ignis_seq &seq) {
  ignis_seq_prefix *link = seq.lent_to;
  if (link == nullptr) {
    return;
  }
  // The link's pages are this sequence's first own pages; the rest go back to
  // the pool when the sequence is deleted. A trim and an entitlement shrink
  // are host bookkeeping, and neither can fail on pages the sequence maps.
  const auto pages            = static_cast<std::uint32_t>(link->lent.size());
  ninfer::PagedKVAllocation kv = std::move(seq.kv);
  kv.unbind_row();
  kv.trim_pages(pages);
  kv.set_page_entitlement(pages);
  link->kv     = std::move(kv);
  link->lender = nullptr;
  link->lent.clear();
  seq.lent_to = nullptr;
  ignis_seq_prefix_drop_reference(link);
}

void ignis_seq_prefix_drop_reference(ignis_seq_prefix *prefix) {
  // GitHub #187: a loop rather than one step, because a chained entry holds
  // its parent's reference. Letting go of the child may let go of the parent,
  // and of its parent in turn -- iteratively, so a long conversation's chain
  // cannot overflow the stack on a release.
  while (prefix != nullptr) {
    if (prefix->refcount > 0) {
      --prefix->refcount;
    }
    if (prefix->refcount != 0) {
      return;
    }
    // The last holder let go. The prefix carries its own pool pointer inside
    // `kv`, so `~PagedKVAllocation` returns the shared pages and the
    // entitlement without being told where -- which is why a prefix's pages
    // are charged to the pool once and released once, whatever the claimant
    // count did in between. Its retained slot went back earlier, with its
    // handle (ignis_seq_prefix_release).
    ignis_seq_prefix *parent = prefix->parent;
    delete prefix;
    prefix = parent;
  }
}

extern "C" int32_t ignis_seq_prefix_publish(struct ignis_seq_pool *pool, struct ignis_seq *seq,
                                             uint32_t prefix_tokens, uint32_t retained_slot,
                                             struct ignis_seq_prefix **out_prefix) {
  if (out_prefix != nullptr) {
    *out_prefix = nullptr;
  }
  if (pool == nullptr || seq == nullptr || out_prefix == nullptr) {
    ignis_seq_set_last_error("ignis_seq_prefix_publish: null argument");
    return -1;
  }
  if (!ignis_seq_belongs_to(*pool, *seq)) {
    ignis_seq_set_last_error("ignis_seq_prefix_publish: the sequence was not drawn from this pool");
    return -1;
  }
  if (const char *refusal = ignis_seq_clone_refusal(*pool)) {
    ignis_seq_set_last_error(std::string("ignis_seq_prefix_publish: ") + refusal);
    return -1;
  }
  if (const char *refusal = ignis_seq_restore_refusal(*seq)) {
    ignis_seq_set_last_error(std::string("ignis_seq_prefix_publish: ") + refusal);
    return -1;
  }
  if (seq->lent_to != nullptr) {
    // GitHub #306: its first own pages are a pages-only link's on loan, and a
    // publish would hand them to a second owner.
    ignis_seq_set_last_error("ignis_seq_prefix_publish: sequence slot " + std::to_string(seq->slot) +
                             " has lent the pages below its generation opener to a checkpoint's "
                             "link; it publishes nothing more");
    return -1;
  }
  const auto page_size = static_cast<std::uint32_t>(ninfer::kPagedKVPageSize);
  if (prefix_tokens == 0 || prefix_tokens % page_size != 0) {
    ignis_seq_set_last_error("ignis_seq_prefix_publish: a shared prefix is a whole number of " +
                             std::to_string(page_size) + "-token KV pages, got " +
                             std::to_string(prefix_tokens) +
                             " (a partial page would be written by both its owner and its "
                             "claimants)");
    return -1;
  }
  if (!ignis_seq_at_chunk_boundary(*seq)) {
    ignis_seq_set_last_error("ignis_seq_prefix_publish: sequence slot " +
                             std::to_string(seq->slot) + " is mid-chunk (program frontier " +
                             std::to_string(seq->position) +
                             "); its state sections are not consistent with one another");
    return IGNIS_SEQ_ERR_NOT_AT_BOUNDARY;
  }
  if (seq->position != static_cast<std::uint64_t>(prefix_tokens)) {
    // Not a formality: what a claimant receives is the mutable state at the
    // prefix's end. A sequence standing anywhere else has state that belongs
    // to a longer history, and a claimant seeded from it would decode from a
    // GDN slot that has seen tokens its KV pages do not carry.
    ignis_seq_set_last_error(
        "ignis_seq_prefix_publish: the sequence stands at " + std::to_string(seq->position) +
        " tokens, not at the " + std::to_string(prefix_tokens) +
        " being published; a prefix is published at the chunk boundary that lands on it");
    return IGNIS_SEQ_ERR_NOT_AT_BOUNDARY;
  }

  const std::uint32_t pages = prefix_tokens / page_size;
  // GitHub #622: with the MTP head the prefix's last page is every holder's
  // own (`ignis_seq_prefix::last`), so the shared head stops a page short.
  const std::uint32_t lag    = pool->holder_lag();
  const std::uint32_t shares = pages - lag;
  // GitHub #187: what this sequence already shares is not its to publish, and
  // what it warmed past that is. So the entry owns `own` pages -- the ones
  // trimmed off the front of the sequence's own allocation -- and reaches
  // `pages` by holding the chain below it.
  const std::uint32_t below = seq->shared_pages;
  if (pages <= below) {
    ignis_seq_set_last_error(
        "ignis_seq_prefix_publish: sequence slot " + std::to_string(seq->slot) + " already shares " +
        std::to_string(below) + " pages, so the " + std::to_string(pages) +
        "-page head being published covers nothing of its own; publish past what is already "
        "shared or not at all");
    return -1;
  }
  // The pages the entry shares, and with the head the one past them it keeps
  // a copy of: both are the sequence's own pages.
  const std::uint32_t own = shares - below;
  if (own + lag > seq->kv.mapped_page_count()) {
    ignis_seq_set_last_error("ignis_seq_prefix_publish: the sequence maps " +
                             std::to_string(seq->kv.mapped_page_count()) +
                             " KV pages of its own, fewer than the " + std::to_string(own + lag) +
                             " it would publish past the " + std::to_string(below) +
                             " it already shares");
    return -1;
  }
  // What the sequence keeps of its reservation: with the head, its own copy
  // of the prefix's last page first.
  const std::uint32_t tail = seq->kv.page_entitlement() - own;
  if (tail <= lag) {
    ignis_seq_set_last_error(
        "ignis_seq_prefix_publish: the whole reservation of sequence slot " +
        std::to_string(seq->slot) + " is the prefix, leaving it no page of its own to write");
    return -1;
  }
  if (const std::string refusal = ignis_seq_retained_slot_refusal(*pool, retained_slot);
      !refusal.empty()) {
    ignis_seq_set_last_error("ignis_seq_prefix_publish: " + refusal);
    return -1;
  }
  if (lag != 0 && !pool->kv_pool.can_reserve(1)) {
    ignis_seq_set_last_error("ignis_seq_prefix_publish: the KV pool has no page left for the copy of the "
                             "prefix's last page, which every holder of it writes on its own under the MTP head");
    return -1;
  }

  try {
    // Fallible work first, while nothing the pool owns has moved: the
    // capture into the retained slot, and with the head the copy of the
    // prefix's last page. A failure here leaves the sequence and the pool
    // exactly as they were, the slot still free and the copy's page back
    // with the entry.
    auto entry           = std::make_unique<ignis_seq_prefix>();
    entry->tokens        = prefix_tokens;
    entry->image_bytes   = pool->retained_image_bytes();
    if (lag != 0) {
      entry->last = pool->kv_pool.reserve(1);
      entry->last.materialize_pages(1);
      entry->image_bytes += ignis_seq_checkpoint_page_bytes(*pool);
    }
    const std::int32_t last_page = lag != 0 ? seq->kv.page_ids()[own] : -1;
    timed([&] {
      ignis_seq_capture_state(*pool, *seq, retained_slot, entry->progress);
      if (lag != 0) {
        ignis_seq_copy_kv_page(*pool, last_page, entry->last.page_ids()[0]);
      }
    });

    // From here the steps are balanced against each other and cannot fail:
    // the tail entitlement handed back below is exactly the one re-reserved,
    // and the row released is exactly the one re-bound.
    ninfer::PagedKVAllocation shared = std::move(seq->kv);
    shared.unbind_row();
    // The publisher has written exactly `prefix_tokens`, so every page past
    // the prefix is still the zeroed page `ignis_seq_alloc` materialized --
    // trimming them loses no history, and hands back the pages the tail
    // reservation immediately takes. With the head the prefix's last page
    // goes too: its copy is in `entry->last`, and the sequence's own below.
    shared.trim_pages(own);
    shared.set_page_entitlement(own);
    entry->kv = std::move(shared);
    // GitHub #187: the sequence's reference on the head it was standing on
    // *moves* to the entry. It is not taken afresh -- from here the sequence
    // reaches the parent through this entry, so the chain keeps exactly one
    // reference per link and the pages under it are still charged once.
    entry->parent = seq->prefix;

    seq->kv = pool->kv_pool.reserve(tail);
    seq->kv.materialize_pages(tail);
    pool->kv_pool.zero_pages(seq->kv.page_ids());
    ignis_seq_zero_indexer_pages(*pool, seq->kv.page_ids());
    seq->kv.bind_row(seq->slot);
    seq->prefix       = entry.get();
    seq->shared_pages = shares;
    publish_shared_row(*pool, *seq);
    // GitHub #622: the publisher's own copy of the prefix's last page, its
    // first own page, where its next step writes the head's entry at the
    // last position from its own next token.
    if (lag != 0) {
      ignis_seq_copy_kv_page(*pool, entry->last.page_ids()[0], seq->kv.page_ids()[0]);
      const cudaError_t err = cudaStreamSynchronize(nullptr);
      if (err != cudaSuccess) {
        throw std::runtime_error(std::string("cudaStreamSynchronize after the publisher's last page failed: ") +
                                 cudaGetErrorString(err));
      }
    }

    entry->retained_slot                 = static_cast<std::int32_t>(retained_slot);
    pool->retained_held[retained_slot]   = true;
    // Two holders from the start: the handle this call returns, and the
    // publishing sequence, which is now a claimant of its own prefix.
    entry->refcount = 2;
    *out_prefix     = entry.release();
    return 0;
  } catch (const std::exception &e) {
    ignis_seq_set_last_error(std::string("ignis_seq_prefix_publish: ") + e.what());
    return -1;
  }
}

/* `ignis_seq_alloc_shared`, with the prefix's own mutable-state clone made
 * optional (GitHub #186) -- see ignis_seq_checkpoint_internal.h for why a
 * prompt checkpoint's claim skips it. The error messages name the entry
 * point the caller actually used, so a refusal reads the way it always did.
 */
int32_t ignis_seq_alloc_against_prefix(struct ignis_seq_pool *pool, uint32_t context_tokens,
                                       struct ignis_seq_prefix *prefix, bool clone_prefix_state,
                                       struct ignis_seq **out_seq) {
  const char *const who =
      clone_prefix_state ? "ignis_seq_alloc_shared" : "ignis_seq_alloc_from_checkpoint";
  if (out_seq != nullptr) {
    *out_seq = nullptr;
  }
  if (pool == nullptr || prefix == nullptr || out_seq == nullptr) {
    ignis_seq_set_last_error(std::string(who) + ": null argument");
    return -1;
  }
  if (!ignis_seq_prefix_belongs_to(*prefix, *pool)) {
    ignis_seq_set_last_error(std::string(who) + ": the prefix was not published from this pool");
    return -1;
  }
  if (clone_prefix_state && prefix->retained_slot < 0) {
    // GitHub #215: the image went back with the publish handle, and its slot
    // may hold something else by now.
    ignis_seq_set_last_error(std::string(who) +
                             ": the prefix's image was released with its handle; nothing can "
                             "be cloned from it");
    return -1;
  }
  if (context_tokens == 0) {
    ignis_seq_set_last_error(std::string(who) + ": context_tokens must be positive");
    return -1;
  }
  const std::uint32_t total = ninfer::pages_for_tokens(context_tokens);
  // GitHub #187: every page of the head, the chain below this entry included.
  // What a claimant shares is the whole history, whichever link happens to
  // own each page of it.
  const std::uint32_t shared = ignis_seq_prefix_total_pages(*prefix);
  // GitHub #622: with the MTP head a prefix claimant's first own page is its
  // copy of the prefix's last page, and its next token lands on the page
  // after it. (A checkpoint's claimant gets the checkpoint's tail there.)
  const std::uint32_t copied = clone_prefix_state ? pool->holder_lag() : 0u;
  if (copied != 0 && !prefix->last.valid()) {
    ignis_seq_set_last_error(std::string(who) +
                             ": the prefix holds no copy of its last page, which a claimant under the MTP head "
                             "writes on its own");
    return -1;
  }
  if (total <= shared + copied) {
    ignis_seq_set_last_error(
        std::string(who) + ": a reservation of " + std::to_string(context_tokens) + " tokens is " +
        std::to_string(total) + " pages, which the " + std::to_string(shared) +
        "-page prefix leaves no page of its own");
    return -1;
  }
  const std::uint32_t tail = total - shared;
  if (pool->free_slots.empty()) {
    ignis_seq_set_last_error(std::string(who) + ": sequence pool exhausted (no free slot)");
    return -1;
  }
  if (!pool->kv_pool.can_reserve(tail)) {
    ignis_seq_set_last_error(std::string(who) + ": sequence pool exhausted (KV pages)");
    return -1;
  }

  // Peek (not pop) the slot, exactly as ignis_seq_alloc does: on any failure
  // below `seq`'s destructor unwinds the reservation, so `free_slots` must
  // stay untouched until every step has actually succeeded.
  const std::int32_t slot = pool->free_slots.back();
  try {
    auto seq = std::make_unique<ignis_seq>();
    seq->kv  = pool->kv_pool.reserve(tail);
    seq->kv.materialize_pages(tail);
    seq->kv.bind_row(slot);
    // Only its OWN pages are zeroed. The prefix's pages are the history it
    // claims -- zeroing them would erase the very thing this call exists to
    // hand over, and they belong to other holders besides.
    pool->kv_pool.zero_pages(seq->kv.page_ids());
    ignis_seq_zero_indexer_pages(*pool, seq->kv.page_ids());
    // GitHub #257: the slot's hq residual window too, before any clone. Both
    // callers clone an image over it a moment later, so this is not what
    // makes a claimant's rows right -- it is what makes "never the previous
    // occupant's" hold even on a claim that fails between the two.
    ignis_seq_zero_hq_residual(*pool, slot);
    seq->slot         = slot;
    seq->prefix       = prefix;
    seq->shared_pages = shared;
    publish_shared_row(*pool, *seq);

    // The GDN slot, the conv taps and the penalty counts, device to device
    // from the prefix's retained slot. No zeroing first and no cudaMemset of
    // the count row either: the clone writes every byte of each, and a fresh
    // zero would only be overwritten.
    //
    // GitHub #186: a prompt checkpoint's claimant skips this. Its own image
    // stands further along -- at the generation opener rather than at this
    // prefix's page boundary -- and is written over the slot the moment this
    // returns, so cloning the prefix's first would be bytes nothing reads.
    if (clone_prefix_state) {
      const auto retained = static_cast<std::uint32_t>(prefix->retained_slot);
      prefix->last_clone_micros = timed([&] {
        ignis_seq_clone_state(*pool, retained, prefix->progress, *seq);
        // GitHub #622: the claimant's own copy of the prefix's last page, in
        // which its first step writes the head's entry at the last position
        // from the claimant's own next token -- never the publisher's.
        if (copied != 0) {
          ignis_seq_copy_kv_page(*pool, prefix->last.page_ids()[0], seq->kv.page_ids()[0]);
        }
      });
      ++prefix->clone_count;
    }

    ++prefix->refcount;
    pool->free_slots.pop_back();
    *out_seq = seq.release();
    return 0;
  } catch (const std::exception &e) {
    ignis_seq_set_last_error(std::string(who) + ": " + e.what());
    return -1;
  }
}

extern "C" int32_t ignis_seq_alloc_shared(struct ignis_seq_pool *pool, uint32_t context_tokens,
                                           struct ignis_seq_prefix *prefix,
                                           struct ignis_seq **out_seq) {
  return ignis_seq_alloc_against_prefix(pool, context_tokens, prefix, true, out_seq);
}

extern "C" void ignis_seq_prefix_release(struct ignis_seq_pool *pool,
                                          struct ignis_seq_prefix *prefix) {
  // `pool` is taken for the symmetry every other release in this ABI has, and
  // it earns it here: a handle returned against one pool and released against
  // another is a caller mistake that would otherwise free pages out of a pool
  // that never lent them.
  if (prefix != nullptr && refuses_a_link(*prefix, "ignis_seq_prefix_release")) {
    return;
  }
  if (pool != nullptr && prefix != nullptr && !prefix->kv.belongs_to(pool->kv_pool)) {
    ignis_seq_set_last_error("ignis_seq_prefix_release: the prefix was not published from this "
                             "pool; nothing was released");
    return;
  }
  // GitHub #215: the handle is the only way to claim the prefix or read its
  // image, so the image's retained slot comes back with it -- whatever
  // sequences are still standing on the pages, which live on without it.
  if (pool != nullptr && prefix != nullptr && prefix->retained_slot >= 0) {
    pool->retained_held[static_cast<std::size_t>(prefix->retained_slot)] = false;
    prefix->retained_slot                                                   = -1;
    // GitHub #622: and the copy of its last page, which only a claim and a
    // spill of the prefix read.
    prefix->last = ninfer::PagedKVAllocation{};
  }
  ignis_seq_prefix_drop_reference(prefix);
}

extern "C" int32_t ignis_seq_prefix_snapshot_size(const struct ignis_seq_pool *pool,
                                                   const struct ignis_seq_prefix *prefix,
                                                   uint64_t *out_bytes) {
  if (out_bytes != nullptr) {
    *out_bytes = 0;
  }
  if (pool == nullptr || prefix == nullptr || out_bytes == nullptr) {
    ignis_seq_set_last_error("ignis_seq_prefix_snapshot_size: null argument");
    return -1;
  }
  if (refuses_a_link(*prefix, "ignis_seq_prefix_snapshot_size")) {
    return -1;
  }
  if (!prefix->kv.valid() || !prefix->kv.belongs_to(pool->kv_pool)) {
    ignis_seq_set_last_error(
        "ignis_seq_prefix_snapshot_size: the prefix was not published from this pool");
    return -1;
  }
  try {
    // GitHub #622: with the copy of its last page under the MTP head.
    *out_bytes = ignis_seq_materialized_blob_bytes(
        *pool, ignis_seq_prefix_total_pages(*prefix) + (prefix->last.valid() ? 1u : 0u));
    return 0;
  } catch (const std::exception &e) {
    ignis_seq_set_last_error(std::string("ignis_seq_prefix_snapshot_size: ") + e.what());
    return -1;
  }
}

extern "C" int32_t ignis_seq_prefix_snapshot(const struct ignis_seq_pool *pool,
                                              const struct ignis_seq_prefix *prefix, void *dst,
                                              uint64_t dst_bytes,
                                              const struct ignis_seq_transfer *window) {
  if (pool == nullptr || prefix == nullptr || dst == nullptr) {
    ignis_seq_set_last_error("ignis_seq_prefix_snapshot: null argument");
    return -1;
  }
  if (refuses_a_link(*prefix, "ignis_seq_prefix_snapshot")) {
    return -1;
  }
  if (!prefix->kv.valid() || !prefix->kv.belongs_to(pool->kv_pool)) {
    ignis_seq_set_last_error("ignis_seq_prefix_snapshot: the prefix was not published from this pool");
    return -1;
  }
  if (prefix->retained_slot < 0) {
    ignis_seq_set_last_error(
        "ignis_seq_prefix_snapshot: the prefix's image was released with its handle");
    return -1;
  }
  try {
    // GitHub #622: the shared pages, then with the MTP head the copy of the
    // last page -- the pages the publisher stood on, as a checkpoint's blob
    // ends with its tail.
    const std::int32_t last_page = prefix->last.valid() ? prefix->last.page_ids()[0] : -1;
    const std::uint32_t pages    = ignis_seq_prefix_total_pages(*prefix) + (last_page >= 0 ? 1u : 0u);
    if (window != nullptr) {
      ignis_seq_write_materialized_window(*pool, prefix, last_page,
                                          static_cast<std::uint32_t>(prefix->retained_slot),
                                          prefix->progress, pages, dst, dst_bytes, *window);
      return 0;
    }
    ignis_seq_write_materialized_blob(*pool, prefix, last_page,
                                      static_cast<std::uint32_t>(prefix->retained_slot),
                                      prefix->progress, pages, dst, dst_bytes);
    return 0;
  } catch (const std::exception &e) {
    ignis_seq_set_last_error(std::string("ignis_seq_prefix_snapshot: ") + e.what());
    return -1;
  }
}

extern "C" int32_t ignis_seq_prefix_stats(const struct ignis_seq_prefix *prefix,
                                           struct ignis_seq_prefix_stats *out_stats) {
  if (prefix == nullptr || out_stats == nullptr) {
    return -1;
  }
  if (refuses_a_link(*prefix, "ignis_seq_prefix_stats")) {
    return -1;
  }
  out_stats->tokens = prefix->tokens;
  // Its own pages: what comes back to the pool when this entry drops. A
  // chained entry's ancestors give theirs back separately (GitHub #187), and
  // `tokens` is what the head as a whole covers.
  out_stats->pages             = prefix->kv.mapped_page_count() + prefix->last.mapped_page_count();
  out_stats->refcount          = prefix->refcount;
  out_stats->clone_image_bytes = prefix->retained_slot >= 0 ? prefix->image_bytes : 0;
  out_stats->clone_count       = prefix->clone_count;
  out_stats->last_clone_micros = prefix->last_clone_micros;
  return 0;
}
