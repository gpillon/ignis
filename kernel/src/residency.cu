// ignis kernel leaf: Flash-Next's expert residency, the device side -- OURS (see
// kernel/include/ignis_residency.h; the policy is crates/core/src/residency/policy.rs).
//
// One layer step is these launches, on the caller's stream unless named:
//   resolve_demand    one CTA: classify the selection, stamp hits, place misses (free slot,
//                     else the LRU victim in decode, else the staging ring in prefill), write
//                     the slot table and the demand copy jobs -- after making the selection
//                     from the router's logits itself in a routed step (GitHub #306), and,
//                     rebalancing, at a decode step of layer 0, after the round's rebalance;
//   resolve_prefetch  one CTA: place the lookahead's prefetches and their copy jobs -- on the
//                     caller's stream in a whole step, on the prefetch stream in a split one;
//   copy              rebalancing, at a decode step of layer 0: the relocation jobs the round's
//                     rebalance queued (none but at a check that moved an extent), VRAM to VRAM,
//                     timing itself into the decode stall;
//   copy              a small grid copying the demand jobs from the mapped host pool, timing
//                     itself into its phase's stall;
//   copy              the same over the prefetch jobs, on the prefetch stream, beside the
//                     expert op, after the demand copy.
// Everything the resolve decides lives in device memory, so the host never waits on it.
// Lending (struct ignis_residency_lend_desc) adds two calls between forwards, eager and synchronous:
//   lend              one CTA: each lent extent of the ring joins the class it is cut for, free;
//   hand_back         one CTA evicting each class's oldest past the slots it keeps, then per lent
//                     extent one CTA moving its survivors to free slots it keeps and a copy of them,
//                     VRAM to VRAM, timing itself into the prefill stall, then one thread closing
//                     the books.
// GitHub #934: the solo read's loan is a second group of lent extents, lent and handed back the
// same way on its own (ignis_residency_lend_solo, ignis_residency_take_solo).

#include "ignis_residency.h"

#include "moe_common.cuh"
#include "moe_router_select.cuh"
#include "pdl_launch.cuh"

#include <cub/block/block_scan.cuh>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace {

thread_local std::string g_error = "no error";

int32_t fail(const std::string &message) {
  g_error = message;
  return -1;
}

// A failure is reported through the return value and consumed from the thread's last error:
// left there, it would be read back by the next launch check and blamed on that launch.
#define RESIDENCY_CUDA(expr)                                                                      \
  do {                                                                                            \
    const cudaError_t status_ = (expr);                                                           \
    if (status_ != cudaSuccess) {                                                                 \
      (void)cudaGetLastError();                                                                   \
      return fail(std::string(#expr) + ": " + cudaGetErrorString(status_));                       \
    }                                                                                             \
  } while (0)

constexpr uint32_t kClasses = IGNIS_RESIDENCY_CLASSES;
constexpr uint32_t kThreads = 1024;
constexpr uint32_t kMaxKeysPerLayer = 2 * IGNIS_MOE_MAX_EXPERTS;  // one thread per key
static_assert(kMaxKeysPerLayer <= kThreads, "the resolve classifies one key per thread");
constexpr uint32_t kNone = 0xFFFFFFFFu;
constexpr uint32_t kKeyBits = 20;  // keys and slot indices fit below 2^20
constexpr unsigned long long kNoSlot = ~0ull;
constexpr unsigned long long kNoTime = ~0ull;  // no demand copy in flight
constexpr uint8_t kPrefetched = 1;
constexpr uint8_t kStaged = 2;
// Rebalancing: evicted, its class's eviction count then in ghost_at, until it is admitted again.
constexpr uint8_t kGhost = 4;
// A pinned key's slot_of: this bit and its slot past its class's LRU slots (never an LRU index).
constexpr int32_t kPinnedSlot = 1 << 30;
constexpr uint32_t kLists = IGNIS_RESIDENCY_LISTS;
// Lending's two groups of lent extents (GitHub #934): the staging ring's and the solo read's loan's.
constexpr uint32_t kRingGroup = 0;
constexpr uint32_t kSoloGroup = 1;
enum List : uint32_t { kHits = 0, kPrefetchHits, kMisses, kEvictions, kPrefetches, kDropped };

struct Job {
  const uint4 *src;
  uint4 *dst;
  unsigned long long vectors;  // 16-byte units
};

struct Counters {
  unsigned long long hits[kClasses][2];
  unsigned long long misses[kClasses][2];
  unsigned long long prefetch_issued;
  unsigned long long prefetch_used;
  unsigned long long bytes_moved[2];
  unsigned long long stall_nanos[2];
};
static_assert(sizeof(Counters) == sizeof(ignis_residency_counters), "counters mirror the ABI");

struct Report {
  uint32_t status;
  uint32_t count[kLists];
  uint32_t reserved;
  unsigned long long bytes_moved;
};
static_assert(sizeof(Report) == sizeof(ignis_residency_report), "report mirrors the ABI");

// Device-resident scalars of the policy's state.
struct State {
  unsigned long long clock;
  uint32_t used[kClasses];
  uint32_t half_layer[2];      // the layer a ring half is staged for, or kNone
  unsigned long long half_fill[2];
  uint32_t half_count[2];
  uint32_t n_demand;
  uint32_t n_prefetch;
  // The layer of the last committed step, or kNone: a ring half tagged with the current layer
  // holds this step's lookahead only when the last step was another layer; after a step of the
  // same layer (a restarted forward) it holds that step's own, released, entries.
  uint32_t last_layer;
  // What a step's demand half leaves its prefetch half (resolve_prefetch): the refusal, the
  // report's list counts and the bytes the demand half moved.
  uint32_t step_status;
  uint32_t step_count[kLists];
  unsigned long long step_moved;
  // The demand copy in flight: its blocks' earliest start (kNoTime between copies) and how many
  // blocks are done; its last block adds the span to the stall and resets both.
  unsigned long long copy_start;
  uint32_t copy_done;
  // LRU slots per class now: the desc's capacity until a rebalance moves an extent.
  uint32_t cap[kClasses];
  // Rebalancing (policy.rs's Rebalancing): decode rounds, extents moved, the relocation copies the
  // last check queued, evictions per class (wrapping, the ghosts' clock) and decode demand misses
  // on a ghost within its class's window since the last check.
  unsigned long long rounds;
  unsigned long long transfers;
  uint32_t n_reloc;
  uint16_t evict_count[kClasses];
  unsigned long long ghost_hits[kClasses];
  // Lending (policy.rs's Lending): per class the slots lent now (within cap), the ring's and the
  // solo read's loan's; whether each group is lent (kRingGroup, kSoloGroup); the lends and
  // hand-backs, the projections the hand-backs evicted and the bytes they copied out.
  uint32_t lent[kClasses];
  uint32_t is_lent[2];
  unsigned long long lends, hand_backs, hand_back_evicted, relocated_bytes;
};

// Everything the kernels read, by value.
struct Dev {
  uint32_t layers, experts, width, prefill_width;  // a decode and a prefill step's lookahead width
  uint32_t top_k;                                  // experts a token selects
  unsigned long long record_bytes[kClasses];  // the LRU slots per class are State::cap
  unsigned long long budget_one_row, budget_per_row;  // a decode step's prefetch budget
  unsigned long long half_bytes;
  const uint8_t *cls;        // [keys] class of each projection
  const uint8_t *k2;         // [keys]
  const unsigned long long *host_off;  // [keys]
  const uint8_t *host;       // the pool as the device sees it
  int32_t *slot_of;          // [keys] slot in its class, or -1
  uint8_t *flags;            // [keys] kPrefetched | kStaged
  ignis_moe_slot *table;     // [keys]
  uint8_t *pool[kClasses];
  uint32_t *owner[kClasses];               // [capacity] key or kNone
  unsigned long long *stamp[kClasses];     // [capacity]
  uint8_t *ring;
  uint32_t *half_keys;       // [2][experts * 2]
  State *st;
  Job *demand;               // [experts * 2]
  Job *prefetch;             // [experts * 2]
  Counters *counters;
  Report *report;            // [layers], NULL without a report
  uint32_t *report_entries;  // [layers][kLists][4 * experts]
  ignis_residency_mirror *mirror;  // mapped host memory, or NULL
  // Rebalancing (ignis_residency_rebalance); `period` 0 = no check. The extents below exist when
  // rebalancing or lending, and `n_ext` 0 is the fixed split's pools with nothing below set.
  uint32_t period, ratio_permille, min_slots, min_gain_permille;
  uint32_t max_slots[kClasses];  // the most slots class c receives (a rebalance) or is lent up to;
                                 // owner[c], stamp[c], slot_ext[c] hold lru_slots
  uint32_t window[kClasses];     // a class's ghost window: an extent's slots of it
  uint32_t n_ext;
  // Lending: extents [n_own, n_ext) are lent ones, [n_own, n_ring) the solo read's loan's (GitHub
  // #934; none without its block) and [n_ring, n_ext) the ring's; lent_home[e - n_own] the class
  // extent e is cut for and lent_cut its slots; ext_owner kNone while it is not lent. n_own == n_ext
  // without lending.
  uint32_t n_own, n_ring;
  uint32_t *lent_home, *lent_cut;
  unsigned long long *ext_base;   // [n_ext] device address of the extent
  unsigned long long *ext_bytes;  // [n_ext]
  uint32_t *ext_owner;            // [n_ext] its class now
  uint32_t *ext_first;            // [n_ext] its first slot in its class's slots
  uint32_t *ext_slots;            // [n_ext] its class's slots in it
  uint16_t *slot_ext[kClasses];   // [max_slots] the extent each slot lies in
  uint16_t *ghost_at;             // [keys]
  Job *reloc;                     // [max_ext_slots] the relocation copies
  uint32_t *reloc_src, *reloc_dst;  // [max_ext_slots] scratch: slots moved from and to
};

// A slot's device address: in its class's pool on the fixed split, else in its extent.
__device__ __forceinline__ uint8_t *slot_addr(const Dev &d, uint32_t c, uint32_t slot) {
  if (d.n_ext == 0) return d.pool[c] + static_cast<unsigned long long>(slot) * d.record_bytes[c];
  const uint32_t e = d.slot_ext[c][slot];
  return reinterpret_cast<uint8_t *>(d.ext_base[e]) +
         static_cast<unsigned long long>(slot - d.ext_first[e]) * d.record_bytes[c];
}

// A step's lookahead width: a prefill step's own, else the decode width (the host's width_of).
__device__ __forceinline__ uint32_t width_of(const Dev &d, uint32_t phase) {
  return phase == IGNIS_RESIDENCY_PREFILL ? d.prefill_width : d.width;
}

// A decode step's prefetch budget for its `rows` lookahead rows (the host's PrefetchBudget::
// bytes_for): one row's, and budget_per_row more per further row, saturating to no budget; no
// rows is one row's.
__device__ __forceinline__ unsigned long long budget_of(const Dev &d, uint32_t rows) {
  const unsigned long long further = rows > 0 ? rows - 1 : 0;
  if (further > 0 && d.budget_per_row > (IGNIS_RESIDENCY_NO_BUDGET - d.budget_one_row) / further) {
    return IGNIS_RESIDENCY_NO_BUDGET;
  }
  return d.budget_one_row + d.budget_per_row * further;
}


// ---- block-wide helpers (every thread calls them) ----------------------------------------------

__device__ unsigned long long block_min(unsigned long long v, unsigned long long *scratch) {
  for (int o = 16; o > 0; o >>= 1) {
    const unsigned long long w = __shfl_down_sync(0xffffffffu, v, o);
    v = w < v ? w : v;
  }
  const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  __syncthreads();
  if (lane == 0) scratch[warp] = v;
  __syncthreads();
  if (warp == 0) {
    v = lane < (blockDim.x >> 5) ? scratch[lane] : kNoSlot;
    for (int o = 16; o > 0; o >>= 1) {
      const unsigned long long w = __shfl_down_sync(0xffffffffu, v, o);
      v = w < v ? w : v;
    }
    if (lane == 0) scratch[0] = v;
  }
  __syncthreads();
  return scratch[0];
}

// A slot's ordering value for find_slot, from its owner `o` and stamp.
__device__ __forceinline__ unsigned long long slot_order(uint32_t s, uint32_t o, unsigned long long stamp,
                                                         unsigned long long now, bool may_evict) {
  if (o == kNone) return s;
  if (!may_evict || stamp == now) return kNoSlot;
  return (stamp << kKeyBits) | o;
}

// The slot a projection of class `c` takes: a free one if any (the lowest index), else -- when
// `may_evict` -- the unpinned slot with the smallest (stamp, key). -1 when there is none. A free
// slot's ordering value is its index (< 2^20); an occupied one's is stamp << 20 | key with
// stamp >= 1, so every free slot orders first; a slot stamped `now` is pinned.
// GitHub #860: each thread reads its slots' owners and stamps four at a time, all eight loads in
// flight together (a stamp is read whether or not it decides), and keeps the slot of its own
// best; values are unique (a free slot's is its index, an occupied one's carries its key), so the
// one thread holding the block's minimum names the slot, with no read of slot_of.
__device__ int32_t find_slot(const Dev &d, uint32_t c, unsigned long long now, bool may_evict,
                             unsigned long long *scratch) {
  __shared__ int32_t s_found;
  unsigned long long best = kNoSlot;
  int32_t best_slot = -1;
  const uint32_t cap = d.st->cap[c];
  const uint32_t *owner = d.owner[c];
  const unsigned long long *stamp = d.stamp[c];
  const uint32_t step = blockDim.x;
  uint32_t s = threadIdx.x;
  constexpr uint32_t kUnroll = 4;
  for (; s + (kUnroll - 1) * step < cap; s += kUnroll * step) {
    uint32_t o[kUnroll];
    unsigned long long m[kUnroll];
#pragma unroll
    for (uint32_t u = 0; u < kUnroll; ++u) {
      o[u] = owner[s + u * step];
      m[u] = stamp[s + u * step];
    }
#pragma unroll
    for (uint32_t u = 0; u < kUnroll; ++u) {
      const unsigned long long v = slot_order(s + u * step, o[u], m[u], now, may_evict);
      if (v < best) {
        best = v;
        best_slot = static_cast<int32_t>(s + u * step);
      }
    }
  }
  for (; s < cap; s += step) {
    const unsigned long long v = slot_order(s, owner[s], stamp[s], now, may_evict);
    if (v < best) {
      best = v;
      best_slot = static_cast<int32_t>(s);
    }
  }
  const unsigned long long low = block_min(best, scratch);
  if (low == kNoSlot) return -1;
  // Read by every thread before any of them enters the next find_slot's block_min, whose barriers
  // come before this write.
  if (best == low) s_found = best_slot;
  __syncthreads();
  return s_found;
}

__device__ void report_push(const Dev &d, uint32_t *entries, uint32_t list, uint32_t *count,
                            uint32_t entry) {
  // A list holds 4 * experts entries (last_report refuses a longer count before reading any).
  if (entries != nullptr && *count < 4 * d.experts) entries[list * 4 * d.experts + *count] = entry;
  ++*count;
}

// An eviction from class `c` while rebalancing (one thread at a time): the victim becomes the
// class's ghost at its eviction count after this eviction.
__device__ __forceinline__ void mark_ghost(const Dev &d, uint32_t key, uint16_t count) {
  d.flags[key] = kGhost;
  d.ghost_at[key] = count;
}

// Places `key` (of class `c`) in slot `slot` of its class (one thread): evicts the slot's owner,
// writes the slot table, queues the copy. GitHub #860: everything it reads is read first, so the
// loads are in flight together rather than each behind the stores before it.
__device__ void place(const Dev &d, uint32_t key, uint32_t c, int32_t slot,
                      unsigned long long now, bool prefetched, Job *jobs, uint32_t *n_jobs,
                      uint32_t *entries, uint32_t *count) {
  const uint32_t old = d.owner[c][slot];
  const uint8_t k2 = d.k2[key];
  const unsigned long long host_off = d.host_off[key];
  uint8_t *dst = slot_addr(d, c, static_cast<uint32_t>(slot));
  if (old == kNone) {
    ++d.st->used[c];
  } else {
    d.slot_of[old] = -1;
    d.flags[old] = 0;
    d.table[old] = ignis_moe_slot{nullptr, 0, 0};
    report_push(d, entries, kEvictions, &count[kEvictions], old);
    // Only a decode step evicts (a prefill takes free slots only).
    if (d.period != 0) mark_ghost(d, old, ++d.st->evict_count[c]);
  }
  d.owner[c][slot] = key;
  d.stamp[c][slot] = now;
  d.slot_of[key] = slot;
  d.flags[key] = prefetched ? kPrefetched : 0;
  d.table[key] = ignis_moe_slot{dst, k2, 0};
  jobs[(*n_jobs)++] = Job{reinterpret_cast<const uint4 *>(d.host + host_off), reinterpret_cast<uint4 *>(dst),
                          d.record_bytes[c] / 16};
}

// Stages `key` in ring half `h`, tagged `layer` (one thread).
__device__ void stage(const Dev &d, uint32_t key, uint32_t h, uint32_t layer, Job *jobs,
                      uint32_t *n_jobs) {
  const unsigned long long bytes = d.record_bytes[d.cls[key]];
  const unsigned long long off = d.st->half_fill[h];
  // The plan sizes a half for a whole layer; a device-only residency's ring may be 0, and it never
  // gets here (its steps refuse a miss, its prefetches place nothing).
  if (off + bytes > d.half_bytes) __trap();
  d.st->half_fill[h] = off + bytes;
  d.st->half_layer[h] = layer;
  d.half_keys[h * 2 * d.experts + d.st->half_count[h]++] = key;
  uint8_t *dst = d.ring + h * d.half_bytes + off;
  d.flags[key] = kStaged;
  d.table[key] = ignis_moe_slot{dst, d.k2[key], 0};
  jobs[(*n_jobs)++] = Job{reinterpret_cast<const uint4 *>(d.host + d.host_off[key]),
                          reinterpret_cast<uint4 *>(dst), bytes / 16};
}

using BlockScan = cub::BlockScan<uint32_t, kThreads>;

// Saturating a * b: the policy model's u64::saturating_mul.
__device__ __forceinline__ unsigned long long sat_mul(unsigned long long a, unsigned long long b) {
  return b != 0 && a > ~0ull / b ? ~0ull : a * b;
}

// The block's sum of `v` (every thread calls it and gets it).
__device__ unsigned long long block_sum(unsigned long long v, unsigned long long *scratch) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  __syncthreads();
  if (lane == 0) scratch[warp] = v;
  __syncthreads();
  if (warp == 0) {
    v = lane < (blockDim.x >> 5) ? scratch[lane] : 0;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if (lane == 0) scratch[0] = v;
  }
  __syncthreads();
  return scratch[0];
}

// The round's rebalance (every thread calls it, at a decode step of layer 0 whose ids are valid,
// before it classifies): crates/core's ResidencyModel::rebalance_round, exactly. It counts the
// round and, every `period`-th one, moves at most one extent: from the class whose ghost hits
// (decode demand misses on a projection it evicted within its window) cost the fewest bytes since
// the last check to the class whose cost the most, when the recipient's is above the donor's by
// `ratio_permille` and reaches `min_gain_permille` of the extent's bytes. The donor's oldest
// projections by (stamp, key) are evicted until the rest fit
// (pushed to the step's eviction list, counted in `*evicted`); of the donor's extents of the size
// the rule picked, the one with the fewest projections left moves, those are queued as relocation
// copies into the donor's free slots (the order the copies and the outcome never depend on), and
// the donor's slots past it shift down by its slots. The recipient's new slots follow its own.
__device__ void rebalance(const Dev &d, uint32_t *entries, uint32_t *evicted) {
  __shared__ unsigned long long s_red[32];
  __shared__ unsigned long long s_extent_bytes;
  __shared__ uint32_t s_due, s_go, s_from, s_to, s_k, s_gives, s_x, s_found;
  __shared__ BlockScan::TempStorage s_scan;
  State *st = d.st;
  const uint32_t t = threadIdx.x;
  if (t == 0) {
    s_due = ++st->rounds % d.period == 0;
    s_go = 0;
  }
  __syncthreads();
  if (!s_due) return;

  // The decision, on one thread: few classes, a few hundred extents.
  if (t == 0) {
    unsigned long long cost[kClasses];
    for (uint32_t c = 0; c < kClasses; ++c) {
      cost[c] = sat_mul(st->ghost_hits[c], d.record_bytes[c]);
      st->ghost_hits[c] = 0;
    }
    int32_t to = -1;
    for (uint32_t c = 0; c < kClasses; ++c) {
      if (cost[c] > 0 && st->cap[c] < d.max_slots[c] && (to < 0 || cost[c] > cost[to])) to = static_cast<int32_t>(c);
    }
    if (to >= 0) {
      const uint32_t room = d.max_slots[to] - st->cap[to];
      uint32_t best_slots[kClasses], best_gives[kClasses];
      unsigned long long best_bytes[kClasses];
      bool any[kClasses];
      for (uint32_t c = 0; c < kClasses; ++c) any[c] = false;
      // A class's own extents only, its own slots toward its minimum: lent ones go back.
      for (uint32_t e = 0; e < d.n_own; ++e) {
        const uint32_t c = d.ext_owner[e];
        if (c == static_cast<uint32_t>(to)) continue;
        const uint32_t own = st->cap[c] - st->lent[c];
        const uint32_t keep = own > d.min_slots ? own - d.min_slots : 0;
        const uint32_t slots = d.ext_slots[e];
        const unsigned long long bytes = d.ext_bytes[e];
        const unsigned long long fit = bytes / d.record_bytes[to];
        const uint32_t gives = static_cast<uint32_t>(fit < room ? fit : room);
        if (slots > keep || gives == 0) continue;
        const bool better = !any[c] || gives > best_gives[c] ||
                            (gives == best_gives[c] && (slots < best_slots[c] || (slots == best_slots[c] && bytes < best_bytes[c])));
        if (better) {
          any[c] = true;
          best_gives[c] = gives;
          best_slots[c] = slots;
          best_bytes[c] = bytes;
        }
      }
      int32_t from = -1;
      for (uint32_t c = 0; c < kClasses; ++c) {
        if (any[c] && (from < 0 || cost[c] < cost[from])) from = static_cast<int32_t>(c);
      }
      if (from >= 0 && cost[to] > cost[from] && sat_mul(cost[to], 1000) >= sat_mul(cost[from], d.ratio_permille) &&
          sat_mul(cost[to], 1000) >= sat_mul(best_bytes[from], d.min_gain_permille)) {
        s_go = 1;
        s_from = static_cast<uint32_t>(from);
        s_to = static_cast<uint32_t>(to);
        s_k = best_slots[from];
        s_gives = best_gives[from];
        s_extent_bytes = best_bytes[from];
      }
    }
  }
  __syncthreads();
  if (!s_go) return;
  const uint32_t from = s_from, to = s_to, k = s_k, gives = s_gives;
  const uint32_t cap_from = st->cap[from], cap_to = st->cap[to];
  const uint32_t used = st->used[from];
  const uint32_t n_evict = used > cap_from - k ? used - (cap_from - k) : 0;
  uint32_t *owner = d.owner[from];
  unsigned long long *stamp = d.stamp[from];
  const auto order = [&](uint32_t i) { return (stamp[i] << kKeyBits) | owner[i]; };

  // The donor's `n_evict` oldest: everything at or below the smallest V that many order at or below.
  if (n_evict > 0) {
    unsigned long long lo = 0, hi = ~0ull;
    while (lo < hi) {
      const unsigned long long mid = lo + (hi - lo) / 2;
      unsigned long long below = 0;
      for (uint32_t i = t; i < cap_from; i += blockDim.x) below += owner[i] != kNone && order(i) <= mid;
      if (block_sum(below, s_red) >= n_evict) {
        hi = mid;
      } else {
        lo = mid + 1;
      }
    }
    const uint16_t count = static_cast<uint16_t>(st->evict_count[from] + n_evict);
    for (uint32_t i = t; i < cap_from; i += blockDim.x) {
      const uint32_t o = owner[i];
      if (o == kNone || order(i) > lo) continue;
      owner[i] = kNone;
      d.slot_of[o] = -1;
      d.table[o] = ignis_moe_slot{nullptr, 0, 0};
      mark_ghost(d, o, count);
      const uint32_t at = atomicAdd(evicted, 1u);
      if (entries != nullptr && at < 4 * d.experts) entries[kEvictions * 4 * d.experts + at] = o;
    }
    __syncthreads();
    if (t == 0) {
      st->used[from] = used - n_evict;
      st->evict_count[from] = count;
    }
  }

  // The extent that moves: of the donor's own of the picked size, the fewest projections left,
  // then the lowest first slot.
  unsigned long long best = kNoSlot;
  for (uint32_t e = t; e < d.n_own; e += blockDim.x) {
    if (d.ext_owner[e] != from || d.ext_slots[e] != k || d.ext_bytes[e] != s_extent_bytes) continue;
    const uint32_t first = d.ext_first[e];
    unsigned long long left = 0;
    for (uint32_t i = first; i < first + k; ++i) left += owner[i] != kNone;
    const unsigned long long v = (left << 32) | first;
    best = v < best ? v : best;
  }
  best = block_min(best, s_red);
  const uint32_t first = static_cast<uint32_t>(best & 0xFFFFFFFFu), left = static_cast<uint32_t>(best >> 32);
  for (uint32_t e = t; e < d.n_own; e += blockDim.x) {
    if (d.ext_owner[e] == from && d.ext_first[e] == first) s_x = e;
  }
  if (t == 0) s_found = 0;
  __syncthreads();
  const uint32_t x = s_x;

  // Its projections, in slot order, and as many free donor slots outside it, in slot order.
  for (uint32_t base = first; base < first + k; base += blockDim.x) {
    const uint32_t i = base + t;
    const uint32_t flag = i < first + k && owner[i] != kNone;
    uint32_t pos, total;
    BlockScan(s_scan).ExclusiveSum(flag, pos, total);
    if (flag) d.reloc_src[s_found + pos] = i;
    __syncthreads();
    if (t == 0) s_found += total;
    __syncthreads();
  }
  if (t == 0) s_found = 0;
  __syncthreads();
  for (uint32_t base = 0; base < cap_from && s_found < left; base += blockDim.x) {
    const uint32_t i = base + t;
    const uint32_t flag = i < cap_from && (i < first || i >= first + k) && owner[i] == kNone;
    uint32_t pos, total;
    BlockScan(s_scan).ExclusiveSum(flag, pos, total);
    if (flag && s_found + pos < left) d.reloc_dst[s_found + pos] = i;
    __syncthreads();
    if (t == 0) s_found += total;
    __syncthreads();
  }

  // The relocation: the projection's slot, its table entry and its copy job.
  const unsigned long long vectors = d.record_bytes[from] / 16;
  for (uint32_t j = t; j < left; j += blockDim.x) {
    const uint32_t src = d.reloc_src[j], dst = d.reloc_dst[j];
    const uint32_t o = owner[src];
    owner[dst] = o;
    stamp[dst] = stamp[src];
    owner[src] = kNone;
    d.slot_of[o] = static_cast<int32_t>(dst);
    uint8_t *to_bytes = slot_addr(d, from, dst);
    d.table[o] = ignis_moe_slot{to_bytes, d.k2[o], 0};
    d.reloc[j] = Job{reinterpret_cast<const uint4 *>(slot_addr(d, from, src)), reinterpret_cast<uint4 *>(to_bytes), vectors};
  }
  __syncthreads();

  // The donor's slots past the extent shift down by its slots, in chunks read before written.
  for (uint32_t base = first + k; base < cap_from; base += blockDim.x) {
    const uint32_t i = base + t;
    uint32_t o = kNone;
    unsigned long long s = 0;
    uint16_t e = 0;
    if (i < cap_from) {
      o = owner[i];
      s = stamp[i];
      e = d.slot_ext[from][i];
    }
    __syncthreads();
    if (i < cap_from) {
      owner[i - k] = o;
      stamp[i - k] = s;
      d.slot_ext[from][i - k] = e;
      if (o != kNone) d.slot_of[o] = static_cast<int32_t>(i - k);
    }
    __syncthreads();
  }
  for (uint32_t e = t; e < d.n_ext; e += blockDim.x) {
    if (d.ext_owner[e] == from && d.ext_first[e] > first) d.ext_first[e] -= k;
  }
  // The extent becomes the recipient's, its slots after the recipient's own.
  for (uint32_t j = t; j < gives; j += blockDim.x) {
    d.owner[to][cap_to + j] = kNone;
    d.stamp[to][cap_to + j] = 0;
    d.slot_ext[to][cap_to + j] = static_cast<uint16_t>(x);
  }
  __syncthreads();
  if (t == 0) {
    d.ext_owner[x] = to;
    d.ext_first[x] = cap_to;
    d.ext_slots[x] = gives;
    st->cap[from] = cap_from - k;
    st->cap[to] = cap_to + gives;
    st->n_reloc = left;
    ++st->transfers;
  }
  __syncthreads();
  // The host mirror's LRU slots per class and extents moved, written here alone: a step that moves
  // no extent writes neither (ADR 0107). The split before the count, so a reader that reads the
  // count first and finds this transfer reads its split.
  if (d.mirror != nullptr) {
    if (t < kClasses) {
      d.mirror->capacity[t] = st->cap[t];
      __threadfence_system();
    }
    __syncthreads();
    if (t == 0) d.mirror->transfers = st->transfers;
  }
}

// ---- lending (ignis_residency_lend, ignis_residency_hand_back) ------------------------------------

// Lending's totals into the host mirror, when there is one (one thread), written by a lend and a
// hand-back alone: a step writes none of them (ADR 0107). The split, the slots in use, the lent
// bytes and the hand-backs' evictions and copies before the counts, so a reader that reads a count
// first and finds this lend or hand-back reads what it left.
__device__ void mirror_lending(const Dev &d) {
  if (d.mirror == nullptr) return;
  const State *st = d.st;
  unsigned long long lent_bytes = 0;
  for (uint32_t c = 0; c < kClasses; ++c) {
    d.mirror->in_use[c] = st->used[c];
    d.mirror->capacity[c] = st->cap[c];
    lent_bytes += static_cast<unsigned long long>(st->lent[c]) * d.record_bytes[c];
  }
  d.mirror->lent_bytes = lent_bytes;
  d.mirror->hand_back_evicted = st->hand_back_evicted;
  d.mirror->relocated_bytes = st->relocated_bytes;
  __threadfence_system();
  d.mirror->lends = st->lends;
  d.mirror->hand_backs = st->hand_backs;
}

// crates/core's ResidencyModel::lend and lend_solo (one CTA, between forwards): each lent extent of
// `group`, [from, to), in index order joins the class it is cut for with as many of its slots as the
// class has projections to fill beyond its slots now (max_slots), after the class's slots, free.
// Nothing while the group is lent.
__global__ void __launch_bounds__(kThreads) lend_kernel(Dev d, uint32_t from, uint32_t to, uint32_t group) {
  __shared__ uint32_t s_skip, s_c, s_first, s_gives;
  State *st = d.st;
  const uint32_t t = threadIdx.x;
  if (t == 0) s_skip = st->is_lent[group];
  __syncthreads();
  if (s_skip) return;
  for (uint32_t e = from; e < to; ++e) {
    if (t == 0) {
      const uint32_t c = d.lent_home[e - d.n_own];
      const uint32_t cap = st->cap[c];
      const uint32_t room = d.max_slots[c] > cap ? d.max_slots[c] - cap : 0;
      const uint32_t cut = d.lent_cut[e - d.n_own];
      s_c = c;
      s_first = cap;
      s_gives = cut < room ? cut : room;
      if (s_gives > 0) {
        d.ext_owner[e] = c;
        d.ext_first[e] = cap;
        d.ext_slots[e] = s_gives;
        st->cap[c] = cap + s_gives;
        st->lent[c] += s_gives;
      }
    }
    __syncthreads();
    for (uint32_t j = t; j < s_gives; j += blockDim.x) {
      d.owner[s_c][s_first + j] = kNone;
      d.stamp[s_c][s_first + j] = 0;
      d.slot_ext[s_c][s_first + j] = static_cast<uint16_t>(e);
    }
    __syncthreads();
  }
  if (t == 0) {
    st->is_lent[group] = 1;
    ++st->lends;
    mirror_lending(d);
  }
}

// The hand-back's first kernel (crates/core's ResidencyModel::hand_back and hand_back_solo, one CTA):
// each class holding lent slots of the group handed back, extents [from, to), evicts its oldest
// projections by (stamp, key) until the rest fit the slots it keeps: its own and the other group's
// lent ones. No eviction is a ghost: the class did not ask to lose those slots. With a report, layer
// 0's report holds them.
__global__ void __launch_bounds__(kThreads) hand_back_evict_kernel(Dev d, uint32_t from, uint32_t to) {
  __shared__ unsigned long long s_red[32];
  __shared__ uint32_t s_evicted, s_going;
  State *st = d.st;
  const uint32_t t = threadIdx.x;
  uint32_t *entries = d.report_entries;  // layer 0's lists
  if (t == 0) s_evicted = 0;
  __syncthreads();
  for (uint32_t c = 0; c < kClasses; ++c) {
    // The class's slots in the group's extents: a few hundred extents at most, on one thread.
    if (t == 0) {
      uint32_t going = 0;
      for (uint32_t x = from; x < to; ++x) going += d.ext_owner[x] == c ? d.ext_slots[x] : 0;
      s_going = going;
    }
    __syncthreads();
    const uint32_t cap = st->cap[c], used = st->used[c], keep = cap - s_going;
    const uint32_t n_evict = used > keep ? used - keep : 0;
    __syncthreads();  // every thread has read the class's state before thread 0 changes it
    if (n_evict == 0) continue;
    uint32_t *owner = d.owner[c];
    const unsigned long long *stamp = d.stamp[c];
    const auto order = [&](uint32_t i) { return (stamp[i] << kKeyBits) | owner[i]; };
    // The `n_evict` oldest: everything at or below the smallest V that many order at or below.
    unsigned long long lo = 0, hi = ~0ull;
    while (lo < hi) {
      const unsigned long long mid = lo + (hi - lo) / 2;
      unsigned long long below = 0;
      for (uint32_t i = t; i < cap; i += blockDim.x) below += owner[i] != kNone && order(i) <= mid;
      if (block_sum(below, s_red) >= n_evict) {
        hi = mid;
      } else {
        lo = mid + 1;
      }
    }
    for (uint32_t i = t; i < cap; i += blockDim.x) {
      const uint32_t o = owner[i];
      if (o == kNone || order(i) > lo) continue;
      owner[i] = kNone;
      d.slot_of[o] = -1;
      d.flags[o] = 0;
      d.table[o] = ignis_moe_slot{nullptr, 0, 0};
      const uint32_t at = atomicAdd(&s_evicted, 1u);
      if (entries != nullptr && at < 4 * d.experts) entries[kEvictions * 4 * d.experts + at] = o;
    }
    __syncthreads();
    if (t == 0) st->used[c] = used - n_evict;
    __syncthreads();
  }
  if (t == 0) {
    st->hand_back_evicted += s_evicted;
    if (d.report != nullptr) {
      d.report->status = 0;
      for (uint32_t l = 0; l < kLists; ++l) d.report->count[l] = 0;
      d.report->count[kEvictions] = s_evicted;
      d.report->bytes_moved = 0;
    }
  }
}

// The hand-back of lent extent `x` of the group [from, to) (one CTA; the extents in index order, each
// after the copy of the one before): the projections it holds move to free slots its class keeps
// (outside every extent of the group, in slot order; the eviction left as many as it holds), queued
// as relocation copies; its class's slots past it shift down by its slots, and it leaves the class.
// Nothing for an extent that is not lent.
__global__ void __launch_bounds__(kThreads) hand_back_extent_kernel(Dev d, uint32_t x, uint32_t from, uint32_t to) {
  __shared__ uint32_t s_found;
  __shared__ BlockScan::TempStorage s_scan;
  State *st = d.st;
  const uint32_t t = threadIdx.x;
  const uint32_t c = d.ext_owner[x];
  if (t == 0) st->n_reloc = 0;
  if (c == kNone) return;
  const uint32_t first = d.ext_first[x], k = d.ext_slots[x], cap = st->cap[c];
  uint32_t *owner = d.owner[c];
  unsigned long long *stamp = d.stamp[c];
  uint16_t *slot_ext = d.slot_ext[c];

  // Its projections, in slot order.
  if (t == 0) s_found = 0;
  __syncthreads();
  for (uint32_t base = first; base < first + k; base += blockDim.x) {
    const uint32_t i = base + t;
    const uint32_t flag = i < first + k && owner[i] != kNone;
    uint32_t pos, total;
    BlockScan(s_scan).ExclusiveSum(flag, pos, total);
    if (flag) d.reloc_src[s_found + pos] = i;
    __syncthreads();
    if (t == 0) s_found += total;
    __syncthreads();
  }
  const uint32_t left = s_found;
  __syncthreads();
  // As many free own slots, in slot order.
  if (t == 0) s_found = 0;
  __syncthreads();
  for (uint32_t base = 0; base < cap && s_found < left; base += blockDim.x) {
    const uint32_t i = base + t;
    const uint32_t flag = i < cap && (slot_ext[i] < from || slot_ext[i] >= to) && owner[i] == kNone;
    uint32_t pos, total;
    BlockScan(s_scan).ExclusiveSum(flag, pos, total);
    if (flag && s_found + pos < left) d.reloc_dst[s_found + pos] = i;
    __syncthreads();
    if (t == 0) s_found += total;
    __syncthreads();
  }

  // The relocation: each projection's slot, its table entry and its copy job.
  const unsigned long long vectors = d.record_bytes[c] / 16;
  for (uint32_t j = t; j < left; j += blockDim.x) {
    const uint32_t src = d.reloc_src[j], dst = d.reloc_dst[j];
    const uint32_t o = owner[src];
    owner[dst] = o;
    stamp[dst] = stamp[src];
    owner[src] = kNone;
    d.slot_of[o] = static_cast<int32_t>(dst);
    uint8_t *to_bytes = slot_addr(d, c, dst);
    d.table[o] = ignis_moe_slot{to_bytes, d.k2[o], 0};
    d.reloc[j] = Job{reinterpret_cast<const uint4 *>(slot_addr(d, c, src)), reinterpret_cast<uint4 *>(to_bytes), vectors};
  }
  __syncthreads();

  // The class's slots past the extent shift down by its slots, in chunks read before written.
  for (uint32_t base = first + k; base < cap; base += blockDim.x) {
    const uint32_t i = base + t;
    uint32_t o = kNone;
    unsigned long long s = 0;
    uint16_t e = 0;
    if (i < cap) {
      o = owner[i];
      s = stamp[i];
      e = slot_ext[i];
    }
    __syncthreads();
    if (i < cap) {
      owner[i - k] = o;
      stamp[i - k] = s;
      slot_ext[i - k] = e;
      if (o != kNone) d.slot_of[o] = static_cast<int32_t>(i - k);
    }
    __syncthreads();
  }
  for (uint32_t e = t; e < d.n_ext; e += blockDim.x) {
    if (e != x && d.ext_owner[e] == c && d.ext_first[e] > first) d.ext_first[e] -= k;
  }
  __syncthreads();
  if (t == 0) {
    d.ext_owner[x] = kNone;
    d.ext_first[x] = 0;
    d.ext_slots[x] = 0;
    st->cap[c] = cap - k;
    st->lent[c] -= k;
    st->n_reloc = left;
    st->relocated_bytes += static_cast<unsigned long long>(left) * d.record_bytes[c];
  }
}

// The hand-back's last kernel (one thread): nothing of `group` is lent now.
__global__ void hand_back_finish_kernel(Dev d, uint32_t group) {
  if (threadIdx.x != 0) return;
  State *st = d.st;
  st->is_lent[group] = 0;
  ++st->hand_backs;
  mirror_lending(d);
}

// A step is two kernels: resolve_demand classifies the selection and places its misses (what
// the expert op waits for); resolve_prefetch then takes the lookahead's candidates. Run back to
// back they are the policy's one step. Split, the prefetch half runs on residency's prefetch
// stream beside the expert op: its candidates never evict a projection the step selected (the
// demand half stamped them `now`), so it changes nothing the op reads. The demand half's body is
// a device function: resolve_demand_routed (GitHub #306) runs it after the router's selection.
__device__ __forceinline__ void resolve_demand_step(const Dev &d, uint32_t layer, uint32_t phase, const int32_t *ids,
                                                    uint32_t tokens, const int32_t *lookahead, uint32_t rows,
                                                    uint32_t stride) {
  __shared__ uint32_t s_sel[IGNIS_MOE_MAX_EXPERTS / 32];
  __shared__ uint32_t s_list[kMaxKeysPerLayer];
  // s_held: the class's LRU slots this step's hits hold (stamped `now`), not the pinned hot set.
  __shared__ uint32_t s_need[kClasses], s_held[kClasses], s_hits[kClasses];
  __shared__ unsigned long long s_scratch[32];
  __shared__ uint32_t s_status, s_n, s_prefetch_hits;
  __shared__ BlockScan::TempStorage s_scan;

  const uint32_t t = threadIdx.x;
  const uint32_t E = d.experts, nk = 2 * E;
  const bool decode = phase == IGNIS_RESIDENCY_DECODE;
  State *st = d.st;
  Report *report = d.report != nullptr ? d.report + layer : nullptr;
  uint32_t *entries =
      d.report_entries != nullptr ? d.report_entries + layer * kLists * 4 * d.experts : nullptr;
  const bool repeat = st->last_layer == layer;

  if (t < IGNIS_MOE_MAX_EXPERTS / 32) s_sel[t] = 0;
  if (t < kClasses) s_need[t] = s_held[t] = s_hits[t] = 0;
  if (t == 0) s_status = s_n = s_prefetch_hits = 0;
  // The relocation copy launched after this step copies only what this step's rebalance queues.
  if (t == 0 && d.period != 0 && decode && layer == 0) st->n_reloc = 0;
  __syncthreads();

  // 1. The selection, and the lookahead when the step was given it whole, validated before
  //    anything changes.
  for (uint32_t i = t; i < tokens * d.top_k; i += blockDim.x) {
    const int32_t e = ids[i];
    if (e < 0 || static_cast<uint32_t>(e) >= E) {
      s_status = IGNIS_RESIDENCY_STATUS_INVALID;
    } else {
      atomicOr(&s_sel[e >> 5], 1u << (e & 31));
    }
  }
  if (lookahead != nullptr) {
    const uint32_t width = width_of(d, phase);
    for (uint32_t row = t; row < rows; row += blockDim.x) {
      uint32_t rank = 0;
      for (uint32_t j = 0; j < stride && rank < width; ++j) {
        const int32_t e = lookahead[static_cast<unsigned long long>(row) * stride + j];
        if (e < 0) continue;
        if (static_cast<uint32_t>(e) >= E) {
          s_status = IGNIS_RESIDENCY_STATUS_INVALID;
          break;
        }
        ++rank;
      }
    }
  }
  __syncthreads();
  if (s_status != 0) {
    if (t == 0 && report != nullptr) {
      report->status = s_status;
      for (uint32_t l = 0; l < kLists; ++l) report->count[l] = 0;
      report->bytes_moved = 0;
    }
    if (t == 0) {
      st->n_demand = 0;
      st->step_status = s_status;
    }
    return;
  }

  // 1b. A decode round's rebalance, before the step classifies (it belongs to the round: a step
  //     then refused for room keeps it). Its evictions open the step's eviction list.
  __shared__ uint32_t s_rebalanced;
  if (t == 0) s_rebalanced = 0;
  if (d.period != 0 && decode && layer == 0) rebalance(d, entries, &s_rebalanced);
  __syncthreads();

  // 2. Classify each key of the layer: one thread per key. A pinned key's slot lies past its
  //    class's LRU slots: resident, but outside the LRU, so the step neither stamps it nor counts
  //    it against the class's room (GitHub #329 item 12).
  const uint32_t key = layer * nk + t;
  bool selected = false, resident = false, in_lru = false, staged = false;
  uint32_t c = 0;
  if (t < nk) {
    selected = (s_sel[(t >> 1) >> 5] >> ((t >> 1) & 31)) & 1u;
    if (selected) {
      c = d.cls[key];
      const int32_t slot = d.slot_of[key];
      resident = slot >= 0;
      in_lru = resident && (slot & kPinnedSlot) == 0;
      staged = !resident && !repeat && (d.flags[key] & kStaged) &&
               st->half_layer[layer & 1] == layer;
      if (in_lru) atomicAdd(&s_held[c], 1u);
      if (!resident && !staged) atomicAdd(&s_need[c], 1u);
    }
  }
  const bool hit = selected && (resident || staged);
  const bool miss = selected && !hit;
  __syncthreads();

  // 3. A decode step whose class cannot hold its misses is refused whole; so is any step of a
  //    device-only residency that would miss, since there is no host pool to copy from.
  if (decode && t == 0) {
    for (uint32_t k = 0; k < kClasses; ++k) {
      if (s_need[k] > st->cap[k] - s_held[k]) {
        s_status = 1 + k;
        break;
      }
    }
  }
  if (d.host == nullptr && t == 0) {
    for (uint32_t k = 0; k < kClasses; ++k) {
      if (s_need[k] != 0) s_status = IGNIS_RESIDENCY_STATUS_NO_HOST;
    }
  }
  __syncthreads();
  if (s_status != 0) {
    if (t == 0 && report != nullptr) {
      report->status = s_status;
      for (uint32_t l = 0; l < kLists; ++l) report->count[l] = 0;
      report->bytes_moved = 0;
    }
    if (t == 0) {
      st->n_demand = 0;
      st->step_status = s_status;
    }
    return;
  }

  // 4. Committed: the clock, and the ring halves staged for any other layer -- or, after a step
  //    of this same layer, for this one too -- are released.
  const unsigned long long now = st->clock + 1;
  for (uint32_t h = 0; h < 2; ++h) {
    const uint32_t tag = st->half_layer[h];
    if (tag != kNone && (tag != layer || repeat)) {
      for (uint32_t i = t; i < st->half_count[h]; i += blockDim.x) {
        const uint32_t k = d.half_keys[h * nk + i];
        d.table[k] = ignis_moe_slot{nullptr, 0, 0};
        d.flags[k] = 0;
      }
    }
  }
  __syncthreads();
  if (t == 0) {
    st->clock = now;
    st->last_layer = layer;
    for (uint32_t h = 0; h < 2; ++h) {
      if (st->half_layer[h] != kNone && (st->half_layer[h] != layer || repeat)) {
        st->half_layer[h] = kNone;
        st->half_count[h] = 0;
        st->half_fill[h] = 0;
      }
    }
    st->n_demand = 0;
  }

  // 5. Hits: stamped (the LRU refresh); a prefetch's first use is a prefetch hit.
  bool prefetch_hit = false;
  if (hit) {
    if (resident) {
      if (in_lru) d.stamp[c][d.slot_of[key]] = now;
      prefetch_hit = d.flags[key] & kPrefetched;
      d.flags[key] &= static_cast<uint8_t>(~kPrefetched);
    } else {
      prefetch_hit = true;  // staged for this layer by the previous step's lookahead
    }
    atomicAdd(&s_hits[c], 1u);
    if (prefetch_hit) atomicAdd(&s_prefetch_hits, 1u);
  }
  uint32_t pos_hit, pos_pf, pos_miss, total;
  BlockScan(s_scan).ExclusiveSum(hit ? 1u : 0u, pos_hit, total);
  __syncthreads();
  if (hit && entries) entries[kHits * 2 * nk + pos_hit] = key;
  BlockScan(s_scan).ExclusiveSum(prefetch_hit ? 1u : 0u, pos_pf, total);
  __syncthreads();
  if (prefetch_hit && entries) entries[kPrefetchHits * 2 * nk + pos_pf] = key;
  BlockScan(s_scan).ExclusiveSum(miss ? 1u : 0u, pos_miss, total);
  __syncthreads();
  if (miss) s_list[pos_miss] = key;
  if (t == 0) s_n = total;
  __syncthreads();

  // Per-step tallies, kept by thread 0; the round's rebalance evicted first.
  uint32_t count[kLists] = {0, 0, 0, s_rebalanced, 0, 0};
  unsigned long long moved = 0;
  uint32_t n_demand = 0;

  // 6. Misses, in key order: a free slot, else the LRU victim (decode) or the ring (prefill).
  const uint32_t n_miss = s_n;
  for (uint32_t m = 0; m < n_miss; ++m) {
    const uint32_t k = s_list[m];
    const uint32_t mc = d.cls[k];
    const bool room = st->used[mc] < st->cap[mc];
    int32_t slot = -1;
    if (decode || room) slot = find_slot(d, mc, now, decode, s_scratch);
    if (t == 0) {
      const unsigned long long bytes = d.record_bytes[mc];
      // A decode demand miss on its class's ghost within the window: what one more extent saves.
      if (decode && d.period != 0 && (d.flags[k] & kGhost) &&
          static_cast<uint16_t>(st->evict_count[mc] - d.ghost_at[k]) < d.window[mc]) {
        ++st->ghost_hits[mc];
      }
      if (slot >= 0) {
        place(d, k, mc, slot, now, false, d.demand, &n_demand, entries, count);
        report_push(d, entries, kMisses, &count[kMisses], k);
      } else {
        stage(d, k, layer & 1, layer, d.demand, &n_demand);
        report_push(d, entries, kMisses, &count[kMisses], k | IGNIS_RESIDENCY_STAGING_BIT);
      }
      atomicAdd(&d.counters->misses[mc][phase], 1ull);
      moved += bytes;
    }
    __syncthreads();
  }

  // 7. Tallies; the prefetch half, if one follows, adds its own.
  if (t < kClasses && s_hits[t] != 0) atomicAdd(&d.counters->hits[t][phase], s_hits[t]);
  if (t == 0) {
    d.counters->prefetch_used += s_prefetch_hits;
    d.counters->bytes_moved[phase] += moved;
    st->n_demand = n_demand;
    count[kHits] = 0;
    count[kPrefetchHits] = s_prefetch_hits;
    for (uint32_t k = 0; k < kClasses; ++k) count[kHits] += s_hits[k];
    st->step_status = 0;
    for (uint32_t l = 0; l < kLists; ++l) st->step_count[l] = count[l];
    st->step_moved = moved;
    if (report != nullptr) {
      report->status = 0;
      for (uint32_t l = 0; l < kLists; ++l) report->count[l] = count[l];
      report->bytes_moved = moved;
    }
  }

  // 8. The host mirror, at the last layer of a step (it has no lookahead, so no prefetch half):
  //    the totals, each word stored whole.
  if (d.mirror != nullptr && layer + 1 == d.layers) {
    __syncthreads();
    const unsigned long long *from = reinterpret_cast<const unsigned long long *>(d.counters);
    unsigned long long *to = reinterpret_cast<unsigned long long *>(&d.mirror->counters);
    for (uint32_t i = t; i < sizeof(Counters) / 8; i += blockDim.x) to[i] = from[i];
    if (t < kClasses) d.mirror->in_use[t] = st->used[t];
  }
}

__global__ void __launch_bounds__(kThreads)
    resolve_demand(Dev d, uint32_t layer, uint32_t phase, const int32_t *ids, uint32_t tokens,
                   const int32_t *lookahead, uint32_t rows, uint32_t stride) {
  resolve_demand_step(d, layer, phase, ids, tokens, lookahead, rows, stride);
}

// GitHub #306, step 5: the router's selection and the demand half in one launch. Each warp
// selects tokens from the router's logits as the router's own select launch does
// (moe_router_select.cuh: the same ids and weights, bit for bit), the CTA meets, and the demand
// half resolves the selection it just wrote. A programmatic dependent of the logits launch: it
// waits for the logits here, before reading anything.
template <int kExperts, int kTopK>
__global__ void __launch_bounds__(kThreads)
    resolve_demand_routed(Dev d, uint32_t layer, uint32_t phase, const float *logits, int32_t *ids, float *weights,
                          uint32_t tokens) {
  ignis::pdl::wait();
  const uint32_t warps = blockDim.x >> 5;
  for (uint32_t row = threadIdx.x >> 5; row < tokens; row += warps) {
    ignis_moe_select::select_token<kExperts, kTopK>(logits, static_cast<int>(row), static_cast<int>(threadIdx.x & 31),
                                                    ids, weights);
  }
  __syncthreads();
  resolve_demand_step(d, layer, phase, ids, tokens, nullptr, 0, 0);
}

// The step's lookahead (`layer` + 1 < layers): candidates in rank order, both projections of
// each, prefetched within the decode budget. Nothing when the demand half refused the step. A
// lookahead the demand half did not validate (the split step) with an id outside [0, experts)
// prefetches nothing and reports IGNIS_RESIDENCY_STATUS_INVALID; the demand half stands.
__global__ void __launch_bounds__(kThreads)
    resolve_prefetch(Dev d, uint32_t layer, uint32_t phase, const int32_t *lookahead,
                     uint32_t rows, uint32_t stride) {
  __shared__ uint32_t s_pos[IGNIS_MOE_MAX_EXPERTS];
  __shared__ uint32_t s_order[IGNIS_MOE_MAX_EXPERTS];  // a candidate expert's place in s_list / 2
  __shared__ uint32_t s_list[kMaxKeysPerLayer];
  __shared__ uint8_t s_skip[kMaxKeysPerLayer];     // s_list[i] is resident or staged now
  __shared__ uint8_t s_cls[kMaxKeysPerLayer];      // s_list[i]'s class
  __shared__ unsigned long long s_scratch[32];
  __shared__ uint32_t s_status, s_n_cand;

  const uint32_t t = threadIdx.x;
  const uint32_t E = d.experts, nk = 2 * E;
  const bool decode = phase == IGNIS_RESIDENCY_DECODE;
  State *st = d.st;
  // GitHub #860: the prefetch copy after this kernel copies what it queues, nothing when it returns
  // before queueing. The demand half no longer clears the count: the next step's resolve may run
  // before the last prefetch copy has read it.
  if (t == 0) st->n_prefetch = 0;
  if (st->step_status != 0) return;
  Report *report = d.report != nullptr ? d.report + layer : nullptr;
  uint32_t *entries =
      d.report_entries != nullptr ? d.report_entries + layer * kLists * 4 * d.experts : nullptr;

  if (t < IGNIS_MOE_MAX_EXPERTS) s_pos[t] = s_order[t] = kNone;
  if (t == 0) s_status = s_n_cand = 0;
  __syncthreads();

  // The candidates' first-occurrence rank positions. GitHub #860: a row's ids are read eight at a
  // time, all eight loads in flight together, and taken in order as before.
  const uint32_t width = width_of(d, phase);
  constexpr uint32_t kRowLoads = 8;
  for (uint32_t row = t; row < rows; row += blockDim.x) {
    const int32_t *in = lookahead + static_cast<unsigned long long>(row) * stride;
    uint32_t rank = 0;
    bool invalid = false;
    for (uint32_t j0 = 0; j0 < stride && rank < width && !invalid; j0 += kRowLoads) {
      int32_t ids[kRowLoads];
#pragma unroll
      for (uint32_t u = 0; u < kRowLoads; ++u) ids[u] = j0 + u < stride ? in[j0 + u] : -1;
#pragma unroll
      for (uint32_t u = 0; u < kRowLoads; ++u) {
        const int32_t e = ids[u];
        if (invalid || j0 + u >= stride || rank >= width || e < 0) continue;
        if (static_cast<uint32_t>(e) >= E) {
          s_status = IGNIS_RESIDENCY_STATUS_INVALID;
          invalid = true;
          continue;
        }
        atomicMin(&s_pos[e], rank * rows + row);
        ++rank;
      }
    }
  }
  __syncthreads();
  if (s_status != 0) {
    if (t == 0 && report != nullptr) report->status = s_status;
    return;
  }
  // A device-only residency holds every projection: nothing to prefetch, nowhere to fetch from.
  if (d.host == nullptr) return;

  const unsigned long long now = st->clock;  // the demand half's commit
  uint32_t count[kLists];
  for (uint32_t l = 0; l < kLists; ++l) count[l] = st->step_count[l];
  unsigned long long moved = 0;
  uint32_t n_prefetch = 0;

  // Each candidate's place in rank order and, read all at once, whether its projections are
  // resident or staged; the walk below keeps that exact, clearing a later candidate's flag when
  // an earlier one evicts it.
  // GitHub #860: with its class, so the walk reads no key's tables but the ones it places.
  if (t < E && s_pos[t] != kNone) {
    const uint32_t k0 = (layer + 1) * nk + 2 * t;
    int32_t slot[2];
    uint8_t flags[2], cls[2];
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j) {
      slot[j] = d.slot_of[k0 + j];
      flags[j] = d.flags[k0 + j];
      cls[j] = d.cls[k0 + j];
    }
    uint32_t order = 0;
    for (uint32_t e = 0; e < E; ++e) order += s_pos[e] < s_pos[t];
    s_order[t] = order;
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j) {
      s_list[2 * order + j] = k0 + j;
      s_skip[2 * order + j] = slot[j] >= 0 || (flags[j] & kStaged);
      s_cls[2 * order + j] = cls[j];
    }
    atomicAdd(&s_n_cand, 1u);
  }
  __syncthreads();
  const uint32_t n_cand = 2 * s_n_cand;
  const unsigned long long budget = budget_of(d, rows);
  unsigned long long spent = 0;
  for (uint32_t i = 0; i < n_cand; ++i) {
    if (s_skip[i]) continue;  // block-uniform: last written before a barrier
    const uint32_t k = s_list[i];
    const uint32_t kc = s_cls[i];
    const unsigned long long bytes = d.record_bytes[kc];
    if (decode && budget != IGNIS_RESIDENCY_NO_BUDGET && spent + bytes > budget) {
      // A drop changes nothing the block reads: no barrier.
      if (t == 0) report_push(d, entries, kDropped, &count[kDropped], k);
      continue;
    }
    // A decode step places whether or not its class has a free slot (it evicts): only a prefill
    // step reads the room.
    const bool may_place = decode || st->used[kc] < st->cap[kc];
    int32_t slot = -1;
    if (may_place) slot = find_slot(d, kc, now, decode, s_scratch);
    if (t == 0) {
      if (slot >= 0) {
        const uint32_t old = d.owner[kc][slot];
        place(d, k, kc, slot, now, true, d.prefetch, &n_prefetch, entries, count);
        report_push(d, entries, kPrefetches, &count[kPrefetches], k);
        // A later candidate it evicted is no longer resident at its turn.
        if (old != kNone && old / nk == layer + 1 && s_order[(old % nk) >> 1] != kNone) {
          s_skip[2 * s_order[(old % nk) >> 1] + (old & 1)] = 0;
        }
      } else if (!decode) {
        stage(d, k, (layer + 1) & 1, layer + 1, d.prefetch, &n_prefetch);
        report_push(d, entries, kPrefetches, &count[kPrefetches], k | IGNIS_RESIDENCY_STAGING_BIT);
      } else {
        report_push(d, entries, kDropped, &count[kDropped], k);
      }
      if (slot >= 0 || !decode) {
        ++d.counters->prefetch_issued;
        moved += bytes;
      }
    }
    if (slot >= 0 || !decode) spent += bytes;
    __syncthreads();
  }

  if (t == 0) {
    d.counters->bytes_moved[phase] += moved;
    st->n_prefetch = n_prefetch;
    if (report != nullptr) {
      for (uint32_t l = 0; l < kLists; ++l) report->count[l] = count[l];
      report->bytes_moved = st->step_moved + moved;
    }
  }
}

__device__ __forceinline__ unsigned long long globaltimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// All blocks walk the `n` jobs in order and share each one.
__device__ void copy_all(const Job *jobs, uint32_t n) {
  const unsigned long long tid = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const unsigned long long threads = static_cast<unsigned long long>(gridDim.x) * blockDim.x;
  for (uint32_t j = 0; j < n; ++j) {
    const Job job = jobs[j];
    for (unsigned long long v = tid; v < job.vectors; v += threads) job.dst[v] = job.src[v];
  }
}

// Copies every queued job (the prefetch copy).
__global__ void copy_jobs(const Job *jobs, const uint32_t *n_jobs) { copy_all(jobs, *n_jobs); }

// The demand copy, what the expert op waits for: copies every queued job, then adds its device
// time -- the earliest block's start to the last block's end -- to `*stall` and stores the new
// total in `*mirror` too, when there is one. A copy with no job takes no time.
__global__ void copy_jobs_timed(const Job *jobs, const uint32_t *n_jobs, State *st, unsigned long long *stall,
                                unsigned long long *mirror) {
  const uint32_t n = *n_jobs;
  if (n == 0) return;
  if (threadIdx.x == 0) atomicMin(&st->copy_start, globaltimer());
  copy_all(jobs, n);
  __syncthreads();
  if (threadIdx.x != 0) return;
  __threadfence();
  if (atomicAdd(&st->copy_done, 1u) != gridDim.x - 1) return;
  const unsigned long long start = atomicExch(&st->copy_start, kNoTime);
  const unsigned long long total = *stall + (globaltimer() - start);
  *stall = total;
  if (mirror != nullptr) *mirror = total;
  st->copy_done = 0;
}

// A BF16-rounded logit's place in the ranking's order, as an unsigned key: a larger number a
// larger key, -0 and +0 one key (they compare equal), a NaN -inf's, as the router's pick_key reads
// it (moe_router_select.cuh). Every key is above 0, the one a thread past the experts writes.
__device__ __forceinline__ uint32_t rank_key(float v) {
  if (v != v) v = -INFINITY;
  const uint32_t u = __float_as_uint(v == 0.0f ? 0.0f : v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Whether expert `j` of key `kj` ranks ahead of expert `e` of key `ke`.
__device__ __forceinline__ uint32_t ranks_ahead(uint32_t kj, uint32_t j, uint32_t ke, uint32_t e) {
  return kj > ke || (kj == ke && j < e);
}

// Each row's top `width` experts by BF16-rounded logit, ties to the lower id, best first: the
// router's own ranking (ignis_moe.h), a NaN read as -inf as it reads one; places from `experts` up
// are holes (-1). GitHub #860: one block a row (launched with `rank_threads`), one thread an expert,
// which counts the experts ahead of it and writes itself at that place when it is below `width` --
// in place of a warp a row selecting the best `width` times over.
__global__ void __launch_bounds__(IGNIS_MOE_MAX_EXPERTS)
    rank_lookahead(const float *logits, uint32_t rows, uint32_t experts, uint32_t width, int32_t *out) {
  __shared__ __align__(16) uint32_t s_key[IGNIS_MOE_MAX_EXPERTS];
  const uint32_t row = blockIdx.x, e = threadIdx.x;
  if (row >= rows) return;  // block-uniform
  int32_t *dst = out + static_cast<unsigned long long>(row) * width;
  uint32_t key = 0;
  if (e < experts) {
    key = rank_key(__bfloat162float(__float2bfloat16_rn(logits[static_cast<unsigned long long>(row) * experts + e])));
  }
  // Every thread writes its key: past the experts 0, which no expert counts as ahead of it (its id
  // is past every expert's).
  s_key[e] = key;
  __syncthreads();
  if (e < experts) {
    uint32_t place = 0;
    const uint4 *keys = reinterpret_cast<const uint4 *>(s_key);
    for (uint32_t q = 0; q < (experts + 3) / 4; ++q) {
      const uint4 k = keys[q];
      place += ranks_ahead(k.x, 4 * q, key, e) + ranks_ahead(k.y, 4 * q + 1, key, e) +
               ranks_ahead(k.z, 4 * q + 2, key, e) + ranks_ahead(k.w, 4 * q + 3, key, e);
    }
    if (place < width) dst[place] = static_cast<int32_t>(e);
  }
  for (uint32_t w = experts + e; w < width; w += blockDim.x) dst[w] = -1;
}

// ---- host side ----------------------------------------------------------------------------------

constexpr uint64_t kAlign = 256;

uint64_t round_up(uint64_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

// A step's lookahead width: a prefill step's own, else the decode width (the kernels' width_of).
uint32_t width_of(const ignis_residency_desc &d, uint32_t phase) {
  return phase == IGNIS_RESIDENCY_PREFILL ? d.prefill_lookahead_width : d.lookahead_width;
}

bool rebalancing(const ignis_residency_desc &d) { return d.rebalance.period_rounds != 0; }

bool lending(const ignis_residency_desc &d) {
  for (uint32_t c = 0; c < kClasses; ++c) {
    if (d.lend.slots[c] != 0) return true;
  }
  return false;
}

// Whether the pools' slots are extents: rebalancing moves them, lending adds the ring's.
bool extents(const ignis_residency_desc &d) { return rebalancing(d) || lending(d); }

// GitHub #934: whether the desc names the solo read's block before its ring.
bool solo_block(const ignis_residency_desc &d) { return d.solo_narrow_bytes != 0 || d.solo_lent_bytes != 0; }

// What a class's own slots are cut by: the rebalance's extent bytes, else the lend's.
uint64_t own_extent_bytes(const ignis_residency_desc &d) {
  return rebalancing(d) ? d.rebalance.extent_bytes : d.lend.extent_bytes;
}

// A class's slots per extent (policy.rs's initial_extents): as many whole slots of
// `record_bytes` as fit in the desc's extent bytes, at least one, at most its `capacity`.
uint32_t per_extent(const ignis_residency_desc &d, uint32_t c) {
  const uint64_t fit = own_extent_bytes(d) / d.record_bytes[c];
  return static_cast<uint32_t>(std::min<uint64_t>(std::max<uint64_t>(fit, 1), d.capacity[c]));
}

// The same for a class's `slots` lent slots (the ring's or the solo read's loan's), at most them.
uint32_t per_lent_extent(const ignis_residency_desc &d, uint32_t c, uint32_t slots) {
  const uint64_t fit = d.lend.extent_bytes / d.record_bytes[c];
  return static_cast<uint32_t>(std::min<uint64_t>(std::max<uint64_t>(fit, 1), slots));
}

// The lent extents `slots` per class are cut into, class after class.
uint64_t lent_extents_of(const ignis_residency_desc &d, const uint32_t (&slots)[kClasses]) {
  uint64_t n = 0;
  for (uint32_t c = 0; c < kClasses; ++c) {
    if (slots[c] != 0) n += (slots[c] + per_lent_extent(d, c, slots[c]) - 1) / per_lent_extent(d, c, slots[c]);
  }
  return n;
}

// The bytes `slots` per class take.
uint64_t slot_bytes_of(const ignis_residency_desc &d, const uint32_t (&slots)[kClasses]) {
  uint64_t bytes = 0;
  for (uint32_t c = 0; c < kClasses; ++c) bytes += static_cast<uint64_t>(slots[c]) * d.record_bytes[c];
  return bytes;
}

// The extents a desc cuts its classes' own LRU slots into, in class order.
uint64_t own_extent_count(const ignis_residency_desc &d) {
  if (!extents(d)) return 0;
  uint64_t n = 0;
  for (uint32_t c = 0; c < kClasses; ++c) {
    if (d.capacity[c] != 0) n += (d.capacity[c] + per_extent(d, c) - 1) / per_extent(d, c);
  }
  return n;
}

// The lent extents after the own ones: the solo read's loan's, then the ring's (GitHub #934).
uint64_t lent_extent_count(const ignis_residency_desc &d) {
  return lent_extents_of(d, d.solo_lent_slots) + lent_extents_of(d, d.lend.slots);
}

uint64_t extent_count(const ignis_residency_desc &d) { return own_extent_count(d) + lent_extent_count(d); }

// The most slots of any class one extent can be cut into: the relocation lists' length.
uint64_t max_extent_slots(const ignis_residency_desc &d) {
  if (!rebalancing(d)) return 0;
  uint64_t largest = 0, smallest = ~0ull;
  for (uint32_t c = 0; c < kClasses; ++c) {
    if (d.capacity[c] != 0) largest = std::max<uint64_t>(largest, static_cast<uint64_t>(per_extent(d, c)) * d.record_bytes[c]);
    smallest = std::min<uint64_t>(smallest, d.record_bytes[c]);
  }
  return std::max<uint64_t>(largest / smallest, 1);
}

// The relocation lists' length: an extent a rebalance moves, or a lent one a hand-back empties.
uint64_t reloc_slots(const ignis_residency_desc &d) {
  uint64_t n = max_extent_slots(d);
  for (uint32_t c = 0; c < kClasses; ++c) {
    if (d.lend.slots[c] != 0) n = std::max<uint64_t>(n, per_lent_extent(d, c, d.lend.slots[c]));
    if (d.solo_lent_slots[c] != 0) n = std::max<uint64_t>(n, per_lent_extent(d, c, d.solo_lent_slots[c]));
  }
  return n;
}

// A class's LRU slot arrays: its capacity on the fixed split; rebalancing, the most it can hold:
// max_slots, or its capacity when it starts above that with spare slots it never fills (policy.rs
// accepts such a class: it gives extents and receives none while it holds that many); lending
// alone, its capacity and its lent slots, the ring's and the solo read's loan's.
uint64_t lru_slots(const ignis_residency_desc &d, uint32_t c) {
  if (rebalancing(d)) return std::max(d.rebalance.max_slots[c], d.capacity[c]);
  return static_cast<uint64_t>(d.capacity[c]) + d.lend.slots[c] + d.solo_lent_slots[c];
}

// The device buffers besides pools and ring, in carve order: (bytes, element alignment).
struct Carve {
  uint64_t cls, k2, host_off, slot_of, flags, table, owner[kClasses], stamp[kClasses],
      half_keys, state, demand, prefetch, counters, report, report_entries, ranked;
  // Rebalancing or lending only (0 bytes on the fixed split); the ghosts rebalancing's alone, the
  // lent extents' classes and cuts lending's.
  uint64_t slot_ext[kClasses], ghost_at, ext_base, ext_bytes, ext_owner, ext_first, ext_slots, reloc, reloc_src,
      reloc_dst, lent_home, lent_cut;
  uint64_t total;
};

Carve carve(const ignis_residency_desc &d) {
  const uint64_t keys = static_cast<uint64_t>(d.layers) * d.experts * 2;
  Carve c{};
  uint64_t at = 0;
  auto take = [&](uint64_t bytes) {
    const uint64_t here = at;
    at += round_up(bytes);
    return here;
  };
  c.cls = take(keys);
  c.k2 = take(keys);
  c.host_off = take(keys * 8);
  c.slot_of = take(keys * 4);
  c.flags = take(keys);
  c.table = take(keys * sizeof(ignis_moe_slot));
  for (uint32_t k = 0; k < kClasses; ++k) c.owner[k] = take(lru_slots(d, k) * 4);
  for (uint32_t k = 0; k < kClasses; ++k) c.stamp[k] = take(lru_slots(d, k) * 8);
  c.half_keys = take(2ull * 2 * d.experts * 4);
  c.state = take(sizeof(State));
  c.demand = take(2ull * d.experts * sizeof(Job));
  c.prefetch = take(2ull * d.experts * sizeof(Job));
  c.counters = take(sizeof(Counters));
  c.report = take(d.report ? sizeof(Report) * d.layers : 0);
  c.report_entries = take(d.report ? static_cast<uint64_t>(d.layers) * kLists * 4 * d.experts * 4 : 0);
  c.ranked = take(static_cast<uint64_t>(d.max_tokens) * d.lookahead_width * 4);
  if (extents(d)) {
    const uint64_t extents = extent_count(d), moved = reloc_slots(d), lent = lent_extent_count(d);
    for (uint32_t k = 0; k < kClasses; ++k) c.slot_ext[k] = take(lru_slots(d, k) * 2);
    c.ghost_at = take(rebalancing(d) ? keys * 2 : 0);
    c.ext_base = take(extents * 8);
    c.ext_bytes = take(extents * 8);
    c.ext_owner = take(extents * 4);
    c.ext_first = take(extents * 4);
    c.ext_slots = take(extents * 4);
    c.reloc = take(moved * sizeof(Job));
    c.reloc_src = take(moved * 4);
    c.reloc_dst = take(moved * 4);
    c.lent_home = take(lent * 4);
    c.lent_cut = take(lent * 4);
  }
  c.total = at;
  return c;
}

int32_t check_desc(const ignis_residency_desc *d) {
  if (d == nullptr) return fail("residency: no descriptor");
  if (d->layers == 0) return fail("residency: layers must be at least 1");
  if (d->experts == 0 || d->experts > IGNIS_MOE_MAX_EXPERTS) {
    return fail("residency: experts must be in 1.." + std::to_string(IGNIS_MOE_MAX_EXPERTS));
  }
  if (d->top_k == 0 || d->top_k > IGNIS_MOE_MAX_TOP_K) {
    return fail("residency: top_k must be in 1.." + std::to_string(IGNIS_MOE_MAX_TOP_K) + " (got " +
                std::to_string(d->top_k) + ")");
  }
  if (static_cast<uint64_t>(d->layers) * d->experts * 2 >= (1ull << kKeyBits)) {
    return fail("residency: layers * experts * 2 must stay below 2^20");
  }
  for (uint32_t k = 0; k < kClasses; ++k) {
    if (d->capacity[k] >= (1u << kKeyBits)) return fail("residency: a class capacity must stay below 2^20");
    if (d->pinned[k] >= (1u << kKeyBits) - d->capacity[k]) {
      return fail("residency: a class's capacity and pinned slots must stay below 2^20");
    }
    if (d->record_bytes[k] == 0 || d->record_bytes[k] % 16 != 0) {
      return fail("residency: record bytes must be a non-zero multiple of 16");
    }
  }
  if (d->max_tokens == 0) return fail("residency: max_tokens must be at least 1");
  if (d->staging_half_bytes % 16 != 0) {
    return fail("residency: staging_half_bytes must be a multiple of 16 (the copies store 16-byte units)");
  }
  if (d->lookahead_width > IGNIS_MOE_MAX_EXPERTS) return fail("residency: lookahead_width exceeds the experts");
  if (d->prefill_lookahead_width > d->lookahead_width) {
    // The ranked lookahead's scratch is sized for lookahead_width rows' worth.
    return fail("residency: prefill_lookahead_width exceeds lookahead_width");
  }
  if (d->copy_blocks > 1024) return fail("residency: copy_blocks must be at most 1024");
  if (rebalancing(*d)) {
    const ignis_residency_rebalance &b = d->rebalance;
    if (d->host_pool_bytes == 0) return fail("residency: a device-only residency holds every projection and does not rebalance");
    if (b.extent_bytes == 0) return fail("residency: a rebalance's extent_bytes must be at least 1");
    if (b.ratio_permille < 1000) return fail("residency: a rebalance's ratio_permille must be at least 1000");
    for (uint32_t k = 0; k < kClasses; ++k) {
      // Below the class's capacity is no refusal: its slot arrays hold the capacity (lru_slots).
      if (b.max_slots[k] >= (1u << kKeyBits)) return fail("residency: a rebalance's max_slots must stay below 2^20");
    }
    if (own_extent_count(*d) > IGNIS_RESIDENCY_MAX_EXTENTS) {
      return fail("residency: a rebalance's extent_bytes cuts the pools into " + std::to_string(own_extent_count(*d)) +
                  " extents, more than " + std::to_string(IGNIS_RESIDENCY_MAX_EXTENTS));
    }
  }
  if (lending(*d)) {
    const ignis_residency_lend_desc &l = d->lend;
    if (d->host_pool_bytes == 0) return fail("residency: a device-only residency holds every projection and lends nothing");
    if (l.extent_bytes == 0) return fail("residency: a lend's extent_bytes must be at least 1");
    for (uint32_t k = 0; k < kClasses; ++k) {
      if (static_cast<uint64_t>(l.slots[k]) + d->solo_lent_slots[k] >= (1u << kKeyBits) - d->capacity[k]) {
        return fail("residency: a class's capacity and lent slots must stay below 2^20");
      }
    }
    if (slot_bytes_of(*d, l.slots) > 2 * d->staging_half_bytes) {
      return fail("residency: the lent slots take " + std::to_string(slot_bytes_of(*d, l.slots)) +
                  " bytes, more than the " + std::to_string(2 * d->staging_half_bytes) +
                  "-byte staging ring they are cut from");
    }
    if (slot_bytes_of(*d, d->solo_lent_slots) > d->solo_lent_bytes) {
      return fail("residency: the solo read's loan's lent slots take " +
                  std::to_string(slot_bytes_of(*d, d->solo_lent_slots)) + " bytes, more than its " +
                  std::to_string(d->solo_lent_bytes) + "-byte loan they are cut from");
    }
    if (extent_count(*d) > IGNIS_RESIDENCY_MAX_EXTENTS) {
      return fail("residency: the pools and the lent slots cut into " + std::to_string(extent_count(*d)) +
                  " extents, more than " + std::to_string(IGNIS_RESIDENCY_MAX_EXTENTS));
    }
  }
  // GitHub #934: the solo read's block rides lending, before a ring; its lent slots need it.
  if (!solo_block(*d)) {
    for (uint32_t k = 0; k < kClasses; ++k) {
      if (d->solo_lent_slots[k] != 0) return fail("residency: the solo read's loan's lent slots with no block to cut them from");
    }
  }
  if (solo_block(*d)) {
    if (!lending(*d)) return fail("residency: the solo read's loan is lent with the ring: it needs lending");
    if (d->staging_half_bytes == 0) return fail("residency: the solo read's block sits before a staging ring");
    if (d->solo_narrow_bytes % 256 != 0 || d->solo_lent_bytes % 256 != 0) {
      return fail("residency: the solo read's narrow and lent bytes must be multiples of 256");
    }
  }
  return 0;
}

}  // namespace

struct ignis_residency {
  ignis_residency_desc desc{};
  std::vector<uint8_t> k2, cls;
  std::vector<uint64_t> host_off;
  uint8_t *host = nullptr;
  uint8_t *host_dev = nullptr;
  uint8_t *pool[kClasses] = {};
  uint8_t *ring = nullptr;
  // GitHub #934: the solo read's block, the ring at its end (`ring` points into it); null without one.
  uint8_t *block = nullptr;
  uint8_t *tables = nullptr;
  Carve layout{};
  Dev dev{};
  cudaStream_t prefetch_stream = nullptr;
  // fork: the demand resolve (split) or copy (whole) is done; demanded: the demand copy is (a
  // split step's prefetch copy waits on it, so the two never share the link); join: the
  // prefetch branch is; placed (GitHub #860): a split step's prefetch placement is, which is all
  // the next step's resolve waits for (its demand copy and the expert op after it wait for join).
  cudaEvent_t fork = nullptr, demanded = nullptr, join = nullptr, placed = nullptr;
  bool forked = false;
  // A split step's open branch: its layer and phase, and whether its join is recorded yet.
  bool branch_open = false;
  bool join_recorded = false;
  // Whether `placed` is recorded for the open fork, and whether the caller's stream waits on it
  // already (a whole step places on the caller's stream: nothing to wait for).
  bool placed_recorded = false;
  bool placed_joined = false;
  uint32_t branch_layer = 0, branch_phase = 0;
  bool stepped = false;
  bool lent = false;  // the ring: from a lend's launch until a hand-back (ignis_residency_hand_back) has run
  bool solo_lent = false;  // GitHub #934: the solo read's loan, the same (ignis_residency_lend_solo, _take_solo)
  ignis_residency_mirror *mirror_host = nullptr;  // registered by ignis_residency_set_mirror
  // Device-only (host_pool_bytes 0), or with pinned keys beside a host pool (`pins` of them, their
  // host offsets IGNIS_RESIDENCY_NO_HOST_COPY): the admission's host copy of the tables, uploaded
  // by ignis_residency_admit_finish, which sets `admitted`; no step runs before it.
  bool device_only = false;
  uint32_t pins = 0;
  uint32_t adm_pinned[kClasses] = {};
  bool admitted = false;
  std::vector<int32_t> adm_slot_of;
  std::vector<ignis_moe_slot> adm_table;
  std::vector<uint32_t> adm_owner[kClasses];
  std::vector<unsigned long long> adm_stamp[kClasses];
  uint32_t adm_used[kClasses] = {};
  unsigned long long adm_clock = 0;
};

namespace {

// rank_lookahead's block: a thread an expert, in whole warps.
uint32_t rank_threads(uint32_t experts) { return (experts + 31) / 32 * 32; }

// The grid of a copy VRAM to VRAM (a rebalance's relocation, a hand-back's): wider than the demand
// copy's, whose copies cross the link.
uint32_t vram_copy_blocks(const ignis_residency_desc &d) { return std::min(4 * d.copy_blocks, 1024u); }

// A prefill step stages its misses into the ring: refused while the ring is lent, before anything
// changes, as the policy model refuses it (StepError::PrefillWhileLent).
int32_t refuse_prefill_while_lent(const ignis_residency *r, uint32_t layer, uint32_t phase) {
  if (phase != IGNIS_RESIDENCY_PREFILL || !r->lent) return 0;
  return fail("residency: a prefill step of layer " + std::to_string(layer) +
              " while the staging ring is lent would stage over lent slots: hand it back first (ignis_residency_hand_back)");
}

// A decode round's relocation copy (a step of layer 0 with rebalancing on), after its resolve and
// before its demand copy, on `s`: the projections the round's rebalance moved out of the extent it
// gave away, device to device. No job but at a check that moved an extent. A wider grid than the
// demand copy's: these copies are VRAM to VRAM, not over the link. The expert op waits for it as
// for the demand copy, so it is timed into the decode stall the same way (and the mirror's).
int32_t relocation_copy(ignis_residency *r, uint32_t layer, uint32_t phase, cudaStream_t s) {
  if (!rebalancing(r->desc) || layer != 0 || phase != IGNIS_RESIDENCY_DECODE) return 0;
  const uint32_t blocks = vram_copy_blocks(r->desc);
  auto *mirror = r->dev.mirror != nullptr
                     ? reinterpret_cast<unsigned long long *>(&r->dev.mirror->counters.stall_nanos[phase])
                     : nullptr;
  copy_jobs_timed<<<blocks, 256, 0, s>>>(r->dev.reloc, &r->dev.st->n_reloc, r->dev.st,
                                         &r->dev.counters->stall_nanos[phase], mirror);
  RESIDENCY_CUDA(cudaGetLastError());
  return 0;
}

// GitHub #860: a step's resolve waits for the open fork's placement only -- the tables it reads
// and writes are the placement's to finish -- and leaves the prefetch copy running beside it. The
// step joins the copy (ignis_residency_join) after its resolve, before its relocation and demand
// copies, so neither they nor the expert op after them meet a slot the copy still writes; the copy
// reads only its jobs and their count, which nothing but the next placement rewrites, on the same
// stream after it. A whole step placed on the caller's stream, and a split step whose caller never
// took its prefetch half placed nothing: neither leaves anything to wait for here.
int32_t join_placement(ignis_residency *r, cudaStream_t s) {
  if (!r->forked || r->placed_joined || !r->placed_recorded) return 0;
  r->placed_joined = true;
  const cudaError_t e = cudaStreamWaitEvent(s, r->placed, 0);
  if (e != cudaSuccess) {
    // As ignis_residency_join: the event of a capture that failed with the fork open. Its copies
    // never ran: the fork is forgotten, and the next step runs normally.
    (void)cudaGetLastError();
    r->forked = false;
    r->branch_open = false;
    return fail(std::string("cudaStreamWaitEvent(s, r->placed, 0): ") + cudaGetErrorString(e));
  }
  return 0;
}

// The step's demand copy on `s`, timed into its phase's stall (and the mirror's).
int32_t demand_copy(ignis_residency *r, uint32_t phase, cudaStream_t s) {
  auto *mirror = r->dev.mirror != nullptr
                     ? reinterpret_cast<unsigned long long *>(&r->dev.mirror->counters.stall_nanos[phase])
                     : nullptr;
  copy_jobs_timed<<<r->desc.copy_blocks, 256, 0, s>>>(r->dev.demand, &r->dev.st->n_demand, r->dev.st,
                                                &r->dev.counters->stall_nanos[phase], mirror);
  RESIDENCY_CUDA(cudaGetLastError());
  return 0;
}

}  // namespace

extern "C" {

int32_t ignis_residency_plan_bytes(const ignis_residency_desc *desc, ignis_residency_plan *plan) {
  if (check_desc(desc) != 0) return -1;
  if (plan == nullptr) return fail("residency: no plan to write");
  plan->pools = 0;
  for (uint32_t k = 0; k < kClasses; ++k) {
    plan->pools += round_up((static_cast<uint64_t>(desc->capacity[k]) + desc->pinned[k]) * desc->record_bytes[k]);
  }
  // GitHub #934: the ring, after the solo read's block where the desc names one.
  plan->staging = round_up(desc->solo_narrow_bytes + desc->solo_lent_bytes + 2 * desc->staging_half_bytes);
  plan->tables = carve(*desc).total;
  plan->total = plan->pools + plan->staging + plan->tables;
  return 0;
}

int32_t ignis_residency_create(const ignis_residency_desc *desc, const uint8_t *k2,
                               const uint64_t *pool_offsets, ignis_residency **out) {
  if (check_desc(desc) != 0) return -1;
  // A device-only residency (no host pool) has no pool offsets to take.
  if (k2 == nullptr || (pool_offsets == nullptr && desc->host_pool_bytes != 0) || out == nullptr) {
    return fail("residency: the K map, the pool offsets and the out pointer are required");
  }
  *out = nullptr;
  const ignis_residency_desc &d = *desc;
  const uint64_t keys = static_cast<uint64_t>(d.layers) * d.experts * 2;
  auto r = new ignis_residency();
  r->desc = d;
  if (r->desc.copy_blocks == 0) r->desc.copy_blocks = 16;
  r->k2.assign(k2, k2 + keys);
  r->device_only = d.host_pool_bytes == 0;
  if (!r->device_only) r->host_off.assign(pool_offsets, pool_offsets + keys);
  r->cls.resize(keys);
  uint64_t per_class[kClasses] = {};
  uint64_t marked[kClasses] = {};  // keys with no host copy: the pinned ones
  uint64_t heaviest = 0;
  // GitHub #846: a key's tag is its record's expert format's (ignis_moe.h): a trellis record's
  // 2 K, an NVFP4 record's IGNIS_MOE_SLOT_NVFP4. A format's classes sit at its projection's
  // class slots, NVFP4's at the first, so a residency holds the records of one format.
  const bool nvfp4 = keys != 0 && r->k2[0] == IGNIS_MOE_SLOT_NVFP4;
  for (uint32_t l = 0; l < d.layers; ++l) {
    uint64_t layer_bytes = 0;
    for (uint64_t i = 0; i < 2ull * d.experts; ++i) {
      const uint64_t key = static_cast<uint64_t>(l) * d.experts * 2 + i;
      const uint8_t v = r->k2[key];
      if (v != 4 && v != 5 && v != 6 && v != 8 && v != IGNIS_MOE_SLOT_NVFP4) {
        delete r;
        return fail("residency: k2 of key " + std::to_string(key) + " is " + std::to_string(v) +
                    ", not 4, 5, 6, 8 or the NVFP4 tag " + std::to_string(IGNIS_MOE_SLOT_NVFP4));
      }
      if ((v == IGNIS_MOE_SLOT_NVFP4) != nvfp4) {
        delete r;
        return fail("residency: the records are in two expert formats, trellis and nvfp4 (key " + std::to_string(key) +
                    "): a residency holds one format's");
      }
      const uint32_t projection = static_cast<uint32_t>(i & 1);
      const uint32_t c = projection * 4 + (nvfp4 || v == 4 ? 0 : v == 5 ? 1 : v == 6 ? 2 : 3);
      r->cls[key] = static_cast<uint8_t>(c);
      const uint64_t bytes = d.record_bytes[c];
      if (!r->device_only && r->host_off[key] == IGNIS_RESIDENCY_NO_HOST_COPY) {
        ++marked[c];
      } else if (!r->device_only && (r->host_off[key] % 16 != 0 || r->host_off[key] + bytes > d.host_pool_bytes)) {
        delete r;
        return fail("residency: record of key " + std::to_string(key) +
                    " is unaligned or outside the host pool");
      }
      ++per_class[c];
      // GitHub #858: a pinned key is always a hit and never stages, so the ring holds the rest.
      if (r->device_only || r->host_off[key] != IGNIS_RESIDENCY_NO_HOST_COPY) layer_bytes += bytes;
    }
    heaviest = std::max(heaviest, layer_bytes);
  }
  for (uint32_t k = 0; k < kClasses; ++k) {
    if (r->device_only && d.pinned[k] != 0) {
      // Every projection already has its slot: there is no host pool to keep pinned keys out of.
      delete r;
      return fail("residency: a device-only residency has no pinned slots (class " + std::to_string(k) + " names " +
                  std::to_string(d.pinned[k]) + ")");
    }
    if (marked[k] != d.pinned[k]) {
      delete r;
      return fail("residency: class " + std::to_string(k) + " has " + std::to_string(d.pinned[k]) +
                  " pinned slots and " + std::to_string(marked[k]) + " keys with no host copy");
    }
    if (rebalancing(d) && d.rebalance.max_slots[k] > per_class[k] - marked[k]) {
      // A class never holds more LRU slots than projections outside the pinned hot set.
      delete r;
      return fail("residency: class " + std::to_string(k) + "'s rebalance max_slots " +
                  std::to_string(d.rebalance.max_slots[k]) + " exceeds its " + std::to_string(per_class[k] - marked[k]) +
                  " projections outside the pinned hot set");
    }
    r->pins += d.pinned[k];
  }
  if (!r->device_only && d.staging_half_bytes < heaviest) {
    // A prefill can stage every projection of a layer outside the pinned hot set; a smaller half
    // could overflow mid-chunk. A device-only step never misses, so it never stages: there the
    // ring may be 0, and none is allocated.
    delete r;
    return fail("residency: staging_half_bytes " + std::to_string(d.staging_half_bytes) +
                " is below the heaviest layer's " + std::to_string(heaviest) +
                " bytes outside the pinned hot set");
  }
  if (r->device_only) {
    // No host pool to miss from: every projection needs its slot.
    for (uint32_t k = 0; k < kClasses; ++k) {
      if (d.capacity[k] < per_class[k]) {
        delete r;
        return fail("residency: a device-only residency needs a slot for every projection, and class " +
                    std::to_string(k) + " has " + std::to_string(d.capacity[k]) + " slots for " +
                    std::to_string(per_class[k]) + " projections");
      }
    }
  }
  auto cleanup = [&](int32_t rc) {
    ignis_residency_free(r);
    return rc;
  };

  cudaError_t e = cudaSuccess;
  if (!r->device_only) {
    e = cudaHostAlloc(reinterpret_cast<void **>(&r->host), d.host_pool_bytes,
                      cudaHostAllocMapped | cudaHostAllocPortable);
    if (e != cudaSuccess) {
      r->host = nullptr;
      return cleanup(fail(std::string("residency: cudaHostAlloc of the expert pool: ") + cudaGetErrorString(e)));
    }
    e = cudaHostGetDevicePointer(reinterpret_cast<void **>(&r->host_dev), r->host, 0);
    if (e != cudaSuccess) return cleanup(fail(std::string("residency: cudaHostGetDevicePointer: ") + cudaGetErrorString(e)));
  }
  for (uint32_t k = 0; k < kClasses; ++k) {
    const uint64_t bytes = (static_cast<uint64_t>(d.capacity[k]) + d.pinned[k]) * d.record_bytes[k];
    if (bytes == 0) continue;
    e = cudaMalloc(reinterpret_cast<void **>(&r->pool[k]), bytes);
    if (e != cudaSuccess) return cleanup(fail(std::string("residency: cudaMalloc of a class pool: ") + cudaGetErrorString(e)));
  }
  if (solo_block(d)) {
    // GitHub #934: [the program's narrow buffers | the loan | the ring], one allocation, so the
    // solo width's buffers span the first two and the lent slots the last two.
    e = cudaMalloc(reinterpret_cast<void **>(&r->block), d.solo_narrow_bytes + d.solo_lent_bytes + 2 * d.staging_half_bytes);
    if (e != cudaSuccess) {
      r->block = nullptr;
      return cleanup(fail(std::string("residency: cudaMalloc of the solo read's block and the staging ring: ") +
                          cudaGetErrorString(e)));
    }
    r->ring = r->block + d.solo_narrow_bytes + d.solo_lent_bytes;
  } else if (d.staging_half_bytes > 0) {
    e = cudaMalloc(reinterpret_cast<void **>(&r->ring), 2 * d.staging_half_bytes);
    if (e != cudaSuccess) return cleanup(fail(std::string("residency: cudaMalloc of the staging ring: ") + cudaGetErrorString(e)));
  }
  r->layout = carve(r->desc);
  e = cudaMalloc(reinterpret_cast<void **>(&r->tables), r->layout.total);
  if (e != cudaSuccess) return cleanup(fail(std::string("residency: cudaMalloc of the tables: ") + cudaGetErrorString(e)));

  // Initial contents, staged on the host and copied once.
  std::vector<uint8_t> image(r->layout.total, 0);
  std::memcpy(image.data() + r->layout.cls, r->cls.data(), keys);
  std::memcpy(image.data() + r->layout.k2, r->k2.data(), keys);
  if (!r->device_only) std::memcpy(image.data() + r->layout.host_off, r->host_off.data(), keys * 8);
  std::memset(image.data() + r->layout.slot_of, 0xFF, keys * 4);  // -1: nowhere
  for (uint32_t k = 0; k < kClasses; ++k) {
    std::memset(image.data() + r->layout.owner[k], 0xFF, lru_slots(d, k) * 4);
  }
  State state{};
  state.half_layer[0] = state.half_layer[1] = kNone;
  state.last_layer = kNone;
  state.copy_start = kNoTime;
  for (uint32_t k = 0; k < kClasses; ++k) state.cap[k] = d.capacity[k];
  std::memcpy(image.data() + r->layout.state, &state, sizeof(State));
  if (extents(d)) {
    // Each class's LRU slots cut into extents in slot order, the last one shorter when they do
    // not divide: the same memory as the fixed split's pool, slot for slot.
    auto *base = reinterpret_cast<unsigned long long *>(image.data() + r->layout.ext_base);
    auto *bytes = reinterpret_cast<unsigned long long *>(image.data() + r->layout.ext_bytes);
    auto *owner = reinterpret_cast<uint32_t *>(image.data() + r->layout.ext_owner);
    auto *first = reinterpret_cast<uint32_t *>(image.data() + r->layout.ext_first);
    auto *slots = reinterpret_cast<uint32_t *>(image.data() + r->layout.ext_slots);
    uint32_t e = 0;
    for (uint32_t k = 0; k < kClasses; ++k) {
      auto *slot_ext = reinterpret_cast<uint16_t *>(image.data() + r->layout.slot_ext[k]);
      for (uint32_t at = 0; at < d.capacity[k]; at += per_extent(d, k), ++e) {
        const uint32_t n = std::min(per_extent(d, k), d.capacity[k] - at);
        base[e] = reinterpret_cast<unsigned long long>(r->pool[k] + static_cast<uint64_t>(at) * d.record_bytes[k]);
        bytes[e] = static_cast<uint64_t>(n) * d.record_bytes[k];
        owner[e] = k;
        first[e] = at;
        slots[e] = n;
        for (uint32_t i = at; i < at + n; ++i) slot_ext[i] = static_cast<uint16_t>(e);
      }
    }
    // Lending: each group cut from its memory's start, class after class, into each class's lent
    // slots; not lent (no owner, no slots) until its lend. GitHub #934: the solo read's loan's first,
    // from the loan's start (where the block names one), then the ring's from the ring's.
    auto *home = reinterpret_cast<uint32_t *>(image.data() + r->layout.lent_home);
    auto *cut = reinterpret_cast<uint32_t *>(image.data() + r->layout.lent_cut);
    const auto cut_group = [&](uint8_t *from, const uint32_t (&group)[kClasses]) {
      uint64_t offset = 0;
      for (uint32_t k = 0; k < kClasses; ++k) {
        for (uint32_t at = 0; at < group[k]; at += per_lent_extent(d, k, group[k]), ++e) {
          const uint32_t n = std::min(per_lent_extent(d, k, group[k]), group[k] - at);
          base[e] = reinterpret_cast<unsigned long long>(from + offset);
          bytes[e] = static_cast<uint64_t>(n) * d.record_bytes[k];
          owner[e] = kNone;
          first[e] = 0;
          slots[e] = 0;
          home[e - own_extent_count(d)] = k;
          cut[e - own_extent_count(d)] = n;
          offset += bytes[e];
        }
      }
    };
    cut_group(r->ring - d.solo_lent_bytes, d.solo_lent_slots);
    cut_group(r->ring, d.lend.slots);
  }
  e = cudaMemcpy(r->tables, image.data(), image.size(), cudaMemcpyHostToDevice);
  if (e != cudaSuccess) return cleanup(fail(std::string("residency: initializing the tables: ") + cudaGetErrorString(e)));

  Dev &v = r->dev;
  v.layers = d.layers;
  v.experts = d.experts;
  v.width = d.lookahead_width;
  v.prefill_width = d.prefill_lookahead_width;
  v.top_k = d.top_k;
  for (uint32_t k = 0; k < kClasses; ++k) {
    v.record_bytes[k] = d.record_bytes[k];
    v.pool[k] = r->pool[k];
    v.owner[k] = reinterpret_cast<uint32_t *>(r->tables + r->layout.owner[k]);
    v.stamp[k] = reinterpret_cast<unsigned long long *>(r->tables + r->layout.stamp[k]);
  }
  v.budget_one_row = d.prefetch_budget_one_row_bytes;
  v.budget_per_row = d.prefetch_budget_per_row_bytes;
  v.half_bytes = d.staging_half_bytes;
  v.cls = r->tables + r->layout.cls;
  v.k2 = r->tables + r->layout.k2;
  v.host_off = reinterpret_cast<const unsigned long long *>(r->tables + r->layout.host_off);
  v.host = r->host_dev;
  v.slot_of = reinterpret_cast<int32_t *>(r->tables + r->layout.slot_of);
  v.flags = r->tables + r->layout.flags;
  v.table = reinterpret_cast<ignis_moe_slot *>(r->tables + r->layout.table);
  v.ring = r->ring;
  v.half_keys = reinterpret_cast<uint32_t *>(r->tables + r->layout.half_keys);
  v.st = reinterpret_cast<State *>(r->tables + r->layout.state);
  v.demand = reinterpret_cast<Job *>(r->tables + r->layout.demand);
  v.prefetch = reinterpret_cast<Job *>(r->tables + r->layout.prefetch);
  v.counters = reinterpret_cast<Counters *>(r->tables + r->layout.counters);
  v.report = d.report ? reinterpret_cast<Report *>(r->tables + r->layout.report) : nullptr;
  v.report_entries = d.report ? reinterpret_cast<uint32_t *>(r->tables + r->layout.report_entries) : nullptr;
  if (rebalancing(d)) {
    v.period = d.rebalance.period_rounds;
    v.ratio_permille = d.rebalance.ratio_permille;
    v.min_slots = d.rebalance.min_slots;
    v.min_gain_permille = d.rebalance.min_gain_permille;
    for (uint32_t k = 0; k < kClasses; ++k) {
      // policy.rs's window: an extent's slots of the class, at least one.
      v.window[k] = static_cast<uint32_t>(std::min<uint64_t>(std::max<uint64_t>(d.rebalance.extent_bytes / d.record_bytes[k], 1), UINT32_MAX));
    }
    v.ghost_at = reinterpret_cast<uint16_t *>(r->tables + r->layout.ghost_at);
  }
  if (extents(d)) {
    v.n_ext = static_cast<uint32_t>(extent_count(d));
    v.n_own = static_cast<uint32_t>(own_extent_count(d));
    v.n_ring = static_cast<uint32_t>(own_extent_count(d) + lent_extents_of(d, d.solo_lent_slots));
    for (uint32_t k = 0; k < kClasses; ++k) {
      // Lending alone: a class's projections outside the pinned hot set, as policy.rs's Lending.
      v.max_slots[k] = rebalancing(d) ? d.rebalance.max_slots[k] : static_cast<uint32_t>(per_class[k] - marked[k]);
      v.slot_ext[k] = reinterpret_cast<uint16_t *>(r->tables + r->layout.slot_ext[k]);
    }
    v.ext_base = reinterpret_cast<unsigned long long *>(r->tables + r->layout.ext_base);
    v.ext_bytes = reinterpret_cast<unsigned long long *>(r->tables + r->layout.ext_bytes);
    v.ext_owner = reinterpret_cast<uint32_t *>(r->tables + r->layout.ext_owner);
    v.ext_first = reinterpret_cast<uint32_t *>(r->tables + r->layout.ext_first);
    v.ext_slots = reinterpret_cast<uint32_t *>(r->tables + r->layout.ext_slots);
    v.reloc = reinterpret_cast<Job *>(r->tables + r->layout.reloc);
    v.reloc_src = reinterpret_cast<uint32_t *>(r->tables + r->layout.reloc_src);
    v.reloc_dst = reinterpret_cast<uint32_t *>(r->tables + r->layout.reloc_dst);
    v.lent_home = reinterpret_cast<uint32_t *>(r->tables + r->layout.lent_home);
    v.lent_cut = reinterpret_cast<uint32_t *>(r->tables + r->layout.lent_cut);
  }

  e = cudaStreamCreateWithFlags(&r->prefetch_stream, cudaStreamNonBlocking);
  if (e != cudaSuccess) return cleanup(fail(std::string("residency: the prefetch stream: ") + cudaGetErrorString(e)));
  if (r->device_only) {
    r->adm_slot_of.assign(keys, -1);
    r->adm_table.assign(keys, ignis_moe_slot{nullptr, 0, 0});
    for (uint32_t k = 0; k < kClasses; ++k) {
      r->adm_owner[k].assign(d.capacity[k], kNone);
      r->adm_stamp[k].assign(d.capacity[k], 0);
    }
  } else if (r->pins > 0) {
    r->adm_slot_of.assign(keys, -1);
    r->adm_table.assign(keys, ignis_moe_slot{nullptr, 0, 0});
  }
  e = cudaEventCreateWithFlags(&r->fork, cudaEventDisableTiming);
  if (e == cudaSuccess) e = cudaEventCreateWithFlags(&r->demanded, cudaEventDisableTiming);
  if (e == cudaSuccess) e = cudaEventCreateWithFlags(&r->join, cudaEventDisableTiming);
  if (e == cudaSuccess) e = cudaEventCreateWithFlags(&r->placed, cudaEventDisableTiming);
  if (e != cudaSuccess) return cleanup(fail(std::string("residency: the fork/join events: ") + cudaGetErrorString(e)));
  *out = r;
  return 0;
}

int32_t ignis_residency_check_router(const ignis_residency *r, uint32_t experts, uint32_t top_k) {
  if (r == nullptr) return fail("residency: no residency");
  if (r->desc.experts == experts && r->desc.top_k == top_k) return 0;
  return fail("residency: created for " + std::to_string(r->desc.experts) + " experts, top-" +
              std::to_string(r->desc.top_k) + ", and the model has " + std::to_string(experts) + " experts, top-" +
              std::to_string(top_k));
}

void ignis_residency_free(ignis_residency *r) {
  if (r == nullptr) return;
  cudaDeviceSynchronize();
  if (r->placed) cudaEventDestroy(r->placed);
  if (r->join) cudaEventDestroy(r->join);
  if (r->demanded) cudaEventDestroy(r->demanded);
  if (r->fork) cudaEventDestroy(r->fork);
  if (r->prefetch_stream) cudaStreamDestroy(r->prefetch_stream);
  if (r->mirror_host) cudaHostUnregister(r->mirror_host);
  if (r->tables) cudaFree(r->tables);
  if (r->block) {
    cudaFree(r->block);  // GitHub #934: the ring lies in it
  } else if (r->ring) {
    cudaFree(r->ring);
  }
  for (uint32_t k = 0; k < kClasses; ++k) {
    if (r->pool[k]) cudaFree(r->pool[k]);
  }
  if (r->host) cudaFreeHost(r->host);
  delete r;
}

void *ignis_residency_host_pool(ignis_residency *r) { return r ? r->host : nullptr; }

const ignis_moe_slot *ignis_residency_slot_table(ignis_residency *r, uint32_t layer) {
  if (r == nullptr || layer >= r->desc.layers) {
    fail("residency: no such layer");
    return nullptr;
  }
  return r->dev.table + static_cast<uint64_t>(layer) * r->desc.experts * 2;
}

// No step of a device-only residency misses once every key is admitted, and only a miss writes an
// entry (no rebalance or lend runs without a host pool: check_desc).
int32_t ignis_residency_slots_fixed(const ignis_residency *r) {
  return r != nullptr && r->device_only && r->admitted ? 1 : 0;
}

int32_t ignis_residency_warm_start(ignis_residency *r, const uint32_t *keys, uint32_t n,
                                   uint32_t *admitted) {
  if (r == nullptr || admitted == nullptr || (n > 0 && keys == nullptr)) return fail("residency: warm start arguments");
  if (r->stepped) return fail("residency: the warm start comes before the first step");
  if (r->device_only) return fail("residency: a device-only residency has no host pool to warm from; admit its records");
  if (r->pins > 0 && !r->admitted) return fail("residency: the warm start comes once the pinned keys are admitted");
  const ignis_residency_desc &d = r->desc;
  const uint64_t nkeys = static_cast<uint64_t>(d.layers) * d.experts * 2;
  RESIDENCY_CUDA(cudaDeviceSynchronize());
  State state{};
  RESIDENCY_CUDA(cudaMemcpy(&state, r->dev.st, sizeof(State), cudaMemcpyDeviceToHost));
  std::vector<int32_t> slot_of(nkeys);
  RESIDENCY_CUDA(cudaMemcpy(slot_of.data(), r->dev.slot_of, nkeys * 4, cudaMemcpyDeviceToHost));
  // The model's rule: hottest first, a class with room admits, a repeat or a resident key is
  // skipped; then the least hot admitted gets the oldest stamp.
  std::vector<uint32_t> chosen;
  std::vector<uint32_t> room(kClasses);
  for (uint32_t k = 0; k < kClasses; ++k) room[k] = d.capacity[k] - state.used[k];
  std::vector<uint8_t> seen(nkeys, 0);
  for (uint32_t i = 0; i < n; ++i) {
    const uint32_t key = keys[i];
    if (key >= nkeys || slot_of[key] >= 0 || seen[key]) continue;
    seen[key] = 1;
    const uint32_t c = r->cls[key];
    if (room[c] == 0) continue;
    --room[c];
    chosen.push_back(key);
  }
  for (uint32_t c = 0; c < kClasses; ++c) {
    std::vector<uint32_t> owner(d.capacity[c]);
    std::vector<unsigned long long> stamp(d.capacity[c]);
    if (d.capacity[c] == 0) continue;
    RESIDENCY_CUDA(cudaMemcpy(owner.data(), r->dev.owner[c], owner.size() * 4, cudaMemcpyDeviceToHost));
    RESIDENCY_CUDA(cudaMemcpy(stamp.data(), r->dev.stamp[c], stamp.size() * 8, cudaMemcpyDeviceToHost));
    unsigned long long clock = state.clock;
    for (auto it = chosen.rbegin(); it != chosen.rend(); ++it) {
      ++clock;
      if (r->cls[*it] != c) continue;
      uint32_t slot = 0;
      while (owner[slot] != kNone) ++slot;
      owner[slot] = *it;
      stamp[slot] = clock;
      slot_of[*it] = static_cast<int32_t>(slot);
      ++state.used[c];
      uint8_t *dst = r->pool[c] + static_cast<uint64_t>(slot) * d.record_bytes[c];
      RESIDENCY_CUDA(cudaMemcpy(dst, r->host + r->host_off[*it], d.record_bytes[c], cudaMemcpyHostToDevice));
      const ignis_moe_slot entry{dst, r->k2[*it], 0};
      RESIDENCY_CUDA(cudaMemcpy(r->dev.table + *it, &entry, sizeof(entry), cudaMemcpyHostToDevice));
    }
    RESIDENCY_CUDA(cudaMemcpy(r->dev.owner[c], owner.data(), owner.size() * 4, cudaMemcpyHostToDevice));
    RESIDENCY_CUDA(cudaMemcpy(r->dev.stamp[c], stamp.data(), stamp.size() * 8, cudaMemcpyHostToDevice));
  }
  state.clock += chosen.size();
  RESIDENCY_CUDA(cudaMemcpy(r->dev.slot_of, slot_of.data(), nkeys * 4, cudaMemcpyHostToDevice));
  RESIDENCY_CUDA(cudaMemcpy(r->dev.st, &state, sizeof(State), cudaMemcpyHostToDevice));
  // A pageable copy may return before its bytes land, and the first step may run on a stream
  // that does not wait for the legacy one (GitHub #324): it would read the pools as they were
  // before the warm start.
  RESIDENCY_CUDA(cudaDeviceSynchronize());
  *admitted = static_cast<uint32_t>(chosen.size());
  return 0;
}

int32_t ignis_residency_admit(ignis_residency *r, const uint32_t *keys, uint32_t n, const uint8_t *src,
                              const uint64_t *src_offsets) {
  if (r == nullptr) return fail("residency: no residency");
  if (!r->device_only && r->pins == 0) {
    return fail("residency: only a device-only residency admits records; fill its host pool");
  }
  if (r->admitted) return fail("residency: the admission is finished");
  if (n > 0 && (keys == nullptr || src == nullptr || src_offsets == nullptr)) return fail("residency: admit arguments");
  const ignis_residency_desc &d = r->desc;
  const uint64_t nkeys = static_cast<uint64_t>(d.layers) * d.experts * 2;
  for (uint32_t i = 0; i < n; ++i) {
    const uint32_t key = keys[i];
    if (key >= nkeys) return fail("residency: key " + std::to_string(key) + " is outside the catalog");
    if (r->adm_slot_of[key] >= 0) return fail("residency: key " + std::to_string(key) + " is admitted twice");
    const uint32_t c = r->cls[key];
    if (!r->device_only) {
      // A pinned key, on the next pinned slot of its class: past the LRU's.
      if (r->host_off[key] != IGNIS_RESIDENCY_NO_HOST_COPY) {
        return fail("residency: key " + std::to_string(key) + " has a host copy; only a pinned key is admitted");
      }
      const uint32_t slot = d.capacity[c] + r->adm_pinned[c];
      uint8_t *dst = r->pool[c] + static_cast<uint64_t>(slot) * d.record_bytes[c];
      RESIDENCY_CUDA(cudaMemcpy(dst, src + src_offsets[i], d.record_bytes[c], cudaMemcpyHostToDevice));
      // Marked pinned: outside the LRU, whose slots a rebalance renumbers.
      r->adm_slot_of[key] = kPinnedSlot | static_cast<int32_t>(slot);
      r->adm_table[key] = ignis_moe_slot{dst, r->k2[key], 0};
      ++r->adm_pinned[c];  // create counted the class's marked keys, so a slot is free
      continue;
    }
    const uint32_t slot = r->adm_used[c];
    if (slot >= d.capacity[c]) return fail("residency: class " + std::to_string(c) + " is full");  // create checked
    uint8_t *dst = r->pool[c] + static_cast<uint64_t>(slot) * d.record_bytes[c];
    RESIDENCY_CUDA(cudaMemcpy(dst, src + src_offsets[i], d.record_bytes[c], cudaMemcpyHostToDevice));
    r->adm_owner[c][slot] = key;
    r->adm_stamp[c][slot] = ++r->adm_clock;
    r->adm_slot_of[key] = static_cast<int32_t>(slot);
    r->adm_table[key] = ignis_moe_slot{dst, r->k2[key], 0};
    ++r->adm_used[c];
  }
  return 0;
}

int32_t ignis_residency_admit_finish(ignis_residency *r) {
  if (r == nullptr) return fail("residency: no residency");
  if (!r->device_only && r->pins == 0) return fail("residency: only a device-only residency admits records");
  if (r->admitted) return fail("residency: the admission is finished");
  const ignis_residency_desc &d = r->desc;
  const uint64_t nkeys = static_cast<uint64_t>(d.layers) * d.experts * 2;
  if (!r->device_only) {
    // The pinned keys: their slot-table entries and slots go up whole. Nothing else is resident
    // yet (the warm start and the steps wait for this), so the rest stays as create left it.
    uint64_t missing = 0;
    for (uint64_t key = 0; key < nkeys; ++key) {
      missing += r->host_off[key] == IGNIS_RESIDENCY_NO_HOST_COPY && r->adm_slot_of[key] < 0;
    }
    if (missing != 0) {
      return fail("residency: " + std::to_string(missing) + " of " + std::to_string(r->pins) +
                  " pinned projections were never admitted; the host pool holds no copy of them");
    }
    RESIDENCY_CUDA(cudaDeviceSynchronize());
    RESIDENCY_CUDA(cudaMemcpy(r->dev.slot_of, r->adm_slot_of.data(), nkeys * 4, cudaMemcpyHostToDevice));
    RESIDENCY_CUDA(cudaMemcpy(r->dev.table, r->adm_table.data(), nkeys * sizeof(ignis_moe_slot), cudaMemcpyHostToDevice));
    RESIDENCY_CUDA(cudaDeviceSynchronize());
    r->admitted = true;
    r->adm_slot_of = {};
    r->adm_table = {};
    return 0;
  }
  uint64_t missing = 0;
  for (uint64_t key = 0; key < nkeys; ++key) missing += r->adm_slot_of[key] < 0;
  if (missing != 0) {
    return fail("residency: " + std::to_string(missing) + " of " + std::to_string(nkeys) +
                " projections were never admitted; a device-only residency must hold them all");
  }
  RESIDENCY_CUDA(cudaDeviceSynchronize());
  State state{};
  RESIDENCY_CUDA(cudaMemcpy(&state, r->dev.st, sizeof(State), cudaMemcpyDeviceToHost));
  for (uint32_t c = 0; c < kClasses; ++c) {
    state.used[c] = r->adm_used[c];
    if (d.capacity[c] == 0) continue;
    RESIDENCY_CUDA(cudaMemcpy(r->dev.owner[c], r->adm_owner[c].data(), d.capacity[c] * 4ull, cudaMemcpyHostToDevice));
    RESIDENCY_CUDA(cudaMemcpy(r->dev.stamp[c], r->adm_stamp[c].data(), d.capacity[c] * 8ull, cudaMemcpyHostToDevice));
  }
  state.clock = r->adm_clock;
  RESIDENCY_CUDA(cudaMemcpy(r->dev.slot_of, r->adm_slot_of.data(), nkeys * 4, cudaMemcpyHostToDevice));
  RESIDENCY_CUDA(cudaMemcpy(r->dev.table, r->adm_table.data(), nkeys * sizeof(ignis_moe_slot), cudaMemcpyHostToDevice));
  RESIDENCY_CUDA(cudaMemcpy(r->dev.st, &state, sizeof(State), cudaMemcpyHostToDevice));
  // As the warm start: the first step may run on a stream that does not wait for the legacy one.
  RESIDENCY_CUDA(cudaDeviceSynchronize());
  r->admitted = true;
  r->adm_slot_of = {};
  r->adm_table = {};
  for (uint32_t c = 0; c < kClasses; ++c) {
    r->adm_owner[c] = {};
    r->adm_stamp[c] = {};
  }
  return 0;
}

int32_t ignis_residency_join(ignis_residency *r, void *stream) {
  if (r == nullptr) return fail("residency: no residency");
  if (!r->forked) return 0;
  // Cleared first: after a failed capture the join event belongs to a dead capture and the
  // wait fails; its copies never ran, so there is nothing left to join, and every later step
  // must not fail on it again.
  r->forked = false;
  r->branch_open = false;
  if (!r->join_recorded) {
    // A split step whose caller never took its prefetch half: the branch holds only what the
    // caller put on it.
    r->join_recorded = true;
    RESIDENCY_CUDA(cudaEventRecord(r->join, r->prefetch_stream));
  }
  RESIDENCY_CUDA(cudaStreamWaitEvent(static_cast<cudaStream_t>(stream), r->join, 0));
  return 0;
}

int32_t ignis_residency_step_ranked(ignis_residency *r, uint32_t layer, uint32_t phase,
                                    const int32_t *ids, uint32_t tokens, const int32_t *lookahead,
                                    uint32_t rows, uint32_t stride, void *stream) {
  if (r == nullptr) return fail("residency: no residency");
  const ignis_residency_desc &d = r->desc;
  if (layer >= d.layers) return fail("residency: layer " + std::to_string(layer) + " is out of range");
  if (phase != IGNIS_RESIDENCY_DECODE && phase != IGNIS_RESIDENCY_PREFILL) return fail("residency: phase must be decode or prefill");
  if (ids == nullptr || tokens == 0 || tokens > d.max_tokens) {
    return fail("residency: a step takes 1.." + std::to_string(d.max_tokens) + " rows of ids");
  }
  if (lookahead != nullptr && (rows == 0 || rows > d.max_tokens || stride == 0)) {
    return fail("residency: a lookahead takes 1.." + std::to_string(d.max_tokens) + " rows of a non-zero stride");
  }
  if (r->device_only && !r->admitted) {
    return fail("residency: a device-only residency steps only once every projection is admitted");
  }
  if (r->pins > 0 && !r->admitted) return fail("residency: a residency steps only once its pinned keys are admitted");
  if (refuse_prefill_while_lent(r, layer, phase) != 0) return -1;
  const cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (join_placement(r, s) != 0) return -1;
  r->stepped = true;
  const bool look = lookahead != nullptr && layer + 1 < d.layers && width_of(d, phase) > 0;
  // Validated with the selection only when there is a next layer to look at: the last layer's
  // lookahead is ignored, as the policy ignores it.
  resolve_demand<<<1, kThreads, 0, s>>>(r->dev, layer, phase, ids, tokens, look ? lookahead : nullptr,
                                        look ? rows : 0, look ? stride : 0);
  RESIDENCY_CUDA(cudaGetLastError());
  // The last step's prefetch copy, before this one's placement rewrites its jobs (join_placement).
  if (ignis_residency_join(r, stream) != 0) return -1;
  if (look) {
    resolve_prefetch<<<1, kThreads, 0, s>>>(r->dev, layer, phase, lookahead, rows, stride);
    RESIDENCY_CUDA(cudaGetLastError());
  }
  if (relocation_copy(r, layer, phase, s) != 0) return -1;
  if (demand_copy(r, phase, s) != 0) return -1;
  if (look) {
    RESIDENCY_CUDA(cudaEventRecord(r->fork, s));
    RESIDENCY_CUDA(cudaStreamWaitEvent(r->prefetch_stream, r->fork, 0));
    copy_jobs<<<d.copy_blocks, 256, 0, r->prefetch_stream>>>(r->dev.prefetch, &r->dev.st->n_prefetch);
    RESIDENCY_CUDA(cudaGetLastError());
    RESIDENCY_CUDA(cudaEventRecord(r->join, r->prefetch_stream));
    r->forked = true;
    r->join_recorded = true;
    // Placed on the caller's stream, before the fork.
    r->placed_recorded = true;
    r->placed_joined = true;
  }
  return 0;
}

}  // extern "C"

namespace {

using ignis_moe::kFlashNext;
using ignis_moe::kQwen4;

// The routed resolve compiled for `d`'s router (its experts and its top-k, both), or null.
decltype(&resolve_demand_routed<kFlashNext.experts, kFlashNext.top_k>) routed_resolve(const ignis_residency_desc &d) {
  const auto is = [&](const ignis_moe_geometry &g) { return d.experts == g.experts && d.top_k == g.top_k; };
  if (is(kFlashNext)) return resolve_demand_routed<kFlashNext.experts, kFlashNext.top_k>;
  if (is(kQwen4)) return resolve_demand_routed<kQwen4.experts, kQwen4.top_k>;
  return nullptr;
}

// The split step's demand half: the resolve `logits` names (resolve_demand_routed from the
// router's logits, else resolve_demand of `ids`), then the fork and the demand copy.
int32_t step_demand(ignis_residency *r, uint32_t layer, uint32_t phase, const float *logits, int32_t *ids,
                    float *weights, uint32_t tokens, void *stream, void **lookahead_stream) {
  if (r == nullptr) return fail("residency: no residency");
  const ignis_residency_desc &d = r->desc;
  if (lookahead_stream != nullptr) *lookahead_stream = nullptr;
  if (layer >= d.layers) return fail("residency: layer " + std::to_string(layer) + " is out of range");
  if (phase != IGNIS_RESIDENCY_DECODE && phase != IGNIS_RESIDENCY_PREFILL) return fail("residency: phase must be decode or prefill");
  if (ids == nullptr || tokens == 0 || tokens > d.max_tokens) {
    return fail("residency: a step takes 1.." + std::to_string(d.max_tokens) + " rows of ids");
  }
  if (r->device_only && !r->admitted) {
    return fail("residency: a device-only residency steps only once every projection is admitted");
  }
  if (r->pins > 0 && !r->admitted) return fail("residency: a residency steps only once its pinned keys are admitted");
  if (refuse_prefill_while_lent(r, layer, phase) != 0) return -1;
  const cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (join_placement(r, s) != 0) return -1;
  r->stepped = true;
  const bool look = lookahead_stream != nullptr && layer + 1 < d.layers && width_of(d, phase) > 0;
  if (logits != nullptr) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(1);
    cfg.blockDim = dim3(kThreads);
    cfg.stream = s;
    cudaLaunchAttribute attr;
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = ignis::pdl::available() ? 1 : 0;
    RESIDENCY_CUDA(cudaLaunchKernelEx(&cfg, routed_resolve(d), r->dev, layer, phase, logits, ids, weights, tokens));
  } else {
    resolve_demand<<<1, kThreads, 0, s>>>(r->dev, layer, phase, ids, tokens, nullptr, 0, 0);
  }
  RESIDENCY_CUDA(cudaGetLastError());
  // The last step's prefetch copy, before this step's relocation and demand copies and before its
  // fork (join_placement).
  if (ignis_residency_join(r, stream) != 0) return -1;
  if (look) {
    RESIDENCY_CUDA(cudaEventRecord(r->fork, s));
    RESIDENCY_CUDA(cudaStreamWaitEvent(r->prefetch_stream, r->fork, 0));
    r->forked = true;
    r->join_recorded = false;
    r->placed_recorded = false;
    r->placed_joined = false;
  }
  // The prefetch half may place into the slots the relocation reads or writes: its copy waits
  // for `demanded`, recorded after both.
  if (relocation_copy(r, layer, phase, s) != 0) return -1;
  if (demand_copy(r, phase, s) != 0) return -1;
  if (look) {
    RESIDENCY_CUDA(cudaEventRecord(r->demanded, s));
    r->branch_open = true;
    r->branch_layer = layer;
    r->branch_phase = phase;
    *lookahead_stream = r->prefetch_stream;
  }
  return 0;
}

}  // namespace

extern "C" {

int32_t ignis_residency_step_demand(ignis_residency *r, uint32_t layer, uint32_t phase,
                                    const int32_t *ids, uint32_t tokens, void *stream,
                                    void **lookahead_stream) {
  return step_demand(r, layer, phase, nullptr, const_cast<int32_t *>(ids), nullptr, tokens, stream,
                     lookahead_stream);
}

int32_t ignis_residency_step_demand_routed(ignis_residency *r, uint32_t layer, uint32_t phase, const float *logits,
                                           int32_t *ids, float *weights, uint32_t tokens, void *stream,
                                           void **lookahead_stream) {
  if (lookahead_stream != nullptr) *lookahead_stream = nullptr;
  if (logits == nullptr || weights == nullptr) {
    return fail("residency: a routed step takes the router's logits and writes its ids and weights");
  }
  if (r != nullptr && routed_resolve(r->desc) == nullptr) {
    return fail("residency: no routed step is compiled for a router of " + std::to_string(r->desc.experts) +
                " experts, top-" + std::to_string(r->desc.top_k));
  }
  return step_demand(r, layer, phase, logits, ids, weights, tokens, stream, lookahead_stream);
}

int32_t ignis_residency_step_prefetch_ranked(ignis_residency *r, const int32_t *lookahead,
                                             uint32_t rows, uint32_t stride) {
  if (r == nullptr) return fail("residency: no residency");
  const ignis_residency_desc &d = r->desc;
  if (!r->branch_open) return fail("residency: no split step's lookahead branch is open");
  if (lookahead == nullptr || rows == 0 || rows > d.max_tokens || stride == 0) {
    return fail("residency: a lookahead takes 1.." + std::to_string(d.max_tokens) + " rows of a non-zero stride");
  }
  r->branch_open = false;
  const cudaStream_t p = r->prefetch_stream;
  resolve_prefetch<<<1, kThreads, 0, p>>>(r->dev, r->branch_layer, r->branch_phase, lookahead, rows, stride);
  RESIDENCY_CUDA(cudaGetLastError());
  // What the next step's resolve waits for (join_placement).
  RESIDENCY_CUDA(cudaEventRecord(r->placed, p));
  r->placed_recorded = true;
  RESIDENCY_CUDA(cudaStreamWaitEvent(p, r->demanded, 0));
  copy_jobs<<<d.copy_blocks, 256, 0, p>>>(r->dev.prefetch, &r->dev.st->n_prefetch);
  RESIDENCY_CUDA(cudaGetLastError());
  RESIDENCY_CUDA(cudaEventRecord(r->join, p));
  r->join_recorded = true;
  return 0;
}

int32_t ignis_residency_step_prefetch(ignis_residency *r, const float *lookahead_logits, uint32_t tokens) {
  if (r == nullptr) return fail("residency: no residency");
  const ignis_residency_desc &d = r->desc;
  if (!r->branch_open) return fail("residency: no split step's lookahead branch is open");
  if (lookahead_logits == nullptr || tokens == 0 || tokens > d.max_tokens) {
    return fail("residency: a lookahead takes 1.." + std::to_string(d.max_tokens) + " rows of logits");
  }
  int32_t *ranked = reinterpret_cast<int32_t *>(r->tables + r->layout.ranked);
  const uint32_t width = width_of(d, r->branch_phase);
  rank_lookahead<<<tokens, rank_threads(d.experts), 0, r->prefetch_stream>>>(lookahead_logits, tokens, d.experts,
                                                                            width, ranked);
  RESIDENCY_CUDA(cudaGetLastError());
  return ignis_residency_step_prefetch_ranked(r, ranked, tokens, width);
}

int32_t ignis_residency_step(ignis_residency *r, uint32_t layer, uint32_t phase, const int32_t *ids,
                             uint32_t tokens, const float *lookahead_logits, void *stream) {
  if (r == nullptr) return fail("residency: no residency");
  const ignis_residency_desc &d = r->desc;
  const uint32_t width = width_of(d, phase);
  const bool look = lookahead_logits != nullptr && layer + 1 < d.layers && width > 0;
  if (!look) return ignis_residency_step_ranked(r, layer, phase, ids, tokens, nullptr, 0, 0, stream);
  // Refused before the ranking writes anything.
  if (refuse_prefill_while_lent(r, layer, phase) != 0) return -1;
  if (tokens == 0 || tokens > d.max_tokens) {
    return fail("residency: a step takes 1.." + std::to_string(d.max_tokens) + " rows of ids");
  }
  int32_t *ranked = reinterpret_cast<int32_t *>(r->tables + r->layout.ranked);
  rank_lookahead<<<tokens, rank_threads(d.experts), 0, static_cast<cudaStream_t>(stream)>>>(
      lookahead_logits, tokens, d.experts, width, ranked);
  RESIDENCY_CUDA(cudaGetLastError());
  return ignis_residency_step_ranked(r, layer, phase, ids, tokens, ranked, tokens, width, stream);
}

int32_t ignis_residency_read_counters(ignis_residency *r, ignis_residency_counters *out) {
  if (r == nullptr || out == nullptr) return fail("residency: counters arguments");
  RESIDENCY_CUDA(cudaDeviceSynchronize());
  RESIDENCY_CUDA(cudaMemcpy(out, r->dev.counters, sizeof(*out), cudaMemcpyDeviceToHost));
  return 0;
}

int32_t ignis_residency_set_mirror(ignis_residency *r, ignis_residency_mirror *host) {
  if (r == nullptr || host == nullptr) return fail("residency: mirror arguments");
  if (r->stepped) return fail("residency: the mirror comes before the first step");
  if (r->mirror_host != nullptr) return fail("residency: already mirrored");
  RESIDENCY_CUDA(cudaDeviceSynchronize());
  RESIDENCY_CUDA(cudaHostRegister(host, sizeof(*host), cudaHostRegisterMapped));
  r->mirror_host = host;
  void *dev = nullptr;
  RESIDENCY_CUDA(cudaHostGetDevicePointer(&dev, host, 0));
  RESIDENCY_CUDA(cudaMemcpy(&host->counters, r->dev.counters, sizeof(host->counters), cudaMemcpyDeviceToHost));
  const char *used = reinterpret_cast<const char *>(r->dev.st) + offsetof(State, used);
  RESIDENCY_CUDA(cudaMemcpy(host->in_use, used, sizeof(State::used), cudaMemcpyDeviceToHost));
  const char *cap = reinterpret_cast<const char *>(r->dev.st) + offsetof(State, cap);
  RESIDENCY_CUDA(cudaMemcpy(host->capacity, cap, sizeof(State::cap), cudaMemcpyDeviceToHost));
  const char *transfers = reinterpret_cast<const char *>(r->dev.st) + offsetof(State, transfers);
  RESIDENCY_CUDA(cudaMemcpy(&host->transfers, transfers, sizeof(State::transfers), cudaMemcpyDeviceToHost));
  // Lending's fields: nothing lent before the first step (a lend steps).
  host->lent_bytes = host->lends = host->hand_backs = host->hand_back_evicted = host->relocated_bytes = 0;
  r->dev.mirror = static_cast<ignis_residency_mirror *>(dev);
  return 0;
}

namespace {

// A lend of one group, its extents [from, to): ignis_residency_lend's or ignis_residency_lend_solo's.
// `lent` is the host's flag of the group, set once its kernel is launched.
int32_t lend_group(ignis_residency *r, void *stream, uint32_t from, uint32_t to, uint32_t group, bool &lent) {
  if (r->pins > 0 && !r->admitted) return fail("residency: a residency lends only once its pinned keys are admitted");
  if (lent) return 0;
  const cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (ignis_residency_join(r, stream) != 0) return -1;
  r->stepped = true;
  lend_kernel<<<1, kThreads, 0, s>>>(r->dev, from, to, group);
  RESIDENCY_CUDA(cudaGetLastError());
  // Launched: the memory may hold lent slots from here on, even if the wait below fails, so what
  // writes it stays refused until a hand-back has run.
  lent = true;
  RESIDENCY_CUDA(cudaStreamSynchronize(s));
  return 0;
}

// The hand-back of one group, its extents [from, to): ignis_residency_hand_back's or
// ignis_residency_take_solo's. `lent` is the host's flag of the group, cleared once it has run.
int32_t hand_back_group(ignis_residency *r, void *stream, uint32_t from, uint32_t to, uint32_t group, bool &lent) {
  if (!lent) return 0;
  const cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (ignis_residency_join(r, stream) != 0) return -1;
  // VRAM to VRAM, as a rebalance's relocation, and timed as it is: into the prefill stall, since
  // the prefill or the encode the hand-back precedes waits for it (and the mirror's).
  const uint32_t blocks = vram_copy_blocks(r->desc);
  constexpr uint32_t phase = IGNIS_RESIDENCY_PREFILL;
  auto *mirror = r->dev.mirror != nullptr
                     ? reinterpret_cast<unsigned long long *>(&r->dev.mirror->counters.stall_nanos[phase])
                     : nullptr;
  hand_back_evict_kernel<<<1, kThreads, 0, s>>>(r->dev, from, to);
  RESIDENCY_CUDA(cudaGetLastError());
  for (uint32_t x = from; x < to; ++x) {
    hand_back_extent_kernel<<<1, kThreads, 0, s>>>(r->dev, x, from, to);
    RESIDENCY_CUDA(cudaGetLastError());
    copy_jobs_timed<<<blocks, 256, 0, s>>>(r->dev.reloc, &r->dev.st->n_reloc, r->dev.st,
                                           &r->dev.counters->stall_nanos[phase], mirror);
    RESIDENCY_CUDA(cudaGetLastError());
  }
  hand_back_finish_kernel<<<1, 32, 0, s>>>(r->dev, group);
  RESIDENCY_CUDA(cudaGetLastError());
  RESIDENCY_CUDA(cudaStreamSynchronize(s));
  lent = false;
  return 0;
}

}  // namespace

int32_t ignis_residency_lend(ignis_residency *r, void *stream) {
  if (r == nullptr) return fail("residency: no residency");
  if (!lending(r->desc)) return fail("residency: created with nothing to lend (its desc's lend slots are all 0)");
  return lend_group(r, stream, r->dev.n_ring, r->dev.n_ext, kRingGroup, r->lent);
}

int32_t ignis_residency_hand_back(ignis_residency *r, void *stream) {
  if (r == nullptr) return fail("residency: no residency");
  return hand_back_group(r, stream, r->dev.n_ring, r->dev.n_ext, kRingGroup, r->lent);
}

int32_t ignis_residency_take_ring(ignis_residency *r, void *stream) {
  if (r == nullptr) return fail("residency: no residency");
  if (r->lent) {
    return fail("residency: the staging ring is lent to the class pools: hand it back first (ignis_residency_hand_back)");
  }
  return ignis_residency_join(r, stream);
}

int32_t ignis_residency_solo_block(const ignis_residency *r, void **base, uint64_t *narrow_bytes, uint64_t *wide_bytes) {
  if (r == nullptr || base == nullptr || narrow_bytes == nullptr || wide_bytes == nullptr) {
    return fail("residency: solo block arguments");
  }
  if (r->block == nullptr) return fail("residency: no solo read's block (the desc names none)");
  *base = r->block;
  *narrow_bytes = r->desc.solo_narrow_bytes;
  *wide_bytes = r->desc.solo_narrow_bytes + r->desc.solo_lent_bytes;
  return 0;
}

int32_t ignis_residency_take_solo(ignis_residency *r, void *stream) {
  if (r == nullptr) return fail("residency: no residency");
  if (r->block == nullptr) return fail("residency: no solo read's block (the desc names none)");
  if (hand_back_group(r, stream, r->dev.n_own, r->dev.n_ring, kSoloGroup, r->solo_lent) != 0) return -1;
  return ignis_residency_join(r, stream);
}

int32_t ignis_residency_lend_solo(ignis_residency *r, void *stream) {
  if (r == nullptr) return fail("residency: no residency");
  if (r->block == nullptr) return fail("residency: no solo read's block (the desc names none)");
  return lend_group(r, stream, r->dev.n_own, r->dev.n_ring, kSoloGroup, r->solo_lent);
}

int32_t ignis_residency_read_lending(ignis_residency *r, ignis_residency_lending *out) {
  if (r == nullptr || out == nullptr) return fail("residency: lending arguments");
  RESIDENCY_CUDA(cudaDeviceSynchronize());
  State state{};
  RESIDENCY_CUDA(cudaMemcpy(&state, r->dev.st, sizeof(State), cudaMemcpyDeviceToHost));
  for (uint32_t c = 0; c < kClasses; ++c) out->lent[c] = state.lent[c];
  out->lends = state.lends;
  out->hand_backs = state.hand_backs;
  out->hand_back_evicted = state.hand_back_evicted;
  out->relocated_bytes = state.relocated_bytes;
  return 0;
}

int32_t ignis_residency_read_capacity(ignis_residency *r, uint32_t out[IGNIS_RESIDENCY_CLASSES], uint64_t *transfers) {
  if (r == nullptr || out == nullptr) return fail("residency: capacity arguments");
  RESIDENCY_CUDA(cudaDeviceSynchronize());
  const char *cap = reinterpret_cast<const char *>(r->dev.st) + offsetof(State, cap);
  RESIDENCY_CUDA(cudaMemcpy(out, cap, sizeof(State::cap), cudaMemcpyDeviceToHost));
  if (transfers != nullptr) {
    const char *moved = reinterpret_cast<const char *>(r->dev.st) + offsetof(State, transfers);
    RESIDENCY_CUDA(cudaMemcpy(transfers, moved, sizeof(State::transfers), cudaMemcpyDeviceToHost));
  }
  return 0;
}

int32_t ignis_residency_read_occupancy(ignis_residency *r, uint32_t out[IGNIS_RESIDENCY_CLASSES]) {
  if (r == nullptr || out == nullptr) return fail("residency: occupancy arguments");
  RESIDENCY_CUDA(cudaDeviceSynchronize());
  const char *used = reinterpret_cast<const char *>(r->dev.st) + offsetof(State, used);
  RESIDENCY_CUDA(cudaMemcpy(out, used, sizeof(State::used), cudaMemcpyDeviceToHost));
  return 0;
}

int32_t ignis_residency_last_report(ignis_residency *r, uint32_t layer,
                                    ignis_residency_report *head, uint32_t *entries,
                                    uint32_t capacity) {
  if (r == nullptr || head == nullptr) return fail("residency: report arguments");
  if (r->dev.report == nullptr) return fail("residency: created without a report");
  if (layer >= r->desc.layers) return fail("residency: no such layer");
  RESIDENCY_CUDA(cudaDeviceSynchronize());
  RESIDENCY_CUDA(cudaMemcpy(head, r->dev.report + layer, sizeof(*head), cudaMemcpyDeviceToHost));
  if (head->status != 0) return 0;
  const uint64_t stride = 4ull * r->desc.experts;
  const uint32_t *base = r->dev.report_entries + static_cast<uint64_t>(layer) * kLists * stride;
  for (uint32_t l = 0; l < kLists; ++l) {
    // The device keeps 4 x experts entries a list and counts past them (a rebalance can evict a
    // whole extent of more slots than that): never copy the next list's words as this one's.
    if (head->count[l] > stride) {
      return fail("residency: a report list counts " + std::to_string(head->count[l]) + " entries, past the " +
                  std::to_string(stride) + " (4 x experts) it keeps");
    }
    if (head->count[l] > capacity) return fail("residency: a report list is longer than the capacity given");
    if (head->count[l] > 0 && entries == nullptr) return fail("residency: no entries buffer");
    if (head->count[l] > 0) {
      RESIDENCY_CUDA(cudaMemcpy(entries + static_cast<uint64_t>(l) * capacity, base + l * stride,
                                head->count[l] * 4ull, cudaMemcpyDeviceToHost));
    }
  }
  return 0;
}

int32_t ignis_residency_get_layout(ignis_residency *r, ignis_residency_layout *out) {
  if (r == nullptr || out == nullptr) return fail("residency: layout arguments");
  for (uint32_t k = 0; k < kClasses; ++k) {
    out->pool[k] = r->pool[k];
    out->pool_bytes[k] = (static_cast<uint64_t>(r->desc.capacity[k]) + r->desc.pinned[k]) * r->desc.record_bytes[k];
  }
  out->ring = r->ring;
  out->ring_bytes = 2 * r->desc.staging_half_bytes;
  return 0;
}

const char *ignis_residency_last_error(void) { return g_error.c_str(); }

}  // extern "C"
