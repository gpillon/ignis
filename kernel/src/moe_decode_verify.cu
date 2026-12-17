// ignis kernel leaf: Qwen4-35B-A3B's routed experts in trellis for a verify call past 8 rows, every
// row in one launch after one that lists the work -- OURS (kernel/include/ignis_moe.h,
// ignis_moe_experts_verify; GitHub #986). The NVFP4 experts' is moe_nvfp4_verify.cu.
//
// The decode kernel (moe_decode.cu) takes 8 rows a launch, so a call of 32 rows took four, each of which
// read and decoded again the experts the others had. Here the work is an *item*: an expert and up to
// eight of the rows that selected it, the rows a unit's MMA carries. Eight lanes of 4 columns select
// about 94 distinct experts a layer, a row each or two.
//
//   the list    one CTA, a thread a selection: the mask of rows that selected each expert, then the
//               items, the experts in id order and an expert's rows in theirs, eight an item, and each
//               selection's place, the items' rows one after another.
//   the items   the decode kernel's persistent grid of tickets over its own units (moe_decode_units.cuh),
//               every gate/up ticket before every down ticket. The rows' sums and h are at their places,
//               in the decode regions, whose sums every call leaves zero.
//
// A unit's row depends on no other row of it (an MMA output element depends on its own row of A alone, and
// each row keeps its own scale), and units meet only in integer sums, so a row has the decode kernel's
// bits, at any width and any position (test_moe_decode_selected).
//
// Both launches are programmatic dependents where the card has them, and read what the launches before
// wrote only past their own wait. The list writes every counter the items read, so the launches replay
// from a CUDA graph.
#include "launch_plan.h"
#include "moe_decode_units.cuh"
#include "pdl_launch.cuh"

#include <cuda_runtime.h>

#include <atomic>

namespace ignis_moe::IGNIS_MOE_SET {
namespace {

std::atomic<uint64_t> g_launches{0};

constexpr int kRows = IGNIS_MOE_VERIFY_MAX_TOKENS;
constexpr int kItemRows = kDecodeMaxTokens;
constexpr int kSelections = kRows * kTopK;
// An expert n rows selected makes ceil(n / 8) items, at most 7/8 + n/8; over every expert and selection.
constexpr int kMaxItems = (7 * kExperts + kSelections) / 8;
constexpr int kTotals = 16;  // the partial counts the list's places are summed from
constexpr int kTotalExperts = kExperts / kTotals;
constexpr int kGuTickets = 2 * kGateUpBlocks * kDecodeSplits;  // an item's
static_assert(kRows <= 64, "a row is a bit of an expert's mask");
static_assert(kExperts <= 256 && kSelections <= 65536, "an item's expert is a byte, its place two");
static_assert(kSelections >= kExperts && kSelections >= kMaxItems && kSelections <= 1024, "the list's threads");

struct Item {
  uint16_t place;  // its first row's, among every item's rows
  uint8_t expert;
  uint8_t rows;
  uint8_t row[kItemRows];
};
static_assert(sizeof(Item) == 12 && sizeof(Item) % 4 == 0, "copied a word at a time");

// In the workspace's prefill regions, which no verify round reads and no prompt chunk expects anything of.
struct ItemList {
  uint32_t ticket;
  uint32_t count;
  uint32_t h_ready[kMaxItems];
  uint32_t arrivals[kMaxItems][kGateUpBlocks];
  Item item[kMaxItems];
  float weight[kSelections];  // at its place
};

struct Shared : UnitScratch {
  int count;
  int ticket;
  Item item[kMaxItems];
};

struct Params {
  const __nv_bfloat16 *x;
  const int32_t *ids;
  const float *weights;
  const ignis_moe_slot *slots;
  ItemList *list;
  long long *gate_up;  // int64 [place][kGateUpOut], fixed point, zero between calls
  float *h;            // f32 [place][kInter]
  long long *acc;
  int tokens;
  int unused = 0;  // padding, written: every byte of a captured node is the call's
};

__global__ void __launch_bounds__(kSelections) verify_list_kernel(Params p) {
  __shared__ unsigned long long mask[kExperts];  // the rows that selected an expert
  __shared__ int items[kExperts];
  __shared__ int total_items[kTotals];
  __shared__ int total_rows[kTotals];
  ignis::pdl::launch_dependents();
  const int i = threadIdx.x;
  if (i < kExperts) mask[i] = 0ull;
  if (i < kTotals) total_items[i] = total_rows[i] = 0;
  ignis::pdl::wait();
  __syncthreads();
  const bool selects = i < p.tokens * kTopK;
  const int row = i / kTopK;
  int expert = 0;
  float weight = 0.0f;
  if (selects) {
    expert = __ldcg(p.ids + i);
    weight = __ldcg(p.weights + i);
    check_expert(expert);
    atomicOr(&mask[expert], 1ull << row);
  }
  __syncthreads();
  if (i < kExperts) {
    const int rows = __popcll(mask[i]);
    items[i] = (rows + kItemRows - 1) / kItemRows;
    if (rows != 0) {
      atomicAdd(&total_items[i / kTotalExperts], items[i]);
      atomicAdd(&total_rows[i / kTotalExperts], rows);
    }
  }
  if (i < kMaxItems) {
    p.list->h_ready[i] = 0;
    for (int b = 0; b < kGateUpBlocks; ++b) p.list->arrivals[i][b] = 0;
  }
  __syncthreads();
  if (selects) {
    const int before = __popcll(mask[expert] & ((1ull << row) - 1ull));
    int at = before / kItemRows, place = before;  // after the items and rows of the experts before this one
    for (int g = 0; g < expert / kTotalExperts; ++g) {
      at += total_items[g];
      place += total_rows[g];
    }
    for (int e = expert / kTotalExperts * kTotalExperts; e < expert; ++e) {
      at += items[e];
      place += __popcll(mask[e]);
    }
    Item &item = p.list->item[at];
    item.row[before % kItemRows] = static_cast<uint8_t>(row);
    p.list->weight[place] = weight;
    if (before % kItemRows == 0) {
      const int left = __popcll(mask[expert]) - before;
      item.place = static_cast<uint16_t>(place);
      item.expert = static_cast<uint8_t>(expert);
      item.rows = static_cast<uint8_t>(left < kItemRows ? left : kItemRows);
    }
  }
  if (i == 0) {
    int count = 0;
    for (int g = 0; g < kTotals; ++g) count += total_items[g];
    p.list->count = count;
    p.list->ticket = 0;
  }
}

// An item's rows of a unit (moe_decode_units.cuh): every one selected its expert.
struct ItemRows {
  const Params &p;
  int at;
  Item item;
  int count;

  __device__ __forceinline__ ItemRows(const Shared &s, const Params &params, int index)
      : p(params), at(index), item(s.item[index]), count(item.rows) {}
  __device__ __forceinline__ int token(int i) const { return item.row[i]; }
  __device__ __forceinline__ bool keeps(int) const { return true; }
  __device__ __forceinline__ float weight(int i) const { return __ldcg(&p.list->weight[item.place + i]); }
  __device__ __forceinline__ long long *gate_up() const { return p.gate_up + static_cast<size_t>(item.place) * kGateUpOut; }
  __device__ __forceinline__ float *h() const { return p.h + static_cast<size_t>(item.place) * kInter; }
  __device__ __forceinline__ uint32_t *arrivals() const { return p.list->arrivals[at]; }
  __device__ __forceinline__ uint32_t *ready() const { return &p.list->h_ready[at]; }
  [[maybe_unused]] __device__ __forceinline__ int index() const { return at; }
};

__global__ void __launch_bounds__(kThreads, 2) experts_verify_kernel(Params p) {
  __shared__ Shared s;
  ignis::pdl::wait();
  if (threadIdx.x == 0) {
    s.count = static_cast<int>(__ldcg(&p.list->count));
    s.ticket = static_cast<int>(atomicAdd(&p.list->ticket, 1u));
  }
  constexpr int kWords = sizeof(s.item) / 4;
  for (int i = threadIdx.x; i < kWords; i += kThreads) {
    reinterpret_cast<uint32_t *>(s.item)[i] = __ldcg(reinterpret_cast<const uint32_t *>(p.list->item) + i);
  }
  __syncthreads();
  const int gate_up = s.count * kGuTickets;
  const int all = gate_up + s.count * kDownBlocks;
  int ticket = s.ticket;
  __syncthreads();
  while (ticket < all) {
    // The next ticket is taken now and read after this one's work (moe_decode.cu: still deadlock-free).
    uint32_t next = 0;
    if (threadIdx.x == 0) next = atomicAdd(&p.list->ticket, 1u);
    if (ticket < gate_up) {
      const ItemRows rows(s, p, ticket / kGuTickets);
      const int cb = ticket / kDecodeSplits % (2 * kGateUpBlocks);
      const int split = ticket % kDecodeSplits;
      const ignis_moe_slot slot = load_slot(p.slots, rows.item.expert, IGNIS_MOE_PROJ_GATE_UP);
      dispatch_k2(slot.k2, [&](auto k2) {
        gate_up_unit<decltype(k2)::value, false>(s, rows, p.x, nullptr, ticket, cb, split, slot);
      });
    } else {
      const int d = ticket - gate_up;
      const ItemRows rows(s, p, d / kDownBlocks);
      const ignis_moe_slot slot = load_slot(p.slots, rows.item.expert, IGNIS_MOE_PROJ_DOWN);
      dispatch_k2(slot.k2, [&](auto k2) {
        down_unit<decltype(k2)::value, false>(s, rows, p.acc, nullptr, ticket, d % kDownBlocks, slot);
      });
    }
    __syncthreads();
    if (threadIdx.x == 0) s.ticket = static_cast<int>(next);
    __syncthreads();
    ticket = s.ticket;
    __syncthreads();
  }
}

int32_t experts_verify(const char *op, const void *x, uint32_t tokens, const int32_t *ids, const float *weights,
                       const ignis_moe_slot *slots, const ignis_moe_workspace *workspace, int64_t *acc, void *stream) {
  const ignis_moe_geometry own = IGNIS_MOE_QWEN4_35B_A3B;
  if (x == nullptr || ids == nullptr || weights == nullptr || slots == nullptr || workspace == nullptr ||
      workspace->base == nullptr || acc == nullptr) {
    return fail(std::string(op) + ": NULL pointer");
  }
  if (workspace->geometry.hidden != own.hidden || workspace->geometry.intermediate != own.intermediate ||
      workspace->geometry.experts != own.experts || workspace->geometry.top_k != own.top_k) {
    return fail(std::string(op) + ": the workspace's geometry is not Qwen4-35B-A3B's, the one set it is built for");
  }
  const uint32_t d = workspace->decode_tokens;
  if (tokens == 0 || tokens > kRows || tokens > d * d) {
    return fail(std::string(op) + ": tokens must be 1.." + std::to_string(kRows) +
                " (IGNIS_MOE_VERIFY_MAX_TOKENS) and at most the square of the workspace's decode_tokens");
  }
  DecodeLaunch launch;
  if (require_prepared(op, &launch) != 0) return -1;
  const WorkspaceLayout l = workspace_layout(d, workspace->prefill_tokens);
  if (l.total - l.chunk_hist < sizeof(ItemList)) {
    return fail(std::string(op) + ": the workspace's prefill regions, of " + std::to_string(workspace->prefill_tokens) +
                " tokens, do not hold the call's list");
  }
  char *ws = static_cast<char *>(workspace->base);
  Params p;
  p.x = static_cast<const __nv_bfloat16 *>(x);
  p.ids = ids;
  p.weights = weights;
  p.slots = slots;
  p.list = reinterpret_cast<ItemList *>(ws + l.chunk_hist);
  p.gate_up = reinterpret_cast<long long *>(ws + l.decode_gate_up);
  p.h = reinterpret_cast<float *>(ws + l.decode_h);
  p.acc = reinterpret_cast<long long *>(acc);
  p.tokens = static_cast<int>(tokens);
  const auto st = static_cast<cudaStream_t>(stream);
  cudaError_t err = ignis::pdl::launch(verify_list_kernel, dim3(1), dim3(kSelections), 0, st, true, p);
  if (err == cudaSuccess) {
    err = ignis::pdl::launch(experts_verify_kernel, dim3(static_cast<unsigned>(launch.verify_grid)), dim3(kThreads), 0, st,
                             true, p);
  }
  if (err != cudaSuccess) return fail(std::string(op) + ": " + cudaGetErrorString(err));
  g_launches.fetch_add(1, std::memory_order_relaxed);
  return check_launch(op);
}

}  // namespace

int32_t prepare_verify(int *grid) {
  ignis::launch_plan::DeviceRecord card;
  if (const char *why = ignis::launch_plan::current_device_record(&card)) {
    return fail(std::string("ignis_moe_prepare (verify): ") + why);
  }
  int per_sm = 0;
  const cudaError_t err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, experts_verify_kernel, kThreads, 0);
  if (err != cudaSuccess) return fail(std::string("ignis_moe_prepare (verify): ") + cudaGetErrorString(err));
  *grid = ignis::launch_plan::drawn_work_ctas(card, per_sm);
  if (*grid == 0) return fail("ignis_moe_prepare (verify): the verify kernel fits no CTA on an SM");
  return 0;
}

uint64_t verify_launches() { return g_launches.load(std::memory_order_relaxed); }

}  // namespace ignis_moe::IGNIS_MOE_SET

extern "C" int32_t ignis_moe_experts_verify(const void *x, uint32_t tokens, const int32_t *ids, const float *weights,
                                            const struct ignis_moe_slot *slots,
                                            const struct ignis_moe_workspace *workspace, int64_t *acc, void *stream) {
  return ignis_moe::IGNIS_MOE_SET::experts_verify("ignis_moe_experts_verify", x, tokens, ids, weights, slots, workspace,
                                                  acc, stream);
}

extern "C" uint64_t ignis_moe_verify_launches(void) { return ignis_moe::IGNIS_MOE_SET::verify_launches(); }
