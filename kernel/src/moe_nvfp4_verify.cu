// ignis kernel leaf: Qwen4-35B-A3B's routed experts in NVFP4 for a verify call past 8 rows, A16, on
// the tensor cores, every row in one launch after one that lists the work -- OURS
// (kernel/include/ignis_moe.h, ignis_moe_nvfp4_experts_verify_mma; GitHub #983). Compiled for
// Qwen4-35B-A3B's set alone, in the sm_120a set (kernel/CMakeLists.txt).
//
// moe_nvfp4_decode.cu multiplies every distinct expert by every row of its call, up to 8: a call of 32
// rows took four of its launches, which read an expert again for each launch that selects it and
// multiply it by rows that did not. Here the work is an *item*: an expert and up to eight of the rows
// that selected it, the eight columns of an MMA's B operand. Eight lanes of 4 columns select about 112
// distinct experts a layer, a row each or two.
//
//   the list    one CTA, a thread a selection: the mask of rows that selected each expert, then the
//               items, the experts in id order and an expert's rows in theirs, eight an item.
//   the items   moe_nvfp4_decode.cu's persistent grid of tickets, every gate/up ticket before every down
//               ticket. A gate/up ticket stages its item's rows of x once and runs kBlocks of the
//               expert's 32 blocks; a down ticket is that kernel's, over the item's h.
//
// The arithmetic, the units and the order of every sum are moe_nvfp4_decode.cu's (moe_nvfp4_rows.cuh):
// an MMA output element depends on its own column of B alone, and the experts meet only in the integer
// accumulator, so a row has the bits that kernel gives it, at any width and any position
// (test_moe_nvfp4_decode).
//
// Both launches are programmatic dependents: the items' CTAs start beside the list, fill their scale
// table, and wait for it, as the list waits for the selection; each reads what the launches before wrote
// only past its own wait. The list writes every counter the items read, so the workspace's bytes hold no
// state between calls, and the launches replay from a CUDA graph.
#include "moe_nvfp4_rows.cuh"
#include "moe_workspace.cuh"
#include "pdl_launch.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace ignis_moe::IGNIS_MOE_SET {
namespace {

constexpr int kRows = IGNIS_MOE_NVFP4_VERIFY_MAX_TOKENS;
constexpr int kItemRows = kDecodeMaxTokens;
constexpr int kSelections = kRows * kTopK;
// An expert n rows selected makes ceil(n / 8) items, at most 7/8 + n/8; over every expert and selection.
constexpr int kMaxItems = (7 * kExperts + kSelections) / 8;
constexpr int kBlocks = 4;                    // gate/up blocks a ticket
constexpr int kGuTickets = kGuUnits / kBlocks;  // an item's
constexpr int kListThreads = kSelections;
constexpr int kTotals = 16;                   // the partial counts the list's places are summed from
constexpr int kTotalExperts = kExperts / kTotals;
static_assert(kRows <= 64, "a row is a bit of an expert's mask");
static_assert(kListThreads >= kExperts && kListThreads <= 1024, "a thread a selection, and one an expert");
static_assert(kHidden / 8 == kThreads, "a thread a piece of each of an item's rows");

struct Item {
  int expert;
  int rows;
  int row[kItemRows];
  float weight[kItemRows];
};

// In the workspace's prefill regions, which no verify round reads and no prompt chunk expects anything of.
struct ItemList {
  uint32_t ticket;
  uint32_t count;
  uint32_t h_ready[kMaxItems];
  Item item[kMaxItems];
  alignas(256) __nv_bfloat16 h[kMaxItems][kItemRows][kInter];
};

struct Shared {
  int count;
  int ticket;
  Item item;
  uint32_t scales[256];  // an E4M3FN block scale as BF16x2, both halves
  uint2 x[kHidden / kChunkK][kSteps][kItemRows][4];  // the item's rows of x as B fragments
  union {
    uint2 h[kInter / kChunkK][kSteps][kItemRows][4];
    float sums[kWarps][16][kItemRows];
  } u;
};

struct Params {
  const __nv_bfloat16 *x;
  const int32_t *ids;
  const float *weights;
  const ignis_moe_slot *slots;
  ItemList *list;
  long long *acc;
  int tokens;
  int unused = 0;  // padding, written: every byte of a captured node is the call's
};

__global__ void __launch_bounds__(kListThreads) nvfp4_verify_list_kernel(Params p) {
  __shared__ unsigned long long mask[kExperts];  // the rows that selected an expert
  __shared__ int items[kExperts];
  __shared__ int total[kTotals];
  ignis::pdl::launch_dependents();
  const int i = threadIdx.x;
  if (i < kExperts) mask[i] = 0ull;
  if (i < kTotals) total[i] = 0;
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
    items[i] = (__popcll(mask[i]) + kItemRows - 1) / kItemRows;
    if (items[i] != 0) atomicAdd(&total[i / kTotalExperts], items[i]);
  }
  static_assert(kMaxItems <= kListThreads, "a thread resets an item's count");
  if (i < kMaxItems) p.list->h_ready[i] = 0;
  __syncthreads();
  if (selects) {
    int first = 0;  // the items of the experts before this one
    for (int g = 0; g < expert / kTotalExperts; ++g) first += total[g];
    for (int e = expert / kTotalExperts * kTotalExperts; e < expert; ++e) first += items[e];
    const int before = __popcll(mask[expert] & ((1ull << row) - 1ull));
    Item &item = p.list->item[first + before / kItemRows];
    const int at = before % kItemRows;
    item.row[at] = row;
    item.weight[at] = weight;
    if (at == 0) {
      const int left = __popcll(mask[expert]) - before;
      item.expert = expert;
      item.rows = left < kItemRows ? left : kItemRows;
    }
  }
  if (i == 0) {
    int count = 0;
    for (int g = 0; g < kTotals; ++g) count += total[g];
    p.list->count = count;
    p.list->ticket = 0;
  }
}

// The item's words into shared memory; the caller's next barrier comes before the first read of them.
__device__ __forceinline__ void load_item(Shared &s, const Params &p, int at) {
  constexpr int kWords = sizeof(Item) / 4;
  static_assert(kWords <= kThreads, "a thread a word");
  const int i = threadIdx.x;
  if (i < kWords) {
    reinterpret_cast<uint32_t *>(&s.item)[i] = __ldcg(reinterpret_cast<const uint32_t *>(&p.list->item[at]) + i);
  }
}

__device__ void gate_up_units(Shared &s, const Params &p, int at, int first_block) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int plane = warp & 1;
  const int quarter = warp >> 1;
  const int g = lane >> 2;
  const int c = lane & 3;
  load_item(s, p, at);
  __syncthreads();
  const int rows = s.item.rows;
  const uint8_t *record = nvfp4::record_of(p.slots, s.item.expert, IGNIS_MOE_PROJ_GATE_UP);
  uint4 x[kItemRows];  // coherent loads: a launch before this one, perhaps still running at its start, writes it
#pragma unroll
  for (int t = 0; t < kItemRows; ++t) {
    if (t < rows) x[t] = reinterpret_cast<const uint4 *>(p.x + static_cast<size_t>(s.item.row[t]) * kHidden)[threadIdx.x];
  }
  // A block's weights are asked for while the one before it multiplies.
  Loads next;
  load_rows<GateUpRecord>(record, plane * kInter + first_block * kGuRows + g, quarter * kWarpChunks, next);
#pragma unroll
  for (int t = 0; t < kItemRows; ++t) {
    if (t < rows) stage_eight(s.x, t, threadIdx.x * 8, x[t]);
  }
  for (int b = 0; b < kBlocks; ++b) {
    const Loads l = next;
    if (b + 1 < kBlocks) {
      load_rows<GateUpRecord>(record, plane * kInter + (first_block + b + 1) * kGuRows + g, quarter * kWarpChunks, next);
    }
    __syncthreads();
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    mma_rows(s, l, s.x + quarter * kWarpChunks, acc);
    s.u.sums[warp][g][2 * c] = acc[0];
    s.u.sums[warp][g][2 * c + 1] = acc[1];
    s.u.sums[warp][g + 8][2 * c] = acc[2];
    s.u.sums[warp][g + 8][2 * c + 1] = acc[3];
    __syncthreads();
    if (threadIdx.x < kGuRows * kItemRows) {
      const int i = threadIdx.x / kItemRows;
      const int t = threadIdx.x % kItemRows;
      if (t < rows) {
        float gate = s.u.sums[0][i][t];
        float up = s.u.sums[1][i][t];
#pragma unroll
        for (int q = 1; q < kQuarters; ++q) {
          gate += s.u.sums[2 * q][i][t];
          up += s.u.sums[2 * q + 1][i][t];
        }
        gate *= l.s_w;
        up *= l.s_w;
        p.list->h[at][t][(first_block + b) * kGuRows + i] = __float2bfloat16_rn(silu(gate) * up);
      }
    }
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) atomicAdd(&p.list->h_ready[at], 1u);
}

__device__ void down_unit(Shared &s, const Params &p, int at, int b) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int out = b * kDnRows + warp * 16 + (lane >> 2);
  load_item(s, p, at);
  __syncthreads();
  const int rows = s.item.rows;
  // moe_nvfp4_decode.cu's down unit: half of the weights before the wait for h, half after.
  Loads l;
  const uint8_t *record = nvfp4::record_of(p.slots, s.item.expert, IGNIS_MOE_PROJ_DOWN);
  load_rows<DownRecord, 0, kWarpChunks / 2>(record, out, 0, l);
  if (threadIdx.x == 0) {
    while (ld_acquire(&p.list->h_ready[at]) < static_cast<uint32_t>(kGuTickets)) __nanosleep(64);
  }
  __syncthreads();
  constexpr int kPieces = kInter / 8;
  for (int i = threadIdx.x; i < rows * kPieces; i += kThreads) {
    const int t = i / kPieces;
    const int k0 = i % kPieces * 8;
    stage_eight(s.u.h, t, k0, __ldcg(reinterpret_cast<const uint4 *>(&p.list->h[at][t][k0])));
  }
  load_rows<DownRecord, kWarpChunks / 2, kWarpChunks>(record, out, 0, l);
  __syncthreads();
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  mma_rows(s, l, s.u.h, acc);
  const int c = lane & 3;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int t = 2 * c + j;
    if (t < rows) {
      const float weight = s.item.weight[t];
      long long *to = p.acc + static_cast<size_t>(s.item.row[t]) * kHidden + out;
      add_fixed(to, weight * (acc[j] * l.s_w));
      add_fixed(to + 8, weight * (acc[2 + j] * l.s_w));
    }
  }
  __syncthreads();  // every warp is done reading s.u.h before the next unit stages its own
}

__global__ void __launch_bounds__(kThreads, 2) nvfp4_verify_kernel(Params p) {
  __shared__ Shared s;
  static_assert(kThreads == 256, "a thread an E4M3 byte");
  const uint32_t scale = e4m3_bf16(threadIdx.x);
  s.scales[threadIdx.x] = scale | scale << 16;
  ignis::pdl::wait();
  if (threadIdx.x == 0) {
    s.count = static_cast<int>(__ldcg(&p.list->count));
    s.ticket = static_cast<int>(atomicAdd(&p.list->ticket, 1u));
  }
  __syncthreads();
  const int gate_up = s.count * kGuTickets;
  const int all = gate_up + s.count * kDnUnits;
  int ticket = s.ticket;
  __syncthreads();
  while (ticket < all) {
    // The next ticket is taken now and read after this one's work (moe_decode.cu: still deadlock-free).
    uint32_t next = 0;
    if (threadIdx.x == 0) next = atomicAdd(&p.list->ticket, 1u);
    if (ticket < gate_up) {
      gate_up_units(s, p, ticket / kGuTickets, ticket % kGuTickets * kBlocks);
    } else {
      const int d = ticket - gate_up;
      down_unit(s, p, d / kDnUnits, d % kDnUnits);
    }
    if (threadIdx.x == 0) s.ticket = static_cast<int>(next);
    __syncthreads();
    ticket = s.ticket;
    __syncthreads();
  }
}

}  // namespace

void prepare_nvfp4_verify(int *grid) {
  *grid = persistent_grid(nvfp4_verify_kernel);
}

int32_t nvfp4_experts_verify(const char *op, const void *x, uint32_t tokens, const int32_t *ids, const float *weights,
                             const ignis_moe_slot *slots, const ignis_moe_workspace *workspace, int64_t *acc,
                             void *stream) {
  if (check_nvfp4_workspace(op, workspace) != 0) return -1;
  if (check_nvfp4_args(op, x, ids, weights, slots, acc, tokens, kRows, "IGNIS_MOE_NVFP4_VERIFY_MAX_TOKENS") != 0) return -1;
  if ((reinterpret_cast<uintptr_t>(x) & 15) != 0) return fail(std::string(op) + ": x must be 16-byte aligned");
  DecodeLaunch launch;
  if (require_prepared(op, &launch) != 0) return -1;
  if (launch.nvfp4_verify_grid == 0) {
    return fail(std::string(op) + ": this device runs no NVFP4 verify kernel (it is built for the sm_120a set alone)");
  }
  const WorkspaceLayout l = workspace_layout(workspace->decode_tokens, workspace->prefill_tokens);
  if (l.total - l.chunk_hist < sizeof(ItemList)) {
    return fail(std::string(op) + ": the workspace's prefill regions, of " + std::to_string(workspace->prefill_tokens) +
                " tokens, do not hold the call's list");
  }
  Params p;
  p.x = static_cast<const __nv_bfloat16 *>(x);
  p.ids = ids;
  p.weights = weights;
  p.slots = slots;
  p.list = reinterpret_cast<ItemList *>(static_cast<char *>(workspace->base) + l.chunk_hist);
  p.acc = reinterpret_cast<long long *>(acc);
  p.tokens = static_cast<int>(tokens);
  const auto st = static_cast<cudaStream_t>(stream);
  cudaError_t err = ignis::pdl::launch(nvfp4_verify_list_kernel, dim3(1), dim3(kListThreads), 0, st, true, p);
  if (err == cudaSuccess) {
    err = ignis::pdl::launch(nvfp4_verify_kernel, dim3(static_cast<unsigned>(launch.nvfp4_verify_grid)), dim3(kThreads), 0, st,
                             true, p);
  }
  if (err != cudaSuccess) return fail(std::string(op) + ": " + cudaGetErrorString(err));
  return check_launch(op);
}

}  // namespace ignis_moe::IGNIS_MOE_SET

extern "C" int32_t ignis_moe_nvfp4_experts_verify_mma(const void *x, uint32_t tokens, const int32_t *ids,
                                                      const float *weights, const struct ignis_moe_slot *slots,
                                                      const struct ignis_moe_workspace *workspace, int64_t *acc,
                                                      void *stream) {
  return ignis_moe::IGNIS_MOE_SET::nvfp4_experts_verify("ignis_moe_nvfp4_experts_verify_mma", x, tokens, ids, weights,
                                                        slots, workspace, acc, stream);
}
