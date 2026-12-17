// PROTOTYPE, throwaway: Qwen4-35B-A3B's NVFP4 routed experts, A16, for 1..64 verify rows in one launch
// after a listing launch. moe_nvfp4_decode.cu's arithmetic and order (a row's bits are that kernel's);
// the work item is an expert with up to eight of the rows that selected it, compacted, where that kernel
// multiplies every distinct expert by every row. A gate/up unit stages its item's rows of x once and
// runs kBlocks of the expert's 32 blocks.
#include "moe_decode_common.cuh"
#include "moe_nvfp4.cuh"
#include "pdl_launch.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace ignis_moe::IGNIS_MOE_SET {
namespace {

using nvfp4::DownRecord;
using nvfp4::GateUpRecord;

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kChunkK = 128;                   // the columns of a lane quad's 64 code bytes of a row
constexpr int kSteps = kChunkK / 16;           // MMA steps a chunk
constexpr int kWarpK = kInter;                 // the columns one warp multiplies in a unit, both kinds
constexpr int kWarpChunks = kWarpK / kChunkK;  // 4
constexpr int kQuarters = kHidden / kWarpK;    // gate/up's columns over its warps of one plane
constexpr int kGuRows = 16;                    // gate rows (and as many up rows) a gate/up unit
constexpr int kGuUnits = kInter / kGuRows;     // 32 an expert
constexpr int kDnRows = 16 * kWarps;           // down rows a down unit
constexpr int kDnUnits = kHidden / kDnRows;    // 16 an expert
static_assert(2 * kQuarters == kWarps, "a gate/up unit's warps are gate and up by the quarters of its columns");
static_assert(kHidden % kChunkK == 0 && kWarpK % kChunkK == 0 && kInter % kGuRows == 0 && kHidden % kDnRows == 0,
              "the units tile both projections");
static_assert(kDecodeMaxTokens == 8, "the call's rows are the eight columns of an m16n8k16 B operand");


constexpr int kWideRows = 64;
constexpr int kSel = kWideRows * kTopK;                   // 512
constexpr int kMaxItems = kExperts + kSel / 8;            // an expert's last item may be short
constexpr int kB = kDecodeMaxTokens;                      // an item's rows
constexpr int kListThreads = 512;
static_assert(kListThreads == kSel && kExperts == 256, "a thread a selection");

struct Item {
  int expert, n;
  int row[kB];
  float w[kB];
};
struct Counters {
  uint32_t ticket, done, items, pad;
  uint32_t h_ready[kMaxItems];
};
struct Scratch {
  Counters c;
  Item item[kMaxItems];
  alignas(256) __nv_bfloat16 h[kMaxItems][kB][kInter];
};

struct Shared {
  int items, ticket;
  Item it;
  uint32_t scales[256];
  uint2 x[kHidden / kChunkK][kSteps][kB][4];
  union {
    uint2 h[kInter / kChunkK][kSteps][kB][4];
    float sums[kWarps][16][kB];
  } u;
};

struct Params {
  const __nv_bfloat16 *x;
  int tokens;
  const int32_t *ids;
  const float *weights;
  const ignis_moe_slot *slots;
  Scratch *scratch;
  long long *acc;
};

// A lane's loads for one unit: its two rows' 16 code bytes of each chunk, the two block scales of
// each (groups 2c and 2c + 1 of the chunk, low byte first), and the record's weight scale.
struct Loads {
  uint4 codes[kWarpChunks][2];
  uint32_t scales[kWarpChunks][2];
  float s_w;
};

// Rows `row` and `row + 8` of an `R` record over the chunks chunk0 + kFrom .. chunk0 + kTo - 1: of each, a
// lane's 16 code bytes and its two block scales, groups 2c and 2c + 1, one 16-bit word. The scales'
// byte is moe_nvfp4.cuh's scale_byte(at, 8 chunk + 2c, R::kColsIn), its row's part taken once and
// its group's, (2 chunk + c / 2) x 512, added per chunk, in 32-bit arithmetic: scale_byte's 64-bit
// one, called here, changes this kernel's code.
template <typename R, int kFrom = 0, int kTo = kWarpChunks>
__device__ __forceinline__ void load_rows(const uint8_t *record, int row, int chunk0, Loads &l) {
  constexpr uint32_t kScaleTilesRow = R::kColsIn / 64;
  const int c = threadIdx.x & 3;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int at = row + 8 * r;
    const uint8_t *codes = record + static_cast<size_t>(at) * (R::kColsIn / 2) + 16 * c;
    const uint8_t *scales = record + R::kScaleOffset + (at / 128) * kScaleTilesRow * 512 + (at % 32) * 16 +
                            ((at % 128) / 32) * 4 + 2 * (c & 1);
#pragma unroll
    for (int ch = kFrom; ch < kTo; ++ch) {
      const int chunk = chunk0 + ch;
      l.codes[ch][r] = __ldg(reinterpret_cast<const uint4 *>(codes + chunk * (kChunkK / 2)));
      l.scales[ch][r] = __ldg(reinterpret_cast<const unsigned short *>(scales + (2 * chunk + (c >> 1)) * 512));
    }
  }
  l.s_w = __ldg(reinterpret_cast<const float *>(record + R::kWeightScaleOffset));
}

__device__ __forceinline__ uint32_t mul_bf16x2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t selectors) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(selectors));
  return d;
}

// The four E2M1 codes in the low 16 bits of `w` as BF16, codes 0 and 1 in `lo`, 2 and 3 in `hi`. The
// magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6 are the BF16 0000, 3F00, 3F80, 3FC0, 4000, 4040, 4080, 40C0:
// a code's low three bits pick its high and its low byte out of eight. A selector's fourth bit
// spreads the picked byte's sign, so over bytes 0x80 a code's sign bit makes 0xFF of 0x80.
__device__ __forceinline__ void codes_bf16(uint32_t w, uint32_t &lo, uint32_t &hi) {
  const uint32_t magnitude = w & 0x7777u;
  const uint32_t high = prmt(0x3F3F3F00u, 0x40404040u, magnitude);
  const uint32_t low = prmt(0xC0800000u, 0xC0804000u, magnitude);
  const uint32_t sign = prmt(0x80808080u, 0x80808080u, w) << 7 & 0x80808080u;
  lo = prmt(low, high | sign, 0x5140u);
  hi = prmt(low, high | sign, 0x7362u);
}

__device__ __forceinline__ uint32_t word_of(const uint4 &v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

// acc += the warp's 16-row tile (rows g and g + 8 of the lane) times the B fragments of the
// chunks `b[0..3]`, in one fixed order.
__device__ __forceinline__ void mma_rows(const Shared &s, const Loads &l, const uint2 (*b)[kSteps][kDecodeMaxTokens][4],
                                         float (&acc)[4]) {
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int c = lane & 3;
#pragma unroll
  for (int ch = 0; ch < kWarpChunks; ++ch) {
    const uint32_t s0[2] = {s.scales[l.scales[ch][0] & 0xFFu], s.scales[l.scales[ch][0] >> 8 & 0xFFu]};
    const uint32_t s1[2] = {s.scales[l.scales[ch][1] & 0xFFu], s.scales[l.scales[ch][1] >> 8 & 0xFFu]};
#pragma unroll
    for (int st = 0; st < kSteps; ++st) {
      const uint32_t w0 = word_of(l.codes[ch][0], st / 2);
      const uint32_t w1 = word_of(l.codes[ch][1], st / 2);
      const int sh = 16 * (st & 1);
      const int grp = st / 4;  // group 2c (steps 0..3) or 2c + 1 (4..7) of the chunk
      uint32_t a[4];
      codes_bf16(w0 >> sh, a[0], a[2]);
      codes_bf16(w1 >> sh, a[1], a[3]);
      a[0] = mul_bf16x2(a[0], s0[grp]);
      a[1] = mul_bf16x2(a[1], s1[grp]);
      a[2] = mul_bf16x2(a[2], s0[grp]);
      a[3] = mul_bf16x2(a[3], s1[grp]);
      const uint2 x = b[ch][st][g][c];
      mma_bf16(acc, a, x.x, x.y);
    }
  }
}

// Eight BF16 of row t from column k0 on, as B fragments: physical columns 32c + 4s .. 32c + 4s + 3
// of chunk C are dst[C][s][t][c].
__device__ __forceinline__ void stage_eight(uint2 (*dst)[kSteps][kDecodeMaxTokens][4], int t, int k0, const uint4 &v) {
  const int chunk = k0 / kChunkK;
  const int c = (k0 % kChunkK) / 32;
  const int st = (k0 % 32) / 4;
  dst[chunk][st][t][c] = make_uint2(v.x, v.y);
  dst[chunk][st + 1][t][c] = make_uint2(v.z, v.w);
}

// The BF16 bits of an E4M3FN byte (0x7F and 0xFF: NaN).
__device__ __forceinline__ uint32_t e4m3_bf16(uint32_t byte) {
  constexpr uint16_t subnormal[8] = {0x0000, 0x3B00, 0x3B80, 0x3BC0, 0x3C00, 0x3C20, 0x3C40, 0x3C60};  // m x 2^-9
  const uint32_t e = byte >> 3 & 15u;
  const uint32_t m = byte & 7u;
  if (e == 15u && m == 7u) return 0x7FC0u;
  return (e == 0u ? subnormal[m] : (e + 120u) << 7 | m << 4) | (byte & 0x80u) << 8;
}


// ---- the list: the experts in their order, each one's rows in theirs, eight an item ------------------

__global__ void __launch_bounds__(kListThreads) nvfp4_wide_list_kernel(Params p) {
  ignis::pdl::launch_dependents();
  __shared__ unsigned long long mask[kExperts];
  __shared__ int units[kExperts], total[16];
  const int i = threadIdx.x;
  if (i < kExperts) mask[i] = 0ull;
  if (i < 16) total[i] = 0;
  ignis::pdl::wait();
  __syncthreads();
  const bool selects = i < p.tokens * kTopK;
  const int row = i / kTopK;
  int e = 0;
  float w = 0.0f;
  if (selects) {
    e = __ldcg(p.ids + i);
    w = __ldcg(p.weights + i);
    check_expert(e);
    atomicOr(&mask[e], 1ull << row);
  }
  __syncthreads();
  if (i < kExperts) {
    units[i] = (__popcll(mask[i]) + kB - 1) / kB;
    if (units[i] != 0) atomicAdd(&total[i / 16], units[i]);
  }
  __syncthreads();
  if (selects) {
    int first = 0;
    for (int g = 0; g < e / 16; ++g) first += total[g];
    for (int j = e & ~15; j < e; ++j) first += units[j];
    const int n = __popcll(mask[e]);
    const int rank = __popcll(mask[e] & ((1ull << row) - 1ull));
    Item &it = p.scratch->item[first + rank / kB];
    it.row[rank % kB] = row;
    it.w[rank % kB] = w;
    if (rank % kB == 0) {
      it.expert = e;
      const int left = n - rank;
      it.n = left < kB ? left : kB;
    }
  }
  if (i == 0) {
    int all = 0;
    for (int g = 0; g < 16; ++g) all += total[g];
    p.scratch->c.items = all;
  }
}

// ---- the products ------------------------------------------------------------------------------------

constexpr int kXPieces = kHidden / 8;
struct XLoads {
  uint4 v[kB];
};
static_assert(kXPieces == kThreads, "a thread a piece of each row");

__device__ __forceinline__ void load_item(Shared &s, const Params &p, int u) {
  const int i = threadIdx.x;
  if (i < static_cast<int>(sizeof(Item) / 4)) {
    reinterpret_cast<uint32_t *>(&s.it)[i] = __ldcg(reinterpret_cast<const uint32_t *>(&p.scratch->item[u]) + i);
  }
}

template <int kBlocks>
__device__ void gate_up_unit(Shared &s, const Params &p, int u, int first_block) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int plane = warp & 1;
  const int quarter = warp >> 1;
  load_item(s, p, u);
  __syncthreads();
  const int n = s.it.n;
  const uint8_t *record = nvfp4::record_of(p.slots, s.it.expert, IGNIS_MOE_PROJ_GATE_UP);
  XLoads x;
#pragma unroll
  for (int t = 0; t < kB; ++t) {
    if (t < n) x.v[t] = __ldg(reinterpret_cast<const uint4 *>(p.x + static_cast<size_t>(s.it.row[t]) * kHidden) + threadIdx.x);
  }
  Loads next;
  load_rows<GateUpRecord>(record, plane * kInter + first_block * kGuRows + (lane >> 2), quarter * kWarpChunks, next);
#pragma unroll
  for (int t = 0; t < kB; ++t) {
    if (t < n) stage_eight(s.x, t, threadIdx.x * 8, x.v[t]);
  }
  const int g = lane >> 2;
  const int c = lane & 3;
  for (int b = 0; b < kBlocks; ++b) {
    const Loads l = next;
    if (b + 1 < kBlocks) {
      load_rows<GateUpRecord>(record, plane * kInter + (first_block + b + 1) * kGuRows + (lane >> 2), quarter * kWarpChunks, next);
    }
    __syncthreads();
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    mma_rows(s, l, s.x + quarter * kWarpChunks, acc);
    s.u.sums[warp][g][2 * c] = acc[0];
    s.u.sums[warp][g][2 * c + 1] = acc[1];
    s.u.sums[warp][g + 8][2 * c] = acc[2];
    s.u.sums[warp][g + 8][2 * c + 1] = acc[3];
    __syncthreads();
    if (threadIdx.x < kGuRows * kB) {
      const int i = threadIdx.x / kB;
      const int t = threadIdx.x % kB;
      if (t < n) {
        float gate = s.u.sums[0][i][t];
        float up = s.u.sums[1][i][t];
#pragma unroll
        for (int q = 1; q < kQuarters; ++q) {
          gate += s.u.sums[2 * q][i][t];
          up += s.u.sums[2 * q + 1][i][t];
        }
        gate *= l.s_w;
        up *= l.s_w;
        p.scratch->h[u][t][(first_block + b) * kGuRows + i] = __float2bfloat16_rn(silu(gate) * up);
      }
    }
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) atomicAdd(&p.scratch->c.h_ready[u], 1u);
}

template <int kBlocks>
__device__ void down_unit(Shared &s, const Params &p, int u, int b) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int row = b * kDnRows + warp * 16 + (lane >> 2);
  load_item(s, p, u);
  __syncthreads();
  const int n = s.it.n;
  Loads l;
  const uint8_t *record = nvfp4::record_of(p.slots, s.it.expert, IGNIS_MOE_PROJ_DOWN);
  load_rows<DownRecord, 0, kWarpChunks / 2>(record, row, 0, l);
  if (threadIdx.x == 0) {
    while (ld_acquire(&p.scratch->c.h_ready[u]) < static_cast<uint32_t>(kGuUnits / kBlocks)) __nanosleep(64);
  }
  __syncthreads();
  constexpr int kPieces = kInter / 8;
  for (int i = threadIdx.x; i < n * kPieces; i += kThreads) {
    const int t = i / kPieces;
    const int k0 = i % kPieces * 8;
    stage_eight(s.u.h, t, k0, __ldcg(reinterpret_cast<const uint4 *>(&p.scratch->h[u][t][k0])));
  }
  load_rows<DownRecord, kWarpChunks / 2, kWarpChunks>(record, row, 0, l);
  __syncthreads();
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  mma_rows(s, l, s.u.h, acc);
  const int c = lane & 3;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int t = 2 * c + j;
    if (t < n) {
      const float wt = s.it.w[t];
      long long *to = p.acc + static_cast<size_t>(s.it.row[t]) * kHidden + row;
      add_fixed(to, wt * (acc[j] * l.s_w));
      add_fixed(to + 8, wt * (acc[2 + j] * l.s_w));
    }
  }
  __syncthreads();
}

template <int kBlocks>
__global__ void __launch_bounds__(kThreads, 2) nvfp4_wide_kernel(Params p) {
  __shared__ Shared s;
  const uint32_t scale = e4m3_bf16(threadIdx.x);
  s.scales[threadIdx.x] = scale | scale << 16;
  if (threadIdx.x == 0) s.ticket = static_cast<int>(atomicAdd(&p.scratch->c.ticket, 1u));
  ignis::pdl::wait();
  if (threadIdx.x == 0) s.items = static_cast<int>(__ldcg(&p.scratch->c.items));
  __syncthreads();
  constexpr int kGu = kGuUnits / kBlocks;
  const int n_items = s.items;
  const int n_gate_up = n_items * kGu;
  const int n_total = n_gate_up + n_items * kDnUnits;
  int ticket = s.ticket;
  __syncthreads();
  while (ticket < n_total) {
    uint32_t next = 0;
    if (threadIdx.x == 0) next = atomicAdd(&p.scratch->c.ticket, 1u);
    if (ticket < n_gate_up) {
      gate_up_unit<kBlocks>(s, p, ticket / kGu, ticket % kGu * kBlocks);
    } else {
      const int d = ticket - n_gate_up;
      down_unit<kBlocks>(s, p, d / kDnUnits, d % kDnUnits);
    }
    if (threadIdx.x == 0) s.ticket = static_cast<int>(next);
    __syncthreads();
    ticket = s.ticket;
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    __threadfence();
    if (atomicAdd(&p.scratch->c.done, 1u) == gridDim.x - 1) {
      for (int u = 0; u < n_items; ++u) p.scratch->c.h_ready[u] = 0;
      p.scratch->c.ticket = 0;
      p.scratch->c.done = 0;
      __threadfence();
    }
  }
}

using WideKernel = void (*)(Params);

}  // namespace
}  // namespace ignis_moe::IGNIS_MOE_SET

extern "C" size_t ignis_moe_proto_wide_scratch(void) { return sizeof(ignis_moe::IGNIS_MOE_SET::Scratch); }

// `blocks`: 2, 4 or 8 gate/up blocks a unit. The scratch is zeroed once before the first call.
extern "C" int32_t ignis_moe_proto_wide(const void *x, uint32_t tokens, const int32_t *ids, const float *weights,
                                        const struct ignis_moe_slot *slots, void *scratch, int64_t *acc, int32_t blocks,
                                        void *stream) {
  using namespace ignis_moe;
  using namespace ignis_moe::IGNIS_MOE_SET;
  Params p{static_cast<const __nv_bfloat16 *>(x), static_cast<int>(tokens), ids, weights, slots,
           static_cast<Scratch *>(scratch), reinterpret_cast<long long *>(acc)};
  const WideKernel kernel = blocks == 1 ? nvfp4_wide_kernel<1> : blocks == 2 ? nvfp4_wide_kernel<2> : blocks == 4 ? nvfp4_wide_kernel<4> : nvfp4_wide_kernel<8>;
  static int grid[9] = {};
  if (grid[blocks] == 0) {
    int device = 0, sms = 0, per_sm = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, kThreads, 0) != cudaSuccess) return -1;
    grid[blocks] = sms * per_sm;
  }
  const auto st = static_cast<cudaStream_t>(stream);
  if (ignis::pdl::launch(nvfp4_wide_list_kernel, dim3(1), dim3(kListThreads), 0, st, true, p) != cudaSuccess) return -1;
  if (ignis::pdl::launch(kernel, dim3(static_cast<unsigned>(grid[blocks])), dim3(kThreads), 0, st, true, p) != cudaSuccess) return -1;
  return check_launch("ignis_moe_proto_wide");
}
