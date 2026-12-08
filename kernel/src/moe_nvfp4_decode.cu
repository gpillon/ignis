// ignis kernel leaf: Qwen4-35B-A3B's routed experts in NVFP4 for 1..8 decode and verify rows, A16,
// on the tensor cores, in ONE launch for all experts -- OURS (kernel/include/ignis_moe.h,
// ignis_moe_nvfp4_experts_decode_mma; GitHub #849, spec #842). Compiled for Qwen4-35B-A3B's set
// alone, in the sm_120a set (kernel/CMakeLists.txt).
//
// A record (docs/formats/flash-next-layout.md §15.1) is a matrix [out rows][in columns]: the
// E2M1 codes row-major, two a byte, the even column in the low nibble; at the next multiple of 256
// the E4M3FN block scales, one per 16 columns of a row, swizzled in 512-byte tiles of 128 rows by 4
// groups; then the FP32 weight divisor and the FP32 weight scale s_w it was made from. Gate/up is
// one plane [2 x 512][2048], gate's rows first; down is [2048][512].
//
// The arithmetic. A weight is e2m1 x e4m3 x s_w, s_w the record's weight scale (the divisor is
// never read: about one scale in seven is the reciprocal of no binary32). The activations are A16:
// x as given (BF16), and h = bf16(silu(gate) x up). A row's product is a sum of its columns in
// FP32 in one fixed order, scaled once by s_w; each expert's output, times its routing weight, is
// added into the fixed-point accumulator as the trellis routes' is (moe_common.cuh).
//
// On the tensor cores: e2m1 x e4m3 has at most six significant bits and lies in [2^-10, 2688], so
// it is exactly a BF16, and a product of it with a BF16 activation is exact in an m16n8k16 BF16
// MMA; only the FP32 accumulation rounds. The weights are the MMA's A operand (16 rows of the
// matrix), the call's rows its B operand (column t is row t of the call), so a row's sums never
// read another row's activations: an MMA output element depends on its own column of B alone.
//
// One lane's share of an MMA's A operand, row r and the logical columns {2c, 2c+1, 2c+8, 2c+9}
// (c = lane % 4), is taken from the physical columns 32c + 4s .. 32c + 4s + 3 of a 128-column chunk
// at step s (0..7): a lane loads 16 contiguous code bytes of its two rows a chunk, and the B operand
// follows the same permutation, staged in shared memory once a CTA (x) or once a down unit (h). The
// permutation is the same at every width, so a row's sums have one order.
//
// The launch is a persistent grid that takes work units by ticket (moe_decode.cu's scheme: the
// next ticket fetched one unit ahead, every gate/up ticket before every down ticket, so a down
// unit waits only on gate/up units held by running CTAs, which wait on nothing). Each unit is eight
// warps, each multiplying one 16-row tile over 512 columns in 32 MMA steps, all of its code and
// scale loads issued first:
//
//   gate/up unit (expert u, block b in 0..31)
//       gate rows 16b .. 16b + 15 (warps 0, 2, 4, 6) and up's (warps 1, 3, 5, 7), each warp one
//       quarter of the 2048 columns; the quarters' sums are added in shared memory in their order,
//       scaled by s_w, and SwiGLU gives entries 16b .. 16b + 15 of h for every row of the call
//       (BF16, into the workspace), then h_ready[u] is bumped.
//   down unit (expert u, block b in 0..15)
//       rows 128b .. 128b + 127, one 16-row tile a warp over h's 512 entries: the weights are
//       loaded before the unit waits for h_ready[u] == 32; each output, times s_w and the routing
//       weight of a row that selected u, goes into the accumulator.
//
// A row's result is therefore the same bits at every width 1..8 and at every position in its call,
// and run to run, whatever the CTAs and the order they finish in: its sums are one MMA chain and
// one fixed fp32 sum of the four quarters, and the experts meet only in the integer accumulator
// (test_moe_nvfp4_decode). The last CTA out resets the counters, so the launch replays from a CUDA
// graph. Records are read with plain loads through the slot table; a selected slot whose record is
// NULL or whose tag is not IGNIS_MOE_SLOT_NVFP4 traps.

#include "moe_decode_common.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace ignis_moe::IGNIS_MOE_SET {
namespace {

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

// A record of `rows` x `cols`: where its planes are.
template <int kRows, int kCols> struct Plane {
  static constexpr uint32_t kCodeRow = kCols / 2;
  static constexpr uint32_t kScales = (static_cast<uint32_t>(kRows) * kCodeRow + 255u) / 256u * 256u;
  static constexpr uint32_t kScale = kScales + static_cast<uint32_t>(kRows) * (kCols / 16) + 4u;  // s_w
  static constexpr uint32_t kScaleTilesRow = kCols / 64;
  static_assert(kRows % 128 == 0 && kCols % 128 == 0, "whole scale tiles and chunks");
};
using GateUp = Plane<2 * kInter, kHidden>;
using Down = Plane<kHidden, kInter>;

struct Shared {
  int n_unique;
  int ticket;
  int unique_id[kDecodeMaxUnique];
  uint32_t unique_sel[kDecodeMaxUnique];
  float unique_w[kDecodeMaxUnique][kDecodeMaxTokens];
  int slot_of[kDecodeMaxTokens * kTopK];
  int first[kDecodeMaxTokens * kTopK];
  uint32_t codes[256];   // a code byte's two E2M1 values as BF16x2, the even column low
  uint32_t scales[256];  // an E4M3FN block scale as BF16x2, both halves
  uint2 x[kHidden / kChunkK][kSteps][kDecodeMaxTokens][4];  // the call's x as B fragments
  union {
    uint2 h[kInter / kChunkK][kSteps][kDecodeMaxTokens][4];  // a down unit's h as B fragments
    float sums[kWarps][16][kDecodeMaxTokens];                // a gate/up unit's warp sums
  } u;
};

struct Params {
  const __nv_bfloat16 *x;
  int tokens;
  const int32_t *ids;
  const float *weights;
  const ignis_moe_slot *slots;
  DecodeCounters *counters;
  int cap;                // the workspace's decode tokens: h's row stride
  __nv_bfloat16 *h;       // BF16 [unique][cap][512], in the workspace's decode_h region
  long long *acc;
};

// A lane's loads for one unit: its two rows' 16 code bytes of each chunk, the two block scales of
// each (groups 2c and 2c + 1 of the chunk, low byte first), and the record's weight scale.
struct Loads {
  uint4 codes[kWarpChunks][2];
  uint32_t scales[kWarpChunks][2];
  float s_w;
};

// The slot of (expert, projection), trapped unless it holds an NVFP4 record.
__device__ __forceinline__ const uint8_t *nvfp4_record(const ignis_moe_slot *slots, int expert, int projection) {
  check_expert(expert);
  const ignis_moe_slot s = slots[expert * 2 + projection];
  if (s.record == nullptr || s.k2 != IGNIS_MOE_SLOT_NVFP4) { __trap(); }
  return static_cast<const uint8_t *>(s.record);
}

// Rows `row` and `row + 8` of a `P` record over the chunks chunk0 .. chunk0 + 3.
template <typename P>
__device__ __forceinline__ void load_rows(const uint8_t *record, int row, int chunk0, Loads &l) {
  const int c = threadIdx.x & 3;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int at = row + 8 * r;
    const uint8_t *codes = record + static_cast<size_t>(at) * P::kCodeRow + 16 * c;
    const uint8_t *scales = record + P::kScales + (at / 128) * P::kScaleTilesRow * 512 + (at % 32) * 16 +
                            ((at % 128) / 32) * 4 + 2 * (c & 1);
#pragma unroll
    for (int ch = 0; ch < kWarpChunks; ++ch) {
      const int chunk = chunk0 + ch;
      l.codes[ch][r] = __ldg(reinterpret_cast<const uint4 *>(codes + chunk * (kChunkK / 2)));
      l.scales[ch][r] = __ldg(reinterpret_cast<const unsigned short *>(scales + (2 * chunk + (c >> 1)) * 512));
    }
  }
  l.s_w = __ldg(reinterpret_cast<const float *>(record + P::kScale));
}

__device__ __forceinline__ uint32_t mul_bf16x2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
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
      a[0] = mul_bf16x2(s.codes[w0 >> sh & 0xFFu], s0[grp]);
      a[1] = mul_bf16x2(s.codes[w1 >> sh & 0xFFu], s1[grp]);
      a[2] = mul_bf16x2(s.codes[w0 >> (sh + 8) & 0xFFu], s0[grp]);
      a[3] = mul_bf16x2(s.codes[w1 >> (sh + 8) & 0xFFu], s1[grp]);
      const uint2 x = b[ch][st][g][c];
      mma_bf16(acc, a, x.x, x.y);
    }
  }
}

// `rows` rows of `width` BF16 at `src` (row stride `stride`) into B fragments: physical columns
// 32c + 4s .. 32c + 4s + 3 of chunk C go to dst[C][s][row][c]. `coherent` reads through the L2
// (h, written by this launch); else through the read-only path (x).
template <int kWidth>
__device__ void stage_rows(uint2 (*dst)[kSteps][kDecodeMaxTokens][4], const __nv_bfloat16 *src, int rows, int stride,
                           bool coherent) {
  constexpr int pieces = kWidth / 8;
  for (int i = threadIdx.x; i < rows * pieces; i += blockDim.x) {
    const int t = i / pieces;
    const int k0 = (i % pieces) * 8;
    const uint4 *at = reinterpret_cast<const uint4 *>(src + static_cast<size_t>(t) * stride + k0);
    const uint4 v = coherent ? __ldcg(at) : __ldg(at);
    const int chunk = k0 / kChunkK;
    const int c = (k0 % kChunkK) / 32;
    const int st = (k0 % 32) / 4;
    dst[chunk][st][t][c] = make_uint2(v.x, v.y);
    dst[chunk][st + 1][t][c] = make_uint2(v.z, v.w);
  }
}

__device__ void gate_up_unit(Shared &s, const Params &p, int u, int b, bool &x_staged) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int plane = warp & 1;
  const int quarter = warp >> 1;
  Loads l;
  const uint8_t *record = nvfp4_record(p.slots, s.unique_id[u], IGNIS_MOE_PROJ_GATE_UP);
  load_rows<GateUp>(record, plane * kInter + b * kGuRows + (lane >> 2), quarter * kWarpChunks, l);
  if (!x_staged) {
    stage_rows<kHidden>(s.x, p.x, p.tokens, kHidden, false);
    x_staged = true;
    __syncthreads();
  }
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  mma_rows(s, l, s.x + quarter * kWarpChunks, acc);
  const int g = lane >> 2;
  const int c = lane & 3;
  s.u.sums[warp][g][2 * c] = acc[0];
  s.u.sums[warp][g][2 * c + 1] = acc[1];
  s.u.sums[warp][g + 8][2 * c] = acc[2];
  s.u.sums[warp][g + 8][2 * c + 1] = acc[3];
  __syncthreads();
  if (threadIdx.x < kGuRows * kDecodeMaxTokens) {
    const int i = threadIdx.x / kDecodeMaxTokens;
    const int t = threadIdx.x % kDecodeMaxTokens;
    if (t < p.tokens) {
      float gate = s.u.sums[0][i][t];
      float up = s.u.sums[1][i][t];
#pragma unroll
      for (int q = 1; q < kQuarters; ++q) {
        gate += s.u.sums[2 * q][i][t];
        up += s.u.sums[2 * q + 1][i][t];
      }
      gate *= l.s_w;
      up *= l.s_w;
      p.h[(static_cast<size_t>(u) * p.cap + t) * kInter + b * kGuRows + i] = __float2bfloat16_rn(silu(gate) * up);
    }
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) atomicAdd(&p.counters->h_ready[u], 1u);
}

__device__ void down_unit(Shared &s, const Params &p, int u, int b) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int row = b * kDnRows + warp * 16 + (lane >> 2);
  Loads l;
  // The weights do not depend on h: their loads are in flight while the unit waits for it.
  load_rows<Down>(nvfp4_record(p.slots, s.unique_id[u], IGNIS_MOE_PROJ_DOWN), row, 0, l);
  if (threadIdx.x == 0) {
    while (ld_acquire(&p.counters->h_ready[u]) < static_cast<uint32_t>(kGuUnits)) __nanosleep(64);
  }
  __syncthreads();
  stage_rows<kInter>(s.u.h, p.h + static_cast<size_t>(u) * p.cap * kInter, p.tokens, kInter, true);
  __syncthreads();
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  mma_rows(s, l, s.u.h, acc);
  const uint32_t sel = s.unique_sel[u];
  const int c = lane & 3;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int t = 2 * c + j;
    if (t < p.tokens && (sel >> t & 1u)) {
      const float wt = s.unique_w[u][t];
      add_fixed(p.acc + static_cast<size_t>(t) * kHidden + row, wt * (acc[j] * l.s_w));
      add_fixed(p.acc + static_cast<size_t>(t) * kHidden + row + 8, wt * (acc[2 + j] * l.s_w));
    }
  }
  __syncthreads();  // every warp is done reading s.u.h before the next unit stages its own
}

// The BF16 bits of an E2M1 code (bit 3 the sign) and of an E4M3FN byte (0x7F and 0xFF: NaN).
__device__ uint32_t e2m1_bf16(uint32_t code) {
  constexpr uint16_t magnitude[8] = {0x0000, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040, 0x4080, 0x40C0};
  return magnitude[code & 7u] | (code & 8u) << 12;
}

__device__ uint32_t e4m3_bf16(uint32_t byte) {
  const uint32_t e = byte >> 3 & 15u;
  const uint32_t m = byte & 7u;
  if (e == 15u && m == 7u) return 0x7FC0u;
  const float v = e == 0 ? ldexpf(static_cast<float>(m), -9) : ldexpf(static_cast<float>(8u + m), static_cast<int>(e) - 10);
  return __bfloat16_as_ushort(__float2bfloat16_rn(byte & 0x80u ? -v : v));
}

__global__ void __launch_bounds__(kThreads, 2) nvfp4_decode_kernel(Params p) {
  __shared__ Shared s;
  for (int i = threadIdx.x; i < 256; i += blockDim.x) {
    s.codes[i] = e2m1_bf16(static_cast<uint32_t>(i) & 15u) | e2m1_bf16(static_cast<uint32_t>(i) >> 4) << 16;
    const uint32_t scale = e4m3_bf16(static_cast<uint32_t>(i));
    s.scales[i] = scale | scale << 16;
  }
  build_unique(s, p.ids, p.weights, p.tokens);
  const int n_unique = s.n_unique;
  const int n_gate_up = n_unique * kGuUnits;
  const int n_total = n_gate_up + n_unique * kDnUnits;
  if (threadIdx.x == 0) s.ticket = static_cast<int>(atomicAdd(&p.counters->ticket, 1u));
  __syncthreads();
  int ticket = s.ticket;
  __syncthreads();
  bool x_staged = false;
  while (ticket < n_total) {
    // The next ticket is taken now and read after this unit (moe_decode.cu: still deadlock-free).
    uint32_t next = 0;
    if (threadIdx.x == 0) next = atomicAdd(&p.counters->ticket, 1u);
    if (ticket < n_gate_up) {
      gate_up_unit(s, p, ticket / kGuUnits, ticket % kGuUnits, x_staged);
    } else {
      const int d = ticket - n_gate_up;
      down_unit(s, p, d / kDnUnits, d % kDnUnits);
    }
    if (threadIdx.x == 0) s.ticket = static_cast<int>(next);
    __syncthreads();
    ticket = s.ticket;
    __syncthreads();
  }
  // The last CTA out leaves the counters as it found them, so the launch replays.
  if (threadIdx.x == 0) {
    __threadfence();
    if (atomicAdd(&p.counters->done, 1u) == gridDim.x - 1) {
      for (int u = 0; u < n_unique; ++u) p.counters->h_ready[u] = 0;
      p.counters->ticket = 0;
      p.counters->done = 0;
      __threadfence();
    }
  }
}

}  // namespace

int32_t prepare_nvfp4_decode(int *grid) {
  int device = 0, sms = 0, per_sm = 0;
  cudaError_t err = cudaGetDevice(&device);
  if (err == cudaSuccess) err = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  if (err == cudaSuccess) err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, nvfp4_decode_kernel, kThreads, 0);
  if (err != cudaSuccess) return fail(std::string("ignis_moe_prepare (NVFP4 decode): ") + cudaGetErrorString(err));
  if (per_sm <= 0) return fail("ignis_moe_prepare (NVFP4 decode): the kernel fits no CTA on an SM");
  *grid = sms * per_sm;
  return 0;
}

int32_t nvfp4_experts_decode(const char *op, const void *x, uint32_t tokens, const int32_t *ids, const float *weights,
                             const ignis_moe_slot *slots, const ignis_moe_workspace *workspace, int64_t *acc,
                             void *stream) {
  if (workspace == nullptr || workspace->base == nullptr) return fail(std::string(op) + ": workspace is NULL");
  const ignis_moe_geometry &g = workspace->geometry;
  if (g.hidden != kGeometry.hidden || g.experts != kGeometry.experts || g.top_k != kGeometry.top_k ||
      g.intermediate != kGeometry.intermediate) {
    return fail(std::string(op) + ": the NVFP4 experts run on " IGNIS_MOE_SET_NAME "'s geometry (hidden " +
                std::to_string(kHidden) + ", experts " + std::to_string(kExperts) + ", top_k " + std::to_string(kTopK) +
                ", intermediate " + std::to_string(kInter) + "), not on the workspace's");
  }
  if (workspace->decode_tokens == 0 || workspace->decode_tokens > IGNIS_MOE_DECODE_MAX_TOKENS) {
    return fail(std::string(op) + ": workspace decode_tokens must be 1.." + std::to_string(IGNIS_MOE_DECODE_MAX_TOKENS));
  }
  if (x == nullptr || ids == nullptr || weights == nullptr || slots == nullptr || acc == nullptr) {
    return fail(std::string(op) + ": NULL pointer");
  }
  if (tokens == 0 || tokens > workspace->decode_tokens) {
    return fail(std::string(op) + ": tokens must be 1.." + std::to_string(workspace->decode_tokens) +
                " (the workspace's decode_tokens)");
  }
  if ((reinterpret_cast<uintptr_t>(x) & 15) != 0) return fail(std::string(op) + ": x must be 16-byte aligned");
  DecodeLaunch launch;
  if (require_prepared(op, &launch) != 0) return -1;
  if (launch.nvfp4_grid == 0) {
    return fail(std::string(op) + ": this device runs no NVFP4 decode kernel (it is built for the sm_120a set alone)");
  }
  const WorkspaceLayout l = workspace_layout(workspace->decode_tokens, workspace->prefill_tokens);
  char *ws = static_cast<char *>(workspace->base);
  Params p;
  p.x = static_cast<const __nv_bfloat16 *>(x);
  p.tokens = static_cast<int>(tokens);
  p.ids = ids;
  p.weights = weights;
  p.slots = slots;
  p.counters = reinterpret_cast<DecodeCounters *>(ws + l.decode_counters);
  p.cap = static_cast<int>(workspace->decode_tokens);
  p.h = reinterpret_cast<__nv_bfloat16 *>(ws + l.decode_h);
  p.acc = reinterpret_cast<long long *>(acc);
  nvfp4_decode_kernel<<<launch.nvfp4_grid, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(p);
  return check_launch(op);
}

}  // namespace ignis_moe::IGNIS_MOE_SET

extern "C" int32_t ignis_moe_nvfp4_experts_decode_mma(const void *x, uint32_t tokens, const int32_t *ids,
                                                      const float *weights, const struct ignis_moe_slot *slots,
                                                      const struct ignis_moe_workspace *workspace, int64_t *acc,
                                                      void *stream) {
  return ignis_moe::IGNIS_MOE_SET::nvfp4_experts_decode("ignis_moe_nvfp4_experts_decode_mma", x, tokens, ids, weights,
                                                        slots, workspace, acc, stream);
}
