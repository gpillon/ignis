// ignis kernel leaf: a Qwen4-35B-A3B verify call's hyper-connection mix of 1 to 64 rows on the BF16 tensor
// cores -- OURS (hc_verify.h; GitHub #986). On every card, as fp8_linear_verify.cu.
//
// The decode route takes a call past 8 rows in launches of 8, each reading the mix's 4 MB of FP8 weights
// again, and a call within them a row at a time on the scalar cores (GitHub #987: slower than this route on a
// card of compute capability 8.x, whose loads name it from 2 rows).
// Here every row of the call takes each product in one launch, in fp8_linear_verify.cu's steps: a lane quad's
// codes widened to BF16 in registers once for a warp's 16 rows, the activations read from the L1. After
// hc.cu's norm (its normed rows and inject partials), two launches, each a programmatic dependent of the one
// before it:
//
//   down  a CTA is 16 of mix_down's 256 outputs by 16 rows, each of its 8 warps an eighth of the 8,192
//         columns (half a stream); the warps' sums meet in shared memory in warp order, then the
//         activation.
//   up    a warp is 4 of x's columns in every stream (16 of mix_up's rows) by 16 rows, then the stream
//         reduce; the CTA past the products writes the injection weights.
//
// A launch asks for its codes and scales before it waits; what an earlier launch writes (normed,
// inject_part, act) it reads after the wait, with coherent loads through pointers that are not __restrict__
// (ptxas may move a non-coherent load above the wait).
//
// The module's rounding points are hc.cu's, and the injection weights hc.cu's bit for bit (inject_weight on
// the norm's partials); the products' fp32 sums are in an order of their own: not the decode route's bits
// (ADR 0056). A row's outputs depend on its own normed row alone, summed in the same order wherever it sits,
// so a row's bits are the same in any call of 1 to 64 rows (test_flash_next_hc.cu). The down grid is fixed by
// the matrix and the rows: its warps' split of the columns is the order of its sums. The up launch's warps
// a CTA follow the card (launch_plan.h's verify_shape), which moves no sum.
#include "hc_verify.h"

#include "../launch_plan.h"
#include "../pdl_launch.cuh"
#include "ignis_fp8_linear.h"

#include <atomic>

namespace ignis::flash_next::hc_verify {
namespace {

constexpr int32_t kWidth = kStreams * kHidden;
constexpr int kTokens = launch_plan::kVerifyWarpTokens;  // a warp's rows
constexpr int kTiles = kTokens / 8;                       // its MMAs' B operands
constexpr int kChunk = 64;                                // the columns of a lane quad's 16 contiguous codes a lane
constexpr int kBatch = 8;                                 // the chunks whose codes are asked for together
static_assert(kTiles * 8 == kTokens, "a warp's rows are whole MMA tiles");

__device__ __forceinline__ float bf(float v) { return __bfloat162float(__float2bfloat16(v)); }
__device__ __forceinline__ float sigmoid(float v) { return 1.0F / (1.0F + __expf(-v)); }

// fp8_linear_verify.cu's: two E4M3 codes in the low bytes of the halves as two BF16, exactly.
__device__ __forceinline__ uint32_t widen(uint32_t codes) {
  const uint32_t small = (codes & 0x007F007Fu) << 4 | (codes & 0x00800080u) << 8;
  uint32_t d;
  // Times 2^120 plus -0, in both halves: the product alone, as an fma since a BF16 mul starts at sm_90.
  asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(small), "r"(0x7B807B80u), "r"(0x80008000u));
  return d;
}

// Bytes 0 and 1 of `w`, or 2 and 3, into the low bytes of the halves.
__device__ __forceinline__ uint32_t spread(uint32_t w, bool high) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(w), "r"(0u), "r"(high ? 0x4342u : 0x4140u));
  return d;
}

__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t word(const uint4 &v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

// A lane's share of chunk `chunk` of the rows from t0, `stride` apart; a tile's rows past the call's read its
// last one, and nothing is written for them.
__device__ __forceinline__ void load_x(const __nv_bfloat16 *x, int stride, int rows, int t0, int chunk, int lane,
                                       uint4 (&v)[kTiles][2]) {
#pragma unroll
  for (int j = 0; j < kTiles; ++j) {
    const int t = min(t0 + 8 * j + (lane >> 2), rows - 1);
    const auto *at = reinterpret_cast<const uint4 *>(x + static_cast<size_t>(t) * stride + kChunk * chunk + 16 * (lane & 3));
    v[j][0] = at[0];
    v[j][1] = at[1];
  }
}

// acc += one chunk's products: the codes of A's rows 0..7 (c0) and 8..15 (c1) by the warp's tiles of x.
__device__ __forceinline__ void products(float (&acc)[kTiles][4], const uint4 &c0, const uint4 &c1,
                                         const uint4 (&x)[kTiles][2]) {
#pragma unroll
  for (int st = 0; st < 4; ++st) {
    const uint32_t w0 = word(c0, st), w1 = word(c1, st);
    const uint32_t a[4] = {widen(spread(w0, false)), widen(spread(w1, false)), widen(spread(w0, true)),
                           widen(spread(w1, true))};
#pragma unroll
    for (int i = 0; i < kTiles; ++i) {
      const uint4 &v = x[i][st / 2];
      mma(acc[i], a, st % 2 ? v.z : v.x, st % 2 ? v.w : v.y);
    }
  }
}

// mix_down and the activation: CTA (k, g) is mix_down's outputs 16 k .. 16 k + 15 by rows 16 g .. 16 g + 15.
constexpr int kDownWarps = 8, kDownCols = kWidth / kDownWarps, kDownChunks = kDownCols / kChunk;
static_assert(kDownChunks % kBatch == 0, "a warp's columns are whole batches");

__global__ void __launch_bounds__(kDownWarps * 32) verify_down_kernel(const Mix m) {
  ignis::pdl::launch_dependents();  // the up launch asks for its codes while this one runs
  __shared__ float part[kDownWarps][kTokens][16];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
  const int k0 = blockIdx.x * 16, t0 = blockIdx.y * kTokens;
  const uint8_t *at0 = m.down + static_cast<size_t>(k0 + g) * kWidth + warp * kDownCols + 16 * c;
  const uint8_t *at1 = at0 + static_cast<size_t>(8) * kWidth;
  uint4 codes[kBatch][2];
#pragma unroll
  for (int j = 0; j < kBatch; ++j) {
    codes[j][0] = __ldg(reinterpret_cast<const uint4 *>(at0 + kChunk * j));
    codes[j][1] = __ldg(reinterpret_cast<const uint4 *>(at1 + kChunk * j));
  }
  const int i16 = threadIdx.x & 15;  // the epilogue's output
  const float scale = __bfloat162float(m.down_scales[k0 + i16]);
  ignis::pdl::wait();
  const __nv_bfloat16 *x = m.normed + warp * kDownCols;
  float acc[kTiles][4] = {};
  uint4 next[kTiles][2];
  load_x(x, kWidth, m.rows, t0, 0, lane, next);
#pragma unroll 1
  for (int b = 0; b < kDownChunks; b += kBatch) {
    if (b != 0) {
#pragma unroll
      for (int j = 0; j < kBatch; ++j) {
        codes[j][0] = __ldg(reinterpret_cast<const uint4 *>(at0 + kChunk * (b + j)));
        codes[j][1] = __ldg(reinterpret_cast<const uint4 *>(at1 + kChunk * (b + j)));
      }
    }
#pragma unroll
    for (int j = 0; j < kBatch; ++j) {
      uint4 now[kTiles][2];
#pragma unroll
      for (int i = 0; i < kTiles; ++i) {
        now[i][0] = next[i][0];
        now[i][1] = next[i][1];
      }
      if (b + j + 1 < kDownChunks) load_x(x, kWidth, m.rows, t0, b + j + 1, lane, next);
      products(acc, codes[j][0], codes[j][1], now);
    }
  }
#pragma unroll
  for (int i = 0; i < kTiles; ++i) {
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      part[warp][8 * i + 2 * c + q][g] = acc[i][q];
      part[warp][8 * i + 2 * c + q][g + 8] = acc[i][2 + q];
    }
  }
  __syncthreads();
  const int t = threadIdx.x >> 4;  // a thread an (output, row)
  if (t0 + t >= m.rows) return;
  float sum = 0.0F;
#pragma unroll
  for (int w = 0; w < kDownWarps; ++w) sum += part[w][t][i16];
  // hc.cu's act = silu(bf16(bf16(down) / streams)), down the sum scaled and rounded as a linear's output.
  const float d = bf(bf(sum * scale) / static_cast<float>(kStreams));
  m.act[static_cast<size_t>(t0 + t) * kRank + k0 + i16] = __float2bfloat16(d / (1.0F + __expf(-d)));
}

// mix_up and the stream reduce: a warp is x's columns h .. h + 3 in every stream by 16 rows, the MMA's rows
// 0..7 mix_up's of streams 0 and 1, 8..15 of streams 2 and 3; the last CTA writes the injection weights.
constexpr int kUpChunks = kRank / kChunk, kUpCols = 4;
constexpr int32_t kUpRows = kStreams * kUpCols;  // mix_up's rows a warp

__global__ void __launch_bounds__(launch_plan::kVerifyWarpsPerCta * 32) verify_up_kernel(const Mix m) {
  ignis::pdl::launch_dependents();
  const int lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
  if (blockIdx.x == gridDim.x - 1) {
    // hc.cu's inject_weight, a thread a (row, stream): the norm's partials summed in stream order.
    ignis::pdl::wait();
    if (m.inj == nullptr) return;
    for (int i = threadIdx.x; i < m.rows * kStreams; i += blockDim.x) {
      const int t = i / kStreams, j = i % kStreams;
      const float *part = m.inject_part + static_cast<size_t>(t) * kStreams * kStreams;
      float raw = 0.0F;
      for (int q = 0; q < kStreams; ++q) raw += part[q * kStreams + j];
      const float scaled = bf(bf(raw) / static_cast<float>(kStreams));
      m.inj[i] = bf(2.0F * bf(sigmoid(scaled)));
    }
    return;
  }
  const int groups = (m.rows + kTokens - 1) / kTokens;
  const int unit = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (unit >= groups * (kHidden / kUpCols)) return;
  const int h = unit / groups * kUpCols + (g & 3), t0 = unit % groups * kTokens, s = g >> 2;
  const int o0 = s * kHidden + h, o1 = o0 + 2 * kHidden;  // mix_up's rows of streams s and s + 2
  const uint8_t *at0 = m.up + static_cast<size_t>(o0) * kRank + 16 * c;
  const uint8_t *at1 = m.up + static_cast<size_t>(o1) * kRank + 16 * c;
  uint4 codes[kUpChunks][2];
#pragma unroll
  for (int j = 0; j < kUpChunks; ++j) {
    codes[j][0] = __ldg(reinterpret_cast<const uint4 *>(at0 + kChunk * j));
    codes[j][1] = __ldg(reinterpret_cast<const uint4 *>(at1 + kChunk * j));
  }
  const float s0 = __bfloat162float(m.up_scales[o0]), s1 = __bfloat162float(m.up_scales[o1]);
  ignis::pdl::wait();
  uint4 x[kUpChunks][kTiles][2];
#pragma unroll
  for (int j = 0; j < kUpChunks; ++j) load_x(m.act, kRank, m.rows, t0, j, lane, x[j]);
  float n[kTiles][4];  // the normed values of the accumulators' rows and tokens
#pragma unroll
  for (int i = 0; i < kTiles; ++i) {
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const __nv_bfloat16 *row = m.normed + static_cast<size_t>(min(t0 + 8 * i + 2 * c + q, m.rows - 1)) * kWidth;
      n[i][q] = __bfloat162float(row[o0]);
      n[i][2 + q] = __bfloat162float(row[o1]);
    }
  }
  float acc[kTiles][4] = {};
#pragma unroll
  for (int j = 0; j < kUpChunks; ++j) products(acc, codes[j][0], codes[j][1], x[j]);
#pragma unroll
  for (int i = 0; i < kTiles; ++i) {
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      // hc.cu's term bf16(bf16(sigmoid(bf16(up))) * normed) of streams s and s + 2, then of s ^ 1 and s ^ 1 + 2
      // from the lane 16 apart: the lower lanes sum streams 0 to 3 in order.
      const float even = bf(bf(sigmoid(bf(acc[i][q] * s0))) * n[i][q]);
      const float odd = bf(bf(sigmoid(bf(acc[i][2 + q] * s1))) * n[i][2 + q]);
      const float even1 = __shfl_xor_sync(0xffffffffU, even, 16), odd1 = __shfl_xor_sync(0xffffffffU, odd, 16);
      const int t = t0 + 8 * i + 2 * c + q;
      if (lane < 16 && t < m.rows) {
        m.x[static_cast<size_t>(t) * kHidden + h] =
            __float2bfloat16((((even + even1) + odd) + odd1) / static_cast<float>(kStreams));
      }
    }
  }
}

std::atomic<uint64_t> g_launches{0};

}  // namespace

bool here() { return ignis_fp8_linear_verify_here() != 0; }

const char *launch(const Mix &m, cudaStream_t stream) {
  if (m.rows < kMinRows || m.rows > kMaxRows) return "the verify mix takes 1..64 rows";
  if (m.normed == nullptr || m.inject_part == nullptr || m.down == nullptr || m.down_scales == nullptr ||
      m.up == nullptr || m.up_scales == nullptr || m.act == nullptr || m.x == nullptr) {
    return "the verify mix: a null operand";
  }
  launch_plan::DeviceRecord card;
  if (const char *why = launch_plan::current_device_record(&card)) return why;
  const launch_plan::VerifyShape up = launch_plan::verify_shape(card, kWidth, kUpRows, m.rows);
  cudaError_t err = ignis::pdl::launch(verify_down_kernel, dim3(kRank / 16, static_cast<unsigned>(up.token_groups)),
                                       dim3(kDownWarps * 32), 0, stream, true, m);
  if (err == cudaSuccess) {
    err = ignis::pdl::launch(verify_up_kernel, dim3(static_cast<unsigned>(up.ctas + 1)), dim3(32 * up.warps_per_cta), 0, stream,
                             true, m);
  }
  if (err != cudaSuccess) return cudaGetErrorString(err);
  g_launches.fetch_add(1, std::memory_order_relaxed);
  return nullptr;
}

uint64_t launches() { return g_launches.load(std::memory_order_relaxed); }

}  // namespace ignis::flash_next::hc_verify
