// ignis kernel leaf: Qwen4-35B-A3B's routed experts in NVFP4 for a prompt chunk, W4A4 on the FP4
// tensor cores -- OURS (kernel/include/ignis_moe.h, GitHub #848, spec #842).
//
// The arithmetic is ignis_moe.h's for NVFP4 prompt rows (moe_nvfp4.cuh holds its pieces); the
// reference kernels (GitHub #847) are the oracle. Five launches:
//   quantize  each TOKEN's x to FP4 once, by the layer's gate/up activation scale, which all 256
//             experts share: codes [tokens][hidden / 2], block scales [tokens][hidden / 16];
//   grouping  the trellis route's three launches (group_prefill, moe_prefill.cu): assignments
//             sorted by expert into 64-row work items;
//   gate/up   item x output block b: the item's 64 rows (their tokens' codes, gathered) by 64 gate
//             rows (64 b ..) and the same 64 up rows of the record, all 2,048 inputs in stages of
//             128 through a three-stage cp.async pipeline, mma.m16n8k64 with E4M3 block scales.
//             The epilogue, through shared memory: h = bf16(silu(gate x a) x (up x a)), a = s_w x s,
//             quantized by the layer's down scale, 64 columns of each row's h: four blocks of 16;
//   down      item x output block c: the item's 64 rows of h's codes by down's 128 rows 128 c ..,
//             512 inputs; each output, times a and the row's routing weight, added into the
//             fixed-point accumulator through shared memory, a row's 128 words by one warp: the
//             adds bound this kernel, and eight whole sectors an add instruction, not two words in
//             each of sixteen, took it from 236 to 163 us on a 2,048-token chunk of layer 20.
// Records are read through the slot table with cp.async copies, nothing built on the host per
// address, so a slot may point anywhere a record is (the expert residency spec's offload).
// Deterministic: a row's products do not depend on the other rows of its tile, and the experts'
// sum is integer. The x and h codes live in the workspace's prefill_a region, which the trellis
// route's prepared operand uses and this route does not.

#include "moe_nvfp4.cuh"
#include "moe_workspace.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <type_traits>

#if !defined(IGNIS_MOE_SET_QWEN4_35B_A3B)
#error "moe_nvfp4_mma.cu is Qwen4-35B-A3B's: kernel/CMakeLists.txt compiles it in that set only"
#endif

namespace ignis_moe::IGNIS_MOE_SET {
namespace {

using nvfp4::DownRecord;
using nvfp4::GateUpRecord;

constexpr int kThreads = 256;
constexpr int kBM = kTileRows;     // rows of a work item
constexpr int kBN = 128;           // weight rows (outputs) of a CTA
constexpr int kBK = 128;           // inputs a stage
constexpr int kRowBytes = kBK / 2; // a row's code bytes a stage
constexpr int kK64 = kBK / 64;     // MMA k-steps a stage
constexpr int kStages = 3;
constexpr int kGateUpBlocksMma = kInter / 64;  // 64 gate and 64 up rows a CTA
constexpr int kDownBlocksMma = kHidden / kBN;

static_assert(kBM == 64 && kThreads == 4 * kBM, "a thread per (row, 16-byte segment) of a stage's operand");
static_assert(kHidden % kBK == 0 && kInter % kBK == 0 && kInter % 64 == 0 && kHidden % kBN == 0, "whole stages and blocks");

// One pipeline stage: the operand's and the weight's codes (rows of 64 bytes, their four 16-byte
// segments permuted by (row / 2) % 4 so that ldmatrix's eight rows hit distinct banks) and their
// block scales, one 32-bit word (four blocks of 16) per row and 64 inputs.
struct alignas(16) Stage {
  uint8_t a[kBM * kRowBytes];
  uint8_t b[kBN * kRowBytes];
  uint32_t sa[kBM * kK64];  // [row][k64]
  uint32_t sb[kBN * kK64];  // per projection's order (sb_word)
};
constexpr int kYStride = kBN + 4;  // fp32 a row of the epilogue's tile
struct Shared {
  union {
    Stage stage[kStages];
    float y[kBM][kYStride];
  };
  int token[kBM];
  float weight[kBM];
};
static_assert(sizeof(Shared) <= 48 * 1024, "static shared memory");

__device__ __forceinline__ int swizzled(int row, int byte) { return (((byte >> 4) ^ ((row >> 1) & 3)) << 4) | (byte & 15); }

__device__ __forceinline__ void cp_async_zfill16(void *smem, const void *gmem, bool valid) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(valid ? 16 : 0));
}

__device__ __forceinline__ void cp_async_zfill8(void *smem, const void *gmem, bool valid) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(s), "l"(gmem), "r"(valid ? 8 : 0));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2], const void *smem) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(s));
}

// d += a x b over 64 inputs, E2M1 operands, each 16 of them scaled by its E4M3 block scale.
__device__ __forceinline__ void mma_fp4(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], uint32_t sfa,
                                        uint32_t sfb) {
  constexpr uint16_t kSelector = 0;
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "h"(kSelector), "h"(kSelector),
        "r"(sfb), "h"(kSelector), "h"(kSelector));
}

struct Params {
  const __nv_bfloat16 *x;
  const float *weights;
  const ignis_moe_slot *slots;
  const uint32_t *offset;
  const uint32_t *item_count;
  const int2 *items;
  const int32_t *sorted;
  const uint8_t *xq;   // [tokens][kHidden / 2]
  const uint8_t *xs;   // [tokens][kHidden / 16]
  uint8_t *hq;         // [sorted rows][kInter / 2]
  uint8_t *hs;         // [sorted rows][kInter / 16]
  long long *acc;
  float gate_up_scale;
  float down_scale;
};

// ---- quantize: a thread per 16 inputs of a token ------------------------------------------------

__global__ void __launch_bounds__(kThreads) quantize_x_kernel(const __nv_bfloat16 *__restrict__ x, uint32_t blocks, float s,
                                                              uint2 *__restrict__ codes, uint8_t *__restrict__ scales) {
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < blocks; i += gridDim.x * blockDim.x) {
    const uint4 *src = reinterpret_cast<const uint4 *>(x + static_cast<uint64_t>(i) * 16);
    const uint4 p0 = src[0], p1 = src[1];
    const uint32_t w[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
    float v[16];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      v[2 * k] = __uint_as_float(w[k] << 16);
      v[2 * k + 1] = __uint_as_float(w[k] & 0xFFFF0000u);
    }
    const nvfp4::Fp4Block q = nvfp4::quantize16(v, s);
    codes[i] = make_uint2(q.lo, q.hi);
    scales[i] = q.scale;
  }
}

// ---- the grouped products -----------------------------------------------------------------------

// The word of stage.sb that holds the block scales of weight row n (0..kBN) and k-step j. gate/up:
// two halves of 64 rows (gate, up), each copied as 8-byte pairs of a scale tile (rows m and 32 + m
// of the half); down: whole 128-row tiles, 16 bytes a row % 32.
template <bool kGateUp> __device__ __forceinline__ int sb_word(int j, int n) {
  if constexpr (kGateUp) {
    return ((j * 2 + (n >> 6)) * 32 + (n & 31)) * 2 + ((n >> 5) & 1);
  } else {
    return (j * 32 + (n & 31)) * 4 + (n >> 5);
  }
}

// Stage `kt`'s copies, but the operand's block scales (product's). The operand: thread t copies
// segment t % 4 of row t / 4, record row `a_row` of `a_codes` (zeros past the item's rows). The
// weight: the record rows of output block `block`, codes and block scales.
template <bool kGateUp, int kInputs>
__device__ __forceinline__ void load_stage(Stage &st, int kt, const uint8_t *a_codes, uint64_t a_row, bool a_valid,
                                           const uint8_t *record, int block) {
  using R = typename std::conditional<kGateUp, GateUpRecord, DownRecord>::type;
  const int t = threadIdx.x;
  {
    const int r = t >> 2, seg = t & 3;
    cp_async_zfill16(st.a + r * kRowBytes + swizzled(r, seg * 16), a_codes + a_row * (kInputs / 2) + kt * kRowBytes + seg * 16,
                     a_valid);
  }
  // The weight's codes: two segments a thread.
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int u = t + i * kThreads;
    const int n = u >> 2, seg = u & 3;
    int w_row;
    if constexpr (kGateUp) {
      w_row = (n < 64 ? 0 : kInter - 64) + 64 * block + n;
    } else {
      w_row = kBN * block + n;
    }
    cp_async_zfill16(st.b + n * kRowBytes + swizzled(n, seg * 16),
                     record + static_cast<uint64_t>(w_row) * (R::kColsIn / 2) + kt * kRowBytes + seg * 16, true);
  }
  // The weight's block scales.
  if constexpr (kGateUp) {
    if (t < 2 * 2 * 32) {
      const int j = t >> 6, half = (t >> 5) & 1, m = t & 31;
      const int row0 = (half ? kInter : 0) + 64 * block;
      const uint64_t src = R::kScaleOffset +
                           ((static_cast<uint64_t>(row0 / 128) * (R::kColsIn / 64) + kt * kK64 + j) * 32 + m) * 16 +
                           ((row0 % 128) / 32) * 4;
      cp_async_zfill8(st.sb + sb_word<true>(j, half * 64 + m), record + src, true);
    }
  } else {
    if (t < 2 * 32) {
      const int j = t >> 5, m = t & 31;
      const uint64_t src =
          R::kScaleOffset + ((static_cast<uint64_t>(block) * (R::kColsIn / 64) + kt * kK64 + j) * 32 + m) * 16;
      cp_async_zfill16(st.sb + sb_word<false>(j, m), record + src, true);
    }
  }
}

// One stage of MMAs for the warp: rows warp_m * 32 .. (two m16 blocks), weight rows warp_n * 32 ..
// (four n8 blocks).
template <bool kGateUp>
__device__ __forceinline__ void mma_stage(const Stage &st, int rows, float (&acc)[2][4][4]) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int warp_m = warp >> 2, warp_n = warp & 3;
  const int a_matrix = lane >> 3;
  const int a_row = (lane & 7) + ((a_matrix & 1) << 3), a_byte = (a_matrix >> 1) * 16;
  const int b_row = lane & 7, b_byte = ((lane >> 3) & 1) * 16;
  const int sfa_row = ((lane & 1) << 3) | (lane >> 2), sfb_row = lane >> 2;
#pragma unroll
  for (int j = 0; j < kK64; ++j) {
    uint32_t b[4][2], sfb[4];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int n = warp_n * 32 + ni * 8 + b_row;
      ldmatrix_x2(b[ni], st.b + n * kRowBytes + swizzled(n, j * 32 + b_byte));
      sfb[ni] = st.sb[sb_word<kGateUp>(j, warp_n * 32 + ni * 8 + sfb_row)];
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int m0 = warp_m * 32 + mi * 16;
      if (m0 >= rows) continue;
      uint32_t a[4];
      const int r = m0 + a_row;
      ldmatrix_x4(a, st.a + r * kRowBytes + swizzled(r, j * 32 + a_byte));
      const uint32_t sfa = st.sa[(m0 + sfa_row) * kK64 + j];
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) mma_fp4(acc[mi][ni], a, b[ni], sfa, sfb[ni]);
    }
  }
}

// The item's product over `kInputs` inputs into acc: the operand's codes (thread t copies row
// `my_row` of `a_codes`, the item's row t / 4) and block scales (thread t < 64 copies row
// `scale_row` of `a_scales`, the item's row t), the weight rows of `record` for output block
// `block`. Ends on a barrier, every copy landed.
template <bool kGateUp, int kInputs>
__device__ __forceinline__ void product(Shared &sh, const uint8_t *a_codes, const uint8_t *a_scales, uint64_t my_row,
                                        bool my_valid, uint64_t scale_row, bool scale_valid, int rows, const uint8_t *record,
                                        int block, float (&acc)[2][4][4]) {
  constexpr int kSteps = kInputs / kBK;
  constexpr int kRowScaleWords = kInputs / 64;
  auto load = [&](int kt) {
    Stage &st = sh.stage[kt % kStages];
    load_stage<kGateUp, kInputs>(st, kt, a_codes, my_row, my_valid, record, block);
    if (threadIdx.x < kBM) {
      cp_async_zfill8(st.sa + threadIdx.x * kK64,
                      reinterpret_cast<const uint32_t *>(a_scales) + scale_row * kRowScaleWords + kt * kK64, scale_valid);
    }
  };
#pragma unroll
  for (int kt = 0; kt < kStages - 1; ++kt) {
    if (kt < kSteps) load(kt);
    cp_async_commit();
  }
  for (int kt = 0; kt < kSteps; ++kt) {
    // Stage kt has landed, and every warp is done with the stage loaded below (kt - 1's).
    cp_async_wait<kStages - 2>();
    __syncthreads();
    if (kt + kStages - 1 < kSteps) load(kt + kStages - 1);
    cp_async_commit();
    mma_stage<kGateUp>(sh.stage[kt % kStages], rows, acc);
  }
  cp_async_wait<0>();
  __syncthreads();
}

__device__ __forceinline__ bool item_of(const Params &p, int &e, int &rows, uint32_t &first) {
  if (blockIdx.y >= *p.item_count) return false;
  const int2 item = p.items[blockIdx.y];
  e = item.x;
  rows = min(kBM, static_cast<int>(p.offset[e + 1] - p.offset[e]) - item.y);
  first = p.offset[e] + static_cast<uint32_t>(item.y);
  return true;
}

// Grid (kInter / 64, items).
__global__ void __launch_bounds__(kThreads, 2) gate_up_kernel(Params p) {
  int e = 0, rows = 0;
  uint32_t first = 0;
  if (!item_of(p, e, rows, first)) return;
  __shared__ Shared sh;
  const uint8_t *record = nvfp4::record_of(p.slots, e, IGNIS_MOE_PROJ_GATE_UP);
  const int t = threadIdx.x;
  if (t < kBM) sh.token[t] = t < rows ? p.sorted[first + t] / kTopK : 0;
  __syncthreads();
  const int b = blockIdx.x;
  const int my = t >> 2;  // the operand row thread t copies
  float acc[2][4][4] = {};
  product<true, kHidden>(sh, p.xq, p.xs, static_cast<uint64_t>(sh.token[my]), my < rows,
                         static_cast<uint64_t>(sh.token[t < kBM ? t : 0]), t < rows, rows, record, b, acc);

  // The epilogue: the accumulators into y (the stages are done), then a thread per (row, 16 columns).
  const int lane = t & 31, warp = t >> 5;
  const int warp_m = warp >> 2, warp_n = warp & 3;
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int r = warp_m * 32 + mi * 16 + (lane >> 2) + 8 * hh;
        const int c = warp_n * 32 + ni * 8 + 2 * (lane & 3);
        sh.y[r][c] = acc[mi][ni][2 * hh];
        sh.y[r][c + 1] = acc[mi][ni][2 * hh + 1];
      }
    }
  }
  __syncthreads();
  const int r = t >> 2, q = t & 3;
  if (r < rows) {
    const float a = __fmul_rn(nvfp4::weight_scale<GateUpRecord>(record), p.gate_up_scale);
    float h[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      h[i] = nvfp4::bf16_round(silu(sh.y[r][16 * q + i] * a) * (sh.y[r][64 + 16 * q + i] * a));
    }
    const nvfp4::Fp4Block hb = nvfp4::quantize16(h, p.down_scale);
    const uint64_t row = first + static_cast<uint32_t>(r);
    const int group = 4 * b + q;
    *reinterpret_cast<uint2 *>(p.hq + row * (kInter / 2) + group * 8) = make_uint2(hb.lo, hb.hi);
    p.hs[row * (kInter / 16) + group] = hb.scale;
  }
}

// Grid (kHidden / kBN, items).
__global__ void __launch_bounds__(kThreads, 2) down_kernel(Params p) {
  int e = 0, rows = 0;
  uint32_t first = 0;
  if (!item_of(p, e, rows, first)) return;
  __shared__ Shared sh;
  const uint8_t *record = nvfp4::record_of(p.slots, e, IGNIS_MOE_PROJ_DOWN);
  const int t = threadIdx.x;
  if (t < kBM) {
    const int a = t < rows ? p.sorted[first + t] : 0;
    sh.token[t] = a / kTopK;
    sh.weight[t] = t < rows ? p.weights[a] : 0.0f;
  }
  const int c = blockIdx.x;
  const int my = t >> 2;
  float acc[2][4][4] = {};
  product<false, kInter>(sh, p.hq, p.hs, first + static_cast<uint32_t>(my < rows ? my : 0), my < rows,
                         first + static_cast<uint32_t>(t < rows ? t : 0), t < rows, rows, record, c, acc);
  // product ends on a barrier: the stages are read, sh.token and sh.weight visible. Each output's
  // w x (y x a) into the tile, then a warp a row at a time, so that one add instruction covers 32
  // consecutive words of the accumulator: whole sectors, not two words in each of sixteen.
  const float a = __fmul_rn(nvfp4::weight_scale<DownRecord>(record), p.down_scale);
  const int lane = t & 31, warp = t >> 5;
  const int warp_m = warp >> 2, warp_n = warp & 3;
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int r = warp_m * 32 + mi * 16 + (lane >> 2) + 8 * hh;
      const float w = sh.weight[r];
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int col = warp_n * 32 + ni * 8 + 2 * (lane & 3);
        sh.y[r][col] = w * (acc[mi][ni][2 * hh] * a);
        sh.y[r][col + 1] = w * (acc[mi][ni][2 * hh + 1] * a);
      }
    }
  }
  __syncthreads();
  for (int r = warp; r < rows; r += kThreads / 32) {
    long long *dst = p.acc + static_cast<uint64_t>(sh.token[r]) * kHidden + kBN * c;
#pragma unroll
    for (int i = 0; i < kBN / 32; ++i) add_fixed(dst + 32 * i + lane, sh.y[r][32 * i + lane]);
  }
}

// Where the route's codes live in the workspace's prefill_a region, for a call of `tokens`.
struct Codes {
  uint8_t *xq, *xs, *hq, *hs;
  uint64_t bytes;  // how much of the region they take
};

Codes codes_in(char *ws, const WorkspaceLayout &l, uint32_t tokens) {
  const uint64_t t = tokens, rows = t * kTopK;
  Codes c{};
  uint64_t at = 0;
  auto take = [&](uint64_t bytes) {
    uint8_t *p = reinterpret_cast<uint8_t *>(ws + l.prefill_a + at);
    at = align256(at + bytes);
    return p;
  };
  c.xq = take(t * kHidden / 2);
  c.xs = take(t * kHidden / 16);
  c.hq = take(rows * kInter / 2);
  c.hs = take(rows * kInter / 16);
  c.bytes = at;
  return c;
}

// A token's share of the codes (x's, then its kTopK rows of h's) against its share of prefill_a.
static_assert(kHidden / 2 + kHidden / 16 + kTopK * (kInter / 2 + kInter / 16) <=
                  sizeof(uint16_t) * kTopK * (kHidden > kInter ? kHidden : kInter),
              "the route's codes fit the prepared operand's region");

}  // namespace
}  // namespace ignis_moe::IGNIS_MOE_SET

using namespace ignis_moe;
namespace mma = ignis_moe::IGNIS_MOE_SET;

extern "C" int32_t ignis_moe_nvfp4_experts_prefill_mma(const void *x, uint32_t tokens, const int32_t *ids,
                                                       const float *weights, const struct ignis_moe_slot *slots,
                                                       const struct ignis_moe_nvfp4_scales *scales,
                                                       const struct ignis_moe_workspace *workspace, int64_t *acc,
                                                       void *stream) {
  const char *op = "ignis_moe_nvfp4_experts_prefill_mma";
  if (workspace == nullptr || workspace->base == nullptr) return fail(std::string(op) + ": workspace is NULL");
  const ignis_moe_geometry &g = workspace->geometry;
  if (g.hidden != mma::kGeometry.hidden || g.experts != mma::kGeometry.experts || g.top_k != mma::kGeometry.top_k ||
      g.intermediate != mma::kGeometry.intermediate) {
    return fail(std::string(op) + ": the NVFP4 expert kernels are compiled for " IGNIS_MOE_SET_NAME " only");
  }
  if (workspace->decode_tokens == 0 || workspace->decode_tokens > IGNIS_MOE_DECODE_MAX_TOKENS || workspace->prefill_tokens == 0) {
    return fail(std::string(op) + ": workspace decode_tokens must be 1.." + std::to_string(IGNIS_MOE_DECODE_MAX_TOKENS) +
                " and prefill_tokens at least 1");
  }
  if (x == nullptr || ids == nullptr || weights == nullptr || slots == nullptr || acc == nullptr || scales == nullptr) {
    return fail(std::string(op) + ": NULL pointer");
  }
  if ((reinterpret_cast<uintptr_t>(x) & 15) != 0) return fail(std::string(op) + ": x must be 16-byte aligned");
  if (tokens == 0 || tokens > workspace->prefill_tokens) {
    return fail(std::string(op) + ": tokens must be 1.." + std::to_string(workspace->prefill_tokens) +
                " (the workspace's prefill_tokens)");
  }
  for (const float scale : {scales->gate_up, scales->down}) {
    if (!(scale > 0.0f) || !std::isfinite(scale)) {
      return fail(std::string(op) + ": the layer's activation scales must be finite and positive, got " +
                  std::to_string(scales->gate_up) + " and " + std::to_string(scales->down));
    }
  }
  if (require_device_prepared(op) != 0) return -1;
  const cudaStream_t s = static_cast<cudaStream_t>(stream);
  const mma::WorkspaceLayout l = mma::workspace_layout(workspace->decode_tokens, workspace->prefill_tokens);
  char *ws = static_cast<char *>(workspace->base);
  const mma::Codes c = mma::codes_in(ws, l, tokens);
  if (l.prefill_a + c.bytes > l.prefill_scale) {
    return fail(std::string(op) + ": the workspace's prepared-operand region holds no codes for " + std::to_string(tokens) + " tokens");
  }
  mma::Params p{};
  p.x = static_cast<const __nv_bfloat16 *>(x);
  p.weights = weights;
  p.slots = slots;
  p.offset = reinterpret_cast<const uint32_t *>(ws + l.expert_offset);
  p.item_count = reinterpret_cast<const uint32_t *>(ws + l.item_count);
  p.items = reinterpret_cast<const int2 *>(ws + l.items);
  p.sorted = reinterpret_cast<const int32_t *>(ws + l.sorted);
  p.xq = c.xq;
  p.xs = c.xs;
  p.hq = c.hq;
  p.hs = c.hs;
  p.acc = reinterpret_cast<long long *>(acc);
  p.gate_up_scale = scales->gate_up;
  p.down_scale = scales->down;

  const uint32_t blocks = tokens * (mma::kHidden / 16);
  const uint32_t grid = std::min<uint32_t>((blocks + mma::kThreads - 1) / mma::kThreads, 4096);
  mma::quantize_x_kernel<<<grid, mma::kThreads, 0, s>>>(p.x, blocks, p.gate_up_scale, reinterpret_cast<uint2 *>(c.xq), c.xs);
  if (check_launch((std::string(op) + " (quantize)").c_str()) != 0) return -1;
  if (mma::group_prefill(op, ids, tokens, l, ws, s) != 0) return -1;
  const uint32_t items = mma::max_items(tokens);
  mma::gate_up_kernel<<<dim3(mma::kGateUpBlocksMma, items), mma::kThreads, 0, s>>>(p);
  if (check_launch((std::string(op) + " (gate/up)").c_str()) != 0) return -1;
  mma::down_kernel<<<dim3(mma::kDownBlocksMma, items), mma::kThreads, 0, s>>>(p);
  return check_launch((std::string(op) + " (down)").c_str());
}
