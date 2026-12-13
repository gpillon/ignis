// ignis kernel leaf: the image model's FP8 W8A8 GEMM kernel, templated on its tile configuration
// (spec image-model/02 acceptance 2, GitHub #319) -- OURS (kernel/include/ignis_image_gemm.h;
// ADR 0051 tier 1). It extends ignis_fp8_linear's tensor-core route (kernel/src/fp8_linear.cu) to
// FP8 activations: the same weight payload and cp.async multistage shape, with both operands fed
// to the tensor cores as E4M3.
//
// fp8_gemm.cu instantiates GemmDefaultConfig for ignis_image_gemm_w8a8 and (GitHub #693) a 16-token
// tile for the *_tile16 calls; the bench's tile sweep (kernel/tests/image_gemm_sweep.cu, built into
// the test and the bench only) instantiates the others. Everything here has internal linkage, so
// each translation unit owns its kernels.
//
//   operands  A = the activation codes [tokens][cols], B = the weight codes [rows][cols]: both
//             k-contiguous ("TN"), as mma.sync's row.col form takes them. ldmatrix.b16 delivers
//             the m16n8k32 E4M3 fragments directly (image_mma.cuh).
//   tile      BM tokens x BN output rows per CTA, WM x WN warps, BK code bytes per stage, STAGES
//             cp.async stages (TileConfig; the default is 128 x 256, 8 warps of 64 x 64, 64
//             bytes, 4 stages = 96 KiB). A shared row is BK bytes; its 16-byte chunks are
//             XOR-swizzled by the row so ldmatrix's eight rows hit eight distinct 16-byte bank
//             groups. A warp loads its next k32 step's fragments while its current one's MMAs run.
//   mma       kind::mxf8f6f4 with unit block scales: the FP8 rate the 5090 runs FP32
//             accumulation at (spec image-model/02 "As built").
//   epilogue  y = (acc * scales[t]) * wscale[r], fp32 or BF16, two outputs per store; or (GitHub
//             #341) the residual add, y = BF16(y + that), read and written in place; or (GitHub
//             #941) the SwiGLU, h = BF16(swiglu_value(gate, up)) of a gate and an up output.
//   sized     (GitHub #941, round 2; SIZED) the shared expert's products: the weight's first stages
//             are loaded before the kernel waits for the launch that writes its activations (a
//             programmatic dependent launch, pdl_launch.cuh; an ordinary launch waits for nothing),
//             and every scale an output takes is loaded before the first output is stored (the
//             pointers may alias y, so a scale loaded after a store waited out its own round trip,
//             one store after another). The same values in the same operations: the same bits.
//             (GitHub #957) Qwen4-35B-A3B's five dense prompt products too, their output BF16 as
//             the plain epilogue rounds it.
//   segments  (GitHub #341) up to kMaxSegments weights of one input in one launch, their output-row
//             tiles one sequence: a segment's outputs are the instructions a launch of it alone runs.
//   paired    (GitHub #941, kYSwiglu) a gate and an up weight of the same rows, each tile's 16-row
//             groups 8 gate rows then the same 8 up rows, so one thread holds both of an h column's
//             accumulators; each is the output a launch of its weight alone computes, at the same
//             place in its n8 and m16 fragments (rows and tokens start at multiples of 8 and 16).
//   order     a 1D grid of tiles walked in groups of kGroupM token tiles, so a group's weight
//             tiles are read from L2 rather than DRAM once per token tile.
//
// Deterministic: each output is one thread's fixed sequence of instructions, no atomics.
#ifndef IGNIS_IMAGE_FP8_GEMM_KERNEL_CUH
#define IGNIS_IMAGE_FP8_GEMM_KERNEL_CUH

#include "image_common.cuh"
#include "image_mma.cuh"

#include "../pdl_launch.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <string>
#include <type_traits>

namespace ignis_image {
namespace {

constexpr int kGroupM = 8;  // token tiles per raster group

template <int BM_, int BN_, int BK_, int STAGES_, int WM_, int WN_, int CTAS_> struct TileConfig {
  static constexpr int BM = BM_, BN = BN_, BK = BK_, STAGES = STAGES_, WM = WM_, WN = WN_, CTAS = CTAS_;
  static constexpr int THREADS = WM * WN * 32;
  static constexpr int WARP_M = BM / WM, WARP_N = BN / WN;
  static constexpr int MI = WARP_M / 16;  // m16 tiles per warp
  static constexpr int NI = WARP_N / 8;   // n8 tiles per warp
  static constexpr int CHUNKS = BK / 16;  // 16-byte chunks per shared row
  static constexpr int KSTEPS = BK / 32;  // k32 MMA steps per stage
  static constexpr int STAGE_BYTES = (BM + BN) * BK;
  static constexpr int SMEM = STAGES * STAGE_BYTES;
  // GitHub #941: a stage's chunks, A's and B's, and the passes of the CTA's threads that load them
  // (the last one partial where a tile's chunks are not a whole number of the CTA's threads).
  static constexpr int A_CHUNKS = BM * CHUNKS, B_CHUNKS = BN * CHUNKS;
  static constexpr int A_PASSES = (A_CHUNKS + THREADS - 1) / THREADS, B_PASSES = (B_CHUNKS + THREADS - 1) / THREADS;
  static_assert(BK == 64 || BK == 128, "the swizzle covers 64- and 128-byte rows");
  static_assert(MI >= 1 && NI % 2 == 0 && WARP_M % 16 == 0 && WM * WARP_M == BM && WN * WARP_N == BN,
                "a warp tile is m16 x (2 x n8) tiles");
};

// The configuration ignis_image_gemm_w8a8 runs: 128 x 256, BK 64, 4 stages, 2 x 4 warps. The sweep
// of 2026-10-13 (spec image-model/02 "As built") found every configuration within ~6% of the
// others on a DiT block at 1024², this one the fastest on the block and on the wide shapes.
using GemmDefaultConfig = TileConfig<128, 256, 64, 4, 2, 4, 1>;

// Byte offset of (row, 16-byte chunk) in a swizzled tile of BK-byte rows: the chunk XOR the row's
// position within its eight-row ldmatrix group, folded onto the row's chunks.
template <int BK> __device__ __forceinline__ int swz(int row, int chunk) {
  constexpr int chunks = BK / 16;
  return row * BK + ((chunk ^ ((row / (8 / chunks)) % chunks)) << 4);
}

__device__ __forceinline__ void cp_async16_zfill(void *smem, const void *gmem, bool valid) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void *smem) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(s));
}

constexpr int kMaxSegments = 4;
// The epilogue's output: BF16, fp32, or BF16 added to what y holds (the residual, in place), or
// (GitHub #941) the SwiGLU of the paired gate and up, BF16.
enum YMode : int { kYBf16 = 0, kYF32 = 1, kYBf16Add = 2, kYSwiglu = 3 };

// GitHub #941: silu(g) * u, silu(g) = g / (1 + e^-g), on the fp32 products: the expression the BF16
// route's SwiGLU (moe_common.cuh's silu) and the shared expert's first FP8 route rounded to BF16.
__device__ __forceinline__ float swiglu_value(float g, float u) { return g / (1.0f + expf(-g)) * u; }

// GitHub #941: the weight row (of the gate or, for `row` & 8, the up) a kYSwiglu tile's shared row
// `row` holds in output-row tile `nt`: its h column.
template <class C> __device__ __forceinline__ int paired_row(int nt, int row) {
  return nt * (C::BN / 2) + (row >> 4) * 8 + (row & 7);
}

struct GemmSegment {
  const uint8_t *b;              // weight codes [rows][cols]
  const __nv_bfloat16 *b_scale;  // [rows]
  void *y;                       // [tokens][rows]
  int rows, n_tiles;
};

struct GemmArgs {
  const uint8_t *a;              // activation codes [tokens][cols]
  const float *a_scale;          // [tokens]
  GemmSegment seg[kMaxSegments];
  int segments;
  int tokens, cols;
  int m_tiles, n_tiles;          // n_tiles: every segment's, in order
  // The 4 bytes the pointers' alignment leaves after n_tiles, written: a graph node's copy of the argument
  // holds every byte, and the prefill graphs' readiness check compares them all (padding would carry the
  // launching frame's stack: GitHub #956's Fp8PersistentArgs).
  int unused = 0;
};
static_assert(std::has_unique_object_representations_v<GemmSegment> && std::has_unique_object_representations_v<GemmArgs>,
              "no padding in a launch argument: every byte of a captured node is the call's");

// MODE (a YMode) and SEGMENTED are template parameters, not branches: the one-segment BF16 or fp32
// instantiation is the kernel as it was before GitHub #341, instruction for instruction. SIZED
// (GitHub #941, round 2) is the shared expert's form (the header's "sized"), the others' kernels
// unchanged without it.
template <class C, int MODE, bool SEGMENTED, bool SIZED = false>
__global__ void __launch_bounds__(C::THREADS, C::CTAS) gemm_w8a8_kernel(GemmArgs p) {
  static_assert(!SIZED || ((MODE == kYF32 || MODE == kYBf16 || MODE == kYSwiglu) && !SEGMENTED),
                "the sized products: fp32, BF16 or SwiGLU");
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int warp_m = warp / C::WN;
  const int warp_n = warp % C::WN;

  // Grouped raster: kGroupM token tiles share each weight tile while it is in L2.
  const int per_group = kGroupM * p.n_tiles;
  const int group = blockIdx.x / per_group;
  const int first_m = group * kGroupM;
  const int group_m = min(p.m_tiles - first_m, kGroupM);
  const int in_group = blockIdx.x % per_group;
  const int m0 = (first_m + in_group % group_m) * C::BM;
  // The segment the output-row tile is in, chosen with constant indices (no local copy of p.seg).
  int nt = in_group / group_m;
  GemmSegment seg = p.seg[0];
  if constexpr (SEGMENTED) {
#pragma unroll
    for (int i = 1; i < kMaxSegments; ++i) {
      if (i < p.segments && nt >= seg.n_tiles) {
        nt -= seg.n_tiles;
        seg = p.seg[i];
      }
    }
  }
  const int n0 = nt * C::BN;

  auto stage_a = [&](int stage) { return smem_raw + stage * C::STAGE_BYTES; };
  auto stage_b = [&](int stage) { return smem_raw + stage * C::STAGE_BYTES + C::BM * C::BK; };

  // The activation rows' and the weight rows' chunks of a stage; a tile whose chunks are not a
  // whole number of the CTA's threads (GitHub #941) skips the last pass's chunks past its own.
  auto load_a = [&](int stage, int k0) {
    uint8_t *sa = stage_a(stage);
#pragma unroll
    for (int i = 0; i < C::A_PASSES; ++i) {
      const int chunk = tid + i * C::THREADS;
      if (C::A_CHUNKS % C::THREADS == 0 || chunk < C::A_CHUNKS) {
        const int row = chunk / C::CHUNKS;
        const int part = chunk % C::CHUNKS;
        const bool ok = m0 + row < p.tokens;
        const uint8_t *src = p.a + static_cast<std::size_t>(ok ? m0 + row : 0) * p.cols + k0 + part * 16;
        cp_async16_zfill(sa + swz<C::BK>(row, part), src, ok);
      }
    }
  };
  auto load_b = [&](int stage, int k0) {
    uint8_t *sb = stage_b(stage);
#pragma unroll
    for (int i = 0; i < C::B_PASSES; ++i) {
      const int chunk = tid + i * C::THREADS;
      if (C::B_CHUNKS % C::THREADS == 0 || chunk < C::B_CHUNKS) {
        const int row = chunk / C::CHUNKS;
        const int part = chunk % C::CHUNKS;
        const int at = MODE == kYSwiglu ? paired_row<C>(nt, row) : n0 + row;
        const uint8_t *b = MODE == kYSwiglu && (row & 8) != 0 ? p.seg[1].b : seg.b;
        const bool ok = at < seg.rows;
        const uint8_t *src = b + static_cast<std::size_t>(ok ? at : 0) * p.cols + k0 + part * 16;
        cp_async16_zfill(sb + swz<C::BK>(row, part), src, ok);
      }
    }
  };
  auto load_stage = [&](int stage, int k0) {
    load_a(stage, k0);
    load_b(stage, k0);
  };

  // ldmatrix addresses: A rows (lane & 15), chunk half (lane >> 4); B rows (lane & 7) plus 8 for
  // lanes 16..31, chunk half (lane >> 3) & 1 -- see image_mma.cuh's fragment table.
  const int a_row = warp_m * C::WARP_M + (lane & 15);
  const int a_half = lane >> 4;
  const int b_row = warp_n * C::WARP_N + (lane & 7) + ((lane >> 4) << 3);
  const int b_half = (lane >> 3) & 1;
  auto load_frags = [&](const uint8_t *sa, const uint8_t *sb, int ks, uint32_t (&af)[C::MI][4],
                        uint32_t (&bf)[C::NI][2]) {
#pragma unroll
    for (int mi = 0; mi < C::MI; ++mi) ldmatrix_x4(af[mi], sa + swz<C::BK>(a_row + mi * 16, 2 * ks + a_half));
#pragma unroll
    for (int nj = 0; nj < C::NI / 2; ++nj) {
      uint32_t r[4];
      ldmatrix_x4(r, sb + swz<C::BK>(b_row + nj * 16, 2 * ks + b_half));
      bf[2 * nj][0] = r[0];
      bf[2 * nj][1] = r[1];
      bf[2 * nj + 1][0] = r[2];
      bf[2 * nj + 1][1] = r[3];
    }
  };

  float acc[C::MI][C::NI][4] = {};
  const int k_tiles = p.cols / C::BK;
  if constexpr (SIZED) {
    // The dependent launch may start once every CTA here has; the weight's first stages are no
    // launch's output, so they load before the wait for the activations' producer. Their
    // cp.async group is the first stage's: the main loop's waits count as before.
    ignis::pdl::launch_dependents();
#pragma unroll
    for (int s = 0; s < C::STAGES - 1; ++s) {
      if (s < k_tiles) load_b(s, s * C::BK);
    }
    ignis::pdl::wait();
#pragma unroll
    for (int s = 0; s < C::STAGES - 1; ++s) {
      if (s < k_tiles) load_a(s, s * C::BK);
      cp_async_commit();
    }
  } else {
#pragma unroll
    for (int s = 0; s < C::STAGES - 1; ++s) {
      if (s < k_tiles) load_stage(s, s * C::BK);
      cp_async_commit();
    }
  }

  for (int kt = 0; kt < k_tiles; ++kt) {
    cp_async_wait<C::STAGES - 2>();
    __syncthreads();
    const int next = kt + C::STAGES - 1;
    if (next < k_tiles) load_stage(next % C::STAGES, next * C::BK);
    cp_async_commit();
    const uint8_t *sa = stage_a(kt % C::STAGES);
    const uint8_t *sb = stage_b(kt % C::STAGES);
    uint32_t af[2][C::MI][4];
    uint32_t bf[2][C::NI][2];
    load_frags(sa, sb, 0, af[0], bf[0]);
#pragma unroll
    for (int ks = 0; ks < C::KSTEPS; ++ks) {
      if (ks + 1 < C::KSTEPS) load_frags(sa, sb, ks + 1, af[(ks + 1) & 1], bf[(ks + 1) & 1]);
#pragma unroll
      for (int mi = 0; mi < C::MI; ++mi) {
#pragma unroll
        for (int ni = 0; ni < C::NI; ++ni) mma_e4m3_mx_unit_f32(acc[mi][ni], af[ks & 1][mi], bf[ks & 1][ni]);
      }
    }
  }
  cp_async_wait<0>();

  const int g = lane >> 2;
  const int t = lane & 3;
  if constexpr (SIZED) {
    // Every scale this thread's outputs take, loaded before the first store (the header's "sized"):
    // the token's for each of its rows, the weight rows' as BF16 pairs (col is even, the scales
    // 256-byte aligned), converted where the plain epilogue converts them.
    float sa[C::MI][2];
#pragma unroll
    for (int mi = 0; mi < C::MI; ++mi) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int row = m0 + warp_m * C::WARP_M + mi * 16 + g + hh * 8;
        sa[mi][hh] = row < p.tokens ? p.a_scale[row] : 0.0f;
      }
    }
    const __nv_bfloat162 zero2 = __floats2bfloat162_rn(0.0f, 0.0f);
    if constexpr (MODE == kYSwiglu) {
      constexpr int NJ = C::NI / 2;
      __nv_bfloat162 gw[NJ], uw[NJ];
#pragma unroll
      for (int nj = 0; nj < NJ; ++nj) {
        const int col = nt * (C::BN / 2) + warp_n * (C::WARP_N / 2) + nj * 8 + 2 * t;
        const bool ok = col < seg.rows;
        gw[nj] = ok ? *reinterpret_cast<const __nv_bfloat162 *>(seg.b_scale + col) : zero2;
        uw[nj] = ok ? *reinterpret_cast<const __nv_bfloat162 *>(p.seg[1].b_scale + col) : zero2;
      }
#pragma unroll
      for (int nj = 0; nj < NJ; ++nj) {
        const int col = nt * (C::BN / 2) + warp_n * (C::WARP_N / 2) + nj * 8 + 2 * t;
        if (col >= seg.rows) continue;
        const float gw0 = __low2float(gw[nj]), gw1 = __high2float(gw[nj]);
        const float uw0 = __low2float(uw[nj]), uw1 = __high2float(uw[nj]);
#pragma unroll
        for (int mi = 0; mi < C::MI; ++mi) {
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int row = m0 + warp_m * C::WARP_M + mi * 16 + g + hh * 8;
            if (row >= p.tokens) continue;
            const float s = sa[mi][hh];
            const float g0 = __fmul_rn(__fmul_rn(acc[mi][2 * nj][2 * hh], s), gw0);
            const float g1 = __fmul_rn(__fmul_rn(acc[mi][2 * nj][2 * hh + 1], s), gw1);
            const float u0 = __fmul_rn(__fmul_rn(acc[mi][2 * nj + 1][2 * hh], s), uw0);
            const float u1 = __fmul_rn(__fmul_rn(acc[mi][2 * nj + 1][2 * hh + 1], s), uw1);
            const std::size_t at = static_cast<std::size_t>(row) * seg.rows + col;
            *reinterpret_cast<__nv_bfloat162 *>(static_cast<__nv_bfloat16 *>(seg.y) + at) =
                __floats2bfloat162_rn(swiglu_value(g0, u0), swiglu_value(g1, u1));
          }
        }
      }
    } else {
      __nv_bfloat162 w[C::NI];
#pragma unroll
      for (int ni = 0; ni < C::NI; ++ni) {
        const int col = n0 + warp_n * C::WARP_N + ni * 8 + 2 * t;
        w[ni] = col < seg.rows ? *reinterpret_cast<const __nv_bfloat162 *>(seg.b_scale + col) : zero2;
      }
#pragma unroll
      for (int ni = 0; ni < C::NI; ++ni) {
        const int col = n0 + warp_n * C::WARP_N + ni * 8 + 2 * t;
        if (col >= seg.rows) continue;
        const float w0 = __low2float(w[ni]), w1 = __high2float(w[ni]);
#pragma unroll
        for (int mi = 0; mi < C::MI; ++mi) {
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int row = m0 + warp_m * C::WARP_M + mi * 16 + g + hh * 8;
            if (row >= p.tokens) continue;
            const float v0 = __fmul_rn(__fmul_rn(acc[mi][ni][2 * hh], sa[mi][hh]), w0);
            const float v1 = __fmul_rn(__fmul_rn(acc[mi][ni][2 * hh + 1], sa[mi][hh]), w1);
            const std::size_t at = static_cast<std::size_t>(row) * seg.rows + col;
            if constexpr (MODE == kYF32) {
              *reinterpret_cast<float2 *>(static_cast<float *>(seg.y) + at) = make_float2(v0, v1);
            } else {
              // GitHub #957: the plain epilogue's BF16 output, the same rounding of the same values.
              *reinterpret_cast<__nv_bfloat162 *>(static_cast<__nv_bfloat16 *>(seg.y) + at) =
                  __floats2bfloat162_rn(v0, v1);
            }
          }
        }
      }
    }
  } else {
  if constexpr (MODE == kYSwiglu) {
    // GitHub #941: n8 tiles 2 nj (gate) and 2 nj + 1 (up) hold the same h columns. Each product is
    // the plain epilogue's fp32 value, h = BF16(swiglu_value(gate, up)) into `y` [tokens][rows].
#pragma unroll
    for (int nj = 0; nj < C::NI / 2; ++nj) {
      const int col = nt * (C::BN / 2) + warp_n * (C::WARP_N / 2) + nj * 8 + 2 * t;
      if (col >= seg.rows) continue;
      const float gw0 = __bfloat162float(seg.b_scale[col]);
      const float gw1 = __bfloat162float(seg.b_scale[col + 1]);
      const float uw0 = __bfloat162float(p.seg[1].b_scale[col]);
      const float uw1 = __bfloat162float(p.seg[1].b_scale[col + 1]);
#pragma unroll
      for (int mi = 0; mi < C::MI; ++mi) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int row = m0 + warp_m * C::WARP_M + mi * 16 + g + hh * 8;
          if (row >= p.tokens) continue;
          const float s = p.a_scale[row];
          const float g0 = __fmul_rn(__fmul_rn(acc[mi][2 * nj][2 * hh], s), gw0);
          const float g1 = __fmul_rn(__fmul_rn(acc[mi][2 * nj][2 * hh + 1], s), gw1);
          const float u0 = __fmul_rn(__fmul_rn(acc[mi][2 * nj + 1][2 * hh], s), uw0);
          const float u1 = __fmul_rn(__fmul_rn(acc[mi][2 * nj + 1][2 * hh + 1], s), uw1);
          const std::size_t at = static_cast<std::size_t>(row) * seg.rows + col;
          *reinterpret_cast<__nv_bfloat162 *>(static_cast<__nv_bfloat16 *>(seg.y) + at) =
              __floats2bfloat162_rn(swiglu_value(g0, u0), swiglu_value(g1, u1));
        }
      }
    }
  }
  // The plain epilogue: none in kYSwiglu's.
#pragma unroll
  for (int ni = 0; ni < (MODE == kYSwiglu ? 0 : C::NI); ++ni) {
    const int col = n0 + warp_n * C::WARP_N + ni * 8 + 2 * t;
    if (col >= seg.rows) continue;
    const float w0 = __bfloat162float(seg.b_scale[col]);
    const float w1 = __bfloat162float(seg.b_scale[col + 1]);
#pragma unroll
    for (int mi = 0; mi < C::MI; ++mi) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int row = m0 + warp_m * C::WARP_M + mi * 16 + g + hh * 8;
        if (row >= p.tokens) continue;
        const float s = p.a_scale[row];
        const float v0 = __fmul_rn(__fmul_rn(acc[mi][ni][2 * hh], s), w0);
        const float v1 = __fmul_rn(__fmul_rn(acc[mi][ni][2 * hh + 1], s), w1);
        const std::size_t at = static_cast<std::size_t>(row) * seg.rows + col;
        if constexpr (MODE == kYF32) {
          *reinterpret_cast<float2 *>(static_cast<float *>(seg.y) + at) = make_float2(v0, v1);
        } else if constexpr (MODE == kYBf16Add) {
          __nv_bfloat162 *yp = reinterpret_cast<__nv_bfloat162 *>(static_cast<__nv_bfloat16 *>(seg.y) + at);
          const float2 r = __bfloat1622float2(*yp);
          *yp = __floats2bfloat162_rn(__fadd_rn(r.x, v0), __fadd_rn(r.y, v1));
        } else {
          *reinterpret_cast<__nv_bfloat162 *>(static_cast<__nv_bfloat16 *>(seg.y) + at) = __floats2bfloat162_rn(v0, v1);
        }
      }
    }
  }
  }  // !SIZED
}

// The kernel's attribute for configuration C (its dynamic shared memory); once per device.
template <class C> cudaError_t gemm_w8a8_set_attributes() {
  cudaError_t err = cudaSuccess;
  for (const void *kernel : {reinterpret_cast<const void *>(gemm_w8a8_kernel<C, kYBf16, false>),
                             reinterpret_cast<const void *>(gemm_w8a8_kernel<C, kYF32, false>),
                             reinterpret_cast<const void *>(gemm_w8a8_kernel<C, kYBf16, true>),
                             reinterpret_cast<const void *>(gemm_w8a8_kernel<C, kYF32, true>),
                             reinterpret_cast<const void *>(gemm_w8a8_kernel<C, kYBf16Add, false>)}) {
    if (err == cudaSuccess) err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
  }
  return err;
}

// The checks of `count` segments (weight payload, rows, y) of one input on configuration C, and the
// kernel's arguments `p` for them: 0, or -1 with the reason recorded.
template <class C>
int32_t gemm_w8a8_args(const char *op, const void *const *weights, const uint32_t *rows, void *const *ys,
                       uint32_t count, uint32_t cols, const void *codes, const float *scales, uint32_t tokens,
                       GemmArgs &p) {
  if (count == 0 || count > static_cast<uint32_t>(kMaxSegments)) {
    return fail(std::string(op) + ": 1.." + std::to_string(kMaxSegments) + " segments");
  }
  if (codes == nullptr || scales == nullptr) return fail(std::string(op) + ": NULL pointer");
  if (tokens == 0) return fail(std::string(op) + ": tokens must be at least 1");
  if (cols == 0 || cols % 64 != 0) return fail(std::string(op) + ": cols must be a positive multiple of 64");
  if (cols % C::BK != 0) {
    return fail(std::string(op) + ": cols must be a multiple of the configuration's " + std::to_string(C::BK));
  }
  if (!aligned(codes, 16) || !aligned(scales, 4)) {
    return fail(std::string(op) + ": codes must be 16-byte aligned and scales 4-byte aligned");
  }
  if (tokens > 0x7FFFFFFFu || cols > 0x7FFFFFFFu) return fail(std::string(op) + ": the shape is too large for one launch");
  uint64_t n_tiles = 0;
  for (uint32_t i = 0; i < count; ++i) {
    if (weights[i] == nullptr || ys[i] == nullptr) return fail(std::string(op) + ": NULL pointer");
    if (rows[i] == 0 || rows[i] % 16 != 0) return fail(std::string(op) + ": rows must be a positive multiple of 16");
    if (!aligned(weights[i], 16) || !aligned(ys[i], 8)) {
      return fail(std::string(op) + ": weight must be 16-byte aligned and y 8-byte aligned");
    }
    if (rows[i] > 0x7FFFFFFFu) return fail(std::string(op) + ": the shape is too large for one launch");
    const uint8_t *w = static_cast<const uint8_t *>(weights[i]);
    const std::size_t scale_at = (static_cast<std::size_t>(rows[i]) * cols + 255) / 256 * 256;
    GemmSegment &seg = p.seg[i];
    seg.b = w;
    seg.b_scale = reinterpret_cast<const __nv_bfloat16 *>(w + scale_at);
    seg.y = ys[i];
    seg.rows = static_cast<int>(rows[i]);
    seg.n_tiles = static_cast<int>((static_cast<uint64_t>(rows[i]) + C::BN - 1) / C::BN);
    n_tiles += static_cast<uint64_t>(seg.n_tiles);
  }
  const uint64_t m_tiles = (static_cast<uint64_t>(tokens) + C::BM - 1) / C::BM;
  if (m_tiles * n_tiles > 0x7FFFFFFFull) return fail(std::string(op) + ": the shape is too large for one launch");
  p.a = static_cast<const uint8_t *>(codes);
  p.a_scale = scales;
  p.segments = static_cast<int>(count);
  p.tokens = static_cast<int>(tokens);
  p.cols = static_cast<int>(cols);
  p.m_tiles = static_cast<int>(m_tiles);
  p.n_tiles = static_cast<int>(n_tiles);
  return 0;
}

// The checks and launch of `count` segments (weight payload, rows, y) of one input on
// configuration C (the caller has prepared it). `y_mode` is a YMode.
template <class C>
int32_t gemm_w8a8_launch_segments(const char *op, const void *const *weights, const uint32_t *rows, void *const *ys,
                                  uint32_t count, uint32_t cols, const void *codes, const float *scales,
                                  uint32_t tokens, int y_mode, void *stream) {
  GemmArgs p{};
  if (gemm_w8a8_args<C>(op, weights, rows, ys, count, cols, codes, scales, tokens, p) != 0) return -1;
  const dim3 grid(static_cast<unsigned>(static_cast<uint64_t>(p.m_tiles) * static_cast<uint64_t>(p.n_tiles)));
  const cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (count == 1 && y_mode == kYBf16) {
    gemm_w8a8_kernel<C, kYBf16, false><<<grid, C::THREADS, C::SMEM, s>>>(p);
  } else if (count == 1 && y_mode == kYF32) {
    gemm_w8a8_kernel<C, kYF32, false><<<grid, C::THREADS, C::SMEM, s>>>(p);
  } else if (y_mode == kYBf16) {
    gemm_w8a8_kernel<C, kYBf16, true><<<grid, C::THREADS, C::SMEM, s>>>(p);
  } else if (y_mode == kYF32) {
    gemm_w8a8_kernel<C, kYF32, true><<<grid, C::THREADS, C::SMEM, s>>>(p);
  } else if (count == 1 && y_mode == kYBf16Add) {
    gemm_w8a8_kernel<C, kYBf16Add, false><<<grid, C::THREADS, C::SMEM, s>>>(p);
  } else {
    return fail(std::string(op) + ": the residual add takes one segment");
  }
  return check_launch(op);
}

// GitHub #941: the checks and launch of one product on configuration C (the caller has prepared
// its kernel), that kernel alone instantiated, in its sized form: kYF32 of one weight into fp32
// `y`, (GitHub #957) kYBf16 into BF16 `y`, or kYSwiglu of a gate (`weights[0]`) and an up
// (`weights[1]`) of the same rows into BF16 h `ys[0]` [tokens][rows], their rows paired
// (paired_row), so its output-row tiles are 2 rows / BN. With `dependent`, a programmatic dependent
// of the launch before it on `stream` (pdl_launch.cuh).
template <class C, int MODE>
int32_t gemm_w8a8_launch_one(const char *op, const void *const *weights, const uint32_t *rows, void *const *ys,
                             uint32_t count, uint32_t cols, const void *codes, const float *scales, uint32_t tokens,
                             bool dependent, void *stream) {
  static_assert(MODE == kYF32 || MODE == kYBf16 || MODE == kYSwiglu,
                "one weight into fp32 or BF16, or the paired SwiGLU");
  if (count != (MODE == kYSwiglu ? 2u : 1u)) {
    return fail(std::string(op) + (MODE == kYSwiglu ? ": the SwiGLU takes a gate and an up" : ": one weight"));
  }
  GemmArgs p{};
  if (gemm_w8a8_args<C>(op, weights, rows, ys, count, cols, codes, scales, tokens, p) != 0) return -1;
  if constexpr (MODE == kYSwiglu) {
    if (rows[0] != rows[1]) return fail(std::string(op) + ": the gate and the up have the same rows");
    // At most the two segments' tiles gemm_w8a8_args held to one launch's grid.
    p.n_tiles = p.seg[0].n_tiles = static_cast<int>((2 * static_cast<uint64_t>(rows[0]) + C::BN - 1) / C::BN);
  }
  const dim3 grid(static_cast<unsigned>(static_cast<uint64_t>(p.m_tiles) * static_cast<uint64_t>(p.n_tiles)));
  const cudaError_t err = ignis::pdl::launch(gemm_w8a8_kernel<C, MODE, false, true>, grid, dim3(C::THREADS), C::SMEM,
                                             static_cast<cudaStream_t>(stream), dependent, p);
  if (err != cudaSuccess) return fail(std::string(op) + ": launch failed: " + cudaGetErrorString(err));
  return check_launch(op);
}

// ignis_image_gemm_w8a8's checks and launch on configuration C (the caller has prepared it).
template <class C>
int32_t gemm_w8a8_launch(const void *weight, uint32_t rows, uint32_t cols, const void *codes, const float *scales,
                         uint32_t tokens, void *y, uint32_t y_f32, void *stream) {
  return gemm_w8a8_launch_segments<C>("ignis_image_gemm_w8a8", &weight, &rows, &y, 1, cols, codes, scales, tokens,
                                      y_f32 != 0 ? kYF32 : kYBf16, stream);
}

}  // namespace
}  // namespace ignis_image

#endif  // IGNIS_IMAGE_FP8_GEMM_KERNEL_CUH
