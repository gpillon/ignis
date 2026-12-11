// ignis kernel leaf: the FP8 row-scale linear's tiled tensor-core route (GitHub #822) -- OURS
// (kernel/include/ignis_fp8_linear.h). Compiled for the sm_120a set alone (kernel/CMakeLists.txt):
// it is new BF16 tensor-core code, which the full-rate rule keeps off sm_8x, where the portable route
// (fp8_linear.cu's fp8_mma_kernel) runs every call as before.
//
// The portable route computes each output of a call past 8 tokens as one thread's chain: acc = 0;
// for k = 0, 16, ..: acc = mma.m16n8k16 BF16 (x[t][k..k+15], BF16(E4M3(W[n][k..k+15])), acc), fp32
// accumulation, then y = acc * scale[n] and the output's rounding. It runs that chain on 128 tokens x
// 128 outputs a CTA and one CTA an SM (its SwiGLU form's 66 KB epilogue tile sizes the plain form's
// shared memory too), so a call with few output rows or few tokens fills a few SMs: the
// hyper-connection mix's down product [rank][4 x hidden] over a wave of 1,024 rows launched 16 CTAs
// on the RTX 5090's 170 SMs, 42% of the dense FP8 time of a Qwen4-35B-A3B prefill.
//
// This route runs the same chain for every output -- the same operands in the same instruction slots
// (the A fragment from ldmatrix, the B pair widened from the codes exactly as the portable route
// widens them), k in the same order, the same epilogue expressions -- so its bits are the portable
// route's at every width, tile position and chunk boundary; only the tiling differs:
//   128 x 128   2 x 4 warps of 64 x 32, three 32-wide K stages, 48 KB: two CTAs an SM;
//   64 x 64     2 x 2 warps of 32 x 32, four stages, 32 KB;
//   32 x 64     2 x 2 warps of 16 x 32, four stages, 22.5 KB.
// A call takes the largest tile no taller than twice its tokens whose grid gives the SMs at least 0.6
// CTA each, else the smallest (fp8_tiled_pick): the rule that picked the fastest tile of each, within
// noise, among the dense FP8 calls of a Qwen4-35B-A3B chunk of 16, 48, 512, 2,048 and 8,192 tokens and
// a Flash-Next chunk of 2,048 (GitHub #822's sweep). The 128 x 128 tile does the most work an SM
// issue: below 0.6 CTA an SM its idle SMs cost more than a smaller tile's slower inner loop, and a
// tile much taller than the call multiplies padding. The K loop stays rolled: one instantiation a tile
// and output form.
//
// GitHub #956: a call with a wave of the card's passes or more runs the 128 x 128 tile's equal-share
// form (below), the SwiGLU's too, and the products of one x in one launch run it at every width; the
// tiles above run the other calls.
// Deterministic: no atomics, a fixed order per output.

#include "fp8_linear_internal.cuh"
#include "launch_plan.h"
#include "moe_common.cuh"
#include "process_environment.h"

#include <atomic>
#include <stdexcept>
#include <string>

namespace ignis_moe {
namespace {

template <int BM_, int BN_, int WM_, int WN_, int STAGES_, int MIN_CTAS_> struct Tile {
  static constexpr int BM = BM_, BN = BN_, WM = WM_, WN = WN_, STAGES = STAGES_, MIN_CTAS = MIN_CTAS_;
  static constexpr int BK = 32;                       // K a stage
  static constexpr int THREADS = WM * WN * 32;
  static constexpr int WARP_M = BM / WM, WARP_N = BN / WN;
  static constexpr int MI = WARP_M / 16, NI = WARP_N / 8;
  // A shared A row is BK BF16 and 16 bytes (80 bytes: ldmatrix's eight rows on eight bank groups); a
  // B row BK codes and 16 bytes (48: a quad's 16-bit fragment loads on distinct banks).
  static constexpr int A_ROW = BK + 8, B_ROW = BK + 16;
  static constexpr int A_STAGE = BM * A_ROW * 2, B_STAGE = BN * B_ROW;
  static constexpr int SMEM = STAGES * (A_STAGE + B_STAGE);
  static_assert(WARP_M % 16 == 0 && WARP_N % 8 == 0 && MI >= 1 && NI >= 1, "a warp tile is m16 x n8 tiles");
};

using Tile128 = Tile<128, 128, 2, 4, 3, 2>;
using Tile64 = Tile<64, 64, 2, 2, 4, 3>;
using Tile32 = Tile<32, 64, 2, 2, 4, 4>;

__device__ __forceinline__ void cp_async16_zfill(void *smem, const void *gmem, bool valid) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const int bytes = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(bytes));
}

// One tile of a call: tokens [m0, m0 + BM) by outputs [n0, n0 + BN) of the weight `codes` / `scales`
// of `rows` outputs, written to y. GitHub #956: the tile kernel's body, which the equal-share form
// runs for each of its whole passes too.
template <class T, int MODE>
__device__ __forceinline__ void tile_product(const __nv_bfloat16 *__restrict__ x, int tokens, int rows, int cols,
                                             const uint8_t *codes, const __nv_bfloat16 *scales, void *y, int m0, int n0,
                                             unsigned char *smem_raw) {
  auto a_at = [&](int stage, int row, int col) {
    return reinterpret_cast<__nv_bfloat16 *>(smem_raw + stage * (T::A_STAGE + T::B_STAGE)) + row * T::A_ROW + col;
  };
  auto b_at = [&](int stage, int row, int col) {
    return smem_raw + stage * (T::A_STAGE + T::B_STAGE) + T::A_STAGE + row * T::B_ROW + col;
  };
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int warp_m = warp / T::WN;
  const int warp_n = warp % T::WN;

  auto load_stage = [&](int stage, int k0) {
    // A: BM rows x 64 bytes, 16-byte chunks.
    for (int chunk = tid; chunk < T::BM * 4; chunk += T::THREADS) {
      const int row = chunk >> 2;
      const int part = chunk & 3;
      const bool valid = m0 + row < tokens;
      const __nv_bfloat16 *src = x + static_cast<size_t>(valid ? m0 + row : 0) * cols + k0 + part * 8;
      cp_async16_zfill(a_at(stage, row, part * 8), src, valid);
    }
    // B: BN rows x 32 code bytes.
    for (int chunk = tid; chunk < T::BN * 2; chunk += T::THREADS) {
      const int row = chunk >> 1;
      const int part = chunk & 1;
      const bool valid = n0 + row < rows;
      const uint8_t *src = valid ? codes + static_cast<size_t>(n0 + row) * cols + k0 + part * 16 : codes;
      cp_async16_zfill(b_at(stage, row, part * 16), src, valid);
    }
  };

  float acc[T::MI][T::NI][4] = {};
  const int k_steps = cols / T::BK;
#pragma unroll
  for (int s = 0; s < T::STAGES - 1; ++s) {
    if (s < k_steps) load_stage(s, s * T::BK);
    cp_async_commit();
  }
  for (int ks = 0; ks < k_steps; ++ks) {
    cp_async_wait<T::STAGES - 2>();
    __syncthreads();
    const int next = ks + T::STAGES - 1;
    if (next < k_steps) load_stage(next % T::STAGES, next * T::BK);
    cp_async_commit();
    const int st = ks % T::STAGES;
#pragma unroll
    for (int kk = 0; kk < T::BK; kk += 16) {
      uint32_t af[T::MI][4];
#pragma unroll
      for (int mi = 0; mi < T::MI; ++mi) {
        const int r = warp_m * T::WARP_M + mi * 16 + (lane & 15);
        const int c = kk + (lane >> 4) * 8;
        ldmatrix_x4(af[mi], a_at(st, r, c));
      }
#pragma unroll
      for (int ni = 0; ni < T::NI; ++ni) {
        const int n = warp_n * T::WARP_N + ni * 8 + (lane >> 2);
        const int k = kk + 2 * (lane & 3);
        const uint32_t b0 = e4m3x2_to_bf16x2(*reinterpret_cast<const uint16_t *>(b_at(st, n, k)));
        const uint32_t b1 = e4m3x2_to_bf16x2(*reinterpret_cast<const uint16_t *>(b_at(st, n, k + 8)));
#pragma unroll
        for (int mi = 0; mi < T::MI; ++mi) mma_bf16(acc[mi][ni], af[mi], b0, b1);
      }
    }
  }
  cp_async_wait<0>();

  // The portable route's epilogue, output for output.
  const int g = lane >> 2;
  const int c = lane & 3;
#pragma unroll
  for (int ni = 0; ni < T::NI; ++ni) {
    const int col = n0 + warp_n * T::WARP_N + ni * 8 + 2 * c;
    if (col >= rows) continue;
    const float s0 = __bfloat162float(scales[col]);
    const float s1 = __bfloat162float(scales[col + 1]);
#pragma unroll
    for (int mi = 0; mi < T::MI; ++mi) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int t = m0 + warp_m * T::WARP_M + mi * 16 + g + hh * 8;
        if (t >= tokens) continue;
        const float v0 = acc[mi][ni][2 * hh] * s0;
        const float v1 = acc[mi][ni][2 * hh + 1] * s1;
        const size_t at = static_cast<size_t>(t) * rows + col;
        if constexpr (MODE == kYAdd) {
          __nv_bfloat162 *yp = reinterpret_cast<__nv_bfloat162 *>(static_cast<__nv_bfloat16 *>(y) + at);
          const float2 r = __bfloat1622float2(*yp);
          *yp = __floats2bfloat162_rn(__fadd_rn(r.x, v0), __fadd_rn(r.y, v1));
        } else if constexpr (MODE == kYF32) {
          *reinterpret_cast<float2 *>(static_cast<float *>(y) + at) = make_float2(v0, v1);
        } else {
          *reinterpret_cast<__nv_bfloat162 *>(static_cast<__nv_bfloat16 *>(y) + at) = __floats2bfloat162_rn(v0, v1);
        }
      }
    }
  }
}

template <class T, int MODE>
__global__ void __launch_bounds__(T::THREADS, T::MIN_CTAS)
    fp8_mma_tiled_kernel(const __nv_bfloat16 *__restrict__ x, int tokens, int rows, int cols, const uint8_t *codes,
                         const __nv_bfloat16 *scales, void *y) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  tile_product<T, MODE>(x, tokens, rows, cols, codes, scales, y, blockIdx.y * T::BM, blockIdx.x * T::BN, smem_raw);
}

// ---- GitHub #956: the equal-share form ----------------------------------------------------------
//
// A tile a CTA leaves the card's last wave part empty wherever a call's tiles are not a multiple
// of its resident CTAs: at Qwen4-35B-A3B's chunk of 2,048 rows the GDN's qkv and the attention's
// q are 1,024 tiles of 128 x 128 for the RTX 5090's 340 resident CTAs (3.01 waves), the GDN's z
// 512 (1.51) and the out projections 256 (0.75). This form runs the 128 x 128 tile's warps and
// stages on whole waves of equal CTAs, each of which takes an equal share of the call's units, 16
// tokens by a column tile each, about a tile's 8 groups (launch_plan.h, fp8_linear_shares_plan): a
// CTA runs its share as passes of up to 8 consecutive groups of one column tile, each the tile's own
// loop, its outputs stored as its last stage is done.
//
// Each output is the chain the portable route runs for it: the A fragment from ldmatrix, the B
// pair widened from the codes as fp8_mma_kernel widens it, mma.m16n8k16 in k order from 0 to the
// last column, the same epilogue expressions; only which warp and pass run it changes, so its bits
// are the portable route's at every width, share and segment. Warp (m, n) runs the pass's groups
// m, m + 2, .. and the tile's 8-column groups n, n + 4, ..: a pass of fewer groups or a tile of
// fewer columns keeps the four schedulers' tensor pipes evenly loaded, and a warp skips what it
// holds none of.
//
// The SwiGLU form's tile is 64 outputs: column group q holds 8 rows of the gate (q / 4 even) or of
// the up weight (odd), of outputs 8 ((q / 8) 4 + q % 4) on, so a warp's 8-column groups n and
// n + 4 are the gate and the up of the same outputs, and h = silu(gate) * up is formed in the
// warp's registers, as fp8_mma_kernel<1> forms it through shared memory.

constexpr int kSwigluTile = Tile128::BN / 2;  // outputs a SwiGLU tile computes
static_assert(Tile128::BN == ignis::launch_plan::kFp8SharesTileRows && Tile128::BM / 16 == ignis::launch_plan::kFp8SharesPassGroups &&
                  ignis::launch_plan::kFp8SharesGroupTokens == 16,
              "the equal-share form's units and passes, as its launch plan reads them (launch_plan.h)");

// The pass that starts at unit u of a share ending at `end`: its column tile, first group and
// groups (up to a tile's 8, within its band and the share).
struct Pass {
  int tile, group, count;
};

__device__ __forceinline__ Pass pass_at(int u, int end, int groups, int band, int tiles) {
  const int band_units = tiles * band;
  const int b = u / band_units;
  const int height = min(band, groups - b * band);
  const int in_band = u - b * band_units;
  const int tile = in_band / height;
  const int in = in_band - tile * height;
  return Pass{tile, b * band + in, min(min(8, height - in), end - u)};
}

// One stage's products of a warp's first `MA` token groups (m, m + 2, ..) and first `NA` column
// groups (n, n + 4, ..), each output's in the portable route's order. Compiled apart for each count
// (shares_mma_any picks one), so that a group a warp does not hold costs no MMA: a predicated-off
// MMA still occupies the tensor pipe.
template <int MA, int NA>
__device__ __forceinline__ void shares_mma(float (&acc)[Tile128::MI][Tile128::NI][4], const unsigned char *stage,
                                           int warp_m, int warp_n, int lane) {
  using T = Tile128;
  const auto *a = reinterpret_cast<const __nv_bfloat16 *>(stage);
  const uint8_t *b = stage + T::A_STAGE;
#pragma unroll
  for (int kk = 0; kk < T::BK; kk += 16) {
    uint32_t af[MA][4];
#pragma unroll
    for (int mi = 0; mi < MA; ++mi) {
      ldmatrix_x4(af[mi], a + ((2 * mi + warp_m) * 16 + (lane & 15)) * T::A_ROW + kk + (lane >> 4) * 8);
    }
#pragma unroll
    for (int ni = 0; ni < NA; ++ni) {
      const uint8_t *bn = b + ((ni * T::WN + warp_n) * 8 + (lane >> 2)) * T::B_ROW + kk + 2 * (lane & 3);
      const uint32_t b0 = e4m3x2_to_bf16x2(*reinterpret_cast<const uint16_t *>(bn));
      const uint32_t b1 = e4m3x2_to_bf16x2(*reinterpret_cast<const uint16_t *>(bn + 8));
#pragma unroll
      for (int mi = 0; mi < MA; ++mi) mma_bf16(acc[mi][ni], af[mi], b0, b1);
    }
  }
}

template <int MA>
__device__ __forceinline__ void shares_mma_na(int na, float (&acc)[Tile128::MI][Tile128::NI][4], const unsigned char *stage,
                                              int warp_m, int warp_n, int lane) {
  switch (na) {
    case 4: shares_mma<MA, 4>(acc, stage, warp_m, warp_n, lane); break;
    case 3: shares_mma<MA, 3>(acc, stage, warp_m, warp_n, lane); break;
    case 2: shares_mma<MA, 2>(acc, stage, warp_m, warp_n, lane); break;
    case 1: shares_mma<MA, 1>(acc, stage, warp_m, warp_n, lane); break;
    default: break;
  }
}

__device__ __forceinline__ void shares_mma_any(int ma, int na, float (&acc)[Tile128::MI][Tile128::NI][4],
                                               const unsigned char *stage, int warp_m, int warp_n, int lane) {
  switch (ma) {
    case 4: shares_mma_na<4>(na, acc, stage, warp_m, warp_n, lane); break;
    case 3: shares_mma_na<3>(na, acc, stage, warp_m, warp_n, lane); break;
    case 2: shares_mma_na<2>(na, acc, stage, warp_m, warp_n, lane); break;
    case 1: shares_mma_na<1>(na, acc, stage, warp_m, warp_n, lane); break;
    default: break;
  }
}

template <int MODE>
__global__ void __launch_bounds__(Tile128::THREADS, Tile128::MIN_CTAS)
    fp8_mma_shares_kernel(const __nv_bfloat16 *__restrict__ x, int tokens, int cols, const __grid_constant__ Fp8Shares s,
                          int groups, int band, int tiles, int full) {
  using T = Tile128;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto a_at = [&](int stage, int row, int col) {
    return reinterpret_cast<__nv_bfloat16 *>(smem_raw + stage * (T::A_STAGE + T::B_STAGE)) + row * T::A_ROW + col;
  };
  auto b_at = [&](int stage, int row, int col) {
    return smem_raw + stage * (T::A_STAGE + T::B_STAGE) + T::A_STAGE + row * T::B_ROW + col;
  };
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int warp_m = warp / T::WN;
  const int warp_n = warp % T::WN;
  const int outs = s.first[s.count];  // B rows: every segment's, or the SwiGLU's gate (= up) rows
  // fp8_shares_launch holds a call's units under 2^31.
  const int units = tiles * groups;
  const int cta = static_cast<int>(blockIdx.x);
  const int shares = static_cast<int>(gridDim.x) - full;
  const long long rest = units - 8ll * full;
  const int begin = cta < full ? 8 * cta : static_cast<int>(8ll * full + rest * (cta - full) / shares);
  const int end = cta < full ? 8 * cta + 8 : static_cast<int>(8ll * full + rest * (cta - full + 1) / shares);
  if (begin >= end) return;
  const int k_steps = cols / T::BK;

  // Where 8-column group q of a tile's B rows comes from: its codes' first row (nullptr past the
  // call's rows), the segment, the row in it.
  auto group_row = [&](int tile, int q, int &segment, int &row) {
    if constexpr (MODE == kFp8Swiglu) {
      segment = (q >> 2) & 1;
      row = tile * kSwigluTile + ((q >> 3) * 4 + (q & 3)) * 8;
      return row < s.first[1];
    } else {
      const int col = tile * T::BN + q * 8;
      segment = 0;
#pragma unroll
      for (int i = 1; i < kShareSegments; ++i) segment += i < s.count && col >= s.first[i] ? 1 : 0;
      row = col - s.first[segment];
      return col < outs;
    }
  };

  const int g = lane >> 2;
  const int c = lane & 3;
  // The share's passes one after another, each the 128 x 128 tile's loop on its groups: its stages
  // loaded and multiplied as the tiles' are, its outputs stored as the portable route's epilogue
  // stores them.
  for (int u = begin; u < end;) {
    const Pass p = pass_at(u, end, groups, band, tiles);
    u += p.count;
    if constexpr (MODE != kFp8Swiglu) {
      // A whole pass inside one weight: the tile kernel's own body.
      int seg_first = 0, seg_last = 0, row_first = 0, row_last = 0;
      const bool first_ok = group_row(p.tile, 0, seg_first, row_first);
      const bool last_ok = group_row(p.tile, T::BN / 8 - 1, seg_last, row_last);
      if (p.count == T::BM / 16 && first_ok && last_ok && seg_first == seg_last) {
        tile_product<T, MODE>(x, tokens, s.first[seg_first + 1] - s.first[seg_first], cols, s.codes[seg_first],
                              s.scales[seg_first], s.y[seg_first], p.group * 16, row_first, smem_raw);
        // The next pass's first loads overwrite the stages this one read last.
        __syncthreads();
        continue;
      }
    }
    // This thread's two A chunks (their offsets in x) and one B chunk.
    int a_at_x[2];
    bool a_ok[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int chunk = tid + i * T::THREADS;
      const int row = chunk >> 2;
      const int token = p.group * 16 + row;
      a_ok[i] = row < p.count * 16 && token < tokens;
      a_at_x[i] = (a_ok[i] ? token : 0) * cols + (chunk & 3) * 8;
    }
    int segment = 0, first = 0;
    const bool b_ok = group_row(p.tile, tid >> 4, segment, first);
    const uint8_t *b_src =
        b_ok ? s.codes[segment] + static_cast<size_t>(first + ((tid >> 1) & 7)) * cols + (tid & 1) * 16 : s.codes[0];
    auto load_stage = [&](int stage, int k0) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int chunk = tid + i * T::THREADS;
        cp_async16_zfill(a_at(stage, chunk >> 2, (chunk & 3) * 8), x + a_at_x[i] + (a_ok[i] ? k0 : 0), a_ok[i]);
      }
      cp_async16_zfill(b_at(stage, tid >> 1, (tid & 1) * 16), b_src + (b_ok ? k0 : 0), b_ok);
    };
    // How many of its warp's token groups (ma) and column groups (na) the pass holds: the first of
    // each, as the groups go in order.
    const int ma = p.count > warp_m ? min(T::MI, (p.count - warp_m + 1) / 2) : 0;
    int na = 0;
#pragma unroll
    for (int ni = 0; ni < T::NI; ++ni) {
      int seg, row;
      if (group_row(p.tile, ni * T::WN + warp_n, seg, row)) na = ni + 1;
    }

    float acc[T::MI][T::NI][4] = {};
#pragma unroll
    for (int st = 0; st < T::STAGES - 1; ++st) {
      if (st < k_steps) load_stage(st, st * T::BK);
      cp_async_commit();
    }
    for (int ks = 0; ks < k_steps; ++ks) {
      cp_async_wait<T::STAGES - 2>();
      __syncthreads();
      const int next = ks + T::STAGES - 1;
      if (next < k_steps) load_stage(next % T::STAGES, next * T::BK);
      cp_async_commit();
      const unsigned char *stage = smem_raw + (ks % T::STAGES) * (T::A_STAGE + T::B_STAGE);
      if (ma == T::MI && na == T::NI) {
        shares_mma<T::MI, T::NI>(acc, stage, warp_m, warp_n, lane);
      } else {
        shares_mma_any(ma, na, acc, stage, warp_m, warp_n, lane);
      }
    }
    cp_async_wait<0>();
    // The next pass's first loads overwrite the stages this one read last.
    __syncthreads();

    // The pass's outputs, as the portable route's epilogue stores them.
    if constexpr (MODE == kFp8Swiglu) {
      const auto *gate_scales = s.scales[0];
      const auto *up_scales = s.scales[1];
#pragma unroll
      for (int nh = 0; nh < T::NI / 2; ++nh) {
        if (2 * nh >= na) continue;
        const int out = p.tile * kSwigluTile + (nh * T::WN + warp_n) * 8 + 2 * c;
        const float sg0 = __bfloat162float(gate_scales[out]), sg1 = __bfloat162float(gate_scales[out + 1]);
        const float su0 = __bfloat162float(up_scales[out]), su1 = __bfloat162float(up_scales[out + 1]);
#pragma unroll
        for (int mi = 0; mi < T::MI; ++mi) {
          if (mi >= ma) continue;
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int t = (p.group + 2 * mi + warp_m) * 16 + g + hh * 8;
            if (t >= tokens) continue;
            const float h0 = silu(acc[mi][2 * nh][2 * hh] * sg0) * (acc[mi][2 * nh + 1][2 * hh] * su0);
            const float h1 = silu(acc[mi][2 * nh][2 * hh + 1] * sg1) * (acc[mi][2 * nh + 1][2 * hh + 1] * su1);
            *reinterpret_cast<__nv_bfloat162 *>(static_cast<__nv_bfloat16 *>(s.y[0]) + static_cast<size_t>(t) * outs + out) =
                __floats2bfloat162_rn(h0, h1);
          }
        }
      }
    } else {
#pragma unroll
      for (int ni = 0; ni < T::NI; ++ni) {
        if (ni >= na) continue;
        int seg, row;
        group_row(p.tile, ni * T::WN + warp_n, seg, row);
        row += 2 * c;
        const int rows = s.first[seg + 1] - s.first[seg];
        const float s0 = __bfloat162float(s.scales[seg][row]);
        const float s1 = __bfloat162float(s.scales[seg][row + 1]);
#pragma unroll
        for (int mi = 0; mi < T::MI; ++mi) {
          if (mi >= ma) continue;
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int t = (p.group + 2 * mi + warp_m) * 16 + g + hh * 8;
            if (t >= tokens) continue;
            const float v0 = acc[mi][ni][2 * hh] * s0;
            const float v1 = acc[mi][ni][2 * hh + 1] * s1;
            const size_t at = static_cast<size_t>(t) * rows + row;
            if constexpr (MODE == kYAdd) {
              __nv_bfloat162 *yp = reinterpret_cast<__nv_bfloat162 *>(static_cast<__nv_bfloat16 *>(s.y[seg]) + at);
              const float2 r = __bfloat1622float2(*yp);
              *yp = __floats2bfloat162_rn(__fadd_rn(r.x, v0), __fadd_rn(r.y, v1));
            } else if constexpr (MODE == kYF32) {
              *reinterpret_cast<float2 *>(static_cast<float *>(s.y[seg]) + at) = make_float2(v0, v1);
            } else {
              *reinterpret_cast<__nv_bfloat162 *>(static_cast<__nv_bfloat16 *>(s.y[seg]) + at) = __floats2bfloat162_rn(v0, v1);
            }
          }
        }
      }
    }
  }
}

// Per device: 0 not prepared, 1 the image is here, 2 it is not, or the last prepare ran under
// IGNIS_SM120A_ROUTES=0, which keeps the portable route.
std::atomic<int> g_state[kMaxDevices];
std::atomic<uint64_t> g_launches{0};
// GitHub #956: per device, the equal-share form's CTAs an SM, as the runtime reports them at the
// prepare (0 before it): its plan's input beside the device record.
std::atomic<int> g_shares_ctas[kMaxDevices];

// The tiles as fp8_tiled_pick's rule reads them (launch_plan.h's fp8_linear_tile, GitHub #955).
namespace plan = ignis::launch_plan;
static_assert(kTileCount == plan::kFp8LinearTiles && kTile128x128 == plan::kFp8LinearTile128x128 &&
                  kTile64x64 == plan::kFp8LinearTile64x64 && kTile32x64 == plan::kFp8LinearTile32x64,
              "the tiles' order");
static_assert(Tile128::BM == plan::kFp8LinearTileTokens[kTile128x128] &&
                  Tile128::BN == plan::kFp8LinearTileOutputs[kTile128x128] &&
                  Tile64::BM == plan::kFp8LinearTileTokens[kTile64x64] &&
                  Tile64::BN == plan::kFp8LinearTileOutputs[kTile64x64] &&
                  Tile32::BM == plan::kFp8LinearTileTokens[kTile32x64] &&
                  Tile32::BN == plan::kFp8LinearTileOutputs[kTile32x64],
              "the tiles' tokens and outputs");

template <class T> cudaError_t set_attributes() {
  cudaError_t err = cudaSuccess;
  for (const void *kernel : {reinterpret_cast<const void *>(fp8_mma_tiled_kernel<T, kYBf16>),
                             reinterpret_cast<const void *>(fp8_mma_tiled_kernel<T, kYF32>),
                             reinterpret_cast<const void *>(fp8_mma_tiled_kernel<T, kYAdd>)}) {
    if (err == cudaSuccess) err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, T::SMEM);
    // The largest carveout, so that the resident CTAs the tile is built for fit beside each other.
    if (err == cudaSuccess) {
      err = cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    }
  }
  return err;
}

// GitHub #956: the equal-share form's four, as the 128 x 128 tile's.
cudaError_t set_shares_attributes() {
  cudaError_t err = cudaSuccess;
  for (const void *kernel : {reinterpret_cast<const void *>(fp8_mma_shares_kernel<kYBf16>),
                             reinterpret_cast<const void *>(fp8_mma_shares_kernel<kYF32>),
                             reinterpret_cast<const void *>(fp8_mma_shares_kernel<kYAdd>),
                             reinterpret_cast<const void *>(fp8_mma_shares_kernel<kFp8Swiglu>)}) {
    if (err == cudaSuccess) err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Tile128::SMEM);
    if (err == cudaSuccess) {
      err = cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    }
  }
  return err;
}

template <class T, int MODE>
void launch_mode(const __nv_bfloat16 *x, int tokens, int rows, int cols, const uint8_t *codes,
                 const __nv_bfloat16 *scales, void *y, cudaStream_t stream) {
  const dim3 grid((rows + T::BN - 1) / T::BN, (tokens + T::BM - 1) / T::BM);
  fp8_mma_tiled_kernel<T, MODE><<<grid, T::THREADS, T::SMEM, stream>>>(x, tokens, rows, cols, codes, scales, y);
}

template <class T>
void launch_tile(Fp8YMode mode, const __nv_bfloat16 *x, int tokens, int rows, int cols, const uint8_t *codes,
                 const __nv_bfloat16 *scales, void *y, cudaStream_t stream) {
  if (mode == kYAdd) {
    launch_mode<T, kYAdd>(x, tokens, rows, cols, codes, scales, y, stream);
  } else if (mode == kYF32) {
    launch_mode<T, kYF32>(x, tokens, rows, cols, codes, scales, y, stream);
  } else {
    launch_mode<T, kYBf16>(x, tokens, rows, cols, codes, scales, y, stream);
  }
}

}  // namespace

int32_t fp8_tiled_prepare(int device, bool &here) {
  here = false;
  if (device < 0 || device >= kMaxDevices) return fail("fp8_tiled_prepare: device id out of range");
  // GitHub #862: IGNIS_SM120A_ROUTES=0 runs the portable route, as a card without this image does.
  bool routes = true;
  try {
    routes = ignis::sm120a_routes();
  } catch (const std::invalid_argument &e) {
    return fail(std::string("fp8_tiled_prepare: ") + e.what());
  }
  if (!routes) {
    g_state[device].store(2);
    return 0;
  }
  cudaFuncAttributes attributes{};
  if (cudaFuncGetAttributes(&attributes, fp8_mma_tiled_kernel<Tile128, kYBf16>) != cudaSuccess) {
    // No image of the route for this device (cudaErrorNoKernelImageForDevice,
    // cudaErrorInvalidDeviceFunction): consumed here, so no later launch check reads it as its own.
    (void)cudaGetLastError();
    g_state[device].store(2);
    return 0;
  }
  cudaError_t err = set_attributes<Tile128>();
  if (err == cudaSuccess) err = set_attributes<Tile64>();
  if (err == cudaSuccess) err = set_attributes<Tile32>();
  if (err == cudaSuccess) err = set_shares_attributes();
  int shares_ctas = 0;
  if (err == cudaSuccess) {
    err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&shares_ctas, fp8_mma_shares_kernel<kYBf16>, Tile128::THREADS,
                                                        Tile128::SMEM);
  }
  if (err != cudaSuccess) return fail(std::string("fp8_tiled_prepare: ") + cudaGetErrorString(err));
  g_shares_ctas[device].store(shares_ctas);
  g_state[device].store(1);
  here = true;
  return 0;
}

bool fp8_tiled_here(int device) { return device >= 0 && device < kMaxDevices && g_state[device].load() == 1; }

Fp8Tile fp8_tiled_pick(int device, uint32_t rows, uint32_t tokens) {
  plan::DeviceRecord card;
  (void)plan::device_record(device, &card);  // read by ignis_fp8_linear_prepare, before any launch
  return static_cast<Fp8Tile>(plan::fp8_linear_tile(card, rows, tokens));
}

void fp8_tiled_launch(Fp8Tile tile, Fp8YMode mode, const __nv_bfloat16 *x, int tokens, int rows, int cols,
                      const uint8_t *codes, const __nv_bfloat16 *scales, void *y, cudaStream_t stream) {
  if (tile == kTile128x128) {
    launch_tile<Tile128>(mode, x, tokens, rows, cols, codes, scales, y, stream);
  } else if (tile == kTile64x64) {
    launch_tile<Tile64>(mode, x, tokens, rows, cols, codes, scales, y, stream);
  } else {
    launch_tile<Tile32>(mode, x, tokens, rows, cols, codes, scales, y, stream);
  }
  g_launches.fetch_add(1, std::memory_order_relaxed);
}

uint64_t fp8_tiled_launches() { return g_launches.load(std::memory_order_relaxed); }

Fp8SharesPlan fp8_shares_plan(int device, uint32_t b_rows, uint32_t cols, uint32_t tokens, bool swiglu) {
  const int ctas_per_sm = device >= 0 && device < kMaxDevices ? g_shares_ctas[device].load() : 0;
  if (ctas_per_sm <= 0) return Fp8SharesPlan{0, 0, 0, false};
  plan::DeviceRecord card;
  (void)plan::device_record(device, &card);  // read by ignis_fp8_linear_prepare, before any launch
  const plan::Fp8SharesPlan p = plan::fp8_linear_shares_plan(card, ctas_per_sm, b_rows, cols, tokens, swiglu);
  return Fp8SharesPlan{p.ctas, p.full, p.band, p.takes};
}

void fp8_shares_launch(const Fp8SharesPlan &plan, int mode, const __nv_bfloat16 *x, int tokens, int cols,
                       const Fp8Shares &s, cudaStream_t stream) {
  const int groups = (tokens + 15) / 16;
  const int tile = mode == kFp8Swiglu ? kSwigluTile : Tile128::BN;
  const int tiles = (s.first[s.count] + tile - 1) / tile;
  const dim3 grid(static_cast<unsigned>(plan.ctas));
  if (mode == kFp8Swiglu) {
    fp8_mma_shares_kernel<kFp8Swiglu><<<grid, Tile128::THREADS, Tile128::SMEM, stream>>>(x, tokens, cols, s, groups,
                                                                                       plan.band, tiles, plan.full);
  } else if (mode == kYAdd) {
    fp8_mma_shares_kernel<kYAdd><<<grid, Tile128::THREADS, Tile128::SMEM, stream>>>(x, tokens, cols, s, groups, plan.band,
                                                                                  tiles, plan.full);
  } else if (mode == kYF32) {
    fp8_mma_shares_kernel<kYF32><<<grid, Tile128::THREADS, Tile128::SMEM, stream>>>(x, tokens, cols, s, groups, plan.band,
                                                                                  tiles, plan.full);
  } else {
    fp8_mma_shares_kernel<kYBf16><<<grid, Tile128::THREADS, Tile128::SMEM, stream>>>(x, tokens, cols, s, groups,
                                                                                   plan.band, tiles, plan.full);
  }
  g_launches.fetch_add(1, std::memory_order_relaxed);
}

}  // namespace ignis_moe
