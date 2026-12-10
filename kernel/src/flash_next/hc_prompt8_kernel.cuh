// ignis kernel leaf -- the hyper-connection mix's 8-bit prompt products, templated on the format
// (OURS; GitHub #943). hc_prompt8.h has the contract and the chains; hc_prompt8_fp8.cu (the sm_120a
// set) instantiates FP8, hc_prompt8_int8.cu (every architecture) INT8. Everything here has internal
// linkage, so each translation unit owns its kernels and its last-CTA counters.
//
//   down   64 rows x 64 outputs a CTA, 2 x 4 warps of 32 x 16, 128-byte K stages (3, cp.async),
//          both operands 8-bit in XOR-swizzled shared rows read by ldmatrix (image_mma.cuh's
//          m16n8k32 fragments, the same for E4M3 and int8). grid (rank / 64, row tiles, split): CTA
//          z runs sub-segments [z * kSegments / split, ..) of K, flushing each sub-segment's
//          accumulator scaled by its stream's activation scale -- into a running sum when it runs
//          them all, into the partials otherwise, where the tile's last CTA (a counter per tile,
//          reset by it) copies them into shared memory a round of sub-segments at a time, every
//          load of a round in flight at once, and sums them in sub-segment order. Then the
//          w_scale, BF16, the activation. It lets its programmatic dependent (the up launch in
//          hc.cu) start at once, so the up CTAs load their first weights during its last CTAs.
//   up     64 rows x 128 weight rows a tile (the four streams of 32 hidden columns, #879's
//          permutation, so a thread's four n8 fragments are the four streams of its two columns
//          and the reduce runs in its registers), 2 x 4 warps of 32 x 32, one weight buffer, so
//          two CTAs share an SM and one's products run beside the other's epilogue. A CTA loads
//          its first weight tile, waits for the down launch (pdl_launch.cuh), quantizes its rows
//          of act per token into shared memory (a warp a row: eight BF16 a lane, the amax by
//          shuffles), then runs a contiguous run of the row tile's weight tiles over them, the
//          next one loading during each epilogue; the runs split hidden / 32 tiles over `groups`
//          CTAs, sized from the SM count so every CTA of a 1,024-row wave is resident at once.
//          rank 256: K in one pass.
// hc_prompt8_reference.cuh holds the kernels as #943 first shipped them, the byte-for-byte oracle.
#pragma once

#include "hc_prompt8.h"
#include "hc_prompt8_quant.cuh"
#include "hc_prompt8_reference.cuh"

#include "../image/image_mma.cuh"
#include "../pdl_launch.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ignis::flash_next::hc_prompt8 {
namespace {

template <bool kInt8> struct Fmt;
template <> struct Fmt<false> {
  using Acc = float;
  __device__ __forceinline__ static void mma(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    ignis_image::mma_e4m3_mx_unit_f32(d, a, b);
  }
  __device__ __forceinline__ static float value(float acc) { return acc; }
  __device__ __forceinline__ static float w_scale(const void *s, int n) {
    return __bfloat162float(static_cast<const __nv_bfloat16 *>(s)[n]);
  }
};
template <> struct Fmt<true> {
  using Acc = int32_t;
  __device__ __forceinline__ static void mma(int32_t (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    ignis_image::mma_s8_s32(d, a, b);
  }
  __device__ __forceinline__ static float value(int32_t acc) { return __int2float_rn(acc); }
  __device__ __forceinline__ static float w_scale(const void *s, int n) { return static_cast<const float *>(s)[n]; }
};

constexpr int kBK = 128;  // K bytes a down stage

// Eight warps a CTA, two CTAs an SM (Nsight Compute, #943: with four warps a CTA, 1.5 warps a
// scheduler waited on their MMA chains and loads, the L2 at half its rate and issue at a tenth).
struct DownTile {
  static constexpr int BM = 64, BN = 64, WM = 2, WN = 4, STAGES = 3;
  static constexpr int THREADS = WM * WN * 32;
  static constexpr int WARP_M = BM / WM, WARP_N = BN / WN;
  static constexpr int MI = WARP_M / 16, NI = WARP_N / 8;
  static constexpr int CHUNKS = kBK / 16, KSTEPS = kBK / 32;
  static constexpr int STAGE_BYTES = (BM + BN) * kBK;
  static constexpr int SMEM = STAGES * STAGE_BYTES;
};

constexpr int kUpRank = 256;  // mix_up's K: Qwen4-35B-A3B's rank

struct UpTile {
  static constexpr int BM = 64, BN = 128, WM = 2, WN = 4;
  static constexpr int THREADS = WM * WN * 32;
  static constexpr int WARP_M = BM / WM, WARP_N = BN / WN;
  static constexpr int MI = WARP_M / 16, NI = WARP_N / 8;
  static constexpr int ROW = kUpRank;  // bytes a shared row, A's and B's
  static constexpr int KSTEPS = kUpRank / 32;
  static constexpr int A_BYTES = BM * ROW, B_BYTES = BN * ROW;
  // One weight buffer: two CTAs an SM in the 100 KB an SM of RTX 30, RTX 40 and RTX 50 cards shares
  // (Nsight Compute, #943: two buffers held one CTA of 8 warps an SM, its products and epilogue in turn).
  static constexpr int SMEM = A_BYTES + B_BYTES + BM * 4;
  static constexpr int CTAS_PER_SM = 2;
};
static_assert(UpTile::WARP_N == 32 && UpTile::NI == 4, "a thread's four n8 fragments are the four streams");
static_assert(UpTile::CTAS_PER_SM * (UpTile::SMEM + 1024) <= 100 * 1024, "two up CTAs fit an SM's shared memory");

// The most tiles one down launch counts on (rank / 64 x row tiles).
constexpr int kMaxTiles = 1024;
__device__ unsigned int g_tile_done[kMaxTiles];

// Byte offset of (row, 16-byte chunk) in shared rows of `row_bytes` bytes (a multiple of 128): the
// chunk's low three bits XOR the row's position in its eight-row ldmatrix group, so ldmatrix's
// eight rows read eight distinct bank groups.
__device__ __forceinline__ int swz(int row, int chunk, int row_bytes) {
  return row * row_bytes + ((chunk ^ (row & 7)) << 4);
}

__device__ __forceinline__ void cp_async16_zfill(void *smem, const void *gmem, bool valid) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void *smem) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(s));
}

__device__ __forceinline__ float bf(float v) { return __bfloat162float(__float2bfloat16(v)); }
__device__ __forceinline__ float sigmoid(float v) { return 1.0F / (1.0F + __expf(-v)); }

// One k32 step of a warp's MI x NI tile: A rows a_row.. (+16 an mi), B rows b_row.. (+16 a pair of
// n8 tiles), at 16-byte chunk `chunk` of their shared rows (row_bytes apart).
template <bool kInt8, int MI, int NI>
__device__ __forceinline__ void k32_step(const uint8_t *sa, const uint8_t *sb, int a_row, int b_row, int a_chunk,
                                         int b_chunk, int row_bytes, typename Fmt<kInt8>::Acc (&acc)[MI][NI][4]) {
  uint32_t af[MI][4];
  uint32_t bfr[NI][2];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) ldsm_x4(af[mi], sa + swz(a_row + mi * 16, a_chunk, row_bytes));
#pragma unroll
  for (int nj = 0; nj < NI / 2; ++nj) {
    uint32_t r[4];
    ldsm_x4(r, sb + swz(b_row + nj * 16, b_chunk, row_bytes));
    bfr[2 * nj][0] = r[0];
    bfr[2 * nj][1] = r[1];
    bfr[2 * nj + 1][0] = r[2];
    bfr[2 * nj + 1][1] = r[3];
  }
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) Fmt<kInt8>::mma(acc[mi][ni], af[mi], bfr[ni]);
  }
}

// mix_down's epilogue for two outputs (col, col + 1) of row t from their running sums.
template <bool kInt8>
__device__ __forceinline__ void down_out(const Down &p, int t, int col, float tot0, float tot1, float streams) {
  const float w0 = Fmt<kInt8>::w_scale(p.w_scales, col);
  const float w1 = Fmt<kInt8>::w_scale(p.w_scales, col + 1);
  const __nv_bfloat162 down = __floats2bfloat162_rn(__fmul_rn(tot0, w0), __fmul_rn(tot1, w1));
  auto *out = reinterpret_cast<__nv_bfloat162 *>(p.act + static_cast<size_t>(t) * p.rank + col);
  if (p.raw) {
    *out = down;
    return;
  }
  // hc.cu's hc_down_activation on the product's BF16 output, as hc_prefill.cu's down_kernel.
  const float d0 = bf(__bfloat162float(down.x) / streams);
  const float d1 = bf(__bfloat162float(down.y) / streams);
  *out = __halves2bfloat162(__float2bfloat16(d0 / (1.0F + __expf(-d0))), __float2bfloat16(d1 / (1.0F + __expf(-d1))));
}

template <bool kInt8>
__global__ void __launch_bounds__(DownTile::THREADS, 2) hc8_down_kernel(const Down p, int split) {
  using T = DownTile;
  using Acc = typename Fmt<kInt8>::Acc;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  // The up launch after it (a programmatic dependent in hc.cu) may start: it reads nothing of this
  // launch's before its wait.
  ignis::pdl::launch_dependents();
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int warp_m = warp / T::WN;
  const int warp_n = warp % T::WN;
  const int g = lane >> 2;
  const int c = lane & 3;
  const int m0 = blockIdx.y * T::BM;
  const int n0 = blockIdx.x * T::BN;
  const int seg_len = p.width / kSegments;
  const int segs = kSegments / split;          // sub-segments this CTA runs
  const int seg0 = blockIdx.z * segs;
  const int seg_tiles = seg_len / kBK;         // K stages a sub-segment
  const int k_tiles = segs * seg_tiles;
  const uint8_t *a_base = p.codes + static_cast<size_t>(seg0) * seg_len;
  const uint8_t *b_base = p.w_codes + static_cast<size_t>(seg0) * seg_len;

  auto stage_a = [&](int s) { return smem_raw + s * T::STAGE_BYTES; };
  auto stage_b = [&](int s) { return smem_raw + s * T::STAGE_BYTES + T::BM * kBK; };
  auto load_stage = [&](int s, int kt) {
    uint8_t *sa = stage_a(s);
    uint8_t *sb = stage_b(s);
    const int k0 = kt * kBK;
#pragma unroll
    for (int i = 0; i < T::BM * T::CHUNKS / T::THREADS; ++i) {
      const int chunk = tid + i * T::THREADS;
      const int row = chunk / T::CHUNKS;
      const int part = chunk % T::CHUNKS;
      const bool ok = m0 + row < p.rows;
      const uint8_t *src = a_base + static_cast<size_t>(ok ? m0 + row : 0) * p.width + k0 + part * 16;
      cp_async16_zfill(sa + swz(row, part, kBK), src, ok);
    }
#pragma unroll
    for (int i = 0; i < T::BN * T::CHUNKS / T::THREADS; ++i) {
      const int chunk = tid + i * T::THREADS;
      const int row = chunk / T::CHUNKS;
      const int part = chunk % T::CHUNKS;
      const uint8_t *src = b_base + static_cast<size_t>(n0 + row) * p.width + k0 + part * 16;
      cp_async16_zfill(sb + swz(row, part, kBK), src, true);
    }
  };
  const int a_row = warp_m * T::WARP_M + (lane & 15);
  const int a_half = lane >> 4;
  const int b_row = warp_n * T::WARP_N + (lane & 7) + ((lane >> 4) << 3);
  const int b_half = (lane >> 3) & 1;

  // The rows this thread's fragments hold: mi, then hh (+8).
  int rows_of[T::MI][2];
#pragma unroll
  for (int mi = 0; mi < T::MI; ++mi) {
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) rows_of[mi][hh] = m0 + warp_m * T::WARP_M + mi * 16 + g + hh * 8;
  }

  // The rows' activation scales, every stream's, loaded before the main loop so a flush waits for none
  // (Nsight Compute, #943: the flush's loads were a tenth of the kernel's stalls).
  float a_scale[T::MI][2][4];
#pragma unroll
  for (int mi = 0; mi < T::MI; ++mi) {
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int t = rows_of[mi][hh];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        a_scale[mi][hh][q] = t < p.rows && q < p.streams ? p.scales[static_cast<size_t>(t) * p.streams + q] : 0.0F;
      }
    }
  }

  Acc acc[T::MI][T::NI][4] = {};
  float tot[T::MI][T::NI][4] = {};
#pragma unroll
  for (int s = 0; s < T::STAGES - 1; ++s) {
    if (s < k_tiles) load_stage(s, s);
    cp_async_commit();
  }
  for (int kt = 0; kt < k_tiles; ++kt) {
    cp_async_wait<T::STAGES - 2>();
    __syncthreads();
    const int next = kt + T::STAGES - 1;
    if (next < k_tiles) load_stage(next % T::STAGES, next);
    cp_async_commit();
    const uint8_t *sa = stage_a(kt % T::STAGES);
    const uint8_t *sb = stage_b(kt % T::STAGES);
#pragma unroll
    for (int ks = 0; ks < T::KSTEPS; ++ks) {
      k32_step<kInt8, T::MI, T::NI>(sa, sb, a_row, b_row, 2 * ks + a_half, 2 * ks + b_half, kBK, acc);
    }
    if ((kt + 1) % seg_tiles == 0) {
      // Sub-segment j's chain is complete: scale it by its stream's activation scale.
      const int j = seg0 + (kt + 1) / seg_tiles - 1;
      const int stream = j * p.streams / kSegments;
#pragma unroll
      for (int mi = 0; mi < T::MI; ++mi) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int t = rows_of[mi][hh];
          float s = 0.0F;
#pragma unroll
          for (int q = 0; q < 4; ++q) s = q == stream ? a_scale[mi][hh][q] : s;
#pragma unroll
          for (int ni = 0; ni < T::NI; ++ni) {
            const float v0 = __fmul_rn(Fmt<kInt8>::value(acc[mi][ni][2 * hh]), s);
            const float v1 = __fmul_rn(Fmt<kInt8>::value(acc[mi][ni][2 * hh + 1]), s);
            acc[mi][ni][2 * hh] = 0;
            acc[mi][ni][2 * hh + 1] = 0;
            if (split == 1) {
              tot[mi][ni][2 * hh] = __fadd_rn(tot[mi][ni][2 * hh], v0);
              tot[mi][ni][2 * hh + 1] = __fadd_rn(tot[mi][ni][2 * hh + 1], v1);
            } else if (t < p.rows) {
              const int col = n0 + warp_n * T::WARP_N + ni * 8 + 2 * c;
              *reinterpret_cast<float2 *>(p.partials + (static_cast<size_t>(j) * p.rows + t) * p.rank + col) =
                  make_float2(v0, v1);
            }
          }
        }
      }
    }
  }
  cp_async_wait<0>();
  const float streams = static_cast<float>(p.streams);
  if (split > 1) {
    // The tile's last CTA sums every sub-segment's partials in order.
    __shared__ int s_last;
    __threadfence();
    __syncthreads();
    const int tile = blockIdx.y * gridDim.x + blockIdx.x;
    if (tid == 0) s_last = atomicAdd(&g_tile_done[tile], 1U) == static_cast<unsigned>(split - 1);
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    // The tile's partials, kRound sub-segments a round, copied into the drained stages (cp.async
    // through L2, as __ldcg read them: every load of a round in flight at once), then added into
    // `tot` from zero in sub-segment order. Nsight Compute (#943) put a sixth of the stall samples on
    // the sum from global memory one output pair at a time, but this form timed no faster (1-3% slower
    // at 4 warps a CTA; not timed apart at 8): a candidate to revert at the next timed session.
    constexpr int kRow = T::BN + 8;  // floats a shared row: a warp's float2 reads hit 32 distinct banks
    constexpr int kRound = 2;
    constexpr int kChunks = T::BN / 4;  // 16-byte chunks a partial row
    static_assert(kSegments % kRound == 0 && kRound * T::BM * kRow * 4 <= T::SMEM, "a round fits the stages");
    auto *sp = reinterpret_cast<float *>(smem_raw);
    for (int j0 = 0; j0 < kSegments; j0 += kRound) {
#pragma unroll
      for (int i = 0; i < kRound * T::BM * kChunks / T::THREADS; ++i) {
        const int chunk = tid + i * T::THREADS;
        const int jj = chunk / (T::BM * kChunks);
        const int row = chunk / kChunks % T::BM;
        const int part = chunk % kChunks;
        const bool ok = m0 + row < p.rows;
        const float *src =
            p.partials + (static_cast<size_t>(j0 + jj) * p.rows + (ok ? m0 + row : 0)) * p.rank + n0 + part * 4;
        cp_async16_zfill(sp + (jj * T::BM + row) * kRow + part * 4, src, ok);
      }
      cp_async_commit();
      cp_async_wait<0>();
      __syncthreads();
#pragma unroll
      for (int jj = 0; jj < kRound; ++jj) {
#pragma unroll
        for (int mi = 0; mi < T::MI; ++mi) {
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int r = warp_m * T::WARP_M + mi * 16 + g + hh * 8;
#pragma unroll
            for (int ni = 0; ni < T::NI; ++ni) {
              const float2 v =
                  *reinterpret_cast<const float2 *>(sp + (jj * T::BM + r) * kRow + warp_n * T::WARP_N + ni * 8 + 2 * c);
              tot[mi][ni][2 * hh] = __fadd_rn(tot[mi][ni][2 * hh], v.x);
              tot[mi][ni][2 * hh + 1] = __fadd_rn(tot[mi][ni][2 * hh + 1], v.y);
            }
          }
        }
      }
      __syncthreads();
    }
    if (tid == 0) g_tile_done[tile] = 0;
  }
#pragma unroll
  for (int mi = 0; mi < T::MI; ++mi) {
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int t = rows_of[mi][hh];
      if (t >= p.rows) continue;
#pragma unroll
      for (int ni = 0; ni < T::NI; ++ni) {
        const int col = n0 + warp_n * T::WARP_N + ni * 8 + 2 * c;
        down_out<kInt8>(p, t, col, tot[mi][ni][2 * hh], tot[mi][ni][2 * hh + 1], streams);
      }
    }
  }
}

template <bool kInt8>
__global__ void __launch_bounds__(UpTile::THREADS, UpTile::CTAS_PER_SM) hc8_up_kernel(const Up p, int groups) {
  using T = UpTile;
  using Acc = typename Fmt<kInt8>::Acc;
  constexpr int kStreams = 4;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  uint8_t *sa = smem_raw;
  uint8_t *sb = smem_raw + T::A_BYTES;
  float *s_scale = reinterpret_cast<float *>(smem_raw + T::A_BYTES + T::B_BYTES);
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int warp_m = warp / T::WN;
  const int warp_n = warp % T::WN;
  const int g = lane >> 2;
  const int c = lane & 3;
  const int m0 = blockIdx.y * T::BM;
  // This CTA's run of the row tile's weight tiles: [first, end) of hidden / 32, one of `groups`
  // contiguous runs whose lengths differ by at most one.
  const int columns = p.hidden / (T::BN / kStreams);
  const int first = static_cast<int>(static_cast<long long>(blockIdx.x) * columns / groups);
  const int end = static_cast<int>(static_cast<long long>(blockIdx.x + 1) * columns / groups);

  auto load_b = [&](int nt) {
    const int h0 = nt * (T::BN / kStreams);
    constexpr int kChunks = T::ROW / 16;
#pragma unroll
    for (int i = 0; i < T::BN * kChunks / T::THREADS; ++i) {
      const int chunk = tid + i * T::THREADS;
      const int l = chunk / kChunks;
      const int part = chunk % kChunks;
      const int row = ((l & 31) >> 3) * p.hidden + h0 + (l >> 5) * 8 + (l & 7);
      cp_async16_zfill(sb + swz(l, part, T::ROW), p.w_codes + static_cast<size_t>(row) * kUpRank + part * 16, true);
    }
  };
  // The weights are the load's: read before the wait. Everything after it reads the down launch's
  // output or the norm's (hc.cu launches this as the down launch's programmatic dependent).
  load_b(first);
  cp_async_commit();
  ignis::pdl::wait();

  // The rows' activations, quantized per token: a warp a row, eight values a lane, the warp's rows'
  // loads all issued first (Nsight Compute, #943: one row at a time, their latency was a tenth of the
  // kernel's stalls).
  constexpr int kWarpRows = T::BM / (T::THREADS / 32);
  uint4 raws[kWarpRows];
#pragma unroll
  for (int i = 0; i < kWarpRows; ++i) {
    const int t = m0 + warp + i * (T::THREADS / 32);
    raws[i] = t < p.rows ? *reinterpret_cast<const uint4 *>(p.act + static_cast<size_t>(t) * kUpRank + lane * 8)
                         : make_uint4(0, 0, 0, 0);
  }
#pragma unroll
  for (int wr = 0; wr < kWarpRows; ++wr) {
    const int r = warp + wr * (T::THREADS / 32);
    const int t = m0 + r;
    float v[8] = {};
    {
      const auto *h = reinterpret_cast<const __nv_bfloat162 *>(&raws[wr]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(h[i]);
        v[2 * i] = f.x;
        v[2 * i + 1] = f.y;
      }
    }
    float amax = 0.0F;
    bool finite = true;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      amax = fmaxf(amax, fabsf(v[i]));
      finite = finite && finite_value(v[i]);
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, m));
    finite = __all_sync(0xFFFFFFFFU, finite);
    const RowScale rs = row_scale<kInt8>(amax, finite);
    uint32_t packed[2] = {0, 0};
    if (t < p.rows) {
#pragma unroll
      for (int i = 0; i < 8; ++i) packed[i / 4] |= static_cast<uint32_t>(code_of<kInt8>(v[i], rs.inverse)) << (8 * (i % 4));
    }
    *reinterpret_cast<uint2 *>(sa + swz(r, lane >> 1, T::ROW) + (lane & 1) * 8) = make_uint2(packed[0], packed[1]);
    if (lane == 0) s_scale[r] = t < p.rows ? rs.scale : 0.0F;
  }

  const int a_row = warp_m * T::WARP_M + (lane & 15);
  const int a_half = lane >> 4;
  const int b_row = warp_n * T::WARP_N + (lane & 7) + ((lane >> 4) << 3);
  const int b_half = (lane >> 3) & 1;
  for (int nt = first; nt < end; ++nt) {
    // The tile's local weight row l is stream (l % 32) / 8's row of hidden column h0 + (l / 32) * 8 + l % 8,
    // so warp_n's fragment ni holds stream ni of the columns h, h + 1. Its epilogue's operands -- the
    // weight scales, the normed values -- are loaded before the products, so their latency hides behind
    // the MMAs (Nsight Compute, #943: loaded in the epilogue, they were most of the kernel's stalls).
    const int h = nt * (T::BN / kStreams) + warp_n * 8 + 2 * c;
    float w0[kStreams], w1[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
      w0[s] = Fmt<kInt8>::w_scale(p.w_scales, s * p.hidden + h);
      w1[s] = Fmt<kInt8>::w_scale(p.w_scales, s * p.hidden + h + 1);
    }
    __nv_bfloat162 nv[T::MI][2][kStreams];
#pragma unroll
    for (int mi = 0; mi < T::MI; ++mi) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int t = m0 + warp_m * T::WARP_M + mi * 16 + g + hh * 8;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
          nv[mi][hh][s] = t < p.rows && p.raw == nullptr
                              ? *reinterpret_cast<const __nv_bfloat162 *>(
                                    p.normed + (static_cast<size_t>(t) * kStreams + s) * p.hidden + h)
                              : __floats2bfloat162_rn(0.0F, 0.0F);
        }
      }
    }
    cp_async_wait<0>();
    __syncthreads();
    Acc acc[T::MI][T::NI][4] = {};
#pragma unroll
    for (int ks = 0; ks < T::KSTEPS; ++ks) {
      k32_step<kInt8, T::MI, T::NI>(sa, sb, a_row, b_row, 2 * ks + a_half, 2 * ks + b_half, T::ROW, acc);
    }
    // Every warp has read the tile's weights: the next tile loads during this one's epilogue.
    __syncthreads();
    if (nt + 1 < end) {
      load_b(nt + 1);
      cp_async_commit();
    }
#pragma unroll
    for (int mi = 0; mi < T::MI; ++mi) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int r = warp_m * T::WARP_M + mi * 16 + g + hh * 8;
        const int t = m0 + r;
        if (t >= p.rows) continue;
        const float a = s_scale[r];
        float sum0 = 0.0F, sum1 = 0.0F;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
          const __nv_bfloat162 up =
              __floats2bfloat162_rn(__fmul_rn(__fmul_rn(Fmt<kInt8>::value(acc[mi][s][2 * hh]), a), w0[s]),
                                    __fmul_rn(__fmul_rn(Fmt<kInt8>::value(acc[mi][s][2 * hh + 1]), a), w1[s]));
          if (p.raw != nullptr) {
            *reinterpret_cast<__nv_bfloat162 *>(p.raw + (static_cast<size_t>(t) * kStreams + s) * p.hidden + h) = up;
            continue;
          }
          // hc.cu's hc_reduce terms, the streams in order, as hc_prefill.cu's up_kernel: each BF16
          // round of the two columns' terms in one paired conversion (the same round to nearest).
          const float2 n = __bfloat1622float2(nv[mi][hh][s]);
          const float2 gate = __bfloat1622float2(
              __floats2bfloat162_rn(sigmoid(__bfloat162float(up.x)), sigmoid(__bfloat162float(up.y))));
          const float2 term = __bfloat1622float2(__floats2bfloat162_rn(gate.x * n.x, gate.y * n.y));
          sum0 += term.x;
          sum1 += term.y;
        }
        if (p.raw == nullptr) {
          *reinterpret_cast<__nv_bfloat162 *>(p.x + static_cast<size_t>(t) * p.hidden + h) =
              __halves2bfloat162(__float2bfloat16(sum0 / static_cast<float>(kStreams)),
                                 __float2bfloat16(sum1 / static_cast<float>(kStreams)));
        }
      }
    }
  }
  // hc.cu's inject_weight for the tile's rows, by the CTAs of the first columns.
  if (blockIdx.x == 0 && p.inject_part != nullptr && p.raw == nullptr) {
    for (int i = tid; i < T::BM * kStreams; i += T::THREADS) {
      const int t = m0 + i / kStreams;
      const int s = i % kStreams;
      if (t >= p.rows) continue;
      const float *part = p.inject_part + static_cast<size_t>(t) * kStreams * kStreams;
      float raw = 0.0F;
      for (int q = 0; q < kStreams; ++q) raw += part[q * kStreams + s];
      const float scaled = bf(bf(raw) / static_cast<float>(kStreams));
      p.inj[static_cast<size_t>(t) * kStreams + s] = bf(2.0F * bf(sigmoid(scaled)));
    }
  }
}

template <bool kInt8> cudaError_t set_attributes() {
  cudaError_t err = cudaFuncSetAttribute(hc8_down_kernel<kInt8>, cudaFuncAttributeMaxDynamicSharedMemorySize, DownTile::SMEM);
  // Two CTAs an SM need the whole carveout (Nsight Compute, #943: the default left room for fewer).
  if (err == cudaSuccess) {
    err = cudaFuncSetAttribute(hc8_down_kernel<kInt8>, cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
  }
  if (err == cudaSuccess) {
    err = cudaFuncSetAttribute(hc8_up_kernel<kInt8>, cudaFuncAttributeMaxDynamicSharedMemorySize, UpTile::SMEM);
  }
  if (err == cudaSuccess) {
    err = cudaFuncSetAttribute(hc8_up_kernel<kInt8>, cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
  }
  return err;
}

// Whether the device holds both kernels' image, and the frozen ones', and takes their attributes.
template <bool kInt8> bool prepare_kernels() {
  cudaFuncAttributes attributes{};
  bool ok = cudaFuncGetAttributes(&attributes, hc8_down_kernel<kInt8>) == cudaSuccess &&
            cudaFuncGetAttributes(&attributes, hc8_up_kernel<kInt8>) == cudaSuccess && set_attributes<kInt8>() == cudaSuccess &&
            reference::prepare_kernels<kInt8>();
  // No image for this device, or no attribute: consumed here, so no later launch check reads it as its own.
  if (!ok) (void)cudaGetLastError();
  return ok;
}

// `reference`: the frozen kernels (hc_prompt8_reference.cuh), `count` then the frozen up's tiles a CTA.
template <bool kInt8> void launch_down_kernel(const Down &p, int32_t split, bool reference, cudaStream_t stream) {
  if (reference) {
    reference::launch_down_kernel<kInt8>(p, split, stream);
    return;
  }
  const dim3 grid(static_cast<uint32_t>(p.rank / DownTile::BN),
                  static_cast<uint32_t>((p.rows + DownTile::BM - 1) / DownTile::BM), static_cast<uint32_t>(split));
  hc8_down_kernel<kInt8><<<grid, DownTile::THREADS, DownTile::SMEM, stream>>>(p, split);
}

template <bool kInt8> void launch_up_kernel(const Up &p, int32_t count, bool reference, cudaStream_t stream) {
  if (reference) {
    reference::launch_up_kernel<kInt8>(p, count, stream);
    return;
  }
  const dim3 grid(static_cast<uint32_t>(count), static_cast<uint32_t>((p.rows + UpTile::BM - 1) / UpTile::BM));
  (void)ignis::pdl::launch(hc8_up_kernel<kInt8>, grid, dim3(UpTile::THREADS), UpTile::SMEM, stream, p.dependent, p,
                           static_cast<int>(count));
}

}  // namespace

// The FP8 translation unit's entries (hc_prompt8_fp8.cu), which the INT8 one's dispatch calls.
namespace fp8_unit {
bool prepare();
void launch_down(const Down &p, int32_t split, bool reference, cudaStream_t stream);
void launch_up(const Up &p, int32_t count, bool reference, cudaStream_t stream);
}  // namespace fp8_unit

}  // namespace ignis::flash_next::hc_prompt8
