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
//          them all; else, for a narrow call's split of kSegments on compute capability 9.0 and
//          later, into its shared memory, the tile's CTAs one cluster, each summing a slice of the
//          tile's rows across the cluster's shared memory in sub-segment order; else into the
//          partials, where the tile's last CTA (a counter per tile, reset by it) copies them into
//          shared memory a round of sub-segments at a time and sums them in sub-segment order. Then
//          the w_scale, BF16, the activation. It lets its programmatic dependent (the up launch in
//          hc.cu) start at once, so the up CTAs load their first weights during its last CTAs.
//          GitHub #958, round 3: the wide forms, 128 (or 64) rows x 128 outputs a tile, a K sub-segment
//          a CTA, the tile's CTAs one cluster (hc8_down_wide_kernel); launch_plan.h's hc8_down_plan picks
//          the form. A wide one may be the norm launch's programmatic dependent (Down::dependent): it
//          loads its first weight stages before its wait.
//   up     64 rows x 128 weight rows a tile (the four streams of 32 hidden columns, #879's
//          permutation, so a thread's four n8 fragments are the four streams of its two columns
//          and the reduce runs in its registers), 2 x 4 warps of 32 x 32, one weight buffer, so
//          two CTAs share an SM and one's products run beside the other's epilogue. A CTA loads
//          its first weight tile, waits for the down launch (pdl_launch.cuh), quantizes its rows
//          of act per token into shared memory (a warp a row: eight BF16 a lane, the amax by
//          shuffles; each row's scale divided out once, by one lane), then runs a contiguous run of
//          the row tile's weight tiles over them, the
//          next one loading during each epilogue; the runs split hidden / 16 half tiles over
//          `groups` CTAs (two halves a tile, a run of odd length ending on a half tile on every warp;
//          GitHub #958), sized from the SM count so every CTA of a 1,024-row wave is resident at once.
//          The reduce reads the normed rows, or (GitHub #958, Up::residual) rebuilds them from the
//          residual, the rows' inverse RMS and the norm's weights, the norm's own expression.
//          rank 256: K in one pass. The reduce's gates by hc_prompt8_gate.cuh (no branch a gate).
//          GitHub #960 (spec #954): with x's FP8 activations (Up::x_codes), each CTA takes its row
//          tile and run by a ticket as it starts, keeps its rows' largest |x| in registers through its
//          epilogues, adds them to the tile's in global memory (the bits' max), loads its run's
//          columns of x back from the L2 and waits for the tile's other CTAs, then writes their
//          codes. Every CTA of the launch is on the card at once (codes_fit: the grid within the CTAs
//          the card holds), so none waits for one that cannot start. The state the CTAs share needs no
//          pass to put it back: the tile's last CTA puts its arrivals back to 0 as it moves the tile's
//          generation on, and every CTA writes its slot whole. That holds while the kernel never lets a
//          dependent start before it ends (no launch_dependents).
//          GitHub #958, round 4: with Down::act_codes the down writes each row's codes and scale over its
//          row of act once (act_codes_tail: the last of the CTAs that write a group of rows reads them back),
//          and the up CTAs load them (cp.async) where each quantized its rows of act itself; on them the
//          up may take a tile of 128 rows x 16 hidden columns (warps 4 x 2 of 32 x 32, the weights read
//          half as often), launch_plan.h's hc8_up_rows deciding; without Up::inject_tail inject_weight is
//          spread over a row tile's CTAs, beside their first loads, with it at the first run's end (round 3's).
//          hc.cu's default route is round 3's (no codes, the tail): the others timed slower on the RTX 5090
//          (hc_prompt8.h's UpForm).
// hc_prompt8_reference.cuh holds the kernels as #943 first shipped them, the byte-for-byte oracle.
#pragma once

#include "hc_prompt8.h"
#include "hc_prompt8_gate.cuh"
#include "hc_prompt8_quant.cuh"
#include "hc_prompt8_reference.cuh"

#include "../image/fp8_quant.cuh"
#include "../image/image_mma.cuh"
#include "../launch_plan.h"
#include "../pdl_launch.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace ignis::flash_next::hc_prompt8 {

// A down launch's form: its split, and whether its split tiles' CTAs sum their partials across a
// cluster (a split of kSegments).
struct DownPlan {
  int32_t split = 1;
  bool cluster = false;
  launch_plan::Hc8DownForm form = launch_plan::Hc8DownForm::Square;  // GitHub #958, round 3
};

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
// scheduler waited on their MMA chains and loads, the L2 at half its rate and issue at a tenth). A
// 64 x 128 tile on 64-byte stages timed slower at every width (#943: its last CTA sums twice
// the partials, 21.9 against 18.1 us a 1,024-row wave).
struct DownTile {
  static constexpr int BM = 64, BN = 64, WM = 2, WN = 4, STAGES = 3, BK = kBK;
  static constexpr int THREADS = WM * WN * 32;
  static constexpr int WARP_M = BM / WM, WARP_N = BN / WN;
  static constexpr int MI = WARP_M / 16, NI = WARP_N / 8;
  static constexpr int CHUNKS = BK / 16, KSTEPS = BK / 32;
  static constexpr int STAGE_BYTES = (BM + BN) * BK;
  static constexpr int SMEM = STAGES * STAGE_BYTES;
};

constexpr int kUpRank = 256;  // mix_up's K: Qwen4-35B-A3B's rank

// kRows 64: 64 rows x 128 weight rows (32 hidden columns of the four streams), warps 2 x 4; GitHub #958, round 4,
// kRows 128: 128 rows x 64 weight rows (16 columns), warps 4 x 2. Each warp 32 x 32 on either: the same MMAs,
// epilogue and registers a warp, the same shared memory a CTA.
template <int kRows> struct UpTileOf {
  static constexpr int BM = kRows, BN = 64 * 128 / kRows, WM = kRows / 32, WN = 8 / WM;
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
using UpTile = UpTileOf<64>;
using UpWideTile = UpTileOf<launch_plan::kHc8UpWideRows>;
static_assert(UpTile::WARP_N == 32 && UpTile::NI == 4 && UpWideTile::WARP_N == 32 && UpWideTile::NI == 4 &&
                  UpWideTile::MI == UpTile::MI && UpWideTile::THREADS == UpTile::THREADS,
              "a thread's four n8 fragments are the four streams, on either tile");
static_assert(UpWideTile::BN / 4 == launch_plan::hc8_up_tile_columns(UpWideTile::BM) &&
                  UpWideTile::CTAS_PER_SM * (UpWideTile::SMEM + 1024) <= 100 * 1024,
              "the 128-row tile's columns are the plan's, two CTAs an SM");
// The launch plans (launch_plan.h, GitHub #958) read these shapes.
static_assert(DownTile::BM == launch_plan::kHc8DownRows && DownTile::BN == launch_plan::kHc8DownOutputs &&
                  kSegments == launch_plan::kHc8Segments && UpTile::BM == launch_plan::kHc8UpRows &&
                  UpTile::BN / 4 == launch_plan::kHc8UpColumns && UpTile::CTAS_PER_SM == launch_plan::kHc8UpCtasPerSm,
              "the 8-bit products' launch plans read the kernels' tiles");
static_assert(UpTile::CTAS_PER_SM * (UpTile::SMEM + 1024) <= 100 * 1024, "two up CTAs fit an SM's shared memory");

// The most tiles one down launch counts on (rank / 64 x row tiles).
constexpr int kMaxTiles = 1024;
__device__ unsigned int g_tile_done[kMaxTiles];

// GitHub #958, round 4: a down launch that writes the up's codes (Down::act_codes) counts, per group of rows its
// CTAs write together (8 rows at least: a cluster CTA's slice of a 64-row tile), the CTAs that wrote the group's
// outputs; the group's last puts its count back to 0. Indexed by the group's first row / 8.
constexpr int kRowGroup = 8;
__device__ unsigned int g_rows_done[kMaxRows / kRowGroup];

// GitHub #960: an up launch's state while it writes x's codes (Up::x_codes): per row tile one count, on a
// line of its own, its generation (the high 32 bits: the times the tile's rows were done, never put back)
// and the CTAs arrived in it (the low 32 bits, put back to 0 by the tile's last CTA in the same add that
// moves the generation on). A variable of the format, so only the unit that writes codes (FP8) holds it:
// 16 x 128 bytes. Each CTA's largest |x| of its tile's rows goes to the call's slots (Up::x_partials).
constexpr int kMaxUpTiles = kMaxRows / UpTile::BM;
struct alignas(128) TileCount {
  unsigned long long v;
};
template <bool kInt8> __device__ TileCount g_up_count[kMaxUpTiles];

__device__ __forceinline__ unsigned long long ld_acquire_gpu(const unsigned long long *p) {
  unsigned long long v;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];\n" : "=l"(v) : "l"(p) : "memory");
  return v;
}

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
// A hint: the 128-byte line of `p` into the SM's L1.
__device__ __forceinline__ void prefetch_l1(const void *p) { asm volatile("prefetch.global.L1 [%0];\n" ::"l"(p)); }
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

// GitHub #958, round 4 (Down::act_codes): called by every thread of a CTA of kWarps warps after its activation
// stores of rows [r0, r0 + kWarps x kWarpRows) of its columns; the last of the launch's gridDim.x column
// tiles to arrive for those rows reads them back from the L2 (a warp a row, eight BF16 values a lane, its rows'
// loads issued first) and writes each row's codes and scale over its first bytes, by the up kernel's prologue:
// amax by fmaxf from 0 and finiteness over the row's rank values, row_scale, code_of (FP8 in pairs,
// e4m3x2_quantize). A row's bytes are read whole before its warp writes any: in place.
template <bool kInt8, int kWarps, int kWarpRows>
__device__ __forceinline__ void act_codes_tail(const Down &p, int r0) {
  __shared__ int s_last_rows;
  __threadfence();
  __syncthreads();
  const int group = r0 / kRowGroup;
  if (threadIdx.x == 0) s_last_rows = atomicAdd(&g_rows_done[group], 1U) + 1U == gridDim.x;
  __syncthreads();
  if (!s_last_rows) return;
  __threadfence();
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  static_assert(kUpRank == 32 * 8, "a row a warp, eight values a lane");
  uint4 raws[kWarpRows];
#pragma unroll
  for (int i = 0; i < kWarpRows; ++i) {
    const int t = r0 + warp + i * kWarps;
    raws[i] = t < p.rows ? __ldcg(reinterpret_cast<const uint4 *>(p.act + static_cast<size_t>(t) * kUpRank) + lane)
                         : make_uint4(0, 0, 0, 0);
  }
#pragma unroll
  for (int i = 0; i < kWarpRows; ++i) {
    const int t = r0 + warp + i * kWarps;
    if (t >= p.rows) continue;
    const auto *h = reinterpret_cast<const __nv_bfloat162 *>(&raws[i]);
    float v[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(h[j]);
      v[2 * j] = f.x;
      v[2 * j + 1] = f.y;
    }
    float amax = 0.0F;
    bool finite = true;
#pragma unroll
    for (int j = 0; j < 8; ++j) finite = finite && finite_value(v[j]);
    // GitHub #971: INT8's codes are the rotated values' (hc_prompt8_quant.cuh).
    if constexpr (kInt8) hadamard128_warp(v);
#pragma unroll
    for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(v[j]));
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, m));
    finite = __all_sync(0xFFFFFFFFU, finite);
    const RowScale rs = row_scale<kInt8>(amax, finite);
    uint32_t packed[2] = {0, 0};
    if constexpr (kInt8) {
#pragma unroll
      for (int j = 0; j < 8; ++j) packed[j / 4] |= static_cast<uint32_t>(code_of<kInt8>(v[j], rs.inverse)) << (8 * (j % 4));
    } else {
#pragma unroll
      for (int j = 0; j < 8; j += 2) {
        packed[j / 4] |= static_cast<uint32_t>(ignis_image::e4m3x2_quantize(v[j], v[j + 1], rs.inverse)) << (8 * (j % 4));
      }
    }
    auto *row = reinterpret_cast<uint8_t *>(p.act + static_cast<size_t>(t) * kUpRank);
    *reinterpret_cast<uint2 *>(row + lane * 8) = make_uint2(packed[0], packed[1]);
    if (lane == 0) *reinterpret_cast<float *>(row + kUpRank) = rs.scale;
  }
  if (threadIdx.x == 0) g_rows_done[group] = 0;
}

// The cluster barrier, from compute capability 9.0 (the down kernel calls these there alone): arrive
// releasing this CTA's shared-memory writes to the cluster (on sm_120 a MEMBAR.ALL.GPU, the ISA's one
// fence for it), or relaxed where nothing is to be released (#943's Nsight Compute capture:
// cooperative_groups' sync fenced at both), then wait.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ void cluster_barrier_release() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void cluster_barrier_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
}
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
  return r;
}
// Two floats at shared-memory address `local` of the cluster's CTA `rank`.
__device__ __forceinline__ float2 cluster_load2(const void *local, uint32_t rank) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(local));
  uint32_t remote;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(remote) : "r"(s), "r"(rank));
  float2 v;
  asm volatile("ld.shared::cluster.v2.f32 {%0, %1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(remote) : "memory");
  return v;
}
#endif

template <bool kInt8, bool kCluster>
__global__ void __launch_bounds__(DownTile::THREADS, 2) hc8_down_kernel(const Down p, int split) {
  using T = DownTile;
  using Acc = typename Fmt<kInt8>::Acc;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
  // No clusters below compute capability 9.0: there the cluster instantiation is the global one, and
  // down_cluster_tiles (0) never launches it.
  constexpr bool kSum = false;
#else
  constexpr bool kSum = kCluster;  // this CTA's split partial meets the others' across its cluster
#endif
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
  const int seg_tiles = seg_len / T::BK;       // K stages a sub-segment
  const int k_tiles = segs * seg_tiles;
  const uint8_t *a_base = p.codes + static_cast<size_t>(seg0) * seg_len;
  const uint8_t *b_base = p.w_codes + static_cast<size_t>(seg0) * seg_len;

  auto stage_a = [&](int s) { return smem_raw + s * T::STAGE_BYTES; };
  auto stage_b = [&](int s) { return smem_raw + s * T::STAGE_BYTES + T::BM * T::BK; };
  auto load_stage = [&](int s, int kt) {
    uint8_t *sa = stage_a(s);
    uint8_t *sb = stage_b(s);
    const int k0 = kt * T::BK;
#pragma unroll
    for (int i = 0; i < T::BM * T::CHUNKS / T::THREADS; ++i) {
      const int chunk = tid + i * T::THREADS;
      const int row = chunk / T::CHUNKS;
      const int part = chunk % T::CHUNKS;
      const bool ok = m0 + row < p.rows;
      const uint8_t *src = a_base + static_cast<size_t>(ok ? m0 + row : 0) * p.width + k0 + part * 16;
      cp_async16_zfill(sa + swz(row, part, T::BK), src, ok);
    }
#pragma unroll
    for (int i = 0; i < T::BN * T::CHUNKS / T::THREADS; ++i) {
      const int chunk = tid + i * T::THREADS;
      const int row = chunk / T::CHUNKS;
      const int part = chunk % T::CHUNKS;
      const uint8_t *src = b_base + static_cast<size_t>(n0 + row) * p.width + k0 + part * 16;
      cp_async16_zfill(sb + swz(row, part, T::BK), src, true);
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
  // The running sum (a CTA that runs every sub-segment), or this CTA's one sub-segment (a cluster's).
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
      k32_step<kInt8, T::MI, T::NI>(sa, sb, a_row, b_row, 2 * ks + a_half, 2 * ks + b_half, T::BK, acc);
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
            if (kSum) {
              tot[mi][ni][2 * hh] = v0;
              tot[mi][ni][2 * hh + 1] = v1;
            } else if (split == 1) {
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
  constexpr int kRow = T::BN + 8;  // floats a shared row of partials: a warp's float2 stores hit 32 distinct banks
  if constexpr (kSum) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    // A split of kSegments, the tile's CTAs one cluster, CTA z (cluster rank z) holding sub-segment z's
    // partial: each puts its partial in its drained stages, then sums rows [rank * BM / kSegments, ..)
    // of the tile from every CTA's shared memory in rank order, from zero, as the last CTA sums the
    // global partials, with no partials through L2 and no last CTA alone: a narrow call's tail (#943,
    // FP8 at 64, 128 and 256 rows: 7.0, 7.1 and 8.3 against 9.0, 9.0 and 9.5 us; from 384
    // rows, where the grid holds two CTAs on some SMs, the global sum is the faster).
    static_assert(T::BM * kRow * 4 <= T::SMEM, "a partial fits the stages");
    static_assert(T::BM / kSegments == T::THREADS / 32 && T::BN == 64, "a warp a row of the CTA's slice, two outputs a lane");
    auto *sp = reinterpret_cast<float *>(smem_raw);
    __syncthreads();  // every warp has read its last stage
#pragma unroll
    for (int mi = 0; mi < T::MI; ++mi) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int r = warp_m * T::WARP_M + mi * 16 + g + hh * 8;
#pragma unroll
        for (int ni = 0; ni < T::NI; ++ni) {
          *reinterpret_cast<float2 *>(sp + r * kRow + warp_n * T::WARP_N + ni * 8 + 2 * c) =
              make_float2(tot[mi][ni][2 * hh], tot[mi][ni][2 * hh + 1]);
        }
      }
    }
    cluster_barrier_release();  // every CTA's partial is in its shared memory
    const int r = static_cast<int>(cluster_rank()) * (T::BM / kSegments) + warp;
    float2 part[kSegments];
#pragma unroll
    for (int j = 0; j < kSegments; ++j) part[j] = cluster_load2(sp + r * kRow + lane * 2, static_cast<uint32_t>(j));
    float sum0 = 0.0F, sum1 = 0.0F;
#pragma unroll
    for (int j = 0; j < kSegments; ++j) {
      sum0 = __fadd_rn(sum0, part[j].x);
      sum1 = __fadd_rn(sum1, part[j].y);
    }
    const int t = m0 + r;
    if (t < p.rows) down_out<kInt8>(p, t, n0 + lane * 2, sum0, sum1, streams);
    cluster_barrier_relaxed();  // no CTA leaves while the cluster reads its shared memory
    if (p.act_codes && !p.raw) {
      act_codes_tail<kInt8, T::THREADS / 32, 1>(p, m0 + static_cast<int>(cluster_rank()) * (T::BM / kSegments));
    }
#endif
    return;
  }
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
    // at 4 warps a CTA; not timed apart at 8); a narrow call sums across a cluster instead from compute
    // capability 9.0.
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
  if (p.act_codes && !p.raw) act_codes_tail<kInt8, T::THREADS / 32, T::BM / (T::THREADS / 32)>(p, m0);
}

// GitHub #958, round 3: the down product's wide tiles, kRows (128 or 64) rows x 128 outputs, warps of
// 32 x 32 (kRows / 32 x 4 of them: 16 or 8), three 128-byte K stages (96 or 72 KiB: one CTA an SM). Each CTA
// runs one K sub-segment, the tile's kSegments CTAs one cluster (cluster rank = sub-segment): each writes its
// partial to the partials, and after the cluster's barrier sums a slice of the tile's rows over them in
// sub-segment order. Against the square tile: a K byte of A is read by 2 CTAs, not 4, and of B by rows /
// kRows, not rows / 64; each warp's k32 step is 8 MMAs on 4 ldmatrix, not 4 on 3 (launch_plan.h's
// hc8_down_smem_per_k); no tile waits for a last CTA. #958's timed session: the 128-row tile on eight warps of
// 64 x 32 took 23.5 us a 1,024-row wave against the square tile's 20.2, its warps waiting on their loads at one
// CTA an SM (long scoreboard 10.5 a issue) and half its stall samples in the cluster's sum across its shared
// memory: sixteen warps of 32 x 32, a row a warp, and the partials through the L2.
template <int kRows> struct WideTile {
  static constexpr int BM = kRows, BN = launch_plan::kHc8WideOutputs, WM = kRows / 32, WN = 4, STAGES = 3, BK = kBK;
  static constexpr int THREADS = WM * WN * 32;
  static constexpr int WARP_M = BM / WM, WARP_N = BN / WN;
  static constexpr int MI = WARP_M / 16, NI = WARP_N / 8;
  static constexpr int CHUNKS = BK / 16, KSTEPS = BK / 32;
  static constexpr int STAGE_BYTES = (BM + BN) * BK;
  static constexpr int SMEM = STAGES * STAGE_BYTES;
  static constexpr int SLICE = BM / kSegments;  // the tile's rows a CTA of the cluster sums
};
static_assert(WideTile<128>::SMEM + 1024 <= 100 * 1024, "a wide CTA fits an SM");
static_assert(WideTile<128>::SLICE % (WideTile<128>::THREADS / 32) == 0 && WideTile<64>::SLICE % (WideTile<64>::THREADS / 32) == 0 &&
                  WideTile<128>::BN == 32 * 4,
              "whole rows of the slice a warp, four outputs a lane");
static_assert(launch_plan::hc8_down_smem_per_k(DownTile::BM, DownTile::BN) ==
                      DownTile::BM + DownTile::BN + DownTile::WN * DownTile::BM + DownTile::WM * DownTile::BN &&
                  launch_plan::hc8_down_smem_per_k(128, 128) ==
                      WideTile<128>::BM + WideTile<128>::BN + WideTile<128>::WN * WideTile<128>::BM +
                          WideTile<128>::WM * WideTile<128>::BN &&
                  launch_plan::hc8_down_smem_per_k(64, 128) ==
                      WideTile<64>::BM + WideTile<64>::BN + WideTile<64>::WN * WideTile<64>::BM + WideTile<64>::WM * WideTile<64>::BN,
              "the plan's shared-memory bytes are the tiles' warps' own");

// grid (rank / 128, row tiles, kSegments), clusters of (1, 1, kSegments). Below compute capability 9.0 (no
// clusters) a trap: the plan never launches it there (launch_plan.h's hc8_down_plan).
template <bool kInt8, int kRows>
__global__ void __launch_bounds__(WideTile<kRows>::THREADS, 1) hc8_down_wide_kernel(const Down p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  using T = WideTile<kRows>;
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
  const int j = blockIdx.z;  // this CTA's sub-segment, its rank in the cluster
  const int seg_len = p.width / kSegments;
  const int k_tiles = seg_len / T::BK;
  const uint8_t *a_base = p.codes + static_cast<size_t>(j) * seg_len;
  const uint8_t *b_base = p.w_codes + static_cast<size_t>(j) * seg_len;

  auto stage_a = [&](int s) { return smem_raw + s * T::STAGE_BYTES; };
  auto stage_b = [&](int s) { return smem_raw + s * T::STAGE_BYTES + T::BM * T::BK; };
  auto load_a = [&](int s, int kt) {
    uint8_t *sa = stage_a(s);
    const int k0 = kt * T::BK;
#pragma unroll
    for (int i = 0; i < T::BM * T::CHUNKS / T::THREADS; ++i) {
      const int chunk = tid + i * T::THREADS;
      const int row = chunk / T::CHUNKS;
      const int part = chunk % T::CHUNKS;
      const bool ok = m0 + row < p.rows;
      const uint8_t *src = a_base + static_cast<size_t>(ok ? m0 + row : 0) * p.width + k0 + part * 16;
      cp_async16_zfill(sa + swz(row, part, T::BK), src, ok);
    }
  };
  auto load_b = [&](int s, int kt) {
    uint8_t *sb = stage_b(s);
    const int k0 = kt * T::BK;
#pragma unroll
    for (int i = 0; i < T::BN * T::CHUNKS / T::THREADS; ++i) {
      const int chunk = tid + i * T::THREADS;
      const int row = chunk / T::CHUNKS;
      const int part = chunk % T::CHUNKS;
      cp_async16_zfill(sb + swz(row, part, T::BK), b_base + static_cast<size_t>(n0 + row) * p.width + k0 + part * 16, true);
    }
  };
  // The weights' first stages before the wait: they are the load's (hc.cu launches this as the norm
  // launch's programmatic dependent); the codes and their scales, the norm's, after it. The first commit
  // group holds both stages' weights and stage 0's codes.
#pragma unroll
  for (int s = 0; s < T::STAGES - 1; ++s) {
    if (s < k_tiles) load_b(s, s);
  }
  ignis::pdl::wait();
#pragma unroll
  for (int s = 0; s < T::STAGES - 1; ++s) {
    if (s < k_tiles) load_a(s, s);
    cp_async_commit();
  }
  // The rows' activation scales of this sub-segment's stream, loaded before the main loop.
  const int stream = j * p.streams / kSegments;
  float a_scale[T::MI][2];
#pragma unroll
  for (int mi = 0; mi < T::MI; ++mi) {
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int t = m0 + warp_m * T::WARP_M + mi * 16 + g + hh * 8;
      a_scale[mi][hh] = t < p.rows ? p.scales[static_cast<size_t>(t) * p.streams + stream] : 0.0F;
    }
  }
  const int a_row = warp_m * T::WARP_M + (lane & 15);
  const int a_half = lane >> 4;
  const int b_row = warp_n * T::WARP_N + (lane & 7) + ((lane >> 4) << 3);
  const int b_half = (lane >> 3) & 1;
  Acc acc[T::MI][T::NI][4] = {};
  for (int kt = 0; kt < k_tiles; ++kt) {
    cp_async_wait<T::STAGES - 2>();
    __syncthreads();
    const int next = kt + T::STAGES - 1;
    if (next < k_tiles) {
      load_a(next % T::STAGES, next);
      load_b(next % T::STAGES, next);
    }
    cp_async_commit();
    const uint8_t *sa = stage_a(kt % T::STAGES);
    const uint8_t *sb = stage_b(kt % T::STAGES);
#pragma unroll
    for (int ks = 0; ks < T::KSTEPS; ++ks) {
      k32_step<kInt8, T::MI, T::NI>(sa, sb, a_row, b_row, 2 * ks + a_half, 2 * ks + b_half, T::BK, acc);
    }
  }
  cp_async_wait<0>();
  // The sub-segment's chain is complete: scaled by its stream's activation scale, into the partials (fp32
  // [kSegments][rows][rank], the square form's global layout), then the cluster's barrier, its release and
  // acquire ordering them for the cluster's CTAs. #958's timed session: summed across the cluster's shared
  // memory instead, the remote loads (64 KiB a CTA) held half the kernel's stall samples (lg throttle 9.9, long
  // scoreboard 11.5 a issue at sixteen warps): through the L2 they are coalesced 16-byte loads.
#pragma unroll
  for (int mi = 0; mi < T::MI; ++mi) {
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int t = m0 + warp_m * T::WARP_M + mi * 16 + g + hh * 8;
      const float s = a_scale[mi][hh];
      if (t >= p.rows) continue;
#pragma unroll
      for (int ni = 0; ni < T::NI; ++ni) {
        const int col = n0 + warp_n * T::WARP_N + ni * 8 + 2 * c;
        __stcg(reinterpret_cast<float2 *>(p.partials + (static_cast<size_t>(j) * p.rows + t) * p.rank + col),
               make_float2(__fmul_rn(Fmt<kInt8>::value(acc[mi][ni][2 * hh]), s),
                           __fmul_rn(Fmt<kInt8>::value(acc[mi][ni][2 * hh + 1]), s)));
      }
    }
  }
  cluster_barrier_release();  // every CTA's partial is in the L2
  // This CTA sums rows [rank * SLICE, ..) of the tile over the sub-segments in order, from zero, as the square
  // kernel's last CTA sums them; a row a warp, four outputs a lane, every sub-segment's load in flight at once.
  const float streams = static_cast<float>(p.streams);
  constexpr int kWarpRows = T::SLICE / (T::THREADS / 32);
#pragma unroll
  for (int i = 0; i < kWarpRows; ++i) {
    const int r = static_cast<int>(cluster_rank()) * T::SLICE + warp * kWarpRows + i;
    const int t = m0 + r;
    if (t >= p.rows) continue;
    float4 part[kSegments];
#pragma unroll
    for (int q = 0; q < kSegments; ++q) {
      part[q] = __ldcg(reinterpret_cast<const float4 *>(p.partials + (static_cast<size_t>(q) * p.rows + t) * p.rank + n0 +
                                                        lane * 4));
    }
    float sum[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
    for (int q = 0; q < kSegments; ++q) {
      sum[0] = __fadd_rn(sum[0], part[q].x);
      sum[1] = __fadd_rn(sum[1], part[q].y);
      sum[2] = __fadd_rn(sum[2], part[q].z);
      sum[3] = __fadd_rn(sum[3], part[q].w);
    }
    down_out<kInt8>(p, t, n0 + lane * 4, sum[0], sum[1], streams);
    down_out<kInt8>(p, t, n0 + lane * 4 + 2, sum[2], sum[3], streams);
  }
  if (p.act_codes && !p.raw) act_codes_tail<kInt8, T::THREADS / 32, kWarpRows>(p, m0 + static_cast<int>(cluster_rank()) * T::SLICE);
#else
  __trap();
#endif
}

// kRebuild (GitHub #958): the reduce's normed values rebuilt from the residual (Up::residual), each
// (row, stream)'s inverse RMS and the norm's weights, by hc.cu's norm_stream_of expression; else read
// from Up::normed. kCodes (GitHub #960): x's FP8 activations written too (Up::x_codes). kActCodes (GitHub #958,
// round 4): the rows' codes and scales loaded as the down wrote them in `act` (Up::act_codes), not quantized
// here; kRows the tile's rows (UpTileOf), 128 on the down's codes alone, x's codes on 64 alone.
template <bool kInt8, bool kRebuild, bool kCodes, bool kActCodes, int kRows>
__global__ void __launch_bounds__(UpTileOf<kRows>::THREADS, UpTileOf<kRows>::CTAS_PER_SM) hc8_up_kernel(const Up p, int groups,
                                                                                                       int granule) {
  using T = UpTileOf<kRows>;
  static_assert(kRows == 64 || (kRows == 128 && kActCodes && !kCodes), "the 128-row tile on the down's codes, no x codes");
  using Acc = typename Fmt<kInt8>::Acc;
  constexpr int kStreams = 4;
  constexpr int kHalf = T::BN / kStreams / 2;  // hidden columns a half tile
  extern __shared__ __align__(128) unsigned char smem_raw[];
  uint8_t *sa = smem_raw;
  uint8_t *sb = smem_raw + T::A_BYTES;
  float *s_scale = reinterpret_cast<float *>(smem_raw + T::A_BYTES + T::B_BYTES);
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int c = lane & 3;
  // The CTA's row tile and run: its grid position.
  const int tile_y = static_cast<int>(blockIdx.y);
  const int run = static_cast<int>(blockIdx.x);
  // GitHub #960, kCodes: the tile's generation before this CTA arrives (thread 0's), read now: it moves only
  // once every CTA of the tile has arrived, this one among them.
  [[maybe_unused]] unsigned int generation = 0;
  if constexpr (kCodes) {
    if (tid == 0) generation = static_cast<unsigned int>(ld_acquire_gpu(&g_up_count<kInt8>[tile_y].v) >> 32);
  }
  const int m0 = tile_y * T::BM;
  // This CTA's run of the row tile's half tiles (16 hidden columns of the four streams): [first, end)
  // of hidden / 16, one of `groups` contiguous runs whose lengths differ by at most one (GitHub #958:
  // in half tiles, so the runs of a wide call differ by half a tile where they differed by a whole
  // one, #943's capture: 3.05 tiles a CTA against the longest run's 4). The run is taken two halves
  // at a time, as one tile of 32 columns; a run of odd length ends on a half tile (`tile` below).
  // `granule` 2 (Up::whole_runs) splits the runs in whole tiles, as #943 did.
  const int units = p.hidden / kHalf / granule;
  const int first = static_cast<int>(static_cast<long long>(run) * units / groups) * granule;
  const int end = static_cast<int>(static_cast<long long>(run + 1) * units / groups) * granule;

  // The tile from half tile `u`: 32 columns, or 16 where the run ends after one half.
  auto load_b = [&](int u) {
    const int h0 = u * kHalf;
    const int rows = u + 1 < end ? T::BN : T::BN / 2;
    constexpr int kChunks = T::ROW / 16;
#pragma unroll
    for (int i = 0; i < T::BN * kChunks / T::THREADS; ++i) {
      const int chunk = tid + i * T::THREADS;
      const int l = chunk / kChunks;
      const int part = chunk % kChunks;
      if (l >= rows) continue;
      const int row = ((l & 31) >> 3) * p.hidden + h0 + (l >> 5) * 8 + (l & 7);
      cp_async16_zfill(sb + swz(l, part, T::ROW), p.w_codes + static_cast<size_t>(row) * kUpRank + part * 16, true);
    }
  };
  // The weights are the load's: read before the wait. Everything after it reads the down launch's
  // output or the norm's (hc.cu launches this as the down launch's programmatic dependent).
  if (first < end) load_b(first);
  cp_async_commit();
  ignis::pdl::wait();
  if constexpr (kRebuild) {
    // GitHub #958: the epilogues' inverse RMS of the tile's rows and the run's norm weights fetched into
    // the L1 now, so no epilogue waits on the L2 for them (Nsight Compute, #958: long scoreboard 1.9 ->
    // 3.0 a issue with them loaded in the epilogues). After the wait: the norm launch wrote the first.
    const int lane_line = tid - 32;
    if (tid < T::BM / 8 && m0 + tid * 8 < p.rows) {
      prefetch_l1(p.inv_rms + static_cast<size_t>(m0 + tid * 8) * kStreams);
    } else if (lane_line >= 0 && lane_line < kStreams * 4) {
      // Each stream's run of columns: at most 7 half tiles, 224 bytes, 3 lines from the first one's.
      const auto *row = reinterpret_cast<const char *>(p.norm_w + static_cast<size_t>(lane_line / 4) * p.hidden);
      const auto from = reinterpret_cast<std::uintptr_t>(row + first * kHalf * 2) & ~std::uintptr_t{127};
      const auto line = from + static_cast<std::uintptr_t>(lane_line % 4) * 128;
      if (line < reinterpret_cast<std::uintptr_t>(row + end * kHalf * 2)) prefetch_l1(reinterpret_cast<const void *>(line));
    }
  }

  // GitHub #958, round 4: hc.cu's inject_weight for the tile's rows, each (row, stream) by one CTA of the row
  // tile, a share of them each (in order of their runs), its loads in flight beside the prologue's; with
  // Up::inject_tail, round 3's: by the CTAs of the first run after their products (below).
  const auto inject_weights = [&](int from, int to) {
    if (p.inject_part == nullptr || p.raw != nullptr) return;
    for (int i = from + tid; i < to; i += T::THREADS) {
      const int t = m0 + i / kStreams;
      const int s = i % kStreams;
      if (t >= p.rows) continue;
      const float *part = p.inject_part + static_cast<size_t>(t) * kStreams * kStreams;
      float raw = 0.0F;
      for (int q = 0; q < kStreams; ++q) raw += part[q * kStreams + s];
      const float scaled = bf(bf(raw) / static_cast<float>(kStreams));
      p.inj[static_cast<size_t>(t) * kStreams + s] = bf(2.0F * bf(sigmoid(scaled)));
    }
  };
  constexpr int kItems = T::BM * kStreams;
  const int share = (kItems + groups - 1) / groups;
  const auto inject_share = [&] { inject_weights(min(run * share, kItems), min((run + 1) * share, kItems)); };
  if constexpr (kActCodes) {
    // GitHub #958, round 4: the rows' codes and scales as the down wrote them over each row of act (rank
    // codes, then the fp32 scale), into the swizzled rows the quantize below writes; a row past the call's
    // zero codes and scale, as there.
    const auto *rows_in = reinterpret_cast<const uint8_t *>(p.act);
    constexpr int kChunks = T::ROW / 16;
    constexpr size_t kRowBytes = kUpRank * sizeof(__nv_bfloat16);
#pragma unroll
    for (int i = 0; i < T::BM * kChunks / T::THREADS; ++i) {
      const int chunk = tid + i * T::THREADS;
      const int r = chunk / kChunks;
      const int part = chunk % kChunks;
      const bool ok = m0 + r < p.rows;
      cp_async16_zfill(sa + swz(r, part, T::ROW), rows_in + static_cast<size_t>(ok ? m0 + r : 0) * kRowBytes + part * 16, ok);
    }
    cp_async_commit();
    if (tid < T::BM) {
      s_scale[tid] = m0 + tid < p.rows ? *reinterpret_cast<const float *>(rows_in + static_cast<size_t>(m0 + tid) * kRowBytes + kUpRank)
                                       : 0.0F;
    }
    if (!p.inject_tail) inject_share();
  } else {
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
    if (!p.inject_tail) inject_share();
    const auto values = [&](int wr, float (&v)[8]) {
      const auto *h = reinterpret_cast<const __nv_bfloat162 *>(&raws[wr]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(h[i]);
        v[2 * i] = f.x;
        v[2 * i + 1] = f.y;
      }
    };
    // Each row's amax and finiteness (the warp's rows' chains interleave: no division in them), lane wr
    // keeping row wr's; then each row's scale divided out once, by its lane (Nsight Compute, #943: the
    // 32 lanes divided every row in turn, a branch each, the prologue a quarter of the instructions).
    float row_amax = 0.0F;
    bool row_finite = true;
#pragma unroll
    for (int wr = 0; wr < kWarpRows; ++wr) {
      float v[8];
      values(wr, v);
      float amax = 0.0F;
      bool finite = true;
#pragma unroll
      for (int i = 0; i < 8; ++i) finite = finite && finite_value(v[i]);
      // GitHub #971: INT8's codes are the rotated values' (hc_prompt8_quant.cuh), a row's finiteness its own.
      if constexpr (kInt8) hadamard128_warp(v);
#pragma unroll
      for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
#pragma unroll
      for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, m));
      finite = __all_sync(0xFFFFFFFFU, finite);
      if (lane == wr) {
        row_amax = amax;
        row_finite = finite;
      }
    }
    static_assert(kWarpRows <= 32, "a lane a row");
    const RowScale mine = row_scale<kInt8>(row_amax, row_finite);
#pragma unroll
    for (int wr = 0; wr < kWarpRows; ++wr) {
      const int r = warp + wr * (T::THREADS / 32);
      const int t = m0 + r;
      const float inverse = __shfl_sync(0xFFFFFFFFU, mine.inverse, wr);
      const float scale = __shfl_sync(0xFFFFFFFFU, mine.scale, wr);
      float v[8];
      values(wr, v);
      if constexpr (kInt8) hadamard128_warp(v);
      uint32_t packed[2] = {0, 0};
      if (t < p.rows) {
        if constexpr (kInt8) {
#pragma unroll
          for (int i = 0; i < 8; ++i) packed[i / 4] |= static_cast<uint32_t>(code_of<kInt8>(v[i], inverse)) << (8 * (i % 4));
        } else {
          // Two codes a conversion, the first in the low byte: code_of's conversion, paired.
#pragma unroll
          for (int i = 0; i < 8; i += 2) {
            packed[i / 4] |= static_cast<uint32_t>(ignis_image::e4m3x2_quantize(v[i], v[i + 1], inverse)) << (8 * (i % 4));
          }
        }
      }
      *reinterpret_cast<uint2 *>(sa + swz(r, lane >> 1, T::ROW) + (lane & 1) * 8) = make_uint2(packed[0], packed[1]);
      if (lane == 0) s_scale[r] = t < p.rows ? scale : 0.0F;
    }
  }

  const int a_half = lane >> 4;
  const int b_half = (lane >> 3) & 1;
  int u = first;  // the run's next half tile: the tile after the current one loads during its epilogue
  // One tile of the run: kMi 2, 32 columns (128 weight rows), the warps 2 x 4 of 32 x 32; kMi 1, a half
  // tile of 16 columns (64 weight rows), the warps 4 x 2 of 16 x 32, so its time is half a tile's on
  // every warp. Either way each warp's four n8 fragments are the four streams of its two columns, and
  // an output's m16 and n8 positions and k32 steps are those of the full tile: the same bits. The 128-row
  // tile (GitHub #958, round 4): 16 columns (64 weight rows) on 4 x 2 warps of 32 x 32, a half tile of 8
  // (32) on 8 x 1 of 16 x 32.
  const auto tile = [&](auto mi_of, int h0) {
    constexpr int kMi = decltype(mi_of)::value;
    constexpr int kWn = kMi == T::MI ? T::WN : T::WN / 2;
    constexpr int kWarpM = 16 * kMi;
    const int wm = warp / kWn;
    const int wn = warp % kWn;
    // The review of spec #954: on the INT8 kernel the lane's shared-memory rows are made opaque to the
    // compiler at each tile, so the MMAs' ldmatrix addresses (both tile shapes' sets) are computed at each
    // tile, not held across the run: held, they spilled its 128 registers 60 bytes a thread on sm_86 (88-92
    // on the act-codes forms), now none. Addresses only: the same bits. The FP8 kernel's code is as it was.
    int lane_rows = lane;
    if constexpr (kInt8) asm volatile("" : "+r"(lane_rows));
    const int a_row = wm * kWarpM + (lane_rows & 15);
    const int b_row = wn * T::WARP_N + (lane_rows & 7) + ((lane_rows >> 4) << 3);
    // The tile's local weight row l is stream (l % 32) / 8's row of hidden column h0 + (l / 32) * 8 + l % 8,
    // so warp wn's fragment ni holds stream ni of the columns h, h + 1. Its epilogue's operands -- the
    // weight scales, the normed values (or the residual they are rebuilt from, read through the L2 alone
    // so the L1 keeps the inverse RMS and the norm's weights) -- are loaded before the products, so their
    // latency hides behind the MMAs (Nsight Compute, #943: loaded in the epilogue, they were most of the
    // kernel's stalls).
    const int h = h0 + wn * 8 + 2 * c;
    float w0[kStreams], w1[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
      w0[s] = Fmt<kInt8>::w_scale(p.w_scales, s * p.hidden + h);
      w1[s] = Fmt<kInt8>::w_scale(p.w_scales, s * p.hidden + h + 1);
    }
    __nv_bfloat162 nv[kMi][2][kStreams];
#pragma unroll
    for (int mi = 0; mi < kMi; ++mi) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int t = m0 + wm * kWarpM + mi * 16 + g + hh * 8;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
          const size_t at = (static_cast<size_t>(t) * kStreams + s) * p.hidden + h;
          if (t >= p.rows || p.raw != nullptr) {
            nv[mi][hh][s] = __floats2bfloat162_rn(0.0F, 0.0F);
          } else if constexpr (kRebuild) {
            nv[mi][hh][s] = __ldcg(reinterpret_cast<const __nv_bfloat162 *>(p.residual + at));
          } else {
            nv[mi][hh][s] = *reinterpret_cast<const __nv_bfloat162 *>(p.normed + at);
          }
        }
      }
    }
    cp_async_wait<0>();
    __syncthreads();
    Acc acc[kMi][T::NI][4] = {};
#pragma unroll
    for (int ks = 0; ks < T::KSTEPS; ++ks) {
      k32_step<kInt8, kMi, T::NI>(sa, sb, a_row, b_row, 2 * ks + a_half, 2 * ks + b_half, T::ROW, acc);
    }
    // Every warp has read the tile's weights: the next tile loads during this one's epilogue.
    __syncthreads();
    if (u < end) {
      load_b(u);
      cp_async_commit();
    }
    // GitHub #958: the rebuilt normed values' factors for the warp's columns h, h + 1 of each stream:
    // 1 + w, as norm_stream_of takes it.
    [[maybe_unused]] float n0[kStreams], n1[kStreams];
    if constexpr (kRebuild) {
#pragma unroll
      for (int s = 0; s < kStreams; ++s) {
        const float2 wv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(p.norm_w + s * p.hidden + h));
        n0[s] = 1.0F + wv.x;
        n1[s] = 1.0F + wv.y;
      }
    }
#pragma unroll
    for (int mi = 0; mi < kMi; ++mi) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        // Every lane runs its rows, those past p.rows too (zero codes and scales), so the warp takes
        // its gates together; only the stores watch p.rows.
        const int r = wm * kWarpM + mi * 16 + g + hh * 8;
        const int t = m0 + r;
        const float a = s_scale[r];
        // GitHub #958: the row's normed values, bf16(v * inv * (1 + w)) of its residual v as hc.cu's
        // norm_stream_of rounds them; a row past p.rows has a zero residual and so zero values.
        if constexpr (kRebuild) {
          float inv[kStreams] = {};
          if (t < p.rows) {
            const float4 q = *reinterpret_cast<const float4 *>(p.inv_rms + static_cast<size_t>(t) * kStreams);
            inv[0] = q.x;
            inv[1] = q.y;
            inv[2] = q.z;
            inv[3] = q.w;
          }
#pragma unroll
          for (int s = 0; s < kStreams; ++s) {
            const float2 v = __bfloat1622float2(nv[mi][hh][s]);
            nv[mi][hh][s] = __floats2bfloat162_rn(v.x * inv[s] * n0[s], v.y * inv[s] * n1[s]);
          }
        }
        __nv_bfloat162 up[kStreams];
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
          up[s] = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(Fmt<kInt8>::value(acc[mi][s][2 * hh]), a), w0[s]),
                                        __fmul_rn(__fmul_rn(Fmt<kInt8>::value(acc[mi][s][2 * hh + 1]), a), w1[s]));
        }
        if (p.raw != nullptr) {
          if (t < p.rows) {
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
              *reinterpret_cast<__nv_bfloat162 *>(p.raw + (static_cast<size_t>(t) * kStreams + s) * p.hidden + h) = up[s];
            }
          }
          continue;
        }
        // hc.cu's hc_reduce terms, the streams in order, as hc_prefill.cu's up_kernel: the gates by
        // hc_prompt8_gate.cuh, bit for bit hc.cu's with no branch a gate (Nsight Compute, #943: the
        // IEEE division's branch fenced each gate's dependent chain), each BF16 round of the two
        // columns' terms in one paired conversion (the same round to nearest).
        __nv_bfloat162 gate[kStreams];
        gate_pairs(up, gate);
        float sum0 = 0.0F, sum1 = 0.0F;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
          const float2 n = __bfloat1622float2(nv[mi][hh][s]);
          const float2 gt = __bfloat1622float2(gate[s]);
          const float2 term = __bfloat1622float2(__floats2bfloat162_rn(gt.x * n.x, gt.y * n.y));
          sum0 += term.x;
          sum1 += term.y;
        }
        if (t < p.rows) {
          const __nv_bfloat162 xv = __halves2bfloat162(__float2bfloat16(sum0 / static_cast<float>(kStreams)),
                                                       __float2bfloat16(sum1 / static_cast<float>(kStreams)));
          *reinterpret_cast<__nv_bfloat162 *>(p.x + static_cast<size_t>(t) * p.hidden + h) = xv;
        }
      }
    }
  };
  while (u < end) {
    const int h0 = u * kHalf;
    if (u + 1 < end) {
      u += 2;
      tile(std::integral_constant<int, T::MI>{}, h0);
    } else {
      u += 1;
      tile(std::integral_constant<int, 1>{}, h0);
    }
  }
  if constexpr (kCodes) {
    // GitHub #960: x's FP8 activations. Every warp is past its last epilogue (its stores before the
    // barrier): s_scale, the act scales they read, holds the tile's rows' amax bits from here, then their
    // codes multipliers.
    unsigned int *s_amax = reinterpret_cast<unsigned int *>(s_scale);
    __syncthreads();
    if (tid < T::BM) s_amax[tid] = 0U;
    __syncthreads();
    const int tile_rows = min(T::BM, p.rows - m0);
    // The run's columns of x, 8 a thread a step (thread tid's i-th step: chunk tid + i x THREADS of the
    // run's rows, its row and column stepped on without a division): the first kAhead steps loaded now,
    // from the L2 (this CTA's own stores, before the barrier above), their latency behind the wait.
    const int row_chunks = (end - first) * kHalf / 8;
    const int step_rows = T::THREADS / row_chunks;
    const int step_cols = T::THREADS % row_chunks;
    const auto step = [&](int &r, int &col) {
      r += step_rows;
      col += step_cols;
      if (col >= row_chunks) {
        col -= row_chunks;
        ++r;
      }
    };
    const size_t tile_at = static_cast<size_t>(m0) * p.hidden + first * kHalf;
    const int r0 = tid / row_chunks, col_start = tid % row_chunks;
    constexpr int kAhead = 4;  // a run of up to 128 columns held whole (the RTX 5090 plan's: up to 112)
    uint4 ahead[kAhead];
    // A chunk's largest |x| into its row's (fmaxf from 0, as ignis_image_quantize_tokens reads the stored
    // values: a NaN never enters, any order gives the same), by the bits' max in shared memory.
    const auto chunk_max = [&](int r, const uint4 &v) {
      const auto *pairs = reinterpret_cast<const __nv_bfloat162 *>(&v);
      float m = 0.0F;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(pairs[j]);
        m = fmaxf(m, fmaxf(fabsf(f.x), fabsf(f.y)));
      }
      if (m > 0.0F) atomicMax(&s_amax[r], __float_as_uint(m));
    };
    {
      int r = r0, col = col_start;
#pragma unroll
      for (int k = 0; k < kAhead; ++k) {
        ahead[k] = r < tile_rows ? __ldcg(reinterpret_cast<const uint4 *>(p.x + tile_at + static_cast<size_t>(r) * p.hidden + col * 8))
                                 : make_uint4(0, 0, 0, 0);
        if (r < tile_rows) chunk_max(r, ahead[k]);
        step(r, col);
      }
      for (; r < tile_rows; step(r, col)) {
        chunk_max(r, __ldcg(reinterpret_cast<const uint4 *>(p.x + tile_at + static_cast<size_t>(r) * p.hidden + col * 8)));
      }
    }
    __syncthreads();
    // This CTA's amax of the tile's rows into its own slot (a row past the call's: 0), then its arrival:
    // the tile's last CTA moves the generation on (and puts the arrivals back to 0) in one add, the
    // others wait for it.
    const int cta = tile_y * static_cast<int>(gridDim.x) + run;
    if (tid < T::BM) {
      __stcg(&p.x_partials[static_cast<size_t>(cta) * T::BM + tid], __uint_as_float(s_amax[tid]));
      __threadfence();
    }
    __syncthreads();
    if (tid == 0) {
      const unsigned long long before = atomicAdd(&g_up_count<kInt8>[tile_y].v, 1ULL);
      if (static_cast<unsigned int>(before) + 1U == static_cast<unsigned int>(groups)) {
        atomicAdd(&g_up_count<kInt8>[tile_y].v, (1ULL << 32) - static_cast<unsigned long long>(groups));
        __threadfence();
      } else {
        while (static_cast<unsigned int>(ld_acquire_gpu(&g_up_count<kInt8>[tile_y].v) >> 32) == generation) __nanosleep(32);
      }
    }
    // Final: each row's amax over the tile's CTAs' slots, then its codes multiplier; the tile's first run
    // writes the scales.
    if (tid < T::BM) s_amax[tid] = 0U;
    __syncthreads();
    const int base = tile_y * static_cast<int>(gridDim.x);
    for (int j = tid; j < groups * T::BM; j += T::THREADS) {
      const float v = __ldcg(&p.x_partials[static_cast<size_t>(base) * T::BM + j]);
      if (v > 0.0F) atomicMax(&s_amax[j % T::BM], __float_as_uint(v));
    }
    __syncthreads();
    float *s_inverse = s_scale;
    if (tid < T::BM) {
      const float amax = __uint_as_float(s_amax[tid]);
      s_inverse[tid] = ignis_image::e4m3_token_inverse(amax);
      if (run == 0 && tid < tile_rows) p.x_scales[m0 + tid] = ignis_image::e4m3_token_scale(amax);
    }
    __syncthreads();
    const auto write_codes = [&](int r, int col, const uint4 &v) {
      const auto *pairs = reinterpret_cast<const __nv_bfloat162 *>(&v);
      const float inverse = s_inverse[r];
      uint32_t packed[2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float2 lo = __bfloat1622float2(pairs[2 * j]), hi = __bfloat1622float2(pairs[2 * j + 1]);
        packed[j] = static_cast<uint32_t>(ignis_image::e4m3x2_quantize(lo.x, lo.y, inverse)) |
                    (static_cast<uint32_t>(ignis_image::e4m3x2_quantize(hi.x, hi.y, inverse)) << 16);
      }
      *reinterpret_cast<uint2 *>(p.x_codes + tile_at + static_cast<size_t>(r) * p.hidden + col * 8) =
          make_uint2(packed[0], packed[1]);
    };
    int r = r0, col = col_start;
#pragma unroll
    for (int k = 0; k < kAhead; ++k) {
      if (r < tile_rows) write_codes(r, col, ahead[k]);
      step(r, col);
    }
    for (; r < tile_rows; step(r, col)) {
      write_codes(r, col, __ldcg(reinterpret_cast<const uint4 *>(p.x + tile_at + static_cast<size_t>(r) * p.hidden + col * 8)));
    }
  }
  // Round 3's placement (Up::inject_tail): hc.cu's inject_weight for the tile's rows, by the CTAs of the first
  // columns.
  if (p.inject_tail && run == 0) inject_weights(0, kItems);
}

template <typename Kernel> cudaError_t set_attributes(Kernel kernel, int smem) {
  cudaError_t err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  // Two CTAs an SM need the whole carveout (Nsight Compute, #943: the default left room for fewer).
  if (err == cudaSuccess) {
    err = cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
  }
  return err;
}

// GitHub #958, round 4: an up form's attributes, the normed rows read and rebuilt.
template <bool kInt8, bool kCodes, bool kActCodes, int kRows> bool prepare_up() {
  return set_attributes(hc8_up_kernel<kInt8, false, kCodes, kActCodes, kRows>, UpTileOf<kRows>::SMEM) == cudaSuccess &&
         set_attributes(hc8_up_kernel<kInt8, true, kCodes, kActCodes, kRows>, UpTileOf<kRows>::SMEM) == cudaSuccess;
}

template <bool kInt8, bool kCluster> bool prepare_down() {
  cudaFuncAttributes attributes{};
  return cudaFuncGetAttributes(&attributes, hc8_down_kernel<kInt8, kCluster>) == cudaSuccess &&
         set_attributes(hc8_down_kernel<kInt8, kCluster>, DownTile::SMEM) == cudaSuccess;
}

// A launch of the tile's kSegments CTAs as one cluster; with `dependent` (GitHub #958, round 3), as a
// programmatic dependent of the launch before it on `stream` too (pdl_launch.cuh).
struct ClusterLaunch {
  cudaLaunchAttribute attr[2]{};
  cudaLaunchConfig_t cfg{};
  ClusterLaunch(dim3 grid, int threads, int smem, cudaStream_t stream, bool dependent = false) {
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 1;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = kSegments;
    attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.gridDim = grid;
    cfg.blockDim = dim3(static_cast<uint32_t>(threads));
    cfg.dynamicSmemBytes = static_cast<std::size_t>(smem);
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = dependent && ignis::pdl::available() ? 2 : 1;
  }
  ClusterLaunch(const ClusterLaunch &) = delete;
  ClusterLaunch &operator=(const ClusterLaunch &) = delete;
};

// How many clusters of `kernel` (kSegments CTAs of `threads` and `smem` bytes) the current device runs at
// once (0: none).
template <typename Kernel> int32_t clusters_at_once(Kernel kernel, int threads, int smem) {
  const ClusterLaunch launch(dim3(1, 1, kSegments), threads, smem, nullptr);
  int count = 0;
  if (cudaOccupancyMaxActiveClusters(&count, kernel, &launch.cfg) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  return count;
}

// Whether the device holds the kernels' image, and the frozen ones', and takes their attributes; then,
// from compute capability 9.0, each down form's clusters it runs at once (0 below).
template <bool kInt8> bool prepare_kernels(launch_plan::Hc8DownClusters &clusters) {
  clusters = launch_plan::Hc8DownClusters{};
  cudaFuncAttributes attributes{};
  bool ok = prepare_down<kInt8, false>() && prepare_down<kInt8, true>() &&
            set_attributes(hc8_down_wide_kernel<kInt8, 128>, WideTile<128>::SMEM) == cudaSuccess &&
            set_attributes(hc8_down_wide_kernel<kInt8, 64>, WideTile<64>::SMEM) == cudaSuccess &&
            cudaFuncGetAttributes(&attributes, hc8_up_kernel<kInt8, false, false, false, 64>) == cudaSuccess &&
            prepare_up<kInt8, false, false, 64>() && prepare_up<kInt8, false, true, 64>() &&
            prepare_up<kInt8, false, true, 128>() && reference::prepare_kernels<kInt8>();
  // GitHub #960: the FP8 kernels that write x's codes too.
  if constexpr (!kInt8) {
    ok = ok && prepare_up<kInt8, true, false, 64>() && prepare_up<kInt8, true, true, 64>();
  }
  // No image for this device, or no attribute: consumed here, so no later launch check reads it as its own.
  if (!ok) (void)cudaGetLastError();
  // The cluster picks where the card's record says clusters run (compute capability 9.0 and up).
  launch_plan::DeviceRecord card;
  if (ok && launch_plan::current_device_record(&card) == nullptr && card.major >= 9) {
    clusters.square = clusters_at_once(hc8_down_kernel<kInt8, true>, DownTile::THREADS, DownTile::SMEM);
    clusters.wide128 = clusters_at_once(hc8_down_wide_kernel<kInt8, 128>, WideTile<128>::THREADS, WideTile<128>::SMEM);
    clusters.wide64 = clusters_at_once(hc8_down_wide_kernel<kInt8, 64>, WideTile<64>::THREADS, WideTile<64>::SMEM);
  }
  (void)cudaGetLastError();
  return ok;
}

// `reference`: the frozen kernels (hc_prompt8_reference.cuh) at the plan's split, `count` then the
// frozen up's tiles a CTA.
template <bool kInt8> void launch_down_kernel(const Down &p, const DownPlan &plan, bool reference, cudaStream_t stream) {
  if (reference) {
    reference::launch_down_kernel<kInt8>(p, plan.split, stream);
    return;
  }
  // GitHub #958, round 3: a wide form's tiles, each one cluster of its kSegments sub-segments' CTAs.
  if (plan.form != launch_plan::Hc8DownForm::Square) {
    const bool rows128 = plan.form == launch_plan::Hc8DownForm::Wide128;
    const int bm = rows128 ? WideTile<128>::BM : WideTile<64>::BM;
    const dim3 grid(static_cast<uint32_t>(p.rank / launch_plan::kHc8WideOutputs), static_cast<uint32_t>((p.rows + bm - 1) / bm),
                    static_cast<uint32_t>(kSegments));
    const ClusterLaunch launch(grid, rows128 ? WideTile<128>::THREADS : WideTile<64>::THREADS,
                               rows128 ? WideTile<128>::SMEM : WideTile<64>::SMEM, stream, p.dependent);
    (void)cudaLaunchKernelEx(&launch.cfg, rows128 ? hc8_down_wide_kernel<kInt8, 128> : hc8_down_wide_kernel<kInt8, 64>, p);
    return;
  }
  using T = DownTile;
  const dim3 grid(static_cast<uint32_t>(p.rank / T::BN), static_cast<uint32_t>((p.rows + T::BM - 1) / T::BM),
                  static_cast<uint32_t>(plan.split));
  // The square tile launches on its own whatever Down::dependent says: as the norm's dependent it timed
  // 1-2% slower a chunk (#958's timed session), its CTAs taking the SMs the norm left two at a time.
  if (plan.cluster) {
    const ClusterLaunch launch(grid, T::THREADS, T::SMEM, stream);
    (void)cudaLaunchKernelEx(&launch.cfg, hc8_down_kernel<kInt8, true>, p, static_cast<int>(plan.split));
    return;
  }
  hc8_down_kernel<kInt8, false><<<grid, T::THREADS, T::SMEM, stream>>>(p, plan.split);
}

// An up form's kernel, the normed rows read or rebuilt (Up::residual).
template <bool kInt8, bool kCodes, bool kActCodes, int kRows> auto up_kernel(const Up &p) {
  return p.residual != nullptr ? hc8_up_kernel<kInt8, true, kCodes, kActCodes, kRows>
                               : hc8_up_kernel<kInt8, false, kCodes, kActCodes, kRows>;
}

// `tile_rows`: the call's tile, 64 or 128 (launch_up's; 128 on the down's codes alone, never with x's codes).
template <bool kInt8>
void launch_up_kernel(const Up &p, int32_t count, int32_t tile_rows, bool reference, cudaStream_t stream) {
  if (reference) {
    reference::launch_up_kernel<kInt8>(p, count, stream);
    return;
  }
  const dim3 grid(static_cast<uint32_t>(count), static_cast<uint32_t>((p.rows + tile_rows - 1) / tile_rows));
  auto kernel = p.act_codes ? up_kernel<kInt8, false, true, 64>(p) : up_kernel<kInt8, false, false, 64>(p);
  int smem = UpTile::SMEM;
  if (tile_rows == UpWideTile::BM) {
    kernel = up_kernel<kInt8, false, true, UpWideTile::BM>(p);
    smem = UpWideTile::SMEM;
  }
  // GitHub #960: x's codes too, FP8 alone (hc_prompt8_int8.cu's launch_up refuses them elsewhere).
  if constexpr (!kInt8) {
    if (p.x_codes != nullptr) kernel = p.act_codes ? up_kernel<kInt8, true, true, 64>(p) : up_kernel<kInt8, true, false, 64>(p);
  }
  (void)ignis::pdl::launch(kernel, grid, dim3(UpTile::THREADS), smem, stream, p.dependent, p, static_cast<int>(count),
                           p.whole_runs ? 2 : 1);
}

// GitHub #960: how many CTAs of the FP8 up kernels that write x's codes an SM holds at once (the
// fewer of the two forms').
template <bool kInt8> int32_t codes_ctas_per_sm() {
  if constexpr (kInt8) {
    return 0;
  } else {
    // GitHub #958, round 4: the forms on the down's codes too.
    int least = 1 << 30;
    // kInt8 (false here) keeps them out of the INT8 unit, whose every architecture lacks the FP8 MMA.
    decltype(&hc8_up_kernel<kInt8, false, true, false, 64>) const kernels[] = {
        hc8_up_kernel<kInt8, false, true, false, 64>, hc8_up_kernel<kInt8, true, true, false, 64>,
        hc8_up_kernel<kInt8, false, true, true, 64>, hc8_up_kernel<kInt8, true, true, true, 64>};
    for (const auto kernel : kernels) {
      int n = 0;
      if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kernel, UpTile::THREADS, UpTile::SMEM) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
      }
      least = n < least ? n : least;
    }
    return least;
  }
}

}  // namespace

// The FP8 translation unit's entries (hc_prompt8_fp8.cu), which the INT8 one's dispatch calls.
namespace fp8_unit {
bool prepare(launch_plan::Hc8DownClusters &clusters);
int32_t codes_ctas_per_sm();
void launch_down(const Down &p, const DownPlan &plan, bool reference, cudaStream_t stream);
void launch_up(const Up &p, int32_t count, int32_t tile_rows, bool reference, cudaStream_t stream);
}  // namespace fp8_unit

}  // namespace ignis::flash_next::hc_prompt8
