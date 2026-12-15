// ignis kernel leaf: the FP8 row-scale linear's persistent form on the 16-bit route (GitHub #956, round 3)
// -- OURS (kernel/include/ignis_fp8_linear.h). Included by fp8_linear_tiled.cu alone, so the sm_120a set's
// image alone holds it: BF16 MMAs with fp32 accumulation, which the full-rate rule keeps off sm_8x.
//
// The tiled route and its equal-share form run 128 x 128 tiles two CTAs an SM, every 32-input stage ending
// in a CTA-wide barrier, and a call's last wave on shares of a tile's units. This form keeps each output's
// chain (the A fragment from ldmatrix, the B pair the code's E4M3 value in BF16, mma.m16n8k16 in k order
// from the first input to the last, acc x scale rounded once to BF16) and changes who waits for what:
//
//   grid      one CTA an SM (launch_plan.h's fp8_linear_persistent_plan), each a contiguous share of the
//             call's atoms of 16 tokens x 8 outputs, walking down 256-output columns in pieces of up to 8
//             rows (128 tokens); the shares' edges equal in modelled time, so a share that holds a narrow
//             column's rows or crosses a column's edge holds fewer atoms. No K split.
//   warps     8 multiplying warps at 200 registers: warp w holds a piece's every row x the groups w, w + 8,
//             w + 16 and w + 24 of its column (128 fp32 accumulators). A warpgroup loads: it gives its
//             registers back (setmaxnreg 32), one elected thread of one warp issuing the TMA boxes. The
//             launch's registers, 144 a thread, leave the SM room for a CTA of the expert residency's copy
//             (launch_plan.h's kPersistentLaunchRegisters): with the whole file (168) the CTAs whose SMs held
//             a copy waited for another to end, and a call beside the copies took twice as long.
//   ring      `stages` stages of 32 inputs (the plan's: as many as an SM's shared memory holds, at most
//             5), each the piece's rows of x (a 16-token x 64-byte box a row, swizzled by 64 bytes) and its
//             column's codes (one 256 x 32-byte box, swizzled by 32 bytes, rows past the weight zero), a
//             full mbarrier (the loader's expect_tx) and an empty one (each multiplying warp's arrive after
//             its reads of the stage have landed). No CTA-wide barrier; a CTA's stages are one sequence
//             across its pieces, the ring's slot and phase never restart.
//   release   an arrive is not held behind a load still in flight: a fragment of the stage may be consumed by
//             an MMA after the arrive, so the arrive could land first and the loader's next boxes overwrite
//             the slot under the read (one warp's 16 tokens x 32 outputs wrong, a few times in 7,000 calls of
//             GDN's qkv|z|a|b at 8,192 tokens: GitHub #956). Each lane stores to the warp's word past the
//             barriers, before the arrive, a word that every load of the stage an MMA uses went into, which the
//             arrive's release orders: the reads have landed when the slot goes back. (The stage's last
//             fragment alone was not enough: at 200 registers the compiler issues the row before's after it.)
//             That word is an XOR of registers the warp holds at that point: the last two rows' fragments, and
//             of the rows before them, whose MMAs are done, the accumulators, which every fragment and code
//             of the stage has gone into (a word kept aside for the row whose second MMAs are still in flight).
//             XORing the loaded words as they come held them in registers the warp has no room for, 3-13%
//             slower; a piece of 1 to 3 rows, which has the room and no such row, does that.
//   widening  in the multiplying warps' registers, each code once: two 32-bit loads of the codes' natural
//             layout, a PRMT gathering k = 2q, 2q + 1 (and 2q + 8, 2q + 9) with each byte's sign above it,
//             a shift and mask into BF16's field, and a bf16x2 multiply by 2^120, the exponent biases' gap:
//             exact for every finite E4M3, subnormals included, so the B pair the cvt route forms (a weight
//             holds no NaN code: the quantizer saturates).
//   ragged    a piece's first and last rows may hold some of a column's groups alone, and a segment's last
//             column fewer than 32: a warp-uniform switch over the row's range of the warp's groups, so a
//             group outside the share costs no MMA.
//   PDL       launched as a dependent of the kernel before it: its barriers set up and its CTAs resident
//             before that kernel ends, every load after the wait (x is the launch before's output, and so is
//             a weight: a six-bit matrix is staged to its 8-bit codes by the launch before its product).
// Deterministic: no atomics, each output one thread's chain in a fixed order.
#ifndef IGNIS_FP8_LINEAR_PERSISTENT_CUH
#define IGNIS_FP8_LINEAR_PERSISTENT_CUH

#include "fp8_linear_internal.cuh"
#include "launch_plan.h"
#include "moe_common.cuh"
#include "pdl_launch.cuh"

#include <cuda.h>
#include <cuda_bf16.h>

#include <type_traits>

namespace ignis_moe {
namespace {

namespace lp = ignis::launch_plan;

constexpr int kLpPieceRows = static_cast<int>(lp::kFp8LinearPersistentPieceRows);
constexpr int kLpColumn = static_cast<int>(lp::kFp8LinearPersistentColumn);
constexpr int kLpBK = static_cast<int>(lp::kFp8LinearPersistentStageInputs);
constexpr int kLpRowBox = 16 * kLpBK * 2;           // a row's x box: 16 tokens x 64 bytes
constexpr int kLpAStage = kLpPieceRows * kLpRowBox;  // 8 KB
constexpr int kLpWStage = kLpColumn * kLpBK;         // 8 KB
constexpr int kLpStageBytes = kLpAStage + kLpWStage;
static_assert(kLpStageBytes == lp::kFp8LinearPersistentStageBytes, "the stage as the plan reads it");
constexpr int kLpMmaWarps = 8;
static_assert(lp::kFp8LinearPersistentReleasedBytes == kLpMmaWarps * 4, "a release word each multiplying warp");
constexpr int kLpThreads = lp::kPersistentThreads;
static_assert(kLpMmaWarps * 32 == lp::kPersistentMmaThreads, "the plan's multiplying threads");
constexpr int kLpLoaderRegisters = lp::kPersistentLoaderRegisters, kLpMmaRegisters = lp::kPersistentMmaRegisters;  // setmaxnreg's
constexpr uint32_t kLpTwoTo120 = 0x7B807B80u;  // BF16 2^120, twice
constexpr int kLpSegments = static_cast<int>(lp::kFp8LinearPersistentSegments);

struct Fp8PersistentArgs {
  const __nv_bfloat16 *scales[kLpSegments];  // each segment's row scales
  __nv_bfloat16 *y[kLpSegments];             // its output, [tokens][rows]
  uint32_t rows[kLpSegments];
  lp::Fp8LinearPersistentLayout layout;
  int tokens, k_tiles, stages;
  uint32_t begin[lp::kFp8LinearPersistentMaxCtas + 1];  // CTA i's atoms [begin[i], begin[i + 1])
  // The 4 bytes the pointers' alignment leaves after begin, written: a graph node's copy of the argument
  // holds every byte, and the prefill graphs' readiness check compares them all (padding would carry the
  // launching frame's stack, a capture differing from its twin: GitHub #956).
  uint32_t unused = 0;
};
struct alignas(64) Fp8PersistentMaps {
  CUtensorMap x;                // x [tokens][cols] BF16: boxes of 16 tokens x 32 inputs, 64-byte swizzle
  CUtensorMap w[kLpSegments];   // each weight's codes [rows][cols]: boxes of 256 x 32, 32-byte swizzle
};
static_assert(std::has_unique_object_representations_v<Fp8PersistentArgs> &&
                  std::has_unique_object_representations_v<Fp8PersistentMaps>,
              "no padding in a launch argument: every byte of a captured node is the call's");

__device__ __forceinline__ uint32_t lp_smem(const void *p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void lp_mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void lp_mbar_arrive(uint32_t bar) {
  asm volatile("{\n .reg .b64 state;\n mbarrier.arrive.shared::cta.b64 state, [%0];\n}\n" ::"r"(bar) : "memory");
}
// Waits for the phase of parity `parity` to complete (the one before the first counts as complete).
__device__ __forceinline__ void lp_mbar_wait(uint32_t bar, uint32_t parity) {
  uint32_t done = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(done)
                 : "r"(bar), "r"(parity)
                 : "memory");
  } while (done == 0);
}
__device__ __forceinline__ void lp_mbar_expect(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void lp_tma_2d(uint32_t dst, const CUtensorMap *map, int x, int y, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::"r"(dst),
      "l"(map), "r"(x), "r"(y), "r"(bar)
      : "memory");
}
__device__ __forceinline__ bool lp_elect_one() {
  uint32_t elected = 0;
  asm volatile("{\n .reg .pred p;\n .reg .b32 r;\n elect.sync r|p, 0xffffffff;\n selp.u32 %0, 1, 0, p;\n}\n" : "=r"(elected));
  return elected != 0;
}
__device__ __forceinline__ void lp_ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
__device__ __forceinline__ uint32_t lp_lds32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(addr));
  return v;
}
// The two codes of `lo` and `hi` that `sel` names (each with its sign byte above it) as BF16x2: exponent and
// mantissa shifted into BF16's field, the sign kept, then x 2^120.
__device__ __forceinline__ uint32_t lp_widen(uint32_t lo, uint32_t hi, uint32_t sel) {
  uint32_t t, d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(t) : "r"(lo), "r"(hi), "r"(sel));
  const uint32_t field = (t << 4) & 0x87F087F0u;
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(d) : "r"(field), "r"(kLpTwoTo120));
  return d;
}
// The selector of the pair at byte `o` of the two words (prmt's bytes 0..7), each byte's sign above it.
__device__ __forceinline__ uint32_t lp_pair_sel(uint32_t o) { return o | ((8u | o) << 4) | ((o + 1) << 8) | ((8u | (o + 1)) << 12); }

// A row's MMAs on the warp's groups J0 .. J1 - 1.
template <int J0, int J1>
__device__ __forceinline__ void lp_mma_groups(float (&acc)[4][4], const uint32_t (&a)[4], const uint32_t (&b)[4][2]) {
#pragma unroll
  for (int j = J0; j < J1; ++j) mma_bf16(acc[j], a, b[j][0], b[j][1]);
}
// A ragged row's MMAs, groups lo .. hi - 1: each range its own straight code behind one warp-uniform switch,
// so a group outside the share costs no MMA (a predicated-off MMA costs its slot: GitHub #957).
__device__ __forceinline__ void lp_mma_ragged(float (&acc)[4][4], const uint32_t (&a)[4], const uint32_t (&b)[4][2], int lo,
                                              int hi) {
  switch (lo * 5 + hi) {
    case 0 * 5 + 1: lp_mma_groups<0, 1>(acc, a, b); break;
    case 0 * 5 + 2: lp_mma_groups<0, 2>(acc, a, b); break;
    case 0 * 5 + 3: lp_mma_groups<0, 3>(acc, a, b); break;
    case 0 * 5 + 4: lp_mma_groups<0, 4>(acc, a, b); break;
    case 1 * 5 + 2: lp_mma_groups<1, 2>(acc, a, b); break;
    case 1 * 5 + 3: lp_mma_groups<1, 3>(acc, a, b); break;
    case 1 * 5 + 4: lp_mma_groups<1, 4>(acc, a, b); break;
    case 2 * 5 + 3: lp_mma_groups<2, 3>(acc, a, b); break;
    case 2 * 5 + 4: lp_mma_groups<2, 4>(acc, a, b); break;
    case 3 * 5 + 4: lp_mma_groups<3, 4>(acc, a, b); break;
    default: break;
  }
}

__global__ void __maxnreg__(lp::kPersistentLaunchRegisters)
    fp8_mma_persistent_kernel(const __grid_constant__ Fp8PersistentArgs p, const __grid_constant__ Fp8PersistentMaps maps) {
  extern __shared__ unsigned char smem_raw[];
  const uint32_t base = (lp_smem(smem_raw) + 1023u) & ~1023u;  // the swizzled boxes' 1,024-byte alignment
  const int stages = p.stages;
  const uint32_t full = base + stages * kLpStageBytes, empty = full + stages * 8, released = empty + stages * 8;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (tid == 0) {
    for (int s = 0; s < stages; ++s) {
      lp_mbar_init(full + 8 * s, 1);
      lp_mbar_init(empty + 8 * s, kLpMmaWarps);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  ignis::pdl::launch_dependents();
  const lp::Fp8LinearPersistentLayout &l = p.layout;
  const uint32_t begin = p.begin[blockIdx.x], end = p.begin[blockIdx.x + 1];
  const int k_tiles = p.k_tiles;

  if (warp >= kLpMmaWarps) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(kLpLoaderRegisters));
    if (warp != kLpMmaWarps) return;
    // Every load after the wait for the launch before, which may write x or a weight.
    ignis::pdl::wait();
    int slot = 0;
    uint32_t phase = 0;
    for (uint32_t a = begin; a < end;) {
      const lp::Fp8LinearPersistentPiece pc = lp::fp8_linear_persistent_piece(l, a, end);
      const uint32_t bytes = static_cast<uint32_t>(pc.rows * kLpRowBox + kLpWStage);
      for (int kt = 0; kt < k_tiles; ++kt) {
        const uint32_t bar = full + 8 * slot, sa = base + slot * kLpStageBytes;
        lp_mbar_wait(empty + 8 * slot, phase ^ 1);
        if (lp_elect_one()) {
          lp_mbar_expect(bar, bytes);
          lp_tma_2d(sa + kLpAStage, &maps.w[pc.seg], kt * kLpBK, static_cast<int>(pc.col) * kLpColumn, bar);
          for (uint32_t r = 0; r < pc.rows; ++r) {
            lp_tma_2d(sa + r * kLpRowBox, &maps.x, kt * kLpBK, static_cast<int>((pc.row0 + r) * 16), bar);
          }
        }
        __syncwarp();
        if (++slot == stages) {
          slot = 0;
          phase ^= 1;
        }
      }
      a = pc.next;
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(kLpMmaRegisters));
  const int w = warp, g = lane >> 2, q = lane & 3;
  // x: the lane's ldmatrix row (lane & 15) and 16-byte chunk 2 ks + (lane >> 4), swizzled by (row >> 1) & 3.
  const uint32_t xr = lane & 15;
  const uint32_t x_off0 = xr * 64 + ((((lane >> 4) + 0) ^ ((xr >> 1) & 3)) << 4);
  const uint32_t x_off1 = xr * 64 + ((((lane >> 4) + 2) ^ ((xr >> 1) & 3)) << 4);
  // The codes: row (w + 8 j) 8 + g, chunk ks swizzled by the row's bit 2 (g's), words q >> 1 and 2 + (q >> 1).
  const uint32_t w_off0 = kLpAStage + w * 256 + g * 32 + ((0u ^ ((g >> 2) & 1)) << 4) + 4 * (q >> 1);
  const uint32_t w_off1 = kLpAStage + w * 256 + g * 32 + ((1u ^ ((g >> 2) & 1)) << 4) + 4 * (q >> 1);
  const uint32_t sel_lo = lp_pair_sel(2 * (q & 1)), sel_hi = lp_pair_sel(4 + 2 * (q & 1));
  const int tokens = p.tokens;
  int slot = 0;
  uint32_t phase = 0;
  for (uint32_t at = begin; at < end;) {
    const lp::Fp8LinearPersistentPiece pc = lp::fp8_linear_persistent_piece(l, at, end);
    at = pc.next;
    // This warp's groups w + 8 j of the column (j < all), of the first row (j >= lo) and of the last (j < hi).
    const int all = static_cast<int>(lp::fp8_linear_persistent_to(w, pc.groups));
    const int lo = static_cast<int>(lp::fp8_linear_persistent_from(w, pc.lo));
    const int hi = static_cast<int>(lp::fp8_linear_persistent_to(w, pc.hi));
    const int first_slot = slot;
    const uint32_t first_phase = phase;
    const auto body = [&](auto rows_constant, auto whole_constant) {
      constexpr int R = decltype(rows_constant)::value;
      constexpr bool kWhole = decltype(whole_constant)::value;  // the warp holds 4 groups of the column
      // Row mi's range of the warp's groups.
      const auto range_lo = [&](int mi) { return mi == 0 ? lo : 0; };
      const auto range_hi = [&](int mi) { return mi == R - 1 ? (hi < all ? hi : all) : all; };
      float acc[R][4][4];
#pragma unroll
      for (int mi = 0; mi < R; ++mi) {
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.0f;
      }
      uint32_t a[2][4], raw[4][2], b[4][2];
      int s = first_slot;
      uint32_t ph = first_phase;
      uint32_t sa = base + s * kLpStageBytes;
      // What the stage's release waits for (the header's): where the piece has rows between its first and last
      // ones to spare (R >= 4), words the warp holds anyway; below that, a word of each of the stage's loads.
      constexpr bool kHeld = R >= 4;
      uint32_t landed = 0;
      lp_mbar_wait(full + 8 * s, ph);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        raw[j][0] = lp_lds32(sa + w_off0 + j * 2048);
        raw[j][1] = lp_lds32(sa + w_off0 + j * 2048 + 8);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        b[j][0] = lp_widen(raw[j][0], raw[j][1], sel_lo);
        b[j][1] = lp_widen(raw[j][0], raw[j][1], sel_hi);
        if constexpr (!kHeld) landed ^= raw[j][0] ^ raw[j][1];
      }
      lp_ldsm_x4(a[0], sa + x_off0);
      for (int kt = 0; kt < k_tiles; ++kt) {
        int s_next = s + 1;
        uint32_t ph_next = ph;
        if (s_next == stages) {
          s_next = 0;
          ph_next ^= 1;
        }
        const uint32_t sa_next = base + s_next * kLpStageBytes;
        const bool more = kt + 1 < k_tiles;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          // The next step's codes, under this step's MMAs: the stage's second step's, or the next stage's first.
          if (ks == 0) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              raw[j][0] = lp_lds32(sa + w_off1 + j * 2048);
              raw[j][1] = lp_lds32(sa + w_off1 + j * 2048 + 8);
            }
          } else if (more) {
            lp_mbar_wait(full + 8 * s_next, ph_next);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              raw[j][0] = lp_lds32(sa_next + w_off0 + j * 2048);
              raw[j][1] = lp_lds32(sa_next + w_off0 + j * 2048 + 8);
            }
          }
          const uint32_t x_off = ks == 0 ? x_off0 : x_off1;
#pragma unroll
          for (int mi = 0; mi < R; ++mi) {
            const int buf = (ks * R + mi) & 1;
            if constexpr (kHeld) {
              if (ks == 0 && mi == R - 2) landed = a[buf][0];
            } else {
              landed ^= a[buf][0];
            }
            if (mi + 1 < R) {
              lp_ldsm_x4(a[buf ^ 1], sa + (mi + 1) * kLpRowBox + x_off);
            } else if (ks == 0) {
              lp_ldsm_x4(a[buf ^ 1], sa + x_off1);
            } else {
              // The stage's last read is behind this warp: its slot goes back to the loader once its reads
              // have landed (the header's release: the store waits for them, the arrive for the store).
              if constexpr (kHeld) {
                const auto held = [&](int row, int j) { return __float_as_uint(acc[row][j][0]); };
                landed ^= a[buf][0] ^ a[buf ^ 1][0] ^ held(R - 1, 0);
#pragma unroll
                for (int j = 0; j < 4; ++j) landed ^= held(0, j) ^ held(R - 3, j);
#pragma unroll
                for (int row = 1; row < R - 3; ++row) landed ^= held(row, 0);
              }
              asm volatile("st.shared.b32 [%0], %1;\n" ::"r"(released + 4 * w), "r"(landed) : "memory");
              landed = 0;
              __syncwarp();
              if (lane == 0) lp_mbar_arrive(empty + 8 * s);
              if (more) lp_ldsm_x4(a[buf ^ 1], sa_next + x_off0);
            }
            if (kWhole && mi != 0 && mi != R - 1) {
              lp_mma_groups<0, 4>(acc[mi], a[buf], b);
            } else {
              lp_mma_ragged(acc[mi], a[buf], b, range_lo(mi), range_hi(mi));
            }
          }
          if (ks == 0 || more) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              b[j][0] = lp_widen(raw[j][0], raw[j][1], sel_lo);
              b[j][1] = lp_widen(raw[j][0], raw[j][1], sel_hi);
              if constexpr (!kHeld) landed ^= raw[j][0] ^ raw[j][1];  // the stage's second step's, or the next one's first
            }
          }
        }
        s = s_next;
        ph = ph_next;
        sa = sa_next;
      }
      // The route's BF16 epilogue, output for output: acc x scale, rounded once.
      const uint32_t rows = p.rows[pc.seg];
      __nv_bfloat16 *const y = p.y[pc.seg];
      const __nv_bfloat16 *const scales = p.scales[pc.seg];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (j >= all) continue;
        const uint32_t n = pc.col * kLpColumn + (w + 8 * j) * 8 + 2 * q;
        const float s0 = __bfloat162float(scales[n]), s1 = __bfloat162float(scales[n + 1]);
#pragma unroll
        for (int mi = 0; mi < R; ++mi) {
          if (j < range_lo(mi) || j >= range_hi(mi)) continue;
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int t = static_cast<int>(pc.row0 + mi) * 16 + g + 8 * hh;
            if (t >= tokens) continue;
            *reinterpret_cast<__nv_bfloat162 *>(y + static_cast<size_t>(t) * rows + n) =
                __floats2bfloat162_rn(acc[mi][j][2 * hh] * s0, acc[mi][j][2 * hh + 1] * s1);
          }
        }
      }
    };
    if (all == 4) {
      switch (pc.rows) {
        case 8: body(std::integral_constant<int, 8>{}, std::true_type{}); break;
        case 7: body(std::integral_constant<int, 7>{}, std::true_type{}); break;
        case 6: body(std::integral_constant<int, 6>{}, std::true_type{}); break;
        case 5: body(std::integral_constant<int, 5>{}, std::true_type{}); break;
        case 4: body(std::integral_constant<int, 4>{}, std::true_type{}); break;
        case 3: body(std::integral_constant<int, 3>{}, std::true_type{}); break;
        case 2: body(std::integral_constant<int, 2>{}, std::true_type{}); break;
        default: body(std::integral_constant<int, 1>{}, std::true_type{}); break;
      }
    } else {
      switch (pc.rows) {
        case 8: body(std::integral_constant<int, 8>{}, std::false_type{}); break;
        case 7: body(std::integral_constant<int, 7>{}, std::false_type{}); break;
        case 6: body(std::integral_constant<int, 6>{}, std::false_type{}); break;
        case 5: body(std::integral_constant<int, 5>{}, std::false_type{}); break;
        case 4: body(std::integral_constant<int, 4>{}, std::false_type{}); break;
        case 3: body(std::integral_constant<int, 3>{}, std::false_type{}); break;
        case 2: body(std::integral_constant<int, 2>{}, std::false_type{}); break;
        default: body(std::integral_constant<int, 1>{}, std::false_type{}); break;
      }
    }
    // The ring after the piece's k_tiles stages.
    const int passed = first_slot + k_tiles;
    slot = passed % stages;
    phase = first_phase ^ (static_cast<uint32_t>(passed / stages) & 1u);
  }
}

}  // namespace
}  // namespace ignis_moe

#endif  // IGNIS_FP8_LINEAR_PERSISTENT_CUH
