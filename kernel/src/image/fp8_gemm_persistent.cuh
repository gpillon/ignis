// ignis kernel leaf: the FP8 W8A8 GEMM's persistent, warp-specialised form (GitHub #957, round 2,
// spec #954) -- OURS (kernel/include/ignis_image_gemm.h's IGNIS_IMAGE_TILE_PERSISTENT*; ADR 0051 tier 1).
//
// gemm_w8a8_kernel (fp8_gemm_kernel.cuh) runs a CTA a tile: each tile loads its first stages cold, every
// 64-byte stage ends in a CTA-wide barrier, and its stores run with nothing beside them. On the five dense
// prompt products of Qwen4-35B-A3B that left a busy SM's tensor pipe 66-73% busy (#957's Nsight capture:
// about 17% of a 2,048-input tile fixed, its prologue and epilogue, and 479 cycles of each stage's 2,048).
// This form keeps the tile's operands, stages and MMAs and changes who waits for what:
//
//   persistent  one CTA an SM (the launch plan's grid, launch_plan.h fp8_persistent_plan) walks its tiles,
//               so its loads run on from one tile into the next, under this tile's stores.
//   warps       8 warps multiply (each 64 tokens x four 16-output groups), a warpgroup of 4 more loads:
//               16-byte cp.async chunks into the default tile's swizzled 64-byte rows (the same bytes in
//               the same places), zero-filled past the tokens, and each tile's scales with its first stage.
//               An SM sub-partition holds its warps' registers in its own quarter of the file (16,384), so
//               a loader warp beside two multiplying warps caps all three at 168 registers: the
//               multiplying warps' 128 accumulators and double-buffered fragments then spill. The loaders
//               give theirs back (setmaxnreg: 56), the multiplying warps take them (224), as the 12 warps'
//               launch (168 each) and the SM's 65,536 registers allow.
//   ring        `stages` stages (the plan's: as many as the SM's shared memory holds), each with a full
//               barrier (the loaders' 128 threads' cp.async.mbarrier.arrive) and an empty one (each
//               multiplying warp's arrive after its last ldmatrix of the stage). No CTA-wide barrier: a
//               warp waits for its stage's bytes alone, and loads the next stage's first fragments while
//               its last k32 step's MMAs run. A CTA's stages are one sequence across its tiles: the ring's
//               slot and phase never restart.
//   scales      the tokens' fp32 and the weight rows' BF16 scales of a tile, two tiles' in shared memory,
//               each with a barrier the multiplying warps arrive on after that tile's stores.
//   walk        in stride (the default tile's grid and raster, a CTA every grid-th tile), or balanced: the
//               call's 32-output slabs of each 128-token tile, each CTA an equal share (floor(i x work /
//               ctas) on) of them in the order of the default tile's columns (each 256-output column, its
//               token tiles in turn, its 8 slabs in each), cut into tiles at a default tile's edge: a CTA
//               walks down a column, so the weight's rows it reads are the ones it read a tile before (an
//               L2 hit on any card). A warp's groups are interleaved (warp w: tokens 64 (w & 1) on, groups
//               (w >> 1) + 4 j), so the SM's 4 sub-partitions (warp w on w % 4, as the hardware places
//               them) share a narrower tile's groups to within one.
//   bits        each output is one thread's MMAs over the same k32 steps in the same order, at the same
//               place in its m16n8k32 fragment (tokens at multiples of 16, outputs of 8), and the sized
//               epilogue's operations: the default tile's bits.
//
// PROBE (the prompt FP8 test's measurement, never the leaf's): 1 loads nothing (the stages hold what they
// held), 2 loads and stores nothing: the multiplying warps' own time, the form's ceiling.
#ifndef IGNIS_IMAGE_FP8_GEMM_PERSISTENT_CUH
#define IGNIS_IMAGE_FP8_GEMM_PERSISTENT_CUH

#include "fp8_gemm_kernel.cuh"

#include "../launch_plan.h"

#include <type_traits>

namespace ignis_image {
namespace {

// The default tile's shape and stage (its STAGES is the plan's here); the loaders are one more warpgroup.
using GemmPersistentConfig = TileConfig<128, 256, 64, 4, 2, 4, 1>;
constexpr int kLoaderThreads = 128;
constexpr int kPersistentThreads = GemmPersistentConfig::THREADS + kLoaderThreads;
constexpr int kLoaderRegisters = 56, kMultiplierRegisters = 224;  // setmaxnreg's, multiples of 8
static_assert(kLoaderThreads * kLoaderRegisters + GemmPersistentConfig::THREADS * kMultiplierRegisters <= 65536 &&
                  32 * (kLoaderRegisters + 2 * kMultiplierRegisters) <= 16384,
              "the SM's registers and each sub-partition's quarter: one loader and two multiplying warps");
constexpr int kGroupOutputs = 16;                                       // a B ldmatrix.x4's outputs
constexpr int kTileGroups = GemmPersistentConfig::BN / kGroupOutputs;  // 16
constexpr int kWarpGroups = kTileGroups / 4;                            // 4 a warp
constexpr int kSlabGroups = 2;                                          // a 32-output slab's
static_assert(GemmPersistentConfig::BM == ignis::launch_plan::kFp8PersistentTokens &&
                  GemmPersistentConfig::BN == ignis::launch_plan::kFp8PersistentOutputs &&
                  kSlabGroups * kGroupOutputs == static_cast<int>(ignis::launch_plan::kFp8PersistentSlabOutputs) &&
                  GemmPersistentConfig::STAGE_BYTES == ignis::launch_plan::kFp8PersistentStageBytes &&
                  2 * (GemmPersistentConfig::BM * 4 + GemmPersistentConfig::BN * 2) ==
                      ignis::launch_plan::kFp8PersistentScaleBytes,
              "the persistent tile, stage and scales as the launch plan reads them");
static_assert(GemmPersistentConfig::WM * GemmPersistentConfig::WN == 8 && GemmPersistentConfig::MI == 4 &&
                  GemmPersistentConfig::NI == 2 * kWarpGroups && GemmPersistentConfig::BK == 64,
              "8 multiplying warps of 64 tokens x four 16-output groups, 64-byte stages");

struct GemmPersistentArgs {
  GemmArgs g;      // one segment
  int stages;      // the ring's depth
  int balanced;    // 1: each CTA an equal share of the slabs; 0: the tiles in stride
  int work;        // the call's tiles (in stride) or slabs (balanced)
  int slabs;       // a 128-token tile's slabs (balanced)
};

__device__ __forceinline__ uint32_t smem_u32(const void *p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(uint64_t *bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive(uint64_t *bar) {
  asm volatile("{\n .reg .b64 state;\n mbarrier.arrive.shared::cta.b64 state, [%0];\n}\n" ::"r"(smem_u32(bar)) : "memory");
}
// Waits for the phase of parity `parity` to complete (the one before the first counts as complete).
__device__ __forceinline__ void mbar_wait(uint64_t *bar, uint32_t parity) {
  uint32_t done = 0;
  do {
    asm volatile(
        "{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
        : "=r"(done)
        : "r"(smem_u32(bar)), "r"(parity)
        : "memory");
  } while (done == 0);
}
// The barrier's next phase completes once this thread's cp.async copies before it have landed.
__device__ __forceinline__ void mbar_arrive_copies(uint64_t *bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
// A 4-byte cp.async, zero-filled where `valid` is false.
__device__ __forceinline__ void cp_async4_zfill(void *smem, const void *gmem, bool valid) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(smem_u32(smem)), "l"(gmem), "r"(valid ? 4 : 0));
}

// A tile of the walk: its first token and output, and its 16-output groups (1..16).
struct PersistentTile {
  int m0, n0, groups;
};

// A CTA's tiles, the same sequence for its loader and its multiplying warps. Built from the arguments'
// values (no reference to the kernel's parameter, which would copy it to the stack).
struct PersistentWalk {
  int at, end;  // in stride: the next tile index and the work; balanced: the next slab and the share's end
  int balanced, slabs, rows, m_tiles, n_tiles;  // slabs: a token tile's (the last column holds the rest)
  __device__ PersistentWalk(int balanced_, int work, int slabs_, int rows_, int m_tiles_, int n_tiles_)
      : balanced(balanced_), slabs(slabs_), rows(rows_), m_tiles(m_tiles_), n_tiles(n_tiles_) {
    const int ctas = static_cast<int>(gridDim.x), i = static_cast<int>(blockIdx.x);
    if (balanced != 0) {
      // 32-bit: the launch holds ctas x work below 2^31 (a 64-bit division is a call, which spills).
      at = static_cast<int>(static_cast<uint32_t>(i * work) / static_cast<uint32_t>(ctas));
      end = static_cast<int>(static_cast<uint32_t>((i + 1) * work) / static_cast<uint32_t>(ctas));
    } else {
      at = i;
      end = work;
    }
  }
  __device__ bool next(PersistentTile &t) {
    if (at >= end) return false;
    int n_limit;
    if (balanced != 0) {
      // Column nb of the default tile's (8 slabs, the last one the rest), its token tiles in turn.
      constexpr int kColumnSlabs = kTileGroups / kSlabGroups;
      const int column_units = m_tiles * kColumnSlabs;
      const int nb = at / column_units;
      const int width = min(kColumnSlabs, slabs - nb * kColumnSlabs);
      const int in_column = at - nb * column_units;
      const int m = in_column / width, s = in_column % width;
      const int take = min(width - s, end - at);
      t.m0 = m * GemmPersistentConfig::BM;
      t.n0 = (nb * kColumnSlabs + s) * kSlabGroups * kGroupOutputs;
      n_limit = take * kSlabGroups;
      at += take;
    } else {
      // gemm_w8a8_kernel's grouped raster.
      const int per_group = kGroupM * n_tiles;
      const int group = at / per_group;
      const int first_m = group * kGroupM;
      const int group_m = min(m_tiles - first_m, kGroupM);
      const int in_group = at % per_group;
      t.m0 = (first_m + in_group % group_m) * GemmPersistentConfig::BM;
      t.n0 = (in_group / group_m) * GemmPersistentConfig::BN;
      n_limit = kTileGroups;
      at += static_cast<int>(gridDim.x);
    }
    t.groups = min(n_limit, (rows - t.n0) / kGroupOutputs);
    return true;
  }
};

template <int MODE, int PROBE = 0>
__global__ void __launch_bounds__(kPersistentThreads, 1) gemm_w8a8_kernel_persistent(GemmPersistentArgs p) {
  using C = GemmPersistentConfig;
  static_assert(MODE == kYBf16 || MODE == kYF32, "a plain product, BF16 or fp32");
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  // The arguments as values (a reference to the parameter would copy it to the stack).
  const int stages = p.stages;
  const uint8_t *const a = p.g.a;
  const float *const a_scale = p.g.a_scale;
  const uint8_t *const weight = p.g.seg[0].b;
  const __nv_bfloat16 *const weight_scale = p.g.seg[0].b_scale;
  void *const y = p.g.seg[0].y;
  const int rows = p.g.seg[0].rows, tokens = p.g.tokens, cols_i = p.g.cols;
  // [stages x STAGE_BYTES][2 x (BM fp32 + BN BF16) scales][full x stages][empty x stages][scales' x 2]
  unsigned char *scale_base = smem_raw + stages * C::STAGE_BYTES;
  constexpr int kScaleBytes = C::BM * 4 + C::BN * 2;
  uint64_t *full = reinterpret_cast<uint64_t *>(scale_base + 2 * kScaleBytes);
  uint64_t *empty = full + stages;
  uint64_t *scales_free = empty + stages;
  auto stage_a = [&](int slot) { return smem_raw + slot * C::STAGE_BYTES; };
  auto stage_b = [&](int slot) { return smem_raw + slot * C::STAGE_BYTES + C::BM * C::BK; };
  auto tile_a_scale = [&](int b) { return reinterpret_cast<float *>(scale_base + b * kScaleBytes); };
  auto tile_b_scale = [&](int b) { return reinterpret_cast<__nv_bfloat16 *>(scale_base + b * kScaleBytes + C::BM * 4); };

  if (tid == 0) {
    for (int s = 0; s < stages; ++s) {
      mbar_init(&full[s], kLoaderThreads);
      mbar_init(&empty[s], C::WM * C::WN);
    }
    mbar_init(&scales_free[0], C::WM * C::WN);
    mbar_init(&scales_free[1], C::WM * C::WN);
  }
  __syncthreads();
  ignis::pdl::launch_dependents();
  ignis::pdl::wait();
  const int k_tiles = cols_i / C::BK;
  PersistentWalk walk(p.balanced, p.work, p.slabs, rows, p.g.m_tiles, p.g.n_tiles);
  PersistentTile tile;

  if (warp >= C::WM * C::WN) {
    // The loaders: thread l of 128 takes 16-byte chunk (l & 3) of rows (l >> 2) + 32 i, A's 4 and B's up to 8.
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(kLoaderRegisters));
    const int ltid = tid - C::THREADS;
    const int part = ltid & 3, row0 = ltid >> 2;
    int slot = 0;
    uint32_t phase = 0;
    const std::size_t cols = static_cast<std::size_t>(cols_i);
    for (int local = 0; walk.next(tile); ++local) {
      const uint8_t *a_src = a + static_cast<std::size_t>(tile.m0 + row0) * cols + part * 16;
      const uint8_t *b_src = weight + static_cast<std::size_t>(tile.n0 + row0) * cols + part * 16;
      constexpr int kRowStep = kLoaderThreads / 4;  // 32 rows a pass
      uint32_t a_valid = 0;
#pragma unroll
      for (int i = 0; i < C::BM / kRowStep; ++i) a_valid |= (tile.m0 + row0 + kRowStep * i < tokens ? 1u : 0u) << i;
      const int b_rows = tile.groups * kGroupOutputs;  // B's rows to load (the tile's outputs)
      for (int kt = 0; kt < k_tiles; ++kt) {
        mbar_wait(&empty[slot], phase ^ 1);
        if (kt == 0) {
          // The tile's scales, beside its first stage, once the tile two before has stored.
          const int b = local & 1;
          mbar_wait(&scales_free[b], ((local >> 1) & 1) ^ 1);
          if constexpr (PROBE == 0) {
            static_assert(C::BM == kLoaderThreads && C::BN / 8 <= kLoaderThreads, "a scale chunk a loader thread");
            const bool a_ok = tile.m0 + ltid < tokens;
            cp_async4_zfill(tile_a_scale(b) + ltid, a_scale + (a_ok ? tile.m0 + ltid : 0), a_ok);
            if (ltid < C::BN / 8) {
              const bool ok = 8 * ltid < b_rows;
              cp_async16_zfill(tile_b_scale(b) + 8 * ltid, weight_scale + (ok ? tile.n0 + 8 * ltid : 0), ok);
            }
          }
        }
        if constexpr (PROBE == 0) {
          const std::size_t k0 = static_cast<std::size_t>(kt) * C::BK;
          uint8_t *sa = stage_a(slot);
          uint8_t *sb = stage_b(slot);
#pragma unroll
          for (int i = 0; i < C::BM / kRowStep; ++i) {
            const bool ok = ((a_valid >> i) & 1u) != 0;
            cp_async16_zfill(sa + swz<C::BK>(row0 + kRowStep * i, part), ok ? a_src + kRowStep * i * cols + k0 : a, ok);
          }
#pragma unroll
          for (int i = 0; i < C::BN / kRowStep; ++i) {
            if (row0 + kRowStep * i < b_rows) {
              cp_async16_zfill(sb + swz<C::BK>(row0 + kRowStep * i, part), b_src + kRowStep * i * cols + k0, true);
            }
          }
        }
        // The stage's full barrier completes once this thread's copies land (a measurement that loads
        // nothing arrives at once).
        if constexpr (PROBE == 0) {
          mbar_arrive_copies(&full[slot]);
        } else {
          mbar_arrive(&full[slot]);
        }
        if (++slot == stages) {
          slot = 0;
          phase ^= 1;
        }
      }
    }
    cp_async_wait<0>();
    return;
  }

  // The multiplying warps: warp w, tokens 64 (w & 1) on of the tile, groups (w >> 1) + 4 j.
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(kMultiplierRegisters));
  const int half = warp & 1, column = warp >> 1;
  const int a_row = half * C::WARP_M + (lane & 15);
  const int a_half = lane >> 4;
  const int b_row = (lane & 7) + ((lane >> 4) << 3);
  const int b_half = (lane >> 3) & 1;
  int slot = 0;
  uint32_t phase = 0;
  for (int local = 0; walk.next(tile); ++local) {
    const int b = local & 1;
    // The tile's origin, and the ring's slot and phase at its first stage, as values: the bodies below
    // write nothing through a reference (a written capture would live in local memory).
    const int m0 = tile.m0, n0 = tile.n0;
    const int first_slot = slot;
    const uint32_t first_phase = phase;
    // The tile on this warp's NJ groups (column + 4 j, j < NJ): a compile-time count, so a narrower tile
    // issues fewer MMAs (the first build predicated them off, and a narrower tile then took a full one's
    // time: #957's r2/s1 capture).
    const auto tile_body = [&](auto groups_constant) {
      constexpr int NJ = decltype(groups_constant)::value;
      auto load_frags = [&](int at, int ks, uint32_t (&af)[C::MI][4], uint32_t (&bf)[C::NI][2]) {
        const uint8_t *sa = stage_a(at);
        const uint8_t *sb = stage_b(at);
        if constexpr (NJ > 0) {
#pragma unroll
          for (int mi = 0; mi < C::MI; ++mi) ldmatrix_x4(af[mi], sa + swz<C::BK>(a_row + mi * 16, 2 * ks + a_half));
        }
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
          uint32_t r[4];
          ldmatrix_x4(r, sb + swz<C::BK>((column + 4 * j) * kGroupOutputs + b_row, 2 * ks + b_half));
          bf[2 * j][0] = r[0];
          bf[2 * j][1] = r[1];
          bf[2 * j + 1][0] = r[2];
          bf[2 * j + 1][1] = r[3];
        }
      };
      float acc[C::MI][C::NI][4] = {};
      uint32_t af[2][C::MI][4];
      uint32_t bf[2][C::NI][2];
      int slot = first_slot;
      uint32_t phase = first_phase;
      mbar_wait(&full[slot], phase);
      load_frags(slot, 0, af[0], bf[0]);
      for (int kt = 0; kt < k_tiles; ++kt) {
        const int at = slot;
#pragma unroll
        for (int ks = 0; ks < C::KSTEPS; ++ks) {
          if (ks + 1 < C::KSTEPS) {
            load_frags(at, ks + 1, af[(ks + 1) & 1], bf[(ks + 1) & 1]);
          } else {
            // The stage's last ldmatrix is behind this warp: its slot is free for the loader. The next
            // stage's first fragments load under this step's MMAs.
            __syncwarp();
            if (lane == 0) mbar_arrive(&empty[at]);
            if (++slot == stages) {
              slot = 0;
              phase ^= 1;
            }
            if (kt + 1 < k_tiles) {
              mbar_wait(&full[slot], phase);
              load_frags(slot, 0, af[(ks + 1) & 1], bf[(ks + 1) & 1]);
            }
          }
#pragma unroll
          for (int mi = 0; mi < C::MI; ++mi) {
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
              mma_e4m3_mx_unit_f32(acc[mi][2 * j], af[ks & 1][mi], bf[ks & 1][2 * j]);
              mma_e4m3_mx_unit_f32(acc[mi][2 * j + 1], af[ks & 1][mi], bf[ks & 1][2 * j + 1]);
            }
          }
        }
      }

      // The sized epilogue's operations, its scales from the tile's buffer (loaded with its first stage).
      if constexpr (PROBE != 2 && NJ > 0) {
        const float *as = tile_a_scale(b);
        const __nv_bfloat16 *bs = tile_b_scale(b);
        const int gq = lane >> 2, t = lane & 3;
        float sa[C::MI][2];
#pragma unroll
        for (int mi = 0; mi < C::MI; ++mi) {
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) sa[mi][hh] = as[half * C::WARP_M + mi * 16 + gq + hh * 8];
        }
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
          const int group_col = (column + 4 * j) * kGroupOutputs;  // the group's first output in the tile
          float w[2][2];
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const __nv_bfloat162 w2 = *reinterpret_cast<const __nv_bfloat162 *>(bs + group_col + e * 8 + 2 * t);
            w[e][0] = __low2float(w2);
            w[e][1] = __high2float(w2);
          }
#pragma unroll
          for (int mi = 0; mi < C::MI; ++mi) {
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
              const int row = m0 + half * C::WARP_M + mi * 16 + gq + hh * 8;
              const float s = sa[mi][hh];
              float v[2][2];
#pragma unroll
              for (int e = 0; e < 2; ++e) {
                v[e][0] = __fmul_rn(__fmul_rn(acc[mi][2 * j + e][2 * hh], s), w[e][0]);
                v[e][1] = __fmul_rn(__fmul_rn(acc[mi][2 * j + e][2 * hh + 1], s), w[e][1]);
              }
              const std::size_t at = static_cast<std::size_t>(row) * rows + n0 + group_col;
              if constexpr (MODE == kYF32) {
                if (row < tokens) {
#pragma unroll
                  for (int e = 0; e < 2; ++e) {
                    *reinterpret_cast<float2 *>(static_cast<float *>(y) + at + e * 8 + 2 * t) =
                        make_float2(v[e][0], v[e][1]);
                  }
                }
              } else {
                // The row's 16 BF16 outputs of the group as four 8-byte stores, whole 32-byte sectors:
                // lanes t and t ^ 1 swap a pair, so an even lane holds outputs 2t .. 2t + 3 and an odd one
                // 8 + 2t - 2 .. 8 + 2t + 1 (the same values, rounded as the sized epilogue rounds them).
                const __nv_bfloat162 p0 = __floats2bfloat162_rn(v[0][0], v[0][1]);
                const __nv_bfloat162 p1 = __floats2bfloat162_rn(v[1][0], v[1][1]);
                const uint32_t u0 = *reinterpret_cast<const uint32_t *>(&p0);
                const uint32_t u1 = *reinterpret_cast<const uint32_t *>(&p1);
                const bool odd = (t & 1) != 0;
                const uint32_t got = __shfl_xor_sync(0xFFFFFFFFu, odd ? u0 : u1, 1);
                const uint2 pair = odd ? make_uint2(got, u1) : make_uint2(u0, got);
                const int first = odd ? 8 + 2 * t - 2 : 2 * t;
                if (row < tokens) {
                  *reinterpret_cast<uint2 *>(static_cast<__nv_bfloat16 *>(y) + at + first) = pair;
                }
              }
            }
          }
        }
      } else if constexpr (PROBE == 2 && NJ > 0) {
        // The ceiling's sink: every accumulator summed, stored where no value reaches, so no MMA is dropped.
        float sum = 0.0f;
#pragma unroll
        for (int mi = 0; mi < C::MI; ++mi) {
#pragma unroll
          for (int ni = 0; ni < 2 * NJ; ++ni) sum += acc[mi][ni][0] + acc[mi][ni][1] + acc[mi][ni][2] + acc[mi][ni][3];
        }
        if (sum == -1.0e-30f) static_cast<float *>(y)[tid] = sum;
      }
    };
    // This warp's groups of the tile: the first `mine` of column + 4 j.
    const int mine = tile.groups > column ? min(kWarpGroups, (tile.groups - column + 3) / 4) : 0;
    static_assert(kWarpGroups == 4, "one body for each count of a warp's groups");
    switch (mine) {
      case 4: tile_body(std::integral_constant<int, 4>{}); break;
      case 3: tile_body(std::integral_constant<int, 3>{}); break;
      case 2: tile_body(std::integral_constant<int, 2>{}); break;
      case 1: tile_body(std::integral_constant<int, 1>{}); break;
      default: tile_body(std::integral_constant<int, 0>{}); break;
    }
    // The ring after the tile's k_tiles stages.
    const int passed = first_slot + k_tiles;
    slot = passed % stages;
    phase = first_phase ^ (static_cast<uint32_t>(passed / stages) & 1u);
    __syncwarp();
    if (lane == 0) mbar_arrive(&scales_free[b]);
  }
}

// The persistent form of one plain product (one weight into BF16, or fp32 with `y_f32`) on `stream`:
// the launch plan's grid and ring for the current device, `ctas_per_sm` the kernel's occupancy (read at
// prepare), `balanced` its walk; `cta_cap` above 0 holds the grid to that many CTAs (a measurement of a
// card with that many SMs). The kernel's dynamic shared memory attribute is set (prepare).
template <int MODE, int PROBE = 0>
int32_t gemm_w8a8_persistent_launch(const char *op, const void *weight, uint32_t rows, uint32_t cols,
                                    const void *codes, const float *scales, uint32_t tokens, void *y,
                                    int32_t ctas_per_sm, bool balanced, bool dependent, uint32_t cta_cap,
                                    void *stream) {
  namespace plan = ignis::launch_plan;
  GemmPersistentArgs p{};
  void *ys[1] = {y};
  if (gemm_w8a8_args<GemmPersistentConfig>(op, &weight, &rows, ys, 1, cols, codes, scales, tokens, p.g) != 0) return -1;
  plan::DeviceRecord card;
  if (const char *why = plan::current_device_record(&card)) return fail(std::string(op) + ": " + why);
  const plan::Fp8PersistentPlan pl = plan::fp8_persistent_plan(card, ctas_per_sm, tokens, rows, balanced);
  if (pl.ctas == 0) return fail(std::string(op) + ": the persistent form does not run on this card");
  if (static_cast<uint64_t>(pl.ctas) * pl.work >= 0x80000000ull) {
    return fail(std::string(op) + ": the shape is too large for the persistent form");
  }
  p.stages = pl.stages;
  p.balanced = balanced ? 1 : 0;
  p.work = static_cast<int>(pl.work);
  p.slabs = static_cast<int>((rows + plan::kFp8PersistentSlabOutputs - 1) / plan::kFp8PersistentSlabOutputs);
  const uint32_t ctas = cta_cap > 0 && cta_cap < pl.ctas ? cta_cap : pl.ctas;
  const cudaError_t err = ignis::pdl::launch(gemm_w8a8_kernel_persistent<MODE, PROBE>, dim3(ctas),
                                             dim3(kPersistentThreads), static_cast<std::size_t>(pl.smem),
                                             static_cast<cudaStream_t>(stream), dependent, p);
  if (err != cudaSuccess) return fail(std::string(op) + ": launch failed: " + cudaGetErrorString(err));
  return check_launch(op);
}

}  // namespace
}  // namespace ignis_image

#endif  // IGNIS_IMAGE_FP8_GEMM_PERSISTENT_CUH
