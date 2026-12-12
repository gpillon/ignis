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
//               the same places), zero-filled past the tokens, and each tile's scales with its last stage.
//               An SM sub-partition holds its warps' registers in its own quarter of the file (16,384), a
//               loader warp beside two multiplying warps. The launch gives each of the three 144, which
//               leaves the SM room for a CTA of the expert residency's copy (GitHub #956, launch_plan.h's
//               kPersistentLaunchRegisters: with the whole file, 168, a call beside the copies took up to
//               1.8 times as long); the loaders give theirs back (setmaxnreg: 32) and the multiplying warps take
//               them (200), for their 128 accumulators and their fragments: a k32 step's B and the next's, a
//               row's A and the next's. (The six-bit form's loaders, which decode in registers, spill at 32:
//               it runs under a measurement switch alone.)
//   ring        `stages` stages (the plan's: as many as the SM's shared memory holds), each with a full
//               barrier (the loaders' 128 threads' cp.async.mbarrier.arrive; the six-bit form's, each
//               thread's arrive after its stores too) and an empty one (each
//               multiplying warp's arrive after its ldmatrix of the stage have landed). No CTA-wide barrier: a
//               warp waits for its stage's bytes alone, and loads the next stage's first fragments under
//               its last k32 step's MMAs. A CTA's stages are one sequence across its tiles: the ring's
//               slot and phase never restart.
//   release     (spec #954's race sweep) an arrive is not held behind a load still in flight: the stage's
//               last k32 step's fragments are consumed by MMAs the compiler places after the arrive, so the
//               arrive could land first and the loader's next boxes overwrite the slot under the read, as
//               fp8_linear's persistent form did (GitHub #956). Each lane stores a word of every
//               ldmatrix of the stage (their XOR) to the warp's word past the barriers before the arrive, a
//               store of the loaded values, which the arrive's release orders: the reads have landed when
//               the slot goes back.
//   scales      the tokens' fp32 and the weight rows' BF16 scales of a tile, one tile's in shared memory,
//               loaded with the tile's last stage. Its slot comes back once every multiplying warp has
//               released the stage the ring's depth before it, one of the same tile's (the launch holds the
//               tile's stages above the ring's), so after the tile before's stores have read its scales.
//               (Two tiles' scales, the first form's, left a copy CTA 112 bytes short of its shared memory.)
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
//   TMA         (GitHub #957, round 3) by default the loads are TMA boxes (cp.async.bulk.tensor, the 64-byte
//               swizzle in hardware: the same bytes in the same places), one elected thread of one loader warp
//               issuing a stage's A box and B's 32-output slabs, a tile's scales with its last stage; the
//               measurement switch IGNIS_FP8_W8A8_TMA=0 keeps the loader warpgroup's cp.async copies.
//   six-bit     (F6, GitHub #957, round 3) B a weight in ignis_f6_linear.h's six-bit form: the loaders read
//               each stage's records into registers, decode them as ignis_f6_to_fp8 does (F6 1: f6_rows.cuh's
//               to_e4m3, its very code; 2: to_e4m3_f16, the same codes in fewer instructions) and store
//               them where the 8-bit codes' copies would have put them, so the products read the same
//               operands with no staged copy of the matrix.
//
// PROBE: the kernel's measurement hooks, PersistentProbe below. The leaf runs PROBE 0, none; the prompt FP8
// timing tool's measurements (its ceilings, its loaders' extra instructions) are defined with that tool, in
// kernel/tests/fp8_gemm_persistent_probe.cuh (the review of spec #954: no measurement in the leaf's header).
#ifndef IGNIS_IMAGE_FP8_GEMM_PERSISTENT_CUH
#define IGNIS_IMAGE_FP8_GEMM_PERSISTENT_CUH

#include "fp8_gemm_kernel.cuh"

#include "../f6_rows.cuh"
#include "../launch_plan.h"
#include "../process_environment.h"

#include <cuda.h>

#include <stdexcept>
#include <type_traits>

namespace ignis_image {
namespace {

// The default tile's shape and stage (its STAGES is the plan's here); the loaders are one more warpgroup.
using GemmPersistentConfig = TileConfig<128, 256, 64, 4, 2, 4, 1>;
constexpr int kLoaderThreads = ignis::launch_plan::kPersistentLoaderThreads;
constexpr int kPersistentThreads = ignis::launch_plan::kPersistentThreads;
static_assert(GemmPersistentConfig::THREADS == ignis::launch_plan::kPersistentMmaThreads, "the plan's multiplying threads");
// setmaxnreg's, within the launch's.
constexpr int kLoaderRegisters = ignis::launch_plan::kPersistentLoaderRegisters;
constexpr int kMultiplierRegisters = ignis::launch_plan::kPersistentMmaRegisters;
constexpr int kGroupOutputs = 16;                                       // a B ldmatrix.x4's outputs
constexpr int kTileGroups = GemmPersistentConfig::BN / kGroupOutputs;  // 16
constexpr int kWarpGroups = kTileGroups / 4;                            // 4 a warp
constexpr int kSlabGroups = 2;                                          // a 32-output slab's
static_assert(GemmPersistentConfig::BM == ignis::launch_plan::kFp8PersistentTokens &&
                  GemmPersistentConfig::BN == ignis::launch_plan::kFp8PersistentOutputs &&
                  kSlabGroups * kGroupOutputs == static_cast<int>(ignis::launch_plan::kFp8PersistentSlabOutputs) &&
                  GemmPersistentConfig::STAGE_BYTES == ignis::launch_plan::kFp8PersistentStageBytes &&
                  GemmPersistentConfig::BM * 4 + GemmPersistentConfig::BN * 2 ==
                      ignis::launch_plan::kFp8PersistentScaleBytes,
              "the persistent tile, stage and scales as the launch plan reads them");
static_assert(GemmPersistentConfig::WM * GemmPersistentConfig::WN == 8 && GemmPersistentConfig::MI == 4 &&
                  GemmPersistentConfig::NI == 2 * kWarpGroups && GemmPersistentConfig::BK == 64,
              "8 multiplying warps of 64 tokens x four 16-output groups, 64-byte stages");
static_assert(ignis::launch_plan::kFp8PersistentReleasedBytes == GemmPersistentConfig::WM * GemmPersistentConfig::WN * 4,
              "a release word each multiplying warp");

// GitHub #957, round 3: the tensor maps of the TMA loader (TMA): A's and B's codes in 64-byte boxes of 128
// and 32 rows, swizzled by 64 bytes (the default tile's swz: chunk c of row r at c ^ ((r >> 1) & 3) in a
// 512-byte-aligned stage), and A's fp32 and B's BF16 scales in boxes of 128 and 256.
struct alignas(64) PersistentMaps {
  CUtensorMap a, b, a_scale, b_scale;
};
constexpr int kTmaBRows = 32;  // a B box: one 32-output slab

struct GemmPersistentArgs {
  GemmArgs g;      // one segment
  int stages;      // the ring's depth
  int balanced;    // 1: each CTA an equal share of the slabs; 0: the tiles in stride
  int work;        // the call's tiles (in stride) or slabs (balanced)
  int slabs;       // a 128-token tile's slabs (balanced)
};
static_assert(std::has_unique_object_representations_v<GemmPersistentArgs> &&
                  std::has_unique_object_representations_v<PersistentMaps>,
              "no padding in a launch argument: every byte of a captured node is the call's");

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
// 16-byte cp.asyncs to a shared address: whole, and zero-filled past `bytes` (16 or 0).
__device__ __forceinline__ void cp_async16_at(uint32_t dst, const void *src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async16_zfill_at(uint32_t dst, const void *src, uint32_t bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes));
}
// A 16-byte cp.async issued where `pass` < `passes`, the test made in the copy's own predicate where it
// stands (not held across a loop in registers).
__device__ __forceinline__ void cp_async16_below(uint32_t dst, const void *src, int pass, int passes) {
  asm volatile("{\n .reg .pred p;\n setp.gt.s32 p, %2, %3;\n @p cp.async.cg.shared.global [%0], [%1], 16;\n}\n" ::"r"(dst),
               "l"(src), "r"(passes), "r"(pass));
}
__device__ __forceinline__ void st_shared_v4(uint32_t dst, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n" ::"r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
// One lane of the (converged) warp.
__device__ __forceinline__ bool elect_one() {
  uint32_t elected = 0;
  asm volatile("{\n .reg .pred p;\n .reg .b32 r;\n elect.sync r|p, 0xffffffff;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(elected));
  return elected != 0;
}
// TMA: the barrier's next phase also waits for `bytes` bytes of bulk copies (this thread's arrive).
__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t *bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
// TMA: the box of `map` at {x, y} (x the inner coordinate, in elements) into shared memory at `dst`, its
// bytes counted on `bar`; and the one-dimensional box at {x}.
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap *map, int x, int y, uint64_t *bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::"r"(dst),
      "l"(reinterpret_cast<uint64_t>(map)), "r"(x), "r"(y), "r"(smem_u32(bar))
      : "memory");
}
__device__ __forceinline__ void tma_load_1d(uint32_t dst, const CUtensorMap *map, int x, uint64_t *bar) {
  asm volatile("cp.async.bulk.tensor.1d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2}], [%3];\n" ::"r"(dst),
               "l"(reinterpret_cast<uint64_t>(map)), "r"(x), "r"(smem_u32(bar))
               : "memory");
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

// The persistent kernel's measurement hooks: PROBE 0, the leaf's product, has none of them. A measurement
// specializes another PROBE where its tool is built (kernel/tests/fp8_gemm_persistent_probe.cuh).
//   kLoads      every stage loaded; else the ring is filled once with the call's first stages, then not.
//   kStores     the epilogue stores the outputs; else `sink` takes the accumulators.
//   after_stage a loader thread's chain after each stage's arrive (`links` in, the next out).
//   keep        the loaders' chain at their end, kept live.
template <int PROBE> struct PersistentProbe;
template <> struct PersistentProbe<0> {
  static constexpr bool kLoads = true;
  static constexpr bool kStores = true;
  __device__ __forceinline__ static uint32_t after_stage(uint32_t links) { return links; }
  __device__ __forceinline__ static void keep(uint32_t, int, void *) {}
  template <int NI, class Acc> __device__ __forceinline__ static void sink(const Acc &, void *, int) {}
};

template <int MODE, int PROBE = 0, int F6 = 0, bool TMA = false>
__global__ void __maxnreg__(ignis::launch_plan::kPersistentLaunchRegisters)
    gemm_w8a8_kernel_persistent(GemmPersistentArgs p, const __grid_constant__ PersistentMaps maps) {
  using C = GemmPersistentConfig;
  using Probe = PersistentProbe<PROBE>;
  static_assert(!TMA || (PROBE == 0 && F6 == 0), "the TMA loader loads the 8-bit product");
  static_assert(MODE == kYBf16 || MODE == kYF32, "a plain product, BF16 or fp32");
  static_assert(F6 == 0 || PROBE == 0, "the measurements measure the 8-bit codes' route");
  constexpr bool kLoads = Probe::kLoads;
  static_assert(F6 >= 0 && F6 <= 2, "8-bit codes, or six-bit ones decoded through fp32 or FP16");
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
  // [stages x STAGE_BYTES][BM fp32 + BN BF16 scales][full x stages][empty x stages][a release word each
  // multiplying warp]
  unsigned char *scale_base = smem_raw + stages * C::STAGE_BYTES;
  constexpr int kScaleBytes = C::BM * 4 + C::BN * 2;
  uint64_t *full = reinterpret_cast<uint64_t *>(scale_base + kScaleBytes);
  uint64_t *empty = full + stages;
  uint32_t *const released = reinterpret_cast<uint32_t *>(empty + stages);
  auto stage_a = [&](int slot) { return smem_raw + slot * C::STAGE_BYTES; };
  auto stage_b = [&](int slot) { return smem_raw + slot * C::STAGE_BYTES + C::BM * C::BK; };
  float *const tile_a_scale = reinterpret_cast<float *>(scale_base);
  __nv_bfloat16 *const tile_b_scale = reinterpret_cast<__nv_bfloat16 *>(scale_base + C::BM * 4);

  if (tid == 0) {
    for (int s = 0; s < stages; ++s) {
      // F6: each loader thread's copies' arrive and its own after its stores; TMA: the issuing thread's.
      mbar_init(&full[s], TMA ? 1 : F6 != 0 ? 2 * kLoaderThreads : kLoaderThreads);
      mbar_init(&empty[s], C::WM * C::WN);
    }
    if constexpr (TMA) {
      // The barriers' initialisation seen by the bulk copies; the swizzle read from address bits 7-8.
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      if ((smem_u32(smem_raw) & 511u) != 0) __trap();
    }
  }
  __syncthreads();
  ignis::pdl::launch_dependents();
  ignis::pdl::wait();
  const int k_tiles = static_cast<int>(static_cast<uint32_t>(cols_i) / C::BK);

  if (warp >= C::WM * C::WN) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(kLoaderRegisters));
    PersistentWalk walk(p.balanced, p.work, p.slabs, rows, p.g.m_tiles, p.g.n_tiles);
    PersistentTile tile;
    const int ltid = tid - C::THREADS;
    if constexpr (TMA) {
      // GitHub #957, round 3: one warp walks the stages and one thread of it, elected, issues each stage's
      // boxes (A's, and B's one a 32-output slab of the tile's) and, with a tile's last stage, its scales'
      // boxes; rows past the tensors arrive as zeros. The warp runs as one, so the maps' addresses stay
      // uniform.
      if (ltid >= 32) return;
      int slot = 0;
      uint32_t phase = 0;
      while (walk.next(tile)) {
        const int slabs = (tile.groups * kGroupOutputs + kTmaBRows - 1) / kTmaBRows;
        const uint32_t stage_bytes = static_cast<uint32_t>(C::BM * C::BK + slabs * kTmaBRows * C::BK);
        for (int kt = 0; kt < k_tiles; ++kt) {
          mbar_wait(&empty[slot], phase ^ 1);
          if (elect_one()) {
            const uint32_t sa = smem_u32(stage_a(slot)), sb = smem_u32(stage_b(slot));
            if (kt + 1 == k_tiles) {  // the tile's scales too (the header's scales)
              mbar_arrive_expect_tx(&full[slot], stage_bytes + static_cast<uint32_t>(kScaleBytes));
              tma_load_1d(smem_u32(tile_a_scale), &maps.a_scale, tile.m0, &full[slot]);
              tma_load_1d(smem_u32(tile_b_scale), &maps.b_scale, tile.n0, &full[slot]);
            } else {
              mbar_arrive_expect_tx(&full[slot], stage_bytes);
            }
            const int k0 = kt * C::BK;
            tma_load_2d(sa, &maps.a, k0, tile.m0, &full[slot]);
            for (int s = 0; s < slabs; ++s) {
              tma_load_2d(sb + static_cast<uint32_t>(s * kTmaBRows * C::BK), &maps.b, k0, tile.n0 + s * kTmaBRows,
                          &full[slot]);
            }
          }
          __syncwarp();
          if (++slot == stages) {
            slot = 0;
            phase ^= 1;
          }
        }
      }
      return;
    }
    // A's codes (and B's 8-bit ones): thread l copies 16-byte chunk (l & 3) of rows (l >> 2) + 32 i. The
    // swizzle's term repeats every 8 rows, so a thread's copies land at one shared address and passes of
    // 2,048 bytes in every stage (GitHub #957, round 3: a base and immediates, the reviewer's count of
    // 108 instructions a warp a stage for 12 copies down to the copies and a pointer's steps).
    const int part = ltid & 3, row0 = ltid >> 2;
    constexpr int kRowStep = kLoaderThreads / 4;               // 32 rows a pass
    constexpr uint32_t kPassBytes = kRowStep * C::BK;          // their 2,048 shared bytes
    const uint32_t ring = smem_u32(smem_raw);
    const uint32_t a_dst = ring + static_cast<uint32_t>(swz<C::BK>(row0, part));
    const std::size_t cols = static_cast<std::size_t>(cols_i);
    const std::size_t pass_src = kRowStep * cols;
    const uint32_t pass32 = static_cast<uint32_t>(pass_src);  // the launch holds it below 2^32
    // F6 (GitHub #957, round 3): B's six-bit records (ignis_f6_linear.h's form), decoded here. Thread l
    // takes chunks 2h and 2h + 1 (h = l & 1) of a stage's four of rows (l >> 1) + 64 i: its nibbles' 16
    // bytes, crumbs' 8 and shift byte, then f6_rows::to_e4m3 of each chunk (ignis_f6_to_fp8's bytes) into
    // the stage's swizzled row, where the 8-bit codes' copies would have put them.
    const int h = ltid & 1, f6_row0 = ltid >> 1;
    constexpr int kF6RowStep = kLoaderThreads / 2;             // 64 rows a pass
    constexpr uint32_t kF6PassBytes = kF6RowStep * C::BK;      // their 4,096 shared bytes
    const std::size_t record = ignis::f6_rows::row_bytes(cols_i);
    const uint32_t record32 = static_cast<uint32_t>(record);
    // From the nibbles at 32 kt + 16 h: the crumbs at cols / 2 + 16 kt + 8 h, the shifts at 3 cols / 4 + 2 kt + h.
    const int crumb_at = cols_i / 2, shift_at = cols_i / 4 * 3;
    const uint32_t f6_dst = ring + C::BM * C::BK + static_cast<uint32_t>(swz<C::BK>(f6_row0, 2 * h));
    const int f6_next = swz<C::BK>(f6_row0, 2 * h + 1) - swz<C::BK>(f6_row0, 2 * h);  // chunk 2h + 1's place
    int slot = 0, filled = 0;
    uint32_t phase = 0;
    uint32_t chain = static_cast<uint32_t>(tid);  // Probe::after_stage's, through the tiles by value
    while (walk.next(tile)) {
      const uint8_t *const a_first = a + static_cast<std::size_t>(tile.m0 + row0) * cols + part * 16;
      const uint8_t *const b_first = weight + static_cast<std::size_t>(tile.n0 + row0) * cols + part * 16;
      const uint8_t *const f6_first = weight + static_cast<std::size_t>(tile.n0) * record + 16 * h;
      const int b_rows = tile.groups * kGroupOutputs;  // B's rows to load (the tile's outputs)
      const int first_slot = slot, first_filled = filled;
      const uint32_t first_phase = phase;
      // The tile's stages, compiled for a whole tile (every row of A a token's, all 256 of B's) with no
      // predicate, and for a tile at an edge. Its state as values: the body writes nothing it captures
      // (a written capture would live in local memory).
      const bool a_whole = tile.m0 + C::BM <= tokens;
      // This thread's B passes inside the tile's outputs (8 on a whole tile): the same in a warp, whose rows
      // are 8 consecutive ones, since a tile's outputs are a multiple of 16.
      const int b_passes = min(C::BN / kRowStep, max(0, (b_rows - row0 + kRowStep - 1) / kRowStep));
      const auto tile_stages = [&](auto whole_constant, auto a_whole_constant) {
        constexpr bool kWhole = decltype(whole_constant)::value;      // A's and B's every row
        constexpr bool kAWhole = decltype(a_whole_constant)::value;  // A's every row (B's maybe not)
        int slot = first_slot, filled = first_filled;
        uint32_t phase = first_phase;
        const uint8_t *ga = a_first, *gb = b_first;  // the stage's sources, stepped 64 bytes a stage
        // F6: the tile's first row's nibbles (32 bytes a stage, this thread's 16 at 16 h), stepped a stage at
        // a time; a row's crumbs (16 a stage, 8 at 8 h) and shift (2 a stage, 1 at h) at fixed distances.
        const uint8_t *gf = f6_first;
        uint32_t links = chain;
        for (int kt = 0; kt < k_tiles; ++kt) {
          // F6: the stage's records into registers first, under the wait for its slot.
          uint4 nib[C::BN / kF6RowStep];
          uint2 crumb[C::BN / kF6RowStep];
          uint32_t shift[C::BN / kF6RowStep];
          if constexpr (F6 != 0) {
            // Every pass loads (a row past the tile's outputs the tile's last row again, never stored): no
            // branch between the loads, no read past the matrix.
            const int to_crumb = crumb_at - 16 * kt - 8 * h, to_shift = shift_at - 30 * kt - 15 * h;
#pragma unroll
            for (int i = 0; i < C::BN / kF6RowStep; ++i) {
              const uint8_t *r = gf + static_cast<uint32_t>(min(f6_row0 + kF6RowStep * i, b_rows - 1)) * record32;
              nib[i] = __ldg(reinterpret_cast<const uint4 *>(r));
              crumb[i] = __ldg(reinterpret_cast<const uint2 *>(r + to_crumb));
              shift[i] = __ldg(r + to_shift);
            }
          }
          mbar_wait(&empty[slot], phase ^ 1);
          if constexpr (kLoads) {
            // The tile's scales, beside its last stage (the header's scales).
            if (kt + 1 == k_tiles) {
              static_assert(C::BM == kLoaderThreads && C::BN / 8 <= kLoaderThreads, "a scale chunk a loader thread");
              const bool a_ok = tile.m0 + ltid < tokens;
              cp_async4_zfill(tile_a_scale + ltid, a_scale + (a_ok ? tile.m0 + ltid : 0), a_ok);
              if (ltid < C::BN / 8) {
                const bool ok = 8 * ltid < b_rows;
                cp_async16_zfill(tile_b_scale + 8 * ltid, weight_scale + (ok ? tile.n0 + 8 * ltid : 0), ok);
              }
            }
          }
          // A measurement that loads nothing (!Probe::kLoads) still fills the ring once with the call's codes: its
          // MMAs multiply real operands.
          const bool load = kLoads || filled < stages;
          const uint32_t sa = a_dst + static_cast<uint32_t>(slot) * C::STAGE_BYTES;
          if (load) {
            const uint32_t sb = sa + C::BM * C::BK;
            if constexpr (kWhole) {
#pragma unroll
              for (int i = 0; i < C::BM / kRowStep; ++i) cp_async16_at(sa + i * kPassBytes, ga + i * pass_src);
              if constexpr (F6 == 0) {
#pragma unroll
                for (int i = 0; i < C::BN / kRowStep; ++i) cp_async16_at(sb + i * kPassBytes, gb + i * pass_src);
              }
            } else {
              // An edge tile: A's rows past the tokens zero-filled (a rolled loop: its tests are not held
              // across the stages, in registers the loaders have no room for), unless A is whole; B's rows
              // past its outputs not loaded, each copy's test made in its own predicate at each stage (the
              // round 2 form's predicates, held across the stages, spilled; a rolled loop cost the
              // balanced walk's partial tiles 4-21% of their cycles: #957's round 3 capture).
              if constexpr (kAWhole) {
#pragma unroll
                for (int i = 0; i < C::BM / kRowStep; ++i) cp_async16_at(sa + i * kPassBytes, ga + i * pass_src);
              } else {
#pragma unroll 1
                for (int i = 0; i < C::BM / kRowStep; ++i) {
                  const bool ok = tile.m0 + row0 + kRowStep * i < tokens;
                  cp_async16_zfill_at(sa + i * kPassBytes, ok ? ga + i * pass_src : a, ok ? 16u : 0u);
                }
              }
              if constexpr (F6 == 0) {
#pragma unroll
                for (int i = 0; i < C::BN / kRowStep; ++i) {
                  cp_async16_below(sb + i * kPassBytes, gb + static_cast<uint32_t>(i) * pass32, i, b_passes);
                }
              }
            }
          }
          if constexpr (F6 != 0) {
            // The full barrier counts two arrives a thread: its copies' (A's, the scales), once they land,
            // and its own below, which releases its stores.
            mbar_arrive_copies(&full[slot]);
            const uint32_t sb = f6_dst + static_cast<uint32_t>(slot) * C::STAGE_BYTES;
            const int j = 4 * kt + 2 * h;
#pragma unroll
            for (int i = 0; i < C::BN / kF6RowStep; ++i) {
              if (kWhole || f6_row0 + kF6RowStep * i < b_rows) {
                namespace f6 = ignis::f6_rows;
                const uint32_t at = sb + i * kF6PassBytes;
                const f6::Chunk first{make_uint2(nib[i].x, nib[i].y), crumb[i].x, shift[i]};
                const f6::Chunk second{make_uint2(nib[i].z, nib[i].w), crumb[i].y, shift[i]};
                if constexpr (F6 == 1) {
                  st_shared_v4(at, f6::to_e4m3(first, j));
                  st_shared_v4(at + f6_next, f6::to_e4m3(second, j + 1));
                } else {
                  st_shared_v4(at, f6::to_e4m3_f16(first, j));
                  st_shared_v4(at + f6_next, f6::to_e4m3_f16(second, j + 1));
                }
              }
            }
            mbar_arrive(&full[slot]);
          } else if (load) {
            // The stage's full barrier completes once this thread's copies land.
            mbar_arrive_copies(&full[slot]);
          } else {
            mbar_arrive(&full[slot]);
          }
          links = Probe::after_stage(links);
          ga += C::BK;
          gb += C::BK;
          gf += 32;
          ++filled;
          if (++slot == stages) {
            slot = 0;
            phase ^= 1;
          }
        }
        return links;
      };
      // (The six-bit loaders keep one body: their whole tile's unpredicated loads, all four rows' records
      // live together, would not fit their 56 registers.)
      if (F6 == 0 && a_whole && b_rows == C::BN) {
        chain = tile_stages(std::true_type{}, std::true_type{});
      } else if (F6 == 0 && a_whole) {
        chain = tile_stages(std::false_type{}, std::true_type{});
      } else {
        chain = tile_stages(std::false_type{}, std::false_type{});
      }
      // The ring after the tile's k_tiles stages.
      const int passed = first_slot + k_tiles;
      slot = passed % stages;
      phase = first_phase ^ (static_cast<uint32_t>(passed / stages) & 1u);
      filled = first_filled + k_tiles;
    }
    cp_async_wait<0>();
    Probe::keep(chain, tokens, y);
    return;
  }

  // The multiplying warps: warp w, tokens 64 (w & 1) on of the tile, groups (w >> 1) + 4 j.
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(kMultiplierRegisters));
  PersistentWalk walk(p.balanced, p.work, p.slabs, rows, p.g.m_tiles, p.g.n_tiles);
  PersistentTile tile;
  const int half = warp & 1, column = warp >> 1;
  const int a_row = half * C::WARP_M + (lane & 15);
  const int a_half = lane >> 4;
  const int b_row = (lane & 7) + ((lane >> 4) << 3);
  const int b_half = (lane >> 3) & 1;
  int slot = 0;
  uint32_t phase = 0;
  while (walk.next(tile)) {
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
      // Row mi's A fragment of step ks of the stage at `at`, and the step's B fragments.
      auto load_a = [&](int at, int ks, int mi, uint32_t (&f)[4]) {
        if constexpr (NJ > 0) ldmatrix_x4(f, stage_a(at) + swz<C::BK>(a_row + mi * 16, 2 * ks + a_half));
      };
      auto load_b = [&](int at, int ks, uint32_t (&f)[C::NI][2]) {
        const uint8_t *sb = stage_b(at);
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
          uint32_t r[4];
          ldmatrix_x4(r, sb + swz<C::BK>((column + 4 * j) * kGroupOutputs + b_row, 2 * ks + b_half));
          f[2 * j][0] = r[0];
          f[2 * j][1] = r[1];
          f[2 * j + 1][0] = r[2];
          f[2 * j + 1][1] = r[3];
        }
      };
      float acc[C::MI][C::NI][4] = {};
      uint32_t af[2][4] = {};
      uint32_t bf[2][C::NI][2] = {};
      static_assert(C::MI % 2 == 0 && C::KSTEPS % 2 == 0, "each step's row 0 in af[0], each stage's step 0 in bf[0]");
      int slot = first_slot;
      uint32_t phase = first_phase;
      mbar_wait(&full[slot], phase);
      load_b(slot, 0, bf[0]);
      load_a(slot, 0, 0, af[0]);
      for (int kt = 0; kt < k_tiles; ++kt) {
        const int at = slot;
        const bool more = kt + 1 < k_tiles;
        if (++slot == stages) {
          slot = 0;
          phase ^= 1;
        }
        uint32_t landed = 0;  // a word of every ldmatrix of the stage, each read where its MMAs read it
#pragma unroll
        for (int ks = 0; ks < C::KSTEPS; ++ks) {
          // The next step's B under this step's MMAs: the stage's next step's, or the next stage's first.
          if (ks + 1 < C::KSTEPS) {
            load_b(at, ks + 1, bf[(ks + 1) & 1]);
          } else if (more) {
            mbar_wait(&full[slot], phase);
            load_b(slot, 0, bf[(ks + 1) & 1]);
          }
#pragma unroll
          for (int j = 0; j < NJ; ++j) landed ^= bf[ks & 1][2 * j][0];
#pragma unroll
          for (int mi = 0; mi < C::MI; ++mi) {
            // The next row's A under this row's MMAs.
            if (mi + 1 < C::MI) {
              load_a(at, ks, mi + 1, af[(mi + 1) & 1]);
              landed ^= af[mi & 1][0];
            } else if (ks + 1 < C::KSTEPS) {
              load_a(at, ks + 1, 0, af[(mi + 1) & 1]);
              landed ^= af[mi & 1][0];
            } else {
              // The stage's last ldmatrix is behind this warp: its slot goes back to the loader once its
              // reads have landed (the header's release: the store waits for every fragment of the stage,
              // the arrive for the store).
              landed ^= af[mi & 1][0];
              asm volatile("st.shared.b32 [%0], %1;\n" ::"r"(smem_u32(released + warp)), "r"(landed) : "memory");
              __syncwarp();
              if (lane == 0) mbar_arrive(&empty[at]);
              if (more) load_a(slot, 0, 0, af[(mi + 1) & 1]);
            }
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
              mma_e4m3_mx_unit_f32(acc[mi][2 * j], af[mi & 1], bf[ks & 1][2 * j]);
              mma_e4m3_mx_unit_f32(acc[mi][2 * j + 1], af[mi & 1], bf[ks & 1][2 * j + 1]);
            }
          }
        }
      }

      // The sized epilogue's operations, its scales loaded with its last stage.
      if constexpr (Probe::kStores && NJ > 0) {
        const float *as = tile_a_scale;
        const __nv_bfloat16 *bs = tile_b_scale;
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
      } else if constexpr (NJ > 0) {
        Probe::template sink<2 * NJ>(acc, y, tid);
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
  }
}

// The persistent form of one plain product (one weight into BF16, or fp32 with `y_f32`; F6: a weight in the
// six-bit form, ignis_f6_admits' shapes, which the caller checks) on `stream`:
// the launch plan's grid and ring for the current device, `ctas_per_sm` the kernel's occupancy (read at
// prepare), `balanced` its walk; `cta_cap` above 0 holds the grid to that many CTAs (a measurement of a
// card with that many SMs). The kernel's dynamic shared memory attribute is set (prepare).
// GitHub #957, round 3: the measurement switch IGNIS_FP8_W8A8_TMA (process_environment.h KeptSwitch), read
// by ignis_image_gemm_prepare at load and kept for the launches of the persistent form's 8-bit product (the
// review of spec #954: no launch reads the environment): unset or `1`, its loads are TMA boxes issued by one
// thread where the call's scales are 16-byte aligned; `0`, the loader warpgroup's 16-byte cp.async copies
// (round 2's form, its instructions cut in round 3). The same bytes in the same places either way. Throws
// std::invalid_argument, naming the variable, on any other value.
inline bool parse_persistent_tma_switch() {
  return ignis::named_switch("IGNIS_FP8_W8A8_TMA", true, {{"0", false}, {"1", true}});
}
inline ignis::KeptSwitch<bool> &persistent_tma_kept() {
  static ignis::KeptSwitch<bool> kept{parse_persistent_tma_switch};
  return kept;
}
inline bool persistent_tma_switch() { return persistent_tma_kept().get(); }

// The tensor maps of a call (PersistentMaps); the driver's message where one cannot be made.
inline const char *persistent_maps(const GemmArgs &g, PersistentMaps &m) {
  const auto encode = [](CUtensorMap &map, CUtensorMapDataType type, uint32_t rank, const void *base,
                         const cuuint64_t *dims, const cuuint64_t *strides, const cuuint32_t *box,
                         CUtensorMapSwizzle swizzle) {
    const cuuint32_t unit[2] = {1, 1};
    return cuTensorMapEncodeTiled(&map, type, rank, const_cast<void *>(base), dims, strides, box, unit,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  };
  using C = GemmPersistentConfig;
  const auto cols = static_cast<cuuint64_t>(g.cols);
  const cuuint64_t a_dims[2] = {cols, static_cast<cuuint64_t>(g.tokens)}, b_dims[2] = {cols, static_cast<cuuint64_t>(g.seg[0].rows)};
  const cuuint64_t stride[1] = {cols};  // a row's bytes (a one-dimensional map reads none)
  const cuuint32_t a_box[2] = {C::BK, C::BM}, b_box[2] = {C::BK, kTmaBRows};
  const cuuint64_t as_dims[1] = {static_cast<cuuint64_t>(g.tokens)}, bs_dims[1] = {static_cast<cuuint64_t>(g.seg[0].rows)};
  const cuuint32_t as_box[1] = {C::BM}, bs_box[1] = {C::BN};
  if (encode(m.a, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, g.a, a_dims, stride, a_box, CU_TENSOR_MAP_SWIZZLE_64B) != CUDA_SUCCESS ||
      encode(m.b, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, g.seg[0].b, b_dims, stride, b_box, CU_TENSOR_MAP_SWIZZLE_64B) != CUDA_SUCCESS ||
      encode(m.a_scale, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 1, g.a_scale, as_dims, stride, as_box, CU_TENSOR_MAP_SWIZZLE_NONE) != CUDA_SUCCESS ||
      encode(m.b_scale, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 1, g.seg[0].b_scale, bs_dims, stride, bs_box, CU_TENSOR_MAP_SWIZZLE_NONE) != CUDA_SUCCESS) {
    return "a tensor map of the call could not be made";
  }
  return nullptr;
}

template <int MODE, int PROBE = 0, int F6 = 0>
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
  if (static_cast<int32_t>(cols / GemmPersistentConfig::BK) <= pl.stages) {
    return fail(std::string(op) + ": the persistent form takes more 64-input stages than its ring's " +
                std::to_string(pl.stages));
  }
  if (static_cast<uint64_t>(pl.ctas) * pl.work >= 0x80000000ull || 32ull * cols >= 0x100000000ull) {
    return fail(std::string(op) + ": the shape is too large for the persistent form");
  }
  p.stages = pl.stages;
  p.balanced = balanced ? 1 : 0;
  p.work = static_cast<int>(pl.work);
  p.slabs = static_cast<int>((rows + plan::kFp8PersistentSlabOutputs - 1) / plan::kFp8PersistentSlabOutputs);
  const uint32_t ctas = cta_cap > 0 && cta_cap < pl.ctas ? cta_cap : pl.ctas;
  // GitHub #957, round 3: the 8-bit product's loads as TMA boxes where the switch and the scales' alignment
  // allow (a box's global address is 16-byte aligned); the kernel takes its tensor maps as a parameter,
  // so a captured graph holds them.
  alignas(64) PersistentMaps maps{};
  bool tma = false;
  if constexpr (PROBE == 0 && F6 == 0) {
    try {
      tma = persistent_tma_switch() && (reinterpret_cast<uintptr_t>(scales) & 15u) == 0;
    } catch (const std::invalid_argument &e) {
      return fail(std::string(op) + ": " + e.what());
    }
    if (tma) {
      if (const char *why = persistent_maps(p.g, maps)) return fail(std::string(op) + ": " + why);
    }
  }
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(ctas);
  cfg.blockDim = dim3(kPersistentThreads);
  cfg.dynamicSmemBytes = static_cast<std::size_t>(pl.smem);
  cfg.stream = static_cast<cudaStream_t>(stream);
  cfg.attrs = &attr;
  cfg.numAttrs = dependent && ignis::pdl::available() ? 1 : 0;
  void *params[2] = {&p, &maps};
  const void *kernel = reinterpret_cast<const void *>(gemm_w8a8_kernel_persistent<MODE, PROBE, F6>);
  if constexpr (PROBE == 0 && F6 == 0) {
    if (tma) kernel = reinterpret_cast<const void *>(gemm_w8a8_kernel_persistent<MODE, 0, 0, true>);
  }
  const cudaError_t err = cudaLaunchKernelExC(&cfg, kernel, params);
  if (err != cudaSuccess) return fail(std::string(op) + ": launch failed: " + cudaGetErrorString(err));
  return check_launch(op);
}

}  // namespace
}  // namespace ignis_image

#endif  // IGNIS_IMAGE_FP8_GEMM_PERSISTENT_CUH
