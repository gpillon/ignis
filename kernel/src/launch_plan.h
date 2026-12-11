// ignis kernel leaf: the device record and the launch plans of spec #954's prompt kernels -- OURS
// (GitHub #955).
//
// A card's properties are read once per device into one record (device_record.cu), and the launch
// plan of each kernel spec #954 changes is a pure function of it: the QSA indexer's wave and its prompt
// score's grid (flash_next/indexer.cu), the dense products' 16-bit route (fp8_linear.cu's portable
// form, fp8_linear_tiled.cu's tiles), their FP8 route's tile (image/fp8_gemm.cu), the trellis experts'
// 8-bit prompt route (moe_prefill_w8a8.cu) and the QSA sparse attend's prompt forms
// (flash_next/qsa_sparse.cu), and the hyper-connection mixes' 8-bit prompt products and prompt norm
// (#958: flash_next/hc_prompt8_int8.cu, flash_next/hc.cu). A plan reads the card from its record alone, never a constant tuned on
// one card, so a test with no card holds what it gives any card (kernel/tests/test_launch_plan.cpp).
// #955 moved each plan here as it was: on every card each gives the grid its kernel launched before, but
// the QSA indexer's wave and its score's grid, which #950 changed.
//
// Host code with no CUDA header, so that test builds linked against nothing. A kernel's shape that a
// plan reads (a tile's rows and tokens) is a constant here, and the kernel's source asserts its own
// against it.
#ifndef IGNIS_LAUNCH_PLAN_H
#define IGNIS_LAUNCH_PLAN_H

#include "ignis_image_gemm.h"  // IGNIS_IMAGE_TILE_*

#include <cstdint>

namespace ignis::launch_plan {

// ---- the device record ----------------------------------------------------------------------------

// What a launch plan may read of a card.
struct DeviceRecord {
  int32_t sms = 0;          // multiprocessors
  int64_t l2_bytes = 0;     // the L2 cache's size
  int32_t smem_per_sm = 0;  // shared memory an SM holds, in bytes
  int32_t major = 0;        // compute capability
  int32_t minor = 0;
};

// [device_record.cu] The record of `device`, read on the first call for it and kept: the CUDA
// runtime's attribute queries, which create no context. nullptr, or why the card did not say.
// Thread-safe; after the first call for a device an atomic load, so it costs nothing at a launch, but
// make that first call at load, outside any stream capture.
const char *device_record(int device, DeviceRecord *out);
// The current device's (cudaGetDevice).
const char *current_device_record(DeviceRecord *out);

// A launch's grid.
struct Grid {
  uint32_t x = 1, y = 1, z = 1;
};

// ---- the QSA indexer (flash_next/indexer.cu) -------------------------------------------------------

// The prompt score's tile on the tensor cores: a CTA's rows, and the key blocks of each of its stages.
inline constexpr int32_t kIndexerScoreRows = 64;
inline constexpr int32_t kIndexerScoreBlocks = 32;

// The rows of the wave the load's scratch holds (select_scratch_bytes): one wave's queries and scores at
// the load's bound, #931's 256 rows, kept so that the VRAM plan does not move (GitHub #950).
inline constexpr int32_t kIndexerScratchWaveRows = 256;

// A wave row's queries: four heads of 128 BF16 values.
inline constexpr int64_t kIndexerQueryBytes = 4 * 128 * 2;

// GitHub #950: the share of the card's L2, in eighths, that a wave fills. On the RTX 5090 at ~254,000 tokens
// #950's sweep found the select's knee between 320 rows (81 MB of scores, 97 MB with the keys) and 384 (98 MB
// of scores): 7/8 with a power of two takes 256 rows there, and 1,024 at 65,536 tokens, the sweep's best.
inline constexpr int64_t kIndexerWaveL2Eighths = 7;

// The rows of a wave (GitHub #950): select() prepares, scores and selects a lane's `rows` rows, whose
// blocks number at most `blocks` and whose selections hold `width` tokens, in waves of this many, so that
// the select reads from L2 the scores the score just wrote. The largest power of two times one score
// tile whose footprint -- a row's scores (4 bytes a block), queries and selection (4 bytes a token), and
// the lane's block keys (256 bytes a block) -- fits kIndexerWaveL2Eighths of the L2; one tile where none
// does; never more than the rows, nor than `room` bytes of scratch hold of a wave's queries and scores
// (each buffer 256-byte aligned). A power of two, so that a read changes its waves a chunk (and with them
// its prompt graph's nodes) a few times at most.
inline int32_t indexer_wave_rows(const DeviceRecord &d, int32_t rows, int32_t blocks, int32_t width, int64_t room) {
  const auto aligned = [](int64_t bytes) { return (bytes + 255) / 256 * 256; };
  const auto bytes = [&](int64_t w) {
    return aligned(w * kIndexerQueryBytes) + aligned(w * 4 * static_cast<int64_t>(blocks));
  };
  const int64_t per_row = 4 * static_cast<int64_t>(blocks) + kIndexerQueryBytes + 4 * static_cast<int64_t>(width);
  const int64_t budget = d.l2_bytes * kIndexerWaveL2Eighths / 8 - 256 * static_cast<int64_t>(blocks);
  int32_t wave = kIndexerScoreRows;
  while (wave < rows && 2 * wave * per_row <= budget && bytes(2 * wave < rows ? 2 * wave : rows) <= room) {
    wave *= 2;
  }
  if (wave > rows) wave = rows;
  while (wave > 1 && bytes(wave) > room) wave /= 2;
  return wave;
}

struct IndexerScoreGrid {
  uint32_t x = 1, y = 1;  // stage groups x row tiles
  int32_t span = 1;       // the stages each CTA walks
};

// The prompt score's grid for `rows` rows whose blocks are bounded by `bound_blocks`: one wave of CTAs
// on the card, `ctas_per_sm` of them an SM (the kernel's occupancy, which the runtime reports), each
// walking `span` consecutive stages of its row tile. Each row tile takes floor(SMs x CTAs an SM / row
// tiles) CTAs, one at least (GitHub #950: #931's span, ceil(stages x row tiles / that room), could split
// a tile into one CTA more: 172 CTAs on 170 SMs at ~254,000 tokens, a second wave of two).
inline IndexerScoreGrid indexer_score_grid(const DeviceRecord &d, int32_t ctas_per_sm, int32_t rows,
                                           int32_t bound_blocks) {
  const int32_t stages_raw = (bound_blocks + kIndexerScoreBlocks - 1) / kIndexerScoreBlocks;
  const int32_t stages = stages_raw > 1 ? stages_raw : 1;
  const int32_t row_tiles = (rows + kIndexerScoreRows - 1) / kIndexerScoreRows;
  const int64_t room = static_cast<int64_t>(d.sms) * ctas_per_sm;
  const int64_t parts = room / row_tiles > 1 ? room / row_tiles : 1;
  IndexerScoreGrid g;
  g.span = static_cast<int32_t>((stages + parts - 1) / parts);
  g.x = static_cast<uint32_t>((stages + g.span - 1) / g.span);
  g.y = static_cast<uint32_t>(row_tiles);
  return g;
}

// ---- the dense products' 16-bit route (fp8_linear.cu, fp8_linear_tiled.cu) -------------------------

// The tiled form's tiles (GitHub #822), largest first: tokens (BM) x outputs (BN) a CTA. The indices
// are fp8_linear_internal.cuh's Fp8Tile.
inline constexpr int32_t kFp8LinearTile128x128 = 0;
inline constexpr int32_t kFp8LinearTile64x64 = 1;
inline constexpr int32_t kFp8LinearTile32x64 = 2;
inline constexpr int32_t kFp8LinearTiles = 3;
inline constexpr uint32_t kFp8LinearTileTokens[kFp8LinearTiles] = {128, 64, 32};
inline constexpr uint32_t kFp8LinearTileOutputs[kFp8LinearTiles] = {128, 64, 64};

// The tile a call of `rows` outputs x `tokens` tokens takes: the largest no taller than twice the
// call's tokens whose grid gives the SMs at least 0.6 CTA each, else the smallest. The rule that picked
// the fastest tile of each dense FP8 call of #822's sweep, within noise.
inline int32_t fp8_linear_tile(const DeviceRecord &d, uint32_t rows, uint32_t tokens) {
  constexpr uint32_t kTallest = 2;
  constexpr uint64_t kFillTenths = 6;
  const uint64_t sms = static_cast<uint64_t>(d.sms);
  for (int32_t t = 0; t < kFp8LinearTiles - 1; ++t) {
    const uint32_t bm = kFp8LinearTileTokens[t], bn = kFp8LinearTileOutputs[t];
    const uint64_t tiles = static_cast<uint64_t>((rows + bn - 1) / bn) * ((tokens + bm - 1) / bm);
    if (bm <= kTallest * tokens && tiles * 10 >= sms * kFillTenths) return t;
  }
  return kFp8LinearTile32x64;
}

// The portable form's CTA (fp8_mma_kernel): 128 tokens x 128 outputs, 64 gate and 64 up outputs in the
// SwiGLU form, one CTA an SM (its SwiGLU epilogue's tile sizes the shared memory of both).
inline constexpr uint32_t kFp8LinearPortableTokens = 128;
inline constexpr uint32_t kFp8LinearPortableOutputs = 128;

// The portable form's grid for `rows` outputs (of each of gate and up in the SwiGLU form) x `tokens`.
inline Grid fp8_linear_portable_grid(const DeviceRecord &, bool swiglu, uint32_t rows, uint32_t tokens) {
  const uint32_t outputs = swiglu ? kFp8LinearPortableOutputs / 2 : kFp8LinearPortableOutputs;
  Grid g;
  g.x = (rows + outputs - 1) / outputs;
  g.y = (tokens + kFp8LinearPortableTokens - 1) / kFp8LinearPortableTokens;
  return g;
}

// ---- the dense products' FP8 route (image/fp8_gemm.cu) ---------------------------------------------

// The tiles the rule picks among (GitHub #941): tokens (BM) x outputs (BN) a CTA, and the inputs a
// 128-byte stage takes.
inline constexpr uint32_t kFp8GemmTileTokens[3] = {128, 64, 32};  // IGNIS_IMAGE_TILE_128X128, 64X64, 32X64
inline constexpr uint32_t kFp8GemmTileOutputs[3] = {128, 64, 64};
inline constexpr uint32_t kFp8GemmNarrowTokens = 128;  // IGNIS_IMAGE_TILE_128X112_K128
inline constexpr uint32_t kFp8GemmNarrowOutputs = 112;
inline constexpr uint32_t kFp8GemmWideStageInputs = 128;

// The tile a call of `tokens` x `rows` outputs takes on `sms` SMs (ignis_image_gemm_pick_tile, whose
// C signature takes the SM count): #822's rule over 128 x 128, 64 x 64 and 32 x 64; 128 x 128 tiles
// no more than the SMs run a CTA alone on each SM, on 128-byte stages, and on 128 x 112 where its
// tiles are no more than the SMs either.
inline uint32_t fp8_gemm_pick(uint32_t sms, uint32_t tokens, uint32_t rows) {
  constexpr uint64_t kTallest = 2;
  constexpr uint64_t kFillTenths = 6;
  constexpr uint32_t kPicked = IGNIS_IMAGE_TILE_32X64 + 1;
  for (uint32_t t = 0; t + 1 < kPicked; ++t) {
    const uint64_t bm = kFp8GemmTileTokens[t], bn = kFp8GemmTileOutputs[t];
    const uint64_t tiles = (rows + bn - 1) / bn * ((tokens + bm - 1) / bm);
    if (bm <= kTallest * tokens && tiles * 10 >= static_cast<uint64_t>(sms) * kFillTenths) {
      if (t != IGNIS_IMAGE_TILE_128X128 || tiles > sms) return t;
      const uint64_t narrow = (rows + kFp8GemmNarrowOutputs - 1) / kFp8GemmNarrowOutputs *
                              ((tokens + kFp8GemmNarrowTokens - 1) / kFp8GemmNarrowTokens);
      return narrow <= sms ? IGNIS_IMAGE_TILE_128X112_K128 : IGNIS_IMAGE_TILE_128X128_K128;
    }
  }
  return IGNIS_IMAGE_TILE_32X64;
}

// GitHub #957 (spec #954): a long plain product (one weight into BF16 or fp32, at least
// kFp8GemmLongInputs inputs: Qwen4-35B-A3B's five dense prompt products, 2,048 and 4,096) takes the
// default tile, 128 x 256 a CTA, where its grid gives the SMs at least 0.6 CTA each (no taller than
// twice the tokens): its warps' 64 x 64 tiles give each operand byte the most MMAs, and over a long sum
// that sets a busy SM's rate. 128 x 128 on 128-byte stages, one CTA an SM too, takes it from the default
// tile where its grid's last round fills the SMs at least kFp8GemmLongHurdleTenths / 10 as well (a
// grid's fill: its tiles over its rounds x SMs). Else fp8_gemm_pick's. The timed session of 2026-12-11
// (the prompt FP8 test's DENSE rows, the five at 512 to 16,384 rows, the RTX 5090's 170 SMs): on whole
// waves (16,384 rows) the default tile ran each 1.04-1.05 times as fast as 128 x 128 on 128-byte stages;
// where the default tile's waves were 0.75 full and 128 x 128's 0.86 or 0.93 (a ratio of 1.14 or 1.23:
// GDN qkv at 2,048 rows, z at 4,096, out at 8,192) 128 x 128 ran 3-5% faster, beyond the repeats' spread;
// at a ratio of 1.08 (qkv at 4,096, z at 8,192) 3-4% slower; #941's 128 x 128 on two CTAs an SM was 4-8%
// slower than the default tile from 4,096 rows. On a 36-SM card the default tile's waves fill 0.89-0.98
// at those shapes, and it is the rule's pick there.
inline constexpr uint32_t kFp8GemmDefaultTokens = 128;  // IGNIS_IMAGE_TILE_128X256
inline constexpr uint32_t kFp8GemmDefaultOutputs = 256;
inline constexpr uint32_t kFp8GemmLongInputs = IGNIS_IMAGE_GEMM_LONG_INPUTS;
inline constexpr uint64_t kFp8GemmLongHurdleTenths = 11;

// Whether fp8_gemm_pick_long's own rule takes the call (the default tile no taller than twice the
// tokens, its grid at least 0.6 CTA an SM), not fp8_gemm_pick's.
inline bool fp8_gemm_long_takes(uint32_t sms, uint32_t tokens, uint32_t rows) {
  constexpr uint64_t kTallest = 2;
  constexpr uint64_t kFillTenths = 6;
  const uint64_t wide = (rows + kFp8GemmDefaultOutputs - 1) / kFp8GemmDefaultOutputs *
                        ((tokens + kFp8GemmDefaultTokens - 1) / kFp8GemmDefaultTokens);
  return kFp8GemmDefaultTokens <= kTallest * tokens && sms != 0 && wide * 10 >= static_cast<uint64_t>(sms) * kFillTenths;
}

inline uint32_t fp8_gemm_pick_long(uint32_t sms, uint32_t tokens, uint32_t rows) {
  const auto tiles_of = [&](uint64_t bm, uint64_t bn) { return (rows + bn - 1) / bn * ((tokens + bm - 1) / bm); };
  const uint64_t wide = tiles_of(kFp8GemmDefaultTokens, kFp8GemmDefaultOutputs);
  if (!fp8_gemm_long_takes(sms, tokens, rows)) return fp8_gemm_pick(sms, tokens, rows);
  // 128 x 128 on 128-byte stages, 128 x 128's tokens and outputs.
  const uint64_t narrow =
      tiles_of(kFp8GemmTileTokens[IGNIS_IMAGE_TILE_128X128], kFp8GemmTileOutputs[IGNIS_IMAGE_TILE_128X128]);
  const uint64_t wide_rounds = (wide + sms - 1) / sms, narrow_rounds = (narrow + sms - 1) / sms;
  // narrow / (narrow_rounds x sms) >= hurdle x wide / (wide_rounds x sms), cross-multiplied.
  return narrow * wide_rounds * 10 >= kFp8GemmLongHurdleTenths * wide * narrow_rounds ? IGNIS_IMAGE_TILE_128X128_K128
                                                                                     : IGNIS_IMAGE_TILE_128X256;
}

// GitHub #957, round 2: the persistent form (IGNIS_IMAGE_TILE_PERSISTENT and _BALANCED): one CTA an SM
// walks its tiles, 8 warps multiplying and 4 loading A's and B's 64-byte stages into a ring in shared
// memory, as deep as the SM's shared memory holds. A tile is 128 tokens x up to 256 outputs; the
// balanced walk gives each CTA an equal share of the call's 32-output slabs (a token tile's outputs in
// slabs of kFp8PersistentSlabOutputs), cut into tiles of up to 8 slabs.
inline constexpr uint32_t kFp8PersistentTokens = 128;
inline constexpr uint32_t kFp8PersistentOutputs = 256;
inline constexpr uint32_t kFp8PersistentSlabOutputs = 32;
inline constexpr int32_t kFp8PersistentStageBytes = (128 + 256) * 64;     // A's 128 and B's 256 rows of 64 bytes
inline constexpr int32_t kFp8PersistentScaleBytes = 2 * (128 * 4 + 256 * 2);  // two tiles' fp32 and BF16 scales
inline constexpr int32_t kMbarrierBytes = 8;
inline constexpr int32_t kFp8PersistentMaxStages = 8;
// The shared memory CUDA reserves for each CTA on an SM (compute capability 8.0 and up).
inline constexpr int32_t kSmemReservedPerCta = 1024;

// A ring of `stages` stages' shared memory: the stages, each with its full and empty barrier, and two
// tiles' scales with a barrier each.
inline constexpr int32_t fp8_persistent_smem(int32_t stages) {
  return stages * (kFp8PersistentStageBytes + 2 * kMbarrierBytes) + kFp8PersistentScaleBytes + 2 * kMbarrierBytes;
}

// The ring's depth on the card: the most stages (at most kFp8PersistentMaxStages) whose shared memory
// and the CTA's reserved share fit in an SM's; below 2, no persistent form.
inline int32_t fp8_persistent_stages(const DeviceRecord &d) {
  int32_t stages = 0;
  while (stages < kFp8PersistentMaxStages && fp8_persistent_smem(stages + 1) + kSmemReservedPerCta <= d.smem_per_sm) {
    ++stages;
  }
  return stages >= 2 ? stages : 0;
}

struct Fp8PersistentPlan {
  int32_t stages = 0;  // the ring's depth (0: no persistent form on the card)
  int32_t smem = 0;    // its dynamic shared memory
  uint32_t work = 0;   // the call's tiles (in stride) or slabs (balanced)
  uint32_t ctas = 0;   // the grid: a CTA for each of the SMs' `ctas_per_sm`, no more than the work
};

// The persistent form's launch for a call of `tokens` x `rows` outputs, `ctas_per_sm` the kernel's
// occupancy with the ring's shared memory (the runtime's, read at prepare).
inline Fp8PersistentPlan fp8_persistent_plan(const DeviceRecord &d, int32_t ctas_per_sm, uint32_t tokens, uint32_t rows,
                                             bool balanced) {
  Fp8PersistentPlan p;
  p.stages = fp8_persistent_stages(d);
  if (p.stages == 0 || ctas_per_sm <= 0 || d.sms <= 0) return Fp8PersistentPlan{};
  p.smem = fp8_persistent_smem(p.stages);
  const uint64_t m_tiles = (static_cast<uint64_t>(tokens) + kFp8PersistentTokens - 1) / kFp8PersistentTokens;
  const uint32_t outputs = balanced ? kFp8PersistentSlabOutputs : kFp8PersistentOutputs;
  const uint64_t work = m_tiles * ((static_cast<uint64_t>(rows) + outputs - 1) / outputs);
  const uint64_t room = static_cast<uint64_t>(d.sms) * static_cast<uint64_t>(ctas_per_sm);
  p.work = static_cast<uint32_t>(work);
  p.ctas = static_cast<uint32_t>(work < room ? work : room);
  return p;
}

// GitHub #957, round 2: the persistent form walks balanced where a CTA's share of the call's slabs is at
// least kFp8PersistentBalancedShare (two default tiles' 8 slabs), in stride below it. The timed session of
// 2026-12-11 (r2/s2: the five at 512 to 16,384 rows on the RTX 5090's 170 SMs, and on 36 CTAs): balanced
// ran 3-12% faster at shares of 24-96 slabs (GDN qkv at 2,048 rows, z at 4,096, out at 8,192, ...) and level
// at 193, 1-15% slower at 6-12 (out at 2,048 and 4,096, z at 2,048: a share cut at a column's edge into up to
// two partial tiles, each a full tile's A, costs more than its fill gains), and on 36 CTAs (shares of 28
// slabs and up) up to 10% faster at every shape or level with stride (within 0.6%).
inline constexpr uint64_t kFp8PersistentBalancedShare = 16;

// The tile IGNIS_IMAGE_TILE_PICK gives a call of `tokens` x `rows` outputs over `cols` inputs on the
// card: fp8_gemm_pick's (GitHub #957: fp8_gemm_pick_long's for a plain product, `plain`, of at least
// kFp8GemmLongInputs inputs), 128 x 128 where that is a 128-byte-stage tile and `cols` is not a multiple
// of its stage's inputs. GitHub #957, round 2: where the long rule's own rule takes the call, the
// persistent form instead, balanced or in stride as its share says, on a card whose ring holds two stages
// and where the kernel runs (`persistent_ctas_per_sm`, its occupancy, above 0). The timed session of
// 2026-12-11 (r2/s2): the persistent form, on the walk this rule picks, ran each of the five 5-12% faster than
// the long rule's tile at 2,048 and 4,096 rows on the RTX 5090.
inline uint32_t fp8_gemm_tile(const DeviceRecord &d, uint32_t tokens, uint32_t rows, uint32_t cols,
                              bool plain = false, int32_t persistent_ctas_per_sm = 0) {
  const auto sms = static_cast<uint32_t>(d.sms);
  const uint32_t picked =
      plain && cols >= kFp8GemmLongInputs ? fp8_gemm_pick_long(sms, tokens, rows) : fp8_gemm_pick(sms, tokens, rows);
  if (plain && cols >= kFp8GemmLongInputs && fp8_gemm_long_takes(sms, tokens, rows) && persistent_ctas_per_sm > 0 &&
      fp8_persistent_stages(d) > 0) {
    const Fp8PersistentPlan balanced = fp8_persistent_plan(d, persistent_ctas_per_sm, tokens, rows, true);
    // share = work / CTAs >= the hurdle, cross-multiplied.
    return balanced.work >= kFp8PersistentBalancedShare * balanced.ctas ? IGNIS_IMAGE_TILE_PERSISTENT_BALANCED
                                                                        : IGNIS_IMAGE_TILE_PERSISTENT;
  }
  const bool wide_stages = picked == IGNIS_IMAGE_TILE_128X128_K128 || picked == IGNIS_IMAGE_TILE_128X112_K128;
  return wide_stages && cols % kFp8GemmWideStageInputs != 0 ? IGNIS_IMAGE_TILE_128X128 : picked;
}

// ---- the trellis experts' 8-bit prompt route (moe_prefill_w8a8.cu) ---------------------------------

// The MoE set the route is compiled for (moe_set.cuh): its sizes, and whether it prepares each sorted
// row's input once before gate/up (Qwen4-35B-A3B's set, GitHub #940).
struct ExpertsW8a8Set {
  int32_t hidden = 0;
  int32_t intermediate = 0;
  bool prepared = false;
};

struct ExpertsW8a8Plan {
  Grid prepare;             // x 0: no prepare launch
  int32_t prepare_threads = 0;
  Grid gate_up;
  Grid down;
  int32_t threads = 0;      // gate/up's and down's
  // GitHub #959, the prepared set's split kernels (IGNIS_MOE_PREFILL_W8A8_SPLIT): the same grids, a CTA
  // of 8 consumer warps and 2 producer warps; the CTAs an SM the card's shared memory holds of them
  // (0 in the other set, which has no split kernels), and whether they run: only where the card holds
  // the two CTAs an SM their registers allow, since one CTA an SM leaves each CTA's prologue and
  // epilogue with nothing behind them; elsewhere the route runs today's kernels, its same bits.
  int32_t split_threads = 0;
  int32_t split_ctas_per_sm = 0;
  bool split = false;
};

// The split kernels' CTA (moe_prefill_w8a8.cu asserts its own against these): 8 consumer warps that hold
// an item's 64 x 256 accumulators and 2 producer warps, at most 102 registers a thread so that two CTAs
// fill an SM's 65,536 registers, and the shared memory of its input stages, a slot a consumer, the
// producers' staged words, the rows' terms and the slots' barriers.
inline constexpr int32_t kExpertsSplitThreads = 320;
inline constexpr int32_t kExpertsSplitSmemBytes = 41856;
inline constexpr int32_t kExpertsSplitRegisterCtas = 2;    // 65,536 / (320 x 102)
inline constexpr int32_t kSharedReservedPerCta = 1024;    // the runtime's own, a CTA, on 8.x and 12.x

// The launches of a chunk's `rows` sorted rows in `items` items (up to 64 rows of one expert): a CTA an
// item x 128 gate and 128 up outputs, and an item x 256 down outputs; the prepare a warp a row. 256
// threads, two CTAs an SM, in the prepared set; 512 in the other. The prepared set's split kernels take
// the same grids, and the CTAs an SM the card's shared memory holds of their 320-thread CTA, at most the
// two its registers hold; they run where it holds two.
inline ExpertsW8a8Plan experts_w8a8_plan(const DeviceRecord &d, const ExpertsW8a8Set &set, int32_t rows,
                                         uint32_t items) {
  const uint32_t gate_up_blocks = static_cast<uint32_t>(set.intermediate / 128);
  const uint32_t down_blocks = static_cast<uint32_t>(set.hidden / 256);
  ExpertsW8a8Plan p;
  if (set.prepared) {
    constexpr int32_t kPrepareThreads = 256;
    p.prepare.x = static_cast<uint32_t>((rows + kPrepareThreads / 32 - 1) / (kPrepareThreads / 32));
    p.prepare_threads = kPrepareThreads;
    p.gate_up = Grid{gate_up_blocks, items, 1};
    p.threads = 256;
    p.split_threads = kExpertsSplitThreads;
    const int32_t by_shared = d.smem_per_sm / (kExpertsSplitSmemBytes + kSharedReservedPerCta);
    p.split_ctas_per_sm = by_shared < kExpertsSplitRegisterCtas ? by_shared : kExpertsSplitRegisterCtas;
    p.split = p.split_ctas_per_sm == kExpertsSplitRegisterCtas;
  } else {
    p.prepare.x = 0;
    p.gate_up = Grid{items, gate_up_blocks, 1};
    p.threads = 512;
  }
  p.down = Grid{items, down_blocks, 1};
  return p;
}

// ---- the QSA sparse attend's prompt forms (flash_next/qsa_sparse.cu) -------------------------------

// The forms, as sparse::PromptForm numbers them.
enum class SparsePromptForm : int32_t { PerRow = 0, Dense = 1, Union = 2, Rows = 3 };

// The Rows form's ring (GitHub #949): chunks of kSparseRowsChunkKeys keys, each key's K and V rows of one KV
// head (kSparseRowsSlotBytes), beside its barriers, masks and merge window (kSparseRowsMetaBytes; the kernel
// asserts its own against these). As many chunks as an SM's shared memory holds beside them, at most
// kSparseRowsRingMax: one CTA an SM.
inline constexpr int32_t kSparseRowsChunkKeys = 16;
inline constexpr int32_t kSparseRowsSlotBytes = 1024;
inline constexpr int32_t kSparseRowsMetaBytes = 3072;
inline constexpr int32_t kSparseRowsRingMax = 8;
// The fewest chunks the form runs on: fewer and a row's sixteen keys run short too often to pay (GitHub #949's
// reading: 4-7% short steps at 6 chunks of 16 keys).
inline constexpr int32_t kSparseRowsRingMin = 4;
// The parts of a tail unit's 256 output dimensions at most: 16 tiles of 16.
inline constexpr int32_t kSparseRowsTailPartsMax = 16;
// The chunks of the ring a row's warp leaves to the producer to fill ahead (GitHub #949): a warp holds at most the
// rest, and runs its entries short past them.
inline constexpr int32_t kSparseRowsAhead = 3;

inline int32_t sparse_rows_ring(const DeviceRecord &d) {
  const int32_t room = (d.smem_per_sm - kSharedReservedPerCta - kSparseRowsMetaBytes) /
                       (kSparseRowsChunkKeys * kSparseRowsSlotBytes);
  return room < kSparseRowsRingMax ? (room > 0 ? room : 0) : kSparseRowsRingMax;
}
inline int32_t sparse_rows_smem(int32_t ring) {
  return ring * kSparseRowsChunkKeys * kSparseRowsSlotBytes + kSparseRowsMetaBytes;
}

struct SparsePromptPlan {
  Grid grid;
  int32_t group_rows = 1;  // the neighbouring rows a CTA attends together
  // The Rows form: its ring's chunks; the CTAs of a whole unit (a group on a KV head) each, then the parts of
  // the 256 output dimensions each of the units left takes, a CTA a part.
  int32_t ring = 0;
  int32_t hold = 0;
  int32_t whole = 0;
  int32_t tail_parts = 1;
};

// The grid of a prompt call of `rows` rows over `kv_heads` KV heads: the per-row form a CTA a row and
// KV head; Dense eight rows a CTA, counted from the call's first position rounded down to even, so one
// group more than the rows need where it is odd, and the grid depends on the row count alone; the Union
// form (GitHub #949) `union_rows` rows a CTA, from a multiple of them, one group more than the rows need
// (sparse_union_rows's size, or one a switch names). The Rows form as many units (a group on a KV head), a CTA an
// SM: the units that fill whole waves of the card's SMs a CTA each, and the units left, a last wave that would hold
// fewer than the SMs, split each into `tail_parts` CTAs, each its part of the output dimensions (every key gathered
// and scored by each, its part of the products alone): the largest power of two of at most
// kSparseRowsTailPartsMax parts whose CTAs the SMs hold in one wave. The parts move no bit (qsa_sparse.cu).
inline SparsePromptPlan sparse_prompt_plan(const DeviceRecord &d, SparsePromptForm form, int32_t kv_heads,
                                           int32_t rows, int32_t union_rows = 0) {
  SparsePromptPlan p;
  const auto heads = static_cast<uint32_t>(kv_heads);
  switch (form) {
  case SparsePromptForm::Rows: {
    p.group_rows = union_rows;
    p.ring = sparse_rows_ring(d);
    p.hold = p.ring > kSparseRowsAhead ? p.ring - kSparseRowsAhead : 1;
    const int32_t units = kv_heads * ((rows + union_rows - 1) / union_rows + 1);
    const int32_t slots = d.sms > 0 ? d.sms : 1;
    const int32_t left = units % slots;
    p.whole = units - left;
    p.tail_parts = 1;
    while (left > 0 && 2 * p.tail_parts <= kSparseRowsTailPartsMax && 2 * p.tail_parts * left <= slots) p.tail_parts *= 2;
    p.grid = Grid{static_cast<uint32_t>(p.whole + left * p.tail_parts), 1, 1};
    break;
  }
  case SparsePromptForm::Union:
    p.group_rows = union_rows;
    p.grid = Grid{heads, static_cast<uint32_t>((rows + union_rows - 1) / union_rows + 1), 1};
    break;
  case SparsePromptForm::Dense:
    p.group_rows = 8;
    p.grid = Grid{heads, static_cast<uint32_t>((rows + 1 + p.group_rows - 1) / p.group_rows), 1};
    break;
  default:
    p.group_rows = 1;
    p.grid = Grid{1, heads, static_cast<uint32_t>(rows)};
    break;
  }
  return p;
}

// What the group size of the forms that gather a group's keys once is chosen from (GitHub #949), per SM and clock
// on compute capability 12, the architecture's and not one card's, each measured on the RTX 5090 on the selection
// lists of a prompt of the bench's bank (#949's timed readings and Nsight Compute sessions):
//   kUnionMmaFlops      the BF16 MMA with an fp32 accumulator (kernel/src/full_rate.h);
//   kUnionTensorShare   the share of it each form's kernel runs at: one row (n = 1), the pair walk (2), the Rows
//                       form of 4 and of 8 rows (the tensor pipe's active share; the Rows form's 27% on 16,384 rows
//                       ending at 65,536, #949 round 2's best version, taken for both its sizes);
//   kUnionL2Bytes       the gathers' bytes where the L2 serves them (the one-row form at 92% of the L2's peak, 69.4
//                       GB in 13.59 ms on 170 SMs at Nsight Compute's 2.01 GHz);
//   kUnionDramBytes     the DRAM's bandwidth an SM (the cards of a generation carry about the same: the RTX 5090's
//                       1,792 GB/s on 170 SMs, the RTX 5060 Ti's 448 GB/s on 36);
//   kUnionMissShare     the share of the gathered bytes the DRAM serves on an L2 of kUnionMissL2Bytes (0.86 GB of
//                       50-69 GB on the RTX 5090's 96 MiB), taken to grow as the L2 shrinks;
//   kUnionSizes         the union of the lists of a group of 2, 4 and 8 neighbouring rows, in rows' lists, at
//                       65,536 tokens (the mean of the ten attention layers);
//   kRowsMmaRows        the MMA rows the Rows form issues a listed key: its steps of sixteen keys run short where a
//                       row's keys sit too far apart in the ring (1.03-1.07 at 6 chunks on the bank's lists).
inline constexpr double kUnionMmaFlops = 500.0;
inline constexpr double kUnionTensorShare[4] = {0.47, 0.43, 0.27, 0.27};
inline constexpr double kUnionL2Bytes = 14.9;
inline constexpr double kUnionDramBytes = 4.4;
inline constexpr double kUnionMissShare = 0.015;
inline constexpr double kUnionMissL2Bytes = 96.0 * 1024 * 1024;
inline constexpr double kUnionSizes[4] = {1.0, 1.41, 1.94, 2.68};
inline constexpr double kRowsMmaRows = 1.05;

// The rows a load's listed prompt calls attend together on the card (GitHub #949): of 1 (one row at a time, the
// PerRow form), 2 (the pair walk, the Union form) and 4 and 8 (the Rows form, where the card's shared memory holds
// kSparseRowsRingMin chunks), the size whose key of a row's list costs least, a key costing the larger of the MMA
// its form issues and the bytes it gathers, each at its rate. One row alone issues 16 MMA rows for its 8 query
// heads (2 x 8 x 1,024 FLOP a key), the pairs their union's keys for both rows, the Rows form each row's own keys
// (kRowsMmaRows); a group of n gathers U(n) / n of a row's 1 KiB a key, at the L2's rate, or the DRAM's over the
// share it serves where that is lower. On the RTX 5090 and a 36-SM card of 32 MiB the gathers run at the L2's rate
// and the pairs cost least: 2 (the Rows form gathers the fewest bytes but ran its MMA at 27%: GitHub #949's no-go
// there); only an L2 that leaves most of the gathers to the DRAM makes the Rows form's fewer bytes pay. 1 below
// compute capability 12.0 (the full-rate rule: the forms' MMA accumulates in fp32).
inline int32_t sparse_union_rows(const DeviceRecord &d) {
  if (d.major < 12) return 1;
  const double miss = kUnionMissShare * kUnionMissL2Bytes / static_cast<double>(d.l2_bytes);
  const double rate = miss * kUnionL2Bytes > kUnionDramBytes ? kUnionDramBytes / miss : kUnionL2Bytes;
  const bool rows_form = sparse_rows_ring(d) >= kSparseRowsRingMin;
  int32_t best = 0;
  double least = 0.0;
  for (int32_t i = 0; i < 4; ++i) {
    const int32_t rows = 1 << i;
    if (rows > 2 && !rows_form) break;
    const double issued = rows == 1 ? 2.0 : rows == 2 ? kUnionSizes[i] : kRowsMmaRows;
    const double mma = issued * 8.0 * 1024.0 / (kUnionMmaFlops * kUnionTensorShare[i]);
    const double gathers = kUnionSizes[i] * 1024.0 / (rows * rate);
    const double cost = mma > gathers ? mma : gathers;
    if (best == 0 || cost < least) {
      best = rows;
      least = cost;
    }
  }
  return best;
}

// ---- the hyper-connection mixes' 8-bit prompt products (flash_next/hc_prompt8_int8.cu) -------------

// The down product's tile (64 rows x 64 outputs) and its K's fixed sub-segments, the up product's tile
// rows and the hidden columns of its whole tile (four streams each), and the up CTAs an SM's shared
// memory holds; hc_prompt8_kernel.cuh asserts its own against them (GitHub #958).
inline constexpr int32_t kHc8DownRows = 64;
inline constexpr int32_t kHc8DownOutputs = 64;
inline constexpr int32_t kHc8Segments = 8;
inline constexpr int32_t kHc8UpRows = 64;
inline constexpr int32_t kHc8UpColumns = 32;
inline constexpr int32_t kHc8UpCtasPerSm = 2;

// The down product's split for a call of `rows` rows: the fewest CTAs a tile, a power of two up to the
// sub-segments, whose grid gives every SM a CTA.
inline int32_t hc8_down_split(const DeviceRecord &d, int32_t rows, int32_t rank) {
  const int32_t tiles = (rank / kHc8DownOutputs) * ((rows + kHc8DownRows - 1) / kHc8DownRows);
  int32_t split = 1;
  while (split < kHc8Segments && tiles * split < d.sms) split *= 2;
  return split;
}

// The up product's CTAs a 64-row tile: as many as fill the card's resident slots (two CTAs an SM), at
// most hidden / 32, each a contiguous run of the tile's hidden / 16 half tiles (GitHub #958).
inline int32_t hc8_up_groups(const DeviceRecord &d, int32_t rows, int32_t hidden) {
  const int32_t columns = hidden / kHc8UpColumns;
  const int32_t row_tiles = (rows + kHc8UpRows - 1) / kHc8UpRows;
  const int32_t slots = kHc8UpCtasPerSm * (d.sms > 1 ? d.sms : 1) / row_tiles;
  return slots < 1 ? 1 : slots < columns ? slots : columns;
}

// ---- the hyper-connection mixes' prompt norm (flash_next/hc.cu's hc_row_norm_loop) ----------------

// The loop's CTA: this many groups of 256 threads, each reducing one row at a time; its shared memory
// holds block_inject and a copy of each group's row (98,304 bytes at Qwen4-35B-A3B's hidden), so one
// CTA an SM on a card of 100 KB an SM (GitHub #958).
inline constexpr int32_t kHcRowLoopGroups = 2;

struct HcRowLoopPlan {
  uint32_t ctas = 0;  // 0: the loop does not run (the kernel does not fit the card): hc_row_norm's CTA a row
  int32_t ahead = 0;  // how a group's next row comes in (hc.cu's LoopAhead): 0 at its top, 1 into registers
                      // before this row's reductions, 2 its residual into the row copy by cp.async
};

// The loop's plan for a wave of `rows` rows, with an inject (or a combine) `pending` or not: as many CTAs as
// the card holds at once (`ctas_per_sm`, the kernel's occupancy the runtime reports, 0 where its shared
// memory does not fit), no more than the rows' groups. A row's residual copied ahead (2) with nothing
// pending, its loads at its top (0) with something pending. One row ahead a group is 16 KiB of residual in
// flight, past the ~10 KB an SM's share of DRAM bandwidth times its latency asks on the RTX 5090 (10.5 GB/s
// an SM) and a 36-SM card at 448 GB/s (12.4 GB/s an SM) alike; with something pending the row's other operands
// must come ahead into registers, which the reductions' latency is hidden with: #958's timed session (RTX
// 5090), against the loads at the top, had the copy 1-9% faster on a plain mix and 1-5% slower after an
// inject or a combine, the registers ahead (1) slower on every 8-bit form.
inline HcRowLoopPlan hc_row_loop_plan(const DeviceRecord &d, int32_t ctas_per_sm, int32_t rows, bool pending) {
  HcRowLoopPlan p;
  if (ctas_per_sm <= 0 || rows <= 0) return p;
  const int64_t room = static_cast<int64_t>(d.sms > 1 ? d.sms : 1) * ctas_per_sm;
  const int64_t need = (static_cast<int64_t>(rows) + kHcRowLoopGroups - 1) / kHcRowLoopGroups;
  p.ctas = static_cast<uint32_t>(need < room ? need : room);
  p.ahead = pending ? 0 : 2;
  return p;
}

}  // namespace ignis::launch_plan

#endif  // IGNIS_LAUNCH_PLAN_H
