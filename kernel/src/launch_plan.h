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
// the QSA indexer's wave, its score's tile and its score's grid, which #950 changed.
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

// The grid of a kernel whose CTAs draw their work from one counter until it is done, as many as the card
// runs at once: `ctas_per_sm` (the kernel's occupancy, which the runtime reports) on every SM. 0, no
// launch, where the kernel has no image for the card or the card did not say.
inline constexpr int32_t drawn_work_ctas(const DeviceRecord &d, int32_t ctas_per_sm) {
  return d.sms > 0 && ctas_per_sm > 0 ? d.sms * ctas_per_sm : 0;
}

// Whether a launch of `ctas` CTAs puts the card to work: at least 0.6 CTA an SM, the share that picked the
// fastest tile of each dense FP8 call of #822's sweep. Below it a launch of more CTAs takes about as long.
inline bool fills_card(const DeviceRecord &d, uint64_t ctas) {
  return ctas * 10 >= static_cast<uint64_t>(d.sms) * 6;
}

// ---- the QSA indexer (flash_next/indexer.cu) -------------------------------------------------------

// The prompt score's tiles on the tensor cores (GitHub #950, round 2): a CTA's rows, the key blocks of each
// of its stages, the blocks a warp multiplies (16 rows a warp, the four heads), and whether its stages
// overlap (a stage's products issue with the stage before's epilogue between them, one barrier a stage).
// The kernel's source asserts its forms against this table.
struct IndexerScoreTile {
  int32_t rows, blocks, warp_blocks;
  bool overlap;
};
inline constexpr int32_t kIndexerScoreTile64x32 = 0;            // #931's: 8 warps
inline constexpr int32_t kIndexerScoreTile64x64 = 1;            // 16 warps
inline constexpr int32_t kIndexerScoreTile32x32 = 2;            // 8 warps of 16 x 8, two CTAs an SM where they fit
inline constexpr int32_t kIndexerScoreTile64x32Overlapped = 3;  // #931's tile, its stages overlapped
inline constexpr int32_t kIndexerScoreTiles = 4;
inline constexpr IndexerScoreTile kIndexerScoreTile[kIndexerScoreTiles] = {
    {64, 32, 16, false}, {64, 64, 16, false}, {32, 32, 8, false}, {64, 32, 16, true}};

// A wave's rows are a multiple of this: the tiles' rows.
inline constexpr int32_t kIndexerScoreRows = 64;

// The rows of the wave the load's scratch holds (select_scratch_bytes): one wave's queries and scores at
// the load's bound, #931's 256 rows, kept so that the VRAM plan does not move (GitHub #950).
inline constexpr int32_t kIndexerScratchWaveRows = 256;

// A wave row's queries: four heads of 128 BF16 values.
inline constexpr int64_t kIndexerQueryBytes = 4 * 128 * 2;

// GitHub #950: the share of the card's L2, in eighths, that a wave fills. On the RTX 5090 at ~254,000 tokens
// #950's sweep found the select's knee between 320 rows (81 MB of scores, 97 MB with the keys) and 384 (98 MB
// of scores): 7/8 with a power of two takes 256 rows there, and 1,024 at 65,536 tokens, the sweep's best.
// Round 2 timed twice the share against it, three starts: the same at 65,536 tokens, 2.5% slower at ~254,000.
// A property of the card's cache, not a margin a user would trade: a launch-plan constant.
inline constexpr int64_t kIndexerWaveL2Eighths = 7;

// The rows of a wave (GitHub #950): select() prepares, scores and selects a lane's `rows` rows, whose
// blocks number at most `blocks` and whose selections hold `width` tokens, in waves of this many, so that
// the select reads from L2 the scores the score just wrote. The largest power of two times one score
// tile whose footprint -- a row's scores (4 bytes a block), queries and selection (4 bytes a token), and
// the lane's block keys (256 bytes a block) -- fits kIndexerWaveL2Eighths of the L2; where none does, one tile
// if the whole L2 holds it, else the scratch's kIndexerScratchWaveRows: past the L2 a short wave reads its
// scores from DRAM as a long one does, and only adds launches (GitHub #954: an RTX 3090's 6 MiB from ~45,000
// tokens). Never more than the rows, nor than `room` bytes of scratch hold of a wave's queries and scores
// (each buffer 256-byte aligned). A power of two, so that a read changes its waves a chunk (and with them
// its prompt graph's nodes) a few times at most. The score puts every SM to work at any wave: its grid spreads a
// row tile's stages over the card (indexer_score_grid).
inline int32_t indexer_wave_rows(const DeviceRecord &d, int32_t rows, int32_t blocks, int32_t width, int64_t room) {
  const auto aligned = [](int64_t bytes) { return (bytes + 255) / 256 * 256; };
  const auto bytes = [&](int64_t w) {
    return aligned(w * kIndexerQueryBytes) + aligned(w * 4 * static_cast<int64_t>(blocks));
  };
  const int64_t per_row = 4 * static_cast<int64_t>(blocks) + kIndexerQueryBytes + 4 * static_cast<int64_t>(width);
  const int64_t keys = 256 * static_cast<int64_t>(blocks);
  const int64_t budget = d.l2_bytes * kIndexerWaveL2Eighths / 8 - keys;
  int32_t wave = kIndexerScoreRows * per_row + keys <= d.l2_bytes ? kIndexerScoreRows : kIndexerScratchWaveRows;
  while (wave < rows && 2 * wave * per_row <= budget && bytes(2 * wave < rows ? 2 * wave : rows) <= room) {
    wave *= 2;
  }
  if (wave > rows) wave = rows;
  while (wave > 1 && bytes(wave) > room) wave /= 2;
  return wave;
}

// A tile's threads (a warp per 16 rows and warp_blocks blocks) and its dynamic shared memory: its rows'
// queries and two stages of block keys (256 bytes a block).
inline constexpr int32_t indexer_score_threads(const IndexerScoreTile &t) {
  return t.rows / 16 * (t.blocks / t.warp_blocks) * 32;
}
inline constexpr int32_t indexer_score_smem(const IndexerScoreTile &t) {
  return t.rows * static_cast<int32_t>(kIndexerQueryBytes) + 2 * t.blocks * 256;
}

// The shared memory the runtime keeps a CTA on compute capability 8.0 and later.
inline constexpr int64_t kCtaReservedSmem = 1024;

// The prompt score's tile on this card (GitHub #950, round 2): an overlapped one where the SM's shared
// memory holds its CTA, else the one with the most warps an SM -- its warps times the CTAs the SM's
// shared memory holds -- and of those the one with more rows (each key stage read once for more rows).
// GitHub #950 on the RTX 5090 at ~254,000 tokens: the overlapped 64 x 32 tile 3.4% faster than #931's, 16
// warps an SM (64 x 64) no faster than 8, the 32-row tile 10% slower; the tensor pipe takes the score's MMA
// stream at 99% of its peak with no barrier and no epilogue, so warps are not what the score lacks. On 100
// KiB an SM (sm_86, sm_89, sm_120) the overlapped 64 x 32 tile; with no tile fitting, the first.
inline int32_t indexer_score_tile(const DeviceRecord &d) {
  int32_t best = 0;
  int64_t best_warps = -1;
  bool best_overlap = false;
  for (int32_t t = 0; t < kIndexerScoreTiles; ++t) {
    const IndexerScoreTile &tile = kIndexerScoreTile[t];
    const int64_t ctas = static_cast<int64_t>(d.smem_per_sm) / (indexer_score_smem(tile) + kCtaReservedSmem);
    const int64_t warps = ctas * (indexer_score_threads(tile) / 32);
    const bool overlap = tile.overlap && ctas > 0;
    if ((overlap && !best_overlap) ||
        (overlap == best_overlap &&
         (warps > best_warps || (warps == best_warps && tile.rows > kIndexerScoreTile[best].rows)))) {
      best = t;
      best_warps = warps;
      best_overlap = overlap;
    }
  }
  return best;
}

struct IndexerScoreGrid {
  uint32_t x = 1, y = 1;  // stage groups x row tiles
  int32_t span = 1;       // the stages each CTA walks
};

// The prompt score's grid for `rows` rows whose blocks are bounded by `bound_blocks`, in `tile`: one wave
// of CTAs on the card, `ctas_per_sm` of them an SM (the kernel's occupancy, which the runtime reports),
// each walking `span` consecutive stages of its row tile. Each row tile takes floor(SMs x CTAs an SM / row
// tiles) CTAs, one at least (GitHub #950: #931's span, ceil(stages x row tiles / that room), could split
// a tile into one CTA more: 172 CTAs on 170 SMs at ~254,000 tokens, a second wave of two).
inline IndexerScoreGrid indexer_score_grid(const DeviceRecord &d, int32_t ctas_per_sm, const IndexerScoreTile &tile,
                                           int32_t rows, int32_t bound_blocks) {
  const int32_t stages_raw = (bound_blocks + tile.blocks - 1) / tile.blocks;
  const int32_t stages = stages_raw > 1 ? stages_raw : 1;
  const int32_t row_tiles = (rows + tile.rows - 1) / tile.rows;
  const int64_t room = static_cast<int64_t>(d.sms) * ctas_per_sm;
  const int64_t parts = room / row_tiles > 1 ? room / row_tiles : 1;
  IndexerScoreGrid g;
  g.span = static_cast<int32_t>((stages + parts - 1) / parts);
  g.x = static_cast<uint32_t>((stages + g.span - 1) / g.span);
  g.y = static_cast<uint32_t>(row_tiles);
  return g;
}

// ---- the paired GEMVs (fp8_linear.cu's sized form, f6_linear.cu) ------------------------------------

// The warps a CTA of the paired GEMVs holds at most, each two rows of the call's matrices; the kernels assert
// their own against it.
inline constexpr int32_t kPairedGemvWarps = 2;

// The warps a CTA of a paired GEMV of `warps` warps holds (GitHub #874): two where that leaves no SM idle,
// else one, so a call of 512 or 640 rows (the shared expert's gate and up, the indexer's projection) runs on
// 256 or 320 CTAs rather than 128 or 160 on a card of more SMs than that. A card that did not say its SMs
// (0) takes two.
inline int32_t paired_gemv_warps_per_cta(const DeviceRecord &d, int32_t warps) {
  return (warps + kPairedGemvWarps - 1) / kPairedGemvWarps >= d.sms ? kPairedGemvWarps : 1;
}

// fp8_linear.cu's sized form (GitHub #980): the tokens each warp sums and the grid of a call of `pairs` warps'
// rows of `cols` columns x `tokens`. From kSplitGemvTokens tokens a pair of rows takes two warps of half the tokens each
// (rounded up), kSplitGemvWarps warps a CTA, where the call holds at most kSplitGemvPairsPerSm pairs an SM: one
// warp's multiply-adds run one after another, and a call of few warps an SM waited for them. Past that bound
// (the head: 730 pairs an SM on an RTX 5090, slower split, where the next largest call, 36, gains) the warps in flight
// already fill the SMs. A card that did not say its SMs does not split. Two calls were slower split, pass after
// pass, and keep one warp a pair: Qwen4-35B-A3B's shared down at 7 tokens and Flash-Next's q|k|v at 5.
inline constexpr int32_t kSplitGemvTokens = 4;
inline constexpr int32_t kSplitGemvWarps = 4;
inline constexpr int32_t kSplitGemvPairsPerSm = 64;
struct PairedGemvShape {
  int32_t warp_tokens = 0, warps_per_cta = 0, ctas = 0;
};
inline PairedGemvShape paired_gemv_shape(const DeviceRecord &d, int32_t pairs, int32_t cols, int32_t tokens) {
  const bool slower = (cols == 512 && pairs == 1024 && tokens == 7) || (cols == 2560 && pairs == 6656 && tokens == 5);
  const bool split =
      !slower && tokens >= kSplitGemvTokens &&
      static_cast<int64_t>(pairs) <= static_cast<int64_t>(d.sms) * kSplitGemvPairsPerSm;
  PairedGemvShape g;
  g.warp_tokens = split ? (tokens + 1) / 2 : tokens;
  g.warps_per_cta = split ? kSplitGemvWarps : paired_gemv_warps_per_cta(d, pairs);
  g.ctas = ((split ? 2 * pairs : pairs) + g.warps_per_cta - 1) / g.warps_per_cta;
  return g;
}

// ---- the verify route (fp8_linear_verify.cu, GitHub #983) --------------------------------------------

// The grid of a call of `rows` output rows (a SwiGLU's gate rows) x `tokens`, whose warps each take
// `warp_rows` rows and kVerifyWarpTokens tokens (the last ones' past the call read and not written): four warps
// a CTA, or two, or one where more would leave an SM without a CTA. A card that did not say its SMs takes four.
inline constexpr int32_t kVerifyWarpTokens = 16;
inline constexpr int32_t kVerifyWarpsPerCta = 4;
struct VerifyShape {
  int32_t token_groups = 0, warps_per_cta = 0, ctas = 0;
};
inline VerifyShape verify_shape(const DeviceRecord &d, int32_t rows, int32_t warp_rows, int32_t tokens) {
  VerifyShape g;
  g.token_groups = (tokens + kVerifyWarpTokens - 1) / kVerifyWarpTokens;
  const int32_t warps = rows / warp_rows * g.token_groups;
  g.warps_per_cta = kVerifyWarpsPerCta;
  while (g.warps_per_cta > 1 && warps < g.warps_per_cta * static_cast<int32_t>(d.sms)) g.warps_per_cta /= 2;
  g.ctas = (warps + g.warps_per_cta - 1) / g.warps_per_cta;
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
  for (int32_t t = 0; t < kFp8LinearTiles - 1; ++t) {
    const uint32_t bm = kFp8LinearTileTokens[t], bn = kFp8LinearTileOutputs[t];
    const uint64_t tiles = static_cast<uint64_t>((rows + bn - 1) / bn) * ((tokens + bm - 1) / bm);
    if (bm <= kTallest * tokens && fills_card(d, tiles)) return t;
  }
  return kFp8LinearTile32x64;
}

// The portable form's CTA (fp8_mma_kernel) on its widest tile: 128 tokens x 128 outputs, 64 gate and 64 up
// outputs in the SwiGLU form, one CTA an SM (its SwiGLU epilogue's tile sizes the shared memory of both).
inline constexpr uint32_t kFp8LinearPortableTokens = 128;
inline constexpr uint32_t kFp8LinearPortableOutputs = 128;

// GitHub #971: the portable form's tile, of the tiled form's three (the same chain for every output on each,
// so the same bits). Below compute capability 12.0, where the portable form runs every call past the GEMV
// route, a single product takes the largest tile no taller than twice the call's tokens whose grid gives
// every SM a CTA, else the smallest: the hyper-connection mix's down product, 256 outputs over a wave of 1,024
// rows, ran 16 CTAs of 128 x 128 on an RTX 3090's 82 SMs. On a rented RTX 3090 (2026-12-15, a 16,395-token read
// traced) that product's 1,296 launches took 861 ms on 128 x 128 and 680 on 32 x 64, and the read's first token
// came 3.3% sooner, the same text: a small tile widens each weight for fewer tokens and loads more a product
// for the work it does, and the card's 6 MiB of L2 do not hold a wave's input. #971's probe had timed the
// product's 81 calls on the RTX 5090 with all but 82 or 34 of its SMs held, its 96 MiB of L2 whole: 82 SMs,
// 1,024 rows 19.8 ms on 128 x 128, 7.4 on 64 x 64, 6.2 on 32 x 64 (512 rows 7.1 and 4.7); 34 SMs, 1,024 rows 9.3
// on 64 x 64 and 9.9 on 32 x 64, 512 rows 7.8 and 7.2: this rule's pick each time, where the tiled form's
// (fp8_linear_tile, 0.6 CTA an SM) took 64 x 64 at 82 SMs, and three times the gain the RTX 3090 then showed.
// There too, where 128 x 128 falls just short of a CTA an SM the rule's 64 x 64 is the slower by 4-6% (82 SMs,
// 2,048 outputs by 600 tokens, 80 tiles: 68.8 us a call against 71.7; 1,152 by 1,024, 72 tiles: 66.7 against
// 70.9), and where its last wave is short the faster though the rule keeps 128 x 128 (2,048 by 1,300 tokens,
// 176 tiles: 183.2 us against 127.2): a prompt chunk's tail, left as it is until a card of that capability has
// timed them. From 12.0 the tiled form takes those calls and the portable form, the references' and the route of
// IGNIS_SM120A_ROUTES=0, keeps 128 x 128; so does the SwiGLU form everywhere, its epilogue meeting gate and up
// in the 128 x 128 tile's shared memory.
inline int32_t fp8_linear_portable_tile(const DeviceRecord &d, bool swiglu, uint32_t rows, uint32_t tokens) {
  if (swiglu || d.major >= 12) return kFp8LinearTile128x128;
  constexpr uint32_t kTallest = 2;
  for (int32_t t = 0; t < kFp8LinearTiles - 1; ++t) {
    const uint32_t bm = kFp8LinearTileTokens[t], bn = kFp8LinearTileOutputs[t];
    const uint64_t tiles = static_cast<uint64_t>((rows + bn - 1) / bn) * ((tokens + bm - 1) / bm);
    if (bm <= kTallest * tokens && tiles >= static_cast<uint64_t>(d.sms)) return t;
  }
  return kFp8LinearTile32x64;
}

// The portable form's grid on `tile` for `rows` outputs (of each of gate and up in the SwiGLU form) x `tokens`.
inline Grid fp8_linear_portable_tile_grid(int32_t tile, bool swiglu, uint32_t rows, uint32_t tokens) {
  const uint32_t outputs = swiglu ? kFp8LinearTileOutputs[tile] / 2 : kFp8LinearTileOutputs[tile];
  const uint32_t bm = kFp8LinearTileTokens[tile];
  Grid g;
  g.x = (rows + outputs - 1) / outputs;
  g.y = (tokens + bm - 1) / bm;
  return g;
}

// The portable form's grid for a call, on the tile its plan picks (fp8_linear_portable_tile).
inline Grid fp8_linear_portable_grid(const DeviceRecord &d, bool swiglu, uint32_t rows, uint32_t tokens) {
  return fp8_linear_portable_tile_grid(fp8_linear_portable_tile(d, swiglu, rows, tokens), swiglu, rows, tokens);
}

// GitHub #956: the tiled form's equal-share form: the 128 x 128 tile's warps and stages on a grid of
// resident CTAs. Its unit of work is 16 tokens (one m16 group) by a column tile of 128 B rows (128
// outputs, or a SwiGLU's 64 gate and 64 up rows); a pass is up to a tile's 8 groups of one column
// tile over every stage of the inputs, the tile's own loop.
inline constexpr uint32_t kFp8SharesGroupTokens = 16;
inline constexpr uint32_t kFp8SharesTileRows = 128;
inline constexpr uint32_t kFp8SharesPassGroups = 8;
inline constexpr uint32_t kFp8SharesStageInputs = 32;  // the inputs a stage of the K loop takes

// The form's layout below is one code on the host (its plan, the CPU test) and in its kernel.
#if defined(__CUDACC__)
#define IGNIS_PLAN_HD __host__ __device__
#else
#define IGNIS_PLAN_HD
#endif

// How a call's units are ordered and shared over its CTAs. The order: band by band (a band:
// `band` consecutive groups of tokens, a multiple of 8 or every group, the last band `last` of
// them), within a band column tile by column tile, each column tile's groups in whole passes of 8
// (the last band's in as many as it holds: `passes` whole passes in all); then, column tile by
// column tile, the last band's groups past its whole passes (fewer than 8). A segment is a column
// tile's whole passes in one band, or its groups after them: the units one pass may take. CTA c <
// `full` takes the whole pass [8 c, 8 c + 8). The `shares` CTAs after them share the `rest` units
// left, which begin in segment `rest_first` (perhaps inside it) and span `rest_segments`. Where those
// segments are no more than the CTAs, each takes one CTA and its part of the others in proportion to
// its units (the CTAs before the rest's segment i: i + floor(the rest's units before it x (shares -
// rest_segments) / rest)), its units split evenly over them: no share holds units of two segments,
// so a share is one pass, never two at a pass's cost each. Where the segments are more (a narrow call
// on a small card), each CTA takes whole consecutive segments, as evenly as they come. Every count is
// under 2^31 and rest x shares under 2^32 (the plan gives no CTA otherwise), so 32-bit sums hold.
struct Fp8SharesLayout {
  uint32_t tiles = 0, groups = 0;              // column tiles; groups of tokens
  uint32_t band = 0, bands = 0, last = 0;      // groups a band; bands; the last band's groups
  uint32_t passes = 0;                         // whole passes
  uint32_t full = 0, shares = 0;               // CTAs that take a whole pass; CTAs that share the rest
  uint32_t rest = 0, rest_first = 0, rest_segments = 0;
};

// The segments of whole passes: a column tile's in each band that holds one.
IGNIS_PLAN_HD inline uint32_t fp8_shares_pass_segments(const Fp8SharesLayout &l) {
  return l.tiles * (l.bands - 1) + (l.last >= kFp8SharesPassGroups ? l.tiles : 0);
}

// Every segment: then a column tile's groups past the last band's whole passes, where it has any.
IGNIS_PLAN_HD inline uint32_t fp8_shares_segments(const Fp8SharesLayout &l) {
  return fp8_shares_pass_segments(l) + (l.last % kFp8SharesPassGroups != 0 ? l.tiles : 0);
}

// The first unit of segment g; the call's unit count for g = fp8_shares_segments.
IGNIS_PLAN_HD inline uint32_t fp8_shares_segment_start(const Fp8SharesLayout &l, uint32_t g) {
  const uint32_t whole = fp8_shares_pass_segments(l);
  if (g >= whole) return kFp8SharesPassGroups * l.passes + (g - whole) * (l.last % kFp8SharesPassGroups);
  const uint32_t b = g / l.tiles, t = g - b * l.tiles;
  const uint32_t height = b + 1 < l.bands ? l.band : l.last / kFp8SharesPassGroups * kFp8SharesPassGroups;
  return b * l.tiles * l.band + t * height;
}

// A pass: its column tile, its first group of tokens, its groups.
struct Fp8SharesPass {
  uint32_t tile = 0, group = 0, count = 0;
};

// The pass that starts at unit u of a share ending at `end`: up to 8 groups, within u's segment and
// the share.
IGNIS_PLAN_HD inline Fp8SharesPass fp8_shares_pass(const Fp8SharesLayout &l, uint32_t u, uint32_t end) {
  constexpr uint32_t kPass = kFp8SharesPassGroups;
  const uint32_t whole_units = kPass * l.passes;
  const uint32_t last_whole = l.last / kPass * kPass;
  Fp8SharesPass p;
  uint32_t left = 0;
  if (u < whole_units) {
    const uint32_t band_units = l.tiles * l.band;
    const uint32_t b = u / band_units;
    const uint32_t height = b + 1 < l.bands ? l.band : last_whole;
    const uint32_t in = u - b * band_units;
    p.tile = in / height;
    const uint32_t at = in - p.tile * height;
    p.group = b * l.band + at;
    left = height - at;
  } else {
    const uint32_t tail = l.last % kPass, in = u - whole_units;
    p.tile = in / tail;
    const uint32_t at = in - p.tile * tail;
    p.group = (l.bands - 1) * l.band + last_whole + at;
    left = tail - at;
  }
  const uint32_t room = end - u;
  p.count = left < room ? left : room;
  if (p.count > kPass) p.count = kPass;
  return p;
}

// The units [begin, end) CTA `cta` takes.
IGNIS_PLAN_HD inline void fp8_shares_cta(const Fp8SharesLayout &l, uint32_t cta, uint32_t &begin, uint32_t &end) {
  constexpr uint32_t kPass = kFp8SharesPassGroups;
  if (cta < l.full) {
    begin = kPass * cta;
    end = begin + kPass;
    return;
  }
  const uint32_t j = cta - l.full, first = kPass * l.full, n = l.rest_segments;
  // The rest's units before its segment i.
  auto before = [&](uint32_t i) -> uint32_t {
    return i == 0 ? 0u : i >= n ? l.rest : fp8_shares_segment_start(l, l.rest_first + i) - first;
  };
  if (n > l.shares) {
    begin = first + before(j * n / l.shares);
    end = first + before((j + 1) * n / l.shares);
    return;
  }
  const uint32_t spare = l.shares - n;
  // The share CTAs before the rest's segment i: one a segment, and the spare ones in proportion.
  auto ctas_before = [&](uint32_t i) -> uint32_t { return i + before(i) * spare / l.rest; };
  uint32_t lo = 0, hi = n;  // ctas_before(lo) <= j < ctas_before(hi)
  while (hi - lo > 1) {
    const uint32_t mid = (lo + hi) / 2;
    if (ctas_before(mid) <= j) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  const uint32_t k0 = ctas_before(lo), k = ctas_before(lo + 1) - k0;
  const uint32_t at = before(lo), size = before(lo + 1) - at;
  begin = first + at + size * (j - k0) / k;
  end = first + at + size * (j - k0 + 1) / k;
}

// The take rule's time model, in 64ths of a pass with a second CTA beside it on its SM (P). Ratios of
// one SM's own times, so the same on any card holding the form's image (the same SM): the card enters
// the rule through its SMs and slots alone. Measured on the RTX 5090's SMs (#956's Nsight captures and
// its round 2 timed session, the form's share waves split within a column tile).
// - A pass with no second CTA on its SM takes 41/64 P: the tensor pipe busy 69% of a lone CTA's active
//   cycles against 89% with two, 0.89 / (2 x 0.69) = 0.645.
// - A share of u units (u <= 8) takes (32 + 4 u)/64 P: every stage of its K loop at least at half a
//   pass's pace (the stages' latency, whatever the share holds), plus u/8 of the other half for its
//   products; a whole pass's 8 units, P. Measured: shares of 2 units 0.60 P, 4 0.72-0.84, 5 0.75-0.82,
//   7 0.94-1.0. A share wave of no more CTAs than SMs runs each alone: 41/64 of that.
// - Each wave of the form's CTAs costs one stage of the K loop more than the tiles' (its plan and its
//   pass lookups a CTA, a barrier a pass: +0.9% a whole pass at 64 stages), a fixed time, so a larger
//   share of a short loop: at the same shares of 2 units against lone tiles at 129 tokens the GDN's
//   qkv (64 stages) ran 7% faster on the form and the mix's up product (8 stages) 12% slower.
inline constexpr uint64_t kFp8SharesLonePass = 41;
inline constexpr uint64_t kFp8SharesShareFloor = 32;
inline constexpr uint64_t kFp8SharesShareUnit = 4;

struct Fp8SharesPlan {
  Fp8SharesLayout layout;
  int32_t ctas = 0;    // the grid: full + shares; 0 where the form cannot take the call
  bool takes = false;  // whether a single product (one weight, or a SwiGLU) takes the form
  // GitHub #956, round 3: the take rule's two times below, in 64ths of P times the stages: the form's,
  // and what a single product would run otherwise (0: no time for it, a narrow call's smaller tile).
  uint64_t form_time = 0, other_time = 0;
};

// The form's plan for a call of `b_rows` B rows (its outputs; a SwiGLU's gate and up rows together) x
// `tokens` over `cols` inputs, `ctas_per_sm` of its CTAs an SM (its occupancy, which the runtime
// reports), slots = SMs x that:
// - the CTAs: as many whole waves of the slots as the call has whole passes for, a CTA a pass (the
//   128 x 128 tile's own work: a whole pass inside one weight runs the tile kernel's own body, and an
//   SM whose CTA ends takes the next one), then the units left over the slots, or a CTA a unit where
//   fewer: the last wave spread over the card rather than part empty (the layout above);
// - the band: the most whole passes of groups whose x (16 tokens x `cols` BF16 a group) fits half the
//   card's L2, at least one pass and at most every group, so that a band's x stays in the L2 while
//   each column tile's weights pass through it once a band;
// - takes: a single product takes the form where the model above gives it no more time than what it
//   would run otherwise. Both run the same whole waves; the form gains where the other leaves its last
//   wave's SMs idle. The tiles (where the call's tile is the 128 x 128 one, fp8_linear_tile; a smaller
//   tile is a narrow call's, which the form does not take): floor(tiles / slots) waves of P, then a
//   last wave of L tiles, P where an SM holds two (L > SMs) and 41/64 P where none does. A SwiGLU's
//   portable form (one CTA an SM): ceil(its CTAs / SMs) waves of 41/64 P. The form: its waves of a
//   pass and a stage, then its share wave, the largest share's time and a stage. A card that holds one
//   CTA of the form an SM runs every pass alone, its unit then a lone pass. The products of one x in
//   one launch take the form at every width, whatever this says.
inline Fp8SharesPlan fp8_linear_shares_plan(const DeviceRecord &d, int32_t ctas_per_sm, uint32_t b_rows, uint32_t cols,
                                            uint32_t tokens, bool swiglu) {
  constexpr uint64_t kPass = kFp8SharesPassGroups;
  Fp8SharesPlan p;
  const uint64_t groups = (static_cast<uint64_t>(tokens) + kFp8SharesGroupTokens - 1) / kFp8SharesGroupTokens;
  const uint64_t tiles = (static_cast<uint64_t>(b_rows) + kFp8SharesTileRows - 1) / kFp8SharesTileRows;
  const uint64_t units = tiles * groups;
  if (units == 0 || units >= (uint64_t{1} << 31)) return p;
  const uint64_t sms = static_cast<uint64_t>(d.sms > 0 ? d.sms : 1);
  const uint64_t per_sm = static_cast<uint64_t>(ctas_per_sm > 0 ? ctas_per_sm : 1);
  const uint64_t slots = sms * per_sm;
  const uint64_t half_l2 = d.l2_bytes > 0 ? static_cast<uint64_t>(d.l2_bytes) / 2 : 0;
  const uint64_t group_bytes = static_cast<uint64_t>(kFp8SharesGroupTokens) * cols * 2;
  const uint64_t fits = group_bytes == 0 ? 0 : half_l2 / group_bytes / kPass * kPass;
  const uint64_t band_fit = fits > kPass ? fits : kPass;
  const uint64_t band = band_fit < groups ? band_fit : groups;
  const uint64_t bands = (groups + band - 1) / band;
  const uint64_t last = groups - (bands - 1) * band;
  const uint64_t passes = tiles * ((bands - 1) * band / kPass + last / kPass);
  const uint64_t full = passes / slots * slots;
  const uint64_t rest = units - kPass * full;
  const uint64_t shares = rest < slots ? rest : slots;
  if (rest * shares >= (uint64_t{1} << 32)) return p;
  Fp8SharesLayout &l = p.layout;
  l.tiles = static_cast<uint32_t>(tiles);
  l.groups = static_cast<uint32_t>(groups);
  l.band = static_cast<uint32_t>(band);
  l.bands = static_cast<uint32_t>(bands);
  l.last = static_cast<uint32_t>(last);
  l.passes = static_cast<uint32_t>(passes);
  l.full = static_cast<uint32_t>(full);
  l.shares = static_cast<uint32_t>(shares);
  l.rest = static_cast<uint32_t>(rest);
  // The segment the rest begins in: the whole pass after the last full one's, else the first of the
  // groups past them.
  uint64_t first = fp8_shares_pass_segments(l);
  if (full < passes) {
    const uint64_t b = kPass * full / (tiles * band);
    const uint64_t height = b + 1 < bands ? band : last / kPass * kPass;
    first = b * tiles + (kPass * full - b * tiles * band) / height;
  }
  l.rest_first = static_cast<uint32_t>(first);
  l.rest_segments = rest == 0 ? 0 : fp8_shares_segments(l) - l.rest_first;
  p.ctas = static_cast<int32_t>(full + shares);

  // The take rule, in 64ths of P times the stages (a stage of the K loop: 64).
  const uint64_t stages = cols / kFp8SharesStageInputs > 0 ? cols / kFp8SharesStageInputs : 1;
  const uint64_t lone = per_sm >= 2 ? kFp8SharesLonePass : 64;
  const uint64_t share = shares == 0 ? 0 : (rest + shares - 1) / shares;
  uint64_t share_time = kFp8SharesShareFloor + kFp8SharesShareUnit * share;
  if (per_sm >= 2 && shares <= sms) share_time = share_time * kFp8SharesLonePass / 64;
  const uint64_t form = full / slots * (64 * stages + 64) + (rest == 0 ? 0 : share_time * stages + 64);
  uint64_t other = 0;
  if (swiglu) {
    const uint64_t outputs = kFp8LinearPortableOutputs / 2;
    const uint64_t ctas = (b_rows / 2 + outputs - 1) / outputs * ((tokens + kFp8LinearPortableTokens - 1) / kFp8LinearPortableTokens);
    other = (ctas + sms - 1) / sms * lone * stages;
  } else if (fp8_linear_tile(d, b_rows, tokens) == kFp8LinearTile128x128) {
    const uint64_t bm = kFp8LinearTileTokens[kFp8LinearTile128x128], bn = kFp8LinearTileOutputs[kFp8LinearTile128x128];
    const uint64_t tiles128 = (b_rows + bn - 1) / bn * ((tokens + bm - 1) / bm);
    const uint64_t left = tiles128 % slots;
    const uint64_t tail = left == 0 ? 0 : left > sms || per_sm < 2 ? 64 : lone;
    other = (tiles128 / slots * 64 + tail) * stages;
  }
  p.takes = other > 0 && form <= other;
  p.form_time = form;
  p.other_time = other;
  return p;
}

// ---- the persistent forms beside the expert residency's copies (GitHub #956) --------------------------
//
// Where the card does not hold every expert, a prompt's kernels run beside the residency's prefetch copy
// (residency_copy.cuh), whose CTAs stay on their SMs for a batch of copies from host memory, some 10 ms. A
// persistent form (the 16-bit route's below, the FP8 GEMM's further down) is one CTA an SM, each an equal
// share of its call: where one does not fit beside a copy CTA it waits for another to end, and the call takes
// two rounds. On Qwen4-35B-A3B's trellis file at a 16 GB budget a 65,536-token read's launches took 1.8-2.2
// times as long under the copies, at every chunk width, with a CTA of the SM's whole register file (168 a
// thread). So a persistent CTA leaves a copy CTA's room: its registers, in the SM and in each sub-partition's
// quarter of the file, and the shared memory CUDA reserves for it. Sizes of one SM, so the rule holds on any
// card; leaving the copies their SMs instead would cost a 36-SM card 8 of its 36. And the copy keeps to one
// CTA an SM (copy_launch below).
inline constexpr int32_t kSmRegisters = 65536;  // an SM's register file, four sub-partitions' quarters
// The shared memory CUDA reserves for each CTA on an SM (compute capability 8.0 and up).
inline constexpr int32_t kSmemReservedPerCta = 1024;
inline constexpr int32_t kCopyThreads = 256;   // the copy kernel's CTA
inline constexpr int32_t kCopyRegisters = 32;  // at most, a thread (its __maxnreg__)
// The forms' CTA: 8 multiplying warps and 4 that load. The launch gives every thread the same registers, in
// steps of 8: the most that leave a quarter (two multiplying warps and one that loads) a copy CTA's two warps.
// setmaxnreg then moves them within the launch's: the loaders' 32 hold their addresses, and the multiplying
// warps' 200 their 128 accumulators and fragments.
inline constexpr int32_t kPersistentMmaThreads = 256;
inline constexpr int32_t kPersistentLoaderThreads = 128;
inline constexpr int32_t kPersistentThreads = kPersistentMmaThreads + kPersistentLoaderThreads;
inline constexpr int32_t kPersistentLaunchRegisters =
    (kSmRegisters - kCopyThreads * kCopyRegisters) / kPersistentThreads / 8 * 8;  // 144
inline constexpr int32_t kPersistentMmaRegisters = 200;
inline constexpr int32_t kPersistentLoaderRegisters = 32;
static_assert(kPersistentMmaThreads * kPersistentMmaRegisters + kPersistentLoaderThreads * kPersistentLoaderRegisters <=
                  kPersistentThreads * kPersistentLaunchRegisters,
              "setmaxnreg's registers within the launch's");

// The prefetch copy's launch: its CTAs, the cluster they are launched in (0: none) and the loads of 16 bytes
// a thread keeps in flight.
struct CopyLaunch {
  uint32_t ctas = 0;
  uint32_t cluster = 0;
  uint32_t loads = 1;
};

// The launch for `blocks` CTAs asked for. A batch starts while the model's kernels fill the SMs, and its CTAs
// go where one has just ended: of 16 on their own, up to 6 landed on one SM (3 SMs held them all), no
// persistent CTA fitted there, and half the trellis read's launches under the copies still took two rounds. A
// cluster's CTAs are resident together, and the spread policy gives each an SM of its GPC: one cluster of at
// most 8 (the most every card with clusters runs, compute capability 9.0 and up), each thread with two loads
// in flight and not one, so as many of the link's bytes in flight as the 16 have (64 KB). On an RTX 5090
// behind PCIe Gen 3 x16 they copied some 10% faster than the 16. Two clusters would share a GPC's SMs.
inline constexpr uint32_t kCopyClusterCtas = 8;
inline constexpr CopyLaunch copy_launch(const DeviceRecord &d, uint32_t blocks) {
  if (d.major < 9) return {blocks, 0, 1};
  const uint32_t ctas = blocks < kCopyClusterCtas ? blocks : kCopyClusterCtas;
  return {ctas, ctas, 2};
}

// GitHub #958: the SMs a kernel of equal shares that streams from memory launches on beside the copies, so that
// none of its CTAs waits for an SM a copy CTA holds: all but the copy's, where the card has more than twice as
// many. The hyper-connection mixes' norm and up product take these and not a smaller CTA beside the copy's: on
// the RTX 5090 fewer CTAs run them in the time of one on every SM, while CTAs cut to fit (112 registers a thread
// for 128) were slower on their own and slower again on an SM they shared with a copy CTA. Below compute
// capability 9.0, where the copy's 16 CTAs are no cluster, the same 8 SMs.
inline constexpr int32_t sms_beside_copy(const DeviceRecord &d) {
  constexpr int32_t kCopySms = static_cast<int32_t>(kCopyClusterCtas);
  const int32_t sms = d.sms > 1 ? d.sms : 1;
  return sms > 2 * kCopySms ? sms - kCopySms : sms;
}

// Whether a persistent CTA of `smem` dynamic shared memory and a copy CTA fit an SM of `d`: in shared memory,
// each with CUDA's reserve (their registers fit any SM: the constants above).
inline constexpr bool persistent_beside_copy(const DeviceRecord &d, int32_t smem) {
  return smem + 2 * kSmemReservedPerCta <= d.smem_per_sm;
}

// ---- GitHub #956, round 3: the 16-bit route's persistent form (fp8_linear_persistent.cuh) -------------
//
// One CTA an SM (no more than kFp8LinearPersistentMaxCtas, nor than the call's atoms): 8 warps multiply and
// a warpgroup loads, one thread of it issuing TMA boxes into a ring of stages of 32 inputs, a stage the
// piece's rows of x (16 tokens of 64 bytes each) and a column's codes (256 outputs of 32 bytes). A call's
// outputs (its weights side by side, a segment each) are cut into columns of 256 outputs, each segment's
// last one narrower where its rows end inside one (groups of 8 outputs: rows are a multiple of 16), and its
// work into atoms of 16 tokens x 8 outputs, ordered segment by segment, column by column, a column's rows
// of 16 tokens in turn, a row's groups in turn. CTA i takes the atoms [begin[i], begin[i + 1]) and walks
// them in pieces of up to 8 rows of one column, each piece over every stage of the inputs: no K split,
// each output one thread's chain of MMAs in k order, so the bits of every other form of the route.
inline constexpr uint32_t kFp8LinearPersistentColumn = 256;     // outputs a column
inline constexpr uint32_t kFp8LinearPersistentGroups = 32;      // its groups of 8 outputs
inline constexpr uint32_t kFp8LinearPersistentRowTokens = 16;   // tokens a row (an atom's)
inline constexpr uint32_t kFp8LinearPersistentPieceRows = 8;    // rows a piece at most: 128 tokens
inline constexpr uint32_t kFp8LinearPersistentStageInputs = 32;
inline constexpr int32_t kFp8LinearPersistentStageBytes = 128 * 64 + 256 * 32;  // x's 128 rows, the codes' 256
inline constexpr int32_t kFp8LinearPersistentMaxStages = 5;     // the ring the probe measured (round 3)
inline constexpr uint32_t kFp8LinearPersistentMaxCtas = 256;
inline constexpr uint32_t kFp8LinearPersistentSegments = 4;     // ignis_fp8_linear.h's IGNIS_FP8_MAX_SEGMENTS
inline constexpr int32_t kFp8LinearPersistentBarrierBytes = 8;  // an mbarrier
inline constexpr int32_t kFp8LinearPersistentReleasedBytes = 32;  // a word each multiplying warp stores before its arrive
// The time model, fitted to round 3's probe (its CTAs' K-loop times, mean and slowest, at the GDN qkv's
// and out projection's shapes at 2,048 and 4,096 tokens on the RTX 5090: rms 3%): a stage of a piece takes
// its busiest SM sub-partition's MMAs (its two multiplying warps', kFp8LinearPersistentMmaClocks each, two
// k16 steps a stage) at the full rate, plus kFp8LinearPersistentStageClocks the MMAs hide nothing of (the
// barriers, the next step's codes, a piece's epilogue spread over its stages): 410 of a whole stage's
// 4,096 MMA clocks. Clocks of one SM, so the same on any card holding the form's image (the same SM).
inline constexpr uint64_t kFp8LinearPersistentMmaClocks = 32;
inline constexpr uint64_t kFp8LinearPersistentStageClocks = 410;
// A stage is never faster than the loader fills it: kFp8LinearPersistentFloorClocks and
// kFp8LinearPersistentFloorRowClocks for each row's x box, fitted to round 3's first timed session (every
// one-launch line of Qwen4-35B-A3B at 16 to 8,192 tokens, its shares equal in atoms, Flash-Next's, and the
// single products at 2,048 to 8,192: rms 7.4%, within 2% on the one launches of a 2,048- to 8,192-token
// chunk): 2,800 clocks a stage of 8 rows there, which a whole stage's MMAs (4,096) hide, and which binds a piece
// with few MMAs a stage (the GDN's a and b, 4 groups a column: 2,600 clocks a stage measured, 922 without
// the floor). Since the form leaves a copy CTA's registers (kPersistentLaunchRegisters) its loader's stages
// take longer: 1,000 and not 600 of them, the timed sweep of 600 to 1,200 on Qwen4-35B-A3B's products at
// 2,048 to 16,384 tokens (a chunk's at 1,000 took 0.95-0.97 of their time at the whole file's registers and
// 600; at 600, 1.00-1.02).
inline constexpr uint64_t kFp8LinearPersistentFloorClocks = 1000;
inline constexpr uint64_t kFp8LinearPersistentFloorRowClocks = 275;
// Round 2's take rule counts in a pass's stage (P a stage, a 128 x 128 pass with a second CTA beside it):
// one SM's 128 x 256 of a stage, a whole stage of this form, 4,096 + 410 clocks (round 2's tiles at 2,048
// tokens read 4,486-4,619 clocks a pass's stage at their clocks): the two models' common unit.
inline constexpr uint64_t kFp8LinearPersistentPassStageClocks = 4096 + kFp8LinearPersistentStageClocks;

// A call's columns: rows of 16 tokens, and for each segment its whole columns, its last column's groups
// (0: none) and its first atom (first[count] the call's atoms). Every count under 2^32 (the plan gives no
// CTA otherwise).
struct Fp8LinearPersistentLayout {
  uint32_t row_units = 0, count = 0;
  uint32_t whole[kFp8LinearPersistentSegments] = {};
  uint32_t tail[kFp8LinearPersistentSegments] = {};
  uint32_t first[kFp8LinearPersistentSegments + 1] = {};
};

// A piece: segment `seg`'s column `col` (its first output 256 col of the segment) of `groups` groups, its
// rows row0 .. row0 + rows - 1, the first from group `lo`, the last to group `hi` (exclusive); `next` the
// atom after it.
struct Fp8LinearPersistentPiece {
  uint32_t seg = 0, col = 0, groups = 0, row0 = 0, rows = 0, lo = 0, hi = 0, next = 0;
};

// The piece that starts at atom `a` of a share ending at `end` (a < end): up to 8 rows of a's column.
IGNIS_PLAN_HD inline Fp8LinearPersistentPiece fp8_linear_persistent_piece(const Fp8LinearPersistentLayout &l, uint32_t a,
                                                                          uint32_t end) {
  Fp8LinearPersistentPiece p;
  uint32_t s = 0;
  while (s + 1 < l.count && l.first[s + 1] <= a) ++s;
  const uint32_t in = a - l.first[s];
  const uint32_t column_atoms = l.row_units * kFp8LinearPersistentGroups;
  const uint32_t whole_atoms = l.whole[s] * column_atoms;
  uint32_t column_first = 0;
  if (in < whole_atoms) {
    p.col = in / column_atoms;
    p.groups = kFp8LinearPersistentGroups;
    column_first = l.first[s] + p.col * column_atoms;
  } else {
    p.col = l.whole[s];
    p.groups = l.tail[s];
    column_first = l.first[s] + whole_atoms;
  }
  p.seg = s;
  const uint32_t at = a - column_first;
  p.row0 = at / p.groups;
  p.lo = at - p.row0 * p.groups;
  const uint32_t last_row = p.row0 + kFp8LinearPersistentPieceRows < l.row_units ? p.row0 + kFp8LinearPersistentPieceRows : l.row_units;
  const uint32_t piece_end = column_first + last_row * p.groups;
  p.next = piece_end < end ? piece_end : end;
  const uint32_t last = p.next - 1 - column_first;
  p.rows = last / p.groups - p.row0 + 1;
  p.hi = last - (last / p.groups) * p.groups + 1;
  return p;
}

// Warp w's groups (w, w + 8, w + 16, w + 24) in [lo, hi): how many, and the first of them as j (w + 8 j).
IGNIS_PLAN_HD inline uint32_t fp8_linear_persistent_from(uint32_t w, uint32_t lo) { return lo > w ? (lo - w + 7) / 8 : 0; }
IGNIS_PLAN_HD inline uint32_t fp8_linear_persistent_to(uint32_t w, uint32_t hi) {
  const uint32_t n = hi > w ? (hi - w + 7) / 8 : 0;
  return n < 4 ? n : 4;
}

// A piece's MMAs a k16 step on its busiest sub-partition (warps s and s + 4 share one): each warp's groups
// in its first row (from lo), its last (to hi; both bounds where the piece is one row) and the rows between.
inline uint64_t fp8_linear_persistent_step_mmas(const Fp8LinearPersistentPiece &p) {
  uint64_t busiest = 0;
  for (uint32_t sp = 0; sp < 4; ++sp) {
    uint64_t n = 0;
    for (uint32_t w = sp; w < 8; w += 4) {
      const uint32_t all = fp8_linear_persistent_to(w, p.groups);
      const uint32_t from = fp8_linear_persistent_from(w, p.lo), to = fp8_linear_persistent_to(w, p.hi);
      if (p.rows == 1) {
        n += to > from ? to - from : 0;
      } else {
        n += (all > from ? all - from : 0) + to + static_cast<uint64_t>(p.rows - 2) * all;
      }
    }
    busiest = n > busiest ? n : busiest;
  }
  return busiest;
}

// A piece's stage in clocks, by the model above: its MMAs and fixed clocks, or the loader's floor.
inline uint64_t fp8_linear_persistent_stage_clocks(const Fp8LinearPersistentPiece &p) {
  const uint64_t mmas = 2 * kFp8LinearPersistentMmaClocks * fp8_linear_persistent_step_mmas(p) + kFp8LinearPersistentStageClocks;
  const uint64_t floor = kFp8LinearPersistentFloorClocks + kFp8LinearPersistentFloorRowClocks * p.rows;
  return mmas > floor ? mmas : floor;
}

struct Fp8LinearPersistentPlan {
  int32_t stages = 0;  // the ring's depth (0: no form on the card)
  int32_t smem = 0;    // its dynamic shared memory
  uint32_t ctas = 0;   // the grid (0: the form cannot take the call)
  Fp8LinearPersistentLayout layout;
  uint32_t begin[kFp8LinearPersistentMaxCtas + 1] = {};  // CTA i's atoms [begin[i], begin[i + 1])
  uint64_t time = 0;   // the modelled time of its slowest CTA, clocks a stage of the inputs (k_tiles of them)
};

// The ring's shared memory: its stages, each with a full and an empty barrier, the multiplying warps'
// release words, and its alignment to the 1,024 bytes the swizzled boxes need.
inline constexpr int32_t fp8_linear_persistent_smem(int32_t stages) {
  return stages * (kFp8LinearPersistentStageBytes + 2 * kFp8LinearPersistentBarrierBytes) + kFp8LinearPersistentReleasedBytes + 1024;
}

// A CTA's modelled time: its pieces' stages, clocks a stage of the inputs.
inline uint64_t fp8_linear_persistent_share_time(const Fp8LinearPersistentLayout &l, uint32_t begin, uint32_t end) {
  uint64_t t = 0;
  for (uint32_t a = begin; a < end;) {
    const Fp8LinearPersistentPiece p = fp8_linear_persistent_piece(l, a, end);
    t += fp8_linear_persistent_stage_clocks(p);
    a = p.next;
  }
  return t;
}

// The form's plan for a call of `count` segments of `rows[i]` outputs (multiples of 16) x `tokens` on the
// card: one CTA an SM, the ring as deep as an SM's shared memory holds (at most the probe's 5, at least 2),
// and the shares. `time_equal`: the boundaries equal in modelled time, each column's rows weighted by their
// stage (its busiest sub-partition's MMAs and the stage's fixed clocks, an eighth of them a row, or an eighth
// of an 8-row piece's floor where that is more: a narrow column's rows), and each
// column after the first opening with a one-row piece's floor, the piece more a share crossing into it pays:
// a share holding a narrow column's rows (the GDN's a and b, 32 outputs each) takes fewer of them, and one
// crossing a column's edge fewer atoms, so every CTA ends near the call's mean. Otherwise equal in atoms
// (floor(i x atoms / ctas)), the measurement the time-equal shares are held to.
inline Fp8LinearPersistentPlan fp8_linear_persistent_plan(const DeviceRecord &d, uint32_t tokens, uint32_t count,
                                                          const uint32_t *rows, bool time_equal) {
  Fp8LinearPersistentPlan p;
  if (count == 0 || count > kFp8LinearPersistentSegments || tokens == 0 || d.sms <= 0) return p;
  int32_t stages = 0;
  while (stages < kFp8LinearPersistentMaxStages &&
         persistent_beside_copy(d, fp8_linear_persistent_smem(stages + 1))) {
    ++stages;
  }
  if (stages < 2) return p;
  Fp8LinearPersistentLayout &l = p.layout;
  const uint64_t row_units = (static_cast<uint64_t>(tokens) + kFp8LinearPersistentRowTokens - 1) / kFp8LinearPersistentRowTokens;
  uint64_t atoms = 0;
  l.row_units = static_cast<uint32_t>(row_units);
  l.count = count;
  for (uint32_t s = 0; s < count; ++s) {
    if (rows[s] == 0 || rows[s] % 16 != 0) return Fp8LinearPersistentPlan{};
    l.whole[s] = rows[s] / kFp8LinearPersistentColumn;
    l.tail[s] = rows[s] % kFp8LinearPersistentColumn / 8;
    l.first[s] = static_cast<uint32_t>(atoms);
    atoms += row_units * (rows[s] / 8);
    if (atoms >= (uint64_t{1} << 32)) return Fp8LinearPersistentPlan{};
  }
  l.first[count] = static_cast<uint32_t>(atoms);
  const uint64_t cap = static_cast<uint64_t>(d.sms) < kFp8LinearPersistentMaxCtas ? static_cast<uint64_t>(d.sms) : kFp8LinearPersistentMaxCtas;
  const uint64_t ctas = atoms < cap ? atoms : cap;
  p.stages = stages;
  p.smem = fp8_linear_persistent_smem(stages);
  p.ctas = static_cast<uint32_t>(ctas);
  p.begin[0] = 0;
  p.begin[ctas] = static_cast<uint32_t>(atoms);
  if (!time_equal) {
    for (uint64_t i = 1; i < ctas; ++i) p.begin[i] = static_cast<uint32_t>(i * atoms / ctas);
  } else {
    // The cost of each column, in quarter clocks a stage: its rows' (2 x 32 clocks x the busiest
    // sub-partition's MMAs of a whole row, and an eighth of the stage's fixed clocks), after a piece's
    // fixed clocks where a column follows another.
    struct Column {
      uint64_t first, groups, row_cost, open;
    };
    auto column_of = [&](uint32_t s, uint32_t c) {
      Column col;
      col.groups = c < l.whole[s] ? kFp8LinearPersistentGroups : l.tail[s];
      col.first = l.first[s] + static_cast<uint64_t>(c) * row_units * kFp8LinearPersistentGroups;
      Fp8LinearPersistentPiece row;
      row.rows = 1;
      row.groups = static_cast<uint32_t>(col.groups);
      row.lo = 0;
      row.hi = row.groups;
      const uint64_t mmas = 4 * 2 * kFp8LinearPersistentMmaClocks * fp8_linear_persistent_step_mmas(row) +
                            4 * kFp8LinearPersistentStageClocks / kFp8LinearPersistentPieceRows;
      const uint64_t floor = 4 * (kFp8LinearPersistentFloorClocks + kFp8LinearPersistentFloorRowClocks * kFp8LinearPersistentPieceRows) /
                             kFp8LinearPersistentPieceRows;
      col.row_cost = mmas > floor ? mmas : floor;
      // A share crossing into a column pays a piece more: at least a one-row piece's floor.
      const uint64_t open = kFp8LinearPersistentFloorClocks + kFp8LinearPersistentFloorRowClocks;
      col.open = s == 0 && c == 0 ? 0 : 4 * (open > kFp8LinearPersistentStageClocks ? open : kFp8LinearPersistentStageClocks);
      return col;
    };
    uint64_t total = 0;
    for (uint32_t s = 0; s < count; ++s) {
      for (uint32_t c = 0; c < l.whole[s] + (l.tail[s] != 0 ? 1u : 0u); ++c) {
        const Column col = column_of(s, c);
        total += col.open + row_units * col.row_cost;
      }
    }
    // CTA i begins at the cost i x total / ctas: the columns walked once, the boundaries in order.
    uint64_t i = 1, before = 0;
    for (uint32_t s = 0; s < count && i < ctas; ++s) {
      for (uint32_t c = 0; c < l.whole[s] + (l.tail[s] != 0 ? 1u : 0u) && i < ctas; ++c) {
        const Column col = column_of(s, c);
        const uint64_t cost = col.open + row_units * col.row_cost;
        while (i < ctas && (i * total) / ctas < before + cost) {
          const uint64_t at = (i * total) / ctas - before;
          uint64_t atom = col.first;
          if (at > col.open) {
            const uint64_t in = at - col.open, row = in / col.row_cost;
            atom += row * col.groups + (in - row * col.row_cost) * col.groups / col.row_cost;
          }
          p.begin[i] = static_cast<uint32_t>(atom);
          ++i;
        }
        before += cost;
      }
    }
    for (; i < ctas; ++i) p.begin[i] = static_cast<uint32_t>(atoms);
    // Every share holds an atom at least, in order.
    for (uint64_t k = 1; k < ctas; ++k) {
      if (p.begin[k] <= p.begin[k - 1]) p.begin[k] = p.begin[k - 1] + 1;
    }
    for (uint64_t k = ctas - 1; k >= 1; --k) {
      if (p.begin[k] >= p.begin[k + 1]) p.begin[k] = p.begin[k + 1] - 1;
    }
  }
  for (uint64_t k = 0; k < ctas; ++k) {
    const uint64_t t = fp8_linear_persistent_share_time(l, p.begin[k], p.begin[k + 1]);
    p.time = t > p.time ? t : p.time;
  }
  return p;
}

// Whether a call over `cols` inputs takes the form: where its modelled time, its slowest CTA's stages and
// one whole stage more (the ring's first fill and the last piece's stores), is no more than
// kFp8LinearPersistentTakeSixteenths sixteenths of round 2's for it (`r2`, the
// equal-share form's plan for the same call: its form's time where it takes the call or the call is the
// products of one x in one launch (`one_launch`), which take it at every width, else the tiles'; a call
// with neither, a narrow call on a smaller tile, keeps its route). Both in clocks of one SM.
// (Seventeen sixteenths: the two models' ties are not the card's. The GDN's one launch, whose modelled times
// are within 6% of each other from 768 to 16,384 tokens on the RTX 5090, ran 0.90-0.94 of round 2's time on
// this form at every one of those widths.)
inline constexpr uint64_t kFp8LinearPersistentTakeSixteenths = 17;
// Round 2's time for the call, 0 where its model has none (no form, or a narrow call's smaller tile): the
// form is then not weighed, so a caller may skip its plan.
inline uint64_t fp8_linear_persistent_r2_time(const Fp8SharesPlan &r2, bool one_launch) {
  if (r2.ctas <= 0) return 0;
  return one_launch || r2.takes ? r2.form_time : r2.other_time;
}

inline bool fp8_linear_persistent_takes(const Fp8LinearPersistentPlan &p, const Fp8SharesPlan &r2, uint32_t cols,
                                        bool one_launch) {
  const uint64_t r2_time = fp8_linear_persistent_r2_time(r2, one_launch);
  if (p.ctas == 0 || r2_time == 0) return false;
  // r2's time: 64ths of a pass's stage over the call's stages; the form's: clocks a stage, times its stages.
  const uint64_t stages = cols / kFp8LinearPersistentStageInputs > 0 ? cols / kFp8LinearPersistentStageInputs : 1;
  return (p.time * stages + kFp8LinearPersistentPassStageClocks) * 64 * 16 <=
         r2_time * kFp8LinearPersistentPassStageClocks * kFp8LinearPersistentTakeSixteenths;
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
inline constexpr int32_t kFp8PersistentScaleBytes = 128 * 4 + 256 * 2;     // a tile's fp32 and BF16 scales
inline constexpr int32_t kMbarrierBytes = 8;
inline constexpr int32_t kFp8PersistentReleasedBytes = 32;  // a word each multiplying warp stores before its arrive
inline constexpr int32_t kFp8PersistentMaxStages = 8;

// A ring of `stages` stages' shared memory: the stages, each with its full and empty barrier, a tile's
// scales, and the multiplying warps' release words.
inline constexpr int32_t fp8_persistent_smem(int32_t stages) {
  return stages * (kFp8PersistentStageBytes + 2 * kMbarrierBytes) + kFp8PersistentScaleBytes + kFp8PersistentReleasedBytes;
}

// The ring's depth on the card: the most stages (at most kFp8PersistentMaxStages) whose shared memory fits an
// SM's beside a copy CTA (persistent_beside_copy); below 2, no persistent form.
inline int32_t fp8_persistent_stages(const DeviceRecord &d) {
  int32_t stages = 0;
  while (stages < kFp8PersistentMaxStages && persistent_beside_copy(d, fp8_persistent_smem(stages + 1))) {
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

// The MoE set the route is compiled for (moe_set.cuh): its sizes, whether it prepares each sorted
// row's input once before gate/up (Qwen4-35B-A3B's set, GitHub #940), and the experts a token routes to.
struct ExpertsW8a8Set {
  int32_t hidden = 0;
  int32_t intermediate = 0;
  bool prepared = false;
  int32_t experts = 0;
  int32_t top_k = 0;
};

// GitHub #959 round 3: the tiles of the prepared set's two GEMMs, as the measurement switch
// IGNIS_MOE_W8A8_TILES names them (experts_w8a8_tiles.h): the plan's own (Default), round 2's 64-row
// tiles in both (Rows64), down's 128 x 128 beside gate/up's 64 rows (Down128), or 128 rows in both,
// gate/up's stages handed over by mbarriers (Rows128), the same with each warp decoding a k-block ahead
// (Rows128Ahead), or by a CTA barrier a k-block (Rows128Barrier). Round 4: gate/up's 128-row tile with
// its warps split, producer warps decoding every column tile's weights for the consumer warps that
// multiply them (Rows128Split), or half of them while the other consumers decode their own
// (Rows128Hybrid). The same bits whichever runs.
enum class ExpertsW8a8Tiles : int32_t {
  Default = 0, Rows64 = 1, Down128 = 2, Rows128 = 3, Rows128Barrier = 4, Rows128Ahead = 5, Rows128Split = 6, Rows128Hybrid = 7
};

struct ExpertsW8a8Plan {
  Grid prepare;             // x 0: no prepare launch
  int32_t prepare_threads = 0;
  int32_t item_rows = 64;   // the items' rows: the grouping's 64, or 128, which the prepare rewrites them to
  Grid gate_up;
  int32_t gate_up_rows = 64;  // gate/up's CTA tile: 64 rows (over 128-row items, a CTA an item's half) or 128
  bool gate_up_mbar = false;  // the 128-row tile's stages handed over by mbarriers, not a CTA barrier a k-block
  bool gate_up_ahead = false; // and each warp decoding the next k-block between this one's MMAs
  int32_t gate_up_fed = 0;    // GitHub #959 round 4: the 128-row tile's column tiles producer warps decode (16 or 8), 0 none
  int32_t gate_up_threads = 0;
  Grid down;
  int32_t down_rows = 64;     // down's CTA tile: 64 rows x 256 columns, or 128 x 128
  int32_t down_threads = 0;
  // GitHub #959 round 4: down's token waves (128 x 128 tiles only): a wave's tokens, a multiple of the
  // grouping's 64-token chunks (0: the call is one wave), and the waves.
  int32_t down_wave_tokens = 0;
  int32_t down_waves = 1;
  // GitHub #959, the prepared set's split kernels (IGNIS_MOE_PREFILL_W8A8_SPLIT): the 64-row grids, a CTA
  // of 8 consumer warps and 2 producer warps; the CTAs an SM the card's shared memory holds of them
  // (0 in the other set, which has no split kernels), and whether they run: only where the card holds
  // the two CTAs an SM their registers allow, since one CTA an SM leaves each CTA's prologue and
  // epilogue with nothing behind them; elsewhere the route runs the 64-row tiles, its same bits.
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

// GitHub #959 round 3, the tiles' CTAs (moe_prefill_w8a8.cu's QShape asserts its own against these).
// Each holds 64 fp32 accumulators a thread at 128 registers: two CTAs of 256 threads an SM fill its
// 65,536 registers, as one of 512 does. 64 x 256 (256 threads): two stages and the rows' terms; down's
// 128 x 128 (256 threads): two stages, its rows' ids in the stage its last k-block frees; gate/up's
// 128 x 256 (512 threads, one CTA an SM): three stages, the rows' terms, the stages' mbarriers and a
// release word a warp (spec #954; the CTA-barrier form leaves their 112 bytes unused).
inline constexpr int32_t kExpertsQ64SmemBytes = 49920;
inline constexpr int32_t kExpertsDown128SmemBytes = 50176;
inline constexpr int32_t kExpertsGateUp128SmemBytes = 100464;
inline constexpr int32_t kExpertsGateUp128Threads = 512;
inline constexpr int32_t kExpertsTileThreads = 256;
inline constexpr int32_t kExpertsTileRegisterCtas = 2;  // 65,536 / (256 x 128)
// GitHub #959 round 4: gate/up's 128 x 256 tile with its warps split, one CTA an SM: 16 consumer warps,
// each a column tile's 64 accumulators over the item's eight m16 blocks, and 4 producer warps, 640
// threads at 96 registers; three input stages, the rows' terms, a 2 KB slot of decoded fragments a fed
// consumer, the producers' staged weights and the barriers: 100,656 B in either form.
inline constexpr int32_t kExpertsGateUpSplitThreads = 640;
inline constexpr int32_t kExpertsGateUpSplitSmemBytes = 100656;

// The tiles a call of `rows` sorted rows runs when the switch names none (GitHub #959 round 3). Where the
// call's mean expert fills a 64-row item (rows >= 64 x experts: from 2,048 tokens on Qwen4-35B-A3B), 128
// rows in both GEMMs, gate/up's stages handed over by mbarriers where the card suspends a warp on one
// (compute capability 9 and up: try_wait), below it, where a wait polls (test_wait and a sleep, 512
// threads at once), by a CTA barrier a k-block; a narrower call, whose experts mostly hold less than an
// item of 64 rows, the 64-row tiles. Measured on the RTX 5090 on a prompt of the bench's bank (#959's
// timed sessions): 128 rows 2.8 / 6.5 / 11.9% faster than 64 at 2,048 / 4,096 / 16,384 tokens, 3% slower
// at 1,024; the decode a k-block ahead (Rows128Ahead) 4-7.5% slower than Rows128 at every width; round
// 4's split warps 8-16% slower than Rows128 in the call at 2,048-16,384 tokens (Rows128Split, its gate/up 20-29%;
// Rows128Hybrid 14-16%), and 22% slower than the 64-row tiles at 1,024.
inline ExpertsW8a8Tiles experts_w8a8_default_tiles(const DeviceRecord &d, const ExpertsW8a8Set &set, int32_t rows) {
  if (static_cast<int64_t>(rows) < 64 * static_cast<int64_t>(set.experts)) return ExpertsW8a8Tiles::Rows64;
  return d.major >= 9 ? ExpertsW8a8Tiles::Rows128 : ExpertsW8a8Tiles::Rows128Barrier;
}

// The CTAs an SM the record's shared memory holds of a CTA of `bytes`.
inline int32_t experts_ctas_by_shared(const DeviceRecord &d, int32_t bytes) {
  return d.smem_per_sm / (bytes + kSharedReservedPerCta);
}

// GitHub #959 round 4: down's token waves. Down's 128 x 128 tiles run the call's items once a 128-column
// output block, so each of its hidden / 128 passes reads every row's int8 input (h8) and adds into the
// accumulator's 128-column slice of every token; where the input and that slice outgrow the L2, every
// pass reads the input from DRAM again (16 passes of 67 MB at 16,384 tokens). In waves of tokens, each
// wave's rows run all of the passes before the next wave's, so a wave's input is read from DRAM once and
// its slice stays in L2; each wave reads down's weights again and decodes each expert's last partial
// item of the wave. The share of the L2 a wave fills, in eighths: the whole of it. Measured on the RTX 5090
// at 16,384 tokens (#959's timed session, a prompt of the bench's bank), where the call's bytes fill 89% of
// its L2: two waves read 190 MB less of DRAM but run 4.3% more instructions, as fast as one (down 1,106
// against 1,112 us), four 4% slower; two waves at 4,096 tokens, whose bytes fit either way, 5% slower in
// the call. So one wave holds where the call's bytes fill up to 89% of the L2: a lower bound on the share,
// not its knee. And the grouping's chunk (moe_workspace.cuh kGroupChunk), whose rows a wave takes whole.
inline constexpr int64_t kExpertsDownWaveL2Eighths = 8;
inline constexpr int32_t kExpertsGroupChunkTokens = 64;
inline constexpr int32_t kExpertsDownColumns = 128;  // QDown's columns, a pass's slice

// The bytes a token holds in L2 through a wave's passes: its rows' input (intermediate bytes), scales
// and terms (8 bytes a 128-input block), router id and routing weight (8 bytes), and its 128 int64
// columns of the accumulator.
inline int64_t experts_down_token_bytes(const ExpertsW8a8Set &set) {
  return static_cast<int64_t>(set.top_k) * (set.intermediate + 8 * (set.intermediate / 128) + 8) + 8 * kExpertsDownColumns;
}

// The grouping chunks of a wave of a call of `rows` sorted rows, 0 where the call is one wave.
// `wave_tokens` > 0 (the switch IGNIS_MOE_W8A8_DOWN_WAVE): that many tokens a wave, a multiple of the
// chunk. Else from the record: the fewest waves of whole chunks, as equal as chunks allow, whose bytes
// (experts_down_token_bytes) fit kExpertsDownWaveL2Eighths of the L2, and only where they pay in DRAM
// bytes: the waves past the first read down's weights again (at the widest K, 4 bits), fewer bytes than
// the input's re-reads they spare (each pass past the first). One wave where none fits a chunk.
inline int32_t experts_down_wave_chunks(const DeviceRecord &d, const ExpertsW8a8Set &set, int32_t rows, int32_t wave_tokens) {
  const int64_t tokens = rows / set.top_k;
  const int64_t chunks = (tokens + kExpertsGroupChunkTokens - 1) / kExpertsGroupChunkTokens;
  int64_t per = 0;
  if (wave_tokens > 0) {
    per = wave_tokens / kExpertsGroupChunkTokens;
  } else {
    const int64_t fit = d.l2_bytes * kExpertsDownWaveL2Eighths / 8 / (kExpertsGroupChunkTokens * experts_down_token_bytes(set));
    if (fit <= 0 || fit >= chunks) return 0;
    const int64_t waves = (chunks + fit - 1) / fit;
    per = (chunks + waves - 1) / waves;
    const int64_t taken = (chunks + per - 1) / per;
    const int64_t weights = static_cast<int64_t>(set.experts) * set.intermediate * set.hidden / 2;
    const int64_t input = tokens * set.top_k * set.intermediate;
    if ((taken - 1) * weights >= (set.hidden / kExpertsDownColumns - 1) * input) return 0;
  }
  return per > 0 && per < chunks ? static_cast<int32_t>(per) : 0;
}

// The launches of a chunk's `rows` sorted rows in `items` items of up to 64 rows of one expert (the
// grouping's). The prepared set: the prepare a warp a row; then the tiles `tiles` names, of those the
// card's shared memory holds (Default: experts_w8a8_default_tiles):
//   64-row   gate/up a CTA an item x 128 gate and 128 up outputs (grid 4 x items), down an item x 256
//            outputs (items x 8), 256 threads, two CTAs an SM;
//   128-row  the items rewritten to 128 rows, at most rows / 128 + min(rows, experts) of them (each
//            expert's last partial); down a 128 x 128 CTA (items x 16), 256 threads, where the SM holds
//            two of it, and gate/up a 128 x 256 CTA of 512 threads (4 x items) where it holds one, its
//            stages handed over by mbarriers (by a CTA barrier under Rows128Barrier), else (Down128)
//            the 64-row CTA on each half of an item (4 x 2 items); under Rows128Split or Rows128Hybrid,
//            where the SM holds its 100,656 B, the same grid of 640-thread CTAs whose producer warps
//            decode 16 or 8 of the 16 column tiles (else Rows128's).
// Down's 128 x 128 runs only where two of its CTAs fit an SM (one would leave its epilogue with nothing
// behind it): else the 64-row tiles in both. In token waves (experts_down_wave_chunks, `wave_tokens` the
// switch's tokens a wave or 0) down's grid is the waves' items, at most rows / 128 + min(rows, waves x
// experts), x 16. The other set: gate/up as items x 5, down as items x 10,
// 512 threads, no prepare. The prepared set's split kernels take the 64-row grids, and the CTAs an SM
// the card's shared memory holds of their 320-thread CTA, at most the two its registers allow; they run
// where it holds two.
inline ExpertsW8a8Plan experts_w8a8_plan(const DeviceRecord &d, const ExpertsW8a8Set &set, int32_t rows,
                                         uint32_t items, ExpertsW8a8Tiles tiles = ExpertsW8a8Tiles::Default,
                                         int32_t wave_tokens = 0) {
  const uint32_t gate_up_blocks = static_cast<uint32_t>(set.intermediate / 128);
  ExpertsW8a8Plan p;
  if (!set.prepared) {
    p.prepare.x = 0;
    p.gate_up = Grid{items, gate_up_blocks, 1};
    p.gate_up_threads = 512;
    p.down = Grid{items, static_cast<uint32_t>(set.hidden / 256), 1};
    p.down_threads = 512;
    return p;
  }
  constexpr int32_t kPrepareThreads = 256;
  p.prepare.x = static_cast<uint32_t>((rows + kPrepareThreads / 32 - 1) / (kPrepareThreads / 32));
  p.prepare_threads = kPrepareThreads;
  p.split_threads = kExpertsSplitThreads;
  const int32_t by_shared = experts_ctas_by_shared(d, kExpertsSplitSmemBytes);
  p.split_ctas_per_sm = by_shared < kExpertsSplitRegisterCtas ? by_shared : kExpertsSplitRegisterCtas;
  p.split = p.split_ctas_per_sm == kExpertsSplitRegisterCtas;
  const bool down128 = experts_ctas_by_shared(d, kExpertsDown128SmemBytes) >= kExpertsTileRegisterCtas;
  const bool gate_up128 = experts_ctas_by_shared(d, kExpertsGateUp128SmemBytes) >= 1;
  if (tiles == ExpertsW8a8Tiles::Default) tiles = experts_w8a8_default_tiles(d, set, rows);
  const bool wide = tiles != ExpertsW8a8Tiles::Rows64 && down128;
  p.gate_up_threads = kExpertsTileThreads;
  p.down_threads = kExpertsTileThreads;
  if (!wide) {
    p.gate_up = Grid{gate_up_blocks, items, 1};
    p.down = Grid{items, static_cast<uint32_t>(set.hidden / 256), 1};
    return p;
  }
  const uint32_t n = static_cast<uint32_t>(rows);
  const uint32_t experts = static_cast<uint32_t>(set.experts);
  const uint32_t items128 = n / 128 + (n < experts ? n : experts);
  p.item_rows = 128;
  p.down_rows = 128;
  p.down = Grid{items128, static_cast<uint32_t>(set.hidden / 128), 1};
  const int32_t wave_chunks = experts_down_wave_chunks(d, set, rows, wave_tokens);
  if (wave_chunks > 0) {
    const int32_t chunks = (rows / set.top_k + kExpertsGroupChunkTokens - 1) / kExpertsGroupChunkTokens;
    p.down_wave_tokens = kExpertsGroupChunkTokens * wave_chunks;
    p.down_waves = (chunks + wave_chunks - 1) / wave_chunks;
    // An expert's rows in a wave are its items there, the last partial: at most rows / 128 + one an
    // expert a wave.
    const uint32_t partial = static_cast<uint32_t>(p.down_waves) * experts;
    p.down.x = n / 128 + (n < partial ? n : partial);
  }
  if (tiles != ExpertsW8a8Tiles::Down128 && gate_up128) {
    p.gate_up_rows = 128;
    p.gate_up_mbar = tiles != ExpertsW8a8Tiles::Rows128Barrier;
    p.gate_up_ahead = tiles == ExpertsW8a8Tiles::Rows128Ahead;
    p.gate_up_threads = kExpertsGateUp128Threads;
    p.gate_up = Grid{gate_up_blocks, items128, 1};
    if ((tiles == ExpertsW8a8Tiles::Rows128Split || tiles == ExpertsW8a8Tiles::Rows128Hybrid) &&
        experts_ctas_by_shared(d, kExpertsGateUpSplitSmemBytes) >= 1) {
      p.gate_up_fed = tiles == ExpertsW8a8Tiles::Rows128Split ? 16 : 8;
      p.gate_up_threads = kExpertsGateUpSplitThreads;
    }
  } else {
    p.gate_up = Grid{gate_up_blocks, 2 * items128, 1};
  }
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
// there); only an L2 that leaves most of the gathers to the DRAM makes the Rows form's fewer bytes pay. The plan
// weighs 1 and 2 alone (kUnionPlanRowsMax): the Rows form is GitHub #949's no-go, held for the owner's review (spec
// #954, decision G), so no card takes it by itself; IGNIS_FN_PROMPT_UNION=4 or 8 still names it, to measure it. 1
// below compute capability 12.0 (the full-rate rule: the forms' MMA accumulates in fp32).
inline constexpr int32_t kUnionPlanRowsMax = 2;
inline int32_t sparse_union_rows(const DeviceRecord &d) {
  if (d.major < 12) return 1;
  const double miss = kUnionMissShare * kUnionMissL2Bytes / static_cast<double>(d.l2_bytes);
  const double rate = miss * kUnionL2Bytes > kUnionDramBytes ? kUnionDramBytes / miss : kUnionL2Bytes;
  const bool rows_form = sparse_rows_ring(d) >= kSparseRowsRingMin;
  int32_t best = 0;
  double least = 0.0;
  for (int32_t i = 0; i < 4; ++i) {
    const int32_t rows = 1 << i;
    if (rows > kUnionPlanRowsMax || (rows > 2 && !rows_form)) break;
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

// GitHub #958, round 3: the down product's forms. Square: the 64 x 64 tile above, its K split over `split`
// CTAs (hc8_down_split), their partials summed by the tile's last CTA from global memory or, a split of
// kHc8Segments on a narrow call, across a cluster. Wide: 128 outputs and 128 or 64 rows a tile, one K
// sub-segment a CTA, the tile's kHc8Segments CTAs one cluster summing their partials across its shared
// memory (compute capability 9.0 and up), one CTA an SM (three 128-byte K stages: 96 or 72 KiB).
enum class Hc8DownForm : int32_t { Square = 0, Wide128 = 1, Wide64 = 2 };
inline constexpr int32_t kHc8WideOutputs = 128;

// What the runtime reports of the down kernels on the device, read beside the record: how many clusters of
// kHc8Segments CTAs each form runs at once (cudaOccupancyMaxActiveClusters; 0 below compute capability 9.0
// or with no image).
struct Hc8DownClusters {
  int32_t square = 0, wide128 = 0, wide64 = 0;
};

struct Hc8DownPlan {
  Hc8DownForm form = Hc8DownForm::Square;
  int32_t split = 1;     // CTAs a tile's K is split over (kHc8Segments for a wide form)
  bool cluster = false;  // the tile's CTAs one cluster, summing their partials in shared memory
};

// The shared-memory bytes a down CTA of a bm x bn tile moves for each byte of K it runs, its warps bm / 32 x 4:
// the stage written once (bm + bn), each warp's ldmatrix of its rows of A (4 x bm in all) and of B (bm / 32 x
// bn). Square 512, wide 128 x 128 1,280, wide 64 x 128 704, against 4,096, 16,384 and 8,192 MMA products.
constexpr int64_t hc8_down_smem_per_k(int32_t bm, int32_t bn) {
  return 5 * static_cast<int64_t>(bm) + static_cast<int64_t>(bn) + static_cast<int64_t>(bm / 32) * bn;
}

// The down form and split for a call of `rows` rows (rank x width, the codes' bytes a row): the one whose
// busiest SM moves the fewest bytes through its shared memory -- its CTAs on that SM, from the CTAs (or the
// clusters, `clusters`) the card runs at once, times the bytes each moves; a square split's last CTA adds its
// copy and read of the tile's kHc8Segments partials -- the square one on a tie, then the wide 64 x 128 one.
// The square form's split and cluster as hc8_down_split and #943 had them: a split of kHc8Segments sums
// across a cluster where every tile's cluster runs at once and the grid gives no SM two CTAs. A wide form
// only where every one of its clusters runs at once (one round: #958's timed session measured that, the
// 128 x 128 tile at 1,024 rows and the 64 x 128 one at 512 faster than the square one on the RTX 5090, 15.3
// and 9.3 us against 20.1 and 14.5; a card holding fewer clusters is not measured) and the rank is whole wide
// tiles.
inline Hc8DownPlan hc8_down_plan(const DeviceRecord &d, int32_t rows, int32_t rank, int32_t width,
                                 const Hc8DownClusters &clusters) {
  const int64_t sms = d.sms > 1 ? d.sms : 1;
  const auto ceil_div = [](int64_t a, int64_t b) { return (a + b - 1) / b; };
  Hc8DownPlan square;
  square.split = hc8_down_split(d, rows, rank);
  const int64_t tiles = static_cast<int64_t>(rank / kHc8DownOutputs) * ceil_div(rows, kHc8DownRows);
  const int64_t ctas = tiles * square.split;
  square.cluster = square.split == kHc8Segments && clusters.square > 0 && tiles <= clusters.square && ctas <= sms;
  int64_t best = ceil_div(ctas, sms) * (width / square.split) * hc8_down_smem_per_k(kHc8DownRows, kHc8DownOutputs);
  if (square.split > 1 && !square.cluster) best += 2 * kHc8Segments * kHc8DownRows * kHc8DownOutputs * 4;
  Hc8DownPlan plan = square;
  if (d.major < 9 || rank % kHc8WideOutputs != 0) return plan;
  const struct {
    Hc8DownForm form;
    int32_t bm, at_once;
  } wide[] = {{Hc8DownForm::Wide64, 64, clusters.wide64}, {Hc8DownForm::Wide128, 128, clusters.wide128}};
  for (const auto &w : wide) {
    const int64_t needed = static_cast<int64_t>(rank / kHc8WideOutputs) * ceil_div(rows, w.bm);
    if (w.at_once <= 0 || needed > w.at_once) continue;
    const int64_t cost = ceil_div(needed * kHc8Segments, sms) * (width / kHc8Segments) * hc8_down_smem_per_k(w.bm, kHc8WideOutputs);
    if (cost < best) {
      best = cost;
      plan.form = w.form;
      plan.split = kHc8Segments;
      plan.cluster = true;
    }
  }
  return plan;
}

// The kernels a prompt call's two products run on (flash_next/hc.cu picks them): fn_linear's, counted on its
// widest tile, the portable form's 128 x 128 (fp8_linear_portable_tile_grid), all that a card below compute
// capability 12.0 holds; hc_prefill.h's, whose down tile is below; hc_prompt8.h's 8-bit ones. GitHub #971: not
// on the tile the portable form picks, which would shorten a wave where its down then costs more a row: on 34
// SMs (#971's probe) 512 rows took 7.2 ms of 81 calls against 9.3 for 1,024.
enum class HcProducts : int32_t { Portable = 0, Prefill = 1, EightBit = 2 };
inline constexpr int32_t kHcPrefillDownRows = 32;
inline constexpr int32_t kHcPrefillDownOutputs = 64;

// The CTAs of the down product's launch on a wave of `rows` rows; the up product's has more. The 8-bit ones' on
// the square form: hc8_down_plan takes a wide one only where it leaves the busiest SM less work.
inline int64_t hc_down_ctas(const DeviceRecord &d, HcProducts products, int32_t rows, int32_t rank) {
  const auto ceil_div = [](int32_t a, int32_t b) { return static_cast<int64_t>((a + b - 1) / b); };
  switch (products) {
    case HcProducts::EightBit:
      return ceil_div(rank, kHc8DownOutputs) * ceil_div(rows, kHc8DownRows) * hc8_down_split(d, rows, rank);
    case HcProducts::Prefill:
      return ceil_div(rank, kHcPrefillDownOutputs) * ceil_div(rows, kHcPrefillDownRows);
    case HcProducts::Portable: break;
  }
  const Grid g =
      fp8_linear_portable_tile_grid(kFp8LinearTile128x128, false, static_cast<uint32_t>(rank), static_cast<uint32_t>(rows));
  return static_cast<int64_t>(g.x) * g.y;
}

// GitHub #958, round 3: the rows of a mix's prompt wave (hc.cu), the scratch the load plans holding
// kHcMixWaveRows (and the 8-bit kernels taking no more): the largest power of two up to it, 64 at least,
// whose bytes the wave's norm moves through the L2 -- the residual read and written, y, the codes and the
// normed rows, 60 KiB a row at Qwen4-35B-A3B's width -- fit the card's L2, so that the codes and normed rows
// it writes are still there when the products read them. A MoE block's combine operands, read and zeroed
// once, are not counted: on the RTX 5090, where with them a 1,024-row wave's 104 MiB pass its 96 MiB, #958's
// timed session had 512-row waves 15% slower after a combine than 1,024-row ones. GitHub #954: only where the
// down product of so short a wave still fills the card (fills_card), else kHcMixWaveRows, as where no wave
// fits or the L2 is not known: a launch that leaves SMs idle takes as long as one of more rows, so shorter waves
// only add launches. The RTX 3090's 6 MiB hold 64 rows, 2 CTAs of the portable down product's 128 x 128 tile on
// 82 SMs (hc_down_ctas counts that tile below compute capability 12.0 too, GitHub #971): 16 launches for one,
// and its prompts read at a third of the speed.
inline constexpr int32_t kHcMixWaveRows = 1024;
inline constexpr int32_t kHcMixWaveLeastRows = 64;
inline constexpr int64_t kHcWaveRowBytes = 60 * 1024;
inline int32_t hc_mix_wave_rows(const DeviceRecord &d, HcProducts products, int32_t rank) {
  int32_t wave = kHcMixWaveRows;
  while (wave > kHcMixWaveLeastRows && wave * kHcWaveRowBytes > d.l2_bytes) wave /= 2;
  const bool fits = wave * kHcWaveRowBytes <= d.l2_bytes;
  return fits && fills_card(d, static_cast<uint64_t>(hc_down_ctas(d, products, wave, rank))) ? wave : kHcMixWaveRows;
}

// GitHub #958, round 4: the up product's tile of 128 rows, on the down's activation codes. A tile holds
// kHc8UpRows x kHc8UpColumns outputs of each stream whatever its rows (64 x 32 or 128 x 16 hidden columns), so
// each warp runs the same MMAs and epilogue on either, two CTAs an SM; a half tile is 64 x 16 or 128 x 8.
inline constexpr int32_t kHc8UpWideRows = 128;
inline constexpr int32_t hc8_up_tile_columns(int32_t tile_rows) { return kHc8UpRows * kHc8UpColumns / tile_rows; }

// The up product's CTAs a row tile of `tile_rows` rows, each a contiguous run of the row tile's half tiles
// (GitHub #958): as many as fill the card's resident slots (two CTAs an SM, whose registers they fill), at most
// the row tile's columns. On a load whose prompts run `beside_copies` (the expert residency's) the fewest whose
// busiest runs no more half tiles than so, where those leave each copy CTA half its SM; where they do not, as
// many as before: a longer busiest CTA would cost every call made while no copy is in flight. A 1,024-row wave on
// the RTX 5090: 21 a row tile, 7 half tiles the busiest, and 19 do as well: 304 CTAs of the 332 slots beside a
// copy. The 336 took 24.7 us beside the copies against 18.5 alone, 4 of them in a second round.
inline int32_t hc8_up_groups(const DeviceRecord &d, int32_t rows, int32_t hidden, bool beside_copies,
                             int32_t tile_rows = kHc8UpRows) {
  const int32_t columns = hidden / hc8_up_tile_columns(tile_rows);
  const int32_t row_tiles = (rows + tile_rows - 1) / tile_rows;
  const int32_t sms = d.sms > 1 ? d.sms : 1;
  const int32_t slots = kHc8UpCtasPerSm * sms / row_tiles;
  const int32_t most = slots < 1 ? 1 : slots < columns ? slots : columns;
  if (!beside_copies) return most;
  const int32_t halves = 2 * columns;
  const int32_t busiest = (halves + most - 1) / most;
  const int32_t fewest = (halves + busiest - 1) / busiest;
  return fewest * row_tiles <= (kHc8UpCtasPerSm - 1) * sms + sms_beside_copy(d) ? fewest : most;
}

// GitHub #958, round 4: the half tiles the busiest CTA of an up call runs (each half tile the same work on
// either tile: 64 rows x 16 columns or 128 x 8), beside the copies or not.
inline int32_t hc8_up_busiest(const DeviceRecord &d, int32_t rows, int32_t hidden, int32_t tile_rows) {
  const int32_t halves = 2 * hidden / hc8_up_tile_columns(tile_rows);
  const int32_t groups = hc8_up_groups(d, rows, hidden, false, tile_rows);
  return (halves + groups - 1) / groups;
}

// GitHub #958, round 4: the rows of an up call's tile on the down's codes: 128 where it reads the weights
// fewer times than the 64-row tile (past one 64-row tile) and its busiest CTA runs no more half tiles; else
// 64. Hidden 2,048: 128 at a wave of 1,024 and of 512 rows on the RTX 5090 and on a 36-SM card; the bands
// alternate where the rows' tiles round the slots differently (RTX 5090: 64 at 257-320 and 385-448 rows).
inline int32_t hc8_up_rows(const DeviceRecord &d, int32_t rows, int32_t hidden) {
  return rows > kHc8UpRows &&
                 hc8_up_busiest(d, rows, hidden, kHc8UpWideRows) <= hc8_up_busiest(d, rows, hidden, kHc8UpRows)
             ? kHc8UpWideRows
             : kHc8UpRows;
}

// GitHub #960: the most CTAs an up launch that writes x's codes takes, CTAs that wait for each other (the
// plan's own grids take at most two an SM: 340 on the RTX 5090).
inline constexpr int32_t kHc8UpMaxCodesCtas = 1024;

// GitHub #960: whether an up call of `rows` rows over `groups` CTAs a row tile (0: hc8_up_groups') can
// write x's FP8 codes: each CTA of a row tile waits for the tile's others, so every CTA of the launch
// must be on the card at once, no more than `ctas_per_sm` (the kernel's occupancy, the runtime's figure)
// times its SMs, and no more than kHc8UpMaxCodesCtas. The plan's own grid always fits where two CTAs
// share an SM (at most two an SM over the row tiles, or one CTA a tile).
inline bool hc8_up_codes_fit(const DeviceRecord &d, int32_t rows, int32_t hidden, int32_t groups, int32_t ctas_per_sm,
                             bool beside_copies) {
  const int32_t count = groups > 0 ? groups : hc8_up_groups(d, rows, hidden, beside_copies);
  const int32_t grid = count * ((rows + kHc8UpRows - 1) / kHc8UpRows);
  return count >= 1 && grid <= ctas_per_sm * (d.sms > 1 ? d.sms : 1) && grid <= kHc8UpMaxCodesCtas;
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
// memory does not fit), no more than the rows' groups. On a load whose prompts run `beside_copies` (the expert
// residency's, where it does not hold every expert) the fewest whose busiest group walks no more rows than so,
// where the SMs the copies leave hold those (sms_beside_copy): the loop's CTA fills an SM's registers, so with
// one on every SM 8 of them waited for the copies' SMs and the wave took a second round, on the RTX 5090 a
// 1,024-row wave's mix after a combine 98 us beside the copies against 81 alone. 128 CTAs of 8 rows each take the
// mixes 8% less time there than 170 of 6 to 8, and 0.3% more with no copies. Where they do not fit (a 512-row
// wave on a 36-SM card: 8 rows the busiest on 36 CTAs, 10 on 28) it keeps every SM: the longer walk would cost
// every wave launched while no copy is in flight. A row's residual copied ahead (2) with nothing pending, its
// loads at its top (0) with something pending. One row ahead a group is 16 KiB of residual in
// flight, past the ~10 KB an SM's share of DRAM bandwidth times its latency asks on the RTX 5090 (10.5 GB/s
// an SM) and a 36-SM card at 448 GB/s (12.4 GB/s an SM) alike; with something pending the row's other operands
// must come ahead into registers, which the reductions' latency is hidden with: #958's timed session (RTX
// 5090), against the loads at the top, had the copy 1-9% faster on a plain mix and 1-5% slower after an
// inject or a combine, the registers ahead (1) slower on every 8-bit form.
inline HcRowLoopPlan hc_row_loop_plan(const DeviceRecord &d, int32_t ctas_per_sm, int32_t rows, bool pending,
                                      bool beside_copies) {
  HcRowLoopPlan p;
  if (ctas_per_sm <= 0 || rows <= 0) return p;
  const int64_t per_sm = static_cast<int64_t>(ctas_per_sm) * kHcRowLoopGroups;
  const int64_t room = (d.sms > 1 ? d.sms : 1) * per_sm;
  int64_t groups = rows < room ? rows : room;
  if (beside_copies) {
    const int64_t busiest = (rows + groups - 1) / groups;
    const int64_t fewest = (rows + busiest - 1) / busiest;
    if (fewest <= sms_beside_copy(d) * per_sm) groups = fewest;
  }
  p.ctas = static_cast<uint32_t>((groups + kHcRowLoopGroups - 1) / kHcRowLoopGroups);
  p.ahead = pending ? 0 : 2;
  return p;
}

}  // namespace ignis::launch_plan

#endif  // IGNIS_LAUNCH_PLAN_H
