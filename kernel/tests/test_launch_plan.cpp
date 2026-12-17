// GitHub #955 (spec #954): the launch plans of the prompt kernels spec #954 changes -- OURS. Each plan
// is a pure function of the device record (kernel/src/launch_plan.h): the QSA indexer's wave and its
// prompt score's grid, the dense products' 16-bit route (the tiled form's tile, the portable form's
// grid), their FP8 route's tile, the trellis experts' 8-bit prompt route, the QSA sparse attend's
// prompt forms, the hyper-connection mixes' 8-bit products (their down product's form, #958 round 3), their prompt
// norm's loop and their prompt wave (#958). Each is held here on two cards, the RTX 5090 (170 SMs, 96 MiB of L2) and a 36-SM card
// with 32 MiB of L2 (the RTX 5060 Ti's figures, the card spec #954 projects onto), at the shapes the
// stages run; every expected value is worked out by hand from the rule each plan states, and on the
// RTX 5090 it is the grid each kernel launched before #955, but the QSA indexer's wave and its score's
// grid, which #950 changed (their cases say from what).
//
// Pure host logic, built without any CUDA library (kernel/tests/CMakeLists.txt links nothing), so this
// test can create no CUDA context: it runs on a card another process holds, and on a host with none.

#include "launch_plan.h"

#include <algorithm>
#include <cstdio>
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace lp = ignis::launch_plan;

namespace {

int failures = 0;

void expect(bool ok, const std::string &label) {
  if (!ok) {
    std::fprintf(stderr, "  FAIL: %s\n", label.c_str());
    ++failures;
  }
}

// The two cards: SM count, L2 bytes, shared memory an SM, compute capability.
constexpr lp::DeviceRecord kRtx5090{170, 96ll << 20, 100 * 1024, 12, 0};
constexpr lp::DeviceRecord kCard36{36, 32ll << 20, 100 * 1024, 12, 0};

struct Card {
  const char *name;
  lp::DeviceRecord record;
};
constexpr Card kCards[] = {{"RTX 5090", kRtx5090}, {"36-SM card", kCard36}};
// Two cards below compute capability 9.0: an L2 that holds almost no wave, and the 36-SM card's L2.
constexpr Card kRtx3090{"RTX 3090", lp::DeviceRecord{82, 6ll << 20, 100 * 1024, 8, 6}};
constexpr Card kRtx4060Ti{"RTX 4060 Ti", lp::DeviceRecord{34, 32ll << 20, 100 * 1024, 8, 9}};

// The two MoE sets the 8-bit expert route is compiled for (kernel/include/ignis_moe.h's geometries).
constexpr lp::ExpertsW8a8Set kQwen4Experts{2048, 512, true, 256, 8};
constexpr lp::ExpertsW8a8Set kFlashNextExperts{2560, 640, false, 512, 10};

std::string at(const Card &card, const std::string &what) { return std::string(card.name) + ": " + what; }

// The QSA indexer. A prompt chunk's wave follows the card's L2 (GitHub #950): the largest power of two
// times one 64-row score tile whose footprint -- a row's scores (4 bytes a block), queries (1 KiB) and
// selection (2,051 tokens of 4 bytes), 4 x blocks + 9,228 bytes, and the lane's block keys (256 bytes a
// block) -- fits 7/8 of the L2 (RTX 5090: 88,080,384 bytes; the 36-SM card: 29,360,128), one tile where
// none does but one tile fits the whole L2, and the scratch's 256 rows where not even that fits (no wave then
// spares a read of DRAM: GitHub #954), at most the rows and what the scratch room holds (each of the queries' and the scores'
// buffers 256-byte aligned). The load's scratch keeps a 256-row wave at the load's bound. The prompt
// score's tile (round 2 of #950) is an overlapped one where the SM's shared memory holds its CTA -- its
// queries (1 KiB a row), two key stages (256 bytes a block) and the runtime's 1 KiB: the overlapped 64 x 32
// tile's 82,944 bytes on both cards' 100 KiB -- else the one with the most warps an SM (its warps times
// the CTAs the SM holds), the more rows on a tie. Its grid is one wave of CTAs: each row tile takes
// floor(SMs x CTAs an SM / row tiles) CTAs (at least one), each walking span = ceil(stages / that)
// stages of the tile's blocks. The CTAs an SM are the occupancy the runtime reports, an input.
void indexer_case() {
  constexpr int64_t kAny = int64_t{1} << 40;  // a scratch that holds any wave
  const struct {
    const Card &card;
    int32_t rows, blocks;
    int64_t room;
    int32_t wave;
    const char *what;
  } waves[] = {
      // ~254,000 tokens, 63,488 blocks: 263,180 bytes a row, keys 16,252,928.
      {kCards[0], 2048, 63488, kAny, 256, "253,952 tokens: 71,827,456 bytes left; 256 rows take 67,374,080, 512 do not"},
      {kCards[1], 2048, 63488, kAny, 64, "253,952 tokens: 13,107,200 left, less than one tile's 16,843,520: one tile"},
      // 65,536 tokens, 16,384 blocks: 74,764 a row, keys 4,194,304.
      {kCards[0], 2048, 16384, kAny, 1024, "65,536 tokens: 83,886,080 left; 1,024 rows take 76,558,336, 2,048 do not"},
      {kCards[1], 2048, 16384, kAny, 256, "65,536 tokens: 25,165,824 left; 256 rows take 19,139,584, 512 do not"},
      // 16,384 tokens, 4,096 blocks: 25,612 a row, keys 1,048,576.
      {kCards[0], 2048, 4096, kAny, 2048, "16,384 tokens: 87,031,808 left; the chunk's 2,048 rows take 52,453,376"},
      {kCards[1], 2048, 4096, kAny, 1024, "16,384 tokens: 28,311,552 left; 1,024 rows take 26,226,688, 2,048 do not"},
      // The scratch: one 256-row wave at 16,384 blocks (262,144 + 16,777,216 bytes) holds 256 rows, not 512.
      {kCards[0], 2048, 16384, 17039360, 256, "65,536 tokens in a scratch of one 256-row wave: 256"},
      // A lane's few rows: a verify pass's 16, a round's 4 lanes, a chunk's last 100.
      {kCards[0], 16, 63488, kAny, 16, "a verify pass's 16 rows: all of them"},
      {kCards[1], 4, 63488, kAny, 4, "a round's 4 rows: all of them"},
      {kCards[0], 100, 16384, kAny, 100, "a chunk's last 100 rows: all of them"},
      // 6 MiB of L2, 6,291,456 bytes, 7/8 of it 5,505,024.
      {kRtx3090, 2048, 4096, kAny, 128, "16,384 tokens: 4,456,448 left; 128 rows take 3,278,336, 256 do not"},
      {kRtx3090, 2048, 8192, kAny, 64, "32,768 tokens: 3,407,872 left; 64 rows take 2,687,744, 128 do not"},
      {kRtx3090, 2048, 16384, kAny, 256, "65,536 tokens: a tile and the keys, 8,979,200 bytes, pass the L2: the scratch's 256"},
      {kRtx3090, 2048, 63488, kAny, 256, "253,952 tokens, the keys alone past the L2: the scratch's 256"},
      {kRtx3090, 2048, 63488, 34000000, 128, "253,952 tokens in a scratch of 34,000,000 bytes: 128 of the 256"},
      {kRtx3090, 16, 63488, kAny, 16, "a verify pass's 16 rows: all of them"},
      // The L2 decides, not the compute capability: the 36-SM card's wave on the same 32 MiB.
      {kRtx4060Ti, 2048, 63488, kAny, 64, "253,952 tokens: one tile, as on the 36-SM card"},
      {kRtx4060Ti, 2048, 16384, kAny, 256, "65,536 tokens: 256, as on the 36-SM card"},
  };
  for (const auto &c : waves) {
    const int32_t got = lp::indexer_wave_rows(c.card.record, c.rows, c.blocks, 2051, c.room);
    expect(got == c.wave, at(c.card, std::string("indexer wave, ") + c.what + ": got " + std::to_string(got)));
  }
  // The tile: the overlapped 64 x 32 on both cards and on one of 228 KiB an SM; on a card of 64 KiB an SM
  // only the 32-row tile fits (one CTA, 8 warps). Without the overlapped form, the most warps an SM: 16
  // from the 64 x 64 tile on 100 KiB (the 32 x 32 tile's two CTAs tie, fewer rows).
  constexpr lp::DeviceRecord kSmall{36, 32ll << 20, 64 * 1024, 12, 0};
  constexpr lp::DeviceRecord kLarge{148, 126ll << 20, 228 * 1024, 12, 0};
  expect(lp::indexer_score_tile(kRtx5090) == lp::kIndexerScoreTile64x32Overlapped, "RTX 5090: indexer score tile");
  expect(lp::indexer_score_tile(kCard36) == lp::kIndexerScoreTile64x32Overlapped, "36-SM card: indexer score tile");
  expect(lp::indexer_score_tile(kSmall) == lp::kIndexerScoreTile32x32, "64 KiB an SM: indexer score tile");
  expect(lp::indexer_score_tile(kLarge) == lp::kIndexerScoreTile64x32Overlapped, "228 KiB an SM: indexer score tile");
  expect(lp::indexer_score_smem(lp::kIndexerScoreTile[lp::kIndexerScoreTile64x32]) == 81920, "64 x 32: 80 KiB");
  expect(lp::indexer_score_smem(lp::kIndexerScoreTile[lp::kIndexerScoreTile64x64]) == 98304, "64 x 64: 96 KiB");
  expect(lp::indexer_score_smem(lp::kIndexerScoreTile[lp::kIndexerScoreTile32x32]) == 49152, "32 x 32: 48 KiB");
  expect(lp::indexer_score_smem(lp::kIndexerScoreTile[lp::kIndexerScoreTile64x32Overlapped]) == 81920,
         "64 x 32 overlapped: 80 KiB");
  expect(lp::indexer_score_threads(lp::kIndexerScoreTile[lp::kIndexerScoreTile64x64]) == 512, "64 x 64: 16 warps");
  expect(lp::indexer_score_threads(lp::kIndexerScoreTile[lp::kIndexerScoreTile32x32]) == 256, "32 x 32: 8 warps");
  const struct {
    const Card &card;
    int32_t tile, ctas, rows, bound_blocks;
    uint32_t x, y;
    int32_t span;
    const char *what;
  } cases[] = {
      // The 64 x 32 tile (#931's, round 1's), one CTA an SM.
      // A 2,048-token chunk's last 256-row wave at 65,536 tokens: 16,384 blocks, 512 stages, 4 row tiles.
      {kCards[0], lp::kIndexerScoreTile64x32, 1, 256, 16384, 40, 4, 13, "65,536 tokens: 42 CTAs a tile, span ceil(512 / 42) = 13, 40 x 4 CTAs"},
      {kCards[1], lp::kIndexerScoreTile64x32, 1, 256, 16384, 9, 4, 57, "65,536 tokens: 9 CTAs a tile, span ceil(512 / 9) = 57, 9 x 4 CTAs"},
      // About 254,000 tokens: 63,500 blocks, 1,985 stages; #931's span (47) split a tile into 43, 172 CTAs.
      {kCards[0], lp::kIndexerScoreTile64x32, 1, 256, 63500, 42, 4, 48, "254,000 tokens: span ceil(1,985 / 42) = 48, 42 x 4 = 168 CTAs"},
      {kCards[1], lp::kIndexerScoreTile64x32, 1, 256, 63500, 9, 4, 221, "254,000 tokens: span ceil(1,985 / 9) = 221, 9 x 4 CTAs"},
      {kCards[1], lp::kIndexerScoreTile64x32, 1, 64, 63500, 36, 1, 56, "254,000 tokens, one tile: span ceil(1,985 / 36) = 56, 36 CTAs"},
      // 4,096 tokens: 1,024 blocks, 32 stages.
      {kCards[0], lp::kIndexerScoreTile64x32, 1, 256, 1024, 32, 4, 1, "4,096 tokens: span ceil(32 / 42) = 1, 32 x 4 CTAs"},
      {kCards[1], lp::kIndexerScoreTile64x32, 1, 256, 1024, 8, 4, 4, "4,096 tokens: span ceil(32 / 9) = 4, 8 x 4 CTAs"},
      // The plan's waves: 1,024 rows at 65,536 tokens, 2,048 at 16,384 (#931's span gave 176 and 192 CTAs).
      {kCards[0], lp::kIndexerScoreTile64x32, 1, 1024, 16384, 10, 16, 52, "1,024 rows at 65,536 tokens: span ceil(512 / 10) = 52, 10 x 16 CTAs"},
      {kCards[0], lp::kIndexerScoreTile64x32, 1, 2048, 4096, 5, 32, 26, "2,048 rows at 16,384 tokens: span ceil(128 / 5) = 26, 5 x 32 CTAs"},
      {kCards[1], lp::kIndexerScoreTile64x32, 1, 1024, 4096, 2, 16, 64, "1,024 rows at 16,384 tokens: span ceil(128 / 2) = 64, 2 x 16 CTAs"},
      // A wave's tail of 100 rows (2 row tiles) and one row with no block yet (one stage).
      {kCards[0], lp::kIndexerScoreTile64x32, 1, 100, 16384, 74, 2, 7, "a 100-row tail: span ceil(512 / 85) = 7, 74 x 2 CTAs"},
      {kCards[1], lp::kIndexerScoreTile64x32, 1, 1, 0, 1, 1, 1, "one row, no block: one stage, one CTA"},
      // The 64 x 64 tile, one CTA an SM: stages of 64 blocks, 993 at 63,500 blocks, 64 at 4,096.
      {kCards[0], lp::kIndexerScoreTile64x64, 1, 256, 63500, 42, 4, 24, "64 x 64, 254,000 tokens: span ceil(993 / 42) = 24, 42 x 4"},
      {kCards[1], lp::kIndexerScoreTile64x64, 1, 256, 63500, 9, 4, 111, "64 x 64, 254,000 tokens: span ceil(993 / 9) = 111, 9 x 4"},
      {kCards[0], lp::kIndexerScoreTile64x64, 1, 2048, 4096, 5, 32, 13, "64 x 64, 2,048 rows at 16,384: span ceil(64 / 5) = 13, 5 x 32"},
      // The 32 x 32 tile, two CTAs an SM: 8 row tiles in 256 rows, 340 (72) CTAs a wave.
      {kCards[0], lp::kIndexerScoreTile32x32, 2, 256, 63500, 42, 8, 48, "32 x 32, 254,000 tokens: 340 / 8 = 42, span ceil(1,985 / 42) = 48, 42 x 8"},
      {kCards[1], lp::kIndexerScoreTile32x32, 2, 256, 63500, 9, 8, 221, "32 x 32, 254,000 tokens: 72 / 8 = 9, span ceil(1,985 / 9) = 221, 9 x 8"},
  };
  for (const auto &c : cases) {
    const lp::IndexerScoreGrid g =
        lp::indexer_score_grid(c.card.record, c.ctas, lp::kIndexerScoreTile[c.tile], c.rows, c.bound_blocks);
    expect(g.x == c.x && g.y == c.y && g.span == c.span,
           at(c.card, std::string("indexer score, ") + c.what + ": got " + std::to_string(g.x) + " x " +
                          std::to_string(g.y) + ", span " + std::to_string(g.span)));
    expect(static_cast<int64_t>(g.x) * g.y <= std::max<int64_t>(static_cast<int64_t>(c.card.record.sms) * c.ctas, g.y),
           at(c.card, std::string("indexer score, ") + c.what + ": more CTAs than one wave"));
  }
}

// The dense products' 16-bit route. Its tiled form (#822) takes the largest tile no taller than twice
// the call's tokens whose grid gives the SMs at least 0.6 CTA each, else the smallest; tiles are
// tokens x outputs, 128 x 128, 64 x 64, 32 x 64. Its portable form runs 128 tokens x 128 outputs a
// CTA, 64 gate and 64 up outputs in the SwiGLU form, from compute capability 12.0; below it (GitHub #971) a
// single product takes the largest tile no taller than twice its tokens whose grid gives every SM a CTA, else
// the smallest, the SwiGLU form 128 x 128 still.
void fp8_linear_case() {
  const struct {
    const Card &card;
    uint32_t rows, tokens;
    int32_t tile;
    const char *what;
  } cases[] = {
      {kCards[0], 2048, 2048, lp::kFp8LinearTile128x128, "2,048 x 2,048: 256 tiles >= 102"},
      {kCards[1], 2048, 2048, lp::kFp8LinearTile128x128, "2,048 x 2,048: 256 tiles >= 21.6"},
      {kCards[0], 2048, 512, lp::kFp8LinearTile64x64, "512 tokens: 64 large tiles < 102, 256 middle"},
      {kCards[1], 2048, 512, lp::kFp8LinearTile128x128, "512 tokens: 64 large tiles >= 21.6"},
      {kCards[0], 512, 2048, lp::kFp8LinearTile64x64, "512 outputs: 64 large tiles < 102, 256 middle"},
      {kCards[1], 512, 2048, lp::kFp8LinearTile128x128, "512 outputs: 64 large tiles >= 21.6"},
      {kCards[0], 256, 1024, lp::kFp8LinearTile32x64, "the mix's down product: 16 and 64 tiles < 102"},
      {kCards[1], 256, 1024, lp::kFp8LinearTile64x64, "the mix's down product: 16 < 21.6 <= 64 tiles"},
      {kCards[0], 2048, 16, lp::kFp8LinearTile32x64, "16 tokens: both larger tiles taller than 32"},
      {kCards[1], 2048, 16, lp::kFp8LinearTile32x64, "16 tokens: both larger tiles taller than 32"},
  };
  for (const auto &c : cases) {
    const int32_t got = lp::fp8_linear_tile(c.card.record, c.rows, c.tokens);
    expect(got == c.tile, at(c.card, std::string("16-bit tiled tile, ") + c.what + ": got " + std::to_string(got)));
  }
  for (const Card &card : kCards) {
    const lp::Grid plain = lp::fp8_linear_portable_grid(card.record, false, 2048, 2048);
    expect(plain.x == 16 && plain.y == 16 && plain.z == 1, at(card, "16-bit portable, 2,048 x 2,048: 16 x 16"));
    const lp::Grid swiglu = lp::fp8_linear_portable_grid(card.record, true, 512, 2048);
    expect(swiglu.x == 8 && swiglu.y == 16 && swiglu.z == 1, at(card, "16-bit portable SwiGLU, 512 x 2,048: 8 x 16"));
    const lp::Grid tail = lp::fp8_linear_portable_grid(card.record, false, 2048, 9);
    expect(tail.x == 16 && tail.y == 1 && tail.z == 1, at(card, "16-bit portable, 9 tokens: 16 x 1"));
  }
  // GitHub #971: below compute capability 12.0 the portable form's single products take the largest tile whose
  // grid gives every SM a CTA (82 on the RTX 3090, 34 on the RTX 4060 Ti). The mix's down product, 256 outputs:
  // over 1,024 rows 16 tiles of 128 x 128, 64 of 64 x 64, 128 of 32 x 64; over 512 rows 8, 32 and 64.
  const struct {
    const Card &card;
    bool swiglu;
    uint32_t rows, tokens;
    int32_t tile;
    uint32_t x, y;
    const char *what;
  } portable[] = {
      {kRtx3090, false, 256, 1024, lp::kFp8LinearTile32x64, 4, 32, "the mix's down product: 16, 64 < 82 <= 128 tiles"},
      {kRtx4060Ti, false, 256, 1024, lp::kFp8LinearTile64x64, 4, 16, "the mix's down product: 16 < 34 <= 64 tiles"},
      {kRtx4060Ti, false, 256, 512, lp::kFp8LinearTile32x64, 4, 16, "the down product over 512 rows: 8, 32 < 34 <= 64"},
      {kRtx3090, false, 256, 512, lp::kFp8LinearTile32x64, 4, 16, "the down product over 512 rows: 64 tiles, the smallest"},
      {kRtx3090, false, 2048, 2048, lp::kFp8LinearTile128x128, 16, 16, "2,048 x 2,048: 256 tiles >= 82"},
      {kRtx3090, false, 512, 2048, lp::kFp8LinearTile64x64, 8, 32, "512 x 2,048: 64 < 82 <= 256 tiles"},
      {kRtx3090, false, 8192, 1024, lp::kFp8LinearTile128x128, 64, 8, "the mix's up product: 512 tiles >= 82"},
      {kRtx3090, false, 2048, 9, lp::kFp8LinearTile32x64, 32, 1, "9 tokens: both larger tiles taller than 18"},
      {kRtx3090, true, 512, 2048, lp::kFp8LinearTile128x128, 8, 16, "SwiGLU, 512 x 2,048: 128 x 128 always"},
      {kRtx3090, true, 64, 1024, lp::kFp8LinearTile128x128, 1, 8, "SwiGLU, 64 x 1,024: 128 x 128 always"},
      {kCards[0], false, 256, 1024, lp::kFp8LinearTile128x128, 2, 8, "compute capability 12.0: 128 x 128 as before"},
  };
  for (const auto &c : portable) {
    const int32_t tile = lp::fp8_linear_portable_tile(c.card.record, c.swiglu, c.rows, c.tokens);
    const lp::Grid g = lp::fp8_linear_portable_grid(c.card.record, c.swiglu, c.rows, c.tokens);
    expect(tile == c.tile && g.x == c.x && g.y == c.y && g.z == 1,
           at(c.card, std::string("16-bit portable, ") + c.what + ": got tile " + std::to_string(tile) + ", " +
                          std::to_string(g.x) + " x " + std::to_string(g.y)));
  }
  // The acceptance of #971: on both cards below compute capability 9.0 the down product's grid fills the card.
  for (const Card &card : {kRtx3090, kRtx4060Ti}) {
    const lp::Grid g = lp::fp8_linear_portable_grid(card.record, false, 256, 1024);
    expect(lp::fills_card(card.record, static_cast<uint64_t>(g.x) * g.y), at(card, "the mix's down product fills the card"));
  }
}

// GitHub #956: the 16-bit route's equal-share form. Units of 16 tokens by a column tile of 128 B rows;
// slots are SMs x the form's CTAs an SM (2 as the runtime reports for its 48 KiB of shared memory:
// 340 and 72). The band is the most whole passes of 8 groups whose x (32 x cols bytes a group) fits
// half the L2, at least 8, at most every group: half the L2 is 50,331,648 bytes on the RTX 5090 (768
// groups of 2,048 inputs, 384 of 4,096, 608 of 2,560, 256 of 6,144, 304 of 5,120), 16,777,216 on the
// 36-SM card (256, 128, 200). Whole passes: each column tile's 8-group passes in each band; `full` the
// whole waves of them (floor(passes / slots) x slots), then `rest` = units - 8 x full over min(rest,
// slots) share CTAs. The take rule (a single product), in 64ths of a pass at two CTAs an SM times the
// stages (cols / 32): the form, floor(passes / slots) x (64 x stages + 64), plus, where units are left,
// (32 + 4 x the largest share) x stages + 64, that share's 32 + 4 u taken x 41 / 64 (rounded down)
// where the share CTAs are no more than the SMs; the 128 x 128 tiles (where the tile rule picks them),
// (floor(tiles / slots) x 64 + the last wave's 64 if it has more tiles than SMs, 41 if fewer, 0 if
// none) x stages; a SwiGLU's portable form, ceil(its 64-output x 128-token CTAs / SMs) x 41 x stages.
// It takes the form where the form's is no larger; on a card of one CTA an SM every 41 is 64.
void fp8_linear_shares_case() {
  const struct {
    const Card &card;
    int32_t ctas_per_sm;
    uint32_t b_rows, cols, tokens;
    bool swiglu;
    int32_t ctas, full, band, rest_segments;
    bool takes;
    const char *what;
  } cases[] = {
      // The GDN's qkv alone at 2,048 tokens: 64 column tiles x 16 passes = 1,024; 3 waves (1,020), 32 units
      // left in the last column tile's last 32, a lone CTA each: 3 x 4,160 + (36 x 41 / 64 = 23) x 64 + 64 =
      // 14,016 against the tiles' 1,024 = 3 waves and 4 lone, (192 + 41) x 64 = 14,912.
      {kCards[0], 2, 8192, 2048, 2048, false, 1052, 1020, 128, 1, true, "GDN qkv, 2,048: 14,016 < 14,912"},
      // ... at 16,384: bands of 768 and 256, 8,192 passes, 24 waves (8,160), 256 left, two an SM: 24 x 4,160
      // + 36 x 64 + 64 = 102,208 against (24 x 64 + 41) x 64 = 100,928.
      {kCards[0], 2, 8192, 2048, 16384, false, 8416, 8160, 768, 1, false, "GDN qkv, 16,384: 102,208 > 100,928"},
      // ... on the 36-SM card at 2,048: 14 waves (1,008), 128 left over 72 (2 a share): 14 x 4,160 + 40 x 64
      // + 64 = 60,864 against 1,024 tiles = 14 waves and 16 lone, (896 + 41) x 64 = 59,968.
      {kCards[1], 2, 8192, 2048, 2048, false, 1080, 1008, 128, 1, false, "GDN qkv, 2,048: 60,864 > 59,968"},
      // The GDN's z at 2,048: 512 passes, a wave, 1,376 left from column tile 21's group 32 (11 segments),
      // 5 a share at most: 4,160 + 52 x 64 + 64 = 7,552 against 512 tiles, a wave and 172 > 170, 8,192.
      {kCards[0], 2, 4096, 2048, 2048, false, 680, 340, 128, 11, true, "GDN z, 2,048: 7,552 < 8,192"},
      // ... on the 36-SM card: 7 waves (504), 64 units left a CTA each (64 > 36: two an SM): 7 x 4,160 + 36
      // x 64 + 64 = 31,488 against 7 waves and 8 lone, (448 + 41) x 64 = 31,296.
      {kCards[1], 2, 4096, 2048, 2048, false, 568, 504, 128, 1, false, "GDN z, 2,048: 31,488 > 31,296"},
      // Flash-Next's GDN z (6,144 rows, 2,560 inputs, 80 stages) at 2,048: 768 passes, 2 waves (680), 704
      // left (3 a share): 2 x 5,184 + 44 x 80 + 64 = 13,952 against 2 waves and 88 lone, 169 x 80 = 13,520.
      {kCards[0], 2, 6144, 2560, 2048, false, 1020, 680, 128, 6, false, "Flash-Next GDN z, 2,048: 13,952 > 13,520"},
      // ... on the 36-SM card: 10 waves (720), 384 left (6 a share): 10 x 5,184 + 56 x 80 + 64 = 56,384
      // against 10 waves and 48 > 36, 704 x 80 = 56,320.
      {kCards[1], 2, 6144, 2560, 2048, false, 792, 720, 128, 3, false, "Flash-Next GDN z, 2,048: 56,384 > 56,320"},
      // The out projection (2,048 rows over 4,096 inputs, 128 stages) at 2,048 tokens: on the RTX 5090 no
      // whole wave, 2,048 units over 340 (7 a share at most): 60 x 128 + 64 = 7,744 against 256 tiles, 256 >
      // 170, 64 x 128 = 8,192.
      {kCards[0], 2, 2048, 4096, 2048, false, 340, 0, 128, 16, true, "GDN out, 2,048: 7,744 < 8,192"},
      // ... on the 36-SM card: 256 passes, 3 waves (216), 320 left (5 a share at most) from column tile 13's
      // group 64: 3 x 8,256 + 52 x 128 + 64 = 31,488 against 3 waves and 40 > 36, 256 x 128 = 32,768.
      {kCards[1], 2, 2048, 4096, 2048, false, 288, 216, 128, 3, true, "GDN out, 2,048: 31,488 < 32,768"},
      // ... at 4,096: a wave (340), 1,376 left: 8,256 + 52 x 128 + 64 = 14,976 against 128 x 128 = 16,384.
      {kCards[0], 2, 2048, 4096, 4096, false, 680, 340, 256, 6, true, "GDN out, 4,096: 14,976 < 16,384"},
      // ... on the 36-SM card: bands of 128, 7 waves (504), 64 left two an SM: 7 x 8,256 + 36 x 128 + 64 =
      // 62,464 against 7 waves and 8 lone, 489 x 128 = 62,592.
      {kCards[1], 2, 2048, 4096, 4096, false, 568, 504, 128, 1, true, "GDN out, 4,096: 62,464 < 62,592"},
      // The Flash-Next out projection's shape (2,560 rows over 6,144 inputs, 192 stages) at 2,048: no whole
      // wave, 2,560 units over 340 (8 a share): 64 x 192 + 64 = 12,352 against 320 > 170, 64 x 192 = 12,288.
      {kCards[0], 2, 2560, 6144, 2048, false, 340, 0, 128, 20, false, "Flash-Next out, 2,048: 12,352 > 12,288"},
      // The attention's k (512 rows) at 4,096 tokens: 128 tiles, lone; 1,024 units over 340 (4 a share):
      // 48 x 64 + 64 = 3,136 against 41 x 64 = 2,624. At 2,048 its 64 tiles are under 0.6 x 170: the 64 x 64
      // tile's call, not the form's.
      {kCards[0], 2, 512, 2048, 4096, false, 340, 0, 256, 4, false, "attention k, 4,096: 3,136 > 2,624"},
      {kCards[0], 2, 512, 2048, 2048, false, 340, 0, 128, 4, false, "attention k, 2,048: the 64 x 64 tile's call"},
      // The GDN's z at 512 tokens: 128 tiles, lone; 1,024 units (4 a share): 3,136 against 2,624.
      {kCards[0], 2, 4096, 2048, 512, false, 340, 0, 32, 32, false, "GDN z, 512: 3,136 > 2,624"},
      // The GDN's qkv at 129 tokens (9 groups: one whole pass and a group after it a column tile): 576 units
      // over 340 (2 a share): 40 x 64 + 64 = 2,624 against 128 lone tiles, 41 x 64 = 2,624: no larger.
      {kCards[0], 2, 8192, 2048, 129, false, 340, 0, 9, 128, true, "GDN qkv, 129: 2,624 = 2,624"},
      // The mix's up product (8,192 rows over 256 inputs, 8 stages) at 129 tokens: the same shares, 40 x 8 +
      // 64 = 384 against 41 x 8 = 328.
      {kCards[0], 2, 8192, 256, 129, false, 340, 0, 9, 128, false, "the mix's up product, 129: 384 > 328"},
      // ... at 1,024 tokens (its waves): a wave, 1,376 left: 576 + 52 x 8 + 64 = 1,056 against 128 x 8 = 1,024.
      {kCards[0], 2, 8192, 256, 1024, false, 680, 340, 64, 22, false, "the mix's up product, 1,024: 1,056 > 1,024"},
      // ... on the 36-SM card: 7 waves (504), 64 left: 7 x 576 + 36 x 8 + 64 = 4,384 against 489 x 8 = 3,912.
      {kCards[1], 2, 8192, 256, 1024, false, 568, 504, 64, 1, false, "the mix's up product, 1,024: 4,384 > 3,912"},
      // The shared expert's down (2,048 rows over 512 inputs, 16 stages) at 2,048: 2,048 units over 340 (7
      // a share): 60 x 16 + 64 = 1,024 against 64 x 16 = 1,024; at 8,192: 3 waves, 32 left lone: 3 x 1,088 +
      // 23 x 16 + 64 = 3,696 against 233 x 16 = 3,728.
      {kCards[0], 2, 2048, 512, 2048, false, 340, 0, 128, 16, true, "shared down, 2,048: 1,024 = 1,024"},
      {kCards[0], 2, 2048, 512, 8192, false, 1052, 1020, 512, 1, true, "shared down, 8,192: 3,696 < 3,728"},
      // The 27B's FP8 exception products (its output projection [5120][6144], 192 stages; its q
      // [6144][5120], 160) at 2,048 and 4,096 tokens.
      {kCards[0], 2, 5120, 6144, 2048, false, 680, 340, 128, 19, false, "27B output, 2,048: 24,704 > 24,576"},
      {kCards[0], 2, 6144, 5120, 2048, false, 1020, 680, 128, 6, false, "27B q, 2,048: 27,712 > 27,040"},
      {kCards[0], 2, 5120, 6144, 4096, false, 1360, 1020, 256, 9, true, "27B output, 4,096: 48,640 < 49,152"},
      {kCards[0], 2, 6144, 5120, 4096, false, 1700, 1360, 256, 6, true, "27B q, 4,096: 49,600 < 51,200"},
      // Qwen4-35B-A3B's GDN qkv|z|a|b in one launch (12,352 rows, 97 column tiles), which takes the form
      // whatever the rule says: at 2,048 tokens 1,552 passes.
      {kCards[0], 2, 12352, 2048, 2048, false, 1700, 1360, 128, 12, true, "GDN qkv|z|a|b, 2,048: 4 waves, 1,536 left"},
      {kCards[1], 2, 12352, 2048, 2048, false, 1584, 1512, 128, 3, false, "GDN qkv|z|a|b, 2,048: 21 waves, 320 left"},
      // At 16,384: bands of 768 and 256 (RTX 5090), 4 of 256 (36-SM card).
      {kCards[0], 2, 12352, 2048, 16384, false, 12580, 12240, 768, 6, false, "GDN qkv|z|a|b, 16,384: 36 waves, 1,408 left"},
      {kCards[1], 2, 12352, 2048, 16384, false, 12456, 12384, 256, 1, false, "GDN qkv|z|a|b, 16,384: 172 waves, 256 left"},
      // The shared expert's SwiGLU: 512 gate and 512 up rows, 8 column tiles; the portable form's 8 x 16
      // CTAs at 2,048 tokens (8 x 32 at 4,096, 8 x 1 at 16). RTX 5090, 2,048: 1,024 units over 340 (4 a
      // share): 48 x 64 + 64 = 3,136 against a wave of lone CTAs, 41 x 64 = 2,624.
      {kCards[0], 2, 1024, 2048, 2048, true, 340, 0, 128, 8, false, "shared gate|up, 2,048: 3,136 > 2,624"},
      // 36-SM card: a wave (72), 448 left (7 a share): 4,160 + 60 x 64 + 64 = 8,064 against 4 x 41 x 64 =
      // 10,496.
      {kCards[1], 2, 1024, 2048, 2048, true, 144, 72, 128, 4, true, "shared gate|up, 2,048: 8,064 < 10,496"},
      // RTX 5090, 4,096: 2,048 units over 340 (7 a share): 60 x 64 + 64 = 3,904 against 2 x 41 x 64 = 5,248;
      // 16 tokens: 8 units, 8 lone CTAs: 23 x 64 + 64 = 1,536 against 2,624.
      {kCards[0], 2, 1024, 2048, 4096, true, 340, 0, 256, 8, true, "shared gate|up, 4,096: 3,904 < 5,248"},
      {kCards[0], 2, 1024, 2048, 16, true, 8, 0, 1, 8, true, "shared gate|up, 16: 1,536 < 2,624"},
      // Narrow calls: the attention's q|k|v at 17 tokens (72 column tiles x 2 groups: no whole pass, a
      // segment of 2 groups a tile), a 32-row GDN gate at 9.
      {kCards[0], 2, 9216, 2048, 17, false, 144, 0, 2, 72, false, "QSA q|k|v, 17 tokens: 144 units, a CTA each"},
      {kCards[1], 2, 9216, 2048, 17, false, 72, 0, 2, 72, false, "QSA q|k|v, 17 tokens: a segment a CTA"},
      {kCards[0], 2, 32, 2048, 9, false, 1, 0, 1, 1, false, "a 32-row product at 9 tokens: one unit"},
      // Flash-Next's GDN in one launch (16,480 rows, 129 column tiles), and a card that holds one CTA an SM
      // (every pass lone: 57 waves of 64 x 80 + 64, 96 left, 3 a share, 44 x 80 + 64; the tiles' 57 waves and
      // 12 more tiles, 58 x 64 x 80).
      {kCards[0], 2, 16480, 2560, 16384, false, 16660, 16320, 608, 4, false, "Flash-Next GDN, 16,384: 48 waves, 1,536 left"},
      {kCards[1], 2, 16480, 2560, 16384, false, 16560, 16488, 200, 8, false, "Flash-Next GDN, 16,384: bands of 200"},
      {kCards[1], 1, 16480, 2560, 2048, false, 2088, 2052, 128, 1, false,
       "Flash-Next GDN, 2,048, a CTA an SM: 299,072 > 296,960"},
  };
  for (const auto &c : cases) {
    const lp::Fp8SharesPlan p = lp::fp8_linear_shares_plan(c.card.record, c.ctas_per_sm, c.b_rows, c.cols, c.tokens, c.swiglu);
    expect(p.ctas == c.ctas && static_cast<int32_t>(p.layout.full) == c.full &&
               static_cast<int32_t>(p.layout.band) == c.band &&
               static_cast<int32_t>(p.layout.rest_segments) == c.rest_segments && p.takes == c.takes,
           at(c.card, std::string("16-bit equal shares, ") + c.what + ": got " + std::to_string(p.ctas) + " CTAs, " +
                          std::to_string(p.layout.full) + " a pass, bands of " + std::to_string(p.layout.band) + ", " +
                          std::to_string(p.layout.rest_segments) + " segments left" + (p.takes ? ", taken" : ", not taken")));
  }

  // The shares, worked by hand. The out projection at 2,048 tokens on the 36-SM card: the rest's 320 units
  // are column tile 13's groups 64..127 (units 1,728..1,791), tile 14's and tile 15's (1,792..2,047); 69
  // spare CTAs, so the CTAs before the second segment are 1 + floor(64 x 69 / 320) = 14, before the
  // third 2 + floor(192 x 69 / 320) = 43: shares 216..229 split 64 units over 14 (4 or 5), 230..258 and
  // 259..287 128 units over 29 (4 or 5).
  const struct {
    const Card &card;
    uint32_t b_rows, cols, tokens, cta, begin, end;
  } shares[] = {
      {kCards[1], 2048, 4096, 2048, 215, 1720, 1728},  // the last whole pass
      {kCards[1], 2048, 4096, 2048, 216, 1728, 1732},  // 64 x 1 / 14 = 4
      {kCards[1], 2048, 4096, 2048, 229, 1787, 1792},  // 64 x 13 / 14 = 59
      {kCards[1], 2048, 4096, 2048, 230, 1792, 1796},  // 128 x 1 / 29 = 4
      {kCards[1], 2048, 4096, 2048, 287, 2043, 2048},  // 1,920 + 128 x 28 / 29 = 2,043
      // On the RTX 5090 the 2,048 units are 16 segments of 128 over 340 CTAs, 324 spare: segment i's first
      // CTA is i + floor(128 i x 324 / 2,048), 21 or 22 a segment (6 or 7 units, 5 or 6).
      {kCards[0], 2048, 4096, 2048, 0, 0, 6},     // 128 x 1 / 21 = 6
      {kCards[0], 2048, 4096, 2048, 20, 121, 128},  // 128 x 20 / 21 = 121
      {kCards[0], 2048, 4096, 2048, 21, 128, 134},  // segment 1's 21 CTAs, to 2 + floor(256 x 324 / 2,048) = 42
      {kCards[0], 2048, 4096, 2048, 339, 2042, 2048},  // segment 15's 22 from 15 + floor(1,920 x 324 / 2,048) = 318
  };
  for (const auto &c : shares) {
    const lp::Fp8SharesPlan p = lp::fp8_linear_shares_plan(c.card.record, 2, c.b_rows, c.cols, c.tokens, false);
    uint32_t begin = 0, end = 0;
    lp::fp8_shares_cta(p.layout, c.cta, begin, end);
    expect(begin == c.begin && end == c.end,
           at(c.card, "16-bit equal shares, out at 2,048, CTA " + std::to_string(c.cta) + ": got [" + std::to_string(begin) +
                          ", " + std::to_string(end) + ")"));
  }

  // Every CTA of every plan, walked: each (column tile, group) taken once (a unit twice would add a
  // residual twice, one missed would leave its outputs unwritten), a full CTA one whole pass, a pass
  // within one column tile and one band, never across the last band's whole passes and its groups after
  // them; where the rest's segments are no more than its CTAs, a share one segment's (its passes on one
  // column tile, one band and one side of that line, groups in a row), the shares of a segment within a
  // unit of each other and none past ceil(rest / (shares - segments)) units.
  const struct {
    const Card &card;
    int32_t ctas_per_sm;
    uint32_t b_rows, cols, tokens;
    bool swiglu;
  } walks[] = {
      {kCards[0], 2, 8192, 2048, 2048, false},   {kCards[1], 2, 8192, 2048, 2048, false},
      {kCards[0], 2, 4096, 2048, 2048, false},   {kCards[1], 2, 4096, 2048, 4096, false},
      {kCards[0], 2, 2048, 4096, 2048, false},   {kCards[1], 2, 2048, 4096, 2048, false},
      {kCards[0], 2, 2048, 4096, 4096, false},   {kCards[1], 2, 2048, 4096, 4096, false},
      {kCards[0], 2, 12352, 2048, 2048, false},  {kCards[1], 2, 12352, 2048, 2048, false},
      {kCards[0], 2, 12352, 2048, 16384, false}, {kCards[1], 2, 12352, 2048, 16384, false},
      {kCards[0], 2, 9216, 2048, 129, false},    {kCards[1], 2, 9216, 2048, 17, false},
      {kCards[0], 2, 1024, 2048, 2048, true},    {kCards[1], 2, 1024, 2048, 4096, true},
      {kCards[0], 2, 6144, 2560, 2048, false},   {kCards[1], 1, 16480, 2560, 2048, false},
      // Tokens that are no whole number of passes: 1,000 (63 groups, 7 past the whole passes), 3,000 on
      // the 36-SM card's bands of 128 inputs of 4,096 (188 groups: a band of 128, then 56 in whole passes
      // and 4 after them), a call of 33 rows at 9 tokens, and 97 column tiles of one group on 72 slots
      // (more segments than CTAs).
      {kCards[0], 2, 8192, 2048, 1000, false},   {kCards[1], 2, 2048, 4096, 3000, false},
      {kCards[1], 2, 33, 2048, 9, false},        {kCards[1], 2, 12352, 2048, 16, false},
      {kCards[0], 1, 5000, 3072, 777, false},
  };
  for (const auto &w : walks) {
    const lp::Fp8SharesPlan p = lp::fp8_linear_shares_plan(w.card.record, w.ctas_per_sm, w.b_rows, w.cols, w.tokens, w.swiglu);
    const lp::Fp8SharesLayout &l = p.layout;
    const std::string label = at(w.card, "16-bit equal shares walked, " + std::to_string(w.b_rows) + " B rows x " +
                                             std::to_string(w.tokens) + " tokens over " + std::to_string(w.ctas_per_sm) +
                                             " CTA(s) an SM");
    const uint32_t tiles = (w.b_rows + 127) / 128, groups = (w.tokens + 15) / 16;
    const uint32_t last_band = (groups - 1) / l.band, last_whole = last_band * l.band + l.last / 8 * 8;
    std::vector<int> taken(static_cast<size_t>(tiles) * groups, 0);
    const bool one_segment = l.rest_segments <= l.shares;
    uint32_t largest = 0;
    // A segment's shares, by (tile, band, past the last whole pass): their smallest and largest.
    std::map<std::tuple<uint32_t, uint32_t, bool>, std::pair<uint32_t, uint32_t>> segment_sizes;
    bool ok = p.ctas > 0 && static_cast<uint32_t>(p.ctas) == l.full + l.shares;
    for (uint32_t cta = 0; ok && cta < static_cast<uint32_t>(p.ctas); ++cta) {
      uint32_t begin = 0, end = 0;
      lp::fp8_shares_cta(l, cta, begin, end);
      uint32_t passes = 0, tile = 0, band = 0, next = 0;
      bool past = false;
      for (uint32_t u = begin; ok && u < end;) {
        const lp::Fp8SharesPass s = lp::fp8_shares_pass(l, u, end);
        ok = s.count >= 1 && s.count <= 8 && s.tile < tiles && s.group + s.count <= groups &&
             s.group / l.band == (s.group + s.count - 1) / l.band &&
             (s.group >= last_whole || s.group + s.count <= last_whole);
        for (uint32_t g = 0; ok && g < s.count; ++g) ++taken[static_cast<size_t>(s.tile) * groups + s.group + g];
        if (passes > 0 && cta >= l.full && one_segment) {
          ok = ok && s.tile == tile && s.group / l.band == band && (s.group >= last_whole) == past && s.group == next;
        }
        tile = s.tile;
        band = s.group / l.band;
        past = s.group >= last_whole;
        next = s.group + s.count;
        ++passes;
        u += s.count;
      }
      if (cta < l.full) {
        ok = ok && end - begin == 8 && passes == 1;
      } else if (ok && end > begin) {
        largest = std::max(largest, end - begin);
        if (one_segment) {
          auto it = segment_sizes.find({tile, band, past});
          if (it == segment_sizes.end()) {
            segment_sizes[{tile, band, past}] = {end - begin, end - begin};
          } else {
            it->second.first = std::min(it->second.first, end - begin);
            it->second.second = std::max(it->second.second, end - begin);
          }
        }
      }
    }
    for (size_t i = 0; ok && i < taken.size(); ++i) ok = taken[i] == 1;
    if (ok && one_segment) {
      for (const auto &s : segment_sizes) ok = ok && s.second.second - s.second.first <= 1;
      if (l.shares > l.rest_segments) ok = ok && largest <= (l.rest + l.shares - l.rest_segments - 1) / (l.shares - l.rest_segments);
    }
    expect(ok, label);
  }
}

// The dense products' FP8 route (#941): the tile rule of the 16-bit tiled form (0.6 CTA an SM, no taller
// than twice the tokens) over 128 x 128, 64 x 64 and 32 x 64; 128 x 128 tiles no more than the SMs take
// 128-byte stages, on 128 x 112 where its tiles are no more than the SMs either; a 128-byte-stage tile
// falls back to 128 x 128 where the call's inputs are not a multiple of 128. The cases are the prompt
// FP8 test's (test_flash_next_prompt_fp8.cu, the tile rule on 170 and 36 SMs), plus the inputs' rule.
void fp8_gemm_case() {
  const struct {
    const Card &card;
    uint32_t tokens, rows;
    uint32_t tile;
  } cases[] = {
      {kCards[0], 2048, 1024, IGNIS_IMAGE_TILE_128X112_K128},  // 16 x 8 = 128 tiles >= 102, <= 170; 16 x 10 = 160
      {kCards[0], 4096, 1024, IGNIS_IMAGE_TILE_128X128},       // 256 > 170
      {kCards[0], 8192, 1024, IGNIS_IMAGE_TILE_128X128},       // 512
      {kCards[0], 1024, 1024, IGNIS_IMAGE_TILE_64X64},         // 64, then 256
      {kCards[0], 512, 1024, IGNIS_IMAGE_TILE_64X64},          // 32, then 128
      {kCards[0], 128, 1024, IGNIS_IMAGE_TILE_32X64},          // 8, 32: none fills, the smallest
      {kCards[0], 9, 1024, IGNIS_IMAGE_TILE_32X64},            // both others taller than 18 tokens
      {kCards[0], 2048, 2048, IGNIS_IMAGE_TILE_128X128},       // 256 > 170
      {kCards[0], 1272, 2048, IGNIS_IMAGE_TILE_128X128_K128},  // 10 x 16 = 160; 10 x 19 = 190 > 170
      {kCards[0], 1024, 2048, IGNIS_IMAGE_TILE_128X112_K128},  // 8 x 16 = 128; 8 x 19 = 152
      {kCards[0], 512, 2048, IGNIS_IMAGE_TILE_64X64},          // 64, then 256
      {kCards[0], 128, 2048, IGNIS_IMAGE_TILE_32X64},          // 16, 64
      {kCards[1], 2048, 1024, IGNIS_IMAGE_TILE_128X128},       // 128 >= 21.6, > 36
      {kCards[1], 512, 1024, IGNIS_IMAGE_TILE_128X128_K128},   // 32 <= 36; 4 x 10 = 40 > 36
      {kCards[1], 256, 1024, IGNIS_IMAGE_TILE_64X64},          // 16, then 64
      {kCards[1], 128, 1024, IGNIS_IMAGE_TILE_64X64},          // 8, then 32
      {kCards[1], 128, 2048, IGNIS_IMAGE_TILE_64X64},          // 16, then 64
      {kCards[1], 2048, 2048, IGNIS_IMAGE_TILE_128X128},       // 256
  };
  for (const auto &c : cases) {
    const uint32_t got = lp::fp8_gemm_tile(c.card.record, c.tokens, c.rows, 2048);
    expect(got == c.tile, at(c.card, "FP8 tile at " + std::to_string(c.tokens) + " x " + std::to_string(c.rows) +
                                         ": " + std::to_string(c.tile) + ", got " + std::to_string(got)));
  }
  // Inputs not a multiple of 128 (2,112 = 33 x 64) keep the 64-byte stages of 128 x 128.
  expect(lp::fp8_gemm_tile(kRtx5090, 2048, 1024, 2112) == IGNIS_IMAGE_TILE_128X128,
         "RTX 5090: FP8 tile at 2,048 x 1,024 over 2,112 inputs: 128 x 128");
  expect(lp::fp8_gemm_tile(kCard36, 512, 1024, 2112) == IGNIS_IMAGE_TILE_128X128,
         "36-SM card: FP8 tile at 512 x 1,024 over 2,112 inputs: 128 x 128");
  expect(lp::fp8_gemm_tile(kRtx5090, 512, 1024, 2112) == IGNIS_IMAGE_TILE_64X64,
         "RTX 5090: FP8 tile at 512 x 1,024 over 2,112 inputs: 64 x 64, the inputs' rule leaves it");
}

// GitHub #957: a long plain product's tile (fp8_gemm_tile's `plain`, at least 2,048 inputs): the default
// 128 x 256 where its grid gives the SMs at least 0.6 CTA each, there 128 x 128 on 128-byte stages where
// that grid's last round fills the SMs at least 1.1 times as well (a grid's fill: its tiles over its
// rounds x SMs, one CTA an SM each), else the rule above; at Qwen4-35B-A3B's five dense prompt products
// (qkv and q 8,192 outputs, z 4,096, out and o 2,048) and the chunks they run. A shorter plain product
// and the SwiGLU keep the rule above.
void fp8_gemm_long_case() {
  const struct {
    const Card &card;
    uint32_t tokens, rows;
    uint32_t tile;
  } cases[] = {
      {kCards[0], 2048, 8192, IGNIS_IMAGE_TILE_128X128_K128},  // 512 tiles: 4 rounds, 0.753; 1,024: 7, 0.860 (1.14)
      {kCards[0], 2048, 4096, IGNIS_IMAGE_TILE_128X256},       // 256: 2, 0.753; 512: 4, 0.753
      {kCards[0], 2048, 2048, IGNIS_IMAGE_TILE_128X256},       // 128 >= 102: 1, 0.753; 256: 2, 0.753
      {kCards[0], 4096, 8192, IGNIS_IMAGE_TILE_128X256},       // 1,024: 7, 0.860; 2,048: 13, 0.927 (1.08)
      {kCards[0], 4096, 4096, IGNIS_IMAGE_TILE_128X128_K128},  // 512: 0.753; 1,024: 0.860
      {kCards[0], 4096, 2048, IGNIS_IMAGE_TILE_128X256},       // 256: 0.753; 512: 0.753
      {kCards[0], 8192, 2048, IGNIS_IMAGE_TILE_128X128_K128},  // 512: 0.753; 1,024: 0.860
      {kCards[0], 8192, 4096, IGNIS_IMAGE_TILE_128X256},       // 1,024: 0.860; 2,048: 0.927
      {kCards[0], 16384, 2048, IGNIS_IMAGE_TILE_128X256},      // 1,024: 0.860; 2,048: 0.927
      {kCards[0], 512, 4096, IGNIS_IMAGE_TILE_128X112_K128},   // 64 < 102: the rule above
      {kCards[0], 512, 2048, IGNIS_IMAGE_TILE_64X64},          // 32 < 102: the rule above
      {kCards[0], 32, 8192, IGNIS_IMAGE_TILE_64X64},           // 128 taller than 64 tokens: the rule above
      {kCards[1], 2048, 8192, IGNIS_IMAGE_TILE_128X256},       // 512: 15 rounds, 0.948; 1,024: 29, 0.981 (1.03)
      {kCards[1], 2048, 4096, IGNIS_IMAGE_TILE_128X256},       // 256: 8, 0.889; 512: 15, 0.948 (1.07)
      {kCards[1], 2048, 2048, IGNIS_IMAGE_TILE_128X256},       // 128: 4, 0.889; 256: 8, 0.889
      {kCards[1], 4096, 8192, IGNIS_IMAGE_TILE_128X256},       // 1,024: 29, 0.981; 2,048: 57, 0.998
      {kCards[1], 4096, 4096, IGNIS_IMAGE_TILE_128X256},       // 512: 0.948; 1,024: 0.981
      {kCards[1], 4096, 2048, IGNIS_IMAGE_TILE_128X256},       // 256: 0.889; 512: 0.948
      {kCards[1], 512, 2048, IGNIS_IMAGE_TILE_128X256},        // 32 >= 21.6: 1, 0.889; 64: 2, 0.889
  };
  for (const auto &c : cases) {
    const uint32_t got = lp::fp8_gemm_tile(c.card.record, c.tokens, c.rows, 2048, true);
    expect(got == c.tile, at(c.card, "long FP8 tile at " + std::to_string(c.tokens) + " x " + std::to_string(c.rows) +
                                         ": " + std::to_string(c.tile) + ", got " + std::to_string(got)));
  }
  // The rule above where the product is shorter (the shared expert's down, 512 inputs) or not plain (the
  // shared expert's SwiGLU, 2,048 inputs): 128 x 128 at 2,048 x 2,048 on the RTX 5090, 128 x 112 at 1,024.
  expect(lp::fp8_gemm_tile(kRtx5090, 2048, 2048, 512, true) == IGNIS_IMAGE_TILE_128X128,
         "RTX 5090: a plain product of 512 inputs at 2,048 x 2,048 keeps the rule above: 128 x 128");
  expect(lp::fp8_gemm_tile(kRtx5090, 2048, 1024, 2048, false) == IGNIS_IMAGE_TILE_128X112_K128,
         "RTX 5090: the SwiGLU at 2,048 x 1,024 keeps the rule above: 128 x 112");
  expect(lp::fp8_gemm_tile(kRtx5090, 2048, 8192, 2112, true) == IGNIS_IMAGE_TILE_128X128,
         "RTX 5090: a long product's 128-byte-stage pick over 2,112 inputs falls back to 128 x 128");
}

// GitHub #957, round 2: the FP8 GEMM's persistent form. Its ring holds as many 64-byte stages of 128 A
// rows and 256 B rows (24,576 bytes, a full and an empty barrier of 8 bytes each) as an SM's shared
// memory holds beside a tile's scales (128 x 4 + 256 x 2 = 1,024 bytes), the multiplying warps' release
// words (8 x 4 bytes, spec #954) and the 1,024 bytes CUDA reserves a CTA, its own and a copy CTA's beside
// it (GitHub #956), at most 8, none below 2: on 100 KiB (102,400 bytes) 4 x 24,592 + 1,024 + 32 = 99,424
// bytes, and a fifth stage would take 124,016. Its grid is a CTA for each SM (the
// occupancy the runtime reports for 99,424 bytes: one), no more than the call's work: its tiles of 128
// tokens x 256 outputs in stride, its 32-output slabs of each 128-token tile balanced. Where the long
// product's own rule takes a call (above), the persistent form, on a card whose ring holds two stages and
// where the kernel runs: balanced where a CTA's share of the slabs is at least 16 (two default tiles), in
// stride below it; elsewhere, and with no occupancy, the rule above.
void fp8_gemm_persistent_case() {
  for (const Card &card : kCards) {
    expect(lp::fp8_persistent_stages(card.record) == 4, at(card, "the persistent ring holds 4 stages"));
    expect(lp::fp8_persistent_smem(4) == 99424, at(card, "4 stages, the scales and the release words take 99,424 bytes"));
  }
  constexpr lp::DeviceRecord kSmem228{170, 96ll << 20, 228 * 1024, 12, 0};
  constexpr lp::DeviceRecord kSmem48{170, 96ll << 20, 48 * 1024, 12, 0};
  expect(lp::fp8_persistent_stages(kSmem228) == 8, "228 KiB an SM: 9 stages would fit (224,432 bytes), 8 at most");
  expect(lp::fp8_persistent_stages(kSmem48) == 0, "48 KiB an SM: one stage (27,696 bytes with the reserves), none");
  const struct {
    const Card &card;
    uint32_t tokens, rows;
    bool balanced;
    uint32_t work, ctas;
  } cases[] = {
      {kCards[0], 2048, 8192, true, 4096, 170},   // 16 token tiles x 256 slabs: 24.1 slabs a CTA
      {kCards[0], 2048, 4096, true, 2048, 170},   // 16 x 128
      {kCards[0], 2048, 2048, true, 1024, 170},   // 16 x 64
      {kCards[0], 4096, 8192, true, 8192, 170},   // 32 x 256
      {kCards[0], 4096, 2048, true, 2048, 170},   // 32 x 64
      {kCards[0], 2048, 8192, false, 512, 170},   // 16 x 32 tiles
      {kCards[0], 2048, 2048, false, 128, 128},   // 16 x 8: fewer tiles than SMs
      {kCards[0], 9, 2048, true, 64, 64},         // one token tile x 64 slabs
      {kCards[1], 2048, 8192, true, 4096, 36},    // 113.8 slabs a CTA
      {kCards[1], 4096, 2048, true, 2048, 36},
      {kCards[1], 9, 2048, true, 64, 36},
  };
  for (const auto &c : cases) {
    const lp::Fp8PersistentPlan p = lp::fp8_persistent_plan(c.card.record, 1, c.tokens, c.rows, c.balanced);
    expect(p.stages == 4 && p.smem == 99424 && p.work == c.work && p.ctas == c.ctas,
           at(c.card, std::string("persistent ") + (c.balanced ? "balanced" : "in stride") + " at " +
                          std::to_string(c.tokens) + " x " + std::to_string(c.rows) + ": work " + std::to_string(c.work) +
                          ", " + std::to_string(c.ctas) + " CTAs; got " + std::to_string(p.work) + ", " +
                          std::to_string(p.ctas) + " (" + std::to_string(p.stages) + " stages)"));
  }
  expect(lp::fp8_persistent_plan(kRtx5090, 0, 2048, 8192, true).ctas == 0, "no occupancy: no persistent launch");
  expect(lp::fp8_persistent_plan(kSmem48, 1, 2048, 8192, true).ctas == 0, "a ring of fewer than 2 stages: none");
  // The tile at the five products' shapes, the kernel running one CTA an SM: a share of the slabs (16
  // token tiles at 2,048 rows, 32 at 4,096, x 256, 128 or 64 slabs) over 170 CTAs against 16 x 170 = 2,720,
  // over 36 against 576.
  const struct {
    const Card &card;
    uint32_t tokens, rows;
    uint32_t tile;
  } walks[] = {
      {kCards[0], 2048, 8192, IGNIS_IMAGE_TILE_PERSISTENT_BALANCED},  // 4,096 slabs >= 2,720: 24.1 a CTA
      {kCards[0], 2048, 4096, IGNIS_IMAGE_TILE_PERSISTENT},           // 2,048 < 2,720: 12.05
      {kCards[0], 2048, 2048, IGNIS_IMAGE_TILE_PERSISTENT},           // 1,024: 6.02
      {kCards[0], 4096, 8192, IGNIS_IMAGE_TILE_PERSISTENT_BALANCED},  // 8,192: 48.2
      {kCards[0], 4096, 4096, IGNIS_IMAGE_TILE_PERSISTENT_BALANCED},  // 4,096: 24.1
      {kCards[0], 4096, 2048, IGNIS_IMAGE_TILE_PERSISTENT},           // 2,048: 12.05
      {kCards[1], 2048, 8192, IGNIS_IMAGE_TILE_PERSISTENT_BALANCED},  // 4,096 >= 576: 113.8
      {kCards[1], 2048, 4096, IGNIS_IMAGE_TILE_PERSISTENT_BALANCED},  // 2,048: 56.9
      {kCards[1], 2048, 2048, IGNIS_IMAGE_TILE_PERSISTENT_BALANCED},  // 1,024: 28.4
      {kCards[1], 4096, 8192, IGNIS_IMAGE_TILE_PERSISTENT_BALANCED},  // 8,192: 227.6
      {kCards[1], 4096, 4096, IGNIS_IMAGE_TILE_PERSISTENT_BALANCED},
      {kCards[1], 4096, 2048, IGNIS_IMAGE_TILE_PERSISTENT_BALANCED},  // 2,048: 56.9
  };
  for (const auto &w : walks) {
    const uint32_t got = lp::fp8_gemm_tile(w.card.record, w.tokens, w.rows, w.rows == 2048 ? 4096 : 2048, true, 1);
    expect(got == w.tile, at(w.card, "the persistent form at " + std::to_string(w.tokens) + " x " +
                                         std::to_string(w.rows) + ": " + std::to_string(w.tile) + ", got " +
                                         std::to_string(got)));
  }
  expect(lp::fp8_gemm_tile(kRtx5090, 2048, 8192, 2112, true, 1) == IGNIS_IMAGE_TILE_PERSISTENT_BALANCED,
         "RTX 5090: over 2,112 inputs too (64-byte stages)");
  expect(lp::fp8_gemm_tile(kCard36, 512, 2048, 2048, true, 1) == IGNIS_IMAGE_TILE_PERSISTENT,
         "36-SM card: 512 x 2,048, the long rule's own (32 tiles >= 21.6), 256 slabs < 576: in stride");
  expect(lp::fp8_gemm_tile(kRtx5090, 512, 2048, 2048, true, 1) == IGNIS_IMAGE_TILE_64X64,
         "RTX 5090: 512 x 2,048 keeps the rule above (32 tiles < 102): 64 x 64");
  expect(lp::fp8_gemm_tile(kRtx5090, 2048, 8192, 2048, true, 0) == IGNIS_IMAGE_TILE_128X128_K128,
         "RTX 5090: no occupancy, 2,048 x 8,192: the long rule's 128 x 128 on 128-byte stages");
  expect(lp::fp8_gemm_tile(kSmem48, 2048, 8192, 2048, true, 1) == IGNIS_IMAGE_TILE_128X128_K128,
         "48 KiB an SM, 2,048 x 8,192: no ring, the long rule's 128 x 128 on 128-byte stages");
  expect(lp::fp8_gemm_tile(kRtx5090, 2048, 1024, 2048, false, 1) == IGNIS_IMAGE_TILE_128X112_K128,
         "RTX 5090: the SwiGLU at 2,048 x 1,024 keeps the rule above: 128 x 112");
  expect(lp::fp8_gemm_tile(kRtx5090, 2048, 2048, 512, true, 1) == IGNIS_IMAGE_TILE_128X128,
         "RTX 5090: a plain product of 512 inputs keeps the rule above: 128 x 128");
}

// The trellis experts' 8-bit route (GitHub #825, #940, #959). Qwen4-35B-A3B's set (2,048 hidden, 512
// intermediate, 256 experts) prepares each sorted row's input first, eight rows a CTA. GitHub #959 round
// 3: on both cards (102,400 B of shared memory an SM) a call whose mean expert fills a 64-row item (16,384
// sorted rows = 64 x 256 and up) defaults to 128 rows in both GEMMs: the items rewritten to 128 rows, at
// most rows / 128 + min(rows, 256) of them (16,384 rows: 128 + 256 = 384), gate/up a 512-thread CTA of
// 100,464 B an item x 128 gate and 128 up outputs, its stages handed over by mbarriers (4 x 384; one fits
// an SM, 101,488 <= 102,400; `128-ahead` the same with the decode a k-block ahead, `128-barrier` with a CTA
// barrier a k-block, the default below compute capability 9), down a 256-thread 128 x 128 CTA of 50,176 B
// (384 x 16; two fit an SM, 2 x 51,200 = 102,400); a narrower call defaults to the 64-row tiles.
// IGNIS_MOE_W8A8_TILES's `down` keeps down's and runs gate/up's 64-row CTA on each half of an
// item (4 x 768, 256 threads); `64` round 2's tiles on the grouping's items: gate/up 4 x items, down items
// x 8, 256 threads. Flash-Next's (2,560 hidden, 640 intermediate) runs gate/up as items x 5 and down as
// items x 10, 512 threads each, with no prepare, whatever the tiles say.
// Round 4: `128-split` and `128-hybrid` run gate/up's 128-row grid on 640-thread CTAs of 100,656 B (one
// fits an SM, 101,680 <= 102,400) whose producer warps decode 16 or 8 of the 16 column tiles. Down's
// token waves: a token holds 8 x (512 + 8 x 4 + 8) + 8 x 128 = 5,440 bytes through a wave's passes, a
// 64-token chunk 348,160; the whole L2 holds 289 chunks on the RTX 5090 (100,663,296 bytes) and 96 on
// the 36-SM card (33,554,432). 16,384 tokens (256 chunks): the RTX 5090 one wave, the 36-SM card three
// of 86 chunks (5,504 tokens, the last 84); 8,192 tokens (128 chunks): the 36-SM card two of 64 (4,096);
// 4,096 tokens one on both. Each wave past the first reads down's 134,217,728 bytes of weights at 4 bits
// again, fewer than the 15 re-reads of the 67,108,864-byte input it spares at 16,384 tokens
// (1,006,632,960; at 8,192, 503,316,480). Down's grid is then 131,072 / 128 + min(131,072, waves x 256)
// x 16. An RTX 30 card's 6 MiB (6,291,456 bytes, 18 chunks) would take 15 waves of 18 chunks, whose 14
// re-reads of the weights (1,879,048,192 bytes) outweigh the input's: one wave.
void experts_w8a8_case() {
  using T = lp::ExpertsW8a8Tiles;
  for (const Card &card : kCards) {
    const lp::ExpertsW8a8Plan q = lp::experts_w8a8_plan(card.record, kQwen4Experts, 16384, 700);
    expect(q.prepare.x == 2048 && q.prepare.y == 1 && q.prepare_threads == 256,
           at(card, "Qwen4-35B-A3B's 16,384 sorted rows: 2,048 prepare CTAs of 256 threads"));
    expect(q.item_rows == 128 && q.gate_up_rows == 128 && q.gate_up_mbar && !q.gate_up_ahead && q.gate_up.x == 4 &&
               q.gate_up.y == 384 && q.gate_up_threads == 512,
           at(card, "Qwen4-35B-A3B's default at 16,384 rows: 384 items of 128 rows, gate/up 4 x 384 CTAs of 512 threads on mbarriers"));
    // 16,383 rows (one short of 64 x 256): the 64-row tiles on the grouping's items.
    const lp::ExpertsW8a8Plan narrow = lp::experts_w8a8_plan(card.record, kQwen4Experts, 16383, 600);
    expect(narrow.item_rows == 64 && narrow.gate_up_rows == 64 && narrow.down_rows == 64 && narrow.gate_up.y == 600 &&
               narrow.down.x == 600 && narrow.down.y == 8,
           at(card, "Qwen4-35B-A3B's default at 16,383 rows: the 64-row tiles"));
    expect(q.down_rows == 128 && q.down.x == 384 && q.down.y == 16 && q.down_threads == 256,
           at(card, "Qwen4-35B-A3B's default: down 384 x 16 CTAs of 128 x 128, 256 threads"));
    const lp::ExpertsW8a8Plan explicit128 = lp::experts_w8a8_plan(card.record, kQwen4Experts, 16384, 700, T::Rows128);
    expect(explicit128.gate_up_rows == 128 && explicit128.gate_up_mbar && !explicit128.gate_up_ahead && explicit128.down_rows == 128 &&
               explicit128.gate_up.y == 384,
           at(card, "IGNIS_MOE_W8A8_TILES=128: the default's tiles"));
    const lp::ExpertsW8a8Plan ahead = lp::experts_w8a8_plan(card.record, kQwen4Experts, 16384, 700, T::Rows128Ahead);
    expect(ahead.gate_up_rows == 128 && ahead.gate_up_mbar && ahead.gate_up_ahead && ahead.gate_up.y == 384,
           at(card, "IGNIS_MOE_W8A8_TILES=128-ahead: the default's tiles, each warp decoding a k-block ahead"));
    const lp::ExpertsW8a8Plan barrier = lp::experts_w8a8_plan(card.record, kQwen4Experts, 16384, 700, T::Rows128Barrier);
    expect(barrier.gate_up_rows == 128 && !barrier.gate_up_mbar && !barrier.gate_up_ahead && barrier.gate_up_threads == 512 && barrier.gate_up.y == 384 &&
               barrier.down_rows == 128 && barrier.down.x == 384,
           at(card, "IGNIS_MOE_W8A8_TILES=128-barrier: the same tiles, gate/up on a CTA barrier a k-block"));
    const lp::ExpertsW8a8Plan d = lp::experts_w8a8_plan(card.record, kQwen4Experts, 16384, 700, T::Down128);
    expect(d.item_rows == 128 && d.gate_up_rows == 64 && !d.gate_up_mbar && d.gate_up.x == 4 && d.gate_up.y == 768 && d.gate_up_threads == 256 &&
               d.down_rows == 128 && d.down.x == 384 && d.down.y == 16 && d.down_threads == 256,
           at(card, "IGNIS_MOE_W8A8_TILES=down: gate/up 4 x 768 halves of 256 threads, down 384 x 16"));
    const lp::ExpertsW8a8Plan r64 = lp::experts_w8a8_plan(card.record, kQwen4Experts, 16384, 700, T::Rows64);
    expect(r64.item_rows == 64 && r64.gate_up_rows == 64 && r64.gate_up.x == 4 && r64.gate_up.y == 700 && r64.down_rows == 64 &&
               r64.down.x == 700 && r64.down.y == 8 && r64.gate_up_threads == 256 && r64.down_threads == 256,
           at(card, "IGNIS_MOE_W8A8_TILES=64: gate/up 4 x 700, down 700 x 8, 256 threads"));
    // A call of 3 tokens (24 rows) on the 128-row tiles: 24 / 128 + min(24, 256) = 24 items at most.
    const lp::ExpertsW8a8Plan small = lp::experts_w8a8_plan(card.record, kQwen4Experts, 24, 24, T::Rows128);
    expect(small.item_rows == 128 && small.gate_up.y == 24 && small.down.x == 24, at(card, "24 sorted rows: at most 24 items of 128 rows"));
    // Round 4: gate/up's split warps on the 128-row grid.
    expect(q.gate_up_fed == 0 && q.down_waves == 1 && q.down_wave_tokens == 0,
           at(card, "the default at 16,384 rows: no producer warps, one wave"));
    const lp::ExpertsW8a8Plan split = lp::experts_w8a8_plan(card.record, kQwen4Experts, 16384, 700, T::Rows128Split);
    expect(split.gate_up_rows == 128 && split.gate_up_mbar && split.gate_up_fed == 16 && split.gate_up_threads == 640 &&
               split.gate_up.x == 4 && split.gate_up.y == 384 && split.down_rows == 128 && split.down.x == 384,
           at(card, "IGNIS_MOE_W8A8_TILES=128-split: gate/up 4 x 384 CTAs of 640 threads, every column tile fed"));
    const lp::ExpertsW8a8Plan hybrid = lp::experts_w8a8_plan(card.record, kQwen4Experts, 16384, 700, T::Rows128Hybrid);
    expect(hybrid.gate_up_fed == 8 && hybrid.gate_up_threads == 640 && hybrid.gate_up.y == 384,
           at(card, "IGNIS_MOE_W8A8_TILES=128-hybrid: 640 threads, 8 column tiles fed"));
    // Down's waves forced by the switch: 257 tokens (2,056 rows, 5 chunks) in waves of 128 tokens: three,
    // the last one token; down 2,056 / 128 + min(2,056, 3 x 256) = 16 + 768 = 784 items at most.
    const lp::ExpertsW8a8Plan forced = lp::experts_w8a8_plan(card.record, kQwen4Experts, 2056, 290, T::Rows128, 128);
    expect(forced.down_waves == 3 && forced.down_wave_tokens == 128 && forced.down.x == 784 && forced.down.y == 16 &&
               forced.gate_up.y == 16 + 256,
           at(card, "IGNIS_MOE_W8A8_DOWN_WAVE=128 at 257 tokens: three waves, down 784 x 16, gate/up's items as before"));
    const lp::ExpertsW8a8Plan whole = lp::experts_w8a8_plan(card.record, kQwen4Experts, 131072, 2304, T::Rows128, 16384);
    expect(whole.down_waves == 1 && whole.down_wave_tokens == 0 && whole.down.x == 1024 + 256,
           at(card, "IGNIS_MOE_W8A8_DOWN_WAVE=16384 at 16,384 tokens: one wave"));
    const lp::ExpertsW8a8Plan narrow_waves = lp::experts_w8a8_plan(card.record, kQwen4Experts, 131072, 2304, T::Rows64);
    expect(narrow_waves.down_rows == 64 && narrow_waves.down_waves == 1 && narrow_waves.down.x == 2304,
           at(card, "the 64-row tiles at 16,384 tokens: down's one wave"));
    // GitHub #959: the split kernels' 320-thread CTA of 41,856 B; 102,400 B an SM on both cards hold two
    // (2 x (41,856 + 1,024) = 85,760), the most their registers allow.
    expect(q.split_threads == 320 && q.split_ctas_per_sm == 2 && q.split,
           at(card, "Qwen4-35B-A3B's split kernels: 320 threads, two CTAs an SM, run"));
    for (const T tiles : {T::Default, T::Rows64, T::Down128, T::Rows128, T::Rows128Barrier, T::Rows128Ahead}) {
      const lp::ExpertsW8a8Plan f = lp::experts_w8a8_plan(card.record, kFlashNextExperts, 20480, 900, tiles);
      expect(f.prepare.x == 0 && f.item_rows == 64 && f.gate_up.x == 900 && f.gate_up.y == 5 && f.down.x == 900 &&
                 f.down.y == 10 && f.gate_up_threads == 512 && f.down_threads == 512,
             at(card, "Flash-Next's 900 items: no prepare, gate/up 900 x 5, down 900 x 10, 512 threads, whatever the tiles"));
      expect(f.split_threads == 0 && f.split_ctas_per_sm == 0 && !f.split, at(card, "Flash-Next's set: no split kernels"));
    }
  }
  // A card whose SM holds 64 KiB of shared memory (65,536 / 42,880): one split CTA an SM, which would cost
  // the second CTA, so the route runs the 64-row tiles there; neither 128-row CTA fits it (down's two
  // 51,200, gate/up's 101,488), so whatever the tiles say the route runs round 2's 64-row ones.
  const lp::DeviceRecord small_shared{36, 32ll << 20, 64 * 1024, 12, 0};
  const lp::ExpertsW8a8Plan s = lp::experts_w8a8_plan(small_shared, kQwen4Experts, 16384, 700);
  expect(s.split_ctas_per_sm == 1 && !s.split, "a card of 64 KiB of shared memory an SM: one split CTA an SM, not run");
  for (const T tiles : {T::Default, T::Down128, T::Rows128, T::Rows128Barrier, T::Rows128Ahead}) {
    const lp::ExpertsW8a8Plan t = lp::experts_w8a8_plan(small_shared, kQwen4Experts, 16384, 700, tiles);
    expect(t.item_rows == 64 && t.gate_up_rows == 64 && t.down_rows == 64 && t.gate_up.y == 700 && t.down.x == 700 && t.down.y == 8,
           "a card of 64 KiB of shared memory an SM: the 64-row tiles whatever the tiles say");
  }
  // A card of 76 KiB an SM: two 128 x 128 down CTAs do not fit (2 x 51,200 > 77,824), so the 64-row tiles.
  const lp::DeviceRecord mid_shared{36, 32ll << 20, 76 * 1024, 12, 0};
  const lp::ExpertsW8a8Plan m = lp::experts_w8a8_plan(mid_shared, kQwen4Experts, 16384, 700);
  expect(m.item_rows == 64 && m.down_rows == 64 && m.gate_up_rows == 64, "a card of 76 KiB an SM: the 64-row tiles");
  // An RTX 30 card (compute capability 8.6, 100 KiB an SM) at 16,384 rows: the 128-row tiles, gate/up on a CTA
  // barrier a k-block by default (a wait on an mbarrier polls there); a named `128` or `128-ahead` still runs its
  // mbarriers.
  const lp::DeviceRecord rtx30{82, 6ll << 20, 100 * 1024, 8, 6};
  const lp::ExpertsW8a8Plan r = lp::experts_w8a8_plan(rtx30, kQwen4Experts, 16384, 700);
  expect(r.item_rows == 128 && r.gate_up_rows == 128 && !r.gate_up_mbar && !r.gate_up_ahead && r.down_rows == 128,
         "an RTX 30 card: the 128-row tiles, gate/up on a CTA barrier a k-block by default");
  const lp::ExpertsW8a8Plan ra = lp::experts_w8a8_plan(rtx30, kQwen4Experts, 16384, 700, T::Rows128Ahead);
  expect(ra.gate_up_mbar && ra.gate_up_ahead, "an RTX 30 card: a named 128-ahead runs its mbarriers");
  const lp::ExpertsW8a8Plan rw = lp::experts_w8a8_plan(rtx30, kQwen4Experts, 131072, 2304);
  expect(rw.down_rows == 128 && rw.down_waves == 1 && rw.down.x == 1024 + 256,
         "an RTX 30 card at 16,384 tokens: 15 waves would not pay, so one");
  // Neither card of less shared memory holds the split CTA: Rows128's gate/up, or the 64-row tiles.
  expect(lp::experts_w8a8_plan(small_shared, kQwen4Experts, 16384, 700, T::Rows128Split).gate_up_fed == 0 &&
             lp::experts_w8a8_plan(mid_shared, kQwen4Experts, 16384, 700, T::Rows128Hybrid).gate_up_fed == 0,
         "cards of 64 and 76 KiB an SM: no split gate/up");
  // Down's waves from the L2 (the comment above), 16,384 and 8,192 tokens and 4,096, on the two cards.
  const struct {
    const Card &card;
    int32_t rows;
    uint32_t items;
    int32_t waves, wave_tokens;
    uint32_t down_x;
    const char *what;
  } waves[] = {
      {kCards[0], 131072, 2304, 1, 0, 1024 + 256, "16,384 tokens: one wave"},
      {kCards[0], 65536, 1280, 1, 0, 512 + 256, "8,192 tokens: one wave"},
      {kCards[1], 131072, 2304, 3, 5504, 1024 + 768, "16,384 tokens: three waves of 5,504"},
      {kCards[1], 65536, 1280, 2, 4096, 512 + 512, "8,192 tokens: two waves of 4,096"},
      {kCards[1], 32768, 768, 1, 0, 256 + 256, "4,096 tokens: one wave"},
  };
  for (const auto &w : waves) {
    const lp::ExpertsW8a8Plan p = lp::experts_w8a8_plan(w.card.record, kQwen4Experts, w.rows, w.items);
    expect(p.down_rows == 128 && p.down_waves == w.waves && p.down_wave_tokens == w.wave_tokens && p.down.x == w.down_x &&
               p.down.y == 16 && p.gate_up.y == static_cast<uint32_t>(w.rows / 128 + 256),
           at(w.card, std::string("down's waves at ") + w.what));
  }
}

// The QSA sparse attend's prompt forms (Qwen4-35B-A3B, 2 KV heads): the per-row form a CTA a row and
// head, Dense eight rows a CTA from the call's first position rounded down to even ((n + 1) / 8 rounded
// up), the Union form (GitHub #949) its group's rows a CTA from a multiple of them, ceil(n / group) + 1.
// The same on every card.
void sparse_prompt_case() {
  for (const Card &card : kCards) {
    const struct {
      lp::SparsePromptForm form;
      int32_t rows;
      uint32_t x, y, z;
      int32_t group;
      const char *what;
    } cases[] = {
        {lp::SparsePromptForm::PerRow, 2048, 1, 2, 2048, 1, "per row, 2,048 rows: 1 x 2 x 2,048"},
        {lp::SparsePromptForm::Dense, 2048, 2, 257, 1, 8, "Dense, 2,048 rows: 2 x 257"},
        {lp::SparsePromptForm::Dense, 4096, 2, 513, 1, 8, "Dense, 4,096 rows: 2 x 513"},
        {lp::SparsePromptForm::Dense, 1, 2, 1, 1, 8, "Dense, one row: 2 x 1"},
        {lp::SparsePromptForm::Union, 2048, 2, 1025, 1, 2, "Union of 2, 2,048 rows: 2 x 1,025"},
        {lp::SparsePromptForm::Union, 1, 2, 2, 1, 2, "Union of 2, one row: 2 x 2"},
        {lp::SparsePromptForm::Union, 2048, 2, 513, 1, 4, "Union of 4, 2,048 rows: 2 x 513"},
        {lp::SparsePromptForm::Union, 16384, 2, 2049, 1, 8, "Union of 8, 16,384 rows: 2 x 2,049"},
        {lp::SparsePromptForm::Union, 1, 2, 2, 1, 8, "Union of 8, one row: 2 x 2"},
    };
    for (const auto &c : cases) {
      const lp::SparsePromptPlan p = lp::sparse_prompt_plan(card.record, c.form, 2, c.rows, c.group);
      expect(p.grid.x == c.x && p.grid.y == c.y && p.grid.z == c.z && p.group_rows == c.group,
             at(card, std::string("sparse attend, ") + c.what + ": got " + std::to_string(p.grid.x) + " x " +
                          std::to_string(p.grid.y) + " x " + std::to_string(p.grid.z) + ", " +
                          std::to_string(p.group_rows) + " rows a group"));
    }
  }
}

// GitHub #949: the Rows form's ring and grid. The ring: (shared memory an SM - 1,024 - 3,072) / 16,384 chunks, at
// most 8: 98,304 / 16,384 = 6 on both cards (100 KiB an SM); a row's warp holds 6 - 3 = 3 of them. The grid: units = 2 x (ceil(rows / group) + 1), one CTA
// an SM; the units left past whole waves of the SMs (units mod SMs) in the largest power of two of parts, at most 16,
// whose CTAs one wave holds:
//   RTX 5090, 2,048 rows of 8: 514 units, 3 x 170 = 510 whole, 4 left x 16 parts (64 <= 170): 510 + 64 = 574 CTAs;
//   RTX 5090, 16,384 rows of 8: 4,098 units, 24 x 170 = 4,080 whole, 18 left x 8 (144; 288 > 170): 4,224;
//   36-SM card, 2,048 rows of 8: 514 units, 14 x 36 = 504 whole, 10 left x 2 (20; 40 > 36): 524;
//   36-SM card, 16,384 rows of 8: 4,098 units, 113 x 36 = 4,068 whole, 30 left whole (60 > 36): 4,098;
//   RTX 5090, 300 rows of 4: 2 x 76 = 152 units, none whole, 152 left whole (304 > 170): 152.
void sparse_rows_case() {
  const struct {
    int card;
    int32_t rows, group;
    uint32_t x;
    int32_t whole, parts;
    const char *what;
  } cases[] = {
      {0, 2048, 8, 574, 510, 16, "Rows of 8, 2,048 rows: 510 whole, 4 units in 16 parts"},
      {0, 16384, 8, 4224, 4080, 8, "Rows of 8, 16,384 rows: 4,080 whole, 18 units in 8 parts"},
      {1, 2048, 8, 524, 504, 2, "Rows of 8, 2,048 rows: 504 whole, 10 units in 2 parts"},
      {1, 16384, 8, 4098, 4068, 1, "Rows of 8, 16,384 rows: 4,068 whole, 30 units whole"},
      {0, 300, 4, 152, 0, 1, "Rows of 4, 300 rows: 152 units whole"},
  };
  for (const auto &c : cases) {
    const Card &card = kCards[c.card];
    const lp::SparsePromptPlan p = lp::sparse_prompt_plan(card.record, lp::SparsePromptForm::Rows, 2, c.rows, c.group);
    expect(p.ring == 6 && p.hold == 3 && p.grid.x == c.x && p.grid.y == 1 && p.grid.z == 1 && p.whole == c.whole &&
               p.tail_parts == c.parts && p.group_rows == c.group,
           at(card, std::string("sparse attend, ") + c.what + ": got a ring of " + std::to_string(p.ring) + ", " +
                        std::to_string(p.grid.x) + " CTAs, " + std::to_string(p.whole) + " whole, parts of " +
                        std::to_string(p.tail_parts)));
  }
  constexpr lp::DeviceRecord kSmallShared{48, 32ll << 20, 64 * 1024, 12, 0};
  expect(lp::sparse_rows_ring(kSmallShared) == 3, "64 KiB an SM: (65,536 - 4,096) / 16,384 = 3 chunks");
  expect(lp::sparse_rows_smem(6) == 101376, "a ring of 6 chunks: 6 x 16,384 + 3,072 bytes");
}

// GitHub #949: the rows a load's listed prompt calls group, from the card's L2, shared memory and capability. Worked by
// hand from the plan's rule (launch_plan.h sparse_union_rows), a key of a row's list costing the larger of its MMA in
// clocks of an SM (one row 2 x 8,192 / (500 x 0.47) = 69.7; the pairs 1.41 x 8,192 / (500 x 0.43) = 53.7; the Rows
// form of 4 and 8 rows 1.05 x 8,192 / (500 x 0.27) = 63.7) and its gathers, U(n) x 1,024 / (n x rate):
//   the RTX 5090: the DRAM serves 1.5% of the gathers on its 96 MiB, 4.4 / 0.015 = 293 bytes a clock, so the
//     L2's 14.9 bind: gathers 68.7 / 48.5 / 33.3 / 23.0 (1, 2, 4, 8 rows): costs 69.7, 53.7, 63.7, 63.7: 2;
//   the 36-SM card: 32 MiB, 4.5% to the DRAM, 97.8 a clock, the L2's 14.9 bind: the same costs: 2;
//   a card of 2 MiB of L2: 72% to the DRAM, 4.4 / 0.72 = 6.11 a clock: gathers 167.6 / 118.1 / 81.3 / 56.1,
//     costs 167.6, 118.1, 81.3, 63.7: the Rows form's 8 would cost least, but the plan weighs 1 and 2 alone
//     (kUnionPlanRowsMax, the Rows form held for the owner's review): 2;
//   a card of 64 KiB of shared memory an SM: a ring of 3 chunks, fewer than the Rows form's 4: costs 69.7, 53.7: 2;
//   an RTX 30 or RTX 40 card (8.x): 1.
void sparse_union_rows_case() {
  constexpr lp::DeviceRecord kSmallL2{24, 2ll << 20, 100 * 1024, 12, 0};
  constexpr lp::DeviceRecord kSmallShared{48, 32ll << 20, 64 * 1024, 12, 0};
  constexpr lp::DeviceRecord kAmpere{82, 6ll << 20, 100 * 1024, 8, 6};
  expect(lp::sparse_union_rows(kRtx5090) == 2, at(kCards[0], "the pairs, 2 rows"));
  expect(lp::sparse_union_rows(kCard36) == 2, at(kCards[1], "the pairs, 2 rows"));
  expect(lp::sparse_union_rows(kSmallL2) == 2, "a card of 2 MiB of L2: the pairs, the Rows form not the plan's");
  expect(lp::sparse_union_rows(kSmallShared) == 2, "64 KiB of shared memory an SM: the pairs, no Rows form");
  expect(lp::sparse_union_rows(kAmpere) == 1, "compute capability 8.6: one row at a time (the full-rate rule)");
}

// GitHub #958: the hyper-connection mixes' 8-bit prompt products at Qwen4-35B-A3B's geometry (rank 256,
// hidden 2,048), a call of 16, 512 and 1,024 rows (a wave). The down product's split: the fewest CTAs a
// tile, a power of two up to 8, whose grid of (256 / 64) x ceil(rows / 64) tiles gives every SM a CTA.
// The up product's CTAs a 64-row tile: two an SM over the row tiles, at most 2,048 / 32 = 64.
void hc8_case() {
  const struct {
    const Card &card;
    int32_t rows, split, groups;
    const char *what;
  } cases[] = {
      {kCards[0], 1024, 4, 21, "1,024 rows: 64 tiles x 4 = 256 CTAs; 340 / 16 = 21 a row tile"},
      {kCards[0], 512, 8, 42, "512 rows: 32 tiles x 8 = 256 (x 4 = 128 < 170); 340 / 8 = 42"},
      {kCards[0], 16, 8, 64, "16 rows: 4 tiles x 8 = 32, the most; 340 capped at 64"},
      {kCards[1], 1024, 1, 4, "1,024 rows: 64 tiles >= 36 SMs; 72 / 16 = 4"},
      {kCards[1], 512, 2, 9, "512 rows: 32 x 2 = 64 >= 36; 72 / 8 = 9"},
      {kCards[1], 16, 8, 64, "16 rows: 4 x 8 = 32 < 36, the most; 72 capped at 64"},
  };
  for (const auto &c : cases) {
    const int32_t split = lp::hc8_down_split(c.card.record, c.rows, 256);
    const int32_t groups = lp::hc8_up_groups(c.card.record, c.rows, 2048, false);
    expect(split == c.split && groups == c.groups,
           at(c.card, std::string("HC 8-bit products, ") + c.what + ": got split " + std::to_string(split) + ", " +
                          std::to_string(groups) + " up CTAs a row tile"));
  }
  // GitHub #960: an up call writes x's codes where all its CTAs are on the card at once: groups x row
  // tiles at most the kernel's CTAs an SM (2, or 1 for the check) times the SMs, and at most 1,024.
  constexpr lp::DeviceRecord kCard1000{1000, 96ll << 20, 100 * 1024, 12, 0};
  const Card big{"1,000-SM card", kCard1000};
  const struct {
    const Card &card;
    int32_t rows, groups, ctas_per_sm;
    bool fits;
    const char *what;
  } codes[] = {
      {kCards[0], 1024, 0, 2, true, "1,024 rows, the plan's 21 x 16 tiles = 336 of 340"},
      {kCards[0], 16, 0, 2, true, "16 rows, the plan's 64 x 1 of 340"},
      {kCards[0], 1024, 22, 2, false, "1,024 rows, 22 x 16 = 352 of 340"},
      {kCards[0], 320, 64, 2, true, "320 rows, 64 x 5 = 320 of 340"},
      {kCards[0], 384, 64, 2, false, "384 rows, 64 x 6 = 384 of 340"},
      {kCards[0], 1024, 0, 1, false, "1,024 rows, the plan's 336 of 170 at one CTA an SM"},
      {kCards[1], 1024, 0, 2, true, "1,024 rows, the plan's 4 x 16 = 64 of 72"},
      {kCards[1], 16, 0, 2, true, "16 rows, the plan's 64 x 1 of 72"},
      {kCards[1], 16, 0, 1, false, "16 rows, the plan's 64 of 36 at one CTA an SM"},
      {kCards[1], 1024, 5, 2, false, "1,024 rows, 5 x 16 = 80 of 72"},
      {kCards[1], 1024, 4, 0, false, "no CTA an SM"},
      {big, 1024, 64, 2, true, "1,024 rows, 64 x 16 = 1,024, the kernel's most"},
  };
  for (const auto &c : codes) {
    expect(lp::hc8_up_codes_fit(c.card.record, c.rows, 2048, c.groups, c.ctas_per_sm, false) == c.fits,
           at(c.card, std::string("HC up product's x codes, ") + c.what + (c.fits ? ": fit" : ": do not fit")));
  }
  // GitHub #958, round 4: the up tile on the down's codes, hidden 2,048. A half tile is 64 rows x 16 columns
  // (128 a row tile) or 128 x 8 (256); the busiest CTA's half tiles, ceil(halves / groups), decide: 128 rows
  // where no more than the 64-row tile's and past one 64-row tile.
  const struct {
    const Card &card;
    int32_t rows, groups128, tile_rows;
    const char *what;
  } tiles[] = {
      {kCards[0], 1024, 42, 128, "1,024 rows: 340 / 8 = 42 CTAs, ceil(256 / 42) = 7 against ceil(128 / 21) = 7"},
      {kCards[0], 512, 85, 128, "512 rows: 340 / 4 = 85, ceil(256 / 85) = 4 against ceil(128 / 42) = 4"},
      {kCards[0], 300, 113, 64, "300 rows: 340 / 3 = 113, ceil(256 / 113) = 3 against ceil(128 / 68 capped 64) = 2"},
      {kCards[0], 64, 128, 64, "64 rows: one 64-row tile reads the weights once either way"},
      {kCards[0], 65, 128, 128, "65 rows: 340 capped at 128, 2 against 2, the weights read once, not twice"},
      {kCards[1], 1024, 9, 128, "1,024 rows: 72 / 8 = 9, ceil(256 / 9) = 29 against ceil(128 / 4) = 32"},
      {kCards[1], 512, 18, 128, "512 rows: 72 / 4 = 18, ceil(256 / 18) = 15 against ceil(128 / 9) = 15"},
      {kCards[1], 100, 72, 128, "100 rows: 72, ceil(256 / 72) = 4 against ceil(128 / 36) = 4"},
      {kCards[1], 150, 36, 64, "150 rows: 72 / 2 = 36, ceil(256 / 36) = 8 against ceil(128 / 24) = 6"},
  };
  for (const auto &c : tiles) {
    const int32_t groups = lp::hc8_up_groups(c.card.record, c.rows, 2048, false, lp::kHc8UpWideRows);
    const int32_t rows = lp::hc8_up_rows(c.card.record, c.rows, 2048);
    expect(groups == c.groups128 && rows == c.tile_rows,
           at(c.card, std::string("HC up tile, ") + c.what + ": got " + std::to_string(groups) +
                          " CTAs a 128-row tile, a tile of " + std::to_string(rows) + " rows"));
  }
}

// The down product's form (#958, round 3) at rank 256, width 8,192: the busiest SM's shared-memory bytes,
// CTAs on it x K bytes a CTA x (5 bm + bn + bm / 32 x bn) a byte of K (square 512, wide 128 x 128 1,280, wide
// 64 x 128 704), a square split's last CTA + 2 x 8 x 64 x 64 x 4 = 262,144; the least wins, the square, then the
// 64 x 128 tile on a tie; a wide tile only where all its clusters run at once. The clusters each form runs at once
// (the runtime's figure, an input): RTX 5090, 8 GPCs of 16 SMs and 3 of 14, square (two CTAs an SM) 41, wide (one
// an SM) 2 x 8 + 3 = 19; the 36-SM card, 3 GPCs of 12, square 3 x 3 = 9, wide 3.
void hc8_down_plan_case() {
  const lp::Hc8DownClusters k5090{41, 19, 19};
  const lp::Hc8DownClusters k36{9, 3, 3};
  using F = lp::Hc8DownForm;
  const struct {
    const Card &card;
    lp::Hc8DownClusters clusters;
    int32_t rows;
    F form;
    int32_t split;
    bool cluster;
    const char *what;
  } cases[] = {
      {kCards[0], k5090, 1024, F::Wide128, 8, true,
       "1,024 rows: square 2 CTAs x 2,048 x 512 + 262,144 = 2,359,296; wide 64 32 clusters > 19; wide 128 16 clusters, "
       "1 x 1,024 x 1,280 = 1,310,720"},
      {kCards[0], k5090, 700, F::Wide128, 8, true,
       "700 rows: square 44 tiles split 4, 2,359,296; wide 64 22 clusters > 19; wide 128 12 clusters, 1,310,720"},
      {kCards[0], k5090, 512, F::Wide64, 8, true,
       "512 rows: square split 8 global (256 CTAs), 2 x 1,024 x 512 + 262,144 = 1,310,720; wide 64 16 clusters, "
       "720,896; wide 128 1,310,720"},
      {kCards[0], k5090, 384, F::Wide64, 8, true, "384 rows: square 192 CTAs global, 1,310,720; wide 64 12 clusters, 720,896"},
      {kCards[0], k5090, 256, F::Square, 8, true,
       "256 rows: square 16 tiles split 8 on clusters (128 CTAs), 524,288; wide 64 720,896"},
      {kCards[0], k5090, 16, F::Square, 8, true, "16 rows: square 32 CTAs on clusters, 524,288; wide 64 720,896"},
      {kCards[1], k36, 1024, F::Square, 1, false, "1,024 rows: square split 1; wide 128 16 clusters, wide 64 32, > 3"},
      {kCards[1], k36, 512, F::Square, 2, false, "512 rows: square split 2; wide 128 8 clusters, wide 64 16, > 3"},
      {kCards[1], k36, 128, F::Square, 8, false,
       "128 rows: square 8 tiles split 8 global (64 CTAs > 36), 2 x 1,024 x 512 + 262,144 = 1,310,720; wide 128 2 "
       "clusters, 1 x 1,024 x 1,280 = 1,310,720, a tie; wide 64 4 clusters > 3"},
      {kCards[1], k36, 16, F::Square, 8, true, "16 rows: square 32 CTAs on clusters, 524,288; wide 64 720,896"},
      {kCards[1], lp::Hc8DownClusters{}, 1024, F::Square, 1, false, "no clusters (below 9.0): square, split 1"},
  };
  for (const auto &c : cases) {
    const lp::Hc8DownPlan p = lp::hc8_down_plan(c.card.record, c.rows, 256, 8192, c.clusters);
    expect(p.form == c.form && p.split == c.split && p.cluster == c.cluster,
           at(c.card, std::string("HC 8-bit down form, ") + c.what + ": got form " +
                          std::to_string(static_cast<int>(p.form)) + ", split " + std::to_string(p.split) +
                          (p.cluster ? ", clusters" : ", global")));
  }
  const lp::Hc8DownPlan p15 = lp::hc8_down_plan(kRtx5090, 1024, 256, 8192, lp::Hc8DownClusters{41, 15, 15});
  expect(p15.form == F::Square && p15.split == 4 && !p15.cluster,
         "RTX 5090 figures with 15 wide clusters at once: 16 needed at 1,024 rows, so the square tile, split 4");
  constexpr lp::DeviceRecord kAmpere{36, 32ll << 20, 100 * 1024, 8, 6};
  const lp::Hc8DownPlan p = lp::hc8_down_plan(kAmpere, 1024, 256, 8192, k36);
  expect(p.form == F::Square && p.split == 1, "compute capability 8.6: no wide form, whatever the clusters say");
}

// The mix's prompt wave (#958, round 3; GitHub #954): the largest power of two from 1,024 down to 64 whose rows x
// 60 KiB fit the L2, where the call's down product then puts at least 0.6 CTA on every SM; else 1,024. The L2:
// 96 MiB holds 1,024 rows (62,914,560 bytes), 48 and 32 MiB 512 (31,457,280), 6 MiB 64 (3,932,160), 3 MiB none.
// The down's CTAs at rank 256: the portable product 2 x rows / 128 (its widest tile, whatever tile its plan picks:
// GitHub #971), the prefill kernels 4 x rows / 32, the 8-bit ones 4 x rows / 64, split up to 8 until every SM has
// one.
void hc_mix_wave_case() {
  using P = lp::HcProducts;
  constexpr int32_t kRank = 256;
  constexpr Card kRtx5070Ti{"RTX 5070 Ti", lp::DeviceRecord{70, 48ll << 20, 100 * 1024, 12, 0}};
  constexpr Card kSmallL2{"36 SMs, 3 MiB", lp::DeviceRecord{36, 3ll << 20, 100 * 1024, 12, 0}};
  constexpr Card kUnknown{"a card that did not say", lp::DeviceRecord{}};
  const struct {
    const Card &card;
    P products;
    int32_t wave;
    const char *what;
  } cases[] = {
      {kCards[0], P::EightBit, 1024, "8-bit: 1,024 rows fit"},
      {kCards[0], P::Prefill, 1024, "BF16: 1,024 rows fit"},
      {kCards[0], P::Portable, 1024, "portable: 1,024 rows fit, and no wave is longer"},
      {kRtx5070Ti, P::EightBit, 512, "8-bit: 512 rows, 32 tiles x 4 = 128 CTAs"},
      {kRtx5070Ti, P::Prefill, 512, "BF16: 512 rows, 64 CTAs on 70 SMs"},
      {kCards[1], P::EightBit, 512, "8-bit: 512 rows, 32 tiles x 2 = 64 CTAs"},
      {kCards[1], P::Prefill, 512, "BF16: 512 rows, 64 CTAs on 36 SMs"},
      {kCards[1], P::Portable, 1024, "portable: 512 rows are 8 CTAs on 36 SMs"},
      // 64 rows of the portable product are 2 CTAs on 82 SMs: 16 launches, each as long as one of 1,024 rows.
      {kRtx3090, P::Portable, 1024, "portable: 64 rows are 2 CTAs on 82 SMs"},
      {kRtx3090, P::EightBit, 1024, "INT8: 64 rows are 4 tiles x 8 = 32 CTAs on 82 SMs"},
      // GitHub #971: counted on 128 x 128, whose 8 CTAs at 512 rows do not fill it, though the product itself runs
      // 64 CTAs of 32 x 64 there: a 512-row wave would cost its down more a row.
      {kRtx4060Ti, P::Portable, 1024, "portable: 512 rows are 8 CTAs on 34 SMs"},
      {kRtx4060Ti, P::EightBit, 512, "INT8: 512 rows, 32 tiles x 2 = 64 CTAs, as on the 36-SM card"},
      {kSmallL2, P::EightBit, 1024, "8-bit: not even 64 rows fit"},
      {kUnknown, P::EightBit, 1024, "8-bit: an unknown L2"},
      {kUnknown, P::Portable, 1024, "portable: an unknown L2"},
  };
  for (const auto &c : cases) {
    const int32_t got = lp::hc_mix_wave_rows(c.card.record, c.products, kRank);
    expect(got == c.wave, at(c.card, std::string("HC mix wave, ") + c.what + ": got " + std::to_string(got)));
  }
  // The CTAs the rule reads are the launches' own, but the portable product's below compute capability 12.0: the
  // rule counts its 128 x 128 tile (16 here) where the launch runs 128 CTAs of 32 x 64 (GitHub #971).
  expect(lp::hc_down_ctas(kRtx3090.record, P::Portable, 1024, kRank) == 16, "portable down, 1,024 rows: 16 CTAs");
  expect(lp::hc_down_ctas(kRtx5090, P::Portable, 1024, kRank) == 16, "portable down at 12.0, 1,024 rows: 16 CTAs");
  expect(lp::hc_down_ctas(kRtx5090, P::Prefill, 1024, kRank) == 128, "BF16 down, 1,024 rows: 128 CTAs");
  expect(lp::hc_down_ctas(kRtx5090, P::Prefill, 1024, 320) == 160, "BF16 down at rank 320, 1,024 rows: 160 CTAs");
  expect(lp::hc_down_ctas(kRtx5090, P::EightBit, 1024, kRank) == 256, "8-bit down, 1,024 rows: 64 tiles x 4");
}

// The hyper-connection mixes' prompt norm in a loop over rows (#958, round 2): CTAs = min(SMs x the
// kernel's CTAs an SM, ceil(rows / 2)), its two groups a CTA walking the rest of the wave's rows; on a load whose
// prompts run beside the expert copies (`copies`), the fewest CTAs whose busiest group walks no more rows than so,
// where all the SMs but the copy's 8 hold them, else as many as alone; a row's residual copied ahead (2) with nothing pending, its loads at its top (0)
// with an inject or a combine pending, whatever the card. Its 98,304 bytes of shared memory hold one CTA an SM on
// both cards (the occupancy the runtime reports, an input); 0 where they do not fit: no loop.
void hc_row_loop_case() {
  const struct {
    const Card &card;
    int32_t ctas_per_sm, rows;
    bool pending, copies;
    uint32_t ctas;
    int32_t ahead;
    const char *what;
  } cases[] = {
      {kCards[0], 1, 1024, true, false, 170, 0, "a 1,024-row wave after an inject: 512 groups' worth > 170 CTAs, 3 or 4 rows a group"},
      {kCards[0], 1, 1024, false, false, 170, 2, "a 1,024-row wave, nothing pending: its residual copied ahead"},
      {kCards[0], 1, 340, true, false, 170, 0, "340 rows: 170 CTAs, a row a group"},
      {kCards[0], 1, 341, false, false, 170, 2, "341 rows: 171 > 170, one group walks two"},
      {kCards[0], 1, 16, true, false, 8, 0, "16 rows: 8 CTAs"},
      {kCards[0], 1, 5, false, false, 3, 2, "5 rows: 3 CTAs, a group idle"},
      {kCards[0], 0, 1024, true, false, 0, 0, "the kernel does not fit: no loop"},
      {kCards[1], 1, 1024, true, false, 36, 0, "a 1,024-row wave after an inject: 36 CTAs, 14 or 15 rows a group"},
      {kCards[1], 1, 1024, false, false, 36, 2, "a 1,024-row wave, nothing pending"},
      {kCards[1], 1, 72, true, false, 36, 0, "72 rows: 36 CTAs, a row a group"},
      {kCards[1], 1, 73, false, false, 36, 2, "73 rows: 37 > 36"},
      {kCards[1], 1, 16, true, false, 8, 0, "16 rows: 8 CTAs"},
      {kCards[0], 1, 1024, true, true, 128, 0, "beside copies, 1,024 rows: 4 rows the busiest of 340 groups: 256 groups of 4, 128 of 162 SMs"},
      {kCards[0], 1, 1024, false, true, 128, 2, "beside copies, 1,024 rows, nothing pending"},
      {kCards[0], 1, 324, true, true, 162, 0, "beside copies, 324 rows: a row a group"},
      {kCards[0], 1, 325, false, true, 163, 2, "beside copies, 325 rows: a row a group takes 163 > 162 SMs: as alone"},
      {kCards[0], 1, 341, false, true, 86, 2, "beside copies, 341 rows: two rows the busiest: 171 groups"},
      {kCards[0], 1, 5, false, true, 3, 2, "beside copies, 5 rows: 3 CTAs"},
      {kCards[0], 0, 1024, true, true, 0, 0, "beside copies, the kernel does not fit: no loop"},
      {kCards[1], 1, 1024, true, true, 36, 0, "beside copies, 1,024 rows: 15 the busiest takes 69 groups, 35 > 28 SMs: as alone"},
      {kCards[1], 1, 512, true, true, 36, 0, "beside copies, 512 rows, the card's wave: 8 the busiest takes 64, 32 > 28: as alone"},
      {kCards[1], 1, 100, false, true, 25, 2, "beside copies, 100 rows: two rows the busiest: 50 groups, 25 of 28 SMs"},
  };
  for (const auto &c : cases) {
    const lp::HcRowLoopPlan p = lp::hc_row_loop_plan(c.card.record, c.ctas_per_sm, c.rows, c.pending, c.copies);
    expect(p.ctas == c.ctas && p.ahead == c.ahead,
           at(c.card, std::string("HC norm loop, ") + c.what + ": got " + std::to_string(p.ctas) + " CTAs, ahead " +
                          std::to_string(p.ahead)));
  }
}

// GitHub #958: the mixes' kernels of equal shares beside the expert residency's copies: at every wave of either
// card no busiest share grows, and each norm CTA (the whole register file) and each up CTA (half of it) has a
// place of its own while the copy's 8 CTAs hold 8 SMs, or the launch is the one it makes alone. On the RTX 5090
// the waves of 1,024 and of 512 rows have that place.
void hc_beside_copy_case() {
  expect(lp::sms_beside_copy(kRtx5090) == 162 && lp::sms_beside_copy(kCard36) == 28, "the copy's 8 SMs out of 170 and of 36");
  expect(lp::sms_beside_copy(lp::DeviceRecord{16, 8ll << 20, 100 * 1024, 12, 0}) == 16, "a card of 16 SMs keeps them all");
  // The up product: the fewest CTAs a row tile whose busiest runs no more half tiles (128 a 64-row tile, 256 a
  // 128-row one) than alone, where two CTAs an SM less one on each of the copy's 8 (340 - 8 = 332, 72 - 8 = 64)
  // hold them over the row tiles, else as many as alone.
  const struct {
    const Card &card;
    int32_t rows, groups64, groups128, tile_rows;
    const char *what;
  } ups[] = {
      {kCards[0], 1024, 19, 37, 128, "1,024 rows: 21 alone, 7 the busiest, as 19's, 304 <= 332; 42, 7, as 37's, 296"},
      {kCards[0], 512, 32, 64, 128, "512 rows: 42 alone, 4 the busiest, as 32's, 256; 85, 4, as 64's, 256"},
      {kCards[0], 300, 64, 86, 64, "300 rows: 64 alone, the most, 320; 113, 3 the busiest, as 86's, 258"},
      {kCards[0], 16, 64, 128, 64, "16 rows: every column its CTA"},
      {kCards[1], 1024, 4, 9, 128, "1,024 rows: 4 alone, 64 <= 64; 9, 29 the busiest, as no fewer: 72 > 64, as alone"},
      {kCards[1], 512, 9, 18, 128, "512 rows, the card's wave: 9, 15 the busiest, 72 > 64; 18, 15, 72: as alone"},
      {kCards[1], 150, 24, 32, 64, "150 rows: 24, 6 the busiest, as 22's, 66 > 64: as alone; 36, 8, as 32's, 64"},
  };
  for (const auto &c : ups) {
    const int32_t groups64 = lp::hc8_up_groups(c.card.record, c.rows, 2048, true);
    const int32_t groups128 = lp::hc8_up_groups(c.card.record, c.rows, 2048, true, lp::kHc8UpWideRows);
    const int32_t tile_rows = lp::hc8_up_rows(c.card.record, c.rows, 2048);
    expect(groups64 == c.groups64 && groups128 == c.groups128 && tile_rows == c.tile_rows &&
               lp::hc8_up_codes_fit(c.card.record, c.rows, 2048, 0, 2, true),
           at(c.card, std::string("HC up product beside copies, ") + c.what + ": got " + std::to_string(groups64) + " and " +
                          std::to_string(groups128) + " CTAs a row tile, a tile of " + std::to_string(tile_rows) + " rows"));
  }
  const auto ceil_of = [](int32_t a, int32_t b) { return (a + b - 1) / b; };
  const int32_t copies = static_cast<int32_t>(lp::kCopyClusterCtas);
  for (const Card &card : kCards) {
    const int32_t sms = card.record.sms;
    for (int32_t rows = 1; rows <= 1024; ++rows) {
      const int32_t alone = static_cast<int32_t>(lp::hc_row_loop_plan(card.record, 1, rows, true, false).ctas);
      const int32_t ctas = static_cast<int32_t>(lp::hc_row_loop_plan(card.record, 1, rows, true, true).ctas);
      const int32_t row_tiles = ceil_of(rows, lp::kHc8UpRows);
      const int32_t up_alone = lp::hc8_up_groups(card.record, rows, 2048, false);
      const int32_t up = lp::hc8_up_groups(card.record, rows, 2048, true);
      const bool norm_ok = ctas >= 1 && ceil_of(rows, 2 * ctas) == ceil_of(rows, 2 * alone) &&
                           (ctas == alone || ctas <= sms - copies);
      const bool up_ok = up >= 1 && ceil_of(128, up) == ceil_of(128, up_alone) &&
                         (up == up_alone || up * row_tiles <= 2 * sms - copies);
      if (!norm_ok || !up_ok) {
        expect(false, at(card, "the mixes' CTAs beside a copy at " + std::to_string(rows) + " rows: " + std::to_string(ctas) +
                                   " norm, " + std::to_string(up) + " up a row tile, alone " + std::to_string(alone) +
                                   " and " + std::to_string(up_alone)));
        break;
      }
    }
  }
  for (const int32_t rows : {512, 1024}) {
    expect(static_cast<int32_t>(lp::hc_row_loop_plan(kRtx5090, 1, rows, true, true).ctas) <= 170 - copies &&
               lp::hc8_up_groups(kRtx5090, rows, 2048, true) * ceil_of(rows, lp::kHc8UpRows) <= 2 * 170 - copies,
           "RTX 5090, " + std::to_string(rows) + " rows: the norm and the up product leave the copies their SMs");
  }
}

}  // namespace

// GitHub #956: the persistent forms beside the expert residency's copies. A persistent CTA (8 multiplying
// warps and 4 that load, one CTA an SM) and a copy CTA (256 threads of up to 32 registers, no shared memory of
// its own) fit an SM together, whatever its card's SM count: their registers in the SM's 65,536 and in a
// sub-partition's quarter of them (three of the form's warps and two of the copy's), and both forms' rings, as
// deep as the plan picks them, in the shared memory beside the two CTAs' 1,024-byte reserves. The launch's
// registers are the most that do (a step of 8 more does not fit), and hold what setmaxnreg deals out.
void persistent_beside_copy_case() {
  const int32_t launch = lp::kPersistentLaunchRegisters;
  const auto quarter = [](int32_t registers) { return 3 * 32 * registers + lp::kCopyThreads / 4 * lp::kCopyRegisters; };
  expect(launch == 144 && launch % 8 == 0, "144 registers a thread at the launch");
  expect(lp::kPersistentThreads == 384 && lp::kPersistentThreads * launch + lp::kCopyThreads * lp::kCopyRegisters <= lp::kSmRegisters,
         "a persistent CTA and a copy CTA in an SM's registers");
  expect(quarter(launch) <= lp::kSmRegisters / 4 && quarter(launch + 8) > lp::kSmRegisters / 4,
         "and in a sub-partition's quarter, which 8 registers more would not leave");
  expect(32 * (2 * lp::kPersistentMmaRegisters + lp::kPersistentLoaderRegisters) <= 3 * 32 * launch,
         "a quarter's two multiplying warps and its loading one within its launch registers");
  for (const Card &card : kCards) {
    const uint32_t rows[1] = {8192};
    const lp::Fp8LinearPersistentPlan wide = lp::fp8_linear_persistent_plan(card.record, 2048, 1, rows, true);
    const lp::Fp8PersistentPlan fp8 = lp::fp8_persistent_plan(card.record, 1, 2048, 8192, true);
    const uint32_t sms = static_cast<uint32_t>(card.record.sms);
    expect(wide.ctas == sms && fp8.ctas == sms, at(card, "both forms on every SM, the copies' too"));
    expect(wide.smem + 2048 <= card.record.smem_per_sm && fp8.smem + 2048 <= card.record.smem_per_sm,
           at(card, "both rings leave a copy CTA its shared memory"));
  }
  // The copy: one cluster of 8 where the card has clusters, with the 16 CTAs' loads in flight, and the CTAs
  // asked for where it has none.
  for (const Card &card : kCards) {
    const lp::CopyLaunch copy = lp::copy_launch(card.record, 16);
    expect(copy.ctas == 8 && copy.cluster == 8 && copy.ctas * copy.loads == 16, at(card, "the copy is one cluster of 8, two loads a thread"));
    expect(lp::copy_launch(card.record, 4).ctas == 4 && lp::copy_launch(card.record, 4).cluster == 4, at(card, "4 CTAs asked for: a cluster of 4"));
  }
  constexpr lp::CopyLaunch kAmpere = lp::copy_launch(lp::DeviceRecord{82, 6ll << 20, 100 << 10, 8, 6}, 16);
  expect(kAmpere.ctas == 16 && kAmpere.cluster == 0 && kAmpere.loads == 1, "no clusters before compute capability 9.0: the 16 CTAs");
  constexpr lp::DeviceRecord kTight{170, 96ll << 20, 99424 + 2047, 12, 0};
  expect(lp::fp8_persistent_stages(kTight) == 3, "a byte short of a copy CTA's reserve beside 4 stages: 3");
}

// GitHub #956, round 3: the 16-bit route's persistent form (fp8_linear_persistent_plan). On both cards: its
// ring (5 stages of 16 KB, their barriers and the warps' release words: 83,056 bytes with the alignment's
// 1,024); one CTA an SM; every
// share a run of whole pieces the kernel's walk (fp8_linear_persistent_piece) gives, each within a column
// and at most 8 rows, the shares in order covering every atom once; the time-equal shares' slowest CTA
// within 4% of their mean on the products a chunk runs, where shares equal in atoms leave the GDN's one
// launch (its a and b, 32 outputs each, two narrow columns at the walk's end) a CTA 15% or more past it
// on the RTX 5090; on the RTX 5090 the a|b columns' 1,024 atoms at 2,048 tokens spread over three shares
// or more, a piece of them at the loader's floor, and the out projection's shares that cross a column's
// edge fewer atoms
// than those that do not; and the take rule: every product a 2,048- or 4,096-token chunk runs on this
// route takes the form, and the GDN's one launch at every width a chunk is served at (2,048 to 16,384 tokens,
// its two modelled times within 6%), a narrow call on a smaller
// tile keeps its route.
void fp8_linear_persistent_case() {
  struct Call {
    std::vector<uint32_t> rows;
    uint32_t cols, tokens;
    bool one_launch, chunk;
    const char *what;
  };
  const Call calls[] = {
      {{8192, 4096, 32, 32}, 2048, 2048, true, true, "GDN qkv|z|a|b"},
      {{8192, 4096, 32, 32}, 2048, 4096, true, true, "GDN qkv|z|a|b"},
      {{8192, 4096, 32, 32}, 2048, 8192, true, true, "GDN qkv|z|a|b"},
      {{8192, 4096, 32, 32}, 2048, 12288, true, true, "GDN qkv|z|a|b"},
      {{8192, 4096, 32, 32}, 2048, 16384, true, true, "GDN qkv|z|a|b"},
      {{8192, 4096, 32, 32}, 2048, 129, true, false, "GDN qkv|z|a|b"},
      {{8192, 4096, 32, 32}, 2048, 9, true, false, "GDN qkv|z|a|b"},
      {{8192, 512, 512}, 2048, 2048, true, true, "QSA q|k|v"},
      {{8192, 512, 512}, 2048, 4096, true, true, "QSA q|k|v"},
      {{2048}, 4096, 2048, false, true, "GDN out"},
      {{2048}, 4096, 4096, false, true, "GDN out"},
      {{10240, 6144, 48, 48}, 2560, 2048, true, true, "Flash-Next GDN qkv|z|a|b"},
      {{208, 48, 16, 240}, 2048, 300, true, false, "ragged [208|48|16|240]"},
  };
  for (const Card &c : kCards) {
    for (const Call &call : calls) {
      const std::string name = std::string(c.name) + " " + call.what + " x " + std::to_string(call.tokens);
      const uint32_t count = static_cast<uint32_t>(call.rows.size());
      const lp::Fp8LinearPersistentPlan p = lp::fp8_linear_persistent_plan(c.record, call.tokens, count, call.rows.data(), true);
      const lp::Fp8LinearPersistentPlan q = lp::fp8_linear_persistent_plan(c.record, call.tokens, count, call.rows.data(), false);
      expect(p.stages == 5 && p.smem == 83056, name + ": a ring of 5 stages, 83,056 bytes");
      uint64_t atoms = 0;
      for (uint32_t r : call.rows) atoms += (call.tokens + 15) / 16 * (r / 8);
      expect(p.layout.first[count] == atoms, name + ": the call's atoms");
      expect(p.ctas == std::min<uint64_t>(atoms, static_cast<uint64_t>(c.record.sms)), name + ": one CTA an SM");
      for (const lp::Fp8LinearPersistentPlan *plan : {&p, &q}) {
        bool ok = plan->begin[0] == 0 && plan->begin[plan->ctas] == atoms;
        for (uint32_t i = 0; i < plan->ctas && ok; ++i) {
          ok = plan->begin[i] < plan->begin[i + 1];
          for (uint32_t a = plan->begin[i]; ok && a < plan->begin[i + 1];) {
            const lp::Fp8LinearPersistentPiece pc = lp::fp8_linear_persistent_piece(plan->layout, a, plan->begin[i + 1]);
            const uint32_t s = pc.seg, groups = pc.col < plan->layout.whole[s] ? 32 : plan->layout.tail[s];
            ok = pc.next > a && pc.next <= plan->begin[i + 1] && pc.rows >= 1 && pc.rows <= 8 &&
                 pc.row0 + pc.rows <= plan->layout.row_units && pc.groups == groups && pc.lo < groups && pc.hi >= 1 &&
                 pc.hi <= groups && (pc.rows > 1 || pc.lo < pc.hi) &&
                 pc.next - a == (pc.rows - 1) * groups + pc.hi - pc.lo;
            a = pc.next;
          }
        }
        expect(ok, name + (plan == &p ? ": the time-equal" : ": the atom-equal") + " shares, whole pieces of the walk, cover every atom once");
      }
      auto spread = [&](const lp::Fp8LinearPersistentPlan &plan) {
        uint64_t sum = 0;
        for (uint32_t i = 0; i < plan.ctas; ++i) sum += lp::fp8_linear_persistent_share_time(plan.layout, plan.begin[i], plan.begin[i + 1]);
        return static_cast<double>(plan.time) * plan.ctas / static_cast<double>(sum);
      };
      if (call.chunk) {
        // Within 4%: a share's boundary inside a narrow column leaves a short piece on each side, which pays
        // the loader floor's fixed part the rows' weights spread over 8 rows (3.3% on the GDN one launch).
        expect(spread(p) <= 1.04, name + ": the time-equal shares' slowest CTA within 4% of their mean (" + std::to_string(spread(p)) + ")");
        const lp::Fp8SharesPlan r2 = lp::fp8_linear_shares_plan(c.record, 2, p.layout.first[count] / p.layout.row_units * 8,
                                                                call.cols, call.tokens, false);
        expect(lp::fp8_linear_persistent_takes(p, r2, call.cols, call.one_launch), name + ": the chunk's product takes the form");
      }
      if (&c == &kCards[0] && call.chunk && count == 4 && call.rows[2] == 32) {
        expect(spread(q) >= 1.15, name + ": shares equal in atoms leave a CTA 15% past the mean (" + std::to_string(spread(q)) + ")");
      }
    }
  }
  // The RTX 5090 at 2,048 tokens: the a|b columns' 1,024 atoms (2 x 128 rows x 4 groups, at the walk's end)
  // spread over at least three shares, each piece of them at the loader's floor (1,000 + 275 x 8 clocks a
  // stage of 8 rows, against 922 by its MMAs).
  {
    const uint32_t rows[4] = {8192, 4096, 32, 32};
    const lp::Fp8LinearPersistentPlan p = lp::fp8_linear_persistent_plan(kRtx5090, 2048, 4, rows, true);
    const uint32_t ab = p.layout.first[2];
    uint32_t holders = 0;
    for (uint32_t i = 0; i < p.ctas; ++i) holders += p.begin[i + 1] > ab ? 1u : 0u;
    expect(holders >= 3, "RTX 5090 GDN qkv|z|a|b x 2048: the a|b columns spread over " + std::to_string(holders) + " shares");
    const lp::Fp8LinearPersistentPiece narrow = lp::fp8_linear_persistent_piece(p.layout, ab, ab + 8 * 4);
    expect(narrow.groups == 4 && narrow.rows == 8 && lp::fp8_linear_persistent_stage_clocks(narrow) == 3200,
           "RTX 5090 GDN qkv|z|a|b x 2048: a piece of the a column, 8 rows of 4 groups, at the floor's 3,200 clocks a stage");
  }
  // The out projection at 2,048 tokens on the RTX 5090: 8 columns of 128 rows; a share crossing a column's
  // edge holds fewer atoms than the median share.
  {
    const uint32_t rows[1] = {2048};
    const lp::Fp8LinearPersistentPlan p = lp::fp8_linear_persistent_plan(kRtx5090, 2048, 1, rows, true);
    std::vector<uint32_t> sizes;
    for (uint32_t i = 0; i < p.ctas; ++i) sizes.push_back(p.begin[i + 1] - p.begin[i]);
    std::vector<uint32_t> sorted = sizes;
    std::sort(sorted.begin(), sorted.end());
    const uint32_t median = sorted[sorted.size() / 2], column = 128 * 32;
    bool ok = true;
    int crossing = 0;
    for (uint32_t i = 0; i < p.ctas; ++i) {
      if (p.begin[i] / column != (p.begin[i + 1] - 1) / column) {
        ++crossing;
        ok = ok && sizes[i] < median;
      }
    }
    expect(crossing >= 1 && ok, "RTX 5090 GDN out x 2048: the shares crossing a column's edge hold fewer atoms (" +
                                    std::to_string(crossing) + " of them)");
  }
  // A narrow call on a smaller tile (the GDN qkv alone at 9 tokens) keeps its route.
  for (const Card &c : kCards) {
    const uint32_t rows[1] = {8192};
    const lp::Fp8LinearPersistentPlan p = lp::fp8_linear_persistent_plan(c.record, 9, 1, rows, true);
    const lp::Fp8SharesPlan r2 = lp::fp8_linear_shares_plan(c.record, 2, 8192, 2048, 9, false);
    expect(!lp::fp8_linear_persistent_takes(p, r2, 2048, false), std::string(c.name) + " GDN qkv x 9: keeps the smaller tile");
  }
}

// The review of spec #954: the paired GEMVs' warps a CTA (fp8_linear.cu's sized form, f6_linear.cu), two where
// the call's CTAs at two warps still cover every SM, else one:
//   the RTX 5090, 170 SMs: 512 warps (1,024 rows), 256 CTAs >= 170: 2; 320 warps, 160 CTAs < 170: 1;
//   the 36-SM card: 320 warps, 160 >= 36: 2; 64 warps, 32 < 36: 1;
//   a card that did not say its SMs (0): 2.
void paired_gemv_case() {
  expect(lp::paired_gemv_warps_per_cta(kRtx5090, 512) == 2, at(kCards[0], "512 warps: two a CTA"));
  expect(lp::paired_gemv_warps_per_cta(kRtx5090, 320) == 1, at(kCards[0], "320 warps: one a CTA"));
  expect(lp::paired_gemv_warps_per_cta(kCard36, 320) == 2, at(kCards[1], "320 warps: two a CTA"));
  expect(lp::paired_gemv_warps_per_cta(kCard36, 64) == 1, at(kCards[1], "64 warps: one a CTA"));
  expect(lp::paired_gemv_warps_per_cta(lp::DeviceRecord{}, 64) == 2, "no SM count: two a CTA");
}

// GitHub #980: fp8_linear.cu's sized form, a call's tokens a warp, warps a CTA and CTAs, `pairs` of two rows:
//   the RTX 5090, 170 SMs, splits up to 170 x 64 = 10,880 pairs: Qwen4-35B-A3B's GDN in-projection (12,352
//   rows, 6,176 pairs), o_proj (1,024) and shared gate|up (256), not the head (124,160); never under 4 tokens;
//   the 36-SM card splits up to 2,304 pairs: o_proj, not the in-projection.
void split_gemv_case() {
  const auto is = [](const lp::PairedGemvShape &g, int32_t tokens, int32_t warps, int32_t ctas) {
    return g.warp_tokens == tokens && g.warps_per_cta == warps && g.ctas == ctas;
  };
  expect(is(lp::paired_gemv_shape(kRtx5090, 6176, 2048, 8), 4, 4, 3088), at(kCards[0], "6,176 pairs x 8: split"));
  expect(is(lp::paired_gemv_shape(kRtx5090, 1024, 2048, 5), 3, 4, 512), at(kCards[0], "1,024 pairs x 5: 3 tokens a warp"));
  expect(is(lp::paired_gemv_shape(kRtx5090, 256, 2048, 4), 2, 4, 128), at(kCards[0], "256 pairs x 4: split"));
  expect(is(lp::paired_gemv_shape(kRtx5090, 256, 2048, 3), 3, 1, 256), at(kCards[0], "256 pairs x 3: one warp a pair"));
  expect(is(lp::paired_gemv_shape(kRtx5090, 124160, 2048, 8), 8, 2, 62080), at(kCards[0], "the head x 8: one warp a pair"));
  expect(is(lp::paired_gemv_shape(kRtx5090, 10880, 2048, 8), 4, 4, 5440), at(kCards[0], "10,880 pairs: the last split"));
  expect(is(lp::paired_gemv_shape(kRtx5090, 10881, 2048, 8), 8, 2, 5441), at(kCards[0], "10,881 pairs: not split"));
  expect(is(lp::paired_gemv_shape(kRtx5090, 1024, 512, 7), 7, 2, 512), at(kCards[0], "Qwen4 shared down x 7: not split"));
  expect(is(lp::paired_gemv_shape(kRtx5090, 1024, 512, 8), 4, 4, 512), at(kCards[0], "Qwen4 shared down x 8: split"));
  expect(is(lp::paired_gemv_shape(kRtx5090, 6656, 2560, 5), 5, 2, 3328), at(kCards[0], "Flash-Next q|k|v x 5: not split"));
  expect(is(lp::paired_gemv_shape(kRtx5090, 6656, 2560, 7), 4, 4, 3328), at(kCards[0], "Flash-Next q|k|v x 7: split"));
  expect(is(lp::paired_gemv_shape(kCard36, 1024, 2048, 8), 4, 4, 512), at(kCards[1], "1,024 pairs x 8: split"));
  expect(is(lp::paired_gemv_shape(kCard36, 6176, 2048, 8), 8, 2, 3088), at(kCards[1], "6,176 pairs x 8: not split"));
  expect(is(lp::paired_gemv_shape(lp::DeviceRecord{}, 256, 2048, 8), 8, 2, 128), "no SM count: not split");
}

// GitHub #983: fp8_linear_verify.cu's grid, a warp 16 rows (a SwiGLU's 8) x 16 tokens, 4 warps a CTA, 2 or 1:
//   the RTX 5090, 170 SMs: 4 from 680 warps, 2 from 340, else 1. Qwen4-35B-A3B's GDN in-projection (12,352
//   rows) x 16: 772 warps; o_proj (2,048) x 32: 128 x 2 = 256; x 64: 512; the shared gate|up (512 rows of 8)
//   x 17: 64 x 2 = 128; the head (248,320) x 32: 15,520 x 2 = 31,040;
//   the 36-SM card: 4 from 144, 2 from 72. o_proj x 16: 128 warps; x 32: 256;
//   a card that did not say its SMs (0): 4. 640 rows x 9: 40 warps.
// GitHub #986: flash_next/hc_verify.cu's up launch, the hyper-connection mix_up (8,192 rows) by 9 to 64 rows:
//   on the RTX 5090 x 16, 512 warps; x 32, 1,024; x 64, 2,048; on the 36-SM card x 9, 512.
void verify_case() {
  const auto is = [](const lp::VerifyShape &g, int32_t groups, int32_t warps, int32_t ctas) {
    return g.token_groups == groups && g.warps_per_cta == warps && g.ctas == ctas;
  };
  expect(is(lp::verify_shape(kRtx5090, 12352, 16, 16), 1, 4, 193), at(kCards[0], "12,352 rows x 16: four warps a CTA"));
  expect(is(lp::verify_shape(kRtx5090, 2048, 16, 32), 2, 1, 256), at(kCards[0], "2,048 rows x 32: one warp a CTA"));
  expect(is(lp::verify_shape(kRtx5090, 2048, 16, 64), 4, 2, 256), at(kCards[0], "2,048 rows x 64: two warps a CTA"));
  expect(is(lp::verify_shape(kRtx5090, 512, 8, 17), 2, 1, 128), at(kCards[0], "the SwiGLU's 512 rows x 17: one warp a CTA"));
  expect(is(lp::verify_shape(kRtx5090, 248320, 16, 32), 2, 4, 7760), at(kCards[0], "the head x 32: four warps a CTA"));
  expect(is(lp::verify_shape(kCard36, 2048, 16, 16), 1, 2, 64), at(kCards[1], "2,048 rows x 16: two warps a CTA"));
  expect(is(lp::verify_shape(kCard36, 2048, 16, 32), 2, 4, 64), at(kCards[1], "2,048 rows x 32: four warps a CTA"));
  expect(is(lp::verify_shape(lp::DeviceRecord{}, 640, 16, 9), 1, 4, 10), "no SM count: four warps a CTA");
  expect(is(lp::verify_shape(kRtx5090, 8192, 16, 16), 1, 2, 256), at(kCards[0], "mix_up x 16: two warps a CTA"));
  expect(is(lp::verify_shape(kRtx5090, 8192, 16, 32), 2, 4, 256), at(kCards[0], "mix_up x 32: four warps a CTA"));
  expect(is(lp::verify_shape(kRtx5090, 8192, 16, 64), 4, 4, 512), at(kCards[0], "mix_up x 64: four warps a CTA"));
  expect(is(lp::verify_shape(kCard36, 8192, 16, 9), 1, 4, 128), at(kCards[1], "mix_up x 9: four warps a CTA"));
}

// Qwen4-35B-A3B's NVFP4 experts for decode and verify rows; the runtime's input is the kernel's CTAs an SM,
// here 8, the most of 256 threads an SM's 2,048 hold.
void drawn_work_case() {
  expect(lp::drawn_work_ctas(kRtx5090, 8) == 1360, at(kCards[0], "8 CTAs an SM fill the card with 1,360"));
  expect(lp::drawn_work_ctas(kCard36, 8) == 288, at(kCards[1], "8 CTAs an SM fill the card with 288"));
  expect(lp::drawn_work_ctas(kRtx5090, 0) == 0, "no image of the kernel: no launch");
  expect(lp::drawn_work_ctas(lp::DeviceRecord{}, 8) == 0, "no SM count: no launch");
}

int main() {
  indexer_case();
  paired_gemv_case();
  split_gemv_case();
  verify_case();
  drawn_work_case();
  fp8_linear_case();
  fp8_linear_shares_case();
  persistent_beside_copy_case();
  fp8_linear_persistent_case();
  fp8_gemm_case();
  fp8_gemm_long_case();
  fp8_gemm_persistent_case();
  experts_w8a8_case();
  sparse_prompt_case();
  sparse_rows_case();
  sparse_union_rows_case();
  hc8_case();
  hc8_down_plan_case();
  hc_mix_wave_case();
  hc_row_loop_case();
  hc_beside_copy_case();
  if (failures != 0) {
    std::fprintf(stderr, "ignis_kernel_launch_plan_test: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("ignis_kernel_launch_plan_test: OK\n");
  return 0;
}
