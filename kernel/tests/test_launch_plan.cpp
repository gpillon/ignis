// GitHub #955 (spec #954): the launch plans of the prompt kernels spec #954 changes -- OURS. Each plan
// is a pure function of the device record (kernel/src/launch_plan.h): the QSA indexer's wave and its
// prompt score's grid, the dense products' 16-bit route (the tiled form's tile, the portable form's
// grid), their FP8 route's tile, the trellis experts' 8-bit prompt route, the QSA sparse attend's
// prompt forms, the hyper-connection mixes' 8-bit products and their prompt norm's loop (#958). Each is held here on two cards, the RTX 5090 (170 SMs, 96 MiB of L2) and a 36-SM card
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
#include <string>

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

// The two MoE sets the 8-bit expert route is compiled for (kernel/include/ignis_moe.h's geometries).
constexpr lp::ExpertsW8a8Set kQwen4Experts{2048, 512, true, 256};
constexpr lp::ExpertsW8a8Set kFlashNextExperts{2560, 640, false, 512};

std::string at(const Card &card, const std::string &what) { return std::string(card.name) + ": " + what; }

// The QSA indexer. A prompt chunk's wave follows the card's L2 (GitHub #950): the largest power of two
// times one 64-row score tile whose footprint -- a row's scores (4 bytes a block), queries (1 KiB) and
// selection (2,051 tokens of 4 bytes), 4 x blocks + 9,228 bytes, and the lane's block keys (256 bytes a
// block) -- fits 7/8 of the L2 (RTX 5090: 88,080,384 bytes; the 36-SM card: 29,360,128), one tile where
// none does, at most the rows and what the scratch room holds (each of the queries' and the scores'
// buffers 256-byte aligned). The load's scratch keeps a 256-row wave at the load's bound. The prompt
// score's grid is one wave of CTAs: each row tile takes floor(SMs x CTAs an SM / row tiles) CTAs (at
// least one), each walking span = ceil(stages / that) stages of 32 blocks. The score's 80 KiB of shared
// memory holds one CTA an SM on both cards (the occupancy the runtime reports, an input).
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
  };
  for (const auto &c : waves) {
    const int32_t got = lp::indexer_wave_rows(c.card.record, c.rows, c.blocks, 2051, c.room);
    expect(got == c.wave, at(c.card, std::string("indexer wave, ") + c.what + ": got " + std::to_string(got)));
  }
  const struct {
    const Card &card;
    int32_t rows, bound_blocks;
    uint32_t x, y;
    int32_t span;
    const char *what;
  } cases[] = {
      // A 2,048-token chunk's last 256-row wave at 65,536 tokens: 16,384 blocks, 512 stages, 4 row tiles.
      {kCards[0], 256, 16384, 40, 4, 13, "65,536 tokens: 42 CTAs a tile, span ceil(512 / 42) = 13, 40 x 4 CTAs"},
      {kCards[1], 256, 16384, 9, 4, 57, "65,536 tokens: 9 CTAs a tile, span ceil(512 / 9) = 57, 9 x 4 CTAs"},
      // About 254,000 tokens: 63,500 blocks, 1,985 stages; #931's span (47) split a tile into 43, 172 CTAs.
      {kCards[0], 256, 63500, 42, 4, 48, "254,000 tokens: span ceil(1,985 / 42) = 48, 42 x 4 = 168 CTAs"},
      {kCards[1], 256, 63500, 9, 4, 221, "254,000 tokens: span ceil(1,985 / 9) = 221, 9 x 4 CTAs"},
      {kCards[1], 64, 63500, 36, 1, 56, "254,000 tokens, one tile: span ceil(1,985 / 36) = 56, 36 CTAs"},
      // 4,096 tokens: 1,024 blocks, 32 stages.
      {kCards[0], 256, 1024, 32, 4, 1, "4,096 tokens: span ceil(32 / 42) = 1, 32 x 4 CTAs"},
      {kCards[1], 256, 1024, 8, 4, 4, "4,096 tokens: span ceil(32 / 9) = 4, 8 x 4 CTAs"},
      // The plan's waves: 1,024 rows at 65,536 tokens, 2,048 at 16,384 (#931's span gave 176 and 192 CTAs).
      {kCards[0], 1024, 16384, 10, 16, 52, "1,024 rows at 65,536 tokens: span ceil(512 / 10) = 52, 10 x 16 CTAs"},
      {kCards[0], 2048, 4096, 5, 32, 26, "2,048 rows at 16,384 tokens: span ceil(128 / 5) = 26, 5 x 32 CTAs"},
      {kCards[1], 1024, 4096, 2, 16, 64, "1,024 rows at 16,384 tokens: span ceil(128 / 2) = 64, 2 x 16 CTAs"},
      // A wave's tail of 100 rows (2 row tiles) and one row with no block yet (one stage).
      {kCards[0], 100, 16384, 74, 2, 7, "a 100-row tail: span ceil(512 / 85) = 7, 74 x 2 CTAs"},
      {kCards[1], 1, 0, 1, 1, 1, "one row, no block: one stage, one CTA"},
  };
  for (const auto &c : cases) {
    const lp::IndexerScoreGrid g = lp::indexer_score_grid(c.card.record, 1, c.rows, c.bound_blocks);
    expect(g.x == c.x && g.y == c.y && g.span == c.span,
           at(c.card, std::string("indexer score, ") + c.what + ": got " + std::to_string(g.x) + " x " +
                          std::to_string(g.y) + ", span " + std::to_string(g.span)));
    expect(static_cast<int64_t>(g.x) * g.y <= std::max<int64_t>(c.card.record.sms, g.y),
           at(c.card, std::string("indexer score, ") + c.what + ": more CTAs than one wave"));
  }
}

// The dense products' 16-bit route. Its tiled form (#822) takes the largest tile no taller than twice
// the call's tokens whose grid gives the SMs at least 0.6 CTA each, else the smallest; tiles are
// tokens x outputs, 128 x 128, 64 x 64, 32 x 64. Its portable form runs 128 tokens x 128 outputs a
// CTA, 64 gate and 64 up outputs in the SwiGLU form, on every card.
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
// memory holds beside two tiles' scales (2 x (128 x 4 + 256 x 2) = 2,048 bytes, a barrier each) and the
// 1,024 bytes CUDA reserves a CTA, at most 8, none below 2: on 100 KiB (102,400 bytes) 4 x 24,592 +
// 2,064 = 100,432 bytes, and a fifth stage would take 125,024. Its grid is a CTA for each SM (the
// occupancy the runtime reports for 100,432 bytes: one), no more than the call's work: its tiles of 128
// tokens x 256 outputs in stride, its 32-output slabs of each 128-token tile balanced. Where the long
// product's own rule takes a call (above), the persistent form, on a card whose ring holds two stages and
// where the kernel runs: balanced where a CTA's share of the slabs is at least 16 (two default tiles), in
// stride below it; elsewhere, and with no occupancy, the rule above.
void fp8_gemm_persistent_case() {
  for (const Card &card : kCards) {
    expect(lp::fp8_persistent_stages(card.record) == 4, at(card, "the persistent ring holds 4 stages"));
    expect(lp::fp8_persistent_smem(4) == 100432, at(card, "4 stages and the scales take 100,432 bytes"));
  }
  constexpr lp::DeviceRecord kSmem228{170, 96ll << 20, 228 * 1024, 12, 0};
  constexpr lp::DeviceRecord kSmem48{170, 96ll << 20, 48 * 1024, 12, 0};
  expect(lp::fp8_persistent_stages(kSmem228) == 8, "228 KiB an SM: 9 stages would fit (224,416 bytes), 8 at most");
  expect(lp::fp8_persistent_stages(kSmem48) == 0, "48 KiB an SM: one stage (27,680 bytes with the reserve), none");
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
    expect(p.stages == 4 && p.smem == 100432 && p.work == c.work && p.ctas == c.ctas,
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
// 100,400 B an item x 128 gate and 128 up outputs, its stages handed over by mbarriers (4 x 384; one fits
// an SM, 101,424 <= 102,400; `128-ahead` the same with the decode a k-block ahead, `128-barrier` with a CTA
// barrier a k-block, the default below compute capability 9), down a 256-thread 128 x 128 CTA of 50,176 B
// (384 x 16; two fit an SM, 2 x 51,200 = 102,400); a narrower call defaults to the 64-row tiles.
// IGNIS_MOE_W8A8_TILES's `down` keeps down's and runs gate/up's 64-row CTA on each half of an
// item (4 x 768, 256 threads); `64` round 2's tiles on the grouping's items: gate/up 4 x items, down items
// x 8, 256 threads. Flash-Next's (2,560 hidden, 640 intermediate) runs gate/up as items x 5 and down as
// items x 10, 512 threads each, with no prepare, whatever the tiles say.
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
  // 51,200, gate/up's 101,424), so whatever the tiles say the route runs round 2's 64-row ones.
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

// GitHub #949: the rows the Union form groups, from the card's L2 and capability. Worked by hand from the plan's
// rule (launch_plan.h sparse_union_rows), a key of a row's list costing the larger of its MMA, U(n) x 8,192 / (500 x
// share) clocks of an SM (one row: 16,384 / (500 x 0.47) = 69.7; 2 rows 1.41 x 38.1 = 53.7; 4 rows 1.94 x 38.1 = 73.9;
// 8 rows 2.68 x 28.2 = 75.7), and its gathers, U(n) x 1,024 / (n x rate):
//   the RTX 5090: the DRAM serves 1.5% of the gathers on its 96 MiB, 4.4 / 0.015 = 293 bytes a clock, so the
//     L2's 14.9 bind: gathers 68.7 / 48.5 / 33.3 / 23.0 (1, 2, 4, 8 rows): costs 69.7, 53.7, 73.9, 75.7: 2;
//   the 36-SM card: 32 MiB, 4.5% to the DRAM, 97.8 a clock, the L2's 14.9 bind: the same costs: 2;
//   a card of 2 MiB of L2: 72% to the DRAM, 4.4 / 0.72 = 6.11 a clock: gathers 167.6 / 118.1 / 81.3 / 56.1,
//     costs 167.6, 118.1, 81.3, 75.7: 8, the larger group's fewer bytes paying where the DRAM binds;
//   an RTX 30 or RTX 40 card (8.x): 1.
void sparse_union_rows_case() {
  constexpr lp::DeviceRecord kSmallL2{24, 2ll << 20, 100 * 1024, 12, 0};
  constexpr lp::DeviceRecord kAmpere{82, 6ll << 20, 100 * 1024, 8, 6};
  expect(lp::sparse_union_rows(kRtx5090) == 2, at(kCards[0], "the Union form groups 2 rows"));
  expect(lp::sparse_union_rows(kCard36) == 2, at(kCards[1], "the Union form groups 2 rows"));
  expect(lp::sparse_union_rows(kSmallL2) == 8, "a card of 2 MiB of L2: the Union form groups 8 rows");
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
    const int32_t groups = lp::hc8_up_groups(c.card.record, c.rows, 2048);
    expect(split == c.split && groups == c.groups,
           at(c.card, std::string("HC 8-bit products, ") + c.what + ": got split " + std::to_string(split) + ", " +
                          std::to_string(groups) + " up CTAs a row tile"));
  }
}

// The hyper-connection mixes' prompt norm in a loop over rows (#958, round 2): CTAs = min(SMs x the
// kernel's CTAs an SM, ceil(rows / 2)), its two groups a CTA walking the rest of the wave's rows; a row's
// residual copied ahead (2) with nothing pending, its loads at its top (0) with an inject or a combine
// pending, whatever the card. Its 98,304 bytes of shared memory hold one CTA an SM on both cards (the
// occupancy the runtime reports, an input); 0 where they do not fit: no loop.
void hc_row_loop_case() {
  const struct {
    const Card &card;
    int32_t ctas_per_sm, rows;
    bool pending;
    uint32_t ctas;
    int32_t ahead;
    const char *what;
  } cases[] = {
      {kCards[0], 1, 1024, true, 170, 0, "a 1,024-row wave after an inject: 512 groups' worth > 170 CTAs, 3 or 4 rows a group"},
      {kCards[0], 1, 1024, false, 170, 2, "a 1,024-row wave, nothing pending: its residual copied ahead"},
      {kCards[0], 1, 340, true, 170, 0, "340 rows: 170 CTAs, a row a group"},
      {kCards[0], 1, 341, false, 170, 2, "341 rows: 171 > 170, one group walks two"},
      {kCards[0], 1, 16, true, 8, 0, "16 rows: 8 CTAs"},
      {kCards[0], 1, 5, false, 3, 2, "5 rows: 3 CTAs, a group idle"},
      {kCards[0], 0, 1024, true, 0, 0, "the kernel does not fit: no loop"},
      {kCards[1], 1, 1024, true, 36, 0, "a 1,024-row wave after an inject: 36 CTAs, 14 or 15 rows a group"},
      {kCards[1], 1, 1024, false, 36, 2, "a 1,024-row wave, nothing pending"},
      {kCards[1], 1, 72, true, 36, 0, "72 rows: 36 CTAs, a row a group"},
      {kCards[1], 1, 73, false, 36, 2, "73 rows: 37 > 36"},
      {kCards[1], 1, 16, true, 8, 0, "16 rows: 8 CTAs"},
  };
  for (const auto &c : cases) {
    const lp::HcRowLoopPlan p = lp::hc_row_loop_plan(c.card.record, c.ctas_per_sm, c.rows, c.pending);
    expect(p.ctas == c.ctas && p.ahead == c.ahead,
           at(c.card, std::string("HC norm loop, ") + c.what + ": got " + std::to_string(p.ctas) + " CTAs, ahead " +
                          std::to_string(p.ahead)));
  }
}

}  // namespace

int main() {
  indexer_case();
  fp8_linear_case();
  fp8_gemm_case();
  fp8_gemm_long_case();
  fp8_gemm_persistent_case();
  experts_w8a8_case();
  sparse_prompt_case();
  sparse_union_rows_case();
  hc8_case();
  hc_row_loop_case();
  if (failures != 0) {
    std::fprintf(stderr, "ignis_kernel_launch_plan_test: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("ignis_kernel_launch_plan_test: OK\n");
  return 0;
}
