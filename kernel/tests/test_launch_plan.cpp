// GitHub #955 (spec #954): the launch plans of the prompt kernels spec #954 changes -- OURS. Each plan
// is a pure function of the device record (kernel/src/launch_plan.h): the QSA indexer's wave and its
// prompt score's grid, the dense products' 16-bit route (the tiled form's tile, the portable form's
// grid), their FP8 route's tile, the trellis experts' 8-bit prompt route and the QSA sparse attend's
// prompt forms. Each is held here on two cards, the RTX 5090 (170 SMs, 96 MiB of L2) and a 36-SM card
// with 32 MiB of L2 (the RTX 5060 Ti's figures, the card spec #954 projects onto), at the shapes the
// stages run; every expected value is worked out by hand from the rule each plan states, and on the
// RTX 5090 it is the grid each kernel launched before #955.
//
// Pure host logic, built without any CUDA library (kernel/tests/CMakeLists.txt links nothing), so this
// test can create no CUDA context: it runs on a card another process holds, and on a host with none.

#include "launch_plan.h"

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
constexpr lp::ExpertsW8a8Set kQwen4Experts{2048, 512, true};
constexpr lp::ExpertsW8a8Set kFlashNextExperts{2560, 640, false};

std::string at(const Card &card, const std::string &what) { return std::string(card.name) + ": " + what; }

// The QSA indexer: a wave of 256 rows on both cards (today's constant, #950 makes it follow the L2), and
// the prompt score's grid, one wave of CTAs whatever the card: each CTA walks `span` stages of 32
// blocks of its 64-row tile, span = ceil(stages x row tiles / (SMs x CTAs an SM)). The score's
// 80 KiB of shared memory holds one CTA an SM on both (the occupancy the runtime reports, an input).
void indexer_case() {
  for (const Card &card : kCards) {
    expect(lp::indexer_wave_rows(card.record) == 256, at(card, "the indexer's wave is 256 rows"));
  }
  const struct {
    const Card &card;
    int32_t rows, bound_blocks;
    uint32_t x, y;
    int32_t span;
    const char *what;
  } cases[] = {
      // A 2,048-token chunk's last wave at 65,536 tokens: 16,384 blocks, 512 stages, 4 row tiles.
      {kCards[0], 256, 16384, 40, 4, 13, "65,536 tokens: span ceil(2,048 / 170) = 13, 40 x 4 CTAs"},
      {kCards[1], 256, 16384, 9, 4, 57, "65,536 tokens: span ceil(2,048 / 36) = 57, 9 x 4 CTAs"},
      // About 254,000 tokens: 63,500 blocks, 1,985 stages.
      {kCards[0], 256, 63500, 43, 4, 47, "254,000 tokens: span ceil(7,940 / 170) = 47, 43 x 4 CTAs"},
      {kCards[1], 256, 63500, 9, 4, 221, "254,000 tokens: span ceil(7,940 / 36) = 221, 9 x 4 CTAs"},
      // 4,096 tokens: 1,024 blocks, 32 stages.
      {kCards[0], 256, 1024, 32, 4, 1, "4,096 tokens: 128 stage tiles fit one wave, span 1"},
      {kCards[1], 256, 1024, 8, 4, 4, "4,096 tokens: span ceil(128 / 36) = 4, 8 x 4 CTAs"},
      // A wave's tail of 100 rows (2 row tiles) and one row with no block yet (one stage).
      {kCards[0], 100, 16384, 74, 2, 7, "a 100-row tail: span ceil(1,024 / 170) = 7, 74 x 2 CTAs"},
      {kCards[1], 1, 0, 1, 1, 1, "one row, no block: one stage, one CTA"},
  };
  for (const auto &c : cases) {
    const lp::IndexerScoreGrid g = lp::indexer_score_grid(c.card.record, 1, c.rows, c.bound_blocks);
    expect(g.x == c.x && g.y == c.y && g.span == c.span,
           at(c.card, std::string("indexer score, ") + c.what + ": got " + std::to_string(g.x) + " x " +
                          std::to_string(g.y) + ", span " + std::to_string(g.span)));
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

// The trellis experts' 8-bit prompt route (#825, #940): the same CTAs on every card. Qwen4-35B-A3B's
// set (2,048 hidden, 512 intermediate) prepares each sorted row's input first, eight rows a CTA, then
// runs gate/up as 4 output blocks x items and down as items x 8 column blocks, 256 threads each;
// Flash-Next's (2,560 hidden, 640 intermediate) runs gate/up as items x 5 and down as items x 10, 512
// threads each, with no prepare.
void experts_w8a8_case() {
  for (const Card &card : kCards) {
    const lp::ExpertsW8a8Plan q = lp::experts_w8a8_plan(card.record, kQwen4Experts, 16384, 700);
    expect(q.prepare.x == 2048 && q.prepare.y == 1 && q.prepare_threads == 256,
           at(card, "Qwen4-35B-A3B's 16,384 sorted rows: 2,048 prepare CTAs of 256 threads"));
    expect(q.gate_up.x == 4 && q.gate_up.y == 700 && q.down.x == 700 && q.down.y == 8 && q.threads == 256,
           at(card, "Qwen4-35B-A3B's 700 items: gate/up 4 x 700, down 700 x 8, 256 threads"));
    const lp::ExpertsW8a8Plan f = lp::experts_w8a8_plan(card.record, kFlashNextExperts, 20480, 900);
    expect(f.prepare.x == 0 && f.gate_up.x == 900 && f.gate_up.y == 5 && f.down.x == 900 && f.down.y == 10 &&
               f.threads == 512,
           at(card, "Flash-Next's 900 items: no prepare, gate/up 900 x 5, down 900 x 10, 512 threads"));
  }
}

// The QSA sparse attend's prompt forms (Qwen4-35B-A3B, 2 KV heads): the per-row form a CTA a row and
// head, Pairs two rows a CTA from the call's first position rounded down to even (n / 2 + 1 groups),
// Dense eight rows a CTA the same way ((n + 1) / 8 rounded up). The same on every card.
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
        {lp::SparsePromptForm::Pairs, 2048, 2, 1025, 1, 2, "Pairs, 2,048 rows: 2 x 1,025"},
        {lp::SparsePromptForm::Pairs, 1, 2, 1, 1, 2, "Pairs, one row: 2 x 1"},
        {lp::SparsePromptForm::Dense, 2048, 2, 257, 1, 8, "Dense, 2,048 rows: 2 x 257"},
        {lp::SparsePromptForm::Dense, 4096, 2, 513, 1, 8, "Dense, 4,096 rows: 2 x 513"},
        {lp::SparsePromptForm::Dense, 1, 2, 1, 1, 8, "Dense, one row: 2 x 1"},
    };
    for (const auto &c : cases) {
      const lp::SparsePromptPlan p = lp::sparse_prompt_plan(card.record, c.form, 2, c.rows);
      expect(p.grid.x == c.x && p.grid.y == c.y && p.grid.z == c.z && p.group_rows == c.group,
             at(card, std::string("sparse attend, ") + c.what + ": got " + std::to_string(p.grid.x) + " x " +
                          std::to_string(p.grid.y) + " x " + std::to_string(p.grid.z) + ", " +
                          std::to_string(p.group_rows) + " rows a group"));
    }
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
  if (failures != 0) {
    std::fprintf(stderr, "ignis_kernel_launch_plan_test: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("ignis_kernel_launch_plan_test: OK\n");
  return 0;
}
