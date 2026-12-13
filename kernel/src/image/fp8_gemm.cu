// ignis kernel leaf: the image model's FP8 W8A8 GEMM (spec image-model/02 acceptance 2, GitHub
// #319) -- OURS (kernel/include/ignis_image_gemm.h; ADR 0051 tier 1). The kernel is
// fp8_gemm_kernel.cuh's; this unit instantiates the tile configurations the C ABI runs: the default
// one, (GitHub #693) the 16-token one of the *_tile16 calls and (GitHub #941) the shared expert's
// tiles sized to the call, (GitHub #957) Qwen4-35B-A3B's five dense prompt products' too, and (GitHub
// #957, round 2) the persistent form of fp8_gemm_persistent.cuh (round 3: its six-bit form too). The other
// configurations exist for the bench's sweep and are built into
// the test and the bench, never into the leaf (kernel/tests/image_gemm_sweep.cu).

#include "fp8_gemm_kernel.cuh"
#include "fp8_gemm_persistent.cuh"
#include "ignis_f6_linear.h"
#include "ignis_image_gemm.h"
#include "../launch_plan.h"

#include <atomic>

static_assert(IGNIS_FP8_MAX_SEGMENTS == ignis_image::kMaxSegments, "the grouped GEMM takes ignis_fp8_segment's count");

namespace ignis_image {
namespace {

// GitHub #693 (spec #684): the tile of a call of at most 16 tokens -- the 27B's FP8 exception
// matrices at 9..16 tokens (kernel/src/fp8_exception.h). The default tile holds 128 tokens: such a
// call fills an eighth of it and launches 56 CTAs for the q | k | gate | v rows and 20 for an
// output projection, each running the whole tile's MMAs along K. 16 tokens x 64 output rows, two
// warps of 16 x 32, launches 224 and 80. An output takes the same k32 steps in the same order (BK
// 64 in both), at the same place in its m16n8k32 fragment, and the same epilogue, so the same bits.
using GemmTile16Config = TileConfig<16, 64, 64, 4, 1, 2, 1>;
static_assert(GemmTile16Config::BM == IGNIS_IMAGE_GEMM_TILE16_MAX_TOKENS, "the tile holds the calls' tokens");
static_assert(GemmTile16Config::BK == GemmDefaultConfig::BK, "the k32 steps of the default tile, in its order");
std::atomic<uint64_t> g_tile16_launches{0};

// GitHub #941 (spec #937): the shared expert's products on a tile sized to the call. At a 2,048-token
// chunk its gate and up [2 x 512][2048] launched 64 default tiles on the RTX 5090's 170 SMs, each
// the whole K: the call's time was one tile's, whatever the rows. The smaller tiles take the same
// k32 steps in the same order (BK 64, origins at multiples of 16 tokens and 8 rows), so the same bits.
// The sweep of 2026-12-10 (the prompt FP8 test's timing, 16 to 8,192 rows): 128 x 128 ran each
// product at least as fast as the default tile at every width (an SM issues as much of it, two CTAs
// beside each other, at half the grain), so the rule never picks the default tile there (GitHub #957:
// a long plain product's rule does, ignis_image_gemm_pick_tile_long); the 16-token tile never ran fastest.
using Gemm128x128Config = TileConfig<128, 128, 64, 3, 2, 4, 2>;
using Gemm64x64Config = TileConfig<64, 64, 64, 4, 2, 2, 3>;
using Gemm32x64Config = TileConfig<32, 64, 64, 4, 2, 2, 4>;
// GitHub #941, round 2: for a CTA alone on its SM (a grid of no more 128 x 128 tiles than SMs: a
// 2,048-token chunk's gate and up, 128 CTAs on the RTX 5090's 170 SMs), 128-byte stages (half the
// barriers, one CTA an SM), on 128 x 112 where its grid is no more CTAs than SMs either (160 there:
// each SM's share of the outputs an eighth smaller), else on 128 x 128. The timing of 2026-12-10
// (the prompt FP8 test's, 16 to 8,192 rows) at that call: 18.4 us and 19.0-19.2 against 20.6 for
// the 3-stage 64-byte 128 x 128 alone on its SM; with two CTAs an SM (4,096 rows and up, or the
// down product's 256 at 2,048) the 64-byte form; tiles of 128 x 112 (4 warps), 112 x 128, 160 x
// 160 and 128 x 128 with 16 warps no faster anywhere. A 128-byte stage is two 64-byte ones: the k32
// steps in the default tile's order, origins at multiples of 16 tokens and 8 rows, so the same bits.
using Gemm128x128K128Config = TileConfig<128, 128, 128, 3, 2, 4, 1>;
using Gemm128x112K128Config = TileConfig<128, 112, 128, 3, 8, 1, 1>;
static_assert(Gemm128x128Config::BK == GemmDefaultConfig::BK && Gemm64x64Config::BK == GemmDefaultConfig::BK &&
                  Gemm32x64Config::BK == GemmDefaultConfig::BK &&
                  Gemm128x128K128Config::BK == 2 * GemmDefaultConfig::BK &&
                  Gemm128x112K128Config::BK == 2 * GemmDefaultConfig::BK,
              "the k32 steps of the default tile, in its order");
// ignis_image_gemm_pick_tile's rule (fp8_linear_tiled.cu's, GitHub #822) is the launch plan's
// (launch_plan.h's fp8_gemm_tile, GitHub #955), which reads the tiles as these configurations hold them.
namespace plan = ignis::launch_plan;
static_assert(Gemm128x128Config::BM == plan::kFp8GemmTileTokens[IGNIS_IMAGE_TILE_128X128] &&
                  Gemm128x128Config::BN == plan::kFp8GemmTileOutputs[IGNIS_IMAGE_TILE_128X128] &&
                  Gemm64x64Config::BM == plan::kFp8GemmTileTokens[IGNIS_IMAGE_TILE_64X64] &&
                  Gemm64x64Config::BN == plan::kFp8GemmTileOutputs[IGNIS_IMAGE_TILE_64X64] &&
                  Gemm32x64Config::BM == plan::kFp8GemmTileTokens[IGNIS_IMAGE_TILE_32X64] &&
                  Gemm32x64Config::BN == plan::kFp8GemmTileOutputs[IGNIS_IMAGE_TILE_32X64] &&
                  Gemm128x112K128Config::BM == plan::kFp8GemmNarrowTokens &&
                  Gemm128x112K128Config::BN == plan::kFp8GemmNarrowOutputs &&
                  Gemm128x128K128Config::BK == plan::kFp8GemmWideStageInputs &&
                  Gemm128x112K128Config::BK == plan::kFp8GemmWideStageInputs &&
                  GemmDefaultConfig::BM == plan::kFp8GemmDefaultTokens &&
                  GemmDefaultConfig::BN == plan::kFp8GemmDefaultOutputs,
              "the picked tiles' tokens, outputs and wide stages, as their launch plan reads them");

constexpr int kMaxDevices = 64;
std::atomic<bool> g_prepared[kMaxDevices];
// GitHub #957, round 2: the persistent form's CTAs an SM on each device (the runtime's occupancy with the
// launch plan's ring, read at prepare), 0 where it does not run.
std::atomic<int32_t> g_persistent_ctas[kMaxDevices];
// GitHub #957, round 3: the six-bit form's decode the leaf's persistent GEMM runs (fp8_gemm_persistent.cuh's F6).
constexpr int kF6Leaf = 1;

// The current device's g_persistent_ctas.
int32_t persistent_ctas_here() {
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  return device >= 0 && device < kMaxDevices ? g_persistent_ctas[device].load() : 0;
}

int32_t require_prepared(const char *op) {
  int device = 0;
  const cudaError_t err = cudaGetDevice(&device);
  if (err != cudaSuccess) return fail(std::string(op) + ": " + cudaGetErrorString(err));
  if (device < 0 || device >= kMaxDevices || !g_prepared[device].load()) {
    return fail(std::string(op) + ": device " + std::to_string(device) +
                " is not prepared; call ignis_image_gemm_prepare at load");
  }
  return 0;
}

// The grouped GEMM's checks and launch on configuration C.
template <class C>
int32_t grouped(const char *op, const ignis_fp8_segment *segments, uint32_t count, uint32_t cols, const void *codes,
                const float *scales, uint32_t tokens, int y_mode, void *stream) {
  if (segments == nullptr) return fail(std::string(op) + ": NULL pointer");
  if (count == 0 || count > static_cast<uint32_t>(kMaxSegments)) {
    return fail(std::string(op) + ": 1.." + std::to_string(kMaxSegments) + " segments");
  }
  if (require_prepared(op) != 0) return -1;
  const void *weights[kMaxSegments];
  uint32_t rows[kMaxSegments];
  void *ys[kMaxSegments];
  for (uint32_t i = 0; i < count; ++i) {
    weights[i] = segments[i].weight;
    rows[i] = segments[i].rows;
    ys[i] = segments[i].y;
  }
  return gemm_w8a8_launch_segments<C>(op, weights, rows, ys, count, cols, codes, scales, tokens, y_mode, stream);
}

// The 16-token tile's refusal of a wider call, before anything is launched.
int32_t tile16_tokens(const char *op, uint32_t tokens) {
  if (tokens > IGNIS_IMAGE_GEMM_TILE16_MAX_TOKENS) {
    return fail(std::string(op) + ": the 16-token tile takes at most " +
                std::to_string(IGNIS_IMAGE_GEMM_TILE16_MAX_TOKENS) + " tokens");
  }
  return 0;
}

// `rc`, with a launch of the 16-token tile counted where it is 0.
int32_t tile16_counted(int32_t rc) {
  if (rc == 0) g_tile16_launches.fetch_add(1, std::memory_order_relaxed);
  return rc;
}

// GitHub #941: the attributes of configuration C's two sized products: its shared memory, and the
// largest carveout, so that the CTAs an SM the tile is built for fit beside each other.
template <class C> cudaError_t sized_attributes() {
  cudaError_t err = cudaSuccess;
  for (const void *kernel : {reinterpret_cast<const void *>(gemm_w8a8_kernel<C, kYF32, false, true>),
                             reinterpret_cast<const void *>(gemm_w8a8_kernel<C, kYBf16, false, true>),
                             reinterpret_cast<const void *>(gemm_w8a8_kernel<C, kYSwiglu, false, true>)}) {
    if (err == cudaSuccess) err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
    if (err == cudaSuccess) {
      err = cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    }
  }
  return err;
}

// GitHub #941: `tile`, or for IGNIS_IMAGE_TILE_PICK the tile the device's record gives a call of
// `tokens` tokens and `rows` output rows (launch_plan.h's fp8_gemm_tile, GitHub #955), 128 x 128 where
// that is a 128-byte-stage tile and `cols` is not a multiple of 128. GitHub #957: a plain product (one
// weight into BF16 or fp32, `plain`) of at least IGNIS_IMAGE_GEMM_LONG_INPUTS inputs takes the long
// product's rule there; round 2: the persistent form where the device runs it, never for
// IGNIS_IMAGE_TILE_PICK_GRID.
uint32_t sized_tile(uint32_t tile, uint32_t tokens, uint32_t rows, uint32_t cols, bool plain) {
  if (tile != IGNIS_IMAGE_TILE_PICK && tile != IGNIS_IMAGE_TILE_PICK_GRID) return tile;
  plan::DeviceRecord card;
  if (plan::current_device_record(&card) != nullptr) return IGNIS_IMAGE_TILE_128X128;
  return plan::fp8_gemm_tile(card, tokens, rows, cols, plain,
                             tile == IGNIS_IMAGE_TILE_PICK ? persistent_ctas_here() : 0);
}

// GitHub #941: one sized product of MODE on tile `tile` (an IGNIS_IMAGE_TILE_*).
template <int MODE>
int32_t sized_launch(const char *op, uint32_t tile, const void *const *weights, const uint32_t *rows, void *const *ys,
                     uint32_t count, uint32_t cols, const void *codes, const float *scales, uint32_t tokens,
                     bool dependent, void *stream) {
  switch (tile) {
    case IGNIS_IMAGE_TILE_128X256:
      return gemm_w8a8_launch_one<GemmDefaultConfig, MODE>(op, weights, rows, ys, count, cols, codes, scales, tokens,
                                                           dependent, stream);
    case IGNIS_IMAGE_TILE_128X128:
      return gemm_w8a8_launch_one<Gemm128x128Config, MODE>(op, weights, rows, ys, count, cols, codes, scales, tokens,
                                                           dependent, stream);
    case IGNIS_IMAGE_TILE_64X64:
      return gemm_w8a8_launch_one<Gemm64x64Config, MODE>(op, weights, rows, ys, count, cols, codes, scales, tokens,
                                                         dependent, stream);
    case IGNIS_IMAGE_TILE_32X64:
      return gemm_w8a8_launch_one<Gemm32x64Config, MODE>(op, weights, rows, ys, count, cols, codes, scales, tokens,
                                                         dependent, stream);
    case IGNIS_IMAGE_TILE_128X128_K128:
      return gemm_w8a8_launch_one<Gemm128x128K128Config, MODE>(op, weights, rows, ys, count, cols, codes, scales,
                                                               tokens, dependent, stream);
    case IGNIS_IMAGE_TILE_128X112_K128:
      return gemm_w8a8_launch_one<Gemm128x112K128Config, MODE>(op, weights, rows, ys, count, cols, codes, scales,
                                                               tokens, dependent, stream);
    case IGNIS_IMAGE_TILE_PERSISTENT:
    case IGNIS_IMAGE_TILE_PERSISTENT_BALANCED:
      // GitHub #957, round 2: one weight into BF16 or fp32.
      if constexpr (MODE == kYSwiglu) {
        return fail(std::string(op) + ": the persistent tiles take one weight, not the SwiGLU");
      } else {
        if (count != 1) return fail(std::string(op) + ": one weight");
        return gemm_w8a8_persistent_launch<MODE>(op, weights[0], rows[0], cols, codes, scales, tokens, ys[0],
                                                 persistent_ctas_here(), tile == IGNIS_IMAGE_TILE_PERSISTENT_BALANCED,
                                                 dependent, 0, stream);
      }
    default:
      return fail(std::string(op) + ": no tile " + std::to_string(tile));
  }
}

}  // namespace
}  // namespace ignis_image

using namespace ignis_image;

extern "C" int32_t ignis_image_gemm_prepare(void) {
  int device = 0;
  cudaError_t err = cudaGetDevice(&device);
  if (err == cudaSuccess) err = gemm_w8a8_set_attributes<GemmDefaultConfig>();
  if (err == cudaSuccess) err = gemm_w8a8_set_attributes<GemmTile16Config>();
  if (err == cudaSuccess) err = sized_attributes<GemmDefaultConfig>();
  if (err == cudaSuccess) err = sized_attributes<Gemm128x128Config>();
  if (err == cudaSuccess) err = sized_attributes<Gemm64x64Config>();
  if (err == cudaSuccess) err = sized_attributes<Gemm32x64Config>();
  if (err == cudaSuccess) err = sized_attributes<Gemm128x128K128Config>();
  if (err == cudaSuccess) err = sized_attributes<Gemm128x112K128Config>();
  if (err != cudaSuccess) return fail(std::string("ignis_image_gemm_prepare: ") + cudaGetErrorString(err));
  if (device < 0 || device >= kMaxDevices) return fail("ignis_image_gemm_prepare: device id out of range");
  // The review of spec #954: IGNIS_FP8_W8A8_TMA read here, at load, and kept for the launches.
  try {
    (void)persistent_tma_kept().read();
  } catch (const std::invalid_argument &e) {
    return fail(std::string("ignis_image_gemm_prepare: ") + e.what());
  }
  // GitHub #955: the card's record, read here first so that no launch reads the card (sized_tile).
  plan::DeviceRecord card;
  if (const char *why = plan::device_record(device, &card)) return fail(std::string("ignis_image_gemm_prepare: ") + why);
  // GitHub #957, round 2: the persistent form's ring as the record holds it, and the CTAs an SM the
  // runtime gives the kernel with it (the launch plan's input); none where the ring holds fewer than 2.
  int32_t persistent_ctas = 0;
  if (const int32_t stages = plan::fp8_persistent_stages(card); stages > 0) {
    const int smem = plan::fp8_persistent_smem(stages);
    for (const void *kernel : {reinterpret_cast<const void *>(gemm_w8a8_kernel_persistent<kYBf16>),
                               reinterpret_cast<const void *>(gemm_w8a8_kernel_persistent<kYF32>),
                               reinterpret_cast<const void *>(gemm_w8a8_kernel_persistent<kYBf16, 0, 0, true>),
                               reinterpret_cast<const void *>(gemm_w8a8_kernel_persistent<kYF32, 0, 0, true>),
                               reinterpret_cast<const void *>(gemm_w8a8_kernel_persistent<kYBf16, 0, kF6Leaf>),
                               reinterpret_cast<const void *>(gemm_w8a8_kernel_persistent<kYF32, 0, kF6Leaf>)}) {
      if (err == cudaSuccess) err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    }
    int ctas = 0;
    if (err == cudaSuccess) {
      err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas, gemm_w8a8_kernel_persistent<kYBf16>, kPersistentThreads,
                                                          static_cast<std::size_t>(smem));
    }
    if (err != cudaSuccess) return fail(std::string("ignis_image_gemm_prepare: ") + cudaGetErrorString(err));
    persistent_ctas = ctas;
  }
  g_persistent_ctas[device].store(persistent_ctas);
  g_prepared[device].store(true);
  return 0;
}

extern "C" const char *ignis_image_gemm_last_error(void) { return last_error_cstr(); }

extern "C" int32_t ignis_image_gemm_w8a8(const void *weight, uint32_t rows, uint32_t cols, const void *codes,
                                         const float *scales, uint32_t tokens, void *y, uint32_t y_f32, void *stream) {
  if (require_prepared("ignis_image_gemm_w8a8") != 0) return -1;
  return gemm_w8a8_launch<GemmDefaultConfig>(weight, rows, cols, codes, scales, tokens, y, y_f32, stream);
}

extern "C" int32_t ignis_image_gemm_w8a8_grouped(const ignis_fp8_segment *segments, uint32_t count, uint32_t cols,
                                                 const void *codes, const float *scales, uint32_t tokens,
                                                 uint32_t y_f32, void *stream) {
  return grouped<GemmDefaultConfig>("ignis_image_gemm_w8a8_grouped", segments, count, cols, codes, scales, tokens,
                                    y_f32 != 0 ? kYF32 : kYBf16, stream);
}

extern "C" int32_t ignis_image_gemm_w8a8_add(const void *weight, uint32_t rows, uint32_t cols, const void *codes,
                                             const float *scales, uint32_t tokens, void *residual, void *stream) {
  const char *op = "ignis_image_gemm_w8a8_add";
  if (require_prepared(op) != 0) return -1;
  return gemm_w8a8_launch_segments<GemmDefaultConfig>(op, &weight, &rows, &residual, 1, cols, codes, scales, tokens,
                                                      kYBf16Add, stream);
}

extern "C" int32_t ignis_image_gemm_w8a8_grouped_tile16(const ignis_fp8_segment *segments, uint32_t count,
                                                        uint32_t cols, const void *codes, const float *scales,
                                                        uint32_t tokens, uint32_t y_f32, void *stream) {
  const char *op = "ignis_image_gemm_w8a8_grouped_tile16";
  if (tile16_tokens(op, tokens) != 0) return -1;
  return tile16_counted(grouped<GemmTile16Config>(op, segments, count, cols, codes, scales, tokens,
                                                  y_f32 != 0 ? kYF32 : kYBf16, stream));
}

extern "C" int32_t ignis_image_gemm_w8a8_add_tile16(const void *weight, uint32_t rows, uint32_t cols,
                                                    const void *codes, const float *scales, uint32_t tokens,
                                                    void *residual, void *stream) {
  const char *op = "ignis_image_gemm_w8a8_add_tile16";
  if (tile16_tokens(op, tokens) != 0 || require_prepared(op) != 0) return -1;
  return tile16_counted(gemm_w8a8_launch_segments<GemmTile16Config>(op, &weight, &rows, &residual, 1, cols, codes,
                                                                    scales, tokens, kYBf16Add, stream));
}

extern "C" uint64_t ignis_image_gemm_tile16_launches(void) { return g_tile16_launches.load(std::memory_order_relaxed); }

extern "C" uint32_t ignis_image_gemm_pick_tile(uint32_t sms, uint32_t tokens, uint32_t rows) {
  // GitHub #941, round 2: 128 x 128 tiles no more than the SMs run a CTA alone on each SM: on 128-byte
  // stages, 128 x 112 where its tiles are no more than the SMs either. The rule is the launch plan's
  // (GitHub #955).
  return plan::fp8_gemm_pick(sms, tokens, rows);
}

extern "C" uint32_t ignis_image_gemm_pick_tile_long(uint32_t sms, uint32_t tokens, uint32_t rows) {
  // GitHub #957: the long plain product's rule is the launch plan's (launch_plan.h's fp8_gemm_pick_long).
  return plan::fp8_gemm_pick_long(sms, tokens, rows);
}

extern "C" int32_t ignis_image_gemm_w8a8_tiled(const void *weight, uint32_t rows, uint32_t cols, const void *codes,
                                               const float *scales, uint32_t tokens, float *y, uint32_t tile,
                                               uint32_t dependent, void *stream) {
  const char *op = "ignis_image_gemm_w8a8_tiled";
  if (require_prepared(op) != 0) return -1;
  void *ys[1] = {y};
  return sized_launch<kYF32>(op, sized_tile(tile, tokens, rows, cols, true), &weight, &rows, ys, 1, cols, codes, scales,
                             tokens, dependent != 0, stream);
}

extern "C" int32_t ignis_image_gemm_w8a8_sized(const void *weight, uint32_t rows, uint32_t cols, const void *codes,
                                               const float *scales, uint32_t tokens, void *y, uint32_t y_f32,
                                               uint32_t tile, uint32_t dependent, void *stream) {
  const char *op = "ignis_image_gemm_w8a8_sized";
  if (require_prepared(op) != 0) return -1;
  void *ys[1] = {y};
  const uint32_t at = sized_tile(tile, tokens, rows, cols, true);
  return y_f32 != 0 ? sized_launch<kYF32>(op, at, &weight, &rows, ys, 1, cols, codes, scales, tokens, dependent != 0,
                                          stream)
                    : sized_launch<kYBf16>(op, at, &weight, &rows, ys, 1, cols, codes, scales, tokens, dependent != 0,
                                           stream);
}

extern "C" int32_t ignis_image_gemm_w8a8_f6(const void *form, uint32_t rows, uint32_t cols, const void *codes,
                                            const float *scales, uint32_t tokens, void *y, uint32_t y_f32,
                                            uint32_t tile, uint32_t dependent, void *stream) {
  const char *op = "ignis_image_gemm_w8a8_f6";
  if (require_prepared(op) != 0) return -1;
  if (ignis_f6_admits(rows, cols) == 0) {
    return fail(std::string(op) + ": [" + std::to_string(rows) + "][" + std::to_string(cols) + "] has no six-bit form");
  }
  // GitHub #957, round 3: the persistent form alone decodes the codes; any other tile is the caller's
  // to stage for.
  const uint32_t at = sized_tile(tile, tokens, rows, cols, true);
  if (at != IGNIS_IMAGE_TILE_PERSISTENT && at != IGNIS_IMAGE_TILE_PERSISTENT_BALANCED) {
    if (tile != IGNIS_IMAGE_TILE_PICK && tile != IGNIS_IMAGE_TILE_PICK_GRID) {
      return fail(std::string(op) + ": the six-bit form runs on the persistent tiles alone, not tile " + std::to_string(tile));
    }
    return IGNIS_IMAGE_GEMM_F6_NOT_TAKEN;
  }
  const bool balanced = at == IGNIS_IMAGE_TILE_PERSISTENT_BALANCED;
  return y_f32 != 0 ? gemm_w8a8_persistent_launch<kYF32, 0, kF6Leaf>(op, form, rows, cols, codes, scales, tokens, y,
                                                                   persistent_ctas_here(), balanced, dependent != 0, 0,
                                                                   stream)
                    : gemm_w8a8_persistent_launch<kYBf16, 0, kF6Leaf>(op, form, rows, cols, codes, scales, tokens, y,
                                                                    persistent_ctas_here(), balanced, dependent != 0, 0,
                                                                    stream);
}

extern "C" int32_t ignis_image_gemm_w8a8_swiglu(const void *gate, const void *up, uint32_t rows, uint32_t cols,
                                                const void *codes, const float *scales, uint32_t tokens, void *h,
                                                uint32_t tile, uint32_t dependent, void *stream) {
  const char *op = "ignis_image_gemm_w8a8_swiglu";
  if (require_prepared(op) != 0) return -1;
  const void *weights[2] = {gate, up};
  const uint32_t both[2] = {rows, rows};
  void *ys[2] = {h, h};
  return sized_launch<kYSwiglu>(op, sized_tile(tile, tokens, 2 * rows, cols, false), weights, both, ys, 2, cols, codes,
                                scales, tokens, dependent != 0, stream);
}
