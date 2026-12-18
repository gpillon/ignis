// ignis kernel leaf -- the Flash-Next program's linear (spec flash-next/04,
// GitHub #302; OURS, ADR 0043).
//
// fn_linear routes a Linear by its stored format (flash-next-layout.md section 6.1):
// - FP8 row-scale: kern's ignis_fp8_linear (GEMV up to 8 tokens, its paired form
//   wherever it takes the columns; tensor cores beyond). GitHub #983: a Qwen4-35B-A3B verify
//   call past 8 tokens (GitHub #987: from the load's rows, Geometry::verify_launch_from) on kern's
//   verify route (ignis_fp8_linear_verify) where the card runs it.
// - BF16: the route below. The vendored BF16 linear only admits its own
//   registered 27B problems, and any Flash-Next linear may be re-converted to
//   BF16 (the coordinator's decision of 2026-10-05: a part whose FP8 cost the
//   conversion flags), so every Flash-Next shape needs one.
// - GitHub #881, the six-bit form of an FP8 payload (ignis_f6_linear.h): its GEMV up to 8 tokens;
//   past them its E4M3 codes staged where the load set aside (Linear::stage) and the FP8 route on
//   them, the values the GEMV reads; a matrix with no stage (the head) its GEMV in launches of 8.
//   GitHub #957: a matrix whose codes the load staged once (Linear::staged) reads them there and
//   stages nothing.
//
// The BF16 route, y[t][o] = sum_c W[o][c] * x[t][c], fp32 accumulation:
// - up to kGemvTokens tokens: one warp per output row over every token, the
//   weight row read once in 16-byte vectors;
// - wider: BF16 tensor cores (WMMA 16x16x16), a 64-row by 64-token block tile
//   over 32-wide K steps, operands staged in shared memory.
// Both need `cols` to be a multiple of 8 (16-byte rows); every Flash-Next
// linear's is a multiple of 64.
//
// GitHub #880: a prompt chunk's FP8 row-scale matrix that takes_fp8_activations takes, when its
// call asks for FP8 activations (GitHub #881: or a six-bit one, its codes staged as E4M3 where
// the load set aside first), runs the 27B's exception route instead (fp8_exception.h): x
// quantized per token to E4M3 (ignis_image_quantize_tokens: scale amax / 448, codes rounded to
// nearest even), then the W8A8 GEMM on the block-scaled FP8 tensor cores (ignis_image_gemm_w8a8),
// its codes and scales in the call's scratch; GitHub #957: the GEMM on the tile the device's SM count
// picks for the call's shape (ignis_image_gemm_w8a8_sized), the default tile's bytes on every tile;
// round 2: the persistent form where the device picks it, the same bytes, unless the measurement switch
// IGNIS_FP8_W8A8_PERSISTENT=0 (fp8_persistent_switch) holds the call to the grid's tiles. Round 3: under
// the measurement switch IGNIS_FP8_W8A8_F6_LOADER=1 (fp8_f6_loader_switch), a six-bit matrix staged per
// call whose call the pick gives the persistent form has its codes decoded by that GEMM's loading warps
// instead (ignis_image_gemm_w8a8_f6), the same bytes; measured 1.4 times slower than staging them
// (the timed session of 2026-12-11), so off by default.
// GitHub #942: on a matrix a load marked for INT8 (one
// whose prompt runs INT8 by INT8), x quantized per token to INT8 instead (ignis_dense_prefill.h's A8)
// and the dense prefill's integer GEMM on the matrix's INT8 copy (ignis_dense_rowscale_gemm), the
// activations in the same scratch bytes; GitHub #942's lever: the two as
// ignis_dense_rowscale_linear, its last wave split over every SM through the split's workspace in
// the scratch too (ignis_dense_rowscale_split_bytes), the same bits. GitHub #971: the copy is the
// call's own, converted into the scratch before the product (ignis_dense_rowscale_convert), so a
// load holds none of them: the conversion's time a call for 1.39 GB of the card.
//
// GitHub #956: a prompt chunk's FP8 row-scale matrices of one x on the 16-bit route
// (prompt_groupable) run as one launch of the tensor cores' equal-share form (fn_linear_segments,
// ignis_fp8_linear_segments), each output the bits its own call writes.
// GitHub #960 (spec #954): on the FP8 route, a call that names its input's codes (Fp8Activations,
// written by the kernel that writes the input) runs the GEMM on them: no quantization, the same bytes.

#include "flash_next_internal.h"

#include "../process_environment.h"

#include "ignis_dense_prefill.h"
#include "ignis_f6_linear.h"
#include "ignis_fp8_linear.h"
#include "ignis_image_gemm.h"

#include <cuda_bf16.h>
#include <mma.h>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <string>

namespace ignis::flash_next {

namespace {

constexpr int32_t kGemvTokens = 8;
constexpr int32_t kGemvWarps = 8;

__device__ __forceinline__ void store_out(void *y, std::int64_t index, float value, bool y_f32) {
  if (y_f32) {
    static_cast<float *>(y)[index] = value;
  } else {
    static_cast<__nv_bfloat16 *>(y)[index] = __float2bfloat16(value);
  }
}

// One warp per output row, every token at once.
__global__ void bf16_gemv(const __nv_bfloat16 *__restrict__ w, const __nv_bfloat16 *__restrict__ x,
                          void *__restrict__ y, int32_t rows, int32_t cols, int32_t tokens,
                          bool y_f32) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x) / 32;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) % 32;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * kGemvWarps + warp;
  if (row >= rows) {
    return;
  }
  float acc[kGemvTokens] = {};
  const auto *w_row = reinterpret_cast<const uint4 *>(w + static_cast<std::int64_t>(row) * cols);
  const int32_t vectors = cols / 8;
  for (int32_t v = lane; v < vectors; v += 32) {
    const uint4 wv = w_row[v];
    const auto *wh = reinterpret_cast<const __nv_bfloat162 *>(&wv);
    for (int32_t t = 0; t < tokens; ++t) {
      const uint4 xv =
          reinterpret_cast<const uint4 *>(x + static_cast<std::int64_t>(t) * cols)[v];
      const auto *xh = reinterpret_cast<const __nv_bfloat162 *>(&xv);
      float sum = 0.0F;
      for (int32_t k = 0; k < 4; ++k) {
        const float2 a = __bfloat1622float2(wh[k]);
        const float2 b = __bfloat1622float2(xh[k]);
        sum = fmaf(a.x, b.x, sum);
        sum = fmaf(a.y, b.y, sum);
      }
      acc[t] += sum;
    }
  }
  for (int32_t t = 0; t < tokens; ++t) {
    float v = acc[t];
    for (int32_t offset = 16; offset > 0; offset /= 2) {
      v += __shfl_xor_sync(0xffffffffU, v, offset);
    }
    if (lane == 0) {
      store_out(y, static_cast<std::int64_t>(t) * rows + row, v, y_f32);
    }
  }
}

constexpr int32_t kTileRows = 64;
constexpr int32_t kTileTokens = 64;
constexpr int32_t kTileK = 32;
constexpr int32_t kGemmThreads = 128;  // 4 warps, each 32 rows x 32 tokens
constexpr int32_t kSmemPad = 8;        // bf16 elements, keeps rows 16-byte aligned off-bank

// A 64-row x 64-token tile of y on the tensor cores.
__global__ void bf16_gemm(const __nv_bfloat16 *__restrict__ w, const __nv_bfloat16 *__restrict__ x,
                          void *__restrict__ y, int32_t rows, int32_t cols, int32_t tokens,
                          bool y_f32) {
  using namespace nvcuda;
  __shared__ __align__(32) __nv_bfloat16 w_tile[kTileRows][kTileK + kSmemPad];
  __shared__ __align__(32) __nv_bfloat16 x_tile[kTileTokens][kTileK + kSmemPad];
  __shared__ __align__(32) float out_tile[kTileRows][kTileTokens + 4];

  const int32_t row0 = static_cast<int32_t>(blockIdx.x) * kTileRows;
  const int32_t token0 = static_cast<int32_t>(blockIdx.y) * kTileTokens;
  const int32_t warp = static_cast<int32_t>(threadIdx.x) / 32;
  const int32_t warp_row = (warp / 2) * 32;
  const int32_t warp_token = (warp % 2) * 32;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
  for (auto &rowf : acc) {
    for (auto &f : rowf) {
      wmma::fill_fragment(f, 0.0F);
    }
  }

  for (int32_t k0 = 0; k0 < cols; k0 += kTileK) {
    // Stage both operands: 64 x 32 each, 8 bf16 (16 bytes) per thread step.
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < kTileRows * kTileK / 8; i += kGemmThreads) {
      const int32_t r = i / (kTileK / 8);
      const int32_t c = (i % (kTileK / 8)) * 8;
      const int32_t row = row0 + r;
      const int32_t token = token0 + r;
      const bool k_in = k0 + c < cols;
      uint4 wv = make_uint4(0, 0, 0, 0);
      uint4 xv = make_uint4(0, 0, 0, 0);
      if (row < rows && k_in) {
        wv = *reinterpret_cast<const uint4 *>(w + static_cast<std::int64_t>(row) * cols + k0 + c);
      }
      if (token < tokens && k_in) {
        xv = *reinterpret_cast<const uint4 *>(x + static_cast<std::int64_t>(token) * cols + k0 + c);
      }
      *reinterpret_cast<uint4 *>(&w_tile[r][c]) = wv;
      *reinterpret_cast<uint4 *>(&x_tile[r][c]) = xv;
    }
    __syncthreads();
    for (int32_t kk = 0; kk < kTileK; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a[2];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b[2];
      for (int32_t i = 0; i < 2; ++i) {
        wmma::load_matrix_sync(a[i], &w_tile[warp_row + 16 * i][kk], kTileK + kSmemPad);
        // B (K x tokens) column-major is x_tile's token rows.
        wmma::load_matrix_sync(b[i], &x_tile[warp_token + 16 * i][kk], kTileK + kSmemPad);
      }
      for (int32_t i = 0; i < 2; ++i) {
        for (int32_t j = 0; j < 2; ++j) {
          wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
      }
    }
    __syncthreads();
  }

  for (int32_t i = 0; i < 2; ++i) {
    for (int32_t j = 0; j < 2; ++j) {
      wmma::store_matrix_sync(&out_tile[warp_row + 16 * i][warp_token + 16 * j], acc[i][j],
                              kTileTokens + 4, wmma::mem_row_major);
    }
  }
  __syncthreads();
  // y is token-major: y[token][row].
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < kTileRows * kTileTokens; i += kGemmThreads) {
    const int32_t t = i / kTileRows;
    const int32_t r = i % kTileRows;
    const int32_t row = row0 + r;
    const int32_t token = token0 + t;
    if (row < rows && token < tokens) {
      store_out(y, static_cast<std::int64_t>(token) * rows + row, out_tile[r][t], y_f32);
    }
  }
}

bool aligned16(const void *p) {
  return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0;
}

// GitHub #881: a linear in the six-bit form.
int32_t f6_linear(const Linear &w, const void *x, int32_t rows, void *y, bool y_f32, cudaStream_t stream) {
  const auto out_rows = static_cast<uint32_t>(w.rows), cols = static_cast<uint32_t>(w.cols);
  const auto fail = [&](const char *detail) {
    fn_set_error("fn_linear (six-bit [" + std::to_string(w.rows) + "," + std::to_string(w.cols) + "]): " + detail);
    return -1;
  };
  if (rows > IGNIS_F6_MAX_TOKENS && (w.stage != nullptr || w.staged != nullptr)) {
    // GitHub #957: the codes staged once at load where they are, else staged now.
    const void *codes = w.staged;
    if (codes == nullptr) {
      if (ignis_f6_to_fp8(w.data, out_rows, cols, w.stage, stream) != 0) return fail(ignis_f6_linear_last_error());
      codes = w.stage;
    }
    if (ignis_fp8_linear(codes, out_rows, cols, x, static_cast<uint32_t>(rows), y, y_f32 ? 1U : 0U, stream) != 0) {
      return fail(ignis_fp8_linear_last_error());
    }
    return 0;
  }
  const auto x_row = static_cast<std::size_t>(w.cols) * sizeof(__nv_bfloat16);
  const auto y_row = static_cast<std::size_t>(w.rows) * (y_f32 ? sizeof(float) : sizeof(__nv_bfloat16));
  for (int32_t first = 0; first < rows; first += IGNIS_F6_MAX_TOKENS) {
    const auto at = static_cast<std::size_t>(first);
    const ignis_fp8_segment s{w.data, out_rows, static_cast<char *>(y) + at * y_row};
    if (ignis_f6_linear_grouped(&s, 1, cols, static_cast<const char *>(x) + at * x_row,
                                static_cast<uint32_t>(std::min(IGNIS_F6_MAX_TOKENS, rows - first)), y_f32 ? 1U : 0U,
                                stream) != 0) {
      return fail(ignis_f6_linear_last_error());
    }
  }
  return 0;
}

// GitHub #880: y = W x on FP8 activations, for a weight takes_fp8_activations takes; GitHub #960: on
// the codes and scales x's producer wrote where the call names them (`given`), x not read.
int32_t fp8_activation_linear(const Linear &w, const void *x, int32_t rows, void *y, bool y_f32,
                              ninfer::DeviceArena &scratch, cudaStream_t stream, const Fp8Activations *given) {
  const auto tokens = static_cast<uint32_t>(rows), cols = static_cast<uint32_t>(w.cols),
             outs = static_cast<uint32_t>(w.rows);
  // GitHub #881: a six-bit matrix's codes staged back as E4M3 first (takes_fp8_activations: one
  // with a stage), the FP8 matrix its other prompt calls read; GitHub #957: or where the load staged
  // them once; round 3: or decoded by the persistent GEMM's loaders where the call takes that form.
  const bool per_call = w.format == WeightFormat::F6RowScale && w.staged == nullptr;
  const void *codes_of_w = w.format == WeightFormat::F6RowScale && w.staged != nullptr ? w.staged : w.data;
  try {
    auto scope = scratch.scope();
    void *codes = given != nullptr ? static_cast<void *>(given->codes)
                                   : scratch.alloc_bytes(static_cast<std::size_t>(rows) * cols).data;
    auto *scales = given != nullptr
                       ? given->scales
                       : static_cast<float *>(scratch.alloc_bytes(static_cast<std::size_t>(rows) * sizeof(float)).data);
    // GitHub #957: the GEMM on the tile the device picks for the call's shape (ignis_image_gemm_pick_tile),
    // the default tile's bytes; an ordinary launch (`dependent` 0), so a weight staged on this stream
    // just before is written before its first stage loads. Round 2: the persistent form among them,
    // unless the measurement switch holds the call to the grid's tiles.
    const uint32_t tile = fp8_persistent_switch() ? IGNIS_IMAGE_TILE_PICK : IGNIS_IMAGE_TILE_PICK_GRID;
    const auto failed = [&](const std::string &detail) {
      fn_set_error("fn_linear (" + std::string(per_call ? "six-bit [" : "FP8 [") + std::to_string(w.rows) + "," +
                   std::to_string(w.cols) + "], FP8 activations): " + detail);
      return -1;
    };
    if (given == nullptr && ignis_image_quantize_tokens(x, tokens, cols, codes, scales, stream) != 0) {
      return failed(ignis_image_gemm_last_error());
    }
    if (per_call && fp8_f6_loader_switch()) {
      // Round 3, under the switch: the persistent form's loaders decode the codes where the pick gives that form.
      const int32_t rc = ignis_image_gemm_w8a8_f6(w.data, outs, cols, codes, scales, tokens, y, y_f32 ? 1U : 0U, tile, 0,
                                                  stream);
      if (rc == 0) return 0;
      if (rc != IGNIS_IMAGE_GEMM_F6_NOT_TAKEN) return failed(ignis_image_gemm_last_error());
    }
    if (per_call) {
      if (ignis_f6_to_fp8(w.data, outs, cols, w.stage, stream) != 0) return failed(ignis_f6_linear_last_error());
      codes_of_w = w.stage;
    }
    if (ignis_image_gemm_w8a8_sized(codes_of_w, outs, cols, codes, scales, tokens, y, y_f32 ? 1U : 0U, tile, 0,
                                    stream) != 0) {
      return failed(ignis_image_gemm_last_error());
    }
    return 0;
  } catch (const std::exception &e) {
    fn_set_error("fn_linear (FP8 [" + std::to_string(w.rows) + "," + std::to_string(w.cols) +
                 "], FP8 activations): " + e.what());
    return -1;
  }
}

// GitHub #942: y = W x on INT8 activations, on the weight's INT8 copy; GitHub #971: the copy converted
// here from the matrix's FP8 codes (a six-bit matrix's staged once at load, or staged now), into the
// call's scratch, before the product on the same stream.
int32_t int8_activation_linear(const Linear &w, const void *x, int32_t rows, void *y, bool y_f32,
                               ninfer::DeviceArena &scratch, cudaStream_t stream) {
  const auto tokens = static_cast<uint32_t>(rows), cols = static_cast<uint32_t>(w.cols),
             outs = static_cast<uint32_t>(w.rows);
  const auto failed = [&](const std::string &detail) {
    fn_set_error("fn_linear (" + std::string(w.format == WeightFormat::F6RowScale ? "six-bit [" : "FP8 [") +
                 std::to_string(w.rows) + "," + std::to_string(w.cols) + "], INT8 activations): " + detail);
    return -1;
  };
  try {
    auto scope = scratch.scope();
    void *activations = scratch.alloc_bytes(ignis_dense_rowscale_activation_bytes(cols, tokens)).data;
    const std::size_t split_bytes = ignis_dense_rowscale_split_bytes();
    void *split = split_bytes != 0 ? scratch.alloc_bytes(split_bytes).data : nullptr;
    void *dense = scratch.alloc_bytes(ignis_dense_rowscale_weight_bytes(cols, outs)).data;
    const void *codes = w.format == WeightFormat::F6RowScale ? w.staged : w.data;
    if (codes == nullptr) {
      if (ignis_f6_to_fp8(w.data, outs, cols, w.stage, stream) != 0) return failed(ignis_f6_linear_last_error());
      codes = w.stage;
    }
    if (ignis_dense_rowscale_convert(codes, outs, cols, dense, outs, 0, stream) != 0) {
      return failed(std::string("the INT8 copy: ") + ignis_trellis_last_error());
    }
    const ignis_dense_rowscale_output out{y, outs, y_f32 ? 1U : 0U, 0, 0, nullptr};
    if (ignis_dense_rowscale_linear(x, tokens, dense, cols, outs, activations, split, &out, stream) != 0) {
      return failed(ignis_trellis_last_error());
    }
    return 0;
  } catch (const std::exception &e) {
    fn_set_error("fn_linear (FP8 [" + std::to_string(w.rows) + "," + std::to_string(w.cols) +
                 "], INT8 activations): " + e.what());
    return -1;
  }
}

}  // namespace

namespace {

bool parse_fp8_persistent_switch() {
  return ignis::named_switch("IGNIS_FP8_W8A8_PERSISTENT", true, {{"0", false}, {"1", true}});
}

bool parse_fp8_f6_loader_switch() {
  return ignis::named_switch("IGNIS_FP8_W8A8_F6_LOADER", false, {{"0", false}, {"1", true}});
}

ignis::KeptSwitch<bool> g_fp8_persistent{parse_fp8_persistent_switch};
ignis::KeptSwitch<bool> g_fp8_f6_loader{parse_fp8_f6_loader_switch};

}  // namespace

bool fp8_persistent_switch() { return g_fp8_persistent.get(); }

bool fp8_f6_loader_switch() { return g_fp8_f6_loader.get(); }

void read_fp8_route_switches() {
  (void)g_fp8_persistent.read();
  (void)g_fp8_f6_loader.read();
}

bool takes_verify_launch(WeightFormat format, int32_t cols, int32_t rows) {
  return format == WeightFormat::Fp8RowScale && rows >= 1 && rows <= IGNIS_FP8_VERIFY_MAX_TOKENS &&
         cols % IGNIS_FP8_VERIFY_COLUMNS == 0 && ignis_fp8_linear_verify_here() != 0;
}

namespace {

int32_t verify_linears(const ignis_fp8_segment *segments, uint32_t count, int32_t cols, const void *x, int32_t rows,
                       bool y_f32, cudaStream_t stream) {
  if (ignis_fp8_linear_verify(segments, count, static_cast<uint32_t>(cols), x, static_cast<uint32_t>(rows), y_f32 ? 1U : 0U,
                              stream) != 0) {
    fn_set_error(std::string("fn_linear (a verify call): ") + ignis_fp8_linear_last_error());
    return -1;
  }
  return 0;
}

}  // namespace

int32_t fn_linear(const Linear &w, const void *x, int32_t rows, void *y, bool y_f32,
                  ninfer::DeviceArena &scratch, cudaStream_t stream, int32_t launch_rows, bool fp8_activations,
                  const Fp8Activations *codes) {
  // The GEMV and the tensor cores need no workspace; FP8 activations (GitHub #880) take theirs from `scratch`.
  if (w.data == nullptr || x == nullptr || y == nullptr || rows <= 0 || w.rows <= 0 || w.cols <= 0) {
    fn_set_error("fn_linear: null operand or empty shape");
    return -1;
  }
  if (launch_rows > 0 && takes_verify_launch(w.format, w.cols, rows)) {
    const ignis_fp8_segment s{w.data, static_cast<uint32_t>(w.rows), y};
    return verify_linears(&s, 1, w.cols, x, rows, y_f32, stream);
  }
  if (launch_rows > 0 && rows > launch_rows) {
    const auto x_row = static_cast<std::size_t>(w.cols) * sizeof(__nv_bfloat16);
    const auto y_row = static_cast<std::size_t>(w.rows) * (y_f32 ? sizeof(float) : sizeof(__nv_bfloat16));
    for (int32_t first = 0; first < rows; first += launch_rows) {
      const auto at = static_cast<std::size_t>(first);
      if (fn_linear(w, static_cast<const char *>(x) + at * x_row, std::min(launch_rows, rows - first),
                    static_cast<char *>(y) + at * y_row, y_f32, scratch, stream) != 0) {
        return -1;
      }
    }
    return 0;
  }
  if (fp8_activations && takes_fp8_activations(w, rows)) {
    if (w.int8) return int8_activation_linear(w, x, rows, y, y_f32, scratch, stream);
    // GitHub #960: the producer's codes where they are this matrix's input's.
    const bool given = codes != nullptr && codes->codes != nullptr && codes->scales != nullptr && codes->cols == w.cols;
    return fp8_activation_linear(w, x, rows, y, y_f32, scratch, stream, given ? codes : nullptr);
  }
  switch (w.format) {
    case WeightFormat::F6RowScale:
      return f6_linear(w, x, rows, y, y_f32, stream);
    case WeightFormat::Fp8RowScale:
      if (ignis_fp8_linear(w.data, static_cast<uint32_t>(w.rows), static_cast<uint32_t>(w.cols), x,
                           static_cast<uint32_t>(rows), y, y_f32 ? 1U : 0U, stream) != 0) {
        fn_set_error(std::string("fn_linear (FP8 [") + std::to_string(w.rows) + "," +
                     std::to_string(w.cols) + "]): " + ignis_fp8_linear_last_error());
        return -1;
      }
      return 0;
    case WeightFormat::Bf16: {
      if (w.cols % 8 != 0 || !aligned16(w.data) || !aligned16(x)) {
        fn_set_error("fn_linear (BF16 [" + std::to_string(w.rows) + "," + std::to_string(w.cols) +
                     "]): cols must be a multiple of 8 and the weight and x 16-byte aligned");
        return -1;
      }
      const auto *wb = static_cast<const __nv_bfloat16 *>(w.data);
      const auto *xb = static_cast<const __nv_bfloat16 *>(x);
      if (rows <= kGemvTokens) {
        const dim3 grid((w.rows + kGemvWarps - 1) / kGemvWarps);
        bf16_gemv<<<grid, kGemvWarps * 32, 0, stream>>>(wb, xb, y, w.rows, w.cols, rows, y_f32);
      } else {
        const dim3 grid((w.rows + kTileRows - 1) / kTileRows, (rows + kTileTokens - 1) / kTileTokens);
        bf16_gemm<<<grid, kGemmThreads, 0, stream>>>(wb, xb, y, w.rows, w.cols, rows, y_f32);
      }
      if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) {
        fn_set_error(std::string("fn_linear (BF16): launch failed: ") + cudaGetErrorString(err));
        return -1;
      }
      return 0;
    }
  }
  fn_set_error("fn_linear: unknown weight format " + std::to_string(static_cast<int32_t>(w.format)));
  return -1;
}

int32_t fn_linear_grouped(const ignis_fp8_segment *segments, uint32_t count, int32_t cols, const void *x, int32_t rows,
                          cudaStream_t stream, int32_t launch_rows, WeightFormat format) {
  if (launch_rows > 0 && count <= IGNIS_FP8_MAX_SEGMENTS && takes_verify_launch(format, cols, rows)) {
    return verify_linears(segments, count, cols, x, rows, false, stream);
  }
  if (launch_rows > 0 && rows > launch_rows) {
    constexpr uint32_t kMaxSegments = 8;
    if (count > kMaxSegments) {
      fn_set_error("fn_linear_grouped: " + std::to_string(count) + " segments in launches (at most " +
                   std::to_string(kMaxSegments) + ")");
      return -1;
    }
    ignis_fp8_segment at[kMaxSegments];
    for (int32_t first = 0; first < rows; first += launch_rows) {
      const auto row = static_cast<std::size_t>(first) * sizeof(__nv_bfloat16);
      for (uint32_t i = 0; i < count; ++i) {
        at[i] = segments[i];
        at[i].y = static_cast<char *>(segments[i].y) + row * segments[i].rows;
      }
      if (fn_linear_grouped(at, count, cols, static_cast<const char *>(x) + row * static_cast<std::size_t>(cols),
                            std::min(launch_rows, rows - first), stream, 0, format) != 0) {
        return -1;
      }
    }
    return 0;
  }
  const auto columns = static_cast<uint32_t>(cols), tokens = static_cast<uint32_t>(rows);
  if (format == WeightFormat::F6RowScale) {
    if (ignis_f6_linear_grouped(segments, count, columns, x, tokens, 0, stream) != 0) {
      fn_set_error(ignis_f6_linear_last_error());
      return -1;
    }
    return 0;
  }
  if ((columns <= IGNIS_FP8_PAIRED_MAX_COLS
           ? ignis_fp8_linear_grouped_paired(segments, count, columns, x, tokens, 0, stream)
           : ignis_fp8_linear_grouped(segments, count, columns, x, tokens, 0, stream)) != 0) {
    fn_set_error(ignis_fp8_linear_last_error());
    return -1;
  }
  return 0;
}

int32_t fn_linear_segments(const ignis_fp8_segment *segments, uint32_t count, int32_t cols, const void *x, int32_t rows,
                           cudaStream_t stream) {
  if (ignis_fp8_linear_segments(segments, count, static_cast<uint32_t>(cols), x, static_cast<uint32_t>(rows), stream) != 0) {
    fn_set_error(std::string("fn_linear_segments: ") + ignis_fp8_linear_last_error());
    return -1;
  }
  return 0;
}

}  // namespace ignis::flash_next
