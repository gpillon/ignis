// ignis kernel leaf -- Flash-Next's token embedding and output head (spec
// flash-next/04, GitHub #302; OURS, ADR 0043). See embed_head.h.

#include "embed_head.h"

#include "hc.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <string>

namespace ignis::flash_next {

namespace {

constexpr int32_t kThreads = 256;

// One block per token: its embedding row, decoded once, written to every
// stream. An id outside [0, vocab) traps rather than reading another row.
__global__ void embed_rows(const uint8_t *__restrict__ weight, bool fp8, int64_t scales_at,
                           const int32_t *__restrict__ ids, int32_t vocab, int32_t hidden,
                           int32_t streams, __nv_bfloat16 *__restrict__ residual) {
  const int64_t row = blockIdx.x;
  const int32_t id = ids[row];
  if (id < 0 || id >= vocab) {
    __trap();
  }
  float scale = 1.0F;
  if (fp8) {
    scale = __bfloat162float(reinterpret_cast<const __nv_bfloat16 *>(weight + scales_at)[id]);
  }
  for (int32_t h = static_cast<int32_t>(threadIdx.x); h < hidden; h += kThreads) {
    __nv_bfloat16 value;
    if (fp8) {
      const auto code = weight[static_cast<int64_t>(id) * hidden + h];
      __nv_fp8_e4m3 e;
      e.__x = code;
      value = __float2bfloat16(static_cast<float>(e) * scale);
    } else {
      value = reinterpret_cast<const __nv_bfloat16 *>(weight)[static_cast<int64_t>(id) * hidden + h];
    }
    for (int32_t s = 0; s < streams; ++s) {
      residual[(row * streams + s) * hidden + h] = value;
    }
  }
}

// One block per column: its row, written to every stream. A row outside the residual traps rather
// than writing another call's activations.
__global__ void embed_columns(const __nv_bfloat16 *__restrict__ columns, const int32_t *__restrict__ rows,
                              int32_t residual_rows, int32_t hidden, int32_t streams,
                              __nv_bfloat16 *__restrict__ residual) {
  const int64_t column = blockIdx.x;
  const int32_t row = rows[column];
  if (row < 0 || row >= residual_rows) {
    __trap();
  }
  for (int32_t h = static_cast<int32_t>(threadIdx.x); h < hidden; h += kThreads) {
    const __nv_bfloat16 value = columns[column * hidden + h];
    for (int32_t s = 0; s < streams; ++s) {
      residual[(static_cast<int64_t>(row) * streams + s) * hidden + h] = value;
    }
  }
}

}  // namespace

int32_t fn_embed_columns(const Geometry &g, const void *columns, const int32_t *rows, int32_t count,
                         int32_t residual_rows, void *residual, cudaStream_t stream) {
  if (columns == nullptr || rows == nullptr || residual == nullptr || count <= 0 || residual_rows <= 0) {
    fn_set_error("fn_embed_columns: null operand or no columns");
    return -1;
  }
  embed_columns<<<count, kThreads, 0, stream>>>(static_cast<const __nv_bfloat16 *>(columns), rows, residual_rows,
                                                g.hidden, g.streams, static_cast<__nv_bfloat16 *>(residual));
  if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) {
    fn_set_error(std::string("fn_embed_columns: launch failed: ") + cudaGetErrorString(err));
    return -1;
  }
  return 0;
}

namespace {

// fn_embed's launch into `streams` copies of each row.
int32_t embed_into(const Geometry &g, const Linear &embed, const int32_t *ids, int32_t rows, int32_t streams,
                   void *out, cudaStream_t stream, const char *op) {
  if (embed.rows != g.vocab || embed.cols != g.hidden) {
    fn_set_error(std::string(op) + ": embed_tokens is [" + std::to_string(embed.rows) + "," +
                 std::to_string(embed.cols) + "], not [vocab, hidden]");
    return -1;
  }
  const bool fp8 = embed.format == WeightFormat::Fp8RowScale;
  // row-scale-v1: codes [rows][cols], zero padding to a multiple of 256, BF16 scales [rows].
  const int64_t codes = static_cast<int64_t>(embed.rows) * embed.cols;
  const int64_t scales_at = (codes + 255) / 256 * 256;
  embed_rows<<<rows, kThreads, 0, stream>>>(static_cast<const uint8_t *>(embed.data), fp8, scales_at,
                                            ids, g.vocab, g.hidden, streams,
                                            static_cast<__nv_bfloat16 *>(out));
  if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) {
    fn_set_error(std::string(op) + ": launch failed: " + cudaGetErrorString(err));
    return -1;
  }
  return 0;
}

}  // namespace

int32_t fn_embed_one(const Geometry &g, const Linear &embed, const int32_t *ids, int32_t rows, void *out,
                     cudaStream_t stream) {
  if (embed.data == nullptr || ids == nullptr || out == nullptr || rows <= 0) {
    fn_set_error("fn_embed_one: null operand or no rows");
    return -1;
  }
  return embed_into(g, embed, ids, rows, /*streams=*/1, out, stream, "fn_embed_one");
}

int32_t fn_embed(const Geometry &g, const Linear &embed, const int32_t *ids, int32_t rows,
                 void *residual, cudaStream_t stream) {
  if (embed.data == nullptr || ids == nullptr || residual == nullptr || rows <= 0) {
    fn_set_error("fn_embed: null operand or no rows");
    return -1;
  }
  return embed_into(g, embed, ids, rows, g.streams, residual, stream, "fn_embed");
}

std::size_t fn_head_scratch_bytes(const Geometry &g, int32_t rows) {
  const std::size_t x = (static_cast<std::size_t>(rows) * g.hidden * 2 + 255) / 256 * 256;
  return x + fn_hc_mix_scratch_bytes(g, rows);
}

int32_t fn_head(const Geometry &g, const HcWeights &final_mixer, const Linear &head,
                const void *residual, int32_t rows, void *logits, ninfer::DeviceArena &scratch,
                cudaStream_t stream, int32_t launch_rows) {
  auto scope = scratch.scope();
  void *x = scratch.alloc_bytes(static_cast<std::size_t>(rows) * g.hidden * 2).data;
  if (fn_hc_mix(g, final_mixer, residual, rows, x, nullptr, scratch, stream, launch_rows) != 0) {
    return -1;
  }
  return fn_linear(head, x, rows, logits, /*y_f32=*/false, scratch, stream, launch_rows);
}

}  // namespace ignis::flash_next
