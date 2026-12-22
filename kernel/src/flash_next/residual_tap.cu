// ignis kernel leaf: Flash-Next residual-stack tap -- test-only diagnostic seam (spec
// flash-next/07 phase A). See kernel/include/ignis_fn_residual_tap.h for what it captures and
// why compiling into ignis_kernel does not make it ship.
//
// Style follows kv_capture.cu and attn_tap.cu: explicit pointers and sizes, int32 return codes
// (0 ok, -1 error via ignis_fn_residual_tap_last_error), validate before touching the GPU, and
// name the value that failed.

#include "ignis_fn_residual_tap.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace {

thread_local std::string g_last_error;

void set_error(std::string message) { g_last_error = std::move(message); }

struct Tap {
  std::atomic<bool> armed{false};
  std::uint16_t *out = nullptr;
  std::int64_t first = 0;
  std::int64_t max_rows = 0;
  std::int32_t row_elems = 0;
  std::int64_t written = 0;
};

Tap g_tap;

// The attention-input tap (GitHub #813): the layers armed, in their slot order.
struct InputTap {
  std::atomic<bool> armed{false};
  std::uint16_t *out = nullptr;
  std::int64_t first = 0;
  std::int64_t max_rows = 0;
  std::int32_t hidden = 0;
  std::vector<std::int32_t> layers;
  std::int64_t written = 0;
};

InputTap g_input_tap;

// The indexer tap (GitHub #950): one attention layer's index_qk_proj rows, its norms and its rope.
struct IndexerTap {
  std::atomic<bool> armed{false};
  std::uint16_t *out = nullptr;
  std::uint16_t *norms = nullptr;
  float *rope = nullptr;
  std::int64_t first = 0;
  std::int64_t max_rows = 0;
  std::int32_t attn_ordinal = 0;
  std::int32_t row_elems = 0;
  std::int64_t written = 0;
};

IndexerTap g_indexer_tap;

// GitHub #951: each arm and disarm of any of the three.
std::atomic<std::uint64_t> g_generation{0};

}  // namespace

uint64_t ignis_fn_taps_generation(void) { return g_generation.load(); }

void ignis_fn_taps_changed(void) { g_generation.fetch_add(1); }

extern "C" int32_t ignis_fn_residual_tap_arm(uint16_t *out_rows, int64_t first_position, int64_t max_rows,
                                             int32_t row_elems) {
  if (out_rows == nullptr) {
    set_error("ignis_fn_residual_tap_arm: null out_rows");
    return -1;
  }
  if (first_position < 0 || max_rows <= 0 || row_elems <= 0) {
    set_error("ignis_fn_residual_tap_arm: first_position " + std::to_string(first_position) + ", max_rows " +
              std::to_string(max_rows) + ", row_elems " + std::to_string(row_elems) +
              ": the first must be >= 0 and the others > 0");
    return -1;
  }
  if (g_tap.armed.load()) {
    set_error("ignis_fn_residual_tap_arm: already armed (one arm per process)");
    return -1;
  }
  g_tap.out = out_rows;
  g_tap.first = first_position;
  g_tap.max_rows = max_rows;
  g_tap.row_elems = row_elems;
  g_tap.written = 0;
  g_tap.armed.store(true);
  g_generation.fetch_add(1);
  return 0;
}

extern "C" int32_t ignis_fn_residual_tap_disarm(int64_t *rows_written) {
  if (rows_written != nullptr) *rows_written = g_tap.armed.load() ? g_tap.written : 0;
  g_tap.armed.store(false);
  g_generation.fetch_add(1);
  g_tap.out = nullptr;
  g_tap.written = 0;
  return 0;
}

extern "C" const char *ignis_fn_residual_tap_last_error(void) { return g_last_error.c_str(); }

namespace {

// The review of #866: a tap's copy lands in the caller's pageable rows when it is made, so a tap
// refuses a capture (a prompt chunk's graph, GitHub #878) by name, whatever a driver would take
// into a graph: the chunk then runs eagerly and its rows are copied once (prefill_graph.h).
bool refuses_capture(cudaStream_t stream, const char *tap) {
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &status) != cudaSuccess || status == cudaStreamCaptureStatusNone) return false;
  set_error(std::string("the ") + tap + " copies to the host, which no captured chunk does");
  return true;
}

}  // namespace

int32_t ignis_fn_residual_tap_record(int64_t position, int32_t rows, int32_t row_elems, const void *device_rows,
                                     cudaStream_t stream) {
  if (!g_tap.armed.load()) return 0;
  if (row_elems != g_tap.row_elems) {
    set_error("the residual tap was armed for rows of " + std::to_string(g_tap.row_elems) +
              " elements, the chunk's rows have " + std::to_string(row_elems));
    return -1;
  }
  const std::int64_t begin = std::max<std::int64_t>(position, g_tap.first);
  const std::int64_t end = std::min<std::int64_t>(position + rows, g_tap.first + g_tap.max_rows);
  if (begin >= end) return 0;
  if (refuses_capture(stream, "residual tap")) return -1;
  const auto row_bytes = static_cast<std::size_t>(row_elems) * sizeof(std::uint16_t);
  const cudaError_t err = cudaMemcpyAsync(
      g_tap.out + (begin - g_tap.first) * row_elems,
      static_cast<const unsigned char *>(device_rows) + static_cast<std::size_t>(begin - position) * row_bytes,
      static_cast<std::size_t>(end - begin) * row_bytes, cudaMemcpyDeviceToHost, stream);
  if (err != cudaSuccess) {
    set_error(std::string("the residual tap's copy: ") + cudaGetErrorString(err));
    return -1;
  }
  g_tap.written += end - begin;
  return 0;
}

extern "C" int32_t ignis_fn_attention_input_tap_arm(uint16_t *out_rows, int64_t first_position, int64_t max_rows,
                                                    int32_t hidden, const int32_t *layers, int32_t layer_count) {
  if (out_rows == nullptr || layers == nullptr) {
    set_error("ignis_fn_attention_input_tap_arm: null out_rows or layers");
    return -1;
  }
  if (first_position < 0 || max_rows <= 0 || hidden <= 0 || layer_count <= 0) {
    set_error("ignis_fn_attention_input_tap_arm: first_position " + std::to_string(first_position) + ", max_rows " +
              std::to_string(max_rows) + ", hidden " + std::to_string(hidden) + ", layer_count " +
              std::to_string(layer_count) + ": the first must be >= 0 and the others > 0");
    return -1;
  }
  std::vector<std::int32_t> armed(layers, layers + layer_count);
  for (std::size_t at = 0; at < armed.size(); ++at) {
    if (armed[at] < 0 || std::find(armed.begin(), armed.begin() + at, armed[at]) != armed.begin() + at) {
      set_error("ignis_fn_attention_input_tap_arm: layer " + std::to_string(armed[at]) +
                " is negative or named twice");
      return -1;
    }
  }
  if (g_input_tap.armed.load()) {
    set_error("ignis_fn_attention_input_tap_arm: already armed (one arm per process)");
    return -1;
  }
  g_input_tap.out = out_rows;
  g_input_tap.first = first_position;
  g_input_tap.max_rows = max_rows;
  g_input_tap.hidden = hidden;
  g_input_tap.layers = std::move(armed);
  g_input_tap.written = 0;
  g_input_tap.armed.store(true);
  g_generation.fetch_add(1);
  return 0;
}

extern "C" int32_t ignis_fn_attention_input_tap_disarm(int64_t *rows_written) {
  if (rows_written != nullptr) *rows_written = g_input_tap.armed.load() ? g_input_tap.written : 0;
  g_input_tap.armed.store(false);
  g_generation.fetch_add(1);
  g_input_tap.out = nullptr;
  g_input_tap.layers.clear();
  g_input_tap.written = 0;
  return 0;
}

int32_t ignis_fn_attention_input_tap_record(int32_t layer, int64_t position, int32_t rows, int32_t hidden,
                                            const void *device_rows, cudaStream_t stream) {
  if (!g_input_tap.armed.load()) return 0;
  const auto &layers = g_input_tap.layers;
  const auto slot = std::find(layers.begin(), layers.end(), layer);
  if (slot == layers.end()) return 0;
  if (hidden != g_input_tap.hidden) {
    set_error("the attention-input tap was armed for rows of " + std::to_string(g_input_tap.hidden) +
              " elements, layer " + std::to_string(layer) + "'s rows have " + std::to_string(hidden));
    return -1;
  }
  const std::int64_t begin = std::max<std::int64_t>(position, g_input_tap.first);
  const std::int64_t end = std::min<std::int64_t>(position + rows, g_input_tap.first + g_input_tap.max_rows);
  if (begin >= end) return 0;
  if (refuses_capture(stream, "attention-input tap")) return -1;
  const auto row_bytes = static_cast<std::size_t>(hidden) * sizeof(std::uint16_t);
  const auto count = static_cast<std::size_t>(layers.size());
  // Each position's row of this layer at its slot of the position's concatenation: a pitched copy.
  const cudaError_t err = cudaMemcpy2DAsync(
      g_input_tap.out + ((begin - g_input_tap.first) * static_cast<std::int64_t>(count) + (slot - layers.begin())) * hidden,
      count * row_bytes,
      static_cast<const unsigned char *>(device_rows) + static_cast<std::size_t>(begin - position) * row_bytes, row_bytes,
      row_bytes, static_cast<std::size_t>(end - begin), cudaMemcpyDeviceToHost, stream);
  if (err != cudaSuccess) {
    set_error(std::string("the attention-input tap's copy: ") + cudaGetErrorString(err));
    return -1;
  }
  if (slot == layers.begin()) g_input_tap.written += end - begin;
  return 0;
}

extern "C" int32_t ignis_fn_indexer_tap_arm(uint16_t *out_qk, int64_t first_position, int64_t max_rows,
                                            int32_t attn_ordinal, int32_t row_elems, uint16_t *out_norms,
                                            float *out_rope) {
  if (out_qk == nullptr || out_norms == nullptr || out_rope == nullptr) {
    set_error("ignis_fn_indexer_tap_arm: null out_qk, out_norms or out_rope");
    return -1;
  }
  if (first_position < 0 || max_rows <= 0 || row_elems <= 0 || attn_ordinal < 0) {
    set_error("ignis_fn_indexer_tap_arm: first_position " + std::to_string(first_position) + ", max_rows " +
              std::to_string(max_rows) + ", row_elems " + std::to_string(row_elems) + ", attn_ordinal " +
              std::to_string(attn_ordinal) + ": the first and the last must be >= 0 and the others > 0");
    return -1;
  }
  if (g_indexer_tap.armed.load()) {
    set_error("ignis_fn_indexer_tap_arm: already armed (one arm per process)");
    return -1;
  }
  g_indexer_tap.out = out_qk;
  g_indexer_tap.norms = out_norms;
  g_indexer_tap.rope = out_rope;
  g_indexer_tap.first = first_position;
  g_indexer_tap.max_rows = max_rows;
  g_indexer_tap.attn_ordinal = attn_ordinal;
  g_indexer_tap.row_elems = row_elems;
  g_indexer_tap.written = 0;
  g_indexer_tap.armed.store(true);
  g_generation.fetch_add(1);
  return 0;
}

extern "C" int32_t ignis_fn_indexer_tap_disarm(int64_t *rows_written) {
  if (rows_written != nullptr) *rows_written = g_indexer_tap.armed.load() ? g_indexer_tap.written : 0;
  g_indexer_tap.armed.store(false);
  g_generation.fetch_add(1);
  g_indexer_tap.out = nullptr;
  g_indexer_tap.norms = nullptr;
  g_indexer_tap.rope = nullptr;
  g_indexer_tap.written = 0;
  return 0;
}

int32_t ignis_fn_indexer_tap_record(int32_t attn_ordinal, int64_t position, int32_t rows, int32_t row_elems,
                                    const void *qk, const void *q_norm, const void *k_norm, const float *rope,
                                    cudaStream_t stream) {
  if (!g_indexer_tap.armed.load() || attn_ordinal != g_indexer_tap.attn_ordinal) return 0;
  if (row_elems != g_indexer_tap.row_elems) {
    set_error("the indexer tap was armed for rows of " + std::to_string(g_indexer_tap.row_elems) +
              " elements, attention layer " + std::to_string(attn_ordinal) + "'s have " + std::to_string(row_elems));
    return -1;
  }
  const std::int64_t begin = std::max<std::int64_t>(position, g_indexer_tap.first);
  const std::int64_t end = std::min<std::int64_t>(position + rows, g_indexer_tap.first + g_indexer_tap.max_rows);
  if (begin >= end) return 0;
  if (refuses_capture(stream, "indexer tap")) return -1;
  const auto row_bytes = static_cast<std::size_t>(row_elems) * sizeof(std::uint16_t);
  constexpr std::size_t kNorm = 128 * sizeof(std::uint16_t);
  cudaError_t err = cudaMemcpyAsync(
      g_indexer_tap.out + (begin - g_indexer_tap.first) * row_elems,
      static_cast<const unsigned char *>(qk) + static_cast<std::size_t>(begin - position) * row_bytes,
      static_cast<std::size_t>(end - begin) * row_bytes, cudaMemcpyDeviceToHost, stream);
  if (err == cudaSuccess) err = cudaMemcpyAsync(g_indexer_tap.norms, q_norm, kNorm, cudaMemcpyDeviceToHost, stream);
  if (err == cudaSuccess) err = cudaMemcpyAsync(g_indexer_tap.norms + 128, k_norm, kNorm, cudaMemcpyDeviceToHost, stream);
  if (err != cudaSuccess) {
    set_error(std::string("the indexer tap's copy: ") + cudaGetErrorString(err));
    return -1;
  }
  std::copy(rope, rope + 33, g_indexer_tap.rope);
  g_indexer_tap.written += end - begin;
  return 0;
}
