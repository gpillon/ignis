// ignis kernel leaf -- the Flash-Next program's attention-score tap (GitHub #1010): test-only. See
// kernel/include/ignis_fn_attention_tap.h for what it scores and why compiling into ignis_kernel does not
// make it ship, attention_tap.h for the hook qsa::run calls.
//
// Style follows residual_tap.cu and attn_tap.cu: explicit pointers and sizes, int32 return codes (0 ok,
// -1 error via ignis_fn_attention_tap_last_error), validate before touching the GPU, and name the value
// that failed. The scores are formed on the card, from the rows the attention read, into buffers the arm
// allocates; the disarm copies them out.

#include "attention_tap.h"

#include "ignis_fn_attention_tap.h"
#include "ignis_fn_residual_tap.h"

#include "ninfer/ops/gqa_attention.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace ignis::flash_next::attention_tap {

namespace {

constexpr int32_t kHeadDim = 256;
constexpr int32_t kKvHeads = 2;
constexpr int32_t kRecent = static_cast<int32_t>(ninfer::ops::kGqaHqRecentKeys);
// A block scores this many keys of one query head, a warp each.
constexpr int32_t kKeysPerBlock = 8;

thread_local std::string g_last_error;

void set_error(std::string message) { g_last_error = std::move(message); }

struct Tap {
  std::atomic<bool> armed{false};
  std::vector<int32_t> ordinals;
  int32_t q_heads = 0;
  int64_t query = 0;
  int64_t key_begin = 0;
  int32_t key_count = 0;
  int64_t max_positions = 0;
  float *read_out = nullptr;
  float *every_out = nullptr;
  uint16_t *q_out = nullptr;
  uint16_t *k_out = nullptr;
  // On the card: read and every [layer][q_head][key], the listed calls' read counts [layer], the
  // query rows [layer][q_head][dim] and the keys [layer][position][kv_head][dim].
  float *read = nullptr;
  float *every = nullptr;
  int32_t *counts = nullptr;
  uint16_t *q = nullptr;
  uint16_t *k = nullptr;
  std::vector<int32_t> seen;
  std::vector<int64_t> read_keys;  // -1 unseen, -2 the listed count on the card
  std::vector<int64_t> k_rows;
};

Tap g_tap;

enum From : int32_t { kPages = 0, kPositions = 1, kPrompt = 2 };

struct ScoreArgs {
  const __nv_bfloat16 *q;  // the row's [q_heads][256]
  const __nv_bfloat16 *k;  // the K plane's pages, the rows by position, or PromptRows' far and window rows
  const __nv_bfloat16 *own;
  const int32_t *block_tables;
  int32_t logical_pages;
  int32_t slot;
  int32_t group;
  int32_t from;
  int32_t first;  // the call's first position
  int32_t at;     // the scored row's position
  int32_t window_row;
  int32_t window_first;
  int32_t key_begin;
  int32_t key_count;
  int32_t dense;
  float *read;
  float *every;
};

// Key `pos` of KV head `head` where the attention read it for row `at`: the page (qsa_dense.cu's
// key_row), the row by position, or the prompt route's rows by its rule for that row
// (qsa_sparse.cu's staged_prompt_attend_kernel: its own key, the window's, else the far ones).
__device__ __forceinline__ const __nv_bfloat16 *key_row(const ScoreArgs &a, int32_t head, int32_t pos) {
  if (a.from == kPages) {
    const int32_t page = a.block_tables[static_cast<int64_t>(a.slot) * a.logical_pages + (pos >> 6)];
    return a.k + ((static_cast<int64_t>(page) * kKvHeads + head) * 64 + (pos & 63)) * kHeadDim;
  }
  if (a.from == kPositions) return a.k + (static_cast<int64_t>(pos) * kKvHeads + head) * kHeadDim;
  if (pos == a.at) return a.own + (static_cast<int64_t>(pos - a.first) * kKvHeads + head) * kHeadDim;
  const int64_t r = pos >= a.at - kRecent ? static_cast<int64_t>(a.window_row) + (pos - a.window_first) : pos;
  return a.k + (r * kKvHeads + head) * kHeadDim;
}

// A warp a key of the span, a block (kKeysPerBlock keys, one query head): q . k / 16 in fp32, every
// reading's, and the read one's where the call is dense (every key read), else -inf until listed_kernel.
__global__ void score_kernel(ScoreArgs a) {
  const int warp = static_cast<int>(threadIdx.x >> 5), lane = static_cast<int>(threadIdx.x & 31);
  const int32_t i = static_cast<int32_t>(blockIdx.x) * kKeysPerBlock + warp;
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  if (i >= a.key_count) return;
  const __nv_bfloat16 *q = a.q + static_cast<int64_t>(h) * kHeadDim;
  const __nv_bfloat16 *k = key_row(a, h / a.group, a.key_begin + i);
  float acc = 0.0F;
  for (int d = lane; d < kHeadDim; d += 32) acc = fmaf(__bfloat162float(q[d]), __bfloat162float(k[d]), acc);
  for (int offset = 16; offset > 0; offset /= 2) acc += __shfl_xor_sync(0xffffffffU, acc, offset);
  if (lane == 0) {
    const float s = acc * (1.0F / 16.0F);  // 1 / sqrt(256)
    const int64_t at = static_cast<int64_t>(h) * a.key_count + i;
    a.every[at] = s;
    a.read[at] = a.dense != 0 ? s : -INFINITY;
  }
}

struct ListArgs {
  const int32_t *list;   // the row's selection, ascending, -1 past its count
  const int32_t *count;  // the row's count
  int32_t width;
  int32_t q_heads;
  int32_t key_begin;
  int32_t key_count;
  int32_t *read_keys;
  const float *every;
  float *read;
};

// A thread a list entry: the listed keys of the span take their score in the read reading.
__global__ void listed_kernel(ListArgs a) {
  const int32_t j = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  const int32_t count = *a.count;
  if (j == 0) *a.read_keys = count;
  if (j >= count || j >= a.width) return;
  const int32_t i = a.list[j] - a.key_begin;
  if (i < 0 || i >= a.key_count) return;
  for (int32_t h = 0; h < a.q_heads; ++h) {
    const int64_t at = static_cast<int64_t>(h) * a.key_count + i;
    a.read[at] = a.every[at];
  }
}

// residual_tap.cu's rule: a copy the host must see is never part of a captured chunk; refused by name, the
// chunk runs eagerly (prefill_graph.h).
bool refuses_capture(cudaStream_t stream) {
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &status) != cudaSuccess || status == cudaStreamCaptureStatusNone) return false;
  set_error("the attention-score tap scores on the host's arm, which no captured chunk does");
  return true;
}

void release() {
  for (void *p : {static_cast<void *>(g_tap.read), static_cast<void *>(g_tap.every), static_cast<void *>(g_tap.counts),
                  static_cast<void *>(g_tap.q), static_cast<void *>(g_tap.k)}) {
    if (p != nullptr) (void)cudaFree(p);
  }
  g_tap.read = g_tap.every = nullptr;
  g_tap.counts = nullptr;
  g_tap.q = g_tap.k = nullptr;
}

}  // namespace

bool armed() { return g_tap.armed.load(std::memory_order_relaxed); }

const char *last_error() { return g_last_error.c_str(); }

int32_t record(const Geometry &g, int32_t attn_ordinal, const Batch &batch, const __nv_bfloat16 *q,
               const __nv_bfloat16 *k, const sparse::KvSource *source, const sparse::PromptRows *prompt,
               const Selection &selection, cudaStream_t stream) {
  if (!armed() || batch.prompt_slot < 0 || batch.lanes != 1 || batch.verify != nullptr) return 0;
  const auto found = std::find(g_tap.ordinals.begin(), g_tap.ordinals.end(), attn_ordinal);
  if (found == g_tap.ordinals.end()) return 0;
  const auto slot = static_cast<std::size_t>(found - g_tap.ordinals.begin());
  const int32_t rows = batch.rows();
  const int64_t first = static_cast<int64_t>(batch.max_visible) - rows;
  const bool holds_query = g_tap.query >= first && g_tap.query < batch.max_visible;
  const int64_t keys_end = std::min<int64_t>(batch.max_visible, g_tap.max_positions);
  const bool copies_keys = g_tap.k != nullptr && first < keys_end;
  if (!holds_query && !copies_keys) return 0;
  const std::string layer = "attention layer " + std::to_string(attn_ordinal);
  if (g.q_heads != g_tap.q_heads || g.kv_heads != kKvHeads || g.head_dim != kHeadDim) {
    set_error(layer + " has " + std::to_string(g.q_heads) + " query heads, " + std::to_string(g.kv_heads) +
              " KV heads of " + std::to_string(g.head_dim) + "; the tap was armed for " +
              std::to_string(g_tap.q_heads) + ", " + std::to_string(kKvHeads) + " of " + std::to_string(kHeadDim));
    return -1;
  }
  if (refuses_capture(stream)) return -1;
  const std::size_t key_row_bytes = static_cast<std::size_t>(kKvHeads) * kHeadDim * sizeof(uint16_t);
  if (copies_keys) {
    const cudaError_t err = cudaMemcpyAsync(
        g_tap.k + (static_cast<int64_t>(slot) * g_tap.max_positions + first) * kKvHeads * kHeadDim, k,
        static_cast<std::size_t>(keys_end - first) * key_row_bytes, cudaMemcpyDeviceToDevice, stream);
    if (err != cudaSuccess) {
      set_error(layer + ": the keys' copy: " + cudaGetErrorString(err));
      return -1;
    }
    g_tap.k_rows[slot] += keys_end - first;
  }
  if (!holds_query) return 0;

  const auto row = static_cast<int32_t>(g_tap.query - first);
  ScoreArgs a{};
  a.q = q + static_cast<int64_t>(row) * g.q_heads * kHeadDim;
  a.group = g.q_heads / kKvHeads;
  a.first = static_cast<int32_t>(first);
  a.at = static_cast<int32_t>(g_tap.query);
  a.key_begin = static_cast<int32_t>(g_tap.key_begin);
  a.key_count = g_tap.key_count;
  a.dense = selection.dense ? 1 : 0;
  const std::size_t layer_scores = static_cast<std::size_t>(g_tap.q_heads) * static_cast<std::size_t>(g_tap.key_count);
  a.read = g_tap.read + slot * layer_scores;
  a.every = g_tap.every + slot * layer_scores;
  if (prompt != nullptr) {
    a.from = kPrompt;
    a.k = prompt->k;
    a.own = prompt->own_k;
    a.window_row = prompt->window_row;
    a.window_first = std::max<int32_t>(0, a.first - kRecent);
  } else if (source != nullptr && source->mode == sparse::KvSource::Mode::Paged) {
    a.from = kPages;
    a.k = source->k;
    a.block_tables = source->block_tables;
    a.logical_pages = source->logical_pages;
    a.slot = batch.prompt_slot;
  } else if (source != nullptr && source->mode == sparse::KvSource::Mode::ByPosition) {
    a.from = kPositions;
    a.k = source->k;
  } else {
    set_error(layer + ": the call read its keys by list (a one-token chunk past the dense threshold under "
                      "hq-e8-2b), where no row of the keys it did not list exists: cut the prompt so the "
                      "query's chunk has two tokens or more");
    return -1;
  }
  const dim3 grid(static_cast<unsigned>((g_tap.key_count + kKeysPerBlock - 1) / kKeysPerBlock),
                  static_cast<unsigned>(g_tap.q_heads));
  score_kernel<<<grid, kKeysPerBlock * 32, 0, stream>>>(a);
  if (!selection.dense) {
    ListArgs l{};
    l.width = g.selection_width();
    l.list = selection.tokens + static_cast<int64_t>(row) * l.width;
    l.count = selection.counts + row;
    l.q_heads = g_tap.q_heads;
    l.key_begin = a.key_begin;
    l.key_count = a.key_count;
    l.read_keys = g_tap.counts + slot;
    l.every = a.every;
    l.read = a.read;
    listed_kernel<<<static_cast<unsigned>((l.width + 255) / 256), 256, 0, stream>>>(l);
    g_tap.read_keys[slot] = -2;
  } else {
    g_tap.read_keys[slot] = g_tap.query + 1;
  }
  cudaError_t err = cudaGetLastError();
  if (err == cudaSuccess) {
    const std::size_t q_bytes = static_cast<std::size_t>(g_tap.q_heads) * kHeadDim * sizeof(uint16_t);
    err = cudaMemcpyAsync(g_tap.q + slot * static_cast<std::size_t>(g_tap.q_heads) * kHeadDim, a.q, q_bytes, cudaMemcpyDeviceToDevice, stream);
  }
  if (err != cudaSuccess) {
    set_error(layer + ": the scores' launch: " + cudaGetErrorString(err));
    return -1;
  }
  g_tap.seen[slot] = 1;
  return 0;
}

}  // namespace ignis::flash_next::attention_tap

extern "C" int32_t ignis_fn_attention_tap_arm(const int32_t *attn_ordinals, int32_t n_layers, int32_t q_heads,
                                              int64_t query_position, int64_t key_begin, int64_t key_count,
                                              float *read_out, float *every_out, uint16_t *q_out, uint16_t *k_out,
                                              int64_t max_positions) {
  using namespace ignis::flash_next::attention_tap;
  if (attn_ordinals == nullptr || read_out == nullptr || every_out == nullptr) {
    set_error("ignis_fn_attention_tap_arm: null attn_ordinals, read_out or every_out");
    return -1;
  }
  if (n_layers <= 0 || q_heads <= 0 || q_heads % kKvHeads != 0 || key_count <= 0 || key_begin < 0 ||
      key_begin + key_count > query_position + 1 || key_count > INT32_MAX || query_position >= INT32_MAX) {
    set_error("ignis_fn_attention_tap_arm: n_layers " + std::to_string(n_layers) + ", q_heads " +
              std::to_string(q_heads) + ", query " + std::to_string(query_position) + ", span [" +
              std::to_string(key_begin) + ", " + std::to_string(key_begin + key_count) +
              "): layers and an even count of heads, and a nonempty span of keys at or before the query");
    return -1;
  }
  if (k_out != nullptr && max_positions <= 0) {
    set_error("ignis_fn_attention_tap_arm: k_out with max_positions " + std::to_string(max_positions));
    return -1;
  }
  std::vector<int32_t> ordinals(attn_ordinals, attn_ordinals + n_layers);
  for (std::size_t at = 0; at < ordinals.size(); ++at) {
    if (ordinals[at] < 0 || std::find(ordinals.begin(), ordinals.begin() + at, ordinals[at]) != ordinals.begin() + at) {
      set_error("ignis_fn_attention_tap_arm: attention layer " + std::to_string(ordinals[at]) +
                " is negative or named twice");
      return -1;
    }
  }
  if (g_tap.armed.load()) {
    set_error("ignis_fn_attention_tap_arm: already armed (one arm per process)");
    return -1;
  }
  const auto layers = static_cast<std::size_t>(n_layers);
  const std::size_t scores = layers * static_cast<std::size_t>(q_heads) * static_cast<std::size_t>(key_count);
  const std::size_t q_elems = layers * static_cast<std::size_t>(q_heads) * kHeadDim;
  const std::size_t k_elems =
      k_out == nullptr ? 0 : layers * static_cast<std::size_t>(max_positions) * kKvHeads * kHeadDim;
  cudaError_t err = cudaMalloc(reinterpret_cast<void **>(&g_tap.read), scores * sizeof(float));
  if (err == cudaSuccess) err = cudaMalloc(reinterpret_cast<void **>(&g_tap.every), scores * sizeof(float));
  if (err == cudaSuccess) err = cudaMalloc(reinterpret_cast<void **>(&g_tap.counts), layers * sizeof(int32_t));
  if (err == cudaSuccess) err = cudaMalloc(reinterpret_cast<void **>(&g_tap.q), q_elems * sizeof(uint16_t));
  if (err == cudaSuccess && k_elems != 0) err = cudaMalloc(reinterpret_cast<void **>(&g_tap.k), k_elems * sizeof(uint16_t));
  // An unseen layer reads NaN, a row never written zero.
  if (err == cudaSuccess) err = cudaMemset(g_tap.read, 0xFF, scores * sizeof(float));
  if (err == cudaSuccess) err = cudaMemset(g_tap.every, 0xFF, scores * sizeof(float));
  if (err == cudaSuccess) err = cudaMemset(g_tap.q, 0, q_elems * sizeof(uint16_t));
  if (err == cudaSuccess && k_elems != 0) err = cudaMemset(g_tap.k, 0, k_elems * sizeof(uint16_t));
  if (err != cudaSuccess) {
    set_error(std::string("ignis_fn_attention_tap_arm: the device buffers: ") + cudaGetErrorString(err));
    release();
    return -1;
  }
  g_tap.ordinals = std::move(ordinals);
  g_tap.q_heads = q_heads;
  g_tap.query = query_position;
  g_tap.key_begin = key_begin;
  g_tap.key_count = static_cast<int32_t>(key_count);
  g_tap.max_positions = k_out == nullptr ? 0 : max_positions;
  g_tap.read_out = read_out;
  g_tap.every_out = every_out;
  g_tap.q_out = q_out;
  g_tap.k_out = k_out;
  g_tap.seen.assign(layers, 0);
  g_tap.read_keys.assign(layers, -1);
  g_tap.k_rows.assign(layers, 0);
  g_tap.armed.store(true);
  ignis_fn_taps_changed();
  return 0;
}

extern "C" int32_t ignis_fn_attention_tap_disarm(int32_t *seen, int64_t *read_keys, int64_t *k_rows) {
  using namespace ignis::flash_next::attention_tap;
  if (!g_tap.armed.load()) return 0;
  g_tap.armed.store(false);
  ignis_fn_taps_changed();
  const std::size_t layers = g_tap.ordinals.size();
  const std::size_t scores = layers * static_cast<std::size_t>(g_tap.q_heads) * static_cast<std::size_t>(g_tap.key_count);
  std::vector<int32_t> counts(layers, 0);
  cudaError_t err = cudaDeviceSynchronize();
  if (err == cudaSuccess) err = cudaMemcpy(g_tap.read_out, g_tap.read, scores * sizeof(float), cudaMemcpyDeviceToHost);
  if (err == cudaSuccess) err = cudaMemcpy(g_tap.every_out, g_tap.every, scores * sizeof(float), cudaMemcpyDeviceToHost);
  if (err == cudaSuccess) err = cudaMemcpy(counts.data(), g_tap.counts, layers * sizeof(int32_t), cudaMemcpyDeviceToHost);
  if (err == cudaSuccess && g_tap.q_out != nullptr) {
    err = cudaMemcpy(g_tap.q_out, g_tap.q, layers * static_cast<std::size_t>(g_tap.q_heads) * kHeadDim * sizeof(uint16_t),
                     cudaMemcpyDeviceToHost);
  }
  if (err == cudaSuccess && g_tap.k_out != nullptr) {
    err = cudaMemcpy(g_tap.k_out, g_tap.k,
                     layers * static_cast<std::size_t>(g_tap.max_positions) * kKvHeads * kHeadDim * sizeof(uint16_t),
                     cudaMemcpyDeviceToHost);
  }
  release();
  for (std::size_t at = 0; at < layers; ++at) {
    if (seen != nullptr) seen[at] = g_tap.seen[at];
    if (read_keys != nullptr) read_keys[at] = g_tap.read_keys[at] == -2 ? counts[at] : g_tap.read_keys[at];
    if (k_rows != nullptr) k_rows[at] = g_tap.k_rows[at];
  }
  g_tap.ordinals.clear();
  g_tap.read_out = g_tap.every_out = nullptr;
  g_tap.q_out = g_tap.k_out = nullptr;
  if (err != cudaSuccess) {
    set_error(std::string("ignis_fn_attention_tap_disarm: the copies: ") + cudaGetErrorString(err));
    return -1;
  }
  return 0;
}

extern "C" const char *ignis_fn_attention_tap_last_error(void) {
  return ignis::flash_next::attention_tap::last_error();
}
