// ignis kernel leaf -- Qwen4-35B-A3B's attention readout (GitHub #1020). See attention_readout.h.
//
// One warp a key the query row read, the layer's armed query heads in shared memory: q . k / 16 in fp32,
// each head's sum in the test tap's order (attention_tap.cu's score_kernel: a lane's coordinates lane,
// lane + 32, ... by fmaf, then the xor butterfly), so the two agree bit for bit. The keys are the row's
// read keys -- every visible key on a dense call, its indexer list otherwise -- and those outside the span
// are not scored.

#include "attention_readout.h"

#include "heads.h"

#include "ninfer/ops/gqa_attention.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace ignis::flash_next::readout {

namespace {

constexpr int32_t kHeadDim = 256;
constexpr int32_t kKvHeads = 2;
constexpr int32_t kRecent = static_cast<int32_t>(ninfer::ops::kGqaHqRecentKeys);
constexpr int32_t kWarpsPerBlock = 8;
// The most query heads a layer has on the two models this program serves (Flash-Next's 32).
constexpr int32_t kMaxLayerHeads = 32;
// The layer block's header: its count, padded.
constexpr std::size_t kHeader = 16;
// The most excluded keys a set names: ignis_step.h's bound on attention_excluded_count, the 27B's too.
constexpr uint32_t kMaxExcluded = IGNIS_ATTENTION_MAX_EXCLUDED;
// What one arena allocation may lose to its alignment (DeviceArena::alloc_bytes's 256 bytes).
constexpr std::size_t kArenaAlignment = 256;

std::size_t aligned16(std::size_t bytes) { return (bytes + 15) / 16 * 16; }

// A layer block: [count | pad][positions: width int32][scores: heads x width float].
std::size_t positions_bytes(int32_t width) { return aligned16(static_cast<std::size_t>(width) * sizeof(int32_t)); }
std::size_t block_bytes(int32_t width, int32_t heads) {
  return kHeader + positions_bytes(width) + static_cast<std::size_t>(heads) * width * sizeof(float);
}

enum From : int32_t { kPages = 0, kPositions = 1, kPrompt = 2 };

struct ScoreArgs {
  const __nv_bfloat16 *q;  // the row's [q_heads][256]
  const __nv_bfloat16 *k;  // the K plane's pages, the rows by position, or PromptRows' far and window rows
  const __nv_bfloat16 *own;
  const int32_t *block_tables;
  const int32_t *list;   // the row's selection, ascending
  const int32_t *count;  // its length
  int32_t logical_pages;
  int32_t slot;
  int32_t group;
  int32_t from;
  int32_t first;  // the call's first position
  int32_t at;     // the row's position
  int32_t window_row;
  int32_t window_first;
  int32_t key_begin;
  int32_t key_end;
  int32_t dense;  // every key up to the row's own read
  int32_t width;
  int32_t heads;
  int32_t uses_kv[kKvHeads];
  int32_t head[kMaxLayerHeads];
  int32_t *count_out;
  int32_t *positions;
  float *scores;  // [heads][width]
};

// Key `pos` of KV head `head` where the attention read it for row `at`: the page (qsa_dense.cu's key_row),
// the row by position, or the prompt route's rows by its rule for that row (qsa_sparse.h's PromptRows,
// qsa_sparse.cu's staged_prompt_attend_kernel). The test tap's key_row (attention_tap.cu) is the same rule,
// and the readout's GPU test holds the two to each other.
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

// A block of kWarpsPerBlock warps, a warp a read key: its position, and inside the span each armed head's
// score.
__global__ void readout_kernel(ScoreArgs a) {
  __shared__ float q[kMaxLayerHeads * kHeadDim];
  const int t = static_cast<int>(threadIdx.x);
  for (int i = t; i < a.heads * kHeadDim; i += kWarpsPerBlock * 32) {
    q[i] = __bfloat162float(a.q[static_cast<int64_t>(a.head[i / kHeadDim]) * kHeadDim + i % kHeadDim]);
  }
  __syncthreads();
  const int32_t count = a.dense != 0 ? a.at + 1 : *a.count;
  if (blockIdx.x == 0 && t == 0) *a.count_out = count;
  const int warp = t >> 5, lane = t & 31;
  const int32_t j = static_cast<int32_t>(blockIdx.x) * kWarpsPerBlock + warp;
  if (j >= count || j >= a.width) return;
  const int32_t pos = a.dense != 0 ? j : a.list[j];
  if (lane == 0) a.positions[j] = pos;
  if (pos < a.key_begin || pos >= a.key_end) return;
  float key[kKvHeads][kHeadDim / 32] = {};
  for (int32_t h = 0; h < kKvHeads; ++h) {
    if (a.uses_kv[h] == 0) continue;
    const __nv_bfloat16 *row = key_row(a, h, pos);
#pragma unroll
    for (int i = 0; i < kHeadDim / 32; ++i) key[h][i] = __bfloat162float(row[lane + 32 * i]);
  }
  for (int32_t m = 0; m < a.heads; ++m) {
    const int32_t kv = a.head[m] / a.group;
    const float *qm = q + m * kHeadDim;
    float acc = 0.0F;
#pragma unroll
    for (int i = 0; i < kHeadDim / 32; ++i) acc = fmaf(qm[lane + 32 * i], kv == 0 ? key[0][i] : key[1][i], acc);
    for (int offset = 16; offset > 0; offset /= 2) acc += __shfl_xor_sync(0xffffffffU, acc, offset);
    if (lane == 0) a.scores[static_cast<int64_t>(m) * a.width + j] = acc * (1.0F / 16.0F);  // 1 / sqrt(256)
  }
}

}  // namespace

std::size_t staging_bytes(const Geometry &g, int32_t attention_layers) {
  return static_cast<std::size_t>(attention_layers) * block_bytes(g.selection_width(), g.q_heads);
}

bool names_readout(const ignis_prefill_options &options) {
  return options.attention_gqa_ordinal >= 0 && options.out_attention_scores != nullptr;
}

std::string arm(const Geometry &g, int32_t attention_layers, uint64_t max_context, const ignis_prefill_options &options,
                int64_t query, Armed *out) {
  const bool rows = options.out_attention_set_rows != nullptr;
  const uint32_t set = options.attention_set_count;
  // The 27B's rule: a head set rides the readout; named without it, it is a caller that meant one and
  // would silently get none.
  if (!names_readout(options)) {
    if (set > 0 || options.attention_excluded_count > 0 || rows) {
      return "a head set, excluded keys or rows without an attention readout armed to read them beside";
    }
    return {};
  }
  if (g.q_heads != kQwen4Heads.q_heads) {
    return "Qwen3.8-Flash-Next serves no attention readout (GitHub #561): Qwen4-35B-A3B's program reads one";
  }
  const auto is_head = [&](int32_t layer, int32_t head) {
    return layer >= 0 && layer < attention_layers && head >= 0 && head < g.q_heads;
  };
  const int64_t key_end = options.attention_key_begin + options.attention_key_count;
  bool ok = options.out_attention_read != nullptr &&
            is_head(options.attention_gqa_ordinal, options.attention_query_head) && options.attention_key_begin >= 0 &&
            options.attention_key_count > 0 && static_cast<uint64_t>(key_end) <= max_context &&
            set <= static_cast<uint32_t>(attention_layers * g.q_heads) && options.attention_excluded_count <= kMaxExcluded &&
            (options.attention_excluded_count == 0 || (set > 0 && options.attention_excluded != nullptr)) &&
            (!rows || (set > 0 && set <= IGNIS_ATTENTION_MAX_ROW_HEADS));
  if (ok && set > 0) {
    // The 27B's: the peak and its neighbours ride with the set, with the image grid that says which
    // neighbours exist; or its rows, over a text span, which is no grid.
    ok = options.attention_set_gqa_ordinals != nullptr && options.attention_set_query_heads != nullptr &&
         options.out_attention_set_argmax != nullptr && options.out_attention_set_peak != nullptr &&
         ((options.out_attention_set_neighbours != nullptr && options.attention_grid_cols > 0 &&
           static_cast<int64_t>(options.attention_grid_cols) <= options.attention_key_count) ||
          (rows && options.out_attention_set_neighbours == nullptr && options.attention_grid_cols == 0));
    std::vector<bool> seen(static_cast<std::size_t>(attention_layers) * g.q_heads, false);
    for (uint32_t i = 0; ok && i < set; ++i) {
      const int32_t layer = options.attention_set_gqa_ordinals[i], head = options.attention_set_query_heads[i];
      ok = is_head(layer, head) && !seen[static_cast<std::size_t>(layer) * g.q_heads + head];
      if (ok) seen[static_cast<std::size_t>(layer) * g.q_heads + head] = true;
    }
    for (uint32_t e = 0; ok && e < options.attention_excluded_count; ++e) {
      ok = options.attention_excluded[e] >= 0 && options.attention_excluded[e] < options.attention_key_count;
    }
  }
  if (!ok) {
    return "an attention readout of attention layer " + std::to_string(options.attention_gqa_ordinal) + ", head " +
           std::to_string(options.attention_query_head) + ", over " + std::to_string(options.attention_key_count) +
           " keys from " + std::to_string(options.attention_key_begin) + " with a head set of " + std::to_string(set) +
           (rows ? " read in rows" : "") + " cannot be armed on this load (its read flag, attention layers 0.." +
           std::to_string(attention_layers - 1) + " and query heads 0.." + std::to_string(g.q_heads - 1) +
           ", each head of the set once, at most " + std::to_string(kMaxExcluded) +
           " excluded keys inside the span, a span inside the load's " +
           std::to_string(max_context) +
           " tokens, and with a set its peak and neighbour buffers and an image grid of 1.." +
           std::to_string(options.attention_key_count) + " columns, or its rows: at most " +
           std::to_string(IGNIS_ATTENTION_MAX_ROW_HEADS) + " heads)";
  }
  Armed r;
  r.query = query;
  r.key_begin = options.attention_key_begin;
  r.key_count = options.attention_key_count;
  r.q_heads = g.q_heads;
  r.width = g.selection_width();
  r.layers.assign(static_cast<std::size_t>(attention_layers), Layer{});
  r.stride = block_bytes(r.width, g.q_heads);
  r.scores = options.out_attention_scores;
  r.read = options.out_attention_read;
  r.set_count = set;
  r.set_argmax = options.out_attention_set_argmax;
  r.set_peak = options.out_attention_set_peak;
  r.set_neighbours = options.out_attention_set_neighbours;
  r.set_rows = options.out_attention_set_rows;
  r.grid_cols = options.attention_grid_cols;
  r.excluded.assign(options.attention_excluded, options.attention_excluded + options.attention_excluded_count);
  std::sort(r.excluded.begin(), r.excluded.end());
  // A head's place on its layer, armed once whether it is the pointing head, one of the set or both.
  const auto place = [&](int32_t layer, int32_t head) {
    Layer &l = r.layers[static_cast<std::size_t>(layer)];
    const auto at = std::find(l.heads.begin(), l.heads.end(), head);
    if (at != l.heads.end()) return static_cast<int32_t>(at - l.heads.begin());
    l.heads.push_back(head);
    l.slot.push_back(-1);
    return static_cast<int32_t>(l.heads.size()) - 1;
  };
  for (uint32_t i = 0; i < set; ++i) {
    const int32_t layer = options.attention_set_gqa_ordinals[i];
    const int32_t index = place(layer, options.attention_set_query_heads[i]);
    r.layers[static_cast<std::size_t>(layer)].slot[static_cast<std::size_t>(index)] = static_cast<int32_t>(i);
    r.set_layer.push_back(layer);
    r.set_index.push_back(index);
  }
  r.layers[static_cast<std::size_t>(options.attention_gqa_ordinal)].point =
      place(options.attention_gqa_ordinal, options.attention_query_head);
  *r.read = 0;
  *out = std::move(r);
  return {};
}

std::string record(Armed &readout, const Geometry &g, int32_t attn_ordinal, const Batch &batch,
                   const __nv_bfloat16 *q, const sparse::KvSource *source, const sparse::PromptRows *prompt,
                   const Selection &selection, ninfer::DeviceArena &scratch, cudaStream_t stream) {
  if (attn_ordinal < 0 || static_cast<std::size_t>(attn_ordinal) >= readout.layers.size()) return {};
  Layer &layer = readout.layers[static_cast<std::size_t>(attn_ordinal)];
  if (layer.heads.empty() || batch.lanes != 1 || batch.verify != nullptr || batch.prompt_slot < 0 ||
      static_cast<int64_t>(batch.max_visible) - 1 != readout.query) {
    return {};
  }
  // Keys past the history are not keys attention read (the 27B's rule): unread.
  if (readout.key_begin + readout.key_count > batch.max_visible) return {};
  if (g.q_heads != readout.q_heads || g.kv_heads != kKvHeads || g.head_dim != kHeadDim ||
      g.selection_width() != readout.width) {
    return "the attention readout: attention layer " + std::to_string(attn_ordinal) +
           "'s geometry is not the one the readout was armed for";
  }
  const int32_t rows = batch.rows();
  ScoreArgs a{};
  a.q = q + static_cast<int64_t>(rows - 1) * g.q_heads * kHeadDim;
  a.group = g.q_heads / kKvHeads;
  a.first = batch.max_visible - rows;
  a.at = batch.max_visible - 1;
  a.key_begin = static_cast<int32_t>(readout.key_begin);
  a.key_end = static_cast<int32_t>(readout.key_begin + readout.key_count);
  a.dense = selection.dense ? 1 : 0;
  a.width = readout.width;
  a.list = selection.tokens + static_cast<int64_t>(rows - 1) * readout.width;
  a.count = selection.counts + (rows - 1);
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
    return {};  // keys read by list index: a one-token chunk past the threshold, unread
  }
  a.heads = static_cast<int32_t>(layer.heads.size());
  for (int32_t m = 0; m < a.heads; ++m) {
    a.head[m] = layer.heads[static_cast<std::size_t>(m)];
    a.uses_kv[a.head[m] / a.group] = 1;
  }
  const std::size_t bytes = block_bytes(readout.width, a.heads);
  // The block's room beside the layer's own: a scratch without it leaves the readout unread, and the
  // prefill goes on in the room it was planned in.
  if (scratch.capacity() - scratch.used() < bytes + kArenaAlignment) return {};
  auto scope = scratch.scope();
  auto *block = static_cast<uint8_t *>(scratch.alloc_bytes(bytes, kArenaAlignment).data);
  a.count_out = reinterpret_cast<int32_t *>(block);
  a.positions = reinterpret_cast<int32_t *>(block + kHeader);
  a.scores = reinterpret_cast<float *>(block + kHeader + positions_bytes(readout.width));
  const auto blocks = static_cast<unsigned>((readout.width + kWarpsPerBlock - 1) / kWarpsPerBlock);
  readout_kernel<<<blocks, kWarpsPerBlock * 32, 0, stream>>>(a);
  cudaError_t err = cudaGetLastError();
  // To the page-locked staging, on the stream: the scope's room is the next op's only after the copy.
  if (err == cudaSuccess) {
    err = cudaMemcpyAsync(readout.staging + static_cast<std::size_t>(attn_ordinal) * readout.stride, block, bytes,
                          cudaMemcpyDeviceToHost, stream);
  }
  if (err != cudaSuccess) {
    return "the attention readout: attention layer " + std::to_string(attn_ordinal) + ": " + cudaGetErrorString(err);
  }
  layer.seen = true;
  return {};
}

void finish(Armed &r) {
  const float none = -std::numeric_limits<float>::infinity();
  const auto span = static_cast<std::size_t>(r.key_count);
  bool read = true;
  for (const Layer &layer : r.layers) read = read && (layer.heads.empty() || layer.seen);
  if (!read) return;
  // A layer's block in the staging: its count, its keys' positions (ascending), its heads' scores.
  struct Block {
    int32_t count = 0;
    const int32_t *positions = nullptr;
    const float *scores = nullptr;
  };
  std::vector<Block> blocks(r.layers.size());
  for (std::size_t l = 0; l < r.layers.size(); ++l) {
    if (r.layers[l].heads.empty()) continue;
    const uint8_t *at = r.staging + l * r.stride;
    std::memcpy(&blocks[l].count, at, sizeof(int32_t));
    blocks[l].count = std::min(blocks[l].count, r.width);
    blocks[l].positions = reinterpret_cast<const int32_t *>(at + kHeader);
    blocks[l].scores = reinterpret_cast<const float *>(at + kHeader + positions_bytes(r.width));
  }
  // Head `index` of layer `l`'s scores over the span into `row` (`-inf` where its row read no key): how many
  // keys of the span it read.
  const auto place = [&](std::size_t l, int32_t index, float *row) {
    std::fill(row, row + span, none);
    const Block &b = blocks[l];
    const float *scores = b.scores + static_cast<std::size_t>(index) * r.width;
    int32_t placed = 0;
    for (int32_t j = 0; j < b.count; ++j) {
      const int64_t k = b.positions[j] - r.key_begin;
      if (k >= 0 && k < r.key_count) {
        row[k] = scores[j];
        ++placed;
      }
    }
    return placed;
  };
  // A pointing head whose row read no key of the span has no softmax over it: a failed question, unread.
  for (std::size_t l = 0; l < r.layers.size(); ++l) {
    if (r.layers[l].point >= 0 && place(l, r.layers[l].point, r.scores) == 0) return;
  }
  for (uint32_t i = 0; i < r.set_count; ++i) {
    const auto l = static_cast<std::size_t>(r.set_layer[i]);
    const int32_t index = r.set_index[i];
    const Block &b = blocks[l];
    const float *scores = b.scores + static_cast<std::size_t>(index) * r.width;
    if (r.set_rows != nullptr) place(l, index, r.set_rows + static_cast<std::size_t>(i) * span);
    // The peak over the span's read keys less the excluded ones, the larger index on a tie (the 27B's
    // packed argmax); a head with none read cannot peak, and the readout is unread.
    int64_t best = -1;
    float best_score = none;
    for (int32_t j = 0; j < b.count; ++j) {
      const int64_t k = b.positions[j] - r.key_begin;
      if (k < 0 || k >= r.key_count) continue;
      if (std::binary_search(r.excluded.begin(), r.excluded.end(), static_cast<int32_t>(k))) continue;
      if (best < 0 || scores[j] >= best_score) {
        best = k;
        best_score = scores[j];
      }
    }
    if (best < 0 || !std::isfinite(best_score)) return;
    r.set_argmax[i] = static_cast<int32_t>(best);
    r.set_peak[i] = best_score;
    if (r.set_neighbours == nullptr) continue;
    // Left, right, up, down in the row-major grid: NaN off it, `-inf` for a key the row did not read.
    const int64_t cols = r.grid_cols, col = best % cols, grid_row = best / cols;
    const int64_t grid_rows = (r.key_count + cols - 1) / cols;
    const int64_t around[4] = {col > 0 ? best - 1 : -1, col + 1 < cols ? best + 1 : -1, grid_row > 0 ? best - cols : -1,
                               grid_row + 1 < grid_rows ? best + cols : -1};
    for (int n = 0; n < 4; ++n) {
      float value = std::numeric_limits<float>::quiet_NaN();
      if (around[n] >= 0 && around[n] < r.key_count) {
        const int32_t position = static_cast<int32_t>(r.key_begin + around[n]);
        const int32_t *end = b.positions + b.count;
        const int32_t *found = std::lower_bound(b.positions, end, position);
        value = found != end && *found == position ? scores[found - b.positions] : none;
      }
      r.set_neighbours[4 * static_cast<std::size_t>(i) + n] = value;
    }
  }
  *r.read = 1;
}

}  // namespace ignis::flash_next::readout
