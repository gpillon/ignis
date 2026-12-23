// ignis kernel leaf -- Qwen4-35B-A3B's attention readout (GitHub #1020, spec #1017; ADR 0038, ADR 0041).
//
// The 27B's readout (kernel/src/attention_readout.h) in this program, on the same ABI fields
// (`ignis_prefill_options`'s attention readout, its head set, its neighbours and its rows): at a prefill
// span's last position, the pointing head's `q . k / 16` over a span of keys, and for a head set each
// head's peak over the span (less the excluded keys), its score there and the four around it in the
// image grid -- or each head's whole row over a text span.
//
// The scores are the attention's: the query row as `prepare` left it, each key as the attention read it
// for that row (the BF16 pages; under hq-e8-2b the prompt route's rows by its rule for the row), in the
// test tap's arithmetic (attention_tap.cu), so a readout equals the tap's `read` reading bit for bit.
// Past dense_threshold() visible keys (2,051) a row reads only the keys its indexer lists: a key it did
// not list carries no mass -- `-inf` in the pointing head's row and in a set's rows, never a peak, and as
// a neighbour `-inf`, which the seam reads as absent (ignis_runtime's AttentionRead::into_scores) -- and
// the readout scores only the keys the row read, at most selection_width() of them, never the span:
// no second pass over it. Below the threshold the row reads every key, and every key of the span is
// scored.
//
// The device work is one launch and one copy per armed attention layer, after its attention, while the
// keys are where it read them: the row's read keys' positions and scores, into a block of the layer's
// own scratch scope, copied to the load's page-locked staging (FlashNextModel::readout_staging). The
// host places them in the caller's buffers after the chunk's synchronize. A prefill that names no
// readout carries none (Batch::readout null): it allocates nothing and launches nothing new, and its
// chunks run as they ran. The readout's own chunk runs eagerly (its copy is the host's), and leaves the
// load's prompt chunk graphs on.

#pragma once

#include "flash_next_internal.h"
#include "qsa_sparse.h"

#include "ignis_step.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ignis::flash_next::readout {

// The armed heads of one attention layer, in the order the host names them, and where each one's
// results go: `point` the pointing head's index among them (or -1), `slot[i]` head i's place in the set
// (or -1 for a pointing head outside it).
struct Layer {
  std::vector<int32_t> heads;
  std::vector<int32_t> slot;
  int32_t point = -1;
  bool seen = false;  // the query row was scored, from the keys its attention read
};

// One span's readout, armed from its prefill's options (arm) and carried by its last chunk's Batch.
struct Armed {
  int64_t query = -1;  // the cache position read: the span's last
  int64_t key_begin = 0;
  int64_t key_count = 0;
  int32_t q_heads = 0;
  int32_t width = 0;  // the most keys a row reads (Geometry::selection_width)
  std::vector<Layer> layers;  // [attention layer]
  // The page-locked staging: a block of `stride` bytes per attention layer, the layer's count, its keys'
  // positions and its heads' scores as record() copies them.
  uint8_t *staging = nullptr;
  std::size_t stride = 0;
  // Where the host's results go (the options' buffers).
  float *scores = nullptr;          // [key_count]
  int32_t *read = nullptr;          // 1 read, 0 not
  uint32_t set_count = 0;
  int32_t *set_argmax = nullptr;    // [set_count]
  float *set_peak = nullptr;        // [set_count]
  float *set_neighbours = nullptr;  // [4 * set_count], or null with rows
  float *set_rows = nullptr;        // [set_count * key_count], or null
  uint32_t grid_cols = 0;
  std::vector<int32_t> excluded;    // span-relative
  // Each head of the set's attention layer and its index there, in the set's order.
  std::vector<int32_t> set_layer;
  std::vector<int32_t> set_index;
};

// The page-locked staging a load keeps for its readouts, its bytes: a block per attention layer.
std::size_t staging_bytes(const Geometry &g, int32_t attention_layers);

// Whether `options` names a readout (the 27B's test: a layer and a score buffer).
bool names_readout(const ignis_prefill_options &options);

// Arm the readout `options` names for a span whose last position is `query`, on a load of
// `attention_layers` attention layers and `max_context` tokens: what the host can never mean -- a model
// with no readout (Flash-Next), a layer or head the model does not have, a head named twice, a set
// without its peak and neighbour buffers or grid, rows past IGNIS_ATTENTION_MAX_ROW_HEADS heads, more
// than 32 excluded keys (ignis_step.h's bound) or one outside the span, a span past the context -- is
// refused by name, before any device work. Sets `*options.out_attention_read` to 0. The caller gives
// `out->staging` the load's block before the span runs.
std::string arm(const Geometry &g, int32_t attention_layers, uint64_t max_context, const ignis_prefill_options &options,
                int64_t query, Armed *out);

// After the attention of attention layer `attn_ordinal` in the chunk that holds the query (its last row):
// `q` the call's query rows (BF16 [rows][q_heads][256]) and where the attention read every key --
// `source` (the pages, or rows by position) or, on a Qwen4-35B-A3B prompt call under hq-e8-2b, `prompt`
// (sparse::PromptRows) -- with the call's `selection`. Scores the row's read keys of the span for the
// layer's armed heads and copies them to the staging; a layer not armed, a call that is not the query's,
// a span that reaches past the query (keys past the history, which no attention read), keys read by list
// index (a one-token chunk past the threshold), or a scratch without the block's room leaves the layer
// unseen, and the readout unread. An error only for a launch or a copy that fails.
std::string record(Armed &readout, const Geometry &g, int32_t attn_ordinal, const Batch &batch,
                   const __nv_bfloat16 *q, const sparse::KvSource *source, const sparse::PromptRows *prompt,
                   const Selection &selection, ninfer::DeviceArena &scratch, cudaStream_t stream);

// After the query's chunk synchronized: the results into the options' buffers, and `*read` 1 when every
// armed layer was seen, the pointing head's row read a key of the span, and every head of the set peaked on
// a key of the span its row read.
void finish(Armed &readout);

}  // namespace ignis::flash_next::readout
