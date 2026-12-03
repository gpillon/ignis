// ignis kernel leaf - GitHub #688 (spec #684): the attention of a round at a load's extended shape
// (kernel/src/round_shape.h), 9..16 columns a lane at 1..4 lanes -- an ADAPTED op (ADR 0051 tier
// 2), leaf-internal: its chunk loop is restated from the vendored wrapper, ours otherwise
// (kernel/src/extended_attention.cu names its upstream, as kernel/NOTICE does).
//
// Such a round's columns are past the vendored small-T tile (8 columns over hq-e8-2b, 6 over BF16),
// so its attention runs in chunks of the tile, each chunk appending its own columns' K and V and
// attending from its first column of the lane's, the next chunk reading what the one before
// appended: the vendored chunked small-T route. One loop runs the chunks for every such call
// (`attend`), on one of two routes:
//   - kOurs, ignis's warp-specialized route over hq-e8-2b (kernel/src/hq_decode_attention.h
//     `attend_chunk`), wherever the load takes that route for its base rounds (an RTX 50 or RTX
//     PRO card's hq-e8-2b load, `ignis_model_hq_decode_attention`), unless the measurement switch
//     IGNIS_EXTENDED_ATTENTION=vendored names the other;
//   - kVendored, the vendored chunk itself (`ninfer::ops::detail::gqa_attention_small_t_launch`)
//     everywhere else: another card, a BF16 load, and under the switch.
// The two write the same bytes, output and KV append (kernel/tests/test_hq_verify_chunked_exact.cu,
// which also holds this loop on the vendored chunks to the vendored wrapper's own chunked route,
// `ninfer::ops::gqa_attention`, at 2..4 lanes). A round of a load without an extended shape, and a
// base round, never comes here: its attention is the call it was on main, on every KV format.
//
// GitHub #778: on ignis's route the call runs both chunks in one pass by default (kOursOnePass,
// kernel/src/hq_decode_attention.h `attend_one_pass`): the append of every column, one launch that
// decodes each K/V tile once for both chunks, then the two chunks' reducers, with the chunk loop's
// partials, output and cache bytes (the same test). The measurement switch IGNIS_EXTENDED_ONE_PASS=0
// names the chunk loop on ignis's route (kOurs); it acts on ignis's route alone, and the vendored
// chunks are the vendored chunks whatever it says.
#pragma once

#include "ignis_gqa_workspace.h"
#include "process_environment.h"
#include "round_layout.h"

#include "core/arena.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"
#include "ninfer/ops/gqa_attention.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ignis::extended_attention {

// Whether a batch round's attention runs in chunks of the small-T tile (`small_t_tile` columns):
// an extended round's, whose `lane_columns` are past the tile. No other round's: a base round and
// every round of a load without an extended shape is the vendored wrapper's or, over hq-e8-2b on an
// RTX 50 or RTX PRO card, ignis's route in one pass, whatever its lanes and its KV format.
inline bool in_chunks(bool extended_round, std::int32_t lane_columns, std::int32_t small_t_tile) {
  return extended_round && lane_columns > small_t_tile;
}

// The route of the call: the vendored chunks, ignis's route one chunk at a time, or (GitHub #778)
// ignis's route in one pass.
enum class Route : std::uint8_t { kVendored, kOurs, kOursOnePass };

// The route an extended round's call takes: ignis's where the load takes ignis's route for its base
// rounds (`load_takes_ours`, kernel/src/model_internal.h `hq_decode_attention_ours`), the call is one
// the route serves in chunks (`route_serves`, `ignis::hq_decode_attention::serves_chunked`) and
// IGNIS_EXTENDED_ATTENTION (`named`) does not name `vendored`; the vendored chunks otherwise. On
// ignis's route, GitHub #778, in one pass where `one_pass` (IGNIS_EXTENDED_ONE_PASS not `0`, the
// binary holding the one pass's kernels for the device, `ignis::hq_decode_attention::one_pass_here`,
// and the call one the one pass serves, `serves_one_pass`), else one chunk at a time.
inline Route route_of(bool load_takes_ours, RouteSwitch named, bool route_serves, bool one_pass) {
  if (!load_takes_ours || named == RouteSwitch::Vendored || !route_serves) {
    return Route::kVendored;
  }
  return one_pass ? Route::kOursOnePass : Route::kOurs;
}

// IGNIS_EXTENDED_ATTENTION, read at each decode graph capture (kernel/src/decode_graph.cu): unset (or
// empty) or `ours`, the extended round's chunks on ignis's route where the load takes it; `vendored`,
// on the vendored chunks. Throws std::invalid_argument, naming the variable, on any other value.
inline RouteSwitch read_switch() { return route_switch("IGNIS_EXTENDED_ATTENTION"); }

// GitHub #778: IGNIS_EXTENDED_ONE_PASS (ADR 0093's measurement kind), read at each decode graph
// capture of a load with an extended shape (kernel/src/decode_graph.cu): unset (or empty) or `1`,
// the measured-better path, ignis's route in one pass; `0`, the chunk loop on ignis's route, the
// comparison a measurement of it needs. Throws std::invalid_argument, naming the variable, on any
// other value.
inline bool read_one_pass_switch() {
  return named_switch("IGNIS_EXTENDED_ONE_PASS", true, {{"0", false}, {"1", true}});
}

// GitHub #778: the workspace a call `in_chunks` admits takes on `route` (the bytes `attend` bumps),
// `lanes` lanes of `width` columns over a cache of `cache_dtype` at `envelope`: one chunk's
// partials at a time on the chunk loop, the vendored query asked at one chunk's widths at one lane
// (the resolver would send one lane to its prompt route) and at the call's lanes and width past it;
// both chunks' partials and the band at once in one pass (ignis_gqa_workspace.h).
std::size_t workspace_bytes(Route route, ninfer::DType cache_dtype, ninfer::ops::GqaExecutionEnvelope envelope,
                            std::int32_t lanes, std::int32_t width);

// GitHub #778: the attention workspace a load's extended rounds take at most, for the decode
// graph's scratch reservation (ADR 0030; kernel/src/model.cu): the extended shape of `width`
// columns, uniform at 1..`extended_lanes` lanes and, where the load holds mixed rounds (`mixed`),
// each mix of round_layout::kMixTable that fits `extended_lanes` extended lanes and the load's
// `lanes`, whose two groups' workspaces sit side by side (kernel/src/gqa_layer.cu), the extended
// group's beside the base group's of 8 columns. Each call on the larger of the routes it may take,
// since the switches are read at each capture, after the load reserved: over hq-e8-2b at the 27B's
// heads the one pass, which holds more than one chunk; the vendored chunks elsewhere.
std::size_t reserved_bytes(ninfer::DType cache_dtype, ninfer::ops::GqaExecutionEnvelope envelope,
                           std::int32_t extended_lanes, std::int32_t lanes, std::int32_t width, bool mixed);

// The chunk loop, for a call `in_chunks` admits: q [256, Hq, W, B], k and v [256, Hkv, W, B], gate
// and out as q, positions I32 [W, B], valid columns empty or I32 [B], table rows I32 [B]. Per chunk
// of the tile, in order from column 0: a workspace scope, the chunk's split capacity
// (`gqa_attention_split_capacity`) and its three partial tensors, BF16 [256, Hq, C, S * B] and FP32
// [Hq, C, S * B] twice, then the chunk on `route` at its first column. Every chunk's launches are
// programmatic dependents of the launch before them, so a chunk's attention reads what the chunk
// before it appended. GitHub #778: on kOursOnePass, one workspace scope instead, the one pass's
// workspace at the call's split capacity (ignis_gqa_workspace.h), then the one pass. The workspace
// is `workspace_bytes(route, ...)` (kernel/src/gqa_layer.cu). Throws on a call the route refuses;
// enqueues on `stream` and does not synchronize.
void attend(Route route, const ninfer::Tensor &q, const ninfer::Tensor &k, const ninfer::Tensor &v,
            const ninfer::Tensor &positions, const ninfer::Tensor &valid_columns,
            const ninfer::Tensor &kv_table_rows, const ninfer::Tensor &gate, float scale,
            const ninfer::PagedKVBatchLayerView &cache, ninfer::ops::GqaExecutionEnvelope envelope,
            ninfer::WorkspaceArena &workspace, ninfer::Tensor &out, cudaStream_t stream);

} // namespace ignis::extended_attention
