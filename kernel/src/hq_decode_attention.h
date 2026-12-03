// ignis kernel leaf: the 27B's decode and verify rounds read hq-e8-2b on ignis's warp-specialized
// attention route (kernel/src/hq_verify_ws.cuh) -- OURS (spec #570, GitHub #572), leaf-internal.
//
// The route takes the vendored small-T call's place in the batch body's attention
// (`run_gqa_layer_batch`, kernel/src/gqa_layer.cu: every decode round and every verify round,
// captured or eager); the vendored call stays every other call's: the eager per-chunk layer, the
// prefill, the BF16 format, Flash-Next. It is chosen once per load, by card:
//   - compute capability major 12 (Blackwell) takes it, unless the measurement switch
//     IGNIS_HQ_DECODE_ATTENTION=vendored names today's route;
//   - every other card keeps today's route whatever the switch says: the route was built and
//     measured for Blackwell alone (its 86,896 bytes of static shared memory per block, its
//     mbarrier ring);
//   - and only where this binary holds the route's sm_120a image for the device (a build whose
//     list has no entry for it, or a 12.x card such as sm_121 that the 120a code does not run on,
//     keeps today's route: nothing launches a kernel the device has no image of).
// The load reports the route (`ignis_model_hq_decode_attention`, kernel/include/ignis_model.h).
//
// What the route writes is the vendored route's, byte for byte (kernel/tests/test_hq_verify_exact.cu),
// from the vendored call's arguments, its split capacity, its workspace and its partial layout, and
// the vendored reducer runs after it unchanged; so the VRAM plan and a round's node count are the
// vendored route's too.
//
// GitHub #688 (spec #684): a round at a load's extended shape, 9..16 columns a lane, past the
// small-T tile, takes the route one chunk of the tile at a time (`attend_chunk`), in the chunk loop
// of kernel/src/extended_attention.h; the vendored chunked small-T route is its oracle, byte for
// byte (kernel/tests/test_hq_verify_chunked_exact.cu).
//
// GitHub #778: or both chunks at once (`attend_one_pass`): the append of all the call's columns
// first, then one launch that decodes each K/V tile once for both chunks
// (kernel/src/hq_verify_onepass.cuh), then each chunk's reducer as the chunk loop runs it. Its
// partials, output and cache bytes are the chunk loop's, byte for byte (the same test).
#pragma once

#include "ignis_gqa_workspace.h"
#include "process_environment.h"

#include "core/arena.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"
#include "ninfer/ops/gqa_attention.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ignis::hq_decode_attention {

// What the measurement switch IGNIS_HQ_DECODE_ATTENTION names at a load, in the one parse the
// leaf's route switches share (kernel/src/process_environment.h):
//   - Unset (or empty): the card decides;
//   - Ours, `ours`: the card's own default where the route runs; it never takes the route
//     anywhere else;
//   - Vendored, `vendored`: today's route, the vendored kernel's hq small-T route, on any card.
using Switch = ignis::RouteSwitch;

// The switch in the process environment (kernel/src/process_environment.h), read once per load.
// Throws std::invalid_argument, naming the variable, on any value but `ours` and `vendored`.
Switch switch_for_load();

// The cards the route runs on: compute capability major 12.
constexpr bool runs_on(int compute_capability_major) {
  return compute_capability_major == 12;
}

// The one rule (true: the route): an hq-e8-2b load, on a card it runs on, with its image in the
// binary for the device, and the switch not naming today's route.
constexpr bool takes_ours(Switch named, bool hq_kv, int compute_capability_major, bool image_here) {
  return named != Switch::Vendored && hq_kv && runs_on(compute_capability_major) && image_here;
}

// Whether this binary holds the route's kernel image for the current device
// (kernel/src/hq_decode_attention_ws.cu, the sm_120a set): false where the CUDA runtime finds
// none, the error it leaves consumed, and false for the stand-in a build compiles below compute
// capability 12.0. Called at load, outside any capture.
bool image_here();

// Whether a call is one the route serves: the 27B's 24 query heads over an hq-e8-2b cache, on the
// vendored small-T route (1..8 columns a lane), which is every call of the batch body but an
// extended round's (`serves_chunked`).
bool serves(std::int32_t q_heads, std::int32_t width, std::int32_t batch, ninfer::DType cache_dtype,
            ninfer::ops::GqaExecutionEnvelope envelope);

// GitHub #688: whether the route serves a call of `width` columns a lane in chunks of the small-T
// tile: the 27B's 24 query heads over an hq-e8-2b cache, past the tile and within two of it (9..16
// columns a lane, a second chunk of 1..8), which is every call of an extended round.
bool serves_chunked(std::int32_t q_heads, std::int32_t width, ninfer::DType cache_dtype);

// `ninfer::ops::gqa_attention`'s small-T route over a call `serves` admits, with its arguments:
// the partials on the route, then the vendored reducer, each a programmatic dependent of the
// launch before it. Throws std::invalid_argument on a call `serves` refuses or a tensor of the
// wrong shape; enqueues on `stream` and does not synchronize.
void attend(const ninfer::Tensor &q, const ninfer::Tensor &k, const ninfer::Tensor &v,
            const ninfer::Tensor &positions, const ninfer::Tensor &valid_columns,
            const ninfer::Tensor &kv_table_rows, const ninfer::Tensor &gate, float scale,
            const ninfer::PagedKVBatchLayerView &cache, ninfer::ops::GqaExecutionEnvelope envelope,
            ninfer::WorkspaceArena &workspace, ninfer::Tensor &out, cudaStream_t stream);

// GitHub #688: one chunk of a call `serves_chunked` admits, the vendored chunked small-T route's
// chunk with its arguments (`ninfer::ops::detail::gqa_attention_small_t_launch`): the `count`
// columns from `column_begin` of every lane, each appending its own K/V, attended on the route into
// the chunk's partials (`acc`, `m`, `l`: BF16 [256, 24, count, S * B] and FP32 [24, count, S * B],
// S the chunk's split capacity), then the vendored reducer at the chunk's offset in `out`, each a
// programmatic dependent of the launch before it. Throws std::invalid_argument on a call
// `serves_chunked` refuses, a chunk outside the call or a tensor of the wrong shape; enqueues on
// `stream` and does not synchronize.
void attend_chunk(const ninfer::Tensor &q, const ninfer::Tensor &k, const ninfer::Tensor &v,
                  const ninfer::Tensor &positions, const ninfer::Tensor &valid_columns,
                  const ninfer::Tensor &kv_table_rows, const ninfer::Tensor &gate, float scale,
                  const ninfer::PagedKVBatchLayerView &cache, ninfer::ops::GqaExecutionEnvelope envelope,
                  std::int32_t column_begin, std::int32_t count, ninfer::Tensor &acc, ninfer::Tensor &m,
                  ninfer::Tensor &l, ninfer::Tensor &out, cudaStream_t stream);

// The route's partial kernel's arguments, the vendored hq route's
// (kernel/vendor/src/ops/launcher/gqa_attention_decode_hq_routes.cuh), in their order.
struct PartialLaunch {
  dim3 grid;  // (KV heads, split capacity, lanes)
  const __nv_bfloat16 *q = nullptr;
  const __nv_bfloat16 *k = nullptr;  // the round's new rows, appended by the owning split
  const __nv_bfloat16 *v = nullptr;
  const std::int32_t *positions = nullptr;
  std::uint8_t *codes_k = nullptr;
  std::uint8_t *codes_v = nullptr;
  std::uint8_t *meta_k = nullptr;
  std::uint8_t *meta_v = nullptr;
  __nv_bfloat16 *residual_k = nullptr;
  __nv_bfloat16 *residual_v = nullptr;
  std::uint32_t *ring_valid = nullptr;
  const std::int32_t *block_tables = nullptr;
  const std::int32_t *valid_columns = nullptr;
  const std::int32_t *table_rows = nullptr;
  std::int32_t table_stride = 0;
  std::int32_t tokens = 0;
  std::int32_t full_width = 0;
  std::int32_t column_begin = 0;
  std::int32_t logical_capacity = 0;
  float scale = 0.0f;
  __nv_bfloat16 *partial_acc = nullptr;
  float *partial_m = nullptr;
  float *partial_l = nullptr;
};

// Launches the route's partial kernel (kernel/src/hq_decode_attention_ws.cu) as a programmatic
// dependent of the launch before it. Throws std::runtime_error on a launch error.
void launch_partials(const PartialLaunch &launch, cudaStream_t stream);

// GitHub #778: whether the route serves a call in one pass: a call `serves_chunked` admits whose two
// chunks share their split capacity at `envelope` (over hq-e8-2b they always do).
bool serves_one_pass(std::int32_t q_heads, std::int32_t width, ninfer::DType cache_dtype,
                     ninfer::ops::GqaExecutionEnvelope envelope);

// GitHub #778: whether this binary holds the one pass's two kernels for the current device
// (kernel/src/hq_decode_onepass_ws.cu, the sm_120a set), the one-pass kernel at the 80 registers a
// thread its register split is built on (kernel/src/hq_verify_onepass.cuh, kHqOnePassLaunchRegs):
// false where the CUDA runtime finds no image, the error consumed, or where the image holds another
// count, which would leave the consumers' setmaxnreg waiting for registers that never come. Loads
// both images. Called at load, outside any capture, where the load takes the route.
bool one_pass_here();

// GitHub #778: a call `serves_one_pass` admits in one pass, with the chunk loop's arguments and the
// one pass's workspace (ignis_gqa_workspace.h `ignis_gqa_one_pass_workspace`, at the call's width,
// lanes and split capacity): the append of every column's K/V, then both chunks' partials on the
// route (`partials`), then each chunk's vendored reducer at its offset in `out`, each launch a
// programmatic dependent of the one before it. The partials, `out` and the cache bytes are the
// chunk loop's (`attend_chunk` per chunk), byte for byte. Lanes whose valid columns are
// consecutive positions, as every verify round's are (the masked tail repeating the last valid
// one). Throws std::invalid_argument on a call `serves_one_pass` refuses or a tensor of the wrong
// shape; enqueues on `stream` and does not synchronize.
void attend_one_pass(const ninfer::Tensor &q, const ninfer::Tensor &k, const ninfer::Tensor &v,
                     const ninfer::Tensor &positions, const ninfer::Tensor &valid_columns,
                     const ninfer::Tensor &kv_table_rows, const ninfer::Tensor &gate, float scale,
                     const ninfer::PagedKVBatchLayerView &cache, ninfer::ops::GqaExecutionEnvelope envelope,
                     const IgnisOnePassWorkspace &partials, ninfer::Tensor &out, cudaStream_t stream);

// GitHub #778: the one pass's kernels' arguments (kernel/src/hq_verify_onepass.cuh), passed by
// value: the chunk loop's for the call as a whole, its band and both chunks' partials.
struct OnePassLaunch {
  dim3 grid;  // the one-pass kernel's: (KV heads, split capacity, lanes)
  const __nv_bfloat16 *q = nullptr;
  const __nv_bfloat16 *k = nullptr;  // the round's new rows, [256, 4, W, B]
  const __nv_bfloat16 *v = nullptr;
  const std::int32_t *positions = nullptr;
  std::uint8_t *codes_k = nullptr;
  std::uint8_t *codes_v = nullptr;
  std::uint8_t *meta_k = nullptr;
  std::uint8_t *meta_v = nullptr;
  __nv_bfloat16 *residual_k = nullptr;
  __nv_bfloat16 *residual_v = nullptr;
  std::uint32_t *ring_valid = nullptr;
  const std::int32_t *block_tables = nullptr;
  const std::int32_t *valid_columns = nullptr;
  const std::int32_t *table_rows = nullptr;
  std::int32_t table_stride = 0;
  std::int32_t full_width = 0;  // the call's columns a lane, 9..16
  std::int32_t logical_capacity = 0;
  float scale = 0.0f;
  __nv_bfloat16 *band_rows = nullptr;   // [lanes][role][KV head][8 columns][256]
  std::uint32_t *band_valid = nullptr;  // [lanes]: bit j, the ring bit of chunk 1's column j's slot
  __nv_bfloat16 *partial_acc[2] = {nullptr, nullptr};
  float *partial_m[2] = {nullptr, nullptr};
  float *partial_l[2] = {nullptr, nullptr};
};

// GitHub #778: launches the append kernel (grid (2 * KV heads, lanes)), then the one-pass kernel
// (`launch.grid`) (kernel/src/hq_decode_onepass_ws.cu), each a programmatic dependent of the launch
// before it. Throws std::runtime_error on a launch error.
void launch_one_pass(const OnePassLaunch &launch, cudaStream_t stream);

} // namespace ignis::hq_decode_attention
