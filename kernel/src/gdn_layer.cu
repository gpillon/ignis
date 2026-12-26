// ignis kernel leaf - P1-22 (GitHub #58): one GDN layer in the program
// (ADR 0009, ADR 0010). The layer's full attention + MLP tail, composed from
// the vendored ops (ninfer::ops) on top of the sequence's GDN state (the conv
// taps and the fp32 recurrent slot, GitHub #55) and the layer's per-layer
// weights (GitHub #53). The program layer is ours (the reference's program is
// not vendored); this dispatches to the reference's ops in the reference's
// text-context order:
//
//   input RMSNorm -> fused GDN input projection + causal conv (rolling taps
//   on the sequence's conv state) -> GDN gating projection + gating ->
//   per-head fp32 recurrence on the sequence's GDN slot -> gated RMSNorm with
//   z -> output projection + residual -> MLP tail.
//
// Verified against the P1-20 f64 layer reference (crates/artifact
// f64_reference.rs, evaluate_layer on the GDN layer). The layer's GDN state
// (conv taps + recurrent slot) is drawn from the sequence's slot and carries
// across the `num_tokens` tokens; releasing and re-allocating the sequence
// resets it (a fresh slot reads zero, ignis_seq.h).

#include "ignis_gdn_layer.h"

#include "ignis_seq_internal.h"
#include "gdn_conv_split.h"
#include "gdn_gating_home.h"
#include "gdn_prefill.h"
#include "layer_internal.h"
#include "model_internal.h"
#include "prefill_swiglu.h"
#include "trellis_body.h"

// GitHub #339: the verify body's trellis arm convolves the projection it
// wrote into the conv record with the vendored record kernel, the same one the
// NVFP4 arm's batched schedule runs (kernel/src/gdn_input_proj.cu).
#include "ops/gdn_input_proj/gdn_projected_conv.h"

#include "ninfer/ops/causal_conv1d_silu.h"
#include "ninfer/ops/gated_delta_net.h"
#include "ninfer/ops/gated_rmsnorm.h"
#include "ninfer/ops/gdn_gating_proj.h"
#include "ninfer/ops/gdn_input_proj.h"
#include "ninfer/ops/linear_add.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ninfer/ops/rmsnorm.h"

#include "ignis_step.h"

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <string>

namespace {

// The last error message on this thread (ignis_gdn_layer_last_error) -- a
// separate channel from the model / step / seq ABIs (each ABI surface owns
// its own, model.cu / step.cu / seq.cu's convention).
thread_local std::string g_last_error;

// GitHub #507: the test-only switch back to the pre-#507 prefill body, and
// the count of the layout copies the prefill body has enqueued
// (kernel/src/layer_internal.h).
std::atomic<bool> g_layout_copies{false};
std::atomic<std::uint64_t> g_layout_copies_enqueued{0};

void set_error(std::string message) {
  g_last_error = std::move(message);
}

// A non-owning BF16/FP32 view of a loaded dense GDN weight's device payload
// (the small per-layer GDN weights cross the ops as plain Tensors: the input
// and post attention norms, the gdn gated-norm weight, the conv weight, and
// the fp32 A_log / dt_bias gating constants).
ninfer::Tensor weight_tensor(const ninfer::Weight &w, ninfer::DType dtype,
                             std::initializer_list<std::int32_t> shape) {
  return ninfer::Tensor(const_cast<void *>(w.qdata), dtype, shape);
}

// GitHub #339: the three linears every GDN body runs after its recurrence --
// the output projection's residual add and the MLP tail -- on the body the
// load bound: the vendored ops under the call's mode policy, or the trellis
// op, which has no policy to resolve (`mode` is the NVFP4 arm's alone).
void output_and_mlp(ignis_model &model, const GdnLayerWeights &w, const ninfer::Tensor &gated,
                    ninfer::Tensor &residual, ninfer::Tensor &post, ninfer::Tensor &fused,
                    ninfer::DeviceArena &arena, LinearPolicyMode mode, std::int32_t T, cudaStream_t stream) {
  const auto hidden = static_cast<std::int32_t>(model.hidden);
  const ninfer::Tensor post_norm =
      weight_tensor(w.post_attention_norm, ninfer::DType::BF16, {hidden, 1, 1, 1});
  if (model.is_trellis_body) {
    ignis::trellis_body::output_and_mlp(model, w.trellis.tail, gated, post_norm, residual, post, fused, stream);
    return;
  }
  // P2-03 (GitHub #85): the output projection's residual add under the
  // call's mode policy (AllowA4 on the NVFP4 output parent, or A16Only
  // under the override).
  ninfer::ops::linear_add(gated, w.output, residual, ignis_policy_for(w.output.qtype, mode), arena, stream);
  ninfer::ops::rmsnorm(residual, post_norm, model.rms_norm_eps, /*unit_offset=*/true, post, stream);
  // P2-03 (GitHub #85): the MLP tail under the call's mode policy too
  // (AllowA4 on the NVFP4 gate_up/down parents under the engine default,
  // or A16 under the override). The width-aware `linear_swiglu`
  // counterpart of the policy helper (kernel/src/layer_internal.h):
  // under the override the A16 route is forced where it is registered
  // (T<=16) and the op's only runnable route above its A16 cap (the pre-
  // #85 behavior); under the engine default AllowA4 at every width, the
  // vendored dispatch's own decision per its token thresholds, GitHub
  // #85's acceptance. GitHub #651: under the load's route, the fused op at
  // the W4A4 TMA widths (kernel/src/prefill_swiglu.h); GitHub #653: its
  // NVFP4 epilogue where the down product runs on the W4A4 TMA route.
  ignis::prefill_swiglu::mlp(model.prefill_swiglu, post, w.mlp_gate_up,
                             ignis_linear_swiglu_policy_for(w.mlp_gate_up.qtype, mode, T), w.mlp_down,
                             ignis_policy_for(w.mlp_down.qtype, mode), fused, residual, arena, stream);
}

// GitHub #339: the GDN input projection -- the conv input's q | k | v
// channels into `qkv` and the output gate into `z` -- on the body the load
// bound. The trellis body's `in_proj_qkv` rows are the conv input's channels
// in the served plane's order, so the conv and the split after it are the
// same.
void input_projection(ignis_model &model, const GdnLayerWeights &w, const ninfer::Tensor &h, ninfer::Tensor &qkv,
                      ninfer::Tensor &z, ninfer::DeviceArena &arena, LinearPolicyMode mode, cudaStream_t stream) {
  if (model.is_trellis_body) {
    ignis::trellis_body::gdn_projection(model, w.trellis.in_proj_qkv, w.trellis.in_proj_z, h, qkv.data,
                                        static_cast<uint32_t>(qkv.ne[0]), z.data, static_cast<uint32_t>(z.ne[0]),
                                        stream);
    return;
  }
  ninfer::ops::gdn_input_proj(h, w.query_key_value_z, qkv, z, ignis_policy_for(w.query_key_value_z.qtype, mode),
                              arena, stream);
}

// The layer's input RMSNorm of `in` into `h`, then the input projection
// above. GitHub #511: on the dense prefill the norm writes the projection's
// INT8 input as it writes `h` (kernel/src/trellis_body.h, fused_producers),
// so the projection quantizes nothing of its own.
void norm_and_input_projection(ignis_model &model, const GdnLayerWeights &w, const ninfer::Tensor &in,
                               const ninfer::Tensor &input_norm, ninfer::Tensor &h, ninfer::Tensor &qkv,
                               ninfer::Tensor &z, ninfer::DeviceArena &arena, LinearPolicyMode mode,
                               cudaStream_t stream) {
  if (model.is_trellis_body && ignis::trellis_body::fused_producers(model, in.ne[1])) {
    ignis::trellis_body::norm_gdn_projection(model, in, input_norm, h, w.trellis.in_proj_qkv, w.trellis.in_proj_z,
                                             qkv.data, static_cast<uint32_t>(qkv.ne[0]), z.data,
                                             static_cast<uint32_t>(z.ne[0]), stream);
    return;
  }
  ninfer::ops::rmsnorm(in, input_norm, model.rms_norm_eps, /*unit_offset=*/true, h, stream);
  input_projection(model, w, h, qkv, z, arena, mode, stream);
}

// Runs one GDN layer for `num_tokens` sequential tokens of one sequence
// (GitHub #58). `slot` is the sequence's state-pool slot (conv taps + fp32
// recurrent state); `layer` is the *model's* zero-based layer index (0..63,
// used for `model->layers[layer]`'s weights); `gdn_layer` is this GDN
// layer's position among GDN layers only (0..47, used for the state pool,
// which is sized/addressed by GDN layer count, GitHub #55) -- the same
// absolute-vs-relative split `ignis_gqa_layer_step`'s `gqa_layer` already
// makes for its own (16-count) pool addressing. `in_residual` /
// `out_residual` are device BF16 `[hidden, num_tokens]` feature-major
// buffers (out_residual is written in place and receives the final
// residual). Returns 0 on success, -1 on error (message set via set_error).
int32_t run_gdn_layer(ignis_model *model, ignis_seq_pool *pool, int32_t slot, uint32_t layer,
                      uint32_t gdn_layer, void *in_residual, void *out_residual,
                      uint64_t num_tokens, LinearPolicyMode mode) {
  const auto hidden = static_cast<std::int32_t>(model->hidden);
  const auto T = static_cast<std::int32_t>(num_tokens);
  const auto stream = model->stream;
  const GdnLayerWeights &w = model->layers[layer].gdn;

  // The GDN geometry, derived from the sequence-state pool's spec (the pool is
  // sized by the same per-model GDN geometry the model handle's layers were
  // bound with): the value-head count and the (square) head dim, and the
  // conv-channel count (query + key + value widths).
  const auto &spec = pool->gdn_pool.spec;
  const auto value_heads = static_cast<std::int32_t>(spec.value_heads);
  const auto head_dim = static_cast<std::int32_t>(spec.key_head_dim);
  const auto conv_channels = static_cast<std::int32_t>(spec.conv_channels);
  const auto value_width = value_heads * head_dim;      // 48 * 128 = 6144
  const auto qk_width = (conv_channels - value_width) / 2;  // (10240 - 6144) / 2 = 2048
  const auto qk_heads = qk_width / head_dim;            // 2048 / 128 = 16
  // The MLP intermediate (the SwiGLU gate_up row count / 2), from the loaded
  // weight's row count.
  const auto ffn = ignis::trellis_body::mlp_width(*model, w.trellis.tail, w.mlp_gate_up);  // 34816 / 2 = 17408
  // The GDN readout scale (1 / sqrt of the (square) state dim), matching the
  // f64 reference's 1/sqrt(GDN_HEAD_DIM).
  const float readout_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

  // GitHub #507: the pre-#507 body, under the test-only switch alone.
  const bool layout_copies = g_layout_copies.load(std::memory_order_relaxed);

  ninfer::DeviceArena::Scope scope = model->scratch->scope();
  try {
    // --- per-layer intermediates (the layer's scratch for this step) ---
    ninfer::Tensor h = model->scratch->alloc(ninfer::DType::BF16, {hidden, T, 1, 1});
    ninfer::Tensor qkv = model->scratch->alloc(ninfer::DType::BF16, {conv_channels, T, 1, 1});
    ninfer::Tensor query = model->scratch->alloc(ninfer::DType::BF16, {qk_width, T, 1, 1});
    ninfer::Tensor key = model->scratch->alloc(ninfer::DType::BF16, {qk_width, T, 1, 1});
    ninfer::Tensor value = model->scratch->alloc(ninfer::DType::BF16, {value_width, T, 1, 1});
    ninfer::Tensor zbuf = model->scratch->alloc(ninfer::DType::BF16, {value_width, T, 1, 1});
    ninfer::Tensor g = model->scratch->alloc(ninfer::DType::FP32, {value_heads, T, 1, 1});
    ninfer::Tensor beta = model->scratch->alloc(ninfer::DType::FP32, {value_heads, T, 1, 1});
    ninfer::Tensor recurrent = model->scratch->alloc(ninfer::DType::BF16, {value_width, T, 1, 1});
    ninfer::Tensor gated = model->scratch->alloc(ninfer::DType::BF16, {value_width, T, 1, 1});
    ninfer::Tensor post = model->scratch->alloc(ninfer::DType::BF16, {hidden, T, 1, 1});
    ninfer::Tensor fused = model->scratch->alloc(ninfer::DType::BF16, {ffn, T, 1, 1});

    // The sequence's persistent GDN state views (conv taps + fp32 recurrent
    // slot), addressed directly by `slot` -- not the snapshot-indexed forms
    // (those spend one pool slot per processed token, sized for ReplaySSM
    // prefix-window capture, not for one sequence's in-place carry; the
    // pool here is sized by concurrency, GitHub #55). These views alias the
    // pool's persistent storage: the ops below update them in place, and a
    // released/re-allocated sequence's fresh slot reads zero (ignis_seq.h).
    ninfer::Tensor conv_state = pool->gdn_pool.conv_slot(gdn_layer, slot);
    ninfer::Tensor ssm_state = pool->gdn_pool.recurrent_slot(gdn_layer, slot);

    // The input residual viewed as the layer's [hidden, T] feature-major input.
    const ninfer::Tensor in(in_residual, ninfer::DType::BF16, {hidden, T, 1, 1});

    // --- input RMSNorm (the layer's pre-attention norm), run with the input
    // projection below (GitHub #511) ---
    const ninfer::Tensor input_norm =
        weight_tensor(w.input_norm, ninfer::DType::BF16, {hidden, 1, 1, 1});

    // --- GDN input projection (NVFP4, kernel/src/gdn_input_proj.cu) -> the
    // combined pre-conv q/k/v plane (query/key/value channel order) and z
    // (bypasses the conv) -- then the causal conv + SiLU over the combined
    // plane, in place on the sequence's rolling conv taps. The fused
    // projection+conv+split op (gdn_input_proj_conv_snapshot) has no leaf
    // implementation yet (kernel/src/gdn_input_proj.cu only wires the plain
    // projection); composing the projection and the conv here is equivalent
    // for T within the conv's dense (unmasked) domain, which every caller of
    // this step ABI uses (no mid-batch padding).
    const ninfer::Tensor conv_weight = weight_tensor(
        w.convolution, ninfer::DType::BF16, {conv_channels, kIgnisGdnConvKernel, 1, 1});
    // P2-03 (GitHub #85): the GDN input projection under the call's mode
    // policy (ADR 0016): AllowA4 on the NVFP4 query_key_value_z parent
    // (the W4A4 route is then the vendored dispatch's own decision per its
    // token thresholds) or A16Only under the override. The transient
    // workspace comes from the model's scratch (reserved at load for the
    // widest policy, P2-01, GitHub #83), so a chunk's A4 route needs
    // nothing new. GitHub #339: the trellis body's two matrices instead.
    norm_and_input_projection(*model, w, in, input_norm, h, qkv, zbuf, *model->scratch, mode, stream);
    cudaError_t err = cudaSuccess;
    if (!layout_copies) {
      // GitHub #507: the conv writes the convolved query/key/value channel
      // ranges straight into their own contiguous planes (the per-head views
      // below require contiguous storage), the vendored conv's arithmetic
      // bit for bit (kernel/src/gdn_conv_split.h).
      ignis::gdn_conv::split_conv(qkv, conv_weight, conv_state, query, key, value, stream);
    } else {
      // The pre-#507 body (test-only, kernel/src/layer_internal.h): the
      // vendored conv into one [conv_channels, T] plane, whose ranges are
      // strided sub-views, then a strided device-to-device copy per range.
      // The plan reserves that plane no more (kernel/src/model.cu), so it
      // borrows `fused`, which nothing writes before the MLP, on this stream
      // after the copies have read the plane.
      if (ffn < conv_channels) {
        throw std::invalid_argument("the pre-#507 body's conv plane is wider than the MLP's buffer");
      }
      ninfer::Tensor qkv_conv(fused.data, ninfer::DType::BF16, {conv_channels, T, 1, 1});
      ninfer::ops::causal_conv1d_silu(qkv, conv_weight, conv_state, qkv_conv, stream);
      constexpr std::size_t kElemBytes = 2;  // BF16
      auto copy_channel_range = [&](std::int32_t offset, std::int32_t width,
                                    ninfer::Tensor &dst) -> cudaError_t {
        const auto *src = static_cast<const std::uint8_t *>(qkv_conv.data) +
                          static_cast<std::size_t>(offset) * kElemBytes;
        g_layout_copies_enqueued.fetch_add(1, std::memory_order_relaxed);
        return cudaMemcpy2DAsync(dst.data, static_cast<std::size_t>(width) * kElemBytes, src,
                                 static_cast<std::size_t>(conv_channels) * kElemBytes,
                                 static_cast<std::size_t>(width) * kElemBytes,
                                 static_cast<std::size_t>(T), cudaMemcpyDeviceToDevice, stream);
      };
      err = copy_channel_range(0, qk_width, query);
      if (err == cudaSuccess) { err = copy_channel_range(qk_width, qk_width, key); }
      if (err == cudaSuccess) { err = copy_channel_range(2 * qk_width, value_width, value); }
      if (err != cudaSuccess) {
        set_error(std::string("ignis_gdn_layer_step: cudaMemcpy2DAsync(qkv split) failed: ") +
                  cudaGetErrorString(err));
        return -1;
      }
    }

    // --- GDN gating projection + gating -> g (decay) and beta (update gate) ---
    const ninfer::Tensor a_log =
        weight_tensor(w.a_log, ninfer::DType::FP32, {value_heads, 1, 1, 1});
    const ninfer::Tensor dt_bias =
        weight_tensor(w.dt_bias, ninfer::DType::FP32, {value_heads, 1, 1, 1});
    ninfer::ops::gdn_gating_proj(h, w.a_b_projection, a_log, dt_bias, *model->scratch, g, beta,
                                 stream);

    // --- P2-04 (GitHub #86): the distinct-state recurrence entry point.
    // The sequence's own slot is supplied as BOTH the input and the output
    // state: the op runs the vendored chunked tensor-core kernels
    // (prepare_wy_wu, state_passing, output) over whole 64-token chunks and
    // the recurrent kernel over the tail, then publishes the post-T state
    // into exactly the pool slot it read (the spec's "the state after a
    // chunk is unchanged" contract). With the two state arguments aliased to
    // one storage the launches are the same kernel instantiations the
    // in-place overload resolves to (its T>1 form delegates to this exact
    // call; its T=1 form is this call's tail with both state pointers
    // aliased), so decode's T=1 path is numerically unchanged. The chunked
    // workspace comes from the load-time reservation (P2-01, GitHub #83),
    // sized by the vendored capacity query at the configured chunk width --
    // no allocation on the prefill path.
    // The recurrence's output (the per-token readout) is the
    // `[128, value_heads, T]` view of the `recurrent` buffer (the op writes
    // it in place, so it must be an lvalue, not a temporary view).
    ninfer::Tensor recurrent_out = recurrent.view({head_dim, value_heads, T, 1});
    if (model->gdn_prefill_ours && T >= ignis::gdn_prefill::kMinTokens) {
      // GitHub #514: our full-rate kernels (kernel/src/gdn_prefill.h), the
      // load's route (every card's unless IGNIS_GDN_PREFILL=vendored names
      // the other), the same contract: the slot in, the slot out. The load reserved its
      // workspace at the chunk in place of the vendored op's
      // (kernel/src/model.cu's gdn_layer_scratch_bytes), so this is still no
      // allocation beyond the plan on the prefill path.
      const std::size_t ws_bytes = ignis::gdn_prefill::workspace_bytes(qk_heads, value_heads, T);
      const ninfer::DeviceSpan ws = model->scratch->alloc_bytes(ws_bytes);
      ignis::gdn_prefill::chunked(query.view({head_dim, qk_heads, T, 1}), key.view({head_dim, qk_heads, T, 1}),
                                  value.view({head_dim, value_heads, T, 1}), g, beta, readout_scale, ssm_state,
                                  ssm_state, recurrent_out, ws.data, ws.bytes, stream);
    } else {
      ninfer::ops::gated_delta_net(
          query.view({head_dim, qk_heads, T, 1}), key.view({head_dim, qk_heads, T, 1}),
          value.view({head_dim, value_heads, T, 1}), g, beta, readout_scale, /*normalize_qk=*/true,
          *model->scratch, ssm_state, ssm_state, recurrent_out, stream);
    }

    // --- gated RMSNorm with z (per-head norm * SiLU(z)) ---
    const ninfer::Tensor gdn_norm =
        weight_tensor(w.norm, ninfer::DType::BF16, {head_dim, 1, 1, 1});
    ninfer::Tensor gated_out = gated.view({head_dim, value_heads, T, 1});
    ninfer::ops::gated_rmsnorm(recurrent_out, gdn_norm, zbuf.view({head_dim, value_heads, T, 1}),
                               model->rms_norm_eps, gated_out, stream);

    // --- output projection + residual (the layer's attention residual add; the
    // layer-4 BF16 output arm, exercised by the test). `residual_view` is not
    // const: the linear_adds update the residual in place. GitHub #507: in
    // the in-place form (`in_residual == out_residual`, the chunk loop's) the
    // input is that residual already -- the input RMSNorm above was its only
    // other reader -- so only distinct buffers copy it.
    ninfer::Tensor residual_view(out_residual, ninfer::DType::BF16, {hidden, T, 1, 1});
    if (out_residual != in_residual) {
      g_layout_copies_enqueued.fetch_add(1, std::memory_order_relaxed);
      err = cudaMemcpyAsync(out_residual, in_residual, static_cast<std::size_t>(hidden) * T * 2,
                            cudaMemcpyDeviceToDevice, stream);
      if (err != cudaSuccess) {
        set_error(std::string("ignis_gdn_layer_step: cudaMemcpyAsync(residual) failed: ") +
                  cudaGetErrorString(err));
        return -1;
      }
    }
    // The output projection's residual add, then the MLP tail: post-attention
    // norm -> SwiGLU (gate_up + SiLU-mul) -> down + residual.
    output_and_mlp(*model, w, gated, residual_view, post, fused, *model->scratch, mode, T, stream);

    // No stream synchronization here (P2-01, GitHub #83): the layer body
    // only enqueues work, so a later chunk loop can run every layer as one
    // pipelined unit. `ignis_gdn_layer_step` below synchronizes once the
    // layer body returns, keeping this function's own callers' contract
    // (its GPU tests) unchanged.
    return 0;
  } catch (const std::exception &e) {
    set_error(std::string("ignis_gdn_layer_step: ") + e.what());
    return -1;
  }
}

// GitHub #681 (kernel/src/gdn_gating_home.h): a decode or verify round's
// GDN layer forks its gating onto the branch once `h` is written, where the
// latest capture put it there, and leaves `beside` empty on the chain.
void fork_gating(ignis_model &model, const ignis::gdn_gating::Gating &gating, cudaStream_t stream,
                 std::optional<ignis::gdn_gating::Beside> &beside) {
  if (model.gdn_gating_home == ignis::gdn_gating::Home::Branch) {
    beside.emplace(model.gdn_gating_branch, stream, gating, *model.decode_graph_scratch);
  }
}

// ... and has its gates on the round's stream before the recurrence: the
// branch joined, or the vendored op run there on the chain.
void gates_before_recurrence(ignis_model &model, const ignis::gdn_gating::Gating &gating, cudaStream_t stream,
                             std::optional<ignis::gdn_gating::Beside> &beside) {
  if (beside.has_value()) {
    beside->join();
  } else {
    ninfer::ops::gdn_gating_proj(gating.h, gating.ab, gating.a_log, gating.dt_bias, *model.decode_graph_scratch,
                                 gating.g, gating.beta, stream);
  }
}

// GitHub #111: the graph-safe counterpart of `run_gdn_layer` for a
// whole decode round -- `width` lanes at one token each, traversed once as a
// [.., width] batch rather than `width` times at batch 1.
// `causal_conv1d_silu_snapshot` / `gated_delta_net_snapshot` replace the
// direct `conv_slot`/`recurrent_slot` calls: both read the pool slot to
// update for row b from `model->decode_graph_slots[b]` (device memory, this
// round's real value at replay time) instead of a host `slot` int baked at
// capture time, and both write back to that same slot in place
// (`snapshot_base_slots == initial_state_slots`), which is what keeps the
// lanes' conv taps and recurrent states isolated inside one call.
// `ssm_states` / `conv_states` span the whole pool (every slot, fixed
// address) rather than one sequence's own view -- see layer_internal.h's
// declaration and ADR 0019.
//
// GitHub #677, #680: `in_residual == out_residual` is the copy-free form the
// decode traversal asks for (kernel/src/decode_graph.cu): the layer adds into
// its input in place; at one column the recurrence reads q, k and v as views
// of the conv plane, and past one column the conv writes them as planes of
// their own (kernel/src/gdn_conv_split.h `split_conv_slots`). The bytes are
// the copying round's either way.
//
// GitHub #681: the gating runs where the latest capture put it
// (kernel/src/gdn_gating_home.h): on the round's stream after the conv (the
// chain), or on a branch forked after the input RMSNorm and joined before the
// recurrence. Its gates are the same bytes in both.
int32_t run_gdn_layer_graph(ignis_model *model, ignis_seq_pool *pool, uint32_t layer,
                            uint32_t width, void *in_residual, void *out_residual,
                            uint32_t gdn_layer, LinearPolicyMode mode) {
  // A decode round is exactly one token per lane: the batch's rows are the
  // lanes, so the activation buffers below carry `T` == `width` columns and
  // every snapshot op sees W=1 per row.
  const auto T = static_cast<std::int32_t>(width);
  const auto hidden = static_cast<std::int32_t>(model->hidden);
  const auto stream = model->stream;
  const GdnLayerWeights &w = model->layers[layer].gdn;

  const auto &spec = pool->gdn_pool.spec;
  const auto value_heads = static_cast<std::int32_t>(spec.value_heads);
  const auto head_dim = static_cast<std::int32_t>(spec.key_head_dim);
  const auto conv_channels = static_cast<std::int32_t>(spec.conv_channels);
  const auto value_width = value_heads * head_dim;
  const auto qk_width = (conv_channels - value_width) / 2;
  const auto qk_heads = qk_width / head_dim;
  const auto ffn = ignis::trellis_body::mlp_width(*model, w.trellis.tail, w.mlp_gate_up);
  const auto slot_count = pool->gdn_pool.slot_count();
  const float readout_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

  ninfer::DeviceArena::Scope scope = model->decode_graph_scratch->scope();
  try {
    ninfer::Tensor h = model->decode_graph_scratch->alloc(ninfer::DType::BF16, {hidden, T, 1, 1});
    ninfer::Tensor qkv = model->decode_graph_scratch->alloc(ninfer::DType::BF16, {conv_channels, T, 1, 1});
    ninfer::Tensor qkv_conv = model->decode_graph_scratch->alloc(ninfer::DType::BF16, {conv_channels, T, 1, 1});
    ninfer::Tensor query = model->decode_graph_scratch->alloc(ninfer::DType::BF16, {qk_width, T, 1, 1});
    ninfer::Tensor key = model->decode_graph_scratch->alloc(ninfer::DType::BF16, {qk_width, T, 1, 1});
    ninfer::Tensor value = model->decode_graph_scratch->alloc(ninfer::DType::BF16, {value_width, T, 1, 1});
    ninfer::Tensor zbuf = model->decode_graph_scratch->alloc(ninfer::DType::BF16, {value_width, T, 1, 1});
    ninfer::Tensor g = model->decode_graph_scratch->alloc(ninfer::DType::FP32, {value_heads, T, 1, 1});
    ninfer::Tensor beta = model->decode_graph_scratch->alloc(ninfer::DType::FP32, {value_heads, T, 1, 1});
    ninfer::Tensor recurrent = model->decode_graph_scratch->alloc(ninfer::DType::BF16, {value_width, T, 1, 1});
    ninfer::Tensor gated = model->decode_graph_scratch->alloc(ninfer::DType::BF16, {value_width, T, 1, 1});
    ninfer::Tensor post = model->decode_graph_scratch->alloc(ninfer::DType::BF16, {hidden, T, 1, 1});
    ninfer::Tensor fused = model->decode_graph_scratch->alloc(ninfer::DType::BF16, {ffn, T, 1, 1});

    // The whole-pool state planes (every slot, fixed address) -- slot 0's
    // view supplies the base pointer; the pool's own per-slot stride
    // (identical to what `conv_slot`/`recurrent_slot` step by) gives the
    // rest of the shape.
    const ninfer::Tensor conv_states(pool->gdn_pool.conv_slot(gdn_layer, 0).data,
                                     ninfer::DType::BF16,
                                     {conv_channels, kIgnisGdnConvStateWidth, slot_count, 1});
    ninfer::Tensor ssm_states(pool->gdn_pool.recurrent_slot(gdn_layer, 0).data, ninfer::DType::FP32,
                              {head_dim, head_dim, value_heads, slot_count});
    // This round's physical pool slot per lane, contiguous I32 [width]: both
    // snapshot ops' `initial_state_slots` and `snapshot_base_slots`. The
    // slots are distinct physical slots, so the ops' requirement that the
    // rows' [base, base+W) reservations be disjoint holds by construction.
    const ninfer::Tensor lane_slots(model->decode_graph_slots->p, ninfer::DType::I32,
                                    {T, 1, 1, 1});

    const ninfer::Tensor in(in_residual, ninfer::DType::BF16, {hidden, T, 1, 1});

    const ninfer::Tensor input_norm =
        weight_tensor(w.input_norm, ninfer::DType::BF16, {hidden, 1, 1, 1});
    ninfer::ops::rmsnorm(in, input_norm, model->rms_norm_eps, /*unit_offset=*/true, h, stream);

    // GitHub #681: the branch forks here, once `h` is written; the gating
    // reads nothing else the round writes.
    const ninfer::Tensor a_log =
        weight_tensor(w.a_log, ninfer::DType::FP32, {value_heads, 1, 1, 1});
    const ninfer::Tensor dt_bias =
        weight_tensor(w.dt_bias, ninfer::DType::FP32, {value_heads, 1, 1, 1});
    const ignis::gdn_gating::Gating gating{h, w.a_b_projection, a_log, dt_bias, g, beta};
    std::optional<ignis::gdn_gating::Beside> beside;
    fork_gating(*model, gating, stream, beside);

    const ninfer::Tensor conv_weight = weight_tensor(
        w.convolution, ninfer::DType::BF16, {conv_channels, kIgnisGdnConvKernel, 1, 1});
    input_projection(*model, w, h, qkv, zbuf, *model->decode_graph_scratch, mode, stream);
    // In-place snapshot form: each row's real physical slot (read from
    // `lane_slots` at replay time) is both the window that row reads and the
    // window it writes back. `x`/`out` are [C,W,B] with W=1, which is the
    // [conv_channels, width] buffer above viewed one column per lane.
    ninfer::Tensor conv_states_mut = conv_states;
    // GitHub #677, #680: the copy-free form past one column, where the conv
    // plane holds q, k and v interleaved by lane, has the conv write the three
    // planes the recurrence reads, from and into the same slots, the bytes the
    // vendored conv and the copies below would leave.
    const bool copy_free = in_residual == out_residual;
    const bool split = copy_free && T > 1;
    if (split) {
      ignis::gdn_conv::split_conv_slots(qkv, conv_weight, conv_states_mut, lane_slots, query, key, value, stream);
    } else {
      ninfer::Tensor qkv_rows = qkv.view({conv_channels, 1, T, 1});
      ninfer::Tensor qkv_conv_rows = qkv_conv.view({conv_channels, 1, T, 1});
      ninfer::ops::causal_conv1d_silu_snapshot(qkv_rows, conv_weight, conv_states_mut,
                                               /*valid_columns=*/ninfer::Tensor{}, lane_slots,
                                               lane_slots, qkv_conv_rows, stream);
    }

    constexpr std::size_t kElemBytes = 2;
    auto copy_channel_range = [&](std::int32_t offset, std::int32_t width,
                                  ninfer::Tensor &dst) -> cudaError_t {
      const auto *src = static_cast<const std::uint8_t *>(qkv_conv.data) +
                        static_cast<std::size_t>(offset) * kElemBytes;
      return cudaMemcpy2DAsync(dst.data, static_cast<std::size_t>(width) * kElemBytes, src,
                               static_cast<std::size_t>(conv_channels) * kElemBytes,
                               static_cast<std::size_t>(width) * kElemBytes,
                               static_cast<std::size_t>(T), cudaMemcpyDeviceToDevice, stream);
    };
    // GitHub #677: in the copy-free form at one column the conv plane's q, k
    // and v channel ranges are contiguous already, so the recurrence reads
    // them in place: the bytes the copies would move. Past one column the
    // split conv above wrote them.
    cudaError_t err = cudaSuccess;
    if (copy_free && T == 1) {
      auto *conv = static_cast<std::uint8_t *>(qkv_conv.data);
      query = ninfer::Tensor(conv, ninfer::DType::BF16, {qk_width, T, 1, 1});
      key = ninfer::Tensor(conv + static_cast<std::size_t>(qk_width) * kElemBytes, ninfer::DType::BF16,
                           {qk_width, T, 1, 1});
      value = ninfer::Tensor(conv + static_cast<std::size_t>(2 * qk_width) * kElemBytes, ninfer::DType::BF16,
                             {value_width, T, 1, 1});
    } else if (!split) {
      err = copy_channel_range(0, qk_width, query);
      if (err == cudaSuccess) { err = copy_channel_range(qk_width, qk_width, key); }
      if (err == cudaSuccess) { err = copy_channel_range(2 * qk_width, value_width, value); }
    }
    if (err != cudaSuccess) {
      set_error(std::string("ignis_gdn_layer_graph: cudaMemcpy2DAsync(qkv split) failed: ") +
                cudaGetErrorString(err));
      return -1;
    }

    gates_before_recurrence(*model, gating, stream, beside);

    // The snapshot form's [.., W, B] layout with W=1: one token per lane,
    // `width` lanes -- the same contiguous buffers the projections above
    // wrote, re-viewed with the batch on the last axis.
    ninfer::Tensor recurrent_out = recurrent.view({head_dim, value_heads, 1, T});
    ninfer::ops::gated_delta_net_snapshot(
        query.view({head_dim, qk_heads, 1, T}), key.view({head_dim, qk_heads, 1, T}),
        value.view({head_dim, value_heads, 1, T}), g.view({value_heads, 1, T, 1}),
        beta.view({value_heads, 1, T, 1}), readout_scale, /*normalize_qk=*/true, ssm_states,
        /*valid_columns=*/ninfer::Tensor{}, lane_slots, lane_slots, recurrent_out, stream);

    const ninfer::Tensor gdn_norm =
        weight_tensor(w.norm, ninfer::DType::BF16, {head_dim, 1, 1, 1});
    ninfer::Tensor gated_out = gated.view({head_dim, value_heads, 1, T});
    ninfer::ops::gated_rmsnorm(recurrent_out, gdn_norm, zbuf.view({head_dim, value_heads, 1, T}),
                               model->rms_norm_eps, gated_out, stream);

    ninfer::Tensor residual_view(out_residual, ninfer::DType::BF16, {hidden, T, 1, 1});
    // GitHub #677: in the copy-free form the input is the residual already
    // (the input RMSNorm above was its only other reader), so only distinct
    // buffers copy it.
    if (!copy_free) {
      err = cudaMemcpyAsync(out_residual, in_residual, static_cast<std::size_t>(hidden) * T * 2,
                            cudaMemcpyDeviceToDevice, stream);
      if (err != cudaSuccess) {
        set_error(std::string("ignis_gdn_layer_graph: cudaMemcpyAsync(residual) failed: ") +
                  cudaGetErrorString(err));
        return -1;
      }
    }
    output_and_mlp(*model, w, gated, residual_view, post, fused, *model->decode_graph_scratch, mode, T,
                   stream);
    return 0;
  } catch (const std::exception &e) {
    set_error(std::string("ignis_gdn_layer_graph: ") + e.what());
    return -1;
  }
}

// P5-04 (GitHub #153): the verify round's GDN body -- `width` lanes at the
// load's `k+1` verify columns each, in *record* mode. Nothing here advances
// a lane's state: the vendored `gdn_input_proj_conv_record` projects and
// convolves each lane's columns from its own conv taps (read through
// `decode_graph_slots`, never written) and writes the represented conv input
// to the layer's ReplaySSM conv record; `gated_delta_net_replay_record`
// evaluates the recurrence from each lane's recurrent slot (read, never
// written) and records key, value and {g, beta} per valid column. The fold
// after accept (`ignis_program_decode`, kernel/src/step.cu) replays each
// lane's committed prefix of those records into its slot -- so a rejected
// draft's transition is recorded and then never folded, which is the whole
// rollback. Invalid (padded) columns get zero output and no record, per the
// ops' own contracts. Every address is the pool's, the model's or the verify
// substrate's, so the body is graph-safe like `run_gdn_layer_graph`.
// GitHub #686: the substrate is the round's shape, `verify`.
//
// GitHub #713: `mixed`, a mixed round's layout (kernel/src/round_layout.h), `verify` then its base
// shape: its columns are its groups', projected once, and each group's conv record and recurrence
// run on its lanes into its own shape's records (below); null for a uniform round.
int32_t run_gdn_layer_record(ignis_model *model, ignis_seq_pool *pool, const IgnisVerifyRound &verify,
                             uint32_t layer, uint32_t width, void *in_residual, void *out_residual,
                             uint32_t gdn_layer, LinearPolicyMode mode,
                             const ignis::round_layout::Layout *mixed = nullptr) {
  const auto W = static_cast<std::int32_t>(verify.window + 1);
  const auto batch = static_cast<std::int32_t>(width);
  const std::int32_t T = mixed != nullptr ? static_cast<std::int32_t>(mixed->columns()) : W * batch;
  const auto hidden = static_cast<std::int32_t>(model->hidden);
  const auto stream = model->stream;
  const GdnLayerWeights &w = model->layers[layer].gdn;

  const auto &spec = pool->gdn_pool.spec;
  const auto value_heads = static_cast<std::int32_t>(spec.value_heads);
  const auto head_dim = static_cast<std::int32_t>(spec.key_head_dim);
  const auto conv_channels = static_cast<std::int32_t>(spec.conv_channels);
  const auto value_width = value_heads * head_dim;
  const auto qk_width = (conv_channels - value_width) / 2;
  const auto qk_heads = qk_width / head_dim;
  const auto ffn = ignis::trellis_body::mlp_width(*model, w.trellis.tail, w.mlp_gate_up);
  const auto slot_count = pool->gdn_pool.slot_count();
  const float readout_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

  ninfer::DeviceArena::Scope scope = model->decode_graph_scratch->scope();
  try {
    ninfer::Tensor h = model->decode_graph_scratch->alloc(ninfer::DType::BF16, {hidden, T, 1, 1});
    ninfer::Tensor query = model->decode_graph_scratch->alloc(ninfer::DType::BF16, {qk_width, T, 1, 1});
    ninfer::Tensor key = model->decode_graph_scratch->alloc(ninfer::DType::BF16, {qk_width, T, 1, 1});
    ninfer::Tensor value = model->decode_graph_scratch->alloc(ninfer::DType::BF16, {value_width, T, 1, 1});
    ninfer::Tensor zbuf = model->decode_graph_scratch->alloc(ninfer::DType::BF16, {value_width, T, 1, 1});
    ninfer::Tensor g = model->decode_graph_scratch->alloc(ninfer::DType::FP32, {value_heads, T, 1, 1});
    ninfer::Tensor beta = model->decode_graph_scratch->alloc(ninfer::DType::FP32, {value_heads, T, 1, 1});
    ninfer::Tensor recurrent = model->decode_graph_scratch->alloc(ninfer::DType::BF16, {value_width, T, 1, 1});
    ninfer::Tensor gated = model->decode_graph_scratch->alloc(ninfer::DType::BF16, {value_width, T, 1, 1});
    ninfer::Tensor post = model->decode_graph_scratch->alloc(ninfer::DType::BF16, {hidden, T, 1, 1});
    ninfer::Tensor fused = model->decode_graph_scratch->alloc(ninfer::DType::BF16, {ffn, T, 1, 1});

    // The whole-pool state planes, read-only here (see the graph body above
    // for the shapes), the round's lane slots and its per-lane valid
    // extents.
    const ninfer::Tensor conv_states(pool->gdn_pool.conv_slot(gdn_layer, 0).data,
                                     ninfer::DType::BF16,
                                     {conv_channels, kIgnisGdnConvStateWidth, slot_count, 1});
    const ninfer::Tensor ssm_states(pool->gdn_pool.recurrent_slot(gdn_layer, 0).data,
                                    ninfer::DType::FP32, {head_dim, head_dim, value_heads, slot_count});
    const ninfer::Tensor lane_slots(model->decode_graph_slots->p, ninfer::DType::I32,
                                    {batch, 1, 1, 1});
    const ninfer::Tensor valid_columns(verify.valid_columns->p, ninfer::DType::I32,
                                       {batch, 1, 1, 1});
    // This layer's record planes, rows 0..batch-1 = lanes 0..batch-1 (GitHub #713: a mixed
    // round's groups take theirs below).
    ninfer::GdnReplayRecordLayer records =
        mixed != nullptr ? ninfer::GdnReplayRecordLayer{}
                         : verify.records.layer(static_cast<std::int32_t>(gdn_layer), batch);

    const ninfer::Tensor in(in_residual, ninfer::DType::BF16, {hidden, T, 1, 1});
    const ninfer::Tensor input_norm =
        weight_tensor(w.input_norm, ninfer::DType::BF16, {hidden, 1, 1, 1});
    ninfer::ops::rmsnorm(in, input_norm, model->rms_norm_eps, /*unit_offset=*/true, h, stream);

    // GitHub #681 (kernel/src/gdn_gating_home.h): on the branch, the gating
    // forks once `h` is written and joins before the recurrence; on the
    // chain it runs on the round's stream after the record's conv.
    const ninfer::Tensor a_log =
        weight_tensor(w.a_log, ninfer::DType::FP32, {value_heads, 1, 1, 1});
    const ninfer::Tensor dt_bias =
        weight_tensor(w.dt_bias, ninfer::DType::FP32, {value_heads, 1, 1, 1});
    const ignis::gdn_gating::Gating gating{h, w.a_b_projection, a_log, dt_bias, g, beta};
    std::optional<ignis::gdn_gating::Beside> beside;
    fork_gating(*model, gating, stream, beside);
    // GitHub #339, #720: on the trellis body, the layer's input projection with the trellis op, the
    // conv input into `conv_rows` (a record's flat `[C, columns]` rows) and z beside it.
    const auto trellis_projection = [&](void *conv_rows) {
      ignis::trellis_body::linear(*model, w.trellis.in_proj_qkv, h, conv_rows, static_cast<uint32_t>(conv_channels),
                                  IGNIS_TRELLIS_STORE, stream);
      ignis::trellis_body::linear(*model, w.trellis.in_proj_z, h, zbuf.data, static_cast<uint32_t>(value_width),
                                  IGNIS_TRELLIS_STORE, stream);
    };

    // GitHub #713: a mixed round projects its columns once, into the layer's conv records as one flat
    // [C, T] matrix from its first row -- both groups' records lay the layer's rows over the round's
    // columns there (kernel/src/round_layout.h `records_hold`) -- as a uniform round of two lanes or
    // more does into its own, then each group convolves and records its lanes from their rows of
    // its shape's records: the extended group's from row 0 of the extended shape's, the base
    // group's from row 2w of the mixed base records, the base group on the branch beside the other.
    if (mixed != nullptr) {
      const ninfer::Tensor conv_weight_flat = weight_tensor(
          w.convolution, ninfer::DType::BF16, {conv_channels, kIgnisGdnConvKernel, 1, 1});
      const auto group_records = [&](const ignis::round_layout::Group &group) {
        const ninfer::GdnReplayRecords &all =
            group.extended ? model->extended_shape->records : model->mixed_base_records;
        const auto rows = static_cast<std::int32_t>(group.lanes);
        const std::int32_t outer = static_cast<std::int32_t>(gdn_layer) * all.spec.record_capacity +
                                   static_cast<std::int32_t>(group.first_record_row);
        return ninfer::GdnReplayRecordLayer{
            .conv = all.conv.slice(2, outer, rows).view({all.spec.conv_channels, all.spec.width, rows}),
            .key = all.key.slice(3, outer, rows),
            .value = all.value.slice(3, outer, rows),
            .gate = all.gate.slice(3, outer, rows),
        };
      };
      const ninfer::GdnReplayRecords &extended_records = model->extended_shape->records;
      ninfer::Tensor record_flat(
          extended_records.conv.slice(2, static_cast<std::int32_t>(gdn_layer) * extended_records.spec.record_capacity, 1)
              .data,
          ninfer::DType::BF16, {conv_channels, T, 1, 1});
      if (model->is_trellis_body) {
        // GitHub #720: on the trellis body, its projection into the same rows, as the uniform
        // round's trellis arm below projects into its own.
        trellis_projection(record_flat.data);
      } else {
        const ninfer::ops::LinearPolicy policy = ignis_policy_for(w.query_key_value_z.qtype, mode);
        const std::size_t projection_bytes = ninfer::ops::gdn_input_proj_workspace_capacity_bytes(
            w.query_key_value_z.qtype, w.query_key_value_z.n, w.query_key_value_z.k, policy, T, T);
        const ninfer::DeviceSpan projection_storage =
            model->decode_graph_scratch->alloc_bytes(std::max<std::size_t>(projection_bytes, 1));
        ninfer::DeviceArena projection_workspace(projection_storage);
        ninfer::ops::gdn_input_proj(h, w.query_key_value_z, record_flat, zbuf, policy, projection_workspace, stream);
      }
      // A group's columns of a flat tensor of `column_bytes` a column, as `shape`, and its rows of a
      // per-lane buffer.
      const auto at = [](const ninfer::Tensor &flat, const ignis::round_layout::Group &group, std::size_t column_bytes,
                         ninfer::DType dtype, std::initializer_list<std::int32_t> shape) {
        return ninfer::Tensor(static_cast<std::uint8_t *>(flat.data) + group.first_column * column_bytes, dtype, shape);
      };
      const auto lane_rows = [](const void *all, const ignis::round_layout::Group &group) {
        return ninfer::Tensor(const_cast<std::int32_t *>(static_cast<const std::int32_t *>(all) + group.first_lane),
                              ninfer::DType::I32, {static_cast<std::int32_t>(group.lanes), 1, 1, 1});
      };
      const std::size_t qk_bytes = static_cast<std::size_t>(qk_width) * sizeof(std::uint16_t);
      const std::size_t value_bytes = static_cast<std::size_t>(value_width) * sizeof(std::uint16_t);
      const std::size_t gate_bytes = static_cast<std::size_t>(value_heads) * sizeof(float);
      ignis_each_group(*model, *mixed, [&](const ignis::round_layout::Group &group, cudaStream_t on) {
        const auto lane_columns = static_cast<std::int32_t>(group.lane_columns());
        const auto lanes = static_cast<std::int32_t>(group.lanes);
        ninfer::Tensor query_group = at(query, group, qk_bytes, ninfer::DType::BF16, {qk_width, lane_columns, lanes, 1});
        ninfer::Tensor key_group = at(key, group, qk_bytes, ninfer::DType::BF16, {qk_width, lane_columns, lanes, 1});
        ninfer::Tensor value_group =
            at(value, group, value_bytes, ninfer::DType::BF16, {value_width, lane_columns, lanes, 1});
        ninfer::ops::detail::gdn_projected_conv_record_launch(
            group_records(group).conv, conv_weight_flat, conv_states, lane_rows(verify.valid_columns->p, group),
            lane_rows(model->decode_graph_slots->p, group), query_group, key_group, value_group, on);
      });
      gates_before_recurrence(*model, gating, stream, beside);
      ignis_each_group(*model, *mixed, [&](const ignis::round_layout::Group &group, cudaStream_t on) {
        const auto lane_columns = static_cast<std::int32_t>(group.lane_columns());
        const auto lanes = static_cast<std::int32_t>(group.lanes);
        const ninfer::GdnReplayRecordLayer group_layer = group_records(group);
        ninfer::Tensor key_record = group_layer.key;
        ninfer::Tensor value_record = group_layer.value;
        ninfer::Tensor gate_record = group_layer.gate;
        ninfer::Tensor out_group =
            at(recurrent, group, value_bytes, ninfer::DType::BF16, {head_dim, value_heads, lane_columns, lanes});
        ninfer::ops::gated_delta_net_replay_record(
            at(query, group, qk_bytes, ninfer::DType::BF16, {head_dim, qk_heads, lane_columns, lanes}),
            at(key, group, qk_bytes, ninfer::DType::BF16, {head_dim, qk_heads, lane_columns, lanes}),
            at(value, group, value_bytes, ninfer::DType::BF16, {head_dim, value_heads, lane_columns, lanes}),
            at(g, group, gate_bytes, ninfer::DType::FP32, {value_heads, lane_columns, lanes, 1}),
            at(beta, group, gate_bytes, ninfer::DType::FP32, {value_heads, lane_columns, lanes, 1}), readout_scale,
            ssm_states, lane_rows(verify.valid_columns->p, group), lane_rows(model->decode_graph_slots->p, group),
            key_record, value_record, gate_record, out_group, on);
      });
      const ninfer::Tensor gdn_norm_flat = weight_tensor(w.norm, ninfer::DType::BF16, {head_dim, 1, 1, 1});
      ninfer::Tensor gated_flat = gated.view({head_dim, value_heads, T, 1});
      ninfer::ops::gated_rmsnorm(recurrent.view({head_dim, value_heads, T, 1}), gdn_norm_flat,
                                 zbuf.view({head_dim, value_heads, T, 1}), model->rms_norm_eps, gated_flat, stream);
      ninfer::Tensor residual_flat(out_residual, ninfer::DType::BF16, {hidden, T, 1, 1});
      if (out_residual != in_residual) {
        const cudaError_t copied = cudaMemcpyAsync(out_residual, in_residual, static_cast<std::size_t>(hidden) * T * 2,
                                                   cudaMemcpyDeviceToDevice, stream);
        if (copied != cudaSuccess) {
          set_error(std::string("ignis_gdn_layer_verify: cudaMemcpyAsync(residual) failed: ") +
                    cudaGetErrorString(copied));
          return -1;
        }
      }
      output_and_mlp(*model, w, gated, residual_flat, post, fused, *model->decode_graph_scratch, mode, T, stream);
      return 0;
    }

    const ninfer::Tensor conv_weight = weight_tensor(
        w.convolution, ninfer::DType::BF16, {conv_channels, kIgnisGdnConvKernel, 1, 1});
    const ninfer::Tensor h_rows = h.view({hidden, W, batch, 1});
    ninfer::Tensor query_rows = query.view({qk_width, W, batch, 1});
    ninfer::Tensor key_rows = key.view({qk_width, W, batch, 1});
    ninfer::Tensor value_rows = value.view({value_width, W, batch, 1});
    ninfer::Tensor z_rows = zbuf.view({value_width, W, batch, 1});
    if (model->is_trellis_body) {
      // GitHub #339: the vendored record form has no trellis arm, so this is
      // its batched NVFP4 schedule with the trellis projection: the conv
      // input lands in the conv record itself (`[C, W, B]`, one flat
      // `[C, W*B]` matrix of every lane's columns) and z beside it, then the
      // shared record kernel convolves each lane's valid columns from its
      // own conv taps, without touching them.
      trellis_projection(records.conv.data);
      ninfer::ops::detail::gdn_projected_conv_record_launch(records.conv, conv_weight, conv_states, valid_columns,
                                                            lane_slots, query_rows, key_rows, value_rows, stream);
    } else {
      // The record form checks its operands against the *live workspace* it
      // is handed, so it gets a span of its own out of the arena rather than
      // the arena the activations above came from (kernel/src/gdn_input_proj.cu).
      const ninfer::ops::LinearPolicy policy = ignis_policy_for(w.query_key_value_z.qtype, mode);
      const std::size_t record_workspace_bytes =
          ninfer::ops::gdn_input_proj_conv_record_workspace_capacity_bytes(
              w.query_key_value_z.qtype, w.query_key_value_z.n, w.query_key_value_z.k, policy, batch,
              W, W);
      const ninfer::DeviceSpan record_workspace_storage =
          model->decode_graph_scratch->alloc_bytes(std::max<std::size_t>(record_workspace_bytes, 1));
      ninfer::DeviceArena record_workspace(record_workspace_storage);
      ninfer::ops::gdn_input_proj_conv_record(h_rows, w.query_key_value_z, conv_weight, conv_states,
                                              valid_columns, lane_slots, records.conv, query_rows,
                                              key_rows, value_rows, z_rows, policy, record_workspace,
                                              stream);
    }

    gates_before_recurrence(*model, gating, stream, beside);

    ninfer::Tensor recurrent_out = recurrent.view({head_dim, value_heads, W, batch});
    ninfer::ops::gated_delta_net_replay_record(
        query.view({head_dim, qk_heads, W, batch}), key.view({head_dim, qk_heads, W, batch}),
        value.view({head_dim, value_heads, W, batch}), g.view({value_heads, W, batch, 1}),
        beta.view({value_heads, W, batch, 1}), readout_scale, ssm_states, valid_columns, lane_slots,
        records.key, records.value, records.gate, recurrent_out, stream);

    const ninfer::Tensor gdn_norm =
        weight_tensor(w.norm, ninfer::DType::BF16, {head_dim, 1, 1, 1});
    ninfer::Tensor gated_out = gated.view({head_dim, value_heads, W, batch});
    ninfer::ops::gated_rmsnorm(recurrent_out, gdn_norm, zbuf.view({head_dim, value_heads, W, batch}),
                               model->rms_norm_eps, gated_out, stream);

    ninfer::Tensor residual_view(out_residual, ninfer::DType::BF16, {hidden, T, 1, 1});
    // GitHub #680: `in_residual == out_residual` is the verify traversal's
    // copy-free form (kernel/src/decode_graph.cu): the input is the residual
    // already (the input RMSNorm above was its only other reader), so only
    // distinct buffers copy it. The record form writes q, k and v apart
    // already: the residual is the round's only copy here.
    if (out_residual != in_residual) {
      cudaError_t err = cudaMemcpyAsync(out_residual, in_residual,
                                        static_cast<std::size_t>(hidden) * T * 2,
                                        cudaMemcpyDeviceToDevice, stream);
      if (err != cudaSuccess) {
        set_error(std::string("ignis_gdn_layer_verify: cudaMemcpyAsync(residual) failed: ") +
                  cudaGetErrorString(err));
        return -1;
      }
    }
    output_and_mlp(*model, w, gated, residual_view, post, fused, *model->decode_graph_scratch, mode, T,
                   stream);
    return 0;
  } catch (const std::exception &e) {
    set_error(std::string("ignis_gdn_layer_verify: ") + e.what());
    return -1;
  }
}

} // namespace

// P2-02 (GitHub #84): the validated body a chunk loop dispatches directly
// (kernel/src/layer_internal.h) -- every check `ignis_gdn_layer_step` did,
// minus the synchronization a per-chunk caller defers until its whole
// chunk's dispatches succeed. `mode` is the call's compute-policy mode
// (P2-03, GitHub #85): every NVFP4 projection in the body is dispatched
// under the policy `ignis_policy_for` resolves for it.
int32_t ignis_gdn_layer_run_body(ignis_model *model, ignis_seq_pool *pool, ignis_seq *seq,
                                 uint32_t layer, const void *in_residual, void *out_residual,
                                 uint64_t num_tokens, LinearPolicyMode mode) {
  // Errors here are prefixed `ignis_gdn_layer` (not `..._step`): this body
  // is now dispatched both by `ignis_gdn_layer_step` and directly by a
  // chunk loop (kernel/src/step.cu), so a message naming the ABI wrapper
  // would misattribute a chunked-prefill failure.
  if (model == nullptr || pool == nullptr || seq == nullptr || in_residual == nullptr ||
      out_residual == nullptr) {
    set_error("ignis_gdn_layer: null argument");
    return -1;
  }
  if (num_tokens == 0) {
    set_error("ignis_gdn_layer: num_tokens must be positive");
    return -1;
  }
  if (layer >= model->layers.size() || model->layers[layer].kind != IGNIS_LAYER_GDN) {
    set_error("ignis_gdn_layer: layer " + std::to_string(layer) + " is not a GDN layer");
    return -1;
  }
  // This GDN layer's position among GDN layers only (0..47) -- the index the
  // state pool is sized and addressed by (GitHub #55), the counterpart of
  // `ignis_gqa_relative_layer`, and the same index `seq->gdn_positions`
  // counts in (kernel/src/layer_internal.h).
  const uint32_t gdn_layer = ignis_gdn_relative_layer(layer);
  return run_gdn_layer(model, pool, seq->slot, layer, gdn_layer, const_cast<void *>(in_residual),
                       out_residual, num_tokens, mode);
}

// P2-03 (GitHub #85): `ignis_gdn_layer_step`'s synchronous contract (body +
// one stream synchronization + the deferred `gdn_positions` advance) with a
// non-default compute-policy mode -- the program's per-token route
// (kernel/src/step.cu) threads ADR 0016's `compute_policy` override through
// it. The flat C ABI entry point below is this same contract with
// `kEngineDefault`.
int32_t ignis_gdn_layer_step_mode(ignis_model *model, ignis_seq_pool *pool, ignis_seq *seq,
                                  uint32_t layer, const void *in_residual, void *out_residual,
                                  uint64_t num_tokens, LinearPolicyMode mode) {
  const int32_t rc =
      ignis_gdn_layer_run_body(model, pool, seq, layer, in_residual, out_residual, num_tokens,
                               mode);
  if (rc != 0) {
    return rc;
  }
  // P2-01 (GitHub #83): the sync moved here from the layer body so a direct
  // call through this ABI entry point (this function's own GPU tests) keeps
  // seeing a synchronous result, while a caller that dispatches the body
  // directly (the program's per-chunk loop) can pipeline every layer.
  const cudaError_t error = cudaStreamSynchronize(model->stream);
  if (error != cudaSuccess) {
    set_error(std::string("ignis_gdn_layer_step: cudaStreamSynchronize failed: ") +
              cudaGetErrorString(error));
    return -1;
  }
  // P4-06 (GitHub #124): the layer's state was updated in place by the work
  // the synchronize above just confirmed, so this counter -- which exists
  // only to say how far this layer has consumed the sequence -- advances
  // here and nowhere earlier. Without it a sequence stepped one GDN layer
  // at a time would look consistent to `ignis_seq_at_chunk_boundary` while
  // its GDN state ran ahead of its KV, which is exactly the mid-chunk
  // inconsistency a snapshot must refuse rather than capture.
  seq->gdn_positions[ignis_gdn_relative_layer(layer)] +=
      static_cast<std::uint32_t>(num_tokens);
  return 0;
}

// GitHub #111: validates and dispatches `run_gdn_layer_graph` --
// called once per GDN layer per decode round (not per lane) by
// `kernel/src/decode_graph.cu`, either while a graph is being captured or
// when the round runs eagerly at a width whose capture failed.
int32_t ignis_gdn_layer_run_body_graph(ignis_model *model, ignis_seq_pool *pool, uint32_t layer,
                                       uint32_t width, const void *in_residual, void *out_residual,
                                       LinearPolicyMode mode) {
  if (model == nullptr || pool == nullptr || in_residual == nullptr || out_residual == nullptr) {
    set_error("ignis_gdn_layer_graph: null argument");
    return -1;
  }
  if (layer >= model->layers.size() || model->layers[layer].kind != IGNIS_LAYER_GDN) {
    set_error("ignis_gdn_layer_graph: layer " + std::to_string(layer) + " is not a GDN layer");
    return -1;
  }
  // GitHub #336: the load's lanes, which every round buffer is sized for.
  if (width == 0 || width > model->decode_lanes) {
    set_error("ignis_gdn_layer_graph: width " + std::to_string(width) + " is not in 1.." +
              std::to_string(model->decode_lanes) + ", the load's decode lanes");
    return -1;
  }
  const uint32_t gdn_layer = ignis_gdn_relative_layer(layer);
  return run_gdn_layer_graph(model, pool, layer, width, const_cast<void *>(in_residual), out_residual,
                             gdn_layer, mode);
}

// P5-04 (GitHub #153): validates and dispatches `run_gdn_layer_record` --
// called once per GDN layer per verify round by
// `ignis_verify_graph_run_batch` (kernel/src/decode_graph.cu).
int32_t ignis_gdn_layer_run_body_verify(ignis_model *model, ignis_seq_pool *pool, const IgnisVerifyRound &verify,
                                        uint32_t layer, const ignis::round_layout::Layout &layout,
                                        const void *in_residual, void *out_residual, LinearPolicyMode mode) {
  const uint32_t width = layout.lanes();
  if (model == nullptr || pool == nullptr || in_residual == nullptr || out_residual == nullptr) {
    set_error("ignis_gdn_layer_verify: null argument");
    return -1;
  }
  if (layer >= model->layers.size() || model->layers[layer].kind != IGNIS_LAYER_GDN) {
    set_error("ignis_gdn_layer_verify: layer " + std::to_string(layer) + " is not a GDN layer");
    return -1;
  }
  if (width == 0 || width > model->decode_lanes) {
    set_error("ignis_gdn_layer_verify: width " + std::to_string(width) + " is not in 1.." +
              std::to_string(model->decode_lanes) + ", the load's decode lanes");
    return -1;
  }
  const uint32_t gdn_layer = ignis_gdn_relative_layer(layer);
  return run_gdn_layer_record(model, pool, verify, layer, width, const_cast<void *>(in_residual),
                              out_residual, gdn_layer, mode, layout.uniform() ? nullptr : &layout);
}

extern "C" int32_t ignis_gdn_layer_step(struct ignis_model *model, struct ignis_seq_pool *pool,
                                         struct ignis_seq *seq, uint32_t layer,
                                         const void *in_residual, void *out_residual,
                                         uint64_t num_tokens) {
  return ignis_gdn_layer_step_mode(model, pool, seq, layer, in_residual, out_residual, num_tokens,
                                   LinearPolicyMode::kEngineDefault);
}

extern "C" uint32_t ignis_gdn_prompt_route_tokens(void) {
  return static_cast<uint32_t>(ignis::gdn_prefill::kMinTokens);
}

extern "C" const char *ignis_gdn_layer_last_error(void) {
  return g_last_error.c_str();
}

// GitHub #507: the test-only hooks (kernel/src/layer_internal.h).
void ignis_gdn_layer_set_layout_copies(bool enabled) {
  g_layout_copies.store(enabled, std::memory_order_relaxed);
}

bool ignis_gdn_layer_layout_copies() {
  return g_layout_copies.load(std::memory_order_relaxed);
}

uint64_t ignis_gdn_layer_layout_copies_enqueued() {
  return g_layout_copies_enqueued.load(std::memory_order_relaxed);
}
