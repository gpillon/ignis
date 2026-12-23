// ignis kernel leaf -- the Flash-Next program's internal contract (spec
// flash-next/04, GitHub #302; ADR 0043: OURS, not vendored).
//
// The seam between the program driver (slice S1: the layer loop, the
// hyper-connection streams, the binder, the state sections and the plan) and
// the op families the other slices build:
//   S2  fn_gdn_layer, fn_qsa_attention    GDN at hidden 2560; GQA 24/2 dense,
//                                         BF16 and hq-e8-2b KV
//   S3  fn_indexer_select                 the QSA indexer and the selected
//                                         tokens sparse attention reads
//   S4  fn_ngram_add                      the n-gram embedding's device side
//   spec 02 (kern)  ignis_moe.h           router, experts, shared expert, combine
//   spec 03 (resid) ignis_residency.h     the expert slot tables (declared there,
//                                         not here: see "Expert residency" below)
// Everything below is declared here and defined by the slice named on it.
//
// One layer of the program, as transformers' Qwen4ExpTextDecoderLayer runs it
// (the oracle, ADR 0043):
//
//   if layer == ngram.layer:  fn_ngram_add(hidden)                      [S4]
//   x = hc_mix(attn_hc, hidden)                                          [S1]
//   y = layer is GDN ? fn_gdn_layer(x)                                   [S2]
//                    : fn_qsa_attention(x, fn_indexer_select(x))         [S2, S3]
//                      (fn_indexer_select on EVERY QSA call: its key state
//                       must see every token, dense or not)
//   hidden = hc_inject(attn_hc, hidden, y)                               [S1]
//   x = hc_mix(mlp_hc, hidden)                                           [S1]
//   ids = ignis_moe_router(router_L, x)                                  [kern]
//   lookahead = ignis_moe_router(router_L+1, x).logits  (none at the last) [kern]
//   ignis_residency_step(L, phase, ids, lookahead)                       [resid]
//   y = combine(ignis_moe_experts_*(x) , ignis_moe_shared_expert(x))     [kern]
//   hidden = hc_inject(mlp_hc, hidden, y)                                [S1]
//
// and after the last layer the final mixer (a mix with no inject, which is
// also the model's final norm) and the head.
//
// Conventions every entry point keeps:
// - Activations are BF16, token-major: row r of a `[rows][width]` buffer is
//   one token's features, contiguous (the 27B's feature-major `[hidden, T]`
//   buffers have the same bytes). The hyper-connection residual is
//   `[rows][streams * hidden]`, stream s at columns [s * hidden, (s+1) * hidden).
// - A call covers a Batch: `lanes` sequences of `tokens` consecutive tokens
//   each, lane-major (`rows = lanes * tokens`). Prefill: one lane, a chunk of
//   tokens, run eagerly. Decode: 1..lane_count lanes, one token each, captured
//   in a CUDA graph -- so everything that changes between rounds (positions,
//   slots, visible-token counts) is read from DEVICE memory the caller
//   refreshes before the launch, and a decode call's launches never depend on
//   a host value that changes between rounds.
// - Scratch: every temporary comes from `scratch` (a ninfer::DeviceArena the
//   load reserved, ADR 0030: nothing allocates while serving). An entry point
//   opens `auto scope = scratch.scope();` and returns everything it took
//   before it returns; its peak over any call it accepts is at most its
//   `*_scratch_bytes()`, which the plan sums. Outputs go to caller-provided
//   buffers, never to the arena.
// - Every entry point runs on `stream` and returns 0, or -1 with
//   fn_set_error() naming what failed. Nothing synchronizes the host.
// - Norm conventions (the checkpoint's): Qwen4ExpTextRMSNorm multiplies by
//   (1 + weight), grouped per `hidden`-wide stream where it spans several
//   (hc_norm, the PLE norms); the GDN gated norm multiplies by `weight` and
//   gates with sigmoid(z) (output_gate_type "sigmoid", not the 27B's SiLU).

#pragma once

#include "ignis_fp8_linear.h"
#include "ignis_model.h"
#include "ignis_moe.h"
#include "ignis_seq.h"

#include "../rope_scaling.h"
#include "core/arena.h"
#include "ninfer/ops/rope.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>

struct ignis_seq_pool;

namespace ignis::flash_next {

// ---------------------------------------------------------------------------
// Geometry: every count and shape, read once off the load's ignis_topology
// (crates/core/src/compute.rs ModelConfig::qwen38_flash_next is its source).
// A kernel may specialize on a value at compile time, but then refuses at
// load any other (as model.cu does for the GDN head dim and conv kernel).
struct Geometry {
  int32_t layers = 0;
  int32_t hidden = 0;
  int32_t vocab = 0;
  // Attention (QSA) layers.
  int32_t q_heads = 0;
  int32_t kv_heads = 0;
  int32_t head_dim = 0;
  int32_t rotary_dim = 0;
  // GDN layers.
  int32_t gdn_qk_heads = 0;
  int32_t gdn_value_heads = 0;
  int32_t gdn_head_dim = 0;
  int32_t gdn_conv_kernel = 0;
  // MoE block.
  int32_t experts = 0;
  int32_t experts_per_token = 0;
  int32_t expert_intermediate = 0;
  int32_t shared_intermediate = 0;
  // Hyper-connections.
  int32_t streams = 0;
  int32_t hc_rank = 0;
  // Indexer.
  int32_t indexer_heads = 0;
  int32_t indexer_head_dim = 0;
  int32_t indexer_kv_heads = 0;
  int32_t compress_ratio = 0;
  int32_t indexer_budget = 0;
  // N-gram embedding.
  int32_t ngram_size = 0;
  int32_t ngram_heads = 0;  // (ngram_size - 1) * heads_per_ngram
  int32_t ngram_embed_dim = 0;
  int32_t ngram_conv_kernel = 0;
  int32_t ngram_layer = 0;
  float rms_norm_eps = 0.0F;
  // GitHub #987: not the model's but the load's (ignis_model_load_options::verify_launch_from): the rows
  // from which a Qwen4-35B-A3B verify call takes its dense matrices and mixes in one launch a product
  // (heads.h's verify_launch_rows). 9, the rows past the decode route's 8, unless the load names fewer.
  int32_t verify_launch_from = 9;

  int32_t residual_width() const { return streams * hidden; }
  // The MoE ops' sizes: what they pick their compiled set from (ignis_moe.h).
  ignis_moe_geometry moe() const {
    return {static_cast<uint32_t>(hidden), static_cast<uint32_t>(experts), static_cast<uint32_t>(experts_per_token),
            static_cast<uint32_t>(expert_intermediate)};
  }
  // The most visible tokens attention reads densely; also the widest
  // selection: budget/compress blocks of compress tokens plus a tail of up to
  // compress-1 (2051 on Flash-Next).
  int32_t dense_threshold() const { return indexer_budget + compress_ratio - 1; }
  int32_t selection_width() const { return dense_threshold(); }
  // The n-gram conv's past columns: (kernel - 1) * dilation, dilation = ngram_size.
  int32_t ngram_conv_state_columns() const { return (ngram_conv_kernel - 1) * ngram_size; }
  // One table row's bytes: INT4 codes of a head_dim-wide row, then one fp16
  // scale per 32 values (flash-next-layout.md section 7.1: 90 on Flash-Next).
  int32_t ngram_head_dim() const { return ngram_embed_dim / ngram_heads; }
  int32_t ngram_row_bytes() const { return ngram_head_dim() / 2 + ngram_head_dim() / 32 * 2; }

  static Geometry from(const ignis_topology &t) {
    Geometry g;
    g.layers = static_cast<int32_t>(t.num_layers);
    g.hidden = static_cast<int32_t>(t.hidden);
    g.vocab = static_cast<int32_t>(t.vocab);
    g.q_heads = static_cast<int32_t>(t.num_q_heads);
    g.kv_heads = static_cast<int32_t>(t.num_kv_heads);
    g.head_dim = static_cast<int32_t>(t.head_dim);
    g.rotary_dim = static_cast<int32_t>(t.rotary_dim);
    g.gdn_head_dim = static_cast<int32_t>(t.gdn_head_dim);
    g.gdn_qk_heads = t.gdn_head_dim == 0 ? 0 : static_cast<int32_t>(t.gdn_state_cols / t.gdn_head_dim);
    g.gdn_value_heads = static_cast<int32_t>(t.gdn_value_heads);
    g.gdn_conv_kernel = static_cast<int32_t>(t.gdn_conv_kernel);
    g.experts = static_cast<int32_t>(t.moe.num_experts);
    g.experts_per_token = static_cast<int32_t>(t.moe.experts_per_token);
    g.expert_intermediate = static_cast<int32_t>(t.moe.expert_intermediate);
    g.shared_intermediate = static_cast<int32_t>(t.moe.shared_expert_intermediate);
    g.streams = static_cast<int32_t>(t.hyper.streams);
    g.hc_rank = static_cast<int32_t>(t.hyper.rank);
    g.indexer_heads = static_cast<int32_t>(t.indexer.heads);
    g.indexer_head_dim = static_cast<int32_t>(t.indexer.head_dim);
    g.indexer_kv_heads = static_cast<int32_t>(t.indexer.kv_heads);
    g.compress_ratio = static_cast<int32_t>(t.indexer.compress_ratio);
    g.indexer_budget = static_cast<int32_t>(t.indexer.budget);
    g.ngram_size = static_cast<int32_t>(t.ngram.ngram_size);
    g.ngram_heads = static_cast<int32_t>((t.ngram.ngram_size - 1) * t.ngram.heads_per_ngram);
    g.ngram_embed_dim = static_cast<int32_t>(t.ngram.embed_dim);
    g.ngram_conv_kernel = static_cast<int32_t>(t.ngram.conv_kernel);
    g.ngram_layer = static_cast<int32_t>(t.ngram.layer);
    g.rms_norm_eps = t.rms_norm_eps;
    return g;
  }
};

// ---------------------------------------------------------------------------
// Weights, as the binder (S1) hands them: device pointers into the artifact's
// arena, names from docs/formats/flash-next-layout.md section 6, not fused.

// How a linear weight is stored (flash-next-layout.md 6.1). FP8 is the converter's
// default; every linear also has a BF16 route, because a part whose FP8 cost
// the conversion flags is re-converted to BF16 (coordinator, 2026-10-05).
enum class WeightFormat : int32_t {
  // FP8_E4M3FN_ROW_BF16S / row-scale-v1: codes [rows][cols], padding to 256
  // bytes, BF16 scales [rows].
  Fp8RowScale = 0,
  // BF16 / contiguous-le-v1: [rows][cols].
  Bf16 = 1,
  // GitHub #881: an FP8 row-scale payload whose codes the load rewrote in place to their six-bit
  // form (ignis_f6_linear.h), its scales where they were.
  F6RowScale = 2,
};

// One linear weight, y = W x: `rows` outputs of `cols` inputs.
struct Linear {
  const void *data = nullptr;
  int32_t rows = 0;
  int32_t cols = 0;
  WeightFormat format = WeightFormat::Fp8RowScale;
  // GitHub #881, F6RowScale only: where a call past the GEMV's rows stages the form's E4M3 codes for
  // the FP8 route (the head's spare bytes, program.cu); null for the head itself, whose calls past
  // them run the form's GEMV in launches of its rows.
  void *stage = nullptr;
  // GitHub #957, F6RowScale only: the form's E4M3 codes staged once at load (an FP8 row-scale payload,
  // the rounded codes ignis_f6_to_fp8 writes) in bytes no weight reads, a six-bit payload's unread tail
  // or the head's past the stages (bind.cu's place_f6_stages), which every call past the GEMV's rows
  // reads instead of staging the codes at `stage`; null where none fits, the call staging them as
  // before.
  const void *staged = nullptr;
  // GitHub #942: on a load whose prompt runs INT8 by INT8, whether a prompt call that takes 8-bit
  // activations runs INT8 by INT8 in place of the FP8 route (int8_prompt.h's mark_int8). GitHub #971:
  // on an INT8 copy of the matrix (ignis_dense_prefill.h's row-scale matrices) the call converts from
  // the FP8 or six-bit codes into its own scratch, where a load held one for every matrix before.
  bool int8 = false;
};

// y[r][o] = sum_c W[o][c] * x[r][c] for `rows` rows of BF16 x, fp32
// accumulation, BF16 out (or fp32 with y_f32): kern's ignis_fp8_linear for
// FP8, our BF16 route otherwise (the vendored BF16 linear only admits its
// registered 27B problems). [S1: kernel/src/flash_next/linear.cu, its next
// commit; until it lands a slice's test may shim it over ignis_fp8_linear.] With `launch_rows`
// (GitHub #838, heads.h's verify_launch_rows) a verify call's rows run in one launch where
// takes_verify_launch says so, else those past them in launches of at most that many. With
// `fp8_activations` (GitHub #880, a prompt chunk's Batch::fp8_activations), a weight
// takes_fp8_activations takes runs on FP8 activations instead: x quantized per token to E4M3 in
// `scratch` (fp8_activation_bytes), then the W8A8 GEMM (ignis_image_gemm.h); GitHub #942: or, on a
// weight a load marked for INT8 (Linear::int8), x quantized per token to INT8 in the same scratch bytes
// and the dense prefill's integer GEMM (ignis_dense_rowscale_linear) on the matrix's INT8 copy, which
// the call converts first into the scratch too (GitHub #971; int8_prompt.h's int8_call_copy_bytes),
// every card's route below compute capability 12; every other call, and every call without it, runs
// the route above.
// GitHub #960: with `codes` (of w.cols columns), a call that takes FP8 activations reads the codes
// and scales x's producer wrote, ignis_image_quantize_tokens' bytes of x, and quantizes nothing; the
// INT8 route and every other call ignore them.
struct Fp8Activations;

// GitHub #983: whether a verify call of `rows` rows of a matrix of `format` with `cols` columns runs in
// one launch on the BF16 tensor cores (ignis_fp8_linear_verify): FP8 row-scale, on a card that runs the
// route. Its rows' bits are the route's own, not their one-row calls' (ADR 0056). GitHub #987: at any
// width up to the route's, so within the GEMV's 8 rows too: whether the call is one that takes it, a
// verify call from the load's rows, is its `launch_rows` (heads.h's verify_launch_rows). [linear.cu]
bool takes_verify_launch(WeightFormat format, int32_t cols, int32_t rows);

int32_t fn_linear(const Linear &w, const void *x, int32_t rows, void *y, bool y_f32,
                  ninfer::DeviceArena &scratch, cudaStream_t stream, int32_t launch_rows = 0,
                  bool fp8_activations = false, const Fp8Activations *codes = nullptr);

// GitHub #880: the prompt chunk's FP8 row-scale matrices that run faster on FP8 activations (the W8A8
// GEMM's tile: 256 outputs by 128 rows), from #880's bench of a chunk's matrices served against the
// W8A8 route: a matrix of at least kFp8ActivationsMinOutputs outputs. A narrower matrix fills too few
// of the card's SMs (at a 2,048-row chunk: the GDN's a and b, 32 outputs, 2.5x slower; the
// hyper-connection mix's down product, 256, 2.4x slower; the attention's k and v, 512, and the
// indexer's qk, 640, even).
//
// Such a matrix takes them on every call past the GEMV's IGNIS_FP8_GEMV_MAX_TOKENS rows, whatever
// its rows (the review of #866): the W8A8 GEMM computes each row alone (its codes quantized per
// token, no sum split along the inputs), so a row's product is the same bits in any call past the
// GEMV's width, and a prompt's bits do not depend on where its chunks are cut -- a prefix reused
// from the cache, a chunk cut narrower while a lane decodes -- past what they depend on with the
// option off: a call of 8 rows or fewer runs every matrix's GEMV, as it does here, and a chunk that
// narrow puts a cut off the GDN's 64-token steps, which moves the bits with the option off too. A short
// call pays for it (#880's bench: at 128 rows the GDN's z and out projections run 1.6x and 2.3x
// slower; at 512 and more every matrix of 1,024 outputs or more even or faster); a prompt's chunks
// are that short only at its end or after a reused prefix.
inline constexpr int32_t kFp8ActivationsMinOutputs = 1024;

// GitHub #880: whether a call of `rows` rows of `w` takes FP8 activations where its call asks for
// them (above); GitHub #881: a six-bit matrix with a stage too, its codes staged first (GitHub #957:
// or staged once at load).
inline bool takes_fp8_activations(const Linear &w, int32_t rows) {
  return (w.format == WeightFormat::Fp8RowScale ||
          (w.format == WeightFormat::F6RowScale && (w.stage != nullptr || w.staged != nullptr))) &&
         w.rows >= kFp8ActivationsMinOutputs && rows > IGNIS_FP8_GEMV_MAX_TOKENS;
}

// GitHub #957, round 2: the measurement switch IGNIS_FP8_W8A8_PERSISTENT (process_environment.h), read at
// each Qwen4-35B-A3B load whose prompt runs FP8 activations (read_fp8_route_switches) and kept for its
// calls (the review of spec #954: no call reads the environment): unset or `1`, a call runs the W8A8
// GEMM's persistent form where the device
// picks it (ignis_image_gemm.h's IGNIS_IMAGE_TILE_PICK); `0`, the tile of a grid of one CTA a tile that
// picked before (IGNIS_IMAGE_TILE_PICK_GRID). The same bytes either way. Throws std::invalid_argument,
// naming the variable, on any other value: the load's read refuses it.
bool fp8_persistent_switch();

// GitHub #957, round 3: the measurement switch IGNIS_FP8_W8A8_F6_LOADER (process_environment.h), read and
// kept as fp8_persistent_switch is: `1`, a six-bit matrix staged per call (Linear::stage) whose FP8-activation call
// the device gives the persistent form has its codes decoded by that GEMM's loading warps
// (ignis_image_gemm_w8a8_f6), no stage written; unset or `0`, staged on every call (ignis_f6_to_fp8) as
// before, the faster (the timed session of 2026-12-11: the decode 1.4 times the staged chunk's time). The
// same bytes either way. Throws std::invalid_argument, naming the variable, on any other value.
bool fp8_f6_loader_switch();

// Reads both switches again and keeps them (a load; a test that changes one between calls). Throws
// std::invalid_argument, naming the variable, on a value neither knows; what each kept before stays.
void read_fp8_route_switches();

// GitHub #880: the scratch a call of `rows` rows of `cols` inputs takes on FP8 activations: the E4M3
// codes [rows][cols] and the fp32 scales [rows], each in a 256-byte allocation of the arena.
inline std::size_t fp8_activation_bytes(int32_t rows, int32_t cols) {
  const auto up = [](std::size_t bytes) { return (bytes + 255) / 256 * 256; };
  return up(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols)) +
         up(static_cast<std::size_t>(rows) * sizeof(float));
}

// GitHub #960 (spec #954): a prompt chunk's FP8 activations as the kernel that writes the activations
// wrote them, in place of a pass that reads them back: per token, ignis_image_quantize_tokens' E4M3
// codes and fp32 scale of the BF16 values the producer writes (or would write), byte for byte. The
// producers: the hyper-connection mix's 8-bit up product (x, the GDN's qkv and z, the attention's
// query and the shared expert read it), the GDN's gated norm (its out projection's), the attention's
// output gate (its o projection's).
struct Fp8Activations {
  uint8_t *codes = nullptr;  // [rows][cols], 16-byte aligned
  float *scales = nullptr;   // [rows]
  int32_t cols = 0;
};


// GitHub #941 (spec #937): whether a prompt load's FP8 activations run, from the load option's code
// (ignis_model.h's enum ignis_prefill_dense_activations) and the card's compute capability major.
// FP8 (1) is named: it runs, and the load refuses a card that has no image of the GEMM. AUTO (2)
// runs FP8 on compute capability 12; below it, and INT8 (3) named, the INT8 route runs instead
// (prompt_route_is_int8).
inline bool prompt_route_is_fp8(uint32_t code, int compute_major) {
  switch (code) {
    case IGNIS_PREFILL_DENSE_ACTIVATIONS_FP8:
      return true;
    case IGNIS_PREFILL_DENSE_ACTIVATIONS_AUTO:
      return compute_major == 12;
    default:
      return false;
  }
}

// GitHub #942: whether a prompt load's 8-bit activations run INT8 by INT8 (int8_prompt.h, the dense
// prefill's integer GEMM, which every card from compute capability 8.6 runs at full rate): INT8 (3)
// named, on any card, the RTX 5090 included, and AUTO (2) below compute capability 12 (the RTX 30
// and RTX 40 cards, where FP8 has no full-rate form). GitHub #971: INT8_BELOW_12 (4), a trellis
// file's default, on compute capability 8 to 11 alone; on any other card, and on one whose capability
// is not read, it runs neither route: BF16.
inline bool prompt_route_is_int8(uint32_t code, int compute_major) {
  switch (code) {
    case IGNIS_PREFILL_DENSE_ACTIVATIONS_INT8:
      return true;
    case IGNIS_PREFILL_DENSE_ACTIVATIONS_AUTO:
      return compute_major != 12;
    case IGNIS_PREFILL_DENSE_ACTIVATIONS_INT8_BELOW_12:
      return compute_major >= 8 && compute_major < 12;
    default:
      return false;
  }
}

// GitHub #941: whether a call of `rows` rows of the shared expert takes FP8 activations: on a load
// whose prompt chunks do (`prompt_fp8`), unless the measurement switch IGNIS_PREFILL_SHARED_FP8=0
// holds it at BF16 (`shared_enabled`), past the GEMV's rows, as every matrix of takes_fp8_activations
// does, so a row's product is the same bits in any call past it.
inline bool shared_expert_takes_fp8(bool prompt_fp8, bool shared_enabled, int32_t rows) {
  return prompt_fp8 && shared_enabled && rows > IGNIS_FP8_GEMV_MAX_TOKENS;
}

// GitHub #941: the workspace a shared expert call of up to `rows` rows takes on FP8 activations
// (fn_shared_expert_fp8): x's E4M3 codes and scales and h's, each in a 256-byte allocation.
std::size_t shared_fp8_bytes(int32_t rows, int32_t hidden, int32_t intermediate);

// GitHub #941: ignis_moe_shared_expert on FP8 activations, for FP8 row-scale gate and up
// [intermediate][hidden] and down [hidden][intermediate] (`tokens` above the GEMV's rows, at most
// the rows `workspace` was sized for by shared_fp8_bytes). x BF16 [tokens][hidden] is quantized per
// token to E4M3; gate and up are one W8A8 launch whose epilogue writes h = BF16(silu(gate) * up) to
// `h` BF16 [tokens][intermediate], quantized per token in its turn, and the down product written to
// `shared` fp32 [tokens][hidden], both products on the tile the device's SM count gives the call.
// Each row's bytes are its own whatever call holds it, and the route's as first built (GitHub #941).
// Its launches after the first are programmatic dependents of the one before (pdl_launch.cuh).
// GitHub #960: with `x_quantized`, the workspace's x codes and scales (shared_fp8_x) already hold x's,
// written by x's producer: x is not quantized, and the gate and up launch, the chain's first, is an
// ordinary one. 0, or -1 with fn_set_error. [shared_fp8.cu]
int32_t fn_shared_expert_fp8(const void *gate, const void *up, const void *down, int32_t hidden, int32_t intermediate,
                             const void *x, int32_t tokens, void *workspace, void *h, float *shared,
                             cudaStream_t stream, bool x_quantized = false);

// GitHub #960: where fn_shared_expert_fp8's workspace holds x's codes and scales for a call of `tokens`
// rows, so x's producer writes them there. [shared_fp8.cu]
Fp8Activations shared_fp8_x(void *workspace, int32_t tokens, int32_t hidden);

// GitHub #941: ignis_image_quantize_tokens' per-token E4M3 codes and scales of x BF16 [tokens][cols],
// bit for bit, with each thread holding 8 of a row's values and 256 / (cols / 8) rows a CTA (the
// shared expert's quantizer): `cols` a multiple of 256 up to 2,048, `x` 16-byte aligned. With
// `dependent`, a programmatic dependent launch of the kernel before it on `stream` (pdl_launch.cuh),
// which waits for that kernel's writes before it reads x. 0, or -1 with fn_set_error. [shared_fp8.cu]
int32_t fn_quantize_rows(const void *x, uint32_t tokens, uint32_t cols, void *codes, float *scales,
                         cudaStream_t stream, bool dependent = false);

// GitHub #819: FP8 row-scale linears of one x in one GEMV launch (ignis_fp8_linear_grouped's
// segments, BF16 out, 1..IGNIS_FP8_GEMV_MAX_TOKENS rows): the paired form
// (ignis_fp8_linear_grouped_paired) up to its IGNIS_FP8_PAIRED_MAX_COLS columns, the one-row form
// past them, the same bits either way; with `launch_rows`, any rows, in one launch where
// takes_verify_launch says so (GitHub #983), else in launches of at most that many (GitHub #838).
// GitHub #881: `format` F6RowScale, segments in the six-bit form
// (ignis_f6_linear_grouped). 0, or -1 with fn_set_error. [linear.cu]
int32_t fn_linear_grouped(const ignis_fp8_segment *segments, uint32_t count, int32_t cols, const void *x, int32_t rows,
                          cudaStream_t stream, int32_t launch_rows = 0,
                          WeightFormat format = WeightFormat::Fp8RowScale);

// GitHub #956: FP8 row-scale linears of one x in one tensor-core launch past the GEMV's rows, BF16
// out (ignis_fp8_linear_segments: each segment's y the bytes its own fn_linear call writes), for
// the linears prompt_groupable takes. 0, or -1 with fn_set_error. [linear.cu]
int32_t fn_linear_segments(const ignis_fp8_segment *segments, uint32_t count, int32_t cols, const void *x, int32_t rows,
                           cudaStream_t stream);

// GitHub #881: whether `ls` share one format a grouped launch takes (FP8 row-scale, or the six-bit
// form), the format then the first's.
inline bool groupable(std::initializer_list<const Linear *> ls) {
  const WeightFormat f = (*ls.begin())->format;
  if (f != WeightFormat::Fp8RowScale && f != WeightFormat::F6RowScale) return false;
  for (const Linear *l : ls) {
    if (l->format != f) return false;
  }
  return true;
}

// GitHub #956: whether a prompt call's linears of one x run as one tensor-core launch
// (fn_linear_segments): each FP8 row-scale (a six-bit one's codes are staged where every six-bit
// matrix of the load stages them, one at a time), past the GEMV's rows, outside a verify call's
// launches of rows (launch_rows), and none on 8-bit activations (fp8_activations and
// takes_fp8_activations: such a matrix keeps its own route), so that each one runs on the route its
// own fn_linear call takes.
inline bool prompt_groupable(std::initializer_list<const Linear *> ls, int32_t rows, int32_t launch_rows,
                             bool fp8_activations) {
  if (rows <= IGNIS_FP8_GEMV_MAX_TOKENS || launch_rows > 0) return false;
  for (const Linear *l : ls) {
    if (l->format != WeightFormat::Fp8RowScale || (fp8_activations && takes_fp8_activations(*l, rows))) return false;
  }
  return true;
}

// A GDN layer's own weights (between its HC mix and inject).
struct GdnWeights {
  Linear in_proj_qkv;  // [q 2048 + k 2048 + v 6144, hidden]
  Linear in_proj_z;    // [6144, hidden]
  Linear in_proj_a;    // [value_heads, hidden] (FP8: 48 rows reach the converter's FP8 minimum)
  Linear in_proj_b;    // [value_heads, hidden]
  const void *conv = nullptr;     // BF16 conv1d [conv channels][kernel]
  const void *a_log = nullptr;    // BF16 [value_heads]
  const void *dt_bias = nullptr;  // BF16 [value_heads]
  const void *norm = nullptr;     // BF16 [gdn_head_dim], plain weight, sigmoid gate
  Linear out_proj;     // [hidden, 6144]
};

// The QSA indexer's weights.
struct IndexerWeights {
  Linear qk_proj;                 // [(heads + kv_heads) * indexer_head_dim, hidden]: q heads, then the key
  const void *q_norm = nullptr;   // BF16 [indexer_head_dim], (1 + w)
  const void *k_norm = nullptr;   // BF16 [indexer_head_dim], (1 + w)
};

// A QSA layer's attention weights.
struct QsaWeights {
  // [q_heads * 2 * head_dim, hidden]: per head its query (head_dim rows) then
  // its output gate (head_dim rows) -- the checkpoint's view(.., -1, 2 *
  // head_dim).chunk(2), NOT the 27B's fused query_key_gate_value order.
  Linear q_proj;
  Linear k_proj;                  // [kv_heads * head_dim, hidden]
  Linear v_proj;                  // [kv_heads * head_dim, hidden]
  const void *q_norm = nullptr;   // BF16 [head_dim], (1 + w)
  const void *k_norm = nullptr;   // BF16 [head_dim], (1 + w)
  Linear o_proj;                  // [hidden, q_heads * head_dim]
  IndexerWeights indexer;
};

// One hyper-connection mix (a layer's attn_ or mlp_hyper_connection, or the
// final hyper_connection_mixer, whose block_inject is null).
struct HcWeights {
  const void *hc_norm = nullptr;       // BF16 [streams * hidden], (1 + w), grouped per stream
  Linear mix_down;                     // [hc_rank, streams * hidden]
  Linear mix_up;                       // [streams * hidden, hc_rank]
  const void *block_inject = nullptr;  // BF16 [streams][streams * hidden]
  // GitHub #943: the INT8 copies of mix_down and mix_up a load makes for the INT8 prompt products
  // (hc_prompt8.h's int8_weights layout), or null.
  const void *mix_down_int8 = nullptr;
  const void *mix_up_int8 = nullptr;
  // GitHub #986: the load's dense matrices take a verify call past 8 rows in one launch (takes_verify_launch:
  // FP8 row-scale), so this mix may too (hc.cu's verify route); the binder sets it on the trunk's mixes. A
  // six-bit load's matrices (GitHub #881) run in launches of 8, and so do its mixes: every row keeps its
  // one-row call's bits.
  bool verify_launch = false;
};

// GitHub #943 (spec #937): the 8-bit format of the hyper-connection mix's prompt products
// (hc_prompt8.h), or Off: BF16 activations, the route before it.
enum class PromptEightBit : int32_t { Off = 0, Fp8 = 1, Int8 = 2 };

// GitHub #944 (spec #937): the format a Qwen4-35B-A3B load's prompt chunks take their
// hyper-connection products in, from the code that decides it (ignis_model.h's enum
// ignis_prefill_hc_activations: the load option's, or the one the measurement switch
// IGNIS_PREFILL_HC_ACTIVATIONS names where it is set), the dense products' route (`dense_fp8`,
// `dense_int8`: prompt_route_is_fp8, prompt_route_is_int8) and the card's compute capability major.
// FOLLOW takes the dense products' format; AUTO FP8 on compute capability 12 and, from GitHub #971, INT8
// on 8 to 11 (the RTX 30 and RTX 40 cards, where the FP8 MMA is not: the up product's activations coded
// rotated, hc_prompt8_quant.cuh, hold the prompt's KLD inside the quality rule), whatever the dense products
// take, and BF16 on a card whose capability it cannot read or does not know; BF16, FP8 and INT8 are named
// (hc_prompt_format_named). Off past AUTO, a code the load refuses first.
inline PromptEightBit hc_prompt_format(uint32_t code, bool dense_fp8, bool dense_int8, int compute_major) {
  switch (code) {
    case IGNIS_PREFILL_HC_ACTIVATIONS_FOLLOW:
      return dense_fp8 ? PromptEightBit::Fp8 : dense_int8 ? PromptEightBit::Int8 : PromptEightBit::Off;
    case IGNIS_PREFILL_HC_ACTIVATIONS_FP8:
      return PromptEightBit::Fp8;
    case IGNIS_PREFILL_HC_ACTIVATIONS_INT8:
      return PromptEightBit::Int8;
    case IGNIS_PREFILL_HC_ACTIVATIONS_AUTO:
      return compute_major == 12                         ? PromptEightBit::Fp8
             : compute_major >= 8 && compute_major < 12 ? PromptEightBit::Int8
                                                        : PromptEightBit::Off;
    default:
      return PromptEightBit::Off;
  }
}

// GitHub #944: whether `code` names its format, so a card with no image of its kernels refuses the
// load; the format FOLLOW or AUTO brings keeps BF16 there.
inline bool hc_prompt_format_named(uint32_t code) {
  return code == IGNIS_PREFILL_HC_ACTIVATIONS_BF16 || code == IGNIS_PREFILL_HC_ACTIVATIONS_FP8 ||
         code == IGNIS_PREFILL_HC_ACTIVATIONS_INT8;
}

// A layer's MoE block weights, for kern's ignis_moe.h (experts are residency's).
struct MoeWeights {
  const void *router = nullptr;              // BF16 [experts][hidden]
  const void *shared_gate = nullptr;         // FP8 row-scale [shared_intermediate, hidden]
  const void *shared_up = nullptr;           // FP8 row-scale [shared_intermediate, hidden]
  const void *shared_down = nullptr;         // FP8 row-scale [hidden, shared_intermediate]
  const void *shared_expert_gate = nullptr;  // BF16 [hidden]
  // GitHub #881: the three in the six-bit form, and where a call past the GEMV's rows stages their
  // E4M3 codes (the head's spare bytes past the linears' stage, program.cu): gate, up, then down.
  bool shared_f6 = false;
  void *shared_stage = nullptr;
  // GitHub #957: the three's E4M3 codes staged once at load where bytes no weight reads hold them
  // (Linear::staged's), each null where none fits: gate, up, down. With all three, a call past the
  // GEMV's rows reads them and stages nothing; otherwise it stages the three at `shared_stage`.
  const void *shared_gate_staged = nullptr;
  const void *shared_up_staged = nullptr;
  const void *shared_down_staged = nullptr;
};

// The n-gram embedding's device weights (decoder layer `ngram_layer` only).
struct NgramWeights {
  Linear key_proj;                    // [streams * hidden, ngram_embed_dim]
  Linear value_proj;                  // [hidden, ngram_embed_dim]
  const void *norm_key = nullptr;     // BF16 [streams * hidden], (1 + w), grouped
  const void *norm_query = nullptr;   // BF16 [streams * hidden], (1 + w), grouped
  const void *norm_conv = nullptr;    // BF16 [streams * hidden], (1 + w), grouped
  const void *conv = nullptr;         // BF16 depthwise conv1d [streams * hidden][ngram_conv_kernel]
};

// ---------------------------------------------------------------------------
// A verify call (spec flash-next/07 phase C, verify.h): `lanes` lanes of `tokens` = k + 1 columns
// each -- the anchor, then the drafts -- at positions[l] .. positions[l] + k, none of them
// committed yet. What the ops do differently on it, and where they record what the commit needs:
// - fn_gdn_layer leaves the lanes' recurrent state and conv taps as they are: its recurrence is the
//   vendored replay record (columns from valid_columns[l] on are no transition), and the layer's
//   raw k, v, {g, beta} and conv inputs land in its records below;
// - fn_indexer_select copies the call's raw keys -- its tail and pooled blocks advance in place --
//   to indexer_keys;
// - fn_qsa_attention decodes every column's listed hq rows, never a lane's visible rows.
// Rows are lane-major throughout: row = lane * tokens + column.
struct VerifyRecords {
  const int32_t *valid_columns = nullptr;  // DEVICE [lanes]: extent + 1, in [1, tokens]
  int32_t rows = 0;                         // the rows the records hold: a call's lanes * tokens at most
  // GDN layer `ordinal`'s records start at these + ordinal * gdn_layer_bytes: key BF16
  // [rows][16][128], value BF16 [rows][value heads][128], {g, beta} fp32 pairs [rows][value heads],
  // conv inputs BF16 [rows][conv channels] (the vendored replay record's layouts, and our fold's).
  void *gdn_key = nullptr;
  void *gdn_value = nullptr;
  void *gdn_gate = nullptr;
  void *gdn_conv = nullptr;
  std::size_t gdn_layer_bytes = 0;
  // Attention layer `ordinal`'s raw indexer keys, BF16 [rows][indexer_head_dim], at indexer_keys +
  // ordinal * indexer_layer_bytes.
  void *indexer_keys = nullptr;
  std::size_t indexer_layer_bytes = 0;
};

// ---------------------------------------------------------------------------
// A call's sequences.
// GitHub #814: where a forward copies a DFlash2 drafter's feature taps (kernel/src/flash_next/
// dflash2.h): row r >= first_row's attention input of program layer layers[j] -- the layer's
// hyper-connection read's mixed row, before attention -- lands at `rows + ((r - first_row) * taps +
// j) * hidden`, BF16, device to device on the call's stream. Only a DFlash2 load's prefill chunk
// and verify pass name one; every other call copies nothing.
struct FeatureTaps {
  void *rows = nullptr;
  int32_t first_row = 0;
  int32_t taps = 0;
  const int32_t *layers = nullptr;  // HOST [taps]
};

// GitHub #1020: a span's attention readout (attention_readout.h), which its last chunk's attention layers
// score into.
namespace readout {
struct Armed;
}

struct Batch {
  int32_t lanes = 0;   // sequences in the call
  int32_t tokens = 0;  // consecutive tokens per sequence; rows = lanes * tokens
  // DEVICE [lanes]: each sequence's seq-pool slot (its KV block-table row, its
  // GDN, indexer and n-gram sections).
  const int32_t *slots = nullptr;
  // DEVICE [lanes]: each sequence's position of its first token in the call
  // (its frontier before the call). Token t of a lane is at positions[l] + t:
  // its KV index, its causal frontier and its hq dither row, and -- unless
  // one of the two below is named -- what the attention rotates it at.
  const int32_t *positions = nullptr;
  // GitHub #557: where the attention rotates instead, at most one of the two
  // (the 27B's three-way pick, gqa_layer.cu). DEVICE, axis-major [3][rows]: a
  // span of a multimodal prompt's three axes per token, pair i of the rotary
  // quarter at axis i % 3 (the checkpoint's interleaved M-RoPE) -- an image's
  // tokens at its start plus their row and column, text equal on all three.
  const int32_t *rope_positions = nullptr;
  // DEVICE [lanes]: each lane's rope delta, its tokens rotated at their
  // positions plus it on all three axes -- decode and verify after an image
  // (ignis_seq::rope_delta), staged beside the positions.
  const int32_t *rope_deltas = nullptr;
  // HOST: an upper bound of positions[l] + tokens over the call's lanes. Exact
  // in prefill (eager: a call may branch on it, e.g. skip the indexer while
  // dense); in decode the graph's own bound, so a decode call never branches
  // on it.
  int32_t max_visible = 0;
  // HOST: a verify call's records (above), or null for every other call.
  const VerifyRecords *verify = nullptr;
  // HOST: GitHub #814, the call's DFlash2 feature taps, or null.
  const FeatureTaps *taps = nullptr;
  // HOST: GitHub #880, whether the call's dense FP8 matrices take FP8 activations where they pay
  // (fn_linear's `fp8_activations`): a Qwen4-35B-A3B prompt chunk's of the trunk under the load's
  // prefill_dense_activations; false on every other call (a round, a verify pass, the MTP head's).
  bool fp8_activations = false;
  // HOST: GitHub #931, whether the indexer scores the call's blocks on the tensor cores (indexer.h's
  // score): a prompt chunk's of the trunk under the load's IGNIS_FN_INDEXER_MMA on a card of compute
  // capability 12.0 or more (FlashNextModel::prompt_indexer_mma, kernel/src/full_rate.h); false on
  // every other call (a round, a verify pass, the MTP head's), whose scores keep the CUDA cores' route.
  bool indexer_mma = false;
  // HOST: GitHub #949, the rows a listed prompt call's sparse attention groups to gather each listed key
  // once for them (qsa_sparse.h attend_prompt: PromptForm::Union for 2, Rows for 4 and 8): 2, 4 or 8 on a Qwen4-35B-A3B prompt
  // chunk of the trunk under the load's choice (FlashNextModel::prompt_union_rows); 1 or 0, one row at a
  // time, on every other call.
  int32_t prompt_union_rows = 0;
  // HOST: GitHub #933, whether the call's GDN layers run ignis's own GDN prefill
  // (kernel/src/gdn_prefill.h) where it takes the call, one lane of gdn_prefill::kMinTokens tokens
  // or more: a prompt chunk's under the load's route (ignis_model::gdn_prefill_ours); false on
  // every other call. And the lane's slot, the one `slots` holds, so that route reads and writes
  // the lane's recurrent state in place; -1 when the caller does not name it (the state then goes
  // through a scratch image, as the vendored route's does).
  bool gdn_prefill_ours = false;
  int32_t prompt_slot = -1;
  // HOST: GitHub #933, #926, whether that route's prepare runs its products on the tensor cores
  // (gdn_prefill.h Products::TensorCores): on a card the full-rate rule leaves their fp32 accumulator
  // to (FlashNextModel::prompt_gdn_tensor_cores, kernel/src/full_rate.h); else the CUDA cores' form.
  bool gdn_prefill_tensor_cores = false;
  // HOST: GitHub #855, whether the call copies each layer's selection and lookahead logits to the
  // load's routing recorder (FlashNextModel::routing_trace): an eager plain decode round's under
  // IGNIS_ROUTING_TRACE; false on every other call.
  bool record_routing = false;
  // HOST: GitHub #943, the format the call's hyper-connection mixes take their products in past the
  // decode route's rows (fn_hc_mix_after's `eight_bit`): a prompt chunk's of the trunk under the
  // load's choice (FlashNextModel::prompt_hc); Off on every other call (a round, a verify pass, the
  // MTP head's).
  PromptEightBit hc_eight_bit = PromptEightBit::Off;
  // HOST: GitHub #960, whether the call's products on FP8 activations read the codes their
  // activations' producer wrote (Fp8Activations: the mix's up product, the GDN's gated norm, the
  // attention's gate) where it writes them, rather than quantizing in a pass of their own: a prompt
  // chunk's of the trunk unless the load's IGNIS_PREFILL_PRODUCER_CODES=0 says otherwise
  // (FlashNextModel::producer_codes); false on every other call. The same bytes either way.
  bool producer_codes = false;
  // HOST: GitHub #1020, the span's attention readout on the chunk that holds its last position
  // (attention_readout.h), which each armed attention layer scores into after its attention; null on
  // every other call, which then runs as it ran.
  readout::Armed *readout = nullptr;
  int32_t rows() const { return lanes * tokens; }
};

// ---------------------------------------------------------------------------
// The lane state sections (S1 reserves them in the seq pool at load; ADR
// 0030). The existing sections keep their owners' types:
// - KV: `ignis_seq_pool::kv_pool` (ninfer::PagedKVPool, page-major, 64-token
//   pages, block-table rows = slots), one plane pair (BF16) or quad
//   (hq-e8-2b: K codes, K meta, V codes, V meta) per attention layer, in
//   attention-layer order; the hq residual window as the 27B's
//   (`ignis_seq_pool::hq_residual_plane`). S1 sizes the pool by the
//   topology's attention-layer count instead of kIgnisGqaLayerCount.
// - GDN conv taps and recurrent state: `ignis_seq_pool::gdn_pool`
//   (ninfer::LinearAttentionStatePool), one layer per GDN layer, in GDN-layer
//   order, exactly as kernel/src/gdn_layer.cu reads it.
// New sections, defined here:

// One attention layer's indexer state.
struct IndexerLayerState {
  // Compressed block keys, paged with the KV: physical KV page p of a lane
  // holds the compressed keys of its 64 / compress_ratio blocks at
  // block_keys + (p * blocks_per_page + b) * indexer_head_dim (BF16), so
  // cloning, prefix sharing, cancellation and snapshots move them with the
  // KV page. A block's key is written once its compress_ratio raw keys exist:
  // bf16(mean_fp32(raw keys)), then k_norm, then rope at the block's FIRST
  // token's position (the checkpoint's pooling).
  void *block_keys = nullptr;
  int32_t blocks_per_page = 0;
  // The incomplete block's raw keys, per slot: [slot][compress_ratio - 1]
  // [indexer_head_dim] BF16; how many are valid is position % compress_ratio.
  void *tail_keys = nullptr;
  // GitHub #558: a vision load's. Until a block completes, its key slot
  // holds its first token's three-axis position (indexer.h AxisRecord), the
  // rotation its key takes when a later call completes it.
  bool axis_records = false;
};

// The n-gram embedding's per-lane state: its dilated conv's past input
// columns, [slot][ngram_conv_state_columns][streams * hidden] BF16, oldest
// first. (Its hashing context, the last ngram_size - 1 token ids, is host
// state: ignis_core::ngram::NgramContext.)
struct NgramState {
  void *conv_columns = nullptr;
};

// The text table a load of `topology` rotates at under `scaling`, which ignis_model_load has
// passed through rope_scaling_rejection (ADR 0059): the linear one without scaling -- the very
// table before YaRN, attention factor 1 -- else HF's YaRN on the topology's rotary dims, its
// attention factor folded into cos and sin on queries and keys (indexer::Rope::scale). One table
// for attention, the indexer and the MTP head.
inline ninfer::ops::RopeFrequencies text_rope(const ignis_topology &topology, const RopeScaling &scaling) {
  return rope_frequencies(static_cast<float>(topology.rope_theta), static_cast<int>(topology.rotary_dim),
                          static_cast<std::uint32_t>(topology.trained_positions), scaling);
}

// What every entry point reads the load and the lanes' state through. [S1]
struct Context {
  Geometry g;
  int32_t kv_format = 0;  // enum ignis_kv_format, fixed for the load (ADR 0022)
  ninfer::ops::RopeFrequencies rope{};  // the text table (rotary_dim of head_dim)
  ignis_seq_pool *pool = nullptr;       // KV and GDN sections
  // [attention layers], indexed by attention-layer ordinal.
  const IndexerLayerState *indexer = nullptr;
  NgramState ngram;
};

// ---------------------------------------------------------------------------
// The op families' entry points.

// [S2] One GDN layer's core: y = out_proj(gated_norm(recurrence(conv(qkv)),
// sigmoid(z))) for x (the layer's HC mix), updating the lanes' conv taps and
// recurrent state of GDN layer `gdn_ordinal`. x, y: BF16 [rows][hidden]. GitHub #960: `x_codes`, x's
// FP8 activations as the mix wrote them (or null), which the qkv and z projections read where they
// take FP8 activations.
int32_t fn_gdn_layer(const Context &ctx, int32_t gdn_ordinal, const GdnWeights &w,
                     const Batch &batch, const void *x, void *y,
                     ninfer::DeviceArena &scratch, cudaStream_t stream, const Fp8Activations *x_codes = nullptr);
std::size_t fn_gdn_layer_scratch_bytes(const Geometry &g, int32_t rows);

// The tokens one query row attends to, written by fn_indexer_select:
// tokens[row][i] for i < counts[row] are visible positions in ascending
// order, the rest -1. While a row's visible tokens are at most
// dense_threshold() they are all of them.
struct Selection {
  int32_t *tokens = nullptr;  // DEVICE [rows][selection_width]
  int32_t *counts = nullptr;  // DEVICE [rows]
  // HOST: set by fn_indexer_select when the call is dense for every row
  // (batch.max_visible <= dense_threshold(), so only in prefill): `tokens`
  // and `counts` are then NOT written, and attention reads every visible
  // token causally. A decode graph's call is never dense: its lists are
  // always written.
  bool dense = false;
};

// [S3] Appends the call's tokens to attention layer `attn_ordinal`'s indexer
// state (raw keys to the tail, completed blocks' compressed keys to their
// pages), then selects, for every row, the blocks the checkpoint would:
// scores sum_h relu(q_h . k_block) / sqrt(indexer_head_dim) over the row's
// complete visible blocks, the top budget/compress_ratio of them, plus its
// incomplete block's tokens. Causal per row. x: BF16 [rows][hidden] (the
// layer's HC mix). Called on EVERY QSA layer call, prefill and decode: the
// key projection and the state update always run, because a block key needs
// every token's raw key and none can be rebuilt later. While
// batch.max_visible <= dense_threshold() (prefill) it skips the queries,
// scoring and selection and sets out.dense.
int32_t fn_indexer_select(const Context &ctx, int32_t attn_ordinal, const IndexerWeights &w,
                          const Batch &batch, const void *x, Selection &out,
                          ninfer::DeviceArena &scratch, cudaStream_t stream);
// The scores need the visibility bound: fp32 per row per complete block.
std::size_t fn_indexer_select_scratch_bytes(const Geometry &g, int32_t rows, int32_t max_visible);
// GitHub #837: fn_indexer_select's state update alone, the section left exactly as it leaves it,
// for a call whose selection nobody reads (the MTP head's prompt entries). Its scratch is within
// fn_indexer_select_scratch_bytes.
int32_t fn_indexer_keys(const Context &ctx, int32_t attn_ordinal, const IndexerWeights &w, const Batch &batch,
                        const void *x, ninfer::DeviceArena &scratch, cudaStream_t stream);

// [S2] One QSA layer's attention sublayer: q/gate, k, v projections, q/k
// norms, rope on the first rotary_dim of each head, the new K/V appended to
// the lanes' pages in the load's KV format, attention over `selection`'s
// tokens -- or causally over every visible token when selection.dense
// (GQA q_heads / kv_heads; hq-e8-2b rows decoded into a BF16 scratch of at
// most selection_width rows per lane first -- coordinator, 2026-10-05) --
// times sigmoid(gate), o_proj. x, y: BF16 [rows][hidden]. GitHub #960: `x_codes`, x's FP8
// activations as the mix wrote them (or null), which the query projection reads where it takes FP8
// activations.
int32_t fn_qsa_attention(const Context &ctx, int32_t attn_ordinal, const QsaWeights &w,
                         const Batch &batch, const void *x, const Selection &selection, void *y,
                         ninfer::DeviceArena &scratch, cudaStream_t stream, const Fp8Activations *x_codes = nullptr);
// `listed_rows`: the rows a decode or verify call decodes its listed hq rows for (at most `rows`):
// a decode round's lanes or a verify round's columns, the load's widest. `launch_rows`: a verify
// round's of `rows` rows (heads.h's verify_launch_rows; GitHub #838), else 0.
std::size_t fn_qsa_attention_scratch_bytes(const Geometry &g, int32_t rows, int32_t listed_rows,
                                           int32_t launch_rows = 0);
// GitHub #837: fn_qsa_attention's state update alone -- the k and v projections, the k norm and
// rope, the append -- the section left exactly as it leaves it, for a call whose output nobody
// reads (the MTP head's prompt entries). Its scratch is within fn_qsa_attention_scratch_bytes.
int32_t fn_qsa_keys(const Context &ctx, int32_t attn_ordinal, const QsaWeights &w, const Batch &batch,
                    const void *x, ninfer::DeviceArena &scratch, cudaStream_t stream);

// [S4] Adds the n-gram embedding to every stream of `hidden` (BF16
// [rows][streams * hidden], before layer ngram_layer's attention mix):
// `rows_int4` holds each token's ngram_heads table rows (flash-next-layout.md 7.1,
// ngram_row_bytes each, [rows][ngram_heads][ngram_row_bytes]) as the host
// gathered them (ignis_core::ngram::GatherPlan), already on the device.
// Updates the lanes' n-gram conv state.
int32_t fn_ngram_add(const Context &ctx, const NgramWeights &w, const Batch &batch,
                     const void *rows_int4, void *hidden, ninfer::DeviceArena &scratch,
                     cudaStream_t stream);
std::size_t fn_ngram_add_scratch_bytes(const Geometry &g, int32_t rows);

// The routed experts of a decode-phase call of any `rows` -- a round's lanes, or a verify round's
// columns past the decode route's one launch (GitHub #329 item 5) -- on kern's decode route, in
// launches of at most workspace.decode_tokens rows, each adding its rows into `acc` (int64
// [rows][hidden]); GitHub #986: past 8 rows Qwen4-35B-A3B's on the selected route in one
// (ignis_moe_experts_verify). A row's sums do not depend on the rows sharing its launch (a unit's fp32 chain
// runs per token, the cross-unit sums are exact fixed point: ignis_moe.h), so a wide call adds
// exactly what its rows' own launches would. 0, or -1 with ignis_moe_last_error().
int32_t fn_moe_experts_decode(const void *x, uint32_t rows, const int32_t *ids, const float *weights,
                              const ignis_moe_slot *slots, const ignis_moe_workspace &workspace, int64_t *acc,
                              cudaStream_t stream);

// GitHub #846: the routed experts of a call on the kernel entries of its slot table's expert
// format (ignis_moe.h's IGNIS_MOE_FORMAT_*), chosen here on the host, each slot's K read on the
// device: trellis's decode route (fn_moe_experts_decode) when `decode`, else its prefill route;
// NVFP4's tensor-core entries the same way, ignis_moe_nvfp4_experts_decode_mma (GitHub #849) in
// one launch of up to workspace.decode_tokens rows, past them ignis_moe_nvfp4_experts_verify_mma
// (GitHub #983), the same bits, and ignis_moe_nvfp4_experts_prefill_mma (GitHub
// #848) with its prompt rows quantized by the layer's activation `scales` (NULL for a trellis
// table; for an NVFP4 one, GitHub #939, each row by its own scale), or with `nvfp4_reference`
// #847's reference kernel ignis_moe_nvfp4_experts_prefill in its place.
// A format this build has no entries for never reaches it, its load refused by
// fn_expert_format_refusal. 0, or -1 with ignis_moe_last_error().
int32_t fn_moe_experts(uint32_t format, bool decode, const void *x, uint32_t rows, const int32_t *ids,
                       const float *weights, const ignis_moe_slot *slots, const ignis_moe_nvfp4_scales *scales,
                       bool nvfp4_reference, const ignis_moe_workspace &workspace, int64_t *acc,
                       cudaStream_t stream);

// "" when this build runs `table` (its slot table's name; `routed` for the routed experts', else
// the MTP head's) in `format` on a model of `geometry`, else why not, by the format's name: NVFP4
// runs the routed experts of Qwen4-35B-A3B only, and only with every layer's
// `activation_scales`.
std::string fn_expert_format_refusal(const char *table, uint32_t format, bool routed,
                                     const ignis_moe_geometry &geometry, bool activation_scales);

// ---------------------------------------------------------------------------
// Expert residency (spec 03, resid) is a leaf object of its own, declared in
// resid's kernel/include/ignis_residency.h, not here. Agreed with resid
// (2026-10-05):
// - `ignis_residency_create` / `ignis_residency_free`: it owns the pinned host
//   pool, the K-class pools, the staging ring, the tables and its own prefetch
//   stream and events; the Flash-Next model holds the pointer and frees it in
//   its drop path (no singleton).
// - Per layer, between the router and the expert op, on the compute stream:
//   `ignis_residency_step(r, layer, phase, ids, tokens, lookahead_logits,
//   stream)` -- `ids` the router's [rows][experts_per_token]; `lookahead_logits`
//   the fp32 [rows][experts] logits of the NEXT layer's router run on this
//   layer's MoE input (ignis_moe_router's `logits` output), or null at the last
//   layer; residency ranks its own top-W from them. It forks and joins its
//   prefetch stream inside (capture-safe). None on a load whose tables are
//   fixed (`ignis_residency_slots_fixed`, GitHub #856: every expert admitted).
// - `ignis_residency_slot_table(r, layer)`: the layer's ignis_moe_slot table,
//   what ignis_moe_experts_* read.
// - `ignis_residency_plan_bytes`: its plan lines (ADR 0030).

// [S1, kernel/src/flash_next/errors.cu] The message of the most recent failed
// call on this thread; every entry point above reports through fn_set_error.
void fn_set_error(std::string message);
const char *fn_last_error();

}  // namespace ignis::flash_next
