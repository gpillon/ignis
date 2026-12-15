// ignis kernel leaf -- the hyper-connection mix's two products on 8-bit activations, on kernels
// shaped for their narrow matrices (OURS, ADR 0043; GitHub #943, spec #937). hc.cu's private seam:
// hc.cu decides the route (every wave of a prompt chunk's call past the decode route's rows, its last
// one of 1..8 rows too, the load's 8-bit format, Qwen4-35B-A3B's or Flash-Next's geometry with FP8
// row-scale projections, on a device that holds the format's image) and launches it here.
//
// mix_down [rank][4 x hidden] reads the norm's 8-bit codes: hc.cu's norm writes each stream-row's
// codes and its scale (quant.cuh) beside its BF16 values. mix_up [4 x hidden][rank] reads mix_down's
// BF16 activation and quantizes each row per token (its rank values) in the CTA. The formats:
//   FP8    E4M3 activations (scale amax / 448, ignis_image_quantize_tokens' rule) by the file's E4M3
//          weights and their BF16 row scales, on the block-scaled FP8 MMA (kind::mxf8f6f4, unit
//          block scales: the 838-class rate with fp32 accumulation). The sm_120a set alone.
//   INT8   INT8 activations (scale amax / 127, #942's A8 rule) by INT8 weights converted from the
//          FP8 payload per row (int8_weights: #942's W8 rule), on the s8 x s8 -> s32 MMA, full rate on
//          RTX 30, RTX 40 and RTX 50 cards: every architecture the build holds. GitHub #971: mix_up's
//          activations are coded rotated, each half of a row's rank values times the 128-wide Hadamard
//          matrix, and its copy is of its rows rotated the same way, its scales over 128 (quant.cuh's
//          hadamard128_warp, int8_weights' `rotated`): the same sum, the product's chain below as it was.
//
// The chain of an output, whatever the call's rows, tiles, split or the device's SM count:
//   down   K in kSegments fixed sub-segments of width / kSegments (each stream's halves); acc_j the
//          MMA chain over sub-segment j's k32 steps in order from zero (fp32 / int32, exact for
//          INT8); p_j = fl(acc_j) * a_scale[t][stream of j]; y = (((p_0 + p_1) + ..) + p_7) *
//          w_scale[n], each step one fp32 operation; then BF16 and hc.cu's activation, as #879's.
//   up     one chain over the rank's k32 steps from zero; y = (fl(acc) * a_scale[t]) * w_scale[n];
//          then BF16 and hc.cu's stream reduce (and the inject weights), as #879's.
// So a row's bytes are its own in any call of these kernels that holds it, at any rows from 1. hc.cu
// decides the route per call, as the dense products' FP8 activations are decided: a call past 8 rows
// takes it on every wave, so a prompt's cuts move no bits where each cut leaves a call past 8 rows; a
// call of 8 rows or fewer keeps BF16 activations, and its rows' bits are those of the route before.
// Deterministic: a split down call's partials are summed in sub-segment order, across the shared
// memory of a cluster of the tile's kSegments CTAs (a narrow call, compute capability 9.0 and later)
// or by its tile's last CTA from global memory; one call at a time on a device (the last-CTA counters are the
// device's). The kernels as #943 first shipped them stay (hc_prompt8_reference.cuh) as the oracle of
// these bytes: set_reference.
#pragma once

#include "flash_next_internal.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace ignis::flash_next::hc_prompt8 {

// mix_down's fixed sub-segments of K (above), and the most CTAs one tile's K is split over.
inline constexpr int32_t kSegments = 8;

// Configures the current device for `format`'s kernels, once per process and format, outside any
// capture: true when the device holds the format's image (kernel attributes set), false otherwise
// (the route is not taken). Thread-safe; later calls return the first answer.
bool prepare(PromptEightBit format);

// GitHub #958: whether the load's prompts run beside the expert residency's copies, on the current device
// (fn_hc_prepare's argument, the last load's): the mixes' up product and norm loop then leave the copies their
// SMs where that lengthens no CTA (launch_plan.h's hc8_up_groups, hc_row_loop_plan). False until set; the same bits either way.
void set_beside_copies(bool on);
bool beside_copies();

// Whether prepare() found the format's image on the current device (false before it ran).
bool here(PromptEightBit format);

// Whether the kernels take a mix of this geometry: four streams, rank a multiple of 64, hidden a
// multiple of 32, the width's sub-segments whole K stages, and at most kMaxRows rows a call.
inline constexpr int32_t kMaxRows = 1024;
bool takes(int32_t streams, int32_t hidden, int32_t rank, int32_t rows);

// Where a split down tile's partials meet. Auto: by the device (Cluster where the grid gives no SM two
// CTAs and the device runs all its clusters at once, else Global). Global: the partials scratch, summed by the tile's last CTA. Cluster:
// each CTA's partial in its shared memory, each CTA summing a slice of the tile's rows across the
// cluster (a split of kSegments only, compute capability 9.0 and later; refused elsewhere).
enum class PartialSum : int32_t { Auto, Global, Cluster };

// The down product's tile (GitHub #958, round 3): Square, 64 rows x 64 outputs, its K split over 1 to
// kSegments CTAs; Wide128 and Wide64, 128 or 64 rows x 128 outputs, a K sub-segment a CTA, the tile's
// CTAs one cluster (compute capability 9.0 and later).
enum class DownForm : int32_t { Auto, Square, Wide128, Wide64 };

// mix_down and the activation: act[t][n] = silu(bf16(bf16(y[t][n]) / streams)), hc_down_activation's
// expressions, for `rows` rows; or, with `raw` (the tests), y[t][n] rounded to BF16 into `act`.
struct Down {
  const uint8_t *codes = nullptr;   // the norm's 8-bit codes [rows][width], 16-byte aligned
  const float *scales = nullptr;    // [rows][streams]: each stream-row's activation scale
  int32_t rows = 0;
  int32_t rank = 0;
  int32_t width = 0;                // streams * hidden
  int32_t streams = 4;
  const uint8_t *w_codes = nullptr;  // [rank][width]: E4M3 (FP8) or int8 (INT8)
  const void *w_scales = nullptr;    // [rank]: BF16 (FP8, the payload's) or fp32 (INT8)
  float *partials = nullptr;         // fp32 [kSegments][rows][rank] (partial_bytes), for a split call
  __nv_bfloat16 *act = nullptr;      // [rows][rank]
  bool raw = false;
  uint8_t unused0[3] = {};  // padding, written: every byte of a captured node is the call's (spec #954)
  int32_t split = 0;                 // CTAs a tile's K is split over (1, 2, 4, 8); 0 by the device
  PartialSum partial_sum = PartialSum::Auto;  // tests and the timing tool; Auto by the device
  // GitHub #958, round 3: the tile (tests and the timing tool; Auto: set_down_form's, else by the device,
  // launch_plan.h's hc8_down_plan). A wide one runs a split of kSegments on clusters, its partials through
  // `partials`, refused where the device runs none (below compute capability 9.0), with `split` or
  // `partial_sum` asking otherwise, without `partials`, or with set_reference. The same bytes in every form.
  DownForm form = DownForm::Auto;
  bool dependent = false;            // a wide tile launched as the programmatic dependent of the norm launch
                                     // just before it on `stream` (pdl_launch.cuh): hc.cu's call; the
                                     // square tile launches on its own (#958: slower so)
  // GitHub #958, round 4: the up product's activation codes, written once here, in place: each row of `act`
  // then holds, from its first byte, the row's rank 8-bit codes and, after them, its fp32 scale, by the up
  // kernel's own rule (hc_prompt8_quant.cuh), the bytes each up CTA computed from the row's BF16 values; the
  // rest of the row is not defined. The last of the CTAs that write a row's outputs reads the row back from the
  // L2 and writes them. Not with `raw` or set_reference.
  bool act_codes = false;
  uint8_t unused1[6] = {};  // padding, written: every byte of a captured node is the call's (spec #954)
};
static_assert(std::has_unique_object_representations_v<Down>,
              "no padding in a launch argument: every byte of a captured node is the call's");

// GitHub #958, round 3: for the benches, every later down call that asks Auto takes `form` (Auto: the
// device's plan again).
void set_down_form(DownForm form);

// The scratch a down call of `rows` rows takes for its partials: the most a split can write.
std::size_t partial_bytes(int32_t rows, int32_t rank);

// The split a down call of `rows` rows takes on a device of `sms` SMs: the fewest CTAs per tile, a
// power of two up to kSegments, whose grid gives every SM a CTA.
int32_t down_split(int32_t rows, int32_t rank, int32_t sms);

// How many down tiles the current device sums across clusters at once (each tile's kSegments CTAs one
// cluster), as prepare() found for `format`: 0 where it runs none (below compute capability 9.0, or
// no image).
int32_t down_cluster_tiles(PromptEightBit format);

// mix_up and the stream reduce: x[t][h] = bf16(mean_s(bf(bf(sigmoid(u_s)) * normed[t][s][h]))),
// u_s the product's BF16 output for weight row s * hidden + h, and, with `inject_part`, inj[t][s]
// from the norm's per-stream inject partials (hc_prefill.h's launch_up, the same expressions); or,
// with `raw` (the tests), the product u [rows][4 * hidden] in BF16, x and inj not written.
struct Up {
  const __nv_bfloat16 *act = nullptr;  // [rows][rank], 16-byte aligned (with act_codes, the down's codes in place)
  int32_t rows = 0;
  int32_t hidden = 0;
  int32_t rank = 0;
  int32_t unused0 = 0;  // padding, written: every byte of a captured node is the call's (spec #954)
  const uint8_t *w_codes = nullptr;    // [4 * hidden][rank]
  const void *w_scales = nullptr;      // [4 * hidden]: BF16 (FP8) or fp32 (INT8)
  const __nv_bfloat16 *normed = nullptr;
  // GitHub #958: with `residual`, the reduce's normed values are rebuilt from the residual rows as the
  // norm read them, each (row, stream)'s inverse RMS and the norm's weights, hc.cu's norm_stream_of
  // expression bf16(v * inv * (1 + w)): the same values; `normed` is not read. Not with set_reference.
  const __nv_bfloat16 *residual = nullptr;  // [rows][4][hidden]
  const float *inv_rms = nullptr;           // [rows][4], 16-byte aligned
  const __nv_bfloat16 *norm_w = nullptr;    // [4][hidden]: the norm's weights
  const float *inject_part = nullptr;  // fp32 [rows][4][4], or null
  __nv_bfloat16 *x = nullptr;          // [rows][hidden]
  float *inj = nullptr;                // [rows][4]
  __nv_bfloat16 *raw = nullptr;        // tests: [rows][4 * hidden]
  int32_t groups = 0;                  // CTAs a 64-row tile's hidden / 16 half tiles are split over,
                                       // a contiguous run each (1 to hidden / 16); 0 by the device
  bool dependent = false;              // launched as the programmatic dependent of the down launch
                                       // just before it on `stream` (pdl_launch.cuh): hc.cu's call
  bool whole_runs = false;             // the runs in whole tiles (two halves), as #943 split them:
  uint8_t unused1[2] = {};  // padding, written: every byte of a captured node is the call's (spec #954)
                                       // hc.cu's route before GitHub #958 (fn_hc_set_row_norm off)
  // GitHub #960 (spec #954): with `x_codes`, x's FP8 activations beside x: per row, the E4M3 codes and
  // fp32 scale ignis_image_quantize_tokens writes of x's BF16 row, byte for byte, which the products
  // that read x take in place of quantizing it (flash_next_internal.h's Fp8Activations). A row's amax
  // spans its tile's CTAs: each CTA writes its rows' amax to a slot of its own and waits for the tile's
  // other CTAs (every CTA of the launch on the device at once: codes_fit), then takes the rows' amax
  // over the tile's slots and quantizes its own run's columns of x, read back from the L2. The FP8
  // format alone, not with set_reference or `raw`; one launch at a time on a device (its state is the
  // device's).
  uint8_t *x_codes = nullptr;          // [rows][hidden], 16-byte aligned
  float *x_scales = nullptr;           // [rows]
  float *x_partials = nullptr;         // the CTAs' row amax: codes_partial_bytes, x_partial_bytes of room
  std::size_t x_partial_bytes = 0;
  // GitHub #958, round 4: `act` holds the down's codes in place (Down::act_codes), which the CTAs load as they
  // are in place of quantizing their rows: the same bytes. Then `tile_rows` picks the tile: 0 by the device
  // (launch_plan.h's hc8_up_rows), 64 (64 rows x 32 hidden columns a tile), or 128 (128 x 16: the weights read
  // half as often, the same MMAs and epilogue a warp); a call that writes x's codes takes 64. Without codes, 64.
  bool act_codes = false;
  uint8_t unused2[3] = {};  // padding, written: every byte of a captured node is the call's (spec #954)
  int32_t tile_rows = 0;
  // GitHub #958, round 4: inject_weight on the CTAs of the first run after their products, as round 3 placed
  // it (hc.cu's default route, measured faster); false, spread over the row tile's CTAs, beside their first loads.
  bool inject_tail = false;
  uint8_t unused3[7] = {};  // padding, written: every byte of a captured node is the call's (spec #954)
};
static_assert(std::has_unique_object_representations_v<Up>,
              "no padding in a launch argument: every byte of a captured node is the call's");

// GitHub #958, round 4: the up product's route, which hc.cu's mix sets each call by (the tests and the timing
// tool name the others). Auto, the default, round 3's: each up CTA quantizes its rows of act, inject_weight at the
// first run's end; the others measured slower on the RTX 5090 (#958, round 4's timed session: a 2,048-token
// chunk's stage +1.2-1.6%, +2.5-3.0% and +5.0-5.5% on FP8, each route with the ones before). Bf16:
// inject_weight spread; Codes: that, and the down writes the up's codes (Down::act_codes), the device picking
// the up's tile; Codes64 and Codes128 name the tile. The same bytes on every route.
enum class UpForm : int32_t { Auto, Bf16, Codes, Codes64, Codes128 };
void set_up_form(UpForm form);
// The current route (set_up_form's), and whether hc.cu's mix asks the down for the up's codes on it: on Codes,
// Codes64 and Codes128, not with set_reference.
UpForm up_form();
bool up_codes();

// GitHub #960: whether an FP8 up call of `rows` rows at `groups` CTAs a row tile (0: up_groups') can write
// x's codes: the format's image here, every CTA of the launch on the device at once
// (launch_plan.h's hc8_up_codes_fit).
bool codes_fit(int32_t rows, int32_t hidden, int32_t groups = 0);

// GitHub #960: the bytes of the CTAs' row amax (Up::x_partials) an FP8 up call of `rows` rows at `groups`
// CTAs a row tile (0: up_groups') writes x's codes with: 64 floats a CTA.
std::size_t codes_partial_bytes(int32_t rows, int32_t hidden, int32_t groups = 0);

// The CTAs an up call of `rows` rows splits each 64-row tile's weight tiles over on a device of `sms`
// SMs, the load's prompts beside_copies() or not (launch_plan.h's hc8_up_groups).
int32_t up_groups(int32_t rows, int32_t hidden, int32_t sms);

// GitHub #958, round 4: the rows of the tile an up call of `rows` rows on the down's codes takes on the
// current device (launch_plan.h's hc8_up_rows): 64 or 128.
int32_t up_tile_rows(int32_t rows, int32_t hidden);

// Tests and the timing tool: every later launch of this process takes the kernels as #943 first
// shipped them (hc_prompt8_reference.cuh: the up launch with the frozen tiles a CTA, no programmatic
// dependence, `groups` and `dependent` ignored, the normed rows read), or, with false, the kernels
// above again. hc.cu's mix then runs its norm as #943 did too (it writes the normed rows): reference_on().
void set_reference(bool on);
bool reference_on();

// Launch on `stream`; a launch error is left for the caller's cudaGetLastError. Each refuses (false,
// nothing launched) a format whose image prepare() did not find or a shape takes() refuses.
bool launch_down(PromptEightBit format, const Down &args, cudaStream_t stream);
bool launch_up(PromptEightBit format, const Up &args, cudaStream_t stream);

// The INT8 copy of an FP8 row-scale matrix [rows][cols] (#942's W8 rule, per output row: w =
// e4m3(code) exactly, amax = max |w|, q = clamp(rn(w * (127 / amax)), -127, 127), w_scale = (amax /
// 127) * bf16_scale; a row of zeros codes 0 and scale 0, a row holding a NaN code codes 0 and scale
// NaN): int8 codes [rows][cols] from byte 0, fp32 w_scale [rows] from int8_scales_offset.
std::size_t int8_scales_offset(int32_t rows, int32_t cols);
std::size_t int8_bytes(int32_t rows, int32_t cols);
// Converts `payload` (the FP8 row-scale layout: codes, BF16 scales at the next 256 bytes) into `out`
// (int8_bytes, 16-byte aligned) on `stream`. False (nothing launched) on a shape it refuses.
// GitHub #971, `rotated` (mix_up's copy, a matrix of the up product's rank inputs alone): W8's rule on each
// row rotated as the up product's INT8 activations are (hc_prompt8_quant.cuh: its 256 values in halves of
// 128, each half times the 128-wide Hadamard matrix, every stage's sums and differences one fp32
// operation), amax and codes of the rotated values, w_scale = ((amax / 127) * bf16_scale) / 128.
bool int8_weights(const void *payload, int32_t rows, int32_t cols, void *out, cudaStream_t stream,
                  bool rotated = false);

}  // namespace ignis::flash_next::hc_prompt8
