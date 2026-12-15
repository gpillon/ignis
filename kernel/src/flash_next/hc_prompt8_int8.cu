// ignis kernel leaf -- the hyper-connection mix's prompt products on INT8 activations, the INT8 copies
// of their weights, and hc_prompt8.h's dispatch (OURS; GitHub #943). Compiled for every architecture
// the build holds: the kernels' one tensor-core form is the s8 x s8 -> s32 MMA, full rate on RTX 30,
// RTX 40 and RTX 50 cards (mk/full-rate-kernels.txt holds them to it on the 86 cubin); the FP8
// kernels are hc_prompt8_fp8.cu's.

#include "hc_prompt8_kernel.cuh"

#include "../launch_plan.h"
#include "../process_environment.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <atomic>
#include <stdexcept>

namespace ignis::flash_next::hc_prompt8 {
namespace {

constexpr int kConvertThreads = 256;

__device__ __forceinline__ float e4m3_value(uint8_t code) {
  const __half_raw h = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(code), __NV_E4M3);
  return __half2float(*reinterpret_cast<const __half *>(&h));
}

// One output row of an FP8 row-scale payload: its E4M3 values' amax, then its int8 codes and its
// fp32 scale (hc_prompt8.h's int8_weights; #942's W8 rule, int8_quant.cuh).
__global__ void __launch_bounds__(kConvertThreads) hc8_int8_weights_kernel(const uint8_t *__restrict__ codes,
                                                                            const __nv_bfloat16 *__restrict__ scales,
                                                                            int cols, int8_t *__restrict__ q,
                                                                            float *__restrict__ w_scale) {
  __shared__ float s_max[kConvertThreads / 32];
  const int r = blockIdx.x;
  const uint8_t *row = codes + static_cast<size_t>(r) * cols;
  float mx = 0.0F;
  bool nan = false;
  for (int k = threadIdx.x; k < cols; k += kConvertThreads) {
    const float v = e4m3_value(row[k]);
    nan = nan || v != v;
    mx = fmaxf(mx, fabsf(v));
  }
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFU, mx, m));
  if ((threadIdx.x & 31) == 0) s_max[threadIdx.x >> 5] = mx;
  nan = __syncthreads_or(nan) != 0;
  float amax = 0.0F;
#pragma unroll
  for (int i = 0; i < kConvertThreads / 32; ++i) amax = fmaxf(amax, s_max[i]);
  const ignis_int8::WeightRow wr = ignis_int8::weight_row(amax, nan, __bfloat162float(scales[r]));
  if (threadIdx.x == 0) w_scale[r] = wr.w_scale;
  for (int k = threadIdx.x; k < cols; k += kConvertThreads) {
    q[static_cast<size_t>(r) * cols + k] = static_cast<int8_t>(ignis_int8::code(e4m3_value(row[k]), wr.inverse));
  }
}

// GitHub #971: the same of mix_up, whose product's activations are coded rotated (hc_prompt8_quant.cuh's
// hadamard128_warp): each row's kUpRank E4M3 values in halves of 128, each half rotated by the same
// transform (thread i holds input i: the stages of len 1 to 16 between a warp's lanes, 32 and 64 through
// shared memory, every pair (a, b), a the lower input, to (a + b, a - b)), then W8's rule on the rotated
// values, the row's scale over 128 (H H = 128 I). A row holding a NaN code codes 0 and scale NaN as before.
__global__ void __launch_bounds__(kConvertThreads) hc8_int8_weights_rotated_kernel(
    const uint8_t *__restrict__ codes, const __nv_bfloat16 *__restrict__ scales, int8_t *__restrict__ q,
    float *__restrict__ w_scale) {
  static_assert(kConvertThreads == kUpRank, "a thread an input");
  __shared__ float s_stage[2][kConvertThreads];
  __shared__ float s_max[kConvertThreads / 32];
  const int i = static_cast<int>(threadIdx.x);
  const size_t at = static_cast<size_t>(blockIdx.x) * kUpRank + i;
  float v = e4m3_value(codes[at]);
  bool nan = v != v;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const float other = __shfl_xor_sync(0xFFFFFFFFU, v, d);
    v = (i & d) != 0 ? other - v : v + other;
  }
#pragma unroll
  for (int stage = 0; stage < 2; ++stage) {
    const int d = 32 << stage;
    s_stage[stage][i] = v;
    __syncthreads();
    const float other = s_stage[stage][i ^ d];
    v = (i & d) != 0 ? other - v : v + other;
  }
  float mx = fabsf(v);
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFU, mx, m));
  if ((i & 31) == 0) s_max[i >> 5] = mx;
  nan = __syncthreads_or(nan) != 0;
  float amax = 0.0F;
#pragma unroll
  for (int k = 0; k < kConvertThreads / 32; ++k) amax = fmaxf(amax, s_max[k]);
  const ignis_int8::WeightRow wr = ignis_int8::weight_row(amax, nan, __bfloat162float(scales[blockIdx.x]));
  if (i == 0) w_scale[blockIdx.x] = __fmul_rn(wr.w_scale, 1.0F / 128.0F);
  q[at] = static_cast<int8_t>(ignis_int8::code(v, wr.inverse));
}

constexpr int kMaxDevices = 64;
// Per device and format (0 FP8, 1 INT8): 0 not prepared, 1 the image is here, 2 it is not.
std::atomic<int> g_state[2][kMaxDevices];
// Per device: its SM count, read at prepare.
std::atomic<int> g_sms[kMaxDevices];
// Per device and format: the down kernel's clusters it runs at once, read at prepare.
std::atomic<int> g_clusters[2][kMaxDevices];
// GitHub #958, round 3, per device and format: the wide down forms' clusters at once (128 rows, 64 rows),
// and per device its whole record (launch_plan.h), both written at prepare before the state.
std::atomic<int> g_wide_clusters[2][2][kMaxDevices];
launch_plan::DeviceRecord g_record[kMaxDevices];
// set_down_form's form.
std::atomic<int> g_down_form{static_cast<int>(DownForm::Auto)};
// GitHub #958, round 4: set_up_form's route.
std::atomic<int> g_up_form{static_cast<int>(UpForm::Auto)};
// GitHub #960, per device: how many CTAs of the FP8 up kernels that write x's codes an SM holds at once,
// the runtime's figure read at prepare (0: none).
std::atomic<int> g_codes_ctas_per_sm[kMaxDevices];
// GitHub #958: whether the prompts run beside the expert residency's copies (set_beside_copies).
std::atomic<bool> g_beside_copies[kMaxDevices];
// set_reference's switch: the frozen kernels for every launch.
std::atomic<bool> g_reference{false};

int unit(PromptEightBit format) { return format == PromptEightBit::Int8 ? 1 : 0; }

int current_device() {
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= kMaxDevices) {
    (void)cudaGetLastError();
    return -1;
  }
  return device;
}

std::size_t aligned256(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

int32_t down_tiles(int32_t rows, int32_t rank) {
  return (rank / DownTile::BN) * ((rows + DownTile::BM - 1) / DownTile::BM);
}

// The card's record as the plans read it (GitHub #958: launch_plan.h's hc8_* plans): its SM count.
launch_plan::DeviceRecord card_of(int32_t sms) {
  launch_plan::DeviceRecord card;
  card.sms = sms;
  return card;
}

}  // namespace

bool prepare(PromptEightBit format) {
  if (format == PromptEightBit::Off) return false;
  const int device = current_device();
  if (device < 0) return false;
  // GitHub #862: under IGNIS_SM120A_ROUTES=0 the load takes the routes of a card with no sm_120a image,
  // where the FP8 kernels are not; read at each prepare, as hc_prefill's, any other value taken as `0`.
  if (format == PromptEightBit::Fp8) {
    bool routes = true;
    try {
      routes = ignis::sm120a_routes();
    } catch (const std::invalid_argument &) {
      routes = false;
    }
    if (!routes) return false;
  }
  std::atomic<int> &state = g_state[unit(format)][device];
  if (const int s = state.load(); s != 0) return s == 1;
  // GitHub #955: the SM count of the card's record; one where the card does not say it.
  launch_plan::DeviceRecord card;
  if (launch_plan::device_record(device, &card) != nullptr) card = launch_plan::DeviceRecord{1, 0, 0, 0, 0};
  g_record[device] = card;
  g_sms[device].store(card.sms > 0 ? card.sms : 1);
  launch_plan::Hc8DownClusters clusters;
  const bool ok = format == PromptEightBit::Int8 ? prepare_kernels<true>(clusters) : fp8_unit::prepare(clusters);
  g_clusters[unit(format)][device].store(clusters.square);
  g_wide_clusters[unit(format)][0][device].store(clusters.wide128);
  g_wide_clusters[unit(format)][1][device].store(clusters.wide64);
  if (ok && format == PromptEightBit::Fp8) g_codes_ctas_per_sm[device].store(fp8_unit::codes_ctas_per_sm());
  state.store(ok ? 1 : 2);
  return ok;
}

void set_beside_copies(bool on) {
  if (const int device = current_device(); device >= 0) g_beside_copies[device].store(on);
}

bool beside_copies() {
  const int device = current_device();
  return device >= 0 && g_beside_copies[device].load();
}

bool here(PromptEightBit format) {
  if (format == PromptEightBit::Off) return false;
  if (format == PromptEightBit::Fp8) {
    bool routes = true;
    try {
      routes = ignis::sm120a_routes();
    } catch (const std::invalid_argument &) {
      routes = false;
    }
    if (!routes) return false;
  }
  const int device = current_device();
  return device >= 0 && g_state[unit(format)][device].load() == 1;
}

bool takes(int32_t streams, int32_t hidden, int32_t rank, int32_t rows) {
  return streams == 4 && rank == kUpRank && hidden % 32 == 0 && hidden > 0 && rows > 0 && rows <= kMaxRows &&
         (streams * hidden) % (kSegments * kBK) == 0;
}

std::size_t partial_bytes(int32_t rows, int32_t rank) {
  return aligned256(static_cast<std::size_t>(kSegments) * rows * rank * sizeof(float));
}

int32_t down_split(int32_t rows, int32_t rank, int32_t sms) { return launch_plan::hc8_down_split(card_of(sms), rows, rank); }

int32_t down_cluster_tiles(PromptEightBit format) {
  const int device = current_device();
  return here(format) && device >= 0 ? g_clusters[unit(format)][device].load() : 0;
}

int32_t up_groups(int32_t rows, int32_t hidden, int32_t sms) {
  return launch_plan::hc8_up_groups(card_of(sms), rows, hidden, beside_copies());
}

int32_t up_tile_rows(int32_t rows, int32_t hidden) {
  const int device = current_device();
  return launch_plan::hc8_up_rows(card_of(device >= 0 && g_sms[device].load() > 0 ? g_sms[device].load() : 1), rows, hidden);
}

void set_up_form(UpForm form) { g_up_form.store(static_cast<int>(form)); }

UpForm up_form() { return static_cast<UpForm>(g_up_form.load()); }

bool up_codes() {
  const UpForm form = up_form();
  return (form == UpForm::Codes || form == UpForm::Codes64 || form == UpForm::Codes128) && !g_reference.load();
}

std::size_t codes_partial_bytes(int32_t rows, int32_t hidden, int32_t groups) {
  const int device = current_device();
  const int32_t count = groups > 0 ? groups : up_groups(rows, hidden, device >= 0 ? g_sms[device].load() : 1);
  return static_cast<std::size_t>(count) * ((rows + UpTile::BM - 1) / UpTile::BM) * UpTile::BM * sizeof(float);
}

bool codes_fit(int32_t rows, int32_t hidden, int32_t groups) {
  if (!here(PromptEightBit::Fp8) || g_reference.load() || rows <= 0 || rows > kMaxRows) return false;
  const int device = current_device();
  return launch_plan::hc8_up_codes_fit(card_of(g_sms[device].load()), rows, hidden, groups,
                                       g_codes_ctas_per_sm[device].load(), beside_copies());
}

void set_reference(bool on) { g_reference.store(on); }

void set_down_form(DownForm form) { g_down_form.store(static_cast<int>(form)); }

bool reference_on() { return g_reference.load(); }

bool launch_down(PromptEightBit format, const Down &p, cudaStream_t stream) {
  if (!here(format) || p.streams != 4 || p.rank <= 0 || p.rank % DownTile::BN != 0 || p.width % (kSegments * kBK) != 0 ||
      p.rows <= 0 || p.rows > kMaxRows || p.codes == nullptr || p.scales == nullptr || p.w_codes == nullptr ||
      p.w_scales == nullptr || p.act == nullptr) {
    return false;
  }
  // GitHub #958, round 4: the up's codes, rank kUpRank's rows (a warp a row), 16-byte aligned, never raw or on
  // the frozen kernels.
  if (p.act_codes && (p.raw || p.rank != kUpRank || g_reference.load() || reinterpret_cast<std::uintptr_t>(p.act) % 16 != 0)) {
    return false;
  }
  const int device = current_device();
  const launch_plan::DeviceRecord &card = g_record[device];
  const int sms = g_sms[device].load();
  const bool reference = g_reference.load();
  const int32_t tiles = down_tiles(p.rows, p.rank);
  launch_plan::Hc8DownClusters at_once;
  at_once.square = g_clusters[unit(format)][device].load();
  at_once.wide128 = g_wide_clusters[unit(format)][0][device].load();
  at_once.wide64 = g_wide_clusters[unit(format)][1][device].load();
  // GitHub #958, round 3: the call's form, or set_down_form's, or the device's plan (hc8_down_plan) where the
  // call leaves its split and partials to it; the frozen kernels are the square form's.
  const DownForm asked = p.form != DownForm::Auto ? p.form : static_cast<DownForm>(g_down_form.load());
  const bool by_plan = asked == DownForm::Auto && p.split == 0 && p.partial_sum == PartialSum::Auto && !reference;
  DownPlan plan;
  if (asked == DownForm::Wide128 || asked == DownForm::Wide64) {
    const bool rows128 = asked == DownForm::Wide128;
    if (reference || (p.split != 0 && p.split != kSegments) || p.partial_sum == PartialSum::Global ||
        (rows128 ? at_once.wide128 : at_once.wide64) <= 0 || p.rank % launch_plan::kHc8WideOutputs != 0 ||
        p.partials == nullptr) {
      return false;
    }
    plan.form = rows128 ? launch_plan::Hc8DownForm::Wide128 : launch_plan::Hc8DownForm::Wide64;
    plan.split = kSegments;
    plan.cluster = true;
  } else if (by_plan) {
    const launch_plan::Hc8DownPlan chosen = launch_plan::hc8_down_plan(card, p.rows, p.rank, p.width, at_once);
    plan.form = chosen.form;
    plan.split = chosen.split;
    plan.cluster = chosen.cluster;
    if (plan.form == launch_plan::Hc8DownForm::Square && tiles > kMaxTiles) return false;
    if (plan.form != launch_plan::Hc8DownForm::Square && p.partials == nullptr) return false;
  } else {
    plan.split = p.split > 0 ? p.split : launch_plan::hc8_down_split(card_of(sms), p.rows, p.rank);
    if ((plan.split & (plan.split - 1)) != 0 || plan.split > kSegments || tiles > kMaxTiles) return false;
    // A split of kSegments sums its partials across clusters where the device runs them: by Auto where
    // the grid gives no SM two CTAs and every cluster runs at once (a narrow call, #943: its
    // tail is the last CTA's sum; with two CTAs an SM the global sum timed faster), by Cluster (the
    // tests) wherever.
    const bool cluster_split = !reference && plan.split == kSegments && at_once.square > 0;
    if (p.partial_sum == PartialSum::Cluster) {
      if (!cluster_split) return false;
      plan.cluster = true;
    } else {
      plan.cluster =
          p.partial_sum == PartialSum::Auto && cluster_split && tiles <= at_once.square && tiles * kSegments <= sms;
    }
  }
  if (plan.split > 1 && !plan.cluster && p.partials == nullptr) return false;
  if (format == PromptEightBit::Int8) {
    launch_down_kernel<true>(p, plan, reference, stream);
  } else {
    fp8_unit::launch_down(p, plan, reference, stream);
  }
  return true;
}

bool launch_up(PromptEightBit format, const Up &p, cudaStream_t stream) {
  const bool rebuild = p.residual != nullptr;
  const bool rows_in = rebuild ? p.inv_rms != nullptr && p.norm_w != nullptr &&
                                     reinterpret_cast<std::uintptr_t>(p.inv_rms) % 16 == 0
                               : p.normed != nullptr;
  if (!here(format) || !takes(4, p.hidden, p.rank, p.rows) || p.act == nullptr || p.w_codes == nullptr ||
      p.w_scales == nullptr || (p.raw == nullptr && (!rows_in || p.x == nullptr)) ||
      (p.inject_part != nullptr && p.inj == nullptr)) {
    return false;
  }
  // GitHub #960: x's codes, FP8 alone, beside x (16-byte rows both), every CTA of a row tile resident at once.
  if (p.x_codes != nullptr &&
      (format != PromptEightBit::Fp8 || p.raw != nullptr || p.x_scales == nullptr || !codes_fit(p.rows, p.hidden, p.groups) ||
       p.x_partials == nullptr || p.x_partial_bytes < codes_partial_bytes(p.rows, p.hidden, p.groups) ||
       reinterpret_cast<std::uintptr_t>(p.x_codes) % 16 != 0 || reinterpret_cast<std::uintptr_t>(p.x) % 16 != 0)) {
    return false;
  }
  const int device = current_device();
  const int sms = g_sms[device].load();
  const bool reference = g_reference.load();
  // The frozen up kernel reads the normed rows, and the BF16 activations.
  if (reference && (rebuild || p.act_codes)) return false;
  // GitHub #958, round 4: the tile, 128 rows on the down's codes alone, by the device's plan where the call
  // leaves it (never with x's codes, whose CTAs' slots are a 64-row tile's); whole runs on 64.
  if (p.tile_rows != 0 && p.tile_rows != UpTile::BM && p.tile_rows != UpWideTile::BM) return false;
  if (p.tile_rows == UpWideTile::BM && (!p.act_codes || p.x_codes != nullptr || p.whole_runs)) return false;
  if (p.act_codes && reinterpret_cast<std::uintptr_t>(p.act) % 16 != 0) return false;
  const int32_t tile_rows = p.tile_rows != 0 ? p.tile_rows
                            : p.act_codes && p.x_codes == nullptr && !p.whole_runs && !reference
                                ? launch_plan::hc8_up_rows(card_of(sms), p.rows, p.hidden)
                                : UpTile::BM;
  const int32_t halves = 2 * p.hidden / launch_plan::hc8_up_tile_columns(tile_rows);
  const int32_t count = reference ? reference::up_tiles(p.rows, p.hidden, sms)
                        : p.groups > 0 ? p.groups
                                       : launch_plan::hc8_up_groups(card_of(sms), p.rows, p.hidden, beside_copies(), tile_rows);
  if (count < 1 || count > (p.whole_runs ? halves / 2 : halves)) return false;
  if (format == PromptEightBit::Int8) {
    launch_up_kernel<true>(p, count, tile_rows, reference, stream);
  } else {
    fp8_unit::launch_up(p, count, tile_rows, reference, stream);
  }
  return true;
}

std::size_t int8_scales_offset(int32_t rows, int32_t cols) {
  return aligned256(static_cast<std::size_t>(rows) * cols);
}

std::size_t int8_bytes(int32_t rows, int32_t cols) {
  return int8_scales_offset(rows, cols) + aligned256(static_cast<std::size_t>(rows) * sizeof(float));
}

bool int8_weights(const void *payload, int32_t rows, int32_t cols, void *out, cudaStream_t stream, bool rotated) {
  if (payload == nullptr || out == nullptr || rows <= 0 || cols <= 0 || cols % 16 != 0) return false;
  if (rotated && cols != kUpRank) return false;
  const auto *codes = static_cast<const uint8_t *>(payload);
  const auto *scales = reinterpret_cast<const __nv_bfloat16 *>(codes + aligned256(static_cast<std::size_t>(rows) * cols));
  auto *q = static_cast<int8_t *>(out);
  auto *w_scale = reinterpret_cast<float *>(static_cast<uint8_t *>(out) + int8_scales_offset(rows, cols));
  if (rotated) {
    hc8_int8_weights_rotated_kernel<<<static_cast<uint32_t>(rows), kConvertThreads, 0, stream>>>(codes, scales, q, w_scale);
  } else {
    hc8_int8_weights_kernel<<<static_cast<uint32_t>(rows), kConvertThreads, 0, stream>>>(codes, scales, cols, q, w_scale);
  }
  return true;
}

}  // namespace ignis::flash_next::hc_prompt8
