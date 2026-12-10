// ignis kernel leaf -- the hyper-connection mix's prompt products on INT8 activations, the INT8 copies
// of their weights, and hc_prompt8.h's dispatch (OURS; GitHub #943). Compiled for every architecture
// the build holds: the kernels' one tensor-core form is the s8 x s8 -> s32 MMA, full rate on RTX 30,
// RTX 40 and RTX 50 cards (mk/full-rate-kernels.txt holds them to it on the 86 cubin); the FP8
// kernels are hc_prompt8_fp8.cu's.

#include "hc_prompt8_kernel.cuh"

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

constexpr int kMaxDevices = 64;
// Per device and format (0 FP8, 1 INT8): 0 not prepared, 1 the image is here, 2 it is not.
std::atomic<int> g_state[2][kMaxDevices];
// Per device: its SM count, read at prepare.
std::atomic<int> g_sms[kMaxDevices];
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
  int sms = 0;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess || sms <= 0) {
    (void)cudaGetLastError();
    sms = 1;
  }
  g_sms[device].store(sms);
  const bool ok = format == PromptEightBit::Int8 ? prepare_kernels<true>() : fp8_unit::prepare();
  state.store(ok ? 1 : 2);
  return ok;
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

int32_t down_split(int32_t rows, int32_t rank, int32_t sms) {
  const int32_t base = (rank / DownTile::BN) * ((rows + DownTile::BM - 1) / DownTile::BM);
  int32_t split = 1;
  while (split < kSegments && base * split < sms) split *= 2;
  return split;
}

int32_t up_groups(int32_t rows, int32_t hidden, int32_t sms) {
  const int32_t columns = hidden / (UpTile::BN / 4);
  const int32_t row_tiles = (rows + UpTile::BM - 1) / UpTile::BM;
  return std::max(1, std::min(columns, UpTile::CTAS_PER_SM * std::max(sms, 1) / row_tiles));
}

void set_reference(bool on) { g_reference.store(on); }

bool launch_down(PromptEightBit format, const Down &p, cudaStream_t stream) {
  if (!here(format) || p.streams != 4 || p.rank <= 0 || p.rank % DownTile::BN != 0 ||
      p.width % (kSegments * kBK) != 0 || p.rows <= 0 || p.rows > kMaxRows || p.codes == nullptr || p.scales == nullptr || p.w_codes == nullptr || p.w_scales == nullptr || p.act == nullptr) {
    return false;
  }
  const int device = current_device();
  const int32_t split = p.split > 0 ? p.split : down_split(p.rows, p.rank, g_sms[device].load());
  if ((split & (split - 1)) != 0 || split > kSegments || (split > 1 && p.partials == nullptr) ||
      (p.rank / DownTile::BN) * ((p.rows + DownTile::BM - 1) / DownTile::BM) > kMaxTiles) {
    return false;
  }
  const bool reference = g_reference.load();
  if (format == PromptEightBit::Int8) {
    launch_down_kernel<true>(p, split, reference, stream);
  } else {
    fp8_unit::launch_down(p, split, reference, stream);
  }
  return true;
}

bool launch_up(PromptEightBit format, const Up &p, cudaStream_t stream) {
  if (!here(format) || !takes(4, p.hidden, p.rank, p.rows) || p.act == nullptr || p.w_codes == nullptr ||
      p.w_scales == nullptr || (p.raw == nullptr && (p.normed == nullptr || p.x == nullptr)) ||
      (p.inject_part != nullptr && p.inj == nullptr)) {
    return false;
  }
  const int device = current_device();
  const int sms = g_sms[device].load();
  const bool reference = g_reference.load();
  const int32_t columns = p.hidden / (UpTile::BN / 4);
  const int32_t count = reference ? reference::up_tiles(p.rows, p.hidden, sms)
                        : p.groups > 0 ? p.groups
                                       : up_groups(p.rows, p.hidden, sms);
  if (count < 1 || count > columns) return false;
  if (format == PromptEightBit::Int8) {
    launch_up_kernel<true>(p, count, reference, stream);
  } else {
    fp8_unit::launch_up(p, count, reference, stream);
  }
  return true;
}

std::size_t int8_scales_offset(int32_t rows, int32_t cols) {
  return aligned256(static_cast<std::size_t>(rows) * cols);
}

std::size_t int8_bytes(int32_t rows, int32_t cols) {
  return int8_scales_offset(rows, cols) + aligned256(static_cast<std::size_t>(rows) * sizeof(float));
}

bool int8_weights(const void *payload, int32_t rows, int32_t cols, void *out, cudaStream_t stream) {
  if (payload == nullptr || out == nullptr || rows <= 0 || cols <= 0 || cols % 16 != 0) return false;
  const auto *codes = static_cast<const uint8_t *>(payload);
  const auto *scales = reinterpret_cast<const __nv_bfloat16 *>(codes + aligned256(static_cast<std::size_t>(rows) * cols));
  auto *q = static_cast<int8_t *>(out);
  auto *w_scale = reinterpret_cast<float *>(static_cast<uint8_t *>(out) + int8_scales_offset(rows, cols));
  hc8_int8_weights_kernel<<<static_cast<uint32_t>(rows), kConvertThreads, 0, stream>>>(codes, scales, cols, q, w_scale);
  return true;
}

}  // namespace ignis::flash_next::hc_prompt8
