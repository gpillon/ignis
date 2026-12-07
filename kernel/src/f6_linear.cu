// ignis kernel leaf: the six-bit form of an FP8 row-scale matrix and its linear at decode widths
// (kernel/include/ignis_f6_linear.h) -- OURS (GitHub #881; ADR 0043, no port claim).
//
//   rewrite  the form from the FP8 payload's codes, in place: the rows a block at a time into a
//            staging buffer, then copied back over the codes they came from (a row's form is shorter
//            than its codes, so a block's copy covers only codes already read), one thread a pair of
//            chunks (the two share a shift byte). The rounding is integer arithmetic on the codes'
//            values in units of 2^-12, below which no E4M3 value or step of the form lies.
//   linear   fp8_linear.cu's sized paired GEMV (GitHub #819, #874) on the form: two output rows a
//            warp, one or two warps a CTA, a launch's grid at least the device's SMs where its rows
//            allow; a programmatic dependent of the launch before it, the weights' first batch and
//            scales loaded before its wait and the activations only after it with plain loads, its
//            dependents released once its last weights are loading. MODE 0 up to four segments,
//            MODE 1 SwiGLU's gate and up as four rows of one warp. The rows' sums are f6_rows.cuh's,
//            so each output is the FP8 kernel's on the rounded codes, bit for bit.
//   to_fp8   the rounded E4M3 codes back, one thread a chunk, for a call past the GEMV's widths.

#include "ignis_f6_linear.h"

#include "f6_rows.cuh"
#include "moe_common.cuh"
#include "pdl_launch.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <string>

namespace {

namespace fr = ignis::fp8_rows;
namespace f6 = ignis::f6_rows;

thread_local std::string g_error;

int32_t fail(std::string message) {
  g_error = std::move(message);
  return -1;
}

int32_t check_launch(const char *op) {
  const cudaError_t err = cudaGetLastError();
  return err == cudaSuccess ? 0 : fail(std::string(op) + ": " + cudaGetErrorString(err));
}

std::size_t scale_offset(uint32_t rows, uint32_t cols) { return (static_cast<std::size_t>(rows) * cols + 255) / 256 * 256; }

bool admits(uint32_t rows, uint32_t cols) {
  return rows > 0 && rows % 2 == 0 && rows <= 0x7FFFFFFFu && cols > 0 && cols % IGNIS_F6_COLUMN_STEP == 0 &&
         cols <= IGNIS_F6_MAX_COLS;
}

// ---- the rewrite ------------------------------------------------------------------------------

// A code's magnitude in units of 2^-12 (exact: E4M3's least step is 2^-9).
__device__ __forceinline__ uint32_t units(uint32_t code) {
  const uint32_t e = (code >> 3) & 15u, m = code & 7u;
  return e == 0 ? m << 3 : (8u + m) << (e + 2);
}

// The six bits of `code` in a chunk whose top binade is E (at least -7): sign, ee, m. `unheld` counts
// a value the form cannot hold exactly, which the rounding below never leaves.
__device__ __forceinline__ uint32_t six_bits(uint32_t code, int E, unsigned long long *unheld) {
  const uint32_t v = units(code);
  const uint32_t sign = (code & 0x80u) ? 32u : 0u;
  uint32_t ee = 0, m = 0;
  if (v >= (1u << (E + 10))) {
    const int b = 31 - __clz(static_cast<int>(v)) - 12;  // the value's binade, E - 2..E
    ee = static_cast<uint32_t>(b - E + 3);
    const int low = b + 9;  // the bits below the value's three mantissa bits
    m = (v >> low) - 8u;
    if (ee > 3u || (v & ((1u << low) - 1u)) != 0u) atomicAdd(unheld, 1ull);
  } else {
    // A multiple of the step 2^(E - 5) = 2^(E + 7) units, half to even: 0..8 steps.
    const int sh = E + 7;
    uint32_t q = v >> sh;
    if (sh > 0) {
      const uint32_t rem = v & ((1u << sh) - 1u), half = 1u << (sh - 1);
      q += (rem > half || (rem == half && (q & 1u))) ? 1u : 0u;
    }
    ee = q == 8u ? 1u : 0u;
    m = q == 8u ? 0u : q;
  }
  return sign | (ee << 3) | m;
}

// Rows [row0, row0 + n) of the codes [rows][cols] into their records at `out` (row row0 at out).
__global__ void rewrite_kernel(const uint8_t *__restrict__ codes, int cols, int row0, int n, uint8_t *__restrict__ out,
                               unsigned long long *unheld) {
  const int pairs = cols / 32;
  const std::size_t total = static_cast<std::size_t>(n) * pairs;
  const std::size_t rb = f6::row_bytes(cols);
  for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < total;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const int r = static_cast<int>(i / pairs), jp = static_cast<int>(i % pairs);
    const uint8_t *row = codes + static_cast<std::size_t>(row0 + r) * cols;
    uint8_t *rec = out + static_cast<std::size_t>(r) * rb;
    uint32_t shifts = 0;
    for (int h = 0; h < 2; ++h) {
      const int j = 2 * jp + h;
      const uint4 raw = *reinterpret_cast<const uint4 *>(row + 16 * j);
      const uint8_t *c = reinterpret_cast<const uint8_t *>(&raw);
      uint32_t top = 0;
      for (int i2 = 0; i2 < 16; ++i2) top = max(top, static_cast<uint32_t>(c[i2] & 0x7Fu));
      // The top binade of the chunk's largest code, at least -7 (an all-zero chunk's is -7).
      int E = -7;
      if (top >= 8u) {
        E = static_cast<int>(top >> 3) - 7;
      } else if (top > 0u) {
        E = max(-7, (31 - __clz(static_cast<int>(top))) - 9);
      }
      shifts |= static_cast<uint32_t>(E + 7) << (4 * h);
      uint32_t n0 = 0, n1 = 0, cr = 0;
      for (int k = 0; k < 8; ++k) {
        const uint32_t a = six_bits(c[2 * k], E, unheld), b = six_bits(c[2 * k + 1], E, unheld);
        const int q = k & 3;
        const uint32_t nibs = ((a & 15u) << (4 * q)) | ((b & 15u) << (16 + 4 * q));
        if (k < 4) {
          n0 |= nibs;
        } else {
          n1 |= nibs;
        }
        const int bb = k < 4 ? k : k + 4;
        cr |= (((a >> 4) & 1u) << bb) | (((a >> 5) & 1u) << (bb + 4)) | (((b >> 4) & 1u) << (bb + 16)) |
              (((b >> 5) & 1u) << (bb + 20));
      }
      *reinterpret_cast<uint2 *>(rec + 8 * j) = make_uint2(n0, n1);
      *reinterpret_cast<uint32_t *>(rec + cols / 2 + 4 * j) = cr;
    }
    rec[cols / 4 * 3 + jp] = static_cast<uint8_t>(shifts);
  }
}

// ---- back to E4M3 -----------------------------------------------------------------------------

__global__ void to_fp8_kernel(const uint8_t *__restrict__ form, int rows, int cols, uint8_t *__restrict__ codes) {
  const int chunks = cols / 16;
  const std::size_t total = static_cast<std::size_t>(rows) * chunks;
  const std::size_t rb = f6::row_bytes(cols);
  for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < total;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const std::size_t r = i / chunks;
    const int j = static_cast<int>(i % chunks);
    const uint8_t *rec = form + r * rb;
    f6::Chunk v;
    v.nib = *reinterpret_cast<const uint2 *>(rec + 8 * j);
    v.crumb = *reinterpret_cast<const uint32_t *>(rec + cols / 2 + 4 * j);
    v.shift = rec[cols / 4 * 3 + j / 2];
    float2 w[8];
    f6::decode(v, j, w);
    uint32_t out[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const uint32_t lo = __nv_cvt_float2_to_fp8x2(w[2 * p], __NV_SATFINITE, __NV_E4M3);
      const uint32_t hi = __nv_cvt_float2_to_fp8x2(w[2 * p + 1], __NV_SATFINITE, __NV_E4M3);
      out[p] = (lo & 0xFFFFu) | (hi << 16);
    }
    *reinterpret_cast<uint4 *>(codes + r * cols + 16 * j) = make_uint4(out[0], out[1], out[2], out[3]);
  }
}

// ---- the linear -------------------------------------------------------------------------------

constexpr int kPairRows = 2;
constexpr int kPairWarps = 2;

struct F6Weight {
  const uint8_t *rows;
  const __nv_bfloat16 *scales;
};

F6Weight f6_weight(const void *payload, uint32_t rows, uint32_t cols) {
  const auto *p = static_cast<const uint8_t *>(payload);
  return F6Weight{p, reinterpret_cast<const __nv_bfloat16 *>(p + scale_offset(rows, cols))};
}

struct Segments {
  F6Weight w[IGNIS_FP8_MAX_SEGMENTS];
  int first[IGNIS_FP8_MAX_SEGMENTS + 1];
  void *y[IGNIS_FP8_MAX_SEGMENTS];
  int count;
};

// fp8_gemv_paired_sized_kernel on the form: CHUNKS (1, 2, 4 or 8) bounds a lane's chunks
// (cols <= CHUNKS * 512).
template <int MODE, int TOK, int CHUNKS>
__global__ void __launch_bounds__(kPairWarps * 32)
    f6_gemv_kernel(const __nv_bfloat16 *__restrict__ x, int cols, const __grid_constant__ Segments s, F6Weight up,
                   int y_f32) {
  const int lane = threadIdx.x & 31;
  const int row = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * kPairRows;
  if (row >= s.first[s.count]) return;
  // The rows' segment, by constant indices only (kPairRows divides every segment's rows).
  F6Weight w = s.w[0];
  void *y = s.y[0];
  int first = 0, rows = s.first[1];
#pragma unroll
  for (int j = 1; j < IGNIS_FP8_MAX_SEGMENTS; ++j) {
    if (j < s.count && row >= s.first[j]) {
      w = s.w[j];
      y = s.y[j];
      first = s.first[j];
      rows = s.first[j + 1] - s.first[j];
    }
  }
  const int r0 = row - first;
  constexpr int kRows = MODE == 0 ? kPairRows : 2 * kPairRows;
  constexpr int kBatch = fr::batch_chunks(kRows, CHUNKS);
  const std::size_t rb = f6::row_bytes(cols);
  const uint8_t *rows_at[kRows];
#pragma unroll
  for (int i = 0; i < kRows; ++i) {
    rows_at[i] = (MODE == 1 && i >= kPairRows ? up.rows : w.rows) + static_cast<std::size_t>(r0 + i % kPairRows) * rb;
  }
  // The first batch of weights and the row's scales, before the wait: neither is the producer's.
  f6::Chunk v[kRows][kBatch];
  f6::load_batch(rows_at, cols, lane, 0, v);
  const bool holds = lane < kPairRows * TOK;
  const int rr = holds ? lane / TOK : 0;
  const int t = lane - rr * TOK;
  const int r = r0 + rr;
  const float scale = __bfloat162float(w.scales[r]);
  const float up_scale = MODE == 1 ? __bfloat162float(up.scales[r]) : 0.0f;
  fr::hold();
  ignis::pdl::wait();
  if constexpr (kBatch >= CHUNKS) ignis::pdl::launch_dependents();
  float acc[kRows][TOK];
  fr::start(acc);
  f6::accumulate<false>(v, x, cols, lane, 0, acc);
#pragma unroll
  for (int j0 = kBatch; j0 < CHUNKS; j0 += kBatch) {
    f6::load_batch(rows_at, cols, lane, j0, v);
    if (j0 + kBatch >= CHUNKS) ignis::pdl::launch_dependents();
    fr::hold();
    f6::accumulate<false>(v, x, cols, lane, j0, acc);
  }
  fr::finish(acc);
  if (!holds) return;
  const std::size_t at = static_cast<std::size_t>(t) * rows + r;
  if constexpr (MODE == 0) {
    const float val = fr::pick(acc, lane) * scale;
    if (y_f32) {
      static_cast<float *>(y)[at] = val;
    } else {
      static_cast<__nv_bfloat16 *>(y)[at] = __float2bfloat16_rn(val);
    }
  } else {
    float g = 0.0f, u = 0.0f;
#pragma unroll
    for (int i = 0; i < kPairRows; ++i)
#pragma unroll
      for (int k = 0; k < TOK; ++k) {
        g = i == rr && k == t ? acc[i][k] : g;
        u = i == rr && k == t ? acc[kPairRows + i][k] : u;
      }
    g *= scale;
    u *= up_scale;
    static_cast<__nv_bfloat16 *>(y)[at] = __float2bfloat16_rn(ignis_moe::silu(g) * u);
  }
}

// A lane's chunk bound for `cols` (a multiple of 512, at most 4096).
int chunks_for(uint32_t cols) {
  const uint32_t need = cols / 512;
  return need <= 1 ? 1 : need <= 2 ? 2 : need <= 4 ? 4 : 8;
}

constexpr int kSmDevices = 64;
std::atomic<int> g_sms[kSmDevices];

int sm_count() {
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= kSmDevices) return 0;
  int sms = g_sms[device].load(std::memory_order_relaxed);
  if (sms == 0 && cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) == cudaSuccess) {
    g_sms[device].store(sms, std::memory_order_relaxed);
  }
  return sms;
}

template <int MODE, int TOK>
cudaError_t launch_tok(int chunks, dim3 grid, dim3 block, cudaStream_t st, const __nv_bfloat16 *x, int cols,
                       const Segments &s, F6Weight up, int y_f32) {
  switch (chunks) {
  case 1: return ignis::pdl::launch(f6_gemv_kernel<MODE, TOK, 1>, grid, block, 0, st, true, x, cols, s, up, y_f32);
  case 2: return ignis::pdl::launch(f6_gemv_kernel<MODE, TOK, 2>, grid, block, 0, st, true, x, cols, s, up, y_f32);
  case 4: return ignis::pdl::launch(f6_gemv_kernel<MODE, TOK, 4>, grid, block, 0, st, true, x, cols, s, up, y_f32);
  default: return ignis::pdl::launch(f6_gemv_kernel<MODE, TOK, 8>, grid, block, 0, st, true, x, cols, s, up, y_f32);
  }
}

// Two warps a CTA where that leaves no SM idle, else one (fp8_linear.cu's launch_sized).
template <int MODE>
int32_t launch(const char *op, int tokens, cudaStream_t st, const __nv_bfloat16 *x, int cols, const Segments &s,
               F6Weight up, int y_f32) {
  const int warps = s.first[s.count] / kPairRows;
  const int per_cta = (warps + kPairWarps - 1) / kPairWarps >= sm_count() ? kPairWarps : 1;
  const dim3 grid(static_cast<unsigned>((warps + per_cta - 1) / per_cta)), block(static_cast<unsigned>(per_cta * 32));
  const int chunks = chunks_for(static_cast<uint32_t>(cols));
  cudaError_t err = cudaSuccess;
  switch (tokens) {
  case 1: err = launch_tok<MODE, 1>(chunks, grid, block, st, x, cols, s, up, y_f32); break;
  case 2: err = launch_tok<MODE, 2>(chunks, grid, block, st, x, cols, s, up, y_f32); break;
  case 3: err = launch_tok<MODE, 3>(chunks, grid, block, st, x, cols, s, up, y_f32); break;
  case 4: err = launch_tok<MODE, 4>(chunks, grid, block, st, x, cols, s, up, y_f32); break;
  case 5: err = launch_tok<MODE, 5>(chunks, grid, block, st, x, cols, s, up, y_f32); break;
  case 6: err = launch_tok<MODE, 6>(chunks, grid, block, st, x, cols, s, up, y_f32); break;
  case 7: err = launch_tok<MODE, 7>(chunks, grid, block, st, x, cols, s, up, y_f32); break;
  default: err = launch_tok<MODE, 8>(chunks, grid, block, st, x, cols, s, up, y_f32); break;
  }
  if (err != cudaSuccess) return fail(std::string(op) + ": " + cudaGetErrorString(err));
  return check_launch(op);
}

int32_t validate(const char *op, uint32_t rows, uint32_t cols, uint32_t tokens, const void *y) {
  if (y == nullptr) return fail(std::string(op) + ": NULL pointer");
  if ((reinterpret_cast<uintptr_t>(y) & 7) != 0) return fail(std::string(op) + ": the output must be 8-byte aligned");
  if (!admits(rows, cols)) {
    return fail(std::string(op) + ": [" + std::to_string(rows) + "][" + std::to_string(cols) +
                "] has no six-bit form (rows positive and even, cols a positive multiple of 512 up to 4096)");
  }
  if (tokens == 0 || tokens > IGNIS_F6_MAX_TOKENS) {
    return fail(std::string(op) + ": the GEMV route's 1.." + std::to_string(IGNIS_F6_MAX_TOKENS) + " tokens");
  }
  return 0;
}

}  // namespace

extern "C" int32_t ignis_f6_admits(uint32_t rows, uint32_t cols) { return admits(rows, cols) ? 1 : 0; }

extern "C" int32_t ignis_f6_rewrite(void *payload, uint32_t rows, uint32_t cols, uint64_t *unheld) {
  const char *op = "ignis_f6_rewrite";
  if (unheld != nullptr) *unheld = 0;
  if (payload == nullptr) return fail(std::string(op) + ": NULL pointer");
  if (!admits(rows, cols)) {
    return fail(std::string(op) + ": [" + std::to_string(rows) + "][" + std::to_string(cols) +
                "] has no six-bit form (rows positive and even, cols a positive multiple of 512 up to 4096)");
  }
  if (reinterpret_cast<uintptr_t>(payload) & 15) return fail(std::string(op) + ": the payload must be 16-byte aligned");
  const std::size_t rb = f6::row_bytes(static_cast<int>(cols));
  const int block_rows = static_cast<int>(std::max<std::size_t>(2, (std::size_t{8} << 20) / rb) / 2 * 2);
  const int n = std::min(block_rows, static_cast<int>(rows));
  uint8_t *staging = nullptr;
  unsigned long long *count = nullptr;
  cudaError_t err = cudaMalloc(&staging, static_cast<std::size_t>(n) * rb + 256);
  if (err != cudaSuccess) return fail(std::string(op) + ": the staging buffer: " + cudaGetErrorString(err));
  count = reinterpret_cast<unsigned long long *>(staging + static_cast<std::size_t>(n) * rb);
  auto *p = static_cast<uint8_t *>(payload);
  err = cudaMemset(count, 0, sizeof(unsigned long long));
  for (int row0 = 0; err == cudaSuccess && row0 < static_cast<int>(rows); row0 += n) {
    const int m = std::min(n, static_cast<int>(rows) - row0);
    const unsigned grid = static_cast<unsigned>(std::min<std::size_t>(4096, (static_cast<std::size_t>(m) * cols / 32 + 255) / 256));
    rewrite_kernel<<<grid, 256>>>(p, static_cast<int>(cols), row0, m, staging, count);
    err = cudaGetLastError();
    // The block's records over codes this block or an earlier one has read: record r0 + m ends at
    // (r0 + m) * rb, short of the next block's first code at (r0 + m) * cols.
    if (err == cudaSuccess) {
      err = cudaMemcpyAsync(p + static_cast<std::size_t>(row0) * rb, staging, static_cast<std::size_t>(m) * rb,
                            cudaMemcpyDeviceToDevice, nullptr);
    }
  }
  unsigned long long bad = 0;
  if (err == cudaSuccess) err = cudaMemcpy(&bad, count, sizeof(bad), cudaMemcpyDeviceToHost);
  const cudaError_t freed = cudaFree(staging);
  if (err == cudaSuccess) err = freed;
  if (err != cudaSuccess) return fail(std::string(op) + ": " + cudaGetErrorString(err));
  if (unheld != nullptr) *unheld = bad;
  if (bad != 0) return fail(std::string(op) + ": " + std::to_string(bad) + " codes the six-bit form does not hold");
  return 0;
}

extern "C" int32_t ignis_f6_linear_grouped(const ignis_fp8_segment *segments, uint32_t count, uint32_t cols,
                                           const void *x, uint32_t tokens, uint32_t y_f32, void *stream) {
  const char *op = "ignis_f6_linear_grouped";
  if (segments == nullptr || x == nullptr) return fail(std::string(op) + ": NULL pointer");
  if (count == 0 || count > IGNIS_FP8_MAX_SEGMENTS) {
    return fail(std::string(op) + ": 1.." + std::to_string(IGNIS_FP8_MAX_SEGMENTS) + " segments");
  }
  if (reinterpret_cast<uintptr_t>(x) & 15) return fail(std::string(op) + ": x must be 16-byte aligned");
  Segments s{};
  s.count = static_cast<int>(count);
  int first = 0;
  for (uint32_t i = 0; i < count; ++i) {
    const ignis_fp8_segment &seg = segments[i];
    if (seg.weight == nullptr) return fail(std::string(op) + ": NULL pointer");
    if (validate(op, seg.rows, cols, tokens, seg.y) != 0) return -1;
    if (reinterpret_cast<uintptr_t>(seg.weight) & 15) return fail(std::string(op) + ": every weight must be 16-byte aligned");
    s.w[i] = f6_weight(seg.weight, seg.rows, cols);
    s.y[i] = seg.y;
    s.first[i] = first;
    first += static_cast<int>(seg.rows);
  }
  s.first[count] = first;
  return launch<0>(op, static_cast<int>(tokens), static_cast<cudaStream_t>(stream), static_cast<const __nv_bfloat16 *>(x),
                   static_cast<int>(cols), s, s.w[0], y_f32 ? 1 : 0);
}

extern "C" int32_t ignis_f6_linear_swiglu(const void *gate, const void *up, uint32_t rows, uint32_t cols, const void *x,
                                          uint32_t tokens, void *h, void *stream) {
  const char *op = "ignis_f6_linear_swiglu";
  if (gate == nullptr || up == nullptr || x == nullptr) return fail(std::string(op) + ": NULL pointer");
  if (validate(op, rows, cols, tokens, h) != 0) return -1;
  if ((reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(up) | reinterpret_cast<uintptr_t>(x)) & 15) {
    return fail(std::string(op) + ": weights and x must be 16-byte aligned");
  }
  Segments s{};
  s.count = 1;
  s.w[0] = f6_weight(gate, rows, cols);
  s.y[0] = h;
  s.first[0] = 0;
  s.first[1] = static_cast<int>(rows);
  return launch<1>(op, static_cast<int>(tokens), static_cast<cudaStream_t>(stream), static_cast<const __nv_bfloat16 *>(x),
                   static_cast<int>(cols), s, f6_weight(up, rows, cols), 0);
}

extern "C" int32_t ignis_f6_to_fp8(const void *form, uint32_t rows, uint32_t cols, void *fp8, void *stream) {
  const char *op = "ignis_f6_to_fp8";
  if (form == nullptr || fp8 == nullptr) return fail(std::string(op) + ": NULL pointer");
  if (!admits(rows, cols)) {
    return fail(std::string(op) + ": [" + std::to_string(rows) + "][" + std::to_string(cols) + "] has no six-bit form");
  }
  if ((reinterpret_cast<uintptr_t>(form) | reinterpret_cast<uintptr_t>(fp8)) & 15) {
    return fail(std::string(op) + ": both payloads must be 16-byte aligned");
  }
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  const std::size_t codes = static_cast<std::size_t>(rows) * cols, scales_at = scale_offset(rows, cols);
  auto *out = static_cast<uint8_t *>(fp8);
  const auto *in = static_cast<const uint8_t *>(form);
  cudaError_t err = cudaSuccess;
  if (scales_at > codes) err = cudaMemsetAsync(out + codes, 0, scales_at - codes, st);
  if (err == cudaSuccess) {
    err = cudaMemcpyAsync(out + scales_at, in + scales_at, static_cast<std::size_t>(rows) * 2, cudaMemcpyDeviceToDevice, st);
  }
  if (err != cudaSuccess) return fail(std::string(op) + ": " + cudaGetErrorString(err));
  const unsigned grid = static_cast<unsigned>(std::min<std::size_t>(8192, (codes / 16 + 255) / 256));
  to_fp8_kernel<<<grid, 256, 0, st>>>(in, static_cast<int>(rows), static_cast<int>(cols), out);
  return check_launch(op);
}

extern "C" const char *ignis_f6_linear_last_error(void) { return g_error.c_str(); }
