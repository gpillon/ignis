// ignis kernel leaf: the FP8 row-scale linear for a verify call of 1 to 64 tokens (GitHub #987: within the
// GEMV route's 8 tokens too, for the loads that name it there), on the
// BF16 tensor cores -- OURS (kernel/include/ignis_fp8_linear.h, ignis_fp8_linear_verify; GitHub #983).
// Every card runs it, an RTX 30 or RTX 40 too, where its fp32 accumulator is half rate: an exception to the
// full-rate rule (mk/full-rate-kernels.txt), since its time is the weights'.
//
// A call of 9 to 64 tokens is bound by how fast its weights arrive, not by its products. The GEMV reads
// every weight again for each 8 tokens, and within 8 takes each token's products on the scalar cores, its
// time growing with every token (an RTX 3090: a round of 8 rows 27.8 ms, 19.4 with these products and the
// mixes' in one launch each); the tiled tensor-core route cuts tiles for a prompt chunk's
// thousands of tokens and stages them through shared memory. Here a warp is 16 output rows (a SwiGLU's 8
// gate and 8 up rows) by up to 16 tokens over every column, and shares nothing with another:
//
//   the codes  asked for 512 columns ahead (kBatch chunks of 64), before the launch waits for the writer
//              of x, and widened to BF16 once for all of the warp's tokens, in registers. An E4M3 code's
//              magnitude bits, placed in a BF16, are its value times 2^-120, subnormal codes included, so
//              one BF16 multiply by 2^120 widens two of them, exactly.
//   x          read straight from the L1, a chunk ahead, in the order in which a lane's share of 64
//              columns is 16 contiguous codes and 16 contiguous activations. The launch before may
//              write it: coherent loads after the wait, through a pointer that is not __restrict__
//              (ptxas may move a non-coherent one above the wait).
//
// A matrix whose warps would leave SMs idle takes one or two warps a CTA in place of four, so they span
// the card (launch_plan.h, verify_shape). A product of an E4M3 and a BF16 is exact in the MMA; only the fp32 accumulation rounds, in an
// order of its own: not the GEMV's bits. An output depends on its own token alone and is summed in the
// same order wherever the token sits, so a row's bits are the same in any call of this route, whatever
// its tokens and its segments (test_fp8_linear).
#include "fp8_linear_internal.cuh"
#include "ignis_fp8_linear.h"
#include "launch_plan.h"
#include "moe_common.cuh"
#include "pdl_launch.cuh"
#include "process_environment.h"

#include <atomic>
#include <stdexcept>
#include <string>

namespace ignis_moe {
namespace {

constexpr int kTokens = ignis::launch_plan::kVerifyWarpTokens;      // a warp's
constexpr int kTiles = kTokens / 8;                                 // its MMAs' B operands
constexpr int kChunk = 64;                                          // the columns of a lane quad's 16 contiguous codes a lane
constexpr int kBatch = 8;                                           // the chunks whose codes are asked for together
constexpr int kMaxWarps = ignis::launch_plan::kVerifyWarpsPerCta;   // a CTA's

static_assert(kBatch * kChunk == IGNIS_FP8_VERIFY_COLUMNS, "a call's columns are whole batches");

__host__ __device__ constexpr int warp_rows(bool swiglu) { return swiglu ? 8 : 16; }  // a SwiGLU's: of gate, and as many of up

struct VerifySegments {
  Fp8Weight w[IGNIS_FP8_MAX_SEGMENTS];
  void *y[IGNIS_FP8_MAX_SEGMENTS];
  int first[IGNIS_FP8_MAX_SEGMENTS + 1];  // the segments' first rows in the launch; first[count] = all
  int count;
};
static_assert(sizeof(VerifySegments) == IGNIS_FP8_MAX_SEGMENTS * (sizeof(Fp8Weight) + sizeof(void *)) +
                                            (IGNIS_FP8_MAX_SEGMENTS + 2) * sizeof(int),
              "no padding: every byte of a captured node is the call's");

// Two E4M3 codes in the low bytes of the halves as two BF16.
__device__ __forceinline__ uint32_t widen(uint32_t codes) {
  const uint32_t small = (codes & 0x007F007Fu) << 4 | (codes & 0x00800080u) << 8;
  uint32_t d;
  // Times 2^120 plus -0, in both halves: the product alone, as an fma since a BF16 mul starts at sm_90.
  asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(small), "r"(0x7B807B80u), "r"(0x80008000u));
  return d;
}

// Bytes 0 and 1 of `w`, or 2 and 3, into the low bytes of the halves.
__device__ __forceinline__ uint32_t spread(uint32_t w, bool high) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(w), "r"(0u), "r"(high ? 0x4342u : 0x4140u));
  return d;
}

__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t word(const uint4 &v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

// A lane's share of chunk `chunk` of x for the warp's tokens from t0; a tile's tokens past the call's
// read its last one, and nothing is written for them.
__device__ __forceinline__ void load_x(const __nv_bfloat16 *x, int cols, int tokens, int t0, int chunk, int lane,
                                       uint4 (&v)[kTiles][2]) {
#pragma unroll
  for (int j = 0; j < kTiles; ++j) {
    const int t = t0 + 8 * j + (lane >> 2);
    const auto *at = reinterpret_cast<const uint4 *>(x + static_cast<size_t>(t < tokens ? t : tokens - 1) * cols +
                                                     kChunk * chunk + 16 * (lane & 3));
    v[j][0] = at[0];
    v[j][1] = at[1];
  }
}

template <bool kSwiglu>
__global__ void __launch_bounds__(kMaxWarps * 32)
    fp8_verify_kernel(const __nv_bfloat16 *x, int cols, int tokens, int groups, int y_f32,
                      const __grid_constant__ VerifySegments s, Fp8Weight up) {
  constexpr int kRows = warp_rows(kSwiglu);
  ignis::pdl::launch_dependents();
  const int lane = threadIdx.x & 31;
  const int unit = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int row = unit / groups * kRows;
  const int t0 = unit % groups * kTokens;
  if (row >= s.first[s.count]) return;
  Fp8Weight w = s.w[0];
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
  const int g = lane >> 2, c = lane & 3;
  const int r0 = row - first + g, r1 = kSwiglu ? r0 : r0 + 8;
  const uint8_t *at0 = w.codes + static_cast<size_t>(r0) * cols + 16 * c;
  const uint8_t *at1 = (kSwiglu ? up.codes : w.codes) + static_cast<size_t>(r1) * cols + 16 * c;
  const float s0 = __bfloat162float(w.scales[r0]), s1 = __bfloat162float((kSwiglu ? up.scales : w.scales)[r1]);
  const int chunks = cols / kChunk;
  uint4 codes[kBatch][2];
#pragma unroll
  for (int j = 0; j < kBatch; ++j) {
    codes[j][0] = __ldg(reinterpret_cast<const uint4 *>(at0 + kChunk * j));
    codes[j][1] = __ldg(reinterpret_cast<const uint4 *>(at1 + kChunk * j));
  }
  ignis::pdl::wait();
  float acc[kTiles][4];
#pragma unroll
  for (int j = 0; j < kTiles; ++j)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[j][i] = 0.0f;
  uint4 next[kTiles][2];
  load_x(x, cols, tokens, t0, 0, lane, next);
  for (int b = 0; b < chunks; b += kBatch) {
    if (b != 0) {
#pragma unroll
      for (int j = 0; j < kBatch; ++j) {
        codes[j][0] = __ldg(reinterpret_cast<const uint4 *>(at0 + kChunk * (b + j)));
        codes[j][1] = __ldg(reinterpret_cast<const uint4 *>(at1 + kChunk * (b + j)));
      }
    }
#pragma unroll
    for (int j = 0; j < kBatch; ++j) {
      uint4 now[kTiles][2];
#pragma unroll
      for (int i = 0; i < kTiles; ++i) {
        now[i][0] = next[i][0];
        now[i][1] = next[i][1];
      }
      if (b + j + 1 < chunks) load_x(x, cols, tokens, t0, b + j + 1, lane, next);
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        const uint32_t c0 = word(codes[j][0], st), c1 = word(codes[j][1], st);
        const uint32_t a[4] = {widen(spread(c0, false)), widen(spread(c1, false)), widen(spread(c0, true)),
                               widen(spread(c1, true))};
#pragma unroll
        for (int i = 0; i < kTiles; ++i) {
          const uint4 &v = now[i][st / 2];
          mma(acc[i], a, st % 2 ? v.z : v.x, st % 2 ? v.w : v.y);
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < kTiles; ++i) {
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int t = t0 + 8 * i + 2 * c + q;
      if (t >= tokens) continue;
      const size_t at = static_cast<size_t>(t) * rows;
      const float v0 = acc[i][q] * s0, v1 = acc[i][2 + q] * s1;
      if constexpr (kSwiglu) {
        static_cast<__nv_bfloat16 *>(y)[at + r0] = __float2bfloat16_rn(silu(v0) * v1);
      } else if (y_f32) {
        static_cast<float *>(y)[at + r0] = v0;
        static_cast<float *>(y)[at + r1] = v1;
      } else {
        static_cast<__nv_bfloat16 *>(y)[at + r0] = __float2bfloat16_rn(v0);
        static_cast<__nv_bfloat16 *>(y)[at + r1] = __float2bfloat16_rn(v1);
      }
    }
  }
}

std::atomic<bool> g_here[kMaxDevices];
std::atomic<uint64_t> g_launches{0};

bool verify_here() {
  int device = 0;
  return cudaGetDevice(&device) == cudaSuccess && device >= 0 && device < kMaxDevices && g_here[device].load();
}

int32_t launch(const char *op, const ignis_fp8_segment *segments, uint32_t count, const void *up, uint32_t cols,
               const void *x, uint32_t tokens, uint32_t y_f32, void *stream) {
  if (segments == nullptr || x == nullptr) return fail(std::string(op) + ": NULL pointer");
  if (count == 0 || count > IGNIS_FP8_MAX_SEGMENTS) {
    return fail(std::string(op) + ": 1.." + std::to_string(IGNIS_FP8_MAX_SEGMENTS) + " segments");
  }
  if (tokens < 1 || tokens > IGNIS_FP8_VERIFY_MAX_TOKENS) {
    return fail(std::string(op) + ": 1.." + std::to_string(IGNIS_FP8_VERIFY_MAX_TOKENS) + " tokens");
  }
  if (cols == 0 || cols % IGNIS_FP8_VERIFY_COLUMNS != 0) {
    return fail(std::string(op) + ": cols must be a positive multiple of " + std::to_string(IGNIS_FP8_VERIFY_COLUMNS));
  }
  if (reinterpret_cast<uintptr_t>(x) & 15) return fail(std::string(op) + ": x must be 16-byte aligned");
  if (!verify_here()) return fail(std::string(op) + ": this load runs no verify route (ignis_fp8_linear_verify_here)");
  VerifySegments s{};
  for (uint32_t i = 0; i < count; ++i) {
    const ignis_fp8_segment &seg = segments[i];
    if (seg.weight == nullptr || seg.y == nullptr) return fail(std::string(op) + ": NULL pointer");
    if (seg.rows == 0 || seg.rows % 16 != 0) return fail(std::string(op) + ": rows must be a positive multiple of 16");
    if (reinterpret_cast<uintptr_t>(seg.weight) & 15) return fail(std::string(op) + ": every weight must be 16-byte aligned");
    if (reinterpret_cast<uintptr_t>(seg.y) & 7) return fail(std::string(op) + ": every y must be 8-byte aligned");
    s.w[i] = fp8_weight(seg.weight, seg.rows, cols);
    s.y[i] = seg.y;
    s.first[i + 1] = s.first[i] + static_cast<int>(seg.rows);
  }
  s.count = static_cast<int>(count);
  ignis::launch_plan::DeviceRecord card;
  if (const char *why = ignis::launch_plan::current_device_record(&card)) return fail(std::string(op) + ": " + why);
  const ignis::launch_plan::VerifyShape shape =
      ignis::launch_plan::verify_shape(card, s.first[count], warp_rows(up != nullptr), static_cast<int32_t>(tokens));
  const dim3 grid(static_cast<unsigned>(shape.ctas)), block(static_cast<unsigned>(32 * shape.warps_per_cta));
  const cudaError_t err = ignis::pdl::launch(
      up != nullptr ? fp8_verify_kernel<true> : fp8_verify_kernel<false>, grid, block, 0, static_cast<cudaStream_t>(stream),
      true, static_cast<const __nv_bfloat16 *>(x), static_cast<int>(cols), static_cast<int>(tokens), shape.token_groups,
      static_cast<int>(y_f32 != 0), s, up != nullptr ? fp8_weight(up, segments[0].rows, cols) : s.w[0]);
  if (err != cudaSuccess) return fail(std::string(op) + ": " + cudaGetErrorString(err));
  g_launches.fetch_add(1, std::memory_order_relaxed);
  return check_launch(op);
}

}  // namespace

int32_t fp8_verify_prepare(int device) {
  bool here = false;
  try {
    here = ignis::fp8_verify_route();
  } catch (const std::invalid_argument &e) {
    return fail(std::string("fp8_verify_prepare: ") + e.what());
  }
  g_here[device].store(here);
  return 0;
}

}  // namespace ignis_moe

extern "C" int32_t ignis_fp8_linear_verify_here(void) { return ignis_moe::verify_here() ? 1 : 0; }

extern "C" uint64_t ignis_fp8_linear_verify_launches(void) {
  return ignis_moe::g_launches.load(std::memory_order_relaxed);
}

extern "C" int32_t ignis_fp8_linear_verify(const ignis_fp8_segment *segments, uint32_t count, uint32_t cols, const void *x,
                                           uint32_t tokens, uint32_t y_f32, void *stream) {
  return ignis_moe::launch("ignis_fp8_linear_verify", segments, count, nullptr, cols, x, tokens, y_f32, stream);
}

extern "C" int32_t ignis_fp8_linear_verify_swiglu(const void *gate, const void *up, uint32_t rows, uint32_t cols,
                                                  const void *x, uint32_t tokens, void *h, void *stream) {
  const char *op = "ignis_fp8_linear_verify_swiglu";
  if (up == nullptr) return ignis_moe::fail(std::string(op) + ": NULL pointer");
  if (reinterpret_cast<uintptr_t>(up) & 15) return ignis_moe::fail(std::string(op) + ": every weight must be 16-byte aligned");
  const ignis_fp8_segment s{gate, rows, h};
  return ignis_moe::launch(op, &s, 1, up, cols, x, tokens, 0, stream);
}
