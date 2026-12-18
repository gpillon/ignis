// ignis kernel leaf: the six-bit form's row sums at decode widths -- OURS (GitHub #881; ADR 0043).
//
// ignis_f6_linear.h's form, read as ../fp8_gemv_rows.cuh reads the FP8 row-scale payload: a warp holds
// R output rows, lane l sums its 16-code chunks l, l + 32, ... (< cols / 16) of each row in that order,
// the 16 products of a chunk in order as fmaf of the fp32 weight and the fp32 activation, then the xor
// butterfly 16, 8, 4, 2, 1 (fp8_rows::finish and fp8_rows::pick, which this header reuses). A chunk's
// weights decode to the E4M3 values the FP8 route widens from the rounded codes, exactly, so every
// output is the FP8 row sums' on those codes, bit for bit. The same steps as fp8_rows: start, then per
// batch of fp8_rows::batch_chunks chunks load_batch, hold, accumulate; then finish.

#pragma once

#include "fp8_gemv_rows.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>

namespace ignis::f6_rows {

// A row's bytes in the form: 25 per 32 columns.
__host__ __device__ constexpr std::size_t row_bytes(int cols) { return static_cast<std::size_t>(cols) / 32 * 25; }

// One chunk as loaded: its two nibble words, its crumb word and the byte holding its shift.
struct Chunk {
  uint2 nib;
  uint32_t crumb;
  uint32_t shift;  // the shift byte; chunk j's four bits are its low nibble for an even j
};

// Lane `lane`'s chunks j0 .. j0 + U - 1 of each row (row r's record at rows[r]), chunk j at lane + 32 j;
// a chunk past the row is not loaded.
template <int R, int U>
__device__ __forceinline__ void load_batch(const uint8_t *const (&rows)[R], int cols, int lane, int j0,
                                           Chunk (&v)[R][U]) {
  const int chunks = cols / 16;
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int c = lane + 32 * (j0 + u);
      if (c < chunks) {
        v[r][u].nib = __ldcs(reinterpret_cast<const uint2 *>(rows[r]) + c);
        v[r][u].crumb = __ldcs(reinterpret_cast<const uint32_t *>(rows[r] + cols / 2) + c);
        v[r][u].shift = __ldcs(rows[r] + cols / 4 * 3 + c / 2);
      } else {
        v[r][u] = Chunk{make_uint2(0u, 0u), 0u, 0u};
      }
    }
}

// Chunk `c`'s 16 weights as fp32, pair p = codes 2p and 2p + 1: each code pair to an FP16 pair (the
// code's sign at bit 15, its ee at bits 11..10 and its m at 9..7: (1 + m / 8) 2^(ee - 15), or for ee
// 0 the subnormal m / 8 2^-14), widened exactly, times 2^(E + 12), exactly (a power of two, every
// product a normal fp32 of at most 448).
__device__ __forceinline__ void decode(const Chunk &v, int c, float2 (&w)[8]) {
  const uint32_t s = (c & 1) ? (v.shift >> 4) & 15u : v.shift & 15u;
  const float scale = __uint_as_float((s + 132u) << 23);
#pragma unroll
  for (int p = 0; p < 8; ++p) {
    const uint32_t n = p < 4 ? v.nib.x : v.nib.y;
    const int q = p & 3;
    const uint32_t nibs = (q == 0 ? n << 7 : q == 1 ? n << 3 : q == 2 ? n >> 1 : n >> 5) & 0x07800780u;
    const int b = p < 4 ? p : p + 4;
    const uint32_t crumbs = (v.crumb << (11 - b)) & 0x88008800u;
    const uint32_t bits = nibs | crumbs;
    const float2 f = __half22float2(*reinterpret_cast<const __half2 *>(&bits));
    w[p] = make_float2(f.x * scale, f.y * scale);
  }
}

// Chunk `c`'s 16 codes as E4M3 (the bytes ignis_f6_to_fp8 writes; GitHub #957, round 3: the persistent
// W8A8 GEMM's loaders write the same): decode's values, each pair converted round to nearest even with
// satfinite, code k at byte k.
__device__ __forceinline__ uint4 to_e4m3(const Chunk &v, int c) {
  float2 w[8];
  decode(v, c, w);
  uint32_t out[4];
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const uint32_t lo = __nv_cvt_float2_to_fp8x2(w[2 * p], __NV_SATFINITE, __NV_E4M3);
    const uint32_t hi = __nv_cvt_float2_to_fp8x2(w[2 * p + 1], __NV_SATFINITE, __NV_E4M3);
    out[p] = (lo & 0xFFFFu) | (hi << 16);
  }
  return make_uint4(out[0], out[1], out[2], out[3]);
}

// to_e4m3's codes with the scaling in FP16 (GitHub #957, round 3: fewer instructions for the persistent
// GEMM's loaders): a code pair's FP16 pair (decode's bits) times 2^8 and then 2^(s - 3), both exact (every
// product an FP16 normal or the code's signed zero, at most 480, at least 2^-12), then converted to E4M3
// round to nearest even with satfinite. The same real values as decode's fp32 ones, so the same codes:
// ignis_kernel_flash_next_prompt_fp8_test compares the two on every code at every shift and place.
__device__ __forceinline__ uint4 to_e4m3_f16(const Chunk &v, int c) {
  const uint32_t s = (c & 1) ? (v.shift >> 4) & 15u : v.shift & 15u;
  const uint32_t scale_bits = ((s + 12u) << 10) * 0x10001u;  // 2^(s - 3) in both halves
  const __half2 scale = *reinterpret_cast<const __half2 *>(&scale_bits);
  const uint32_t k256_bits = 0x5C005C00u;                     // 2^8 in both halves
  const __half2 k256 = *reinterpret_cast<const __half2 *>(&k256_bits);
  uint32_t out[4];
#pragma unroll
  for (int p = 0; p < 8; ++p) {
    const uint32_t n = p < 4 ? v.nib.x : v.nib.y;
    const int q = p & 3;
    const uint32_t nibs = (q == 0 ? n << 7 : q == 1 ? n << 3 : q == 2 ? n >> 1 : n >> 5) & 0x07800780u;
    const int b = p < 4 ? p : p + 4;
    const uint32_t crumbs = (v.crumb << (11 - b)) & 0x88008800u;
    const uint32_t bits = nibs | crumbs;
    const __half2 h = __hmul2(__hmul2(*reinterpret_cast<const __half2 *>(&bits), k256), scale);
    uint16_t pair;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(pair) : "r"(*reinterpret_cast<const uint32_t *>(&h)));
    if (p & 1) {
      out[p / 2] |= static_cast<uint32_t>(pair) << 16;
    } else {
      out[p / 2] = pair;
    }
  }
  return make_uint4(out[0], out[1], out[2], out[3]);
}

// acc[r][t] += the products of the batch's chunks of row r with token t of x [TOK][cols], chunk by
// chunk in order: fp8_rows::accumulate's loop on the decoded weights. kReadOnly: the activations
// through the read-only cache; off for a kernel that reads them right after its producer's
// programmatic wait, by plain loads through a pointer that is not __restrict__ (GitHub #985).
template <bool kReadOnly, int R, int U, int TOK>
__device__ __forceinline__ void accumulate(const Chunk (&v)[R][U], const __nv_bfloat16 *x, int cols, int lane, int j0,
                                           float (&acc)[R][TOK]) {
  const int chunks = cols / 16;
#pragma unroll
  for (int u = 0; u < U; ++u) {
    const int c = lane + 32 * (j0 + u);
    if (c < chunks) {
      float2 w[R][8];
#pragma unroll
      for (int r = 0; r < R; ++r) decode(v[r][u], c, w[r]);
#pragma unroll
      for (int t = 0; t < TOK; ++t) {
        const uint4 *xr = reinterpret_cast<const uint4 *>(x + static_cast<std::size_t>(t) * cols) + 2 * c;
        uint4 x0, x1;
        if constexpr (kReadOnly) {
          x0 = __ldg(xr);
          x1 = __ldg(xr + 1);
        } else {
          x0 = xr[0];
          x1 = xr[1];
        }
#pragma unroll
        for (int p = 0; p < 8; ++p) {
          const uint32_t xw = fp8_rows::word(p < 4 ? x0 : x1, p & 3);
          const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&xw));
#pragma unroll
          for (int r = 0; r < R; ++r) {
            acc[r][t] = fmaf(w[r][p].x, a.x, acc[r][t]);
            acc[r][t] = fmaf(w[r][p].y, a.y, acc[r][t]);
          }
        }
      }
    }
  }
}

}  // namespace ignis::f6_rows
