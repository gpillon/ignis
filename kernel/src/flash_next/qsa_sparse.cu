// ignis kernel leaf -- the Flash-Next QSA sparse attention (spec flash-next/04, GitHub #302,
// slice S3): OURS (ADR 0043). What it computes and why it is shaped this way: qsa_sparse.h.
//
//   attend   one CTA of 4 warps per (row, KV head, split). The group's 12 or 8 query rows (padded to
//            16) are held as m16n8k16 A fragments for the whole list. Per 32-token tile: the
//            tile's positions, then its K and V rows gathered into shared memory (row pitch 264
//            BF16, so ldmatrix's eight rows hit eight different bank quads); S = Q K^T with each
//            warp on 8 tokens; the online softmax over the tile's 16 x 32 scores in fp32; O += P V
//            with each warp on 64 of the 256 output columns. One split writes O / l in BF16, several
//            write (O, m, l) partials. Two walks of the tiles run these same steps (qsa_sparse.h,
//            Walk): PerTile gathers a tile and then computes it; Staged (a wide prefill call's) copies
//            the next tile's K and V with cp.async while the current tile computes.
//   combine  one CTA per (row, query head): the partials merged by their maxima.
//   hq rows  (hq-e8-2b only) eight lanes per (token, KV head, role) row: the fresh, residual or
//            codec source of qsa_sparse.h, a codec row decoded by the vendored hq_decode_row_group
//            into shared memory, then each warp un-rotates its four staged rows (the vendored
//            inverse FWHT with the engine signs) into the plain-frame BF16 scratch.

#include "qsa_sparse.h"

#include "heads.h"

#include "ops/kernel/hq_codec.cuh"
#include "ops/kernel/paged_kv_address.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>

namespace ignis::flash_next::sparse {
namespace {

using ninfer::kPagedKVPageSize;
using ninfer::ops::kPagedKVPageMask;
using ninfer::ops::kPagedKVPageShift;

constexpr int kThreads = 128;
constexpr int kPitch = kHeadDim + 8;     // BF16 elements per K/V/Q row in shared memory
constexpr int kPPitch = kTileTokens + 8;  // BF16 elements per P row
constexpr int kRowsM = 16;                // the MMA's M: a KV head's query heads, zero-padded
// Query heads per KV head: the kernels' template argument.
constexpr int32_t kKvHeads = 2;
constexpr int32_t kFlashNextGroup = kFlashNextHeads.q_heads / kKvHeads;  // 12
constexpr int32_t kQwen4Group = kQwen4Heads.q_heads / kKvHeads;          // 8
constexpr float kLog2e = 1.4426950408889634F;

// -inf without MSVC's INFINITY macro (an overflowing constant nvcc warns about).
__device__ __forceinline__ float neg_inf() { return __int_as_float(0xFF800000); }

__device__ __forceinline__ uint32_t smem_addr(const void *p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void *p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_addr(p)));
}

__device__ __forceinline__ void ldsm_x4_trans(uint32_t (&r)[4], const void *p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_addr(p)));
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 16 bytes into shared memory asynchronously, through L2 only; zeros when !valid.
__device__ __forceinline__ void cp_async16(void *dst, const void *src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(dst)), "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

struct AttendArgs {
  KvSource kv;
  const int32_t *slots;
  int32_t tokens;  // tokens per lane: row r belongs to lane r / tokens
  int32_t q_heads;
  const __nv_bfloat16 *q;
  const int32_t *list;    // [rows][width]
  const int32_t *counts;  // [rows]
  int32_t width;
  int32_t splits;
  int32_t chunk;  // listed tokens per split, a multiple of kTileTokens
  __nv_bfloat16 *out;
  float *partial_o;   // [rows][kv_heads][splits][group][kHeadDim]
  float2 *partial_ml;  // [rows][kv_heads][splits][group]: (max, sum), max in log2 units
};

struct Smem {
  __nv_bfloat16 k[kTileTokens * kPitch];  // also stages Q before the loop
  __nv_bfloat16 v[kTileTokens * kPitch];
  float s[kRowsM][kTileTokens];
  __nv_bfloat16 p[kRowsM * kPPitch];
  float m[kRowsM], l[kRowsM], alpha[kRowsM];
  int32_t pos[kTileTokens];
};

// The Staged walk's: the same tiles, and each tile's K/V row offsets (in rows of kHeadDim, -1 past
// the list) in two slots, tile j's at rows[j & 1].
struct StagedSmem {
  __nv_bfloat16 k[kTileTokens * kPitch];  // also stages Q before the loop
  __nv_bfloat16 v[kTileTokens * kPitch];
  float s[kRowsM][kTileTokens];
  __nv_bfloat16 p[kRowsM * kPPitch];
  float m[kRowsM], l[kRowsM], alpha[kRowsM];
  int64_t rows[2][kTileTokens];
};

// The PerTile walk's steps on a tile (attend_kernel, below), as functions the Staged walk calls: the same
// instructions in the same order (qsa_sparse.h, Walk). attend_kernel keeps its own copy, so a decode or verify
// call's code is the one it ran before the Staged walk.

// Q: the group's query rows into the K buffer (the rest of the 16 zero); the running maxima and sums reset.
template <int32_t kGroup>
__device__ __forceinline__ void stage_q(StagedSmem &sm, const __nv_bfloat16 *qsrc, int tid) {
  for (int c = tid; c < kRowsM * (kHeadDim / 8); c += kThreads) {
    const int r = c / (kHeadDim / 8), part = c % (kHeadDim / 8);
    uint4 v = make_uint4(0, 0, 0, 0);
    if (r < kGroup) v = *reinterpret_cast<const uint4 *>(qsrc + r * kHeadDim + part * 8);
    *reinterpret_cast<uint4 *>(&sm.k[r * kPitch + part * 8]) = v;
  }
  if (tid < kRowsM) {
    sm.m[tid] = neg_inf();
    sm.l[tid] = 0.0F;
  }
}

// The staged Q as m16n8k16 A fragments.
__device__ __forceinline__ void q_fragments(uint32_t (&qf)[kHeadDim / 16][4], const __nv_bfloat16 *k, int lane) {
#pragma unroll
  for (int ks = 0; ks < kHeadDim / 16; ++ks) ldsm_x4(qf[ks], &k[(lane & 15) * kPitch + ks * 16 + (lane >> 4) * 8]);
}

// S = Q K^T of the tile at t0: warp `warp` on tokens 8 warp .. 8 warp + 7, scaled; -inf past `end`.
__device__ __forceinline__ void tile_scores(StagedSmem &sm, const uint32_t (&qf)[kHeadDim / 16][4], int32_t t0,
                                            int32_t end, float scale, int warp, int lane) {
  const int g = lane >> 2, tig = lane & 3;
  float s[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (int ks = 0; ks < kHeadDim / 16; ks += 2) {
    uint32_t b[4];
    ldsm_x4(b, &sm.k[(8 * warp + (lane & 7)) * kPitch + ks * 16 + (lane >> 3) * 8]);
    mma_bf16(s, qf[ks], b[0], b[1]);
    mma_bf16(s, qf[ks + 1], b[2], b[3]);
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int r = g + (j >> 1) * 8, t = 8 * warp + 2 * tig + (j & 1);
    sm.s[r][t] = t0 + t < end ? s[j] * scale : neg_inf();
  }
}

// Online softmax: 8 threads per query row, 4 tokens each.
__device__ __forceinline__ void tile_softmax(StagedSmem &sm, int tid) {
  const int r = tid >> 3, part = tid & 7;
  float x[4], mt = neg_inf();
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    x[j] = sm.s[r][part * 4 + j];
    mt = fmaxf(mt, x[j]);
  }
#pragma unroll
  for (int off = 1; off < 8; off <<= 1) mt = fmaxf(mt, __shfl_xor_sync(0xFFFFFFFFu, mt, off));
  const float m_old = sm.m[r];
  const float m_new = fmaxf(m_old, mt);
  float lt = 0.0F;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const __nv_bfloat16 p = __float2bfloat16_rn(m_new == neg_inf() ? 0.0F : exp2f(x[j] - m_new));
    sm.p[r * kPPitch + part * 4 + j] = p;
    lt += __bfloat162float(p);  // the weights P V uses
  }
#pragma unroll
  for (int off = 1; off < 8; off <<= 1) lt += __shfl_xor_sync(0xFFFFFFFFu, lt, off);
  __syncwarp();
  if (part == 0) {
    const float alpha = m_new == neg_inf() ? 1.0F : exp2f(m_old - m_new);
    sm.alpha[r] = alpha;
    sm.l[r] = sm.l[r] * alpha + lt;
    sm.m[r] = m_new;
  }
}

// O = alpha O + P V: warp `warp` on columns 64 warp .. 64 warp + 63.
__device__ __forceinline__ void tile_pv(const StagedSmem &sm, float (&o)[8][4], int warp, int lane) {
  const int g = lane >> 2;
  const float a_lo = sm.alpha[g], a_hi = sm.alpha[g + 8];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    o[nt][0] *= a_lo;
    o[nt][1] *= a_lo;
    o[nt][2] *= a_hi;
    o[nt][3] *= a_hi;
  }
#pragma unroll
  for (int ks = 0; ks < kTileTokens / 16; ++ks) {
    uint32_t pa[4];
    ldsm_x4(pa, &sm.p[(lane & 15) * kPPitch + ks * 16 + (lane >> 4) * 8]);
#pragma unroll
    for (int nt = 0; nt < 8; nt += 2) {
      uint32_t b[4];
      ldsm_x4_trans(b, &sm.v[(ks * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * kPitch + 64 * warp + nt * 8 +
                            (lane >> 4) * 8]);
      mma_bf16(o[nt], pa, b[0], b[1]);
      mma_bf16(o[nt + 1], pa, b[2], b[3]);
    }
  }
}

// Rows g and g + 8 of this thread's fragments; only the first kGroup are heads. One split writes O / l
// in BF16, several their (O, m, l) partials.
template <int32_t kGroup>
__device__ __forceinline__ void write_out(const StagedSmem &sm, const AttendArgs &a, const float (&o)[8][4], int row,
                                          int kvh, int split, int warp, int lane) {
  const int g = lane >> 2, tig = lane & 3;
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int r = g + half * 8;
    if (r >= kGroup) continue;
    if (a.splits == 1) {
      const float inv = sm.l[r] > 0.0F ? 1.0F / sm.l[r] : 0.0F;
      __nv_bfloat16 *dst = a.out + (static_cast<size_t>(row) * a.q_heads + kvh * kGroup + r) * kHeadDim;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int col = 64 * warp + nt * 8 + 2 * tig;
        *reinterpret_cast<__nv_bfloat162 *>(dst + col) =
            __floats2bfloat162_rn(o[nt][2 * half] * inv, o[nt][2 * half + 1] * inv);
      }
    } else {
      const size_t unit = (static_cast<size_t>(row) * a.kv.kv_heads + kvh) * a.splits + split;
      float *dst = a.partial_o + (unit * kGroup + r) * kHeadDim;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int col = 64 * warp + nt * 8 + 2 * tig;
        *reinterpret_cast<float2 *>(dst + col) = make_float2(o[nt][2 * half], o[nt][2 * half + 1]);
      }
      if (warp == 0 && tig == 0) a.partial_ml[unit * kGroup + r] = make_float2(sm.m[r], sm.l[r]);
    }
  }
}

template <int32_t kGroup>
__global__ void __launch_bounds__(kThreads) attend_kernel(AttendArgs a) {
  __shared__ __align__(16) Smem sm;
  const int split = blockIdx.x, kvh = blockIdx.y, row = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const int32_t count = a.counts[row];
  const int32_t begin = split * a.chunk;
  const int32_t end = min(count, begin + a.chunk);
  const int32_t kv_heads = a.kv.kv_heads;

  // Q: the group's query rows into the K buffer (the rest of the 16 zero), then A fragments.
  const __nv_bfloat16 *qsrc = a.q + (static_cast<size_t>(row) * a.q_heads + kvh * kGroup) * kHeadDim;
  for (int c = tid; c < kRowsM * (kHeadDim / 8); c += kThreads) {
    const int r = c / (kHeadDim / 8), part = c % (kHeadDim / 8);
    uint4 v = make_uint4(0, 0, 0, 0);
    if (r < kGroup) v = *reinterpret_cast<const uint4 *>(qsrc + r * kHeadDim + part * 8);
    *reinterpret_cast<uint4 *>(&sm.k[r * kPitch + part * 8]) = v;
  }
  if (tid < kRowsM) {
    sm.m[tid] = neg_inf();
    sm.l[tid] = 0.0F;
  }
  __syncthreads();
  uint32_t qf[kHeadDim / 16][4];
#pragma unroll
  for (int ks = 0; ks < kHeadDim / 16; ++ks) ldsm_x4(qf[ks], &sm.k[(lane & 15) * kPitch + ks * 16 + (lane >> 4) * 8]);
  __syncthreads();

  float o[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0F;

  const int32_t slot = a.slots[row / a.tokens];
  const int32_t *list = a.list + static_cast<size_t>(row) * a.width;
  const float scale = kLog2e / sqrtf(static_cast<float>(kHeadDim));
  for (int32_t t0 = begin; t0 < end; t0 += kTileTokens) {
    if (tid < kTileTokens) sm.pos[tid] = t0 + tid < end ? list[t0 + tid] : -1;
    __syncthreads();
    for (int c = tid; c < 2 * kTileTokens * (kHeadDim / 8); c += kThreads) {
      const int role = c / (kTileTokens * (kHeadDim / 8));  // 0 K, 1 V
      const int cc = c % (kTileTokens * (kHeadDim / 8));
      const int t = cc / (kHeadDim / 8), part = cc % (kHeadDim / 8);
      const int32_t pos = sm.pos[t];
      uint4 v = make_uint4(0, 0, 0, 0);
      if (pos >= 0) {
        size_t at;
        if (a.kv.mode == KvSource::Mode::ByIndex) {
          at = ((static_cast<size_t>(row) * a.width + (t0 + t)) * kv_heads + kvh) * kHeadDim;
        } else if (a.kv.mode == KvSource::Mode::ByPosition) {
          at = (static_cast<size_t>(pos) * kv_heads + kvh) * kHeadDim;
        } else {
          const int32_t page =
              a.kv.block_tables[static_cast<size_t>(slot) * a.kv.logical_pages + (pos >> kPagedKVPageShift)];
          at = ((static_cast<size_t>(page) * kv_heads + kvh) * kPagedKVPageSize + (pos & kPagedKVPageMask)) * kHeadDim;
        }
        v = *reinterpret_cast<const uint4 *>((role == 0 ? a.kv.k : a.kv.v) + at + part * 8);
      }
      *reinterpret_cast<uint4 *>(&(role == 0 ? sm.k : sm.v)[t * kPitch + part * 8]) = v;
    }
    __syncthreads();

    // S = Q K^T: warp `warp` on tokens 8 warp .. 8 warp + 7.
    float s[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
    for (int ks = 0; ks < kHeadDim / 16; ks += 2) {
      uint32_t b[4];
      ldsm_x4(b, &sm.k[(8 * warp + (lane & 7)) * kPitch + ks * 16 + (lane >> 3) * 8]);
      mma_bf16(s, qf[ks], b[0], b[1]);
      mma_bf16(s, qf[ks + 1], b[2], b[3]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int r = g + (j >> 1) * 8, t = 8 * warp + 2 * tig + (j & 1);
      sm.s[r][t] = t0 + t < end ? s[j] * scale : neg_inf();
    }
    __syncthreads();

    // Online softmax: 8 threads per query row, 4 tokens each.
    {
      const int r = tid >> 3, part = tid & 7;
      float x[4], mt = neg_inf();
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        x[j] = sm.s[r][part * 4 + j];
        mt = fmaxf(mt, x[j]);
      }
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) mt = fmaxf(mt, __shfl_xor_sync(0xFFFFFFFFu, mt, off));
      const float m_old = sm.m[r];
      const float m_new = fmaxf(m_old, mt);
      float lt = 0.0F;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const __nv_bfloat16 p = __float2bfloat16_rn(m_new == neg_inf() ? 0.0F : exp2f(x[j] - m_new));
        sm.p[r * kPPitch + part * 4 + j] = p;
        lt += __bfloat162float(p);  // the weights P V uses
      }
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) lt += __shfl_xor_sync(0xFFFFFFFFu, lt, off);
      __syncwarp();
      if (part == 0) {
        const float alpha = m_new == neg_inf() ? 1.0F : exp2f(m_old - m_new);
        sm.alpha[r] = alpha;
        sm.l[r] = sm.l[r] * alpha + lt;
        sm.m[r] = m_new;
      }
    }
    __syncthreads();

    // O = alpha O + P V: warp `warp` on columns 64 warp .. 64 warp + 63.
    const float a_lo = sm.alpha[g], a_hi = sm.alpha[g + 8];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      o[nt][0] *= a_lo;
      o[nt][1] *= a_lo;
      o[nt][2] *= a_hi;
      o[nt][3] *= a_hi;
    }
#pragma unroll
    for (int ks = 0; ks < kTileTokens / 16; ++ks) {
      uint32_t pa[4];
      ldsm_x4(pa, &sm.p[(lane & 15) * kPPitch + ks * 16 + (lane >> 4) * 8]);
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t b[4];
        ldsm_x4_trans(b, &sm.v[(ks * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * kPitch + 64 * warp + nt * 8 +
                              (lane >> 4) * 8]);
        mma_bf16(o[nt], pa, b[0], b[1]);
        mma_bf16(o[nt + 1], pa, b[2], b[3]);
      }
    }
    __syncthreads();
  }

  // Rows g and g + 8 of this thread's fragments; only the first kGroup are heads.
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int r = g + half * 8;
    if (r >= kGroup) continue;
    if (a.splits == 1) {
      const float inv = sm.l[r] > 0.0F ? 1.0F / sm.l[r] : 0.0F;
      __nv_bfloat16 *dst = a.out + (static_cast<size_t>(row) * a.q_heads + kvh * kGroup + r) * kHeadDim;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int col = 64 * warp + nt * 8 + 2 * tig;
        *reinterpret_cast<__nv_bfloat162 *>(dst + col) =
            __floats2bfloat162_rn(o[nt][2 * half] * inv, o[nt][2 * half + 1] * inv);
      }
    } else {
      const size_t unit = (static_cast<size_t>(row) * kv_heads + kvh) * a.splits + split;
      float *dst = a.partial_o + (unit * kGroup + r) * kHeadDim;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int col = 64 * warp + nt * 8 + 2 * tig;
        *reinterpret_cast<float2 *>(dst + col) = make_float2(o[nt][2 * half], o[nt][2 * half + 1]);
      }
      if (warp == 0 && tig == 0) a.partial_ml[unit * kGroup + r] = make_float2(sm.m[r], sm.l[r]);
    }
  }
}

// One role's rows of a tile into its buffer, copied asynchronously: thread tid copies 16-byte pieces
// tid, tid + 128, ... (a warp a row, coalesced); a row past the list (offset -1) is zero-filled, as the
// PerTile walk stores zeros there.
__device__ __forceinline__ void stage_rows(__nv_bfloat16 *dst, const __nv_bfloat16 *src, const int64_t *rows, int tid) {
#pragma unroll
  for (int i = 0; i < kTileTokens * (kHeadDim / 8) / kThreads; ++i) {
    const int c = tid + i * kThreads;
    const int t = c / (kHeadDim / 8), part = c % (kHeadDim / 8);
    const int64_t r = rows[t];
    cp_async16(&dst[t * kPitch + part * 8], src + (r >= 0 ? r * kHeadDim + part * 8 : 0), r >= 0);
  }
}

// The Staged walk (qsa_sparse.h): the PerTile walk's tiles and arithmetic, its gathers moved off the
// critical path. Tile j's K is copied while tile j - 1 runs its softmax and P V, tile j's V while tile j
// runs S and its softmax; warp 0 computes tile j + 1's row offsets while tile j runs S (a block-table
// read on the pages, issued before it and used after), from list entries it read a tile earlier.
template <int32_t kGroup>
__global__ void __launch_bounds__(kThreads) staged_attend_kernel(AttendArgs a) {
  __shared__ __align__(16) StagedSmem sm;
  const int split = blockIdx.x, kvh = blockIdx.y, row = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int32_t count = a.counts[row];
  const int32_t begin = split * a.chunk;
  const int32_t end = min(count, begin + a.chunk);
  const int32_t kv_heads = a.kv.kv_heads;

  stage_q<kGroup>(sm, a.q + (static_cast<size_t>(row) * a.q_heads + kvh * kGroup) * kHeadDim, tid);
  const int32_t slot = a.slots[row / a.tokens];
  const int32_t *list = a.list + static_cast<size_t>(row) * a.width;
  const auto entry = [&](int32_t i) { return i < end ? list[i] : -1; };
  const auto page_of = [&](int32_t pos) {
    return a.kv.mode == KvSource::Mode::Paged && pos >= 0
               ? a.kv.block_tables[static_cast<size_t>(slot) * a.kv.logical_pages + (pos >> kPagedKVPageShift)]
               : 0;
  };
  // The row of list entry i (at pos, on page `page` when paged) in its role's plane: the PerTile walk's
  // address over kHeadDim.
  const auto row_of = [&](int32_t i, int32_t pos, int32_t page) -> int64_t {
    if (pos < 0) return -1;
    if (a.kv.mode == KvSource::Mode::ByIndex) return (static_cast<int64_t>(row) * a.width + i) * kv_heads + kvh;
    if (a.kv.mode == KvSource::Mode::ByPosition) return static_cast<int64_t>(pos) * kv_heads + kvh;
    return (static_cast<int64_t>(page) * kv_heads + kvh) * kPagedKVPageSize + (pos & kPagedKVPageMask);
  };
  int32_t ahead = -1;  // warp 0, lane t: token t of the tile after the next one's offsets are written
  if (warp == 0) {
    const int32_t pos = entry(begin + lane);
    ahead = entry(begin + kTileTokens + lane);
    sm.rows[0][lane] = row_of(begin + lane, pos, page_of(pos));
  }
  __syncthreads();
  uint32_t qf[kHeadDim / 16][4];
  q_fragments(qf, sm.k, lane);
  __syncthreads();  // Q is in registers: the K buffer takes the tiles

  const int32_t tiles = end > begin ? (end - begin + kTileTokens - 1) / kTileTokens : 0;
  if (tiles > 0) stage_rows(sm.k, a.kv.k, sm.rows[0], tid);
  cp_async_commit();
  if (tiles > 0) stage_rows(sm.v, a.kv.v, sm.rows[0], tid);
  cp_async_commit();

  float o[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0F;
  const float scale = kLog2e / sqrtf(static_cast<float>(kHeadDim));
  for (int32_t j = 0; j < tiles; ++j) {
    const int32_t t0 = begin + j * kTileTokens;
    const int32_t pos_next = ahead;
    int32_t page_next = 0;
    if (warp == 0) {
      page_next = page_of(pos_next);
      ahead = entry(t0 + 2 * kTileTokens + lane);
    }
    cp_async_wait<1>();  // tile j's K is in (its V may still be coming)
    __syncthreads();
    tile_scores(sm, qf, t0, end, scale, warp, lane);
    if (warp == 0) sm.rows[(j + 1) & 1][lane] = row_of(t0 + kTileTokens + lane, pos_next, page_next);
    __syncthreads();  // every warp is past tile j's K; S and tile j + 1's offsets are visible
    if (j + 1 < tiles) stage_rows(sm.k, a.kv.k, sm.rows[(j + 1) & 1], tid);
    cp_async_commit();
    tile_softmax(sm, tid);
    cp_async_wait<1>();  // tile j's V is in (tile j + 1's K may still be coming)
    __syncthreads();
    tile_pv(sm, o, warp, lane);
    __syncthreads();  // every warp is past tile j's V and P
    if (j + 1 < tiles) stage_rows(sm.v, a.kv.v, sm.rows[(j + 1) & 1], tid);
    cp_async_commit();
  }
  cp_async_wait<0>();
  write_out<kGroup>(sm, a, o, row, kvh, split, warp, lane);
}

// stage_rows on PromptRows: an offset of -2 or less names own row -2 - r, from `own`.
__device__ __forceinline__ void stage_prompt_rows(__nv_bfloat16 *dst, const __nv_bfloat16 *src,
                                                  const __nv_bfloat16 *own, const int64_t *rows, int tid) {
#pragma unroll
  for (int i = 0; i < kTileTokens * (kHeadDim / 8) / kThreads; ++i) {
    const int c = tid + i * kThreads;
    const int t = c / (kHeadDim / 8), part = c % (kHeadDim / 8);
    const int64_t r = rows[t];
    const __nv_bfloat16 *from = r >= 0    ? src + r * kHeadDim + part * 8
                                : r <= -2 ? own + (-2 - r) * kHeadDim + part * 8
                                          : src;
    cp_async16(&dst[t * kPitch + part * 8], from, r != -1);
  }
}

// GitHub #891: the Staged walk on PromptRows (qsa_sparse.h), one lane, one split: row `row`, at
// position q = first + row, gathers key pos from the own rows when pos == q, the window rows when pos
// is within kGqaHqRecentKeys before q, else the far rows; with `dense`, its list is every position up
// to q. staged_attend_kernel's steps in its order, on the same helpers: only the rows it gathers differ.
template <int32_t kGroup>
__global__ void __launch_bounds__(kThreads) staged_prompt_attend_kernel(AttendArgs a, PromptRows p, bool dense) {
  __shared__ __align__(16) StagedSmem sm;
  const int split = blockIdx.x, kvh = blockIdx.y, row = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  constexpr int32_t kRecent = static_cast<int32_t>(ninfer::ops::kGqaHqRecentKeys);
  const int32_t first = p.positions[0];
  const int32_t at = first + row;
  const int32_t window_first = max(0, first - kRecent);
  const int32_t count = dense ? at + 1 : a.counts[row];
  const int32_t begin = split * a.chunk;
  const int32_t end = min(count, begin + a.chunk);
  const int32_t kv_heads = a.kv.kv_heads;

  stage_q<kGroup>(sm, a.q + (static_cast<size_t>(row) * a.q_heads + kvh * kGroup) * kHeadDim, tid);
  const int32_t *list = dense ? nullptr : a.list + static_cast<size_t>(row) * a.width;
  const auto entry = [&](int32_t i) { return i < end ? (dense ? i : list[i]) : -1; };
  // The row of key `pos` over kHeadDim: the far or window rows' offset, or an own row's -2 - offset.
  const auto row_of = [&](int32_t pos) -> int64_t {
    if (pos < 0) return -1;
    if (pos == at) return -2 - (static_cast<int64_t>(pos - first) * kv_heads + kvh);
    const int64_t r = pos >= at - kRecent ? static_cast<int64_t>(p.window_row) + (pos - window_first) : pos;
    return r * kv_heads + kvh;
  };
  int32_t ahead = -1;  // warp 0, lane t: token t of the tile after the next one's offsets are written
  if (warp == 0) {
    const int32_t pos = entry(begin + lane);
    ahead = entry(begin + kTileTokens + lane);
    sm.rows[0][lane] = row_of(pos);
  }
  __syncthreads();
  uint32_t qf[kHeadDim / 16][4];
  q_fragments(qf, sm.k, lane);
  __syncthreads();  // Q is in registers: the K buffer takes the tiles

  const int32_t tiles = end > begin ? (end - begin + kTileTokens - 1) / kTileTokens : 0;
  if (tiles > 0) stage_prompt_rows(sm.k, p.k, p.own_k, sm.rows[0], tid);
  cp_async_commit();
  if (tiles > 0) stage_prompt_rows(sm.v, p.v, p.own_v, sm.rows[0], tid);
  cp_async_commit();

  float o[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0F;
  const float scale = kLog2e / sqrtf(static_cast<float>(kHeadDim));
  for (int32_t j = 0; j < tiles; ++j) {
    const int32_t t0 = begin + j * kTileTokens;
    const int32_t pos_next = ahead;
    if (warp == 0) ahead = entry(t0 + 2 * kTileTokens + lane);
    cp_async_wait<1>();  // tile j's K is in (its V may still be coming)
    __syncthreads();
    tile_scores(sm, qf, t0, end, scale, warp, lane);
    if (warp == 0) sm.rows[(j + 1) & 1][lane] = row_of(pos_next);
    __syncthreads();  // every warp is past tile j's K; S and tile j + 1's offsets are visible
    if (j + 1 < tiles) stage_prompt_rows(sm.k, p.k, p.own_k, sm.rows[(j + 1) & 1], tid);
    cp_async_commit();
    tile_softmax(sm, tid);
    cp_async_wait<1>();  // tile j's V is in (tile j + 1's K may still be coming)
    __syncthreads();
    tile_pv(sm, o, warp, lane);
    __syncthreads();  // every warp is past tile j's V and P
    if (j + 1 < tiles) stage_prompt_rows(sm.v, p.v, p.own_v, sm.rows[(j + 1) & 1], tid);
    cp_async_commit();
  }
  cp_async_wait<0>();
  write_out<kGroup>(sm, a, o, row, kvh, split, warp, lane);
}

// With `gate`, the output gate of qsa.cu's gate_kernel on the combined value: the same two
// roundings, so the same bits as combining, then gating in a launch of its own.
template <int32_t kGroup>
__global__ void combine_kernel(const float *partial_o, const float2 *partial_ml, int32_t kv_heads, int32_t splits,
                               int32_t q_heads, __nv_bfloat16 *out, const __nv_bfloat16 *gate) {
  const int row = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const int kvh = h / kGroup, r = h % kGroup;
  const size_t first = (static_cast<size_t>(row) * kv_heads + kvh) * splits;
  float m = neg_inf();
  for (int s = 0; s < splits; ++s) m = fmaxf(m, partial_ml[(first + s) * kGroup + r].x);
  float num = 0.0F, den = 0.0F;
  for (int s = 0; s < splits; ++s) {
    const float2 ml = partial_ml[(first + s) * kGroup + r];
    if (ml.y == 0.0F) continue;  // an empty split (its list ended before it)
    const float w = exp2f(ml.x - m);
    num += w * partial_o[((first + s) * kGroup + r) * kHeadDim + d];
    den += w * ml.y;
  }
  const size_t row_head = static_cast<size_t>(row) * q_heads + h;
  __nv_bfloat16 o = __float2bfloat16_rn(den > 0.0F ? num / den : 0.0F);
  if (gate != nullptr) {
    const float sig = __bfloat162float(
        __float2bfloat16_rn(1.0F / (1.0F + expf(-__bfloat162float(gate[row_head * 2 * kHeadDim + kHeadDim + d])))));
    o = __float2bfloat16_rn(__bfloat162float(o) * sig);
  }
  out[row_head * kHeadDim + d] = o;
}

constexpr int kHqThreads = 128;
constexpr int kHqUnits = kHqThreads / 8;  // rows per CTA, eight lanes each

struct HqArgs {
  HqSource hq;
  const int32_t *slots;
  const int32_t *positions;
  int32_t tokens;
  const int32_t *list;    // listed: [rows][width]
  const int32_t *counts;  // listed: [rows]
  int32_t width;
  int32_t visible;  // visible: positions [0, visible)
  __nv_bfloat16 *k;
  __nv_bfloat16 *v;
  // listed (GitHub #838): a row reads its call's earlier columns as the residual ring returns them
  // to the one-row call at its own position, and ends its residual window there.
  bool as_one_row;
};

template <bool kListed>
__global__ void __launch_bounds__(kHqThreads) hq_rows_kernel(HqArgs a) {
  using namespace ninfer::ops;
  __shared__ __align__(16) __nv_bfloat16 staged[kHqUnits][kHqHeadDim];
  __shared__ __align__(16) std::uint16_t symbols[kHqUnits][kHqHeadDim];
  __shared__ std::int8_t signs[kHqHeadDim];
  __shared__ int rotated[kHqUnits];
  __shared__ __nv_bfloat16 *dsts[kHqUnits];
  hq_engine_signs_fill(signs);
  __syncthreads();

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int u = tid >> 3, lane8 = tid & 7;
  const int32_t kvh2 = a.hq.kv_heads * 2;
  const int32_t row = kListed ? static_cast<int32_t>(blockIdx.y) : 0;
  const int32_t unit = static_cast<int32_t>(blockIdx.x) * kHqUnits + u;
  const int32_t i = unit / kvh2;
  const int32_t head = (unit % kvh2) >> 1;
  const bool role_v = (unit & 1) != 0;
  const int32_t seq = kListed ? row / a.tokens : 0;
  const int32_t first = a.positions[seq];
  const int32_t slot = a.slots[seq];
  int32_t pos = -1;
  if (kListed) {
    if (i < a.width && i < a.counts[row]) pos = a.list[static_cast<size_t>(row) * a.width + i];
  } else if (i < a.visible) {
    pos = i;
  }
  bool rotated_row = false;  // a rotated row waits in staged[u] for the warp's un-rotation
  bool ring_row = false;     // ... after the ring's rotation and rounding (GitHub #838)
  __nv_bfloat16 *dst = nullptr;
  if (pos >= 0) {
    dst = (role_v ? a.v : a.k) +
          ((kListed ? static_cast<size_t>(row) * a.width + i : static_cast<size_t>(pos)) * a.hq.kv_heads + head) *
              kHqHeadDim;
    const int32_t end = first + a.tokens;
    const bool fresh = a.hq.fresh_k != nullptr && pos >= first && pos < end;
    // as_one_row: the row at column c (position own) reads what the one-row call at own reads --
    // the call's earlier columns [first, own) as the append stores them in the ring, rotated and
    // rounded, and a residual window ending at own; its own column plain. A one-row call (own ==
    // first) reads as before.
    const bool one_row = kListed && a.as_one_row;
    const int32_t own = kListed ? first + row % a.tokens : end;
    ring_row = one_row && fresh && pos < own;
    const int32_t window_end = a.hq.fresh_k != nullptr ? (one_row ? own : first) : end;
    const bool side =
        !fresh && a.hq.residual_k != nullptr &&
        (pos < static_cast<int32_t>(kGqaHqSinkKeys) ||
         (pos >= window_end - static_cast<int32_t>(kGqaHqRecentKeys) && pos < window_end &&
          hq_ring_slot_valid(a.hq.ring_valid == nullptr
                                 ? nullptr
                                 : a.hq.ring_valid + static_cast<size_t>(slot) * (kGqaHqRecentKeys / 32),
                             pos)));
    if (fresh) {
      const __nv_bfloat16 *src = (role_v ? a.hq.fresh_v : a.hq.fresh_k) +
                                 ((static_cast<size_t>(seq) * a.tokens + (pos - first)) * a.hq.kv_heads + head) *
                                     kHqHeadDim;
      __nv_bfloat16 *to = ring_row ? staged[u] : dst;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        reinterpret_cast<uint4 *>(to)[lane8 * 4 + j] = reinterpret_cast<const uint4 *>(src)[lane8 * 4 + j];
      }
      rotated_row = ring_row;
    } else if (side) {
      const int32_t side_row = pos < static_cast<int32_t>(kGqaHqSinkKeys)
                                   ? pos
                                   : static_cast<int32_t>(kGqaHqSinkKeys) +
                                         (pos & (static_cast<int32_t>(kGqaHqRecentKeys) - 1));
      const __nv_bfloat16 *src =
          (role_v ? a.hq.residual_v : a.hq.residual_k) +
          ((static_cast<size_t>(slot) * (kGqaHqSinkKeys + kGqaHqRecentKeys) + side_row) * a.hq.kv_heads + head) *
              kHqHeadDim;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        reinterpret_cast<uint4 *>(staged[u])[lane8 * 4 + j] = reinterpret_cast<const uint4 *>(src)[lane8 * 4 + j];
      }
      rotated_row = true;
    } else {
      const int32_t page =
          a.hq.block_tables[static_cast<size_t>(slot) * a.hq.logical_pages + (pos >> kPagedKVPageShift)];
      const size_t row_at =
          (static_cast<size_t>(page) * a.hq.kv_heads + head) * kPagedKVPageSize + (pos & kPagedKVPageMask);
      hq_decode_row_group((role_v ? a.hq.v_codes : a.hq.k_codes) + row_at * kHqRowBudgetBytes,
                          (role_v ? a.hq.v_meta : a.hq.k_meta) + row_at * kHqMetaBytes, staged[u], lane8, 0,
                          hq_dither_row_seed(head, pos, role_v), symbols[u]);
      rotated_row = true;
    }
  }
  if (lane8 == 0) {
    rotated[u] = rotated_row ? (ring_row ? 2 : 1) : 0;
    dsts[u] = dst;
  }
  __syncwarp();
  // Each warp un-rotates its own four units' staged rows; a plain row bound for the ring's round
  // trip first takes the append's store (hq_store_rotated_row_warp), in place: each lane writes
  // only the elements it read.
  for (int q = 0; q < 4; ++q) {
    const int w = warp * 4 + q;
    if (!rotated[w]) continue;
    if (kListed && rotated[w] == 2) hq_store_rotated_row_warp(staged[w], signs, staged[w]);
    float reg[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) reg[s] = __bfloat162float(staged[w][s * 32 + lane]);
    hq_ifwht256_sign(reg, signs, 0, lane);
#pragma unroll
    for (int s = 0; s < 8; ++s) dsts[w][s * 32 + lane] = __float2bfloat16_rn(reg[s]);
  }
}

// GitHub #891: PromptRows (qsa_sparse.h) of a prefill call of one lane, hq_rows_kernel's eight lanes a
// (position, KV head, role) on its sources. kWindow, before the append: the window rows, the call's own
// rows bound for the ring's round trip (hq_rows_kernel's ring rows), an earlier call's from the side
// planes where it is a sink or its ring bit is set, else from the codec. Else, after the append: the
// far rows (no row of the call reads a later one as far), a sink from the side planes, every other
// from the codec.
template <bool kWindow>
__global__ void __launch_bounds__(kHqThreads) prompt_rows_kernel(HqArgs a, int32_t window_row) {
  using namespace ninfer::ops;
  __shared__ __align__(16) __nv_bfloat16 staged[kHqUnits][kHqHeadDim];
  __shared__ __align__(16) std::uint16_t symbols[kHqUnits][kHqHeadDim];
  __shared__ std::int8_t signs[kHqHeadDim];
  __shared__ int how[kHqUnits];  // 0 none, 1 a rotated row, 2 a plain row bound for the ring's round trip
  __shared__ __nv_bfloat16 *dsts[kHqUnits];
  hq_engine_signs_fill(signs);
  __syncthreads();

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int u = tid >> 3, lane8 = tid & 7;
  const int32_t kvh2 = a.hq.kv_heads * 2;
  const int32_t unit = static_cast<int32_t>(blockIdx.x) * kHqUnits + u;
  const int32_t head = (unit % kvh2) >> 1;
  const bool role_v = (unit & 1) != 0;
  const int32_t first = a.positions[0];
  const int32_t end = first + a.tokens;
  const int32_t slot = a.slots[0];
  const int32_t from = kWindow ? max(0, first - static_cast<int32_t>(kGqaHqRecentKeys)) : 0;
  const int32_t last = kWindow ? end : end - static_cast<int32_t>(kGqaHqRecentKeys);
  const int32_t pos = from + unit / kvh2;
  int kind = 0;
  __nv_bfloat16 *dst = nullptr;
  if (pos < last) {
    dst = (role_v ? a.v : a.k) +
          ((static_cast<size_t>(kWindow ? window_row : 0) + (pos - from)) * a.hq.kv_heads + head) * kHqHeadDim;
    const bool own = kWindow && pos >= first;
    const bool side =
        !own && a.hq.residual_k != nullptr &&
        (pos < static_cast<int32_t>(kGqaHqSinkKeys) ||
         (kWindow && hq_ring_slot_valid(a.hq.ring_valid == nullptr
                                            ? nullptr
                                            : a.hq.ring_valid + static_cast<size_t>(slot) * (kGqaHqRecentKeys / 32),
                                        pos)));
    if (own) {
      const __nv_bfloat16 *src = (role_v ? a.hq.fresh_v : a.hq.fresh_k) +
                                 (static_cast<size_t>(pos - first) * a.hq.kv_heads + head) * kHqHeadDim;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        reinterpret_cast<uint4 *>(staged[u])[lane8 * 4 + j] = reinterpret_cast<const uint4 *>(src)[lane8 * 4 + j];
      }
      kind = 2;
    } else if (side) {
      const int32_t side_row = pos < static_cast<int32_t>(kGqaHqSinkKeys)
                                   ? pos
                                   : static_cast<int32_t>(kGqaHqSinkKeys) +
                                         (pos & (static_cast<int32_t>(kGqaHqRecentKeys) - 1));
      const __nv_bfloat16 *src =
          (role_v ? a.hq.residual_v : a.hq.residual_k) +
          ((static_cast<size_t>(slot) * (kGqaHqSinkKeys + kGqaHqRecentKeys) + side_row) * a.hq.kv_heads + head) *
              kHqHeadDim;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        reinterpret_cast<uint4 *>(staged[u])[lane8 * 4 + j] = reinterpret_cast<const uint4 *>(src)[lane8 * 4 + j];
      }
      kind = 1;
    } else {
      const int32_t page =
          a.hq.block_tables[static_cast<size_t>(slot) * a.hq.logical_pages + (pos >> kPagedKVPageShift)];
      const size_t row_at =
          (static_cast<size_t>(page) * a.hq.kv_heads + head) * kPagedKVPageSize + (pos & kPagedKVPageMask);
      hq_decode_row_group((role_v ? a.hq.v_codes : a.hq.k_codes) + row_at * kHqRowBudgetBytes,
                          (role_v ? a.hq.v_meta : a.hq.k_meta) + row_at * kHqMetaBytes, staged[u], lane8, 0,
                          hq_dither_row_seed(head, pos, role_v), symbols[u]);
      kind = 1;
    }
  }
  if (lane8 == 0) {
    how[u] = kind;
    dsts[u] = dst;
  }
  __syncwarp();
  // Each warp un-rotates its own four units' staged rows, a plain one after the append's store.
  for (int q = 0; q < 4; ++q) {
    const int w = warp * 4 + q;
    if (how[w] == 0) continue;
    if (how[w] == 2) hq_store_rotated_row_warp(staged[w], signs, staged[w]);
    float reg[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) reg[s] = __bfloat162float(staged[w][s * 32 + lane]);
    hq_ifwht256_sign(reg, signs, 0, lane);
#pragma unroll
    for (int s = 0; s < 8; ++s) dsts[w][s * 32 + lane] = __float2bfloat16_rn(reg[s]);
  }
}


Status launched(const char *what) { return cudaPeekAtLastError() == cudaSuccess ? nullptr : what; }

// Splits so that a narrow call still has ~512 CTAs; a list of selection_width tokens has at most
// ceil(width / 32) tiles. With `as_one_row` a call splits as a call of one row, so each row's
// tiles, partials and combine are its one-row call's (GitHub #831, #838).
int32_t splits_of(int32_t rows, int32_t kv_heads, int32_t width, bool as_one_row) {
  const int32_t units = (as_one_row ? 1 : rows) * kv_heads;
  const int32_t tiles = (width + kTileTokens - 1) / kTileTokens;
  if (units >= 256) return 1;
  const int32_t want = (512 + units - 1) / units;
  return want < tiles ? want : tiles;
}

}  // namespace

Status check_geometry(const Geometry &g) {
  if (g.head_dim != kHeadDim) return "sparse attention: head dim is not 256";
  if (g.kv_heads != kKvHeads || (g.q_heads != kFlashNextHeads.q_heads && g.q_heads != kQwen4Heads.q_heads)) {
    return "sparse attention: GQA group is not 12 or 8 query heads over 2 KV heads";
  }
  if (g.selection_width() <= 0) return "sparse attention: no selection width";
  return nullptr;
}

// Qwen4-35B-A3B's rows split as one-row calls up to kOneRowSplitRows rows and in launches past them,
// and a wider call's rows one split each (GitHub #891); Flash-Next's split follows the rows until #826
// (its bits move with the split).
int32_t splits_for(const Geometry &g, int32_t rows, int32_t launch_rows) {
  const bool qwen4 = g.q_heads == kQwen4Heads.q_heads;
  if (qwen4 && rows > kOneRowSplitRows && launch_rows == 0) return 1;
  return splits_of(rows, g.kv_heads, g.selection_width(), qwen4 && (rows <= kOneRowSplitRows || launch_rows > 0));
}

std::size_t partial_bytes(const Geometry &g, int32_t rows, int32_t launch_rows) {
  const int32_t splits = splits_for(g, rows, launch_rows);
  if (splits <= 1) return 0;
  const size_t units = static_cast<size_t>(rows) * g.q_heads * splits;
  return (units * kHeadDim * sizeof(float) + 255) / 256 * 256 + units * sizeof(float2);
}

Walk walk_for(const Batch &batch) {
  return batch.verify == nullptr && batch.tokens > kOneRowSplitRows ? Walk::Staged : Walk::PerTile;
}

Status attend(const Geometry &g, const KvSource &kv, const Batch &batch, const __nv_bfloat16 *q,
              const Selection &selection, __nv_bfloat16 *out, void *partials, cudaStream_t stream,
              const __nv_bfloat16 *gate) {
  return attend_walk(walk_for(batch), g, kv, batch, q, selection, out, partials, stream, gate);
}

Status attend_walk(Walk walk, const Geometry &g, const KvSource &kv, const Batch &batch, const __nv_bfloat16 *q,
                   const Selection &selection, __nv_bfloat16 *out, void *partials, cudaStream_t stream,
                   const __nv_bfloat16 *gate) {
  if (const Status st = check_geometry(g)) return st;
  if (selection.dense) return "sparse attention: the selection is dense";
  if (kv.kv_heads != g.kv_heads) return "sparse attention: KV source head count is not the topology's";
  if (kv.mode == KvSource::Mode::ByPosition && batch.lanes != 1) {
    return "sparse attention: a by-position source serves one lane";
  }
  const int32_t rows = batch.rows();
  if (rows <= 0) return nullptr;
  const int32_t splits = splits_for(g, rows, verify_launch_rows(g, batch));
  if (splits > 1 && partials == nullptr) return "sparse attention: split call without partials";
  if (splits <= 1 && gate != nullptr) return "sparse attention: the output gate rides a split call's combine";
  const int32_t width = g.selection_width();
  const int32_t tiles_per_split = ((width + kTileTokens - 1) / kTileTokens + splits - 1) / splits;
  AttendArgs a{};
  a.kv = kv;
  a.slots = batch.slots;
  a.tokens = batch.tokens;
  a.q_heads = g.q_heads;
  a.q = q;
  a.list = selection.tokens;
  a.counts = selection.counts;
  a.width = width;
  a.splits = splits;
  a.chunk = tiles_per_split * kTileTokens;
  a.out = out;
  if (splits > 1) {
    const size_t units = static_cast<size_t>(rows) * g.q_heads * splits;
    a.partial_o = static_cast<float *>(partials);
    a.partial_ml = reinterpret_cast<float2 *>(static_cast<char *>(partials) +
                                              (units * kHeadDim * sizeof(float) + 255) / 256 * 256);
  }
  const bool flash_next = g.q_heads == kFlashNextHeads.q_heads;
  const dim3 grid(splits, g.kv_heads, rows);
  if (walk == Walk::Staged) {
    if (flash_next) {
      staged_attend_kernel<kFlashNextGroup><<<grid, kThreads, 0, stream>>>(a);
    } else {
      staged_attend_kernel<kQwen4Group><<<grid, kThreads, 0, stream>>>(a);
    }
  } else if (flash_next) {
    attend_kernel<kFlashNextGroup><<<grid, kThreads, 0, stream>>>(a);
  } else {
    attend_kernel<kQwen4Group><<<grid, kThreads, 0, stream>>>(a);
  }
  if (const Status st = launched("sparse attention: attend launch failed")) return st;
  if (splits > 1) {
    const dim3 heads(rows, g.q_heads);
    if (flash_next) {
      combine_kernel<kFlashNextGroup><<<heads, kHeadDim, 0, stream>>>(a.partial_o, a.partial_ml, g.kv_heads, splits,
                                                                      g.q_heads, out, gate);
    } else {
      combine_kernel<kQwen4Group><<<heads, kHeadDim, 0, stream>>>(a.partial_o, a.partial_ml, g.kv_heads, splits,
                                                                  g.q_heads, out, gate);
    }
    return launched("sparse attention: combine launch failed");
  }
  return nullptr;
}


std::size_t listed_hq_bytes(const Geometry &g, int32_t rows) {
  return static_cast<size_t>(rows) * g.selection_width() * g.kv_heads * kHeadDim * sizeof(__nv_bfloat16);
}

std::size_t visible_hq_bytes(const Geometry &g, int32_t max_visible) {
  return static_cast<size_t>(max_visible) * g.kv_heads * kHeadDim * sizeof(__nv_bfloat16);
}

namespace {

Status check_hq(const Geometry &g, const HqSource &hq) {
  if (const Status st = check_geometry(g)) return st;
  if (hq.k_codes == nullptr || hq.k_meta == nullptr || hq.v_codes == nullptr || hq.v_meta == nullptr ||
      hq.block_tables == nullptr) {
    return "sparse attention: hq source without its planes";
  }
  if (hq.kv_heads != g.kv_heads) return "sparse attention: hq source head count is not the topology's";
  if ((hq.fresh_k == nullptr) != (hq.fresh_v == nullptr) || (hq.residual_k == nullptr) != (hq.residual_v == nullptr)) {
    return "sparse attention: hq fresh or residual rows given for one role only";
  }
  return nullptr;
}

HqArgs hq_args(const HqSource &hq, const Batch &batch, __nv_bfloat16 *k, __nv_bfloat16 *v) {
  HqArgs a{};
  a.hq = hq;
  a.slots = batch.slots;
  a.positions = batch.positions;
  a.tokens = batch.tokens;
  a.k = k;
  a.v = v;
  return a;
}

}  // namespace

std::size_t scratch_bytes(const Geometry &g, int32_t kv_format, int32_t rows, int32_t tokens, int32_t max_visible) {
  const auto align = [](std::size_t v) { return (v + 255) / 256 * 256; };
  std::size_t bytes = align(partial_bytes(g, rows));
  if (kv_format == IGNIS_KV_FORMAT_HQ_E8_2B) {
    bytes += 2 * align(tokens == 1 ? listed_hq_bytes(g, rows) : prompt_hq_bytes(g, rows, max_visible));
  }
  return bytes;
}

Status decode_listed_hq(const Geometry &g, const HqSource &hq, const Batch &batch, const Selection &selection,
                        __nv_bfloat16 *k, __nv_bfloat16 *v, KvSource *out, cudaStream_t stream) {
  if (const Status st = check_hq(g, hq)) return st;
  if (selection.dense) return "sparse attention: the selection is dense";
  const int32_t rows = batch.rows();
  if (rows <= 0) return nullptr;
  HqArgs a = hq_args(hq, batch, k, v);
  a.list = selection.tokens;
  a.counts = selection.counts;
  a.width = g.selection_width();
  // GitHub #838: Qwen4-35B-A3B's rows read as their one-row calls do wherever the residual window
  // is kept (every load's pool); Flash-Next's keep the call's plain rows until #826.
  a.as_one_row = g.q_heads == kQwen4Heads.q_heads && hq.residual_k != nullptr;
  const int32_t units = a.width * g.kv_heads * 2;
  hq_rows_kernel<true><<<dim3((units + kHqUnits - 1) / kHqUnits, rows), kHqThreads, 0, stream>>>(a);
  if (const Status st = launched("sparse attention: hq listed rows launch failed")) return st;
  *out = KvSource{k, v, nullptr, 0, g.kv_heads, KvSource::Mode::ByIndex};
  return nullptr;
}

Status decode_visible_hq(const Geometry &g, const HqSource &hq, const Batch &batch, __nv_bfloat16 *k,
                         __nv_bfloat16 *v, KvSource *out, cudaStream_t stream) {
  if (const Status st = check_hq(g, hq)) return st;
  if (batch.lanes != 1) return "sparse attention: the visible-row decode serves one prefill lane";
  if (batch.max_visible <= 0) return nullptr;
  HqArgs a = hq_args(hq, batch, k, v);
  a.visible = batch.max_visible;
  const int64_t units = static_cast<int64_t>(batch.max_visible) * g.kv_heads * 2;
  hq_rows_kernel<false><<<static_cast<unsigned>((units + kHqUnits - 1) / kHqUnits), kHqThreads, 0, stream>>>(a);
  if (const Status st = launched("sparse attention: hq visible rows launch failed")) return st;
  *out = KvSource{k, v, nullptr, 0, g.kv_heads, KvSource::Mode::ByPosition};
  return nullptr;
}

namespace {

constexpr int32_t kRecentKeys = static_cast<int32_t>(ninfer::ops::kGqaHqRecentKeys);
std::atomic<bool> g_prompt_reads_as_decode{true};

}  // namespace

bool prompt_reads_as_decode(const Geometry &g, bool residual_window, const Batch &batch) {
  return g.q_heads == kQwen4Heads.q_heads && residual_window && batch.lanes == 1 && batch.tokens > 1 &&
         batch.verify == nullptr && g_prompt_reads_as_decode.load(std::memory_order_relaxed);
}

void set_prompt_reads_as_decode(bool on) { g_prompt_reads_as_decode.store(on, std::memory_order_relaxed); }

std::size_t prompt_hq_bytes(const Geometry &g, int32_t rows, int32_t max_visible) {
  if (g.q_heads != kQwen4Heads.q_heads) return visible_hq_bytes(g, max_visible);
  return visible_hq_bytes(g, std::max(max_visible - kRecentKeys, 0) + kRecentKeys + rows);
}

Status decode_prompt_window_hq(const Geometry &g, const HqSource &hq, const Batch &batch, __nv_bfloat16 *k,
                               __nv_bfloat16 *v, PromptRows *out, cudaStream_t stream) {
  if (const Status st = check_hq(g, hq)) return st;
  if (g.q_heads != kQwen4Heads.q_heads) return "sparse attention: the prompt rows are Qwen4-35B-A3B's";
  if (batch.lanes != 1 || batch.tokens <= 0) return "sparse attention: the prompt rows serve one prefill lane";
  if (hq.fresh_k == nullptr || hq.residual_k == nullptr || hq.ring_valid == nullptr) {
    return "sparse attention: the prompt rows need the call's rows and the residual window";
  }
  const int32_t window_row = std::max(batch.max_visible - kRecentKeys, 0);
  const int64_t units = static_cast<int64_t>(kRecentKeys + batch.tokens) * g.kv_heads * 2;
  prompt_rows_kernel<true><<<static_cast<unsigned>((units + kHqUnits - 1) / kHqUnits), kHqThreads, 0, stream>>>(
      hq_args(hq, batch, k, v), window_row);
  if (const Status st = launched("sparse attention: hq prompt window rows launch failed")) return st;
  *out = PromptRows{k, v, hq.fresh_k, hq.fresh_v, batch.positions, window_row};
  return nullptr;
}

Status decode_prompt_far_hq(const Geometry &g, const HqSource &hq, const Batch &batch, const PromptRows &rows,
                            cudaStream_t stream) {
  if (const Status st = check_hq(g, hq)) return st;
  if (g.q_heads != kQwen4Heads.q_heads) return "sparse attention: the prompt rows are Qwen4-35B-A3B's";
  if (batch.lanes != 1) return "sparse attention: the prompt rows serve one prefill lane";
  if (rows.window_row <= 0) return nullptr;  // no row of the call reads a far key
  const int64_t units = static_cast<int64_t>(rows.window_row) * g.kv_heads * 2;
  prompt_rows_kernel<false><<<static_cast<unsigned>((units + kHqUnits - 1) / kHqUnits), kHqThreads, 0, stream>>>(
      hq_args(hq, batch, rows.k, rows.v), 0);
  return launched("sparse attention: hq prompt far rows launch failed");
}

Status attend_prompt(const Geometry &g, const PromptRows &rows, const Batch &batch, const __nv_bfloat16 *q,
                     const Selection &selection, __nv_bfloat16 *out, cudaStream_t stream) {
  if (const Status st = check_geometry(g)) return st;
  if (g.q_heads != kQwen4Heads.q_heads) return "sparse attention: the prompt rows are Qwen4-35B-A3B's";
  if (batch.lanes != 1) return "sparse attention: the prompt rows serve one prefill lane";
  const int32_t n = batch.rows();
  if (n <= 0) return nullptr;
  const int32_t width = g.selection_width();
  if (selection.dense && batch.max_visible > width) {
    return "sparse attention: a dense prompt call is at most selection_width() visible tokens";
  }
  AttendArgs a{};
  a.kv = KvSource{rows.k, rows.v, nullptr, 0, g.kv_heads, KvSource::Mode::ByPosition};
  a.slots = batch.slots;
  a.tokens = batch.tokens;
  a.q_heads = g.q_heads;
  a.q = q;
  a.list = selection.tokens;
  a.counts = selection.counts;
  a.width = width;
  a.splits = 1;
  a.chunk = (width + kTileTokens - 1) / kTileTokens * kTileTokens;
  a.out = out;
  staged_prompt_attend_kernel<kQwen4Group><<<dim3(1, g.kv_heads, n), kThreads, 0, stream>>>(a, rows, selection.dense);
  return launched("sparse attention: prompt attend launch failed");
}

}  // namespace ignis::flash_next::sparse
