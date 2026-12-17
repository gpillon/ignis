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
#include "indexer.h"

#include "../hq_decode_lean.cuh"
#include "../pdl_launch.cuh"
#include "../full_rate.h"
#include "../launch_plan.h"
#include "ops/kernel/hq_codec.cuh"
#include "ops/kernel/paged_kv_address.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <type_traits>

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
  int32_t unused = 0;  // padding, written: every byte of a captured node is the call's (spec #954)
  __nv_bfloat16 *out;
  float *partial_o;   // [rows][kv_heads][splits][group][kHeadDim]
  float2 *partial_ml;  // [rows][kv_heads][splits][group]: (max, sum), max in log2 units
};
static_assert(std::has_unique_object_representations_v<AttendArgs>,
              "no padding in a launch argument: every byte of a captured node is the call's");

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
  // GitHub #978: as a dependent of the hq rows' decode (attend's `dependent`) everything up to the K and V rows
  // is read before its wait: the queries, the lists and the counts were whole before that kernel released it.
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
  // GitHub #986: an indexed source lists where each key's K and V rows are in place of the key.
  const int32_t *list = (a.kv.index != nullptr ? a.kv.index : a.list) + static_cast<size_t>(row) * a.width;
  const float scale = kLog2e / sqrtf(static_cast<float>(kHeadDim));
  pdl::wait();
  pdl::launch_dependents();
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
          const size_t listed = a.kv.index != nullptr ? static_cast<size_t>(pos) : static_cast<size_t>(row) * a.width + (t0 + t);
          at = (listed * kv_heads + kvh) * kHeadDim;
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

// cp_async16 through L1 (.ca) as well as L2. GitHub #932: a prompt call's gathers took 1.5x the rows' bytes from
// L2 to L1 through L2 alone (.cg: Nsight Compute, 12.94 GB for 8.60 GB of rows, in both prompt forms) and ran 25%
// slower (a 2,048-row call ending at 65,536 tokens: 1,935 against 1,444 us on the RTX 5090); the same bytes land.
__device__ __forceinline__ void cp_async16_l1(void *dst, const void *src, bool valid) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(dst)), "l"(src), "r"(valid ? 16 : 0));
}

// stage_rows on PromptRows: an offset of -2 or less names own row -2 - r, from `own`; through L1.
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
    cp_async16_l1(&dst[t * kPitch + part * 8], from, r != -1);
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

// ---- GitHub #891's follow-up: attend_prompt's Dense form (qsa_sparse.h, PromptForm) ----------------
//
// A CTA of kPairs warps takes kPairRows consecutive positions [p0, p0 + kPairRows) of the call (p0 even)
// on one KV head, warp w the pair (p0 + 2w, p0 + 2w + 1): MMA rows 0-7 the first row's 8 query heads,
// 8-15 the second's. A pair starts at an even position so that its rows walk as many 32-key tiles (a
// row at q walks q / 32 + 1), a position outside the call reading as its pair's other row, never
// stored. The tile in shared memory holds a key's far row below `edge` (kGqaHqRecentKeys before the
// CTA's first row in the call) and its window row from there; beside it the CTA's rows' own rows, the
// far rows of [edge, last row - kGqaHqRecentKeys) (a later row of the CTA reads them far, its first
// from the window), and a zero row, which a row reads for every key past its own as the PerRow form's
// zero-filled tile rows. Rows are kPitch BF16 apart, as the PerRow form's, so that an ldmatrix's eight rows
// hit eight bank quads and a chunk's offset in a row is a constant.
// Each step is the PerRow form's (staged_prompt_attend_kernel: tile_scores, tile_softmax, tile_pv,
// write_out) on its operands in its order; its softmax's sum of the BF16 weights, four keys a part and
// the parts as its shuffles add them, is done here across the quad that holds a row's 32 scores. Three
// tile buffers turn: tile j's K in buffer 2j mod 3 and its V in 2j + 1 mod 3, so that tile j + 1's K is
// copied into tile j - 1's V buffer once every warp passed tile j's first barrier, and its V into tile
// j's K buffer once every warp passed tile j's scores: each a tile ahead, two barriers a tile.
constexpr int kPairs = 4;
constexpr int kPairThreads = 32 * kPairs;
constexpr int32_t kPairRows = 2 * kPairs;
constexpr uint32_t kRowBytes = kPitch * 2;                     // 528
constexpr uint32_t kDenseTileBytes = kTileTokens * kRowBytes;  // a tile buffer, K or V
// The own rows, then the far rows: a key a row of the CTA reads far from the side is below its last
// row's window and at or past its first's, so at most kPairRows - 1 of them.
constexpr uint32_t kSideRows = 2 * kPairRows - 1;
constexpr uint32_t kTileOffset = kPairs * 16 * kRowBytes;  // after each warp's 16 query rows
constexpr uint32_t kSideOffset = kTileOffset + 3 * kDenseTileBytes;
constexpr uint32_t kZeroOffset = kSideOffset + 2 * kSideRows * kRowBytes;
constexpr uint32_t kDenseSmemBytes = kZeroOffset + kHeadDim * 2;  // 100,832 bytes

struct PromptDenseArgs {
  PromptRows rows;
  const __nv_bfloat16 *q;
  __nv_bfloat16 *out;
  int32_t tokens;  // the call's rows
  int32_t q_heads;
  int32_t kv_heads;
  int32_t unused = 0;  // padding, written: every byte of a captured node is the call's (spec #954)
};
static_assert(std::has_unique_object_representations_v<PromptDenseArgs>,
              "no padding in a launch argument: every byte of a captured node is the call's");

__device__ __forceinline__ void cp_async16_at(uint32_t dst, const void *src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(valid ? 16 : 0));
}

__device__ __forceinline__ void ldsm_x4_at(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

__device__ __forceinline__ void ldsm_x4_trans_at(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

__device__ __forceinline__ uint32_t pack_bf16x2(__nv_bfloat16 lo, __nv_bfloat16 hi) {
  const __nv_bfloat162 v = __halves2bfloat162(lo, hi);
  return *reinterpret_cast<const uint32_t *>(&v);
}

// Where the CTA keeps its tiles and side rows, and the row a row at x reads key `key` from (role 0 K,
// 1 V; the tile's in `buffer`): the PerRow form's row_of in shared memory.
struct DenseLayout {
  uint32_t base;  // shared memory
  int32_t p0, edge;
  __device__ __forceinline__ uint32_t tile_row(int buffer, uint32_t t) const {
    return base + kTileOffset + static_cast<uint32_t>(buffer) * kDenseTileBytes + t * kRowBytes;
  }
  __device__ __forceinline__ uint32_t side_row(int role, uint32_t s) const {
    return base + kSideOffset + static_cast<uint32_t>(role) * kSideRows * kRowBytes + s * kRowBytes;
  }
  __device__ __forceinline__ uint32_t key_row(int buffer, int role, int32_t x, int32_t key, int32_t t0) const {
    constexpr int32_t kRecent = static_cast<int32_t>(ninfer::ops::kGqaHqRecentKeys);
    if (key > x) return base + kZeroOffset;
    if (key == x) return side_row(role, static_cast<uint32_t>(key - p0));
    if (key >= edge && key < x - kRecent) return side_row(role, static_cast<uint32_t>(kPairRows + key - edge));
    return tile_row(buffer, static_cast<uint32_t>(key - t0));
  }
};

template <int32_t kGroup>
__global__ void __launch_bounds__(kPairThreads, 1) dense_prompt_attend_kernel(PromptDenseArgs a) {
  static_assert(kGroup == 8, "a pair's two rows of 8 query heads fill the MMA's 16 rows");
  constexpr int32_t kRecent = static_cast<int32_t>(ninfer::ops::kGqaHqRecentKeys);
  constexpr int kChunks = kHeadDim / 8;
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const int kvh = static_cast<int>(blockIdx.x);
  const PromptRows p = a.rows;
  const int32_t kv_heads = a.kv_heads;
  const int32_t first = p.positions[0];
  const int32_t end = first + a.tokens;
  // The CTAs of the last positions, the longest, first.
  const int32_t p0 = (first & ~1) + static_cast<int32_t>(gridDim.y - 1 - blockIdx.y) * kPairRows;
  const int32_t lo = max(p0, first), hi = min(p0 + kPairRows, end) - 1;
  if (lo > hi) return;  // the grid's spare CTA when the call starts at an even position
  DenseLayout lay;
  lay.base = smem_addr(smem);
  lay.p0 = p0;
  lay.edge = lo - kRecent;
  const int32_t window_first = max(0, first - kRecent);

  const int32_t qa = p0 + 2 * warp, qb = qa + 1;
  const bool a_on = qa >= first && qa < end, b_on = qb >= first && qb < end;
  const bool both = a_on && b_on;
  const int32_t xa = a_on ? qa : qb, xb = b_on ? qb : qa;  // the row each half of the MMA reads as
  const int32_t warp_tiles = a_on || b_on ? max(xa, xb) / kTileTokens + 1 : 0;
  const int32_t tiles = hi / kTileTokens + 1;

  // Q: the pair's query heads, the warp's 16 rows; the zero row.
  uint8_t *qrows = smem + static_cast<uint32_t>(warp) * 16 * kRowBytes;
  for (int i = lane; i < 16 * kChunks; i += 32) {
    const int r = i / kChunks, c = i % kChunks;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (r < 8 ? a_on : b_on) {
      const int32_t row = (r < 8 ? qa : qb) - first;
      v = *reinterpret_cast<const uint4 *>(
          a.q + (static_cast<size_t>(row) * a.q_heads + kvh * kGroup + (r & 7)) * kHeadDim + c * 8);
    }
    *reinterpret_cast<uint4 *>(qrows + r * kRowBytes + c * 16) = v;
  }
  if (tid < kChunks) *reinterpret_cast<uint4 *>(smem + kZeroOffset + tid * 16) = make_uint4(0, 0, 0, 0);
  // The A fragments' rows (lane & 15) at their chunk (lane >> 4) of each 16-dimension step.
  const uint32_t qrow =
      smem_addr(qrows) + static_cast<uint32_t>(lane & 15) * kRowBytes + static_cast<uint32_t>(lane >> 4) * 16;

  // Tile j's K or V rows (`role`) into `buffer`: a key's far row below edge, its window row from there,
  // zeros past hi. A warp a row at a time (rows warp, warp + kPairs, ...), a lane a 16-byte chunk.
  const auto load_tile = [&](int32_t j, int role, int buffer) {
    const int32_t key0 = j * kTileTokens + warp;
    const __nv_bfloat16 *plane = (role == 0 ? p.k : p.v) + kvh * kHeadDim + lane * 8;
    const uint32_t dst = lay.tile_row(buffer, static_cast<uint32_t>(warp)) + static_cast<uint32_t>(lane) * 16;
#pragma unroll
    for (int i = 0; i < kTileTokens / kPairs; ++i) {
      const int32_t key = key0 + kPairs * i;
      const bool valid = key <= hi;
      const int64_t row = !valid ? 0 : key < lay.edge ? key : static_cast<int64_t>(p.window_row) + (key - window_first);
      cp_async16_at(dst + static_cast<uint32_t>(i * kPairs) * kRowBytes, plane + row * kv_heads * kHeadDim, valid);
    }
  };
  // The side rows: own rows of positions p0 + s, far rows of keys edge + s - kPairRows a row of the CTA reads far.
  for (int i = tid; i < 2 * static_cast<int>(kSideRows) * kChunks; i += kPairThreads) {
    const int role = i / (static_cast<int>(kSideRows) * kChunks);
    const int s = (i / kChunks) % static_cast<int>(kSideRows), c = i % kChunks;
    const __nv_bfloat16 *src = role == 0 ? p.k : p.v;
    bool valid;
    if (s < kPairRows) {
      const int32_t pos = p0 + s;
      valid = pos >= first && pos < end;
      if (valid) {
        src = (role == 0 ? p.own_k : p.own_v) + (static_cast<int64_t>(pos - first) * kv_heads + kvh) * kHeadDim;
      }
    } else {
      const int32_t key = lay.edge + (s - kPairRows);
      valid = key >= 0 && key < hi - kRecent;
      if (valid) src += (static_cast<int64_t>(key) * kv_heads + kvh) * kHeadDim;
    }
    cp_async16_at(lay.side_row(role, static_cast<uint32_t>(s)) + c * 16, src + c * 8, valid);
  }
  load_tile(0, 0, 0);
  cp_async_commit();
  load_tile(0, 1, 1);
  cp_async_commit();

  float o[kHeadDim / 8][4];
#pragma unroll
  for (int cb = 0; cb < kHeadDim / 8; ++cb) o[cb][0] = o[cb][1] = o[cb][2] = o[cb][3] = 0.0F;
  float m[2] = {neg_inf(), neg_inf()}, l[2] = {0.0F, 0.0F};
  const float scale = kLog2e / sqrtf(static_cast<float>(kHeadDim));
  int kbuf = 0, vbuf = 1;  // tile j's K and V buffers: 2j and 2j + 1 mod 3
  for (int32_t j = 0; j < tiles; ++j) {
    const int32_t t0 = j * kTileTokens;
    // A warp whose rows' lists ended runs the tile's scores and softmax, without a branch around their
    // shuffles, and keeps its maxima, sums and output.
    const bool computes = j < warp_tiles;
    // The 8-key block of the pair's own keys and of its first row's window edge (key qa - kRecent), in
    // the tile: where its rows read a key from different copies.
    const int32_t own = qa - t0, rim = qa - kRecent - t0;
    cp_async_wait<1>();  // tile j's K is in (its V may still be coming)
    __syncthreads();     // and every warp is past tile j - 1's P V
    const int next_k = vbuf == 2 ? 0 : vbuf + 1;  // tile j - 1's V buffer
    if (j + 1 < tiles) load_tile(j + 1, 0, next_k);
    cp_async_commit();
    float x[4][4];
    {
      // S = Q K^T, 8 keys a block (the PerRow form's warp `nt`), masked past each row's own key.
      const int split = both ? ((own >> 3) >= 0 && (own >> 3) < 4   ? own >> 3
                                : (rim >> 3) >= 0 && (rim >> 3) < 4 ? rim >> 3
                                                                    : -1)
                             : -1;
      const uint32_t at = static_cast<uint32_t>(lane >> 3) * 16;  // the lane's chunk of a step pair
      uint32_t ra[4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) ra[nt] = lay.key_row(kbuf, 0, xa, t0 + nt * 8 + (lane & 7), t0) + at;
      const uint32_t rb = split >= 0 ? lay.key_row(kbuf, 0, xb, t0 + split * 8 + (lane & 7), t0) + at : 0u;
      float s[4][4], s2[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0F;
#pragma unroll
      for (int ks = 0; ks < kHeadDim / 16; ks += 2) {
        uint32_t q0[4], q1[4];
        ldsm_x4_at(q0, qrow + ks * 32);
        ldsm_x4_at(q1, qrow + ks * 32 + 32);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          uint32_t b[4];
          ldsm_x4_at(b, ra[nt] + ks * 32);
          mma_bf16(s[nt], q0, b[0], b[1]);
          mma_bf16(s[nt], q1, b[2], b[3]);
        }
        if (split >= 0) {
          uint32_t b[4];
          ldsm_x4_at(b, rb + ks * 32);
          mma_bf16(s2, q0, b[0], b[1]);
          mma_bf16(s2, q1, b[2], b[3]);
        }
      }
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        if (nt == split) {
          s[nt][2] = s2[2];
          s[nt][3] = s2[3];
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int32_t k = t0 + nt * 8 + 2 * tig + (e & 1);
          x[nt][e] = k <= (e < 2 ? xa : xb) ? __fmul_rn(s[nt][e], scale) : neg_inf();
        }
      }
    }
    // Online softmax, per half h (MMA row g, then g + 8): tile_softmax's maximum, BF16 weights, and
    // their sum: part P (keys 4P .. 4P + 3) first to last, held by this quad's lanes 2 (P & 1) and
    // 2 (P & 1) + 1 of block P / 2, each of which adds the four in that order; then the parts as its
    // xor-1, 2, 4 shuffles add them.
    float alpha[2];
    uint32_t pa[2][4];  // P as the A fragments of the two 16-key steps
    {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float mt = neg_inf();
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) mt = fmaxf(mt, fmaxf(x[nt][2 * h], x[nt][2 * h + 1]));
        mt = fmaxf(mt, __shfl_xor_sync(0xFFFFFFFFu, mt, 1));
        mt = fmaxf(mt, __shfl_xor_sync(0xFFFFFFFFu, mt, 2));
        const float m_old = m[h];
        const float m_new = fmaxf(m_old, mt);
        uint32_t pw[4];  // the lane's two weights of each block, as BF16 pairs
        float pair[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          pw[nt] = pack_bf16x2(
              __float2bfloat16_rn(m_new == neg_inf() ? 0.0F : exp2f(__fsub_rn(x[nt][2 * h], m_new))),
              __float2bfloat16_rn(m_new == neg_inf() ? 0.0F : exp2f(__fsub_rn(x[nt][2 * h + 1], m_new))));
          const uint32_t nw = __shfl_xor_sync(0xFFFFFFFFu, pw[nt], 1);  // the other lane's of the part
          const uint32_t w0 = tig & 1 ? nw : pw[nt], w1 = tig & 1 ? pw[nt] : nw;  // the part's keys 0-1, 2-3
          float part = 0.0F;
          part += __uint_as_float(w0 << 16);
          part += __uint_as_float(w0 & 0xFFFF0000u);
          part += __uint_as_float(w1 << 16);
          part += __uint_as_float(w1 & 0xFFFF0000u);
          pair[nt] = part + __shfl_xor_sync(0xFFFFFFFFu, part, 2);
        }
        const float lt = (pair[0] + pair[1]) + (pair[2] + pair[3]);
        alpha[h] = m_new == neg_inf() ? 1.0F : exp2f(__fsub_rn(m_old, m_new));
        const float l_new = __fmaf_rn(alpha[h], l[h], lt);
        if (computes) {
          l[h] = l_new;
          m[h] = m_new;
        }
        pa[0][h] = pw[0];
        pa[0][2 + h] = pw[1];
        pa[1][h] = pw[2];
        pa[1][2 + h] = pw[3];
      }
    }
    cp_async_wait<1>();  // tile j's V is in (tile j + 1's K may still be coming)
    __syncthreads();     // and every warp is past tile j's scores
    if (j + 1 < tiles) load_tile(j + 1, 1, kbuf);
    cp_async_commit();
    if (computes) {
      // O = alpha O + P V, the two 16-key steps in order.
#pragma unroll
      for (int cb = 0; cb < kHeadDim / 8; ++cb) {
        o[cb][0] *= alpha[0];
        o[cb][1] *= alpha[0];
        o[cb][2] *= alpha[1];
        o[cb][3] *= alpha[1];
      }
#pragma unroll
      for (int kk = 0; kk < kTileTokens / 16; ++kk) {
        const int32_t key = t0 + kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
        const uint32_t at = static_cast<uint32_t>(lane >> 4) * 16;  // the lane's chunk of a column pair
        const uint32_t ra = lay.key_row(vbuf, 1, xa, key, t0) + at;
        if (both && ((own >> 4) == kk || (rim >> 4) == kk)) {
          // Each row's half on its own copies, in place (GitHub #914: no copy of the accumulators, so no
          // spill): the first row's P (the A fragment's registers 0 and 2, MMA rows 0-7) on the first
          // row's V, then the second row's (registers 1 and 3, rows 8-15) on the second's. An output
          // element depends on its A row, B column and accumulator only, and the other row's zero A rows
          // add exact zeros to it: each half gets the one MMA the PerRow form runs for its row.
          const uint32_t rb = lay.key_row(vbuf, 1, xb, key, t0) + at;
          const uint32_t first_row[4] = {pa[kk][0], 0u, pa[kk][2], 0u};
          const uint32_t second_row[4] = {0u, pa[kk][1], 0u, pa[kk][3]};
#pragma unroll
          for (int cb = 0; cb < kHeadDim / 8; cb += 2) {
            uint32_t b[4];
            ldsm_x4_trans_at(b, ra + cb * 16);
            mma_bf16(o[cb], first_row, b[0], b[1]);
            mma_bf16(o[cb + 1], first_row, b[2], b[3]);
            ldsm_x4_trans_at(b, rb + cb * 16);
            mma_bf16(o[cb], second_row, b[0], b[1]);
            mma_bf16(o[cb + 1], second_row, b[2], b[3]);
          }
        } else {
#pragma unroll
          for (int cb = 0; cb < kHeadDim / 8; cb += 2) {
            uint32_t b[4];
            ldsm_x4_trans_at(b, ra + cb * 16);
            mma_bf16(o[cb], pa[kk], b[0], b[1]);
            mma_bf16(o[cb + 1], pa[kk], b[2], b[3]);
          }
        }
      }
    }
    kbuf = next_k;
    vbuf = vbuf == 0 ? 2 : vbuf - 1;  // 2j + 3 mod 3: tile j's K buffer
  }
  cp_async_wait<0>();

  // write_out's one split: O / l in BF16, the rows the call holds.
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if (!(h == 0 ? a_on : b_on)) continue;
    const float inv = l[h] > 0.0F ? 1.0F / l[h] : 0.0F;
    __nv_bfloat16 *dst =
        a.out + (static_cast<size_t>((h == 0 ? qa : qb) - first) * a.q_heads + kvh * kGroup + g) * kHeadDim + 2 * tig;
#pragma unroll
    for (int cb = 0; cb < kHeadDim / 8; ++cb) {
      *reinterpret_cast<__nv_bfloat162 *>(dst + cb * 8) =
          __floats2bfloat162_rn(o[cb][2 * h] * inv, o[cb][2 * h + 1] * inv);
    }
  }
}

// ---- GitHub #932: the pair walk, attend_prompt's Union form of 2 rows (GitHub #949; qsa_sparse.h, PromptForm) --
//
// A CTA of the Staged walk a KV head's pair of positions (qa, qa + 1), qa even: MMA rows 0-7 the first
// row's 8 query heads, rows 8-15 the second's, where the PerRow form leaves rows 8-15 empty. It walks
// the union of the two rows' lists in 32-key tiles, merged a tile ahead by a fifth warp while the four
// compute (merged by warp 0 after its scores, it held the other three at the barrier): a key both rows read
// from the same copy is one entry, gathered once and scored for both; a key one row lists only, and a
// key the rows read from different copies (qa, the first row's own and the second's window row, and
// qa - kGqaHqRecentKeys, the first row's window row and the second's far row), is an entry of its own,
// its score -inf for the other row, so its weight there is exactly 0. A row outside the call lists
// nothing: the other row then walks its own list's tiles, with the PerRow form's operands in its order.
// Merged, a row's softmax steps over the union's tiles, not its list's: other bits than the PerRow form's.
constexpr int kMergeWarp = kThreads / 32;      // the warp after the four that compute
constexpr int kPairWalkThreads = kThreads + 32;
struct PairSmem {
  StagedSmem st;  // st.rows: a tile's K/V row offsets (stage_prompt_rows), two slots as the Staged walk's
  int32_t bits[2][kTileTokens];  // a tile's entries: bit 0 the first row reads it, bit 1 the second
  int32_t count[2];              // a tile's entries; 0 past the union
  int32_t ea[kTileTokens], eb[kTileTokens];  // the merge's two windows of keys
};

// tile_scores on a pair's tile: an entry's score -inf for a row that does not read it.
__device__ __forceinline__ void pair_tile_scores(StagedSmem &sm, const uint32_t (&qf)[kHeadDim / 16][4],
                                                 const int32_t *bits, float scale, int warp, int lane) {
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
    sm.s[r][t] = (bits[t] >> (j >> 1)) & 1 ? s[j] * scale : neg_inf();
  }
}

template <int32_t kGroup>
__global__ void __launch_bounds__(kPairWalkThreads) pair_prompt_attend_kernel(AttendArgs a, PromptRows p, int32_t from) {
  static_assert(kGroup == 8, "a pair's two rows of 8 query heads fill the MMA's 16 rows");
  constexpr int32_t kRecent = static_cast<int32_t>(ninfer::ops::kGqaHqRecentKeys);
  constexpr int32_t kPast = 0x7FFFFFFF;  // a window's key past its list
#if !IGNIS_F32_ACCUMULATE_MMA
  __trap();  // below compute capability 12.0 the Union form refuses (attend_prompt_form, full_rate.h)
#else
  __shared__ __align__(16) PairSmem sm;
  const int kvh = static_cast<int>(blockIdx.x);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const int32_t kv_heads = a.kv.kv_heads;
  const int32_t first = p.positions[0];
  const int32_t end = first + a.tokens;
  // GitHub #949: the rows from `from` on (the Union form's pairs: union_first's), the call's own before it.
  const int32_t start = max(first, from);
  const int32_t qa = (start & ~1) + 2 * static_cast<int32_t>(blockIdx.y), qb = qa + 1;
  const bool a_on = qa >= start && qa < end, b_on = qb < end;
  if (!a_on && !b_on) return;  // the grid's spare CTA
  const int32_t window_first = max(0, first - kRecent);
  const int32_t ca = a_on ? a.counts[qa - first] : 0, cb = b_on ? a.counts[qb - first] : 0;
  const int32_t *la = a.list + static_cast<size_t>(max(qa - first, 0)) * a.width;
  const int32_t *lb = a.list + static_cast<size_t>(qb - first) * a.width;

  // Q: rows 0-7 the first row's query heads, 8-15 the second's, zero for a row outside the call.
  for (int c = tid; warp < kMergeWarp && c < kRowsM * (kHeadDim / 8); c += kThreads) {
    const int r = c / (kHeadDim / 8), part = c % (kHeadDim / 8);
    uint4 v = make_uint4(0, 0, 0, 0);
    if (r < kGroup ? a_on : b_on) {
      v = *reinterpret_cast<const uint4 *>(
          a.q + (static_cast<size_t>((r < kGroup ? qa : qb) - first) * a.q_heads + kvh * kGroup + (r & 7)) * kHeadDim +
          part * 8);
    }
    *reinterpret_cast<uint4 *>(&sm.st.k[r * kPitch + part * 8]) = v;
  }
  if (tid < kRowsM) {
    sm.st.m[tid] = neg_inf();
    sm.st.l[tid] = 0.0F;
  }

  // The row of key `pos` for the reading row at x: staged_prompt_attend_kernel's row_of.
  const auto row_of = [&](int32_t pos, int32_t x) -> int64_t {
    if (pos == x) return -2 - (static_cast<int64_t>(pos - first) * kv_heads + kvh);
    const int64_t r = pos >= x - kRecent ? static_cast<int64_t>(p.window_row) + (pos - window_first) : pos;
    return r * kv_heads + kvh;
  };
  // A listed key as the merge orders it: 2 pos, plus the reading row (0 or 1) where the rows read
  // different copies, so those two stay apart and the first row's comes first.
  const auto key_of = [&](int32_t pos, int32_t row) -> int32_t {
    return pos < 0 ? kPast : 2 * pos + (pos == qa || pos == qa - kRecent ? row : 0);
  };
  // The merge warp: the union's next tile from cursors (ia, ib) into slot `s`, its list entries `pa` / `pb`
  // (lane t: entry cursor + t, -1 past the list) read before; the cursors move past it.
  const auto merge = [&](int32_t &ia, int32_t &ib, int32_t pa, int32_t pb, int s) {
    const int32_t ka = key_of(pa, 0), kb = key_of(pb, 1);
    sm.ea[lane] = ka;
    sm.eb[lane] = kb;
    __syncwarp();
    // Each key's rank among the union's: the keys below it in its own window (its lane), plus those
    // below it in the other window, less those already counted as both rows'.
    int na = 0, nb = 0;
#pragma unroll
    for (int step = 16; step > 0; step >>= 1) {
      if (sm.eb[na + step - 1] < ka) na += step;
      if (sm.ea[nb + step - 1] < kb) nb += step;
    }
    na += sm.eb[na] < ka;  // the steps reach 31: the 32nd
    nb += sm.ea[nb] < kb;
    const bool both_a = ka != kPast && na < kTileTokens && sm.eb[na] == ka;
    const bool both_b = kb != kPast && nb < kTileTokens && sm.ea[nb] == kb;
    const unsigned below = (1u << lane) - 1u;
    const int rank_a = lane + na - __popc(__ballot_sync(0xFFFFFFFFu, both_a) & below);
    const int rank_b = lane + nb - __popc(__ballot_sync(0xFFFFFFFFu, both_b) & below);
    const bool out_a = ka != kPast && rank_a < kTileTokens, out_b = kb != kPast && !both_b && rank_b < kTileTokens;
    const int count = __popc(__ballot_sync(0xFFFFFFFFu, out_a)) + __popc(__ballot_sync(0xFFFFFFFFu, out_b));
    const int32_t last = static_cast<int32_t>(
        __reduce_max_sync(0xFFFFFFFFu, static_cast<uint32_t>(max(out_a ? ka : 0, out_b ? kb : 0))));
    if (lane >= count) {
      sm.st.rows[s][lane] = -1;
      sm.bits[s][lane] = 0;
    }
    if (out_a) {
      sm.st.rows[s][rank_a] = row_of(pa, qa);
      sm.bits[s][rank_a] = both_a ? 3 : 1;
    }
    if (out_b) {
      sm.st.rows[s][rank_b] = row_of(pb, qb);
      sm.bits[s][rank_b] = 2;
    }
    if (lane == 0) sm.count[s] = count;
    ia += count == 0 ? 0 : __popc(__ballot_sync(0xFFFFFFFFu, ka != kPast && ka <= last));
    ib += count == 0 ? 0 : __popc(__ballot_sync(0xFFFFFFFFu, kb != kPast && kb <= last));
  };
  const auto entry = [&](const int32_t *list, int32_t count, int32_t i) { return i < count ? list[i] : -1; };

  const bool computes = warp < kMergeWarp;
  int32_t ia = 0, ib = 0;  // the merge warp: the cursors past the tiles merged so far
  if (!computes) merge(ia, ib, entry(la, ca, lane), entry(lb, cb, lane), 0);
  __syncthreads();
  uint32_t qf[kHeadDim / 16][4];
  if (computes) q_fragments(qf, sm.st.k, lane);
  __syncthreads();  // Q is in registers: the K buffer takes the tiles
  if (computes && sm.count[0] > 0) stage_prompt_rows(sm.st.k, p.k, p.own_k, sm.st.rows[0], tid);
  cp_async_commit();
  if (computes && sm.count[0] > 0) stage_prompt_rows(sm.st.v, p.v, p.own_v, sm.st.rows[0], tid);
  cp_async_commit();

  float o[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0F;
  const float scale = kLog2e / sqrtf(static_cast<float>(kHeadDim));
  for (int32_t j = 0; sm.count[j & 1] > 0; ++j) {
    int32_t pa = -1, pb = -1;  // the merge warp: the next tile's list entries, read before they are merged
    if (!computes) {
      pa = entry(la, ca, ia + lane);
      pb = entry(lb, cb, ib + lane);
    }
    cp_async_wait<1>();  // tile j's K is in (its V may still be coming)
    __syncthreads();
    if (computes) {
      pair_tile_scores(sm.st, qf, sm.bits[j & 1], scale, warp, lane);
    } else {
      merge(ia, ib, pa, pb, (j + 1) & 1);
    }
    __syncthreads();  // every warp is past tile j's K; S and tile j + 1's entries are visible
    const bool next = sm.count[(j + 1) & 1] > 0;
    if (computes && next) stage_prompt_rows(sm.st.k, p.k, p.own_k, sm.st.rows[(j + 1) & 1], tid);
    cp_async_commit();
    if (computes) tile_softmax(sm.st, tid);
    cp_async_wait<1>();  // tile j's V is in (tile j + 1's K may still be coming)
    __syncthreads();
    if (computes) tile_pv(sm.st, o, warp, lane);
    __syncthreads();  // every warp is past tile j's V and P
    if (computes && next) stage_prompt_rows(sm.st.v, p.v, p.own_v, sm.st.rows[(j + 1) & 1], tid);
    cp_async_commit();
  }
  cp_async_wait<0>();

  // write_out's one split for each row the call holds.
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    if (!computes || !(half == 0 ? a_on : b_on)) continue;
    const int r = g + half * 8;
    const float inv = sm.st.l[r] > 0.0F ? 1.0F / sm.st.l[r] : 0.0F;
    __nv_bfloat16 *dst =
        a.out + (static_cast<size_t>((half == 0 ? qa : qb) - first) * a.q_heads + kvh * kGroup + g) * kHeadDim;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int col = 64 * warp + nt * 8 + 2 * tig;
      *reinterpret_cast<__nv_bfloat162 *>(dst + col) =
          __floats2bfloat162_rn(o[nt][2 * half] * inv, o[nt][2 * half + 1] * inv);
    }
  }
#endif
}

// ---- GitHub #949: attend_prompt's Union form on a listed selection (qsa_sparse.h, PromptForm) -------
//
// A CTA a KV head's group of kRows consecutive positions [q0, q0 + kRows), q0 a multiple of kRows: MMA row
// 8 i + h the h-th query head of the group's row i, kRows / 2 m16 tiles, two warps a tile -- warp (mt, half)
// scores the tile's keys 16 half .. 16 half + 15 for the tile's rows and runs P V on the output columns
// 128 half .. 128 half + 127 -- and a merge warp, which writes the union's next 32-key tile while the
// others compute the current one. They meet at one barrier a tile, the compute warps' other three steps
// on a barrier of their own, so the merge has a whole tile's time.
//
// The merge, a tile: each row's next 32 list entries (lane t its entry t); lo, the least of them, and hi,
// the least 32nd entry of a row with more left, below which every row's entries are loaded; a bitmap a row
// over [lo, min(lo + kUnionWindow - 1, hi)], their union word by word, a scan of the words' counts, and
// lane t the union's t-th entry by a search over the counts and its word's bits, with the bits of the rows
// that list it. It consumes every entry up to the tile's last (the window's end on a tile it does not
// fill). One row left, its entries are the tile, as the Staged walk's: so a group with one row in the call
// walks that row's tiles. A key the group's rows read from different copies (qsa_sparse.h) is consumed
// into a table instead, and the last tile holds an entry for each (key, copy) a row reads: at most
// 4 kRows - 3 of them. Every other key is the same copy for every row, the first row's.
//
// Each step on a row's operands is the PerRow form's in its order -- tile_scores's products, tile_softmax's
// maximum, weights and their sum (four keys a part in order, then the parts as its shuffles add them),
// tile_pv's products, write_out's -- so a row's state moves only by the keys its own tiles hold, and a
// tile in which a row lists nothing leaves it as it was (its weights exactly 0, its alpha exactly 1).
constexpr int32_t kUnionWords = 128;  // the merge's window, 4 words a lane
constexpr int32_t kUnionWindow = 32 * kUnionWords;
constexpr int32_t kUnionPast = 0x7FFFFFFF;  // a lane past its row's entries
// The 64-token grid served cuts are on (the GDN prefill's chunks), which every group size divides.
constexpr int32_t kPromptCutGrid = 64;

template <int32_t kRows>
struct UnionShape {
  static_assert(kRows == 4 || kRows == 8, "a group of 4 or 8 rows (groups of 2 take the pair walk)");
  static constexpr int kTiles = kRows / 2;                // m16 tiles: two rows of 8 query heads each
  static constexpr int kM = 16 * kTiles;                  // MMA rows
  static constexpr int kComputeThreads = 64 * kTiles;     // two warps a m16 tile
  static constexpr int kThreads = kComputeThreads + 32;  // and the merge warp
  // CTAs an SM: two of 4 rows (their shared memory holds two, their registers capped so), one of 8.
  static constexpr int kMinBlocks = kRows == 8 ? 1 : 2;
};

template <int32_t kRows>
struct UnionSmem {
  static constexpr int kM = UnionShape<kRows>::kM;
  __nv_bfloat16 kv[2 * kTileTokens * kPitch];  // a tile's K rows, then its V rows; the group's Q before the walk
  float s[kM][kTileTokens];
  __nv_bfloat16 p[kM * kPPitch];
  float m[kM], l[kM], alpha[kM];
  int64_t rows[2][kTileTokens];  // a tile's K/V row offsets (stage_prompt_rows's), -1 past its entries
  int32_t bits[2][kTileTokens];  // a tile's entries: bit i, the group's row i reads it
  int32_t count[2];              // a tile's entries; 0 past the walk
  uint32_t row_words[kRows][kUnionWords];  // the merge's window: a row's entries, a bit a position
  uint32_t union_words[kUnionWords];
  int32_t word_end[kUnionWords];  // the union's entries up to and including each word
  uint32_t mixed[2 * kRows];      // the rows that list each key the rows read from different copies
};

// The n-th (from 0) set bit of m, which has more than n.
__device__ __forceinline__ int nth_set_bit(uint32_t m, int n) {
  int at = 0;
#pragma unroll
  for (int w = 16; w > 0; w >>= 1) {
    const int below = __popc(m & ((1u << w) - 1u));
    if (n >= below) {
      n -= below;
      m >>= w;
      at += w;
    }
  }
  return at;
}

// stage_prompt_rows for kN threads.
template <int kN>
__device__ __forceinline__ void stage_union_rows(__nv_bfloat16 *dst, const __nv_bfloat16 *src,
                                                 const __nv_bfloat16 *own, const int64_t *rows, int tid) {
#pragma unroll
  for (int i = 0; i < kTileTokens * (kHeadDim / 8) / kN; ++i) {
    const int c = tid + i * kN;
    const int t = c / (kHeadDim / 8), part = c % (kHeadDim / 8);
    const int64_t r = rows[t];
    const __nv_bfloat16 *from = r >= 0    ? src + r * kHeadDim + part * 8
                                : r <= -2 ? own + (-2 - r) * kHeadDim + part * 8
                                          : src;
    cp_async16_l1(&dst[t * kPitch + part * 8], from, r != -1);
  }
}

// The compute warps' own barrier (barrier 0 is the CTA's, __syncthreads).
template <int kN>
__device__ __forceinline__ void compute_barrier() {
  asm volatile("bar.sync 1, %0;\n" ::"n"(kN) : "memory");
}

// tile_scores on the warp's 16 keys for its m16 tile's rows: an entry's score -inf for a row that does not read it.
template <int32_t kRows>
__device__ __forceinline__ void union_scores(UnionSmem<kRows> &sm, const uint32_t (&qf)[kHeadDim / 16][4],
                                             const int32_t *bits, float scale, int mt, int half, int lane) {
  const int g = lane >> 2, tig = lane & 3;
  float s[2][4] = {{0.0F, 0.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 0.0F, 0.0F}};
#pragma unroll
  for (int ks = 0; ks < kHeadDim / 16; ks += 2) {
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      uint32_t b[4];
      ldsm_x4(b, &sm.kv[(16 * half + 8 * nt + (lane & 7)) * kPitch + ks * 16 + (lane >> 3) * 8]);
      mma_bf16(s[nt], qf[ks], b[0], b[1]);
      mma_bf16(s[nt], qf[ks + 1], b[2], b[3]);
    }
  }
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int r = 16 * mt + g + (j >> 1) * 8, t = 16 * half + 8 * nt + 2 * tig + (j & 1);
      sm.s[r][t] = (bits[t] >> (r >> 3)) & 1 ? s[nt][j] * scale : neg_inf();
    }
  }
}

// tile_softmax on the group's rows, 4 threads a row and 8 keys each: its maximum, its BF16 weights, and their
// sum as tile_softmax adds it (two of its parts of four keys a thread, each in order, then the parts by the
// same tree its shuffles make).
template <int32_t kRows>
__device__ __forceinline__ void union_softmax(UnionSmem<kRows> &sm, int tid) {
  const int r = tid >> 2, quarter = tid & 3;
  float x[8], mt = neg_inf();
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    x[j] = sm.s[r][quarter * 8 + j];
    mt = fmaxf(mt, x[j]);
  }
  mt = fmaxf(mt, __shfl_xor_sync(0xFFFFFFFFu, mt, 1));
  mt = fmaxf(mt, __shfl_xor_sync(0xFFFFFFFFu, mt, 2));
  const float m_old = sm.m[r];
  const float m_new = fmaxf(m_old, mt);
  float part[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    float lt = 0.0F;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const __nv_bfloat16 p = __float2bfloat16_rn(m_new == neg_inf() ? 0.0F : exp2f(x[4 * h + j] - m_new));
      sm.p[r * kPPitch + quarter * 8 + 4 * h + j] = p;
      lt += __bfloat162float(p);  // the weights P V uses
    }
    part[h] = lt;
  }
  float lt = part[0] + part[1];
  lt += __shfl_xor_sync(0xFFFFFFFFu, lt, 1);
  lt += __shfl_xor_sync(0xFFFFFFFFu, lt, 2);
  __syncwarp();
  if (quarter == 0) {
    const float alpha = m_new == neg_inf() ? 1.0F : exp2f(m_old - m_new);
    sm.alpha[r] = alpha;
    sm.l[r] = sm.l[r] * alpha + lt;
    sm.m[r] = m_new;
  }
}

// tile_pv on the warp's m16 tile and its 128 output columns.
template <int32_t kRows>
__device__ __forceinline__ void union_pv(const UnionSmem<kRows> &sm, float (&o)[16][4], int mt, int half, int lane) {
  const int g = lane >> 2;
  const float a_lo = sm.alpha[16 * mt + g], a_hi = sm.alpha[16 * mt + g + 8];
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    o[nt][0] *= a_lo;
    o[nt][1] *= a_lo;
    o[nt][2] *= a_hi;
    o[nt][3] *= a_hi;
  }
  const __nv_bfloat16 *v = sm.kv + kTileTokens * kPitch;
#pragma unroll
  for (int ks = 0; ks < kTileTokens / 16; ++ks) {
    uint32_t pa[4];
    ldsm_x4(pa, &sm.p[(16 * mt + (lane & 15)) * kPPitch + ks * 16 + (lane >> 4) * 8]);
#pragma unroll
    for (int nt = 0; nt < 16; nt += 2) {
      uint32_t b[4];
      ldsm_x4_trans(b, &v[(ks * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * kPitch + 128 * half + nt * 8 +
                          (lane >> 4) * 8]);
      mma_bf16(o[nt], pa, b[0], b[1]);
      mma_bf16(o[nt + 1], pa, b[2], b[3]);
    }
  }
}

template <int32_t kRows>
__global__ void __launch_bounds__(UnionShape<kRows>::kThreads, UnionShape<kRows>::kMinBlocks)
    union_prompt_attend_kernel(AttendArgs a, PromptRows p, int32_t union_from) {
  constexpr int32_t kRecent = static_cast<int32_t>(ninfer::ops::kGqaHqRecentKeys);
  constexpr int kComputeThreads = UnionShape<kRows>::kComputeThreads;
  constexpr int kM = UnionShape<kRows>::kM;
  constexpr unsigned kFull = 0xFFFFFFFFu;
#if !IGNIS_F32_ACCUMULATE_MMA
  __trap();  // below compute capability 12.0 the Union form refuses (attend_prompt_form, full_rate.h)
#else
  extern __shared__ __align__(16) uint8_t union_smem[];
  UnionSmem<kRows> &sm = *reinterpret_cast<UnionSmem<kRows> *>(union_smem);
  const int kvh = static_cast<int>(blockIdx.x);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int32_t kv_heads = a.kv.kv_heads;
  const int32_t first = p.positions[0];
  const int32_t end = first + a.tokens;
  const int32_t start = max(first, union_from);
  const int32_t q0 = (start & ~(kRows - 1)) + kRows * static_cast<int32_t>(blockIdx.y);
  const int32_t lo = max(q0, start), hi = min(q0 + kRows, end) - 1;  // the group's rows in the call
  if (lo > hi) return;  // the grid's spare CTA
  const int32_t window_first = max(0, first - kRecent);
  const bool merges = tid >= kComputeThreads;
  const int mt = warp >> 1, half = warp & 1;

  // Copy c of key pos (0 far, 1 window, 2 own) as an offset of stage_prompt_rows's.
  const auto copy_row = [&](int32_t pos, int c) -> int64_t {
    if (c == 2) return -2 - (static_cast<int64_t>(pos - first) * kv_heads + kvh);
    const int64_t r = c == 1 ? static_cast<int64_t>(p.window_row) + (pos - window_first) : pos;
    return r * kv_heads + kvh;
  };
  // The copy the row at x reads key pos from: staged_prompt_attend_kernel's row_of.
  const auto copy_of = [&](int32_t pos, int32_t x) { return pos == x ? 2 : pos >= x - kRecent ? 1 : 0; };
  const bool several = lo < hi;
  // A key the group's rows read from different copies: walked last.
  const auto split = [&](int32_t pos) {
    return several && ((pos >= lo - kRecent && pos < hi - kRecent) || (pos >= lo && pos <= hi));
  };
  const auto split_index = [&](int32_t pos) { return pos < hi - kRecent ? pos - (lo - kRecent) : (hi - lo) + (pos - lo); };

  // The merge warp's walk: each row's cursor in its list.
  int32_t cur[kRows], cnt[kRows];
  const int32_t *list[kRows];
#pragma unroll
  for (int i = 0; i < kRows; ++i) {
    const int32_t x = q0 + i;
    const bool in = x >= lo && x <= hi;
    cur[i] = 0;
    cnt[i] = in && merges ? a.counts[x - first] : 0;
    list[i] = a.list + static_cast<size_t>(in ? x - first : 0) * a.width;
  }
  int stage = 0;  // 0 the walk, 1 the split keys' tile, 2 done
  // The union's next tile into slot `s`.
  const auto merge = [&](int s) {
    const unsigned below = (1u << lane) - 1u;
    while (stage == 0) {
      __syncwarp();
      int left = 0, one = 0;
#pragma unroll
      for (int i = 0; i < kRows; ++i) {
        if (cur[i] < cnt[i]) {
          ++left;
          one = i;
        }
      }
      if (left == 0) {
        stage = 1;
        break;
      }
      int32_t cand[kRows];
#pragma unroll
      for (int i = 0; i < kRows; ++i) cand[i] = cur[i] + lane < cnt[i] ? list[i][cur[i] + lane] : kUnionPast;
      int32_t top = kUnionPast, least = kUnionPast;  // every row's entries below top are loaded
#pragma unroll
      for (int i = 0; i < kRows; ++i) {
        const int32_t last = __shfl_sync(kFull, cand[i], 31);
        if (cur[i] + kTileTokens < cnt[i]) top = min(top, last);
        if (cand[i] != kUnionPast && !split(cand[i])) least = min(least, cand[i]);
      }
      least = static_cast<int32_t>(__reduce_min_sync(kFull, static_cast<uint32_t>(least)));
      int32_t upto = top;  // the entries the tile consumes: those up to it
      int emitted = 0;
      if (least != kUnionPast && left == 1) {
        // One row left: its entries, in order.
        int32_t c = kUnionPast;
#pragma unroll
        for (int i = 0; i < kRows; ++i) c = i == one ? cand[i] : c;
        const bool take = c != kUnionPast && !split(c);
        const unsigned taken = __ballot_sync(kFull, take);
        emitted = __popc(taken);
        if (take) {
          const int rank = __popc(taken & below);
          sm.rows[s][rank] = copy_row(c, copy_of(c, lo));
          sm.bits[s][rank] = 1 << one;
        }
      } else if (least != kUnionPast) {
        const int32_t wend = top - least >= kUnionWindow ? least + kUnionWindow - 1 : top;
#pragma unroll
        for (int i = 0; i < kRows; ++i) {
#pragma unroll
          for (int k = 0; k < kUnionWords / 32; ++k) sm.row_words[i][lane * (kUnionWords / 32) + k] = 0u;
        }
        __syncwarp();
#pragma unroll
        for (int i = 0; i < kRows; ++i) {
          const int32_t c = cand[i];
          if (c != kUnionPast && c <= wend && !split(c)) {
            const int32_t off = c - least;
            atomicOr(&sm.row_words[i][off >> 5], 1u << (off & 31));
          }
        }
        __syncwarp();
        uint32_t u[kUnionWords / 32];
        int mine = 0;
#pragma unroll
        for (int k = 0; k < kUnionWords / 32; ++k) {
          u[k] = 0u;
#pragma unroll
          for (int i = 0; i < kRows; ++i) u[k] |= sm.row_words[i][lane * (kUnionWords / 32) + k];
          mine += __popc(u[k]);
        }
        int incl = mine;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
          const int t = __shfl_up_sync(kFull, incl, d);
          if (lane >= d) incl += t;
        }
        const int total = __shfl_sync(kFull, incl, 31);
        int run = incl - mine;
#pragma unroll
        for (int k = 0; k < kUnionWords / 32; ++k) {
          run += __popc(u[k]);
          sm.union_words[lane * (kUnionWords / 32) + k] = u[k];
          sm.word_end[lane * (kUnionWords / 32) + k] = run;
        }
        __syncwarp();
        emitted = min(total, kTileTokens);
        int32_t pos = 0;
        if (lane < emitted) {
          int w = 0;  // the first word whose entries reach past `lane`
#pragma unroll
          for (int step = kUnionWords / 2; step > 0; step >>= 1) {
            if (sm.word_end[w + step - 1] <= lane) w += step;
          }
          const int bit = nth_set_bit(sm.union_words[w], lane - (w == 0 ? 0 : sm.word_end[w - 1]));
          pos = least + 32 * w + bit;
          int32_t mask = 0;
#pragma unroll
          for (int i = 0; i < kRows; ++i) mask |= static_cast<int32_t>((sm.row_words[i][w] >> bit) & 1u) << i;
          sm.rows[s][lane] = copy_row(pos, copy_of(pos, lo));
          sm.bits[s][lane] = mask;
        }
        const int32_t last = __shfl_sync(kFull, pos, kTileTokens - 1);
        upto = emitted == kTileTokens ? last : wend;
      }
      if (lane >= emitted) {
        sm.rows[s][lane] = -1;
        sm.bits[s][lane] = 0;
      }
#pragma unroll
      for (int i = 0; i < kRows; ++i) {
        const bool used = cand[i] != kUnionPast && cand[i] <= upto;
        if (used && split(cand[i])) atomicOr(&sm.mixed[split_index(cand[i])], 1u << i);
        cur[i] += __popc(__ballot_sync(kFull, used));
      }
      if (emitted > 0) {
        if (lane == 0) sm.count[s] = emitted;
        return;
      }
    }
    if (stage == 1) {
      stage = 2;
      __syncwarp();
      // The split keys, an entry for each copy its rows read, in order of key and copy.
      const int keys = 2 * (hi - lo) + 1;
      int32_t pos = 0;
      int32_t far_rows = 0, win_rows = 0, own_rows = 0;
      if (several && lane < keys) {
        pos = lane < hi - lo ? lo - kRecent + lane : lo + (lane - (hi - lo));
        const uint32_t listed = sm.mixed[lane];
#pragma unroll
        for (int i = 0; i < kRows; ++i) {
          if ((listed >> i) & 1u) {
            const int c = copy_of(pos, q0 + i);
            far_rows |= c == 0 ? 1 << i : 0;
            win_rows |= c == 1 ? 1 << i : 0;
            own_rows |= c == 2 ? 1 << i : 0;
          }
        }
      }
      const int e = (far_rows != 0) + (win_rows != 0) + (own_rows != 0);
      int incl = e;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int t = __shfl_up_sync(kFull, incl, d);
        if (lane >= d) incl += t;
      }
      const int total = __shfl_sync(kFull, incl, 31);
      int rank = incl - e;
      if (far_rows != 0) {
        sm.rows[s][rank] = copy_row(pos, 0);
        sm.bits[s][rank++] = far_rows;
      }
      if (win_rows != 0) {
        sm.rows[s][rank] = copy_row(pos, 1);
        sm.bits[s][rank++] = win_rows;
      }
      if (own_rows != 0) {
        sm.rows[s][rank] = copy_row(pos, 2);
        sm.bits[s][rank] = own_rows;
      }
      if (lane >= total) {
        sm.rows[s][lane] = -1;
        sm.bits[s][lane] = 0;
      }
      if (total > 0) {
        if (lane == 0) sm.count[s] = total;
        return;
      }
    }
    sm.rows[s][lane] = -1;
    sm.bits[s][lane] = 0;
    if (lane == 0) sm.count[s] = 0;
  };

  if (merges) {
    // The merge warp's walk, a tile ahead, from its one call of merge (inlined): tile 0 before the compute warps'
    // two barriers around Q, then tile j + 1 before their barrier of tile j, until a tile holds nothing.
    if (lane < 2 * kRows) sm.mixed[lane] = 0u;
    for (int32_t j = -1;; ++j) {
      merge((j + 1) & 1);
      __syncthreads();
      if (j < 0) __syncthreads();
      if (sm.count[(j + 1) & 1] == 0) return;
    }
  } else {
    // Q: MMA row 8 i + h the h-th query head of the group's row i, zero for a row outside the call.
    for (int c = tid; c < kM * (kHeadDim / 8); c += kComputeThreads) {
      const int r = c / (kHeadDim / 8), part = c % (kHeadDim / 8);
      const int32_t x = q0 + (r >> 3);
      uint4 v = make_uint4(0, 0, 0, 0);
      if (x >= lo && x <= hi) {
        v = *reinterpret_cast<const uint4 *>(
            a.q + (static_cast<size_t>(x - first) * a.q_heads + kvh * kQwen4Group + (r & 7)) * kHeadDim + part * 8);
      }
      *reinterpret_cast<uint4 *>(&sm.kv[r * kPitch + part * 8]) = v;
    }
    if (tid < kM) {
      sm.m[tid] = neg_inf();
      sm.l[tid] = 0.0F;
    }
  }
  __syncthreads();
  uint32_t qf[kHeadDim / 16][4];
#pragma unroll
  for (int ks = 0; ks < kHeadDim / 16; ++ks) {
    ldsm_x4(qf[ks], &sm.kv[(16 * mt + (lane & 15)) * kPitch + ks * 16 + (lane >> 4) * 8]);
  }
  __syncthreads();  // Q is in registers: the buffers take the tiles
  __nv_bfloat16 *const kbuf = sm.kv, *const vbuf = sm.kv + kTileTokens * kPitch;
  if (sm.count[0] > 0) stage_union_rows<kComputeThreads>(kbuf, p.k, p.own_k, sm.rows[0], tid);
  cp_async_commit();
  if (sm.count[0] > 0) stage_union_rows<kComputeThreads>(vbuf, p.v, p.own_v, sm.rows[0], tid);
  cp_async_commit();

  float o[16][4];
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0F;
  const float scale = kLog2e / sqrtf(static_cast<float>(kHeadDim));
  for (int32_t j = 0; sm.count[j & 1] > 0; ++j) {
    cp_async_wait<1>();  // tile j's K is in (its V may still be coming)
    compute_barrier<kComputeThreads>();
    union_scores<kRows>(sm, qf, sm.bits[j & 1], scale, mt, half, lane);
    __syncthreads();  // every compute warp is past tile j's K; S and tile j + 1's entries are visible
    const bool next = sm.count[(j + 1) & 1] > 0;
    if (next) stage_union_rows<kComputeThreads>(kbuf, p.k, p.own_k, sm.rows[(j + 1) & 1], tid);
    cp_async_commit();
    union_softmax<kRows>(sm, tid);
    cp_async_wait<1>();  // tile j's V is in (tile j + 1's K may still be coming)
    compute_barrier<kComputeThreads>();
    union_pv<kRows>(sm, o, mt, half, lane);
    compute_barrier<kComputeThreads>();  // every compute warp is past tile j's V and P
    if (next) stage_union_rows<kComputeThreads>(vbuf, p.v, p.own_v, sm.rows[(j + 1) & 1], tid);
    cp_async_commit();
  }
  cp_async_wait<0>();

  // write_out's one split for each of the warp's two rows the call holds.
  const int g = lane >> 2, tig = lane & 3;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int32_t x = q0 + 2 * mt + hh;
    if (x < lo || x > hi) continue;
    const int r = 16 * mt + g + 8 * hh;
    const float inv = sm.l[r] > 0.0F ? 1.0F / sm.l[r] : 0.0F;
    __nv_bfloat16 *dst = a.out + (static_cast<size_t>(x - first) * a.q_heads + kvh * kQwen4Group + g) * kHeadDim;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      const int col = 128 * half + nt * 8 + 2 * tig;
      *reinterpret_cast<__nv_bfloat162 *>(dst + col) = __floats2bfloat162_rn(o[nt][2 * hh] * inv, o[nt][2 * hh + 1] * inv);
    }
  }
#endif
}

// ---- GitHub #949, round 2: attend_prompt's Rows form on a listed selection (qsa_sparse.h, PromptForm) --------
//
// A CTA a KV head's group of n consecutive positions [q0, q0 + n), q0 a multiple of n (n = 2, 4 or 8): a warp a
// row of the group, and two producer warps after them. The producers merge the rows' lists into their union a
// window of 1,024 aligned positions at a time, alternate windows each (each row's entries in it as a bitmap, a
// 32-bit word a lane; their union word by word; its entries in order by a scan of the words' counts; a window's
// chunks filled after the window before it's, in window order), and gather each union key's K and V rows once,
// two lanes a key, into a ring of `ring` chunks of kChunkKeys keys (a window's last chunk short;
// a key's K row, then its V row, 1 KiB, each 16-byte part p at p ^ (position & 7) so that the eight keys an
// ldmatrix phase reads fall on eight bank quads where their positions differ in their last three bits), with each
// row's entries in the chunk as a mask. Each row's warp walks its own entries, sixteen at a time, wherever they
// sit in the ring: S^T = K Q^T with the sixteen keys on the MMA's M (their K rows addressed
// lane by lane) and the row's 8 query heads on its N (Q^T held in registers for the whole walk), the online softmax
// on the sixteen scores in registers, P^T moved into the B operand by movmatrix, and O^T += V^T P^T, V's rows
// through ldmatrix.trans: each MMA row a key the row lists, no product on a key it does not. A full barrier a chunk
// says its rows landed (the copies' own arrivals and their producer's), an empty barrier that every row's warp has
// passed it; a warp never waits on a chunk `hold` (at most `ring`) or more past the oldest it holds, but runs the
// entries it holds first (fewer than sixteen, the rest of the MMA rows scored -inf), so the producer can always
// refill, and fill `ring - hold` chunks ahead of the warps while their gathers land. Where a row's
// sixteen keys fall, and so its softmax's steps, depends on its group's lists alone: a call cut on a multiple of n
// keeps its rows' bits. A key the group's rows read from different copies is walked last, an entry a copy, as the
// Union form's merge does.
// A CTA may take a part of the 256 output dimensions alone (`tail_parts` parts, the CTAs after the `whole` ones:
// the last wave's, launch_plan.h sparse_prompt_plan): it gathers and scores every key, and multiplies and writes
// its part's dimensions alone. Each output element is the one a whole CTA computes, the same operands in the same
// order: a part moves no bit. On a card of compute capability 12.0 or more alone (kernel/src/full_rate.h).
constexpr int kRowsMax = 8;                       // a CTA's rows at most, a warp each
constexpr int kRowsProducers = 2;                 // the producer warps, after the rows'
constexpr int kRowsThreads = 32 * (kRowsMax + kRowsProducers);
constexpr int kChunkKeys = launch_plan::kSparseRowsChunkKeys;
constexpr int kGroupKeys = 16;                    // a row's keys a step: the MMA's M
constexpr uint32_t kSlotBytes = 2 * kHeadDim * 2;  // a key's K row, then its V row
constexpr int kRingMax = launch_plan::kSparseRowsRingMax;
constexpr int32_t kRowsWindow = 32 * 32;          // the merge's window: a 32-bit word a lane
static_assert(kSlotBytes == launch_plan::kSparseRowsSlotBytes, "a ring slot's bytes, as the launch plan reads them");
static_assert(kChunkKeys == 16, "a chunk's entries a row are a 16-bit mask");

struct RowsMeta {
  uint64_t full[kRingMax], empty[kRingMax];  // the chunks' barriers
  int32_t count[kRingMax];                   // a chunk's entries; 0, the walk's end
  uint16_t mask[kRingMax][kRowsMax];         // a chunk's entries each row reads, a bit a slot
  uint8_t sw[kRingMax * kChunkKeys];         // a slot's swizzle: its key's position & 7
  uint32_t rbits[kRowsProducers][kRowsMax][32];  // each producer's window: a row's entries, a bit a position
  uint32_t mixed[2 * kRowsMax];  // the rows that list each key the rows read from different copies
  int32_t turn, base;            // the window whose chunks are next, and its first chunk
};
static_assert(sizeof(RowsMeta) <= launch_plan::kSparseRowsMetaBytes, "the Rows form's barriers and merge, as planned");

struct RowsLaunch {
  int32_t from;        // union_first
  int32_t group_rows;  // n
  int32_t ring;        // chunks
  int32_t hold;        // the chunks a row's warp holds at most (the rest the producer's to fill ahead)
  int32_t whole;       // CTAs of a whole (group, KV head) each; then `tail_parts` CTAs a unit
  int32_t tail_parts;
};
static_assert(std::has_unique_object_representations_v<RowsLaunch>,
              "no padding in a launch argument: every byte of a captured node is the call's");

#if IGNIS_F32_ACCUMULATE_MMA
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("{\n.reg .b64 state;\nmbarrier.arrive.shared.b64 state, [%0];\n}\n" ::"r"(bar) : "memory");
}
// An arrival once every cp.async this thread issued has landed (counted in the barrier's expected arrivals).
__device__ __forceinline__ void mbar_arrive_copies(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred done;\n"
      "WAIT:\n"
      "mbarrier.try_wait.parity.shared.b64 done, [%0], %1;\n"
      "@done bra.uni DONE;\n"
      "bra.uni WAIT;\n"
      "DONE:\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ uint32_t movmatrix_trans(uint32_t x) {
  uint32_t y;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(y) : "r"(x));
  return y;
}
__device__ __forceinline__ void cp_async16_l2_at(uint32_t dst, const void *src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
#endif

__global__ void __launch_bounds__(kRowsThreads, 1) rows_prompt_attend_kernel(AttendArgs a, PromptRows p, RowsLaunch l) {
  constexpr int32_t kRecent = static_cast<int32_t>(ninfer::ops::kGqaHqRecentKeys);
  constexpr unsigned kFull = 0xFFFFFFFFu;
#if !IGNIS_F32_ACCUMULATE_MMA
  __trap();  // below compute capability 12.0 the Rows form refuses (attend_prompt_form, full_rate.h)
#else
  extern __shared__ __align__(128) uint8_t rows_smem[];
  const int32_t ring = l.ring, n = l.group_rows;
  RowsMeta &rm = *reinterpret_cast<RowsMeta *>(rows_smem + static_cast<size_t>(ring) * kChunkKeys * kSlotBytes);
  const uint32_t ring_base = smem_addr(rows_smem);
  const int32_t kv_heads = a.kv.kv_heads;
  const int32_t id = static_cast<int32_t>(blockIdx.x);
  const int32_t parts = id < l.whole ? 1 : l.tail_parts;
  const int32_t unit = id < l.whole ? id : l.whole + (id - l.whole) / parts;
  const int32_t part = id < l.whole ? 0 : (id - l.whole) % parts;
  const int kvh = unit % kv_heads;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int32_t first = p.positions[0];
  const int32_t end = first + a.tokens;
  const int32_t start = max(first, l.from);
  const int32_t q0 = (start & ~(n - 1)) + n * (unit / kv_heads);
  const int32_t lo = max(q0, start), hi = min(q0 + n, end) - 1;  // the group's rows in the call
  if (lo > hi) return;  // the grid's spare group
  const int t0 = part * (kHeadDim / 16 / parts), t1 = t0 + kHeadDim / 16 / parts;  // the part's 16-dimension tiles
  if (tid < ring) {
    mbar_init(smem_addr(&rm.full[tid]), 64);         // the producer's 32 lanes, each its copies' and its own
    mbar_init(smem_addr(&rm.empty[tid]), hi - lo + 1);  // a warp a row in the call
  }
  if (tid < 2 * kRowsMax) rm.mixed[tid] = 0u;
  if (tid == 0) rm.turn = rm.base = 0;
  for (int i = tid; i < kRowsProducers * kRowsMax * 32; i += 32 * (n + kRowsProducers)) (&rm.rbits[0][0][0])[i] = 0u;
  __syncthreads();

  if (warp >= n) {
    // ---- the producer: the union a window of kRowsWindow positions at a time, into the ring's chunks ----
    const int32_t window_first = max(0, first - kRecent);
    const auto copy_row = [&](int32_t pos, int c) -> int64_t {  // copy c (0 far, 1 window, 2 own) as stage_prompt_rows
      if (c == 2) return -2 - (static_cast<int64_t>(pos - first) * kv_heads + kvh);
      const int64_t r = c == 1 ? static_cast<int64_t>(p.window_row) + (pos - window_first) : pos;
      return r * kv_heads + kvh;
    };
    const auto copy_of = [&](int32_t pos, int32_t x) { return pos == x ? 2 : pos >= x - kRecent ? 1 : 0; };
    const bool several = lo < hi;
    const auto split = [&](int32_t pos) {
      return several && ((pos >= lo - kRecent && pos < hi - kRecent) || (pos >= lo && pos <= hi));
    };
    const auto split_index = [&](int32_t pos) { return pos < hi - kRecent ? pos - (lo - kRecent) : (hi - lo) + (pos - lo); };
    int32_t cur[kRowsMax], cnt[kRowsMax], cand[kRowsMax];
    const int32_t *list[kRowsMax];
#pragma unroll
    for (int i = 0; i < kRowsMax; ++i) {
      const int32_t x = q0 + i;
      const bool in = i < n && x >= lo && x <= hi;
      cur[i] = 0;
      cnt[i] = in ? a.counts[x - first] : 0;
      list[i] = a.list + static_cast<size_t>(in ? x - first : 0) * a.width;
    }
    // Row i's next 32 entries, lane t entry cur + t (kUnionPast past its count).
    const auto load = [&](int i) { cand[i] = cur[i] + lane < cnt[i] ? list[i][cur[i] + lane] : kUnionPast; };
#pragma unroll
    for (int i = 0; i < kRowsMax; ++i) load(i);
    // Chunk c holds a round's entries [b, e) (lane t entry t): once every row passed the chunk `ring` before, the
    // masks, the swizzles and the count, then each key's K and V rows, two lanes a key (lane l key l / 2, the
    // 16-byte parts of its parity: a 32-byte sector a key and copy), and the barrier's arrivals.
    const uint32_t v_tiles = ((1u << t1) - 1u) & ~((1u << t0) - 1u);  // the 16-dimension tiles whose V rows it copies
    const auto fill = [&](int32_t c, int b, int e, int32_t e_pos, int64_t e_row, uint32_t e_bits) {
      const int fs = c % ring;
      if (c >= ring) mbar_wait(smem_addr(&rm.empty[fs]), static_cast<uint32_t>((c / ring - 1) & 1));
      const bool mine = lane >= b && lane < e;
#pragma unroll
      for (int i = 0; i < kRowsMax; ++i) {
        const uint32_t m = __ballot_sync(kFull, mine && ((e_bits >> i) & 1u)) >> b;
        if (lane == i) rm.mask[fs][i] = static_cast<uint16_t>(m);
      }
      if (mine) rm.sw[fs * kChunkKeys + lane - b] = static_cast<uint8_t>(e_pos & 7);
      if (lane == 0) rm.count[fs] = e - b;
      const int k = lane >> 1, half = lane & 1;
      const int from = min(b + k, 31);
      const int64_t r = __shfl_sync(kFull, e_row, from);
      const int sw = __shfl_sync(kFull, e_pos, from) & 7;
      if (k < e - b) {
        // Part 8 j + 2 q + half of each row lands at 8 j + ((2 q + half) ^ sw).
        const int64_t at = (r >= 0 ? r : -2 - r) * kHeadDim + half * 8;
        const __nv_bfloat16 *ksrc = (r >= 0 ? p.k : p.own_k) + at, *vsrc = (r >= 0 ? p.v : p.own_v) + at;
        const uint32_t slot = ring_base + static_cast<uint32_t>(fs * kChunkKeys + k) * kSlotBytes;
        uint32_t dst[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) dst[q] = slot + (static_cast<uint32_t>((2 * q + half) ^ sw) << 4);
#pragma unroll
        for (int j = 0; j < kHeadDim / 64; ++j) {
#pragma unroll
          for (int q = 0; q < 4; ++q) cp_async16_l2_at(dst[q] + 128 * j, ksrc + 64 * j + 16 * q);
        }
#pragma unroll
        for (int j = 0; j < kHeadDim / 64; ++j) {
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            if ((v_tiles >> (4 * j + q)) & 1u) cp_async16_l2_at(dst[q] + kHeadDim * 2 + 128 * j, vsrc + 64 * j + 16 * q);
          }
        }
      }
      const uint32_t full = smem_addr(&rm.full[fs]);
      mbar_arrive_copies(full);
      mbar_arrive(full);
    };
    // A round's entries from chunk c on, chunks of kChunkKeys (the last short).
    const auto emit = [&](int32_t c, int got, int32_t e_pos, int64_t e_row, uint32_t e_bits) {
      fill(c, 0, min(got, kChunkKeys), e_pos, e_row, e_bits);
      if (got > kChunkKeys) fill(c + 1, kChunkKeys, got, e_pos, e_row, e_bits);
    };
    // The chunks are filled in their order, a window's after the window before it's: a producer waits for its
    // window's turn and its first chunk, fills its chunks, then hands the next window the chunk after them. (A fill
    // ahead of an earlier chunk of its slot could pass that slot's empty barrier on a phase two rounds old.)
    const auto wait_turn = [&](int32_t k) -> int32_t {
      if (lane == 0) {
        while (*reinterpret_cast<volatile int32_t *>(&rm.turn) != k) __nanosleep(64);
      }
      __syncwarp();
      __threadfence_block();
      return *reinterpret_cast<volatile int32_t *>(&rm.base);
    };
    const auto pass_turn = [&](int32_t k, int32_t next) {
      __syncwarp();
      if (lane == 0) {
        *reinterpret_cast<volatile int32_t *>(&rm.base) = next;
        __threadfence_block();
        *reinterpret_cast<volatile int32_t *>(&rm.turn) = k + 1;
      }
    };
    // Producer pw takes the windows pw, pw + kRowsProducers, ... of kRowsWindow aligned positions below the call's
    // end; a window's chunks follow the window before it, whichever producer merged it.
    const int pw = warp - n;
    const int32_t windows = (end + kRowsWindow - 1) / kRowsWindow;
    int32_t k = pw;
    for (; k < windows; k += kRowsProducers) {
      const int32_t w0 = k * kRowsWindow, wend = w0 + kRowsWindow;
      // Each row's entries in the window into its bitmap (a word a lane), the split ones into `mixed`; the
      // entries before it are the other producers' windows'.
#pragma unroll
      for (int i = 0; i < kRowsMax; ++i) {
        for (;;) {
          const int32_t c = cand[i];
          const bool in = c != kUnionPast && c >= w0 && c < wend;
          if (in) {
            if (split(c)) {
              atomicOr(&rm.mixed[split_index(c)], 1u << i);
            } else {
              atomicOr(&rm.rbits[pw][i][(c - w0) >> 5], 1u << (c & 31));
            }
          }
          const int taken = __popc(__ballot_sync(kFull, c != kUnionPast && c < wend));
          cur[i] += taken;
          if (taken > 0) load(i);
          if (taken < 32) break;
        }
      }
      __syncwarp();
      uint32_t rw[kRowsMax], u = 0u;
#pragma unroll
      for (int i = 0; i < kRowsMax; ++i) {
        rw[i] = rm.rbits[pw][i][lane];
        u |= rw[i];
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < kRowsMax; ++i) rm.rbits[pw][i][lane] = 0u;
      const int mine = __popc(u);
      int incl = mine;
#pragma unroll
      for (int dd = 1; dd < 32; dd <<= 1) {
        const int t = __shfl_up_sync(kFull, incl, dd);
        if (lane >= dd) incl += t;
      }
      const int total = __shfl_sync(kFull, incl, 31), excl = incl - mine;
      // A round of 32 entries fills two chunks, the last round's maybe one, short.
      const int chunks = total / 32 * 2 + (total % 32 == 0 ? 0 : total % 32 > kChunkKeys ? 2 : 1);
      const int32_t base = wait_turn(k);
      for (int r0 = 0; r0 < total; r0 += 32) {
        // Entry r0 + lane: the word (lane w) whose entries reach past it, its bit, the rows that list it.
        const int e = r0 + lane;
        int w = 0;
#pragma unroll
        for (int step = 16; step > 0; step >>= 1) {
          if (__shfl_sync(kFull, incl, w + step - 1) <= e) w += step;
        }
        const uint32_t uw = __shfl_sync(kFull, u, w);
        const int ew = __shfl_sync(kFull, excl, w);
        uint32_t rows_w[kRowsMax];
#pragma unroll
        for (int i = 0; i < kRowsMax; ++i) rows_w[i] = __shfl_sync(kFull, rw[i], w);
        int32_t e_pos = 0;
        int64_t e_row = -1;
        uint32_t e_bits = 0u;
        if (e < total) {
          const int bit = nth_set_bit(uw, e - ew);
          e_pos = w0 + 32 * w + bit;
          e_row = copy_row(e_pos, copy_of(e_pos, lo));
#pragma unroll
          for (int i = 0; i < kRowsMax; ++i) e_bits |= ((rows_w[i] >> bit) & 1u) << i;
        }
        emit(base + r0 / 32 * 2, min(total - r0, 32), e_pos, e_row, e_bits);
      }
      pass_turn(k, base + chunks);
    }
    if (k == windows) {
      // After every window: the keys the rows read from different copies, an entry for each copy its rows read, in
      // order of key and copy (staged by rank in this producer's first bitmap words, then read back a lane an
      // entry), then the walk's end.
      const int32_t base = wait_turn(windows);
      const int keys = 2 * (hi - lo) + 1;
      int32_t pos = 0;
      uint32_t far_rows = 0u, win_rows = 0u, own_rows = 0u;
      if (several && lane < keys) {
        pos = lane < hi - lo ? lo - kRecent + lane : lo + (lane - (hi - lo));
        const uint32_t listed = rm.mixed[lane];
#pragma unroll
        for (int i = 0; i < kRowsMax; ++i) {
          if ((listed >> i) & 1u) {
            const int c = copy_of(pos, q0 + i);
            far_rows |= c == 0 ? 1u << i : 0u;
            win_rows |= c == 1 ? 1u << i : 0u;
            own_rows |= c == 2 ? 1u << i : 0u;
          }
        }
      }
      const int e = (far_rows != 0u) + (win_rows != 0u) + (own_rows != 0u);
      int incl = e;
#pragma unroll
      for (int dd = 1; dd < 32; dd <<= 1) {
        const int t = __shfl_up_sync(kFull, incl, dd);
        if (lane >= dd) incl += t;
      }
      const int total = __shfl_sync(kFull, incl, 31);
      int rank = incl - e;
      uint32_t *const stage_pos = rm.rbits[pw][0], *const stage_rows = rm.rbits[pw][1];
      if (far_rows != 0u) {
        stage_pos[rank] = static_cast<uint32_t>(pos);
        stage_rows[rank++] = far_rows << 2;
      }
      if (win_rows != 0u) {
        stage_pos[rank] = static_cast<uint32_t>(pos);
        stage_rows[rank++] = win_rows << 2 | 1u;
      }
      if (own_rows != 0u) {
        stage_pos[rank] = static_cast<uint32_t>(pos);
        stage_rows[rank] = own_rows << 2 | 2u;
      }
      __syncwarp();
      int32_t c = base;
      if (total > 0) {
        int32_t e_pos = 0;
        int64_t e_row = -1;
        uint32_t e_bits = 0u;
        if (lane < total) {
          e_pos = static_cast<int32_t>(stage_pos[lane]);
          e_row = copy_row(e_pos, static_cast<int>(stage_rows[lane] & 3u));
          e_bits = stage_rows[lane] >> 2;
        }
        emit(c, total, e_pos, e_row, e_bits);
        c += total > kChunkKeys ? 2 : 1;
      }
      fill(c, 0, 0, 0, -1, 0u);  // the walk's end: a chunk of no entries
    }
  } else if (q0 + warp >= lo && q0 + warp <= hi) {
    // ---- a row's warp: its entries, sixteen at a time ----
    const int w = warp;
    const int32_t x = q0 + w;
    const int g = lane >> 2, tig = lane & 3;
    const __nv_bfloat16 *qrow = a.q + (static_cast<size_t>(x - first) * a.q_heads + kvh * kQwen4Group + g) * kHeadDim;
    uint32_t qb[kHeadDim / 16][2];  // Q^T as m16n8k16 B fragments: head g, dimensions 16 ks + 2 tig (+ 8)
#pragma unroll
    for (int ks = 0; ks < kHeadDim / 16; ++ks) {
      qb[ks][0] = *reinterpret_cast<const uint32_t *>(qrow + 16 * ks + 2 * tig);
      qb[ks][1] = *reinterpret_cast<const uint32_t *>(qrow + 16 * ks + 8 + 2 * tig);
    }
    float o[kHeadDim / 16][4];  // O^T: dimensions 16 t + g (+ 8), heads 2 tig and 2 tig + 1
#pragma unroll
    for (int t = 0; t < kHeadDim / 16; ++t) o[t][0] = o[t][1] = o[t][2] = o[t][3] = 0.0F;
    float m0 = neg_inf(), m1 = neg_inf(), l0 = 0.0F, l1 = 0.0F;  // heads 2 tig and 2 tig + 1
    const float scale = kLog2e / sqrtf(static_cast<float>(kHeadDim));
    int hs = 0;                   // the oldest chunk this warp has not passed: its slot, its round's parity
    uint32_t hph = 0u;
    uint32_t head_left = 0u;      // its entries this warp has not run, once read
    bool head_read = false;
    int landed = 0;               // the chunks from head this warp has seen land
    for (bool done = false; !done;) {
      // The next sixteen entries: lane j (j = lane & 15) the slot of entry j, from chunks head + c.
      int have = 0, slot = 0, c = 0;
      uint32_t left = 0u;
      bool filled = false;
      while (c < l.hold) {
        int s = hs + c;
        uint32_t ph = hph;
        if (s >= ring) {
          s -= ring;
          ph ^= 1u;
        }
        if (c >= landed) {
          mbar_wait(smem_addr(&rm.full[s]), ph);
          landed = c + 1;
        }
        if (rm.count[s] == 0) {
          done = true;
          break;
        }
        const uint32_t m = c == 0 && head_read ? head_left : rm.mask[s][w];
        const int nm = __popc(m), k = (lane & 15) - have;
        if (k >= 0 && k < nm) slot = s * kChunkKeys + nth_set_bit(m, k);
        if (have + nm >= kGroupKeys) {
          left = m & ~((2u << nth_set_bit(m, kGroupKeys - 1 - have)) - 1u);
          have = kGroupKeys;
          filled = true;
          break;
        }
        have += nm;
        ++c;
      }
      const int passed = filled && left == 0u ? c + 1 : c;  // the chunks from head this warp has passed
      if (have > 0) {
        // Entries past `have` read entry 0's rows, their scores -inf, so their weights are exactly 0.
        const int slot0 = __shfl_sync(kFull, slot, 0);
        const int ks_slot = (lane & 15) < have ? slot : slot0;
        const int ksw = rm.sw[ks_slot];
        const uint32_t kaddr = ring_base + static_cast<uint32_t>(ks_slot) * kSlotBytes;
        // S^T: keys g and g + 8, heads 2 tig and 2 tig + 1; the even and the odd 16 dimensions in two sums.
        float st[4] = {0.0F, 0.0F, 0.0F, 0.0F}, su[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
        for (int ks = 0; ks < kHeadDim / 16; ks += 2) {
          uint32_t af[4], ag[4];
          ldsm_x4_at(af, kaddr + (static_cast<uint32_t>((2 * ks + (lane >> 4)) ^ ksw) << 4));
          ldsm_x4_at(ag, kaddr + (static_cast<uint32_t>((2 * ks + 2 + (lane >> 4)) ^ ksw) << 4));
          mma_bf16(st, af, qb[ks][0], qb[ks][1]);
          mma_bf16(su, ag, qb[ks + 1][0], qb[ks + 1][1]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) st[j] += su[j];
        const bool v0 = g < have, v1 = g + 8 < have;
        const float x0 = v0 ? st[0] * scale : neg_inf(), x1 = v0 ? st[1] * scale : neg_inf();
        const float x2 = v1 ? st[2] * scale : neg_inf(), x3 = v1 ? st[3] * scale : neg_inf();
        float mx0 = fmaxf(x0, x2), mx1 = fmaxf(x1, x3);
#pragma unroll
        for (int off = 4; off < 32; off <<= 1) {
          mx0 = fmaxf(mx0, __shfl_xor_sync(kFull, mx0, off));
          mx1 = fmaxf(mx1, __shfl_xor_sync(kFull, mx1, off));
        }
        const float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
        const __nv_bfloat16 p0 = __float2bfloat16_rn(n0 == neg_inf() ? 0.0F : exp2f(x0 - n0));
        const __nv_bfloat16 p1 = __float2bfloat16_rn(n1 == neg_inf() ? 0.0F : exp2f(x1 - n1));
        const __nv_bfloat16 p2 = __float2bfloat16_rn(n0 == neg_inf() ? 0.0F : exp2f(x2 - n0));
        const __nv_bfloat16 p3 = __float2bfloat16_rn(n1 == neg_inf() ? 0.0F : exp2f(x3 - n1));
        float s0 = __bfloat162float(p0) + __bfloat162float(p2), s1 = __bfloat162float(p1) + __bfloat162float(p3);
#pragma unroll
        for (int off = 4; off < 32; off <<= 1) {
          s0 += __shfl_xor_sync(kFull, s0, off);
          s1 += __shfl_xor_sync(kFull, s1, off);
        }
        const float al0 = n0 == neg_inf() ? 1.0F : exp2f(m0 - n0), al1 = n1 == neg_inf() ? 1.0F : exp2f(m1 - n1);
        l0 = l0 * al0 + s0;
        l1 = l1 * al1 + s1;
        m0 = n0;
        m1 = n1;
        // P^T as the B operand: keys 2 tig (+ 8), head g.
        const uint32_t b0 = movmatrix_trans(pack_bf16x2(p0, p1)), b1 = movmatrix_trans(pack_bf16x2(p2, p3));
        // V^T: lane l addresses key (l & 7) + 8 (l >> 4), dimensions 16 t + 8 ((l >> 3) & 1).
        const int jv = (lane & 7) + ((lane >> 4) << 3);
        const int vs = __shfl_sync(kFull, ks_slot, jv), vsw = __shfl_sync(kFull, ksw, jv);
        const uint32_t vaddr = ring_base + static_cast<uint32_t>(vs) * kSlotBytes + kHeadDim * 2;
        // O^T's rescale, where a head's maximum moved (alpha exactly 1 elsewhere: the same bits).
        if (__any_sync(kFull, al0 != 1.0F || al1 != 1.0F)) {
#pragma unroll
          for (int t = 0; t < kHeadDim / 16; ++t) {
            o[t][0] *= al0;
            o[t][1] *= al1;
            o[t][2] *= al0;
            o[t][3] *= al1;
          }
        }
#pragma unroll
        for (int t = 0; t < kHeadDim / 16; ++t) {
          if (t < t0 || t >= t1) continue;
          uint32_t af[4];
          ldsm_x4_trans_at(af, vaddr + (static_cast<uint32_t>((2 * t + ((lane >> 3) & 1)) ^ vsw) << 4));
          mma_bf16(o[t], af, b0, b1);
        }
      }
      __syncwarp();  // every lane's reads of the chunks it passes are done
      if (lane == 0) {
        for (int r = 0; r < passed; ++r) mbar_arrive(smem_addr(&rm.empty[hs + r < ring ? hs + r : hs + r - ring]));
      }
      hs += passed;
      landed = landed > passed ? landed - passed : 0;
      if (hs >= ring) {
        hs -= ring;
        hph ^= 1u;
      }
      head_left = left;
      head_read = left != 0u;
    }
    // write_out's: O^T / l in BF16, moved back to rows of dimensions by movmatrix: head g, dimensions 2 tig, + 1.
    const float i0 = l0 > 0.0F ? 1.0F / l0 : 0.0F, i1 = l1 > 0.0F ? 1.0F / l1 : 0.0F;
    __nv_bfloat16 *dst = a.out + (static_cast<size_t>(x - first) * a.q_heads + kvh * kQwen4Group + g) * kHeadDim;
#pragma unroll
    for (int t = 0; t < kHeadDim / 16; ++t) {
      if (t < t0 || t >= t1) continue;
      const uint32_t lo_d = movmatrix_trans(pack_bf16x2(__float2bfloat16_rn(o[t][0] * i0), __float2bfloat16_rn(o[t][1] * i1)));
      const uint32_t hi_d = movmatrix_trans(pack_bf16x2(__float2bfloat16_rn(o[t][2] * i0), __float2bfloat16_rn(o[t][3] * i1)));
      *reinterpret_cast<uint32_t *>(dst + 16 * t + 2 * tig) = lo_d;
      *reinterpret_cast<uint32_t *>(dst + 16 * t + 8 + 2 * tig) = hi_d;
    }
  }
#endif
}

// With `gate`, the output gate of qsa.cu's gate_kernel on the combined value: the same two
// roundings, so the same bits as combining, then gating in a launch of its own.
constexpr int32_t kMaxSplits = kHeadDim;  // a split a thread of the combine

// GitHub #978: a head's splits are read together -- their (max, sum) into shared memory, a thread a split, and
// eight of a dimension's partials at a time -- where each split's loads waited for the split before; the sums
// run over the splits in order as they did. The gate is read before the wait: its GEMV ended long before.
template <int32_t kGroup>
__global__ void __launch_bounds__(kHeadDim)
    combine_kernel(const float *partial_o, const float2 *partial_ml, int32_t kv_heads, int32_t splits, int32_t q_heads,
                   __nv_bfloat16 *out, const __nv_bfloat16 *gate) {
  __shared__ float2 ml[kMaxSplits];  // a split's weight against the row's maximum, and its sum
  const int row = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const int kvh = h / kGroup, r = h % kGroup;
  const size_t first = (static_cast<size_t>(row) * kv_heads + kvh) * splits;
  const size_t row_head = static_cast<size_t>(row) * q_heads + h;
  float sig = 1.0F;
  if (gate != nullptr) {
    sig = __bfloat162float(
        __float2bfloat16_rn(1.0F / (1.0F + expf(-__bfloat162float(gate[row_head * 2 * kHeadDim + kHeadDim + d])))));
  }
  pdl::wait();
  pdl::launch_dependents();
  float2 own = make_float2(neg_inf(), 0.0F);
  if (d < splits) own = partial_ml[(first + d) * kGroup + r];
  float m = own.x;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
  __shared__ float warp_max[kHeadDim / 32];
  if ((d & 31) == 0) warp_max[d >> 5] = m;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < kHeadDim / 32; ++w) m = fmaxf(m, warp_max[w]);
  if (d < splits) ml[d] = make_float2(exp2f(own.x - m), own.y);
  __syncthreads();
  float num = 0.0F, den = 0.0F;
  const float *src = partial_o + (first * kGroup + r) * kHeadDim + d;
  constexpr int kAhead = 8;
  for (int s0 = 0; s0 < splits; s0 += kAhead) {
    float o[kAhead];
#pragma unroll
    for (int i = 0; i < kAhead; ++i) o[i] = s0 + i < splits ? src[static_cast<size_t>(s0 + i) * kGroup * kHeadDim] : 0.0F;
#pragma unroll
    for (int i = 0; i < kAhead; ++i) {
      if (s0 + i >= splits) continue;
      const float2 wl = ml[s0 + i];
      if (wl.y == 0.0F) continue;  // an empty split (its list ended before it)
      num += wl.x * o[i];
      den += wl.x * wl.y;
    }
  }
  __nv_bfloat16 o = __float2bfloat16_rn(den > 0.0F ? num / den : 0.0F);
  if (gate != nullptr) o = __float2bfloat16_rn(__bfloat162float(o) * sig);
  out[row_head * kHeadDim + d] = o;
}

constexpr int kHqThreads = 128;
constexpr int kHqUnits = kHqThreads / 8;  // rows per CTA, eight lanes each

struct HqArgs {
  HqSource hq;
  const int32_t *slots;
  const int32_t *positions;
  int32_t tokens;
  int32_t unused0 = 0;  // padding, written: every byte of a captured node is the call's (spec #954)
  const int32_t *list;    // listed: [rows][width]
  const int32_t *counts;  // listed: [rows]
  int32_t width;
  int32_t visible;  // visible: positions [0, visible)
  __nv_bfloat16 *k;
  __nv_bfloat16 *v;
  // listed (GitHub #838): a row reads its call's earlier columns as the residual ring returns them
  // to the one-row call at its own position, and ends its residual window there.
  bool as_one_row;
  uint8_t unused1[7] = {};  // padding, written: every byte of a captured node is the call's (spec #954)
  // listed, kShared (GitHub #986): [rows][width], which row of k / v holds row r's i-th key (decode_listed_hq).
  int32_t *index = nullptr;
};
static_assert(std::has_unique_object_representations_v<HqArgs>,
              "no padding in a launch argument: every byte of a captured node is the call's");

struct HqUnit;
__device__ __forceinline__ HqUnit listed_unit(const HqArgs &a, int32_t row, int32_t pos, int32_t head, bool role_v);
__device__ __forceinline__ bool same_unit(const HqArgs &a, int32_t row, int32_t other, int32_t pos);

// kShared (GitHub #986, listed): a lane's later column decodes no key its first column decodes the same way, and
// writes `index`.
template <bool kListed, bool kShared = false>
__global__ void __launch_bounds__(kHqThreads) hq_rows_kernel(HqArgs a) {
  using namespace ninfer::ops;
  __shared__ __align__(512) __nv_bfloat16 staged[kHqUnits][kHqHeadDim];  // the lean decoder's alignment
  __shared__ std::int8_t signs[kHqHeadDim];
  __shared__ int rotated[kHqUnits];
  __shared__ __nv_bfloat16 *dsts[kHqUnits];
  hq_engine_signs_fill(signs);
  __syncthreads();
  pdl::launch_dependents();  // GitHub #978: the attention stages its queries while the rows decode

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
  if constexpr (kShared) {
    // A warp's four units are one listed key's. A later column looks for it in its lane's first column's list,
    // which ascends in blocks of the indexer's compress: at 32 places, then where the key's place in its block
    // puts it in the 32 blocks from the last place at or below it. Found, and read the same way, the first
    // column's row is the key's (pos -1: nothing decoded here).
    static_assert(kKvHeads * 2 * 8 == 32, "a warp a listed key: two KV heads, two roles, eight lanes each");
    const int32_t column = row % a.tokens, lead = row - column;
    if (pos >= 0) {
      int32_t at = row * a.width + i;
      if (column != 0) {
        constexpr int32_t kBlock = indexer::kCompress;
        const int32_t *list = a.list + static_cast<size_t>(lead) * a.width;
        const int32_t listed = a.counts[lead], reach = ((a.width + 31) / 32 + kBlock - 1) / kBlock * kBlock;
        const bool below = lane * reach < listed && list[lane * reach] <= pos;
        const int32_t base = (__popc(__ballot_sync(0xffffffffU, below)) - 1) * reach;
        const int32_t j = base + lane * kBlock + (pos & (kBlock - 1));
        const uint32_t hits = __ballot_sync(0xffffffffU, base >= 0 && j < listed && list[j] == pos);
        if (hits != 0 && same_unit(a, row, lead, pos)) {
          at = lead * a.width + base + (__ffs(hits) - 1) * kBlock + (pos & (kBlock - 1));
          pos = -1;
        }
      }
      if (lane == 0) a.index[static_cast<size_t>(row) * a.width + i] = at;
    }
  }
  bool rotated_row = false;  // a rotated row waits in staged[u] for the warp's un-rotation
  bool ring_row = false;     // ... after the ring's rotation and rounding (GitHub #838)
  __nv_bfloat16 *dst = nullptr;
  const std::uint8_t *codes = nullptr, *meta = nullptr;  // a codec row's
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
      codes = (role_v ? a.hq.v_codes : a.hq.k_codes) + row_at * kHqRowBudgetBytes;
      meta = (role_v ? a.hq.v_meta : a.hq.k_meta) + row_at * kHqMetaBytes;
      rotated_row = true;
    }
  }
  // GitHub #978: the codec rows by ignis's lean decoder (hq_decode_lean.cuh), the values of the vendored one,
  // a warp's four units together.
  __syncwarp();
  ignis_hq_verify::hq_decode_row_group_lean(codes, meta, staged[u], lane8, 0, hq_dither_row_seed(head, pos, role_v),
                                            codes != nullptr);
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

// Where a listed key of row `row` is read from (HqSource's rules 1 to 3): its plain or rotated BF16 row `src`,
// or its codec row `codes`, `meta`. rotated: 0 plain, 1 to un-rotate, 2 to take the ring's round trip first.
struct HqUnit {
  const __nv_bfloat16 *src = nullptr;
  const std::uint8_t *codes = nullptr, *meta = nullptr;
  int rotated = 0;
};

__device__ __forceinline__ HqUnit listed_unit(const HqArgs &a, int32_t row, int32_t pos, int32_t head, bool role_v) {
  using namespace ninfer::ops;
  HqUnit r;
  const int32_t seq = row / a.tokens, first = a.positions[seq], slot = a.slots[seq];
  const int32_t end = first + a.tokens;
  const bool fresh = a.hq.fresh_k != nullptr && pos >= first && pos < end;
  const int32_t own = first + row % a.tokens;
  const int32_t window_end = a.hq.fresh_k != nullptr ? (a.as_one_row ? own : first) : end;
  if (fresh) {
    r.src = (role_v ? a.hq.fresh_v : a.hq.fresh_k) +
            ((static_cast<size_t>(seq) * a.tokens + (pos - first)) * a.hq.kv_heads + head) * kHqHeadDim;
    r.rotated = a.as_one_row && pos < own ? 2 : 0;
    return r;
  }
  r.rotated = 1;
  if (a.hq.residual_k != nullptr &&
      (pos < static_cast<int32_t>(kGqaHqSinkKeys) ||
       (pos >= window_end - static_cast<int32_t>(kGqaHqRecentKeys) && pos < window_end &&
        hq_ring_slot_valid(a.hq.ring_valid == nullptr
                               ? nullptr
                               : a.hq.ring_valid + static_cast<size_t>(slot) * (kGqaHqRecentKeys / 32),
                           pos)))) {
    const int32_t side_row = pos < static_cast<int32_t>(kGqaHqSinkKeys)
                                 ? pos
                                 : static_cast<int32_t>(kGqaHqSinkKeys) + (pos & (static_cast<int32_t>(kGqaHqRecentKeys) - 1));
    r.src = (role_v ? a.hq.residual_v : a.hq.residual_k) +
            ((static_cast<size_t>(slot) * (kGqaHqSinkKeys + kGqaHqRecentKeys) + side_row) * a.hq.kv_heads + head) * kHqHeadDim;
    return r;
  }
  const int32_t page = a.hq.block_tables[static_cast<size_t>(slot) * a.hq.logical_pages + (pos >> kPagedKVPageShift)];
  const size_t row_at = (static_cast<size_t>(page) * a.hq.kv_heads + head) * kPagedKVPageSize + (pos & kPagedKVPageMask);
  r.codes = (role_v ? a.hq.v_codes : a.hq.k_codes) + row_at * kHqRowBudgetBytes;
  r.meta = (role_v ? a.hq.v_meta : a.hq.k_meta) + row_at * kHqMetaBytes;
  return r;
}

// GitHub #986: whether rows `row` and `other` of one lane read key `pos` from the same place the same way, so
// their decoded rows are the same bits (every KV head and role alike).
__device__ __forceinline__ bool same_unit(const HqArgs &a, int32_t row, int32_t other, int32_t pos) {
  const HqUnit x = listed_unit(a, row, pos, 0, false), y = listed_unit(a, other, pos, 0, false);
  return x.src == y.src && x.codes == y.codes && x.rotated == y.rotated;
}

// GitHub #978: the listed rows decoded inside the attention. A CTA is attend_kernel's of a one-tile split: its
// eight warps make the tile's K rows, then its V rows (hq_rows_kernel's steps on its units, four a warp), in
// shared memory, where the two kernels pass 2 KiB a token and KV head through global memory; then four warps run
// attend_kernel's steps on it (the Staged walk's functions).
constexpr int kFusedThreads = 256;

struct FusedSmem {
  __align__(512) __nv_bfloat16 staged[kTileTokens][kHeadDim];
  StagedSmem t;
  __nv_bfloat16 q[kRowsM * kPitch];
  int32_t pos[kTileTokens];
  int rotated[kTileTokens];
  std::int8_t signs[kHeadDim];
};

template <int32_t kGroup>
__global__ void __launch_bounds__(kFusedThreads) attend_hq_kernel(AttendArgs a, HqArgs h) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
  using namespace ninfer::ops;
  __shared__ FusedSmem sm;
  const int split = blockIdx.x, kvh = blockIdx.y, row = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, u = tid >> 3, lane8 = tid & 7;
  // A programmatic dependent of the select's launch: the signs alone are the kernel's own, everything read below
  // is an earlier launch's (the queries, the fresh rows, the list), visible after the wait.
  hq_engine_signs_fill(sm.signs);
  pdl::wait();
  const __nv_bfloat16 *qsrc = a.q + (static_cast<size_t>(row) * a.q_heads + kvh * kGroup) * kHeadDim;
#pragma unroll
  for (int c = tid; c < kRowsM * (kHeadDim / 8); c += kFusedThreads) {
    const int r = c / (kHeadDim / 8), part = c % (kHeadDim / 8);
    uint4 v = make_uint4(0, 0, 0, 0);
    if (r < kGroup) v = *reinterpret_cast<const uint4 *>(qsrc + r * kHeadDim + part * 8);
    *reinterpret_cast<uint4 *>(&sm.q[r * kPitch + part * 8]) = v;
  }
  if (tid < kRowsM) {
    sm.t.m[tid] = neg_inf();
    sm.t.l[tid] = 0.0F;
  }
  const int32_t begin = split * a.chunk;
  const int32_t end = min(a.counts[row], begin + a.chunk);
  if (tid < kTileTokens) sm.pos[tid] = begin + tid < end ? a.list[static_cast<size_t>(row) * a.width + begin + tid] : -1;
  __syncthreads();
  float o[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0F;
  if (begin < end) {
    const int32_t pos = sm.pos[u];
#pragma unroll 1
    for (int role = 0; role < 2; ++role) {
      const bool role_v = role != 0;
      HqUnit unit;
      if (pos >= 0) unit = listed_unit(h, row, pos, kvh, role_v);
      if (unit.src != nullptr) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          reinterpret_cast<uint4 *>(sm.staged[u])[lane8 * 4 + j] = reinterpret_cast<const uint4 *>(unit.src)[lane8 * 4 + j];
        }
      }
      __syncwarp();
      ignis_hq_verify::hq_decode_row_group_lean(unit.codes, unit.meta, sm.staged[u], lane8, 0,
                                                hq_dither_row_seed(kvh, pos, role_v), unit.codes != nullptr);
      if (lane8 == 0) sm.rotated[u] = pos < 0 ? -1 : unit.rotated;
      __syncwarp();
      for (int w = warp * 4; w < warp * 4 + 4; ++w) {
        __nv_bfloat16 *dst = (role_v ? sm.t.v : sm.t.k) + w * kPitch;
        const int rotated = sm.rotated[w];
        if (rotated == 2) hq_store_rotated_row_warp(sm.staged[w], sm.signs, sm.staged[w]);
        float reg[8];
#pragma unroll
        for (int s = 0; s < 8; ++s) reg[s] = rotated < 0 ? 0.0F : __bfloat162float(sm.staged[w][s * 32 + lane]);
        if (rotated > 0) hq_ifwht256_sign(reg, sm.signs, 0, lane);
#pragma unroll
        for (int s = 0; s < 8; ++s) dst[s * 32 + lane] = __float2bfloat16_rn(reg[s]);
      }
      __syncwarp();
    }
    __syncthreads();
    if (warp < 4) {
      uint32_t qf[kHeadDim / 16][4];
      q_fragments(qf, sm.q, lane);
      tile_scores(sm.t, qf, begin, end, kLog2e / sqrtf(static_cast<float>(kHeadDim)), warp, lane);
    }
    __syncthreads();
    if (warp < 4) tile_softmax(sm.t, tid);
    __syncthreads();
    if (warp < 4) tile_pv(sm.t, o, warp, lane);
  }
  if (warp < 4) write_out<kGroup>(sm.t, a, o, row, kvh, split, warp, lane);
#else
  __trap();  // 62 KB of static shared memory, more than an sm_8x block takes: listed_hq_admits refuses there
#endif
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
              const __nv_bfloat16 *gate, bool dependent) {
  return attend_walk(walk_for(batch), g, kv, batch, q, selection, out, partials, stream, gate, dependent);
}

namespace {

// attend_walk, or with `listed` attend_listed_hq's launch in the walk's place.
Status attend_launch(Walk walk, const Geometry &g, const KvSource &kv, const Batch &batch, const __nv_bfloat16 *q,
                     const Selection &selection, __nv_bfloat16 *out, void *partials, cudaStream_t stream,
                     const __nv_bfloat16 *gate, bool dependent, const HqArgs *listed) {
  if (const Status st = check_geometry(g)) return st;
  if (selection.dense) return "sparse attention: the selection is dense";
  if (kv.kv_heads != g.kv_heads) return "sparse attention: KV source head count is not the topology's";
  if (kv.mode == KvSource::Mode::ByPosition && batch.lanes != 1) {
    return "sparse attention: a by-position source serves one lane";
  }
  if (kv.index != nullptr && (kv.mode != KvSource::Mode::ByIndex || walk != Walk::PerTile || listed != nullptr)) {
    return "sparse attention: an indexed source is a ByIndex one on the PerTile walk";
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
  cudaError_t launch = cudaSuccess;
  if (listed != nullptr) {
    launch = pdl::launch(attend_hq_kernel<kQwen4Group>, grid, dim3(kFusedThreads), 0, stream, dependent, a, *listed);
  } else if (walk == Walk::Staged) {
    if (flash_next) {
      staged_attend_kernel<kFlashNextGroup><<<grid, kThreads, 0, stream>>>(a);
    } else {
      staged_attend_kernel<kQwen4Group><<<grid, kThreads, 0, stream>>>(a);
    }
  } else if (flash_next) {
    launch = pdl::launch(attend_kernel<kFlashNextGroup>, grid, dim3(kThreads), 0, stream, dependent, a);
  } else {
    launch = pdl::launch(attend_kernel<kQwen4Group>, grid, dim3(kThreads), 0, stream, dependent, a);
  }
  if (launch != cudaSuccess) return "sparse attention: attend launch failed";
  if (const Status st = launched("sparse attention: attend launch failed")) return st;
  if (splits > kMaxSplits) return "sparse attention: more splits than the combine holds";
  if (splits > 1) {
    const dim3 heads(rows, g.q_heads);
    if (flash_next) {
      launch = pdl::launch(combine_kernel<kFlashNextGroup>, heads, dim3(kHeadDim), 0, stream, dependent,
                           static_cast<const float *>(a.partial_o), static_cast<const float2 *>(a.partial_ml), g.kv_heads,
                           splits, g.q_heads, out, gate);
    } else {
      launch = pdl::launch(combine_kernel<kQwen4Group>, heads, dim3(kHeadDim), 0, stream, dependent,
                           static_cast<const float *>(a.partial_o), static_cast<const float2 *>(a.partial_ml), g.kv_heads,
                           splits, g.q_heads, out, gate);
    }
    return launch == cudaSuccess ? nullptr : "sparse attention: combine launch failed";
  }
  return nullptr;
}

}  // namespace

Status attend_walk(Walk walk, const Geometry &g, const KvSource &kv, const Batch &batch, const __nv_bfloat16 *q,
                   const Selection &selection, __nv_bfloat16 *out, void *partials, cudaStream_t stream,
                   const __nv_bfloat16 *gate, bool dependent) {
  return attend_launch(walk, g, kv, batch, q, selection, out, partials, stream, gate, dependent, nullptr);
}

bool listed_hq_admits(const Geometry &g, const Batch &batch) {
  if (!pdl::available()) return false;  // attend_hq_kernel is compiled from compute capability 9.0
  const int32_t tiles = (g.selection_width() + kTileTokens - 1) / kTileTokens;
  return g.q_heads == kQwen4Heads.q_heads && batch.rows() > 0 && splits_for(g, batch.rows(), verify_launch_rows(g, batch)) == tiles;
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

bool shares_listed_rows(const Geometry &g, const Batch &batch) {
  return g.q_heads == kQwen4Heads.q_heads && batch.verify != nullptr && batch.tokens > 1;
}

std::size_t listed_index_bytes(const Geometry &g, int32_t rows) {
  return g.q_heads == kQwen4Heads.q_heads ? static_cast<size_t>(rows) * g.selection_width() * sizeof(int32_t) : 0;
}

Status decode_listed_hq(const Geometry &g, const HqSource &hq, const Batch &batch, const Selection &selection,
                        __nv_bfloat16 *k, __nv_bfloat16 *v, KvSource *out, cudaStream_t stream, int32_t *index) {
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
  const dim3 grid((units + kHqUnits - 1) / kHqUnits, rows);
  if (index != nullptr && shares_listed_rows(g, batch)) {
    a.index = index;
    hq_rows_kernel<true, true><<<grid, kHqThreads, 0, stream>>>(a);
  } else {
    hq_rows_kernel<true><<<grid, kHqThreads, 0, stream>>>(a);
  }
  if (const Status st = launched("sparse attention: hq listed rows launch failed")) return st;
  *out = KvSource{k, v, nullptr, 0, g.kv_heads, KvSource::Mode::ByIndex};
  out->index = a.index;
  return nullptr;
}

Status attend_listed_hq(const Geometry &g, const HqSource &hq, const Batch &batch, const __nv_bfloat16 *q,
                        const Selection &selection, __nv_bfloat16 *out, void *partials, cudaStream_t stream,
                        const __nv_bfloat16 *gate) {
  if (const Status st = check_hq(g, hq)) return st;
  if (!listed_hq_admits(g, batch)) return "sparse attention: a call whose splits are not one tile each";
  HqArgs h = hq_args(hq, batch, nullptr, nullptr);
  h.as_one_row = hq.residual_k != nullptr;
  const KvSource none{nullptr, nullptr, nullptr, 0, g.kv_heads, KvSource::Mode::ByIndex};
  return attend_launch(Walk::PerTile, g, none, batch, q, selection, out, partials, stream, gate, true, &h);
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
std::atomic<int32_t> g_dense_prompt_form{static_cast<int32_t>(PromptForm::Dense)};
std::atomic<int32_t> g_rows_tail_parts_cap{0};
std::atomic<int32_t> g_rows_hold{0};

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
  const PromptForm form =
      selection.dense ? static_cast<PromptForm>(g_dense_prompt_form.load(std::memory_order_relaxed))
      : batch.prompt_union_rows > 2 ? PromptForm::Rows
      : batch.prompt_union_rows > 1 ? PromptForm::Union
                                    : PromptForm::PerRow;
  return attend_prompt_form(form, g, rows, batch, q, selection, out, stream, batch.prompt_union_rows);
}

int32_t union_first(const Geometry &g) { return g.dense_threshold() / kPromptCutGrid * kPromptCutGrid; }

int32_t union_rows_here() {
  launch_plan::DeviceRecord card;
  return launch_plan::current_device_record(&card) == nullptr ? launch_plan::sparse_union_rows(card) : 1;
}

void set_dense_prompt_form(PromptForm form) {
  g_dense_prompt_form.store(static_cast<int32_t>(form), std::memory_order_relaxed);
}

void set_rows_tail_parts_cap(int32_t parts) { g_rows_tail_parts_cap.store(parts, std::memory_order_relaxed); }

void set_rows_hold(int32_t chunks) { g_rows_hold.store(chunks, std::memory_order_relaxed); }

Status attend_prompt_form(PromptForm form, const Geometry &g, const PromptRows &rows, const Batch &batch,
                          const __nv_bfloat16 *q, const Selection &selection, __nv_bfloat16 *out,
                          cudaStream_t stream, int32_t group_rows) {
  if (const Status st = check_geometry(g)) return st;
  if (g.q_heads != kQwen4Heads.q_heads) return "sparse attention: the prompt rows are Qwen4-35B-A3B's";
  if (batch.lanes != 1) return "sparse attention: the prompt rows serve one prefill lane";
  if (form == PromptForm::Dense && !selection.dense) {
    return "sparse attention: the Dense prompt form reads a dense selection";
  }
  const bool grouped = form == PromptForm::Union || form == PromptForm::Rows;
  if (grouped && selection.dense) {
    return form == PromptForm::Rows ? "sparse attention: the Rows prompt form reads a listed selection"
                                    : "sparse attention: the Union prompt form reads a listed selection";
  }
  if (grouped && group_rows != 2 && group_rows != 4 && group_rows != 8) {
    return form == PromptForm::Rows ? "sparse attention: the Rows prompt form groups 2, 4 or 8 rows"
                                    : "sparse attention: the Union prompt form groups 2, 4 or 8 rows";
  }
  // GitHub #926, #949, the full-rate rule: the Union and Rows forms' products accumulate in fp32, which an RTX 30
  // or RTX 40 card runs at half rate; a load there leaves its prompt chunks on the PerRow form.
  if (grouped && !ignis::full_rate::f32_accumulate_here()) {
    return form == PromptForm::Rows
               ? "sparse attention: the Rows prompt form runs from compute capability 12.0 (the full-rate rule)"
               : "sparse attention: the Union prompt form runs from compute capability 12.0 (the full-rate rule)";
  }
  const int32_t n = batch.rows();
  if (n <= 0) return nullptr;
  const int32_t width = g.selection_width();
  if (selection.dense && batch.max_visible > width) {
    return "sparse attention: a dense prompt call is at most selection_width() visible tokens";
  }
  // GitHub #955: the form's grid and the rows a CTA attends together, its launch plan's (launch_plan.h).
  static_assert(static_cast<int32_t>(PromptForm::PerRow) == static_cast<int32_t>(launch_plan::SparsePromptForm::PerRow) &&
                    static_cast<int32_t>(PromptForm::Dense) == static_cast<int32_t>(launch_plan::SparsePromptForm::Dense) &&
                    static_cast<int32_t>(PromptForm::Union) == static_cast<int32_t>(launch_plan::SparsePromptForm::Union) &&
                    static_cast<int32_t>(PromptForm::Rows) == static_cast<int32_t>(launch_plan::SparsePromptForm::Rows),
                "the prompt forms, as their launch plan numbers them");
  launch_plan::DeviceRecord card;
  if (launch_plan::current_device_record(&card) != nullptr) return "sparse attention: the card does not say its properties";
  const launch_plan::SparsePromptPlan plan =
      launch_plan::sparse_prompt_plan(card, static_cast<launch_plan::SparsePromptForm>(form), g.kv_heads, n, group_rows);
  const dim3 grid(plan.grid.x, plan.grid.y, plan.grid.z);
  if (form == PromptForm::Dense) {
    static_assert(kDenseSmemBytes <= 99 * 1024,
                  "the Dense prompt form's shared memory, within sm_86, sm_89 and sm_120's 99 KiB a block");
    if (cudaFuncSetAttribute(dense_prompt_attend_kernel<kQwen4Group>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             kDenseSmemBytes) != cudaSuccess) {
      return "sparse attention: the Dense prompt form cannot set its shared memory size";
    }
    // Positions from the call's first (on the device) rounded down to even: one CTA more than the
    // rows need when it is odd, so the grid depends on the row count only.
    static_assert(kPairRows == 8, "the Dense form's rows a CTA, as its launch plan reads them");
    const PromptDenseArgs args{rows, q, out, n, g.q_heads, g.kv_heads};
    dense_prompt_attend_kernel<kQwen4Group><<<grid, kPairThreads, kDenseSmemBytes, stream>>>(args);
    return launched("sparse attention: Dense prompt attend launch failed");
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
  if (grouped) {
    // The rows below union_first take the form a dense call takes (a prefill call's max_visible is its end).
    const int32_t from = union_first(g), first = batch.max_visible - n;
    if (first < from) {
      Batch low = batch;
      low.tokens = std::min(n, from - first);
      low.max_visible = first + low.tokens;
      Selection every;
      every.dense = true;
      if (const Status st = attend_prompt(g, rows, low, q, every, out, stream)) return st;
      if (low.tokens == n) return nullptr;
    }
    // Groups from the first row at or past union_first, down to a multiple of the group: its launch plan's
    // grid, one group more than the rows need, so it depends on the row count only.
    const auto launch = [&](auto kernel, int threads, std::size_t smem) -> Status {
      if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)) !=
          cudaSuccess) {
        return "sparse attention: the Union prompt form cannot set its shared memory size";
      }
      kernel<<<grid, threads, smem, stream>>>(a, rows, from);
      return launched("sparse attention: Union prompt attend launch failed");
    };
    if (form == PromptForm::Rows) {
      // GitHub #949, round 2: each row its own products over its group's union, the ring the card's shared memory
      // holds, the last wave's units in parts of the output dimensions (launch_plan.h sparse_prompt_plan).
      if (plan.ring < 1) return "sparse attention: the card's shared memory holds no chunk of the Rows prompt form";
      const std::size_t smem = static_cast<std::size_t>(launch_plan::sparse_rows_smem(plan.ring));
      if (cudaFuncSetAttribute(rows_prompt_attend_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(smem)) != cudaSuccess) {
        return "sparse attention: the Rows prompt form cannot set its shared memory size";
      }
      const int32_t hold = g_rows_hold.load(std::memory_order_relaxed);
      RowsLaunch l{from, group_rows, plan.ring, hold > 0 && hold <= plan.ring ? hold : plan.hold, plan.whole,
                   plan.tail_parts};
      dim3 rows_grid = grid;
      const int32_t cap = g_rows_tail_parts_cap.load(std::memory_order_relaxed);
      if (cap > 0 && l.tail_parts > cap) {
        rows_grid.x = static_cast<unsigned>(l.whole + (plan.grid.x - l.whole) / l.tail_parts * cap);
        l.tail_parts = cap;
      }
      rows_prompt_attend_kernel<<<rows_grid, 32 * (group_rows + kRowsProducers), smem, stream>>>(a, rows, l);
      return launched("sparse attention: Rows prompt attend launch failed");
    }
    if (group_rows == 2) {
      // #932's pair walk, from union_first's pair.
      pair_prompt_attend_kernel<kQwen4Group><<<grid, kPairWalkThreads, 0, stream>>>(a, rows, from);
      return launched("sparse attention: Union prompt attend (pairs) launch failed");
    }
    if (group_rows == 4) return launch(union_prompt_attend_kernel<4>, UnionShape<4>::kThreads, sizeof(UnionSmem<4>));
    return launch(union_prompt_attend_kernel<8>, UnionShape<8>::kThreads, sizeof(UnionSmem<8>));
  }
  staged_prompt_attend_kernel<kQwen4Group><<<grid, kThreads, 0, stream>>>(a, rows, selection.dense);
  return launched("sparse attention: prompt attend launch failed");
}

}  // namespace ignis::flash_next::sparse
