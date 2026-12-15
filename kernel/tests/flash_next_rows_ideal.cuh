// GitHub #949, probe: the Rows form's ceiling (bench_flash_next_sparse.cu's `lists` mode, a tool, NOT a CTest).
// An idealised form of qsa_sparse.cu's rows_prompt_attend_kernel, for the bench alone: the same direction (a CTA a
// KV head's aligned group of 8 rows, the group's union of listed keys gathered once into a ring of 16-key chunks,
// each row its own MMAs over its own entries, the 16 keys on the MMA's M and the row's 8 query heads on its N),
// without round 2's four measured causes of distance:
//   1. 128-byte copies: eight lanes a key's 128-byte segment, four keys a warp instruction (round 2: two lanes a
//      key, 32 bytes a key an instruction). `kWide` false keeps round 2's copies (an attribution arm).
//   2. no collect loop: each row's entries come as a list the host computed before the timed region, an entry
//      its key's index in the group's union and its swizzle; a step takes the next sixteen entries whose chunks
//      lie within `hold` of the oldest it holds (a ballot), no per-chunk mask walk.
//   3. four row warps an SM sub-partition: two warps a row, each half the output dimensions (32 registers of O
//      instead of 64) and half the score's dimensions, their partial scores summed through shared memory at a
//      two-warp barrier a step (`kExchange`), so that 16 row warps and the producer fit the register file beside
//      a ring of 5 chunks. `kSplit` false keeps one warp a row (8 row warps an SM: an attribution arm).
//   4. no merge in the producer: the group's union, each key's source row (far, window or own) chosen, is the
//      host's list too; the producer only copies it, a chunk after the chunk before it.
// Cheats, stated: the union and each row's entries are computed on the host outside the timed region (a real form
// computes them on the card); `kExchange` false drops the other half's partial scores (wrong values, an optimistic
// bound on the exchange's cost); the last wave of a call is not split (the 2,048-row calls carry a partial wave).
// The barriers are round 2's: a full barrier a chunk (the producer lanes' copies' arrivals), an empty barrier a
// chunk (each row warp's arrival once it passed it).
#pragma once

#include "../src/full_rate.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstdint>

namespace rows_ideal {

constexpr int kHd = 256;                       // head dimension
constexpr int kHeads = 8;                      // query heads a KV head: the MMA's N
constexpr int kRows = 8;                       // a CTA's group of rows
constexpr int kChunk = 16;                     // keys a chunk: the MMA's M
constexpr uint32_t kSlot = 2 * kHd * 2;        // a key's K row, then its V row (BF16)
constexpr int kRingMax = 6;
constexpr uint32_t kChunkBytes = kChunk * kSlot;
constexpr uint32_t kExchangeBytes = kRows * 2 * 2 * 32 * 16;  // [row][step parity][half][lane] float4
constexpr float kLog2e = 1.4426950408889634F;

struct Args {
  const __nv_bfloat16 *q = nullptr;  // [rows][q_heads][kHd]
  __nv_bfloat16 *out = nullptr;
  const __nv_bfloat16 *k = nullptr, *v = nullptr, *own_k = nullptr, *own_v = nullptr;  // PromptRows'
  const int32_t *union_off = nullptr;  // [groups + 1]: a group's union entries from union_off[gi]
  const int2 *union_ent = nullptr;     // {source row << 2 | copy (0 far, 1 window, 2 own), position}
  const int32_t *row_ent = nullptr;    // [rows][width]: a row's entries, union index << 3 | position & 7
  const int32_t *counts = nullptr;     // [rows]
  int32_t first = 0, end = 0, width = 0, kv_heads = 2, q_heads = 16, ring = 5, hold = 3;
};

constexpr int threads(bool split) { return 32 * ((split ? 2 : 1) * kRows + 1); }
inline std::size_t smem_bytes(bool split, int ring) {
  return static_cast<std::size_t>(ring) * kChunkBytes + (split ? kExchangeBytes : 0) + 2 * kRingMax * sizeof(uint64_t);
}

#if IGNIS_F32_ACCUMULATE_MMA
__device__ __forceinline__ float neg_inf() { return __int_as_float(0xFF800000); }
__device__ __forceinline__ uint32_t smem_addr(const void *p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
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
__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_bf16x2(__nv_bfloat16 lo, __nv_bfloat16 hi) {
  const __nv_bfloat162 v = __halves2bfloat162(lo, hi);
  return *reinterpret_cast<const uint32_t *>(&v);
}
__device__ __forceinline__ uint32_t movmatrix_trans(uint32_t x) {
  uint32_t y;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(y) : "r"(x));
  return y;
}
__device__ __forceinline__ void cp_async16_l2_at(uint32_t dst, const void *src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("{\n.reg .b64 state;\nmbarrier.arrive.shared.b64 state, [%0];\n}\n" ::"r"(bar) : "memory");
}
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
__device__ __forceinline__ void pair_barrier(int id) {
  asm volatile("bar.sync %0, 64;\n" ::"r"(id) : "memory");
}
#endif

template <bool kSplit, bool kWide, bool kExchange>
__global__ void __launch_bounds__(threads(kSplit), 1) rows_ideal_kernel(Args a) {
#if !IGNIS_F32_ACCUMULATE_MMA
  __trap();  // compute capability 12.0 and up alone, as the Rows form (full_rate.h)
#else
  constexpr int kWarpsARow = kSplit ? 2 : 1;
  constexpr int kConsumers = kWarpsARow * kRows;
  constexpr int kTiles = kHd / 16 / kWarpsARow;  // a warp's 16-dimension tiles of the score's sum and of O
  constexpr unsigned kFull = 0xFFFFFFFFu;
  extern __shared__ __align__(128) uint8_t smem[];
  const int ring = a.ring;
  const uint32_t ring_base = smem_addr(smem);
  float4 *const xbuf = reinterpret_cast<float4 *>(smem + static_cast<size_t>(ring) * kChunkBytes);
  uint64_t *const bars =
      reinterpret_cast<uint64_t *>(smem + static_cast<size_t>(ring) * kChunkBytes + (kSplit ? kExchangeBytes : 0));
  const int32_t id = static_cast<int32_t>(blockIdx.x);
  const int kvh = id % a.kv_heads, gi = id / a.kv_heads;
  const int32_t q0 = (a.first & ~(kRows - 1)) + kRows * gi;
  const int32_t lo = max(q0, a.first), hi = min(q0 + kRows, a.end) - 1;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int32_t u0 = a.union_off[gi], total = a.union_off[gi + 1] - u0;
  const int32_t chunks = (total + kChunk - 1) / kChunk;
  if (tid < ring) {
    mbar_init(smem_addr(&bars[tid]), 32);                                  // the producer's lanes' copies
    mbar_init(smem_addr(&bars[kRingMax + tid]), kWarpsARow * (hi - lo + 1));  // the row warps in the call
  }
  __syncthreads();

  if (warp == kConsumers) {
    // ---- the producer: the host's union, chunk after chunk ----
    const int2 *const ue = a.union_ent + u0;
    constexpr int kPer = kWide ? kChunk / 4 : 1;  // the entries a lane copies a chunk
    const auto key_of = [&](int it) { return kWide ? 4 * it + (lane >> 3) : lane >> 1; };
    int2 en[kPer];
#pragma unroll
    for (int it = 0; it < kPer; ++it) en[it] = key_of(it) < total ? ue[key_of(it)] : make_int2(0, 0);
    for (int32_t c = 0; c < chunks; ++c) {
      const int s = c % ring;
      if (c >= ring) mbar_wait(smem_addr(&bars[kRingMax + s]), static_cast<uint32_t>((c / ring - 1) & 1));
      const uint32_t chunk = ring_base + static_cast<uint32_t>(s) * kChunkBytes;
#pragma unroll
      for (int it = 0; it < kPer; ++it) {
        const int key = key_of(it);
        if (kChunk * c + key < total) {
          const int copy = en[it].x & 3;
          const int64_t row = static_cast<int64_t>(en[it].x >> 2) * a.kv_heads + kvh;
          const __nv_bfloat16 *ks = (copy == 2 ? a.own_k : a.k) + row * kHd, *vs = (copy == 2 ? a.own_v : a.v) + row * kHd;
          const int sw = en[it].y & 7;
          const uint32_t slot = chunk + static_cast<uint32_t>(key) * kSlot;
          if (kWide) {
            // Lane part p of each 128-byte segment j: one 128-byte request a key a segment.
            const int part = lane & 7;
            const uint32_t dst = slot + (static_cast<uint32_t>(part ^ sw) << 4);
#pragma unroll
            for (int j = 0; j < kHd / 64; ++j) cp_async16_l2_at(dst + 128 * j, ks + 64 * j + 8 * part);
#pragma unroll
            for (int j = 0; j < kHd / 64; ++j) cp_async16_l2_at(dst + kHd * 2 + 128 * j, vs + 64 * j + 8 * part);
          } else {
            // Round 2's: two lanes a key, parts 2 q + half (a 32-byte sector a key an instruction).
            const int half = lane & 1;
#pragma unroll
            for (int j = 0; j < kHd / 64; ++j) {
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                cp_async16_l2_at(slot + 128 * j + (static_cast<uint32_t>((2 * q + half) ^ sw) << 4),
                                 ks + 64 * j + 16 * q + 8 * half);
              }
            }
#pragma unroll
            for (int j = 0; j < kHd / 64; ++j) {
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                cp_async16_l2_at(slot + kHd * 2 + 128 * j + (static_cast<uint32_t>((2 * q + half) ^ sw) << 4),
                                 vs + 64 * j + 16 * q + 8 * half);
              }
            }
          }
        }
      }
      mbar_arrive_copies(smem_addr(&bars[s]));
      // The next chunk's entries, loading while this one's copies land.
#pragma unroll
      for (int it = 0; it < kPer; ++it) {
        const int e = kChunk * (c + 1) + key_of(it);
        en[it] = e < total ? ue[e] : make_int2(0, 0);
      }
    }
    return;
  }
  // ---- a row's warp (two: each half the dimensions): its entries, sixteen at a time ----
  const int i = warp / kWarpsARow, h = kSplit ? warp % 2 : 0;
  const int32_t x = q0 + i;
  if (x < lo || x > hi) return;
  const int g = lane >> 2, tig = lane & 3;
  const __nv_bfloat16 *qrow = a.q + (static_cast<size_t>(x - a.first) * a.q_heads + kvh * kHeads + g) * kHd;
  uint32_t qb[kTiles][2];  // Q^T as m16n8k16 B fragments: head g, the warp's dimensions 16 ks + 2 tig (+ 8)
#pragma unroll
  for (int kk = 0; kk < kTiles; ++kk) {
    const int ks = h * kTiles + kk;
    qb[kk][0] = *reinterpret_cast<const uint32_t *>(qrow + 16 * ks + 2 * tig);
    qb[kk][1] = *reinterpret_cast<const uint32_t *>(qrow + 16 * ks + 8 + 2 * tig);
  }
  float o[kTiles][4];  // O^T: the warp's dimensions 16 t + g (+ 8), heads 2 tig and 2 tig + 1
#pragma unroll
  for (int t = 0; t < kTiles; ++t) o[t][0] = o[t][1] = o[t][2] = o[t][3] = 0.0F;
  float m0 = neg_inf(), m1 = neg_inf(), l0 = 0.0F, l1 = 0.0F;
  const float scale = kLog2e / sqrtf(static_cast<float>(kHd));
  const int32_t *const rl = a.row_ent + static_cast<size_t>(x - a.first) * a.width;
  const int cnt = a.counts[x - a.first];
  const int j = lane & 15;
  int ce = j < cnt ? rl[j] : INT_MAX;  // entry base + j: union index << 3 | swizzle
  int base = 0, waited = 0, released = 0, step = 0;
  // A chunk is passed in order, its full barrier seen before its empty barrier's arrival: the producer refills a
  // slot once every row warp passed its chunk, so no arrival falls in a later chunk's phase.
  const auto wait_full = [&](int c) { mbar_wait(smem_addr(&bars[c % ring]), static_cast<uint32_t>((c / ring) & 1)); };
  const auto pass_to = [&](int c) {
    for (; released < c; ++released) {
      if (waited <= released) {
        wait_full(released);
        waited = released + 1;
      }
      __syncwarp();  // every lane's reads of the chunk are done
      if (lane == 0) mbar_arrive(smem_addr(&bars[kRingMax + released % ring]));
    }
  };
  while (base < cnt) {
    const int c_head = __shfl_sync(kFull, ce, 0) >> 7;  // the chunk of the step's first entry
    pass_to(c_head);
    const bool valid = base + j < cnt && (ce >> 7) < c_head + a.hold;
    const int have = __popc(__ballot_sync(kFull, valid) & 0xFFFFu);
    const int nb = base + have;
    const int nce = nb + j < cnt ? rl[nb + j] : INT_MAX;  // the next step's entries, loading under this one
    const int c_last = __shfl_sync(kFull, ce, have - 1) >> 7;
    for (; waited <= c_last; ++waited) wait_full(waited);
    __syncwarp();  // the lanes converged for the .aligned ldmatrix and mma below
    // Entries past `have` read entry 0's rows, their scores -inf, so their weights are exactly 0.
    const int ce0 = __shfl_sync(kFull, ce, 0);  // every lane: a full-mask shuffle in a branch hangs the warp
    const int ent = valid ? ce : ce0;
    const int ks_slot = (ent >> 3) % (ring * kChunk), ksw = ent & 7;
    const uint32_t kaddr = ring_base + static_cast<uint32_t>(ks_slot) * kSlot;
    float st[4] = {0.0F, 0.0F, 0.0F, 0.0F}, su[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
    for (int kk = 0; kk < kTiles; kk += 2) {
      const int ks = h * kTiles + kk;
      uint32_t af[4], ag[4];
      ldsm_x4_at(af, kaddr + (static_cast<uint32_t>((2 * ks + (lane >> 4)) ^ ksw) << 4));
      ldsm_x4_at(ag, kaddr + (static_cast<uint32_t>((2 * ks + 2 + (lane >> 4)) ^ ksw) << 4));
      mma_bf16(st, af, qb[kk][0], qb[kk][1]);
      mma_bf16(su, ag, qb[kk + 1][0], qb[kk + 1][1]);
    }
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) st[jj] += su[jj];
    if (kSplit && kExchange) {
      // The two halves' partial scores, summed in the same order in both warps (the same softmax in both).
      float4 *const xb = xbuf + static_cast<size_t>((i * 2 + (step & 1)) * 2) * 32;
      xb[h * 32 + lane] = make_float4(st[0], st[1], st[2], st[3]);
      pair_barrier(1 + i);
      const float4 p0 = xb[lane], p1 = xb[32 + lane];
      st[0] = p0.x + p1.x;
      st[1] = p0.y + p1.y;
      st[2] = p0.z + p1.z;
      st[3] = p0.w + p1.w;
    }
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
    const uint32_t b0 = movmatrix_trans(pack_bf16x2(p0, p1)), b1 = movmatrix_trans(pack_bf16x2(p2, p3));
    const int jv = (lane & 7) + ((lane >> 4) << 3);
    const int vs = __shfl_sync(kFull, ks_slot, jv), vsw = __shfl_sync(kFull, ksw, jv);
    const uint32_t vaddr = ring_base + static_cast<uint32_t>(vs) * kSlot + kHd * 2;
    if (__any_sync(kFull, al0 != 1.0F || al1 != 1.0F)) {
#pragma unroll
      for (int t = 0; t < kTiles; ++t) {
        o[t][0] *= al0;
        o[t][1] *= al1;
        o[t][2] *= al0;
        o[t][3] *= al1;
      }
    }
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
      const int tt = h * kTiles + t;
      uint32_t af[4];
      ldsm_x4_trans_at(af, vaddr + (static_cast<uint32_t>((2 * tt + ((lane >> 3) & 1)) ^ vsw) << 4));
      mma_bf16(o[t], af, b0, b1);
    }
    base = nb;
    ce = nce;
    ++step;
  }
  pass_to(chunks);
  const float i0 = l0 > 0.0F ? 1.0F / l0 : 0.0F, i1 = l1 > 0.0F ? 1.0F / l1 : 0.0F;
  __nv_bfloat16 *dst = a.out + (static_cast<size_t>(x - a.first) * a.q_heads + kvh * kHeads + g) * kHd;
#pragma unroll
  for (int t = 0; t < kTiles; ++t) {
    const int tt = h * kTiles + t;
    const uint32_t lo_d = movmatrix_trans(pack_bf16x2(__float2bfloat16_rn(o[t][0] * i0), __float2bfloat16_rn(o[t][1] * i1)));
    const uint32_t hi_d = movmatrix_trans(pack_bf16x2(__float2bfloat16_rn(o[t][2] * i0), __float2bfloat16_rn(o[t][3] * i1)));
    *reinterpret_cast<uint32_t *>(dst + 16 * tt + 2 * tig) = lo_d;
    *reinterpret_cast<uint32_t *>(dst + 16 * tt + 8 + 2 * tig) = hi_d;
  }
#endif
}

}  // namespace rows_ideal
