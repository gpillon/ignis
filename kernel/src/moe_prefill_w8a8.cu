// ignis kernel leaf: the routed experts of a prefill chunk on the integer MMA -- OURS
// (kernel/include/ignis_moe.h, IGNIS_MOE_PREFILL_W8A8, GitHub #825).
//
// The grouping of moe_prefill.cu and its items of up to 64 rows of one expert; a CTA an item x
// 256 output columns, its 8 warps along the columns over every m16 block of the item's rows, so
// every weight tile is decoded once per CTA; multiplied in the forms a GeForce card runs at full
// rate on every architecture it is built for (ADR 0080): s8 x u8 -> s32 `mma.sync` m16n8k32.
//
//   weights  The codebook value of a trellis step is c (1024 + s) + b, s the byte sum of the
//            hashed state, an integer in [0, 1020], c = fp16 0x1EEE and b = fp16 0xC931. Here
//            it is taken as w' = 4c u + d with u = (s + 2) >> 2 in [0, 255] and d = 1024 c + b:
//            one DP4A with weights 64 and accumulator 128 gives 64 (s + 2), whose byte 1 is u,
//            and three PRMTs pack four. |w' - w| <= 2c plus w's own fp16 rounding (the codebook's
//            standard deviation is 1).
//            A lane's 8 states of tile (kt) and of tile (kt + 1) are its two B registers of the
//            m16n8k32 MMAs of the tile's two n8 halves, once the k order inside every 16 inputs
//            is read as MMA position 4 t + i <-> input 2 t + {0, 1, 8, 9}[i]. The activations
//            are written in that order, so the product is the same sum.
//   inputs   Rotated as the F16 route rotates them (x o suh, the 128-wide Hadamard), then one
//            int8 scale per (row, 128 inputs): q = rn(a / s), s = max |a| / 127. A k-block's s32
//            sums fold into fp32 accumulators times the row's s; the w' offset is one term per row,
//            d sum_b s_b sum_k q, so a column's value is 4c acc + d term.
//   gate/up  Its epilogue rotates back, applies svh and SwiGLU, and makes down's input block b:
//            times down's suh, rotated, int8 per (row, b), with s and s sum q kept per (row, b).
//            In Qwen4-35B-A3B's set (kPreparedPrefill, GitHub #940) one launch first prepares each
//            sorted row's input once, a warp per row with the same expressions on the same lanes,
//            into the workspace (codes, scales, the row's d-term sum), and the gate/up CTAs read it
//            by cp.async as down reads its input, instead of rotating and quantizing every row in
//            each of the item's output-block CTAs; both GEMMs then run two CTAs of 256 threads an
//            SM (the section at the end), or, on IGNIS_MOE_PREFILL_W8A8_SPLIT (GitHub #959), two
//            CTAs of 320 whose producer warps decode the weights into shared memory while their
//            consumer warps run the MMAs, with the same bits. Flash-Next's set, whose workspace holds
//            no such region, rotates and quantizes in the CTA.
//   down     Reads that block by cp.async; its epilogue rotates back, applies svh and the routing
//            weight, and adds into the fixed-point accumulator with lanes on consecutive int64s.
// A row's result depends on that row only (its scales, its sums, an MMA row's independence):
// the rows beside it in a call, and so where a prompt is cut into calls, move no bit.

#include "experts_w8a8_tiles.h"
#include "int8_quant.cuh"
#include "launch_plan.h"
#include "moe_workspace.cuh"
#include "trellis_decode.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <type_traits>

namespace ignis_moe::IGNIS_MOE_SET {
namespace {

static_assert(kHidden % 256 == 0 && kInter % 128 == 0, "the CTA tiles");

// The two constants of the codebook's affine map, as the trellis decode reads them.
__device__ __forceinline__ float codebook_c() { return __half2float(__ushort_as_half(0x1EEE)); }
__device__ __forceinline__ float codebook_d() { return 1024.0f * codebook_c() + __half2float(__ushort_as_half(0xC931)); }

__device__ __forceinline__ void mma_s8u8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Where a lane reads state j of class K2 from its normalized window (GitHub #959): r, the state's
// offset above the window's low word (state_shift - 32); the top 16 bits (r = 16) by one shift; or
// bytes k, k + 1 of a base x, the window's 32 bits at offset rb, by one byte permute with zeros, x
// shared by two states 8 bits apart (one shift for both) or the window's high word itself; else a
// shift and a mask. The same 16 bits as (window >> (32 + r)) & 0xFFFF in fewer instructions where
// the class's offsets allow it (K = 2, 2.5 and 4; K = 3's eight offsets differ modulo 8).
struct StatePlan {
  int kind;  // 0 shift and mask, 1 the top 16 bits, 2 bytes k, k + 1 of the base at rb
  int rb;
  int k;
};
__host__ __device__ constexpr int state_r(int k2, int j) { return ignis_trellis::state_shift(k2, j) - 32; }
__host__ __device__ constexpr bool has_state_r(int k2, int r) {
  for (int j = 0; j < 8; ++j) {
    if (state_r(k2, j) == r) return true;
  }
  return false;
}
__host__ __device__ constexpr StatePlan state_plan(int k2, int j) {
  const int r = state_r(k2, j);
  if (r == 16) return StatePlan{1, 0, 0};
  if (r >= 0 && r % 8 == 0) return StatePlan{2, 0, r / 8};
  if (has_state_r(k2, r - 8)) return StatePlan{2, r - 8, 1};
  if (has_state_r(k2, r + 8)) return StatePlan{2, r, 0};
  return StatePlan{0, 0, 0};
}
// The window's 32 bits at offset r above its low word, r in (-32, 32).
template <int R>
__device__ __forceinline__ uint32_t window_at(uint32_t hi, uint32_t lo) {
  if constexpr (R >= 0) {
    return hi >> R;
  } else {
    return __funnelshift_r(lo, hi, 32 + R);
  }
}
// State j's 64 (s + 2), s the byte sum of the hashed state: u = (s + 2) >> 2 in byte 1.
template <int K2, int J>
__device__ __forceinline__ uint32_t state_code(uint32_t hi, uint32_t lo) {
  constexpr StatePlan sp = state_plan(K2, J);
  uint32_t state;
  if constexpr (sp.kind == 1) {
    state = hi >> 16;
  } else if constexpr (sp.kind == 2) {
    state = __byte_perm(window_at<sp.rb>(hi, lo), 0u, 0x4400u | ((sp.k + 1) << 4) | sp.k);
  } else {
    state = window_at<state_r(K2, J)>(hi, lo) & 0xFFFFu;
  }
  return __dp4a(state * ignis_trellis::kMul1, 0x40404040u, 128u);
}

// A lane's eight u of one tile, as two B registers: states 0-3 (n8 half 0) and 4-7 (half 1).
template <int K2>
__device__ __forceinline__ void decode_u8(uint32_t word0, uint32_t word1, const ignis_trellis::LanePlan &plan,
                                          uint32_t &half0, uint32_t &half1) {
  const uint64_t window = ((static_cast<uint64_t>(word0) << 32) | word1) << plan.off;
  const uint32_t hi = static_cast<uint32_t>(window >> 32), lo = static_cast<uint32_t>(window);
  const uint32_t d0 = state_code<K2, 0>(hi, lo), d1 = state_code<K2, 1>(hi, lo);
  const uint32_t d2 = state_code<K2, 2>(hi, lo), d3 = state_code<K2, 3>(hi, lo);
  const uint32_t d4 = state_code<K2, 4>(hi, lo), d5 = state_code<K2, 5>(hi, lo);
  const uint32_t d6 = state_code<K2, 6>(hi, lo), d7 = state_code<K2, 7>(hi, lo);
  half0 = __byte_perm(__byte_perm(d0, d1, 0x0051), __byte_perm(d2, d3, 0x0051), 0x5410);
  half1 = __byte_perm(__byte_perm(d4, d5, 0x0051), __byte_perm(d6, d7, 0x0051), 0x5410);
}

// A lane's 4 inputs (128 * blk + 4 lane + q) of one row's 128-block, its words `xr` of x and `sr` of
// the block's suh, times suh and rotated (the 128-wide Hadamard): the one spelling of the A side's
// rotation, whichever kernel runs it.
__device__ __forceinline__ void rotate_words(uint2 xr, uint2 sr, float (&v)[4]) {
  const float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&xr.x));
  const float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&xr.y));
  const float2 s01 = __half22float2(*reinterpret_cast<const __half2 *>(&sr.x));
  const float2 s23 = __half22float2(*reinterpret_cast<const __half2 *>(&sr.y));
  v[0] = x01.x * s01.x;
  v[1] = x01.y * s01.y;
  v[2] = x23.x * s23.x;
  v[3] = x23.y * s23.y;
  warp_hadamard128(v);
}

// Byte offset, inside its 16 inputs, of the pair (2 j, 2 j + 1): MMA positions 4 (j % 4) + 2 (j / 4).
__device__ __forceinline__ int pair_offset(int j) { return 4 * (j & 3) + 2 * (j >> 2); }

// Quantizes a lane's 4 rotated inputs (128 * blk + 4 lane + q) of one row into `dst` (the row's
// 128 bytes of this block, in MMA order); returns the row's scale s and sets `sum_q` (warp-wide).
// An input that is not finite traps, as a non-finite contribution does on the F16 route: as an
// int8 code it would become a finite wrong number. The block's scale and codes are int8_quant.cuh's
// A8 rule, every input finite.
__device__ __forceinline__ float quantize_block(const float (&v)[4], int8_t *dst, int &sum_q) {
  const int lane = threadIdx.x & 31;
  const bool finite = ignis_int8::finite(v[0]) && ignis_int8::finite(v[1]) && ignis_int8::finite(v[2]) &&
                      ignis_int8::finite(v[3]);
  if (!__all_sync(0xFFFFFFFFu, finite)) { __trap(); }
  // The block's largest magnitude in one warp reduction (GitHub #940): a finite float >= 0 orders as
  // its bits do, so the largest bits are warp_max's value, bit for bit.
  const float lane_max = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
  const float amax = __uint_as_float(__reduce_max_sync(0xFFFFFFFFu, __float_as_uint(lane_max)));
  const ignis_int8::Scale rs = ignis_int8::row_scale(amax, true);
  int q[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) q[i] = ignis_int8::code(v[i], rs.inverse);
  sum_q = __reduce_add_sync(0xFFFFFFFFu, q[0] + q[1] + q[2] + q[3]);  // exact in any order
  const int group = 16 * (lane >> 2);
  const int j = 2 * (lane & 3);  // this lane's pairs: j and j + 1 of its 16
  *reinterpret_cast<uint16_t *>(dst + group + pair_offset(j)) =
      static_cast<uint16_t>((q[0] & 0xFF) | ((q[1] & 0xFF) << 8));
  *reinterpret_cast<uint16_t *>(dst + group + pair_offset(j + 1)) =
      static_cast<uint16_t>((q[2] & 0xFF) | ((q[3] & 0xFF) << 8));
  return rs.scale;
}

struct Params {
  const __nv_bfloat16 *x;
  const float *weights;
  const ignis_moe_slot *slots;
  const uint32_t *offset;
  const uint32_t *item_count;
  const int2 *items;
  const int32_t *sorted;
  int8_t *h8;       // [sorted row][kInter]: down's input, int8 in MMA order
  float *h_scale;   // [sorted row][kGateUpBlocks]: its s per block
  float *h_term;    // [sorted row][kGateUpBlocks]: its s sum q per block
  long long *acc;
  const int32_t *ids;  // kPreparedPrefill: the router's ids, and gate/up's prepared input
  int8_t *a8;          // [sorted row][kHidden], in MMA order
  float *a8_scale;     // [sorted row][kABlocks]: its s per block
  float *a8_term;      // [sorted row]: its d-term sum, sum_b s_b sum q
  int item_rows;       // the items' rows: the grouping's kTileRows, or 128 (GitHub #959, the prepare rewrites them)
  int unused0 = 0;  // padding, written: every byte of a captured node is the call's (spec #954)
  // GitHub #959 round 4: down's token waves (down_waves > 1: the prepare writes their items), each
  // wave_chunks of the call's `chunks` grouping chunks, from the grouping's per-chunk bases.
  const uint32_t *chunk_rows;
  uint32_t *wave_start;
  int4 *wave_items;
  int down_waves;
  int wave_chunks;
  int chunks;
  int unused1 = 0;  // padding, written: every byte of a captured node is the call's (spec #954)
};
static_assert(std::has_unique_object_representations_v<Params>,
              "no padding in a launch argument: every byte of a captured node is the call's");

// A k-block's weight tiles at the widest K: 8 k-tiles of 16 column tiles.
constexpr int kStageWordsMax = 8 * 16 * ignis_trellis::tile_words(8);

// The rows of expert e's item from row r0, items of `tile` rows: <= 0 past the expert's last row.
__device__ __forceinline__ int item_rows(const Params &p, int e, int r0, int tile = kTileRows) {
  return min(tile, static_cast<int>(p.offset[e + 1] - p.offset[e]) - r0);
}


#if IGNIS_MOE_SET_PREPARED_PREFILL
// ---- Qwen4-35B-A3B's set: the input prepared once, two CTAs an SM (GitHub #940) ---------------
//
// Both GEMMs read their input prepared, gate/up's by prepare_w8a8_gate_up_kernel and down's by
// gate/up's epilogue, so a CTA's k-block is two cp.async streams and the MMAs. A CTA of 256 threads
// holds the item's 64 rows x 256 columns, each warp two of the 16 tiles over every m16 block (each
// weight tile still decoded once a CTA), in under half an SM's shared memory, so that two CTAs share
// an SM and one's barriers, decode and epilogue hide behind the other's MMAs; the epilogue takes the
// tile 32 rows at a time. Each output's k-blocks fold in order, one fmaf a k-block of its exact s32
// sum, and the expressions of the input's preparation and of the epilogues are the kernels' above:
// the bits are theirs (test_moe_experts.cu holds the digests).

// Each sorted row's gate/up input, a warp per row: x of its token times its expert's suh, rotated and
// quantized as gate_up_tile does in the CTA, the codes into a8, the block's scale into a8_scale and the
// row's d-term sum, the same fmaf chain over the blocks in order, into a8_term. GitHub #959: eight of the
// row's blocks at a time, four lanes a block: lane 4 v + l of block k0 + v holds inputs 16 i + 4 l + j
// (i < 8, j < 4), so of the 128-wide Hadamard's stages (index bits 0-6, in order) bits 0, 1 and 4-6 pair
// inputs inside the lane and bits 2, 3 between the block's four lanes: warp_hadamard128's stages in its
// order, each the same sum and difference of the same pair, so the same bits on 8 shuffles a block
// instead of 20 (the kernel ran on the shuffles' LSU pipe, 93% busy at 16,384 tokens); the loads still
// four consecutive inputs a lane; the codes, in quantize_block's MMA order, through the warp's shared
// row of the eight blocks (two-byte pairs scattered there, 16-byte stores of consecutive bytes out:
// scattered global stores throttled the first form); the block's amax and code sum, a max and an
// integer sum, in any order.
constexpr int kABlocks = kHidden / 128;
constexpr int kPrepareThreads = 256;
constexpr int kPrepareBlocks = 8;      // blocks a warp rotates at a time, four lanes each
constexpr int kPrepareStride = 128 + 16;  // a block's codes in the warp's shared row, 16 bytes apart in banks
static_assert(kABlocks % kPrepareBlocks == 0, "the row's blocks in passes of eight");

// GitHub #959 round 3: the call's items rewritten as items of p.item_rows (128) rows, before the GEMMs
// read them, by the prepare's first CTA, a thread an expert: expert e's ceil(rows / 128) items in expert
// order, as the grouping lists its 64-row ones, over them (never more of them) and their count. The
// rows of an item, and so every row's arithmetic, are the grouping's: only which CTA multiplies them.
static_assert(kPrepareThreads == kExperts, "a thread an expert");
__device__ void q_rewrite_items(const Params &p) {
  __shared__ uint32_t scan[kExperts];
  const int e = static_cast<int>(threadIdx.x);
  const uint32_t tile = static_cast<uint32_t>(p.item_rows);
  const uint32_t tiles = (p.offset[e + 1] - p.offset[e] + tile - 1) / tile;
  scan[e] = tiles;
  __syncthreads();
  for (int d = 1; d < kExperts; d <<= 1) {
    const uint32_t add = e >= d ? scan[e - d] : 0u;
    __syncthreads();
    scan[e] += add;
    __syncthreads();
  }
  const uint32_t end = scan[e];
  int2 *items = const_cast<int2 *>(p.items);  // the workspace's list, the grouping's output
  for (uint32_t r = 0; r < tiles; ++r) items[end - tiles + r] = make_int2(e, static_cast<int>(r * tile));
  if (e == kExperts - 1) *const_cast<uint32_t *>(p.item_count) = end;
}

// GitHub #959 round 4: down's items in token waves, beside the 128-row items gate/up reads, by the
// prepare's first CTA, a thread an expert. Wave w takes the call's grouping chunks w c .. w c + c - 1
// (c = p.wave_chunks), and expert e's rows in it run from its first sorted row in chunk w c to its first
// in chunk (w + 1) c (the grouping's per-chunk bases), its last row past the call's last chunk: in items
// of 128 rows, the last partial, (expert, first row within the expert, rows); the waves in order, each
// its experts in order; wave_start[w] wave w's first item, wave_start[waves] their count. kWaveGroup
// waves are counted at once, in the shared rows the prepare stages its codes in after. A row's
// arithmetic is the grouping's: only which CTA adds it into the accumulator, and when.
constexpr int kWaveGroup = 8;
static_assert(sizeof(uint32_t) * kWaveGroup * kExperts <= sizeof(int8_t) * (kPrepareThreads / 32) * kPrepareBlocks * kPrepareStride,
              "the waves' counts in the prepare's shared rows");
__device__ void q_wave_items(const Params &p, uint32_t (*count)[kExperts]) {
  const int e = static_cast<int>(threadIdx.x);
  const uint32_t first = p.offset[e], last = p.offset[e + 1];
  const auto wave_row = [&](int w) {  // expert e's first sorted row in wave w, or its end
    const int c = w * p.wave_chunks;
    return c < p.chunks ? p.chunk_rows[static_cast<size_t>(c) * kExperts + e] : last;
  };
  uint32_t base = 0;  // the items of the waves before (the same in every thread)
  for (int w0 = 0; w0 < p.down_waves; w0 += kWaveGroup) {
    uint32_t own[kWaveGroup];
#pragma unroll
    for (int j = 0; j < kWaveGroup; ++j) {
      own[j] = w0 + j < p.down_waves ? (wave_row(w0 + j + 1) - wave_row(w0 + j) + 127u) / 128u : 0u;
      count[j][e] = own[j];
    }
    __syncthreads();
    for (int d = 1; d < kExperts; d <<= 1) {  // each wave's inclusive scan over the experts
      uint32_t add[kWaveGroup];
#pragma unroll
      for (int j = 0; j < kWaveGroup; ++j) add[j] = e >= d ? count[j][e - d] : 0u;
      __syncthreads();
#pragma unroll
      for (int j = 0; j < kWaveGroup; ++j) count[j][e] += add[j];
      __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < kWaveGroup; ++j) {
      if (w0 + j < p.down_waves) {
        const uint32_t lo = wave_row(w0 + j), hi = wave_row(w0 + j + 1);
        const uint32_t at = base + count[j][e] - own[j];
        for (uint32_t k = 0; k < own[j]; ++k) {
          const uint32_t r = lo + 128u * k;
          p.wave_items[at + k] = make_int4(e, static_cast<int>(r - first), static_cast<int>(min(128u, hi - r)), 0);
        }
        if (e == 0) p.wave_start[w0 + j] = base;
        base += count[j][kExperts - 1];
      }
    }
    __syncthreads();  // every thread's counts read before the next group's, or before the codes' rows
  }
  if (e == 0) p.wave_start[p.down_waves] = base;
}

__global__ void __launch_bounds__(kPrepareThreads) prepare_w8a8_gate_up_kernel(Params p, uint32_t rows) {
  __shared__ __align__(16) int8_t codes[kPrepareThreads / 32][kPrepareBlocks * kPrepareStride];
  if (blockIdx.x == 0 && p.item_rows != kTileRows) q_rewrite_items(p);
  if (blockIdx.x == 0 && p.down_waves > 1) q_wave_items(p, reinterpret_cast<uint32_t(*)[kExperts]>(&codes[0][0]));
  const uint32_t row = blockIdx.x * (kPrepareThreads / 32) + (threadIdx.x >> 5);
  if (row >= rows) return;
  const int lane = threadIdx.x & 31;
  const int v = lane >> 2, l = lane & 3;
  int8_t *staged = codes[threadIdx.x >> 5];
  const int a = p.sorted[row];
  const ignis_moe_slot slot = load_slot(p.slots, p.ids[a], IGNIS_MOE_PROJ_GATE_UP);
  const __half *suh = record_planes(slot, kHidden, kGateUpOut, slot.k2).suh;
  const __nv_bfloat16 *x = p.x + static_cast<size_t>(a / kTopK) * kHidden;
  int8_t *dst = p.a8 + static_cast<size_t>(row) * kHidden;
  float term = 0.0f;
#pragma unroll 1
  for (int k0 = 0; k0 < kABlocks; k0 += kPrepareBlocks) {
    const int kb = k0 + v;
    float e[32];  // e[4 i + j]: input 16 i + 4 l + j of block kb
#pragma unroll
    for (int i = 0; i < 8; ++i) {  // rotate_words' products
      const int at = kb * 128 + 16 * i + 4 * l;
      const uint2 xr = *reinterpret_cast<const uint2 *>(x + at);
      const uint2 sr = *reinterpret_cast<const uint2 *>(suh + at);
      const float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&xr.x));
      const float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&xr.y));
      const float2 s01 = __half22float2(*reinterpret_cast<const __half2 *>(&sr.x));
      const float2 s23 = __half22float2(*reinterpret_cast<const __half2 *>(&sr.y));
      e[4 * i + 0] = x01.x * s01.x;
      e[4 * i + 1] = x01.y * s01.y;
      e[4 * i + 2] = x23.x * s23.x;
      e[4 * i + 3] = x23.y * s23.y;
    }
    // A stage inside the lane: the pair (k, k | h) of e, the lower input's sum and difference with the upper.
    const auto local_stage = [&](int h) {
#pragma unroll
      for (int k = 0; k < 32; ++k) {
        if ((k & h) == 0) {
          const float lo = e[k], hi = e[k | h];
          e[k] = lo + hi;
          e[k | h] = lo - hi;
        }
      }
    };
    local_stage(1);  // index bit 0
    local_stage(2);  // bit 1
#pragma unroll
    for (int m = 1; m < 4; m <<= 1) {  // bits 2 and 3, between the block's lanes, as warp_hadamard128's
      const bool upper = (l & m) != 0;
#pragma unroll
      for (int k = 0; k < 32; ++k) {
        const float o = __shfl_xor_sync(0xFFFFFFFFu, e[k], m);
        e[k] = upper ? o - e[k] : e[k] + o;
      }
    }
    local_stage(4);   // bit 4
    local_stage(8);   // bit 5
    local_stage(16);  // bit 6
    bool finite = true;
    float lane_max = 0.0f;
#pragma unroll
    for (int k = 0; k < 32; ++k) {
      e[k] *= 0.08838834764831845f;  // 1 / sqrt(128)
      finite = finite && ignis_int8::finite(e[k]);
      lane_max = fmaxf(lane_max, fabsf(e[k]));
    }
    // quantize_block's rule: a block with an input that is not finite traps (here any of the eight).
    if (!__all_sync(0xFFFFFFFFu, finite)) { __trap(); }
    float amax = fmaxf(lane_max, __shfl_xor_sync(0xFFFFFFFFu, lane_max, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    const ignis_int8::Scale rs = ignis_int8::row_scale(amax, true);
    int sum_q = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {  // quantize_block's stores: this lane's pairs 2 l and 2 l + 1 of group i
      int q[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        q[j] = ignis_int8::code(e[4 * i + j], rs.inverse);
        sum_q += q[j];
      }
      int8_t *group = staged + v * kPrepareStride + 16 * i;
      *reinterpret_cast<uint16_t *>(group + pair_offset(2 * l)) = static_cast<uint16_t>((q[0] & 0xFF) | ((q[1] & 0xFF) << 8));
      *reinterpret_cast<uint16_t *>(group + pair_offset(2 * l + 1)) = static_cast<uint16_t>((q[2] & 0xFF) | ((q[3] & 0xFF) << 8));
    }
    __syncwarp();  // the eight blocks' codes in the shared row; lane L takes bytes 16 L, 16 L + 512 of them
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int at = 16 * lane + 512 * h;
      *reinterpret_cast<uint4 *>(dst + k0 * 128 + at) =
          *reinterpret_cast<const uint4 *>(staged + (at >> 7) * kPrepareStride + (at & 127));
    }
    __syncwarp();  // the shared row read before the next pass writes it
    sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 1);
    sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 2);
    if (l == 0) p.a8_scale[static_cast<size_t>(row) * kABlocks + kb] = rs.scale;
#pragma unroll
    for (int b = 0; b < kPrepareBlocks; ++b) {  // the term's chain, block by block in order
      const float sb = __shfl_sync(0xFFFFFFFFu, rs.scale, 4 * b);
      const int qb = __shfl_sync(0xFFFFFFFFu, sum_q, 4 * b);
      term = fmaf(sb, static_cast<float>(qb), term);
    }
  }
  if (lane == 0) p.a8_term[row] = term;
}

constexpr int kQYRows = 32;  // rows the epilogue holds at once

// GitHub #959 round 3: a CTA's tile of the two GEMMs. Rows rows (kM m16 blocks) x kCols columns:
// Warps warps, each Tiles of the kColTiles 16-column trellis tiles over every m16 block, so each weight
// tile is decoded once a CTA and then multiplies kM m16 blocks; every shape holds 64 fp32 accumulators a
// thread. A k-block's stage: the rows' codes, its weight tiles (kColTiles x 8 k-tiles at the widest K,
// in runs of 8 consecutive columns) and the rows' scales, Stages of them in turn; then, where TermSlot,
// the rows' d-term sums (gate/up) or router ids (down) for the whole tile. The epilogue's window of
// kQYRows rows (an m16 block's float2 stores, 8 rows x 4 lanes, on 32 banks: 8 floats of padding), and
// down's rows' tokens and weights past it, over the stages.
//   Q64      round 2's: 64 x 256, 256 threads, two CTAs an SM (the 64-row items; the split's epilogues)
//   QDown    down's 128 x 128, 256 threads, two CTAs an SM: a decoded tile multiplies 8 m16 blocks
//            and the accumulator's slice a pass touches is 128 columns wide
//   QGateUp  gate/up's 128 x 256 (its epilogue rotates a block's 128 gate and 128 up columns back),
//            512 threads, one CTA an SM, so three stages; Mbar: each stage handed over by two mbarriers
//            past the term slot (its copies landed, its readers done) instead of a CTA barrier a k-block,
//            so its 16 warps, the SM's only ones, need not decode and multiply in step
//            Ahead (with Mbar, one tile a warp): the warp decodes the next k-block's tile between this
//            k-block's MMAs, a second set of fragments in its registers
template <int Rows, int Warps, int Tiles, int Stages, bool TermSlot, bool Mbar = false, bool Ahead = false>
struct QShape {
  static constexpr int kRows = Rows;
  static constexpr int kM = Rows / 16;
  static constexpr int kWarps = Warps;
  static constexpr int kThreads = 32 * Warps;
  static constexpr int kTiles = Tiles;
  static constexpr int kColTiles = Warps * Tiles;
  static constexpr int kCols = 16 * kColTiles;
  static constexpr int kRuns = kColTiles / 8;           // runs of 8 consecutive trellis columns
  static constexpr int kWarpRuns = kRuns * 8 / Warps;    // a warp stages k-tile warp % 8 of this many runs
  static constexpr int kStages = Stages;
  static constexpr size_t kAStageBytes = 128u * Rows;
  static constexpr size_t kBStageBytes = sizeof(uint32_t) * 8 * kColTiles * ignis_trellis::tile_words(8);
  static constexpr size_t kStageBytes = kAStageBytes + kBStageBytes + sizeof(float) * Rows;  // the scales last
  static constexpr size_t kStagesBytes = Stages * kStageBytes;
  static constexpr bool kTermSlot = TermSlot;
  static constexpr bool kMbar = Mbar;
  static constexpr bool kAhead = Ahead;
  static_assert(!kAhead || (kMbar && Tiles == 1 && Stages == 3 && Rows / 16 >= 4), "the decode a k-block ahead's shape");
  static constexpr size_t kBarsOffset = kStagesBytes + (TermSlot ? sizeof(float) * Rows : 0);  // full[Stages], empty[Stages]
  static constexpr size_t kReleasedOffset = kBarsOffset + 2 * sizeof(uint64_t) * Stages;  // a word a warp (q_loop_mbar's release)
  static constexpr size_t kSmemBytes = Mbar ? kReleasedOffset + sizeof(uint32_t) * Warps : kBarsOffset;
  static constexpr int kYStride = kCols + 8;
  static constexpr size_t kYBytes = sizeof(float) * kQYRows * kYStride;
  static constexpr size_t kTokOffset = kYBytes;  // down's rows' tokens, then their routing weights (GitHub #959)
  static constexpr size_t kWeightOffset = kTokOffset + sizeof(int32_t) * Rows;
  static constexpr size_t kRowsEnd = kWeightOffset + sizeof(float) * Rows;  // then, without a term slot, the terms
  static_assert(Rows % 16 == 0 && kColTiles % 8 == 0 && kWarpRuns >= 1 && (kWarpRuns == 1 || Warps == 8), "the staging's warps");
  static_assert(kStageBytes % 16 == 0 && kYBytes <= kStagesBytes, "the epilogue's rows over the stages");
  static_assert(kRowsEnd + (TermSlot ? 0 : sizeof(float) * Rows) <= kStagesBytes, "down's rows over the stages, past the window");
};
using Q64 = QShape<64, 8, 2, 2, true>;              // 49,920 B: two CTAs an SM
using QDown = QShape<128, 8, 1, 2, false>;          // 50,176 B: two CTAs an SM (2 x (50,176 + 1,024) = 102,400)
using QGateUp = QShape<128, 16, 1, 3, true>;        // 100,352 B: one CTA an SM
using QGateUpM = QShape<128, 16, 1, 3, true, true>; // 100,464 B: one CTA an SM
using QGateUpA = QShape<128, 16, 1, 3, true, true, true>;
static_assert(Q64::kRows == kTileRows, "the grouping's items");
static_assert(Q64::kSmemBytes == static_cast<size_t>(ignis::launch_plan::kExpertsQ64SmemBytes) &&
                  QDown::kSmemBytes == static_cast<size_t>(ignis::launch_plan::kExpertsDown128SmemBytes) &&
                  QGateUpM::kSmemBytes == static_cast<size_t>(ignis::launch_plan::kExpertsGateUp128SmemBytes) &&
                  QGateUp::kSmemBytes <= QGateUpM::kSmemBytes && QGateUpA::kSmemBytes == QGateUpM::kSmemBytes &&
                  QGateUp::kThreads == ignis::launch_plan::kExpertsGateUp128Threads,
              "the tiles' shapes, as their launch plan reads them (launch_plan.h)");

// Round 2's names, the 64-row tile's (the split kernels share its epilogues).
constexpr int kQWarps = Q64::kWarps;
constexpr int kQTilesPerWarp = Q64::kTiles;                // 2
constexpr size_t kQAStageBytes = Q64::kAStageBytes;        // 8,192: 64 rows x 128 codes
constexpr size_t kQBStageBytes = Q64::kBStageBytes;        // 16,384
constexpr size_t kQYBytes = Q64::kYBytes;                  // 33,792
constexpr size_t kQWeightOffset = Q64::kWeightOffset;
static_assert(kQBStageBytes == sizeof(uint32_t) * kStageWordsMax, "a k-block's 16 column tiles at the widest K");

// Byte offset of 16-byte chunk c of row r in a stage's input: the chunks of a row are permuted by its
// low three bits, so ldmatrix's eight rows of one chunk column hit eight banks.
__device__ __forceinline__ int q_offset(int r, int c) { return (r * 8 + (c ^ (r & 7))) * 16; }

__device__ __forceinline__ uint32_t q_smem(const void *p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

// A 4-byte cp.async, zero past `bytes` (the .ca form, the one of that size).
__device__ __forceinline__ void cp_async4(uint32_t dst, const void *src, int bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "r"(bytes));
}

// Stage k-block kb (GitHub #959: a few instructions a copy, from the thread's index and the tile's
// uniform values, so no address of it is held across the main loop): the rows' input, rows
// r = tid / 8 + (threads / 8) i at 16-byte chunk tid % 8 (row stride `stride`; a row past `rows` zero,
// one past the last m16 block not copied); below the tile's rows the row's scale (row stride
// `scale_stride`, zero past `rows`); and the weight tiles of the shape's runs of 8 consecutive tiles,
// run r into slots kt * kColTiles + 8 r: warp w stages k-tile kt = w % 8 of its kWarpRuns runs from run
// w / 8, `words` its first run at this k-block, a second `run_gap` words on, the warp's lanes on
// consecutive 16-byte chunks.
template <int K2, class S>
__device__ __forceinline__ void q_stage(unsigned char *stage, const int8_t *a, int stride, const float *scales, int scale_stride,
                                        int rows, int mblocks, const uint32_t *words, int run_gap, int kb) {
  const uint32_t base = q_smem(stage);
  const int t = static_cast<int>(threadIdx.x), ch = t & 7;
  constexpr int kRowStep = S::kThreads / 8;
#pragma unroll
  for (int i = 0; i < S::kRows / kRowStep; ++i) {
    const int row = (t >> 3) + kRowStep * i;
    if (row < 16 * mblocks) {
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(base + q_offset(row, ch)),
                   "l"(a + (row < rows ? row : 0) * stride + kb * 128 + 16 * ch), "r"(row < rows ? 16 : 0));
    }
  }
  constexpr int tile = ignis_trellis::tile_words(K2);
  constexpr int chunks = 2 * tile;  // 16-byte chunks of a run's 8 tiles
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  uint32_t *b = reinterpret_cast<uint32_t *>(stage + S::kAStageBytes) + ((warp & 7) * S::kColTiles + 8 * (warp >> 3)) * tile;
#pragma unroll
  for (int j = 0; j < (chunks + 31) / 32; ++j) {
    const int q = lane + 32 * j;
    if (chunks % 32 == 0 || q < chunks) {
#pragma unroll
      for (int r = 0; r < S::kWarpRuns; ++r) cp_async16(b + r * 8 * tile + 4 * q, words + r * run_gap + 4 * q);
    }
  }
  if (t < S::kRows) {
    cp_async4(base + S::kAStageBytes + S::kBStageBytes + 4 * t, scales + (t < rows ? t : 0) * scale_stride + kb, t < rows ? 4 : 0);
  }
}

// mbarriers (GitHub #959): a phase completes when its count of arrivals has arrived; a waiter names the
// phase by its parity, unambiguous while no waiter can fall two phases behind. sm_90 and up suspend in
// try_wait; RTX 30 and RTX 40 poll test_wait.
__device__ __forceinline__ uint32_t s_smem(const void *p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void s_bar_init(uint64_t *b, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" ::"r"(s_smem(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void s_bar_arrive(uint64_t *b) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared.b64 st, [%0];\n}\n" ::"r"(s_smem(b)) : "memory");
}
// The thread's arrival once every cp.async it has issued so far has landed (GitHub #959 round 3).
__device__ __forceinline__ void s_bar_arrive_copies(uint64_t *b) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" ::"r"(s_smem(b)) : "memory");
}
__device__ __forceinline__ void s_bar_wait(uint64_t *b, uint32_t parity) {
  uint32_t done = 0;
#if __CUDA_ARCH__ >= 900
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(done)
                 : "r"(s_smem(b)), "r"(parity)
                 : "memory");
  } while (!done);
#else
  for (;;) {
    asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(done)
                 : "r"(s_smem(b)), "r"(parity)
                 : "memory");
    if (done) break;
    __nanosleep(20);
  }
#endif
}

// One k-block for a warp: tile by tile (its S::kTiles), the tile decoded once into B registers, then
// every m16 block's s32 sums folded into the fp32 accumulators times the row's s, as mma_block folds
// them. The item's m16 block count read at run time (GitHub #959: its four or more blocks' form),
// whose loop holds one block's sums and fragments at a time, in the registers two CTAs of 256 threads
// an SM (or one of 512) leave a thread.
template <int K2, class S>
__device__ __forceinline__ void q_mma(const unsigned char *stage, int mblocks, const ignis_trellis::LanePlan &plan,
                                      float (&acc)[S::kM][S::kTiles][2][4]) {
  constexpr int words = ignis_trellis::tile_words(K2);
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int slot0 = S::kTiles * (threadIdx.x >> 5);
  const uint32_t *b = reinterpret_cast<const uint32_t *>(stage + S::kAStageBytes);
  const float *sc = reinterpret_cast<const float *>(stage + S::kAStageBytes + S::kBStageBytes);
#pragma unroll
  for (int n = 0; n < S::kTiles; ++n) {
    uint32_t bf[4][2][2];  // [k32 step][n8 half][k half]
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        const uint32_t *tile = b + ((2 * ks + kh) * S::kColTiles + slot0 + n) * words;
        decode_u8<K2>(tile[plan.w0], tile[plan.w1], plan, bf[ks][0][kh], bf[ks][1][kh]);
      }
    }
#pragma unroll
    for (int mi = 0; mi < S::kM; ++mi) {
      if (mi >= mblocks) break;
      int sums[2][4] = {};
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t af[4];
        ldmatrix_x4(af, stage + q_offset(mi * 16 + (lane & 15), 2 * ks + (lane >> 4)));
        mma_s8u8(sums[0], af, bf[ks][0][0], bf[ks][0][1]);
        mma_s8u8(sums[1], af, bf[ks][1][0], bf[ks][1][1]);
      }
      const float s0 = sc[mi * 16 + g], s1 = sc[mi * 16 + g + 8];
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        acc[mi][n][hf][0] = fmaf(s0, static_cast<float>(sums[hf][0]), acc[mi][n][hf][0]);
        acc[mi][n][hf][1] = fmaf(s0, static_cast<float>(sums[hf][1]), acc[mi][n][hf][1]);
        acc[mi][n][hf][2] = fmaf(s1, static_cast<float>(sums[hf][2]), acc[mi][n][hf][2]);
        acc[mi][n][hf][3] = fmaf(s1, static_cast<float>(sums[hf][3]), acc[mi][n][hf][3]);
      }
    }
  }
}

// q_mma's sums for an item of MB < 4 m16 blocks, the decode beside the MMAs inside the warp (GitHub
// #959): k32 step by k32 step over the warp's tiles, the next step's two decode calls issued before this
// step's MMAs over the MB blocks, whose s32 sums are kept across a tile's four steps and folded once,
// in q_mma's order (exact integer sums of the same products, the same fmaf a k-block: the same bits),
// and no branch inside the loop. At four blocks the sums and fragments it keeps do not fit the
// registers two CTAs an SM leave a thread (spilled, it runs at less than half q_mma's rate): q_mma.
template <int K2, class S, int MB>
__device__ __forceinline__ void q_mma_pipelined(const unsigned char *stage, const ignis_trellis::LanePlan &plan,
                                                float (&acc)[S::kM][S::kTiles][2][4]) {
  constexpr int words = ignis_trellis::tile_words(K2);
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int slot0 = S::kTiles * (threadIdx.x >> 5);
  const uint32_t *b = reinterpret_cast<const uint32_t *>(stage + S::kAStageBytes);
  const float *sc = reinterpret_cast<const float *>(stage + S::kAStageBytes + S::kBStageBytes);
  const auto decode = [&](int n, int ks, uint32_t (&f)[2][2]) {  // f[n8 half][k half]
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      const uint32_t *tile = b + ((2 * ks + kh) * S::kColTiles + slot0 + n) * words;
      decode_u8<K2>(tile[plan.w0], tile[plan.w1], plan, f[0][kh], f[1][kh]);
    }
  };
  uint32_t cur[2][2];
  decode(0, 0, cur);
#pragma unroll
  for (int n = 0; n < S::kTiles; ++n) {
    int sums[MB][2][4];
#pragma unroll
    for (int mi = 0; mi < MB; ++mi) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
#pragma unroll
        for (int q = 0; q < 4; ++q) sums[mi][hf][q] = 0;
      }
    }
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const bool more = ks < 3 || n + 1 < S::kTiles;
      uint32_t next[2][2] = {};
      if (more) decode(ks < 3 ? n : n + 1, ks < 3 ? ks + 1 : 0, next);
#pragma unroll
      for (int mi = 0; mi < MB; ++mi) {
        uint32_t af[4];
        ldmatrix_x4(af, stage + q_offset(mi * 16 + (lane & 15), 2 * ks + (lane >> 4)));
        mma_s8u8(sums[mi][0], af, cur[0][0], cur[0][1]);
        mma_s8u8(sums[mi][1], af, cur[1][0], cur[1][1]);
      }
      if (more) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          cur[hf][0] = next[hf][0];
          cur[hf][1] = next[hf][1];
        }
      }
    }
#pragma unroll
    for (int mi = 0; mi < MB; ++mi) {
      const float s0 = sc[mi * 16 + g], s1 = sc[mi * 16 + g + 8];
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        acc[mi][n][hf][0] = fmaf(s0, static_cast<float>(sums[mi][hf][0]), acc[mi][n][hf][0]);
        acc[mi][n][hf][1] = fmaf(s0, static_cast<float>(sums[mi][hf][1]), acc[mi][n][hf][1]);
        acc[mi][n][hf][2] = fmaf(s1, static_cast<float>(sums[mi][hf][2]), acc[mi][n][hf][2]);
        acc[mi][n][hf][3] = fmaf(s1, static_cast<float>(sums[mi][hf][3]), acc[mi][n][hf][3]);
      }
    }
  }
}

// q_loop's k-blocks with each stage handed over by mbarriers instead of a CTA barrier a k-block (GitHub
// #959 round 3, QGateUpM): full[s] completes when every thread's copies into stage s have landed
// (cp.async.mbarrier.arrive, one arrival a thread), empty[s] when every warp has read it (one arrival a
// warp). A warp multiplies k-block kb once its stage is full, releases the stage, then refills the stage
// k-block kb - 1 used with k-block kb + Stages - 1 once every warp has released that one: a warp may run
// a k-block ahead of the slowest, so the warps' decode and MMAs need not fall in step. A stage's uses
// alternate fills and releases strictly, so no waiter falls two phases behind its parity. The same
// k-blocks, folded in the same order: the same bits. Release (spec #954's race sweep): an arrive is not
// held behind a load still in flight, and the compiler placed the folds' scale loads (and their FFMAs)
// after it, so the arrive could land first and the next fill's copies overwrite the scales under the read,
// as fp8_linear's persistent form's loader did its rows (GitHub #956). Each lane stores the XOR of a fold
// of every m16 block and tile, which reads every A fragment, B word and scale of the stage the warp used,
// to the warp's word past the barriers before the arrive, a store of the loaded values, which the
// arrive's release orders: the reads have landed when the stage goes back.
template <int K2, class S, int MB>
__device__ __forceinline__ void q_loop_mbar(unsigned char *smem, int kblocks, const int8_t *a, int stride, const float *scales,
                                            int scale_stride, int rows, int mblocks, const uint32_t *words, int kb_words, int run_gap,
                                            const ignis_trellis::LanePlan &plan, float (&acc)[S::kM][S::kTiles][2][4]) {
  uint64_t *full = reinterpret_cast<uint64_t *>(smem + S::kBarsOffset), *empty = full + S::kStages;
  const uint32_t released = s_smem(smem + S::kReleasedOffset) + 4 * (threadIdx.x >> 5);
  if (threadIdx.x == 0) {
#pragma unroll
    for (int s = 0; s < S::kStages; ++s) {
      s_bar_init(full + s, S::kThreads);
      s_bar_init(empty + s, S::kWarps);
    }
  }
  __syncthreads();  // the barriers made ready before any arrival
#pragma unroll
  for (int s = 0; s < S::kStages - 1; ++s) {
    if (s < kblocks) {
      q_stage<K2, S>(smem + s * S::kStageBytes, a, stride, scales, scale_stride, rows, mblocks, words + s * kb_words, run_gap, s);
      s_bar_arrive_copies(full + s);
    }
  }
  for (int kb = 0; kb < kblocks; ++kb) {
    const int s = kb % S::kStages;
    s_bar_wait(full + s, static_cast<uint32_t>(kb / S::kStages) & 1u);
    if constexpr (MB == 0) {
      q_mma<K2, S>(smem + s * S::kStageBytes, mblocks, plan, acc);
    } else {
      q_mma_pipelined<K2, S, MB>(smem + s * S::kStageBytes, plan, acc);
    }
    // The header's release: the store waits for the folds, so for every read of the stage, the arrive
    // for the store.
    constexpr int kFolded = MB == 0 ? S::kM : MB;
    uint32_t landed = 0;
#pragma unroll
    for (int mi = 0; mi < kFolded; ++mi) {
#pragma unroll
      for (int n = 0; n < S::kTiles; ++n) landed ^= __float_as_uint(acc[mi][n][0][0]) ^ __float_as_uint(acc[mi][n][0][2]);
    }
    asm volatile("st.shared.b32 [%0], %1;\n" ::"r"(released), "r"(landed) : "memory");
    __syncwarp();
    if ((threadIdx.x & 31) == 0) s_bar_arrive(empty + s);
    const int next = kb + S::kStages - 1;
    if (next < kblocks) {
      const int r = next % S::kStages;  // k-block kb - 1's stage (none before k-block 0's first use of it)
      if (kb > 0) s_bar_wait(empty + r, static_cast<uint32_t>((kb - 1) / S::kStages) & 1u);
      q_stage<K2, S>(smem + r * S::kStageBytes, a, stride, scales, scale_stride, rows, mblocks, words + next * kb_words, run_gap, next);
      s_bar_arrive_copies(full + r);
    }
  }
  __syncthreads();  // every warp is done with the stages the epilogue's rows overlay
}

// q_loop_mbar with the decode a k-block ahead (GitHub #959 round 3, QGateUpA): the warp's tile of k-block
// kb + 1 decoded into a second set of fragments between k-block kb's MMAs (k32 step j's two calls beside
// m16 block j's MMAs), so the warp's integer pipes and its tensor pipe work at once, not in turn. Stage
// kb + 1 must have landed when k-block kb starts, so a stage is refilled (with k-block kb + 3) once every
// warp has released it after k-block kb, and k-block kb + 1 waits on copies issued a k-block before. The
// same products, sums and folds in the same order as q_mma: the same bits.
template <int K2, class S>
__device__ __forceinline__ void q_loop_ahead(unsigned char *smem, int kblocks, const int8_t *a, int stride, const float *scales,
                                             int scale_stride, int rows, int mblocks, const uint32_t *words, int kb_words, int run_gap,
                                             const ignis_trellis::LanePlan &plan, float (&acc)[S::kM][S::kTiles][2][4]) {
  constexpr int tile_words = ignis_trellis::tile_words(K2);
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int slot = threadIdx.x >> 5;  // the warp's one tile
  uint64_t *full = reinterpret_cast<uint64_t *>(smem + S::kBarsOffset), *empty = full + S::kStages;
  if (threadIdx.x == 0) {
#pragma unroll
    for (int s = 0; s < S::kStages; ++s) {
      s_bar_init(full + s, S::kThreads);
      s_bar_init(empty + s, S::kWarps);
    }
  }
  __syncthreads();  // the barriers made ready before any arrival
#pragma unroll
  for (int s = 0; s < S::kStages; ++s) {
    if (s < kblocks) {
      q_stage<K2, S>(smem + s * S::kStageBytes, a, stride, scales, scale_stride, rows, mblocks, words + s * kb_words, run_gap, s);
      s_bar_arrive_copies(full + s);
    }
  }
  // k32 step ks's two calls of stage `stage`'s tile into f[ks]
  const auto decode = [&](const unsigned char *stage, int ks, uint32_t (&f)[4][2][2]) {
    const uint32_t *b = reinterpret_cast<const uint32_t *>(stage + S::kAStageBytes);
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      const uint32_t *t = b + ((2 * ks + kh) * S::kColTiles + slot) * tile_words;
      decode_u8<K2>(t[plan.w0], t[plan.w1], plan, f[ks][0][kh], f[ks][1][kh]);
    }
  };
  uint32_t cur[4][2][2], nxt[4][2][2];  // [k32 step][n8 half][k half]
  s_bar_wait(full, 0u);
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) decode(smem, ks, cur);
  for (int kb = 0; kb < kblocks; ++kb) {
    const int s = kb % S::kStages;
    const unsigned char *stage = smem + s * S::kStageBytes;
    const bool more = kb + 1 < kblocks;
    const unsigned char *next = smem + ((kb + 1) % S::kStages) * S::kStageBytes;
    if (more) s_bar_wait(full + (kb + 1) % S::kStages, static_cast<uint32_t>((kb + 1) / S::kStages) & 1u);
    const float *sc = reinterpret_cast<const float *>(stage + S::kAStageBytes + S::kBStageBytes);
#pragma unroll
    for (int mi = 0; mi < S::kM; ++mi) {
      if (mi < 4 && more) decode(next, mi, nxt);
      if (mi < mblocks) {
        int sums[2][4] = {};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          uint32_t af[4];
          ldmatrix_x4(af, stage + q_offset(mi * 16 + (lane & 15), 2 * ks + (lane >> 4)));
          mma_s8u8(sums[0], af, cur[ks][0][0], cur[ks][0][1]);
          mma_s8u8(sums[1], af, cur[ks][1][0], cur[ks][1][1]);
        }
        const float s0 = sc[mi * 16 + g], s1 = sc[mi * 16 + g + 8];
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          acc[mi][0][hf][0] = fmaf(s0, static_cast<float>(sums[hf][0]), acc[mi][0][hf][0]);
          acc[mi][0][hf][1] = fmaf(s0, static_cast<float>(sums[hf][1]), acc[mi][0][hf][1]);
          acc[mi][0][hf][2] = fmaf(s1, static_cast<float>(sums[hf][2]), acc[mi][0][hf][2]);
          acc[mi][0][hf][3] = fmaf(s1, static_cast<float>(sums[hf][3]), acc[mi][0][hf][3]);
        }
      }
    }
    __syncwarp();
    if (lane == 0) s_bar_arrive(empty + s);
    if (kb + S::kStages < kblocks) {
      s_bar_wait(empty + s, static_cast<uint32_t>(kb / S::kStages) & 1u);
      q_stage<K2, S>(smem + s * S::kStageBytes, a, stride, scales, scale_stride, rows, mblocks, words + (kb + S::kStages) * kb_words,
                     run_gap, kb + S::kStages);
      s_bar_arrive_copies(full + s);
    }
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        cur[ks][hf][0] = nxt[ks][hf][0];
        cur[ks][hf][1] = nxt[ks][hf][1];
      }
    }
  }
  __syncthreads();  // every warp is done with the stages the epilogue's rows overlay
}

// The tile's k-blocks in order, each staged S::kStages - 1 k-blocks ahead of its multiply; the caller's
// own copies issued before it ride in k-block 0's group. Where a stage the loop frees has no k-block left
// to take (the first time), `tail(stage)` may issue copies into it (GitHub #959 round 3: down's rows'
// router ids on QDown, which has no slot for them), landed and published with the loop's end. MB 0: the
// item's m16 block count `mblocks` (4 or more) read at run time, q_mma; else MB, q_mma_pipelined.
template <int K2, class S, int MB, class Tail>
__device__ __forceinline__ void q_loop(unsigned char *smem, int kblocks, const int8_t *a, int stride, const float *scales,
                                       int scale_stride, int rows, int mblocks, const uint32_t *words, int kb_words, int run_gap,
                                       float (&acc)[S::kM][S::kTiles][2][4], Tail &&tail) {
  const ignis_trellis::LanePlan plan = ignis_trellis::lane_plan(K2, threadIdx.x & 31);
  if constexpr (S::kAhead) {
    q_loop_ahead<K2, S>(smem, kblocks, a, stride, scales, scale_stride, rows, mblocks, words, kb_words, run_gap, plan, acc);
  } else if constexpr (S::kMbar) {
    q_loop_mbar<K2, S, MB>(smem, kblocks, a, stride, scales, scale_stride, rows, mblocks, words, kb_words, run_gap, plan, acc);
  } else {
#pragma unroll
    for (int s = 0; s < S::kStages - 1; ++s) {
      if (s < kblocks) {
        q_stage<K2, S>(smem + s * S::kStageBytes, a, stride, scales, scale_stride, rows, mblocks, words + s * kb_words, run_gap, s);
      }
      cp_async_commit();
    }
    for (int kb = 0; kb < kblocks; ++kb) {
      // k-block kb has landed, and every warp is done with the stage refilled below (kb - 1's).
      cp_async_wait<S::kStages - 2>();
      __syncthreads();
      const int next = kb + S::kStages - 1;
      unsigned char *refill = smem + (next % S::kStages) * S::kStageBytes;
      if (next < kblocks) {
        q_stage<K2, S>(refill, a, stride, scales, scale_stride, rows, mblocks, words + next * kb_words, run_gap, next);
      } else if (next == kblocks) {
        tail(refill);
      }
      cp_async_commit();
      if constexpr (MB == 0) {
        q_mma<K2, S>(smem + (kb % S::kStages) * S::kStageBytes, mblocks, plan, acc);
      } else {
        q_mma_pipelined<K2, S, MB>(smem + (kb % S::kStages) * S::kStageBytes, plan, acc);
      }
    }
    cp_async_wait<0>();
    __syncthreads();  // every warp is done with the stages the epilogue's rows overlay; the tail's copies landed
  }
}

// The rows' input `a` (row stride `stride`) and scales (row stride `scale_stride`), the weight tiles of
// the shape's runs of 8 column tiles (starting at columns rs0 and, a second run, rs1 of `tiles_n`); the
// loop of the item's m16 block count.
template <int K2, class S, class Tail>
__device__ __forceinline__ void q_main_loop(unsigned char *smem, int kblocks, const int8_t *a, int stride, const float *scales,
                                            int scale_stride, int rows, const uint32_t *trellis, int tiles_n, int rs0, int rs1,
                                            float (&acc)[S::kM][S::kTiles][2][4], Tail &&tail) {
  constexpr int tile = ignis_trellis::tile_words(K2);
  const int mblocks = (rows + 15) / 16;
  const int warp = threadIdx.x >> 5;
  const uint32_t *words = trellis + (static_cast<size_t>(warp & 7) * tiles_n + ((warp >> 3) != 0 ? rs1 : rs0)) * tile;
  const int kb_words = 8 * tiles_n * tile, run_gap = (rs1 - rs0) * tile;
  if constexpr (S::kAhead) {  // one loop for every m16 block count
    q_loop<K2, S, 0>(smem, kblocks, a, stride, scales, scale_stride, rows, mblocks, words, kb_words, run_gap, acc, tail);
  } else {
    switch (mblocks) {
    case 1: q_loop<K2, S, 1>(smem, kblocks, a, stride, scales, scale_stride, rows, mblocks, words, kb_words, run_gap, acc, tail); break;
    case 2: q_loop<K2, S, 2>(smem, kblocks, a, stride, scales, scale_stride, rows, mblocks, words, kb_words, run_gap, acc, tail); break;
    case 3: q_loop<K2, S, 3>(smem, kblocks, a, stride, scales, scale_stride, rows, mblocks, words, kb_words, run_gap, acc, tail); break;
    default: q_loop<K2, S, 0>(smem, kblocks, a, stride, scales, scale_stride, rows, mblocks, words, kb_words, run_gap, acc, tail); break;
    }
  }
}

// store_cols for the rows y0 .. y0 + kQYRows - 1, into y from its first row on.
template <class S>
__device__ __forceinline__ void q_store(float (*y)[S::kYStride], const float *term, int mblocks, int y0,
                                        const float (&acc)[S::kM][S::kTiles][2][4]) {
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int c = lane & 3;
  const int slot0 = S::kTiles * (threadIdx.x >> 5);
  const float c4 = 4.0f * codebook_c(), d = codebook_d();
#pragma unroll
  for (int mi = 0; mi < S::kM; ++mi) {
    if (mi >= mblocks) break;
    if (mi * 16 < y0 || mi * 16 >= y0 + kQYRows) continue;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int r = mi * 16 + g + hh * 8;
      const float tm = d * term[r];
#pragma unroll
      for (int n = 0; n < S::kTiles; ++n) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int col = (slot0 + n) * 16 + hf * 8 + 2 * c;
          *reinterpret_cast<float2 *>(&y[r - y0][col]) =
              make_float2(fmaf(c4, acc[mi][n][hf][2 * hh], tm), fmaf(c4, acc[mi][n][hf][2 * hh + 1], tm));
        }
      }
    }
  }
}

// The gate/up epilogue of a CTA's rows (its accumulators `acc`, the rows' d-term sums in `term`),
// rotated back, svh and SwiGLU, then down's input block b: windows of kQYRows rows over the stages,
// `sync` the barrier of the warps that hold the accumulators (the CTA's, or the consumers' of the
// split kernels).
template <class S, typename Sync>
__device__ __forceinline__ void q_gate_up_epilogue(unsigned char *smem, const Params &p, int rows, uint32_t first_row, int b,
                                                   const __half *svh, const __half *suh_down, const float *term,
                                                   const float (&acc)[S::kM][S::kTiles][2][4], Sync &&sync) {
  static_assert(S::kCols == 256, "a block's 128 gate and 128 up columns");
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int mblocks = (rows + 15) / 16;
  float(*y)[S::kYStride] = reinterpret_cast<float(*)[S::kYStride]>(smem);
  // A lane's gate and up svh and down's suh, read once a CTA (GitHub #959), not once a row.
  float gate_v[4], up_v[4], down_u[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int j = 128 * b + 4 * lane + q;
    gate_v[q] = __half2float(svh[j]);
    up_v[q] = __half2float(svh[kInter + j]);
    down_u[q] = __half2float(suh_down[j]);
  }
  for (int y0 = 0; y0 < rows; y0 += kQYRows) {
    if (y0 > 0) sync();  // the window before is read
    q_store<S>(y, term, mblocks, y0, acc);
    sync();
    for (int r = y0 + warp; r < min(rows, y0 + kQYRows); r += S::kWarps) {
      const float4 g4 = *reinterpret_cast<const float4 *>(&y[r - y0][4 * lane]);
      const float4 u4 = *reinterpret_cast<const float4 *>(&y[r - y0][128 + 4 * lane]);
      float gv[4] = {g4.x, g4.y, g4.z, g4.w};
      float uv[4] = {u4.x, u4.y, u4.z, u4.w};
      warp_hadamard128(gv);
      warp_hadamard128(uv);
      float v[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) v[q] = silu(gv[q] * gate_v[q]) * (uv[q] * up_v[q]) * down_u[q];
      warp_hadamard128(v);
      const size_t row = first_row + r;
      int sum_q = 0;
      const float s = quantize_block(v, p.h8 + row * kInter + 128 * b, sum_q);
      if (lane == 0) {
        p.h_scale[row * kGateUpBlocks + b] = s;
        p.h_term[row * kGateUpBlocks + b] = s * static_cast<float>(sum_q);
      }
    }
  }
}

// Down's rows, below the tile's rows a thread a row, after the main loop (GitHub #959): the row's d-term
// sum (its gate/up blocks' terms in order) into `term`, its token and routing weight past the epilogue's
// window, the router id from `ids` (a copy in shared memory, or the global sorted rows): row t's id read
// before its term is written, by the same thread, wherever the two are.
template <class S>
__device__ __forceinline__ void q_down_rows(unsigned char *smem, const Params &p, const int32_t *ids, int rows, uint32_t first_row,
                                            float *term) {
  static_assert(kGateUpBlocks == 4, "a row's gate/up block terms are one float4");
  const int t = static_cast<int>(threadIdx.x);
  if (t < S::kRows) {
    float tm = 0.0f, w = 0.0f;
    int token = 0;
    if (t < rows) {
      const float4 h = *reinterpret_cast<const float4 *>(p.h_term + static_cast<size_t>(first_row + t) * kGateUpBlocks);
      const int a = ids[t];
      w = p.weights[a];
      token = a / kTopK;
      tm += h.x;
      tm += h.y;
      tm += h.z;
      tm += h.w;
    }
    __syncwarp();  // the id's read is ordered before the term's write, whatever the pointers' types
    term[t] = tm;
    reinterpret_cast<int32_t *>(smem + S::kTokOffset)[t] = token;
    reinterpret_cast<float *>(smem + S::kWeightOffset)[t] = w;
  }
}

// The down epilogue of a CTA's rows: rotated back, svh and the routing weight, added into the
// fixed-point accumulator's slice cb of the tile's columns; `sync` as above. The rows' terms, tokens and
// weights are q_down_rows', written just before by other threads: published by the barrier first. A
// warp takes two rows at once (GitHub #959 round 3): both rows' rotations, then their atomic adds
// interleaved, so the second row's adds are in flight while the first's wait on their conversions;
// exact integer sums, in any order.
template <class S, typename Sync>
__device__ __forceinline__ void q_down_epilogue(unsigned char *smem, const Params &p, int rows, int cb, const __half *svh,
                                                const float *term, const float (&acc)[S::kM][S::kTiles][2][4], Sync &&sync) {
  constexpr int kHalves = S::kCols / 128;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int mblocks = (rows + 15) / 16;
  float(*y)[S::kYStride] = reinterpret_cast<float(*)[S::kYStride]>(smem);
  const int32_t *tokens = reinterpret_cast<const int32_t *>(smem + S::kTokOffset);
  const float *weights = reinterpret_cast<const float *>(smem + S::kWeightOffset);
  float sv[kHalves][4];  // a lane's svh, read once a CTA (GitHub #959)
#pragma unroll
  for (int half = 0; half < kHalves; ++half) {
#pragma unroll
    for (int q = 0; q < 4; ++q) sv[half][q] = __half2float(svh[S::kCols * cb + 128 * half + 4 * lane + q]);
  }
  sync();  // q_down_rows' terms, read by q_store's threads, and its tokens and weights
  for (int y0 = 0; y0 < rows; y0 += kQYRows) {
    if (y0 > 0) sync();  // the window before is read
    q_store<S>(y, term, mblocks, y0, acc);
    sync();
    const int end = min(rows, y0 + kQYRows);
    for (int r = y0 + warp; r < end; r += 2 * S::kWarps) {
      const int r1 = r + S::kWarps < end ? r + S::kWarps : r;  // the second row, or the first again (no adds)
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        if (k == 1 && r1 == r) break;
        float *yr = &y[(k == 0 ? r : r1) - y0][0];
        const float w = weights[k == 0 ? r : r1];
#pragma unroll
        for (int half = 0; half < kHalves; ++half) {
          const float4 v4 = *reinterpret_cast<const float4 *>(yr + 128 * half + 4 * lane);
          float v[4] = {v4.x, v4.y, v4.z, v4.w};
          warp_hadamard128(v);
#pragma unroll
          for (int q = 0; q < 4; ++q) v[q] = w * (v[q] * sv[half][q]);
          *reinterpret_cast<float4 *>(yr + 128 * half + 4 * lane) = make_float4(v[0], v[1], v[2], v[3]);
        }
      }
      __syncwarp();
      long long *dst0 = p.acc + static_cast<size_t>(tokens[r]) * kHidden + S::kCols * cb;
      long long *dst1 = p.acc + static_cast<size_t>(tokens[r1]) * kHidden + S::kCols * cb;
      const float *y0r = &y[r - y0][0], *y1r = &y[r1 - y0][0];
#pragma unroll
      for (int i = 0; i < S::kCols / 32; ++i) {
        add_fixed(dst0 + 32 * i + lane, y0r[32 * i + lane]);
        if (r1 != r) add_fixed(dst1 + 32 * i + lane, y1r[32 * i + lane]);
      }
    }
  }
}

// The rows' d-term sums of a gate/up tile (its prepared input's), written by the threads below
// kTileRows (the split kernels').
__device__ __forceinline__ void q_gate_up_terms(float *term, const Params &p, int rows, uint32_t first_row) {
  if (threadIdx.x < kTileRows) {
    term[threadIdx.x] = static_cast<int>(threadIdx.x) < rows ? p.a8_term[first_row + threadIdx.x] : 0.0f;
  }
}
// A 4-byte value a row, src[t] into shared dst[t] (zero past `rows`), a thread below the tile's rows a
// row: issued before the main loop, it rides in k-block 0's copies (GitHub #959) instead of stalling the
// tile's start on a load.
template <class S>
__device__ __forceinline__ void q_copy_rows(void *dst, const void *src, int rows) {
  const int t = static_cast<int>(threadIdx.x);
  if (t < S::kRows) cp_async4(q_smem(dst) + 4 * t, static_cast<const uint32_t *>(src) + (t < rows ? t : 0), t < rows ? 4 : 0);
}

// Gate/up's tile of `rows` rows of expert e from row r0, output block b (128 gate and 128 up columns).
template <int K2, class S>
__device__ void q_gate_up_tile(unsigned char *smem, const Params &p, int e, int r0, int rows, int b, const ignis_moe_slot &slot,
                               const ignis_moe_slot &down) {
  static_assert(S::kTermSlot, "the rows' d-term sums in the tile's slot");
  const uint32_t first_row = p.offset[e] + r0;
  const RecordPlanes planes = record_planes(slot, kHidden, kGateUpOut, K2);
  float *term = reinterpret_cast<float *>(smem + S::kStagesBytes);
  q_copy_rows<S>(term, p.a8_term + first_row, rows);
  float acc[S::kM][S::kTiles][2][4] = {};
  q_main_loop<K2, S>(smem, kABlocks, p.a8 + static_cast<size_t>(first_row) * kHidden, kHidden,
                     p.a8_scale + static_cast<size_t>(first_row) * kABlocks, kABlocks, rows, planes.trellis, kGateUpOut / 16, 8 * b,
                     kInter / 16 + 8 * b, acc, [](unsigned char *) {});
  q_gate_up_epilogue<S>(smem, p, rows, first_row, b, planes.svh, record_planes(down, kInter, kHidden, down.k2).suh, term, acc,
                        [] { __syncthreads(); });
}

// Down's tile of `rows` rows of expert e from row r0, output block cb (S::kCols columns).
template <int K2, class S>
__device__ void q_down_tile(unsigned char *smem, const Params &p, int e, int r0, int rows, int cb, const ignis_moe_slot &slot) {
  const uint32_t first_row = p.offset[e] + r0;
  const RecordPlanes planes = record_planes(slot, kInter, kHidden, K2);
  const int8_t *a = p.h8 + static_cast<size_t>(first_row) * kInter;
  const float *scales = p.h_scale + static_cast<size_t>(first_row) * kGateUpBlocks;
  constexpr int kRun = S::kCols / 16;  // trellis columns of an output block
  float acc[S::kM][S::kTiles][2][4] = {};
  float *term;
  if constexpr (S::kTermSlot) {
    // The rows' router ids in the term slot from the CTA's start, riding in k-block 0's copies (GitHub #959).
    unsigned char *slot_bytes = smem + S::kStagesBytes;
    q_copy_rows<S>(slot_bytes, p.sorted + first_row, rows);
    q_main_loop<K2, S>(smem, kGateUpBlocks, a, kInter, scales, kGateUpBlocks, rows, planes.trellis, kHidden / 16, kRun * cb,
                       kRun * cb + 8, acc, [](unsigned char *) {});
    term = reinterpret_cast<float *>(slot_bytes);
    q_down_rows<S>(smem, p, reinterpret_cast<const int32_t *>(slot_bytes), rows, first_row, term);
  } else {
    // No slot (GitHub #959 round 3): the ids copied into the stage the last k-block's refill leaves free,
    // at its scales, which the epilogue's window and rows stop short of; the terms past the rows' weights.
    constexpr size_t kIds = (kGateUpBlocks % S::kStages) * S::kStageBytes + S::kAStageBytes + S::kBStageBytes;
    static_assert(kGateUpBlocks >= S::kStages - 1 && S::kRowsEnd + sizeof(float) * S::kRows <= kIds,
                  "the ids in the stage the loop frees, past the epilogue's rows");
    const int32_t *sorted = p.sorted + first_row;
    q_main_loop<K2, S>(smem, kGateUpBlocks, a, kInter, scales, kGateUpBlocks, rows, planes.trellis, kHidden / 16, kRun * cb,
                       kRun * cb + 8, acc,
                       [&](unsigned char *free) { q_copy_rows<S>(free + S::kAStageBytes + S::kBStageBytes, sorted, rows); });
    term = reinterpret_cast<float *>(smem + S::kRowsEnd);
    q_down_rows<S>(smem, p, reinterpret_cast<const int32_t *>(smem + kIds), rows, first_row, term);
  }
  q_down_epilogue<S>(smem, p, rows, cb, planes.svh, term, acc, [] { __syncthreads(); });
}

// The item of a gate/up CTA (grid (output block, item)): an item's output blocks are neighbours, its
// prepared input read while it is in L2; the last items first (GitHub #959), whose rows the prepare
// wrote last, the ones L2 still holds when the call is wider than it.
__device__ __forceinline__ uint32_t q_gate_up_item(uint32_t count) { return count - 1 - blockIdx.y; }
// The item of a down CTA (grid (item, output block)): the CTAs in flight share an output block, so the
// accumulator's atomics stay on its slice of every token row (256 columns, or QDown's 128), which L2
// holds where the whole accumulator passes it (8,192 tokens: 134 MB, a 256-column slice 17 MB); every
// other output block walks the items backwards (GitHub #959), so its first items' inputs are the ones
// the block before read last (the first block's, the ones gate/up wrote last).
__device__ __forceinline__ uint32_t q_down_item(uint32_t count) { return (blockIdx.y & 1) ? count - 1 - blockIdx.x : blockIdx.x; }

// Gate/up on the 64-row tile: grid (output block, item); over 128-row items (GitHub #959 round 3, the
// plan's Down128 tiles) grid (output block, item half), half h an item's rows 64 h .. 64 h + 63, none past
// its expert's last row.
__global__ void __launch_bounds__(Q64::kThreads, 2) prefill_w8a8_gate_up_kernel(Params p) {
  const uint32_t count = *p.item_count;
  const bool halves = p.item_rows != kTileRows;
  const uint32_t at = halves ? blockIdx.y >> 1 : blockIdx.y;
  if (at >= count) return;
  const int2 item = p.items[count - 1 - at];
  const int r0 = item.y + (halves ? kTileRows * static_cast<int>(blockIdx.y & 1) : 0);
  const int rows = item_rows(p, item.x, r0);
  if (rows <= 0) return;
  extern __shared__ __align__(16) unsigned char smem[];
  const ignis_moe_slot slot = load_slot(p.slots, item.x, IGNIS_MOE_PROJ_GATE_UP);
  const ignis_moe_slot down = load_slot(p.slots, item.x, IGNIS_MOE_PROJ_DOWN);
  dispatch_k2(slot.k2, [&](auto k2) { q_gate_up_tile<decltype(k2)::value, Q64>(smem, p, item.x, r0, rows, blockIdx.x, slot, down); });
}

// Gate/up on the 128-row tile (GitHub #959 round 3): grid (output block, 128-row item); S QGateUpM (its
// stages handed over by mbarriers), QGateUpA (the same, each warp decoding a k-block ahead) or QGateUp (a
// CTA barrier a k-block).
template <class S>
__global__ void __launch_bounds__(S::kThreads, 1) prefill_w8a8_gate_up128_kernel(Params p) {
  const uint32_t count = *p.item_count;
  if (blockIdx.y >= count) return;
  extern __shared__ __align__(16) unsigned char smem[];
  const int2 item = p.items[q_gate_up_item(count)];
  const int rows = item_rows(p, item.x, item.y, S::kRows);
  const ignis_moe_slot slot = load_slot(p.slots, item.x, IGNIS_MOE_PROJ_GATE_UP);
  const ignis_moe_slot down = load_slot(p.slots, item.x, IGNIS_MOE_PROJ_DOWN);
  dispatch_k2(slot.k2, [&](auto k2) { q_gate_up_tile<decltype(k2)::value, S>(smem, p, item.x, item.y, rows, blockIdx.x, slot, down); });
}

__global__ void __launch_bounds__(Q64::kThreads, 2) prefill_w8a8_down_kernel(Params p) {
  const uint32_t count = *p.item_count;
  if (blockIdx.x >= count) return;
  extern __shared__ __align__(16) unsigned char smem[];
  const int2 item = p.items[q_down_item(count)];
  const int rows = item_rows(p, item.x, item.y);
  const ignis_moe_slot slot = load_slot(p.slots, item.x, IGNIS_MOE_PROJ_DOWN);
  dispatch_k2(slot.k2, [&](auto k2) { q_down_tile<decltype(k2)::value, Q64>(smem, p, item.x, item.y, rows, blockIdx.y, slot); });
}

// Down on the 128 x 128 tile (GitHub #959 round 3): grid (128-row item, 128-column output block). In token
// waves (round 4) the grid's CTAs in launch order take wave 0's items for every output block, then wave
// 1's, and so on: a wave's rows' input read from DRAM once and its accumulator slice kept in L2 through its
// passes, each pass over the wave's items as q_down_item walks them.
__global__ void __launch_bounds__(QDown::kThreads, 2) prefill_w8a8_down128_kernel(Params p) {
  extern __shared__ __align__(16) unsigned char smem[];
  if (p.down_waves > 1) {
    constexpr uint32_t kBlocks = kHidden / QDown::kCols;
    const uint32_t at = blockIdx.y * gridDim.x + blockIdx.x;
    if (at >= kBlocks * p.wave_start[p.down_waves]) return;
    int w = 0;
    while (w + 1 < p.down_waves && kBlocks * p.wave_start[w + 1] <= at) ++w;
    const uint32_t first = p.wave_start[w], n = p.wave_start[w + 1] - first, local = at - kBlocks * first;
    const uint32_t cb = local / n, j = local % n;
    const int4 item = p.wave_items[first + ((cb & 1) ? n - 1 - j : j)];
    const ignis_moe_slot slot = load_slot(p.slots, item.x, IGNIS_MOE_PROJ_DOWN);
    dispatch_k2(slot.k2, [&](auto k2) {
      q_down_tile<decltype(k2)::value, QDown>(smem, p, item.x, item.y, item.z, static_cast<int>(cb), slot);
    });
    return;
  }
  const uint32_t count = *p.item_count;
  if (blockIdx.x >= count) return;
  const int2 item = p.items[q_down_item(count)];
  const int rows = item_rows(p, item.x, item.y, QDown::kRows);
  const ignis_moe_slot slot = load_slot(p.slots, item.x, IGNIS_MOE_PROJ_DOWN);
  dispatch_k2(slot.k2, [&](auto k2) { q_down_tile<decltype(k2)::value, QDown>(smem, p, item.x, item.y, rows, blockIdx.y, slot); });
}

// ---- gate/up's 128-row tile with its warps split (GitHub #959 round 4) ------------------------------
//
// QGateUpM's tile, grid and arithmetic, its warps in two roles:
//   consumers  16 warps, warp w the accumulators of column tile w over the item's eight m16 blocks, as
//              QGateUpM's: each k-block's rows' input (codes and scales) staged by cp.async into one of
//              three stages handed over by mbarriers (q_loop_mbar's), then the tile's eight B fragments
//              from the warp's slot (a fed warp), or decoded by the warp from its tile's words, staged with
//              the input (Fed 8: warps 0-3 and 8-11), and every m16 block's s32 sums folded as q_mma folds.
//   producers  4 warps, producer q the fed consumers on its SM sub-partition (warps q + 4 i, of which
//              Fed 8 feeds q + 4 and q + 12): per k-block, each one's tile's words staged by cp.async a few
//              tiles ahead into the producer's own ring, decoded once (decode_u8, as q_mma does) and stored
//              into that consumer's slot.
// A slot is handed over by two mbarriers, FULL (the producer's lanes arrive once they wrote it) and EMPTY
// (the consumer's lanes arrive once its fragments are in registers), one producer warp and one consumer
// warp each, whose uses alternate: a phase's parity names it (s_bar_wait). The epilogue is
// q_gate_up_epilogue on the consumers alone. The same products and folds in the same order: the same bits.
// 640 threads at 96 registers, one CTA an SM: 16 x 64 accumulators hold half the register file, and the
// producers take the registers a second CTA would.
template <int Fed>
struct QSplit128 {
  using S = QGateUpM;  // the consumers' tile
  static constexpr int kProducers = 4;
  static constexpr int kConsumers = S::kWarps;
  static constexpr int kThreads = 32 * (kConsumers + kProducers);
  static constexpr int kStages = 3;
  static constexpr int kSelfTiles = kConsumers - Fed;  // decoded by their own warps
  static constexpr size_t kWordsBytes = 8 * sizeof(uint32_t) * ignis_trellis::tile_words(8);  // a tile's k-block, widest K
  static constexpr size_t kScalesOffset = S::kAStageBytes;
  static constexpr size_t kSelfOffset = kScalesOffset + sizeof(float) * S::kRows;
  static constexpr size_t kStageBytes = kSelfOffset + kSelfTiles * kWordsBytes;  // codes, scales, the own tiles' words
  static constexpr size_t kTermOffset = kStages * kStageBytes;
  static constexpr size_t kSlotsOffset = kTermOffset + sizeof(float) * S::kRows;
  static constexpr size_t kSlotBytes = 8 * 32 * sizeof(uint2);  // a tile's 8 fragments, a lane's two registers each
  static constexpr int kWordSlots = Fed == kConsumers ? 4 : 2;  // a producer's staged tiles
  static constexpr size_t kWordsOffset = kSlotsOffset + Fed * kSlotBytes;
  static constexpr size_t kBarsOffset = kWordsOffset + kProducers * kWordSlots * kWordsBytes;  // stages' full, empty; slots' full, empty
  static constexpr size_t kSmemBytes = kBarsOffset + sizeof(uint64_t) * (2 * kStages + 2 * kConsumers);
  static constexpr __host__ __device__ bool fed(int warp) { return Fed == kConsumers || ((warp >> 2) & 1) != 0; }
  // A fed warp's slot, or a warp's own tile's words in a stage: the warp's rank among the fed, or the others.
  static constexpr __host__ __device__ int slot(int warp) { return Fed == kConsumers ? warp : (warp & 3) + 4 * (warp >> 3); }
  static_assert(Fed == kConsumers || Fed == kConsumers / 2, "every column tile fed, or warps 4-7 and 12-15's");
  static_assert(S::kTiles == 1 && S::kM == 8 && S::kYBytes <= kTermOffset && kStageBytes % 16 == 0 && kBarsOffset % 8 == 0,
                "one column tile a consumer, the epilogue's rows over the stages");
};
static_assert(QSplit128<16>::kSmemBytes == static_cast<size_t>(ignis::launch_plan::kExpertsGateUpSplitSmemBytes) &&
                  QSplit128<8>::kSmemBytes == static_cast<size_t>(ignis::launch_plan::kExpertsGateUpSplitSmemBytes) &&
                  QSplit128<16>::kThreads == ignis::launch_plan::kExpertsGateUpSplitThreads,
              "the split tile's shape, as its launch plan reads it (launch_plan.h)");

// The consumers' barrier (0 is __syncthreads'; the producers never wait on it).
__device__ __forceinline__ void split128_sync() { asm volatile("bar.sync 1, %0;\n" ::"n"(QGateUpM::kThreads) : "memory"); }

// Trellis column tile of the CTA's column tile t: the gate run's 8 from rs0, then the up run's from rs1.
__device__ __forceinline__ int split128_column(int t, int rs0, int rs1) { return t < 8 ? rs0 + t : rs1 + t - 8; }

// Stage k-block kb (consumer threads): q_stage's rows' input and scales; a warp that decodes its own tile,
// that tile's 8 k-tiles of words.
template <int K2, class Q>
__device__ __forceinline__ void split128_stage(unsigned char *stage, const int8_t *a, const float *scales, int rows, int mblocks,
                                               int kb, const uint32_t *trellis, int tiles_n, int col) {
  using S = typename Q::S;
  const uint32_t base = q_smem(stage);
  const int t = static_cast<int>(threadIdx.x), ch = t & 7;
  constexpr int kRowStep = S::kThreads / 8;
#pragma unroll
  for (int i = 0; i < S::kRows / kRowStep; ++i) {
    const int row = (t >> 3) + kRowStep * i;
    if (row < 16 * mblocks) {
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(base + q_offset(row, ch)),
                   "l"(a + (row < rows ? row : 0) * kHidden + kb * 128 + 16 * ch), "r"(row < rows ? 16 : 0));
    }
  }
  if (t < S::kRows) cp_async4(base + Q::kScalesOffset + 4 * t, scales + (t < rows ? t : 0) * kABlocks + kb, t < rows ? 4 : 0);
  const int warp = t >> 5, lane = t & 31;
  if (!Q::fed(warp)) {
    constexpr int words = ignis_trellis::tile_words(K2);
    constexpr int chunks = words / 4;  // 16-byte chunks of a k-tile
    uint32_t *dst = reinterpret_cast<uint32_t *>(stage + Q::kSelfOffset + Q::slot(warp) * Q::kWordsBytes);
    for (int c = lane; c < 8 * chunks; c += 32) {
      const int kt = c / chunks, q = c % chunks;
      cp_async16(dst + kt * words + 4 * q, trellis + (static_cast<size_t>(kb * 8 + kt) * tiles_n + col) * words + 4 * q);
    }
  }
}

// A producer warp: its fed consumers' tiles in order, each k-block's (consumer q + 4 j's, or Fed 8's
// q + 4 + 8 j's), each tile's words staged Q::kWordSlots - 1 tiles ahead.
template <int K2, class Q>
__device__ void split128_produce(unsigned char *smem, int kblocks, const uint32_t *trellis, int tiles_n, int rs0, int rs1) {
  constexpr int words = ignis_trellis::tile_words(K2);
  constexpr int chunks = words / 4;
  constexpr int per = (Q::kConsumers - Q::kSelfTiles) / Q::kProducers;  // its tiles a k-block
  const int lane = threadIdx.x & 31;
  const int q = (threadIdx.x >> 5) - Q::kConsumers;
  const ignis_trellis::LanePlan plan = ignis_trellis::lane_plan(K2, lane);
  uint32_t *own = reinterpret_cast<uint32_t *>(smem + Q::kWordsOffset + q * Q::kWordSlots * Q::kWordsBytes);
  uint64_t *bars = reinterpret_cast<uint64_t *>(smem + Q::kBarsOffset) + 2 * Q::kStages;
  const int total = per * kblocks;
  const auto consumer = [&](int j) { return per == 4 ? q + 4 * j : q + 4 + 8 * j; };
  const auto stage_words = [&](int i) {  // the i-th tile's 8 k-tiles into word slot i % kWordSlots
    if (i < total) {
      const int kb = i / per, col = split128_column(consumer(i % per), rs0, rs1);
      uint32_t *dst = own + (i % Q::kWordSlots) * (Q::kWordsBytes / sizeof(uint32_t));
      for (int c = lane; c < 8 * chunks; c += 32) {
        const int kt = c / chunks, r = c % chunks;
        cp_async16(dst + kt * words + 4 * r, trellis + (static_cast<size_t>(kb * 8 + kt) * tiles_n + col) * words + 4 * r);
      }
    }
    cp_async_commit();  // past the end an empty group, so the wait below counts the same
  };
  for (int i = 0; i < Q::kWordSlots - 1; ++i) stage_words(i);
  for (int i = 0; i < total; ++i) {
    cp_async_wait<Q::kWordSlots - 2>();  // tile i's words, this lane's chunks
    __syncwarp();                         // every lane's chunks; and tile i - 1's words read
    stage_words(i + Q::kWordSlots - 1);
    const uint32_t *src = own + (i % Q::kWordSlots) * (Q::kWordsBytes / sizeof(uint32_t));
    uint32_t h[4][2][2];  // [k32 step][n8 half][k half]
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        const uint32_t *tile = src + (2 * ks + kh) * words;
        decode_u8<K2>(tile[plan.w0], tile[plan.w1], plan, h[ks][0][kh], h[ks][1][kh]);
      }
    }
    const int kb = i / per, w = consumer(i % per);
    if (kb > 0) s_bar_wait(bars + Q::kConsumers + w, static_cast<uint32_t>(kb - 1) & 1u);  // the use before is in its registers
    uint2 *dst = reinterpret_cast<uint2 *>(smem + Q::kSlotsOffset + Q::slot(w) * Q::kSlotBytes) + lane;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) dst[(2 * ks + hf) * 32] = make_uint2(h[ks][hf][0], h[ks][hf][1]);
    }
    s_bar_arrive(bars + w);
  }
}

// A consumer warp's k-blocks: q_loop_mbar's stages, the tile's fragments from the warp's slot or decoded
// by the warp, the MMAs and folds of q_mma.
template <int K2, class Q>
__device__ void split128_consume(unsigned char *smem, int kblocks, const int8_t *a, const float *scales, int rows,
                                 const uint32_t *trellis, int tiles_n, int rs0, int rs1, float (&acc)[8][1][2][4]) {
  using S = typename Q::S;
  constexpr int words = ignis_trellis::tile_words(K2);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int g = lane >> 2;
  const int mblocks = (rows + 15) / 16;
  const bool fed = Q::fed(warp);
  const int col = split128_column(warp, rs0, rs1);
  uint64_t *full = reinterpret_cast<uint64_t *>(smem + Q::kBarsOffset), *empty = full + Q::kStages;
  uint64_t *slot_full = empty + Q::kStages + warp, *slot_empty = slot_full + Q::kConsumers;
  const uint2 *frag = reinterpret_cast<const uint2 *>(smem + Q::kSlotsOffset + Q::slot(warp) * Q::kSlotBytes) + lane;
  const ignis_trellis::LanePlan plan = ignis_trellis::lane_plan(K2, lane);
#pragma unroll
  for (int s = 0; s < Q::kStages - 1; ++s) {
    if (s < kblocks) {
      split128_stage<K2, Q>(smem + s * Q::kStageBytes, a, scales, rows, mblocks, s, trellis, tiles_n, col);
      s_bar_arrive_copies(full + s);
    }
  }
  for (int kb = 0; kb < kblocks; ++kb) {
    const int s = kb % Q::kStages;
    const unsigned char *stage = smem + s * Q::kStageBytes;
    s_bar_wait(full + s, static_cast<uint32_t>(kb / Q::kStages) & 1u);
    uint32_t bf[4][2][2];  // [k32 step][n8 half][k half]
    if (fed) {
      s_bar_wait(slot_full, static_cast<uint32_t>(kb) & 1u);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const uint2 v = frag[(2 * ks + hf) * 32];
          bf[ks][hf][0] = v.x;
          bf[ks][hf][1] = v.y;
        }
      }
      s_bar_arrive(slot_empty);
    } else {
      const uint32_t *own = reinterpret_cast<const uint32_t *>(stage + Q::kSelfOffset + Q::slot(warp) * Q::kWordsBytes);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
          const uint32_t *tile = own + (2 * ks + kh) * words;
          decode_u8<K2>(tile[plan.w0], tile[plan.w1], plan, bf[ks][0][kh], bf[ks][1][kh]);
        }
      }
    }
    const float *sc = reinterpret_cast<const float *>(stage + Q::kScalesOffset);
#pragma unroll
    for (int mi = 0; mi < S::kM; ++mi) {
      if (mi >= mblocks) break;
      int sums[2][4] = {};
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t af[4];
        ldmatrix_x4(af, stage + q_offset(mi * 16 + (lane & 15), 2 * ks + (lane >> 4)));
        mma_s8u8(sums[0], af, bf[ks][0][0], bf[ks][0][1]);
        mma_s8u8(sums[1], af, bf[ks][1][0], bf[ks][1][1]);
      }
      const float s0 = sc[mi * 16 + g], s1 = sc[mi * 16 + g + 8];
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        acc[mi][0][hf][0] = fmaf(s0, static_cast<float>(sums[hf][0]), acc[mi][0][hf][0]);
        acc[mi][0][hf][1] = fmaf(s0, static_cast<float>(sums[hf][1]), acc[mi][0][hf][1]);
        acc[mi][0][hf][2] = fmaf(s1, static_cast<float>(sums[hf][2]), acc[mi][0][hf][2]);
        acc[mi][0][hf][3] = fmaf(s1, static_cast<float>(sums[hf][3]), acc[mi][0][hf][3]);
      }
    }
    __syncwarp();
    if (lane == 0) s_bar_arrive(empty + s);
    const int next = kb + Q::kStages - 1;
    if (next < kblocks) {
      const int r = next % Q::kStages;  // k-block kb - 1's stage (none before k-block 0's first use of it)
      if (kb > 0) s_bar_wait(empty + r, static_cast<uint32_t>((kb - 1) / Q::kStages) & 1u);
      split128_stage<K2, Q>(smem + r * Q::kStageBytes, a, scales, rows, mblocks, next, trellis, tiles_n, col);
      s_bar_arrive_copies(full + r);
    }
  }
  split128_sync();  // every consumer is done with the stages the epilogue's rows overlay
}

// Gate/up's split tile of `rows` rows of expert e from row r0, output block b.
template <int K2, class Q>
__device__ void split128_gate_up_tile(unsigned char *smem, const Params &p, int e, int r0, int rows, int b, const ignis_moe_slot &slot,
                                      const ignis_moe_slot &down) {
  using S = typename Q::S;
  const uint32_t first_row = p.offset[e] + r0;
  const RecordPlanes planes = record_planes(slot, kHidden, kGateUpOut, K2);
  const int tiles_n = kGateUpOut / 16, rs0 = 8 * b, rs1 = kInter / 16 + 8 * b;
  if ((threadIdx.x >> 5) >= Q::kConsumers) {
    split128_produce<K2, Q>(smem, kABlocks, planes.trellis, tiles_n, rs0, rs1);
    return;
  }
  float *term = reinterpret_cast<float *>(smem + Q::kTermOffset);
  q_copy_rows<S>(term, p.a8_term + first_row, rows);  // rides in k-block 0's copies
  float acc[S::kM][S::kTiles][2][4] = {};
  split128_consume<K2, Q>(smem, kABlocks, p.a8 + static_cast<size_t>(first_row) * kHidden,
                          p.a8_scale + static_cast<size_t>(first_row) * kABlocks, rows, planes.trellis, tiles_n, rs0, rs1, acc);
  q_gate_up_epilogue<S>(smem, p, rows, first_row, b, planes.svh, record_planes(down, kInter, kHidden, down.k2).suh, term, acc,
                        [] { split128_sync(); });
}

// Grid (output block, 128-row item), as prefill_w8a8_gate_up128_kernel's.
template <int Fed>
__global__ void __launch_bounds__(QSplit128<Fed>::kThreads, 1) prefill_w8a8_gate_up_split128_kernel(Params p) {
  using Q = QSplit128<Fed>;
  const uint32_t count = *p.item_count;
  if (blockIdx.y >= count) return;
  extern __shared__ __align__(16) unsigned char smem[];
  const int2 item = p.items[q_gate_up_item(count)];
  const int rows = item_rows(p, item.x, item.y, Q::S::kRows);
  const ignis_moe_slot slot = load_slot(p.slots, item.x, IGNIS_MOE_PROJ_GATE_UP);
  const ignis_moe_slot down = load_slot(p.slots, item.x, IGNIS_MOE_PROJ_DOWN);
  if (threadIdx.x == 0) {
    uint64_t *bars = reinterpret_cast<uint64_t *>(smem + Q::kBarsOffset);
#pragma unroll
    for (int s = 0; s < Q::kStages; ++s) {
      s_bar_init(bars + s, Q::S::kThreads);      // full: a copy arrival a consumer thread
      s_bar_init(bars + Q::kStages + s, Q::kConsumers);  // empty: a consumer warp
    }
    for (int w = 0; w < 2 * Q::kConsumers; ++w) s_bar_init(bars + 2 * Q::kStages + w, 32);  // a slot's full, empty: a warp's lanes
  }
  __syncthreads();  // the barriers made ready before the roles split
  dispatch_k2(slot.k2, [&](auto k2) {
    split128_gate_up_tile<decltype(k2)::value, Q>(smem, p, item.x, item.y, rows, blockIdx.x, slot, down);
  });
}

// ---- the split kernels (IGNIS_MOE_PREFILL_W8A8_SPLIT, GitHub #959) ---------------------------------
//
// The same CTA tiles, grids and arithmetic, the warps split in two roles:
//   producers  kSProducers warps stage the trellis words of one (k-block, column tile) at a time by
//              cp.async kSWordSlots - 1 tiles ahead, decode them once each (decode_u8, as q_mma does)
//              and store the tile's eight B fragments (4 k32 steps x 2 n8 halves, a lane's two
//              registers each) into the slot of the consumer that owns the tile; producer p feeds the
//              consumers p, p + kSProducers, ...
//   consumers  kQWarps warps, each two column tiles over every m16 block as q_mma: per k-block the
//              rows' input staged by cp.async (the consumers' barrier, not the CTA's), then per tile
//              its fragments copied from its slot to registers and its MMAs, folded as q_mma folds.
// A slot is handed over by two mbarriers, FULL (its producer's 32 lanes arrive, its consumer waits on
// the use's phase) and EMPTY (the consumer's lanes arrive once its registers hold the fragments, the
// producer waits before the next use): one producer warp and one consumer warp, never the whole CTA;
// a slot's uses alternate between them, so a phase's parity names it. The consumer releases its slot
// before its MMAs, so the producer writes the next tile meanwhile. 8 + 2 warps at <= 102 registers
// keep two CTAs an SM. The epilogues are q_gate_up_epilogue and q_down_epilogue, on the consumers.
constexpr int kSProducers = 2;
constexpr int kSThreads = 32 * (kQWarps + kSProducers);                                  // 320
constexpr int kSConsumerThreads = 32 * kQWarps;
constexpr int kSWordSlots = 4;                                                          // a producer's staged tiles
constexpr size_t kSAStage = kQAStageBytes + sizeof(float) * kTileRows;                   // 8,448: codes, then scales
constexpr size_t kSSlotBytes = 8 * 32 * sizeof(uint2);                                  // 2,048: a tile's 8 fragments
constexpr size_t kSWordSlotBytes = 8 * sizeof(uint32_t) * ignis_trellis::tile_words(8);  // 1,024: 8 k-tiles, widest K
constexpr size_t kSSlotsOffset = 2 * kSAStage;                                          // a slot a consumer
constexpr size_t kSWordsOffset = kSSlotsOffset + kQWarps * kSSlotBytes;
constexpr size_t kSTermOffset = kSWordsOffset + kSProducers * kSWordSlots * kSWordSlotBytes;
constexpr size_t kSBarsOffset = kSTermOffset + sizeof(float) * kTileRows;               // FULL[consumer], EMPTY[consumer]
constexpr size_t kSSmemBytes = kSBarsOffset + 2 * kQWarps * sizeof(uint64_t);          // 41,856: two CTAs an SM
constexpr int kSBarConsumers = 1;  // the consumers' named barrier (0 is __syncthreads')
static_assert(kQYBytes <= kSTermOffset && kSAStage % 16 == 0 && kSBarsOffset % 8 == 0, "the epilogue's rows over the stages");
static_assert(kQWeightOffset + sizeof(float) * kTileRows <= kSTermOffset, "down's rows over the stages, past the window");
static_assert(kQWarps % kSProducers == 0 && kQTilesPerWarp == 2, "whole consumers a producer, two tiles a consumer");
static_assert(kSThreads == ignis::launch_plan::kExpertsSplitThreads &&
                  kSSmemBytes == static_cast<size_t>(ignis::launch_plan::kExpertsSplitSmemBytes),
              "the split kernels' shape, as their launch plan reads it (launch_plan.h)");

// Every consumer warp, as __syncthreads is for the whole CTA (the producers never wait on it).
__device__ __forceinline__ void consumers_sync() {
  asm volatile("bar.sync %0, %1;\n" ::"r"(kSBarConsumers), "r"(kSConsumerThreads) : "memory");
}

// The slots' mbarriers: 32 arrivals a phase (a warp's lanes, each releasing its own accesses); a waiter
// names the phase by its parity (s_bar_wait, above).
__device__ __forceinline__ uint64_t *s_full(unsigned char *smem, int w) { return reinterpret_cast<uint64_t *>(smem + kSBarsOffset) + w; }
__device__ __forceinline__ uint64_t *s_empty(unsigned char *smem, int w) { return s_full(smem, kQWarps + w); }
// The slots' barriers made ready, before the roles split (the CTA's barrier publishes them).
__device__ __forceinline__ void s_bars_init(unsigned char *smem) {
  if (threadIdx.x < 2 * kQWarps) {
    asm volatile("mbarrier.init.shared.b64 [%0], 32;\n" ::"r"(s_smem(reinterpret_cast<uint64_t *>(smem + kSBarsOffset) + threadIdx.x))
                 : "memory");
  }
  __syncthreads();
}

// Stage k-block kb's input (consumer threads): q_stage's rows (row stride `stride`; rows past `rows`
// zero, past the last m16 block untouched) and scales.
__device__ __forceinline__ void s_stage_a(unsigned char *stage, const int8_t *a, int stride, const float *scales, int scale_stride,
                                          int rows, int mblocks, int kb) {
  const uint32_t base = s_smem(stage);
  for (int i = threadIdx.x; i < mblocks * 16 * 8; i += kSConsumerThreads) {
    const int r = i >> 3, c = i & 7;
    const bool valid = r < rows;
    const int8_t *src = a + static_cast<size_t>(valid ? r : 0) * stride + kb * 128 + 16 * c;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(base + q_offset(r, c)), "l"(src), "r"(valid ? 16 : 0));
  }
  float *sc = reinterpret_cast<float *>(stage + kQAStageBytes);
  if (threadIdx.x < kTileRows) {
    sc[threadIdx.x] = static_cast<int>(threadIdx.x) < rows ? scales[static_cast<int>(threadIdx.x) * scale_stride + kb] : 0.0f;
  }
}

// A producer warp: per k-block, the column tiles of its consumers, each consumer's first tile then
// each one's second, so two uses of a slot are kQWarps / kSProducers tiles apart; CTA tile t (consumer
// t / 2) is trellis column rs0 + t (t < 8) or rs1 + t - 8, as q_stage's two runs.
template <int K2>
__device__ void s_produce(unsigned char *smem, int kblocks, const uint32_t *trellis, int tiles_n, int rs0, int rs1) {
  constexpr int words = ignis_trellis::tile_words(K2);
  constexpr int chunks = words / 4;                     // 16-byte chunks a tile
  constexpr int per = kQWarps / kSProducers;            // consumers a producer
  constexpr int per_kb = kQTilesPerWarp * per;          // its tiles a k-block
  const int lane = threadIdx.x & 31;
  const int p = (threadIdx.x >> 5) - kQWarps;
  const ignis_trellis::LanePlan plan = ignis_trellis::lane_plan(K2, lane);
  uint32_t *own = reinterpret_cast<uint32_t *>(smem + kSWordsOffset + p * kSWordSlots * kSWordSlotBytes);
  const int total = per_kb * kblocks;
  // The producer's i-th tile: k-block i / per_kb, its consumer w and that consumer's tile n.
  const auto at = [&](int i, int &kb, int &w, int &n) {
    kb = i / per_kb;
    const int j = i % per_kb;
    n = j / per;
    w = p + kSProducers * (j % per);
  };
  const auto stage_words = [&](int i) {  // the i-th tile's 8 k-tiles into word slot i % kSWordSlots
    if (i < total) {
      int kb, w, n;
      at(i, kb, w, n);
      const int t = kQTilesPerWarp * w + n;
      const int col = (t < 8 ? rs0 : rs1 - 8) + t;
      uint32_t *dst = own + (i % kSWordSlots) * (kSWordSlotBytes / sizeof(uint32_t));
      for (int c = lane; c < 8 * chunks; c += 32) {
        const int kt = c / chunks, q = c % chunks;
        cp_async16(dst + kt * words + 4 * q, trellis + (static_cast<size_t>(kb * 8 + kt) * tiles_n + col) * words + 4 * q);
      }
    }
    cp_async_commit();  // past the end an empty group, so the wait below counts the same
  };
  for (int i = 0; i < kSWordSlots - 1; ++i) stage_words(i);
  for (int i = 0; i < total; ++i) {
    cp_async_wait<kSWordSlots - 2>();  // tile i's words, this lane's chunks
    __syncwarp();                       // every lane's chunks; and tile i - 1's words read
    stage_words(i + kSWordSlots - 1);
    int kb, w, n;
    at(i, kb, w, n);
    const int use = kQTilesPerWarp * kb + n;
    if (use > 0) s_bar_wait(s_empty(smem, w), (use - 1) & 1);  // the use before is in the consumer's registers
    const uint32_t *src = own + (i % kSWordSlots) * (kSWordSlotBytes / sizeof(uint32_t));
    uint2 *dst = reinterpret_cast<uint2 *>(smem + kSSlotsOffset + w * kSSlotBytes) + lane;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t h[2][2];
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        const uint32_t *tile = src + (2 * ks + kh) * words;
        decode_u8<K2>(tile[plan.w0], tile[plan.w1], plan, h[0][kh], h[1][kh]);
      }
      dst[(2 * ks + 0) * 32] = make_uint2(h[0][0], h[0][1]);
      dst[(2 * ks + 1) * 32] = make_uint2(h[1][0], h[1][1]);
    }
    s_bar_arrive(s_full(smem, w));
  }
}

// A consumer warp's k-blocks in order: each k-block's input staged while the one before is multiplied,
// then per column tile (2 warp, 2 warp + 1) its fragments from the warp's slot and every m16 block's
// s32 sums folded into the fp32 accumulators times the row's s, as q_mma folds them.
__device__ void s_consume(unsigned char *smem, int kblocks, const int8_t *a, int stride, const float *scales, int scale_stride,
                          int rows, float (&acc)[4][kQTilesPerWarp][2][4]) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int g = lane >> 2;
  const int mblocks = (rows + 15) / 16;
  uint64_t *full = s_full(smem, warp), *empty = s_empty(smem, warp);
  const uint2 *frag = reinterpret_cast<const uint2 *>(smem + kSSlotsOffset + warp * kSSlotBytes) + lane;
  s_stage_a(smem, a, stride, scales, scale_stride, rows, mblocks, 0);
  cp_async_commit();
  for (int kb = 0; kb < kblocks; ++kb) {
    cp_async_wait<0>();
    consumers_sync();  // k-block kb's input landed for all; every consumer is done with the stage refilled below
    if (kb + 1 < kblocks) s_stage_a(smem + ((kb + 1) & 1) * kSAStage, a, stride, scales, scale_stride, rows, mblocks, kb + 1);
    cp_async_commit();
    const unsigned char *stage = smem + (kb & 1) * kSAStage;
    const float *sc = reinterpret_cast<const float *>(stage + kQAStageBytes);
#pragma unroll
    for (int n = 0; n < kQTilesPerWarp; ++n) {
      s_bar_wait(full, (kQTilesPerWarp * kb + n) & 1);
      uint32_t bf[4][2][2];  // [k32 step][n8 half][k half]
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const uint2 v = frag[(2 * ks + hf) * 32];
          bf[ks][hf][0] = v.x;
          bf[ks][hf][1] = v.y;
        }
      }
      s_bar_arrive(empty);
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (mi >= mblocks) break;
        int sums[2][4] = {};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          uint32_t af[4];
          ldmatrix_x4(af, stage + q_offset(mi * 16 + (lane & 15), 2 * ks + (lane >> 4)));
          mma_s8u8(sums[0], af, bf[ks][0][0], bf[ks][0][1]);
          mma_s8u8(sums[1], af, bf[ks][1][0], bf[ks][1][1]);
        }
        const float s0 = sc[mi * 16 + g], s1 = sc[mi * 16 + g + 8];
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          acc[mi][n][hf][0] = fmaf(s0, static_cast<float>(sums[hf][0]), acc[mi][n][hf][0]);
          acc[mi][n][hf][1] = fmaf(s0, static_cast<float>(sums[hf][1]), acc[mi][n][hf][1]);
          acc[mi][n][hf][2] = fmaf(s1, static_cast<float>(sums[hf][2]), acc[mi][n][hf][2]);
          acc[mi][n][hf][3] = fmaf(s1, static_cast<float>(sums[hf][3]), acc[mi][n][hf][3]);
        }
      }
    }
  }
  consumers_sync();  // every consumer is done with the stages the epilogue's rows overlay
}

template <int K2>
__device__ void s_gate_up_tile(unsigned char *smem, const Params &p, int e, int r0, int b, const ignis_moe_slot &slot,
                               const ignis_moe_slot &down) {
  const int rows = item_rows(p, e, r0);
  const uint32_t first_row = p.offset[e] + r0;
  const RecordPlanes planes = record_planes(slot, kHidden, kGateUpOut, K2);
  if ((threadIdx.x >> 5) >= kQWarps) {
    s_produce<K2>(smem, kABlocks, planes.trellis, kGateUpOut / 16, 8 * b, kInter / 16 + 8 * b);
    return;
  }
  float *term = reinterpret_cast<float *>(smem + kSTermOffset);
  q_gate_up_terms(term, p, rows, first_row);
  float acc[4][kQTilesPerWarp][2][4] = {};
  s_consume(smem, kABlocks, p.a8 + static_cast<size_t>(first_row) * kHidden, kHidden,
            p.a8_scale + static_cast<size_t>(first_row) * kABlocks, kABlocks, rows, acc);
  q_gate_up_epilogue<Q64>(smem, p, rows, first_row, b, planes.svh, record_planes(down, kInter, kHidden, down.k2).suh, term, acc,
                          [] { consumers_sync(); });
}

template <int K2>
__device__ void s_down_tile(unsigned char *smem, const Params &p, int e, int r0, int cb, const ignis_moe_slot &slot) {
  const int rows = item_rows(p, e, r0);
  const uint32_t first_row = p.offset[e] + r0;
  const RecordPlanes planes = record_planes(slot, kInter, kHidden, K2);
  if ((threadIdx.x >> 5) >= kQWarps) {
    s_produce<K2>(smem, kGateUpBlocks, planes.trellis, kHidden / 16, 16 * cb, 16 * cb + 8);
    return;
  }
  float *term = reinterpret_cast<float *>(smem + kSTermOffset);
  float acc[4][kQTilesPerWarp][2][4] = {};
  s_consume(smem, kGateUpBlocks, p.h8 + static_cast<size_t>(first_row) * kInter, kInter,
            p.h_scale + static_cast<size_t>(first_row) * kGateUpBlocks, kGateUpBlocks, rows, acc);
  q_down_rows<Q64>(smem, p, p.sorted + first_row, rows, first_row, term);
  q_down_epilogue<Q64>(smem, p, rows, cb, planes.svh, term, acc, [] { consumers_sync(); });
}

// The grids of the kernels above.
__global__ void __launch_bounds__(kSThreads, 2) prefill_w8a8_split_gate_up_kernel(Params p) {
  const uint32_t count = *p.item_count;
  if (blockIdx.y >= count) return;
  extern __shared__ __align__(16) unsigned char smem[];
  s_bars_init(smem);
  const int2 item = p.items[q_gate_up_item(count)];
  const ignis_moe_slot slot = load_slot(p.slots, item.x, IGNIS_MOE_PROJ_GATE_UP);
  const ignis_moe_slot down = load_slot(p.slots, item.x, IGNIS_MOE_PROJ_DOWN);
  dispatch_k2(slot.k2, [&](auto k2) { s_gate_up_tile<decltype(k2)::value>(smem, p, item.x, item.y, blockIdx.x, slot, down); });
}

__global__ void __launch_bounds__(kSThreads, 2) prefill_w8a8_split_down_kernel(Params p) {
  const uint32_t count = *p.item_count;
  if (blockIdx.x >= count) return;
  extern __shared__ __align__(16) unsigned char smem[];
  s_bars_init(smem);
  const int2 item = p.items[q_down_item(count)];
  const ignis_moe_slot slot = load_slot(p.slots, item.x, IGNIS_MOE_PROJ_DOWN);
  dispatch_k2(slot.k2, [&](auto k2) { s_down_tile<decltype(k2)::value>(smem, p, item.x, item.y, blockIdx.y, slot); });
}
#else
// ---- Flash-Next's set: the input rotated and quantized in the CTA, one CTA an SM ----------------

constexpr int kThreads = 512;
constexpr int kWarps = kThreads / 32;
constexpr int kTilesPerWarp = 16 / kWarps;  // 16-column trellis tiles of the CTA's 256 columns, a warp
constexpr int kA8Stride = 128 + 16;  // int8 per A row of one k-block, padded off the bank stride

// Shared memory, carved by hand: A (one k-block), two weight stages and a second A (down's
// double buffer), the epilogue's fp32 tile over the same bytes, then the rows' metadata.
constexpr size_t kABytes = sizeof(int8_t) * kTileRows * kA8Stride;      // 9,216
constexpr size_t kBBytes = sizeof(uint32_t) * 2 * kStageWordsMax;       // 32,768
constexpr int kYStride = 256 + 4;
constexpr size_t kYBytes = sizeof(float) * kTileRows * kYStride;        // 66,560
constexpr size_t kMetaOffset = (2 * kABytes + kBBytes > kYBytes ? 2 * kABytes + kBBytes : kYBytes);
constexpr size_t kSmemBytes = kMetaOffset + 5 * sizeof(float) * kTileRows;

struct Tile {
  int8_t (*a)[kA8Stride];
  int8_t (*a2)[kA8Stride];  // down's second A buffer
  uint32_t *b;
  float (*y)[kYStride];
  float *scale;  // the rows' s of the current k-block (down: of even k-blocks)
  float *scale2; // down: of odd k-blocks
  float *term;   // the rows' d-term sum, sum_b s_b sum q
  int *token;
  float *weight;
};

__device__ __forceinline__ Tile carve(unsigned char *smem) {
  Tile t;
  t.a = reinterpret_cast<int8_t(*)[kA8Stride]>(smem);
  t.b = reinterpret_cast<uint32_t *>(smem + kABytes);
  t.a2 = reinterpret_cast<int8_t(*)[kA8Stride]>(smem + kABytes + kBBytes);
  t.y = reinterpret_cast<float(*)[kYStride]>(smem);
  t.scale = reinterpret_cast<float *>(smem + kMetaOffset);
  t.scale2 = t.scale + kTileRows;
  t.term = t.scale2 + kTileRows;
  t.token = reinterpret_cast<int *>(t.term + kTileRows);
  t.weight = reinterpret_cast<float *>(t.token + kTileRows);
  return t;
}

// Stage the weight tiles of k-block `kb`: two runs of 8 consecutive tiles (columns run_start[r]),
// into stage slots kt * 16 + 8 r.
template <int K2>
__device__ __forceinline__ void stage_weights(uint32_t *stage, const uint32_t *trellis, int tiles_n, int kb,
                                              const int (&run_start)[2]) {
  constexpr int words = ignis_trellis::tile_words(K2);
  constexpr int chunks_per_run = 8 * words / 4;
  constexpr int total = 8 * 2 * chunks_per_run;
  for (int c = threadIdx.x; c < total; c += kThreads) {
    const int run = c / chunks_per_run;
    const int within = c % chunks_per_run;
    const int kt = run / 2;
    const int r = run % 2;
    const uint32_t *src = trellis + (static_cast<size_t>(kb * 8 + kt) * tiles_n + run_start[r]) * words + within * 4;
    uint32_t *dst = stage + (kt * 16 + 8 * r) * words + within * 4;
    cp_async16(dst, src);
  }
}

// One k-block for a warp: its tiles (stage slots slot0 ..) decoded once into B registers, then
// every m16 block's s32 sums folded into the fp32 accumulators times the row's s.
template <int K2>
__device__ __forceinline__ void mma_block(int8_t (*a)[kA8Stride], const float *scale, const uint32_t *stage, int slot0,
                                          int mblocks, const ignis_trellis::LanePlan &plan, float (&acc)[4][kTilesPerWarp][2][4]) {
  constexpr int words = ignis_trellis::tile_words(K2);
  const int lane = threadIdx.x & 31;
  uint32_t bf[4][kTilesPerWarp][2][2];  // [k32 step][tile][n8 half][k half]
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
    for (int n = 0; n < kTilesPerWarp; ++n) {
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        const uint32_t *tile = stage + ((2 * ks + kh) * 16 + slot0 + n) * words;
        decode_u8<K2>(tile[plan.w0], tile[plan.w1], plan, bf[ks][n][0][kh], bf[ks][n][1][kh]);
      }
    }
  }
  const int g = lane >> 2;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    if (mi >= mblocks) break;
    int sums[kTilesPerWarp][2][4] = {};
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t af[4];
      ldmatrix_x4(af, &a[mi * 16 + (lane & 15)][ks * 32 + (lane >> 4) * 16]);
#pragma unroll
      for (int n = 0; n < kTilesPerWarp; ++n) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) mma_s8u8(sums[n][hf], af, bf[ks][n][hf][0], bf[ks][n][hf][1]);
      }
    }
    const float s0 = scale[mi * 16 + g], s1 = scale[mi * 16 + g + 8];
#pragma unroll
    for (int n = 0; n < kTilesPerWarp; ++n) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        acc[mi][n][hf][0] = fmaf(s0, static_cast<float>(sums[n][hf][0]), acc[mi][n][hf][0]);
        acc[mi][n][hf][1] = fmaf(s0, static_cast<float>(sums[n][hf][1]), acc[mi][n][hf][1]);
        acc[mi][n][hf][2] = fmaf(s1, static_cast<float>(sums[n][hf][2]), acc[mi][n][hf][2]);
        acc[mi][n][hf][3] = fmaf(s1, static_cast<float>(sums[n][hf][3]), acc[mi][n][hf][3]);
      }
    }
  }
}

// The columns' values, 4c acc + d term, into t.y: row mi * 16 + ..., column (slot0 + n) * 16 + ...
__device__ __forceinline__ void store_cols(const Tile &t, int slot0, int mblocks, const float (&acc)[4][kTilesPerWarp][2][4]) {
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int c = lane & 3;
  const float c4 = 4.0f * codebook_c(), d = codebook_d();
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    if (mi >= mblocks) break;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int r = mi * 16 + g + hh * 8;
      const float term = d * t.term[r];
#pragma unroll
      for (int n = 0; n < kTilesPerWarp; ++n) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int col = (slot0 + n) * 16 + hf * 8 + 2 * c;
          t.y[r][col] = fmaf(c4, acc[mi][n][hf][2 * hh], term);
          t.y[r][col + 1] = fmaf(c4, acc[mi][n][hf][2 * hh + 1], term);
        }
      }
    }
  }
}

template <int K2>
__device__ void gate_up_tile(const Tile &t, const Params &p, int e, int r0, int b, const ignis_moe_slot &slot,
                             const ignis_moe_slot &down) {
  constexpr int words = ignis_trellis::tile_words(K2);
  constexpr int stage_words = 8 * 16 * words;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int rows = item_rows(p, e, r0);
  const int mblocks = (rows + 15) / 16;
  const uint32_t first_row = p.offset[e] + r0;
  const RecordPlanes planes = record_planes(slot, kHidden, kGateUpOut, K2);
  const __half *suh = planes.suh;
  const __half *svh = planes.svh;
  const __half *suh_down = record_planes(down, kInter, kHidden, down.k2).suh;

  if (threadIdx.x < kTileRows) {
    t.token[threadIdx.x] = threadIdx.x < rows ? p.sorted[first_row + threadIdx.x] / kTopK : 0;
  }
  __syncthreads();

  const int run_start[2] = {8 * b, kInter / 16 + 8 * b};
  stage_weights<K2>(t.b, planes.trellis, kGateUpOut / 16, 0, run_start);
  cp_async_commit();
  const ignis_trellis::LanePlan plan = ignis_trellis::lane_plan(K2, lane);
  float acc[4][kTilesPerWarp][2][4] = {};
  float term[kTileRows / (kThreads / 32)] = {};  // this warp's rows' d-term sums (lane 0's are used)
  constexpr int kBlocks = kHidden / 128;
  for (int kb = 0; kb < kBlocks; ++kb) {
    __syncthreads();
    if (kb + 1 < kBlocks) stage_weights<K2>(t.b + ((kb + 1) & 1) * stage_words, planes.trellis, kGateUpOut / 16, kb + 1, run_start);
    cp_async_commit();
    // Rows of this k-block: rotated, quantized, in MMA order.
#pragma unroll
    for (int i = 0; i < kTileRows / (kThreads / 32); ++i) {
      const int r = warp + i * (kThreads / 32);
      if (r >= rows) break;
      float v[4];
      rotate_words(*reinterpret_cast<const uint2 *>(p.x + static_cast<size_t>(t.token[r]) * kHidden + kb * 128 + 4 * lane),
                   *reinterpret_cast<const uint2 *>(suh + kb * 128 + 4 * lane), v);
      int sum_q = 0;
      const float s = quantize_block(v, &t.a[r][0], sum_q);
      if (lane == 0) t.scale[r] = s;
      term[i] = fmaf(s, static_cast<float>(sum_q), term[i]);
    }
    cp_async_wait<1>();
    __syncthreads();
    mma_block<K2>(t.a, t.scale, t.b + (kb & 1) * stage_words, kTilesPerWarp * warp, mblocks, plan, acc);
  }
  cp_async_wait<0>();
#pragma unroll
  for (int i = 0; i < kTileRows / (kThreads / 32); ++i) {
    const int r = warp + i * (kThreads / 32);
    if (r < kTileRows && lane == 0) t.term[r] = term[i];
  }
  __syncthreads();

  store_cols(t, kTilesPerWarp * warp, mblocks, acc);
  __syncthreads();
  for (int r = warp; r < rows; r += kThreads / 32) {
    float gv[4], uv[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      gv[q] = t.y[r][4 * lane + q];
      uv[q] = t.y[r][128 + 4 * lane + q];
    }
    warp_hadamard128(gv);
    warp_hadamard128(uv);
    float v[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int j = 128 * b + 4 * lane + q;
      v[q] = silu(gv[q] * __half2float(svh[j])) * (uv[q] * __half2float(svh[kInter + j])) * __half2float(suh_down[j]);
    }
    warp_hadamard128(v);
    const size_t row = first_row + r;
    int sum_q = 0;
    const float s = quantize_block(v, p.h8 + row * kInter + 128 * b, sum_q);
    if (lane == 0) {
      p.h_scale[row * kGateUpBlocks + b] = s;
      p.h_term[row * kGateUpBlocks + b] = s * static_cast<float>(sum_q);
    }
  }
}

template <int K2>
__device__ void down_tile(const Tile &t, const Params &p, int e, int r0, int cb, const ignis_moe_slot &slot) {
  constexpr int words = ignis_trellis::tile_words(K2);
  constexpr int stage_words = 8 * 16 * words;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int rows = item_rows(p, e, r0);
  const int mblocks = (rows + 15) / 16;
  const uint32_t first_row = p.offset[e] + r0;
  const RecordPlanes planes = record_planes(slot, kInter, kHidden, K2);
  const __half *svh = planes.svh;

  if (threadIdx.x < kTileRows) {
    const int a = threadIdx.x < rows ? p.sorted[first_row + threadIdx.x] : 0;
    t.token[threadIdx.x] = a / kTopK;
    t.weight[threadIdx.x] = threadIdx.x < rows ? p.weights[a] : 0.0f;
    float term = 0.0f;
    if (threadIdx.x < rows) {
      for (int blk = 0; blk < kGateUpBlocks; ++blk) term += p.h_term[(first_row + threadIdx.x) * kGateUpBlocks + blk];
    }
    t.term[threadIdx.x] = term;
  }
  // A k-block of the rows' int8 input (128 bytes a row, 8 chunks of 16) and its scales, into
  // buffer kb & 1.
  auto stage_a = [&](int kb) {
    int8_t(*a)[kA8Stride] = (kb & 1) ? t.a2 : t.a;
    for (int c = threadIdx.x; c < mblocks * 16 * 8; c += kThreads) {
      const int r = c >> 3;
      const int chunk = c & 7;
      if (r < rows) cp_async16(&a[r][16 * chunk], p.h8 + static_cast<size_t>(first_row + r) * kInter + kb * 128 + 16 * chunk);
    }
    if (threadIdx.x < kTileRows) {
      ((kb & 1) ? t.scale2 : t.scale)[threadIdx.x] =
          threadIdx.x < rows ? p.h_scale[(first_row + threadIdx.x) * kGateUpBlocks + kb] : 0.0f;
    }
  };

  const int run_start[2] = {16 * cb, 16 * cb + 8};
  stage_weights<K2>(t.b, planes.trellis, kHidden / 16, 0, run_start);
  stage_a(0);
  cp_async_commit();
  const ignis_trellis::LanePlan plan = ignis_trellis::lane_plan(K2, lane);
  float acc[4][kTilesPerWarp][2][4] = {};
  constexpr int kBlocks = kInter / 128;
  for (int kb = 0; kb < kBlocks; ++kb) {
    __syncthreads();
    if (kb + 1 < kBlocks) {
      stage_weights<K2>(t.b + ((kb + 1) & 1) * stage_words, planes.trellis, kHidden / 16, kb + 1, run_start);
      stage_a(kb + 1);
    }
    cp_async_commit();
    cp_async_wait<1>();
    __syncthreads();
    mma_block<K2>((kb & 1) ? t.a2 : t.a, (kb & 1) ? t.scale2 : t.scale, t.b + (kb & 1) * stage_words, kTilesPerWarp * warp, mblocks,
                  plan, acc);
  }
  cp_async_wait<0>();
  __syncthreads();

  store_cols(t, kTilesPerWarp * warp, mblocks, acc);
  __syncthreads();
  for (int r = warp; r < rows; r += kThreads / 32) {
    const float w = t.weight[r];
    long long *dst = p.acc + static_cast<size_t>(t.token[r]) * kHidden + 256 * cb;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      float v[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) v[q] = t.y[r][128 * half + 4 * lane + q];
      warp_hadamard128(v);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        t.y[r][128 * half + 4 * lane + q] = w * (v[q] * __half2float(svh[256 * cb + 128 * half + 4 * lane + q]));
      }
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 8; ++i) add_fixed(dst + 32 * i + lane, t.y[r][32 * i + lane]);
  }
}

__global__ void __launch_bounds__(kThreads, 1) prefill_w8a8_gate_up_kernel(Params p) {
  if (blockIdx.x >= *p.item_count) return;
  extern __shared__ __align__(16) unsigned char smem[];
  const Tile t = carve(smem);
  const int2 item = p.items[blockIdx.x];
  const ignis_moe_slot slot = load_slot(p.slots, item.x, IGNIS_MOE_PROJ_GATE_UP);
  const ignis_moe_slot down = load_slot(p.slots, item.x, IGNIS_MOE_PROJ_DOWN);
  dispatch_k2(slot.k2, [&](auto k2) { gate_up_tile<decltype(k2)::value>(t, p, item.x, item.y, blockIdx.y, slot, down); });
}

__global__ void __launch_bounds__(kThreads, 1) prefill_w8a8_down_kernel(Params p) {
  if (blockIdx.x >= *p.item_count) return;
  extern __shared__ __align__(16) unsigned char smem[];
  const Tile t = carve(smem);
  const int2 item = p.items[blockIdx.x];
  const ignis_moe_slot slot = load_slot(p.slots, item.x, IGNIS_MOE_PROJ_DOWN);
  dispatch_k2(slot.k2, [&](auto k2) { down_tile<decltype(k2)::value>(t, p, item.x, item.y, blockIdx.y, slot); });
}
#endif

}  // namespace

int32_t prepare_prefill_w8a8() {
#if IGNIS_MOE_SET_PREPARED_PREFILL
  const struct {
    const void *kernel;
    size_t bytes;
  } kernels[] = {{reinterpret_cast<const void *>(prefill_w8a8_gate_up_kernel), Q64::kSmemBytes},
                 {reinterpret_cast<const void *>(prefill_w8a8_down_kernel), Q64::kSmemBytes},
                 {reinterpret_cast<const void *>(prefill_w8a8_gate_up128_kernel<QGateUpM>), QGateUpM::kSmemBytes},
                 {reinterpret_cast<const void *>(prefill_w8a8_gate_up128_kernel<QGateUpA>), QGateUpA::kSmemBytes},
                 {reinterpret_cast<const void *>(prefill_w8a8_gate_up128_kernel<QGateUp>), QGateUp::kSmemBytes},
                 {reinterpret_cast<const void *>(prefill_w8a8_down128_kernel), QDown::kSmemBytes},
                 {reinterpret_cast<const void *>(prefill_w8a8_gate_up_split128_kernel<16>), QSplit128<16>::kSmemBytes},
                 {reinterpret_cast<const void *>(prefill_w8a8_gate_up_split128_kernel<8>), QSplit128<8>::kSmemBytes},
                 {reinterpret_cast<const void *>(prefill_w8a8_split_gate_up_kernel), kSSmemBytes},
                 {reinterpret_cast<const void *>(prefill_w8a8_split_down_kernel), kSSmemBytes}};
#else
  const struct {
    const void *kernel;
    size_t bytes;
  } kernels[] = {{reinterpret_cast<const void *>(prefill_w8a8_gate_up_kernel), kSmemBytes},
                 {reinterpret_cast<const void *>(prefill_w8a8_down_kernel), kSmemBytes}};
#endif
  for (const auto &k : kernels) {
    const cudaError_t err = cudaFuncSetAttribute(k.kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(k.bytes));
    if (err != cudaSuccess) return fail(std::string("ignis_moe_prepare (prefill, W8A8): ") + cudaGetErrorString(err));
  }
  // GitHub #955: the card's record, read here first so that no launch reads the card.
  ignis::launch_plan::DeviceRecord card;
  if (const char *why = ignis::launch_plan::current_device_record(&card)) {
    return fail(std::string("ignis_moe_prepare (prefill, W8A8): ") + why);
  }
  return 0;
}

int32_t prefill_w8a8(const PrefillGrouping &g, uint32_t items, bool split, cudaStream_t stream) {
  Params p;
  p.x = g.x;
  p.weights = g.weights;
  p.slots = g.slots;
  p.offset = g.offset;
  p.item_count = g.item_count;
  p.items = g.items;
  p.sorted = g.sorted;
  p.h8 = reinterpret_cast<int8_t *>(g.h);
  p.h_scale = g.scale;
  p.h_term = g.term;
  p.acc = g.acc;
  p.ids = g.ids;
  p.a8 = g.a8;
  p.a8_scale = g.a8_scale;
  p.a8_term = g.a8_term;
  // GitHub #955: the grids and the CTA's threads, the launch plan's (launch_plan.h).
  ignis::launch_plan::DeviceRecord card;
  if (const char *why = ignis::launch_plan::current_device_record(&card)) {
    return fail(std::string("ignis_moe_experts_prefill (W8A8): ") + why);
  }
  using ignis::launch_plan::ExpertsW8a8Tiles;
  ExpertsW8a8Tiles tiles = ExpertsW8a8Tiles::Default;
  int32_t wave_tokens = 0;
#if IGNIS_MOE_SET_PREPARED_PREFILL
  // GitHub #959 round 3: IGNIS_MOE_W8A8_TILES (experts_w8a8_tiles.h), read at each call; the split kernels
  // take the grouping's 64-row items. Round 4: IGNIS_MOE_W8A8_DOWN_WAVE, down's tokens a wave.
  try {
    tiles = split ? ExpertsW8a8Tiles::Rows64 : ignis::launch_plan::experts_w8a8_tiles_switch();
    wave_tokens = ignis::launch_plan::experts_w8a8_down_wave_switch();
  } catch (const std::invalid_argument &e) {
    return fail(std::string("ignis_moe_experts_prefill (W8A8): ") + e.what());
  }
#endif
  static_assert(kGroupChunk == ignis::launch_plan::kExpertsGroupChunkTokens, "down's waves take the grouping's chunks whole");
  const ignis::launch_plan::ExpertsW8a8Plan plan = ignis::launch_plan::experts_w8a8_plan(
      card, {kHidden, kInter, kPreparedPrefill, kExperts, kTopK}, static_cast<int32_t>(g.rows), items, tiles, wave_tokens);
  p.item_rows = plan.item_rows;
  p.chunk_rows = g.chunk_rows;
  p.wave_start = g.wave_start;
  p.wave_items = g.wave_items;
  p.down_waves = plan.down_waves;
  p.wave_chunks = plan.down_wave_tokens / kGroupChunk;
  p.chunks = static_cast<int>(group_chunks(g.rows / kTopK));
  const dim3 gate_up(plan.gate_up.x, plan.gate_up.y), down(plan.down.x, plan.down.y);
#if IGNIS_MOE_SET_PREPARED_PREFILL
  prepare_w8a8_gate_up_kernel<<<plan.prepare.x, plan.prepare_threads, 0, stream>>>(p, g.rows);
  if (check_launch("ignis_moe_experts_prefill (W8A8 gate/up input)") != 0) return -1;
  if (split && plan.split) {  // where the card holds two CTAs of it an SM (launch_plan.h); else the 64-row tiles, same bits
    prefill_w8a8_split_gate_up_kernel<<<gate_up, plan.split_threads, kSSmemBytes, stream>>>(p);
    if (check_launch("ignis_moe_experts_prefill (W8A8 split gate/up)") != 0) return -1;
    prefill_w8a8_split_down_kernel<<<down, plan.split_threads, kSSmemBytes, stream>>>(p);
    return check_launch("ignis_moe_experts_prefill (W8A8 split down)");
  }
  if (plan.gate_up_fed == QSplit128<16>::kConsumers) {
    prefill_w8a8_gate_up_split128_kernel<16><<<gate_up, plan.gate_up_threads, QSplit128<16>::kSmemBytes, stream>>>(p);
  } else if (plan.gate_up_fed == QSplit128<8>::kConsumers / 2) {
    prefill_w8a8_gate_up_split128_kernel<8><<<gate_up, plan.gate_up_threads, QSplit128<8>::kSmemBytes, stream>>>(p);
  } else if (plan.gate_up_rows == QGateUp::kRows && plan.gate_up_ahead) {
    prefill_w8a8_gate_up128_kernel<QGateUpA><<<gate_up, plan.gate_up_threads, QGateUpA::kSmemBytes, stream>>>(p);
  } else if (plan.gate_up_rows == QGateUp::kRows && plan.gate_up_mbar) {
    prefill_w8a8_gate_up128_kernel<QGateUpM><<<gate_up, plan.gate_up_threads, QGateUpM::kSmemBytes, stream>>>(p);
  } else if (plan.gate_up_rows == QGateUp::kRows) {
    prefill_w8a8_gate_up128_kernel<QGateUp><<<gate_up, plan.gate_up_threads, QGateUp::kSmemBytes, stream>>>(p);
  } else {
    prefill_w8a8_gate_up_kernel<<<gate_up, plan.gate_up_threads, Q64::kSmemBytes, stream>>>(p);
  }
  if (check_launch("ignis_moe_experts_prefill (W8A8 gate/up)") != 0) return -1;
  if (plan.down_rows == QDown::kRows) {
    prefill_w8a8_down128_kernel<<<down, plan.down_threads, QDown::kSmemBytes, stream>>>(p);
  } else {
    prefill_w8a8_down_kernel<<<down, plan.down_threads, Q64::kSmemBytes, stream>>>(p);
  }
#else
  if (split) {
    return fail("ignis_moe_experts_prefill: the W8A8 route's split kernels (IGNIS_MOE_PREFILL_W8A8_SPLIT) are "
                "Qwen4-35B-A3B's set alone; this workspace's geometry runs W8A8 or F16");
  }
  prefill_w8a8_gate_up_kernel<<<gate_up, plan.gate_up_threads, kSmemBytes, stream>>>(p);
  if (check_launch("ignis_moe_experts_prefill (W8A8 gate/up)") != 0) return -1;
  prefill_w8a8_down_kernel<<<down, plan.down_threads, kSmemBytes, stream>>>(p);
#endif
  return check_launch("ignis_moe_experts_prefill (W8A8 down)");
}

}  // namespace ignis_moe::IGNIS_MOE_SET
