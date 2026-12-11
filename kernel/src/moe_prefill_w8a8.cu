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

#include "int8_quant.cuh"
#include "launch_plan.h"
#include "moe_workspace.cuh"
#include "trellis_decode.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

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

// A lane's eight u of one tile, as two B registers: states 0-3 (n8 half 0) and 4-7 (half 1).
template <int K2>
__device__ __forceinline__ void decode_u8(uint32_t word0, uint32_t word1, const ignis_trellis::LanePlan &plan,
                                          uint32_t &half0, uint32_t &half1) {
  const uint64_t window = ((static_cast<uint64_t>(word0) << 32) | word1) << plan.off;
  const uint32_t hi = static_cast<uint32_t>(window >> 32), lo = static_cast<uint32_t>(window);
  uint32_t d[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int sh = ignis_trellis::state_shift(K2, j);
    const uint32_t raw = sh >= 32 ? hi >> (sh - 32) : __funnelshift_r(lo, hi, sh);
    d[j] = __dp4a((raw & 0xFFFFu) * ignis_trellis::kMul1, 0x40404040u, 128u);  // 64 (s + 2): u in byte 1
  }
  half0 = __byte_perm(__byte_perm(d[0], d[1], 0x0051), __byte_perm(d[2], d[3], 0x0051), 0x5410);
  half1 = __byte_perm(__byte_perm(d[4], d[5], 0x0051), __byte_perm(d[6], d[7], 0x0051), 0x5410);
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
};

// A k-block's weight tiles at the widest K: 8 k-tiles of 16 column tiles.
constexpr int kStageWordsMax = 8 * 16 * ignis_trellis::tile_words(8);

__device__ __forceinline__ int item_rows(const Params &p, int e, int r0) {
  return min(kTileRows, static_cast<int>(p.offset[e + 1] - p.offset[e]) - r0);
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

// Each sorted row's gate/up input, a warp per row, every k-block in order: x of its token times its
// expert's suh, rotated and quantized as gate_up_tile does in the CTA, the codes into a8, the block's
// scale into a8_scale and the row's d-term sum, the same fmaf chain, into a8_term.
constexpr int kABlocks = kHidden / 128;
constexpr int kPrepareThreads = 256;
__global__ void __launch_bounds__(kPrepareThreads) prepare_w8a8_gate_up_kernel(Params p, uint32_t rows) {
  const uint32_t row = blockIdx.x * (kPrepareThreads / 32) + (threadIdx.x >> 5);
  if (row >= rows) return;
  const int lane = threadIdx.x & 31;
  const int a = p.sorted[row];
  const ignis_moe_slot slot = load_slot(p.slots, p.ids[a], IGNIS_MOE_PROJ_GATE_UP);
  const __half *suh = record_planes(slot, kHidden, kGateUpOut, slot.k2).suh;
  const __nv_bfloat16 *x = p.x + static_cast<size_t>(a / kTopK) * kHidden;
  int8_t *dst = p.a8 + static_cast<size_t>(row) * kHidden;
  constexpr int kAhead = 4;  // blocks whose words are loaded before the first of them is rotated
  static_assert(kABlocks % kAhead == 0, "the row's blocks in groups");
  float term = 0.0f;
  for (int k0 = 0; k0 < kABlocks; k0 += kAhead) {
    uint2 xr[kAhead], sr[kAhead];
#pragma unroll
    for (int i = 0; i < kAhead; ++i) {
      xr[i] = *reinterpret_cast<const uint2 *>(x + (k0 + i) * 128 + 4 * lane);
      sr[i] = *reinterpret_cast<const uint2 *>(suh + (k0 + i) * 128 + 4 * lane);
    }
#pragma unroll
    for (int i = 0; i < kAhead; ++i) {
      const int kb = k0 + i;
      float v[4];
      rotate_words(xr[i], sr[i], v);
      int sum_q = 0;
      const float s = quantize_block(v, dst + kb * 128, sum_q);
      if (lane == 0) p.a8_scale[static_cast<size_t>(row) * kABlocks + kb] = s;
      term = fmaf(s, static_cast<float>(sum_q), term);
    }
  }
  if (lane == 0) p.a8_term[row] = term;
}

constexpr int kQThreads = 256;
constexpr int kQWarps = kQThreads / 32;
constexpr int kQTilesPerWarp = 16 / kQWarps;                                          // 2
constexpr size_t kQAStageBytes = 16u * 8 * kTileRows;                                 // 8,192: 64 rows x 128 codes
constexpr size_t kQBStageBytes = sizeof(uint32_t) * kStageWordsMax;                   // 16,384
constexpr size_t kQStageBytes = kQAStageBytes + kQBStageBytes + sizeof(float) * kTileRows;  // 24,832, the scales last
constexpr int kQYRows = 32;                                                           // rows the epilogue holds at once
constexpr int kQYStride = 256 + 8;  // an m16 block's float2 stores (8 rows x 4 lanes) on 32 banks
constexpr size_t kQYBytes = sizeof(float) * kQYRows * kQYStride;                      // 33,792
constexpr size_t kQTermOffset = 2 * kQStageBytes;
constexpr size_t kQSmemBytes = kQTermOffset + sizeof(float) * kTileRows;              // 49,920: two CTAs an SM
static_assert(kQYBytes <= kQTermOffset && kQStageBytes % 16 == 0, "the epilogue's rows over the stages");

// Byte offset of 16-byte chunk c of row r in a stage's input: the chunks of a row are permuted by its
// low three bits, so ldmatrix's eight rows of one chunk column hit eight banks.
__device__ __forceinline__ int q_offset(int r, int c) { return (r * 8 + (c ^ (r & 7))) * 16; }

// Stage k-block kb: the rows' input (row stride `stride`; rows past `rows` zero, past the last m16
// block untouched) and scales, and the weight tiles of two runs of 8 consecutive tiles (columns rs0
// and rs1) into slots kt * 16 + 8 r.
template <int K2>
__device__ __forceinline__ void q_stage(unsigned char *stage, const int8_t *a, int stride, const float *scales, int scale_stride,
                                        int rows, int mblocks, const uint32_t *trellis, int tiles_n, int rs0, int rs1, int kb) {
  const uint32_t base = static_cast<uint32_t>(__cvta_generic_to_shared(stage));
  for (int i = threadIdx.x; i < mblocks * 16 * 8; i += kQThreads) {
    const int r = i >> 3, c = i & 7;
    const bool valid = r < rows;
    const int8_t *src = a + static_cast<size_t>(valid ? r : 0) * stride + kb * 128 + 16 * c;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(base + q_offset(r, c)), "l"(src), "r"(valid ? 16 : 0));
  }
  constexpr int words = ignis_trellis::tile_words(K2);
  constexpr int chunks_per_run = 8 * words / 4;
  uint32_t *b = reinterpret_cast<uint32_t *>(stage + kQAStageBytes);
  for (int c = threadIdx.x; c < 16 * chunks_per_run; c += kQThreads) {
    const int run = c / chunks_per_run;
    const int within = c % chunks_per_run;
    const int kt = run >> 1;
    const int start = (run & 1) ? rs1 : rs0;
    cp_async16(b + (kt * 16 + 8 * (run & 1)) * words + within * 4,
               trellis + (static_cast<size_t>(kb * 8 + kt) * tiles_n + start) * words + within * 4);
  }
  float *sc = reinterpret_cast<float *>(stage + kQAStageBytes + kQBStageBytes);
  if (threadIdx.x < kTileRows) {
    sc[threadIdx.x] = static_cast<int>(threadIdx.x) < rows ? scales[static_cast<int>(threadIdx.x) * scale_stride + kb] : 0.0f;
  }
}

// One k-block for a warp: tile by tile (its two), the tile decoded once into B registers, then every
// m16 block's s32 sums folded into the fp32 accumulators times the row's s, as mma_block folds them.
template <int K2>
__device__ __forceinline__ void q_mma(const unsigned char *stage, int mblocks, const ignis_trellis::LanePlan &plan,
                                      float (&acc)[4][kQTilesPerWarp][2][4]) {
  constexpr int words = ignis_trellis::tile_words(K2);
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int slot0 = kQTilesPerWarp * (threadIdx.x >> 5);
  const uint32_t *b = reinterpret_cast<const uint32_t *>(stage + kQAStageBytes);
  const float *sc = reinterpret_cast<const float *>(stage + kQAStageBytes + kQBStageBytes);
#pragma unroll
  for (int n = 0; n < kQTilesPerWarp; ++n) {
    uint32_t bf[4][2][2];  // [k32 step][n8 half][k half]
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        const uint32_t *tile = b + ((2 * ks + kh) * 16 + slot0 + n) * words;
        decode_u8<K2>(tile[plan.w0], tile[plan.w1], plan, bf[ks][0][kh], bf[ks][1][kh]);
      }
    }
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

// The tile's k-blocks in order, each staged while the one before is multiplied.
template <int K2>
__device__ __forceinline__ void q_main_loop(unsigned char *smem, int kblocks, const int8_t *a, int stride, const float *scales,
                                            int scale_stride, int rows, const uint32_t *trellis, int tiles_n, int rs0, int rs1,
                                            float (&acc)[4][kQTilesPerWarp][2][4]) {
  const int mblocks = (rows + 15) / 16;
  const ignis_trellis::LanePlan plan = ignis_trellis::lane_plan(K2, threadIdx.x & 31);
  q_stage<K2>(smem, a, stride, scales, scale_stride, rows, mblocks, trellis, tiles_n, rs0, rs1, 0);
  cp_async_commit();
  for (int kb = 0; kb < kblocks; ++kb) {
    // k-block kb has landed, and every warp is done with the stage refilled below (kb - 1's).
    cp_async_wait<0>();
    __syncthreads();
    if (kb + 1 < kblocks) {
      q_stage<K2>(smem + ((kb + 1) & 1) * kQStageBytes, a, stride, scales, scale_stride, rows, mblocks, trellis, tiles_n, rs0, rs1,
                  kb + 1);
    }
    cp_async_commit();
    q_mma<K2>(smem + (kb & 1) * kQStageBytes, mblocks, plan, acc);
  }
  __syncthreads();  // every warp is done with the stages the epilogue's rows overlay
}

// store_cols for the rows y0 .. y0 + kQYRows - 1, into y from its first row on.
__device__ __forceinline__ void q_store(float (*y)[kQYStride], const float *term, int mblocks, int y0,
                                        const float (&acc)[4][kQTilesPerWarp][2][4]) {
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int c = lane & 3;
  const int slot0 = kQTilesPerWarp * (threadIdx.x >> 5);
  const float c4 = 4.0f * codebook_c(), d = codebook_d();
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    if (mi >= mblocks) break;
    if (mi * 16 < y0 || mi * 16 >= y0 + kQYRows) continue;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int r = mi * 16 + g + hh * 8;
      const float tm = d * term[r];
#pragma unroll
      for (int n = 0; n < kQTilesPerWarp; ++n) {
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
template <typename Sync>
__device__ __forceinline__ void q_gate_up_epilogue(unsigned char *smem, const Params &p, int rows, uint32_t first_row, int b,
                                                   const __half *svh, const __half *suh_down, const float *term,
                                                   const float (&acc)[4][kQTilesPerWarp][2][4], Sync &&sync) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int mblocks = (rows + 15) / 16;
  float(*y)[kQYStride] = reinterpret_cast<float(*)[kQYStride]>(smem);
  for (int y0 = 0; y0 < rows; y0 += kQYRows) {
    if (y0 > 0) sync();  // the window before is read
    q_store(y, term, mblocks, y0, acc);
    sync();
    for (int r = y0 + warp; r < min(rows, y0 + kQYRows); r += kQWarps) {
      const float4 g4 = *reinterpret_cast<const float4 *>(&y[r - y0][4 * lane]);
      const float4 u4 = *reinterpret_cast<const float4 *>(&y[r - y0][128 + 4 * lane]);
      float gv[4] = {g4.x, g4.y, g4.z, g4.w};
      float uv[4] = {u4.x, u4.y, u4.z, u4.w};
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
}

// The down epilogue of a CTA's rows: rotated back, svh and the routing weight, added into the
// fixed-point accumulator's 256-column slice cb; `sync` as above.
template <typename Sync>
__device__ __forceinline__ void q_down_epilogue(unsigned char *smem, const Params &p, int rows, uint32_t first_row, int cb,
                                                const __half *svh, const float *term, const float (&acc)[4][kQTilesPerWarp][2][4],
                                                Sync &&sync) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int mblocks = (rows + 15) / 16;
  float(*y)[kQYStride] = reinterpret_cast<float(*)[kQYStride]>(smem);
  for (int y0 = 0; y0 < rows; y0 += kQYRows) {
    if (y0 > 0) sync();  // the window before is read
    q_store(y, term, mblocks, y0, acc);
    sync();
    for (int r = y0 + warp; r < min(rows, y0 + kQYRows); r += kQWarps) {
      const int a = p.sorted[first_row + r];
      const float w = p.weights[a];
      long long *dst = p.acc + static_cast<size_t>(a / kTopK) * kHidden + 256 * cb;
      float *yr = &y[r - y0][0];
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const float4 v4 = *reinterpret_cast<const float4 *>(yr + 128 * half + 4 * lane);
        float v[4] = {v4.x, v4.y, v4.z, v4.w};
        warp_hadamard128(v);
#pragma unroll
        for (int q = 0; q < 4; ++q) v[q] = w * (v[q] * __half2float(svh[256 * cb + 128 * half + 4 * lane + q]));
        *reinterpret_cast<float4 *>(yr + 128 * half + 4 * lane) = make_float4(v[0], v[1], v[2], v[3]);
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 8; ++i) add_fixed(dst + 32 * i + lane, yr[32 * i + lane]);
    }
  }
}

// The rows' d-term sums of a gate/up tile (its prepared input's) and of a down tile (the sum of its
// blocks' terms), written by the threads below kTileRows.
__device__ __forceinline__ void q_gate_up_terms(float *term, const Params &p, int rows, uint32_t first_row) {
  if (threadIdx.x < kTileRows) {
    term[threadIdx.x] = static_cast<int>(threadIdx.x) < rows ? p.a8_term[first_row + threadIdx.x] : 0.0f;
  }
}
__device__ __forceinline__ void q_down_terms(float *term, const Params &p, int rows, uint32_t first_row) {
  if (threadIdx.x < kTileRows) {
    float tm = 0.0f;
    if (static_cast<int>(threadIdx.x) < rows) {
      for (int blk = 0; blk < kGateUpBlocks; ++blk) tm += p.h_term[(first_row + threadIdx.x) * kGateUpBlocks + blk];
    }
    term[threadIdx.x] = tm;
  }
}

template <int K2>
__device__ void q_gate_up_tile(unsigned char *smem, const Params &p, int e, int r0, int b, const ignis_moe_slot &slot,
                               const ignis_moe_slot &down) {
  const int rows = item_rows(p, e, r0);
  const uint32_t first_row = p.offset[e] + r0;
  const RecordPlanes planes = record_planes(slot, kHidden, kGateUpOut, K2);
  float *term = reinterpret_cast<float *>(smem + kQTermOffset);
  q_gate_up_terms(term, p, rows, first_row);
  float acc[4][kQTilesPerWarp][2][4] = {};
  q_main_loop<K2>(smem, kABlocks, p.a8 + static_cast<size_t>(first_row) * kHidden, kHidden,
                  p.a8_scale + static_cast<size_t>(first_row) * kABlocks, kABlocks, rows, planes.trellis, kGateUpOut / 16, 8 * b,
                  kInter / 16 + 8 * b, acc);
  q_gate_up_epilogue(smem, p, rows, first_row, b, planes.svh, record_planes(down, kInter, kHidden, down.k2).suh, term, acc,
                     [] { __syncthreads(); });
}

template <int K2>
__device__ void q_down_tile(unsigned char *smem, const Params &p, int e, int r0, int cb, const ignis_moe_slot &slot) {
  const int rows = item_rows(p, e, r0);
  const uint32_t first_row = p.offset[e] + r0;
  const RecordPlanes planes = record_planes(slot, kInter, kHidden, K2);
  float *term = reinterpret_cast<float *>(smem + kQTermOffset);
  q_down_terms(term, p, rows, first_row);
  float acc[4][kQTilesPerWarp][2][4] = {};
  q_main_loop<K2>(smem, kGateUpBlocks, p.h8 + static_cast<size_t>(first_row) * kInter, kInter,
                  p.h_scale + static_cast<size_t>(first_row) * kGateUpBlocks, kGateUpBlocks, rows, planes.trellis, kHidden / 16,
                  16 * cb, 16 * cb + 8, acc);
  q_down_epilogue(smem, p, rows, first_row, cb, planes.svh, term, acc, [] { __syncthreads(); });
}

// Grid (output block, item): an item's output blocks are neighbours, its prepared input read while
// it is in L2.
__global__ void __launch_bounds__(kQThreads, 2) prefill_w8a8_gate_up_kernel(Params p) {
  if (blockIdx.y >= *p.item_count) return;
  extern __shared__ __align__(16) unsigned char smem[];
  const int2 item = p.items[blockIdx.y];
  const ignis_moe_slot slot = load_slot(p.slots, item.x, IGNIS_MOE_PROJ_GATE_UP);
  const ignis_moe_slot down = load_slot(p.slots, item.x, IGNIS_MOE_PROJ_DOWN);
  dispatch_k2(slot.k2, [&](auto k2) { q_gate_up_tile<decltype(k2)::value>(smem, p, item.x, item.y, blockIdx.x, slot, down); });
}

// Grid (item, output block): the CTAs in flight share an output block, so the accumulator's atomics
// stay on its 256-column slice of every token row, which L2 holds where the whole accumulator
// passes it (8,192 tokens: 134 MB, a slice 17 MB).
__global__ void __launch_bounds__(kQThreads, 2) prefill_w8a8_down_kernel(Params p) {
  if (blockIdx.x >= *p.item_count) return;
  extern __shared__ __align__(16) unsigned char smem[];
  const int2 item = p.items[blockIdx.x];
  const ignis_moe_slot slot = load_slot(p.slots, item.x, IGNIS_MOE_PROJ_DOWN);
  dispatch_k2(slot.k2, [&](auto k2) { q_down_tile<decltype(k2)::value>(smem, p, item.x, item.y, blockIdx.y, slot); });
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
static_assert(kQWarps % kSProducers == 0 && kQTilesPerWarp == 2, "whole consumers a producer, two tiles a consumer");
static_assert(kSThreads == ignis::launch_plan::kExpertsSplitThreads &&
                  kSSmemBytes == static_cast<size_t>(ignis::launch_plan::kExpertsSplitSmemBytes),
              "the split kernels' shape, as their launch plan reads it (launch_plan.h)");

// Every consumer warp, as __syncthreads is for the whole CTA (the producers never wait on it).
__device__ __forceinline__ void consumers_sync() {
  asm volatile("bar.sync %0, %1;\n" ::"r"(kSBarConsumers), "r"(kSConsumerThreads) : "memory");
}

// The slots' mbarriers: 32 arrivals a phase (a warp's lanes, each releasing its own accesses); a waiter
// names the phase by its parity. sm_90 and up suspend in try_wait; RTX 30 and RTX 40 poll test_wait.
__device__ __forceinline__ uint32_t s_smem(const void *p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ uint64_t *s_full(unsigned char *smem, int w) { return reinterpret_cast<uint64_t *>(smem + kSBarsOffset) + w; }
__device__ __forceinline__ uint64_t *s_empty(unsigned char *smem, int w) { return s_full(smem, kQWarps + w); }
__device__ __forceinline__ void s_bar_arrive(uint64_t *b) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared.b64 st, [%0];\n}\n" ::"r"(s_smem(b)) : "memory");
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
  q_gate_up_epilogue(smem, p, rows, first_row, b, planes.svh, record_planes(down, kInter, kHidden, down.k2).suh, term, acc,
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
  q_down_terms(term, p, rows, first_row);
  float acc[4][kQTilesPerWarp][2][4] = {};
  s_consume(smem, kGateUpBlocks, p.h8 + static_cast<size_t>(first_row) * kInter, kInter,
            p.h_scale + static_cast<size_t>(first_row) * kGateUpBlocks, kGateUpBlocks, rows, acc);
  q_down_epilogue(smem, p, rows, first_row, cb, planes.svh, term, acc, [] { consumers_sync(); });
}

// The grids of the kernels above.
__global__ void __launch_bounds__(kSThreads, 2) prefill_w8a8_split_gate_up_kernel(Params p) {
  if (blockIdx.y >= *p.item_count) return;
  extern __shared__ __align__(16) unsigned char smem[];
  s_bars_init(smem);
  const int2 item = p.items[blockIdx.y];
  const ignis_moe_slot slot = load_slot(p.slots, item.x, IGNIS_MOE_PROJ_GATE_UP);
  const ignis_moe_slot down = load_slot(p.slots, item.x, IGNIS_MOE_PROJ_DOWN);
  dispatch_k2(slot.k2, [&](auto k2) { s_gate_up_tile<decltype(k2)::value>(smem, p, item.x, item.y, blockIdx.x, slot, down); });
}

__global__ void __launch_bounds__(kSThreads, 2) prefill_w8a8_split_down_kernel(Params p) {
  if (blockIdx.x >= *p.item_count) return;
  extern __shared__ __align__(16) unsigned char smem[];
  s_bars_init(smem);
  const int2 item = p.items[blockIdx.x];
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
  constexpr size_t kSmem = kQSmemBytes;
#else
  constexpr size_t kSmem = kSmemBytes;
#endif
  cudaError_t a1 =
      cudaFuncSetAttribute(prefill_w8a8_gate_up_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem));
  cudaError_t a2 =
      cudaFuncSetAttribute(prefill_w8a8_down_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem));
#if IGNIS_MOE_SET_PREPARED_PREFILL
  if (a1 == cudaSuccess && a2 == cudaSuccess) {
    a1 = cudaFuncSetAttribute(prefill_w8a8_split_gate_up_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                              static_cast<int>(kSSmemBytes));
    a2 = cudaFuncSetAttribute(prefill_w8a8_split_down_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                              static_cast<int>(kSSmemBytes));
  }
#endif
  if (a1 != cudaSuccess || a2 != cudaSuccess) {
    return fail(std::string("ignis_moe_prepare (prefill, W8A8): ") + cudaGetErrorString(a1 != cudaSuccess ? a1 : a2));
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
  const ignis::launch_plan::ExpertsW8a8Plan plan =
      ignis::launch_plan::experts_w8a8_plan(card, {kHidden, kInter, kPreparedPrefill}, static_cast<int32_t>(g.rows), items);
  const dim3 gate_up(plan.gate_up.x, plan.gate_up.y), down(plan.down.x, plan.down.y);
#if IGNIS_MOE_SET_PREPARED_PREFILL
  prepare_w8a8_gate_up_kernel<<<plan.prepare.x, plan.prepare_threads, 0, stream>>>(p, g.rows);
  if (check_launch("ignis_moe_experts_prefill (W8A8 gate/up input)") != 0) return -1;
  if (split && plan.split) {  // where the card holds two CTAs of it an SM (launch_plan.h); else today's, same bits
    prefill_w8a8_split_gate_up_kernel<<<gate_up, plan.split_threads, kSSmemBytes, stream>>>(p);
    if (check_launch("ignis_moe_experts_prefill (W8A8 split gate/up)") != 0) return -1;
    prefill_w8a8_split_down_kernel<<<down, plan.split_threads, kSSmemBytes, stream>>>(p);
    return check_launch("ignis_moe_experts_prefill (W8A8 split down)");
  }
  prefill_w8a8_gate_up_kernel<<<gate_up, plan.threads, kQSmemBytes, stream>>>(p);
  if (check_launch("ignis_moe_experts_prefill (W8A8 gate/up)") != 0) return -1;
  prefill_w8a8_down_kernel<<<down, plan.threads, kQSmemBytes, stream>>>(p);
#else
  if (split) {
    return fail("ignis_moe_experts_prefill: the W8A8 route's split kernels (IGNIS_MOE_PREFILL_W8A8_SPLIT) are "
                "Qwen4-35B-A3B's set alone; this workspace's geometry runs W8A8 or F16");
  }
  prefill_w8a8_gate_up_kernel<<<gate_up, plan.threads, kSmemBytes, stream>>>(p);
  if (check_launch("ignis_moe_experts_prefill (W8A8 gate/up)") != 0) return -1;
  prefill_w8a8_down_kernel<<<down, plan.threads, kSmemBytes, stream>>>(p);
#endif
  return check_launch("ignis_moe_experts_prefill (W8A8 down)");
}

}  // namespace ignis_moe::IGNIS_MOE_SET
