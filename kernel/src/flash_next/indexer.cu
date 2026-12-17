// ignis kernel leaf -- the Flash-Next QSA indexer (spec flash-next/04, GitHub #302, slice S3):
// OURS (ADR 0043), no port claim. The math, its numerics and the tie rule are stated in
// indexer.h; this file is the stages' kernels (fn_indexer_select, the program's entry point, is
// indexer_entry.cu).
//
//   append_blocks  one warp per block the call completes: pool its four raw keys (the earlier
//                  ones from the lane's tail), k_layernorm, rope at the block's first token's
//                  rotation (the batch's, or for an earlier call's token the block's AxisRecord),
//                  write the key to its page.
//   append_tail    one CTA per lane: the raw keys of the lane's incomplete last block, and the
//                  block's AxisRecord when this call begins it (axis_records).
//   queries        one warp per (row, head): q_layernorm and rope at the row's rotation.
//   score          a CTA per (row tile, 64 blocks): the tile's block keys and queries in shared
//                  memory, sum_h relu(q_h . k) in fp32 per (row, block). A decode call (one token
//                  per lane) takes score_decode instead: each key staged in 16-byte loads behind
//                  one page lookup, the grid capped and strided (GitHub #306, step 3). A prompt
//                  chunk (Batch::indexer_mma) takes score_mma (GitHub #931): the same sum on BF16
//                  m16n8k16 tensor cores with fp32 accumulation, a tile of rows a CTA over a span of
//                  key stages sized from the card's SM count (GitHub #950: the tile the card's plan
//                  picks); on a card of compute capability 12.0 or more alone (full_rate.h), its body
//                  a trap in older cards' code.
//   select        one CTA per row: the k-th largest score, then the selected blocks in ascending
//                  order -- every score above the k-th, and the lowest-index blocks among those
//                  equal to it -- and the row's tail tokens. A prompt chunk's rows read their scores
//                  once (GitHub #950, select_once_kernel); a round's and a verify pass's in five
//                  passes, an MSB-first radix select then the blocks (select_passes_kernel).

#include "indexer.h"

#include "fusion.h"
#include "rope.cuh"

#include "../full_rate.h"
#include "../launch_plan.h"
#include "../pdl_launch.cuh"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <type_traits>

namespace ignis::flash_next::indexer {
namespace {

constexpr int32_t kBlocksPerScoreCta = 64;
constexpr int32_t kSelectThreads = 512;
constexpr int32_t kKeysWarps = 4;

__device__ __forceinline__ float round_bf16(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  return v;
}

// The checkpoint's (1 + w) RMSNorm of one 128-wide row held as 4 values per lane (dims lane +
// 32 i), rounded once to BF16: x * (1 / sqrt(mean(x^2) + eps)) * (1 + w), each step in fp32.
__device__ __forceinline__ void rms_norm_row(float (&x)[4], const __nv_bfloat16 *w, float eps, int lane) {
  float ss = 0.0F;
#pragma unroll
  for (int i = 0; i < 4; ++i) ss = fmaf(x[i], x[i], ss);
  const float mean = warp_sum(ss) / static_cast<float>(kHeadDim);
  const float r = 1.0F / sqrtf(mean + eps);
#pragma unroll
  for (int i = 0; i < 4; ++i) x[i] = round_bf16((x[i] * r) * (1.0F + __bfloat162float(w[lane + 32 * i])));
}

// Rope on dims [0, 64) of a 128-wide row (pair i = (i, i + 32), held by lane i as x[0], x[1]), as
// the attention's q and k rotate (rope.cuh): pair i at axis i % 3 of the row's three (GitHub #558),
// one position when the three are equal.
__device__ __forceinline__ void rope_row(float (&x)[4], const Rope &rope, const int32_t (&axes)[3], int lane) {
  rope_pair(x[0], x[1], rope, axis_of(axes, lane), lane);
}

struct KeysArgs {
  Paged paged;
  Rope rope;
  int32_t unused = 0;  // padding, written: every byte of a captured node is the call's (spec #954)
  const __nv_bfloat16 *k_norm;
  const int32_t *slots;
  RotationSource source;  // its positions are also the KV positions
  const __nv_bfloat16 *qk;
  int32_t qk_stride;
  int32_t key_col;
  int32_t tokens;
  float eps;
};
static_assert(sizeof(KeysArgs) == sizeof(Paged) + sizeof(Rope) + sizeof(int32_t) + 3 * sizeof(void *) + sizeof(RotationSource) + 3 * sizeof(int32_t) + sizeof(float),
              "no padding in a launch argument (its floats rule out the unique-representation check): every byte of a captured node is the call's");

// Lane `seq`'s j-th block completed by this call, one warp a block.
__device__ __forceinline__ void append_block(const KeysArgs &a, int seq, int j) {
  const int lane = threadIdx.x & 31;
  const int32_t p0 = a.source.positions[seq];
  const int32_t end = p0 + a.tokens;
  const int32_t b = p0 / kCompress + j;  // blocks completed by this call: [p0 / 4, end / 4)
  if (b >= end / kCompress) return;
  const int32_t slot = a.slots[seq];
  const int32_t first = b * kCompress;
  __nv_bfloat16 *dst = block_key_slot(a.paged.block_keys, a.paged.block_tables, a.paged.logical_pages, slot, b);

  // GitHub #558: the rotation of the block's first token -- this call's, or (a block an earlier
  // call began) its record in the slot the key replaces below, read before any lane writes there
  // (the norm's shuffles converge the warp in between).
  int32_t axes[3] = {first, first, first};
  if (first >= p0) {
    rotation_axes(a.source, seq * a.tokens + (first - p0), axes);
  } else if (a.paged.axis_records) {
    read_axis_record(dst, first, axes);
  }

  float x[4];
  for (int t = 0; t < kCompress; ++t) {
    const int32_t pos = b * kCompress + t;
    const __nv_bfloat16 *src =
        pos < p0 ? a.paged.tail_keys + (static_cast<size_t>(slot) * (kCompress - 1) + t) * kHeadDim
                 : a.qk + static_cast<size_t>(seq * a.tokens + (pos - p0)) * a.qk_stride + a.key_col;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float v = __bfloat162float(src[lane + 32 * i]);
      x[i] = t == 0 ? v : x[i] + v;
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) x[i] = round_bf16(x[i] / static_cast<float>(kCompress));
  rms_norm_row(x, a.k_norm, a.eps, lane);
  rope_row(x, a.rope, axes, lane);
#pragma unroll
  for (int i = 0; i < 4; ++i) dst[lane + 32 * i] = __float2bfloat16_rn(x[i]);
}

__global__ void append_blocks_kernel(KeysArgs a) {
  append_block(a, static_cast<int>(blockIdx.y), blockIdx.x * kKeysWarps + static_cast<int>(threadIdx.x >> 5));
}

// Lane `seq`'s incomplete last block: its raw keys, thread t dimension t, and its first token's record.
__device__ __forceinline__ void append_tail(const KeysArgs &a, int seq) {
  const int32_t p0 = a.source.positions[seq];
  const int32_t end = p0 + a.tokens;
  const int32_t first = end / kCompress * kCompress;  // the incomplete last block's first position
  const int32_t slot = a.slots[seq];
  for (int32_t pos = first > p0 ? first : p0; pos < end; ++pos) {
    const __nv_bfloat16 *src = a.qk + static_cast<size_t>(seq * a.tokens + (pos - p0)) * a.qk_stride + a.key_col;
    a.paged.tail_keys[(static_cast<size_t>(slot) * (kCompress - 1) + (pos - first)) * kHeadDim + threadIdx.x] =
        src[threadIdx.x];
  }
  // GitHub #558: a block this call begins and leaves incomplete keeps its first token's rotation in
  // its key slot (indexer.h AxisRecord); one an earlier call began keeps the record it has.
  if (a.paged.axis_records && threadIdx.x == 0 && first < end && first >= p0) {
    int32_t axes[3];
    rotation_axes(a.source, seq * a.tokens + (first - p0), axes);
    write_axis_record(
        block_key_slot(a.paged.block_keys, a.paged.block_tables, a.paged.logical_pages, slot, first / kCompress),
        first, axes);
  }
}

__global__ void append_tail_kernel(KeysArgs a) { append_tail(a, static_cast<int>(blockIdx.x)); }

struct RowArgs {
  const int32_t *slots;
  const int32_t *positions;
  int32_t tokens;
  int32_t row_begin;
  int32_t rows;
  int32_t unused = 0;  // padding, written: every byte of a captured node is the call's (spec #954)
  RotationSource source;  // GitHub #558: where the queries rotate
};
static_assert(std::has_unique_object_representations_v<RowArgs>,
              "no padding in a launch argument: every byte of a captured node is the call's");

__device__ __forceinline__ int32_t row_seq(const RowArgs &r, int32_t local) { return (r.row_begin + local) / r.tokens; }

__device__ __forceinline__ int32_t row_position(const RowArgs &r, int32_t local) {
  const int32_t row = r.row_begin + local;
  return r.positions[row / r.tokens] + row % r.tokens;
}

// The queries of the call's row row_begin + local, one warp a head.
__device__ __forceinline__ void row_queries(const RowArgs &r, const Rope &rope, const __nv_bfloat16 *q_norm,
                                            const __nv_bfloat16 *qk, int32_t qk_stride, int32_t heads, float eps,
                                            __nv_bfloat16 *q, int32_t local) {
  const int h = static_cast<int>(threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const __nv_bfloat16 *src = qk + static_cast<size_t>(r.row_begin + local) * qk_stride + h * kHeadDim;
  float x[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) x[i] = __bfloat162float(src[lane + 32 * i]);
  rms_norm_row(x, q_norm, eps, lane);
  int32_t axes[3];
  rotation_axes(r.source, r.row_begin + local, axes);
  rope_row(x, rope, axes, lane);
  __nv_bfloat16 *dst = q + (static_cast<size_t>(local) * heads + h) * kHeadDim;
#pragma unroll
  for (int i = 0; i < 4; ++i) dst[lane + 32 * i] = __float2bfloat16_rn(x[i]);
}

__global__ void queries_kernel(RowArgs r, Rope rope, const __nv_bfloat16 *q_norm, const __nv_bfloat16 *qk,
                               int32_t qk_stride, int32_t heads, float eps, __nv_bfloat16 *q) {
  row_queries(r, rope, q_norm, qk, qk_stride, heads, eps, q, static_cast<int32_t>(blockIdx.x));
}

// GitHub #978: a round's key appends and queries in one launch (round_keys, indexer.h). CTA i < lanes is lane
// i's: its completed blocks (a warp each, kKeysWarps at most), then, once every warp has read the tail, the new
// tail, and a verify call's raw keys into `record` ([rows][kHeadDim], null for a decode call); CTA lanes + i is
// row i's queries. The steps are append_blocks_kernel's, append_tail_kernel's and queries_kernel's own.
__global__ void __launch_bounds__(kKeysWarps * 32)
    round_keys_kernel(KeysArgs a, int32_t lanes, int32_t heads, const __nv_bfloat16 *q_norm, __nv_bfloat16 *q,
                      __nv_bfloat16 *record) {
  pdl::wait();
  pdl::launch_dependents();
  const int32_t cta = static_cast<int32_t>(blockIdx.x);
  if (cta >= lanes) {
    const RowArgs r{a.slots, a.source.positions, a.tokens, 0, lanes * a.tokens, 0, a.source};
    row_queries(r, a.rope, q_norm, a.qk, a.qk_stride, heads, a.eps, q, cta - lanes);
    return;
  }
  append_block(a, cta, static_cast<int>(threadIdx.x >> 5));
  __syncthreads();
  append_tail(a, cta);
  if (record != nullptr) {
    for (int32_t t = 0; t < a.tokens; ++t) {
      const size_t row = static_cast<size_t>(cta) * a.tokens + t;
      record[row * kHeadDim + threadIdx.x] = a.qk[row * a.qk_stride + a.key_col + threadIdx.x];
    }
  }
}

// Shared-memory row pitch in 32-bit words: one pad word makes consecutive rows start in
// consecutive banks.
constexpr int32_t kKeyPitchWords = kHeadDim / 2 + 1;

// acc[k][h] = q_h . key (group + k * kGroups), for one row's queries `qrow` ([heads][64] words,
// shared memory, heads 4) against the tile's keys ([64][kKeyPitchWords] words, shared memory):
// exact BF16 products summed in fp32 over the 64 words in order, each word's two halves in turn.
template <int kBlocksPerThread, int kGroups>
__device__ __forceinline__ void block_dots(const uint32_t *qrow, const uint32_t *keys, int group,
                                           float (&acc)[kBlocksPerThread][4]) {
#pragma unroll
  for (int k = 0; k < kBlocksPerThread; ++k)
#pragma unroll
    for (int h = 0; h < 4; ++h) acc[k][h] = 0.0F;
#pragma unroll 4
  for (int w = 0; w < kHeadDim / 2; ++w) {
    float2 qv[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const uint32_t bits = qrow[h * (kHeadDim / 2) + w];
      qv[h] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&bits));
    }
#pragma unroll
    for (int k = 0; k < kBlocksPerThread; ++k) {
      const uint32_t bits = keys[(group + k * kGroups) * kKeyPitchWords + w];
      const float2 kv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&bits));
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        acc[k][h] = fmaf(qv[h].x, kv.x, acc[k][h]);  // BF16 products are exact in fp32
        acc[k][h] = fmaf(qv[h].y, kv.y, acc[k][h]);
      }
    }
  }
}

// A block's score from its four head dots: sum_h relu(dot_h) in head order, times the scale.
__device__ __forceinline__ float block_score(const float (&acc)[4], float scale) {
  float s = 0.0F;
#pragma unroll
  for (int h = 0; h < 4; ++h) s += fmaxf(acc[h], 0.0F);
  return s * scale;
}

template <int kRows, int kBlocksPerThread>
__global__ void __launch_bounds__(kRows * kBlocksPerScoreCta / kBlocksPerThread)
    score_kernel(RowArgs r, Paged paged, const __nv_bfloat16 *q, int32_t heads, float scale, float *scores,
                 int32_t score_stride) {
  constexpr int kThreads = kRows * kBlocksPerScoreCta / kBlocksPerThread;
  constexpr int kBlockGroups = kBlocksPerScoreCta / kBlocksPerThread;
  extern __shared__ uint32_t smem[];
  uint32_t *keys = smem;                                    // [64][kKeyPitchWords]
  uint32_t *qs = smem + kBlocksPerScoreCta * kKeyPitchWords;  // [kRows][heads * 64 + 1]
  const int32_t q_pitch = heads * (kHeadDim / 2) + 1;

  const int32_t row0 = blockIdx.y * kRows;
  const int32_t tile_rows = min(kRows, r.rows - row0);
  // Rows of a tile are one lane's consecutive tokens, so the last has the most blocks.
  const int32_t tile_blocks = (row_position(r, row0 + tile_rows - 1) + 1) / kCompress;
  const int32_t b0 = blockIdx.x * kBlocksPerScoreCta;
  if (b0 >= tile_blocks) return;
  const int32_t slot = r.slots[row_seq(r, row0)];

  for (int i = threadIdx.x; i < kBlocksPerScoreCta * (kHeadDim / 2); i += kThreads) {
    const int jj = i / (kHeadDim / 2), w = i % (kHeadDim / 2);
    const int32_t b = b0 + jj;
    uint32_t v = 0;
    if (b < tile_blocks) {
      const int32_t first = b * kCompress;
      const int32_t page = paged.block_tables[static_cast<size_t>(slot) * paged.logical_pages + first / kPageTokens];
      const uint32_t *src = reinterpret_cast<const uint32_t *>(
          paged.block_keys + (static_cast<size_t>(page) * kBlocksPerPage + (first % kPageTokens) / kCompress) * kHeadDim);
      v = src[w];
    }
    keys[jj * kKeyPitchWords + w] = v;
  }
  for (int i = threadIdx.x; i < kRows * heads * (kHeadDim / 2); i += kThreads) {
    const int rr = i / (heads * (kHeadDim / 2)), w = i % (heads * (kHeadDim / 2));
    qs[rr * q_pitch + w] =
        rr < tile_rows ? reinterpret_cast<const uint32_t *>(q + static_cast<size_t>(row0 + rr) * heads * kHeadDim)[w] : 0U;
  }
  __syncthreads();

  const int rr = threadIdx.x % kRows;
  const int group = threadIdx.x / kRows;
  if (rr >= tile_rows) return;
  float acc[kBlocksPerThread][4];
  block_dots<kBlocksPerThread, kBlockGroups>(qs + rr * q_pitch, keys, group, acc);
  const int32_t blocks = (row_position(r, row0 + rr) + 1) / kCompress;
  float *out = scores + static_cast<size_t>(row0 + rr) * score_stride;
#pragma unroll
  for (int k = 0; k < kBlocksPerThread; ++k) {
    const int32_t b = b0 + group + k * kBlockGroups;
    if (b >= blocks) continue;
    out[b] = block_score(acc[k], scale);
  }
}

// The decode route's score (GitHub #306, step 3). score_kernel<1, 1> stages a tile's 64 keys a
// 4-byte word at a time, each behind its own page lookup: 64 dependent loads a thread, which hold
// a short context's few working CTAs ~13 us while the graph's empty ones (its grid is sized for
// the bound on visible blocks, 262,144 tokens: 1,024 CTAs a row) cost nothing measurable
// (bench_flash_next_score, 2026-10-08). This kernel looks each key's page up once and stages it
// in 16-byte loads, then runs the same per-block dot (block_dots, block_score): the same bits. Its
// grid is the same, capped at kDecodeScoreCtas a row; each CTA strides over its row's visible
// blocks (read on the device) a tile at a time, so a larger bound needs no more CTAs. (A grid of
// 128 a row was ~1.3x slower than the uncapped one at 32,768 blocks and more.)
constexpr int32_t kDecodeScoreCtas = 1024;

__global__ void __launch_bounds__(kBlocksPerScoreCta)
    score_decode_kernel(RowArgs r, Paged paged, const __nv_bfloat16 *q, int32_t heads, float scale, float *scores,
                        int32_t score_stride) {
  extern __shared__ uint32_t smem[];
  __shared__ const uint4 *key_rows[kBlocksPerScoreCta];
  uint32_t *keys = smem;                                    // [64][kKeyPitchWords]
  uint32_t *qs = smem + kBlocksPerScoreCta * kKeyPitchWords;  // [heads][64]
  constexpr int32_t kKeyVectors = kHeadDim * 2 / 16;          // 16-byte loads per key
  pdl::wait();
  pdl::launch_dependents();
  const int32_t local = static_cast<int32_t>(blockIdx.y);
  // A row's scores end at the stride, whatever its position says.
  const int32_t blocks = min((row_position(r, local) + 1) / kCompress, score_stride);
  const int32_t first = static_cast<int32_t>(blockIdx.x) * kBlocksPerScoreCta;
  if (first >= blocks) return;
  const int32_t slot = r.slots[row_seq(r, local)];
  const int tid = static_cast<int>(threadIdx.x);
  for (int i = tid; i < heads * (kHeadDim / 2); i += kBlocksPerScoreCta) {
    qs[i] = reinterpret_cast<const uint32_t *>(q + static_cast<size_t>(local) * heads * kHeadDim)[i];
  }
  float *out = scores + static_cast<size_t>(local) * score_stride;
  for (int32_t b0 = first; b0 < blocks; b0 += static_cast<int32_t>(gridDim.x) * kBlocksPerScoreCta) {
    const int32_t b = b0 + tid;
    if (b < blocks) {
      const int32_t at = b * kCompress;
      const int32_t page = paged.block_tables[static_cast<size_t>(slot) * paged.logical_pages + at / kPageTokens];
      key_rows[tid] = reinterpret_cast<const uint4 *>(
          paged.block_keys + (static_cast<size_t>(page) * kBlocksPerPage + (at % kPageTokens) / kCompress) * kHeadDim);
    } else {
      key_rows[tid] = nullptr;
    }
    __syncthreads();
    for (int i = tid; i < kBlocksPerScoreCta * kKeyVectors; i += kBlocksPerScoreCta) {
      const int jj = i / kKeyVectors, part = i % kKeyVectors;
      const uint4 v = key_rows[jj] != nullptr ? key_rows[jj][part] : make_uint4(0, 0, 0, 0);
      uint32_t *dst = keys + jj * kKeyPitchWords + part * 4;
      dst[0] = v.x;
      dst[1] = v.y;
      dst[2] = v.z;
      dst[3] = v.w;
    }
    __syncthreads();
    if (b < blocks) {
      float acc[1][4];
      block_dots<1, kBlocksPerScoreCta>(qs, keys, tid, acc);
      out[b] = block_score(acc[0], scale);
    }
    __syncthreads();  // the next tile's keys overwrite these
  }
}

// GitHub #978: a verify round's score, up to kRoundScoreRows rows of one lane a tile (`lane_rows` a tile: GitHub
// #986, a call of every lane takes each lane's columns a tile, every_lane). score_kernel<16, 4>
// stages a tile a 4-byte word at a time, each behind its own page lookup: 16 dependent loads of keys and as many
// of queries a thread, which held an eight-row round's score 12 us whatever its context. This one looks each
// key's page up once and has every 16-byte load of keys and queries in flight together, as the decode score
// does, then runs the same per-block dot (block_dots, block_score): the same bits.
constexpr int32_t kRoundScoreRows = 8;
constexpr int32_t kRoundScoreThreads = 256;

__global__ void __launch_bounds__(kRoundScoreThreads)
    score_round_kernel(RowArgs r, Paged paged, const __nv_bfloat16 *q, float scale, float *scores, int32_t score_stride,
                       int32_t lane_rows) {
  constexpr int kHeads = 4;  // check_geometry's
  constexpr int kBlocksPerThread = kRoundScoreRows * kBlocksPerScoreCta / kRoundScoreThreads;
  constexpr int kGroups = kBlocksPerScoreCta / kBlocksPerThread;
  constexpr int kKeyChunks16 = kHeadDim * 2 / 16;            // 16-byte loads per key
  constexpr int kRowChunks16 = kHeads * kHeadDim * 2 / 16;   // ... and per row of queries
  constexpr int kKeyLoads = kBlocksPerScoreCta * kKeyChunks16 / kRoundScoreThreads;
  constexpr int kQueryLoads = kRoundScoreRows * kRowChunks16 / kRoundScoreThreads;
  constexpr int kQueryPitch = kHeads * (kHeadDim / 2) + 1;
  __shared__ const uint4 *key_rows[kBlocksPerScoreCta];
  __shared__ uint32_t keys[kBlocksPerScoreCta * kKeyPitchWords];
  __shared__ uint32_t qs[kRoundScoreRows * kQueryPitch];
  pdl::wait();
  pdl::launch_dependents();
  const int32_t row0 = static_cast<int32_t>(blockIdx.y) * lane_rows;
  const int32_t tile_rows = min(lane_rows, r.rows - row0);
  // Rows of a tile are one lane's consecutive tokens, so the last has the most blocks.
  const int32_t tile_blocks = (row_position(r, row0 + tile_rows - 1) + 1) / kCompress;
  const int32_t b0 = static_cast<int32_t>(blockIdx.x) * kBlocksPerScoreCta;
  if (b0 >= tile_blocks) return;
  const int tid = static_cast<int>(threadIdx.x);
  uint4 qv[kQueryLoads];
#pragma unroll
  for (int i = 0; i < kQueryLoads; ++i) {
    const int c = tid + i * kRoundScoreThreads;
    qv[i] = c / kRowChunks16 < tile_rows
                ? reinterpret_cast<const uint4 *>(q + static_cast<size_t>(row0) * kHeads * kHeadDim)[c]
                : make_uint4(0, 0, 0, 0);
  }
  if (tid < kBlocksPerScoreCta) {
    const int32_t b = b0 + tid;
    const uint4 *at = nullptr;
    if (b < tile_blocks) {
      const int32_t first = b * kCompress;
      const int32_t slot = r.slots[row_seq(r, row0)];
      const int32_t page = paged.block_tables[static_cast<size_t>(slot) * paged.logical_pages + first / kPageTokens];
      at = reinterpret_cast<const uint4 *>(
          paged.block_keys + (static_cast<size_t>(page) * kBlocksPerPage + (first % kPageTokens) / kCompress) * kHeadDim);
    }
    key_rows[tid] = at;
  }
  __syncthreads();
  uint4 kv[kKeyLoads];
#pragma unroll
  for (int i = 0; i < kKeyLoads; ++i) {
    const int c = tid + i * kRoundScoreThreads;
    const uint4 *row = key_rows[c / kKeyChunks16];
    kv[i] = row != nullptr ? row[c % kKeyChunks16] : make_uint4(0, 0, 0, 0);
  }
  const auto put = [](uint32_t *dst, const uint4 &v) {
    dst[0] = v.x;
    dst[1] = v.y;
    dst[2] = v.z;
    dst[3] = v.w;
  };
#pragma unroll
  for (int i = 0; i < kQueryLoads; ++i) {
    const int c = tid + i * kRoundScoreThreads;
    put(qs + c / kRowChunks16 * kQueryPitch + c % kRowChunks16 * 4, qv[i]);
  }
#pragma unroll
  for (int i = 0; i < kKeyLoads; ++i) {
    const int c = tid + i * kRoundScoreThreads;
    put(keys + c / kKeyChunks16 * kKeyPitchWords + c % kKeyChunks16 * 4, kv[i]);
  }
  __syncthreads();

  const int rr = tid % kRoundScoreRows, group = tid / kRoundScoreRows;
  if (rr >= tile_rows) return;
  float acc[kBlocksPerThread][4];
  block_dots<kBlocksPerThread, kGroups>(qs + rr * kQueryPitch, keys, group, acc);
  const int32_t blocks = (row_position(r, row0 + rr) + 1) / kCompress;
  float *out = scores + static_cast<size_t>(row0 + rr) * score_stride;
#pragma unroll
  for (int k = 0; k < kBlocksPerThread; ++k) {
    const int32_t b = b0 + group + k * kGroups;
    if (b < blocks) out[b] = block_score(acc[k], scale);
  }
}

// GitHub #931: a prompt chunk's scores on the tensor cores. The products q_h . k over a call's
// rows and their lane's complete blocks are one matrix product per head, [rows x 128] by [128 x
// blocks], which this kernel runs on BF16 m16n8k16 MMAs with fp32 accumulation (a form sm_80,
// sm_86, sm_89 and sm_120 all hold), k ascending in steps of 16; the epilogue is block_score's,
// sum_h relu in head order times the scale. A CTA holds its tile's rows' four queries in shared
// memory (1 KiB a row) and walks a span of key stages of kBlocks blocks, double-buffered with
// cp.async; each warp multiplies 16 rows by kWarpBlocks blocks (one or two n8 tiles) for the four
// heads. GitHub #950, round 2: the tile is a template (launch_plan.h kIndexerScoreTile; the plan
// picks the card's), #931's 64 x 32 (8 warps), 64 x 64 (16 warps, one 96 KiB CTA an SM) or 32 x 32
// (8 warps of 16 x 8 blocks, 48 KiB, two an SM). Every (row, block) score is the same chain of
// instructions wherever its row and block sit in a tile, a wave or a grid -- a row's place in its
// m16 fragment and a block's in its n8 fragment are the same in every tile, rows and stages starting
// at multiples of 16 and 8 -- so a prompt's scores do not depend on its cut, its tile or the card's
// SM count; they are not score_kernel's bits (another order of the sums). Shared-memory rows are 1 KiB
// (queries) and 256 bytes (keys), so each 16-byte chunk is XOR-swizzled by the row's low three bits:
// the eight rows one ldmatrix reads hit eight distinct bank groups. A key stage looks up a page only
// for blocks below its row tile's last row's count, zero-filling the rest.
constexpr int32_t kMmaHeads = 4;  // check_geometry's
constexpr int32_t kRowChunks = kMmaHeads * kHeadDim / 8;  // 16-byte chunks of a row's queries
constexpr int32_t kKeyChunks = kHeadDim / 8;              // of a block key

template <int kRows, int kBlocks, int kWarpBlocks>
struct MmaTile {
  static constexpr int kWarpsM = kRows / 16;
  static constexpr int kThreads = kWarpsM * (kBlocks / kWarpBlocks) * 32;
  static constexpr int kNt = kWarpBlocks / 8;  // n8 tiles a warp
  static constexpr int kPages = kBlocks / kBlocksPerPage;
  static constexpr int kQBytes = kRows * kRowChunks * 16;
  static constexpr int kStageBytes = kBlocks * kKeyChunks * 16;
  static constexpr int kSmem = kQBytes + 2 * kStageBytes;
  static_assert(kSmem <= 99 * 1024, "the prompt score's shared memory, within sm_86, sm_89 and sm_120's 99 KiB");
  static_assert(kNt == 1 || kNt == 2, "a warp multiplies one or two n8 tiles");
};

// The plan's tiles (launch_plan.h), each a form of score_mma_kernel below.
template <int kTile, int kRows, int kBlocks, int kWarpBlocks, bool kOverlap>
constexpr bool tile_is() {
  constexpr launch_plan::IndexerScoreTile t = launch_plan::kIndexerScoreTile[kTile];
  return t.rows == kRows && t.blocks == kBlocks && t.warp_blocks == kWarpBlocks && t.overlap == kOverlap &&
         launch_plan::indexer_score_threads(t) == MmaTile<kRows, kBlocks, kWarpBlocks>::kThreads &&
         launch_plan::indexer_score_smem(t) == MmaTile<kRows, kBlocks, kWarpBlocks>::kSmem;
}
static_assert(tile_is<launch_plan::kIndexerScoreTile64x32, 64, 32, 16, false>() &&
                  tile_is<launch_plan::kIndexerScoreTile64x64, 64, 64, 16, false>() &&
                  tile_is<launch_plan::kIndexerScoreTile32x32, 32, 32, 8, false>() &&
                  tile_is<launch_plan::kIndexerScoreTile64x32Overlapped, 64, 32, 16, true>() &&
                  launch_plan::kIndexerScoreTiles == 4,
              "the prompt score's forms are launch_plan.h's tiles");

__device__ __forceinline__ uint32_t q_chunk(int row, int chunk) {
  return static_cast<uint32_t>((row * kRowChunks + (chunk ^ (row & 7))) * 16);
}
__device__ __forceinline__ uint32_t key_chunk(int block, int chunk) {
  return static_cast<uint32_t>((block * kKeyChunks + (chunk ^ (block & 7))) * 16);
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void *src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait_one() { asm volatile("cp.async.wait_group 1;\n" ::); }

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// A key stage's pages (GitHub #950: read a stage before its keys, so the page table's latency hides
// behind the products): the physical pages of its kPages logical pages, -1 for a page past `blocks`
// (never looked up).
template <int kPages>
struct StagePages {
  int32_t page[kPages];
};
template <int kPages>
__device__ __forceinline__ StagePages<kPages> stage_pages(const Paged &paged, int32_t slot, int32_t stage,
                                                          int32_t blocks) {
  StagePages<kPages> p;
#pragma unroll
  for (int h = 0; h < kPages; ++h) {
    const int32_t logical = stage * kPages + h;
    p.page[h] = logical * kBlocksPerPage < blocks
                    ? paged.block_tables[static_cast<size_t>(slot) * paged.logical_pages + logical]
                    : -1;
  }
  return p;
}

// Key stage `stage` of a row tile's walk (blocks stage * kBlocks ..) into `dst`, from its pages; blocks
// at or past `blocks` are zero-filled. Step `it` of a thread copies chunk it * kThreads + its index, in
// page it * kThreads / 256 + its index / 256 (a page's 16 keys are 256 chunks): each page read by a
// constant index, so that the pages stay in registers.
template <int kBlocks, int kThreads, int kPages>
__device__ __forceinline__ void load_stage(const Paged &paged, const StagePages<kPages> &pages, int32_t stage,
                                           int32_t blocks, uint32_t dst) {
  constexpr int kPageChunks = kBlocksPerPage * kKeyChunks;
  static_assert(kThreads % kPageChunks == 0 && kThreads <= 2 * kPageChunks && kBlocks * kKeyChunks % kThreads == 0,
                "a step of a stage's copy covers one or two whole pages");
  const int tid = static_cast<int>(threadIdx.x);
#pragma unroll
  for (int it = 0; it < kBlocks * kKeyChunks / kThreads; ++it) {
    const int i = it * kThreads + tid;
    const int jj = i / kKeyChunks, chunk = i % kKeyChunks;
    const int32_t b = stage * kBlocks + jj;
    const bool valid = b < blocks;
    constexpr int kSpan = kThreads / kPageChunks;  // pages a step
    const int32_t page = kSpan == 1 || tid < kPageChunks ? pages.page[it * kSpan] : pages.page[it * kSpan + kSpan - 1];
    const __nv_bfloat16 *src = paged.block_keys;
    if (valid) src += (static_cast<size_t>(page) * kBlocksPerPage + b % kBlocksPerPage) * kHeadDim + chunk * 8;
    cp_async16(dst + key_chunk(jj, chunk), src, valid);
  }
}

__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }

// One stage's MMAs: acc[h][nt] = the stage's keys (`keys`, kWarpBlocks blocks a warp) against the tile's
// queries, the four heads, k ascending in steps of 16 from zero. `between(ks)` runs after k step ks's MMAs
// (round 2's overlapped form puts the stage before's epilogue there). Fragments double-buffered across the
// k steps: step ks + 1's are read from shared memory before step ks's MMAs issue (the asm statements keep
// their source order), so a read's latency hides behind the MMAs before it.
template <int kNt, int kWarpBlocks, class Between>
__device__ __forceinline__ void stage_products(float (&acc)[kMmaHeads][kNt][4], uint32_t q_smem, uint32_t keys, int wm,
                                               int wn, int lane, Between between) {
#pragma unroll
  for (int h = 0; h < kMmaHeads; ++h)
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[h][nt][i] = 0.0F;
  uint32_t a[2][kMmaHeads][4], b[2][2 * kNt];  // b: kNt n8 tiles of k16, blocks wn * kWarpBlocks + 0..7, 8..15
  const auto fragments = [&](int ks, int buf) {
    if constexpr (kNt == 2) {
      ldmatrix_x4(b[buf], keys + key_chunk(wn * 16 + (lane >> 4) * 8 + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
    } else {
      ldmatrix_x2(b[buf], keys + key_chunk(wn * 8 + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
    }
#pragma unroll
    for (int h = 0; h < kMmaHeads; ++h) {
      ldmatrix_x4(a[buf][h], q_smem + q_chunk(wm * 16 + (lane & 15), h * kKeyChunks + 2 * ks + (lane >> 4)));
    }
  };
  fragments(0, 0);
#pragma unroll
  for (int ks = 0; ks < kHeadDim / 16; ++ks) {
    if (ks + 1 < kHeadDim / 16) fragments(ks + 1, (ks + 1) & 1);
#pragma unroll
    for (int h = 0; h < kMmaHeads; ++h) {
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) mma_bf16(acc[h][nt], a[ks & 1][h], b[ks & 1][2 * nt], b[ks & 1][2 * nt + 1]);
    }
    between(ks);
  }
}

// One piece of a stage's epilogue (n8 tile nt, fragment rows half): its scores, sum_h relu in head order
// times the scale, stored for the blocks below each row's count.
template <int kNt, int kBlocks, int kWarpBlocks>
__device__ __forceinline__ void stage_scores(const float (&acc)[kMmaHeads][kNt][4], int nt, int half, int32_t stage,
                                             int wn, int lane, float scale, const int32_t (&row_blocks)[2],
                                             float *const (&out)[2], const bool (&paired)[2]) {
  const int32_t b0 = stage * kBlocks + wn * kWarpBlocks + nt * 8 + (lane & 3) * 2;  // even
  float score[2];
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    float heads[4];
#pragma unroll
    for (int h = 0; h < kMmaHeads; ++h) heads[h] = acc[h][nt][half * 2 + e];
    score[e] = block_score(heads, scale);
  }
  if (paired[half] && b0 + 1 < row_blocks[half]) {
    *reinterpret_cast<float2 *>(out[half] + b0) = make_float2(score[0], score[1]);
  } else {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      if (b0 + e < row_blocks[half]) out[half][b0 + e] = score[e];
    }
  }
}

// kOverlap (GitHub #950, round 2): the stage loop overlapped. #950's `pipe` mode found the tensor pipe
// taking this kernel's MMA stream, its fragments read from shared memory, at 99% of its peak, while the
// kernel kept it 78% busy; at each stage's end every warp waits for its last MMAs (the epilogue reads
// them), writes its scores and meets two barriers. The overlapped form keeps two sets of accumulators:
// stage s's MMAs issue with stage s - 1's epilogue placed between their k steps, one barrier a stage
// (after it, the next stage's keys load into the buffer the stage before read), and the keys' copy is
// waited for in full at the next stage (one group in flight). On the RTX 5090 it took the pipe to 82%,
// 3.4% of the score's time at ~254,000 tokens. The rest (~880 cycles a 32-block stage above the products'
// 4,096 at a ~254,000-token wave), by #950's ladder (the bench's `pipe` mode: this loop rebuilt one element
// at a time), lies in the next stage's copy issued between the barrier and the first products, the barrier
// with the epilogue, the wave's memory traffic, and each walk's prologue, tail and launch: none of them most.
template <int kRows, int kBlocks, int kWarpBlocks, bool kOverlap>
__global__ void __launch_bounds__(MmaTile<kRows, kBlocks, kWarpBlocks>::kThreads)
    score_mma_kernel(RowArgs r, Paged paged, const __nv_bfloat16 *q, float scale, float *scores, int32_t score_stride,
                     int32_t span) {
#if !IGNIS_F32_ACCUMULATE_MMA
  __trap();  // below compute capability 12.0 the prompt route refuses (mma_plan, full_rate.h)
#else
  using T = MmaTile<kRows, kBlocks, kWarpBlocks>;
  constexpr int kNt = T::kNt;
  extern __shared__ __align__(128) uint8_t mma_smem[];
  const uint32_t base = static_cast<uint32_t>(__cvta_generic_to_shared(mma_smem));
  const uint32_t q_smem = base;
  const uint32_t stage_smem = base + T::kQBytes;  // two stages, kStageBytes apart

  const int32_t row0 = static_cast<int32_t>(blockIdx.y) * kRows;
  const int32_t tile_rows = min(kRows, r.rows - row0);
  // Rows of a tile are one lane's consecutive tokens, so the last has the most blocks.
  const int32_t tile_blocks = (row_position(r, row0 + tile_rows - 1) + 1) / kCompress;
  const int32_t stages = (tile_blocks + kBlocks - 1) / kBlocks;
  const int32_t first = static_cast<int32_t>(blockIdx.x) * span;
  const int32_t end = min(first + span, stages);
  if (first >= end) return;
  const int32_t slot = r.slots[row_seq(r, row0)];

  for (int i = static_cast<int>(threadIdx.x); i < kRows * kRowChunks; i += T::kThreads) {
    const int rr = i / kRowChunks, chunk = i % kRowChunks;
    const bool valid = rr < tile_rows;
    cp_async16(q_smem + q_chunk(rr, chunk), q + (static_cast<size_t>(row0 + (valid ? rr : 0)) * kRowChunks + chunk) * 8,
               valid);
  }
  load_stage<kBlocks, T::kThreads>(paged, stage_pages<T::kPages>(paged, slot, first, tile_blocks), first, tile_blocks,
                                   stage_smem);
  cp_async_commit();
  if (!kOverlap && first + 1 < end) {
    load_stage<kBlocks, T::kThreads>(paged, stage_pages<T::kPages>(paged, slot, first + 1, tile_blocks), first + 1,
                                     tile_blocks, stage_smem + T::kStageBytes);
  }
  if (!kOverlap) cp_async_commit();

  const int lane = static_cast<int>(threadIdx.x & 31);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  const int wm = warp % T::kWarpsM, wn = warp / T::kWarpsM;
  // The two rows this lane's accumulators hold (fragment rows lane / 4 and lane / 4 + 8), and
  // whether their score rows take a block pair in one 8-byte store (the row starts 8-byte aligned).
  int32_t row_blocks[2];
  float *out[2];
  bool paired[2];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int32_t local = row0 + wm * 16 + lane / 4 + half * 8;
    const bool here = local < row0 + tile_rows;
    row_blocks[half] = here ? (row_position(r, local) + 1) / kCompress : 0;
    out[half] = scores + static_cast<size_t>(here ? local : row0) * score_stride;
    paired[half] = (reinterpret_cast<uintptr_t>(out[half]) & 7) == 0;
  }
  const auto no_pages = [] {
    StagePages<T::kPages> p;
#pragma unroll
    for (int h = 0; h < T::kPages; ++h) p.page[h] = -1;
    return p;
  };

  if constexpr (!kOverlap) {
    for (int32_t stage = first; stage < end; ++stage) {
      const uint32_t keys = stage_smem + static_cast<uint32_t>((stage - first) & 1) * T::kStageBytes;
      // The pages of the stage this iteration loads after its products, read before them.
      StagePages<T::kPages> ahead = no_pages();
      if (stage + 2 < end) ahead = stage_pages<T::kPages>(paged, slot, stage + 2, tile_blocks);
      cp_async_wait_one();
      __syncthreads();
      float acc[kMmaHeads][kNt][4];
      stage_products<kNt, kWarpBlocks>(acc, q_smem, keys, wm, wn, lane, [](int) {});
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          stage_scores<kNt, kBlocks, kWarpBlocks>(acc, nt, half, stage, wn, lane, scale, row_blocks, out, paired);
        }
      }
      __syncthreads();  // every warp is done with this stage's keys
      // GitHub #950, round 2: the compiler computed the ahead pages' addresses next to their loads, at the
      // top of the iteration, which waited out the page table's latency there (#950's Nsight: 5% of the
      // score's samples); the pages pass through here, after the products, before any use.
#pragma unroll
      for (int h = 0; h < T::kPages; ++h) asm volatile("" : "+r"(ahead.page[h]));
      if (stage + 2 < end) load_stage<kBlocks, T::kThreads>(paged, ahead, stage + 2, tile_blocks, keys);
      cp_async_commit();
    }
  } else {
    float acc[2][kMmaHeads][kNt][4];
    // The pages of the stage the next step loads, read a step before (their use behind the fence below).
    StagePages<T::kPages> next = no_pages();
    if (first + 1 < end) next = stage_pages<T::kPages>(paged, slot, first + 1, tile_blocks);
    // Step `stage` (accumulators kP): its keys waited for, the next stage's copy issued into the buffer the
    // stage before read, its products with the stage before's epilogue between their k steps.
    const auto step = [&](auto parity, int32_t stage) {
      constexpr int kP = decltype(parity)::value;
      cp_async_wait_all();
      __syncthreads();  // the stage's keys are in; every warp is done reading the stage before's
#pragma unroll
      for (int h = 0; h < T::kPages; ++h) asm volatile("" : "+r"(next.page[h]));
      if (stage + 1 < end) {
        load_stage<kBlocks, T::kThreads>(paged, next, stage + 1, tile_blocks,
                                         stage_smem + static_cast<uint32_t>((stage + 1 - first) & 1) * T::kStageBytes);
      }
      cp_async_commit();
      next = no_pages();
      if (stage + 2 < end) next = stage_pages<T::kPages>(paged, slot, stage + 2, tile_blocks);
      const bool before = stage > first;
      const uint32_t keys = stage_smem + static_cast<uint32_t>((stage - first) & 1) * T::kStageBytes;
      stage_products<kNt, kWarpBlocks>(acc[kP], q_smem, keys, wm, wn, lane, [&](int ks) {
        // The stage before's epilogue, a piece after every other k step.
        constexpr int kPieces = 2 * kNt, kEvery = (kHeadDim / 16) / kPieces;
        if (before && ks % kEvery == kEvery - 1) {
          const int piece = ks / kEvery;
          stage_scores<kNt, kBlocks, kWarpBlocks>(acc[1 - kP], piece / 2, piece % 2, stage - 1, wn, lane, scale,
                                                  row_blocks, out, paired);
        }
      });
    };
    int32_t stage = first;
    for (; stage + 1 < end; stage += 2) {
      step(std::integral_constant<int, 0>{}, stage);
      step(std::integral_constant<int, 1>{}, stage + 1);
    }
    if (stage < end) step(std::integral_constant<int, 0>{}, stage);
    // The last stage's epilogue.
    const int last = (end - 1 - first) & 1;
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        if (last == 0) {
          stage_scores<kNt, kBlocks, kWarpBlocks>(acc[0], nt, half, end - 1, wn, lane, scale, row_blocks, out, paired);
        } else {
          stage_scores<kNt, kBlocks, kWarpBlocks>(acc[1], nt, half, end - 1, wn, lane, scale, row_blocks, out, paired);
        }
      }
    }
  }
#endif
}

using MmaKernel = void (*)(RowArgs, Paged, const __nv_bfloat16 *, float, float *, int32_t, int32_t);
constexpr MmaKernel kMmaKernels[launch_plan::kIndexerScoreTiles] = {
    score_mma_kernel<64, 32, 16, false>, score_mma_kernel<64, 64, 16, false>, score_mma_kernel<32, 32, 8, false>,
    score_mma_kernel<64, 32, 16, true>};

// The prompt score's launch on the current device: the card's record (GitHub #955), its tile
// (launch_plan.h indexer_score_tile) and the CTAs one SM holds of each tile, read (and each form's
// shared-memory attribute set) once per device that runs the route (full_rate.h: compute capability
// 12.0 and up, outside the full-rate rule).
struct MmaPlan {
  launch_plan::DeviceRecord card;
  int32_t tile = 0;
  int32_t ctas_per_sm[launch_plan::kIndexerScoreTiles] = {};
  bool ready = false;
};

constexpr int kMaxDevices = 64;
std::mutex g_mma_plan_mutex;
MmaPlan g_mma_plans[kMaxDevices];

Status mma_plan(MmaPlan *out) {
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= kMaxDevices) {
    return "indexer: no current CUDA device for the prompt score";
  }
  std::lock_guard<std::mutex> lock(g_mma_plan_mutex);
  MmaPlan &p = g_mma_plans[device];
  if (!p.ready) {
    launch_plan::DeviceRecord card;
    if (launch_plan::device_record(device, &card) != nullptr) {
      return "indexer: the card does not say its compute capability";
    }
    // GitHub #926, the full-rate rule: an RTX 30 or RTX 40 card runs the fp32 accumulator at half rate,
    // and the load leaves its prompt chunks on the CUDA cores' route (program.cu finish_load).
    if (!ignis::full_rate::f32_accumulate(card.major)) {
      return "indexer: the prompt score on the tensor cores runs from compute capability 12.0 (the full-rate "
             "rule); this card scores on the CUDA cores";
    }
    MmaPlan plan;
    plan.card = card;
    plan.tile = launch_plan::indexer_score_tile(card);
    for (int t = 0; t < launch_plan::kIndexerScoreTiles; ++t) {
      const launch_plan::IndexerScoreTile &tile = launch_plan::kIndexerScoreTile[t];
      const int smem = launch_plan::indexer_score_smem(tile);
      int ctas = 0;
      if (cudaFuncSetAttribute(kMmaKernels[t], cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess &&
          cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas, kMmaKernels[t], launch_plan::indexer_score_threads(tile),
                                                        smem) == cudaSuccess) {
        plan.ctas_per_sm[t] = ctas;
      }
      (void)cudaGetLastError();  // a tile this card cannot hold is refused at its launch, not here
    }
    if (plan.ctas_per_sm[plan.tile] <= 0) return "indexer: the prompt score does not fit this card's multiprocessors";
    plan.ready = true;
    p = plan;
  }
  *out = p;
  return nullptr;
}

// The prompt route takes a call whose rows stay in one lane: a prompt chunk's (any width), never a
// decode call's rows across lanes.
bool mma_route(const Batch &batch) { return batch.indexer_mma && (batch.tokens > 1 || batch.lanes == 1); }

// GitHub #986: whether rows row_begin .. row_begin + rows - 1 are every lane of a verify call of several lanes,
// each of at most the round score's tile of columns: select() scores and selects them in one launch a stage, a
// score tile a lane, where it took a launch a stage for each lane. The same scores and tokens.
bool every_lane(const Batch &batch, int32_t row_begin, int32_t rows) {
  return batch.verify != nullptr && batch.lanes > 1 && batch.tokens > 1 && batch.tokens <= kRoundScoreRows &&
         !mma_route(batch) && row_begin == 0 && rows == batch.rows();
}

// A score's radix key: scores are >= 0, so their bits order like their values; -0 and NaN count
// as 0.
__device__ __forceinline__ uint32_t score_key(float s) { return s > 0.0F ? __float_as_uint(s) : 0U; }

// Exclusive prefix count of `flag` over the CTA (thread order), and the CTA's total.
__device__ __forceinline__ int cta_exclusive_count(bool flag, int *warp_totals, int *total) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const unsigned ballot = __ballot_sync(0xFFFFFFFFu, flag);
  const int in_warp = __popc(ballot & ((1U << lane) - 1U));
  if (lane == 0) warp_totals[warp] = __popc(ballot);
  __syncthreads();
  int before = 0, all = 0;
  for (int w = 0; w < kSelectThreads / 32; ++w) {
    const int t = warp_totals[w];
    before += w < warp ? t : 0;
    all += t;
  }
  __syncthreads();
  *total = all;
  return before + in_warp;
}

struct SelectArgs {
  RowArgs r;
  const float *scores;
  int32_t score_stride;
  int32_t block_topk;
  int32_t width;
  int32_t unused = 0;  // padding, written: every byte of a captured node is the call's (spec #954)
  int32_t *tokens;  // at the batch's global rows
  int32_t *counts;
  int32_t *paths;  // GitHub #950: the one-read select's rows by SelectPath; null where nobody counts them
};
static_assert(std::has_unique_object_representations_v<SelectArgs>,
              "no padding in a launch argument: every byte of a captured node is the call's");

// The five passes: four 8-bit digits of the k-th largest key over the row's scores, then the
// selected blocks in index order. A round's and a verify pass's select, and the one read's oracle.
__global__ void __launch_bounds__(kSelectThreads) select_passes_kernel(SelectArgs a) {
  __shared__ int hist[256];
  __shared__ int warp_totals[kSelectThreads / 32];
  __shared__ uint32_t s_prefix;
  __shared__ int s_remaining;

  pdl::wait();
  const int32_t local = blockIdx.x;
  const int32_t row = a.r.row_begin + local;
  const int32_t visible = row_position(a.r, local) + 1;
  const int32_t blocks = visible / kCompress;
  int32_t *out = a.tokens + static_cast<size_t>(row) * a.width;

  if (blocks <= a.block_topk) {  // every visible token
    for (int t = threadIdx.x; t < a.width; t += kSelectThreads) out[t] = t < visible ? t : -1;
    if (threadIdx.x == 0) a.counts[row] = visible;
    return;
  }

  const float *s = a.scores + static_cast<size_t>(local) * a.score_stride;
  uint32_t prefix = 0, mask = 0;
  int remaining = a.block_topk;  // the rank, among keys matching the prefix, of the k-th largest
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = threadIdx.x; i < 256; i += kSelectThreads) hist[i] = 0;
    __syncthreads();
    for (int32_t b = threadIdx.x; b < blocks; b += kSelectThreads) {
      const uint32_t key = score_key(s[b]);
      if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255U], 1);
    }
    __syncthreads();
    if (threadIdx.x < 32) {  // the digit where the count from the top reaches `remaining`
      const int lane = threadIdx.x;
      int own = 0;  // bins 255 - 8 lane - 7 .. 255 - 8 lane, highest first
#pragma unroll
      for (int k = 0; k < 8; ++k) own += hist[255 - 8 * lane - k];
      int incl = own;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int v = __shfl_up_sync(0xFFFFFFFFu, incl, off);
        if (lane >= off) incl += v;
      }
      const int excl = incl - own;
      if (excl < remaining && remaining <= incl) {
        int cum = excl;
        for (int k = 0; k < 8; ++k) {
          const int bin = 255 - 8 * lane - k;
          if (cum + hist[bin] >= remaining) {
            s_prefix = prefix | (static_cast<uint32_t>(bin) << shift);
            s_remaining = remaining - cum;
            break;
          }
          cum += hist[bin];
        }
      }
    }
    __syncthreads();
    prefix = s_prefix;
    remaining = s_remaining;
    mask |= 255U << shift;
    __syncthreads();
  }
  // prefix is the k-th largest key; `remaining` of the keys equal to it are taken, lowest first.
  const uint32_t kth = prefix;
  const int take_equal = remaining;
  int taken = 0, equal_seen = 0;
  for (int32_t base = 0; base < blocks; base += kSelectThreads) {
    const int32_t b = base + threadIdx.x;
    const uint32_t key = b < blocks ? score_key(s[b]) : 0U;
    const bool equal = b < blocks && key == kth;
    int equal_total = 0;
    const int equal_before = equal_seen + cta_exclusive_count(equal, warp_totals, &equal_total);
    const bool take = b < blocks && (key > kth || (equal && equal_before < take_equal));
    int take_total = 0;
    const int at = taken + cta_exclusive_count(take, warp_totals, &take_total);
    if (take) {
#pragma unroll
      for (int t = 0; t < kCompress; ++t) out[at * kCompress + t] = b * kCompress + t;
    }
    taken += take_total;
    equal_seen += equal_total;
  }
  const int32_t tail = visible - blocks * kCompress;
  const int32_t count = a.block_topk * kCompress + tail;
  for (int t = threadIdx.x; t < a.width; t += kSelectThreads) {
    if (t >= a.block_topk * kCompress) out[t] = t < count ? blocks * kCompress + (t - a.block_topk * kCompress) : -1;
  }
  if (threadIdx.x == 0) a.counts[row] = count;
}

// GitHub #950: a prompt chunk's select reads each row's scores once (indexer.h, SelectPath). A row of
// at most kResidentBlocks blocks reads its keys into shared memory and selects there. A longer row
// samples kSamplePieces runs of kSamplePiece consecutive keys over the row (select_sample_block), takes
// as threshold the sample's key that kListTarget of the row's keys should reach, then reads the row
// once, listing each key at or above it (kListCap at most) and counting the nonzero keys by their top
// bits; with block_topk to kListCap listed, the k-th largest is found in the list and the selected
// blocks are written in block order. A row the sample misjudges goes on from those counts
// (select_once_kernel). The blocks selected are select_passes_kernel's: every key above the k-th
// largest, and the lowest blocks among those equal to it.
//
// Round 2 (#950's Nsight with the scores in L2: the row's read 44% of the samples at ~254,000 tokens,
// about 30 instructions a score; the phases around it 45%, a warp's serial digit search with fifteen
// warps waiting at the barrier, the list's four 8-bit passes and a bitonic sort): the read takes a
// score in a load, a compare, a count and a rare append; every digit is found by the whole CTA
// (block_digit); a k-th largest takes three levels of counts (10, 11 and 10 bits), the list's first
// from the read's own counts; the sample's keys stay in registers; and a listed row writes its
// selection in block order from a bitmap of its blocks instead of sorting it.
constexpr int32_t kSelectWarps = kSelectThreads / 32;
constexpr int32_t kListTarget = 1024;
constexpr int32_t kMaxTopk = kSelectThreads;  // the selected blocks: at most one a thread to sort
constexpr int32_t kBitmapWords = kSelectBitmapBlocks / 32;
static_assert(2 * kListCap + kBitmapWords == kResidentBlocks, "the list and the bitmap share the held keys' room");
static_assert(2 * kListCap + kMaxTopk <= kResidentBlocks, "the list and the sorted selection share the held keys' room");
static_assert(kListCap == 4 * kSelectThreads, "a thread picks among four listed keys");
static_assert(kSamplePieces * kSamplePiece == 4 * kSelectThreads, "a thread holds four sampled keys");
// The counts' levels: a key's bits 30..21, 20..10 and 9..0 (a key has 31 bits: scores are >= 0).
constexpr int kLevel0Shift = 21, kLevel1Shift = 10;
constexpr int32_t kLevel0Bins = 1024, kLevel1Bins = 2048, kLevel2Bins = 1024;

struct __align__(16) OneReadShared {
  // held: the row's keys; listed: the list's keys [0, kListCap), their blocks [kListCap, 2 kListCap) and the
  // bitmap of the selected blocks past them (or the sorted selection's room, for a row past the bitmap's).
  uint32_t a[kResidentBlocks];
  uint32_t c0[kLevel0Bins + 4];  // the first level's counts (the sample's, then the read's), the third's; the read's
                                 // zero keys in bin kLevel0Bins, never read (an atomic with no branch)
  uint32_t c1[kLevel1Bins];  // the second level's; the order's scan
  int warp_totals[2 * kSelectWarps];
  uint32_t prefix;
  int remaining, bin_count, listed, picked;
};

// The digit of `kBins` counts (the highest digit first) where the count from the top reaches `remaining`,
// found by the whole CTA: each thread sums its run of kBins / kSelectThreads bins, one scan over the CTA,
// and the thread whose run holds it walks the run. sh.prefix gains the digit at `shift`, sh.remaining
// becomes the rank left inside it and sh.bin_count its count. Two barriers; `remaining` is at least 1 and
// at most the counts' total.
template <int kBins>
__device__ __forceinline__ void block_digit(const uint32_t *counts, uint32_t prefix, int shift, int remaining,
                                            OneReadShared &sh) {
  constexpr int kPer = kBins / kSelectThreads;
  static_assert(kPer == 2 || kPer == 4, "a thread sums two or four bins");
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  const int top = kBins - kPer * tid;  // this thread's bins: top - kPer .. top - 1, highest first
  int c[kPer];
  if constexpr (kPer == 4) {
    const uint4 v = *reinterpret_cast<const uint4 *>(counts + top - 4);
    c[0] = static_cast<int>(v.w), c[1] = static_cast<int>(v.z), c[2] = static_cast<int>(v.y), c[3] = static_cast<int>(v.x);
  } else {
    const uint2 v = *reinterpret_cast<const uint2 *>(counts + top - 2);
    c[0] = static_cast<int>(v.y), c[1] = static_cast<int>(v.x);
  }
  int own = 0;
#pragma unroll
  for (int k = 0; k < kPer; ++k) own += c[k];
  int incl = own;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int v = __shfl_up_sync(0xFFFFFFFFu, incl, off);
    if (lane >= off) incl += v;
  }
  if (lane == 31) sh.warp_totals[warp] = incl;
  __syncthreads();
  int excl = incl - own;
  for (int w = 0; w < warp; ++w) excl += sh.warp_totals[w];
  if (excl < remaining && remaining <= excl + own) {
    int cum = excl;
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
      if (cum < remaining && remaining <= cum + c[k]) {
        sh.prefix = prefix | (static_cast<uint32_t>(top - 1 - k) << shift);
        sh.remaining = remaining - cum;
        sh.bin_count = c[k];
      }
      cum += c[k];
    }
  }
  __syncthreads();
}

// The `rank`-th largest of the `n` keys at `keys` (shared memory), every key at or above it among them,
// in three levels: the first's counts already in sh.c0 (of those keys, or of a set that holds as many of
// them at or above the rank-th: the row's), sh.c1 zero. *kth, how many of the keys equal to it are taken
// (*take: the rank left among them) and how many equal it (*equal); sh.c0 and sh.c1 left holding counts.
__device__ __forceinline__ void keys_kth(const uint32_t *keys, int32_t n, int rank, OneReadShared &sh, uint32_t *kth,
                                         int *take, int *equal) {
  const int tid = static_cast<int>(threadIdx.x);
  block_digit<kLevel0Bins>(sh.c0, 0U, kLevel0Shift, rank, sh);
  uint32_t prefix = sh.prefix;
  int remaining = sh.remaining;
  for (int i = tid; i < kLevel2Bins; i += kSelectThreads) sh.c0[i] = 0U;
  for (int32_t i = tid; i < n; i += kSelectThreads) {
    const uint32_t key = keys[i];
    if ((key >> kLevel0Shift) == (prefix >> kLevel0Shift)) {
      atomicAdd(&sh.c1[(key >> kLevel1Shift) & (kLevel1Bins - 1)], 1U);
    }
  }
  __syncthreads();
  block_digit<kLevel1Bins>(sh.c1, prefix, kLevel1Shift, remaining, sh);
  prefix = sh.prefix;
  remaining = sh.remaining;
  for (int32_t i = tid; i < n; i += kSelectThreads) {
    const uint32_t key = keys[i];
    if ((key >> kLevel1Shift) == (prefix >> kLevel1Shift)) atomicAdd(&sh.c0[key & (kLevel2Bins - 1)], 1U);
  }
  __syncthreads();
  block_digit<kLevel2Bins>(sh.c0, prefix, 0, remaining, sh);
  *kth = sh.prefix;
  *take = sh.remaining;
  *equal = sh.bin_count;
}

// One read: the blocks in index order whose key is above `kth`, then the first `take_equal` equal to it,
// as tokens (select_passes_kernel's last pass).
__device__ void write_in_order(const float *s, int32_t blocks, uint32_t kth, int take_equal, int32_t *out,
                               int *warp_totals) {
  int taken = 0, equal_seen = 0;
  for (int32_t base = 0; base < blocks; base += kSelectThreads) {
    const int32_t b = base + threadIdx.x;
    const uint32_t key = b < blocks ? score_key(s[b]) : 0U;
    const bool equal = b < blocks && key == kth;
    int equal_total = 0;
    const int equal_before = equal_seen + cta_exclusive_count(equal, warp_totals, &equal_total);
    const bool take = b < blocks && (key > kth || (equal && equal_before < take_equal));
    int take_total = 0;
    const int at = taken + cta_exclusive_count(take, warp_totals, &take_total);
    if (take) {
#pragma unroll
      for (int t = 0; t < kCompress; ++t) out[at * kCompress + t] = b * kCompress + t;
    }
    taken += take_total;
    equal_seen += equal_total;
  }
}

// A held row's selection in index order: each warp counts its segment's keys above `kth` and equal to
// it, one scan of the warps' counts, then each warp writes its takes at its place.
__device__ void write_held(const uint32_t *keys, int32_t blocks, uint32_t kth, int take_equal, int32_t *out,
                           OneReadShared &sh) {
  const int lane = static_cast<int>(threadIdx.x & 31), warp = static_cast<int>(threadIdx.x >> 5);
  const unsigned before_lane = (1U << lane) - 1U;
  const int32_t seg = ((blocks + kSelectWarps - 1) / kSelectWarps + 31) / 32 * 32;
  const int32_t lo = min(warp * seg, blocks), hi = min(lo + seg, blocks);
  int above = 0, equal = 0;
  for (int32_t b0 = lo; b0 < hi; b0 += 32) {
    const int32_t b = b0 + lane;
    const uint32_t key = b < hi ? keys[b] : 0U;
    above += __popc(__ballot_sync(0xFFFFFFFFu, b < hi && key > kth));
    equal += __popc(__ballot_sync(0xFFFFFFFFu, b < hi && key == kth));
  }
  if (lane == 0) {
    sh.warp_totals[warp] = above;
    sh.warp_totals[kSelectWarps + warp] = equal;
  }
  __syncthreads();
  int at = 0, equal_seen = 0;
  for (int w = 0; w < warp; ++w) {
    const int e = sh.warp_totals[kSelectWarps + w];
    at += sh.warp_totals[w] + min(max(take_equal - equal_seen, 0), e);
    equal_seen += e;
  }
  for (int32_t b0 = lo; b0 < hi; b0 += 32) {
    const int32_t b = b0 + lane;
    const uint32_t key = b < hi ? keys[b] : 0U;
    const bool is_equal = b < hi && key == kth;
    const unsigned equals = __ballot_sync(0xFFFFFFFFu, is_equal);
    const bool take = (b < hi && key > kth) || (is_equal && equal_seen + __popc(equals & before_lane) < take_equal);
    const unsigned takes = __ballot_sync(0xFFFFFFFFu, take);
    if (take) {
      const int pos = at + __popc(takes & before_lane);
#pragma unroll
      for (int t = 0; t < kCompress; ++t) out[pos * kCompress + t] = b * kCompress + t;
    }
    at += __popc(takes);
    equal_seen += __popc(equals);
  }
}

// A row's keys in one read, each handed to f(key, block): up to the scores' first 16-byte boundary a
// score a thread, then four scores a load, four loads a thread in flight, then the tail.
template <class F>
__device__ __forceinline__ void read_keys(const float *s, int32_t blocks, F f) {
  const auto tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lead = min(blocks, static_cast<int32_t>((16U - (reinterpret_cast<uintptr_t>(s) & 15U)) & 15U) / 4);
  if (tid < lead) f(score_key(s[tid]), tid);
  const int32_t groups = (blocks - lead) / 4;
  const auto *v = reinterpret_cast<const float4 *>(s + lead);
  constexpr int kUnroll = 4;
  for (int32_t base = 0; base < groups; base += kSelectThreads * kUnroll) {
    float4 x[kUnroll];
#pragma unroll
    for (int j = 0; j < kUnroll; ++j) {
      const int32_t g = base + j * kSelectThreads + tid;
      x[j] = g < groups ? v[g] : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    }
#pragma unroll
    for (int j = 0; j < kUnroll; ++j) {
      const int32_t g = base + j * kSelectThreads + tid;
      if (g < groups) {
        const int32_t b = lead + 4 * g;
        f(score_key(x[j].x), b);
        f(score_key(x[j].y), b + 1);
        f(score_key(x[j].z), b + 2);
        f(score_key(x[j].w), b + 3);
      }
    }
  }
  const int32_t done = lead + 4 * groups;
  if (tid < blocks - done) f(score_key(s[done + tid]), done + tid);
}

// A listed key: its place in the list (kListCap at most; past it only counted).
__device__ __forceinline__ void list_key(uint32_t key, int32_t b, OneReadShared &sh) {
  const int at = atomicAdd(&sh.listed, 1);
  if (at < kListCap) {
    sh.a[at] = key;
    sh.a[kListCap + at] = static_cast<uint32_t>(b);
  }
}

// One read listing the row's nonzero keys at or above `t` (keys in sh.a, blocks after kListCap; past
// kListCap only counted); with kCount, the nonzero keys also counted by their top 10 bits into sh.c0.
// sh.listed (and those counts) zeroed by the caller. A score is a load, a compare, a count and, rarely,
// an append (#950, round 2).
template <bool kCount>
__device__ __forceinline__ void list_row(const float *s, int32_t blocks, uint32_t t, OneReadShared &sh) {
  const uint32_t te = max(t, 1U);  // nonzero keys alone
  // A key's bin among the first level's counts; a zero key's is past them.
  const auto bin = [](uint32_t key) { return key != 0U ? key >> kLevel0Shift : static_cast<uint32_t>(kLevel0Bins); };
  const auto one = [&](uint32_t key, int32_t b) {
    if (kCount) atomicAdd(&sh.c0[bin(key)], 1U);
    if (key >= te) list_key(key, b, sh);
  };
  const auto tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lead = min(blocks, static_cast<int32_t>((16U - (reinterpret_cast<uintptr_t>(s) & 15U)) & 15U) / 4);
  if (tid < lead) one(score_key(s[tid]), tid);
  const int32_t groups = (blocks - lead) / 4;
  const auto *v = reinterpret_cast<const float4 *>(s + lead);
  constexpr int kUnroll = 4;
  for (int32_t base = 0; base < groups; base += kSelectThreads * kUnroll) {
    float4 x[kUnroll];
#pragma unroll
    for (int j = 0; j < kUnroll; ++j) {
      const int32_t g = base + j * kSelectThreads + tid;
      x[j] = g < groups ? v[g] : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    }
#pragma unroll
    for (int j = 0; j < kUnroll; ++j) {
      const uint32_t k0 = score_key(x[j].x), k1 = score_key(x[j].y), k2 = score_key(x[j].z), k3 = score_key(x[j].w);
      if (kCount) {  // a padding group past `groups` is four zero keys: counted past the bins
        atomicAdd(&sh.c0[bin(k0)], 1U);
        atomicAdd(&sh.c0[bin(k1)], 1U);
        atomicAdd(&sh.c0[bin(k2)], 1U);
        atomicAdd(&sh.c0[bin(k3)], 1U);
      }
      if (k0 >= te || k1 >= te || k2 >= te || k3 >= te) {
        const int32_t b = lead + 4 * (base + j * kSelectThreads + tid);
        if (k0 >= te) list_key(k0, b, sh);
        if (k1 >= te) list_key(k1, b + 1, sh);
        if (k2 >= te) list_key(k2, b + 2, sh);
        if (k3 >= te) list_key(k3, b + 3, sh);
      }
    }
  }
  const int32_t done = lead + 4 * groups;
  if (tid < blocks - done) one(score_key(s[done + tid]), done + tid);
}

// The sum of every thread's `v` (a barrier before and after).
__device__ __forceinline__ int block_sum(int v, OneReadShared &sh) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sh.warp_totals[threadIdx.x >> 5] = v;
  __syncthreads();
  int all = 0;
  for (int w = 0; w < kSelectWarps; ++w) all += sh.warp_totals[w];
  __syncthreads();
  return all;
}

// The exclusive prefix of every thread's `v` over the CTA in thread order (a barrier).
__device__ __forceinline__ int block_exclusive(int v, OneReadShared &sh) {
  const int lane = static_cast<int>(threadIdx.x & 31), warp = static_cast<int>(threadIdx.x >> 5);
  int incl = v;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int u = __shfl_up_sync(0xFFFFFFFFu, incl, off);
    if (lane >= off) incl += u;
  }
  if (lane == 31) sh.warp_totals[kSelectWarps + warp] = incl;
  __syncthreads();
  int excl = incl - v;
  for (int w = 0; w < warp; ++w) excl += sh.warp_totals[kSelectWarps + w];
  return excl;
}

// The selection of a listed row of `blocks` blocks from its list of `listed` (block_topk .. kListCap)
// keys, which holds every key at or above the k-th largest: that k-th from the list (the first level's
// counts in sh.c0, the row's nonzero keys'; sh.c1 zero), the selected blocks marked in a bitmap of the
// row's blocks (zeroed by the caller), each one's place the bitmap's count below it, written as tokens.
// A row past the bitmap's room sorts its selected blocks (bitonic, a thread each) instead.
__device__ void write_listed(int listed, int k, int32_t blocks, int32_t *out, OneReadShared &sh) {
  uint32_t kth = 0;
  int take_equal = 0, equal = 0;
  keys_kth(sh.a, listed, k, sh, &kth, &take_equal, &equal);
  const int tid = static_cast<int>(threadIdx.x);
  // Whether listed key i is selected: above the k-th, or equal to it among the lowest blocks.
  const auto picked_at = [&](int i) {
    const uint32_t key = sh.a[i], block = sh.a[kListCap + i];
    if (key != kth) return key > kth;
    if (equal == take_equal) return true;
    int lower = 0;  // the lowest blocks among the keys equal to the k-th
    for (int j = 0; j < listed; ++j) lower += sh.a[j] == kth && sh.a[kListCap + j] < block;
    return lower < take_equal;
  };
  const int32_t words = (blocks + 31) / 32;
  if (words <= kBitmapWords) {
    uint32_t *bits = sh.a + 2 * kListCap;
    int32_t mine[kListCap / kSelectThreads];
#pragma unroll
    for (int j = 0; j < kListCap / kSelectThreads; ++j) {
      const int i = tid + j * kSelectThreads;
      mine[j] = -1;
      if (i < listed && picked_at(i)) {
        mine[j] = static_cast<int32_t>(sh.a[kListCap + i]);
        atomicOr(&bits[mine[j] >> 5], 1U << (mine[j] & 31));
      }
    }
    __syncthreads();
    // Each thread's run of `per` words: its selected blocks' count, the CTA's scan of them.
    const int32_t per = (words + kSelectThreads - 1) / kSelectThreads;
    const int32_t w0 = min(tid * per, words), w1 = min(w0 + per, words);
    int own = 0;
    for (int32_t w = w0; w < w1; ++w) own += __popc(bits[w]);
    sh.c1[tid] = static_cast<uint32_t>(block_exclusive(own, sh));
    __syncthreads();
#pragma unroll
    for (int j = 0; j < kListCap / kSelectThreads; ++j) {
      const int32_t b = mine[j];
      if (b < 0) continue;
      const int32_t w = b >> 5, owner = w / per;
      int at = static_cast<int>(sh.c1[owner]) + __popc(bits[w] & ((1U << (b & 31)) - 1U));
      for (int32_t u = owner * per; u < w; ++u) at += __popc(bits[u]);
#pragma unroll
      for (int t = 0; t < kCompress; ++t) out[at * kCompress + t] = b * kCompress + t;
    }
    return;
  }
  uint32_t *picked = sh.a + 2 * kListCap;
  if (tid == 0) sh.picked = 0;
  __syncthreads();
  for (int i = tid; i < listed; i += kSelectThreads) {
    if (picked_at(i)) picked[atomicAdd(&sh.picked, 1)] = sh.a[kListCap + i];
  }
  __syncthreads();
  uint32_t v = tid < k ? picked[tid] : 0xFFFFFFFFU;
  for (int size = 2; size <= kMaxTopk; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      uint32_t other;
      if (stride >= 32) {
        __syncthreads();
        picked[tid] = v;
        __syncthreads();
        other = picked[tid ^ stride];
      } else {
        other = __shfl_xor_sync(0xFFFFFFFFu, v, stride);
      }
      v = ((tid & stride) == 0) == ((tid & size) == 0) ? min(v, other) : max(v, other);
    }
  }
  if (tid < k) {
#pragma unroll
    for (int t = 0; t < kCompress; ++t) out[tid * kCompress + t] = static_cast<int32_t>(v) * kCompress + t;
  }
}

__global__ void __launch_bounds__(kSelectThreads, 2) select_once_kernel(SelectArgs a) {
  pdl::wait();
  __shared__ OneReadShared sh;
  const int32_t local = blockIdx.x;
  const int32_t row = a.r.row_begin + local;
  const int32_t visible = row_position(a.r, local) + 1;
  const int32_t blocks = visible / kCompress;
  int32_t *out = a.tokens + static_cast<size_t>(row) * a.width;
  if (blocks <= a.block_topk) {  // every visible token
    for (int t = threadIdx.x; t < a.width; t += kSelectThreads) out[t] = t < visible ? t : -1;
    if (threadIdx.x == 0) a.counts[row] = visible;
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const float *s = a.scores + static_cast<size_t>(local) * a.score_stride;
  const int k = a.block_topk;
  int path = kSelectResident, misjudged = -1;
  for (int i = tid; i < kLevel0Bins; i += kSelectThreads) sh.c0[i] = 0U;
  for (int i = tid; i < kLevel1Bins; i += kSelectThreads) sh.c1[i] = 0U;
  if (blocks <= kResidentBlocks) {
    __syncthreads();
    read_keys(s, blocks, [&](uint32_t key, int32_t b) {
      sh.a[b] = key;
      atomicAdd(&sh.c0[key >> kLevel0Shift], 1U);
    });
    __syncthreads();
    uint32_t kth = 0;
    int take_equal = 0, equal = 0;
    keys_kth(sh.a, blocks, k, sh, &kth, &take_equal, &equal);
    write_held(sh.a, blocks, kth, take_equal, out, sh);
  } else {
    const int32_t words = (blocks + 31) / 32;
    if (words <= kBitmapWords) {
      for (int32_t i = tid; i < words; i += kSelectThreads) sh.a[2 * kListCap + i] = 0U;
    }
    if (tid == 0) sh.listed = 0;
    // The sample, four keys a thread, kept in registers.
    const int32_t pieces = select_sample_pieces(blocks);
    const int32_t sampled = pieces * kSamplePiece;
    uint32_t sample[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int32_t i = tid + j * kSelectThreads;
      sample[j] = i < sampled ? score_key(s[select_sample_block(i / kSamplePiece, pieces, blocks) + i % kSamplePiece]) : 0U;
    }
    __syncthreads();
    // The threshold: the m-th largest sampled key to its top 21 bits (the first two levels' digits), m
    // aimed at kListTarget keys of the row.
    const int m = max(1, static_cast<int>(static_cast<int64_t>(sampled) * kListTarget / blocks));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (tid + j * kSelectThreads < sampled) atomicAdd(&sh.c0[sample[j] >> kLevel0Shift], 1U);
    }
    __syncthreads();
    block_digit<kLevel0Bins>(sh.c0, 0U, kLevel0Shift, m, sh);
    uint32_t t = sh.prefix;
    const int rank = sh.remaining;
    for (int i = tid; i < kLevel0Bins; i += kSelectThreads) sh.c0[i] = 0U;  // the read's counts
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (tid + j * kSelectThreads < sampled && (sample[j] >> kLevel0Shift) == (t >> kLevel0Shift)) {
        atomicAdd(&sh.c1[(sample[j] >> kLevel1Shift) & (kLevel1Bins - 1)], 1U);
      }
    }
    __syncthreads();
    block_digit<kLevel1Bins>(sh.c1, t, kLevel1Shift, rank, sh);
    t = sh.prefix;
    for (int i = tid; i < kLevel1Bins; i += kSelectThreads) sh.c1[i] = 0U;
    // The read: the list, and the first level's counts.
    list_row<true>(s, blocks, t, sh);
    __syncthreads();
    const int listed = sh.listed;
    if (listed >= k && listed <= kListCap) {
      path = kSelectListed;
      write_listed(listed, k, blocks, out, sh);
    } else {
      misjudged = listed < k ? kSelectUnderflow : kSelectOverflow;
      int counted = 0;  // the nonzero keys: the first level's counts
      for (int i = tid; i < kLevel0Bins; i += kSelectThreads) counted += static_cast<int>(sh.c0[i]);
      const int nonzero = block_sum(counted, sh);
      if (nonzero < k) {  // the k-th largest key is 0: every nonzero key, then the lowest zero keys
        path = kSelectZeroKth;
        write_in_order(s, blocks, 0U, k - nonzero, out, sh.warp_totals);
      } else {
        block_digit<kLevel0Bins>(sh.c0, 0U, kLevel0Shift, k, sh);
        uint32_t prefix = sh.prefix;
        int remaining = sh.remaining;
        if (k - remaining + sh.bin_count <= kListCap) {  // one more read lists the keys at or above the prefix
          path = kSelectListLevel1;
          if (tid == 0) sh.listed = 0;
          __syncthreads();
          list_row<false>(s, blocks, prefix, sh);
          __syncthreads();
          write_listed(sh.listed, k, blocks, out, sh);
        } else {  // one more read: the second level's counts among the keys matching the prefix
          read_keys(s, blocks, [&](uint32_t key, int32_t) {
            if (key != 0U && (key >> kLevel0Shift) == (prefix >> kLevel0Shift)) {
              atomicAdd(&sh.c1[(key >> kLevel1Shift) & (kLevel1Bins - 1)], 1U);
            }
          });
          __syncthreads();
          block_digit<kLevel1Bins>(sh.c1, prefix, kLevel1Shift, remaining, sh);
          prefix = sh.prefix;
          remaining = sh.remaining;
          const int candidates = k - remaining + sh.bin_count;
          for (int i = tid; i < kLevel1Bins; i += kSelectThreads) sh.c1[i] = 0U;
          if (candidates <= kListCap) {
            path = kSelectListLevel2;
            if (tid == 0) sh.listed = 0;
            __syncthreads();
            list_row<false>(s, blocks, prefix, sh);
            __syncthreads();
            write_listed(sh.listed, k, blocks, out, sh);
          } else {  // one more read: the third level's counts, the k-th exact; one more writes the tokens
            path = kSelectKthLevel3;
            for (int i = tid; i < kLevel2Bins; i += kSelectThreads) sh.c0[i] = 0U;
            __syncthreads();
            read_keys(s, blocks, [&](uint32_t key, int32_t) {
              if (key != 0U && (key >> kLevel1Shift) == (prefix >> kLevel1Shift)) {
                atomicAdd(&sh.c0[key & (kLevel2Bins - 1)], 1U);
              }
            });
            __syncthreads();
            block_digit<kLevel2Bins>(sh.c0, prefix, 0, remaining, sh);
            const uint32_t kth = sh.prefix;
            const int take_equal = sh.remaining;
            write_in_order(s, blocks, kth, take_equal, out, sh.warp_totals);
          }
        }
      }
    }
  }
  const int32_t tail = visible - blocks * kCompress;
  const int32_t count = k * kCompress + tail;
  for (int t = threadIdx.x; t < a.width; t += kSelectThreads) {
    if (t >= k * kCompress) out[t] = t < count ? blocks * kCompress + (t - k * kCompress) : -1;
  }
  if (threadIdx.x == 0) {
    a.counts[row] = count;
    if (a.paths != nullptr) {
      atomicAdd(&a.paths[path], 1);
      if (misjudged >= 0) atomicAdd(&a.paths[misjudged], 1);
    }
  }
}

Status launched(const char *what) { return cudaPeekAtLastError() == cudaSuccess ? nullptr : what; }

RotationSource source_of(const Batch &batch) {
  RotationSource s;
  s.positions = batch.positions;
  s.rope_positions = batch.rope_positions;
  s.rope_deltas = batch.rope_deltas;
  s.tokens = batch.tokens;
  s.rows = batch.rows();
  return s;
}

RowArgs row_args(const Batch &batch, int32_t row_begin, int32_t rows) {
  return RowArgs{batch.slots, batch.positions, batch.tokens, row_begin, rows, 0, source_of(batch)};
}

// GitHub #557, #558: one rotation source at a time, as qsa::prepare refuses it.
Status source_refusal(const Batch &batch) {
  return batch.rope_positions != nullptr && batch.rope_deltas != nullptr
             ? "indexer: a batch names both three axes and rope deltas"
             : nullptr;
}

size_t align256(size_t v) { return (v + 255) / 256 * 256; }

}  // namespace

Rope rope_from(const ninfer::ops::RopeFrequencies &frequencies) {
  Rope rope;
  for (int i = 0; i < kRotaryDim / 2; ++i) {
    rope.inv_freq[i] = 1.0F / static_cast<float>(1.0 / frequencies.inv_frequency[i]);
  }
  rope.scale = frequencies.attention_factor;
  return rope;
}

Status check_geometry(const Geometry &g) {
  if (g.indexer_head_dim != kHeadDim) return "indexer: head dim is not 128";
  if (g.indexer_heads != 4) return "indexer: the score kernel holds 4 query heads";
  if (g.indexer_kv_heads != 1) return "indexer: one key head expected";
  if (g.compress_ratio != kCompress) return "indexer: compress ratio is not 4";
  if (g.rotary_dim != kRotaryDim) return "indexer: rotary dim is not 64";
  if (g.indexer_budget % kCompress != 0 || g.indexer_budget <= 0) return "indexer: budget is not a positive multiple of 4";
  return nullptr;
}

Status append_keys(const Geometry &g, const Paged &paged, const Rope &rope, const void *k_norm,
                   const Batch &batch, const void *qk, cudaStream_t stream) {
  if (const Status st = check_geometry(g)) return st;
  if (batch.lanes <= 0 || batch.tokens <= 0) return "indexer: empty batch";
  if (const Status st = source_refusal(batch)) return st;
  KeysArgs a{paged,
             rope,
             0,
             static_cast<const __nv_bfloat16 *>(k_norm),
             batch.slots,
             source_of(batch),
             static_cast<const __nv_bfloat16 *>(qk),
             (g.indexer_heads + g.indexer_kv_heads) * kHeadDim,
             g.indexer_heads * kHeadDim,
             batch.tokens,
             g.rms_norm_eps};
  const int32_t blocks_per_lane = batch.tokens / kCompress + 1;
  const dim3 grid((blocks_per_lane + kKeysWarps - 1) / kKeysWarps, batch.lanes);
  append_blocks_kernel<<<grid, kKeysWarps * 32, 0, stream>>>(a);
  if (const Status st = launched("indexer: append_blocks launch failed")) return st;
  append_tail_kernel<<<batch.lanes, kHeadDim, 0, stream>>>(a);
  return launched("indexer: append_tail launch failed");
}

bool round_keys_admits(const Batch &batch) {
  return batch.tokens > 0 && batch.tokens / kCompress + 1 <= kKeysWarps;
}

Status round_keys(const Geometry &g, const Paged &paged, const Rope &rope, const void *q_norm, const void *k_norm,
                  const Batch &batch, const void *qk, __nv_bfloat16 *q, void *record, cudaStream_t stream,
                  bool dependent) {
  if (const Status st = check_geometry(g)) return st;
  if (batch.lanes <= 0 || !round_keys_admits(batch)) return "indexer: a round's keys are of 1 to 15 tokens a lane";
  if (const Status st = source_refusal(batch)) return st;
  const KeysArgs a{paged,
                   rope,
                   0,
                   static_cast<const __nv_bfloat16 *>(k_norm),
                   batch.slots,
                   source_of(batch),
                   static_cast<const __nv_bfloat16 *>(qk),
                   (g.indexer_heads + g.indexer_kv_heads) * kHeadDim,
                   g.indexer_heads * kHeadDim,
                   batch.tokens,
                   g.rms_norm_eps};
  static_assert(kKeysWarps * 32 == kHeadDim, "a thread a dimension of the tail and the record");
  if (g.indexer_heads != kKeysWarps) return "indexer: a round's queries are a warp a head";
  return pdl::launch(round_keys_kernel, dim3(batch.lanes + batch.rows()), dim3(kKeysWarps * 32), 0, stream, dependent, a,
                     batch.lanes, g.indexer_heads, static_cast<const __nv_bfloat16 *>(q_norm), q,
                     static_cast<__nv_bfloat16 *>(record)) == cudaSuccess
             ? nullptr
             : "indexer: round keys launch failed";
}

Status prepare_queries(const Geometry &g, const Rope &rope, const void *q_norm, const Batch &batch,
                       int32_t row_begin, int32_t rows, const void *qk, __nv_bfloat16 *q,
                       cudaStream_t stream) {
  if (const Status st = check_geometry(g)) return st;
  if (rows <= 0) return nullptr;
  if (const Status st = source_refusal(batch)) return st;
  queries_kernel<<<rows, g.indexer_heads * 32, 0, stream>>>(
      row_args(batch, row_begin, rows), rope, static_cast<const __nv_bfloat16 *>(q_norm),
      static_cast<const __nv_bfloat16 *>(qk), (g.indexer_heads + g.indexer_kv_heads) * kHeadDim, g.indexer_heads,
      g.rms_norm_eps, q);
  return launched("indexer: queries launch failed");
}

Status score(const Geometry &g, const Paged &paged, const Batch &batch, int32_t row_begin, int32_t rows,
             const __nv_bfloat16 *q, int32_t max_blocks, float *scores, int32_t score_stride,
             cudaStream_t stream, int32_t tile, bool dependent) {
  if (const Status st = check_geometry(g)) return st;
  if (rows <= 0 || max_blocks <= 0) return nullptr;
  if (score_stride < max_blocks) return "indexer: score stride below the block bound";
  const float scale = 1.0F / sqrtf(static_cast<float>(kHeadDim));
  const RowArgs r = row_args(batch, row_begin, rows);
  const int heads = g.indexer_heads;
  const size_t q_bytes_per_row = (static_cast<size_t>(heads) * (kHeadDim / 2) + 1) * 4;
  const size_t key_bytes = static_cast<size_t>(kBlocksPerScoreCta) * kKeyPitchWords * 4;
  const unsigned bx = static_cast<unsigned>((max_blocks + kBlocksPerScoreCta - 1) / kBlocksPerScoreCta);
  if (mma_route(batch)) {
    MmaPlan plan;
    if (const Status st = mma_plan(&plan)) return st;
    if (tile < kScoreTilePlan || tile >= launch_plan::kIndexerScoreTiles) return "indexer: no such prompt score tile";
    const int32_t t = tile == kScoreTilePlan ? plan.tile : tile;
    if (plan.ctas_per_sm[t] <= 0) return "indexer: the prompt score's tile does not fit this card's multiprocessors";
    const launch_plan::IndexerScoreTile &shape = launch_plan::kIndexerScoreTile[t];
    // The rows' blocks are bounded by their last row's: a lane's first position is at most
    // max_visible - tokens, so that row sees at most max_visible - tokens + its index + 1 tokens.
    const int32_t last = (row_begin + rows - 1) % batch.tokens;
    const int32_t bound = std::min(max_blocks, std::max(batch.max_visible - batch.tokens + last + 1, 0) / kCompress);
    // One wave of CTAs on this card: each CTA walks `span` stages of its row tile (launch_plan.h).
    const launch_plan::IndexerScoreGrid sg =
        launch_plan::indexer_score_grid(plan.card, plan.ctas_per_sm[t], shape, rows, bound);
    kMmaKernels[t]<<<dim3(sg.x, sg.y), launch_plan::indexer_score_threads(shape), launch_plan::indexer_score_smem(shape),
                     stream>>>(r, paged, q, scale, scores, score_stride, sg.span);
  } else if (batch.tokens == 1 && fused(Fusion::Score)) {
    const unsigned grid = std::min(bx, static_cast<unsigned>(kDecodeScoreCtas));
    if (pdl::launch(score_decode_kernel, dim3(grid, rows), dim3(kBlocksPerScoreCta), key_bytes + q_bytes_per_row, stream,
                    dependent, r, paged, q, heads, scale, scores, score_stride) != cudaSuccess) {
      return "indexer: score launch failed";
    }
  } else if (batch.tokens == 1) {
    score_kernel<1, 1><<<dim3(bx, rows), 64, key_bytes + q_bytes_per_row, stream>>>(r, paged, q, heads, scale,
                                                                                     scores, score_stride);
  } else if ((rows <= 2 * kRoundScoreRows || every_lane(batch, row_begin, rows)) && fused(Fusion::Score)) {
    // A tile is of one lane's rows: a call of every lane takes a tile a lane.
    const int32_t lane_rows = every_lane(batch, row_begin, rows) ? batch.tokens : kRoundScoreRows;
    if (pdl::launch(score_round_kernel, dim3(bx, (rows + lane_rows - 1) / lane_rows), dim3(kRoundScoreThreads), 0, stream,
                    dependent, r, paged, q, scale, scores, score_stride, lane_rows) != cudaSuccess) {
      return "indexer: score launch failed";
    }
  } else {
    constexpr int kRows = 16;
    score_kernel<kRows, 4><<<dim3(bx, (rows + kRows - 1) / kRows), kRows * 16, key_bytes + kRows * q_bytes_per_row,
                             stream>>>(r, paged, q, heads, scale, scores, score_stride);
  }
  return launched("indexer: score launch failed");
}

Status select_blocks(const Geometry &g, const Batch &batch, int32_t row_begin, int32_t rows,
                     const float *scores, int32_t score_stride, int32_t *tokens, int32_t *counts,
                     cudaStream_t stream, int32_t *paths, bool dependent, bool round_once) {
  if (const Status st = check_geometry(g)) return st;
  if (rows <= 0) return nullptr;
  SelectArgs a{row_args(batch, row_begin, rows), scores, score_stride, g.indexer_budget / kCompress,
               g.selection_width(), 0, tokens, counts, paths};
  // GitHub #950: a prompt chunk's rows (a lane's several tokens, not a verify pass) read their scores
  // once; a round's and a verify pass's keep the five passes.
  if (((batch.tokens > 1 && batch.verify == nullptr) || round_once) && a.block_topk <= kMaxTopk && 2 * a.block_topk <= kListCap) {
    if (pdl::launch(select_once_kernel, dim3(rows), dim3(kSelectThreads), 0, stream, dependent, a) != cudaSuccess) {
      return "indexer: select launch failed";
    }
  } else if (pdl::launch(select_passes_kernel, dim3(rows), dim3(kSelectThreads), 0, stream, dependent, a) != cudaSuccess) {
    return "indexer: select launch failed";
  }
  return launched("indexer: select launch failed");
}

Status select_blocks_passes(const Geometry &g, const Batch &batch, int32_t row_begin, int32_t rows,
                            const float *scores, int32_t score_stride, int32_t *tokens, int32_t *counts,
                            cudaStream_t stream) {
  if (const Status st = check_geometry(g)) return st;
  if (rows <= 0) return nullptr;
  SelectArgs a{row_args(batch, row_begin, rows), scores, score_stride, g.indexer_budget / kCompress,
               g.selection_width(), 0, tokens, counts, nullptr};
  select_passes_kernel<<<rows, kSelectThreads, 0, stream>>>(a);
  return launched("indexer: select launch failed");
}

std::size_t select_scratch_bytes(const Geometry &g, int32_t rows, int32_t max_visible) {
  // GitHub #950: the load reserves #931's wave at its bound, so the VRAM plan does not move; a wave's rows
  // follow the card's L2 within it (prompt_wave_rows).
  const size_t wave = static_cast<size_t>(std::min(rows, launch_plan::kIndexerScratchWaveRows));
  const size_t blocks = static_cast<size_t>(max_visible / kCompress > 0 ? max_visible / kCompress : 1);
  return align256(wave * g.indexer_heads * kHeadDim * sizeof(__nv_bfloat16)) + align256(wave * blocks * sizeof(float));
}

int32_t prompt_wave_rows(const Geometry &g, int32_t rows, int32_t max_blocks, std::size_t room) {
  static_assert(launch_plan::kIndexerQueryBytes == kMmaHeads * kHeadDim * sizeof(__nv_bfloat16),
                "the plan's query row is the score's four heads of 128 BF16");
  // With no current device the record stays empty: its L2 holds no wave, and the plan gives the scratch's.
  launch_plan::DeviceRecord card;
  (void)launch_plan::current_device_record(&card);
  const int64_t room_bytes = room > static_cast<std::size_t>(INT64_MAX) ? INT64_MAX : static_cast<int64_t>(room);
  return launch_plan::indexer_wave_rows(card, rows, max_blocks, g.selection_width(), room_bytes);
}

Status select(const Geometry &g, const Paged &paged, const Rope &rope, const void *q_norm,
              const Batch &batch, const void *qk, Selection &out, ninfer::DeviceArena &scratch,
              cudaStream_t stream) {
  if (const Status st = check_geometry(g)) return st;
  out.dense = batch.max_visible <= g.dense_threshold();
  if (out.dense) return nullptr;
  const int32_t rows = batch.rows();
  const int32_t max_blocks = batch.max_visible / kCompress;
  auto scope = scratch.scope();
  // GitHub #950: a wave's rows follow the card's L2, within the scratch the load reserved (its queries'
  // buffer starts at the next 256-byte boundary).
  const std::size_t used = align256(scratch.used());
  const std::size_t room = scratch.capacity() > used ? scratch.capacity() - used : 0;
  // GitHub #986: a verify call's lanes in one wave where it holds them all (every_lane), a score tile a lane, each
  // stage a programmatic dependent of the one before and the selection in one read (select_blocks' round_once).
  // Else waves never straddle lanes while a lane has several tokens (a score tile shares one lane's keys).
  const bool together = every_lane(batch, 0, rows) && fused(Fusion::Score) && prompt_wave_rows(g, rows, max_blocks, room) >= rows;
  const int32_t span = batch.tokens == 1 || together ? rows : batch.tokens;
  const int32_t wave = prompt_wave_rows(g, span, max_blocks, room);
  auto *q = static_cast<__nv_bfloat16 *>(
      scratch.alloc_bytes(static_cast<size_t>(wave) * g.indexer_heads * kHeadDim * sizeof(__nv_bfloat16)).data);
  auto *scores = static_cast<float *>(scratch.alloc_bytes(static_cast<size_t>(wave) * max_blocks * sizeof(float)).data);
  for (int32_t lane_first = 0; lane_first < rows; lane_first += span) {
    for (int32_t t0 = 0; t0 < span; t0 += wave) {
      const int32_t begin = lane_first + t0;
      const int32_t n = span - t0 < wave ? span - t0 : wave;
      if (const Status st = prepare_queries(g, rope, q_norm, batch, begin, n, qk, q, stream)) return st;
      if (const Status st =
              score(g, paged, batch, begin, n, q, max_blocks, scores, max_blocks, stream, kScoreTilePlan, together)) {
        return st;
      }
      if (const Status st = select_blocks(g, batch, begin, n, scores, max_blocks, out.tokens, out.counts, stream, nullptr,
                                          together, together)) {
        return st;
      }
    }
  }
  return nullptr;
}

}  // namespace ignis::flash_next::indexer
