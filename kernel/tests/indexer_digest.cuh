// GitHub #950: what the QSA indexer's prompt route computes over a cold read, as two order-independent
// digests -- every (row, block) score's bits, and every row's token list and count, each hashed with its
// global row and column and summed -- on the synthetic state of the indexer's prompt bench (#931: rope
// at theta 1e7, a page table permuted by 7,919, the projection's rows from hash_uniform(0x931C), zero
// norms), so two builds or two wave plans that claim the same bits print, and a test holds, the same.
// The bench of 9dd6d52d computed these digests with its own copy of this code (its `digest` mode):
// kernel/tests/test_flash_next_indexer.cu holds this build's against the numbers it printed.

#pragma once

#include "../src/flash_next/indexer.h"

#include "moe_fixture.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <vector>

namespace indexer_digest {

namespace fn = ignis::flash_next;
namespace ix = ignis::flash_next::indexer;

__device__ __forceinline__ unsigned long long mix64(unsigned long long x) {
  x ^= x >> 33;
  x *= 0xFF51AFD7ED558CCDULL;
  x ^= x >> 33;
  x *= 0xC4CEB9FE1A85EC53ULL;
  x ^= x >> 33;
  return x;
}

// Row r of `rows` (global row row0 + r, at position p0 + r) adds columns [0, cols) to *digest: its
// blocks when `blocks_of_row`, else `cols` fixed.
__global__ void digest_rows(const uint32_t *v, int64_t stride, int32_t rows, int64_t row0, int32_t p0, int32_t cols,
                            bool blocks_of_row, unsigned long long *digest) {
  const int32_t r = static_cast<int32_t>(blockIdx.y);
  const int32_t n = blocks_of_row ? (p0 + r + 1) / 4 : cols;
  unsigned long long acc = 0;
  for (int32_t c = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x); c < n;
       c += static_cast<int32_t>(gridDim.x * blockDim.x)) {
    const unsigned long long place = (static_cast<unsigned long long>(row0 + r) << 24) ^ static_cast<unsigned long long>(c);
    acc += mix64(mix64(place) ^ v[static_cast<std::size_t>(r) * stride + c]);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
  if ((threadIdx.x & 31) == 0) atomicAdd(digest, acc);
}

constexpr int kHd = 128, kHeads = 4, kQk = (kHeads + 1) * kHd, kWidth = 2051;
constexpr int32_t kMaxTokens = 262144, kChunk = 2048, kQkRows = 8192;

// The bench's synthetic state, its own buffers.
struct Synthetic {
  fn::Geometry g;
  ix::Rope rope;
  ix::Paged paged;
  moe_test::DeviceBytes table, keys, tail, qk, q, scores, tokens, counts, norm, slot, position, digests;
  Synthetic() {
    using namespace moe_test;
    g.hidden = 2048;
    g.head_dim = 256;
    g.rotary_dim = 64;
    g.indexer_heads = kHeads;
    g.indexer_head_dim = kHd;
    g.indexer_kv_heads = 1;
    g.compress_ratio = 4;
    g.indexer_budget = 2048;
    g.rms_norm_eps = 1e-6F;
    rope = ix::rope_from(ninfer::ops::rope_linear_frequencies(1e7F, 64));
    const int logical = kMaxTokens / 64;
    std::vector<int32_t> t(logical);
    for (int i = 0; i < logical; ++i) t[i] = static_cast<int32_t>((static_cast<int64_t>(i) * 7919) % logical);
    std::vector<uint16_t> rows(static_cast<std::size_t>(kQkRows) * kQk);
    for (std::size_t i = 0; i < rows.size(); ++i) rows[i] = f32_to_bf16(hash_uniform(0x931C, i, 1.0F));
    table = DeviceBytes(t.size() * 4);
    keys = DeviceBytes(static_cast<std::size_t>(logical) * ix::kBlocksPerPage * kHd * 2);
    tail = DeviceBytes(3 * kHd * 2);
    qk = DeviceBytes(rows.size() * 2);
    q = DeviceBytes(static_cast<std::size_t>(kChunk) * kHeads * kHd * 2);
    scores = DeviceBytes(static_cast<std::size_t>(kChunk) * (kMaxTokens / 4) * 4);
    tokens = DeviceBytes(static_cast<std::size_t>(kChunk) * kWidth * 4);
    counts = DeviceBytes(kChunk * 4);
    norm = DeviceBytes(kHd * 2);
    slot = DeviceBytes(4);
    position = DeviceBytes(4);
    digests = DeviceBytes(2 * sizeof(unsigned long long));
    upload(table, t);
    upload(qk, rows);
    upload(norm, std::vector<uint16_t>(kHd, 0));
    upload(slot, std::vector<int32_t>{0});
    paged.block_tables = table.as<int32_t>();
    paged.logical_pages = logical;
    paged.block_keys = keys.as<__nv_bfloat16>();
    paged.tail_keys = tail.as<__nv_bfloat16>();
  }
};

struct Digests {
  unsigned long long scores = 0, selection = 0;
};

// A cold read of `n` tokens in chunks of 2,048 on the tensor-core route, every chunk's rows in waves of
// wave(tokens, max_blocks) rows: per wave the queries, the score (digested; in the prompt score's tile
// `tile`, ix::score's) and the select; per chunk its selection digested.
inline Digests cold_read(Synthetic &s, int32_t n, const std::function<int32_t(int32_t, int32_t)> &wave_of,
                         cudaStream_t stream, int32_t tile = ix::kScoreTilePlan) {
  using namespace moe_test;
  MOE_CUDA(cudaMemset(s.digests.p, 0, s.digests.bytes));
  auto *d = s.digests.as<unsigned long long>();
  MOE_CUDA(cudaMemsetAsync(s.keys.p, 0, s.keys.bytes, stream));
  MOE_CUDA(cudaMemsetAsync(s.tail.p, 0, s.tail.bytes, stream));
  for (int32_t p = 0; p < n; p += kChunk) {
    const int32_t tokens = std::min(kChunk, n - p);
    MOE_CUDA(cudaStreamSynchronize(stream));
    upload(s.position, std::vector<int32_t>{p});
    fn::Batch batch;
    batch.lanes = 1;
    batch.tokens = tokens;
    batch.slots = s.slot.as<int32_t>();
    batch.positions = s.position.as<int32_t>();
    batch.max_visible = p + tokens;
    batch.indexer_mma = true;
    if (const ix::Status st = ix::append_keys(s.g, s.paged, s.rope, s.norm.p, batch, s.qk.p, stream)) {
      std::fprintf(stderr, "FATAL: append_keys: %s\n", st);
      std::exit(EXIT_FAILURE);
    }
    if (batch.max_visible <= s.g.dense_threshold()) continue;
    const int32_t max_blocks = batch.max_visible / 4;
    const int32_t wave = wave_of(tokens, max_blocks);
    auto *q = s.q.as<__nv_bfloat16>();
    for (int32_t t0 = 0; t0 < tokens; t0 += wave) {
      const int32_t rows = std::min(wave, tokens - t0);
      ix::Status st = ix::prepare_queries(s.g, s.rope, s.norm.p, batch, t0, rows, s.qk.p, q, stream);
      if (st == nullptr) {
        st = ix::score(s.g, s.paged, batch, t0, rows, q, max_blocks, s.scores.as<float>(), max_blocks, stream, tile);
      }
      if (st != nullptr) {
        std::fprintf(stderr, "FATAL: the digest's read: %s\n", st);
        std::exit(EXIT_FAILURE);
      }
      digest_rows<<<dim3(8, rows), 256, 0, stream>>>(s.scores.as<uint32_t>(), max_blocks, rows, p + t0, p + t0, 0, true, d);
      st = ix::select_blocks(s.g, batch, t0, rows, s.scores.as<float>(), max_blocks, s.tokens.as<int32_t>(),
                             s.counts.as<int32_t>(), stream);
      if (st != nullptr) {
        std::fprintf(stderr, "FATAL: the digest's select: %s\n", st);
        std::exit(EXIT_FAILURE);
      }
    }
    digest_rows<<<dim3(8, tokens), 256, 0, stream>>>(s.tokens.as<uint32_t>(), kWidth, tokens, p, p, kWidth, false, d + 1);
    digest_rows<<<dim3(1, 1), 32, 0, stream>>>(s.counts.as<uint32_t>(), 0, 1, p, p, tokens, false, d + 1);
  }
  MOE_CUDA(cudaStreamSynchronize(stream));
  const auto got = download<unsigned long long>(s.digests.p, 2);
  return Digests{got[0], got[1]};
}

}  // namespace indexer_digest
