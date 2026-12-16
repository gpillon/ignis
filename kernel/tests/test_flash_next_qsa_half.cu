// The decode round's QSA half (kernel/src/flash_next/qsa_decode.h) -- OURS: the route the program
// takes for a call the half admits against the one it replaces, bit for bit, at a model's real
// geometry (Flash-Next's hidden 2560 and 24 query heads, or Qwen4-35B-A3B's 2048 and 16 where CMake
// builds the test again with IGNIS_TEST_QWEN4_35B_A3B: flash_next_test_geometry.h; 2 KV heads of
// 256, the indexer's 4 heads of 128, FP8 projections, hq-e8-2b K/V).
//
//   admits   decode_half_admits (CPU): one-token decode calls of 1..8 lanes past the dense
//            threshold are taken; prefill chunks of several tokens, nine lanes, BF16 K/V, span axes,
//            a dense bound, a BF16 projection and a bound whose scores outgrow the decoded rows'
//            region are refused (so they keep today's chain), and so is a verify call, which
//            verify_half_admits takes instead (`verify` below).
//   bits     two attention layers sharing the ring words, as the seq pool shares them, lanes at
//            scattered slots on shuffled pages at contexts on both sides of the dense threshold
//            (2,051 tokens) and every block phase, three consecutive rounds (each round reads the
//            rows the one before appended): indexer::run then qsa::run (the route it replaces)
//            against run_decode's routes -- fork, post, and both (the program's) -- from the same
//            store, eagerly and replaying captured graphs, the reference's sized FP8 GEMVs launched
//            plainly and the routes' as programmatic dependents (GitHub #874,
//            ignis_fp8_linear_set_dependent); every layer's output and selection of every
//            round, and the whole store after the last (K/V codes and metadata, block and tail
//            keys, residual window, ring), word for word. At 1, 2, 3, 4 and 8 lanes, and at 3 lanes
//            with rope deltas (a decode after an image).
//            GitHub #978: the routes' stages chained (round_keys, programmatic dependents), and once
//            apart, against the reference's launches and its 4-byte score kernels.
//   verify   the same for verify calls (verify_half_admits: k + 1 columns a lane, each
//            column attending to its lane's earlier columns as fresh rows): indexer::run then
//            qsa::run with the call's records against run_decode's routes, every round's output,
//            selection and recorded raw keys and the store after the last, at windows of 1, 2, 3
//            and 7 drafts on one lane, 1 and 3 on two, 1 on three (8 rows at most), and 2 on two
//            lanes with rope deltas; admits takes them and refuses a verify call's other shapes.
//   power    the same comparison sees a round from another input in all three parts.
//   keys     (GitHub #837) indexer::run_keys leaves the store (block and tail keys of both
//            layers, with and without axis records) as indexer::run does, word for word: prefill
//            chunks on either side of the dense threshold and at every block phase, and a decode
//            call of three lanes.
//
// ADR 0006 / docs/agents/testing.md: no SKIP_RETURN_CODE; a missing GPU fails.

#include "flash_next/fusion.h"
#include "flash_next/indexer.h"
#include "flash_next/qsa.h"
#include "flash_next/qsa_decode.h"
#include "flash_next/side_branch.h"

#include "flash_next_test_geometry.h"
#include "ignis_fp8_linear.h"
#include "ignis_seq.h"

#include "core/arena.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace fn = ignis::flash_next;
namespace qsa = ignis::flash_next::qsa;
namespace ix = ignis::flash_next::indexer;

namespace {

int g_failed = 0;

void check(bool ok, const std::string &what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_failed;
  }
}

#define CUDA_OK(expr)                                                                            \
  do {                                                                                           \
    const cudaError_t status_ = (expr);                                                          \
    if (status_ != cudaSuccess) {                                                                \
      std::fprintf(stderr, "FATAL: %s: %s\n", #expr, cudaGetErrorString(status_));              \
      std::exit(EXIT_FAILURE);                                                                   \
    }                                                                                            \
  } while (0)

constexpr int kHidden = test_geometry::kHidden;
constexpr int kQHeads = test_geometry::kQueryHeads;
constexpr int KVH = qsa::kKvHeads;
constexpr int D = qsa::kHeadDim;
constexpr int IXD = ix::kHeadDim;
constexpr int kIxHeads = 4;
constexpr int kSelWidth = 2051;
constexpr int kLayers = 2;
constexpr int kRounds = 3;
constexpr int kSlots = 8;
constexpr int kMaxLanes = 8;
constexpr int kLogicalPages = 72;  // 4,608 tokens a lane
constexpr int kBound = 8192;       // the graph's visible bound, past dense_threshold()
constexpr int kWindowRows = 32 + 512;
// Each lane's first round position: both sides of 2,051 visible tokens, every block phase.
constexpr int32_t kFirst[kMaxLanes] = {4093, 2049, 600, 3002, 2050, 1999, 4400, 2600};

__device__ __forceinline__ uint32_t hash(uint64_t i, uint32_t seed) {
  uint64_t z = i * 0x9E3779B97F4A7C15ULL + (static_cast<uint64_t>(seed) << 32) + seed;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return static_cast<uint32_t>((z ^ (z >> 31)) >> 32);
}

__global__ void fill_codes(uint8_t *p, size_t n, uint32_t seed) {
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    uint8_t code = static_cast<uint8_t>(hash(i, seed) >> 24);
    p[i] = (code & 0x7F) == 0x7F ? static_cast<uint8_t>(code - 1) : code;
  }
}

__global__ void fill_bf16(__nv_bfloat16 *p, size_t n, uint32_t seed, float lo, float hi) {
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    p[i] = __float2bfloat16_rn(lo + (hi - lo) * (static_cast<float>(hash(i, seed) >> 8) / 16777216.0F));
  }
}

__global__ void count_mismatch(const uint32_t *a, const uint32_t *b, size_t n, unsigned long long *count) {
  unsigned long long local = 0;
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    local += a[i] != b[i] ? 1ULL : 0ULL;
  }
  if (local != 0) atomicAdd(count, local);
}

__global__ void count_nonfinite(const uint16_t *a, size_t n, unsigned long long *count) {
  unsigned long long local = 0;
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    local += (a[i] & 0x7F80U) == 0x7F80U ? 1ULL : 0ULL;
  }
  if (local != 0) atomicAdd(count, local);
}

cudaStream_t g_stream = nullptr;
unsigned long long *g_count = nullptr;

void *device_alloc(std::size_t bytes) {
  void *p = nullptr;
  CUDA_OK(cudaMalloc(&p, bytes));
  return p;
}

void bf16_fill(void *p, std::size_t n, uint32_t seed, float lo, float hi) {
  fill_bf16<<<1024, 256, 0, g_stream>>>(static_cast<__nv_bfloat16 *>(p), n, seed, lo, hi);
  CUDA_OK(cudaGetLastError());
}

// Words of a and b (bytes each, a multiple of 4) that differ.
unsigned long long mismatches(const void *a, const void *b, std::size_t bytes) {
  CUDA_OK(cudaStreamSynchronize(g_stream));
  CUDA_OK(cudaMemsetAsync(g_count, 0, sizeof(unsigned long long), g_stream));
  count_mismatch<<<1024, 256, 0, g_stream>>>(static_cast<const uint32_t *>(a), static_cast<const uint32_t *>(b), bytes / 4,
                                            g_count);
  CUDA_OK(cudaGetLastError());
  unsigned long long n = 0;
  CUDA_OK(cudaMemcpyAsync(&n, g_count, sizeof(n), cudaMemcpyDeviceToHost, g_stream));
  CUDA_OK(cudaStreamSynchronize(g_stream));
  return n;
}

double e4m3(uint8_t code) {
  const int e = (code >> 3) & 0xF;
  const int m = code & 7;
  const double v = e == 0 ? m / 8.0 * std::ldexp(1.0, -6) : (1.0 + m / 8.0) * std::ldexp(1.0, e - 7);
  return (code & 0x80) != 0 ? -v : v;
}

double code_rms() {
  double s = 0.0;
  int n = 0;
  for (int c = 0; c < 256; ++c) {
    if ((c & 0x7F) == 0x7F) continue;
    s += e4m3(static_cast<uint8_t>(c)) * e4m3(static_cast<uint8_t>(c));
    ++n;
  }
  return std::sqrt(s / n);
}

// An FP8 row-scale payload [rows][cols] whose outputs have about `out_rms` for inputs of `in_rms`.
fn::Linear fp8_linear(int rows, int cols, uint32_t seed, double in_rms, double out_rms) {
  const std::size_t bytes = ignis_fp8_payload_bytes(static_cast<uint32_t>(rows), static_cast<uint32_t>(cols));
  auto *p = static_cast<uint8_t *>(device_alloc(bytes));
  CUDA_OK(cudaMemsetAsync(p, 0, bytes, g_stream));
  const std::size_t codes = static_cast<std::size_t>(rows) * cols;
  fill_codes<<<1024, 256, 0, g_stream>>>(p, codes, seed);
  CUDA_OK(cudaGetLastError());
  const double scale = out_rms / (std::sqrt(static_cast<double>(cols)) * code_rms() * in_rms);
  bf16_fill(p + (codes + 255) / 256 * 256, static_cast<std::size_t>(rows), seed + 1, static_cast<float>(0.75 * scale),
            static_cast<float>(1.25 * scale));
  return fn::Linear{p, rows, cols, fn::WeightFormat::Fp8RowScale};
}

void *bf16_vector(int n, uint32_t seed, float lo, float hi) {
  void *p = device_alloc(static_cast<std::size_t>(n) * 2);
  bf16_fill(p, static_cast<std::size_t>(n), seed, lo, hi);
  return p;
}

fn::QsaWeights make_weights(int l) {
  const auto seed = static_cast<uint32_t>(64 * l + 11);
  fn::QsaWeights w;
  w.q_proj = fp8_linear(qsa::q_proj_width(kQHeads), kHidden, seed + 1, 0.5, 1.0);
  w.k_proj = fp8_linear(qsa::kKvWidth, kHidden, seed + 3, 0.5, 1.0);
  w.v_proj = fp8_linear(qsa::kKvWidth, kHidden, seed + 5, 0.5, 1.0);
  w.o_proj = fp8_linear(kHidden, qsa::out_width(kQHeads), seed + 7, 0.3, 0.5);
  w.q_norm = bf16_vector(D, seed + 9, -0.25F, 0.25F);
  w.k_norm = bf16_vector(D, seed + 11, -0.25F, 0.25F);
  w.indexer.qk_proj = fp8_linear((kIxHeads + 1) * IXD, kHidden, seed + 13, 0.5, 1.0);
  w.indexer.q_norm = bf16_vector(IXD, seed + 15, -0.25F, 0.25F);
  w.indexer.k_norm = bf16_vector(IXD, seed + 17, -0.25F, 0.25F);
  return w;
}

// Both layers' K/V and indexer sections and the shared ring, in one buffer: one copy restores it,
// one count compares it.
struct Store {
  std::size_t code_bytes = 0, meta_bytes = 0, key_bytes = 0, window_bytes = 0, tail_bytes = 0, layer_bytes = 0;
  std::size_t bytes = 0;
  uint8_t *base = nullptr;
  uint8_t *saved = nullptr;
  int32_t *tables = nullptr;

  uint8_t *layer(int l) const { return base + layer_bytes * static_cast<std::size_t>(l); }
  uint32_t *ring() const { return reinterpret_cast<uint32_t *>(base + layer_bytes * kLayers); }

  qsa::Kv kv(int l, int32_t format = IGNIS_KV_FORMAT_HQ_E8_2B) const {
    uint8_t *at = layer(l);
    qsa::Kv kv;
    kv.kv_format = format;
    kv.block_tables = tables;
    kv.logical_pages = kLogicalPages;
    kv.slots = kSlots;
    kv.k = at;
    kv.v = at + code_bytes;
    kv.k_meta = at + 2 * code_bytes;
    kv.v_meta = at + 2 * code_bytes + meta_bytes;
    uint8_t *window = at + 2 * code_bytes + 2 * meta_bytes + key_bytes;
    kv.residual_k = reinterpret_cast<__nv_bfloat16 *>(window);
    kv.residual_v = reinterpret_cast<__nv_bfloat16 *>(window + window_bytes);
    kv.ring = ring();
    return kv;
  }
  ix::Paged paged(int l) const {
    uint8_t *at = layer(l);
    ix::Paged p;
    p.block_tables = tables;
    p.logical_pages = kLogicalPages;
    p.block_keys = reinterpret_cast<__nv_bfloat16 *>(at + 2 * code_bytes + 2 * meta_bytes);
    p.tail_keys = reinterpret_cast<__nv_bfloat16 *>(at + 2 * code_bytes + 2 * meta_bytes + key_bytes + 2 * window_bytes);
    return p;
  }
};

}  // namespace

int main() {
  int devices = 0;
  CUDA_OK(cudaGetDeviceCount(&devices));
  if (devices == 0) {
    std::fprintf(stderr, "FATAL: no CUDA device\n");
    return EXIT_FAILURE;
  }
  if (ignis_fp8_linear_prepare() != 0) {
    std::fprintf(stderr, "FATAL: ignis_fp8_linear_prepare: %s\n", ignis_fp8_linear_last_error());
    return EXIT_FAILURE;
  }
  CUDA_OK(cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking));
  g_count = static_cast<unsigned long long *>(device_alloc(sizeof(unsigned long long)));
  fn::SideBranch side;
  std::string side_error;
  if (!side.create(&side_error)) {
    std::fprintf(stderr, "FATAL: %s\n", side_error.c_str());
    return EXIT_FAILURE;
  }

  fn::Geometry g;
  g.hidden = kHidden;
  g.q_heads = kQHeads;
  g.kv_heads = KVH;
  g.head_dim = D;
  g.rotary_dim = qsa::kRotaryDim;
  g.indexer_heads = kIxHeads;
  g.indexer_head_dim = IXD;
  g.indexer_kv_heads = 1;
  g.compress_ratio = ix::kCompress;
  g.indexer_budget = 2048;
  g.rms_norm_eps = 1e-6F;
  ix::Rope rope;
  for (int i = 0; i < qsa::kRotaryDim / 2; ++i) {
    rope.inv_freq[i] = static_cast<float>(1.0 / std::pow(1.0e7, 2.0 * i / qsa::kRotaryDim));
  }
  std::vector<fn::QsaWeights> w;
  for (int l = 0; l < kLayers; ++l) w.push_back(make_weights(l));

  // The store: every slot's logical pages shuffled over the physical ones.
  const int pages = kSlots * kLogicalPages;
  std::vector<int32_t> tables(static_cast<std::size_t>(pages));
  for (int i = 0; i < pages; ++i) tables[static_cast<std::size_t>(i)] = i;
  std::shuffle(tables.begin(), tables.end(), std::mt19937(0x4A1FU));
  Store store;
  store.code_bytes = static_cast<std::size_t>(pages) * KVH * 64 * 64;
  store.meta_bytes = static_cast<std::size_t>(pages) * KVH * 64 * 8;
  store.key_bytes = static_cast<std::size_t>(pages) * ix::kBlocksPerPage * IXD * 2;
  store.window_bytes = static_cast<std::size_t>(kSlots) * kWindowRows * KVH * D * 2;
  store.tail_bytes = static_cast<std::size_t>(kSlots) * (ix::kCompress - 1) * IXD * 2;
  store.layer_bytes = 2 * store.code_bytes + 2 * store.meta_bytes + store.key_bytes + 2 * store.window_bytes +
                      store.tail_bytes;
  store.bytes = store.layer_bytes * kLayers + static_cast<std::size_t>(kSlots) * 16 * 4;
  store.base = static_cast<uint8_t *>(device_alloc(store.bytes));
  store.saved = static_cast<uint8_t *>(device_alloc(store.bytes));
  store.tables = static_cast<int32_t *>(device_alloc(tables.size() * 4));
  CUDA_OK(cudaMemcpyAsync(store.tables, tables.data(), tables.size() * 4, cudaMemcpyHostToDevice, g_stream));
  CUDA_OK(cudaMemsetAsync(store.base, 0, store.bytes, g_stream));

  // Lane i at slot (3 i + 1) % 8: its history [0, kFirst[i]) appended from random K/V, its block
  // and tail keys random.
  std::vector<int32_t> lane_slots(kMaxLanes);
  for (int i = 0; i < kMaxLanes; ++i) lane_slots[static_cast<std::size_t>(i)] = (3 * i + 1) % kSlots;
  auto *d_slots = static_cast<int32_t *>(device_alloc(kMaxLanes * 4));
  auto *d_positions = static_cast<int32_t *>(device_alloc(kMaxLanes * 4));
  auto *d_deltas = static_cast<int32_t *>(device_alloc(kMaxLanes * 4));
  auto *d_zero = static_cast<int32_t *>(device_alloc(4));
  CUDA_OK(cudaMemcpyAsync(d_slots, lane_slots.data(), kMaxLanes * 4, cudaMemcpyHostToDevice, g_stream));
  const std::vector<int32_t> deltas = {5, 37, 11, 0, 0, 0, 0, 0};
  CUDA_OK(cudaMemcpyAsync(d_deltas, deltas.data(), kMaxLanes * 4, cudaMemcpyHostToDevice, g_stream));
  CUDA_OK(cudaMemsetAsync(d_zero, 0, 4, g_stream));
  const std::size_t history = static_cast<std::size_t>(kLogicalPages) * 64 * KVH * D;
  auto *hist_k = static_cast<__nv_bfloat16 *>(device_alloc(history * 2));
  auto *hist_v = static_cast<__nv_bfloat16 *>(device_alloc(history * 2));
  for (int l = 0; l < kLayers; ++l) {
    bf16_fill(store.paged(l).block_keys, store.key_bytes / 2, 0xB1 + l, -1.0F, 1.0F);
    bf16_fill(store.paged(l).tail_keys, store.tail_bytes / 2, 0x7A + l, -1.0F, 1.0F);
    for (int i = 0; i < kMaxLanes; ++i) {
      const int32_t n = kFirst[i];
      bf16_fill(hist_k, static_cast<std::size_t>(n) * KVH * D, 0x4B00 + 17 * l + i, -1.0F, 1.0F);
      bf16_fill(hist_v, static_cast<std::size_t>(n) * KVH * D, 0x5600 + 17 * l + i, -1.0F, 1.0F);
      fn::Batch fill;
      fill.lanes = 1;
      fill.tokens = n;
      fill.slots = d_slots + i;
      fill.positions = d_zero;
      fill.max_visible = n;
      if (const char *st = qsa::append(g, store.kv(l), fill, hist_k, hist_v, g_stream)) {
        std::fprintf(stderr, "FATAL: the history's append: %s\n", st);
        return EXIT_FAILURE;
      }
    }
  }
  CUDA_OK(cudaMemcpyAsync(store.saved, store.base, store.bytes, cudaMemcpyDeviceToDevice, g_stream));
  CUDA_OK(cudaStreamSynchronize(g_stream));

  // ---- admits (CPU) ---------------------------------------------------------------------------
  {
    fn::Batch b;
    b.tokens = 1;
    b.slots = d_slots;
    b.positions = d_positions;
    b.max_visible = kBound;
    for (int lanes = 1; lanes <= kMaxLanes; ++lanes) {
      b.lanes = lanes;
      check(qsa::decode_half_admits(g, store.kv(0), w[0], b), "admits: a decode call of " + std::to_string(lanes) +
                                                                  " lane(s) is taken");
    }
    b.lanes = 3;
    const auto refused = [&](fn::Batch call, const fn::QsaWeights &weights, const qsa::Kv &kv, const char *what) {
      check(!qsa::decode_half_admits(g, kv, weights, call), std::string("admits: refuses ") + what);
    };
    fn::Batch verify_call = b;
    fn::VerifyRecords records;
    records.rows = 64;
    verify_call.verify = &records;
    refused(verify_call, w[0], store.kv(0), "a verify call");
    fn::Batch chunk = b;
    chunk.lanes = 1;
    chunk.tokens = 4;
    refused(chunk, w[0], store.kv(0), "several tokens a lane");
    fn::Batch nine = b;
    nine.lanes = 9;
    refused(nine, w[0], store.kv(0), "nine lanes");
    refused(b, w[0], store.kv(0, IGNIS_KV_FORMAT_BF16), "BF16 K/V");
    fn::Batch axes = b;
    axes.rope_positions = d_positions;
    refused(axes, w[0], store.kv(0), "a span's three axes");
    fn::Batch dense = b;
    dense.max_visible = g.dense_threshold();
    refused(dense, w[0], store.kv(0), "a dense bound");
    fn::Batch huge = b;
    huge.lanes = 8;
    huge.max_visible = 1 << 23;
    refused(huge, w[0], store.kv(0), "scores past the decoded rows' region");
    fn::QsaWeights bf16_q = w[0];
    bf16_q.q_proj.format = fn::WeightFormat::Bf16;
    refused(b, bf16_q, store.kv(0), "a BF16 projection");
    fn::Geometry other = g;
    other.q_heads = kQHeads == 24 ? 16 : 24;
    check(!qsa::decode_half_admits(other, store.kv(0), w[0], b),
          "admits: refuses the other model's query heads over this model's weights");
    fn::QsaWeights wide_o = w[0];
    wide_o.o_proj.cols = qsa::out_width(other.q_heads);
    refused(b, wide_o, store.kv(0), "an o_proj of another width");
    fn::Batch deltas_call = b;
    deltas_call.rope_deltas = d_deltas;
    check(qsa::decode_half_admits(g, store.kv(0), w[0], deltas_call), "admits: rope deltas are taken");
    // Verify calls.
    std::vector<uint8_t> no_keys(1);
    fn::VerifyRecords verify_records;
    verify_records.rows = 8;
    verify_records.indexer_keys = no_keys.data();  // never dereferenced by the admits
    fn::Batch verify = b;
    verify.verify = &verify_records;
    for (const auto &[lanes, columns] : {std::pair<int, int>{1, 2}, {1, 8}, {2, 4}, {4, 2}}) {
      verify.lanes = lanes;
      verify.tokens = columns;
      check(qsa::verify_half_admits(g, store.kv(0), w[0], verify) && !qsa::decode_half_admits(g, store.kv(0), w[0], verify),
            "admits: a verify call of " + std::to_string(lanes) + " x " + std::to_string(columns) + " is the verify half's");
    }
    verify.lanes = 2;
    verify.tokens = 3;
    const auto verify_refused = [&](fn::Batch call, const char *what) {
      check(!qsa::verify_half_admits(g, store.kv(0), w[0], call), std::string("admits: the verify half refuses ") + what);
    };
    fn::Batch one_column = verify;
    one_column.tokens = 1;
    verify_refused(one_column, "a verify call of one column");
    fn::Batch over_records = verify;
    over_records.lanes = 3;
    over_records.tokens = 3;
    verify_refused(over_records, "more rows than its records hold");
    fn::VerifyRecords keyless = verify_records;
    keyless.indexer_keys = nullptr;
    fn::Batch no_records = verify;
    no_records.verify = &keyless;
    verify_refused(no_records, "records without the indexer's keys");
    fn::VerifyRecords wide_records = verify_records;
    wide_records.rows = 16;
    fn::Batch wide = verify;
    wide.verify = &wide_records;
    wide.lanes = 3;
    wide.tokens = 4;
    verify_refused(wide, "more rows than the GEMV's 8");
    fn::Batch verify_axes = verify;
    verify_axes.rope_positions = d_positions;
    verify_refused(verify_axes, "a span's three axes");
    fn::Batch verify_chunk = verify;
    verify_chunk.verify = nullptr;
    verify_refused(verify_chunk, "a call of several tokens a lane without records");
  }

  // ---- bits -----------------------------------------------------------------------------------
  // A path's rounds from the saved store: every (round, layer)'s output and selection, and the
  // store after the last round, eagerly or replaying one captured round per path.
  enum class Path { Today, Fork, Post, Both, Apart };
  const char *path_names[] = {"today", "fork", "post", "fork+post", "both, its stages apart"};
  // A verify call's records: both layers' raw indexer keys, [layer][kMaxLanes rows][IXD] BF16.
  constexpr std::size_t kRecordLayerBytes = static_cast<std::size_t>(kMaxLanes) * IXD * 2;
  auto *records_keys = static_cast<uint8_t *>(device_alloc(kRecordLayerBytes * kLayers));
  fn::VerifyRecords records;
  records.rows = kMaxLanes;
  records.indexer_keys = records_keys;
  records.indexer_layer_bytes = kRecordLayerBytes;
  records.valid_columns = d_zero;  // the attention half reads none of the GDN records
  struct Run {
    std::vector<uint8_t *> y, sel, keys;  // [round * kLayers + layer]; keys [round]
    uint8_t *store = nullptr;
  };
  const auto make_run = [&](int rows) {
    Run run;
    for (int i = 0; i < kRounds * kLayers; ++i) {
      run.y.push_back(static_cast<uint8_t *>(device_alloc(static_cast<std::size_t>(rows) * kHidden * 2)));
      run.sel.push_back(static_cast<uint8_t *>(device_alloc(static_cast<std::size_t>(rows) * (kSelWidth + 1) * 4)));
    }
    for (int r = 0; r < kRounds; ++r) run.keys.push_back(static_cast<uint8_t *>(device_alloc(kRecordLayerBytes * kLayers)));
    run.store = static_cast<uint8_t *>(device_alloc(store.bytes));
    return run;
  };
  const auto free_run = [](Run &run) {
    for (uint8_t *p : run.y) CUDA_OK(cudaFree(p));
    for (uint8_t *p : run.sel) CUDA_OK(cudaFree(p));
    for (uint8_t *p : run.keys) CUDA_OK(cudaFree(p));
    CUDA_OK(cudaFree(run.store));
  };

  // {lanes, columns a lane (several: a verify call), rope deltas}
  struct Shape {
    int lanes, columns;
    bool deltas;
  };
  const Shape shapes[] = {{1, 1, false}, {2, 1, false}, {3, 1, false}, {4, 1, false}, {8, 1, false},
                          {3, 1, true},  {1, 2, false}, {1, 3, false}, {1, 4, false}, {1, 8, false},
                          {2, 2, false}, {2, 4, false}, {3, 2, false}, {2, 3, true}};
  for (const Shape &shape : shapes) {
    const int n = shape.lanes;
    const int cols = shape.columns;
    const int rows = n * cols;
    const bool with_deltas = shape.deltas;
    const bool verifying = cols > 1;
    const std::string label = std::to_string(n) + " lane(s)" +
                              (verifying ? " of " + std::to_string(cols) + " verify columns" : std::string()) +
                              (with_deltas ? " with rope deltas" : "");
    const std::size_t x_bytes = static_cast<std::size_t>(rows) * kHidden * 2;
    // Each (round, layer)'s input; the power run's from another draw.
    auto *xs = static_cast<__nv_bfloat16 *>(device_alloc(x_bytes * kRounds * kLayers));
    auto *xs_other = static_cast<__nv_bfloat16 *>(device_alloc(x_bytes * kRounds * kLayers));
    bf16_fill(xs, x_bytes / 2 * kRounds * kLayers, 0x91 + rows, -1.0F, 1.0F);
    bf16_fill(xs_other, x_bytes / 2 * kRounds * kLayers, 0xA7 + rows, -1.0F, 1.0F);
    // Per layer: its output and selection, which the run copies out after each round.
    const std::size_t sel_bytes = static_cast<std::size_t>(rows) * (kSelWidth + 1) * 4;
    std::vector<void *> y(kLayers), sel(kLayers);
    for (int l = 0; l < kLayers; ++l) {
      y[static_cast<std::size_t>(l)] = device_alloc(x_bytes);
      sel[static_cast<std::size_t>(l)] = device_alloc(sel_bytes);
    }
    const std::size_t arena = std::max(fn::fn_indexer_select_scratch_bytes(g, rows, kBound),
                                       fn::fn_qsa_attention_scratch_bytes(g, rows, rows)) +
                              (1u << 20);
    ninfer::DeviceArena scratch(arena);
    fn::Batch batch;
    batch.lanes = n;
    batch.tokens = cols;
    batch.slots = d_slots;
    batch.positions = d_positions;
    batch.rope_deltas = with_deltas ? d_deltas : nullptr;
    batch.max_visible = kBound;
    batch.verify = verifying ? &records : nullptr;
    const __nv_bfloat16 *inputs = xs;
    int round_at = 0;  // the round the eager run's inputs are taken from

    // One round of both layers on g_stream, as the program's forward runs them.
    const auto round = [&](Path p) {
      for (int l = 0; l < kLayers; ++l) {
        fn::Selection selection;
        selection.tokens = static_cast<int32_t *>(sel[static_cast<std::size_t>(l)]);
        selection.counts = selection.tokens + static_cast<std::size_t>(rows) * kSelWidth;
        const __nv_bfloat16 *x = inputs + (static_cast<std::size_t>(round_at) * kLayers + l) * rows * kHidden;
        void *yl = y[static_cast<std::size_t>(l)];
        int32_t rc = 0;
        if (p == Path::Today) {
          rc = ix::run(g, store.paged(l), rope, l, w[static_cast<std::size_t>(l)].indexer, batch, x, selection, scratch,
                       g_stream);
          if (rc == 0) rc = qsa::run(g, store.kv(l), rope, w[static_cast<std::size_t>(l)], batch, x, selection, yl, scratch,
                                     g_stream);
        } else {
          const qsa::DecodeRoute route{p != Path::Post, p != Path::Fork, p != Path::Apart, p == Path::Apart ? 0 : p == Path::Post ? 1 : 8,
                                       p != Path::Apart};
          rc = qsa::run_decode(g, store.kv(l), store.paged(l), rope, w[static_cast<std::size_t>(l)], batch, x, selection,
                               yl, scratch, g_stream, side, route, l);
        }
        if (rc != 0) return false;
      }
      return true;
    };
    // The rounds of a path into `run`, eagerly or from one captured round (its x taken at a fixed
    // address: the graph's inputs are refreshed into it before each replay, as the round's are).
    auto *graph_x = static_cast<__nv_bfloat16 *>(device_alloc(x_bytes * kLayers));
    const auto rounds = [&](Path p, bool graph, Run &run, const __nv_bfloat16 *source) {
      CUDA_OK(cudaMemcpyAsync(store.base, store.saved, store.bytes, cudaMemcpyDeviceToDevice, g_stream));
      CUDA_OK(cudaMemsetAsync(scratch.base(), 0xFF, scratch.capacity(), g_stream));
      for (int l = 0; l < kLayers; ++l) {
        CUDA_OK(cudaMemsetAsync(sel[static_cast<std::size_t>(l)], 0xFF, sel_bytes, g_stream));
      }
      CUDA_OK(cudaMemsetAsync(records_keys, 0xA5, kRecordLayerBytes * kLayers, g_stream));
      cudaGraphExec_t exec = nullptr;
      if (graph) {
        inputs = graph_x;
        round_at = 0;
        cudaGraph_t captured = nullptr;
        CUDA_OK(cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeThreadLocal));
        const bool ok = round(p);
        const cudaError_t ended = cudaStreamEndCapture(g_stream, &captured);
        if (!ok || ended != cudaSuccess) {
          check(false, label + ", " + path_names[static_cast<int>(p)] + ": the round's capture: " + fn::fn_last_error() +
                           " / " + cudaGetErrorString(ended));
          if (captured != nullptr) cudaGraphDestroy(captured);
          return;
        }
        CUDA_OK(cudaGraphInstantiate(&exec, captured, 0));
        CUDA_OK(cudaGraphDestroy(captured));
      } else {
        inputs = source;
      }
      for (int r = 0; r < kRounds; ++r) {
        std::vector<int32_t> positions(kMaxLanes);
        for (int i = 0; i < kMaxLanes; ++i) positions[static_cast<std::size_t>(i)] = kFirst[i] + r * cols;
        CUDA_OK(cudaMemcpyAsync(d_positions, positions.data(), kMaxLanes * 4, cudaMemcpyHostToDevice, g_stream));
        CUDA_OK(cudaStreamSynchronize(g_stream));  // `positions` is the host's
        if (graph) {
          CUDA_OK(cudaMemcpyAsync(graph_x, source + static_cast<std::size_t>(r) * kLayers * rows * kHidden,
                                  x_bytes * kLayers, cudaMemcpyDeviceToDevice, g_stream));
          CUDA_OK(cudaGraphLaunch(exec, g_stream));
        } else {
          round_at = r;
          if (!round(p)) {
            check(false, label + ", " + path_names[static_cast<int>(p)] + ": an eager round: " + fn::fn_last_error());
            return;
          }
        }
        for (int l = 0; l < kLayers; ++l) {
          const auto at = static_cast<std::size_t>(r) * kLayers + l;
          CUDA_OK(cudaMemcpyAsync(run.y[at], y[static_cast<std::size_t>(l)], x_bytes, cudaMemcpyDeviceToDevice, g_stream));
          CUDA_OK(cudaMemcpyAsync(run.sel[at], sel[static_cast<std::size_t>(l)], sel_bytes, cudaMemcpyDeviceToDevice,
                                  g_stream));
        }
        CUDA_OK(cudaMemcpyAsync(run.keys[static_cast<std::size_t>(r)], records_keys, kRecordLayerBytes * kLayers,
                                cudaMemcpyDeviceToDevice, g_stream));
      }
      CUDA_OK(cudaMemcpyAsync(run.store, store.base, store.bytes, cudaMemcpyDeviceToDevice, g_stream));
      CUDA_OK(cudaStreamSynchronize(g_stream));
      if (exec != nullptr) CUDA_OK(cudaGraphExecDestroy(exec));
    };
    // Words of `got` that differ from `want`: outputs, selections, store, recorded keys.
    struct Diff {
      unsigned long long out = 0, sel = 0, store = 0, keys = 0;
    };
    const auto diff = [&](const Run &got, const Run &want) {
      Diff d;
      for (int i = 0; i < kRounds * kLayers; ++i) {
        d.out += mismatches(got.y[static_cast<std::size_t>(i)], want.y[static_cast<std::size_t>(i)], x_bytes);
        d.sel += mismatches(got.sel[static_cast<std::size_t>(i)], want.sel[static_cast<std::size_t>(i)], sel_bytes);
      }
      for (int r = 0; r < kRounds; ++r) {
        d.keys += mismatches(got.keys[static_cast<std::size_t>(r)], want.keys[static_cast<std::size_t>(r)],
                             kRecordLayerBytes * kLayers);
      }
      d.store = mismatches(got.store, want.store, store.bytes);
      return d;
    };
    const auto text = [](const Diff &d) {
      return std::to_string(d.out) + " out, " + std::to_string(d.sel) + " sel, " + std::to_string(d.store) +
             " store, " + std::to_string(d.keys) + " recorded key words";
    };
    const auto same = [](const Diff &d) { return d.out == 0 && d.sel == 0 && d.store == 0 && d.keys == 0; };

    // The reference's GEMVs launched plainly (GitHub #874), every other run's as dependents.
    // Its score is the 4-byte kernels' (GitHub #306, #978), every other run's the staged ones'.
    Run today = make_run(rows);
    ignis_fp8_linear_set_dependent(0);
    fn::set_fused(fn::Fusion::Score, false);
    rounds(Path::Today, false, today, xs);
    fn::set_fused(fn::Fusion::Score, true);
    ignis_fp8_linear_set_dependent(1);
    // What the reference wrote, to hold two builds to the same bits by their logs (GitHub #978: the stage's
    // shared kernels, which both sides of the comparison below run).
    {
      uint64_t digest = 1469598103934665603ULL;
      std::vector<uint8_t> bytes(x_bytes);
      for (uint8_t *p : today.y) {
        CUDA_OK(cudaMemcpy(bytes.data(), p, x_bytes, cudaMemcpyDeviceToHost));
        for (const uint8_t b : bytes) digest = (digest ^ b) * 1099511628211ULL;
      }
      std::printf("digest %s: %016llx\n", label.c_str(), static_cast<unsigned long long>(digest));
    }
    // The reference's own power: finite outputs, a store that moved, lists that choose (a token
    // older than the newest 2,051) on the lanes past the threshold.
    {
      unsigned long long nonfinite = 0;
      for (uint8_t *p : today.y) {
        CUDA_OK(cudaMemsetAsync(g_count, 0, sizeof(unsigned long long), g_stream));
        count_nonfinite<<<256, 256, 0, g_stream>>>(reinterpret_cast<const uint16_t *>(p), x_bytes / 2, g_count);
        CUDA_OK(cudaGetLastError());
        unsigned long long c = 0;
        CUDA_OK(cudaMemcpyAsync(&c, g_count, sizeof(c), cudaMemcpyDeviceToHost, g_stream));
        CUDA_OK(cudaStreamSynchronize(g_stream));
        nonfinite += c;
      }
      check(nonfinite == 0, label + ": today's outputs are finite (" + std::to_string(nonfinite) + " are not)");
      check(mismatches(today.store, store.saved, store.bytes) > 0, label + ": today's rounds move the store");
      // (A row just past the threshold may leave out its few older blocks; one 256 tokens past it
      // keeps 64 of them out of the top 512 only by a chance far below any test's.)
      int chosen = 0, sparse_rows = 0;
      for (int r = 0; r < kRounds; ++r) {
        for (int l = 0; l < kLayers; ++l) {
          std::vector<int32_t> lists(static_cast<std::size_t>(rows) * (kSelWidth + 1));
          CUDA_OK(cudaMemcpy(lists.data(), today.sel[static_cast<std::size_t>(r) * kLayers + l], lists.size() * 4,
                             cudaMemcpyDeviceToHost));
          for (int i = 0; i < rows; ++i) {
            const int32_t visible = kFirst[i / cols] + r * cols + i % cols + 1;
            if (visible <= kSelWidth + 256) continue;
            ++sparse_rows;
            bool older = false;
            for (int t = 0; t < kSelWidth; ++t) {
              const int32_t id = lists[static_cast<std::size_t>(i) * kSelWidth + t];
              older = older || (id >= 0 && id < visible - kSelWidth);
            }
            chosen += older ? 1 : 0;
          }
        }
      }
      check(sparse_rows == 0 || chosen == sparse_rows,
            label + ": every row past the threshold chooses (" + std::to_string(chosen) + " of " +
                std::to_string(sparse_rows) + ")");
    }
    // power: today's rounds from another input differ in every part (a verify call's recorded keys
    // too; a decode call records none).
    {
      Run other = make_run(rows);
      rounds(Path::Today, false, other, xs_other);
      const Diff d = diff(other, today);
      check(d.out > 0 && d.sel > 0 && d.store > 0 && (d.keys > 0) == verifying,
            label + ": power: another input shows in every part (" + text(d) + ")");
      free_run(other);
    }
    for (const Path p : {Path::Fork, Path::Post, Path::Both, Path::Apart}) {
      for (const bool graph : {false, true}) {
        Run got = make_run(rows);
        rounds(p, graph, got, xs);
        const Diff d = diff(got, today);
        check(same(d), label + ", " + path_names[static_cast<int>(p)] + (graph ? " (graph)" : " (eager)") + ": " + text(d));
        free_run(got);
      }
    }
    // Today's route from its own graph, for the graph = eager rule.
    {
      Run got = make_run(rows);
      rounds(Path::Today, true, got, xs);
      const Diff d = diff(got, today);
      check(same(d), label + ", today (graph): " + text(d));
      free_run(got);
    }
    free_run(today);
    for (int l = 0; l < kLayers; ++l) {
      CUDA_OK(cudaFree(y[static_cast<std::size_t>(l)]));
      CUDA_OK(cudaFree(sel[static_cast<std::size_t>(l)]));
    }
    CUDA_OK(cudaFree(graph_x));
    CUDA_OK(cudaFree(xs));
    CUDA_OK(cudaFree(xs_other));
    std::printf("test_flash_next_qsa_half (%s): %s compared\n", test_geometry::kModel, label.c_str());
  }

  // ---- keys -----------------------------------------------------------------------------------
  // GitHub #837: the indexer's state writes alone. {first lane, lanes, tokens a lane, layer, axis
  // records}; each case from the saved store, run's store against run_keys'. Every copy and fill on
  // g_stream, which does not wait for the legacy stream's work, as the calls run there.
  {
    struct KeysCase {
      int lane, lanes, tokens, layer;
      bool axis_records;
    };
    const KeysCase cases[] = {{2, 1, 300, 0, false}, {1, 1, 37, 1, false}, {5, 1, 10, 0, true},
                              {3, 1, 6, 1, true},    {0, 3, 1, 0, false}};
    std::vector<uint8_t> before(store.bytes);
    CUDA_OK(cudaStreamSynchronize(g_stream));
    CUDA_OK(cudaMemcpy(before.data(), store.saved, store.bytes, cudaMemcpyDeviceToHost));
    for (const KeysCase &c : cases) {
      const int rows = c.lanes * c.tokens;
      std::vector<int32_t> positions(kMaxLanes);
      int32_t max_visible = 0;
      for (int i = 0; i < kMaxLanes; ++i) positions[static_cast<std::size_t>(i)] = kFirst[i];
      for (int i = c.lane; i < c.lane + c.lanes; ++i) max_visible = std::max(max_visible, kFirst[i] + c.tokens);
      CUDA_OK(cudaMemcpyAsync(d_positions, positions.data(), kMaxLanes * 4, cudaMemcpyHostToDevice, g_stream));
      fn::Batch batch;
      batch.lanes = c.lanes;
      batch.tokens = c.tokens;
      batch.slots = d_slots + c.lane;
      batch.positions = d_positions + c.lane;
      batch.max_visible = c.tokens == 1 ? kBound : max_visible;
      auto *x = static_cast<__nv_bfloat16 *>(device_alloc(static_cast<std::size_t>(rows) * kHidden * 2));
      bf16_fill(x, static_cast<std::size_t>(rows) * kHidden, 0x3C + rows, -1.0F, 1.0F);
      auto *tokens = static_cast<int32_t *>(device_alloc(static_cast<std::size_t>(rows) * (kSelWidth + 1) * 4));
      fn::Selection selection;
      selection.tokens = tokens;
      selection.counts = tokens + static_cast<std::size_t>(rows) * kSelWidth;
      ninfer::DeviceArena scratch(fn::fn_indexer_select_scratch_bytes(g, rows, batch.max_visible) + (1u << 20));
      ix::Paged paged = store.paged(c.layer);
      paged.axis_records = c.axis_records;
      const std::string label = "keys: layer " + std::to_string(c.layer) + ", " + std::to_string(c.lanes) +
                                " lane(s) of " + std::to_string(c.tokens) + " token(s) from " +
                                std::to_string(kFirst[c.lane]) + (c.axis_records ? ", axis records" : "");
      std::vector<uint8_t> after[2];
      for (int only_keys = 0; only_keys < 2; ++only_keys) {
        CUDA_OK(cudaMemcpyAsync(store.base, store.saved, store.bytes, cudaMemcpyDeviceToDevice, g_stream));
        CUDA_OK(cudaMemsetAsync(scratch.base(), 0xFF, scratch.capacity(), g_stream));
        const fn::IndexerWeights &iw = w[static_cast<std::size_t>(c.layer)].indexer;
        const int32_t rc = only_keys ? ix::run_keys(g, paged, rope, c.layer, iw, batch, x, scratch, g_stream)
                                     : ix::run(g, paged, rope, c.layer, iw, batch, x, selection, scratch, g_stream);
        check(rc == 0, label + (only_keys ? ", run_keys: " : ", run: ") + (rc == 0 ? "" : fn::fn_last_error()));
        CUDA_OK(cudaStreamSynchronize(g_stream));
        after[only_keys].resize(store.bytes);
        CUDA_OK(cudaMemcpy(after[only_keys].data(), store.base, store.bytes, cudaMemcpyDeviceToHost));
      }
      check(after[0] != before, label + ": the call writes the store (the comparison has power)");
      check(after[1] == after[0], label + ": the store is run's, word for word");
      CUDA_OK(cudaFree(x));
      CUDA_OK(cudaFree(tokens));
    }
    CUDA_OK(cudaMemcpyAsync(store.base, store.saved, store.bytes, cudaMemcpyDeviceToDevice, g_stream));
    CUDA_OK(cudaStreamSynchronize(g_stream));
    std::printf("test_flash_next_qsa_half (%s): keys compared\n", test_geometry::kModel);
  }

  side.destroy();
  if (g_failed != 0) {
    std::fprintf(stderr, "test_flash_next_qsa_half: %d failure(s)\n", g_failed);
    return EXIT_FAILURE;
  }
  std::printf("test_flash_next_qsa_half (%s): OK\n", test_geometry::kModel);
  return EXIT_SUCCESS;
}
