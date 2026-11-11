// Flash-Next's QSA attention half of a decode round at the model's geometry -- OURS, and NOT a
// CTest test (a timing is a finding, not a pass/fail; docs/agents/testing.md).
//
// `--layers` (12, the model's attention layers) halves of the round as program.cu's forward runs
// them: the attention mix (fn_hc_mix_after, the previous half's inject pending), then the layer's
// indexer selection and QSA attention, each layer with weights of its own in the real shapes and
// formats (FP8 row-scale projections and mixes, BF16 norms; ~58 MB a layer, so every one streams
// from DRAM) and its own hq-e8-2b K/V pages, residual window and indexer section; the ring words are
// shared by the layers, as the seq pool shares them. Up to eight lanes sit at scattered slots on
// shuffled pages, lane i at position context - 1 - i (so the lanes complete their indexer blocks at
// different rounds; lane 0 completes one), their history appended beforehand by qsa::append from
// random K/V, their block and tail keys random; every fill is ordered on the bench's stream before
// the first round. A variant's halves are captured into one CUDA graph, as the decode round replays
// them, under a graph bound of `--bound` visible tokens (the score's grid); the residual is
// restored by a copy at the graph's head.
//
// Variants: `today` (indexer::run then qsa::run, the round's route with fusion.h's QsaBranch off)
// and the decode half's routes (qsa_decode.h): `fork` (the indexer beside q/k/v) and `fork+post`
// (and the K/V append beside the attention: the route QsaBranch takes). `mix only` is the same
// graph with no QSA core, for the core's share.
//
// Bits: every variant's graph runs once, and its halves once eagerly, from the same residual and
// lane state over poisoned scratch, selections and written rows; compared with today's graph run,
// word for word: the final residual and the last layer's output (`out`), what the round writes to
// the lanes' state -- every layer's K/V codes and metadata at each lane's position, the key slot of
// its block, its residual window, tail keys and the ring (`kv`) -- and every layer's selection, ids
// and counts (`sel`). The comparison's power is printed before the table: today's run must leave
// a finite residual, move the written rows and state and (past 2,051 tokens) list tokens older than
// the newest 2,051; from a residual of another draw it must differ in all three parts (`sel` past
// 2,051 tokens only: below it a list is every visible token, whatever the input).
// Timing: interleaved rounds, each replaying every variant's graph once; the median replay is
// divided by the layers. Timing wants the card to itself.
//
//   ignis_kernel_flash_next_qsa_round_bench [--layers 12] [--replays 30] [--rows N] [--context N]
//                                           [--variant NAME] [--bound 262144]
//
// --rows times one row count only (default 1, 3 and 8) and gives pages to that many lanes only,
// --context a list of contexts (default 1,024, 8,192 and 65,536), --variant one variant beside
// today. --columns K1 (2..8): verify calls of that many columns a lane instead (rows K1, 2 K1, ...
// up to 8; lane i's columns from its position on), with the call's indexer key records; the
// written-row words are then gathered at each lane's first column only (the CTest
// test_flash_next_qsa_half holds every word of a verify call). The K/V and indexer pages take about 22 KB per 64 tokens per lane per layer: 2.2 GB at
// 65,536 tokens and eight lanes, 8.7 GB at 262,144 tokens and eight lanes, 1.1 GB at one.

#include "flash_next/fusion.h"
#include "flash_next/hc.h"
#include "flash_next/indexer.h"
#include "flash_next/qsa.h"
#include "flash_next/qsa_decode.h"
#include "flash_next/side_branch.h"

#include "ignis_fp8_linear.h"
#include "ignis_moe.h"
#include "ignis_seq.h"

#include "core/arena.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace fn = ignis::flash_next;
namespace qsa = ignis::flash_next::qsa;
namespace ix = ignis::flash_next::indexer;

namespace {

#define CUDA_OK(expr)                                                                            \
  do {                                                                                           \
    const cudaError_t status_ = (expr);                                                          \
    if (status_ != cudaSuccess) {                                                                \
      std::fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(status_));                     \
      std::exit(1);                                                                              \
    }                                                                                            \
  } while (0)

constexpr int kStreams = 4;
constexpr int kHidden = 2560;
constexpr int kWidth = kStreams * kHidden;
constexpr int kRank = 320;
constexpr int KVH = qsa::kKvHeads;
constexpr int D = qsa::kHeadDim;
constexpr int IXD = ix::kHeadDim;
constexpr int kIxHeads = 4;
constexpr int kSelWidth = 2051;  // dense_threshold() = selection_width()
constexpr int kSlots = 8;        // the pool's slots: every row count's lanes sit among them
constexpr int kMaxRows = 8;
constexpr int kWindowRows = 32 + 512;  // the residual window: sinks, then the recent ring

__device__ __forceinline__ uint32_t hash(uint64_t i, uint32_t seed) {
  uint64_t z = i * 0x9E3779B97F4A7C15ULL + (static_cast<uint64_t>(seed) << 32) + seed;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return static_cast<uint32_t>((z ^ (z >> 31)) >> 32);
}

__device__ __forceinline__ float uniform(uint64_t i, uint32_t seed, float lo, float hi) {
  return lo + (hi - lo) * (static_cast<float>(hash(i, seed) >> 8) / 16777216.0F);
}

// Finite E4M3FN codes (no NaN, 0x7F / 0xFF).
__global__ void fill_codes(uint8_t *p, size_t n, uint32_t seed) {
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    uint8_t code = static_cast<uint8_t>(hash(i, seed) >> 24);
    p[i] = (code & 0x7F) == 0x7F ? static_cast<uint8_t>(code - 1) : code;
  }
}

__global__ void fill_bf16(__nv_bfloat16 *p, size_t n, uint32_t seed, float lo, float hi) {
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    p[i] = __float2bfloat16_rn(uniform(i, seed, lo, hi));
  }
}

__global__ void count_mismatch(const uint32_t *a, const uint32_t *b, size_t n, unsigned long long *count) {
  unsigned long long local = 0;
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    local += a[i] != b[i] ? 1ULL : 0ULL;
  }
  if (local != 0) atomicAdd(count, local);
}

// BF16 values that are NaN or infinite.
__global__ void count_nonfinite(const uint16_t *a, size_t n, unsigned long long *count) {
  unsigned long long local = 0;
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    local += (a[i] & 0x7F80U) == 0x7F80U ? 1ULL : 0ULL;
  }
  if (local != 0) atomicAdd(count, local);
}

// One layer's planes a round writes at a lane's position.
struct WrittenPlanes {
  uint8_t *k_codes, *v_codes, *k_meta, *v_meta;
  __nv_bfloat16 *block_keys;
};

// Per (layer, lane): the K and V code rows of both heads at the lane's position (64 words), their
// metadata (8), the key slot of the position's block (64).
constexpr int kWrittenWords = 64 + 8 + 64;

// Thread w of CTA (layer, lane) gathers word w of what the round writes there into `out`, or, with
// `poison`, sets it to all ones in the planes.
__global__ void written_words(const WrittenPlanes *planes, const int32_t *tables, int32_t logical_pages,
                              const int32_t *slots, const int32_t *positions, int32_t lanes, uint32_t *out,
                              bool poison) {
  const int layer = static_cast<int>(blockIdx.x) / lanes, lane = static_cast<int>(blockIdx.x) % lanes;
  const int w = static_cast<int>(threadIdx.x);
  const WrittenPlanes p = planes[layer];
  const int32_t pos = positions[lane], slot = slots[lane];
  const int32_t page = tables[static_cast<size_t>(slot) * logical_pages + (pos >> 6)];
  const int32_t off = pos & 63;
  uint32_t *word = nullptr;
  if (w < 64) {
    const int role = w / 32, head = (w / 16) % 2;
    uint8_t *row = (role != 0 ? p.v_codes : p.k_codes) + ((static_cast<size_t>(page) * KVH + head) * 64 + off) * 64;
    word = reinterpret_cast<uint32_t *>(row) + w % 16;
  } else if (w < 72) {
    const int m = w - 64, role = m / 4, head = (m / 2) % 2;
    uint8_t *row = (role != 0 ? p.v_meta : p.k_meta) + ((static_cast<size_t>(page) * KVH + head) * 64 + off) * 8;
    word = reinterpret_cast<uint32_t *>(row) + m % 2;
  } else {
    word = reinterpret_cast<uint32_t *>(p.block_keys + (static_cast<size_t>(page) * ix::kBlocksPerPage + off / 4) * IXD) +
           (w - 72);
  }
  if (poison) {
    *word = 0xFFFFFFFFU;
  } else {
    out[(static_cast<size_t>(layer) * lanes + lane) * kWrittenWords + w] = *word;
  }
}

void *device_alloc(std::size_t bytes) {
  void *p = nullptr;
  CUDA_OK(cudaMalloc(&p, bytes));
  return p;
}

void bf16_fill(void *p, std::size_t n, uint32_t seed, float lo, float hi, cudaStream_t stream = nullptr) {
  fill_bf16<<<1024, 256, 0, stream>>>(static_cast<__nv_bfloat16 *>(p), n, seed, lo, hi);
  CUDA_OK(cudaGetLastError());
}

// The E4M3FN value of a code.
double e4m3(uint8_t code) {
  const int e = (code >> 3) & 0xF;
  const int m = code & 7;
  const double v = e == 0 ? m / 8.0 * std::ldexp(1.0, -6) : (1.0 + m / 8.0) * std::ldexp(1.0, e - 7);
  return (code & 0x80) != 0 ? -v : v;
}

// The rms of a uniformly drawn finite code.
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
  CUDA_OK(cudaMemset(p, 0, bytes));
  const std::size_t codes = static_cast<std::size_t>(rows) * cols;
  fill_codes<<<1024, 256>>>(p, codes, seed);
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

struct Layer {
  fn::QsaWeights qsa;
  fn::HcWeights hc;
};

Layer make_layer(int l) {
  const auto seed = static_cast<uint32_t>(64 * l + 7);
  Layer layer;
  // The mix's output (the QSA input) is about half the unit rms of its input; the gated attention
  // output (o_proj's input) about 0.3.
  fn::QsaWeights &w = layer.qsa;
  w.q_proj = fp8_linear(qsa::kQProjWidth, kHidden, seed + 1, 0.5, 1.0);
  w.k_proj = fp8_linear(qsa::kKvWidth, kHidden, seed + 3, 0.5, 1.0);
  w.v_proj = fp8_linear(qsa::kKvWidth, kHidden, seed + 5, 0.5, 1.0);
  w.o_proj = fp8_linear(kHidden, qsa::kOutWidth, seed + 7, 0.3, 0.5);
  w.q_norm = bf16_vector(D, seed + 9, -0.25F, 0.25F);
  w.k_norm = bf16_vector(D, seed + 11, -0.25F, 0.25F);
  w.indexer.qk_proj = fp8_linear((kIxHeads + 1) * IXD, kHidden, seed + 13, 0.5, 1.0);
  w.indexer.q_norm = bf16_vector(IXD, seed + 15, -0.25F, 0.25F);
  w.indexer.k_norm = bf16_vector(IXD, seed + 17, -0.25F, 0.25F);
  fn::HcWeights &hc = layer.hc;
  hc.hc_norm = bf16_vector(kWidth, seed + 19, -0.2F, 0.2F);
  hc.mix_down = fp8_linear(kRank, kWidth, seed + 21, 1.0, 1.0);
  hc.mix_up = fp8_linear(kWidth, kRank, seed + 23, 1.0, 1.0);
  hc.block_inject = bf16_vector(kStreams * kWidth, seed + 25, -0.02F, 0.02F);
  return layer;
}

// One layer's K/V and indexer pages; its residual window and tail keys live in the round's
// mutable state (below), so one copy restores and one count compares them.
struct LayerStore {
  uint8_t *k_codes = nullptr, *v_codes = nullptr, *k_meta = nullptr, *v_meta = nullptr;
  __nv_bfloat16 *block_keys = nullptr;
  __nv_bfloat16 *res_k = nullptr, *res_v = nullptr, *tail = nullptr;
};

struct Variant {
  std::string name;
  bool today = false;
  bool mix_only = false;
  qsa::DecodeRoute route;
};

std::vector<Variant> all_variants() {
  std::vector<Variant> v;
  v.push_back({"today", true, false, {}});
  v.push_back({"fork", false, false, qsa::DecodeRoute{true, false}});
  v.push_back({"fork+post", false, false, qsa::DecodeRoute{true, true}});
  return v;
}

// The words of `a` and `b` (n bytes each, a multiple of 4) that differ.
unsigned long long mismatches(const void *a, const void *b, std::size_t bytes, unsigned long long *d_count) {
  CUDA_OK(cudaMemset(d_count, 0, sizeof(unsigned long long)));
  count_mismatch<<<1024, 256>>>(static_cast<const uint32_t *>(a), static_cast<const uint32_t *>(b), bytes / 4, d_count);
  CUDA_OK(cudaGetLastError());
  unsigned long long n = 0;
  CUDA_OK(cudaMemcpy(&n, d_count, sizeof(n), cudaMemcpyDeviceToHost));
  return n;
}

int kernel_nodes(cudaGraph_t graph) {
  std::size_t count = 0;
  CUDA_OK(cudaGraphGetNodes(graph, nullptr, &count));
  std::vector<cudaGraphNode_t> nodes(count);
  CUDA_OK(cudaGraphGetNodes(graph, nodes.data(), &count));
  int kernels = 0;
  for (cudaGraphNode_t node : nodes) {
    cudaGraphNodeType type;
    CUDA_OK(cudaGraphNodeGetType(node, &type));
    kernels += type == cudaGraphNodeTypeKernel ? 1 : 0;
  }
  return kernels;
}

std::vector<int> parse_list(const char *s) {
  std::vector<int> out;
  for (const char *p = s; *p != '\0';) {
    out.push_back(std::atoi(p));
    const char *comma = std::strchr(p, ',');
    if (comma == nullptr) break;
    p = comma + 1;
  }
  return out;
}

}  // namespace

int main(int argc, char **argv) {
  int layers = 12;
  int replays = 30;
  int only_rows = 0;
  int bound = 262144;
  int columns = 1;
  std::vector<int> contexts = {1024, 8192, 65536};
  std::string only_variant;
  for (int i = 1; i + 1 < argc; i += 2) {
    if (std::strcmp(argv[i], "--columns") == 0) {
      columns = std::min(kMaxRows, std::max(1, std::atoi(argv[i + 1])));
    } else if (std::strcmp(argv[i], "--layers") == 0) {
      layers = std::max(1, std::atoi(argv[i + 1]));
    } else if (std::strcmp(argv[i], "--replays") == 0) {
      replays = std::max(1, std::atoi(argv[i + 1]));
    } else if (std::strcmp(argv[i], "--rows") == 0) {
      only_rows = std::atoi(argv[i + 1]);
    } else if (std::strcmp(argv[i], "--context") == 0) {
      contexts = parse_list(argv[i + 1]);
    } else if (std::strcmp(argv[i], "--variant") == 0) {
      only_variant = argv[i + 1];
    } else if (std::strcmp(argv[i], "--bound") == 0) {
      bound = std::atoi(argv[i + 1]);
    } else {
      std::fprintf(stderr, "unknown argument %s\n", argv[i]);
      return 1;
    }
  }
  int max_context = 0;
  for (int c : contexts) {
    if (c < kMaxRows + 1) {
      std::fprintf(stderr, "a context below %d leaves a lane no history\n", kMaxRows + 1);
      return 1;
    }
    max_context = std::max(max_context, c);
  }
  bound = std::max({bound, max_context, kSelWidth + 1});
  // ignis_moe_prepare prepares the FP8 linear too.
  if (ignis_moe_prepare() != 0) {
    std::fprintf(stderr, "ignis_moe_prepare: %s\n", ignis_moe_last_error());
    return 1;
  }
  std::size_t free0 = 0, total = 0;
  CUDA_OK(cudaMemGetInfo(&free0, &total));
  std::size_t min_free = free0;

  fn::Geometry g;
  g.streams = kStreams;
  g.hidden = kHidden;
  g.hc_rank = kRank;
  g.rms_norm_eps = 1e-6F;
  g.q_heads = qsa::kQHeads;
  g.kv_heads = KVH;
  g.head_dim = D;
  g.rotary_dim = qsa::kRotaryDim;
  g.indexer_heads = kIxHeads;
  g.indexer_head_dim = IXD;
  g.indexer_kv_heads = 1;
  g.compress_ratio = ix::kCompress;
  g.indexer_budget = 2048;
  ix::Rope rope;
  for (int i = 0; i < qsa::kRotaryDim / 2; ++i) {
    rope.inv_freq[i] = static_cast<float>(1.0 / std::pow(1.0e7, 2.0 * i / qsa::kRotaryDim));
  }

  std::vector<Layer> w;
  for (int l = 0; l < layers; ++l) w.push_back(make_layer(l));

  // Lane i: slot (3 i + 1) % 8 (scattered, and a permutation of the pool at eight lanes). The lanes
  // a run times get pages, every one's logical pages shuffled over the physical ones; the other
  // slots' table rows are never read.
  const int lanes_used = only_rows > 0 ? std::min(only_rows, kMaxRows) : kMaxRows;
  std::vector<int32_t> lane_slots(kMaxRows);
  for (int i = 0; i < kMaxRows; ++i) lane_slots[static_cast<std::size_t>(i)] = (3 * i + 1) % kSlots;
  const int logical_pages = (max_context + 63) / 64 + 1;
  const int pages = lanes_used * logical_pages;
  std::vector<int32_t> physical(static_cast<std::size_t>(pages));
  for (int i = 0; i < pages; ++i) physical[static_cast<std::size_t>(i)] = i;
  std::shuffle(physical.begin(), physical.end(), std::mt19937(0x9A9E5U));
  std::vector<int32_t> tables(static_cast<std::size_t>(kSlots) * logical_pages, 0);
  for (int i = 0; i < lanes_used; ++i) {
    for (int j = 0; j < logical_pages; ++j) {
      tables[static_cast<std::size_t>(lane_slots[static_cast<std::size_t>(i)]) * logical_pages + j] =
          physical[static_cast<std::size_t>(i) * logical_pages + j];
    }
  }
  auto *d_tables = static_cast<int32_t *>(device_alloc(tables.size() * 4));
  CUDA_OK(cudaMemcpy(d_tables, tables.data(), tables.size() * 4, cudaMemcpyHostToDevice));

  // The mutable state a round writes in place beside its rows: per layer the residual window (K, V)
  // and the tail keys, then the ring words the layers share.
  const std::size_t window_bytes = static_cast<std::size_t>(kSlots) * kWindowRows * KVH * D * 2;
  const std::size_t tail_bytes = static_cast<std::size_t>(kSlots) * (ix::kCompress - 1) * IXD * 2;
  const std::size_t layer_state = 2 * window_bytes + tail_bytes;
  const std::size_t ring_bytes = static_cast<std::size_t>(kSlots) * (512 / 32) * 4;
  const std::size_t state_bytes = layer_state * layers + ring_bytes;
  auto *state = static_cast<uint8_t *>(device_alloc(state_bytes));
  auto *state0 = static_cast<uint8_t *>(device_alloc(state_bytes));
  auto *state_ref = static_cast<uint8_t *>(device_alloc(state_bytes));
  auto *ring = reinterpret_cast<uint32_t *>(state + layer_state * layers);

  std::vector<LayerStore> store(static_cast<std::size_t>(layers));
  std::vector<WrittenPlanes> written(static_cast<std::size_t>(layers));
  const std::size_t code_bytes = static_cast<std::size_t>(pages) * KVH * 64 * 64;
  const std::size_t meta_bytes = static_cast<std::size_t>(pages) * KVH * 64 * 8;
  const std::size_t key_bytes = static_cast<std::size_t>(pages) * ix::kBlocksPerPage * IXD * 2;
  for (int l = 0; l < layers; ++l) {
    LayerStore &s = store[static_cast<std::size_t>(l)];
    s.k_codes = static_cast<uint8_t *>(device_alloc(code_bytes));
    s.v_codes = static_cast<uint8_t *>(device_alloc(code_bytes));
    s.k_meta = static_cast<uint8_t *>(device_alloc(meta_bytes));
    s.v_meta = static_cast<uint8_t *>(device_alloc(meta_bytes));
    s.block_keys = static_cast<__nv_bfloat16 *>(device_alloc(key_bytes));
    uint8_t *at = state + layer_state * static_cast<std::size_t>(l);
    s.res_k = reinterpret_cast<__nv_bfloat16 *>(at);
    s.res_v = reinterpret_cast<__nv_bfloat16 *>(at + window_bytes);
    s.tail = reinterpret_cast<__nv_bfloat16 *>(at + 2 * window_bytes);
    for (void *p : {static_cast<void *>(s.k_codes), static_cast<void *>(s.v_codes), static_cast<void *>(s.k_meta),
                    static_cast<void *>(s.v_meta)}) {
      CUDA_OK(cudaMemset(p, 0, p == s.k_meta || p == s.v_meta ? meta_bytes : code_bytes));
    }
    written[static_cast<std::size_t>(l)] = WrittenPlanes{s.k_codes, s.v_codes, s.k_meta, s.v_meta, s.block_keys};
  }
  auto *d_written = static_cast<WrittenPlanes *>(device_alloc(written.size() * sizeof(WrittenPlanes)));
  CUDA_OK(cudaMemcpy(d_written, written.data(), written.size() * sizeof(WrittenPlanes), cudaMemcpyHostToDevice));
  const auto kv_of = [&](int l) {
    const LayerStore &s = store[static_cast<std::size_t>(l)];
    qsa::Kv kv;
    kv.kv_format = IGNIS_KV_FORMAT_HQ_E8_2B;
    kv.block_tables = d_tables;
    kv.logical_pages = logical_pages;
    kv.slots = kSlots;
    kv.k = s.k_codes;
    kv.v = s.v_codes;
    kv.k_meta = s.k_meta;
    kv.v_meta = s.v_meta;
    kv.residual_k = s.res_k;
    kv.residual_v = s.res_v;
    kv.ring = ring;
    return kv;
  };
  const auto paged_of = [&](int l) {
    const LayerStore &s = store[static_cast<std::size_t>(l)];
    ix::Paged p;
    p.block_tables = d_tables;
    p.logical_pages = logical_pages;
    p.block_keys = s.block_keys;
    p.tail_keys = s.tail;
    return p;
  };

  auto *d_slots = static_cast<int32_t *>(device_alloc(kMaxRows * sizeof(int32_t)));
  auto *d_positions = static_cast<int32_t *>(device_alloc(kMaxRows * sizeof(int32_t)));
  auto *d_zero = static_cast<int32_t *>(device_alloc(sizeof(int32_t)));
  CUDA_OK(cudaMemcpy(d_slots, lane_slots.data(), kMaxRows * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemset(d_zero, 0, sizeof(int32_t)));
  // The history's K/V, appended as a prefill leaves it.
  const std::size_t history_bytes = static_cast<std::size_t>(max_context) * KVH * D * 2;
  void *hist_k = device_alloc(history_bytes);
  void *hist_v = device_alloc(history_bytes);
  // Every layer's selection, ids then counts.
  const std::size_t sel_layer = static_cast<std::size_t>(kMaxRows) * kSelWidth + kMaxRows;
  const std::size_t sel_bytes = sel_layer * layers * sizeof(int32_t);
  auto *sel = static_cast<int32_t *>(device_alloc(sel_bytes));
  auto *sel_ref = static_cast<int32_t *>(device_alloc(sel_bytes));
  const std::size_t written_capacity = static_cast<std::size_t>(layers) * kMaxRows * kWrittenWords * 4;
  auto *got_rows = static_cast<uint32_t *>(device_alloc(written_capacity));
  auto *ref_rows = static_cast<uint32_t *>(device_alloc(written_capacity));
  auto *poisoned_rows = static_cast<uint32_t *>(device_alloc(written_capacity));
  auto *d_count = static_cast<unsigned long long *>(device_alloc(sizeof(unsigned long long)));
  // A verify call's records (--columns): every layer's raw indexer keys, [layer][kMaxRows][IXD] BF16.
  fn::VerifyRecords records;
  records.rows = kMaxRows;
  records.valid_columns = d_zero;  // the attention half reads none of the GDN records
  records.indexer_layer_bytes = static_cast<std::size_t>(kMaxRows) * IXD * 2;
  records.indexer_keys = device_alloc(records.indexer_layer_bytes * layers);

  cudaStream_t stream = nullptr;
  CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  fn::SideBranch side;
  std::string side_error;
  if (!side.create(&side_error)) {
    std::fprintf(stderr, "%s\n", side_error.c_str());
    return 1;
  }
  const double layer_mb =
      (ignis_fp8_payload_bytes(qsa::kQProjWidth, kHidden) + 2 * ignis_fp8_payload_bytes(qsa::kKvWidth, kHidden) +
       ignis_fp8_payload_bytes(kHidden, qsa::kOutWidth) + ignis_fp8_payload_bytes((kIxHeads + 1) * IXD, kHidden) +
       ignis_fp8_payload_bytes(kRank, kWidth) + ignis_fp8_payload_bytes(kWidth, kRank)) /
      1e6;
  std::printf("flash-next QSA attention half: %d layers of (attention mix, indexer, QSA attention), hq-e8-2b K/V, FP8 "
              "projections, weights ~%.0f MB a layer; graph bound %d tokens; fusions Qsa %s, Score %s, HcNorm %s, "
              "Inject %s; us per layer, median of %d interleaved replays\n",
              layers, layer_mb, bound, fn::fused(fn::Fusion::Qsa) ? "on" : "off",
              fn::fused(fn::Fusion::Score) ? "on" : "off", fn::fused(fn::Fusion::HcNorm) ? "on" : "off",
              fn::fused(fn::Fusion::Inject) ? "on" : "off", replays);

  double kill_saved = -1e30;
  std::string kill_best;
  bool kill_measured = false;
  for (const int context : contexts) {
    // Lane i at position context - 1 - i: its history [0, position) appended, its block and tail
    // keys random, the ring and window cleared first (the ring bits are only ever set).
    std::vector<int32_t> positions(kMaxRows);
    for (int i = 0; i < kMaxRows; ++i) positions[static_cast<std::size_t>(i)] = context - 1 - i;
    CUDA_OK(cudaMemcpy(d_positions, positions.data(), kMaxRows * sizeof(int32_t), cudaMemcpyHostToDevice));
    // Every fill on `stream`, in order before the appends that read it (the default stream does
    // not order a non-blocking one: an append could encode history rows not yet drawn).
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemsetAsync(state, 0, state_bytes, stream));
    for (int l = 0; l < layers; ++l) {
      const LayerStore &s = store[static_cast<std::size_t>(l)];
      bf16_fill(s.block_keys, key_bytes / 2, 0xB10C + 97 * l + context, -1.0F, 1.0F, stream);
      bf16_fill(s.tail, tail_bytes / 2, 0x7A11 + 97 * l + context, -1.0F, 1.0F, stream);
      for (int i = 0; i < lanes_used; ++i) {
        const int32_t n = positions[static_cast<std::size_t>(i)];
        bf16_fill(hist_k, static_cast<std::size_t>(n) * KVH * D, 0x4B00 + 131 * l + 7 * i, -1.0F, 1.0F, stream);
        bf16_fill(hist_v, static_cast<std::size_t>(n) * KVH * D, 0x5600 + 131 * l + 7 * i, -1.0F, 1.0F, stream);
        fn::Batch fill;
        fill.lanes = 1;
        fill.tokens = n;
        fill.slots = d_slots + i;
        fill.positions = d_zero;
        fill.max_visible = n;
        if (const char *st = qsa::append(g, kv_of(l), fill, static_cast<const __nv_bfloat16 *>(hist_k),
                                         static_cast<const __nv_bfloat16 *>(hist_v), stream)) {
          std::fprintf(stderr, "context %d: the history's append: %s\n", context, st);
          return 1;
        }
      }
    }
    CUDA_OK(cudaStreamSynchronize(stream));
    CUDA_OK(cudaMemcpy(state0, state, state_bytes, cudaMemcpyDeviceToDevice));
    CUDA_OK(cudaDeviceSynchronize());

    std::vector<int> row_counts = {1, 3, 8};
    if (columns > 1) {
      row_counts.clear();
      for (int rows = columns; rows <= kMaxRows; rows += columns) row_counts.push_back(rows);
    }
    for (int rows : row_counts) {
      if (only_rows > 0 && rows != only_rows) continue;
      // The written rows' words of this row count's lanes (written_words lays them out first).
      const std::size_t rows_written = static_cast<std::size_t>(layers) * rows * kWrittenWords * 4;
      const std::size_t hidden_bytes = static_cast<std::size_t>(rows) * kWidth * 2;
      const std::size_t xy_bytes = static_cast<std::size_t>(rows) * kHidden * 2;
      void *hidden0 = device_alloc(hidden_bytes);
      bf16_fill(hidden0, hidden_bytes / 2, 0x41 + rows, -2.0F, 2.0F);
      void *hidden0_other = device_alloc(hidden_bytes);  // the power run's: another draw
      bf16_fill(hidden0_other, hidden_bytes / 2, 0x6A + rows, -2.0F, 2.0F);
      void *hidden = device_alloc(hidden_bytes);
      void *hidden_ref = device_alloc(hidden_bytes);
      void *x = device_alloc(xy_bytes);
      void *y = device_alloc(xy_bytes);
      void *y_ref = device_alloc(xy_bytes);
      auto *inj = static_cast<float *>(device_alloc(2 * static_cast<std::size_t>(rows) * kStreams * 4));
      float *injections[2] = {inj, inj + static_cast<std::size_t>(rows) * kStreams};
      const std::size_t arena =
          std::max({fn::fn_hc_mix_scratch_bytes(g, rows), fn::fn_indexer_select_scratch_bytes(g, rows, bound),
                    fn::fn_qsa_attention_scratch_bytes(g, rows, rows)}) +
          (1u << 20);
      ninfer::DeviceArena scratch(arena);
      {
        std::size_t free_now = 0;
        CUDA_OK(cudaMemGetInfo(&free_now, &total));
        min_free = std::min(min_free, free_now);
      }
      fn::Batch batch;
      batch.lanes = rows / columns;
      batch.tokens = columns;
      batch.slots = d_slots;
      batch.positions = d_positions;
      batch.max_visible = bound;
      batch.verify = columns > 1 ? &records : nullptr;
      const void *start = hidden0;

      // The halves of one variant on `stream`.
      const auto chain = [&](const Variant &v) {
        CUDA_OK(cudaMemcpyAsync(hidden, start, hidden_bytes, cudaMemcpyDeviceToDevice, stream));
        fn::PendingInject pending;
        for (int l = 0; l < layers; ++l) {
          const Layer &lw = w[static_cast<std::size_t>(l)];
          float *mix_inj = injections[l & 1];
          if (fn::fn_hc_mix_after(g, lw.hc, pending, hidden, rows, x, mix_inj, scratch, stream) != 0) return false;
          pending = fn::PendingInject{};
          if (!v.mix_only) {
            fn::Selection selection;
            selection.tokens = sel + sel_layer * static_cast<std::size_t>(l);
            selection.counts = selection.tokens + static_cast<std::size_t>(kMaxRows) * kSelWidth;
            if (v.today) {
              if (ix::run(g, paged_of(l), rope, l, lw.qsa.indexer, batch, x, selection, scratch, stream) != 0 ||
                  qsa::run(g, kv_of(l), rope, lw.qsa, batch, x, selection, y, scratch, stream) != 0) {
                return false;
              }
            } else if (qsa::run_decode(g, kv_of(l), paged_of(l), rope, lw.qsa, batch, x, selection, y, scratch, stream,
                                       side, v.route, l) != 0) {
              return false;
            }
          }
          pending.y = y;
          pending.inj = mix_inj;
        }
        return fn::fn_hc_flush(g, pending, hidden, rows, stream) == 0;
      };
      const auto fail = [&](const Variant &v, const char *what) {
        std::fprintf(stderr, "context %d, rows %d, %s: %s failed: %s\n", context, rows, v.name.c_str(), what,
                     fn::fn_last_error());
        std::exit(1);
      };
      const auto written_launch = [&](uint32_t *out, bool poison) {
        written_words<<<static_cast<unsigned>(layers * rows), kWrittenWords, 0, stream>>>(
            d_written, d_tables, logical_pages, d_slots, d_positions, rows, out, poison);
        CUDA_OK(cudaGetLastError());
      };
      // From the start state over poisoned scratch, selections and written rows: all on `stream`,
      // and the device idle after it.
      const auto restore = [&] {
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaMemcpyAsync(state, state0, state_bytes, cudaMemcpyDeviceToDevice, stream));
        CUDA_OK(cudaMemsetAsync(scratch.base(), 0xFF, scratch.capacity(), stream));
        CUDA_OK(cudaMemsetAsync(x, 0xFF, xy_bytes, stream));
        CUDA_OK(cudaMemsetAsync(y, 0xFF, xy_bytes, stream));
        CUDA_OK(cudaMemsetAsync(sel, 0xFF, sel_bytes, stream));
        written_launch(nullptr, true);
        CUDA_OK(cudaDeviceSynchronize());
      };
      // Words differing from today's graph run.
      struct Diff {
        unsigned long long out = 0, kv = 0, sel = 0;
        bool zero() const { return out == 0 && kv == 0 && sel == 0; }
      };
      const auto diff = [&] {
        CUDA_OK(cudaStreamSynchronize(stream));
        written_launch(got_rows, false);
        CUDA_OK(cudaStreamSynchronize(stream));
        Diff d;
        d.out = mismatches(hidden, hidden_ref, hidden_bytes, d_count) + mismatches(y, y_ref, xy_bytes, d_count);
        d.kv = mismatches(got_rows, ref_rows, rows_written, d_count) + mismatches(state, state_ref, state_bytes, d_count);
        d.sel = mismatches(sel, sel_ref, sel_bytes, d_count);
        return d;
      };
      const auto describe = [](const Diff &d) {
        if (d.zero()) return std::string("PASS");
        return "FAIL (" + std::to_string(d.out) + " out, " + std::to_string(d.kv) + " kv, " + std::to_string(d.sel) +
               " sel words)";
      };

      std::vector<Variant> variants;
      Variant mix;
      mix.name = "mix only";
      mix.mix_only = true;
      variants.push_back(mix);
      for (const Variant &v : all_variants()) {
        if (v.today || only_variant.empty() || v.name == only_variant) variants.push_back(v);
      }
      std::vector<cudaGraphExec_t> execs(variants.size(), nullptr);
      std::vector<int> nodes(variants.size(), 0);
      std::vector<std::string> graph_bits(variants.size()), eager_bits(variants.size());
      for (std::size_t i = 0; i < variants.size(); ++i) {
        const Variant &v = variants[i];
        cudaGraph_t graph = nullptr;
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        const bool ok = chain(v);
        const cudaError_t ended = cudaStreamEndCapture(stream, &graph);
        if (!ok) fail(v, "capture");
        CUDA_OK(ended);
        nodes[i] = kernel_nodes(graph);
        CUDA_OK(cudaGraphInstantiate(&execs[i], graph, 0));
        CUDA_OK(cudaGraphDestroy(graph));
        if (v.mix_only) continue;
        restore();
        CUDA_OK(cudaGraphLaunch(execs[i], stream));
        CUDA_OK(cudaStreamSynchronize(stream));
        if (v.today) {
          CUDA_OK(cudaMemcpy(hidden_ref, hidden, hidden_bytes, cudaMemcpyDeviceToDevice));
          CUDA_OK(cudaMemcpy(y_ref, y, xy_bytes, cudaMemcpyDeviceToDevice));
          written_launch(ref_rows, false);
          CUDA_OK(cudaStreamSynchronize(stream));
          CUDA_OK(cudaMemcpy(state_ref, state, state_bytes, cudaMemcpyDeviceToDevice));
          CUDA_OK(cudaMemcpy(sel_ref, sel, sel_bytes, cudaMemcpyDeviceToDevice));
          // The comparison's power. A finite residual; written rows and state that moved; lists that
          // are a real top-k past the dense threshold (a token older than the most recent 2,051).
          CUDA_OK(cudaMemset(d_count, 0, sizeof(unsigned long long)));
          count_nonfinite<<<256, 256>>>(static_cast<const uint16_t *>(hidden_ref), hidden_bytes / 2, d_count);
          CUDA_OK(cudaGetLastError());
          unsigned long long nonfinite = 0;
          CUDA_OK(cudaMemcpy(&nonfinite, d_count, sizeof(nonfinite), cudaMemcpyDeviceToHost));
          written_launch(poisoned_rows, true);  // the poison pattern, in the planes and gathered
          written_launch(poisoned_rows, false);
          CUDA_OK(cudaStreamSynchronize(stream));
          const unsigned long long moved_rows = mismatches(ref_rows, poisoned_rows, rows_written, d_count);
          const unsigned long long moved_state = mismatches(state_ref, state0, state_bytes, d_count);
          std::vector<int32_t> lists(sel_layer * layers);
          CUDA_OK(cudaMemcpy(lists.data(), sel_ref, sel_bytes, cudaMemcpyDeviceToHost));
          int chosen = 0;
          for (int l = 0; l < layers; ++l) {
            for (int r = 0; r < rows; ++r) {
              const int32_t *ids = lists.data() + sel_layer * l + static_cast<std::size_t>(r) * kSelWidth;
              const int32_t visible = positions[static_cast<std::size_t>(r)] + 1;
              bool older = false;
              for (int t = 0; t < kSelWidth; ++t) older = older || (ids[t] >= 0 && ids[t] < visible - kSelWidth);
              chosen += older ? 1 : 0;
            }
          }
          // The same chain, eagerly, from another residual: the comparison must see it in every part
          // (the lists only past the dense threshold, below which a list is every visible token).
          restore();
          start = hidden0_other;
          if (!chain(v)) fail(v, "the power run");
          start = hidden0;
          const Diff apart = diff();
          std::printf("context %d, rows %d: today's run: %llu non-finite residual values; %llu written-row and %llu "
                      "state words moved; %d of %d layer rows select past the newest %d tokens; from another "
                      "residual: %llu out, %llu kv, %llu sel words differ\n",
                      context, rows, nonfinite, moved_rows, moved_state, chosen, layers * rows, kSelWidth, apart.out,
                      apart.kv, apart.sel);
          const bool sparse_context = context > kSelWidth;
          if (nonfinite != 0 || moved_rows == 0 || moved_state == 0 || (sparse_context && chosen == 0) ||
              apart.out == 0 || apart.kv == 0 || (sparse_context && apart.sel == 0)) {
            std::fprintf(stderr, "context %d, rows %d: today's run has no power for the bit comparison\n", context,
                         rows);
            return 1;
          }
          graph_bits[i] = "reference";
        } else {
          graph_bits[i] = describe(diff());
        }
        restore();
        if (!chain(v)) fail(v, "eager run");
        eager_bits[i] = describe(diff());
      }

      // Interleaved timing: each round replays every graph once.
      for (std::size_t i = 0; i < variants.size(); ++i) {
        for (int k = 0; k < 3; ++k) CUDA_OK(cudaGraphLaunch(execs[i], stream));
      }
      CUDA_OK(cudaStreamSynchronize(stream));
      cudaEvent_t t0, t1;
      CUDA_OK(cudaEventCreate(&t0));
      CUDA_OK(cudaEventCreate(&t1));
      std::vector<std::vector<float>> ms(variants.size());
      for (int round = 0; round < replays; ++round) {
        for (std::size_t i = 0; i < variants.size(); ++i) {
          CUDA_OK(cudaEventRecord(t0, stream));
          CUDA_OK(cudaGraphLaunch(execs[i], stream));
          CUDA_OK(cudaEventRecord(t1, stream));
          CUDA_OK(cudaEventSynchronize(t1));
          float m = 0.0F;
          CUDA_OK(cudaEventElapsedTime(&m, t0, t1));
          ms[i].push_back(m);
        }
      }
      std::vector<double> per_layer(variants.size());
      for (std::size_t i = 0; i < variants.size(); ++i) {
        std::sort(ms[i].begin(), ms[i].end());
        per_layer[i] = 1e3 * ms[i][ms[i].size() / 2] / layers;
      }
      const double mix_us = per_layer[0];
      double today_us = 0.0;
      for (std::size_t i = 0; i < variants.size(); ++i) {
        if (variants[i].today) today_us = per_layer[i];
      }
      std::printf("context %d, rows %d (lanes at slots", context, rows);
      for (int i = 0; i < rows; ++i) std::printf(" %d", lane_slots[static_cast<std::size_t>(i)]);
      std::printf(", positions %d..%d)\n", positions[0], positions[static_cast<std::size_t>(rows - 1)]);
      std::printf("  %-24s %9s %9s %9s %8s  %-12s %s\n", "variant", "half us", "core us", "saved us", "kernels",
                  "graph bits", "eager bits");
      for (std::size_t i = 0; i < variants.size(); ++i) {
        const Variant &v = variants[i];
        if (v.mix_only) {
          std::printf("  %-24s %9.2f %9s %9s %8.1f\n", v.name.c_str(), per_layer[i], "-", "-",
                      static_cast<double>(nodes[i]) / layers);
          continue;
        }
        std::printf("  %-24s %9.2f %9.2f %9.2f %8.1f  %-12s %s\n", v.name.c_str(), per_layer[i], per_layer[i] - mix_us,
                    today_us - per_layer[i], static_cast<double>(nodes[i]) / layers, graph_bits[i].c_str(),
                    eager_bits[i].c_str());
        if (rows == 1 && context == 8192 && !v.today && graph_bits[i] == "PASS" && eager_bits[i] == "PASS" &&
            today_us - per_layer[i] > kill_saved) {
          kill_saved = today_us - per_layer[i];
          kill_best = v.name;
        }
      }
      if (rows == 1 && context == 8192) kill_measured = true;
      CUDA_OK(cudaEventDestroy(t0));
      CUDA_OK(cudaEventDestroy(t1));
      for (cudaGraphExec_t e : execs) CUDA_OK(cudaGraphExecDestroy(e));
      for (void *p : {hidden0, hidden0_other, hidden, hidden_ref, x, y, y_ref, static_cast<void *>(inj)}) {
        CUDA_OK(cudaFree(p));
      }
    }
  }
  std::printf("device memory this run held at its peak: ~%.2f GB\n", static_cast<double>(free0 - min_free) / 1e9);
  if (kill_measured) {
    if (kill_best.empty()) {
      std::printf("kill rule (one row, 8,192 tokens, bit-identical variants): no variant passed both bit checks: KILL\n");
    } else {
      std::printf("kill rule (one row, 8,192 tokens, bit-identical variants): best %s saves %.2f us a layer: %s\n",
                  kill_best.c_str(), kill_saved, kill_saved >= 25.0 ? "GO (>= 25)" : "KILL (< 25)");
    }
  }
  side.destroy();
  CUDA_OK(cudaStreamDestroy(stream));
  return 0;
}
