// Flash-Next's GDN attention half of a decode round at the model's geometry -- OURS, and NOT a
// CTest test (a timing is a finding, not a pass/fail; docs/agents/testing.md).
//
// `--layers` (36, the model's GDN layers) halves of the round as program.cu's forward runs them:
// the attention mix (fn_hc_mix_after, the previous half's inject pending), then the GDN layer core,
// each layer with weights of its own in the real shapes and formats (FP8 row-scale projections
// and mixes, BF16 conv, gating and norm weights; ~64 MB a layer, so every one streams from DRAM),
// its own conv taps and recurrent state, the lanes at scattered slots. A variant's halves are
// captured into one CUDA graph, as the decode round replays them; the residual is restored by a
// copy at the graph's head. Variants: `today` (gdn::run with fusion.h's GdnChain off, the round's
// route before the chain) and the decode
// chain's routes (gdn_decode.h): `unfused` (gdn::run's five stages, the GEMVs with their codes
// loaded at once), `fused` (three stages), each plain or `+pdl` (every launch after the first a
// programmatic dependent of the one before it, its weights or state loaded before its wait), the fused
// recurrence at 8 warps a CTA, or 16 or 32 (`/w16`, `/w32`). `mix only` is the same graph with no
// GDN core, for the core's share.
//
// Bits: every variant's graph runs once, and its halves once eagerly, from the same residual and
// lane states over poisoned scratch; the final residual, the last layer's output and every layer's
// conv taps and recurrent state are compared with today's graph run, word for word.
// Timing: interleaved rounds, each replaying every variant's graph once; the median replay is
// divided by the layers. Timing wants the card to itself.
//
//   ignis_kernel_flash_next_gdn_round_bench [--layers 36] [--replays 30] [--rows N] [--variant NAME]
//                                           [--columns K1]
//
// --rows times one row count only (default 1, 3 and 8); --variant one variant beside today.
// --columns (2..8): verify calls of that many columns a lane instead (1, 2, ... lanes up to 8 rows),
// with their records (every column valid); `today` is gdn::run's verify route (the vendored replay
// record), the variants the chain's verify form (gdn_decode.h run_verify, fused only); the bits
// compare the records too, and the lane states must not move.

#include "flash_next/fusion.h"
#include "flash_next/gdn.h"
#include "flash_next/gdn_decode.h"
#include "flash_next/hc.h"

#include "ignis_fp8_linear.h"
#include "ignis_moe.h"

#include "core/arena.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace fn = ignis::flash_next;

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
constexpr int C = fn::gdn::kConvChannels;
constexpr int VW = fn::gdn::kValueWidth;
constexpr int VH = fn::gdn::kValueHeads;
constexpr int D = fn::gdn::kHeadDim;
constexpr int kSlots = 8;  // the pool's slots: every row count's lanes sit among them
constexpr int kMaxRows = 8;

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

__global__ void fill_f32(float *p, size_t n, uint32_t seed, float lo, float hi) {
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    p[i] = uniform(i, seed, lo, hi);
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

void *device_alloc(std::size_t bytes) {
  void *p = nullptr;
  CUDA_OK(cudaMalloc(&p, bytes));
  return p;
}

void bf16_fill(void *p, std::size_t n, uint32_t seed, float lo, float hi) {
  fill_bf16<<<1024, 256>>>(static_cast<__nv_bfloat16 *>(p), n, seed, lo, hi);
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

void *upload_bf16(const std::vector<float> &v) {
  std::vector<__nv_bfloat16> h(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) h[i] = __float2bfloat16_rn(v[i]);
  void *p = device_alloc(h.size() * 2);
  CUDA_OK(cudaMemcpy(p, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
  return p;
}

struct Layer {
  fn::GdnWeights gdn;
  fn::HcWeights hc;
};

Layer make_layer(int l) {
  const auto seed = static_cast<uint32_t>(64 * l + 7);
  Layer layer;
  // The mix's input is about unit rms, its output (the GDN input) about half that; the gated
  // norm's output too.
  fn::GdnWeights &w = layer.gdn;
  w.in_proj_qkv = fp8_linear(C, kHidden, seed + 1, 0.5, 1.0);
  w.in_proj_z = fp8_linear(VW, kHidden, seed + 3, 0.5, 1.0);
  w.in_proj_a = fp8_linear(VH, kHidden, seed + 5, 0.5, 0.5);
  w.in_proj_b = fp8_linear(VH, kHidden, seed + 7, 0.5, 1.0);
  w.out_proj = fp8_linear(kHidden, VW, seed + 9, 0.5, 0.5);
  w.conv = device_alloc(static_cast<std::size_t>(C) * 4 * 2);
  bf16_fill(const_cast<void *>(w.conv), static_cast<std::size_t>(C) * 4, seed + 11, -0.5F, 0.5F);
  // A_log = log(U(1, 16)) (the checkpoint's init), dt_bias low: a long memory, as the GDN test's.
  std::vector<float> a_log(VH), dt_bias(VH), norm(D);
  for (int h = 0; h < VH; ++h) {
    a_log[h] = std::log(1.0F + 15.0F * static_cast<float>((h * 37 + l * 11) % 97) / 97.0F);
    dt_bias[h] = -5.0F + 3.0F * static_cast<float>((h * 53 + l * 7) % 89) / 89.0F;
  }
  for (int d = 0; d < D; ++d) norm[d] = 0.5F + static_cast<float>((d * 29 + l) % 61) / 61.0F;
  w.a_log = upload_bf16(a_log);
  w.dt_bias = upload_bf16(dt_bias);
  w.norm = upload_bf16(norm);
  fn::HcWeights &hc = layer.hc;
  hc.hc_norm = device_alloc(static_cast<std::size_t>(kWidth) * 2);
  bf16_fill(const_cast<void *>(hc.hc_norm), kWidth, seed + 13, -0.2F, 0.2F);
  hc.mix_down = fp8_linear(kRank, kWidth, seed + 15, 1.0, 1.0);
  hc.mix_up = fp8_linear(kWidth, kRank, seed + 17, 1.0, 1.0);
  hc.block_inject = device_alloc(static_cast<std::size_t>(kStreams) * kWidth * 2);
  bf16_fill(const_cast<void *>(hc.block_inject), static_cast<std::size_t>(kStreams) * kWidth, seed + 19, -0.02F, 0.02F);
  return layer;
}

struct Variant {
  std::string name;
  bool today = false;
  bool mix_only = false;
  fn::gdn::DecodeRoute route;
};

std::vector<Variant> all_variants() {
  std::vector<Variant> v;
  v.push_back({"today", true, false, {}});
  v.push_back({"unfused", false, false, {false, false, 8}});
  v.push_back({"unfused+pdl", false, false, {false, true, 8}});
  v.push_back({"fused", false, false, {true, false, 8}});
  v.push_back({"fused+pdl", false, false, {true, true, 8}});
  v.push_back({"fused+pdl/w16", false, false, {true, true, 16}});
  v.push_back({"fused+pdl/w32", false, false, {true, true, 32}});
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

}  // namespace

int main(int argc, char **argv) {
  int layers = 36;
  int replays = 30;
  int only_rows = 0;
  int columns = 1;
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
    } else if (std::strcmp(argv[i], "--variant") == 0) {
      only_variant = argv[i + 1];
    } else {
      std::fprintf(stderr, "unknown argument %s\n", argv[i]);
      return 1;
    }
  }
  // ignis_moe_prepare prepares the FP8 linear too.
  if (ignis_moe_prepare() != 0) {
    std::fprintf(stderr, "ignis_moe_prepare: %s\n", ignis_moe_last_error());
    return 1;
  }
  fn::set_fused(fn::Fusion::GdnChain, false);  // `today` is gdn::run's own route
  fn::Geometry g;
  g.streams = kStreams;
  g.hidden = kHidden;
  g.hc_rank = kRank;
  g.rms_norm_eps = 1e-6F;
  g.gdn_qk_heads = fn::gdn::kQkHeads;
  g.gdn_value_heads = VH;
  g.gdn_head_dim = D;
  g.gdn_conv_kernel = fn::gdn::kConvKernel;

  std::vector<Layer> w;
  for (int l = 0; l < layers; ++l) w.push_back(make_layer(l));
  // Every layer's lane states, all slots: the working copy, the start, today's end.
  const std::size_t conv_layer = static_cast<std::size_t>(kSlots) * 3 * C * 2;
  const std::size_t rec_layer = static_cast<std::size_t>(kSlots) * VH * D * D * 4;
  const std::size_t conv_bytes = conv_layer * layers, rec_bytes = rec_layer * layers;
  auto *conv = static_cast<uint8_t *>(device_alloc(conv_bytes));
  auto *rec = static_cast<uint8_t *>(device_alloc(rec_bytes));
  auto *conv0 = static_cast<uint8_t *>(device_alloc(conv_bytes));
  auto *rec0 = static_cast<uint8_t *>(device_alloc(rec_bytes));
  auto *conv_ref = static_cast<uint8_t *>(device_alloc(conv_bytes));
  auto *rec_ref = static_cast<uint8_t *>(device_alloc(rec_bytes));
  bf16_fill(conv0, conv_bytes / 2, 0xC0, -1.0F, 1.0F);
  fill_f32<<<1024, 256>>>(reinterpret_cast<float *>(rec0), rec_bytes / 4, 0x5E, -0.02F, 0.02F);
  CUDA_OK(cudaGetLastError());
  auto *d_count = static_cast<unsigned long long *>(device_alloc(sizeof(unsigned long long)));
  CUDA_OK(cudaDeviceSynchronize());

  cudaStream_t stream = nullptr;
  CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  std::printf("flash-next GDN attention half: %d layers of (attention mix, GDN core), FP8 projections, weights "
              "~%.0f MB a layer; us per layer, median of %d interleaved replays\n",
              layers,
              (ignis_fp8_payload_bytes(C, kHidden) + ignis_fp8_payload_bytes(VW, kHidden) +
               2 * ignis_fp8_payload_bytes(VH, kHidden) + ignis_fp8_payload_bytes(kHidden, VW) +
               ignis_fp8_payload_bytes(kRank, kWidth) + ignis_fp8_payload_bytes(kWidth, kRank)) / 1e6,
              replays);

  double saved_one_row = -1e30;
  std::string best_one_row;
  const bool verifying = columns > 1;
  std::vector<int> row_counts = {1, 3, 8};
  if (verifying) {
    row_counts.clear();
    for (int rows = columns; rows <= kMaxRows; rows += columns) row_counts.push_back(rows);
  }
  // A verify call's records, every layer's (verify.cu's layout at kMaxRows rows), and its valid
  // columns: every column of every lane.
  constexpr std::size_t kKeyRecord = static_cast<std::size_t>(kMaxRows) * fn::gdn::kKeyWidth * 2;
  constexpr std::size_t kValueRecord = static_cast<std::size_t>(kMaxRows) * VW * 2;
  constexpr std::size_t kGateRecord = (static_cast<std::size_t>(kMaxRows) * VH * 8 + 255) / 256 * 256;
  constexpr std::size_t kConvRecord = static_cast<std::size_t>(kMaxRows) * C * 2;
  const std::size_t record_layer = kKeyRecord + kValueRecord + kGateRecord + kConvRecord;
  const std::size_t record_bytes = record_layer * layers;
  auto *record_planes = static_cast<uint8_t *>(device_alloc(record_bytes));
  auto *record_ref = static_cast<uint8_t *>(device_alloc(record_bytes));
  auto *d_valid = static_cast<int32_t *>(device_alloc(kMaxRows * sizeof(int32_t)));
  {
    const std::vector<int32_t> valid(kMaxRows, columns);
    CUDA_OK(cudaMemcpy(d_valid, valid.data(), valid.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
  }
  fn::VerifyRecords records;
  records.valid_columns = d_valid;
  records.rows = kMaxRows;
  records.gdn_key = record_planes;
  records.gdn_value = record_planes + kKeyRecord;
  records.gdn_gate = record_planes + kKeyRecord + kValueRecord;
  records.gdn_conv = record_planes + kKeyRecord + kValueRecord + kGateRecord;
  records.gdn_layer_bytes = record_layer;
  for (int rows : row_counts) {
    if (only_rows > 0 && rows != only_rows) continue;
    const int lanes = rows / columns;
    // Lane i at slot (3 i + 1) % 8: scattered, and a permutation of the pool at eight lanes.
    std::vector<int32_t> slots(static_cast<std::size_t>(lanes));
    for (int i = 0; i < lanes; ++i) slots[static_cast<std::size_t>(i)] = (3 * i + 1) % kSlots;
    auto *d_slots = static_cast<int32_t *>(device_alloc(kMaxRows * sizeof(int32_t)));
    CUDA_OK(cudaMemcpy(d_slots, slots.data(), slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    const std::size_t hidden_bytes = static_cast<std::size_t>(rows) * kWidth * 2;
    const std::size_t xy_bytes = static_cast<std::size_t>(rows) * kHidden * 2;
    void *hidden0 = device_alloc(hidden_bytes);
    bf16_fill(hidden0, hidden_bytes / 2, 0x41 + rows, -2.0F, 2.0F);
    void *hidden = device_alloc(hidden_bytes);
    void *hidden_ref = device_alloc(hidden_bytes);
    void *x = device_alloc(xy_bytes);
    void *y = device_alloc(xy_bytes);
    void *y_ref = device_alloc(xy_bytes);
    auto *inj = static_cast<float *>(device_alloc(2 * static_cast<std::size_t>(rows) * kStreams * 4));
    float *injections[2] = {inj, inj + static_cast<std::size_t>(rows) * kStreams};
    ninfer::DeviceArena scratch(std::max(fn::fn_hc_mix_scratch_bytes(g, rows), fn::fn_gdn_layer_scratch_bytes(g, rows)) +
                                (1u << 20));
    fn::Batch batch;
    batch.lanes = lanes;
    batch.tokens = columns;
    batch.slots = d_slots;
    batch.verify = verifying ? &records : nullptr;

    const auto state_of = [&](int l) {
      fn::gdn::State s;
      s.conv = conv + conv_layer * static_cast<std::size_t>(l);
      s.recurrent = reinterpret_cast<float *>(rec + rec_layer * static_cast<std::size_t>(l));
      s.slots = kSlots;
      return s;
    };
    // The halves of one variant on `stream`.
    const auto chain = [&](const Variant &v) {
      CUDA_OK(cudaMemcpyAsync(hidden, hidden0, hidden_bytes, cudaMemcpyDeviceToDevice, stream));
      fn::PendingInject pending;
      for (int l = 0; l < layers; ++l) {
        float *mix_inj = injections[l & 1];
        if (fn::fn_hc_mix_after(g, w[static_cast<std::size_t>(l)].hc, pending, hidden, rows, x, mix_inj, scratch,
                                stream) != 0) {
          return false;
        }
        pending = fn::PendingInject{};
        if (!v.mix_only) {
          const fn::GdnWeights &gw = w[static_cast<std::size_t>(l)].gdn;
          const int32_t rc =
              v.today     ? fn::gdn::run(g, state_of(l), gw, batch, x, y, scratch, stream, l)
              : verifying ? fn::gdn::run_verify(g, state_of(l), gw, batch, x, y, scratch, stream, l, v.route)
                          : fn::gdn::run_decode(g, state_of(l), gw, batch, x, y, scratch, stream, v.route);
          if (rc != 0) return false;
        }
        pending.y = y;
        pending.inj = mix_inj;
      }
      return fn::fn_hc_flush(g, pending, hidden, rows, stream) == 0;
    };
    const auto fail = [&](const Variant &v, const char *what) {
      std::fprintf(stderr, "rows %d, %s: %s failed: %s\n", rows, v.name.c_str(), what, fn::fn_last_error());
      std::exit(1);
    };
    // From the start state over poisoned scratch.
    const auto restore = [&] {
      CUDA_OK(cudaMemcpy(conv, conv0, conv_bytes, cudaMemcpyDeviceToDevice));
      CUDA_OK(cudaMemcpy(rec, rec0, rec_bytes, cudaMemcpyDeviceToDevice));
      CUDA_OK(cudaMemset(scratch.base(), 0xFF, scratch.capacity()));
      CUDA_OK(cudaMemset(x, 0xFF, xy_bytes));
      CUDA_OK(cudaMemset(y, 0xFF, xy_bytes));
      CUDA_OK(cudaMemset(record_planes, 0xA5, record_bytes));
      CUDA_OK(cudaDeviceSynchronize());
    };
    // Words differing from today's graph run: residual + y (+ a verify call's records), conv taps,
    // recurrent states.
    struct Diff {
      unsigned long long out = 0, taps = 0, states = 0;
      bool zero() const { return out == 0 && taps == 0 && states == 0; }
    };
    const auto diff = [&] {
      CUDA_OK(cudaStreamSynchronize(stream));
      Diff d;
      d.out = mismatches(hidden, hidden_ref, hidden_bytes, d_count) + mismatches(y, y_ref, xy_bytes, d_count) +
              (verifying ? mismatches(record_planes, record_ref, record_bytes, d_count) : 0);
      d.taps = mismatches(conv, conv_ref, conv_bytes, d_count);
      d.states = mismatches(rec, rec_ref, rec_bytes, d_count);
      return d;
    };

    std::vector<Variant> variants;
    Variant mix;
    mix.name = "mix only";
    mix.mix_only = true;
    variants.push_back(mix);
    for (const Variant &v : all_variants()) {
      if (verifying && !v.today && !v.route.fused) continue;  // run_verify is the fused route's
      if (v.today || only_variant.empty() || v.name == only_variant) variants.push_back(v);
    }
    std::vector<cudaGraphExec_t> execs(variants.size(), nullptr);
    std::vector<int> nodes(variants.size(), 0);
    std::vector<std::string> graph_bits(variants.size()), eager_bits(variants.size());
    const auto describe = [](const Diff &d) {
      if (d.zero()) return std::string("PASS");
      return "FAIL (" + std::to_string(d.out) + " out, " + std::to_string(d.taps) + " taps, " +
             std::to_string(d.states) + " state words)";
    };
    for (std::size_t i = 0; i < variants.size(); ++i) {
      const Variant &v = variants[i];
      cudaGraph_t graph = nullptr;
      CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      const bool ok = chain(v);
      CUDA_OK(cudaStreamEndCapture(stream, &graph));
      if (!ok) fail(v, "capture");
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
        CUDA_OK(cudaMemcpy(conv_ref, conv, conv_bytes, cudaMemcpyDeviceToDevice));
        CUDA_OK(cudaMemcpy(rec_ref, rec, rec_bytes, cudaMemcpyDeviceToDevice));
        CUDA_OK(cudaMemcpy(record_ref, record_planes, record_bytes, cudaMemcpyDeviceToDevice));
        // The comparison's power: a finite residual, lane states that moved (a verify call's: left as
        // they were, its records written).
        CUDA_OK(cudaMemset(d_count, 0, sizeof(unsigned long long)));
        count_nonfinite<<<256, 256>>>(static_cast<const uint16_t *>(hidden_ref), hidden_bytes / 2, d_count);
        CUDA_OK(cudaGetLastError());
        unsigned long long nonfinite = 0;
        CUDA_OK(cudaMemcpy(&nonfinite, d_count, sizeof(nonfinite), cudaMemcpyDeviceToHost));
        const unsigned long long moved_taps = mismatches(conv_ref, conv0, conv_bytes, d_count);
        const unsigned long long moved_states = mismatches(rec_ref, rec0, rec_bytes, d_count);
        std::printf("rows %d: today's run: %llu non-finite residual values, %llu conv tap and %llu state words moved\n",
                    rows, nonfinite, moved_taps, moved_states);
        if (verifying) {
          CUDA_OK(cudaMemset(record_planes, 0xA5, record_bytes));
          const unsigned long long recorded = mismatches(record_ref, record_planes, record_bytes, d_count);
          if (nonfinite != 0 || moved_taps != 0 || moved_states != 0 || recorded == 0) {
            std::fprintf(stderr, "rows %d: today's verify run moved a lane state or recorded nothing\n", rows);
            return 1;
          }
        } else if (nonfinite != 0 || moved_taps == 0 || moved_states == 0) {
          std::fprintf(stderr, "rows %d: today's run has no power for the bit comparison\n", rows);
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
    cudaEvent_t start, stop;
    CUDA_OK(cudaEventCreate(&start));
    CUDA_OK(cudaEventCreate(&stop));
    std::vector<std::vector<float>> ms(variants.size());
    for (int round = 0; round < replays; ++round) {
      for (std::size_t i = 0; i < variants.size(); ++i) {
        CUDA_OK(cudaEventRecord(start, stream));
        CUDA_OK(cudaGraphLaunch(execs[i], stream));
        CUDA_OK(cudaEventRecord(stop, stream));
        CUDA_OK(cudaEventSynchronize(stop));
        float m = 0.0F;
        CUDA_OK(cudaEventElapsedTime(&m, start, stop));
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
    std::printf("rows %d%s (lanes at slots", rows,
                verifying ? (" = " + std::to_string(lanes) + " verify lane(s) of " + std::to_string(columns)).c_str() : "");
    for (int32_t s : slots) std::printf(" %d", s);
    std::printf(")\n");
    std::printf("  %-15s %10s %10s %10s %8s  %-12s %s\n", "variant", "half us", "core us", "saved us", "kernels",
                "graph bits", "eager bits");
    for (std::size_t i = 0; i < variants.size(); ++i) {
      const Variant &v = variants[i];
      if (v.mix_only) {
        std::printf("  %-15s %10.2f %10s %10s %8.1f\n", v.name.c_str(), per_layer[i], "-", "-",
                    static_cast<double>(nodes[i]) / layers);
        continue;
      }
      std::printf("  %-15s %10.2f %10.2f %10.2f %8.1f  %-12s %s\n", v.name.c_str(), per_layer[i], per_layer[i] - mix_us,
                  today_us - per_layer[i], static_cast<double>(nodes[i]) / layers, graph_bits[i].c_str(),
                  eager_bits[i].c_str());
      if (rows == 1 && !v.today && graph_bits[i] == "PASS" && eager_bits[i] == "PASS" &&
          today_us - per_layer[i] > saved_one_row) {
        saved_one_row = today_us - per_layer[i];
        best_one_row = v.name;
      }
    }
    CUDA_OK(cudaEventDestroy(start));
    CUDA_OK(cudaEventDestroy(stop));
    for (cudaGraphExec_t e : execs) CUDA_OK(cudaGraphExecDestroy(e));
    for (void *p : {static_cast<void *>(d_slots), hidden0, hidden, hidden_ref, x, y, y_ref, static_cast<void *>(inj)}) {
      CUDA_OK(cudaFree(p));
    }
  }
  if (!best_one_row.empty()) {
    std::printf("kill rule (one row, bit-identical variants): best %s saves %.2f us a layer: %s\n", best_one_row.c_str(),
                saved_one_row, saved_one_row >= 20.0 ? "GO (>= 20)" : "KILL (< 20)");
  }
  CUDA_OK(cudaStreamDestroy(stream));
  return 0;
}
