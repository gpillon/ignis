// The DFlash2 drafter's operations end to end at each drafter's sizes (GitHub #812,
// kernel/src/dflash2_drafter.h) -- OURS. Built twice (dflash2_test_geometry.h): Qwen3.8-27B's drafter,
// and Qwen4-35B-A3B's, hidden 2048, 16 query heads over 2, a causal block.
//
// A drafter of random NVFP4 matrices (one set shared by its five layers) and random gains appends a
// prompt's feature taps into two lanes' windows -- one short, one past the window, so its ring wraps --
// and proposes a block for each lane, one of them partly live. Held to an FP64 oracle written from the
// published architecture, which rounds to BF16 where the operations store BF16:
//
//   window     every key and value the append wrote, at its slot of each lane's ring;
//   hidden     the draft columns' normalized hidden the proposal head scores, which only the right
//              block passes: the oracle with the other attention (whole for causal, causal for whole)
//              must miss it by far more than the tolerance;
//   selector   each column's candidates, their scores over the predecessor lattice, and the drafts,
//              the walk of those scores.
//
// The target's embedding and head are the test's (`Dflash2Target`): the forward borrows them.
//
// ADR 0006 / docs/agents/testing.md: no SKIP_RETURN_CODE, so a missing or busy GPU fails this test.

#include "dflash2_drafter.h"
#include "dflash2_test_geometry.h"
#include "model_internal.h"
#include "round_layout.h"

#include "ignis_seq.h"
#include "ignis_seq_internal.h"

#include "ops/linear/linear_test_common.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
namespace qw = ninfer::test::quantized_weight;
using Matrix = std::vector<float>; // row-major [rows][columns], exact values of an NVFP4 matrix

const ignis_dflash2_geometry kG = test_dflash2::kGeometry;
const int kHidden = static_cast<int>(kG.hidden);
const int kHeadDim = static_cast<int>(kG.head_dim);
const int kQHeads = static_cast<int>(kG.query_heads), kKvHeads = static_cast<int>(kG.kv_heads);
const int kQWidth = kQHeads * kHeadDim, kKvWidth = kKvHeads * kHeadDim;
const int kQkvRows = kQWidth + 2 * kKvWidth;
const int kConvRows = kHidden / 16 * 4;
const int kInter = static_cast<int>(kG.intermediate);
const int kTaps = static_cast<int>(kG.taps);
const int kRank = static_cast<int>(kG.selector_rank);
const int kVocab = static_cast<int>(kG.vocab);
const int kWindow = static_cast<int>(kG.window_tokens);
constexpr int kTopK = 16;
constexpr int kDrafts = 7;
constexpr int kLanes = 2;
constexpr double kScale = 0.08838834764831845;

double r(double x) { return test::bf16_to_f32(test::f32_to_bf16(static_cast<float>(x))); }

void cuda_ok(cudaError_t status, const char *what) {
  if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

// A random NVFP4 matrix on the device and its exact values on the host. Its divisor makes a row's sum of
// unit inputs about `gain`.
struct Nvfp4 {
  qw::PackedWeight packed;
  DeviceBuffer device;
  Weight weight;
  Matrix host;
  Nvfp4(int n, int k, std::uint32_t seed, bool keep_host = true, float gain = 1.0F)
      : packed(qw::make_patterned_weight(QType::NVFP4, n, k, seed,
                                         {.weight_scale_divisor = 2.3F * std::sqrt(static_cast<float>(k)) / gain,
                                          .input_scale_divisor = 1.0F})),
        device(packed.payload.size()) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> code(0, 255), scale(0x20, 0x3f);
    for (std::uint64_t i = 0; i < packed.code_plane_bytes; ++i) packed.payload[i] = static_cast<std::uint8_t>(code(rng));
    for (std::uint64_t i = 0; i < packed.scale_plane_bytes; ++i) {
      packed.payload[packed.scale_plane_offset + i] = static_cast<std::uint8_t>(scale(rng));
    }
    device.copy_from_host(packed.payload.data(), packed.payload.size());
    weight = packed.device_weight(device.p);
    if (keep_host) host = rows({});
  }
  // The exact values of `which` rows (all of them where empty), row-major.
  Matrix rows(std::vector<std::int32_t> which) const {
    if (which.empty()) {
      which.resize(static_cast<std::size_t>(weight.n));
      for (int i = 0; i < weight.n; ++i) which[static_cast<std::size_t>(i)] = i;
    }
    return qw::materialize_rows_fp32(packed, which);
  }
};

// A BF16 vector on the device and on the host.
struct Bf16 {
  std::vector<double> host;
  DeviceBuffer device;
  Weight weight{};
  Bf16(std::size_t n, std::uint32_t seed, float lo, float hi) : host(n), device(n * 2) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(lo, hi);
    std::vector<std::uint16_t> bits(n);
    for (std::size_t i = 0; i < n; ++i) {
      bits[i] = test::f32_to_bf16(u(rng));
      host[i] = test::bf16_to_f32(bits[i]);
    }
    device.copy_from_host(bits.data(), n * 2);
    weight.qdata = device.p;
  }
};

// out[column][row] = W x[column] for columns of `in`, each `k` wide.
std::vector<double> apply(const Matrix &w, int n, int k, const std::vector<double> &in) {
  const int columns = static_cast<int>(in.size()) / k;
  const std::vector<float> xf(in.begin(), in.end());
  std::vector<double> out(static_cast<std::size_t>(n) * columns);
  test::linear::cpu_linear_gemm_fp64(w.data(), xf.data(), out.data(), n, k, columns);
  for (double &v : out) v = r(v);
  return out;
}

// Each `d`-wide row of `x` normalized and scaled by `gain`.
std::vector<double> rmsnorm(const std::vector<double> &x, int d, const std::vector<double> &gain) {
  std::vector<double> out(x.size());
  for (std::size_t row = 0; row < x.size() / d; ++row) {
    double sum = 0.0;
    for (int i = 0; i < d; ++i) sum += x[row * d + i] * x[row * d + i];
    const double inverse = 1.0 / std::sqrt(sum / d + kG.rms_norm_eps);
    for (int i = 0; i < d; ++i) out[row * d + i] = r(x[row * d + i] * inverse * gain[static_cast<std::size_t>(i)]);
  }
  return out;
}

// Every `heads` x 128 column of `x` rotated at its position.
void rotate(std::vector<double> &x, int heads, const std::vector<int> &positions) {
  for (std::size_t column = 0; column < positions.size(); ++column) {
    for (int head = 0; head < heads; ++head) {
      double *v = &x[(column * heads + head) * kHeadDim];
      for (int i = 0; i < kHeadDim / 2; ++i) {
        const double angle = positions[column] * std::pow(static_cast<double>(kG.rope_theta), -2.0 * i / kHeadDim);
        const double a = v[i], b = v[i + kHeadDim / 2];
        v[i] = r(a * std::cos(angle) - b * std::sin(angle));
        v[i + kHeadDim / 2] = r(b * std::cos(angle) + a * std::sin(angle));
      }
    }
  }
}

// The two-tap dynamic convolution of a lane's block of `columns`.
std::vector<double> conv(const std::vector<double> &x, const std::vector<double> &dynamic,
                         const std::vector<double> &base, int side) {
  const int groups = kHidden / 16;
  const int columns = static_cast<int>(x.size()) / kHidden;
  std::vector<double> out(x.size());
  for (int t = 0; t < columns; ++t) {
    for (int c = 0; c < kHidden; ++c) {
      double sum = 0.0;
      for (int k = 0; k < 2; ++k) {
        const double w = dynamic[static_cast<std::size_t>(t) * kConvRows + c / 16 + groups * k + 2 * groups * side] +
                         base[static_cast<std::size_t>(side * 2 + k) * kHidden + c];
        if (t - k >= 0) sum += w * x[static_cast<std::size_t>(t - k) * kHidden + c];
      }
      out[static_cast<std::size_t>(t) * kHidden + c] = r(sum);
    }
  }
  return out;
}

std::vector<double> rows_of(const std::vector<double> &x, int width, int first, int count) {
  std::vector<double> out;
  for (std::size_t column = 0; column < x.size() / width; ++column) {
    out.insert(out.end(), x.begin() + static_cast<std::ptrdiff_t>(column * width + first),
               x.begin() + static_cast<std::ptrdiff_t>(column * width + first + count));
  }
  return out;
}

// The two branches add a quarter of the residual's scale each, a trained model's order: a random one
// at unit scale amplifies every rounding by its five layers.
constexpr float kBranchGain = 0.25F;

struct Layer {
  Bf16 input_norm, q_norm, k_norm, post_norm, attention_base, mlp_base;
  Nvfp4 qkv, output, attention_conv, mlp_conv, gate_up, down;
  explicit Layer(std::uint32_t s)
      : input_norm(kHidden, s + 1, 0.5f, 1.5f), q_norm(kHeadDim, s + 2, 0.5f, 1.5f), k_norm(kHeadDim, s + 3, 0.5f, 1.5f),
        post_norm(kHidden, s + 4, 0.5f, 1.5f), attention_base(4 * kHidden, s + 5, -0.25f, 0.25f),
        mlp_base(4 * kHidden, s + 6, -0.25f, 0.25f), qkv(kQkvRows, kHidden, s + 7),
        output(kHidden, kQWidth, s + 8, true, kBranchGain), attention_conv(kConvRows, kHidden, s + 9, true, 0.25F),
        mlp_conv(kConvRows, kHidden, s + 10, true, 0.25F), gate_up(2 * kInter, kHidden, s + 11),
        down(kHidden, kInter, s + 12, true, kBranchGain) {}
};

struct Drafter {
  Nvfp4 features{kHidden, kTaps * kHidden, 8121};
  Bf16 context_norm{static_cast<std::size_t>(kHidden), 8122, 0.5f, 1.5f};
  Bf16 final_norm{static_cast<std::size_t>(kHidden), 8123, 0.5f, 1.5f};
  Layer layer{8130};
  Nvfp4 selector{kRank, kHidden, 8124};
  Nvfp4 predecessor{kVocab, kRank, 8125, false};
  Nvfp4 successor{kVocab, kRank, 8126, false};
};

// The append's keys and values of one layer for `columns` of taps at `positions`.
void oracle_append(const Drafter &d, const std::vector<double> &taps, const std::vector<int> &positions,
                   std::vector<double> &keys, std::vector<double> &values) {
  const std::vector<double> context =
      rmsnorm(apply(d.features.host, kHidden, kTaps * kHidden, taps), kHidden, d.context_norm.host);
  const std::vector<double> qkv = apply(d.layer.qkv.host, kQkvRows, kHidden, context);
  keys = rmsnorm(rows_of(qkv, kQkvRows, kQWidth, kKvWidth), kHeadDim, d.layer.k_norm.host);
  rotate(keys, kKvHeads, positions);
  values = rows_of(qkv, kQkvRows, kQWidth + kKvWidth, kKvWidth);
}

struct Lane {
  int frontier;
  int valid; // live columns of the block
  int slot;  // its window's lane of the pool
  std::int32_t anchor;
  std::vector<double> keys, values; // the window, [position][kv head][128], positions [0, frontier)
};

std::vector<double> embedding_of(std::int32_t id) {
  std::mt19937 rng(static_cast<std::uint32_t>(id) * 2654435761u + 7u);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<double> row(static_cast<std::size_t>(kHidden));
  for (double &v : row) v = r(normal(rng));
  return row;
}

// The draft columns' normalized hidden, [draft][hidden], for one lane under `causal`.
std::vector<double> oracle_forward(const Drafter &d, const Lane &lane, bool causal) {
  const int block = kDrafts + 1;
  std::vector<double> residual;
  std::vector<int> positions;
  for (int t = 0; t < block; ++t) {
    const std::vector<double> row = embedding_of(t == 0 ? lane.anchor : static_cast<std::int32_t>(kG.mask_token));
    residual.insert(residual.end(), row.begin(), row.end());
    positions.push_back(lane.frontier + std::min(t, lane.valid - 1));
  }
  const Layer &w = d.layer;
  for (std::uint32_t layer = 0; layer < kG.layers; ++layer) {
    std::vector<double> normed = rmsnorm(residual, kHidden, w.input_norm.host);
    const std::vector<double> dynamic = apply(w.attention_conv.host, kConvRows, kHidden, normed);
    const std::vector<double> qkv =
        apply(w.qkv.host, kQkvRows, kHidden, conv(normed, dynamic, w.attention_base.host, 0));
    std::vector<double> q = rmsnorm(rows_of(qkv, kQkvRows, 0, kQWidth), kHeadDim, w.q_norm.host);
    std::vector<double> k = rmsnorm(rows_of(qkv, kQkvRows, kQWidth, kKvWidth), kHeadDim, w.k_norm.host);
    const std::vector<double> v = rows_of(qkv, kQkvRows, kQWidth + kKvWidth, kKvWidth);
    rotate(q, kQHeads, positions);
    rotate(k, kKvHeads, positions);
    std::vector<double> attention(static_cast<std::size_t>(block) * kQWidth, 0.0);
    for (int t = 0; t < lane.valid; ++t) {
      for (int head = 0; head < kQHeads; ++head) {
        const int kv = head / (kQHeads / kKvHeads);
        const double *query = &q[(static_cast<std::size_t>(t) * kQHeads + head) * kHeadDim];
        std::vector<const double *> ks, vs;
        for (int p = std::max(0, positions[t] - (kWindow - 1)); p < lane.frontier; ++p) {
          const std::size_t at = ((static_cast<std::size_t>(p) * kKvHeads + kv) * kG.layers + layer) * kHeadDim;
          ks.push_back(&lane.keys[at]);
          vs.push_back(&lane.values[at]);
        }
        for (int s = 0; s < lane.valid; ++s) {
          if (causal && s > t) continue;
          ks.push_back(&k[(static_cast<std::size_t>(s) * kKvHeads + kv) * kHeadDim]);
          vs.push_back(&v[(static_cast<std::size_t>(s) * kKvHeads + kv) * kHeadDim]);
        }
        std::vector<double> score(ks.size());
        double top = -std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < ks.size(); ++i) {
          double dot = 0.0;
          for (int e = 0; e < kHeadDim; ++e) dot += query[e] * ks[i][e];
          top = std::max(top, score[i] = dot * kScale);
        }
        double sum = 0.0;
        for (double &s : score) sum += (s = std::exp(s - top));
        double *out = &attention[(static_cast<std::size_t>(t) * kQHeads + head) * kHeadDim];
        for (std::size_t i = 0; i < ks.size(); ++i) {
          for (int e = 0; e < kHeadDim; ++e) out[e] += score[i] / sum * vs[i][e];
        }
        for (int e = 0; e < kHeadDim; ++e) out[e] = r(out[e]);
      }
    }
    const std::vector<double> attended = conv(apply(w.output.host, kHidden, kQWidth, attention), dynamic, w.attention_base.host, 1);
    for (std::size_t i = 0; i < residual.size(); ++i) residual[i] = r(residual[i] + attended[i]);
    normed = rmsnorm(residual, kHidden, w.post_norm.host);
    const std::vector<double> mlp_dynamic = apply(w.mlp_conv.host, kConvRows, kHidden, normed);
    const std::vector<double> gate_up =
        apply(w.gate_up.host, 2 * kInter, kHidden, conv(normed, mlp_dynamic, w.mlp_base.host, 0));
    std::vector<double> product(static_cast<std::size_t>(block) * kInter);
    for (int t = 0; t < block; ++t) {
      for (int i = 0; i < kInter; ++i) {
        const double g = gate_up[static_cast<std::size_t>(t) * 2 * kInter + i];
        const double u = gate_up[static_cast<std::size_t>(t) * 2 * kInter + kInter + i];
        product[static_cast<std::size_t>(t) * kInter + i] = r(g / (1.0 + std::exp(-g)) * u);
      }
    }
    const std::vector<double> mlp = conv(apply(w.down.host, kHidden, kInter, product), mlp_dynamic, w.mlp_base.host, 1);
    for (std::size_t i = 0; i < residual.size(); ++i) residual[i] = r(residual[i] + mlp[i]);
  }
  return rmsnorm(std::vector<double>(residual.begin() + kHidden, residual.end()), kHidden, d.final_norm.host);
}

double distance(const std::vector<double> &a, const std::vector<double> &b) {
  double error = 0.0, norm = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    error += (a[i] - b[i]) * (a[i] - b[i]);
    norm += b[i] * b[i];
  }
  return std::sqrt(error / std::max(norm, 1e-30));
}

// The rows the head ranks first in each draft column: 20 distinct BF16 values, the rest far below.
std::int32_t chosen_row(int column, int j) { return static_cast<std::int32_t>((column * 7919LL + j * 104729LL) % kVocab); }

int run() {
  int failures = 0;
  const Drafter d;
  std::cout << test_dflash2::kModel << ": a drafter of hidden " << kHidden << ", " << kQHeads << " over " << kKvHeads
            << " heads, " << (kG.causal ? "causal" : "whole") << " block\n";

  // The model and the pool the operations take, as the program would hold them.
  auto model = std::make_unique<ignis_model>();
  model->stream = nullptr;
  model->max_context_tokens = 1u << 20;
  model->drafter = IgnisDrafter::kDflash2;
  model->speculative_backend = IGNIS_SPECULATIVE_DFLASH2;
  Dflash2Weights &w = model->dflash2;
  w.geometry = kG;
  w.rope = ops::rope_linear_frequencies(kG.rope_theta, kHeadDim);
  w.feature_projection = d.features.weight;
  w.context_norm = d.context_norm.weight;
  w.final_norm = d.final_norm.weight;
  w.selector_hidden = d.selector.weight;
  w.selector_predecessor = d.predecessor.weight;
  w.selector_successor = d.successor.weight;
  for (Dflash2LayerWeights &layer : w.layers) {
    layer = {d.layer.input_norm.weight, d.layer.qkv.weight,       d.layer.q_norm.weight,
             d.layer.k_norm.weight,     d.layer.output.weight,    d.layer.attention_base.weight,
             d.layer.attention_conv.weight, d.layer.post_norm.weight, d.layer.gate_up.weight,
             d.layer.down.weight,       d.layer.mlp_base.weight,  d.layer.mlp_conv.weight};
  }
  ignis_seq_pool_spec spec{};
  spec.num_kv_heads = 2;
  spec.head_dim = 256;
  spec.kv_format = IGNIS_KV_FORMAT_BF16;
  spec.kv_page_group_count = 4;
  spec.max_context_tokens = 256;
  spec.slot_count = kLanes;
  spec.gdn_num_layers = 1;
  spec.gdn_conv_channels = 512;
  spec.gdn_value_heads = 4;
  spec.gdn_head_dim = 128;
  spec.vocab = 1024;
  spec.kv_num_layers = 1;
  spec.speculative_backend = IGNIS_SPECULATIVE_DFLASH2;
  spec.dflash2 = &kG;
  ignis_seq_pool *pool = nullptr;
  if (ignis_seq_pool_create(&spec, &pool) != 0) throw std::runtime_error(std::string("pool: ") + ignis_seq_last_error());
  std::unique_ptr<ignis_seq_pool, void (*)(ignis_seq_pool *)> owned(pool, ignis_seq_pool_free);

  // --- the append: a prompt's taps into each lane's window ------------------------------------------
  // A window of 3 positions, where a block's own columns weigh enough to tell a causal block from a
  // whole one, and one past the window.
  std::vector<Lane> lanes{{3, kDrafts + 1, 1, 1234, {}, {}}, {kWindow + 52, 5, 0, 777, {}, {}}};
  DeviceArena arena(std::size_t{512} << 20);
  for (Lane &lane : lanes) {
    const int first = std::max(0, lane.frontier - kWindow);
    const int count = lane.frontier - first;
    std::vector<std::uint16_t> bits(static_cast<std::size_t>(kTaps) * kHidden * count);
    std::vector<double> taps(bits.size());
    std::mt19937 rng(static_cast<std::uint32_t>(lane.frontier));
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (std::size_t i = 0; i < bits.size(); ++i) taps[i] = test::bf16_to_f32(bits[i] = test::f32_to_bf16(normal(rng)));
    std::vector<int> positions(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) positions[static_cast<std::size_t>(i)] = first + i;
    std::vector<double> keys, values;
    oracle_append(d, taps, positions, keys, values);
    // Every layer appends the same keys here (one set of matrices): [position][kv head][layer][128].
    lane.keys.assign(static_cast<std::size_t>(lane.frontier) * kKvWidth * kG.layers, 0.0);
    lane.values = lane.keys;
    for (int i = 0; i < count; ++i) {
      for (int head = 0; head < kKvHeads; ++head) {
        for (std::uint32_t layer = 0; layer < kG.layers; ++layer) {
          for (int e = 0; e < kHeadDim; ++e) {
            const std::size_t to = ((static_cast<std::size_t>(first + i) * kKvHeads + head) * kG.layers + layer) * kHeadDim + e;
            const std::size_t from = (static_cast<std::size_t>(i) * kKvHeads + head) * kHeadDim + e;
            lane.keys[to] = keys[from];
            lane.values[to] = values[from];
          }
        }
      }
    }
    auto scope = arena.scope();
    DeviceBuffer features(bits.size() * 2);
    features.copy_from_host(bits.data(), bits.size() * 2);
    const std::vector<std::int32_t> scalars{count, lane.slot};
    DeviceBuffer d_positions(positions.size() * 4), d_count(4), d_slot(4);
    d_positions.copy_from_host(positions.data(), positions.size() * 4);
    d_count.copy_from_host(&scalars[0], 4);
    d_slot.copy_from_host(&scalars[1], 4);
    ignis_dflash2_append_context(model.get(), pool, arena, Tensor(features.p, DType::BF16, {kTaps * kHidden, count}),
                                 Tensor(d_positions.p, DType::I32, {count, 1}), Tensor(d_count.p, DType::I32, {1}),
                                 Tensor(d_slot.p, DType::I32, {1}),
                                 {static_cast<std::uint32_t>(count), static_cast<std::uint32_t>(count)},
                                 IgnisA16Call::PrefillTaps);
    cuda_ok(cudaDeviceSynchronize(), "the append");
    // The ring as the window holds it: slot p mod window of the lane, every layer.
    std::vector<double> got, want;
    for (std::uint32_t layer = 0; layer < kG.layers; ++layer) {
      const CyclicKVCacheLayerView view = pool->dflash2_window->layer_view(layer);
      for (const auto &[plane, oracle] : {std::pair{view.k, &lane.keys}, std::pair{view.v, &lane.values}}) {
        std::vector<std::uint16_t> ring(static_cast<std::size_t>(kHeadDim) * view.padded_capacity * kKvHeads);
        cuda_ok(cudaMemcpy(ring.data(),
                           static_cast<const std::uint8_t *>(plane.data) + static_cast<std::size_t>(lane.slot) * ring.size() * 2,
                           ring.size() * 2, cudaMemcpyDeviceToHost),
                "read the window");
        for (int p = first; p < lane.frontier; ++p) {
          for (int head = 0; head < kKvHeads; ++head) {
            for (int e = 0; e < kHeadDim; ++e) {
              got.push_back(test::bf16_to_f32(
                  ring[(static_cast<std::size_t>(head) * view.padded_capacity + p % kWindow) * kHeadDim + e]));
              want.push_back((*oracle)[((static_cast<std::size_t>(p) * kKvHeads + head) * kG.layers + layer) * kHeadDim + e]);
            }
          }
        }
      }
    }
    const double off = distance(got, want);
    std::cout << "  window of " << count << " positions to " << lane.frontier << ": relative L2 " << off << "\n";
    if (!(off < 1e-2)) {
      std::cerr << "FAIL: the window to " << lane.frontier << " is " << off << " off its oracle\n";
      ++failures;
    }
  }

  // --- the forward: a block for each lane --------------------------------------------------------
  IgnisVerifyRound verify{};
  verify.window = kDrafts;
  verify.lanes = kLanes;
  const auto i32_buffer = [](const std::vector<std::int32_t> &v) {
    auto b = std::make_shared<DeviceBuffer>(v.size() * 4);
    b->copy_from_host(v.data(), v.size() * 4);
    return b;
  };
  verify.anchors = i32_buffer({lanes[0].anchor, lanes[1].anchor});
  verify.base_positions = i32_buffer({lanes[0].frontier, lanes[1].frontier});
  verify.valid_columns = i32_buffer({lanes[0].valid, lanes[1].valid});
  verify.drafts = i32_buffer(std::vector<std::int32_t>(kDrafts * kLanes, -1));
  verify.drafter_scratch = std::make_shared<DeviceArena>(std::size_t{256} << 20);
  model->decode_graph_slots = std::make_unique<DeviceBuffer>(kLanes * 4);
  const std::vector<std::int32_t> slots{lanes[0].slot, lanes[1].slot};
  model->decode_graph_slots->copy_from_host(slots.data(), slots.size() * 4);

  std::vector<std::uint16_t> proposal_hidden;
  Dflash2Target target;
  target.embed = [](const Tensor &ids, Tensor &embedded, cudaStream_t) {
    std::vector<std::int32_t> host(static_cast<std::size_t>(ids.ne[0]));
    cuda_ok(cudaMemcpy(host.data(), ids.data, host.size() * 4, cudaMemcpyDeviceToHost), "read the block's ids");
    std::vector<std::uint16_t> rows;
    for (const std::int32_t id : host) {
      for (const double v : embedding_of(id)) rows.push_back(test::f32_to_bf16(static_cast<float>(v)));
    }
    cuda_ok(cudaMemcpy(embedded.data, rows.data(), rows.size() * 2, cudaMemcpyHostToDevice), "embed");
  };
  target.head = [&](const Tensor &hidden, Tensor &logits, cudaStream_t) {
    proposal_hidden.resize(static_cast<std::size_t>(hidden.ne[0]) * hidden.ne[1]);
    cuda_ok(cudaMemcpy(proposal_hidden.data(), hidden.data, proposal_hidden.size() * 2, cudaMemcpyDeviceToHost),
            "read the proposal hidden");
    std::vector<std::uint16_t> host(static_cast<std::size_t>(logits.ne[0]) * logits.ne[1], test::f32_to_bf16(-10.0f));
    for (int column = 0; column < logits.ne[1]; ++column) {
      for (int j = 0; j < 20; ++j) {
        host[static_cast<std::size_t>(column) * kVocab + chosen_row(column, j)] = test::f32_to_bf16(8.0f - 0.25f * j);
      }
    }
    cuda_ok(cudaMemcpy(logits.data, host.data(), host.size() * 2, cudaMemcpyHostToDevice), "write the logits");
  };
  std::vector<std::int32_t> candidates(kLanes * kDrafts * kTopK);
  std::vector<float> unary(candidates.size()), scores(candidates.size() * kTopK);
  const Dflash2ProposalReadout readout{candidates.data(), unary.data(), scores.data(), nullptr, nullptr};
  ignis_dflash2_propose(model.get(), pool, verify, ignis::round_layout::uniform(kLanes, kDrafts, false), &readout,
                        &target);
  std::vector<std::int32_t> drafts(kDrafts * kLanes);
  cuda_ok(cudaMemcpy(drafts.data(), verify.drafts->p, drafts.size() * 4, cudaMemcpyDeviceToHost), "read the drafts");
  cuda_ok(cudaDeviceSynchronize(), "the forward");

  // The draft columns' hidden: the right block's oracle, and far from the other block's.
  const double tolerance = 1.5e-2;
  for (int l = 0; l < kLanes; ++l) {
    std::vector<double> got(static_cast<std::size_t>(kDrafts) * kHidden);
    for (std::size_t i = 0; i < got.size(); ++i) {
      got[i] = test::bf16_to_f32(proposal_hidden[static_cast<std::size_t>(l) * kDrafts * kHidden + i]);
    }
    // A column past the live ones attends nothing: its hidden is the oracle's too, but only the live
    // columns tell the blocks apart.
    const double right = distance(got, oracle_forward(d, lanes[static_cast<std::size_t>(l)], kG.causal != 0));
    const double wrong = distance(got, oracle_forward(d, lanes[static_cast<std::size_t>(l)], kG.causal == 0));
    std::cout << "  lane " << l << " (" << lanes[static_cast<std::size_t>(l)].valid << " live columns): hidden "
              << right << " off its oracle, " << wrong << " off the other block's\n";
    if (!(right < tolerance)) {
      std::cerr << "FAIL: lane " << l << "'s hidden is " << right << " off its oracle\n";
      ++failures;
    }
    if (lanes[static_cast<std::size_t>(l)].frontier < kWindow && !(wrong > 3 * tolerance)) {
      std::cerr << "FAIL: lane " << l << ": the other block's oracle is only " << wrong << " off, so the block's attention is not told apart\n";
      ++failures;
    }
  }

  // The selector: candidates, scores over the lattice from the engine's own hidden, and the walk.
  std::vector<double> hidden(proposal_hidden.size());
  for (std::size_t i = 0; i < hidden.size(); ++i) hidden[i] = test::bf16_to_f32(proposal_hidden[i]);
  const std::vector<double> projected = apply(d.selector.host, kRank, kHidden, hidden);
  std::vector<double> got_scores, want_scores;
  for (int l = 0; l < kLanes; ++l) {
    int pred = 0;
    for (int s = 0; s < kDrafts; ++s) {
      const int column = l * kDrafts + s;
      std::vector<std::int32_t> ids, pred_ids;
      for (int i = 0; i < kTopK; ++i) {
        ids.push_back(chosen_row(column, i));
        pred_ids.push_back(s == 0 ? lanes[static_cast<std::size_t>(l)].anchor : chosen_row(column - 1, i));
        if (candidates[static_cast<std::size_t>(column) * kTopK + i] != ids.back() ||
            unary[static_cast<std::size_t>(column) * kTopK + i] != 8.0f - 0.25f * i) {
          std::cerr << "FAIL: lane " << l << " column " << s << ": candidate " << i << " is "
                    << candidates[static_cast<std::size_t>(column) * kTopK + i] << ", not " << ids.back() << "\n";
          ++failures;
        }
      }
      const Matrix succ = d.successor.rows(ids), prev = d.predecessor.rows(pred_ids);
      int best = 0;
      for (int j = 0; j < kTopK; ++j) {
        for (int i = 0; i < kTopK; ++i) {
          double sum = 8.0 - 0.25 * i;
          for (int e = 0; e < kRank; ++e) {
            sum += succ[static_cast<std::size_t>(i) * kRank + e] * prev[static_cast<std::size_t>(j) * kRank + e] *
                   projected[static_cast<std::size_t>(column) * kRank + e];
          }
          const float engine = scores[(static_cast<std::size_t>(column) * kTopK + j) * kTopK + i];
          got_scores.push_back(engine);
          want_scores.push_back(sum);
          if (j == pred && engine > scores[(static_cast<std::size_t>(column) * kTopK + j) * kTopK + best]) best = i;
        }
      }
      if (drafts[static_cast<std::size_t>(column)] != ids[static_cast<std::size_t>(best)]) {
        std::cerr << "FAIL: lane " << l << " draft " << s << " is " << drafts[static_cast<std::size_t>(column)]
                  << ", not the walk's " << ids[static_cast<std::size_t>(best)] << "\n";
        ++failures;
      }
      pred = best;
    }
  }
  const double off = distance(got_scores, want_scores);
  std::cout << "  selector scores: relative L2 " << off << " off the oracle\n";
  if (!(off < 5e-3)) {
    std::cerr << "FAIL: the selector's scores are " << off << " off their oracle\n";
    ++failures;
  }
  return failures;
}

} // namespace

int main() {
  try {
    int devices = 0;
    cuda_ok(cudaGetDeviceCount(&devices), "cudaGetDeviceCount");
    const int failures = run();
    std::cout << (failures == 0 ? "OK" : "FAIL") << " " << test_dflash2::kModel << "'s drafter end to end\n";
    return failures == 0 ? 0 : 1;
  } catch (const std::exception &error) {
    std::cerr << "test_dflash2_forward: " << error.what() << '\n';
    return 1;
  }
}
