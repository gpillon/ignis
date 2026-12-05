// The DFlash2 drafter's window at each drafter's heads (GitHub #812, kernel/src/dflash2_window.h) --
// OURS. Built twice (dflash2_test_geometry.h): Qwen3.8-27B's 32 query heads over 8 key heads, and
// Qwen4-35B-A3B's 16 over 2 with a causal block.
//
//   attention  every block width against an FP64 oracle written from the op's contract, over windows
//              empty, partly filled, full and wrapped, at lanes of their own frontier and valid columns;
//              the whole block and the causal one, whose oracles must differ.
//   same bits  at 32 over 8, this file's kernels against the vendored `ops::swa`, bit for bit.
//   rotation   queries and keys, and keys alone, at positions from 0 to past a million.
//   append     each lane's leading columns at their slots of the ring, every other byte untouched.
//   refusals   heads and block widths no kernel runs, by name.
//
// ADR 0006 / docs/agents/testing.md: no SKIP_RETURN_CODE, so a missing or busy GPU fails this test.

#include "dflash2_test_geometry.h"
#include "dflash2_window.h"
#include "dflash2_window.cuh"

#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;

constexpr int kD = 128;
constexpr int kQ = static_cast<int>(test_dflash2::kGeometry.query_heads);
constexpr int kKv = static_cast<int>(test_dflash2::kGeometry.kv_heads);
constexpr int kWindow = static_cast<int>(test_dflash2::kGeometry.window_tokens);
constexpr bool kCausal = test_dflash2::kGeometry.causal != 0;
constexpr float kScale = 0.08838834764831845F;
// The vendored op's own criterion (kernel/vendor/tests/ops/test_swa.cpp), widened by one BF16 rounding:
// every case runs the split route, as the drafter's envelope of the whole context makes every call do,
// where each split's sum is stored in BF16 before the reduction, and some lanes hold a few keys, whose BF16
// probabilities, each 2^-9 off, are too few to cancel. The vendored op misses its own bound there; an
// indexing defect is gross whatever the keys.
constexpr ReductionCriterion kAttention{8e-3, 2.5e-3, 3.0e-3};

struct Case {
  int tokens;
  std::vector<int> frontiers; // a lane each
  std::vector<int> valid;
  int max_context;
};

struct Inputs {
  std::vector<float> q, k, v, window_k, window_v;
};

Inputs inputs_of(int tokens, int lanes, unsigned seed) {
  Inputs in;
  in.q.resize(static_cast<std::size_t>(kD) * kQ * tokens * lanes);
  in.k.resize(static_cast<std::size_t>(kD) * kKv * tokens * lanes);
  in.v.resize(in.k.size());
  in.window_k.resize(static_cast<std::size_t>(kD) * kWindow * kKv * lanes);
  in.window_v.resize(in.window_k.size());
  fill_uniform(in.q, seed + 1u, -0.35f, 0.35f);
  fill_uniform(in.k, seed + 2u, -0.4f, 0.4f);
  fill_uniform(in.v, seed + 3u, -0.8f, 0.8f);
  fill_uniform(in.window_k, seed + 4u, -0.4f, 0.4f);
  fill_uniform(in.window_v, seed + 5u, -0.8f, 0.8f);
  for (auto *values : {&in.q, &in.k, &in.v, &in.window_k, &in.window_v}) round_to_bf16(*values);
  return in;
}

// Lane b reads window lane `lanes - 1 - b`.
std::vector<double> oracle(const Case &c, const Inputs &in, bool causal) {
  const int lanes = static_cast<int>(c.frontiers.size());
  std::vector<double> out(in.q.size(), 0.0);
  for (int b = 0; b < lanes; ++b) {
    const int window_lane = lanes - 1 - b;
    const int frontier = c.frontiers[b];
    for (int t = 0; t < c.valid[b]; ++t) {
      for (int head = 0; head < kQ; ++head) {
        const int kv_head = head / (kQ / kKv);
        const float *q = &in.q[static_cast<std::size_t>(kD) * (head + kQ * (t + c.tokens * b))];
        std::vector<const float *> keys, values;
        // Positions inside the window that ends at this query, then the block's own columns.
        for (int p = std::max(0, frontier + t - (kWindow - 1)); p < frontier; ++p) {
          const std::size_t at =
              static_cast<std::size_t>(kD) * ((p % kWindow) + static_cast<std::size_t>(kWindow) * (kv_head + kKv * window_lane));
          keys.push_back(&in.window_k[at]);
          values.push_back(&in.window_v[at]);
        }
        for (int s = 0; s < c.valid[b]; ++s) {
          if (causal && s > t) continue;
          const std::size_t at = static_cast<std::size_t>(kD) * (kv_head + kKv * (s + c.tokens * b));
          keys.push_back(&in.k[at]);
          values.push_back(&in.v[at]);
        }
        std::vector<double> scores(keys.size());
        double top = -std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < keys.size(); ++i) {
          double dot = 0.0;
          for (int d = 0; d < kD; ++d) dot += static_cast<double>(q[d]) * keys[i][d];
          scores[i] = dot * kScale;
          top = std::max(top, scores[i]);
        }
        double sum = 0.0;
        for (double &score : scores) sum += (score = std::exp(score - top));
        double *to = &out[static_cast<std::size_t>(kD) * (head + kQ * (t + c.tokens * b))];
        for (std::size_t i = 0; i < keys.size(); ++i) {
          for (int d = 0; d < kD; ++d) to[d] += scores[i] / sum * values[i][d];
        }
      }
    }
  }
  return out;
}

struct Device {
  DeviceBuffer q, k, v, window_k, window_v, positions, valid, lanes;
};

Device to_device_of(const Case &c, const Inputs &in) {
  const int lanes = static_cast<int>(c.frontiers.size());
  std::vector<int> positions, window_lanes;
  for (int b = 0; b < lanes; ++b) {
    for (int t = 0; t < c.tokens; ++t) positions.push_back(c.frontiers[b] + std::min(t, c.valid[b] - 1));
    window_lanes.push_back(lanes - 1 - b);
  }
  return {to_device_bf16(in.q),        to_device_bf16(in.k),    to_device_bf16(in.v),
          to_device_bf16(in.window_k), to_device_bf16(in.window_v), to_device_i32(positions),
          to_device_i32(c.valid),      to_device_i32(window_lanes)};
}

CyclicKVCacheLayerView view_of(Device &d, int lanes) {
  return {.k = Tensor(d.window_k.p, DType::BF16, {kD, kWindow, kKv, lanes}),
          .v = Tensor(d.window_v.p, DType::BF16, {kD, kWindow, kKv, lanes}),
          .capacity = static_cast<std::uint32_t>(kWindow),
          .padded_capacity = static_cast<std::uint32_t>(kWindow),
          .num_kv_heads = kKv,
          .head_dim = kD,
          .lane_capacity = lanes};
}

std::vector<double> run_attention(const Case &c, Device &d, bool causal) {
  const int lanes = static_cast<int>(c.frontiers.size());
  const std::size_t elements = static_cast<std::size_t>(kD) * kQ * c.tokens * lanes;
  GuardedDeviceBuffer out(elements * 2);
  out.fill(0x7f);
  const ops::SwaContextExecutionEnvelope envelope{0, static_cast<std::uint32_t>(c.max_context)};
  DeviceArena workspace(
      std::max<std::size_t>(ignis::dflash2::attention_workspace_bytes(kQ, kKv, envelope, c.tokens, lanes), 1));
  Tensor result(out.data(), DType::BF16, {kD, kQ, c.tokens, lanes});
  const CyclicKVCacheLayerView window = view_of(d, lanes);
  ignis::dflash2::attend(Tensor(d.q.p, DType::BF16, {kD, kQ, c.tokens, lanes}),
                         Tensor(d.k.p, DType::BF16, {kD, kKv, c.tokens, lanes}),
                         Tensor(d.v.p, DType::BF16, {kD, kKv, c.tokens, lanes}),
                         Tensor(d.positions.p, DType::I32, {c.tokens, lanes}), Tensor(d.valid.p, DType::I32, {lanes}),
                         Tensor(d.lanes.p, DType::I32, {lanes}), kScale, causal, window, envelope, workspace, result,
                         nullptr);
  cuda_synchronize();
  if (out.verify_guards("attention output guards") != 0) throw std::runtime_error("the attention wrote past its output");
  return from_device_bf16(out.data(), elements);
}

double distance(const std::vector<double> &a, const std::vector<double> &b) {
  double error = 0.0, norm = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    error += (a[i] - b[i]) * (a[i] - b[i]);
    norm += b[i] * b[i];
  }
  return std::sqrt(error / std::max(norm, 1e-30));
}

int attention() {
  int failures = 0;
  const int widest = ignis::dflash2::max_block_columns(kQ, kKv);
  std::vector<Case> cases;
  for (int tokens = 1; tokens <= widest; ++tokens) cases.push_back({tokens, {700}, {tokens}, 4096});
  for (int frontier : {0, 1, 31, 33, 96, 2046, 2047, 2048, 5000}) cases.push_back({widest, {frontier}, {widest}, 1048576});
  // Lanes side by side, each at its own frontier, some columns not live.
  cases.push_back({widest, {3000, 5, 2048, 90}, {widest, 1, widest - 1, 2}, 1048576});
  for (const Case &c : cases) {
    const int lanes = static_cast<int>(c.frontiers.size());
    const Inputs in = inputs_of(c.tokens, lanes, static_cast<unsigned>(c.tokens * 131 + c.frontiers[0]));
    Device d = to_device_of(c, in);
    const std::string label = std::string(test_dflash2::kModel) + " attention T=" + std::to_string(c.tokens) +
                              " L=" + std::to_string(c.frontiers[0]) + " lanes=" + std::to_string(lanes);
    const std::vector<double> whole = oracle(c, in, false), causal = oracle(c, in, true);
    failures += verify_reduction(label, run_attention(c, d, kCausal), kCausal ? causal : whole, kAttention);
    if constexpr (kKv == 2) {
      failures += verify_reduction(label + " whole block", run_attention(c, d, false), whole, kAttention);
    }
    if (c.tokens > 1 && lanes == 1 && c.frontiers[0] < 100 && distance(causal, whole) < 0.05) {
      std::cerr << label << ": the causal and the whole block agree, so the case cannot tell them apart\n";
      ++failures;
    }
  }
  return failures;
}

// At 32 over 8 this file's kernels are the vendored op's, restated: the same inputs give its bits.
int same_bits_as_the_vendored_op() {
  int failures = 0;
  if constexpr (kQ == 32) {
    const auto at = [&]<int Tokens>() {
      for (int frontier : {700, 5000}) {
        const Case c{Tokens, {frontier, 130}, {Tokens, std::max(1, Tokens - 1)}, 8192};
        const Inputs in = inputs_of(Tokens, 2, static_cast<unsigned>(Tokens * 7 + frontier));
        Device d = to_device_of(c, in);
        const std::vector<double> vendored = run_attention(c, d, false);
        const std::size_t elements = static_cast<std::size_t>(kD) * kQ * Tokens * 2;
        constexpr int kSplits = ignis::dflash2::window_kernels::kMaxSplits;
        DeviceBuffer out(elements * 2), acc(elements * 2 * kSplits), m(static_cast<std::size_t>(kQ) * Tokens * 2 * kSplits * 4),
            l(static_cast<std::size_t>(kQ) * Tokens * 2 * kSplits * 4);
        cuda_check(ignis::dflash2::window_kernels::launch_attention<32, 8, Tokens>(
                       static_cast<const __nv_bfloat16 *>(d.q.p), static_cast<const __nv_bfloat16 *>(d.k.p),
                       static_cast<const __nv_bfloat16 *>(d.v.p), static_cast<const std::int32_t *>(d.positions.p),
                       static_cast<const std::int32_t *>(d.valid.p), static_cast<const std::int32_t *>(d.lanes.p),
                       static_cast<const __nv_bfloat16 *>(d.window_k.p), static_cast<const __nv_bfloat16 *>(d.window_v.p),
                       kWindow, kWindow, 8192, kSplits, kScale, false, 2, static_cast<__nv_bfloat16 *>(acc.p),
                       static_cast<float *>(m.p), static_cast<float *>(l.p), static_cast<__nv_bfloat16 *>(out.p), nullptr),
                   "our launch at 32 over 8");
        cuda_synchronize();
        const std::string label = "32 over 8 T=" + std::to_string(Tokens) + " L=" + std::to_string(frontier);
        failures += verify_exact((label + ": the vendored op's bits").c_str(), from_device_bf16(out, elements), vendored);
      }
    };
    at.template operator()<1>();
    at.template operator()<3>();
    at.template operator()<8>();
    at.template operator()<11>();
    at.template operator()<16>();
  }
  return failures;
}

int rotation() {
  int failures = 0;
  const std::vector<int> positions{0, 1, 2047, 65537, 262143, 999999, 1048575, 1048583};
  const int tokens = static_cast<int>(positions.size());
  const ops::RopeFrequencies frequencies = ops::rope_linear_frequencies(test_dflash2::kGeometry.rope_theta, kD);
  DeviceBuffer d_positions = to_device_i32(positions);
  const Tensor at(d_positions.p, DType::I32, {tokens});
  std::vector<float> q(static_cast<std::size_t>(kD) * kQ * tokens), k(static_cast<std::size_t>(kD) * kKv * tokens);
  fill_uniform(q, 91u, -2.0f, 2.0f);
  fill_uniform(k, 92u, -2.0f, 2.0f);
  round_to_bf16(q);
  round_to_bf16(k);
  const auto rotated = [&](const std::vector<float> &x, int heads) {
    std::vector<double> out(x.size());
    for (int t = 0; t < tokens; ++t) {
      for (int head = 0; head < heads; ++head) {
        const std::size_t base = static_cast<std::size_t>(kD) * (head + heads * t);
        for (int i = 0; i < kD / 2; ++i) {
          const double angle = positions[t] * std::pow(static_cast<double>(test_dflash2::kGeometry.rope_theta), -2.0 * i / kD);
          const double a = x[base + i], b = x[base + i + kD / 2];
          out[base + i] = a * std::cos(angle) - b * std::sin(angle);
          out[base + i + kD / 2] = b * std::cos(angle) + a * std::sin(angle);
        }
      }
    }
    return out;
  };
  // One BF16 rounding of a sum of two products; an FP32 angle misses it by ten times past a million.
  constexpr PointwiseCriterion kRotation{1.2e-2, 4.0e-3};
  {
    DeviceBuffer dq = to_device_bf16(q), dk = to_device_bf16(k);
    Tensor tq(dq.p, DType::BF16, {kD, kQ, tokens}), tk(dk.p, DType::BF16, {kD, kKv, tokens});
    ignis::dflash2::rotate(at, frequencies, tq, tk, nullptr);
    cuda_synchronize();
    failures += verify_pointwise(std::string(test_dflash2::kModel) + " rotation, queries", from_device_bf16(dq, q.size()),
                                 rotated(q, kQ), kRotation);
    failures += verify_pointwise(std::string(test_dflash2::kModel) + " rotation, keys", from_device_bf16(dk, k.size()),
                                 rotated(k, kKv), kRotation);
  }
  DeviceBuffer dk = to_device_bf16(k);
  Tensor tk(dk.p, DType::BF16, {kD, kKv, tokens});
  ignis::dflash2::rotate_keys(at, frequencies, tk, nullptr);
  cuda_synchronize();
  failures += verify_pointwise(std::string(test_dflash2::kModel) + " rotation, keys alone", from_device_bf16(dk, k.size()),
                               rotated(k, kKv), kRotation);
  return failures;
}

int append() {
  int failures = 0;
  for (const int width : {1, 8, 33, 1024, kWindow}) {
    constexpr int kLanes = 3;
    const std::vector<int> counts{width, width / 2, 0}, lanes{2, 0, 1}, starts{kWindow - 3, 70000, 12};
    std::vector<int> positions;
    for (int b = 0; b < kLanes; ++b) {
      for (int t = 0; t < width; ++t) positions.push_back(starts[b] + t);
    }
    const std::size_t columns = static_cast<std::size_t>(kD) * kKv * width * kLanes;
    const std::size_t cache = static_cast<std::size_t>(kD) * kWindow * kKv * kLanes;
    std::vector<std::uint16_t> k(columns), v(columns), want_k(cache, 0x1234), want_v(cache, 0x5678);
    for (std::size_t i = 0; i < columns; ++i) {
      k[i] = static_cast<std::uint16_t>(i * 2654435761u >> 16);
      v[i] = static_cast<std::uint16_t>(i * 40503u + 7u);
    }
    DeviceBuffer d_k = to_device(k), d_v = to_device(v), cache_k = to_device(want_k), cache_v = to_device(want_v);
    for (int b = 0; b < kLanes; ++b) {
      for (int t = 0; t < counts[b]; ++t) {
        for (int head = 0; head < kKv; ++head) {
          const std::size_t from = static_cast<std::size_t>(kD) * (head + kKv * (t + static_cast<std::size_t>(width) * b));
          const std::size_t to = static_cast<std::size_t>(kD) *
                                 ((starts[b] + t) % kWindow + static_cast<std::size_t>(kWindow) * (head + kKv * lanes[b]));
          std::copy_n(&k[from], kD, &want_k[to]);
          std::copy_n(&v[from], kD, &want_v[to]);
        }
      }
    }
    DeviceBuffer d_positions = to_device_i32(positions), d_counts = to_device_i32(counts), d_lanes = to_device_i32(lanes);
    const CyclicKVCacheLayerView window{.k = Tensor(cache_k.p, DType::BF16, {kD, kWindow, kKv, kLanes}),
                                        .v = Tensor(cache_v.p, DType::BF16, {kD, kWindow, kKv, kLanes}),
                                        .capacity = static_cast<std::uint32_t>(kWindow),
                                        .padded_capacity = static_cast<std::uint32_t>(kWindow),
                                        .num_kv_heads = kKv,
                                        .head_dim = kD,
                                        .lane_capacity = kLanes};
    ignis::dflash2::append(Tensor(d_k.p, DType::BF16, {kD, kKv, width, kLanes}),
                           Tensor(d_v.p, DType::BF16, {kD, kKv, width, kLanes}),
                           Tensor(d_positions.p, DType::I32, {width, kLanes}), Tensor(d_counts.p, DType::I32, {kLanes}),
                           Tensor(d_lanes.p, DType::I32, {kLanes}), {0, static_cast<std::uint32_t>(width)}, window, nullptr);
    cuda_synchronize();
    const std::string label = std::string(test_dflash2::kModel) + " append of " + std::to_string(width) + " columns";
    failures += verify_exact((label + ", keys").c_str(), from_device<std::uint16_t>(cache_k, cache), want_k);
    failures += verify_exact((label + ", values").c_str(), from_device<std::uint16_t>(cache_v, cache), want_v);
  }
  return failures;
}

template <class Call> int refused(const char *what, const char *named, Call &&call) {
  try {
    call();
  } catch (const std::invalid_argument &error) {
    if (std::string(error.what()).find(named) != std::string::npos) return 0;
    std::cerr << what << ": refused without naming it: " << error.what() << '\n';
    return 1;
  }
  std::cerr << what << ": not refused\n";
  return 1;
}

int refusals() {
  int failures = refused("24 query heads over 4", "24 over 4", [] { (void)ignis::dflash2::max_block_columns(24, 4); });
  failures += refused("16 query heads over 8", "16 over 8", [] { (void)ignis::dflash2::max_block_columns(16, 8); });
  if constexpr (kKv == 2) {
    failures += refused("a block past 8 columns", "1 to 8 columns",
                        [] { (void)ignis::dflash2::attention_workspace_bytes(kQ, kKv, {0, 4096}, 9, 1); });
  } else {
    const Case c{8, {700}, {8}, 4096};
    const Inputs in = inputs_of(8, 1, 5u);
    Device d = to_device_of(c, in);
    failures += refused("a causal block at 32 over 8", "never a causal one", [&] { (void)run_attention(c, d, true); });
  }
  return failures;
}

} // namespace

int main() {
  try {
    int devices = 0;
    cuda_check(cudaGetDeviceCount(&devices), "cudaGetDeviceCount");
    int failures = refusals();
    failures += rotation();
    failures += append();
    failures += attention();
    failures += same_bits_as_the_vendored_op();
    std::cout << (failures == 0 ? "OK" : "FAIL") << " " << test_dflash2::kModel << "'s drafter's window\n";
    return failures == 0 ? 0 : 1;
  } catch (const std::exception &error) {
    std::cerr << "test_dflash2_window: " << error.what() << '\n';
    return 1;
  }
}
