// Qwen4-35B-A3B's DFlash2 drafter's NVFP4 matrices (GitHub #812, kernel/src/dflash2_linear.h) -- OURS.
// Qwen3.8-27B's are the vendored registry's and test_nvfp4_a16.cpp's, test_nvfp4_a16_mma.cpp's and
// test_nvfp4.cpp's; these are the seven the drafter's operations call at hidden 2048, through the same
// `ops::linear` and `ops::linear_swiglu`, and held to the same FP64 oracle and A16 criterion.
//
//   routes    each matrix at the widths a round carries, 1 to 8 lanes of a block of 8 and of its 7
//             drafts, and at a prompt chunk's: both the GEMV kernels and the tensor cores, whichever
//             of the two a card's generation picks at a width (an RTX 30 card's prefill taps take the
//             tensor cores from a width of their own, `ignis_nvfp4_a16_mma_min_tokens`), and
//             `ops::linear` the bytes of the route its rule names.
//   swiglu    the gate | up product with its activation through `ops::linear_swiglu`, at 1 to 16
//             columns: the gate and the up products are BF16, as the published model's are, and their
//             silu(gate) * up is held to the FP64 formula over them with the vendored harness's A16
//             criterion.
//
// ADR 0006 / docs/agents/testing.md: no SKIP_RETURN_CODE, so a missing or busy GPU fails this test.

#include "dflash2_linear.h"
#include "dflash2_shapes.h"

#include "ignis_nvfp4_a16_mma.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ops/linear/linear_test_common.h"
#include "ops/op_tester.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using test::linear::make_nvfp4_weight;

// The harness's A16 criterion: one BF16 unit roundoff of relative L2, the gross error within 1/256 +
// 2/256 of the largest reference.
constexpr test::ReductionCriterion kA16{1.0 / 256.0, 1.0 / 256.0, 2.0 / 256.0};

void cuda_ok(cudaError_t status, const char *what) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
  }
}

struct DeviceBytes {
  void *p = nullptr;
  explicit DeviceBytes(std::size_t bytes) { cuda_ok(cudaMalloc(&p, bytes), "cudaMalloc"); }
  ~DeviceBytes() { cudaFree(p); }
  DeviceBytes(const DeviceBytes &) = delete;
  DeviceBytes &operator=(const DeviceBytes &) = delete;
};

std::vector<std::uint16_t> read(const DeviceBytes &bytes, std::size_t elements) {
  std::vector<std::uint16_t> host(elements);
  cuda_ok(cudaMemcpy(host.data(), bytes.p, elements * 2, cudaMemcpyDeviceToHost), "read output");
  return host;
}

int check_routes(std::int32_t n, std::int32_t k, std::uint32_t seed) {
  constexpr std::array<std::int32_t, 17> kWidths{1, 2, 3, 5, 7, 8, 14, 16, 21, 24, 28, 32, 33, 56, 64, 130, 257};
  constexpr std::int32_t kMaxT = kWidths.back();
  const auto host_weight = make_nvfp4_weight(n, k, seed);
  DeviceBytes weight_bytes(host_weight.payload.size());
  cuda_ok(cudaMemcpy(weight_bytes.p, host_weight.payload.data(), host_weight.payload.size(), cudaMemcpyHostToDevice),
          "copy weight");
  const Weight weight = host_weight.device_weight(weight_bytes.p);
  std::vector<std::uint16_t> activation(static_cast<std::size_t>(k) * kMaxT);
  std::vector<float> activation_f32(activation.size());
  std::mt19937 rng(seed + 1U);
  std::normal_distribution<float> normal(0.0F, 1.0F);
  for (std::size_t i = 0; i < activation.size(); ++i) {
    const __nv_bfloat16 value = __float2bfloat16_rn(normal(rng));
    std::memcpy(&activation[i], &value, 2);
    activation_f32[i] = test::bf16_to_f32(activation[i]);
  }
  // Every residue of a 64-row CTA and of a 128-row scale tile.
  std::vector<std::int32_t> rows;
  for (std::int32_t row = 0; row < n; row += 13) rows.push_back(row);
  if (rows.back() != n - 1) rows.push_back(n - 1);
  const auto sampled = static_cast<std::int32_t>(rows.size());
  const std::vector<float> oracle_weight = test::quantized_weight::materialize_rows_fp32(host_weight, rows);
  std::vector<double> oracle(static_cast<std::size_t>(sampled) * kMaxT);
  test::linear::cpu_linear_gemm_fp64(oracle_weight.data(), activation_f32.data(), oracle.data(), sampled, k, kMaxT);

  const std::size_t capacity = static_cast<std::size_t>(n) * kMaxT;
  DeviceBytes x_bytes(activation.size() * 2), gemv_bytes(capacity * 2), mma_bytes(capacity * 2), linear_bytes(capacity * 2);
  cuda_ok(cudaMemcpy(x_bytes.p, activation.data(), activation.size() * 2, cudaMemcpyHostToDevice), "copy activation");
  int failures = 0;
  for (const std::int32_t t : kWidths) {
    const std::string label = "[" + std::to_string(n) + "," + std::to_string(k) + "] T=" + std::to_string(t);
    const Tensor x(x_bytes.p, DType::BF16, {k, t});
    Tensor gemv(gemv_bytes.p, DType::BF16, {n, t}), mma(mma_bytes.p, DType::BF16, {n, t}),
        linear(linear_bytes.p, DType::BF16, {n, t});
    ignis::dflash2::nvfp4_a16(x, weight, gemv, nullptr);
    ignis_nvfp4_a16_mma(x, weight, mma, nullptr);
    ops::linear(x, weight, linear, nullptr);
    cuda_ok(cudaDeviceSynchronize(), "run the routes");
    const std::size_t elements = static_cast<std::size_t>(n) * t;
    const std::vector<std::uint16_t> by_gemv = read(gemv_bytes, elements), by_mma = read(mma_bytes, elements),
                                     by_linear = read(linear_bytes, elements);
    const auto hold = [&](const std::vector<std::uint16_t> &out, const char *route) {
      std::vector<double> picked;
      picked.reserve(static_cast<std::size_t>(sampled) * t);
      for (std::int32_t column = 0; column < t; ++column) {
        for (const std::int32_t row : rows) {
          picked.push_back(test::bf16_to_f32(out[static_cast<std::size_t>(column) * n + row]));
        }
      }
      return test::verify_reduction(label + " " + route + " vs FP64 oracle", picked,
                                    std::span<const double>(oracle.data(), picked.size()), kA16);
    };
    failures += hold(by_gemv, "GEMV");
    failures += hold(by_mma, "MMA");
    const bool mma_named = ignis_nvfp4_a16_mma_applies(n, k, t);
    if (by_linear != (mma_named ? by_mma : by_gemv)) {
      std::cerr << label << ": ops::linear is not the " << (mma_named ? "MMA" : "GEMV") << " route\n";
      ++failures;
    }
  }
  return failures;
}

// `ops::linear_swiglu` on the drafter's gate | up matrix: silu(gate) * up of the BF16 products, against
// the FP64 formula on every residue of a 128-row tile of the gate rows and their up rows.
int check_swiglu(std::uint32_t seed) {
  constexpr std::int32_t kGateUp = 12288, kK = 2048, kOut = kGateUp / 2;
  constexpr std::array<std::int32_t, 8> kWidths{1, 2, 5, 7, 8, 12, 15, 16};
  constexpr std::int32_t kMaxT = 16;
  // linear_swiglu_test_common.cpp's criterion for the A16 profile.
  constexpr test::ReductionCriterion kSwiGlu{3.3e-3, 5.0e-3, 6.3e-3};
  const auto host_weight = make_nvfp4_weight(kGateUp, kK, seed);
  DeviceBytes weight_bytes(host_weight.payload.size());
  cuda_ok(cudaMemcpy(weight_bytes.p, host_weight.payload.data(), host_weight.payload.size(), cudaMemcpyHostToDevice),
          "copy weight");
  const Weight weight = host_weight.device_weight(weight_bytes.p);
  std::vector<std::uint16_t> activation(static_cast<std::size_t>(kK) * kMaxT);
  std::vector<float> activation_f32(activation.size());
  std::mt19937 rng(seed + 1U);
  std::normal_distribution<float> normal(0.0F, 1.0F);
  for (std::size_t i = 0; i < activation.size(); ++i) {
    const __nv_bfloat16 value = __float2bfloat16_rn(normal(rng));
    std::memcpy(&activation[i], &value, 2);
    activation_f32[i] = test::bf16_to_f32(activation[i]);
  }
  std::vector<std::int32_t> outputs, rows;
  for (std::int32_t row = 0; row < kOut; row += 11) outputs.push_back(row);
  for (const std::int32_t row : outputs) rows.push_back(row);
  for (const std::int32_t row : outputs) rows.push_back(row + kOut);
  const auto sampled = static_cast<std::int32_t>(rows.size());
  const std::vector<float> oracle_weight = test::quantized_weight::materialize_rows_fp32(host_weight, rows);
  std::vector<double> products(static_cast<std::size_t>(sampled) * kMaxT);
  test::linear::cpu_linear_gemm_fp64(oracle_weight.data(), activation_f32.data(), products.data(), sampled, kK, kMaxT);
  DeviceBytes x_bytes(activation.size() * 2), out_bytes(static_cast<std::size_t>(kOut) * kMaxT * 2);
  cuda_ok(cudaMemcpy(x_bytes.p, activation.data(), activation.size() * 2, cudaMemcpyHostToDevice), "copy activation");
  DeviceArena workspace(ops::linear_swiglu_workspace_capacity_bytes(QType::NVFP4, kGateUp, kK, ops::LinearPolicy::A16Only,
                                                                    1, kMaxT));
  int failures = 0;
  const auto half = static_cast<std::size_t>(outputs.size());
  for (const std::int32_t t : kWidths) {
    Tensor out(out_bytes.p, DType::BF16, {kOut, t});
    ops::linear_swiglu(Tensor(x_bytes.p, DType::BF16, {kK, t}), weight, out, ops::LinearPolicy::A16Only, workspace,
                       nullptr);
    cuda_ok(cudaDeviceSynchronize(), "run linear_swiglu");
    const std::vector<std::uint16_t> got = read(out_bytes, static_cast<std::size_t>(kOut) * t);
    std::vector<double> picked, ideal;
    for (std::int32_t column = 0; column < t; ++column) {
      for (std::size_t i = 0; i < half; ++i) {
        const auto bf16 = [](double x) { return static_cast<double>(test::bf16_to_f32(test::f32_to_bf16(static_cast<float>(x)))); };
        const double gate = bf16(products[static_cast<std::size_t>(column) * sampled + i]);
        const double up = bf16(products[static_cast<std::size_t>(column) * sampled + half + i]);
        ideal.push_back(gate / (1.0 + std::exp(-gate)) * up);
        picked.push_back(test::bf16_to_f32(got[static_cast<std::size_t>(column) * kOut + outputs[i]]));
      }
    }
    failures += test::verify_reduction("swiglu [12288,2048] T=" + std::to_string(t), picked, ideal, kSwiGlu);
    if (workspace.used() != 0) {
      std::cerr << "swiglu T=" << t << ": the workspace was not given back" << std::endl;
      ++failures;
    }
  }
  return failures;
}

} // namespace

int main() {
  try {
    int devices = 0;
    cuda_ok(cudaGetDeviceCount(&devices), "cudaGetDeviceCount");
    // The drafter's matrices at hidden 2048: the taps' projection, q | k | v, the attention's output, a
    // convolution's coefficients, gate | up, down and the selector's.
    constexpr std::array<std::array<std::int32_t, 2>, 7> matrices{
        {{2048, 10240}, {2560, 2048}, {2048, 2048}, {512, 2048}, {12288, 2048}, {2048, 6144}, {256, 2048}}};
    int failures = 0;
    std::uint32_t seed = 8120U;
    for (const auto &[n, k] : matrices) {
      if (!ignis::dflash2::Qwen4Nvfp4Shapes::has(n, k)) {
        std::cerr << "[" << n << "," << k << "] is not a shape of the drafter's\n";
        ++failures;
      }
      failures += check_routes(n, k, seed++);
    }
    failures += check_swiglu(8130U);
    std::cout << (failures == 0 ? "OK" : "FAIL") << " Qwen4-35B-A3B's drafter's NVFP4 products\n";
    return failures == 0 ? 0 : 1;
  } catch (const std::exception &error) {
    std::cerr << "test_dflash2_linear: " << error.what() << '\n';
    return 1;
  }
}
