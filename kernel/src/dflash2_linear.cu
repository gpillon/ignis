// ignis kernel leaf: Qwen4-35B-A3B's drafter's NVFP4 products (GitHub #812;
// kernel/src/dflash2_linear.h) -- an ADAPTED op (ADR 0051 tier 2).
//
// Upstream: the reference, gpillon/ninfer, commit a00648cb828457986cf5b4b4f712b4cbcd7af0d1 (the
// commit kernel/vendor/manifest.json pins, ADR 0010), Apache-2.0 (kernel/vendor/LICENSE), restated:
// src/ops/linear/nvfp4/nvfp4_gemv.cu and nvfp4_small_t.cu `launch_exact` (a kernel's launch at a
// width on its production schedule) and `launchers` (the table of them by width), and
// nvfp4_dispatch.cpp `launch_a16` (32 columns a launch), over the shapes of
// kernel/src/dflash2_shapes.h. Called and not copied: the kernels nvfp4_gemv_kernel and
// nvfp4_small_t_kernel, their schedules, the contiguous output and the identity epilogue
// (ops/linear/nvfp4/*).

#include "dflash2_linear.h"
#include "dflash2_shapes.h"

#include "ninfer/ops/linear.h"
#include "ninfer/ops/silu_mul.h"
#include "ops/linear/nvfp4/nvfp4_gemv.cuh"
#include "ops/linear/nvfp4/nvfp4_output.cuh"
#include "ops/linear/nvfp4/nvfp4_small_t.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace ignis::dflash2 {

namespace {

using namespace ninfer::ops::detail;

void check(cudaError_t err) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("the DFlash2 drafter's product: ") + cudaGetErrorString(err));
  }
}

template <class Geometry, int Tokens>
void launch(const __nv_bfloat16 *x, const ninfer::Weight &weight, __nv_bfloat16 *out, cudaStream_t stream) {
  const auto *codes = static_cast<const std::uint8_t *>(weight.qdata);
  const auto *scales = static_cast<const std::uint8_t *>(weight.scales);
  const float inverse_weight_divisor = 1.0F / weight.weight_scale_divisor;
  const Nvfp4ContiguousOutput output{out, Geometry::kOutputRows};
  if constexpr (Tokens == 1) {
    using Schedule = typename Nvfp4LinearDecodeProductionSchedule<Geometry>::Type;
    nvfp4_gemv_kernel<Geometry, Schedule, Nvfp4IdentityEpilogue, Nvfp4ContiguousOutput>
        <<<Geometry::kOutputRows / Schedule::kRowsPerCta, Schedule::kThreads, 0, stream>>>(
            x, codes, scales, inverse_weight_divisor, Nvfp4IdentityEpilogue{}, output);
  } else {
    using Schedule = typename Nvfp4LinearSmallTProductionSchedule<Geometry, Tokens>::Type;
    static_assert(Schedule::kTokenTile == Tokens, "one CTA owns every column");
    nvfp4_small_t_kernel<Geometry, Tokens, Schedule>
        <<<Geometry::kOutputRows / Schedule::kRowsPerCta, Schedule::kThreads, 0, stream>>>(
            x, codes, scales, inverse_weight_divisor, Nvfp4IdentityEpilogue{}, output);
  }
  check(cudaGetLastError());
}

using Launch = void (*)(const __nv_bfloat16 *, const ninfer::Weight &, __nv_bfloat16 *, cudaStream_t);

// `launch<Geometry, T>` for T = 1 + index.
template <class Geometry, std::size_t... Offsets> constexpr auto make_launches(std::index_sequence<Offsets...>) {
  return std::array<Launch, sizeof...(Offsets)>{&launch<Geometry, 1 + static_cast<int>(Offsets)>...};
}

} // namespace

void nvfp4_a16(const ninfer::Tensor &x, const ninfer::Weight &weight, ninfer::Tensor &out, cudaStream_t stream) {
  const bool ours = Qwen4Nvfp4Shapes::visit(weight.n, weight.k, [&]<class Geometry>() {
    static constexpr auto kLaunches = make_launches<Geometry>(std::make_index_sequence<kNvfp4LastSmallT>{});
    for (std::int32_t begin = 0; begin < x.ne[1]; begin += kNvfp4LastSmallT) {
      const std::int32_t columns = std::min(kNvfp4LastSmallT, x.ne[1] - begin);
      kLaunches[static_cast<std::size_t>(columns - 1)](
          static_cast<const __nv_bfloat16 *>(x.data) + std::int64_t{begin} * Geometry::kInputRows, weight,
          static_cast<__nv_bfloat16 *>(out.data) + std::int64_t{begin} * Geometry::kOutputRows, stream);
    }
  });
  if (!ours) {
    throw std::invalid_argument("the DFlash2 drafter has no NVFP4 matrix [" + std::to_string(weight.n) + ", " +
                                std::to_string(weight.k) + "]");
  }
}

void gate_up_swiglu(const ninfer::Tensor &x, const ninfer::Weight &gate_up, ninfer::Tensor &out,
                    ninfer::WorkspaceArena &workspace, cudaStream_t stream) {
  const auto scope = workspace.scope();
  const std::int32_t half = gate_up.n / 2;
  ninfer::Tensor product = workspace.alloc(ninfer::DType::BF16, {gate_up.n, x.ne[1]});
  ninfer::ops::linear(x, gate_up, product, stream);
  ninfer::ops::silu_mul(product.slice(0, 0, half), product.slice(0, half, half), out, stream);
}

} // namespace ignis::dflash2
