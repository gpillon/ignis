// ignis kernel leaf: the NVFP4 matrices of Qwen4-35B-A3B's DFlash2 drafter, as the vendored kernel
// templates take a shape (ops/linear/nvfp4/nvfp4_config.h) -- OURS, GitHub #812. Qwen3.8-27B's are in
// the vendored registry; these are not, so kernel/src/linear.cu asks here first.
#pragma once

#include "ops/linear/nvfp4/nvfp4_config.h"

#include <cstdint>

namespace ignis::dflash2 {

template <class... Geometries> struct Nvfp4Shapes {
  static constexpr bool has(std::int32_t rows, std::int32_t inputs) {
    return ((rows == Geometries::kOutputRows && inputs == Geometries::kInputRows) || ...);
  }
  // Calls `visit.template operator()<Geometry>()` for the matrix of `rows` x `inputs`; false, and
  // nothing called, where it is none of these.
  template <class Visit> static bool visit(std::int32_t rows, std::int32_t inputs, Visit &&visit) {
    return ((rows == Geometries::kOutputRows && inputs == Geometries::kInputRows &&
             (visit.template operator()<Geometries>(), true)) ||
            ...);
  }
};

using Nvfp4GateUp = ninfer::ops::detail::Nvfp4GemvGeometry<12288, 2048>;
using Qwen4Nvfp4Shapes = Nvfp4Shapes<ninfer::ops::detail::Nvfp4GemvGeometry<2048, 10240>, // feature projection
                                     ninfer::ops::detail::Nvfp4GemvGeometry<2560, 2048>,  // q | k | v
                                     ninfer::ops::detail::Nvfp4GemvGeometry<2048, 2048>,  // attention output
                                     ninfer::ops::detail::Nvfp4GemvGeometry<512, 2048>,   // dynamic convolution
                                     Nvfp4GateUp,
                                     ninfer::ops::detail::Nvfp4GemvGeometry<2048, 6144>,  // MLP down
                                     ninfer::ops::detail::Nvfp4GemvGeometry<256, 2048>>;  // selector

} // namespace ignis::dflash2
