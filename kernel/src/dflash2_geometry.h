// ignis kernel leaf: the DFlash2 drafter's geometry inside the leaf (kernel/include/ignis_dflash2.h)
// -- OURS, GitHub #812. The sizes of its weights and activations, derived here and nowhere else, and
// which geometries its operations run.
#pragma once

#include "ignis_dflash2.h"

#include <cstdint>
#include <string>

namespace ignis::dflash2 {

using Geometry = ignis_dflash2_geometry;

// The rows of the q | k | v product, query heads first, and of one role of it.
constexpr std::int32_t query_width(const Geometry &g) { return static_cast<std::int32_t>(g.query_heads * g.head_dim); }
constexpr std::int32_t kv_width(const Geometry &g) { return static_cast<std::int32_t>(g.kv_heads * g.head_dim); }
constexpr std::int32_t qkv_rows(const Geometry &g) { return query_width(g) + 2 * kv_width(g); }
// The dynamic convolution's coefficients a column: a group's taps, for the block's input and output.
constexpr std::int32_t conv_proj_rows(const Geometry &g) {
  return static_cast<std::int32_t>(g.hidden / g.conv_group_size * g.conv_taps * 2);
}
// A column of feature taps: one target hidden vector a tapped layer.
constexpr std::int32_t tap_width(const Geometry &g) { return static_cast<std::int32_t>(g.taps * g.hidden); }

// Which tap reads target layer `layer`, or -1 where none does.
constexpr std::int32_t tap_of(const Geometry &g, std::uint32_t layer) {
  for (std::uint32_t tap = 0; tap < g.taps && tap < IGNIS_DFLASH2_TAPS; ++tap) {
    if (g.tap_layers[tap] == layer) {
      return static_cast<std::int32_t>(tap);
    }
  }
  return -1;
}

// Why the operations do not run `geometry`, or empty.
std::string refusal(const Geometry &geometry);

} // namespace ignis::dflash2
