// The MoE geometry a test executable runs -- OURS (GitHub #798): Flash-Next's, or Qwen4-35B-A3B's
// where CMakeLists.txt compiles the same source a second time with IGNIS_TEST_QWEN4_35B_A3B.
#ifndef IGNIS_MOE_TEST_GEOMETRY_H
#define IGNIS_MOE_TEST_GEOMETRY_H

#include "ignis_moe.h"

namespace moe_test {

#ifdef IGNIS_TEST_QWEN4_35B_A3B
inline constexpr ignis_moe_geometry kGeometry = IGNIS_MOE_QWEN4_35B_A3B;
#else
inline constexpr ignis_moe_geometry kGeometry = IGNIS_MOE_FLASH_NEXT;
#endif

}  // namespace moe_test

#endif  // IGNIS_MOE_TEST_GEOMETRY_H
