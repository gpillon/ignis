// The DFlash2 drafters the drafter's tests run (GitHub #812): Qwen3.8-27B's, or Qwen4-35B-A3B's where
// CMake builds the same test a second time with IGNIS_TEST_QWEN4_35B_A3B (CTest `..._qwen4_test`).
#ifndef IGNIS_DFLASH2_TEST_GEOMETRY_H
#define IGNIS_DFLASH2_TEST_GEOMETRY_H

#include "ignis_dflash2.h"

namespace test_dflash2 {

constexpr ignis_dflash2_geometry kQwen38_27b = IGNIS_DFLASH2_QWEN38_27B;
// As its published config.json states it.
constexpr ignis_dflash2_geometry kQwen4_35bA3b = {5,   2048, 248320, 6144,   16, 2, 128, 2,
                                                  16,  256,  16,     7,      2048, 248077, 1, 5,
                                                  {19, 23, 27, 31, 35}, 1.0e-6f, 1.0e7f};

#ifdef IGNIS_TEST_QWEN4_35B_A3B
constexpr const char *kModel = "Qwen4-35B-A3B";
constexpr ignis_dflash2_geometry kGeometry = kQwen4_35bA3b;
#else
constexpr const char *kModel = "Qwen3.8-27B";
constexpr ignis_dflash2_geometry kGeometry = kQwen38_27b;
#endif

}  // namespace test_dflash2

#endif  // IGNIS_DFLASH2_TEST_GEOMETRY_H
