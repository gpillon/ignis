// The model dimensions the Flash-Next attention and GDN tests run at (GitHub #799): Flash-Next's, or
// Qwen4-35B-A3B's where CMake builds the same test a second time with IGNIS_TEST_QWEN4_35B_A3B
// (CTest `..._qwen4_test`). Everything else of the two models' attention and GDN layers is the same.
#ifndef IGNIS_FLASH_NEXT_TEST_GEOMETRY_H
#define IGNIS_FLASH_NEXT_TEST_GEOMETRY_H

namespace test_geometry {

#ifdef IGNIS_TEST_QWEN4_35B_A3B
constexpr const char *kModel = "Qwen4-35B-A3B";
constexpr int kHidden = 2048;
constexpr int kQueryHeads = 16;
constexpr int kGdnValueHeads = 32;
#else
constexpr const char *kModel = "Flash-Next";
constexpr int kHidden = 2560;
constexpr int kQueryHeads = 24;
constexpr int kGdnValueHeads = 48;
#endif

}  // namespace test_geometry

#endif  // IGNIS_FLASH_NEXT_TEST_GEOMETRY_H
