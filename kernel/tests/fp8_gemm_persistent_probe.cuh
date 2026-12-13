// ignis kernel test: the persistent W8A8 GEMM's measurements -- OURS (GitHub #957, rounds 2 and 3; moved
// out of the leaf's header by the review of spec #954).
//
// image/fp8_gemm_persistent.cuh's kernel takes its measurement hooks from PersistentProbe<PROBE>; the leaf
// runs PROBE 0, none of them. These are the prompt FP8 timing tool's (and its test's ceiling runs):
//   1 fills the ring once with the call's first stages (real codes) and then loads nothing;
//   2 does so and stores nothing: the multiplying warps' own time on real operands, the form's ceiling;
//   3 is the product with ~60 more loader instructions a stage (a live integer chain after each stage's
//     arrive), round 2's loader issue back: what the loaders' issue costs.
#pragma once

#include "image/fp8_gemm_persistent.cuh"

namespace ignis_image {
namespace {

template <> struct PersistentProbe<1> {
  static constexpr bool kLoads = false;
  static constexpr bool kStores = true;
  __device__ __forceinline__ static uint32_t after_stage(uint32_t links) { return links; }
  __device__ __forceinline__ static void keep(uint32_t, int, void *) {}
  template <int NI, class Acc> __device__ __forceinline__ static void sink(const Acc &, void *, int) {}
};

template <> struct PersistentProbe<2> {
  static constexpr bool kLoads = false;
  static constexpr bool kStores = false;
  __device__ __forceinline__ static uint32_t after_stage(uint32_t links) { return links; }
  __device__ __forceinline__ static void keep(uint32_t, int, void *) {}
  // The ceiling's sink: every accumulator summed, stored where no value reaches, so no MMA is dropped.
  template <int NI, class Acc> __device__ __forceinline__ static void sink(const Acc &acc, void *y, int tid) {
    float sum = 0.0f;
#pragma unroll
    for (int mi = 0; mi < GemmPersistentConfig::MI; ++mi) {
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) sum += acc[mi][ni][0] + acc[mi][ni][1] + acc[mi][ni][2] + acc[mi][ni][3];
    }
    if (sum == -1.0e-30f) static_cast<float *>(y)[tid] = sum;
  }
};

template <> struct PersistentProbe<3> {
  static constexpr bool kLoads = true;
  static constexpr bool kStores = true;
  // Two independent integer chains of 10 steps, 3 instructions a step.
  __device__ __forceinline__ static uint32_t after_stage(uint32_t links) {
    uint32_t c0 = links, c1 = links ^ 0x9E3779B9u;
#pragma unroll
    for (int d = 0; d < 10; ++d) {
      c0 = c0 * 1664525u + 1013904223u;
      c0 ^= c0 >> 7;
      c1 = c1 * 22695477u + 1u;
      c1 ^= c1 >> 9;
    }
    return c0 ^ c1;
  }
  // The chain is live: a store no value reaches.
  __device__ __forceinline__ static void keep(uint32_t chain, int tokens, void *y) {
    if (chain == 0x7FFFFFFFu && tokens < 0) static_cast<float *>(y)[0] = 0.0f;
  }
  template <int NI, class Acc> __device__ __forceinline__ static void sink(const Acc &, void *, int) {}
};

}  // namespace
}  // namespace ignis_image
