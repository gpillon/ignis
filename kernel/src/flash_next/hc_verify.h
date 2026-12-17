// ignis kernel leaf -- a Qwen4-35B-A3B verify call's hyper-connection mix past the decode route's 8 rows,
// on the BF16 tensor cores (hc_verify.cu, GitHub #986): OURS (ADR 0043). S1-private: hc.cu's mix() calls it.

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

namespace ignis::flash_next::hc_verify {

// The geometry the kernels are written for (Qwen4-35B-A3B's: 4 streams of 2048, rank 256), and a call's rows:
// past the decode route's 8, up to the dense matrices' verify route's 64 (IGNIS_FP8_VERIFY_MAX_TOKENS).
inline constexpr int32_t kStreams = 4, kHidden = 2048, kRank = 256;
inline constexpr int32_t kMinRows = 9, kMaxRows = 64;

// One call: hc.cu's norm wrote `normed` and `inject_part` for its rows in the launch before; mix_down and mix_up
// are FP8 row-scale payloads (codes, then BF16 scales); `act` is the call's scratch.
struct Mix {
  const __nv_bfloat16 *normed;       // [rows][streams * hidden]
  const float *inject_part;          // [rows][streams][streams]: hc.cu's inject partials
  const uint8_t *down;               // [rank][streams * hidden]
  const __nv_bfloat16 *down_scales;  // [rank]
  const uint8_t *up;                 // [streams * hidden][rank]
  const __nv_bfloat16 *up_scales;    // [streams * hidden]
  __nv_bfloat16 *act;                // [rows][rank]
  __nv_bfloat16 *x;                  // [rows][hidden]
  float *inj;                        // [rows][streams], or null: no injection weights
  int32_t rows;
  int32_t unused = 0;  // padding, written: every byte of a captured node is the call's (spec #954)
};
static_assert(std::has_unique_object_representations_v<Mix>,
              "no padding in a launch argument: every byte of a captured node is the call's");

// Whether the current device runs the route: where the dense matrices' verify route runs
// (ignis_fp8_linear_verify_here). hc_verify.cu is in the sm_120a set beside fp8_linear_verify.cu
// (kernel/CMakeLists.txt), so a device holds both images or neither.
bool here();

// `m`'s two launches on `stream`, each a programmatic dependent of the launch before it: mix_down and the
// activation, then mix_up, the stream reduce and the injection weights. Null, or why it did not launch.
const char *launch(const Mix &m, cudaStream_t stream);

// The calls launch() has launched since the process started (the tests').
uint64_t launches();

}  // namespace ignis::flash_next::hc_verify
