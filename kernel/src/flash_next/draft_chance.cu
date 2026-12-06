// ignis kernel leaf -- the chance a DFlash2 drafter states for each draft (GitHub #829; OURS, ADR 0043).
// See draft_chance.h.

#include "draft_chance.h"

#include "flash_next_internal.h"

#include <cuda_runtime.h>

#include <cmath>
#include <string>

namespace ignis::flash_next::draft_chance {

namespace {

constexpr int32_t kMaxTop = 32;

// One thread a lane walks its positions as the selector's walk does (the first of the largest
// score after the predecessor it took), and states each one's share of the scores after it.
__global__ void draft_chances_kernel(const float *__restrict__ scores, int32_t top_k, int32_t positions,
                                     int32_t lanes, float *__restrict__ out) {
  const int32_t lane = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (lane >= lanes) return;
  int32_t pred = 0;
  for (int32_t s = 0; s < positions; ++s) {
    const int64_t slot = static_cast<int64_t>(lane) * positions + s;
    const float *row = scores + (slot * top_k + pred) * top_k;
    int32_t best = 0;
    float best_v = -__int_as_float(0x7f800000);  // -inf
    for (int32_t i = 0; i < top_k; ++i) {
      if (row[i] > best_v) {
        best_v = row[i];
        best = i;
      }
    }
    float sum = 0.0F;
    for (int32_t i = 0; i < top_k && isfinite(best_v); ++i) {
      if (isfinite(row[i])) sum += expf(row[i] - best_v);
    }
    out[slot] = isfinite(best_v) && sum > 0.0F ? 1.0F / sum : 0.0F;
    pred = best;
  }
}

}  // namespace

int32_t chances(const float *scores, int32_t top_k, int32_t positions, int32_t lanes, float *out,
                cudaStream_t stream) {
  if (top_k < 1 || top_k > kMaxTop || positions < 0 || lanes < 0) {
    fn_set_error("the drafts' stated chances: " + std::to_string(top_k) + " candidates (1 to " +
                 std::to_string(kMaxTop) + "), " + std::to_string(positions) + " positions, " +
                 std::to_string(lanes) + " lanes");
    return -1;
  }
  if (positions == 0 || lanes == 0) return 0;
  constexpr int32_t kThreads = 32;
  draft_chances_kernel<<<(lanes + kThreads - 1) / kThreads, kThreads, 0, stream>>>(scores, top_k, positions, lanes,
                                                                                   out);
  if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) {
    fn_set_error(std::string("the drafts' stated chances: ") + cudaGetErrorString(err));
    return -1;
  }
  return 0;
}

}  // namespace ignis::flash_next::draft_chance
