// ignis kernel leaf -- the hyper-connection mix's prompt products on FP8 activations (OURS; GitHub
// #943, hc_prompt8.h): hc_prompt8_kernel.cuh's kernels on the block-scaled FP8 MMA. Compiled for the
// sm_120a set alone (kernel/CMakeLists.txt): kind::mxf8f6f4 is sm_120a's; on another card prepare()
// finds no image and the mix keeps its BF16 route.

#include "hc_prompt8_kernel.cuh"

namespace ignis::flash_next::hc_prompt8::fp8_unit {

bool prepare(launch_plan::Hc8DownClusters &clusters) { return prepare_kernels<false>(clusters); }

int32_t codes_ctas_per_sm() { return ignis::flash_next::hc_prompt8::codes_ctas_per_sm<false>(); }

void launch_down(const Down &p, const DownPlan &plan, bool reference, cudaStream_t stream) {
  launch_down_kernel<false>(p, plan, reference, stream);
}

void launch_up(const Up &p, int32_t count, int32_t tile_rows, bool reference, cudaStream_t stream) {
  launch_up_kernel<false>(p, count, tile_rows, reference, stream);
}

}  // namespace ignis::flash_next::hc_prompt8::fp8_unit
