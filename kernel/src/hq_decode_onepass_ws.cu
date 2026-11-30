// ignis kernel leaf: the one pass's two kernels, the extended round's append and its one-pass
// attention, their one engine instantiation each and their launches -- OURS (GitHub #778; the
// kernels are kernel/src/hq_verify_onepass.cuh, an adapted op).
//
// In the sm_120a set (kernel/CMakeLists.txt, IGNIS_KERNEL_SM120A_SRCS), as the route's own kernel
// is (kernel/src/hq_decode_attention_ws.cu): the one-pass kernel declares more static shared memory
// per block than an sm_8x block takes, waits on mbarrier.try_wait and moves registers with
// setmaxnreg, so this file compiles for the build's arch-specific Blackwell entries alone and a
// device none of them runs on finds no image of either kernel (`one_pass_here`). The reducers that
// follow are launched from kernel/src/hq_decode_attention.cu.
#include "hq_decode_attention.h"

#include "hq_verify_onepass.cuh"

#include "core/pdl.cuh"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace ignis::hq_decode_attention {
namespace {

using Geometry = ninfer::ops::Gqa27Geometry;

}  // namespace

bool one_pass_here() {
  cudaFuncAttributes append{};
  cudaFuncAttributes attention{};
  if (cudaFuncGetAttributes(&append, ignis_hq_verify::hq_extended_append_kernel<Geometry>) != cudaSuccess ||
      cudaFuncGetAttributes(&attention, ignis_hq_verify::hq_verify_onepass_kernel<Geometry, false>) != cudaSuccess) {
    // No image for this device, or no device: consumed here, so no later launch check reads it as
    // its own.
    (void)cudaGetLastError();
    return false;
  }
  // The block's ring and query rows are static shared memory; and the register split hands out the
  // launch's 80 registers a thread, no more, so a kernel compiled to another count is not run.
  return attention.sharedSizeBytes > 0 && attention.numRegs == ignis_hq_verify::kHqOnePassLaunchRegs;
}

void launch_one_pass(const OnePassLaunch &launch, cudaStream_t stream) {
  cudaError_t err = ninfer::pdl::launch_dependent(
      {dim3(2 * Geometry::KVHeads, launch.grid.z), dim3(ignis_hq_verify::kHqOnePassAppendThreads), 0, stream},
      ignis_hq_verify::hq_extended_append_kernel<Geometry>, launch);
  if (err == cudaSuccess) {
    err = ninfer::pdl::launch_dependent({launch.grid, dim3(ignis_hq_verify::kHqOnePassThreads), 0, stream},
                                        ignis_hq_verify::hq_verify_onepass_kernel<Geometry, false>, launch,
                                        static_cast<std::uint32_t *>(nullptr));
  }
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    throw std::runtime_error(std::string("hq_decode_attention: the one pass's launch: ") + cudaGetErrorString(err));
  }
}

} // namespace ignis::hq_decode_attention
