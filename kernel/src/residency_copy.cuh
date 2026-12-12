// ignis kernel leaf: the expert residency's copy kernel -- OURS. kernel/src/residency.cu launches its prefetch
// form on a stream of its own, so its CTAs stay on their SMs beside the model's kernels for as long as a
// batch of copies from host memory takes, one an SM (launch_plan.h's copy_launch); the dense products' bench (kernel/tests/bench_fp8_prefill.cu) runs it
// beside them as a served prompt does.
#ifndef IGNIS_RESIDENCY_COPY_CUH
#define IGNIS_RESIDENCY_COPY_CUH

#include "launch_plan.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace {

struct Job {
  const uint4 *src;
  uint4 *dst;
  unsigned long long vectors;  // 16-byte units
};

// All blocks walk the `n` jobs in order and share each one, each thread `LOADS` loads in flight.
template <int LOADS = 1>
__device__ void copy_all(const Job *jobs, uint32_t n) {
  const unsigned long long tid = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const unsigned long long threads = static_cast<unsigned long long>(gridDim.x) * blockDim.x;
  for (uint32_t j = 0; j < n; ++j) {
    const Job job = jobs[j];
    unsigned long long v = tid;
    if constexpr (LOADS == 2) {
      for (; v + threads < job.vectors; v += 2 * threads) {
        const uint4 a = job.src[v], b = job.src[v + threads];
        job.dst[v] = a;
        job.dst[v + threads] = b;
      }
    }
    for (; v < job.vectors; v += threads) job.dst[v] = job.src[v];
  }
}

// Copies every queued job (the prefetch copy), in CTAs of kCopyThreads: the persistent forms of the dense
// prompt products leave an SM a CTA of these registers (GitHub #956, launch_plan.h).
template <int LOADS>
__global__ void __maxnreg__(ignis::launch_plan::kCopyRegisters) copy_jobs(const Job *jobs, const uint32_t *n_jobs) {
  copy_all<LOADS>(jobs, *n_jobs);
}

// GitHub #956: an SM the copy finds idle takes the largest shared memory, which the copy does not use: an SM
// split for less holds no kernel that asks for more until its last CTA ends, so a persistent form (99 KB of
// the 100) waited for the copy on it. Once a device, before the copy's first launch.
inline cudaError_t copy_jobs_prepare() {
  const cudaError_t e = cudaFuncSetAttribute(copy_jobs<1>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
  if (e != cudaSuccess) return e;
  return cudaFuncSetAttribute(copy_jobs<2>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
}

// Launches the prefetch copy of the `*n_jobs` jobs on `stream`, as `plan` (launch_plan.h's copy_launch) says.
inline cudaError_t launch_copy_jobs(const ignis::launch_plan::CopyLaunch &plan, const Job *jobs, const uint32_t *n_jobs,
                                    cudaStream_t stream) {
  cudaLaunchAttribute attr[2]{};
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = plan.cluster;
  attr[0].val.clusterDim.y = attr[0].val.clusterDim.z = 1;
  attr[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
  attr[1].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicySpread;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(plan.ctas);
  cfg.blockDim = dim3(ignis::launch_plan::kCopyThreads);
  cfg.stream = stream;
  cfg.attrs = attr;
  cfg.numAttrs = plan.cluster > 0 ? 2 : 0;
  return cudaLaunchKernelEx(&cfg, plan.loads == 2 ? copy_jobs<2> : copy_jobs<1>, jobs, n_jobs);
}

}  // namespace

#endif  // IGNIS_RESIDENCY_COPY_CUH
