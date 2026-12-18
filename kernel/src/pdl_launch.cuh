// ignis kernel leaf: programmatic dependent launch in our own kernels (GitHub #456).
//
// The griddepcontrol instructions exist from sm_90. Below it they compile to nothing, and a
// launch carries no programmatic-serialization attribute, since whether a device below compute
// capability 9.0 ignores the attribute or rejects the launch is untested: the stream then orders
// the producer before its consumer, as it does any two launches. The vendored kernels get the
// same through the recorded patch of kernel/vendor/src/core/pdl.cuh (ADR 0077).
#ifndef IGNIS_PDL_LAUNCH_CUH
#define IGNIS_PDL_LAUNCH_CUH

#include <cuda_runtime.h>

#include <cstddef>
#include <utility>

namespace ignis::pdl {

// Wait for the producer grid's writes: a consumer's first step before it reads them. What a launch of
// the request writes is read after it with a load the compiler does not take for a read-only one
// (GitHub #985: `__ldg`, or a dereference of a `const ... *__restrict__` parameter, compiles to a
// non-coherent load, which ptxas may move above the wait): a plain dereference of a pointer that is not
// __restrict__ where the kernel reads it many times (the L1 serves it), `__ldcg` where it reads it once
// (past the L1: a decode GEMV's activations read so took 3 to 7 times the time). Held on the kernels
// kernel/tests/check_dependent_loads.py names, in their compiled code.
__device__ __forceinline__ void wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

// Let the dependent grid launch.
__device__ __forceinline__ void launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// Whether a launch on the current device may carry the programmatic-serialization attribute:
// from compute capability 9.0. Read once per process; a device it cannot read launches as before.
inline bool available() {
  static const bool available = [] {
    int device = 0;
    int major = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess) {
      return true;
    }
    return major >= 9;
  }();
  return available;
}

// `kernel` on `stream`; with `dependent`, as a programmatic dependent of the kernel before it in
// the stream where available(): it may then start before that kernel completes, and reads nothing
// that kernel writes before its wait(). Without, or below compute capability 9.0, an ordinary
// launch, whose wait() returns at once.
template <typename... Params, typename... Args>
cudaError_t launch(void (*kernel)(Params...), dim3 grid, dim3 block, std::size_t smem, cudaStream_t stream,
                   bool dependent, Args &&...args) {
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cfg.attrs = &attr;
  cfg.numAttrs = dependent && available() ? 1 : 0;
  return cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);
}

}  // namespace ignis::pdl

#endif  // IGNIS_PDL_LAUNCH_CUH
