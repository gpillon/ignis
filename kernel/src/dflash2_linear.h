// ignis kernel leaf: the NVFP4 products of Qwen4-35B-A3B's DFlash2 drafter below the tensor-core
// route's widths -- an ADAPTED op (ADR 0051 tier 2; GitHub #812), leaf-internal. `ninfer::ops::linear`
// and `ninfer::ops::linear_swiglu` (kernel/src/linear.cu, linear_swiglu.cu) call it at the drafter's
// shapes (kernel/src/dflash2_shapes.h), so the drafter calls the ops whatever its sizes are.
#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ignis::dflash2 {

// out[N, T] = weight[N, K] * x[K, T] for a weight of `Qwen4Nvfp4Shapes`, on the vendored GEMV and
// small-T kernels, 32 columns a launch: what the vendored dispatch runs at the shapes it registers.
void nvfp4_a16(const ninfer::Tensor &x, const ninfer::Weight &weight, ninfer::Tensor &out, cudaStream_t stream);

// out[6144, T] = silu(gate) * up, the two halves of the drafter's gate | up product. `workspace`
// holds the product, BF16 [12288, T].
void gate_up_swiglu(const ninfer::Tensor &x, const ninfer::Weight &gate_up, ninfer::Tensor &out,
                    ninfer::WorkspaceArena &workspace, cudaStream_t stream);

} // namespace ignis::dflash2
