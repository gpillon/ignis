// ignis kernel leaf -- the hyper-connection mix's two products on its prefill route, each with the
// elementwise step after it in its epilogue (OURS, ADR 0043; GitHub #879). hc.cu's private seam:
// hc.cu decides the route (a wave of 65 rows or more, at Flash-Next's or Qwen4-35B-A3B's
// geometry, FP8 row-scale projections, on a device that holds this route's image) and launches it
// here.
//
// The route it replaces ran mix_down and mix_up through fn_linear (the FP8 linear's tiled
// tensor-core route on the sm_120a set, GitHub #822), the activation and the stream reduce in
// launches of their own. These kernels compute every product by the instructions that route runs
// for it, in the same order -- each output one thread's chain acc = mma.m16n8k16 BF16 (x[t][k..k+15],
// BF16(E4M3(W[n][k..k+15])), acc) over k = 0, 16, .., fp32 accumulation, then acc * scale[n] rounded
// to BF16 -- and then hc.cu's hc_down_activation and hc_reduce expressions on those BF16 values:
// the same bits, in two launches a wave where there were four. mix_down keeps the 32 x 64 tile's
// grid (128 CTAs a 1,024-row wave at Qwen4-35B-A3B's rank, 160 at Flash-Next's), each CTA eight
// warps over 128-wide K stages where it had four over 32-wide ones: smaller tiles, 16-row ones
// among them, were no faster (hc_prefill.cu).
//
// Compiled for the sm_120a set alone (kernel/CMakeLists.txt): new BF16 tensor-core code, which the
// full-rate rule keeps off sm_8x, where the route of before runs.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ignis::flash_next::hc_prefill {

// Configures the current device for the route, once per process, outside any capture: true when the
// device holds its image (kernel attributes set), false when it holds none or the attributes cannot
// be set (the route is not taken). Thread-safe; later calls return the first answer, but for
// IGNIS_SM120A_ROUTES=0 (GitHub #862), read at each call, which turns the route off until a call
// without it.
bool prepare();

// Whether prepare() found the image and the last call took the route (false before it ran).
bool here();

// act[t][k] = silu(bf16(bf16(sum_c W[k][c] * normed[t][c] * scale[k]) / streams)) rounded to BF16, for
// `rows` rows: the FP8 row-scale mix_down (`codes` [rank][width], `scales` [rank]) and
// hc_down_activation in one launch. Needs rank % 64 == 0, width % 128 == 0, 16-byte aligned operands.
void launch_down(const __nv_bfloat16 *normed, int32_t rows, int32_t rank, int32_t width, const uint8_t *codes,
                 const __nv_bfloat16 *scales, int32_t streams, __nv_bfloat16 *act, cudaStream_t stream);

// x[t][h] = bf16(mean_s(bf(bf(sigmoid(u_s)) * normed[t][s][h]))), u_s = bf16(sum_k W[s * hidden + h][k] *
// act[t][k] * scale), the four streams' terms summed in stream order, and, with `inject_part`,
// inj[t][s] from the norm's per-stream inject partials: the FP8 row-scale mix_up (`codes` [4 *
// hidden][rank], `scales` [4 * hidden]) and hc_reduce in one launch. Four streams; needs hidden % 32
// == 0, rank % 32 == 0, 16-byte aligned operands.
void launch_up(const __nv_bfloat16 *act, int32_t rows, int32_t hidden, int32_t rank, const uint8_t *codes,
               const __nv_bfloat16 *scales, const __nv_bfloat16 *normed, const float *inject_part,
               __nv_bfloat16 *x, float *inj, cudaStream_t stream);

}  // namespace ignis::flash_next::hc_prefill
