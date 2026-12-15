// ignis kernel leaf -- Qwen4-35B-A3B's dense prompt products INT8 by INT8 (GitHub #942, spec #937;
// OURS): which matrices' prompt calls take INT8 activations, the shared expert's products on them,
// and the INT8 copies a load makes of the hyper-connection mixes. A dense matrix's INT8 copy is
// ignis_dense_prefill.h's row-scale matrix, converted from the file's FP8 row-scale codes (a six-bit
// matrix's staged back as E4M3 first, the values its other calls read) by the call that multiplies
// by it, into the call's own scratch (GitHub #971: a load held every copy before, 1.39 GB of
// Qwen4-35B-A3B's); the FP8 codes stay, the decode and verify rounds' GEMVs read them.
#ifndef IGNIS_FLASH_NEXT_INT8_PROMPT_H
#define IGNIS_FLASH_NEXT_INT8_PROMPT_H

#include "bind.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace ignis::flash_next {

// Marks the trunk's matrices whose prompt calls run INT8 by INT8 (Linear::int8), the five of #880
// whose prompt calls take 8-bit activations (fn_linear's fp8_activations) at a shape the row-scale
// ops run: each GDN layer's qkv, z and out projections and each attention layer's q and o
// projections.
void mark_int8(Weights &w);

// The scratch a call on one of them takes for its INT8 copy: the largest
// ignis_dense_rowscale_weight_bytes among them, read off the matrices' shapes alone, so a plan's
// descriptors give the load's figure; 0 with none.
std::size_t int8_call_copy_bytes(const Weights &w);

// GitHub #943: the bytes of the INT8 copies of every hyper-connection mix whose two products are FP8
// row-scale (each layer's two; the final mixer keeps BF16): its down and up products'
// (hc_prompt8.h's int8_weights layout, each 256-byte aligned), in the layers' order. What the plan
// holds and make_int8_copies fills; read off the shapes alone.
std::size_t int8_copy_bytes(const Weights &w);

// Converts those mixes' products into `base` (int8_copy_bytes long, 256-byte aligned) on `stream`
// and points each mix's HcWeights::mix_down_int8 / mix_up_int8 at its copies (GitHub #971: mix_up's
// of its rows rotated). 0, or -1 with *error.
int32_t make_int8_copies(Weights &w, void *base, std::size_t bytes, cudaStream_t stream, std::string *error);

// The workspace a shared expert call of up to `rows` rows takes on INT8 activations
// (fn_shared_expert_int8): x's INT8 activations, the gate and up products in fp32, h's INT8
// activations, the call's INT8 copies of gate above up and of down (GitHub #971), then the split's
// workspace, each 256-byte aligned.
std::size_t shared_int8_bytes(int32_t rows, int32_t hidden, int32_t intermediate);

// The shared expert on INT8 activations, for a call of `tokens` rows past the GEMV's, on INT8 copies
// of `w`'s three matrices the call converts into its workspace (gate above up
// [2 intermediate, hidden] in one copy, then down; a six-bit expert's from its codes staged once at
// load, or staged now at MoeWeights::shared_stage): x BF16 [tokens][hidden] quantized per token, gate
// and up in one GEMM into fp32 (the copy's two halves through the split), h = BF16(silu(gate) * up) written to `h` BF16
// [tokens][intermediate] as the FP8 route rounds it, h quantized per token, and the down product,
// fp32, into `shared` [tokens][hidden]. Each row's bytes are its own whatever call holds it. 0, or
// -1 with fn_set_error.
int32_t fn_shared_expert_int8(const MoeWeights &w, int32_t hidden, int32_t intermediate, const void *x, int32_t tokens,
                              void *workspace, void *h, float *shared, cudaStream_t stream);

}  // namespace ignis::flash_next

#endif  // IGNIS_FLASH_NEXT_INT8_PROMPT_H
