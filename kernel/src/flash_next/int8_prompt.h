// ignis kernel leaf -- Qwen4-35B-A3B's dense prompt products INT8 by INT8 (GitHub #942, spec #937;
// OURS): the INT8 copies a load makes of the matrices whose prompt calls take 8-bit activations,
// and the shared expert's products on them. The copies are ignis_dense_prefill.h's row-scale
// matrices, converted once at load from the file's FP8 row-scale codes (a six-bit matrix's staged
// back as E4M3 first, the values its other calls read); the FP8 codes stay, the decode and verify
// rounds' GEMVs read them.
#ifndef IGNIS_FLASH_NEXT_INT8_PROMPT_H
#define IGNIS_FLASH_NEXT_INT8_PROMPT_H

#include "bind.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace ignis::flash_next {

// The trunk's matrices a load copies to INT8, the five of #880 whose prompt calls take 8-bit
// activations (fn_linear's fp8_activations): each GDN layer's qkv, z and out projections and each
// attention layer's q and o projections; with `shared`, each layer's shared expert too (gate above
// up in one copy, then down). The bytes of every copy, each one ignis_dense_rowscale_weight_bytes,
// laid out in that order: what the plan holds and make_int8_copies fills. Read off the matrices'
// shapes alone, so a plan's descriptors give the load's figure. GitHub #943: with `dense` false the
// five and the shared expert take none; with `mixes`, every hyper-connection mix whose two products
// are FP8 row-scale (each layer's two; the final mixer keeps BF16) gets the INT8 copies of its down and
// up products (hc_prompt8.h's int8_weights layout, each 256-byte aligned), after the rest.
std::size_t int8_copy_bytes(const Weights &w, int32_t hidden, int32_t shared_intermediate, bool dense, bool shared,
                            bool mixes);

// Converts those matrices into `base` (int8_copy_bytes long, 256-byte aligned) on `stream` and
// points each one's Linear::int8 (and MoeWeights' shared_*_int8) at its copy. A six-bit matrix is
// staged as E4M3 first where its prompt calls stage it (Linear::stage, MoeWeights::shared_stage).
// 0, or -1 with *error.
// GitHub #943: and points each such mix's HcWeights::mix_down_int8 / mix_up_int8 at its copies.
int32_t make_int8_copies(Weights &w, int32_t hidden, int32_t shared_intermediate, bool dense, bool shared, bool mixes,
                         void *base, std::size_t bytes, cudaStream_t stream, std::string *error);

// The workspace a shared expert call of up to `rows` rows takes on INT8 activations
// (fn_shared_expert_int8): x's INT8 activations, the gate and up products in fp32, h's INT8
// activations, each 256-byte aligned.
std::size_t shared_int8_bytes(int32_t rows, int32_t hidden, int32_t intermediate);

// The shared expert on INT8 activations, on `w`'s INT8 copies, for a call of `tokens` rows past the
// GEMV's: x BF16 [tokens][hidden] quantized per token, gate and up in one GEMM into fp32 (the copy's
// two halves through the split), h = BF16(silu(gate) * up) written to `h` BF16
// [tokens][intermediate] as the FP8 route rounds it, h quantized per token, and the down product,
// fp32, into `shared` [tokens][hidden]. Each row's bytes are its own whatever call holds it. 0, or
// -1 with fn_set_error.
int32_t fn_shared_expert_int8(const MoeWeights &w, int32_t hidden, int32_t intermediate, const void *x, int32_t tokens,
                              void *workspace, void *h, float *shared, cudaStream_t stream);

}  // namespace ignis::flash_next

#endif  // IGNIS_FLASH_NEXT_INT8_PROMPT_H
