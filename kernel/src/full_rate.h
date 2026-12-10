// ignis kernel leaf: where a prompt route that multiplies on the tensor cores with an fp32
// accumulator runs -- OURS (the full-rate rule of spec #503, spec #926), leaf-internal.
//
// A GeForce RTX 30 or RTX 40 card (compute capability 8.6, 8.9) runs HMMA with an fp32
// accumulator, BF16's among it, at half the rate of its f16-accumulate and integer forms. The
// full-rate rule (mk/full-rate-kernels.txt, docs/agents/testing.md) is about those cards: it holds
// new code on them to the full-rate forms. From compute capability 12.0 (Blackwell) the rule does
// not apply, though the fp32 accumulator is no faster there: on the RTX 5090 it measured half the
// f16 accumulator's rate too, about 500 dense FLOP a clock per SM against about 1,010 (spec #926's
// distance review), so a route's tensor time there is bound by that rate. The prompt routes that
// need the fp32 accumulator -- the router's logits (GitHub #930), the QSA indexer's scores (#931),
// the sparse attend's Pairs form (#932) and the GDN prefill's tensor-core prepare (#933) -- run
// where the card's capability puts it outside the rule, never by the card's name, and below it the
// route of before runs. Their kernels' bodies are compiled for 12.0 and up alone
// (IGNIS_F32_ACCUMULATE_MMA): an older card's code holds a trap in their place, which the host never
// launches, so the `86` cubin holds none of their forms.
#pragma once

#include <cuda_runtime.h>

// 1 where the code being compiled may hold the tensor cores' fp32-accumulate forms: the host pass
// and compute capability 12.0 and up.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
#define IGNIS_F32_ACCUMULATE_MMA 0
#else
#define IGNIS_F32_ACCUMULATE_MMA 1
#endif

namespace ignis::full_rate {

// Whether a card of compute capability major `compute_capability_major` may run the tensor cores'
// fp32-accumulate forms, the full-rate rule leaving it out (12.0 and up, where that accumulator is
// half rate too, but no rule holds it): the one rule, the device's IGNIS_F32_ACCUMULATE_MMA's.
constexpr bool f32_accumulate(int compute_capability_major) { return compute_capability_major >= 12; }

// `f32_accumulate` of the current device, read at each call; false when the device cannot say.
inline bool f32_accumulate_here() {
  int device = 0, major = 0;
  return cudaGetDevice(&device) == cudaSuccess &&
         cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
         f32_accumulate(major);
}

} // namespace ignis::full_rate
