// ignis kernel leaf -- the attention-score tap's hook (GitHub #1010): test-only, see
// kernel/include/ignis_fn_attention_tap.h for what it scores and why compiling into ignis_kernel does not
// make it ship. qsa::run calls it after a prompt chunk's attention, while the keys are where the
// attention read them.

#pragma once

#include "flash_next_internal.h"
#include "qsa_sparse.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ignis::flash_next::attention_tap {

// Whether the tap is armed: one relaxed load, the only part a serving process runs.
bool armed();

// After the attention of a prompt chunk (batch.prompt_slot >= 0) of attention layer `attn_ordinal`:
// `q` the call's query rows (BF16 [rows][q_heads][256]), `k` its keys before the cache ([rows][2][256]),
// and where the attention read every key -- `source` (the pages, or rows by position) or, on a
// Qwen4-35B-A3B prompt call under hq-e8-2b, `prompt` (sparse::PromptRows) -- with the call's
// `selection`. 0 when the layer is not armed or the chunk holds nothing the arm asked for; -1 with
// last_error() otherwise.
int32_t record(const Geometry &g, int32_t attn_ordinal, const Batch &batch, const __nv_bfloat16 *q,
               const __nv_bfloat16 *k, const sparse::KvSource *source, const sparse::PromptRows *prompt,
               const Selection &selection, cudaStream_t stream);

const char *last_error();

}  // namespace ignis::flash_next::attention_tap
