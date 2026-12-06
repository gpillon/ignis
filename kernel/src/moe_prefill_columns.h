// ignis kernel leaf: the routed experts' prefill on its column route -- OURS, the route
// Flash-Next's set runs and the reference Qwen4-35B-A3B's prepared route is held to bit for bit
// (kernel/tests/test_moe_prefill_route.cu, GitHub #837); not part of the ABI in
// kernel/include/ignis_moe.h.
//
// ignis_moe_experts_prefill_columns is ignis_moe_experts_prefill with every column CTA of a row
// tile preparing the tile's operand itself (moe_prefill.cu), whatever route the set runs.
#ifndef IGNIS_MOE_PREFILL_COLUMNS_H
#define IGNIS_MOE_PREFILL_COLUMNS_H

#include "ignis_moe.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int32_t ignis_moe_experts_prefill_columns(const void *x, uint32_t tokens, const int32_t *ids, const float *weights,
                                          const struct ignis_moe_slot *slots,
                                          const struct ignis_moe_workspace *workspace, int64_t *acc, void *stream);

#ifdef __cplusplus
}
#endif

#endif
