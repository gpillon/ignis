// ignis kernel leaf: the DFlash2 drafter's window (GLOSSARY.md) at every drafter's heads -- an
// ADAPTED op (ADR 0051 tier 2; GitHub #812), leaf-internal: the rotation of queries and keys, the
// attention over a lane's window and the append into it. The vendored operations take 32 query heads
// over 8 key heads, Qwen3.8-27B's drafter, which keeps them, launch for launch; Qwen4-35B-A3B's 16
// over 2 run the kernels of kernel/src/dflash2_window.cuh. Each function reads the heads from its
// tensors' shapes, takes the vendored operation's tensors otherwise unchanged
// (`ninfer/ops/{rope,swa,kv_cache_append_prefix}.h`), and throws std::invalid_argument, naming the
// heads, where no kernel runs them.
#pragma once

#include "ninfer/ops/kv_cache_append_prefix.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/swa.h"

#include <cstddef>
#include <cstdint>

namespace ignis::dflash2 {

// `ninfer::ops::rope` in place on `query` and `key`, [128, heads, T] at positions [T]: the whole head
// rotates and the angle is reduced in FP64, so a position past a million keeps its precision. (The
// vendored operation's fallback for other heads multiplies in FP32.)
void rotate(const ninfer::Tensor &positions, const ninfer::ops::RopeFrequencies &frequencies, ninfer::Tensor &query,
            ninfer::Tensor &key, cudaStream_t stream);

// The same for keys alone, the append's.
void rotate_keys(const ninfer::Tensor &positions, const ninfer::ops::RopeFrequencies &frequencies,
                 ninfer::Tensor &key, cudaStream_t stream);

// The most columns a lane's block holds under these heads: 16 for 32 over 8, 8 for 16 over 2.
std::int32_t max_block_columns(std::int32_t query_heads, std::int32_t kv_heads);

// What `attend` takes of its workspace for blocks of up to `max_tokens` columns across `lanes`.
std::size_t attention_workspace_bytes(std::int32_t query_heads, std::int32_t kv_heads,
                                      ninfer::ops::SwaContextExecutionEnvelope envelope, std::int32_t max_tokens,
                                      std::int32_t lanes);

// `ninfer::ops::swa`: each query column over its lane's window and its block's own columns, all of
// them or, where `causal`, those up to its own (Qwen4-35B-A3B's drafter). The vendored operation has
// no causal form, so 32 heads over 8 refuse it.
void attend(const ninfer::Tensor &query, const ninfer::Tensor &key, const ninfer::Tensor &value,
            const ninfer::Tensor &positions, const ninfer::Tensor &valid_columns, const ninfer::Tensor &lanes,
            float scale, bool causal, const ninfer::CyclicKVCacheLayerView &window,
            ninfer::ops::SwaContextExecutionEnvelope envelope, ninfer::WorkspaceArena &workspace,
            ninfer::Tensor &out, cudaStream_t stream);

// `ninfer::ops::kv_cache_append_prefix`, the cyclic form: each lane's leading `counts` columns into
// its window.
void append(const ninfer::Tensor &key, const ninfer::Tensor &value, const ninfer::Tensor &positions,
            const ninfer::Tensor &counts, const ninfer::Tensor &lanes,
            ninfer::ops::KVCacheAppendPrefixExecutionEnvelope envelope,
            const ninfer::CyclicKVCacheLayerView &window, cudaStream_t stream);

} // namespace ignis::dflash2
