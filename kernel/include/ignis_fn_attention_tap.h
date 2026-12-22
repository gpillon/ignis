/* ignis kernel leaf: the Flash-Next program's attention-score tap -- test-only
 * diagnostic seam (GitHub #1010, spec #997).
 *
 * NOT part of the public flat C ABI. The program's attention never materializes
 * its scores (qsa_sparse.h: online softmax over tiles), so nothing could read
 * what Qwen4-35B-A3B's heads score. Armed, this scores the query row of one
 * cache position -- a prefill's last -- in every armed attention layer, for each
 * query head, over a named span of keys, `q . k / 16` before the softmax: the
 * query row as `prepare` left it, each key as the attention read it, right after
 * the attention of the prompt chunk that holds the position.
 *
 * Two readings, because past dense_threshold() visible keys (2,051 on both
 * models) a row reads only the keys its indexer lists:
 *   - `every`: every key of the span, each read where the attention reads it
 *     (the BF16 pages; under hq-e8-2b the rows the call decoded, by the
 *     prompt route's rule for this row: its own key plain, the 512 before it
 *     through the residual window, the rest from the codec);
 *   - `read`: the same scores on the keys the attention read for this row,
 *     -inf on the others -- a softmax over the span then weighs what the
 *     attention weighed. Below the threshold the row reads every key, and the
 *     two readings are the same bits.
 * And, for a reference outside the program, the query row and the keys before
 * the cache (each prompt chunk's normed, roped K rows, as `prepare` left them),
 * when the caller gives room for them.
 *
 * Positions are cache positions: an image's tokens keep their prompt indices.
 *
 * It ships nowhere, as ignis_fn_residual_tap.h does not: attention_tap.cu
 * compiles into the intermediate `ignis_kernel` archive, but only crates/core's
 * non-default `attn-tap` feature declares these symbols. The production trace is
 * one relaxed flag load per attention call (fn_qsa_attention); no device code
 * of the attention changes. Armed, the tap scores on the card and copies at the
 * disarm: a test speed. A prompt chunk it has work in refuses a graph capture by
 * name (prefill_graph.h: that chunk runs eagerly, and the load's later chunks
 * too). Every arm and disarm moves ignis_fn_taps_generation.
 *
 * Process-wide: one arm at a time, and the caller arms, runs one sequence's
 * prefill, and disarms.
 */
#ifndef IGNIS_FN_ATTENTION_TAP_H
#define IGNIS_FN_ATTENTION_TAP_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Arm the tap.
 *
 * `attn_ordinals[n_layers]`: the attention layers, by their place among the
 * model's attention layers (0..9 on Qwen4-35B-A3B), each at most once.
 * `q_heads`: the query heads a layer has; a call of another count fails.
 * `query_position`: the cache position whose row is scored.
 * `key_begin`, `key_count`: the span [key_begin, key_begin + key_count), at
 * most up to the query's own key (key_begin + key_count <= query_position + 1).
 * `read_out`, `every_out`: caller-allocated, `n_layers * q_heads * key_count`
 *   floats each, [layer][q_head][key] in the order given, written at the disarm.
 * `q_out` (may be null): `n_layers * q_heads * 256` uint16_t, the query row's
 *   BF16 bits [layer][q_head][dim].
 * `k_out` (may be null): `n_layers * max_positions * kv_heads * 256` uint16_t,
 *   [layer][position][kv_head][dim], the keys before the cache of every
 *   position below `max_positions` a prompt chunk wrote (kv_heads = 2). Rows
 *   never written stay as the caller left them.
 *
 * The buffers must stay valid until the disarm. Returns 0, or -1 with
 * `ignis_fn_attention_tap_last_error` on a null pointer, an empty, negative or
 * repeated ordinal, a span outside [0, query_position], a non-positive count,
 * `k_out` without `max_positions`, a device allocation that fails, or an arm
 * while armed. */
int32_t ignis_fn_attention_tap_arm(const int32_t *attn_ordinals, int32_t n_layers, int32_t q_heads,
                                   int64_t query_position, int64_t key_begin, int64_t key_count,
                                   float *read_out, float *every_out, uint16_t *q_out, uint16_t *k_out,
                                   int64_t max_positions);

/* Disarm, and report, for each armed layer: `seen` (0/1) whether the query row
 * was scored; `read_keys` how many keys its attention read (every visible key
 * on a dense call, its list's length otherwise; -1 unseen); `k_rows` how many
 * key rows were copied to `k_out`. Each may be null. Copies the scores (and the
 * rows) to the arm's buffers first, after a device synchronize. Disarming an
 * unarmed tap is not an error. */
int32_t ignis_fn_attention_tap_disarm(int32_t *seen, int64_t *read_keys, int64_t *k_rows);

const char *ignis_fn_attention_tap_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* IGNIS_FN_ATTENTION_TAP_H */
