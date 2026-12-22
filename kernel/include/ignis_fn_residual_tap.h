/* ignis kernel leaf: Flash-Next residual-stack tap -- test-only diagnostic
 * seam (spec flash-next/07 phase A, GitHub #306).
 *
 * NOT part of the public flat C ABI. It copies the trunk's final residual
 * stack -- the output of the last decoder layer, before the final
 * hyper-connection mixer, BF16 [rows][streams * hidden], stream-major -- of
 * every prefill chunk to a host buffer, so a measurement can feed the
 * checkpoint's MTP head (whose hidden input is that pre-mixer stack) the
 * states the engine itself computes.
 *
 * It ships nowhere, for the same reason `ignis_kv_capture.h` does not:
 * `residual_tap.cu` compiles into the intermediate `ignis_kernel` archive, but
 * only `crates/core`'s non-default `residual-tap` feature declares these
 * symbols. The production trace is the disarmed flag load per prefill chunk
 * in the Flash-Next program's prefill.
 *
 * Process-wide: one arm at a time, and nothing else may prefill a Flash-Next
 * sequence while it is armed.
 */
#ifndef IGNIS_FN_RESIDUAL_TAP_H
#define IGNIS_FN_RESIDUAL_TAP_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Arm the tap: every prefill chunk's rows at positions
 * [first_position, first_position + max_rows) are copied to
 * `out_rows + (position - first_position) * row_elems`. `row_elems` is the
 * residual width the caller expects (streams * hidden); a chunk of another
 * width is refused by the record, which fails the prefill naming it. 0 on
 * success, -1 (see last_error) on a bad argument or when already armed. */
int32_t ignis_fn_residual_tap_arm(uint16_t *out_rows, int64_t first_position, int64_t max_rows,
                                  int32_t row_elems);

/* Disarm, and report how many rows were captured (rows_written may be
 * null). Disarming an unarmed tap is not an error. */
int32_t ignis_fn_residual_tap_disarm(int64_t *rows_written);

const char *ignis_fn_residual_tap_last_error(void);

/* GitHub #813: the attention-input tap, the same kind of seam for a DFlash2
 * drafter's inputs. Armed with `layer_count` target layers, every prefill
 * chunk's attention input of each -- the layer's hyper-connection read's mixed
 * rows, BF16 [rows][hidden], before attention -- at positions
 * [first_position, first_position + max_rows) is copied to
 * `out_rows + ((position - first_position) * layer_count + slot) * hidden`,
 * slot being the layer's place in `layers`: a position's rows of every layer,
 * concatenated in that order. A chunk of another width than `hidden` is
 * refused by the record. Decode and verify rounds are never copied. 0 on
 * success, -1 (see last_error) on a bad argument or when already armed. */
int32_t ignis_fn_attention_input_tap_arm(uint16_t *out_rows, int64_t first_position, int64_t max_rows,
                                         int32_t hidden, const int32_t *layers, int32_t layer_count);

/* Disarm, and report how many positions were captured (rows_written may be
 * null). Disarming an unarmed tap is not an error. */
int32_t ignis_fn_attention_input_tap_disarm(int64_t *rows_written);

/* GitHub #950: the indexer tap, the same kind of seam for the QSA indexer's
 * prompt inputs, so its kernel bench reads real text. Armed on one attention
 * layer (`attn_ordinal`, its place among the model's attention layers), every
 * prompt chunk's index_qk_proj output of that layer -- BF16 [rows][row_elems],
 * the query heads then the key -- at positions [first_position,
 * first_position + max_rows) is copied to
 * `out_qk + (position - first_position) * row_elems`, the layer's q_norm then
 * k_norm (BF16 [2][128]) to `out_norms` and its rope (the 32 fp32 inverse
 * frequencies, then the attention factor) to `out_rope`. Decode and verify
 * rounds are never copied. 0 on success, -1 (see last_error) on a bad
 * argument or when already armed. */
int32_t ignis_fn_indexer_tap_arm(uint16_t *out_qk, int64_t first_position, int64_t max_rows, int32_t attn_ordinal,
                                 int32_t row_elems, uint16_t *out_norms, float *out_rope);

/* Disarm, and report how many positions were captured (rows_written may be
 * null). Disarming an unarmed tap is not an error. */
int32_t ignis_fn_indexer_tap_disarm(int64_t *rows_written);

#ifdef __cplusplus
}

#include <cuda_runtime.h>

/* The hook the prefill calls after the forward of a chunk of `rows` rows at
 * `position`: copies the armed overlap on `stream` (the chunk's own
 * synchronize completes it). 0 when disarmed, without touching the stream. */
int32_t ignis_fn_residual_tap_record(int64_t position, int32_t rows, int32_t row_elems,
                                     const void *device_rows, cudaStream_t stream);

/* The hook the prefill's forward calls after layer `layer`'s attention mix of
 * a chunk of `rows` rows at `position`: copies the armed overlap on `stream`
 * when the layer is armed. 0 when disarmed, without touching the stream. */
int32_t ignis_fn_attention_input_tap_record(int32_t layer, int64_t position, int32_t rows, int32_t hidden,
                                            const void *device_rows, cudaStream_t stream);

/* The hook the indexer calls after attention layer `attn_ordinal`'s
 * projection of a prompt chunk of `rows` rows at `position` (a lane of
 * several tokens, not a verify pass): copies the armed overlap on `stream`
 * when the layer is armed, its norms (device BF16 [128] each) and its rope
 * (host fp32 [33]) with it. 0 when disarmed, without touching the stream. */
int32_t ignis_fn_indexer_tap_record(int32_t attn_ordinal, int64_t position, int32_t rows, int32_t row_elems,
                                    const void *qk, const void *q_norm, const void *k_norm, const float *rope,
                                    cudaStream_t stream);

/* GitHub #951: how many times any of the three taps -- or the attention-score
 * tap (ignis_fn_attention_tap.h, GitHub #1010) -- was armed or disarmed, so a
 * prompt chunk's graph readied ahead is launched only by a chunk whose forward
 * the taps left as they were (prefill_graph.h's Key). */
uint64_t ignis_fn_taps_generation(void);

/* GitHub #1010: the attention-score tap's arm and disarm move the generation. */
void ignis_fn_taps_changed(void);
#endif

#endif /* IGNIS_FN_RESIDUAL_TAP_H */
