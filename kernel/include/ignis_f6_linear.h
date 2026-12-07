/* ignis kernel leaf: the six-bit form of an FP8 row-scale matrix, and its linear at decode widths --
 * OURS (GitHub #881; ADR 0043, no port claim).
 *
 * The form is made at load from an FP8_E4M3FN_ROW_BF16S / row-scale-v1 payload (ignis_fp8_linear.h),
 * in place: no new download and no new byte of VRAM. Each 16-code chunk of a row keeps its three
 * top binades at E4M3's three mantissa bits, and rounds what lies below them to a step of 2^(E - 5),
 * E the chunk's top binade (at least -7), half to even. Every value of the form is an E4M3 value, so
 * a product of the form's weight and a BF16 activation is exact in fp32 as the FP8 one is, and the
 * form's linear on a payload computes what the FP8 linear computes on that payload's codes rounded
 * so (`ignis_f6_to_fp8` writes those codes). The rounding is the one GitHub #821 measured as f6b16.
 *
 * Layout. The payload keeps its size and its BF16 scales where they were (the next multiple of 256
 * bytes past rows * cols); its codes' bytes hold the form's rows, row r at r * (cols * 25 / 32):
 *   nibbles  cols / 2 bytes: chunk j's at 8 j, two little-endian words, the first holding the code
 *            pairs 0..3 and the second 4..7 (pair k = codes 2k and 2k + 1); slot q = k % 4 holds code
 *            2k's low four bits at bits 4q..4q+3 and code 2k + 1's at 16 + 4q..
 *   crumbs   cols / 4 bytes, from cols / 2: chunk j's word at 4 j, pair k's four bits at b + 0, b + 4,
 *            b + 16 and b + 20 (b = k for k < 4, k + 4 past it): code 2k's fifth bit, its sign, code
 *            2k + 1's fifth bit, its sign;
 *   shifts   cols / 32 bytes, from 3 cols / 4: chunk j's E + 7 in the low four bits of byte j / 2 for
 *            an even j, in the high four for an odd one;
 * the rest of the codes' bytes is not read. A code's six bits are its sign, two exponent bits ee and
 * three mantissa bits m (the fifth bit is ee's high one): (1 + m / 8) 2^(ee - 1) 2^(E - 2) for ee > 0,
 * m / 8 2^(E - 2) for ee = 0, the sign of a zero kept. The words are laid out so that a code pair
 * becomes the two halves of an FP16 pair with three integer operations.
 *
 * The linear sums every output as ignis_fp8_linear_grouped_paired's sized kernel does (lane l its
 * chunks l, l + 32, ... in order, a chunk's 16 products in order as fmaf, then the xor butterfly),
 * launched as a programmatic dependent of the launch before it with its first weights loaded before
 * its wait and its dependents released once its last weights are loading (GitHub #874), so each
 * output's bits are the FP8 GEMV's on the rounded codes whatever the call's token count. The GEMV
 * route only: 1..IGNIS_F6_MAX_TOKENS tokens. Every call enqueues on `stream` (NULL: the legacy
 * stream), allocates nothing, is graph-capturable and deterministic. Return 0, or -1 with the reason
 * in ignis_f6_linear_last_error().
 */
#ifndef IGNIS_F6_LINEAR_H
#define IGNIS_F6_LINEAR_H

#include "ignis_fp8_linear.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define IGNIS_F6_MAX_TOKENS 8
/* The form takes `cols` a positive multiple of IGNIS_F6_COLUMN_STEP up to IGNIS_F6_MAX_COLS. */
#define IGNIS_F6_COLUMN_STEP 512
#define IGNIS_F6_MAX_COLS 4096

/* Whether a [rows][cols] matrix has the form: rows positive and even, cols as above. */
int32_t ignis_f6_admits(uint32_t rows, uint32_t cols);

/* Rewrites the FP8 row-scale payload [rows][cols] at `payload` (on the device, 16-byte aligned) into
 * the form, in place, on the legacy stream, and waits for it. Allocates a device staging buffer of a
 * few MiB for the call's length and frees it. *unheld (may be NULL) is the codes the form could not
 * hold exactly, which the rounding above never leaves: a nonzero count fails the call. The payload is
 * then the form's: only the calls below read it. */
int32_t ignis_f6_rewrite(void *payload, uint32_t rows, uint32_t cols, uint64_t *unheld);

/* GitHub #881: the form's grouped linear, ignis_fp8_linear_grouped's arguments and limits but for
 * the weights (each segment's `weight` a payload of the form) and the columns (ignis_f6_admits'):
 * segment i's y written as ignis_fp8_linear_grouped_paired writes it from the rounded codes. A
 * single linear is one segment. */
int32_t ignis_f6_linear_grouped(const ignis_fp8_segment *segments, uint32_t count, uint32_t cols, const void *x,
                                uint32_t tokens, uint32_t y_f32, void *stream);

/* h[t][r] = silu(gate . x_t)[r] * (up . x_t)[r] in BF16, for two payloads of the form of the same
 * shape, as ignis_fp8_linear_swiglu writes it at 1..IGNIS_F6_MAX_TOKENS tokens from the rounded codes;
 * `h` 8-byte aligned. */
int32_t ignis_f6_linear_swiglu(const void *gate, const void *up, uint32_t rows, uint32_t cols, const void *x,
                               uint32_t tokens, void *h, void *stream);

/* The FP8 row-scale payload the form holds: `fp8` (ignis_fp8_payload_bytes(rows, cols) long, 16-byte
 * aligned, not overlapping `f6`) gets the rounded E4M3 codes, a zero keeping its sign, the zero
 * padding and the scales. What a call of more than IGNIS_F6_MAX_TOKENS tokens hands the FP8 linear's
 * tensor-core route. */
int32_t ignis_f6_to_fp8(const void *f6, uint32_t rows, uint32_t cols, void *fp8, void *stream);

/* Thread-local message from the most recent failed call. Never NULL. */
const char *ignis_f6_linear_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* IGNIS_F6_LINEAR_H */
