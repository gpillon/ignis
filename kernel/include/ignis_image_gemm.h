/* ignis kernel leaf: the image model's FP8 W8A8 GEMM and its per-token activation quantization
 * -- OURS (spec image-model/02, GitHub #319; ADR 0051 tier 1, no port claim. CUTLASS 2.x's sm80
 * multistage GEMM and vLLM's scaled_mm_sm120 were read, nothing was copied).
 *
 * Activations travel as an E4M3 pair, the contract a producer's epilogue (a norm or modulation,
 * SwiGLU, the attention output) emits when it fuses the quantization:
 *   codes  [tokens][cols] E4M3FN, row-major (token t's row at codes + t * cols);
 *   scales [tokens] fp32, x[t][c] ~ scales[t] * e4m3(codes[t][c]).
 * ignis_image_quantize_tokens is the standalone producer: per token, amax = max |x[t][c]|,
 * scales[t] = amax / 448 and codes[t][c] = E4M3(x[t][c] * (448 / amax)), rounded to nearest even
 * and saturated to +-448, each step one fp32 operation. A row whose amax is below 448 * 2^-126
 * (= 7 * 2^-120, the smallest amax whose scale is a normal fp32), an all-zero row among them, gets
 * scale 1 and zero codes. A non-finite x gives a non-finite scale or code: it is never clamped
 * into a finite one.
 *
 * Weights are the FP8_E4M3FN_ROW_BF16S / row-scale-v1 payload (docs/formats/flash-next-layout.md
 * §6.1): E4M3FN codes [rows][cols] row-major, zero padding to a multiple of 256 bytes, then BF16
 * scales [rows] -- what ignis_fp8_linear reads.
 *
 * The GEMM: y[t][r] = (scales[t] * acc) * wscale[r], acc = sum_c e4m3(codes[t][c]) *
 * e4m3(w[r][c]) accumulated in fp32 on block-scaled FP8 tensor cores (mma.sync kind::mxf8f6f4
 * with every block scale 2^0; spec image-model/02 "As built" for why). Output BF16 or fp32,
 * token-major [tokens][rows].
 *
 * Every call enqueues on `stream` (NULL: the legacy stream), allocates nothing, is
 * graph-capturable and deterministic (no atomics; a fixed summation order per output). Return 0,
 * or -1 with the reason in ignis_image_gemm_last_error().
 */
#ifndef IGNIS_IMAGE_GEMM_H
#define IGNIS_IMAGE_GEMM_H

#include <stdint.h>

#include "ignis_fp8_linear.h" /* ignis_fp8_segment */

#ifdef __cplusplus
extern "C" {
#endif

/* Prepares the current device for the image GEMM (kernel attributes). Call once per device at
 * load, outside any stream capture; the GEMM refuses to run on a device that was not prepared.
 * Thread-safe; a failure is not remembered. */
int32_t ignis_image_gemm_prepare(void);

/* The per-token E4M3 quantization above, BF16 x [tokens][cols] in. `cols` is a positive multiple
 * of 16; `x` and `codes` are 16-byte aligned, `scales` 4-byte aligned. */
int32_t ignis_image_quantize_tokens(const void *x, uint32_t tokens, uint32_t cols, void *codes, float *scales,
                                    void *stream);

/* y = the GEMM above for a row-scale weight [rows][cols]. `cols` is a positive multiple of 64 and
 * `rows` of 16; `weight` and `codes` are 16-byte aligned, `scales` 4-byte and `y` 8-byte aligned.
 * `y_f32` selects fp32 output (else BF16). */
int32_t ignis_image_gemm_w8a8(const void *weight, uint32_t rows, uint32_t cols, const void *codes,
                              const float *scales, uint32_t tokens, void *y, uint32_t y_f32, void *stream);

/* GitHub #341: several row-scale weights of one quantized input in one launch -- the 27B's q | k |
 * gate | v. Segment i is `weight` [rows][cols] written to its `y` exactly as ignis_image_gemm_w8a8
 * would write it (the same instructions per output, so the same bits). 1..IGNIS_FP8_MAX_SEGMENTS
 * segments, each held to ignis_image_gemm_w8a8's shape and alignment rules. */
int32_t ignis_image_gemm_w8a8_grouped(const ignis_fp8_segment *segments, uint32_t count, uint32_t cols,
                                      const void *codes, const float *scales, uint32_t tokens, uint32_t y_f32,
                                      void *stream);

/* GitHub #341: the residual add, residual[t][r] = BF16(residual[t][r] + y[t][r]) in place, y the fp32
 * value ignis_image_gemm_w8a8 computes (one fp32 add, one rounding); `residual` BF16 [tokens][rows],
 * 8-byte aligned. The output projections' form. */
int32_t ignis_image_gemm_w8a8_add(const void *weight, uint32_t rows, uint32_t cols, const void *codes,
                                  const float *scales, uint32_t tokens, void *residual, void *stream);

/* GitHub #693 (spec #684): ignis_image_gemm_w8a8_grouped and ignis_image_gemm_w8a8_add on a tile of
 * 16 tokens and 64 output rows a CTA, for a call of 1..IGNIS_IMAGE_GEMM_TILE16_MAX_TOKENS tokens --
 * the 27B's exception matrices at 9..16 tokens. The default tile holds 128 tokens and 256 output
 * rows: such a call fills an eighth of it. Each output takes the same k32 steps in the same order
 * as on the default tile, so the same bits. The arguments and limits of the calls they stand in
 * for, and more tokens refused. ignis_image_gemm_tile16_launches counts their launches since the
 * process started: how a test tells which tile a caller ran. */
#define IGNIS_IMAGE_GEMM_TILE16_MAX_TOKENS 16
int32_t ignis_image_gemm_w8a8_grouped_tile16(const ignis_fp8_segment *segments, uint32_t count, uint32_t cols,
                                             const void *codes, const float *scales, uint32_t tokens,
                                             uint32_t y_f32, void *stream);
int32_t ignis_image_gemm_w8a8_add_tile16(const void *weight, uint32_t rows, uint32_t cols, const void *codes,
                                         const float *scales, uint32_t tokens, void *residual, void *stream);
uint64_t ignis_image_gemm_tile16_launches(void);

/* GitHub #941 (spec #937): the shared expert's two products on a tile sized to the call, tokens x
 * output rows a CTA. Each output takes the same k32 steps in the same order, at the same place in its
 * fragments, and the same epilogue as on the default tile, so the same bits on every tile. */
#define IGNIS_IMAGE_TILE_128X128 0u /* 8 warps, 48 KiB, two CTAs an SM */
#define IGNIS_IMAGE_TILE_64X64 1u   /* 4 warps, 32 KiB, three */
#define IGNIS_IMAGE_TILE_32X64 2u   /* 4 warps, 24 KiB, four */
#define IGNIS_IMAGE_TILE_128X256 3u /* the default tile, 8 warps, 96 KiB, one: a long plain product's (below) */
/* GitHub #941, round 2: 128-byte stages, for a CTA alone on its SM. */
#define IGNIS_IMAGE_TILE_128X128_K128 4u /* 8 warps, 96 KiB, one */
#define IGNIS_IMAGE_TILE_128X112_K128 5u /* 8 warps, 90 KiB, one */
/* GitHub #957, round 2: a plain product (one weight, BF16 or fp32 out; not the SwiGLU) in the persistent
 * form: one CTA an SM walks the call's tiles of 128 tokens x up to 256 outputs, 8 warps multiplying
 * and the loads of 64-byte stages into a ring as deep as the SM's shared memory holds (4 stages, 98 KiB,
 * on an RTX 50 card), the next tile's loads under this one's stores (GitHub #957, round 3: TMA boxes one
 * thread issues; 4 warps' 16-byte copies under the measurement switch IGNIS_FP8_W8A8_TMA=0). In stride: the tiles of the
 * default tile's grid, a CTA every grid-th; balanced: each CTA an equal share of the call's 32-output
 * slabs. The same bits as every other tile. */
#define IGNIS_IMAGE_TILE_PERSISTENT 6u
#define IGNIS_IMAGE_TILE_PERSISTENT_BALANCED 7u
#define IGNIS_IMAGE_TILE_COUNT 8u
#define IGNIS_IMAGE_TILE_PICK 0xFFFFFFFFu /* the tile ignis_image_gemm_pick_tile gives the device */
/* GitHub #957, round 2: the tile IGNIS_IMAGE_TILE_PICK gives the device among those a grid of one CTA a
 * tile launches (never a persistent one): the measurement switch IGNIS_FP8_W8A8_PERSISTENT=0's. */
#define IGNIS_IMAGE_TILE_PICK_GRID 0xFFFFFFFEu

/* The tile of a call of `tokens` tokens and `rows` output rows on a card of `sms` SMs: the largest
 * of 128 x 128, 64 x 64 and 32 x 64 no taller than twice the tokens whose grid gives the SMs at
 * least 0.6 CTA each, else the smallest (the FP8 linear's tiled route's rule, GitHub #822). Where
 * that is 128 x 128 and its grid no more CTAs than SMs, 128-byte stages: 128 x 112 where its grid
 * is no more CTAs than SMs either, else 128 x 128. */
uint32_t ignis_image_gemm_pick_tile(uint32_t sms, uint32_t tokens, uint32_t rows);

/* GitHub #957 (spec #954): the tile IGNIS_IMAGE_TILE_PICK gives a plain product (one weight, BF16 or
 * fp32 out: ignis_image_gemm_w8a8_sized, ignis_image_gemm_w8a8_tiled) of at least
 * IGNIS_IMAGE_GEMM_LONG_INPUTS inputs, `tokens` tokens and `rows` output rows on `sms` SMs: the
 * default tile, no taller than twice the tokens, where its grid gives the SMs at least 0.6 CTA each;
 * there 128 x 128 on 128-byte stages instead where its grid's last round fills the SMs at least 1.1
 * times as well (a round's fill: its tiles over the rounds' slots); else ignis_image_gemm_pick_tile's.
 * A shorter product, and the SwiGLU, take ignis_image_gemm_pick_tile's. */
#define IGNIS_IMAGE_GEMM_LONG_INPUTS 2048u
uint32_t ignis_image_gemm_pick_tile_long(uint32_t sms, uint32_t tokens, uint32_t rows);

/* y fp32 [tokens][rows] = ignis_image_gemm_w8a8's product of one row-scale weight, on tile `tile`
 * (an IGNIS_IMAGE_TILE_* or IGNIS_IMAGE_TILE_PICK), its shape and alignment rules; a 128-byte-stage
 * tile named takes `cols` a multiple of 128 (IGNIS_IMAGE_TILE_PICK gives 128 x 128 where it is
 * not). With `dependent` nonzero, a programmatic dependent launch of the kernel before it on
 * `stream`: it may start before that kernel ends, loading its weight, and waits for that kernel's
 * writes before it reads `codes` and `scales`. */
int32_t ignis_image_gemm_w8a8_tiled(const void *weight, uint32_t rows, uint32_t cols, const void *codes,
                                    const float *scales, uint32_t tokens, float *y, uint32_t tile, uint32_t dependent,
                                    void *stream);

/* GitHub #957 (spec #954): ignis_image_gemm_w8a8 (y BF16, or fp32 with `y_f32` nonzero, its shape and
 * alignment rules) on tile `tile` as ignis_image_gemm_w8a8_tiled takes it, `dependent` as there: the
 * same bytes as ignis_image_gemm_w8a8 on every tile. Qwen4-35B-A3B's five dense prompt products.
 * GitHub #957, round 2: IGNIS_IMAGE_TILE_PICK gives a product of at least IGNIS_IMAGE_GEMM_LONG_INPUTS
 * inputs, where ignis_image_gemm_pick_tile_long's own rule takes it, the persistent form on a card whose
 * shared memory holds its ring: balanced where each CTA's share is at least 16 slabs, else in stride;
 * IGNIS_IMAGE_TILE_PICK_GRID ignis_image_gemm_pick_tile_long's tile there. */
int32_t ignis_image_gemm_w8a8_sized(const void *weight, uint32_t rows, uint32_t cols, const void *codes,
                                    const float *scales, uint32_t tokens, void *y, uint32_t y_f32, uint32_t tile,
                                    uint32_t dependent, void *stream);

/* GitHub #957, round 3: ignis_image_gemm_w8a8_sized's product (y BF16, or fp32 with `y_f32` nonzero;
 * `dependent` as there) of a weight in the six-bit form (ignis_f6_linear.h: `form` [rows][cols],
 * ignis_f6_admits' shapes) on the persistent form, its loading warps decoding each stage's codes as
 * ignis_f6_to_fp8 writes them: the bytes ignis_image_gemm_w8a8_sized writes from ignis_f6_to_fp8's
 * payload, with no staged copy of the matrix. `tile`: IGNIS_IMAGE_TILE_PERSISTENT or _BALANCED, or
 * IGNIS_IMAGE_TILE_PICK (or _PICK_GRID), which take the persistent tile ignis_image_gemm_w8a8_sized's
 * pick gives the call; where it gives another tile, IGNIS_IMAGE_GEMM_F6_NOT_TAKEN, nothing launched: the
 * caller stages the codes (ignis_f6_to_fp8) and calls ignis_image_gemm_w8a8_sized. */
#define IGNIS_IMAGE_GEMM_F6_NOT_TAKEN 1
int32_t ignis_image_gemm_w8a8_f6(const void *form, uint32_t rows, uint32_t cols, const void *codes,
                                 const float *scales, uint32_t tokens, void *y, uint32_t y_f32, uint32_t tile,
                                 uint32_t dependent, void *stream);

/* h BF16 [tokens][rows] = BF16(silu(g) * u), silu(g) = g / (1 + e^-g), g and u the fp32 products
 * ignis_image_gemm_w8a8 computes of the row-scale `gate` and `up` [rows][cols] (the SwiGLU in the
 * epilogue: no fp32 product is written), on tile `tile` (its output rows count gate's and up's),
 * `dependent` as ignis_image_gemm_w8a8_tiled's. A persistent tile named is refused (GitHub #957). */
int32_t ignis_image_gemm_w8a8_swiglu(const void *gate, const void *up, uint32_t rows, uint32_t cols,
                                     const void *codes, const float *scales, uint32_t tokens, void *h, uint32_t tile,
                                     uint32_t dependent, void *stream);

/* Thread-local message from the most recent failed call. Never NULL. */
const char *ignis_image_gemm_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* IGNIS_IMAGE_GEMM_H */
