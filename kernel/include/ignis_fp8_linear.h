/* ignis kernel leaf: the FP8 row-scale linear -- OURS (spec flash-next/04's op, written for spec
 * 02's shared expert; ADR 0043, no port claim).
 *
 * `weight` is an FP8_E4M3FN_ROW_BF16S / row-scale-v1 payload (docs/formats/flash-next-layout.md
 * §6.1): E4M3FN codes [rows][cols] row-major, zero padding to a multiple of 256 bytes, then BF16
 * scales [rows]. y[t][r] = scale[r] * sum_c e4m3(code[r][c]) * x[t][c] with BF16 activations,
 * token-major (token t's row at x + t * cols), and fp32 accumulation: an E4M3 x BF16 product is
 * exact in fp32, so the only roundings are the accumulation's and the output's.
 *
 * Calls of up to 8 tokens take a GEMV route, wider ones BF16 tensor cores. The single and SwiGLU
 * calls' GEMV route runs the paired form below (GitHub #819) wherever it takes the columns, the
 * one-row form past them: the same bits either way. The single and residual-add calls' tensor-core
 * route runs its tiled form below (GitHub #822) wherever the device holds it: the same bits as its
 * portable form. Every call enqueues
 * on `stream` (NULL: the legacy stream), allocates nothing, is graph-capturable and
 * deterministic. Return 0, or -1 with the reason in ignis_fp8_linear_last_error().
 */
#ifndef IGNIS_FP8_LINEAR_H
#define IGNIS_FP8_LINEAR_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Prepares the current device for the FP8 linear (kernel attributes). Call once per device at
 * load, outside any stream capture; the ops refuse to run on a device that was not prepared.
 * Thread-safe; a failure is not remembered. */
int32_t ignis_fp8_linear_prepare(void);

/* y = W x as above. `cols` is a multiple of 64 and `rows` a multiple of 16; `weight` and `x`
 * are 16-byte aligned and `y` 8-byte aligned. `y_f32` selects fp32 output (else BF16). */
int32_t ignis_fp8_linear(const void *weight, uint32_t rows, uint32_t cols, const void *x,
                         uint32_t tokens, void *y, uint32_t y_f32, void *stream);

/* h[t][r] = silu(gate . x_t)[r] * (up . x_t)[r] in BF16, for two FP8 row-scale weights of the
 * same shape; `h` 8-byte aligned. */
int32_t ignis_fp8_linear_swiglu(const void *gate, const void *up, uint32_t rows, uint32_t cols,
                                const void *x, uint32_t tokens, void *h, void *stream);

/* GitHub #306: several FP8 row-scale linears of one input in one launch -- a decode round's
 * projections of the same x. Segment i is `weight` [rows][cols] written to its `y` exactly as
 * ignis_fp8_linear would write it (the same GEMV code for each output row, so the same bits). The
 * GEMV route only: 1..IGNIS_FP8_GEMV_MAX_TOKENS tokens, at most IGNIS_FP8_MAX_SEGMENTS segments,
 * every `rows` a positive multiple of 16, every weight and x 16-byte aligned, every y 8-byte
 * aligned. */
#define IGNIS_FP8_GEMV_MAX_TOKENS 8
#define IGNIS_FP8_MAX_SEGMENTS 4
typedef struct ignis_fp8_segment {
  const void *weight;
  uint32_t rows;
  void *y;
} ignis_fp8_segment;
int32_t ignis_fp8_linear_grouped(const ignis_fp8_segment *segments, uint32_t count, uint32_t cols,
                                 const void *x, uint32_t tokens, uint32_t y_f32, void *stream);

/* GitHub #678 (spec #672): ignis_fp8_linear_grouped's paired form, the 27B's grouped q | k | gate |
 * v exception projection at decode widths, and since GitHub #819 Flash-Next's and Qwen4-35B-A3B's
 * grouped projections: two output rows a warp, every code load of a batch issued before its first
 * multiply-add, each output summed in the one-row form's order, so every segment's y holds the
 * bytes ignis_fp8_linear_grouped writes. That call's arguments and limits, and `cols` at most
 * IGNIS_FP8_PAIRED_MAX_COLS; up to 4096 columns its kernel is sized to them.
 * ignis_fp8_linear_paired_launches counts the paired form's launches since the process started, the
 * single and SwiGLU calls' among them: how a test tells which form a caller ran. */
#define IGNIS_FP8_PAIRED_MAX_COLS 6144
int32_t ignis_fp8_linear_grouped_paired(const ignis_fp8_segment *segments, uint32_t count, uint32_t cols,
                                        const void *x, uint32_t tokens, uint32_t y_f32, void *stream);
uint64_t ignis_fp8_linear_paired_launches(void);

/* GitHub #874: the paired form's kernel sized to the call (up to 4096 columns) launches as a
 * programmatic dependent of the launch before it on the stream, from compute capability 9.0: it
 * loads its weights' first codes and scales before it waits for that launch, and reads x only
 * after; past that wait, once its last weights are loading, it releases the launch after it, which
 * must read its output only after its own wait (the next sized GEMV does). Its grid spans
 * the device's SMs wherever the call's rows allow (one warp a CTA where two would leave SMs idle).
 * The bytes are the one-row form's either way. ignis_fp8_linear_set_dependent(0) launches that
 * kernel plainly from then on, process-wide, and (1) as a dependent again, the default: the other
 * form for the tests and the bench; nothing in the program calls it. */
void ignis_fp8_linear_set_dependent(int32_t on);

/* GitHub #819: ignis_fp8_linear_swiglu on the GEMV route's one-row form at 1..8 tokens, whatever
 * the columns: the form the paired form replaced where it takes the columns, and the reference
 * test_fp8_linear holds the paired form to byte for byte. Its arguments and limits; nothing else
 * calls it. */
int32_t ignis_fp8_linear_swiglu_one_row(const void *gate, const void *up, uint32_t rows, uint32_t cols,
                                        const void *x, uint32_t tokens, void *h, void *stream);

/* GitHub #341: the residual add, residual[t][r] = BF16(residual[t][r] + y[t][r]) in place, y the
 * fp32 value ignis_fp8_linear computes on the same route (one fp32 add, one rounding); `residual`
 * BF16 [tokens][rows], 8-byte aligned. The 27B's output projections with BF16 activations. */
int32_t ignis_fp8_linear_add(const void *weight, uint32_t rows, uint32_t cols, const void *x,
                             uint32_t tokens, void *residual, void *stream);

/* GitHub #822: the tensor-core route's two forms, past IGNIS_FP8_GEMV_MAX_TOKENS tokens. The portable
 * form runs every output on 128 tokens x 128 outputs a CTA, one CTA an SM, on any card (below compute
 * capability 12.0 a single product on 64 x 64 or 32 x 64 where 128 x 128 would leave an SM without a CTA,
 * GitHub #971). The tiled form
 * (the sm_120a set's image alone, so cards of compute capability 12.0) runs each output's
 * instructions in the portable form's order, so the same bits, on a tile sized to the call: 128 x
 * 128 two CTAs an SM, 64 x 64 or 32 x 64 where fewer tiles would leave SMs idle. ignis_fp8_linear and
 * ignis_fp8_linear_add take the tiled form wherever the device holds it, and (GitHub #956) its
 * equal-share form (below) where the call has a wave of the card's passes or more; there
 * ignis_fp8_linear_swiglu takes the equal-share form too, else the portable one.
 *
 * ignis_fp8_linear_portable and ignis_fp8_linear_tiled run one form whatever the device holds (the
 * tiled one at the named tile, refused where the device has no image of it): the references the
 * tests hold the forms to each other with and the bench's arms; nothing in the program calls them.
 * `y_mode` is the output's form: IGNIS_FP8_Y_BF16, IGNIS_FP8_Y_F32 or IGNIS_FP8_Y_ADD (y holds the
 * residual, as ignis_fp8_linear_add's). ignis_fp8_linear_tiled_here says whether the current device
 * runs the tiled form, ignis_fp8_linear_tiled_launches counts its launches since the process
 * started: how a test tells which form a caller ran. */
#define IGNIS_FP8_Y_BF16 0
#define IGNIS_FP8_Y_F32 1
#define IGNIS_FP8_Y_ADD 2
#define IGNIS_FP8_TILES 3
int32_t ignis_fp8_linear_portable(const void *weight, uint32_t rows, uint32_t cols, const void *x,
                                  uint32_t tokens, void *y, uint32_t y_mode, void *stream);
int32_t ignis_fp8_linear_tiled(const void *weight, uint32_t rows, uint32_t cols, const void *x,
                               uint32_t tokens, void *y, uint32_t y_mode, uint32_t tile, void *stream);
/* GitHub #971: the portable form on the named tile (one of IGNIS_FP8_TILES, the tiled form's three) on any
 * device: below compute capability 12.0 ignis_fp8_linear and ignis_fp8_linear_add run a call past the GEMV
 * route on the tile its plan picks among them, the same bits on each; ignis_fp8_linear_portable runs that
 * pick too, 128 x 128 from 12.0. The tests' handle on each tile; nothing in the program calls it. */
int32_t ignis_fp8_linear_portable_at(const void *weight, uint32_t rows, uint32_t cols, const void *x,
                                     uint32_t tokens, void *y, uint32_t y_mode, uint32_t tile, void *stream);
int32_t ignis_fp8_linear_tiled_here(void);
uint64_t ignis_fp8_linear_tiled_launches(void);

/* GitHub #956: the tiled route's equal-share form (the sm_120a set's image alone): each output's
 * instructions in the portable form's order, so the same bits, on the 128 x 128 tile's warps and
 * stages, a grid of resident CTAs each taking an equal share of the call (16 tokens by a column
 * tile a unit), so the card's SMs all work until the call's end at any width. Its launches count
 * in ignis_fp8_linear_tiled_launches.
 *
 * ignis_fp8_linear_shares runs a single call or residual add on it, ignis_fp8_linear_swiglu_shares
 * a SwiGLU, whatever the device's plan picks (refused where the device has no image of it): the
 * tests' and the bench's arms.
 * ignis_fp8_linear_swiglu_portable runs ignis_fp8_linear_swiglu's portable form whatever the
 * device holds, past IGNIS_FP8_GEMV_MAX_TOKENS tokens: the reference the tests hold the SwiGLU's
 * tiled form to. Nothing in the program calls either.
 *
 * ignis_fp8_linear_segments: several FP8 row-scale linears of one x past the GEMV route's widths
 * (a prompt chunk's projections of the same activations), BF16 out: one launch of the form, their
 * rows side by side, where the device holds it, else one launch each on ignis_fp8_linear's route.
 * Segment i's y holds the bytes ignis_fp8_linear writes for its weight. ignis_fp8_linear_grouped's
 * segments and limits, but more than IGNIS_FP8_GEMV_MAX_TOKENS tokens. */
int32_t ignis_fp8_linear_shares(const void *weight, uint32_t rows, uint32_t cols, const void *x,
                                uint32_t tokens, void *y, uint32_t y_mode, void *stream);
int32_t ignis_fp8_linear_swiglu_shares(const void *gate, const void *up, uint32_t rows, uint32_t cols,
                                       const void *x, uint32_t tokens, void *h, void *stream);
int32_t ignis_fp8_linear_swiglu_portable(const void *gate, const void *up, uint32_t rows, uint32_t cols,
                                         const void *x, uint32_t tokens, void *h, void *stream);
int32_t ignis_fp8_linear_segments(const ignis_fp8_segment *segments, uint32_t count, uint32_t cols,
                                  const void *x, uint32_t tokens, void *stream);

/* GitHub #956, round 3: the tensor-core route's persistent form (the sm_120a set's image alone): each
 * output's instructions in the portable form's order, so the same bits, on one CTA an SM, each an equal
 * share in modelled time of the call's atoms (16 tokens by 8 outputs), its 8 multiplying warps fed by a
 * ring of TMA stages and widening each code in registers, launched as a programmatic dependent of the
 * launch before it on the stream. ignis_fp8_linear (BF16 out) and ignis_fp8_linear_segments take it where
 * its plan's modelled time is at most 17 sixteenths of the equal-share form's or the tiles' (launch_plan.h's
 * fp8_linear_persistent_takes); its launches count in ignis_fp8_linear_tiled_launches. The switch
 * IGNIS_FP8_LINEAR_PERSISTENT, read at each call: unset or `1`, as above; `0`, no call takes it (the
 * comparison a measurement of the form needs); `atoms`, the calls it takes run on shares equal in atoms
 * instead; any other value fails the call, naming the variable.
 *
 * ignis_fp8_linear_persistent runs ignis_fp8_linear_segments' call (one segment: ignis_fp8_linear's, BF16
 * out) on the form whatever its rule says (refused where the device has no image of it): the tests' and
 * the bench's arm. Nothing in the program calls it. */
int32_t ignis_fp8_linear_persistent(const ignis_fp8_segment *segments, uint32_t count, uint32_t cols,
                                    const void *x, uint32_t tokens, void *stream);

/* GitHub #983: a verify call of up to IGNIS_FP8_VERIFY_MAX_TOKENS tokens (GitHub #987: from one, where
 * #983 took those past IGNIS_FP8_GEMV_MAX_TOKENS alone)
 * on the BF16 tensor cores: several linears of one x in one launch (ignis_fp8_linear_grouped's
 * segments), each weight read once for all the tokens where launches of 8 read it once each. y as
 * ignis_fp8_linear defines it, summed in an order of its own: not the GEMV's bits, but within the same
 * fp32 accumulation error of the product, and a token's are the same in any call of this route, whatever
 * its other tokens, its place among them and its segments. `cols` a positive multiple of
 * IGNIS_FP8_VERIFY_COLUMNS, every `rows` a positive multiple of 16; the other limits are ignis_fp8_linear_grouped's. A programmatic
 * dependent of the launch before it on `stream`: it reads the weights before that one is done, and x
 * after. It lets the next launch start at once: before its own wait that one may read nothing a launch
 * before it writes, y among them, and write nothing.
 *
 * ignis_fp8_linear_verify_swiglu is ignis_fp8_linear_swiglu on the route. ignis_fp8_linear_verify_here
 * says whether the current device was prepared for it (every card, but under IGNIS_FP8_VERIFY=0); else
 * both refuse. ignis_fp8_linear_verify_launches counts its launches since the process
 * started: how a test tells which route a caller ran. */
#define IGNIS_FP8_VERIFY_MAX_TOKENS 64
#define IGNIS_FP8_VERIFY_COLUMNS 512
int32_t ignis_fp8_linear_verify(const ignis_fp8_segment *segments, uint32_t count, uint32_t cols, const void *x,
                                uint32_t tokens, uint32_t y_f32, void *stream);
int32_t ignis_fp8_linear_verify_swiglu(const void *gate, const void *up, uint32_t rows, uint32_t cols, const void *x,
                                       uint32_t tokens, void *h, void *stream);
int32_t ignis_fp8_linear_verify_here(void);
uint64_t ignis_fp8_linear_verify_launches(void);

/* GitHub #341: the bytes of a row-scale-v1 payload [rows][cols] -- the codes, zero padding to a
 * multiple of 256, the BF16 scales. */
uint64_t ignis_fp8_payload_bytes(uint32_t rows, uint32_t cols);

/* GitHub #341: a BF16 weight w [rows][cols] (row-major, as a BF16_CTRL tensor is stored) to that
 * payload, on the device: per row, scale = the least BF16 >= fl32(amax / 448), where amax =
 * max |w[r][c]| (1 for an all-zero row), and codes[r][c] = E4M3(fl32(w[r][c] / scale)), rounded
 * to nearest even and saturated to +-448; the padding is zeroed. `cols` is a positive multiple of
 * 16, `rows` positive; `w` and `payload` 16-byte aligned, `payload` ignis_fp8_payload_bytes long.
 * Allocates nothing; deterministic. */
int32_t ignis_fp8_quantize_rows(const void *w, uint32_t rows, uint32_t cols, void *payload, void *stream);

/* Thread-local message from the most recent failed call. Never NULL. */
const char *ignis_fp8_linear_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* IGNIS_FP8_LINEAR_H */
