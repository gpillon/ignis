/* ignis kernel leaf: Flash-Next's and Qwen4-35B-A3B's mixture-of-experts ops -- OURS (spec
 * flash-next/02, GitHub #300, #798; ADR 0043, ADR 0044).
 *
 * Every op here is our own implementation. None is vendored, patched or translated from
 * another engine, and none carries a port claim (ADR 0010 / ADR 0043). ExLlamaV3's
 * `reconstruct` and the checkpoint's transformers modules are the oracles their tests are held
 * to (kernel/tests/fixtures/flash_next/), not sources.
 *
 * The block, per token: a router picks `top_k` of `experts` experts from the BF16 router weight;
 * each selected expert is a SwiGLU MLP hidden -> intermediate -> hidden stored as two trellis-coded
 * *expert projections* (ADR 0044, docs/formats/flash-next-layout.md §3) at its own bit width K; a
 * shared expert (FP8 row-scale, gated by a sigmoid of a BF16 hidden -> 1 projection) runs on every
 * token; the combine sums them.
 *
 * The ops are compiled once per geometry (`struct ignis_moe_geometry` below) and every entry point
 * takes the model's: a geometry no set was compiled for is refused, with the sets that exist named.
 * The sizes written in this header's comments are Flash-Next's.
 *
 * Conventions shared by every entry point:
 * - Activations are device-resident, token-major: token t's hidden vector is the `hidden`
 *   contiguous elements at `x + t * hidden` (the leaf's feature-major `[hidden, T]`).
 * - Every call enqueues on `stream` (a `cudaStream_t`, NULL for the legacy stream), allocates
 *   nothing, never synchronizes the host, and is capturable in a CUDA graph. Workspaces are
 *   sized by the `*_workspace_bytes` queries from the load's maxima, reserved at load (plan
 *   lines, ADR 0030), and initialized once by `ignis_moe_workspace_init`, which also prepares
 *   the device (`ignis_moe_prepare`).
 * - Results are deterministic: a fixed input gives the same bits run to run, whatever the
 *   number of CTAs, whichever slot an expert occupies, and whatever order the hardware
 *   completes work in. Nothing depends on the order of floating-point atomics: the routed
 *   output is accumulated in exact fixed point (below).
 * - Return 0 on success, -1 on an argument the op does not accept or a launch error; the
 *   reason is in `ignis_moe_last_error()`.
 */
#ifndef IGNIS_MOE_H
#define IGNIS_MOE_H

#include <stdint.h>

#include "ignis_fp8_linear.h"

#ifdef __cplusplus
extern "C" {
#endif

/* A model's MoE sizes. The whole set is matched against the geometries this build compiled the ops
 * for, so a mix of two models' sizes is refused as an unknown model is. A zero-initialized one is
 * none of them. */
struct ignis_moe_geometry {
  uint32_t hidden;        /* the activations' width */
  uint32_t experts;       /* experts per layer */
  uint32_t top_k;         /* experts a token selects */
  uint32_t intermediate;  /* an expert's (and the shared expert's) SwiGLU width */
};

/* The geometries the ops are compiled for (initializers). */
#define IGNIS_MOE_FLASH_NEXT {2560u, 512u, 10u, 640u}
#define IGNIS_MOE_QWEN4_35B_A3B {2048u, 256u, 8u, 512u}

/* The largest `experts` and `top_k` of them: what residency's per-expert tables are sized by. */
#define IGNIS_MOE_MAX_EXPERTS 512
#define IGNIS_MOE_MAX_TOP_K 10

/* 0 when the ops are compiled for `geometry`, else -1 with the reason. Host only: reads no device
 * state. */
int32_t ignis_moe_check_geometry(const struct ignis_moe_geometry *geometry);

/* The decode route serves 1..IGNIS_MOE_DECODE_MAX_TOKENS tokens in one launch. */
#define IGNIS_MOE_DECODE_MAX_TOKENS 8

/* Expert projections (flash-next-layout.md §3): the fused gate/up plane, (in, out) = (hidden, 2 x
 * intermediate) with output columns [0, intermediate) gate and [intermediate, 2 x intermediate) up;
 * and down, (intermediate, hidden). */
#define IGNIS_MOE_PROJ_GATE_UP 0
#define IGNIS_MOE_PROJ_DOWN 1

/* One slot-table entry: where an expert projection's record lives on the device and its expert
 * format's tag in `k2` (GitHub #846): a trellis record's bit width as k2 = 2 K (4, 5, 6 or 8), an
 * NVFP4 record's IGNIS_MOE_SLOT_NVFP4, which no trellis K has. A trellis record is
 * flash-next-layout.md §3's: the trellis tensor at offset 0, then suh (fp16, `in`), then svh (fp16,
 * `out`), each 16-byte aligned; the record itself must be 16-byte aligned.
 *
 * The table of a layer is `experts * 2` entries indexed `expert * 2 + projection`.
 * Residency (spec 03) fills it and guarantees that every projection the router selected is
 * resident before an expert op runs; the kernels never wait, copy or read host memory. An
 * entry that is selected but not resident is a programming error: a NULL `record` or a `k2`
 * outside {4, 5, 6, 8} traps the trellis kernels (the launch fails, the context is lost), it is
 * never read as weights. A table whose format the kernels do not serve never reaches them: the
 * program that owns it refuses it at load, by name (below). */
struct ignis_moe_slot {
  const void *record;
  uint32_t k2;
  uint32_t reserved;
};

/* The tag of an NVFP4 record's slot (crates/core/src/expert_format.rs, NVFP4_SLOT_TAG). */
#define IGNIS_MOE_SLOT_NVFP4 0x80u

/* The expert kernel entries a slot table runs on, chosen on the host by its records' expert format
 * (a file declares one for its routed experts, the MTP head's table its own; ignis_model.h's
 * `expert_format` and `mtp_expert_format`): IGNIS_MOE_FORMAT_TRELLIS runs ignis_moe_experts_decode
 * and _prefill below, at each slot's K; IGNIS_MOE_FORMAT_NVFP4 runs ignis_moe_nvfp4_experts_decode_mma
 * (GitHub #849) and ignis_moe_nvfp4_experts_prefill_mma (GitHub #848), held to the reference kernels
 * at the end of this header (GitHub #847). A program refuses at load a table of any format whose
 * entries this build does not have, by name, before any launch. */
#define IGNIS_MOE_FORMAT_TRELLIS 0u
#define IGNIS_MOE_FORMAT_NVFP4 1u

/* The bytes of one expert-projection record of `projection` at `k2` in `geometry`, padding included
 * (flash-next-layout.md's class table), into `*bytes`. */
int32_t ignis_moe_record_bytes(const struct ignis_moe_geometry *geometry, uint32_t projection, uint32_t k2,
                               uint64_t *bytes);

/* ---- trellis decode ------------------------------------------------------------------------
 * The inner (rotated-basis) weight of a trellis tensor, decoded to an fp16 [in][out] row-major
 * matrix, bit for bit what exllamav3's `reconstruct` produces. Not on the serving path: this is
 * the decoder every expert op runs, exposed so its test can hold it to the oracle exactly.
 * `in` and `out` are multiples of 16. */
int32_t ignis_moe_trellis_reconstruct(const void *trellis, uint32_t k2, uint32_t in, uint32_t out,
                                      void *w_f16, void *stream);

/* ---- router ----------------------------------------------------------------------------------
 * For each of `tokens` tokens of `x` (BF16), the checkpoint's router: logits = x . W^T over the
 * BF16 weight `w_router` [experts][hidden], accumulated in fp32 and rounded once to BF16 as the
 * transformers module returns them; the `top_k` largest BF16 logits, ties to the lower expert id,
 * written to `ids` [tokens][top_k] in descending order; their weights, a softmax over those
 * logits in fp32 rounded to BF16 (the module's `.to(bfloat16)`), written as fp32 to `weights`
 * [tokens][top_k]. `logits` [tokens][experts] receives the fp32 logits before rounding; it is required
 * (the op's scratch between its two launches, a plan line). Any `tokens` >= 1; `x` and
 * `w_router` 16-byte aligned. A token's results do not depend on how many tokens share the
 * call. */
int32_t ignis_moe_router(const struct ignis_moe_geometry *geometry, const void *x, uint32_t tokens,
                         const void *w_router, int32_t *ids, float *weights, float *logits, void *stream);

/* The router's first launch alone (GitHub #306): `logits` as ignis_moe_router writes them, for a
 * caller that ranks them itself (residency's lookahead) or selects from them in a later launch
 * (ignis_residency_step_demand_routed, the same selection bit for bit). */
int32_t ignis_moe_router_logits(const struct ignis_moe_geometry *geometry, const void *x, uint32_t tokens,
                                const void *w_router, float *logits, void *stream);

/* GitHub #930: the router of a prompt chunk (the program's prefill call and its lookahead), with
 * ignis_moe_router's outputs and contract except the logits' last bits: they are the product on the
 * tensor cores, BF16 x BF16 in mma.m16n8k16 accumulated in fp32, each logit one accumulator over its
 * k16 slices in ascending order, so a token's results still do not depend on how many tokens share
 * the call, at any width, but they are not ignis_moe_router's (whose fp32 chain is their oracle).
 * The selection from them is ignis_moe_router's, bit for bit. The decode and verify rounds keep
 * ignis_moe_router. The measurement switch IGNIS_ROUTER_MMA, read at ignis_moe_prepare: unset or
 * `1`, this route on a device of compute capability 12.0 or more, where the fp32 accumulator runs at
 * full rate (an RTX 30 or RTX 40 card runs ignis_moe_router's whatever it says: the full-rate rule,
 * mk/full-rate-kernels.txt); `0`, ignis_moe_router's, bit for bit; any other value fails the
 * prepare, naming the variable. */
int32_t ignis_moe_router_prefill(const struct ignis_moe_geometry *geometry, const void *x, uint32_t tokens,
                                 const void *w_router, int32_t *ids, float *weights, float *logits, void *stream);

/* ignis_moe_router_prefill's first launch alone: its `logits`, as ignis_moe_router_logits is
 * ignis_moe_router's (the prompt's lookahead, which the prefetch ranks). */
int32_t ignis_moe_router_logits_prefill(const struct ignis_moe_geometry *geometry, const void *x, uint32_t tokens,
                                        const void *w_router, float *logits, void *stream);

/* ---- preparation -----------------------------------------------------------------------------
 * Prepares the current device for every op in this header (and the FP8 linear's): kernel
 * attributes and launch geometry. Call once per device at load, outside any stream capture.
 * The ops never configure themselves lazily -- on a device that was not prepared they refuse to
 * run -- so a first call inside a CUDA graph capture behaves like any other. Thread-safe; a
 * failure is not remembered, the next call retries. */
int32_t ignis_moe_prepare(const struct ignis_moe_geometry *geometry);

/* ---- workspace -------------------------------------------------------------------------------
 * One MoE workspace serves both routes: its decode regions are sized for `decode_tokens` (the
 * load's lane count, 1..IGNIS_MOE_DECODE_MAX_TOKENS) and its prefill regions for
 * `prefill_tokens` (the load's maximum prefill chunk). The ops take the same description they
 * were sized with.
 *
 * `decode_route` picks the decode kernel of the model instance that owns the workspace -- one
 * contract, held to the same fp64 bounds -- and is chosen with it, at load:
 *   IGNIS_MOE_DECODE_TICKETS   (0) one persistent launch of work items taken by ticket: up to 4
 *                                  tokens, one CTA per SM whose producer warps stream each item's
 *                                  weights into shared memory ahead of its compute warps
 *                                  (GitHub #306); past 4 tokens, or on a device the staged kernel
 *                                  does not fit, the register kernel below;
 *   IGNIS_MOE_DECODE_CLUSTERS  (1) one thread-block cluster per selected expert, its reductions
 *                                  in distributed shared memory (needs no workspace regions);
 *   IGNIS_MOE_DECODE_REGISTERS (2) the tickets route before #306, at every width: work units that
 *                                  hold their weights in registers, two CTAs per SM;
 *   IGNIS_MOE_DECODE_SELECTED  (3) REGISTERS' work units, each expert's on the tokens that selected
 *                                  it only, so its rotations, sums and SwiGLU skip the other rows
 *                                  (GitHub #824): REGISTERS' bits; below 3 tokens it is REGISTERS.
 * The routes differ only in where partial sums are rounded (fp32 inside a work item, exact fixed
 * point across items), within the same fp64 bounds; SELECTED computes REGISTERS' bits. A captured
 * graph keeps the kernel it was captured with. Flash-Next and Qwen4-35B-A3B load SELECTED (GitHub
 * #824; before it REGISTERS, the staged kernel having measured within noise served, GitHub #306 step
 * 8); IGNIS_FN_MOE_STAGED=1 at load selects TICKETS. */
#define IGNIS_MOE_DECODE_TICKETS 0
#define IGNIS_MOE_DECODE_CLUSTERS 1
#define IGNIS_MOE_DECODE_REGISTERS 2
#define IGNIS_MOE_DECODE_SELECTED 3
/* `prefill_route` picks the prefill kernels the same way (GitHub #825); both group the tokens by
 * expert and run work items of up to 64 rows of one expert:
 *   IGNIS_MOE_PREFILL_F16  (0) fp16 operands, each row scaled by a power of two, on the f16 MMA
 *                              with an fp32 accumulator: on Qwen4-35B-A3B the prepared route
 *                              (GitHub #837), on Flash-Next the column route;
 *   IGNIS_MOE_PREFILL_W8A8 (1) the integer MMA (s8 x u8 -> s32), the form a GeForce card runs at
 *                              full rate (ADR 0080): each weight's codebook value c (1024 + s) + b
 *                              taken as 4c round(s / 4) + d, the rotated inputs in int8 with one
 *                              scale per row and 128 inputs, a CTA an item's rows x 256 columns
 *                              that decodes each weight tile once. Its own bits, held to its own
 *                              fp64 bound.
 *   IGNIS_MOE_PREFILL_W8A8_SPLIT (2) W8A8's bits, each CTA's warps split (GitHub #959): producer
 *                              warps decode the weight tiles into shared memory while consumer
 *                              warps run the MMAs. Qwen4-35B-A3B's set alone (its prepared input);
 *                              a Flash-Next workspace naming it is refused.
 * On both a row's result depends on that row only, so where a prompt is cut into calls moves no
 * bit. Qwen4-35B-A3B's trellis experts load W8A8 (GitHub #940), Flash-Next F16 (its bits, until it
 * has passed its own quality checks again); the MTP head's own expert layer takes F16 on both.
 * The column entry, ignis_moe_experts_prefill_columns, is F16 whatever the workspace names. */
#define IGNIS_MOE_PREFILL_F16 0
#define IGNIS_MOE_PREFILL_W8A8 1
#define IGNIS_MOE_PREFILL_W8A8_SPLIT 2
struct ignis_moe_workspace {
  void *base;
  uint32_t decode_tokens;
  uint32_t prefill_tokens;
  uint32_t decode_route;
  struct ignis_moe_geometry geometry;  /* the model's; the ops run its set */
  uint32_t prefill_route;
};

/* The bytes `base` must hold (the routed accumulator `acc` is separate, see below); 0 for a
 * geometry the ops are not compiled for. */
uint64_t ignis_moe_workspace_bytes(const struct ignis_moe_geometry *geometry, uint32_t decode_tokens,
                                   uint32_t prefill_tokens);

/* Makes a fresh workspace ready (and zeroes `acc`, int64 [max(decode, prefill)][2560]); enqueued
 * on `stream`, and prepares the device (ignis_moe_prepare). Call once at load. Every op leaves
 * the workspace ready for its next call. */
int32_t ignis_moe_workspace_init(const struct ignis_moe_workspace *workspace, int64_t *acc,
                                 void *stream);

/* Every device buffer one MoE block needs, as the plan lines the load reserves (ADR 0030); the
 * expert weights themselves are residency's (spec 03). `max` below is max(decode, prefill). */
struct ignis_moe_plan {
  uint64_t workspace;  /* ignis_moe_workspace_bytes(decode_tokens, prefill_tokens) */
  uint64_t acc;        /* the routed accumulator, int64 [max][2560] */
  uint64_t router;     /* ids int32 [max][10], weights fp32 [max][10], logits fp32 [max][512] */
  uint64_t shared;     /* the shared expert's h BF16 [max][640] and output fp32 [max][2560] */
  uint64_t total;      /* the four lines, each rounded up to 256 bytes */
};
int32_t ignis_moe_plan_bytes(const struct ignis_moe_geometry *geometry, uint32_t decode_tokens,
                             uint32_t prefill_tokens, struct ignis_moe_plan *plan);

/* ---- routed experts ------------------------------------------------------------------------
 * The ten selected experts of every token, weighted by their routing weights and summed into
 * `acc`, an int64 [tokens][2560] fixed-point accumulator with 32 fractional bits: the value of
 * an element is acc * 2^-32. Each expert's contribution is converted exactly (rounded only
 * below 2^-32) and added with integer atomics, so the sum is independent of the order the
 * contributions arrive in.
 *
 * `acc` is state the caller owns: the ops ADD into it. It must be zero on entry --
 * `ignis_moe_workspace_init` zeroes it and `ignis_moe_combine` re-zeroes the rows it reads -- and
 * an expert op called twice without a combine between leaves exactly the sum of both calls. A
 * contribution that is not finite, or too large for the format (|value| >= 2^31), traps the
 * kernel rather than turning into a finite wrong number.
 *
 * `ids`/`weights` are the router's outputs; an id outside [0, 512) traps. `slots` is the layer's
 * slot table.
 *
 * Decode route: 1..workspace->decode_tokens tokens in ONE launch for all experts and all four K:
 * gate/up, SwiGLU, down and the weighted accumulation. On IGNIS_MOE_DECODE_TICKETS at up to 4
 * tokens `x` must be 16-byte aligned (the staged kernel copies it 16 bytes at a time; an
 * unaligned `x` is refused). Prefill route: 1..prefill_tokens tokens;
 * they are grouped by expert on the device and each projection family runs as one launch over
 * all experts (on Qwen4-35B-A3B after one that prepares every row's operand once, GitHub #837). */
int32_t ignis_moe_experts_decode(const void *x, uint32_t tokens, const int32_t *ids,
                                 const float *weights, const struct ignis_moe_slot *slots,
                                 const struct ignis_moe_workspace *workspace, int64_t *acc,
                                 void *stream);
int32_t ignis_moe_experts_prefill(const void *x, uint32_t tokens, const int32_t *ids,
                                  const float *weights, const struct ignis_moe_slot *slots,
                                  const struct ignis_moe_workspace *workspace, int64_t *acc,
                                  void *stream);

/* The CTAs per expert cluster the current device runs IGNIS_MOE_DECODE_CLUSTERS with (16, or the
 * portable 8), set by ignis_moe_prepare; 0 if it was not prepared or runs no such cluster (that
 * route then refuses to run). */
int32_t ignis_moe_decode_cluster_size(const struct ignis_moe_geometry *geometry);

/* GitHub #986: Qwen4-35B-A3B's trellis experts for a verify call of 1..IGNIS_MOE_VERIFY_MAX_TOKENS
 * rows, two launches whatever its rows: one lists the selected experts, each with up to eight of the
 * rows that selected it, and one multiplies those items on the decode route's units, so an expert is
 * read once for every eight of its own rows. A row's bits are IGNIS_MOE_DECODE_SELECTED's. The arguments
 * are ignis_moe_experts_decode's (the decode_route is not read) and the workspace's geometry must be
 * IGNIS_MOE_QWEN4_35B_A3B; `tokens` is held to the square of decode_tokens, the rows whose sums its
 * decode regions hold. The list is in the workspace's prefill regions, so no prompt chunk may run beside
 * the call, and a workspace whose regions do not hold it is refused. ignis_moe_verify_launches counts
 * the calls launched since the process started: how a test tells which route a caller ran. */
#define IGNIS_MOE_VERIFY_MAX_TOKENS 64
int32_t ignis_moe_experts_verify(const void *x, uint32_t tokens, const int32_t *ids, const float *weights,
                                 const struct ignis_moe_slot *slots, const struct ignis_moe_workspace *workspace,
                                 int64_t *acc, void *stream);
uint64_t ignis_moe_verify_launches(void);

/* The CTAs of the staged decode kernel's grid on the current device, set by ignis_moe_prepare; 0 if
 * it was not prepared or runs the register kernel at every width instead: a device the staged kernel
 * does not fit, a build with no image of it (the sm_120a set alone holds one) or, GitHub #862, a
 * prepare under IGNIS_SM120A_ROUTES=0. */
int32_t ignis_moe_decode_staged_grid(const struct ignis_moe_geometry *geometry);

/* ---- routed experts in NVFP4: decode and verify rows (GitHub #849, spec #842) ------------------
 * The served decode and verify kernel of the reference ignis_moe_nvfp4_experts_decode (GitHub #847,
 * at the end of this header, which defines its arithmetic) and held to it by test_moe_nvfp4_decode.
 * Qwen4-35B-A3B's routed experts as NVFP4 records (docs/formats/flash-next-layout.md §15.1: a
 * projection's matrix [out rows][in columns], gate/up's [2 x intermediate][hidden] gate's rows
 * first and down's [hidden][intermediate]; the E2M1 codes row-major, the swizzled E4M3FN block
 * scales at the next multiple of 256, then the FP32 weight divisor and, 4 bytes after it, the FP32
 * weight scale) for 1..workspace->decode_tokens rows, in ONE launch for every selected expert, on the
 * tensor cores. A16: a weight is e2m1 x e4m3 x s_w, s_w the record's weight scale (never its
 * divisor); the activations are x as given (BF16) and h = bf16(silu(gate) x up); a row's product is a
 * sum of its columns in FP32 in one fixed order, scaled once by s_w; each expert's output, times its
 * routing weight, goes into `acc` as the trellis routes' does (fixed point, order-free).
 *
 * A row's result is the same bits whatever the call's other rows, from 1 to decode_tokens of them,
 * and at any position among them (ADR 0056's near-tie rule needs it of the verify rows). Every slot
 * a row selects must hold an NVFP4 record (tag IGNIS_MOE_SLOT_NVFP4): another tag or a NULL record
 * traps. The arguments are ignis_moe_experts_decode's; the workspace's geometry must be
 * IGNIS_MOE_QWEN4_35B_A3B and x 16-byte aligned. GitHub #981: the launch is a programmatic dependent of
 * the launch before it on `stream` (the router's selection): it reads x before that one is done, and
 * ids, weights and the slot table after. So x must be complete before the launch just before this call
 * starts, or be written by one that does not let its dependents start early (no
 * griddepcontrol.launch_dependents); ignis_moe_router's launches keep that for an x written by the
 * launch before them. It uses the workspace's decode regions, holding no
 * state between calls (the decode_route is not read), so the MTP head's trellis experts share it.
 * Built for the sm_120a set alone: on another device it refuses, by name. */
int32_t ignis_moe_nvfp4_experts_decode_mma(const void *x, uint32_t tokens, const int32_t *ids, const float *weights,
                                           const struct ignis_moe_slot *slots,
                                           const struct ignis_moe_workspace *workspace, int64_t *acc, void *stream);

/* GitHub #983: the same experts for a verify call of 1..IGNIS_MOE_NVFP4_VERIFY_MAX_TOKENS rows, two
 * launches whatever its rows: one lists the selected experts, each with up to eight of the rows that
 * selected it, and one multiplies those items, so an expert is read once for every eight of its own rows
 * and multiplies no row that did not select it. A row's bits are ignis_moe_nvfp4_experts_decode_mma's.
 * Its arguments are that op's, except that x may be written by any launch before this call, and its
 * refusals; `tokens` is not held to decode_tokens. The list is in the workspace's prefill regions, so no
 * prompt chunk may run beside the call, and those regions must hold it: from 128 prefill tokens on they
 * do, and a smaller workspace that does not is refused. */
#define IGNIS_MOE_NVFP4_VERIFY_MAX_TOKENS 64
int32_t ignis_moe_nvfp4_experts_verify_mma(const void *x, uint32_t tokens, const int32_t *ids, const float *weights,
                                           const struct ignis_moe_slot *slots,
                                           const struct ignis_moe_workspace *workspace, int64_t *acc, void *stream);

/* ---- shared expert and combine ---------------------------------------------------------------
 * The shared expert's SwiGLU on the FP8 row-scale linear (ignis_fp8_linear.h; gate_proj and
 * up_proj [640][2560], down_proj [2560][640]) into `shared` (fp32 [tokens][2560]); `h` is BF16
 * [tokens][640] scratch from the plan. */
int32_t ignis_moe_shared_expert(const struct ignis_moe_geometry *geometry, const void *gate, const void *up,
                                const void *down, const void *x, uint32_t tokens, void *h, float *shared,
                                void *stream);

/* out[t] = acc[t] * 2^-32 + sigmoid(x_t . w_gate) * shared[t], fp32, rounded once to BF16, at the
 * `hidden` of one of the geometries; `w_gate` is the BF16 shared_expert_gate [2560]. Zeroes `acc`
 * [tokens][2560] behind it. */
int32_t ignis_moe_combine(uint32_t hidden, int64_t *acc, const float *shared, const void *x,
                          const void *w_gate, uint32_t tokens, void *out, void *stream);

/* ---- routed experts in NVFP4 (GitHub #847, spec #842): the reference kernels ------------------
 * Qwen4-35B-A3B's routed experts as NVFP4 records (docs/formats/flash-next-layout.md §15.1, layout
 * blockscale-k16-m128x4-expert-v1). A projection is a matrix [out rows][in columns]: gate/up's
 * [2 x intermediate][hidden], gate's rows first, and down's [hidden][intermediate]. Its record
 * holds the E2M1 codes row-major at offset 0, two a byte, the even column in the low nibble; at
 * the next multiple of 256 the E4M3FN block scales, one per 16 columns of a row, swizzled in
 * 512-byte tiles of 128 rows by 4 groups; then the FP32 weight divisor and, 4 bytes after it, the
 * FP32 weight scale it was made from; zeros to a multiple of 256. Its slot's tag is
 * IGNIS_MOE_SLOT_NVFP4: a selected slot with another tag, or a NULL record, traps.
 *
 * The arithmetic, one definition for these kernels and for the faster ones held to them. A
 * weight's element is e2m1 x e4m3 x s_w, s_w the record's weight scale (the divisor is not read:
 * about one scale in seven is the reciprocal of no binary32). An activation that is quantized goes
 * to FP4 in blocks of 16 by a scale s, in FP32, each operation rounded to nearest. GitHub #939: s is
 * the row's own, g = max |v| / 2688 over the row (one division: E2M1's largest 6 times E4M3's
 * largest 448), a row whose g is not a positive finite float (every value 0, or a quotient that
 * underflows) taking g = 1, so that its codes are 0; or, where the call names them, the layer's
 * static activation scale (struct ignis_moe_nvfp4_scales), as the checkpoint's tool quantizes it:
 *   b    = e4m3((max |v| / 6) / s), saturated to 448; a block whose b is 0 has every code 0;
 *   code = e2m1(v / (b x s)), saturated to +-6;
 * its element is then e2m1 x b. A row's product sums its columns in a fixed order, in FP32, and is
 * scaled once, by s_w x s (FP32), or by s_w where the activation is not quantized; each expert's
 * output, times its routing weight, goes into `acc` as the trellis routes' does (fixed point,
 * order-free). By its own scale a row's codes depend on that row alone, never on where a prompt is
 * cut or on the rows beside it.
 *   prompt rows (ignis_moe_nvfp4_experts_prefill), W4A4: x quantized by its token's own scale (a
 *       row of `hidden`) or the layer's gate/up scale, and each assignment's h = bf16(silu(gate) x
 *       up) by its own (a row of `intermediate`) or the layer's down scale;
 *   decode and verify rows (ignis_moe_nvfp4_experts_decode), A16: x as given (BF16), and
 *       h = bf16(silu(gate) x up). A row's result is the same bits whatever the call's other rows,
 *       from 1 to decode_tokens of them, and at any position among them.
 * These are the reference kernels: simple, slow, the oracle of the fast ones. They run on the CUDA
 * cores, are compiled for the Qwen4-35B-A3B geometry and the sm_120a set only (a call with another
 * geometry is refused by name), and take the MoE workspace the trellis routes take, inside the
 * regions it already has for that geometry and holding no state between calls, so the MTP head's
 * trellis experts share it. */

/* A layer's static activation scales (the checkpoint's `input_scale`, FP32), its experts' all:
 * gate/up's (gate's and up's are one value) and down's. */
struct ignis_moe_nvfp4_scales {
  float gate_up;
  float down;
};

/* The bytes of one NVFP4 record of `projection` in `geometry`, padding included, into `*bytes`. */
int32_t ignis_moe_nvfp4_record_bytes(const struct ignis_moe_geometry *geometry, uint32_t projection,
                                     uint64_t *bytes);

/* The activation quantizer above, alone: `rows` BF16 rows of `width` (a multiple of 16) by `scale`,
 * or with a `scale` of 0 each row by its own (GitHub #939), into their E2M1 codes [rows][width / 2]
 * and their E4M3 block scales [rows][width / 16], each row-major. Not on the serving path: the
 * quantizer the prompt kernel runs, exposed so that its test can hold it to the definition bit for
 * bit. */
int32_t ignis_moe_nvfp4_quantize(const void *x, uint32_t rows, uint32_t width, float scale, uint8_t *codes,
                                 uint8_t *block_scales, void *stream);

/* The routed experts of 1..workspace->decode_tokens rows, A16, into `acc`; the arguments are
 * ignis_moe_experts_decode's. */
int32_t ignis_moe_nvfp4_experts_decode(const void *x, uint32_t tokens, const int32_t *ids, const float *weights,
                                       const struct ignis_moe_slot *slots,
                                       const struct ignis_moe_workspace *workspace, int64_t *acc, void *stream);

/* The routed experts of 1..workspace->prefill_tokens prompt rows, W4A4, into `acc`, with the
 * layer's activation `scales` (host memory, read at the call: a captured graph keeps them), or with
 * NULL each row quantized by its own scale (GitHub #939); the other arguments are
 * ignis_moe_experts_prefill's. */
int32_t ignis_moe_nvfp4_experts_prefill(const void *x, uint32_t tokens, const int32_t *ids, const float *weights,
                                        const struct ignis_moe_slot *slots,
                                        const struct ignis_moe_nvfp4_scales *scales,
                                        const struct ignis_moe_workspace *workspace, int64_t *acc, void *stream);

/* ---- routed experts in NVFP4: a prompt chunk on the FP4 tensor cores (GitHub #848, spec #842) ---
 * ignis_moe_nvfp4_experts_prefill's prompt rows, the arithmetic above, on mma.m16n8k64 with the
 * block scales: x quantized once per token, each record read through the slot table with cp.async
 * copies. A row's product sums its columns in the tensor cores' order, FP32, not one after another,
 * so it is the reference's within that sum's rounding and the BF16 and FP4 roundings it moves, not
 * bit for bit. `x` 16-byte aligned; the workspace is the reference's, the x and h codes in its
 * prepared operand's region. The arguments are ignis_moe_nvfp4_experts_prefill's, but `scales`
 * must be named: each row's own scale (NULL) runs on the reference kernels alone in this build. The
 * program runs a prompt chunk's NVFP4 routed experts on this one. */
int32_t ignis_moe_nvfp4_experts_prefill_mma(const void *x, uint32_t tokens, const int32_t *ids, const float *weights,
                                            const struct ignis_moe_slot *slots,
                                            const struct ignis_moe_nvfp4_scales *scales,
                                            const struct ignis_moe_workspace *workspace, int64_t *acc, void *stream);

/* Blocks the host until `stream` (NULL: the legacy default stream) has finished its work; for
 * tests and tools that drive the ops directly. */
int32_t ignis_moe_stream_sync(void *stream);

/* Thread-local message from the most recent failed call. Never NULL. */
const char *ignis_moe_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* IGNIS_MOE_H */
