/* ignis kernel leaf: model-load flat C ABI (ADR 0009, GitHub #53).
 *
 * Rust materializes the artifact's text-scope tensors onto its device arena
 * (crates/artifact) and hands the leaf one flat descriptor per bound
 * tensor -- name, qtype, storage layout, device-plane pointers,
 * logical/padded shapes, scale geometry, and the weight/input divisors,
 * mirroring the reference weight descriptor (kernel/vendor/src/core/
 * weight.h `ninfer::Weight`) -- plus one topology descriptor (layer kinds,
 * widths, heads, rotary, vocab, eps). No host activation pointer crosses
 * this boundary; the descriptors only carry device pointers into the
 * artifact's arena (ADR 0009).
 *
 * `ignis_model_load` builds the leaf's per-layer weight structures by
 * matching each bound tensor's name against the topology-derived per-layer
 * schema, and rejects (returns nonzero, sets the last-error message) a
 * missing, extra, or mis-shaped bound tensor -- a load is all-or-nothing,
 * never partial.
 *
 * Rust bindings: crates/core/src/model_load.rs (keep 1:1).
 */
#ifndef IGNIS_MODEL_H
#define IGNIS_MODEL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Mirrors ninfer::QType (kernel/vendor/src/core/tensor.h) numeric values.
 *
 * GitHub #339 (spec 27b-16gb/05a): the trellis codes, one per K of the 27B's
 * 16 GB artifact (`TRELLIS_MUL1_K*`, ignis_trellis_linear.h), extend past the
 * vendored enum and are the leaf's own: a trellis tensor binds into an
 * `ignis_trellis_weight`, never into a `ninfer::Weight`, so no code here ever
 * casts one to ninfer::QType. Its `qhigh` and `scales` are the record's `suh`
 * and `svh`.
 *
 * GitHub #881: `F6B16_ROW_BF16S` is an FP8_E4M3FN_ROW_BF16S payload whose codes the load rewrote in
 * place to their six-bit form (ignis_f6_linear.h, ignis_f6_rewrite), its layout ROW_SCALE and its
 * scales where they were; Flash-Next's program binds it as a linear (Qwen4-35B-A3B's dense
 * matrices under the load's six-bit option). The leaf's own, past the vendored enum. */
enum ignis_qtype {
  IGNIS_QTYPE_Q4G64_F16S = 0,
  IGNIS_QTYPE_Q5G64_F16S = 1,
  IGNIS_QTYPE_Q6G64_F16S = 2,
  IGNIS_QTYPE_W8G32_F16S = 3,
  IGNIS_QTYPE_BF16_CTRL = 4,
  IGNIS_QTYPE_FP32_CTRL = 5,
  IGNIS_QTYPE_I32_CTRL = 6,
  IGNIS_QTYPE_NVFP4 = 7,
  IGNIS_QTYPE_FP8_E4M3FN_ROW_BF16S = 8,
  IGNIS_QTYPE_TRELLIS_MUL1_K2 = 64,
  IGNIS_QTYPE_TRELLIS_MUL1_K2P5 = 65,
  IGNIS_QTYPE_TRELLIS_MUL1_K3 = 66,
  IGNIS_QTYPE_TRELLIS_MUL1_K4 = 67,
  IGNIS_QTYPE_TRELLIS_MUL1_K5 = 68,
  IGNIS_QTYPE_TRELLIS_MUL1_K6 = 69,
  IGNIS_QTYPE_F6B16_ROW_BF16S = 80,
};

/* Mirrors ninfer::QuantLayout (kernel/vendor/src/core/tensor.h), and (GitHub
 * #339) the leaf's own `trellis-tile16-v1` past it. */
enum ignis_quant_layout {
  IGNIS_LAYOUT_ROW_SPLIT = 0,
  IGNIS_LAYOUT_CONTIGUOUS = 1,
  IGNIS_LAYOUT_BLOCKSCALE_K16_M128X4 = 2,
  IGNIS_LAYOUT_ROW_SCALE = 3,
  IGNIS_LAYOUT_TRELLIS_TILE16 = 64,
};

/* The kind of attention a decoder layer uses (mirrors
 * crates/core/src/compute.rs `LayerKind`). */
enum ignis_layer_kind {
  IGNIS_LAYER_GDN = 0,
  IGNIS_LAYER_GQA = 1,
};

/* One bound tensor crossing the ABI: the artifact directory name (e.g.
 * "text/layers/3/attention/output") plus the reference weight descriptor's
 * device-plane geometry. Device pointers point into the artifact crate's
 * device arena (ADR 0002/0009); a plane that does not apply to this
 * tensor's layout is NULL. */
struct ignis_bound_tensor {
  const char *name; /* NUL-terminated; not owned, valid for the load call */
  int32_t qtype;     /* enum ignis_qtype */
  int32_t layout;    /* enum ignis_quant_layout */
  const void *qdata;   /* the low/code plane (every layout) */
  const void *qhigh;   /* row-split high plane, or NULL */
  const void *scales;  /* scale plane (row-split/blockscale/row-scale), or NULL */
  uint64_t bytes;      /* the layout's exact encoded payload length */
  int32_t shape[4];
  int32_t padded_shape[4];
  uint32_t ndim;
  /* The blockscale layout's trailing FP32 weight divisor, read host-side
   * from the container (not a device pointer: the reference applies it to
   * the group scales as `coeff = e4m3_scale * 1/divisor`, a per-tensor
   * scalar). 0 for a non-blockscale tensor. */
  float weight_scale_divisor;
  /* The paired `*_input_scale_divisor` object's value (the W4A4 activation
   * quant path, G2 -- unread/0 until then). */
  float input_scale_divisor;
};

/* The model a topology describes (ADR 0043: two models, one loaded at a
 * time; mirrors crates/core/src/compute.rs `ModelFamily`). */
enum ignis_model_family {
  IGNIS_MODEL_FAMILY_QWEN38_27B = 0,
  /* Qwen3.8-Flash-Next (spec flash-next/04, GitHub #302). Its program is
   * not built yet: a load of it is refused by name. */
  IGNIS_MODEL_FAMILY_FLASH_NEXT = 1,
};

/* Flash-Next's blocks (GitHub #302), each all zero in a topology without
 * it -- the 27B has none of them. Mirrors crates/core/src/compute.rs. */

/* The MoE block of every layer: `experts_per_token` of `num_experts` routed
 * SwiGLU experts of `expert_intermediate`, and a shared expert. */
struct ignis_moe_topology {
  uint64_t num_experts;
  uint64_t experts_per_token;
  uint64_t expert_intermediate;
  uint64_t shared_expert_intermediate;
};

/* The hyper-connections: `streams` residual streams of `hidden` per token,
 * mixed through a rank-`rank` gate. */
struct ignis_hyper_topology {
  uint64_t streams;
  uint64_t rank;
};

/* The QSA indexer of every attention layer: `heads` query heads of
 * `head_dim` over `kv_heads` compressed key heads, one key per
 * `compress_ratio` tokens, `budget / compress_ratio` blocks selected. */
struct ignis_indexer_topology {
  uint64_t heads;
  uint64_t head_dim;
  uint64_t kv_heads;
  uint64_t compress_ratio;
  uint64_t budget;
};

/* The device side of the n-gram embedding (its hashing is the host's): 2- to
 * `ngram_size`-grams of `heads_per_ngram` heads, concatenated to
 * `embed_dim`, a causal conv of `conv_kernel` at dilation `ngram_size`,
 * added to decoder layer `layer`'s input. */
struct ignis_ngram_topology {
  uint64_t ngram_size;
  uint64_t heads_per_ngram;
  uint64_t embed_dim;
  uint64_t conv_kernel;
  uint64_t layer;
};

/* The text topology: layer kinds, head/rotary geometry, GDN state widths,
 * vocab, and the RMSNorm epsilon (ADR 0009 -- one source for the leaf's
 * per-layer op sequence and sequence-state geometry, not guesses), and the
 * blocks of the model `family` names.
 *
 * Rust binding: crates/core/src/compute.rs `IgnisTopology` (keep 1:1). The
 * struct has no `size` field, so both sides pin its layout (the asserts
 * below, and the Rust test beside the binding). */
struct ignis_topology {
  uint32_t num_layers;
  const int32_t *layer_kinds; /* enum ignis_layer_kind[num_layers] */
  uint64_t hidden;
  uint64_t vocab;
  uint64_t num_q_heads;
  uint64_t num_kv_heads;
  uint64_t head_dim;
  uint64_t rotary_dim;
  double rope_theta;
  uint64_t gdn_state_rows;
  uint64_t gdn_state_cols;
  /* The GDN layers: exactly the layer_kinds entries that are
   * IGNIS_LAYER_GDN. Not the GDN value-head count (`gdn_value_heads`). */
  uint64_t gdn_num_layers;
  uint64_t gdn_q_width;
  uint64_t gdn_z_width;
  uint64_t gdn_ab_width;
  uint64_t ffn_intermediate;
  float rms_norm_eps;
  int32_t family; /* enum ignis_model_family */
  /* The GDN value heads (GitHub #302): the length of a GDN layer's
   * `gdn/a_log` and `gdn/dt_bias`, and the recurrence's head count. 48 on
   * the 27B, as its GDN layers are; 48 on Flash-Next, whose GDN layers are
   * 36. */
  uint64_t gdn_value_heads;
  /* One GDN value (and key) head's width: gdn_state_rows is
   * gdn_value_heads x gdn_head_dim, and the gated norm is this wide. The
   * recurrence runs 128; a load with GDN layers refuses another. */
  uint64_t gdn_head_dim;
  /* The GDN causal conv's kernel width (`linear_conv_kernel_dim`); the conv
   * runs 4, and a load with GDN layers refuses another. */
  uint64_t gdn_conv_kernel;
  struct ignis_moe_topology moe;
  struct ignis_hyper_topology hyper;
  struct ignis_indexer_topology indexer;
  struct ignis_ngram_topology ngram;
  /* The positions the model is trained over (`max_position_embeddings`): the
   * denominator of Flash-Next's YaRN ramp (ADR 0059). The 27B's program has
   * its own constant and does not read it. */
  uint64_t trained_positions;
};

#ifdef __cplusplus
static_assert(sizeof(struct ignis_topology) == 296,
              "ignis_topology drifted from crates/core/src/compute.rs IgnisTopology");
static_assert(offsetof(struct ignis_topology, rms_norm_eps) == 128 &&
                  offsetof(struct ignis_topology, family) == 132 &&
                  offsetof(struct ignis_topology, gdn_value_heads) == 136 &&
                  offsetof(struct ignis_topology, gdn_head_dim) == 144 &&
                  offsetof(struct ignis_topology, gdn_conv_kernel) == 152 &&
                  offsetof(struct ignis_topology, moe) == 160 &&
                  offsetof(struct ignis_topology, hyper) == 192 &&
                  offsetof(struct ignis_topology, indexer) == 208 &&
                  offsetof(struct ignis_topology, ngram) == 248 &&
                  offsetof(struct ignis_topology, trained_positions) == 288,
              "ignis_topology's field offsets drifted from crates/core/src/compute.rs IgnisTopology");
#endif

/* Opaque loaded-model handle. Never dereferenced across the boundary. */
struct ignis_model;

/* A Flash-Next load's expert residency (ignis_residency.h), created and
 * filled by the caller before the load. */
struct ignis_residency;
/* One expert projection's slot (ignis_moe.h). */
struct ignis_moe_slot;

/* The speculative backend a load selects (P5-02, GitHub #150, spec 05).
 * Speculation is engine residency, fixed for the life of the load. */
enum ignis_speculative_backend {
  IGNIS_SPECULATIVE_NONE = 0,
  /* The 5-layer sliding-window DFlash2 drafter: binds the 66 `dflash2/*`
   * objects; a sequence pool built with it carries the drafter's window per
   * slot (ignis_seq_pool_spec::speculative_backend). */
  IGNIS_SPECULATIVE_DFLASH2 = 1,
  /* The verify substrate alone (P5-04, GitHub #153): the verify round, its
   * ReplaySSM records and its graphs at the load's window, with no drafter
   * bound and no window pool. The drafts come through
   * `ignis_decode_options::drafts` -- the internal seam a test's fake
   * drafter fills, and what proves accept, rollback and fold before the real
   * drafter is wired in (P5-05). Not an operator-facing backend. */
  IGNIS_SPECULATIVE_VERIFY_ONLY = 2,
  /* The checkpoint's own MTP layer. GitHub #307 (spec flash-next/07):
   * Qwen3.8-Flash-Next's draft head, from its companion container, its only
   * drafter (a Flash-Next load refuses DFLASH2, and takes VERIFY_ONLY too,
   * with its drafts per call). GitHub #620 (spec #618): on the 27B its second
   * drafter, the 12 `mtp/` objects of its own container -- a sequence pool
   * built with it stores the head's attention state as one more attention
   * layer and carries a continuation hidden per slot
   * (ignis_seq_pool_spec::speculative_backend). Text only, under the fixed
   * draft: a 27B load refuses it with vision or the sampled draft. Its
   * prefills, plain rounds and verify rounds keep the head's state, and in a
   * verify round the head's chain proposes every lane's drafts (GitHub
   * #621). */
  IGNIS_SPECULATIVE_MTP = 3,
};

/* The widest draft window a load accepts, per drafter (GitHub #685): each
 * backend is refused past its own. DFlash2's is held inside the domains of
 * the vendored ops its verify round and its drafter call run
 * (kernel/src/draft_window.h), so a cap past them does not build. */
#define IGNIS_DFLASH2_MAX_DRAFT_TOKENS 15
#define IGNIS_MTP_MAX_DRAFT_TOKENS 7
#define IGNIS_VERIFY_ONLY_MAX_DRAFT_TOKENS 7

/* GitHub #687 (spec #684): a DFlash2 load past IGNIS_BASE_SHAPE_DRAFT_TOKENS
 * drafts holds two round shapes on one set of buffers. Its base shape drafts
 * that many tokens a lane (8 columns) at every lane count, the one shape of a
 * load at that window or fewer; its extended shape drafts the load's window
 * (the window + 1 columns a lane) at no more than
 * IGNIS_EXTENDED_SHAPE_MAX_LANES lanes, so that neither shape's round passes
 * the 64 columns of 8 lanes of 8. */
#define IGNIS_BASE_SHAPE_DRAFT_TOKENS 7
#define IGNIS_EXTENDED_SHAPE_MAX_LANES 4

/* GitHub #690 (spec #684): the shape policy of such a load, how its lanes'
 * asks of the shape rule become a verify round's shape (kernel/src/round_shape.h
 * `runs_extended`). A round of 5..8 lanes is at the base shape under the first
 * two; GitHub #715: a round of 8 under all three. */
enum ignis_shape_policy {
  /* At one lane, the lane's ask. At 2..IGNIS_EXTENDED_SHAPE_MAX_LANES lanes,
   * extended when the drafts the asking lanes are expected to take past
   * IGNIS_BASE_SHAPE_DRAFT_TOKENS exceed what the wider round costs every
   * lane in it, each lane's expectations read over its own recent rounds.
   * The default: a zeroed option's. */
  IGNIS_SHAPE_POLICY_AGGREGATE = 0,
  /* Extended only when every lane in the round asks: no lane pays for
   * another. */
  IGNIS_SHAPE_POLICY_ALL = 1,
  /* GitHub #715 (spec #711): at one lane, the lane's ask; at 2..7 lanes each
   * asking lane granted the extended shape on its own when what it is
   * expected to gain beats what its 8 more columns cost every lane, within
   * 64 columns, so a round may be mixed (kernel/src/round_shape.h `grant`).
   * On a DFlash2 load of either body at 15 drafts alone; any other load
   * runs IGNIS_SHAPE_POLICY_AGGREGATE. */
  IGNIS_SHAPE_POLICY_MIXED = 2,
};

/* GitHub #690: the most verify rounds a lane's expectations under
 * IGNIS_SHAPE_POLICY_AGGREGATE read over
 * (`ignis_model_load_options::shape_estimate_rounds`). */
#define IGNIS_SHAPE_ESTIMATE_MAX_ROUNDS 64

/* GitHub #335 (spec 27b-16gb/03 solution 6): how the 27B's prompt attention
 * multiplies its band pass over an hq-e8-2b prefill chunk
 * (ignis_hq_prompt_attention.h). */
enum ignis_prefill_attention {
  /* 8 bits: Q K^T on the INT8 MMA, P V on the block-scaled E4M3 one. The
   * default. */
  IGNIS_PREFILL_ATTENTION_FP8 = 0,
  /* FP16 operands with FP16 accumulate inside a 32-key tile, folded into
   * FP32: the fallback. */
  IGNIS_PREFILL_ATTENTION_FP16 = 1,
  /* GitHub #505 (spec #503): the integer band of the 8.x cards, Q K^T on the
   * INT8 MMA and P V on the u8 x s8 one; the residual window's prefill pass
   * runs on it too (GitHub #510). */
  IGNIS_PREFILL_ATTENTION_INT8 = 2,
};

/* GitHub #505 (spec #503): how the 27B's trellis prefill multiplies its
 * matrices: a body call of more than IGNIS_TRELLIS_DECODE_MAX_TOKENS tokens
 * (ignis_trellis_linear.h); a narrower call, a round and the head take the
 * fused op's decode route either way (GitHub #509). */
enum ignis_prefill_linear {
  /* The fused prefill: the trellis decoded inside the GEMM's inner loop, the
   * multiply in f16. A zeroed option's route; the server sends it on an RTX
   * 50 or RTX PRO card unless the dense prefill is named, and on an 8.x card
   * only when it is named (`--model-prefill-linear fp16`, GitHub #515). */
  IGNIS_PREFILL_LINEAR_FUSED = 0,
  /* The dense prefill (GitHub #509): each matrix decoded once per chunk into
   * INT8, the activations quantized to INT8 per token, our own s8 GEMM
   * (ignis_dense_prefill.h), with the dense copy's buffer the plan line
   * `trellis_dense_bytes`. The trellis body's alone. */
  IGNIS_PREFILL_LINEAR_DENSE = 1,
};

/* GitHub #880 (spec #866): the activations a Qwen4-35B-A3B prompt chunk's dense FP8 row-scale
 * matrices take. A decode round, a verify round, the MTP head and the shared expert keep BF16
 * activations either way. */
enum ignis_prefill_dense_activations {
  /* BF16: the FP8 linear's tensor-core route (W8A16), every load's before the option. A zeroed
   * option's. */
  IGNIS_PREFILL_DENSE_ACTIVATIONS_BF16 = 0,
  /* FP8: each call's activations quantized per token to E4M3, then the W8A8 GEMM on the
   * block-scaled FP8 tensor cores (ignis_image_gemm.h), on the matrices where that runs faster
   * (kernel/src/flash_next/flash_next_internal.h `takes_fp8_activations`); moves bits. Qwen4-35B-A3B's
   * program alone, on a card of compute capability 12.0, which holds the GEMM. GitHub #941: the
 * shared expert's gate/up and down products take FP8 activations on the same calls (the
 * measurement switch IGNIS_PREFILL_SHARED_FP8=0 holds them at BF16, the route of #880). */
  IGNIS_PREFILL_DENSE_ACTIVATIONS_FP8 = 1,
  /* GitHub #941 (spec #937): the 8-bit route by the card's capability: FP8 on compute capability
   * 12, and below it INT8 (#942). Never refused for the card. */
  IGNIS_PREFILL_DENSE_ACTIVATIONS_AUTO = 2,
  /* GitHub #942: INT8 by INT8, on every card: each call's activations quantized per token to INT8
   * (scale amax / 127), then the dense prefill's integer GEMM (ignis_dense_prefill.h's row-scale
   * matrices) on INT8 copies of the same matrices and the shared expert's; moves bits. GitHub #971:
   * both operands' codes are taken after a 128-wide Hadamard of each 128 inputs, and each call
   * converts its matrix's copy from the FP8 codes into its own workspace (workspace_bytes; the
   * shared expert's on activation_bytes), where a load held every copy on trellis_dense_bytes. */
  IGNIS_PREFILL_DENSE_ACTIVATIONS_INT8 = 3,
  /* GitHub #971: INT8 (3) on a card of compute capability 8 to 11 (the RTX 30 and RTX 40 cards, where
   * it is the one full-rate form and holds the prompt's KLD inside the quality rule beside the W8A8
   * experts and the INT8 mixes), BF16 (0) on any other: a trellis file's default. Never refused for
   * the card. */
  IGNIS_PREFILL_DENSE_ACTIVATIONS_INT8_BELOW_12 = 4,
};

/* GitHub #949 (the review of spec #954): whether a Qwen4-35B-A3B load's listed prompt calls attend
 * their selected rows in pairs (the Union form's pair walk, kernel/src/flash_next/qsa_sparse.h), which
 * moves the prompt's bits, or one row at a time, the bits of before. The measurement switch
 * IGNIS_FN_PROMPT_UNION, where it is set, wins over it (kernel/src/flash_next/program.h). A card below
 * compute capability 12.0 attends one row at a time whatever it says (the full-rate rule). */
enum ignis_prefill_attention_pairs {
  /* The card's launch plan (launch_plan.h sparse_union_rows): the pairs on compute capability 12.0
   * and up. A zeroed option's. */
  IGNIS_PREFILL_ATTENTION_PAIRS_AUTO = 0,
  /* One row at a time. */
  IGNIS_PREFILL_ATTENTION_PAIRS_OFF = 1,
  /* The pairs, on compute capability 12.0 and up. */
  IGNIS_PREFILL_ATTENTION_PAIRS_ON = 2,
};

/* GitHub #944 (spec #937): the activations a Qwen4-35B-A3B prompt chunk's hyper-connection mixes
 * feed their two products (GitHub #943), on any chunk past the decode route's rows: the mixes' own
 * option, which wins over prefill_dense_activations. The measurement switch
 * IGNIS_PREFILL_HC_ACTIVATIONS, where it is set, wins over it (kernel/src/flash_next/program.h). The
 * decode and verify rounds and the MTP head keep BF16 either way. */
enum ignis_prefill_hc_activations {
  /* The dense products' format: FP8 where prefill_dense_activations runs FP8, INT8 where it runs
   * INT8, BF16 otherwise; the load before the option. A zeroed option's. */
  IGNIS_PREFILL_HC_ACTIVATIONS_FOLLOW = 0,
  /* BF16, whatever the dense products take. */
  IGNIS_PREFILL_HC_ACTIVATIONS_BF16 = 1,
  /* FP8 on the block-scaled FP8 MMA; a card with no image of it refuses the load, by name. */
  IGNIS_PREFILL_HC_ACTIVATIONS_FP8 = 2,
  /* INT8 by INT8 on INT8 copies of the mixes the load makes (the reservations'
   * trellis_dense_bytes), on every card. */
  IGNIS_PREFILL_HC_ACTIVATIONS_INT8 = 3,
  /* By the card: FP8 on compute capability 12; from GitHub #971 INT8 by INT8 on 8 to 11 (the RTX 30
   * and RTX 40 cards), on the INT8 copies INT8 names, BF16 before it; BF16 on a card with no image
   * of the format's kernels, refusing nothing. */
  IGNIS_PREFILL_HC_ACTIVATIONS_AUTO = 4,
};

/* GitHub #514: the gated delta net prefill route, which no load option
 * names: decided once per load from the card's generation and the model
 * (GitHub #933 and #539: all three models take ours where the generation
 * does), unless the measurement switch
 * IGNIS_GDN_PREFILL (`ours` or `vendored`) does (kernel/src/gdn_prefill.h).
 * `ignis_model_gdn_prefill` reports it. */
enum ignis_gdn_prefill {
  /* The vendored chunked kernels: what IGNIS_GDN_PREFILL=vendored names. */
  IGNIS_GDN_PREFILL_VENDORED = 0,
  /* ignis's own kernels in full-rate forms: what an 8.x and a Blackwell
   * card run unless the switch names the other, on every model. */
  IGNIS_GDN_PREFILL_OURS = 1,
};

/* GitHub #572 (spec #570): the attention route of the 27B's decode and verify
 * rounds over hq-e8-2b, which no load option names: decided once per load
 * from the card (compute capability major 12, with the route's image in the
 * binary for the device), unless the measurement switch
 * IGNIS_HQ_DECODE_ATTENTION (`ours` or `vendored`) names today's route
 * (kernel/src/hq_decode_attention.h). `ignis_model_hq_decode_attention`
 * reports it. */
enum ignis_hq_decode_attention {
  /* The vendored kernel's small-T route: every card but Blackwell, a BF16
   * load, Flash-Next, and what IGNIS_HQ_DECODE_ATTENTION=vendored names. */
  IGNIS_HQ_DECODE_ATTENTION_VENDORED = 0,
  /* ignis's warp-specialized route (kernel/src/hq_verify_ws.cuh): a Blackwell
   * card's hq-e8-2b load unless the switch names the other. */
  IGNIS_HQ_DECODE_ATTENTION_OURS = 1,
};

/* GitHub #688 (spec #684): the route of a 27B extended round's attention,
 * 9..16 columns a lane in chunks of the small-T tile, which no load option
 * names: decided at each decode graph capture from the load's route above and
 * the measurement switch IGNIS_EXTENDED_ATTENTION (`ours` or `vendored`)
 * (kernel/src/extended_attention.h). `ignis_model_extended_attention` reports
 * it. */
enum ignis_extended_attention {
  /* A load without an extended round shape: at 7 drafts or fewer, an MTP
   * load, Flash-Next. */
  IGNIS_EXTENDED_ATTENTION_NONE = 0,
  /* The vendored chunked small-T route: every card and load whose rounds run
   * the vendored route above, and what IGNIS_EXTENDED_ATTENTION=vendored
   * names. */
  IGNIS_EXTENDED_ATTENTION_VENDORED = 1,
  /* ignis's route above: wherever the load takes it, unless the switch names
   * the other; one chunk of the tile at a time or (GitHub #778) both chunks in
   * one pass, as `ignis_model_extended_one_pass` reports. */
  IGNIS_EXTENDED_ATTENTION_OURS = 2,
};

/* GitHub #778: how a 27B extended round on ignis's route runs its two chunks,
 * which no load option names: decided at each decode graph capture from the
 * route above, the binary's kernels for the device and the measurement switch
 * IGNIS_EXTENDED_ONE_PASS (`1` or `0`) (kernel/src/extended_attention.h).
 * `ignis_model_extended_one_pass` reports it. */
enum ignis_extended_one_pass {
  /* A load whose extended rounds do not attend on ignis's route, or a load
   * without an extended round shape. */
  IGNIS_EXTENDED_ONE_PASS_NONE = 0,
  /* One chunk of the tile at a time, each appending its own columns: what
   * IGNIS_EXTENDED_ONE_PASS=0 names. */
  IGNIS_EXTENDED_ONE_PASS_CHUNKS = 1,
  /* Both chunks in one pass, each K/V tile decoded once: the default. */
  IGNIS_EXTENDED_ONE_PASS_ON = 2,
};

/* GitHub #627 (spec #618): the route of the 27B MTP head's five W8G32
 * matrices, which no load option names: decided once per MTP load from the
 * card (ours below compute capability 12), unless the measurement switch
 * IGNIS_MTP_HEAD_LINEAR (`ours` or `vendored`) names ours on Blackwell
 * (kernel/src/w8_imma.h). `ignis_model_mtp_head_linear` reports it. */
enum ignis_mtp_head_linear {
  /* A load without the head: DFlash2, no speculation, Flash-Next. */
  IGNIS_MTP_HEAD_LINEAR_NONE = 0,
  /* The vendored `ops::linear`: a Blackwell card's MTP load. */
  IGNIS_MTP_HEAD_LINEAR_VENDORED = 1,
  /* ignis's (kernel/src/w8_imma.h): the vendored SIMT route up to 8 tokens,
   * the integer MMA above; an RTX 30 or RTX 40 card's MTP load, or a
   * Blackwell card's under IGNIS_MTP_HEAD_LINEAR=ours. */
  IGNIS_MTP_HEAD_LINEAR_OURS = 2,
};

/* GitHub #651, #653 (spec #646): the route of the 27B prefill's MLP gate and
 * up product on its NVFP4 body, and the epilogue it runs, which no load option
 * names: decided once per load by the measurement switch IGNIS_PREFILL_SWIGLU
 * (`split`, `fused` or `quant`; unset is `quant`) (kernel/src/prefill_swiglu.h).
 * `ignis_model_prefill_swiglu` reports it. */
enum ignis_prefill_swiglu {
  /* A load whose prefill runs no W4A4 TMA product, where the layout below is
   * IGNIS_W4A4_ACTIVATION_LAYOUT_NONE: the trellis body, Flash-Next, a card
   * below compute capability 12, a prefill chunk below 1,024 tokens. */
  IGNIS_PREFILL_SWIGLU_NONE = 0,
  /* The vendored dispatch: the product, then SiLU-mul, and at exactly 1,024
   * tokens the vendored fused kernel; what IGNIS_PREFILL_SWIGLU=split names. */
  IGNIS_PREFILL_SWIGLU_SPLIT = 1,
  /* ignis's fused op with its BF16 epilogue, the split route's bytes, at every
   * width the W4A4 TMA route takes from 1,024 tokens; what
   * IGNIS_PREFILL_SWIGLU=fused names. */
  IGNIS_PREFILL_SWIGLU_FUSED = 2,
  /* ignis's fused op with its NVFP4 epilogue, which writes the down product's
   * quantized input in the layout that product reads, wherever the down
   * product runs on the W4A4 TMA route, and its BF16 epilogue at every other
   * width the op takes; the default (GitHub #653). */
  IGNIS_PREFILL_SWIGLU_QUANT = 3,
};

/* GitHub #652 (spec #646): the layout the 27B's W4A4 prefill products read
 * their activations in, which no load option names: decided once per load,
 * K-tile-major on a load whose prefill runs the W4A4 TMA route unless the
 * measurement switch IGNIS_W4A4_ACTIVATION_LAYOUT=token names the token-major
 * one (kernel/src/w4a4_activation_layout.h). The bytes the products write are
 * the same in both. `ignis_model_w4a4_activation_layout` reports it. */
enum ignis_w4a4_activation_layout {
  /* A load whose prefill runs no W4A4 TMA product: the trellis body,
   * Flash-Next, a card below compute capability 12, a prefill chunk below
   * 1,024 tokens. */
  IGNIS_W4A4_ACTIVATION_LAYOUT_NONE = 0,
  /* Token by token, the layout before GitHub #652: what
   * IGNIS_W4A4_ACTIVATION_LAYOUT=token names. */
  IGNIS_W4A4_ACTIVATION_LAYOUT_TOKEN = 1,
  /* K tile by K tile, codes [K/128][T][64 bytes] and scales
   * [K/256][T][16 bytes]: what such a load reads unless the switch names the
   * other. */
  IGNIS_W4A4_ACTIVATION_LAYOUT_KTILE = 2,
};

/* GitHub #414 (ADR 0075): where a vision load keeps the 27B's vision tower
 * and (GitHub #415) its media embedding pool. The binder places the tower and
 * the load checks it is where this says. */
enum ignis_vision_residency {
  /* The tower and the pool in VRAM for the life of the load: the load before
   * ADR 0075. The default, and what a zeroed field reads as. */
  IGNIS_VISION_RESIDENCY_DEVICE = 0,
  /* In mapped pinned host memory (the token embedding's allocation, ADR
   * 0062), staged into the prefill scratch for each media encode through a
   * ring of IGNIS_VISION_STAGING_SLOTS slots, each the size of the largest
   * stage, which the encoder's share of the scratch holds beside its
   * workspace: the encode copies the next stage on a copy stream of its own
   * while the current one computes, and reads every weight at device speed.
   * The tower takes no VRAM between encodes. The embedding pool is one mapped,
   * portable pinned host allocation the load makes (GitHub #415): the merger
   * writes each page into a device page in a slot of the ring and copies it
   * there, and a prefill chunk's scatter reads it in place. Neither is a
   * VRAM reservation; both count as `host_mapped_bytes`. */
  IGNIS_VISION_RESIDENCY_HOST = 1,
};

/* The staging ring's slots under IGNIS_VISION_RESIDENCY_HOST: three hide the
 * merger's largest stage behind the blocks (#409's prototype; two stall on
 * it). */
#define IGNIS_VISION_STAGING_SLOTS 3

/* Load options (ADR 0016: `size` first, `sizeof` the struct the caller
 * compiled against; a NULL pointer means the production defaults -- no
 * speculation). */
struct ignis_model_load_options {
  uint32_t size;
  int32_t speculative_backend; /* enum ignis_speculative_backend */
  /* The draft window: 1..IGNIS_DFLASH2_MAX_DRAFT_TOKENS under DFLASH2,
   * 1..IGNIS_VERIFY_ONLY_MAX_DRAFT_TOKENS under VERIFY_ONLY,
   * 1..IGNIS_MTP_MAX_DRAFT_TOKENS under MTP, 0 with no backend. Fixed for the
   * life of the load: it is the window the verify graphs are captured at, and the only
   * `speculative_window` `ignis_program_decode` accepts besides 0. GitHub #687:
   * under DFLASH2 past IGNIS_BASE_SHAPE_DRAFT_TOKENS it is the load's widest
   * window, its extended shape's, beside its base shape's
   * IGNIS_BASE_SHAPE_DRAFT_TOKENS. */
  uint32_t draft_tokens;
  /* The vision envelope in merged vision tokens per request (GitHub #177);
   * 0 = no vision. Nonzero binds every `vision/*` tensor and reserves, at
   * load, the encoder workspace for one item (of `vision_item_max_tokens`
   * below, never past V = min(max_context_tokens, vision_max_tokens)) and
   * the embedding pool below -- before the caller builds its sequence pool. The workspace is not an arena of
   * its own (GitHub #212): the load's scratch arena is sized for the larger
   * of a prefill chunk's scratch and the encoder's workspace, and media
   * encode runs out of it between prefill steps. At most
   * IGNIS_VISION_MAX_TOKENS_LIMIT. Independent of the backend above
   * (GitHub #195): a load may ask for both, and then the verify round
   * rotates its columns at `position + rope_delta` the way a decode round
   * already does. GitHub #557 (ADR 0087): on Flash-Next the `vision/*`
   * tensors are its vision companion's, the encoder runs in the prefill
   * scratch as sized for the text and (GitHub #558) in the expert staging
   * ring of the residency below, and the item bound shrinks to what those
   * hold (ignis_model_vision_item_max_tokens). */
  uint32_t vision_max_tokens;
  /* GitHub #243: bytes reserved for the media embedding pool, carved into
   * fixed-width column pages (IGNIS_MEDIA_EMBEDDING_PAGE_COLUMNS columns of
   * `[hidden]` BF16 each). An item takes the pages its own columns need, so a
   * pool holds as many embeddings as fit rather than a fixed count: at 5120
   * hidden a page is 1,280 KiB, a 320x240 thumbnail is one page and a
   * 4096x4096 screenshot is 128. 0 with `vision_max_tokens` 0; otherwise at
   * least the envelope's own output (one item must always fit once everything
   * else is released), and `ignis_media_encode` refuses with
   * IGNIS_MEDIA_ENCODE_POOL_FULL while live embeddings hold the rest. This is
   * where the reference keeps a single output transient: the pool is a
   * departure (ADR 0035), because an embedding outliving its encode is what
   * lets a fan-out over one image encode it once. In VRAM, or under
   * IGNIS_VISION_RESIDENCY_HOST in mapped host memory, the same bytes (GitHub
   * #415). */
  uint64_t vision_embedding_pool_bytes;
  /* GitHub #227: YaRN RoPE scaling, the text frequency table this load
   * rotates at. 0 (or 1) is no scaling -- the linear table the engine has
   * always used, whose `attention_factor` of 1 keeps `ops::rope`'s exact
   * legacy FP32 angle route -- and a factor in (1, 64] builds the YaRN table
   * over the checkpoint's trained positions, which is what lets a context
   * past them mean anything. The three below are the
   * ramp's and are read only with a factor: `temperature` scales the
   * attention factor (`temperature * ln(factor) + 1`; the 27B's op takes it on
   * q, Flash-Next's kernels on q and k, ADR 0059), `beta_fast` /
   * `beta_slow` place the blend band. Zero-filling them with no factor is
   * accepted; with a factor they must be positive and finite, and
   * beta_fast > beta_slow. Text only: the DFlash2 drafter keeps its own
   * unscaled table at window-local positions, and vision its 2-D one. */
  float rope_scaling_factor;
  float rope_scaling_temperature;
  float rope_scaling_beta_fast;
  float rope_scaling_beta_slow;
  /* The most merged vision tokens one media item can hold; 0 = the envelope.
   * The envelope bounds a request, but the encoder only ever holds one item,
   * and the caller's processor caps an item below that (`smart_resize` to
   * its `longest_edge`: 16,384 tokens for a 4096x4096 bound, half the default
   * envelope). The encoder workspace and a head readout's scores are sized
   * for one item of min(this, envelope, max_context_tokens); the embedding
   * pool keeps the envelope's floor, and `ignis_media_encode` refuses an
   * item past the bound. Nonzero needs `vision_max_tokens`. */
  uint32_t vision_item_max_tokens;
  /* GitHub #275 (ADR 0041): the most keys of a **text** span an attention
   * readout may read, and so the room a load reserves for one -- one score
   * per key, and IGNIS_ATTENTION_MAX_ROW_HEADS whole rows -- at load, whether
   * or not the load has vision (ADR 0030). 0 = none: a readout then reads at
   * most one vision item's span, as before. The caller passes the ceiling
   * its calibration measured (`LOCATE_MAX_KEYS`); capped by the context. */
  uint32_t attention_text_max_keys;
  /* The decode lanes -- the widest decode round, and the round graphs'
   * widths 1..decode_lanes; a wider round is refused. GitHub #302:
   * Flash-Next's MoE workspace and expert residency are sized by it, 0 = 3.
   * GitHub #336: the 27B's sampling staging, decode and verify round buffers
   * and the drafter's round buffers are, 0 = IGNIS_DECODE_MAX_BATCH (8),
   * which is byte for byte the load before the option. At most 8 on
   * either. */
  uint32_t decode_lanes;
  /* GitHub #302: Flash-Next's expert residency, BORROWED: the caller keeps
   * it alive until ignis_model_free has returned, and frees it after. A
   * Flash-Next load needs one; ignis_model_plan_reservations does not read
   * it. NULL on the 27B. */
  struct ignis_residency *residency;
  /* GitHub #307 (spec flash-next/07): Flash-Next's draft row budget. A round
   * of w lanes verifies at k = min(draft_tokens, budget / w - 1) drafts per
   * lane -- its `speculative_window` -- and a width whose k is 0 runs today's
   * one-token round; one verify graph pair per width is captured at its k.
   * 0 = the default's 8 rows, else 2..32 (GitHub #329). 0 on the 27B. */
  uint32_t draft_row_budget;
  /* GitHub #307: under IGNIS_SPECULATIVE_MTP, the MTP head's expert slot
   * table -- host [512 * 2] entries indexed expert * 2 + projection
   * (ignis_moe.h), every record a device pointer into weights the caller
   * keeps alive until ignis_model_free has returned; copied at load (a plan
   * does not read it). The head's 29 other tensors arrive among `tensors`,
   * named `mtp.*` (the companion container's, docs/formats/
   * flash-next-layout.md section 13). NULL otherwise. */
  const struct ignis_moe_slot *mtp_expert_slots;
  /* enum ignis_prefill_attention (GitHub #335); anything else is refused.
   * Fixed for the life of the load. IGNIS_PREFILL_ATTENTION_FP8 on
   * Flash-Next, whose attention is QSA. */
  uint32_t prefill_attention;
  /* enum ignis_vision_residency (GitHub #414); anything else is refused, and
   * HOST without `vision_max_tokens`. In the struct's padding after
   * `prefill_attention`, so its size did not move. Under HOST every
   * `vision/*` tensor must be bound in host memory, under DEVICE none; the
   * load refuses either mismatch, and the plan (which reads no pointer) sizes
   * the scratch for the ring by this field alone. */
  uint32_t vision_residency;
  /* enum ignis_prefill_linear (GitHub #505); anything else is refused, and
   * DENSE on a body that is not trellis (GitHub #509). Fixed for the life of
   * the load. IGNIS_PREFILL_LINEAR_FUSED on Flash-Next and the NVFP4 body.
   * Appended at the end: the struct grew by one padded word. */
  uint32_t prefill_linear;
  /* enum ignis_draft_rule (GitHub #576, ADR 0090); anything else is refused,
   * SAMPLED without a draft window, and SAMPLED on Flash-Next's program
   * but on an MTP load with a draft vocabulary (GitHub #976). In the padding after `prefill_linear`.
   * Fixed for the life of the load: it decides what the verify graphs
   * record. */
  uint32_t draft_rule;
  /* Read only under IGNIS_DRAFT_RULE_SAMPLED, where both must be finite: the
   * drafter's temperature as a factor of the lane's (at least 0; 0 drafts
   * the selector walk's draft), and its top-p (0..1, the sampler's inclusive
   * cut over the drafter's candidates). Appended at the end: the struct grew
   * by one word. */
  float drafter_temperature_factor;
  float drafter_top_p;
  /* GitHub #689 (spec #684): the shape rule's thresholds on a DFlash2 load
   * past IGNIS_BASE_SHAPE_DRAFT_TOKENS (kernel/src/round_shape.h
   * `asks_extended`), read only there: the drafts a full base round must
   * take for its lane to ask the extended shape, 1..IGNIS_BASE_SHAPE_DRAFT_TOKENS,
   * and the drafts an extended round must take for its lane to keep asking
   * it, 1..`draft_tokens`; 0 is each's default, the server's
   * (kernel/src/round_shape.h `kDefaultEnterAccepted`,
   * `kDefaultStayAccepted`). A value outside its range is refused, naming
   * the field: past the window no round could keep a lane at the extended
   * shape. Appended at the end: the struct grew by two words. */
  uint32_t shape_enter_accepted;
  uint32_t shape_stay_accepted;
  /* GitHub #690 (spec #684): the shape policy on such a load, read only
   * there: enum ignis_shape_policy; the verify rounds of its own a lane's
   * expectations read over, 1..IGNIS_SHAPE_ESTIMATE_MAX_ROUNDS; and the
   * extended round's period over the base round's at 1..
   * IGNIS_EXTENDED_SHAPE_MAX_LANES lanes, in thousandths, each in
   * kPeriodRatioMinMilli..kPeriodRatioMaxMilli (the one-lane entry is not
   * read, a lane alone running at the shape it asks); 0 is each's default,
   * the server's, a ratio's that lane count's (kernel/src/round_shape.h
   * `kDefaultEstimateRounds`, `kDefaultPeriodRatios`). A value outside its
   * range is refused, naming the field. Appended at the end: the struct grew
   * by six words. */
  uint32_t shape_policy;
  uint32_t shape_estimate_rounds;
  uint32_t shape_period_ratios[IGNIS_EXTENDED_SHAPE_MAX_LANES];
  /* GitHub #714 (spec #711): the device retained slots of the sequence pool
   * the load's rounds run on, whose GDN slots, with the decode lanes', a
   * mixed round's fold takes (kernel/src/mixed_graphs.h): read to plan the
   * mixed graphs alone, which a capture over a pool of other slots does not
   * follow. Appended at the end: the struct grew by one word and its padding. */
  uint32_t retained_device_slots;
  /* GitHub #715 (spec #711): the cost table's mixed entries, read under
   * IGNIS_SHAPE_POLICY_MIXED alone: the period of the round of w extended
   * lanes beside n base lanes over the base round's at w + n lanes, in
   * thousandths, for each mix in IGNIS_ROUND_MIXES' order (ignis_step.h),
   * each in kPeriodRatioMinMilli..kPeriodRatioMaxMilli; 0 is each's default
   * (kernel/src/round_shape.h `kDefaultMixedPeriodRatios`). Appended at the
   * end, in the padding and on: the struct grew by twelve words. */
  uint32_t shape_mixed_period_ratios[12];
  /* GitHub #812: under IGNIS_SPECULATIVE_DFLASH2, the drafter's dimensions as its file states them
   * (ignis_dflash2.h); NULL is Qwen3.8-27B's, whose container states none. One no operation
   * runs, or whose hidden size, vocabulary or tapped layers are not the model's, is refused by
   * name; read nowhere else. Not owned: read during the call. Appended at the end: the struct
   * grew by a pointer. */
  const struct ignis_dflash2_geometry *dflash2;
  /* GitHub #814: under IGNIS_SPECULATIVE_DFLASH2 on Flash-Next's program (Qwen4-35B-A3B's
   * drafter), the program layer whose attention input -- its hyper-connection read's mixed row,
   * before attention -- fills each feature tap, `dflash2->taps` of them in the geometry's tap
   * order. The model's drafter names them (crates/artifact/src/flash_next/dflash2.rs
   * `Companion::tapped_layers`): the program reads the layers it is told, and decides none. Required
   * there, and refused on the 27B, whose taps are its layers' outputs at `dflash2->tap_layers`.
   * Not owned: read during the call. Appended at the end: the struct grew by a pointer. */
  const uint32_t *dflash2_attention_inputs;
  /* GitHub #829: on Flash-Next's program under IGNIS_SPECULATIVE_MTP or IGNIS_SPECULATIVE_DFLASH2,
   * the drafter's draft vocabulary: `draft_vocab_count` token ids whose head rows a draft step
   * scores, beside the load's context rows, in place of the whole head
   * (kernel/src/flash_next/draft_vocab.h); the verify round still reads the whole head. NULL
   * drafts over the whole head. A list that is no list of the model's vocabulary (no id, an id
   * outside it, an id twice) is refused by name, as is one under another backend or on the 27B.
   * Not owned: copied during the call. `draft_vocab_context` nonzero adds the load's context rows
   * and the whole-head mode beside the list (draft_vocab.h), a measurement's arm: both are the
   * load's, shared by its lanes, so a draft then depends on what other conversations wrote;
   * refused without a list. Appended at the end: the struct grew by a pointer and two uint32. */
  const int32_t *draft_vocab;
  uint32_t draft_vocab_count;
  uint32_t draft_vocab_context;
  /* GitHub #833: under MTP on a draft vocabulary (whose head states each draft's chance, its pick's
   * share of the rows it scored), how a verify round's commit stops the head's chain: each step
   * drafts one more token for the lanes whose drafts so far pay for another, the step skipped
   * where no lane's do, on the device (the commit graph's conditional nodes). With
   * `mtp_chain_threshold` 0 (GitHub #986), the round's lanes draft one more together while a longer
   * window, each lane's later drafts taken as often as its last, would commit more tokens a unit of
   * round time than the best window they hold, the time priced by the round's rows and the chain's
   * steps (`mtp_chain_wide_*`, below): `mtp_chain_column_cost` is what a row adds to a round up to 8
   * rows and `mtp_chain_step_cost` what a chain step adds, as shares of a round of one row. A
   * positive `mtp_chain_threshold` is a measurement's arm: a lane drafts one more while the product
   * of the drafts' chances (a threshold rule) stays at or above it. All
   * three 0 drafts the whole window every round, as before; anything nonzero without a draft
   * vocabulary under MTP is refused by name, as is a negative or non-finite value. Appended at the
   * end: the struct grew by three floats and its tail padding. */
  float mtp_chain_column_cost;
  float mtp_chain_step_cost;
  float mtp_chain_threshold;
  /* GitHub #880: enum ignis_prefill_dense_activations; anything else is refused, and FP8 on the
   * 27B, on Flash-Next's geometry and on a card with no image of the W8A8 GEMM, each by name.
   * Fixed for the life of the load; under FP8 the prefill scratch holds a call's activation codes
   * and scales beside its own peak. In the tail padding after `mtp_chain_threshold`: the struct's
   * size did not move. */
  uint32_t prefill_dense_activations;
  /* GitHub #846: the expert kernel entries Flash-Next's program runs the routed experts' slot
   * tables on, and the MTP head's (ignis_moe.h's IGNIS_MOE_FORMAT_*), by their records' expert
   * format. A format whose entries this build does not have is refused at load, by name, before
   * any launch; 0 (trellis) on the 27B, which reads neither. Appended at the end: the struct grew
   * by two uint32. */
  uint32_t expert_format;
  uint32_t mtp_expert_format;
  /* GitHub #847: the routed experts' static activation scales when they are NVFP4, as the
   * checkpoint stores them: `nvfp4_activation_scale_layers` layers of two floats, gate/up's then
   * down's (ignis_moe.h's struct ignis_moe_nvfp4_scales), what the prompt rows' quantized
   * activations are multiplied by. Host memory, copied at load; NULL and 0 on any other load. A
   * count other than the model's layers, or a scale not finite and positive, is refused by name.
   * Appended at the end: the struct grew by a pointer, a uint32 and its tail padding. */
  const float *nvfp4_activation_scales;
  uint32_t nvfp4_activation_scale_layers;
  /* GitHub #934 (ADR 0113): on a Flash-Next program's load whose residency names the solo read's
   * block (ignis_residency.h's solo_narrow_bytes), the prefill chunk, below `prefill_chunk_tokens`
   * (then the solo width): the program's buffers sit in the block, carved at this width, and a span
   * wider than it carves them at `prefill_chunk_tokens` over the block's loan, once the hand-back
   * has run. 0: the buffers are the program's own, at `prefill_chunk_tokens`, as before. In the
   * tail padding: the struct's size is unchanged. */
  uint32_t solo_narrow_tokens;
  /* GitHub #944: enum ignis_prefill_hc_activations, read by Qwen4-35B-A3B's program alone; a code
   * past AUTO is refused by name on a Flash-Next program's load, and every other load reads none.
   * Fixed for the life of the load. Appended at the end: the struct grew by one uint32 and its tail
   * padding. */
  uint32_t prefill_hc_activations;
  /* GitHub #951: on a Flash-Next program's load, the VRAM plan's line for its prompt chunk graphs, in
   * bytes (crates/core/src/vram.rs PrefillGraphBudget): the execs the load keeps of them and the one
   * it readies ahead take no more of the card at once (kernel/src/flash_next/prefill_graph.h). 0: no
   * line (a load whose chunks run as graphs with no bound, as before). Read by a Flash-Next program
   * alone. In the tail padding: the struct's size is unchanged. */
  uint32_t prefill_graph_bytes;
  /* GitHub #949 (the review of spec #954): enum ignis_prefill_attention_pairs, read by Qwen4-35B-A3B's
   * program alone; a code past ON is refused by name on a Flash-Next program's load, and every other
   * load reads none. Fixed for the life of the load. Appended at the end: the struct grew by one
   * uint32 and its tail padding. */
  uint32_t prefill_attention_pairs;
  /* GitHub #986: beside the mtp_chain_* costs, how they price a round of r rows, as shares of a round
   * of one row (kernel/src/flash_next/mtp_length.h): 1 + column * (r - 1) up to 8 rows,
   * `mtp_chain_wide_cost` + `mtp_chain_wide_row_cost` * r past them, plus step for each chain step
   * drafted; and the rows a round is allotted within, `mtp_chain_rows` (0: every window of the width,
   * else at most 32). Read with the other mtp_chain_* fields, the costs refused as they are when
   * negative or non-finite. Appended at the end, in the padding and on: the struct grew by two words. */
  float mtp_chain_wide_cost;
  float mtp_chain_wide_row_cost;
  uint32_t mtp_chain_rows;
  /* GitHub #987: on a Qwen4-35B-A3B program's load, the rows from which a verify call takes its dense
   * FP8 matrices and its hyper-connection mixes in one launch a product on the tensor cores: 2 to 9,
   * or 0, which is 9, the rows past the decode route's 8 (what every load did before). A call of
   * fewer rows keeps the decode route's bits; one from them has the one launch's (ADR 0056). Any other
   * value is refused by name. Read by Qwen4-35B-A3B's program alone: a Flash-Next program's load, whose
   * verify calls follow their rows, and every other load read none. Appended at the end: the struct
   * grew by one uint32 and its tail padding. */
  uint32_t verify_launch_from;
  /* GitHub #1024: beside prefill_graph_bytes, what one node of a prompt chunk graph's exec is planned to
   * take of that line, in bytes: the execs kept at once take all their nodes times it and the margin
   * below, once, in whole 2 MiB pages (kernel/src/flash_next/graph_budget.h). Read by a Flash-Next program alone, with a line. */
  uint32_t prefill_graph_node_bytes;
  /* GitHub #1024: what the execs kept at once are planned to take of that line past their nodes, together, in
   * bytes; 0, nothing.
   * Appended at the end: the struct grew by one uint32 and its tail padding. */
  uint32_t prefill_graph_margin_bytes;
};

#ifdef __cplusplus
/* Fields appended into the tail padding left `size` as it was (GitHub #275,
 * #414), so the size check cannot tell those layouts apart: both sides pin
 * every field (ADR 0016; here, and crates/core/src/model_load.rs's mirror
 * test, GitHub #762). */
static_assert(sizeof(struct ignis_model_load_options) == 304,
              "ignis_model_load_options drifted from crates/core/src/model_load.rs IgnisModelLoadOptions");
static_assert(offsetof(struct ignis_model_load_options, size) == 0 &&
                  offsetof(struct ignis_model_load_options, speculative_backend) == 4 &&
                  offsetof(struct ignis_model_load_options, draft_tokens) == 8 &&
                  offsetof(struct ignis_model_load_options, vision_max_tokens) == 12 &&
                  offsetof(struct ignis_model_load_options, vision_embedding_pool_bytes) == 16 &&
                  offsetof(struct ignis_model_load_options, rope_scaling_factor) == 24 &&
                  offsetof(struct ignis_model_load_options, rope_scaling_temperature) == 28 &&
                  offsetof(struct ignis_model_load_options, rope_scaling_beta_fast) == 32 &&
                  offsetof(struct ignis_model_load_options, rope_scaling_beta_slow) == 36 &&
                  offsetof(struct ignis_model_load_options, vision_item_max_tokens) == 40 &&
                  offsetof(struct ignis_model_load_options, attention_text_max_keys) == 44 &&
                  offsetof(struct ignis_model_load_options, decode_lanes) == 48 &&
                  offsetof(struct ignis_model_load_options, residency) == 56 &&
                  offsetof(struct ignis_model_load_options, draft_row_budget) == 64 &&
                  offsetof(struct ignis_model_load_options, mtp_expert_slots) == 72 &&
                  offsetof(struct ignis_model_load_options, prefill_attention) == 80 &&
                  offsetof(struct ignis_model_load_options, vision_residency) == 84 &&
                  offsetof(struct ignis_model_load_options, prefill_linear) == 88 &&
                  offsetof(struct ignis_model_load_options, draft_rule) == 92 &&
                  offsetof(struct ignis_model_load_options, drafter_temperature_factor) == 96 &&
                  offsetof(struct ignis_model_load_options, drafter_top_p) == 100 &&
                  offsetof(struct ignis_model_load_options, shape_enter_accepted) == 104 &&
                  offsetof(struct ignis_model_load_options, shape_stay_accepted) == 108 &&
                  offsetof(struct ignis_model_load_options, shape_policy) == 112 &&
                  offsetof(struct ignis_model_load_options, shape_estimate_rounds) == 116 &&
                  offsetof(struct ignis_model_load_options, shape_period_ratios) == 120 &&
                  offsetof(struct ignis_model_load_options, retained_device_slots) == 136 &&
                  offsetof(struct ignis_model_load_options, shape_mixed_period_ratios) == 140 &&
                  offsetof(struct ignis_model_load_options, dflash2) == 192 &&
                  offsetof(struct ignis_model_load_options, dflash2_attention_inputs) == 200 &&
                  offsetof(struct ignis_model_load_options, draft_vocab) == 208 &&
                  offsetof(struct ignis_model_load_options, draft_vocab_count) == 216 &&
                  offsetof(struct ignis_model_load_options, draft_vocab_context) == 220 &&
                  offsetof(struct ignis_model_load_options, mtp_chain_column_cost) == 224 &&
                  offsetof(struct ignis_model_load_options, mtp_chain_step_cost) == 228 &&
                  offsetof(struct ignis_model_load_options, mtp_chain_threshold) == 232 &&
                  offsetof(struct ignis_model_load_options, prefill_dense_activations) == 236 &&
                  offsetof(struct ignis_model_load_options, expert_format) == 240 &&
                  offsetof(struct ignis_model_load_options, mtp_expert_format) == 244 &&
                  offsetof(struct ignis_model_load_options, nvfp4_activation_scales) == 248 &&
                  offsetof(struct ignis_model_load_options, nvfp4_activation_scale_layers) == 256 &&
                  offsetof(struct ignis_model_load_options, solo_narrow_tokens) == 260 &&
                  offsetof(struct ignis_model_load_options, prefill_hc_activations) == 264 &&
                  offsetof(struct ignis_model_load_options, prefill_graph_bytes) == 268 &&
                  offsetof(struct ignis_model_load_options, prefill_attention_pairs) == 272 &&
                  offsetof(struct ignis_model_load_options, mtp_chain_wide_cost) == 276 &&
                  offsetof(struct ignis_model_load_options, mtp_chain_wide_row_cost) == 280 &&
                  offsetof(struct ignis_model_load_options, mtp_chain_rows) == 284 &&
                  offsetof(struct ignis_model_load_options, verify_launch_from) == 288 &&
                  offsetof(struct ignis_model_load_options, prefill_graph_node_bytes) == 292 &&
                  offsetof(struct ignis_model_load_options, prefill_graph_margin_bytes) == 296,
              "ignis_model_load_options's field offsets drifted from crates/core/src/model_load.rs IgnisModelLoadOptions");
#endif

/* GitHub #576 (spec #574, ADR 0090): how a verify round's sampling lanes
 * draft and accept. A greedy lane drafts the selector walk's draft and
 * accepts it when the target's argmax agrees under either rule. */
enum ignis_draft_rule {
  /* The fixed draft, the rule of earlier releases: the selector walk's
   * draft, taken with the target's probability of it (the vendored accept).
   * A zeroed option's rule; the server's default is the sampled draft. */
  IGNIS_DRAFT_RULE_FIXED = 0,
  /* The sampled draft: a sampling lane draws each draft from the drafter's
   * distribution q over its candidates, and the accept takes it with
   * probability min(1, p/q), drawing from max(p - q, 0) on a refusal. The
   * text is distributed as the target's sampler draws it, as under the fixed
   * rule; a seed's text is not the fixed rule's. */
  IGNIS_DRAFT_RULE_SAMPLED = 1,
};

/* The widest vision envelope a load accepts, in merged tokens: 4x that many
 * raw patches must fit the encoder's int32 extents with room to spare. */
#define IGNIS_VISION_MAX_TOKENS_LIMIT (1u << 20)

/* Every device reservation a load makes beside the weights, in bytes, one
 * field per VRAM plan line (GitHub #210, ADR 0030). Filled by
 * `ignis_model_plan_reservations` before a load and by `ignis_model_stats`
 * from what a load actually holds, so a caller can plan with the first and
 * check the second. */
struct ignis_model_reservations {
  /* The one scratch arena prefill chunks and media encode share (GitHub
   * #212): the program scratch for one `prefill_chunk_tokens` chunk (with
   * the drafter's context append under DFLASH2), or with vision the encoder
   * workspace when that is larger -- with, under IGNIS_VISION_RESIDENCY_HOST,
   * the tower's staging ring after it (GitHub #414). The two are never live
   * at once. */
  uint64_t workspace_bytes;
  /* The media embedding pool (GitHub #243): the load's
   * `vision_embedding_pool_bytes`, rounded up to a whole number of column
   * pages. 0 without vision, and under IGNIS_VISION_RESIDENCY_HOST, whose pool
   * is host-mapped (GitHub #415). Holds as many items as their own columns fit,
   * not a fixed count -- see `ignis_model_load_options`. */
  uint64_t media_embedding_bytes;
  /* Device sampling's staging buffers and candidate-selection workspace. */
  uint64_t sampling_bytes;
  /* The decode round's scratch arena and staging (token ids, slots, and
   * with vision the rope positions). */
  uint64_t decode_graph_bytes;
  /* The verify round's staging, replay records and accept workspace; 0
   * without a draft window. */
  uint64_t verify_round_bytes;
  /* The DFlash2 drafter's feature taps, append counts and round scratch; 0
   * without the drafter. */
  uint64_t drafter_round_bytes;
  /* GitHub #302: Flash-Next's activations outside the workspace -- the
   * hyper-connection residual, the sublayer input and output, the call's
   * staged inputs (ids, slots, positions, n-gram rows) -- and its MoE
   * block's workspace, accumulator, router and shared-expert buffers. 0 on
   * the 27B, whose activations live in its workspace. */
  uint64_t activation_bytes;
  /* GitHub #339 (spec 27b-16gb/05a): the 27B trellis body's
   * `ignis_trellis_workspace`, one buffer at a stable address for every
   * trellis call on the model's stream -- the widest of its body's and its
   * head's calls at 1..IGNIS_TRELLIS_DECODE_MAX_TOKENS tokens and at the
   * prefill chunk, on this device. 0 on the NVFP4 body and on Flash-Next.
   * Under IGNIS_PREFILL_LINEAR_DENSE it holds the dense prefill's INT8
   * activations at the chunk instead of the fused prefill's fp16 ones. */
  uint64_t trellis_workspace_bytes;
  /* GitHub #509: the dense prefill's one buffer, the INT8 copy of the body's
   * largest trellis matrix (in x out bytes), which every matrix is decoded
   * into in turn. 0 unless IGNIS_PREFILL_LINEAR_DENSE. GitHub #942: on
   * Qwen4-35B-A3B's program, whose prompt runs INT8 by INT8, the INT8 copies
   * of its dense prompt matrices and shared experts (kernel/src/flash_next/
   * int8_prompt.h), converted once at load; 0 on its other loads. */
  uint64_t trellis_dense_bytes;
  /* GitHub #650: on Windows, where the NVFP4 body's W4A4 TMA products take
   * their tensor maps through a pointer, the device slots that keep them: 512
   * bytes for each such product of a prefill traversal at every width the
   * TMA route takes up to `prefill_chunk_tokens`, the widest chunk the load
   * is handed (the wider of the prefill chunk and the solo width; a multiple
   * of 256 from 1,024 tokens). 0 on Linux, on the trellis body, on
   * Flash-Next, on a card below compute capability 12, below a 1,024-token
   * chunk, and under the measurement switch IGNIS_TMA_DESCRIPTOR_CACHE=0. */
  uint64_t tma_descriptor_bytes;
  /* GitHub #714 (spec #711): the mixed rounds' graphs, a verify graph and a
   * drafter append graph for each mix the load captures when mixed rounds are
   * asked (kernel/src/mixed_graphs.h `planned`), at the bytes one mix's graphs
   * were measured to take. Not a buffer: the driver allocates the graphs at
   * capture, and a loaded model reports the line it planned, whatever its
   * capture made. 0 on every load but a DFlash2 load of either body at 15
   * drafts with mixed rounds asked (IGNIS_SHAPE_POLICY_MIXED with
   * IGNIS_MIXED_ROUNDS unset, or the switch at `1`, read at the plan and the
   * load), and where no mix fits the lanes and the pool's GDN slots. */
  uint64_t mixed_graphs_bytes;
};

struct ignis_model_stats {
  /* Sum of the payload bytes of every bound tensor in device memory. */
  uint64_t vram_bytes;
  uint64_t bound_tensor_count;
  /* What vision reserves beside the weights (GitHub #177, #212): the
   * per-item output transient, plus whatever the encoder workspace grows
   * the shared scratch arena past a prefill chunk's own scratch. 0 without
   * vision. In VRAM: a host-mapped embedding pool (GitHub #415) is not in it. */
  uint64_t vision_reserved_bytes;
  /* What this load holds beside the weights, read off its own buffers
   * (GitHub #210). */
  struct ignis_model_reservations reserved;
  /* Sum of the payload bytes of every bound tensor in mapped host memory
   * (ADR 0062: the 27B's token embedding; ADR 0075: and its vision tower
   * under IGNIS_VISION_RESIDENCY_HOST), which `vram_bytes` leaves out:
   * the load asks the runtime where each tensor's data lives. Under
   * IGNIS_VISION_RESIDENCY_HOST, with the embedding pool's mapped allocation
   * beside them (GitHub #415). */
  uint64_t host_mapped_bytes;
};

#ifdef __cplusplus
/* Neither struct has a `size` field, so both sides pin their layouts (here,
 * and crates/core/src/model_load.rs's mirror test). */
static_assert(sizeof(struct ignis_model_reservations) == 88 &&
                  offsetof(struct ignis_model_reservations, trellis_workspace_bytes) == 56 &&
                  offsetof(struct ignis_model_reservations, trellis_dense_bytes) == 64 &&
                  offsetof(struct ignis_model_reservations, tma_descriptor_bytes) == 72 &&
                  offsetof(struct ignis_model_reservations, mixed_graphs_bytes) == 80,
              "ignis_model_reservations drifted from crates/core/src/model_load.rs IgnisModelReservations");
static_assert(sizeof(struct ignis_model_stats) == 120 && offsetof(struct ignis_model_stats, reserved) == 24 &&
                  offsetof(struct ignis_model_stats, host_mapped_bytes) == 112,
              "ignis_model_stats drifted from crates/core/src/model_load.rs IgnisModelStats");
#endif

/* What `ignis_model_load` would reserve beside the weights for the same
 * arguments, without allocating anything (GitHub #210): the argument checks
 * and tensor binding run as they would for the load, so an invalid call
 * fails here with the load's own message. Only the descriptors of `tensors`
 * are read -- name, qtype, layout, shape, bytes -- never their data, so a
 * caller can plan before the weights are on the device and pass null
 * pointers for `qdata`, `qhigh` and `scales`.
 *
 * Returns 0 and fills `*out` on success, -1 otherwise (see
 * ignis_model_last_error). */
int32_t ignis_model_plan_reservations(const struct ignis_bound_tensor *tensors, uint64_t count,
                                      const struct ignis_topology *topology,
                                      uint32_t prefill_chunk_tokens, uint32_t max_context_tokens,
                                      int32_t kv_format,
                                      const struct ignis_model_load_options *options,
                                      struct ignis_model_reservations *out);

/* GitHub #557: the item bound a load of the same arguments would hold
 * (ignis_model_vision_item_max_tokens), without allocating anything, as
 * `ignis_model_plan_reservations` plans: 0 without vision. On Flash-Next it
 * is what the plan's VRAM report names when the prefill scratch and the
 * expert staging ring hold a smaller item than the one asked for (ADR 0087).
 * GitHub #558: `staging_ring_bytes` is the expert staging ring the plan
 * places (0 on a card that holds every expert, which stages nothing), which
 * the load reads off its residency instead; the 27B, whose encode has its
 * own share of the scratch, is refused one.
 *
 * Returns 0 and fills `*out_tokens` on success, -1 otherwise (see
 * ignis_model_last_error). */
int32_t ignis_model_plan_vision_item_max_tokens(const struct ignis_bound_tensor *tensors, uint64_t count,
                                                const struct ignis_topology *topology,
                                                uint32_t prefill_chunk_tokens, uint32_t max_context_tokens,
                                                int32_t kv_format,
                                                const struct ignis_model_load_options *options,
                                                uint64_t staging_ring_bytes, uint32_t *out_tokens);

/* Build the leaf's per-layer weight structures from `tensors` (`count`
 * entries) against `topology`. `prefill_chunk_tokens` is the widest prefill
 * chunk the caller will ever hand `ignis_program_prefill` (P2-01, GitHub
 * #83): the load reserves the program's scratch arena once, sized for a
 * chunk of that width across every decoder layer's transient allocations
 * plus each vendored op's own workspace-capacity query over the token
 * interval [1, prefill_chunk_tokens], under the widest compute policy each
 * weight's own qtype admits (AllowA4 for NVFP4, A16Only for the real
 * artifact's few BF16 exception arms) -- so enabling AllowA4 for a weight
 * that already admits it changes no reservation. Must be a nonzero multiple
 * of 128. `max_context_tokens` is
 * the largest single-sequence KV reservation the caller's sequence-state
 * pool will ever build (mirrors `ignis_seq_pool_spec::max_context_tokens`,
 * ignis_seq.h): the reservation sizes the GQA attention workspace for the
 * worst-case visible-key count. Must be positive and at least
 * `prefill_chunk_tokens` (a chunk wider than the sequence pool's own
 * context bound could never be prefilled anyway).
 *
 * `kv_format` (one of `enum ignis_kv_format`, ignis_seq.h) is the KV
 * storage format every sequence pool used with this handle will be built in
 * (P4-05, GitHub #123). It is a load argument rather than something read off
 * the pool because the GQA attention workspace is part of the scratch
 * reservation above and its size depends on the format: the hq-e8-2b prompt
 * route materializes the envelope's visible history into two rotated-frame
 * BF16 scratch planes, which BF16's own prompt route has no counterpart for.
 * A pool whose format differs from this argument is refused by the layer
 * entry points rather than run against an arena sized for the other format.
 *
 * `options` (NULL = no speculation) selects a speculative backend and its
 * draft window (P5-02, GitHub #150). Under IGNIS_SPECULATIVE_DFLASH2 the
 * `dflash2/*` tensors must be among `tensors` -- without the option they are
 * extra bound tensors like any other -- and the prefill scratch grows by the
 * drafter's context append over a chunk (the feature taps and their
 * projection). The drafter's window is per-sequence state, so it lives in
 * the sequence pool (`ignis_seq_pool_spec::speculative_backend`, P5-03,
 * GitHub #152), which must be built with the same backend; both are reported
 * by `ignis_program_stats`.
 *
 * Returns 0 and a handle in `*out_model` on success. Returns -1 (no model
 * produced; see ignis_model_last_error) on a null argument, a duplicate
 * name, a missing or extra bound tensor, a tensor whose shape does not
 * match the one `topology` implies, an inconsistent `topology` (an unknown
 * layer kind, a GDN layer count other than its GDN layer kinds',
 * `gdn_state_rows` other than `gdn_value_heads x gdn_head_dim`, a GDN head dim
 * or conv kernel the GDN ops do not run, an unknown family, a Flash-Next
 * block in a 27B topology), a Flash-Next load without its residency or with
 * a geometry its program does not run (GitHub #302), an invalid
 * `prefill_chunk_tokens` /
 * `max_context_tokens` / `kv_format` / `options`, or a chunk width whose
 * scratch reservation does not fit the device's free memory -- a load is
 * all-or-nothing. */
int32_t ignis_model_load(const struct ignis_bound_tensor *tensors, uint64_t count,
                          const struct ignis_topology *topology, uint32_t prefill_chunk_tokens,
                          uint32_t max_context_tokens, int32_t kv_format,
                          const struct ignis_model_load_options *options,
                          struct ignis_model **out_model);

/* Statistics of a loaded model. Returns 0 on success, -1 on a null
 * argument. */
int32_t ignis_model_stats(const struct ignis_model *model, struct ignis_model_stats *out_stats);

/* The gated delta net prefill route a loaded model runs (enum
 * ignis_gdn_prefill; the review of spec #503, GitHub #933): what the load
 * decided, which also sized the 27B's scratch. IGNIS_GDN_PREFILL_VENDORED
 * for NULL. */
uint32_t ignis_model_gdn_prefill(const struct ignis_model *model);

/* GitHub #949: 1 where a Qwen4-35B-A3B load of `option` (enum ignis_prefill_attention_pairs) on the current
 * device attends its listed prompt calls in pairs, 0 where one row at a time: the load's own choice (AUTO the
 * card's launch plan, the measurement switch IGNIS_FN_PROMPT_UNION winning where set, a card below compute
 * capability 12.0 one row at a time), asked before the load for its configuration line. */
int32_t ignis_model_prefill_attention_pairs_here(uint32_t option);

/* GitHub #971: the route a Qwen4-35B-A3B load of `option` (enum ignis_prefill_dense_activations) runs
 * its dense prompt products on, on the current device: IGNIS_PREFILL_DENSE_ACTIVATIONS_BF16, _FP8 or
 * _INT8, the load's own choice (AUTO and INT8_BELOW_12 by the card's compute capability), asked before
 * the load for its configuration line. BF16 for a code the load refuses. */
uint32_t ignis_model_prefill_dense_route_here(uint32_t option);

/* The attention route a loaded 27B's decode and verify rounds run (enum
 * ignis_hq_decode_attention; GitHub #572): what the load decided, which every
 * decode and verify graph captured on it holds. IGNIS_HQ_DECODE_ATTENTION_VENDORED
 * for NULL and for Flash-Next, whose attention is its own. */
uint32_t ignis_model_hq_decode_attention(const struct ignis_model *model);

/* The route a loaded 27B's extended rounds attend on (enum
 * ignis_extended_attention; GitHub #688): what the latest decode graph
 * capture decided, which every extended round runs from then on, replayed or
 * eager; before a load's first capture, what the switch unset decides.
 * IGNIS_EXTENDED_ATTENTION_NONE for NULL and for a load without an extended
 * round shape. */
uint32_t ignis_model_extended_attention(const struct ignis_model *model);

/* How a loaded 27B's extended rounds on ignis's route run their chunks (enum
 * ignis_extended_one_pass; GitHub #778): what the latest decode graph capture
 * decided, which every extended round runs from then on, replayed or eager;
 * before a load's first capture, what the switch unset decides.
 * IGNIS_EXTENDED_ONE_PASS_NONE for NULL, for a load without an extended round
 * shape and for one whose extended rounds take the vendored chunks. */
uint32_t ignis_model_extended_one_pass(const struct ignis_model *model);

/* The route a loaded 27B's MTP head runs its matrices on (enum
 * ignis_mtp_head_linear; GitHub #627): what the load decided, which every
 * graph captured on it holds. IGNIS_MTP_HEAD_LINEAR_NONE for NULL and for a
 * load without the head. */
uint32_t ignis_model_mtp_head_linear(const struct ignis_model *model);

/* The route a loaded 27B's prefill runs its MLP gate and up product on, and
 * the epilogue it runs (enum ignis_prefill_swiglu; GitHub #651, #653): what
 * the load decided.
 * IGNIS_PREFILL_SWIGLU_NONE for NULL and for a load whose prefill runs no W4A4
 * TMA product. */
uint32_t ignis_model_prefill_swiglu(const struct ignis_model *model);

/* The layout a loaded 27B's W4A4 prefill products read their activations in
 * (enum ignis_w4a4_activation_layout; GitHub #652): what the load decided.
 * IGNIS_W4A4_ACTIVATION_LAYOUT_NONE for NULL and for a load whose prefill
 * runs no W4A4 TMA product. */
uint32_t ignis_model_w4a4_activation_layout(const struct ignis_model *model);

/* GitHub #557: the most merged vision tokens one media item may hold on a
 * loaded model -- what its encoder's share of the scratch was sized for, and
 * what `ignis_media_encode` checks an item against. On the 27B the load's
 * `vision_item_max_tokens` within the envelope and the context. On
 * Flash-Next (ADR 0087) the largest item whose encode -- its workspace, and
 * under IGNIS_VISION_RESIDENCY_HOST the tower's staging slots -- fits the
 * prefill scratch and the expert staging ring (GitHub #558: idle between
 * forwards, ignis_residency.h), at most that bound: its encode takes no VRAM
 * of its own. 0 for NULL and without vision. */
uint32_t ignis_model_vision_item_max_tokens(const struct ignis_model *model);

/* The stream (a cudaStream_t) every step of a loaded model runs on, for work a caller orders after
 * the last step and before the next by queueing it there: Flash-Next's lending
 * (ignis_residency_lend, ignis_residency_hand_back). NULL for NULL. */
void *ignis_model_stream(const struct ignis_model *model);

/* Release a model handle. NULL is a no-op. */
void ignis_model_free(struct ignis_model *model);

/* The message from the most recent failing ignis_model_load call on this
 * thread (thread-local; overwritten by the next call; empty string if none
 * failed yet). Never NULL. */
const char *ignis_model_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* IGNIS_MODEL_H */
