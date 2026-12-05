/* ignis kernel leaf: the DFlash2 drafter's dimensions -- OURS (spec #810, GitHub #812).
 *
 * Two models have a DFlash2 drafter, Qwen3.8-27B and Qwen4-35B-A3B, and one build runs both: the
 * drafter's operations (kernel/src/dflash2_drafter.cu) take their sizes from the geometry the load
 * was given, which the loader fills from what the drafter's file says. A geometry no operation here
 * runs is refused by name when the model loads (`ignis_dflash2_check_geometry`), never run on
 * another drafter's kernels.
 */
#ifndef IGNIS_DFLASH2_H
#define IGNIS_DFLASH2_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The target layers a drafter reads: five on both drafters. */
#define IGNIS_DFLASH2_TAPS 5

/* What a drafter's file says of it; in comments, the field of the published config it is. A
 * zero-initialized one is no drafter's. What a tap holds is the target program's, not the file's.
 *
 * Rust binding: crates/core/src/dflash2_geometry.rs `Dflash2Geometry` (keep 1:1). */
struct ignis_dflash2_geometry {
  uint32_t layers;           /* num_hidden_layers */
  uint32_t hidden;           /* hidden_size: the target's too, whose embedding and head it shares */
  uint32_t vocab;            /* vocab_size, the target's too */
  uint32_t intermediate;     /* intermediate_size */
  uint32_t query_heads;      /* num_attention_heads */
  uint32_t kv_heads;         /* num_key_value_heads */
  uint32_t head_dim;         /* head_dim */
  uint32_t conv_taps;        /* dflash_config.conv_kernel_size */
  uint32_t conv_group_size;  /* dflash_config.conv_group_size */
  uint32_t selector_rank;    /* dflash_config.selector_rank */
  uint32_t selector_top_k;   /* dflash_config.selector_top_k */
  uint32_t max_draft_tokens; /* the most drafts a lane's round takes: block_size - 1 */
  uint32_t window_tokens;    /* sliding_window */
  uint32_t mask_token;       /* dflash_config.mask_token_id */
  uint32_t causal;           /* is_causal: 1 where a block's column attends no later column of it */
  uint32_t taps;             /* how many target_layer_ids there are */
  uint32_t tap_layers[IGNIS_DFLASH2_TAPS]; /* dflash_config.target_layer_ids, in the file's order */
  float rms_norm_eps;        /* rms_norm_eps */
  float rope_theta;          /* rope_theta */
};

/* Qwen3.8-27B's drafter (an initializer): its container states no config, only tensors, which the
 * load holds to these sizes one by one. */
#define IGNIS_DFLASH2_QWEN38_27B                                                                 \
  {5u, 5120u, 248320u, 17408u, 32u, 8u, 128u, 2u, 16u, 256u, 16u, 15u, 2048u, 248070u, 0u, 5u,   \
   {5u, 19u, 33u, 47u, 61u}, 1.0e-6f, 1.0e7f}

/* 0 when the drafter's operations run `geometry`, else -1 with the reason, which names the field.
 * Host only: reads no device state. */
int32_t ignis_dflash2_check_geometry(const struct ignis_dflash2_geometry *geometry);

/* Why the last check on this thread refused; "" after one that did not. */
const char *ignis_dflash2_last_error(void);

#ifdef __cplusplus
}

static_assert(sizeof(struct ignis_dflash2_geometry) == 92 &&
                  offsetof(struct ignis_dflash2_geometry, tap_layers) == 64 &&
                  offsetof(struct ignis_dflash2_geometry, rms_norm_eps) == 84,
              "ignis_dflash2_geometry drifted from crates/core/src/dflash2_geometry.rs Dflash2Geometry");
#endif

#endif /* IGNIS_DFLASH2_H */
