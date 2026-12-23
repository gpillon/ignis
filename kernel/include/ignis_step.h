/* ignis kernel leaf: the degenerate step ABI (ADR 0009, GitHub #54, P1-18).
 *
 * The program layer (ours, not vendored) runs the model's per-token pipeline
 * on top of the ADR 0010 vendored ops. `ignis_prefill` processes a token
 * span for one sequence starting at a position; `ignis_decode` runs one
 * round over a batch of current tokens (batch 1 today -- the array
 * parameter is present so a later batched decode round, G3, is a leaf
 * change only). Neither takes a sequence handle yet (P1-19 adds KV pages /
 * GDN slot / conv taps / position tracking); with every decoder layer
 * skipped there is no per-sequence state to own.
 *
 * `skip_layers` bypasses every decoder layer, running only embedding ->
 * final RMSNorm -> W8G32 output head -> argmax (the degenerate program this
 * ticket verifies). It is test-only: no production caller sets it to 0
 * (false) yet, because the GQA/GDN layer bodies do not exist yet
 * (P1-21/P1-22). Streams are internal to the leaf (owned by the model
 * handle, kernel/src/model_internal.h) -- no host activation pointer or
 * stream crosses this boundary.
 *
 * `ignis_program_prefill` takes a `struct ignis_prefill_options` (ADR 0016,
 * P2-02, GitHub #84): its default (chunked) route cuts a span into
 * `ignis_model_load`'s prefill-chunk-wide traversals; its per-token route
 * is the original per-token loop, retained test-only as a self-oracle.
 *
 * `ignis_sampling_params` grew real sampling (P3-03, GitHub #99): the
 * size-prefixed struct (ADR 0016) now carries temperature, top-k, top-p,
 * presence/frequency penalties and a seed alongside the original `greedy`
 * flag. Device-side sampling (`ninfer::ops::sample`, vendored per ADR 0010)
 * replaces `ninfer::ops::argmax` everywhere a token is chosen: greedy
 * (`greedy` nonzero, or `temperature <= 0`) is bit-identical to argmax by
 * that op's own contract, so this is not a behavior change for any existing
 * caller. `ignis_program_decode` takes one `ignis_sampling_params` per
 * sequence (an array parallel to `sequences`, capped at the load's decode
 * lanes, GitHub #336) because lanes sharing a decode round carry
 * independent temperatures, seeds and penalty histories; the other three
 * entry points keep a single sampling pointer (one sequence, or -- for
 * `ignis_prefill`/`ignis_decode` -- one degenerate step at a time). RNG is
 * counter-based (keyed by `seed` and the sequence's own position, not by
 * batch row), so a sequence's output depends only on its own seed, never on
 * which lanes shared its round. Presence/frequency penalties read and
 * update a per-sequence, per-vocab-entry count buffer that lives in the
 * sequence handle's pool slot (`kernel/include/ignis_seq_internal.h`) --
 * there is no separate persistent RNG state to carry, since the counter-based
 * generator needs none.
 *
 * Rust bindings: crates/core/src/step.rs (keep 1:1).
 */
#ifndef IGNIS_STEP_H
#define IGNIS_STEP_H

#include <stdint.h>

#include "ignis_model.h"
#include "ignis_seq.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Sampling parameters (ADR 0016's size-prefixed options struct; P3-03,
 * GitHub #99). `size` must be `sizeof(struct ignis_sampling_params)` -- the
 * leaf rejects a size it does not recognize, same rule as
 * `ignis_prefill_options`.
 *
 * `greedy` nonzero or `temperature <= 0` both select argmax (bit-identical
 * to G1's `ninfer::ops::argmax`, per the vendored sampler's own contract);
 * every other field is then unread. Otherwise: `top_k` <= 0 or > 19 keeps
 * the sampler's own top-20 cap; `top_p` disables at >= 1; `presence_penalty`
 * / `frequency_penalty` read this sequence's per-vocab-entry occurrence
 * count (zero when the leaf has no penalty state for the call, e.g. the
 * degenerate G1 entry points); `seed` plus the sequence's own logical
 * position key the counter-based RNG draw, independent of which other
 * sequences share the round or their arrival order. `min_p` is not
 * exposed at this ABI (disabled) -- not one of this ticket's six
 * parameters.
 *
 * P6-06 (GitHub #242, ADR 0034) appends the **permitted token set**, the
 * same way. `permitted_count` of 0 is today's unconstrained draw, bit for
 * bit. A nonzero count restricts this lane's draw to `permitted_ids` — at
 * most `IGNIS_MAX_PERMITTED_TOKENS`, each a valid vocabulary id, duplicates
 * allowed and harmless — by driving every other column of the lane's logits
 * out of reach before the sampler runs. It therefore *composes* with the
 * parameters above rather than replacing them: `greedy` takes the set's
 * argmax, a temperature draw is a draw from the set, `top_k`/`top_p` cut the
 * set further, and the penalties still read the sequence's own counts. No
 * logits cross this ABI for it, which is the whole reason it is here and not
 * in the host (ADR 0034).
 *
 * `ignis_program_prefill` and `ignis_program_decode` both read it, and they
 * have to: a decode round returns the successor the *previous* call made
 * ready, so the first token of a constrained run is the one the prefill
 * itself draws. A run of K constrained tokens is one prefill carrying the
 * first set and K-1 rounds carrying the rest. The degenerate `ignis_prefill`
 * / `ignis_decode` entry points reject a nonzero count rather than ignoring
 * it, because a constraint silently dropped is a wrong answer that looks
 * like a right one.
 *
 * P5-04 (GitHub #153) appends the verify round's per-lane inputs (ADR 0016:
 * a field append and a size bump, never a parameter). Both are read only by
 * a decode call whose `ignis_decode_options::speculative_window` is nonzero;
 * every other entry point ignores them (except `stop_ids` under a
 * `reasoning_close_id`, below). `remaining_tokens` is the lane's
 * remaining generation budget in tokens, counting the anchor this round
 * emits -- the round proposes at most `remaining_tokens - 1` drafts -- and 0
 * means no budget. `stop_ids` (caller-owned, `stop_id_count` entries, valid
 * for the call) cut the committed run at the first stop id inclusive: the
 * sequence's state never runs past the text the caller emits.
 *
 * GitHub #315 (ADR 0048) appends the **reasoning redirect**.
 * `reasoning_close_id` is the `</think>` id while this lane's reasoning block
 * is open as far as the caller knows, and -1 otherwise. Wherever the leaf
 * assigns the lane's successor -- the prefill's draw, a plain round's draw, a
 * verify round's next pending token -- a successor that is one of `stop_ids`
 * becomes `reasoning_close_id` while the block is open there, and a verify
 * round cuts its run *before* an accepted draft that is a stop id. A
 * `reasoning_close_id` the round commits (its anchor, or an accepted draft)
 * closes the block for the rest of the round; the anchor itself is never
 * redirected, since it was decided when it was drawn. So with a nonnegative
 * id every program entry point reads `stop_ids`, and -1 is the leaf as it
 * was, bit for bit (the cut: kernel/include/ignis_reasoning_redirect.h). The
 * degenerate `ignis_prefill` / `ignis_decode` refuse a nonnegative id, as
 * they refuse a permitted set.
 *
 * GitHub #1004 appends the **permitted temperature**. It never touches the
 * draw: it is what the probability a constrained lane reports beside its
 * draw (`out_permitted_prob`, `out_permitted_probs`) is read at, the set's
 * logits divided by it, so that a decision's digits soften or sharpen with
 * the rest of what it reports. 0 and 1 are the model's own share, computed
 * exactly as before the field existed; a lane with no set never reads it.
 *
 * GitHub #1001 appends the **measured token**. With `out_measured_share`
 * set, a prefill's own constrained draw (a nonzero `permitted_count`) also
 * writes there the share `measured_token` holds of the permitted ids and
 * itself -- counted once if the set names it -- read from the logits before
 * the mask, at `permitted_temperature`: what a token the draw may not take
 * would have weighed, beside the draw it did make. A constrained decode's
 * "no value" is measured so, whether or not its first step may draw it. The
 * draw, its token and its probability are the ones the call makes without
 * the field. NULL reads nothing and writes nothing, the leaf as before; a
 * decode round never reads either. */
/* The most ids one lane's permitted set may carry (P6-06, GitHub #242).
 * Ten digits and a handful of forced literals is what the constrained
 * decode needs; the cap is what lets the set live in a fixed per-lane
 * staging row instead of an allocation per round, and a larger set is
 * rejected rather than truncated. */
#define IGNIS_MAX_PERMITTED_TOKENS 32

struct ignis_sampling_params {
  uint32_t size;    /* sizeof(struct ignis_sampling_params) */
  int32_t greedy;   /* nonzero: argmax, ignoring every field below */
  float temperature;
  int32_t top_k;    /* an ignis extension over the OpenAI-compatible surface */
  float top_p;
  float presence_penalty;
  float frequency_penalty;
  uint64_t seed;
  uint32_t remaining_tokens; /* P5-04: this lane's budget, anchor included; 0 = none */
  uint32_t stop_id_count;    /* P5-04: entries in `stop_ids` (0: no stop id) */
  const int32_t *stop_ids;   /* P5-04: caller-owned; NULL when the count is 0 */
  uint32_t permitted_count;    /* P6-06: entries in `permitted_ids` (0: unconstrained) */
  const int32_t *permitted_ids; /* P6-06: caller-owned; NULL when the count is 0 */
  int32_t reasoning_close_id;  /* GitHub #315: `</think>` while the block is open; -1: none */
  float permitted_temperature; /* GitHub #1004: the permitted draw's probability's; 0 or 1: the model's own */
  int32_t measured_token;      /* GitHub #1001: read only with `out_measured_share` set */
  float *out_measured_share;   /* GitHub #1001: a prefill's constrained draw's; NULL: none */
};

/* The most decode lanes a load may ask for, and so the largest `batch_size`
 * `ignis_program_decode` can ever accept: the decode round's sampling
 * parameters and logical positions are staged in model-owned device buffers
 * at stable addresses (so a decode CUDA graph, P3-05/#102, can replay
 * reading them), sized once at model load. GitHub #336: a 27B load sizes
 * them, and every other round buffer, for its own
 * `ignis_model_load_options::decode_lanes` (0 = this many), captures the
 * decode graphs' exact widths 1..decode_lanes, and refuses a wider round. */
#define IGNIS_DECODE_MAX_BATCH 8

/* Which internal path ignis_program_prefill takes over a span's chunks
 * (ADR 0016, P2-02, GitHub #84). Chunked is the production route: the leaf
 * cuts the span into prefill-chunk-wide traversals and synchronizes once
 * per chunk. Per-token is retained test-only -- it is the G1 loop
 * unchanged (one traversal per token, one synchronization per layer) --
 * so the same prompt prefilled both ways is a self-oracle for the chunk
 * loop, the state carry across chunk boundaries and (from P2-03/P2-04
 * onward) the multi-token kernel routes. */
enum ignis_prefill_route {
  IGNIS_PREFILL_ROUTE_CHUNKED = 0,
  IGNIS_PREFILL_ROUTE_PER_TOKEN = 1,
};

/* The compute policy every NVFP4 projection dispatches under (ADR 0016).
 * `ENGINE_DEFAULT` is whatever policy the program layer's dispatch sites
 * use today; `A16_ONLY` forces the A16 route so a test can compare routes
 * on identical inputs. Turning the engine's own default to AllowA4 is
 * P2-03 (GitHub #63) -- until then both values dispatch identically. */
enum ignis_prefill_compute_policy {
  IGNIS_PREFILL_COMPUTE_POLICY_ENGINE_DEFAULT = 0,
  IGNIS_PREFILL_COMPUTE_POLICY_A16_ONLY = 1,
};

/* Extensible per-call options for ignis_program_prefill (ADR 0016). `size` must be
 * `sizeof(struct ignis_prefill_options)`; a NULL options pointer means the
 * production defaults (chunked route, engine default policy). A future
 * phase (G3 sampling, G4 snapshot controls) appends fields and bumps a new
 * recognized size -- it never adds a parameter or a `_ex` entry point. */
struct ignis_media_embedding;

struct ignis_prefill_options {
  uint32_t size;           /* sizeof(struct ignis_prefill_options) */
  int32_t route;           /* enum ignis_prefill_route */
  int32_t compute_policy;  /* enum ignis_prefill_compute_policy */
  /* GitHub #178: a span of a multimodal prompt (fields appended and the size
   * bumped -- one recognized size, ADR 0016: no compatibility wrapper is
   * kept). NULL `mrope_positions` is a text span, whose media fields must be
   * empty. Non-NULL -- a load with vision, the
   * chunked route -- it is the span's axis-major [3, num_tokens] positions,
   * which its GQA layers rotate at (MRoPE: pair i on axis i mod 3), and
   * `rope_delta` becomes the sequence's: every later decode round rotates at
   * `position + rope_delta`, while the position stays the KV index and the
   * sampler's key. `media` (or NULL) is an embedding from ignis_media_encode:
   * its columns `media_first_column ..` replace the embedded rows at the
   * `media_column_count` span-relative, strictly increasing
   * `media_scatter_indices`. */
  const int32_t *mrope_positions;
  int32_t rope_delta;
  uint32_t media_column_count;
  const struct ignis_media_embedding *media;
  const int32_t *media_scatter_indices;
  uint32_t media_first_column;
  /* P6-06 (GitHub #242): the drawn token's probability within this call's
   * permitted set, or NULL. 0 when the call declared no set. One float, not
   * a logits row -- the first digit of a constrained run is drawn here, and
   * its confidence has to come back with it (ADR 0034). */
  float *out_permitted_prob;
  /* GitHub #260 (ADR 0038): the attention readout, or none when
   * `attention_gqa_ordinal` is negative (or `out_attention_scores` NULL) --
   * a call that asks for none allocates nothing and launches nothing new.
   * Read on the span's last chunk, at its last position: query head
   * `attention_query_head` of GQA layer `attention_gqa_ordinal`, after its
   * norm and rotary embedding, dotted with the keys at absolute positions
   * [attention_key_begin, attention_key_begin + attention_key_count) exactly
   * as that layer's attention read them -- the cache's pages under BF16, the
   * prompt route's materialized planes under hq-e8-2b -- and scaled by
   * 1/sqrt(head_dim): one pre-softmax score per key into
   * `out_attention_scores` (host, `attention_key_count` floats). No full
   * attention row and no logits row crosses. `*out_attention_read` is set to
   * 1 when every score was written from those keys and to 0 when the keys
   * were not there to read (a small-T route, which materializes none; a span
   * past the history) -- the prefill itself still succeeds, and the caller fails the
   * question rather than answering from any other copy of the keys. GitHub
   * #1020 (ADR 0038): Qwen4-35B-A3B's program reads the same fields, its
   * "GQA layer" the ordinal among its attention layers; past 2,051 visible
   * keys a key the row's indexer did not list reads -inf, never a peak, and
   * -inf as a neighbour (kernel/src/flash_next/attention_readout.h).
   * Flash-Next's program refuses a readout. */
  int32_t attention_gqa_ordinal;
  int32_t attention_query_head;
  int64_t attention_key_begin;
  int64_t attention_key_count;
  float *out_attention_scores;
  int32_t *out_attention_read;
  /* GitHub #263 (ADR 0038): the head set read beside the attention readout,
   * or none when `attention_set_count` is 0 -- and then the readout arms its
   * one layer and launches what it launched before. Head `i` is query head
   * `attention_set_query_heads[i]` of GQA layer
   * `attention_set_gqa_ordinals[i]` (at most 384 heads); each GQA layer
   * holding one, and the readout's own, is armed and read the same way, in
   * one fused launch per layer. Head `i`'s argmax key over the span, skipping
   * the `attention_excluded_count` span-relative keys of
   * `attention_excluded` (at most 32; the fallback cells), lands in
   * `out_attention_set_argmax[i]` (host, span-relative, the larger index on a
   * tie). `*out_attention_read` is 1 only when every armed layer read: a
   * partial set is never reported. Needs the readout itself armed. */
  uint32_t attention_set_count;
  const int32_t *attention_set_gqa_ordinals;
  const int32_t *attention_set_query_heads;
  uint32_t attention_excluded_count;
  const int32_t *attention_excluded;
  int32_t *out_attention_set_argmax;
  /* GitHub #264 (ADR 0038): with the set, head `i`'s score at its own argmax
   * lands in `out_attention_set_peak[i]`, and the four scores around it in
   * `out_attention_set_neighbours[4 * i + 0..4]` -- the argmax's left, right,
   * up and down neighbours in the image grid, in that order, enough for the
   * host to read the peak's position *inside* its image cell.
   *
   * `attention_grid_cols` is that grid's columns: the span is walked
   * row-major, so the left neighbour of a key in column 0 does not exist and
   * is never the previous row's last key. A neighbour off the grid is written
   * as **NaN**, not as a sentinel score. The excluded keys are ordinary
   * neighbours: a head may not peak on one, but the score there is still the
   * attention's.
   *
   * Both are host arrays of `attention_set_count` and `4 *
   * attention_set_count` floats. Needs the set; NULL with a set is refused,
   * as is a zero `attention_grid_cols`. Appended fields only (ADR 0016). */
  uint32_t attention_grid_cols;
  float *out_attention_set_peak;
  float *out_attention_set_neighbours;
  /* A measurement readout (2026-09-24, the KLD against the BF16 checkpoint):
   * when non-NULL, the BF16 logits of **every** position of the span, host,
   * row-major `[num_tokens][vocab]` -- row `i` is the distribution of the
   * token after `token_ids[i]`, from the same final norm and output head the
   * last position's successor is drawn from, over the chunk's final residual.
   * Chunked route only; the per-token route refuses it. No serving path sets
   * it: a NULL costs nothing, and a set one adds the head over every column
   * in 32-column blocks inside the chunk's own scratch. */
  uint16_t *out_span_logits;
  /* GitHub #275 (ADR 0041): with the set, **every head's whole row** --
   * head `i`'s `q . k / sqrt(head_dim)` against each key of the span, before
   * any softmax, at `out_attention_set_rows[i * attention_key_count + k]`
   * (host, `attention_set_count * attention_key_count` floats) -- or NULL for
   * none. What a `locate` over a text state reads: its vote needs each head's
   * softmax mass per segment, which one key a head cannot say. At most
   * IGNIS_ATTENTION_MAX_ROW_HEADS heads, over at most the load's
   * `attention_text_max_keys` keys. With rows, `attention_grid_cols` may be
   * 0 and `out_attention_set_neighbours` NULL: a text span is no grid, and
   * then no neighbour is gathered. The set's argmax and peaks are still
   * written, and still say the set was read whole. Appended (ADR 0016). */
  float *out_attention_set_rows;
  /* GitHub #302: a Flash-Next span's n-gram table rows, host
   * `[num_tokens][16][90]` as ignis_core::ngram_table stages them (each
   * token's 16 heads' INT4 rows, flash-next-layout.md section 7.1) -- required on a
   * Flash-Next load, NULL on the 27B. */
  const uint8_t *ngram_rows;
  /* GitHub #315 (ADR 0048): set to 1 when the span's draw was redirected --
   * the sequence's pending token is `reasoning_close_id` in place of a drawn
   * stop id -- else 0. NULL asks for nothing. */
  int32_t *out_reasoning_redirected;
  /* GitHub #506: the drafter floor -- the first absolute position whose
   * feature taps a later DFlash2 drafter window reads, as the scheduler sees
   * the request: its earliest retained-image point at or past the span's end
   * (a prefix it publishes, its prompt checkpoint, its prompt's end) minus the
   * 2048-position window. On a load with the drafter the chunked route taps
   * the positions at or past the later of the span's last 2048 and this one;
   * a span wholly below it taps nothing, and the drafter window's frontier
   * still moves to the span's end, so every check on that frontier holds. 0
   * is the span rule alone, and what a NULL options pointer means. Unread on a
   * load without the drafter and on the per-token route. GitHub #974: a
   * Flash-Next program's chunk that taps nothing may run as a graph. */
  uint64_t drafter_floor;
  /* GitHub #519: the next prompt token -- the prompt's token right after this
   * span, or -1 on the prompt's last span, whose draw is the sequence's
   * pending token; -1 is what a NULL options pointer means, and every caller
   * sets it (0 is a real token id). With a token, nothing reads the span's
   * draw unless `keeps_draw`: the program runs no output head and samples
   * nothing over it, and leaves the sequence with no pending token. On
   * Flash-Next with MTP the head's entry at the span's last position is built
   * from this token (GitHub #520), as every other entry is from the span's
   * next id; on the prompt's last span, from the draw. (GitHub #564: an entry
   * whose token is an image placeholder embeds the column the trunk takes for
   * it -- for this token, the media's next column when the span ends inside
   * its item and this token is the same placeholder id.) Such a span asks for
   * no logits (`out_logits`, `out_span_logits`), no permitted set, no
   * reasoning redirect and no attention readout, and runs the chunked route:
   * the call is refused otherwise. A token outside the vocabulary is refused
   * too. */
  int32_t next_prompt_token;
  /* GitHub #520: nonzero when a prefix image or a prompt checkpoint retains
   * the state after this span: the span then draws with a next prompt token
   * too, as the prompt's last span does, and leaves the draw as the pending
   * token the image carries; the next prompt token still builds Flash-Next's
   * MTP entry. 0 under NULL options; the prompt's last span draws either
   * way. */
  int32_t keeps_draw;
  /* GitHub #287 (ADR 0089): nonzero on the prompt's last span of a request
   * held to a grammar, whose host checks the span's draw and may repair it
   * (ignis_program_repair): the draw's logits row is then kept in the decode
   * logits' column of the sequence's slot. 0 keeps none, and a repair of the
   * draw is refused: a prefill for any other request does no device work for
   * it. 0 under NULL options. Unread on the per-token route, which keeps
   * none. GitHub #1006: the Flash-Next program (Qwen4-35B-A3B's) keeps it
   * the same way, in a column of its own decode logits. */
  int32_t keeps_scores;
  /* GitHub #620: a measurement readout beside the MTP head -- when non-NULL,
   * on a 27B load built for the head, the target's post-final-norm hidden of
   * **every** position of the span, host BF16 `[num_tokens][hidden]`: what
   * the head's rows read (row `i` is the hidden the head's entry at the
   * span's position `i` is built from). No serving path sets it; NULL costs
   * nothing, and a load without the head refuses a set one. */
  uint16_t *out_span_hidden;
  /* GitHub #624: the three axes the position before a multimodal span
   * rotated at -- the prompt's `mrope_positions` column at the span's start
   * less one, temporal, height, width -- or NULL. On a 27B load built for the
   * MTP head, a multimodal span that continues a sequence (start past 0: a
   * scheduler chunk after the first, a claimant of a prefix that ends inside
   * an image, a later turn)
   * needs it: the head's row at that position is built from the span's first
   * token and rotates where the target's hidden there did, which no later
   * span's own positions say. Refused NULL there; unread on a span starting
   * at 0, on a text span and on every other load. */
  const int32_t *mrope_previous;
  /* GitHub #951: the tokens of the sequence's next span, if the caller sends
   * it next, as it would cut it now (a solo read's next width, the prompt's
   * publish point), or 0 for none known: a hint, never a promise. A
   * Flash-Next program whose span has more of its prompt after it readies
   * that span's prompt chunk graph while the card runs this one
   * (kernel/src/flash_next/prefill_graph.h); with 0, the span of this one's
   * width when this one is of the load's widest. Unread on every other load.
   * Appended at the end: the struct grew by a uint32 and its tail padding. */
  uint32_t next_span_tokens;
};

#ifdef __cplusplus
/* Beside the `size` check, both sides pin the layout (here, and
 * crates/core/src/step_abi.rs's mirror test, on CPU): GitHub #520's
 * `keeps_draw` filled the tail padding after `next_prompt_token`, so the size
 * alone no longer tells that layout from the one before it; GitHub #287's
 * `keeps_scores` follows it, GitHub #620's `out_span_hidden` them,
 * GitHub #624's `mrope_previous` that, and GitHub #951's `next_span_tokens`
 * that. */
static_assert(sizeof(struct ignis_prefill_options) == 256 &&
                  offsetof(struct ignis_prefill_options, next_span_tokens) == 248 &&
                  offsetof(struct ignis_prefill_options, drafter_floor) == 208 &&
                  offsetof(struct ignis_prefill_options, next_prompt_token) == 216 &&
                  offsetof(struct ignis_prefill_options, keeps_draw) == 220 &&
                  offsetof(struct ignis_prefill_options, keeps_scores) == 224 &&
                  offsetof(struct ignis_prefill_options, out_span_hidden) == 232 &&
                  offsetof(struct ignis_prefill_options, mrope_previous) == 240,
              "ignis_prefill_options drifted from crates/core/src/step_abi.rs IgnisPrefillOptions");
#endif

/* The most heads a readout may bring whole rows back for (GitHub #275): the
 * load reserves the rows' room for this many over `attention_text_max_keys`
 * keys. */
#define IGNIS_ATTENTION_MAX_ROW_HEADS 32

/* The most span-relative keys a set's argmax may skip
 * (`attention_excluded_count`, the fallback cells; GitHub #263), carried as
 * launch arguments rather than memory. */
#define IGNIS_ATTENTION_MAX_EXCLUDED 32

/* The media encode step (GitHub #178): one media item's BF16 patch rows plus
 * its grid and host-computed encoder control, in; an opaque, leaf-owned,
 * device-resident embedding of `[hidden, patches / 4]` merged columns, out --
 * the 27-block vision encoder and 2x2 merger, run once per item. Host inputs
 * only, like token ids: every array is caller-owned and read during the call.
 *
 * `patches` is row-major `[t*h*w][3*2*16*16]` BF16 bits in 2x2 merge-block
 * order; `position_ids` `[2*P]` (every patch's row, then every patch's
 * column); `cu_seqlens` `[t+1]` segment bounds; `position_table_indices` /
 * `_weights` `[4*P]`, four bilinear corners per patch. `h` and `w` are even.
 *
 * The load's embedding pool (GitHub #243) holds as many embeddings at a time
 * as their columns fit. An item wider than the load's envelope is refused
 * with -1; an item that would fit an empty pool but not the free pages left
 * is refused with IGNIS_MEDIA_ENCODE_POOL_FULL, which says "release
 * something and call again" rather than "this can never work" -- the caller
 * owns the eviction policy, this side owns only the pages. The encoder runs
 * out of the load's scratch arena, which prefill steps share (GitHub #212),
 * so it is never called from inside one. Returns 0 and the handle, -1 (see
 * ignis_media_last_error) on a load without vision or any invalid input, or
 * IGNIS_MEDIA_ENCODE_POOL_FULL. */

/* An embedding's width in merged columns per pool page (GitHub #243). One
 * page is this many `[hidden]` BF16 columns: 1,280 KiB at 5120 hidden, whose
 * 10,240-byte column keeps every page 256-aligned. */
#define IGNIS_MEDIA_EMBEDDING_PAGE_COLUMNS 128

/* ignis_media_encode: the item fits the pool but not the pages free right
 * now. Distinct from -1 because it is the only failure a caller can clear by
 * releasing another embedding and retrying. */
#define IGNIS_MEDIA_ENCODE_POOL_FULL (-2)
struct ignis_media_encode_input {
  uint32_t size; /* sizeof(struct ignis_media_encode_input) */
  uint32_t grid_t;
  uint32_t grid_h;
  uint32_t grid_w;
  const uint16_t *patches;
  const int32_t *position_ids;
  const int32_t *cu_seqlens;
  const int32_t *position_table_indices;
  const float *position_table_weights;
};

int32_t ignis_media_encode(struct ignis_model *model, const struct ignis_media_encode_input *input,
                           struct ignis_media_embedding **out_embedding);

/* The embedding's merged columns. 0 for NULL. */
uint32_t ignis_media_embedding_columns(const struct ignis_media_embedding *embedding);

/* GitHub #414: the embedding's `[hidden, columns]` BF16 columns, in column
 * order, copied into host `out`, whose `out_bytes` must be columns x hidden x
 * 2 -- wherever the vision residency put the pool. Synchronous. What lets a
 * test compare two loads' embeddings byte for byte. 0, or -1 with
 * ignis_media_last_error. */
int32_t ignis_media_embedding_read(const struct ignis_media_embedding *embedding, void *out,
                                   uint64_t out_bytes);

/* GitHub #557: read's inverse -- host `columns`, `columns_bytes` of them, a
 * whole number of the model's `[hidden]` BF16 columns in column order, placed
 * in the load's embedding pool as an embedding, where ignis_media_encode would
 * write the tower's. Synchronous. What lets a test drive a multimodal prefill
 * with columns it knows (a token's own embedding row over a placeholder, say)
 * on a load whose tower is not bound. 0 and the handle,
 * IGNIS_MEDIA_ENCODE_POOL_FULL as an encode's, or -1 with
 * ignis_media_last_error. Test-only: no serving path places columns; its one
 * caller is ignis-core's MediaEmbedding::place, which tests call. */
int32_t ignis_media_embedding_place(struct ignis_model *model, const void *columns, uint64_t columns_bytes,
                                    struct ignis_media_embedding **out_embedding);

/* Release an embedding, freeing the load's reservation for the next item.
 * NULL is a no-op; the model must still be live. */
void ignis_media_embedding_release(struct ignis_media_embedding *embedding);

/* The message from the most recent failing ignis_media_encode on this thread.
 * Never NULL. */
const char *ignis_media_last_error(void);

/* Prefill a token span for one sequence starting at `start_position`
 * (unread while `skip_layers` is set -- no RoPE/KV runs in the degenerate
 * program). Produces the span's last position's argmax id in
 * `*out_token_id` and, if `out_logits` is non-null, that position's full
 * vocab-length logits (promoted from the device's BF16 storage to host
 * `float`, caller-owned buffer of at least `vocab` entries). Returns 0 on
 * success, -1 on a null/invalid argument or a kernel error (see
 * ignis_step_last_error). */
int32_t ignis_prefill(struct ignis_model *model, const int32_t *token_ids, uint64_t num_tokens,
                       uint64_t start_position, int32_t skip_layers,
                       const struct ignis_sampling_params *sampling, int32_t *out_token_id,
                       float *out_logits);

/* One decode round over a batch of current tokens (`batch_size` entries, one
 * per sequence), producing one argmax id per sequence in `out_token_ids`
 * (`batch_size` entries) and, if `out_logits` is non-null, `batch_size *
 * vocab` logits (sequence `i`'s row at `out_logits + i * vocab`). Returns 0
 * on success, -1 on a null/invalid argument or a kernel error. */
int32_t ignis_decode(struct ignis_model *model, const int32_t *token_ids, uint64_t batch_size,
                      int32_t skip_layers, const struct ignis_sampling_params *sampling,
                      int32_t *out_token_ids, float *out_logits);

/* The message from the most recent failing ignis_prefill/ignis_decode call
 * on this thread (thread-local; overwritten by the next call; empty string
 * if none failed yet). Never NULL. */
const char *ignis_step_last_error(void);

/* GitHub #686 (spec #684): the most round shapes a 27B load builds, each a
 * verify round with its own window, buffers and graphs: GitHub #687, two, a
 * DFlash2 load's base shape and, past IGNIS_BASE_SHAPE_DRAFT_TOKENS drafts,
 * its extended shape. */
#define IGNIS_ROUND_SHAPES_MAX 2

/* GitHub #713 (spec #711): the mixes a mixed verify round takes, w extended
 * lanes beside n base lanes at 64 columns or fewer: (1,1)..(1,6),
 * (2,1)..(2,4), (3,1) and (3,2), in that order (kernel/src/round_layout.h
 * `kMixTable`). */
#define IGNIS_ROUND_MIXES 12

/* GitHub #714 (spec #711): why a round at a mix ran at the uniform choice
 * instead, where the latest capture asked for the mixed graphs and the mix has
 * none: `ignis_program_stats::mixed_fallback_rounds`' entries. */
enum ignis_mixed_fallback {
  /* The capture tried the mix's graphs and failed (its error is the capture's,
   * `ignis_decode_graph_last_error`). */
  IGNIS_MIXED_FALLBACK_CAPTURE_FAILED = 0,
  /* The capture made no graph of the mix: the load's lanes or its pool's GDN
   * slots do not hold it (kernel/src/mixed_graphs.h `planned`). */
  IGNIS_MIXED_FALLBACK_NOT_CAPTURED = 1,
};
#define IGNIS_MIXED_FALLBACK_REASONS 2

/* GitHub #686: one round shape's verify round, as `ignis_program_stats`
 * reports it: the shape's draft window (a round at it is `window + 1` columns
 * a lane); its verify graphs, their node counts and their copy nodes, and its
 * drafter append graphs, by exact width as the fields of the same names in
 * `ignis_program_stats` say; its own device buffers (its verify substrate and
 * its drafter round buffers, a share of the program's `vram_bytes`); and its
 * rounds that returned with their fold in flight.
 *
 * GitHub #687: and the most lanes a round at it runs, the widths its graphs
 * are captured at (1..lanes: a clear bit among them is a width whose capture
 * failed, whose rounds run eagerly); its verify rounds, and how many of them
 * ran eagerly, with no graph. An extended shape holds the base shape's
 * buffers and none of its own: its `vram_bytes` is 0. */
struct ignis_round_shape_stats {
  uint32_t window;
  uint32_t verify_graph_ready_mask;
  uint64_t vram_bytes;
  uint32_t verify_graph_nodes[IGNIS_DECODE_MAX_BATCH];
  uint32_t verify_graph_copy_nodes[IGNIS_DECODE_MAX_BATCH];
  uint32_t drafter_append_graph_ready_mask;
  uint32_t lanes;
  uint64_t verify_folds_in_flight;
  uint64_t verify_rounds;
  uint64_t eager_verify_rounds;
  /* GitHub #712: entry w-1 the node count of the shape's drafter append graph
   * for exact width w; 0 for a width with no append graph. */
  uint32_t drafter_append_graph_nodes[IGNIS_DECODE_MAX_BATCH];
};

/* Runtime counters for the real program entry points.  `kernel_count` is
 * the number of program-layer dispatches in the latest step: the leaf's
 * stable, graph-independent dispatch counter, unaffected by whether that
 * step replayed a graph. For a decode round that is the model's layer
 * count, at every batch width and on either path (GitHub #111: the
 * round is one batch-wide traversal, so its dispatch count no longer scales
 * with the width -- it did before, one complete traversal per lane).
 * `graph_launches` (P3-05, GitHub #102) is the number of `cudaGraphLaunch`
 * calls the most recent `ignis_program_decode` call made -- 1 when it
 * replayed a captured decode graph, 0 when it enqueued the same traversal
 * directly (including every `ignis_program_prefill` call, which never
 * replays a graph). `decode_graph_ready_mask` has bit (w-1) set when a
 * decode graph for exact width w (1..the load's decode lanes, GitHub #336)
 * is captured and replayable; a clear bit means that width always falls
 * back to eager, and every bit past the lanes is clear. */
struct ignis_program_stats {
  uint64_t vram_bytes;
  uint64_t last_step_micros;
  uint64_t kernel_count;
  uint64_t graph_launches;
  uint32_t decode_graph_ready_mask;
  /* P5-04 (GitHub #153): bit (w-1) set when a *verify* graph for exact batch
   * width w is captured at the load's draft window. Always 0 on a load with
   * no window. GitHub #829: on a Flash-Next load with the DFlash2 drafter,
   * at every window from 1 to the width's. */
  uint32_t verify_graph_ready_mask;
  /* GitHub #572: entry w-1 is the node count of the 27B's decode graph and of
   * its verify graph for exact width w, as captured; 0 for a width with no
   * graph, and for Flash-Next, which captures its own. */
  uint32_t decode_graph_nodes[IGNIS_DECODE_MAX_BATCH];
  uint32_t verify_graph_nodes[IGNIS_DECODE_MAX_BATCH];
  /* GitHub #677: entry w-1 is how many of the decode graph's nodes for exact
   * width w are copies; 0 where `decode_graph_nodes` is. */
  uint32_t decode_graph_copy_nodes[IGNIS_DECODE_MAX_BATCH];
  /* GitHub #676: the verify rounds of this load that returned with their
   * fold in flight (the commit's device work still on the model's stream,
   * every later leaf call ordered behind it): a DFlash2 load's once a capture
   * has read IGNIS_DEFER_VERIFY unset or `1`; 0 on every other load. */
  uint64_t verify_folds_in_flight;
  /* GitHub #676: bit (w-1) set when the DFlash2 drafter's append after a
   * verify round's commit replays a graph the latest capture made at exact
   * width w; 0 under IGNIS_DEFER_VERIFY=0 and on every other load. */
  uint32_t drafter_append_graph_ready_mask;
  /* GitHub #680: the same for the verify graphs; 0 where `verify_graph_nodes`
   * is. */
  uint32_t verify_graph_copy_nodes[IGNIS_DECODE_MAX_BATCH];
  /* GitHub #681: where the 27B's GDN layers run their gating in the decode
   * and verify rounds, as the latest capture decided it from the card and
   * IGNIS_GDN_GATING: 0 on the round's chain, as before (also before a load's
   * first capture, and on Flash-Next), 1 on a branch of the graph beside the
   * input projection. */
  uint32_t gdn_gating;
  /* GitHub #686 (spec #684): the round shapes the load built -- 1 on a 27B
   * load with a draft window, its base shape (GitHub #687: 2 on a DFlash2
   * load past IGNIS_BASE_SHAPE_DRAFT_TOKENS drafts, with its extended shape);
   * 0 on one without and on Flash-Next, which keeps its own verify round --
   * and each one's verify round, the base shape first; an entry past
   * `round_shapes` is zero. The verify fields above are the base shape's,
   * `shapes[0]`'s. */
  uint32_t round_shapes;
  struct ignis_round_shape_stats shapes[IGNIS_ROUND_SHAPES_MAX];
  /* GitHub #713 (spec #711): entry m the node count of the verify graph and
   * of the drafter append graph of mix m (IGNIS_ROUND_MIXES' order) as the
   * latest capture made them where it asked for them (IGNIS_SHAPE_POLICY_MIXED
   * with IGNIS_MIXED_ROUNDS unset, or the switch at `1`; GitHub #714: every
   * mix the load holds, kernel/src/mixed_graphs.h `planned`); 0 for a mix with
   * no graph, where the capture asked for none, and on every load but a
   * DFlash2 load of two round shapes. */
  uint32_t mixed_verify_graph_nodes[IGNIS_ROUND_MIXES];
  uint32_t mixed_append_graph_nodes[IGNIS_ROUND_MIXES];
  /* GitHub #714 (spec #711): whether the latest capture asked for the mixed
   * graphs (`mixed`, or IGNIS_MIXED_ROUNDS=1); bit m set for a mix whose
   * graphs it tried and could not capture (a mix is its verify graph and,
   * where the rounds defer, its append graph: a failure of either leaves the
   * mix neither);
   * entry m the device memory mix m's graphs took, the free memory before its
   * capture less after it (0 for a mix with no graph; a capture after another
   * in one process may read less, where the driver reuses what the earlier
   * graphs left it); and the rounds at a mix
   * with no graph, after a capture that asked for them, that ran at the
   * uniform round shape `aggregate` would choose, by reason (enum
   * ignis_mixed_fallback). All 0 on every load but a DFlash2 load of two round
   * shapes. */
  uint32_t mixed_graphs_asked;
  uint32_t mixed_graph_failed_mask;
  uint64_t mixed_graph_bytes[IGNIS_ROUND_MIXES];
  uint64_t mixed_fallback_rounds[IGNIS_MIXED_FALLBACK_REASONS];
  /* GitHub #718 (spec #711): entry m the root nodes and the memset nodes of
   * mix m's verify graph and of its drafter append graph, as the latest
   * capture made them: one root and no memset node each under the mixed
   * graph's build (IGNIS_MIXED_GRAPH_BUILD unset or `1`), on every KV cache
   * format (GitHub #711: a BF16 cache's attention workspace zeroed by a
   * kernel); 0 for a mix with no graph. */
  uint32_t mixed_verify_graph_roots[IGNIS_ROUND_MIXES];
  uint32_t mixed_verify_graph_memset_nodes[IGNIS_ROUND_MIXES];
  uint32_t mixed_append_graph_roots[IGNIS_ROUND_MIXES];
  uint32_t mixed_append_graph_memset_nodes[IGNIS_ROUND_MIXES];
  /* GitHub #719 (spec #711): entry m the mixed rounds mix m has run on this load, from its graph or
   * eagerly (the seam's forced rounds); a round at a mix with no graph that ran at the uniform choice
   * is in `mixed_fallback_rounds`, not here. All 0 on every load but a DFlash2 load of two round
   * shapes. */
  uint64_t mixed_rounds[IGNIS_ROUND_MIXES];
};

#ifdef __cplusplus
/* GitHub #711: neither stats struct has a `size` field, so both sides pin
 * their layouts (here, and crates/core/src/step_abi.rs's mirror test, on
 * CPU): GitHub #712 appended each shape's append graph nodes, and GitHub
 * #713, #714, #718 and #719 the mixes' fields after every earlier one. */
static_assert(sizeof(struct ignis_round_shape_stats) == 144 &&
                  offsetof(struct ignis_round_shape_stats, verify_folds_in_flight) == 88 &&
                  offsetof(struct ignis_round_shape_stats, drafter_append_graph_nodes) == 112,
              "ignis_round_shape_stats layout moved: the Rust mirror (step_abi.rs) must move with it");
static_assert(sizeof(struct ignis_program_stats) == 984 &&
                  offsetof(struct ignis_program_stats, shapes) == 192 &&
                  offsetof(struct ignis_program_stats, mixed_verify_graph_nodes) == 480 &&
                  offsetof(struct ignis_program_stats, mixed_graphs_asked) == 576 &&
                  offsetof(struct ignis_program_stats, mixed_graph_bytes) == 584 &&
                  offsetof(struct ignis_program_stats, mixed_fallback_rounds) == 680 &&
                  offsetof(struct ignis_program_stats, mixed_verify_graph_roots) == 696 &&
                  offsetof(struct ignis_program_stats, mixed_append_graph_memset_nodes) == 840 &&
                  offsetof(struct ignis_program_stats, mixed_rounds) == 888,
              "ignis_program_stats layout moved: the Rust mirror (step_abi.rs) must move with it");
#endif

/* Captures one CUDA graph per exact decode batch width 1..the load's decode
 * lanes (P3-05, GitHub #102, ADR 0019; GitHub #336: IGNIS_DECODE_MAX_BATCH
 * unless the load asked for fewer). Called after `pool` is created and
 * before any concurrent `ignis_program_decode` call -- capture
 * is not thread-safe with replay. Every width is attempted independently: a
 * capture failure for one width is logged (see ignis_step_last_error for the
 * last one) and leaves that width's bit clear in `*out_ready_mask`, but does
 * not fail this call or any other width -- a decode round at a width whose
 * graph failed to capture always falls back to the eager per-lane loop, so
 * a capture failure degrades performance and never refuses service.
 * `*out_capture_micros`, if non-null, receives the wall-clock cost of this
 * call (every width's capture, sequentially) so the startup cost is
 * measured and reported, not assumed. Returns 0 unless `model` or `pool` is
 * null, or the measurement switch IGNIS_ROUND_TIMING names a value other
 * than `0` or `1`, or IGNIS_DECODE_GRAPH_COPIES one other than `1` or `wide`, or the
 * device cannot say its generation (in which case no width is attempted,
 * `*out_ready_mask` is left unset and ignis_decode_graph_last_error says
 * why).
 *
 * P5-04 (GitHub #153): on a load with a draft window this call also
 * captures one *verify* graph per exact width at that window, after the
 * decode graphs; a verify capture failure degrades that width to the eager
 * verify traversal, never refuses service, and is reported through
 * `ignis_program_stats::verify_graph_ready_mask` (the `*out_ready_mask` here
 * stays the decode graphs' own).
 *
 * GitHub #674: called again on the same load, with the same pool (a test
 * that flips a measurement switch read at capture), it destroys every graph
 * the earlier call captured and captures each width afresh. Each call reads
 * IGNIS_ROUND_TIMING: under `1` every replayed decode and verify round of
 * the 27B is timed on the GPU's clock (kernel/src/step.cu), and Flash-Next's
 * program counts how long the GPU works (`ignis_program_gpu_worked`).
 *
 * GitHub #677, #680: each call decides, from the card and
 * IGNIS_DECODE_GRAPH_COPIES, which widths' decode rounds and whether the
 * verify rounds run copy-free from then on, replayed or eager
 * (kernel/src/decode_graph_copies.h): on a card of compute capability 12
 * every width and the verify round unless the switch is `1`, the width-1
 * round alone under `wide`; the copying rounds of earlier releases on
 * every other card.
 * Flash-Next's graphs are its own.
 *
 * GitHub #676: each call also reads IGNIS_DEFER_VERIFY (`0` or `1`, unset
 * is `1`). Under `1` a DFlash2 load's verify rounds wait on the host only for
 * their accept and return with their commit's device work in flight
 * (kernel/src/verify_return.h), and this call captures the drafter's append
 * after the commit as one graph per width
 * (`ignis_program_stats::drafter_append_graph_ready_mask`, a failure
 * degrading that width to the eager append); under `0` they take earlier
 * releases' path. Any other value refuses the call like IGNIS_ROUND_TIMING's.
 * A load whose graphs were never captured takes earlier releases' path, as
 * under `0`.
 *
 * GitHub #681: each call also decides, from the card and IGNIS_GDN_GATING
 * (`chain` or `branch`; unset is `branch`), where each GDN
 * layer runs its gating in the decode and verify rounds from then on,
 * replayed or eager (kernel/src/gdn_gating_home.h): the home the switch
 * names on a card of compute capability 12, the round's chain on every other
 * (`ignis_program_stats::gdn_gating`). Any other value refuses the call like
 * IGNIS_ROUND_TIMING's, and so does a branch whose stream CUDA cannot make.
 *
 * GitHub #688: on a load with an extended round shape each call also reads
 * IGNIS_EXTENDED_ATTENTION (`ours` or `vendored`; unset is `ours`): the route
 * of every extended round's attention chunks from then on, replayed or eager
 * (kernel/src/extended_attention.h, `ignis_model_extended_attention`). Any
 * other value refuses the call like IGNIS_ROUND_TIMING's.
 *
 * GitHub #778: and IGNIS_EXTENDED_ONE_PASS (`1` or `0`; unset is `1`): on
 * ignis's route, whether every extended round from then on runs its two
 * chunks in one pass or one at a time, replayed or eager
 * (`ignis_model_extended_one_pass`). Any other value refuses the call like
 * IGNIS_ROUND_TIMING's. */
int32_t ignis_decode_graph_capture(struct ignis_model *model, struct ignis_seq_pool *pool,
                                   uint64_t *out_capture_micros, uint32_t *out_ready_mask);

/* The message from the most recent width whose capture failed inside the
 * latest ignis_decode_graph_capture call on this thread (its own channel,
 * separate from ignis_step_last_error -- each ABI surface owns its own).
 * Never NULL; empty if every width captured, or before the first call. */
const char *ignis_decode_graph_last_error(void);

/* GitHub #714 (spec #711) -- test-only, the seam a test fails one mix's
 * capture by; no serving caller calls it. The next ignis_decode_graph_capture
 * that asks for the mixed graphs fails the mix of `extended_lanes` extended
 * lanes beside `base_lanes` base lanes where it would capture it, as a capture
 * CUDA refused would (the mix has no graph, its bit is set in
 * `ignis_program_stats::mixed_graph_failed_mask`, the capture's error names
 * it), and then forgets the fault. 0 for a mix of IGNIS_ROUND_MIXES, a pair
 * that is none of them clearing the fault; -1 (ignis_decode_graph_last_error
 * says why) on a null model or a Flash-Next load. */
int32_t ignis_decode_graph_fail_mixed_capture(struct ignis_model *model, uint32_t extended_lanes,
                                              uint32_t base_lanes);

/* Run the complete 64-layer program for every token in a prompt span.  The
 * span starts exactly at `start_position`; it advances the sequence's KV,
 * GDN, convolution and position state once per token.  No token is emitted:
 * the greedy successor is retained on `seq` for ignis_program_decode.
 *
 * `options` selects the route and compute policy (ADR 0016, P2-02, GitHub
 * #84); NULL means the production defaults (chunked route). A non-null
 * `options->size` that this leaf does not recognize is rejected. Under the
 * default chunked route the span is cut into `ignis_model_load`'s
 * `prefill_chunk_tokens`-wide chunks internally -- the caller never needs
 * to know the chunk width -- and the leaf synchronizes its stream once per
 * chunk, not once per layer; a chunk that fails is reported with its span
 * offset and leaves `seq` at its pre-chunk position (KV pages, GDN slot,
 * conv taps, position and pending token all unchanged), so the caller's
 * retry path stays correct. The per-token route (test-only) is today's
 * unchanged per-token loop. After a chunked prefill, `seq`'s state is
 * exactly what the per-token route would have left.
 *
 * GitHub #302: on a Flash-Next load a chunk that fails does NOT leave `seq`
 * at its pre-chunk state -- its GDN, indexer and n-gram sections advance in
 * place layer by layer -- so the error says the sequence is not usable past
 * it, and the caller releases it (the request fails) rather than retrying.
 *
 * On a model loaded with IGNIS_SPECULATIVE_DFLASH2 (P5-03, GitHub #152) the
 * chunked route also taps the target's layer 5/19/33/47/61 outputs for the
 * span's last min(2048, num_tokens) positions into chunk-scoped scratch --
 * never persisted, never a state section -- and appends their projected
 * context to `seq`'s drafter window before each chunk's synchronize, leaving
 * the window's frontier at the span's end. `pool` must then have been built
 * with the same backend, and a plain model refuses a drafter pool: both are
 * rejected before any device work. The per-token route does not touch the
 * window.
 *
 * If `out_logits` is non-null, it receives the span's *last* position's
 * full vocab-length logits (promoted from the device's BF16 storage to host
 * `float`, caller-owned buffer of at least `vocab` entries) -- the same
 * position whose argmax becomes the successor `ignis_program_decode` will
 * first emit. Debug-only (GitHub #72: confirming a near-tie argmax flip on
 * the canary suite needs the real logits, not just the winning id); every
 * earlier position in the span still runs argmax-only, at no extra cost. */
int32_t ignis_program_prefill(struct ignis_model *model, struct ignis_seq_pool *pool,
                              struct ignis_seq *seq, const int32_t *token_ids,
                              uint64_t num_tokens, uint64_t start_position,
                              const struct ignis_sampling_params *sampling,
                              const struct ignis_prefill_options *options,
                              float *out_logits);

/* Per-call options for ignis_program_decode (ADR 0016; P5-04, GitHub #153,
 * spec 05). `size` must be `sizeof(struct ignis_decode_options)`; a NULL
 * pointer means the production defaults -- today's round, one token per
 * lane.
 *
 * `speculative_window == 0` is today's round. `speculative_window == k` runs
 * the verify round: it must equal the window the model was loaded with
 * (`ignis_model_load_options::draft_tokens`, the one the verify graphs were
 * captured at) -- any other value is rejected naming both, never padded.
 * GitHub #829: on Flash-Next's program the window is the one a round of
 * `batch_size` lanes runs at under the load's row budget, and on a load with
 * the DFlash2 drafter any narrower window from 1 up, whose own graphs the load
 * captured beside it: a round whose lanes verify fewer drafts carries fewer
 * columns.
 *
 * The drafts come through `drafts`, an internal seam this ticket fills from
 * a test's fake drafter and P5-05 fills from the DFlash2 drafter: host
 * `[batch_size][speculative_window]`, row-major, lane i's proposals in
 * order; `draft_counts[i]` (NULL: `speculative_window` for every lane) says
 * how many of lane i's entries are proposals. A NULL `drafts` proposes
 * nothing, so every lane runs at extent 0 -- a fallback step inside the same
 * round, one committed token, exactly what the round emits today.
 *
 * `out_committed_counts` (`batch_size` entries, required) receives how many
 * tokens lane i committed this round, 1..k+1; `out_token_ids` is then
 * `[batch_size][speculative_window + 1]` and lane i's committed run is its
 * first `out_committed_counts[i]` entries: the anchor (the successor the
 * prior round made ready) followed by the accepted drafts, cut at the first
 * stop id inclusive.
 *
 * P5-05 (GitHub #155): on a load with the DFlash2 drafter the leaf proposes
 * every lane's drafts itself, from the lane's own window, so `drafts` and
 * `draft_counts` must be NULL there; a lane's extent is then `min(k,
 * remaining_tokens - 1, remaining context - 1)`. After the commit the
 * committed columns' feature taps are appended to each lane's window; a lane
 * at extent 0 appends nothing. `out_extents` (`batch_size` entries, or
 * NULL) receives each lane's extent -- the drafts this round verified for
 * it, whichever side proposed them. */
struct ignis_decode_options {
  uint32_t size;               /* sizeof(struct ignis_decode_options) */
  uint32_t speculative_window; /* 0: today's round; k: the verify round at the load's window */
  const int32_t *drafts;       /* [batch_size][speculative_window], or NULL */
  const uint32_t *draft_counts; /* [batch_size], or NULL (every lane proposes the window) */
  int32_t *out_committed_counts; /* [batch_size]; required when speculative_window > 0 */
  uint32_t *out_extents;  /* [batch_size], or NULL: each lane's extent this round */
  /* P6-06 (GitHub #242): each lane's committed token's probability within its
   * own permitted set, or 0 for a lane that declared none. NULL asks for
   * nothing. One float per lane rather than a logits row -- see
   * `ignis_sampling_params::permitted_ids`. Filled only for the anchor, so a
   * verify round reports the anchor's and says nothing about its drafts. */
  float *out_permitted_probs; /* [batch_size], or NULL */
  /* GitHub #302: on a Flash-Next load, each lane's n-gram table rows for the
   * token this round consumes (its pending token), host `[batch_size][16]
   * [90]` -- required there, NULL on the 27B. GitHub #307: a Flash-Next
   * verify round's are every column's, `[batch_size][speculative_window + 1]
   * [16][90]`, hashed on the lane's context as if its anchor and drafts were
   * committed in order. */
  const uint8_t *ngram_rows;
  /* GitHub #307 (spec flash-next/07): on a Flash-Next load with the MTP
   * head, a verify round's drafts for each lane's NEXT round, made by the
   * head at the lane's new frontier: `[batch_size][speculative_window]`,
   * lane i's from i * speculative_window. The caller hands them back as that
   * round's `drafts` (they hold only while the lane stands where this round
   * left it). -1 on any other load. NULL asks for nothing. GitHub #814: a
   * DFlash2 load's drafter's too; GitHub #829: there `[batch_size][w]`, w the
   * window a round of `batch_size` lanes runs at on the load, whatever this
   * round's narrower window: the next round chooses how many it verifies. */
  int32_t *out_drafts;
  /* GitHub #315 (ADR 0048): per lane, 1 when this round redirected the lane's
   * successor -- its next pending token is `reasoning_close_id` in place of a
   * drawn stop id, which the lane's next round emits first -- else 0. Written
   * for every lane; NULL asks for nothing. */
  int32_t *out_reasoning_redirected; /* [batch_size], or NULL */
  /* A measurement's copy of the round's logits (GitHub #329 item 5, ADR
   * 0056) -- not a readout: the round still samples. When non-NULL, the
   * BF16 logits of every row the round's head produced, host, before the
   * draw or the accept reads them. A one-token round's are `[batch_size]
   * [vocab]` (row i: lane i's successor's distribution); a verify round's
   * `[batch_size][speculative_window + 1][vocab]` (row i * (k + 1) + j: the
   * distribution after lane i's column j -- its anchor at j = 0, its draft j
   * after, and past its extent the padding column, the anchor again).
   * Flash-Next loads only: the 27B refuses it, and so does a round with a
   * permitted set (its mask writes into the rows). No serving path sets it:
   * NULL costs nothing, a set one costs one copy before the round's synchronize. */
  uint16_t *out_logits;
  /* GitHub #267 -- test-only, the acceptance replay of recorded turns; no
   * serving caller sets it. Teacher forcing for a verify round: host
   * `[batch_size][speculative_window + 1]`, lane i's recorded tokens after
   * its anchor. The round runs its pass unchanged (the drafter's proposals,
   * every column's K/V, taps and records) and then, instead of the accept
   * kernel's verdict, lane i accepts the leading drafts equal to its forced
   * tokens (at most its extent) and takes the forced token after them as the
   * correction: the committed run is the recorded text, cut and committed as
   * any run is. That token is the run's successor, the sequence's pending
   * token, so it must be a vocabulary id; the pad -1 is taken only after a
   * recording that ends at a stop id, and leaves the sequence with no pending
   * token until a prefill gives it one (kernel/src/teacher_forcing.h). Under
   * the fixed draft only greedy lanes may be forced (the round draws
   * nothing). GitHub #577: under the sampled draft a sampling lane may be
   * forced too, on the device: its drafter drafts each recorded token that is
   * one of its candidates, and its accept takes it with probability
   * min(p, q) / p -- a live round's, and the live round's own verdict on a
   * recording of the lane's own rounds -- emitting the recorded token where
   * its run stops; that round runs eagerly, and every lane's successors up
   * to its extent are checked before the pass. On the 27B only a verify
   * round. GitHub #872: on a Flash-Next load without a drafter or a draft
   * vocabulary (a verify-only load, or one with no speculation), greedy lanes
   * only, its verify round takes the same verdict on the host after the pass
   * (`[batch_size][speculative_window + 1]`), and its plain round too
   * (`[batch_size][1]`: lane i's successor in place of its draw): the KLD
   * gate's writing route walks a held-out text through both. NULL: the
   * accept kernel decides, or the draw stands, as always. */
  const int32_t *forced_tokens; /* [batch_size][speculative_window + 1], or NULL */
  /* GitHub #590 (spec #287, ADR 0089): a **verify commit whose cut the host
   * decides**, for the lanes `host_cut_lanes` names (1; 0 for every other).
   * After the pass, and before anything is committed, the leaf hands
   * `host_cut` each such lane's run -- its anchor, then the drafts the target
   * accepted, `run_count` tokens -- and the host returns how many of them the
   * commit keeps, 1..run_count. The run is cut there as any run is
   * (ignis_reasoning_redirect.h): kept whole, its successor (the correction
   * or bonus token) is the lane's pending token as always; cut at `j`, the
   * draft at `run[j]` is. The first stop id and the reasoning redirect still
   * cut where they fall, so a host keep only ever shortens the run. A
   * check-first caller (a grammar) keeps the run up to its first **miss**, and
   * the miss waits as the pending token to be repaired.
   *
   * Such a lane's pending token keeps the scores it was drawn from -- the
   * verify logits' column the cut ended at -- so `ignis_program_repair` draws
   * it again from them, as a plain round's draw (the redirect's `</think>`
   * keeps none). Every other lane's round is the one it always was: no call,
   * no copy, no synchronize, and the round replays its verify graph as it
   * would without the host. `host_cut` is called on the calling thread,
   * synchronously, between the round's two synchronizes; it must not call
   * back into the leaf. A negative return, or one outside 1..run_count, fails
   * the round with every lane as it was. Only a verify round takes a host
   * cut: a plain round and a teacher-forced one refuse it. GitHub #994: the
   * Flash-Next program's verify round takes it too (Qwen4-35B-A3B's, either
   * drafter), and keeps the cut lane's column in its own decode logits, past
   * the columns an MTP head's commit writes again; there a host keep outside
   * 1..run_count fails the round as any of its failures does (release its
   * lanes). All three NULL: no host cut. GitHub #691: on a DFlash2
   * load of two round shapes the round takes the shape it would without the
   * host, and the run and the kept column are at that shape's stride. GitHub
   * #716: in a mixed round (`forced_lane_shapes`) each lane's at its own
   * group's, and `lane` is the caller's index whatever the lane's row. */
  const uint8_t *host_cut_lanes; /* [batch_size], or NULL */
  int32_t (*host_cut)(void *context, uint64_t lane, const int32_t *run, int32_t run_count);
  void *host_cut_context;
  /* GitHub #692 (spec #684) -- test-only, the numerical-class test of the
   * round shapes; no serving caller sets them. Both ride a teacher-forced
   * round (`forced_tokens`), which they need, on the 27B.
   *
   * `forced_shape_window`: the window of the round shape the round runs at
   * -- the load's draft window, or on a DFlash2 load of two shapes its base
   * shape's IGNIS_BASE_SHAPE_DRAFT_TOKENS -- whatever IGNIS_ROUND_SHAPE or a
   * rule would choose, so one load runs either shape on request; a window
   * that is no shape's, or a round of more lanes than that shape runs, is
   * refused. 0: the round's shape is chosen as any round's.
   *
   * `forced_drafts`: host `[batch_size][speculative_window]`, lane i's from
   * i * speculative_window, of which a round at a shape of window `k` reads
   * each lane's first `k`: the drafts the round verifies in place of its
   * drafter's, written over the proposal after the drafter's forward, so the
   * round's columns hold them and the forced tokens' verdict takes their
   * leading agreement with the recording (every one, where they are the
   * recording's). On a DFlash2 load, every lane greedy; such a round runs
   * eagerly (the verify graphs were captured without them, and a capture
   * refuses them). NULL: the drafter's proposals, as always. */
  const int32_t *forced_drafts; /* [batch_size][speculative_window], or NULL */
  uint32_t forced_shape_window; /* 0, or the window of the shape a teacher-forced round runs at */
  /* GitHub #689 (spec #684): receives the verify round's shape. GitHub #712
   * (spec #711): each lane's, `[batch_size]`: entry i 0 where lane i ran at
   * the base shape -- every lane of a load of one shape -- or 1 at the
   * extended shape of a DFlash2 load past IGNIS_BASE_SHAPE_DRAFT_TOKENS
   * drafts. NULL asks for nothing; a plain round, and Flash-Next's verify
   * round, write nothing. */
  uint32_t *out_lane_shapes;
  /* GitHub #690 (spec #684): receives how many of the verify round's lanes
   * asked the extended shape going into it, the asks its shape was chosen
   * from (kernel/src/round_shape.h `asks_extended`), before the round's
   * outcome moves them: 0 on a 27B load of one shape. NULL asks for nothing;
   * a plain round, and Flash-Next's verify round, write nothing. */
  uint32_t *out_shape_asks;
  /* GitHub #713 (spec #711) -- test-only, the seam that forces a round's mix
   * on a DFlash2 load of two round shapes; no serving caller sets it.
   * `[batch_size]`: 1 where lane i runs at the extended shape, 0 where it runs
   * at the base shape, whatever IGNIS_ROUND_SHAPE, the rule or the policy
   * would choose. Every lane at one shape is that uniform round (the extended
   * one at most its lanes); lanes at both are a mixed round of the mix
   * (w, n) they make, one of the twelve that fit 64 columns, its extended
   * lanes first in the round's rows (the caller's order within each group)
   * and every output written back at the caller's index: from its mix's
   * graphs where the latest capture made them (the shape policy `mixed`, or
   * IGNIS_MIXED_ROUNDS=1) and the round is not forced on the device; GitHub
   * #714: where the latest capture asked for the mixed graphs and made none
   * of the mix (its capture failed), at the uniform round shape `aggregate`
   * would choose for these lanes, counted by reason
   * (`ignis_program_stats::mixed_fallback_rounds`), never eagerly; where no
   * capture asked for them, eagerly, the reference a test holds the graphs
   * to. It rides a live or a
   * teacher-forced round (its forced tokens and drafts read at each lane's
   * own shape), GitHub #716: and a live one a host cut (`host_cut`); a load
   * of one shape, `forced_shape_window`, a window but
   * 15 and a pool without the base fold's spare slots refuse a mixed round by
   * name. NULL: the round's shape is
   * chosen as any round's. */
  const uint8_t *forced_lane_shapes;
  /* GitHub #829: on a Flash-Next load with the DFlash2 drafter, the chance
   * the drafter states for each of `out_drafts`' drafts, laid out as they
   * are: the share its candidate holds of the selector's scores of the
   * column's 16 candidates, after the draft before it
   * (kernel/src/flash_next/draft_chance.h), in (0, 1], or 0 where it scored
   * none. 0 on a Flash-Next load with another drafter; the 27B writes
   * nothing. NULL asks for nothing. */
  float *out_draft_chances;
};

#ifdef __cplusplus
/* Beside the `size` check, both sides pin the layout (here, and
 * crates/core/src/step_abi.rs's mirror test, on CPU): GitHub #267 appended
 * `forced_tokens` after every field the serving path sets, GitHub #590 the
 * host cut after it, GitHub #692 the forced drafts and shape after that,
 * GitHub #689 the round's shape after them (GitHub #712: each lane's),
 * GitHub #690 its asks, GitHub #713 the forced lane shapes and GitHub #829
 * the DFlash2 drafts' stated chances last. */
static_assert(sizeof(struct ignis_decode_options) == 160 &&
                  offsetof(struct ignis_decode_options, out_logits) == 72 &&
                  offsetof(struct ignis_decode_options, forced_tokens) == 80 &&
                  offsetof(struct ignis_decode_options, host_cut_lanes) == 88 &&
                  offsetof(struct ignis_decode_options, host_cut) == 96 &&
                  offsetof(struct ignis_decode_options, host_cut_context) == 104 &&
                  offsetof(struct ignis_decode_options, forced_drafts) == 112 &&
                  offsetof(struct ignis_decode_options, forced_shape_window) == 120 &&
                  offsetof(struct ignis_decode_options, out_lane_shapes) == 128 &&
                  offsetof(struct ignis_decode_options, out_shape_asks) == 136 &&
                  offsetof(struct ignis_decode_options, forced_lane_shapes) == 144 &&
                  offsetof(struct ignis_decode_options, out_draft_chances) == 152,
              "ignis_decode_options drifted from crates/core/src/step_abi.rs IgnisDecodeOptions");
#endif

/* GitHub #820: a Flash-Next round's n-gram rows, given when the round asks
 * for them (`ignis_program_decode_deferred`): `fill` writes the rows of every
 * row the call carries -- a plain round's lane, a verify round's column --
 * `[rows][ngram_heads][ngram_row_bytes]` as `ignis_decode_options::ngram_rows`
 * holds them, into `rows` (`bytes` long) and returns 0, or nonzero when it
 * has none. A round whose graph holds the n-gram gate asks after the graph's
 * launch, into the page-locked block the graph reads, and the graph waits for
 * them on the device for as long as the fill takes; any other round asks
 * before its staging copies. A fill that fails fails the round: after the
 * launch its lanes are not usable past it, as any failed round's. `fill` is
 * called once, on the calling thread, or for a prompt chunk that runs as a
 * graph on a CUDA driver thread while the calling thread launches it (GitHub
 * #961), and must make no CUDA call nor call back into the leaf. */
struct ignis_ngram_rows_source {
  uint32_t size;     /* sizeof(struct ignis_ngram_rows_source) */
  uint32_t reserved; /* 0 */
  int32_t (*fill)(void *context, uint8_t *rows, uint64_t bytes);
  void *context;
};

#ifdef __cplusplus
/* Both sides pin the layout (here, and crates/core/src/step_abi.rs's mirror
 * test, on CPU). */
static_assert(sizeof(struct ignis_ngram_rows_source) == 24 &&
                  offsetof(struct ignis_ngram_rows_source, fill) == 8 &&
                  offsetof(struct ignis_ngram_rows_source, context) == 16,
              "ignis_ngram_rows_source drifted from crates/core/src/step_abi.rs IgnisNgramRowsSource");
#endif

/* Complete one decode round for a batch of sequence handles.  Each output is
 * the successor made ready by prefill/the prior round; that token is
 * consumed before return to make the next successor ready.
 *
 * `sampling` is an array of `batch_size` entries parallel to `sequences`
 * (P3-03, GitHub #99): sequence `i` is sampled with `sampling[i]`, so lanes
 * sharing this round may carry independent temperatures, seeds and penalty
 * histories. `batch_size` must not exceed the load's decode lanes
 * (`ignis_model_load_options::decode_lanes`, GitHub #336). Returns
 * -1 (see ignis_step_last_error) on a null argument, an oversized batch, or
 * an unrecognized `sampling[i].size`.
 *
 * `options` (P5-04, GitHub #153; NULL = today's round) selects the verify
 * round -- see `struct ignis_decode_options`. With a window of k, lane i's
 * extent is `min(k, draft_counts[i], remaining_tokens - 1, remaining
 * context - 1)` draft columns beyond the anchor; the 64 layers traverse the
 * batch's `k+1` columns per lane once, with the GDN layers recording
 * ReplaySSM transitions instead of advancing and the GQA layers appending
 * every valid column; the vendored accept kernel (greedy, or the
 * distribution-preserving branch at temperature > 0, with its stateless RNG
 * keyed by seed, position and purpose) licenses the accepted prefix plus
 * one correction or bonus token; the run is cut at the first stop id; the
 * KV frontier moves to the committed length, the ReplaySSM fold rebuilds
 * each lane's GDN slot and conv taps from its committed records, and the
 * accepted final hidden state is kept for the drafter (P5-05). The round is
 * atomic as before: no lane's state advances unless the whole round
 * succeeds. With NULL options the width-1 path is today's, unchanged. */
int32_t ignis_program_decode(struct ignis_model *model, struct ignis_seq_pool *pool,
                             struct ignis_seq *const *sequences, uint64_t batch_size,
                             const struct ignis_sampling_params *sampling,
                             int32_t *out_token_ids,
                             const struct ignis_decode_options *options);

/* GitHub #820: `ignis_program_decode` on a Flash-Next load -- a plain round,
 * or a verify round with `speculative_window` -- its n-gram rows given by
 * `rows` (`struct ignis_ngram_rows_source`) in place of
 * `options->ngram_rows`, which must be NULL: the host gathers them while the
 * graph's first layers run when the round's graphs hold the n-gram gate. The
 * 27B, which has no n-gram rows, is refused. */
int32_t ignis_program_decode_deferred(struct ignis_model *model, struct ignis_seq_pool *pool,
                                      struct ignis_seq *const *sequences, uint64_t batch_size,
                                      const struct ignis_sampling_params *sampling,
                                      int32_t *out_token_ids,
                                      const struct ignis_decode_options *options,
                                      const struct ignis_ngram_rows_source *rows);

/* GitHub #837: `ignis_program_prefill` on a Flash-Next load, the span's n-gram
 * rows given by `rows` in place of `options->ngram_rows`, which must be NULL:
 * `fill` writes every row of the span (`[num_tokens][ngram_heads]
 * [ngram_row_bytes]`, as `ngram_rows` holds them) once, when the first
 * chunk's forward reaches the n-gram layer, so the host gathers them while
 * the card runs the embedding and the layers before it. A fill that fails fails that chunk after those
 * layers ran: the sequence is not usable past it, as after any failed chunk.
 * The 27B, which has no n-gram rows, is refused. */
int32_t ignis_program_prefill_deferred(struct ignis_model *model, struct ignis_seq_pool *pool,
                                       struct ignis_seq *seq, const int32_t *token_ids,
                                       uint64_t num_tokens, uint64_t start_position,
                                       const struct ignis_sampling_params *sampling,
                                       const struct ignis_prefill_options *options,
                                       float *out_logits,
                                       const struct ignis_ngram_rows_source *rows);

/* GitHub #820: whether every n-gram row a Flash-Next load's rounds read comes
 * from RAM -- the host's table holds the whole of it -- which the next
 * `ignis_decode_graph_capture` reads: such a load captures its round graphs
 * without the n-gram gate, its rounds staging their rows before the launch
 * as before the gate, since a gather from RAM is done before the round could
 * start; any other load, and one that never said, captures them with the
 * gate, which pays where rows are read from disk. The mapped hand-backs ride
 * the graphs either way. The 27B, which has no n-gram rows, is refused. */
int32_t ignis_flash_next_ngram_rows_in_ram(struct ignis_model *model, int32_t in_ram);

/* GitHub #820: what a Flash-Next load's round graphs hold, as its latest
 * `ignis_decode_graph_capture` made them: `out_flags` gets the
 * IGNIS_ROUND_GRAPHS_* bits. The 27B is refused. */
#define IGNIS_ROUND_GRAPHS_GATE 1u             /* the plain rounds' graphs hold the n-gram gate */
#define IGNIS_ROUND_GRAPHS_HAND_BACK 2u        /* and hand their draws back through mapped memory */
#define IGNIS_ROUND_GRAPHS_VERIFY_GATE 4u      /* a verify round's passes hold the gate */
#define IGNIS_ROUND_GRAPHS_VERIFY_HAND_BACK 8u /* and its pass and commit hand back */
int32_t ignis_flash_next_round_graphs(const struct ignis_model *model, uint32_t *out_flags);

/* GitHub #940: the prefill route a Flash-Next program load's routed experts
 * read a prompt chunk with, ignis_moe.h's IGNIS_MOE_PREFILL_*, into
 * `out_route`: W8A8 on Qwen4-35B-A3B's trellis experts, F16 on Flash-Next's
 * and on an NVFP4 file (whose experts have a prompt entry of their own), or
 * the one IGNIS_MOE_PREFILL named. The MTP head's own expert layer runs F16
 * whatever this says. The 27B is refused. */
int32_t ignis_flash_next_moe_prefill_route(const struct ignis_model *model, uint32_t *out_route);

/* GitHub #944 (spec #937): the activations a Flash-Next program load's prompt chunks feed their
 * dense FP8 matrices (`out_dense`), the shared expert (`out_shared`) and the hyper-connection mixes
 * (`out_hc`), as the load decided them from its options, the measurement switches and the card:
 * 0 BF16, 1 FP8, 2 INT8 each. The 27B is refused. */
int32_t ignis_flash_next_prompt_routes(const struct ignis_model *model, uint32_t *out_dense, uint32_t *out_shared,
                                       uint32_t *out_hc);

/* GitHub #878: a Flash-Next program load's prompt chunk graphs
 * (kernel/src/flash_next/prefill_graph.h). A chunk with no media, no rope
 * delta and no drafter taps runs its forward as one graph -- the same kernels
 * on the same arguments, so the same bits -- from a kept exec of its shape:
 * GitHub #951, the one readied for it while the card ran the chunk before it,
 * or one updated in place from its own capture; a chunk of a shape no kept
 * exec has runs eagerly, as before. On from the load. A chunk whose graph
 * fails runs eagerly, and so does every later chunk of the load
 * (`off_reason`). `on` 1 turns them on (forgetting a failure), 0 off, -1
 * leaves them, 2 turns them on checking each exec readied ahead against the
 * chunk's own capture (a test's: `ahead_checked`), 3 turns them on with each
 * launch returning only once the card has run its graph (a test's, GitHub
 * #961: a launch may wait, as one under a profiler does); `out`, when not NULL,
 * receives what they did since the load, before the change. The 27B is
 * refused. */
struct ignis_prefill_graph_stats {
  uint64_t graphed;           /* chunks whose forward ran as a graph */
  uint64_t instantiated;      /* execs instantiated */
  uint64_t updated;           /* execs updated in place from a chunk's capture */
  uint64_t failed;            /* chunks whose graph failed and that ran eagerly */
  uint64_t exec_bytes;        /* device memory the kept execs take (GitHub #951: their nodes at the most a node
                                 took at an instantiation) */
  uint64_t peak_exec_bytes;   /* the most the execs took of the card: what the driver took for them, which it
                                 keeps for later execs (GitHub #951), or the kept ones' at once if more */
  uint64_t capture_nanos;     /* host time: the captures */
  uint64_t update_nanos;      /* the updates in place */
  uint64_t instantiate_nanos; /* the instantiations */
  uint32_t on;                /* 1 while the load's chunks run as graphs */
  uint32_t slots;             /* the shapes kept, one exec each */
  char off_reason[256];       /* why a failed graph turned them off, NUL-terminated; empty while on */
  uint64_t eager;             /* GitHub #951: chunks whose forward ran eagerly, a failed graph's among them */
  /* GitHub #951: a chunk's exec readied ahead, while the card ran the chunk before it. */
  uint64_t ahead;             /* chunks launched from it, with no capture of their own */
  uint64_t ahead_missed;      /* execs readied ahead that the next call did not launch (another chunk came) */
  uint64_t ahead_nanos;       /* host time readying them (capture, update or instantiation, upload), beside the
                                 card's work; capture_nanos, update_nanos and instantiate_nanos are the rest's */
  uint64_t ahead_checked;     /* checking (a test's): chunks whose own capture was held to the exec readied */
  uint64_t ahead_mismatched;  /* ... and differed from it, the chunk running its own */
};
#ifdef __cplusplus
/* Both sides pin the layout (here, and crates/core/src/step_abi.rs's mirror
 * test, on CPU). */
static_assert(sizeof(struct ignis_prefill_graph_stats) == 384 &&
                  offsetof(struct ignis_prefill_graph_stats, on) == 72 &&
                  offsetof(struct ignis_prefill_graph_stats, off_reason) == 80 &&
                  offsetof(struct ignis_prefill_graph_stats, eager) == 336 &&
                  offsetof(struct ignis_prefill_graph_stats, ahead_mismatched) == 376,
              "ignis_prefill_graph_stats drifted from crates/core/src/step_abi.rs IgnisPrefillGraphStats");
#endif
int32_t ignis_flash_next_prefill_graphs(struct ignis_model *model, int32_t on, struct ignis_prefill_graph_stats *out);

/* GitHub #586 (spec #287): a **repair** of `seq`'s pending token, which the
 * next round consumes and the scheduler has not let it consume yet. The
 * position is drawn again from the scores the call that drew it kept,
 * restricted to `permitted_mask`, and the result **replaces**
 * the pending token: the next round consumes it exactly as if it had been
 * drawn. `*out_token_id` receives it. A check-first caller (a grammar)
 * checks each draw on the host and repairs only a miss.
 *
 * The mask is the permitted set's second form (the short form, at most
 * IGNIS_MAX_PERMITTED_TOKENS ids, stays for schedules and forced literals and
 * is refused here): host memory, `ceil(vocab / 64)` 64-bit words, column `v`
 * permitted when bit `v % 64` (least significant first) of word `v / 64` is
 * set. A mask that permits nothing, or a column past the vocabulary, is
 * refused. It only drives columns down; no logits cross this ABI (ADR 0034).
 *
 * Which draws keep their scores: a 27B prefill's draw whose options ask for it
 * (`ignis_prefill_options::keeps_scores`: its row is copied into the decode
 * logits' column of the sequence's slot, on a slot inside the load's decode
 * lanes) and a plain round's (its lane column, as the round
 * left it -- a lane the round masked with a short set keeps the masked row,
 * so a repair there draws from both sets' meeting). GitHub #590: and the
 * draw a verify round left pending on a lane whose commit the host cut
 * (`ignis_decode_options::host_cut`), from the verify logits' column the cut
 * ended at. Not another verify round's draw, nor a redirected one, nor that
 * of a sequence restored, cloned or claimed since: a repair of those is
 * refused. The scores last until a later round or prefill draw writes their
 * column (a verify round's: the next verify round, of either round shape on
 * a DFlash2 load of two, which share the verify logits, GitHub #691, or a
 * mixed round of both, GitHub #716), after
 * which a repair is
 * refused as well -- a caller repairs right after the call that drew, before
 * the next call on the model. GitHub #1006: on the Flash-Next program
 * (Qwen4-35B-A3B's) a prefill's draw and a plain round's keep their scores
 * as on the 27B, in columns of its own decode logits that each later round
 * or keeping prefill stamps as it writes them, a verify round every column;
 * a verify round's draw keeps none unless the host cut its lane's run
 * (GitHub #994), whose pending token keeps the column the cut ended at.
 *
 * `sampling` is the lane's own (`permitted_count` 0, `reasoning_close_id`
 * -1; stop ids and the budget are unread): greedy takes the mask's argmax
 * over the kept scores, lower id on a tie. Under a temperature the repair
 * draws with a random stream of its own (the sampler's RNG keyed by the
 * draw's position and a repair purpose), so the result follows the model's
 * distribution restricted to the mask, except for the sampler's top-k cut,
 * which here falls after the mask; the penalties read the counts the draw
 * read. Penalty counts stay right: a draw that counted its token has that
 * count taken back, and the repaired token is counted in its place, so the
 * position counts once. A second repair of the same position reads the same
 * scores. On any refusal or error the sequence is left as it was (a CUDA
 * failure while restoring the counts is named in the message). Returns 0 or
 * -1 (see ignis_step_last_error). */
int32_t ignis_program_repair(struct ignis_model *model, struct ignis_seq_pool *pool,
                             struct ignis_seq *seq, const struct ignis_sampling_params *sampling,
                             const uint64_t *permitted_mask, uint64_t permitted_mask_words,
                             int32_t *out_token_id);

/* Read program counters and allocated device footprint. */
int32_t ignis_program_stats(const struct ignis_model *model,
                            const struct ignis_seq_pool *pool,
                            struct ignis_program_stats *out_stats);

/* GitHub #811: how long the GPU has worked on this load's prompts and rounds,
 * in nanoseconds of its own clock, with no tracer: Flash-Next's program under
 * IGNIS_ROUND_TIMING=1, read at each `ignis_decode_graph_capture`, where it
 * starts from zero. 0 on any other load, and without the switch. */
uint64_t ignis_program_gpu_worked(const struct ignis_model *model);

/* GitHub #836: the graph launches of that program's rounds and the time
 * around them, by kind (0 a plain round's graph, 1 a verify round's pass, 2
 * its commit), in nanoseconds: on the GPU's clock, of its work, from the
 * round's first input copy to the graph's first node (`card`) and of it from
 * the copies' end (`staged`); on the host's, the input copies' calls
 * (`copies`), the launch's call (`call`) and the queue's flush after it
 * (`flush`); GitHub #867: on the GPU's clock, the whole piece of work the
 * launch was in, from the round's first input copy to its end (`worked`).
 * Counted from the same capture, under the same switch; zero otherwise. */
#define IGNIS_LAUNCH_KINDS 3
struct ignis_launch_wait {
  uint64_t launches[IGNIS_LAUNCH_KINDS];
  uint64_t card_nanos[IGNIS_LAUNCH_KINDS];
  uint64_t staged_nanos[IGNIS_LAUNCH_KINDS];
  uint64_t copies_nanos[IGNIS_LAUNCH_KINDS];
  uint64_t call_nanos[IGNIS_LAUNCH_KINDS];
  uint64_t flush_nanos[IGNIS_LAUNCH_KINDS];
  uint64_t worked_nanos[IGNIS_LAUNCH_KINDS];
};
#ifdef __cplusplus
/* Both sides pin the layout (here, and crates/core/src/step_abi.rs's mirror
 * test, on CPU). */
static_assert(sizeof(struct ignis_launch_wait) == 168 && offsetof(struct ignis_launch_wait, card_nanos) == 24 &&
                  offsetof(struct ignis_launch_wait, flush_nanos) == 120 &&
                  offsetof(struct ignis_launch_wait, worked_nanos) == 144,
              "ignis_launch_wait drifted from crates/core/src/step_abi.rs IgnisLaunchWait");
#endif
void ignis_program_launch_wait(const struct ignis_model *model, struct ignis_launch_wait *out);

#ifdef __cplusplus
}
#endif

#endif /* IGNIS_STEP_H */
