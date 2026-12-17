// ignis kernel leaf -- the Flash-Next QSA sparse attention (spec flash-next/04, GitHub #302,
// slice S3): OURS (ADR 0043), no port claim. Above dense_threshold() visible tokens every query
// row attends only to the tokens its indexer selection lists (indexer.h); this is that
// attention, called by S2's fn_qsa_attention when the Selection is not dense, after its q/k
// norms and rope, and before its sigmoid gate and o_proj (coordinator, 2026-10-05: one gathered
// kernel for prefill rows and decode lanes). BF16 KV: attend after the call's K/V append (it reads
// the pages). hq-e8-2b KV: decode_listed_hq / decode_visible_hq BEFORE the append, with the call's
// own rows as fresh (see HqSource), then the append, then attend; a Qwen4-35B-A3B prompt call reads
// PromptRows instead (GitHub #891: decode_prompt_window_hq, the append, decode_prompt_far_hq,
// attend_prompt, whose Dense form shares each K/V tile between rows as S2's dense kernel does).
//
// The math is the checkpoint's attention restricted to the selected tokens (eager / sdpa with
// the indexer's mask): for query head h of row r, over the row's listed tokens j,
//   out[r][h] = sum_j softmax_j(q[r][h] . k[j][h / group] / sqrt(head_dim)) v[j][h / group].
//
// One CTA per (row, KV head, split): the group's 12 query heads (8 on Qwen4-35B-A3B) are the M
// of BF16 m16n8k16 tensor core tiles (padded to 16), the row's list is walked in 32-token tiles whose K and V rows are
// gathered by position through the block table, softmax runs online in fp32 (exp2, the 1/16
// scale folded in). Decode spreads a row's list over several splits and merges them in a second
// kernel; prefill rows run one split each (a call of fewer than 128 rows splits them on Flash-Next;
// on Qwen4-35B-A3B one split at any width past kOneRowSplitRows rows, GitHub #891). On Qwen4-35B-A3B
// a call of up to kOneRowSplitRows rows, and a verify call past them (heads.h's verify_launch_rows, GitHub #838), splits every row's list
// as a one-row call does, so a row's output has the bits of its own one-row call whatever else its
// round carries (GitHub #831); Flash-Next's split follows the call's rows until #826. Graph-safe: grids depend on the row count only, and each row's list length is read
// on the device.
//
// KV sources: the paged BF16 planes (ninfer page-major [head_dim][64][kv_heads][pages]), or a
// BF16 scratch the hq-e8-2b route decodes rows into: a decode call's listed rows (read by list
// index), or a prefill lane's visible rows once per layer (read by position).

#pragma once

#include "flash_next_internal.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace ignis::flash_next::sparse {

inline constexpr int32_t kHeadDim = 256;
inline constexpr int32_t kTileTokens = 32;
// GitHub #831: the widest call whose rows Qwen4-35B-A3B splits as one-row calls -- every decode round
// (qsa::kMaxDecodeLanes lanes) and every verify round of the default budget (verify::kDefaultRows) --
// the width up to which a round's linears take their decode-phase routes too (ADR 0056); a verify
// call past it splits so in launches of as many rows (heads.h's kVerifyLaunchRows, GitHub #838).
inline constexpr int32_t kOneRowSplitRows = 8;

using Status = const char *;

// Where a row's listed tokens' K and V rows are read from.
struct KvSource {
  enum class Mode : int32_t {
    // BF16 pages of one attention layer: element (page, head, offset, d) at
    // ((page * kv_heads + head) * 64 + offset) * head_dim + d; a lane's page table row is its slot's.
    Paged = 0,
    // BF16 [rows][selection_width][kv_heads][head_dim]: row r's i-th listed token at
    // r * selection_width + i (decode_listed_hq's output).
    ByIndex = 1,
    // BF16 [positions][kv_heads][head_dim] of the call's one lane, by absolute position
    // (decode_visible_hq's output).
    ByPosition = 2,
  };
  const __nv_bfloat16 *k = nullptr;
  const __nv_bfloat16 *v = nullptr;
  const int32_t *block_tables = nullptr;  // Paged only
  int32_t logical_pages = 0;              // Paged only
  int32_t kv_heads = 0;
  Mode mode = Mode::Paged;
  int32_t unused = 0;  // padding, written: every byte of a captured node is the call's (spec #954)
  // GitHub #986, ByIndex only: row r's i-th listed key's K and V rows are at index[r * selection_width + i] in
  // place of r * selection_width + i (decode_listed_hq's `index`), or null. The PerTile walk alone reads one.
  const int32_t *index = nullptr;
};
static_assert(std::has_unique_object_representations_v<KvSource>,
              "no padding in a launch argument: every byte of a captured node is the call's");

// hq-e8-2b K/V of one attention layer (ADR 0022), and where its rows are read EXACTLY instead of
// decoded -- the 27B's rules (vendored gqa_attention_*_hq), so the sparse route reads the same
// values as S2's dense hq route:
//   1. fresh: positions at or past the lane's first position in the call come from the call's own
//      BF16 K/V [rows][kv_heads][head_dim] (plain frame), when given. GitHub #838: on Qwen4-35B-A3B,
//      with the residual window given, a listed row reads as the one-row call at its own position
//      does: its call's earlier columns as the ring returns them (the append's rotation and BF16
//      rounding, then the un-rotation), its own plain, and its window (2.) ending at its own
//      position; Flash-Next's rows read every fresh row plain until #826. GitHub #891: a
//      Qwen4-35B-A3B prompt call's rows read so too, through PromptRows (below);
//   2. residual window: positions below kGqaHqSinkKeys, or in the recent window with their ring
//      bit set, come from the side planes (rotated frame, [slot][sink + recent][kv_heads]
//      [head_dim], ring words [slot][recent / 32]), when given. With fresh rows the window is the
//      kGqaHqRecentKeys BEFORE the call's first position, and the decode must run BEFORE the
//      call's append: the append writes the call's keys into the ring slots of keys
//      [first - recent, end - recent), which this would read as theirs (the vendored prompt route's
//      has_fresh rule, attend-first since #258). Without fresh rows the window is the call's last
//      kGqaHqRecentKeys, its own keys among them, read AFTER the append (the vendored decode rule);
//   3. otherwise the codec row (code plane [64][64][kv_heads][pages], metadata [8][64][...]),
//      decoded with the vendored hq_codec.cuh device functions (dither seed (head, position,
//      role), the engine sign diagonal).
// The output rows are in the PLAIN frame (rotated rows un-rotated once, rounded once to BF16), so
// attend is format-agnostic.
struct HqSource {
  const uint8_t *k_codes = nullptr, *k_meta = nullptr, *v_codes = nullptr, *v_meta = nullptr;
  const int32_t *block_tables = nullptr;
  int32_t logical_pages = 0;
  int32_t kv_heads = 0;
  const __nv_bfloat16 *fresh_k = nullptr, *fresh_v = nullptr;
  const __nv_bfloat16 *residual_k = nullptr, *residual_v = nullptr;
  const uint32_t *ring_valid = nullptr;
};
static_assert(std::has_unique_object_representations_v<HqSource>,
              "no padding in a launch argument: every byte of a captured node is the call's");

// Decode lanes: every listed token of every row into k/v [rows][selection_width][kv_heads][head_dim]
// (listed_hq_bytes each); `out` becomes the ByIndex source over them. Graph-safe. GitHub #986: with `index`
// (listed_index_bytes) on a call that shares_listed_rows, a lane's later column decodes no key its first
// column decodes the same way (the same source, read the same way): index[r][i] names the row of k/v that
// holds row r's i-th key, its own or its first column's, and `out` reads through it. The same bits a row
// reads; elsewhere `index` is not written.
Status decode_listed_hq(const Geometry &g, const HqSource &hq, const Batch &batch, const Selection &selection,
                        __nv_bfloat16 *k, __nv_bfloat16 *v, KvSource *out, cudaStream_t stream,
                        int32_t *index = nullptr);
std::size_t listed_hq_bytes(const Geometry &g, int32_t rows);
// GitHub #986: whether a call's later columns share the rows their lane's first column decodes: a
// Qwen4-35B-A3B verify call of several columns a lane. The index's bytes: 4 a listed key a row, on
// Qwen4-35B-A3B's geometry; none on Flash-Next's.
bool shares_listed_rows(const Geometry &g, const Batch &batch);
std::size_t listed_index_bytes(const Geometry &g, int32_t rows);

// Prefill (one lane, batch.max_visible exact): positions [0, batch.max_visible) into k/v
// [max_visible][kv_heads][head_dim] (visible_hq_bytes each: 1 KiB per position and role at
// Flash-Next's geometry, 256 MiB for both roles at 128K); `out` becomes the ByPosition source.
Status decode_visible_hq(const Geometry &g, const HqSource &hq, const Batch &batch, __nv_bfloat16 *k,
                         __nv_bfloat16 *v, KvSource *out, cudaStream_t stream);
std::size_t visible_hq_bytes(const Geometry &g, int32_t max_visible);

// GitHub #891: a Qwen4-35B-A3B prompt call's rows on hq-e8-2b, each key read as the decode row at the
// reading row's position reads it (decode_listed_hq's one-row rows, HqSource 1. and 2.), whichever
// call computed it, so a prompt's bits do not depend on where its chunks are cut (ADR 0056). Row q
// reads key p as
//   own     p == q: the call's own row, plain;
//   window  q - kGqaHqRecentKeys <= p < q: the call's own row through the append's rotation and
//           BF16 rounding (the ring's round trip); an earlier call's from the side planes where it
//           is a sink or its ring bit is set, else from the codec;
//   far     every older key: a sink from the side planes, every other from the codec.
// Flash-Next's prompt rows keep their rule (HqSource: the call's own rows plain, the window before
// its first position, the codec past it), its cuts moving its bits: its own fix, for the owner.
// The far and window rows, decoded once a call into one scratch per role, BF16
// [row][kv_heads][head_dim]: far, positions [0, end - kGqaHqRecentKeys) at row p; window, positions
// [w, end) at row window_row + p - w, w = max(0, first - kGqaHqRecentKeys). The own rows are the
// call's fresh ones, [first, end) at row p - first.
struct PromptRows {
  __nv_bfloat16 *k = nullptr, *v = nullptr;
  const __nv_bfloat16 *own_k = nullptr, *own_v = nullptr;
  const int32_t *positions = nullptr;  // DEVICE: the lane's first position
  int32_t window_row = 0;              // max(0, the call's max_visible - kGqaHqRecentKeys)
  int32_t unused = 0;  // padding, written: every byte of a captured node is the call's (spec #954)
};
static_assert(std::has_unique_object_representations_v<PromptRows>,
              "no padding in a launch argument: every byte of a captured node is the call's");

// Whether a call's rows read as PromptRows: a Qwen4-35B-A3B prefill call (one lane of several tokens,
// no verify records) on hq-e8-2b with the residual window, which every load's pool keeps; and, for
// the benches, while set_prompt_reads_as_decode is on (the default).
bool prompt_reads_as_decode(const Geometry &g, bool residual_window, const Batch &batch);
// For the benches (GitHub #891): off, a Qwen4-35B-A3B prompt call reads its rows by the rule of before.
void set_prompt_reads_as_decode(bool on);
// The bytes of one role's decoded rows a prefill call of `rows` rows and `max_visible` visible
// positions holds: Qwen4-35B-A3B's PromptRows, Flash-Next's visible rows (visible_hq_bytes).
std::size_t prompt_hq_bytes(const Geometry &g, int32_t rows, int32_t max_visible);
// Before the call's append (it rewrites the ring slots the window reads): the window rows into k/v
// (prompt_hq_bytes each), the call's rows `hq.fresh_k`/`fresh_v`, which `out` keeps as the own
// rows. A call's max_visible is at least its end. Graph-safe.
Status decode_prompt_window_hq(const Geometry &g, const HqSource &hq, const Batch &batch, __nv_bfloat16 *k,
                               __nv_bfloat16 *v, PromptRows *out, cudaStream_t stream);
// After the call's append (the codec rows of its own keys): the far rows. Graph-safe.
Status decode_prompt_far_hq(const Geometry &g, const HqSource &hq, const Batch &batch, const PromptRows &rows,
                            cudaStream_t stream);
// attend() on `rows`: each listed key gathered from the rows its reading row's position names, or,
// with a dense selection, every key up to the row's own. The Staged walk, one split a row at any
// width, so a row's attention is the same in a chunk of any width (a chunk of up to 8 rows takes the
// GEMV's projections, other K/V bits); the output gate is gate()'s. A dense selection takes the Dense
// form (PromptForm), a listed one, by `batch.prompt_union_rows` (GitHub #949: the load's, program.h
// prompt_union_switch, the card's plan unless the switch names a size), the Rows form of 4 or 8 rows where it
// names 4 or 8, the Union form of 2 (the pair walk) where it names 2, else the PerRow form.
Status attend_prompt(const Geometry &g, const PromptRows &rows, const Batch &batch, const __nv_bfloat16 *q,
                     const Selection &selection, __nv_bfloat16 *out, cudaStream_t stream);
// attend_prompt's forms, the two of a dense selection the same bits on any call (GitHub #891's follow-up: a
// prompt of up to 2,048 tokens shares its K/V tiles between rows again, as on S2's dense kernel, its
// reads #891's):
//   PerRow  a CTA of the Staged walk a (row, KV head), as on a listed selection (#891's route);
//   Dense   a CTA a KV head's 8 consecutive positions, a warp a pair of them (2k, 2k + 1) whose two
//           rows' 8 query heads fill the MMA's 16 rows, every warp of the CTA on the same K/V tile, as
//           S2's dense kernel shares its tiles. Each score and output element is the MMA element the
//           PerRow form computes for its row (the same operands in the same order; an element depends
//           on its A row, B column and accumulator only), and each softmax step the PerRow form's in
//           its order. Where a pair's rows read a key from different copies -- the first row's own
//           key (plain) that the second reads from the window, and the key kGqaHqRecentKeys before
//           the first row (the window's for it, the far rows' for the second) -- the warp runs those 8
//           keys' scores, or their 16 keys' P V step, once on each row's copies and keeps each row's
//           half.
//   Union   GitHub #949, a listed selection: a CTA a KV head's group of `group_rows` consecutive positions
//           (2, 4 or 8, from a multiple of it), whose rows' 8 query heads each fill 8 of the MMA's rows,
//           walking the union of their lists in 32-key tiles, so a key the group's rows list is gathered
//           once for all of them, and scored -inf for a row that does not list it. Each row's softmax
//           steps over the union's tiles: the same attention, other bits than the PerRow form's, but a
//           group with one row in the call walks that row's list's tiles and has the PerRow form's bits. A
//           group's bits depend on its rows' lists, so a call cut off a multiple of `group_rows` moves the
//           bits of the group it cuts; served cuts are on the 64-token grid, which every group size
//           divides. Groups of 2 are #932's pair walk: a merge of the two lists a tile ahead, a key the
//           rows read from different copies (the Dense form's two) an entry of its own. Groups of 4 and 8
//           merge their rows' lists by a bitmap of positions a tile ahead; a key the rows read from
//           different copies -- [lo - kGqaHqRecentKeys, hi - kGqaHqRecentKeys) (the window's for some, the
//           far rows' for others) and [lo, hi] (a row's own, the window's for the rows after it), lo and hi
//           the group's first and last rows in the call -- is walked last, an entry for each copy. A row
//           below union_first(g) (the dense threshold, down to that grid) takes the form a dense call
//           takes, Dense by default (set_dense_prompt_form): its list is every key up to its own
//           (indexer.h), and a cut there may make its call dense, so it keeps those bits in any call; which
//           rows those are the host reads from the call's max_visible less its rows, a prefill call's first
//           position (its max_visible is its end exactly). On a card of compute capability 12.0 or more
//           alone (kernel/src/full_rate.h: its MMA accumulates in fp32): elsewhere attend_prompt_form refuses
//           it by name, and a load never names it. A load's groups of 4 and 8 take the Rows form: the Union form
//           of 4 and 8 rows multiplies every union key for every row and measured slower than the pairs
//           (GitHub #949's no-go, kept for the benches and the tests).
//   Rows    GitHub #949, round 2, a listed selection: the Union form's groups of `group_rows` (2, 4 or 8) rows, a
//           group's union of keys gathered once into a ring of shared memory, but each row multiplies its own
//           keys alone, sixteen at a time on the MMA's M with its 8 query heads on the N, so no product falls on
//           a key the row does not list. Each row's softmax steps over its own keys in sixteens, which its
//           group's lists cut short where its keys sit too far apart in the ring: other bits than the PerRow
//           form's for every row, the same on any call that holds its group whole, so a cut on the 64-token grid
//           keeps them. The rows below union_first and the compute capability as the Union form.
// The PerRow form serves any selection, the Dense form a dense one, the Union and Rows forms a listed one.
enum class PromptForm : int32_t { PerRow = 0, Dense = 1, Union = 2, Rows = 3 };
Status attend_prompt_form(PromptForm form, const Geometry &g, const PromptRows &rows, const Batch &batch,
                          const __nv_bfloat16 *q, const Selection &selection, __nv_bfloat16 *out,
                          cudaStream_t stream, int32_t group_rows = 0);
// GitHub #949: the first position whose rows the Union form groups (qsa_sparse.h, PromptForm): the dense
// threshold down to the 64-token grid served cuts are on, 2,048 on Qwen4-35B-A3B.
int32_t union_first(const Geometry &g);
// GitHub #949: the rows a load's listed prompt calls group on the current card, its launch plan's (launch_plan.h
// sparse_union_rows: 2 the Union form's pair walk; never the Rows form, which a switch alone names); 1, one row at
// a time, below compute capability 12.0 (the full-rate rule).
int32_t union_rows_here();
// For the benches: the form attend_prompt takes on a dense selection (Dense, the default).
void set_dense_prompt_form(PromptForm form);
// For the tests (GitHub #949): the Rows form's units of the last wave in at most `parts` parts of the output
// dimensions (a power of two; 1, every unit whole; 0, the plan's, the default), so a test holds the parts to the
// whole units' bits.
void set_rows_tail_parts_cap(int32_t parts);
// For the benches (GitHub #949): the chunks of the Rows form's ring a row's warp holds at most (1 to the ring's
// chunks; 0, the plan's, the default).
void set_rows_hold(int32_t chunks);

// Everything a QSA layer call of `rows` rows (`tokens` per lane) needs from the arena for the
// sparse route and the hq decode, at the load's kv_format (enum ignis_kv_format): decode splits'
// partials, plus under hq-e8-2b both roles' decoded rows -- listed rows for a decode call
// (tokens == 1), the lane's visible rows up to max_visible for a prefill call (S2's dense hq
// prefill reads the same; prompt_hq_bytes's, GitHub #891). The plan sums the larger of its prefill
// and decode calls.
std::size_t scratch_bytes(const Geometry &g, int32_t kv_format, int32_t rows, int32_t tokens, int32_t max_visible);

// The geometry this kernel is written for (a model's of heads.h); anything else is refused by name.
Status check_geometry(const Geometry &g);

// Splits of a row's list a call of `rows` rows uses (1 for wide prefill calls): on Qwen4-35B-A3B a
// one-row call's up to kOneRowSplitRows rows, and at any rows in launches of `launch_rows`
// (GitHub #838: a verify call past them, heads.h's verify_launch_rows); past them, a call's rows (a
// prompt chunk's) one split each at any width, so a row's bits do not depend on its chunk's width
// (GitHub #891: a chunk of 9 to 127 rows split its rows' lists).
int32_t splits_for(const Geometry &g, int32_t rows, int32_t launch_rows = 0);

// How a call's CTAs walk their lists' 32-token tiles (GitHub #837). Both put the same K and V rows in
// the same shared-memory tiles and run the same instructions on them in the same order, so they give
// the same bits on any call:
//   PerTile  a tile's positions read, then its K and V rows gathered, then its MMAs and softmax, each
//            step waiting for the one before (a thread's gathers one at a time);
//   Staged   a tile's K and V rows copied asynchronously while the tile before it computes (its K
//            during that tile's softmax and P V, its V during its own S and softmax), every copy of a
//            tile in flight at once; one warp computes a tile's row offsets a tile ahead, from list
//            entries it read two tiles ahead.
// A prefill call wider than kOneRowSplitRows rows walks Staged: its CTAs walk a row's whole list (65
// tiles at full width), and PerTile's wait for each tile's gathers was most of their time. Every
// other call -- a decode or verify round, whose rows' lists are split over many CTAs of a few tiles
// each, or a prefill call of a one-row split -- walks PerTile.
enum class Walk : int32_t { PerTile = 0, Staged = 1 };
Walk walk_for(const Batch &batch);

// q: BF16 [rows][q_heads][head_dim] (normed, roped); out: BF16 [rows][q_heads][head_dim].
// selection must not be dense. `partials` holds splits_for > 1's partial results
// (partial_bytes; a verify call's at its verify_launch_rows), else may be null. With `gate` (QSA's qg, [rows][q_heads][2][head_dim], the gate
// its second half) a split call's combine also applies the attention's output gate, as qsa's gate
// op does (out = bf16(out * bf16(sigmoid(gate)))) -- GitHub #306, step 6; a call of one split
// refuses it. With `dependent` (GitHub #978) the PerTile walk is launched as a programmatic dependent of the
// kernel before it on the stream, which may write the K/V source's rows and nothing else this call reads, and
// the combine as the walk's.
Status attend(const Geometry &g, const KvSource &kv, const Batch &batch, const __nv_bfloat16 *q,
              const Selection &selection, __nv_bfloat16 *out, void *partials, cudaStream_t stream,
              const __nv_bfloat16 *gate = nullptr, bool dependent = false);
// attend() on a named walk instead of walk_for(batch)'s: the tests that hold the two walks to the
// same bits call both on one call.
Status attend_walk(Walk walk, const Geometry &g, const KvSource &kv, const Batch &batch, const __nv_bfloat16 *q,
                   const Selection &selection, __nv_bfloat16 *out, void *partials, cudaStream_t stream,
                   const __nv_bfloat16 *gate = nullptr, bool dependent = false);
std::size_t partial_bytes(const Geometry &g, int32_t rows, int32_t launch_rows = 0);

// GitHub #978: decode_listed_hq and attend in one launch before the combine, the rows decoded in the CTA that
// reads them: their bits. Before the call's append, as decode_listed_hq. Where every split is one tile
// (listed_hq_admits: Qwen4-35B-A3B's one-row split).
bool listed_hq_admits(const Geometry &g, const Batch &batch);
Status attend_listed_hq(const Geometry &g, const HqSource &hq, const Batch &batch, const __nv_bfloat16 *q,
                        const Selection &selection, __nv_bfloat16 *out, void *partials, cudaStream_t stream,
                        const __nv_bfloat16 *gate);

}  // namespace ignis::flash_next::sparse
