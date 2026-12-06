// ignis kernel leaf -- a DFlash2 drafter on Flash-Next's program (spec #810, GitHub #814; OURS,
// ADR 0043): Qwen4-35B-A3B's, the one model of the program that has one.
//
// The drafter's operations are the 27B's (kernel/src/dflash2_drafter.h), at the geometry its file
// states (kernel/include/ignis_dflash2.h). What this program adds is what they read of the model:
//
//   feature taps   one vector a tapped layer for every row of a call: the attention input of the
//                  program layer the load names for the tap (ignis_model_load_options::
//                  dflash2_attention_inputs) -- its hyper-connection read's mixed row, before
//                  attention. The forward copies them where the call's FeatureTaps point
//                  (flash_next_internal.h), device to device; a call without them copies nothing.
//   embedding      the target's token embedding, one unscaled row an id (fn_embed_one);
//   head           the target's bare lm_head, without the final hyper-connection mixer
//                  (fn_linear): the drafter's own final norm stands before it.
//
// When it runs:
//
//   prefill chunk  the chunk's rows at the span's last `window_tokens` positions (and none below the
//                  caller's drafter floor) are tapped, then appended into the lane's window
//                  (`append_chunk`); the window frontier moves to the chunk's end.
//   verify round   the pass taps every column of every lane; the commit appends each lane's
//                  committed columns and drafts the lane's next round from its new pending token at
//                  its new frontier (`append_and_propose`), as the MTP head does: the caller hands
//                  those drafts back as the next round's, having fetched their n-gram rows.
//   one-token      each lane's row is tapped and appended at its position (`append_lanes`), so a
//   round          round with no room for a verify round leaves no hole in the window.
//
// The window frontier (`ignis_seq::dflash2_position`) follows the sequence's. The window is a state
// section of the pool (GitHub #816, kernel/include/ignis_seq_sections.h), so every move of a sequence
// -- a prefix or a checkpoint claimed, a blob restored whole or a window at a time -- carries it and
// its frontier with it, and a moved lane drafts as it would have. A lane whose window trails its
// frontier is therefore a bug no path makes, still refused a verify round by name, never drafted from
// a stale window. A width whose round fits no draft in the row budget runs one-token rounds only,
// which keep the window whole (GitHub #815).

#pragma once

#include "flash_next_internal.h"

#include "ignis_dflash2.h"
#include "../dflash2_drafter.h"
#include "../model_internal.h"

#include "core/arena.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct ignis_seq_pool;

namespace ignis::flash_next {

struct FlashNextModel;

namespace dflash2 {

// A DFlash2 load's drafter state beside its weights (`ignis_model::dflash2`).
struct Drafter {
  ignis_dflash2_geometry geometry{};
  // The program layer whose attention input fills tap j, j < geometry.taps.
  std::array<int32_t, IGNIS_DFLASH2_TAPS> inputs{};
  // A round's taps, BF16 [rows][taps * hidden], lane-major as the round's rows: a verify pass's
  // columns, or a one-token round's lanes.
  std::unique_ptr<ninfer::DeviceBuffer> features;
  // What the commit's append reads, host-staged between the pass and the commit: each column's
  // position, I32 [lanes][k + 1].
  std::unique_ptr<ninfer::DeviceBuffer> append_positions;
  // A one-token round's append counts: 1 a lane, I32 [lanes], written at load.
  std::unique_ptr<ninfer::DeviceBuffer> ones;
  // GitHub #829: the chance the drafter states for each of the proposal's drafts, F32 [lanes][k]
  // as `round.drafts` (draft_chance.h): the share its candidate holds of the selector's
  // scores of the 16 at its column, after the draft the walk took before it.
  std::unique_ptr<ninfer::DeviceBuffer> chances;
  // The proposal's round: its anchors, base positions and valid columns (I32 [lanes] each,
  // host-staged with the positions above), its drafts out (I32 [lanes][k]) and its scratch. Its
  // lanes' window slots are the handle's `decode_graph_slots`, which the drafter reads as the
  // 27B's round does (I32 [lanes], staged with them).
  IgnisVerifyRound round;

  // Which tap reads the attention input of program layer `layer`, or -1.
  int32_t tap_at(int32_t layer) const;
  int32_t tap_width() const { return static_cast<int32_t>(geometry.taps * geometry.hidden); }
  // A call's sink over `rows`, its first `first_row` rows untapped.
  FeatureTaps sink(void *rows, int32_t first_row) const;
};

// Why a load of these options cannot draft with `geometry` on a model of `g`, or empty: a geometry
// no operation runs or not the model's, attention inputs missing, repeated or past the model's
// layers, or more drafts than the drafter proposes. GitHub #815: a width of the load's lanes whose
// round fits no draft in the row budget (window_for 0) is no refusal: it runs one-token rounds,
// which tap and append, so the drafter steps aside there and drafts once fewer lanes share the rows.
std::string refusal(const Geometry &g, const ignis_dflash2_geometry *geometry, const uint32_t *inputs,
                    uint32_t draft_tokens);

// Every device byte the drafter's rounds keep (ADR 0030), at the load's widest round.
struct Plan {
  std::size_t features = 0;  // a round's taps
  std::size_t staging = 0;   // positions, anchors, base positions, valid columns, drafts, ones, slots
  std::size_t scratch = 0;   // the drafter's forward or append (kernel/src/model.cu's arithmetic)
  std::size_t total() const { return features + staging + scratch; }
};
Plan plan(const ignis_dflash2_geometry &geometry, uint32_t decode_lanes, uint32_t draft_tokens, uint32_t row_budget);
// What a prefill chunk of `chunk` rows adds to the prefill scratch: its taps and their append.
std::size_t prefill_scratch_bytes(const ignis_dflash2_geometry &geometry, int32_t chunk);

// The drafter a load names, nothing allocated (bind_model): its geometry and attention inputs,
// which `refusal` accepted.
std::unique_ptr<Drafter> bind(const ignis_dflash2_geometry &geometry, const uint32_t *inputs);
// Allocates its buffers (finish_load), and the handle's `decode_graph_slots`. 0, or -1 and *error.
int32_t allocate(ignis_model &model, Drafter &drafter, uint32_t decode_lanes, uint32_t draft_tokens,
                 uint32_t row_budget, std::string *error);
// The bytes it holds, the handle's slots among them (ignis_model_stats).
std::size_t device_bytes(const ignis_model &model, const Drafter &drafter);

// The first position of a span of `num_tokens` from `span_start` whose taps reach the window: its
// last `window_tokens`, never below `drafter_floor` (the 27B's rule, kernel/src/step.cu).
uint64_t tap_from(uint64_t span_start, uint64_t num_tokens, uint64_t drafter_floor, uint64_t window_tokens);

// A prefill chunk's append: `count` tapped columns of `features` (BF16 [count][taps * hidden]) at
// positions `first_position` .. + count into the window lane `slot`. `host_scalars` is the caller's,
// kept alive until its synchronize (the count, the slot and the positions are copied from it).
// Allocates from `scratch` under the caller's scope.
int32_t append_chunk(ignis_model &model, ignis_seq_pool *pool, const void *features, int32_t count,
                     int32_t first_position, int32_t slot, std::vector<int32_t> &host_scalars,
                     ninfer::DeviceArena &scratch, cudaStream_t stream, std::string *error);

// A one-token round's append: each of `lanes` lanes' tapped row (`features`) at its position
// (`positions`, DEVICE [lanes], the round's) into its window (`slots`, DEVICE [lanes]). Graph-safe.
int32_t append_lanes(ignis_model &model, Drafter &drafter, ignis_seq_pool *pool, uint32_t lanes,
                     const int32_t *positions, const int32_t *slots, std::string *error);

// The commit's half: each lane's committed columns of the pass's taps (`commit`, DEVICE [lanes], the
// round's counts, of `window` + 1 columns a lane) into its window at the staged positions, then the
// next round's drafts from the staged anchors, base positions and valid columns into `round.drafts`,
// I32 [lanes][drafted], and their stated chances into `chances`. GitHub #829: `drafted` is the
// width's window, which a round at a narrower `window` drafts the next one at. Graph-safe.
int32_t append_and_propose(ignis_model &model, FlashNextModel &fn, ignis_seq_pool *pool, uint32_t lanes,
                           uint32_t window, uint32_t drafted, const int32_t *commit, std::string *error);

// A test's readout (kernel/include/ignis_dflash2_readout.h), eagerly: one lane at `slot` from
// `anchor` at `base`, `valid` live columns, at the load's window; `readout` receives what the
// selector read; the drafts are left in `round.drafts`. The caller synchronizes.
int32_t propose_one(ignis_model &model, FlashNextModel &fn, ignis_seq_pool *pool, int32_t anchor, int32_t base,
                    int32_t valid, int32_t slot, const Dflash2ProposalReadout *readout, std::string *error);

}  // namespace dflash2
}  // namespace ignis::flash_next
