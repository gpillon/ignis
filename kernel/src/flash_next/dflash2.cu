// ignis kernel leaf -- a DFlash2 drafter on Flash-Next's program (spec #810, GitHub #814; OURS,
// ADR 0043). See dflash2.h.

#include "dflash2.h"

#include "draft_chance.h"
#include "embed_head.h"
#include "program.h"
#include "verify.h"

#include "ignis_seq_internal.h"
#include "../dflash2_geometry.h"
#include "../round_layout.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <exception>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace ignis::flash_next::dflash2 {

namespace {

std::size_t aligned(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

std::size_t i32s(std::size_t count) { return aligned(count * sizeof(int32_t)); }

// The widest round of the load: its columns (lanes x (k + 1)) and drafts (lanes x k), over its widths.
struct Widest {
  std::size_t columns = 0;
  std::size_t drafts = 0;
  std::size_t scratch = 0;
};

Widest widest(const ignis_dflash2_geometry &geometry, uint32_t decode_lanes, uint32_t draft_tokens,
              uint32_t row_budget) {
  Widest w;
  for (uint32_t lanes = 1; lanes <= decode_lanes; ++lanes) {
    const uint32_t k = verify::window_for(draft_tokens, row_budget, lanes);
    w.columns = std::max<std::size_t>(w.columns, static_cast<std::size_t>(lanes) * (k + 1));
    w.drafts = std::max<std::size_t>(w.drafts, static_cast<std::size_t>(lanes) * k);
    w.scratch = std::max(w.scratch, ignis_dflash2_round_scratch_bytes(geometry, static_cast<int32_t>(k), lanes));
  }
  return w;
}

// What the drafter reads of the program it drafts for: the target's embedding, one unscaled row an
// id, and its bare lm_head, over `arena` (which neither needs). GitHub #829: on a load with a draft
// vocabulary and `listed`, the head's candidates from the list's and the context rows alone
// (draft_vocab.h), their logits in `arena` where the whole head's would be.
Dflash2Target target_of(FlashNextModel &fn, ninfer::DeviceArena &arena, bool listed) {
  Dflash2Target target;
  target.embed = [&fn](const ninfer::Tensor &ids, ninfer::Tensor &embedded, cudaStream_t stream) {
    if (fn_embed_one(fn.g, fn.weights->embed, static_cast<const int32_t *>(ids.data), ids.ne[0], embedded.data,
                     stream) != 0) {
      throw std::runtime_error(std::string("the target's embedding: ") + fn_last_error());
    }
  };
  target.head = [&fn, &arena](const ninfer::Tensor &hidden, ninfer::Tensor &logits, cudaStream_t stream) {
    if (fn_linear(fn.weights->head, hidden.data, hidden.ne[1], logits.data, /*y_f32=*/false, arena, stream) != 0) {
      throw std::runtime_error(std::string("the target's lm_head: ") + fn_last_error());
    }
  };
  if (listed && fn.draft_vocab != nullptr) {
    target.candidates = [&fn, &arena](const ninfer::Tensor &hidden, ninfer::Tensor &ids, ninfer::Tensor &values,
                                      cudaStream_t stream) {
      const int32_t rows = hidden.ne[1];
      ninfer::Tensor logits = arena.alloc(ninfer::DType::BF16, {fn.g.vocab, rows, 1, 1});
      if (draft_vocab::top(*fn.draft_vocab, fn.weights->head, hidden.data, rows, ids.ne[0], logits.data,
                           static_cast<int32_t *>(ids.data), values.data, stream) != 0) {
        throw std::runtime_error(std::string("the target's head on the draft vocabulary: ") + fn_last_error());
      }
    };
  }
  return target;
}

// GitHub #829: the round's proposal, each draft's stated chance beside it (draft_chance.h)
// in `chances`, F32 laid out as the round's drafts.
void with_chances(Dflash2Target &target, float *chances) {
  target.chances = [chances](const ninfer::Tensor &scores, std::size_t first_draft, cudaStream_t stream) {
    const int32_t top_k = scores.ne[0];
    if (draft_chance::chances(static_cast<const float *>(scores.data), top_k, scores.ne[2], scores.ne[3],
                              chances + first_draft, stream) != 0) {
      throw std::runtime_error(std::string("the drafts' stated chances: ") + fn_last_error());
    }
  };
}

}  // namespace

int32_t Drafter::tap_at(int32_t layer) const {
  for (uint32_t j = 0; j < geometry.taps && j < IGNIS_DFLASH2_TAPS; ++j) {
    if (inputs[j] == layer) return static_cast<int32_t>(j);
  }
  return -1;
}

FeatureTaps Drafter::sink(void *rows, int32_t first_row) const {
  FeatureTaps taps;
  taps.rows = rows;
  taps.first_row = first_row;
  taps.taps = static_cast<int32_t>(geometry.taps);
  taps.layers = inputs.data();
  return taps;
}

std::string refusal(const Geometry &g, const ignis_dflash2_geometry *geometry, const uint32_t *inputs,
                    uint32_t draft_tokens) {
  if (geometry == nullptr) {
    return "a DFlash2 load names its drafter's dimensions (ignis_model_load_options.dflash2): its file states them";
  }
  if (const std::string why = ignis::dflash2::refusal(*geometry); !why.empty()) return why;
  if (geometry->hidden != static_cast<uint32_t>(g.hidden) || geometry->vocab != static_cast<uint32_t>(g.vocab)) {
    return "the DFlash2 drafter reads hidden " + std::to_string(geometry->hidden) + " over a vocabulary of " +
           std::to_string(geometry->vocab) + "; the model's are " + std::to_string(g.hidden) + " and " +
           std::to_string(g.vocab);
  }
  if (inputs == nullptr) {
    return "a DFlash2 load names the program layer whose attention input fills each feature tap "
           "(ignis_model_load_options.dflash2_attention_inputs): its drafter decides them";
  }
  for (uint32_t j = 0; j < geometry->taps; ++j) {
    if (inputs[j] >= static_cast<uint32_t>(g.layers)) {
      return "feature tap " + std::to_string(j) + " reads the attention input of layer " + std::to_string(inputs[j]) +
             "; the model has " + std::to_string(g.layers);
    }
    if (std::find(inputs, inputs + j, inputs[j]) != inputs + j) {
      return "feature tap " + std::to_string(j) + " reads layer " + std::to_string(inputs[j]) +
             ", which an earlier tap reads";
    }
  }
  if (draft_tokens == 0 || draft_tokens > geometry->max_draft_tokens) {
    return "draft_tokens " + std::to_string(draft_tokens) + " is not in 1.." +
           std::to_string(geometry->max_draft_tokens) + ", the drafts the DFlash2 drafter proposes a round";
  }
  return {};
}

Plan plan(const ignis_dflash2_geometry &geometry, uint32_t decode_lanes, uint32_t draft_tokens, uint32_t row_budget) {
  const Widest w = widest(geometry, decode_lanes, draft_tokens, row_budget);
  const auto lanes = static_cast<std::size_t>(std::max<uint32_t>(decode_lanes, 1));
  Plan p;
  p.features = aligned(w.columns * static_cast<std::size_t>(geometry.taps) * geometry.hidden * sizeof(uint16_t));
  // The append's positions; the proposal's anchors, base positions, valid columns and drafts, and
  // (GitHub #829) the drafts' stated chances, F32 as the drafts; the one-token round's counts; the
  // handle's slots.
  p.staging = i32s(w.columns) + 3 * i32s(lanes) + 2 * i32s(std::max<std::size_t>(w.drafts, 1)) + i32s(lanes) +
              i32s(lanes);
  p.scratch = w.scratch;
  return p;
}

std::size_t prefill_scratch_bytes(const ignis_dflash2_geometry &geometry, int32_t chunk) {
  // The taps and the append's buffers, each in its scope's alignment.
  return ignis_dflash2_prefill_scratch_bytes(geometry, chunk) + 16 * 256;
}

std::unique_ptr<Drafter> bind(const ignis_dflash2_geometry &geometry, const uint32_t *inputs) {
  auto drafter = std::make_unique<Drafter>();
  drafter->geometry = geometry;
  for (uint32_t j = 0; j < geometry.taps && j < IGNIS_DFLASH2_TAPS; ++j) {
    drafter->inputs[j] = static_cast<int32_t>(inputs[j]);
  }
  for (uint32_t j = geometry.taps; j < IGNIS_DFLASH2_TAPS; ++j) drafter->inputs[j] = -1;
  return drafter;
}

int32_t allocate(ignis_model &model, Drafter &drafter, uint32_t decode_lanes, uint32_t draft_tokens,
                 uint32_t row_budget, std::string *error) {
  const Widest w = widest(drafter.geometry, decode_lanes, draft_tokens, row_budget);
  const Plan p = plan(drafter.geometry, decode_lanes, draft_tokens, row_budget);
  const auto lanes = static_cast<std::size_t>(std::max<uint32_t>(decode_lanes, 1));
  try {
    const auto buffer = [](std::size_t bytes) { return std::make_unique<ninfer::DeviceBuffer>(aligned(bytes)); };
    const auto shared = [](std::size_t bytes) { return std::make_shared<ninfer::DeviceBuffer>(aligned(bytes)); };
    drafter.features = buffer(p.features);
    drafter.append_positions = buffer(w.columns * sizeof(int32_t));
    drafter.ones = buffer(lanes * sizeof(int32_t));
    drafter.chances = buffer(std::max<std::size_t>(w.drafts, 1) * sizeof(float));
    IgnisVerifyRound &round = drafter.round;
    round.window = draft_tokens;
    round.lanes = decode_lanes;
    round.anchors = shared(lanes * sizeof(int32_t));
    round.base_positions = shared(lanes * sizeof(int32_t));
    round.valid_columns = shared(lanes * sizeof(int32_t));
    round.drafts = shared(std::max<std::size_t>(w.drafts, 1) * sizeof(int32_t));
    round.drafter_scratch = std::make_shared<ninfer::DeviceArena>(p.scratch);
    model.decode_graph_slots = buffer(lanes * sizeof(int32_t));
  } catch (const std::exception &e) {
    *error = std::string("the DFlash2 drafter's reservations: ") + e.what();
    return -1;
  }
  const std::vector<int32_t> ones(lanes, 1);
  if (const cudaError_t err = cudaMemcpy(drafter.ones->p, ones.data(), lanes * sizeof(int32_t), cudaMemcpyHostToDevice);
      err != cudaSuccess) {
    *error = std::string("the DFlash2 drafter's counts: ") + cudaGetErrorString(err);
    return -1;
  }
  return 0;
}

std::size_t device_bytes(const ignis_model &model, const Drafter &drafter) {
  const auto bytes = [](const ninfer::DeviceBuffer *buffer) -> std::size_t {
    return buffer != nullptr ? buffer->bytes : 0;
  };
  const IgnisVerifyRound &round = drafter.round;
  return bytes(drafter.features.get()) + bytes(drafter.append_positions.get()) + bytes(drafter.ones.get()) +
         bytes(drafter.chances.get()) +
         bytes(round.anchors.get()) + bytes(round.base_positions.get()) + bytes(round.valid_columns.get()) +
         bytes(round.drafts.get()) + (round.drafter_scratch != nullptr ? round.drafter_scratch->capacity() : 0) +
         bytes(model.decode_graph_slots.get());
}

uint64_t tap_from(uint64_t span_start, uint64_t num_tokens, uint64_t drafter_floor, uint64_t window_tokens) {
  return std::max<uint64_t>(span_start + num_tokens - std::min<uint64_t>(num_tokens, window_tokens), drafter_floor);
}

int32_t append_chunk(ignis_model &model, ignis_seq_pool *pool, const void *features, int32_t count,
                     int32_t first_position, int32_t slot, std::vector<int32_t> &host_scalars,
                     ninfer::DeviceArena &scratch, cudaStream_t stream, std::string *error) {
  const ignis_dflash2_geometry &d = model.dflash2.geometry;
  host_scalars.assign(static_cast<std::size_t>(count) + 2, 0);
  host_scalars[0] = count;
  host_scalars[1] = slot;
  for (int32_t i = 0; i < count; ++i) host_scalars[static_cast<std::size_t>(i) + 2] = first_position + i;
  try {
    ninfer::Tensor counts = scratch.alloc(ninfer::DType::I32, {1, 1, 1, 1});
    ninfer::Tensor lane = scratch.alloc(ninfer::DType::I32, {1, 1, 1, 1});
    ninfer::Tensor positions = scratch.alloc(ninfer::DType::I32, {count, 1, 1, 1});
    for (const auto &[to, from, n] : {std::tuple{counts.data, host_scalars.data(), 1},
                                      std::tuple{lane.data, host_scalars.data() + 1, 1},
                                      std::tuple{positions.data, host_scalars.data() + 2, count}}) {
      if (const cudaError_t err = cudaMemcpyAsync(to, from, static_cast<std::size_t>(n) * sizeof(int32_t),
                                                  cudaMemcpyHostToDevice, stream);
          err != cudaSuccess) {
        *error = std::string("staging the DFlash2 append: ") + cudaGetErrorString(err);
        return -1;
      }
    }
    const ninfer::Tensor taps(const_cast<void *>(features), ninfer::DType::BF16,
                              {ignis::dflash2::tap_width(d), count, 1, 1});
    ignis_dflash2_append_context(&model, pool, scratch, taps, positions, counts, lane,
                                 {static_cast<uint32_t>(count), static_cast<uint32_t>(count)},
                                 IgnisA16Call::PrefillTaps);
  } catch (const std::exception &e) {
    *error = std::string("the DFlash2 drafter's append: ") + e.what();
    return -1;
  }
  return 0;
}

int32_t append_lanes(ignis_model &model, Drafter &drafter, ignis_seq_pool *pool, uint32_t lanes,
                     const int32_t *positions, const int32_t *slots, std::string *error) {
  ninfer::DeviceArena &arena = *drafter.round.drafter_scratch;
  try {
    auto scope = arena.scope();
    const auto n = static_cast<int32_t>(lanes);
    const ninfer::Tensor taps(drafter.features->p, ninfer::DType::BF16, {drafter.tap_width(), n, 1, 1});
    const ninfer::Tensor at(const_cast<int32_t *>(positions), ninfer::DType::I32, {1, n, 1, 1});
    const ninfer::Tensor counts(drafter.ones->p, ninfer::DType::I32, {n, 1, 1, 1});
    const ninfer::Tensor lane_slots(const_cast<int32_t *>(slots), ninfer::DType::I32, {n, 1, 1, 1});
    ignis_dflash2_append_context(&model, pool, arena, taps, at, counts, lane_slots, {0, 1}, IgnisA16Call::General);
  } catch (const std::exception &e) {
    *error = std::string("the DFlash2 drafter's append: ") + e.what();
    return -1;
  }
  return 0;
}

int32_t append_and_propose(ignis_model &model, FlashNextModel &fn, ignis_seq_pool *pool, uint32_t lanes,
                           uint32_t window, uint32_t drafted, const int32_t *commit, std::string *error) {
  Drafter &drafter = *fn.dflash2;
  IgnisVerifyRound &round = drafter.round;
  ninfer::DeviceArena &arena = *round.drafter_scratch;
  const auto n = static_cast<int32_t>(lanes);
  const auto columns = static_cast<int32_t>(window + 1);
  try {
    {
      auto scope = arena.scope();
      const ninfer::Tensor taps(drafter.features->p, ninfer::DType::BF16, {drafter.tap_width(), columns * n, 1, 1});
      const ninfer::Tensor at(drafter.append_positions->p, ninfer::DType::I32, {columns, n, 1, 1});
      const ninfer::Tensor counts(const_cast<int32_t *>(commit), ninfer::DType::I32, {n, 1, 1, 1});
      const ninfer::Tensor slots(model.decode_graph_slots->p, ninfer::DType::I32, {n, 1, 1, 1});
      ignis_dflash2_append_context(&model, pool, arena, taps, at, counts, slots,
                                   {0, static_cast<uint32_t>(columns)}, IgnisA16Call::General);
    }
    Dflash2Target target = target_of(fn, arena, /*listed=*/true);
    with_chances(target, static_cast<float *>(drafter.chances->p));
    ignis_dflash2_propose(&model, pool, round, ignis::round_layout::uniform(lanes, drafted, false), nullptr, &target);
  } catch (const std::exception &e) {
    *error = std::string("the DFlash2 drafter: ") + e.what();
    return -1;
  }
  return 0;
}

int32_t propose_one(ignis_model &model, FlashNextModel &fn, ignis_seq_pool *pool, int32_t anchor, int32_t base,
                    int32_t valid, int32_t slot, const Dflash2ProposalReadout *readout, std::string *error) {
  Drafter &drafter = *fn.dflash2;
  IgnisVerifyRound &round = drafter.round;
  const int32_t staged[] = {anchor, base, valid, slot};
  ninfer::DeviceBuffer *into[] = {round.anchors.get(), round.base_positions.get(), round.valid_columns.get(),
                                  model.decode_graph_slots.get()};
  for (std::size_t i = 0; i < 4; ++i) {
    if (const cudaError_t err = cudaMemcpyAsync(into[i]->p, &staged[i], sizeof(int32_t), cudaMemcpyHostToDevice,
                                                model.stream);
        err != cudaSuccess) {
      *error = std::string("staging the readout's lane: ") + cudaGetErrorString(err);
      return -1;
    }
  }
  try {
    // The readout reads the drafter's own proposal over the whole head (GitHub #829: never the list).
    const Dflash2Target target = target_of(fn, *round.drafter_scratch, /*listed=*/false);
    ignis_dflash2_propose(&model, pool, round, ignis::round_layout::uniform(1, fn.draft_tokens, false), readout,
                          &target);
  } catch (const std::exception &e) {
    *error = std::string("the DFlash2 drafter: ") + e.what();
    return -1;
  }
  // The staged values are read by the copies above before this returns.
  if (const cudaError_t err = cudaStreamSynchronize(model.stream); err != cudaSuccess) {
    *error = std::string("the readout's synchronize: ") + cudaGetErrorString(err);
    return -1;
  }
  return 0;
}

}  // namespace ignis::flash_next::dflash2
