// ignis kernel leaf: which DFlash2 drafters this build runs (kernel/include/ignis_dflash2.h) --
// OURS, GitHub #812. Two drafters' sizes have kernels: a drafter is held to the whole set of the one
// whose hidden size it has, and the first field that differs is named. What the operations take at
// run time (the window, the mask token, the tapped layers, the norm's epsilon, the rotation's base)
// is held to their domains.

#include "dflash2_geometry.h"

#include <cmath>
#include <cstdint>
#include <string>

namespace ignis::dflash2 {

namespace {

struct Drafter {
  const char *model;
  Geometry sizes;
};

// Where a value is 0 here the operations take the file's own.
constexpr Drafter kDrafters[] = {
    {"Qwen3.8-27B", IGNIS_DFLASH2_QWEN38_27B},
    {"Qwen4-35B-A3B", {5u, 2048u, 248320u, 6144u, 16u, 2u, 128u, 2u, 16u, 256u, 16u, 7u, 0u, 0u, 1u, 5u, {}, 0.0f, 0.0f}},
};

struct Field {
  const char *name;
  std::uint32_t Geometry::*value;
};

// The fields a drafter's kernels are compiled or verified for.
constexpr Field kSizes[] = {
    {"layers", &Geometry::layers},
    {"vocab", &Geometry::vocab},
    {"intermediate", &Geometry::intermediate},
    {"query_heads", &Geometry::query_heads},
    {"kv_heads", &Geometry::kv_heads},
    {"head_dim", &Geometry::head_dim},
    {"conv_taps", &Geometry::conv_taps},
    {"conv_group_size", &Geometry::conv_group_size},
    {"selector_rank", &Geometry::selector_rank},
    {"selector_top_k", &Geometry::selector_top_k},
    {"causal", &Geometry::causal},
    {"taps", &Geometry::taps},
};

std::string refused(const char *field, std::string value, const std::string &why) {
  return std::string("the DFlash2 drafter's ") + field + " is " + std::move(value) + "; " + why;
}

// The cyclic window the drafter's attention and append address (kernel/src/dflash2_window.h).
bool is_window(std::uint32_t tokens) { return tokens >= 1024 && tokens <= 4096 && (tokens & (tokens - 1)) == 0; }

} // namespace

std::string refusal(const Geometry &g) {
  const Drafter *drafter = nullptr;
  std::string runs;
  for (const Drafter &d : kDrafters) {
    runs += std::string(runs.empty() ? "" : " and ") + d.model + "'s " + std::to_string(d.sizes.hidden);
    if (g.hidden == d.sizes.hidden) {
      drafter = &d;
    }
  }
  if (drafter == nullptr) {
    return refused("hidden", std::to_string(g.hidden), "this build runs " + runs);
  }
  for (const Field &field : kSizes) {
    if (g.*field.value != drafter->sizes.*field.value) {
      return refused(field.name, std::to_string(g.*field.value),
                     std::string("at hidden ") + std::to_string(g.hidden) + " this build runs " + drafter->model + "'s " +
                         std::to_string(drafter->sizes.*field.value));
    }
  }
  if (g.max_draft_tokens < 1 || g.max_draft_tokens > drafter->sizes.max_draft_tokens) {
    return refused("max_draft_tokens", std::to_string(g.max_draft_tokens),
                   std::string(drafter->model) + "'s drafter proposes 1 to " +
                       std::to_string(drafter->sizes.max_draft_tokens) + " a round");
  }
  if (!is_window(g.window_tokens)) {
    return refused("window_tokens", std::to_string(g.window_tokens), "its window is 1024, 2048 or 4096 positions");
  }
  if (g.mask_token >= g.vocab) {
    return refused("mask_token", std::to_string(g.mask_token), "its vocabulary holds " + std::to_string(g.vocab));
  }
  for (std::uint32_t tap = 1; tap < g.taps; ++tap) {
    if (g.tap_layers[tap] <= g.tap_layers[tap - 1]) {
      return refused("tap_layers", std::to_string(g.tap_layers[tap - 1]) + " then " + std::to_string(g.tap_layers[tap]),
                     "the target's layers are tapped in ascending order, each once");
    }
  }
  if (!std::isfinite(g.rms_norm_eps) || g.rms_norm_eps <= 0.0f) {
    return refused("rms_norm_eps", std::to_string(g.rms_norm_eps), "a norm's epsilon is finite and above 0");
  }
  if (!std::isfinite(g.rope_theta) || g.rope_theta <= 0.0f) {
    return refused("rope_theta", std::to_string(g.rope_theta), "a rotation's base is finite and above 0");
  }
  return {};
}

} // namespace ignis::dflash2

namespace {
thread_local std::string g_last_error;
} // namespace

extern "C" int32_t ignis_dflash2_check_geometry(const struct ignis_dflash2_geometry *geometry) {
  g_last_error = geometry == nullptr ? "ignis_dflash2_check_geometry: no geometry" : ignis::dflash2::refusal(*geometry);
  return g_last_error.empty() ? 0 : -1;
}

extern "C" const char *ignis_dflash2_last_error(void) { return g_last_error.c_str(); }
