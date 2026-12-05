// The DFlash2 drafters this build runs (GitHub #812, kernel/include/ignis_dflash2.h): the load takes a
// drafter's dimensions from its file, and one no operation runs is refused with the field named, two
// drafters' sizes mixed among them. Reads no device state, so it needs no GPU.

#include "dflash2_test_geometry.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>

namespace {

using Geometry = ignis_dflash2_geometry;

int g_failed = 0;

void check(bool ok, const std::string &what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_failed;
  }
}

void refuses(const char *what, const Geometry &geometry, std::initializer_list<const char *> named) {
  const bool refused = ignis_dflash2_check_geometry(&geometry) != 0;
  const std::string error = ignis_dflash2_last_error();
  bool all = refused;
  for (const char *part : named) all = all && error.find(part) != std::string::npos;
  check(all, std::string(what) + " is refused by name (got: " + error + ")");
}

}  // namespace

int main() {
  const Geometry dense = test_dflash2::kQwen38_27b, qwen4 = test_dflash2::kQwen4_35bA3b;
  check(ignis_dflash2_check_geometry(&dense) == 0, std::string("Qwen3.8-27B's drafter runs: ") + ignis_dflash2_last_error());
  check(ignis_dflash2_check_geometry(&qwen4) == 0, std::string("Qwen4-35B-A3B's drafter runs: ") + ignis_dflash2_last_error());
  check(std::string(ignis_dflash2_last_error()).empty(), "a drafter that runs leaves no error");
  check(ignis_dflash2_check_geometry(nullptr) != 0, "no geometry is refused");
  refuses("a zero-initialized geometry", Geometry{}, {"hidden is 0", "5120", "2048"});

  const struct {
    const char *field;
    std::function<void(Geometry &)> change;
    const char *value;  // as the refusal gives it
  } changes[] = {
      {"hidden", [](Geometry &g) { g.hidden = 3072; }, "3072"},
      {"layers", [](Geometry &g) { g.layers = 4; }, "4"},
      {"vocab", [](Geometry &g) { g.vocab = 151936; }, "151936"},
      {"intermediate", [](Geometry &g) { g.intermediate = 8192; }, "8192"},
      {"query_heads", [](Geometry &g) { g.query_heads = 24; }, "24"},
      {"kv_heads", [](Geometry &g) { g.kv_heads = 4; }, "4"},
      {"head_dim", [](Geometry &g) { g.head_dim = 256; }, "256"},
      {"conv_taps", [](Geometry &g) { g.conv_taps = 3; }, "3"},
      {"conv_group_size", [](Geometry &g) { g.conv_group_size = 32; }, "32"},
      {"selector_rank", [](Geometry &g) { g.selector_rank = 128; }, "128"},
      {"selector_top_k", [](Geometry &g) { g.selector_top_k = 8; }, "8"},
      {"max_draft_tokens", [](Geometry &g) { g.max_draft_tokens = 16; }, "16"},
      {"max_draft_tokens", [](Geometry &g) { g.max_draft_tokens = 0; }, "0"},
      {"window_tokens", [](Geometry &g) { g.window_tokens = 3000; }, "3000"},
      {"mask_token", [](Geometry &g) { g.mask_token = 248320; }, "248320"},
      {"causal", [](Geometry &g) { g.causal = 1 - g.causal; }, ""},
      {"taps", [](Geometry &g) { g.taps = 4; }, "4"},
      {"tap_layers", [](Geometry &g) { g.tap_layers[2] = g.tap_layers[1]; }, ""},
      {"rms_norm_eps", [](Geometry &g) { g.rms_norm_eps = 0.0f; }, ""},
      {"rope_theta", [](Geometry &g) { g.rope_theta = std::nanf(""); }, ""},
  };
  for (const auto &model : {dense, qwen4}) {
    for (const auto &c : changes) {
      Geometry changed = model;
      c.change(changed);
      refuses((std::string("hidden ") + std::to_string(model.hidden) + " with another " + c.field).c_str(), changed,
              {(std::string("drafter's ") + c.field + " is").c_str(), c.value});
    }
  }
  // A mix of the two drafters: each value is one of theirs, the set is neither's.
  Geometry mixed = qwen4;
  mixed.query_heads = dense.query_heads;
  refuses("Qwen4-35B-A3B's drafter with Qwen3.8-27B's heads", mixed, {"query_heads is 32", "Qwen4-35B-A3B's 16"});
  mixed = dense;
  mixed.causal = qwen4.causal;
  refuses("Qwen3.8-27B's drafter with a causal block", mixed, {"causal is 1", "Qwen3.8-27B's 0"});
  // Qwen4-35B-A3B's drafter proposes 7, whatever Qwen3.8-27B's takes.
  Geometry wide = qwen4;
  wide.max_draft_tokens = 8;
  refuses("a block past Qwen4-35B-A3B's", wide, {"max_draft_tokens is 8", "1 to 7"});

  if (g_failed != 0) {
    std::fprintf(stderr, "test_dflash2_geometry: %d failure(s)\n", g_failed);
    return 1;
  }
  std::printf("test_dflash2_geometry: OK\n");
  return 0;
}
