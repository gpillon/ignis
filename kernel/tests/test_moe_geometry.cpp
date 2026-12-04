// The MoE ops' sets of sizes (GitHub #798): the load picks one from the model's numbers, and any other
// set -- an unknown model's, or two models' mixed -- is refused by name by every op that takes one.
// Reads no device state, so it needs no GPU.

#include "ignis_moe.h"

#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>

namespace {

int g_failed = 0;

void check(bool ok, const std::string &what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_failed;
  }
}

bool names(const std::string &text, std::initializer_list<const char *> parts) {
  for (const char *part : parts) {
    if (text.find(part) == std::string::npos) return false;
  }
  return true;
}

}  // namespace

int main() {
  const ignis_moe_geometry flash_next{2560, 512, 10, 640}, qwen4{2048, 256, 8, 512};
  check(ignis_moe_check_geometry(&flash_next) == 0, "Flash-Next's sizes are known");
  check(ignis_moe_check_geometry(&qwen4) == 0, "Qwen4-35B-A3B's sizes are known");
  check(ignis_moe_check_geometry(nullptr) != 0, "no geometry is refused");

  // Each set reports its own sizes: a K = 4 gate/up record, words and scales padded to 4 KiB.
  uint64_t bytes = 0;
  check(ignis_moe_record_bytes(&flash_next, IGNIS_MOE_PROJ_GATE_UP, 8, &bytes) == 0 && bytes == 1646592,
        "Flash-Next's gate/up record");
  check(ignis_moe_record_bytes(&qwen4, IGNIS_MOE_PROJ_GATE_UP, 8, &bytes) == 0 && bytes == 1056768,
        "Qwen4-35B-A3B's gate/up record");

  const struct {
    const char *what;
    ignis_moe_geometry geometry;
    const char *shape;  // what the refusal must say of it
  } refused[] = {
      {"nothing", {0, 0, 0, 0}, "0 experts, top-0"},
      {"an unknown model", {2048, 128, 8, 768}, "128 experts, top-8, 2048 -> 768"},
      {"Flash-Next with Qwen4-35B-A3B's selection", {2560, 512, 8, 640}, "512 experts, top-8, 2560 -> 640"},
      {"Flash-Next with Qwen4-35B-A3B's experts", {2560, 256, 10, 640}, "256 experts, top-10, 2560 -> 640"},
      {"Qwen4-35B-A3B with Flash-Next's width", {2048, 256, 8, 640}, "256 experts, top-8, 2048 -> 640"},
      {"Qwen4-35B-A3B with Flash-Next's hidden size", {2560, 256, 8, 512}, "256 experts, top-8, 2560 -> 512"},
  };
  int dummy = 0;
  void *const p = &dummy;
  for (const auto &r : refused) {
    const ignis_moe_geometry *g = &r.geometry;
    const ignis_moe_workspace ws{p, 8, 64, IGNIS_MOE_DECODE_TICKETS, r.geometry};
    ignis_moe_plan plan{};
    const struct {
      const char *op;
      std::function<bool()> refuses;
    } ops[] = {
        {"check_geometry", [&] { return ignis_moe_check_geometry(g) != 0; }},
        {"record_bytes", [&] { return ignis_moe_record_bytes(g, IGNIS_MOE_PROJ_DOWN, 4, &bytes) != 0; }},
        {"workspace_bytes", [&] { return ignis_moe_workspace_bytes(g, 8, 64) == 0; }},
        {"plan_bytes", [&] { return ignis_moe_plan_bytes(g, 8, 64, &plan) != 0; }},
        {"prepare", [&] { return ignis_moe_prepare(g) != 0; }},
        {"router", [&] { return ignis_moe_router(g, p, 1, p, nullptr, nullptr, nullptr, nullptr) != 0; }},
        {"router_logits", [&] { return ignis_moe_router_logits(g, p, 1, p, nullptr, nullptr) != 0; }},
        {"shared_expert", [&] { return ignis_moe_shared_expert(g, p, p, p, p, 1, p, nullptr, nullptr) != 0; }},
        {"workspace_init", [&] { return ignis_moe_workspace_init(&ws, nullptr, nullptr) != 0; }},
        {"experts_decode", [&] { return ignis_moe_experts_decode(p, 1, nullptr, nullptr, nullptr, &ws, nullptr, nullptr) != 0; }},
        {"experts_prefill", [&] { return ignis_moe_experts_prefill(p, 1, nullptr, nullptr, nullptr, &ws, nullptr, nullptr) != 0; }},
    };
    for (const auto &op : ops) {
      const bool refuses = op.refuses();
      const std::string error = ignis_moe_last_error();
      check(refuses && names(error, {r.shape, "Flash-Next", "Qwen4-35B-A3B"}),
            std::string(op.op) + " refuses " + r.what + " by name (got: " + error + ")");
    }
  }
  check(ignis_moe_combine(1024, nullptr, nullptr, p, p, 1, p, nullptr) != 0 && names(ignis_moe_last_error(), {"1024"}),
        "combine refuses a hidden size of neither model by name");
  if (g_failed != 0) {
    std::fprintf(stderr, "test_moe_geometry: %d failure(s)\n", g_failed);
    return 1;
  }
  std::printf("test_moe_geometry: OK\n");
  return 0;
}
