// The routed experts' prefill at real geometry, its two routes held to each other bit for bit --
// OURS (GitHub #837).
//
// ignis_moe_experts_prefill prepares the operand of each sorted row (its input times suh, rotated,
// scaled by the row's power of two and rounded to fp16) once, before the GEMMs; the column route
// (ignis_moe_experts_prefill_columns, src/moe_prefill_columns.h) prepares it again in every column
// CTA of the row's tile. The values, each output's chain of MMAs and the fixed-point sum are the
// same, so every accumulator bit must be: compared here for 1 to 4096 tokens under four routings
// (a random draw, consecutive tokens sharing three experts, every token on the same experts, one
// expert in every token), with inputs whose magnitude changes from token to token (so the rows of
// one tile have different scales) and an all-zero token, at both geometries.
//
// ADR 0006 / docs/agents/testing.md: no SKIP_RETURN_CODE; a missing GPU fails.

#include "ignis_moe.h"
#include "moe_experts_common.h"
#include "moe_fixture.h"

#include "../src/moe_prefill_columns.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <string>
#include <vector>

using namespace moe_test;

namespace {

constexpr uint32_t kMaxTokens = 4096;

enum class Routing { kRandom, kShared, kSame, kHot };

const char *routing_name(Routing r) {
  switch (r) {
    case Routing::kRandom: return "random";
    case Routing::kShared: return "three shared with the token before";
    case Routing::kSame: return "every token on the same experts";
    case Routing::kHot: return "one expert in every token";
  }
  return "?";
}

void make_ids(Routing routing, int tokens, uint32_t stream, std::vector<int32_t> &ids, std::vector<float> &weights) {
  make_routing(tokens, stream, routing == Routing::kShared ? 3 : 0, ids, weights);
  for (int t = 0; t < tokens; ++t) {
    int32_t *row = &ids[static_cast<std::size_t>(t) * kTop];
    if (routing == Routing::kSame) {
      std::iota(row, row + kTop, 0);
    } else if (routing == Routing::kHot) {
      for (int r = 1; r < kTop; ++r) {
        if (row[r] == 7) row[r] = row[0];  // keep the row's ids distinct
      }
      row[0] = 7;
    }
  }
}

// Token t's inputs at 2 * 4^(t mod 5 - 2), and token 1 all zero.
std::vector<uint16_t> make_inputs(int tokens, uint32_t stream) {
  std::vector<uint16_t> x(static_cast<std::size_t>(tokens) * kH);
  for (int t = 0; t < tokens; ++t) {
    const float amplitude = t == 1 ? 0.0f : 2.0f * std::ldexp(1.0f, 2 * (t % 5 - 2));
    for (int k = 0; k < kH; ++k) {
      const std::size_t i = static_cast<std::size_t>(t) * kH + k;
      x[i] = f32_to_bf16(hash_uniform(stream, i, amplitude));
    }
  }
  return x;
}

}  // namespace

int main() {
  int devices = 0;
  MOE_CUDA(cudaGetDeviceCount(&devices));
  std::printf("routed experts' prefill at %d / %d / %d x top-%d: the prepared route against the column route\n", kH, kI,
              kE, kTop);
  ExpertSet set;
  std::vector<int> identity(2 * kRecords);
  std::iota(identity.begin(), identity.end(), 0);
  set.place(identity);
  DeviceBytes workspace(ignis_moe_workspace_bytes(&kGeometry, IGNIS_MOE_DECODE_MAX_TOKENS, kMaxTokens));
  DeviceBytes acc(static_cast<std::size_t>(kMaxTokens) * kH * 8);
  const ignis_moe_workspace ws{workspace.p, IGNIS_MOE_DECODE_MAX_TOKENS, kMaxTokens, IGNIS_MOE_DECODE_SELECTED, kGeometry};
  MOE_RC(ignis_moe_workspace_init(&ws, acc.as<int64_t>(), nullptr));

  for (Routing routing : {Routing::kRandom, Routing::kShared, Routing::kSame, Routing::kHot}) {
    int compared = 0;
    for (int tokens : {1, 3, 16, 17, 40, 64, 65, 257, 1000, 2048, 4096}) {
      const uint32_t stream = 3700 + static_cast<uint32_t>(tokens) * 4 + static_cast<uint32_t>(routing);
      std::vector<int32_t> ids;
      std::vector<float> weights;
      make_ids(routing, tokens, stream, ids, weights);
      const std::vector<uint16_t> x = make_inputs(tokens, stream + 1);
      DeviceBytes dx(x.size() * 2), dids(ids.size() * 4), dw(weights.size() * 4);
      upload(dx, x);
      upload(dids, ids);
      upload(dw, weights);
      const std::size_t values = static_cast<std::size_t>(tokens) * kH;
      auto run = [&](bool columns) {
        MOE_CUDA(cudaMemset(acc.p, 0, values * 8));
        MOE_RC(columns ? ignis_moe_experts_prefill_columns(dx.p, tokens, dids.as<int32_t>(), dw.as<float>(),
                                                          set.d_slots.as<ignis_moe_slot>(), &ws, acc.as<int64_t>(), nullptr)
                       : ignis_moe_experts_prefill(dx.p, tokens, dids.as<int32_t>(), dw.as<float>(),
                                                   set.d_slots.as<ignis_moe_slot>(), &ws, acc.as<int64_t>(), nullptr));
        MOE_CUDA(cudaDeviceSynchronize());
        return download<int64_t>(acc.p, values);
      };
      const std::vector<int64_t> reference = run(true);
      const std::vector<int64_t> prepared = run(false);
      std::size_t differ = 0;
      for (std::size_t i = 0; i < values; ++i) differ += reference[i] != prepared[i];
      bool nonzero = false;
      for (std::size_t i = 0; i < values && !nonzero; ++i) nonzero = reference[i] != 0;
      check(nonzero, std::string(routing_name(routing)) + ", " + std::to_string(tokens) + " token(s): the column route summed nothing");
      check(differ == 0, std::string(routing_name(routing)) + ", " + std::to_string(tokens) + " token(s): " +
                             std::to_string(differ) + " of " + std::to_string(values) + " accumulator values differ");
      ++compared;
    }
    std::printf("  %-38s %d calls (1 to 4096 tokens) compared bit for bit\n", routing_name(routing), compared);
  }
  if (g_failed != 0) {
    std::fprintf(stderr, "test_moe_prefill_route: %d failure(s)\n", g_failed);
    return 1;
  }
  std::printf("test_moe_prefill_route: OK\n");
  return 0;
}
