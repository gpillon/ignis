// Qwen4-35B-A3B's routed experts in NVFP4 for a prompt chunk on the FP4 tensor cores, held to the
// host reference of the decoded records -- OURS (GitHub #848, spec #842).
//
// ignis_moe_nvfp4_experts_prefill_mma against moe_nvfp4_host.h's reference (ignis_moe.h's
// arithmetic, each product exact) within the FP4 product's tolerance: relative L2 at most 2e-3 and
// the largest difference at most 1e-2 of the largest output, over the tokens the reference
// computes (every token of a small call, 48 of a large one, the edge tokens among them). The
// same calls are held, every token, to the reference kernel this route replaces
// (ignis_moe_nvfp4_experts_prefill, GitHub #847) within the same bounds. The
// tensor cores sum a row in FP32 in their own order, so an h near a BF16 or an FP4 boundary may
// round the other way: the bound holds those few, not a wrong scale, plane, row or expert. On the
// real layer, whose block scales span few octaves, the FP32 sums are exact and the kernel's words
// are the reference's. A comparison whose h codes are mostly zero or whose h blocks are clipped
// proves little: each prints its codes' shares and bounds them.
//
// Two layers: 256 synthetic records (every expert's own, a divisor no scale is) under 1 to 2048
// tokens, random, uniform (each expert 64 rows) and skewed routings, with an all-zero token and one
// whose blocks saturate; and layer 20 of the real file ($IGNIS_QWEN4_NVFP4_DIR, local.mk.example)
// under its calibration traffic and uniform routing, its own activation scales. The real file
// unset or absent: a SKIP line outside the GPU profile, a failure under it (IGNIS_GPU_PROFILE=1,
// docs/agents/testing.md). A call is also run twice and compared bit for bit.
//
// ADR 0006 / docs/agents/testing.md: no SKIP_RETURN_CODE; a missing GPU fails.

#include "ignis_moe.h"
#include "moe_nvfp4_host.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace moe_test;
using namespace moe_test::nvfp4;

namespace {

constexpr uint32_t kMaxTokens = 2048;
constexpr int kSampled = 48;

struct Call {
  int tokens = 0;
  std::vector<int32_t> ids;
  std::vector<float> weights;
  std::vector<uint16_t> x;
};

// Routing weights of a token: positive, normalised, BF16 as the router leaves them.
void route_weights(Call &c, int t, uint32_t stream) {
  float raw[kTop], sum = 0.0f;
  for (int r = 0; r < kTop; ++r) {
    raw[r] = 0.2f + std::fabs(hash_uniform(stream, static_cast<uint64_t>(t) * kTop + r, 1.0f));
    sum += raw[r];
  }
  for (int r = 0; r < kTop; ++r) c.weights[static_cast<std::size_t>(t) * kTop + r] = bf16_to_f32(f32_to_bf16(raw[r] / sum));
}

// Token t's kTop distinct experts drawn by `mass` (an expert's share), or (8 t + r) mod 256 when
// `mass` is empty: every expert 64 rows of a 2048-token call.
void route(Call &c, const std::vector<double> &mass, uint32_t stream) {
  c.ids.assign(static_cast<std::size_t>(c.tokens) * kTop, 0);
  c.weights.assign(c.ids.size(), 0.0f);
  std::vector<double> cdf(kE);
  double total = 0.0;
  for (int e = 0; e < kE && !mass.empty(); ++e) cdf[e] = total += mass[e];
  uint64_t draw = 0;
  for (int t = 0; t < c.tokens; ++t) {
    int32_t *row = &c.ids[static_cast<std::size_t>(t) * kTop];
    for (int n = 0; n < kTop;) {
      int32_t e;
      if (mass.empty()) {
        e = (kTop * t + n) % kE;
      } else {
        const double u = (hash_u32(stream, draw++) + 0.5) / 4294967296.0 * total;
        e = static_cast<int32_t>(std::upper_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
        e = std::min(e, kE - 1);
      }
      if (std::find(row, row + n, e) == row + n) row[n++] = e;
    }
    route_weights(c, t, stream + 1);
  }
}

// Token t's inputs at `amplitude` x (0.1 + 0.15 (t mod 7)); token 1 all zero and token 2 at 40 x
// `amplitude`, so that its blocks' scales saturate.
void inputs(Call &c, uint32_t stream, float amplitude) {
  c.x.assign(static_cast<std::size_t>(c.tokens) * kH, 0);
  for (int t = 0; t < c.tokens; ++t) {
    const float a = t == 1 ? 0.0f : amplitude * (t == 2 ? 40.0f : 0.1f + 0.15f * static_cast<float>(t % 7));
    for (int k = 0; k < kH; ++k) {
      const std::size_t i = static_cast<std::size_t>(t) * kH + k;
      c.x[i] = f32_to_bf16(hash_uniform(stream, i, a));
    }
  }
}

std::vector<int> sample(int tokens) {
  std::vector<int> s;
  if (tokens <= kSampled) {
    for (int t = 0; t < tokens; ++t) s.push_back(t);
    return s;
  }
  for (int t : {0, 1, 2, tokens - 1}) s.push_back(t);
  for (uint64_t i = 0; static_cast<int>(s.size()) < kSampled; ++i) {
    const int t = static_cast<int>(hash_u32(4242, i) % static_cast<uint32_t>(tokens));
    if (std::find(s.begin(), s.end(), t) == s.end()) s.push_back(t);
  }
  return s;
}

struct Device {
  DeviceBytes workspace, acc;
  ignis_moe_workspace ws{};
  Device()
      : workspace(ignis_moe_workspace_bytes(&kGeometry, IGNIS_MOE_DECODE_MAX_TOKENS, kMaxTokens)),
        acc(static_cast<std::size_t>(kMaxTokens) * kH * 8) {
    ws = ignis_moe_workspace{workspace.p, IGNIS_MOE_DECODE_MAX_TOKENS, kMaxTokens, IGNIS_MOE_DECODE_SELECTED, kGeometry};
    MOE_RC(ignis_moe_workspace_init(&ws, acc.as<int64_t>(), nullptr));
  }
  // The call on the tensor-core route, or with `reference` on the reference kernel it replaces.
  std::vector<int64_t> run(const Layer &layer, const Call &c, bool reference = false) {
    DeviceBytes dx(c.x.size() * 2), dids(c.ids.size() * 4), dw(c.weights.size() * 4);
    upload(dx, c.x);
    upload(dids, c.ids);
    upload(dw, c.weights);
    const std::size_t values = static_cast<std::size_t>(c.tokens) * kH;
    MOE_CUDA(cudaMemset(acc.p, 0, values * 8));
    auto entry = reference ? ignis_moe_nvfp4_experts_prefill : ignis_moe_nvfp4_experts_prefill_mma;
    MOE_RC(entry(dx.p, static_cast<uint32_t>(c.tokens), dids.as<int32_t>(), dw.as<float>(), layer.slots.as<ignis_moe_slot>(),
                 &layer.scales, &ws, acc.as<int64_t>(), nullptr));
    MOE_CUDA(cudaDeviceSynchronize());
    return download<int64_t>(acc.p, values);
  }
};

// The reference's h of the sampled tokens; with `calibrate`, the layer's down scale set from them
// as a calibration would (the largest |h| at e4m3's largest block scale).
std::vector<std::vector<float>> sampled_h(Layer &layer, const Call &c, const std::vector<int> &tokens, bool calibrate,
                                          Stats *x_stats) {
  std::vector<std::vector<float>> h;
  float top = 0.0f;
  for (int t : tokens) {
    h.push_back(token_h(layer, &c.x[static_cast<std::size_t>(t) * kH], &c.ids[static_cast<std::size_t>(t) * kTop], x_stats));
    for (float v : h.back()) top = std::max(top, std::fabs(v));
  }
  if (calibrate) layer.scales.down = top > 0.0f ? top / (6.0f * 448.0f) : 1.0f;
  return h;
}

void compare(Layer &layer, Device &dev, const Call &c, const std::string &what, bool calibrate, bool twice) {
  const std::vector<int> tokens = sample(c.tokens);
  Stats xs, hs;
  const std::vector<std::vector<float>> h = sampled_h(layer, c, tokens, calibrate, &xs);
  const std::vector<int64_t> got = dev.run(layer, c);
  double num = 0.0, den = 0.0, worst = 0.0, top = 0.0;
  std::size_t words = 0;  // fixed-point words that differ
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    const int t = tokens[i];
    const std::vector<int64_t> want = token_out(layer, h[i], &c.ids[static_cast<std::size_t>(t) * kTop],
                                                &c.weights[static_cast<std::size_t>(t) * kTop], &hs);
    for (int n = 0; n < kH; ++n) {
      const double g = std::ldexp(static_cast<double>(got[static_cast<std::size_t>(t) * kH + n]), -32);
      const double w = std::ldexp(static_cast<double>(want[n]), -32);
      words += got[static_cast<std::size_t>(t) * kH + n] != want[n];
      num += (g - w) * (g - w);
      den += w * w;
      worst = std::max(worst, std::fabs(g - w));
      top = std::max(top, std::fabs(w));
    }
  }
  const double rel = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
  const double linf = top > 0.0 ? worst / top : worst;
  std::printf("  %-52s %4d tokens (%2zu compared): relative L2 %.3e, largest difference %.3e of the largest output\n",
              what.c_str(), c.tokens, tokens.size(), rel, linf);
  std::printf("  %-52s largest output %.3g, %zu fixed-point words differ; x: %.1f%% of codes not zero, %.2f%% of blocks "
              "clipped; h: %.1f%% and %.2f%%\n",
              "", top, words, 100.0 * xs.nonzero_share(), 100.0 * xs.clipped_share(), 100.0 * hs.nonzero_share(),
              100.0 * hs.clipped_share());
  check(top > 0.0, what + ": the reference summed nothing");
  // The comparison sees the codes' arithmetic, not mostly zeros or clipped blocks (token 2's are,
  // one of the compared).
  check(hs.nonzero_share() >= 0.4 && hs.clipped_share() <= 0.05,
        what + ": h's codes are mostly zero or its blocks clipped: the comparison proves little");
  check(rel <= 2e-3 && linf <= 1e-2, what + ": outside the FP4 product's tolerance (relative L2 <= 2e-3, largest <= 1e-2)");
  // Every token against the reference kernel (ignis_moe_nvfp4_experts_prefill, GitHub #847), the
  // route this one replaces: the same arithmetic, its sums one column after another.
  {
    const std::vector<int64_t> ref = dev.run(layer, c, true);
    double n2 = 0.0, d2 = 0.0, far = 0.0, big = 0.0;
    std::size_t differ = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
      const double g = std::ldexp(static_cast<double>(got[i]), -32), w = std::ldexp(static_cast<double>(ref[i]), -32);
      n2 += (g - w) * (g - w);
      d2 += w * w;
      far = std::max(far, std::fabs(g - w));
      big = std::max(big, std::fabs(w));
      differ += got[i] != ref[i];
    }
    const double r2 = d2 > 0.0 ? std::sqrt(n2 / d2) : std::sqrt(n2);
    const double ri = big > 0.0 ? far / big : far;
    std::printf("  %-52s the reference kernel, every token: relative L2 %.3e, largest %.3e, %zu of %zu words differ\n", "",
                r2, ri, differ, got.size());
    check(big > 0.0 && r2 <= 2e-3 && ri <= 1e-2,
          what + ": outside the FP4 product's tolerance of the reference kernel (relative L2 <= 2e-3, largest <= 1e-2)");
  }
  if (twice) {
    const std::vector<int64_t> again = dev.run(layer, c);
    std::size_t differ = 0;
    for (std::size_t i = 0; i < got.size(); ++i) differ += got[i] != again[i];
    check(differ == 0, what + ": a second run differs in " + std::to_string(differ) + " accumulator values");
    std::printf("  %-52s the second run bit for bit: %s\n", what.c_str(), differ == 0 ? "same" : "DIFFERENT");
  }
}

void synthetic_arm(Device &dev) {
  Layer layer;
  synthetic_layer(layer, 4800);
  layer.scales.gate_up = 1.5e-3f;  // the largest block of the inputs below at about 360 of e4m3's 448
  layer.place();
  std::vector<double> skew(kE);
  for (int e = 0; e < kE; ++e) skew[(e * 97) % kE] = 1.0 / (1.0 + e);  // a few experts take hundreds of rows
  struct Case {
    const char *what;
    int tokens;
    int routing;  // 0 even draw, 1 uniform, 2 skewed
  };
  for (const Case &k : {Case{"synthetic, one token", 1, 0}, Case{"synthetic, random routing", 37, 0},
                        Case{"synthetic, random routing", 300, 0}, Case{"synthetic, uniform routing", 2048, 1},
                        Case{"synthetic, skewed routing", 2048, 2}}) {
    Call c;
    c.tokens = k.tokens;
    route(c, k.routing == 1 ? std::vector<double>{} : k.routing == 2 ? skew : std::vector<double>(kE, 1.0),
          4900 + static_cast<uint32_t>(k.tokens));
    inputs(c, 5000 + static_cast<uint32_t>(k.tokens), 3.2f);
    compare(layer, dev, c, k.what, true, k.routing == 2);
  }
}

void real_arm(Device &dev) {
  const char *env = std::getenv("IGNIS_QWEN4_NVFP4_DIR");
  const std::string dir = env != nullptr && *env != '\0' ? env : "<IGNIS_QWEN4_NVFP4_DIR unset>";
  const std::string path = dir + "/qwen4_35b_a3b_nvfp4.ignis";
  IgnisFile file;
  Layer layer;
  std::vector<int64_t> traffic;
  std::string why;
  if (!file.open(path)) {
    why = "real file: no " + path + " (IGNIS_QWEN4_NVFP4_DIR)";
  } else if (!real_layer(file, 20, layer, traffic, why)) {
    why = "real file: " + why;
  }
  if (!why.empty()) {
    const char *profile = std::getenv("IGNIS_GPU_PROFILE");
    if (profile != nullptr && std::string(profile) == "1") {
      check(false, why);
    } else {
      std::printf("SKIP: %s\n", why.c_str());
    }
    return;
  }
  std::printf("real file: %s, layer 20, activation scales %.6g (gate/up) and %.6g (down)\n", path.c_str(),
              layer.scales.gate_up, layer.scales.down);
  layer.place();
  std::vector<double> mass(kE);
  int64_t assignments = 0;
  for (int e = 0; e < kE; ++e) {
    mass[e] = static_cast<double>(traffic[e]);
    assignments += traffic[e];
  }
  check(assignments > 0, "real file: layer 20's expert_traffic is empty");
  // The inputs' amplitude where the layer's h meets its down scale as the calibration's did: the
  // largest h of a probe's tokens at e4m3's largest block scale. h grows about as the square of
  // the inputs, which stay within the gate/up scale's range.
  float amplitude = layer.scales.gate_up * 6.0f * 448.0f;
  {
    Call probe;
    probe.tokens = 16;
    route(probe, mass, 6000);
    inputs(probe, 6001, amplitude);
    float top = 0.0f;
    for (int t = 3; t < probe.tokens; ++t) {
      for (float v : token_h(layer, &probe.x[static_cast<std::size_t>(t) * kH], &probe.ids[static_cast<std::size_t>(t) * kTop])) {
        top = std::max(top, std::fabs(v));
      }
    }
    if (top > 0.0f) amplitude *= std::min(1.0f, std::sqrt(layer.scales.down * 6.0f * 448.0f / top));
    std::printf("real file: inputs at %.4g, the probe's largest h %.4g against the down scale's %.4g\n", amplitude, top,
                layer.scales.down * 6.0f * 448.0f);
  }
  for (int routing = 0; routing < 2; ++routing) {
    Call c;
    c.tokens = 2048;
    route(c, routing == 0 ? mass : std::vector<double>{}, 6100 + static_cast<uint32_t>(routing));
    inputs(c, 6200 + static_cast<uint32_t>(routing), amplitude);
    compare(layer, dev, c, routing == 0 ? "real layer 20, its calibration traffic" : "real layer 20, uniform routing", false,
            false);
  }
}

}  // namespace

int main() {
  int devices = 0;
  MOE_CUDA(cudaGetDeviceCount(&devices));
  std::printf("routed experts in NVFP4, a prompt chunk on the FP4 tensor cores, against the host reference\n");
  Device dev;
  synthetic_arm(dev);
  real_arm(dev);
  if (g_failed != 0) {
    std::fprintf(stderr, "test_moe_nvfp4_mma: %d failure(s)\n", g_failed);
    return 1;
  }
  std::printf("test_moe_nvfp4_mma: OK\n");
  return 0;
}
