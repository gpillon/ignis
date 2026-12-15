// Flash-Next's routed experts at real geometry (fused gate/up 2560 x 1280, down 640 x 2560, ten
// of 512 experts per token, K per expert) -- OURS (spec flash-next/02 Acceptance 3 and 5,
// GitHub #300).
//
//   decode      1, 2, 3 and 8 tokens through ignis_moe_experts_decode, one launch for every
//               expert and K, against the fp64 product of the exactly decoded weights. The
//               routing covers all four K classes for both projections in one launch and
//               shares experts between consecutive tokens.
//   prefill    1 to 4096 tokens through ignis_moe_experts_prefill (device grouping, one launch
//               per projection family), routed with skew: expert 7 in every token (a group of the
//               whole chunk), expert 300 in token 0 only (a group of one), half the other picks
//               from 32 warm experts, expert 0 never. Checked against fp64 on a sample of tokens
//               that always includes the first and the last.
//   determinism the same call twice, the records placed in a different order in device memory
//               (other slot addresses), and the call captured in a CUDA graph and replayed
//               twice: every accumulator bit equal, for both routes.
//   W8A8        the integer route (IGNIS_MOE_PREFILL_W8A8, GitHub #825) at every width of the
//               prefill arm against fp64 within its own bound (below), and its accumulator's
//               digest at each width equal to the one #825's kernels wrote (GitHub #940: a change
//               to its schedule keeps every bit); the same tokens in one call and cut into calls
//               of 1, 63 and the rest: each token's accumulator bit for bit the same; and the
//               determinism arm's three checks. In Qwen4-35B-A3B's build all of it again on the
//               split kernels (IGNIS_MOE_PREFILL_W8A8_SPLIT, GitHub #959), against the same
//               digests: the route's bits; Flash-Next's build refuses that route by name. And
//               (GitHub #959 round 3) on each of the tiles IGNIS_MOE_W8A8_TILES names (`64`,
//               `down`, `128`, `128-barrier`, `128-ahead`, and round 4's `128-split` and
//               `128-hybrid`: 128-row items of one to eight m16 blocks, each expert's last
//               partial, in one call with the 64-row items of gate/up's halves), the same
//               digests, cuts and determinism; a value it does not know fails the call by name.
//               Round 4: down's token waves pinned by IGNIS_MOE_W8A8_DOWN_WAVE=128 (two grouping
//               chunks a wave: 257 tokens three waves, the last of one token; 4,096 tokens 32;
//               experts with no rows in a wave) on the 128-row tiles, the same digests, cuts and
//               determinism; a wave that is not a multiple of 64 tokens fails the call by name.
//
// The W8A8 route's bound. It moves two roundings far past fp16's: each weight w = c (1024 + s) + b
// becomes 4c round(s / 4) + d, an error of at most 2c = 0.0135 (uniform: RMS 4c / sqrt(12) = 0.0078)
// on codebook values of standard deviation 1; each rotated input becomes s q with s = max / 127,
// an error of at most s / 2 (RMS s / sqrt(12) = max / 440). On the test's inputs (rotated sums of
// uniform values: max / RMS about 3.5) that is about 0.8% of a row's RMS per projection, and the
// two projections with the SwiGLU between them compound to about 2% relative L2 per token, with
// single outputs further off where they are small. Asserted per token: relative L2 <= 3e-2 and max
// <= 1.5e-1 of the token's largest output, 1.2 and 2.2 times the worst measured on the RTX 5090
// (2.45e-2 and 6.7e-2, both sizes, every width; printed).
//
// Tolerance. The kernels round each rotated activation to fp16 for the tensor cores (scaled by a
// power of two so it is a normal number: relative error <= 2^-11) twice, at the gate/up input
// and at the down input; everything else accumulates in fp32 or exactly. For a sum of products
// with independent rounding errors that is ~2^-11 / sqrt(3) ~ 3e-4 relative per output on each
// stage. Asserted per token: relative L2 error <= 2e-3 and max error <= 1e-2 of the token's
// largest output; the measured figures are printed.
//
// ADR 0006 / docs/agents/testing.md: no SKIP_RETURN_CODE; a missing GPU fails.

#include "ignis_moe.h"
#include "moe_experts_common.h"
#include "moe_fixture.h"

#include "../src/launch_plan.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <set>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

using namespace moe_test;

namespace {

// The process environment the leaf's switches read (process_environment.h), not the C runtime's copy.
void set_environment(const char *name, const char *value) {
#ifdef _WIN32
  SetEnvironmentVariableA(name, value);
#else
  if (value != nullptr) {
    setenv(name, value, 1);
  } else {
    unsetenv(name);
  }
#endif
}

constexpr double kRelL2 = 2e-3;
constexpr double kRelMax = 1e-2;
constexpr double kW8A8RelL2 = 3e-2;
constexpr double kW8A8RelMax = 1.5e-1;
constexpr uint32_t kMaxTokens = 4096;

// The W8A8 accumulator's FNV-1a digest at each width of w8a8_arm, as #825's kernels computed it
// (their run on the RTX 5090, 2026-12-06, and every run since): the bits a faster schedule of the
// same arithmetic must keep (GitHub #940).
struct W8A8Digest {
  int tokens;
  uint64_t digest;
};
#if defined(IGNIS_TEST_QWEN4_35B_A3B)
constexpr W8A8Digest kW8A8Digests[] = {{1, 0xb86ec865d59d0060ull},    {3, 0xcf16378d762aa186ull},
                                       {64, 0x7d16a0075f8ef8edull},   {257, 0xf236bc3edf7faabdull},
                                       {2048, 0x81ea67779961e45full}, {4096, 0xff5440b2b67dd3e6ull}};
#else
constexpr W8A8Digest kW8A8Digests[] = {{1, 0x359df378c7801720ull},    {3, 0xe3dff5b96f6ec3edull},
                                       {64, 0xa5a7b65fbcce38fcull},   {257, 0x3c7707a0e187326dull},
                                       {2048, 0xca7e2a36d23f5398ull}, {4096, 0xeace85d32c2c16a8ull}};
#endif

struct Buffers {
  DeviceBytes workspace{ignis_moe_workspace_bytes(&kGeometry, IGNIS_MOE_DECODE_MAX_TOKENS, kMaxTokens)};
  DeviceBytes acc{static_cast<std::size_t>(kMaxTokens) * kH * 8};
  ignis_moe_workspace ws{workspace.p, IGNIS_MOE_DECODE_MAX_TOKENS, kMaxTokens, IGNIS_MOE_DECODE_TICKETS, kGeometry};
  Buffers() {
    MOE_RC(ignis_moe_workspace_init(&ws, acc.as<int64_t>(), nullptr));
    MOE_CUDA(cudaDeviceSynchronize());
  }
  void clear_acc(int tokens) {
    MOE_CUDA(cudaMemset(acc.p, 0, static_cast<std::size_t>(tokens) * kH * 8));
  }
};

// Experts that between them use every K class of both projections.
std::vector<int32_t> covering_experts() {
  std::set<uint32_t> gu, dn;
  std::vector<int32_t> picks;
  for (int e = 0; e < kE && (gu.size() < 4 || dn.size() < 4); ++e) {
    const uint32_t g = kRecordK2[ExpertSet::gu_record(e)];
    const uint32_t d = kRecordK2[(ExpertSet::dn_record(e) + 5) % kRecords];
    if (!gu.count(g) || !dn.count(d)) {
      picks.push_back(e);
      gu.insert(g);
      dn.insert(d);
    }
  }
  return picks;
}

// Prefill routing with skew: expert 7 in every token, kRare in token 0 only, 0 never, half the
// rest from 32 warm experts.
constexpr int32_t kRare = kE - 212;  // 300 of 512
void make_skewed_routing(int tokens, uint32_t stream, std::vector<int32_t> &ids, std::vector<float> &weights) {
  std::vector<float> unused;
  make_routing(tokens, stream, 0, ids, weights);  // for the weights
  uint64_t draw = 0;
  for (int t = 0; t < tokens; ++t) {
    int32_t *row = &ids[static_cast<std::size_t>(t) * kTop];
    int n = 0;
    row[n++] = 7;
    if (t == 0) row[n++] = kRare;
    while (n < kTop) {
      const uint32_t h = hash_u32(stream + 7, draw++);
      const int32_t e = (h & 1u) ? static_cast<int32_t>(16 + (h >> 1) % 32) : static_cast<int32_t>((h >> 1) % kE);
      if (e == 0 || e == 7 || e == kRare || std::find(row, row + n, e) != row + n) continue;
      row[n++] = e;
    }
  }
}

struct Call {
  std::vector<uint16_t> x;
  std::vector<int32_t> ids;
  std::vector<float> weights;
  DeviceBytes dx, dids, dw;
  Call(int tokens, uint32_t stream, bool skewed = false)
      : x(make_tokens(tokens, stream, 2.0f)), dx(x.size() * 2), dids(static_cast<std::size_t>(tokens) * kTop * 4),
        dw(static_cast<std::size_t>(tokens) * kTop * 4) {
    if (skewed) {
      make_skewed_routing(tokens, stream + 1, ids, weights);
    } else {
      make_routing(tokens, stream + 1, 3, ids, weights);
    }
    const std::vector<int32_t> cover = covering_experts();
    for (std::size_t i = 0; !skewed && i < cover.size() && i < static_cast<std::size_t>(kTop); ++i) {
      // Token 0 takes the covering experts first (keeping its ids distinct).
      for (int r = 0; r < kTop; ++r) {
        if (ids[r] == cover[i]) ids[r] = ids[i];
      }
      ids[i] = cover[i];
    }
    upload(dx, x);
    upload(dids, ids);
    upload(dw, weights);
  }
};

std::vector<int64_t> run_decode(Buffers &b, const ExpertSet &set, const Call &c, int tokens) {
  b.clear_acc(tokens);
  MOE_RC(ignis_moe_experts_decode(c.dx.p, tokens, c.dids.as<int32_t>(), c.dw.as<float>(),
                                  set.d_slots.as<ignis_moe_slot>(), &b.ws, b.acc.as<int64_t>(), nullptr));
  MOE_CUDA(cudaDeviceSynchronize());
  return download<int64_t>(b.acc.p, static_cast<std::size_t>(tokens) * kH);
}

void check_against_f64(const char *route, const ExpertSet &set, const Call &c, const std::vector<int64_t> &acc,
                       const std::vector<int> &token_list, double bound_l2 = kRelL2, double bound_max = kRelMax) {
  double worst_l2 = 0.0, worst_max = 0.0;
  for (int t : token_list) {
    const std::vector<double> ref = routed_f64(set, &c.ids[static_cast<std::size_t>(t) * kTop],
                                               &c.weights[static_cast<std::size_t>(t) * kTop], token_f64(c.x, t));
    double l2 = 0.0, mx = 0.0;
    rel_errors(fixed_to_f64(acc, t), ref, &l2, &mx);
    worst_l2 = std::max(worst_l2, l2);
    worst_max = std::max(worst_max, mx);
    check(l2 <= bound_l2, std::string(route) + ": token " + std::to_string(t) + " relative L2 error " + std::to_string(l2));
    check(mx <= bound_max, std::string(route) + ": token " + std::to_string(t) + " relative max error " + std::to_string(mx));
  }
  std::printf("  %-28s %zu tokens checked: worst relative L2 %.2e, worst relative max %.2e\n", route,
              token_list.size(), worst_l2, worst_max);
}

void decode_arm(Buffers &b, const ExpertSet &set) {
  for (int tokens : {1, 2, 3, 8}) {
    const Call c(tokens, 600 + 10 * tokens);
    const std::vector<int64_t> acc = run_decode(b, set, c, tokens);
    std::vector<int> all(tokens);
    std::iota(all.begin(), all.end(), 0);
    const std::string name = "decode, " + std::to_string(tokens) + " token(s)";
    check_against_f64(name.c_str(), set, c, acc, all);
  }
}

// The accumulator is the caller's state and the ops add into it: two calls with no combine (and
// no zeroing) between leave exactly twice one call, bit for bit, on both routes.
void accumulator_arm(Buffers &b, const ExpertSet &set) {
  for (bool prefill : {false, true}) {
    const int tokens = prefill ? 40 : 3;
    const Call c(tokens, prefill ? 1301 : 1300, prefill);
    auto call = [&]() {
      MOE_RC(prefill ? ignis_moe_experts_prefill(c.dx.p, tokens, c.dids.as<int32_t>(), c.dw.as<float>(),
                                                 set.d_slots.as<ignis_moe_slot>(), &b.ws, b.acc.as<int64_t>(), nullptr)
                     : ignis_moe_experts_decode(c.dx.p, tokens, c.dids.as<int32_t>(), c.dw.as<float>(),
                                                set.d_slots.as<ignis_moe_slot>(), &b.ws, b.acc.as<int64_t>(), nullptr));
      MOE_CUDA(cudaDeviceSynchronize());
      return download<int64_t>(b.acc.p, static_cast<std::size_t>(tokens) * kH);
    };
    b.clear_acc(tokens);
    const std::vector<int64_t> once = call();
    std::vector<int64_t> twice = once;
    for (int64_t &v : twice) v *= 2;
    check(call() == twice,
          std::string(prefill ? "prefill" : "decode") + ": a second call without combine adds exactly the first again");
  }
  std::printf("  accumulator: a second call without combine adds exactly the first (decode and prefill)\n");
}

std::vector<int64_t> run_prefill(Buffers &b, const ExpertSet &set, const Call &c, int tokens) {
  b.clear_acc(tokens);
  MOE_RC(ignis_moe_experts_prefill(c.dx.p, tokens, c.dids.as<int32_t>(), c.dw.as<float>(), set.d_slots.as<ignis_moe_slot>(),
                                   &b.ws, b.acc.as<int64_t>(), nullptr));
  MOE_CUDA(cudaDeviceSynchronize());
  return download<int64_t>(b.acc.p, static_cast<std::size_t>(tokens) * kH);
}

void prefill_arm(Buffers &b, const ExpertSet &set) {
  for (int tokens : {1, 3, 64, 257, 2048, 4096}) {
    const Call c(tokens, 1200 + tokens, true);
    const std::vector<int64_t> acc = run_prefill(b, set, c, tokens);
    std::vector<int> sample;
    const int step = tokens > 24 ? tokens / 23 : 1;
    for (int t = 0; t < tokens; t += step) sample.push_back(t);
    if (sample.back() != tokens - 1) sample.push_back(tokens - 1);
    const std::string name = "prefill, " + std::to_string(tokens) + " token(s)";
    check_against_f64(name.c_str(), set, c, acc, sample);
    if (tokens == 2048) {
      check(run_prefill(b, set, c, tokens) == acc, "prefill: a second run agrees bit for bit");
    }
  }
}

// The W8A8 route on `route`'s kernels (IGNIS_MOE_PREFILL_W8A8, or its split kernels), on the tiles
// IGNIS_MOE_W8A8_TILES names (`tiles`, set by the caller; nullptr: unset, the plan's): against fp64
// within its bound at every width, the accumulator's digest #825's, and a token's bits independent
// of the call it is in (GitHub #825, #959).
void w8a8_arm(Buffers &b, ExpertSet &set, uint32_t route, const char *tiles = nullptr, const char *wave = nullptr) {
  const std::string label = std::string(route == IGNIS_MOE_PREFILL_W8A8_SPLIT ? "W8A8 split prefill" : "W8A8 prefill") +
                            (tiles != nullptr ? std::string(" (tiles ") + tiles + ")" : "") +
                            (wave != nullptr ? std::string(" (down waves of ") + wave + " tokens)" : "");
  b.ws.prefill_route = route;
  for (const W8A8Digest &want : kW8A8Digests) {
    const int tokens = want.tokens;
    const Call c(tokens, 1200 + tokens, true);
    const std::vector<int64_t> acc = run_prefill(b, set, c, tokens);
    std::vector<int> sample;
    const int step = tokens > 24 ? tokens / 23 : 1;
    for (int t = 0; t < tokens; t += step) sample.push_back(t);
    if (sample.back() != tokens - 1) sample.push_back(tokens - 1);
    const std::string name = label + ", " + std::to_string(tokens) + " token(s)";
    check_against_f64(name.c_str(), set, c, acc, sample, kW8A8RelL2, kW8A8RelMax);
    uint64_t digest = 1469598103934665603ull;
    for (int64_t v : acc) digest = (digest ^ static_cast<uint64_t>(v)) * 1099511628211ull;
    std::printf("  %s, %d token(s): accumulator digest %016llx\n", label.c_str(), tokens, static_cast<unsigned long long>(digest));
    check(digest == want.digest, name + ": the accumulator's digest is not #825's");
  }
  // The same 257 tokens in one call, then in calls of 1, 63 and 193 tokens (each its own grouping,
  // its own items): every token's accumulator the same bits.
  {
    const int tokens = 257;
    const Call c(tokens, 1957, true);
    const std::vector<int64_t> whole = run_prefill(b, set, c, tokens);
    std::vector<int64_t> cut;
    int at = 0;
    for (int n : {1, 63, 193}) {
      std::vector<uint16_t> x(c.x.begin() + static_cast<std::ptrdiff_t>(at) * kH, c.x.begin() + static_cast<std::ptrdiff_t>(at + n) * kH);
      std::vector<int32_t> ids(c.ids.begin() + static_cast<std::ptrdiff_t>(at) * kTop, c.ids.begin() + static_cast<std::ptrdiff_t>(at + n) * kTop);
      std::vector<float> w(c.weights.begin() + static_cast<std::ptrdiff_t>(at) * kTop,
                           c.weights.begin() + static_cast<std::ptrdiff_t>(at + n) * kTop);
      DeviceBytes dx(x.size() * 2), dids(ids.size() * 4), dw(w.size() * 4);
      upload(dx, x);
      upload(dids, ids);
      upload(dw, w);
      b.clear_acc(n);
      MOE_RC(ignis_moe_experts_prefill(dx.p, n, dids.as<int32_t>(), dw.as<float>(), set.d_slots.as<ignis_moe_slot>(), &b.ws,
                                       b.acc.as<int64_t>(), nullptr));
      MOE_CUDA(cudaDeviceSynchronize());
      const std::vector<int64_t> part = download<int64_t>(b.acc.p, static_cast<std::size_t>(n) * kH);
      cut.insert(cut.end(), part.begin(), part.end());
      at += n;
    }
    check(cut == whole, label + ": 257 tokens cut into calls of 1, 63 and 193 differ from one call");
    std::printf("  %s: 257 tokens in one call and in calls of 1, 63 and 193, bit for bit\n", label.c_str());
  }
  b.ws.prefill_route = IGNIS_MOE_PREFILL_F16;
}

void determinism_arm(Buffers &b, ExpertSet &set) {
  struct Route {
    const char *name;
    int tokens;
    bool prefill;
    const char *tiles = nullptr;  // IGNIS_MOE_W8A8_TILES (GitHub #959 round 3), unset when nullptr
    const char *wave = nullptr;   // IGNIS_MOE_W8A8_DOWN_WAVE (round 4), unset when nullptr
  };
  std::vector<Route> routes = {Route{"decode", 3, false}, Route{"prefill", 257, true}, Route{"W8A8 prefill", 257, true}};
#if defined(IGNIS_TEST_QWEN4_35B_A3B)
  routes.push_back(Route{"W8A8 split prefill", 257, true});
  for (const char *tiles : {"64", "down", "128", "128-barrier", "128-ahead", "128-split", "128-hybrid"}) {
    routes.push_back(Route{"W8A8 prefill", 1029, true, tiles});
  }
  routes.push_back(Route{"W8A8 prefill", 1029, true, "128", "128"});  // 17 chunks: nine waves, the last of one chunk
#endif
  for (const Route &route : routes) {
    const std::string n = route.name;
    set_environment("IGNIS_MOE_W8A8_TILES", route.tiles);
    set_environment("IGNIS_MOE_W8A8_DOWN_WAVE", route.wave);
    b.ws.prefill_route = n == "W8A8 prefill" ? IGNIS_MOE_PREFILL_W8A8 : n == "W8A8 split prefill" ? IGNIS_MOE_PREFILL_W8A8_SPLIT : IGNIS_MOE_PREFILL_F16;
    const Call c(route.tokens, route.prefill ? 901 : 900, route.prefill);
    const int tokens = route.tokens;
    auto enqueue = [&](cudaStream_t stream) {
      MOE_CUDA(cudaMemsetAsync(b.acc.p, 0, static_cast<std::size_t>(tokens) * kH * 8, stream));
      if (route.prefill) {
        MOE_RC(ignis_moe_experts_prefill(c.dx.p, tokens, c.dids.as<int32_t>(), c.dw.as<float>(), set.d_slots.as<ignis_moe_slot>(),
                                         &b.ws, b.acc.as<int64_t>(), stream));
      } else {
        MOE_RC(ignis_moe_experts_decode(c.dx.p, tokens, c.dids.as<int32_t>(), c.dw.as<float>(), set.d_slots.as<ignis_moe_slot>(),
                                        &b.ws, b.acc.as<int64_t>(), stream));
      }
    };
    auto result = [&]() { return download<int64_t>(b.acc.p, static_cast<std::size_t>(tokens) * kH); };
    enqueue(nullptr);
    MOE_CUDA(cudaDeviceSynchronize());
    const std::vector<int64_t> first = result();
    enqueue(nullptr);
    MOE_CUDA(cudaDeviceSynchronize());
    check(result() == first, std::string(route.name) + ": a second run agrees bit for bit");

    // Other slot addresses: the records in reverse order.
    std::vector<int> order(2 * kRecords);
    std::iota(order.rbegin(), order.rend(), 0);
    set.place(order);
    enqueue(nullptr);
    MOE_CUDA(cudaDeviceSynchronize());
    check(result() == first, std::string(route.name) + ": records in other slots agree bit for bit");

    // Graph capture and two replays.
    cudaStream_t stream;
    MOE_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    MOE_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    enqueue(stream);
    MOE_CUDA(cudaStreamEndCapture(stream, &graph));
    MOE_CUDA(cudaGraphInstantiate(&exec, graph, 0));
    for (int replay = 0; replay < 2; ++replay) {
      MOE_CUDA(cudaGraphLaunch(exec, stream));
      MOE_CUDA(cudaStreamSynchronize(stream));
      check(result() == first, std::string(route.name) + ": graph replay " + std::to_string(replay + 1) + " agrees bit for bit");
    }
    MOE_CUDA(cudaGraphExecDestroy(exec));
    MOE_CUDA(cudaGraphDestroy(graph));
    MOE_CUDA(cudaStreamDestroy(stream));
    std::vector<int> identity(2 * kRecords);
    std::iota(identity.begin(), identity.end(), 0);
    set.place(identity);
    std::printf("  determinism (%s%s%s%s%s, %d tokens): rerun, other slots and two graph replays compared bit for bit\n", route.name,
                route.tiles != nullptr ? ", tiles " : "", route.tiles != nullptr ? route.tiles : "",
                route.wave != nullptr ? ", down waves of " : "", route.wave != nullptr ? route.wave : "", tokens);
  }
  set_environment("IGNIS_MOE_W8A8_TILES", nullptr);
  set_environment("IGNIS_MOE_W8A8_DOWN_WAVE", nullptr);
}

#if defined(IGNIS_TEST_QWEN4_35B_A3B)
// The words of `a` and `b` (`n` each) that differ, added to `*count`.
__global__ void differing_words(const uint32_t *a, const uint32_t *b, std::size_t n, unsigned long long *count) {
  unsigned long long d = 0;
  for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n;
       i += gridDim.x * static_cast<std::size_t>(blockDim.x)) {
    d += a[i] != b[i] ? 1 : 0;
  }
  if (d != 0) atomicAdd(count, d);
}

// Spec #954's race sweep (GitHub #959): the 128-row gate/up tiles on the stage ring (QGateUpM, the
// default on a 9.x or newer card from 64 rows an expert) gave each stage back (a warp's arrive on its
// empty barrier) before the warp's last loads of the stage, its scales, had landed, as fp8_linear's
// persistent form did with its ldmatrix (#956), so the producers' next copies could overwrite them under
// the read. `tokens` tokens' W8A8 prefill `iterations` times back to back on one stream, on one of two
// calls (alternating: other tokens, other routing), each accumulator compared on the device with the
// 128-row barrier tiles' bits on the same call. On the kernel without the release store none of 4,000
// iterations differed in the run that added this arm (the copies are generic-proxy writes, which the
// arrive's release orders in the PTX memory model; the store makes the SASS keep that order too); a race,
// so a green run promises nothing.
void w8a8_stage_ring_arm(Buffers &b, ExpertSet &set, int tokens, int iterations) {
  namespace plan = ignis::launch_plan;
  plan::DeviceRecord card;
  if (const char *why = plan::current_device_record(&card)) {
    check(false, std::string("the device record: ") + why);
    return;
  }
  const plan::ExpertsW8a8Plan taken = plan::experts_w8a8_plan(card, {kH, kI, true, kE, kTop}, tokens * kTop, 1);
  if (card.major < 9) {
    std::printf("  W8A8 prefill back to back: the 128-row barrier tiles are this card's default, no stage ring\n");
    return;
  }
  check(taken.gate_up_rows == 128 && taken.gate_up_mbar && !taken.gate_up_ahead && taken.gate_up_fed == 0,
        "W8A8 prefill back to back: the default gate/up is the 128-row tiles on the stage ring");
  const std::size_t bytes = static_cast<std::size_t>(tokens) * kH * 8;
  const Call calls[2] = {Call(tokens, 9540, true), Call(tokens, 9541, true)};
  b.ws.prefill_route = IGNIS_MOE_PREFILL_W8A8;
  DeviceBytes want[2] = {DeviceBytes(bytes), DeviceBytes(bytes)};
  set_environment("IGNIS_MOE_W8A8_TILES", "128-barrier");
  for (int h = 0; h < 2; ++h) {
    b.clear_acc(tokens);
    MOE_RC(ignis_moe_experts_prefill(calls[h].dx.p, tokens, calls[h].dids.as<int32_t>(), calls[h].dw.as<float>(),
                                     set.d_slots.as<ignis_moe_slot>(), &b.ws, b.acc.as<int64_t>(), nullptr));
    MOE_CUDA(cudaMemcpy(want[h].p, b.acc.p, bytes, cudaMemcpyDeviceToDevice));
  }
  MOE_CUDA(cudaDeviceSynchronize());  // the references' calls done before the stream below takes the workspace
  set_environment("IGNIS_MOE_W8A8_TILES", nullptr);
  DeviceBytes count(sizeof(unsigned long long));
  MOE_CUDA(cudaMemset(count.p, 0, count.bytes));
  cudaStream_t st = nullptr;
  MOE_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  for (int it = 0; it < iterations; ++it) {
    const Call &c = calls[it & 1];
    MOE_CUDA(cudaMemsetAsync(b.acc.p, 0, bytes, st));
    MOE_RC(ignis_moe_experts_prefill(c.dx.p, tokens, c.dids.as<int32_t>(), c.dw.as<float>(), set.d_slots.as<ignis_moe_slot>(),
                                     &b.ws, b.acc.as<int64_t>(), st));
    differing_words<<<340, 256, 0, st>>>(b.acc.as<uint32_t>(), want[it & 1].as<uint32_t>(), bytes / 4,
                                         count.as<unsigned long long>());
  }
  MOE_CUDA(cudaStreamSynchronize(st));
  MOE_CUDA(cudaGetLastError());
  MOE_CUDA(cudaStreamDestroy(st));
  b.ws.prefill_route = IGNIS_MOE_PREFILL_F16;
  const unsigned long long differing = download<unsigned long long>(count.p, 1)[0];
  check(differing == 0, "W8A8 prefill back to back: " + std::to_string(differing) + " words in " + std::to_string(iterations) +
                            " iterations differ from the 128-row barrier tiles'");
  std::printf("  W8A8 prefill back to back x %d tokens: %d iterations on the stage ring, %llu words differ from the 128-row "
              "barrier tiles'\n", tokens, iterations, differing);
}
#endif

}  // namespace

int main(int argc, char **argv) {
  int devices = 0;
  MOE_CUDA(cudaGetDeviceCount(&devices));
  const uint32_t route = decode_route_arg(argc, argv);
  std::printf("routed experts at %d / %d / %d x top-%d, K in {2, 2.5, 3, 4}; decode route: %s\n", kH, kI, kE, kTop,
              decode_route_name(route).c_str());
  ExpertSet set;
  std::vector<int> identity(2 * kRecords);
  std::iota(identity.begin(), identity.end(), 0);
  set.place(identity);
  Buffers buffers;
  buffers.ws.decode_route = route;
  decode_arm(buffers, set);
  accumulator_arm(buffers, set);
  prefill_arm(buffers, set);
  w8a8_arm(buffers, set, IGNIS_MOE_PREFILL_W8A8);
#if defined(IGNIS_TEST_QWEN4_35B_A3B)
  // GitHub #959 round 3: each tile IGNIS_MOE_W8A8_TILES names, the same digests; a value it does not know
  // fails the call by name.
  for (const char *tiles : {"64", "down", "128", "128-barrier", "128-ahead", "128-split", "128-hybrid"}) {
    set_environment("IGNIS_MOE_W8A8_TILES", tiles);
    w8a8_arm(buffers, set, IGNIS_MOE_PREFILL_W8A8, tiles);
  }
  // Round 4: down's token waves pinned at two grouping chunks, on the 128-row tiles at every width.
  set_environment("IGNIS_MOE_W8A8_TILES", "128");
  set_environment("IGNIS_MOE_W8A8_DOWN_WAVE", "128");
  w8a8_arm(buffers, set, IGNIS_MOE_PREFILL_W8A8, "128", "128");
  set_environment("IGNIS_MOE_W8A8_DOWN_WAVE", nullptr);
  set_environment("IGNIS_MOE_W8A8_TILES", nullptr);
  {
    set_environment("IGNIS_MOE_W8A8_DOWN_WAVE", "100");
    const Call c(3, 77, true);
    buffers.ws.prefill_route = IGNIS_MOE_PREFILL_W8A8;
    const int32_t rc = ignis_moe_experts_prefill(c.dx.p, 3, c.dids.as<int32_t>(), c.dw.as<float>(), set.d_slots.as<ignis_moe_slot>(),
                                                 &buffers.ws, buffers.acc.as<int64_t>(), nullptr);
    buffers.ws.prefill_route = IGNIS_MOE_PREFILL_F16;
    set_environment("IGNIS_MOE_W8A8_DOWN_WAVE", nullptr);
    const std::string why = rc != 0 && ignis_moe_last_error() != nullptr ? ignis_moe_last_error() : "";
    check(rc != 0 && why.find("IGNIS_MOE_W8A8_DOWN_WAVE") != std::string::npos,
          "an IGNIS_MOE_W8A8_DOWN_WAVE that is not a multiple of 64 fails the call by name: got \"" + why + "\"");
    std::printf("  W8A8 prefill, IGNIS_MOE_W8A8_DOWN_WAVE=100: refused (%s)\n", why.c_str());
  }
  {
    set_environment("IGNIS_MOE_W8A8_TILES", "256");
    const Call c(3, 77, true);
    buffers.ws.prefill_route = IGNIS_MOE_PREFILL_W8A8;
    const int32_t rc = ignis_moe_experts_prefill(c.dx.p, 3, c.dids.as<int32_t>(), c.dw.as<float>(), set.d_slots.as<ignis_moe_slot>(),
                                                 &buffers.ws, buffers.acc.as<int64_t>(), nullptr);
    buffers.ws.prefill_route = IGNIS_MOE_PREFILL_F16;
    set_environment("IGNIS_MOE_W8A8_TILES", nullptr);
    const std::string why = rc != 0 && ignis_moe_last_error() != nullptr ? ignis_moe_last_error() : "";
    check(rc != 0 && why.find("IGNIS_MOE_W8A8_TILES") != std::string::npos,
          "an IGNIS_MOE_W8A8_TILES the switch does not know fails the call by name: got \"" + why + "\"");
    std::printf("  W8A8 prefill, IGNIS_MOE_W8A8_TILES=256: refused (%s)\n", why.c_str());
  }
  w8a8_arm(buffers, set, IGNIS_MOE_PREFILL_W8A8_SPLIT);
  if (argc < 2) w8a8_stage_ring_arm(buffers, set, 4096, 4000);  // the default decode route's run alone
#else
  {  // GitHub #959: the split kernels are Qwen4-35B-A3B's set alone; Flash-Next's workspace naming them is refused.
    const Call c(3, 77, true);
    buffers.ws.prefill_route = IGNIS_MOE_PREFILL_W8A8_SPLIT;
    const int32_t rc = ignis_moe_experts_prefill(c.dx.p, 3, c.dids.as<int32_t>(), c.dw.as<float>(), set.d_slots.as<ignis_moe_slot>(),
                                                 &buffers.ws, buffers.acc.as<int64_t>(), nullptr);
    buffers.ws.prefill_route = IGNIS_MOE_PREFILL_F16;
    const std::string why = rc != 0 && ignis_moe_last_error() != nullptr ? ignis_moe_last_error() : "";
    check(rc != 0 && why.find("split") != std::string::npos, "Flash-Next's set refuses the W8A8 split route by name: got \"" + why + "\"");
    std::printf("  W8A8 split prefill: refused by Flash-Next's set (%s)\n", why.c_str());
  }
#endif
  determinism_arm(buffers, set);
  if (g_failed != 0) {
    std::fprintf(stderr, "test_moe_experts: %d failure(s)\n", g_failed);
    return 1;
  }
  std::printf("test_moe_experts: OK\n");
  return 0;
}
