// The MoE router at its real geometry (Flash-Next: 512 experts x 2560, top-10; a second build runs
// Qwen4-35B-A3B's 256 x 2048, top-8) -- OURS (spec flash-next/02
// Acceptance 1, GitHub #300).
//
//   fp64        the fp32 logits against an fp64 dot product, within the bound recursive fp32
//               summation admits for the kernel's chain (stated below); the top-10 set of the
//               BF16-rounded logits against the set of the fp64 logits rounded the same way,
//               exact except at near-ties: a differing expert whose fp64 logit lies within that
//               bound of a BF16 rounding midpoint, where fp32 accumulation can legitimately
//               round either way. Near-ties are counted and printed.
//   selection   exact, no tolerance: from the kernel's own fp32 logits, the host rounds to BF16
//               and sorts by (value descending, expert ascending); ids must match in order.
//               Weights against an fp64 softmax over the same ten values, within BF16's
//               half-ulp plus fp32 slack.
//   checkpoint  against transformers' Qwen4ExpTextTopKRouter recorded on the same inputs
//               (fixtures/flash_next/router_ref.bin, router_ref_qwen4.bin): BF16 logits differ by at most one ulp
//               where cuBLAS's fp32 accumulation rounds differently, sets differ only where
//               such a logit is involved, and the BF16 weights agree.
//   ties        every logit equal (ids 0..9, weights 0.1 in BF16), and twelve experts tied at
//               the top (the ten lowest ids win, ascending).
//   determinism two runs agree bit for bit, and a token's outputs are the same whether it is
//               routed alone, in three, or in the 192-token call.
//   chain       GitHub #837: every logit, at call widths from one token to a 2,048-token prompt
//               chunk (ragged ones included), equals bit for bit the host's restatement of its
//               chain -- each lane's fmaf over its own 16-byte chunks in order, then the xor
//               butterfly over the 32 lanes -- and the logits-only launch writes the same.
//
// GitHub #930: the prompt chunk's route (ignis_moe_router_prefill, logits on the tensor cores) runs
// the fp64, selection, checkpoint, ties, determinism and NaN arms too, its logits held to the
// tensor-core bound below and the checkpoint's agreement to a gate of its own (kMmaCheckpointGate,
// derived there from its measured counts), and:
//   widths      a token's outputs are the same, bit for bit, alone, at another row of a tile, and in
//               calls of 17 to 8,192 tokens (every tile the device picks), and the logits-only
//               launch writes the router's.
//   switch      IGNIS_ROUTER_MMA=0 makes it ignis_moe_router bit for bit; another value fails the
//               prepare, naming the variable. GitHub #926, the full-rate rule (kernel/src/
//               full_rate.h): the route runs from compute capability 12.0; on an older card the
//               prompt route is ignis_moe_router bit for bit with the switch unset too, and the
//               arms above hold the FP32 chain under both entry points.
//   near-ties   on logits of a real router's spread (sd ~1.5) over 8,192 tokens, the tokens whose
//               top-k set differs between the two routes, each explained by an expert whose fp64
//               logit lies within the routes' bounds of a BF16 rounding midpoint; counted, with the
//               score gap at the set's edge, and which route agrees with fp64.
//
// ADR 0006 / docs/agents/testing.md: no SKIP_RETURN_CODE; a missing GPU or fixture fails.

#include "ignis_moe.h"
#include "moe_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iterator>
#include <numeric>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace moe_test;

namespace {

constexpr int H = static_cast<int>(kGeometry.hidden);
constexpr int E = static_cast<int>(kGeometry.experts);
constexpr int K = static_cast<int>(kGeometry.top_k);
#ifdef IGNIS_TEST_QWEN4_35B_A3B
const char *const kReference = "/router_ref_qwen4.bin";
#else
const char *const kReference = "/router_ref.bin";
#endif
// Recursive fp32 summation over the kernel's chain (80 products per lane, then 5 butterfly
// levels) errs by at most ~85 u sum|x w|, u = 2^-24: 5.1e-6. Stated with margin.
constexpr double kLogitRel = 6e-6;
// GitHub #930: the tensor-core route's bound, walked over a logit's k16 slices in the kernel's order
// with S the exact prefix sum: E_i = E_{i-1} + 24 * 2^-23 * (|S_{i-1}| + E_{i-1} + sum_{slice i} |x w|).
// One mma.m16n8k16 adds its 16 exact BF16 products to the accumulator in blocks of at least 4 (the
// finest grouping published for a tensor core); each block's 5 addends are aligned to its largest and
// cut to fp32's 24 bits, losing at most 2^-23 of that largest each, and its result is cut once: at
// most 4 x (5 + 1) such terms a slice, on a card that truncates as on one that rounds.
constexpr double kMmaSlice = 24.0 * 0x1p-23;
// The checkpoint's BF16 logits a route may differ from, per 1,000. The chain: 1 (it measures 18 of
// 98,304 at Flash-Next's geometry and 16 of 49,152 at Qwen4-35B-A3B's, 0.18 and 0.33 per 1,000). The
// tensor cores (GitHub #930): their logits sit up to ~25 times farther from fp64 than the chain's
// (3e-7 against 1.2e-8 of sum|x w|), and differ from the checkpoint's in 111 of 98,304 and 50 of
// 49,152 on the RTX 5090, 1.13 and 1.02 per 1,000; a logit's bits depend on its token and expert
// alone, not the tile or the SM count, so every card that runs the route counts the same. Gated at
// 2, twice the chain's gate and 1.8 times the larger count: room for another order of the k slices
// within the route's bound, not for a route that drifts toward twice the checkpoint's disagreement.
constexpr int kChainCheckpointGate = 1;
constexpr int kMmaCheckpointGate = 2;

// Which entry point a call takes: the decode rounds' (ignis_moe_router, the FP32 chain) or a prompt
// chunk's (ignis_moe_router_prefill, the tensor cores).
enum class Route { Decode, Prefill };

const char *route_name(Route route) { return route == Route::Prefill ? "prompt route" : "decode route"; }

struct Out {
  std::vector<int32_t> ids;
  std::vector<float> weights;
  std::vector<float> logits;
};

Out run(const void *d_x, int tokens, const void *d_w, Route route = Route::Decode) {
  DeviceBytes ids(static_cast<std::size_t>(tokens) * K * 4), w(static_cast<std::size_t>(tokens) * K * 4),
      lg(static_cast<std::size_t>(tokens) * E * 4);
  if (route == Route::Prefill) {
    MOE_RC(ignis_moe_router_prefill(&kGeometry, d_x, tokens, d_w, ids.as<int32_t>(), w.as<float>(), lg.as<float>(),
                                    nullptr));
  } else {
    MOE_RC(ignis_moe_router(&kGeometry, d_x, tokens, d_w, ids.as<int32_t>(), w.as<float>(), lg.as<float>(), nullptr));
  }
  MOE_CUDA(cudaDeviceSynchronize());
  return Out{download<int32_t>(ids.p, static_cast<std::size_t>(tokens) * K),
             download<float>(w.p, static_cast<std::size_t>(tokens) * K),
             download<float>(lg.p, static_cast<std::size_t>(tokens) * E)};
}

// Host selection on BF16-rounded fp32 logits: (value descending, id ascending).
std::vector<int> select_top(const float *logits) {
  std::vector<int> order(E);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
    return bf16_to_f32(f32_to_bf16(logits[a])) > bf16_to_f32(f32_to_bf16(logits[b]));
  });
  order.resize(K);
  return order;
}

// Whether a BF16 rounding midpoint lies within `tol` of `v`: there fp32 accumulation may round
// either way.
bool ambiguous_bf16(double v, double tol) {
  const uint16_t lo = f32_to_bf16(static_cast<float>(v - tol));
  const uint16_t hi = f32_to_bf16(static_cast<float>(v + tol));
  return lo != hi;
}

// A logit in fp64: its value, sum |x w| (the chain's bound is kLogitRel times it) and the
// tensor-core route's walked bound (kMmaSlice).
struct Exact {
  double value, abs, mma;
};

Exact exact_logit(const uint16_t *x, const uint16_t *w) {
  double s = 0.0, a = 0.0, bound = 0.0;
  for (int k0 = 0; k0 < H; k0 += 16) {
    double slice = 0.0, slice_abs = 0.0;
    for (int k = k0; k < k0 + 16; ++k) {
      const double p = static_cast<double>(bf16_to_f32(x[k])) * bf16_to_f32(w[k]);
      slice += p;
      slice_abs += std::fabs(p);
    }
    bound += kMmaSlice * (std::fabs(s) + bound + slice_abs);
    s += slice;
    a += slice_abs;
  }
  return Exact{s, a, bound};
}

// The bound of `route`'s logit on `ex`.
double bound_of(Route route, const Exact &ex) { return route == Route::Prefill ? ex.mma : kLogitRel * ex.abs; }

void fp64_and_selection_arms(const std::vector<uint16_t> &x, const std::vector<uint16_t> &w, int T,
                             const Out &o, const std::vector<uint16_t> &torch_logits,
                             const std::vector<int32_t> &torch_ids, const std::vector<uint16_t> &torch_w,
                             Route route) {
  int logit_bad = 0, near_ties = 0, set_bad = 0, order_bad = 0, weight_bad = 0;
  int torch_logit_diff = 0, torch_logit_far = 0, torch_set_diff = 0, torch_set_unexplained = 0;
  int weights_equal_torch = 0, weights_compared = 0;
  double worst_logit = 0.0, worst_of_bound = 0.0;
  for (int t = 0; t < T; ++t) {
    std::vector<double> l64(E), tol(E);
    for (int e = 0; e < E; ++e) {
      const Exact ex = exact_logit(&x[static_cast<std::size_t>(t) * H], &w[static_cast<std::size_t>(e) * H]);
      const double s = ex.value, a = ex.abs;
      l64[e] = s;
      tol[e] = bound_of(route, ex);
      const double err = std::fabs(o.logits[static_cast<std::size_t>(t) * E + e] - s);
      worst_logit = std::max(worst_logit, a > 0 ? err / a : 0.0);
      worst_of_bound = std::max(worst_of_bound, tol[e] > 0 ? err / tol[e] : 0.0);
      if (err > tol[e]) ++logit_bad;
    }
    // fp64 reference set.
    std::vector<float> l64f(E);
    for (int e = 0; e < E; ++e) l64f[e] = static_cast<float>(l64[e]);
    const std::vector<int> ref = select_top(l64f.data());
    const int32_t *got = &o.ids[static_cast<std::size_t>(t) * K];
    std::set<int> a(ref.begin(), ref.end()), b(got, got + K), diff;
    std::set_symmetric_difference(a.begin(), a.end(), b.begin(), b.end(), std::inserter(diff, diff.begin()));
    if (!diff.empty()) {
      bool explained = false;
      for (int e : diff) explained = explained || ambiguous_bf16(l64[e], tol[e]);
      if (explained) {
        ++near_ties;
      } else {
        ++set_bad;
      }
    }
    // Exact selection from the kernel's own logits.
    const std::vector<int> own = select_top(&o.logits[static_cast<std::size_t>(t) * E]);
    if (!std::equal(own.begin(), own.end(), got)) ++order_bad;
    // Weights against fp64 softmax over the ten BF16 values the kernel chose.
    double m = -INFINITY, sum = 0.0;
    double v[K];
    for (int r = 0; r < K; ++r) {
      v[r] = bf16_to_f32(f32_to_bf16(o.logits[static_cast<std::size_t>(t) * E + got[r]]));
      m = std::max(m, v[r]);
    }
    for (int r = 0; r < K; ++r) sum += std::exp(v[r] - m);
    for (int r = 0; r < K; ++r) {
      const double w64 = std::exp(v[r] - m) / sum;
      const double wk = o.weights[static_cast<std::size_t>(t) * K + r];
      if (std::fabs(wk - w64) > 0x1p-8 * w64 + 1e-7) ++weight_bad;
    }
    // The checkpoint's router on the same inputs.
    if (!torch_logits.empty()) {
      std::set<int> logit_differs;
      for (int e = 0; e < E; ++e) {
        const uint16_t ours = f32_to_bf16(o.logits[static_cast<std::size_t>(t) * E + e]);
        const uint16_t theirs = torch_logits[static_cast<std::size_t>(t) * E + e];
        if (ours != theirs) {
          ++torch_logit_diff;
          logit_differs.insert(e);
          // The checkpoint's value must be a BF16 rounding of something within the fp32
          // accumulation bound of the exact logit, as ours is; near zero that is many ulps.
          const double mag = std::fabs(l64[e]) + tol[e];
          const double ulp = mag > 0 ? std::ldexp(1.0, std::ilogb(mag) - 7) : 0.0;
          if (std::fabs(bf16_to_f32(theirs) - l64[e]) > tol[e] + ulp) ++torch_logit_far;
        }
      }
      std::set<int> c(&torch_ids[static_cast<std::size_t>(t) * K], &torch_ids[static_cast<std::size_t>(t) * K] + K), d;
      std::set_symmetric_difference(c.begin(), c.end(), b.begin(), b.end(), std::inserter(d, d.begin()));
      if (!d.empty()) {
        ++torch_set_diff;
        bool explained = false;
        for (int e : d) explained = explained || logit_differs.count(e) != 0;
        if (!explained) ++torch_set_unexplained;
      } else {
        // Same set: compare weights expert by expert.
        for (int r = 0; r < K; ++r) {
          for (int q = 0; q < K; ++q) {
            if (torch_ids[static_cast<std::size_t>(t) * K + q] == got[r]) {
              ++weights_compared;
              if (f32_to_bf16(o.weights[static_cast<std::size_t>(t) * K + r]) == torch_w[static_cast<std::size_t>(t) * K + q]) {
                ++weights_equal_torch;
              }
            }
          }
        }
      }
    }
  }
  std::printf("  %s: fp64: worst |l32 - l64| / sum|xw| = %.3e (the chain's bound %.1e), worst / its own bound %.3f, "
              "%d logits over it\n",
              route_name(route), worst_logit, kLogitRel, worst_of_bound, logit_bad);
  std::printf("  fp64: top-10 sets: %d near-ties (counted), %d unexplained differences\n", near_ties, set_bad);
  std::printf("  selection: %d tokens out of order, %d weights outside fp64 + bf16 bound\n", order_bad, weight_bad);
  check(logit_bad == 0, "fp32 logits within the stated bound of fp64");
  check(set_bad == 0, "top-10 set equals fp64's except at near-ties");
  check(order_bad == 0, "ids are the (bf16 value desc, id asc) top-10 of the kernel's own logits");
  check(weight_bad == 0, "weights within bf16 half-ulp + fp32 of an fp64 softmax over the ten");
  if (!torch_logits.empty()) {
    std::printf("  checkpoint: %d of %d bf16 logits differ (%d outside the fp32 bound + 1 ulp of fp64); %d token sets differ "
                "(%d unexplained by a differing logit); weights equal %d / %d\n",
                torch_logit_diff, T * E, torch_logit_far, torch_set_diff, torch_set_unexplained,
                weights_equal_torch, weights_compared);
    check(torch_logit_far == 0, "the checkpoint router's bf16 logits are roundings within the fp32 bound of fp64");
    check(torch_set_unexplained == 0, "every set difference with the checkpoint router involves a differing logit");
    // The logits' ratio is each route's own (kChainCheckpointGate, kMmaCheckpointGate); the weights
    // equal the checkpoint's on both (1,920 of 1,920 and 1,536 of 1,536 measured).
    const int gate = route == Route::Decode ? kChainCheckpointGate : kMmaCheckpointGate;
    check(torch_logit_diff * 1000 <= gate * T * E,
          std::string(route_name(route)) + ": bf16 logits equal the checkpoint router's for >= " +
              (gate == 1 ? "99.9%" : "99.8%"));
    check(weights_equal_torch * 100 >= weights_compared * 99, "bf16 weights equal the checkpoint router's for >= 99%");
  }
}

void ties_arm(Route route) {
  const int T = 2;
  std::vector<uint16_t> x(static_cast<std::size_t>(T) * H), w(static_cast<std::size_t>(E) * H);
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = f32_to_bf16(hash_uniform(11, i, 1.0f));
  DeviceBytes dx(x.size() * 2), dw(w.size() * 2);
  upload(dx, x);
  // Every row equal: all the logits tie.
  for (int e = 0; e < E; ++e) {
    for (int k = 0; k < H; ++k) w[static_cast<std::size_t>(e) * H + k] = f32_to_bf16(hash_uniform(12, k, 0.03f));
  }
  upload(dw, w);
  Out o = run(dx.p, T, dw.p, route);
  for (int t = 0; t < T; ++t) {
    for (int r = 0; r < K; ++r) {
      check(o.ids[t * K + r] == r, "all-equal logits: the lowest ids, ascending");
      check(f32_to_bf16(o.weights[t * K + r]) == f32_to_bf16(1.0f / K), "all-equal logits: weights are bf16(1 / top-k)");
    }
  }
  // The last twelve experts tied far above the rest: the lowest of them win, ascending.
  const int first = E - 12;
  for (int e = 0; e < E; ++e) {
    for (int k = 0; k < H; ++k) {
      const float base = e >= first ? (bf16_to_f32(x[k]) > 0 ? 0.05f : -0.05f) : hash_uniform(13 + e, k, 0.01f);
      w[static_cast<std::size_t>(e) * H + k] = f32_to_bf16(base);
    }
  }
  upload(dw, w);
  o = run(dx.p, 1, dw.p, route);
  for (int r = 0; r < K; ++r) check(o.ids[r] == first + r, "twelve tied at the top: the lowest of them, ascending");
  std::printf("  %s: ties: all-equal -> %d..%d, twelve tied -> %d..%d\n", route_name(route), o.ids[0] - first, o.ids[K - 1] - first, o.ids[0], o.ids[K - 1]);
}

// A logit as the kernel's chain computes it: lane l accumulates, from 0 and in order, the products of
// its 16-byte chunks l, l + 32, ... (8 BF16 elements each) with fmaf; then v[l] += v[l ^ m] for m = 16,
// 8, 4, 2, 1. Exact on the host: fmaf and fp32 addition round as the device's do.
float chain_logit(const uint16_t *x, const uint16_t *w) {
  float v[32];
  for (int lane = 0; lane < 32; ++lane) {
    float acc = 0.0f;
    for (int chunk = lane; chunk < H / 8; chunk += 32) {
      for (int j = 0; j < 8; ++j) acc = std::fmaf(bf16_to_f32(x[chunk * 8 + j]), bf16_to_f32(w[chunk * 8 + j]), acc);
    }
    v[lane] = acc;
  }
  for (int m = 16; m > 0; m >>= 1) {
    float next[32];
    for (int lane = 0; lane < 32; ++lane) next[lane] = v[lane] + v[lane ^ m];
    std::copy(next, next + 32, v);
  }
  return v[0];
}

// GitHub #837: calls of every width the program makes, narrow and wide, ragged and whole, each
// logit against chain_logit; the logits-only launch against the router's; a token's selection the
// same in a wide call as alone.
void chain_arm(const DeviceBytes &dw, const std::vector<uint16_t> &w) {
  const int T = 2048;
  std::vector<uint16_t> x(static_cast<std::size_t>(T) * H);
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = f32_to_bf16(hash_uniform(29, i, 2.0f));
  DeviceBytes dx(x.size() * 2);
  upload(dx, x);
  int compared = 0, differ = 0;
  const auto against_chain = [&](const Out &o, int first, const std::vector<int> &tokens) {
    for (int t : tokens) {
      for (int e = 0; e < E; ++e) {
        const float want = chain_logit(&x[static_cast<std::size_t>(first + t) * H], &w[static_cast<std::size_t>(e) * H]);
        ++compared;
        if (std::memcmp(&want, &o.logits[static_cast<std::size_t>(t) * E + e], 4) != 0) ++differ;
      }
    }
  };
  std::vector<int> sampled;
  for (int t = 0; t < 48; ++t) sampled.push_back(t);
  for (int t = 1000; t < 1032; ++t) sampled.push_back(t);
  for (int t = T - 48; t < T; ++t) sampled.push_back(t);
  const Out wide = run(dx.p, T, dw.p);
  against_chain(wide, 0, sampled);
  for (const auto &[first, count] : std::vector<std::pair<int, int>>{{0, 1}, {7, 3}, {100, 16}, {200, 17}, {300, 33}, {500, 200}}) {
    const Out o = run(static_cast<const uint16_t *>(dx.p) + static_cast<std::size_t>(first) * H, count, dw.p);
    std::vector<int> all(static_cast<std::size_t>(count));
    std::iota(all.begin(), all.end(), 0);
    against_chain(o, first, all);
  }
  std::printf("  chain: %d of %d logits differ from the host's restatement of the chain\n", differ, compared);
  check(differ == 0, "every logit is its chain's, bit for bit, at every call width");

  DeviceBytes lg(static_cast<std::size_t>(T) * E * 4);
  MOE_RC(ignis_moe_router_logits(&kGeometry, dx.p, T, dw.p, lg.as<float>(), nullptr));
  MOE_CUDA(cudaDeviceSynchronize());
  check(download<float>(lg.p, static_cast<std::size_t>(T) * E) == wide.logits,
        "the logits-only launch writes the router's logits bit for bit");
  bool alone = true;
  for (int t : {0, 15, 16, 1023, T - 1}) {
    const Out o = run(static_cast<const uint16_t *>(dx.p) + static_cast<std::size_t>(t) * H, 1, dw.p);
    for (int r = 0; r < K; ++r) {
      alone = alone && o.ids[r] == wide.ids[static_cast<std::size_t>(t) * K + r] &&
              o.weights[r] == wide.weights[static_cast<std::size_t>(t) * K + r];
    }
  }
  check(alone, "a token's selection in the 2,048-token call is its selection alone, bit for bit");
}

// Every output of tokens first .. first + count - 1 in `part` equals the same tokens' in `whole`.
bool same_tokens(const Out &part, const Out &whole, int first, int count) {
  for (int t = 0; t < count; ++t) {
    const std::size_t at = static_cast<std::size_t>(first + t);
    for (int r = 0; r < K; ++r) {
      if (part.ids[static_cast<std::size_t>(t) * K + r] != whole.ids[at * K + r] ||
          part.weights[static_cast<std::size_t>(t) * K + r] != whole.weights[at * K + r]) {
        return false;
      }
    }
    if (std::memcmp(&part.logits[static_cast<std::size_t>(t) * E], &whole.logits[at * E], E * 4) != 0) return false;
  }
  return true;
}

// GitHub #930: the prompt route at the widths a prompt's chunks take, up to a solo read of 8,192
// tokens (Flash-Next's served chunk): every token of calls that start anywhere and take every tile
// the device picks, against the same token in the 8,192-token call; the logits-only launch against
// the router's.
void widths_arm(const DeviceBytes &dw) {
  const int T = 8192;
  std::vector<uint16_t> x(static_cast<std::size_t>(T) * H);
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = f32_to_bf16(hash_uniform(29, i, 2.0f));
  DeviceBytes dx(x.size() * 2);
  upload(dx, x);
  const Out whole = run(dx.p, T, dw.p, Route::Prefill);
  DeviceBytes lg(static_cast<std::size_t>(T) * E * 4);
  MOE_RC(ignis_moe_router_logits_prefill(&kGeometry, dx.p, T, dw.p, lg.as<float>(), nullptr));
  MOE_CUDA(cudaDeviceSynchronize());
  check(download<float>(lg.p, static_cast<std::size_t>(T) * E) == whole.logits,
        "the prompt route's logits-only launch writes its router's logits bit for bit");
  int calls = 0, differ = 0;
  for (const auto &[first, count] : std::vector<std::pair<int, int>>{
           {0, 2048}, {4096, 4096}, {7, 1}, {T - 1, 1}, {100, 16}, {200, 17}, {300, 33}, {501, 200}, {1000, 64}, {3001, 1031}}) {
    const Out part = run(static_cast<const uint16_t *>(dx.p) + static_cast<std::size_t>(first) * H, count, dw.p, Route::Prefill);
    ++calls;
    if (!same_tokens(part, whole, first, count)) ++differ;
  }
  std::printf("  widths: %d of %d calls (1 to 4,096 tokens, any start) differ from the 8,192-token call\n", differ, calls);
  check(differ == 0, "the prompt route: a token's outputs do not depend on the call's width or its row in a tile");
}

void set_switch(const char *value) {
#ifdef _WIN32
  _putenv_s("IGNIS_ROUTER_MMA", value);
#else
  setenv("IGNIS_ROUTER_MMA", value, 1);
#endif
}

// GitHub #930: IGNIS_ROUTER_MMA, read at the prepare: `0` makes the prompt route the decode route bit
// for bit, another value fails the prepare by name, and unset again restores the tensor cores.
void switch_arm(const DeviceBytes &dx, const DeviceBytes &dw, int T) {
  set_switch("0");
  MOE_RC(ignis_moe_prepare(&kGeometry));
  bool same = true;
  for (int count : {1, 17, T}) {
    const Out a = run(dx.p, count, dw.p, Route::Prefill), b = run(dx.p, count, dw.p, Route::Decode);
    same = same && a.ids == b.ids && a.weights == b.weights && a.logits == b.logits;
  }
  DeviceBytes la(static_cast<std::size_t>(T) * E * 4), lb(static_cast<std::size_t>(T) * E * 4);
  MOE_RC(ignis_moe_router_logits_prefill(&kGeometry, dx.p, T, dw.p, la.as<float>(), nullptr));
  MOE_RC(ignis_moe_router_logits(&kGeometry, dx.p, T, dw.p, lb.as<float>(), nullptr));
  MOE_CUDA(cudaDeviceSynchronize());
  same = same && download<float>(la.p, static_cast<std::size_t>(T) * E) == download<float>(lb.p, static_cast<std::size_t>(T) * E);
  check(same, "IGNIS_ROUTER_MMA=0: the prompt route is the decode route, bit for bit");
  set_switch("2");
  const int32_t rc = ignis_moe_prepare(&kGeometry);
  const std::string why = rc != 0 ? ignis_moe_last_error() : "";
  std::printf("  switch: IGNIS_ROUTER_MMA=2 -> rc %d (%s)\n", rc, why.c_str());
  check(rc != 0 && why.find("IGNIS_ROUTER_MMA") != std::string::npos, "IGNIS_ROUTER_MMA=2 fails the prepare, by name");
  set_switch("");
  MOE_RC(ignis_moe_prepare(&kGeometry));
  // GitHub #926: the tensor cores' fp32 accumulator runs from compute capability 12.0, outside the
  // full-rate rule (kernel/src/full_rate.h); below it the prepare leaves the prompt route on the chain.
  int device = 0, major = 0;
  MOE_CUDA(cudaGetDevice(&device));
  MOE_CUDA(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
  if (major >= 12) {
    check(run(dx.p, T, dw.p, Route::Prefill).logits != run(dx.p, T, dw.p, Route::Decode).logits,
          "IGNIS_ROUTER_MMA unset again: the prompt route's logits are the tensor cores', not the chain's");
  } else {
    check(run(dx.p, T, dw.p, Route::Prefill).logits == run(dx.p, T, dw.p, Route::Decode).logits,
          "below compute capability 12.0 the prompt route is the chain, bit for bit, with the switch unset");
  }
}

// GitHub #930: the expert choices the tensor cores change, on logits of a real router's spread: 8,192
// tokens through both routes; each token whose top-k set differs is explained by a differing expert
// whose fp64 logit lies within the routes' bounds of a BF16 rounding midpoint, and printed with the
// fp64 gap at its set's edge (the k-th logit less the next) and which route's set fp64's is.
void near_tie_arm() {
  const int T = 8192;
  std::vector<uint16_t> x(static_cast<std::size_t>(T) * H), w(static_cast<std::size_t>(E) * H);
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = f32_to_bf16(hash_uniform(41, i, 2.0f));
  for (std::size_t i = 0; i < w.size(); ++i) w[i] = f32_to_bf16(hash_uniform(42, i, 0.05f));
  DeviceBytes dx(x.size() * 2), dw(w.size() * 2);
  upload(dx, x);
  upload(dw, w);
  const Out chain = run(dx.p, T, dw.p, Route::Decode), mma = run(dx.p, T, dw.p, Route::Prefill);
  double sum = 0.0, sum2 = 0.0;
  long long rounding_differs = 0;
  for (std::size_t i = 0; i < mma.logits.size(); ++i) {
    sum += mma.logits[i];
    sum2 += static_cast<double>(mma.logits[i]) * mma.logits[i];
    rounding_differs += f32_to_bf16(mma.logits[i]) != f32_to_bf16(chain.logits[i]) ? 1 : 0;
  }
  const double n = static_cast<double>(mma.logits.size());
  int differ = 0, unexplained = 0, fp64_chain = 0, fp64_mma = 0, fp64_neither = 0;
  double widest_gap_ulps = 0.0;
  for (int t = 0; t < T; ++t) {
    const std::size_t at = static_cast<std::size_t>(t) * K;
    const std::set<int> a(&chain.ids[at], &chain.ids[at] + K), b(&mma.ids[at], &mma.ids[at] + K);
    if (a == b) continue;
    ++differ;
    std::vector<double> l64(E), tol(E);
    std::vector<float> l64f(E);
    for (int e = 0; e < E; ++e) {
      const Exact ex = exact_logit(&x[static_cast<std::size_t>(t) * H], &w[static_cast<std::size_t>(e) * H]);
      l64[e] = ex.value;
      tol[e] = std::max(bound_of(Route::Decode, ex), bound_of(Route::Prefill, ex));
      l64f[e] = static_cast<float>(ex.value);
    }
    std::set<int> diff;
    std::set_symmetric_difference(a.begin(), a.end(), b.begin(), b.end(), std::inserter(diff, diff.begin()));
    bool explained = false;
    for (int e : diff) explained = explained || ambiguous_bf16(l64[e], tol[e]);
    if (!explained) ++unexplained;
    const std::vector<int> ref = select_top(l64f.data());
    const std::set<int> c(ref.begin(), ref.end());
    fp64_chain += c == a ? 1 : 0;
    fp64_mma += c == b ? 1 : 0;
    fp64_neither += c != a && c != b ? 1 : 0;
    std::vector<double> sorted = l64;
    std::sort(sorted.begin(), sorted.end(), std::greater<double>());
    const double edge = sorted[K - 1], gap = sorted[K - 1] - sorted[K];
    const double ulp = edge != 0.0 ? std::ldexp(1.0, std::ilogb(std::fabs(edge)) - 7) : 0x1p-133;
    widest_gap_ulps = std::max(widest_gap_ulps, gap / ulp);
    if (differ <= 24) {
      std::printf("    token %5d: sets differ in", t);
      for (int e : diff) std::printf(" %d (fp64 %.6f)", e, l64[e]);
      std::printf("; edge %.4f, gap %.3e = %.3f BF16 ulp; fp64's set is the %s\n", edge, gap, gap / ulp,
                  c == a ? "chain's" : c == b ? "tensor cores'" : "neither's");
    }
  }
  std::printf("  near-ties: logits sd %.3f; %lld of %.0f BF16 logits round apart; %d of %d top-%d sets differ (%d unexplained), "
              "widest edge gap %.3f BF16 ulp; fp64's set is the chain's %d, the tensor cores' %d, neither %d\n",
              std::sqrt(sum2 / n - (sum / n) * (sum / n)), rounding_differs, n, differ, T, K, unexplained, widest_gap_ulps,
              fp64_chain, fp64_mma, fp64_neither);
  check(unexplained == 0, "every top-k set the two routes choose apart is a near-tie at a BF16 rounding midpoint");
}

}  // namespace

int main() {
  int devices = 0;
  MOE_CUDA(cudaGetDeviceCount(&devices));
  MOE_RC(ignis_moe_prepare(&kGeometry));
  const auto fx = read_fixture(std::string(IGNIS_FLASH_NEXT_FIXTURE_DIR) + kReference);
  const auto geo = need(fx, "geometry").as<int32_t>();
  const auto amp = need(fx, "amplitudes").as<float>();
  const int T = geo[0];
  check(geo[1] == H && geo[2] == E && geo[3] == K, "the fixture is at this geometry");
  std::vector<uint16_t> x(static_cast<std::size_t>(T) * H), w(static_cast<std::size_t>(E) * H);
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = f32_to_bf16(hash_uniform(static_cast<uint32_t>(geo[4]), i, amp[0]));
  for (std::size_t i = 0; i < w.size(); ++i) w[i] = f32_to_bf16(hash_uniform(static_cast<uint32_t>(geo[5]), i, amp[1]));
  DeviceBytes dx(x.size() * 2), dw(w.size() * 2);
  upload(dx, x);
  upload(dw, w);

  std::printf("router at %d x %d, top-%d, %d tokens\n", E, H, K, T);
  for (const Route route : {Route::Decode, Route::Prefill}) {
    const Out o = run(dx.p, T, dw.p, route);
    fp64_and_selection_arms(x, w, T, o, need(fx, "logits").as<uint16_t>(), need(fx, "ids").as<int32_t>(),
                            need(fx, "weights").as<uint16_t>(), route);

    // Determinism: a second run, and tokens routed alone and in three (on the prompt route, also
    // in 17 and 40: other tiles, the token at another row of one).
    const Out again = run(dx.p, T, dw.p, route);
    check(again.ids == o.ids && again.weights == o.weights && again.logits == o.logits, "two runs agree bit for bit");
    for (int count : route == Route::Prefill ? std::vector<int>{1, 3, 17, 40} : std::vector<int>{1, 3}) {
      const int first = 5;
      const Out part = run(static_cast<const uint16_t *>(dx.p) + static_cast<std::size_t>(first) * H, count, dw.p, route);
      check(same_tokens(part, o, first, count),
            std::string(route_name(route)) + ": tokens routed " + std::to_string(count) +
                " at a time match the 192-token call bit for bit");
    }
    ties_arm(route);

    // A token whose activations are NaN: ten distinct ids in range (0..9, since every logit ranks
    // as -inf), NaN weights for the expert ops to trap on, and its neighbours untouched.
    {
      const int count = 8;
      std::vector<uint16_t> xn(x.begin(), x.begin() + static_cast<std::ptrdiff_t>(count) * H);
      for (int k = 0; k < H; ++k) xn[static_cast<std::size_t>(3) * H + k] = 0x7FC0;
      DeviceBytes dxn(xn.size() * 2);
      upload(dxn, xn);
      const Out n = run(dxn.p, count, dw.p, route);
      bool ok = true;
      for (int r = 0; r < K; ++r) ok = ok && n.ids[3 * K + r] == r && std::isnan(n.weights[3 * K + r]);
      check(ok, "a NaN token gets the lowest ids and NaN weights");
      bool others = true;
      for (int t = 0; t < count; ++t) {
        if (t == 3) continue;
        for (int r = 0; r < K; ++r) {
          others = others && n.ids[t * K + r] == o.ids[t * K + r] && n.weights[t * K + r] == o.weights[t * K + r];
        }
      }
      check(others, "a NaN token leaves the other tokens' selection bit for bit");
      std::printf("  %s: NaN token: ids %d..%d, weight %f\n", route_name(route), n.ids[3 * K], n.ids[3 * K + K - 1],
                  n.weights[3 * K]);
    }
  }
  chain_arm(dw, w);
  widths_arm(dw);
  switch_arm(dx, dw, T);
  near_tie_arm();
  if (g_failed != 0) {
    std::fprintf(stderr, "test_moe_router: %d failure(s)\n", g_failed);
    return 1;
  }
  std::printf("test_moe_router: OK\n");
  return 0;
}
