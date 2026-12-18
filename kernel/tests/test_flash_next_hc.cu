// GitHub #302 (spec flash-next/04): Flash-Next's hyper-connection mix and
// inject (kernel/src/flash_next/hc.cu) -- OURS, not vendored.
//
// At Flash-Next's geometry (4 streams of 2560, rank 320), BF16 weights,
// against an fp64 reference of transformers' Qwen4ExpTextGatedResidual that
// rounds to BF16 exactly where the BF16 module does (every module output) and
// computes in fp64 inside each module:
// - the mix's output and injection weights within a few BF16 ulps (the only
//   difference is fp32 against fp64 accumulation, which can move a rounding
//   by one ulp and carry it through sigmoid and the stream mean). An output
//   is a mean of four streams' terms that can cancel, so its error is
//   measured against the terms' mean magnitude, not against the mean itself:
//   one term's one-ulp move is up to 2^-8 of that term, many times more of
//   a result the terms cancel down to (window 1, 2026-10-05: 4.5e-2 and
//   7.7e-2 against the result, reproduced on the CPU by fp32 against fp64
//   accumulation, which measured 6.4e-3 against the terms);
// - the final mixer (no inject weights) the same;
// - the inject, given the same weights, bit for bit;
// - a mix replayed gives the same bits (partials are summed in a fixed order).
// mix_down / mix_up in both stored formats: BF16, and FP8 row-scale as the
// artifact stores them (the reference's weights are then scale * e4m3(code)).
// Rows 1, 3, 8 (decode lanes, up to the decode route's ceiling), 9 (the first
// row count past it) and 1100 (past one 1024-row wave).
// GitHub #306: the decode route's norm folded into its down launch at up to
// three rows (fn_hc_set_decode_fused) against the three-launch route, bit for
// bit, over a scratch arena poisoned before each run; IGNIS_FN_HC_FUSED=0 at
// the first mix keeps three launches. And the previous sublayer's inject (and
// combine) folded into the next mix (fn_hc_mix_after) against the combine, the
// inject and the mix one after another: x, the injection weights, the residual,
// the combined y and the zeroed accumulator, bit for bit (after_case); past
// one row (GitHub #823) the inject inside the overlap route's mix up to its
// geometry's kInjectFoldRows, and a combine and its inject in one launch.
// The overlap route (FP8 projections, every independent load at its launches'
// entry, up to two or three rows by the geometry the up launch a programmatic
// dependent of the down launch; GitHub #819, #823: no switch of its own, at
// both models' geometries) against the decode route it replaced
// (fn_hc_mix_without_overlap) at 1..8 rows, every kind of call, bit for bit,
// eager and from its captured graph, and at every width with its up launch a
// plain launch, as a card below compute capability 9.0 runs it (overlap_case);
// its old switch IGNIS_FN_HC_OVERLAP_FUSED=0, set at the start, turns it off
// nowhere.
// GitHub #981: the overlap route lets the launch behind the mix start before x
// is written: an FP8 product of x behind each of six mixes in a replayed graph,
// at 1..8 rows, against the same launches run one at a time, bit for bit
// (released_case).
// GitHub #879: from 65 rows, a pending inject inside each wave's norm and, with
// FP8 projections, the two products with the activation and the reduce in
// their epilogues, against the route of before (fn_hc_set_prefill_fused off)
// at 9 to 2,048 rows, every kind of call, bit for bit, eager and from its
// captured graph, with its launch counts (prefill_case); mix_case's 1027 and
// 1100 rows hold the route against the reference.
// GitHub #862: under IGNIS_SM120A_ROUTES=0 the load's prepares take neither the
// prefill route's products (hc_prefill::here() false) nor the MoE decode
// clusters (a cluster size of 0), as a card without the sm_120a image; unset
// again, both are the card's own (routes_switch, run last).
// GitHub #986: a verify call of 9 to 64 rows (GitHub #987: from fewer where the
// load names them) on the verify route (hc_verify.h,
// Qwen4-35B-A3B's geometry with FP8 projections where HcWeights::verify_launch
// is set) against the fp64 module and the decode route's launches of 8, within
// the bound verify_bound derives, the injection weights bit for bit, each row the
// same bits at any width and place; a pending combine in one launch past 8 rows;
// and where the route does not run, the decode route's bits (verify_case).
//
// GPU test (ADR 0006): no SKIP_RETURN_CODE, a missing device fails.

#include "flash_next/fusion.h"
#include "flash_next/hc.h"
#include "flash_next/hc_prefill.h"
#include "flash_next/hc_verify.h"

#include "ignis_fp8_linear.h"
#include "ignis_moe.h"
#include "moe_geometry.h"

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

namespace {

int g_failed = 0;

void check(bool ok, const std::string &label) {
  if (!ok) {
    std::fprintf(stderr, "  FAIL: %s\n", label.c_str());
    ++g_failed;
  }
}

void cuda_ok(cudaError_t err, const char *what) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "FATAL: %s: %s\n", what, cudaGetErrorString(err));
    std::exit(EXIT_FAILURE);
  }
}

uint32_t lcg(uint32_t &state) {
  state = state * 1664525U + 1013904223U;
  return state;
}

uint16_t bf16_bits(double v) {
  const float f = static_cast<float>(v);
  uint32_t u;
  std::memcpy(&u, &f, 4);
  const uint32_t rounding = 0x7FFFU + ((u >> 16) & 1U);
  return static_cast<uint16_t>((u + rounding) >> 16);
}

double bf16_value(uint16_t bits) {
  const uint32_t u = static_cast<uint32_t>(bits) << 16;
  float v;
  std::memcpy(&v, &u, 4);
  return v;
}

double bf(double v) {
  return bf16_value(bf16_bits(v));
}

std::vector<uint16_t> random_bf16(std::size_t n, double scale, uint32_t seed) {
  std::vector<uint16_t> out(n);
  for (auto &v : out) {
    const double u = static_cast<double>(lcg(seed) >> 8) / 16777216.0 * 2.0 - 1.0;
    v = bf16_bits(u * scale);
  }
  return out;
}

double e4m3_value(uint8_t code) {
  const int sign = (code & 0x80) ? -1 : 1;
  const int exponent = (code >> 3) & 0xF;
  const int mantissa = code & 0x7;
  if (exponent == 0) {
    return sign * std::ldexp(mantissa / 8.0, -6);
  }
  return sign * std::ldexp(1.0 + mantissa / 8.0, exponent - 7);
}

// An FP8 row-scale payload (flash-next-layout.md 6.1) of uniform values in +-`scale`:
// codes [rows][cols], then BF16 scales at the next multiple of 256 bytes.
// `value` gets each weight as the reference reads it, scale * e4m3(code).
std::vector<uint8_t> fp8_payload(int rows, int cols, double scale, uint32_t seed, std::vector<double> &value) {
  const std::size_t codes = static_cast<std::size_t>(rows) * cols;
  const std::size_t scales_at = (codes + 255) / 256 * 256;
  std::vector<uint8_t> payload(scales_at + static_cast<std::size_t>(rows) * 2, 0);
  value.assign(codes, 0.0);
  for (int r = 0; r < rows; ++r) {
    const uint16_t bits = bf16_bits(scale / 448.0 * (0.75 + static_cast<double>(lcg(seed) % 64) / 128.0));
    std::memcpy(&payload[scales_at + static_cast<std::size_t>(r) * 2], &bits, 2);
    for (int c = 0; c < cols; ++c) {
      const double u = static_cast<double>(lcg(seed) >> 8) / 16777216.0 * 2.0 - 1.0;
      const std::size_t i = static_cast<std::size_t>(r) * cols + c;
      payload[i] = __nv_cvt_float_to_fp8(static_cast<float>(u * 448.0), __NV_SATFINITE, __NV_E4M3);
      value[i] = e4m3_value(payload[i]) * bf16_value(bits);
    }
  }
  return payload;
}

std::vector<double> bf16_values(const std::vector<uint16_t> &bits) {
  std::vector<double> out(bits.size());
  for (std::size_t i = 0; i < bits.size(); ++i) {
    out[i] = bf16_value(bits[i]);
  }
  return out;
}

template <typename T>
T *upload(const std::vector<T> &host) {
  T *dev = nullptr;
  cuda_ok(cudaMalloc(&dev, host.size() * sizeof(T)), "cudaMalloc");
  cuda_ok(cudaMemcpy(dev, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
  return dev;
}

constexpr int kStreams = 4;
using moe_test::kGeometry;
constexpr int kHidden = static_cast<int>(kGeometry.hidden);
constexpr int kWidth = kStreams * kHidden;
constexpr int kRank = kHidden / 8;  // both models' mix rank
// The rows up to which the overlap route folds a pending inject with no combine into its down launch
// past one row (hc.cu's kInjectFoldRows, GitHub #823): Qwen4-35B-A3B's 4, Flash-Next's 2.
constexpr int kInjectFoldRows = kHidden == 2048 ? 4 : 2;
// The rows from which a call takes the prefill route's fusions (hc.cu's kPrefillFusedRows, GitHub
// #879): past every verify round's.
constexpr int kPrefillFusedRows = 65;
constexpr double kEps = 1e-6;

// The reference's weights: hc_norm and block_inject BF16, mix_down / mix_up as
// the device's format decodes them.
struct Weights {
  std::vector<uint16_t> norm, inject;
  std::vector<double> down, up;
};

// The BF16 module, in fp64 between its roundings.
// `terms[h]` is the mean magnitude of the four stream terms x[h] averages.
void reference_mix(const Weights &w, const std::vector<uint16_t> &hidden, int row, bool with_inject,
                   std::vector<double> &x, std::vector<double> &terms, std::vector<double> &inj) {
  std::vector<double> normed(kWidth);
  for (int s = 0; s < kStreams; ++s) {
    double squares = 0.0;
    for (int h = 0; h < kHidden; ++h) {
      const double v = bf16_value(hidden[static_cast<std::size_t>(row) * kWidth + s * kHidden + h]);
      squares += v * v;
    }
    const double inv = 1.0 / std::sqrt(squares / kHidden + kEps);
    for (int h = 0; h < kHidden; ++h) {
      const int i = s * kHidden + h;
      normed[i] = bf(bf16_value(hidden[static_cast<std::size_t>(row) * kWidth + i]) * inv *
                     (1.0 + bf16_value(w.norm[i])));
    }
  }
  std::vector<double> act(kRank);
  for (int k = 0; k < kRank; ++k) {
    double d = 0.0;
    for (int i = 0; i < kWidth; ++i) {
      d += w.down[static_cast<std::size_t>(k) * kWidth + i] * normed[i];
    }
    const double scaled = bf(bf(d) / kStreams);
    act[k] = bf(scaled / (1.0 + std::exp(-scaled)));
  }
  x.assign(kHidden, 0.0);
  terms.assign(kHidden, 0.0);
  for (int h = 0; h < kHidden; ++h) {
    double sum = 0.0;
    double magnitude = 0.0;
    for (int s = 0; s < kStreams; ++s) {
      const int i = s * kHidden + h;
      double u = 0.0;
      for (int k = 0; k < kRank; ++k) {
        u += w.up[static_cast<std::size_t>(i) * kRank + k] * act[k];
      }
      const double m = bf(1.0 / (1.0 + std::exp(-bf(u))));
      sum += bf(m * normed[i]);
      magnitude += std::fabs(bf(m * normed[i]));
    }
    x[h] = bf(sum / kStreams);
    terms[h] = magnitude / kStreams;
  }
  inj.assign(kStreams, 0.0);
  if (with_inject) {
    for (int s = 0; s < kStreams; ++s) {
      double raw = 0.0;
      for (int i = 0; i < kWidth; ++i) {
        raw += bf16_value(w.inject[static_cast<std::size_t>(s) * kWidth + i]) * normed[i];
      }
      const double gate = bf(1.0 / (1.0 + std::exp(-bf(bf(raw) / kStreams))));
      inj[s] = bf(2.0 * gate);
    }
  }
}

void mix_case(const Weights &w, const ignis::flash_next::HcWeights &dw, const char *format, int rows,
              bool with_inject, ninfer::DeviceArena &scratch) {
  const std::string label = std::string(with_inject ? "mix" : "final mixer") + " (" + format + "), " +
                            std::to_string(rows) + " rows";
  const auto hidden = random_bf16(static_cast<std::size_t>(rows) * kWidth, 2.0, 0x4C0U + rows);
  auto *d_hidden = upload(hidden);
  void *d_x = nullptr;
  float *d_inj = nullptr;
  cuda_ok(cudaMalloc(&d_x, static_cast<std::size_t>(rows) * kHidden * 2), "cudaMalloc x");
  cuda_ok(cudaMalloc(&d_inj, static_cast<std::size_t>(rows) * kStreams * 4), "cudaMalloc inj");
  ignis::flash_next::Geometry g;
  g.streams = kStreams;
  g.hidden = kHidden;
  g.hc_rank = kRank;
  g.rms_norm_eps = static_cast<float>(kEps);
  check(scratch.capacity() >= ignis::flash_next::fn_hc_mix_scratch_bytes(g, rows),
        label + ": the scratch the test reserved holds the mix's own figure");
  ignis::flash_next::HcWeights weights = dw;
  if (!with_inject) {
    weights.block_inject = nullptr;
  }
  check(ignis::flash_next::fn_hc_mix(g, weights, d_hidden, rows, d_x, with_inject ? d_inj : nullptr,
                                     scratch, nullptr) == 0,
        label + ": runs: " + ignis::flash_next::fn_last_error());
  cuda_ok(cudaDeviceSynchronize(), "sync");
  std::vector<uint16_t> x(static_cast<std::size_t>(rows) * kHidden);
  std::vector<float> inj(static_cast<std::size_t>(rows) * kStreams);
  cuda_ok(cudaMemcpy(x.data(), d_x, x.size() * 2, cudaMemcpyDeviceToHost), "download x");
  cuda_ok(cudaMemcpy(inj.data(), d_inj, inj.size() * 4, cudaMemcpyDeviceToHost), "download inj");

  // Replayed, the same bits.
  check(ignis::flash_next::fn_hc_mix(g, weights, d_hidden, rows, d_x, with_inject ? d_inj : nullptr,
                                     scratch, nullptr) == 0,
        label + ": runs again: " + ignis::flash_next::fn_last_error());
  cuda_ok(cudaDeviceSynchronize(), "sync");
  std::vector<uint16_t> x2(x.size());
  std::vector<float> inj2(inj.size());
  cuda_ok(cudaMemcpy(x2.data(), d_x, x2.size() * 2, cudaMemcpyDeviceToHost), "download x");
  cuda_ok(cudaMemcpy(inj2.data(), d_inj, inj2.size() * 4, cudaMemcpyDeviceToHost), "download inj");
  check(x2 == x && (!with_inject || std::memcmp(inj2.data(), inj.data(), inj.size() * 4) == 0),
        label + ": a second run gives the same bits");

  // Check a spread of rows (all of them when few) and the last three (a
  // narrow last wave takes the decode route): the reference is slow.
  std::vector<int> checked;
  for (int row = 0; row < rows; row += rows > 16 ? 137 : 1) {
    checked.push_back(row);
  }
  for (int row = std::max(checked.back() + 1, rows - 3); row < rows; ++row) {
    checked.push_back(row);
  }
  double worst = 0.0;
  int bad = 0;
  for (int row : checked) {
    std::vector<double> rx, rterms, rinj;
    reference_mix(w, hidden, row, with_inject, rx, rterms, rinj);
    double rms = 0.0;
    for (double v : rx) {
      rms += v * v;
    }
    rms = std::sqrt(rms / kHidden);
    for (int h = 0; h < kHidden; ++h) {
      const double got = bf16_value(x[static_cast<std::size_t>(row) * kHidden + h]);
      const double err = std::fabs(got - rx[h]) / (rterms[h] + 1e-3 * rms);
      worst = std::max(worst, err);
      bad += err > std::ldexp(1.0, -6) ? 1 : 0;
    }
    for (int s = 0; with_inject && s < kStreams; ++s) {
      bad += std::fabs(inj[static_cast<std::size_t>(row) * kStreams + s] - rinj[s]) >
                     std::ldexp(std::fabs(rinj[s]), -6)
                 ? 1
                 : 0;
    }
  }
  check(bad == 0, label + ": " + std::to_string(bad) + " values past 2^-6 of the reference");
  std::printf("  %s: worst error against the terms %.2e\n", label.c_str(), worst);

  // The inject, given these weights: bit for bit.
  if (with_inject) {
    const auto y = random_bf16(static_cast<std::size_t>(rows) * kHidden, 1.0, 0x1E7U + rows);
    auto *d_y = upload(y);
    check(ignis::flash_next::fn_hc_inject(g, d_y, d_inj, rows, d_hidden, nullptr) == 0,
          label + ": inject runs: " + ignis::flash_next::fn_last_error());
    cuda_ok(cudaDeviceSynchronize(), "sync");
    std::vector<uint16_t> out(hidden.size());
    cuda_ok(cudaMemcpy(out.data(), d_hidden, out.size() * 2, cudaMemcpyDeviceToHost), "download hidden");
    int mismatched = 0;
    for (int row = 0; row < rows; ++row) {
      for (int s = 0; s < kStreams; ++s) {
        for (int h = 0; h < kHidden; ++h) {
          const std::size_t i = static_cast<std::size_t>(row) * kWidth + s * kHidden + h;
          const double injection = bf(bf16_value(y[static_cast<std::size_t>(row) * kHidden + h]) *
                                      inj[static_cast<std::size_t>(row) * kStreams + s]);
          mismatched += bf16_bits(bf16_value(hidden[i]) + injection) != out[i] ? 1 : 0;
        }
      }
    }
    check(mismatched == 0, label + ": inject differs from BF16 add-of-product in " +
                               std::to_string(mismatched) + " elements");
    cudaFree(d_y);
  }
  cudaFree(d_hidden);
  cudaFree(d_x);
  cudaFree(d_inj);
}

// The kernel nodes one fn_hc_mix call captures into a graph.
int kernel_nodes(const ignis::flash_next::Geometry &g, const ignis::flash_next::HcWeights &w, const void *hidden,
                 int rows, void *x, float *inj, ninfer::DeviceArena &scratch) {
  cudaStream_t stream = nullptr;
  cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
  cudaGraph_t graph = nullptr;
  cuda_ok(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
  const int32_t rc = ignis::flash_next::fn_hc_mix(g, w, hidden, rows, x, inj, scratch, stream);
  cuda_ok(cudaStreamEndCapture(stream, &graph), "end capture");
  std::size_t count = 0;
  cuda_ok(cudaGraphGetNodes(graph, nullptr, &count), "cudaGraphGetNodes");
  std::vector<cudaGraphNode_t> nodes(count);
  cuda_ok(cudaGraphGetNodes(graph, nodes.data(), &count), "cudaGraphGetNodes");
  int kernels = 0;
  for (cudaGraphNode_t node : nodes) {
    cudaGraphNodeType type;
    cuda_ok(cudaGraphNodeGetType(node, &type), "cudaGraphNodeGetType");
    kernels += type == cudaGraphNodeTypeKernel ? 1 : 0;
  }
  cuda_ok(cudaGraphDestroy(graph), "cudaGraphDestroy");
  cuda_ok(cudaStreamDestroy(stream), "cudaStreamDestroy");
  return rc == 0 ? kernels : -1;
}

// Whether a fused mix of these weights at `rows` rows takes the overlap route (hc.cu): FP8 mix_down
// and mix_up at the model's geometry, up to the decode route's 8 rows.
bool overlap_takes(const ignis::flash_next::HcWeights &w, int rows) {
  namespace fn = ignis::flash_next;
  return rows <= 8 && w.mix_down.format == fn::WeightFormat::Fp8RowScale &&
         w.mix_up.format == fn::WeightFormat::Fp8RowScale;
}

// GitHub #306 (fusion study): the decode route with its norm folded into the down projection
// (fn_hc_set_decode_fused) gives the three-launch route's bits, in two launches at up to three
// rows; past three rows the switch changes nothing, but on the overlap route, which folds it at
// every decode width.
void fused_case(const ignis::flash_next::HcWeights &dw, const char *format, int rows, bool with_inject,
                ninfer::DeviceArena &scratch) {
  const std::string label = std::string("fused norm, ") + (with_inject ? "mix" : "final mixer") + " (" + format +
                            "), " + std::to_string(rows) + " rows";
  const auto hidden = random_bf16(static_cast<std::size_t>(rows) * kWidth, 2.0, 0xF05U + rows);
  auto *d_hidden = upload(hidden);
  void *d_x = nullptr;
  float *d_inj = nullptr;
  cuda_ok(cudaMalloc(&d_x, static_cast<std::size_t>(rows) * kHidden * 2), "cudaMalloc x");
  cuda_ok(cudaMalloc(&d_inj, static_cast<std::size_t>(rows) * kStreams * 4), "cudaMalloc inj");
  ignis::flash_next::Geometry g;
  g.streams = kStreams;
  g.hidden = kHidden;
  g.hc_rank = kRank;
  g.rms_norm_eps = static_cast<float>(kEps);
  ignis::flash_next::HcWeights weights = dw;
  if (!with_inject) {
    weights.block_inject = nullptr;
  }
  float *inj = with_inject ? d_inj : nullptr;
  std::vector<uint16_t> x[2];
  std::vector<float> injections[2];
  int nodes[2] = {};
  for (int fused = 0; fused < 2; ++fused) {
    ignis::flash_next::fn_hc_set_decode_fused(fused == 1);
    // NaN everywhere a run reads or writes, so neither route can pass on what the other left.
    cuda_ok(cudaMemset(static_cast<char *>(scratch.base()) + scratch.used(), 0xFF, scratch.capacity() - scratch.used()),
            "poison the scratch");
    cuda_ok(cudaMemset(d_x, 0xFF, static_cast<std::size_t>(rows) * kHidden * 2), "poison x");
    cuda_ok(cudaMemset(d_inj, 0xFF, static_cast<std::size_t>(rows) * kStreams * 4), "poison inj");
    check(ignis::flash_next::fn_hc_mix(g, weights, d_hidden, rows, d_x, inj, scratch, nullptr) == 0,
          label + ": runs: " + ignis::flash_next::fn_last_error());
    cuda_ok(cudaDeviceSynchronize(), "sync");
    x[fused].resize(static_cast<std::size_t>(rows) * kHidden);
    injections[fused].resize(static_cast<std::size_t>(rows) * kStreams);
    cuda_ok(cudaMemcpy(x[fused].data(), d_x, x[fused].size() * 2, cudaMemcpyDeviceToHost), "download x");
    cuda_ok(cudaMemcpy(injections[fused].data(), d_inj, injections[fused].size() * 4, cudaMemcpyDeviceToHost),
            "download inj");
    nodes[fused] = kernel_nodes(g, weights, d_hidden, rows, d_x, inj, scratch);
  }
  ignis::flash_next::fn_hc_set_decode_fused(true);
  check(x[1] == x[0], label + ": x is the three-launch route's, bit for bit");
  check(!with_inject || std::memcmp(injections[1].data(), injections[0].data(), injections[0].size() * 4) == 0,
        label + ": the injection weights are the three-launch route's, bit for bit");
  if (overlap_takes(dw, rows)) {
    check(nodes[0] == 3 && nodes[1] == 2, label + ": 3 launches unfused, 2 on the overlap route (got " +
                                              std::to_string(nodes[0]) + ", " + std::to_string(nodes[1]) + ")");
  } else if (rows <= 3) {
    check(nodes[0] == 3 && nodes[1] == 2, label + ": 3 launches unfused, 2 fused (got " + std::to_string(nodes[0]) +
                                              ", " + std::to_string(nodes[1]) + ")");
  } else {
    check(nodes[0] == nodes[1] && nodes[0] >= 3,
          label + ": past three rows the switch changes no launch (got " + std::to_string(nodes[0]) + ", " +
              std::to_string(nodes[1]) + ")");
  }
  cudaFree(d_hidden);
  cudaFree(d_x);
  cudaFree(d_inj);
}

// The kernel nodes `launch(stream)` captures into a graph, or -1 when it fails.
template <class Launch>
int captured_kernels(Launch launch) {
  cudaStream_t stream = nullptr;
  cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
  cudaGraph_t graph = nullptr;
  cuda_ok(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
  const int32_t rc = launch(stream);
  cuda_ok(cudaStreamEndCapture(stream, &graph), "end capture");
  std::size_t count = 0;
  cuda_ok(cudaGraphGetNodes(graph, nullptr, &count), "cudaGraphGetNodes");
  std::vector<cudaGraphNode_t> nodes(count);
  cuda_ok(cudaGraphGetNodes(graph, nodes.data(), &count), "cudaGraphGetNodes");
  int kernels = 0;
  for (cudaGraphNode_t node : nodes) {
    cudaGraphNodeType type;
    cuda_ok(cudaGraphNodeGetType(node, &type), "cudaGraphNodeGetType");
    kernels += type == cudaGraphNodeTypeKernel ? 1 : 0;
  }
  cuda_ok(cudaGraphDestroy(graph), "cudaGraphDestroy");
  cuda_ok(cudaStreamDestroy(stream), "cudaStreamDestroy");
  return rc == 0 ? kernels : -1;
}

// GitHub #306, step 2: the previous sublayer's inject -- with `combine`, the MoE's, its combine
// first -- folded into the next mix (fn_hc_mix_after, fusion.h's Inject) against the combine, the
// inject and the mix launched one after another: the mix's x and injection weights, the residual
// it leaves, the combined y it stores and the accumulator it zeroes, bit for bit, each run over a
// poisoned arena and poisoned outputs; 2 launches folded at one row, 3 (4 with the combine)
// unfolded; past one row, folded (GitHub #823), the inject inside the mix where the overlap route
// takes it (FP8 projections) up to kInjectFoldRows, and the combine and the inject in one launch
// before the mix, where unfolded they take one and two.
void after_case(const ignis::flash_next::HcWeights &dw, const char *format, int rows, bool combine,
                ninfer::DeviceArena &scratch) {
  namespace fn = ignis::flash_next;
  const std::string label = std::string("folded ") + (combine ? "combine and inject" : "inject") + " (" + format +
                            "), " + std::to_string(rows) + " rows";
  const std::size_t residual_n = static_cast<std::size_t>(rows) * kWidth;
  const std::size_t row_n = static_cast<std::size_t>(rows) * kHidden;
  const auto hidden = random_bf16(residual_n, 2.0, 0xAF0U + rows);
  const auto y_in = random_bf16(row_n, 1.0, 0xAF1U + rows);
  std::vector<float> inj_prev(static_cast<std::size_t>(rows) * kStreams);
  uint32_t seed = 0xAF2U + rows;
  for (auto &v : inj_prev) {
    v = static_cast<float>(bf(2.0 * static_cast<double>(lcg(seed) >> 8) / 16777216.0));
  }
  // The combine's operands: a routed sum in the experts' fixed point (2^-32 units), the shared
  // expert's fp32 output, the MoE mix's x and the gate weight.
  std::vector<long long> acc(row_n);
  std::vector<float> shared(row_n);
  for (std::size_t i = 0; i < row_n; ++i) {
    const double routed = static_cast<double>(lcg(seed) >> 8) / 16777216.0 * 4.0 - 2.0;
    acc[i] = static_cast<long long>(std::llround(routed * 4294967296.0));
    shared[i] = static_cast<float>(static_cast<double>(lcg(seed) >> 8) / 16777216.0 * 2.0 - 1.0);
  }
  const auto combine_x = random_bf16(row_n, 1.0, 0xAF3U + rows);
  const auto w_gate = random_bf16(kHidden, 0.05, 0xAF4U);
  auto *d_hidden = upload(hidden);
  auto *d_y = upload(y_in);
  auto *d_inj_prev = upload(inj_prev);
  auto *d_acc = upload(acc);
  auto *d_shared = upload(shared);
  auto *d_cx = upload(combine_x);
  auto *d_gate = upload(w_gate);
  void *d_x = nullptr;
  float *d_inj = nullptr;
  cuda_ok(cudaMalloc(&d_x, row_n * 2), "cudaMalloc x");
  cuda_ok(cudaMalloc(&d_inj, static_cast<std::size_t>(rows) * kStreams * 4), "cudaMalloc inj");
  fn::Geometry g;
  g.streams = kStreams;
  g.hidden = kHidden;
  g.hc_rank = kRank;
  g.rms_norm_eps = static_cast<float>(kEps);
  fn::PendingInject pending;
  pending.y = d_y;
  pending.inj = d_inj_prev;
  if (combine) {
    pending.acc = reinterpret_cast<int64_t *>(d_acc);
    pending.shared = d_shared;
    pending.x = d_cx;
    pending.w_gate = d_gate;
  }
  // Every run starts from the same operands: the residual and the accumulator are rewritten,
  // y (with a combine) poisoned.
  const auto reset = [&] {
    cuda_ok(cudaMemcpy(d_hidden, hidden.data(), residual_n * 2, cudaMemcpyHostToDevice), "reset hidden");
    cuda_ok(cudaMemcpy(d_acc, acc.data(), row_n * 8, cudaMemcpyHostToDevice), "reset acc");
    if (combine) {
      cuda_ok(cudaMemset(d_y, 0xFF, row_n * 2), "poison y");
    } else {
      cuda_ok(cudaMemcpy(d_y, y_in.data(), row_n * 2, cudaMemcpyHostToDevice), "reset y");
    }
  };
  std::vector<uint16_t> x[2], residual[2], y[2];
  std::vector<float> injections[2];
  std::vector<long long> acc_after[2];
  int nodes[2] = {};
  for (int folded = 0; folded < 2; ++folded) {
    fn::set_fused(fn::Fusion::Inject, folded == 1);
    reset();
    cuda_ok(cudaMemset(static_cast<char *>(scratch.base()) + scratch.used(), 0xFF, scratch.capacity() - scratch.used()),
            "poison the scratch");
    cuda_ok(cudaMemset(d_x, 0xFF, row_n * 2), "poison x");
    cuda_ok(cudaMemset(d_inj, 0xFF, static_cast<std::size_t>(rows) * kStreams * 4), "poison inj");
    check(fn::fn_hc_mix_after(g, dw, pending, d_hidden, rows, d_x, d_inj, scratch, nullptr) == 0,
          label + ": runs: " + fn::fn_last_error());
    cuda_ok(cudaDeviceSynchronize(), "sync");
    x[folded].resize(row_n);
    residual[folded].resize(residual_n);
    y[folded].resize(row_n);
    injections[folded].resize(static_cast<std::size_t>(rows) * kStreams);
    acc_after[folded].resize(row_n);
    cuda_ok(cudaMemcpy(x[folded].data(), d_x, row_n * 2, cudaMemcpyDeviceToHost), "download x");
    cuda_ok(cudaMemcpy(residual[folded].data(), d_hidden, residual_n * 2, cudaMemcpyDeviceToHost), "download hidden");
    cuda_ok(cudaMemcpy(y[folded].data(), d_y, row_n * 2, cudaMemcpyDeviceToHost), "download y");
    cuda_ok(cudaMemcpy(injections[folded].data(), d_inj, injections[folded].size() * 4, cudaMemcpyDeviceToHost),
            "download inj");
    cuda_ok(cudaMemcpy(acc_after[folded].data(), d_acc, row_n * 8, cudaMemcpyDeviceToHost), "download acc");
    reset();
    nodes[folded] = captured_kernels([&](cudaStream_t stream) {
      return fn::fn_hc_mix_after(g, dw, pending, d_hidden, rows, d_x, d_inj, scratch, stream);
    });
  }
  fn::set_fused(fn::Fusion::Inject, true);
  check(residual[0] != hidden, label + ": the unfolded route moved the residual (the comparison has power)");
  check(x[1] == x[0], label + ": x is the unfolded route's, bit for bit");
  check(std::memcmp(injections[1].data(), injections[0].data(), injections[0].size() * 4) == 0,
        label + ": the injection weights are the unfolded route's, bit for bit");
  check(residual[1] == residual[0], label + ": the residual is the unfolded route's, bit for bit");
  check(!combine || y[1] == y[0], label + ": the combined y is ignis_moe_combine's, bit for bit");
  const bool zeroed = std::all_of(acc_after[1].begin(), acc_after[1].end(), [](long long v) { return v == 0; });
  check(!combine || zeroed, label + ": the accumulator is zeroed for the next MoE op");
  // Unfolded: the combine, the inject, and the mix's two launches (its norm fused) up to three
  // rows -- at every decode width on the overlap route -- three past them. The fold takes one row
  // only (hc.cu's kMaxFoldRows).
  const int unfolded = (combine ? 2 : 1) + (rows <= 3 || overlap_takes(dw, rows) ? 2 : 3);
  if (rows <= 1) {
    check(nodes[0] == unfolded && nodes[1] == 2,
          label + ": " + std::to_string(unfolded) + " launches unfolded, 2 folded (got " + std::to_string(nodes[0]) +
              ", " + std::to_string(nodes[1]) + ")");
  } else {
    const int folded = unfolded - (combine || (overlap_takes(dw, rows) && rows <= kInjectFoldRows) ? 1 : 0);
    check(nodes[0] == unfolded && nodes[1] == folded,
          label + ": past one row " + std::to_string(unfolded) + " launches unfolded, " + std::to_string(folded) +
              " folded (got " + std::to_string(nodes[0]) + ", " + std::to_string(nodes[1]) + ")");
  }
  cudaFree(d_hidden);
  cudaFree(d_y);
  cudaFree(d_inj_prev);
  cudaFree(d_acc);
  cudaFree(d_shared);
  cudaFree(d_cx);
  cudaFree(d_gate);
  cudaFree(d_x);
  cudaFree(d_inj);
}

// The overlap route (hc.cu: FP8 projections at the model's geometry) against the decode route it
// replaces (fn_hc_mix_without_overlap, fn_hc_mix_after_without_overlap), bit for bit, at `rows`
// rows: `kind` 0 the mix, 1 the final mixer (no inject weights), 2 the mix after an inject
// (fn_hc_mix_after), 3 after a combine and inject --
// folded at one row, flushed past it. Every output each run leaves (x, the injection weights, the
// residual, the combined y, the accumulator) over a poisoned arena and poisoned outputs; the
// launches a captured call holds (the mix in two on the route, the norm's own launch past three
// rows without it); and a replay of the route's captured graph against its eager run, which also
// holds the up launch's programmatic dependency on the down launch to the stream's order.
void overlap_case(const ignis::flash_next::HcWeights &dw, int rows, int kind, ninfer::DeviceArena &scratch) {
  namespace fn = ignis::flash_next;
  static const char *const kKind[] = {"mix", "final mixer", "mix after an inject", "mix after a combine and inject"};
  const std::string label = std::string("overlap route, ") + kKind[kind] + ", " + std::to_string(rows) + " rows";
  const bool after = kind >= 2;
  const bool combine = kind == 3;
  const std::size_t residual_n = static_cast<std::size_t>(rows) * kWidth;
  const std::size_t row_n = static_cast<std::size_t>(rows) * kHidden;
  const auto hidden = random_bf16(residual_n, 2.0, 0x0E0U + 16 * rows + kind);
  const auto y_in = random_bf16(row_n, 1.0, 0x0E1U + 16 * rows + kind);
  std::vector<float> inj_prev(static_cast<std::size_t>(rows) * kStreams);
  uint32_t seed = 0x0E2U + 16 * rows + kind;
  for (auto &v : inj_prev) {
    v = static_cast<float>(bf(2.0 * static_cast<double>(lcg(seed) >> 8) / 16777216.0));
  }
  std::vector<long long> acc(row_n);
  std::vector<float> shared(row_n);
  for (std::size_t i = 0; i < row_n; ++i) {
    const double routed = static_cast<double>(lcg(seed) >> 8) / 16777216.0 * 4.0 - 2.0;
    acc[i] = static_cast<long long>(std::llround(routed * 4294967296.0));
    shared[i] = static_cast<float>(static_cast<double>(lcg(seed) >> 8) / 16777216.0 * 2.0 - 1.0);
  }
  const auto combine_x = random_bf16(row_n, 1.0, 0x0E3U + rows);
  const auto w_gate = random_bf16(kHidden, 0.05, 0x0E4U);
  auto *d_hidden = upload(hidden);
  auto *d_y = upload(y_in);
  auto *d_inj_prev = upload(inj_prev);
  auto *d_acc = upload(acc);
  auto *d_shared = upload(shared);
  auto *d_cx = upload(combine_x);
  auto *d_gate = upload(w_gate);
  void *d_x = nullptr;
  float *d_inj = nullptr;
  cuda_ok(cudaMalloc(&d_x, row_n * 2), "cudaMalloc x");
  cuda_ok(cudaMalloc(&d_inj, static_cast<std::size_t>(rows) * kStreams * 4), "cudaMalloc inj");
  fn::Geometry g;
  g.streams = kStreams;
  g.hidden = kHidden;
  g.hc_rank = kRank;
  g.rms_norm_eps = static_cast<float>(kEps);
  fn::HcWeights weights = dw;
  if (kind == 1) {
    weights.block_inject = nullptr;
  }
  float *inj = kind == 1 ? nullptr : d_inj;
  fn::PendingInject pending;
  if (after) {
    pending.y = d_y;
    pending.inj = d_inj_prev;
    if (combine) {
      pending.acc = reinterpret_cast<int64_t *>(d_acc);
      pending.shared = d_shared;
      pending.x = d_cx;
      pending.w_gate = d_gate;
    }
  }
  const auto reset = [&] {
    cuda_ok(cudaMemcpy(d_hidden, hidden.data(), residual_n * 2, cudaMemcpyHostToDevice), "reset hidden");
    cuda_ok(cudaMemcpy(d_acc, acc.data(), row_n * 8, cudaMemcpyHostToDevice), "reset acc");
    if (combine) {
      cuda_ok(cudaMemset(d_y, 0xFF, row_n * 2), "poison y");
    } else {
      cuda_ok(cudaMemcpy(d_y, y_in.data(), row_n * 2, cudaMemcpyHostToDevice), "reset y");
    }
    cuda_ok(cudaMemset(static_cast<char *>(scratch.base()) + scratch.used(), 0xFF, scratch.capacity() - scratch.used()),
            "poison the scratch");
    cuda_ok(cudaMemset(d_x, 0xFF, row_n * 2), "poison x");
    cuda_ok(cudaMemset(d_inj, 0xFF, static_cast<std::size_t>(rows) * kStreams * 4), "poison inj");
    cuda_ok(cudaDeviceSynchronize(), "sync");
  };
  // `overlap` false: the decode route the overlap route replaces.
  const auto call = [&](cudaStream_t stream, bool overlap = true) {
    if (!overlap) {
      return after ? fn::fn_hc_mix_after_without_overlap(g, weights, pending, d_hidden, rows, d_x, inj, scratch, stream)
                   : fn::fn_hc_mix_without_overlap(g, weights, d_hidden, rows, d_x, inj, scratch, stream);
    }
    return after ? fn::fn_hc_mix_after(g, weights, pending, d_hidden, rows, d_x, inj, scratch, stream)
                 : fn::fn_hc_mix(g, weights, d_hidden, rows, d_x, inj, scratch, stream);
  };
  struct Out {
    std::vector<uint16_t> x, residual, y;
    std::vector<float> inj;
    std::vector<long long> acc;
  };
  const auto collect = [&] {
    Out o;
    o.x.resize(row_n);
    o.residual.resize(residual_n);
    o.y.resize(row_n);
    o.inj.resize(static_cast<std::size_t>(rows) * kStreams);
    o.acc.resize(row_n);
    cuda_ok(cudaMemcpy(o.x.data(), d_x, row_n * 2, cudaMemcpyDeviceToHost), "download x");
    cuda_ok(cudaMemcpy(o.residual.data(), d_hidden, residual_n * 2, cudaMemcpyDeviceToHost), "download hidden");
    cuda_ok(cudaMemcpy(o.y.data(), d_y, row_n * 2, cudaMemcpyDeviceToHost), "download y");
    cuda_ok(cudaMemcpy(o.inj.data(), d_inj, o.inj.size() * 4, cudaMemcpyDeviceToHost), "download inj");
    cuda_ok(cudaMemcpy(o.acc.data(), d_acc, row_n * 8, cudaMemcpyDeviceToHost), "download acc");
    return o;
  };
  Out out[2];
  int nodes[2] = {};
  for (int on = 0; on < 2; ++on) {
    reset();
    check(call(nullptr, on == 1) == 0, label + ": runs: " + fn::fn_last_error());
    cuda_ok(cudaDeviceSynchronize(), "sync");
    out[on] = collect();
    reset();
    nodes[on] = captured_kernels([&](cudaStream_t stream) { return call(stream, on == 1); });
  }
  // A replay of the route's captured graph.
  const auto replay = [&] {
    Out replayed;
    cudaStream_t stream = nullptr;
    cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
    reset();
    cudaGraph_t graph = nullptr;
    cuda_ok(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
    const int32_t rc = call(stream);
    cuda_ok(cudaStreamEndCapture(stream, &graph), "end capture");
    check(rc == 0, label + ": captures");
    cudaGraphExec_t exec = nullptr;
    cuda_ok(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    cuda_ok(cudaGraphLaunch(exec, stream), "graph launch");
    cuda_ok(cudaStreamSynchronize(stream), "graph sync");
    replayed = collect();
    cuda_ok(cudaGraphExecDestroy(exec), "destroy exec");
    cuda_ok(cudaGraphDestroy(graph), "destroy graph");
    cuda_ok(cudaStreamDestroy(stream), "cudaStreamDestroy");
    return replayed;
  };
  const Out replayed = replay();
  // GitHub #819: the route a card below compute capability 9.0 runs, its up launch a plain launch
  // (fn_hc_set_overlap_dependent), forced here at every width (GitHub #823: up to two or three rows
  // by the geometry, it is otherwise a programmatic dependent): eagerly and from its captured graph,
  // the same bits.
  {
    fn::fn_hc_set_overlap_dependent(false);
    reset();
    check(call(nullptr) == 0, label + ": the plain up launch runs: " + fn::fn_last_error());
    cuda_ok(cudaDeviceSynchronize(), "sync");
    const Out plain = collect();
    const Out plain_replayed = replay();
    fn::fn_hc_set_overlap_dependent(true);
    for (const Out *o : {&plain, &plain_replayed}) {
      check(o->x == out[0].x && o->residual == out[0].residual && o->y == out[0].y && o->acc == out[0].acc &&
                (kind == 1 || std::memcmp(o->inj.data(), out[0].inj.data(), out[0].inj.size() * 4) == 0),
            label + (o == &plain ? ": the plain up launch" : ": the plain up launch's graph") +
                " gives the decode route's bits");
    }
  }
  const bool moved = out[0].x != std::vector<uint16_t>(row_n, 0xFFFF) && (!after || out[0].residual != hidden);
  check(moved, label + ": the reference route wrote its outputs (the comparison has power)");
  check(out[1].x == out[0].x, label + ": x is the decode route's, bit for bit");
  check(kind == 1 || std::memcmp(out[1].inj.data(), out[0].inj.data(), out[0].inj.size() * 4) == 0,
        label + ": the injection weights are the decode route's, bit for bit");
  check(out[1].residual == out[0].residual, label + ": the residual is the decode route's, bit for bit");
  check(out[1].y == out[0].y, label + ": the combined y is the decode route's, bit for bit");
  check(out[1].acc == out[0].acc, label + ": the accumulator is the decode route's, bit for bit");
  check(replayed.x == out[1].x && replayed.residual == out[1].residual && replayed.y == out[1].y &&
            replayed.acc == out[1].acc &&
            std::memcmp(replayed.inj.data(), out[1].inj.data(), out[1].inj.size() * 4) == 0,
        label + ": a replay of its graph gives its eager bits");
  // The mix in two launches on the route, an inject inside it up to kInjectFoldRows (GitHub #823);
  // without it, three past three rows. Past one row a combine and the inject before the mix: in one
  // launch on the route (GitHub #823), in two without it, where the inject alone takes one.
  const int flush_on = rows > 1 && (combine || (after && rows > kInjectFoldRows)) ? 1 : 0;
  const int flush_off = after && rows > 1 ? (combine ? 2 : 1) : 0;
  const int expected_on = flush_on + 2;
  const int expected_off = flush_off + (rows <= 3 ? 2 : 3);
  check(nodes[1] == expected_on && nodes[0] == expected_off,
        label + ": " + std::to_string(expected_on) + " launches on the route, " + std::to_string(expected_off) +
            " without it (got " + std::to_string(nodes[1]) + ", " + std::to_string(nodes[0]) + ")");
  cudaFree(d_hidden);
  cudaFree(d_y);
  cudaFree(d_inj_prev);
  cudaFree(d_acc);
  cudaFree(d_shared);
  cudaFree(d_cx);
  cudaFree(d_gate);
  cudaFree(d_x);
  cudaFree(d_inj);
}

// GitHub #879: a mix past the decode route's rows with the prefill route's fusions on (the default,
// from kPrefillFusedRows rows: a pending inject inside each wave's norm, the combine on its own
// before it; with FP8 projections at the model's geometry the two products with the activation and
// the reduce in their epilogues) against the route of before (fn_hc_set_prefill_fused off: the
// combine, the inject, then per wave the norm, fn_linear's two products, the activation and the
// reduce), bit for bit, at `rows` rows: `kind` 0 the mix, 1 the final mixer (no inject weights), 2
// the mix after an inject, 3 after a combine and inject. Every output (x, the injection weights, the
// residual, the combined y, the accumulator) over a poisoned arena and poisoned outputs; a replay of
// the captured graph against the eager run; and the launches: per wave of kPrefillFusedRows rows or
// more three with FP8 projections (the norm, the two products), the inject gone from before the
// mix, a last wave the decode route takes taking it on its own; below them the route of before.
// GitHub #981: the mix lets the launch after it start before it has written x. Six mixes of other rows
// into one x, each followed by a product of x (which loads its weights before its wait), chained in a
// replayed graph: every product has the bits it has with each launch run on its own.
void released_case(const ignis::flash_next::HcWeights &dw, int rows, ninfer::DeviceArena &scratch) {
  constexpr int kCalls = 6;
  constexpr int kOut = 512;
  const std::string label = "a product behind the mix, " + std::to_string(rows) + " rows: ";
  ignis::flash_next::Geometry g;
  g.streams = kStreams;
  g.hidden = kHidden;
  g.hc_rank = kRank;
  g.rms_norm_eps = static_cast<float>(kEps);
  std::vector<double> ignored;
  void *d_w = upload(fp8_payload(kOut, kHidden, 0.1, 90, ignored));
  const std::size_t entries = static_cast<std::size_t>(rows) * kOut;
  const std::size_t residual = static_cast<std::size_t>(rows) * kWidth;
  void *d_hidden = upload(random_bf16(kCalls * residual, 2.0, 91 + static_cast<uint32_t>(rows)));
  void *d_x = nullptr;
  float *d_inj = nullptr, *d_out = nullptr;
  cudaStream_t stream = nullptr;
  cuda_ok(cudaMalloc(&d_x, static_cast<std::size_t>(rows) * kHidden * 2), "x");
  cuda_ok(cudaMalloc(&d_inj, static_cast<std::size_t>(rows) * kStreams * 4), "inj");
  cuda_ok(cudaMalloc(&d_out, kCalls * entries * 4), "out");
  cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
  const auto chain = [&](bool alone) {
    bool ok = true;
    for (int c = 0; c < kCalls; ++c) {
      ok = ok && ignis::flash_next::fn_hc_mix(g, dw, static_cast<uint16_t *>(d_hidden) + c * residual, rows, d_x, d_inj,
                                              scratch, stream) == 0;
      if (alone) cuda_ok(cudaStreamSynchronize(stream), "the mix alone");
      ok = ok && ignis_fp8_linear(d_w, kOut, kHidden, d_x, static_cast<uint32_t>(rows), d_out + c * entries, 1, stream) == 0;
      if (alone) cuda_ok(cudaStreamSynchronize(stream), "the product alone");
    }
    return ok;
  };
  const auto read = [&] {
    std::vector<float> v(kCalls * entries);
    cuda_ok(cudaMemcpy(v.data(), d_out, v.size() * 4, cudaMemcpyDeviceToHost), "read");
    return v;
  };
  // An upload may return before its last bytes are on the device, and a non-blocking stream waits for none.
  cuda_ok(cudaDeviceSynchronize(), "the uploads");
  check(chain(true), label + "one at a time");
  const std::vector<float> alone = read();
  for (int c = 1; c < kCalls; ++c) {
    check(std::memcmp(&alone[c * entries], &alone[(c - 1) * entries], entries * 4) != 0,
          label + "call " + std::to_string(c) + " differs from the one before it");
  }
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  cuda_ok(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
  const bool captured = chain(false);
  cuda_ok(cudaStreamEndCapture(stream, &graph), "end capture");
  check(captured, label + "captured");
  cuda_ok(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
  for (int replay = 0; replay < 3; ++replay) {
    cuda_ok(cudaMemsetAsync(d_out, 0, kCalls * entries * 4, stream), "clear");
    cuda_ok(cudaGraphLaunch(exec, stream), "launch");
    cuda_ok(cudaStreamSynchronize(stream), "replay");
    check(std::memcmp(read().data(), alone.data(), alone.size() * 4) == 0, label + "replay bit for bit");
  }
  cuda_ok(cudaGraphExecDestroy(exec), "exec");
  cuda_ok(cudaGraphDestroy(graph), "graph");
  cuda_ok(cudaStreamDestroy(stream), "stream");
  for (void *p : {d_w, d_hidden, d_x, static_cast<void *>(d_inj), static_cast<void *>(d_out)}) cuda_ok(cudaFree(p), "free");
}

void set_environment(const char *name, const char *value);

// GitHub #986: the BF16 spacing at magnitude m, 2^(e - 7) for m in [2^e, 2^(e + 1)).
double bf16_spacing(double m) {
  int e = 0;
  std::frexp(m, &e);
  return std::ldexp(1.0, e - 8);
}

// The most a value a route rounds to BF16 from within `e` of the exact `v` can differ from bf16(v): nothing where
// every value within `e` rounds alike (rounding is monotone), else `e` and a spacing.
double flip(double v, double e) {
  return bf(v - e) == bf(v + e) ? 0.0 : e + bf16_spacing(std::fabs(v) + e);
}

// A route's fp32 sums: chains of at most `down` roundings of mix_down's partial sums and `up` of mix_up's, each
// at most u = 2^-24 of the sum of the absolute products. The decode route: a lane's 64 FMAs, 5 shuffles and the
// 4 streams' partials (73); mix_up's 64 FMAs and 2 shuffles (66). The verify route (hc_verify.cu): a warp's 64
// m16n8k16 steps, each at most 35 u of the sums it holds (17 addends truncated at 2^-23 of the step's largest
// and one rounding: test_flash_next_indexer.cu's kMmaAcc), and its 8 warps' partials (2,248); mix_up's 16 steps
// (560).
struct SumChains {
  double down, up;
};
constexpr SumChains kDecodeSums{73, 66}, kVerifySums{64 * 35 + 8, 16 * 35};

// Row `normed` (the module's, which the device's norm writes exactly here) through the module in fp64 -- x_ref,
// BF16 values -- and the most a route of `sums` can move each x from it: at each rounding point a value the
// route computes within e of the exact one rounds as the exact one does unless a rounding boundary lies within
// e (flip), and what it moved carries into the next step by its Lipschitz bound (silu 1.1, sigmoid 1/4, the
// weights). __expf within 2 + floor(1.173 |x|) ulps (the CUDA programming guide's bound), and its quotient's
// roundings, kExpUlps more; fp64's own sums within n 2^-53 of their absolute products.
void verify_bound(const Weights &w, const std::vector<double> &normed, const SumChains &sums, std::vector<double> &x_ref,
                  std::vector<double> &bound) {
  constexpr double u = 0x1p-24, kExpUlps = 6.0;
  const auto exp_error = [](double x) { return (2.0 + kExpUlps + std::floor(1.173 * std::fabs(x))) * 0x1p-23; };
  std::vector<double> act(kRank), act_moved(kRank);
  for (int k = 0; k < kRank; ++k) {
    double s = 0.0, a = 0.0;
    for (int i = 0; i < kWidth; ++i) {
      const double p = w.down[static_cast<std::size_t>(k) * kWidth + i] * normed[i];
      s += p;
      a += std::fabs(p);
    }
    // The sum, then its scale (one rounding more), within (down + 1) u a of s.
    const double down_moved = flip(s, ((sums.down + 1.0) * u + kWidth * 0x1p-53) * a);
    const double d = bf(s) / kStreams, d_moved = down_moved / kStreams;
    const double q = d / (1.0 + std::exp(-d));
    act[k] = bf(q);
    act_moved[k] = flip(q, 1.1 * d_moved + exp_error(std::fabs(d) + d_moved) * (std::fabs(q) + 1.1 * d_moved));
  }
  x_ref.assign(kHidden, 0.0);
  bound.assign(kHidden, 0.0);
  for (int h = 0; h < kHidden; ++h) {
    double sum = 0.0, moved = 0.0, magnitude = 0.0;
    for (int s = 0; s < kStreams; ++s) {
      const int o = s * kHidden + h;
      double up = 0.0, carried = 0.0, terms = 0.0;
      for (int k = 0; k < kRank; ++k) {
        const double weight = w.up[static_cast<std::size_t>(o) * kRank + k];
        up += weight * act[k];
        carried += std::fabs(weight) * act_moved[k];
        terms += std::fabs(weight) * (std::fabs(act[k]) + act_moved[k]);
      }
      const double up_moved = flip(up, carried + ((sums.up + 1.0) * u + kRank * 0x1p-53) * terms);
      const double v = bf(up);
      const double gate = 1.0 / (1.0 + std::exp(-v));
      const double m_moved = flip(gate, up_moved / 4.0 + exp_error(std::fabs(v) + up_moved) * (gate + up_moved / 4.0));
      const double product = bf(gate) * normed[o];
      const double term = bf(product);
      const double term_moved = flip(product, std::fabs(normed[o]) * m_moved);
      sum += term;
      moved += term_moved;
      magnitude += std::fabs(term) + term_moved;
    }
    // Three fp32 additions, then the exact division by the streams.
    const double mean = sum / kStreams;
    x_ref[h] = bf(mean);
    bound[h] = flip(mean, (moved + 3.0 * u * magnitude) / kStreams);
  }
}

// GitHub #986: a verify call's mix past 8 rows (launch_rows 8) on the verify route (hc_verify.h), where its weights
// say the load's dense matrices take theirs in one launch (HcWeights::verify_launch), at Qwen4-35B-A3B's geometry
// with FP8 projections, on a card that runs the dense matrices' verify route. Inputs of +-1 and norm weights of
// k / 128, so that the device's normed rows are the module's, +-(1 + w), exactly:
//   - every x of all 64 rows within verify_bound's bound of the fp64 module, the decode route's too (its launches
//     of 8, verify_launch off), so the two within the sum of their bounds; the bound bites (a row against the next
//     row's module); the injection weights the decode route's, bit for bit;
//   - each row the same bits in calls of 9 to 63 rows from other places, nothing written past the call's rows, and
//     from the call's captured graph, of three launches;
//   - a pending combine and its inject in one launch, against the two launches before it, bit for bit;
//   - where the route does not run -- verify_launch off (a six-bit load's mixes), another geometry, BF16
//     projections, IGNIS_FP8_VERIFY=0 -- the decode route's launches of 8: each row its one-row call's bits.
void verify_case(const Weights &w8, const ignis::flash_next::HcWeights &dw8, const ignis::flash_next::HcWeights &dw,
                 ninfer::DeviceArena &scratch) {
  namespace fn = ignis::flash_next;
  namespace hv = ignis::flash_next::hc_verify;
  constexpr int kRows = hv::kMaxRows, kLaunch = 8;
  const std::string label = "verify route: ";
  fn::Geometry g;
  g.streams = kStreams;
  g.hidden = kHidden;
  g.hc_rank = kRank;
  g.rms_norm_eps = static_cast<float>(kEps);
  uint32_t seed = 0x986U;
  std::vector<uint16_t> norm(kWidth), hidden(static_cast<std::size_t>(kRows) * kWidth);
  for (auto &v : norm) v = bf16_bits((static_cast<int>(lcg(seed) % 51) - 25) / 128.0);
  for (auto &v : hidden) v = bf16_bits((lcg(seed) >> 31) != 0 ? 1.0 : -1.0);
  Weights wv = w8;
  wv.norm = norm;
  fn::HcWeights on = dw8, off = dw8;
  on.hc_norm = off.hc_norm = upload(norm);
  on.verify_launch = true;
  auto *d_hidden = upload(hidden);
  void *d_x = nullptr;
  float *d_inj = nullptr;
  const std::size_t x_bytes = static_cast<std::size_t>(kRows) * kHidden * 2, inj_bytes = static_cast<std::size_t>(kRows) * kStreams * 4;
  cuda_ok(cudaMalloc(&d_x, x_bytes), "cudaMalloc x");
  cuda_ok(cudaMalloc(&d_inj, inj_bytes), "cudaMalloc inj");
  // A call of `rows` rows from row `first`, its outputs poisoned first: x and inj of the call's rows, and the
  // bytes past them.
  struct Out {
    std::vector<uint16_t> x;
    std::vector<float> inj;
  };
  const auto run = [&](const fn::HcWeights &weights, const fn::Geometry &geometry, int first, int rows, int launch) {
    cuda_ok(cudaMemset(d_x, 0xFF, x_bytes), "poison x");
    cuda_ok(cudaMemset(d_inj, 0xFF, inj_bytes), "poison inj");
    check(fn::fn_hc_mix(geometry, weights, d_hidden + static_cast<std::size_t>(first) * kWidth, rows, d_x, d_inj, scratch,
                        nullptr, launch) == 0,
          label + std::to_string(rows) + " rows run: " + fn::fn_last_error());
    cuda_ok(cudaDeviceSynchronize(), "sync");
    Out out{std::vector<uint16_t>(x_bytes / 2), std::vector<float>(inj_bytes / 4)};
    cuda_ok(cudaMemcpy(out.x.data(), d_x, x_bytes, cudaMemcpyDeviceToHost), "download x");
    cuda_ok(cudaMemcpy(out.inj.data(), d_inj, inj_bytes, cudaMemcpyDeviceToHost), "download inj");
    return out;
  };
  // Rows [first, first + rows) of `a` are rows [at, at + rows) of `b`, bit for bit.
  const auto same_rows = [](const Out &a, int first, const Out &b, int at, int rows) {
    return std::equal(a.x.begin() + static_cast<std::ptrdiff_t>(first) * kHidden,
                      a.x.begin() + static_cast<std::ptrdiff_t>(first + rows) * kHidden,
                      b.x.begin() + static_cast<std::ptrdiff_t>(at) * kHidden) &&
           std::memcmp(a.inj.data() + static_cast<std::ptrdiff_t>(first) * kStreams,
                       b.inj.data() + static_cast<std::ptrdiff_t>(at) * kStreams,
                       static_cast<std::size_t>(rows) * kStreams * 4) == 0;
  };
  // A pending combine and its inject in one launch past 8 rows, against the combine and the inject apart, on
  // whichever route the mix takes (`mix_launches` of it, 0: not counted).
  const auto after_a_combine = [&](const std::string &route, int mix_launches) {
    constexpr int kAfter = 24;
    const std::size_t row_n = static_cast<std::size_t>(kAfter) * kHidden, residual_n = static_cast<std::size_t>(kAfter) * kWidth;
    std::vector<float> inj_prev(static_cast<std::size_t>(kAfter) * kStreams), shared(row_n);
    std::vector<long long> acc(row_n);
    for (auto &v : inj_prev) v = static_cast<float>(bf(2.0 * static_cast<double>(lcg(seed) >> 8) / 16777216.0));
    for (std::size_t i = 0; i < row_n; ++i) {
      acc[i] = static_cast<long long>(std::llround((static_cast<double>(lcg(seed) >> 8) / 16777216.0 * 4.0 - 2.0) * 4294967296.0));
      shared[i] = static_cast<float>(static_cast<double>(lcg(seed) >> 8) / 16777216.0 * 2.0 - 1.0);
    }
    auto *d_inj_prev = upload(inj_prev);
    auto *d_acc = upload(acc);
    auto *d_shared = upload(shared);
    auto *d_cx = upload(random_bf16(row_n, 1.0, 0x986AU));
    auto *d_gate = upload(random_bf16(kHidden, 0.05, 0x986BU));
    auto *d_residual = upload(std::vector<uint16_t>(residual_n));
    void *d_y = nullptr;
    cuda_ok(cudaMalloc(&d_y, row_n * 2), "cudaMalloc y");
    fn::PendingInject pending;
    pending.y = d_y;
    pending.inj = d_inj_prev;
    pending.acc = reinterpret_cast<int64_t *>(d_acc);
    pending.shared = d_shared;
    pending.x = d_cx;
    pending.w_gate = d_gate;
    const auto reset = [&] {
      cuda_ok(cudaMemcpy(d_residual, d_hidden, residual_n * 2, cudaMemcpyDeviceToDevice), "reset residual");
      cuda_ok(cudaMemcpy(d_acc, acc.data(), row_n * 8, cudaMemcpyHostToDevice), "reset acc");
      cuda_ok(cudaMemset(d_y, 0xFF, row_n * 2), "poison y");
      cuda_ok(cudaMemset(d_x, 0xFF, x_bytes), "poison x");
    };
    std::vector<uint16_t> x[2], residual[2], y[2];
    std::vector<long long> acc_after[2];
    int nodes[2] = {};
    for (int one = 0; one < 2; ++one) {
      fn::set_fused(fn::Fusion::Inject, one == 1);
      reset();
      check(fn::fn_hc_mix_after(g, on, pending, d_residual, kAfter, d_x, d_inj, scratch, nullptr, kLaunch) == 0,
            label + route + "after a combine: runs: " + fn::fn_last_error());
      cuda_ok(cudaDeviceSynchronize(), "sync");
      x[one].resize(row_n);
      residual[one].resize(residual_n);
      y[one].resize(row_n);
      acc_after[one].resize(row_n);
      cuda_ok(cudaMemcpy(x[one].data(), d_x, row_n * 2, cudaMemcpyDeviceToHost), "download x");
      cuda_ok(cudaMemcpy(residual[one].data(), d_residual, residual_n * 2, cudaMemcpyDeviceToHost), "download residual");
      cuda_ok(cudaMemcpy(y[one].data(), d_y, row_n * 2, cudaMemcpyDeviceToHost), "download y");
      cuda_ok(cudaMemcpy(acc_after[one].data(), d_acc, row_n * 8, cudaMemcpyDeviceToHost), "download acc");
      reset();
      nodes[one] = captured_kernels([&](cudaStream_t stream) {
        return fn::fn_hc_mix_after(g, on, pending, d_residual, kAfter, d_x, d_inj, scratch, stream, kLaunch);
      });
    }
    fn::set_fused(fn::Fusion::Inject, true);
    check(x[1] == x[0] && residual[1] == residual[0] && y[1] == y[0] && acc_after[1] == acc_after[0] &&
              std::all_of(acc_after[1].begin(), acc_after[1].end(), [](long long v) { return v == 0; }),
          label + route + "after a combine, 24 rows: x, the residual, y and the zeroed accumulator in one launch as in two");
    check(nodes[0] == nodes[1] + 1 && (mix_launches == 0 || nodes[1] == 1 + mix_launches),
          label + route + "after a combine, 24 rows: one launch fewer than apart (got " + std::to_string(nodes[0]) + ", " +
              std::to_string(nodes[1]) + ")");
    for (void *p : {static_cast<void *>(d_inj_prev), static_cast<void *>(d_acc), static_cast<void *>(d_shared),
                    static_cast<void *>(d_cx), static_cast<void *>(d_gate), static_cast<void *>(d_residual), d_y}) {
      cudaFree(p);
    }
  };
  const uint64_t before = hv::launches();
  const Out decode = run(off, g, 0, kRows, kLaunch);
  check(hv::launches() == before, label + "verify_launch off (a six-bit load's mixes) takes the decode route");
  // Off the route every row is its one-row call's.
  for (int row : {0, 13, kRows - 1}) {
    check(same_rows(run(off, g, row, 1, 0), 0, decode, row, 1),
          label + "off the route, row " + std::to_string(row) + " has its one-row call's bits");
  }
  if (kHidden != hv::kHidden || !hv::here()) {
    // Another geometry (Flash-Next's), or a card without the route: the decode route's launches of 8.
    check(same_rows(run(on, g, 0, kRows, kLaunch), 0, decode, 0, kRows) && hv::launches() == before,
          label + "where the route does not run, verify_launch on keeps the decode route's bits");
    std::printf("  verify route: not on this %s; the decode route's launches of 8 kept\n",
                kHidden != hv::kHidden ? "geometry" : "card");
    if (kHidden == hv::kHidden) after_a_combine("off the route: ", 0);
    cudaFree(const_cast<void *>(on.hc_norm));
    cudaFree(d_hidden);
    cudaFree(d_x);
    cudaFree(d_inj);
    return;
  }
  // BF16 projections, and a card without the sm_120a routes, keep the decode route.
  {
    fn::HcWeights bf16 = dw;
    bf16.hc_norm = on.hc_norm;
    bf16.verify_launch = true;
    fn::HcWeights bf16_off = bf16;
    bf16_off.verify_launch = false;
    check(same_rows(run(bf16, g, 0, 24, kLaunch), 0, run(bf16_off, g, 0, 24, kLaunch), 0, 24) && hv::launches() == before,
          label + "BF16 projections keep the decode route");
    set_environment("IGNIS_FP8_VERIFY", "0");
    check(ignis_fp8_linear_prepare() == 0, label + "IGNIS_FP8_VERIFY=0: the prepare runs");
    check(!hv::here() && same_rows(run(on, g, 0, kRows, kLaunch), 0, decode, 0, kRows) && hv::launches() == before,
          label + "IGNIS_FP8_VERIFY=0 keeps the decode route");
    after_a_combine("off the route: ", 0);
    set_environment("IGNIS_FP8_VERIFY", nullptr);
    check(ignis_fp8_linear_prepare() == 0 && hv::here(), label + "unset: the route is the card's again");
  }
  const Out verify = run(on, g, 0, kRows, kLaunch);
  check(hv::launches() == before + 1, label + "64 rows take one call of the route");
  check(std::memcmp(verify.inj.data(), decode.inj.data(), inj_bytes) == 0,
        label + "the injection weights are the decode route's, bit for bit");
  // Against the module, both routes, every row.
  int over = 0, moved = 0, bounded = 0, bites = 0;
  double worst = 0.0;
  std::vector<double> normed(kWidth), next_ref;
  std::vector<double> x_ref[2], bound[2];
  for (int row = 0; row < kRows; ++row) {
    for (int i = 0; i < kWidth; ++i) {
      const double sign = bf16_value(hidden[static_cast<std::size_t>(row) * kWidth + i]);
      normed[i] = sign * (1.0 + bf16_value(norm[i]));
    }
    verify_bound(wv, normed, kVerifySums, x_ref[0], bound[0]);
    verify_bound(wv, normed, kDecodeSums, x_ref[1], bound[1]);
    for (int h = 0; h < kHidden; ++h) {
      const double v = bf16_value(verify.x[static_cast<std::size_t>(row) * kHidden + h]);
      const double d = bf16_value(decode.x[static_cast<std::size_t>(row) * kHidden + h]);
      over += std::fabs(v - x_ref[0][h]) > bound[0][h] ? 1 : 0;
      over += std::fabs(d - x_ref[1][h]) > bound[1][h] ? 1 : 0;
      const double both = bound[0][h] + bound[1][h];
      over += std::fabs(v - d) > both ? 1 : 0;
      moved += v != d ? 1 : 0;
      bounded += both > 0.0 ? 1 : 0;
      if (both > 0.0) worst = std::max(worst, std::fabs(v - d) / both);
      if (row > 0) bites += std::fabs(bf16_value(verify.x[static_cast<std::size_t>(row - 1) * kHidden + h]) - x_ref[0][h]) > bound[0][h] ? 1 : 0;
    }
  }
  check(over == 0, label + std::to_string(over) + " x past their bounds of the module or of each other");
  check(bites > (kRows - 1) * kHidden / 2, label + "the bound bites: a row against the next row's module");
  std::printf("  verify route, 64 rows: every x within its bound of the fp64 module, as the decode route's; %d of %d "
              "x differ between the routes, %d may by the bound, worst at %.2f of it; a row against the next row's "
              "module past it at %d of %d\n",
              moved, kRows * kHidden, bounded, worst, bites, (kRows - 1) * kHidden);
  // Each row's bits at other widths and places, nothing written past the call's rows.
  for (const auto &[first, rows] : std::vector<std::pair<int, int>>{{0, 9}, {3, 12}, {5, 16}, {1, 17}, {11, 24},
                                                                     {32, 32}, {7, 33}, {0, 63}, {1, 63}}) {
    const Out part = run(on, g, first, rows, kLaunch);
    const std::string how = std::to_string(rows) + " rows from " + std::to_string(first);
    check(same_rows(part, 0, verify, first, rows), label + how + ": each row the 64-row call's bits");
    check(std::all_of(part.x.begin() + static_cast<std::ptrdiff_t>(rows) * kHidden, part.x.end(),
                      [](uint16_t v) { return v == 0xFFFF; }) &&
              std::all_of(reinterpret_cast<const uint32_t *>(part.inj.data()) + static_cast<std::ptrdiff_t>(rows) * kStreams,
                          reinterpret_cast<const uint32_t *>(part.inj.data()) + part.inj.size(),
                          [](uint32_t v) { return v == 0xFFFFFFFFU; }),
          label + how + ": nothing written past the call's rows");
  }
  check(hv::launches() == before + 10, label + "each of those calls one call of the route");
  // GitHub #987: a load that names fewer rows (Geometry::verify_launch_from) takes the route from them: within
  // 8 rows too each row has the 64-row call's bits, in one call of the route; a load that names none keeps
  // such a call on the decode route, each row its one-row call's bits; and a call of one row is the decode
  // route's whatever the load names.
  {
    fn::Geometry from_two = g;
    from_two.verify_launch_from = 2;
    uint64_t calls = hv::launches();
    for (const auto &[first, rows] : std::vector<std::pair<int, int>>{{0, 2}, {5, 3}, {17, 4}, {40, 7}, {56, 8}}) {
      const std::string how = std::to_string(rows) + " rows from " + std::to_string(first);
      const Out part = run(on, from_two, first, rows, kLaunch);
      check(hv::launches() == ++calls && same_rows(part, 0, verify, first, rows),
            label + how + ", a load from 2 rows: one call of the route, each row the 64-row call's bits");
      check(std::all_of(part.x.begin() + static_cast<std::ptrdiff_t>(rows) * kHidden, part.x.end(),
                        [](uint16_t v) { return v == 0xFFFF; }),
            label + how + ", a load from 2 rows: nothing written past the call's rows");
      check(same_rows(run(on, g, first, rows, kLaunch), 0, decode, first, rows) && hv::launches() == calls,
            label + how + ", a load that names none: the decode route's bits");
    }
    check(same_rows(run(on, from_two, 3, 1, kLaunch), 0, decode, 3, 1) && hv::launches() == calls,
          label + "one row is the decode route's, below the rows the load names");
    // The route itself takes one row too (hc_verify::kMinRows), which no load names.
    fn::Geometry from_one = g;
    from_one.verify_launch_from = hv::kMinRows;
    check(same_rows(run(on, from_one, 3, 1, kLaunch), 0, verify, 3, 1) && hv::launches() == calls + 1,
          label + "one row on the route has the 64-row call's bits");
  }
  // From its captured graph: the norm and the route's two launches.
  {
    cudaStream_t stream = nullptr;
    cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    cuda_ok(cudaMemset(d_x, 0, x_bytes), "clear x");
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cuda_ok(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
    const int32_t rc = fn::fn_hc_mix(g, on, d_hidden, kRows, d_x, d_inj, scratch, stream, kLaunch);
    cuda_ok(cudaStreamEndCapture(stream, &graph), "end capture");
    check(rc == 0, label + "captured: " + fn::fn_last_error());
    std::size_t nodes = 0;
    cuda_ok(cudaGraphGetNodes(graph, nullptr, &nodes), "nodes");
    check(nodes == 3, label + "a captured call is three launches (got " + std::to_string(nodes) + ")");
    cuda_ok(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    cuda_ok(cudaGraphLaunch(exec, stream), "launch");
    cuda_ok(cudaStreamSynchronize(stream), "replay");
    std::vector<uint16_t> x(x_bytes / 2);
    cuda_ok(cudaMemcpy(x.data(), d_x, x_bytes, cudaMemcpyDeviceToHost), "download x");
    check(x == verify.x, label + "the captured graph's replay gives the eager call's bits");
    cuda_ok(cudaGraphExecDestroy(exec), "exec");
    cuda_ok(cudaGraphDestroy(graph), "graph");
    cuda_ok(cudaStreamDestroy(stream), "stream");
  }
  after_a_combine("on the route: ", 3);
  cudaFree(const_cast<void *>(on.hc_norm));
  cudaFree(d_hidden);
  cudaFree(d_x);
  cudaFree(d_inj);
}

void prefill_case(const ignis::flash_next::HcWeights &dw, const char *format, int rows, int kind,
                  ninfer::DeviceArena &scratch) {
  namespace fn = ignis::flash_next;
  static const char *const kKind[] = {"mix", "final mixer", "mix after an inject", "mix after a combine and inject"};
  const std::string label =
      std::string("prefill route (") + format + "), " + kKind[kind] + ", " + std::to_string(rows) + " rows";
  const bool after = kind >= 2;
  const bool combine = kind == 3;
  const bool fp8 = dw.mix_down.format == fn::WeightFormat::Fp8RowScale &&
                   dw.mix_up.format == fn::WeightFormat::Fp8RowScale;
  const std::size_t residual_n = static_cast<std::size_t>(rows) * kWidth;
  const std::size_t row_n = static_cast<std::size_t>(rows) * kHidden;
  const auto hidden = random_bf16(residual_n, 2.0, 0x879U + 16 * rows + kind);
  const auto y_in = random_bf16(row_n, 1.0, 0x87AU + 16 * rows + kind);
  std::vector<float> inj_prev(static_cast<std::size_t>(rows) * kStreams);
  uint32_t seed = 0x87BU + 16 * rows + kind;
  for (auto &v : inj_prev) {
    v = static_cast<float>(bf(2.0 * static_cast<double>(lcg(seed) >> 8) / 16777216.0));
  }
  std::vector<long long> acc(row_n);
  std::vector<float> shared(row_n);
  for (std::size_t i = 0; i < row_n; ++i) {
    const double routed = static_cast<double>(lcg(seed) >> 8) / 16777216.0 * 4.0 - 2.0;
    acc[i] = static_cast<long long>(std::llround(routed * 4294967296.0));
    shared[i] = static_cast<float>(static_cast<double>(lcg(seed) >> 8) / 16777216.0 * 2.0 - 1.0);
  }
  const auto combine_x = random_bf16(row_n, 1.0, 0x87CU + rows);
  const auto w_gate = random_bf16(kHidden, 0.05, 0x87DU);
  auto *d_hidden = upload(hidden);
  auto *d_y = upload(y_in);
  auto *d_inj_prev = upload(inj_prev);
  auto *d_acc = upload(acc);
  auto *d_shared = upload(shared);
  auto *d_cx = upload(combine_x);
  auto *d_gate = upload(w_gate);
  void *d_x = nullptr;
  float *d_inj = nullptr;
  cuda_ok(cudaMalloc(&d_x, row_n * 2), "cudaMalloc x");
  cuda_ok(cudaMalloc(&d_inj, static_cast<std::size_t>(rows) * kStreams * 4), "cudaMalloc inj");
  fn::Geometry g;
  g.streams = kStreams;
  g.hidden = kHidden;
  g.hc_rank = kRank;
  g.rms_norm_eps = static_cast<float>(kEps);
  fn::HcWeights weights = dw;
  if (kind == 1) {
    weights.block_inject = nullptr;
  }
  float *inj = kind == 1 ? nullptr : d_inj;
  fn::PendingInject pending;
  if (after) {
    pending.y = d_y;
    pending.inj = d_inj_prev;
    if (combine) {
      pending.acc = reinterpret_cast<int64_t *>(d_acc);
      pending.shared = d_shared;
      pending.x = d_cx;
      pending.w_gate = d_gate;
    }
  }
  const auto reset = [&] {
    cuda_ok(cudaMemcpy(d_hidden, hidden.data(), residual_n * 2, cudaMemcpyHostToDevice), "reset hidden");
    cuda_ok(cudaMemcpy(d_acc, acc.data(), row_n * 8, cudaMemcpyHostToDevice), "reset acc");
    if (combine) {
      cuda_ok(cudaMemset(d_y, 0xFF, row_n * 2), "poison y");
    } else {
      cuda_ok(cudaMemcpy(d_y, y_in.data(), row_n * 2, cudaMemcpyHostToDevice), "reset y");
    }
    cuda_ok(cudaMemset(static_cast<char *>(scratch.base()) + scratch.used(), 0xFF, scratch.capacity() - scratch.used()),
            "poison the scratch");
    cuda_ok(cudaMemset(d_x, 0xFF, row_n * 2), "poison x");
    cuda_ok(cudaMemset(d_inj, 0xFF, static_cast<std::size_t>(rows) * kStreams * 4), "poison inj");
    cuda_ok(cudaDeviceSynchronize(), "sync");
  };
  const auto call = [&](cudaStream_t stream) {
    return after ? fn::fn_hc_mix_after(g, weights, pending, d_hidden, rows, d_x, inj, scratch, stream)
                 : fn::fn_hc_mix(g, weights, d_hidden, rows, d_x, inj, scratch, stream);
  };
  struct Out {
    std::vector<uint16_t> x, residual, y;
    std::vector<float> inj;
    std::vector<long long> acc;
  };
  const auto collect = [&] {
    Out o;
    o.x.resize(row_n);
    o.residual.resize(residual_n);
    o.y.resize(row_n);
    o.inj.resize(static_cast<std::size_t>(rows) * kStreams);
    o.acc.resize(row_n);
    cuda_ok(cudaMemcpy(o.x.data(), d_x, row_n * 2, cudaMemcpyDeviceToHost), "download x");
    cuda_ok(cudaMemcpy(o.residual.data(), d_hidden, residual_n * 2, cudaMemcpyDeviceToHost), "download hidden");
    cuda_ok(cudaMemcpy(o.y.data(), d_y, row_n * 2, cudaMemcpyDeviceToHost), "download y");
    cuda_ok(cudaMemcpy(o.inj.data(), d_inj, o.inj.size() * 4, cudaMemcpyDeviceToHost), "download inj");
    cuda_ok(cudaMemcpy(o.acc.data(), d_acc, row_n * 8, cudaMemcpyDeviceToHost), "download acc");
    return o;
  };
  const auto same = [&](const Out &a, const Out &b) {
    return a.x == b.x && a.residual == b.residual && a.y == b.y && a.acc == b.acc &&
           (kind == 1 || std::memcmp(a.inj.data(), b.inj.data(), b.inj.size() * 4) == 0);
  };
  Out out[2];
  int nodes[2] = {};
  for (int on = 0; on < 2; ++on) {
    fn::fn_hc_set_prefill_fused(on == 1);
    reset();
    check(call(nullptr) == 0, label + ": runs: " + fn::fn_last_error());
    cuda_ok(cudaDeviceSynchronize(), "sync");
    out[on] = collect();
    reset();
    nodes[on] = captured_kernels(call);
  }
  // A replay of the fused route's captured graph.
  Out replayed;
  {
    cudaStream_t stream = nullptr;
    cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
    reset();
    cudaGraph_t graph = nullptr;
    cuda_ok(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
    const int32_t rc = call(stream);
    cuda_ok(cudaStreamEndCapture(stream, &graph), "end capture");
    check(rc == 0, label + ": captures");
    cudaGraphExec_t exec = nullptr;
    cuda_ok(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    cuda_ok(cudaGraphLaunch(exec, stream), "graph launch");
    cuda_ok(cudaStreamSynchronize(stream), "graph sync");
    replayed = collect();
    cuda_ok(cudaGraphExecDestroy(exec), "destroy exec");
    cuda_ok(cudaGraphDestroy(graph), "destroy graph");
    cuda_ok(cudaStreamDestroy(stream), "cudaStreamDestroy");
  }
  const bool moved = out[0].x != std::vector<uint16_t>(row_n, 0xFFFF) && (!after || out[0].residual != hidden);
  check(moved, label + ": the route of before wrote its outputs (the comparison has power)");
  check(out[1].x == out[0].x, label + ": x is the route of before's, bit for bit");
  check(kind == 1 || std::memcmp(out[1].inj.data(), out[0].inj.data(), out[0].inj.size() * 4) == 0,
        label + ": the injection weights are the route of before's, bit for bit");
  check(out[1].residual == out[0].residual, label + ": the residual is the route of before's, bit for bit");
  check(out[1].y == out[0].y, label + ": the combined y is the route of before's, bit for bit");
  check(out[1].acc == out[0].acc, label + ": the accumulator is the route of before's, bit for bit");
  check(same(replayed, out[1]), label + ": a replay of its graph gives its eager bits");
  // The waves: 1,024 rows each. A call whose first wave holds kPrefillFusedRows rows or more takes
  // the fusions: the inject leaves the front of the call (a last wave the decode route takes, 8 rows
  // or fewer, takes it on its own) and, with FP8 projections, each wave of kPrefillFusedRows rows or
  // more runs the norm and the two products where it ran five launches. Below them (a verify
  // round's widths) the call is the route of before.
  constexpr int kWave = 1024;
  const bool fold = after && std::min(rows, kWave) >= kPrefillFusedRows;
  int expected_on = nodes[0] - (fold ? 1 : 0);
  int absolute = fold ? (combine ? 1 : 0) : (after ? (combine ? 2 : 1) : 0);
  for (int first = 0; first < rows; first += kWave) {
    const int n = std::min(kWave, rows - first);
    if (n <= 8) {
      expected_on += fold ? 1 : 0;
      absolute += (fold ? 1 : 0) + 2;  // the inject, then the overlap route's two launches
    } else if (n >= kPrefillFusedRows && fp8) {
      expected_on -= 2;
      absolute += 3;
    } else {
      absolute += 5;  // the norm, the two products, the activation, the reduce
    }
  }
  check(nodes[1] == expected_on, label + ": " + std::to_string(expected_on) + " launches fused (got " +
                                     std::to_string(nodes[1]) + ", " + std::to_string(nodes[0]) + " before)");
  if (fp8) {
    check(nodes[1] == absolute,
          label + ": " + std::to_string(absolute) + " launches with FP8 projections (got " + std::to_string(nodes[1]) + ")");
  }
  fn::fn_hc_set_prefill_fused(true);
  cudaFree(d_hidden);
  cudaFree(d_y);
  cudaFree(d_inj_prev);
  cudaFree(d_acc);
  cudaFree(d_shared);
  cudaFree(d_cx);
  cudaFree(d_gate);
  cudaFree(d_x);
  cudaFree(d_inj);
}

// Sets (or, with null, removes) a variable in the operating system's environment, where the leaf's
// measurement switches are read (process_environment.h).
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

// GitHub #862: the load's prepares (ignis_moe_prepare, then fn_hc_prepare, as program.cu runs them)
// under IGNIS_SM120A_ROUTES=0 take none of the sm_120a set's routes this test can see -- the mix's
// prefill products, the MoE decode clusters and the staged decode kernel's grid -- and, the
// variable removed, the card's own again. On a card without the sm_120a image the staged grid is 0
// either way.
void routes_switch() {
  const bool products = ignis::flash_next::hc_prefill::here();
  const int32_t clusters = ignis_moe_decode_cluster_size(&kGeometry);
  const int32_t staged = ignis_moe_decode_staged_grid(&kGeometry);
  set_environment("IGNIS_SM120A_ROUTES", "0");
  check(ignis_moe_prepare(&kGeometry) == 0, std::string("IGNIS_SM120A_ROUTES=0: the MoE prepare runs: ") +
                                                ignis_moe_last_error());
  ignis::flash_next::fn_hc_prepare();
  check(!ignis::flash_next::hc_prefill::here(), "IGNIS_SM120A_ROUTES=0: the mix's prefill products are not taken");
  check(ignis_moe_decode_cluster_size(&kGeometry) == 0, "IGNIS_SM120A_ROUTES=0: no MoE decode cluster");
  check(ignis_moe_decode_staged_grid(&kGeometry) == 0, "IGNIS_SM120A_ROUTES=0: no staged MoE decode grid");
  set_environment("IGNIS_SM120A_ROUTES", nullptr);
  check(ignis_moe_prepare(&kGeometry) == 0, std::string("unset: the MoE prepare runs: ") + ignis_moe_last_error());
  ignis::flash_next::fn_hc_prepare();
  check(ignis::flash_next::hc_prefill::here() == products, "unset: the mix's prefill products are the card's own");
  check(ignis_moe_decode_cluster_size(&kGeometry) == clusters, "unset: the MoE decode clusters are the card's own");
  check(ignis_moe_decode_staged_grid(&kGeometry) == staged, "unset: the staged MoE decode grid is the card's own");
}

}  // namespace

int main() {
  int devices = 0;
  cuda_ok(cudaGetDeviceCount(&devices), "cudaGetDeviceCount");
  if (devices == 0) {
    std::fprintf(stderr, "FATAL: no CUDA device\n");
    return 1;
  }
  if (ignis_fp8_linear_prepare() != 0) {
    std::fprintf(stderr, "FATAL: ignis_fp8_linear_prepare: %s\n", ignis_fp8_linear_last_error());
    return 1;
  }
  // The folded combine's unfolded route runs ignis_moe_combine.
  if (ignis_moe_prepare(&kGeometry) != 0) {
    std::fprintf(stderr, "FATAL: ignis_moe_prepare: %s\n", ignis_moe_last_error());
    return 1;
  }
  // The prefill route's products (GitHub #879), as finish_load prepares them.
  ignis::flash_next::fn_hc_prepare();
  Weights w;
  w.norm = random_bf16(kWidth, 0.2, 1);
  const auto down = random_bf16(static_cast<std::size_t>(kRank) * kWidth, 0.02, 2);
  const auto up = random_bf16(static_cast<std::size_t>(kWidth) * kRank, 0.1, 3);
  w.down = bf16_values(down);
  w.up = bf16_values(up);
  w.inject = random_bf16(static_cast<std::size_t>(kStreams) * kWidth, 0.02, 4);
  ignis::flash_next::HcWeights dw;
  dw.hc_norm = upload(w.norm);
  dw.mix_down = {upload(down), kRank, kWidth, ignis::flash_next::WeightFormat::Bf16};
  dw.mix_up = {upload(up), kWidth, kRank, ignis::flash_next::WeightFormat::Bf16};
  dw.block_inject = upload(w.inject);

  // The artifact's formats: FP8 row-scale mix_down / mix_up.
  Weights w8 = w;
  ignis::flash_next::HcWeights dw8 = dw;
  dw8.mix_down = {upload(fp8_payload(kRank, kWidth, 0.03, 5, w8.down)), kRank, kWidth,
                  ignis::flash_next::WeightFormat::Fp8RowScale};
  dw8.mix_up = {upload(fp8_payload(kWidth, kRank, 0.15, 6, w8.up)), kWidth, kRank,
                ignis::flash_next::WeightFormat::Fp8RowScale};

  ninfer::DeviceArena scratch(64u << 20);

  // GitHub #819: the overlap route's old switch, set before any mix, changes nothing: every overlap
  // check below holds with it.
#ifdef _WIN32
  _putenv_s("IGNIS_FN_HC_OVERLAP_FUSED", "0");
#else
  setenv("IGNIS_FN_HC_OVERLAP_FUSED", "0", 1);
#endif

  // Every fusion switch (fusion.h) is seeded from the environment at its first read:
  // IGNIS_FN_FUSION=0 turns all of them off; set_fused turns one back on.
  {
#ifdef _WIN32
    _putenv_s("IGNIS_FN_FUSION", "0");
#else
    setenv("IGNIS_FN_FUSION", "0", 1);
#endif
    namespace fn = ignis::flash_next;
    bool all_off = true;
    for (int f = 1; f < static_cast<int>(fn::Fusion::kCount); ++f) all_off = all_off && !fn::fused(static_cast<fn::Fusion>(f));
    check(all_off, "IGNIS_FN_FUSION=0 at the first read turns every fusion off");
    for (int f = 1; f < static_cast<int>(fn::Fusion::kCount); ++f) fn::set_fused(static_cast<fn::Fusion>(f), true);
    bool all_on = true;
    for (int f = 1; f < static_cast<int>(fn::Fusion::kCount); ++f) all_on = all_on && fn::fused(static_cast<fn::Fusion>(f));
    check(all_on, "set_fused turns a fusion back on over the environment");
#ifdef _WIN32
    _putenv_s("IGNIS_FN_FUSION", "");
#else
    unsetenv("IGNIS_FN_FUSION");
#endif
  }
  // The switch's default is read from IGNIS_FN_HC_FUSED at the first mix: "0" keeps the norm's
  // own launch. Then fused, so the reference arms below hold the fused route at rows 1 and 3.
  {
#ifdef _WIN32
    _putenv_s("IGNIS_FN_HC_FUSED", "0");
#else
    setenv("IGNIS_FN_HC_FUSED", "0", 1);
#endif
    ignis::flash_next::Geometry g;
    g.streams = kStreams;
    g.hidden = kHidden;
    g.hc_rank = kRank;
    g.rms_norm_eps = static_cast<float>(kEps);
    const auto hidden = random_bf16(kWidth, 2.0, 0xE5U);
    auto *d_hidden = upload(hidden);
    void *d_x = nullptr;
    float *d_inj = nullptr;
    cuda_ok(cudaMalloc(&d_x, kHidden * 2), "cudaMalloc x");
    cuda_ok(cudaMalloc(&d_inj, kStreams * 4), "cudaMalloc inj");
    const int nodes = kernel_nodes(g, dw8, d_hidden, 1, d_x, d_inj, scratch);
    check(nodes == 3, "IGNIS_FN_HC_FUSED=0 at the first mix keeps three launches (got " + std::to_string(nodes) + ")");
    ignis::flash_next::fn_hc_set_decode_fused(true);
    check(kernel_nodes(g, dw8, d_hidden, 1, d_x, d_inj, scratch) == 2, "the switch, set, fuses the next mix");
    cudaFree(d_hidden);
    cudaFree(d_x);
    cudaFree(d_inj);
  }

  for (int rows : {1, 3, 8, 9, 1027, 1100}) {
    mix_case(w, dw, "BF16", rows, true, scratch);
    mix_case(w8, dw8, "FP8", rows, true, scratch);
  }
  for (int rows : {1, 3, 9}) {
    mix_case(w, dw, "BF16", rows, false, scratch);
    mix_case(w8, dw8, "FP8", rows, false, scratch);
  }
  // A part re-converted to BF16 (linear.cu): one projection of each format.
  Weights w8_down = w8;
  w8_down.up = w.up;
  ignis::flash_next::HcWeights dw8_down = dw8;
  dw8_down.mix_up = dw.mix_up;
  Weights w8_up = w;
  w8_up.up = w8.up;
  ignis::flash_next::HcWeights dw8_up = dw;
  dw8_up.mix_up = dw8.mix_up;
  for (int rows : {1, 3, 9}) {
    mix_case(w8_down, dw8_down, "FP8 down, BF16 up", rows, true, scratch);
    mix_case(w8_up, dw8_up, "BF16 down, FP8 up", rows, true, scratch);
  }
  for (int rows : {1, 2, 3, 4, 8, 9}) {
    for (bool with_inject : {true, false}) {
      fused_case(dw, "BF16", rows, with_inject, scratch);
      fused_case(dw8, "FP8", rows, with_inject, scratch);
    }
    fused_case(dw8_down, "FP8 down, BF16 up", rows, true, scratch);
    fused_case(dw8_up, "BF16 down, FP8 up", rows, true, scratch);
  }
  for (int rows : {1, 2, 3, 4, 8}) {
    for (bool combine : {false, true}) {
      after_case(dw8, "FP8", rows, combine, scratch);
      after_case(dw, "BF16", rows, combine, scratch);
    }
  }
  // The overlap route at every decode width, every kind of call.
  for (int rows = 1; rows <= 8; ++rows) {
    for (int kind = 0; kind < 4; ++kind) {
      overlap_case(dw8, rows, kind, scratch);
    }
  }
  // What reads x starts under the mix (GitHub #981).
  for (int rows = 1; rows <= 8; ++rows) released_case(dw8, rows, scratch);
  // GitHub #986: a verify call past 8 rows.
  verify_case(w8, dw8, dw, scratch);
  // GitHub #879: the prefill route's fusions, every kind of call: past the decode route's rows and
  // up to the widest verify round's (the route of before), the first row count that takes them, one
  // wave, a wave and a last wave the decode route takes, one below the fusions' rows, one of them,
  // two waves.
  for (int rows : {9, 64, 65, 1024, 1027, 1088, 1100, 2048}) {
    for (int kind = 0; kind < 4; ++kind) {
      prefill_case(dw8, "FP8", rows, kind, scratch);
      prefill_case(dw, "BF16", rows, kind, scratch);
    }
  }

  // What the norm cannot hold, and projections whose shape is not the
  // geometry's, are refused by name, not computed wrong.
  {
    ignis::flash_next::Geometry g;
    g.streams = kStreams;
    g.hc_rank = kRank;
    g.rms_norm_eps = static_cast<float>(kEps);
    void *d_out = nullptr;
    float *d_inj = nullptr;
    cuda_ok(cudaMalloc(&d_out, static_cast<std::size_t>(kWidth) * 2), "cudaMalloc out");
    cuda_ok(cudaMalloc(&d_inj, kStreams * 4), "cudaMalloc inj");
    for (int hidden : {2564, 4104}) {
      g.hidden = hidden;
      check(ignis::flash_next::fn_hc_mix(g, dw, d_out, 1, d_out, d_inj, scratch, nullptr) != 0,
            "a stream width of " + std::to_string(hidden) + " is refused");
    }
    g.hidden = kHidden;
    ignis::flash_next::HcWeights misaligned = dw;
    misaligned.block_inject = static_cast<const char *>(dw.block_inject) + 2;
    check(ignis::flash_next::fn_hc_mix(g, misaligned, d_out, 1, d_out, d_inj, scratch, nullptr) != 0,
          "a block-inject weight off 16 bytes is refused");
    ignis::flash_next::HcWeights reshaped = dw;
    reshaped.mix_up.cols = kRank + 16;
    check(ignis::flash_next::fn_hc_mix(g, reshaped, d_out, 1, d_out, d_inj, scratch, nullptr) != 0,
          "a mix_up of another rank than the geometry's is refused");
    cuda_ok(cudaDeviceSynchronize(), "sync");
    cudaFree(d_out);
    cudaFree(d_inj);
  }

  routes_switch();

  if (g_failed != 0) {
    std::fprintf(stderr, "flash-next hyper-connection test: %d check(s) failed\n", g_failed);
    return 1;
  }
  std::printf("flash-next hyper-connection test: ok\n");
  return 0;
}
