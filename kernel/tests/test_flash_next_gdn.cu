// GitHub #302 (spec flash-next/04, slice S2): OURS -- the Flash-Next GDN layer core
// (kernel/src/flash_next/gdn.cu) at the real geometry (hidden 2560, 16 / 48 heads of 128, conv 4,
// FP8 row-scale projections) against an fp64 restatement of the checkpoint's
// Qwen4ExpTextGatedDeltaNet that rounds to BF16 where the checkpoint stores BF16.
//
// Three lanes in an eight-slot state pool, as the program drives them: one-lane prefill calls (one
// crossing the recurrence's 64-token chunk and the convolution's 64-token chunk), a one-token
// prefill, a three-lane decode round run eagerly, two more captured once as a CUDA graph and
// replayed with new inputs and the lanes in another order (the slots are read on the device),
// then a second prefill chunk on a lane whose state is no longer zero. Every call's output, every
// lane's final state, the untouched slots and every call's scratch peak (against
// fn_gdn_layer_scratch_bytes) are checked. The convolution weight is the artifact's
// [channels][4] (conv1d.weight), random per tap, so a tap-major read cannot pass. Then
// fn_gdn_layer itself on a seq pool: its layer and slot, and its refusals. And (GitHub #306) the
// fused route -- one grouped projection launch, the gating inside the convolution's -- against
// the five launches, bit for bit, at decode and prefill shapes (GitHub #956: past 8 rows the four
// in one tensor-core launch); and (GitHub #819) the decode chain
// (gdn_decode.h), which gdn::run takes for every decode call it admits, against gdn::run's own
// route (gdn::run_route), bit for bit, eager and from a captured graph, at 1 to 5 and 8 lanes, with
// its old switches set to `0` from the start, which no longer turn it off. The decode rounds above
// run the chain. Then the chain between a producer that releases its dependent at entry and writes
// the lanes' state late, and a reader launched as the chain's programmatic dependent; and its
// refusal of an `x` off 16 bytes. At Qwen4-35B-A3B's dimensions (GitHub #881), the five projections in
// the six-bit form against FP8 projections holding its rounded codes, bit for bit, through the
// chain's six-bit twins, the form's GEMV and its codes staged for the FP8 route. And (GitHub #933)
// a prompt chunk on ignis's own GDN prefill, in place and through the state image, against the
// fp64 restatement and the vendored route, its oracle. And (GitHub #960) prompt chunks on FP8
// activations (Batch::fp8_activations) with their producers' codes -- x's given as the mix writes them,
// the out projection's written by the gated norm -- against the chunks quantizing them themselves
// (Batch::producer_codes off): the output and the state bit for bit, the scratch peak no higher; on a
// card with the W8A8 GEMM's image (compute capability 12), the only cards that run them.
//
// Tolerance: the layer's output inherits the vendored recurrence's own criterion (relative L2
// 4.1e-3, gross 5.5e-3 of the largest reference; vendor/tests/ops/test_gated_delta_net.cpp),
// plus the BF16 output rounding (2^-9 relative) and the rare BF16 rounding flips of the
// intermediate stores. Checked: relative L2 per call <= 2^-7 and every element within 2^-6 of the
// call's largest reference; the fp32 state within relative L2 2^-7 of the fp64 one; the conv taps
// (the BF16 projections) within the rounding of the FP8 linear's fp32 accumulation bound, almost
// all of them exact.

#include "flash_next/fusion.h"
#include "flash_next/gdn.h"
#include "flash_next/gdn_decode.h"
#include "flash_next/heads.h"
#include "full_rate.h"

#include "flash_next_s2_test_common.h"
#include "flash_next_test_geometry.h"
#include "ignis_f6_linear.h"
#include "ignis_fp8_linear.h"
#include "ignis_image_gemm.h"
#include "ignis_seq.h"
#include "ignis_seq_internal.h"
#include "pdl_launch.cuh"

#include "core/arena.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace s2_test;
namespace fn = ignis::flash_next;

namespace {

constexpr int H = test_geometry::kHidden;
constexpr int VH = test_geometry::kGdnValueHeads;
constexpr int C = fn::gdn::conv_channels(VH);
constexpr int KW = fn::gdn::kKeyWidth;
constexpr int VW = fn::gdn::value_width(VH);
constexpr int D = fn::gdn::kHeadDim;
constexpr int kSlots = 8;
constexpr float kEps = 1e-6F;

struct Weights {
  Proj qkv, z, a, b, out;
  std::vector<uint16_t> conv, a_log, dt_bias, norm;  // [C][4], [VH], [VH], [D]
  std::unique_ptr<DeviceBytes> d_conv, d_a_log, d_dt_bias, d_norm;
  fn::GdnWeights view() const {
    fn::GdnWeights w;
    w.in_proj_qkv = linear(qkv);
    w.in_proj_z = linear(z);
    w.in_proj_a = linear(a);
    w.in_proj_b = linear(b);
    w.out_proj = linear(out);
    w.conv = d_conv->p;
    w.a_log = d_a_log->p;
    w.dt_bias = d_dt_bias->p;
    w.norm = d_norm->p;
    return w;
  }
};

void build(Weights &w) {
  const double x_rms = 1.0 / std::sqrt(3.0);  // inputs uniform in [-1, 1)
  make_proj(w.qkv, 101, C, H, x_rms, 1.0);
  make_proj(w.z, 103, VW, H, x_rms, 1.0);
  make_proj(w.a, 105, VH, H, x_rms, 0.5);
  make_proj(w.b, 107, VH, H, x_rms, 1.0);
  make_proj(w.out, 109, H, VW, 0.5, 1.0);
  w.conv = bf16_vector(111, static_cast<std::size_t>(C) * 4, -0.5, 0.5);
  // A_log = log(U(1, 16)) (the checkpoint's init); dt_bias low, so softplus(a + dt_bias) is small
  // and the state keeps a long memory -- the carry between calls matters.
  w.a_log.resize(VH);
  for (int h = 0; h < VH; ++h) {
    w.a_log[h] = f32_to_bf16(std::log(1.0F + 7.5F * (hash_uniform(113, h, 1.0F) + 1.0F)));
  }
  w.dt_bias = bf16_vector(115, VH, -5.0, -2.0);
  w.norm = bf16_vector(117, D, 0.5, 1.5);
  w.d_conv = device_copy(w.conv);
  w.d_a_log = device_copy(w.a_log);
  w.d_dt_bias = device_copy(w.dt_bias);
  w.d_norm = device_copy(w.norm);
}

// One lane of the fp64 restatement: its conv taps (the last three BF16 projected qkv rows) and
// its recurrent state, [VH][D (value)][D (key)].
struct Lane {
  std::vector<double> taps = std::vector<double>(static_cast<std::size_t>(3) * C, 0.0);
  std::vector<double> tap_bound = std::vector<double>(static_cast<std::size_t>(3) * C, 0.0);  // fp32 sum bound
  std::vector<double> state = std::vector<double>(static_cast<std::size_t>(VH) * D * D, 0.0);
};

// One token through the layer; returns y (fp64, unrounded).
std::vector<double> reference_token(const Weights &w, Lane &lane, const std::vector<double> &x) {
  std::vector<double> qkv_bound;
  std::vector<double> qkv = project(w.qkv, x, &qkv_bound), z = project(w.z, x), a = project(w.a, x), b = project(w.b, x);
  for (auto *v : {&qkv, &z, &a, &b}) {
    for (double &e : *v) e = bf16r(e);
  }
  // Depthwise causal conv over [taps..., qkv] with the weight [c][j], rounded to BF16 (F.conv1d in
  // BF16), then SiLU rounded again.
  std::vector<double> conv(C);
  for (int c = 0; c < C; ++c) {
    double s = 0.0;
    for (int j = 0; j < 3; ++j) s += bf16_to_f32(w.conv[static_cast<std::size_t>(c) * 4 + j]) * lane.taps[static_cast<std::size_t>(j) * C + c];
    s += bf16_to_f32(w.conv[static_cast<std::size_t>(c) * 4 + 3]) * qkv[c];
    const double sb = bf16r(s);
    conv[c] = bf16r(sb * sigmoid(sb));
  }
  for (int j = 0; j < 2; ++j) {
    std::copy_n(&lane.taps[static_cast<std::size_t>(j + 1) * C], C, &lane.taps[static_cast<std::size_t>(j) * C]);
    std::copy_n(&lane.tap_bound[static_cast<std::size_t>(j + 1) * C], C, &lane.tap_bound[static_cast<std::size_t>(j) * C]);
  }
  std::copy_n(qkv.data(), C, &lane.taps[static_cast<std::size_t>(2) * C]);
  std::copy_n(qkv_bound.data(), C, &lane.tap_bound[static_cast<std::size_t>(2) * C]);

  auto l2 = [](const double *v, double *out) {
    double s = 0.0;
    for (int d = 0; d < D; ++d) s += v[d] * v[d];
    const double inv = 1.0 / std::sqrt(s + 1e-6);
    for (int d = 0; d < D; ++d) out[d] = v[d] * inv;
  };
  std::vector<double> gated(VW);
  const double scale = 1.0 / std::sqrt(static_cast<double>(D));
  for (int h = 0; h < VH; ++h) {
    const int qh = h / (VH / 16);  // repeat_interleave(3, or 2) of the 16 q/k heads
    double q[D], k[D];
    l2(&conv[static_cast<std::size_t>(qh) * D], q);
    l2(&conv[KW + static_cast<std::size_t>(qh) * D], k);
    const double *v = &conv[2 * KW + static_cast<std::size_t>(h) * D];
    const double x_dt = a[h] + bf16_to_f32(w.dt_bias[h]);
    const double softplus = x_dt > 20.0 ? x_dt : std::log1p(std::exp(x_dt));
    const double alpha = std::exp(-std::exp(static_cast<double>(bf16_to_f32(w.a_log[h]))) * softplus);
    const double beta = bf16r(sigmoid(b[h]));
    double *s = &lane.state[static_cast<std::size_t>(h) * D * D];
    double delta[D];
    for (int r = 0; r < D; ++r) {
      double sk = 0.0;
      for (int c = 0; c < D; ++c) sk += s[r * D + c] * k[c];
      delta[r] = beta * (v[r] - alpha * sk);
    }
    for (int r = 0; r < D; ++r) {
      for (int c = 0; c < D; ++c) s[r * D + c] = alpha * s[r * D + c] + delta[r] * k[c];
    }
    double o[D], sum = 0.0;
    for (int r = 0; r < D; ++r) {
      double sq = 0.0;
      for (int c = 0; c < D; ++c) sq += s[r * D + c] * q[c];
      o[r] = bf16r(scale * sq);
      sum += o[r] * o[r];
    }
    const double inv = 1.0 / std::sqrt(sum / D + kEps);
    for (int r = 0; r < D; ++r) {
      const double n = bf16r(o[r] * inv);
      const double m = bf16r(bf16_to_f32(w.norm[r]) * n);
      gated[static_cast<std::size_t>(h) * D + r] = bf16r(m * sigmoid(z[static_cast<std::size_t>(h) * D + r]));
    }
  }
  return project(w.out, gated);
}

// Inputs of one token of one lane, uniform in [-1, 1).
std::vector<uint16_t> token_input(uint32_t lane, int position) {
  std::vector<uint16_t> v(H);
  for (int i = 0; i < H; ++i) {
    v[i] = f32_to_bf16(hash_uniform(2000 + lane, static_cast<uint64_t>(position) * H + i, 1.0F));
  }
  return v;
}

// Output check of one call: rows of y (BF16) against the fp64 rows.
void check_output(const std::string &name, const std::vector<uint16_t> &y, const std::vector<std::vector<double>> &ref) {
  double num = 0.0, den = 0.0, worst = 0.0, peak = 0.0;
  for (std::size_t r = 0; r < ref.size(); ++r) {
    for (int i = 0; i < H; ++i) {
      const double e = bf16_to_f32(y[r * H + i]) - ref[r][i];
      num += e * e;
      den += ref[r][i] * ref[r][i];
      worst = std::max(worst, std::fabs(e));
      peak = std::max(peak, std::fabs(ref[r][i]));
    }
  }
  const double rel = std::sqrt(num / den);
  std::printf("  %s: %zu rows, relative L2 %.3e, worst %.3e of max %.3e\n", name.c_str(), ref.size(), rel, worst, peak);
  check(rel <= std::ldexp(1.0, -7), name + ": relative L2 within 2^-7");
  check(worst <= std::ldexp(peak, -6), name + ": every element within 2^-6 of the largest reference");
}

struct Device {
  DeviceBytes conv{static_cast<std::size_t>(kSlots) * 3 * C * 2};
  DeviceBytes recurrent{static_cast<std::size_t>(kSlots) * VH * D * D * 4};
  fn::gdn::State state() const {
    fn::gdn::State s;
    s.conv = conv.p;
    s.recurrent = recurrent.as<float>();
    s.slots = kSlots;
    return s;
  }
};

// The kernel nodes `launch()` captures on `stream`, or -1 when it fails.
template <class Launch>
int captured_kernels(cudaStream_t stream, Launch launch) {
  cudaGraph_t graph = nullptr;
  MOE_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  const int32_t rc = launch();
  MOE_CUDA(cudaStreamEndCapture(stream, &graph));
  std::size_t count = 0;
  MOE_CUDA(cudaGraphGetNodes(graph, nullptr, &count));
  std::vector<cudaGraphNode_t> nodes(count);
  MOE_CUDA(cudaGraphGetNodes(graph, nodes.data(), &count));
  int kernels = 0;
  for (cudaGraphNode_t node : nodes) {
    cudaGraphNodeType type;
    MOE_CUDA(cudaGraphNodeGetType(node, &type));
    kernels += type == cudaGraphNodeTypeKernel ? 1 : 0;
  }
  MOE_CUDA(cudaGraphDestroy(graph));
  return rc == 0 ? kernels : -1;
}

// A producer that releases its programmatic dependent at entry and writes late: after `wait_ns`
// on the global timer, `n` 16-byte vectors from `from` to `to`, twice (two buffers).
__global__ void late_copy_kernel(const uint4 *from_a, uint4 *to_a, std::size_t n_a, const uint4 *from_b, uint4 *to_b,
                                 std::size_t n_b, unsigned long long wait_ns) {
  ignis::pdl::launch_dependents();
  unsigned long long start = 0, now = 0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
  do {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
  } while (now - start < wait_ns);
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n_a; i += stride) to_a[i] = from_a[i];
  for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n_b; i += stride) to_b[i] = from_b[i];
}

// A reader launched as a programmatic dependent that never waits: `n` vectors from `from` at entry.
__global__ void early_copy_kernel(const uint4 *from, uint4 *to, std::size_t n) {
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n; i += stride) to[i] = from[i];
}

fn::Geometry geometry() {
  fn::Geometry g;
  g.hidden = H;
  g.gdn_qk_heads = fn::gdn::kQkHeads;
  g.gdn_value_heads = VH;
  g.gdn_head_dim = D;
  g.gdn_conv_kernel = 4;
  g.rms_norm_eps = kEps;
  return g;
}

}  // namespace

int main() {
  // GitHub #819: the chain's old switches, set before any call where fusion.cu would have read them
  // (the C runtime's environment), change nothing: every chain check below holds with them.
#ifdef _WIN32
  _putenv_s("IGNIS_FN_GDN_CHAIN_FUSED", "0");
  _putenv_s("IGNIS_FN_GDN_CHAIN_VERIFY", "0");
#else
  setenv("IGNIS_FN_GDN_CHAIN_FUSED", "0", 1);
  setenv("IGNIS_FN_GDN_CHAIN_VERIFY", "0", 1);
#endif
  MOE_CUDA(cudaSetDevice(0));
  if (ignis_fp8_linear_prepare() != 0) {
    std::fprintf(stderr, "FATAL: ignis_fp8_linear_prepare: %s\n", ignis_fp8_linear_last_error());
    return EXIT_FAILURE;
  }
  const fn::Geometry g = geometry();
  check(fn::gdn::check_geometry(g) == nullptr, "the real geometry is accepted");
  {
    fn::Geometry other = g;
    other.gdn_value_heads = 64;
    check(fn::gdn::check_geometry(other) != nullptr, "another value-head count is refused");
  }

  Weights w;
  build(w);
  const fn::GdnWeights wv = w.view();
  Device dev;
  // Slots 1 and 2 are other sequences' state: a pattern no call may touch.
  MOE_CUDA(cudaMemset(dev.conv.p, 0, dev.conv.bytes));
  MOE_CUDA(cudaMemset(dev.recurrent.p, 0, dev.recurrent.bytes));
  for (int s : {1, 2}) {
    MOE_CUDA(cudaMemset(static_cast<char *>(dev.conv.p) + static_cast<std::size_t>(s) * 3 * C * 2, 0x3C, 3 * C * 2));
    MOE_CUDA(cudaMemset(static_cast<char *>(dev.recurrent.p) + static_cast<std::size_t>(s) * VH * D * D * 4, 0x3C,
                        static_cast<std::size_t>(VH) * D * D * 4));
  }

  constexpr int kMaxRows = 70;
  ninfer::DeviceArena arena(fn::fn_gdn_layer_scratch_bytes(g, kMaxRows));
  DeviceBytes d_x(static_cast<std::size_t>(kMaxRows) * H * 2), d_y(static_cast<std::size_t>(kMaxRows) * H * 2);
  DeviceBytes d_slots(16 * 4);
  cudaStream_t stream;
  MOE_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

  const int slot_of[3] = {3, 0, 4};
  Lane lanes[3];
  int position[3] = {0, 0, 0};

  // One call: `lanes_in_call` lanes (all three in decode) of `tokens` tokens each.
  auto call = [&](const std::string &name, const std::vector<int> &lane_ids, int tokens, cudaGraphExec_t *graph) {
    const int rows = static_cast<int>(lane_ids.size()) * tokens;
    std::vector<uint16_t> x(static_cast<std::size_t>(rows) * H);
    std::vector<std::vector<double>> ref;
    std::vector<int32_t> slots;
    for (std::size_t l = 0; l < lane_ids.size(); ++l) {
      const int id = lane_ids[l];
      slots.push_back(slot_of[id]);
      for (int t = 0; t < tokens; ++t) {
        const std::vector<uint16_t> xt = token_input(static_cast<uint32_t>(id), position[id] + t);
        std::copy(xt.begin(), xt.end(), x.begin() + (l * tokens + t) * static_cast<std::size_t>(H));
        ref.push_back(reference_token(w, lanes[id], as_double(xt.data(), xt.size())));
      }
      position[id] += tokens;
    }
    upload(d_x, x);
    upload(d_slots, slots);
    MOE_CUDA(cudaDeviceSynchronize());  // pageable uploads may still be in flight for another stream
    fn::Batch batch;
    batch.lanes = static_cast<int32_t>(lane_ids.size());
    batch.tokens = tokens;
    batch.slots = d_slots.as<int32_t>();
    if (graph != nullptr) {
      MOE_CUDA(cudaGraphLaunch(*graph, stream));
    } else {
      arena.reset_peak();
      FN_RC(fn::gdn::run(g, dev.state(), wv, batch, d_x.p, d_y.p, arena, stream));
    }
    MOE_CUDA(cudaStreamSynchronize(stream));
    if (graph == nullptr) {
      check(arena.peak_used() <= fn::fn_gdn_layer_scratch_bytes(g, rows),
            name + ": scratch peak " + std::to_string(arena.peak_used()) + " within fn_gdn_layer_scratch_bytes");
    }
    check_output(name, download<uint16_t>(d_y.p, static_cast<std::size_t>(rows) * H), ref);
  };

  call("prefill lane A, 70 tokens (one 64-token chunk + tail)", {0}, 70, nullptr);
  call("prefill lane B, 5 tokens", {1}, 5, nullptr);
  call("prefill lane C, 1 token", {2}, 1, nullptr);
  call("decode round 1, 3 lanes, eager", {0, 1, 2}, 1, nullptr);

  // Rounds 2 and 3 replay one captured graph; round 3 takes the lanes in another order, so its
  // inputs and slots both change under the same launches.
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  {
    fn::Batch batch;
    batch.lanes = 3;
    batch.tokens = 1;
    batch.slots = d_slots.as<int32_t>();
    MOE_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    const int32_t rc = fn::gdn::run(g, dev.state(), wv, batch, d_x.p, d_y.p, arena, stream);
    MOE_CUDA(cudaStreamEndCapture(stream, &graph));
    FN_RC(rc);
    MOE_CUDA(cudaGraphInstantiate(&exec, graph, 0));
  }
  call("decode round 2, graph replay", {0, 1, 2}, 1, &exec);
  call("decode round 3, graph replay, lanes C A B", {2, 0, 1}, 1, &exec);
  MOE_CUDA(cudaGraphExecDestroy(exec));
  MOE_CUDA(cudaGraphDestroy(graph));
  call("prefill lane A again, 20 tokens on a carried state", {0}, 20, nullptr);

  // Final states: the lanes' against fp64, the other slots untouched.
  const std::vector<uint16_t> conv = download<uint16_t>(dev.conv.p, static_cast<std::size_t>(kSlots) * 3 * C);
  const std::vector<float> rec = download<float>(dev.recurrent.p, static_cast<std::size_t>(kSlots) * VH * D * D);
  for (int id = 0; id < 3; ++id) {
    const std::size_t cb = static_cast<std::size_t>(slot_of[id]) * 3 * C;
    int exact = 0, within = 0;
    for (std::size_t i = 0; i < static_cast<std::size_t>(3) * C; ++i) {
      const double got = bf16_to_f32(conv[cb + i]), want = lanes[id].taps[i];
      exact += got == want;
      // Both sides round to BF16 values within the FP8 linear's fp32 accumulation bound of the
      // same sum: they differ by at most that bound plus the two roundings (a near-zero tap may
      // round apart by more than one of its own ulps).
      within += std::fabs(got - want) <= lanes[id].tap_bound[i] + std::ldexp(std::fabs(got) + std::fabs(want), -8);
    }
    check(within == 3 * C, "lane " + std::to_string(id) + ": conv taps within the projection's rounding bound");
    check(exact >= 3 * C * 99 / 100, "lane " + std::to_string(id) + ": conv taps 99% exact");
    const std::size_t rb = static_cast<std::size_t>(slot_of[id]) * VH * D * D;
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < static_cast<std::size_t>(VH) * D * D; ++i) {
      const double e = rec[rb + i] - lanes[id].state[i];
      num += e * e;
      den += lanes[id].state[i] * lanes[id].state[i];
    }
    const double rel = std::sqrt(num / den);
    std::printf("  lane %d (slot %d): taps %d/%d exact, state relative L2 %.3e\n", id, slot_of[id], exact, 3 * C, rel);
    check(rel <= std::ldexp(1.0, -7), "lane " + std::to_string(id) + ": recurrent state within relative L2 2^-7");
  }
  for (int s : {1, 2}) {
    bool same = true;
    const auto *cb = reinterpret_cast<const uint8_t *>(&conv[static_cast<std::size_t>(s) * 3 * C]);
    for (std::size_t i = 0; i < static_cast<std::size_t>(3) * C * 2; ++i) same = same && cb[i] == 0x3C;
    const auto *rb = reinterpret_cast<const uint8_t *>(&rec[static_cast<std::size_t>(s) * VH * D * D]);
    for (std::size_t i = 0; i < static_cast<std::size_t>(VH) * D * D * 4; ++i) same = same && rb[i] == 0x3C;
    check(same, "slot " + std::to_string(s) + " (no lane's) is untouched");
  }

  // GitHub #933: a prompt chunk on ignis's own GDN prefill (kernel/src/gdn_prefill.h, Batch::
  // gdn_prefill_ours), Qwen4-35B-A3B's route by default and Flash-Next's under IGNIS_GDN_PREFILL=ours,
  // held to the vendored route, its oracle. A lane in a fresh slot prefills 40, 130 and 70 tokens
  // (under gdn_prefill::kMinTokens, then four and two of the recurrence's 32-token chunks with
  // ragged tails, the state carried) three ways: the vendored route; ours with the lane's slot named
  // (Batch::prompt_slot: its state read and written in place); ours without (through the state
  // image). Each call's output against the fp64 restatement within the bound above, and the lane's
  // final state; the 40-token call, which ours does not take, bit for bit the vendored route's; ours'
  // two ways bit for bit; every other slot untouched; each call's scratch peak within
  // fn_gdn_layer_scratch_bytes. Ours takes its prepare in the form a load picks for the card
  // (Batch::gdn_prefill_tensor_cores, GitHub #926): the tensor cores' from compute capability 12.0
  // (kernel/src/full_rate.h), the CUDA cores' below.
  {
    const bool tensor_cores = ignis::full_rate::f32_accumulate_here();
    std::printf("  #933: ours' prepare on the %s\n", tensor_cores ? "tensor cores" : "CUDA cores");
    check(fn::gdn_prefill_ours_by_default(g) == (VH == fn::kQwen4Heads.gdn_value_heads),
          std::string(test_geometry::kModel) + (VH == fn::kQwen4Heads.gdn_value_heads ? " takes" : " does not take") +
              " ignis's own GDN prefill by default");
    constexpr int kSlot = 6;
    constexpr int kCalls[3] = {40, 130, 70};
    constexpr int kWidest = 130;
    ninfer::DeviceArena wide(fn::fn_gdn_layer_scratch_bytes(g, kWidest));
    DeviceBytes x_wide(static_cast<std::size_t>(kWidest) * H * 2), y_wide(static_cast<std::size_t>(kWidest) * H * 2);
    Lane ref_lane;
    std::vector<uint16_t> xs[3];
    std::vector<std::vector<double>> refs[3];
    for (int c = 0, at = 0; c < 3; at += kCalls[c], ++c) {
      for (int t = 0; t < kCalls[c]; ++t) {
        const std::vector<uint16_t> xt = token_input(9, at + t);
        xs[c].insert(xs[c].end(), xt.begin(), xt.end());
        refs[c].push_back(reference_token(w, ref_lane, as_double(xt.data(), xt.size())));
      }
    }
    const std::size_t conv_slot = static_cast<std::size_t>(3) * C, rec_slot = static_cast<std::size_t>(VH) * D * D;
    const std::vector<uint16_t> conv_before = download<uint16_t>(dev.conv.p, kSlots * conv_slot);
    const std::vector<float> rec_before = download<float>(dev.recurrent.p, kSlots * rec_slot);
    struct Way {
      const char *name;
      bool ours;
      bool in_place;
    };
    const Way ways[3] = {{"vendored", false, false}, {"ours, the slot in place", true, true},
                         {"ours, through the state image", true, false}};
    std::vector<uint16_t> y_of[3][3], conv_of[3];
    std::vector<float> rec_of[3];
    upload(d_slots, std::vector<int32_t>{kSlot});
    for (int wi = 0; wi < 3; ++wi) {
      MOE_CUDA(cudaMemset(static_cast<char *>(dev.conv.p) + kSlot * conv_slot * 2, 0, conv_slot * 2));
      MOE_CUDA(cudaMemset(static_cast<char *>(dev.recurrent.p) + kSlot * rec_slot * 4, 0, rec_slot * 4));
      for (int c = 0; c < 3; ++c) {
        upload(x_wide, xs[c]);
        MOE_CUDA(cudaDeviceSynchronize());
        fn::Batch batch;
        batch.lanes = 1;
        batch.tokens = kCalls[c];
        batch.slots = d_slots.as<int32_t>();
        batch.gdn_prefill_ours = ways[wi].ours;
        batch.gdn_prefill_tensor_cores = ways[wi].ours && tensor_cores;
        batch.prompt_slot = ways[wi].in_place ? kSlot : -1;
        wide.reset_peak();
        FN_RC(fn::gdn::run(g, dev.state(), wv, batch, x_wide.p, y_wide.p, wide, stream));
        MOE_CUDA(cudaStreamSynchronize(stream));
        const std::string name = std::string("#933 ") + ways[wi].name + ", " + std::to_string(kCalls[c]) + " tokens";
        check(wide.peak_used() <= fn::fn_gdn_layer_scratch_bytes(g, kCalls[c]),
              name + ": scratch peak " + std::to_string(wide.peak_used()) + " within fn_gdn_layer_scratch_bytes");
        y_of[wi][c] = download<uint16_t>(y_wide.p, static_cast<std::size_t>(kCalls[c]) * H);
        check_output(name, y_of[wi][c], refs[c]);
      }
      conv_of[wi] = download<uint16_t>(dev.conv.p, kSlots * conv_slot);
      rec_of[wi] = download<float>(dev.recurrent.p, kSlots * rec_slot);
      double num = 0.0, den = 0.0;
      for (std::size_t i = 0; i < rec_slot; ++i) {
        const double e = rec_of[wi][kSlot * rec_slot + i] - ref_lane.state[i];
        num += e * e;
        den += ref_lane.state[i] * ref_lane.state[i];
      }
      std::printf("  #933 %s: the lane's state relative L2 %.3e\n", ways[wi].name, std::sqrt(num / den));
      check(std::sqrt(num / den) <= std::ldexp(1.0, -7),
            std::string("#933 ") + ways[wi].name + ": the lane's state within relative L2 2^-7");
      bool others = true;
      for (int sl = 0; sl < kSlots; ++sl) {
        if (sl == kSlot) continue;
        others = others && std::equal(conv_of[wi].begin() + sl * conv_slot, conv_of[wi].begin() + (sl + 1) * conv_slot,
                                      conv_before.begin() + sl * conv_slot) &&
                 std::memcmp(rec_of[wi].data() + sl * rec_slot, rec_before.data() + sl * rec_slot, rec_slot * 4) == 0;
      }
      check(others, std::string("#933 ") + ways[wi].name + ": every other slot untouched");
    }
    check(y_of[1][0] == y_of[0][0] && y_of[2][0] == y_of[0][0],
          "#933: a call under gdn_prefill::kMinTokens keeps the vendored route, bit for bit");
    check(y_of[1][1] == y_of[2][1] && y_of[1][2] == y_of[2][2] && conv_of[1] == conv_of[2] &&
              std::memcmp(rec_of[1].data(), rec_of[2].data(), rec_of[1].size() * 4) == 0,
          "#933: ours with the slot in place is ours through the state image, bit for bit");
    check(y_of[1][1] != y_of[0][1], "#933: ours is not the vendored route (the comparison has power)");
  }

  // fn_gdn_layer on a seq pool of three GDN layers, one sequence: bit-identical to gdn::run on
  // buffers of its own, its state in layer 1 of the sequence's slot and nowhere else.
  {
    ignis_seq_pool_spec spec{};
    spec.num_kv_heads = 2;
    spec.head_dim = 256;
    spec.kv_format = IGNIS_KV_FORMAT_BF16;
    spec.kv_page_group_count = 4;
    spec.max_context_tokens = 256;
    spec.slot_count = 2;
    spec.gdn_num_layers = 3;
    spec.gdn_conv_channels = C;
    spec.gdn_value_heads = VH;
    spec.gdn_head_dim = D;
    spec.vocab = 1024;
    spec.kv_num_layers = 1;
    ignis_seq_pool *pool = nullptr;
    ignis_seq *seq = nullptr;
    if (ignis_seq_pool_create(&spec, &pool) != 0 || ignis_seq_alloc(pool, 64, &seq) != 0) {
      std::fprintf(stderr, "FATAL: seq pool: %s\n", ignis_seq_last_error());
      return EXIT_FAILURE;
    }
    fn::Context ctx;
    ctx.g = g;
    ctx.pool = pool;
    Device own;
    MOE_CUDA(cudaMemset(own.conv.p, 0, own.conv.bytes));
    MOE_CUDA(cudaMemset(own.recurrent.p, 0, own.recurrent.bytes));
    DeviceBytes d_y_own(d_y.bytes);
    bool same = true;
    for (int tokens : {6, 1}) {
      std::vector<uint16_t> x;
      for (int t = 0; t < tokens; ++t) {
        const std::vector<uint16_t> xt = token_input(7, 100 * tokens + t);
        x.insert(x.end(), xt.begin(), xt.end());
      }
      upload(d_x, x);
      upload(d_slots, std::vector<int32_t>{seq->slot});
      MOE_CUDA(cudaDeviceSynchronize());
      fn::Batch batch;
      batch.lanes = 1;
      batch.tokens = tokens;
      batch.slots = d_slots.as<int32_t>();
      FN_RC(fn::fn_gdn_layer(ctx, 1, wv, batch, d_x.p, d_y.p, arena, stream));
      FN_RC(fn::gdn::run(g, own.state(), wv, batch, d_x.p, d_y_own.p, arena, stream));
      MOE_CUDA(cudaStreamSynchronize(stream));
      same = same && download<uint16_t>(d_y.p, static_cast<std::size_t>(tokens) * H) ==
                         download<uint16_t>(d_y_own.p, static_cast<std::size_t>(tokens) * H);
    }
    check(same, "fn_gdn_layer: prefill and decode outputs bit-identical to gdn::run");
    const std::size_t conv_bytes = static_cast<std::size_t>(3) * C * 2;
    const std::size_t rec_bytes = static_cast<std::size_t>(VH) * D * D * 4;
    auto bytes_at = [](const void *p, std::size_t n) { return download<uint8_t>(p, n); };
    check(bytes_at(pool->gdn_pool.conv_slot(1, seq->slot).data, conv_bytes) ==
                  bytes_at(static_cast<const char *>(own.conv.p) + seq->slot * conv_bytes, conv_bytes) &&
              bytes_at(pool->gdn_pool.recurrent_slot(1, seq->slot).data, rec_bytes) ==
                  bytes_at(static_cast<const char *>(own.recurrent.p) + seq->slot * rec_bytes, rec_bytes),
          "fn_gdn_layer: the state lands in GDN layer 1 at the sequence's slot");
    bool others_zero = true;
    for (uint32_t layer : {0U, 2U}) {
      for (uint8_t b : bytes_at(pool->gdn_pool.conv_slot(layer, seq->slot).data, conv_bytes)) others_zero = others_zero && b == 0;
      for (uint8_t b : bytes_at(pool->gdn_pool.recurrent_slot(layer, seq->slot).data, rec_bytes)) others_zero = others_zero && b == 0;
    }
    check(others_zero, "fn_gdn_layer: GDN layers 0 and 2 are untouched");
    fn::Batch one;
    one.lanes = 1;
    one.tokens = 1;
    one.slots = d_slots.as<int32_t>();
    check(fn::fn_gdn_layer(ctx, 3, wv, one, d_x.p, d_y.p, arena, stream) != 0 &&
              std::strstr(fn::fn_last_error(), "GDN layer 3") != nullptr,
          "fn_gdn_layer: a GDN ordinal past the pool's layers is refused by name");
    fn::Context no_pool;
    no_pool.g = g;
    check(fn::fn_gdn_layer(no_pool, 0, wv, one, d_x.p, d_y.p, arena, stream) != 0 &&
              std::strstr(fn::fn_last_error(), "no seq pool") != nullptr,
          "fn_gdn_layer: a context without a seq pool is refused by name");
    ignis_seq_release(pool, seq);
    ignis_seq_pool_free(pool);
  }

  // GitHub #306, step 4 (fusion.h's Gdn): the four projections in one grouped GEMV launch and the
  // gating inside the convolution's launch, against the five launches, bit for bit -- the output
  // and every slot's conv taps and recurrent state, each run from the same state over a poisoned
  // arena -- for 1, 3 and 5 decode lanes and one-lane prefills of 6 tokens (grouped) and 70 (past
  // the GEMV's 8 rows: the four in one tensor-core launch where the card holds the tiled route,
  // GitHub #956, else only the gating moves). Fused, a call captures 4 fewer kernels (1 past 8 rows
  // on a card without the tiled route).
  // gdn::run's own routes (gdn::run_route), never the decode chain the arm after this one checks.
  {
    const std::size_t conv_bytes = dev.conv.bytes, rec_bytes = dev.recurrent.bytes;
    const std::vector<uint8_t> conv0 = download<uint8_t>(dev.conv.p, conv_bytes);
    const std::vector<uint8_t> rec0 = download<uint8_t>(dev.recurrent.p, rec_bytes);
    struct Shape {
      std::vector<int32_t> slots;
      int tokens;
    };
    const Shape shapes[] = {{{3}, 1}, {{3, 0, 4}, 1}, {{4, 3, 2, 1, 0}, 1}, {{0}, 6}, {{4}, 70}};
    for (const Shape &shape : shapes) {
      const int lanes_n = static_cast<int>(shape.slots.size());
      const int rows = lanes_n * shape.tokens;
      const std::string name = "fused GDN, " + std::to_string(lanes_n) + " lane(s) of " + std::to_string(shape.tokens);
      std::vector<uint16_t> x;
      for (int r = 0; r < rows; ++r) {
        const std::vector<uint16_t> xt = token_input(9, 1000 + r);
        x.insert(x.end(), xt.begin(), xt.end());
      }
      upload(d_x, x);
      upload(d_slots, shape.slots);
      MOE_CUDA(cudaDeviceSynchronize());
      fn::Batch batch;
      batch.lanes = lanes_n;
      batch.tokens = shape.tokens;
      batch.slots = d_slots.as<int32_t>();
      std::vector<uint16_t> y[2];
      std::vector<uint8_t> conv_after[2], rec_after[2];
      int kernels[2] = {};
      for (int fused = 0; fused < 2; ++fused) {
        fn::set_fused(fn::Fusion::Gdn, fused == 1);
        upload(dev.conv, conv0);
        upload(dev.recurrent, rec0);
        MOE_CUDA(cudaMemset(arena.base(), 0xFF, arena.capacity()));
        MOE_CUDA(cudaMemset(d_y.p, 0xFF, d_y.bytes));
        MOE_CUDA(cudaDeviceSynchronize());
        FN_RC(fn::gdn::run_route(g, dev.state(), wv, batch, d_x.p, d_y.p, arena, stream));
        MOE_CUDA(cudaStreamSynchronize(stream));
        y[fused] = download<uint16_t>(d_y.p, static_cast<std::size_t>(rows) * H);
        conv_after[fused] = download<uint8_t>(dev.conv.p, conv_bytes);
        rec_after[fused] = download<uint8_t>(dev.recurrent.p, rec_bytes);
        kernels[fused] = captured_kernels(stream, [&] { return fn::gdn::run_route(g, dev.state(), wv, batch, d_x.p, d_y.p, arena, stream); });
      }
      fn::set_fused(fn::Fusion::Gdn, true);
      const bool finite = std::all_of(y[0].begin(), y[0].end(), [](uint16_t v) { return (v & 0x7F80U) != 0x7F80U; });
      check(finite, name + ": the five-launch output is finite (the comparison has power)");
      check(y[1] == y[0], name + ": the output is the five-launch route's, bit for bit");
      check(conv_after[1] == conv_after[0] && conv_after[0] != conv0,
            name + ": the conv taps are the five-launch route's, bit for bit");
      check(rec_after[1] == rec_after[0] && rec_after[0] != rec0,
            name + ": the recurrent state is the five-launch route's, bit for bit");
      // GitHub #956: past 8 rows the four in one launch where the card holds the tiled route.
      const int fewer = rows <= 8 || ignis_fp8_linear_tiled_here() != 0 ? 4 : 1;
      check(kernels[0] - kernels[1] == fewer, name + ": " + std::to_string(fewer) + " fewer kernels fused (got " +
                                                  std::to_string(kernels[0]) + " and " + std::to_string(kernels[1]) +
                                                  ")");
    }
    upload(dev.conv, conv0);
    upload(dev.recurrent, rec0);
  }

  // GitHub #819: gdn::run hands a decode call to the decode chain (gdn_decode.h: three launches,
  // the second and third each a programmatic dependent of the one before it, the recurrence at 32
  // warps) -- against gdn::run's own route (gdn::run_route), bit for bit: the output and every
  // slot's conv taps and recurrent state, each run from the same state over a poisoned arena,
  // eagerly and replaying a captured graph twice (its second replay from the first's state), for
  // 1, 2, 3, 4, 5 and 8 decode lanes. A one-lane prefill of 6 tokens is not the chain's: the same
  // kernels either way.
  {
    const std::size_t conv_bytes = dev.conv.bytes, rec_bytes = dev.recurrent.bytes;
    const std::vector<uint8_t> conv0 = download<uint8_t>(dev.conv.p, conv_bytes);
    const std::vector<uint8_t> rec0 = download<uint8_t>(dev.recurrent.p, rec_bytes);
    struct Shape {
      std::vector<int32_t> slots;
      int tokens;
    };
    const Shape shapes[] = {{{3}, 1}, {{1, 4}, 1}, {{3, 0, 4}, 1}, {{2, 0, 3, 1}, 1}, {{4, 3, 2, 1, 0}, 1},
                            {{7, 6, 5, 4, 3, 2, 1, 0}, 1}, {{0}, 6}};
    for (const Shape &shape : shapes) {
      const int lanes_n = static_cast<int>(shape.slots.size());
      const int rows = lanes_n * shape.tokens;
      const std::string name = "GDN chain, " + std::to_string(lanes_n) + " lane(s) of " + std::to_string(shape.tokens);
      std::vector<uint16_t> x;
      for (int r = 0; r < rows; ++r) {
        const std::vector<uint16_t> xt = token_input(11, 2000 + r);
        x.insert(x.end(), xt.begin(), xt.end());
      }
      upload(d_x, x);
      upload(d_slots, shape.slots);
      MOE_CUDA(cudaDeviceSynchronize());
      fn::Batch batch;
      batch.lanes = lanes_n;
      batch.tokens = shape.tokens;
      batch.slots = d_slots.as<int32_t>();
      // [the route, gdn::run][eager, graph]: the output after one call, the state after it (eager)
      // or after two replays (graph).
      std::vector<uint16_t> y[2][2];
      std::vector<uint8_t> conv_after[2][2], rec_after[2][2];
      int kernels[2] = {};
      for (int chain = 0; chain < 2; ++chain) {
        const auto run = [&] {
          return chain == 1 ? fn::gdn::run(g, dev.state(), wv, batch, d_x.p, d_y.p, arena, stream)
                            : fn::gdn::run_route(g, dev.state(), wv, batch, d_x.p, d_y.p, arena, stream);
        };
        kernels[chain] = captured_kernels(stream, run);
        for (int graph = 0; graph < 2; ++graph) {
          upload(dev.conv, conv0);
          upload(dev.recurrent, rec0);
          MOE_CUDA(cudaMemset(arena.base(), 0xFF, arena.capacity()));
          MOE_CUDA(cudaMemset(d_y.p, 0xFF, d_y.bytes));
          MOE_CUDA(cudaDeviceSynchronize());
          if (graph == 0) {
            FN_RC(run());
            FN_RC(run());
          } else {
            cudaGraph_t captured = nullptr;
            MOE_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            const int32_t rc = run();
            MOE_CUDA(cudaStreamEndCapture(stream, &captured));
            check(rc == 0, name + ": the capture's call: " + fn::fn_last_error());
            cudaGraphExec_t exec = nullptr;
            MOE_CUDA(cudaGraphInstantiate(&exec, captured, 0));
            MOE_CUDA(cudaGraphLaunch(exec, stream));
            MOE_CUDA(cudaGraphLaunch(exec, stream));
            MOE_CUDA(cudaStreamSynchronize(stream));
            MOE_CUDA(cudaGraphExecDestroy(exec));
            MOE_CUDA(cudaGraphDestroy(captured));
          }
          MOE_CUDA(cudaStreamSynchronize(stream));
          y[chain][graph] = download<uint16_t>(d_y.p, static_cast<std::size_t>(rows) * H);
          conv_after[chain][graph] = download<uint8_t>(dev.conv.p, conv_bytes);
          rec_after[chain][graph] = download<uint8_t>(dev.recurrent.p, rec_bytes);
        }
      }
      const bool finite =
          std::all_of(y[0][0].begin(), y[0][0].end(), [](uint16_t v) { return (v & 0x7F80U) != 0x7F80U; });
      check(finite && conv_after[0][0] != conv0 && rec_after[0][0] != rec0,
            name + ": gdn::run's own output is finite and its state moved (the comparison has power)");
      for (int graph = 0; graph < 2; ++graph) {
        const std::string how = graph == 0 ? " (eager)" : " (graph)";
        check(y[1][graph] == y[0][graph], name + how + ": the output is gdn::run's own, bit for bit");
        check(conv_after[1][graph] == conv_after[0][graph], name + how + ": the conv taps are gdn::run's own, bit for bit");
        check(rec_after[1][graph] == rec_after[0][graph],
              name + how + ": the recurrent state is gdn::run's own, bit for bit");
      }
      check(y[0][1] == y[0][0] && conv_after[0][1] == conv_after[0][0] && rec_after[0][1] == rec_after[0][0],
            name + ": gdn::run's own graph replays are its eager calls'");
      const int expected = shape.tokens == 1 ? 3 : kernels[0];
      check(kernels[1] == expected, name + ": gdn::run captures " + std::to_string(expected) + " kernels (got " +
                                        std::to_string(kernels[1]) + ", " + std::to_string(kernels[0]) + " on its own route)");
      // GitHub #819: the chain's other routes, called directly (gdn_decode.h's DecodeRoute) -- without
      // the programmatic dependencies (the route a card below compute capability 9.0 takes, forced
      // here), unfused (the vendored recurrence between the chain's own kernels), and the fused
      // recurrence at 8 and 16 warps -- each run twice eagerly from the same state, against gdn::run's own.
      if (shape.tokens == 1) {
        struct Route {
          bool fused, pdl;
          int warps;
          const char *what;
        };
        const Route routes[] = {{true, false, 32, "fused, no programmatic dependency"},
                                {false, true, 32, "unfused"},
                                {false, false, 32, "unfused, no programmatic dependency"},
                                {true, true, 8, "fused, 8 warps"},
                                {true, false, 16, "fused, 16 warps, no programmatic dependency"}};
        for (const Route &rt : routes) {
          fn::gdn::DecodeRoute route;
          route.fused = rt.fused;
          route.pdl = rt.pdl;
          route.recurrence_warps = rt.warps;
          upload(dev.conv, conv0);
          upload(dev.recurrent, rec0);
          MOE_CUDA(cudaMemset(arena.base(), 0xFF, arena.capacity()));
          MOE_CUDA(cudaMemset(d_y.p, 0xFF, d_y.bytes));
          MOE_CUDA(cudaDeviceSynchronize());
          FN_RC(fn::gdn::run_decode(g, dev.state(), wv, batch, d_x.p, d_y.p, arena, stream, route));
          FN_RC(fn::gdn::run_decode(g, dev.state(), wv, batch, d_x.p, d_y.p, arena, stream, route));
          MOE_CUDA(cudaStreamSynchronize(stream));
          const std::string how = name + " (" + rt.what + ")";
          check(download<uint16_t>(d_y.p, static_cast<std::size_t>(rows) * H) == y[0][0],
                how + ": the output is gdn::run's own, bit for bit");
          check(download<uint8_t>(dev.conv.p, conv_bytes) == conv_after[0][0],
                how + ": the conv taps are gdn::run's own, bit for bit");
          check(download<uint8_t>(dev.recurrent.p, rec_bytes) == rec_after[0][0],
                how + ": the recurrent state is gdn::run's own, bit for bit");
        }
      }
    }
    upload(dev.conv, conv0);
    upload(dev.recurrent, rec0);
    // What the chain does not take keeps gdn::run's route: a prefill chunk, a geometry that is no
    // model's of heads.h (this model's value heads at the other model's hidden), a BF16 projection.
    fn::Batch one;
    one.lanes = 1;
    one.tokens = 1;
    one.slots = d_slots.as<int32_t>();
    check(fn::gdn::decode_chain_admits(g, wv, one), "the chain admits a one-token decode call");
    fn::Batch chunk = one;
    chunk.tokens = 6;
    check(!fn::gdn::decode_chain_admits(g, wv, chunk), "the chain does not admit a prefill chunk");
    fn::Geometry other = g;
    other.hidden = H == 2560 ? 2048 : 2560;
    check(!fn::gdn::decode_chain_admits(other, wv, one), "the chain does not admit another model's hidden");
    fn::GdnWeights bf16_out = wv;
    bf16_out.out_proj.format = fn::WeightFormat::Bf16;
    check(!fn::gdn::decode_chain_admits(g, bf16_out, one), "the chain does not admit a BF16 projection");
    check(fn::gdn::run_decode(other, dev.state(), wv, one, d_x.p, d_y.p, arena, stream, fn::gdn::DecodeRoute{}) != 0 &&
              std::strstr(fn::fn_last_error(), "hidden and value heads") != nullptr,
          "the chain refuses another model's hidden by name");
  }

#ifdef IGNIS_TEST_QWEN4_35B_A3B
  // GitHub #881: the five projections in the six-bit form (ignis_f6_linear.h) -- decode calls of 1
  // to 8 lanes through the chain's six-bit twins, a one-lane prefill of 6 tokens through the form's
  // GEMV and one of 70 through its codes staged as E4M3 for the FP8 route -- against the same calls
  // on FP8 projections holding the form's rounded codes, bit for bit: the output and every slot's
  // conv taps and recurrent state, each from the same state over a poisoned arena.
  {
    const std::size_t conv_bytes = dev.conv.bytes, rec_bytes = dev.recurrent.bytes;
    const std::vector<uint8_t> conv0 = download<uint8_t>(dev.conv.p, conv_bytes);
    const std::vector<uint8_t> rec0 = download<uint8_t>(dev.recurrent.p, rec_bytes);
    const Proj *projs[5] = {&w.qkv, &w.z, &w.a, &w.b, &w.out};
    std::vector<std::unique_ptr<DeviceBytes>> forms, rounded;
    std::size_t stage_bytes = 0;
    bool moved = false;
    for (const Proj *p : projs) {
      const std::size_t n = p->payload.size();
      forms.push_back(std::make_unique<DeviceBytes>(n));
      rounded.push_back(std::make_unique<DeviceBytes>(n));
      MOE_CUDA(cudaMemcpy(forms.back()->p, p->dev->p, n, cudaMemcpyDeviceToDevice));
      uint64_t unheld = 0;
      check(ignis_f6_rewrite(forms.back()->p, static_cast<uint32_t>(p->rows), static_cast<uint32_t>(p->cols), &unheld) ==
                    0 &&
                unheld == 0,
            std::string("six-bit: a projection takes the form: ") + ignis_f6_linear_last_error());
      check(ignis_f6_to_fp8(forms.back()->p, static_cast<uint32_t>(p->rows), static_cast<uint32_t>(p->cols),
                            rounded.back()->p, nullptr) == 0,
            std::string("six-bit: the form's codes: ") + ignis_f6_linear_last_error());
      MOE_CUDA(cudaDeviceSynchronize());
      moved = moved || download<uint8_t>(rounded.back()->p, n) != p->payload;
      stage_bytes = std::max(stage_bytes, n);
    }
    check(moved, "six-bit: the rounding moved some code (the comparison has power)");
    DeviceBytes stage(stage_bytes);
    fn::GdnWeights six = wv, fp8 = wv;
    fn::Linear *six_of[5] = {&six.in_proj_qkv, &six.in_proj_z, &six.in_proj_a, &six.in_proj_b, &six.out_proj};
    fn::Linear *fp8_of[5] = {&fp8.in_proj_qkv, &fp8.in_proj_z, &fp8.in_proj_a, &fp8.in_proj_b, &fp8.out_proj};
    for (int i = 0; i < 5; ++i) {
      six_of[i]->data = forms[static_cast<std::size_t>(i)]->p;
      six_of[i]->format = fn::WeightFormat::F6RowScale;
      six_of[i]->stage = stage.p;
      fp8_of[i]->data = rounded[static_cast<std::size_t>(i)]->p;
    }
    struct Shape {
      std::vector<int32_t> slots;
      int tokens;
    };
    const Shape shapes[] = {{{3}, 1},          {{1, 4}, 1}, {{3, 0, 4}, 1}, {{2, 0, 3, 1}, 1}, {{4, 3, 2, 1, 0}, 1},
                            {{7, 6, 5, 4, 3, 2, 1, 0}, 1}, {{0}, 6},    {{4}, 70}};
    for (const Shape &shape : shapes) {
      const int lanes_n = static_cast<int>(shape.slots.size());
      const int rows = lanes_n * shape.tokens;
      const std::string name = "six-bit GDN, " + std::to_string(lanes_n) + " lane(s) of " + std::to_string(shape.tokens);
      std::vector<uint16_t> x;
      for (int r = 0; r < rows; ++r) {
        const std::vector<uint16_t> xt = token_input(13, 3000 + r);
        x.insert(x.end(), xt.begin(), xt.end());
      }
      upload(d_x, x);
      upload(d_slots, shape.slots);
      MOE_CUDA(cudaDeviceSynchronize());
      fn::Batch batch;
      batch.lanes = lanes_n;
      batch.tokens = shape.tokens;
      batch.slots = d_slots.as<int32_t>();
      if (shape.tokens == 1) {
        check(fn::gdn::decode_chain_admits(g, six, batch), name + ": the chain admits the six-bit form");
      }
      std::vector<uint16_t> y[2];
      std::vector<uint8_t> conv_after[2], rec_after[2];
      for (int form = 0; form < 2; ++form) {
        upload(dev.conv, conv0);
        upload(dev.recurrent, rec0);
        MOE_CUDA(cudaMemset(arena.base(), 0xFF, arena.capacity()));
        MOE_CUDA(cudaMemset(d_y.p, 0xFF, d_y.bytes));
        MOE_CUDA(cudaDeviceSynchronize());
        FN_RC(fn::gdn::run(g, dev.state(), form == 1 ? six : fp8, batch, d_x.p, d_y.p, arena, stream));
        MOE_CUDA(cudaStreamSynchronize(stream));
        y[form] = download<uint16_t>(d_y.p, static_cast<std::size_t>(rows) * H);
        conv_after[form] = download<uint8_t>(dev.conv.p, conv_bytes);
        rec_after[form] = download<uint8_t>(dev.recurrent.p, rec_bytes);
      }
      const bool finite = std::all_of(y[0].begin(), y[0].end(), [](uint16_t v) { return (v & 0x7F80U) != 0x7F80U; });
      check(finite && conv_after[0] != conv0 && rec_after[0] != rec0,
            name + ": the rounded FP8 output is finite and the state moved (the comparison has power)");
      check(y[1] == y[0], name + ": the output is the rounded FP8 projections', bit for bit");
      check(conv_after[1] == conv_after[0], name + ": the conv taps are the rounded FP8 projections', bit for bit");
      check(rec_after[1] == rec_after[0], name + ": the recurrent state is the rounded FP8 projections', bit for bit");
    }
    upload(dev.conv, conv0);
    upload(dev.recurrent, rec0);
  }
#endif

  // The chain's two ends (gdn_decode.h): it starts only once the launch before it completes, and
  // releases the launch after it only once it completes. Right before a three-lane decode call, a
  // producer that releases its programmatic dependent at entry and writes the lanes' taps and states
  // 200 us later (late_copy_kernel, 128 CTAs of 256 threads); right after it, a reader launched
  // as the chain's programmatic dependent that copies y at entry without waiting. The output, the
  // taps, the states and the reader's copy must be those of the same call run after a synchronize,
  // eagerly and replaying a captured graph. A probe first, the producer and the reader alone, prints
  // whether the card starts a dependent early in each form (on the RTX 5090 under Windows it did in
  // the graph only). What this catches: on a card with programmatic launches (compute capability 9.0
  // and up), a chain whose first launch may start before the launch before it completes, or whose
  // last one releases its dependent before it completes, wherever the probe says the card starts a
  // dependent early (it then reads before the producer writes). What it cannot: anything below
  // compute capability 9.0 (no attribute: plain stream order), a form the probe says starts nothing
  // early, an order between the chain's own launches, or a schedule that happens to start the
  // consumer late.
  {
    const std::size_t conv_bytes = dev.conv.bytes, rec_bytes = dev.recurrent.bytes;
    const std::vector<uint8_t> conv0 = download<uint8_t>(dev.conv.p, conv_bytes);
    const std::vector<uint8_t> rec0 = download<uint8_t>(dev.recurrent.p, rec_bytes);
    const std::vector<int32_t> slots = {3, 0, 4};
    const int rows = static_cast<int>(slots.size());
    const std::size_t y_bytes = static_cast<std::size_t>(rows) * H * 2;
    std::vector<uint16_t> x;
    for (int r = 0; r < rows; ++r) {
      const std::vector<uint16_t> xt = token_input(13, 3000 + r);
      x.insert(x.end(), xt.begin(), xt.end());
    }
    upload(d_x, x);
    upload(d_slots, slots);
    fn::Batch batch;
    batch.lanes = rows;
    batch.tokens = 1;
    batch.slots = d_slots.as<int32_t>();
    const auto run = [&] { return fn::gdn::run(g, dev.state(), wv, batch, d_x.p, d_y.p, arena, stream); };
    upload(dev.conv, conv0);
    upload(dev.recurrent, rec0);
    MOE_CUDA(cudaMemset(arena.base(), 0xFF, arena.capacity()));
    MOE_CUDA(cudaMemset(d_y.p, 0xFF, d_y.bytes));
    MOE_CUDA(cudaDeviceSynchronize());
    FN_RC(run());
    MOE_CUDA(cudaStreamSynchronize(stream));
    const std::vector<uint8_t> y_ref = download<uint8_t>(d_y.p, y_bytes);
    const std::vector<uint8_t> conv_ref = download<uint8_t>(dev.conv.p, conv_bytes);
    const std::vector<uint8_t> rec_ref = download<uint8_t>(dev.recurrent.p, rec_bytes);

    DeviceBytes conv_src(conv_bytes), rec_src(rec_bytes), seen(y_bytes);
    upload(conv_src, conv0);
    upload(rec_src, rec0);
    // The producer, then (`probe`) the reader alone on the taps it writes -- whether the card starts
    // a dependent early here at all, the arm's power -- or the call and the reader on y.
    const auto sequence = [&](bool probe) -> int32_t {
      late_copy_kernel<<<128, 256, 0, stream>>>(conv_src.as<uint4>(), dev.conv.as<uint4>(), conv_bytes / 16,
                                                rec_src.as<uint4>(), dev.recurrent.as<uint4>(), rec_bytes / 16,
                                                200000ULL);
      if (cudaGetLastError() != cudaSuccess) return -1;
      if (!probe) {
        if (const int32_t rc = run(); rc != 0) return rc;
      }
      return ignis::pdl::launch(early_copy_kernel, dim3(4), dim3(256), 0, stream, true,
                                static_cast<const uint4 *>(probe ? dev.conv.p : d_y.p), seen.as<uint4>(),
                                y_bytes / 16) == cudaSuccess
                 ? 0
                 : -1;
    };
    for (int graph = 0; graph < 2; ++graph) {
      const std::string how = graph == 0 ? " (eager)" : " (graph)";
      for (const bool probe : {true, false}) {
        cudaGraphExec_t exec = nullptr;
        if (graph == 1) {
          cudaGraph_t captured = nullptr;
          MOE_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
          const int32_t rc = sequence(probe);
          MOE_CUDA(cudaStreamEndCapture(stream, &captured));
          check(rc == 0, "GDN chain's ends" + how + ": the capture: " + fn::fn_last_error());
          MOE_CUDA(cudaGraphInstantiate(&exec, captured, 0));
          MOE_CUDA(cudaGraphDestroy(captured));
        }
        MOE_CUDA(cudaMemset(dev.conv.p, 0x3C, conv_bytes));  // what the lanes held before the producer
        MOE_CUDA(cudaMemset(dev.recurrent.p, 0x3C, rec_bytes));
        MOE_CUDA(cudaMemset(arena.base(), 0xFF, arena.capacity()));
        MOE_CUDA(cudaMemset(d_y.p, 0xFF, d_y.bytes));
        MOE_CUDA(cudaMemset(seen.p, 0, y_bytes));
        MOE_CUDA(cudaDeviceSynchronize());
        if (graph == 1) {
          MOE_CUDA(cudaGraphLaunch(exec, stream));
        } else {
          FN_RC(sequence(probe));
        }
        MOE_CUDA(cudaStreamSynchronize(stream));
        if (exec != nullptr) MOE_CUDA(cudaGraphExecDestroy(exec));
        if (probe) {
          const bool after = download<uint8_t>(seen.p, y_bytes) == std::vector<uint8_t>(conv0.begin(), conv0.begin() + y_bytes);
          std::printf("  a programmatic dependent right after the late producer%s read %s\n", how.c_str(),
                      after ? "after its writes: no early start seen, so the arm proves nothing here"
                            : "before its writes: the card starts it early, so the arm has power");
          continue;
        }
        check(download<uint8_t>(d_y.p, y_bytes) == y_ref,
              "GDN chain after a late producer" + how + ": the output is the synchronized call's, bit for bit");
        check(download<uint8_t>(dev.conv.p, conv_bytes) == conv_ref,
              "GDN chain after a late producer" + how + ": the conv taps are the synchronized call's, bit for bit");
        check(download<uint8_t>(dev.recurrent.p, rec_bytes) == rec_ref,
              "GDN chain after a late producer" + how + ": the recurrent states are the synchronized call's, bit for bit");
        check(download<uint8_t>(seen.p, y_bytes) == y_ref,
              "GDN chain before an early reader" + how + ": its programmatic dependent reads the finished output");
      }
    }
    upload(dev.conv, conv0);
    upload(dev.recurrent, rec0);
  }

  // GitHub #960: prompt chunks on FP8 activations with their producers' codes against the chunks that
  // quantize them themselves, on two states run through the same chunks (70 rows, then 9 on the
  // carried state): the output, the conv taps and the recurrent state bit for bit, the scratch peak no
  // higher. Arms: 0 the route before (Batch::producer_codes off), 1 the codes (x's given, the out
  // projection's by the gated norm), 2 the gated norm's alone (no x codes given).
  {
    int device = 0, major = 0;
    MOE_CUDA(cudaGetDevice(&device));
    MOE_CUDA(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    if (major < 12 || ignis_image_gemm_prepare() != 0) {
      (void)cudaGetLastError();
      std::printf("  GitHub #960: no W8A8 GEMM image on this card (compute capability %d): its FP8 chunks not run\n", major);
    } else {
      constexpr int kRows = 70;
      ninfer::DeviceArena fp8_arena(fn::fn_gdn_layer_scratch_bytes(g, kRows) + fn::fp8_activation_bytes(kRows, VW) + 4096);
      Device arms[3];
      for (Device &a : arms) {
        MOE_CUDA(cudaMemset(a.conv.p, 0, a.conv.bytes));
        MOE_CUDA(cudaMemset(a.recurrent.p, 0, a.recurrent.bytes));
      }
      DeviceBytes xc(static_cast<std::size_t>(kRows) * H), xs(static_cast<std::size_t>(kRows) * 4);
      DeviceBytes ys[3] = {DeviceBytes(d_y.bytes), DeviceBytes(d_y.bytes), DeviceBytes(d_y.bytes)};
      upload(d_slots, std::vector<int32_t>{5});
      int position = 0;
      for (int tokens : {kRows, 9}) {
        std::vector<uint16_t> x;
        for (int t = 0; t < tokens; ++t) {
          const std::vector<uint16_t> xt = token_input(9, position + t);
          x.insert(x.end(), xt.begin(), xt.end());
        }
        position += tokens;
        upload(d_x, x);
        MOE_CUDA(cudaDeviceSynchronize());
        check(ignis_image_quantize_tokens(d_x.p, static_cast<uint32_t>(tokens), H, xc.p, xs.as<float>(), stream) == 0,
              "GitHub #960: x's codes by the pass");
        fn::Fp8Activations x_codes;
        x_codes.codes = xc.as<uint8_t>();
        x_codes.scales = xs.as<float>();
        x_codes.cols = H;
        fn::Batch batch;
        batch.lanes = 1;
        batch.tokens = tokens;
        batch.slots = d_slots.as<int32_t>();
        batch.fp8_activations = true;
        std::size_t peak[3] = {};
        int kernels[3] = {};
        for (int arm = 0; arm < 3; ++arm) {
          batch.producer_codes = arm != 0;
          // The arm's launches, captured (not run): its passes counted.
          kernels[arm] = captured_kernels(stream, [&] {
            return fn::gdn::run(g, arms[arm].state(), wv, batch, d_x.p, ys[arm].p, fp8_arena, stream, 0,
                                arm == 1 ? &x_codes : nullptr);
          });
          MOE_CUDA(cudaMemset(fp8_arena.base(), 0xFF, fp8_arena.capacity()));
          MOE_CUDA(cudaMemset(ys[arm].p, 0xFF, ys[arm].bytes));
          MOE_CUDA(cudaDeviceSynchronize());
          fp8_arena.reset_peak();
          FN_RC(fn::gdn::run(g, arms[arm].state(), wv, batch, d_x.p, ys[arm].p, fp8_arena, stream, 0,
                             arm == 1 ? &x_codes : nullptr));
          MOE_CUDA(cudaStreamSynchronize(stream));
          peak[arm] = fp8_arena.peak_used();
        }
        const std::string at = "GitHub #960: an FP8 chunk of " + std::to_string(tokens) + " rows";
        const std::size_t y_bytes = static_cast<std::size_t>(tokens) * H * 2;
        const std::vector<uint8_t> y0 = download<uint8_t>(ys[0].p, y_bytes);
        check(y0 != std::vector<uint8_t>(y_bytes, 0xFF), at + ": the route before wrote y (the comparison has power)");
        for (int arm : {1, 2}) {
          const std::string what = arm == 1 ? " with its producers' codes" : " with the gated norm's codes alone";
          check(download<uint8_t>(ys[arm].p, y_bytes) == y0, at + what + ": the output is the route before's, bit for bit");
          check(download<uint8_t>(arms[arm].conv.p, arms[arm].conv.bytes) == download<uint8_t>(arms[0].conv.p, arms[0].conv.bytes) &&
                    download<uint8_t>(arms[arm].recurrent.p, arms[arm].recurrent.bytes) ==
                        download<uint8_t>(arms[0].recurrent.p, arms[0].recurrent.bytes),
                at + what + ": the conv taps and the recurrent state are the route before's, bit for bit");
          check(peak[arm] <= peak[0], at + what + ": the scratch peak " + std::to_string(peak[arm]) + " no higher than " +
                                          std::to_string(peak[0]));
          // The passes gone (the comparison's power): x's two (qkv's, z's) and the out projection's, or that one.
          check(kernels[0] > 0 && kernels[0] - kernels[arm] == (arm == 1 ? 3 : 1),
                at + what + ": " + std::to_string(arm == 1 ? 3 : 1) + " launches fewer (got " + std::to_string(kernels[0]) +
                    " and " + std::to_string(kernels[arm]) + ")");
        }
      }
    }
  }

  // Refusals by name.
  {
    fn::Batch bad;
    bad.lanes = 2;
    bad.tokens = 4;
    bad.slots = d_slots.as<int32_t>();
    check(fn::gdn::run(g, dev.state(), wv, bad, d_x.p, d_y.p, arena, stream) != 0 &&
              std::strstr(fn::fn_last_error(), "one lane of several") != nullptr,
          "two lanes of several tokens are refused by name");
    fn::GdnWeights short_w = wv;
    short_w.in_proj_z.rows = VW / 2;
    bad.lanes = 1;
    check(fn::gdn::run(g, dev.state(), short_w, bad, d_x.p, d_y.p, arena, stream) != 0 &&
              std::strstr(fn::fn_last_error(), "wrong shape") != nullptr,
          "a wrongly shaped weight is refused by name");
  }
  // The chain reads x in 16-byte vectors: an x off 16 bytes is refused by name, as gdn::run's own
  // route refuses it (the grouped GEMV's check).
  {
    upload(d_slots, std::vector<int32_t>{3});
    fn::Batch one;
    one.lanes = 1;
    one.tokens = 1;
    one.slots = d_slots.as<int32_t>();
    const void *off = static_cast<const char *>(d_x.p) + 2;
    check(fn::gdn::run(g, dev.state(), wv, one, off, d_y.p, arena, stream) != 0 &&
              std::strstr(fn::fn_last_error(), "16-byte aligned") != nullptr,
          "GDN chain: an x off 16 bytes is refused by name");
    MOE_CUDA(cudaStreamSynchronize(stream));
  }
  MOE_CUDA(cudaStreamDestroy(stream));

  if (g_failed != 0) {
    std::fprintf(stderr, "flash_next gdn test: %d check(s) FAILED\n", g_failed);
    return EXIT_FAILURE;
  }
  std::printf("flash_next gdn test: ok\n");
  return EXIT_SUCCESS;
}
