// PROTOTYPE, throwaway: one Qwen4-35B-A3B GDN layer at 7 and 8 lanes: a decode call (one row a lane),
// and a verify call of two columns (14 and 16 rows) on today's route (launches of 8 rows) and on the
// decode chain's verify form with every row in one launch. kLayers distinct layers (weights, states,
// records) in one captured graph, so that the weights stream from memory. Outputs and records of the
// two verify forms compared bit for bit first.
//   ignis_kernel_proto_wide_gdn_bench [replays]
#include "flash_next/gdn.h"
#include "flash_next/gdn_decode.h"
#include "flash_next/verify.h"

#include "flash_next_s2_test_common.h"
#include "ignis_fp8_linear.h"

#include "core/arena.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <vector>

using namespace s2_test;
namespace fn = ignis::flash_next;

namespace {

constexpr int H = 2048, VH = 32, D = 128, C = 2 * 16 * D + VH * D, VW = VH * D;
constexpr int kLayers = 12, kSlots = 8;

fn::Geometry geometry() {
  fn::Geometry g;
  g.hidden = H;
  g.q_heads = 16;
  g.gdn_qk_heads = 16;
  g.gdn_value_heads = VH;
  g.gdn_head_dim = D;
  g.gdn_conv_kernel = 4;
  g.rms_norm_eps = 1e-6F;
  g.vocab = 248320;
  g.streams = 4;
  g.indexer_kv_heads = 1;
  g.indexer_head_dim = 128;
  g.compress_ratio = 4;
  g.ngram_size = 3;
  g.ngram_conv_kernel = 4;
  return g;
}

double graph_us(int replays, cudaStream_t stream, const std::function<void(int)> &call) {
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  MOE_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  for (int l = 0; l < kLayers; ++l) call(l);
  MOE_CUDA(cudaStreamEndCapture(stream, &graph));
  MOE_CUDA(cudaGraphInstantiate(&exec, graph, 0));
  cudaEvent_t a, b;
  MOE_CUDA(cudaEventCreate(&a));
  MOE_CUDA(cudaEventCreate(&b));
  std::vector<double> us;
  for (int i = 0; i < replays + 5; ++i) {
    MOE_CUDA(cudaEventRecord(a, stream));
    MOE_CUDA(cudaGraphLaunch(exec, stream));
    MOE_CUDA(cudaEventRecord(b, stream));
    MOE_CUDA(cudaEventSynchronize(b));
    float ms = 0;
    MOE_CUDA(cudaEventElapsedTime(&ms, a, b));
    if (i >= 5) us.push_back(ms * 1e3 / kLayers);
  }
  MOE_CUDA(cudaEventDestroy(a));
  MOE_CUDA(cudaEventDestroy(b));
  MOE_CUDA(cudaGraphExecDestroy(exec));
  MOE_CUDA(cudaGraphDestroy(graph));
  std::sort(us.begin(), us.end());
  return us[us.size() / 2];
}

}  // namespace

int main(int argc, char **argv) {
  const int replays = argc > 1 ? std::atoi(argv[1]) : 200;
  MOE_CUDA(cudaSetDevice(0));
  if (ignis_fp8_linear_prepare() != 0) return 1;
  cudaStream_t stream;
  MOE_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  const fn::Geometry g = geometry();
  const double x_rms = 1.0 / std::sqrt(3.0);
  Proj qkv, z, a, b, o;
  make_proj(qkv, 101, C, H, x_rms, 1.0);
  make_proj(z, 103, VW, H, x_rms, 1.0);
  make_proj(a, 105, VH, H, x_rms, 0.5);
  make_proj(b, 107, VH, H, x_rms, 1.0);
  make_proj(o, 109, H, VW, 0.5, 1.0);
  std::vector<uint16_t> a_log(VH);
  for (int h = 0; h < VH; ++h) a_log[h] = f32_to_bf16(std::log(1.0F + 7.5F * (hash_uniform(113, h, 1.0F) + 1.0F)));
  const auto conv = device_copy(bf16_vector(111, static_cast<std::size_t>(C) * 4, -0.5, 0.5));
  const auto d_a_log = device_copy(a_log);
  const auto dt_bias = device_copy(bf16_vector(115, VH, -5.0, -2.0));
  const auto norm = device_copy(bf16_vector(117, D, 0.5, 1.5));

  std::vector<std::unique_ptr<DeviceBytes>> held;
  const auto copy_of = [&](const Proj &p) {
    held.push_back(std::make_unique<DeviceBytes>(p.dev->bytes));
    MOE_CUDA(cudaMemcpy(held.back()->p, p.dev->p, p.dev->bytes, cudaMemcpyDeviceToDevice));
    fn::Linear l = linear(p);
    l.data = held.back()->p;
    return l;
  };
  std::vector<fn::GdnWeights> w(kLayers);
  std::vector<fn::gdn::State> state(kLayers);
  for (int l = 0; l < kLayers; ++l) {
    w[l].in_proj_qkv = copy_of(qkv);
    w[l].in_proj_z = copy_of(z);
    w[l].in_proj_a = copy_of(a);
    w[l].in_proj_b = copy_of(b);
    w[l].out_proj = copy_of(o);
    w[l].conv = conv->p;
    w[l].a_log = d_a_log->p;
    w[l].dt_bias = dt_bias->p;
    w[l].norm = norm->p;
    for (int part = 0; part < 2; ++part) {
      held.push_back(std::make_unique<DeviceBytes>(part == 0 ? static_cast<std::size_t>(kSlots) * 3 * C * 2
                                                             : static_cast<std::size_t>(kSlots) * VH * D * D * 4));
      MOE_CUDA(cudaMemset(held.back()->p, 0, held.back()->bytes));
      if (part == 0) state[l].conv = held.back()->p;
      else state[l].recurrent = held.back()->as<float>();
    }
    state[l].slots = kSlots;
  }
  ninfer::DeviceArena arena(fn::fn_gdn_layer_scratch_bytes(g, 64));
  DeviceBytes x(static_cast<std::size_t>(64) * H * 2), y(x.bytes), slots(8 * 4);
  upload(x, bf16_vector(2001, static_cast<std::size_t>(64) * H, -1.0, 1.0));
  std::string error;
  auto records = fn::verify::create(g, IGNIS_KV_FORMAT_BF16, 8, 3, 16, 1, kLayers, false, &error);
  if (records == nullptr) {
    std::fprintf(stderr, "verify::create: %s\n", error.c_str());
    return 1;
  }
  std::printf("records of %d rows\n", records->records.rows);
  fn::Batch batch;
  batch.slots = slots.as<int32_t>();
  // Each slot's history: five tokens, on every layer.
  batch.lanes = 1;
  batch.tokens = 5;
  for (int s = 0; s < kSlots; ++s) {
    upload(slots, std::vector<int32_t>{s});
    MOE_CUDA(cudaDeviceSynchronize());
    for (int l = 0; l < kLayers; ++l) {
      FN_RC(fn::gdn::run(g, state[l], w[l], batch, static_cast<uint16_t *>(x.p) + s * H, y.p, arena, stream));
    }
    MOE_CUDA(cudaStreamSynchronize(stream));
  }
  upload(slots, std::vector<int32_t>{3, 0, 6, 1, 7, 2, 5, 4});
  const std::vector<int32_t> extents[] = {{2, 2, 2, 2, 2, 2, 2, 2}, {2, 1, 2, 2, 1, 1, 2, 2}};
  MOE_CUDA(cudaDeviceSynchronize());

  int warps = 32;
  const auto decode = [&](int l) {
    FN_RC(fn::gdn::run_decode(g, state[l], w[l], batch, x.p, y.p, arena, stream, fn::gdn::DecodeRoute{true, true, 32}));
  };
  const auto route = [&](int l) { FN_RC(fn::gdn::run_route(g, state[l], w[l], batch, x.p, y.p, arena, stream, l)); };
  const auto wide = [&](int l) {
    FN_RC(fn::gdn::run_verify(g, state[l], w[l], batch, x.p, y.p, arena, stream, l, fn::gdn::DecodeRoute{true, true, warps}));
  };
  batch.tokens = 2;
  batch.verify = &records->records;
  bool same = true;
  for (int lanes : {7, 8}) {
    batch.lanes = lanes;
    for (const auto &valid : extents) {
      MOE_CUDA(cudaMemcpy(records->valid_columns->p, valid.data(), valid.size() * 4, cudaMemcpyHostToDevice));
      std::vector<uint16_t> out[4];
      std::vector<uint8_t> rec[4];
      for (int form = 0; form < 4; ++form) {
        warps = form == 1 ? 32 : form == 2 ? 16 : 8;
        MOE_CUDA(cudaMemset(records->gdn_records->p, 0xA5, records->sizes.gdn_records));
        MOE_CUDA(cudaMemset(arena.base(), 0xFF, arena.capacity()));
        MOE_CUDA(cudaMemset(y.p, 0xFF, y.bytes));
        MOE_CUDA(cudaDeviceSynchronize());
        if (form == 0) route(0);
        else wide(0);
        MOE_CUDA(cudaStreamSynchronize(stream));
        out[form] = download<uint16_t>(y.p, static_cast<std::size_t>(lanes) * 2 * H);
        rec[form] = download<uint8_t>(records->gdn_records->p, records->sizes.gdn_records);
      }
      const bool finite = std::all_of(out[0].begin(), out[0].end(), [](uint16_t v) { return (v & 0x7F80U) != 0x7F80U; });
      for (int form = 1; form < 4; ++form) {
        const bool ok = finite && out[form] == out[0] && rec[form] == rec[0];
        same = same && ok;
        std::printf("%d rows, form %d: output %s, records %s\n", lanes * 2, form, out[form] == out[0] ? "same" : "DIFFER",
                    rec[form] == rec[0] ? "same" : "DIFFER");
      }
      if (!finite) std::printf("output not finite\n");
    }
  }
  const std::vector<int32_t> all(8, 2);
  MOE_CUDA(cudaMemcpy(records->valid_columns->p, all.data(), 32, cudaMemcpyHostToDevice));
  MOE_CUDA(cudaDeviceSynchronize());
  for (int pass = 0; pass < 3; ++pass) {
    for (int lanes : {7, 8}) {
      batch.lanes = lanes;
      batch.tokens = 1;
      batch.verify = nullptr;
      const double plain = graph_us(replays, stream, decode);
      batch.tokens = 2;
      batch.verify = &records->records;
      const double today = graph_us(replays, stream, route);
      std::printf("%d lanes: decode %7.2f us | %d rows today %7.2f (%.2fx)", lanes, plain, lanes * 2, today, today / plain);
      for (int n : {32, 16, 8}) {
        warps = n;
        const double us = graph_us(replays, stream, wide);
        std::printf(" | wide, %2d warps %7.2f (%.2fx)", n, us, us / plain);
      }
      std::printf("\n");
    }
  }
  return same ? 0 : 1;
}
