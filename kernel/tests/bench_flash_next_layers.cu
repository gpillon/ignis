// The Flash-Next program's GDN layer and QSA attention layer (kernel/src/flash_next/gdn.cu, qsa.cu)
// at one model's geometry: a tool, NOT a CTest. What a layer costs -- decode rounds of 1 and 3
// lanes as a captured graph of `kCalls` layer calls, one-lane prefill chunks eagerly -- and, on the
// attention, on both KV formats; with a digest of every output and state byte of a fixed sequence
// of calls, so that two builds' runs show whether a layer's bits moved. GitHub #874: also the
// decode round's QSA half (qsa_decode.h) at 4,096 and 65,536 tokens a lane, its sized FP8 GEMVs
// launched plainly and as programmatic dependents.
//   ignis_kernel_flash_next_layers_bench [flash-next|qwen4-35b-a3b] [replays]

#include "flash_next/gdn.h"
#include "flash_next/qsa.h"
#include "flash_next/qsa_decode.h"
#include "flash_next/side_branch.h"

#include "flash_next_s2_test_common.h"
#include "ignis_fp8_linear.h"

#include "core/arena.h"
#include "ninfer/ops/rope.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace s2_test;
namespace fn = ignis::flash_next;
namespace qsa = ignis::flash_next::qsa;
namespace sparse = ignis::flash_next::sparse;

namespace {

struct Model {
  const char *name;
  int32_t hidden, q_heads, value_heads;
};
constexpr Model kModels[] = {{"flash-next", 2560, 24, 48}, {"qwen4-35b-a3b", 2048, 16, 32}};

constexpr int kCalls = 12;   // layer calls in one captured decode graph
constexpr int kSlots = 3;
constexpr int kChunk = 1024;  // the prefill chunk
constexpr int kWidth = 2051;  // dense_threshold() = selection_width()
constexpr int kSparseRows = 256;
constexpr int D = 128;        // a GDN head
constexpr int HD = 256;       // an attention head
constexpr int KVH = 2;

fn::Geometry geometry(const Model &m) {
  fn::Geometry g;
  g.hidden = m.hidden;
  g.q_heads = m.q_heads;
  g.kv_heads = KVH;
  g.head_dim = HD;
  g.rotary_dim = 64;
  g.gdn_qk_heads = 16;
  g.gdn_value_heads = m.value_heads;
  g.gdn_head_dim = D;
  g.gdn_conv_kernel = 4;
  g.compress_ratio = 4;
  g.indexer_budget = 2048;
  g.rms_norm_eps = 1e-6F;
  return g;
}

struct Digest {
  uint64_t h = 1469598103934665603ULL;
  void add(const void *dev, std::size_t bytes) {
    const std::vector<uint8_t> v = download<uint8_t>(dev, bytes);
    for (uint8_t b : v) h = (h ^ b) * 1099511628211ULL;
  }
};

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// The median time of `launch()` (which must leave `stream` busy with its work), in microseconds.
template <class Launch>
double time_us(int replays, cudaStream_t stream, Launch launch) {
  std::vector<double> us;
  for (int i = 0; i < replays + 3; ++i) {
    MOE_CUDA(cudaStreamSynchronize(stream));
    const auto t0 = std::chrono::steady_clock::now();
    launch();
    MOE_CUDA(cudaStreamSynchronize(stream));
    if (i >= 3) us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
  }
  return median(us);
}

// `call` captured kCalls times, replayed: the median time of one call.
template <class Call>
double graph_us(int replays, cudaStream_t stream, Call call) {
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  MOE_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  for (int i = 0; i < kCalls; ++i) call();
  MOE_CUDA(cudaStreamEndCapture(stream, &graph));
  MOE_CUDA(cudaGraphInstantiate(&exec, graph, 0));
  const double us = time_us(replays, stream, [&] { MOE_CUDA(cudaGraphLaunch(exec, stream)); }) / kCalls;
  MOE_CUDA(cudaGraphExecDestroy(exec));
  MOE_CUDA(cudaGraphDestroy(graph));
  return us;
}

std::vector<uint16_t> inputs(uint32_t stream, int rows, int hidden) {
  return bf16_vector(stream, static_cast<std::size_t>(rows) * hidden, -1.0, 1.0);
}

void gdn_layer(const Model &m, int replays, cudaStream_t stream) {
  const fn::Geometry g = geometry(m);
  const int H = m.hidden, VH = m.value_heads, C = 2 * 16 * D + VH * D, VW = VH * D;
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
  fn::GdnWeights w;
  w.in_proj_qkv = linear(qkv);
  w.in_proj_z = linear(z);
  w.in_proj_a = linear(a);
  w.in_proj_b = linear(b);
  w.out_proj = linear(o);
  w.conv = conv->p;
  w.a_log = d_a_log->p;
  w.dt_bias = dt_bias->p;
  w.norm = norm->p;

  DeviceBytes taps(static_cast<std::size_t>(kSlots) * 3 * C * 2);
  DeviceBytes recurrent(static_cast<std::size_t>(kSlots) * VH * D * D * 4);
  MOE_CUDA(cudaMemset(taps.p, 0, taps.bytes));
  MOE_CUDA(cudaMemset(recurrent.p, 0, recurrent.bytes));
  fn::gdn::State state;
  state.conv = taps.p;
  state.recurrent = recurrent.as<float>();
  state.slots = kSlots;
  ninfer::DeviceArena arena(fn::fn_gdn_layer_scratch_bytes(g, kChunk));
  DeviceBytes x(static_cast<std::size_t>(kChunk) * H * 2), y(x.bytes), slots(8 * 4);
  upload(x, inputs(2001, kChunk, H));
  fn::Batch batch;
  batch.slots = slots.as<int32_t>();
  const auto call = [&] { FN_RC(fn::gdn::run(g, state, w, batch, x.p, y.p, arena, stream)); };
  Digest digest;
  const auto run = [&](const std::vector<int32_t> &lanes, int tokens) {
    upload(slots, lanes);
    MOE_CUDA(cudaDeviceSynchronize());
    batch.lanes = static_cast<int32_t>(lanes.size());
    batch.tokens = tokens;
    call();
    MOE_CUDA(cudaStreamSynchronize(stream));
    digest.add(y.p, lanes.size() * static_cast<std::size_t>(tokens) * H * 2);
  };
  run({2}, kChunk);
  run({0}, 70);
  run({1}, 5);
  for (int round = 0; round < 4; ++round) run({2, 0, 1}, 1);
  run({0}, 130);
  digest.add(taps.p, taps.bytes);
  digest.add(recurrent.p, recurrent.bytes);
  std::printf("  gdn              digest %016llx\n", static_cast<unsigned long long>(digest.h));

  upload(slots, std::vector<int32_t>{2, 0, 1});
  MOE_CUDA(cudaDeviceSynchronize());
  batch.lanes = 1;
  batch.tokens = kChunk;
  std::printf("  gdn              prefill %4d tokens  %9.2f us\n", kChunk, time_us(replays, stream, call));
  batch.tokens = 1;
  for (int lanes : {1, 3}) {
    batch.lanes = lanes;
    std::printf("  gdn              decode  %4d lane(s)  %9.2f us\n", lanes, graph_us(replays * 4, stream, call));
  }
}

// What a row at `position` attends to: every token while at most kWidth are visible, else the
// first 64, every third and the last 48, up to kWidth of them.
std::vector<int32_t> selection_at(int32_t position) {
  std::vector<int32_t> list;
  for (int32_t j = 0; j <= position; ++j) {
    if (position < kWidth || j < 64 || j % 3 == 0 || j > position - 48) list.push_back(j);
  }
  return list;
}

void qsa_layer(const Model &m, int32_t format, int replays, cudaStream_t stream) {
  const fn::Geometry g = geometry(m);
  const bool hq = format == IGNIS_KV_FORMAT_HQ_E8_2B;
  const char *name = hq ? "qsa hq-e8-2b" : "qsa bf16";
  const int H = m.hidden, OW = m.q_heads * HD;
  const double x_rms = 1.0 / std::sqrt(3.0);
  Proj q, k, v, o;
  make_proj(q, 201, 2 * OW, H, x_rms, 1.0);
  make_proj(k, 203, KVH * HD, H, x_rms, 1.0);
  make_proj(v, 205, KVH * HD, H, x_rms, 1.0);
  make_proj(o, 207, H, OW, 0.3, 1.0);
  const auto q_norm = device_copy(bf16_vector(209, HD, -0.25, 0.25));
  const auto k_norm = device_copy(bf16_vector(211, HD, -0.25, 0.25));
  fn::QsaWeights w;
  w.q_proj = linear(q);
  w.k_proj = linear(k);
  w.v_proj = linear(v);
  w.o_proj = linear(o);
  w.q_norm = q_norm->p;
  w.k_norm = k_norm->p;

  constexpr int kLogicalPages = 48;  // 3,072 tokens a lane
  constexpr int kPages = kSlots * kLogicalPages;
  std::vector<int32_t> tables(kPages);
  for (int i = 0; i < kPages; ++i) tables[i] = (i * 37 + 5) % kPages;
  DeviceBytes d_tables(tables.size() * 4);
  upload(d_tables, tables);
  const std::size_t rows = static_cast<std::size_t>(kPages) * KVH * 64;
  DeviceBytes pk(rows * (hq ? 64 : HD * 2)), pv(pk.bytes), pkm(rows * 8), pvm(rows * 8);
  DeviceBytes rk(static_cast<std::size_t>(kSlots) * 544 * KVH * HD * 2), rv(rk.bytes), ring(kSlots * 16 * 4);
  for (DeviceBytes *p : {&pk, &pv, &pkm, &pvm, &rk, &rv, &ring}) MOE_CUDA(cudaMemset(p->p, 0, p->bytes));
  qsa::Kv kv;
  kv.kv_format = format;
  kv.block_tables = d_tables.as<int32_t>();
  kv.logical_pages = kLogicalPages;
  kv.slots = kSlots;
  kv.k = pk.p;
  kv.v = pv.p;
  if (hq) {
    kv.k_meta = pkm.p;
    kv.v_meta = pvm.p;
    kv.residual_k = rk.as<__nv_bfloat16>();
    kv.residual_v = rv.as<__nv_bfloat16>();
    kv.ring = ring.as<uint32_t>();
  }
  const fn::indexer::Rope rope = fn::indexer::rope_from(ninfer::ops::rope_linear_frequencies(1e7F, 64));
  ninfer::DeviceArena arena(fn::fn_qsa_attention_scratch_bytes(g, kChunk + 8, qsa::kMaxDecodeLanes) +
                            2 * sparse::visible_hq_bytes(g, kLogicalPages * 64) + 4096);
  DeviceBytes x(static_cast<std::size_t>(kChunk + 8) * H * 2), y(x.bytes), slots(8 * 4), positions(8 * 4);
  DeviceBytes sel_tokens(static_cast<std::size_t>(kSparseRows) * kWidth * 4), sel_counts(kSparseRows * 4);
  upload(x, inputs(3001, kChunk + 8, H));
  fn::Batch batch;
  batch.slots = slots.as<int32_t>();
  batch.positions = positions.as<int32_t>();
  fn::Selection selection;
  selection.tokens = sel_tokens.as<int32_t>();
  selection.counts = sel_counts.as<int32_t>();
  const auto call = [&] { FN_RC(qsa::run(g, kv, rope, w, batch, x.p, selection, y.p, arena, stream)); };
  Digest digest;
  const auto run = [&](const std::vector<int32_t> &lanes, const std::vector<int32_t> &at, int tokens, bool dense) {
    upload(slots, lanes);
    upload(positions, at);
    batch.lanes = static_cast<int32_t>(lanes.size());
    batch.tokens = tokens;
    batch.max_visible = 0;
    for (int32_t p : at) batch.max_visible = std::max(batch.max_visible, p + tokens);
    selection.dense = dense;
    const int n = batch.rows();
    if (!dense) {
      std::vector<int32_t> tok(static_cast<std::size_t>(n) * kWidth, -1), counts(n);
      for (int r = 0; r < n; ++r) {
        const std::vector<int32_t> list = selection_at(at[r / tokens] + r % tokens);
        counts[r] = static_cast<int32_t>(list.size());
        std::copy(list.begin(), list.end(), tok.begin() + static_cast<std::size_t>(r) * kWidth);
      }
      upload(sel_tokens, tok);
      upload(sel_counts, counts);
    }
    MOE_CUDA(cudaDeviceSynchronize());
    call();
    MOE_CUDA(cudaStreamSynchronize(stream));
    digest.add(y.p, static_cast<std::size_t>(n) * H * 2);
  };
  // Every lane's history, dense, then sparse; then decode rounds at three frontiers.
  run({1}, {0}, kChunk, true);
  run({1}, {kChunk}, kChunk, true);
  run({0}, {0}, 700, true);
  run({2}, {0}, 40, true);
  run({1}, {2 * kChunk}, kSparseRows, false);
  run({1, 0, 2}, {2 * kChunk + kSparseRows, 700, 40}, 1, false);
  run({2, 1, 0}, {41, 2 * kChunk + kSparseRows + 1, 701}, 1, false);
  for (const DeviceBytes *p : {&pk, &pv, &pkm, &pvm, &rk, &rv, &ring}) digest.add(p->p, p->bytes);
  std::printf("  %-16s digest %016llx\n", name, static_cast<unsigned long long>(digest.h));

  run({1}, {kChunk}, kChunk, true);
  std::printf("  %-16s prefill %4d tokens, dense   %9.2f us\n", name, kChunk, time_us(replays, stream, call));
  run({1}, {2 * kChunk}, kSparseRows, false);
  std::printf("  %-16s prefill %4d tokens, sparse  %9.2f us\n", name, kSparseRows, time_us(replays, stream, call));
  run({1}, {2 * kChunk + kSparseRows}, 1, false);
  std::printf("  %-16s decode  %4d lane(s)          %9.2f us\n", name, 1, graph_us(replays * 4, stream, call));
  run({1, 0, 2}, {2 * kChunk + kSparseRows, 2 * kChunk, 2 * kChunk - 1}, 1, false);
  std::printf("  %-16s decode  %4d lane(s)          %9.2f us\n", name, 3, graph_us(replays * 4, stream, call));
}


// GitHub #874: the decode round's QSA half (qsa_decode.h: the indexer then the attention, a side
// branch beside the layer's stream) at `context` tokens a lane on hq-e8-2b K/V, its pages and
// indexer keys zero (what it reads is not the point here, its time is); its indexer 4 heads of 128
// and the key, as the models' are. At 1 and 3 lanes, the sized FP8 GEMVs launched plainly and as
// programmatic dependents, the two forms alternated `kHalfPasses` times; the median of each form's
// passes.
constexpr int kHalfPasses = 5;

void qsa_half(const Model &m, int replays, cudaStream_t stream, int32_t context) {
  fn::Geometry g = geometry(m);
  g.indexer_heads = 4;
  g.indexer_head_dim = fn::indexer::kHeadDim;
  g.indexer_kv_heads = 1;
  const int H = m.hidden, OW = m.q_heads * HD;
  const double x_rms = 1.0 / std::sqrt(3.0);
  Proj q, k, v, o, ix;
  make_proj(q, 201, 2 * OW, H, x_rms, 1.0);
  make_proj(k, 203, KVH * HD, H, x_rms, 1.0);
  make_proj(v, 205, KVH * HD, H, x_rms, 1.0);
  make_proj(o, 207, H, OW, 0.3, 1.0);
  make_proj(ix, 213, 5 * fn::indexer::kHeadDim, H, x_rms, 1.0);
  const auto q_norm = device_copy(bf16_vector(209, HD, -0.25, 0.25));
  const auto k_norm = device_copy(bf16_vector(211, HD, -0.25, 0.25));
  const auto ix_q_norm = device_copy(bf16_vector(215, fn::indexer::kHeadDim, -0.25, 0.25));
  const auto ix_k_norm = device_copy(bf16_vector(217, fn::indexer::kHeadDim, -0.25, 0.25));
  fn::QsaWeights w;
  w.q_proj = linear(q);
  w.k_proj = linear(k);
  w.v_proj = linear(v);
  w.o_proj = linear(o);
  w.q_norm = q_norm->p;
  w.k_norm = k_norm->p;
  w.indexer.qk_proj = linear(ix);
  w.indexer.q_norm = ix_q_norm->p;
  w.indexer.k_norm = ix_k_norm->p;

  const int logical_pages = (context + 63) / 64 + 1;
  const int pages = kSlots * logical_pages;
  std::vector<int32_t> tables(static_cast<std::size_t>(pages));
  for (int i = 0; i < pages; ++i) tables[static_cast<std::size_t>(i)] = (i * 37 + 5) % pages;
  DeviceBytes d_tables(tables.size() * 4);
  upload(d_tables, tables);
  const std::size_t kv_rows = static_cast<std::size_t>(pages) * KVH * 64;
  DeviceBytes pk(kv_rows * 64), pv(pk.bytes), pkm(kv_rows * 8), pvm(kv_rows * 8);
  DeviceBytes rk(static_cast<std::size_t>(kSlots) * 544 * KVH * HD * 2), rv(rk.bytes), ring(kSlots * 16 * 4);
  DeviceBytes block_keys(static_cast<std::size_t>(pages) * fn::indexer::kBlocksPerPage * fn::indexer::kHeadDim * 2);
  DeviceBytes tail_keys(static_cast<std::size_t>(kSlots) * (fn::indexer::kCompress - 1) * fn::indexer::kHeadDim * 2);
  for (DeviceBytes *p : {&pk, &pv, &pkm, &pvm, &rk, &rv, &ring, &block_keys, &tail_keys}) {
    MOE_CUDA(cudaMemset(p->p, 0, p->bytes));
  }
  qsa::Kv kv;
  kv.kv_format = IGNIS_KV_FORMAT_HQ_E8_2B;
  kv.block_tables = d_tables.as<int32_t>();
  kv.logical_pages = logical_pages;
  kv.slots = kSlots;
  kv.k = pk.p;
  kv.v = pv.p;
  kv.k_meta = pkm.p;
  kv.v_meta = pvm.p;
  kv.residual_k = rk.as<__nv_bfloat16>();
  kv.residual_v = rv.as<__nv_bfloat16>();
  kv.ring = ring.as<uint32_t>();
  fn::indexer::Paged paged;
  paged.block_tables = kv.block_tables;
  paged.logical_pages = logical_pages;
  paged.block_keys = block_keys.as<__nv_bfloat16>();
  paged.tail_keys = tail_keys.as<__nv_bfloat16>();
  const fn::indexer::Rope rope = fn::indexer::rope_from(ninfer::ops::rope_linear_frequencies(1e7F, 64));
  ninfer::DeviceArena arena(fn::fn_qsa_attention_scratch_bytes(g, qsa::kMaxDecodeLanes, qsa::kMaxDecodeLanes) +
                            (1u << 20));
  DeviceBytes x(static_cast<std::size_t>(qsa::kMaxDecodeLanes) * H * 2), y(x.bytes), slots(8 * 4), positions(8 * 4);
  DeviceBytes sel_tokens(static_cast<std::size_t>(qsa::kMaxDecodeLanes) * kWidth * 4), sel_counts(8 * 4);
  upload(x, inputs(3001, qsa::kMaxDecodeLanes, H));
  fn::Batch batch;
  batch.slots = slots.as<int32_t>();
  batch.positions = positions.as<int32_t>();
  batch.tokens = 1;
  fn::Selection selection;
  selection.tokens = sel_tokens.as<int32_t>();
  selection.counts = sel_counts.as<int32_t>();
  fn::SideBranch side;
  std::string error;
  if (!side.create(&error)) {
    std::fprintf(stderr, "FATAL: %s\n", error.c_str());
    std::exit(EXIT_FAILURE);
  }
  for (int lanes : {1, 3}) {
    const std::vector<int32_t> lane_slots = lanes == 1 ? std::vector<int32_t>{1} : std::vector<int32_t>{1, 0, 2};
    const std::vector<int32_t> at = lanes == 1 ? std::vector<int32_t>{context - 1}
                                               : std::vector<int32_t>{context - 1, context - 38, context - 102};
    upload(slots, lane_slots);
    upload(positions, at);
    MOE_CUDA(cudaDeviceSynchronize());
    batch.lanes = lanes;
    batch.max_visible = context;
    std::vector<double> us[2];
    for (int pass = 0; pass < kHalfPasses; ++pass) {
      for (const int dependent : {0, 1}) {
        ignis_fp8_linear_set_dependent(dependent);
        us[dependent].push_back(graph_us(replays, stream, [&] {
          FN_RC(qsa::run_decode(g, kv, paged, rope, w, batch, x.p, selection, y.p, arena, stream, side));
        }));
      }
    }
    for (const int dependent : {0, 1}) {
      std::printf("  qsa half %7d tokens, %d lane(s), GEMVs %s  %9.2f us\n", context, lanes,
                  dependent != 0 ? "dependent" : "plain    ", median(us[dependent]));
    }
  }
  ignis_fp8_linear_set_dependent(1);
  side.destroy();
}
}  // namespace

int main(int argc, char **argv) {
  const std::string name = argc > 1 ? argv[1] : "flash-next";
  const int replays = argc > 2 ? std::atoi(argv[2]) : 50;
  const Model *model = nullptr;
  for (const Model &m : kModels) model = name == m.name ? &m : model;
  if (model == nullptr || replays <= 0) {
    std::fprintf(stderr, "usage: %s [flash-next|qwen4-35b-a3b] [replays]\n", argv[0]);
    return 1;
  }
  MOE_CUDA(cudaSetDevice(0));
  if (ignis_fp8_linear_prepare() != 0) {
    std::fprintf(stderr, "FATAL: ignis_fp8_linear_prepare: %s\n", ignis_fp8_linear_last_error());
    return 1;
  }
  cudaStream_t stream;
  MOE_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  std::printf("%s: hidden %d, %d query heads, %d GDN value heads; medians of %d replays\n", model->name, model->hidden,
              model->q_heads, model->value_heads, replays);
  gdn_layer(*model, replays, stream);
  qsa_layer(*model, IGNIS_KV_FORMAT_BF16, replays, stream);
  qsa_layer(*model, IGNIS_KV_FORMAT_HQ_E8_2B, replays, stream);
  for (const int32_t context : {4096, 65536}) qsa_half(*model, replays * 4, stream, context);
  MOE_CUDA(cudaStreamDestroy(stream));
  return 0;
}
