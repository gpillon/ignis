// The QSA indexer's prompt stage at Qwen4-35B-A3B's indexer geometry, which is Flash-Next's (4 query
// heads of 128, one key head, compress 4, budget 2048): a tool, NOT a CTest (GitHub #931). One
// attention layer's indexer over a cold read of N tokens in chunks of W, as the program runs it: per
// chunk append_keys, then per wave of the card's wave rows (launch_plan.h) the queries, the score and the selection; both
// score routes (the CUDA cores', Batch::indexer_mma off, and the tensor cores') on the same state.
// Per chunk each part is captured in a graph and replayed, the median of R replays: the queries
// alone, the score alone (each route), the whole wave loop (each route); the append once. The sums
// over the read are one layer's; the table also gives them times the attention layers (10), and
// the score's work (sum over the rows of the blocks they score, times 4 heads x 128 x 2 FLOP).
// The first tensor-core score launches inside a capture, as a prompt chunk's graph launches it.
// With `profile`, only the keys of a 65,536-token read are appended and its last chunk's last wave
// is scored once on the tensor cores, eagerly: the one launch a profiler capture takes.
//   ignis_kernel_flash_next_indexer_prompt_bench [replays] [profile]

#include "flash_next/indexer.h"
#include "launch_plan.h"

#include "moe_fixture.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace moe_test;
namespace fn = ignis::flash_next;
namespace ix = ignis::flash_next::indexer;

namespace {

constexpr int kHd = 128, kHeads = 4, kQk = (kHeads + 1) * kHd;
constexpr int kAttentionLayers = 10;
constexpr int32_t kMaxTokens = 262144;
constexpr int kWidth = 2051;

#define IX_OK(expr)                                                                                \
  do {                                                                                             \
    const ix::Status st_ = (expr);                                                                 \
    if (st_ != nullptr) {                                                                          \
      std::fprintf(stderr, "FATAL: %s: %s\n", #expr, st_);                                         \
      std::exit(EXIT_FAILURE);                                                                     \
    }                                                                                              \
  } while (0)

// The card's indexer wave (launch_plan.h, GitHub #955).
int32_t wave_rows() {
  ignis::launch_plan::DeviceRecord card;
  IX_OK(ignis::launch_plan::current_device_record(&card));
  return ignis::launch_plan::indexer_wave_rows(card);
}

struct Bench {
  fn::Geometry g;
  ix::Rope rope;
  ix::Paged paged;
  DeviceBytes table, keys, tail, qk, q, scores, tokens, counts, q_norm, k_norm, slot, position;
  cudaStream_t stream = nullptr;
  cudaEvent_t t0 = nullptr, t1 = nullptr;
  int replays = 5;
};

// The median replay of what `launch` queues, captured once, in ms.
template <class Launch> double timed_graph(Bench &b, Launch launch) {
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  MOE_CUDA(cudaStreamBeginCapture(b.stream, cudaStreamCaptureModeThreadLocal));
  launch();
  MOE_CUDA(cudaStreamEndCapture(b.stream, &graph));
  MOE_CUDA(cudaGraphInstantiate(&exec, graph, 0));
  std::vector<float> times;
  for (int r = 0; r < b.replays + 1; ++r) {
    MOE_CUDA(cudaEventRecord(b.t0, b.stream));
    MOE_CUDA(cudaGraphLaunch(exec, b.stream));
    MOE_CUDA(cudaEventRecord(b.t1, b.stream));
    MOE_CUDA(cudaEventSynchronize(b.t1));
    float ms = 0.0F;
    MOE_CUDA(cudaEventElapsedTime(&ms, b.t0, b.t1));
    if (r > 0) times.push_back(ms);  // the first replay warms the instruction cache
  }
  MOE_CUDA(cudaGraphExecDestroy(exec));
  MOE_CUDA(cudaGraphDestroy(graph));
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

struct Read {
  double append = 0, queries = 0, score[2] = {0, 0}, all[2] = {0, 0};
  double work = 0;  // the score's FLOP
};

// One layer's indexer over a cold read of `n` tokens in chunks of `w`.
Read cold_read(Bench &b, int32_t n, int32_t w) {
  Read out;
  MOE_CUDA(cudaMemsetAsync(b.keys.p, 0, b.keys.bytes, b.stream));
  MOE_CUDA(cudaMemsetAsync(b.tail.p, 0, b.tail.bytes, b.stream));
  for (int32_t p = 0; p < n; p += w) {
    const int32_t tokens = std::min(w, n - p);
    upload(b.position, std::vector<int32_t>{p});
    fn::Batch batch;
    batch.lanes = 1;
    batch.tokens = tokens;
    batch.slots = b.slot.as<int32_t>();
    batch.positions = b.position.as<int32_t>();
    batch.max_visible = p + tokens;
    MOE_CUDA(cudaEventRecord(b.t0, b.stream));
    IX_OK(ix::append_keys(b.g, b.paged, b.rope, b.k_norm.p, batch, b.qk.p, b.stream));
    MOE_CUDA(cudaEventRecord(b.t1, b.stream));
    MOE_CUDA(cudaEventSynchronize(b.t1));
    float ms = 0.0F;
    MOE_CUDA(cudaEventElapsedTime(&ms, b.t0, b.t1));
    out.append += ms;
    if (batch.max_visible <= b.g.dense_threshold()) continue;  // a dense call scores nothing
    const int32_t max_blocks = batch.max_visible / 4;
    for (int32_t t = 0; t < tokens; ++t) out.work += static_cast<double>((p + t + 1) / 4) * kHeads * kHd * 2;
    auto *q = b.q.as<__nv_bfloat16>();
    auto *scores = b.scores.as<float>();
    const int32_t wave = wave_rows();
    const auto waves = [&](bool queries, int score_route, bool select) {
      fn::Batch c = batch;
      c.indexer_mma = score_route == 1;
      for (int32_t t0 = 0; t0 < tokens; t0 += wave) {
        const int32_t rows = std::min(wave, tokens - t0);
        __nv_bfloat16 *wave_q = q + static_cast<std::size_t>(t0) * kHeads * kHd;
        if (queries) IX_OK(ix::prepare_queries(b.g, b.rope, b.q_norm.p, c, t0, rows, b.qk.p, wave_q, b.stream));
        if (score_route >= 0) {
          IX_OK(ix::score(b.g, b.paged, c, t0, rows, wave_q, max_blocks, scores, max_blocks, b.stream));
        }
        if (select) {
          IX_OK(ix::select_blocks(b.g, c, t0, rows, scores, max_blocks, b.tokens.as<int32_t>(), b.counts.as<int32_t>(),
                                  b.stream));
        }
      }
    };
    out.queries += timed_graph(b, [&] { waves(true, -1, false); });
    for (int route = 0; route < 2; ++route) {
      out.score[route] += timed_graph(b, [&] { waves(false, route, false); });
      out.all[route] += timed_graph(b, [&] { waves(true, route, true); });
    }
  }
  return out;
}

// The `profile` mode: one tensor-core score of the last wave of a 65,536-token read's last chunk.
void profile_one(Bench &b) {
  constexpr int32_t n = 65536, w = 2048;
  for (int32_t p = 0; p < n; p += w) {
    upload(b.position, std::vector<int32_t>{p});
    fn::Batch batch;
    batch.lanes = 1;
    batch.tokens = w;
    batch.slots = b.slot.as<int32_t>();
    batch.positions = b.position.as<int32_t>();
    batch.max_visible = p + w;
    IX_OK(ix::append_keys(b.g, b.paged, b.rope, b.k_norm.p, batch, b.qk.p, b.stream));
    if (p + w < n) continue;
    batch.indexer_mma = true;
    const int32_t wave = wave_rows();
    const int32_t t0 = w - wave;
    auto *q = b.q.as<__nv_bfloat16>();
    IX_OK(ix::prepare_queries(b.g, b.rope, b.q_norm.p, batch, t0, wave, b.qk.p, q, b.stream));
    IX_OK(ix::score(b.g, b.paged, batch, t0, wave, q, n / 4, b.scores.as<float>(), n / 4, b.stream));
  }
  MOE_CUDA(cudaStreamSynchronize(b.stream));
  std::printf("profile: one tensor-core score of 256 rows at positions 65,280..65,535\n");
}

}  // namespace

int main(int argc, char **argv) {
  Bench b;
  b.replays = argc > 1 ? std::max(1, std::atoi(argv[1])) : 5;
  b.g.hidden = 2048;
  b.g.head_dim = 256;
  b.g.rotary_dim = 64;
  b.g.indexer_heads = kHeads;
  b.g.indexer_head_dim = kHd;
  b.g.indexer_kv_heads = 1;
  b.g.compress_ratio = 4;
  b.g.indexer_budget = 2048;
  b.g.rms_norm_eps = 1e-6F;
  b.rope = ix::rope_from(ninfer::ops::rope_linear_frequencies(1e7F, 64));
  constexpr int32_t kWideChunk = 8192;
  const int logical = kMaxTokens / 64;
  std::vector<int32_t> table(logical);
  for (int i = 0; i < logical; ++i) table[i] = static_cast<int32_t>((static_cast<int64_t>(i) * 7919) % logical);
  std::vector<uint16_t> qk(static_cast<std::size_t>(kWideChunk) * kQk);
  for (std::size_t i = 0; i < qk.size(); ++i) qk[i] = f32_to_bf16(hash_uniform(0x931C, i, 1.0F));
  b.table = DeviceBytes(table.size() * 4);
  b.keys = DeviceBytes(static_cast<std::size_t>(logical) * ix::kBlocksPerPage * kHd * 2);
  b.tail = DeviceBytes(3 * kHd * 2);
  b.qk = DeviceBytes(qk.size() * 2);
  b.q = DeviceBytes(static_cast<std::size_t>(kWideChunk) * kHeads * kHd * 2);
  b.scores = DeviceBytes(static_cast<std::size_t>(wave_rows()) * (kMaxTokens / 4) * 4);
  b.tokens = DeviceBytes(static_cast<std::size_t>(kWideChunk) * kWidth * 4);
  b.counts = DeviceBytes(kWideChunk * 4);
  b.q_norm = DeviceBytes(kHd * 2);
  b.k_norm = DeviceBytes(kHd * 2);
  b.slot = DeviceBytes(4);
  b.position = DeviceBytes(4);
  upload(b.table, table);
  upload(b.qk, qk);
  upload(b.q_norm, std::vector<uint16_t>(kHd, 0));
  upload(b.k_norm, std::vector<uint16_t>(kHd, 0));
  upload(b.slot, std::vector<int32_t>{0});
  b.paged.block_tables = b.table.as<int32_t>();
  b.paged.logical_pages = logical;
  b.paged.block_keys = b.keys.as<__nv_bfloat16>();
  b.paged.tail_keys = b.tail.as<__nv_bfloat16>();
  MOE_CUDA(cudaStreamCreateWithFlags(&b.stream, cudaStreamNonBlocking));
  MOE_CUDA(cudaEventCreate(&b.t0));
  MOE_CUDA(cudaEventCreate(&b.t1));
  cudaDeviceProp prop{};
  MOE_CUDA(cudaGetDeviceProperties(&prop, 0));
  if (argc > 2 && std::string(argv[2]) == "profile") {
    profile_one(b);
    return 0;
  }
  std::printf("QSA indexer prompt stage, one layer (x%d attention layers in the right columns), %s, %d SMs; "
              "median of %d replays a part a chunk; ms\n",
              kAttentionLayers, prop.name, prop.multiProcessorCount, b.replays);
  std::printf("%8s %6s | %8s %8s %9s %9s %9s %9s %9s %9s | %10s %10s %9s %9s | %8s %8s\n", "tokens", "chunk",
              "append", "queries", "score_cc", "score_tc", "select_cc", "select_tc", "stage_cc", "stage_tc",
              "x10 stg_cc", "x10 stg_tc", "x10 sc_cc", "x10 sc_tc", "TF/s cc", "TF/s tc");
  const std::pair<int32_t, int32_t> reads[] = {{16384, 2048}, {65536, 2048}, {253952, 2048}, {65536, 4096},
                                               {65536, 8192}};
  for (const auto &[n, w] : reads) {
    const Read r = cold_read(b, n, w);
    double select[2], stage[2];
    for (int route = 0; route < 2; ++route) {
      select[route] = r.all[route] - r.queries - r.score[route];
      stage[route] = r.append + r.all[route];
    }
    std::printf("%8d %6d | %8.2f %8.2f %9.2f %9.2f %9.2f %9.2f %9.2f %9.2f | %10.1f %10.1f %9.1f %9.1f | %8.1f %8.1f\n",
                n, w, r.append, r.queries, r.score[0], r.score[1], select[0], select[1], stage[0], stage[1],
                stage[0] * kAttentionLayers, stage[1] * kAttentionLayers, r.score[0] * kAttentionLayers,
                r.score[1] * kAttentionLayers, r.work / (r.score[0] * 1e9), r.work / (r.score[1] * 1e9));
    std::printf("%8s %6s   score work %.1f GFLOP a layer (%.3f TFLOP x%d)\n", "", "", r.work / 1e9,
                r.work * kAttentionLayers / 1e12, kAttentionLayers);
  }
  return 0;
}
