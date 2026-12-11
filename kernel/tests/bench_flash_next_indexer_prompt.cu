// The QSA indexer's prompt stage at Qwen4-35B-A3B's indexer geometry, which is Flash-Next's (4 query
// heads of 128, one key head, compress 4, budget 2048): a tool, NOT a CTest (GitHub #931). One
// attention layer's indexer over a cold read of N tokens in chunks of W, as the program runs it: per
// chunk append_keys, then per wave of the card's rows (prompt_wave_rows, launch_plan.h) the queries, the score and
// the selection; both
// score routes (the CUDA cores', Batch::indexer_mma off, and the tensor cores') on the same state.
// Per chunk each part is captured in a graph and replayed, the median of R replays: the queries
// alone, the score alone (each route), the whole wave loop (each route); the append once. The sums
// over the read are one layer's; the table also gives them times the attention layers (10), and
// the score's work (sum over the rows of the blocks they score, times 4 heads x 128 x 2 FLOP).
// The first tensor-core score launches inside a capture, as a prompt chunk's graph launches it.
// With `profile`, only the keys of a 65,536-token read are appended and its last chunk's last wave
// is scored once on the tensor cores, eagerly: the one launch a profiler capture takes.
// GitHub #950: `digest` prints the scores' and the selections' digests of cold reads (two builds that
// claim the same bits print the same); `real <dir> <ordinal>` times the stage on real text
// (crates/core/examples/qwen4_indexer_tap.rs) in the arms of #931 and of #950; `sweep <dir> <ordinal>`
// times it per wave size; `profile-real <dir> <ordinal> <tokens>` launches one wave for a profiler.
//   ignis_kernel_flash_next_indexer_prompt_bench [replays] [profile | digest | real <dir> <ordinal> |
//                                                sweep <dir> <ordinal> | profile-real <dir> <ordinal> <tokens>]

#include "flash_next/indexer.h"

#include "indexer_digest.cuh"
#include "moe_fixture.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

// GitHub #950: the rows of select()'s waves for a prompt chunk of `tokens` rows whose blocks number at
// most `max_blocks`, on this card (the bench's buffers hold any).
int32_t prompt_wave(int32_t tokens, int32_t max_blocks) {
  fn::Geometry g;
  g.indexer_heads = kHeads;
  g.indexer_budget = 2048;
  g.compress_ratio = 4;
  return ix::prompt_wave_rows(g, tokens, max_blocks);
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
    const int32_t wave = prompt_wave(tokens, max_blocks);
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

// GitHub #950: the indexer's inputs from real text (crates/core/examples/qwen4_indexer_tap.rs): one
// attention layer's index_qk_proj rows (as many as the file holds), its norms and its rope, which
// replace the bench's synthetic ones.
DeviceBytes load_real(Bench &b, const std::string &dir, int ordinal, int32_t *tokens) {
  const std::string stem = dir + "/indexer_l" + std::to_string(ordinal);
  const auto read = [](const std::string &path) {
    std::FILE *f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
      std::fprintf(stderr, "FATAL: cannot open %s\n", path.c_str());
      std::exit(EXIT_FAILURE);
    }
    std::vector<uint8_t> bytes;
    uint8_t chunk[1 << 16];
    for (std::size_t n; (n = std::fread(chunk, 1, sizeof(chunk), f)) > 0;) bytes.insert(bytes.end(), chunk, chunk + n);
    std::fclose(f);
    return bytes;
  };
  const auto qk = read(stem + ".qk.bf16");
  const auto norms = read(stem + ".norms.bf16");
  const auto rope = read(stem + ".rope.f32");
  if (qk.size() % (kQk * 2) != 0 || norms.size() != 2 * kHd * 2 || rope.size() != sizeof(ix::Rope)) {
    std::fprintf(stderr, "FATAL: %s.*: not [tokens][%d] BF16 rows, [2][%d] norms and %zu bytes of rope\n", stem.c_str(),
                 kQk, kHd, sizeof(ix::Rope));
    std::exit(EXIT_FAILURE);
  }
  *tokens = static_cast<int32_t>(qk.size() / (kQk * 2));
  upload(b.q_norm, std::vector<uint8_t>(norms.begin(), norms.begin() + kHd * 2));
  upload(b.k_norm, std::vector<uint8_t>(norms.begin() + kHd * 2, norms.end()));
  std::memcpy(&b.rope, rope.data(), sizeof(ix::Rope));
  DeviceBytes d(qk.size());
  upload(d, qk);
  return d;
}

// The arms the real-text session times on the same state, a chunk at a time: #931's waves of 256
// rows and the plan's (prompt_wave), each with the five passes and with the one read.
struct Arm {
  const char *name;
  bool plan;
  bool once;
};
constexpr Arm kArms[] = {{"256 rows, five passes (#931)", false, false},
                         {"256 rows, one read", false, true},
                         {"plan's waves, five passes", true, false},
                         {"plan's waves, one read", true, true}};
constexpr int kArmCount = 4;

struct RealRead {
  double queries[2] = {0, 0}, score[2] = {0, 0}, all[kArmCount] = {0, 0, 0, 0};
  int waves[2] = {0, 0};
  unsigned long long selection[kArmCount] = {0, 0, 0, 0};
  int32_t paths[ix::kSelectPaths] = {};
  double score_bytes = 0;  // the scores the select reads once
};

// One layer's indexer over the first `n` real tokens in chunks of 2,048 on the tensor-core route; per
// chunk each wave's queries and score, and each arm's whole wave loop, captured and replayed (median);
// then each arm once eagerly, its selection digested and the one read's ways counted.
RealRead real_read(Bench &b, const DeviceBytes &qk_all, DeviceBytes &scores, int32_t n) {
  constexpr int32_t w = 2048;
  RealRead out;
  DeviceBytes d(kArmCount * sizeof(unsigned long long) + ix::kSelectPaths * sizeof(int32_t));
  MOE_CUDA(cudaMemset(d.p, 0, d.bytes));
  auto *digests = d.as<unsigned long long>();
  auto *paths = reinterpret_cast<int32_t *>(digests + kArmCount);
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
    batch.indexer_mma = true;
    const void *qk = qk_all.as<uint16_t>() + static_cast<std::size_t>(p) * kQk;
    IX_OK(ix::append_keys(b.g, b.paged, b.rope, b.k_norm.p, batch, qk, b.stream));
    if (batch.max_visible <= b.g.dense_threshold()) continue;
    const int32_t max_blocks = batch.max_visible / 4;
    for (int32_t t = 0; t < tokens; ++t) out.score_bytes += static_cast<double>((p + t + 1) / 4) * 4;
    const int32_t waves[2] = {std::min(256, tokens), prompt_wave(tokens, max_blocks)};
    auto *q = b.q.as<__nv_bfloat16>();
    const auto run = [&](int32_t wave, int parts, bool once, int32_t *counted) {
      for (int32_t t0 = 0; t0 < tokens; t0 += wave) {
        const int32_t rows = std::min(wave, tokens - t0);
        __nv_bfloat16 *wave_q = q + static_cast<std::size_t>(t0) * kHeads * kHd;
        if (parts != 1) IX_OK(ix::prepare_queries(b.g, b.rope, b.q_norm.p, batch, t0, rows, qk, wave_q, b.stream));
        if (parts >= 1) {
          IX_OK(ix::score(b.g, b.paged, batch, t0, rows, wave_q, max_blocks, scores.as<float>(), max_blocks, b.stream));
        }
        if (parts == 2) {
          if (once) {
            IX_OK(ix::select_blocks(b.g, batch, t0, rows, scores.as<float>(), max_blocks, b.tokens.as<int32_t>(),
                                    b.counts.as<int32_t>(), b.stream, counted));
          } else {
            IX_OK(ix::select_blocks_passes(b.g, batch, t0, rows, scores.as<float>(), max_blocks,
                                           b.tokens.as<int32_t>(), b.counts.as<int32_t>(), b.stream));
          }
        }
      }
    };
    for (int v = 0; v < 2; ++v) {
      out.waves[v] += (tokens + waves[v] - 1) / waves[v];
      out.queries[v] += timed_graph(b, [&] { run(waves[v], 0, false, nullptr); });
      out.score[v] += timed_graph(b, [&] { run(waves[v], 1, false, nullptr); });
    }
    for (int a = 0; a < kArmCount; ++a) {
      out.all[a] += timed_graph(b, [&] { run(waves[kArms[a].plan ? 1 : 0], 2, kArms[a].once, nullptr); });
      run(waves[kArms[a].plan ? 1 : 0], 2, kArms[a].once, a == kArmCount - 1 ? paths : nullptr);
      indexer_digest::digest_rows<<<dim3(8, tokens), 256, 0, b.stream>>>(b.tokens.as<uint32_t>(), kWidth, tokens, p, p,
                                                                        kWidth, false, digests + a);
    }
  }
  MOE_CUDA(cudaStreamSynchronize(b.stream));
  const auto got = download<unsigned long long>(d.p, kArmCount);
  const auto ways = download<int32_t>(paths, ix::kSelectPaths);
  for (int a = 0; a < kArmCount; ++a) out.selection[a] = got[a];
  for (int k = 0; k < ix::kSelectPaths; ++k) out.paths[k] = ways[k];
  return out;
}

// The `real` mode: the timed session on real text (GitHub #950), 16,384, 65,536 and the whole file's
// tokens (~254,000), one layer, every arm on the same state; ms, x10 the attention layers.
void real_session(Bench &b, const std::string &dir, int ordinal) {
  int32_t tokens = 0;
  DeviceBytes qk_all = load_real(b, dir, ordinal, &tokens);
  DeviceBytes scores(static_cast<std::size_t>(2048) * (tokens / 4 + 1) * 4);
  std::printf("real text: attention layer %d, %d tokens; median of %d replays a part a chunk; ms a layer (x%d)\n",
              ordinal, tokens, b.replays, kAttentionLayers);
  for (const int32_t n : {16384, 65536, tokens}) {
    const RealRead r = real_read(b, qk_all, scores, n);
    std::printf("%8d tokens: scores %.2f GB a layer; waves a read: 256 rows %d, the plan's %d\n", n, r.score_bytes / 1e9,
                r.waves[0], r.waves[1]);
    for (int a = 0; a < kArmCount; ++a) {
      const int v = kArms[a].plan ? 1 : 0;
      const double select = r.all[a] - r.queries[v] - r.score[v];
      std::printf("  %-30s queries %8.2f score %8.2f select %8.2f all %8.2f | x%d: score %8.1f select %8.1f all %8.1f"
                  " | select %6.1f GB/s | selection %016llx\n",
                  kArms[a].name, r.queries[v], r.score[v], select, r.all[a], kAttentionLayers,
                  r.score[v] * kAttentionLayers, select * kAttentionLayers, r.all[a] * kAttentionLayers,
                  r.score_bytes / (select * 1e6), r.selection[a]);
    }
    std::printf("  one read's rows by way: held %d, listed %d, underflow %d, overflow %d, k-th zero %d, listed at level 1 "
                "%d, listed at level 2 %d, k-th at level 3 %d\n",
                r.paths[0], r.paths[1], r.paths[2], r.paths[3], r.paths[4], r.paths[5], r.paths[6], r.paths[7]);
  }
}

// The `sweep` mode: the wave's rows against the card's L2 (GitHub #950), on real text at 65,536 and
// the whole file's tokens: per wave size, the score and each select's time over the read (ms a layer)
// and the wave's scores in MB.
void wave_sweep(Bench &b, const std::string &dir, int ordinal) {
  int32_t tokens = 0;
  DeviceBytes qk_all = load_real(b, dir, ordinal, &tokens);
  DeviceBytes scores(static_cast<std::size_t>(2048) * (tokens / 4 + 1) * 4);
  std::printf("wave sweep, real text: attention layer %d; median of %d replays; ms a layer\n", ordinal, b.replays);
  for (const int32_t n : {65536, tokens}) {
    for (const int32_t wave : {64, 128, 192, 256, 320, 384, 512, 1024, 2048}) {
      double parts[4] = {0, 0, 0, 0};  // queries, score, all (passes), all (one read)
      MOE_CUDA(cudaMemsetAsync(b.keys.p, 0, b.keys.bytes, b.stream));
      MOE_CUDA(cudaMemsetAsync(b.tail.p, 0, b.tail.bytes, b.stream));
      for (int32_t p = 0; p < n; p += 2048) {
        const int32_t chunk = std::min(2048, n - p);
        upload(b.position, std::vector<int32_t>{p});
        fn::Batch batch;
        batch.lanes = 1;
        batch.tokens = chunk;
        batch.slots = b.slot.as<int32_t>();
        batch.positions = b.position.as<int32_t>();
        batch.max_visible = p + chunk;
        batch.indexer_mma = true;
        const void *qk = qk_all.as<uint16_t>() + static_cast<std::size_t>(p) * kQk;
        IX_OK(ix::append_keys(b.g, b.paged, b.rope, b.k_norm.p, batch, qk, b.stream));
        if (batch.max_visible <= b.g.dense_threshold()) continue;
        const int32_t max_blocks = batch.max_visible / 4;
        auto *q = b.q.as<__nv_bfloat16>();
        const auto run = [&](int what) {
          for (int32_t t0 = 0; t0 < chunk; t0 += wave) {
            const int32_t rows = std::min(wave, chunk - t0);
            __nv_bfloat16 *wave_q = q + static_cast<std::size_t>(t0) * kHeads * kHd;
            if (what != 1) IX_OK(ix::prepare_queries(b.g, b.rope, b.q_norm.p, batch, t0, rows, qk, wave_q, b.stream));
            if (what >= 1) {
              IX_OK(ix::score(b.g, b.paged, batch, t0, rows, wave_q, max_blocks, scores.as<float>(), max_blocks,
                              b.stream));
            }
            if (what == 2) {
              IX_OK(ix::select_blocks_passes(b.g, batch, t0, rows, scores.as<float>(), max_blocks,
                                             b.tokens.as<int32_t>(), b.counts.as<int32_t>(), b.stream));
            } else if (what == 3) {
              IX_OK(ix::select_blocks(b.g, batch, t0, rows, scores.as<float>(), max_blocks, b.tokens.as<int32_t>(),
                                      b.counts.as<int32_t>(), b.stream));
            }
          }
        };
        for (int what = 0; what < 4; ++what) parts[what] += timed_graph(b, [&] { run(what); });
      }
      const double wave_mb = static_cast<double>(wave) * (n / 4) * 4 / 1e6;
      std::printf("%8d tokens, waves of %4d rows (%7.1f MB of scores at the end): queries %8.2f score %8.2f select: "
                  "five passes %8.2f one read %8.2f\n",
                  n, wave, wave_mb, parts[0], parts[1], parts[2] - parts[0] - parts[1], parts[3] - parts[0] - parts[1]);
    }
  }
}

// The `profile-real` mode (GitHub #950): the keys of the first `n` real tokens appended, then the last
// chunk's first wave of the plan's rows scored on the tensor cores and selected both ways, eagerly,
// once each: the launches a profiler capture takes (score_mma_kernel, select_once_kernel,
// select_passes_kernel), on real scores.
void profile_real(Bench &b, const std::string &dir, int ordinal, int32_t n) {
  int32_t tokens = 0;
  DeviceBytes qk_all = load_real(b, dir, ordinal, &tokens);
  n = std::min(n, tokens);
  DeviceBytes scores(static_cast<std::size_t>(2048) * (n / 4 + 1) * 4);
  constexpr int32_t w = 2048;
  for (int32_t p = 0; p < n; p += w) {
    const int32_t chunk = std::min(w, n - p);
    upload(b.position, std::vector<int32_t>{p});
    fn::Batch batch;
    batch.lanes = 1;
    batch.tokens = chunk;
    batch.slots = b.slot.as<int32_t>();
    batch.positions = b.position.as<int32_t>();
    batch.max_visible = p + chunk;
    batch.indexer_mma = true;
    const void *qk = qk_all.as<uint16_t>() + static_cast<std::size_t>(p) * kQk;
    IX_OK(ix::append_keys(b.g, b.paged, b.rope, b.k_norm.p, batch, qk, b.stream));
    if (p + w < n) continue;
    const int32_t max_blocks = batch.max_visible / 4;
    const int32_t rows = prompt_wave(chunk, max_blocks);
    auto *q = b.q.as<__nv_bfloat16>();
    IX_OK(ix::prepare_queries(b.g, b.rope, b.q_norm.p, batch, 0, rows, qk, q, b.stream));
    IX_OK(ix::score(b.g, b.paged, batch, 0, rows, q, max_blocks, scores.as<float>(), max_blocks, b.stream));
    IX_OK(ix::select_blocks(b.g, batch, 0, rows, scores.as<float>(), max_blocks, b.tokens.as<int32_t>(),
                            b.counts.as<int32_t>(), b.stream));
    IX_OK(ix::select_blocks_passes(b.g, batch, 0, rows, scores.as<float>(), max_blocks, b.tokens.as<int32_t>(),
                                   b.counts.as<int32_t>(), b.stream));
    MOE_CUDA(cudaStreamSynchronize(b.stream));
    std::printf("profile-real: one wave of %d rows at positions %d.., %d blocks\n", rows, p, max_blocks);
  }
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
    const int32_t wave = prompt_wave(w, n / 4);
    const int32_t t0 = w - wave;
    auto *q = b.q.as<__nv_bfloat16>();
    IX_OK(ix::prepare_queries(b.g, b.rope, b.q_norm.p, batch, t0, wave, b.qk.p, q, b.stream));
    IX_OK(ix::score(b.g, b.paged, batch, t0, wave, q, n / 4, b.scores.as<float>(), n / 4, b.stream));
  }
  MOE_CUDA(cudaStreamSynchronize(b.stream));
  std::printf("profile: one tensor-core score of the plan's last wave of a 65,536-token read\n");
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
  b.scores = DeviceBytes(static_cast<std::size_t>(2048) * (kMaxTokens / 4) * 4);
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
  if (argc > 2 && std::string(argv[2]) == "digest") {
    indexer_digest::Synthetic synthetic;
    for (const int32_t n : {16384, 65536, 253952}) {
      const indexer_digest::Digests got = indexer_digest::cold_read(synthetic, n, prompt_wave, b.stream);
      std::printf("digest %d tokens, the plan's waves: scores %016llx selection %016llx\n", n, got.scores, got.selection);
    }
    return 0;
  }
  if (argc > 5 && std::string(argv[2]) == "profile-real") {
    profile_real(b, argv[3], std::atoi(argv[4]), std::atoi(argv[5]));
    return 0;
  }
  if (argc > 4 && (std::string(argv[2]) == "real" || std::string(argv[2]) == "sweep")) {
    if (std::string(argv[2]) == "real") {
      real_session(b, argv[3], std::atoi(argv[4]));
    } else {
      wave_sweep(b, argv[3], std::atoi(argv[4]));
    }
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
