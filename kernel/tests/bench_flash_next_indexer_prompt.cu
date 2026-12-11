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
// (crates/core/examples/qwen4_indexer_tap.rs): the score in each of its tiles, the select both ways;
// `sweep <dir> <ordinal>` times it per wave size; `profile-real <dir> <ordinal> <tokens>` launches one
// wave for a profiler; `pipe` times the score's MMA stream with its memory taken away, then the
// plan's tile rebuilt around that stream one element at a time (the ladder) and the kernel itself.
//   ignis_kernel_flash_next_indexer_prompt_bench [replays] [profile | digest | real <dir> <ordinal> |
//                                                sweep <dir> <ordinal> | profile-real <dir> <ordinal> <tokens> |
//                                                pipe]

#include "flash_next/indexer.h"
#include "launch_plan.h"

#include "indexer_digest.cuh"
#include "moe_fixture.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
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

// The arms the real-text session times on the same state, a chunk at a time, in the plan's waves
// (prompt_wave) (GitHub #950, round 2): the score in each of its tiles (launch_plan.h
// kIndexerScoreTile), and the whole wave loop in the plan's tile with the five passes and with the one
// read, and with the one read in waves of twice the plan's L2 share (prompt_wave_twice).
constexpr int kTiles = ignis::launch_plan::kIndexerScoreTiles;
constexpr const char *kTileNames[kTiles] = {"64 x 32", "64 x 64", "32 x 32", "64 x 32 ov"};
constexpr int kArmCount = 3;
constexpr const char *kArmNames[kArmCount] = {"five passes", "one read", "one read, 2 L2"};

// The rows of a wave were the plan's L2 share twice its own (the `real` mode's third arm): the plan on a
// card of twice this one's L2.
int32_t prompt_wave_twice(int32_t tokens, int32_t max_blocks) {
  ignis::launch_plan::DeviceRecord card;
  (void)ignis::launch_plan::current_device_record(&card);
  card.l2_bytes *= 2;
  return ignis::launch_plan::indexer_wave_rows(card, tokens, max_blocks, 2051, INT64_MAX);
}

struct RealRead {
  double queries = 0, score[kTiles] = {}, all[kArmCount] = {};
  int waves = 0, twice_waves = 0;
  unsigned long long selection[kArmCount] = {};
  int32_t paths[ix::kSelectPaths] = {};
  double score_bytes = 0;  // the scores the select reads once
  double work = 0;         // the score's FLOP
};

// One layer's indexer over the first `n` real tokens in chunks of 2,048 on the tensor-core route; per
// chunk the waves' queries, their score in each tile, and each arm's whole wave loop, captured and
// replayed (median); then each arm once eagerly, its selection digested and the one read's ways counted.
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
    for (int32_t t = 0; t < tokens; ++t) {
      out.score_bytes += static_cast<double>((p + t + 1) / 4) * 4;
      out.work += static_cast<double>((p + t + 1) / 4) * kHeads * kHd * 2;
    }
    const int32_t plan_wave = prompt_wave(tokens, max_blocks), twice_wave = prompt_wave_twice(tokens, max_blocks);
    int32_t wave = plan_wave;
    auto *q = b.q.as<__nv_bfloat16>();
    // parts: 0 the queries, 1 the score (in `tile`), 2 the whole wave loop.
    const auto run = [&](int parts, int32_t tile, bool once, int32_t *counted) {
      for (int32_t t0 = 0; t0 < tokens; t0 += wave) {
        const int32_t rows = std::min(wave, tokens - t0);
        __nv_bfloat16 *wave_q = q + static_cast<std::size_t>(t0) * kHeads * kHd;
        if (parts != 1) IX_OK(ix::prepare_queries(b.g, b.rope, b.q_norm.p, batch, t0, rows, qk, wave_q, b.stream));
        if (parts >= 1) {
          IX_OK(ix::score(b.g, b.paged, batch, t0, rows, wave_q, max_blocks, scores.as<float>(), max_blocks, b.stream,
                          tile));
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
    out.waves += (tokens + wave - 1) / wave;
    out.twice_waves += (tokens + twice_wave - 1) / twice_wave;
    out.queries += timed_graph(b, [&] { run(0, ix::kScoreTilePlan, false, nullptr); });
    for (int t = 0; t < kTiles; ++t) out.score[t] += timed_graph(b, [&] { run(1, t, false, nullptr); });
    for (int a = 0; a < kArmCount; ++a) {
      wave = a == 2 ? twice_wave : plan_wave;
      out.all[a] += timed_graph(b, [&] { run(2, ix::kScoreTilePlan, a != 0, nullptr); });
      run(2, ix::kScoreTilePlan, a != 0, a == 1 ? paths : nullptr);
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
  const int32_t plan_tile = [] {
    ignis::launch_plan::DeviceRecord card;
    (void)ignis::launch_plan::current_device_record(&card);
    return ignis::launch_plan::indexer_score_tile(card);
  }();
  std::printf("real text: attention layer %d, %d tokens; the plan's waves, its score tile %s; median of %d replays a "
              "part a chunk; ms a layer (x%d)\n",
              ordinal, tokens, kTileNames[plan_tile], b.replays, kAttentionLayers);
  for (const int32_t n : {16384, 65536, tokens}) {
    const RealRead r = real_read(b, qk_all, scores, n);
    std::printf("%8d tokens: scores %.2f GB a layer, %d waves (twice the L2 share: %d); queries %.3f (x%d: %.2f)\n", n,
                r.score_bytes / 1e9, r.waves, r.twice_waves, r.queries, kAttentionLayers, r.queries * kAttentionLayers);
    for (int t = 0; t < kTiles; ++t) {
      std::printf("  score, tile %-8s %8.3f | x%d: %8.2f | %6.1f TFLOP/s\n", kTileNames[t], r.score[t], kAttentionLayers,
                  r.score[t] * kAttentionLayers, r.work / (r.score[t] * 1e9));
    }
    for (int a = 0; a < kArmCount; ++a) {
      const double select = a == 2 ? 0.0 : r.all[a] - r.queries - r.score[plan_tile];
      std::printf("  all, %-12s %8.3f select %8.3f | x%d: all %8.2f select %8.2f | select %6.1f GB/s | selection %016llx\n",
                  kArmNames[a], r.all[a], select, kAttentionLayers, r.all[a] * kAttentionLayers,
                  select * kAttentionLayers, r.score_bytes / (select * 1e6), r.selection[a]);
    }
    std::printf("  one read's rows by way: held %d, listed %d, underflow %d, overflow %d, k-th zero %d, listed at level 1 "
                "%d, listed at level 2 %d, k-th at level 3 %d\n",
                r.paths[0], r.paths[1], r.paths[2], r.paths[3], r.paths[4], r.paths[5], r.paths[6], r.paths[7]);
  }
}

// The `sweep` mode: the wave's rows against the card's L2 (GitHub #950), on real text at 16,384 to the
// whole file's tokens: per wave size, the queries, the score (the plan's tile) and the one-read select
// over the read (ms a layer), the wave's scores in MB, and the plan's own wave at the read's end.
void wave_sweep(Bench &b, const std::string &dir, int ordinal) {
  int32_t tokens = 0;
  DeviceBytes qk_all = load_real(b, dir, ordinal, &tokens);
  DeviceBytes scores(static_cast<std::size_t>(2048) * (tokens / 4 + 1) * 4);
  std::printf("wave sweep, real text: attention layer %d; median of %d replays; ms a layer\n", ordinal, b.replays);
  for (const int32_t n : {16384, 32768, 65536, 131072, tokens}) {
    for (const int32_t wave : {64, 128, 256, 512, 1024, 2048}) {
      double parts[3] = {0, 0, 0};  // queries, score, all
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
              IX_OK(ix::select_blocks(b.g, batch, t0, rows, scores.as<float>(), max_blocks, b.tokens.as<int32_t>(),
                                      b.counts.as<int32_t>(), b.stream));
            }
          }
        };
        for (int what = 0; what < 3; ++what) parts[what] += timed_graph(b, [&] { run(what); });
      }
      const double wave_mb = static_cast<double>(wave) * (n / 4) * 4 / 1e6;
      std::printf("%8d tokens, waves of %4d rows (%7.1f MB of scores at the end; the plan's %4d): queries %8.3f score "
                  "%8.3f select %8.3f stage %8.3f\n",
                  n, wave, wave_mb, prompt_wave(2048, n / 4), parts[0], parts[1], parts[2] - parts[0] - parts[1],
                  parts[2]);
    }
  }
}

// The `profile-real` mode (GitHub #950): the keys of the first `n` real tokens appended, then the last
// chunk's first wave of the plan's rows scored on the tensor cores in each tile and selected both ways,
// eagerly, once each: the launches a profiler capture takes (score_mma_kernel's forms,
// select_once_kernel, select_passes_kernel), on real scores.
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
    for (int t = 0; t < kTiles; ++t) {
      IX_OK(ix::score(b.g, b.paged, batch, 0, rows, q, max_blocks, scores.as<float>(), max_blocks, b.stream, t));
    }
    IX_OK(ix::select_blocks(b.g, batch, 0, rows, scores.as<float>(), max_blocks, b.tokens.as<int32_t>(),
                            b.counts.as<int32_t>(), b.stream));
    IX_OK(ix::select_blocks_passes(b.g, batch, 0, rows, scores.as<float>(), max_blocks, b.tokens.as<int32_t>(),
                                   b.counts.as<int32_t>(), b.stream));
    MOE_CUDA(cudaStreamSynchronize(b.stream));
    std::printf("profile-real: one wave of %d rows at positions %d.., %d blocks\n", rows, p, max_blocks);
  }
}

// The `pipe` mode (GitHub #950, round 2): what the tensor pipe gives the prompt score's own stream of
// BF16 m16n8k16 MMAs with fp32 accumulation once its memory is taken away, one CTA an SM of 8 or 16
// warps, every warp 64 MMAs a pass:
//   one operand set     eight accumulators, the same A and B for every MMA (ignis_mma_peak_bench's form);
//   score's operands    score_mma_kernel's: four heads' A fragments and two n8 B fragments each k step,
//                       two buffers alternating, 8 k steps a pass, in registers;
//   score's fragments   the same, its fragments loaded from shared memory each k step as the kernel loads
//                       them (ldmatrix, swizzled, one k step ahead), with no barrier and no global memory.
// Each launch is timed with events; block 0 reads its SM clock (clock64 against %globaltimer), so the
// rate is also given in FLOP a clock an SM, against the 512 of the card's fp32-accumulate peak.
__device__ __forceinline__ unsigned long long pipe_globaltimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ void pipe_mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void pipe_ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
__device__ __forceinline__ uint32_t pipe_bf16x2(uint32_t h) {  // two small BF16 values of either sign
  const auto one = [](uint32_t x) { return 0x3C00u | (x & 0x007Fu) | ((x & 0x80u) << 8); };
  return one(h) | (one(h >> 8) << 16);
}
constexpr int kPipeForms = 3;
constexpr const char *kPipeFormNames[kPipeForms] = {"one operand set", "score's operands", "score's fragments"};

template <int kForm, int kWarps>
__global__ void __launch_bounds__(kWarps * 32) pipe_kernel(int passes, float *sink, unsigned long long *clocks) {
  constexpr int kRowChunks = 64, kKeyChunks = 16, kBlocks = kWarps * 4;  // 64 rows x (kWarps / 4) x 16 blocks
  extern __shared__ __align__(128) uint8_t pipe_smem[];
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  const int wm = warp % 4, wn = warp / 4;
  const uint32_t q_smem = static_cast<uint32_t>(__cvta_generic_to_shared(pipe_smem));
  const uint32_t k_smem = q_smem + 64 * kRowChunks * 16;
  if (kForm == 2) {
    for (int i = tid; i < (64 * kRowChunks + kBlocks * kKeyChunks) * 4; i += kWarps * 32) {
      reinterpret_cast<uint32_t *>(pipe_smem)[i] = pipe_bf16x2(i * 2654435761u + 7u);
    }
    __syncthreads();
  }
  const auto q_chunk = [](int row, int chunk) { return static_cast<uint32_t>((row * kRowChunks + (chunk ^ (row & 7))) * 16); };
  const auto key_chunk = [](int block, int chunk) { return static_cast<uint32_t>((block * kKeyChunks + (chunk ^ (block & 7))) * 16); };
  uint32_t a[2][4][4], b[2][4];
#pragma unroll
  for (int u = 0; u < 2; ++u) {
#pragma unroll
    for (int h = 0; h < 4; ++h)
#pragma unroll
      for (int i = 0; i < 4; ++i) a[u][h][i] = pipe_bf16x2((tid * 97u + u * 31u + h * 7u + i) * 2654435761u);
#pragma unroll
    for (int i = 0; i < 4; ++i) b[u][i] = pipe_bf16x2((tid * 89u + u * 13u + i + 1000u) * 2246822519u);
  }
  float acc[4][2][4] = {};
  unsigned long long c0 = 0, g0 = 0;
  if (blockIdx.x == 0 && tid == 0) {
    c0 = clock64();
    g0 = pipe_globaltimer();
  }
  for (int p = 0; p < passes; ++p) {
    if (kForm == 0) {
#pragma unroll
      for (int i = 0; i < 64; ++i) pipe_mma(acc[(i >> 1) & 3][i & 1], a[0][0], b[0][0], b[0][1]);
    } else {
      const auto fragments = [&](int ks, int buf) {
        if (kForm != 2) return;
        pipe_ldmatrix_x4(b[buf], k_smem + key_chunk(wn * 16 + (lane >> 4) * 8 + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          pipe_ldmatrix_x4(a[buf][h], q_smem + q_chunk(wm * 16 + (lane & 15), h * kKeyChunks + 2 * ks + (lane >> 4)));
        }
      };
      fragments(0, 0);
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        if (ks + 1 < 8) fragments(ks + 1, (ks + 1) & 1);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
#pragma unroll
          for (int nt = 0; nt < 2; ++nt) pipe_mma(acc[h][nt], a[ks & 1][h], b[ks & 1][2 * nt], b[ks & 1][2 * nt + 1]);
        }
      }
    }
  }
  if (blockIdx.x == 0 && tid == 0) {
    clocks[0] = clock64() - c0;
    clocks[1] = pipe_globaltimer() - g0;
  }
  float s = 0.0F;
#pragma unroll
  for (int h = 0; h < 4; ++h)
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) s += acc[h][nt][i];
  if (s == 12345.0F) sink[tid] = s;  // keeps the products
}

template <int kForm, int kWarps>
void pipe_case(Bench &b, int sms, DeviceBytes &sink, DeviceBytes &clocks) {
  const int smem = kForm == 2 ? (64 * 64 + kWarps * 4 * 16) * 16 : 0;
  MOE_CUDA(cudaFuncSetAttribute(pipe_kernel<kForm, kWarps>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  constexpr int kPasses = 20000;
  pipe_kernel<kForm, kWarps><<<sms, kWarps * 32, smem, b.stream>>>(kPasses / 10, sink.as<float>(), clocks.as<unsigned long long>());
  std::vector<float> times;
  for (int r = 0; r < b.replays; ++r) {
    MOE_CUDA(cudaEventRecord(b.t0, b.stream));
    pipe_kernel<kForm, kWarps><<<sms, kWarps * 32, smem, b.stream>>>(kPasses, sink.as<float>(), clocks.as<unsigned long long>());
    MOE_CUDA(cudaEventRecord(b.t1, b.stream));
    MOE_CUDA(cudaEventSynchronize(b.t1));
    float ms = 0.0F;
    MOE_CUDA(cudaEventElapsedTime(&ms, b.t0, b.t1));
    times.push_back(ms);
  }
  std::sort(times.begin(), times.end());
  const double ms = times[times.size() / 2];
  const auto clk = download<unsigned long long>(clocks.p, 2);
  const double mhz = static_cast<double>(clk[0]) / (static_cast<double>(clk[1]) * 1e-3);
  const double flop = static_cast<double>(sms) * kWarps * kPasses * 64.0 * 4096.0;
  const double tflops = flop / (ms * 1e9);
  std::printf("  %-18s %2d warps an SM: %7.1f TFLOP/s at %5.0f MHz, %5.1f FLOP a clock an SM (%5.1f%% of 512); "
              "%.3f-%.3f ms\n",
              kPipeFormNames[kForm], kWarps, tflops, mhz, tflops * 1e12 / (mhz * 1e6 * sms),
              100.0 * tflops * 1e12 / (mhz * 1e6 * sms) / 512.0, times.front(), times.back());
}

// The pipe's ladder (GitHub #950, its narrow leg): the plan's tile, the overlapped 64 x 32
// (score_mma_kernel<64, 32, 16, true>), rebuilt around the same MMA stream one element at a time, to say
// which costs the ~840 cycles a 32-block stage that the kernel took above its 4,096 of products. Its
// grid and walk are the kernel's at a ~254,000-token wave (indexer_score_grid); each element a flag:
//   kLadderEpilogue  the accumulators reset each stage, and the stage before's epilogue (block_score)
//                    with its scores' stores between the k steps, where the kernel places them;
//   kLadderBarrier   cp.async.wait_group 0 and one CTA barrier a stage;
//   kLadderCopy      the next stage's keys copied into the other buffer (cp.async through the page
//                    table, its pages read a stage ahead behind the kernel's fence);
//   kLadderWave      the wave's geometry: stores at the wave's row stride, a CTA's columns and pages
//                    advancing over its walk (without it, every stage stores to and copies the walk's
//                    first columns and pages again);
//   kLadderQueries   the prologue's copy of the tile's 64 rows of queries;
//   kLadderLateCopy  the copy issued after the first k step's MMAs, not before them.
// Operands not copied are filled in shared memory before the clock starts; the row bounds and the
// scale are kernel arguments, so the epilogue's compares stay.
constexpr int kLadderEpilogue = 1, kLadderBarrier = 2, kLadderCopy = 4, kLadderWave = 8, kLadderQueries = 16,
              kLadderLateCopy = 32;
constexpr int kLadderThreads = 256, kLadderRowChunks = 64, kLadderKeyChunks = 16;
constexpr int kLadderQBytes = 64 * kLadderRowChunks * 16, kLadderStageBytes = 32 * kLadderKeyChunks * 16;
constexpr int kLadderSmem = kLadderQBytes + 2 * kLadderStageBytes;

struct LadderArgs {
  const int32_t *table;       // the lane's page table (slot 0)
  const __nv_bfloat16 *keys;  // the paged block keys
  const __nv_bfloat16 *q;     // the wave's queries, [rows][4 x 128]
  float *scores;
  int32_t stride;      // a score row's floats (kLadderWave), else 32
  int32_t walk;        // the stages a CTA walks before it starts its walk again
  int32_t row_blocks;  // every row's blocks
  float scale;
  int passes;
  int32_t zero;  // 0, unknown to the compiler: an odd stage's query address (ptxas reuses an even stage's
                 // A fragments where nothing between the two writes shared memory, which the kernel never can)
  unsigned long long *clocks;
  float *sink;
};

__device__ __forceinline__ uint32_t ladder_q_chunk(int row, int chunk) {
  return static_cast<uint32_t>((row * kLadderRowChunks + (chunk ^ (row & 7))) * 16);
}
__device__ __forceinline__ uint32_t ladder_key_chunk(int block, int chunk) {
  return static_cast<uint32_t>((block * kLadderKeyChunks + (chunk ^ (block & 7))) * 16);
}
__device__ __forceinline__ void ladder_cp_async16(uint32_t dst, const void *src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void ladder_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void ladder_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }

// The kernel's stage_pages and load_stage at its tile (two pages a stage, a page a copy step).
__device__ __forceinline__ void ladder_pages(const LadderArgs &a, int32_t stage, int32_t (&page)[2]) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int32_t logical = stage * 2 + h;
    page[h] = logical * ix::kBlocksPerPage < a.row_blocks ? a.table[logical] : -1;
  }
}
__device__ __forceinline__ void ladder_load_stage(const LadderArgs &a, const int32_t (&page)[2], int32_t stage,
                                                  uint32_t dst) {
  const int tid = static_cast<int>(threadIdx.x);
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int i = it * kLadderThreads + tid;
    const int jj = i / kLadderKeyChunks, chunk = i % kLadderKeyChunks;
    const int32_t blk = stage * 32 + jj;
    const bool valid = blk < a.row_blocks;
    const __nv_bfloat16 *src = a.keys;
    if (valid) src += (static_cast<size_t>(page[it]) * ix::kBlocksPerPage + blk % ix::kBlocksPerPage) * kHd + chunk * 8;
    ladder_cp_async16(dst + ladder_key_chunk(jj, chunk), src, valid);
  }
}

// The kernel's stage_products at its tile (two n8 tiles a warp), the reset kept or not.
template <bool kReset, class Between>
__device__ __forceinline__ void ladder_products(float (&acc)[4][2][4], uint32_t q_smem, uint32_t keys, int wm, int wn,
                                                int lane, Between between) {
  if (kReset) {
#pragma unroll
    for (int h = 0; h < 4; ++h)
#pragma unroll
      for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[h][nt][i] = 0.0F;
  }
  uint32_t a[2][4][4], b[2][4];
  const auto fragments = [&](int ks, int buf) {
    pipe_ldmatrix_x4(b[buf], keys + ladder_key_chunk(wn * 16 + (lane >> 4) * 8 + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      pipe_ldmatrix_x4(a[buf][h], q_smem + ladder_q_chunk(wm * 16 + (lane & 15), h * kLadderKeyChunks + 2 * ks + (lane >> 4)));
    }
  };
  fragments(0, 0);
#pragma unroll
  for (int ks = 0; ks < kHd / 16; ++ks) {
    if (ks + 1 < kHd / 16) fragments(ks + 1, (ks + 1) & 1);
#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) pipe_mma(acc[h][nt], a[ks & 1][h], b[ks & 1][2 * nt], b[ks & 1][2 * nt + 1]);
    }
    between(ks);
  }
}

// The kernel's stage_scores at its tile: one piece of a stage's epilogue, its columns those of `column`.
__device__ __forceinline__ void ladder_scores(const float (&acc)[4][2][4], int nt, int half, int32_t column, int wn,
                                              int lane, float scale, const int32_t (&row_blocks)[2],
                                              float *const (&out)[2], const bool (&paired)[2]) {
  const int32_t b0 = column * 32 + wn * 16 + nt * 8 + (lane & 3) * 2;
  float score[2];
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    float s = 0.0F;
#pragma unroll
    for (int h = 0; h < 4; ++h) s += fmaxf(acc[h][nt][half * 2 + e], 0.0F);
    score[e] = s * scale;
  }
  if (paired[half] && b0 + 1 < row_blocks[half]) {
    *reinterpret_cast<float2 *>(out[half] + b0) = make_float2(score[0], score[1]);
  } else {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      if (b0 + e < row_blocks[half]) out[half][b0 + e] = score[e];
    }
  }
}

template <int kFlags>
__global__ void __launch_bounds__(kLadderThreads) ladder_kernel(LadderArgs a) {
  constexpr bool kE = (kFlags & kLadderEpilogue) != 0, kB = (kFlags & kLadderBarrier) != 0;
  constexpr bool kC = (kFlags & kLadderCopy) != 0, kW = (kFlags & kLadderWave) != 0;
  constexpr bool kQ = (kFlags & kLadderQueries) != 0, kLate = (kFlags & kLadderLateCopy) != 0;
  static_assert(kB || !(kC || kQ), "a copy is waited for at the barrier");
  extern __shared__ __align__(128) uint8_t ladder_smem[];
  const uint32_t q_smem = static_cast<uint32_t>(__cvta_generic_to_shared(ladder_smem));
  const uint32_t stage_smem = q_smem + kLadderQBytes;
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  const int wm = warp % 4, wn = warp / 4;
  if (!(kQ && kC)) {
    for (int i = tid; i < kLadderSmem / 4; i += kLadderThreads) {
      reinterpret_cast<uint32_t *>(ladder_smem)[i] = pipe_bf16x2(i * 2654435761u + 7u);
    }
    __syncthreads();
  }
  const bool timer = blockIdx.x == 0 && blockIdx.y == 0 && tid == 0;
  unsigned long long c0 = 0, g0 = 0;
  if (timer) {
    c0 = clock64();
    g0 = pipe_globaltimer();
  }
  const int32_t row0 = static_cast<int32_t>(blockIdx.y) * 64, first = static_cast<int32_t>(blockIdx.x) * a.walk;
  // The stage of this step, of the next two and of the one before, as the kernel's stage, stage + 1, stage + 2
  // and stage - 1: the CTA's walk started again at its end (kLadderWave), or its first stage throughout.
  const auto advance = [&](int32_t s) { return kW && s + 1 < first + a.walk ? s + 1 : first; };
  int32_t now = first, ahead = advance(first), ahead2 = advance(ahead), behind = first;
  if (kQ) {
    for (int i = tid; i < 64 * kLadderRowChunks; i += kLadderThreads) {
      const int rr = i / kLadderRowChunks, chunk = i % kLadderRowChunks;
      ladder_cp_async16(q_smem + ladder_q_chunk(rr, chunk), a.q + (static_cast<size_t>(row0 + rr) * kLadderRowChunks + chunk) * 8,
                        true);
    }
  }
  int32_t next[2] = {-1, -1};
  if (kC) {
    int32_t page[2];
    ladder_pages(a, now, page);
    ladder_load_stage(a, page, now, stage_smem);
    if (a.passes > 1) ladder_pages(a, ahead, next);
  }
  if (kQ || kC) ladder_commit();
  int32_t row_blocks[2];
  float *out[2];
  bool paired[2];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int32_t local = row0 + wm * 16 + lane / 4 + half * 8;
    const int32_t row = kW ? local : (static_cast<int32_t>(blockIdx.y * gridDim.x + blockIdx.x) * 64 + local - row0);
    row_blocks[half] = a.row_blocks;
    out[half] = a.scores + static_cast<size_t>(row) * a.stride;
    paired[half] = (reinterpret_cast<uintptr_t>(out[half]) & 7) == 0;
  }
  float acc[2][4][2][4] = {};
  const auto copy_next = [&](int p) {
#pragma unroll
    for (int h = 0; h < 2; ++h) asm volatile("" : "+r"(next[h]));
    if (p + 1 < a.passes) ladder_load_stage(a, next, ahead, stage_smem + static_cast<uint32_t>((p + 1) & 1) * kLadderStageBytes);
    ladder_commit();
    next[0] = next[1] = -1;
    if (p + 2 < a.passes) ladder_pages(a, ahead2, next);
  };
  const auto step = [&](auto parity, int p) {
    constexpr int kP = decltype(parity)::value;
    if (kB) {
      ladder_wait_all();
      __syncthreads();
    }
    if (kC && !kLate) copy_next(p);
    const bool before = kE && p > 0;
    const int32_t column = kW ? behind : 0;
    const uint32_t keys = stage_smem + static_cast<uint32_t>(p & 1) * kLadderStageBytes;
    ladder_products<kE>(acc[kP], q_smem + static_cast<uint32_t>(kP * a.zero), keys, wm, wn, lane, [&](int ks) {
      if (kC && kLate && ks == 0) copy_next(p);
      if (before && ks % 2 == 1) {
        const int piece = ks / 2;
        ladder_scores(acc[1 - kP], piece / 2, piece % 2, column, wn, lane, a.scale, row_blocks, out, paired);
      }
    });
    behind = now;
    now = ahead;
    ahead = ahead2;
    ahead2 = advance(ahead2);
  };
  int p = 0;
  for (; p + 1 < a.passes; p += 2) {
    step(std::integral_constant<int, 0>{}, p);
    step(std::integral_constant<int, 1>{}, p + 1);
  }
  if (p < a.passes) step(std::integral_constant<int, 0>{}, p);
  if (kE) {
    const int last = (a.passes - 1) & 1;
    const int32_t column = kW ? behind : 0;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        if (last == 0) {
          ladder_scores(acc[0], nt, half, column, wn, lane, a.scale, row_blocks, out, paired);
        } else {
          ladder_scores(acc[1], nt, half, column, wn, lane, a.scale, row_blocks, out, paired);
        }
      }
    }
  }
  if (timer) {
    a.clocks[0] = clock64() - c0;
    a.clocks[1] = pipe_globaltimer() - g0;
  }
  float s = 0.0F;
#pragma unroll
  for (int u = 0; u < 2; ++u)
#pragma unroll
    for (int h = 0; h < 4; ++h)
#pragma unroll
      for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) s += acc[u][h][nt][i];
  if (s == 12345.0F) a.sink[tid] = s;  // keeps the products
}

// One rung: `launches` launches between two events, the median of the replays; the cycles a stage of
// block 0 (its clock64 over its passes) and of the launch (its time at block 0's clock, over the passes).
struct LadderTime {
  double us = 0, mhz = 0, cta_cycles = 0, launch_cycles = 0;
};
template <int kFlags>
LadderTime ladder_case(Bench &b, LadderArgs a, dim3 grid, int launches, DeviceBytes &clocks) {
  MOE_CUDA(cudaFuncSetAttribute(ladder_kernel<kFlags>, cudaFuncAttributeMaxDynamicSharedMemorySize, kLadderSmem));
  a.clocks = clocks.as<unsigned long long>();
  ladder_kernel<kFlags><<<grid, kLadderThreads, kLadderSmem, b.stream>>>(a);
  std::vector<float> times;
  for (int r = 0; r < b.replays; ++r) {
    MOE_CUDA(cudaEventRecord(b.t0, b.stream));
    for (int l = 0; l < launches; ++l) ladder_kernel<kFlags><<<grid, kLadderThreads, kLadderSmem, b.stream>>>(a);
    MOE_CUDA(cudaEventRecord(b.t1, b.stream));
    MOE_CUDA(cudaEventSynchronize(b.t1));
    float ms = 0.0F;
    MOE_CUDA(cudaEventElapsedTime(&ms, b.t0, b.t1));
    times.push_back(ms);
  }
  std::sort(times.begin(), times.end());
  const auto clk = download<unsigned long long>(clocks.p, 2);
  LadderTime t;
  t.us = 1e3 * times[times.size() / 2] / launches;
  t.mhz = static_cast<double>(clk[0]) / (static_cast<double>(clk[1]) * 1e-3);
  t.cta_cycles = static_cast<double>(clk[0]) / a.passes;
  t.launch_cycles = t.us * t.mhz / a.passes;
  return t;
}

void ladder_line(const char *name, const LadderTime &t, double base) {
  std::printf("  %-44s %6.0f cycles a stage (%+5.0f) | launch %9.1f us, %6.0f cycles a stage | %5.0f MHz\n", name,
              t.cta_cycles, t.cta_cycles - base, t.us, t.launch_cycles, t.mhz);
}

// The ladder's session: the keys of a ~254,000-token read appended (the bench's synthetic text) and its
// last chunk's first plan wave prepared, as profile-real takes it; the rungs at 20,000 passes, then the
// whole ladder at the kernel's walk (one launch's stages), then the kernel itself on that wave.
void ladder_session(Bench &b) {
  constexpr int32_t n = 253952, w = 2048, max_blocks = n / 4;
  fn::Batch batch;
  for (int32_t p = 0; p < n; p += w) {
    upload(b.position, std::vector<int32_t>{p});
    batch = fn::Batch{};
    batch.lanes = 1;
    batch.tokens = w;
    batch.slots = b.slot.as<int32_t>();
    batch.positions = b.position.as<int32_t>();
    batch.max_visible = p + w;
    batch.indexer_mma = true;
    IX_OK(ix::append_keys(b.g, b.paged, b.rope, b.k_norm.p, batch, b.qk.p, b.stream));
  }
  const int32_t rows = prompt_wave(w, max_blocks);
  auto *q = b.q.as<__nv_bfloat16>();
  IX_OK(ix::prepare_queries(b.g, b.rope, b.q_norm.p, batch, 0, rows, b.qk.p, q, b.stream));
  ignis::launch_plan::DeviceRecord card;
  (void)ignis::launch_plan::current_device_record(&card);
  constexpr int32_t kTile = ignis::launch_plan::kIndexerScoreTile64x32Overlapped;
  const ignis::launch_plan::IndexerScoreGrid g =
      ignis::launch_plan::indexer_score_grid(card, 1, ignis::launch_plan::kIndexerScoreTile[kTile], rows, max_blocks);
  const dim3 grid(g.x, g.y);
  DeviceBytes sink(kLadderThreads * 4), clocks(16);
  LadderArgs a{};
  a.table = b.table.as<int32_t>();
  a.keys = b.keys.as<__nv_bfloat16>();
  a.q = q;
  a.scores = b.scores.as<float>();
  a.walk = g.span;
  a.row_blocks = max_blocks;
  a.scale = 1.0F / std::sqrt(static_cast<float>(kHd));
  a.sink = sink.as<float>();
  LadderArgs small = a, wave = a;
  small.stride = 32;
  wave.stride = max_blocks;
  small.passes = wave.passes = 20000;
  std::printf("the ladder: the plan's tile (64 x 32 overlapped), grid %u x %u, a CTA's walk %d stages (%d rows, %d "
              "blocks); median of %d; the products alone 4,096 cycles a stage\n",
              grid.x, grid.y, g.span, rows, max_blocks, b.replays);
  constexpr int E = kLadderEpilogue, B = kLadderBarrier, C = kLadderCopy, W = kLadderWave, Q = kLadderQueries,
                L = kLadderLateCopy;
  const LadderTime none = ladder_case<0>(b, small, grid, 1, clocks);
  const double base = none.cta_cycles;
  ladder_line("products (fragments from shared memory)", none, base);
  ladder_line("+ reset, epilogue, stores", ladder_case<E>(b, small, grid, 1, clocks), base);
  ladder_line("+ barrier", ladder_case<B>(b, small, grid, 1, clocks), base);
  ladder_line("+ reset, epilogue, stores + barrier", ladder_case<E | B>(b, small, grid, 1, clocks), base);
  ladder_line("+ reset, epilogue, stores + barrier + copy", ladder_case<E | B | C>(b, small, grid, 1, clocks), base);
  ladder_line("all, the wave's geometry", ladder_case<E | B | C | W>(b, wave, grid, 1, clocks), base);
  ladder_line("all, the wave's geometry, the copy late", ladder_case<E | B | C | W | L>(b, wave, grid, 1, clocks), base);
  LadderArgs walk = wave;
  walk.passes = g.span;
  constexpr int kLaunches = 20;
  const LadderTime one = ladder_case<E | B | C | W | Q>(b, walk, grid, kLaunches, clocks);
  ladder_line("all + the queries' prologue, the kernel's walk", one, base);
  ladder_line("the same, the copy late", ladder_case<E | B | C | W | Q | L>(b, walk, grid, kLaunches, clocks), base);
  // The kernel itself on the wave the ladder mirrors, timed as the short rungs (its cycles at their clock).
  std::vector<float> times;
  for (int r = 0; r < b.replays + 1; ++r) {
    MOE_CUDA(cudaEventRecord(b.t0, b.stream));
    for (int l = 0; l < kLaunches; ++l) {
      IX_OK(ix::score(b.g, b.paged, batch, 0, rows, q, max_blocks, b.scores.as<float>(), max_blocks, b.stream, kTile));
    }
    MOE_CUDA(cudaEventRecord(b.t1, b.stream));
    MOE_CUDA(cudaEventSynchronize(b.t1));
    float ms = 0.0F;
    MOE_CUDA(cudaEventElapsedTime(&ms, b.t0, b.t1));
    if (r > 0) times.push_back(ms);
  }
  std::sort(times.begin(), times.end());
  const double us = 1e3 * times[times.size() / 2] / kLaunches;
  std::printf("  %-44s %6s                     | launch %9.1f us, %6.0f cycles a stage at the walk's %5.0f MHz\n",
              "score_mma_kernel, the plan's tile", "", us, us * one.mhz / g.span, one.mhz);
}

void pipe_session(Bench &b, int sms) {
  DeviceBytes sink(512 * 4), clocks(16);
  std::printf("tensor pipe, the prompt score's MMA stream without its memory: %d CTAs (one an SM), median of %d\n", sms,
              b.replays);
  pipe_case<0, 8>(b, sms, sink, clocks);
  pipe_case<0, 16>(b, sms, sink, clocks);
  pipe_case<1, 8>(b, sms, sink, clocks);
  pipe_case<1, 16>(b, sms, sink, clocks);
  pipe_case<2, 8>(b, sms, sink, clocks);
  pipe_case<2, 16>(b, sms, sink, clocks);
  ladder_session(b);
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
  if (argc > 2 && std::string(argv[2]) == "pipe") {
    pipe_session(b, prop.multiProcessorCount);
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
