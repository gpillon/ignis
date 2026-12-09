// GitHub #860 -- OURS: expert residency's split step joins the last step's lookahead in two. The
// next step's resolve waits for the last step's prefetch placement only (the tables it reads), so
// it runs beside the prefetch copy; its relocation and demand copies, and so the expert op after
// them, wait for that copy.
//   - captured: a layer-0 split step (its prefetch half on the stream it forks) and a layer-1 step:
//     layer 1's resolve depends on layer 0's placement and not on its prefetch copy, and layer 1's
//     demand copy depends on that copy;
//   - eager, the same two steps with copies slow enough to still run when layer 1's resolve does
//     (1 MiB records, one copy block): layer 1 selects two of the experts layer 0 prefetched (four
//     prefetch hits), and a kernel reading the selected records through the slot table, launched
//     on the stream right after the step, reads every one's own bytes; once the stream is done,
//     every prefetched projection holds its own bytes (none was left uncopied);
//   - the lookahead's ranking from logits (rank_lookahead, one block a row since #860), seen in the
//     order a whole step prefetches: by BF16 value, -0 and +0 tied, a NaN as -inf (the router's
//     rule), ties to the lower id; and at two rows and a width below the experts, each row's ranking
//     cut at the width, taken place by place across the rows, a repeat kept where it first appears.
// Same no-SKIP_RETURN_CODE rule as every GPU test here (ADR 0006).

#include "ignis_residency.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

#define CUDA_OK(expr)                                                                            \
  do {                                                                                           \
    const cudaError_t status_ = (expr);                                                          \
    if (status_ != cudaSuccess) {                                                                \
      std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #expr,                         \
                   cudaGetErrorString(status_));                                                 \
      std::exit(1);                                                                              \
    }                                                                                            \
  } while (0)

#define RES_OK(expr)                                                                             \
  do {                                                                                           \
    if ((expr) != 0) {                                                                           \
      std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #expr,                         \
                   ignis_residency_last_error());                                                \
      std::exit(1);                                                                              \
    }                                                                                            \
  } while (0)

int g_failures = 0;

void check(bool ok, const std::string &what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_failures;
  }
}

constexpr uint32_t kLayers = 2;
constexpr uint32_t kExperts = 8;
constexpr uint32_t kTopK = 2;
constexpr uint32_t kWidth = 4;
constexpr uint64_t kRecord = 1ull << 20;

// Word `w` of key `key`'s record.
uint32_t word(uint32_t key, uint64_t w) { return (key + 1) * 2654435761u ^ static_cast<uint32_t>(w); }

// The expert op's read: block i copies selected projection i's record, through the slot table,
// into `out` (all ones for an ABSENT entry).
__global__ void read_selected(const ignis_moe_slot *table, const int32_t *ids, uint32_t n, uint4 *out) {
  const uint32_t i = blockIdx.x;
  if (i >= 2 * n) return;
  const uint32_t key = 2 * static_cast<uint32_t>(ids[i / 2]) + (i & 1);
  const uint4 *src = static_cast<const uint4 *>(table[key].record);
  uint4 *dst = out + static_cast<uint64_t>(i) * (kRecord / 16);
  for (uint64_t v = threadIdx.x; v < kRecord / 16; v += blockDim.x) {
    dst[v] = src != nullptr ? src[v] : make_uint4(~0u, ~0u, ~0u, ~0u);
  }
}

// Whether `bytes` are key `key`'s record.
bool holds(const std::vector<uint32_t> &bytes, uint64_t at, uint32_t key) {
  for (uint64_t w = 0; w < kRecord / 4; ++w) {
    if (bytes[at + w] != word(key, w)) return false;
  }
  return true;
}

// The kernel nodes of `graph` by name, and which reaches which along its edges.
struct Graph {
  std::vector<std::string> name;
  std::vector<std::vector<bool>> reaches;  // [from][to]
};

Graph read_graph(cudaGraph_t graph) {
  std::size_t count = 0;
  CUDA_OK(cudaGraphGetNodes(graph, nullptr, &count));
  std::vector<cudaGraphNode_t> nodes(count);
  CUDA_OK(cudaGraphGetNodes(graph, nodes.data(), &count));
  Graph g;
  for (cudaGraphNode_t node : nodes) {
    cudaGraphNodeType type;
    CUDA_OK(cudaGraphNodeGetType(node, &type));
    std::string name = "(not a kernel)";
    if (type == cudaGraphNodeTypeKernel) {
      cudaKernelNodeParams params{};
      CUDA_OK(cudaGraphKernelNodeGetParams(node, &params));
      const char *n = nullptr;
      CUDA_OK(cudaFuncGetName(&n, params.func));
      name = n;
    }
    g.name.push_back(name);
  }
  std::size_t edges = 0;
  CUDA_OK(cudaGraphGetEdges(graph, nullptr, nullptr, nullptr, &edges));
  std::vector<cudaGraphNode_t> from(edges), to(edges);
  std::vector<cudaGraphEdgeData> data(edges);
  CUDA_OK(cudaGraphGetEdges(graph, from.data(), to.data(), data.data(), &edges));
  const auto at = [&](cudaGraphNode_t n) {
    for (std::size_t i = 0; i < count; ++i) {
      if (nodes[i] == n) return i;
    }
    std::fprintf(stderr, "an edge names a node the graph does not list\n");
    std::exit(1);
  };
  g.reaches.assign(count, std::vector<bool>(count, false));
  for (std::size_t e = 0; e < edges; ++e) g.reaches[at(from[e])][at(to[e])] = true;
  for (std::size_t k = 0; k < count; ++k) {
    for (std::size_t i = 0; i < count; ++i) {
      if (!g.reaches[i][k]) continue;
      for (std::size_t j = 0; j < count; ++j) {
        if (g.reaches[k][j]) g.reaches[i][j] = true;
      }
    }
  }
  return g;
}

// The nodes whose kernel's name holds `part` and not `unless` (empty: no exclusion).
std::vector<std::size_t> named(const Graph &g, const char *part, const char *unless = "") {
  std::vector<std::size_t> out;
  for (std::size_t i = 0; i < g.name.size(); ++i) {
    if (g.name[i].find(part) != std::string::npos && (*unless == 0 || g.name[i].find(unless) == std::string::npos)) {
      out.push_back(i);
    }
  }
  return out;
}

}  // namespace

int main() {
  CUDA_OK(cudaSetDevice(0));
  ignis_residency_desc desc{};
  desc.layers = kLayers;
  desc.experts = kExperts;
  for (int c = 0; c < IGNIS_RESIDENCY_CLASSES; ++c) desc.record_bytes[c] = kRecord;
  desc.capacity[0] = desc.capacity[4] = 16;  // every projection of both layers: nothing evicts
  desc.max_tokens = 1;
  desc.lookahead_width = kWidth;
  desc.top_k = kTopK;
  desc.prefetch_budget_one_row_bytes = IGNIS_RESIDENCY_NO_BUDGET;
  desc.staging_half_bytes = 2ull * kExperts * kRecord;
  desc.host_pool_bytes = static_cast<uint64_t>(kLayers) * 2 * kExperts * kRecord;
  desc.copy_blocks = 1;  // slow copies: the prefetch copy still runs when layer 1's resolve does
  desc.report = 1;
  const uint32_t keys = kLayers * 2 * kExperts;
  const std::vector<uint8_t> k2(keys, 4);
  std::vector<uint64_t> offsets(keys);
  for (uint32_t i = 0; i < keys; ++i) offsets[i] = i * kRecord;
  ignis_residency *r = nullptr;
  RES_OK(ignis_residency_create(&desc, k2.data(), offsets.data(), &r));
  auto *host = static_cast<uint32_t *>(ignis_residency_host_pool(r));
  for (uint32_t key = 0; key < keys; ++key) {
    for (uint64_t w = 0; w < kRecord / 4; ++w) host[key * (kRecord / 4) + w] = word(key, w);
  }

  cudaStream_t stream;
  CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  int32_t *d_ids0 = nullptr, *d_ids1 = nullptr, *d_look = nullptr;
  uint4 *d_out = nullptr;
  const int32_t ids0[kTopK] = {0, 1}, ids1[kTopK] = {2, 5}, look[kWidth] = {2, 3, 4, 5};
  CUDA_OK(cudaMalloc(&d_ids0, sizeof(ids0)));
  CUDA_OK(cudaMalloc(&d_ids1, sizeof(ids1)));
  CUDA_OK(cudaMalloc(&d_look, sizeof(look)));
  CUDA_OK(cudaMalloc(&d_out, 2 * kTopK * kRecord));
  CUDA_OK(cudaMemcpy(d_ids0, ids0, sizeof(ids0), cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(d_ids1, ids1, sizeof(ids1), cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(d_look, look, sizeof(look), cudaMemcpyHostToDevice));
  CUDA_OK(cudaDeviceSynchronize());

  // The two steps: layer 0 split, its prefetch half ranked on the stream it forks; layer 1 whole
  // (the last layer looks ahead at nothing).
  const auto steps = [&]() {
    void *side = nullptr;
    RES_OK(ignis_residency_step_demand(r, 0, IGNIS_RESIDENCY_DECODE, d_ids0, 1, stream, &side));
    check(side != nullptr, "layer 0's step forks its lookahead branch");
    RES_OK(ignis_residency_step_prefetch_ranked(r, d_look, 1, kWidth));
    RES_OK(ignis_residency_step_demand(r, 1, IGNIS_RESIDENCY_DECODE, d_ids1, 1, stream, nullptr));
  };

  // Eager, from a cold cache: layer 0 misses its two experts and prefetches four of layer 1's.
  steps();
  read_selected<<<2 * kTopK, 256, 0, stream>>>(ignis_residency_slot_table(r, 1), d_ids1, kTopK, d_out);
  CUDA_OK(cudaGetLastError());
  CUDA_OK(cudaStreamSynchronize(stream));
  {
    std::vector<uint32_t> out(2 * kTopK * kRecord / 4);
    CUDA_OK(cudaMemcpy(out.data(), d_out, 2 * kTopK * kRecord, cudaMemcpyDeviceToHost));
    for (uint32_t i = 0; i < 2 * kTopK; ++i) {
      const uint32_t key = 2 * kExperts + 2 * static_cast<uint32_t>(ids1[i / 2]) + (i & 1);
      check(holds(out, static_cast<uint64_t>(i) * (kRecord / 4), key),
            "the expert op after layer 1's step reads key " + std::to_string(key) + "'s own record");
    }
    ignis_residency_report head{};
    std::vector<uint32_t> entries(static_cast<std::size_t>(IGNIS_RESIDENCY_LISTS) * 4 * kExperts);
    RES_OK(ignis_residency_last_report(r, 1, &head, entries.data(), 4 * kExperts));
    check(head.status == 0 && head.count[1] == 2 * kTopK && head.count[2] == 0,
          "layer 1's selection is four prefetch hits and no miss (got " + std::to_string(head.count[1]) + " and " +
              std::to_string(head.count[2]) + ")");
    std::vector<ignis_moe_slot> table(2 * kExperts);
    CUDA_OK(cudaMemcpy(table.data(), ignis_residency_slot_table(r, 1), table.size() * sizeof(ignis_moe_slot),
                       cudaMemcpyDeviceToHost));
    std::vector<uint32_t> record(kRecord / 4);
    for (int32_t e : look) {
      for (uint32_t j = 0; j < 2; ++j) {
        const uint32_t key = 2 * kExperts + 2 * static_cast<uint32_t>(e) + j;
        const ignis_moe_slot &slot = table[key - 2 * kExperts];
        check(slot.record != nullptr, "prefetched key " + std::to_string(key) + " is resident");
        if (slot.record == nullptr) continue;
        CUDA_OK(cudaMemcpy(record.data(), slot.record, kRecord, cudaMemcpyDeviceToHost));
        check(holds(record, 0, key), "prefetched key " + std::to_string(key) + " holds its own record");
      }
    }
  }

  // Captured: the same two steps, as a decode round's graph holds them.
  {
    cudaGraph_t graph = nullptr;
    CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    steps();
    CUDA_OK(cudaStreamEndCapture(stream, &graph));
    const Graph g = read_graph(graph);
    CUDA_OK(cudaGraphDestroy(graph));
    const auto resolves = named(g, "resolve_demand"), placements = named(g, "resolve_prefetch");
    const auto copies = named(g, "copy_jobs", "copy_jobs_timed"), timed = named(g, "copy_jobs_timed");
    check(resolves.size() == 2 && placements.size() == 1 && copies.size() == 1 && timed.size() == 2,
          "the graph holds two resolves, a placement, a prefetch copy and two demand copies (got " +
              std::to_string(resolves.size()) + ", " + std::to_string(placements.size()) + ", " +
              std::to_string(copies.size()) + ", " + std::to_string(timed.size()) + ")");
    if (g_failures == 0) {
      const std::size_t first = g.reaches[resolves[0]][resolves[1]] ? resolves[0] : resolves[1];
      const std::size_t second = first == resolves[0] ? resolves[1] : resolves[0];
      const std::size_t demand = g.reaches[second][timed[0]] ? timed[0] : timed[1];
      check(g.reaches[first][second], "layer 1's resolve follows layer 0's");
      check(g.reaches[placements[0]][second], "layer 1's resolve waits for layer 0's prefetch placement");
      check(!g.reaches[copies[0]][second], "layer 1's resolve does not wait for layer 0's prefetch copy");
      check(g.reaches[second][demand] && g.reaches[copies[0]][demand],
            "layer 1's demand copy follows its resolve and layer 0's prefetch copy");
    }
  }

  // The ranking: a whole step of layer 0 on a fresh residency looking at all eight experts of
  // layer 1, which it prefetches in rank order, both projections of each.
  {
    ignis_residency_desc wide = desc;
    wide.lookahead_width = kExperts;
    ignis_residency *w = nullptr;
    RES_OK(ignis_residency_create(&wide, k2.data(), offsets.data(), &w));
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    const float logits[kExperts] = {nan, 1.0F, -0.0F, 0.0F, 2.0F, 1.0F, -inf, -1.0F};
    // 2; 1 and 1 (by id); -0 and +0 (by id); -1; then NaN and -inf, both -inf (by id).
    const int32_t want[kExperts] = {4, 1, 5, 2, 3, 7, 0, 6};
    float *d_logits = nullptr;
    CUDA_OK(cudaMalloc(&d_logits, sizeof(logits)));
    CUDA_OK(cudaMemcpy(d_logits, logits, sizeof(logits), cudaMemcpyHostToDevice));
    CUDA_OK(cudaDeviceSynchronize());
    RES_OK(ignis_residency_step(w, 0, IGNIS_RESIDENCY_DECODE, d_ids0, 1, d_logits, stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    ignis_residency_report head{};
    std::vector<uint32_t> entries(static_cast<std::size_t>(IGNIS_RESIDENCY_LISTS) * 4 * kExperts);
    RES_OK(ignis_residency_last_report(w, 0, &head, entries.data(), 4 * kExperts));
    std::string got;
    bool ordered = head.count[4] == 2 * kExperts;
    for (uint32_t i = 0; i < head.count[4] && i < 2 * kExperts; ++i) {
      const uint32_t key = entries[4 * 4 * kExperts + i];
      const uint32_t want_key = 2 * kExperts + 2 * static_cast<uint32_t>(want[i / 2]) + (i & 1);
      ordered = ordered && key == want_key;
      if ((i & 1) == 0) got += std::to_string((key - 2 * kExperts) / 2) + " ";
    }
    check(ordered, "the lookahead ranks 4 1 5 2 3 7 0 6 (the NaN as -inf, -0 and +0 tied by id); got " + got);
    ignis_residency_free(w);
    CUDA_OK(cudaFree(d_logits));
  }

  // Two rows at a width of 3 of the 8 experts: each row's own top 3 at its own offset, the rest
  // cut, prefetched place by place across the rows (row 0's first, row 1's first, row 0's second,
  // ...), a repeat kept where it first appears.
  {
    ignis_residency_desc two = desc;
    two.max_tokens = 2;
    two.lookahead_width = 3;
    ignis_residency *w = nullptr;
    RES_OK(ignis_residency_create(&two, k2.data(), offsets.data(), &w));
    const float logits[2 * kExperts] = {
        0.0F, 5.0F, 1.0F, 4.0F, 2.0F, 3.0F, 0.0F, 0.0F,   // row 0: 1 3 5, then 4 2 ...
        6.0F, 0.0F, 0.0F, 5.0F, 0.0F, 0.0F, 0.0F, 4.0F};  // row 1: 0 3 7, then 1 2 ...
    const int32_t ids2[2 * kTopK] = {0, 1, 0, 1};
    // Place 0: 1, 0; place 1: 3, 3 (kept at row 0's); place 2: 5, 7.
    const int32_t want[5] = {1, 0, 3, 5, 7};
    float *d_logits = nullptr;
    int32_t *d_ids2 = nullptr;
    CUDA_OK(cudaMalloc(&d_logits, sizeof(logits)));
    CUDA_OK(cudaMalloc(&d_ids2, sizeof(ids2)));
    CUDA_OK(cudaMemcpy(d_logits, logits, sizeof(logits), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_ids2, ids2, sizeof(ids2), cudaMemcpyHostToDevice));
    CUDA_OK(cudaDeviceSynchronize());
    RES_OK(ignis_residency_step(w, 0, IGNIS_RESIDENCY_DECODE, d_ids2, 2, d_logits, stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    ignis_residency_report head{};
    std::vector<uint32_t> entries(static_cast<std::size_t>(IGNIS_RESIDENCY_LISTS) * 4 * kExperts);
    RES_OK(ignis_residency_last_report(w, 0, &head, entries.data(), 4 * kExperts));
    std::string got;
    bool ordered = head.count[4] == 2 * 5;
    for (uint32_t i = 0; i < head.count[4] && i < 4 * kExperts; ++i) {
      const uint32_t key = entries[4 * 4 * kExperts + i];
      ordered = ordered && i < 2 * 5 && key == 2 * kExperts + 2 * static_cast<uint32_t>(want[i / 2]) + (i & 1);
      if ((i & 1) == 0) got += std::to_string((key - 2 * kExperts) / 2) + " ";
    }
    check(ordered, "two rows at a width of 3 prefetch 1 0 3 5 7; got " + got);
    ignis_residency_free(w);
    CUDA_OK(cudaFree(d_logits));
    CUDA_OK(cudaFree(d_ids2));
  }

  ignis_residency_free(r);
  CUDA_OK(cudaFree(d_ids0));
  CUDA_OK(cudaFree(d_ids1));
  CUDA_OK(cudaFree(d_look));
  CUDA_OK(cudaFree(d_out));
  CUDA_OK(cudaStreamDestroy(stream));
  if (g_failures != 0) {
    std::fprintf(stderr, "residency join: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("residency join: the next step's resolve beside the prefetch copy, its demand copy and op after it\n");
  return 0;
}
