// GitHub #829: the chance a DFlash2 drafter states for each draft (kernel/src/flash_next/draft_chance.cu)
// -- OURS, not vendored.
//
// - Each draft's chance is its candidate's softmax share among the scores after the candidate the
//   walk took before it: 1 with no rival, 1/16 where 16 tie, 0 where no score is finite.
// - The walk is found again by its own rule (the first of the largest score), so a lane's chances
//   follow its own path through the lattice, ties to the smaller index, lane by lane.
// - In a captured graph the call gives what it gives eagerly.
// - A call outside its shapes is refused.
//
// GPU test (ADR 0006): no SKIP_RETURN_CODE, a missing device fails.

#include "flash_next/draft_chance.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace dc = ignis::flash_next::draft_chance;

constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kNan = std::numeric_limits<float>::quiet_NaN();

namespace {

int failures = 0;

void check(bool ok, const std::string &what) {
  if (!ok) {
    std::printf("FAIL: %s\n", what.c_str());
    ++failures;
  }
}

#define CUDA_OK(call)                                                                      \
  do {                                                                                     \
    const cudaError_t err_ = (call);                                                       \
    if (err_ != cudaSuccess) {                                                             \
      std::printf("FAIL: %s: %s\n", #call, cudaGetErrorString(err_));                      \
      std::exit(1);                                                                        \
    }                                                                                      \
  } while (0)

// Scores [lanes][positions][top_k pred][top_k succ], every entry `fill`.
struct Lattice {
  int32_t top_k, positions, lanes;
  std::vector<float> scores;
  Lattice(int32_t k, int32_t p, int32_t l, float fill)
      : top_k(k), positions(p), lanes(l), scores(static_cast<std::size_t>(k) * k * p * l, fill) {}
  float *row(int32_t lane, int32_t position, int32_t pred) {
    return scores.data() + ((static_cast<std::size_t>(lane) * positions + position) * top_k + pred) * top_k;
  }
};

std::vector<float> chances_of(const Lattice &l, cudaStream_t stream, bool graph) {
  float *scores = nullptr;
  float *out = nullptr;
  const std::size_t count = static_cast<std::size_t>(l.lanes) * l.positions;
  CUDA_OK(cudaMalloc(&scores, l.scores.size() * sizeof(float)));
  CUDA_OK(cudaMalloc(&out, count * sizeof(float)));
  CUDA_OK(cudaMemcpy(scores, l.scores.data(), l.scores.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemset(out, 0xff, count * sizeof(float)));
  if (graph) {
    cudaGraph_t g = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    check(dc::chances(scores, l.top_k, l.positions, l.lanes, out, stream) == 0, "captured: the call");
    CUDA_OK(cudaStreamEndCapture(stream, &g));
    CUDA_OK(cudaGraphInstantiate(&exec, g, 0));
    CUDA_OK(cudaGraphLaunch(exec, stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    CUDA_OK(cudaGraphExecDestroy(exec));
    CUDA_OK(cudaGraphDestroy(g));
  } else {
    check(dc::chances(scores, l.top_k, l.positions, l.lanes, out, stream) == 0, "eager: the call");
    CUDA_OK(cudaStreamSynchronize(stream));
  }
  std::vector<float> host(count);
  CUDA_OK(cudaMemcpy(host.data(), out, count * sizeof(float), cudaMemcpyDeviceToHost));
  CUDA_OK(cudaFree(out));
  CUDA_OK(cudaFree(scores));
  return host;
}

bool near(float got, double want) { return std::fabs(static_cast<double>(got) - want) <= 1e-6 * std::fmax(1.0, want); }

}  // namespace

int main() {
  int devices = 0;
  CUDA_OK(cudaGetDeviceCount(&devices));
  cudaStream_t stream = nullptr;
  CUDA_OK(cudaStreamCreate(&stream));

  for (const bool graph : {false, true}) {
    const std::string how = graph ? "graph: " : "eager: ";
    // Two lanes of 4 candidates over 3 positions. Lane 0 walks 1 (a clear best) -> 0 (four ties,
    // the first) -> 0 (nothing finite); lane 1 walks 3 -> 2 -> 1. Every row a lane does not walk
    // through scores otherwise, so a chance read after the wrong predecessor shows.
    Lattice l(4, 3, 2, 7.0F);
    {
      float *r = l.row(0, 0, 0);  // position 0 follows the anchor: row 0
      r[0] = 0.0F; r[1] = 2.0F; r[2] = 1.0F; r[3] = -kInf;
      r = l.row(0, 1, 1);
      r[0] = 5.0F; r[1] = 5.0F; r[2] = 5.0F; r[3] = 5.0F;
      r = l.row(0, 2, 0);
      r[0] = -kInf; r[1] = -kInf; r[2] = kNan; r[3] = -kInf;
      r = l.row(1, 0, 0);
      r[0] = 1.0F; r[1] = 1.0F; r[2] = 1.0F; r[3] = 3.0F;
      r = l.row(1, 1, 3);
      r[0] = -1.0F; r[1] = 0.0F; r[2] = 4.0F; r[3] = kNan;
      r = l.row(1, 2, 2);
      r[0] = 0.0F; r[1] = 10.0F; r[2] = 0.0F; r[3] = 0.0F;
    }
    const std::vector<float> got = chances_of(l, stream, graph);
    // 1 / (e^-2 + 1 + e^-1): 0.665240955...
    check(near(got[0], 0.6652409557748218), how + "lane 0, a clear best: its softmax share, " + std::to_string(got[0]));
    check(near(got[1], 0.25), how + "lane 0, four ties after its own draft: a quarter, " + std::to_string(got[1]));
    check(got[2] == 0.0F, how + "lane 0, no finite score: no chance, " + std::to_string(got[2]));
    // 1 / (3 e^-2 + 1): 0.711235...
    check(near(got[3], 0.7112345942275939), how + "lane 1, position 0: " + std::to_string(got[3]));
    // 1 / (e^-5 + e^-4 + 1), the NaN taking no share: 0.975558...
    check(near(got[4], 0.9755587549443865), how + "lane 1, after its draft 3: " + std::to_string(got[4]));
    // 1 / (3 e^-10 + 1): 0.999863...
    check(near(got[5], 0.9998638187585689), how + "lane 1, after its draft 2: " + std::to_string(got[5]));

    // Sixteen candidates, all tied: a sixteenth each, along the first candidate.
    Lattice tied(16, 7, 1, 0.5F);
    const std::vector<float> ties = chances_of(tied, stream, graph);
    for (int32_t s = 0; s < 7; ++s) check(near(ties[s], 1.0 / 16.0), how + "16 ties at " + std::to_string(s));
  }

  float *dummy = nullptr;
  CUDA_OK(cudaMalloc(&dummy, 64 * sizeof(float)));
  check(dc::chances(dummy, 0, 1, 1, dummy, stream) != 0, "no candidate is refused");
  check(dc::chances(dummy, 33, 1, 1, dummy, stream) != 0, "more than 32 candidates are refused");
  check(dc::chances(dummy, 16, 0, 1, dummy, stream) == 0, "no position: nothing to do");
  CUDA_OK(cudaFree(dummy));
  CUDA_OK(cudaStreamDestroy(stream));
  if (failures == 0) std::printf("draft_chance: all checks passed on %d device(s)\n", devices);
  return failures == 0 ? 0 : 1;
}
