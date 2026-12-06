// A round's inputs taken by its graph from page-locked mapped memory (kernel/src/flash_next/
// round_inputs.h, GitHub #836) -- OURS.
//
// A graph captured with the take, then a kernel that reads what it wrote:
//   bytes     the buffers hold the block's segments byte for byte, each from its own offset, one
//             offset feeding two buffers as a round's positions do;
//   replay    the host rewrites the block between replays and each replay takes the new bytes,
//             never the previous replay's;
//   refusals  a segment of a size or offset not a multiple of 4, a seventeenth segment, a segment
//             past the block's end, and a take before the block exists are refused; an empty list
//             adds nothing.
//
// ADR 0006 / docs/agents/testing.md: no SKIP_RETURN_CODE; a missing GPU fails.

#include "flash_next/round_inputs.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_failed = 0;

void check(bool ok, const std::string &what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_failed;
  }
}

#define CUDA_OK(expr)                                                                            \
  do {                                                                                           \
    const cudaError_t status_ = (expr);                                                          \
    if (status_ != cudaSuccess) {                                                                \
      std::fprintf(stderr, "FATAL: %s: %s\n", #expr, cudaGetErrorString(status_));              \
      std::exit(EXIT_FAILURE);                                                                   \
    }                                                                                            \
  } while (0)

using ignis::flash_next::InputCopies;
using ignis::flash_next::MappedInputs;

// Three buffers as a round's: 40-byte configs, positions read twice, 1,440 bytes of rows.
constexpr std::size_t kConfigs = 40, kPositions = 16, kRows = 1440;
constexpr std::size_t kAtConfigs = 0, kAtPositions = 64, kAtRows = 128, kBlock = 2048;

void fill(unsigned char *block, uint32_t salt) {
  for (std::size_t i = 0; i < kBlock; ++i) block[i] = static_cast<unsigned char>((i * 131 + salt * 7919) & 0xff);
}

std::vector<unsigned char> read(const void *device, std::size_t bytes) {
  std::vector<unsigned char> out(bytes);
  CUDA_OK(cudaMemcpy(out.data(), device, bytes, cudaMemcpyDeviceToHost));
  return out;
}

bool same(const std::vector<unsigned char> &got, const unsigned char *want) {
  return std::memcmp(got.data(), want, got.size()) == 0;
}

}  // namespace

int main() {
  int devices = 0;
  CUDA_OK(cudaGetDeviceCount(&devices));
  CUDA_OK(cudaSetDevice(0));

  // refusals, before the block exists
  {
    MappedInputs none;
    InputCopies copies;
    std::string why;
    check(none.take(copies, nullptr, &why) != 0 && !why.empty(), "a take before the block exists is refused");
    check(!copies.add(nullptr, 2, 8), "an offset not a multiple of 4 is refused");
    check(!copies.add(nullptr, 0, 6), "a size not a multiple of 4 is refused");
    for (uint32_t i = 0; i < ignis::flash_next::kMaxInputSegments; ++i) copies.add(nullptr, 4 * i, 4);
    check(!copies.add(nullptr, 0, 4), "a seventeenth segment is refused");
  }

  MappedInputs inputs;
  std::string why;
  check(inputs.prepare(kBlock, &why) == 0 && inputs.ready(), "the block is made: " + why);
  check(inputs.prepare(kBlock / 2, &why) == 0 && inputs.bytes() == kBlock, "a smaller block keeps the one made");
  {
    InputCopies past;
    past.add(nullptr, kBlock - 4, 8);
    check(inputs.take(past, nullptr, &why) != 0, "a segment past the block's end is refused");
  }

  void *configs = nullptr, *positions = nullptr, *sampling_positions = nullptr, *rows = nullptr;
  CUDA_OK(cudaMalloc(&configs, kConfigs));
  CUDA_OK(cudaMalloc(&positions, kPositions));
  CUDA_OK(cudaMalloc(&sampling_positions, kPositions));
  CUDA_OK(cudaMalloc(&rows, kRows));
  InputCopies copies;
  check(copies.add(configs, kAtConfigs, kConfigs) && copies.add(sampling_positions, kAtPositions, kPositions) &&
            copies.add(rows, kAtRows, kRows) && copies.add(positions, kAtPositions, kPositions) &&
            copies.add(rows, kAtRows, 0) && copies.count == 4,
        "four segments, an empty one adding nothing");

  cudaStream_t stream = nullptr;
  CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  check(inputs.take(copies, stream, &why) == 0, "the take is captured: " + why);
  {
    InputCopies empty;
    check(inputs.take(empty, stream, &why) == 0, "an empty take adds nothing");
  }
  CUDA_OK(cudaStreamEndCapture(stream, &graph));
  std::size_t nodes = 0;
  CUDA_OK(cudaGraphGetNodes(graph, nullptr, &nodes));
  check(nodes == 1, "one kernel node, not " + std::to_string(nodes));
  CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));

  for (uint32_t replay = 0; replay < 3; ++replay) {
    fill(inputs.host(), replay + 1);
    CUDA_OK(cudaGraphLaunch(exec, stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    const unsigned char *block = inputs.host();
    const std::string at = " at replay " + std::to_string(replay);
    check(same(read(configs, kConfigs), block + kAtConfigs), "the configs" + at);
    check(same(read(positions, kPositions), block + kAtPositions), "the positions" + at);
    check(same(read(sampling_positions, kPositions), block + kAtPositions), "the sampling positions" + at);
    check(same(read(rows, kRows), block + kAtRows), "the rows" + at);
  }

  CUDA_OK(cudaGraphExecDestroy(exec));
  CUDA_OK(cudaGraphDestroy(graph));
  CUDA_OK(cudaStreamDestroy(stream));
  for (void *p : {configs, positions, sampling_positions, rows}) CUDA_OK(cudaFree(p));
  if (g_failed != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", g_failed);
    return EXIT_FAILURE;
  }
  std::printf("flash_next round inputs: all checks passed\n");
  return EXIT_SUCCESS;
}
