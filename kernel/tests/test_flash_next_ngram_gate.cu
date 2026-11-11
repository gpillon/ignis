// A decode round's n-gram gate and mapped draw (kernel/src/flash_next/ngram_gate.h) -- OURS.
//
// A graph captured as a decode round holds them: the gate, a kernel that copies what the gate
// left in the device's rows (what the n-gram add reads), and the draw's hand-back. Replayed:
//   before    rows delivered before the launch reach the device byte for byte;
//   after     rows delivered while the graph waits on the device, a few milliseconds after its
//             launch, reach it byte for byte, and the drawn ids come back through mapped memory;
//   abort     an aborted ticket leaves the device zero rows -- never the previous round's -- and
//             the round's refusal says so;
//   timeout   rows later than the bound leave zero rows and a refusal naming the wait;
//   stale     a `ready` that holds the previous round's ticket never lets this round's gate pass;
//   recovery  a round after each of them passes again with its own rows;
//   switches  both are on unless switched off.
//
// ADR 0006 / docs/agents/testing.md: no SKIP_RETURN_CODE; a missing GPU fails.

#include "flash_next/ngram_gate.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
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

constexpr uint32_t kLanes = 3;
constexpr std::size_t kLaneBytes = 16 * 90;  // Flash-Next's 16 heads of 90-byte rows
constexpr std::size_t kBytes = kLanes * kLaneBytes;

// What the n-gram add would read: the device's rows after the gate, copied out.
__global__ void consume(const unsigned char *rows, unsigned char *seen, uint32_t bytes) {
  for (uint32_t i = threadIdx.x; i < bytes; i += blockDim.x) seen[i] = rows[i];
}

enum class Delivery { Before, After, Abort, Late, Stale };

struct Round {
  std::vector<unsigned char> seen;
  std::vector<int32_t> drawn;
  std::string refusal;
  bool published = false;
};

}  // namespace

int main() {
  using ignis::flash_next::NgramGate;
  using ignis::flash_next::round_switch;
  using ignis::flash_next::RoundSwitch;
  using ignis::flash_next::set_round_switch;

  int devices = 0;
  CUDA_OK(cudaGetDeviceCount(&devices));
  if (devices == 0) {
    std::fprintf(stderr, "FATAL: no CUDA device\n");
    return EXIT_FAILURE;
  }

  // switches
  {
    const char *gate_env = std::getenv("IGNIS_FN_NGRAM_GATE");
    const char *draw_env = std::getenv("IGNIS_FN_MAPPED_DRAW");
    if (gate_env == nullptr) check(round_switch(RoundSwitch::NgramGate), "switches: the gate is on by default");
    if (draw_env == nullptr) check(round_switch(RoundSwitch::MappedDraw), "switches: the mapped draw is on by default");
    set_round_switch(RoundSwitch::NgramGate, false);
    check(!round_switch(RoundSwitch::NgramGate), "switches: set off");
    set_round_switch(RoundSwitch::NgramGate, true);
    check(round_switch(RoundSwitch::NgramGate), "switches: set on");
  }

  cudaStream_t stream;
  CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  NgramGate gate;
  std::string error;
  check(gate.prepare(kLanes, kLaneBytes, &error) == 0, "prepare: " + error);
  check(gate.prepare(kLanes, kLaneBytes + 16, &error) != 0, "prepare: a second block of another shape is refused");
  unsigned char *rows = nullptr;
  unsigned char *seen = nullptr;
  int32_t *ids = nullptr;
  CUDA_OK(cudaMalloc(&rows, kBytes));
  CUDA_OK(cudaMalloc(&seen, kBytes));
  CUDA_OK(cudaMalloc(&ids, kLanes * sizeof(int32_t)));

  // An unarmed gate enqueues nothing: outside a capture its calls are no-ops.
  check(gate.wait(rows, kLanes, stream) == 0 && gate.publish(ids, kLanes, stream) == 0, "unarmed: no-ops");

  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  gate.arm(true, true);
  check(gate.wait(rows, kLanes, stream) == 0, std::string("capture: the gate: ") + ignis::flash_next::ngram_gate_error());
  consume<<<1, 256, 0, stream>>>(rows, seen, static_cast<uint32_t>(kBytes));
  check(gate.publish(ids, kLanes, stream) == 0, std::string("capture: the draw: ") + ignis::flash_next::ngram_gate_error());
  gate.disarm();
  CUDA_OK(cudaStreamEndCapture(stream, &graph));
  CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));
  gate.set_captured(true, true);
  check(gate.gated() && gate.publishes(), "capture: the graph holds both");

  uint32_t round_index = 0;
  const auto run = [&](Delivery delivery, const std::vector<unsigned char> &host_rows, uint64_t wait_nanos) {
    ++round_index;
    std::vector<int32_t> host_ids(kLanes);
    for (uint32_t i = 0; i < kLanes; ++i) host_ids[i] = static_cast<int32_t>(1000 * round_index + i);
    CUDA_OK(cudaMemcpyAsync(ids, host_ids.data(), kLanes * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemsetAsync(seen, 0xAB, kBytes, stream));
    const uint64_t ticket = gate.begin(wait_nanos);
    if (delivery == Delivery::Before) {
      std::memcpy(gate.rows(), host_rows.data(), kBytes);
      gate.deliver(ticket);
    }
    CUDA_OK(cudaGraphLaunch(exec, stream));
    (void)cudaStreamQuery(stream);
    switch (delivery) {
      case Delivery::Before:
        break;
      case Delivery::After:
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        std::memcpy(gate.rows(), host_rows.data(), kBytes);
        gate.deliver(ticket);
        break;
      case Delivery::Abort:
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        // Rows of the abort's round sit in the block: the gate must still not take them.
        std::memcpy(gate.rows(), host_rows.data(), kBytes);
        gate.abort(ticket);
        break;
      case Delivery::Late:
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        std::memcpy(gate.rows(), host_rows.data(), kBytes);
        gate.deliver(ticket);
        break;
      case Delivery::Stale:
        std::memcpy(gate.rows(), host_rows.data(), kBytes);
        gate.deliver(ticket - 1);
        break;
    }
    Round round;
    std::string why;
    round.published = gate.await_drawn(ticket, stream, &why) == 0;
    if (round.published) round.drawn.assign(gate.drawn_ids(), gate.drawn_ids() + kLanes);
    CUDA_OK(cudaStreamSynchronize(stream));
    round.seen.resize(kBytes);
    CUDA_OK(cudaMemcpy(round.seen.data(), seen, kBytes, cudaMemcpyDeviceToHost));
    round.refusal = gate.refusal(ticket);
    check(round.published, "round " + std::to_string(round_index) + ": the draws came back: " + why);
    check(round.drawn == host_ids, "round " + std::to_string(round_index) + ": the drawn ids are the round's");
    return round;
  };
  const auto pattern = [](uint32_t seed) {
    std::vector<unsigned char> bytes(kBytes);
    for (std::size_t i = 0; i < kBytes; ++i) bytes[i] = static_cast<unsigned char>((i * 131 + seed * 7 + 1) % 251);
    return bytes;
  };
  const std::vector<unsigned char> zeros(kBytes, 0);
  constexpr uint64_t kSecond = 1'000'000'000;

  // before, after
  {
    const auto a = pattern(1);
    const Round before = run(Delivery::Before, a, kSecond);
    check(before.seen == a, "before: the device read the delivered rows");
    check(before.refusal.empty(), "before: passed: " + before.refusal);
    const auto b = pattern(2);
    const Round after = run(Delivery::After, b, kSecond);
    check(after.seen == b, "after: the device read the rows delivered while it waited");
    check(after.refusal.empty(), "after: passed: " + after.refusal);
  }
  // abort, then recovery
  {
    const Round aborted = run(Delivery::Abort, pattern(3), kSecond);
    check(aborted.seen == zeros, "abort: the device read zero rows, not the last round's nor the block's");
    check(aborted.refusal.find("failed") != std::string::npos, "abort: refused: " + aborted.refusal);
    const auto c = pattern(4);
    const Round next = run(Delivery::After, c, kSecond);
    check(next.seen == c && next.refusal.empty(), "abort: the round after passes with its own rows");
  }
  // timeout, then recovery
  {
    const Round late = run(Delivery::Late, pattern(5), 2'000'000);
    check(late.seen == zeros, "timeout: rows later than the bound leave zero rows");
    check(late.refusal.find("did not reach") != std::string::npos, "timeout: refused: " + late.refusal);
    const auto d = pattern(6);
    const Round next = run(Delivery::After, d, kSecond);
    check(next.seen == d && next.refusal.empty(), "timeout: the round after passes with its own rows");
  }
  // stale, then recovery
  {
    const Round stale = run(Delivery::Stale, pattern(7), 5'000'000);
    check(stale.seen == zeros, "stale: the previous round's ticket never passes this round's gate");
    check(!stale.refusal.empty(), "stale: refused");
    const auto e = pattern(8);
    const Round next = run(Delivery::Before, e, kSecond);
    check(next.seen == e && next.refusal.empty(), "stale: the round after passes with its own rows");
  }

  CUDA_OK(cudaGraphExecDestroy(exec));
  CUDA_OK(cudaGraphDestroy(graph));
  CUDA_OK(cudaFree(ids));
  CUDA_OK(cudaFree(seen));
  CUDA_OK(cudaFree(rows));
  CUDA_OK(cudaStreamDestroy(stream));
  if (g_failed != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", g_failed);
    return EXIT_FAILURE;
  }
  std::printf("ngram gate: ok\n");
  return EXIT_SUCCESS;
}
