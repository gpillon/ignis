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
//   switches  both are on unless switched off;
//   verify    a verify round's pass graph gates every column's rows on a block of the widest
//             call's and hands back its accept, its commit graph the next drafts, each under its
//             own word.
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

  // verify: a verify round's two graphs on a block of the widest call's rows. The pass's gate over
  // every column's rows delivered while it waits, then its accept (the licensed tokens, the accepted
  // counts) under its own word; the commit's drafts under `drawn`. Each comes back through mapped
  // memory, the round's own; an accept never stands for the drafts, nor the reverse.
  {
    using ignis::flash_next::kGateMaxRows;
    constexpr uint32_t kRows = kGateMaxRows;
    constexpr uint32_t kVerifyLanes = 8;
    constexpr uint32_t kDrafts = 24;
    const std::size_t bytes = kRows * kLaneBytes;
    NgramGate wide;
    check(wide.prepare(kRows, kLaneBytes, &error) == 0, "verify: a block of the widest call's rows: " + error);
    NgramGate too_wide;
    check(too_wide.prepare(kRows + 1, kLaneBytes, &error) != 0, "verify: a block past the widest call is refused");
    unsigned char *vrows = nullptr;
    unsigned char *vseen = nullptr;
    int32_t *licensed = nullptr;
    int32_t *accepted = nullptr;
    int32_t *drafts = nullptr;
    CUDA_OK(cudaMalloc(&vrows, bytes));
    CUDA_OK(cudaMalloc(&vseen, bytes));
    CUDA_OK(cudaMalloc(&licensed, kRows * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&accepted, kVerifyLanes * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&drafts, kDrafts * sizeof(int32_t)));
    check(wide.publish_accept(licensed, kRows, accepted, kVerifyLanes, stream) == 0 &&
              wide.publish_drafts(drafts, kDrafts, stream) == 0,
          "verify: unarmed hand-backs are no-ops");

    cudaGraph_t pass_graph = nullptr, commit_graph = nullptr;
    cudaGraphExec_t pass = nullptr, commit = nullptr;
    CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    wide.arm(true, true);
    check(wide.wait(vrows, kRows, stream) == 0, std::string("verify: the pass's gate: ") + ignis::flash_next::ngram_gate_error());
    consume<<<1, 256, 0, stream>>>(vrows, vseen, static_cast<uint32_t>(bytes));
    check(wide.publish_accept(licensed, kRows + 1, accepted, kVerifyLanes, stream) != 0,
          "verify: an accept past the block's licensed tokens is refused");
    check(wide.publish_accept(licensed, kRows, accepted, kVerifyLanes, stream) == 0,
          std::string("verify: the pass's accept: ") + ignis::flash_next::ngram_gate_error());
    wide.disarm();
    CUDA_OK(cudaStreamEndCapture(stream, &pass_graph));
    CUDA_OK(cudaGraphInstantiate(&pass, pass_graph, 0));
    CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    wide.arm(false, true);
    check(wide.publish_drafts(drafts, kRows + 1, stream) != 0, "verify: drafts past the block's are refused");
    check(wide.publish_drafts(drafts, kDrafts, stream) == 0,
          std::string("verify: the commit's drafts: ") + ignis::flash_next::ngram_gate_error());
    wide.disarm();
    CUDA_OK(cudaStreamEndCapture(stream, &commit_graph));
    CUDA_OK(cudaGraphInstantiate(&commit, commit_graph, 0));
    wide.set_verify_captured(true, true);
    check(wide.verify_gated() && wide.verify_publishes() && !wide.gated() && !wide.publishes(),
          "verify: the verify graphs hold both, the decode graphs neither");

    for (uint32_t round = 1; round <= 3; ++round) {
      const std::string at = "verify round " + std::to_string(round);
      std::vector<int32_t> host_licensed(kRows), host_accepted(kVerifyLanes), host_drafts(kDrafts);
      for (uint32_t i = 0; i < kRows; ++i) host_licensed[i] = static_cast<int32_t>(100'000 * round + i);
      for (uint32_t i = 0; i < kVerifyLanes; ++i) host_accepted[i] = static_cast<int32_t>((round + i) % 3);
      for (uint32_t i = 0; i < kDrafts; ++i) host_drafts[i] = static_cast<int32_t>(200'000 * round + i);
      std::vector<unsigned char> host_rows(bytes);
      for (std::size_t i = 0; i < bytes; ++i) host_rows[i] = static_cast<unsigned char>((i * 17 + round * 29) % 253);
      CUDA_OK(cudaMemcpyAsync(licensed, host_licensed.data(), kRows * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_OK(cudaMemcpyAsync(accepted, host_accepted.data(), kVerifyLanes * sizeof(int32_t), cudaMemcpyHostToDevice,
                              stream));
      CUDA_OK(cudaMemcpyAsync(drafts, host_drafts.data(), kDrafts * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_OK(cudaMemsetAsync(vseen, 0xAB, bytes, stream));
      const uint64_t ticket = wide.begin(kSecond);
      CUDA_OK(cudaGraphLaunch(pass, stream));
      (void)cudaStreamQuery(stream);
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
      std::memcpy(wide.rows(), host_rows.data(), bytes);
      wide.deliver(ticket);
      std::string why;
      check(wide.await_accepted(ticket, stream, &why) == 0, at + ": the pass's accept came back: " + why);
      check(std::vector<int32_t>(wide.licensed(), wide.licensed() + kRows) == host_licensed,
            at + ": the licensed tokens are the round's");
      check(std::vector<int32_t>(wide.accepted(), wide.accepted() + kVerifyLanes) == host_accepted,
            at + ": the accepted counts are the round's");
      check(wide.refusal(ticket).empty(), at + ": the gate passed: " + wide.refusal(ticket));
      CUDA_OK(cudaGraphLaunch(commit, stream));
      (void)cudaStreamQuery(stream);
      check(wide.await_drawn(ticket, stream, &why) == 0, at + ": the commit's drafts came back: " + why);
      check(std::vector<int32_t>(wide.drafts(), wide.drafts() + kDrafts) == host_drafts, at + ": the drafts are the round's");
      CUDA_OK(cudaStreamSynchronize(stream));
      std::vector<unsigned char> got(bytes);
      CUDA_OK(cudaMemcpy(got.data(), vseen, bytes, cudaMemcpyDeviceToHost));
      check(got == host_rows, at + ": the pass read every column's delivered rows");
    }
    // A pass that publishes no accept (a commit alone here) is never taken for one: the wait sees
    // the stream drain without its ticket and fails.
    {
      const uint64_t ticket = wide.begin(kSecond);
      CUDA_OK(cudaGraphLaunch(commit, stream));
      std::string why;
      check(wide.await_accepted(ticket, stream, &why) != 0 && why.find("accept") != std::string::npos,
            "verify: a graph that hands back no accept fails the accept's wait: " + why);
      CUDA_OK(cudaStreamSynchronize(stream));
    }
    CUDA_OK(cudaGraphExecDestroy(pass));
    CUDA_OK(cudaGraphExecDestroy(commit));
    CUDA_OK(cudaGraphDestroy(pass_graph));
    CUDA_OK(cudaGraphDestroy(commit_graph));
    CUDA_OK(cudaFree(drafts));
    CUDA_OK(cudaFree(accepted));
    CUDA_OK(cudaFree(licensed));
    CUDA_OK(cudaFree(vseen));
    CUDA_OK(cudaFree(vrows));
  }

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
