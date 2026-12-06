// A round's n-gram gate (kernel/src/flash_next/ngram_gate.h, GitHub #820) -- OURS.
//
// A graph captured as a round holds the gate and then a kernel that copies what the gate left in
// the device's rows (what the n-gram add reads). Replayed:
//   before    rows delivered before the launch reach the device byte for byte;
//   after     rows delivered while the graph waits on the device, a few milliseconds after its
//             launch, reach it byte for byte;
//   stall     rows delivered after many slices of the gate's wait -- a disk that stalled -- still
//             reach it byte for byte, the round passes, and nothing failed it;
//   watchdog  at the gate's own slice, rows delivered 3 s late -- past the 2 s after which Windows
//             resets a display card whose kernel runs on -- reach the device, the round passes and
//             the card stays up;
//   abort     an aborted ticket leaves the device zero rows -- never the previous round's -- and
//             the round's refusal says so;
//   stale     a `ready` that holds the previous round's ticket never lets this round's gate pass:
//             it waits on until the round's own rows come;
//   recovery  a round after each of them passes again with its own rows;
//   draws     each round's drawn ids come back through mapped memory, the round's own;
//   widest    a verify round's pass graph gates every column's rows on a block of the widest call's
//             and hands back its accept, its commit graph the next drafts, each under its own word;
//             a graph that hands back no accept fails the accept's wait;
//   outside   the gate is refused outside a capture, and an unarmed gate or hand-back adds nothing.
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

constexpr std::size_t kRowBytes = 16 * 90;  // Flash-Next's 16 heads of 90-byte rows a token

// What the n-gram add would read: the device's rows after the gate, copied out.
__global__ void consume(const unsigned char *rows, unsigned char *seen, uint32_t bytes) {
  for (uint32_t i = threadIdx.x; i < bytes; i += blockDim.x) seen[i] = rows[i];
}

enum class Delivery { Before, After, Stall, Watchdog, Abort, Stale };

std::vector<unsigned char> pattern(std::size_t bytes, uint32_t seed) {
  std::vector<unsigned char> out(bytes);
  for (std::size_t i = 0; i < bytes; ++i) out[i] = static_cast<unsigned char>((i * 131 + seed * 7 + 1) % 251);
  return out;
}

// A graph of `body` captured on `stream`, with the gate and its hand-backs armed as named.
template <class Body>
cudaGraphExec_t capture(ignis::flash_next::NgramGate &gate, bool with_gate, bool publish, cudaStream_t stream,
                        Body body) {
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  gate.arm(with_gate, publish);
  body();
  gate.disarm();
  CUDA_OK(cudaStreamEndCapture(stream, &graph));
  CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));
  CUDA_OK(cudaGraphDestroy(graph));
  return exec;
}

// The gate for `rows` rows, then what the n-gram add would read copied out.
void gate_then_consume(ignis::flash_next::NgramGate &gate, unsigned char *rows_dev, unsigned char *seen, uint32_t rows,
                       cudaStream_t stream) {
  check(gate.wait(rows_dev, static_cast<int32_t>(rows), stream) == 0,
        std::string("capture: the gate: ") + ignis::flash_next::ngram_gate_error());
  consume<<<1, 256, 0, stream>>>(rows_dev, seen, static_cast<uint32_t>(rows * kRowBytes));
}

struct Round {
  std::vector<unsigned char> seen;
  std::vector<int32_t> drawn;
  std::string refusal;
};

}  // namespace

int main() {
  using ignis::flash_next::NgramGate;

  int devices = 0;
  CUDA_OK(cudaGetDeviceCount(&devices));
  if (devices == 0) {
    std::fprintf(stderr, "FATAL: no CUDA device\n");
    return EXIT_FAILURE;
  }
  cudaStream_t stream;
  CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  constexpr uint32_t kLanes = 3;
  constexpr std::size_t kBytes = kLanes * kRowBytes;
  std::string error;

  NgramGate gate;
  check(gate.prepare(kLanes, kRowBytes, &error) == 0, "prepare: " + error);
  check(gate.prepare(kLanes, kRowBytes + 16, &error) != 0, "prepare: a second block of another shape is refused");
  NgramGate too_wide;
  check(too_wide.prepare(ignis::flash_next::kGateMaxRows + 1, kRowBytes, &error) != 0,
        "prepare: a block past the widest call is refused");
  NgramGate odd;
  check(odd.prepare(kLanes, 90, &error) != 0, "prepare: rows of no 16-byte multiple are refused");
  unsigned char *rows = nullptr;
  unsigned char *seen = nullptr;
  int32_t *ids = nullptr;
  CUDA_OK(cudaMalloc(&rows, kBytes));
  CUDA_OK(cudaMalloc(&seen, kBytes));
  CUDA_OK(cudaMalloc(&ids, kLanes * sizeof(int32_t)));

  // outside: an unarmed gate and hand-back add nothing; an armed gate outside a capture is refused.
  check(gate.wait(rows, kLanes, stream) == 0 && gate.publish(ids, kLanes, stream) == 0, "outside: unarmed, no-ops");
  gate.arm(true, false);
  check(gate.wait(rows, kLanes, stream) != 0, "outside: armed outside a capture, refused");
  gate.disarm();

  const cudaGraphExec_t exec = capture(gate, true, true, stream, [&] {
    gate_then_consume(gate, rows, seen, kLanes, stream);
    check(gate.publish(ids, kLanes + 6, stream) != 0, "capture: a draw past the block's lanes is refused");
    check(gate.publish(ids, kLanes, stream) == 0,
          std::string("capture: the draw: ") + ignis::flash_next::ngram_gate_error());
  });
  gate.set_captured(true, true);
  check(gate.gated() && gate.publishes() && !gate.verify_gated() && !gate.verify_publishes(),
        "capture: the decode graphs hold the gate and the draw, the verify graphs not yet");

  // Short slices, so a stall of several of them takes milliseconds here.
  constexpr uint64_t kSlice = 2'000'000;
  gate.set_slice_nanos(kSlice);
  uint32_t round_index = 0;
  const auto run = [&](Delivery delivery, const std::vector<unsigned char> &host_rows) {
    ++round_index;
    std::vector<int32_t> host_ids(kLanes);
    for (uint32_t i = 0; i < kLanes; ++i) host_ids[i] = static_cast<int32_t>(1000 * round_index + i);
    CUDA_OK(cudaMemcpyAsync(ids, host_ids.data(), kLanes * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemsetAsync(seen, 0xAB, kBytes, stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    const uint64_t ticket = gate.begin();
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
      case Delivery::Stall:
        // Fifteen slices and more: the research's gate failed the round past its one bound.
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        check(cudaStreamQuery(stream) == cudaErrorNotReady, "stall: the round still waits on the device");
        (void)cudaGetLastError();
        std::memcpy(gate.rows(), host_rows.data(), kBytes);
        gate.deliver(ticket);
        break;
      case Delivery::Watchdog:
        std::this_thread::sleep_for(std::chrono::milliseconds(3000));
        check(cudaStreamQuery(stream) == cudaErrorNotReady, "watchdog: the round still waits on the device");
        (void)cudaGetLastError();
        std::memcpy(gate.rows(), host_rows.data(), kBytes);
        gate.deliver(ticket);
        break;
      case Delivery::Abort:
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        // Rows of the aborted round sit in the block: the gate must still not take them.
        std::memcpy(gate.rows(), host_rows.data(), kBytes);
        gate.abort(ticket);
        break;
      case Delivery::Stale:
        std::memcpy(gate.rows(), host_rows.data(), kBytes);
        gate.deliver(ticket - 1);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        check(cudaStreamQuery(stream) == cudaErrorNotReady, "stale: the gate waits on past the previous ticket");
        (void)cudaGetLastError();
        gate.deliver(ticket);
        break;
    }
    Round round;
    std::string why;
    check(gate.await_drawn(ticket, stream, &why) == 0, "round " + std::to_string(round_index) + ": the draws came back: " + why);
    round.drawn.assign(gate.drawn_ids(), gate.drawn_ids() + kLanes);
    check(round.drawn == host_ids, "draws: round " + std::to_string(round_index) + "'s are the round's own");
    CUDA_OK(cudaStreamSynchronize(stream));
    round.seen.resize(kBytes);
    CUDA_OK(cudaMemcpy(round.seen.data(), seen, kBytes, cudaMemcpyDeviceToHost));
    round.refusal = gate.refusal(ticket);
    return round;
  };
  const std::vector<unsigned char> zeros(kBytes, 0);

  // before, after
  {
    const auto a = pattern(kBytes, 1);
    const Round before = run(Delivery::Before, a);
    check(before.seen == a, "before: the device read the delivered rows");
    check(before.refusal.empty(), "before: passed: " + before.refusal);
    const auto b = pattern(kBytes, 2);
    const Round after = run(Delivery::After, b);
    check(after.seen == b, "after: the device read the rows delivered while it waited");
    check(after.refusal.empty(), "after: passed: " + after.refusal);
  }
  // stall
  {
    const auto c = pattern(kBytes, 3);
    const Round stalled = run(Delivery::Stall, c);
    check(stalled.seen == c, "stall: the device read the rows that came after many slices");
    check(stalled.refusal.empty(), "stall: passed: " + stalled.refusal);
  }
  // watchdog: the production slice, rows 3 s late.
  {
    gate.set_slice_nanos(ignis::flash_next::kGateSliceNanos);
    const auto w = pattern(kBytes, 9);
    const Round late = run(Delivery::Watchdog, w);
    check(late.seen == w, "watchdog: the device read the rows that came 3 s late");
    check(late.refusal.empty(), "watchdog: passed: " + late.refusal);
    gate.set_slice_nanos(kSlice);
  }
  // abort, then recovery
  {
    const Round aborted = run(Delivery::Abort, pattern(kBytes, 4));
    check(aborted.seen == zeros, "abort: the device read zero rows, not the last round's nor the block's");
    check(aborted.refusal.find("failed") != std::string::npos, "abort: refused: " + aborted.refusal);
    const auto d = pattern(kBytes, 5);
    const Round next = run(Delivery::After, d);
    check(next.seen == d && next.refusal.empty(), "abort: the round after passes with its own rows");
  }
  // stale, then recovery
  {
    const auto e = pattern(kBytes, 6);
    const Round stale = run(Delivery::Stale, e);
    check(stale.seen == e && stale.refusal.empty(), "stale: the round passed on its own ticket only");
    const auto f = pattern(kBytes, 7);
    const Round next = run(Delivery::Before, f);
    check(next.seen == f && next.refusal.empty(), "stale: the round after passes with its own rows");
  }
  // A round that never asked: no ticket of its finished.
  check(!gate.refusal(gate.begin()).empty(), "refusal: a ticket whose gate never ran is refused");
  CUDA_OK(cudaGraphExecDestroy(exec));

  // widest: a verify round's pass over the block of the widest call, its accept and its commit's
  // drafts handed back, and (GitHub #829) the drafts' stated chances beside them.
  {
    constexpr uint32_t kRows = ignis::flash_next::kGateMaxRows;
    constexpr uint32_t kVerifyLanes = 8;
    constexpr uint32_t kDrafts = 24;
    const std::size_t bytes = kRows * kRowBytes;
    NgramGate wide;
    check(wide.prepare(kRows, kRowBytes, &error) == 0, "widest: a block of the widest call's rows: " + error);
    unsigned char *vrows = nullptr;
    unsigned char *vseen = nullptr;
    int32_t *licensed = nullptr;
    int32_t *accepted = nullptr;
    int32_t *drafts = nullptr;
    float *chances = nullptr;
    CUDA_OK(cudaMalloc(&vrows, bytes));
    CUDA_OK(cudaMalloc(&vseen, bytes));
    CUDA_OK(cudaMalloc(&licensed, kRows * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&accepted, kVerifyLanes * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&drafts, kDrafts * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&chances, kDrafts * sizeof(float)));
    check(wide.publish_accept(licensed, kRows, accepted, kVerifyLanes, stream) == 0 &&
              wide.publish_drafts(drafts, kDrafts, chances, stream) == 0,
          "widest: unarmed hand-backs are no-ops");
    const cudaGraphExec_t pass = capture(wide, true, true, stream, [&] {
      gate_then_consume(wide, vrows, vseen, kRows, stream);
      check(wide.publish_accept(licensed, kRows + 1, accepted, kVerifyLanes, stream) != 0,
            "widest: an accept past the block's licensed tokens is refused");
      check(wide.publish_accept(licensed, kRows, accepted, kVerifyLanes, stream) == 0,
            std::string("widest: the pass's accept: ") + ignis::flash_next::ngram_gate_error());
    });
    const cudaGraphExec_t commit = capture(wide, false, true, stream, [&] {
      check(wide.publish_drafts(drafts, kRows + 1, chances, stream) != 0, "widest: drafts past the block's are refused");
      check(wide.publish_drafts(drafts, kDrafts, chances, stream) == 0,
            std::string("widest: the commit's drafts: ") + ignis::flash_next::ngram_gate_error());
    });
    wide.set_verify_captured(true, true);
    check(wide.verify_gated() && wide.verify_publishes() && !wide.gated() && !wide.publishes(),
          "widest: the verify graphs hold the gate and the hand-backs, the decode graphs neither");
    for (uint32_t round = 1; round <= 3; ++round) {
      const std::string at = "widest round " + std::to_string(round);
      std::vector<int32_t> host_licensed(kRows), host_accepted(kVerifyLanes), host_drafts(kDrafts);
      std::vector<float> host_chances(kDrafts);
      for (uint32_t i = 0; i < kDrafts; ++i) host_chances[i] = 1.0F / static_cast<float>(round + i + 1);
      for (uint32_t i = 0; i < kRows; ++i) host_licensed[i] = static_cast<int32_t>(100'000 * round + i);
      for (uint32_t i = 0; i < kVerifyLanes; ++i) host_accepted[i] = static_cast<int32_t>((round + i) % 3);
      for (uint32_t i = 0; i < kDrafts; ++i) host_drafts[i] = static_cast<int32_t>(200'000 * round + i);
      CUDA_OK(cudaMemcpyAsync(licensed, host_licensed.data(), kRows * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_OK(cudaMemcpyAsync(accepted, host_accepted.data(), kVerifyLanes * sizeof(int32_t), cudaMemcpyHostToDevice,
                              stream));
      CUDA_OK(cudaMemcpyAsync(drafts, host_drafts.data(), kDrafts * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_OK(cudaMemcpyAsync(chances, host_chances.data(), kDrafts * sizeof(float), cudaMemcpyHostToDevice, stream));
      CUDA_OK(cudaStreamSynchronize(stream));
      const auto host_rows = pattern(bytes, 100 + round);
      const uint64_t ticket = wide.begin();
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
      check(wide.refusal(ticket).empty(), at + ": the gate passed");
      CUDA_OK(cudaGraphLaunch(commit, stream));
      (void)cudaStreamQuery(stream);
      check(wide.await_drawn(ticket, stream, &why) == 0, at + ": the commit's drafts came back: " + why);
      check(std::vector<int32_t>(wide.drafts(), wide.drafts() + kDrafts) == host_drafts,
            at + ": the drafts are the round's");
      check(std::vector<float>(wide.chances(), wide.chances() + kDrafts) == host_chances,
            at + ": the drafts' stated chances are the round's, bit for bit");
      CUDA_OK(cudaStreamSynchronize(stream));
      std::vector<unsigned char> got(bytes);
      CUDA_OK(cudaMemcpy(got.data(), vseen, bytes, cudaMemcpyDeviceToHost));
      check(got == host_rows, at + ": the pass read every column's rows");
    }
    // A graph that hands back no accept (a commit alone here) is never taken for one: the wait sees
    // the stream drain without its ticket and fails.
    {
      const uint64_t ticket = wide.begin();
      CUDA_OK(cudaGraphLaunch(commit, stream));
      std::string why;
      check(wide.await_accepted(ticket, stream, &why) != 0 && why.find("accept") != std::string::npos,
            "widest: a graph that hands back no accept fails the accept's wait: " + why);
      CUDA_OK(cudaStreamSynchronize(stream));
    }
    CUDA_OK(cudaGraphExecDestroy(pass));
    CUDA_OK(cudaGraphExecDestroy(commit));
    CUDA_OK(cudaFree(chances));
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
