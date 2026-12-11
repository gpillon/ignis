// ignis kernel leaf -- a prompt chunk's forward as one captured graph (OURS, ADR 0043; GitHub #878,
// from #837's probe).
//
// A chunk's forward launches some 2,300 kernels (Qwen4-35B-A3B at 2,048 tokens). Launched one by
// one, the card idles between them, 8-12% of a chunk. Here the forward is captured on the chunk's
// stream, the exec of its shape is updated from the capture (or instantiated), and the exec is
// launched once: the same kernels on the same arguments, so the same bits, without a submission
// between each.
//
// The capture is taken for every chunk, so it holds whatever the forward launches this time: what
// changes from chunk to chunk (the context's length in the attention's grids, the residency's
// step, the scratch's addresses) is the capture's, and a later ticket that changes the forward's
// kernels needs nothing here. An exec is kept per shape, keyed by its node count: a chunk whose
// forward launches as many nodes as a kept exec updates that exec in place (about 1 ms at 2,048
// tokens) instead of instantiating one (about 10 ms); one whose update is refused (another
// topology of the same count) is instantiated in its place. kSlots shapes are kept, the least
// recently used replaced: a served prompt's chunks take two, its first chunk's dense attention and
// every later chunk's sparse one.
//
// What the forward may launch: what a graph may hold. Kernels, device-to-device copies and
// memsets, event records and waits on streams forked from the chunk's, copies from page-locked
// host memory written before the launch, or after it behind a host node that waits for the host to
// write it (LateRowsGate, GitHub #951: the deferred n-gram rows). Not a host synchronize, a copy
// to or from pageable host memory, or an allocation: a forward that makes one fails its capture (a
// test's armed tap, which copies to the host, refuses one by name, residual_tap.cu). Such a chunk
// launched nothing; the caller runs it eagerly and turns
// the load's graphs off (fail), so the load runs every later chunk eagerly too, as before graphs.
// The forward's host side under the failed capture leaves nothing that run sees twice (the review
// of #866; crates/core/tests/flash_next_prefill_graphs_gpu.rs fails one at its last layer):
// residency's steps decide and stage on the device, so a step that never ran changed nothing, and
// its host flags (an open fork) are cleared by the join run() makes; the deferred n-gram rows are
// filled only after a launch, so an eager run takes them in line; the scratch's scopes are
// released. Only the launch counters (ignis_fp8_linear's and the image GEMM's, diagnostics) count
// the chunk's launches twice.
//
// Residency's capture rules (ignis_residency.h): its fork is joined before the capture begins and,
// after a forward that stopped inside it, before it ends; a forward that runs to its end joins it
// itself.
#pragma once

#include <cuda_runtime.h>

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>

#include "ignis_step.h"

struct ignis_residency;

namespace ignis::flash_next {

// GitHub #951: a graphed chunk's deferred n-gram rows, filled by the host after the graph's launch.
// The chunk's capture holds, at the n-gram layer, a host node running wait() and then the rows'
// copy from the page-locked block, so the card runs the embedding and the layers before it while
// the host gathers, as an eager chunk's launches let it (#837). Before the launch the host arms a
// ticket; wait() holds the node's driver thread until that ticket is delivered, which the host does
// once the rows are in the block -- and also when their fill fails, so the graph runs on and the
// chunk fails after it: every launched graph's ticket is delivered.
class LateRowsGate {
 public:
  LateRowsGate() = default;
  LateRowsGate(const LateRowsGate &) = delete;
  LateRowsGate &operator=(const LateRowsGate &) = delete;

  // Before the launch: the next ticket, the one the graph's node waits for.
  uint64_t arm();
  // The rows of `ticket` are in the block, or will never be: the node returns.
  void deliver(uint64_t ticket);
  // The host node's function, `gate` a LateRowsGate: returns once the armed ticket is delivered.
  static void CUDART_CB wait(void *gate);

 private:
  std::mutex mutex_;
  std::condition_variable delivered_cv_;
  uint64_t armed_ = 0;
  uint64_t delivered_ = 0;
};

class PrefillGraphs {
 public:
  // The shapes kept, each one exec (crates/core/src/vram.rs PREFILL_GRAPH_SLOTS, which plans
  // their memory as a line of the VRAM plan).
  static constexpr int32_t kSlots = 2;

  PrefillGraphs() = default;
  PrefillGraphs(const PrefillGraphs &) = delete;
  PrefillGraphs &operator=(const PrefillGraphs &) = delete;
  ~PrefillGraphs();

  // Whether the next chunk of a graphed shape runs as a graph: on from the load, off once a graph
  // failed (fail) or when a test turns it off. set_on(true) also forgets a failure.
  bool on() const { return on_ && off_reason_.empty(); }
  void set_on(bool on);

  // `forward` (the chunk's forward on `stream`: 0, or -1 and its error) captured and launched as a
  // graph. 0 when the graph was launched. -1 with *why when it was not: nothing of the chunk was
  // launched, residency's fork is joined and CUDA's last error is clear; the caller runs `forward`
  // eagerly. GitHub #951: `before_fresh_launch`, when set, runs before the first launch of an exec
  // just instantiated, which takes tens of ms (its upload) while the card starts on it.
  int32_t run(cudaStream_t stream, ignis_residency *residency, const std::function<int32_t(std::string *)> &forward,
              const std::function<void()> &before_fresh_launch, std::string *why);

  // A chunk whose graph failed ran eagerly and did not fail: the load's graphs are off from now on.
  void fail(const std::string &why);

  // GitHub #951: a chunk's forward ran eagerly -- not of a graphed shape, its graph failed, or the
  // graphs are off -- counted beside the graphed ones (ignis_prefill_graph_stats.eager).
  void ran_eagerly() { counted_.eager += 1; }

  // What the graphs did since the load (ignis_prefill_graph_stats).
  void stats(ignis_prefill_graph_stats *out) const;

 private:
  struct Slot {
    std::size_t nodes = 0;
    cudaGraphExec_t exec = nullptr;
    uint64_t bytes = 0;     // device memory its instantiation took
    uint64_t last_use = 0;  // the chunk that last launched it
  };
  Slot slots_[kSlots];
  bool on_ = true;
  std::string off_reason_;
  uint64_t uses_ = 0;
  ignis_prefill_graph_stats counted_{};
};

}  // namespace ignis::flash_next
