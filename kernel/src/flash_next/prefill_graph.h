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
// tokens) instead of instantiating one (about 10 ms). kSlots execs are kept, the least recently
// used replaced.
//
// GitHub #951: the capture, the update and the instantiation are the host's, and the card waits
// for them when they come between two chunks (9 ms, 3 ms and 28 ms of a 16,384-token chunk). So a
// chunk that more chunks of its prompt follow readies the next one's exec while the card runs its
// own (ready_ahead): it captures the forward the next chunk would run -- the same sequence, its
// next position, the same width -- updates the kept exec of its node count in place from it, the
// running one too (an update takes effect at the next launch), or instantiates one in a slot that
// is not running, and uploads a new exec, so its first launch is a warm one (a fresh exec's first
// launch maps its memory, tens of ms of the host's). The next call launches that exec
// without a capture of its own when its chunk is the one readied, by a Key of everything the
// forward's capture reads on the host (the sequence's slot, the position, the width, the buffers'
// carve, the scratch arena's state, the deferred rows, the test taps) and of the calls between:
// any other program call (a round, another sequence's span) drops it. A chunk that finds none
// captures at the call and launches a kept exec of its node count, updated in place; one whose
// shape no kept exec has runs eagerly (an instantiation at the call costs the card more than the
// eager chunk's own launches), not a failure: the next chunk's exec is readied after it. Only a
// chunk of the load's widest width is instantiated at its call, as every graphed chunk was before:
// a load whose spans each draw (no next span to ready) still graphs those. Checking
// (a test's) captures the chunk at the call too and holds the exec readied ahead to it, node for
// node (same_graph), so the hypothesis the readiness rests on -- the forward's capture is a pure
// function of the Key -- is checked where the tests run.
//
// GitHub #951, round 3: the chunk readied is the one the caller names (the scheduler's next span:
// a solo read's next width, cut where its job is), so a read whose widths change span by span
// launches a readied exec at each; and the execs take no more of the card than the VRAM plan's
// line (set_budget). The driver keeps what an instantiation takes for later execs of their kind and
// gives none of it back at a destroy (kernel/tests/bench_prefill_graph_launch.cu, `memory`), growing
// it only when the execs alive need more, so the line holds the execs alive at once: they are
// planned at their node counts times a node's planned bytes and one margin (GitHub #1024, graph_budget.h:
// the same choice at every start; one exec alone is always instantiated), and a readiness whose exec
// would pass the line beside the kept ones leaves its chunk to run eagerly at its call -- cheaper for the card than an
// instantiation there -- before which, the card idle, the execs the room needs are destroyed
// (make_room, before a launch too): a destroy while the card works waits for that work in the served process (round 3's
// served capture, 98-558 ms a destroy, though not in the probe), so none is made then; the chunk
// after it is readied with that room. A readied exec is uploaded on a stream of its own: an upload
// on the stream the card works on waits for that work to end (the same probe), which put a new
// shape's upload after the span before it.
//
// What the forward may launch: what a graph may hold. Kernels, device-to-device copies and
// memsets, event records and waits on streams forked from the chunk's, copies from page-locked
// host memory written before the launch, or after it behind a host node that returns once it is
// written (LateRowsGate, GitHub #951: the deferred n-gram rows). Not a host synchronize, a copy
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

#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>

#include "graph_budget.h"
#include "ignis_step.h"

struct ignis_residency;

namespace ignis::flash_next {

// GitHub #951: a graphed chunk's deferred n-gram rows, filled by the host after the graph's launch.
// The chunk's capture holds, at the n-gram layer, a host node running node() and then the rows'
// copy from the page-locked block, so the card runs the embedding and the layers before it while
// the host gathers, as an eager chunk's launches let it (#837). Before the launch the host arms the
// fill; after it, it settles. Whichever comes first, the host's settle or the node, runs the fill,
// and the other waits for that run alone. So the node never waits for the launch to return: a
// launch may itself wait for the card, as one under a profiler's trace of the graph's nodes does
// (GitHub #961), and the card would then stand at the node for good. A fill that fails lets the
// graph run on, and the chunk fails after it.
class LateRowsGate {
 public:
  LateRowsGate() = default;
  LateRowsGate(const LateRowsGate &) = delete;
  LateRowsGate &operator=(const LateRowsGate &) = delete;

  // Before the launch: what fills the rows, making no CUDA call, since the node may run it on the
  // driver's thread. Null, for a launch that was not made: forgets it.
  void arm(std::function<void()> fill);
  // Runs the armed fill, once; returns when it has run, here or at the node.
  void settle();
  // The host node's function, `gate` a LateRowsGate: settle().
  static void CUDART_CB node(void *gate);

 private:
  std::mutex mutex_;  // held while the fill runs
  std::function<void()> fill_;
};

class PrefillGraphs {
 public:
  // The shapes kept, one exec each (crates/core/src/vram.rs PREFILL_GRAPH_SLOTS_MAX, which plans their
  // memory as a line of the VRAM plan): the running one, updated for the next chunk of its shape,
  // and another (a prompt's first chunk's, or the next chunk's of a new shape).
  static constexpr int32_t kSlots = 2;

  // GitHub #951: everything a chunk's capture reads on the host, so an exec captured from a Key is
  // the chunk's whose Key it equals.
  struct Key {
    int32_t slot = -1;       // the sequence's slot
    int32_t position = -1;   // the chunk's first position
    int32_t tokens = 0;      // its width
    bool dense = false;      // its attention dense (its context within the dense threshold)
    bool late = false;       // its rows deferred, the gate in its graph
    uint32_t carve = 0;      // the width the program's buffers are carved at
    const void *pool = nullptr;
    const void *scratch = nullptr;  // the scratch arena's base, its capacity and its use at the forward
    std::size_t scratch_capacity = 0;
    std::size_t scratch_used = 0;
    uint64_t taps = 0;   // the test taps' generation (ignis_fn_taps_generation)
    uint64_t calls = 0;  // the program call the chunk runs in
    bool operator==(const Key &) const = default;
  };

  // run()'s outcomes besides 0 (launched) and -1 (the graph failed).
  static constexpr int32_t kNoExec = 1;

  PrefillGraphs() = default;
  PrefillGraphs(const PrefillGraphs &) = delete;
  PrefillGraphs &operator=(const PrefillGraphs &) = delete;
  ~PrefillGraphs();

  // GitHub #951: the VRAM plan's line for the load's execs, in bytes (ignis_model_load_options's
  // prefill_graph_bytes); 0, none. An exec alone is instantiated whatever its size. GitHub #1024: and
  // what the execs kept are planned to take of it, a node (prefill_graph_node_bytes) and past their
  // nodes, together (prefill_graph_margin_bytes).
  void set_budget(uint64_t bytes, uint64_t node_bytes, uint64_t margin_bytes) {
    budget_ = GraphBudget{bytes, node_bytes, margin_bytes};
  }

  // Whether the next chunk of a graphed shape runs as a graph: on from the load, off once a graph
  // failed (fail) or when a test turns it off. set_on(true) also forgets a failure. Either drops
  // an exec readied ahead.
  bool on() const { return on_ && off_reason_.empty(); }
  void set_on(bool on);
  // A test's: the chunk an exec was readied for captures at the call as well, and the two graphs
  // are held to each other node for node (ignis_prefill_graph_stats.ahead_checked).
  void set_checking(bool checking) { checking_ = checking; }
  // A test's: each launch returns only once the card has run the graph, as a launch may (GitHub #961).
  void set_launch_waits(bool waits) { launch_waits_ = waits; }

  // Whether a kept exec was captured from a chunk of `tokens`' rows in blocks of `row_block` (the
  // forward's launches follow the rows by such blocks) and of `dense` attention: a chunk of
  // another shape finds none at its capture, and runs eagerly without one.
  bool keeps(int32_t row_block, int32_t tokens, bool dense) const;
  // GitHub #951: whether the chunk `key` names was readied ahead (its exec, or none for want of room:
  // it then runs eagerly).
  bool readied(const Key &key) const { return ahead_.ready && ahead_.key == key; }

  // The chunk `key` names, its forward `forward` (0, or -1 and its error) on `stream`, as a graph.
  // 0: launched -- the exec readied ahead for `key` (*ahead true; its rows' gate is in it when
  // key.late), a kept exec of its capture's node count updated in place, or, `may_instantiate`
  // (a chunk of the load's widest width, as before #951), one instantiated from it. kNoExec: no
  // kept exec has its capture's shape; -1 with *why: its graph failed. Either way nothing of the
  // chunk was launched, residency's fork is joined and CUDA's last error is clear; the caller runs
  // `forward` eagerly, after a failure turning the graphs off (fail). `before_fresh_launch`, when
  // set, runs before the first launch of an exec that was not uploaded, which takes tens of ms
  // while the card starts on it.
  int32_t run(cudaStream_t stream, ignis_residency *residency, const Key &key, bool may_instantiate, bool readies_next,
              const std::function<int32_t(std::string *)> &forward, const std::function<void()> &before_fresh_launch,
              bool *ahead, std::string *why);

  // GitHub #951: while the card runs the chunk just launched, the exec of the chunk `key` names --
  // its forward `forward`, captured now -- readied for the next call: the kept exec of its node
  // count updated from the capture (the running one's next launch takes it), or one instantiated
  // in an empty slot and uploaded on the graphs' own stream, where it fits the budget beside the
  // kept execs; or, when it does not, none, the chunk marked to run eagerly at the next call (run's
  // kNoExec), before which the room is made (before_eager). Nothing is destroyed and nothing runs on the
  // card but the upload; a capture or an exec that fails leaves nothing readied and the graphs on.
  // Host time counted apart (ahead_nanos).
  void ready_ahead(cudaStream_t stream, ignis_residency *residency, const Key &key,
                   const std::function<int32_t(std::string *)> &forward);
  // Forgets the exec readied ahead (counted missed when one was).
  void drop_ahead();

  // GitHub #951: before a chunk runs eagerly, the card idle: the room a readiness found missing made
  // and, when the chunk readies the next one's exec (`readies_next`), a slot freed for it (run does
  // the same before its launch, keeping the exec it launches). A destroy waits for the card's work in
  // the served process, so none is made while the card works.
  void before_eager(bool readies_next);

  // A chunk whose graph failed ran eagerly and did not fail: the load's graphs are off from now on.
  void fail(const std::string &why);

  // GitHub #951: a chunk's forward ran eagerly -- not of a graphed shape, its graph failed, or the
  // graphs are off -- counted beside the graphed ones (ignis_prefill_graph_stats.eager); an exec
  // readied ahead was not this chunk's, and is dropped.
  void ran_eagerly() {
    counted_.eager += 1;
    running_ = -1;
    drop_ahead();
  }

  // What the graphs did since the load (ignis_prefill_graph_stats).
  void stats(ignis_prefill_graph_stats *out) const;

 private:
  struct Slot {
    std::size_t nodes = 0;
    cudaGraphExec_t exec = nullptr;
    uint64_t last_use = 0;   // the chunk that last launched or readied it
    int32_t tokens = 0;      // the width and the attention of the chunk it was captured from
    bool dense = false;
    uint64_t launches = 0;   // launched since its instantiation
    bool uploaded = false;   // uploaded after its instantiation (its first launch a warm one)
  };
  // The capture of `forward` on `stream` into *graph, its node count in *nodes; false with *why.
  bool capture(cudaStream_t stream, ignis_residency *residency, const std::function<int32_t(std::string *)> &forward,
               cudaGraph_t *graph, std::size_t *nodes, std::string *why);
  // `slot`'s exec instantiated from `graph` and uploaded on `upload` (the chunk's stream at a call,
  // the graphs' own beside the card's work); false with *why.
  bool instantiate(Slot &slot, cudaGraph_t graph, std::size_t nodes, cudaStream_t upload, std::string *why);
  // `slot` launched on `stream`, after its upload.
  cudaError_t launch(Slot &slot, cudaStream_t stream, const std::function<void()> &before_fresh_launch);
  void remember(Slot &slot, const Key &key);
  // GitHub #951: the nodes of the kept execs but `except`'s, by which they are planned; `slot`'s exec
  // destroyed.
  std::size_t kept_nodes(const Slot *except) const;
  void retire(Slot &slot);
  // The slot an exec of `nodes` is instantiated in within the budget, never `keep`'s: with
  // `may_destroy` (the card idle), the kept execs but `keep`'s destroyed as the room needs, the
  // least recently used first; without, an empty slot the exec fits in beside the kept ones. Null
  // when it does not fit beside `keep`'s.
  Slot *room_for(std::size_t nodes, const Slot *keep, bool may_destroy);
  // Whether an exec of `nodes` fits the budget, and the card, beside the kept execs but `replaced`'s.
  bool fits_beside(std::size_t nodes, const Slot *replaced) const;
  // GitHub #951: the card idle, `keep` the exec about to launch (or none): the kept execs but `keep`
  // destroyed, the least recently used first, as the room a readiness found missing needs, and one
  // more if no slot is free for the next chunk's exec where `readies_next` or that readiness asks.
  void make_room(const Slot *keep, bool readies_next);

  Slot slots_[kSlots];
  bool on_ = true;
  bool checking_ = false;
  bool launch_waits_ = false;
  std::string off_reason_;
  uint64_t uses_ = 0;
  // The slot this call launched, which a readying updates but never replaces; -1 between calls.
  int32_t running_ = -1;
  struct Ahead {
    bool ready = false;
    Key key;
    int32_t slot = -1;            // its exec's; -1: no room for one, the chunk to run eagerly
    cudaGraph_t graph = nullptr;  // its capture, kept while checking
    std::size_t nodes = 0;
  } ahead_;
  ignis_prefill_graph_stats counted_{};
  // GitHub #951: the budget, and the stream readied execs are uploaded on, with the event a launch
  // waits for.
  GraphBudget budget_;
  // GitHub #1024: what the driver is taken to hold for execs, by their plan: the most the ones alive
  // at once were planned at, none of which a destroy gives back. fits_beside asks the card only for
  // what passes it; the stats report it as peak_exec_bytes.
  uint64_t driver_holds_ = 0;
  std::size_t wanted_ = 0;  // the nodes of an exec a readiness found no room for (make_room)
  cudaStream_t upload_stream_ = nullptr;
  cudaEvent_t uploaded_ = nullptr;
  bool upload_pending_ = false;
};

// GitHub #951: whether two captures hold the same nodes, in the same order, of the same types and
// parameters (a kernel's function, grid, block, shared memory and argument bytes; a copy's or a
// memset's operands; a host node's function and data; an event's handle), and the same edges. An
// empty string, or the first difference.
std::string graph_difference(cudaGraph_t a, cudaGraph_t b);

}  // namespace ignis::flash_next
