// ignis kernel leaf -- a prompt chunk's forward as one captured graph (OURS, ADR 0043; GitHub #878).
// See prefill_graph.h.

#include "prefill_graph.h"

#include "ignis_residency.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ignis::flash_next {

namespace {

uint64_t nanos_since(std::chrono::steady_clock::time_point began) {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - began).count());
}

// GitHub #951: the reserve's placeholder kernel, instantiated and never launched. Its arguments, 512
// bytes, pass most of a prompt chunk's kernels' (pointers, sizes, a plan), so what a node of it takes
// of the card is at least what one of theirs does: the estimate errs on the side of the line.
struct ReserveArgs {
  uint64_t words[64];
};

__global__ void reserve_placeholder(ReserveArgs) {}

uint64_t free_bytes() {
  std::size_t free = 0;
  std::size_t total = 0;
  if (cudaMemGetInfo(&free, &total) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  return free;
}

}  // namespace

void PrefillGraphs::reserve() {
  if (reserved_ || budget_ == 0) return;
  reserved_ = true;
  constexpr int kNodes = 1000;
  constexpr int kMostExecs = 64;
  cudaGraph_t graph = nullptr;
  if (cudaGraphCreate(&graph, 0) != cudaSuccess) {
    (void)cudaGetLastError();
    return;
  }
  ReserveArgs args{};
  void *params[] = {&args};
  cudaKernelNodeParams kernel{};
  kernel.func = reinterpret_cast<void *>(reserve_placeholder);
  kernel.gridDim = dim3(1);
  kernel.blockDim = dim3(32);
  kernel.kernelParams = params;
  bool built = true;
  for (int i = 0; i < kNodes && built; ++i) {
    cudaGraphNode_t node = nullptr;
    built = cudaGraphAddKernelNode(&node, graph, nullptr, 0, &kernel) == cudaSuccess;
  }
  std::vector<cudaGraphExec_t> execs;
  uint64_t step = 0;
  // Each exec's take measured; the next one instantiated while it is predicted to fit the line.
  while (built && static_cast<int>(execs.size()) < kMostExecs && taken_ + step <= budget_) {
    const uint64_t before = free_bytes();
    cudaGraphExec_t exec = nullptr;
    if (cudaGraphInstantiate(&exec, graph, 0) != cudaSuccess) break;
    execs.push_back(exec);
    const uint64_t after = free_bytes();
    const uint64_t took = before > after ? before - after : 0;
    taken_ += took;
    step = std::max(step, took);
  }
  (void)cudaGetLastError();
  if (taken_ > 0 && !execs.empty()) {
    node_bytes_ = static_cast<double>(taken_) / static_cast<double>(execs.size() * kNodes);
  }
  for (cudaGraphExec_t exec : execs) cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);
  counted_.peak_exec_bytes = std::max(counted_.peak_exec_bytes, taken_);
}

uint64_t LateRowsGate::arm() {
  std::lock_guard<std::mutex> lock(mutex_);
  return ++armed_;
}

void LateRowsGate::deliver(uint64_t ticket) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    delivered_ = std::max(delivered_, ticket);
  }
  delivered_cv_.notify_all();
}

void CUDART_CB LateRowsGate::wait(void *gate) {
  auto &self = *static_cast<LateRowsGate *>(gate);
  std::unique_lock<std::mutex> lock(self.mutex_);
  self.delivered_cv_.wait(lock, [&] { return self.delivered_ >= self.armed_; });
}

PrefillGraphs::~PrefillGraphs() {
  if (ahead_.graph != nullptr) cudaGraphDestroy(ahead_.graph);
  for (Slot &slot : slots_) {
    if (slot.exec != nullptr) cudaGraphExecDestroy(slot.exec);
  }
  if (uploaded_ != nullptr) cudaEventDestroy(uploaded_);
  if (upload_stream_ != nullptr) cudaStreamDestroy(upload_stream_);
}

uint64_t PrefillGraphs::estimate(std::size_t nodes) const {
  // In the driver's 2 MiB pages.
  constexpr uint64_t kPage = 2ull << 20;
  const auto bytes = static_cast<uint64_t>(node_bytes_ * static_cast<double>(nodes));
  return (bytes + kPage - 1) / kPage * kPage;
}

uint64_t PrefillGraphs::kept_bytes(const Slot *except) const {
  uint64_t bytes = 0;
  for (const Slot &slot : slots_) {
    if (slot.exec != nullptr && &slot != except) bytes += estimate(slot.nodes);
  }
  return bytes;
}

void PrefillGraphs::retire(Slot &slot) {
  if (slot.exec != nullptr) cudaGraphExecDestroy(slot.exec);
  if (&slot - slots_ == ahead_.slot) drop_ahead();
  slot = Slot{};
  counted_.exec_bytes = kept_bytes(nullptr);
}

PrefillGraphs::Slot *PrefillGraphs::room_for(std::size_t nodes, const Slot *keep) {
  // The slot: an empty one, else the least recently used, never `keep`.
  Slot *slot = nullptr;
  for (Slot &s : slots_) {
    if (&s == keep) continue;
    const bool empty = s.exec == nullptr;
    if (slot == nullptr || (empty && slot->exec != nullptr) ||
        (empty == (slot->exec == nullptr) && s.last_use < slot->last_use)) {
      slot = &s;
    }
  }
  if (slot == nullptr || budget_ == 0) return slot;
  // The others but `keep`'s destroyed, the least recently used first, until it fits.
  const auto fits = [&] { return kept_bytes(slot) + estimate(nodes) <= budget_; };
  while (!fits()) {
    Slot *victim = nullptr;
    for (Slot &s : slots_) {
      if (s.exec != nullptr && &s != keep && &s != slot && (victim == nullptr || s.last_use < victim->last_use)) {
        victim = &s;
      }
    }
    if (victim == nullptr) break;
    retire(*victim);
  }
  // An exec alone is instantiated whatever its estimate: the line is the most there is.
  return fits() || keep == nullptr || keep->exec == nullptr ? slot : nullptr;
}

void PrefillGraphs::set_on(bool on) {
  on_ = on;
  if (on) off_reason_.clear();
  drop_ahead();
}

void PrefillGraphs::fail(const std::string &why) {
  counted_.failed += 1;
  off_reason_ = why.empty() ? std::string("the chunk's graph failed") : why;
  drop_ahead();
}

void PrefillGraphs::drop_ahead() {
  if (ahead_.ready) counted_.ahead_missed += 1;
  if (ahead_.graph != nullptr) cudaGraphDestroy(ahead_.graph);
  ahead_ = Ahead{};
}

bool PrefillGraphs::keeps(int32_t row_block, int32_t tokens, bool dense) const {
  const auto blocks = [&](int32_t rows) { return (rows + row_block - 1) / row_block; };
  for (const Slot &slot : slots_) {
    if (slot.exec != nullptr && slot.dense == dense && blocks(slot.tokens) == blocks(tokens)) return true;
  }
  return false;
}

bool PrefillGraphs::capture(cudaStream_t stream, ignis_residency *residency,
                            const std::function<int32_t(std::string *)> &forward, cudaGraph_t *graph, std::size_t *nodes,
                            std::string *why) {
  *graph = nullptr;
  // Rule (a): residency's fork joined before the capture begins.
  (void)ignis_residency_join(residency, stream);
  const cudaError_t begun = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
  if (begun != cudaSuccess) {
    (void)cudaGetLastError();
    *why = std::string("beginning the chunk's capture: ") + cudaGetErrorString(begun);
    return false;
  }
  std::string error;
  const int32_t forwarded = forward(&error);
  // Rule (b): a forward that stopped after a step with a lookahead left its fork open.
  if (forwarded != 0) (void)ignis_residency_join(residency, stream);
  const cudaError_t ended = cudaStreamEndCapture(stream, graph);
  const auto drop = [&](const std::string &reason) {
    if (*graph != nullptr) cudaGraphDestroy(*graph);
    *graph = nullptr;
    (void)cudaGetLastError();
    // A fork left on the dead capture: one join outside it clears it (ignis_residency_join).
    (void)ignis_residency_join(residency, stream);
    (void)cudaGetLastError();
    *why = reason;
    return false;
  };
  if (forwarded != 0) return drop("the forward under capture: " + error);
  if (ended != cudaSuccess || *graph == nullptr) {
    return drop(std::string("ending the chunk's capture: ") + cudaGetErrorString(ended));
  }
  if (cudaGraphGetNodes(*graph, nullptr, nodes) != cudaSuccess) return drop("reading the chunk's graph");
  return true;
}

bool PrefillGraphs::instantiate(Slot &slot, cudaGraph_t graph, std::size_t nodes, cudaStream_t upload,
                                std::string *why) {
  retire(slot);
  std::size_t free_before = 0;
  std::size_t free_after = 0;
  std::size_t total = 0;
  const bool measured = cudaMemGetInfo(&free_before, &total) == cudaSuccess;
  const cudaError_t made = cudaGraphInstantiate(&slot.exec, graph, 0);
  if (made != cudaSuccess) {
    slot = Slot{};
    (void)cudaGetLastError();
    *why = std::string("instantiating the chunk's graph: ") + cudaGetErrorString(made);
    return false;
  }
  slot.nodes = nodes;
  // GitHub #951: what the card gave the driver for it, which the driver keeps: an exec it has room
  // for already takes nothing, so the most a node took is the estimate.
  if (measured && cudaMemGetInfo(&free_after, &total) == cudaSuccess && free_after < free_before) {
    // The driver's memory did not hold the execs alive: they take at least all of it.
    taken_ += free_before - free_after;
    std::size_t alive = 0;
    for (const Slot &s : slots_) alive += s.exec != nullptr ? s.nodes : 0;
    node_bytes_ = std::max(node_bytes_, static_cast<double>(taken_) / static_cast<double>(std::max<std::size_t>(alive, 1)));
  }
  counted_.instantiated += 1;
  counted_.exec_bytes = kept_bytes(nullptr);
  counted_.peak_exec_bytes = std::max({counted_.peak_exec_bytes, counted_.exec_bytes, taken_});
  // GitHub #951: uploaded before its launch, which then is a warm one and takes its rows after it:
  // a fresh exec's first launch maps its memory (the CUDA Programming Guide, 4.2.5.4.1), 50-60 ms of
  // the host's at about 7,100 nodes against 11-19 ms for the upload (bench_prefill_graph_launch.cu).
  // Its launch waits for the upload's event.
  if (cudaGraphUpload(slot.exec, upload) == cudaSuccess &&
      (uploaded_ != nullptr || cudaEventCreateWithFlags(&uploaded_, cudaEventDisableTiming) == cudaSuccess) &&
      cudaEventRecord(uploaded_, upload) == cudaSuccess) {
    slot.uploaded = true;
    upload_pending_ = true;
  } else {
    (void)cudaGetLastError();
  }
  return true;
}

cudaError_t PrefillGraphs::launch(Slot &slot, cudaStream_t stream, const std::function<void()> &before_fresh_launch) {
  if (upload_pending_) {
    if (cudaStreamWaitEvent(stream, uploaded_, 0) != cudaSuccess) return cudaGetLastError();
    upload_pending_ = false;
  }
  if (slot.launches == 0 && !slot.uploaded && before_fresh_launch) before_fresh_launch();
  const cudaError_t launched = cudaGraphLaunch(slot.exec, stream);
  if (launched == cudaSuccess) {
    slot.launches += 1;
    running_ = static_cast<int32_t>(&slot - slots_);
  }
  return launched;
}

void PrefillGraphs::remember(Slot &slot, const Key &key) {
  slot.last_use = ++uses_;
  slot.tokens = key.tokens;
  slot.dense = key.dense;
}

int32_t PrefillGraphs::run(cudaStream_t stream, ignis_residency *residency, const Key &key, bool may_instantiate,
                           const std::function<int32_t(std::string *)> &forward,
                           const std::function<void()> &before_fresh_launch, bool *ahead, std::string *why) {
  *ahead = false;
  // The call before synchronized its stream: no exec runs.
  running_ = -1;
  const bool readied = ahead_.ready && ahead_.key == key;
  if (ahead_.ready && !readied) drop_ahead();
  if (readied && ahead_.slot < 0 && !may_instantiate) {
    // GitHub #951: a capture that waited for the room, of a width the load instantiates no exec of at
    // a call: its instantiation now would cost the card more than the chunk's eager launches.
    drop_ahead();
    *why = "no room for its exec";
    return kNoExec;
  }
  cudaGraph_t graph = nullptr;
  std::size_t nodes = 0;
  if (readied) {
    bool same = true;
    if (checking_) {
      // The hypothesis the readiness rests on, held where the tests run: the chunk's own capture is
      // the one readied for it.
      const auto began = std::chrono::steady_clock::now();
      if (!capture(stream, residency, forward, &graph, &nodes, why)) {
        drop_ahead();
        return -1;
      }
      counted_.capture_nanos += nanos_since(began);
      const std::string difference = graph_difference(graph, ahead_.graph);
      same = difference.empty();
      counted_.ahead_checked += 1;
      if (!same) {
        counted_.ahead_mismatched += 1;
        std::fprintf(stderr, "ignis prefill graphs: the exec readied ahead differs from the chunk's capture: %s\n",
                     difference.c_str());
      }
    }
    if (same) {
      if (graph != nullptr) cudaGraphDestroy(graph);
      graph = nullptr;
      // Residency's rule (c): its fork joined before a captured graph launches after eager steps.
      (void)ignis_residency_join(residency, stream);
      if (ahead_.slot < 0) {
        // GitHub #951: readied as a capture that waited for the room: the card idle, the execs the
        // budget needs destroyed, its exec instantiated from it.
        Slot *room = room_for(ahead_.nodes, nullptr);
        const auto at = std::chrono::steady_clock::now();
        if (room == nullptr || !instantiate(*room, ahead_.graph, ahead_.nodes, stream, why)) {
          if (room == nullptr) *why = "no slot for the chunk's exec readied ahead";
          ahead_.ready = false;
          drop_ahead();
          (void)ignis_residency_join(residency, stream);
          (void)cudaGetLastError();
          return -1;
        }
        counted_.instantiate_nanos += nanos_since(at);
        ahead_.slot = static_cast<int32_t>(room - slots_);
        remember(*room, key);
      }
      Slot &slot = slots_[ahead_.slot];
      ahead_.ready = false;
      drop_ahead();
      slot.last_use = ++uses_;
      // Set before the launch, whose before_fresh_launch may read it.
      *ahead = true;
      const cudaError_t launched = launch(slot, stream, before_fresh_launch);
      if (launched != cudaSuccess) {
        *ahead = false;
        (void)cudaGetLastError();
        *why = std::string("launching the chunk's exec readied ahead: ") + cudaGetErrorString(launched);
        return -1;
      }
      counted_.ahead += 1;
      counted_.graphed += 1;
      return 0;
    }
    // Checked and found to differ: the chunk runs its own capture, the readied exec counted as
    // mismatched, not missed.
    ahead_.ready = false;
    drop_ahead();
  } else {
    const auto began = std::chrono::steady_clock::now();
    if (!capture(stream, residency, forward, &graph, &nodes, why)) return -1;
    counted_.capture_nanos += nanos_since(began);
  }
  // The kept exec of the capture's node count, updated in place.
  Slot *slot = nullptr;
  for (Slot &s : slots_) {
    if (s.exec != nullptr && s.nodes == nodes) slot = &s;
  }
  bool updated = false;
  if (slot != nullptr) {
    const auto at = std::chrono::steady_clock::now();
    cudaGraphExecUpdateResultInfo info{};
    updated = cudaGraphExecUpdate(slot->exec, graph, &info) == cudaSuccess;
    counted_.update_nanos += nanos_since(at);
    if (!updated) (void)cudaGetLastError();
  }
  if (!updated && !may_instantiate) {
    // GitHub #951: no exec of its shape: an instantiation here, with the card idle, costs more than
    // the chunk's eager launches; the next chunk's exec is readied ahead instead.
    cudaGraphDestroy(graph);
    (void)ignis_residency_join(residency, stream);
    (void)cudaGetLastError();
    *why = "no kept exec of its shape";
    return kNoExec;
  }
  if (updated) {
    counted_.updated += 1;
  } else {
    // Instantiated from the capture in place of the exec whose update was refused, or in the slot
    // the budget makes room in (no exec runs at a call), and uploaded on the chunk's stream.
    if (slot != nullptr) retire(*slot);
    slot = room_for(nodes, nullptr);
    const auto at = std::chrono::steady_clock::now();
    if (slot == nullptr || !instantiate(*slot, graph, nodes, stream, why)) {
      if (slot == nullptr) *why = "no slot for the chunk's exec";
      cudaGraphDestroy(graph);
      (void)ignis_residency_join(residency, stream);
      (void)cudaGetLastError();
      return -1;
    }
    counted_.instantiate_nanos += nanos_since(at);
  }
  remember(*slot, key);
  const cudaError_t launched = launch(*slot, stream, before_fresh_launch);
  // The capture destroyed once the card has the exec's launch, so its host time (about 2 ms of a
  // 16,384-token chunk) is not the card's idle time.
  cudaGraphDestroy(graph);
  if (launched != cudaSuccess) {
    (void)cudaGetLastError();
    (void)ignis_residency_join(residency, stream);
    (void)cudaGetLastError();
    *why = std::string("launching the chunk's graph: ") + cudaGetErrorString(launched);
    return -1;
  }
  counted_.graphed += 1;
  return 0;
}

void PrefillGraphs::ready_ahead(cudaStream_t stream, ignis_residency *residency, const Key &key,
                                const std::function<int32_t(std::string *)> &forward) {
  drop_ahead();
  if (!on()) return;
  const auto began = std::chrono::steady_clock::now();
  cudaGraph_t graph = nullptr;
  std::size_t nodes = 0;
  std::string why;
  if (!capture(stream, residency, forward, &graph, &nodes, &why)) {
    counted_.ahead_nanos += nanos_since(began);
    return;
  }
  // The kept exec of the capture's node count updated in place, the one this call launched first
  // (so the other keeps another shape): an update takes effect at the exec's next launch and leaves
  // one running as it was (the CUDA Programming Guide, 4.2.3: "Updates take effect the next time the
  // graph is launched, so they do not impact previous graph launches, even if they are running at
  // the time of the update"); else the least recently used of the others instantiated from it.
  Slot *slot = nullptr;
  for (Slot &s : slots_) {
    if (s.exec != nullptr && s.nodes == nodes && (slot == nullptr || &s - slots_ == running_)) slot = &s;
  }
  bool ready = false;
  if (slot != nullptr) {
    cudaGraphExecUpdateResultInfo info{};
    ready = cudaGraphExecUpdate(slot->exec, graph, &info) == cudaSuccess;
    if (ready) {
      counted_.updated += 1;
    } else {
      (void)cudaGetLastError();
    }
  }
  if (!ready) {
    // An exec whose update was refused is instantiated in its place, unless it runs; else in the
    // slot the budget makes room in beside the one running (bench_prefill_graph_launch.cu `memory`:
    // a destroy beside the card's work does not wait for it).
    Slot *running = running_ >= 0 ? &slots_[running_] : nullptr;
    if (slot != nullptr && slot != running) retire(*slot);
    slot = room_for(nodes, running);
    if (slot == nullptr) {
      // GitHub #951: no room beside the exec running: its capture kept for the next call, which
      // instantiates it with the card idle once that exec is destroyed.
      ahead_.ready = true;
      ahead_.key = key;
      ahead_.slot = -1;
      ahead_.graph = graph;
      ahead_.nodes = nodes;
      counted_.ahead_nanos += nanos_since(began);
      return;
    }
    // An upload makes its first launch a warm one: the work a fresh exec's first launch does (tens of
    // ms of the host's with a host node in it) is done here, beside the card's work, on a stream of
    // its own: on the chunk's, it would wait for the card's work to end (the same probe).
    if (upload_stream_ == nullptr && cudaStreamCreateWithFlags(&upload_stream_, cudaStreamNonBlocking) != cudaSuccess) {
      (void)cudaGetLastError();
      upload_stream_ = nullptr;
    }
    ready = instantiate(*slot, graph, nodes, upload_stream_ != nullptr ? upload_stream_ : stream, &why);
  }
  if (ready) {
    remember(*slot, key);
    ahead_.ready = true;
    ahead_.key = key;
    ahead_.slot = static_cast<int32_t>(slot - slots_);
    ahead_.nodes = nodes;
    if (checking_) {
      ahead_.graph = graph;
      graph = nullptr;
    }
  }
  if (graph != nullptr) cudaGraphDestroy(graph);
  counted_.ahead_nanos += nanos_since(began);
}

namespace {

// A kernel node's argument bytes, each argument's, by its function's parameter layout; false when
// the runtime names a parameter the node holds no value for.
bool kernel_arguments(const cudaKernelNodeParams &p, std::vector<std::pair<std::size_t, const void *>> *out) {
  out->clear();
  for (std::size_t i = 0;; ++i) {
    std::size_t offset = 0;
    std::size_t size = 0;
    if (cudaFuncGetParamInfo(p.func, i, &offset, &size) != cudaSuccess) {
      (void)cudaGetLastError();
      return true;
    }
    if (p.kernelParams == nullptr || p.kernelParams[i] == nullptr) return false;
    out->emplace_back(size, p.kernelParams[i]);
  }
}

// `*compared` counts the argument bytes held to each other, so a check that read none says so.
std::string node_difference(cudaGraphNode_t a, cudaGraphNode_t b, std::size_t *compared) {
  cudaGraphNodeType ta{};
  cudaGraphNodeType tb{};
  if (cudaGraphNodeGetType(a, &ta) != cudaSuccess || cudaGraphNodeGetType(b, &tb) != cudaSuccess) {
    return "a node's type unread";
  }
  if (ta != tb) return "node types " + std::to_string(ta) + " and " + std::to_string(tb);
  switch (ta) {
    case cudaGraphNodeTypeKernel: {
      cudaKernelNodeParams pa{};
      cudaKernelNodeParams pb{};
      if (cudaGraphKernelNodeGetParams(a, &pa) != cudaSuccess || cudaGraphKernelNodeGetParams(b, &pb) != cudaSuccess) {
        return "a kernel node's parameters unread";
      }
      if (pa.func != pb.func) return "kernel functions";
      if (pa.gridDim.x != pb.gridDim.x || pa.gridDim.y != pb.gridDim.y || pa.gridDim.z != pb.gridDim.z) {
        return "kernel grids";
      }
      if (pa.blockDim.x != pb.blockDim.x || pa.blockDim.y != pb.blockDim.y || pa.blockDim.z != pb.blockDim.z) {
        return "kernel blocks";
      }
      if (pa.sharedMemBytes != pb.sharedMemBytes) return "kernel shared memory";
      std::vector<std::pair<std::size_t, const void *>> xa;
      std::vector<std::pair<std::size_t, const void *>> xb;
      if (!kernel_arguments(pa, &xa) || !kernel_arguments(pb, &xb)) return "a kernel's arguments unread";
      if (xa.size() != xb.size()) return "kernel argument counts";
      for (std::size_t i = 0; i < xa.size(); ++i) {
        if (xa[i].first != xb[i].first || std::memcmp(xa[i].second, xb[i].second, xa[i].first) != 0) {
          return "kernel argument " + std::to_string(i);
        }
        *compared += xa[i].first;
      }
      return {};
    }
    case cudaGraphNodeTypeMemcpy: {
      cudaMemcpy3DParms pa{};
      cudaMemcpy3DParms pb{};
      if (cudaGraphMemcpyNodeGetParams(a, &pa) != cudaSuccess || cudaGraphMemcpyNodeGetParams(b, &pb) != cudaSuccess) {
        return "a copy node's parameters unread";
      }
      const bool same = pa.srcArray == pb.srcArray && pa.dstArray == pb.dstArray && pa.srcPtr.ptr == pb.srcPtr.ptr &&
                        pa.dstPtr.ptr == pb.dstPtr.ptr && pa.srcPtr.pitch == pb.srcPtr.pitch &&
                        pa.dstPtr.pitch == pb.dstPtr.pitch && pa.srcPtr.xsize == pb.srcPtr.xsize &&
                        pa.dstPtr.xsize == pb.dstPtr.xsize && pa.srcPtr.ysize == pb.srcPtr.ysize &&
                        pa.dstPtr.ysize == pb.dstPtr.ysize && pa.extent.width == pb.extent.width &&
                        pa.extent.height == pb.extent.height && pa.extent.depth == pb.extent.depth &&
                        pa.kind == pb.kind && pa.srcPos.x == pb.srcPos.x && pa.srcPos.y == pb.srcPos.y &&
                        pa.srcPos.z == pb.srcPos.z && pa.dstPos.x == pb.dstPos.x && pa.dstPos.y == pb.dstPos.y &&
                        pa.dstPos.z == pb.dstPos.z;
      return same ? std::string{} : std::string("copy operands");
    }
    case cudaGraphNodeTypeMemset: {
      cudaMemsetParams pa{};
      cudaMemsetParams pb{};
      if (cudaGraphMemsetNodeGetParams(a, &pa) != cudaSuccess || cudaGraphMemsetNodeGetParams(b, &pb) != cudaSuccess) {
        return "a memset node's parameters unread";
      }
      const bool same = pa.dst == pb.dst && pa.pitch == pb.pitch && pa.value == pb.value &&
                        pa.elementSize == pb.elementSize && pa.width == pb.width && pa.height == pb.height;
      return same ? std::string{} : std::string("memset operands");
    }
    case cudaGraphNodeTypeHost: {
      cudaHostNodeParams pa{};
      cudaHostNodeParams pb{};
      if (cudaGraphHostNodeGetParams(a, &pa) != cudaSuccess || cudaGraphHostNodeGetParams(b, &pb) != cudaSuccess) {
        return "a host node's parameters unread";
      }
      return pa.fn == pb.fn && pa.userData == pb.userData ? std::string{} : std::string("host node functions");
    }
    case cudaGraphNodeTypeEventRecord:
    case cudaGraphNodeTypeWaitEvent: {
      cudaEvent_t ea = nullptr;
      cudaEvent_t eb = nullptr;
      const bool record = ta == cudaGraphNodeTypeEventRecord;
      const cudaError_t ra = record ? cudaGraphEventRecordNodeGetEvent(a, &ea) : cudaGraphEventWaitNodeGetEvent(a, &ea);
      const cudaError_t rb = record ? cudaGraphEventRecordNodeGetEvent(b, &eb) : cudaGraphEventWaitNodeGetEvent(b, &eb);
      if (ra != cudaSuccess || rb != cudaSuccess) return "an event node's event unread";
      return ea == eb ? std::string{} : std::string("event nodes' events");
    }
    case cudaGraphNodeTypeEmpty:
      return {};
    default:
      // A child graph, a conditional node, a semaphore or an allocation: the prefill's forward makes
      // none, and none is compared.
      return "a node of type " + std::to_string(ta) + ", which is not compared";
  }
}

}  // namespace

std::string graph_difference(cudaGraph_t a, cudaGraph_t b) {
  const auto nodes_of = [](cudaGraph_t g, std::vector<cudaGraphNode_t> *out) {
    std::size_t n = 0;
    if (cudaGraphGetNodes(g, nullptr, &n) != cudaSuccess) return false;
    out->resize(n);
    return cudaGraphGetNodes(g, out->data(), &n) == cudaSuccess;
  };
  std::vector<cudaGraphNode_t> na;
  std::vector<cudaGraphNode_t> nb;
  if (!nodes_of(a, &na) || !nodes_of(b, &nb)) {
    (void)cudaGetLastError();
    return "the graphs' nodes unread";
  }
  if (na.size() != nb.size()) return std::to_string(na.size()) + " nodes against " + std::to_string(nb.size());
  std::size_t compared = 0;
  for (std::size_t i = 0; i < na.size(); ++i) {
    if (std::string why = node_difference(na[i], nb[i], &compared); !why.empty()) {
      (void)cudaGetLastError();
      return "node " + std::to_string(i) + ": " + why;
    }
  }
  // A check whose kernels' arguments the runtime named none of compared nothing of them.
  if (compared == 0 && !na.empty()) return "no kernel's arguments could be read";
  // The edges, as pairs of node indices with their data, in one order.
  using Edge = std::tuple<std::size_t, std::size_t, unsigned, unsigned, unsigned>;
  const auto edges_of = [](cudaGraph_t g, const std::vector<cudaGraphNode_t> &nodes, std::vector<Edge> *out) {
    std::size_t n = 0;
    if (cudaGraphGetEdges(g, nullptr, nullptr, nullptr, &n) != cudaSuccess) return false;
    std::vector<cudaGraphNode_t> from(n);
    std::vector<cudaGraphNode_t> to(n);
    std::vector<cudaGraphEdgeData> data(n);
    if (n != 0 && cudaGraphGetEdges(g, from.data(), to.data(), data.data(), &n) != cudaSuccess) return false;
    std::unordered_map<cudaGraphNode_t, std::size_t> index;
    for (std::size_t i = 0; i < nodes.size(); ++i) index[nodes[i]] = i;
    out->clear();
    for (std::size_t e = 0; e < n; ++e) {
      out->emplace_back(index.at(from[e]), index.at(to[e]), data[e].from_port, data[e].to_port, data[e].type);
    }
    std::sort(out->begin(), out->end());
    return true;
  };
  std::vector<Edge> ea;
  std::vector<Edge> eb;
  if (!edges_of(a, na, &ea) || !edges_of(b, nb, &eb)) {
    (void)cudaGetLastError();
    return "the graphs' edges unread";
  }
  if (ea != eb) return std::to_string(ea.size()) + " edges against " + std::to_string(eb.size()) + ", or other ones";
  return {};
}

void PrefillGraphs::stats(ignis_prefill_graph_stats *out) const {
  *out = counted_;
  out->on = on() ? 1u : 0u;
  out->slots = static_cast<uint32_t>(kSlots);
  std::memset(out->off_reason, 0, sizeof(out->off_reason));
  std::memcpy(out->off_reason, off_reason_.data(), std::min(off_reason_.size(), sizeof(out->off_reason) - 1));
}

}  // namespace ignis::flash_next
