// ignis kernel leaf -- a prompt chunk's forward as one captured graph (OURS, ADR 0043; GitHub #878).
// See prefill_graph.h.

#include "prefill_graph.h"

#include "ignis_residency.h"

#include <algorithm>
#include <chrono>
#include <cstring>

namespace ignis::flash_next {

namespace {

uint64_t nanos_since(std::chrono::steady_clock::time_point began) {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - began).count());
}

}  // namespace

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
  for (Slot &slot : slots_) {
    if (slot.exec != nullptr) cudaGraphExecDestroy(slot.exec);
  }
}

void PrefillGraphs::set_on(bool on) {
  on_ = on;
  if (on) off_reason_.clear();
}

void PrefillGraphs::fail(const std::string &why) {
  counted_.failed += 1;
  off_reason_ = why.empty() ? std::string("the chunk's graph failed") : why;
}

int32_t PrefillGraphs::run(cudaStream_t stream, ignis_residency *residency,
                           const std::function<int32_t(std::string *)> &forward,
                           const std::function<void()> &before_fresh_launch, std::string *why) {
  // Rule (a): residency's fork joined before the capture begins.
  (void)ignis_residency_join(residency, stream);
  const auto began = std::chrono::steady_clock::now();
  const cudaError_t begun = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
  if (begun != cudaSuccess) {
    (void)cudaGetLastError();
    *why = std::string("beginning the chunk's capture: ") + cudaGetErrorString(begun);
    return -1;
  }
  std::string error;
  const int32_t forwarded = forward(&error);
  // Rule (b): a forward that stopped after a step with a lookahead left its fork open.
  if (forwarded != 0) (void)ignis_residency_join(residency, stream);
  cudaGraph_t graph = nullptr;
  const cudaError_t ended = cudaStreamEndCapture(stream, &graph);
  counted_.capture_nanos += nanos_since(began);
  const auto drop = [&](const std::string &reason) {
    if (graph != nullptr) cudaGraphDestroy(graph);
    (void)cudaGetLastError();
    // A fork left on the dead capture: one join outside it clears it (ignis_residency_join).
    (void)ignis_residency_join(residency, stream);
    (void)cudaGetLastError();
    *why = reason;
    return -1;
  };
  if (forwarded != 0) return drop("the forward under capture: " + error);
  if (ended != cudaSuccess || graph == nullptr) {
    return drop(std::string("ending the chunk's capture: ") + cudaGetErrorString(ended));
  }
  std::size_t nodes = 0;
  if (cudaGraphGetNodes(graph, nullptr, &nodes) != cudaSuccess) return drop("reading the chunk's graph");

  // The exec of the shape: the kept one of the same node count, updated in place; else the least
  // recently used slot's, instantiated from the capture.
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
  } else {
    slot = &slots_[0];
    for (Slot &s : slots_) {
      if (s.last_use < slot->last_use) slot = &s;
    }
  }
  if (!updated) {
    if (slot->exec != nullptr) {
      cudaGraphExecDestroy(slot->exec);
      slot->exec = nullptr;
    }
    counted_.exec_bytes -= slot->bytes;
    slot->bytes = 0;
    slot->nodes = nodes;
    const auto at = std::chrono::steady_clock::now();
    std::size_t free_before = 0;
    std::size_t free_after = 0;
    std::size_t total = 0;
    const bool measured = cudaMemGetInfo(&free_before, &total) == cudaSuccess;
    const cudaError_t made = cudaGraphInstantiate(&slot->exec, graph, 0);
    if (made != cudaSuccess) {
      slot->exec = nullptr;
      slot->nodes = 0;
      return drop(std::string("instantiating the chunk's graph: ") + cudaGetErrorString(made));
    }
    if (measured && cudaMemGetInfo(&free_after, &total) == cudaSuccess && free_after < free_before) {
      slot->bytes = free_before - free_after;
    }
    counted_.instantiate_nanos += nanos_since(at);
    counted_.instantiated += 1;
    counted_.exec_bytes += slot->bytes;
    counted_.peak_exec_bytes = std::max(counted_.peak_exec_bytes, counted_.exec_bytes);
    if (before_fresh_launch) before_fresh_launch();
  } else {
    counted_.updated += 1;
  }
  slot->last_use = ++uses_;
  const cudaError_t launched = cudaGraphLaunch(slot->exec, stream);
  if (launched != cudaSuccess) return drop(std::string("launching the chunk's graph: ") + cudaGetErrorString(launched));
  // GitHub #951: the capture destroyed once the card has the exec's launch, so its host time (about
  // 2 ms of a 16,384-token chunk) is not the card's idle time.
  cudaGraphDestroy(graph);
  counted_.graphed += 1;
  return 0;
}

void PrefillGraphs::stats(ignis_prefill_graph_stats *out) const {
  *out = counted_;
  out->on = on() ? 1u : 0u;
  out->slots = static_cast<uint32_t>(kSlots);
  std::memset(out->off_reason, 0, sizeof(out->off_reason));
  std::memcpy(out->off_reason, off_reason_.data(), std::min(off_reason_.size(), sizeof(out->off_reason) - 1));
}

}  // namespace ignis::flash_next
