// ignis kernel leaf -- how long the GPU has worked on a load's prompts and rounds, by its own clock
// and with no tracer (OURS, GitHub #811): the measurement switch IGNIS_ROUND_TIMING=1, read at each
// graph capture as the 27B's round timing is (kernel/src/step.cu). Each piece of work a call waits
// for is stamped by an event queued before it and one queued after it; off, each call below is one
// test of a bool. What the GPU did not work is the caller's to tell: the wall time less this.
//
// GitHub #836: each round's graph launch, by kind (a plain round's graph, a verify round's pass, its
// commit). On the GPU's clock, of its work: from the round's first input copy (`begin`) to its
// graph's first node, and of it from the copies' end; under the switch each graph opens with a node
// that stamps one event (`head`, at its capture) and the caller stamps another after the round's
// copies (`staged`). On the host's clock: the input copies' calls, the launch's call (the residency
// join before it too), and the queue's flush after it. GitHub #867: and by kind, the piece's own
// begin-to-end time (`worked`), which `add` already measures: no event and no wait of its own.
#pragma once

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <string>

#include "ignis_step.h"

namespace ignis::flash_next {

enum LaunchKind : int { kRoundLaunch = 0, kPassLaunch = 1, kCommitLaunch = 2 };

class GpuClock {
 public:
  using Clock = std::chrono::steady_clock;

  // Turns the stamps on or off and starts from zero; false with *error when CUDA makes no event.
  bool enable(bool on, std::string *error) {
    on_ = false;
    worked_ms_ = 0.0;
    launches_ = ignis_launch_wait{};
    for (cudaEvent_t *event : {&begin_, &end_, &staged_event_, &head_}) {
      const cudaError_t e = !on || *event != nullptr ? cudaSuccess : cudaEventCreate(event);
      if (e != cudaSuccess) {
        *error = std::string("IGNIS_ROUND_TIMING: cudaEventCreate: ") + cudaGetErrorString(e);
        return false;
      }
    }
    on_ = on;
    return true;
  }

  // Before the first copy or kernel of a piece of work, and after its last.
  void begin(cudaStream_t stream) {
    if (!on_) return;
    began_at_ = Clock::now();
    began_ = cudaEventRecord(begin_, stream) == cudaSuccess;
  }
  void end(cudaStream_t stream) {
    if (on_) ended_ = began_ && cudaEventRecord(end_, stream) == cudaSuccess;
  }

  // In a capture, first: the graph's head node stamps `head_` at each launch. False only when the
  // node could not be added, which fails the capture as any of its calls does.
  bool head(cudaStream_t stream) const {
    return !on_ || cudaEventRecordWithFlags(head_, stream, cudaEventRecordExternal) == cudaSuccess;
  }
  // After the round's input copies, before the launch of a graph of `kind` that `head` opened; then
  // after the launch's call, and after the queue's flush (at once where the caller does not flush).
  void staged(cudaStream_t stream, LaunchKind kind) {
    if (!on_) return;
    staged_at_ = Clock::now();
    kind_ = kind;
    staged_ = began_ && cudaEventRecord(staged_event_, stream) == cudaSuccess;
  }
  void launched() {
    if (on_ && staged_) launched_at_ = Clock::now();
  }
  void flushed() {
    if (on_ && staged_) flushed_at_ = Clock::now();
  }

  // Counts the piece. A caller that took the piece's results through mapped memory (GitHub #820)
  // did not synchronize the stream: its end stamp is waited for here, and only while the clock runs.
  void add() {
    float ms = 0.0F;
    if (on_ && ended_ && cudaEventSynchronize(end_) == cudaSuccess &&
        cudaEventElapsedTime(&ms, begin_, end_) == cudaSuccess) {
      worked_ms_ += ms;
      float card = 0.0F;
      float tail = 0.0F;
      if (staged_ && cudaEventElapsedTime(&card, begin_, head_) == cudaSuccess &&
          cudaEventElapsedTime(&tail, staged_event_, head_) == cudaSuccess) {
        const auto ns = [](double ms) { return static_cast<uint64_t>(ms * 1e6); };
        const auto between = [](Clock::time_point a, Clock::time_point b) {
          return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
        };
        launches_.launches[kind_] += 1;
        // GitHub #867: the piece's own begin-to-end time, already measured above, by its kind.
        launches_.worked_nanos[kind_] += ns(ms);
        launches_.card_nanos[kind_] += ns(card);
        launches_.staged_nanos[kind_] += ns(tail);
        launches_.copies_nanos[kind_] += between(began_at_, staged_at_);
        launches_.call_nanos[kind_] += between(staged_at_, launched_at_);
        launches_.flush_nanos[kind_] += between(launched_at_, flushed_at_);
      }
    }
    began_ = ended_ = staged_ = false;
  }

  double worked_ms() const { return worked_ms_; }
  void launch_wait(ignis_launch_wait *out) const { *out = launches_; }

  void destroy() {
    for (cudaEvent_t *event : {&begin_, &end_, &staged_event_, &head_}) {
      if (*event != nullptr) cudaEventDestroy(*event);
      *event = nullptr;
    }
  }

 private:
  bool on_ = false;
  bool began_ = false;
  bool ended_ = false;
  bool staged_ = false;
  LaunchKind kind_ = kRoundLaunch;
  cudaEvent_t begin_ = nullptr;
  cudaEvent_t end_ = nullptr;
  cudaEvent_t staged_event_ = nullptr;
  cudaEvent_t head_ = nullptr;
  double worked_ms_ = 0.0;
  ignis_launch_wait launches_{};
  Clock::time_point began_at_{};
  Clock::time_point staged_at_{};
  Clock::time_point launched_at_{};
  Clock::time_point flushed_at_{};
};

}  // namespace ignis::flash_next
