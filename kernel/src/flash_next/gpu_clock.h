// ignis kernel leaf -- how long the GPU has worked on a load's prompts and rounds, by its own clock
// and with no tracer (OURS, GitHub #811): the measurement switch IGNIS_ROUND_TIMING=1, read at each
// graph capture as the 27B's round timing is (kernel/src/step.cu). Each piece of work a call waits
// for is stamped by an event queued before it and one queued after it; off, each call below is one
// test of a bool. What the GPU did not work is the caller's to tell: the wall time less this.
#pragma once

#include <cuda_runtime.h>

#include <string>

namespace ignis::flash_next {

class GpuClock {
 public:
  // Turns the stamps on or off and starts from zero; false with *error when CUDA makes no event.
  bool enable(bool on, std::string *error) {
    on_ = false;
    worked_ms_ = 0.0;
    for (cudaEvent_t *event : {&begin_, &end_}) {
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
    if (on_) began_ = cudaEventRecord(begin_, stream) == cudaSuccess;
  }
  void end(cudaStream_t stream) {
    if (on_) ended_ = began_ && cudaEventRecord(end_, stream) == cudaSuccess;
  }

  // Counts the piece. A caller that took the piece's results through mapped memory (GitHub #820)
  // did not synchronize the stream: its end stamp is waited for here, and only while the clock runs.
  void add() {
    float ms = 0.0F;
    if (on_ && ended_ && cudaEventSynchronize(end_) == cudaSuccess &&
        cudaEventElapsedTime(&ms, begin_, end_) == cudaSuccess) {
      worked_ms_ += ms;
    }
    began_ = ended_ = false;
  }

  double worked_ms() const { return worked_ms_; }

  void destroy() {
    if (begin_ != nullptr) cudaEventDestroy(begin_);
    if (end_ != nullptr) cudaEventDestroy(end_);
    begin_ = end_ = nullptr;
  }

 private:
  bool on_ = false;
  bool began_ = false;
  bool ended_ = false;
  cudaEvent_t begin_ = nullptr;
  cudaEvent_t end_ = nullptr;
  double worked_ms_ = 0.0;
};

}  // namespace ignis::flash_next
