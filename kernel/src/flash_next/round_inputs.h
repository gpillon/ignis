// ignis kernel leaf -- a round's inputs taken by its graph from page-locked mapped memory (OURS, ADR
// 0043; GitHub #836).
//
// A round that replays a graph used to stage each of its inputs (the sampling configs, the
// positions, the token ids, the slots, the n-gram rows, ...) with a copy call of its own before the
// launch: on the RTX 5090's host each call costs several microseconds, and the GPU, which has the
// previous round's results handed back already, waits for all of them and the launch. A graph
// captured with take() opens with one kernel that copies the inputs from a block the host writes
// in place, so the host's work before the launch is a memcpy into that block. The kernel writes
// the same bytes into the same buffers the copies wrote, so the round reads the same inputs.
//
// The block is rewritten only by the next round of the same kind, after the host has this round's
// results: the graph's first kernel has read it long before. An eager round stages its inputs as
// before.

#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace ignis::flash_next {

// One input: `bytes` (a multiple of 4) from the block at `offset` (a multiple of 4) into `dst`.
struct InputSegment {
  void *dst;
  uint32_t offset;
  uint32_t bytes;
};

inline constexpr uint32_t kMaxInputSegments = 16;

// A graph's inputs, fixed at its capture.
struct InputCopies {
  InputSegment segment[kMaxInputSegments];
  uint32_t count = 0;

  // Appends a segment; false past kMaxInputSegments or on a size or offset not a multiple of 4.
  bool add(void *dst, std::size_t offset, std::size_t bytes);
};

// The load's mapped block of round inputs.
class MappedInputs {
 public:
  MappedInputs() = default;
  MappedInputs(const MappedInputs &) = delete;
  MappedInputs &operator=(const MappedInputs &) = delete;
  ~MappedInputs();

  // The block, `bytes` long, made once; a later call for no more bytes keeps it. 0, or -1 and
  // *error: graphs are then captured without take() and their rounds stage as before.
  int32_t prepare(std::size_t bytes, std::string *error);
  bool ready() const { return host_ != nullptr; }
  unsigned char *host() const { return host_; }
  std::size_t bytes() const { return bytes_; }

  // Inside a capture: the kernel that copies `copies` from the block into their buffers. 0, or -1
  // and *error.
  int32_t take(const InputCopies &copies, cudaStream_t stream, std::string *error) const;

 private:
  unsigned char *host_ = nullptr;
  const unsigned char *device_ = nullptr;
  std::size_t bytes_ = 0;
};

}  // namespace ignis::flash_next
