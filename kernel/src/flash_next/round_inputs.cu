// ignis kernel leaf -- a round's inputs taken by its graph from page-locked mapped memory (OURS, ADR
// 0043; GitHub #836). See round_inputs.h.

#include "round_inputs.h"

namespace ignis::flash_next {

namespace {

// One block a segment: its words from the block, read past the caches (the host rewrites the block
// between replays), into the buffer.
__global__ void take_kernel(const unsigned char *block, InputCopies copies) {
  const InputSegment s = copies.segment[blockIdx.x];
  const auto *src = reinterpret_cast<const uint32_t *>(block + s.offset);
  auto *dst = static_cast<uint32_t *>(s.dst);
  for (uint32_t i = threadIdx.x; i < s.bytes / 4; i += blockDim.x) dst[i] = __ldcv(src + i);
}

}  // namespace

bool InputCopies::add(void *dst, std::size_t offset, std::size_t bytes) {
  if (count == kMaxInputSegments || offset % 4 != 0 || bytes % 4 != 0 || offset > UINT32_MAX || bytes > UINT32_MAX) {
    return false;
  }
  if (bytes == 0) return true;
  segment[count++] = InputSegment{dst, static_cast<uint32_t>(offset), static_cast<uint32_t>(bytes)};
  return true;
}

MappedInputs::~MappedInputs() {
  if (host_ != nullptr) cudaFreeHost(host_);
}

int32_t MappedInputs::prepare(std::size_t bytes, std::string *error) {
  if (host_ != nullptr && bytes <= bytes_) return 0;
  if (host_ != nullptr) {
    cudaFreeHost(host_);
    host_ = nullptr;
    device_ = nullptr;
    bytes_ = 0;
  }
  void *host = nullptr;
  cudaError_t err = cudaHostAlloc(&host, bytes, cudaHostAllocMapped | cudaHostAllocPortable);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    *error = std::string("cudaHostAlloc(mapped) of the round inputs' block: ") + cudaGetErrorString(err);
    return -1;
  }
  void *device = nullptr;
  err = cudaHostGetDevicePointer(&device, host, 0);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    cudaFreeHost(host);
    *error = std::string("cudaHostGetDevicePointer of the round inputs' block: ") + cudaGetErrorString(err);
    return -1;
  }
  host_ = static_cast<unsigned char *>(host);
  device_ = static_cast<const unsigned char *>(device);
  bytes_ = bytes;
  return 0;
}

int32_t MappedInputs::take(const InputCopies &copies, cudaStream_t stream, std::string *error) const {
  if (host_ == nullptr) {
    *error = "the round inputs' block was not made";
    return -1;
  }
  for (uint32_t i = 0; i < copies.count; ++i) {
    if (static_cast<std::size_t>(copies.segment[i].offset) + copies.segment[i].bytes > bytes_) {
      *error = "a round input past the end of its block";
      return -1;
    }
  }
  if (copies.count == 0) return 0;
  take_kernel<<<copies.count, 256, 0, stream>>>(device_, copies);
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    *error = std::string("the round inputs' take: ") + cudaGetErrorString(err);
    return -1;
  }
  return 0;
}

}  // namespace ignis::flash_next
