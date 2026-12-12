// The expert residency's copies beside a bench's calls (GitHub #956, #958): what a prompt's kernels run beside on
// a card that does not hold every expert. The bench's own directory, kernel/src among its includes.
#ifndef IGNIS_TESTS_COPIES_BESIDE_H
#define IGNIS_TESTS_COPIES_BESIDE_H

#include "moe_fixture.h"
#include "residency_copy.cuh"

#include <cuda_runtime.h>

#include <atomic>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace {

using moe_test::DeviceBytes;

// The expert residency's prefetch copy (launched as residency.cu does) on a stream of its own for as long as
// it lives, one launch after another, two on the way: about 10 ms of copies from the mapped host memory each,
// as a prompt read on a card that does not hold every expert runs them beside its dense products.
class CopiesBeside {
 public:
  CopiesBeside() : to_(kBytes), jobs_(sizeof(Job)), count_(sizeof(uint32_t)) {
    MOE_CUDA(cudaHostAlloc(&from_, kBytes, cudaHostAllocMapped));
    std::memset(from_, 1, kBytes);
    const Job job{static_cast<const uint4 *>(from_), static_cast<uint4 *>(to_.p), kBytes / sizeof(uint4)};
    const uint32_t one = 1;
    MOE_CUDA(cudaMemcpy(jobs_.p, &job, sizeof(job), cudaMemcpyHostToDevice));
    MOE_CUDA(cudaMemcpy(count_.p, &one, sizeof(one), cudaMemcpyHostToDevice));
    thread_ = std::thread([this] { run(); });
    while (launched_.load() < 2) std::this_thread::yield();
  }
  ~CopiesBeside() {
    stop_.store(true);
    thread_.join();
    (void)cudaFreeHost(from_);
  }

 private:
  static constexpr size_t kBytes = size_t{128} << 20;
  void run() {
    MOE_CUDA(cudaSetDevice(0));
    MOE_CUDA(copy_jobs_prepare());
    ignis::launch_plan::DeviceRecord card;
    if (const char *why = ignis::launch_plan::current_device_record(&card)) throw std::runtime_error(why);
    const ignis::launch_plan::CopyLaunch plan = ignis::launch_plan::copy_launch(card, 16);
    cudaStream_t stream;
    MOE_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaEvent_t done[2];
    for (cudaEvent_t &e : done) MOE_CUDA(cudaEventCreateWithFlags(&e, cudaEventBlockingSync));
    for (int i = 0; !stop_.load(); ++i) {
      MOE_CUDA(cudaEventSynchronize(done[i & 1]));
      MOE_CUDA(launch_copy_jobs(plan, static_cast<const Job *>(jobs_.p), static_cast<const uint32_t *>(count_.p), stream));
      MOE_CUDA(cudaEventRecord(done[i & 1], stream));
      launched_.fetch_add(1);
    }
    MOE_CUDA(cudaStreamSynchronize(stream));
    for (cudaEvent_t &e : done) MOE_CUDA(cudaEventDestroy(e));
    MOE_CUDA(cudaStreamDestroy(stream));
  }
  void *from_ = nullptr;
  DeviceBytes to_, jobs_, count_;
  std::atomic<bool> stop_{false};
  std::atomic<int> launched_{0};
  std::thread thread_;
};

}  // namespace

#endif  // IGNIS_TESTS_COPIES_BESIDE_H
