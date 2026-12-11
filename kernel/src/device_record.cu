// ignis kernel leaf: the device record's reader -- OURS (GitHub #955, launch_plan.h).
//
// A card's properties are read once per device, on its first call, and kept: every launch plan of
// launch_plan.h reads them from here, so no kernel asks the device for its SM count on its own.

#include "launch_plan.h"

#include <cuda_runtime.h>

#include <atomic>
#include <mutex>

namespace ignis::launch_plan {
namespace {

constexpr int kMaxDevices = 64;
std::mutex g_mutex;
DeviceRecord g_records[kMaxDevices];
std::atomic<bool> g_read[kMaxDevices];

}  // namespace

const char *device_record(int device, DeviceRecord *out) {
  if (device < 0 || device >= kMaxDevices) return "the device id is out of range";
  if (!g_read[device].load(std::memory_order_acquire)) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_read[device].load(std::memory_order_relaxed)) {
      int sms = 0, l2 = 0, smem = 0, major = 0, minor = 0;
      if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
          cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device) != cudaSuccess ||
          cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerMultiprocessor, device) != cudaSuccess ||
          cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
          cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) {
        (void)cudaGetLastError();  // consumed here, so no later launch check reads it as its own
        return "the card does not say its SM count, L2 size, shared memory an SM or compute capability";
      }
      if (sms <= 0) return "the card reports no multiprocessor";
      DeviceRecord &r = g_records[device];
      r.sms = sms;
      r.l2_bytes = l2;
      r.smem_per_sm = smem;
      r.major = major;
      r.minor = minor;
      g_read[device].store(true, std::memory_order_release);
    }
  }
  *out = g_records[device];
  return nullptr;
}

const char *current_device_record(DeviceRecord *out) {
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) {
    (void)cudaGetLastError();
    return "no current CUDA device";
  }
  return device_record(device, out);
}

}  // namespace ignis::launch_plan
