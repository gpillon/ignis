// ignis kernel leaf: tensor maps kept by what they encode -- OURS.
//
// The review of spec #954: a persistent GEMM's weight side is the same region at every call (a matrix's
// codes and its scales, at the address the load placed them), so its tensor maps are encoded once and
// kept, not at each launch. A map is a pure function of what it encodes (the address, the dimensions,
// the strides, the box, the swizzle), never of the bytes there, so a map kept for a key is the map the
// driver would encode for it now: an address reused for another matrix of the same shape reads its new
// bytes through the same map. The activation side changes at every call and is encoded at each launch.
// Bounded: at most kTensorMapMemoEntries maps, the whole memo dropped when it is full (a load's weights
// are a few hundred).
#pragma once

#include <cuda.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace ignis {

inline constexpr std::size_t kTensorMapMemoEntries = 4096;

// Everything cuTensorMapEncodeTiled reads of a map of rank 1 or 2 (unit element strides, no interleave,
// the L2's 128-byte promotion, no fill).
struct TensorMapKey {
  const void *base = nullptr;
  uint32_t type = 0;
  uint32_t rank = 0;
  uint64_t dims[2] = {};
  uint64_t stride = 0;  // a row's bytes (a one-dimensional map reads none)
  uint32_t box[2] = {};
  uint32_t swizzle = 0;
  bool operator==(const TensorMapKey &o) const {
    return base == o.base && type == o.type && rank == o.rank && dims[0] == o.dims[0] && dims[1] == o.dims[1] &&
           stride == o.stride && box[0] == o.box[0] && box[1] == o.box[1] && swizzle == o.swizzle;
  }
};

struct TensorMapKeyHash {
  std::size_t operator()(const TensorMapKey &k) const {
    uint64_t h = reinterpret_cast<uintptr_t>(k.base);
    for (const uint64_t v : {uint64_t(k.type) << 32 | k.rank, k.dims[0], k.dims[1], k.stride,
                             uint64_t(k.box[0]) << 32 | k.box[1], uint64_t(k.swizzle)}) {
      h = (h ^ v) * 0x100000001b3ull;
    }
    return static_cast<std::size_t>(h);
  }
};

// The map of `key` into *map: the kept one, or encoded now and kept. CUDA_SUCCESS, or the driver's error
// (nothing kept).
inline CUresult kept_tensor_map(CUtensorMap *map, const TensorMapKey &key) {
  static std::mutex mutex;
  static std::unordered_map<TensorMapKey, CUtensorMap, TensorMapKeyHash> kept;
  {
    std::lock_guard<std::mutex> lock(mutex);
    if (const auto it = kept.find(key); it != kept.end()) {
      std::memcpy(map, &it->second, sizeof(CUtensorMap));
      return CUDA_SUCCESS;
    }
  }
  const cuuint64_t dims[2] = {key.dims[0], key.dims[1]}, strides[1] = {key.stride};
  const cuuint32_t box[2] = {key.box[0], key.box[1]}, unit[2] = {1, 1};
  const CUresult r = cuTensorMapEncodeTiled(map, static_cast<CUtensorMapDataType>(key.type), key.rank,
                                            const_cast<void *>(key.base), dims, strides, box, unit,
                                            CU_TENSOR_MAP_INTERLEAVE_NONE, static_cast<CUtensorMapSwizzle>(key.swizzle),
                                            CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) return r;
  std::lock_guard<std::mutex> lock(mutex);
  if (kept.size() >= kTensorMapMemoEntries) kept.clear();
  kept.emplace(key, *map);
  return CUDA_SUCCESS;
}

}  // namespace ignis
