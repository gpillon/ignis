// ignis kernel leaf -- the selection a draft step's scored rows go through (GitHub #829, #833; OURS,
// ADR 0043), shared by the FP8 rows' route (draft_vocab.cu) and the four-bit copy's (draft_copy.cu):
// entries in their order, a thread's sorted list, a block's drain of its threads' lists, and a
// softmax mass against its best.

#pragma once

#include <climits>
#include <cstdint>

namespace ignis::flash_next::draft_vocab {

inline constexpr int kTopThreads = 128;   // threads a top block
inline constexpr int32_t kSlice = 2048;   // entries a top block selects from

struct Entry {
  float value;
  int32_t id;
};

__device__ __forceinline__ bool better(const Entry &a, const Entry &b) {
  return a.value > b.value || (a.value == b.value && a.id < b.id);
}

__device__ __forceinline__ Entry sentinel() { return Entry{-__int_as_float(0x7f800000), INT_MAX}; }

template <int K>
__device__ __forceinline__ void insert(Entry (&list)[K], Entry e) {
  if (!better(e, list[K - 1])) return;
#pragma unroll
  for (int i = K - 1; i > 0; --i) {
    // Shift down while the one above is worse than e.
    const bool shift = better(e, list[i - 1]);
    list[i] = shift ? list[i - 1] : (better(e, list[i]) ? e : list[i]);
  }
  if (better(e, list[0])) list[0] = e;
}

// The block's k best of its threads' sorted lists, best first, into out[0..K) (thread 0's view
// after the call; every thread calls it).
template <int K, int THREADS = kTopThreads>
__device__ void drain(Entry (&list)[K], Entry *out) {
  __shared__ Entry heads[THREADS / 32];
  __shared__ int winner_lane[THREADS / 32];
  __shared__ int winner_thread;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  int cursor = 0;
  for (int round = 0; round < K; ++round) {
    Entry head = sentinel();
#pragma unroll
    for (int i = 0; i < K; ++i) head = i == cursor ? list[i] : head;
    Entry best = head;
    int from = lane;
    for (int offset = 16; offset > 0; offset >>= 1) {
      Entry other{__shfl_xor_sync(0xffffffffU, best.value, offset), __shfl_xor_sync(0xffffffffU, best.id, offset)};
      const int other_from = __shfl_xor_sync(0xffffffffU, from, offset);
      if (better(other, best) || (!better(best, other) && other_from < from)) {
        best = other;
        from = other_from;
      }
    }
    if (lane == 0) {
      heads[warp] = best;
      winner_lane[warp] = from;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int w = 0;
      for (int i = 1; i < THREADS / 32; ++i) {
        if (better(heads[i], heads[w])) w = i;
      }
      out[round] = heads[w];
      winner_thread = w * 32 + winner_lane[w];
    }
    __syncthreads();
    if (static_cast<int>(threadIdx.x) == winner_thread) ++cursor;
    __syncthreads();
  }
}

// GitHub #833: the softmax mass of entries against their best, (max, sum of exp(value - max)); an
// empty one is (-inf, 0). Two masses join as one whatever their order: max, a rounded multiply and
// a rounded add (no contraction) are commutative, and the reductions below run in a fixed order,
// so a row's chance has the same bits on every run.
struct Mass {
  float max;
  float sum;
};

__device__ __forceinline__ Mass join(const Mass &a, const Mass &b) {
  const float m = fmaxf(a.max, b.max);
  if (m == -__int_as_float(0x7f800000)) return Mass{m, 0.0F};
  return Mass{m, __fadd_rn(__fmul_rn(a.sum, expf(a.max - m)), __fmul_rn(b.sum, expf(b.max - m)))};
}

}  // namespace ignis::flash_next::draft_vocab
