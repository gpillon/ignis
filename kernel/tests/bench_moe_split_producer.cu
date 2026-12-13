// The split gate/up's producer-rate probe (GitHub #959) -- OURS. A report, not a pass/fail: a tool
// and not a CTest. Run it with the card to itself.
//
// prefill_w8a8_gate_up_split128_kernel<16> (kernel/src/moe_prefill_w8a8.cu: 16 consumer warps run the
// MMAs of a 128 x 256 tile, 4 producer warps decode every column tile's weights into the consumers'
// slots, one CTA of 640 threads at 96 registers an SM) lost to the 128-row tile because its producers
// delivered 4.0 decoded weights a clock an SM under Nsight, 1.0 a producer warp, where round 1's probe
// had a producer warp alone at ~3.4. Every arm here runs the kernel's producer loop (split128_produce
// and its decode_u8, copied) on Qwen4-35B-A3B's gate/up at K = 3, one CTA of the kernel's shared memory
// an SM, 16 k-blocks of 4 tiles a producer warp, and adds the kernel's conditions one at a time:
//
//   lone128     the 4 producer warps alone (128 threads), their words resident in shared memory
//   lone640     the kernel's 640-thread CTA at its 96-register cap, the consumer warps exiting at once
//   nostore     lone640 without the fragments' stores into the slots (the decode alone)
//   words-l2    lone640, the words staged from global memory by the kernel's cp.async ring, 16
//               experts' gate/up (12.6 MB, inside the L2)
//   words-dram  the same over 256 experts (201 MB)
//   poll        16 consumer warps resident, polling an mbarrier the producers complete at their end
//   drain       the hand-off: a consumer waits its slot's FULL, reads its 8 fragments, arrives EMPTY
//   mma-only    the consumers' stages and MMAs alone (the producers exit), 64 k-blocks
//   free        the consumers' stages and MMAs beside the producers, 64 k-blocks, with no hand-off (a
//               cheat: they multiply whatever their slot holds, so they never starve): producers beside
//               consumers that issue IMMA flat out
//   full        the kernel's main loop: split128_consume (Fed 16) and split128_produce, the input and the
//               words from global memory, at 128 rows (m = 8) or 64 (m = 4)
// The consumers' waits are the kernel's (try_wait in a loop), or (`-sleep`) test_wait with a
// __nanosleep between polls, or (`-hint`) try_wait with a suspend-time hint.
//
// Every CTA records clock64 and %globaltimer: a producer warp's rate is its 131,072 weights over its
// own loop's clocks; the CTA's, its 524,288 weights over the CTA's clocks (one CTA an SM, so weights a
// clock an SM); the launch's, every CTA's weights over the launch's time at the SM clock the CTAs
// measured. The arms with the hand-off check their accumulators bit for bit against each other.
//
//   ignis_kernel_moe_split_producer_bench [--reps N] [--waves N] [--smoke]

#include "trellis_decode.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#define CK(x)                                                                                          \
  do {                                                                                                 \
    cudaError_t e_ = (x);                                                                              \
    if (e_ != cudaSuccess) {                                                                           \
      std::printf("CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__);                    \
      std::exit(1);                                                                                    \
    }                                                                                                  \
  } while (0)

namespace {

// Qwen4-35B-A3B's gate/up, the split tile's shape (QSplit128<16>).
constexpr int kK2 = 6;  // K = 3
constexpr int kHidden = 2048;
constexpr int kInter = 512;
constexpr int kTilesN = 2 * kInter / 16;  // trellis column tiles of gate/up
constexpr int kABlocks = kHidden / 128;
constexpr int kWords = ignis_trellis::tile_words(kK2);
constexpr size_t kExpertWords = static_cast<size_t>(kABlocks) * 8 * kTilesN * kWords;  // 786,432 B
constexpr int kConsumers = 16;
constexpr int kProducers = 4;
constexpr int kRows = 128;
constexpr int kM = kRows / 16;
constexpr int kStages = 3;
constexpr int kWordSlots = 4;
constexpr int kConsumerThreads = 32 * kConsumers;
constexpr size_t kAStageBytes = 128u * kRows;
constexpr size_t kScalesOffset = kAStageBytes;
constexpr size_t kStageBytes = kScalesOffset + sizeof(float) * kRows;
constexpr size_t kSlotsOffset = kStages * kStageBytes + sizeof(float) * kRows;  // past the term slot
constexpr size_t kSlotBytes = 8 * 32 * sizeof(uint2);
constexpr size_t kWordsBytes = 8 * sizeof(uint32_t) * ignis_trellis::tile_words(8);
constexpr size_t kWordsOffset = kSlotsOffset + kConsumers * kSlotBytes;
constexpr size_t kBarsOffset = kWordsOffset + kProducers * kWordSlots * kWordsBytes;
constexpr int kBars = 2 * kStages + 2 * kConsumers + 1;  // stages' full, empty; slots' full, empty; poll
constexpr size_t kSmemBytes = kBarsOffset + sizeof(uint64_t) * kBars;
static_assert(kSmemBytes > 102400 / 2, "one CTA an SM, as the kernel's");
constexpr int kTilesPerProducer = kABlocks * kConsumers / kProducers;  // 64
constexpr double kProducerWeights = kTilesPerProducer * 2048.0;     // 131,072
constexpr double kCtaWeights = kProducers * kProducerWeights;       // 524,288
constexpr int kFreeBlocks = 4 * kABlocks;  // the consumers' k-blocks where nothing paces them
constexpr int kItemsBuf = 32;              // input items held (8 MB): the input's reads stay in the L2
constexpr int kClk = 64;                   // [0, 20) a warp's start, [20, 40) its end, 40 CTA start, 41 its ns, [42, 62) a warp's end ns

enum Cons : int { kAlone, kExit, kPoll, kDrain, kMmaOnly, kFree, kFull };
enum Flags : int { fGlobal = 1, fHandoff = 2, fNoStore = 4 };

// ---- kernel/src/moe_prefill_w8a8.cu's pieces, verbatim ---------------------------------------------

__device__ __forceinline__ void mma_s8u8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

struct StatePlan {
  int kind;
  int rb;
  int k;
};
__host__ __device__ constexpr int state_r(int k2, int j) { return ignis_trellis::state_shift(k2, j) - 32; }
__host__ __device__ constexpr bool has_state_r(int k2, int r) {
  for (int j = 0; j < 8; ++j) {
    if (state_r(k2, j) == r) return true;
  }
  return false;
}
__host__ __device__ constexpr StatePlan state_plan(int k2, int j) {
  const int r = state_r(k2, j);
  if (r == 16) return StatePlan{1, 0, 0};
  if (r >= 0 && r % 8 == 0) return StatePlan{2, 0, r / 8};
  if (has_state_r(k2, r - 8)) return StatePlan{2, r - 8, 1};
  if (has_state_r(k2, r + 8)) return StatePlan{2, r, 0};
  return StatePlan{0, 0, 0};
}
template <int R>
__device__ __forceinline__ uint32_t window_at(uint32_t hi, uint32_t lo) {
  if constexpr (R >= 0) {
    return hi >> R;
  } else {
    return __funnelshift_r(lo, hi, 32 + R);
  }
}
template <int K2, int J>
__device__ __forceinline__ uint32_t state_code(uint32_t hi, uint32_t lo) {
  constexpr StatePlan sp = state_plan(K2, J);
  uint32_t state;
  if constexpr (sp.kind == 1) {
    state = hi >> 16;
  } else if constexpr (sp.kind == 2) {
    state = __byte_perm(window_at<sp.rb>(hi, lo), 0u, 0x4400u | ((sp.k + 1) << 4) | sp.k);
  } else {
    state = window_at<state_r(K2, J)>(hi, lo) & 0xFFFFu;
  }
  return __dp4a(state * ignis_trellis::kMul1, 0x40404040u, 128u);
}
template <int K2>
__device__ __forceinline__ void decode_u8(uint32_t word0, uint32_t word1, const ignis_trellis::LanePlan &plan,
                                          uint32_t &half0, uint32_t &half1) {
  const uint64_t window = ((static_cast<uint64_t>(word0) << 32) | word1) << plan.off;
  const uint32_t hi = static_cast<uint32_t>(window >> 32), lo = static_cast<uint32_t>(window);
  const uint32_t d0 = state_code<K2, 0>(hi, lo), d1 = state_code<K2, 1>(hi, lo);
  const uint32_t d2 = state_code<K2, 2>(hi, lo), d3 = state_code<K2, 3>(hi, lo);
  const uint32_t d4 = state_code<K2, 4>(hi, lo), d5 = state_code<K2, 5>(hi, lo);
  const uint32_t d6 = state_code<K2, 6>(hi, lo), d7 = state_code<K2, 7>(hi, lo);
  half0 = __byte_perm(__byte_perm(d0, d1, 0x0051), __byte_perm(d2, d3, 0x0051), 0x5410);
  half1 = __byte_perm(__byte_perm(d4, d5, 0x0051), __byte_perm(d6, d7, 0x0051), 0x5410);
}

__device__ __forceinline__ int q_offset(int r, int c) { return (r * 8 + (c ^ (r & 7))) * 16; }
__device__ __forceinline__ uint32_t q_smem(const void *p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cp_async4(uint32_t dst, const void *src, int bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp_async16(void *smem, const void *gmem) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(q_smem(smem)), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void *smem) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(q_smem(smem)));
}
__device__ __forceinline__ void s_bar_init(uint64_t *b, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" ::"r"(q_smem(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void s_bar_arrive(uint64_t *b) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared.b64 st, [%0];\n}\n" ::"r"(q_smem(b)) : "memory");
}
__device__ __forceinline__ void s_bar_arrive_copies(uint64_t *b) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" ::"r"(q_smem(b)) : "memory");
}
// The kernel's wait.
__device__ __forceinline__ void s_bar_wait(uint64_t *b, uint32_t parity) {
  uint32_t done = 0;
#if __CUDA_ARCH__ >= 900
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(done)
                 : "r"(q_smem(b)), "r"(parity)
                 : "memory");
  } while (!done);
#else
  for (;;) {
    asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(done)
                 : "r"(q_smem(b)), "r"(parity)
                 : "memory");
    if (done) break;
    __nanosleep(20);
  }
#endif
}

// ---- the probe's ----------------------------------------------------------------------------------

constexpr int kSleepNs = 64;
constexpr uint32_t kSuspendHintNs = 10000;

// A consumer's wait: 0 the kernel's, 1 test_wait with a sleep between polls, 2 try_wait with a hint.
template <int Mode>
__device__ __forceinline__ void wait_bar(uint64_t *b, uint32_t parity) {
#if __CUDA_ARCH__ >= 900
  if constexpr (Mode == 0) {
    s_bar_wait(b, parity);
    return;
  } else if constexpr (Mode == 2) {
    uint32_t done = 0;
    do {
      asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n"
                   : "=r"(done)
                   : "r"(q_smem(b)), "r"(parity), "n"(kSuspendHintNs)
                   : "memory");
    } while (!done);
    return;
  }
#endif
  for (;;) {
    uint32_t done;
    asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(done)
                 : "r"(q_smem(b)), "r"(parity)
                 : "memory");
    if (done) break;
    __nanosleep(kSleepNs);
  }
}

__device__ __forceinline__ uint32_t hash32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;\n" : "=l"(t));
  return t;
}

__device__ __forceinline__ int split128_column(int t, int rs0, int rs1) { return t < 8 ? rs0 + t : rs1 + t - 8; }

// split128_produce (Fed 16): the warp's consumers q + 4 j, each k-block's, each tile's words staged
// kWordSlots - 1 tiles ahead (fGlobal; else the ring holds words written once), decoded, stored into
// the consumer's slot (unless fNoStore) behind its EMPTY and announced by its FULL (fHandoff).
template <int K2, int F>
__device__ uint32_t produce(unsigned char *smem, const uint32_t *trellis, int rs0, int rs1, int q) {
  constexpr int words = ignis_trellis::tile_words(K2);
  constexpr int chunks = words / 4;
  constexpr int per = kConsumers / kProducers;
  const int lane = threadIdx.x & 31;
  const ignis_trellis::LanePlan plan = ignis_trellis::lane_plan(K2, lane);
  uint32_t *own = reinterpret_cast<uint32_t *>(smem + kWordsOffset + q * kWordSlots * kWordsBytes);
  uint64_t *bars = reinterpret_cast<uint64_t *>(smem + kBarsOffset) + 2 * kStages;
  const int total = per * kABlocks;
  const auto consumer = [&](int j) { return q + 4 * j; };
  const auto stage_words = [&](int i) {
    if constexpr ((F & fGlobal) != 0) {
      if (i < total) {
        const int kb = i / per, col = split128_column(consumer(i % per), rs0, rs1);
        uint32_t *dst = own + (i % kWordSlots) * (kWordsBytes / sizeof(uint32_t));
        for (int c = lane; c < 8 * chunks; c += 32) {
          const int kt = c / chunks, r = c % chunks;
          cp_async16(dst + kt * words + 4 * r, trellis + (static_cast<size_t>(kb * 8 + kt) * kTilesN + col) * words + 4 * r);
        }
      }
      cp_async_commit();
    }
  };
  uint32_t sink = 0;
  for (int i = 0; i < kWordSlots - 1; ++i) stage_words(i);
  for (int i = 0; i < total; ++i) {
    if constexpr ((F & fGlobal) != 0) cp_async_wait<kWordSlots - 2>();
    __syncwarp();
    stage_words(i + kWordSlots - 1);
    const uint32_t *src = own + (i % kWordSlots) * (kWordsBytes / sizeof(uint32_t));
    uint32_t h[4][2][2];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        const uint32_t *tile = src + (2 * ks + kh) * words;
        decode_u8<K2>(tile[plan.w0], tile[plan.w1], plan, h[ks][0][kh], h[ks][1][kh]);
      }
    }
    const int kb = i / per, w = consumer(i % per);
    if constexpr ((F & fHandoff) != 0) {
      if (kb > 0) s_bar_wait(bars + kConsumers + w, static_cast<uint32_t>(kb - 1) & 1u);
    }
    if constexpr ((F & fNoStore) != 0) {
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) sink ^= h[ks][0][0] ^ h[ks][0][1] ^ h[ks][1][0] ^ h[ks][1][1];
    } else {
      uint2 *dst = reinterpret_cast<uint2 *>(smem + kSlotsOffset + w * kSlotBytes) + lane;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) dst[(2 * ks + hf) * 32] = make_uint2(h[ks][hf][0], h[ks][hf][1]);
      }
    }
    if constexpr ((F & fHandoff) != 0) s_bar_arrive(bars + w);
  }
  return sink;
}

// split128_stage without a warp's own tile (Fed 16): k-block kb's rows' input and scales.
__device__ __forceinline__ void stage_a(unsigned char *stage, const int8_t *a, const float *scales, int rows, int mblocks, int kb) {
  const uint32_t base = q_smem(stage);
  const int t = static_cast<int>(threadIdx.x), ch = t & 7;
  constexpr int kRowStep = kConsumerThreads / 8;
#pragma unroll
  for (int i = 0; i < kRows / kRowStep; ++i) {
    const int row = (t >> 3) + kRowStep * i;
    if (row < 16 * mblocks) {
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(base + q_offset(row, ch)),
                   "l"(a + (row < rows ? row : 0) * kHidden + kb * 128 + 16 * ch), "r"(row < rows ? 16 : 0));
    }
  }
  if (t < kRows) cp_async4(base + kScalesOffset + 4 * t, scales + (t < rows ? t : 0) * kABlocks + kb, t < rows ? 4 : 0);
}

// split128_consume (Fed 16), its waits by Mode: the stages' input by cp.async, the slot's fragments
// behind its FULL (Slot), the MMAs and folds of q_mma. kblocks past kABlocks wrap the input's blocks.
template <int Mode, bool Slot>
__device__ void consume(unsigned char *smem, int kblocks, const int8_t *a, const float *scales, int rows, float (&acc)[kM][2][4]) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int g = lane >> 2;
  const int mblocks = (rows + 15) / 16;
  uint64_t *full = reinterpret_cast<uint64_t *>(smem + kBarsOffset), *empty = full + kStages;
  uint64_t *slot_full = empty + kStages + warp, *slot_empty = slot_full + kConsumers;
  const uint2 *frag = reinterpret_cast<const uint2 *>(smem + kSlotsOffset + warp * kSlotBytes) + lane;
#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    if (s < kblocks) {
      stage_a(smem + s * kStageBytes, a, scales, rows, mblocks, s % kABlocks);
      s_bar_arrive_copies(full + s);
    }
  }
  for (int kb = 0; kb < kblocks; ++kb) {
    const int s = kb % kStages;
    const unsigned char *stage = smem + s * kStageBytes;
    wait_bar<Mode>(full + s, static_cast<uint32_t>(kb / kStages) & 1u);
    uint32_t bf[4][2][2];
    if constexpr (Slot) wait_bar<Mode>(slot_full, static_cast<uint32_t>(kb) & 1u);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const uint2 v = frag[(2 * ks + hf) * 32];
        bf[ks][hf][0] = v.x;
        bf[ks][hf][1] = v.y;
      }
    }
    if constexpr (Slot) s_bar_arrive(slot_empty);
    const float *sc = reinterpret_cast<const float *>(stage + kScalesOffset);
#pragma unroll
    for (int mi = 0; mi < kM; ++mi) {
      if (mi >= mblocks) break;
      int sums[2][4] = {};
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t af[4];
        ldmatrix_x4(af, stage + q_offset(mi * 16 + (lane & 15), 2 * ks + (lane >> 4)));
        mma_s8u8(sums[0], af, bf[ks][0][0], bf[ks][0][1]);
        mma_s8u8(sums[1], af, bf[ks][1][0], bf[ks][1][1]);
      }
      const float s0 = sc[mi * 16 + g], s1 = sc[mi * 16 + g + 8];
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        acc[mi][hf][0] = fmaf(s0, static_cast<float>(sums[hf][0]), acc[mi][hf][0]);
        acc[mi][hf][1] = fmaf(s0, static_cast<float>(sums[hf][1]), acc[mi][hf][1]);
        acc[mi][hf][2] = fmaf(s1, static_cast<float>(sums[hf][2]), acc[mi][hf][2]);
        acc[mi][hf][3] = fmaf(s1, static_cast<float>(sums[hf][3]), acc[mi][hf][3]);
      }
    }
    __syncwarp();
    if (lane == 0) s_bar_arrive(empty + s);
    const int next = kb + kStages - 1;
    if (next < kblocks) {
      const int r = next % kStages;
      if (kb > 0) wait_bar<Mode>(empty + r, static_cast<uint32_t>((kb - 1) / kStages) & 1u);
      stage_a(smem + r * kStageBytes, a, scales, rows, mblocks, next % kABlocks);
      s_bar_arrive_copies(full + r);
    }
  }
}

struct Args {
  const uint32_t *trellis;
  int experts;
  const int8_t *a8;
  const float *scales;
  int rows;
  float *out;      // [grid][kConsumerThreads]: a consumer thread's accumulators' sum
  long long *clk;  // [grid][kClk]
  uint32_t *sink;  // [grid]
};

// One arm: Threads 128 (the producers alone, warps 0-3) or 640 (the kernel's: consumers 0-15, producers
// 16-19), C the consumers' work, F the producers' flags, Mode the consumers' waits.
template <int Threads, int C, int F, int Mode>
__global__ void __launch_bounds__(Threads, 1) k_arm(Args p) {
  extern __shared__ __align__(16) unsigned char smem[];
  constexpr int kFirstProducer = Threads == 128 ? 0 : kConsumers;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int item = blockIdx.x / 4, b = blockIdx.x % 4;
  const uint32_t *trellis = p.trellis + static_cast<size_t>(item % p.experts) * kExpertWords;
  uint64_t *bars = reinterpret_cast<uint64_t *>(smem + kBarsOffset);
  if (threadIdx.x == 0) {
    for (int s = 0; s < kStages; ++s) {
      s_bar_init(bars + s, kConsumerThreads);
      s_bar_init(bars + kStages + s, kConsumers);
    }
    for (int w = 0; w < 2 * kConsumers; ++w) s_bar_init(bars + 2 * kStages + w, 32);
    s_bar_init(bars + kBars - 1, 32 * kProducers);
  }
  if ((F & fGlobal) == 0 && warp >= kFirstProducer) {  // the ring's words, written once
    uint32_t *own = reinterpret_cast<uint32_t *>(smem + kWordsOffset + (warp - kFirstProducer) * kWordSlots * kWordsBytes);
    for (int i = lane; i < kWordSlots * static_cast<int>(kWordsBytes / 4); i += 32) own[i] = hash32(0x9e3779b9u * (i + 4096 * warp) + blockIdx.x);
  }
  __syncthreads();
  long long *clk = p.clk + static_cast<size_t>(blockIdx.x) * kClk;
  if (threadIdx.x == 0) {
    clk[40] = clock64();
    clk[41] = static_cast<long long>(gtimer());
  }
  const long long t0 = clock64();
  if (warp >= kFirstProducer) {
    if constexpr (C != kMmaOnly) {
      const uint32_t s = produce<kK2, F>(smem, trellis, 8 * b, kInter / 16 + 8 * b, warp - kFirstProducer);
      if ((F & fNoStore) != 0 && s == 0x12345678u) p.sink[blockIdx.x] = s;
      if constexpr (C == kPoll) s_bar_arrive(bars + kBars - 1);
    }
  } else if constexpr (C == kPoll) {
    wait_bar<Mode>(bars + kBars - 1, 0);
  } else if constexpr (C == kDrain) {
    uint64_t *slot_full = bars + 2 * kStages + warp, *slot_empty = slot_full + kConsumers;
    const uint2 *frag = reinterpret_cast<const uint2 *>(smem + kSlotsOffset + warp * kSlotBytes) + lane;
    uint32_t x = 0;
    for (int kb = 0; kb < kABlocks; ++kb) {
      wait_bar<Mode>(slot_full, static_cast<uint32_t>(kb) & 1u);
#pragma unroll
      for (int f = 0; f < 8; ++f) {
        const uint2 v = frag[f * 32];
        x ^= v.x + 3 * v.y;
      }
      s_bar_arrive(slot_empty);
    }
    if (x == 0x12345678u) p.sink[blockIdx.x] = x;
  } else if constexpr (C == kMmaOnly || C == kFree || C == kFull) {
    const int it = item % kItemsBuf;
    float acc[kM][2][4] = {};
    consume<Mode, C == kFull>(smem, C == kFull ? kABlocks : kFreeBlocks, p.a8 + static_cast<size_t>(it) * kRows * kHidden,
                              p.scales + static_cast<size_t>(it) * kRows * kABlocks, p.rows, acc);
    float s = 0.0f;
#pragma unroll
    for (int mi = 0; mi < kM; ++mi) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) s += acc[mi][hf][0] + acc[mi][hf][1] + acc[mi][hf][2] + acc[mi][hf][3];
    }
    p.out[static_cast<size_t>(blockIdx.x) * kConsumerThreads + threadIdx.x] = s;
  }
  if (lane == 0) {
    clk[warp] = t0;
    clk[20 + warp] = clock64();
    clk[42 + warp] = static_cast<long long>(gtimer());
  }
}

__global__ void k_fill_words(uint32_t *w, size_t n) {
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x)
    w[i] = hash32(static_cast<uint32_t>(i) * 0x85ebca6bu + 0x9e3779b9u);
}
__global__ void k_fill_input(int8_t *a, size_t n, float *sc, size_t ns) {
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x)
    a[i] = static_cast<int8_t>(hash32(static_cast<uint32_t>(i) + 17u) % 255u - 127);
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < ns; i += static_cast<size_t>(gridDim.x) * blockDim.x)
    sc[i] = 1.0f + 0.001f * static_cast<float>(i % 977);
}

struct Arm {
  const char *name;
  void (*kernel)(Args);
  int threads;
  int cons;
  int experts;
  int rows;
  const char *digest_group;  // arms of one group must agree bit for bit (nullptr: none)
};

template <int Threads, int C, int F, int Mode>
Arm arm(const char *name, int experts, int rows = kRows, const char *group = nullptr) {
  return Arm{name, k_arm<Threads, C, F, Mode>, Threads, C, experts, rows, group};
}

struct Buffers {
  uint32_t *trellis;
  int8_t *a8;
  float *scales;
  float *out;
  long long *clk;
  uint32_t *sink;
  int max_grid;
};

// Synchronize with a watchdog: a hand-off bug would hang the card for every user; exit instead.
void sync_or_die(const char *what) {
  const auto t0 = std::chrono::steady_clock::now();
  for (;;) {
    const cudaError_t e = cudaStreamQuery(nullptr);
    if (e == cudaSuccess) return;
    if (e != cudaErrorNotReady) {
      std::printf("CUDA error %s in %s\n", cudaGetErrorString(e), what);
      std::exit(1);
    }
    if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(5)) {
      std::printf("HANG: %s did not finish in 5 s\n", what);
      std::fflush(stdout);
      std::exit(2);
    }
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
}

struct Result {
  double producer_rate = 0, call_clocks = 0, cta_rate = 0, launch_rate = 0, ghz = 0, ms = 0, imma_rate = 0;
  double consumer_end_over_producer = 0;
};

Result run(const Arm &a, const Buffers &buf, int grid, int sms, int launches, std::vector<float> *digest) {
  CK(cudaFuncSetAttribute(a.kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmemBytes)));
  int per_sm = 0;
  CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, a.kernel, a.threads, kSmemBytes));
  if (per_sm != 1) {
    std::printf("%s: %d CTAs an SM, not 1\n", a.name, per_sm);
    std::exit(1);
  }
  Args args{buf.trellis, a.experts, buf.a8, buf.scales, a.rows, buf.out, buf.clk, buf.sink};
  a.kernel<<<grid, a.threads, kSmemBytes>>>(args);  // warm
  CK(cudaGetLastError());
  sync_or_die(a.name);
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));
  CK(cudaEventRecord(e0));
  for (int l = 0; l < launches; ++l) a.kernel<<<grid, a.threads, kSmemBytes>>>(args);
  CK(cudaEventRecord(e1));
  sync_or_die(a.name);
  float ms = 0;
  CK(cudaEventElapsedTime(&ms, e0, e1));
  CK(cudaEventDestroy(e0));
  CK(cudaEventDestroy(e1));
  std::vector<long long> clk(static_cast<size_t>(grid) * kClk);
  CK(cudaMemcpy(clk.data(), buf.clk, clk.size() * sizeof(long long), cudaMemcpyDeviceToHost));
  if (digest != nullptr) {
    digest->resize(static_cast<size_t>(grid) * kConsumerThreads);
    CK(cudaMemcpy(digest->data(), buf.out, digest->size() * sizeof(float), cudaMemcpyDeviceToHost));
  }
  const int warps = a.threads / 32;
  const int first_producer = a.threads == 128 ? 0 : kConsumers;
  const bool producers_run = a.cons != kMmaOnly;
  const bool mma = a.cons == kMmaOnly || a.cons == kFree || a.cons == kFull;
  const bool both = a.cons == kPoll || a.cons == kDrain || a.cons == kFree || a.cons == kFull;
  double prod = 0, cta = 0, ghz = 0, cons = 0, ratio = 0;
  for (int c = 0; c < grid; ++c) {
    const long long *k = clk.data() + static_cast<size_t>(c) * kClk;
    long long end = 0, end_ns = 0, cons_end = 0, prod_end = 0;
    for (int w = 0; w < warps; ++w) {
      end = std::max(end, k[20 + w]);
      end_ns = std::max(end_ns, k[42 + w]);
      if (w >= first_producer) {
        prod += static_cast<double>(k[20 + w] - k[w]);
        prod_end = std::max(prod_end, k[20 + w]);
      } else {
        cons_end = std::max(cons_end, k[20 + w]);
      }
    }
    cta += static_cast<double>(end - k[40]);
    cons += static_cast<double>(cons_end - k[40]);
    if (both) ratio += static_cast<double>(cons_end - k[40]) / std::max(1.0, static_cast<double>(prod_end - k[40]));
    ghz += static_cast<double>(end - k[40]) / std::max(1.0, static_cast<double>(end_ns - k[41]));
  }
  Result r;
  prod /= static_cast<double>(grid) * kProducers;
  cta /= grid;
  cons /= grid;
  r.ghz = ghz / grid;
  r.ms = ms / launches;
  r.consumer_end_over_producer = ratio / grid;
  if (producers_run) {
    r.producer_rate = kProducerWeights / prod;
    r.call_clocks = prod / (kTilesPerProducer * 8.0);
    r.cta_rate = kCtaWeights / cta;
    r.launch_rate = kCtaWeights * grid / (r.ms * 1e6 * r.ghz * sms);
  }
  if (mma) {
    const int mblocks = (a.rows + 15) / 16;
    const double kblocks = a.cons == kFull ? kABlocks : kFreeBlocks;
    r.imma_rate = kblocks * kConsumers * mblocks * 8.0 / cons;
  }
  return r;
}

}  // namespace

int main(int argc, char **argv) {
  int reps = 3, waves = 8;
  bool smoke = false;
  for (int i = 1; i < argc; ++i) {
    const std::string s = argv[i];
    if (s == "--reps" && i + 1 < argc) {
      reps = std::atoi(argv[++i]);
    } else if (s == "--waves" && i + 1 < argc) {
      waves = std::atoi(argv[++i]);
    } else if (s == "--smoke") {
      smoke = true;
    } else {
      std::printf("usage: %s [--reps N] [--waves N] [--smoke]\n", argv[0]);
      return 2;
    }
  }
  cudaDeviceProp prop{};
  CK(cudaGetDeviceProperties(&prop, 0));
  const int sms = prop.multiProcessorCount;
  std::printf("device %s, sm_%d%d, %d SMs, L2 %d B, shared a CTA %zu B (one CTA an SM)\n", prop.name, prop.major, prop.minor, sms,
              prop.l2CacheSize, kSmemBytes);

  constexpr int kMaxExperts = 256;
  Buffers buf{};
  const size_t words = kExpertWords * kMaxExperts;
  const size_t a_bytes = static_cast<size_t>(kItemsBuf) * kRows * kHidden, n_scales = static_cast<size_t>(kItemsBuf) * kRows * kABlocks;
  buf.max_grid = sms * std::max(waves, 1);
  CK(cudaMalloc(&buf.trellis, words * sizeof(uint32_t)));
  CK(cudaMalloc(&buf.a8, a_bytes));
  CK(cudaMalloc(&buf.scales, n_scales * sizeof(float)));
  CK(cudaMalloc(&buf.out, static_cast<size_t>(buf.max_grid) * kConsumerThreads * sizeof(float)));
  CK(cudaMalloc(&buf.clk, static_cast<size_t>(buf.max_grid) * kClk * sizeof(long long)));
  CK(cudaMalloc(&buf.sink, static_cast<size_t>(buf.max_grid) * sizeof(uint32_t)));
  k_fill_words<<<1024, 256>>>(buf.trellis, words);
  k_fill_input<<<1024, 256>>>(buf.a8, a_bytes, buf.scales, n_scales);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());

  // In the order the brief adds the kernel's conditions; the global-memory arms last.
  const std::vector<Arm> arms = {
      arm<128, kAlone, 0, 0>("lone128", 1),
      arm<640, kExit, 0, 0>("lone640", 1),
      arm<640, kExit, fNoStore, 0>("nostore", 1),
      arm<640, kPoll, 0, 0>("poll", 1),
      arm<640, kPoll, 0, 1>("poll-sleep", 1),
      arm<640, kPoll, 0, 2>("poll-hint", 1),
      arm<640, kDrain, fHandoff, 0>("drain", 1),
      arm<640, kDrain, fHandoff, 1>("drain-sleep", 1),
      arm<640, kMmaOnly, 0, 0>("mma-only", 1),
      arm<640, kFree, 0, 0>("free", 1),
      arm<640, kFree, 0, 1>("free-sleep", 1),
      arm<640, kFull, fHandoff, 0>("full-smemwords", 1),
      arm<640, kExit, fGlobal, 0>("words-l2", 16),
      arm<640, kExit, fGlobal, 0>("words-dram", kMaxExperts),
      arm<640, kFull, fGlobal | fHandoff, 0>("full-l2", 16, kRows, "l2/128"),
      arm<640, kFull, fGlobal | fHandoff, 1>("full-l2-sleep", 16, kRows, "l2/128"),
      arm<640, kFull, fGlobal | fHandoff, 2>("full-l2-hint", 16, kRows, "l2/128"),
      arm<640, kFull, fGlobal | fHandoff, 0>("full-dram", kMaxExperts, kRows, "dram/128"),
      arm<640, kFull, fGlobal | fHandoff, 1>("full-dram-sleep", kMaxExperts, kRows, "dram/128"),
      arm<640, kFull, fGlobal | fHandoff, 2>("full-dram-hint", kMaxExperts, kRows, "dram/128"),
      arm<640, kFull, fGlobal | fHandoff, 0>("full-l2-m4", 16, 64, "l2/64"),
      arm<640, kFull, fGlobal | fHandoff, 1>("full-l2-m4-sleep", 16, 64, "l2/64"),
      arm<640, kFull, fGlobal | fHandoff, 2>("full-l2-m4-hint", 16, 64, "l2/64"),
  };

  {  // smoke: every arm once on one wave, so a hang shows before any timing
    for (const Arm &a : arms) run(a, buf, sms, sms, 1, nullptr);
    std::printf("smoke: every arm ran on one wave\n");
    if (smoke) return 0;
  }

  const int grid = buf.max_grid;
  std::printf("grid %d CTAs (%d an SM), K = %.1f, a producer warp's loop %d tiles x 2,048 weights, a CTA's %.0f weights\n", grid,
              grid / sms, kK2 / 2.0, kTilesPerProducer, kCtaWeights);
  std::printf("columns: producer w/clk a warp (clocks a 256-weight call) | CTA w/clk/SM | launch w/clk/SM | consumers' IMMA/clk/SM | "
              "consumers' end / producers' end | SM GHz | ms a launch\n");
  bool digests_ok = true;
  for (int rep = 1; rep <= reps; ++rep) {
    std::printf("---- repetition %d\n", rep);
    std::vector<std::pair<std::string, std::vector<float>>> groups;
    for (const Arm &a : arms) {
      std::vector<float> d;
      const Result r = run(a, buf, grid, sms, 3, a.digest_group != nullptr ? &d : nullptr);
      std::printf("%-17s %5.2f (%6.1f) | %6.2f | %6.2f | %6.4f | %5.2f | %5.3f | %7.3f", a.name, r.producer_rate, r.call_clocks, r.cta_rate,
                  r.launch_rate, r.imma_rate, r.consumer_end_over_producer, r.ghz, r.ms);
      if (a.digest_group != nullptr) {
        auto g = std::find_if(groups.begin(), groups.end(), [&](const auto &x) { return x.first == a.digest_group; });
        if (g == groups.end()) {
          groups.emplace_back(a.digest_group, std::move(d));
          std::printf(" | digest %s: first", a.digest_group);
        } else {
          const bool same = g->second.size() == d.size() && std::memcmp(g->second.data(), d.data(), d.size() * sizeof(float)) == 0;
          digests_ok = digests_ok && same;
          std::printf(" | digest %s: %s", a.digest_group, same ? "bit for bit" : "DIFFERS");
        }
      }
      std::printf("\n");
      std::fflush(stdout);
    }
  }
  std::printf("digests %s\n", digests_ok ? "agree" : "DIFFER");
  CK(cudaFree(buf.trellis));
  CK(cudaFree(buf.a8));
  CK(cudaFree(buf.scales));
  CK(cudaFree(buf.out));
  CK(cudaFree(buf.clk));
  CK(cudaFree(buf.sink));
  return digests_ok ? 0 : 1;
}
