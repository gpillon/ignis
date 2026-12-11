// GitHub #956, round 3 (spec #954): the probe of the persistent, warp-specialised 16-bit dense GEMM -- a
// tool, NOT a CTest, and no product code. It runs the design's K loop alone on real operands, so the one
// timed session can say whether the design beats the dense products' route of round 2 before it is built.
//
// The work: y[t][o] = scale[o] x sum_k BF16(E4M3(W[o][k])) x x[t][k], one mma.m16n8k16 BF16 chain with fp32
// accumulation an output, k in order, the fp32 output form's epilogue (acc x scale); the codes and the
// activations are hashes as the dense products' bench fills them (no NaN code), one weight a layer.
//
//   grid      one CTA an SM (the card's own count), each an equal contiguous share floor(i U / G) of the
//             call's U atoms of 16 tokens x 8 outputs, walking down 256-output columns (atoms in the order
//             column, 16-token row, 8-output group), cut into pieces of at most 8 rows (128 tokens) at the
//             column's edge; the first and last row of a piece may hold some of the row's groups alone.
//   warps     8 multiplying warps at 232 registers, warp w all of a piece's rows x the groups w, w + 8,
//             w + 16, w + 24 (128 fp32 accumulators); one loader warpgroup at 40, one warp of it issuing.
//   ring      5 stages of K 32: the piece's rows of x (TMA boxes of 16 tokens x 64 bytes, 64-byte swizzle)
//             and the column's 256 x 32 codes (one box, 32-byte swizzle), 16 KB; a full mbarrier (the
//             loader's expect_tx) and an empty one (each multiplying warp's arrive after its last read).
//   widening  in the multiplying warps' registers, each code once: two 32-bit loads of the natural layout,
//             a PRMT gathering k = 2q, 2q + 1 (and 2q + 8, 2q + 9) with each byte's sign above it, a shift
//             and mask to the BF16 field, and a bf16x2 multiply by 2^120: exact for every finite E4M3,
//             subnormals included (`verify` holds it to the cvt route on every pair of finite codes).
//   ragged    a row's groups outside the share cost no MMA: a warp-uniform switch over the row's range of them.
//
// Cheats, each stated: no PDL, no row scales through TMA (the epilogue reads them from global memory), the
// fp32 output form alone, and each call one launch of one weight (the fused qkv|z|a|b and q|k|v launches are
// projected from qkv per output). The K loop is timed inside the kernel (%globaltimer, clock64): from the
// first stage a CTA's warp 0 sees full to its last output stored, the call's span the latest end less the
// earliest start; the events around a graph of the layers' launches give the time with the launches.
//
//   ignis_bf16_persistent_probe verify
//       the widening on every pair of finite codes, then qkv and out at 2,048 and 4,096 tokens, every output
//       of the probe byte for byte the portable route's (ignis_fp8_linear_portable, fp32 out); exit 1 if not
//   ignis_bf16_persistent_probe time <qkv|out> <tokens> <seconds> [empty]
//       a graph of 30 launches (one weight a layer) replayed for about `seconds`, then 5 replays read back:
//       per call the event time, the K loop's span and the CTAs' busy time and clock; `empty` launches the
//       same grid with no atoms (the launches' own cost)

#include "ignis_fp8_linear.h"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <type_traits>
#include <vector>

namespace {

#define PROBE_CUDA(x)                                                                                   \
  do {                                                                                                \
    const cudaError_t e_ = (x);                                                                       \
    if (e_ != cudaSuccess) {                                                                          \
      std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));         \
      std::exit(2);                                                                                   \
    }                                                                                                 \
  } while (0)

constexpr int kRows = 8;                         // a piece's 16-token rows at most
constexpr int kColumn = 256;                     // a column's outputs: 32 groups of 8
constexpr int kBK = 32;                          // K a stage
constexpr int kStages = 5;
constexpr int kRowBox = 16 * kBK * 2;            // a row's x box: 16 tokens x 64 bytes
constexpr int kAStage = kRows * kRowBox;         // 8 KB
constexpr int kWStage = kColumn * kBK;           // 8 KB
constexpr int kStageBytes = kAStage + kWStage;   // 16 KB
constexpr int kMmaWarps = 8;
constexpr int kThreads = kMmaWarps * 32 + 128;   // the loader warpgroup beside
constexpr int kLoaderRegisters = 40, kMmaRegisters = 232;
constexpr int kLaunchRegisters = 65536 / kThreads / 8 * 8;  // 168
static_assert(128 * kLoaderRegisters + kMmaWarps * 32 * kMmaRegisters <= kThreads * kLaunchRegisters &&
                  32 * (kLoaderRegisters + 2 * kMmaRegisters) <= 16384,
              "the launch's registers, and a sub-partition's quarter: one loader and two multiplying warps");
constexpr int kSmem = kStages * kStageBytes + 2 * kStages * 8 + 1024;  // + the barriers, + alignment
constexpr int kLayers = 30;
constexpr uint32_t kTwoTo120 = 0x7B807B80u;      // BF16 2^120, twice

__device__ __forceinline__ uint32_t smem_u32(const void *p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("{\n .reg .b64 state;\n mbarrier.arrive.shared::cta.b64 state, [%0];\n}\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  uint32_t done = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(done)
                 : "r"(bar), "r"(parity)
                 : "memory");
  } while (done == 0);
}
__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap *map, int x, int y, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::"r"(dst),
      "l"(map), "r"(x), "r"(y), "r"(bar)
      : "memory");
}
__device__ __forceinline__ bool elect_one() {
  uint32_t elected = 0;
  asm volatile("{\n .reg .pred p;\n .reg .b32 r;\n elect.sync r|p, 0xffffffff;\n selp.u32 %0, 1, 0, p;\n}\n" : "=r"(elected));
  return elected != 0;
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
__device__ __forceinline__ uint32_t lds32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(addr));
  return v;
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// A row's MMAs on the warp's groups j0 .. j1 - 1.
template <int J0, int J1>
__device__ __forceinline__ void mma_groups(float (&acc)[4][4], const uint32_t (&a)[4], const uint32_t (&b)[4][2]) {
#pragma unroll
  for (int j = J0; j < J1; ++j) mma_bf16(acc[j], a, b[j][0], b[j][1]);
}
// A ragged row's MMAs, groups lo .. hi - 1: each range its own straight code behind one warp-uniform switch, so
// a group outside the share costs no MMA (a predicated-off MMA costs its slot: GitHub #957).
__device__ __forceinline__ void mma_ragged(float (&acc)[4][4], const uint32_t (&a)[4], const uint32_t (&b)[4][2], int lo, int hi) {
  switch (lo * 5 + hi) {
    case 0 * 5 + 1: mma_groups<0, 1>(acc, a, b); break;
    case 0 * 5 + 2: mma_groups<0, 2>(acc, a, b); break;
    case 0 * 5 + 3: mma_groups<0, 3>(acc, a, b); break;
    case 0 * 5 + 4: mma_groups<0, 4>(acc, a, b); break;
    case 1 * 5 + 2: mma_groups<1, 2>(acc, a, b); break;
    case 1 * 5 + 3: mma_groups<1, 3>(acc, a, b); break;
    case 1 * 5 + 4: mma_groups<1, 4>(acc, a, b); break;
    case 2 * 5 + 3: mma_groups<2, 3>(acc, a, b); break;
    case 2 * 5 + 4: mma_groups<2, 4>(acc, a, b); break;
    case 3 * 5 + 4: mma_groups<3, 4>(acc, a, b); break;
    default: break;
  }
}
__device__ __forceinline__ unsigned long long global_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;\n" : "=l"(t));
  return t;
}

// Two codes of `lo` and `hi` (the bytes `sel` names, each with its sign byte above it) as BF16x2: the code's
// exponent and mantissa shifted into BF16's field, the sign kept, then x 2^120 (the exponent biases' gap).
__device__ __forceinline__ uint32_t widen(uint32_t lo, uint32_t hi, uint32_t sel) {
  uint32_t t, d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(t) : "r"(lo), "r"(hi), "r"(sel));
  const uint32_t field = (t << 4) & 0x87F087F0u;
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(d) : "r"(field), "r"(kTwoTo120));
  return d;
}
// The selectors of the pair at byte `o` of the low word and of the high word (prmt's bytes 4..7).
__host__ __device__ constexpr uint32_t pair_sel(uint32_t o) { return o | ((8u | o) << 4) | ((o + 1) << 8) | ((8u | (o + 1)) << 12); }

// The cvt route (the portable and tiled routes' widening), the reference.
__device__ __forceinline__ uint32_t widen_cvt(uint16_t v) {
  const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(v), __NV_E4M3);
  const float2 f = __half22float2(*reinterpret_cast<const __half2 *>(&h));
  const __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
  return *reinterpret_cast<const uint32_t *>(&b);
}

// Every pair of finite codes at each of the four places a lane gathers it from: mismatches counted.
__global__ void widen_check(unsigned int *bad) {
  const uint32_t v = blockIdx.x * blockDim.x + threadIdx.x;  // 65,536
  const uint32_t c0 = v & 0xFF, c1 = v >> 8;
  if ((c0 & 0x7F) == 0x7F || (c1 & 0x7F) == 0x7F) return;  // NaN codes: no weight holds them
  const uint32_t want = widen_cvt(static_cast<uint16_t>(v));
  for (uint32_t o = 0; o < 4; o += 2) {
    const uint32_t word = v << (8 * o);
    if (widen(word, 0u, pair_sel(o)) != want) atomicAdd(bad, 1u);
    if (widen(0u, word, pair_sel(4 + o)) != want) atomicAdd(bad, 1u);
  }
}

struct ProbeArgs {
  const __nv_bfloat16 *scales;  // the weight's row scales
  float *y;                     // [tokens][outputs], fp32
  unsigned long long *stats;    // [CTAs][4]: start, first stage full, end, cycles (null: none)
  long long atoms;              // the call's atoms (0: the empty walk)
  int tokens, outputs, cols;
};
struct alignas(64) ProbeMaps {
  CUtensorMap x, w;
};

// A piece: column `col`, rows row0 .. row0 + rows - 1 (16 tokens each), the first row from group `lo`, the
// last up to group `hi` (exclusive).
struct Piece {
  int col, row0, rows, lo, hi;
};
struct Walk {
  long long at, end;
  int row_units;  // 16-token rows a column
  __device__ Walk(long long begin, long long end_, int row_units_) : at(begin), end(end_), row_units(row_units_) {}
  __device__ bool next(Piece &p) {
    if (at >= end) return false;
    const long long row = at >> 5;  // column x row_units + row
    const int col = static_cast<int>(row / row_units), r = static_cast<int>(row % row_units);
    const long long column_end = (static_cast<long long>(col) * row_units + min(r + kRows, row_units)) * 32;
    const long long last = min(end, column_end);  // exclusive
    p.col = col;
    p.row0 = r;
    p.lo = static_cast<int>(at & 31);
    p.rows = static_cast<int>(((last - 1) >> 5) - row) + 1;
    p.hi = static_cast<int>((last - 1) & 31) + 1;
    at = last;
    return true;
  }
};

__global__ void __launch_bounds__(kThreads, 1) probe_kernel(const ProbeArgs p, const __grid_constant__ ProbeMaps maps) {
  extern __shared__ unsigned char smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const uint32_t full = base + kStages * kStageBytes, empty = full + kStages * 8;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (tid == 0) {
    for (int s = 0; s < kStages; ++s) {
      mbar_init(full + 8 * s, 1);
      mbar_init(empty + 8 * s, kMmaWarps);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  const unsigned long long t_start = global_ns();
  const int ctas = gridDim.x, cta = blockIdx.x;
  const long long begin = static_cast<long long>(static_cast<unsigned long long>(cta) * p.atoms / ctas);
  const long long end = static_cast<long long>(static_cast<unsigned long long>(cta + 1) * p.atoms / ctas);
  const int row_units = p.tokens / 16;
  const int k_tiles = p.cols / kBK;

  if (warp >= kMmaWarps) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(kLoaderRegisters));
    if (warp != kMmaWarps) return;
    Walk walk(begin, end, row_units);
    Piece pc;
    int slot = 0;
    uint32_t phase = 0;
    while (walk.next(pc)) {
      const uint32_t bytes = static_cast<uint32_t>(pc.rows * kRowBox + kWStage);
      for (int kt = 0; kt < k_tiles; ++kt) {
        mbar_wait(empty + 8 * slot, phase ^ 1);
        if (elect_one()) {
          const uint32_t bar = full + 8 * slot, sa = base + slot * kStageBytes;
          mbar_arrive_expect_tx(bar, bytes);
          for (int r = 0; r < pc.rows; ++r) tma_load_2d(sa + r * kRowBox, &maps.x, kt * kBK, (pc.row0 + r) * 16, bar);
          tma_load_2d(sa + kAStage, &maps.w, kt * kBK, pc.col * kColumn, bar);
        }
        __syncwarp();
        if (++slot == kStages) {
          slot = 0;
          phase ^= 1;
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(kMmaRegisters));
  const int w = warp, g = lane >> 2, q = lane & 3;
  // x: lane's ldmatrix row (lane & 15) and 16-byte chunk 2 ks + (lane >> 4), swizzled by (row >> 1) & 3.
  const uint32_t xr = lane & 15;
  const uint32_t x_off0 = xr * 64 + ((((lane >> 4) + 0) ^ ((xr >> 1) & 3)) << 4);
  const uint32_t x_off1 = xr * 64 + ((((lane >> 4) + 2) ^ ((xr >> 1) & 3)) << 4);
  // codes: row (w + 8 j) 8 + g, chunk ks swizzled by bit 2 of the row (g's), words q >> 1 and 2 + (q >> 1).
  const uint32_t w_off0 = kAStage + w * 256 + g * 32 + ((0u ^ ((g >> 2) & 1)) << 4) + 4 * (q >> 1);
  const uint32_t w_off1 = kAStage + w * 256 + g * 32 + ((1u ^ ((g >> 2) & 1)) << 4) + 4 * (q >> 1);
  const uint32_t sel_lo = pair_sel(2 * (q & 1)), sel_hi = pair_sel(4 + 2 * (q & 1));
  const int N = p.outputs;

  Walk walk(begin, end, row_units);
  Piece pc;
  int slot = 0;
  uint32_t phase = 0;
  unsigned long long t_first = 0, c_first = 0;
  bool first = true;
  while (walk.next(pc)) {
    if (first) {
      mbar_wait(full + 8 * slot, phase);  // the call's first stage: the K loop's start
      t_first = global_ns();
      c_first = clock64();
      first = false;
    }
    // This warp's groups w + 8 j in the piece's first row (j >= lo) and last row (j < hi).
    const int lo = pc.lo > w ? (pc.lo - w + 7) >> 3 : 0;
    const int hi = pc.hi > w ? min(4, (pc.hi - w + 7) >> 3) : 0;
    const int first_slot = slot;
    const uint32_t first_phase = phase;
    const auto body = [&](auto rows_constant) {
      constexpr int R = decltype(rows_constant)::value;
      float acc[R][4][4];
#pragma unroll
      for (int mi = 0; mi < R; ++mi) {
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.0f;
      }
      uint32_t a[2][4], raw[4][2], b[4][2];
      int s = first_slot;
      uint32_t ph = first_phase;
      uint32_t sa = base + s * kStageBytes;
      mbar_wait(full + 8 * s, ph);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        raw[j][0] = lds32(sa + w_off0 + j * 2048);
        raw[j][1] = lds32(sa + w_off0 + j * 2048 + 8);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        b[j][0] = widen(raw[j][0], raw[j][1], sel_lo);
        b[j][1] = widen(raw[j][0], raw[j][1], sel_hi);
      }
      ldsm_x4(a[0], sa + x_off0);
      for (int kt = 0; kt < k_tiles; ++kt) {
        int s_next = s + 1;
        uint32_t ph_next = ph;
        if (s_next == kStages) {
          s_next = 0;
          ph_next ^= 1;
        }
        const uint32_t sa_next = base + s_next * kStageBytes;
        const bool more = kt + 1 < k_tiles;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          // The next step's codes, under this step's MMAs: the stage's second step, or the next stage's first.
          if (ks == 0) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              raw[j][0] = lds32(sa + w_off1 + j * 2048);
              raw[j][1] = lds32(sa + w_off1 + j * 2048 + 8);
            }
          } else if (more) {
            mbar_wait(full + 8 * s_next, ph_next);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              raw[j][0] = lds32(sa_next + w_off0 + j * 2048);
              raw[j][1] = lds32(sa_next + w_off0 + j * 2048 + 8);
            }
          }
          const uint32_t x_off = ks == 0 ? x_off0 : x_off1;
#pragma unroll
          for (int mi = 0; mi < R; ++mi) {
            const int buf = (ks * R + mi) & 1;
            if (mi + 1 < R) {
              ldsm_x4(a[buf ^ 1], sa + (mi + 1) * kRowBox + x_off);
            } else if (ks == 0) {
              ldsm_x4(a[buf ^ 1], sa + x_off1);
            } else {
              // The stage's last read is behind this warp: its slot goes back to the loader.
              __syncwarp();
              if (lane == 0) mbar_arrive(empty + 8 * s);
              if (more) ldsm_x4(a[buf ^ 1], sa_next + x_off0);
            }
            if (mi != 0 && mi != R - 1) {
              mma_groups<0, 4>(acc[mi], a[buf], b);
            } else {
              mma_ragged(acc[mi], a[buf], b, mi == 0 ? lo : 0, mi == R - 1 ? hi : 4);
            }
          }
          if (ks == 0 || more) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              b[j][0] = widen(raw[j][0], raw[j][1], sel_lo);
              b[j][1] = widen(raw[j][0], raw[j][1], sel_hi);
            }
          }
        }
        s = s_next;
        ph = ph_next;
        sa = sa_next;
      }
      // The fp32 output form's epilogue: acc x scale, the groups and rows of the share.
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int n = pc.col * kColumn + (w + 8 * j) * 8 + 2 * q;
        const float s0 = __bfloat162float(p.scales[n]), s1 = __bfloat162float(p.scales[n + 1]);
#pragma unroll
        for (int mi = 0; mi < R; ++mi) {
          const int jlo = mi == 0 ? lo : 0, jhi = mi == R - 1 ? hi : 4;
          if (j < jlo || j >= jhi) continue;
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int t = (pc.row0 + mi) * 16 + g + 8 * hh;
            *reinterpret_cast<float2 *>(p.y + static_cast<size_t>(t) * N + n) =
                make_float2(acc[mi][j][2 * hh] * s0, acc[mi][j][2 * hh + 1] * s1);
          }
        }
      }
    };
    switch (pc.rows) {
      case 8: body(std::integral_constant<int, 8>{}); break;
      case 7: body(std::integral_constant<int, 7>{}); break;
      case 6: body(std::integral_constant<int, 6>{}); break;
      case 5: body(std::integral_constant<int, 5>{}); break;
      case 4: body(std::integral_constant<int, 4>{}); break;
      case 3: body(std::integral_constant<int, 3>{}); break;
      case 2: body(std::integral_constant<int, 2>{}); break;
      default: body(std::integral_constant<int, 1>{}); break;
    }
    const int passed = first_slot + k_tiles;
    slot = passed % kStages;
    phase = first_phase ^ (static_cast<uint32_t>(passed / kStages) & 1u);
  }
  // Every multiplying warp's stores issued: the CTA's end.
  asm volatile("bar.sync 1, %0;\n" ::"n"(kMmaWarps * 32) : "memory");
  if (p.stats != nullptr && warp == 0 && lane == 0) {
    unsigned long long *st = p.stats + 4 * cta;
    st[0] = t_start;
    st[1] = first ? 0 : t_first;
    st[2] = global_ns();
    st[3] = first ? 0 : clock64() - c_first;
  }
}

// ---- host ----------------------------------------------------------------------------------------

struct Shape {
  const char *name;
  int outputs, cols;
};
constexpr Shape kShapes[] = {{"qkv", 8192, 2048}, {"out", 2048, 4096}};

const Shape *shape_named(const std::string &n) {
  for (const Shape &s : kShapes) {
    if (n == s.name) return &s;
  }
  return nullptr;
}

// The dense products' bench's fills (bench_fp8_prefill.cu): codes with the top exponent bit clear (no NaN,
// |value| < 2) and the BF16 scale 0.0078125 in the scale region; activations in [-1, 1).
__global__ void fill_payload(uint8_t *p, size_t codes, size_t total, uint32_t seed) {
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < total; i += gridDim.x * static_cast<size_t>(blockDim.x)) {
    uint32_t h = static_cast<uint32_t>(i) * 2654435761u ^ seed;
    h ^= h >> 15;
    h *= 2246822519u;
    h ^= h >> 13;
    p[i] = i < codes ? (static_cast<uint8_t>(h) & 0xBF) : ((i & 1) ? 0x3C : 0x00);
  }
}
__global__ void fill_bf16(uint16_t *p, size_t n, uint32_t seed) {
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += gridDim.x * static_cast<size_t>(blockDim.x)) {
    uint32_t h = static_cast<uint32_t>(i) * 2246822519u ^ seed;
    h ^= h >> 13;
    h *= 3266489917u;
    h ^= h >> 16;
    const float v = static_cast<float>(h & 0xFFFFu) / 32768.0f - 1.0f;
    p[i] = static_cast<uint16_t>(__float_as_uint(v) >> 16);
  }
}

size_t scale_offset(size_t rows, size_t cols) { return (rows * cols + 255) / 256 * 256; }

bool encode(CUtensorMap &map, CUtensorMapDataType type, const void *base, uint64_t inner, uint64_t outer, uint64_t row_bytes,
            uint32_t box_inner, uint32_t box_outer, CUtensorMapSwizzle swizzle) {
  const cuuint64_t dims[2] = {inner, outer}, strides[1] = {row_bytes};
  const cuuint32_t box[2] = {box_inner, box_outer}, unit[2] = {1, 1};
  return cuTensorMapEncodeTiled(&map, type, 2, const_cast<void *>(base), dims, strides, box, unit, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

struct Call {
  int tokens, ctas;
  const Shape *shape;
  void *x = nullptr;
  std::vector<void *> weights;
  std::vector<ProbeMaps> maps;
  float *y = nullptr;
  unsigned long long *stats = nullptr;  // [layers][ctas][4]

  Call(const Shape *s, int tokens_, int layers) : tokens(tokens_), shape(s) {
    int dev = 0;
    PROBE_CUDA(cudaGetDevice(&dev));
    PROBE_CUDA(cudaDeviceGetAttribute(&ctas, cudaDevAttrMultiProcessorCount, dev));
    const size_t xn = static_cast<size_t>(tokens) * s->cols;
    PROBE_CUDA(cudaMalloc(&x, xn * 2));
    fill_bf16<<<1024, 256>>>(static_cast<uint16_t *>(x), xn, 0x956u);
    const size_t codes = static_cast<size_t>(s->outputs) * s->cols;
    const size_t bytes = ignis_fp8_payload_bytes(s->outputs, s->cols);
    for (int l = 0; l < layers; ++l) {
      void *wgt = nullptr;
      PROBE_CUDA(cudaMalloc(&wgt, bytes));
      fill_payload<<<1024, 256>>>(static_cast<uint8_t *>(wgt), codes, bytes, 0x822u + 977u * l);
      weights.push_back(wgt);
      ProbeMaps m;
      if (!encode(m.x, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, x, s->cols, tokens, s->cols * 2ull, kBK, 16, CU_TENSOR_MAP_SWIZZLE_64B) ||
          !encode(m.w, CU_TENSOR_MAP_DATA_TYPE_UINT8, wgt, s->cols, s->outputs, s->cols, kBK, kColumn, CU_TENSOR_MAP_SWIZZLE_32B)) {
        std::fprintf(stderr, "a tensor map could not be made\n");
        std::exit(2);
      }
      maps.push_back(m);
    }
    PROBE_CUDA(cudaMalloc(&y, static_cast<size_t>(tokens) * s->outputs * 4));
    PROBE_CUDA(cudaMalloc(&stats, static_cast<size_t>(layers) * ctas * 4 * 8));
    PROBE_CUDA(cudaGetLastError());
    PROBE_CUDA(cudaDeviceSynchronize());
  }
  long long atoms() const { return static_cast<long long>(tokens / 16) * (shape->outputs / 8); }
  void launch(int l, bool empty_walk, cudaStream_t stream) const {
    ProbeArgs a;
    a.scales = reinterpret_cast<const __nv_bfloat16 *>(static_cast<const uint8_t *>(weights[l]) +
                                                       scale_offset(shape->outputs, shape->cols));
    a.y = y;
    a.stats = stats + static_cast<size_t>(l) * ctas * 4;
    a.atoms = empty_walk ? 0 : atoms();
    a.tokens = tokens;
    a.outputs = shape->outputs;
    a.cols = shape->cols;
    probe_kernel<<<ctas, kThreads, kSmem, stream>>>(a, maps[l]);
  }
};

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0.0 : v[v.size() / 2];
}
std::string utc_now() {
  const auto now = std::chrono::system_clock::now();
  const std::time_t t = std::chrono::system_clock::to_time_t(now);
  const int ms = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() % 1000);
  char buf[64];
  std::tm tm{};
  gmtime_s(&tm, &t);
  std::snprintf(buf, sizeof buf, "%02d:%02d:%02d.%03d", tm.tm_hour, tm.tm_min, tm.tm_sec, ms);
  return buf;
}

int verify() {
  if (ignis_fp8_linear_prepare() != 0) {
    std::printf("ignis_fp8_linear_prepare: %s\n", ignis_fp8_linear_last_error());
    return 1;
  }
  unsigned int *bad = nullptr;
  PROBE_CUDA(cudaMalloc(&bad, 4));
  PROBE_CUDA(cudaMemset(bad, 0, 4));
  widen_check<<<256, 256>>>(bad);
  unsigned int widen_bad = 0;
  PROBE_CUDA(cudaMemcpy(&widen_bad, bad, 4, cudaMemcpyDeviceToHost));
  std::printf("widening, every pair of finite codes at the four places: %u mismatches\n", widen_bad);
  int fails = widen_bad != 0;
  for (const Shape &s : kShapes) {
    for (int tokens : {2048, 4096}) {
      Call c(&s, tokens, 1);
      const size_t n = static_cast<size_t>(tokens) * s.outputs;
      float *ref = nullptr;
      PROBE_CUDA(cudaMalloc(&ref, n * 4));
      PROBE_CUDA(cudaMemset(c.y, 0xFF, n * 4));
      c.launch(0, false, nullptr);
      PROBE_CUDA(cudaGetLastError());
      if (ignis_fp8_linear_portable(c.weights[0], s.outputs, s.cols, c.x, tokens, ref, IGNIS_FP8_Y_F32, nullptr) != 0) {
        std::printf("the portable route refused the call: %s\n", ignis_fp8_linear_last_error());
        return 1;
      }
      PROBE_CUDA(cudaDeviceSynchronize());
      std::vector<uint32_t> got(n), want(n);
      PROBE_CUDA(cudaMemcpy(got.data(), c.y, n * 4, cudaMemcpyDeviceToHost));
      PROBE_CUDA(cudaMemcpy(want.data(), ref, n * 4, cudaMemcpyDeviceToHost));
      size_t diff = 0;
      for (size_t i = 0; i < n; ++i) diff += got[i] != want[i];
      std::printf("%s [%d x %d] at %d tokens, %d CTAs: %zu of %zu outputs differ from the portable route's bytes\n", s.name,
                  s.outputs, s.cols, tokens, c.ctas, diff, n);
      fails += diff != 0;
      PROBE_CUDA(cudaFree(ref));
    }
  }
  std::printf(fails ? "verify FAILED\n" : "verify OK\n");
  return fails ? 1 : 0;
}

int time_arm(const Shape *s, int tokens, double seconds, bool empty_walk) {
  Call c(s, tokens, kLayers);
  cudaStream_t stream;
  PROBE_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  PROBE_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  for (int l = 0; l < kLayers; ++l) c.launch(l, empty_walk, stream);
  PROBE_CUDA(cudaStreamEndCapture(stream, &graph));
  PROBE_CUDA(cudaGraphInstantiate(&exec, graph, 0));
  cudaEvent_t e0, e1;
  PROBE_CUDA(cudaEventCreate(&e0));
  PROBE_CUDA(cudaEventCreate(&e1));
  // Warm: two replays, then the replays' count for `seconds` from one more.
  for (int i = 0; i < 2; ++i) PROBE_CUDA(cudaGraphLaunch(exec, stream));
  PROBE_CUDA(cudaEventRecord(e0, stream));
  PROBE_CUDA(cudaGraphLaunch(exec, stream));
  PROBE_CUDA(cudaEventRecord(e1, stream));
  PROBE_CUDA(cudaEventSynchronize(e1));
  float one = 0.0f;
  PROBE_CUDA(cudaEventElapsedTime(&one, e0, e1));
  const int replays = std::max(10, static_cast<int>(seconds * 1000.0 / std::max(one, 0.01f)));
  std::vector<cudaEvent_t> ev(replays + 1);
  for (auto &e : ev) PROBE_CUDA(cudaEventCreate(&e));
  const std::string t0 = utc_now();
  PROBE_CUDA(cudaEventRecord(ev[0], stream));
  for (int i = 0; i < replays; ++i) {
    PROBE_CUDA(cudaGraphLaunch(exec, stream));
    PROBE_CUDA(cudaEventRecord(ev[i + 1], stream));
  }
  PROBE_CUDA(cudaStreamSynchronize(stream));
  // Five more replays, each read back: the K loop's spans and the CTAs' busy times and clocks.
  std::vector<double> span, busy_mean, busy_max, mhz, span_all;
  std::vector<unsigned long long> st(static_cast<size_t>(kLayers) * c.ctas * 4);
  for (int r = 0; r < 5 && !empty_walk; ++r) {
    PROBE_CUDA(cudaGraphLaunch(exec, stream));
    PROBE_CUDA(cudaStreamSynchronize(stream));
    PROBE_CUDA(cudaMemcpy(st.data(), c.stats, st.size() * 8, cudaMemcpyDeviceToHost));
    for (int l = 0; l < kLayers; ++l) {
      const unsigned long long *L = st.data() + static_cast<size_t>(l) * c.ctas * 4;
      unsigned long long first = ~0ull, start = ~0ull, last = 0;
      double sum = 0, mx = 0, cyc = 0, ns = 0;
      for (int k = 0; k < c.ctas; ++k) {
        const unsigned long long *q = L + 4 * k;
        if (q[1] == 0) continue;
        first = std::min(first, q[1]);
        start = std::min(start, q[0]);
        last = std::max(last, q[2]);
        const double b = static_cast<double>(q[2] - q[1]);
        sum += b;
        mx = std::max(mx, b);
        cyc += static_cast<double>(q[3]);
        ns += b;
      }
      span.push_back(static_cast<double>(last - first) / 1000.0);
      span_all.push_back(static_cast<double>(last - start) / 1000.0);
      busy_mean.push_back(sum / c.ctas / 1000.0);
      busy_max.push_back(mx / 1000.0);
      mhz.push_back(cyc / ns * 1000.0);
    }
  }
  const std::string t1 = utc_now();
  std::vector<double> per_replay(replays);
  for (int i = 0; i < replays; ++i) {
    float ms = 0.0f;
    PROBE_CUDA(cudaEventElapsedTime(&ms, ev[i], ev[i + 1]));
    per_replay[i] = ms;
  }
  const double call_us = median(per_replay) * 1000.0 / kLayers;
  const double flop = 2.0 * tokens * s->outputs * s->cols;
  std::printf("arm %s %d %s window %s %s UTC, %d CTAs, %d replays of %d calls\n", s->name, tokens, empty_walk ? "empty" : "product",
              t0.c_str(), t1.c_str(), c.ctas, replays, kLayers);
  std::printf("  event: %.2f us a call (median replay / %d)\n", call_us, kLayers);
  if (!empty_walk) {
    const double sp = median(span), mz = median(mhz);
    std::printf("  k-loop span (latest end - earliest first stage): %.2f us a call (median of %zu); from the CTAs' start %.2f us\n", sp,
                span.size(), median(span_all));
    std::printf("  CTA busy: mean %.2f us, max %.2f us; SM clock in the loop %.0f MHz\n", median(busy_mean), median(busy_max), mz);
    std::printf("  %.3f GFLOP a call: %.1f TFLOPS on the span, %.1f on the event; %.1f%% of 512 FLOP/clk/SM x %d SMs at %.0f MHz\n",
                flop / 1e9, flop / sp / 1e6, flop / call_us / 1e6, flop / (sp * 1e-6) / (512.0 * c.ctas * mz * 1e6) * 100.0, c.ctas, mz);
    std::printf("  RESULT %s %d span_us %.3f event_us %.3f mhz %.0f busy_mean_us %.3f busy_max_us %.3f\n", s->name, tokens, sp, call_us, mz,
                median(busy_mean), median(busy_max));
  } else {
    std::printf("  RESULT %s %d empty_event_us %.3f\n", s->name, tokens, call_us);
  }
  return 0;
}

}  // namespace

int main(int argc, char **argv) {
  PROBE_CUDA(cudaFuncSetAttribute(probe_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
  const std::string mode = argc > 1 ? argv[1] : "";
  if (mode == "verify") return verify();
  if (mode == "time" && argc >= 5) {
    const Shape *s = shape_named(argv[2]);
    const int tokens = std::atoi(argv[3]);
    if (s != nullptr && tokens > 0 && tokens % 16 == 0) {
      return time_arm(s, tokens, std::atof(argv[4]), argc > 5 && std::string(argv[5]) == "empty");
    }
  }
  std::fprintf(stderr, "usage: ignis_bf16_persistent_probe verify | time <qkv|out> <tokens> <seconds> [empty]\n");
  return 2;
}
