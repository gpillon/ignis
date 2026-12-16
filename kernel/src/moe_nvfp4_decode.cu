// ignis kernel leaf: Qwen4-35B-A3B's routed experts in NVFP4 for 1..8 decode and verify rows, A16,
// on the tensor cores, in ONE launch for all experts -- OURS (kernel/include/ignis_moe.h,
// ignis_moe_nvfp4_experts_decode_mma; GitHub #849, spec #842). Compiled for Qwen4-35B-A3B's set
// alone, in the sm_120a set (kernel/CMakeLists.txt).
//
// A record (docs/formats/flash-next-layout.md §15.1; moe_nvfp4.cuh's Record and scale_byte) is a
// matrix [out rows][in columns]: the E2M1 codes row-major, two a byte, the even column in the low
// nibble; at the next multiple of 256 the E4M3FN block scales, one per 16 columns of a row, swizzled
// in 512-byte tiles of 128 rows by 4 groups; then the FP32 weight divisor and the FP32 weight scale
// s_w it was made from. Gate/up is one plane [2 x 512][2048], gate's rows first; down is [2048][512].
//
// The arithmetic. A weight is e2m1 x e4m3 x s_w, s_w the record's weight scale (the divisor is
// never read: about one scale in seven is the reciprocal of no binary32). The activations are A16:
// x as given (BF16), and h = bf16(silu(gate) x up). A row's product is a sum of its columns in
// FP32 in one fixed order, scaled once by s_w; each expert's output, times its routing weight, is
// added into the fixed-point accumulator as the trellis routes' is (moe_common.cuh).
//
// On the tensor cores: e2m1 x e4m3 has at most six significant bits and lies in [2^-10, 2688], so
// it is exactly a BF16, and a product of it with a BF16 activation is exact in an m16n8k16 BF16
// MMA; only the FP32 accumulation rounds. The weights are the MMA's A operand (16 rows of the
// matrix), the call's rows its B operand (column t is row t of the call), so a row's sums never
// read another row's activations: an MMA output element depends on its own column of B alone.
//
// One lane's share of an MMA's A operand, row r and the logical columns {2c, 2c+1, 2c+8, 2c+9}
// (c = lane % 4), is taken from the physical columns 32c + 4s .. 32c + 4s + 3 of a 128-column chunk
// at step s (0..7): a lane loads 16 contiguous code bytes of its two rows a chunk, and the B operand
// follows the same permutation, staged in shared memory once a CTA (x) or once a down unit (h). The
// permutation is the same at every width, so a row's sums have one order. The lane makes its codes'
// BF16 values with byte permutes in its registers (codes_bf16), not from a table in shared memory,
// where 32 lanes' lookups fall on the same banks and wait for each other.
//
// GitHub #981: the launch is a programmatic dependent of the one before it, the router's selection. What
// does not depend on the selection comes before the wait: a CTA asks for its x at its first instruction
// (asked for after a unit's weights, x would wait behind every CTA's), stages it, clears its list and
// takes its first ticket while the router runs. The ids, the weights and the slot table are read after
// the wait. x must be complete before the launch ahead starts: the router's logits let the selection
// start only after their own wait for x's writer (moe_router.cu).
//
// The launch is a persistent grid that takes work units by ticket (moe_decode.cu's scheme: the
// next ticket fetched one unit ahead, every gate/up ticket before every down ticket, so a down
// unit waits only on gate/up units held by running CTAs, which wait on nothing). Each unit is eight
// warps, each multiplying one 16-row tile over 512 columns in 32 MMA steps, all of its code and
// scale loads issued first:
//
//   gate/up unit (expert u, block b in 0..31)
//       gate rows 16b .. 16b + 15 (warps 0, 2, 4, 6) and up's (warps 1, 3, 5, 7), each warp one
//       quarter of the 2048 columns; the quarters' sums are added in shared memory in their order,
//       scaled by s_w, and SwiGLU gives entries 16b .. 16b + 15 of h for every row of the call
//       (BF16, into the workspace), then h_ready[u] is bumped.
//   down unit (expert u, block b in 0..15)
//       rows 128b .. 128b + 127, one 16-row tile a warp over h's 512 entries: half of the weights
//       are asked for before the unit waits for h_ready[u] == 32, half after; each output, times s_w and the routing
//       weight of a row that selected u, goes into the accumulator.
//
// A row's result is therefore the same bits at every width 1..8 and at every position in its call,
// and run to run, whatever the CTAs and the order they finish in: its sums are one MMA chain and
// one fixed fp32 sum of the four quarters, and the experts meet only in the integer accumulator
// (test_moe_nvfp4_decode). The last CTA out resets the counters, so the launch replays from a CUDA
// graph. Records are read with plain loads through the slot table; a selected slot whose record is
// NULL or whose tag is not IGNIS_MOE_SLOT_NVFP4 traps.

#include "moe_decode_common.cuh"
#include "moe_nvfp4.cuh"
#include "pdl_launch.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#if !defined(IGNIS_MOE_SET_QWEN4_35B_A3B)
#error "moe_nvfp4_decode.cu is Qwen4-35B-A3B's: kernel/CMakeLists.txt compiles it in that set only"
#endif

namespace ignis_moe::IGNIS_MOE_SET {
namespace {

using nvfp4::DownRecord;
using nvfp4::GateUpRecord;

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kChunkK = 128;                   // the columns of a lane quad's 64 code bytes of a row
constexpr int kSteps = kChunkK / 16;           // MMA steps a chunk
constexpr int kWarpK = kInter;                 // the columns one warp multiplies in a unit, both kinds
constexpr int kWarpChunks = kWarpK / kChunkK;  // 4
constexpr int kQuarters = kHidden / kWarpK;    // gate/up's columns over its warps of one plane
constexpr int kGuRows = 16;                    // gate rows (and as many up rows) a gate/up unit
constexpr int kGuUnits = kInter / kGuRows;     // 32 an expert
constexpr int kDnRows = 16 * kWarps;           // down rows a down unit
constexpr int kDnUnits = kHidden / kDnRows;    // 16 an expert
static_assert(2 * kQuarters == kWarps, "a gate/up unit's warps are gate and up by the quarters of its columns");
static_assert(kHidden % kChunkK == 0 && kWarpK % kChunkK == 0 && kInter % kGuRows == 0 && kHidden % kDnRows == 0,
              "the units tile both projections");
static_assert(kDecodeMaxTokens == 8, "the call's rows are the eight columns of an m16n8k16 B operand");

constexpr int kSelections = kDecodeMaxTokens * kTopK;  // the widest call's
constexpr int kFirstWords = (kSelections + 31) / 32;
static_assert(kExperts <= kThreads && kSelections <= kThreads, "list_experts gives a thread one of each at most");

struct Shared {
  int n_unique;
  int ticket;
  int unique_id[kDecodeMaxUnique];
  uint32_t unique_sel[kDecodeMaxUnique];
  float unique_w[kDecodeMaxUnique][kDecodeMaxTokens];
  int first_of[kExperts];       // the first of the call's selections that names an expert
  uint32_t firsts[kFirstWords];  // a bit a selection: it is its expert's first
  uint32_t scales[256];  // an E4M3FN block scale as BF16x2, both halves
  uint2 x[kHidden / kChunkK][kSteps][kDecodeMaxTokens][4];  // the call's x as B fragments
  union {
    uint2 h[kInter / kChunkK][kSteps][kDecodeMaxTokens][4];  // a down unit's h as B fragments
    float sums[kWarps][16][kDecodeMaxTokens];                // a gate/up unit's warp sums
  } u;
};

struct Params {
  const __nv_bfloat16 *x;
  int tokens;
  const int32_t *ids;
  const float *weights;
  const ignis_moe_slot *slots;
  DecodeCounters *counters;
  int cap;                // the workspace's decode tokens: h's row stride
  __nv_bfloat16 *h;       // BF16 [unique][cap][512], in the workspace's decode_h region
  long long *acc;
};

// A lane's loads for one unit: its two rows' 16 code bytes of each chunk, the two block scales of
// each (groups 2c and 2c + 1 of the chunk, low byte first), and the record's weight scale.
struct Loads {
  uint4 codes[kWarpChunks][2];
  uint32_t scales[kWarpChunks][2];
  float s_w;
};

// Rows `row` and `row + 8` of an `R` record over the chunks chunk0 + kFrom .. chunk0 + kTo - 1: of each, a
// lane's 16 code bytes and its two block scales, groups 2c and 2c + 1, one 16-bit word. The scales'
// byte is moe_nvfp4.cuh's scale_byte(at, 8 chunk + 2c, R::kColsIn), its row's part taken once and
// its group's, (2 chunk + c / 2) x 512, added per chunk, in 32-bit arithmetic: scale_byte's 64-bit
// one, called here, changes this kernel's code.
template <typename R, int kFrom = 0, int kTo = kWarpChunks>
__device__ __forceinline__ void load_rows(const uint8_t *record, int row, int chunk0, Loads &l) {
  constexpr uint32_t kScaleTilesRow = R::kColsIn / 64;
  const int c = threadIdx.x & 3;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int at = row + 8 * r;
    const uint8_t *codes = record + static_cast<size_t>(at) * (R::kColsIn / 2) + 16 * c;
    const uint8_t *scales = record + R::kScaleOffset + (at / 128) * kScaleTilesRow * 512 + (at % 32) * 16 +
                            ((at % 128) / 32) * 4 + 2 * (c & 1);
#pragma unroll
    for (int ch = kFrom; ch < kTo; ++ch) {
      const int chunk = chunk0 + ch;
      l.codes[ch][r] = __ldg(reinterpret_cast<const uint4 *>(codes + chunk * (kChunkK / 2)));
      l.scales[ch][r] = __ldg(reinterpret_cast<const unsigned short *>(scales + (2 * chunk + (c >> 1)) * 512));
    }
  }
  l.s_w = __ldg(reinterpret_cast<const float *>(record + R::kWeightScaleOffset));
}

__device__ __forceinline__ uint32_t mul_bf16x2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t selectors) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(selectors));
  return d;
}

// The four E2M1 codes in the low 16 bits of `w` as BF16, codes 0 and 1 in `lo`, 2 and 3 in `hi`. The
// magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6 are the BF16 0000, 3F00, 3F80, 3FC0, 4000, 4040, 4080, 40C0:
// a code's low three bits pick its high and its low byte out of eight. A selector's fourth bit
// spreads the picked byte's sign, so over bytes 0x80 a code's sign bit makes 0xFF of 0x80.
__device__ __forceinline__ void codes_bf16(uint32_t w, uint32_t &lo, uint32_t &hi) {
  const uint32_t magnitude = w & 0x7777u;
  const uint32_t high = prmt(0x3F3F3F00u, 0x40404040u, magnitude);
  const uint32_t low = prmt(0xC0800000u, 0xC0804000u, magnitude);
  const uint32_t sign = prmt(0x80808080u, 0x80808080u, w) << 7 & 0x80808080u;
  lo = prmt(low, high | sign, 0x5140u);
  hi = prmt(low, high | sign, 0x7362u);
}

__device__ __forceinline__ uint32_t word_of(const uint4 &v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

// acc += the warp's 16-row tile (rows g and g + 8 of the lane) times the B fragments of the
// chunks `b[0..3]`, in one fixed order.
__device__ __forceinline__ void mma_rows(const Shared &s, const Loads &l, const uint2 (*b)[kSteps][kDecodeMaxTokens][4],
                                         float (&acc)[4]) {
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int c = lane & 3;
#pragma unroll
  for (int ch = 0; ch < kWarpChunks; ++ch) {
    const uint32_t s0[2] = {s.scales[l.scales[ch][0] & 0xFFu], s.scales[l.scales[ch][0] >> 8 & 0xFFu]};
    const uint32_t s1[2] = {s.scales[l.scales[ch][1] & 0xFFu], s.scales[l.scales[ch][1] >> 8 & 0xFFu]};
#pragma unroll
    for (int st = 0; st < kSteps; ++st) {
      const uint32_t w0 = word_of(l.codes[ch][0], st / 2);
      const uint32_t w1 = word_of(l.codes[ch][1], st / 2);
      const int sh = 16 * (st & 1);
      const int grp = st / 4;  // group 2c (steps 0..3) or 2c + 1 (4..7) of the chunk
      uint32_t a[4];
      codes_bf16(w0 >> sh, a[0], a[2]);
      codes_bf16(w1 >> sh, a[1], a[3]);
      a[0] = mul_bf16x2(a[0], s0[grp]);
      a[1] = mul_bf16x2(a[1], s1[grp]);
      a[2] = mul_bf16x2(a[2], s0[grp]);
      a[3] = mul_bf16x2(a[3], s1[grp]);
      const uint2 x = b[ch][st][g][c];
      mma_bf16(acc, a, x.x, x.y);
    }
  }
}

// Eight BF16 of row t from column k0 on, as B fragments: physical columns 32c + 4s .. 32c + 4s + 3
// of chunk C are dst[C][s][t][c].
__device__ __forceinline__ void stage_eight(uint2 (*dst)[kSteps][kDecodeMaxTokens][4], int t, int k0, const uint4 &v) {
  const int chunk = k0 / kChunkK;
  const int c = (k0 % kChunkK) / 32;
  const int st = (k0 % 32) / 4;
  dst[chunk][st][t][c] = make_uint2(v.x, v.y);
  dst[chunk][st + 1][t][c] = make_uint2(v.z, v.w);
}

// A thread's share of the call's x: the pieces of eight BF16, row-major, at its index and every
// kThreads after it.
constexpr int kXPieces = kHidden / 8;                                // a row's
constexpr int kXLoads = kXPieces * kDecodeMaxTokens / kThreads;      // a thread's of the widest call
static_assert(kXPieces * kDecodeMaxTokens % kThreads == 0, "the threads share the widest call's x evenly");
struct XLoads {
  uint4 v[kXLoads];
};

__device__ __forceinline__ void load_x(const Params &p, XLoads &x) {
#pragma unroll
  for (int j = 0; j < kXLoads; ++j) {
    const int i = threadIdx.x + j * kThreads;
    if (i < p.tokens * kXPieces) x.v[j] = __ldg(reinterpret_cast<const uint4 *>(p.x) + i);
  }
}

__device__ __forceinline__ void stage_x(Shared &s, const Params &p, const XLoads &x) {
#pragma unroll
  for (int j = 0; j < kXLoads; ++j) {
    const int i = threadIdx.x + j * kThreads;
    if (i < p.tokens * kXPieces) stage_eight(s.x, i / kXPieces, i % kXPieces * 8, x.v[j]);
  }
}

// Expert slot u's h for the call's rows, read through the L2: this launch wrote it.
__device__ __forceinline__ void stage_h(Shared &s, const Params &p, int u) {
  constexpr int kPieces = kInter / 8;
  const __nv_bfloat16 *h = p.h + static_cast<size_t>(u) * p.cap * kInter;
  for (int i = threadIdx.x; i < p.tokens * kPieces; i += kThreads) {
    const int t = i / kPieces;
    const int k0 = i % kPieces * 8;
    stage_eight(s.u.h, t, k0, __ldcg(reinterpret_cast<const uint4 *>(h + static_cast<size_t>(t) * kInter + k0)));
  }
}

// The BF16 bits of an E4M3FN byte (0x7F and 0xFF: NaN).
__device__ __forceinline__ uint32_t e4m3_bf16(uint32_t byte) {
  constexpr uint16_t subnormal[8] = {0x0000, 0x3B00, 0x3B80, 0x3BC0, 0x3C00, 0x3C20, 0x3C40, 0x3C60};  // m x 2^-9
  const uint32_t e = byte >> 3 & 15u;
  const uint32_t m = byte & 7u;
  if (e == 15u && m == 7u) return 0x7FC0u;
  return (e == 0u ? subnormal[m] : (e + 120u) << 7 | m << 4) | (byte & 0x80u) << 8;
}

// What build_unique (moe_decode_common.cuh) leaves, the distinct experts in order of first
// appearance with each row's weight for them and the mask of rows that selected them, in a fixed
// number of steps: a selection reads its id and its weight once, and finds its expert's first by an
// atomic minimum over the experts where build_unique reads every id before it. Every thread takes
// part, and the caller's next barrier comes before the first read of what it leaves.
__device__ __forceinline__ void clear_list(Shared &s) {
  const int i = threadIdx.x;
  if (i < kExperts) s.first_of[i] = kSelections;
  if (i < kFirstWords) s.firsts[i] = 0u;
  if (i < kDecodeMaxUnique) s.unique_sel[i] = 0u;
  for (int j = i; j < kDecodeMaxUnique * kDecodeMaxTokens; j += kThreads) (&s.unique_w[0][0])[j] = 0.0f;
}

__device__ __forceinline__ void list_experts(Shared &s, const Params &p) {
  const int i = threadIdx.x;
  const bool selects = i < p.tokens * kTopK;
  int expert = 0;
  float weight = 0.0f;
  if (selects) {
    expert = __ldcg(p.ids + i);
    weight = __ldcg(p.weights + i);
    check_expert(expert);
    atomicMin(&s.first_of[expert], i);
  }
  __syncthreads();
  const int first = selects ? s.first_of[expert] : kSelections;
  if (first == i) atomicOr(&s.firsts[i / 32], 1u << (i % 32));
  __syncthreads();
  // The firsts before `first`, which is its expert's place in the list; all of them, for the count.
  int before = 0;
  int count = 0;
#pragma unroll
  for (int w = 0; w < kFirstWords; ++w) {
    const uint32_t bits = s.firsts[w];
    count += __popc(bits);
    before += w < first / 32 ? __popc(bits) : w == first / 32 ? __popc(bits & ((1u << (first % 32)) - 1u)) : 0;
  }
  if (selects) {
    if (first == i) s.unique_id[before] = expert;
    s.unique_w[before][i / kTopK] = weight;
    atomicOr(&s.unique_sel[before], 1u << (i / kTopK));
  }
  if (i == 0) s.n_unique = count;
}

__device__ void gate_up_unit(Shared &s, const Params &p, int u, int b) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int plane = warp & 1;
  const int quarter = warp >> 1;
  Loads l;
  const uint8_t *record = nvfp4::record_of(p.slots, s.unique_id[u], IGNIS_MOE_PROJ_GATE_UP);
  load_rows<GateUpRecord>(record, plane * kInter + b * kGuRows + (lane >> 2), quarter * kWarpChunks, l);
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  mma_rows(s, l, s.x + quarter * kWarpChunks, acc);
  const int g = lane >> 2;
  const int c = lane & 3;
  s.u.sums[warp][g][2 * c] = acc[0];
  s.u.sums[warp][g][2 * c + 1] = acc[1];
  s.u.sums[warp][g + 8][2 * c] = acc[2];
  s.u.sums[warp][g + 8][2 * c + 1] = acc[3];
  __syncthreads();
  if (threadIdx.x < kGuRows * kDecodeMaxTokens) {
    const int i = threadIdx.x / kDecodeMaxTokens;
    const int t = threadIdx.x % kDecodeMaxTokens;
    if (t < p.tokens) {
      float gate = s.u.sums[0][i][t];
      float up = s.u.sums[1][i][t];
#pragma unroll
      for (int q = 1; q < kQuarters; ++q) {
        gate += s.u.sums[2 * q][i][t];
        up += s.u.sums[2 * q + 1][i][t];
      }
      gate *= l.s_w;
      up *= l.s_w;
      p.h[(static_cast<size_t>(u) * p.cap + t) * kInter + b * kGuRows + i] = __float2bfloat16_rn(silu(gate) * up);
    }
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) atomicAdd(&p.counters->h_ready[u], 1u);
}

__device__ void down_unit(Shared &s, const Params &p, int u, int b) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int row = b * kDnRows + warp * 16 + (lane >> 2);
  Loads l;
  // The weights do not depend on h: half of their loads are in flight while the unit waits for it, and
  // half leave after, so they take less of the memory's time from the gate/up units it waits for.
  const uint8_t *record = nvfp4::record_of(p.slots, s.unique_id[u], IGNIS_MOE_PROJ_DOWN);
  load_rows<DownRecord, 0, kWarpChunks / 2>(record, row, 0, l);
  if (threadIdx.x == 0) {
    while (ld_acquire(&p.counters->h_ready[u]) < static_cast<uint32_t>(kGuUnits)) __nanosleep(64);
  }
  __syncthreads();
  stage_h(s, p, u);
  load_rows<DownRecord, kWarpChunks / 2, kWarpChunks>(record, row, 0, l);
  __syncthreads();
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  mma_rows(s, l, s.u.h, acc);
  const uint32_t sel = s.unique_sel[u];
  const int c = lane & 3;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int t = 2 * c + j;
    if (t < p.tokens && (sel >> t & 1u)) {
      const float wt = s.unique_w[u][t];
      add_fixed(p.acc + static_cast<size_t>(t) * kHidden + row, wt * (acc[j] * l.s_w));
      add_fixed(p.acc + static_cast<size_t>(t) * kHidden + row + 8, wt * (acc[2 + j] * l.s_w));
    }
  }
  __syncthreads();  // every warp is done reading s.u.h before the next unit stages its own
}

__global__ void __launch_bounds__(kThreads, 2) nvfp4_decode_kernel(Params p) {
  __shared__ Shared s;
  XLoads x;
  load_x(p, x);
  static_assert(kThreads == 256, "a thread an E4M3 byte");
  const uint32_t scale = e4m3_bf16(threadIdx.x);
  s.scales[threadIdx.x] = scale | scale << 16;
  clear_list(s);
  if (threadIdx.x == 0) s.ticket = static_cast<int>(atomicAdd(&p.counters->ticket, 1u));
  stage_x(s, p, x);
  __syncthreads();
  ignis::pdl::wait();
  list_experts(s, p);
  __syncthreads();
  const int n_unique = s.n_unique;
  const int n_gate_up = n_unique * kGuUnits;
  const int n_total = n_gate_up + n_unique * kDnUnits;
  int ticket = s.ticket;
  __syncthreads();
  while (ticket < n_total) {
    // The next ticket is taken now and read after this unit (moe_decode.cu: still deadlock-free).
    uint32_t next = 0;
    if (threadIdx.x == 0) next = atomicAdd(&p.counters->ticket, 1u);
    if (ticket < n_gate_up) {
      gate_up_unit(s, p, ticket / kGuUnits, ticket % kGuUnits);
    } else {
      const int d = ticket - n_gate_up;
      down_unit(s, p, d / kDnUnits, d % kDnUnits);
    }
    if (threadIdx.x == 0) s.ticket = static_cast<int>(next);
    __syncthreads();
    ticket = s.ticket;
    __syncthreads();
  }
  // The last CTA out leaves the counters as it found them, so the launch replays.
  if (threadIdx.x == 0) {
    __threadfence();
    if (atomicAdd(&p.counters->done, 1u) == gridDim.x - 1) {
      for (int u = 0; u < n_unique; ++u) p.counters->h_ready[u] = 0;
      p.counters->ticket = 0;
      p.counters->done = 0;
      __threadfence();
    }
  }
}

}  // namespace

void prepare_nvfp4_decode(int *grid) {
  int device = 0, sms = 0, per_sm = 0;
  cudaError_t err = cudaGetDevice(&device);
  if (err == cudaSuccess) err = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  if (err == cudaSuccess) err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, nvfp4_decode_kernel, kThreads, 0);
  if (err != cudaSuccess) (void)cudaGetLastError();  // no image of the kernel here is an answer, not an error to keep
  *grid = err == cudaSuccess ? sms * per_sm : 0;
}

int32_t nvfp4_experts_decode(const char *op, const void *x, uint32_t tokens, const int32_t *ids, const float *weights,
                             const ignis_moe_slot *slots, const ignis_moe_workspace *workspace, int64_t *acc,
                             void *stream) {
  if (check_nvfp4_workspace(op, workspace) != 0) return -1;
  if (check_nvfp4_args(op, x, ids, weights, slots, acc, tokens, workspace->decode_tokens, "decode_tokens") != 0) return -1;
  if ((reinterpret_cast<uintptr_t>(x) & 15) != 0) return fail(std::string(op) + ": x must be 16-byte aligned");
  DecodeLaunch launch;
  if (require_prepared(op, &launch) != 0) return -1;
  if (launch.nvfp4_grid == 0) {
    return fail(std::string(op) + ": this device runs no NVFP4 decode kernel (it is built for the sm_120a set alone)");
  }
  const WorkspaceLayout l = workspace_layout(workspace->decode_tokens, workspace->prefill_tokens);
  char *ws = static_cast<char *>(workspace->base);
  Params p;
  p.x = static_cast<const __nv_bfloat16 *>(x);
  p.tokens = static_cast<int>(tokens);
  p.ids = ids;
  p.weights = weights;
  p.slots = slots;
  p.counters = reinterpret_cast<DecodeCounters *>(ws + l.decode_counters);
  p.cap = static_cast<int>(workspace->decode_tokens);
  p.h = reinterpret_cast<__nv_bfloat16 *>(ws + l.decode_h);
  p.acc = reinterpret_cast<long long *>(acc);
  const cudaError_t err = ignis::pdl::launch(nvfp4_decode_kernel, dim3(static_cast<unsigned>(launch.nvfp4_grid)), dim3(kThreads),
                                             0, static_cast<cudaStream_t>(stream), true, p);
  if (err != cudaSuccess) return fail(std::string(op) + ": " + cudaGetErrorString(err));
  return check_launch(op);
}

}  // namespace ignis_moe::IGNIS_MOE_SET

extern "C" int32_t ignis_moe_nvfp4_experts_decode_mma(const void *x, uint32_t tokens, const int32_t *ids,
                                                      const float *weights, const struct ignis_moe_slot *slots,
                                                      const struct ignis_moe_workspace *workspace, int64_t *acc,
                                                      void *stream) {
  return ignis_moe::IGNIS_MOE_SET::nvfp4_experts_decode("ignis_moe_nvfp4_experts_decode_mma", x, tokens, ids, weights,
                                                        slots, workspace, acc, stream);
}
