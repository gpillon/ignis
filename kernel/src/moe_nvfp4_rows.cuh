// ignis kernel leaf: what the two kernels of Qwen4-35B-A3B's NVFP4 experts for decode and verify rows
// share -- OURS: moe_nvfp4_decode.cu's, every expert by every row of a call of up to 8, and
// moe_nvfp4_verify.cu's, an expert by the rows that selected it, for wider calls. The units both cut a
// record into, a lane's loads for one, the codes' and scales' BF16 values, and a warp's products, whose
// order is the row's bits: a row has the same on both (moe_nvfp4_decode.cu's header is the arithmetic).
#ifndef IGNIS_MOE_NVFP4_ROWS_CUH
#define IGNIS_MOE_NVFP4_ROWS_CUH

#include "launch_plan.h"
#include "moe_decode_common.cuh"
#include "moe_nvfp4.cuh"

#if !defined(IGNIS_MOE_SET_QWEN4_35B_A3B)
#error "moe_nvfp4_rows.cuh is Qwen4-35B-A3B's: kernel/CMakeLists.txt compiles its kernels in that set only"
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
// chunks `b[0..3]`, in one fixed order; `s.scales` the E4M3FN bytes as BF16x2 (e4m3_bf16 twice).
template <typename S>
__device__ __forceinline__ void mma_rows(const S &s, const Loads &l, const uint2 (*b)[kSteps][kDecodeMaxTokens][4],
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

// The BF16 bits of an E4M3FN byte (0x7F and 0xFF: NaN).
__device__ __forceinline__ uint32_t e4m3_bf16(uint32_t byte) {
  constexpr uint16_t subnormal[8] = {0x0000, 0x3B00, 0x3B80, 0x3BC0, 0x3C00, 0x3C20, 0x3C40, 0x3C60};  // m x 2^-9
  const uint32_t e = byte >> 3 & 15u;
  const uint32_t m = byte & 7u;
  if (e == 15u && m == 7u) return 0x7FC0u;
  return (e == 0u ? subnormal[m] : (e + 120u) << 7 | m << 4) | (byte & 0x80u) << 8;
}

// Either kernel's grid on the current device (launch_plan::drawn_work_ctas), read at load.
template <typename Kernel>
int persistent_grid(Kernel *kernel) {
  ignis::launch_plan::DeviceRecord card;
  int per_sm = 0;
  if (ignis::launch_plan::current_device_record(&card) != nullptr) return 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, kThreads, 0) != cudaSuccess) {
    (void)cudaGetLastError();  // no image of the kernel here is an answer, not an error to keep
    return 0;
  }
  return ignis::launch_plan::drawn_work_ctas(card, per_sm);
}

}  // namespace
}  // namespace ignis_moe::IGNIS_MOE_SET

#endif  // IGNIS_MOE_NVFP4_ROWS_CUH
