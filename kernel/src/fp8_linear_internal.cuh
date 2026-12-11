// ignis kernel leaf: what the FP8 row-scale linear's two sources share (fp8_linear.cu, which every
// build compiles, and fp8_linear_tiled.cu, which only the sm_120a set holds) -- OURS
// (kernel/include/ignis_fp8_linear.h). The weight payload's layout and its codes' widening, and the
// tiled tensor-core route's host side (GitHub #822).
#ifndef IGNIS_FP8_LINEAR_INTERNAL_CUH
#define IGNIS_FP8_LINEAR_INTERNAL_CUH

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ignis_moe {
namespace {

__host__ __device__ inline size_t scale_offset(uint32_t rows, uint32_t cols) {
  return (static_cast<size_t>(rows) * cols + 255) / 256 * 256;
}

__device__ __forceinline__ float2 e4m3x2_to_float2(uint16_t v) {
  const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(v), __NV_E4M3);
  return __half22float2(*reinterpret_cast<const __half2 *>(&h));
}

__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2(uint16_t v) {
  const float2 f = e4m3x2_to_float2(v);
  const __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);  // exact: E4M3 fits BF16
  return *reinterpret_cast<const uint32_t *>(&b);
}

struct Fp8Weight {
  const uint8_t *codes;
  const __nv_bfloat16 *scales;
};

__host__ inline Fp8Weight fp8_weight(const void *payload, uint32_t rows, uint32_t cols) {
  const uint8_t *p = static_cast<const uint8_t *>(payload);
  return Fp8Weight{p, reinterpret_cast<const __nv_bfloat16 *>(p + scale_offset(rows, cols))};
}

}  // namespace

// The devices the route's per-device tables cover, both sources' (a device id past them is refused
// by ignis_fp8_linear_prepare).
inline constexpr int kMaxDevices = 64;

// The SM count of `device`'s record (launch_plan.h, GitHub #955), which ignis_fp8_linear_prepare reads
// first, 0 out of range: the sized GEMV's grid (GitHub #874) is held to it. [fp8_linear.cu]
int fp8_device_sms(int device);

// ---- the tiled tensor-core route (GitHub #822, fp8_linear_tiled.cu) ---------------------------
//
// Past the GEMV route's widths a call of the single linear or of its residual add runs this route
// wherever the device holds its image: each output computed by the instructions the portable route
// (fp8_linear.cu's fp8_mma_kernel) runs for it, in the same order, so the same bits, on a tile sized
// to the call so that its grid fills the card. Host side; never called inside a capture but through
// a launch.

// The tiles, largest first (ignis_fp8_linear.h's IGNIS_FP8_TILES of them).
enum Fp8Tile : int { kTile128x128 = 0, kTile64x64 = 1, kTile32x64 = 2, kTileCount = 3 };

// The output's form: BF16, fp32, or BF16 added in place to the residual y holds.
enum Fp8YMode : int { kYBf16 = 0, kYF32 = 1, kYAdd = 2 };

// Configures the current device for the route: 0 and `here` true when the device holds its image
// (kernel attributes set), 0 and `here` false when it holds none (the route is not taken), -1 with
// the error recorded on any other failure. Once per device at load, outside any capture, after its
// SM count is read (fp8_device_sms).
int32_t fp8_tiled_prepare(int device, bool &here);

// Whether the device's prepare found the image.
bool fp8_tiled_here(int device);

// The tile a call of `rows` x `tokens` takes on `device`: its launch plan's (launch_plan.h's
// fp8_linear_tile), from the device's record.
Fp8Tile fp8_tiled_pick(int device, uint32_t rows, uint32_t tokens);

// Enqueues y = the linear of x on `tile` (counted in fp8_tiled_launches), the weight's codes and
// row scales as fp8_weight splits a payload; the caller checked the shape, the alignment and the
// device.
void fp8_tiled_launch(Fp8Tile tile, Fp8YMode mode, const __nv_bfloat16 *x, int tokens, int rows, int cols,
                      const uint8_t *codes, const __nv_bfloat16 *scales, void *y, cudaStream_t stream);

uint64_t fp8_tiled_launches();

// ---- the equal-share form (GitHub #956, fp8_linear_tiled.cu) ----------------------------------
//
// The tiled route's chain for every output on the 128 x 128 tile's warps and stages, on a grid of
// resident CTAs each of which takes an equal share of the call, within 16 tokens: the card's SMs
// all work until the call's end at any width. Its B rows may be several weights side by side (the
// products of one x in one launch) or a SwiGLU's gate and up.

// The most weights one launch takes side by side (ignis_fp8_linear.h's IGNIS_FP8_MAX_SEGMENTS).
inline constexpr int kShareSegments = 4;

// A launch's weights: segment i holds the B rows [first[i], first[i + 1]) of the call, its codes
// and row scales as fp8_weight splits a payload, written to y[i] as a single call of its rows
// writes them. A SwiGLU's is two segments of the same rows, its gate then its up, written to y[0].
struct Fp8Shares {
  const uint8_t *codes[kShareSegments];
  const __nv_bfloat16 *scales[kShareSegments];
  void *y[kShareSegments];
  int first[kShareSegments + 1];
  int count;
};

// How a call is shared out (launch_plan.h's Fp8SharesPlan): `ctas` CTAs, and the units' order. A
// unit is 16 tokens (one m16 group) by a column tile (128 B rows: 128 outputs, or a SwiGLU's 64 gate
// and 64 up rows); the units run band by band, a band being `band` groups of tokens, within a band
// column tile by column tile and within a tile group by group. CTA c < `full` takes units
// [8 c, 8 c + 8), a pass; the other ctas - full share the R units left equally, CTA full + i taking
// [8 full + R i / (ctas - full), 8 full + R (i + 1) / (ctas - full)).
struct Fp8SharesPlan {
  int ctas;
  int full;
  int band;
  bool takes;  // whether a single product takes the form (launch_plan.h's fp8_linear_takes_shares)
};

// The plan of a call of `b_rows` B rows (its outputs; a SwiGLU's gate and up rows together) x `tokens`
// over `cols` inputs on `device`: its launch plan's (launch_plan.h's fp8_linear_shares_plan), from the
// device's record and the form's CTAs an SM, which fp8_tiled_prepare reads; no CTA (0) before it.
Fp8SharesPlan fp8_shares_plan(int device, uint32_t b_rows, uint32_t cols, uint32_t tokens);

// Enqueues the form on `plan` (counted in fp8_tiled_launches): `mode` an Fp8YMode, or kFp8Swiglu.
// The caller checked the shapes, the alignment and the device.
inline constexpr int kFp8Swiglu = 3;
void fp8_shares_launch(const Fp8SharesPlan &plan, int mode, const __nv_bfloat16 *x, int tokens, int cols,
                       const Fp8Shares &s, cudaStream_t stream);

}  // namespace ignis_moe

#endif  // IGNIS_FP8_LINEAR_INTERNAL_CUH
