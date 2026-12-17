// ignis kernel leaf: what the FP8 row-scale linear's two sources share (fp8_linear.cu, which every
// build compiles, and fp8_linear_tiled.cu, which only the sm_120a set holds) -- OURS
// (kernel/include/ignis_fp8_linear.h). The weight payload's layout and its codes' widening, and the
// tiled tensor-core route's host side (GitHub #822).
#ifndef IGNIS_FP8_LINEAR_INTERNAL_CUH
#define IGNIS_FP8_LINEAR_INTERNAL_CUH

#include "launch_plan.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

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
// record is read (launch_plan.h device_record).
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

// ---- the verify route (GitHub #983, fp8_linear_verify.cu) --------------------------------------
//
// Records whether the device runs ignis_fp8_linear_verify: 0 either way, or -1 with the error on a value
// of IGNIS_SM120A_ROUTES nobody knows. `device` within kMaxDevices; once per device at load.
int32_t fp8_verify_prepare(int device);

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
static_assert(std::has_unique_object_representations_v<Fp8Weight> &&
                  std::has_unique_object_representations_v<Fp8Shares> &&
                  std::has_unique_object_representations_v<ignis::launch_plan::Fp8SharesLayout>,
              "no padding in a launch argument: every byte of a captured node is the call's");

// How a call is shared out: launch_plan.h's Fp8SharesPlan, its `ctas` CTAs and its layout (the
// units' order, a unit being 16 tokens by a column tile of 128 B rows: 128 outputs, or a SwiGLU's 64
// gate and 64 up rows; which units each CTA takes, no share holding units of two segments), which
// the kernel reads through the same functions as the plan's CPU test.
using Fp8SharesPlan = ignis::launch_plan::Fp8SharesPlan;

// The plan of a call of `b_rows` B rows (its outputs; a SwiGLU's gate and up rows together) x `tokens`
// over `cols` inputs on `device`, a SwiGLU's or not: its launch plan's (launch_plan.h's fp8_linear_shares_plan), from the
// device's record and the form's CTAs an SM, which fp8_tiled_prepare reads; no CTA (0) before it.
Fp8SharesPlan fp8_shares_plan(int device, uint32_t b_rows, uint32_t cols, uint32_t tokens, bool swiglu);

// Enqueues the form on `plan` (counted in fp8_tiled_launches): `mode` an Fp8YMode, or kFp8Swiglu.
// The caller checked the shapes, the alignment and the device.
inline constexpr int kFp8Swiglu = 3;
void fp8_shares_launch(const Fp8SharesPlan &plan, int mode, const __nv_bfloat16 *x, int tokens, int cols,
                       const Fp8Shares &s, cudaStream_t stream);

// ---- the persistent form (GitHub #956, round 3, fp8_linear_persistent.cuh) ----------------------
//
// The route's chain for every output of a BF16-out call (one weight, or the products of one x side by
// side) on one CTA an SM, each a share of the call's atoms (16 tokens x 8 outputs) equal in modelled time,
// 8 warps multiplying while a loader fills a ring of TMA stages: launch_plan.h's
// fp8_linear_persistent_plan, which the kernel walks through the same functions as the plan's CPU test.
// The switch IGNIS_FP8_LINEAR_PERSISTENT (process_environment.h KeptSwitch), read by
// ignis_fp8_linear_prepare (read_fp8_persistent_switch) and kept for the calls after it: unset or `1`, a
// call takes the form where launch_plan.h's fp8_linear_persistent_takes says so; `0`, never (round 2's
// route, the comparison a measurement of the form needs); `atoms`, where it says so, on shares equal in
// atoms (the measurement of the time-equal shares). Throws std::invalid_argument, naming the variable,
// on any other value.
enum class Fp8PersistentSwitch : int { kOff = 0, kOn = 1, kAtoms = 2 };
Fp8PersistentSwitch fp8_persistent_switch();
// Reads the switch again and keeps it; throws as fp8_persistent_switch does. [fp8_linear_tiled.cu]
void read_fp8_persistent_switch();
using Fp8LinearPersistentPlan = ignis::launch_plan::Fp8LinearPersistentPlan;
// The form's plan for `count` segments of `rows[i]` outputs x `tokens` on `device` (no CTA where the
// device's prepare did not set the form up), its shares equal in modelled time or (`time_equal` false)
// in atoms.
Fp8LinearPersistentPlan fp8_persistent_plan(int device, uint32_t tokens, uint32_t count, const uint32_t *rows,
                                            bool time_equal);
// Enqueues the form on `plan` (counted in fp8_tiled_launches), as a dependent of the launch before it on
// the stream, `s` its segments (codes, row scales, BF16 outputs). nullptr, or why it did not launch (a
// tensor map the driver refused, the launch's error). The caller checked the shapes, the alignment and the
// device.
const char *fp8_persistent_launch(const Fp8LinearPersistentPlan &plan, const __nv_bfloat16 *x, int tokens, int cols,
                                  const Fp8Shares &s, cudaStream_t stream);

}  // namespace ignis_moe

#endif  // IGNIS_FP8_LINEAR_INTERNAL_CUH
