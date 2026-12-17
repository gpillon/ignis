// ignis kernel leaf: the sizes one compiled set of MoE ops is written for, and what its sources
// share -- OURS (see kernel/include/ignis_moe.h).
//
// The sources that include this header (moe_set.cu, moe_decode.cu, moe_decode_staged.cu,
// moe_decode_cluster.cu, moe_prefill.cu, moe_prefill_w8a8.cu, moe_router.cu, moe_router_mma.cu) are
// compiled once per geometry
// (kernel/CMakeLists.txt, GitHub #798): the sizes are compile-time constants because the kernels'
// grids, unroll counts and shared memory are written from them. IGNIS_MOE_SET_QWEN4_35B_A3B, the
// compile definition of the second set, picks it; each set's code lives in its own namespace.
#ifndef IGNIS_MOE_SET_CUH
#define IGNIS_MOE_SET_CUH

#include "moe_common.cuh"

#if defined(IGNIS_MOE_SET_QWEN4_35B_A3B)
#define IGNIS_MOE_SET qwen4_35b_a3b
#define IGNIS_MOE_SET_NAME "Qwen4-35B-A3B"
#define IGNIS_MOE_SET_GEOMETRY IGNIS_MOE_QWEN4_35B_A3B
#define IGNIS_MOE_SET_PREPARED_PREFILL 1
#else
#define IGNIS_MOE_SET flash_next
#define IGNIS_MOE_SET_NAME "Flash-Next"
#define IGNIS_MOE_SET_GEOMETRY IGNIS_MOE_FLASH_NEXT
#define IGNIS_MOE_SET_PREPARED_PREFILL 0
#endif

namespace ignis_moe::IGNIS_MOE_SET {

constexpr ignis_moe_geometry kGeometry = IGNIS_MOE_SET_GEOMETRY;
constexpr int kHidden = static_cast<int>(kGeometry.hidden);
constexpr int kExperts = static_cast<int>(kGeometry.experts);
constexpr int kTopK = static_cast<int>(kGeometry.top_k);
constexpr int kInter = static_cast<int>(kGeometry.intermediate);
constexpr int kGateUpOut = 2 * kInter;
static_assert(kExperts <= IGNIS_MOE_MAX_EXPERTS && kTopK <= IGNIS_MOE_MAX_TOP_K, "the geometries' maxima");
// Whether the prefill route prepares each sorted row's operand once, into the workspace, rather
// than in every column CTA of its tile (moe_prefill.cu, GitHub #837): Qwen4-35B-A3B's set does,
// Flash-Next's, whose larger chunk and width would make the region several hundred MB, does not.
constexpr bool kPreparedPrefill = IGNIS_MOE_SET_PREPARED_PREFILL != 0;

// ---- per-device preparation (host) -----------------------------------------------------------

// What ignis_moe_prepare records for a device: the register ticket kernel's grid (0: not
// prepared), the staged kernel's grid, the cluster decode route's CTAs per cluster (0: the
// device runs none) and, in Qwen4-35B-A3B's set, the NVFP4 decode and verify kernels' grids (0: the device
// runs none). require_prepared fails the op, naming it, on a device nobody prepared; nothing
// configures itself lazily, so an op's first call inside a stream capture is like any other.
struct DecodeLaunch {
  int grid = 0;
  int staged_grid = 0;
  int cluster_size = 0;
  int nvfp4_grid = 0;
  int nvfp4_verify_grid = 0;
  int verify_grid = 0;
};
int32_t require_prepared(const char *op, DecodeLaunch *decode);
// Each translation unit's share of ignis_moe_prepare: its kernels' attributes.
int32_t prepare_router();
// GitHub #930: the prompt router's logits on the tensor cores (moe_router_mma.cu). Its prepare reads
// the switch IGNIS_ROUTER_MMA (unset or `1` the route, `0` the FP32 one; any other value fails it,
// by name) and records the device's SM count, which picks the tile; a device without the BF16 MMA
// (sm_80) or the shared memory of the widest tile keeps the FP32 route.
int32_t prepare_router_mma(int device);
bool router_mma_runs(int device);
int32_t router_logits_mma(int device, const char *op, const __nv_bfloat16 *x, int tokens, const __nv_bfloat16 *w,
                          float *logits, cudaStream_t stream);
int32_t prepare_prefill();
int32_t prepare_decode(int *grid);
// The staged kernel (moe_decode_staged.cu): its grid, 0 on a device it does not fit (its shared
// memory) or that has no image of it (it compiles for the sm_120a set alone, GitHub #456); never
// fails and records no error, since a device without it runs the register kernel instead.
void prepare_decode_staged(int *grid);
// The cluster route (moe_decode_cluster.cu): 16 CTAs per expert where the device co-schedules
// a token's kTopK such clusters, else 8, else 0 (the route is then refused); never fails.
void prepare_decode_clusters(int *cluster_size);
int32_t decode_clusters(int cluster_size, const __nv_bfloat16 *x, int tokens, const int32_t *ids,
                        const float *weights, const ignis_moe_slot *slots, long long *acc,
                        cudaStream_t stream);
#if defined(IGNIS_MOE_SET_QWEN4_35B_A3B)
// Qwen4-35B-A3B's routed experts in NVFP4 on the decode route (moe_nvfp4_decode.cu, GitHub #849),
// built for this set alone and in the sm_120a set: the persistent grid, 0 on a device with no
// image of it, where its entry refuses; never fails and records no error.
void prepare_nvfp4_decode(int *grid);
// The same for verify calls past 8 rows (moe_nvfp4_verify.cu, GitHub #983).
void prepare_nvfp4_verify(int *grid);
// The trellis experts' for such calls (moe_decode_verify.cu, GitHub #986), on every device.
int32_t prepare_verify(int *grid);
// The NVFP4 entries' shared refusals (moe_nvfp4.cu), each naming `op`: a workspace not of this
// set's geometry, with no decode row or no prompt row, or on a device nobody prepared; a NULL
// pointer among the call's, or `tokens` outside 1..`most` (the workspace's `capacity`); a layer's
// activation scales NULL, or not finite and positive.
int32_t check_nvfp4_workspace(const char *op, const ignis_moe_workspace *ws);
int32_t check_nvfp4_args(const char *op, const void *x, const int32_t *ids, const float *weights,
                         const ignis_moe_slot *slots, const int64_t *acc, uint32_t tokens, uint32_t most,
                         const char *capacity);
int32_t check_nvfp4_scales(const char *op, const ignis_moe_nvfp4_scales *scales);
#endif
// The staged kernel (moe_decode_staged.cu): the tickets route's 1..kStagedMaxTokens tokens.
struct DecodeCounters;
int32_t decode_staged(int grid, const __nv_bfloat16 *x, int tokens, const int32_t *ids, const float *weights,
                      const ignis_moe_slot *slots, DecodeCounters *counters, int cap, long long *gate_up,
                      long long *acc, unsigned long long *trace, cudaStream_t stream);

// ---- the prefill routes ---------------------------------------------------------------------

// What a prefill call's grouping leaves for the route that multiplies (moe_prefill.cu groups; the
// W8A8 route lives in moe_prefill_w8a8.cu, GitHub #825).
struct PrefillGrouping {
  const __nv_bfloat16 *x;
  const float *weights;
  const ignis_moe_slot *slots;
  const uint32_t *offset;
  const uint32_t *item_count;
  const int2 *items;
  const int32_t *sorted;
  void *h;        // the workspace's prefill_h region
  float *scale;   // inside it, the W8A8 route's down input scales
  float *term;    // and their terms
  long long *acc;
  // Qwen4-35B-A3B's set (kPreparedPrefill, GitHub #940): the W8A8 route prepares gate/up's input
  // once per sorted row, int8 in MMA order with its scale per 128 inputs and its d-term sum, in the
  // workspace's prefill_a and prefill_scale regions. NULL in Flash-Next's set.
  const int32_t *ids;  // the router's ids, [tokens][kTopK]
  uint32_t rows;       // the call's sorted rows, tokens x kTopK
  int8_t *a8;          // [sorted row][kHidden]
  float *a8_scale;     // [sorted row][kHidden / 128]
  float *a8_term;      // [sorted row]
  // GitHub #959 round 4: down's token waves: the grouping's per-chunk bases (each expert's first sorted
  // row in each 64-token chunk of the call), and inside prefill_h the waves' first items and their items.
  const uint32_t *chunk_rows;  // [chunks][kExperts]
  uint32_t *wave_start;        // [waves + 1]
  int4 *wave_items;            // (expert, first row within it, rows, 0)
};
int32_t prepare_prefill_w8a8();
// `split` (IGNIS_MOE_PREFILL_W8A8_SPLIT, GitHub #959): the producer/consumer kernels, W8A8's bits;
// Qwen4-35B-A3B's set alone, refused by Flash-Next's.
int32_t prefill_w8a8(const PrefillGrouping &g, uint32_t items, bool split, cudaStream_t stream);

// ---- slots -----------------------------------------------------------------------------------

// An expert id the router could not have produced traps: it would index outside the slot table
// and the grouping buffers.
__device__ __forceinline__ void check_expert(int expert) {
  if (static_cast<unsigned>(expert) >= static_cast<unsigned>(kExperts)) { __trap(); }
}

// The slot of (expert, projection), trapped if it is not resident: a selected projection without
// a record is a residency bug, and reading it as weights would only hide it.
__device__ __forceinline__ ignis_moe_slot load_slot(const ignis_moe_slot *slots, int expert,
                                                    int projection) {
  check_expert(expert);
  const ignis_moe_slot s = slots[expert * 2 + projection];
  if (s.record == nullptr || !valid_k2(s.k2)) { __trap(); }
  return s;
}

}  // namespace ignis_moe::IGNIS_MOE_SET

#endif  // IGNIS_MOE_SET_CUH
