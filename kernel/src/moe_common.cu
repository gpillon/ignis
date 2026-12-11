// ignis kernel leaf: the MoE ops' error channel, record sizes and the trellis decode seam -- OURS
// (kernel/include/ignis_moe.h).

#include "moe_common.cuh"
#include "moe_prefill_columns.h"
#include "trellis_decode.cuh"

#include <cuda_runtime.h>

#include <atomic>
#include <string>

namespace ignis_moe {

namespace {
thread_local std::string g_last_error = "no error";
}

const char *last_error_cstr() { return g_last_error.c_str(); }

void set_error(const std::string &message) { g_last_error = message; }

int32_t fail(const std::string &message) {
  set_error(message);
  return -1;
}

// The compiled sets (moe_set.cu, built once per geometry).
namespace flash_next {
extern const MoeSet kSet;
}
namespace qwen4_35b_a3b {
extern const MoeSet kSet;
}

namespace {

constexpr const MoeSet *kSets[] = {&flash_next::kSet, &qwen4_35b_a3b::kSet};

std::atomic<bool> g_prepared[kMoeMaxDevices];  // by ignis_moe_prepare, for any set

std::string describe(const ignis_moe_geometry &g) {
  return std::to_string(g.experts) + " experts, top-" + std::to_string(g.top_k) + ", " + std::to_string(g.hidden) +
         " -> " + std::to_string(g.intermediate) + " -> " + std::to_string(g.hidden);
}

}  // namespace

const MoeSet *moe_set(const char *op, const ignis_moe_geometry *geometry) {
  if (geometry == nullptr) {
    fail(std::string(op) + ": geometry is NULL");
    return nullptr;
  }
  for (const MoeSet *set : kSets) {
    const ignis_moe_geometry &g = set->geometry;
    if (g.hidden == geometry->hidden && g.experts == geometry->experts && g.top_k == geometry->top_k &&
        g.intermediate == geometry->intermediate) {
      return set;
    }
  }
  std::string known;
  for (const MoeSet *set : kSets) {
    known += std::string(known.empty() ? "" : ", ") + set->name + " (" + describe(set->geometry) + ")";
  }
  fail(std::string(op) + ": the MoE ops are compiled for " + known + ", not for " + describe(*geometry));
  return nullptr;
}

// The set `workspace` is for (its geometry's) when its description is usable, else null with the
// reason recorded for `op`.
const MoeSet *workspace_set(const char *op, const ignis_moe_workspace *ws) {
  if (ws == nullptr || ws->base == nullptr) {
    fail(std::string(op) + ": workspace is NULL");
    return nullptr;
  }
  const MoeSet *set = moe_set(op, &ws->geometry);
  if (set == nullptr) return nullptr;
  if (ws->decode_tokens == 0 || ws->decode_tokens > IGNIS_MOE_DECODE_MAX_TOKENS) {
    fail(std::string(op) + ": workspace decode_tokens must be 1.." + std::to_string(IGNIS_MOE_DECODE_MAX_TOKENS));
    return nullptr;
  }
  if (ws->prefill_tokens == 0) {
    fail(std::string(op) + ": workspace prefill_tokens must be at least 1");
    return nullptr;
  }
  if (ws->decode_route != IGNIS_MOE_DECODE_TICKETS && ws->decode_route != IGNIS_MOE_DECODE_CLUSTERS &&
      ws->decode_route != IGNIS_MOE_DECODE_REGISTERS && ws->decode_route != IGNIS_MOE_DECODE_SELECTED) {
    fail(std::string(op) + ": workspace decode_route " + std::to_string(ws->decode_route) +
         " is none of IGNIS_MOE_DECODE_TICKETS, IGNIS_MOE_DECODE_CLUSTERS, IGNIS_MOE_DECODE_REGISTERS, "
         "IGNIS_MOE_DECODE_SELECTED");
    return nullptr;
  }
  if (ws->prefill_route != IGNIS_MOE_PREFILL_F16 && ws->prefill_route != IGNIS_MOE_PREFILL_W8A8 &&
      ws->prefill_route != IGNIS_MOE_PREFILL_W8A8_SPLIT) {
    fail(std::string(op) + ": workspace prefill_route " + std::to_string(ws->prefill_route) +
         " is none of IGNIS_MOE_PREFILL_F16, IGNIS_MOE_PREFILL_W8A8, IGNIS_MOE_PREFILL_W8A8_SPLIT");
    return nullptr;
  }
  return set;
}

int32_t require_device_prepared(const char *op) {
  int device = 0;
  const cudaError_t err = cudaGetDevice(&device);
  if (err != cudaSuccess) return fail(std::string(op) + ": " + cudaGetErrorString(err));
  if (device < 0 || device >= kMoeMaxDevices || !g_prepared[device].load()) {
    return fail(std::string(op) + ": device " + std::to_string(device) +
                " is not prepared; call ignis_moe_prepare (or ignis_moe_workspace_init) at load");
  }
  return 0;
}

int32_t check_launch(const char *op) {
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    return fail(std::string(op) + ": launch failed: " + cudaGetErrorString(err));
  }
  return 0;
}

namespace {

// One warp per tile: each lane reads its two words, decodes its eight weights and stores them
// at their (row, column) -- the expert ops' own decoder, writing instead of multiplying.
template <int K2>
__global__ void trellis_reconstruct_kernel(const uint32_t *trellis, int tiles_k, int tiles_n, __half *w) {
  const int lane = threadIdx.x & 31;
  const int warps = (blockDim.x >> 5) * gridDim.x;
  constexpr int words = ignis_trellis::tile_words(K2);
  const ignis_trellis::LanePlan plan = ignis_trellis::lane_plan(K2, lane);
  const int out = tiles_n * 16;
  const int r0 = (lane % 4) * 2;
  const int c0 = lane / 4;
  for (int tile = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); tile < tiles_k * tiles_n;
       tile += warps) {
    const uint32_t *t = trellis + static_cast<size_t>(tile) * words;
    uint32_t frag[4];
    ignis_trellis::decode_fragment<K2>(t[plan.w0], t[plan.w1], plan, frag);
    const int tk = tile / tiles_n;
    const int tn = tile % tiles_n;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = tk * 16 + r0 + ((i & 1) ? 8 : 0);
      const int c = tn * 16 + c0 + ((i & 2) ? 8 : 0);
      const __half2 v = *reinterpret_cast<const __half2 *>(&frag[i]);
      w[static_cast<size_t>(r) * out + c] = __low2half(v);
      w[static_cast<size_t>(r + 1) * out + c] = __high2half(v);
    }
  }
}

}  // namespace
}  // namespace ignis_moe

using namespace ignis_moe;

extern "C" int32_t ignis_moe_check_geometry(const struct ignis_moe_geometry *geometry) {
  return moe_set("ignis_moe_check_geometry", geometry) != nullptr ? 0 : -1;
}

extern "C" int32_t ignis_moe_record_bytes(const struct ignis_moe_geometry *geometry, uint32_t projection, uint32_t k2,
                                          uint64_t *bytes) {
  if (bytes == nullptr) return fail("ignis_moe_record_bytes: bytes is NULL");
  if (!valid_k2(k2)) return fail("ignis_moe_record_bytes: k2 must be 4, 5, 6 or 8");
  if (moe_set("ignis_moe_record_bytes", geometry) == nullptr) return -1;
  uint64_t in = 0, out = 0;
  if (projection == IGNIS_MOE_PROJ_GATE_UP) {
    in = geometry->hidden;
    out = 2 * geometry->intermediate;
  } else if (projection == IGNIS_MOE_PROJ_DOWN) {
    in = geometry->intermediate;
    out = geometry->hidden;
  } else {
    return fail("ignis_moe_record_bytes: unknown projection");
  }
  const uint64_t data = trellis_bytes(static_cast<uint32_t>(in), static_cast<uint32_t>(out), k2) + 2 * in + 2 * out;
  *bytes = (data + 4095) / 4096 * 4096;
  return 0;
}

extern "C" int32_t ignis_moe_trellis_reconstruct(const void *trellis, uint32_t k2, uint32_t in,
                                                 uint32_t out, void *w_f16, void *stream) {
  if (trellis == nullptr || w_f16 == nullptr) {
    return fail("ignis_moe_trellis_reconstruct: NULL pointer");
  }
  if (!valid_k2(k2)) return fail("ignis_moe_trellis_reconstruct: k2 must be 4, 5, 6 or 8");
  if (in == 0 || out == 0 || in % 16 != 0 || out % 16 != 0) {
    return fail("ignis_moe_trellis_reconstruct: in and out must be positive multiples of 16");
  }
  if ((reinterpret_cast<uintptr_t>(trellis) & 3) != 0) {
    return fail("ignis_moe_trellis_reconstruct: trellis must be 4-byte aligned");
  }
  const int tiles = static_cast<int>(in / 16 * (out / 16));
  const int warps_per_block = 8;
  const int blocks = (tiles + warps_per_block - 1) / warps_per_block;
  const dim3 grid(blocks < 4096 ? blocks : 4096);
  const cudaStream_t s = static_cast<cudaStream_t>(stream);
  const uint32_t *t = static_cast<const uint32_t *>(trellis);
  __half *w = static_cast<__half *>(w_f16);
  const int tk = static_cast<int>(in / 16), tn = static_cast<int>(out / 16);
  switch (k2) {
  case 4: trellis_reconstruct_kernel<4><<<grid, warps_per_block * 32, 0, s>>>(t, tk, tn, w); break;
  case 5: trellis_reconstruct_kernel<5><<<grid, warps_per_block * 32, 0, s>>>(t, tk, tn, w); break;
  case 6: trellis_reconstruct_kernel<6><<<grid, warps_per_block * 32, 0, s>>>(t, tk, tn, w); break;
  default: trellis_reconstruct_kernel<8><<<grid, warps_per_block * 32, 0, s>>>(t, tk, tn, w); break;
  }
  return check_launch("ignis_moe_trellis_reconstruct");
}

extern "C" int32_t ignis_moe_prepare(const struct ignis_moe_geometry *geometry) {
  const MoeSet *set = moe_set("ignis_moe_prepare", geometry);
  if (set == nullptr) return -1;
  int device = 0;
  const cudaError_t err = cudaGetDevice(&device);
  if (err != cudaSuccess) return fail(std::string("ignis_moe_prepare: ") + cudaGetErrorString(err));
  if (device < 0 || device >= kMoeMaxDevices) return fail("ignis_moe_prepare: device id out of range");
  if (ignis_fp8_linear_prepare() != 0 || set->prepare(device) != 0) return -1;
  g_prepared[device].store(true);
  return 0;
}

extern "C" int32_t ignis_moe_decode_cluster_size(const struct ignis_moe_geometry *geometry) {
  const MoeSet *set = moe_set("ignis_moe_decode_cluster_size", geometry);
  int device = 0;
  if (set == nullptr || cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= kMoeMaxDevices) return 0;
  return set->cluster_size(device);
}

extern "C" int32_t ignis_moe_decode_staged_grid(const struct ignis_moe_geometry *geometry) {
  const MoeSet *set = moe_set("ignis_moe_decode_staged_grid", geometry);
  int device = 0;
  if (set == nullptr || cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= kMoeMaxDevices) return 0;
  return set->staged_grid(device);
}

extern "C" uint64_t ignis_moe_workspace_bytes(const struct ignis_moe_geometry *geometry, uint32_t decode_tokens,
                                              uint32_t prefill_tokens) {
  const MoeSet *set = moe_set("ignis_moe_workspace_bytes", geometry);
  return set != nullptr ? set->workspace_bytes(decode_tokens, prefill_tokens) : 0;
}

extern "C" int32_t ignis_moe_plan_bytes(const struct ignis_moe_geometry *geometry, uint32_t decode_tokens,
                                        uint32_t prefill_tokens, struct ignis_moe_plan *plan) {
  if (plan == nullptr) return fail("ignis_moe_plan_bytes: plan is NULL");
  const MoeSet *set = moe_set("ignis_moe_plan_bytes", geometry);
  if (set == nullptr) return -1;
  if (decode_tokens == 0 || decode_tokens > IGNIS_MOE_DECODE_MAX_TOKENS || prefill_tokens == 0) {
    return fail("ignis_moe_plan_bytes: decode_tokens must be 1.." + std::to_string(IGNIS_MOE_DECODE_MAX_TOKENS) +
                " and prefill_tokens at least 1");
  }
  const auto align256 = [](uint64_t v) { return (v + 255) / 256 * 256; };
  const uint64_t t = decode_tokens > prefill_tokens ? decode_tokens : prefill_tokens;
  plan->workspace = align256(set->workspace_bytes(decode_tokens, prefill_tokens));
  plan->acc = align256(t * geometry->hidden * 8);
  plan->router = align256(t * geometry->top_k * 4) + align256(t * geometry->top_k * 4) + align256(t * geometry->experts * 4);
  plan->shared = align256(t * geometry->intermediate * 2) + align256(t * geometry->hidden * 4);
  plan->total = plan->workspace + plan->acc + plan->router + plan->shared;
  return 0;
}

extern "C" int32_t ignis_moe_workspace_init(const struct ignis_moe_workspace *workspace, int64_t *acc, void *stream) {
  const MoeSet *set = workspace_set("ignis_moe_workspace_init", workspace);
  if (set == nullptr) return -1;
  if (acc == nullptr) return fail("ignis_moe_workspace_init: acc is NULL");
  if (ignis_moe_prepare(&workspace->geometry) != 0) return -1;
  const cudaStream_t s = static_cast<cudaStream_t>(stream);
  const uint64_t rows = workspace->decode_tokens > workspace->prefill_tokens ? workspace->decode_tokens : workspace->prefill_tokens;
  cudaError_t err =
      cudaMemsetAsync(workspace->base, 0, set->workspace_bytes(workspace->decode_tokens, workspace->prefill_tokens), s);
  if (err == cudaSuccess) err = cudaMemsetAsync(acc, 0, rows * workspace->geometry.hidden * sizeof(int64_t), s);
  if (err != cudaSuccess) return fail(std::string("ignis_moe_workspace_init: ") + cudaGetErrorString(err));
  return 0;
}

extern "C" int32_t ignis_moe_router_logits(const struct ignis_moe_geometry *geometry, const void *x, uint32_t tokens,
                                           const void *w_router, float *logits, void *stream) {
  const MoeSet *set = moe_set("ignis_moe_router_logits", geometry);
  return set != nullptr ? set->router_logits("ignis_moe_router_logits", x, tokens, w_router, logits, false, stream) : -1;
}

extern "C" int32_t ignis_moe_router(const struct ignis_moe_geometry *geometry, const void *x, uint32_t tokens,
                                    const void *w_router, int32_t *ids, float *weights, float *logits, void *stream) {
  const MoeSet *set = moe_set("ignis_moe_router", geometry);
  return set != nullptr ? set->router("ignis_moe_router", x, tokens, w_router, ids, weights, logits, false, stream) : -1;
}

extern "C" int32_t ignis_moe_router_logits_prefill(const struct ignis_moe_geometry *geometry, const void *x,
                                                   uint32_t tokens, const void *w_router, float *logits, void *stream) {
  const char *op = "ignis_moe_router_logits_prefill";
  const MoeSet *set = moe_set(op, geometry);
  return set != nullptr ? set->router_logits(op, x, tokens, w_router, logits, true, stream) : -1;
}

extern "C" int32_t ignis_moe_router_prefill(const struct ignis_moe_geometry *geometry, const void *x, uint32_t tokens,
                                            const void *w_router, int32_t *ids, float *weights, float *logits,
                                            void *stream) {
  const char *op = "ignis_moe_router_prefill";
  const MoeSet *set = moe_set(op, geometry);
  return set != nullptr ? set->router(op, x, tokens, w_router, ids, weights, logits, true, stream) : -1;
}

extern "C" int32_t ignis_moe_experts_decode(const void *x, uint32_t tokens, const int32_t *ids, const float *weights,
                                            const struct ignis_moe_slot *slots,
                                            const struct ignis_moe_workspace *workspace, int64_t *acc, void *stream) {
  const char *op = "ignis_moe_experts_decode";
  const MoeSet *set = workspace_set(op, workspace);
  return set != nullptr ? set->experts_decode(op, x, tokens, ids, weights, slots, workspace, acc, nullptr, stream) : -1;
}

extern "C" int32_t ignis_moe_experts_decode_trace(const void *x, uint32_t tokens, const int32_t *ids, const float *weights,
                                                  const struct ignis_moe_slot *slots,
                                                  const struct ignis_moe_workspace *workspace, int64_t *acc,
                                                  unsigned long long *trace, void *stream) {
  const char *op = "ignis_moe_experts_decode_trace";
  if (trace == nullptr) return fail(std::string(op) + ": trace is NULL");
  const MoeSet *set = workspace_set(op, workspace);
  return set != nullptr ? set->experts_decode(op, x, tokens, ids, weights, slots, workspace, acc, trace, stream) : -1;
}

extern "C" int32_t ignis_moe_experts_prefill(const void *x, uint32_t tokens, const int32_t *ids, const float *weights,
                                             const struct ignis_moe_slot *slots,
                                             const struct ignis_moe_workspace *workspace, int64_t *acc, void *stream) {
  const char *op = "ignis_moe_experts_prefill";
  const MoeSet *set = workspace_set(op, workspace);
  return set != nullptr ? set->experts_prefill(op, x, tokens, ids, weights, slots, workspace, acc, false, stream) : -1;
}

extern "C" int32_t ignis_moe_experts_prefill_columns(const void *x, uint32_t tokens, const int32_t *ids,
                                                     const float *weights, const struct ignis_moe_slot *slots,
                                                     const struct ignis_moe_workspace *workspace, int64_t *acc,
                                                     void *stream) {
  const char *op = "ignis_moe_experts_prefill_columns";
  const MoeSet *set = workspace_set(op, workspace);
  return set != nullptr ? set->experts_prefill(op, x, tokens, ids, weights, slots, workspace, acc, true, stream) : -1;
}

extern "C" int32_t ignis_moe_stream_sync(void *stream) {
  const cudaError_t err = cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
  if (err != cudaSuccess) return fail(std::string("ignis_moe_stream_sync: ") + cudaGetErrorString(err));
  return 0;
}

extern "C" const char *ignis_moe_last_error(void) { return last_error_cstr(); }
