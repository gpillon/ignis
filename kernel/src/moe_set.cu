// ignis kernel leaf: the table of one compiled set of MoE ops and its preparation -- OURS
// (kernel/include/ignis_moe.h; moe_set.cuh says which sources a set is).

#include "moe_workspace.cuh"
#include "process_environment.h"

#include <cuda_runtime.h>

#include <atomic>
#include <stdexcept>

namespace ignis_moe::IGNIS_MOE_SET {

// The ops the table names (their sources' own).
int32_t router_logits(const char *op, const void *x, uint32_t tokens, const void *w_router, float *logits, bool prompt,
                      void *stream);
int32_t router(const char *op, const void *x, uint32_t tokens, const void *w_router, int32_t *ids, float *weights,
               float *logits, bool prompt, void *stream);
int32_t experts_decode(const char *op, const void *x, uint32_t tokens, const int32_t *ids, const float *weights,
                       const ignis_moe_slot *slots, const ignis_moe_workspace *workspace, int64_t *acc,
                       unsigned long long *trace, void *stream);
int32_t experts_prefill(const char *op, const void *x, uint32_t tokens, const int32_t *ids, const float *weights,
                        const ignis_moe_slot *slots, const ignis_moe_workspace *workspace, int64_t *acc, bool columns,
                        void *stream);

namespace {

std::atomic<int> g_decode_grid[kMoeMaxDevices];  // 0 until the device is prepared for this set
std::atomic<int> g_staged_grid[kMoeMaxDevices];
std::atomic<int> g_cluster_size[kMoeMaxDevices];  // 0: the device runs no decode cluster
std::atomic<int> g_nvfp4_grid[kMoeMaxDevices];    // 0: the device runs no NVFP4 decode kernel
std::atomic<int> g_nvfp4_verify_grid[kMoeMaxDevices];  // 0: nor the verify one
std::atomic<int> g_verify_grid[kMoeMaxDevices];  // Qwen4-35B-A3B's set alone

int32_t prepare(int device) {
  int grid = 0, staged_grid = 0;
  if (prepare_router() != 0 || prepare_router_mma(device) != 0 || prepare_prefill() != 0 || prepare_prefill_w8a8() != 0 ||
      prepare_decode(&grid) != 0) {
    return -1;
  }
  // GitHub #862: IGNIS_SM120A_ROUTES=0 prepares neither the staged kernel nor the decode clusters
  // below, as a card without their image; the NVFP4 decode kernel after them stays prepared.
  bool routes = true;
  try {
    routes = ignis::sm120a_routes();
  } catch (const std::invalid_argument &e) {
    return fail(e.what());
  }
  // A device the staged kernel does not fit (its shared memory), or that has no image of it (it
  // compiles for the sm_120a set alone, GitHub #456), runs the register kernel on the tickets
  // route at every width: its grid is 0 there, and the prepare records no error for it.
  if (routes) prepare_decode_staged(&staged_grid);
  int cluster_size = 0;
  if (routes) prepare_decode_clusters(&cluster_size);
#if defined(IGNIS_MOE_SET_QWEN4_35B_A3B)
  // Likewise the NVFP4 decode kernel, which only the sm_120a set holds: elsewhere its entry refuses. The switch
  // above leaves it prepared, since an NVFP4 file's decode has no other route.
  int nvfp4_grid = 0;
  prepare_nvfp4_decode(&nvfp4_grid);
  g_nvfp4_grid[device].store(nvfp4_grid);
  int nvfp4_verify_grid = 0;
  prepare_nvfp4_verify(&nvfp4_verify_grid);
  g_nvfp4_verify_grid[device].store(nvfp4_verify_grid);
  int verify_grid = 0;
  if (prepare_verify(&verify_grid) != 0) return -1;
  g_verify_grid[device].store(verify_grid);
#endif
  g_cluster_size[device].store(cluster_size);
  g_staged_grid[device].store(staged_grid);
  g_decode_grid[device].store(grid);
  return 0;
}

int32_t cluster_size(int device) { return g_cluster_size[device].load(); }

int32_t staged_grid(int device) { return g_staged_grid[device].load(); }

uint64_t workspace_bytes(uint32_t decode_tokens, uint32_t prefill_tokens) {
  return workspace_layout(decode_tokens, prefill_tokens).total;
}

}  // namespace

int32_t require_prepared(const char *op, DecodeLaunch *decode) {
  int device = 0;
  const cudaError_t err = cudaGetDevice(&device);
  if (err != cudaSuccess) return fail(std::string(op) + ": " + cudaGetErrorString(err));
  const bool known = device >= 0 && device < kMoeMaxDevices;
  const int grid = known ? g_decode_grid[device].load() : 0;
  if (grid == 0) {
    return fail(std::string(op) + ": device " + std::to_string(device) + " is not prepared for " IGNIS_MOE_SET_NAME
                "; call ignis_moe_prepare (or ignis_moe_workspace_init) at load");
  }
  if (decode != nullptr) {
    decode->grid = grid;
    decode->staged_grid = g_staged_grid[device].load();
    decode->cluster_size = g_cluster_size[device].load();
    decode->nvfp4_grid = g_nvfp4_grid[device].load();
    decode->nvfp4_verify_grid = g_nvfp4_verify_grid[device].load();
    decode->verify_grid = g_verify_grid[device].load();
  }
  return 0;
}

extern const MoeSet kSet;
const MoeSet kSet = {kGeometry,       IGNIS_MOE_SET_NAME, prepare,        cluster_size,   staged_grid,
                     workspace_bytes, router_logits,      router,         experts_decode, experts_prefill};

}  // namespace ignis_moe::IGNIS_MOE_SET
