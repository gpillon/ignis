#include "ignis_moe.h"
#include "moe_experts_common.h"
#include "moe_fixture.h"
#include "flash_next_s2_test_common.h"
#include "fp8_test_common.h"
#include "moe_nvfp4_host.h"

#include "../src/flash_next/hc.h"
#include "../src/flash_next/side_branch.h"
#include "../src/pdl_launch.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

using namespace moe_test;
using s2_test::bf16_vector, s2_test::device_copy, s2_test::linear, s2_test::make_proj, s2_test::Proj;

namespace {

constexpr int kLayers = 40;
constexpr int kChunk = 2048;  // positions of one text in a trace domain
const char *const kDomains[] = {"chat", "code", "de", "en", "it", "ja", "long8192"};

__global__ void l2_evict_kernel(const uint4 *p, std::size_t n, uint4 *sink) {
  uint4 acc{0, 0, 0, 0};
  for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const uint4 v = p[i];
    acc.x ^= v.x;
    acc.y ^= v.y;
    acc.z ^= v.z;
    acc.w ^= v.w;
  }
  if ((acc.x & acc.y & acc.z & acc.w) == 0xFFFFFFFFu) sink[0] = acc;
}

// The stage's stand-in for the mix: a call's x, written on the device just before the router reads it.
__global__ void write_x_kernel(const uint4 *src, uint4 *dst, int n) {
  ignis::pdl::launch_dependents();
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = src[i];
}

uint64_t digest_of(const void *p, std::size_t bytes, uint64_t digest = 1469598103934665603ull) {
  for (std::size_t i = 0; i < bytes; ++i) digest = (digest ^ static_cast<const uint8_t *>(p)[i]) * 1099511628211ull;
  return digest;
}

struct Pool {
  int layer = -1;
  int experts = 0;
  std::unique_ptr<DeviceBytes> buffer;
  std::vector<ignis_moe_slot> slots;           // kE * 2
  std::vector<double> data_bytes;              // per expert, both records' data without padding
  std::vector<std::vector<uint8_t>> host;      // NVFP4 pools only: the records, gate/up then down
};

Pool load_pool(const std::string &path, bool nvfp4) {
  FILE *f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) {
    std::fprintf(stderr, "FATAL: cannot open %s\n", path.c_str());
    std::exit(EXIT_FAILURE);
  }
  auto read = [&](void *dst, std::size_t n) {
    if (std::fread(dst, 1, n, f) != n) {
      std::fprintf(stderr, "FATAL: %s is truncated\n", path.c_str());
      std::exit(EXIT_FAILURE);
    }
  };
  char magic[8];
  uint32_t layer = 0, n = 0;
  read(magic, 8);
  read(&layer, 4);
  read(&n, 4);
  if (std::memcmp(magic, "IGNMOEP1", 8) != 0 || n != static_cast<uint32_t>(kE)) {
    std::fprintf(stderr, "FATAL: %s is not a pool of %d experts\n", path.c_str(), kE);
    std::exit(EXIT_FAILURE);
  }
  Pool pool;
  pool.layer = static_cast<int>(layer);
  pool.experts = static_cast<int>(n);
  std::vector<uint32_t> tags(2 * n);
  std::vector<std::vector<uint8_t>> recs(2 * n);
  std::size_t total = 0;
  for (uint32_t e = 0; e < n; ++e) {
    uint32_t id = 0;
    read(&id, 4);
    if (id != e) {
      std::fprintf(stderr, "FATAL: %s lists expert %u at position %u\n", path.c_str(), id, e);
      std::exit(EXIT_FAILURE);
    }
    for (int p = 0; p < 2; ++p) {
      uint64_t bytes = 0;
      read(&tags[2 * e + p], 4);
      read(&bytes, 8);
      recs[2 * e + p].resize(bytes);
      read(recs[2 * e + p].data(), bytes);
      total += (bytes + 255) / 256 * 256;
      if ((tags[2 * e + p] == IGNIS_MOE_SLOT_NVFP4) != nvfp4) {
        std::fprintf(stderr, "FATAL: %s: expert %u holds a tag-%u record\n", path.c_str(), e, tags[2 * e + p]);
        std::exit(EXIT_FAILURE);
      }
    }
  }
  std::fclose(f);
  pool.buffer = std::make_unique<DeviceBytes>(total);
  pool.slots.assign(static_cast<std::size_t>(kE) * 2, ignis_moe_slot{nullptr, 0, 0});
  std::size_t at = 0;
  for (uint32_t e = 0; e < n; ++e) {
    double data = 0.0;
    for (int p = 0; p < 2; ++p) {
      const std::vector<uint8_t> &r = recs[2 * e + p];
      MOE_CUDA(cudaMemcpy(static_cast<char *>(pool.buffer->p) + at, r.data(), r.size(), cudaMemcpyHostToDevice));
      pool.slots[e * 2 + p] = {static_cast<char *>(pool.buffer->p) + at, tags[2 * e + p], 0};
      at += (r.size() + 255) / 256 * 256;
      const double in = p == 0 ? kH : kI, out = p == 0 ? 2.0 * kI : kH;
      data += nvfp4 ? in * out / 2 + in * out / 16 + 8 : in * out / 16 * tags[2 * e + p] + 2 * (in + out);
    }
    pool.data_bytes.push_back(data);
  }
  if (nvfp4) pool.host = std::move(recs);
  return pool;
}

// One trace domain's routing: ids and weights [tokens][layers][top_k].
struct Trace {
  std::vector<int16_t> ids;
  std::vector<uint16_t> weights;  // fp16
  int tokens = 0;
};

Trace load_trace(const std::string &dir) {
  Trace t;
  auto slurp = [](const std::string &path, auto &v) {
    FILE *f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
      std::fprintf(stderr, "FATAL: cannot open %s\n", path.c_str());
      std::exit(EXIT_FAILURE);
    }
    std::fseek(f, 0, SEEK_END);
    const long bytes = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    v.resize(static_cast<std::size_t>(bytes) / sizeof(v[0]));
    if (std::fread(v.data(), 1, static_cast<std::size_t>(bytes), f) != static_cast<std::size_t>(bytes)) std::exit(EXIT_FAILURE);
    std::fclose(f);
  };
  slurp(dir + "/experts.i16", t.ids);
  slurp(dir + "/weights.f16", t.weights);
  t.tokens = static_cast<int>(t.ids.size() / (kLayers * kTop));
  if (t.ids.size() != t.weights.size() || t.tokens < kChunk) {
    std::fprintf(stderr, "FATAL: %s is not a routing trace of [tokens][%d][%d]\n", dir.c_str(), kLayers, kTop);
    std::exit(EXIT_FAILURE);
  }
  return t;
}

}  // namespace

extern "C" size_t ignis_moe_proto_wide_scratch(void);
extern "C" int32_t ignis_moe_proto_wide(const void *x, uint32_t tokens, const int32_t *ids, const float *weights,
                                        const struct ignis_moe_slot *slots, void *scratch, int64_t *acc, int32_t blocks,
                                        void *stream);

// PROTOTYPE, throwaway: today's launches of 8 rows against one wide launch, 1 to 64 rows.
//   <exe> <nvfp4 pool> <traces dir> [calls]
int main(int argc, char **argv) {
  if (argc < 3) return 2;
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const int calls = argc > 3 ? std::atoi(argv[3]) : 64;
  MOE_CUDA(cudaSetDevice(0));
  const Pool pool = load_pool(argv[1], true);
  std::vector<Trace> traces;
  for (const char *d : kDomains) traces.push_back(load_trace(std::string(argv[2]) + "/" + d));
  constexpr int kRows = 64;
  DeviceBytes slots(pool.slots.size() * sizeof(ignis_moe_slot));
  upload(slots, pool.slots);
  DeviceBytes workspace(ignis_moe_workspace_bytes(&kGeometry, 8, 64)), acc(static_cast<std::size_t>(kRows) * kH * 8);
  const ignis_moe_workspace ws{workspace.p, 8, 64, IGNIS_MOE_DECODE_SELECTED, kGeometry};
  MOE_RC(ignis_moe_workspace_init(&ws, acc.as<int64_t>(), nullptr));
  DeviceBytes scratch(ignis_moe_proto_wide_scratch());
  MOE_CUDA(cudaMemset(scratch.p, 0, scratch.bytes));
  const std::vector<uint16_t> x = make_tokens(kRows, 31, 2.0f);
  DeviceBytes dx(x.size() * 2);
  upload(dx, x);
  const std::size_t evict_bytes = std::size_t{256} << 20;
  DeviceBytes evict(evict_bytes), sink(16);
  MOE_CUDA(cudaMemset(evict.p, 1, evict_bytes));
  cudaStream_t stream;
  MOE_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  struct Shape { int lanes, k; };
  bool same = true;
  for (const Shape sh : {Shape{8, 1}, Shape{8, 2}, Shape{8, 4}, Shape{4, 8}, Shape{8, 8}}) {
    const int rows = sh.lanes * sh.k;
    std::vector<int32_t> ids;
    std::vector<float> w;
    double distinct = 0, mb = 0;
    for (int c = 0; c < calls; ++c) {
      std::vector<bool> seen(kE);
      for (int l = 0; l < sh.lanes; ++l) {
        const Trace &t = traces[(c + l) % traces.size()];
        const uint32_t h = hash_u32(9100 + l, static_cast<uint64_t>(c));
        const int base = static_cast<int>(h % (t.tokens / kChunk)) * kChunk + static_cast<int>((h >> 8) % (kChunk - 8));
        for (int r = 0; r < sh.k; ++r)
          for (int k = 0; k < kTop; ++k) {
            const std::size_t i = (static_cast<std::size_t>(base + r) * kLayers + pool.layer) * kTop + k;
            ids.push_back(t.ids[i]);
            w.push_back(f16_to_f32(t.weights[i]));
            if (!seen[t.ids[i]]) {
              seen[t.ids[i]] = true;
              distinct += 1.0 / calls;
              mb += pool.data_bytes[t.ids[i]] / 1e6 / calls;
            }
          }
      }
    }
    DeviceBytes dids(ids.size() * 4), dw(w.size() * 4);
    upload(dids, ids);
    upload(dw, w);
    using Op = std::function<void(int)>;
    const auto at = [&](int c) { return static_cast<std::size_t>(c) * rows * kTop; };
    const Op today = [&](int c) {
      for (int f = 0; f < rows; f += 8) {
        MOE_RC(ignis_moe_nvfp4_experts_decode_mma(dx.as<uint16_t>() + f * kH, std::min(8, rows - f), dids.as<int32_t>() + at(c) + f * kTop,
                                                  dw.as<float>() + at(c) + f * kTop, slots.as<ignis_moe_slot>(), &ws,
                                                  acc.as<int64_t>() + f * kH, stream));
      }
    };
    const auto wide = [&](int blocks) {
      return Op([&, blocks](int c) {
        MOE_RC(ignis_moe_proto_wide(dx.p, rows, dids.as<int32_t>() + at(c), dw.as<float>() + at(c), slots.as<ignis_moe_slot>(),
                                    scratch.p, acc.as<int64_t>(), blocks, stream));
      });
    };
    const auto bits = [&](const Op &op) {
      uint64_t d = 1469598103934665603ull;
      for (int c = 0; c < std::min(calls, 8); ++c) {
        MOE_CUDA(cudaMemsetAsync(acc.p, 0, acc.bytes, stream));
        op(c);
        MOE_CUDA(cudaStreamSynchronize(stream));
        const auto v = download<uint8_t>(acc.p, static_cast<std::size_t>(rows) * kH * 8);
        d = digest_of(v.data(), v.size(), d);
      }
      return d;
    };
    // The calls one after another in a graph, each after the eviction read (or none), less the graph without them.
    const auto chain = [&](const Op *op, bool cold) {
      cudaGraph_t graph;
      cudaGraphExec_t exec;
      cudaEvent_t a, b;
      MOE_CUDA(cudaEventCreate(&a));
      MOE_CUDA(cudaEventCreate(&b));
      MOE_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
      for (int c = 0; c < calls; ++c) {
        if (cold) l2_evict_kernel<<<2048, 256, 0, stream>>>(evict.as<uint4>(), evict_bytes / 16, sink.as<uint4>());
        if (op != nullptr) (*op)(cold ? c : c / 8);
      }
      MOE_CUDA(cudaStreamEndCapture(stream, &graph));
      MOE_CUDA(cudaGraphInstantiate(&exec, graph, 0));
      std::vector<double> us;
      for (int l = 0; l < 14; ++l) {
        MOE_CUDA(cudaEventRecord(a, stream));
        MOE_CUDA(cudaGraphLaunch(exec, stream));
        MOE_CUDA(cudaEventRecord(b, stream));
        MOE_CUDA(cudaStreamSynchronize(stream));
        float ms = 0.0f;
        MOE_CUDA(cudaEventElapsedTime(&ms, a, b));
        if (l > 1) us.push_back(1e3 * ms / calls);
      }
      MOE_CUDA(cudaGraphExecDestroy(exec));
      MOE_CUDA(cudaGraphDestroy(graph));
      std::sort(us.begin(), us.end());
      return us[us.size() / 2];
    };
    // Seven passes over the arms, each cold one less the eviction alone timed beside it: the median, and the range.
    const uint64_t want = bits(today);
    std::vector<Op> ops = {today};
    for (const int blocks : {1, 2, 4, 8}) {
      ops.push_back(wide(blocks));
      same = same && bits(ops.back()) == want;
    }
    (void)chain(&today, true);
    std::vector<std::vector<double>> cold(ops.size());
    for (int pass = 0; pass < 7; ++pass) {
      for (std::size_t o = 0; o < ops.size(); ++o) {
        const std::size_t at_op = pass % 2 ? ops.size() - 1 - o : o;
        const double before = chain(nullptr, true);
        const double t = chain(&ops[at_op], true);
        cold[at_op].push_back(t - 0.5 * (before + chain(nullptr, true)));
      }
    }
    std::printf("%d lanes x %d = %2d rows, %5.1f distinct, %5.1f MB, floor %5.1f us, bits %s |", sh.lanes, sh.k, rows, distinct, mb,
                mb / 1.792, same ? "same" : "DIFFER");
    const char *names[] = {"today", "wide/1", "wide/2", "wide/4", "wide/8"};
    for (std::size_t o = 0; o < ops.size(); ++o) {
      std::sort(cold[o].begin(), cold[o].end());
      std::printf(" %s %6.1f (%.1f-%.1f) |", names[o], cold[o][3], cold[o].front(), cold[o].back());
    }
    std::printf("\n");
  }
  return same ? 0 : 1;
}
