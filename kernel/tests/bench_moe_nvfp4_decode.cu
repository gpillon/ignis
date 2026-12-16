// Qwen4-35B-A3B's routed experts on the decode route: the NVFP4 A16 kernel
// (ignis_moe_nvfp4_experts_decode_mma) against the trellis kernel the 0.11.3 file is served with
// (ignis_moe_experts_decode, IGNIS_MOE_DECODE_SELECTED), one layer's real records of each file and
// real routing -- OURS (GitHub #849, spec #842). A tool and NOT a CTest: timing wants the card to
// itself.
//
//   kernel/build/tests/ignis_kernel_moe_nvfp4_decode_bench.exe [--trellis <pool>] --nvfp4 <pool>
//       --traces <dir> [--calls N] [--tokens 1,2,4,8] [--bits] [--stage] [--kind consecutive|spread]
//
// The pools are crates/artifact/examples/dump_expert_pool.rs's files of the same layer, one from
// each file; the traces directory holds the converter's routing traces (<domain>/experts.i16 and
// weights.f16, [tokens][layers][top_k], each domain in chunks of 2048 positions of one text). A call
// of w rows takes the layer's routing at
//
//   consecutive  w consecutive positions of one text, as a verify round's rows are;
//   spread       w positions of w different texts, as w requests' decode rows are.
//
// Each call is timed alone with CUDA events in a CUDA graph (no launch cost): cold, after a read of
// 256 MB that evicts the L2, as a decode reaches a layer after 39 others; and warm, right after the
// same call, its records as far as they fit in the L2. Per width and kind: the median and mean of
// the calls, the distinct experts and the bytes they read, the NVFP4 kernel's time over the
// trellis kernel's, and that difference over the 40 layers of a written token. The first call of
// each width is also checked against an fp64 reference from the NVFP4 records (the kernel's
// reading of the real file) and printed beside its distance from the trellis kernel's output (the
// two quantizations of the same weights). Without --trellis its columns are 0.
//
// --bits prints a digest of every call's accumulator a cell instead, for two builds to compare.
// --stage (GitHub #981) times the MoE sublayer the way program.cu's forward lays it out, cold, between
// two events: a stand-in for the mix writes x, the shared expert runs on the side branch, the router,
// the experts and the combine on the stream. The routing is the traces': x's first columns are the
// logits and the router's matrix is the identity there. Besides the served order it times the shared
// expert queued after the router (forked before it), forked after the router, and left out, and prints
// a digest of the combines' outputs, the same in the orders that run it. --mix puts the real mix
// (fn_hc_mix) in the stand-in's place and the next sublayer's mix, with the combine and the inject
// pending, in the combine's: x is then the mix's, so the experts read the traces' ids and weights and
// the router's go unread, and the digest is of the next mix's x.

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

// `calls` calls of `width` rows at `layer`: ids and weights, call-major.
void make_calls(const std::vector<Trace> &traces, int layer, int width, bool spread, int calls, std::vector<int32_t> &ids,
                std::vector<float> &weights) {
  ids.clear();
  weights.clear();
  for (int c = 0; c < calls; ++c) {
    for (int r = 0; r < width; ++r) {
      const int d = spread ? (c + r) % static_cast<int>(traces.size()) : c % static_cast<int>(traces.size());
      const Trace &t = traces[d];
      const int chunks = t.tokens / kChunk;
      const uint32_t h = hash_u32(spread ? 7100 + r : 7000, static_cast<uint64_t>(c));
      const int chunk = static_cast<int>(h % chunks);
      const int base = static_cast<int>((h >> 8) % (kChunk - 8));
      const int pos = chunk * kChunk + base + (spread ? 0 : r);
      for (int k = 0; k < kTop; ++k) {
        const std::size_t i = (static_cast<std::size_t>(pos) * kLayers + layer) * kTop + k;
        ids.push_back(t.ids[i]);
        weights.push_back(f16_to_f32(t.weights[i]));
      }
    }
  }
}

// The fp64 output of one row through the NVFP4 records of `pool.host`, read as moe_nvfp4_host.h
// lays a record out.
std::vector<double> nvfp4_project(const std::vector<uint8_t> &rec, int rows, int cols, const std::vector<double> &x) {
  const nvfp4::Shape s{rows, cols};
  const float s_w = nvfp4::weight_scale(rec.data(), s);
  std::vector<double> y(rows);
  for (int r = 0; r < rows; ++r) {
    double sum = 0.0;
    for (int g = 0; g < cols / 16; ++g) {
      const double scale = nvfp4::e4m3_values()[rec[s.scales() + s.scale_byte(r, g)]];
      double part = 0.0;
      for (int k = 16 * g; k < 16 * g + 16; ++k) {
        const uint8_t byte = rec[(static_cast<std::size_t>(r) * cols + k) / 2];
        part += static_cast<double>(nvfp4::e2m1_values()[k % 2 == 0 ? byte & 15 : byte >> 4]) * x[k];
      }
      sum += part * scale;
    }
    y[r] = sum * s_w;
  }
  return y;
}

std::vector<double> nvfp4_row_f64(const Pool &pool, const int32_t *ids, const float *weights, const std::vector<double> &x) {
  std::vector<double> out(kH, 0.0);
  for (int k = 0; k < kTop; ++k) {
    const std::vector<double> gu = nvfp4_project(pool.host[2 * ids[k]], 2 * kI, kH, x);
    std::vector<double> h(kI);
    for (int j = 0; j < kI; ++j) h[j] = bf16_to_f32(f32_to_bf16(static_cast<float>(silu(gu[j]) * gu[kI + j])));
    const std::vector<double> dn = nvfp4_project(pool.host[2 * ids[k] + 1], kH, kI, h);
    for (int j = 0; j < kH; ++j) out[j] += weights[k] * dn[j];
  }
  return out;
}

struct Timing {
  double median = 0.0, mean = 0.0;
};

}  // namespace

int main(int argc, char **argv) {
  std::string trellis_path, nvfp4_path, traces_dir;
  int calls = 96;
  bool bits = false, stage = false, mix = false;
  std::vector<bool> kinds = {false, true};
  std::vector<int> widths = {1, 2, 4, 8};
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--trellis" && i + 1 < argc) trellis_path = argv[++i];
    else if (a == "--nvfp4" && i + 1 < argc) nvfp4_path = argv[++i];
    else if (a == "--traces" && i + 1 < argc) traces_dir = argv[++i];
    else if (a == "--calls" && i + 1 < argc) calls = std::atoi(argv[++i]);
    else if (a == "--bits") bits = true;
    else if (a == "--stage") stage = true;
    else if (a == "--mix") stage = mix = true;
    else if (a == "--kind" && i + 1 < argc) kinds = {std::string(argv[++i]) == "spread"};
    else if (a == "--tokens" && i + 1 < argc) {
      widths.clear();
      for (const char *p = argv[++i]; *p != '\0';) {
        char *end = nullptr;
        const long t = std::strtol(p, &end, 10);
        if (end == p || t < 1 || t > IGNIS_MOE_DECODE_MAX_TOKENS) {
          std::fprintf(stderr, "FATAL: --tokens takes widths 1..%d separated by commas\n", IGNIS_MOE_DECODE_MAX_TOKENS);
          return 2;
        }
        widths.push_back(static_cast<int>(t));
        p = *end == ',' ? end + 1 : end;
      }
    } else {
      std::fprintf(stderr, "usage: %s [--trellis <pool>] --nvfp4 <pool> --traces <dir> [--calls N] [--tokens 1,2,4,8] [--bits] [--stage] [--mix] "
                   "[--kind consecutive|spread]\n", argv[0]);
      return 2;
    }
  }
  if (nvfp4_path.empty() || traces_dir.empty() || calls < 8) {
    std::fprintf(stderr, "FATAL: --nvfp4 and --traces are required (and --calls >= 8)\n");
    return 2;
  }
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  int devices = 0;
  MOE_CUDA(cudaGetDeviceCount(&devices));
  cudaDeviceProp prop{};
  MOE_CUDA(cudaGetDeviceProperties(&prop, 0));
  const bool with_trellis = !trellis_path.empty();
  const Pool trellis = with_trellis ? load_pool(trellis_path, false) : Pool{};
  const Pool nvfp4 = load_pool(nvfp4_path, true);
  if (with_trellis && trellis.layer != nvfp4.layer) {
    std::fprintf(stderr, "FATAL: the pools are layers %d and %d\n", trellis.layer, nvfp4.layer);
    return 2;
  }
  const int layer = nvfp4.layer;
  std::vector<Trace> traces;
  for (const char *d : kDomains) traces.push_back(load_trace(traces_dir + "/" + d));
  std::printf("NVFP4 A16 against trellis (selected route), layer %d, L2 %d MB; %d calls a cell\n", layer,
              prop.l2CacheSize >> 20, calls);

  DeviceBytes d_trellis((trellis.slots.size() + 1) * sizeof(ignis_moe_slot)), d_nvfp4(nvfp4.slots.size() * sizeof(ignis_moe_slot));
  if (with_trellis) upload(d_trellis, trellis.slots);
  upload(d_nvfp4, nvfp4.slots);
  const int max_rows = IGNIS_MOE_DECODE_MAX_TOKENS;
  DeviceBytes workspace(ignis_moe_workspace_bytes(&kGeometry, max_rows, 64)), acc(static_cast<std::size_t>(64) * kH * 8);
  const ignis_moe_workspace ws{workspace.p, static_cast<uint32_t>(max_rows), 64, IGNIS_MOE_DECODE_SELECTED, kGeometry};
  MOE_RC(ignis_moe_workspace_init(&ws, acc.as<int64_t>(), nullptr));
  const std::vector<uint16_t> x = make_tokens(max_rows, 31, 2.0f);
  DeviceBytes dx(x.size() * 2);
  upload(dx, x);
  const std::size_t evict_bytes = std::size_t{256} << 20;
  DeviceBytes evict(evict_bytes), sink(16);
  MOE_CUDA(cudaMemset(evict.p, 1, evict_bytes));

  cudaStream_t stream;
  MOE_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  using Op = std::function<void(int, cudaStream_t)>;
  // Each call alone between two event nodes: cold after the eviction read, warm after itself.
  auto time_calls = [&](int n, bool cold, const Op &op, int launches = 1) {
    std::vector<cudaEvent_t> a(n), b(n);
    for (int c = 0; c < n; ++c) {
      MOE_CUDA(cudaEventCreate(&a[c]));
      MOE_CUDA(cudaEventCreate(&b[c]));
    }
    for (int c = 0; c < 4; ++c) op(c, stream);
    MOE_CUDA(cudaStreamSynchronize(stream));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    MOE_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int c = 0; c < n; ++c) {
      MOE_CUDA(cudaMemsetAsync(acc.p, 0, static_cast<std::size_t>(max_rows) * kH * 8, stream));
      if (cold) {
        l2_evict_kernel<<<2048, 256, 0, stream>>>(evict.as<uint4>(), evict_bytes / 16, sink.as<uint4>());
      } else {
        op(c, stream);
      }
      MOE_CUDA(cudaEventRecordWithFlags(a[c], stream, cudaEventRecordExternal));
      op(c, stream);
      MOE_CUDA(cudaEventRecordWithFlags(b[c], stream, cudaEventRecordExternal));
    }
    MOE_CUDA(cudaStreamEndCapture(stream, &graph));
    MOE_CUDA(cudaGraphInstantiate(&exec, graph, 0));
    MOE_CUDA(cudaGraphLaunch(exec, stream));  // warm-up
    std::vector<double> us;
    for (int l = 0; l < launches; ++l) {
      MOE_CUDA(cudaGraphLaunch(exec, stream));
      MOE_CUDA(cudaStreamSynchronize(stream));
      for (int c = 0; c < n; ++c) {
        float ms = 0.0f;
        MOE_CUDA(cudaEventElapsedTime(&ms, a[c], b[c]));
        us.push_back(1e3 * ms);
      }
    }
    for (int c = 0; c < n; ++c) {
      MOE_CUDA(cudaEventDestroy(a[c]));
      MOE_CUDA(cudaEventDestroy(b[c]));
    }
    n *= launches;
    MOE_CUDA(cudaGraphExecDestroy(exec));
    MOE_CUDA(cudaGraphDestroy(graph));
    Timing t;
    t.mean = std::accumulate(us.begin(), us.end(), 0.0) / n;
    std::sort(us.begin(), us.end());
    t.median = n % 2 ? us[n / 2] : 0.5 * (us[n / 2 - 1] + us[n / 2]);
    return t;
  };

  // The mean of a graph's `n` calls one after another, each after the eviction read, less the same graph
  // without the calls. An event node of its own around each call, as above, holds a graph that forks back
  // by tens of microseconds a call, so a chain is timed whole.
  auto time_chain = [&](int n, int launches, const Op &op) {
    double low[2], high[2];
    for (bool with : {true, false}) {
      cudaGraph_t graph;
      cudaGraphExec_t exec;
      cudaEvent_t a, b;
      MOE_CUDA(cudaEventCreate(&a));
      MOE_CUDA(cudaEventCreate(&b));
      MOE_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
      for (int c = 0; c < n; ++c) {
        l2_evict_kernel<<<2048, 256, 0, stream>>>(evict.as<uint4>(), evict_bytes / 16, sink.as<uint4>());
        if (with) op(c, stream);
      }
      MOE_CUDA(cudaStreamEndCapture(stream, &graph));
      MOE_CUDA(cudaGraphInstantiate(&exec, graph, 0));
      std::vector<double> all;
      for (int l = 0; l < launches + 1; ++l) {
        MOE_CUDA(cudaEventRecord(a, stream));
        MOE_CUDA(cudaGraphLaunch(exec, stream));
        MOE_CUDA(cudaEventRecord(b, stream));
        MOE_CUDA(cudaStreamSynchronize(stream));
        float ms = 0.0f;
        MOE_CUDA(cudaEventElapsedTime(&ms, a, b));
        if (l > 0) all.push_back(1e3 * ms / n);
      }
      std::sort(all.begin(), all.end());
      low[with ? 0 : 1] = all.front();
      high[with ? 0 : 1] = all.back();
      MOE_CUDA(cudaEventDestroy(a));
      MOE_CUDA(cudaEventDestroy(b));
      MOE_CUDA(cudaGraphExecDestroy(exec));
      MOE_CUDA(cudaGraphDestroy(graph));
    }
    // The least of each: other work on the card lengthens a chain, the eviction's too, whose median then
    // reads as a faster call. Both ranges are printed.
    std::printf(" [%.1f..%.1f less %.1f..%.1f]", low[0], high[0], low[1], high[1]);
    return low[0] - low[1];
  };

  if (stage) {
    // The shared expert's three matrices, the router's identity, the combine's gate.
    const int shared_inter = kI;  // the shared expert is as wide as a routed one
    const Fp8Matrix gate = make_fp8(51, shared_inter, kH, 1e-3f), up = make_fp8(53, shared_inter, kH, 1e-3f),
                    down = make_fp8(55, kH, shared_inter, 1e-3f);
    DeviceBytes dgate(gate.payload.size()), dup(up.payload.size()), ddown(down.payload.size());
    upload(dgate, gate.payload);
    upload(dup, up.payload);
    upload(ddown, down.payload);
    std::vector<uint16_t> router(static_cast<std::size_t>(kE) * kH, 0), w_gate(kH);
    for (int e = 0; e < kE; ++e) router[static_cast<std::size_t>(e) * kH + e] = f32_to_bf16(1.0f);
    for (int k = 0; k < kH; ++k) w_gate[k] = f32_to_bf16(hash_uniform(57, k, 0.01f));
    DeviceBytes drouter(router.size() * 2), dw_gate(w_gate.size() * 2);
    upload(drouter, router);
    upload(dw_gate, w_gate);
    DeviceBytes live_x(static_cast<std::size_t>(max_rows) * kH * 2), logits(static_cast<std::size_t>(max_rows) * kE * 4),
        live_ids(static_cast<std::size_t>(max_rows) * kTop * 4), live_w(static_cast<std::size_t>(max_rows) * kTop * 4),
        shared_h(static_cast<std::size_t>(max_rows) * shared_inter * 2), shared(static_cast<std::size_t>(max_rows) * kH * 4);
    ignis::flash_next::SideBranch side;
    std::string error;
    if (!side.create(&error)) {
      std::fprintf(stderr, "FATAL: %s\n", error.c_str());
      return 1;
    }
    enum Order { kServed, kAfterRouter, kJoinedBefore, kForkAfterRouter, kNoShared };
    const char *const names[] = {"served", "after the router", "and joined before the experts", "forked after the router", "no shared expert"};
    std::printf("  the MoE sublayer%s, cold, us a call\n", mix ? " after the real mix" : "");
    namespace fn = ignis::flash_next;
    fn::Geometry g;
    g.streams = 4;
    g.hidden = kH;
    g.hc_rank = kH / 8;
    g.rms_norm_eps = 1e-6F;
    fn::HcWeights hcs[2];  // this sublayer's mix and the next one's
    Proj mix_down[2], mix_up[2];
    std::unique_ptr<DeviceBytes> hc_norm[2], block_inject[2], residual;
    DeviceBytes inj(static_cast<std::size_t>(max_rows) * g.streams * 4), next_inj(static_cast<std::size_t>(max_rows) * g.streams * 4),
        y(static_cast<std::size_t>(max_rows) * kH * 2), live_residual(static_cast<std::size_t>(max_rows) * g.streams * kH * 2);
    ninfer::DeviceArena scratch(fn::fn_hc_mix_scratch_bytes(g, max_rows) + (1u << 20));
    if (mix) {
      fn::fn_hc_prepare(false);
      const int wide = g.streams * kH;
      for (int i = 0; i < 2; ++i) {
        const uint32_t seed = 61 + 10 * static_cast<uint32_t>(i);
        make_proj(mix_down[i], seed, g.hc_rank, wide, 1.0, 1.0);
        make_proj(mix_up[i], seed + 2, wide, g.hc_rank, 1.0, 1.0);
        hc_norm[i] = device_copy(bf16_vector(seed + 4, wide, -0.2, 0.2));
        block_inject[i] = device_copy(bf16_vector(seed + 5, static_cast<std::size_t>(g.streams) * wide, -0.02, 0.02));
        hcs[i].hc_norm = hc_norm[i]->p;
        hcs[i].mix_down = linear(mix_down[i]);
        hcs[i].mix_up = linear(mix_up[i]);
        hcs[i].block_inject = block_inject[i]->p;
      }
      residual = device_copy(bf16_vector(67, static_cast<std::size_t>(max_rows) * wide, -2.0, 2.0));
    }
    for (bool spread : kinds) {
      for (int width : widths) {
        std::vector<int32_t> ids;
        std::vector<float> w;
        make_calls(traces, layer, width, spread, calls, ids, w);
        std::vector<uint16_t> xs(static_cast<std::size_t>(calls) * width * kH);
        for (std::size_t i = 0; i < xs.size(); ++i) xs[i] = f32_to_bf16(hash_uniform(59, i, 2.0f));
        for (std::size_t i = 0; i < ids.size(); ++i) {
          xs[i / kTop * kH + ids[i]] = f32_to_bf16(8.0f - 0.5f * static_cast<float>(i % kTop));
        }
        DeviceBytes dxs(xs.size() * 2), out(xs.size() * 2);
        upload(dxs, xs);
        DeviceBytes dids(ids.size() * 4), dw(w.size() * 4);
        upload(dids, ids);
        upload(dw, w);
        std::printf("  %-11s %d rows |", spread ? "spread" : "consecutive", width);
        std::string digests;
        const auto op_of = [&](Order order) {
          return Op([&, order](int c, cudaStream_t st) {
            const std::size_t at = static_cast<std::size_t>(c) * width * kH;
            if (mix) {
              if (fn::fn_hc_mix(g, hcs[0], live_residual.p, width, live_x.p, inj.as<float>(), scratch, st) != 0) std::exit(1);
            } else {
              write_x_kernel<<<128, 128, 0, st>>>(dxs.as<uint4>() + at / 8, live_x.as<uint4>(), width * kH / 8);
            }
            const auto route = [&] {
              MOE_RC(ignis_moe_router(&kGeometry, live_x.p, width, drouter.p, live_ids.as<int32_t>(), live_w.as<float>(),
                                      logits.as<float>(), st));
            };
            const auto run_shared = [&] {
              MOE_RC(ignis_moe_shared_expert(&kGeometry, dgate.p, dup.p, ddown.p, live_x.p, width, shared_h.p,
                                             shared.as<float>(), side.stream));
              MOE_CUDA(cudaEventRecord(side.join, side.stream));
            };
            if (order == kForkAfterRouter) route();
            if (order != kNoShared) {
              MOE_CUDA(cudaEventRecord(side.fork, st));
              MOE_CUDA(cudaStreamWaitEvent(side.stream, side.fork, 0));
            }
            if (order == kServed || order == kForkAfterRouter) run_shared();
            if (order != kForkAfterRouter) route();
            if (order == kAfterRouter || order == kJoinedBefore) run_shared();
            if (order == kJoinedBefore) MOE_CUDA(cudaStreamWaitEvent(st, side.join, 0));
            MOE_RC(ignis_moe_nvfp4_experts_decode_mma(live_x.p, width, mix ? dids.as<int32_t>() + at / kH * kTop : live_ids.as<int32_t>(),
                                                      mix ? dw.as<float>() + at / kH * kTop : live_w.as<float>(),
                                                      d_nvfp4.as<ignis_moe_slot>(), &ws, acc.as<int64_t>(), st));
            if (order != kNoShared && order != kJoinedBefore) MOE_CUDA(cudaStreamWaitEvent(st, side.join, 0));
            if (mix) {
              // The next sublayer's mix, this one's combine and inject pending, as the forward leaves them.
              fn::PendingInject pending;
              pending.y = y.p;
              pending.inj = inj.as<float>();
              pending.acc = acc.as<int64_t>();
              pending.shared = shared.as<float>();
              pending.x = live_x.p;
              pending.w_gate = dw_gate.p;
              if (fn::fn_hc_mix_after(g, hcs[1], pending, live_residual.p, width, out.as<uint16_t>() + at, next_inj.as<float>(),
                                      scratch, st) != 0) {
                std::exit(1);
              }
            } else {
              MOE_RC(ignis_moe_combine(kH, acc.as<int64_t>(), shared.as<float>(), live_x.p, dw_gate.p, width,
                                       out.as<uint16_t>() + at, st));
            }
          });
        };
        for (Order order : {kServed, kAfterRouter, kJoinedBefore, kForkAfterRouter, kNoShared}) {

          // Cleared first, or an order that wrote nothing would show the digest of the one before it.
          MOE_CUDA(cudaMemset(out.p, 0, xs.size() * 2));
          if (mix) MOE_CUDA(cudaMemcpy(live_residual.p, residual->p, live_residual.bytes, cudaMemcpyDeviceToDevice));
          MOE_CUDA(cudaDeviceSynchronize());  // the calls run on a stream that does not wait for these
          const double us = time_chain(calls, 7, op_of(order));
          const std::vector<uint16_t> got = download<uint16_t>(out.p, xs.size());
          char digest[32];
          std::snprintf(digest, sizeof digest, " %016llx", static_cast<unsigned long long>(digest_of(got.data(), got.size() * 2)));
          if (order != kNoShared) digests += digest;
          std::printf(" %s %.2f |", names[order], us);
        }
        std::printf("%s\n", digests.c_str());
      }
    }
    side.destroy();
    return 0;
  }

  for (bool spread : kinds) {
    std::printf("\n  %s rows\n", spread ? "spread (one text each: w requests)" : "consecutive (one text: a verify round)");
    std::printf("  rows  experts   MB nvfp4/trellis | cold us: trellis  nvfp4  ratio  x40 ms | warm us: trellis  nvfp4 | nvfp4 GB/s cold"
                " | first call: nvfp4 vs fp64, vs trellis\n");
    for (int width : widths) {
      std::vector<int32_t> ids;
      std::vector<float> w;
      make_calls(traces, layer, width, spread, calls, ids, w);
      DeviceBytes dids(ids.size() * 4), dw(w.size() * 4);
      upload(dids, ids);
      upload(dw, w);
      double distinct = 0.0, mb_nvfp4 = 0.0, mb_trellis = 0.0;
      for (int c = 0; c < calls; ++c) {
        std::vector<int32_t> u(ids.begin() + static_cast<std::ptrdiff_t>(c) * width * kTop,
                               ids.begin() + static_cast<std::ptrdiff_t>(c + 1) * width * kTop);
        std::sort(u.begin(), u.end());
        u.erase(std::unique(u.begin(), u.end()), u.end());
        distinct += u.size();
        for (int32_t e : u) {
          mb_nvfp4 += nvfp4.data_bytes[e] / 1e6;
          if (with_trellis) mb_trellis += trellis.data_bytes[e] / 1e6;
        }
      }
      distinct /= calls;
      mb_nvfp4 /= calls;
      mb_trellis /= calls;
      const Op run_trellis = [&](int c, cudaStream_t st) {
        MOE_RC(ignis_moe_experts_decode(dx.p, width, dids.as<int32_t>() + static_cast<std::size_t>(c) * width * kTop,
                                        dw.as<float>() + static_cast<std::size_t>(c) * width * kTop,
                                        d_trellis.as<ignis_moe_slot>(), &ws, acc.as<int64_t>(), st));
      };
      const Op run_nvfp4 = [&](int c, cudaStream_t st) {
        MOE_RC(ignis_moe_nvfp4_experts_decode_mma(dx.p, width, dids.as<int32_t>() + static_cast<std::size_t>(c) * width * kTop,
                                                  dw.as<float>() + static_cast<std::size_t>(c) * width * kTop,
                                                  d_nvfp4.as<ignis_moe_slot>(), &ws, acc.as<int64_t>(), st));
      };
      if (bits) {
        uint64_t digest = digest_of(nullptr, 0);
        for (int c = 0; c < calls; ++c) {
          MOE_CUDA(cudaMemset(acc.p, 0, static_cast<std::size_t>(max_rows) * kH * 8));
          run_nvfp4(c, nullptr);
          MOE_CUDA(cudaDeviceSynchronize());
          const std::vector<int64_t> got = download<int64_t>(acc.p, static_cast<std::size_t>(width) * kH);
          digest = digest_of(got.data(), got.size() * 8, digest);
        }
        std::printf("BITS spread %d width %d %016llx\n", spread, width, static_cast<unsigned long long>(digest));
        continue;
      }
      // The first call's rows, once each, against the fp64 of the NVFP4 records and the trellis output.
      auto first_call = [&](const Op &op) {
        MOE_CUDA(cudaMemset(acc.p, 0, static_cast<std::size_t>(max_rows) * kH * 8));
        op(0, nullptr);
        MOE_CUDA(cudaDeviceSynchronize());
        return download<int64_t>(acc.p, static_cast<std::size_t>(width) * kH);
      };
      const std::vector<int64_t> got_nvfp4 = first_call(run_nvfp4), got_trellis = first_call(with_trellis ? run_trellis : run_nvfp4);
      double worst_ref = 0.0, worst_trellis = 0.0;
      for (int t = 0; t < width; ++t) {
        const std::vector<double> ref = nvfp4_row_f64(nvfp4, &ids[static_cast<std::size_t>(t) * kTop],
                                                      &w[static_cast<std::size_t>(t) * kTop], token_f64(x, t));
        double l2 = 0.0, mx = 0.0;
        rel_errors(fixed_to_f64(got_nvfp4, t), ref, &l2, &mx);
        worst_ref = std::max(worst_ref, l2);
        rel_errors(fixed_to_f64(got_nvfp4, t), fixed_to_f64(got_trellis, t), &l2, &mx);
        worst_trellis = std::max(worst_trellis, l2);
      }
      const Timing tc = with_trellis ? time_calls(calls, true, run_trellis) : Timing{}, nc = time_calls(calls, true, run_nvfp4, 3);
      const Timing tw = with_trellis ? time_calls(calls, false, run_trellis) : Timing{}, nw = time_calls(calls, false, run_nvfp4);
      std::printf("  %4d  %7.1f  %5.1f / %5.1f | %16.1f %6.1f %6.2f %+7.3f | %16.1f %6.1f | %15.0f | %.1e, %.3f\n", width,
                  distinct, mb_nvfp4, mb_trellis, tc.median, nc.median, with_trellis ? nc.median / tc.median : 0.0,
                  kLayers * (nc.median - tc.median) / 1e3, tw.median, nw.median, mb_nvfp4 * 1e6 / (nc.median * 1e-6) / 1e9,
                  worst_ref, worst_trellis);
      std::printf("        (means: cold trellis %.1f, nvfp4 %.1f; warm trellis %.1f, nvfp4 %.1f)\n", tc.mean, nc.mean, tw.mean,
                  nw.mean);
    }
  }
  return 0;
}
