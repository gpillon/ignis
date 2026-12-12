// The dense FP8 row-scale matrices of one prefill chunk (GitHub #822): a tool, NOT a CTest. Each kind
// of matrix with one weight a layer, every layer's call of a kind captured in one graph and replayed,
// at one chunk width (2,048 tokens by default, the served chunk). Prints per kind the time of the
// chunk's own count of calls, the rate against the card's nominal BF16 tensor rate (209.5 TFLOPS,
// the rate of the instruction the routes run) and the FLOP. Every call goes through the leaf's entry
// points as a prefill call reaches them; the hyper-connection mixes run their two products a wave of
// at most 1,024 rows at a time, as the mix's prefill route does. Replays 0 runs each kind's call
// once, for a profiler. The route: `served`, the entry points as the program calls them (the tiled
// tensor-core form wherever the card holds it); `portable`, the portable form at every call
// (ignis_fp8_linear_portable, the SwiGLU's ignis_fp8_linear_swiglu_portable); `tile0`..`tile2`, the
// tiled form at that tile (ignis_fp8_linear_tiled), the SwiGLU as served; `shares` (GitHub #956), the
// tiled route's equal-share form at every call (ignis_fp8_linear_shares, the SwiGLU's
// ignis_fp8_linear_swiglu_shares).
// GitHub #956, round 3: `persistent`, the tiled route's persistent form at every BF16-out call and the
// products of one x in one launch (ignis_fp8_linear_persistent), the other calls as served; under
// `served` the program's route, IGNIS_FP8_LINEAR_PERSISTENT in the bench's environment deciding it.
// GitHub #956: under `served` and `shares` the products of one x the program runs in one launch,
// the GDN's qkv|z|a|b and the attention's q|k|v (ignis_fp8_linear_segments), print a line each
// beside their kinds' own; the total counts them once, by the program's launches under `served`. `w8a8` measures instead what the 27B's FP8 exception matrices run in
// prefill (kernel/src/fp8_exception.h): each call's activations quantized per token to E4M3, then the
// W8A8 GEMM on the block-scaled FP8 tensor cores (ignis_image_gemm.h), the SwiGLU's gate and up as
// two segments of one launch with no SwiGLU: a measurement of the card's FP8 rate at these shapes.
// `w8a8-sized` (GitHub #956) the same on the tile a prompt's dense products take (ignis_image_gemm_w8a8_sized's
// own pick, the persistent form where it runs), `w8a8-grid` on the pick without the persistent form.
// `int8` (GitHub #942) measures the INT8 by INT8 route of the dense prompt products
// (ignis_dense_prefill.h's row-scale matrices): each matrix's INT8 copy converted once before the
// timing, as a load does, then in every call the activations quantized per token to INT8 and the
// dense prefill's integer GEMM, BF16 out (fp32 for the shared expert, whose gate and up are one copy
// written through the split into two outputs, as served, with no SwiGLU). A kind whose outputs are
// not a multiple of 128 (the GDN's a and b) has no such copy and prints a line saying so. GitHub
// #942's lever: `int8` runs each call as served, ignis_dense_rowscale_linear with the split's
// workspace (its last wave split where the plan splits it); `int8-whole` the two ops before it,
// quantize then ignis_dense_rowscale_gemm, the GEMM never split: the same bits, the lever's
// before and after; `int8-split` the split wherever the stages alone favour it (its fixed cost
// taken as nothing), what calibrates that cost.
//   ignis_kernel_fp8_prefill_bench [qwen4-35b-a3b|flash-next] [tokens a chunk] [replays]
//                                  [served|portable|tile0|tile1|tile2|shares|persistent|w8a8|w8a8-sized|w8a8-grid|
//                                   int8|int8-whole|int8-split]
//                                  [alone|copies]
// The last word: `copies`, every call beside the expert residency's copy kernel (residency_copy.cuh), as a prompt
// read runs them on a card that does not hold every expert (GitHub #956); `alone` (the default), by itself.

#include "dense_prefill_internal.cuh"
#include "fp8_test_common.h"
#include "ignis_dense_prefill.h"
#include "ignis_fp8_linear.h"
#include "ignis_image_gemm.h"
#include "residency_copy.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace moe_test;

namespace {

constexpr double kBf16Peak = 209.5e12;
constexpr int kHcWave = 1024;  // the mix's prefill wave (hc.cu, kWaveRows)

struct Model {
  const char *name;
  int hidden, gdn_layers, attn_layers, value_width, conv_channels, value_heads, q_width, kv_width, o_cols, ix_rows,
      shared, hc_mixes, vocab;
};
// Qwen4-35B-A3B's (the artifact's tensor shapes) and Flash-Next's (flash-next-layout.md); a mix a
// sublayer and the head's, rank hidden / 8 over four streams.
constexpr Model kModels[] = {
    {"qwen4-35b-a3b", 2048, 30, 10, 4096, 8192, 32, 8192, 512, 4096, 640, 512, 81, 248320},
    {"flash-next", 2560, 36, 12, 6144, 10240, 48, 12288, 512, 6144, 640, 640, 97, 248320},
};

// The expert residency's prefetch copy (launched as residency.cu does) on a stream of its own for as long as
// it lives, one launch after another, two on the way: about 10 ms of copies from the mapped host memory each,
// as a prompt read on a card that does not hold every expert runs them beside its dense products.
class CopiesBeside {
 public:
  CopiesBeside() : to_(kBytes), jobs_(sizeof(Job)), count_(sizeof(uint32_t)) {
    MOE_CUDA(cudaHostAlloc(&from_, kBytes, cudaHostAllocMapped));
    std::memset(from_, 1, kBytes);
    const Job job{static_cast<const uint4 *>(from_), static_cast<uint4 *>(to_.p), kBytes / sizeof(uint4)};
    const uint32_t one = 1;
    MOE_CUDA(cudaMemcpy(jobs_.p, &job, sizeof(job), cudaMemcpyHostToDevice));
    MOE_CUDA(cudaMemcpy(count_.p, &one, sizeof(one), cudaMemcpyHostToDevice));
    thread_ = std::thread([this] { run(); });
    while (launched_.load() < 2) std::this_thread::yield();
  }
  ~CopiesBeside() {
    stop_.store(true);
    thread_.join();
    (void)cudaFreeHost(from_);
  }

 private:
  static constexpr size_t kBytes = size_t{128} << 20;
  void run() {
    MOE_CUDA(cudaSetDevice(0));
    MOE_CUDA(copy_jobs_prepare());
    ignis::launch_plan::DeviceRecord card;
    if (const char *why = ignis::launch_plan::current_device_record(&card)) throw std::runtime_error(why);
    const ignis::launch_plan::CopyLaunch plan = ignis::launch_plan::copy_launch(card, 16);
    cudaStream_t stream;
    MOE_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaEvent_t done[2];
    for (cudaEvent_t &e : done) MOE_CUDA(cudaEventCreateWithFlags(&e, cudaEventBlockingSync));
    for (int i = 0; !stop_.load(); ++i) {
      MOE_CUDA(cudaEventSynchronize(done[i & 1]));
      MOE_CUDA(launch_copy_jobs(plan, static_cast<const Job *>(jobs_.p), static_cast<const uint32_t *>(count_.p), stream));
      MOE_CUDA(cudaEventRecord(done[i & 1], stream));
      launched_.fetch_add(1);
    }
    MOE_CUDA(cudaStreamSynchronize(stream));
    for (cudaEvent_t &e : done) MOE_CUDA(cudaEventDestroy(e));
    MOE_CUDA(cudaStreamDestroy(stream));
  }
  void *from_ = nullptr;
  DeviceBytes to_, jobs_, count_;
  std::atomic<bool> stop_{false};
  std::atomic<int> launched_{0};
  std::thread thread_;
};

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// A payload of `rows` x `cols` filled on the device with a hash of its index (no NaN code).
__global__ void fill_payload(uint8_t *p, size_t codes, size_t total, uint32_t seed) {
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < total; i += gridDim.x * static_cast<size_t>(blockDim.x)) {
    uint32_t h = static_cast<uint32_t>(i) * 2654435761u ^ seed;
    h ^= h >> 15;
    h *= 2246822519u;
    h ^= h >> 13;
    if (i < codes) {
      p[i] = static_cast<uint8_t>(h) & 0xBF;  // the top exponent bit clear: |value| < 2, no NaN
    } else {
      p[i] = (i & 1) ? 0x3C : 0x00;  // BF16 scale 0.0078125 (0x3C00) in the scale region
    }
  }
}

// BF16 activations in [-1, 1) from a hash.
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

struct Weights {
  int rows, cols;
  int count;                       // the chunk's calls of this kind (layers x waves)
  std::vector<DeviceBytes> layer;  // one payload a layer
  std::vector<DeviceBytes> int8;   // GitHub #942: under `int8`, each layer's INT8 copy
};

Weights make(int layers, int rows, int cols, uint32_t seed) {
  Weights w{rows, cols, layers, {}};
  const size_t codes = static_cast<size_t>(rows) * cols;
  const size_t bytes = ignis_fp8_payload_bytes(rows, cols);
  for (int l = 0; l < layers; ++l) {
    w.layer.emplace_back(bytes);
    fill_payload<<<1024, 256>>>(static_cast<uint8_t *>(w.layer.back().p), codes, bytes, seed + 977u * l);
  }
  MOE_CUDA(cudaGetLastError());
  return w;
}

// `call(l)` for every layer, captured in one graph and replayed: the median time of one pass, us.
// Replays 0: layer 0's call once, eagerly, untimed (a profiler's run: one launch a kind).
double graph_us(int layers, int replays, cudaStream_t stream, const std::function<void(int)> &call) {
  if (replays == 0) {
    call(0);
    MOE_CUDA(cudaStreamSynchronize(stream));
    return 1.0;
  }
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  MOE_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  for (int l = 0; l < layers; ++l) call(l);
  MOE_CUDA(cudaStreamEndCapture(stream, &graph));
  MOE_CUDA(cudaGraphInstantiate(&exec, graph, 0));
  cudaEvent_t a, b;
  MOE_CUDA(cudaEventCreate(&a));
  MOE_CUDA(cudaEventCreate(&b));
  std::vector<double> us;
  for (int i = 0; i < replays + 3; ++i) {
    MOE_CUDA(cudaEventRecord(a, stream));
    MOE_CUDA(cudaGraphLaunch(exec, stream));
    MOE_CUDA(cudaEventRecord(b, stream));
    MOE_CUDA(cudaEventSynchronize(b));
    float ms = 0;
    MOE_CUDA(cudaEventElapsedTime(&ms, a, b));
    if (i >= 3) us.push_back(ms * 1e3);
  }
  MOE_CUDA(cudaEventDestroy(a));
  MOE_CUDA(cudaEventDestroy(b));
  MOE_CUDA(cudaGraphExecDestroy(exec));
  MOE_CUDA(cudaGraphDestroy(graph));
  return median(us);
}

void check(int rc, const char *what) {
  if (rc != 0) {
    std::fprintf(stderr, "%s: %s\n", what, ignis_fp8_linear_last_error());
    std::exit(1);
  }
}

void check_image(int rc, const char *what) {
  if (rc != 0) {
    std::fprintf(stderr, "%s: %s\n", what, ignis_image_gemm_last_error());
    std::exit(1);
  }
}

void check_dense(int rc, const char *what) {
  if (rc != 0) {
    std::fprintf(stderr, "%s: %s\n", what, ignis_trellis_last_error());
    std::exit(1);
  }
}

// GitHub #942: whether the INT8 route has a copy of a matrix of this shape.
bool int8_shape(int rows, int cols) { return ignis_dense_rowscale_weight_bytes(cols, rows) != 0; }

// Each layer's INT8 copy of `w` (one, or with `up` gate above up in one copy), converted before the
// timing as a load does.
void make_int8(Weights &w, const Weights *up) {
  const int rows = up != nullptr ? 2 * w.rows : w.rows;
  if (!int8_shape(rows, w.cols)) return;
  for (size_t l = 0; l < w.layer.size(); ++l) {
    w.int8.emplace_back(ignis_dense_rowscale_weight_bytes(w.cols, rows));
    check_dense(ignis_dense_rowscale_convert(w.layer[l].p, w.rows, w.cols, w.int8.back().p, rows, 0, nullptr), "convert");
    if (up != nullptr) {
      check_dense(ignis_dense_rowscale_convert(up->layer[l].p, w.rows, w.cols, w.int8.back().p, rows, w.rows, nullptr), "convert");
    }
  }
  MOE_CUDA(cudaDeviceSynchronize());
}

double g_total_us = 0, g_total_flop = 0;
bool g_timed = true;  // false: the profiler's run, nothing timed

// One kind: `us` for its `calls` products of a [rows x cols] matrix by the chunk's `tokens`; in the
// total unless `counted` is false (GitHub #956: a kind the route runs inside a one-launch line, or
// that line where the route runs the kinds), which the line marks with a `~`.
void report(const char *name, int rows, int cols, int calls, int tokens, double us, bool counted = true) {
  if (!g_timed) {
    std::printf("  %-26s launched once, not timed\n", name);
    return;
  }
  const double flop = 2.0 * rows * static_cast<double>(cols) * tokens * calls;
  if (counted) {
    g_total_us += us;
    g_total_flop += flop;
  }
  std::printf("%c %-26s [%5d x %5d] x %3d  %9.1f us  %7.2f TFLOP  %6.1f TFLOPS  %4.0f%% of BF16 peak\n", counted ? ' ' : '~',
              name, rows, cols, calls, us, flop / 1e12, flop / us / 1e6, flop / us * 1e6 / kBf16Peak * 100);
}

}  // namespace

int main(int argc, char **argv) {
  const std::string want = argc > 1 ? argv[1] : "qwen4-35b-a3b";
  const int tokens = argc > 2 ? std::atoi(argv[2]) : 2048;
  const int replays = argc > 3 ? std::atoi(argv[3]) : 10;
  const std::string route = argc > 4 ? argv[4] : "served";
  const std::string beside = argc > 5 ? argv[5] : "alone";
  const bool sized = route == "w8a8-sized" || route == "w8a8-grid", w8a8 = route == "w8a8" || sized, portable = route == "portable", shares = route == "shares", whole = route == "int8-whole",
             forced = route == "int8-split", int8 = route == "int8" || whole || forced, persistent = route == "persistent";
  const int tile = route.size() == 5 && route.rfind("tile", 0) == 0 ? route[4] - '0' : -1;
  const Model *m = nullptr;
  for (const Model &c : kModels) {
    if (want == c.name) m = &c;
  }
  if (m == nullptr || tokens <= IGNIS_FP8_GEMV_MAX_TOKENS || replays < 0 || (beside != "alone" && beside != "copies") ||
      (route != "served" && !w8a8 && !portable && !shares && !int8 && !persistent && (tile < 0 || tile >= IGNIS_FP8_TILES))) {
    std::fprintf(stderr,
                 "usage: %s [qwen4-35b-a3b|flash-next] [tokens > %d] [replays] "
                 "[served|portable|tile0|tile1|tile2|shares|persistent|w8a8|w8a8-sized|w8a8-grid|int8|int8-whole|int8-split] "
                 "[alone|copies]\n",
                 argv[0], IGNIS_FP8_GEMV_MAX_TOKENS);
    return 2;
  }
  g_timed = replays > 0;
  MOE_CUDA(cudaSetDevice(0));
  check(ignis_fp8_linear_prepare(), "prepare");
  if (w8a8) check_image(ignis_image_gemm_prepare(), "prepare");
  if (int8) check_dense(ignis_dense_prefill_prepare(), "prepare");
  cudaStream_t stream;
  MOE_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  const int H = m->hidden, G = m->gdn_layers, A = m->attn_layers, L = G + A, rank = H / 8, width = 4 * H;

  Weights qkv = make(G, m->conv_channels, H, 1), z = make(G, m->value_width, H, 2), ga = make(G, m->value_heads, H, 3),
          gb = make(G, m->value_heads, H, 4), gout = make(G, H, m->value_width, 5);
  Weights q = make(A, m->q_width, H, 6), k = make(A, m->kv_width, H, 7), v = make(A, m->kv_width, H, 8),
          o = make(A, H, m->o_cols, 9), ix = make(A, m->ix_rows, H, 10);
  Weights sg = make(L, m->shared, H, 11), su = make(L, m->shared, H, 12), sd = make(L, H, m->shared, 13);
  Weights hd = make(m->hc_mixes, rank, width, 14), hu = make(m->hc_mixes, width, rank, 15);
  MOE_CUDA(cudaDeviceSynchronize());
  if (int8) {
    for (Weights *w : {&qkv, &z, &ga, &gb, &gout, &q, &k, &v, &o, &ix, &sd, &hd, &hu}) make_int8(*w, nullptr);
    make_int8(sg, &su);
  }

  const int widest_in = std::max({H, m->value_width, m->o_cols, width});
  const int widest_out = std::max({m->conv_channels, m->q_width, width});
  DeviceBytes x(static_cast<size_t>(tokens) * widest_in * 2);
  // The head's 16 rows beside the total write 16 x vocab BF16, more than a narrow chunk's widest product.
  DeviceBytes y(std::max(static_cast<size_t>(tokens) * widest_out * 4, static_cast<size_t>(16) * m->vocab * 2));
  DeviceBytes codes(static_cast<size_t>(tokens) * widest_in), scales(static_cast<size_t>(tokens) * 4);
  DeviceBytes act(int8 ? ignis_dense_rowscale_activation_bytes(widest_in, tokens) : 0);
  DeviceBytes split(int8 && !whole ? ignis_dense_rowscale_split_bytes() : 0);
  // An INT8 call: as served (the split's workspace), or under int8-whole the ops unsplit.
  auto int8_call = [&](const void *dense, int cols, int rows, int n, const ignis_dense_rowscale_output &out, const char *name) {
    if (whole) {
      check_dense(ignis_dense_rowscale_quantize(x.p, n, cols, act.p, stream), name);
      check_dense(ignis_dense_rowscale_gemm(dense, cols, rows, act.p, n, &out, stream), name);
    } else if (forced) {
      ignis_dense::State st;
      check_dense(ignis_dense::state(name, &st), name);
      const ignis_dense::SplitPlan sp = ignis_dense::rowscale_plan_at(st, n, cols, rows, 0, 0);
      check_dense(ignis_dense::rowscale_linear_at(name, sp, x.p, n, dense, cols, rows, act.p, split.p, &out, stream), name);
    } else {
      check_dense(ignis_dense_rowscale_linear(x.p, n, dense, cols, rows, act.p, split.p, &out, stream), name);
    }
  };
  fill_bf16<<<1024, 256>>>(static_cast<uint16_t *>(x.p), x.bytes / 2, 0x822u);
  MOE_CUDA(cudaGetLastError());
  MOE_CUDA(cudaDeviceSynchronize());

  std::printf("%s, %d tokens a chunk, %d replays, route %s, %s\n", m->name, tokens, replays, route.c_str(), beside.c_str());
  std::unique_ptr<CopiesBeside> copies;
  if (beside == "copies") copies = std::make_unique<CopiesBeside>();
  // y = W x for `n` tokens on the route.
  auto product = [&](const Weights &w, int l, int n, int y_f32, const char *name) {
    if (int8) {
      const ignis_dense_rowscale_output out{y.p, static_cast<uint32_t>(w.rows), static_cast<uint32_t>(y_f32), 0, 0, nullptr};
      int8_call(w.int8[l].p, w.cols, w.rows, n, out, name);
      return;
    }
    if (portable) {
      check(ignis_fp8_linear_portable(w.layer[l].p, w.rows, w.cols, x.p, n, y.p, y_f32, stream), name);
      return;
    }
    if (tile >= 0) {
      check(ignis_fp8_linear_tiled(w.layer[l].p, w.rows, w.cols, x.p, n, y.p, y_f32, tile, stream), name);
      return;
    }
    if (shares) {
      check(ignis_fp8_linear_shares(w.layer[l].p, w.rows, w.cols, x.p, n, y.p, y_f32, stream), name);
      return;
    }
    if (persistent && y_f32 == 0) {
      const ignis_fp8_segment seg{w.layer[l].p, static_cast<uint32_t>(w.rows), y.p};
      check(ignis_fp8_linear_persistent(&seg, 1, w.cols, x.p, n, stream), name);
      return;
    }
    if (!w8a8) {
      check(ignis_fp8_linear(w.layer[l].p, w.rows, w.cols, x.p, n, y.p, y_f32, stream), name);
      return;
    }
    auto *sc = static_cast<float *>(scales.p);
    check_image(ignis_image_quantize_tokens(x.p, n, w.cols, codes.p, sc, stream), name);
    if (sized) {
      const uint32_t pick = route == "w8a8-grid" ? IGNIS_IMAGE_TILE_PICK_GRID : IGNIS_IMAGE_TILE_PICK;
      check_image(ignis_image_gemm_w8a8_sized(w.layer[l].p, w.rows, w.cols, codes.p, sc, n, y.p, y_f32, pick, 1, stream), name);
      return;
    }
    check_image(ignis_image_gemm_w8a8(w.layer[l].p, w.rows, w.cols, codes.p, sc, n, y.p, y_f32, stream), name);
  };
  // One kind's calls of y = W x at the chunk's width, a layer's weight each.
  auto linear = [&](const char *name, const Weights &w, int y_f32, bool counted = true) {
    if (int8 && w.int8.empty()) {
      std::printf("  %-26s [%5d x %5d] no INT8 copy (outputs not a multiple of 128)\n", name, w.rows, w.cols);
      return;
    }
    report(name, w.rows, w.cols, w.count, tokens,
           graph_us(w.count, replays, stream, [&](int l) { product(w, l, tokens, y_f32, name); }), counted);
  };
  // GitHub #956: the products of one x in one launch (ignis_fp8_linear_segments) under `served` and
  // `shares`, the total counting the one launch under `served` and the kinds under `shares`.
  const bool one_launch = route == "served" || shares || persistent;
  auto segments = [&](const char *name, std::initializer_list<const Weights *> ws) {
    if (!one_launch) return;
    int rows = 0;
    for (const Weights *w : ws) rows += w->rows;
    report(name, rows, H, (*ws.begin())->count, tokens, graph_us((*ws.begin())->count, replays, stream, [&](int l) {
             ignis_fp8_segment s[IGNIS_FP8_MAX_SEGMENTS];
             uint32_t n = 0;
             size_t at = 0;
             for (const Weights *w : ws) {
               s[n++] = {w->layer[l].p, static_cast<uint32_t>(w->rows), static_cast<char *>(y.p) + at};
               at += static_cast<size_t>(tokens) * w->rows * 2;
             }
             check(persistent ? ignis_fp8_linear_persistent(s, n, H, x.p, tokens, stream)
                              : ignis_fp8_linear_segments(s, n, H, x.p, tokens, stream),
                   name);
           }), route == "served");
  };
  const bool kinds = route != "served";
  segments("GDN qkv|z|a|b (one launch)", {&qkv, &z, &ga, &gb});
  linear("GDN in-proj qkv", qkv, 0, kinds);
  linear("GDN in-proj z", z, 0, kinds);
  linear("GDN in-proj a", ga, 0, kinds);
  linear("GDN in-proj b", gb, 0, kinds);
  linear("GDN out-proj", gout, 0);
  segments("QSA q|k|v (one launch)", {&q, &k, &v});
  linear("QSA q", q, 0, kinds);
  linear("QSA k", k, 0, kinds);
  linear("QSA v", v, 0, kinds);
  linear("QSA o-proj", o, 0);
  linear("indexer qk", ix, 0);
  // Gate and up in one launch: twice the rows' FLOP.
  report("shared gate|up (SwiGLU)", 2 * m->shared, H, sg.count, tokens, graph_us(sg.count, replays, stream, [&](int l) {
           if (int8) {
             auto *y1 = static_cast<char *>(y.p) + static_cast<size_t>(tokens) * m->shared * 4;
             const ignis_dense_rowscale_output out{y.p, static_cast<uint32_t>(m->shared), 1, static_cast<uint32_t>(m->shared), 0, y1};
             int8_call(sg.int8[l].p, H, 2 * m->shared, tokens, out, "swiglu");
             return;
           }
           if (portable) {
             check(ignis_fp8_linear_swiglu_portable(sg.layer[l].p, su.layer[l].p, m->shared, H, x.p, tokens, y.p, stream),
                   "swiglu");
             return;
           }
           if (shares) {
             check(ignis_fp8_linear_swiglu_shares(sg.layer[l].p, su.layer[l].p, m->shared, H, x.p, tokens, y.p, stream),
                   "swiglu");
             return;
           }
           if (!w8a8) {
             check(ignis_fp8_linear_swiglu(sg.layer[l].p, su.layer[l].p, m->shared, H, x.p, tokens, y.p, stream), "swiglu");
             return;
           }
           auto *sc = static_cast<float *>(scales.p);
           auto *y1 = static_cast<char *>(y.p) + static_cast<size_t>(tokens) * m->shared * 4;
           const ignis_fp8_segment s[2] = {{sg.layer[l].p, static_cast<uint32_t>(m->shared), y.p},
                                           {su.layer[l].p, static_cast<uint32_t>(m->shared), y1}};
           check_image(ignis_image_quantize_tokens(x.p, tokens, H, codes.p, sc, stream), "swiglu");
           check_image(ignis_image_gemm_w8a8_grouped(s, 2, H, codes.p, sc, tokens, 1, stream), "swiglu");
         }));
  linear("shared down", sd, 1);
  // The mixes: a wave of at most kHcWave rows a call, as many waves as the chunk takes.
  auto mix = [&](const char *name, const Weights &w) {
    if (int8 && w.int8.empty()) {
      std::printf("  %-26s [%5d x %5d] no INT8 copy (outputs not a multiple of 128)\n", name, w.rows, w.cols);
      return;
    }
    report(name, w.rows, w.cols, w.count, tokens, graph_us(w.count, replays, stream, [&](int l) {
             for (int t0 = 0; t0 < tokens; t0 += kHcWave) product(w, l, std::min(kHcWave, tokens - t0), 0, name);
           }));
  };
  mix("HC mix down", hd);
  mix("HC mix up", hu);
  if (g_timed) {
    std::printf("  %-26s %40.1f us  %7.2f TFLOP  %6.1f TFLOPS  %4.0f%% of BF16 peak\n", "all", g_total_us, g_total_flop / 1e12,
                g_total_flop / g_total_us / 1e6, g_total_flop / g_total_us * 1e6 / kBf16Peak * 100);
  }
  // Beside the total: the head over a chunk's last 16 rows (a read of its weight more than a chunk's work).
  {
    Weights head = make(1, m->vocab, H, 16);
    MOE_CUDA(cudaDeviceSynchronize());
    if (int8) make_int8(head, nullptr);
    report("lm head, 16 tokens (aside)", head.rows, head.cols, 1, 16,
           graph_us(1, replays, stream, [&](int) { product(head, 0, 16, 0, "head"); }));
  }
  copies.reset();
  MOE_CUDA(cudaStreamDestroy(stream));
  return 0;
}
