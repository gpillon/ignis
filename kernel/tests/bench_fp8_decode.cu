// The dense FP8 row-scale matrices of one decode round (GitHub #821): a tool, NOT a CTest. Each kind
// of matrix with one weight a layer, and at least kCopies of them, so that the calls stream their
// weights from memory as the served round does (the card's L2 holds a layer's matrix, not the
// round's) and a graph runs long enough to keep the clocks up; every copy's launch of a kind captured
// in one graph and replayed. Prints per kind the time and the bytes of the round's own count of
// calls, the rate and the time the card's 1792 GB/s would take. Every call goes through the leaf's
// entry points as a decode call of 1..8 rows reaches them (the GDN in-projection through the grouped
// paired GEMV, not the GDN chain's fused kernel); the PLE's two projections are left out. Replays 0
// runs each kind's call once, for a profiler. GitHub #874: `plain` launches the sized GEMV plainly
// (ignis_fp8_linear_set_dependent(0)); without it each call is the programmatic dependent of the
// call before it, the default. GitHub #881: `f6` rewrites every payload to the six-bit form
// (ignis_f6_linear.h) and runs each kind's call on it, the bytes reported the form's.
//   ignis_kernel_fp8_decode_bench [qwen4-35b-a3b|flash-next] [rows a call, 1..8] [replays] [plain|f6]

#include "fp8_test_common.h"
#include "ignis_f6_linear.h"
#include "ignis_fp8_linear.h"

#include <cuda_runtime.h>

extern "C" void ignis_fp8_proto_wide(int32_t mode);  // PROTOTYPE
extern "C" int32_t ignis_fp8_proto_verify(const ignis_fp8_segment *segments, uint32_t count, const void *up, uint32_t cols,
                                          const void *x, uint32_t tokens, uint32_t tok, uint32_t y_f32, void *stream);

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

using namespace moe_test;

namespace {

constexpr double kPeak = 1792e9;
constexpr int kCopies = 36;

struct Model {
  const char *name;
  int hidden, gdn_layers, attn_layers, value_width, conv_channels, value_heads, q_width, kv_width, o_cols, ix_rows,
      shared, vocab;
};
// Qwen4-35B-A3B's (the artifact's tensor shapes) and Flash-Next's (flash-next-layout.md).
constexpr Model kModels[] = {
    {"qwen4-35b-a3b", 2048, 30, 10, 4096, 8192, 32, 8192, 512, 4096, 640, 512, 248320},
    {"flash-next", 2560, 36, 12, 6144, 10240, 48, 12288, 512, 6144, 640, 640, 248320},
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

struct Weights {
  int rows, cols;
  int count;                       // the round's calls of this kind
  std::vector<DeviceBytes> layer;  // one payload a copy, at least kCopies of them (the head: one)
};

Weights make(int count, int rows, int cols, uint32_t seed) {
  Weights w{rows, cols, count, {}};
  const int layers = count == 1 ? 1 : std::max(count, kCopies);
  const size_t codes = static_cast<size_t>(rows) * cols;
  const size_t bytes = ignis_fp8_payload_bytes(rows, cols);
  for (int l = 0; l < layers; ++l) {
    w.layer.emplace_back(bytes);
    fill_payload<<<1024, 256>>>(static_cast<uint8_t *>(w.layer.back().p), codes, bytes, seed + 977u * l);
  }
  MOE_CUDA(cudaGetLastError());
  return w;
}

std::function<void(int)> g_call;  // the kind's call, for the comparison
int g_layers = 0;
bool g_f6 = false;  // GitHub #881: the payloads rewritten to the six-bit form

// The bytes a call reads: the codes (the form's 25 of every 32 under `f6`) and the scales.
double bytes_of(const Weights &w) {
  const double codes = static_cast<double>(w.rows) * w.cols;
  return ((g_f6 ? codes / 32 * 25 : codes) + 2.0 * w.rows) * w.count;
}

// The time of the round's `w.count` calls out of a graph over every copy.
double round_us(const Weights &w, double graph) { return graph * w.count / static_cast<double>(w.layer.size()); }

// `call(l)` for every layer, captured in one graph and replayed: the median time of one pass, us.
// Replays 0: layer 0's call once, eagerly, untimed (a profiler's run: one launch a kind).
double graph_us(int layers, int replays, cudaStream_t stream, const std::function<void(int)> &call) {
  g_call = call;
  g_layers = layers;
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
    std::fprintf(stderr, "%s: %s / %s\n", what, ignis_fp8_linear_last_error(), ignis_f6_linear_last_error());
    std::exit(1);
  }
}

// GitHub #881: every payload of `w` in the six-bit form.
void rewrite(Weights &w) {
  for (DeviceBytes &d : w.layer) check(ignis_f6_rewrite(d.p, w.rows, w.cols, nullptr), "rewrite");
}

// PROTOTYPE: a call past 8 tokens in launches of 8, as the served round's (#838).
uint32_t g_piece = 0;   // the rows a launch, 0: all
uint32_t g_new = 0;     // the verify prototype, its tokens a warp
bool g_mma = false;     // the prompt route's 16-bit tensor-core forms
template <class Call>
int32_t pieces(uint32_t tokens, Call call) {
  if (g_piece == 0) return call(0u, tokens);
  for (uint32_t t = 0; t < tokens; t += g_piece) {
    if (const int32_t rc = call(t, std::min(g_piece, tokens - t)); rc != 0) return rc;
  }
  return 0;
}
const void *off(const void *p, size_t bytes) { return static_cast<const uint8_t *>(p) + bytes; }
void *off(void *p, size_t bytes) { return static_cast<uint8_t *>(p) + bytes; }

// One linear of the kind, on the form under `f6`.
int32_t linear(const void *weight, uint32_t rows, uint32_t cols, const void *x, uint32_t tokens, void *y, uint32_t y_f32,
               cudaStream_t stream) {
  if (g_new != 0) {
    const ignis_fp8_segment s{weight, rows, y};
    return ignis_fp8_proto_verify(&s, 1, nullptr, cols, x, tokens, g_new, y_f32, stream);
  }
  if (!g_f6) {
    return pieces(tokens, [&](uint32_t t, uint32_t n) {
      return ignis_fp8_linear(weight, rows, cols, off(x, size_t{t} * cols * 2), n, off(y, size_t{t} * rows * (y_f32 ? 4 : 2)), y_f32, stream);
    });
  }
  const ignis_fp8_segment s{weight, rows, y};
  return ignis_f6_linear_grouped(&s, 1, cols, x, tokens, y_f32, stream);
}

int32_t grouped(const ignis_fp8_segment *s, uint32_t count, uint32_t cols, const void *x, uint32_t tokens,
                cudaStream_t stream) {
  if (g_new != 0) return ignis_fp8_proto_verify(s, count, nullptr, cols, x, tokens, g_new, 0, stream);
  if (g_f6) return ignis_f6_linear_grouped(s, count, cols, x, tokens, 0, stream);
  return pieces(tokens, [&](uint32_t t, uint32_t n) {
    ignis_fp8_segment at[4];
    for (uint32_t i = 0; i < count; ++i) at[i] = ignis_fp8_segment{s[i].weight, s[i].rows, off(s[i].y, size_t{t} * s[i].rows * 2)};
    if (g_mma) return ignis_fp8_linear_segments(at, count, cols, off(x, size_t{t} * cols * 2), n, stream);
    return ignis_fp8_linear_grouped_paired(at, count, cols, off(x, size_t{t} * cols * 2), n, 0, stream);
  });
}

double g_total_us = 0, g_total_bytes = 0;
bool g_timed = true;  // false: the profiler's run, nothing timed

std::vector<const DeviceBytes *> g_outs;  // PROTOTYPE: digested after every kind
void report(const char *name, double us, double bytes) {
  // PROTOTYPE: this form's last output against the served launches of 8 on the same weights, as the rms of
  // the difference over the output's, in parts a million.
  const bool f32 = std::string(name) == "shared down";
  const auto read = [&] {
    std::vector<float> v;
    for (const DeviceBytes *o : g_outs) {
      if (f32) {
        for (const float f : download<float>(o->p, o->bytes / 4)) v.push_back(f);
      } else {
        for (const uint16_t b : download<uint16_t>(o->p, o->bytes / 2)) v.push_back(bf16_to_f32(b));
      }
      MOE_CUDA(cudaMemset(o->p, 0, o->bytes));
    }
    MOE_CUDA(cudaDeviceSynchronize());
    return v;
  };
  const std::vector<float> got = read();
  const uint32_t piece = g_piece, was_new = g_new;
  const bool mma = g_mma;
  g_piece = 8, g_new = 0, g_mma = false;
  g_call(g_layers - 1);
  MOE_CUDA(cudaDeviceSynchronize());
  const std::vector<float> want = read();
  g_piece = piece, g_new = was_new, g_mma = mma;
  double diff = 0, sum = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    diff += (double(got[i]) - want[i]) * (double(got[i]) - want[i]);
    sum += double(want[i]) * want[i];
  }
  std::printf("  %16.3f", 1e6 * std::sqrt(diff / sum));
  if (!g_timed) {
    std::printf("  %-28s launched once, not timed\n", name);
    return;
  }
  g_total_us += us;
  g_total_bytes += bytes;
  std::printf("  %-28s %9.1f us %9.1f MB %7.0f GB/s  floor %8.1f us  %4.0f%% of peak\n", name, us, bytes / 1e6,
              bytes / us / 1e3, bytes / kPeak * 1e6, bytes / us * 1e6 / kPeak * 100);
}

}  // namespace

int main(int argc, char **argv) {
  const std::string want = argc > 1 ? argv[1] : "qwen4-35b-a3b";
  const int rows = argc > 2 ? std::atoi(argv[2]) : 1;
  const int replays = argc > 3 ? std::atoi(argv[3]) : 20;
  const bool plain = argc > 4 && std::string(argv[4]) == "plain";
  g_f6 = argc > 4 && std::string(argv[4]) == "f6";
  // PROTOTYPE: 14 or 16 rows: `split` (launches of 8), `wide` (the plan's shape), `wide1` (one warp a pair).
  const std::string form = argc > 4 ? argv[4] : "";
  const bool proto = form == "split" || form == "wide" || form == "wide1" || form == "mma" || form == "new16" || form == "new32";
  g_new = form == "new16" ? 16 : form == "new32" ? 32 : 0;
  g_piece = form == "split" ? 8 : form == "mma" || g_new != 0 ? 0 : proto ? 16 : 0;
  g_mma = form == "mma";
  ignis_fp8_proto_wide(form == "wide" ? 1 : form == "wide1" ? 2 : 0);
  const Model *m = nullptr;
  for (const Model &c : kModels) {
    if (want == c.name) m = &c;
  }
  if (m == nullptr || rows < 1 || rows > (proto ? 64 : IGNIS_FP8_GEMV_MAX_TOKENS) || replays < 0 || (argc > 4 && !plain && !g_f6 && !proto)) {
    std::fprintf(stderr, "usage: %s [qwen4-35b-a3b|flash-next] [rows 1..%d] [replays] [plain|f6]\n", argv[0],
                 IGNIS_FP8_GEMV_MAX_TOKENS);
    return 2;
  }
  ignis_fp8_linear_set_dependent(plain ? 0 : 1);
  g_timed = replays > 0;
  MOE_CUDA(cudaSetDevice(0));
  check(ignis_fp8_linear_prepare(), "prepare");
  cudaStream_t stream;
  MOE_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  const int H = m->hidden, G = m->gdn_layers, A = m->attn_layers, L = G + A;

  Weights qkv = make(G, m->conv_channels, H, 1), z = make(G, m->value_width, H, 2), ga = make(G, m->value_heads, H, 3),
          gb = make(G, m->value_heads, H, 4), gout = make(G, H, m->value_width, 5);
  Weights q = make(A, m->q_width, H, 6), k = make(A, m->kv_width, H, 7), v = make(A, m->kv_width, H, 8),
          o = make(A, H, m->o_cols, 9), ix = make(A, m->ix_rows, H, 10);
  Weights sg = make(L, m->shared, H, 11), su = make(L, m->shared, H, 12), sd = make(L, H, m->shared, 13);
  Weights head = make(1, m->vocab, H, 14);
  MOE_CUDA(cudaDeviceSynchronize());
  if (g_f6) {
    for (Weights *w : {&qkv, &z, &ga, &gb, &gout, &q, &k, &v, &o, &ix, &sg, &su, &sd, &head}) rewrite(*w);
  }

  const int widest = std::max({m->conv_channels, m->q_width, m->vocab});
  DeviceBytes x(static_cast<size_t>(rows) * std::max(H, m->value_width) * 2);
  DeviceBytes y0(static_cast<size_t>(rows) * widest * 4), y1(y0.bytes), y2(y0.bytes), y3(y0.bytes);
  {
    std::vector<uint16_t> host(x.bytes / 2);
    uint32_t h = 12345;
    for (uint16_t &v : host) {
      h = h * 1664525u + 1013904223u;
      v = static_cast<uint16_t>(((h >> 16) & 0x807F) | (0x3F80 - ((h >> 7 & 7u) + (h >> 11 & 7u)) * 0x80));  // +-[2^-14, 2)
    }
    MOE_CUDA(cudaMemcpy(x.p, host.data(), x.bytes, cudaMemcpyHostToDevice));
  }

  for (const DeviceBytes *o : {&y0, &y1, &y2, &y3}) {
    MOE_CUDA(cudaMemset(o->p, 0, o->bytes));
    g_outs.push_back(o);
  }
  std::printf("%s, %d row(s) a call, %d replays, the sized GEMV %s%s\n", m->name, rows, replays,
              plain ? "launched plainly" : "a dependent", g_f6 ? ", the six-bit form" : "");
  auto seg = [&](const Weights &w, int l, DeviceBytes &y) {
    return ignis_fp8_segment{w.layer[l].p, static_cast<uint32_t>(w.rows), y.p};
  };
  report("GDN in-proj qkv|z|a|b", round_us(qkv, graph_us(static_cast<int>(qkv.layer.size()), replays, stream, [&](int l) {
           const ignis_fp8_segment s[4] = {seg(qkv, l, y0), seg(z, l, y1), seg(ga, l, y2), seg(gb, l, y3)};
           check(grouped(s, 4, H, x.p, rows, stream), "gdn in");
         })), bytes_of(qkv) + bytes_of(z) + bytes_of(ga) + bytes_of(gb));
  report("GDN out-proj", round_us(gout, graph_us(static_cast<int>(gout.layer.size()), replays, stream, [&](int l) {
           check(linear(gout.layer[l].p, H, m->value_width, x.p, rows, y0.p, 0, stream), "gdn out");
         })), bytes_of(gout));
  report("QSA q|k|v", round_us(q, graph_us(static_cast<int>(q.layer.size()), replays, stream, [&](int l) {
           const ignis_fp8_segment s[3] = {seg(q, l, y0), seg(k, l, y1), seg(v, l, y2)};
           check(grouped(s, 3, H, x.p, rows, stream), "qkv");
         })), bytes_of(q) + bytes_of(k) + bytes_of(v));
  report("QSA o-proj", round_us(o, graph_us(static_cast<int>(o.layer.size()), replays, stream, [&](int l) {
           check(linear(o.layer[l].p, H, m->o_cols, x.p, rows, y0.p, 0, stream), "o");
         })), bytes_of(o));
  report("indexer qk", round_us(ix, graph_us(static_cast<int>(ix.layer.size()), replays, stream, [&](int l) {
           check(linear(ix.layer[l].p, m->ix_rows, H, x.p, rows, y0.p, 0, stream), "ix");
         })), bytes_of(ix));
  report("shared gate|up (SwiGLU)", round_us(sg, graph_us(static_cast<int>(sg.layer.size()), replays, stream, [&](int l) {
           check(g_f6 ? ignis_f6_linear_swiglu(sg.layer[l].p, su.layer[l].p, m->shared, H, x.p, rows, y0.p, stream)
                : g_new != 0 ? [&] {
                    const ignis_fp8_segment sw{sg.layer[l].p, static_cast<uint32_t>(m->shared), y0.p};
                    return ignis_fp8_proto_verify(&sw, 1, su.layer[l].p, H, x.p, rows, g_new, 0, stream);
                  }()
                      : pieces(rows, [&](uint32_t t, uint32_t n) {
                          return ignis_fp8_linear_swiglu(sg.layer[l].p, su.layer[l].p, m->shared, H, off(x.p, size_t{t} * H * 2), n,
                                                         off(y0.p, size_t{t} * m->shared * 2), stream);
                        }),
                 "swiglu");
         })), bytes_of(sg) + bytes_of(su));
  report("shared down", round_us(sd, graph_us(static_cast<int>(sd.layer.size()), replays, stream, [&](int l) {
           check(linear(sd.layer[l].p, H, m->shared, x.p, rows, y0.p, 1, stream), "down");
         })), bytes_of(sd));
  report("lm head", graph_us(1, replays, stream, [&](int) {
           check(linear(head.layer[0].p, m->vocab, H, x.p, rows, y0.p, 0, stream), "head");
         }), bytes_of(head));
  if (g_timed) {
    std::printf("  %-28s %9.1f us %9.1f MB %7.0f GB/s  floor %8.1f us  %4.0f%% of peak\n", "all", g_total_us,
                g_total_bytes / 1e6, g_total_bytes / g_total_us / 1e3, g_total_bytes / kPeak * 1e6,
                g_total_bytes / g_total_us * 1e6 / kPeak * 100);
  }
  MOE_CUDA(cudaStreamDestroy(stream));
  return 0;
}
