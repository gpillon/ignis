// Flash-Next's hyper-connection mix and inject at the model's geometry -- OURS, and NOT a CTest
// test (a timing is a finding, not a pass/fail; docs/agents/testing.md). GitHub #306.
//
// The real weight formats (FP8 row-scale mix_down / mix_up, BF16 hc_norm and block_inject) at
// 4 streams of 2560, rank 320, or, where CMakeLists.txt compiles it a second time with
// IGNIS_TEST_QWEN4_35B_A3B (ignis_kernel_flash_next_hc_qwen4_bench, GitHub #823), Qwen4-35B-A3B's
// 4 streams of 2048, rank 256. For each row count, `--calls` mixes (and, separately, injects)
// are captured into one CUDA graph, as the decode round replays them; the graph is replayed
// after a warm-up and the median replay is divided by the calls. Decode lanes (1-5, 8) and
// prefill chunks (256, 2048: two 1024-row waves). The calls cycle through `--sets` distinct
// weight sets (~6.6 MB each, 24 by default: more than the L2 holds), so the weights stream from
// DRAM as the round's 97 distinct mixes do. Timing wants the card to itself.
//
//   ignis_kernel_flash_next_hc_bench [--calls 48] [--replays 20] [--sets 24] [--rows N] [--fused 0|1]
//                                    [--fold 0|1] [--before KB] [--release 0|1] [--prefill 0|1]
//                                    [--gemv 1 [--join 1] [--passes 2]] [--prompt8 1 [--passes 3]]
//                                    [--stage 1 [--arms 7] [--passes 3] [--capture 1]] [--copies 0|1]
//
// --rows times one row count only, any (for a per-kernel profile of one shape). --fused 0 times the
// decode route with its norm in a launch of its own (fn_hc_set_decode_fused; GitHub #306).
// The "+inject" and "+combine" columns time fn_hc_mix_after with the previous sublayer's inject
// pending, without and with the MoE combine (GitHub #306, step 2); --fold 0 runs them unfolded
// (the combine, the inject and the mix one after another: fusion.h's Inject off). --before KB puts
// a kernel before each call, as the decode round puts one before each mix (GitHub #873): it
// streams KB of its own (a projection's weights) over every SM and, with --release 1, releases its
// dependents at its start, as the MoE router does (the out projection and the routed experts
// before a decode mix release nothing). Its own time, without the calls, is printed first; it
// varies between runs, so compare columns of one configuration, not a column less it.
// --prefill 0 times the prefill route of before from 65 rows (fn_hc_set_prefill_fused,
// GitHub #879): the pending inject on its own, the products through the FP8 linear, the activation
// and the reduce in launches of their own; the "+inject" and "+combine" columns are timed at every
// row count.
//
// --gemv 1 (GitHub #887) times instead the chain from the QSA half's o_proj to the MoE mix: o_proj (the
// model's FP8 [hidden][heads * 256] GEMV, ignis_fp8_linear, over the sets) writing y, then the mix
// with that y's inject pending, at 1-8 rows: the GEMV alone and the chain, `--passes` times
// alternated, the lower of each. --join 1 forks a branch before the GEMV and joins it before the
// mix, as the half's append is. A change to the mix's launches after the GEMV is timed against
// the chain of the build before it.
//
// --prompt8 1 (GitHub #943) times instead the prompt chunk's mix on each activation format, BF16 (the
// route before it), FP8 and INT8 (hc_prompt8.h; the INT8 weights converted per set first), at 16,
// 512, 2,048 and 8,192 rows (or --rows): the mix, the mix after a pending inject (a chunk's calls),
// and each format's two products alone on one wave (min(rows, 1,024) rows: the 8-bit kernels; BF16's
// #879 kernels from 65 rows), the arms alternated `--passes` times, the lower of each; and each 8-bit
// format's two products on the kernels as #943 first shipped them (hc_prompt8::set_reference, the
// "ref" columns, and the mix after a pending inject on them: a lever's before and after in one session);
// then a line per 8-bit format with its down call's split tiles' partials summed from global memory
// and across clusters.
//
// --stage 1 (GitHub #958) times the stage a prompt chunk's mixes are: at 1,024 rows (one wave), 2,048 and
// 8,192 (a chunk's call), or --rows, each arm (--arms, a mask: 1 FP8, 2 INT8, 4 BF16) and each call (the mix,
// after an inject, after a MoE block's combine and inject, and the flush: the combine and the inject on their
// own) on each of round 4's routes, the device's waves and down tile on each (hc_prompt8.h's set_up_form):
// round 3's (the default), inject_weight spread over the up's CTAs, the down's codes on the 64-row up tile and on
// the device's up tile; alternated `--passes` times, the lower and the higher, and a
// chunk's stage (40 mixes after an inject, 38 after a combine, 2 plain, 2 flushes). Every operand a call
// reads (the residual, y, the MoE block's accumulator, shared expert and x) cycles through eight buffers,
// past the L2. Then each 8-bit arm's down product alone on a wave of 1,024 and of 512 rows, each tile,
// without and with the up's codes, and its up product alone on a wave in three forms (round 3's, the codes
// on the 64-row and on the 128-row tile). --capture 1 instead runs each arm's three calls once on round 3's
// route and the codes on the device's up tile, eagerly, for Nsight Compute.
//
// --copies 1 runs every call beside the expert residency's prefetch copy (copies_beside.h), as a prompt read
// does on a card that does not hold every expert (GitHub #958): a kernel whose CTAs fill an SM's registers or
// shared memory waits there for a second round.

#include "copies_beside.h"
#include "flash_next/fusion.h"
#include "flash_next/hc.h"
#include "flash_next/hc_prefill.h"
#include "flash_next/hc_prompt8.h"

#include "ignis_fp8_linear.h"
#include "ignis_moe.h"
#include "moe_geometry.h"
#include "pdl_launch.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

#define CUDA_OK(expr)                                                                            \
  do {                                                                                           \
    const cudaError_t status_ = (expr);                                                          \
    if (status_ != cudaSuccess) {                                                                \
      std::fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(status_));                     \
      std::exit(1);                                                                              \
    }                                                                                            \
  } while (0)

constexpr int kStreams = 4;
using moe_test::kGeometry;
constexpr int kHidden = static_cast<int>(kGeometry.hidden);
constexpr int kWidth = kStreams * kHidden;
constexpr int kRank = kHidden / 8;  // both models' mix rank

uint32_t lcg(uint32_t &state) {
  state = state * 1664525U + 1013904223U;
  return state;
}

uint16_t bf16_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return static_cast<uint16_t>((u + 0x7FFFU + ((u >> 16) & 1U)) >> 16);
}

void *upload_bytes(const void *host, std::size_t bytes) {
  void *dev = nullptr;
  CUDA_OK(cudaMalloc(&dev, bytes));
  CUDA_OK(cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice));
  return dev;
}

void *random_bf16(std::size_t n, float scale, uint32_t seed) {
  std::vector<uint16_t> v(n);
  for (auto &x : v) {
    x = bf16_bits((static_cast<float>(lcg(seed) >> 8) / 16777216.0F * 2.0F - 1.0F) * scale);
  }
  return upload_bytes(v.data(), n * 2);
}

// FP8 row-scale (flash-next-layout.md 6.1): finite codes, BF16 scales at the next multiple of 256 bytes.
void *random_fp8(int32_t rows, int32_t cols, uint32_t seed) {
  const std::size_t codes = static_cast<std::size_t>(rows) * cols;
  const std::size_t scales_at = (codes + 255) / 256 * 256;
  std::vector<uint8_t> payload(scales_at + static_cast<std::size_t>(rows) * 2, 0);
  for (std::size_t i = 0; i < codes; ++i) {
    uint8_t code = static_cast<uint8_t>(lcg(seed) >> 24);
    payload[i] = (code & 0x7F) == 0x7F ? static_cast<uint8_t>(code - 1) : code;
  }
  for (int32_t r = 0; r < rows; ++r) {
    const uint16_t bits = bf16_bits(1e-4F + static_cast<float>(lcg(seed) % 100) * 1e-6F);
    std::memcpy(&payload[scales_at + static_cast<std::size_t>(r) * 2], &bits, 2);
  }
  return upload_bytes(payload.data(), payload.size());
}

// The kernel before each call (--before): every thread's strided 16-byte loads of `words`, one
// store a thread so they are not dropped; kRelease: its dependents released at its start.
template <bool kRelease>
__global__ void before_kernel(const uint4 *__restrict__ in, std::size_t words, uint32_t *__restrict__ out) {
  if constexpr (kRelease) {
    ignis::pdl::launch_dependents();
  }
  uint32_t sum = 0;
  for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < words;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const uint4 v = __ldcs(in + i);
    sum ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = sum;
}

// --join's branch: one small CTA, as the half's append stands beside o_proj.
__global__ void side_kernel(uint32_t *out) {
  out[threadIdx.x] = threadIdx.x;
}

struct Before {
  const uint4 *in = nullptr;
  std::size_t words = 0;
  uint32_t *out = nullptr;
  int blocks = 0;
  bool release = false;
  bool launch(cudaStream_t stream) const {
    if (words == 0) {
      return true;
    }
    if (release) {
      before_kernel<true><<<blocks, 256, 0, stream>>>(in, words, out);
    } else {
      before_kernel<false><<<blocks, 256, 0, stream>>>(in, words, out);
    }
    return cudaGetLastError() == cudaSuccess;
  }
};

template <typename F>
double graph_us_per_call(int calls, int replays, cudaStream_t stream, F &&call) {
  cudaGraph_t graph = nullptr;
  CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  for (int i = 0; i < calls; ++i) {
    if (!call()) {
      std::fprintf(stderr, "a call failed: %s\n", ignis::flash_next::fn_last_error());
      std::exit(1);
    }
  }
  CUDA_OK(cudaStreamEndCapture(stream, &graph));
  cudaGraphExec_t exec = nullptr;
  CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));
  cudaEvent_t start, stop;
  CUDA_OK(cudaEventCreate(&start));
  CUDA_OK(cudaEventCreate(&stop));
  for (int i = 0; i < 3; ++i) {
    CUDA_OK(cudaGraphLaunch(exec, stream));
  }
  std::vector<float> ms(static_cast<std::size_t>(replays));
  for (auto &m : ms) {
    CUDA_OK(cudaEventRecord(start, stream));
    CUDA_OK(cudaGraphLaunch(exec, stream));
    CUDA_OK(cudaEventRecord(stop, stream));
    CUDA_OK(cudaEventSynchronize(stop));
    CUDA_OK(cudaEventElapsedTime(&m, start, stop));
  }
  std::sort(ms.begin(), ms.end());
  CUDA_OK(cudaEventDestroy(start));
  CUDA_OK(cudaEventDestroy(stop));
  CUDA_OK(cudaGraphExecDestroy(exec));
  CUDA_OK(cudaGraphDestroy(graph));
  return 1e3 * ms[ms.size() / 2] / calls;
}

// GitHub #943: the --prompt8 table (above).
int prompt8_bench(const ignis::flash_next::Geometry &g, std::vector<ignis::flash_next::HcWeights> &w, int calls,
                  int replays, int passes, int only_rows, cudaStream_t stream) {
  namespace fn = ignis::flash_next;
  namespace h8 = ignis::flash_next::hc_prompt8;
  using fn::PromptEightBit;
  const int sets = static_cast<int>(w.size());
  for (PromptEightBit f : {PromptEightBit::Fp8, PromptEightBit::Int8}) {
    if (!fn::fn_hc_prepare_eight_bit(f)) {
      std::fprintf(stderr, "the %s prompt products have no image on this device\n", f == PromptEightBit::Int8 ? "INT8" : "FP8");
      return 1;
    }
  }
  for (auto &set : w) {
    void *down = nullptr, *up = nullptr;
    CUDA_OK(cudaMalloc(&down, h8::int8_bytes(kRank, kWidth)));
    CUDA_OK(cudaMalloc(&up, h8::int8_bytes(kWidth, kRank)));
    if (!h8::int8_weights(set.mix_down.data, kRank, kWidth, down, stream) ||
        !h8::int8_weights(set.mix_up.data, kWidth, kRank, up, stream, true)) {
      std::fprintf(stderr, "int8_weights refused the mix's shapes\n");
      return 1;
    }
    set.mix_down_int8 = down;
    set.mix_up_int8 = up;
  }
  CUDA_OK(cudaStreamSynchronize(stream));
  const auto scales_of = [](const void *payload, int rows, int cols) {
    return static_cast<const void *>(static_cast<const uint8_t *>(payload) +
                                     (static_cast<std::size_t>(rows) * cols + 255) / 256 * 256);
  };
  const PromptEightBit arms[3] = {PromptEightBit::Off, PromptEightBit::Fp8, PromptEightBit::Int8};
  const char *arm_names[3] = {"bf16", "fp8", "int8"};
  std::printf("prompt mix on 8-bit activations (GitHub #943): us a call, the lower of %d passes; products on one wave "
              "of min(rows, 1024) rows\n", passes);
  std::printf("%6s %6s %12s %14s %12s %12s %12s %12s %12s %14s\n", "rows", "arm", "mix us", "+inject us", "down us",
              "up us", "products us", "ref down us", "ref up us", "ref +inject us");
  std::vector<int> widths = {16, 512, 2048, 8192};
  if (only_rows > 0) widths = {only_rows};
  for (int rows : widths) {
    const int wave = std::min(rows, h8::kMaxRows);
    ninfer::DeviceArena scratch(fn::fn_hc_mix_scratch_bytes(g, rows) + (1u << 20));
    void *hidden = random_bf16(static_cast<std::size_t>(rows) * kWidth, 2.0F, 0x4C0U + rows);
    void *y = random_bf16(static_cast<std::size_t>(rows) * kHidden, 1.0F, 0x1E7U + rows);
    void *normed = random_bf16(static_cast<std::size_t>(wave) * kWidth, 2.0F, 0x2C0U + rows);
    void *act = random_bf16(static_cast<std::size_t>(wave) * kRank, 0.5F, 0x3C0U + rows);
    std::vector<uint8_t> code_host(static_cast<std::size_t>(wave) * kWidth);
    uint32_t seed = 0x51U;
    for (auto &c : code_host) {
      c = static_cast<uint8_t>(lcg(seed) >> 24);
      c = (c & 0x7F) == 0x7F ? static_cast<uint8_t>(c - 1) : c;
    }
    void *codes = upload_bytes(code_host.data(), code_host.size());
    std::vector<float> scale_host(static_cast<std::size_t>(wave) * kStreams, 0.01F);
    auto *scales = static_cast<float *>(upload_bytes(scale_host.data(), scale_host.size() * 4));
    std::vector<float> part_host(static_cast<std::size_t>(wave) * kStreams * kStreams, 0.5F);
    auto *part = static_cast<float *>(upload_bytes(part_host.data(), part_host.size() * 4));
    void *x = nullptr, *down_out = nullptr, *partials = nullptr;
    float *inj = nullptr;
    CUDA_OK(cudaMalloc(&x, static_cast<std::size_t>(rows) * kHidden * 2));
    CUDA_OK(cudaMalloc(&inj, static_cast<std::size_t>(rows) * kStreams * 4));
    CUDA_OK(cudaMalloc(&down_out, static_cast<std::size_t>(wave) * kRank * 2));
    CUDA_OK(cudaMalloc(&partials, h8::partial_bytes(wave, kRank)));
    std::vector<float> ones(static_cast<std::size_t>(rows) * kStreams, 1.0F);
    auto *inj_prev = static_cast<float *>(upload_bytes(ones.data(), ones.size() * 4));
    const int n = rows > 8 ? std::max(3, calls * 256 / std::max(rows, 256) / 8) : calls;
    double best[3][7];
    for (auto &a : best) for (double &v : a) v = 1e30;
    double variants[3][2];
    for (auto &a : variants) for (double &v : a) v = 1e30;
    int call = 0;
    for (int pass = 0; pass < passes; ++pass) {
      for (int a = 0; a < 3; ++a) {
        const PromptEightBit f = arms[a];
        best[a][0] = std::min(best[a][0], graph_us_per_call(n, replays, stream, [&] {
          const auto &set = w[static_cast<std::size_t>(call++ % sets)];
          return fn::fn_hc_mix(g, set, hidden, rows, x, inj, scratch, stream, 0, f) == 0;
        }));
        fn::PendingInject pending;
        pending.y = y;
        pending.inj = inj_prev;
        best[a][1] = std::min(best[a][1], graph_us_per_call(n, replays, stream, [&] {
          const auto &set = w[static_cast<std::size_t>(call++ % sets)];
          return fn::fn_hc_mix_after(g, set, pending, hidden, rows, x, inj, scratch, stream, 0, f) == 0;
        }));
        if (f != PromptEightBit::Off) {
          h8::set_reference(true);
          best[a][6] = std::min(best[a][6], graph_us_per_call(n, replays, stream, [&] {
            const auto &set = w[static_cast<std::size_t>(call++ % sets)];
            return fn::fn_hc_mix_after(g, set, pending, hidden, rows, x, inj, scratch, stream, 0, f) == 0;
          }));
          h8::set_reference(false);
        }
        const bool bf16_products = f == PromptEightBit::Off && wave >= 65 && fn::hc_prefill::here();
        if (f == PromptEightBit::Off && !bf16_products) continue;
        const auto down_call = [&](const fn::HcWeights &set, h8::PartialSum sum = h8::PartialSum::Auto) {
          if (f == PromptEightBit::Off) {
            fn::hc_prefill::launch_down(static_cast<const __nv_bfloat16 *>(normed), wave, kRank, kWidth,
                                        static_cast<const uint8_t *>(set.mix_down.data),
                                        static_cast<const __nv_bfloat16 *>(scales_of(set.mix_down.data, kRank, kWidth)),
                                        kStreams, static_cast<__nv_bfloat16 *>(down_out), stream);
            return cudaGetLastError() == cudaSuccess;
          }
          const bool int8 = f == PromptEightBit::Int8;
          h8::Down d;
          d.codes = static_cast<const uint8_t *>(codes);
          d.scales = scales;
          d.rows = wave;
          d.rank = kRank;
          d.width = kWidth;
          d.w_codes = static_cast<const uint8_t *>(int8 ? set.mix_down_int8 : set.mix_down.data);
          d.w_scales = int8 ? static_cast<const void *>(static_cast<const uint8_t *>(set.mix_down_int8) +
                                                        h8::int8_scales_offset(kRank, kWidth))
                            : scales_of(set.mix_down.data, kRank, kWidth);
          d.partials = static_cast<float *>(partials);
          d.act = static_cast<__nv_bfloat16 *>(down_out);
          d.partial_sum = sum;
          d.split = sum == h8::PartialSum::Cluster ? h8::kSegments : 0;
          return h8::launch_down(f, d, stream) && cudaGetLastError() == cudaSuccess;
        };
        const auto up_call = [&](const fn::HcWeights &set) {
          if (f == PromptEightBit::Off) {
            fn::hc_prefill::launch_up(static_cast<const __nv_bfloat16 *>(act), wave, kHidden, kRank,
                                      static_cast<const uint8_t *>(set.mix_up.data),
                                      static_cast<const __nv_bfloat16 *>(scales_of(set.mix_up.data, kWidth, kRank)),
                                      static_cast<const __nv_bfloat16 *>(normed), part, static_cast<__nv_bfloat16 *>(x),
                                      inj, stream);
            return cudaGetLastError() == cudaSuccess;
          }
          const bool int8 = f == PromptEightBit::Int8;
          h8::Up u;
          u.act = static_cast<const __nv_bfloat16 *>(act);
          u.rows = wave;
          u.hidden = kHidden;
          u.rank = kRank;
          u.w_codes = static_cast<const uint8_t *>(int8 ? set.mix_up_int8 : set.mix_up.data);
          u.w_scales = int8 ? static_cast<const void *>(static_cast<const uint8_t *>(set.mix_up_int8) +
                                                        h8::int8_scales_offset(kWidth, kRank))
                            : scales_of(set.mix_up.data, kWidth, kRank);
          u.normed = static_cast<const __nv_bfloat16 *>(normed);
          u.inject_part = part;
          u.x = static_cast<__nv_bfloat16 *>(x);
          u.inj = inj;
          return h8::launch_up(f, u, stream) && cudaGetLastError() == cudaSuccess;
        };
        const int k = std::max(calls, 8);
        best[a][2] = std::min(best[a][2], graph_us_per_call(k, replays, stream, [&] {
          return down_call(w[static_cast<std::size_t>(call++ % sets)]);
        }));
        best[a][3] = std::min(best[a][3], graph_us_per_call(k, replays, stream, [&] {
          return up_call(w[static_cast<std::size_t>(call++ % sets)]);
        }));
        if (f != PromptEightBit::Off) {
          h8::set_reference(true);
          best[a][4] = std::min(best[a][4], graph_us_per_call(k, replays, stream, [&] {
            return down_call(w[static_cast<std::size_t>(call++ % sets)]);
          }));
          best[a][5] = std::min(best[a][5], graph_us_per_call(k, replays, stream, [&] {
            return up_call(w[static_cast<std::size_t>(call++ % sets)]);
          }));
          h8::set_reference(false);
          // The down call's forms (#943): its split tiles' partials from global memory (the
          // device's split) and across clusters (a split of eight).
          for (int v = 0; v < 2; ++v) {
            const h8::PartialSum sum = v == 0 ? h8::PartialSum::Global : h8::PartialSum::Cluster;
            variants[a][v] = std::min(variants[a][v], graph_us_per_call(k, replays, stream, [&] {
              return down_call(w[static_cast<std::size_t>(call++ % sets)], sum);
            }));
          }
        }
      }
    }
    for (int a = 0; a < 3; ++a) {
      if (best[a][4] < 1e29) {
        std::printf("%6d %6s %12.2f %14.2f %12.2f %12.2f %12.2f %12.2f %12.2f %14.2f\n", rows, arm_names[a], best[a][0],
                    best[a][1], best[a][2], best[a][3], best[a][2] + best[a][3], best[a][4], best[a][5], best[a][6]);
      } else if (best[a][2] < 1e29) {
        std::printf("%6d %6s %12.2f %14.2f %12.2f %12.2f %12.2f\n", rows, arm_names[a], best[a][0], best[a][1],
                    best[a][2], best[a][3], best[a][2] + best[a][3]);
      } else {
        std::printf("%6d %6s %12.2f %14.2f %12s %12s %12s\n", rows, arm_names[a], best[a][0], best[a][1], "-", "-", "-");
      }
    }
    for (int a = 1; a < 3; ++a) {
      std::printf("%6d %6s down us by form: partials global %.2f, across clusters %.2f (wave %d rows)\n", rows,
                  arm_names[a], variants[a][0], variants[a][1], wave);
    }
    for (void *p : {hidden, y, normed, act, codes, static_cast<void *>(scales), static_cast<void *>(part), x,
                    static_cast<void *>(inj), down_out, partials, static_cast<void *>(inj_prev)}) {
      CUDA_OK(cudaFree(p));
    }
  }
  return 0;
}

// GitHub #958: the --stage table (above).
int stage_bench(const ignis::flash_next::Geometry &g, std::vector<ignis::flash_next::HcWeights> &w, int calls,
                int replays, int passes, int only_rows, int arms_mask, bool capture, cudaStream_t stream) {
  namespace fn = ignis::flash_next;
  namespace h8 = ignis::flash_next::hc_prompt8;
  using fn::PromptEightBit;
  const int sets = static_cast<int>(w.size());
  // The 8-bit products take Qwen4-35B-A3B's rank alone; at Flash-Next's an 8-bit arm is its BF16 route.
  const bool eight_here = kRank == 256;
  if (eight_here) {
    for (PromptEightBit f : {PromptEightBit::Fp8, PromptEightBit::Int8}) {
      if (!fn::fn_hc_prepare_eight_bit(f)) {
        std::fprintf(stderr, "the %s prompt products have no image on this device\n",
                     f == PromptEightBit::Int8 ? "INT8" : "FP8");
        return 1;
      }
    }
    for (auto &set : w) {
      void *down = nullptr, *up = nullptr;
      CUDA_OK(cudaMalloc(&down, h8::int8_bytes(kRank, kWidth)));
      CUDA_OK(cudaMalloc(&up, h8::int8_bytes(kWidth, kRank)));
      if (!h8::int8_weights(set.mix_down.data, kRank, kWidth, down, stream) ||
          !h8::int8_weights(set.mix_up.data, kWidth, kRank, up, stream, true)) {
        std::fprintf(stderr, "int8_weights refused the mix's shapes\n");
        return 1;
      }
      set.mix_down_int8 = down;
      set.mix_up_int8 = up;
    }
    CUDA_OK(cudaStreamSynchronize(stream));
  }
  const auto scales_of = [](const void *payload, int rows, int cols) {
    return static_cast<const void *>(static_cast<const uint8_t *>(payload) +
                                     (static_cast<std::size_t>(rows) * cols + 255) / 256 * 256);
  };
  const PromptEightBit arms[3] = {PromptEightBit::Fp8, PromptEightBit::Int8, PromptEightBit::Off};
  const char *arm_names[3] = {"fp8", "int8", "bf16"};
  const char *kinds[4] = {"mix", "+inject", "+combine", "flush"};
  std::vector<int> widths = {1024, 2048, 8192};
  if (only_rows > 0) widths = {only_rows};
  // GitHub #958, round 3: every operand a call reads cycles through kResiduals buffers (a graph holds as
  // many calls) -- the residual, and the pending inject's y and the MoE block's accumulator, shared-expert
  // output and x -- past the L2 as a chunk's are when its mix comes round again (the sublayer between two
  // mixes streams its own weights): between two reads of one buffer the seven other calls move 7 x 48 KiB a
  // row of them, 336 MiB at 1,024 rows, 3.5 times the RTX 5090's L2.
  constexpr int kResiduals = 8;
  // GitHub #958, round 4: the routes, each the plan's waves and down tile (round 3's), the up product's route
  // (hc_prompt8.h's set_up_form): 0 the default, round 3's (each up CTA quantizes its rows, inject_weight at the
  // first run's end); 1 that, inject_weight spread over the row tile's CTAs; 2 the down's codes, the 64-row up
  // tile; 3 the down's codes, the plan's up tile.
  constexpr int kRoutes = 4;
  const struct {
    h8::UpForm up;
    const char *name;
  } routes[kRoutes] = {{h8::UpForm::Auto, "round 3"},
                       {h8::UpForm::Bf16, "inject spread"},
                       {h8::UpForm::Codes64, "codes 64"},
                       {h8::UpForm::Codes, "codes, plan"}};
  const auto set_route = [&](int r) {
    fn::fn_hc_set_wave_plan();
    h8::set_down_form(h8::DownForm::Auto);
    h8::set_up_form(routes[r].up);
  };
  for (int rows : widths) {
    const int wave = std::min(rows, h8::kMaxRows);
    ninfer::DeviceArena scratch(fn::fn_hc_mix_scratch_bytes(g, rows) + (1u << 20));
    std::vector<void *> residuals(kResiduals), ys(kResiduals), cxs(kResiduals), accs(kResiduals);
    std::vector<float *> shareds(kResiduals);
    std::vector<float> shared_host(static_cast<std::size_t>(rows) * kHidden);
    for (int i = 0; i < kResiduals; ++i) {
      const auto at = static_cast<std::size_t>(i);
      residuals[at] = random_bf16(static_cast<std::size_t>(rows) * kWidth, 2.0F, 0x958U + 16 * i);
      ys[at] = random_bf16(static_cast<std::size_t>(rows) * kHidden, 1.0F, 0x1E7U + rows + 16 * i);
      cxs[at] = random_bf16(static_cast<std::size_t>(rows) * kHidden, 1.0F, 0x2E7U + rows + 16 * i);
      uint32_t seed = 0x4E7U + 16 * i;
      for (auto &v : shared_host) v = static_cast<float>(lcg(seed) >> 8) / 16777216.0F * 2.0F - 1.0F;
      shareds[at] = static_cast<float *>(upload_bytes(shared_host.data(), shared_host.size() * 4));
      CUDA_OK(cudaMalloc(&accs[at], static_cast<std::size_t>(rows) * kHidden * 8));
      CUDA_OK(cudaMemset(accs[at], 0, static_cast<std::size_t>(rows) * kHidden * 8));
    }
    void *w_gate = random_bf16(kHidden, 0.05F, 0x3E7U);
    void *x = nullptr;
    float *inj = nullptr;
    CUDA_OK(cudaMalloc(&x, static_cast<std::size_t>(rows) * kHidden * 2));
    CUDA_OK(cudaMalloc(&inj, static_cast<std::size_t>(rows) * kStreams * 4));
    std::vector<float> ones(static_cast<std::size_t>(rows) * kStreams, 1.0F);
    auto *inj_prev = static_cast<float *>(upload_bytes(ones.data(), ones.size() * 4));
    int call = 0;
    const auto mix_call = [&](int kind, PromptEightBit f) {
      const auto &set = w[static_cast<std::size_t>(call % sets)];
      const auto at = static_cast<std::size_t>(call % kResiduals);
      void *hidden = residuals[at];
      ++call;
      fn::PendingInject pending;
      if (kind > 0) {
        pending.y = ys[at];
        pending.inj = inj_prev;
      }
      if (kind >= 2) {
        pending.acc = static_cast<int64_t *>(accs[at]);
        pending.shared = shareds[at];
        pending.x = cxs[at];
        pending.w_gate = w_gate;
      }
      if (kind == 3) return fn::fn_hc_flush(g, pending, hidden, rows, stream) == 0;
      return kind == 0 ? fn::fn_hc_mix(g, set, hidden, rows, x, inj, scratch, stream, 0, f) == 0
                       : fn::fn_hc_mix_after(g, set, pending, hidden, rows, x, inj, scratch, stream, 0, f) == 0;
    };
    if (capture) {
      // One eager call of each kind and route, FP8 (and INT8 with --arms), for Nsight Compute: round 3's
      // route (the default) and the down's codes on the plan's up tile.
      for (int a = 0; a < 3; ++a) {
        if ((arms_mask >> a & 1) == 0) continue;
        for (int r : {0, kRoutes - 1}) {
          set_route(r);
          for (int kind = 0; kind < 3; ++kind) {
            if (!mix_call(kind, arms[a])) {
              std::fprintf(stderr, "a call failed: %s\n", fn::fn_last_error());
              return 1;
            }
            CUDA_OK(cudaStreamSynchronize(stream));
          }
        }
      }
      set_route(0);
      std::printf("captured calls at %d rows\n", rows);
    } else {
      std::printf("stage at %d rows (GitHub #958, round 4): us a call, the lower and the higher of %d passes, on each "
                  "route; the change against round 3's\n",
                  rows, passes);
      std::printf("%6s %6s %9s", "rows", "arm", "call");
      for (const auto &r : routes) std::printf(" %21s", r.name);
      std::printf("\n");
      const int n = std::max(kResiduals, calls * 256 / std::max(rows, 256) / 8);
      double lo[3][4][kRoutes], hi[3][4][kRoutes];
      for (auto &a : lo) for (auto &b : a) for (double &v : b) v = 1e30;
      for (auto &a : hi) for (auto &b : a) for (double &v : b) v = 0.0;
      for (int pass = 0; pass < passes; ++pass) {
        for (int a = 0; a < 3; ++a) {
          if ((arms_mask >> a & 1) == 0) continue;
          for (int kind = 0; kind < 4; ++kind) {
            // The flush (the combine and the inject on their own) is the same on every route.
            for (int r = 0; r < (kind == 3 ? 1 : kRoutes); ++r) {
              set_route(r);
              const double us = graph_us_per_call(n, replays, stream, [&] { return mix_call(kind, arms[a]); });
              lo[a][kind][r] = std::min(lo[a][kind][r], us);
              hi[a][kind][r] = std::max(hi[a][kind][r], us);
            }
          }
        }
      }
      set_route(0);
      for (int a = 0; a < 3; ++a) {
        if ((arms_mask >> a & 1) == 0) continue;
        for (int kind = 0; kind < 4; ++kind) {
          std::printf("%6d %6s %9s", rows, arm_names[a], kinds[kind]);
          for (int r = 0; r < (kind == 3 ? 1 : kRoutes); ++r) {
            std::printf(" %6.2f-%-7.2f %+6.1f%%", lo[a][kind][r], hi[a][kind][r], 100.0 * (lo[a][kind][r] / lo[a][kind][0] - 1.0));
          }
          std::printf("\n");
        }
        // A chunk's stage: 40 mixes after an inject, 38 after a combine, 2 plain, 2 flushes.
        std::printf("%6d %6s %9s", rows, arm_names[a], "chunk ms");
        for (int r = 0; r < kRoutes; ++r) {
          const double ms = (40 * lo[a][1][r] + 38 * lo[a][2][r] + 2 * lo[a][0][r] + 2 * lo[a][3][0]) / 1000.0;
          std::printf(" %14.3f %+6.1f%%", ms,
                      100.0 * (ms / ((40 * lo[a][1][0] + 38 * lo[a][2][0] + 2 * lo[a][0][0] + 2 * lo[a][3][0]) / 1000.0) - 1.0));
        }
        std::printf("\n");
      }
      // The down product alone on a wave of 1,024 and of 512 rows, each tile, without and with the up's codes
      // (GitHub #958, round 4), its codes as warm in the L2 as the norm leaves them, its weights over the sets.
      if (eight_here && rows == widths.front()) {
        for (int down_rows : {1024, 512}) {
          void *codes = random_bf16(static_cast<std::size_t>(down_rows) * kWidth / 2, 0.5F, 0xC0DEU);
          std::vector<float> scale_host(static_cast<std::size_t>(down_rows) * kStreams, 0.01F);
          auto *code_scales = static_cast<float *>(upload_bytes(scale_host.data(), scale_host.size() * 4));
          void *act_out = nullptr, *partials = nullptr;
          CUDA_OK(cudaMalloc(&act_out, static_cast<std::size_t>(down_rows) * kRank * 2));
          CUDA_OK(cudaMalloc(&partials, h8::partial_bytes(down_rows, kRank)));
          const h8::DownForm forms[3] = {h8::DownForm::Square, h8::DownForm::Wide128, h8::DownForm::Wide64};
          const char *form_names[6] = {"64 x 64",          "128 x 128",          "64 x 128",
                                       "64 x 64 + codes",  "128 x 128 + codes",  "64 x 128 + codes"};
          for (int a = 0; a < 2; ++a) {
            if ((arms_mask >> a & 1) == 0) continue;
            const bool int8 = arms[a] == PromptEightBit::Int8;
            double d_lo[6] = {1e30, 1e30, 1e30, 1e30, 1e30, 1e30}, d_hi[6] = {0, 0, 0, 0, 0, 0};
            for (int pass = 0; pass < passes; ++pass) {
              for (int form = 0; form < 6; ++form) {
                const double us = graph_us_per_call(std::max(calls, 8), replays, stream, [&] {
                  const auto &set = w[static_cast<std::size_t>(call % sets)];
                  ++call;
                  h8::Down d;
                  d.codes = static_cast<const uint8_t *>(codes);
                  d.scales = code_scales;
                  d.rows = down_rows;
                  d.rank = kRank;
                  d.width = kWidth;
                  d.w_codes = static_cast<const uint8_t *>(int8 ? set.mix_down_int8 : set.mix_down.data);
                  d.w_scales = int8 ? static_cast<const void *>(static_cast<const uint8_t *>(set.mix_down_int8) +
                                                                h8::int8_scales_offset(kRank, kWidth))
                                    : scales_of(set.mix_down.data, kRank, kWidth);
                  d.partials = static_cast<float *>(partials);
                  d.act = static_cast<__nv_bfloat16 *>(act_out);
                  d.form = forms[form % 3];
                  d.act_codes = form >= 3;
                  return h8::launch_down(arms[a], d, stream) && cudaGetLastError() == cudaSuccess;
                });
                d_lo[form] = std::min(d_lo[form], us);
                d_hi[form] = std::max(d_hi[form], us);
              }
            }
            for (int form = 0; form < 6; ++form) {
              std::printf("%6d %6s down alone on a wave of %d rows, %-18s %6.2f-%-7.2f\n", rows, arm_names[a], down_rows,
                          form_names[form], d_lo[form], d_hi[form]);
            }
          }
          for (void *p : {codes, static_cast<void *>(code_scales), act_out, partials}) CUDA_OK(cudaFree(p));
        }
      }
      // The up product alone on one wave, the normed rows read, half-tile runs, GitHub #958 round 4's forms:
      // round 3's (each CTA quantizes its rows, inject_weight at the first run's end), the down's codes on the
      // 64-row tile and on the 128-row one (codes of no NaN, a scale of 0.01 a row).
      if (eight_here) {
        void *act = random_bf16(static_cast<std::size_t>(wave) * kRank, 0.5F, 0x3C0U + rows);
        std::vector<uint8_t> coded_host(static_cast<std::size_t>(wave) * kRank * 2, 0);
        uint32_t code_seed = 0xC0DEU + rows;
        for (int t = 0; t < wave; ++t) {
          uint8_t *row = coded_host.data() + static_cast<std::size_t>(t) * kRank * 2;
          for (int k = 0; k < kRank; ++k) row[k] = static_cast<uint8_t>((lcg(code_seed) >> 8) & 0x37U);
          const float scale = 0.01F;
          std::memcpy(row + kRank, &scale, sizeof(scale));
        }
        void *coded = upload_bytes(coded_host.data(), coded_host.size());
        void *normed = random_bf16(static_cast<std::size_t>(wave) * kWidth, 2.0F, 0x2C0U + rows);
        std::vector<float> inv_host(static_cast<std::size_t>(wave) * kStreams, 0.7F);
        auto *inv_rms = static_cast<float *>(upload_bytes(inv_host.data(), inv_host.size() * 4));
        std::vector<float> part_host(static_cast<std::size_t>(wave) * kStreams * kStreams, 0.5F);
        auto *part = static_cast<float *>(upload_bytes(part_host.data(), part_host.size() * 4));
        const char *forms[3] = {"round 3", "codes, 64 rows", "codes, 128 rows"};
        for (int a = 0; a < 2; ++a) {
          if ((arms_mask >> a & 1) == 0) continue;
          const PromptEightBit f = arms[a];
          const bool int8 = f == PromptEightBit::Int8;
          double up_lo[3] = {1e30, 1e30, 1e30}, up_hi[3] = {0, 0, 0};
          for (int pass = 0; pass < passes; ++pass) {
            for (int form = 0; form < 3; ++form) {
              const double us = graph_us_per_call(std::max(calls, 8), replays, stream, [&] {
                const auto &set = w[static_cast<std::size_t>(call % sets)];
                ++call;
                h8::Up u;
                u.act = static_cast<const __nv_bfloat16 *>(form == 0 ? act : coded);
                u.act_codes = form > 0;
                u.tile_rows = form == 0 ? 0 : form == 1 ? 64 : 128;
                u.inject_tail = form == 0;
                u.rows = wave;
                u.hidden = kHidden;
                u.rank = kRank;
                u.w_codes = static_cast<const uint8_t *>(int8 ? set.mix_up_int8 : set.mix_up.data);
                u.w_scales = int8 ? static_cast<const void *>(static_cast<const uint8_t *>(set.mix_up_int8) +
                                                              h8::int8_scales_offset(kWidth, kRank))
                                  : scales_of(set.mix_up.data, kWidth, kRank);
                u.normed = static_cast<const __nv_bfloat16 *>(normed);
                u.inject_part = part;
                u.x = static_cast<__nv_bfloat16 *>(x);
                u.inj = inj;
                return h8::launch_up(f, u, stream) && cudaGetLastError() == cudaSuccess;
              });
              up_lo[form] = std::min(up_lo[form], us);
              up_hi[form] = std::max(up_hi[form], us);
            }
          }
          for (int form = 0; form < 3; ++form) {
            std::printf("%6d %6s up alone on a wave of %d rows, %-16s %6.2f-%-7.2f\n", rows, arm_names[a], wave,
                        forms[form], up_lo[form], up_hi[form]);
          }
        }
        for (void *p : {act, coded, normed, static_cast<void *>(inv_rms), static_cast<void *>(part)}) CUDA_OK(cudaFree(p));
      }
    }
    for (int i = 0; i < kResiduals; ++i) {
      const auto at = static_cast<std::size_t>(i);
      for (void *p : {residuals[at], ys[at], cxs[at], static_cast<void *>(shareds[at]), accs[at]}) CUDA_OK(cudaFree(p));
    }
    for (void *p : {w_gate, x, static_cast<void *>(inj), static_cast<void *>(inj_prev)}) CUDA_OK(cudaFree(p));
  }
  return 0;
}

}  // namespace

int main(int argc, char **argv) {
  int calls = 48;
  int replays = 20;
  int only_rows = 0;
  int sets = 24;
  int before_kb = 0;
  bool release = false;
  bool gemv = false;
  bool join = false;
  int passes = 2;
  bool prompt8 = false;
  bool stage = false;
  bool capture = false;
  bool beside = false;
  int arms_mask = 7;
  for (int i = 1; i + 1 < argc; i += 2) {
    if (std::strcmp(argv[i], "--calls") == 0) {
      calls = std::max(1, std::atoi(argv[i + 1]));
    } else if (std::strcmp(argv[i], "--replays") == 0) {
      replays = std::max(1, std::atoi(argv[i + 1]));
    } else if (std::strcmp(argv[i], "--sets") == 0) {
      sets = std::max(1, std::atoi(argv[i + 1]));
    } else if (std::strcmp(argv[i], "--rows") == 0) {
      only_rows = std::atoi(argv[i + 1]);
    } else if (std::strcmp(argv[i], "--fused") == 0) {
      ignis::flash_next::fn_hc_set_decode_fused(std::atoi(argv[i + 1]) != 0);
    } else if (std::strcmp(argv[i], "--fold") == 0) {
      ignis::flash_next::set_fused(ignis::flash_next::Fusion::Inject, std::atoi(argv[i + 1]) != 0);
    } else if (std::strcmp(argv[i], "--before") == 0) {
      before_kb = std::max(0, std::atoi(argv[i + 1]));
    } else if (std::strcmp(argv[i], "--release") == 0) {
      release = std::atoi(argv[i + 1]) != 0;
    } else if (std::strcmp(argv[i], "--prefill") == 0) {
      ignis::flash_next::fn_hc_set_prefill_fused(std::atoi(argv[i + 1]) != 0);
    } else if (std::strcmp(argv[i], "--gemv") == 0) {
      gemv = std::atoi(argv[i + 1]) != 0;
    } else if (std::strcmp(argv[i], "--join") == 0) {
      join = std::atoi(argv[i + 1]) != 0;
    } else if (std::strcmp(argv[i], "--passes") == 0) {
      passes = std::max(1, std::atoi(argv[i + 1]));
    } else if (std::strcmp(argv[i], "--prompt8") == 0) {
      prompt8 = std::atoi(argv[i + 1]) != 0;
    } else if (std::strcmp(argv[i], "--stage") == 0) {
      stage = std::atoi(argv[i + 1]) != 0;
    } else if (std::strcmp(argv[i], "--capture") == 0) {
      capture = std::atoi(argv[i + 1]) != 0;
    } else if (std::strcmp(argv[i], "--copies") == 0) {
      beside = std::atoi(argv[i + 1]) != 0;
    } else if (std::strcmp(argv[i], "--arms") == 0) {
      arms_mask = std::atoi(argv[i + 1]) & 7;
    }
  }
  // ignis_moe_prepare prepares the FP8 linear too; the unfolded combine needs the MoE ops'.
  if (ignis_moe_prepare(&kGeometry) != 0) {
    std::fprintf(stderr, "ignis_moe_prepare: %s\n", ignis_moe_last_error());
    return 1;
  }
  ignis::flash_next::fn_hc_prepare(beside);
  ignis::flash_next::Geometry g;
  g.streams = kStreams;
  g.hidden = kHidden;
  g.hc_rank = kRank;
  g.rms_norm_eps = 1e-6F;
  std::vector<ignis::flash_next::HcWeights> w(static_cast<std::size_t>(sets));
  for (int i = 0; i < sets; ++i) {
    const auto seed = static_cast<uint32_t>(16 * i);
    auto &set = w[static_cast<std::size_t>(i)];
    set.hc_norm = random_bf16(kWidth, 0.2F, seed + 1);
    set.mix_down = {random_fp8(kRank, kWidth, seed + 2), kRank, kWidth, ignis::flash_next::WeightFormat::Fp8RowScale};
    set.mix_up = {random_fp8(kWidth, kRank, seed + 3), kWidth, kRank, ignis::flash_next::WeightFormat::Fp8RowScale};
    set.block_inject = random_bf16(static_cast<std::size_t>(kStreams) * kWidth, 0.02F, seed + 4);
  }

  cudaStream_t stream = nullptr;
  CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  std::printf("HC mix, 4 x %d streams, rank %d, FP8 mix_down/mix_up; %d calls per graph over %d weight sets\n", kHidden,
              kRank, calls, sets);
  const std::unique_ptr<CopiesBeside> copies = beside ? std::make_unique<CopiesBeside>() : nullptr;
  if (beside) std::printf("beside the expert residency's copies\n");
  if (prompt8) {
    const int rc = prompt8_bench(g, w, calls, replays, passes, only_rows, stream);
    CUDA_OK(cudaStreamDestroy(stream));
    return rc;
  }
  if (stage) {
    const int rc = stage_bench(g, w, calls, replays, passes, only_rows, arms_mask, capture, stream);
    CUDA_OK(cudaStreamDestroy(stream));
    return rc;
  }
  if (gemv) {
    // o_proj: [hidden][heads * 256], 16 heads on Qwen4-35B-A3B, 24 on Flash-Next.
    const int o_cols = (kHidden == 2048 ? 16 : 24) * 256;
    std::vector<void *> o_proj(static_cast<std::size_t>(sets));
    for (int i = 0; i < sets; ++i) {
      o_proj[static_cast<std::size_t>(i)] = random_fp8(kHidden, o_cols, static_cast<uint32_t>(16 * i + 5));
    }
    cudaStream_t side = nullptr;
    cudaEvent_t fork = nullptr, joined = nullptr;
    uint32_t *side_out = nullptr;
    CUDA_OK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    CUDA_OK(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming));
    CUDA_OK(cudaEventCreateWithFlags(&joined, cudaEventDisableTiming));
    CUDA_OK(cudaMalloc(&side_out, 32 * 4));
    std::printf("o_proj [%d][%d] before each mix with its inject pending%s; us a call, the lower of %d passes\n",
                kHidden, o_cols, join ? ", a branch forked before it and joined after it" : "", passes);
    std::printf("%6s %12s %12s\n", "rows", "o_proj us", "chain us");
    for (int rows = 1; rows <= 8; ++rows) {
      if (only_rows > 0 && rows != only_rows) {
        continue;
      }
      ninfer::DeviceArena scratch(ignis::flash_next::fn_hc_mix_scratch_bytes(g, rows) + (1u << 20));
      void *hidden = random_bf16(static_cast<std::size_t>(rows) * kWidth, 2.0F, 0x4C0U + rows);
      void *attn = random_bf16(static_cast<std::size_t>(rows) * o_cols, 1.0F, 0x5C0U + rows);
      void *x = nullptr;
      void *y = nullptr;
      float *inj = nullptr;
      CUDA_OK(cudaMalloc(&x, static_cast<std::size_t>(rows) * kHidden * 2));
      CUDA_OK(cudaMalloc(&y, static_cast<std::size_t>(rows) * kHidden * 2));
      CUDA_OK(cudaMalloc(&inj, static_cast<std::size_t>(rows) * kStreams * 4));
      std::vector<float> ones(static_cast<std::size_t>(rows) * kStreams, 1.0F);
      auto *inj_prev = static_cast<float *>(upload_bytes(ones.data(), ones.size() * 4));
      int call = 0;
      const auto o_proj_call = [&](int at) {
        if (join && (cudaEventRecord(fork, stream) != cudaSuccess || cudaStreamWaitEvent(side, fork, 0) != cudaSuccess)) {
          return false;
        }
        if (join) {
          side_kernel<<<1, 32, 0, side>>>(side_out);
          if (cudaEventRecord(joined, side) != cudaSuccess) {
            return false;
          }
        }
        const bool ok = ignis_fp8_linear(o_proj[static_cast<std::size_t>(at % sets)], static_cast<uint32_t>(kHidden),
                                         static_cast<uint32_t>(o_cols), attn, static_cast<uint32_t>(rows), y, 0,
                                         stream) == 0;
        return ok && (!join || cudaStreamWaitEvent(stream, joined, 0) == cudaSuccess);
      };
      ignis::flash_next::PendingInject pending;
      pending.y = y;
      pending.inj = inj_prev;
      double alone = 1e30, chain = 1e30;
      for (int pass = 0; pass < passes; ++pass) {
        alone = std::min(alone, graph_us_per_call(calls, replays, stream, [&] { return o_proj_call(call++); }));
        chain = std::min(chain, graph_us_per_call(calls, replays, stream, [&] {
          const auto &set = w[static_cast<std::size_t>(call % sets)];
          return o_proj_call(call++) &&
                 ignis::flash_next::fn_hc_mix_after(g, set, pending, hidden, rows, x, inj, scratch, stream) == 0;
        }));
      }
      std::printf("%6d %12.2f %12.2f\n", rows, alone, chain);
      CUDA_OK(cudaFree(hidden));
      CUDA_OK(cudaFree(attn));
      CUDA_OK(cudaFree(x));
      CUDA_OK(cudaFree(y));
      CUDA_OK(cudaFree(inj));
      CUDA_OK(cudaFree(inj_prev));
    }
    for (void *p : o_proj) {
      CUDA_OK(cudaFree(p));
    }
    CUDA_OK(cudaFree(side_out));
    CUDA_OK(cudaEventDestroy(fork));
    CUDA_OK(cudaEventDestroy(joined));
    CUDA_OK(cudaStreamDestroy(side));
    CUDA_OK(cudaStreamDestroy(stream));
    return 0;
  }
  // The kernel before each call: its bytes cycle through a buffer of `sets` of them, past the L2
  // as the calls' weights are.
  Before before;
  void *before_in = nullptr;
  if (before_kb > 0) {
    int sms = 0;
    CUDA_OK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    before.words = static_cast<std::size_t>(before_kb) * 1024 / 16;
    before.blocks = 2 * sms;
    before.release = release;
    CUDA_OK(cudaMalloc(&before_in, before.words * 16 * sets));
    CUDA_OK(cudaMemset(before_in, 0x5A, before.words * 16 * sets));
    CUDA_OK(cudaMalloc(&before.out, static_cast<std::size_t>(before.blocks) * 256 * 4));
    int call = 0;
    const double alone = graph_us_per_call(calls, replays, stream, [&] {
      Before one = before;
      one.in = static_cast<const uint4 *>(before_in) + static_cast<std::size_t>(call++ % sets) * before.words;
      return one.launch(stream);
    });
    std::printf("a %d KB kernel before each call (%s its dependents at its start): %.2f us alone\n", before_kb,
                release ? "releasing" : "not releasing", alone);
  }
  const auto ahead = [&](int at) {
    Before one = before;
    one.in = static_cast<const uint4 *>(before_in) + static_cast<std::size_t>(at % sets) * before.words;
    return one.launch(stream);
  };
  std::printf("%6s %12s %12s %12s %14s %12s %12s\n", "rows", "mix us", "final us", "inject us", "mix us / row",
              "+inject us", "+combine us");
  std::vector<int> widths = {1, 2, 3, 4, 5, 6, 7, 8, 256, 2048};
  if (only_rows > 0) {
    widths = {only_rows};
  }
  for (int rows : widths) {
    ninfer::DeviceArena scratch(ignis::flash_next::fn_hc_mix_scratch_bytes(g, rows) + (1u << 20));
    void *hidden = random_bf16(static_cast<std::size_t>(rows) * kWidth, 2.0F, 0x4C0U + rows);
    void *x = nullptr;
    void *y = random_bf16(static_cast<std::size_t>(rows) * kHidden, 1.0F, 0x1E7U + rows);
    float *inj = nullptr;
    CUDA_OK(cudaMalloc(&x, static_cast<std::size_t>(rows) * kHidden * 2));
    CUDA_OK(cudaMalloc(&inj, static_cast<std::size_t>(rows) * kStreams * 4));
    const int n = rows > 8 ? std::max(1, calls / 8) : calls;
    int call = 0;
    const double mix = graph_us_per_call(n, replays, stream, [&] {
      const auto &set = w[static_cast<std::size_t>(call % sets)];
      return ahead(call++) && ignis::flash_next::fn_hc_mix(g, set, hidden, rows, x, inj, scratch, stream) == 0;
    });
    const double fin = graph_us_per_call(n, replays, stream, [&] {
      auto set = w[static_cast<std::size_t>(call % sets)];
      set.block_inject = nullptr;
      return ahead(call++) && ignis::flash_next::fn_hc_mix(g, set, hidden, rows, x, nullptr, scratch, stream) == 0;
    });
    const double inject = graph_us_per_call(n, replays, stream, [&] {
      return ignis::flash_next::fn_hc_inject(g, y, inj, rows, hidden, stream) == 0;
    });
    // The mix with the previous sublayer's inject pending, and with the MoE combine too: its
    // operands at decode shapes (the accumulator is zeroed by the first call; the timing does not
    // depend on its values), the pending injection weights apart from the mix's own.
    double after[2] = {0.0, 0.0};
    {
      std::vector<float> ones(static_cast<std::size_t>(rows) * kStreams, 1.0F);
      auto *inj_prev = static_cast<float *>(upload_bytes(ones.data(), ones.size() * 4));
      void *acc = nullptr;
      CUDA_OK(cudaMalloc(&acc, static_cast<std::size_t>(rows) * kHidden * 8));
      CUDA_OK(cudaMemset(acc, 0, static_cast<std::size_t>(rows) * kHidden * 8));
      std::vector<float> zeros(static_cast<std::size_t>(rows) * kHidden, 0.0F);
      auto *shared = static_cast<float *>(upload_bytes(zeros.data(), zeros.size() * 4));
      void *cx = random_bf16(static_cast<std::size_t>(rows) * kHidden, 1.0F, 0x2E7U + rows);
      void *gate = random_bf16(kHidden, 0.05F, 0x3E7U);
      for (int combine = 0; combine < 2; ++combine) {
        ignis::flash_next::PendingInject pending;
        pending.y = y;
        pending.inj = inj_prev;
        if (combine == 1) {
          pending.acc = static_cast<int64_t *>(acc);
          pending.shared = shared;
          pending.x = cx;
          pending.w_gate = gate;
        }
        after[combine] = graph_us_per_call(n, replays, stream, [&] {
          const auto &set = w[static_cast<std::size_t>(call % sets)];
          return ahead(call++) &&
                 ignis::flash_next::fn_hc_mix_after(g, set, pending, hidden, rows, x, inj, scratch, stream) == 0;
        });
      }
      CUDA_OK(cudaFree(inj_prev));
      CUDA_OK(cudaFree(acc));
      CUDA_OK(cudaFree(shared));
      CUDA_OK(cudaFree(cx));
      CUDA_OK(cudaFree(gate));
    }
    std::printf("%6d %12.2f %12.2f %12.2f %14.3f %12.2f %12.2f\n", rows, mix, fin, inject, mix / rows, after[0],
                after[1]);
    CUDA_OK(cudaFree(hidden));
    CUDA_OK(cudaFree(x));
    CUDA_OK(cudaFree(y));
    CUDA_OK(cudaFree(inj));
  }
  if (before_in != nullptr) {
    CUDA_OK(cudaFree(before_in));
    CUDA_OK(cudaFree(before.out));
  }
  CUDA_OK(cudaStreamDestroy(stream));
  return 0;
}
