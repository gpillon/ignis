// The GDN prefill on our full-rate kernels against the vendored chunked kernels, per call and per
// prompt -- OURS (GitHub #514, spec #503; kernel/src/gdn_prefill.h). A tool, NOT a CTest: timing
// wants the card to itself (make gpu-status first).
//
// For each model's shape (--models, default 27b; GitHub #933: flash-next and qwen4 too) and chunk
// width T (--tokens, default 2048,4096,8192) it times, on one stream with CUDA events, best of
// --reps rounds of --inner calls, the GDN recurrence of one layer (16 q/k heads and 48 value heads
// of 128, the 27B's and Flash-Next's; 32 value heads, Qwen4-35B-A3B's) both ways, the state in
// place as the layer body runs it:
//   vendored  ninfer::ops::gated_delta_net with normalize_qk (l2norm, the three chunked kernels,
//             the recurrent kernel over a remainder);
//   ours      ignis::gdn_prefill::chunked (the prepare and the recurrence) in the model's form of
//             the prepare's products (the 27B's CUDA cores, the others' tensor cores), its warps
//             per CTA printed; with --warps (e.g. 2,4,8) also at each of those warps per CTA, the
//             same bits, to read the device's own choice against the others.
// Then a prompt's GDN layers (48 on the 27B, 36 on Flash-Next, 30 on Qwen4-35B-A3B) at --prompts
// (default 8192,65536) tokens in chunks of T: the whole chunks' calls plus the remainder's, times
// the layers, both ways and their ratio.
//
//   ignis_kernel_gdn_prefill_bench [--models 27b,flash-next,qwen4] [--tokens 2048,4096,8192]
//       [--prompts 8192,65536] [--warps 2,4,8] [--reps 5] [--inner 10]

#include "gdn_prefill.h"
#include "moe_fixture.h"

#include "ninfer/ops/gated_delta_net.h"

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <tuple>
#include <vector>

using namespace moe_test;

namespace {

constexpr int32_t kQkHeads = 16, kDim = 128;
const float kScale = 1.0f / std::sqrt(static_cast<float>(kDim));

// A model's GDN shape: its value heads and its GDN layers.
struct Model {
  const char *name;
  int32_t value_heads;
  int32_t layers;
  ignis::gdn_prefill::Products products;
};
constexpr Model kModels[] = {{"27b", 48, 48, ignis::gdn_prefill::Products::CudaCores},
                             {"flash-next", 48, 36, ignis::gdn_prefill::Products::TensorCores},
                             {"qwen4", 32, 30, ignis::gdn_prefill::Products::TensorCores}};

std::vector<std::string> name_list(const char *arg) {
  std::vector<std::string> out;
  std::string cur;
  for (const char *p = arg;; ++p) {
    if (*p == ',' || *p == '\0') {
      if (!cur.empty()) out.push_back(cur);
      cur.clear();
      if (*p == '\0') break;
    } else {
      cur += *p;
    }
  }
  return out;
}

std::vector<int32_t> int_list(const char *arg) {
  std::vector<int32_t> out;
  for (const char *p = arg; *p != '\0';) {
    out.push_back(static_cast<int32_t>(std::strtol(p, const_cast<char **>(&p), 10)));
    if (*p == ',') ++p;
  }
  return out;
}

struct Buffers {
  DeviceBytes q, k, v, g, beta, out, state, workspace;
  Buffers(int32_t T, int32_t value_heads)
      : q(static_cast<std::size_t>(T) * kQkHeads * kDim * 2), k(q.bytes), v(static_cast<std::size_t>(T) * value_heads * kDim * 2),
        g(static_cast<std::size_t>(T) * value_heads * 4), beta(g.bytes), out(v.bytes),
        state(static_cast<std::size_t>(kDim) * kDim * value_heads * 4),
        workspace(ignis::gdn_prefill::workspace_bytes(kQkHeads, value_heads, T)) {
    std::vector<uint16_t> qk(static_cast<std::size_t>(T) * kQkHeads * kDim), vv(static_cast<std::size_t>(T) * value_heads * kDim);
    for (std::size_t i = 0; i < qk.size(); ++i) qk[i] = f32_to_bf16(hash_uniform(1, i, 1.0f));
    upload(q, qk);
    for (std::size_t i = 0; i < qk.size(); ++i) qk[i] = f32_to_bf16(hash_uniform(2, i, 1.0f));
    upload(k, qk);
    for (std::size_t i = 0; i < vv.size(); ++i) vv[i] = f32_to_bf16(hash_uniform(3, i, 2.0f));
    upload(v, vv);
    std::vector<float> gg(static_cast<std::size_t>(T) * value_heads), bb(gg.size());
    for (std::size_t i = 0; i < gg.size(); ++i) {
      gg[i] = -0.05f - 0.05f * hash_uniform(4, i, 1.0f);
      bb[i] = 0.5f + 0.4f * hash_uniform(5, i, 1.0f);
    }
    upload(g, gg);
    upload(beta, bb);
    MOE_CUDA(cudaMemset(state.p, 0, state.bytes));
  }
};

template <typename F> double best_ms(F &&call, int reps, int inner, cudaStream_t stream) {
  cudaEvent_t a, b;
  MOE_CUDA(cudaEventCreate(&a));
  MOE_CUDA(cudaEventCreate(&b));
  call();
  MOE_CUDA(cudaStreamSynchronize(stream));
  double best = 1e30;
  for (int r = 0; r < reps; ++r) {
    MOE_CUDA(cudaEventRecord(a, stream));
    for (int i = 0; i < inner; ++i) call();
    MOE_CUDA(cudaEventRecord(b, stream));
    MOE_CUDA(cudaEventSynchronize(b));
    float ms = 0.0f;
    MOE_CUDA(cudaEventElapsedTime(&ms, a, b));
    best = std::min(best, static_cast<double>(ms) / inner);
  }
  MOE_CUDA(cudaEventDestroy(a));
  MOE_CUDA(cudaEventDestroy(b));
  return best;
}

struct Timing {
  double vendored = 0.0, ours = 0.0;
  std::map<int32_t, double> ours_at;  // ours at each --warps
};

Timing time_call(int32_t T, int32_t value_heads, ignis::gdn_prefill::Products products,
                 const std::vector<int32_t> &warps, int reps, int inner, ninfer::DeviceArena &arena,
                 cudaStream_t stream) {
  Buffers b(T, value_heads);
  ninfer::Tensor q(b.q.p, ninfer::DType::BF16, {kDim, kQkHeads, T, 1});
  ninfer::Tensor k(b.k.p, ninfer::DType::BF16, {kDim, kQkHeads, T, 1});
  ninfer::Tensor v(b.v.p, ninfer::DType::BF16, {kDim, value_heads, T, 1});
  ninfer::Tensor g(b.g.p, ninfer::DType::FP32, {value_heads, T, 1, 1});
  ninfer::Tensor beta(b.beta.p, ninfer::DType::FP32, {value_heads, T, 1, 1});
  ninfer::Tensor out(b.out.p, ninfer::DType::BF16, {kDim, value_heads, T, 1});
  ninfer::Tensor state(b.state.p, ninfer::DType::FP32, {kDim, kDim, value_heads, 1});
  Timing t;
  t.vendored = best_ms(
      [&] { ninfer::ops::gated_delta_net(q, k, v, g, beta, kScale, /*normalize_qk=*/true, arena, state, state, out, stream); },
      reps, inner, stream);
  t.ours = best_ms(
      [&] {
        ignis::gdn_prefill::chunked(q, k, v, g, beta, kScale, state, state, out, b.workspace.p, b.workspace.bytes,
                                    stream, 0, products);
      },
      reps, inner, stream);
  for (const int32_t w : warps) {
    t.ours_at[w] = best_ms(
        [&] {
          ignis::gdn_prefill::chunked(q, k, v, g, beta, kScale, state, state, out, b.workspace.p, b.workspace.bytes,
                                      stream, w, products);
        },
        reps, inner, stream);
  }
  return t;
}

} // namespace

int main(int argc, char **argv) {
  std::vector<int32_t> tokens = {2048, 4096, 8192}, prompts = {8192, 65536}, warps;
  std::vector<std::string> models = {"27b"};
  int reps = 5, inner = 10;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string flag = argv[i];
    if (flag == "--tokens") tokens = int_list(argv[i + 1]);
    else if (flag == "--prompts") prompts = int_list(argv[i + 1]);
    else if (flag == "--warps") warps = int_list(argv[i + 1]);
    else if (flag == "--models") models = name_list(argv[i + 1]);
    else if (flag == "--reps") reps = std::atoi(argv[i + 1]);
    else if (flag == "--inner") inner = std::atoi(argv[i + 1]);
  }
  int device = 0;
  MOE_CUDA(cudaGetDevice(&device));
  cudaDeviceProp prop{};
  MOE_CUDA(cudaGetDeviceProperties(&prop, device));
  cudaStream_t stream = nullptr;
  MOE_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  const int32_t widest = *std::max_element(tokens.begin(), tokens.end());
  ninfer::DeviceArena arena(
      ninfer::ops::gated_delta_net_workspace_capacity_bytes(kQkHeads, 48, /*normalize_qk=*/true, 1, widest));
  std::printf("gdn_prefill bench: %s, sm_%d%d, %d SMs\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
  // Per (value heads, form, T): one layer's call, shared by the models of one shape and form.
  std::map<std::tuple<int32_t, int, int32_t>, Timing> per_call;
  for (const std::string &name : models) {
    const Model *m = nullptr;
    for (const Model &known : kModels) m = name == known.name ? &known : m;
    if (m == nullptr) {
      std::fprintf(stderr, "unknown model %s (27b, flash-next or qwen4)\n", name.c_str());
      return EXIT_FAILURE;
    }
    const auto timing = [&](int32_t T) -> Timing {
      const auto key = std::make_tuple(m->value_heads, static_cast<int>(m->products), T);
      auto it = per_call.find(key);
      if (it == per_call.end()) {
        it = per_call.emplace(key, time_call(T, m->value_heads, m->products, warps, reps, inner, arena, stream)).first;
      }
      return it->second;
    };
    std::printf("\n%s: 16 q/k heads, %d value heads of 128, %d GDN layers; ours runs %d warps per CTA, its prepare's "
                "products on the %s\n",
                m->name, m->value_heads, m->layers, ignis::gdn_prefill::recurrence_warps(m->value_heads),
                m->products == ignis::gdn_prefill::Products::TensorCores ? "tensor cores" : "CUDA cores");
    std::printf("%8s %14s %14s %8s", "T", "vendored ms", "ours ms", "ratio");
    for (const int32_t w : warps) std::printf("  ours@%dw ms", w);
    std::printf("\n");
    for (const int32_t T : tokens) {
      const Timing t = timing(T);
      std::printf("%8d %14.4f %14.4f %8.2f", T, t.vendored, t.ours, t.vendored / t.ours);
      for (const int32_t w : warps) std::printf(" %11.4f", t.ours_at.at(w));
      std::printf("\n");
    }
    std::printf("%d GDN layers per prompt (chunks of T, the remainder last):\n", m->layers);
    std::printf("%8s %8s %14s %14s %8s\n", "prompt", "T", "vendored ms", "ours ms", "ratio");
    for (const int32_t P : prompts) {
      for (const int32_t T : tokens) {
        const int32_t whole = P / T, rest = P % T;
        Timing sum;
        const Timing w = timing(T);
        sum.vendored = whole * w.vendored;
        sum.ours = whole * w.ours;
        if (rest > 0) {
          const Timing r = timing(rest);
          sum.vendored += r.vendored;
          // The layer body sends a remainder under kMinTokens to the vendored op either way.
          sum.ours += rest < ignis::gdn_prefill::kMinTokens ? r.vendored : r.ours;
        }
        std::printf("%8d %8d %14.3f %14.3f %8.2f\n", P, T, m->layers * sum.vendored, m->layers * sum.ours,
                    sum.vendored / sum.ours);
      }
    }
  }
  MOE_CUDA(cudaStreamDestroy(stream));
  return EXIT_SUCCESS;
}
