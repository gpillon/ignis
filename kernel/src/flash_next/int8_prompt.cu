// ignis kernel leaf -- Qwen4-35B-A3B's dense prompt products INT8 by INT8 (GitHub #942, spec #937;
// OURS; int8_prompt.h): the load's INT8 copies of the matrices whose prompt calls take 8-bit
// activations, and the shared expert's products on them. The products are the dense prefill's
// row-scale ops (ignis_dense_prefill.h): the 27B's integer GEMM on RTX 30 and RTX 40 (ADR 0080),
// its main loop and tile plan, with a per-row weight scale and a per-token activation scale.

#include "int8_prompt.h"

#include "hc_prompt8.h"
#include "ignis_dense_prefill.h"
#include "ignis_f6_linear.h"
#include "ignis_fp8_linear.h"

#include <cuda_bf16.h>

#include <string>

namespace ignis::flash_next {

namespace {

std::size_t up256(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

// The five matrices of a layer, in the copies' order.
template <class L, class F> void each_linear(L &layer, F &&f) {
  if (layer.attention) {
    f(layer.qsa.q_proj);
    f(layer.qsa.o_proj);
  } else {
    f(layer.gdn.in_proj_qkv);
    f(layer.gdn.in_proj_z);
    f(layer.gdn.out_proj);
  }
}

// Whether a matrix takes a copy: an FP8 row-scale one, or its six-bit form, that
// takes_fp8_activations takes past the GEMV's rows (its outputs), at a shape the GEMM runs.
bool copies(const Linear &l) {
  return (l.format == WeightFormat::Fp8RowScale || l.format == WeightFormat::F6RowScale) &&
         l.rows >= kFp8ActivationsMinOutputs &&
         ignis_dense_rowscale_weight_bytes(static_cast<uint32_t>(l.cols), static_cast<uint32_t>(l.rows)) != 0;
}

std::size_t copy_bytes(int32_t rows, int32_t cols) {
  return ignis_dense_rowscale_weight_bytes(static_cast<uint32_t>(cols), static_cast<uint32_t>(rows));
}

// GitHub #943: the mixes that take INT8 copies, in the copies' order: each layer's attention and MLP
// mixes (the final mixer, before the output head, keeps BF16 activations), and one copy's bytes.
template <class W, class F> void each_mix(W &w, F &&f) {
  for (auto &layer : w.layers) {
    f(layer.attn_hc);
    f(layer.mlp_hc);
  }
}

bool mix_copies(const HcWeights &m) {
  return m.mix_down.format == WeightFormat::Fp8RowScale && m.mix_up.format == WeightFormat::Fp8RowScale;
}

std::size_t mix_bytes(const Linear &l) { return up256(hc_prompt8::int8_bytes(l.rows, l.cols)); }

// The workspace's regions, in order; GitHub #942's lever: last, the split's workspace both GEMMs
// use in turn (ignis_dense_rowscale_split_bytes).
struct SharedRegions {
  std::size_t x, gate, up, h, split, total;
};

SharedRegions shared_regions(int32_t rows, int32_t hidden, int32_t intermediate) {
  const auto r = static_cast<uint32_t>(rows);
  SharedRegions out{};
  out.x = 0;
  out.gate = out.x + ignis_dense_rowscale_activation_bytes(static_cast<uint32_t>(hidden), r);
  out.up = out.gate + up256(static_cast<std::size_t>(rows) * static_cast<std::size_t>(intermediate) * sizeof(float));
  out.h = out.up + up256(static_cast<std::size_t>(rows) * static_cast<std::size_t>(intermediate) * sizeof(float));
  out.split = out.h + ignis_dense_rowscale_activation_bytes(static_cast<uint32_t>(intermediate), r);
  out.total = out.split + ignis_dense_rowscale_split_bytes();
  return out;
}

// h[i] = BF16(silu(gate[i]) * up[i]), silu(v) = v / (1 + e^-v): the FP8 route's SwiGLU of the fp32
// products (fp8_gemm_kernel.cuh's swiglu_value, in its gate and up product's epilogue), on the CUDA cores.
__global__ void swiglu_int8_kernel(const float *__restrict__ gate, const float *__restrict__ up,
                                   __nv_bfloat16 *__restrict__ h, std::size_t count) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float g = gate[i];
  h[i] = __float2bfloat16_rn(g / (1.0f + expf(-g)) * up[i]);
}

}  // namespace

std::size_t int8_copy_bytes(const Weights &w, int32_t hidden, int32_t shared_intermediate, bool dense, bool shared,
                            bool mixes) {
  std::size_t total = 0;
  for (const LayerWeights &layer : w.layers) {
    if (dense) {
      each_linear(layer, [&](const Linear &l) {
        if (copies(l)) total += copy_bytes(l.rows, l.cols);
      });
    }
    if (shared) total += copy_bytes(2 * shared_intermediate, hidden) + copy_bytes(hidden, shared_intermediate);
  }
  if (mixes) {
    each_mix(w, [&](const HcWeights &m) {
      if (mix_copies(m)) total += mix_bytes(m.mix_down) + mix_bytes(m.mix_up);
    });
  }
  return total;
}

int32_t make_int8_copies(Weights &w, int32_t hidden, int32_t shared_intermediate, bool dense, bool shared, bool mixes,
                         void *base, std::size_t bytes, cudaStream_t stream, std::string *error) {
  const std::size_t want = int8_copy_bytes(w, hidden, shared_intermediate, dense, shared, mixes);
  if (bytes != want || base == nullptr) {
    *error = "the INT8 copies take " + std::to_string(want) + " bytes, " + std::to_string(bytes) + " given";
    return -1;
  }
  auto *at = static_cast<char *>(base);
  // A matrix's FP8 codes: its own, or its six-bit form's staged as E4M3 at `stage` (GitHub #957: or
  // where the load staged them once, `staged`).
  const auto codes_of = [&](const void *data, bool six_bit, void *stage, const void *staged, int32_t rows, int32_t cols,
                            const void **out) -> bool {
    if (!six_bit || staged != nullptr) {
      *out = six_bit ? staged : data;
      return true;
    }
    if (stage == nullptr ||
        ignis_f6_to_fp8(data, static_cast<uint32_t>(rows), static_cast<uint32_t>(cols), stage, stream) != 0) {
      *error = std::string("a six-bit matrix's E4M3 codes for its INT8 copy: ") +
               (stage == nullptr ? "it has no stage" : ignis_f6_linear_last_error());
      return false;
    }
    *out = stage;
    return true;
  };
  const auto convert = [&](const void *payload, int32_t rows, int32_t cols, void *dense, int32_t out, int32_t row0) {
    if (ignis_dense_rowscale_convert(payload, static_cast<uint32_t>(rows), static_cast<uint32_t>(cols), dense,
                                     static_cast<uint32_t>(out), static_cast<uint32_t>(row0), stream) != 0) {
      *error = std::string("the INT8 copy of a [") + std::to_string(rows) + "," + std::to_string(cols) +
               "] matrix: " + ignis_trellis_last_error();
      return false;
    }
    return true;
  };
  for (LayerWeights &layer : w.layers) {
    bool ok = true;
    each_linear(layer, [&](Linear &l) {
      if (!dense || !ok || !copies(l)) return;
      const void *payload = nullptr;
      ok = codes_of(l.data, l.format == WeightFormat::F6RowScale, l.stage, l.staged, l.rows, l.cols, &payload) &&
           convert(payload, l.rows, l.cols, at, l.rows, 0);
      l.int8 = at;
      at += copy_bytes(l.rows, l.cols);
    });
    if (!ok) return -1;
    if (!shared) continue;
    MoeWeights &m = layer.moe;
    // A six-bit expert's three staged where its prompt calls stage them: gate, up, then down.
    const std::size_t gate_bytes = up256(ignis_fp8_payload_bytes(static_cast<uint32_t>(shared_intermediate),
                                                                 static_cast<uint32_t>(hidden)));
    auto *stage = static_cast<char *>(m.shared_stage);
    const void *gate = nullptr, *up = nullptr, *down = nullptr;
    if (!codes_of(m.shared_gate, m.shared_f6, stage, m.shared_gate_staged, shared_intermediate, hidden, &gate) ||
        !convert(gate, shared_intermediate, hidden, at, 2 * shared_intermediate, 0) ||
        !codes_of(m.shared_up, m.shared_f6, stage == nullptr ? nullptr : stage + gate_bytes, m.shared_up_staged,
                  shared_intermediate, hidden, &up) ||
        !convert(up, shared_intermediate, hidden, at, 2 * shared_intermediate, shared_intermediate)) {
      return -1;
    }
    m.shared_gate_up_int8 = at;
    at += copy_bytes(2 * shared_intermediate, hidden);
    if (!codes_of(m.shared_down, m.shared_f6, stage == nullptr ? nullptr : stage + 2 * gate_bytes, m.shared_down_staged,
                  hidden, shared_intermediate, &down) ||
        !convert(down, hidden, shared_intermediate, at, hidden, 0)) {
      return -1;
    }
    m.shared_down_int8 = at;
    at += copy_bytes(hidden, shared_intermediate);
  }
  if (!mixes) return 0;
  bool ok = true;
  each_mix(w, [&](HcWeights &m) {
    if (!ok || !mix_copies(m)) return;
    if (!hc_prompt8::int8_weights(m.mix_down.data, m.mix_down.rows, m.mix_down.cols, at, stream)) ok = false;
    m.mix_down_int8 = at;
    at += mix_bytes(m.mix_down);
    // GitHub #971: mix_up's copy is of its rows rotated, as its product's activations are coded.
    if (!ok || !hc_prompt8::int8_weights(m.mix_up.data, m.mix_up.rows, m.mix_up.cols, at, stream, true)) ok = false;
    m.mix_up_int8 = at;
    at += mix_bytes(m.mix_up);
  });
  if (!ok) {
    *error = "a hyper-connection mix's INT8 copy: its shape is one hc_prompt8::int8_weights refuses";
    return -1;
  }
  return 0;
}

std::size_t shared_int8_bytes(int32_t rows, int32_t hidden, int32_t intermediate) {
  return shared_regions(rows, hidden, intermediate).total;
}

int32_t fn_shared_expert_int8(const MoeWeights &w, int32_t hidden, int32_t intermediate, const void *x, int32_t tokens,
                              void *workspace, void *h, float *shared, cudaStream_t stream) {
  const auto fail = [](const std::string &what) {
    fn_set_error("fn_shared_expert_int8: " + what);
    return -1;
  };
  if (w.shared_gate_up_int8 == nullptr || w.shared_down_int8 == nullptr || x == nullptr || workspace == nullptr ||
      h == nullptr || shared == nullptr || hidden <= 0 || intermediate <= 0) {
    return fail("null operand or empty shape");
  }
  if (tokens <= IGNIS_FP8_GEMV_MAX_TOKENS) {
    return fail(std::to_string(tokens) + " rows: the GEMV's calls run the BF16 route");
  }
  const SharedRegions r = shared_regions(tokens, hidden, intermediate);
  auto *base = static_cast<char *>(workspace);
  auto *gate = reinterpret_cast<float *>(base + r.gate);
  auto *up = reinterpret_cast<float *>(base + r.up);
  const auto t = static_cast<uint32_t>(tokens), hid = static_cast<uint32_t>(hidden),
             inter = static_cast<uint32_t>(intermediate);
  const ignis_dense_rowscale_output gate_up{gate, inter, 1, inter, 0, up};
  void *split = r.total > r.split ? base + r.split : nullptr;
  if (ignis_dense_rowscale_linear(x, t, w.shared_gate_up_int8, hid, 2 * inter, base + r.x, split, &gate_up, stream) != 0) {
    return fail(std::string("gate and up: ") + ignis_trellis_last_error());
  }
  const std::size_t count = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(intermediate);
  constexpr int kThreads = 256;
  swiglu_int8_kernel<<<static_cast<unsigned>((count + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
      gate, up, static_cast<__nv_bfloat16 *>(h), count);
  if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) {
    return fail(std::string("the SwiGLU launch failed: ") + cudaGetErrorString(err));
  }
  const ignis_dense_rowscale_output down{shared, hid, 1, 0, 0, nullptr};
  if (ignis_dense_rowscale_linear(h, t, w.shared_down_int8, inter, hid, base + r.h, split, &down, stream) != 0) {
    return fail(std::string("down: ") + ignis_trellis_last_error());
  }
  return 0;
}

}  // namespace ignis::flash_next
