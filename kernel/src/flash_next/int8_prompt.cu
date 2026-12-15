// ignis kernel leaf -- Qwen4-35B-A3B's dense prompt products INT8 by INT8 (GitHub #942, spec #937;
// OURS; int8_prompt.h): which matrices' prompt calls take INT8 activations, the shared expert's
// products on them, and the load's INT8 copies of the hyper-connection mixes. The products are the
// dense prefill's row-scale ops (ignis_dense_prefill.h): the 27B's integer GEMM on RTX 30 and RTX 40
// (ADR 0080), its main loop and tile plan, with a per-row weight scale and a per-token activation
// scale, on a copy each call converts first (GitHub #971).

#include "int8_prompt.h"

#include "hc_prompt8.h"
#include "ignis_dense_prefill.h"
#include "ignis_f6_linear.h"
#include "ignis_fp8_linear.h"

#include <cuda_bf16.h>

#include <algorithm>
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

// Whether a matrix's prompt calls run INT8 by INT8: an FP8 row-scale one, or its six-bit form, that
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

// The workspace's regions, in order; GitHub #971: the call's INT8 copies of gate above up and of
// down; GitHub #942's lever: last, the split's workspace both GEMMs use in turn
// (ignis_dense_rowscale_split_bytes).
struct SharedRegions {
  std::size_t x, gate, up, h, gate_up_copy, down_copy, split, total;
};

SharedRegions shared_regions(int32_t rows, int32_t hidden, int32_t intermediate) {
  const auto r = static_cast<uint32_t>(rows);
  SharedRegions out{};
  out.x = 0;
  out.gate = out.x + ignis_dense_rowscale_activation_bytes(static_cast<uint32_t>(hidden), r);
  out.up = out.gate + up256(static_cast<std::size_t>(rows) * static_cast<std::size_t>(intermediate) * sizeof(float));
  out.h = out.up + up256(static_cast<std::size_t>(rows) * static_cast<std::size_t>(intermediate) * sizeof(float));
  out.gate_up_copy = out.h + ignis_dense_rowscale_activation_bytes(static_cast<uint32_t>(intermediate), r);
  out.down_copy = out.gate_up_copy + copy_bytes(2 * intermediate, hidden);
  out.split = out.down_copy + copy_bytes(hidden, intermediate);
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

void mark_int8(Weights &w) {
  for (LayerWeights &layer : w.layers) {
    each_linear(layer, [](Linear &l) { l.int8 = copies(l); });
  }
}

std::size_t int8_call_copy_bytes(const Weights &w) {
  std::size_t largest = 0;
  for (const LayerWeights &layer : w.layers) {
    each_linear(layer, [&](const Linear &l) {
      if (copies(l)) largest = std::max(largest, copy_bytes(l.rows, l.cols));
    });
  }
  return largest;
}

std::size_t int8_copy_bytes(const Weights &w) {
  std::size_t total = 0;
  each_mix(w, [&](const HcWeights &m) {
    if (mix_copies(m)) total += mix_bytes(m.mix_down) + mix_bytes(m.mix_up);
  });
  return total;
}

int32_t make_int8_copies(Weights &w, void *base, std::size_t bytes, cudaStream_t stream, std::string *error) {
  const std::size_t want = int8_copy_bytes(w);
  if (bytes != want || base == nullptr) {
    *error = "the mixes' INT8 copies take " + std::to_string(want) + " bytes, " + std::to_string(bytes) + " given";
    return -1;
  }
  auto *at = static_cast<char *>(base);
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
  if (w.shared_gate == nullptr || w.shared_up == nullptr || w.shared_down == nullptr || x == nullptr ||
      workspace == nullptr || h == nullptr || shared == nullptr || hidden <= 0 || intermediate <= 0) {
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
  // GitHub #971: the call's INT8 copies, converted here from the three's FP8 codes: a six-bit
  // expert's staged once at load where they are, else staged now where its prompt calls stage them
  // (gate, up, then down at MoeWeights::shared_stage).
  const std::size_t gate_bytes = up256(ignis_fp8_payload_bytes(inter, hid));
  auto *stage = static_cast<char *>(w.shared_stage);
  const auto copy = [&](const void *data, const void *staged, void *stage_at, uint32_t rows, uint32_t cols, void *dense,
                        uint32_t out, uint32_t row0) {
    const void *codes = w.shared_f6 ? staged : data;
    if (codes == nullptr) {
      if (stage == nullptr || ignis_f6_to_fp8(data, rows, cols, stage_at, stream) != 0) {
        fn_set_error(std::string("fn_shared_expert_int8: a six-bit matrix's E4M3 codes for its INT8 copy: ") +
                     (stage == nullptr ? "it has no stage" : ignis_f6_linear_last_error()));
        return false;
      }
      codes = stage_at;
    }
    if (ignis_dense_rowscale_convert(codes, rows, cols, dense, out, row0, stream) != 0) {
      fn_set_error(std::string("fn_shared_expert_int8: the INT8 copy of a [") + std::to_string(rows) + "," +
                   std::to_string(cols) + "] matrix: " + ignis_trellis_last_error());
      return false;
    }
    return true;
  };
  void *gate_up_copy = base + r.gate_up_copy, *down_copy = base + r.down_copy;
  if (!copy(w.shared_gate, w.shared_gate_staged, stage, inter, hid, gate_up_copy, 2 * inter, 0) ||
      !copy(w.shared_up, w.shared_up_staged, stage == nullptr ? nullptr : stage + gate_bytes, inter, hid, gate_up_copy,
            2 * inter, inter) ||
      !copy(w.shared_down, w.shared_down_staged, stage == nullptr ? nullptr : stage + 2 * gate_bytes, hid, inter,
            down_copy, hid, 0)) {
    return -1;
  }
  const ignis_dense_rowscale_output gate_up{gate, inter, 1, inter, 0, up};
  void *split = r.total > r.split ? base + r.split : nullptr;
  if (ignis_dense_rowscale_linear(x, t, gate_up_copy, hid, 2 * inter, base + r.x, split, &gate_up, stream) != 0) {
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
  if (ignis_dense_rowscale_linear(h, t, down_copy, inter, hid, base + r.h, split, &down, stream) != 0) {
    return fail(std::string("down: ") + ignis_trellis_last_error());
  }
  return 0;
}

}  // namespace ignis::flash_next
