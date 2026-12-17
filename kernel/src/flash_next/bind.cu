// ignis kernel leaf -- the Flash-Next binder (spec flash-next/04, GitHub
// #302; OURS, ADR 0043). See bind.h.

#include "bind.h"

#include "ignis_f6_linear.h"

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ignis::flash_next {

namespace {

std::string shape_text(std::initializer_list<int64_t> shape) {
  std::string s = "[";
  for (int64_t d : shape) {
    s += (s.size() > 1 ? "," : "") + std::to_string(d);
  }
  return s + "]";
}

// The descriptors by name, and which the schema consumed.
class Schema {
 public:
  Schema(const ignis_bound_tensor *tensors, uint64_t count, std::string *error)
      : tensors_(tensors), used_(count, false), error_(error) {}

  bool index(uint64_t count) {
    for (uint64_t i = 0; i < count; ++i) {
      if (tensors_[i].name == nullptr) {
        return fail("bound tensor " + std::to_string(i) + " has a null name");
      }
      if (!names_.emplace(tensors_[i].name, i).second) {
        return fail(std::string("duplicate bound tensor: ") + tensors_[i].name);
      }
    }
    return true;
  }

  // A linear weight [rows, cols], FP8 row-scale or BF16, or (GitHub #881) FP8 row-scale in the
  // six-bit form at a shape the form takes.
  bool linear(const std::string &name, int64_t rows, int64_t cols, Linear &out) {
    const ignis_bound_tensor *t = take(name, {rows, cols});
    if (t == nullptr) {
      return false;
    }
    if (t->qtype == IGNIS_QTYPE_FP8_E4M3FN_ROW_BF16S && t->layout == IGNIS_LAYOUT_ROW_SCALE) {
      out = {t->qdata, static_cast<int32_t>(rows), static_cast<int32_t>(cols), WeightFormat::Fp8RowScale};
      return true;
    }
    if (t->qtype == IGNIS_QTYPE_F6B16_ROW_BF16S && t->layout == IGNIS_LAYOUT_ROW_SCALE) {
      if (ignis_f6_admits(static_cast<uint32_t>(rows), static_cast<uint32_t>(cols)) == 0) {
        return fail(name + " [" + std::to_string(rows) + "," + std::to_string(cols) + "] has no six-bit form");
      }
      out = {t->qdata, static_cast<int32_t>(rows), static_cast<int32_t>(cols), WeightFormat::F6RowScale};
      return true;
    }
    if (t->qtype == IGNIS_QTYPE_BF16_CTRL && t->layout == IGNIS_LAYOUT_CONTIGUOUS) {
      out = {t->qdata, static_cast<int32_t>(rows), static_cast<int32_t>(cols), WeightFormat::Bf16};
      return true;
    }
    return fail(name + " is neither FP8 row-scale nor BF16 (qtype " + std::to_string(t->qtype) +
                ", layout " + std::to_string(t->layout) + ")");
  }

  // A BF16 tensor of exactly `shape` (norms, vectors, the conv weights, the
  // router, the block-inject weights).
  bool bf16(const std::string &name, std::initializer_list<int64_t> shape, const void *&out) {
    const ignis_bound_tensor *t = take(name, shape);
    if (t == nullptr) {
      return false;
    }
    if (t->qtype != IGNIS_QTYPE_BF16_CTRL || t->layout != IGNIS_LAYOUT_CONTIGUOUS) {
      return fail(name + " is not BF16 (qtype " + std::to_string(t->qtype) + ")");
    }
    out = t->qdata;
    return true;
  }

  bool no_extras() {
    for (uint64_t i = 0; i < used_.size(); ++i) {
      if (!used_[i]) {
        return fail(std::string("extra bound tensor: ") + tensors_[i].name);
      }
    }
    return true;
  }

  bool fail(std::string message) {
    *error_ = "bind_flash_next: " + std::move(message);
    return false;
  }

 private:
  const ignis_bound_tensor *take(const std::string &name, std::initializer_list<int64_t> shape) {
    const auto it = names_.find(name);
    if (it == names_.end()) {
      fail("missing bound tensor: " + name);
      return nullptr;
    }
    const ignis_bound_tensor &t = tensors_[it->second];
    bool ok = t.ndim == shape.size();
    uint32_t i = 0;
    for (int64_t d : shape) {
      ok = ok && i < 4 && t.shape[i] == d;
      ++i;
    }
    if (!ok) {
      fail(name + " has an unexpected shape (want " + shape_text(shape) + ")");
      return nullptr;
    }
    used_[it->second] = true;
    return &t;
  }

  const ignis_bound_tensor *tensors_;
  std::vector<bool> used_;
  std::unordered_map<std::string, uint64_t> names_;
  std::string *error_;
};

bool bind_hc(Schema &s, const std::string &prefix, const Geometry &g, bool inject, HcWeights &w) {
  const int64_t hc = g.residual_width();
  return (!inject || s.bf16(prefix + ".block_inject_weight.weight", {g.streams, hc}, w.block_inject)) &&
         s.bf16(prefix + ".hc_norm.weight", {hc}, w.hc_norm) &&
         s.linear(prefix + ".input_mix_weight_down.weight", g.hc_rank, hc, w.mix_down) &&
         s.linear(prefix + ".input_mix_weight_up.weight", hc, g.hc_rank, w.mix_up);
}

bool bind_gdn(Schema &s, const std::string &p, const Geometry &g, GdnWeights &w) {
  const int64_t key_dim = static_cast<int64_t>(g.gdn_qk_heads) * g.gdn_head_dim;
  const int64_t value_dim = static_cast<int64_t>(g.gdn_value_heads) * g.gdn_head_dim;
  const int64_t conv_dim = 2 * key_dim + value_dim;
  return s.linear(p + "linear_attn.in_proj_qkv.weight", conv_dim, g.hidden, w.in_proj_qkv) &&
         s.linear(p + "linear_attn.in_proj_z.weight", value_dim, g.hidden, w.in_proj_z) &&
         s.linear(p + "linear_attn.in_proj_a.weight", g.gdn_value_heads, g.hidden, w.in_proj_a) &&
         s.linear(p + "linear_attn.in_proj_b.weight", g.gdn_value_heads, g.hidden, w.in_proj_b) &&
         s.linear(p + "linear_attn.out_proj.weight", g.hidden, value_dim, w.out_proj) &&
         s.bf16(p + "linear_attn.conv1d.weight", {conv_dim, 1, g.gdn_conv_kernel}, w.conv) &&
         s.bf16(p + "linear_attn.A_log", {g.gdn_value_heads}, w.a_log) &&
         s.bf16(p + "linear_attn.dt_bias", {g.gdn_value_heads}, w.dt_bias) &&
         s.bf16(p + "linear_attn.norm.weight", {g.gdn_head_dim}, w.norm);
}

bool bind_qsa(Schema &s, const std::string &p, const Geometry &g, QsaWeights &w) {
  const int64_t q_width = static_cast<int64_t>(g.q_heads) * g.head_dim;
  const int64_t kv_width = static_cast<int64_t>(g.kv_heads) * g.head_dim;
  const int64_t index_rows =
      static_cast<int64_t>(g.indexer_heads + g.indexer_kv_heads) * g.indexer_head_dim;
  return s.linear(p + "self_attn.q_proj.weight", 2 * q_width, g.hidden, w.q_proj) &&
         s.linear(p + "self_attn.k_proj.weight", kv_width, g.hidden, w.k_proj) &&
         s.linear(p + "self_attn.v_proj.weight", kv_width, g.hidden, w.v_proj) &&
         s.linear(p + "self_attn.o_proj.weight", g.hidden, q_width, w.o_proj) &&
         s.bf16(p + "self_attn.q_norm.weight", {g.head_dim}, w.q_norm) &&
         s.bf16(p + "self_attn.k_norm.weight", {g.head_dim}, w.k_norm) &&
         s.linear(p + "self_attn.indexer.index_qk_proj.weight", index_rows, g.hidden, w.indexer.qk_proj) &&
         s.bf16(p + "self_attn.indexer.q_layernorm.weight", {g.indexer_head_dim}, w.indexer.q_norm) &&
         s.bf16(p + "self_attn.indexer.k_layernorm.weight", {g.indexer_head_dim}, w.indexer.k_norm);
}

bool bind_moe(Schema &s, const std::string &p, const Geometry &g, MoeWeights &w) {
  Linear gate, up, down;
  if (!s.bf16(p + "mlp.gate.weight", {g.experts, g.hidden}, w.router) ||
      !s.linear(p + "mlp.shared_expert.gate_proj.weight", g.shared_intermediate, g.hidden, gate) ||
      !s.linear(p + "mlp.shared_expert.up_proj.weight", g.shared_intermediate, g.hidden, up) ||
      !s.linear(p + "mlp.shared_expert.down_proj.weight", g.hidden, g.shared_intermediate, down) ||
      !s.bf16(p + "mlp.shared_expert_gate.weight", {1, g.hidden}, w.shared_expert_gate)) {
    return false;
  }
  // kern's shared expert runs FP8 row-scale weights only; GitHub #881: or the three in the six-bit
  // form, which the program runs (program.cu).
  if (!groupable({&gate, &up, &down})) {
    return s.fail(p + "mlp.shared_expert: the shared expert runs FP8 row-scale weights only, or all three six-bit");
  }
  w.shared_f6 = gate.format == WeightFormat::F6RowScale;
  w.shared_gate = gate.data;
  w.shared_up = up.data;
  w.shared_down = down.data;
  return true;
}

bool bind_ngram(Schema &s, const std::string &p, const Geometry &g, NgramWeights &w) {
  const int64_t hc = g.residual_width();
  return s.bf16(p + "ple.conv1d.weight", {hc, 1, g.ngram_conv_kernel}, w.conv) &&
         s.linear(p + "ple.key_proj.weight", hc, g.ngram_embed_dim, w.key_proj) &&
         s.bf16(p + "ple.norm_conv.weight", {hc}, w.norm_conv) &&
         s.bf16(p + "ple.norm_key.weight", {hc}, w.norm_key) &&
         s.bf16(p + "ple.norm_query.weight", {hc}, w.norm_query) &&
         s.linear(p + "ple.value_proj.weight", g.hidden, g.ngram_embed_dim, w.value_proj);
}

// The geometry facts the schema relies on; a topology that breaks one is not
// Flash-Next's, whatever its family says.
std::string geometry_fault(const Geometry &g) {
  if (g.streams <= 0 || g.hc_rank <= 0) return "no hyper-connection streams";
  if (g.experts <= 0 || g.experts_per_token <= 0 || g.shared_intermediate <= 0) return "no MoE block";
  if (g.indexer_heads <= 0 || g.indexer_head_dim <= 0 || g.compress_ratio <= 0) return "no indexer";
  if (g.ngram_heads <= 0 || g.ngram_embed_dim <= 0 || g.ngram_layer < 0 || g.ngram_layer >= g.layers) {
    return "no n-gram embedding inside the layers";
  }
  if (g.gdn_head_dim <= 0 || g.gdn_qk_heads <= 0) return "no GDN head geometry";
  return "";
}

// GitHub #881: where a six-bit linear's call past the GEMV's rows stages its E4M3 codes. The head's
// form leaves 7 of every 32 code bytes it held free (ignis_f6_linear.h): the linears' stage there
// (one call at a time on the layer's stream), then the shared expert's three (its branch runs beside
// that stream: gate, up, down). The head stages nothing: a call past its GEMV's rows runs that GEMV
// in launches. A six-bit load holds the head six-bit; the token embedding (read by rows) and the
// hyper-connection mixes (their own kernels) are never six-bit.
//
// GitHub #957 (spec #954): a matrix whose codes bytes no weight reads can hold is staged once, at
// load (stage_f6_once), and its calls read it there (Linear::staged, MoeWeights' shared_*_staged).
// Those bytes are every six-bit payload's unread tail, from its form's end (rows * cols * 25 / 32,
// rounded up to 256) to its codes' (rows * cols, rounded down to 256), and the head's past the
// per-call stages: no new byte of VRAM, so none from the KV pool or the expert cache (decision E of
// #954). Three passes, each matrix at the next 256-byte offset of the first place with room:
//  1. every six-bit layer matrix (each layer's GDN qkv, z, a, b, out or attention q, k, v, o and
//     indexer qk, its shared expert's gate, up and down; the n-gram's key and value last), in that
//     order, into the same matrices' tails in the same order;
//  2. the per-call stages in the head's tail: the linears' sized to the largest linear pass 1 left,
//     the shared expert's three where a layer's shared expert has one left (none otherwise);
//  3. what pass 1 left, the smallest first (ties in pass 1's order), into the head's tail past them.
// A matrix staged once has no per-call stage; a shared expert takes its staged codes only with all
// three, else stages the three per call as before.
std::size_t stage_bytes(int64_t rows, int64_t cols) {
  return (ignis_fp8_payload_bytes(static_cast<uint32_t>(rows), static_cast<uint32_t>(cols)) + 255) / 256 * 256;
}

// The offsets [first, second) of a six-bit payload [rows][cols] that no call reads (above).
std::pair<std::size_t, std::size_t> unread_tail(int64_t rows, int64_t cols) {
  const auto r = static_cast<std::size_t>(rows), c = static_cast<std::size_t>(cols);
  const std::size_t from = (r * (c / 32 * 25) + 255) / 256 * 256;
  return {from, std::max(from, r * c / 256 * 256)};
}

// A six-bit matrix pass 1 places: its payload, shape, where its staged codes go (and, a linear's,
// its per-call stage), and the place found: the bin's index and the offset in it.
struct F6Matrix {
  const void *data;
  int64_t rows, cols;
  const void **staged;
  void **stage;  // a linear's; null for the shared expert's three
  bool shared;
  std::size_t bin = SIZE_MAX, at = 0;
};

// Room in a payload: its base, the next free offset and the end.
struct F6Bin {
  const void *base;
  std::size_t at, end;
};

// First fit of `m` into `bins`, at a 256-byte offset.
void first_fit(F6Matrix &m, std::vector<F6Bin> &bins) {
  const std::size_t bytes = stage_bytes(m.rows, m.cols);
  for (std::size_t b = 0; b < bins.size(); ++b) {
    if (bins[b].end - bins[b].at >= bytes) {
      m.bin = b;
      m.at = bins[b].at;
      bins[b].at += bytes;
      return;
    }
  }
}

bool place_f6_stages(Schema &s, const Geometry &g, Weights &w) {
  std::vector<F6Matrix> matrices;
  for (LayerWeights &layer : w.layers) {
    for (Linear *l : {&layer.gdn.in_proj_qkv, &layer.gdn.in_proj_z, &layer.gdn.in_proj_a, &layer.gdn.in_proj_b,
                      &layer.gdn.out_proj, &layer.qsa.q_proj, &layer.qsa.k_proj, &layer.qsa.v_proj, &layer.qsa.o_proj,
                      &layer.qsa.indexer.qk_proj}) {
      if (l->format == WeightFormat::F6RowScale) {
        matrices.push_back({l->data, l->rows, l->cols, &l->staged, &l->stage, false});
      }
    }
    MoeWeights &m = layer.moe;
    if (m.shared_f6) {
      matrices.push_back({m.shared_gate, g.shared_intermediate, g.hidden, &m.shared_gate_staged, nullptr, true});
      matrices.push_back({m.shared_up, g.shared_intermediate, g.hidden, &m.shared_up_staged, nullptr, true});
      matrices.push_back({m.shared_down, g.hidden, g.shared_intermediate, &m.shared_down_staged, nullptr, true});
    }
  }
  for (Linear *l : {&w.ngram.key_proj, &w.ngram.value_proj}) {
    if (l->format == WeightFormat::F6RowScale) {
      matrices.push_back({l->data, l->rows, l->cols, &l->staged, &l->stage, false});
    }
  }
  const bool any = w.head.format == WeightFormat::F6RowScale || !matrices.empty();
  if (!any) {
    for (const LayerWeights &layer : w.layers) {
      for (const Linear *l : {&layer.attn_hc.mix_down, &layer.attn_hc.mix_up, &layer.mlp_hc.mix_down,
                              &layer.mlp_hc.mix_up}) {
        if (l->format == WeightFormat::F6RowScale) return s.fail("a hyper-connection mix has no six-bit form");
      }
    }
    return true;
  }
  if (w.head.format != WeightFormat::F6RowScale) {
    return s.fail("a six-bit load holds lm_head.weight six-bit too: its spare bytes are the stages");
  }
  if (w.embed.format == WeightFormat::F6RowScale) return s.fail("embed_tokens.weight has no six-bit form");
  for (const Linear *l : {&w.final_mixer.mix_down, &w.final_mixer.mix_up}) {
    if (l->format == WeightFormat::F6RowScale) return s.fail("a hyper-connection mix has no six-bit form");
  }
  for (const LayerWeights &layer : w.layers) {
    for (const Linear *l :
         {&layer.attn_hc.mix_down, &layer.attn_hc.mix_up, &layer.mlp_hc.mix_down, &layer.mlp_hc.mix_up}) {
      if (l->format == WeightFormat::F6RowScale) return s.fail("a hyper-connection mix has no six-bit form");
    }
  }
  // Pass 1: the layer matrices into their own tails.
  std::vector<F6Bin> bins;
  for (const F6Matrix &m : matrices) {
    const auto tail = unread_tail(m.rows, m.cols);
    bins.push_back({m.data, tail.first, tail.second});
  }
  for (F6Matrix &m : matrices) first_fit(m, bins);
  // Pass 2: the per-call stages of what it left.
  std::size_t linear_stage = 0;
  bool shared_left = false;
  for (const F6Matrix &m : matrices) {
    if (m.bin != SIZE_MAX) continue;
    if (m.shared) shared_left = true;
    else linear_stage = std::max(linear_stage, stage_bytes(m.rows, m.cols));
  }
  const std::size_t gate_bytes = stage_bytes(g.shared_intermediate, g.hidden);
  const std::size_t down_bytes = stage_bytes(g.hidden, g.shared_intermediate);
  const std::size_t shared_stage = shared_left ? 2 * gate_bytes + down_bytes : 0;
  const auto head_tail = unread_tail(w.head.rows, w.head.cols);
  const std::size_t form_end = head_tail.first, spare_end = head_tail.second;
  if (form_end + linear_stage + shared_stage > spare_end) {
    return s.fail("lm_head.weight's six-bit form leaves " + std::to_string(spare_end - form_end) +
                  " bytes, short of the stages' " + std::to_string(linear_stage + shared_stage));
  }
  // Pass 3: the rest, smallest first, into the head's tail past the stages.
  std::vector<std::size_t> left;
  for (std::size_t i = 0; i < matrices.size(); ++i) {
    if (matrices[i].bin == SIZE_MAX) left.push_back(i);
  }
  std::stable_sort(left.begin(), left.end(), [&](std::size_t a, std::size_t b) {
    return stage_bytes(matrices[a].rows, matrices[a].cols) < stage_bytes(matrices[b].rows, matrices[b].cols);
  });
  std::vector<F6Bin> head_bin{{w.head.data, form_end + linear_stage + shared_stage, spare_end}};
  for (std::size_t i : left) {
    first_fit(matrices[i], head_bin);
    if (matrices[i].bin != SIZE_MAX) matrices[i].bin = bins.size();
  }
  bins.push_back(head_bin[0]);
  if (w.head.data == nullptr) return true;  // a plan's descriptors: nothing to place
  auto *base = static_cast<uint8_t *>(const_cast<void *>(w.head.data));
  for (F6Matrix &m : matrices) {
    if (m.bin != SIZE_MAX) {
      *m.staged = static_cast<const uint8_t *>(bins[m.bin].base) + m.at;
    } else if (m.stage != nullptr) {
      *m.stage = base + form_end;
    }
  }
  if (shared_stage != 0) {
    for (LayerWeights &layer : w.layers) {
      if (layer.moe.shared_f6) layer.moe.shared_stage = base + form_end + linear_stage;
    }
  }
  return true;
}

// The six-bit matrices the binder placed (Linear::staged, MoeWeights' shared_*_staged), for
// stage_f6_once: their payloads, shapes and staged codes' addresses.
template <class F> void each_staged(Weights &w, int32_t hidden, int32_t shared_intermediate, F f) {
  const auto linear = [&](const Linear &l) {
    if (l.format == WeightFormat::F6RowScale && l.staged != nullptr) f(l.data, l.rows, l.cols, l.staged);
  };
  for (const LayerWeights &layer : w.layers) {
    for (const Linear *l : {&layer.gdn.in_proj_qkv, &layer.gdn.in_proj_z, &layer.gdn.in_proj_a, &layer.gdn.in_proj_b,
                            &layer.gdn.out_proj, &layer.qsa.q_proj, &layer.qsa.k_proj, &layer.qsa.v_proj,
                            &layer.qsa.o_proj, &layer.qsa.indexer.qk_proj}) {
      linear(*l);
    }
    const MoeWeights &m = layer.moe;
    if (!m.shared_f6) continue;
    if (m.shared_gate_staged != nullptr) f(m.shared_gate, shared_intermediate, hidden, m.shared_gate_staged);
    if (m.shared_up_staged != nullptr) f(m.shared_up, shared_intermediate, hidden, m.shared_up_staged);
    if (m.shared_down_staged != nullptr) f(m.shared_down, hidden, shared_intermediate, m.shared_down_staged);
  }
  linear(w.ngram.key_proj);
  linear(w.ngram.value_proj);
}

}  // namespace

std::unique_ptr<Weights> bind_flash_next(const ignis_bound_tensor *tensors, uint64_t count,
                                         const ignis_topology &topology, std::string *error) {
  std::string scratch_error;
  if (error == nullptr) {
    error = &scratch_error;
  }
  Schema s(tensors, count, error);
  const Geometry g = Geometry::from(topology);
  if (const std::string fault = geometry_fault(g); !fault.empty()) {
    s.fail("not a Flash-Next topology: " + fault);
    return nullptr;
  }
  if (topology.num_layers > 0 && topology.layer_kinds == nullptr) {
    s.fail("topology.layer_kinds is null");
    return nullptr;
  }
  if (!s.index(count)) {
    return nullptr;
  }
  auto w = std::make_unique<Weights>();
  if (!s.linear("embed_tokens.weight", g.vocab, g.hidden, w->embed) ||
      !s.linear("lm_head.weight", g.vocab, g.hidden, w->head) ||
      !bind_hc(s, "hyper_connection_mixer", g, /*inject=*/false, w->final_mixer)) {
    return nullptr;
  }
  w->layers.resize(static_cast<std::size_t>(g.layers));
  for (int32_t l = 0; l < g.layers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    LayerWeights &layer = w->layers[static_cast<std::size_t>(l)];
    layer.attention = topology.layer_kinds[l] == IGNIS_LAYER_GQA;
    if (!bind_hc(s, p + "attn_hyper_connection", g, true, layer.attn_hc) ||
        !bind_hc(s, p + "mlp_hyper_connection", g, true, layer.mlp_hc) ||
        !(layer.attention ? bind_qsa(s, p, g, layer.qsa) : bind_gdn(s, p, g, layer.gdn)) ||
        !bind_moe(s, p, g, layer.moe) ||
        (l == g.ngram_layer && !bind_ngram(s, p, g, w->ngram))) {
      return nullptr;
    }
  }
  if (!s.no_extras() || !place_f6_stages(s, g, *w)) {
    return nullptr;
  }
  // GitHub #986: the trunk's mixes take a verify call in one launch where its dense matrices do (HcWeights::
  // verify_launch): every one FP8 row-scale.
  bool dense_fp8 = w->head.format == WeightFormat::Fp8RowScale;
  for (const Linear *l : {&w->ngram.key_proj, &w->ngram.value_proj}) {
    dense_fp8 = dense_fp8 && (l->data == nullptr || l->format == WeightFormat::Fp8RowScale);
  }
  for (const LayerWeights &layer : w->layers) {
    dense_fp8 = dense_fp8 && !layer.moe.shared_f6;
    for (const Linear *l : {&layer.gdn.in_proj_qkv, &layer.gdn.in_proj_z, &layer.gdn.in_proj_a, &layer.gdn.in_proj_b,
                            &layer.gdn.out_proj, &layer.qsa.q_proj, &layer.qsa.k_proj, &layer.qsa.v_proj,
                            &layer.qsa.o_proj, &layer.qsa.indexer.qk_proj}) {
      dense_fp8 = dense_fp8 && (l->data == nullptr || l->format == WeightFormat::Fp8RowScale);
    }
  }
  w->final_mixer.verify_launch = dense_fp8;
  for (LayerWeights &layer : w->layers) layer.attn_hc.verify_launch = layer.mlp_hc.verify_launch = dense_fp8;
  return w;
}

std::unique_ptr<MtpWeights> bind_mtp(const ignis_bound_tensor *tensors, uint64_t count,
                                     const ignis_topology &topology, std::string *error) {
  std::string scratch_error;
  if (error == nullptr) {
    error = &scratch_error;
  }
  Schema s(tensors, count, error);
  const Geometry g = Geometry::from(topology);
  if (const std::string fault = geometry_fault(g); !fault.empty()) {
    s.fail("not a Flash-Next topology: " + fault);
    return nullptr;
  }
  if (!s.index(count)) {
    return nullptr;
  }
  auto w = std::make_unique<MtpWeights>();
  const std::string p = "mtp.layers.0.";
  w->layer.attention = true;
  if (!s.linear("mtp.fc_embedding.weight", g.hidden, g.hidden, w->fc_embedding) ||
      !s.linear("mtp.fc_hidden.weight", g.hidden, g.hidden, w->fc_hidden) ||
      !s.bf16("mtp.pre_fc_norm_embedding.weight", {g.hidden}, w->norm_embedding) ||
      !s.bf16("mtp.pre_fc_norm_hidden.weight", {g.residual_width()}, w->norm_hidden) ||
      !bind_hc(s, "mtp.hyper_connection_mixer", g, /*inject=*/false, w->mixer) ||
      !bind_hc(s, p + "attn_hyper_connection", g, true, w->layer.attn_hc) ||
      !bind_hc(s, p + "mlp_hyper_connection", g, true, w->layer.mlp_hc) || !bind_qsa(s, p, g, w->layer.qsa) ||
      !bind_moe(s, p, g, w->layer.moe) || !s.no_extras()) {
    return nullptr;
  }
  // GitHub #881: the six-bit form is the trunk's (mtp.cu runs the FP8 shared expert).
  if (w->layer.moe.shared_f6) {
    s.fail("the MTP head's shared expert has no six-bit form");
    return nullptr;
  }
  return w;
}

int32_t stage_f6_once(Weights &w, int32_t hidden, int32_t shared_intermediate, cudaStream_t stream,
                      std::string *error) {
  int32_t rc = 0;
  each_staged(w, hidden, shared_intermediate, [&](const void *data, int32_t rows, int32_t cols, const void *staged) {
    if (rc == 0 && ignis_f6_to_fp8(data, static_cast<uint32_t>(rows), static_cast<uint32_t>(cols),
                                   const_cast<void *>(staged), stream) != 0) {
      *error = "a six-bit [" + std::to_string(rows) + "," + std::to_string(cols) + "] matrix staged once: " +
               ignis_f6_linear_last_error();
      rc = -1;
    }
  });
  return rc;
}

}  // namespace ignis::flash_next
