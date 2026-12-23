// GitHub #302 (spec flash-next/04): the Flash-Next binder
// (kernel/src/flash_next/bind.cu) -- OURS, not vendored.
//
// Descriptors named and shaped as docs/formats/flash-next-layout.md section 6
// and crates/artifact/src/flash_next.rs's inventory have them, at Flash-Next's
// real geometry (48 layers), carrying no planes: the binder only reads names,
// formats and shapes. A complete set binds and every weight lands where the
// program reads it; a linear re-converted to BF16 binds as BF16; a missing,
// extra, mis-shaped or mis-formatted tensor is refused by name. Through the
// load ABI, GitHub #557: a vision plan binds the vision companion's tower
// beside the trunk and holds its encode in the prefill scratch. GitHub #881:
// Qwen4-35B-A3B's dense matrices in their six-bit form bind, stage and plan.
// GitHub #846: a slot table in an expert format this build has no kernel
// entries for is refused by name.
//
// Host-only. ADR 0006: no SKIP_RETURN_CODE.

#include "flash_next/bind.h"
#include "flash_next/verify.h"

#include "ignis_dense_prefill.h"
#include "ignis_dflash2.h"
#include "ignis_fp8_linear.h"
#include "ignis_model.h"
#include "ignis_moe.h"
#include "ignis_seq.h"
#include "model_internal.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cstdlib>
#endif

namespace {

int g_failed = 0;

// Sets (or, with null, removes) a variable in the operating system's environment, as a host
// process's own runtime does (Rust's std::env::set_var).
void set_environment(const char *name, const char *value) {
#ifdef _WIN32
  SetEnvironmentVariableA(name, value);
#else
  if (value != nullptr) {
    setenv(name, value, 1);
  } else {
    unsetenv(name);
  }
#endif
}

// GitHub #856: the 27B's three text tensors on a topology with no decoder layer (descriptors only,
// as kernel/tests/test_model_load_decode_lanes.cpp plans them): "(planned)", or the leaf's message.
std::string plan_27b() {
  constexpr int32_t hidden = 5120, vocab = 248320;
  ignis_topology topology{};
  topology.hidden = hidden;
  topology.vocab = vocab;
  topology.ffn_intermediate = 512;
  topology.rms_norm_eps = 1e-6F;
  const std::vector<std::pair<const char *, std::vector<int32_t>>> named{
      {"text/token_embedding", {vocab, hidden}}, {"text/final_norm", {hidden}}, {"text/output_head", {vocab, hidden}}};
  std::vector<ignis_bound_tensor> tensors;
  for (const auto &[name, shape] : named) {
    ignis_bound_tensor t{};
    t.name = name;
    t.ndim = static_cast<uint32_t>(shape.size());
    for (std::size_t d = 0; d < 4; ++d) {
      t.shape[d] = d < shape.size() ? shape[d] : 1;
      t.padded_shape[d] = t.shape[d];
    }
    tensors.push_back(t);
  }
  ignis_model_load_options options{};
  options.size = sizeof(options);
  ignis_model_reservations planned{};
  const int32_t rc = ignis_model_plan_reservations(tensors.data(), tensors.size(), &topology, 128, 4096,
                                                   IGNIS_KV_FORMAT_BF16, &options, &planned);
  return rc == 0 ? std::string("(planned)") : std::string(ignis_model_last_error());
}

void check(bool ok, const std::string &label) {
  if (!ok) {
    std::fprintf(stderr, "  FAIL: %s\n", label.c_str());
    ++g_failed;
  }
}

struct Named {
  std::string name;
  std::vector<int32_t> shape;
  bool linear;  // FP8 row-scale by default, else BF16
};

constexpr int32_t H = 2560, HC = 10240, RANK = 320, V = 248320, E = 512, I = 640;

// The dimensions a set of tensors and its topology are built at: Flash-Next's, above, or
// Qwen4-35B-A3B's (GitHub #806).
struct Dims {
  int32_t layers, hidden, rank, experts, width, per_token, q_heads, value_heads, trained_positions;
};
constexpr Dims kFlashNext{48, H, RANK, E, I, 10, 24, 48, 262144};
constexpr Dims kQwen4{40, 2048, 256, 256, 512, 8, 16, 32, 1048576};

std::vector<Named> flash_next_tensors(const Dims &d = kFlashNext) {
  const int32_t H = d.hidden, HC = 4 * d.hidden, RANK = d.rank, E = d.experts, I = d.width;
  const int32_t VH = d.value_heads, VW = VH * 128, QW = d.q_heads * 256;
  std::vector<Named> out{
      {"embed_tokens.weight", {V, H}, true},
      {"lm_head.weight", {V, H}, true},
      {"hyper_connection_mixer.hc_norm.weight", {HC}, false},
      {"hyper_connection_mixer.input_mix_weight_down.weight", {RANK, HC}, true},
      {"hyper_connection_mixer.input_mix_weight_up.weight", {HC, RANK}, true},
  };
  for (int l = 0; l < d.layers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    for (const char *block : {"attn_hyper_connection", "mlp_hyper_connection"}) {
      const std::string b = p + block;
      out.push_back({b + ".block_inject_weight.weight", {4, HC}, false});
      out.push_back({b + ".hc_norm.weight", {HC}, false});
      out.push_back({b + ".input_mix_weight_down.weight", {RANK, HC}, true});
      out.push_back({b + ".input_mix_weight_up.weight", {HC, RANK}, true});
    }
    if ((l + 1) % 4 == 0) {
      out.push_back({p + "self_attn.q_proj.weight", {2 * QW, H}, true});
      out.push_back({p + "self_attn.k_proj.weight", {512, H}, true});
      out.push_back({p + "self_attn.v_proj.weight", {512, H}, true});
      out.push_back({p + "self_attn.o_proj.weight", {H, QW}, true});
      out.push_back({p + "self_attn.q_norm.weight", {256}, false});
      out.push_back({p + "self_attn.k_norm.weight", {256}, false});
      out.push_back({p + "self_attn.indexer.index_qk_proj.weight", {640, H}, true});
      out.push_back({p + "self_attn.indexer.q_layernorm.weight", {128}, false});
      out.push_back({p + "self_attn.indexer.k_layernorm.weight", {128}, false});
    } else {
      out.push_back({p + "linear_attn.in_proj_qkv.weight", {4096 + VW, H}, true});
      out.push_back({p + "linear_attn.in_proj_z.weight", {VW, H}, true});
      out.push_back({p + "linear_attn.in_proj_a.weight", {VH, H}, true});
      out.push_back({p + "linear_attn.in_proj_b.weight", {VH, H}, true});
      out.push_back({p + "linear_attn.out_proj.weight", {H, VW}, true});
      out.push_back({p + "linear_attn.conv1d.weight", {4096 + VW, 1, 4}, false});
      out.push_back({p + "linear_attn.A_log", {VH}, false});
      out.push_back({p + "linear_attn.dt_bias", {VH}, false});
      out.push_back({p + "linear_attn.norm.weight", {128}, false});
    }
    out.push_back({p + "mlp.gate.weight", {E, H}, false});
    out.push_back({p + "mlp.shared_expert.gate_proj.weight", {I, H}, true});
    out.push_back({p + "mlp.shared_expert.up_proj.weight", {I, H}, true});
    out.push_back({p + "mlp.shared_expert.down_proj.weight", {H, I}, true});
    out.push_back({p + "mlp.shared_expert_gate.weight", {1, H}, false});
    if (l == 1) {
      out.push_back({p + "ple.conv1d.weight", {HC, 1, 4}, false});
      out.push_back({p + "ple.key_proj.weight", {HC, H}, true});
      out.push_back({p + "ple.norm_conv.weight", {HC}, false});
      out.push_back({p + "ple.norm_key.weight", {HC}, false});
      out.push_back({p + "ple.norm_query.weight", {HC}, false});
      out.push_back({p + "ple.value_proj.weight", {H, H}, true});
    }
  }
  return out;
}

ignis_topology flash_next_topology(std::vector<int32_t> &kinds, const Dims &d = kFlashNext) {
  kinds.clear();
  for (int i = 0; i < d.layers; ++i) {
    kinds.push_back((i + 1) % 4 == 0 ? IGNIS_LAYER_GQA : IGNIS_LAYER_GDN);
  }
  ignis_topology t{};
  t.num_layers = d.layers;
  t.layer_kinds = kinds.data();
  t.hidden = d.hidden;
  t.vocab = V;
  t.num_q_heads = d.q_heads;
  t.num_kv_heads = 2;
  t.head_dim = 256;
  t.rotary_dim = 64;
  t.rope_theta = 1e7;
  t.gdn_state_rows = d.value_heads * 128;
  t.gdn_state_cols = 2048;
  t.gdn_num_layers = d.layers * 3 / 4;
  t.gdn_q_width = 2048;
  t.gdn_z_width = d.value_heads * 128;
  t.gdn_ab_width = 2 * d.value_heads;
  t.rms_norm_eps = 1e-6f;
  t.family = IGNIS_MODEL_FAMILY_FLASH_NEXT;
  t.gdn_value_heads = d.value_heads;
  t.gdn_head_dim = 128;
  t.gdn_conv_kernel = 4;
  const auto u = [](int32_t v) { return static_cast<uint64_t>(v); };
  t.moe = {u(d.experts), u(d.per_token), u(d.width), u(d.width)};
  t.hyper = {4, u(d.rank)};
  t.indexer = {4, 128, 1, 4, 2048};
  t.ngram = {3, 8, u(d.hidden), 4, 1};
  t.trained_positions = d.trained_positions;
  return t;
}

// The YaRN scaling a plan is asked under; none by default.
struct RopeArg {
  float factor = 0.0F, temperature = 0.0F, beta_fast = 0.0F, beta_slow = 0.0F;
};

// Descriptors for `named`, each with a distinct fake plane address (index+1)
// so the test can see which weight landed where.
std::vector<ignis_bound_tensor> descriptors(const std::vector<Named> &named) {
  std::vector<ignis_bound_tensor> out;
  for (std::size_t i = 0; i < named.size(); ++i) {
    ignis_bound_tensor t{};
    t.name = named[i].name.c_str();
    t.qtype = named[i].linear ? IGNIS_QTYPE_FP8_E4M3FN_ROW_BF16S : IGNIS_QTYPE_BF16_CTRL;
    t.layout = named[i].linear ? IGNIS_LAYOUT_ROW_SCALE : IGNIS_LAYOUT_CONTIGUOUS;
    t.qdata = reinterpret_cast<const void *>(static_cast<uintptr_t>((i + 1) * 256));
    t.ndim = static_cast<uint32_t>(named[i].shape.size());
    for (std::size_t d = 0; d < 4; ++d) {
      t.shape[d] = d < named[i].shape.size() ? named[i].shape[d] : 1;
      t.padded_shape[d] = t.shape[d];
    }
    out.push_back(t);
  }
  return out;
}

const void *plane_of(const std::vector<Named> &named, const std::string &name) {
  for (std::size_t i = 0; i < named.size(); ++i) {
    if (named[i].name == name) {
      return reinterpret_cast<const void *>(static_cast<uintptr_t>((i + 1) * 256));
    }
  }
  return nullptr;
}

// Binds `named` (after `edit`) and returns the binder's error, empty on success.
std::string bind_error(std::vector<Named> named, const std::function<void(std::vector<ignis_bound_tensor> &)> &edit = {}) {
  std::vector<int32_t> kinds;
  const ignis_topology topology = flash_next_topology(kinds);
  auto tensors = descriptors(named);
  if (edit) {
    edit(tensors);
  }
  std::string error;
  const auto weights = ignis::flash_next::bind_flash_next(tensors.data(), tensors.size(), topology, &error);
  return weights == nullptr ? error : std::string();
}

std::size_t index_of(const std::vector<Named> &named, const std::string &name) {
  for (std::size_t i = 0; i < named.size(); ++i) {
    if (named[i].name == name) return i;
  }
  return named.size();
}

// GitHub #814: Qwen4-35B-A3B's DFlash2 drafter -- its geometry as its config.json states it, and its
// 66 tensors at those sizes (the 27B drafter's objects, crates/artifact/src/nvfp4_27b.rs).
const ignis_dflash2_geometry kQwen4Drafter{5u,  2048u, 248320u, 6144u, 16u, 2u,
                                           128u, 2u,    16u,     256u,  16u, 7u,
                                           2048u, 248077u, 1u, 5u, {19u, 23u, 27u, 31u, 35u}, 1.0e-6f, 1.0e7f};

std::vector<Named> qwen4_drafter_tensors() {
  const int32_t h = 2048, v = 248320, f = 6144;
  std::vector<Named> out{{"dflash2/feature_projection", {h, 5 * h}, false}, {"dflash2/context_norm", {h}, false}};
  for (int l = 0; l < 5; ++l) {
    const std::string p = "dflash2/layers/" + std::to_string(l) + "/";
    for (const auto &[name, shape] : std::initializer_list<std::pair<const char *, std::vector<int32_t>>>{
             {"input_norm", {h}},
             {"attention/query_key_value", {2560, h}},
             {"attention/query_norm", {128}},
             {"attention/key_norm", {128}},
             {"attention/output", {h, 2048}},
             {"attention/conv_base", {2, 2, h}},
             {"attention/conv_proj", {512, h}},
             {"post_attention_norm", {h}},
             {"mlp/gate_up", {2 * f, h}},
             {"mlp/down", {h, f}},
             {"mlp/conv_base", {2, 2, h}},
             {"mlp/conv_proj", {512, h}},
         }) {
      out.push_back({p + name, shape, false});
    }
  }
  out.push_back({"dflash2/final_norm", {h}, false});
  out.push_back({"dflash2/selector/hidden", {256, h}, false});
  out.push_back({"dflash2/selector/predecessor", {v, 256}, false});
  out.push_back({"dflash2/selector/successor", {v, 256}, false});
  return out;
}

// Spec flash-next/07: the MTP head's 29 tensors (its companion's `mtp.*`): an attention layer's,
// named as layer 3's under `mtp.layers.0.`, its two input norms and projections, and its mixer.
std::vector<Named> mtp_head_tensors(const Dims &d = kFlashNext) {
  const int32_t H = d.hidden, HC = 4 * d.hidden, RANK = d.rank;
  std::vector<Named> out{
      {"mtp.fc_embedding.weight", {H, H}, true},
      {"mtp.fc_hidden.weight", {H, H}, true},
      {"mtp.pre_fc_norm_embedding.weight", {H}, false},
      {"mtp.pre_fc_norm_hidden.weight", {HC}, false},
      {"mtp.hyper_connection_mixer.hc_norm.weight", {HC}, false},
      {"mtp.hyper_connection_mixer.input_mix_weight_down.weight", {RANK, HC}, true},
      {"mtp.hyper_connection_mixer.input_mix_weight_up.weight", {HC, RANK}, true},
  };
  const std::string layer = "layers.3.";
  for (const Named &t : flash_next_tensors(d)) {
    if (t.name.compare(0, layer.size(), layer) == 0) {
      out.push_back({"mtp.layers.0." + t.name.substr(layer.size()), t.shape, t.linear});
    }
  }
  return out;
}

// GitHub #557 (ADR 0087): the vision companion's tower, the 27B's 333
// `vision/*` tensors with the merger writing Flash-Next's 2,560 rows, each in
// its stored format (every matrix W8 since GitHub #556, BF16 the rest) with
// about its stored bytes: row-split rows of K padded to 128, an F16 scale per
// group. The plan reads no plane.
struct TowerTensor {
  std::string name;
  std::vector<int32_t> shape;
  int32_t qtype;
};

std::vector<TowerTensor> vision_tower() {
  const int32_t w8 = IGNIS_QTYPE_W8G32_F16S, bf16 = IGNIS_QTYPE_BF16_CTRL;
  std::vector<TowerTensor> t{{"vision/patch_embedding", {1152, 1536}, w8},
                             {"vision/patch_embedding_bias", {1152}, bf16},
                             {"vision/position_embedding", {2304, 1152}, bf16}};
  for (int b = 0; b < 27; ++b) {
    const std::string p = "vision/layers/" + std::to_string(b) + "/";
    for (const TowerTensor &n : std::vector<TowerTensor>{
             {"attention/qkv", {3456, 1152}, w8},  {"attention/qkv_bias", {3456}, bf16},
             {"attention/output", {1152, 1152}, w8}, {"attention/output_bias", {1152}, bf16},
             {"mlp/fc1", {4304, 1152}, w8},       {"mlp/fc1_bias", {4304}, bf16},
             {"mlp/fc2", {1152, 4304}, w8},       {"mlp/fc2_bias", {1152}, bf16},
             {"norm1/weight", {1152}, bf16},      {"norm1/bias", {1152}, bf16},
             {"norm2/weight", {1152}, bf16},      {"norm2/bias", {1152}, bf16}}) {
      t.push_back({p + n.name, n.shape, n.qtype});
    }
  }
  t.push_back({"vision/merger/fc1", {4608, 4608}, w8});
  t.push_back({"vision/merger/fc1_bias", {4608}, bf16});
  t.push_back({"vision/merger/fc2", {H, 4608}, w8});
  t.push_back({"vision/merger/fc2_bias", {H}, bf16});
  t.push_back({"vision/merger/norm/weight", {1152}, bf16});
  t.push_back({"vision/merger/norm/bias", {1152}, bf16});
  return t;
}

std::vector<ignis_bound_tensor> tower_descriptors(const std::vector<TowerTensor> &tower) {
  std::vector<ignis_bound_tensor> out;
  for (const TowerTensor &n : tower) {
    ignis_bound_tensor t{};
    t.name = n.name.c_str();
    t.qtype = n.qtype;
    t.layout = n.qtype == IGNIS_QTYPE_BF16_CTRL ? IGNIS_LAYOUT_CONTIGUOUS : IGNIS_LAYOUT_ROW_SPLIT;
    t.ndim = static_cast<uint32_t>(n.shape.size());
    for (std::size_t d = 0; d < 4; ++d) {
      t.shape[d] = d < n.shape.size() ? n.shape[d] : 1;
      t.padded_shape[d] = t.shape[d];
    }
    const uint64_t rows = static_cast<uint64_t>(n.shape[0]);
    const uint64_t k = n.shape.size() > 1 ? (static_cast<uint64_t>(n.shape[1]) + 127) / 128 * 128 : 1;
    switch (n.qtype) {
      case IGNIS_QTYPE_Q4G64_F16S: t.bytes = rows * (k / 2 + k / 64 * 2); break;
      case IGNIS_QTYPE_Q5G64_F16S: t.bytes = rows * (k * 5 / 8 + k / 64 * 2); break;
      case IGNIS_QTYPE_Q6G64_F16S: t.bytes = rows * (k * 6 / 8 + k / 64 * 2); break;
      case IGNIS_QTYPE_W8G32_F16S: t.bytes = rows * (k + k / 32 * 2); break;
      default: t.bytes = rows * (n.shape.size() > 1 ? static_cast<uint64_t>(n.shape[1]) : 1) * 2; break;
    }
    out.push_back(t);
  }
  return out;
}

}  // namespace

int main() {
  const std::vector<Named> named = flash_next_tensors();

  // A complete set binds, and each weight is where the program reads it.
  {
    std::vector<int32_t> kinds;
    const ignis_topology topology = flash_next_topology(kinds);
    const auto tensors = descriptors(named);
    std::string error;
    const auto w = ignis::flash_next::bind_flash_next(tensors.data(), tensors.size(), topology, &error);
    check(w != nullptr, "the complete Flash-Next set binds: " + error);
    if (w != nullptr) {
      check(w->layers.size() == 48, "48 layers");
      check(w->layers[3].attention && !w->layers[2].attention, "layer 3 is QSA, layer 2 GDN");
      check(w->layers[3].qsa.q_proj.data == plane_of(named, "layers.3.self_attn.q_proj.weight") &&
                w->layers[3].qsa.q_proj.rows == 12288 && w->layers[3].qsa.q_proj.cols == 2560,
            "QSA q_proj: [24 x 2 x 256, 2560] from its own tensor");
      check(w->layers[3].qsa.indexer.qk_proj.rows == 640, "indexer qk_proj: (4 + 1) x 128 rows");
      check(w->layers[2].gdn.in_proj_a.data == plane_of(named, "layers.2.linear_attn.in_proj_a.weight") &&
                w->layers[2].gdn.in_proj_b.data == plane_of(named, "layers.2.linear_attn.in_proj_b.weight"),
            "GDN in_proj_a and in_proj_b stay apart");
      check(w->layers[2].gdn.norm == plane_of(named, "layers.2.linear_attn.norm.weight"), "GDN norm");
      check(w->layers[0].attn_hc.block_inject == plane_of(named, "layers.0.attn_hyper_connection.block_inject_weight.weight"),
            "attention HC block-inject weight");
      check(w->final_mixer.block_inject == nullptr, "the final mixer has no inject weights");
      check(w->ngram.key_proj.data == plane_of(named, "layers.1.ple.key_proj.weight") &&
                w->ngram.key_proj.rows == 10240,
            "the n-gram projections come from layer 1's PLE");
      check(w->layers[47].moe.router == plane_of(named, "layers.47.mlp.gate.weight") &&
                w->layers[47].moe.shared_down == plane_of(named, "layers.47.mlp.shared_expert.down_proj.weight"),
            "MoE router and shared expert");
      check(w->embed.format == ignis::flash_next::WeightFormat::Fp8RowScale, "embed_tokens FP8");
    }
  }

  // A linear the conversion moved to BF16 binds as BF16.
  {
    std::vector<int32_t> kinds;
    const ignis_topology topology = flash_next_topology(kinds);
    auto tensors = descriptors(named);
    auto &head = tensors[index_of(named, "lm_head.weight")];
    head.qtype = IGNIS_QTYPE_BF16_CTRL;
    head.layout = IGNIS_LAYOUT_CONTIGUOUS;
    std::string error;
    const auto w = ignis::flash_next::bind_flash_next(tensors.data(), tensors.size(), topology, &error);
    check(w != nullptr && w->head.format == ignis::flash_next::WeightFormat::Bf16,
          "a BF16 lm_head binds as BF16: " + error);
  }

  // Refusals, named.
  {
    auto missing = named;
    missing.erase(missing.begin() + static_cast<std::ptrdiff_t>(index_of(named, "layers.5.linear_attn.A_log")));
    const std::string error = bind_error(missing);
    check(error.find("missing bound tensor: layers.5.linear_attn.A_log") != std::string::npos,
          "a missing tensor is named: got \"" + error + "\"");
  }
  {
    auto extra = named;
    extra.push_back({"layers.0.mlp.experts.0.gate_up_proj", {1280, H}, false});
    const std::string error = bind_error(extra);
    check(error.find("extra bound tensor: layers.0.mlp.experts.0.gate_up_proj") != std::string::npos,
          "an expert handed over as a bound tensor is an extra: got \"" + error + "\"");
  }
  {
    auto wrong = named;
    wrong[index_of(named, "layers.7.self_attn.k_proj.weight")].shape = {1024, H};
    const std::string error = bind_error(wrong);
    check(error.find("layers.7.self_attn.k_proj.weight has an unexpected shape (want [512,2560])") != std::string::npos,
          "a mis-shaped tensor is named with the shape it should have: got \"" + error + "\"");
  }
  {
    const std::string error = bind_error(named, [&](std::vector<ignis_bound_tensor> &t) {
      auto &norm = t[index_of(named, "layers.0.attn_hyper_connection.hc_norm.weight")];
      norm.qtype = IGNIS_QTYPE_FP8_E4M3FN_ROW_BF16S;
      norm.layout = IGNIS_LAYOUT_ROW_SCALE;
    });
    check(error.find("layers.0.attn_hyper_connection.hc_norm.weight is not BF16") != std::string::npos,
          "a norm in FP8 is refused: got \"" + error + "\"");
  }
  {
    const std::string error = bind_error(named, [&](std::vector<ignis_bound_tensor> &t) {
      auto &gate = t[index_of(named, "layers.4.mlp.shared_expert.gate_proj.weight")];
      gate.qtype = IGNIS_QTYPE_BF16_CTRL;
      gate.layout = IGNIS_LAYOUT_CONTIGUOUS;
    });
    check(error.find("shared expert runs FP8") != std::string::npos,
          "a BF16 shared expert is refused (its op runs FP8 only): got \"" + error + "\"");
  }
  {
    std::vector<int32_t> kinds;
    ignis_topology topology = flash_next_topology(kinds);
    topology.hyper = {0, 0};
    const auto tensors = descriptors(named);
    std::string error;
    check(ignis::flash_next::bind_flash_next(tensors.data(), tensors.size(), topology, &error) == nullptr &&
              error.find("not a Flash-Next topology") != std::string::npos,
          "a topology without hyper-connections is not Flash-Next's: got \"" + error + "\"");
  }

  // Through the load ABI: the Flash-Next family reaches this binder and its
  // program (kernel/src/flash_next/program.cu), whose plan lines a set that
  // binds gets back; a binder fault comes back by name, the 27B's options
  // and a lane count past the round's widest are refused, and a load
  // without its expert residency is refused before it reserves anything.
  {
    std::vector<int32_t> kinds;
    const ignis_topology topology = flash_next_topology(kinds);
    auto tensors = descriptors(named);
    ignis_model_reservations out{};
    const auto plan = [&](const ignis_model_load_options *options) {
      const int32_t rc = ignis_model_plan_reservations(tensors.data(), tensors.size(), &topology, 8192,
                                                       131072, IGNIS_KV_FORMAT_HQ_E8_2B, options, &out);
      return rc == 0 ? std::string("(planned)") : std::string(ignis_model_last_error());
    };
    const std::string bound = plan(nullptr);
    check(bound == "(planned)", "the load ABI plans a complete Flash-Next set: got \"" + bound + "\"");
    // GitHub #949: Flash-Next runs no Union form, so it plans whatever IGNIS_FN_PROMPT_UNION says.
    set_environment("IGNIS_FN_PROMPT_UNION", "3");
    const std::string union_switch = plan(nullptr);
    set_environment("IGNIS_FN_PROMPT_UNION", nullptr);
    check(union_switch == "(planned)",
          "Flash-Next plans whatever IGNIS_FN_PROMPT_UNION says: got \"" + union_switch + "\"");
    check(out.workspace_bytes > 0 && out.decode_graph_bytes > 0 && out.sampling_bytes > 0 &&
              out.activation_bytes > 0 && out.verify_round_bytes == 0 && out.drafter_round_bytes == 0 &&
              out.media_embedding_bytes == 0,
          "its plan names a workspace, a decode round, sampling and activations, and no 27B line");
    ignis_model_load_options lanes{};
    lanes.size = sizeof(lanes);
    lanes.decode_lanes = 9;
    const std::string wide = plan(&lanes);
    check(wide.find("decode_lanes 9") != std::string::npos,
          "nine decode lanes are refused by name: got \"" + wide + "\"");
    // GitHub #940, the review of #937: the measurement switch IGNIS_MOE_PREFILL, read at each load
    // (process_environment.h): `w8a8` names the integer route, which Qwen4-35B-A3B's trellis experts
    // alone take, so Flash-Next's load refuses it by name; `f16`, its own route, plans; a value the
    // switch does not know is refused by name.
    set_environment("IGNIS_MOE_PREFILL", "w8a8");
    const std::string fn_w8a8 = plan(nullptr);
    set_environment("IGNIS_MOE_PREFILL", "w8a8-split");  // GitHub #959: the same route on its split kernels
    const std::string fn_split = plan(nullptr);
    set_environment("IGNIS_MOE_PREFILL", "f16");
    const std::string fn_f16 = plan(nullptr);
    set_environment("IGNIS_MOE_PREFILL", "int8");
    const std::string fn_unknown = plan(nullptr);
    set_environment("IGNIS_MOE_PREFILL", nullptr);
    check(fn_w8a8.find("IGNIS_MOE_PREFILL=w8a8") != std::string::npos &&
              fn_w8a8.find("Qwen4-35B-A3B") != std::string::npos,
          "IGNIS_MOE_PREFILL=w8a8 refuses Flash-Next's plan by name: got \"" + fn_w8a8 + "\"");
    check(fn_split.find("IGNIS_MOE_PREFILL=w8a8-split") != std::string::npos &&
              fn_split.find("Qwen4-35B-A3B") != std::string::npos,
          "IGNIS_MOE_PREFILL=w8a8-split refuses Flash-Next's plan by name: got \"" + fn_split + "\"");
    check(fn_f16 == "(planned)", "Flash-Next plans under IGNIS_MOE_PREFILL=f16: got \"" + fn_f16 + "\"");
    check(fn_unknown.find("IGNIS_MOE_PREFILL") != std::string::npos && fn_unknown.find("int8") != std::string::npos,
          "an IGNIS_MOE_PREFILL the switch does not know refuses Flash-Next's plan by name: got \"" + fn_unknown + "\"");
    // GitHub #959 round 3: Flash-Next's experts run no integer route, so its load never reads IGNIS_MOE_W8A8_TILES.
    set_environment("IGNIS_MOE_W8A8_TILES", "256");
    const std::string fn_tiles = plan(nullptr);
    set_environment("IGNIS_MOE_W8A8_TILES", nullptr);
    check(fn_tiles == "(planned)", "Flash-Next plans whatever IGNIS_MOE_W8A8_TILES says: got \"" + fn_tiles + "\"");
    // GitHub #846: a slot table in an expert format whose kernel entries this build does not have
    // is refused at load by name, before any launch: the routed experts' and the MTP head's. NVFP4's
    // (GitHub #847) are Qwen4-35B-A3B's routed experts' only.
    ignis_model_load_options formats{};
    formats.size = sizeof(formats);
    formats.expert_format = IGNIS_MOE_FORMAT_NVFP4;
    const std::string routed_nvfp4 = plan(&formats);
    check(routed_nvfp4.find("the routed experts are in the expert format nvfp4, which this build serves for "
                            "Qwen4-35B-A3B only") != std::string::npos,
          "NVFP4 routed experts are refused by name: got \"" + routed_nvfp4 + "\"");
    formats.expert_format = IGNIS_MOE_FORMAT_TRELLIS;
    formats.mtp_expert_format = IGNIS_MOE_FORMAT_NVFP4;
    const std::string head_nvfp4 = plan(&formats);
    check(head_nvfp4.find("the MTP head's experts are in the expert format nvfp4, which this build serves for the "
                          "routed experts only") != std::string::npos,
          "an NVFP4 MTP head is refused by name: got \"" + head_nvfp4 + "\"");
    formats.mtp_expert_format = IGNIS_MOE_FORMAT_TRELLIS;
    check(plan(&formats) == "(planned)", "trellis tables plan as with no options");
    // GitHub #847: NVFP4 activation scales the options name are every layer's pair, each finite and
    // positive, or none: a count other than the model's layers, or a scale of no such value, is
    // refused by name.
    std::vector<float> scales(2 * (topology.num_layers + 1), 0.5F);
    formats.nvfp4_activation_scales = scales.data();
    formats.nvfp4_activation_scale_layers = topology.num_layers + 1;
    const std::string counted = plan(&formats);
    check(counted.find("NVFP4 activation scales for " + std::to_string(topology.num_layers + 1) +
                       " layers, and the model has " + std::to_string(topology.num_layers)) != std::string::npos,
          "scales for a layer too many are refused by name: got \"" + counted + "\"");
    formats.nvfp4_activation_scale_layers = topology.num_layers;
    scales[3] = -1.0F;
    const std::string negative = plan(&formats);
    check(negative.find("layer 1's NVFP4 activation scales") != std::string::npos &&
              negative.find("not finite and positive") != std::string::npos,
          "a negative scale is refused naming its layer: got \"" + negative + "\"");
    scales[3] = 0.5F;
    check(plan(&formats) == "(planned)", "every layer's scales plan");
    formats.nvfp4_activation_scales = nullptr;
    formats.nvfp4_activation_scale_layers = 0;
    // GitHub #797: a size the MoE ops are not built for is refused naming it and the model's value,
    // and a YaRN table is built from the model's trained positions, never from none.
    const auto plan_of = [&](const std::function<void(ignis_topology &)> &change, const RopeArg &rope) {
      std::vector<int32_t> other_kinds;
      ignis_topology other = flash_next_topology(other_kinds);
      change(other);
      ignis_model_load_options asked{};
      asked.size = sizeof(asked);
      asked.rope_scaling_factor = rope.factor;
      asked.rope_scaling_temperature = rope.temperature;
      asked.rope_scaling_beta_fast = rope.beta_fast;
      asked.rope_scaling_beta_slow = rope.beta_slow;
      const int32_t rc = ignis_model_plan_reservations(tensors.data(), tensors.size(), &other, 8192, 131072,
                                                       IGNIS_KV_FORMAT_HQ_E8_2B, &asked, &out);
      return rc == 0 ? std::string("(planned)") : std::string(ignis_model_last_error());
    };
    const std::string routed = plan_of([](ignis_topology &t) { t.moe.experts_per_token = 8; }, {});
    check(routed.find("not for 512 experts, top-8") != std::string::npos &&
              routed.find("Flash-Next (512 experts, top-10") != std::string::npos,
          "top-8 routing is refused by name: got \"" + routed + "\"");
    const std::string yarn4 = plan_of([](ignis_topology &) {}, {4.0F, 0.1F, 32.0F, 1.0F});
    check(yarn4 == "(planned)", "YaRN plans at the model's trained positions: got \"" + yarn4 + "\"");
    const std::string untrained =
        plan_of([](ignis_topology &t) { t.trained_positions = 0; }, {4.0F, 0.1F, 32.0F, 1.0F});
    check(untrained.find("trained_positions is 0") != std::string::npos,
          "YaRN without trained positions is refused by name: got \"" + untrained + "\"");
    ignis_model *model = nullptr;
    const int32_t loaded = ignis_model_load(tensors.data(), tensors.size(), &topology, 8192, 131072,
                                            IGNIS_KV_FORMAT_HQ_E8_2B, nullptr, &model);
    const std::string unresident = ignis_model_last_error();
    check(loaded != 0 && model == nullptr && unresident.find("needs its expert residency") != std::string::npos,
          "a load without its residency is refused by name: got \"" + unresident + "\"");
    // GitHub #557: vision on a Flash-Next load plans its embedding pool, as the 27B's: floored at
    // the envelope's own output (8,192 columns of 2,560 BF16, 64 pages of 128 columns) and rounded
    // up to whole pages, in VRAM under the device residency and none of it under the host's.
    // GitHub #558 (ADR 0087): and nothing else -- the forward's vision inputs ride in memory the
    // text load reserves (below). The attention readouts stay the 27B's.
    check(plan(nullptr) == "(planned)", "the text load plans again");
    const uint64_t text_activations = out.activation_bytes;
    const uint64_t text_workspace = out.workspace_bytes;
    ignis_model_load_options vision{};
    vision.size = sizeof(vision);
    vision.vision_max_tokens = 8192;
    // The tower is the vision companion's (ADR 0087): a vision plan without
    // it is refused naming its first tensor, and a text plan handed it
    // refuses it as an extra.
    const std::string towerless = plan(&vision);
    check(towerless.find("missing bound tensor: vision/patch_embedding") != std::string::npos,
          "a vision plan without the companion's tower is refused by name: got \"" + towerless + "\"");
    const std::vector<TowerTensor> tower = vision_tower();
    const std::vector<ignis_bound_tensor> text_tensors = tensors;
    for (const ignis_bound_tensor &t : tower_descriptors(tower)) {
      tensors.push_back(t);
    }
    const std::string unasked = plan(nullptr);
    check(unasked.find("extra bound tensor: vision/") != std::string::npos,
          "a text plan handed the tower refuses it: got \"" + unasked + "\"");
    const std::string pooled = plan(&vision);
    check(pooled == "(planned)" && out.media_embedding_bytes == 41943040 && out.activation_bytes == text_activations,
          "vision on a Flash-Next load plans the envelope's pool and no other byte: got \"" + pooled + "\", " +
              std::to_string(out.media_embedding_bytes) + " pool bytes, activations " +
              std::to_string(out.activation_bytes) + " against " + std::to_string(text_activations));
    vision.vision_embedding_pool_bytes = 50000000;
    const std::string asked = plan(&vision);
    check(asked == "(planned)" && out.media_embedding_bytes == 50462720,
          "a pool asked past the floor is rounded up to whole pages: got \"" + asked + "\", " +
              std::to_string(out.media_embedding_bytes));
    vision.vision_residency = IGNIS_VISION_RESIDENCY_HOST;
    const std::string hosted = plan(&vision);
    check(hosted == "(planned)" && out.media_embedding_bytes == 0 && out.activation_bytes == text_activations,
          "a host-resident pool leaves the VRAM plan: got \"" + hosted + "\", " +
              std::to_string(out.media_embedding_bytes));
    // GitHub #558 (ADR 0087): a vision load reserves nothing a text load does not -- a chunk's
    // three axes and media rows ride in the decode graph scratch, a round's rope deltas in its
    // positions' alignment, the verify round's axis records in the prefill scratch -- so on the
    // RTX 5090 profile's settings (8,192-token chunks, 589,824 tokens of context, three lanes,
    // hq-e8-2b), with the MTP head drafting 3 and without, every line of a vision load is the text
    // load's but a VRAM-resident embedding pool: the plan leaves the expert cache the same bytes.
    {
      const std::vector<Named> head_named = mtp_head_tensors();
      const std::vector<ignis_bound_tensor> head = descriptors(head_named);
      const auto lines = [&](bool mtp, bool with_vision, uint32_t residency, ignis_model_reservations *r) {
        std::vector<ignis_bound_tensor> set = text_tensors;
        if (mtp) set.insert(set.end(), head.begin(), head.end());
        if (with_vision) {
          for (const ignis_bound_tensor &t : tower_descriptors(tower)) set.push_back(t);
        }
        ignis_model_load_options o{};
        o.size = sizeof(o);
        o.decode_lanes = 3;
        if (mtp) {
          o.speculative_backend = IGNIS_SPECULATIVE_MTP;
          o.draft_tokens = 3;
        }
        if (with_vision) {
          o.vision_max_tokens = 32768;
          o.vision_residency = residency;
        }
        *r = ignis_model_reservations{};
        const int32_t rc = ignis_model_plan_reservations(set.data(), set.size(), &topology, 8192, 589824,
                                                         IGNIS_KV_FORMAT_HQ_E8_2B, &o, r);
        return rc == 0 ? std::string("(planned)") : std::string(ignis_model_last_error());
      };
      for (const bool mtp : {false, true}) {
        ignis_model_reservations text{}, host{}, device{};
        const std::string a = lines(mtp, false, 0, &text);
        const std::string b = lines(mtp, true, IGNIS_VISION_RESIDENCY_HOST, &host);
        const std::string c = lines(mtp, true, IGNIS_VISION_RESIDENCY_DEVICE, &device);
        const auto same = [&](const ignis_model_reservations &v) {
          return v.workspace_bytes == text.workspace_bytes && v.sampling_bytes == text.sampling_bytes &&
                 v.decode_graph_bytes == text.decode_graph_bytes && v.activation_bytes == text.activation_bytes &&
                 v.verify_round_bytes == text.verify_round_bytes && v.drafter_round_bytes == text.drafter_round_bytes;
        };
        const std::string at = std::string(mtp ? "MTP" : "no speculation") + " at the RTX 5090's settings";
        check(a == "(planned)" && b == "(planned)" && c == "(planned)",
              at + ": planned: \"" + a + "\", \"" + b + "\", \"" + c + "\"");
        check(same(host) && host.media_embedding_bytes == 0,
              at + ": a host vision load plans every line of the text load's: activations " +
                  std::to_string(host.activation_bytes) + " against " + std::to_string(text.activation_bytes) +
                  ", decode graph " + std::to_string(host.decode_graph_bytes) + " against " +
                  std::to_string(text.decode_graph_bytes) + ", verify round " +
                  std::to_string(host.verify_round_bytes) + " against " + std::to_string(text.verify_round_bytes));
        // The pool of a 32,768-token envelope at 2,560 BF16 columns: 256 pages of 128.
        check(same(device) && device.media_embedding_bytes == 167772160,
              at + ": a device vision load adds its embedding pool alone: " +
                  std::to_string(device.media_embedding_bytes));
        check(!mtp || text.verify_round_bytes > 0, at + ": the MTP load plans its verify round");
        std::printf("  %s: workspace %llu, decode graph %llu, activations %llu, verify round %llu bytes, "
                    "vision on or off\n",
                    at.c_str(), static_cast<unsigned long long>(text.workspace_bytes),
                    static_cast<unsigned long long>(text.decode_graph_bytes),
                    static_cast<unsigned long long>(text.activation_bytes),
                    static_cast<unsigned long long>(text.verify_round_bytes));
      }
    }
    // GitHub #806: Qwen4-35B-A3B's load binds and plans its own head, at its own dimensions, and
    // refuses Flash-Next's by the tensor that differs.
    {
      std::vector<int32_t> qwen4_kinds;
      const ignis_topology qwen4 = flash_next_topology(qwen4_kinds, kQwen4);
      const std::vector<Named> trunk = flash_next_tensors(kQwen4);
      const auto planned = [&](const std::vector<Named> &head, ignis_model_reservations *r) {
        std::vector<ignis_bound_tensor> set = descriptors(trunk);
        const std::vector<ignis_bound_tensor> mtp = descriptors(head);
        set.insert(set.end(), mtp.begin(), mtp.end());
        ignis_model_load_options o{};
        o.size = sizeof(o);
        o.decode_lanes = 3;
        if (!head.empty()) {
          o.speculative_backend = IGNIS_SPECULATIVE_MTP;
          o.draft_tokens = 3;
        }
        *r = ignis_model_reservations{};
        const int32_t rc = ignis_model_plan_reservations(set.data(), set.size(), &qwen4, 8192, 1048576,
                                                         IGNIS_KV_FORMAT_HQ_E8_2B, &o, r);
        return rc == 0 ? std::string("(planned)") : std::string(ignis_model_last_error());
      };
      ignis_model_reservations off{}, on{};
      const std::string plain = planned({}, &off), own = planned(mtp_head_tensors(kQwen4), &on);
      check(plain == "(planned)" && own == "(planned)", "Qwen4-35B-A3B plans without its head and with it: \"" + plain +
                                                            "\", \"" + own + "\"");
      check(on.verify_round_bytes > off.verify_round_bytes, "Qwen4-35B-A3B: the MTP load plans its verify round");
      const std::string other = planned(mtp_head_tensors(), &on);
      check(other.find("mtp.") != std::string::npos, "Flash-Next's head is refused by name: got \"" + other + "\"");
      // GitHub #847: Qwen4-35B-A3B's routed experts in NVFP4 have their kernels, which take every
      // layer's activation scales: a load that names none is refused by name, before any launch.
      {
        const std::vector<ignis_bound_tensor> set = descriptors(trunk);
        ignis_model_load_options o{};
        o.size = sizeof(o);
        o.expert_format = IGNIS_MOE_FORMAT_NVFP4;
        ignis_model_reservations r{};
        const int32_t rc = ignis_model_plan_reservations(set.data(), set.size(), &qwen4, 8192, 1048576,
                                                         IGNIS_KV_FORMAT_HQ_E8_2B, &o, &r);
        const std::string refused = rc == 0 ? std::string("(planned)") : std::string(ignis_model_last_error());
        check(refused.find("the routed experts are in the expert format nvfp4, and the load names no activation "
                           "scales") != std::string::npos,
              "Qwen4-35B-A3B's NVFP4 experts without activation scales are refused by name: got \"" + refused + "\"");
        // GitHub #847: with every layer's pair named, the load plans.
        std::vector<float> scales(2 * qwen4.num_layers, 0.25F);
        o.nvfp4_activation_scales = scales.data();
        o.nvfp4_activation_scale_layers = qwen4.num_layers;
        const int32_t named = ignis_model_plan_reservations(set.data(), set.size(), &qwen4, 8192, 1048576,
                                                            IGNIS_KV_FORMAT_HQ_E8_2B, &o, &r);
        check(named == 0, "Qwen4-35B-A3B's NVFP4 experts with every layer's activation scales plan: got \"" +
                              std::string(named == 0 ? "(planned)" : ignis_model_last_error()) + "\"");
        // GitHub #939: the NVFP4 load reads IGNIS_NVFP4_PROMPT_SCALES and IGNIS_NVFP4_PROMPT_KERNEL; a
        // value either does not know refuses it by name, and a trellis load, which runs neither, plans
        // whatever they say. Each row's own scale runs on the reference kernels alone in this build.
        const auto with = [&](const char *scales_switch, const char *kernel_switch, uint32_t format) {
          set_environment("IGNIS_NVFP4_PROMPT_SCALES", scales_switch);
          set_environment("IGNIS_NVFP4_PROMPT_KERNEL", kernel_switch);
          ignis_model_load_options f = o;
          f.expert_format = format;
          if (format != IGNIS_MOE_FORMAT_NVFP4) {
            f.nvfp4_activation_scales = nullptr;
            f.nvfp4_activation_scale_layers = 0;
          }
          const int32_t planned = ignis_model_plan_reservations(set.data(), set.size(), &qwen4, 8192, 1048576,
                                                                IGNIS_KV_FORMAT_HQ_E8_2B, &f, &r);
          const std::string got = planned == 0 ? std::string("(planned)") : std::string(ignis_model_last_error());
          set_environment("IGNIS_NVFP4_PROMPT_SCALES", nullptr);
          set_environment("IGNIS_NVFP4_PROMPT_KERNEL", nullptr);
          return got;
        };
        for (const auto &[scales_switch, kernel_switch] :
             {std::pair<const char *, const char *>{"static", nullptr}, {"static", "mma"}, {"static", "reference"},
              {"token", "reference"}}) {
          const std::string got = with(scales_switch, kernel_switch, IGNIS_MOE_FORMAT_NVFP4);
          check(got == "(planned)", std::string("the NVFP4 load plans under IGNIS_NVFP4_PROMPT_SCALES=") + scales_switch +
                                        " IGNIS_NVFP4_PROMPT_KERNEL=" + (kernel_switch ? kernel_switch : "(unset)") +
                                        ": got \"" + got + "\"");
        }
        const std::string token_mma = with("token", nullptr, IGNIS_MOE_FORMAT_NVFP4);
        check(token_mma.find("IGNIS_NVFP4_PROMPT_KERNEL=reference") != std::string::npos,
              "each row's own scale on the tensor-core kernel is refused by name in this build: got \"" + token_mma + "\"");
        for (const char *name : {"IGNIS_NVFP4_PROMPT_SCALES", "IGNIS_NVFP4_PROMPT_KERNEL"}) {
          const bool scales_switch = std::string(name) == "IGNIS_NVFP4_PROMPT_SCALES";
          const char *bad_scales = scales_switch ? "layer" : nullptr;
          const char *bad_kernel = scales_switch ? nullptr : "fast";
          const std::string unknown = with(bad_scales, bad_kernel, IGNIS_MOE_FORMAT_NVFP4);
          check(unknown.find(name) != std::string::npos,
                std::string("a value ") + name + " does not know refuses the NVFP4 load by name: got \"" + unknown + "\"");
          const std::string trellis = with(bad_scales, bad_kernel, IGNIS_MOE_FORMAT_TRELLIS);
          check(trellis == "(planned)", std::string("a trellis load plans whatever ") + name + " says: got \"" + trellis + "\"");
        }
        // GitHub #940: an NVFP4 file's experts have their own prompt entry, which reads no route, so its
        // load plans under IGNIS_MOE_PREFILL=w8a8 (and w8a8-split, GitHub #959) as under f16; a trellis load
        // plans each, w8a8 its default.
        for (const char *route : {"w8a8", "w8a8-split", "f16"}) {
          set_environment("IGNIS_MOE_PREFILL", route);
          const std::string nvfp4 = with("static", nullptr, IGNIS_MOE_FORMAT_NVFP4);
          const std::string trellis = with("static", nullptr, IGNIS_MOE_FORMAT_TRELLIS);
          set_environment("IGNIS_MOE_PREFILL", nullptr);
          check(nvfp4 == "(planned)" && trellis == "(planned)",
                std::string("Qwen4-35B-A3B's NVFP4 and trellis loads plan under IGNIS_MOE_PREFILL=") + route + ": got \"" +
                    nvfp4 + "\", \"" + trellis + "\"");
        }
        set_environment("IGNIS_MOE_PREFILL", "W8A8");
        const std::string unknown_route = with("static", nullptr, IGNIS_MOE_FORMAT_TRELLIS);
        set_environment("IGNIS_MOE_PREFILL", nullptr);
        check(unknown_route.find("IGNIS_MOE_PREFILL") != std::string::npos,
              "an IGNIS_MOE_PREFILL the switch does not know refuses Qwen4-35B-A3B's plan by name: got \"" + unknown_route +
                  "\"");
        // GitHub #959 round 3: IGNIS_MOE_W8A8_TILES, read at a load whose prompt runs the integer route: the
        // trellis load plans under each of its values and refuses one it does not know by name; the NVFP4
        // load, whose experts run their own entry, and a trellis load on f16 plan whatever it says.
        for (const char *tiles : {"64", "down", "128", "128-barrier", "128-ahead", "128-split", "128-hybrid"}) {
          set_environment("IGNIS_MOE_W8A8_TILES", tiles);
          const std::string trellis = with("static", nullptr, IGNIS_MOE_FORMAT_TRELLIS);
          set_environment("IGNIS_MOE_W8A8_TILES", nullptr);
          check(trellis == "(planned)",
                std::string("Qwen4-35B-A3B's trellis load plans under IGNIS_MOE_W8A8_TILES=") + tiles + ": got \"" + trellis + "\"");
        }
        set_environment("IGNIS_MOE_W8A8_TILES", "256");
        const std::string unknown_tiles = with("static", nullptr, IGNIS_MOE_FORMAT_TRELLIS);
        const std::string nvfp4_tiles = with("static", nullptr, IGNIS_MOE_FORMAT_NVFP4);
        set_environment("IGNIS_MOE_PREFILL", "f16");
        const std::string f16_tiles = with("static", nullptr, IGNIS_MOE_FORMAT_TRELLIS);
        set_environment("IGNIS_MOE_PREFILL", nullptr);
        set_environment("IGNIS_MOE_W8A8_TILES", nullptr);
        check(unknown_tiles.find("IGNIS_MOE_W8A8_TILES") != std::string::npos && unknown_tiles.find("256") != std::string::npos,
              "an IGNIS_MOE_W8A8_TILES the switch does not know refuses Qwen4-35B-A3B's trellis plan by name: got \"" +
                  unknown_tiles + "\"");
        check(nvfp4_tiles == "(planned)" && f16_tiles == "(planned)",
              "the NVFP4 load and the trellis load on f16 plan whatever IGNIS_MOE_W8A8_TILES says: got \"" + nvfp4_tiles + "\", \"" +
                  f16_tiles + "\"");
        // Round 4: IGNIS_MOE_W8A8_DOWN_WAVE, a wave's tokens (a multiple of 64): the trellis load plans under one
        // and refuses a value that is not, by name.
        set_environment("IGNIS_MOE_W8A8_DOWN_WAVE", "128");
        const std::string wave = with("static", nullptr, IGNIS_MOE_FORMAT_TRELLIS);
        set_environment("IGNIS_MOE_W8A8_DOWN_WAVE", "100");
        const std::string bad_wave = with("static", nullptr, IGNIS_MOE_FORMAT_TRELLIS);
        set_environment("IGNIS_MOE_W8A8_DOWN_WAVE", nullptr);
        check(wave == "(planned)", "Qwen4-35B-A3B's trellis load plans under IGNIS_MOE_W8A8_DOWN_WAVE=128: got \"" + wave + "\"");
        check(bad_wave.find("IGNIS_MOE_W8A8_DOWN_WAVE") != std::string::npos && bad_wave.find("100") != std::string::npos,
              "an IGNIS_MOE_W8A8_DOWN_WAVE that is not a multiple of 64 refuses Qwen4-35B-A3B's trellis plan by name: got \"" +
                  bad_wave + "\"");
      }
      // GitHub #880: FP8 prompt activations plan a chunk's codes and scales at the widest input a
      // matrix that takes them reads (4,096: the GDN's and the attention's output projections)
      // beside the prefill scratch's peak; GitHub #941: and the shared expert's workspace on the
      // activations' line (x's codes and scales and h's at the 8,192-row chunk, the SwiGLU in the gate
      // and up product's epilogue: 21,037,056 bytes), and nothing else. GitHub #942: INT8 activations
      // (3) plan the same scratch, their own shared workspace (x's and h's INT8 codes and scales, gate
      // and up in fp32: 54,591,488 bytes), and the INT8 copies of the five dense matrices and the shared experts on the
      // dense prefill's line: the five's codes 1,258,291,200 and fp32 row scales 2,129,920, the
      // shared experts' 125,829,120 and 491,520, and (GitHub #943, the mixes following the dense
      // route) the 80 hyper-connection mixes' down and up products, 2,098,176 and 2,129,920 bytes
      // each: 1,724,989,440 in all; `auto` (2) plans the FP8 route on compute
      // capability 12 and the INT8 one below it. Past INT8 a value is refused by name.
      const auto activations = [&](uint32_t value, ignis_model_reservations *r) {
        const std::vector<ignis_bound_tensor> set = descriptors(trunk);
        ignis_model_load_options o{};
        o.size = sizeof(o);
        o.decode_lanes = 3;
        o.prefill_dense_activations = value;
        *r = ignis_model_reservations{};
        const int32_t rc = ignis_model_plan_reservations(set.data(), set.size(), &qwen4, 8192, 1048576,
                                                         IGNIS_KV_FORMAT_HQ_E8_2B, &o, r);
        return rc == 0 ? std::string("(planned)") : std::string(ignis_model_last_error());
      };
      ignis_model_reservations bf16{}, fp8{}, odd{};
      const std::string bf16_plan = activations(IGNIS_PREFILL_DENSE_ACTIVATIONS_BF16, &bf16);
      const std::string fp8_plan = activations(IGNIS_PREFILL_DENSE_ACTIVATIONS_FP8, &fp8);
      check(bf16_plan == "(planned)" && fp8_plan == "(planned)",
            "Qwen4-35B-A3B plans BF16 and FP8 prompt activations: \"" + bf16_plan + "\", \"" + fp8_plan + "\"");
      check(bf16.workspace_bytes == off.workspace_bytes && bf16.activation_bytes == off.activation_bytes,
            "BF16 prompt activations plan what a load without the option does");
      check(fp8.workspace_bytes - bf16.workspace_bytes == 8192ULL * 4096 + 8192 * 4,
            "FP8 prompt activations widen the prefill scratch by an 8,192-row chunk's codes and scales: " +
                std::to_string(fp8.workspace_bytes - bf16.workspace_bytes) + " bytes");
      check(fp8.activation_bytes - bf16.activation_bytes == 21037056ULL,
            "FP8 prompt activations plan the shared expert's workspace: " +
                std::to_string(fp8.activation_bytes - bf16.activation_bytes) + " bytes");
      check(fp8.decode_graph_bytes == bf16.decode_graph_bytes && fp8.sampling_bytes == bf16.sampling_bytes &&
                fp8.trellis_dense_bytes == 0 && bf16.trellis_dense_bytes == 0,
            "FP8 prompt activations move no other line, and neither plans an INT8 copy");
      ignis_model_reservations int8{}, automatic{};
      const std::string int8_plan = activations(IGNIS_PREFILL_DENSE_ACTIVATIONS_INT8, &int8);
      check(int8_plan == "(planned)", "Qwen4-35B-A3B plans INT8 prompt activations: \"" + int8_plan + "\"");
      // GitHub #971: the dense matrices' and the shared expert's INT8 copies are their calls' own, so
      // the dense prefill's line holds the 80 mixes' alone (the mixes follow the dense products),
      // 338,247,680 bytes where it held 1,724,989,440.
      check(int8.trellis_dense_bytes == 338247680ULL,
            "INT8 prompt activations plan the mixes' INT8 copies alone on the dense prefill's line: " +
                std::to_string(int8.trellis_dense_bytes) + " bytes");
      // GitHub #942's lever: each beside the split's workspace on this card (the prefill scratch's for
      // the dense products, the shared expert's for its two); the shared expert's own INT8 workspace
      // keeps gate and up in fp32, 54,591,488 bytes, where the FP8 route's folds them (#941's lever).
      // GitHub #971: and each beside its calls' INT8 copies: the prefill scratch the largest matrix's
      // (8,192 rows of 2,048 inputs, 16,809,984 bytes), the shared expert's workspace its gate above
      // up and its down (2,101,248 and 1,056,768).
      const uint64_t split = ignis_dense_rowscale_split_bytes();
      const uint64_t call_copy = ignis_dense_rowscale_weight_bytes(2048, 8192);
      const uint64_t shared_copies = ignis_dense_rowscale_weight_bytes(2048, 1024) + ignis_dense_rowscale_weight_bytes(512, 2048);
      check(split > 0 && call_copy == 16809984ULL && shared_copies == 3158016ULL &&
                int8.workspace_bytes == fp8.workspace_bytes + split + call_copy &&
                int8.activation_bytes == bf16.activation_bytes + 54591488ULL + shared_copies + split &&
                int8.decode_graph_bytes == bf16.decode_graph_bytes && int8.sampling_bytes == bf16.sampling_bytes,
            "INT8 prompt activations plan the FP8 route's scratch and their own shared workspace, each with the "
            "split's " + std::to_string(split) + " bytes and its calls' INT8 copies, and no other line: " +
                std::to_string(int8.workspace_bytes - fp8.workspace_bytes) + " and " +
                std::to_string(int8.activation_bytes - bf16.activation_bytes));
      int device = 0, major = 0;
      if (cudaGetDevice(&device) == cudaSuccess) {
        (void)cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
      }
      const std::string auto_plan = activations(IGNIS_PREFILL_DENSE_ACTIVATIONS_AUTO, &automatic);
      const ignis_model_reservations &by_card = major == 12 ? fp8 : int8;
      check(auto_plan == "(planned)" && automatic.trellis_dense_bytes == by_card.trellis_dense_bytes &&
                automatic.workspace_bytes == by_card.workspace_bytes,
            "auto prompt activations plan " + std::string(major == 12 ? "FP8's" : "INT8's") + " lines on compute capability " +
                std::to_string(major) + ": \"" + auto_plan + "\"");
      // GitHub #971: a trellis file's default, INT8 on compute capability 8 to 11 and BF16 on any other.
      ignis_model_reservations below{};
      const std::string below_plan = activations(IGNIS_PREFILL_DENSE_ACTIVATIONS_INT8_BELOW_12, &below);
      const ignis_model_reservations &below_card = major >= 8 && major < 12 ? int8 : bf16;
      check(below_plan == "(planned)" && below.trellis_dense_bytes == below_card.trellis_dense_bytes &&
                below.workspace_bytes == below_card.workspace_bytes && below.activation_bytes == below_card.activation_bytes,
            "INT8 below compute capability 12 plans " + std::string(major >= 8 && major < 12 ? "INT8's" : "BF16's") +
                " lines on compute capability " + std::to_string(major) + ": \"" + below_plan + "\"");
      const std::string past_dense = activations(5, &odd);
      check(past_dense.find("prefill_dense_activations 5") != std::string::npos,
            "a prompt activation value past the last is refused by name: got \"" + past_dense + "\"");
      // GitHub #856: the measurement switch IGNIS_FN_FIXED_SLOTS is a Flash-Next program's: a value
      // it does not know refuses Qwen4-35B-A3B's plan by name, and the 27B, which never reads it,
      // plans as if it were unset.
      set_environment("IGNIS_FN_FIXED_SLOTS", "2");
      const std::string unknown_switch = activations(IGNIS_PREFILL_DENSE_ACTIVATIONS_BF16, &odd);
      const std::string the_27b_plan = plan_27b();
      set_environment("IGNIS_FN_FIXED_SLOTS", nullptr);
      check(unknown_switch.find("IGNIS_FN_FIXED_SLOTS") != std::string::npos,
            "an IGNIS_FN_FIXED_SLOTS the switch does not know refuses Qwen4-35B-A3B's plan by name: got \"" + unknown_switch +
                "\"");
      check(the_27b_plan == "(planned)",
            "the 27B plans whatever IGNIS_FN_FIXED_SLOTS says: got \"" + the_27b_plan + "\"");
      check(plan_27b() == "(planned)", "the 27B plans with IGNIS_FN_FIXED_SLOTS unset");
      // GitHub #931: so is IGNIS_FN_INDEXER_MMA.
      set_environment("IGNIS_FN_INDEXER_MMA", "2");
      const std::string unknown_route = activations(IGNIS_PREFILL_DENSE_ACTIVATIONS_BF16, &odd);
      const std::string the_27b_route_plan = plan_27b();
      set_environment("IGNIS_FN_INDEXER_MMA", "0");
      const std::string fma_route = activations(IGNIS_PREFILL_DENSE_ACTIVATIONS_BF16, &odd);
      set_environment("IGNIS_FN_INDEXER_MMA", nullptr);
      check(unknown_route.find("IGNIS_FN_INDEXER_MMA") != std::string::npos,
            "an IGNIS_FN_INDEXER_MMA the switch does not know refuses Qwen4-35B-A3B's plan by name: got \"" +
                unknown_route + "\"");
      check(fma_route == "(planned)", "Qwen4-35B-A3B plans with IGNIS_FN_INDEXER_MMA=0: got \"" + fma_route + "\"");
      check(the_27b_route_plan == "(planned)",
            "the 27B plans whatever IGNIS_FN_INDEXER_MMA says: got \"" + the_27b_route_plan + "\"");
      // GitHub #943: so is IGNIS_PREFILL_HC_ACTIVATIONS; `fp8` and `bf16` plan what the switch unset does
      // (the 8-bit route's codes ride the mix's own scratch); GitHub #942: `int8` plans the 80 mixes'
      // INT8 copies on the dense prefill's line, 338,247,680 bytes, and nothing else, and `bf16` under
      // INT8 dense products leaves that line empty (GitHub #971: the dense matrices' and the shared
      // experts' copies are their calls').
      set_environment("IGNIS_PREFILL_HC_ACTIVATIONS", "fp16");
      const std::string unknown_hc = activations(IGNIS_PREFILL_DENSE_ACTIVATIONS_BF16, &odd);
      const std::string the_27b_hc_plan = plan_27b();
      set_environment("IGNIS_PREFILL_HC_ACTIVATIONS", "int8");
      ignis_model_reservations hc_int8{}, dense_int8_hc_bf16{};
      const std::string int8_hc = activations(IGNIS_PREFILL_DENSE_ACTIVATIONS_BF16, &hc_int8);
      ignis_model_reservations hc_fp8{}, hc_bf16{};
      set_environment("IGNIS_PREFILL_HC_ACTIVATIONS", "fp8");
      const std::string fp8_hc = activations(IGNIS_PREFILL_DENSE_ACTIVATIONS_BF16, &hc_fp8);
      set_environment("IGNIS_PREFILL_HC_ACTIVATIONS", "bf16");
      const std::string bf16_hc = activations(IGNIS_PREFILL_DENSE_ACTIVATIONS_FP8, &hc_bf16);
      const std::string int8_dense_bf16_hc = activations(IGNIS_PREFILL_DENSE_ACTIVATIONS_INT8, &dense_int8_hc_bf16);
      set_environment("IGNIS_PREFILL_HC_ACTIVATIONS", nullptr);
      check(unknown_hc.find("IGNIS_PREFILL_HC_ACTIVATIONS") != std::string::npos,
            "an IGNIS_PREFILL_HC_ACTIVATIONS the switch does not know refuses Qwen4-35B-A3B's plan by name: got \"" +
                unknown_hc + "\"");
      check(the_27b_hc_plan == "(planned)",
            "the 27B plans whatever IGNIS_PREFILL_HC_ACTIVATIONS says: got \"" + the_27b_hc_plan + "\"");
      check(int8_hc == "(planned)" && hc_int8.trellis_dense_bytes == 338247680ULL &&
                hc_int8.workspace_bytes == bf16.workspace_bytes && hc_int8.activation_bytes == bf16.activation_bytes,
            "IGNIS_PREFILL_HC_ACTIVATIONS=int8 plans the mixes' INT8 copies and nothing else: \"" + int8_hc + "\", " +
                std::to_string(hc_int8.trellis_dense_bytes) + " bytes");
      check(int8_dense_bf16_hc == "(planned)" && dense_int8_hc_bf16.trellis_dense_bytes == 0 &&
                dense_int8_hc_bf16.workspace_bytes == int8.workspace_bytes &&
                dense_int8_hc_bf16.activation_bytes == int8.activation_bytes,
            "IGNIS_PREFILL_HC_ACTIVATIONS=bf16 under INT8 dense products plans no copy a load holds, and the INT8 "
            "products' scratch: " + std::to_string(dense_int8_hc_bf16.trellis_dense_bytes) + " bytes");
      check(fp8_hc == "(planned)" && bf16_hc == "(planned)",
            "Qwen4-35B-A3B plans IGNIS_PREFILL_HC_ACTIVATIONS=fp8 and =bf16: \"" + fp8_hc + "\", \"" + bf16_hc + "\"");
      check(hc_fp8.workspace_bytes == bf16.workspace_bytes && hc_fp8.activation_bytes == bf16.activation_bytes &&
                hc_bf16.workspace_bytes == fp8.workspace_bytes && hc_bf16.activation_bytes == fp8.activation_bytes,
            "the hyper-connections' 8-bit products move no line of the plan");
      // GitHub #944: the mixes' own option, prefill_hc_activations, wins over the dense option: under
      // INT8 dense products its `auto` plans the copies of the dense matrices and shared experts alone,
      // 1,386,741,760 bytes, on compute capability 12 (the mixes take FP8, on no copy), as `bf16` does on
      // every card, and from GitHub #971 the mixes' copies with them on 8 to 11, where it takes INT8, all
      // 1,724,989,440; `int8` plans the mixes' 338,247,680 under BF16 dense products and
      // nothing else; FOLLOW, a zeroed option's, plans all 1,724,989,440 as before; the switch, set,
      // wins over the option; a code past AUTO is refused by name.
      const auto mixes = [&](uint32_t dense, uint32_t hc, ignis_model_reservations *r) {
        const std::vector<ignis_bound_tensor> set = descriptors(trunk);
        ignis_model_load_options o{};
        o.size = sizeof(o);
        o.decode_lanes = 3;
        o.prefill_dense_activations = dense;
        o.prefill_hc_activations = hc;
        *r = ignis_model_reservations{};
        const int32_t rc = ignis_model_plan_reservations(set.data(), set.size(), &qwen4, 8192, 1048576,
                                                         IGNIS_KV_FORMAT_HQ_E8_2B, &o, r);
        return rc == 0 ? std::string("(planned)") : std::string(ignis_model_last_error());
      };
      ignis_model_reservations field_auto{}, field_bf16{}, field_int8{}, field_follow{}, by_switch{};
      const std::string auto_field =
          mixes(IGNIS_PREFILL_DENSE_ACTIVATIONS_INT8, IGNIS_PREFILL_HC_ACTIVATIONS_AUTO, &field_auto);
      const std::string bf16_field =
          mixes(IGNIS_PREFILL_DENSE_ACTIVATIONS_INT8, IGNIS_PREFILL_HC_ACTIVATIONS_BF16, &field_bf16);
      const std::string int8_field =
          mixes(IGNIS_PREFILL_DENSE_ACTIVATIONS_BF16, IGNIS_PREFILL_HC_ACTIVATIONS_INT8, &field_int8);
      const std::string follow_field =
          mixes(IGNIS_PREFILL_DENSE_ACTIVATIONS_INT8, IGNIS_PREFILL_HC_ACTIVATIONS_FOLLOW, &field_follow);
      set_environment("IGNIS_PREFILL_HC_ACTIVATIONS", "int8");
      const std::string switch_field =
          mixes(IGNIS_PREFILL_DENSE_ACTIVATIONS_BF16, IGNIS_PREFILL_HC_ACTIVATIONS_BF16, &by_switch);
      set_environment("IGNIS_PREFILL_HC_ACTIVATIONS", nullptr);
      const std::string five = mixes(IGNIS_PREFILL_DENSE_ACTIVATIONS_BF16, 5, &odd);
      int hc_major = 0;
      {
        int hc_device = 0;
        if (cudaGetDevice(&hc_device) == cudaSuccess) {
          (void)cudaDeviceGetAttribute(&hc_major, cudaDevAttrComputeCapabilityMajor, hc_device);
        }
      }
      const uint64_t auto_bytes = hc_major >= 8 && hc_major < 12 ? 338247680ULL : 0ULL;
      check(auto_field == "(planned)" && field_auto.trellis_dense_bytes == auto_bytes &&
                bf16_field == "(planned)" && field_bf16.trellis_dense_bytes == 0,
            "prefill_hc_activations bf16 under INT8 dense products plans no copy a load holds, and auto the card's: \"" + auto_field +
                "\", " + std::to_string(field_auto.trellis_dense_bytes) + " and " +
                std::to_string(field_bf16.trellis_dense_bytes) + " bytes");
      check(int8_field == "(planned)" && field_int8.trellis_dense_bytes == 338247680ULL &&
                field_int8.workspace_bytes == bf16.workspace_bytes && field_int8.activation_bytes == bf16.activation_bytes,
            "prefill_hc_activations int8 plans the mixes' INT8 copies and nothing else: \"" + int8_field + "\", " +
                std::to_string(field_int8.trellis_dense_bytes) + " bytes");
      check(follow_field == "(planned)" && field_follow.trellis_dense_bytes == 338247680ULL,
            "prefill_hc_activations follow under INT8 dense products plans the mixes' copies, as before the option: " +
                std::to_string(field_follow.trellis_dense_bytes) + " bytes");
      check(switch_field == "(planned)" && by_switch.trellis_dense_bytes == 338247680ULL,
            "IGNIS_PREFILL_HC_ACTIVATIONS=int8 wins over prefill_hc_activations bf16: " +
                std::to_string(by_switch.trellis_dense_bytes) + " bytes");
      check(five.find("prefill_hc_activations 5") != std::string::npos,
            "a prefill_hc_activations code past auto is refused by name: got \"" + five + "\"");
      // And the format each code takes, by the dense route and the card (flash_next_internal.h's
      // hc_prompt_format), on the cards the RTX 5090 is not: auto is FP8 on compute capability 12 and,
      // from GitHub #971, INT8 on 8 to 11, whatever the dense products take, BF16 on a capability it
      // cannot read (0) or does not know; the named codes refuse a card without their image.
      {
        namespace fnx = ignis::flash_next;
        using fnx::PromptEightBit;
        struct Row {
          uint32_t code;
          bool dense_fp8, dense_int8;
          int major;
          PromptEightBit format;
          bool named;
        };
        const Row rows[] = {
            {IGNIS_PREFILL_HC_ACTIVATIONS_AUTO, false, false, 12, PromptEightBit::Fp8, false},
            {IGNIS_PREFILL_HC_ACTIVATIONS_AUTO, false, true, 12, PromptEightBit::Fp8, false},
            {IGNIS_PREFILL_HC_ACTIVATIONS_AUTO, false, true, 8, PromptEightBit::Int8, false},
            {IGNIS_PREFILL_HC_ACTIVATIONS_AUTO, false, false, 8, PromptEightBit::Int8, false},
            {IGNIS_PREFILL_HC_ACTIVATIONS_AUTO, true, false, 9, PromptEightBit::Int8, false},
            {IGNIS_PREFILL_HC_ACTIVATIONS_AUTO, false, false, 11, PromptEightBit::Int8, false},
            {IGNIS_PREFILL_HC_ACTIVATIONS_AUTO, false, false, 7, PromptEightBit::Off, false},
            {IGNIS_PREFILL_HC_ACTIVATIONS_AUTO, false, false, 0, PromptEightBit::Off, false},
            {IGNIS_PREFILL_HC_ACTIVATIONS_AUTO, false, false, 13, PromptEightBit::Off, false},
            {IGNIS_PREFILL_HC_ACTIVATIONS_FOLLOW, true, false, 12, PromptEightBit::Fp8, false},
            {IGNIS_PREFILL_HC_ACTIVATIONS_FOLLOW, false, true, 8, PromptEightBit::Int8, false},
            {IGNIS_PREFILL_HC_ACTIVATIONS_FOLLOW, false, false, 12, PromptEightBit::Off, false},
            {IGNIS_PREFILL_HC_ACTIVATIONS_BF16, true, false, 12, PromptEightBit::Off, true},
            {IGNIS_PREFILL_HC_ACTIVATIONS_FP8, false, false, 8, PromptEightBit::Fp8, true},
            {IGNIS_PREFILL_HC_ACTIVATIONS_INT8, false, false, 12, PromptEightBit::Int8, true},
            {IGNIS_PREFILL_HC_ACTIVATIONS_INT8, true, false, 8, PromptEightBit::Int8, true},
            {5, true, false, 12, PromptEightBit::Off, false},
        };
        for (const Row &r : rows) {
          const std::string label = "hc code " + std::to_string(r.code) + " (dense fp8 " + std::to_string(r.dense_fp8) +
                                    ", int8 " + std::to_string(r.dense_int8) + ") on compute capability " +
                                    std::to_string(r.major);
          check(fnx::hc_prompt_format(r.code, r.dense_fp8, r.dense_int8, r.major) == r.format,
                label + " takes format " + std::to_string(static_cast<int>(r.format)));
          check(fnx::hc_prompt_format_named(r.code) == r.named, label + (r.named ? " is named" : " is not named"));
        }
      }
      // GitHub #941, the review of #937: so is IGNIS_PREFILL_SHARED_FP8, read where the dense prompt
      // products take 8-bit activations: `0` holds the shared expert at BF16 (its workspace leaves the
      // plan), `1` is what the switch unset does; a value it does not know refuses the plan by name; a
      // load on BF16 activations, which runs no such route, plans whatever it says.
      set_environment("IGNIS_PREFILL_SHARED_FP8", "0");
      ignis_model_reservations shared_off{}, shared_on{};
      const std::string shared_0 = activations(IGNIS_PREFILL_DENSE_ACTIVATIONS_FP8, &shared_off);
      set_environment("IGNIS_PREFILL_SHARED_FP8", "1");
      const std::string shared_1 = activations(IGNIS_PREFILL_DENSE_ACTIVATIONS_FP8, &shared_on);
      set_environment("IGNIS_PREFILL_SHARED_FP8", "off");
      const std::string unknown_shared = activations(IGNIS_PREFILL_DENSE_ACTIVATIONS_FP8, &odd);
      const std::string bf16_shared = activations(IGNIS_PREFILL_DENSE_ACTIVATIONS_BF16, &odd);
      set_environment("IGNIS_PREFILL_SHARED_FP8", nullptr);
      check(shared_0 == "(planned)" && shared_off.activation_bytes == bf16.activation_bytes &&
                shared_off.workspace_bytes == fp8.workspace_bytes,
            "IGNIS_PREFILL_SHARED_FP8=0 plans FP8 prompt activations without the shared expert's workspace: \"" +
                shared_0 + "\"");
      check(shared_1 == "(planned)" && shared_on.activation_bytes == fp8.activation_bytes &&
                shared_on.workspace_bytes == fp8.workspace_bytes,
            "IGNIS_PREFILL_SHARED_FP8=1 plans what the switch unset does: \"" + shared_1 + "\"");
      check(unknown_shared.find("IGNIS_PREFILL_SHARED_FP8") != std::string::npos &&
                unknown_shared.find("off") != std::string::npos,
            "an IGNIS_PREFILL_SHARED_FP8 the switch does not know refuses Qwen4-35B-A3B's plan by name: got \"" +
                unknown_shared + "\"");
      check(bf16_shared == "(planned)",
            "BF16 prompt activations plan whatever IGNIS_PREFILL_SHARED_FP8 says: got \"" + bf16_shared + "\"");
      // GitHub #949: and IGNIS_FN_PROMPT_UNION, read at the load and not at each attention call: a value it
      // does not know (`3`) refuses Qwen4-35B-A3B's plan by name, `0`, `2`, `4` and `8` plan, and the 27B plans
      // whatever it says.
      set_environment("IGNIS_FN_PROMPT_UNION", "3");
      const std::string unknown_union = activations(IGNIS_PREFILL_DENSE_ACTIVATIONS_BF16, &odd);
      const std::string the_27b_union_plan = plan_27b();
      std::string unions;
      for (const char *named : {"0", "2", "4", "8"}) {
        set_environment("IGNIS_FN_PROMPT_UNION", named);
        unions += activations(IGNIS_PREFILL_DENSE_ACTIVATIONS_BF16, &odd);
      }
      set_environment("IGNIS_FN_PROMPT_UNION", nullptr);
      check(unknown_union.find("IGNIS_FN_PROMPT_UNION") != std::string::npos,
            "an IGNIS_FN_PROMPT_UNION the switch does not know refuses Qwen4-35B-A3B's plan by name: got \"" +
                unknown_union + "\"");
      check(unions == "(planned)(planned)(planned)(planned)",
            "Qwen4-35B-A3B plans with IGNIS_FN_PROMPT_UNION=0, 2, 4 and 8: got \"" + unions + "\"");
      check(the_27b_union_plan == "(planned)",
            "the 27B plans whatever IGNIS_FN_PROMPT_UNION says: got \"" + the_27b_union_plan + "\"");
      // GitHub #814: its DFlash2 drafter -- the geometry its file states, its tensors, the layers its
      // taps read -- plans a line of its own and widens the prefill scratch by its taps and their
      // append; a load the program cannot run is refused by name; one without it plans nothing for it.
      const std::vector<Named> drafter = qwen4_drafter_tensors();
      uint32_t inputs[5] = {20, 24, 28, 32, 36};
      const auto drafting = [&](const ignis_dflash2_geometry *geometry, const uint32_t *read, uint32_t lanes,
                                ignis_model_reservations *r) {
        std::vector<ignis_bound_tensor> set = descriptors(trunk);
        const std::vector<ignis_bound_tensor> d = descriptors(drafter);
        set.insert(set.end(), d.begin(), d.end());
        ignis_model_load_options o{};
        o.size = sizeof(o);
        o.decode_lanes = lanes;
        o.speculative_backend = IGNIS_SPECULATIVE_DFLASH2;
        o.draft_tokens = 7;
        o.dflash2 = geometry;
        o.dflash2_attention_inputs = read;
        *r = ignis_model_reservations{};
        const int32_t rc = ignis_model_plan_reservations(set.data(), set.size(), &qwen4, 8192, 1048576,
                                                         IGNIS_KV_FORMAT_HQ_E8_2B, &o, r);
        return rc == 0 ? std::string("(planned)") : std::string(ignis_model_last_error());
      };
      ignis_model_reservations drafts{};
      const std::string own_drafter = drafting(&kQwen4Drafter, inputs, 3, &drafts);
      check(own_drafter == "(planned)" && drafts.drafter_round_bytes > 0 && drafts.workspace_bytes > off.workspace_bytes,
            "Qwen4-35B-A3B plans its DFlash2 drafter's line and its chunks' taps: got \"" + own_drafter + "\"");
      check(off.drafter_round_bytes == 0 && on.drafter_round_bytes == 0, "a load without the drafter plans no line for it");
      const std::string no_inputs = drafting(&kQwen4Drafter, nullptr, 3, &drafts);
      check(no_inputs.find("dflash2_attention_inputs") != std::string::npos,
            "a DFlash2 load that names no layer for its taps is refused by name: got \"" + no_inputs + "\"");
      inputs[4] = 40;
      const std::string past = drafting(&kQwen4Drafter, inputs, 3, &drafts);
      check(past.find("layer 40") != std::string::npos, "a tap past the model's layers is refused by name: got \"" + past + "\"");
      inputs[4] = 36;
      const ignis_dflash2_geometry the_27b = IGNIS_DFLASH2_QWEN38_27B;
      const std::string foreign = drafting(&the_27b, inputs, 3, &drafts);
      check(foreign.find("hidden 5120") != std::string::npos,
            "another model's drafter is refused by its hidden size: got \"" + foreign + "\"");
      // GitHub #815: a width whose round fits no draft in the 8-row budget (5 lanes and more at 7
      // drafts) runs one-token rounds, which still feed the window: eight lanes plan, their round
      // buffers holding a one-token round of every lane.
      ignis_model_reservations three{}, eight{};
      const std::string three_lanes = drafting(&kQwen4Drafter, inputs, 3, &three);
      const std::string eight_lanes = drafting(&kQwen4Drafter, inputs, 8, &eight);
      check(three_lanes == "(planned)" && eight_lanes == "(planned)" &&
                eight.drafter_round_bytes >= three.drafter_round_bytes,
            "eight lanes of DFlash2 plan, the widths past four stepping aside: got \"" + eight_lanes + "\"");
      // GitHub #829: a draft vocabulary plans its rows, ring and selection on the drafter's line under
      // the MTP head and under DFlash2; one without a drafter, or that is no list of the model's
      // vocabulary, is refused by name.
      std::vector<int32_t> list(4000);
      for (int32_t i = 0; i < 4000; ++i) list[static_cast<std::size_t>(i)] = i * 7;
      const std::vector<Named> head = mtp_head_tensors(kQwen4);
      const auto listed = [&](uint32_t backend, const std::vector<int32_t> &ids, ignis_model_reservations *r,
                              uint32_t context = 0) {
        std::vector<ignis_bound_tensor> set = descriptors(trunk);
        const std::vector<ignis_bound_tensor> extra = backend == IGNIS_SPECULATIVE_DFLASH2 ? descriptors(drafter)
                                                      : backend == IGNIS_SPECULATIVE_MTP ? descriptors(head)
                                                                                          : std::vector<ignis_bound_tensor>{};
        set.insert(set.end(), extra.begin(), extra.end());
        ignis_model_load_options o{};
        o.size = sizeof(o);
        o.decode_lanes = 3;
        o.speculative_backend = backend;
        o.draft_tokens = backend == IGNIS_SPECULATIVE_DFLASH2 ? 7 : backend == IGNIS_SPECULATIVE_NONE ? 0 : 3;
        if (backend == IGNIS_SPECULATIVE_DFLASH2) {
          o.dflash2 = &kQwen4Drafter;
          o.dflash2_attention_inputs = inputs;
        }
        o.draft_vocab = ids.empty() ? nullptr : ids.data();
        o.draft_vocab_count = static_cast<uint32_t>(ids.size());
        o.draft_vocab_context = context;
        *r = ignis_model_reservations{};
        const int32_t rc = ignis_model_plan_reservations(set.data(), set.size(), &qwen4, 8192, 1048576,
                                                         IGNIS_KV_FORMAT_HQ_E8_2B, &o, r);
        return rc == 0 ? std::string("(planned)") : std::string(ignis_model_last_error());
      };
      ignis_model_reservations head_listed{}, drafter_listed{}, none{};
      const std::string head_list = listed(IGNIS_SPECULATIVE_MTP, list, &head_listed);
      const std::string drafter_list = listed(IGNIS_SPECULATIVE_DFLASH2, list, &drafter_listed);
      check(head_list == "(planned)" && head_listed.drafter_round_bytes > on.drafter_round_bytes,
            "the MTP head on a draft vocabulary plans it on the drafter's line: got \"" + head_list + "\"");
      check(drafter_list == "(planned)" && drafter_listed.drafter_round_bytes > three.drafter_round_bytes,
            "DFlash2 on a draft vocabulary plans it beside its round: got \"" + drafter_list + "\"");
      const std::string undrafted = listed(IGNIS_SPECULATIVE_NONE, list, &none);
      check(undrafted.find("a drafter's") != std::string::npos,
            "a draft vocabulary without a drafter is refused by name: got \"" + undrafted + "\"");
      // The context rows (a measurement's arm) plan beside the list, and are refused without one. Counted on
      // DFlash2: they cost the MTP head's list its four-bit copy (GitHub #977), which is larger than they are.
      ignis_model_reservations with_context{};
      const std::string context = listed(IGNIS_SPECULATIVE_DFLASH2, list, &with_context, 1);
      check(context == "(planned)" && with_context.drafter_round_bytes > drafter_listed.drafter_round_bytes,
            "the context rows plan beside the list: got \"" + context + "\"");
      const std::string bare = listed(IGNIS_SPECULATIVE_MTP, {}, &none, 1);
      check(bare.find("draft_vocab_context without") != std::string::npos,
            "context rows without a list are refused by name: got \"" + bare + "\"");
      list[17] = list[3];
      const std::string twice = listed(IGNIS_SPECULATIVE_MTP, list, &none);
      check(twice.find("twice") != std::string::npos, "an id twice is refused by name: got \"" + twice + "\"");
      list[17] = 248320;
      const std::string outside = listed(IGNIS_SPECULATIVE_DFLASH2, list, &none);
      check(outside.find("outside") != std::string::npos,
            "an id past the vocabulary is refused by name: got \"" + outside + "\"");
    }
    // GitHub #557, #558 (ADR 0087): the encode takes no VRAM of its own. Its
    // share -- the encoder's workspace for one item, and under the host
    // residency the tower's three staging slots -- is held by the prefill
    // scratch the text sizes, whose line does not move, and by the expert
    // staging ring the plan places, idle between forwards; the item bound is
    // the largest item that fits there, at most the one asked for. With no
    // ring (a card that holds every expert) the scratch alone bounds it, and a
    // host tower's slots leave it no larger. Printed for the plan's record.
    uint32_t item = 0;
    const auto item_bound = [&](const ignis_model_load_options *options, uint64_t ring = 0, uint32_t chunk = 8192) {
      item = 0;
      const int32_t rc = ignis_model_plan_vision_item_max_tokens(tensors.data(), tensors.size(), &topology, chunk,
                                                                 131072, IGNIS_KV_FORMAT_HQ_E8_2B, options, ring,
                                                                 &item);
      return rc == 0 ? std::string("(planned)") : std::string(ignis_model_last_error());
    };
    vision.vision_embedding_pool_bytes = 0;
    // The envelope at its default (32,768 merged tokens), as a served load has it: the 8,192 asked
    // above for the pool's floor would bound every item below the processor's largest.
    vision.vision_max_tokens = 32768;
    vision.vision_item_max_tokens = 16384;
    uint32_t bounds[2] = {0, 0};
    for (const uint32_t residency : {IGNIS_VISION_RESIDENCY_DEVICE, IGNIS_VISION_RESIDENCY_HOST}) {
      vision.vision_residency = residency;
      const std::string planned = plan(&vision);
      check(planned == "(planned)" && out.workspace_bytes == text_workspace,
            "the encode is held by the text's prefill scratch, residency " + std::to_string(residency) + ": got \"" +
                planned + "\", workspace " + std::to_string(out.workspace_bytes) + " against " +
                std::to_string(text_workspace));
      const std::string bounded = item_bound(&vision);
      const auto t = static_cast<std::int32_t>(item);
      const std::size_t workspace = item == 0 ? 0 : ignis_vision_workspace_bytes(t, std::min(t, kVisionMaxSegments));
      check(bounded == "(planned)" && item > 0 && item <= 16384 && workspace <= text_workspace,
            "the item bound is what the prefill scratch holds, residency " + std::to_string(residency) + ": got \"" +
                bounded + "\", " + std::to_string(item) + " tokens");
      bounds[residency] = item;
      std::printf("  item bound, residency %u: %u merged tokens in a %llu-byte prefill scratch\n", residency, item,
                  static_cast<unsigned long long>(text_workspace));
    }
    check(bounds[IGNIS_VISION_RESIDENCY_HOST] <= bounds[IGNIS_VISION_RESIDENCY_DEVICE],
          "a staged tower's slots leave the item no larger");
    // The RTX 5090's ring (1,574,895,616 bytes at the 2026-11-09 start, the finding
    // docs/findings/2026-11-10-flash-next-images-checked-without-the-bf16-checkpoint.md)
    // holds the processor's largest item under either residency, where a
    // 1,024-token chunk's scratch alone holds no larger one.
    constexpr uint64_t kRtx5090Ring = 1574895616;
    for (const uint32_t residency : {IGNIS_VISION_RESIDENCY_DEVICE, IGNIS_VISION_RESIDENCY_HOST}) {
      vision.vision_residency = residency;
      const std::string alone = item_bound(&vision, 0, 1024);
      const uint32_t scratch_alone = item;
      const std::string lent = item_bound(&vision, kRtx5090Ring, 1024);
      check(alone == "(planned)" && lent == "(planned)" && item == 16384 && scratch_alone <= item,
            "the ring lends a 1,024-token chunk's encode the largest item, residency " + std::to_string(residency) +
                ": got \"" + alone + "\", \"" + lent + "\", " + std::to_string(scratch_alone) + " then " +
                std::to_string(item) + " tokens");
      std::printf("  item bound at a 1,024-token chunk, residency %u: %u merged tokens in its prefill scratch alone, "
                  "%u with the RTX 5090's expert staging ring\n",
                  residency, scratch_alone, item);
    }
    vision.vision_residency = IGNIS_VISION_RESIDENCY_HOST;
    vision.vision_item_max_tokens = 64;
    check(item_bound(&vision) == "(planned)" && item == 64, "an item bound the scratch holds is kept");
    // GitHub #827: a prefill scratch that holds no item's encode with the tower's staging slots is
    // refused naming the scratch and the ways out, not a model: the rule is every model's that
    // Flash-Next's program runs. A 128-token chunk at 4,096 tokens of context, no ring.
    item = 0;
    const int32_t starved_rc = ignis_model_plan_vision_item_max_tokens(
        tensors.data(), tensors.size(), &topology, 128, 4096, IGNIS_KV_FORMAT_HQ_E8_2B, &vision, 0, &item);
    const std::string starved =
        starved_rc == 0 ? "(planned, " + std::to_string(item) + " tokens)" : std::string(ignis_model_last_error());
    check(starved.rfind("ignis_model_load: the prefill scratch of ", 0) == 0 &&
              starved.find(" bytes holds no media item's encode with the vision tower's staging slots -- a wider "
                          "--model-prefill-chunk, or the tower in VRAM (--vision-residency device)") !=
                  std::string::npos,
          "a prefill scratch that holds no item is refused naming it and the ways out: got \"" + starved + "\"");
    std::printf("  a 128-token chunk at 4,096 tokens of context, residency host, no ring: %s\n", starved.c_str());
    tensors = text_tensors;
    check(item_bound(nullptr) == "(planned)" && item == 0, "no vision, no item bound");
    ignis_model_load_options readouts{};
    readouts.size = sizeof(readouts);
    readouts.attention_text_max_keys = 4096;
    const std::string refused = plan(&readouts);
    check(refused.find("attention_text_max_keys is the 27B's: the Flash-Next program's attention readout reserves no "
                       "room at load") != std::string::npos,
          "a text readout's room on a Flash-Next program's load is refused by name: got \"" + refused + "\"");
    // GitHub #335: the prompt attention's precision is the 27B's; Flash-Next's QSA has no band.
    ignis_model_load_options fp16{};
    fp16.size = sizeof(fp16);
    fp16.prefill_attention = IGNIS_PREFILL_ATTENTION_FP16;
    const std::string qsa = plan(&fp16);
    check(qsa.find("prefill_attention is the 27B's") != std::string::npos,
          "an FP16 prefill attention on a Flash-Next load is refused by name: got \"" + qsa + "\"");
    // GitHub #880: FP8 prompt activations are Qwen4-35B-A3B's; Flash-Next keeps BF16.
    ignis_model_load_options fp8_activations{};
    fp8_activations.size = sizeof(fp8_activations);
    fp8_activations.prefill_dense_activations = IGNIS_PREFILL_DENSE_ACTIVATIONS_FP8;
    const std::string flash_next_fp8 = plan(&fp8_activations);
    check(flash_next_fp8.find("FP8 prefill dense activations are Qwen4-35B-A3B's") != std::string::npos,
          "FP8 prompt activations on a Flash-Next load are refused by name: got \"" + flash_next_fp8 + "\"");
    // GitHub #976 (ADR 0090): the MTP head draws its drafts from a draft vocabulary; Flash-Next has none.
    ignis_model_load_options sampled{};
    sampled.size = sizeof(sampled);
    sampled.speculative_backend = IGNIS_SPECULATIVE_MTP;
    sampled.draft_tokens = 2;
    sampled.draft_rule = IGNIS_DRAFT_RULE_SAMPLED;
    sampled.drafter_temperature_factor = 0.9f;
    sampled.drafter_top_p = 0.95f;
    const std::string rule = plan(&sampled);
    check(rule.find("draws the MTP head's drafts from a draft vocabulary") != std::string::npos,
          "the sampled draft on a load with no draft vocabulary is refused by name: got \"" + rule + "\"");
    // GitHub #307 (spec flash-next/07): Flash-Next drafts with its MTP head; GitHub #814: a DFlash2
    // load names its drafter's dimensions, and Qwen4-35B-A3B's is refused on Flash-Next by its hidden
    // size; so is a row budget no verify round fits.
    ignis_model_load_options dflash2{};
    dflash2.size = sizeof(dflash2);
    dflash2.speculative_backend = IGNIS_SPECULATIVE_DFLASH2;
    dflash2.draft_tokens = 3;
    const std::string not_ours = plan(&dflash2);
    check(not_ours.find("names its drafter's dimensions") != std::string::npos,
          "DFlash2 with no drafter on a Flash-Next load is refused by name: got \"" + not_ours + "\"");
    const uint32_t qwen4_inputs[5] = {20, 24, 28, 32, 36};
    dflash2.dflash2 = &kQwen4Drafter;
    dflash2.dflash2_attention_inputs = qwen4_inputs;
    const std::string foreign = plan(&dflash2);
    check(foreign.find("reads hidden 2048") != std::string::npos,
          "Qwen4-35B-A3B's drafter on Flash-Next is refused by its hidden size: got \"" + foreign + "\"");
    ignis_model_load_options verify_only{};
    verify_only.size = sizeof(verify_only);
    verify_only.speculative_backend = IGNIS_SPECULATIVE_VERIFY_ONLY;
    verify_only.draft_tokens = 3;
    const std::string verified = plan(&verify_only);
    check(verified == "(planned)" && out.verify_round_bytes > 0,
          "a verify-only Flash-Next load plans its verify round's line: got \"" + verified + "\"");
    verify_only.draft_row_budget = 1;
    const std::string narrow = plan(&verify_only);
    check(narrow.find("row budget of 1") != std::string::npos,
          "a row budget that leaves one lane no draft is refused by name: got \"" + narrow + "\"");
    // GitHub #987: the rows a verify call takes one launch from: none named (0, the 9 past the decode
    // route's), or 2 to 9; any other is refused by name.
    for (const uint32_t from : {0U, 1U, 2U, 9U, 10U}) {
      ignis_model_load_options o = verify_only;
      o.draft_row_budget = 0;
      o.verify_launch_from = from;
      const std::string why = plan(&o);
      const bool takes = from == 0 || (from >= 2 && from <= 9);
      check(takes ? why == "(planned)" : why.find("verify_launch_from " + std::to_string(from)) != std::string::npos,
            "verify_launch_from " + std::to_string(from) + (takes ? " plans" : " is refused by name") + ": got \"" + why + "\"");
    }
    // GitHub #329 item 5: a budget past the default's 8 rows, up to verify::kMaxRows. Its windows
    // are crates/core's flash_next_window; 0 and 8 plan alike; a wider budget grows the verify
    // round's, the sampling and the decode round's lines, and only as far as the load's rounds
    // reach.
    {
      namespace verify = ignis::flash_next::verify;
      const auto widths = [](uint32_t draft, uint32_t budget) {
        std::vector<uint32_t> w;
        for (uint32_t lanes = 1; lanes <= 8; ++lanes) w.push_back(verify::window_for(draft, budget, lanes));
        return w;
      };
      check(widths(3, 16) == std::vector<uint32_t>{3, 3, 3, 3, 2, 1, 1, 1}, "3 drafts at 16 rows: every width drafts");
      check(widths(3, 24) == std::vector<uint32_t>{3, 3, 3, 3, 3, 3, 2, 2}, "3 drafts at 24 rows");
      check(widths(7, 32) == std::vector<uint32_t>{7, 7, 7, 7, 5, 4, 3, 3}, "7 drafts at 32 rows");
      check(widths(3, 0) == widths(3, 8) && verify::kMaxRows == 32, "0 is the default's 8 rows; the maximum is 32");
      const auto planned = [&](uint32_t lanes, uint32_t budget, ignis_model_reservations *lines) {
        ignis_model_load_options o = verify_only;
        o.decode_lanes = lanes;
        o.draft_row_budget = budget;
        const std::string why = plan(&o);
        *lines = out;
        return why;
      };
      const auto same = [](const ignis_model_reservations &a, const ignis_model_reservations &b) {
        return a.workspace_bytes == b.workspace_bytes && a.sampling_bytes == b.sampling_bytes &&
               a.decode_graph_bytes == b.decode_graph_bytes && a.activation_bytes == b.activation_bytes &&
               a.verify_round_bytes == b.verify_round_bytes;
      };
      ignis_model_reservations zero{}, eight{}, sixteen{}, twelve{}, maximum{};
      check(planned(4, 0, &zero) == "(planned)" && planned(4, 8, &eight) == "(planned)" && same(zero, eight),
            "a budget of 8 plans exactly what the default does");
      const std::string wide = planned(4, 16, &sixteen);
      check(wide == "(planned)", "a budget of 16 rows is planned: got \"" + wide + "\"");
      check(sixteen.verify_round_bytes > eight.verify_round_bytes && sixteen.sampling_bytes > eight.sampling_bytes &&
                sixteen.decode_graph_bytes > eight.decode_graph_bytes && sixteen.workspace_bytes == eight.workspace_bytes &&
                sixteen.activation_bytes == eight.activation_bytes,
            "16 rows grow the verify round's, the sampling and the decode round's lines, not the prefill's");
      std::printf("flash-next bind: 4 lanes x 3 drafts, budget 8 -> 16: verify %llu -> %llu, sampling %llu -> %llu, "
                  "decode graph %llu -> %llu bytes\n",
                  static_cast<unsigned long long>(eight.verify_round_bytes),
                  static_cast<unsigned long long>(sixteen.verify_round_bytes),
                  static_cast<unsigned long long>(eight.sampling_bytes),
                  static_cast<unsigned long long>(sixteen.sampling_bytes),
                  static_cast<unsigned long long>(eight.decode_graph_bytes),
                  static_cast<unsigned long long>(sixteen.decode_graph_bytes));
      // Three lanes of 3 drafts reach 12 rows: the maximum's budget reserves what 12 does.
      check(planned(3, 12, &twelve) == "(planned)" && planned(3, 32, &maximum) == "(planned)" && same(twelve, maximum),
            "a budget no round reaches reserves nothing past the rows the load's rounds take");
      ignis_model_reservations ignored{};
      const std::string past = planned(4, 33, &ignored);
      check(past.find("row budget of 33") != std::string::npos && past.find("2..32") != std::string::npos,
            "a budget past the maximum is refused by name: got \"" + past + "\"");

      // The default is main's (0a810c0b), not only 0 == 8 here: its windows, and its plan lines
      // as main's own build planned them (the same descriptors, 8192-token chunks, 131072
      // tokens), with no speculation, verify-only at budgets 0, 2, 6 and 8, both KV formats.
      check(widths(3, 8) == std::vector<uint32_t>{3, 3, 1, 1, 0, 0, 0, 0} &&
                widths(2, 0) == std::vector<uint32_t>{2, 2, 1, 1, 0, 0, 0, 0} &&
                widths(7, 0) == std::vector<uint32_t>{7, 3, 1, 1, 0, 0, 0, 0},
            "the default's windows are main's");
      struct MainPlan {
        int32_t format;
        uint32_t backend, drafts, lanes, budget;
        uint64_t decode_graph, verify_round, activation;
      };
      constexpr int32_t kHq = IGNIS_KV_FORMAT_HQ_E8_2B, kBf16 = IGNIS_KV_FORMAT_BF16;
      constexpr uint32_t kNone = IGNIS_SPECULATIVE_NONE, kVerify = IGNIS_SPECULATIVE_VERIFY_ONLY;
      const MainPlan mains[] = {
          {kHq, kNone, 0, 0, 0, 17772032, 0, 772235264},
          {kHq, kNone, 0, 8, 0, 40844288, 0, 779275264},
          {kHq, kVerify, 3, 1, 0, 23594752, 5996032, 773131264},
          {kHq, kVerify, 3, 2, 8, 40844288, 11988992, 779275264},
          {kHq, kVerify, 3, 4, 0, 40844288, 13222912, 779275264},
          {kHq, kVerify, 3, 4, 6, 32269312, 10534912, 775691264},
          {kHq, kVerify, 3, 5, 8, 40844288, 13840128, 779275264},
          {kHq, kVerify, 3, 8, 0, 40844288, 15691008, 779275264},
          {kHq, kVerify, 3, 8, 2, 40844288, 7233792, 779275264},
          {kHq, kVerify, 7, 1, 0, 40844288, 11793920, 779275264},
          {kHq, kVerify, 2, 0, 0, 32269312, 9600000, 775691264},
          {kBf16, kNone, 0, 0, 0, 17772032, 0, 772235264},
          {kBf16, kVerify, 3, 1, 8, 23594752, 5897472, 773131264},
          {kBf16, kVerify, 3, 4, 8, 40844288, 12829440, 779275264},
          {kBf16, kVerify, 3, 8, 0, 40844288, 14904064, 779275264},
      };
      for (const MainPlan &m : mains) {
        ignis_model_load_options o{};
        o.size = sizeof(o);
        o.speculative_backend = m.backend;
        o.draft_tokens = m.drafts;
        o.decode_lanes = m.lanes;
        o.draft_row_budget = m.budget;
        ignis_model_reservations r{};
        const int32_t rc = ignis_model_plan_reservations(tensors.data(), tensors.size(), &topology, 8192, 131072,
                                                         m.format, &o, &r);
        check(rc == 0 && r.workspace_bytes == 1016074496 && r.sampling_bytes == 4623344 &&
                  r.decode_graph_bytes == m.decode_graph && r.verify_round_bytes == m.verify_round &&
                  r.activation_bytes == m.activation && r.drafter_round_bytes == 0 && r.media_embedding_bytes == 0,
              "format " + std::to_string(m.format) + " backend " + std::to_string(m.backend) + ", " +
                  std::to_string(m.drafts) + " drafts, " + std::to_string(m.lanes) + " lanes, budget " +
                  std::to_string(m.budget) + " plans main's lines: got decode graph " +
                  std::to_string(r.decode_graph_bytes) + ", verify round " + std::to_string(r.verify_round_bytes) +
                  ", activations " + std::to_string(r.activation_bytes) + ", sampling " +
                  std::to_string(r.sampling_bytes) + ", workspace " + std::to_string(r.workspace_bytes));
      }

      // Eight lanes of 3 drafts at budgets 8, 16, 24 and 32 (8 lanes x 4 columns = 32 rows): the
      // three lines a wide round grows, plan figures (the finding's VRAM table).
      ignis_model_reservations previous{};
      for (const uint32_t budget : {8u, 16u, 24u, 32u}) {
        ignis_model_reservations lines{};
        check(planned(8, budget, &lines) == "(planned)", "8 lanes at a budget of " + std::to_string(budget));
        check(budget == 8 || (lines.verify_round_bytes > previous.verify_round_bytes &&
                              lines.sampling_bytes > previous.sampling_bytes &&
                              lines.decode_graph_bytes > previous.decode_graph_bytes &&
                              lines.workspace_bytes == previous.workspace_bytes &&
                              lines.activation_bytes == previous.activation_bytes),
              "8 lanes: budget " + std::to_string(budget) + " grows the verify, sampling and decode lines only");
        std::printf("flash-next bind: 8 lanes x 3 drafts, budget %u: verify %llu, sampling %llu, decode graph %llu "
                    "bytes\n",
                    budget, static_cast<unsigned long long>(lines.verify_round_bytes),
                    static_cast<unsigned long long>(lines.sampling_bytes),
                    static_cast<unsigned long long>(lines.decode_graph_bytes));
        previous = lines;
      }
    }
    tensors.pop_back();
    const std::string missing = plan(nullptr);
    check(missing.find("bind_flash_next: missing bound tensor") != std::string::npos,
          "a binder fault comes back through the load ABI: got \"" + missing + "\"");
  }

  // GitHub #881: Qwen4-35B-A3B's dense matrices in their six-bit form (the head, every layer's GDN,
  // attention, indexer and shared expert projections, the n-gram embedding's two) bind as that
  // form; the head's spare bytes are the stages a call past the GEMV's rows reads, the linears'
  // first and the shared expert's after them; the plan reserves what the FP8 load's does; a
  // six-bit set without its head, a six-bit embedding and a half six-bit shared expert are refused.
  {
    using ignis::flash_next::WeightFormat;
    std::vector<int32_t> kinds;
    const ignis_topology qwen4 = flash_next_topology(kinds, kQwen4);
    const std::vector<Named> trunk = flash_next_tensors(kQwen4);
    const auto six_bit = [](const std::string &name) {
      if (name == "lm_head.weight") return true;
      if (name.rfind("layers.", 0) != 0) return false;
      for (const char *tail :
           {".linear_attn.in_proj_qkv.weight", ".linear_attn.in_proj_z.weight", ".linear_attn.in_proj_a.weight",
            ".linear_attn.in_proj_b.weight", ".linear_attn.out_proj.weight", ".self_attn.q_proj.weight",
            ".self_attn.k_proj.weight", ".self_attn.v_proj.weight", ".self_attn.o_proj.weight",
            ".self_attn.indexer.index_qk_proj.weight", ".mlp.shared_expert.gate_proj.weight",
            ".mlp.shared_expert.up_proj.weight", ".mlp.shared_expert.down_proj.weight", ".ple.key_proj.weight",
            ".ple.value_proj.weight"}) {
        const std::string t(tail);
        if (name.size() > t.size() && name.compare(name.size() - t.size(), t.size(), t) == 0) return true;
      }
      return false;
    };
    const auto set_of = [&](const std::function<bool(const std::string &)> &rewritten) {
      std::vector<ignis_bound_tensor> set = descriptors(trunk);
      for (std::size_t i = 0; i < trunk.size(); ++i) {
        if (trunk[i].linear && rewritten(trunk[i].name)) set[i].qtype = IGNIS_QTYPE_F6B16_ROW_BF16S;
      }
      return set;
    };
    const auto bound = [&](const std::vector<ignis_bound_tensor> &set, std::string *error) {
      return ignis::flash_next::bind_flash_next(set.data(), set.size(), qwen4, error);
    };
    std::string error;
    const std::vector<ignis_bound_tensor> set = set_of(six_bit);
    // GitHub #957: the same set with each plane at an address of its own, its payload's length apart,
    // so a staged region's place is a real range: which payload holds it and what it overlaps.
    std::vector<ignis_bound_tensor> spaced = set;
    std::vector<std::pair<uintptr_t, std::size_t>> planes;  // base, payload bytes
    {
      uintptr_t at = 1 << 20;
      for (std::size_t i = 0; i < trunk.size(); ++i) {
        std::size_t bytes = 2;
        for (int32_t d : trunk[i].shape) bytes *= static_cast<std::size_t>(d);
        if (trunk[i].linear) {
          bytes = ignis_fp8_payload_bytes(static_cast<uint32_t>(trunk[i].shape[0]), static_cast<uint32_t>(trunk[i].shape[1]));
        }
        spaced[i].qdata = reinterpret_cast<const void *>(at);
        planes.emplace_back(at, bytes);
        at += (bytes + 4095) / 4096 * 4096;
      }
    }
    const auto w = bound(spaced, &error);
    check(w != nullptr, "Qwen4-35B-A3B's six-bit set binds: " + error);
    if (w != nullptr) {
      const auto up256 = [](std::size_t b) { return (b + 255) / 256 * 256; };
      const auto payload = [&](int64_t rows, int64_t cols) {
        return up256(ignis_fp8_payload_bytes(static_cast<uint32_t>(rows), static_cast<uint32_t>(cols)));
      };
      // ignis_f6_linear.h's layout: the form's rows take rows * cols * 25 / 32 bytes from the payload's
      // start; the rest of the codes' rows * cols is read by no call.
      const auto form_end = [&](int64_t rows, int64_t cols) {
        return up256(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 32 * 25));
      };
      const auto codes_end = [](int64_t rows, int64_t cols) {
        return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) / 256 * 256;
      };
      const auto *head = static_cast<const uint8_t *>(w->head.data);
      const std::size_t form = form_end(V, 2048);
      const auto &gdn = w->layers[0].attention ? w->layers[1] : w->layers[0];
      const auto &qsa = w->layers[3].attention ? w->layers[3] : w->layers[7];
      check(w->head.format == WeightFormat::F6RowScale && w->head.stage == nullptr && w->head.staged == nullptr,
            "the head six-bit, staging nothing");
      check(gdn.gdn.in_proj_qkv.format == WeightFormat::F6RowScale && gdn.gdn.in_proj_b.format == WeightFormat::F6RowScale &&
                gdn.gdn.out_proj.format == WeightFormat::F6RowScale && qsa.qsa.q_proj.format == WeightFormat::F6RowScale &&
                qsa.qsa.o_proj.format == WeightFormat::F6RowScale &&
                qsa.qsa.indexer.qk_proj.format == WeightFormat::F6RowScale &&
                w->ngram.key_proj.format == WeightFormat::F6RowScale && w->ngram.value_proj.format == WeightFormat::F6RowScale,
            "the GDN, attention, indexer and n-gram projections six-bit");
      check(w->embed.format == WeightFormat::Fp8RowScale && gdn.attn_hc.mix_down.format == WeightFormat::Fp8RowScale &&
                w->final_mixer.mix_up.format == WeightFormat::Fp8RowScale,
            "the embedding and the hyper-connection mixes FP8");
      // Every six-bit matrix: staged once (its region) or staged per call (the per-call stages).
      struct Matrix {
        std::string name;
        const void *data, *staged, *stage;
        int64_t rows, cols;
      };
      std::vector<Matrix> matrices;
      for (std::size_t l = 0; l < w->layers.size(); ++l) {
        const auto &layer = w->layers[l];
        const std::string p = "layers." + std::to_string(l) + ".";
        const auto linear = [&](const char *name, const ignis::flash_next::Linear &x) {
          matrices.push_back({p + name, x.data, x.staged, x.stage, x.rows, x.cols});
        };
        if (layer.attention) {
          linear("q", layer.qsa.q_proj), linear("k", layer.qsa.k_proj), linear("v", layer.qsa.v_proj);
          linear("o", layer.qsa.o_proj), linear("indexer qk", layer.qsa.indexer.qk_proj);
        } else {
          linear("qkv", layer.gdn.in_proj_qkv), linear("z", layer.gdn.in_proj_z), linear("a", layer.gdn.in_proj_a);
          linear("b", layer.gdn.in_proj_b), linear("out", layer.gdn.out_proj);
        }
        const auto &m = layer.moe;
        check(m.shared_f6 && m.shared_stage == nullptr, p + "shared expert: six-bit, with no per-call stage");
        matrices.push_back({p + "shared gate", m.shared_gate, m.shared_gate_staged, nullptr, 512, 2048});
        matrices.push_back({p + "shared up", m.shared_up, m.shared_up_staged, nullptr, 512, 2048});
        matrices.push_back({p + "shared down", m.shared_down, m.shared_down_staged, nullptr, 2048, 512});
      }
      matrices.push_back({"n-gram key", w->ngram.key_proj.data, w->ngram.key_proj.staged, w->ngram.key_proj.stage, 8192, 2048});
      matrices.push_back(
          {"n-gram value", w->ngram.value_proj.data, w->ngram.value_proj.staged, w->ngram.value_proj.stage, 2048, 2048});
      // The per-call stage: the largest a matrix staged per call takes, the GDN qkv's.
      const std::size_t linear_stage = payload(8192, 2048);
      std::vector<std::pair<uintptr_t, uintptr_t>> regions{
          {reinterpret_cast<uintptr_t>(head + form), reinterpret_cast<uintptr_t>(head + form + linear_stage)}};
      std::size_t once = 0, once_bytes = 0, per_call = 0, misplaced = 0;
      std::vector<std::string> per_call_names;
      for (const Matrix &m : matrices) {
        if (m.staged == nullptr) {
          ++per_call;
          per_call_names.push_back(m.name);
          check(m.stage == head + form, m.name + ": staged per call at the head's stage");
          continue;
        }
        check(m.stage == nullptr, m.name + ": staged once, no per-call stage");
        ++once;
        const auto from = reinterpret_cast<uintptr_t>(m.staged), to = from + payload(m.rows, m.cols);
        once_bytes += to - from;
        regions.emplace_back(from, to);
        // The plane that holds it, and whether the region is in that plane's unread bytes.
        bool held = false;
        for (std::size_t i = 0; i < trunk.size() && !held; ++i) {
          if (from < planes[i].first || from >= planes[i].first + planes[i].second) continue;
          held = true;
          const bool six = set[i].qtype == IGNIS_QTYPE_F6B16_ROW_BF16S;
          const int64_t rows = trunk[i].shape[0], cols = trunk[i].shape[1];
          const uintptr_t unread = planes[i].first + (trunk[i].name == "lm_head.weight" ? form + linear_stage : form_end(rows, cols));
          if (!six || from < unread || to > planes[i].first + codes_end(rows, cols)) ++misplaced;
        }
        if (!held) ++misplaced;
      }
      check(misplaced == 0, std::to_string(misplaced) + " staged regions outside a six-bit payload's unread bytes");
      std::sort(regions.begin(), regions.end());
      std::size_t overlapping = 0;
      for (std::size_t i = 1; i < regions.size(); ++i) overlapping += regions[i].first < regions[i - 1].second ? 1 : 0;
      check(overlapping == 0, std::to_string(overlapping) + " staged regions overlap another or the per-call stage");
      // A worked example of the rule: layer 0's a, b and shared expert's three in its qkv's tail, from its
      // form's end (8192 x 1600 bytes), each at the next 256-byte offset; the head's tail past the
      // stage holds the n-gram value (4,198,400 bytes) and then the first ten out and o projections.
      const auto &l0 = w->layers[0];
      const auto *qkv0 = static_cast<const uint8_t *>(l0.gdn.in_proj_qkv.data);
      check(!l0.attention && l0.gdn.in_proj_a.staged == qkv0 + 13107200 && l0.gdn.in_proj_b.staged == qkv0 + 13172992 &&
                l0.moe.shared_gate_staged == qkv0 + 13238784 && l0.moe.shared_up_staged == qkv0 + 14288384 &&
                l0.moe.shared_down_staged == qkv0 + 15337984,
            "layer 0's a, b, shared gate, up and down staged once in its qkv's tail, in that order");
      check(w->ngram.value_proj.staged == head + form + linear_stage &&
                l0.gdn.out_proj.staged == head + form + linear_stage + 4198400 &&
                w->layers[3].qsa.o_proj.staged == head + form + linear_stage + 4198400 + 3 * 8392704 &&
                w->layers[9].gdn.out_proj.staged == head + form + linear_stage + 4198400 + 9 * 8392704 &&
                w->layers[10].gdn.out_proj.staged == nullptr,
            "the head's tail past the stage: the n-gram value, then layers 0 to 9's out and o projections");
      // Staged per call: every qkv, z and q, the n-gram key, and the out and o projections from layer 10.
      std::size_t expected = 1;
      for (std::size_t l = 0; l < w->layers.size(); ++l) expected += w->layers[l].attention ? (l >= 10 ? 2 : 1) : (l >= 10 ? 3 : 2);
      check(per_call == expected, std::to_string(per_call) + " matrices staged per call, " + std::to_string(expected) +
                                      " expected (qkv, z, q, the n-gram key, out and o from layer 10)");
      std::printf("flash-next bind: Qwen4-35B-A3B six-bit, %zu of %zu matrices staged once (%zu bytes) in unread "
                  "bytes, %zu per call at the head's %zu-byte stage\n",
                  once, matrices.size(), once_bytes, per_call, linear_stage);
    }
    // The plan: the six-bit load's lines are the FP8 load's.
    const auto plan = [&](const std::vector<ignis_bound_tensor> &tensors, ignis_model_reservations *r) {
      ignis_model_load_options o{};
      o.size = sizeof(o);
      o.decode_lanes = 3;
      *r = ignis_model_reservations{};
      return ignis_model_plan_reservations(tensors.data(), tensors.size(), &qwen4, 8192, 1048576,
                                           IGNIS_KV_FORMAT_HQ_E8_2B, &o, r) == 0
                 ? std::string("(planned)")
                 : std::string(ignis_model_last_error());
    };
    ignis_model_reservations fp8{}, f6{};
    const std::string fp8_plan = plan(descriptors(trunk), &fp8), f6_plan = plan(set, &f6);
    check(fp8_plan == "(planned)" && f6_plan == "(planned)", "both plan: \"" + fp8_plan + "\", \"" + f6_plan + "\"");
    check(std::memcmp(&fp8, &f6, sizeof(fp8)) == 0, "the six-bit load reserves what the FP8 load does");
    // Refusals.
    error.clear();
    check(bound(set_of([&](const std::string &n) { return six_bit(n) && n != "lm_head.weight"; }), &error) == nullptr &&
              error.find("lm_head.weight six-bit too") != std::string::npos,
          "a six-bit set without its head is refused: got \"" + error + "\"");
    error.clear();
    check(bound(set_of([&](const std::string &n) { return six_bit(n) || n == "embed_tokens.weight"; }), &error) == nullptr &&
              error.find("embed_tokens.weight has no six-bit form") != std::string::npos,
          "a six-bit embedding is refused: got \"" + error + "\"");
    error.clear();
    check(bound(set_of([&](const std::string &n) { return six_bit(n) && n != "layers.5.mlp.shared_expert.up_proj.weight"; }),
                &error) == nullptr &&
              error.find("shared expert runs FP8") != std::string::npos,
          "a half six-bit shared expert is refused: got \"" + error + "\"");
  }

  if (g_failed != 0) {
    std::fprintf(stderr, "flash-next bind test: %d check(s) failed\n", g_failed);
    return 1;
  }
  std::printf("flash-next bind test: ok\n");
  return 0;
}
