// P5-02 (GitHub #150): `ignis_model_load`'s speculation option -- OURS, not
// vendored.
//
// Two things are pinned here, both host-only:
//
// 1. The options struct is validated before anything is bound (ADR 0016): an
//    unrecognized size, an unknown backend, a draft window outside its
//    backend's range (each backend's own, GitHub #685) and a window with no
//    backend are each refused by name.
// 2. The leaf's drafter schema: under IGNIS_SPECULATIVE_DFLASH2 every one of
//    the 66 `dflash2/*` tensors is asked for, and a missing or mis-shaped one
//    fails the load naming it; without the option the same tensors are extras.
//
// Host-only by construction: a topology with no decoder layers needs three
// text tensors, and every check below fails at binding -- ahead of the
// stream and the scratch reservation (the drafter's prefill scratch
// included), which are the load's only device calls; the drafter's window
// lives in the sequence pool (P5-03, GitHub #152).
// The descriptors therefore carry shapes and no planes.
// A load that *succeeds* would touch the device, so no arm here lets one;
// the "all 66 bound" arm proves the binding completed by failing on an
// extra tensor appended after them instead.
//
// ADR 0006 / docs/agents/testing.md: no SKIP_RETURN_CODE, so nothing here can
// read as a skip.

#include "dflash2_test_geometry.h"
#include "ignis_model.h"
#include "ignis_seq.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

int g_failed = 0;

void check(bool ok, const std::string &label) {
  if (!ok) {
    std::fprintf(stderr, "  FAIL: %s\n", label.c_str());
    ++g_failed;
  }
}

constexpr uint64_t kHidden = 5120;
constexpr uint64_t kVocab = 248320;
constexpr uint64_t kFfn = 17408;

ignis_topology no_layer_topology() {
  ignis_topology topology{};
  topology.num_layers       = 0;
  topology.layer_kinds      = nullptr;
  topology.hidden           = kHidden;
  topology.vocab            = kVocab;
  topology.ffn_intermediate = kFfn;
  topology.gdn_num_layers   = 0;
  return topology;
}

struct Named {
  std::string name;
  std::vector<int32_t> shape;
};

// The three text tensors a no-layer topology binds, then the drafter's 66 in
// the artifact's order (the reference's qwen3.8-27b-artifact.md §15.2).
std::vector<Named> text_tensors() {
  const auto h = static_cast<int32_t>(kHidden);
  const auto v = static_cast<int32_t>(kVocab);
  return {{"text/token_embedding", {v, h}}, {"text/final_norm", {h}}, {"text/output_head", {v, h}}};
}

std::vector<Named> dflash2_tensors() {
  const auto h = static_cast<int32_t>(kHidden);
  const auto v = static_cast<int32_t>(kVocab);
  const auto f = static_cast<int32_t>(kFfn);
  std::vector<Named> out{{"dflash2/feature_projection", {h, 5 * h}}, {"dflash2/context_norm", {h}}};
  for (int l = 0; l < 5; ++l) {
    const std::string p = "dflash2/layers/" + std::to_string(l) + "/";
    for (Named n : std::initializer_list<Named>{
             {"input_norm", {h}},
             {"attention/query_key_value", {6144, h}},
             {"attention/query_norm", {128}},
             {"attention/key_norm", {128}},
             {"attention/output", {h, 4096}},
             {"attention/conv_base", {2, 2, h}},
             {"attention/conv_proj", {1280, h}},
             {"post_attention_norm", {h}},
             {"mlp/gate_up", {2 * f, h}},
             {"mlp/down", {h, f}},
             {"mlp/conv_base", {2, 2, h}},
             {"mlp/conv_proj", {1280, h}},
         }) {
      n.name = p + n.name;
      out.push_back(n);
    }
  }
  out.push_back({"dflash2/final_norm", {h}});
  out.push_back({"dflash2/selector/hidden", {256, h}});
  out.push_back({"dflash2/selector/predecessor", {v, 256}});
  out.push_back({"dflash2/selector/successor", {v, 256}});
  return out;
}

ignis_bound_tensor descriptor(const Named &n) {
  ignis_bound_tensor t{};
  t.name = n.name.c_str();
  t.ndim = static_cast<uint32_t>(n.shape.size());
  for (std::size_t i = 0; i < 4; ++i) {
    t.shape[i] = i < n.shape.size() ? n.shape[i] : 1;
    t.padded_shape[i] = t.shape[i];
  }
  return t;
}

// Loads `named` under `options` and returns the leaf's last-error message.
// Every arm here must fail -- a success would have reached the device.
std::string load_error(const std::vector<Named> &named, const ignis_model_load_options *options) {
  const ignis_topology topology = no_layer_topology();
  std::vector<ignis_bound_tensor> tensors;
  for (const Named &n : named) {
    tensors.push_back(descriptor(n));
  }
  if (tensors.empty()) {
    tensors.push_back(ignis_bound_tensor{});
  }
  ignis_model *model = nullptr;
  const int32_t rc = ignis_model_load(tensors.data(), named.size(), &topology,
                                      /*prefill_chunk_tokens=*/128, /*max_context_tokens=*/128,
                                      IGNIS_KV_FORMAT_BF16, options, &model);
  if (rc == 0 || model != nullptr) {
    std::fprintf(stderr, "FATAL: this load must fail before any device work\n");
    if (model != nullptr) { ignis_model_free(model); }
    std::exit(EXIT_FAILURE);
  }
  return ignis_model_last_error();
}

ignis_model_load_options dflash2(uint32_t draft_tokens) {
  ignis_model_load_options options{};
  options.size = sizeof(options);
  options.speculative_backend = IGNIS_SPECULATIVE_DFLASH2;
  options.draft_tokens = draft_tokens;
  return options;
}

bool contains(const std::string &haystack, const std::string &needle) {
  return haystack.find(needle) != std::string::npos;
}

std::vector<Named> concat(std::vector<Named> a, const std::vector<Named> &b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

} // namespace

int main() {
  const std::vector<Named> text = text_tensors();
  const std::vector<Named> drafter = dflash2_tensors();
  check(drafter.size() == 66, "the drafter schema is 66 tensors");

  // --- 1. the options struct ------------------------------------------------
  {
    ignis_model_load_options bad = dflash2(7);
    bad.size = sizeof(bad) + 4;
    const std::string m = load_error({}, &bad);
    check(contains(m, "options.size"), "an unrecognized options size is refused: " + m);
  }
  // 3 is IGNIS_SPECULATIVE_MTP since GitHub #307; 4 is the first unknown.
  for (const int32_t backend : {-1, 4, 9}) {
    ignis_model_load_options bad = dflash2(7);
    bad.speculative_backend = backend;
    const std::string m = load_error({}, &bad);
    check(contains(m, "speculative_backend") && contains(m, std::to_string(backend)),
          "backend " + std::to_string(backend) + " is refused by name: " + m);
  }
  // The draft window, by backend (GitHub #685): DFLASH2, the verify substrate
  // alone (P5-04, GitHub #153: its verify graphs are captured at it) and the
  // MTP head each hold their own cap: GitHub #687, DFLASH2 drafts up to 15,
  // two round shapes past 7, and the other two keep 7. A window outside its
  // backend's range is refused naming the option, that range, the value and
  // the backend; one inside it gets past the check, whatever stops the load
  // after it.
  {
    struct WindowRule {
      int32_t backend;
      const char *name;
      uint32_t widest;
      const char *range;
    };
    const std::vector<WindowRule> rules = {
        {IGNIS_SPECULATIVE_DFLASH2, "DFLASH2", IGNIS_DFLASH2_MAX_DRAFT_TOKENS, "1..15"},
        {IGNIS_SPECULATIVE_VERIFY_ONLY, "VERIFY_ONLY", IGNIS_VERIFY_ONLY_MAX_DRAFT_TOKENS, "1..7"},
        {IGNIS_SPECULATIVE_MTP, "MTP", IGNIS_MTP_MAX_DRAFT_TOKENS, "1..7"},
    };
    check(IGNIS_DFLASH2_MAX_DRAFT_TOKENS == 15 && IGNIS_VERIFY_ONLY_MAX_DRAFT_TOKENS == 7 &&
              IGNIS_MTP_MAX_DRAFT_TOKENS == 7 && IGNIS_BASE_SHAPE_DRAFT_TOKENS == 7,
          "DFlash2's widest window is 15, the other backends' and the base shape's 7");
    // An extended round's most lanes at the widest window are the 64 columns
    // of a base round's eight lanes.
    check(IGNIS_EXTENDED_SHAPE_MAX_LANES * (IGNIS_DFLASH2_MAX_DRAFT_TOKENS + 1) == 64 &&
              8 * (IGNIS_BASE_SHAPE_DRAFT_TOKENS + 1) == 64,
          "4 lanes of 16 columns and 8 lanes of 8 are both a round of 64 columns");
    for (const WindowRule &rule : rules) {
      for (const uint32_t window : {0u, 1u, 7u, 8u, 15u, 16u, 17u, 255u}) {
        ignis_model_load_options options = dflash2(window);
        options.speculative_backend = rule.backend;
        const std::string m = load_error({}, &options);
        const bool range_refusal = contains(m, "draft_tokens") && contains(m, "must be in");
        const std::string at = std::string(rule.name) + " window " + std::to_string(window);
        if (window >= 1 && window <= rule.widest) {
          check(!range_refusal, at + " is in its range, so not refused for it: " + m);
        } else {
          check(range_refusal && contains(m, std::string("must be in ") + rule.range + " ") &&
                    contains(m, "draft_tokens " + std::to_string(window)) && contains(m, rule.name),
                at + " is refused naming the range " + rule.range + " and the backend: " + m);
        }
      }
    }
  }
  {
    ignis_model_load_options bad{};
    bad.size = sizeof(bad);
    bad.draft_tokens = 3;
    const std::string m = load_error({}, &bad);
    check(contains(m, "draft_tokens") && contains(m, "speculative_backend"),
          "a window with no backend is refused: " + m);
  }
  // GitHub #505 (spec #503): both routes are named by the option surface; the
  // leaf accepts the integer band (GitHub #510) and the dense prefill (GitHub
  // #509), which reach the binding, and refuses a value past the prefill_linear
  // enum by name.
  {
    ignis_model_load_options band{};
    band.size = sizeof(band);
    band.prefill_attention = IGNIS_PREFILL_ATTENTION_INT8;
    const std::string m = load_error({}, &band);
    check(contains(m, "text/token_embedding"), "the integer band reaches the binding: " + m);
    ignis_model_load_options dense{};
    dense.size = sizeof(dense);
    dense.prefill_linear = IGNIS_PREFILL_LINEAR_DENSE;
    const std::string d = load_error({}, &dense);
    check(contains(d, "text/token_embedding"), "the dense prefill reaches the binding: " + d);
    ignis_model_load_options unknown{};
    unknown.size = sizeof(unknown);
    unknown.prefill_linear = 7;
    const std::string u = load_error({}, &unknown);
    check(contains(u, "prefill_linear 7"), "an unknown prefill_linear is refused by value: " + u);
    ignis_model_load_options fused{};
    fused.size = sizeof(fused);
    fused.prefill_linear = IGNIS_PREFILL_LINEAR_FUSED;
    const std::string f = load_error({}, &fused);
    check(contains(f, "text/token_embedding"), "the fused prefill reaches the binding: " + f);
  }
  // GitHub #576 (ADR 0090): the draft rule needs a window, an unknown rule is
  // refused by value, and the sampled draft's two drafter settings are
  // refused when the draw cannot use them -- read only under that rule, so a
  // fixed draft with them zeroed reaches the binding, as does a sampled one
  // under either windowed backend.
  {
    ignis_model_load_options unknown = dflash2(7);
    unknown.draft_rule = 2;
    const std::string u = load_error({}, &unknown);
    check(contains(u, "draft_rule 2"), "an unknown draft_rule is refused by value: " + u);
    ignis_model_load_options windowless{};
    windowless.size = sizeof(windowless);
    windowless.draft_rule = IGNIS_DRAFT_RULE_SAMPLED;
    windowless.drafter_temperature_factor = 0.9f;
    windowless.drafter_top_p = 0.95f;
    const std::string w = load_error({}, &windowless);
    check(contains(w, "draft_rule 1") && contains(w, "draft window"),
          "the sampled draft without a window is refused: " + w);
    for (const auto &[factor, top_p, named] :
         {std::tuple{-0.5f, 0.95f, "drafter_temperature_factor"}, std::tuple{0.9f, 1.5f, "drafter_top_p"},
          std::tuple{0.9f, -0.1f, "drafter_top_p"}, std::tuple{NAN, 0.95f, "drafter_temperature_factor"},
          std::tuple{0.9f, INFINITY, "drafter_top_p"}}) {
      ignis_model_load_options bad = dflash2(7);
      bad.draft_rule = IGNIS_DRAFT_RULE_SAMPLED;
      bad.drafter_temperature_factor = factor;
      bad.drafter_top_p = top_p;
      const std::string m = load_error({}, &bad);
      check(contains(m, named), std::string("a sampled draft's unusable ") + named + " is refused: " + m);
    }
    ignis_model_load_options fixed = dflash2(7);
    fixed.draft_rule = IGNIS_DRAFT_RULE_FIXED;
    const std::string f = load_error({}, &fixed);
    check(contains(f, "text/token_embedding"), "the fixed draft with its settings zeroed reaches the binding: " + f);
    for (const int32_t backend : {static_cast<int32_t>(IGNIS_SPECULATIVE_DFLASH2),
                                  static_cast<int32_t>(IGNIS_SPECULATIVE_VERIFY_ONLY)}) {
      for (const auto &[factor, top_p] : {std::pair{0.9f, 0.95f}, std::pair{0.0f, 0.0f}, std::pair{4.0f, 1.0f}}) {
        ignis_model_load_options sampled = dflash2(7);
        sampled.speculative_backend = backend;
        sampled.draft_rule = IGNIS_DRAFT_RULE_SAMPLED;
        sampled.drafter_temperature_factor = factor;
        sampled.drafter_top_p = top_p;
        const std::string m = load_error({}, &sampled);
        check(contains(m, "text/token_embedding"),
              "the sampled draft under backend " + std::to_string(backend) + " reaches the binding: " + m);
      }
    }
  }
  // GitHub #689: the shape rule's thresholds, read on a DFlash2 load past 7
  // drafts alone: an entry threshold past the base window's 7, or a stay
  // threshold past the load's window, is refused naming the field and its
  // range; 0 is the default and every threshold in range reaches the binding.
  // A load of one shape (7 drafts, the MTP head) never reads them.
  {
    for (const uint32_t window : {8u, 10u, 15u}) {
      for (uint32_t stay = 0; stay <= window + 1; ++stay) {
        ignis_model_load_options options = dflash2(window);
        options.shape_stay_accepted = stay;
        const std::string m = load_error({}, &options);
        const std::string at = "window " + std::to_string(window) + ", shape_stay_accepted " + std::to_string(stay);
        if (stay <= window) {
          check(contains(m, "text/token_embedding"), at + " reaches the binding: " + m);
        } else {
          check(contains(m, "shape_stay_accepted " + std::to_string(stay)) &&
                    contains(m, "1.." + std::to_string(window)),
                at + " is refused naming the field and the window: " + m);
        }
      }
      for (uint32_t enter = 0; enter <= 8; ++enter) {
        ignis_model_load_options options = dflash2(window);
        options.shape_enter_accepted = enter;
        const std::string m = load_error({}, &options);
        const std::string at = "window " + std::to_string(window) + ", shape_enter_accepted " + std::to_string(enter);
        if (enter <= 7) {
          check(contains(m, "text/token_embedding"), at + " reaches the binding: " + m);
        } else {
          check(contains(m, "shape_enter_accepted 8") && contains(m, "1..7"),
                at + " is refused naming the field and the base window: " + m);
        }
      }
    }
    // GitHub #690: and the shape policy's options, by name, the same way.
    {
      ignis_model_load_options all = dflash2(15);
      all.shape_policy = IGNIS_SHAPE_POLICY_ALL;
      all.shape_estimate_rounds = IGNIS_SHAPE_ESTIMATE_MAX_ROUNDS;
      all.shape_period_ratios[1] = 1000;
      all.shape_period_ratios[3] = 2000;
      const std::string m = load_error({}, &all);
      check(contains(m, "text/token_embedding"), "`all`, 64 rounds, ratios at 1 and 2 reach the binding: " + m);
      ignis_model_load_options policy = dflash2(15);
      policy.shape_policy = 3;
      const std::string p = load_error({}, &policy);
      check(contains(p, "shape_policy 3"), "a shape policy it does not know is refused naming the field: " + p);
      // GitHub #715: `mixed` and its cost table's entries, the same way.
      ignis_model_load_options mixed = dflash2(15);
      mixed.shape_policy = IGNIS_SHAPE_POLICY_MIXED;
      mixed.shape_mixed_period_ratios[0] = 1000;
      mixed.shape_mixed_period_ratios[11] = 2000;
      const std::string x = load_error({}, &mixed);
      check(contains(x, "text/token_embedding"), "`mixed`, mixed entries at 1 and 2 reach the binding: " + x);
      mixed.shape_mixed_period_ratios[11] = 2001;
      const std::string y = load_error({}, &mixed);
      check(contains(y, "shape_mixed_period_ratios 1000,0,0,0,0,0,0,0,0,0,0,2001") && contains(y, "1000..2000"),
            "a mixed entry past 2 is refused naming the field: " + y);
      ignis_model_load_options rounds = dflash2(15);
      rounds.shape_estimate_rounds = IGNIS_SHAPE_ESTIMATE_MAX_ROUNDS + 1;
      const std::string r = load_error({}, &rounds);
      check(contains(r, "shape_estimate_rounds 65") && contains(r, "1..64"),
            "a window past 64 rounds is refused naming the field and its range: " + r);
      ignis_model_load_options ratios = dflash2(15);
      ratios.shape_period_ratios[2] = 999;
      const std::string q = load_error({}, &ratios);
      check(contains(q, "shape_period_ratios 0,0,999,0") && contains(q, "1000..2000"),
            "a period ratio under 1 is refused naming the field: " + q);
    }
    for (const int32_t backend : {static_cast<int32_t>(IGNIS_SPECULATIVE_DFLASH2),
                                  static_cast<int32_t>(IGNIS_SPECULATIVE_MTP)}) {
      ignis_model_load_options one_shape = dflash2(7);
      one_shape.speculative_backend = backend;
      one_shape.shape_enter_accepted = 9;
      one_shape.shape_stay_accepted = 12;
      one_shape.shape_policy = 3;
      one_shape.shape_mixed_period_ratios[0] = 999;
      one_shape.shape_estimate_rounds = 65;
      one_shape.shape_period_ratios[0] = 999;
      const std::string m = load_error({}, &one_shape);
      check(!contains(m, "shape_"), "backend " + std::to_string(backend) +
                                        " at 7 drafts reads no shape threshold or policy: " + m);
    }
  }
  // The control arm for the checks above: every valid window gets past them
  // and fails on binding instead.
  for (uint32_t window = 1; window <= IGNIS_DFLASH2_MAX_DRAFT_TOKENS; ++window) {
    const ignis_model_load_options ok = dflash2(window);
    const std::string m = load_error({}, &ok);
    check(contains(m, "text/token_embedding"),
          "window " + std::to_string(window) + " reaches the binding: " + m);
  }
  // GitHub #687: the sampled draft builds the target's distribution over a
  // round's columns, 16 at DFlash2's widest window: the load takes it there too.
  for (const uint32_t window : {8u, 15u}) {
    ignis_model_load_options sampled = dflash2(window);
    sampled.draft_rule = IGNIS_DRAFT_RULE_SAMPLED;
    sampled.drafter_temperature_factor = 0.9f;
    sampled.drafter_top_p = 0.95f;
    const std::string m = load_error({}, &sampled);
    check(contains(m, "text/token_embedding"),
          "the sampled draft at a window of " + std::to_string(window) + " reaches the binding: " + m);
  }

  // GitHub #812: the drafter's dimensions, as its file states them (NULL above: Qwen3.8-27B's). One no
  // operation runs, one that is another model's, and a window past its own drafts are refused by name,
  // before anything binds; Qwen3.8-27B's named reaches the binding as NULL does.
  {
    const ignis_dflash2_geometry dense = test_dflash2::kQwen38_27b;
    ignis_model_load_options named = dflash2(15);
    named.dflash2 = &dense;
    const struct {
      const char *what;
      ignis_dflash2_geometry geometry;
      uint32_t draft_tokens;
      std::initializer_list<const char *> refusal;
    } arms[] = {
        {"Qwen4-35B-A3B's drafter on a model of hidden 5120", test_dflash2::kQwen4_35bA3b, 7,
         {"DFlash2 drafter reads hidden 2048", "the model's are 5120"}},
        {"24 query heads at hidden 5120", [] { auto g = test_dflash2::kQwen38_27b; g.query_heads = 24; return g; }(), 7,
         {"drafter's query_heads is 24", "Qwen3.8-27B's 32"}},
        {"a causal block at hidden 5120", [] { auto g = test_dflash2::kQwen38_27b; g.causal = 1; return g; }(), 7,
         {"drafter's causal is 1"}},
        {"a window past the drafter's drafts", [] { auto g = test_dflash2::kQwen38_27b; g.max_draft_tokens = 7; return g; }(), 8,
         {"draft_tokens 8", "7 drafts"}},
        {"a tap past the model's layers", test_dflash2::kQwen38_27b, 7, {"taps layer 61", "the model has 0"}},
    };
    for (const auto &arm : arms) {
      ignis_model_load_options options = dflash2(arm.draft_tokens);
      options.dflash2 = &arm.geometry;
      const std::string m = load_error(concat(text, drafter), &options);
      bool all = true;
      for (const char *part : arm.refusal) all = all && contains(m, part);
      check(all && !contains(m, "text/"), std::string(arm.what) + " is refused by name before binding: " + m);
    }
    // Read under DFLASH2 alone: the MTP head's load never looks at it.
    ignis_model_load_options mtp = dflash2(3);
    mtp.speculative_backend = IGNIS_SPECULATIVE_MTP;
    const ignis_dflash2_geometry nothing{};
    mtp.dflash2 = &nothing;
    const std::string m = load_error({}, &mtp);
    check(contains(m, "text/token_embedding"), "the MTP head's load reads no DFlash2 geometry: " + m);
  }

  // --- 2. the drafter schema ------------------------------------------------
  const ignis_model_load_options spec = dflash2(7);
  {
    // All 66 bound: the load gets past them and fails on the one extra.
    const std::string m = load_error(concat(concat(text, drafter), {{"dflash2/extra", {1}}}), &spec);
    check(contains(m, "extra bound tensor: dflash2/extra"), "every dflash2 tensor binds: " + m);
  }
  for (std::size_t drop = 0; drop < drafter.size(); ++drop) {
    std::vector<Named> partial = text;
    for (std::size_t i = 0; i < drafter.size(); ++i) {
      if (i != drop) { partial.push_back(drafter[i]); }
    }
    const std::string m = load_error(partial, &spec);
    check(contains(m, "missing bound tensor: " + drafter[drop].name),
          "a missing " + drafter[drop].name + " is named: " + m);
  }
  for (std::size_t bend = 0; bend < drafter.size(); ++bend) {
    std::vector<Named> bent = drafter;
    bent[bend].shape[0] += 1;
    const std::string m = load_error(concat(text, bent), &spec);
    check(contains(m, bent[bend].name + " has an unexpected shape"),
          "a mis-shaped " + bent[bend].name + " is named: " + m);
  }
  {
    // Without the option the leaf asks for none of them.
    const std::string m = load_error(concat(text, drafter), nullptr);
    check(contains(m, "extra bound tensor: dflash2/feature_projection"),
          "without the option the drafter's tensors are extras: " + m);
  }
  {
    // P5-04 (GitHub #153): VERIFY_ONLY binds no drafter either -- the
    // verify substrate needs the text scope alone -- so the same tensors are
    // extras under it too.
    ignis_model_load_options verify_only = dflash2(7);
    verify_only.speculative_backend = IGNIS_SPECULATIVE_VERIFY_ONLY;
    const std::string m = load_error(concat(text, drafter), &verify_only);
    check(contains(m, "extra bound tensor: dflash2/feature_projection"),
          "under VERIFY_ONLY the drafter's tensors are extras: " + m);
  }

  if (g_failed != 0) {
    std::fprintf(stderr, "model load speculative options test: %d check(s) failed\n", g_failed);
    return 1;
  }
  std::printf("model load speculative options test: ok\n");
  return 0;
}
