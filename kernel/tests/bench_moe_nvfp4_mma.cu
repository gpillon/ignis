// Qwen4-35B-A3B's routed experts for one prompt chunk of one layer: the NVFP4 records on the FP4
// tensor cores against the reference kernels it replaces (GitHub #847, unless --no-reference) and
// against the trellis records' prompt route (unless --no-trellis) -- OURS (GitHub #848, spec #842).
//
// A tool, not a CTest: timing wants the card to itself. Layer `--layer` (20) of the real files,
// the NVFP4 one in $IGNIS_QWEN4_NVFP4_DIR and the trellis one in $IGNIS_QWEN4_DIR, both routed
// alike: each token's eight experts drawn from the NVFP4 file's record/expert_traffic of the layer
// (or (8 t + r) mod 256, --uniform), the same inputs. Each route runs --warmup calls and then
// --runs calls, each timed alone with CUDA events; the median and the fastest are printed, with the
// bandwidth of the records the call reads once (every selected expert's two records) and the time
// those bytes take at --bandwidth GB/s, the card's DRAM.

#include "ignis_moe.h"
#include "moe_nvfp4_host.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace moe_test;
using namespace moe_test::nvfp4;

namespace {

std::string env_dir(const char *name, const char *unset) {
  const char *v = std::getenv(name);
  return v != nullptr && *v != '\0' ? v : unset;
}

// The trellis file's layer `l`: each expert's two records (their K from the index's format) in one
// buffer, and the slot table.
bool trellis_layer(const IgnisFile &file, int l, DeviceBytes &records, DeviceBytes &slots, std::string &why) {
  std::vector<uint8_t> host;
  std::vector<std::pair<uint64_t, uint32_t>> places;  // (offset in host, k2) per (expert, projection)
  const std::string prefix = "layers." + std::to_string(l) + ".mlp.experts.";
  for (int e = 0; e < kE; ++e) {
    for (int p = 0; p < 2; ++p) {
      const std::string name = prefix + std::to_string(e) + (p == 0 ? ".gate_up_proj" : ".down_proj");
      const std::size_t i = file.index.find("\"name\":\"" + name + "\"");
      if (i == std::string::npos) {
        why = "no " + name;
        return false;
      }
      const std::string entry = file.index.substr(file.index.rfind('{', i), file.index.find('}', i) - file.index.rfind('{', i));
      const std::size_t f = entry.find("\"format\":\"TRELLIS_MUL1_K");
      if (f == std::string::npos) {
        why = name + " is no trellis record";
        return false;
      }
      const std::string k = entry.substr(f + 24, entry.find('"', f + 24) - (f + 24));
      const uint32_t k2 = k == "2" ? 4 : k == "2P5" ? 5 : k == "3" ? 6 : k == "4" ? 8 : 0;
      uint64_t bytes = 0, at = 0, listed = 0;
      if (k2 == 0 || ignis_moe_record_bytes(&kGeometry, static_cast<uint32_t>(p), k2, &bytes) != 0 ||
          !file.find(name, &at, &listed) || listed != bytes) {
        why = name + ": K " + k + " and its size are not a trellis record's";
        return false;
      }
      places.emplace_back(host.size(), k2);
      host.resize(host.size() + bytes);
      if (!file.read(name, bytes, host.data() + places.back().first)) {
        why = "cannot read " + name;
        return false;
      }
    }
  }
  records = DeviceBytes(host.size());
  upload(records, host);
  std::vector<ignis_moe_slot> table(2 * kE);
  for (int i = 0; i < 2 * kE; ++i) table[i] = ignis_moe_slot{records.as<uint8_t>() + places[i].first, places[i].second, 0};
  slots = DeviceBytes(table.size() * sizeof(ignis_moe_slot));
  upload(slots, table);
  return true;
}

struct Timing {
  float median_ms, best_ms;
};

template <class F> Timing time_calls(F call, int warmup, int runs) {
  for (int i = 0; i < warmup; ++i) call();
  MOE_CUDA(cudaDeviceSynchronize());
  cudaEvent_t a, b;
  MOE_CUDA(cudaEventCreate(&a));
  MOE_CUDA(cudaEventCreate(&b));
  std::vector<float> ms;
  for (int i = 0; i < runs; ++i) {
    MOE_CUDA(cudaEventRecord(a, nullptr));
    call();
    MOE_CUDA(cudaEventRecord(b, nullptr));
    MOE_CUDA(cudaEventSynchronize(b));
    float t = 0.0f;
    MOE_CUDA(cudaEventElapsedTime(&t, a, b));
    ms.push_back(t);
  }
  MOE_CUDA(cudaEventDestroy(a));
  MOE_CUDA(cudaEventDestroy(b));
  std::sort(ms.begin(), ms.end());
  return Timing{ms[ms.size() / 2], ms.front()};
}

}  // namespace

int main(int argc, char **argv) {
  int layer_id = 20, tokens = 2048, warmup = 5, runs = 30;
  bool uniform = false, skip_trellis = false, skip_reference = false;
  double bandwidth = 1792.0;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() { return i + 1 < argc ? std::atof(argv[++i]) : 0.0; };
    if (a == "--layer") layer_id = static_cast<int>(next());
    else if (a == "--tokens") tokens = static_cast<int>(next());
    else if (a == "--warmup") warmup = static_cast<int>(next());
    else if (a == "--runs") runs = static_cast<int>(next());
    else if (a == "--bandwidth") bandwidth = next();
    else if (a == "--uniform") uniform = true;
    else if (a == "--no-trellis") skip_trellis = true;
    else if (a == "--no-reference") skip_reference = true;
    else {
      std::fprintf(stderr, "usage: %s [--layer L] [--tokens T] [--warmup N] [--runs N] [--bandwidth GB/s] [--uniform] [--no-trellis] [--no-reference]\n",
                   argv[0]);
      return 2;
    }
  }
  if (tokens < 1 || runs < 1) return 2;
  const std::string nvfp4_path =
      env_dir("IGNIS_QWEN4_NVFP4_DIR", "<IGNIS_QWEN4_NVFP4_DIR unset>") + "/qwen4_35b_a3b_nvfp4.ignis";
  const std::string trellis_path = env_dir("IGNIS_QWEN4_DIR", "<IGNIS_QWEN4_DIR unset>") + "/qwen4_35b_a3b.ignis";

  IgnisFile nvfp4_file;
  Layer layer;
  std::vector<int64_t> traffic;
  std::string why;
  if (!nvfp4_file.open(nvfp4_path) || !real_layer(nvfp4_file, layer_id, layer, traffic, why)) {
    std::fprintf(stderr, "the NVFP4 file %s: %s\n", nvfp4_path.c_str(), why.empty() ? "cannot open it" : why.c_str());
    return 1;
  }
  layer.place();

  // The call: routing and inputs as test_moe_nvfp4_mma's real arm makes them.
  std::vector<int32_t> ids(static_cast<std::size_t>(tokens) * kTop);
  std::vector<float> weights(ids.size());
  std::vector<double> cdf(kE);
  double total = 0.0;
  for (int e = 0; e < kE; ++e) cdf[e] = total += static_cast<double>(traffic[e]);
  uint64_t draw = 0;
  for (int t = 0; t < tokens; ++t) {
    int32_t *row = &ids[static_cast<std::size_t>(t) * kTop];
    for (int n = 0; n < kTop;) {
      int32_t e = uniform ? (kTop * t + n) % kE
                          : static_cast<int32_t>(std::upper_bound(cdf.begin(), cdf.end(),
                                                                  (hash_u32(6100, draw++) + 0.5) / 4294967296.0 * total) -
                                                 cdf.begin());
      e = std::min(e, kE - 1);
      if (std::find(row, row + n, e) == row + n) row[n++] = e;
    }
    for (int r = 0; r < kTop; ++r) weights[static_cast<std::size_t>(t) * kTop + r] = 1.0f / kTop;
  }
  std::vector<uint16_t> x(static_cast<std::size_t>(tokens) * kH);
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = f32_to_bf16(hash_uniform(6200, i, layer.scales.gate_up * 6.0f * 448.0f * 0.5f));
  std::vector<bool> selected(kE, false);
  for (int32_t e : ids) selected[e] = true;
  const int distinct = static_cast<int>(std::count(selected.begin(), selected.end(), true));

  DeviceBytes dx(x.size() * 2), dids(ids.size() * 4), dw(weights.size() * 4);
  upload(dx, x);
  upload(dids, ids);
  upload(dw, weights);
  DeviceBytes workspace(ignis_moe_workspace_bytes(&kGeometry, IGNIS_MOE_DECODE_MAX_TOKENS, static_cast<uint32_t>(tokens)));
  DeviceBytes acc(static_cast<std::size_t>(tokens) * kH * 8);
  const ignis_moe_workspace ws{workspace.p, IGNIS_MOE_DECODE_MAX_TOKENS, static_cast<uint32_t>(tokens),
                               IGNIS_MOE_DECODE_SELECTED, kGeometry};
  MOE_RC(ignis_moe_workspace_init(&ws, acc.as<int64_t>(), nullptr));

  std::printf("layer %d, %d tokens, %s routing: %d distinct experts\n", layer_id, tokens,
              uniform ? "uniform" : "calibration-traffic", distinct);
  auto report = [&](const char *what, Timing t, double bytes) {
    std::printf("  %-34s median %8.1f us, fastest %8.1f us; its records %6.1f MB, %6.0f GB/s at the median (%6.1f us at %.0f GB/s)\n",
                what, t.median_ms * 1e3, t.best_ms * 1e3, bytes / 1e6, bytes / (t.median_ms * 1e-3) / 1e9,
                bytes / (bandwidth * 1e9) * 1e6, bandwidth);
  };

  const double nvfp4_bytes = static_cast<double>(distinct) * static_cast<double>(Layer::expert_bytes());
  const Timing mma = time_calls(
      [&]() {
        MOE_RC(ignis_moe_nvfp4_experts_prefill_mma(dx.p, static_cast<uint32_t>(tokens), dids.as<int32_t>(), dw.as<float>(),
                                                   layer.slots.as<ignis_moe_slot>(), &layer.scales, &ws,
                                                   acc.as<int64_t>(), nullptr));
      },
      warmup, runs);
  report("NVFP4, FP4 tensor cores", mma, nvfp4_bytes);
  if (!skip_reference) {
    // The reference kernels it replaces (GitHub #847): slow by design, so fewer calls.
    const Timing reference = time_calls(
        [&]() {
          MOE_RC(ignis_moe_nvfp4_experts_prefill(dx.p, static_cast<uint32_t>(tokens), dids.as<int32_t>(), dw.as<float>(),
                                                 layer.slots.as<ignis_moe_slot>(), &layer.scales, &ws, acc.as<int64_t>(),
                                                 nullptr));
        },
        1, 3);
    report("NVFP4, the reference kernels", reference, nvfp4_bytes);
  }

  if (!skip_trellis) {
    IgnisFile trellis_file;
    DeviceBytes trellis_records, trellis_slots;
    why.clear();
    if (!trellis_file.open(trellis_path) || !trellis_layer(trellis_file, layer_id, trellis_records, trellis_slots, why)) {
      std::fprintf(stderr, "the trellis file %s: %s\n", trellis_path.c_str(), why.empty() ? "cannot open it" : why.c_str());
      return 1;
    }
    const double per_expert = static_cast<double>(trellis_records.bytes) / kE;
    const Timing trellis = time_calls(
        [&]() {
          MOE_RC(ignis_moe_experts_prefill(dx.p, static_cast<uint32_t>(tokens), dids.as<int32_t>(), dw.as<float>(),
                                           trellis_slots.as<ignis_moe_slot>(), &ws, acc.as<int64_t>(), nullptr));
        },
        warmup, runs);
    report("trellis, the prompt route", trellis, per_expert * distinct);
    std::printf("  NVFP4 / trellis: %.2fx the time\n", mma.median_ms / trellis.median_ms);
  }
  return 0;
}
