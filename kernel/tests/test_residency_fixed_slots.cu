// GitHub #856 -- OURS: a device-only residency's fixed slot table (ignis_residency_slots_fixed),
// read with no step, against the step it replaces, on the same routing.
//
// A load that holds every expert on the card runs, in place of each MoE layer's residency step
// (the router's logits, the routed demand step with its select, the next layer's router and the
// prefetch half on residency's branch; a prompt chunk's router then the demand step), the router's
// own selection (ignis_moe_router) and the expert op on the table the admission filled. Held here
// on a device-only residency of two layers over every expert of the geometry, each projection's
// record a real trellis record of its K (moe_experts_common.h's set, shared by many keys):
//   - ignis_residency_slots_fixed: 0 for NULL, for a residency with a host pool and before the
//     admission is finished; 1 once it is;
//   - per call (decode rounds of 1, 3 and 8 rows, prompt chunks of 5 and 64 tokens, both layers):
//     the step's route and the fixed table's route select the same ids and weights, bit for bit,
//     read the same slots (every selected projection's entry after the step is the one the
//     admission wrote), and the expert op's accumulator is the same bits;
//   - a fixed-table decode round captured in a CUDA graph and replayed: the eager bits;
//   - after every step, no miss and no entry of either table moved.
// Before each route the ids, weights and logits hold stale values whose top experts are the
// geometry's last (GitHub #819's pattern), so a route that read them early would differ. Built at
// Flash-Next's and Qwen4-35B-A3B's geometries. Same no-SKIP_RETURN_CODE rule as every GPU test here
// (ADR 0006).

#include "ignis_moe.h"
#include "ignis_residency.h"
#include "moe_experts_common.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace moe_test;

namespace {

#define RES_OK(expr)                                                                             \
  do {                                                                                           \
    if ((expr) != 0) {                                                                           \
      std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #expr, ignis_residency_last_error()); \
      std::exit(1);                                                                              \
    }                                                                                            \
  } while (0)

constexpr uint32_t kLayers = 2;
constexpr uint32_t kKeys = kLayers * kE * 2;
constexpr uint32_t kChunk = 64;  // the widest prompt chunk here
constexpr uint32_t kDecodeRows = IGNIS_MOE_DECODE_MAX_TOKENS;

uint32_t class_of(uint32_t projection, uint32_t k2) {
  return projection * 4 + (k2 == 4 ? 0 : k2 == 5 ? 1 : k2 == 6 ? 2 : 3);
}

bool same_slot(const ignis_moe_slot &a, const ignis_moe_slot &b) { return a.record == b.record && a.k2 == b.k2; }

std::vector<ignis_moe_slot> table_of(ignis_residency *r, uint32_t layer) {
  return download<ignis_moe_slot>(ignis_residency_slot_table(r, layer), static_cast<std::size_t>(kE) * 2);
}

// A residency beside a host pool (an offloaded load) never has a fixed table, warm or not.
void pooled_is_not_fixed() {
  constexpr uint64_t kRecord = 4096;
  ignis_residency_desc desc{};
  desc.layers = 1;
  desc.experts = kE;
  for (uint32_t c = 0; c < IGNIS_RESIDENCY_CLASSES; ++c) desc.record_bytes[c] = kRecord;
  desc.capacity[0] = desc.capacity[4] = 4 * kTop;
  desc.max_tokens = 4;
  desc.lookahead_width = 4;
  desc.prefill_lookahead_width = 4;
  desc.top_k = kTop;
  desc.prefetch_budget_one_row_bytes = IGNIS_RESIDENCY_NO_BUDGET;
  desc.staging_half_bytes = 2ull * kE * kRecord;
  desc.host_pool_bytes = 2ull * kE * kRecord;
  desc.copy_blocks = 4;
  std::vector<uint8_t> k2(2 * kE, 4);
  std::vector<uint64_t> offsets(2 * kE);
  for (uint32_t key = 0; key < 2 * kE; ++key) offsets[key] = key * kRecord;
  ignis_residency *r = nullptr;
  RES_OK(ignis_residency_create(&desc, k2.data(), offsets.data(), &r));
  check(ignis_residency_slots_fixed(r) == 0, "a residency with a host pool has no fixed table");
  std::vector<uint32_t> hot(2 * kTop);
  for (uint32_t i = 0; i < hot.size(); ++i) hot[i] = i;
  uint32_t admitted = 0;
  RES_OK(ignis_residency_warm_start(r, hot.data(), static_cast<uint32_t>(hot.size()), &admitted));
  check(ignis_residency_slots_fixed(r) == 0, "a warm residency with a host pool has no fixed table");
  ignis_residency_free(r);
}

struct Routed {
  std::vector<int32_t> ids;
  std::vector<uint32_t> weights;  // bits
  std::vector<int64_t> acc;
};

}  // namespace

int main() {
  MOE_CUDA(cudaSetDevice(0));
  MOE_RC(ignis_moe_prepare(&kGeometry));
  std::printf("fixed slot table at %d / %d / %d x top-%d, %u layers\n", kH, kI, kE, kTop, kLayers);
  check(ignis_residency_slots_fixed(nullptr) == 0, "no residency: no fixed table");
  pooled_is_not_fixed();

  // Every key's record: its expert's gate/up or down record of the set, all of them in one host
  // buffer that the admission copies from.
  ExpertSet set;
  std::vector<uint8_t> src;
  std::vector<uint64_t> gu_at(kRecords), dn_at(kRecords);
  for (int i = 0; i < 2 * kRecords; ++i) {
    const std::vector<uint8_t> b = i < kRecords ? set.gu[i].bytes() : set.dn[i - kRecords].bytes();
    (i < kRecords ? gu_at[i] : dn_at[i - kRecords]) = src.size();
    src.insert(src.end(), b.begin(), b.end());
  }
  std::vector<uint8_t> k2(kKeys);
  std::vector<uint64_t> key_src(kKeys);
  uint32_t count[IGNIS_RESIDENCY_CLASSES] = {};
  for (uint32_t key = 0; key < kKeys; ++key) {
    const int e = static_cast<int>(key / 2 % kE);
    const uint32_t p = key & 1;
    const int rec = p == IGNIS_MOE_PROJ_GATE_UP ? ExpertSet::gu_record(e) : ExpertSet::dn_record(e);
    k2[key] = static_cast<uint8_t>(p == IGNIS_MOE_PROJ_GATE_UP ? set.gu[rec].k2 : set.dn[rec].k2);
    key_src[key] = p == IGNIS_MOE_PROJ_GATE_UP ? gu_at[rec] : dn_at[rec];
    ++count[class_of(p, k2[key])];
  }
  ignis_residency_desc desc{};
  desc.layers = kLayers;
  desc.experts = kE;
  uint64_t pools = 0;
  for (uint32_t c = 0; c < IGNIS_RESIDENCY_CLASSES; ++c) {
    const uint32_t k2s[4] = {4, 5, 6, 8};
    MOE_RC(ignis_moe_record_bytes(&kGeometry, c / 4, k2s[c % 4], &desc.record_bytes[c]));
    desc.capacity[c] = count[c];
    pools += count[c] * desc.record_bytes[c];
  }
  // The load's own device-only desc: the served lookahead width, no ring, no host pool.
  desc.max_tokens = kChunk;
  desc.lookahead_width = 16;
  desc.prefill_lookahead_width = kTop;
  desc.top_k = kTop;
  desc.prefetch_budget_one_row_bytes = IGNIS_RESIDENCY_NO_BUDGET;
  desc.staging_half_bytes = 0;
  desc.host_pool_bytes = 0;
  desc.copy_blocks = 16;
  ignis_residency *r = nullptr;
  RES_OK(ignis_residency_create(&desc, k2.data(), nullptr, &r));
  check(ignis_residency_slots_fixed(r) == 0, "a device-only residency before its admission has no fixed table");
  for (uint32_t l = 0; l < kLayers; ++l) {
    std::vector<uint32_t> keys(2 * kE);
    std::vector<uint64_t> offs(2 * kE);
    for (uint32_t i = 0; i < 2 * kE; ++i) {
      keys[i] = l * 2 * kE + i;
      offs[i] = key_src[keys[i]];
    }
    RES_OK(ignis_residency_admit(r, keys.data(), 2 * kE, src.data(), offs.data()));
    if (l == 0) check(ignis_residency_slots_fixed(r) == 0, "a device-only residency mid-admission has no fixed table");
  }
  RES_OK(ignis_residency_admit_finish(r));
  check(ignis_residency_slots_fixed(r) == 1, "a device-only residency once admitted has a fixed table");
  std::printf("  device-only residency: %u keys, %.0f MB of pools\n", kKeys, static_cast<double>(pools) / 1e6);
  std::vector<std::vector<ignis_moe_slot>> fixed;
  for (uint32_t l = 0; l < kLayers; ++l) fixed.push_back(table_of(r, l));
  for (uint32_t l = 0; l < kLayers; ++l) {
    bool every = true;
    for (const ignis_moe_slot &s : fixed[l]) every = every && s.record != nullptr;
    check(every, "layer " + std::to_string(l) + ": every projection has its slot");
  }

  // Each layer's router (BF16 [experts][hidden]), and the next layer's for the lookahead.
  std::vector<DeviceBytes> router;
  for (uint32_t l = 0; l < kLayers; ++l) {
    std::vector<uint16_t> w(static_cast<std::size_t>(kE) * kH);
    for (std::size_t i = 0; i < w.size(); ++i) w[i] = f32_to_bf16(hash_uniform(8560 + l, i, 0.05f));
    router.emplace_back(w.size() * 2);
    upload(router.back(), w);
  }
  DeviceBytes x(static_cast<std::size_t>(kChunk) * kH * 2), ids(kChunk * kTop * 4), weights(kChunk * kTop * 4);
  DeviceBytes logits(static_cast<std::size_t>(kChunk) * kE * 4), look(static_cast<std::size_t>(kChunk) * kE * 4);
  DeviceBytes workspace(ignis_moe_workspace_bytes(&kGeometry, kDecodeRows, kChunk));
  DeviceBytes acc(static_cast<std::size_t>(kChunk) * kH * 8);
  const ignis_moe_workspace ws{workspace.p, kDecodeRows, kChunk, IGNIS_MOE_DECODE_SELECTED, kGeometry};
  MOE_RC(ignis_moe_workspace_init(&ws, acc.as<int64_t>(), nullptr));
  MOE_CUDA(cudaDeviceSynchronize());
  cudaStream_t s;
  MOE_CUDA(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));

  // Stale router outputs: every row's ids the geometry's last experts, its logits rising to them.
  std::vector<int32_t> stale_ids(static_cast<std::size_t>(kChunk) * kTop);
  std::vector<float> stale_weights(stale_ids.size(), 1.0f / kTop), stale_logits(static_cast<std::size_t>(kChunk) * kE);
  for (std::size_t i = 0; i < stale_ids.size(); ++i) stale_ids[i] = kE - 1 - static_cast<int32_t>(i % kTop);
  for (std::size_t i = 0; i < stale_logits.size(); ++i) stale_logits[i] = static_cast<float>(i % kE) / kE;
  const auto stale = [&] {
    MOE_CUDA(cudaMemcpyAsync(ids.p, stale_ids.data(), stale_ids.size() * 4, cudaMemcpyHostToDevice, s));
    MOE_CUDA(cudaMemcpyAsync(weights.p, stale_weights.data(), stale_weights.size() * 4, cudaMemcpyHostToDevice, s));
    MOE_CUDA(cudaMemcpyAsync(logits.p, stale_logits.data(), stale_logits.size() * 4, cudaMemcpyHostToDevice, s));
    MOE_CUDA(cudaMemcpyAsync(look.p, stale_logits.data(), stale_logits.size() * 4, cudaMemcpyHostToDevice, s));
  };
  const auto experts = [&](bool decode, uint32_t rows, uint32_t layer) {
    const ignis_moe_slot *slots = ignis_residency_slot_table(r, layer);
    MOE_RC(decode ? ignis_moe_experts_decode(x.p, rows, ids.as<int32_t>(), weights.as<float>(), slots, &ws,
                                             acc.as<int64_t>(), s)
                  : ignis_moe_experts_prefill(x.p, rows, ids.as<int32_t>(), weights.as<float>(), slots, &ws,
                                              acc.as<int64_t>(), s));
  };
  const auto read = [&](uint32_t rows) {
    MOE_CUDA(cudaStreamSynchronize(s));
    Routed out;
    out.ids = download<int32_t>(ids.p, static_cast<std::size_t>(rows) * kTop);
    out.weights = download<uint32_t>(weights.p, static_cast<std::size_t>(rows) * kTop);
    out.acc = download<int64_t>(acc.p, static_cast<std::size_t>(rows) * kH);
    MOE_CUDA(cudaMemset(acc.p, 0, static_cast<std::size_t>(rows) * kH * 8));
    MOE_CUDA(cudaDeviceSynchronize());
    return out;
  };
  // The step's route, as the program ran it on every load: a decode round's select inside the
  // routed demand step, a chunk's in the router; the lookahead on residency's branch.
  const auto stepped = [&](bool decode, uint32_t rows, uint32_t layer) {
    stale();
    void *branch = nullptr;
    void **lookahead = layer + 1 < kLayers ? &branch : nullptr;
    if (decode) {
      MOE_RC(ignis_moe_router_logits(&kGeometry, x.p, rows, router[layer].p, logits.as<float>(), s));
      RES_OK(ignis_residency_step_demand_routed(r, layer, IGNIS_RESIDENCY_DECODE, logits.as<float>(), ids.as<int32_t>(),
                                                weights.as<float>(), rows, s, lookahead));
    } else {
      MOE_RC(ignis_moe_router(&kGeometry, x.p, rows, router[layer].p, ids.as<int32_t>(), weights.as<float>(),
                              logits.as<float>(), s));
      RES_OK(ignis_residency_step_demand(r, layer, IGNIS_RESIDENCY_PREFILL, ids.as<int32_t>(), rows, s, lookahead));
    }
    check((branch != nullptr) == (layer + 1 < kLayers), "the step forks its lookahead before the last layer");
    if (branch != nullptr) {
      MOE_RC(ignis_moe_router_logits(&kGeometry, x.p, rows, router[layer + 1].p, look.as<float>(), branch));
      RES_OK(ignis_residency_step_prefetch(r, look.as<float>(), rows));
    }
    experts(decode, rows, layer);
    RES_OK(ignis_residency_join(r, s));
    return read(rows);
  };
  // The fixed table's route: the router's own selection, the expert op on the admission's table.
  const auto unstepped = [&](bool decode, uint32_t rows, uint32_t layer) {
    stale();
    MOE_RC(ignis_moe_router(&kGeometry, x.p, rows, router[layer].p, ids.as<int32_t>(), weights.as<float>(),
                            logits.as<float>(), s));
    experts(decode, rows, layer);
    return read(rows);
  };

  struct Call {
    bool decode;
    uint32_t rows;
  };
  int calls = 0;
  for (const Call call : {Call{true, 1}, Call{true, 3}, Call{true, kDecodeRows}, Call{false, 5}, Call{false, kChunk}}) {
    for (uint32_t layer = 0; layer < kLayers; ++layer) {
      const std::string at = std::string(call.decode ? "decode round of " : "prompt chunk of ") +
                             std::to_string(call.rows) + " row(s), layer " + std::to_string(layer);
      upload(x, make_tokens(static_cast<int>(call.rows), 8561 + call.rows * 4 + layer, 1.0f));
      const Routed step = stepped(call.decode, call.rows, layer);
      const std::vector<ignis_moe_slot> after = table_of(r, layer);
      const Routed fixed_route = unstepped(call.decode, call.rows, layer);
      check(step.ids == fixed_route.ids, at + ": the same ids");
      check(step.weights == fixed_route.weights, at + ": the same weights, bit for bit");
      bool fresh = true;  // not one stale id left
      for (int32_t e : step.ids) fresh = fresh && e >= 0 && e < kE;
      check(fresh && step.ids != std::vector<int32_t>(stale_ids.begin(), stale_ids.begin() + step.ids.size()),
            at + ": the router wrote the ids");
      bool slots = true;
      for (int32_t e : fixed_route.ids) {
        for (uint32_t p = 0; p < 2; ++p) slots = slots && same_slot(after[2 * e + p], fixed[layer][2 * e + p]);
      }
      check(slots, at + ": every selected projection reads the slot the admission gave it");
      bool summed = false;
      for (int64_t v : fixed_route.acc) summed = summed || v != 0;
      check(summed, at + ": the experts summed something");
      check(step.acc == fixed_route.acc, at + ": the accumulator, bit for bit");
      ++calls;
    }
  }
  std::printf("  %d calls: the step's route and the fixed table's select, read and sum the same bits\n", calls);

  // A fixed-table decode round from a captured graph, replayed twice: the eager round's bits.
  {
    upload(x, make_tokens(1, 8599, 1.0f));
    const Routed eager = unstepped(true, 1, 0);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    MOE_CUDA(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    MOE_RC(ignis_moe_router(&kGeometry, x.p, 1, router[0].p, ids.as<int32_t>(), weights.as<float>(), logits.as<float>(), s));
    experts(true, 1, 0);
    MOE_CUDA(cudaStreamEndCapture(s, &graph));
    MOE_CUDA(cudaGraphInstantiate(&exec, graph, 0));
    for (int replay = 0; replay < 2; ++replay) {
      stale();
      MOE_CUDA(cudaGraphLaunch(exec, s));
      const Routed replayed = read(1);
      check(replayed.ids == eager.ids && replayed.weights == eager.weights && replayed.acc == eager.acc,
            "replay " + std::to_string(replay) + ": the captured round is the eager one, bit for bit");
    }
    MOE_CUDA(cudaGraphExecDestroy(exec));
    MOE_CUDA(cudaGraphDestroy(graph));
  }

  // The steps hit everything and moved no entry.
  ignis_residency_counters counters{};
  RES_OK(ignis_residency_read_counters(r, &counters));
  uint64_t hits = 0, misses = 0;
  for (uint32_t c = 0; c < IGNIS_RESIDENCY_CLASSES; ++c) {
    for (uint32_t p = 0; p < 2; ++p) {
      hits += counters.hits[c][p];
      misses += counters.misses[c][p];
    }
  }
  check(hits > 0 && misses == 0, "the steps hit every selection: " + std::to_string(hits) + " hits, " +
                                     std::to_string(misses) + " misses");
  for (uint32_t l = 0; l < kLayers; ++l) {
    const std::vector<ignis_moe_slot> now = table_of(r, l);
    bool same = true;
    for (std::size_t i = 0; i < now.size(); ++i) same = same && same_slot(now[i], fixed[l][i]);
    check(same, "layer " + std::to_string(l) + ": no entry moved");
  }
  check(ignis_residency_slots_fixed(r) == 1, "the table stays fixed");

  MOE_CUDA(cudaStreamDestroy(s));
  ignis_residency_free(r);
  if (g_failed != 0) {
    std::fprintf(stderr, "test_residency_fixed_slots: %d failure(s)\n", g_failed);
    return 1;
  }
  std::printf("test_residency_fixed_slots: OK\n");
  return 0;
}
