// The selected route against the register kernel it replaces -- OURS (GitHub #824;
// kernel/src/moe_decode.cu).
//
// IGNIS_MOE_DECODE_SELECTED runs the register kernel's work units (moe_decode.cu): the same gate/up
// and down units, the same rotated operands under the same per-row power-of-two scales, the same
// m16n8k16 chain over the k-tiles in the same order, the same fixed-point sums and the eighth
// arrival's SwiGLU. Only the rows a unit carries change: an expert's units carry the tokens that
// selected it, compacted, where the register kernel carries every token of the call and drops the
// others at the end. A row's values do not depend on the unit's other rows, so it claims the
// register kernel's bits, and every arm here compares accumulators bit for bit. Below 3 tokens the
// route launches the register kernel itself, so the widths that exercise it are 3 to 8:
//
//   per call     1 to 8 tokens, three routings each: rows sharing none, three and all but one of
//                their experts with the row before;
//   one class    8 tokens whose selections are all the same experts, and calls of 1 and 8 tokens
//                whose experts' gate/up records all sit in one K class, for each of the four;
//   determinism  the selected call twice, with the records in other slots, and replayed twice
//                from a CUDA graph. Every call runs on one workspace in sequence, so each also
//                proves the call before it left the workspace as it found it;
//   trace        the traced launch (ignis_moe_experts_decode_trace) adds the untraced launch's bits
//                and stamps every work unit once (the register kernel's units: 48 per distinct
//                expert on Qwen4-35B-A3B, 60 on Flash-Next);
//   alignment    an x off 16-byte alignment is taken, with the register kernel's bits;
//   verify       Qwen4-35B-A3B (GitHub #986): ignis_moe_experts_verify's one launch at 1 to 64 rows, three
//                routings each: the register kernel's bits, launched 8 rows at a time.
//
// Compiled at Flash-Next's and at Qwen4-35B-A3B's sizes (moe_geometry.h). ADR 0006 /
// docs/agents/testing.md: no SKIP_RETURN_CODE; a missing GPU fails.

#include "ignis_moe.h"
#include "moe_experts_common.h"
#include "moe_fixture.h"

#include "../src/moe_trace.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <set>
#include <string>
#include <vector>

using namespace moe_test;

namespace {

constexpr uint32_t kPrefillTokens = 64;

struct Workspace {
  DeviceBytes base{ignis_moe_workspace_bytes(&kGeometry, IGNIS_MOE_DECODE_MAX_TOKENS, kPrefillTokens)};
  DeviceBytes acc{static_cast<std::size_t>(kPrefillTokens) * kH * 8};
  ignis_moe_workspace ws{base.p, IGNIS_MOE_DECODE_MAX_TOKENS, kPrefillTokens, IGNIS_MOE_DECODE_SELECTED, kGeometry};
  Workspace() {
    MOE_RC(ignis_moe_workspace_init(&ws, acc.as<int64_t>(), nullptr));
    MOE_CUDA(cudaDeviceSynchronize());
  }
};

struct Call {
  std::vector<uint16_t> x;
  std::vector<int32_t> ids;
  std::vector<float> weights;
  DeviceBytes dx, dids, dw;
  Call(int tokens, uint32_t stream, int shared, const std::vector<int32_t> &forced = {})
      : x(make_tokens(tokens, stream, 2.0f)), dx(x.size() * 2), dids(static_cast<std::size_t>(tokens) * kTop * 4),
        dw(static_cast<std::size_t>(tokens) * kTop * 4) {
    make_routing(tokens, stream + 1, shared, ids, weights);
    for (std::size_t i = 0; i < forced.size() && i < ids.size(); ++i) ids[i] = forced[i];
    upload(dx, x);
    upload(dids, ids);
    upload(dw, weights);
  }
};

std::vector<int64_t> run(Workspace &w, const ExpertSet &set, const Call &c, int tokens, uint32_t route) {
  MOE_CUDA(cudaMemset(w.acc.p, 0, static_cast<std::size_t>(tokens) * kH * 8));
  ignis_moe_workspace ws = w.ws;
  ws.decode_route = route;
  MOE_RC(ignis_moe_experts_decode(c.dx.p, tokens, c.dids.as<int32_t>(), c.dw.as<float>(), set.d_slots.as<ignis_moe_slot>(), &ws,
                                  w.acc.as<int64_t>(), nullptr));
  MOE_CUDA(cudaDeviceSynchronize());
  return download<int64_t>(w.acc.p, static_cast<std::size_t>(tokens) * kH);
}

void same_bits(Workspace &w, const ExpertSet &set, const Call &c, int tokens, const std::string &what) {
  const std::vector<int64_t> selected = run(w, set, c, tokens, IGNIS_MOE_DECODE_SELECTED);
  const std::vector<int64_t> registers = run(w, set, c, tokens, IGNIS_MOE_DECODE_REGISTERS);
  std::size_t differ = 0;
  for (std::size_t i = 0; i < selected.size(); ++i) differ += selected[i] != registers[i];
  check(differ == 0, what + ": selected against registers, " + std::to_string(differ) + " of " + std::to_string(selected.size()) +
                         " accumulator entries differ");
  bool any = false;
  for (int64_t v : selected) any = any || v != 0;
  check(any, what + ": the selected call wrote its outputs");
}

void per_call_arm(Workspace &w, const ExpertSet &set) {
  for (int tokens = 1; tokens <= IGNIS_MOE_DECODE_MAX_TOKENS; ++tokens) {
    for (int shared : {0, 3, kTop - 1}) {
      const Call c(tokens, 1200 + 40 * tokens + shared, shared);
      same_bits(w, set, c, tokens, std::to_string(tokens) + " token(s), rows sharing " + std::to_string(shared) + " experts");
    }
  }
  std::printf("  per call, 1 to %d tokens, three routings each: the register kernel's bits\n", IGNIS_MOE_DECODE_MAX_TOKENS);
}

// The first experts whose gate/up record is of class k2, as many as a selection takes.
std::vector<int32_t> experts_of_class(uint32_t k2) {
  std::vector<int32_t> picks;
  for (int e = 0; e < kE && picks.size() < static_cast<std::size_t>(kTop); ++e) {
    if (kRecordK2[ExpertSet::gu_record(e)] == k2) picks.push_back(e);
  }
  return picks;
}

void one_expert_arm(Workspace &w, const ExpertSet &set) {
  const Call all(IGNIS_MOE_DECODE_MAX_TOKENS, 1500, kTop);
  same_bits(w, set, all, IGNIS_MOE_DECODE_MAX_TOKENS, "8 tokens selecting the same experts");
  int classes = 0;
  for (uint32_t k2 : {4u, 5u, 6u, 8u}) {
    const std::vector<int32_t> picks = experts_of_class(k2);
    if (picks.size() < static_cast<std::size_t>(kTop)) continue;
    ++classes;
    for (int tokens : {1, IGNIS_MOE_DECODE_MAX_TOKENS}) {
      std::vector<int32_t> forced;
      for (int t = 0; t < tokens; ++t) forced.insert(forced.end(), picks.begin(), picks.end());
      const Call c(tokens, 1600 + k2 + tokens, 0, forced);
      same_bits(w, set, c, tokens, std::to_string(tokens) + " token(s), gate/up of k2 " + std::to_string(k2));
    }
  }
  check(classes == 4, "every K class of gate/up has a whole selection in the fixture (" + std::to_string(classes) + " of 4)");
  std::printf("  one expert set: 8 tokens on the same experts, and each gate/up K class alone: the register kernel's bits\n");
}

void determinism_arm(Workspace &w, ExpertSet &set) {
  for (int tokens : {1, 3, 8}) {
    const Call c(tokens, 1700 + tokens, 2);
    const std::vector<int64_t> first = run(w, set, c, tokens, IGNIS_MOE_DECODE_SELECTED);
    check(run(w, set, c, tokens, IGNIS_MOE_DECODE_SELECTED) == first, "selected: a second run agrees bit for bit");
    std::vector<int> order(2 * kRecords);
    std::iota(order.rbegin(), order.rend(), 0);
    set.place(order);
    check(run(w, set, c, tokens, IGNIS_MOE_DECODE_SELECTED) == first, "selected: records in other slots agree bit for bit");
    std::vector<int> identity(2 * kRecords);
    std::iota(identity.begin(), identity.end(), 0);
    set.place(identity);
    cudaStream_t stream;
    MOE_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    MOE_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    MOE_CUDA(cudaMemsetAsync(w.acc.p, 0, static_cast<std::size_t>(tokens) * kH * 8, stream));
    MOE_RC(ignis_moe_experts_decode(c.dx.p, tokens, c.dids.as<int32_t>(), c.dw.as<float>(), set.d_slots.as<ignis_moe_slot>(),
                                    &w.ws, w.acc.as<int64_t>(), stream));
    MOE_CUDA(cudaStreamEndCapture(stream, &graph));
    MOE_CUDA(cudaGraphInstantiate(&exec, graph, 0));
    for (int replay = 0; replay < 2; ++replay) {
      MOE_CUDA(cudaGraphLaunch(exec, stream));
      MOE_CUDA(cudaStreamSynchronize(stream));
      check(download<int64_t>(w.acc.p, static_cast<std::size_t>(tokens) * kH) == first,
            "selected: graph replay " + std::to_string(replay + 1) + " agrees bit for bit");
    }
    MOE_CUDA(cudaGraphExecDestroy(exec));
    MOE_CUDA(cudaGraphDestroy(graph));
    MOE_CUDA(cudaStreamDestroy(stream));
  }
  std::printf("  determinism (1, 3 and 8 tokens): rerun, other slots and two graph replays bit for bit\n");
}

#ifdef IGNIS_TEST_QWEN4_35B_A3B
constexpr std::size_t kUnitsPerExpert = 48;
#else
constexpr std::size_t kUnitsPerExpert = 60;
#endif

void trace_and_alignment_arm(Workspace &w, const ExpertSet &set) {
  DeviceBytes trace(IGNIS_MOE_TRACE_BYTES);
  for (int tokens : {1, 3, 8}) {
    const Call t(tokens, 1780 + tokens, 2);
    const std::set<int32_t> distinct(t.ids.begin(), t.ids.end());
    const std::vector<int64_t> plain = run(w, set, t, tokens, IGNIS_MOE_DECODE_SELECTED);
    MOE_CUDA(cudaMemset(w.acc.p, 0, static_cast<std::size_t>(tokens) * kH * 8));
    MOE_CUDA(cudaMemset(trace.p, 0, trace.bytes));
    MOE_RC(ignis_moe_experts_decode_trace(t.dx.p, tokens, t.dids.as<int32_t>(), t.dw.as<float>(),
                                          set.d_slots.as<ignis_moe_slot>(), &w.ws, w.acc.as<int64_t>(),
                                          trace.as<unsigned long long>(), nullptr));
    MOE_CUDA(cudaDeviceSynchronize());
    const std::string what = "selected, traced, " + std::to_string(tokens) + " token(s)";
    check(download<int64_t>(w.acc.p, static_cast<std::size_t>(tokens) * kH) == plain,
          what + ": the traced launch adds the untraced launch's bits");
    const std::vector<unsigned long long> r = download<unsigned long long>(trace.p, trace.bytes / 8);
    std::size_t units = 0;
    for (int u = 0; u < IGNIS_MOE_TRACE_UNITS; ++u) units += r[static_cast<std::size_t>(u) * IGNIS_MOE_TRACE_WORDS + 2] != 0;
    check(units == distinct.size() * kUnitsPerExpert,
          what + ": " + std::to_string(units) + " unit records, " + std::to_string(distinct.size() * kUnitsPerExpert) + " work units");
  }
  const Call c(2, 1800, 1);
  // Token 0 from its second element: x off 16-byte alignment, against the register kernel on the same pointer.
  const char *shifted = static_cast<const char *>(c.dx.p) + 2;
  std::vector<int64_t> out[2];
  for (int i = 0; i < 2; ++i) {
    ignis_moe_workspace ws = w.ws;
    ws.decode_route = i == 0 ? IGNIS_MOE_DECODE_SELECTED : IGNIS_MOE_DECODE_REGISTERS;
    MOE_CUDA(cudaMemset(w.acc.p, 0, kH * 8));
    check(ignis_moe_experts_decode(shifted, 1, c.dids.as<int32_t>(), c.dw.as<float>(), set.d_slots.as<ignis_moe_slot>(), &ws,
                                   w.acc.as<int64_t>(), nullptr) == 0,
          i == 0 ? "selected: an x off 16-byte alignment is taken" : "registers: an x off 16-byte alignment is taken");
    MOE_CUDA(cudaDeviceSynchronize());
    out[i] = download<int64_t>(w.acc.p, kH);
  }
  check(out[0] == out[1], "selected: an x off 16 bytes gives the register kernel's bits");
  MOE_CUDA(cudaMemset(w.acc.p, 0, kH * 8));
  std::printf("  trace: the traced launch adds the untraced bits and stamps every unit once; an x off 16 bytes taken with the "
              "register kernel's bits\n");
}

#ifdef IGNIS_TEST_QWEN4_35B_A3B
void verify_arm(Workspace &w, const ExpertSet &set) {
  for (int rows : {1, 8, 9, 16, 31, 32, 64}) {
    for (int shared : {0, 3, kTop}) {
      const Call c(rows, 1900 + 40 * rows + shared, shared);
      const std::size_t bytes = static_cast<std::size_t>(rows) * kH * 8;
      MOE_CUDA(cudaMemset(w.acc.p, 0, bytes));
      MOE_RC(ignis_moe_experts_verify(c.dx.p, rows, c.dids.as<int32_t>(), c.dw.as<float>(), set.d_slots.as<ignis_moe_slot>(),
                                      &w.ws, w.acc.as<int64_t>(), nullptr));
      MOE_CUDA(cudaDeviceSynchronize());
      const std::vector<int64_t> one = download<int64_t>(w.acc.p, bytes / 8);
      ignis_moe_workspace ws = w.ws;
      ws.decode_route = IGNIS_MOE_DECODE_REGISTERS;
      MOE_CUDA(cudaMemset(w.acc.p, 0, bytes));
      for (int t = 0; t < rows; t += IGNIS_MOE_DECODE_MAX_TOKENS) {
        const auto *x = static_cast<const __nv_bfloat16 *>(c.dx.p) + static_cast<std::size_t>(t) * kH;
        MOE_RC(ignis_moe_experts_decode(x, std::min(rows - t, IGNIS_MOE_DECODE_MAX_TOKENS), c.dids.as<int32_t>() + t * kTop,
                                        c.dw.as<float>() + t * kTop, set.d_slots.as<ignis_moe_slot>(), &ws,
                                        w.acc.as<int64_t>() + static_cast<std::size_t>(t) * kH, nullptr));
      }
      MOE_CUDA(cudaDeviceSynchronize());
      check(download<int64_t>(w.acc.p, bytes / 8) == one, std::to_string(rows) + " rows sharing " + std::to_string(shared) +
                                                              " experts: one launch has the bits of launches of 8");
      check(std::any_of(one.begin(), one.end(), [](int64_t v) { return v != 0; }), "the one launch wrote its outputs");
    }
  }
  std::printf("  verify: 1 to 64 rows in one launch, three routings each, the register kernel's bits\n");
}
#endif

}  // namespace

int main() {
  int devices = 0;
  MOE_CUDA(cudaGetDeviceCount(&devices));
  std::printf("selected route against the register kernel, %s's sizes\n", kGeometry.hidden == 2048 ? "Qwen4-35B-A3B" : "Flash-Next");
  ExpertSet set;
  std::vector<int> identity(2 * kRecords);
  std::iota(identity.begin(), identity.end(), 0);
  set.place(identity);
  Workspace w;
  per_call_arm(w, set);
  one_expert_arm(w, set);
  determinism_arm(w, set);
  trace_and_alignment_arm(w, set);
#ifdef IGNIS_TEST_QWEN4_35B_A3B
  verify_arm(w, set);
#endif
  if (g_failed != 0) {
    std::fprintf(stderr, "test_moe_decode_selected: %d failure(s)\n", g_failed);
    return 1;
  }
  std::printf("test_moe_decode_selected: OK\n");
  return 0;
}
