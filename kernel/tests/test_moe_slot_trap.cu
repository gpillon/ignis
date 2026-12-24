// What the expert kernels refuse to read as weights or turn into a finite answer -- OURS (spec
// flash-next/02, the slot table and the routed accumulator, GitHub #300).
//
// Each mode (argv[1]) drives one route into one condition and passes only if the kernel stops
// with a trap -- cudaErrorLaunchFailure, which is what __trap() reports; an out-of-bounds access
// would be cudaErrorIllegalAddress and fails the test:
//
//   decode, prefill        a selected expert whose slot holds no record (residency did not make
//                          it resident: a programming error);
//   decode-id, prefill-id  an expert id outside [0, 512), which would index past the slot table
//                          and the grouping buffers;
//   decode-nan, prefill-nan  a token whose activations are NaN, routed to resident experts: its
//                          contributions are not finite, and the fixed-point accumulator traps
//                          rather than storing a finite wrong number (the W8A8 prefill route traps
//                          on the NaN input itself, which an int8 code could not hold).
// A "-w8a8" suffix runs a prefill mode on the W8A8 prefill route (GitHub #825), "-w8a8split" on its
// split kernels (GitHub #959, Qwen4-35B-A3B's build alone).
//
// A trap leaves the CUDA context unusable, so every mode is its own process (one CTest entry
// each). On a card with a display watchdog (every one under Windows) the driver sometimes does not
// report the trap, and the watchdog ends the halted launch instead: cudaErrorLaunchTimeout after about
// 7 s, now and then for minutes on end (GitHub #1015). The test says so and runs the mode once more, in
// a process of its own, which must trap; a second reset fails it, since another fault that halts the
// kernel, an out-of-bounds access say, could go unreported the same way. The rule is moe_trap_verdict.h's. ADR 0006 / docs/agents/testing.md: no SKIP_RETURN_CODE; a missing GPU fails.

#include "ignis_moe.h"
#include "moe_experts_common.h"
#include "moe_fixture.h"
#include "moe_trap_verdict.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <spawn.h>
#include <sys/wait.h>
extern char **environ;
#endif

using namespace moe_test;

static_assert(kErrorLaunchFailure == cudaErrorLaunchFailure && kErrorLaunchTimeout == cudaErrorLaunchTimeout,
              "moe_trap_verdict.h's error codes are CUDA's");

// Runs `mode` again in a process of its own, marked as the retry; its exit code, or -1 if it did not run.
static int run_again(const char *self, const char *mode) {
#ifdef _WIN32
  return static_cast<int>(_spawnlp(_P_WAIT, self, "test_moe_slot_trap", mode, "retry", nullptr));
#else
  char *const args[] = {const_cast<char *>("test_moe_slot_trap"), const_cast<char *>(mode), const_cast<char *>("retry"), nullptr};
  pid_t pid = 0;
  int status = 0;
  if (posix_spawnp(&pid, self, nullptr, nullptr, args, environ) != 0 || waitpid(pid, &status, 0) != pid) return -1;
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

int main(int argc, char **argv) {
  // A "-clusters" suffix runs a decode mode on the clusters route, "-registers" on the register
  // ticket kernel, "-selected" on the selected route; without one, the tickets route (its staged kernel
  // at these 2 tokens).
  std::string mode = argc > 1 ? argv[1] : "decode";
  auto strip = [&](const std::string &suffix) {
    const bool has = mode.size() > suffix.size() && mode.compare(mode.size() - suffix.size(), suffix.size(), suffix) == 0;
    if (has) mode.resize(mode.size() - suffix.size());
    return has;
  };
  const bool clusters = strip("-clusters");
  const bool registers = strip("-registers");
  const bool selected = strip("-selected");
  const bool split = strip("-w8a8split");
  const bool w8a8 = split || strip("-w8a8");
  const bool prefill = mode.rfind("prefill", 0) == 0;
  const bool bad_id = mode.find("-id") != std::string::npos;
  const bool nan = mode == "decode-nan" || mode == "prefill-nan";
  int devices = 0;
  MOE_CUDA(cudaGetDeviceCount(&devices));
  int run_time_limit = 0;
  MOE_CUDA(cudaDeviceGetAttribute(&run_time_limit, cudaDevAttrKernelExecTimeout, 0));
  MOE_CUDA(cudaFree(nullptr));  // a working context before the deliberate failure
  const int tokens = prefill ? 32 : 2;
  const uint32_t max_tokens = 64;
  std::vector<uint16_t> x(static_cast<std::size_t>(tokens) * kH, f32_to_bf16(0.5f));
  if (nan) {
    for (int k = 0; k < kH; ++k) x[k] = 0x7FC0;  // token 0: quiet NaN
  }
  std::vector<int32_t> ids(static_cast<std::size_t>(tokens) * kTop);
  for (std::size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<int32_t>(i % kTop);  // experts 0..kTop-1
  if (bad_id) ids[3] = kE + 88;
  std::vector<float> w(ids.size(), 0.1f);

  // Resident records for those experts unless the mode is the missing slot.
  std::vector<ignis_moe_slot> slots(static_cast<std::size_t>(kE) * 2, ignis_moe_slot{nullptr, 0, 0});
  std::vector<std::unique_ptr<DeviceBytes>> records;
  if (bad_id || nan) {
    for (int e = 0; e < kTop; ++e) {
      for (int p = 0; p < 2; ++p) {
        const Record r = p == 0 ? make_record(80000 + 4 * e, kH, 2 * kI, 5, 0.03f, 0.3f)
                                : make_record(81000 + 4 * e, kI, kH, 5, 0.05f, 0.1f);
        const std::vector<uint8_t> bytes = r.bytes();
        records.push_back(std::make_unique<DeviceBytes>(bytes.size()));
        upload(*records.back(), bytes);
        slots[e * 2 + p] = {records.back()->p, r.k2, 0};
      }
    }
  }
  DeviceBytes dx(x.size() * 2), dids(ids.size() * 4), dw(w.size() * 4), dslots(slots.size() * sizeof(ignis_moe_slot)),
      wsb(ignis_moe_workspace_bytes(&kGeometry, IGNIS_MOE_DECODE_MAX_TOKENS, max_tokens)), acc(static_cast<std::size_t>(max_tokens) * kH * 8);
  upload(dx, x);
  upload(dids, ids);
  upload(dw, w);
  upload(dslots, slots);
  const uint32_t route = clusters    ? IGNIS_MOE_DECODE_CLUSTERS
                         : registers ? IGNIS_MOE_DECODE_REGISTERS
                         : selected  ? IGNIS_MOE_DECODE_SELECTED
                                     : IGNIS_MOE_DECODE_TICKETS;
  const ignis_moe_workspace ws{wsb.p, IGNIS_MOE_DECODE_MAX_TOKENS, max_tokens, route, kGeometry,
                               split ? IGNIS_MOE_PREFILL_W8A8_SPLIT : w8a8 ? IGNIS_MOE_PREFILL_W8A8 : IGNIS_MOE_PREFILL_F16};
  MOE_RC(ignis_moe_workspace_init(&ws, acc.as<int64_t>(), nullptr));
  MOE_CUDA(cudaDeviceSynchronize());
  if (clusters && ignis_moe_decode_cluster_size(&kGeometry) == 0) {
    std::fprintf(stderr, "test_moe_slot_trap (%s-clusters): this device runs no decode cluster\n", mode.c_str());
    return 1;
  }

  const auto launched = std::chrono::steady_clock::now();
  const int32_t rc = prefill ? ignis_moe_experts_prefill(dx.p, tokens, dids.as<int32_t>(), dw.as<float>(),
                                                         dslots.as<ignis_moe_slot>(), &ws, acc.as<int64_t>(), nullptr)
                             : ignis_moe_experts_decode(dx.p, tokens, dids.as<int32_t>(), dw.as<float>(),
                                                        dslots.as<ignis_moe_slot>(), &ws, acc.as<int64_t>(), nullptr);
  const cudaError_t err = cudaDeviceSynchronize();
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - launched).count();
  // stderr, which is unbuffered: std::_Exit flushes nothing, and under CTest stdout is a pipe.
  const std::string op_error = rc != 0 ? ignis_moe_last_error() : "";
  std::fprintf(stderr, "trap (%s): launch rc %d%s%s, synchronize: %s (%d), %.1f ms after the launch\n", mode.c_str(), rc,
               op_error.empty() ? "" : ": ", op_error.c_str(), cudaGetErrorString(err), static_cast<int>(err), ms);
  // The trap is asynchronous, and the first call into the driver after the trapping kernel has
  // run reports it. That is usually the synchronize above. On a loaded host the op's own launch
  // check can come first (prefill: after its grouping kernels; decode: right after its launch),
  // and the op then returns -1 naming the launch failure (GitHub #424). Either way the context
  // holds cudaErrorLaunchFailure. A rejection before any launch leaves it at cudaSuccess, and an
  // out-of-bounds access at cudaErrorIllegalAddress.
  const LaunchEnd end{rc, op_error, static_cast<int>(err), cudaGetErrorString(err), run_time_limit != 0};
  const bool retried = argc > 2 && std::strcmp(argv[2], "retry") == 0;
  const TrapOutcome outcome = read_launch(end);
  if (outcome == TrapOutcome::WatchdogReset) {
    std::fprintf(stderr, "test_moe_slot_trap (%s): the display watchdog reset the card before a trap was reported%s\n",
                 mode.c_str(), retried ? ", again: this is not a launch that completed, and not a trap seen; run it again later"
                         : "; running the mode once more, which must trap");
  }
  const TrapStep step = next_step(outcome, retried);
  if (step == TrapStep::Retry) {
    const int again = run_again(argv[0], argv[1] != nullptr ? argv[1] : "decode");
    if (again != 0) std::fprintf(stderr, "test_moe_slot_trap (%s): the second run failed (exit %d)\n", mode.c_str(), again);
    std::_Exit(again == 0 ? 0 : 1);
  }
  if (step == TrapStep::Fail) {
    std::fprintf(stderr, "test_moe_slot_trap (%s): expected the launch to trap (cudaErrorLaunchFailure)\n", mode.c_str());
    std::fflush(stderr);
    std::_Exit(1);
  }
  std::printf("test_moe_slot_trap (%s): OK, trap seen by %s\n", mode.c_str(),
              seen_at_launch(end) ? "the op's launch check" : "the synchronize");
  // The context is gone after the trap; leave without touching it again.
  std::fflush(stdout);
  std::_Exit(0);
}
