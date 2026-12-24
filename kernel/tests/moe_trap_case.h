// The end of a test case whose launch must trap, shared by test_moe_slot_trap and the trap modes of
// test_moe_nvfp4_decode -- OURS (GitHub #1015). The rule is moe_trap_verdict.h's; this is its CUDA and
// process side: what the launch ended with, the one retry in a process of its own, and the exit code.
#ifndef IGNIS_MOE_TRAP_CASE_H
#define IGNIS_MOE_TRAP_CASE_H

#include "ignis_moe.h"
#include "moe_fixture.h"
#include "moe_trap_verdict.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#ifdef _WIN32
#include <process.h>
#else
#include <spawn.h>
#include <sys/wait.h>
extern char **environ;
#endif

namespace moe_test {

static_assert(kErrorLaunchFailure == cudaErrorLaunchFailure && kErrorLaunchTimeout == cudaErrorLaunchTimeout,
              "moe_trap_verdict.h's error codes are CUDA's");

// One trap case of `test`, whose command line is `<self> <mode>`, and `<self> <mode> retry` the second time.
struct TrapCase {
  const char *test;
  const char *self;
  const char *mode;     // as CTest passes it, the route's suffix included
  bool retried;
  bool run_time_limit;  // the card has a display watchdog
};

// Read before the launch: a trap leaves no context to ask.
inline TrapCase trap_case(const char *test, int argc, char **argv, const char *default_mode) {
  int run_time_limit = 0;
  MOE_CUDA(cudaDeviceGetAttribute(&run_time_limit, cudaDevAttrKernelExecTimeout, 0));
  return {test, argv[0], argc > 1 ? argv[1] : default_mode, argc > 2 && std::strcmp(argv[2], "retry") == 0, run_time_limit != 0};
}

// Runs the case again in a process of its own, marked as the retry; its exit code, or -1 if it did not run.
inline int run_again(const TrapCase &c) {
#ifdef _WIN32
  return static_cast<int>(_spawnlp(_P_WAIT, c.self, c.test, c.mode, "retry", nullptr));
#else
  char *const args[] = {const_cast<char *>(c.test), const_cast<char *>(c.mode), const_cast<char *>("retry"), nullptr};
  pid_t pid = 0;
  int status = 0;
  if (posix_spawnp(&pid, c.self, nullptr, nullptr, args, environ) != 0 || waitpid(pid, &status, 0) != pid) return -1;
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

// Waits for the launch made at `launched`, whose op returned `rc`, and ends the process with the verdict.
//
// The trap is asynchronous, and the first call into the driver after the trapping kernel has
// run reports it. That is usually the synchronize below. On a loaded host the op's own launch
// check can come first (prefill: after its grouping kernels; decode: right after its launch),
// and the op then returns -1 naming the launch failure (GitHub #424). Either way the context
// holds cudaErrorLaunchFailure. A rejection before any launch leaves it at cudaSuccess, and an
// out-of-bounds access at cudaErrorIllegalAddress.
[[noreturn]] inline void end_trap_case(const TrapCase &c, std::chrono::steady_clock::time_point launched, int32_t rc) {
  const cudaError_t err = cudaDeviceSynchronize();
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - launched).count();
  // stderr, which is unbuffered: std::_Exit flushes nothing, and under CTest stdout is a pipe.
  const std::string op_error = rc != 0 ? ignis_moe_last_error() : "";
  std::fprintf(stderr, "trap (%s): launch rc %d%s%s, synchronize: %s (%d), %.1f ms after the launch\n", c.mode, rc,
               op_error.empty() ? "" : ": ", op_error.c_str(), cudaGetErrorString(err), static_cast<int>(err), ms);
  const LaunchEnd end{rc, op_error, static_cast<int>(err), cudaGetErrorString(err), c.run_time_limit};
  const TrapOutcome outcome = read_launch(end);
  if (outcome == TrapOutcome::WatchdogReset) {
    std::fprintf(stderr, "%s (%s): the display watchdog reset the card before a trap was reported%s\n", c.test, c.mode,
                 c.retried ? ", again: this is not a launch that completed, and not a trap seen; run it again later"
                           : "; running the mode once more, which must trap");
  }
  const TrapStep step = next_step(outcome, c.retried);
  if (step == TrapStep::Retry) {
    const int again = run_again(c);
    if (again != 0) std::fprintf(stderr, "%s (%s): the second run failed (exit %d)\n", c.test, c.mode, again);
    std::_Exit(again == 0 ? 0 : 1);
  }
  if (step == TrapStep::Fail) {
    std::fprintf(stderr, "%s (%s): expected the launch to trap (cudaErrorLaunchFailure)\n", c.test, c.mode);
    std::_Exit(1);
  }
  std::printf("%s (%s): OK, trap seen by %s\n", c.test, c.mode, seen_at_launch(end) ? "the op's launch check" : "the synchronize");
  // The context is gone after the trap; leave without touching it again.
  std::fflush(stdout);
  std::_Exit(0);
}

}  // namespace moe_test

#endif  // IGNIS_MOE_TRAP_CASE_H
