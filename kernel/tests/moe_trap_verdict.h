// What a launch that must trap ended with, and what a trap test does about it -- OURS (GitHub #1015). No
// CUDA in here: test_moe_trap_verdict holds the rule on a host with no card; moe_trap_case.h applies it.
//
// A display watchdog (Windows' TDR; on Linux, a card that drives a display) can reset the card under a
// launch, which then ends with cudaErrorLaunchTimeout. It does not end every long launch: on the RTX 5090
// a kernel that spun without a fault ran 9.6 minutes and was not reset, while launches meant to trap were
// reset after 6 to 8 s. The error says nothing of whether the kernel trapped, so it is neither the trap
// nor a missing one: the case is tried once more in a process of its own, and must trap there. Every
// other ending but the trap fails at once, a launch that completes included.
#ifndef IGNIS_MOE_TRAP_VERDICT_H
#define IGNIS_MOE_TRAP_VERDICT_H

#include <string>

namespace moe_test {

// cudaErrorLaunchFailure and cudaErrorLaunchTimeout; moe_trap_case.h asserts they are.
constexpr int kErrorLaunchFailure = 719;
constexpr int kErrorLaunchTimeout = 702;

struct LaunchEnd {
  int op_rc;                // the op's return: 0, or -1 with `op_error`
  std::string op_error;
  int error;                // what the synchronize after it returned
  std::string error_text;   // cudaGetErrorString(error)
  bool run_time_limit;      // cudaDevAttrKernelExecTimeout: the card has a display watchdog
};

enum class TrapOutcome { Trapped, WatchdogReset, NoTrap };

// The op's own launch check found the launch's error before the synchronize did.
inline bool seen_at_launch(const LaunchEnd &end) {
  return end.op_rc != 0 && end.op_error.find("launch failed: " + end.error_text) != std::string::npos;
}

inline TrapOutcome read_launch(const LaunchEnd &end) {
  if (end.op_rc != 0 && !seen_at_launch(end)) return TrapOutcome::NoTrap;  // refused before any launch
  if (end.error == kErrorLaunchFailure) return TrapOutcome::Trapped;
  if (end.error == kErrorLaunchTimeout && end.run_time_limit) return TrapOutcome::WatchdogReset;
  return TrapOutcome::NoTrap;
}

enum class TrapStep { Pass, Retry, Fail };

inline TrapStep next_step(TrapOutcome outcome, bool retried) {
  if (outcome == TrapOutcome::Trapped) return TrapStep::Pass;
  if (outcome == TrapOutcome::WatchdogReset && !retried) return TrapStep::Retry;
  return TrapStep::Fail;
}

}  // namespace moe_test

#endif  // IGNIS_MOE_TRAP_VERDICT_H
