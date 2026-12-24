// GitHub #1015: how the trap tests (test_moe_slot_trap, test_moe_nvfp4_decode's trap modes) read what
// their launch ended with (moe_trap_verdict.h) -- OURS. A trap passes, a display watchdog's reset is told
// apart and tried once more, and every other ending fails, a launch that completes first of all: no
// retry may stand between it and the failure.
//
// Pure host logic, linked against nothing, so it runs while another process holds the card, and on a
// host with none.

#include "moe_trap_verdict.h"

#include <cstdio>
#include <string>

using namespace moe_test;

namespace {

int failures = 0;

void expect(bool ok, const char *label) {
  if (!ok) {
    std::fprintf(stderr, "  FAIL: %s\n", label);
    ++failures;
  }
}

constexpr int kSuccess = 0, kIllegalAddress = 700;
const std::string kTrapText = "unspecified launch failure", kResetText = "the launch timed out and was terminated";

LaunchEnd ended(int error, const std::string &text, int op_rc = 0, const std::string &op_error = "") {
  return {op_rc, op_error, error, text, /*run_time_limit=*/true};
}

}  // namespace

int main() {
  // The trap, reported by the synchronize or by the op's own launch check (GitHub #424).
  expect(read_launch(ended(kErrorLaunchFailure, kTrapText)) == TrapOutcome::Trapped, "719 at the synchronize is the trap");
  expect(read_launch(ended(kErrorLaunchFailure, kTrapText, -1, "op: launch failed: " + kTrapText)) == TrapOutcome::Trapped,
         "719 at the op's launch check is the trap");

  // A launch that completes is a missing trap, on a card with a run time limit and on one without.
  LaunchEnd completed = ended(kSuccess, "no error");
  expect(read_launch(completed) == TrapOutcome::NoTrap, "a launch that completes is a missing trap");
  completed.run_time_limit = false;
  expect(read_launch(completed) == TrapOutcome::NoTrap, "a launch that completes is a missing trap without a run time limit");

  // So are another error and an op that refused before it launched.
  expect(read_launch(ended(kIllegalAddress, "invalid address")) == TrapOutcome::NoTrap, "an illegal address is not the trap");
  expect(read_launch(ended(kSuccess, "no error", -1, "op: NULL pointer")) == TrapOutcome::NoTrap, "a refused call is not the trap");
  expect(read_launch(ended(kErrorLaunchFailure, kTrapText, -1, "op: NULL pointer")) == TrapOutcome::NoTrap,
         "a refusal is not the trap whatever the context holds");

  // 702 is the watchdog's reset only where the card has a run time limit.
  LaunchEnd reset = ended(kErrorLaunchTimeout, kResetText);
  expect(read_launch(reset) == TrapOutcome::WatchdogReset, "702 on a card with a run time limit is a watchdog reset");
  reset.run_time_limit = false;
  expect(read_launch(reset) == TrapOutcome::NoTrap, "702 on a card without a run time limit is a missing trap");
  expect(read_launch(ended(kErrorLaunchTimeout, kResetText, -1, "op: launch failed: " + kResetText)) == TrapOutcome::WatchdogReset,
         "702 at the op's launch check is a watchdog reset");

  // Only a reset is tried again, and once.
  expect(next_step(TrapOutcome::Trapped, false) == TrapStep::Pass, "a trap passes");
  expect(next_step(TrapOutcome::NoTrap, false) == TrapStep::Fail, "a missing trap fails at once, with no retry");
  expect(next_step(TrapOutcome::WatchdogReset, false) == TrapStep::Retry, "a first watchdog reset is tried again");
  expect(next_step(TrapOutcome::Trapped, true) == TrapStep::Pass, "a trap after a reset passes");
  expect(next_step(TrapOutcome::NoTrap, true) == TrapStep::Fail, "a missing trap after a reset fails");
  expect(next_step(TrapOutcome::WatchdogReset, true) == TrapStep::Fail, "a second watchdog reset fails");

  if (failures != 0) {
    std::fprintf(stderr, "test_moe_trap_verdict: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("test_moe_trap_verdict: OK\n");
  return 0;
}
