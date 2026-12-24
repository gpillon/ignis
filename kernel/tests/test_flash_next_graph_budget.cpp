// GitHub #1024: the budget of a prompt chunk's graph execs -- OURS
// (kernel/src/flash_next/graph_budget.h). What an exec takes of the VRAM plan's line is a function
// of its node count alone, so the same load makes the same choices at every start: nothing another
// process takes or gives back of the card moves it. Held on the node counts and the memory five
// starts of Qwen4-35B-A3B's trellis file read on the RTX 5090.
//
// Pure host arithmetic, built without any CUDA library (kernel/tests/CMakeLists.txt links nothing),
// so this test can create no CUDA context: it runs on a card another process holds.

#include "flash_next/graph_budget.h"

#include <cstdint>
#include <cstdio>
#include <initializer_list>

namespace {

int failures = 0;

void expect(bool ok, const char *label) {
  if (!ok) {
    std::fprintf(stderr, "  FAIL: %s\n", label);
    ++failures;
  }
}

}  // namespace

int main() {
  using ignis::flash_next::GraphBudget;
  constexpr uint64_t kMiB = 1ull << 20;
  // The plan's line of two execs at 12 MiB each, and an exec's default bytes, a node's and the
  // margin (crates/core/src/vram.rs).
  constexpr GraphBudget budget{24 * kMiB, 2000, 2 * kMiB};
  // A 2,048-token chunk's nodes: a prompt's first chunk (dense attention), and a later one.
  constexpr std::size_t kFirst = 1217;
  constexpr std::size_t kLater = 1247;
  constexpr uint64_t kRoom = 5000 * kMiB;

  // ---- an exec's bytes ----------------------------------------------------------
  expect(budget.exec_bytes(kFirst) == 6 * kMiB, "2.3 MiB of nodes and the margin, in whole 2 MiB pages");
  expect((GraphBudget{24 * kMiB, 2000, 0}).exec_bytes(kFirst) == 4 * kMiB, "no margin, its nodes alone");
  expect((GraphBudget{24 * kMiB, 2000, 3 * kMiB}).exec_bytes(kFirst) == 6 * kMiB, "a margin fills its last page");
  expect(budget.exec_bytes(0) == 0, "no nodes, no bytes");
  // No less than the server's process took for them, by its own usage, the first exec and the pair:
  // the trellis file at 2,048, 4,096, 8,192, 12,288 and 16,384 tokens, the NVFP4 file at 2,048 and 16,384.
  const struct {
    std::size_t first, later;
    uint64_t alone, both;
  } readings[] = {{1217, 1247, 4, 10}, {1777, 1767, 4, 10}, {2847, 2897, 8, 14}, {4007, 3997, 10, 20},
                  {5107, 0, 12, 12},   {1477, 1507, 4, 10}, {5367, 0, 14, 14}};
  for (const auto &r : readings) {
    expect(budget.exec_bytes(r.first) >= r.alone * kMiB, "an exec is planned at what it took, or more");
    if (r.later == 0) continue;  // read alone: the line holds no two of them (below)
    expect(budget.exec_bytes(r.first) + budget.exec_bytes(r.later) >= r.both * kMiB, "and so is the pair");
    expect(budget.fits(budget.exec_bytes(r.first), r.later, budget.exec_bytes(r.first), kRoom), "the pair is within the line");
  }

  // ---- the pair a multi-chunk prompt keeps ----------------------------------------
  const uint64_t first = budget.exec_bytes(kFirst);
  expect(budget.fits(first, kLater, first, kRoom), "the next chunk's exec is readied beside the first chunk's");
  // What the starts saw the rest of the machine take between two readings: 13.6 and 56.3 MiB. The same
  // answer while the card holds the exec.
  for (const uint64_t others : {14 * kMiB, 57 * kMiB}) {
    expect(budget.fits(first, kLater, first, kRoom - others), "memory the rest of the machine takes moves nothing");
  }

  // ---- the line -------------------------------------------------------------------
  expect(budget.fits(18 * kMiB, kLater, 18 * kMiB, kRoom), "an exec that ends at the line fits");
  expect(!budget.fits(20 * kMiB, kLater, 20 * kMiB, kRoom), "one a page past it does not");
  // The two 16,384-token execs, 12 and 14 MiB: past the line however much room the card has.
  expect(!budget.fits(budget.exec_bytes(5107), 5337, budget.exec_bytes(5107), kRoom),
         "two 16,384-token execs are not kept at once");
  expect(budget.fits(0, 7100, 0, kRoom), "an exec alone is never held to the line");
  expect((GraphBudget{0, 2000, 2 * kMiB}).fits(100 * kMiB, kLater, 100 * kMiB, kRoom), "a line of 0 is none");

  // ---- a card with no room -------------------------------------------------------
  expect(!budget.fits(first, kLater, first, 5 * kMiB), "beside another, never on a card that does not hold it");
  expect(budget.fits(first, kLater, first, 6 * kMiB), "a card that holds it exactly does");
  expect(budget.fits(first, kLater, 12 * kMiB, 0), "nor is it asked of the card where the driver holds it already");
  expect(!budget.fits(first, kLater, 10 * kMiB, 1 * kMiB), "what passes it is");

  if (failures != 0) {
    std::fprintf(stderr, "flash next graph budget test: %d check(s) failed\n", failures);
    return 1;
  }
  std::printf("flash next graph budget test: ok\n");
  return 0;
}
