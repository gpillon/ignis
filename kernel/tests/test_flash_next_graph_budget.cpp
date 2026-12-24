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
#include <utility>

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
  // The plan's line of two execs at 12 MiB each, and the defaults of a node's bytes and of the margin
  // (crates/core/src/vram.rs, whose test reads the line below as text).
  constexpr GraphBudget budget{24 * kMiB, 2400, 9 * kMiB};
  // A 2,048-token chunk's nodes: a prompt's first chunk (dense attention), and a later one.
  constexpr std::size_t kFirst = 1217;
  constexpr std::size_t kLater = 1247;
  constexpr uint64_t kRoom = 5000 * kMiB;

  // ---- the execs' bytes ---------------------------------------------------------
  expect(budget.planned_bytes(kFirst) == 12 * kMiB, "2.8 MiB of nodes and the margin, in whole 2 MiB pages");
  expect(budget.planned_bytes(kFirst + kLater) == 16 * kMiB, "two execs' nodes, and the margin once");
  expect((GraphBudget{24 * kMiB, 2400, 0}).planned_bytes(kFirst) == 4 * kMiB, "no margin, its nodes alone");
  expect(budget.planned_bytes(0) == 0, "no nodes, no bytes");
  // No less than the process's own usage grew by for them, at the most any start read: `one` exec made
  // first and `two` beside each other, or 0 where they were not read so. The trellis file's and then the
  // NVFP4 file's, chunks of 2,048 to 16,384 tokens. `kept`, whether the line holds the pair.
  const struct {
    std::size_t first, later;
    uint64_t one, two;
    bool kept;
  } readings[] = {{1217, 1247, 10, 16, true},  {1777, 1767, 4, 10, true},   {2847, 2897, 8, 20, true},
                  {4007, 3997, 10, 20, false}, {1805, 2935, 4, 12, true},   {1805, 4035, 4, 14, true},
                  {2875, 5135, 6, 20, false},  {4035, 5135, 10, 24, false}, {4035, 5375, 10, 26, false},
                  {5145, 5375, 12, 28, false}, {5107, 5337, 12, 0, false},  {1477, 1507, 8, 14, true},
                  {2041, 3171, 6, 14, true},   {2041, 4271, 6, 18, true},   {4271, 5611, 0, 28, false},
                  {3107, 3157, 0, 18, true},   {5367, 5597, 14, 0, false},  {5855, 1375, 0, 20, false},   {6091, 1611, 0, 22, false}};
  for (const auto &r : readings) {
    expect(budget.planned_bytes(r.first) >= r.one * kMiB, "an exec is planned at what it took, or more");
    expect(budget.planned_bytes(r.first + r.later) >= r.two * kMiB, "and so is the pair");
    expect(budget.planned_bytes(r.first) <= budget.line, "one alone is within the line");
    expect(budget.fits(r.first, r.later, 0, kRoom) == r.kept, "the line holds the pair, or does not");
  }

  // Pairs whose two counts were each read, or counted from the code, but whose memory together was not:
  // 4,096 tokens beside 16,384, and 8,192 beside 12,288 (trellis); 8,192-token chunks where a deeper
  // context steps their count, at about 72,000 tokens (NVFP4) and 145,000 (trellis); Flash-Next's first
  // two chunks of 8,192 tokens and of 4,096.
  const struct {
    std::size_t first, later;
    bool kept;
  } unread[] = {{1805, 5375, false}, {2935, 4035, false}, {3277, 3517, false}, {3017, 3257, true},
                {3257, 3737, false}, {3641, 3713, false}, {2373, 2409, true}};
  for (const auto &r : unread) {
    expect(budget.fits(r.first, r.later, 0, kRoom) == r.kept, "the line holds the unread pair, or does not");
  }

  // ---- the pair a multi-chunk prompt keeps ----------------------------------------
  const uint64_t first = budget.planned_bytes(kFirst);
  expect(budget.fits(kFirst, kLater, first, kRoom), "the next chunk's exec is readied beside the first chunk's");
  // What the starts saw the rest of the machine take between two readings: 13.6 and 56.3 MiB. The same
  // answer while the card holds the exec.
  for (const uint64_t others : {14 * kMiB, 57 * kMiB}) {
    expect(budget.fits(kFirst, kLater, first, kRoom - others), "memory the rest of the machine takes moves nothing");
  }
  // A long prompt's pairs, prompt after prompt, on either file at chunks of 2,048 tokens and, to 65,536
  // tokens, at a solo width of 8,192 (the NVFP4 file's graphs hold 260 nodes more): each full chunk finds its exec.
  for (const auto &[a, b] : {std::pair<std::size_t, std::size_t>{1217, 1247}, {1477, 1507}, {2847, 2897}, {2897, 3017},
                             {3107, 3157}, {3157, 3277}}) {
    const uint64_t pair = budget.planned_bytes(a + b);
    expect(budget.fits(a, b, budget.planned_bytes(a), kRoom), "a prompt's next exec beside the one running");
    expect(budget.fits(b, a, pair, 0), "the next prompt's first beside the last one's, out of the driver's");
  }

  // ---- the line -------------------------------------------------------------------
  expect(budget.fits(3276, 3277, 0, kRoom), "two execs that end at the line fit");
  expect(!budget.fits(3277, 3277, 0, kRoom), "a node past it, they do not");
  // Two 16,384-token execs: past the line however much room the card has.
  expect(!budget.fits(5107, 5337, budget.planned_bytes(5107), kRoom), "two 16,384-token execs are not kept at once");
  expect(budget.fits(0, 7100, 0, kRoom), "an exec alone is never held to the line");
  expect((GraphBudget{0, 2400, 9 * kMiB}).fits(100000, kLater, 0, kRoom), "a line of 0 is none");

  // ---- a card with no room -------------------------------------------------------
  expect(!budget.fits(kFirst, kLater, first, 3 * kMiB), "beside another, never on a card that does not hold it");
  expect(budget.fits(kFirst, kLater, first, 4 * kMiB), "a card that holds it exactly does");
  expect(budget.fits(kFirst, kLater, 16 * kMiB, 0), "nor is it asked of the card where the driver holds it already");
  expect(!budget.fits(kFirst, kLater, 14 * kMiB, 1 * kMiB), "what passes it is");

  if (failures != 0) {
    std::fprintf(stderr, "flash next graph budget test: %d check(s) failed\n", failures);
    return 1;
  }
  std::printf("flash next graph budget test: ok\n");
  return 0;
}
