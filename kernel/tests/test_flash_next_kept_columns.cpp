// GitHub #1006 (spec #997): the Flash-Next program's record of where a draw's scores are kept --
// OURS (kernel/src/flash_next/kept_scores.h). A record of a column and the stamp of the write that
// left the scores there is current exactly while no later write has reached that column: a plain
// round writes its lanes' columns, a held prefill its slot's, a verify round every column, past the
// 27B's eight.
//
// Pure host arithmetic, built without any CUDA library (kernel/tests/CMakeLists.txt links nothing),
// so this test can create no CUDA context: it runs on a card another process holds.

#include "flash_next/kept_scores.h"

#include <cstdint>
#include <cstdio>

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
  using ignis::flash_next::KeptColumns;

  // ---- nothing is current before a write --------------------------------------
  KeptColumns kept;
  kept.resize(12);
  expect(kept.columns() == 12, "the buffer's columns");
  expect(!kept.current(0, 0), "an unwritten column holds no draw's scores");

  // ---- a plain round of three lanes ------------------------------------------
  const uint64_t round = kept.write(0, 3);
  expect(round != 0, "a write's stamp is never 0");
  expect(kept.current(0, round) && kept.current(2, round), "each lane's column is the round's");
  expect(!kept.current(3, round), "a column past the round's lanes is not");

  // ---- a held prefill's draw, in its slot's column ----------------------------
  const uint64_t prefill = kept.write(5, 1);
  expect(prefill != round, "every write a stamp of its own");
  expect(kept.current(5, prefill), "the slot's column is the prefill's");
  expect(kept.current(1, round), "and the round's lanes are still the round's");

  // ---- a narrower round writes over its own columns alone ---------------------
  const uint64_t narrower = kept.write(0, 1);
  expect(!kept.current(0, round), "lane 0's column was written over");
  expect(kept.current(0, narrower), "it is the narrower round's now");
  expect(kept.current(1, round), "lane 1's column holds the first round's draw still");
  expect(kept.current(5, prefill), "and so does the slot's");

  // ---- a stamp is the write's, never a column's ------------------------------
  expect(!kept.current(1, narrower), "a later stamp does not name a column it never reached");
  expect(!kept.current(5, round), "nor an earlier one a column written since");

  // ---- a verify round writes every column, past the 27B's eight ---------------
  const uint64_t verify = kept.write_all();
  expect(!kept.current(1, round) && !kept.current(5, prefill) && !kept.current(0, narrower),
         "every record before the verify round is written over");
  expect(kept.current(11, verify), "its last row's column is the verify round's");

  // ---- outside the buffer ------------------------------------------------------
  expect(!kept.current(12, verify) && !kept.current(-1, verify), "a column outside the buffer is never current");
  const uint64_t clipped = kept.write(10, 8);
  expect(kept.current(10, clipped) && kept.current(11, clipped), "a range past the buffer ends at its last column");
  expect(kept.current(9, verify), "and starts where it says");

  // ---- GitHub #994: a verify round's kept rows past its commit ------------------
  using ignis::flash_next::surviving_columns;
  using Columns = std::vector<int32_t>;
  // A DFlash2 load's commit reaches no column: every kept row stays where the pass left it.
  expect(surviving_columns({0, -1, 7}, 0, 12) == Columns{0, -1, 7}, "a commit that writes none moves none");
  // An MTP load of two lanes at window 2 writes columns 0 and 1 again: lane 0's row at column 1 moves
  // to column 2, the first past them, and lane 1's at 4 stays.
  expect(surviving_columns({1, 4}, 2, 6) == Columns{2, 4}, "a row the commit reaches moves past it");
  // Two rows to move, past a third that stays: neither lands on it, nor on each other.
  expect(surviving_columns({0, 1, 4, 9}, 4, 12) == Columns{5, 6, 4, 9}, "moved rows skip the columns kept rows hold");
  expect(surviving_columns({-1, 1, -1}, 3, 9) == Columns{-1, 3, -1}, "a lane that keeps none keeps none");
  // No room past the commit's columns: the row is not kept, never written over.
  expect(surviving_columns({0, 2}, 2, 3) == Columns{-1, 2}, "a row with nowhere to go is kept nowhere");

  if (failures != 0) {
    std::fprintf(stderr, "flash next kept columns test: %d check(s) failed\n", failures);
    return 1;
  }
  std::printf("flash next kept columns test: ok\n");
  return 0;
}
