// ignis kernel leaf -- where the scores a draw came from are kept on the Flash-Next program
// (Qwen4-35B-A3B's), and whether a later call has written over them (OURS; GitHub #1006, spec #997).
//
// A repair (ignis_program_repair) draws a sequence's pending position again from the scores its
// draw was made from, restricted to a grammar's mask. On this program those scores are a column of
// the model's `sampling_decode_logits` (BF16, `vocab` values a column): the lane column a plain
// round's head wrote, or the column of the sequence's slot, which a held request's prefill copies
// its draw's row into. Every other call that writes that buffer writes over them, so the program
// stamps the columns each write reaches -- before its work is enqueued, on the host, the graph
// replayed unchanged -- and a sequence keeps the column and the stamp its draw was made under
// (`ignis_seq::kept`). A repair reads the column while its stamp is still the draw's, and is
// refused otherwise: never served from another call's scores.
//
// The writers: a plain round, its lanes' columns; a prefill that keeps its draw's scores, its
// slot's column; a verify round, every column, once before its pass (its pass writes a row a
// column for each lane's window, and an MTP load's commit drafts into the first rows again). The
// buffer has a column for each row of the widest call (`max(IGNIS_DECODE_MAX_BATCH, decode_rows)`),
// which a verify round's rows reach past the 27B's eight.
//
// GitHub #994: a verify round keeps the scores of a lane whose run the host cut (a lane held to a
// grammar) until the host has checked it: the column of its pass the cut ended at, under the pass's
// stamp. An MTP load's commit writes its first columns again, one a lane; a kept column there is
// copied, before the commit, to one the commit does not reach (`surviving_columns`), which takes a
// stamp of its own. Every other lane keeps nothing and costs nothing.
//
// Host-only, and linked against nothing: kernel/tests/test_flash_next_kept_columns.cpp holds it.

#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace ignis::flash_next {

class KeptColumns {
 public:
  // The buffer's columns, all unwritten: no record is current until a write stamps it.
  void resize(uint32_t columns) { stamps_.assign(columns, 0); }

  uint32_t columns() const { return static_cast<uint32_t>(stamps_.size()); }

  // Columns [first, first + count) are about to be written: one new stamp for the write, theirs
  // from now on, which a record of what the write leaves there keeps. A range past the buffer ends
  // at its last column.
  uint64_t write(uint32_t first, uint32_t count) {
    const uint64_t stamp = ++last_;
    const uint64_t end = std::min<uint64_t>(static_cast<uint64_t>(first) + count, stamps_.size());
    for (uint64_t c = first; c < end; ++c) stamps_[c] = stamp;
    return stamp;
  }

  // Every column: a call whose rows reach the whole buffer.
  uint64_t write_all() { return write(0, columns()); }

  // Whether `column` still holds what the write stamped `stamp` left there: no later write reached
  // it. A column outside the buffer, or the stamp 0 no write gives, is never current.
  bool current(int32_t column, uint64_t stamp) const {
    return column >= 0 && static_cast<uint32_t>(column) < columns() && stamp != 0 &&
           stamps_[static_cast<uint32_t>(column)] == stamp;
  }

 private:
  uint64_t last_ = 0;
  std::vector<uint64_t> stamps_;
};

// GitHub #994: where each kept row of a verify round stands once its commit has run. `kept[i]` is
// the column lane i's kept row is in after the pass (-1: it keeps none), `reached` how many of the
// first columns the commit writes again (an MTP load's lanes; 0 on a DFlash2 load), `columns` the
// buffer's. A row the commit does not reach stays where it is; one it reaches moves to the first
// column at or past `reached` that no other kept row stands in or moves to, in lane order. -1 for a
// lane that keeps none, or whose row finds no such column (a buffer with fewer columns past
// `reached` than kept rows, which a verify round's own rows never are: it writes `lanes * (k + 1)`).
inline std::vector<int32_t> surviving_columns(const std::vector<int32_t> &kept, uint32_t reached, uint32_t columns) {
  std::vector<int32_t> out(kept.size(), -1);
  std::vector<bool> taken(columns, false);
  for (std::size_t i = 0; i < kept.size(); ++i) {
    if (kept[i] >= static_cast<int32_t>(reached) && static_cast<uint32_t>(kept[i]) < columns) {
      out[i] = kept[i];
      taken[static_cast<uint32_t>(kept[i])] = true;
    }
  }
  uint32_t next = reached;
  for (std::size_t i = 0; i < kept.size(); ++i) {
    if (kept[i] < 0 || kept[i] >= static_cast<int32_t>(reached)) continue;
    while (next < columns && taken[next]) ++next;
    if (next == columns) continue;
    out[i] = static_cast<int32_t>(next);
    taken[next] = true;
  }
  return out;
}

}  // namespace ignis::flash_next
