// ignis kernel leaf -- a round's n-gram rows taken after its graph's launch (OURS, ADR 0043;
// GitHub #820, brought from #580's research).
//
// A round's graph -- a plain round's, a verify round's pass -- waits on the device, just before
// layer `ngram_layer`'s n-gram add, for its rows in page-locked mapped memory, so the host gathers
// them (the hot-row cache's from RAM, the rest from the file) while the embedding and the layers
// before it run. The gate copies them into the same device buffer the staged copy wrote, so the
// add reads the same bytes. The gate pays only where rows are read from disk: a load whose host
// holds the whole table in RAM (set_rows_in_ram) gathers a round's rows before the round could
// start, and there the gate's WHILE node and its mapped copy only cost, so that load captures its
// graphs without it. So does a load whose graphs cannot hold it (no mapped block, a driver with no
// conditional graph node); the rounds of either stage their rows before the launch, as an eager
// round always does.
//
// The wait is a conditional WHILE node whose body is one slice of at most kGateSliceNanos, far
// under the display driver's 2 s watchdog: a slice that ends with no rows leaves the condition set
// and the node runs it again. A disk that stalls makes the round wait for its rows on the device as
// long as the host waits for the disk, and the round goes on once they come, as a round that stages
// its rows waits for them before its launch. The host's wait has a bound (the table's
// `ngram.read_timeout`, a disk that answers none of its reads): past it the gather fails naming the
// disk, the host aborts the ticket, and the gate ends within one slice.
//
// The same block hands a round's results back (the mapped hand-backs): a plain round's graph writes
// its drawn ids there last and then its ticket as `drawn`, a verify round's pass its accept (the
// licensed tokens and the accepted counts) and then the ticket as `accepted_ticket`, its commit the
// next round's drafts and then the ticket as `drawn`. The host spins on the ticket instead of a
// pageable copy and a stream synchronize, and finds a fault, or a graph that finished without
// handing back, by a stream query every millisecond. A round whose logits are copied out waits for
// its stream as before.
//
// The handshake is one ticket a round, never reused: before the launch the host writes it as
// `expected`; the rows are the round's only once `ready` holds that ticket, which the host writes
// after them. The gate never reads rows on any other value. On the ticket with the abort bit (the
// host's gather failed after the launch) it zeroes the device rows, writes its outcome and lets the
// graph run on, and the host fails the round: its lanes past layer `ngram_layer` hold zero rows'
// work and are not usable past it, as any failed round's.

#pragma once

#include "ignis_step.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace ignis::flash_next {

// The gate's outcome for a ticket, as the device writes it.
enum : uint32_t { kGatePending = 0, kGatePassed = 1, kGateAborted = 2 };
// `ready` with this bit set aborts that ticket.
inline constexpr uint64_t kGateAbortBit = 1ull << 63;
// One slice of the gate's wait on the device: a kernel this long is far under the 2 s after which
// Windows resets a display card, and a disk that answers within it costs no second slice.
inline constexpr uint64_t kGateSliceNanos = 100'000'000;
// The rows of a round's widest call: a plain round's lanes, or a verify round's columns (verify.h's
// kMaxRows, which speculative.cu holds to it).
inline constexpr uint32_t kGateMaxRows = 32;

// The mapped block's head; the rows follow at NgramGate::kRowsOffset. Written by the host where it
// says host, by the device where it says device, each word whole.
struct NgramGateControl {
  uint64_t expected;      // host, before the launch: this round's ticket
  uint64_t slice_nanos;   // host, before the launch: one slice of the gate's wait
  uint64_t ready;         // host: the ticket once the rows are in place, or ticket | kGateAbortBit
  uint64_t gate_ticket;   // device: the ticket whose gate finished, after gate_outcome
  uint32_t gate_outcome;  // device: kGatePassed or kGateAborted
  uint32_t pad;
  uint64_t drawn;            // device: the ticket once `ids` hold a plain round's draws, or `drafts`
                             // a verify round's next drafts
  uint64_t accepted_ticket;  // device: the ticket once `accepted` and `licensed` hold a verify pass's
                             // accept
  int32_t ids[IGNIS_DECODE_MAX_BATCH];
  int32_t accepted[IGNIS_DECODE_MAX_BATCH];
  int32_t licensed[kGateMaxRows];
  int32_t drafts[kGateMaxRows];
  float chances[kGateMaxRows];  // device: GitHub #829, each of `drafts`' stated chance, beside them
};

// A load's gate: its mapped block, what the next capture arms, what the captured graphs hold.
class NgramGate {
 public:
  static constexpr std::size_t kRowsOffset = 512;

  NgramGate() = default;
  NgramGate(const NgramGate &) = delete;
  NgramGate &operator=(const NgramGate &) = delete;
  ~NgramGate();

  // The mapped block for `rows` rows of `row_bytes` each (a load's widest call), made once, on a
  // driver that builds the conditional node the wait is. 0, or -1 and *error: the graphs are then
  // captured without the gate.
  int32_t prepare(uint32_t rows, std::size_t row_bytes, std::string *error);
  // Whether the host gathers every row from RAM (its whole table): the next capture then leaves the
  // gate out and keeps the hand-backs. False until the host says so.
  void set_rows_in_ram(bool in_ram) { rows_in_ram_ = in_ram; }
  bool rows_in_ram() const { return rows_in_ram_; }
  // Around a capture: wait() adds the gate to the graph, and the publishes their hand-backs, while
  // armed.
  void arm(bool gate, bool publish);
  void disarm();
  // What the decode graphs and the verify graphs were captured with (false until a capture says
  // so).
  void set_captured(bool gate, bool publish);
  bool gated() const { return captured_; }
  bool publishes() const { return captured_publish_; }
  void set_verify_captured(bool gate, bool publish);
  bool verify_gated() const { return verify_captured_; }
  bool verify_publishes() const { return verify_publish_; }

  // Inside a capture, at the n-gram add: the gate for `rows` rows into `dst` (the device's n-gram
  // rows), a WHILE node holding one slice. Nothing unarmed. 0, or -1 and ngram_gate_error().
  int32_t wait(void *dst, int32_t rows, cudaStream_t stream);
  // Inside a plain round's capture, at its end: the drawn ids (device, `lanes`) into the block, then
  // the ticket as `drawn`. Nothing unarmed. 0, or -1 and ngram_gate_error().
  int32_t publish(const int32_t *ids, uint32_t lanes, cudaStream_t stream);
  // Inside a verify pass's capture, after its accept: the licensed tokens (device, `rows`) and the
  // accepted counts (device, `lanes`) into the block, then the ticket as `accepted_ticket`.
  int32_t publish_accept(const int32_t *licensed, uint32_t rows, const int32_t *accepted, uint32_t lanes,
                         cudaStream_t stream);
  // Inside a verify commit's capture, at its end: the next drafts (device, `count`; none without a
  // drafter) into the block, and with `chances` (device, `count`; GitHub #829) their stated chances,
  // then the ticket as `drawn`.
  int32_t publish_drafts(const int32_t *drafts, uint32_t count, const float *chances, cudaStream_t stream);

  // A round that replays a graph holding the gate or a hand-back: its ticket, written before the
  // launch (the previous round's graph is done with the block by then).
  uint64_t begin();
  // The rows' place in the block: [rows][row_bytes].
  uint8_t *rows() const;
  // The rows of `ticket` are in rows(): written after them.
  void deliver(uint64_t ticket);
  // The rows of `ticket` failed: the gate zeroes the device's and reports kGateAborted.
  void abort(uint64_t ticket);
  // Empty when the gate passed `ticket`, else why the round fails. Read once the round's graph has
  // run past its gate.
  std::string refusal(uint64_t ticket) const;
  // Spins until the graph of `ticket` handed back its draws (a verify commit's: its drafts), or a
  // verify pass its accept; a fault, or a graph that finished without handing back, fails. 0, or -1
  // and *error.
  int32_t await_drawn(uint64_t ticket, cudaStream_t stream, std::string *error) const;
  int32_t await_accepted(uint64_t ticket, cudaStream_t stream, std::string *error) const;
  const int32_t *drawn_ids() const { return host_->ids; }
  const int32_t *accepted() const { return host_->accepted; }
  const int32_t *licensed() const { return host_->licensed; }
  const int32_t *drafts() const { return host_->drafts; }
  const float *chances() const { return host_->chances; }

  // Test-only: the slice the next begin() writes (kGateSliceNanos unless set).
  void set_slice_nanos(uint64_t nanos) { slice_nanos_ = nanos; }

 private:
  NgramGateControl *host_ = nullptr;    // the mapped block, host view
  NgramGateControl *device_ = nullptr;  // its device view
  uint32_t rows_ = 0;
  std::size_t row_bytes_ = 0;
  uint64_t next_ticket_ = 0;
  uint64_t slice_nanos_ = kGateSliceNanos;
  bool rows_in_ram_ = false;
  bool armed_ = false;
  bool armed_publish_ = false;
  bool captured_ = false;
  bool captured_publish_ = false;
  bool verify_captured_ = false;
  bool verify_publish_ = false;

  int32_t await(const uint64_t *word, uint64_t ticket, cudaStream_t stream, const char *what,
                std::string *error) const;
};

// Why the last wait() or publish failed.
const char *ngram_gate_error();

}  // namespace ignis::flash_next
