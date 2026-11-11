// ignis kernel leaf -- a decode round's n-gram rows taken after its graph's launch, and its drawn
// ids handed back through mapped memory (OURS, ADR 0043).
//
// Two switches change what a decode graph holds. Each is on by default; its environment variable
// set to "0" turns it off at its first read; set_round_switch is for the tests and wins over the
// environment from then on. A switch is read when the graphs are captured: a replay keeps the
// route it was captured with, and an eager round (a permitted set, a width whose capture failed)
// takes neither.
//   - The n-gram gate (IGNIS_FN_NGRAM_GATE): the graph waits on the device, just before layer
//     `ngram_layer`'s n-gram add, for the round's rows in page-locked mapped memory, so the host
//     gathers them while the embedding and the layers before it run. The gate copies them into
//     the same device buffer the staged copy wrote, so the add reads the same bytes.
//   - The mapped draw (IGNIS_FN_MAPPED_DRAW): the graph's last kernel writes the drawn ids into
//     mapped memory and then the round's ticket, and the host spins on the ticket instead of a
//     pageable copy and a stream synchronize.
// A verify round's graphs (speculative.cu) take both the same way, under the same switches: its
// pass graph holds the gate for every column's rows and hands back its accept (the licensed
// tokens and the accepted counts, under `accepted_ticket`) last; its commit graph hands back the
// next round's drafts (under `drawn`) last.
//
// The handshake is one ticket a round, never reused: before the launch the host writes it as
// `expected` (and the gate's bound); the rows are the round's only once `ready` holds that ticket,
// which the host writes after them. The gate never reads rows on any other value: on the ticket
// with the abort bit (the host's rows failed) or past its bound it zeroes the device rows, writes
// its outcome and lets the graph run on, and the host fails the round loudly -- the lanes past
// layer `ngram_layer` hold zero rows' work and are not usable past it, as any failed round's.

#pragma once

#include "ignis_step.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace ignis::flash_next {

enum class RoundSwitch : int32_t {
  NgramGate,   // IGNIS_FN_NGRAM_GATE
  MappedDraw,  // IGNIS_FN_MAPPED_DRAW
  kCount
};

bool round_switch(RoundSwitch s);
void set_round_switch(RoundSwitch s, bool on);

// The gate's outcome for a ticket, as the device writes it.
enum : uint32_t { kGatePending = 0, kGatePassed = 1, kGateAborted = 2, kGateTimedOut = 3 };
// `ready` with this bit set aborts that ticket.
inline constexpr uint64_t kGateAbortBit = 1ull << 63;
// The rows of a round's widest call: a plain round's lanes, or a verify round's columns (its
// licensed tokens; verify::kMaxRows, which speculative.cu holds to it).
inline constexpr uint32_t kGateMaxRows = 32;

// The mapped block's head; the rows follow at NgramGate::kRowsOffset. Written by the host where it
// says host, by the device where it says device, each word whole.
struct NgramGateControl {
  uint64_t expected;     // host, before the launch: this round's ticket
  uint64_t wait_nanos;   // host, before the launch: the gate's bound
  uint64_t ready;        // host: the ticket once the rows are in place, or ticket | kGateAbortBit
  uint64_t gate_ticket;  // device: the ticket whose gate finished, after gate_outcome
  uint32_t gate_outcome; // device: kGatePassed, kGateAborted or kGateTimedOut
  uint32_t pad;
  uint64_t drawn;        // device: the ticket once `ids` hold the round's draws (a verify round's:
                         // once `drafts` hold its commit's next drafts)
  int32_t ids[IGNIS_DECODE_MAX_BATCH];
  uint64_t accepted_ticket;  // device: the ticket once `accepted` and `licensed` hold a verify
                             // round's pass's accept
  int32_t accepted[IGNIS_DECODE_MAX_BATCH];
  int32_t licensed[kGateMaxRows];
  int32_t drafts[kGateMaxRows];
};

// A load's gate: its mapped block, what the next capture arms, what the captured graphs hold.
class NgramGate {
 public:
  static constexpr std::size_t kRowsOffset = 512;

  NgramGate() = default;
  NgramGate(const NgramGate &) = delete;
  NgramGate &operator=(const NgramGate &) = delete;
  ~NgramGate();

  // The mapped block for `lanes` rows of `lane_bytes` each (a load's widest call: a plain round's
  // lanes or a verify round's columns), made once. 0, or -1 and *error.
  int32_t prepare(uint32_t lanes, std::size_t lane_bytes, std::string *error);
  // Around one width's capture: the kernels wait() and the publishes enqueue while armed.
  void arm(bool gate, bool publish);
  void disarm();
  // What the decode graphs were captured with (both false until a capture says so).
  void set_captured(bool gate, bool publish);
  bool gated() const { return captured_gate_; }
  bool publishes() const { return captured_publish_; }
  // What the verify graphs were captured with (speculative.cu), the same way.
  void set_verify_captured(bool gate, bool publish);
  bool verify_gated() const { return verify_gate_; }
  bool verify_publishes() const { return verify_publish_; }

  // Inside a capture, at the n-gram add: the gate kernel for `lanes` rows into `dst` (the device's
  // n-gram rows). Nothing unarmed. 0, or -1 and ngram_gate_error().
  int32_t wait(void *dst, int32_t lanes, cudaStream_t stream);
  // Inside a capture, at the round's end: the drawn ids `ids` (device, `lanes`) into the block,
  // then the ticket. Nothing unarmed. 0, or -1 and ngram_gate_error().
  int32_t publish(const int32_t *ids, uint32_t lanes, cudaStream_t stream);
  // Inside a verify pass's capture, after its accept: the licensed tokens (device, `rows`) and the
  // accepted counts (device, `lanes`) into the block, then the ticket as `accepted_ticket`.
  // Nothing unarmed. 0, or -1 and ngram_gate_error().
  int32_t publish_accept(const int32_t *licensed, uint32_t rows, const int32_t *accepted, uint32_t lanes,
                         cudaStream_t stream);
  // Inside a verify commit's capture, at its end: the next drafts (device, `count`, none without
  // the MTP head) into the block, then the ticket as `drawn`. Nothing unarmed. 0, or -1 and
  // ngram_gate_error().
  int32_t publish_drafts(const int32_t *drafts, uint32_t count, cudaStream_t stream);

  // A round that replays a graph holding either: its ticket, written with the gate's bound
  // before the launch (the previous round's graph is done with the block by then).
  uint64_t begin(uint64_t wait_nanos);
  // The rows' place in the block: [lanes][lane_bytes].
  uint8_t *rows() const;
  std::size_t lane_bytes() const { return lane_bytes_; }
  // The rows of `ticket` are in rows(): written after them.
  void deliver(uint64_t ticket);
  // The rows of `ticket` failed: the gate zeroes the device's and reports kGateAborted.
  void abort(uint64_t ticket);
  // Spins until the graph of `ticket` published its draws (a verify commit's: its drafts); a fault
  // or a graph that finished without publishing fails, found by a cudaStreamQuery every
  // millisecond (which also flushes the driver's queue). 0, or -1 and *error.
  int32_t await_drawn(uint64_t ticket, cudaStream_t stream, std::string *error) const;
  // The same for a verify pass's accept.
  int32_t await_accepted(uint64_t ticket, cudaStream_t stream, std::string *error) const;
  const int32_t *drawn_ids() const;
  const int32_t *accepted() const;
  const int32_t *licensed() const;
  const int32_t *drafts() const;
  // Empty when the gate passed `ticket`, else why the round fails.
  std::string refusal(uint64_t ticket) const;

 private:
  int32_t await(const uint64_t *word, uint64_t ticket, cudaStream_t stream, const char *what,
                std::string *error) const;

  NgramGateControl *host_ = nullptr;    // the mapped block, host view
  NgramGateControl *device_ = nullptr;  // its device view
  uint32_t lanes_ = 0;
  std::size_t lane_bytes_ = 0;
  uint64_t next_ticket_ = 0;
  bool armed_gate_ = false;
  bool armed_publish_ = false;
  bool captured_gate_ = false;
  bool captured_publish_ = false;
  bool verify_gate_ = false;
  bool verify_publish_ = false;
};

// Why the last wait() or publish() failed.
const char *ngram_gate_error();

}  // namespace ignis::flash_next
