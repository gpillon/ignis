// ignis kernel leaf -- the sampled draft on the MTP head's chain (GitHub #976; OURS, ADR 0090, ADR 0043).
//
// Under the sampled draft a lane that samples draws each of the head's drafts from the head's own
// distribution q, and the next round's accept takes draft d with probability min(1, p(d) / q(d))
// (kernel/src/sampled_draft.cuh, the 27B's DFlash2's rule and arithmetic). q is the softmax of the
// draft vocabulary's best rows (kCandidates at most: draft_copy.h's, or draft_vocab.cu's where the head
// has no copy) at the lane's temperature times the load's factor, cut by
// the load's top-p.
//
// The head drafts at the end of a round what the NEXT round verifies, so q outlives its round: the
// commit writes lane l's into row l of `Draws`, and the next pass reads each lane's back from the row
// the host names (`from`, the lane's row in the round that drafted). Where the host cannot name one
// (the drafts are a caller's, the round that made them was not the last), -1: q is one-hot on the
// draft, the fixed draft's rule, under which any draft leaves the text distributed as the target's.
//
// What a sampling lane's draft states as its chance (GitHub #833's draft length reads it) is the
// square root of the head's best row's share, for a draft drawn and not picked is taken far more
// often than that share where the head hesitates (the finding of #976), corrected as every chance the
// head states is (GitHub #986, mtp_length::taken). It is a function of q, NEVER
// of the draft drawn: the length decides whether a draft's column is verified, and a column left out
// emits a draw from p, so a length that read q(d) would emit the drafts it keeps too often. Nor may it
// read a later draft's chance, which d moves: the chain goes on past draft j on the chances up to j's, and
// the host then leaves out the last draft or none (GitHub #986, DraftLength::allot), since a price that
// steps up past 8 rows could otherwise keep or drop column j for what came after it.
#pragma once

#include "core/arena.h"
#include "ninfer/ops/sampling.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace ignis::flash_next::sampled_chain {

// The candidates a draft is drawn from (kIgnisSampledDraftCandidates, draft_vocab::kMaxTop).
inline constexpr int32_t kCandidates = 16;
// The drafts a row of `Draws` keeps (verify::kMaxWindow).
inline constexpr int32_t kWindow = 7;

// The load's draw: the lane's temperature times `temperature_factor`, cut by `top_p`.
struct Rule {
  bool sampled = false;
  float temperature_factor = 0.0F;
  float top_p = 1.0F;
};

// The buffers, at stable addresses.
struct Draws {
  std::unique_ptr<ninfer::DeviceBuffer> candidate_ids;     // I32 [rows][kCandidates], a chain step's
  std::unique_ptr<ninfer::DeviceBuffer> candidate_logits;  // BF16 [rows][kCandidates]
  std::unique_ptr<ninfer::DeviceBuffer> q_ids;             // I32 [lanes][kWindow][kCandidates], the commit's
  std::unique_ptr<ninfer::DeviceBuffer> q_probs;           // FP32, the same
  std::unique_ptr<ninfer::DeviceBuffer> accept_ids;        // I32 [lanes][k][kCandidates], the pass's
  std::unique_ptr<ninfer::DeviceBuffer> accept_probs;      // FP32, the same
  std::unique_ptr<ninfer::DeviceBuffer> from;              // I32 [lanes], host-staged: a row of q_*, or -1
  std::size_t bytes() const;
};
std::size_t device_bytes(int32_t rows, int32_t lanes);
Draws create(int32_t rows, int32_t lanes);  // throws on an allocation's failure

// Draft `step` of each of `lanes` lanes, as the head's selection draws it (draft_vocab::top, in
// the launches that find the head's best): from row l * columns + commit[l] - 1 when the call's rows
// are every column's, else from row l. A sampling lane's draft is its row's pick in place of the
// head's best, its q goes to row l of `Draws`, and each of its rows' chances is the square root of the
// best's share; a greedy lane's picks and chances are the head's. The draw's uniform is keyed at the
// draft's own position, positions[l] + commit[l] + step + 1 (the accept's column). `configs`,
// `positions`, `commit`: DEVICE [lanes], the round's. Plain, for a kernel's argument.
struct Draw {
  const ninfer::ops::SamplingConfig *configs;
  const int32_t *positions, *commit;
  int32_t lanes, columns;
  bool every_column;
  int32_t step;
  float temperature_factor, top_p;
  int32_t *candidate_ids;
  void *candidate_logits;  // BF16
  int32_t *q_ids;
  float *q_probs;
};
Draw draw(const Draws &d, const Rule &rule, const ninfer::ops::SamplingConfig *configs, const int32_t *positions,
          const int32_t *commit, int32_t lanes, int32_t columns, bool every_column, int32_t step);

// Each lane's q for the accept at window k, `accept_ids` and `accept_probs` [lanes][k][kCandidates]:
// row from[l]'s of `d`, or one-hot on drafts[l][j] (I32 [lanes][k]) where from[l] is -1. Graph-safe.
int32_t gather(const Draws &d, const int32_t *drafts, int32_t lanes, int32_t k, cudaStream_t stream);

}  // namespace ignis::flash_next::sampled_chain
