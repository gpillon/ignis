// ignis kernel leaf -- the sampled draft on the MTP head's chain (GitHub #976; OURS). See
// sampled_chain.h; the arithmetic is kernel/src/sampled_draft.cuh's.

#include "sampled_chain.h"

#include "draft_vocab.h"
#include "flash_next_internal.h"
#include "verify.h"

#include "../sampled_draft.cuh"

#include <cuda_bf16.h>

#include <string>

namespace ignis::flash_next::sampled_chain {

static_assert(kCandidates == kIgnisSampledDraftCandidates && kCandidates == draft_vocab::kMaxTop);
static_assert(kWindow == static_cast<int32_t>(verify::kMaxWindow));

namespace {

std::size_t aligned(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

__global__ void gather_kernel(const int32_t *__restrict__ q_ids, const float *__restrict__ q_probs,
                              const int32_t *__restrict__ from, const int32_t *__restrict__ drafts, int32_t lanes,
                              int32_t k, int32_t *__restrict__ out_ids, float *__restrict__ out_probs) {
  const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= lanes * k * kCandidates) return;
  const int32_t column = i / kCandidates, candidate = i % kCandidates;
  const int32_t lane = column / k, j = column % k;
  if (from[lane] < 0) {
    out_ids[i] = candidate == 0 ? drafts[column] : -1;
    out_probs[i] = candidate == 0 ? 1.0F : 0.0F;
    return;
  }
  const int32_t at = (from[lane] * kWindow + j) * kCandidates + candidate;
  out_ids[i] = q_ids[at];
  out_probs[i] = q_probs[at];
}

int32_t launched(const char *what) {
  const cudaError_t err = cudaGetLastError();
  if (err == cudaSuccess) return 0;
  fn_set_error(std::string("sampled chain ") + what + ": " + cudaGetErrorString(err));
  return -1;
}

}  // namespace

std::size_t device_bytes(int32_t rows, int32_t lanes) {
  const auto r = static_cast<std::size_t>(rows) * kCandidates;
  const auto l = static_cast<std::size_t>(lanes) * kWindow * kCandidates;
  return aligned(r * sizeof(int32_t)) + aligned(r * sizeof(__nv_bfloat16)) +
         2 * (aligned(l * sizeof(int32_t)) + aligned(l * sizeof(float))) +
         aligned(static_cast<std::size_t>(lanes) * sizeof(int32_t));
}

std::size_t Draws::bytes() const {
  std::size_t total = 0;
  for (const auto *b : {&candidate_ids, &candidate_logits, &q_ids, &q_probs, &accept_ids, &accept_probs, &from}) {
    total += *b != nullptr ? (*b)->bytes : 0;
  }
  return total;
}

Draws create(int32_t rows, int32_t lanes) {
  const auto buffer = [](std::size_t bytes) { return std::make_unique<ninfer::DeviceBuffer>(aligned(bytes)); };
  const auto r = static_cast<std::size_t>(rows) * kCandidates;
  const auto l = static_cast<std::size_t>(lanes) * kWindow * kCandidates;
  Draws d;
  d.candidate_ids = buffer(r * sizeof(int32_t));
  d.candidate_logits = buffer(r * sizeof(__nv_bfloat16));
  d.q_ids = buffer(l * sizeof(int32_t));
  d.q_probs = buffer(l * sizeof(float));
  d.accept_ids = buffer(l * sizeof(int32_t));
  d.accept_probs = buffer(l * sizeof(float));
  d.from = buffer(static_cast<std::size_t>(lanes) * sizeof(int32_t));
  return d;
}

Draw draw(const Draws &d, const Rule &rule, const ninfer::ops::SamplingConfig *configs, const int32_t *positions,
          const int32_t *commit, int32_t lanes, int32_t columns, bool every_column, int32_t step) {
  return Draw{configs,
              positions,
              commit,
              lanes,
              columns,
              every_column,
              step,
              rule.temperature_factor,
              rule.top_p,
              static_cast<int32_t *>(d.candidate_ids->p),
              d.candidate_logits->p,
              static_cast<int32_t *>(d.q_ids->p),
              static_cast<float *>(d.q_probs->p)};
}

int32_t gather(const Draws &d, const int32_t *drafts, int32_t lanes, int32_t k, cudaStream_t stream) {
  if (drafts == nullptr || lanes < 1 || k < 1 || k > kWindow) {
    fn_set_error("sampled chain gather: " + std::to_string(lanes) + " lanes at window " + std::to_string(k));
    return -1;
  }
  const int32_t entries = lanes * k * kCandidates;
  gather_kernel<<<static_cast<unsigned>((entries + 255) / 256), 256, 0, stream>>>(
      static_cast<const int32_t *>(d.q_ids->p), static_cast<const float *>(d.q_probs->p),
      static_cast<const int32_t *>(d.from->p), drafts, lanes, k, static_cast<int32_t *>(d.accept_ids->p),
      static_cast<float *>(d.accept_probs->p));
  return launched("gather");
}

}  // namespace ignis::flash_next::sampled_chain
