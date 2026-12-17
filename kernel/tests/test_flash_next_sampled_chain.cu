// GitHub #976: the sampled draft on the MTP head's chain (kernel/src/flash_next/sampled_chain.cuh in
// draft_vocab::top_drawn) -- OURS, not vendored.
//
// - A sampling lane's candidates are each row's 16 best by value, ties to the smaller id, and its
//   draft is the host's walk of the same functions (kernel/src/sampled_draft.cuh), which the CPU
//   suite's reference and oracle hold: the pick and the kept q, at every step, whether the call's rows
//   are every column's or each lane's one.
// - Its stated chance is stated from the square root of the head's, whatever was drawn (GitHub #986:
//   as the share of such drafts a round takes, mtp_length::taken).
// - A greedy lane's picks and chances are the head's best and its share's, bit for bit what the head's
//   own selection of the same row states for a lane beside it.
// - Over many positions the drafts fall as q says.
// - The accept is handed each lane's own row of q, or one-hot on its draft where the host names none.
//
// GPU test (ADR 0006): no SKIP_RETURN_CODE, a missing device fails.

#include "flash_next/draft_vocab.h"
#include "flash_next/mtp_length.h"
#include "flash_next/sampled_chain.h"
#include "flash_next/verify.h"
#include "ignis_seq_internal.h"
#include "sampled_draft.cuh"

#include "ops/kernel/sampling_device.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

namespace sc = ignis::flash_next::sampled_chain;
namespace dv = ignis::flash_next::draft_vocab;
using ninfer::ops::SamplingConfig;

namespace {

int failures = 0;

void check(bool ok, const std::string &what) {
  if (!ok) {
    std::printf("FAIL: %s\n", what.c_str());
    ++failures;
  }
}

#define CUDA_OK(call)                                                                      \
  do {                                                                                     \
    const cudaError_t err_ = (call);                                                       \
    if (err_ != cudaSuccess) {                                                             \
      std::printf("FAIL: %s: %s\n", #call, cudaGetErrorString(err_));                      \
      std::exit(1);                                                                        \
    }                                                                                      \
  } while (0)

template <class T>
struct Dev {
  ninfer::DeviceBuffer b;
  std::size_t n;
  explicit Dev(const std::vector<T> &v) : b(v.size() * sizeof(T)), n(v.size()) { b.copy_from_host(v.data(), n * sizeof(T)); }
  T *p() const { return static_cast<T *>(b.p); }
  std::vector<T> read() const { return read_at(b.p, n); }
  static std::vector<T> read_at(const void *from, std::size_t n) {
    std::vector<T> out(n);
    CUDA_OK(cudaMemcpy(out.data(), from, n * sizeof(T), cudaMemcpyDeviceToHost));
    return out;
  }
};

__global__ void uniform_kernel(const SamplingConfig *c, const int32_t *positions, int32_t n, float *out) {
  for (int32_t i = 0; i < n; ++i) {
    out[i] = ninfer::ops::sampling_uniform(c[i].seed, positions[i], kIgnisSamplePurposeDraft, 0u);
  }
}

constexpr int32_t kLanes = 3, kColumns = 3, kVocab = 8192, kListed = 5000, kC = sc::kCandidates;

SamplingConfig config(float temperature, uint64_t seed) {
  SamplingConfig c{};
  c.temperature = temperature;
  c.top_k = 20;
  c.top_p = 0.95F;
  c.seed = seed;
  return c;
}

}  // namespace

int main() {
  const std::vector<SamplingConfig> configs = {config(1.0F, 7), config(0.0F, 8), config(0.6F, 9)};
  const Dev<SamplingConfig> dconfigs(configs);
  const sc::Rule rule{true, 0.9F, 0.95F};

  // The candidates, over every column's rows.
  std::vector<int32_t> listed(kListed);
  for (int32_t i = 0; i < kListed; ++i) listed[i] = (i * 3 + 1) % kVocab;
  std::string error;
  auto vocab = dv::create(listed.data(), kListed, kVocab, kLanes * kColumns, false, &error);
  check(vocab != nullptr, "the draft vocabulary: " + error);
  if (vocab == nullptr) return 1;
  const int32_t rows = kLanes * kColumns;
  std::vector<uint16_t> logits(static_cast<std::size_t>(rows) * kVocab, 0);
  uint32_t state = 976;
  const auto value = [](uint16_t bits) {
    const uint32_t wide = static_cast<uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &wide, 4);
    return f;
  };
  for (auto &l : logits) {
    state = state * 1664525U + 1013904223U;
    const float f = static_cast<float>((state >> 12) % 400) / 32.0F;  // ties on purpose
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    l = static_cast<uint16_t>(bits >> 16);
  }
  const Dev<uint16_t> dlogits(logits);
  sc::Draws draws = sc::create(rows, kLanes);
  check(draws.bytes() == sc::device_bytes(rows, kLanes), "the plan's bytes are the buffers'");
  std::vector<std::vector<int32_t>> best(rows);  // each row's ids, best first
  std::vector<float> share(rows);
  for (int32_t r = 0; r < rows; ++r) {
    const auto at = [&](int32_t id) { return value(logits[static_cast<std::size_t>(r) * kVocab + id]); };
    for (int32_t i = 0; i < kListed; ++i) best[r].push_back(i);
    std::sort(best[r].begin(), best[r].end(), [&](int32_t a, int32_t b) { return at(a) != at(b) ? at(a) > at(b) : listed[a] < listed[b]; });
    double mass = 0.0;
    for (int32_t i = 0; i < kListed; ++i) mass += std::exp(static_cast<double>(at(i)) - at(best[r][0]));
    share[r] = static_cast<float>(1.0 / mass);
    for (int32_t &i : best[r]) i = listed[i];
  }

  // The draw, at each step, in both shapes of a call, against the host's walk.
  const std::vector<int32_t> commit = {2, 1, 3};
  const Dev<int32_t> dcommit(commit);
  for (const bool every_column : {true, false}) {
    const int32_t n = every_column ? rows : kLanes;
    for (int32_t step = 0; step < sc::kWindow; ++step) {
      const std::vector<int32_t> positions = {100 + step * 11, 200, 4000 - step};
      std::vector<int32_t> at(kLanes);
      for (int32_t l = 0; l < kLanes; ++l) at[l] = positions[l] + commit[l] + step + 1;
      const Dev<int32_t> dpositions(positions), dat(at);
      const Dev<float> du(std::vector<float>(kLanes, 0.0F));
      uniform_kernel<<<1, 1>>>(dconfigs.p(), dat.p(), kLanes, du.p());
      const std::vector<float> u = du.read();
      const Dev<int32_t> picks(std::vector<int32_t>(rows, -7));
      const Dev<float> chances(std::vector<float>(rows, -7.0F));
      const sc::Draw draw = sc::draw(draws, rule, dconfigs.p(), dpositions.p(), dcommit.p(), kLanes, kColumns, every_column, step);
      check(dv::top_drawn(*vocab, dlogits.p(), n, draw, picks.p(), chances.p(), nullptr) == 0, "top_drawn");
      const auto got = picks.read();
      const auto stated = chances.read();
      const auto ids = Dev<int32_t>::read_at(draws.candidate_ids->p, rows * kC);
      const auto vals = Dev<uint16_t>::read_at(draws.candidate_logits->p, rows * kC);
      const auto q_ids = Dev<int32_t>::read_at(draws.q_ids->p, kLanes * sc::kWindow * kC);
      const auto q_probs = Dev<float>::read_at(draws.q_probs->p, kLanes * sc::kWindow * kC);
      for (int32_t row = 0; row < n; ++row) {
        const int32_t l = every_column ? row / kColumns : row;
        const std::string name = "row " + std::to_string(row) + " of " + std::to_string(n) + " draft " + std::to_string(step);
        const bool greedy = !(configs[l].temperature > 0.0F);
        const float chance = ignis::flash_next::mtp_length::taken(greedy ? share[row] : std::sqrt(share[row]));
        check(std::fabs(stated[row] - chance) < 1e-4F * chance, name + ": its chance, " + std::to_string(stated[row]));
        if (greedy) {
          check(got[row] == best[row][0], name + ": a greedy lane's pick is the head's best");
          continue;
        }
        check(std::equal(ids.begin() + row * kC, ids.begin() + (row + 1) * kC, best[row].begin()), name + ": its candidates");
        if (every_column && row % kColumns != commit[l] - 1) continue;
        float scores[kC], q[kC];
        for (int32_t i = 0; i < kC; ++i) scores[i] = value(vals[row * kC + i]);
        ignis_drafter_distribution(scores, kC, configs[l].temperature * rule.temperature_factor, rule.top_p, q);
        float off = 0.0F;
        bool same_ids = true;
        for (int32_t i = 0; i < kC; ++i) {
          off = std::max(off, std::fabs(q[i] - q_probs[(l * sc::kWindow + step) * kC + i]));
          same_ids = same_ids && q_ids[(l * sc::kWindow + step) * kC + i] == ids[row * kC + i];
        }
        check(same_ids && off < 1e-6F, name + ": the q it keeps");
        check(got[row] == ids[row * kC + ignis_draw_draft(q, kC, u[l])], name + ": the host's draw");
      }
    }
  }

  // The drafts fall as q says: lane 0's first, over many positions.
  {
    const int32_t n = 4000;
    std::vector<int32_t> counts(kC, 0);
    const Dev<float> chances(std::vector<float>(rows, 0.0F));
    std::vector<float> q;
    for (int32_t i = 0; i < n; ++i) {
      const Dev<int32_t> positions(std::vector<int32_t>{i, i, i}), picks(std::vector<int32_t>(rows, -7));
      dv::top_drawn(*vocab, dlogits.p(), rows,
                    sc::draw(draws, rule, dconfigs.p(), positions.p(), dcommit.p(), kLanes, kColumns, true, 0), picks.p(),
                    chances.p(), nullptr);
      const int32_t token = picks.read()[commit[0] - 1];
      for (int32_t c = 0; c < kC; ++c) counts[c] += best[commit[0] - 1][c] == token ? 1 : 0;
      if (i == 0) q = Dev<float>::read_at(draws.q_probs->p, kC);
    }
    for (int32_t c = 0; c < kC; ++c) {
      const double expected = static_cast<double>(q[c]) * n, sd = std::sqrt(std::max(expected * (1.0 - q[c]), 1.0));
      check(std::fabs(counts[c] - expected) < 4.5 * sd,
            "candidate " + std::to_string(c) + " drawn " + std::to_string(counts[c]) + " times of " +
                std::to_string(expected) + " expected");
    }
  }

  // The accept's q at a window of 2: lane 0 from row 2, lane 1 none, lane 2 from row 0.
  {
    const std::vector<int32_t> from = {2, -1, 0}, drafts = {11, 12, 21, 22, 31, 32};
    draws.from->copy_from_host(from.data(), from.size() * sizeof(int32_t));
    const Dev<int32_t> ddrafts(drafts);
    check(sc::gather(draws, ddrafts.p(), kLanes, 2, nullptr) == 0, "gather");
    const auto q_ids = Dev<int32_t>::read_at(draws.q_ids->p, kLanes * sc::kWindow * kC);
    const auto q_probs = Dev<float>::read_at(draws.q_probs->p, kLanes * sc::kWindow * kC);
    const auto a_ids = Dev<int32_t>::read_at(draws.accept_ids->p, kLanes * 2 * kC);
    const auto a_probs = Dev<float>::read_at(draws.accept_probs->p, kLanes * 2 * kC);
    bool same = true;
    for (int32_t l = 0; l < kLanes; ++l) {
      for (int32_t j = 0; j < 2; ++j) {
        for (int32_t i = 0; i < kC; ++i) {
          const int32_t a = (l * 2 + j) * kC + i;
          if (from[l] < 0) {
            same = same && a_probs[a] == (i == 0 ? 1.0F : 0.0F) && (i != 0 || a_ids[a] == drafts[l * 2 + j]);
          } else {
            const int32_t s = (from[l] * sc::kWindow + j) * kC + i;
            same = same && a_ids[a] == q_ids[s] && a_probs[a] == q_probs[s];
          }
        }
      }
    }
    check(same, "the accept is handed each lane's q, one-hot where none is named");
    check(sc::gather(draws, ddrafts.p(), kLanes, sc::kWindow + 1, nullptr) != 0, "a window past the kept one is refused");
  }

  {
    namespace vf = ignis::flash_next::verify;
    const uint64_t one = ignis_next_draws_id(), other = ignis_next_draws_id();
    vf::State state;
    state.drawn[1] = {one, 40, {5, 6, 7}};
    const int32_t same[3] = {5, 6, 7}, changed[3] = {5, 9, 7};
    check(one != other && one != 0, "a sequence's draws id is its own");
    check(vf::drawn_row(state, one, 40, same, 2) == 1, "a lane's drafts name the row they were drawn into");
    check(vf::drawn_row(state, other, 40, same, 2) == -1 && vf::drawn_row(state, 0, 40, same, 2) == -1,
          "another sequence's equal drafts at the same position name none");
    check(vf::drawn_row(state, one, 41, same, 2) == -1 && vf::drawn_row(state, one, 40, changed, 2) == -1,
          "nor do another position's, nor other drafts");
  }

  std::printf(failures == 0 ? "PASS\n" : "%d failures\n", failures);
  return failures == 0 ? 0 : 1;
}
