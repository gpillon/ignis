// GitHub #829: the drafting head on a draft vocabulary (kernel/src/flash_next/draft_vocab.cu) --
// OURS, not vendored.
//
// - The k best of a list's rows are the whole head's k best over those ids, ids and values bit for
//   bit, larger value first and ties to the smaller token id; where the list holds the whole head's
//   best, they are the whole head's own (its argmax, DFlash2's top-16), at Qwen4-35B-A3B's and
//   Flash-Next's hidden widths, from one row to eight.
// - An empty context row never wins.
// - With the context rows, a round's committed tokens outside the list become context rows, the
//   oldest replaced first; a prompt's latest 768 do too; a listed token takes none. Without them
//   (the served load's) the list's rows are all a draft step scores, whatever was written.
// - Past the share of committed tokens outside the list, every row of the head is scored, and
//   below it the list's rows again.
// - In a captured graph the calls give what they give eagerly.
// - A list is refused by name: no id, too few, one outside the vocabulary, one twice.
// - GitHub #881: on a head in the six-bit form (ignis_f6_linear.h) a list's k best are, ids and
//   values bit for bit, those of the FP8 head holding the form's rounded codes, from one row to eight.
// - GitHub #977: a draft step on the list's four-bit copy picks the head's best of the rows the copy
//   ranks first, and states its chance, as a host computes both from the copy and the head.
//
// GPU test (ADR 0006): no SKIP_RETURN_CODE, a missing device fails.

#include "flash_next/draft_vocab.h"
#include "flash_next/mtp_length.h"
#include "flash_next/sampled_chain.h"
#include "sampled_draft.cuh"

#include "ops/kernel/sampling_device.cuh"

#include "ignis_dflash2_topk.h"
#include "ignis_f6_linear.h"
#include "ignis_fp8_linear.h"

#include "ninfer/ops/argmax.h"

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace dv = ignis::flash_next::draft_vocab;

namespace {

int g_failed = 0;

void check(bool ok, const std::string &label) {
  if (!ok) {
    std::fprintf(stderr, "  FAIL: %s\n", label.c_str());
    ++g_failed;
  }
}

void cuda_ok(cudaError_t err, const char *what) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "FATAL: %s: %s\n", what, cudaGetErrorString(err));
    std::exit(EXIT_FAILURE);
  }
}

uint32_t lcg(uint32_t &state) {
  state = state * 1664525U + 1013904223U;
  return state;
}

uint16_t bf16_bits(float v) {
  uint32_t u;
  std::memcpy(&u, &v, 4);
  return static_cast<uint16_t>((u + 0x7FFFU + ((u >> 16) & 1U)) >> 16);
}

float bf16_value(uint16_t bits) {
  const uint32_t u = static_cast<uint32_t>(bits) << 16;
  float v;
  std::memcpy(&v, &u, 4);
  return v;
}

template <typename T>
T *upload(const std::vector<T> &host) {
  T *dev = nullptr;
  cuda_ok(cudaMalloc(&dev, std::max<std::size_t>(host.size(), 1) * sizeof(T)), "cudaMalloc");
  if (!host.empty()) cuda_ok(cudaMemcpy(dev, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
  return dev;
}

template <typename T>
std::vector<T> download(const T *dev, std::size_t n) {
  std::vector<T> host(n);
  cuda_ok(cudaMemcpy(host.data(), dev, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
  return host;
}

constexpr int32_t kVocab = 6000;

// An FP8 row-scale head (codes [vocab][cols], padding to 256 bytes, BF16 scales [vocab]); rows
// `twins` are copies of row twins[0].
struct Head {
  int32_t cols = 0;
  std::vector<uint8_t> payload;
  void *device = nullptr;
  ignis::flash_next::WeightFormat format = ignis::flash_next::WeightFormat::Fp8RowScale;  // GitHub #881
  ignis::flash_next::Linear linear() const {
    return {device, kVocab, cols, format};
  }
};

Head make_head(int32_t cols, uint32_t seed, const std::vector<int32_t> &twins = {}) {
  Head h;
  h.cols = cols;
  const std::size_t codes = static_cast<std::size_t>(kVocab) * cols;
  const std::size_t scales_at = (codes + 255) / 256 * 256;
  h.payload.assign(scales_at + static_cast<std::size_t>(kVocab) * 2, 0);
  for (std::size_t i = 0; i < codes; ++i) {
    auto code = static_cast<uint8_t>(lcg(seed) >> 24);
    if ((code & 0x7F) == 0x7F) code = static_cast<uint8_t>(code - 1);
    h.payload[i] = code;
  }
  for (int32_t r = 0; r < kVocab; ++r) {
    const uint16_t s = bf16_bits(0.0005F * static_cast<float>(1 + lcg(seed) % 40));
    std::memcpy(&h.payload[scales_at + static_cast<std::size_t>(r) * 2], &s, 2);
  }
  for (std::size_t i = 1; i < twins.size(); ++i) {
    std::memcpy(&h.payload[static_cast<std::size_t>(twins[i]) * cols],
                &h.payload[static_cast<std::size_t>(twins[0]) * cols], cols);
    std::memcpy(&h.payload[scales_at + static_cast<std::size_t>(twins[i]) * 2],
                &h.payload[scales_at + static_cast<std::size_t>(twins[0]) * 2], 2);
  }
  h.device = upload(h.payload);
  return h;
}

std::vector<uint16_t> random_x(int32_t rows, int32_t cols, uint32_t seed) {
  std::vector<uint16_t> x(static_cast<std::size_t>(rows) * cols);
  for (auto &v : x) v = bf16_bits((static_cast<float>(lcg(seed) >> 8) / 16777216.0F * 2.0F - 1.0F));
  return x;
}

// The whole head's logits (BF16 [rows][vocab]) by the head's own route.
std::vector<uint16_t> whole_logits(const Head &h, const uint16_t *x_dev, int32_t rows) {
  void *y = nullptr;
  cuda_ok(cudaMalloc(&y, static_cast<std::size_t>(rows) * kVocab * 2), "cudaMalloc y");
  check(ignis_fp8_linear(h.device, kVocab, static_cast<uint32_t>(h.cols), x_dev, static_cast<uint32_t>(rows), y, 0,
                         nullptr) == 0,
        std::string("the whole head runs: ") + ignis_fp8_linear_last_error());
  cuda_ok(cudaDeviceSynchronize(), "sync");
  auto out = download(static_cast<const uint16_t *>(y), static_cast<std::size_t>(rows) * kVocab);
  cudaFree(y);
  return out;
}

struct Pick {
  int32_t id;
  uint16_t value;
};

// The reference: row t's k best of `candidates` in the whole head's logits, larger value first,
// ties to the smaller id.
std::vector<Pick> best(const std::vector<uint16_t> &logits, int32_t t, std::vector<int32_t> candidates, int32_t k) {
  const auto value = [&](int32_t id) { return bf16_value(logits[static_cast<std::size_t>(t) * kVocab + id]); };
  std::sort(candidates.begin(), candidates.end(), [&](int32_t a, int32_t b) {
    return value(a) > value(b) || (value(a) == value(b) && a < b);
  });
  std::vector<Pick> out;
  for (int32_t i = 0; i < k && i < static_cast<int32_t>(candidates.size()); ++i) {
    out.push_back({candidates[i], logits[static_cast<std::size_t>(t) * kVocab + candidates[i]]});
  }
  return out;
}

struct Run {
  std::vector<int32_t> ids;
  std::vector<uint16_t> values;
};

Run run_top(const dv::Vocab &v, const Head &h, const uint16_t *x_dev, int32_t rows, int32_t k) {
  void *logits = nullptr;
  int32_t *ids = nullptr;
  void *values = nullptr;
  cuda_ok(cudaMalloc(&logits, static_cast<std::size_t>(rows) * kVocab * 2), "cudaMalloc logits");
  cuda_ok(cudaMalloc(&ids, static_cast<std::size_t>(rows) * k * 4), "cudaMalloc ids");
  cuda_ok(cudaMalloc(&values, static_cast<std::size_t>(rows) * k * 2), "cudaMalloc values");
  check(dv::top(v, h.linear(), x_dev, rows, k, logits, ids, values, nullptr) == 0,
        std::string("top runs: ") + ignis::flash_next::fn_last_error());
  cuda_ok(cudaDeviceSynchronize(), "sync");
  Run r{download(ids, static_cast<std::size_t>(rows) * k),
        download(static_cast<const uint16_t *>(values), static_cast<std::size_t>(rows) * k)};
  cudaFree(logits);
  cudaFree(ids);
  cudaFree(values);
  return r;
}

bool same(const Run &r, const std::vector<std::vector<Pick>> &want, int32_t k) {
  for (std::size_t t = 0; t < want.size(); ++t) {
    for (int32_t i = 0; i < k; ++i) {
      const std::size_t at = t * k + i;
      if (r.ids[at] != want[t][i].id || r.values[at] != want[t][i].value) return false;
    }
  }
  return true;
}

std::unique_ptr<dv::Vocab> make(const std::vector<int32_t> &ids, bool context = true, int32_t max_rows = 8) {
  std::string error;
  auto v = dv::create(ids.data(), static_cast<uint32_t>(ids.size()), kVocab, max_rows, context, &error);
  check(v != nullptr, "create: " + error);
  if (v == nullptr) std::exit(EXIT_FAILURE);
  return v;
}

// A shuffled list of `count` ids, `must` among them.
std::vector<int32_t> list_of(int32_t count, const std::vector<int32_t> &must, uint32_t seed) {
  std::vector<int32_t> all(kVocab);
  std::iota(all.begin(), all.end(), 0);
  for (int32_t i = kVocab - 1; i > 0; --i) std::swap(all[i], all[lcg(seed) % (i + 1)]);
  std::vector<int32_t> out(must);
  for (int32_t id : all) {
    if (static_cast<int32_t>(out.size()) == count) break;
    if (std::find(must.begin(), must.end(), id) == must.end()) out.push_back(id);
  }
  for (int32_t i = static_cast<int32_t>(out.size()) - 1; i > 0; --i) std::swap(out[i], out[lcg(seed) % (i + 1)]);
  return out;
}

// The k best of a list are the whole head's over those ids, from one row to eight, at both widths;
// where the list holds the whole head's best they are its argmax and DFlash2's top-16 exactly.
void subset_case(int32_t cols) {
  const std::string at = " (hidden " + std::to_string(cols) + ")";
  const Head h = make_head(cols, 100U + static_cast<uint32_t>(cols));
  for (int32_t rows : {1, 3, 7, 8}) {
    const auto x = random_x(rows, cols, 7U * static_cast<uint32_t>(rows));
    auto *x_dev = upload(x);
    const auto logits = whole_logits(h, x_dev, rows);
    std::vector<int32_t> all(kVocab);
    std::iota(all.begin(), all.end(), 0);
    // A list of 1,500 that holds every row's whole-head top 16.
    std::vector<int32_t> must;
    for (int32_t t = 0; t < rows; ++t) {
      for (const Pick &p : best(logits, t, all, dv::kMaxTop)) {
        if (std::find(must.begin(), must.end(), p.id) == must.end()) must.push_back(p.id);
      }
    }
    const auto holding = make(list_of(1500, must, 5U + rows));
    std::vector<std::vector<Pick>> want16, want1;
    for (int32_t t = 0; t < rows; ++t) {
      want16.push_back(best(logits, t, all, dv::kMaxTop));
      want1.push_back(best(logits, t, all, 1));
    }
    const std::string r = " at " + std::to_string(rows) + " rows" + at;
    check(same(run_top(*holding, h, x_dev, rows, dv::kMaxTop), want16, dv::kMaxTop),
          "a list holding the whole head's top 16 gives them, ids and values" + r);
    check(same(run_top(*holding, h, x_dev, rows, 1), want1, 1), "and its argmax" + r);
    // The whole head's own top-16, the op DFlash2 runs today, agrees with the reference.
    {
      void *y = upload(logits);
      int32_t *ids = nullptr;
      void *values = nullptr;
      cuda_ok(cudaMalloc(&ids, static_cast<std::size_t>(rows) * dv::kMaxTop * 4), "cudaMalloc");
      cuda_ok(cudaMalloc(&values, static_cast<std::size_t>(rows) * dv::kMaxTop * 2), "cudaMalloc");
      const ninfer::Tensor lt(y, ninfer::DType::BF16, {kVocab, rows, 1, 1});
      ninfer::Tensor it(ids, ninfer::DType::I32, {dv::kMaxTop, rows, 1, 1});
      ninfer::Tensor vt(values, ninfer::DType::BF16, {dv::kMaxTop, rows, 1, 1});
      void *ws = nullptr;
      const std::size_t wb = std::max<std::size_t>(ignis_dflash2_topk_workspace_bytes(kVocab, rows, dv::kMaxTop), 1);
      cuda_ok(cudaMalloc(&ws, wb), "cudaMalloc ws");
      ignis_dflash2_topk(lt, dv::kMaxTop, it, vt, ws, wb, nullptr);
      cuda_ok(cudaDeviceSynchronize(), "sync");
      const Run whole{download(ids, static_cast<std::size_t>(rows) * dv::kMaxTop),
                      download(static_cast<const uint16_t *>(values), static_cast<std::size_t>(rows) * dv::kMaxTop)};
      check(same(whole, want16, dv::kMaxTop), "the whole head's top-16 op is the reference" + r);
      cudaFree(y);
      cudaFree(ids);
      cudaFree(values);
      cudaFree(ws);
    }
    // Any list: its own best, bit for bit (every logit of the list is someone's best somewhere).
    for (uint32_t trial = 0; trial < 4; ++trial) {
      const auto ids = list_of(200 + 400 * static_cast<int32_t>(trial), {}, 11U * trial + rows);
      const auto v = make(ids);
      std::vector<std::vector<Pick>> want;
      for (int32_t t = 0; t < rows; ++t) want.push_back(best(logits, t, ids, dv::kMaxTop));
      check(same(run_top(*v, h, x_dev, rows, dv::kMaxTop), want, dv::kMaxTop),
            "a list of " + std::to_string(ids.size()) + " gives its own top 16" + r);
    }
    cudaFree(x_dev);
  }
  cudaFree(h.device);
}

// GitHub #881: a head in the six-bit form scores a list as the FP8 head of its rounded codes does,
// bit for bit, from one row to eight; the rounding moved the head (the comparison has power).
void six_bit_case(int32_t cols) {
  const std::string at = " (six-bit, hidden " + std::to_string(cols) + ")";
  const Head h = make_head(cols, 300U + static_cast<uint32_t>(cols));
  Head form = h, rounded = h;
  form.format = ignis::flash_next::WeightFormat::F6RowScale;
  form.device = upload(h.payload);
  uint64_t unheld = 0;
  check(ignis_f6_rewrite(form.device, kVocab, static_cast<uint32_t>(cols), &unheld) == 0 && unheld == 0,
        std::string("the head takes the form: ") + ignis_f6_linear_last_error() + at);
  cuda_ok(cudaMalloc(&rounded.device, h.payload.size()), "cudaMalloc rounded");
  check(ignis_f6_to_fp8(form.device, kVocab, static_cast<uint32_t>(cols), rounded.device, nullptr) == 0,
        std::string("the form's codes: ") + ignis_f6_linear_last_error() + at);
  cuda_ok(cudaDeviceSynchronize(), "sync");
  rounded.payload = download(static_cast<const uint8_t *>(rounded.device), h.payload.size());
  check(rounded.payload != h.payload, "the rounding moved some code" + at);
  for (int32_t rows : {1, 2, 3, 5, 7, 8}) {
    const auto x = random_x(rows, cols, 13U * static_cast<uint32_t>(rows));
    auto *x_dev = upload(x);
    const auto logits = whole_logits(rounded, x_dev, rows);
    const std::string r = " at " + std::to_string(rows) + " rows" + at;
    for (uint32_t trial = 0; trial < 2; ++trial) {
      const auto ids = list_of(700 + 1800 * static_cast<int32_t>(trial), {}, 17U * trial + rows);
      const auto v = make(ids);
      std::vector<std::vector<Pick>> want16, want1;
      for (int32_t t = 0; t < rows; ++t) {
        want16.push_back(best(logits, t, ids, dv::kMaxTop));
        want1.push_back(best(logits, t, ids, 1));
      }
      check(same(run_top(*v, form, x_dev, rows, dv::kMaxTop), want16, dv::kMaxTop),
            "a list of " + std::to_string(ids.size()) + " gives the rounded head's top 16" + r);
      check(same(run_top(*v, form, x_dev, rows, 1), want1, 1), "and its argmax" + r);
    }
    cudaFree(x_dev);
  }
  cudaFree(form.device);
  cudaFree(rounded.device);
  cudaFree(h.device);
}

// Equal rows: the smaller token id first, whatever the list's order.
void tie_case() {
  const int32_t cols = 2048;
  const Head h = make_head(cols, 41U, {4321, 17, 2999});
  const auto x = random_x(2, cols, 43U);
  auto *x_dev = upload(x);
  const auto logits = whole_logits(h, x_dev, 2);
  check(logits[4321] == logits[17] && logits[17] == logits[2999], "the twins score alike");
  // Lift the twins to the top: a list of the twins and of rows scoring below them.
  std::vector<int32_t> ids = {4321, 2999, 17};
  for (int32_t id = 0; id < kVocab && ids.size() < 40; ++id) {
    if (id != 4321 && id != 17 && id != 2999 && bf16_value(logits[id]) < bf16_value(logits[17]) &&
        bf16_value(logits[kVocab + id]) < bf16_value(logits[kVocab + 17])) {
      ids.push_back(id);
    }
  }
  const auto v = make(ids);
  const Run r = run_top(*v, h, x_dev, 2, 3);
  check(r.ids[0] == 17 && r.ids[1] == 2999 && r.ids[2] == 4321 && r.ids[3] == 17,
        "ties go to the smaller token id, not the list's order");
  // The whole head's own argmax (the op the MTP head drafted with) over the same rows, the rest at
  // -inf, takes the same twin.
  std::vector<uint16_t> masked(logits.size(), 0xFF80);
  for (int32_t t = 0; t < 2; ++t) {
    for (int32_t id : ids) masked[static_cast<std::size_t>(t) * kVocab + id] = logits[static_cast<std::size_t>(t) * kVocab + id];
  }
  auto *d_masked = upload(masked);
  int32_t *d_pick = nullptr;
  cuda_ok(cudaMalloc(&d_pick, 2 * sizeof(int32_t)), "cudaMalloc pick");
  const ninfer::Tensor all(d_masked, ninfer::DType::BF16, {kVocab, 2, 1, 1});
  ninfer::Tensor picks(d_pick, ninfer::DType::I32, {2, 1, 1, 1});
  ninfer::ops::argmax(all, picks, kVocab, nullptr);
  cuda_ok(cudaDeviceSynchronize(), "sync");
  const auto argmax = download(d_pick, 2);
  check(argmax[0] == r.ids[0] && argmax[1] == r.ids[3], "the whole head's argmax takes the twin top-1 takes: " +
                                                             std::to_string(argmax[0]) + ", " + std::to_string(argmax[1]));
  cudaFree(d_masked);
  cudaFree(d_pick);
  cudaFree(x_dev);
  cudaFree(h.device);
}

// An empty context row never wins, even over rows that score very low.
void empty_rows_case() {
  const int32_t cols = 2048;
  const Head h = make_head(cols, 51U);
  auto x = random_x(1, cols, 53U);
  auto *x_dev = upload(x);
  const auto logits = whole_logits(h, x_dev, 1);
  std::vector<int32_t> all(kVocab);
  std::iota(all.begin(), all.end(), 0);
  // The 16 rows that score lowest.
  std::sort(all.begin(), all.end(), [&](int32_t a, int32_t b) { return bf16_value(logits[a]) < bf16_value(logits[b]); });
  const std::vector<int32_t> ids(all.begin(), all.begin() + dv::kMaxTop);
  const auto v = make(ids);
  const Run r = run_top(*v, h, x_dev, 1, dv::kMaxTop);
  std::vector<int32_t> got = r.ids;
  std::sort(got.begin(), got.end());
  std::vector<int32_t> want = ids;
  std::sort(want.begin(), want.end());
  check(got == want, "the 16 listed rows, however low, and no empty row");
  cudaFree(x_dev);
  cudaFree(h.device);
}

// The id whose whole-head logit is row t's highest among `among`.
int32_t argmax_of(const std::vector<uint16_t> &logits, int32_t t, const std::vector<int32_t> &among) {
  return best(logits, t, among, 1)[0].id;
}

// Committed tokens outside the list become context rows (listed ones do not), oldest out first;
// a prompt's latest 768 do too; past the outside share the whole head, then the list again.
void notes_case() {
  const int32_t cols = 2048;
  const Head h = make_head(cols, 61U);
  const auto x = random_x(1, cols, 63U);
  auto *x_dev = upload(x);
  const auto logits = whole_logits(h, x_dev, 1);
  std::vector<int32_t> all(kVocab);
  std::iota(all.begin(), all.end(), 0);
  const int32_t winner = argmax_of(logits, 0, all);
  // The list: 3,000 ids, the whole head's argmax not among them.
  std::vector<int32_t> ids;
  for (int32_t id = 0; id < kVocab && ids.size() < 3000; ++id) {
    if (id != winner && id % 2 == winner % 2) ids.push_back(id);
  }
  const auto v = make(ids);
  std::vector<int32_t> outside;
  for (int32_t id = 0; id < kVocab; ++id) {
    if (std::find(ids.begin(), ids.end(), id) == ids.end() && id != winner) outside.push_back(id);
  }
  const auto pick = [&] { return run_top(*v, h, x_dev, 1, 1).ids[0]; };
  check(pick() == argmax_of(logits, 0, ids), "before any note, the list's own best");
  // A round of two lanes, three columns: lane 0 commits 2 (a listed token, then `winner`), lane 1
  // commits 1 (listed). The commit reads only each lane's leading `commit` columns.
  const std::vector<int32_t> licensed = {ids[5], winner, outside[0], ids[6], outside[1], outside[2]};
  const std::vector<int32_t> commit = {2, 1};
  auto *d_licensed = upload(licensed);
  auto *d_commit = upload(commit);
  check(dv::note_committed(*v, d_licensed, d_commit, 2, 3, nullptr) == 0, "note_committed runs");
  check(pick() == winner, "a committed token outside the list is drafted next");
  dv::Control c{};
  check(dv::read_control(*v, &c, nullptr) == 0 && c.noted == 1 && c.whole == 0,
        "one context row, only the committed outside token, the mode off (" + std::to_string(c.noted) + ")");
  cudaFree(d_licensed);
  cudaFree(d_commit);
  // A prompt of 2,000 tokens: listed ones, `winner` again, and 900 distinct outside ones (some
  // twice): its latest 768 become rows; the earlier ones are not.
  std::vector<int32_t> prompt;
  for (int32_t i = 0; i < 900; ++i) {
    prompt.push_back(ids[i % 100]);
    prompt.push_back(outside[3 + i]);
    if (i % 10 == 0) prompt.push_back(outside[3 + i]);
  }
  check(dv::note_prompt(*v, prompt.data(), prompt.size(), nullptr) == 0, "note_prompt runs");
  check(dv::read_control(*v, &c, nullptr) == 0 && c.noted == 1 + dv::kPromptRows && c.whole == 0,
        "768 rows more, the mode untouched (" + std::to_string(c.noted) + ")");
  const auto first_kept = std::vector<int32_t>(outside.begin() + 3 + 900 - dv::kPromptRows, outside.begin() + 3 + 900);
  {
    // The rows the list now scores: listed, `winner`, the prompt's latest 768.
    std::vector<int32_t> rows_now(ids);
    rows_now.push_back(winner);
    rows_now.insert(rows_now.end(), first_kept.begin(), first_kept.end());
    const auto want = best(logits, 0, rows_now, dv::kMaxTop);
    check(same(run_top(*v, h, x_dev, 1, dv::kMaxTop), {want}, dv::kMaxTop),
          "the top 16 over the list, the committed row and the prompt's latest 768");
  }
  // Fill past the ring: 300 more outside tokens committed one lane at a time push out the oldest
  // (`winner` first), and their share turns the whole head on.
  std::vector<int32_t> more(outside.begin() + 1000, outside.begin() + 1300);
  auto *d_more = upload(more);
  const std::vector<int32_t> ones(300, 1);
  auto *d_ones = upload(ones);
  check(dv::note_committed(*v, d_more, d_ones, 300, 1, nullptr) == 0, "a round of 300 one-column lanes");
  check(dv::read_control(*v, &c, nullptr) == 0 && c.whole == 1, "300 outside tokens: the whole head");
  check(same(run_top(*v, h, x_dev, 1, dv::kMaxTop), {best(logits, 0, all, dv::kMaxTop)}, dv::kMaxTop),
        "the whole head's top 16, every row");
  // Listed tokens bring the share back down: the list's rows again, `winner` gone from the ring.
  std::vector<int32_t> listed_run(400, ids[7]);
  auto *d_listed = upload(listed_run);
  const std::vector<int32_t> ones400(400, 1);
  auto *d_ones400 = upload(ones400);
  check(dv::note_committed(*v, d_listed, d_ones400, 400, 1, nullptr) == 0, "a round of 400 listed tokens");
  check(dv::read_control(*v, &c, nullptr) == 0 && c.whole == 0, "the share fell: the list again");
  {
    std::vector<int32_t> rows_now(ids);
    // The ring after 1 + 768 + 300 notes of 1,024 rows: the 1,024 newest.
    std::vector<int32_t> noted = {winner};
    noted.insert(noted.end(), first_kept.begin(), first_kept.end());
    noted.insert(noted.end(), more.begin(), more.end());
    rows_now.insert(rows_now.end(), noted.end() - dv::kContextRows, noted.end());
    check(pick() == argmax_of(logits, 0, rows_now), "the oldest rows were replaced first");
  }
  cudaFree(d_more);
  cudaFree(d_ones);
  cudaFree(d_listed);
  cudaFree(d_ones400);
  cudaFree(x_dev);
  cudaFree(h.device);
}

// Without the context rows the list alone is scored: notes leave it as it is, and no whole head.
void list_only_case() {
  const int32_t cols = 2048;
  const Head h = make_head(cols, 81U);
  const auto x = random_x(1, cols, 83U);
  auto *x_dev = upload(x);
  const auto logits = whole_logits(h, x_dev, 1);
  std::vector<int32_t> all(kVocab);
  std::iota(all.begin(), all.end(), 0);
  const int32_t winner = argmax_of(logits, 0, all);
  std::vector<int32_t> ids;
  for (int32_t id = 0; id < kVocab && ids.size() < 3000; ++id) {
    if (id != winner && id % 2 == winner % 2) ids.push_back(id);
  }
  const auto v = make(ids, /*context=*/false);
  check(v->rows() == static_cast<int32_t>(ids.size()), "the list's rows alone");
  const std::vector<int32_t> outside(300, winner);
  auto *d_outside = upload(outside);
  const std::vector<int32_t> ones(300, 1);
  auto *d_ones = upload(ones);
  check(dv::note_committed(*v, d_outside, d_ones, 300, 1, nullptr) == 0, "note_committed runs");
  const std::vector<int32_t> prompt(100, winner);
  check(dv::note_prompt(*v, prompt.data(), prompt.size(), nullptr) == 0, "note_prompt runs");
  dv::Control c{};
  check(dv::read_control(*v, &c, nullptr) == 0 && c.noted == 0 && c.whole == 0, "no row noted, no whole head");
  check(same(run_top(*v, h, x_dev, 1, dv::kMaxTop), {best(logits, 0, ids, dv::kMaxTop)}, dv::kMaxTop),
        "the list's own top 16, the committed outside token never drafted");
  cudaFree(d_outside);
  cudaFree(d_ones);
  cudaFree(x_dev);
  cudaFree(h.device);
}

// Captured once, replayed with other committed tokens: what the eager calls give.
void graph_case() {
  const int32_t cols = 2048;
  const Head h = make_head(cols, 71U);
  const auto x = random_x(3, cols, 73U);
  auto *x_dev = upload(x);
  const auto logits = whole_logits(h, x_dev, 3);
  std::vector<int32_t> ids;
  for (int32_t id = 0; id < 2000; ++id) ids.push_back(id * 3);
  const auto v = make(ids);
  int32_t *d_licensed = upload(std::vector<int32_t>(3, 1));
  int32_t *d_commit = upload(std::vector<int32_t>{1, 1, 1});
  void *d_logits = nullptr;
  int32_t *d_ids = nullptr;
  cuda_ok(cudaMalloc(&d_logits, 3 * kVocab * 2), "cudaMalloc");
  cuda_ok(cudaMalloc(&d_ids, 3 * 4), "cudaMalloc");
  cudaStream_t s;
  cuda_ok(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  cuda_ok(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "begin capture");
  const bool ok = dv::note_committed(*v, d_licensed, d_commit, 3, 1, s) == 0 &&
                  dv::top(*v, h.linear(), x_dev, 3, 1, d_logits, d_ids, nullptr, s) == 0;
  cuda_ok(cudaStreamEndCapture(s, &graph), "end capture");
  check(ok, "both calls capture");
  cuda_ok(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
  // Replay: the three lanes commit three outside tokens, each row's best of the whole head made
  // the lanes' tokens; the drafts are then those tokens.
  std::vector<int32_t> all(kVocab);
  std::iota(all.begin(), all.end(), 0);
  std::vector<int32_t> winners;
  for (int32_t t = 0; t < 3; ++t) winners.push_back(argmax_of(logits, t, all));
  cuda_ok(cudaMemcpy(d_licensed, winners.data(), 12, cudaMemcpyHostToDevice), "stage");
  cuda_ok(cudaGraphLaunch(exec, s), "launch");
  cuda_ok(cudaStreamSynchronize(s), "sync");
  const auto got = download(d_ids, 3);
  check(got == winners, "the replay drafts the committed tokens, as the eager calls would");
  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);
  cudaStreamDestroy(s);
  cudaFree(d_licensed);
  cudaFree(d_commit);
  cudaFree(d_logits);
  cudaFree(d_ids);
  cudaFree(x_dev);
  cudaFree(h.device);
}

void refusal_case() {
  const auto refused = [](const std::vector<int32_t> &ids, const char *needle) {
    const std::string why = dv::refusal(ids.data(), static_cast<uint32_t>(ids.size()), kVocab);
    return why.find(needle) != std::string::npos;
  };
  std::vector<int32_t> fine(dv::kMaxTop);
  std::iota(fine.begin(), fine.end(), 100);
  check(dv::refusal(fine.data(), static_cast<uint32_t>(fine.size()), kVocab).empty(), "16 distinct ids are a list");
  check(refused({}, "no token id"), "an empty list is refused by name");
  check(refused(std::vector<int32_t>(fine.begin(), fine.end() - 1), "fewer than"), "15 ids are too few");
  auto past = fine;
  past[3] = kVocab;
  check(refused(past, "outside"), "an id past the vocabulary");
  auto negative = fine;
  negative[0] = -1;
  check(refused(negative, "outside"), "a negative id");
  auto twice = fine;
  twice[9] = twice[2];
  check(refused(twice, "twice"), "an id twice");
  std::vector<int32_t> most(kVocab - dv::kContextRows + 1);
  std::iota(most.begin(), most.end(), 0);
  check(refused(most, "saves nothing"), "a list that leaves fewer than its context rows out of the head");
}

}  // namespace

// GitHub #833: with k 1 the chance of each row's best is its softmax share of the rows the call
// scored -- the list's, and the context rows filled, never an empty one -- as a host computes it
// from the whole head's logits, within float rounding, stated as the share of such drafts a round
// takes (GitHub #986, mtp_length::taken); the same on every run, bit for bit; and the ids are the
// call's without a chance. A chance beside k 16 is refused by name.
void chance_case(int32_t cols) {
  const std::string at = " (hidden " + std::to_string(cols) + ")";
  const Head h = make_head(cols, 300U + static_cast<uint32_t>(cols));
  for (int32_t rows : {1, 3, 8}) {
    const auto x = random_x(rows, cols, 11U * static_cast<uint32_t>(rows));
    auto *x_dev = upload(x);
    const auto logits = whole_logits(h, x_dev, rows);
    const std::vector<int32_t> ids = list_of(2500, {}, 9U + rows);
    const auto v = make(ids);  // its context rows empty: they score -inf and take no share
    void *scratch = nullptr;
    int32_t *picks = nullptr;
    float *chances = nullptr;
    cuda_ok(cudaMalloc(&scratch, static_cast<std::size_t>(rows) * kVocab * 2), "cudaMalloc logits");
    cuda_ok(cudaMalloc(&picks, static_cast<std::size_t>(rows) * 4), "cudaMalloc picks");
    cuda_ok(cudaMalloc(&chances, static_cast<std::size_t>(rows) * 4), "cudaMalloc chances");
    const auto stated = [&] {
      check(dv::top(*v, h.linear(), x_dev, rows, 1, scratch, picks, nullptr, nullptr, chances) == 0,
            std::string("top with chances runs: ") + ignis::flash_next::fn_last_error());
      cuda_ok(cudaDeviceSynchronize(), "sync");
      return std::make_pair(download(picks, static_cast<std::size_t>(rows)), download(chances, static_cast<std::size_t>(rows)));
    };
    const auto first = stated();
    const auto again = stated();
    const std::string r = " at " + std::to_string(rows) + " rows" + at;
    check(std::memcmp(first.second.data(), again.second.data(), first.second.size() * 4) == 0,
          "the same logits state the same chances, bit for bit" + r);
    const Run plain = run_top(*v, h, x_dev, rows, 1);
    check(first.first == plain.ids, "the picks are the call's without a chance" + r);
    for (int32_t t = 0; t < rows; ++t) {
      double top = -1e30;
      for (int32_t id : ids) top = std::max(top, static_cast<double>(bf16_value(logits[static_cast<std::size_t>(t) * kVocab + id])));
      double sum = 0.0;
      for (int32_t id : ids) sum += std::exp(static_cast<double>(bf16_value(logits[static_cast<std::size_t>(t) * kVocab + id])) - top);
      const double want = ignis::flash_next::mtp_length::taken(static_cast<float>(1.0 / sum));
      const double got = first.second[static_cast<std::size_t>(t)];
      check(std::fabs(got - want) <= 1e-4 * want + 1e-7,
            "row " + std::to_string(t) + "'s chance " + std::to_string(got) + " is the host's share's " + std::to_string(want) + r);
    }
    cudaFree(scratch);
    cudaFree(picks);
    cudaFree(chances);
    cudaFree(x_dev);
  }
  // A dominant row: one listed logit far above the rest states the chance of a share near 1. Row `winner` is
  // every code 1.0 at a large scale against an x of 0.5s, thousands above any other row.
  {
    const int32_t winner = 4242;
    Head big = make_head(cols, 500U + static_cast<uint32_t>(cols));
    const std::size_t scales_at = (static_cast<std::size_t>(kVocab) * cols + 255) / 256 * 256;
    std::fill_n(&big.payload[static_cast<std::size_t>(winner) * cols], cols, uint8_t{0x38});  // e4m3 1.0
    const uint16_t s8 = bf16_bits(8.0F);
    std::memcpy(&big.payload[scales_at + static_cast<std::size_t>(winner) * 2], &s8, 2);
    cudaFree(big.device);
    big.device = upload(big.payload);
    const std::vector<uint16_t> x(static_cast<std::size_t>(cols), bf16_bits(0.5F));
    auto *x_dev = upload(x);
    std::vector<int32_t> ids = list_of(dv::kMaxTop * 4, {winner}, 21U);
    const auto v = make(ids, false);
    const Head &h = big;
    void *scratch = nullptr;
    int32_t *pick = nullptr;
    float *chance = nullptr;
    cuda_ok(cudaMalloc(&scratch, static_cast<std::size_t>(kVocab) * 2), "cudaMalloc logits");
    cuda_ok(cudaMalloc(&pick, 4), "cudaMalloc pick");
    cuda_ok(cudaMalloc(&chance, 4), "cudaMalloc chance");
    check(dv::top(*v, h.linear(), x_dev, 1, 1, scratch, pick, nullptr, nullptr, chance) == 0, "top with a chance runs");
    cuda_ok(cudaDeviceSynchronize(), "sync");
    const float c = download(chance, 1)[0];
    namespace ml = ignis::flash_next::mtp_length;
    check(download(pick, 1)[0] == winner && c >= ml::taken(0.99F) && c <= ml::taken(1.0F),
          "a pick far above its rivals states the chance of a share near 1, not past it: " + std::to_string(c) + at);
    // k 16 states no chance: refused by name.
    int32_t *sixteen = nullptr;
    float *chances16 = nullptr;
    cuda_ok(cudaMalloc(&sixteen, dv::kMaxTop * 4), "cudaMalloc");
    cuda_ok(cudaMalloc(&chances16, dv::kMaxTop * 4), "cudaMalloc");
    const bool refused = dv::top(*v, h.linear(), x_dev, 1, dv::kMaxTop, scratch, sixteen, nullptr, nullptr, chances16) != 0;
    check(refused && std::string(ignis::flash_next::fn_last_error()).find("chance") != std::string::npos,
          "a chance beside k 16 is refused by name" + at);
    cudaFree(scratch);
    cudaFree(pick);
    cudaFree(chance);
    cudaFree(sixteen);
    cudaFree(chances16);
    cudaFree(x_dev);
  }
}

__global__ void uniform_kernel(const ninfer::ops::SamplingConfig *c, int32_t position, int32_t n, float *out) {
  for (int32_t i = 0; i < n; ++i) out[i] = ninfer::ops::sampling_uniform(c[i].seed, position, kIgnisSamplePurposeDraft, 0u);
}

// GitHub #976: the same step where every other lane samples. A greedy lane's pick and chance are the
// step's bit for bit; a sampling lane's q is the host's, over the copy's candidates at their FP8 logits,
// every one of them and no other, its draft the host's draw from that q, its chance stated from the
// square root of the host's share `raw` (GitHub #986, mtp_length::taken).
void drawn_case(const dv::Vocab &v, const Head &h, const uint16_t *x_dev, const std::vector<uint16_t> &logits,
                const std::vector<std::vector<int32_t>> &candidates, const std::vector<int32_t> &best_ids,
                const std::vector<float> &shares, const std::vector<double> &raw, void *scratch, int32_t *picks,
                float *chances, const std::string &at) {
  namespace sc = ignis::flash_next::sampled_chain;
  constexpr int kC = sc::kCandidates;
  constexpr int32_t kRows = 8, kStep = 2, kPosition = 40;
  std::vector<ninfer::ops::SamplingConfig> configs(kRows);
  for (int32_t t = 0; t < kRows; ++t) {
    configs[t].temperature = t % 2 == 0 ? 1.5F : 0.0F;
    configs[t].seed = 976 + t;
  }
  ninfer::DeviceBuffer d_configs(kRows * sizeof(configs[0])), d_uniform(kRows * 4);
  d_configs.copy_from_host(configs.data(), kRows * sizeof(configs[0]));
  auto *positions = upload(std::vector<int32_t>(kRows, kPosition));
  auto *commit = upload(std::vector<int32_t>(kRows, 1));
  const auto *on_device = static_cast<const ninfer::ops::SamplingConfig *>(d_configs.p);
  uniform_kernel<<<1, 1>>>(on_device, kPosition + 1 + kStep + 1, kRows, static_cast<float *>(d_uniform.p));
  const sc::Draws draws = sc::create(kRows, kRows);
  const sc::Rule rule{true, 0.9F, 0.95F};
  const sc::Draw draw = sc::draw(draws, rule, on_device, positions, commit, kRows, 1, false, kStep);
  check(dv::top(v, h.linear(), x_dev, kRows, 1, scratch, picks, nullptr, nullptr, chances, &draw) == 0, "a drawn step runs" + at);
  cuda_ok(cudaDeviceSynchronize(), "sync");
  const auto got = download(picks, kRows);
  const auto stated = download(chances, kRows);
  const auto u = download(static_cast<const float *>(d_uniform.p), kRows);
  const auto q_ids = download(static_cast<const int32_t *>(draws.q_ids->p), static_cast<std::size_t>(kRows) * sc::kWindow * kC);
  const auto q_probs = download(static_cast<const float *>(draws.q_probs->p), static_cast<std::size_t>(kRows) * sc::kWindow * kC);
  for (int32_t t = 0; t < kRows; ++t) {
    const std::string r = "drawn row " + std::to_string(t) + "'s ";
    if (t % 2 != 0) {
      check(got[t] == best_ids[t] && stated[t] == shares[t], r + "greedy lane has the step's pick and chance" + at);
      continue;
    }
    const std::size_t row = (static_cast<std::size_t>(t) * sc::kWindow + kStep) * kC;
    std::vector<int32_t> held;
    float scores[kC], q[kC], off = 0.0F;
    for (int i = 0; i < kC; ++i) {
      const int32_t id = q_ids[row + i];
      if (id >= 0) held.push_back(id);
      scores[i] = id < 0 ? -INFINITY : static_cast<float>(bf16_value(logits[static_cast<std::size_t>(t) * kVocab + id]));
    }
    auto want = candidates[t];
    std::sort(want.begin(), want.end());
    std::sort(held.begin(), held.end());
    check(held == want, r + "candidates are the copy's" + at);
    ignis_drafter_distribution(scores, kC, 1.5F * rule.temperature_factor, rule.top_p, q);
    for (int i = 0; i < kC; ++i) off = std::max(off, std::fabs(q[i] - q_probs[row + i]));
    check(off < 1e-6F, r + "q is the host's" + at);
    check(got[t] == q_ids[row + ignis_draw_draft(q, kC, u[t])], r + "draft is the host's draw" + at);
    const double root = ignis::flash_next::mtp_length::taken(static_cast<float>(std::sqrt(raw[t])));
    check(std::fabs(stated[t] - root) <= 2e-4 * root, r + "chance is stated from the step's square root" + at);
  }
  cudaFree(positions);
  cudaFree(commit);
}

// GitHub #977: a draft step on the four-bit copy (draft_copy.h). Against a host reference made from the
// whole head's logits and the copy as it was made:
//   - the copy: each code is the nearest of its 16 values to the FP8 weight at the row's scale, and the
//     row's squared error is at most that of a step of 0.3 of its root mean square;
//   - the pick is the best, by the head's own BF16 logit and then the smaller id, of the rows the copy
//     ranks first (16 at most, draft_copy.cu's cut), its logit the head's bit for bit;
//   - its chance is its share of those rows' head logits and the others' from the copy;
//   - one row gives at eight what it gives alone, bit for bit, and a graph what the eager call gives.
// 2,500 ids span five slices; 16, the fewest a list holds, are all candidates.
void copy_case(int32_t count) {
  constexpr int32_t cols = dv::kCopyCols;
  constexpr int32_t kRows = 8;
  const std::string at = " (four-bit copy, " + std::to_string(count) + " ids)";
  const Head h = make_head(cols, 700U);
  const std::vector<int32_t> ids = list_of(count, {}, 31U);
  const auto v = make(ids, false);
  std::string error;
  check(dv::add_copy(*v, h.linear(), nullptr, &error) == 0, "the copy is made: " + error + at);
  if (v->copy == nullptr) return;
  check(dv::held_bytes(*v->copy) == dv::copy_bytes(static_cast<uint32_t>(count)) &&
            dv::held_bytes(*v) == dv::device_bytes(static_cast<uint32_t>(count), kVocab, kRows, false) +
                                      dv::copy_bytes(static_cast<uint32_t>(count)),
        "the copy holds the bytes the plan counts" + at);
  const auto codes = download(static_cast<const uint8_t *>(v->copy->codes->p), static_cast<std::size_t>(count) * cols / 2);
  const auto scales = download(static_cast<const float *>(v->copy->scales->p), static_cast<std::size_t>(count));
  const auto code = [&](int32_t j, int32_t c) {
    return (codes[static_cast<std::size_t>(j) * cols / 2 + c / 2] >> (4 * (c & 1))) & 15;
  };
  const std::size_t scales_at = (static_cast<std::size_t>(kVocab) * cols + 255) / 256 * 256;
  const auto weight = [&](int32_t id, int32_t c) {  // E4M3, without the row's scale
    const uint8_t b = h.payload[static_cast<std::size_t>(id) * cols + c];
    const int e = (b >> 3) & 15, m = b & 7;
    const double a = e == 0 ? std::ldexp(m / 8.0, -6) : std::ldexp(1.0 + m / 8.0, e - 7);
    return (b & 0x80) != 0 ? -a : a;
  };
  int wrong = 0, coarse = 0;
  for (int32_t j = 0; j < count; ++j) {
    uint16_t s16;
    std::memcpy(&s16, &h.payload[scales_at + static_cast<std::size_t>(ids[j]) * 2], 2);
    const double s = scales[j] / static_cast<double>(bf16_value(s16));  // the step on the E4M3 values
    double square = 0.0, left = 0.0, plain = 0.0;
    for (int32_t c = 0; c < cols; ++c) square += weight(ids[j], c) * weight(ids[j], c);
    const double step = 0.3 * std::sqrt(square / cols);
    const auto on = [](double w, double q) { return std::min(std::max(std::floor(w / q), -8.0), 7.0) + 0.5; };
    for (int32_t c = 0; c < cols; ++c) {
      const double w = weight(ids[j], c);
      const double e = w - (code(j, c) - 7.5) * s;
      left += e * e;
      const double p = w - on(w, step) * step;
      plain += p * p;
      // The scale is refit after the codes are chosen, so a code may miss the nearest by a little.
      wrong += std::fabs(on(w, s) - (code(j, c) - 7.5)) > 1.0;
    }
    coarse += left > plain * 1.001;
  }
  check(wrong == 0, std::to_string(wrong) + " codes are not their weight's" + at);
  check(coarse == 0, std::to_string(coarse) + " rows are coarser than a fixed step's" + at);

  const auto x = random_x(kRows, cols, 77U);
  auto *x_dev = upload(x);
  const auto logits = whole_logits(h, x_dev, kRows);
  void *scratch = nullptr;
  int32_t *picks = nullptr;
  uint16_t *values = nullptr;
  float *chances = nullptr;
  cuda_ok(cudaMalloc(&scratch, static_cast<std::size_t>(kRows) * kVocab * 2), "cudaMalloc logits");
  cuda_ok(cudaMalloc(&picks, kRows * 4), "cudaMalloc picks");
  cuda_ok(cudaMalloc(&values, kRows * 2), "cudaMalloc values");
  cuda_ok(cudaMalloc(&chances, kRows * 4), "cudaMalloc chances");
  struct Out {
    std::vector<int32_t> ids;
    std::vector<uint16_t> values;
    std::vector<float> chances;
    bool operator==(const Out &o) const {
      return ids == o.ids && values == o.values && std::memcmp(chances.data(), o.chances.data(), chances.size() * 4) == 0;
    }
  };
  const auto clear = [&] {
    cuda_ok(cudaMemset(picks, 0xFF, kRows * 4), "clear");
    cuda_ok(cudaMemset(values, 0xFF, kRows * 2), "clear");
    cuda_ok(cudaMemset(chances, 0xFF, kRows * 4), "clear");
  };
  const auto read = [&](int32_t rows) {
    cuda_ok(cudaDeviceSynchronize(), "sync");
    return Out{download(picks, rows), download(values, rows), download(chances, rows)};
  };
  const auto run = [&](const uint16_t *from, int32_t rows) {
    clear();
    check(dv::top(*v, h.linear(), from, rows, 1, scratch, picks, values, nullptr, chances) == 0,
          std::string("a step on the copy runs: ") + ignis::flash_next::fn_last_error() + at);
    return read(rows);
  };
  const Out all = run(x_dev, kRows);
  std::vector<std::vector<int32_t>> candidates_of;
  std::vector<double> raw;
  for (int32_t t = 0; t < kRows; ++t) {
    const std::string r = "row " + std::to_string(t) + "'s ";
    std::vector<std::pair<double, int32_t>> screen;
    for (int32_t j = 0; j < count; ++j) {
      double sum = 0.0;
      for (int32_t c = 0; c < cols; ++c) sum += (code(j, c) - 7.5) * static_cast<double>(bf16_value(x[static_cast<std::size_t>(t) * cols + c]));
      screen.push_back({-sum * scales[j], j});
    }
    std::sort(screen.begin(), screen.end());
    const auto head_logit = [&](int32_t j) { return logits[static_cast<std::size_t>(t) * kVocab + ids[j]]; };
    // The candidates: of every slice's 4 best (slice s the list's rows s, s + slices, ...), those within
    // the widest of 12 halvings of a reach of 32 that takes at most 16.
    const int32_t slices = (count + 511) / 512;
    std::vector<int32_t> taken(static_cast<std::size_t>(slices), 0);
    std::vector<int32_t> kept;  // places in `screen`
    for (int32_t i = 0; i < count; ++i) {
      if (taken[static_cast<std::size_t>(screen[i].second % slices)]++ < 4) kept.push_back(i);
    }
    const auto within = [&](double reach) {
      return std::count_if(kept.begin(), kept.end(), [&](int32_t i) { return -screen[i].first >= -screen[0].first - reach; });
    };
    double reach = 0.0;
    for (double half = 16.0; half >= 32.0 / 4096.0; half *= 0.5) {
      if (within(reach + half) <= dv::kCandidates) reach += half;
    }
    std::vector<int32_t> candidates;
    std::vector<bool> exact(static_cast<std::size_t>(count), false);
    for (int32_t i : kept) {
      if (-screen[i].first < -screen[0].first - reach) continue;
      exact[static_cast<std::size_t>(i)] = true;
      candidates.push_back(ids[screen[i].second]);
    }
    const Pick want = best(logits, t, candidates, 1)[0];
    candidates_of.push_back(candidates);
    check(all.ids[t] == want.id && all.values[t] == want.value, r + "pick is the head's best of the copy's candidates" + at);
    const double top = bf16_value(want.value);
    double mass = 0.0;
    for (int32_t i = 0; i < count; ++i) {
      mass += std::exp((exact[static_cast<std::size_t>(i)] ? static_cast<double>(bf16_value(head_logit(screen[i].second))) : -screen[i].first) - top);
    }
    raw.push_back(1.0 / mass);
    const double stated = ignis::flash_next::mtp_length::taken(static_cast<float>(1.0 / mass));
    check(std::fabs(all.chances[t] - stated) <= 2e-4 * stated,
          r + "chance " + std::to_string(all.chances[t]) + " is the host's share's " + std::to_string(stated) + at);
    const Out alone = run(x_dev + static_cast<std::size_t>(t) * cols, 1);
    check(alone == Out{{all.ids[t]}, {all.values[t]}, {all.chances[t]}}, r + "step alone is its step at eight rows" + at);
  }
  drawn_case(*v, h, x_dev, logits, candidates_of, all.ids, all.chances, raw, scratch, picks, chances, at);
  cudaStream_t stream = nullptr;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  cuda_ok(cudaStreamCreate(&stream), "cudaStreamCreate");
  cuda_ok(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
  check(dv::top(*v, h.linear(), x_dev, kRows, 1, scratch, picks, values, stream, chances) == 0, "the step captures" + at);
  cuda_ok(cudaStreamEndCapture(stream, &graph), "end capture");
  cuda_ok(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
  clear();
  cuda_ok(cudaGraphLaunch(exec, stream), "launch");
  cuda_ok(cudaStreamSynchronize(stream), "sync");
  check(read(kRows) == all, "a graph gives what the eager call gives" + at);
  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);
  cudaStreamDestroy(stream);
  for (void *p : {scratch, static_cast<void *>(picks), static_cast<void *>(values), static_cast<void *>(chances),
                  static_cast<void *>(x_dev), h.device}) {
    cudaFree(p);
  }
}

// GitHub #977: a list with context rows, and a head of another width, take no copy.
void copy_refusal_case() {
  const std::vector<int32_t> ids = list_of(2500, {}, 3U);
  const Head h = make_head(dv::kCopyCols, 701U), wide = make_head(2560, 702U);
  std::string error;
  check(dv::add_copy(*make(ids), h.linear(), nullptr, &error) != 0 && error.find("context") != std::string::npos,
        "a list with context rows takes no copy: " + error);
  check(dv::add_copy(*make(ids, false), wide.linear(), nullptr, &error) != 0 && error.find("2048") != std::string::npos,
        "a head of 2,560 columns takes no copy: " + error);
  check(!dv::copy_fits(wide.linear(), 2500) && !dv::copy_fits(h.linear(), kVocab / 2 + 1) && dv::copy_fits(h.linear(), 2500),
        "the copy is for a 2,048-column head and at most half its rows");
  cudaFree(h.device);
  cudaFree(wide.device);
}

int main() {
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
    std::fprintf(stderr, "FATAL: no CUDA device\n");
    return EXIT_FAILURE;
  }
  cuda_ok(cudaSetDevice(0), "cudaSetDevice");
  if (ignis_fp8_linear_prepare() != 0) {
    std::fprintf(stderr, "FATAL: ignis_fp8_linear_prepare: %s\n", ignis_fp8_linear_last_error());
    return EXIT_FAILURE;
  }
  refusal_case();
  subset_case(2048);  // Qwen4-35B-A3B
  subset_case(2560);  // Flash-Next
  six_bit_case(2048);  // Qwen4-35B-A3B, GitHub #881
  tie_case();
  empty_rows_case();
  notes_case();
  list_only_case();
  graph_case();
  chance_case(2048);  // Qwen4-35B-A3B
  chance_case(2560);  // Flash-Next's width (its head scores no list; the op is the same)
  copy_case(2500);  // GitHub #977
  copy_case(dv::kMaxTop);
  copy_refusal_case();
  if (g_failed != 0) {
    std::fprintf(stderr, "flash_next draft_vocab: %d check(s) failed\n", g_failed);
    return EXIT_FAILURE;
  }
  std::printf("flash_next draft_vocab: all checks passed\n");
  return EXIT_SUCCESS;
}
