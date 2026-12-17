// GitHub #564 (spec #555, ADR 0087): the MTP head's combine (kernel/src/flash_next/mtp.cu) takes an
// image's vision rows -- OURS, not vendored; the reference has no MTP head, so the rule is ours.
//
// An entry whose next token is an image placeholder embeds the vision row the trunk took for that
// placeholder, not the placeholder id's row:
// - with runs of columns over their rows, combine's input X equals, bit for bit and in every row,
//   the combine of the same stacks over tokens whose embedding rows are those columns -- two runs,
//   as a pool page's end splits them, from a VRAM page and from a page in mapped host memory (the
//   host residency's pool), read in place;
// - every row no run names is the plain call's, bit for bit;
// - without the runs every placeholder row is another X (the placeholder id's row), so the first
//   check can fail.
// Synthetic BF16 weights at the model's widths (flash_next_test_geometry.h); the projections' numerics
// are fn_linear's own test's, the columns' copy into every stream fn_embed_columns'
// (test_flash_next_embed_head.cu).
//
// GitHub #833: the chain's stop (mtp::chain_decide, append_drafts' `go`): the rule's answers worked by
// hand, a stopped lane's hand-back, and a commit graph's conditional step run only where a lane goes on.
// GitHub #986: one lane and several, a round priced by its rows (mtp_length.h, whose price and corrected
// chance hold worked values).
//
// GPU test (ADR 0006): no SKIP_RETURN_CODE, a missing device fails.

#include "flash_next/embed_head.h"
#include "flash_next/mtp.h"

#include "flash_next_test_geometry.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

namespace fnx = ignis::flash_next;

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
  const uint32_t rounding = 0x7FFFU + ((u >> 16) & 1U);
  return static_cast<uint16_t>((u + rounding) >> 16);
}

template <typename T>
T *upload(const std::vector<T> &host) {
  T *dev = nullptr;
  cuda_ok(cudaMalloc(&dev, host.size() * sizeof(T)), "cudaMalloc");
  cuda_ok(cudaMemcpy(dev, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
  return dev;
}

constexpr int32_t kVocab = 1000, kHidden = test_geometry::kHidden, kStreams = 4;
constexpr int32_t kPlaceholder = 999;
constexpr std::size_t kRowElems = static_cast<std::size_t>(kStreams) * kHidden;

fnx::Geometry geometry() {
  fnx::Geometry g;
  g.vocab = kVocab;
  g.hidden = kHidden;
  g.streams = kStreams;
  g.rms_norm_eps = 1e-6F;
  return g;
}

std::vector<uint16_t> random(uint32_t &seed, std::size_t n, float scale) {
  std::vector<uint16_t> v(n);
  for (auto &x : v) x = bf16_bits((static_cast<float>(lcg(seed) >> 8) / 16777216.0F * 2.0F - 1.0F) * scale);
  return v;
}

// The head's combine weights and the token embedding, BF16, and one set of stacks.
struct Head {
  fnx::Geometry g = geometry();
  std::vector<uint16_t> table;  // embed_tokens [vocab][hidden]
  fnx::Linear embed;
  fnx::MtpWeights w;
  std::vector<uint16_t> stacks;  // [rows][streams * hidden]
};

Head make_head(int32_t rows) {
  uint32_t seed = 41U;
  Head h;
  h.table = random(seed, static_cast<std::size_t>(kVocab) * kHidden, 0.5F);
  h.embed = {upload(h.table), kVocab, kHidden, fnx::WeightFormat::Bf16};
  h.w.fc_embedding = {upload(random(seed, static_cast<std::size_t>(kHidden) * kHidden, 0.02F)), kHidden, kHidden,
                      fnx::WeightFormat::Bf16};
  h.w.fc_hidden = {upload(random(seed, static_cast<std::size_t>(kHidden) * kHidden, 0.02F)), kHidden, kHidden,
                   fnx::WeightFormat::Bf16};
  h.w.norm_embedding = upload(random(seed, kHidden, 0.1F));
  h.w.norm_hidden = upload(random(seed, kRowElems, 0.1F));
  h.stacks = random(seed, static_cast<std::size_t>(rows) * kRowElems, 2.0F);
  return h;
}

// X for `tokens` over the head's stacks, with `media`'s runs (or none).
std::vector<uint16_t> combine(const Head &h, const std::vector<int32_t> &tokens, const std::vector<fnx::MediaRun> *media,
                              const std::string &label) {
  const auto rows = static_cast<int32_t>(tokens.size());
  auto *d_residual = upload(h.stacks);
  auto *d_tokens = upload(tokens);
  fnx::mtp::Buffers b;
  b.residual = d_residual;
  fnx::Batch batch;
  batch.lanes = 1;
  batch.tokens = rows;
  ninfer::DeviceArena scratch(16u << 20);
  check(fnx::mtp::combine(h.g, h.w, h.embed, d_tokens, batch, b, scratch, nullptr, media) == 0,
        label + ": runs: " + fnx::fn_last_error());
  cuda_ok(cudaDeviceSynchronize(), "sync");
  std::vector<uint16_t> x(static_cast<std::size_t>(rows) * kRowElems);
  cuda_ok(cudaMemcpy(x.data(), d_residual, x.size() * 2, cudaMemcpyDeviceToHost), "download");
  cudaFree(d_residual);
  cudaFree(d_tokens);
  return x;
}

bool same_row(const std::vector<uint16_t> &a, const std::vector<uint16_t> &b, std::size_t row) {
  return std::memcmp(&a[row * kRowElems], &b[row * kRowElems], kRowElems * 2) == 0;
}

// A pool page's columns, in a VRAM buffer or in mapped host memory, as the device pointer the
// program reads in place.
struct Page {
  const uint16_t *device = nullptr;
  void *host = nullptr;

  Page(const std::vector<uint16_t> &columns, bool mapped) {
    if (mapped) {
      cuda_ok(cudaHostAlloc(&host, columns.size() * 2, cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc");
      std::memcpy(host, columns.data(), columns.size() * 2);
      void *d = nullptr;
      cuda_ok(cudaHostGetDevicePointer(&d, host, 0), "cudaHostGetDevicePointer");
      device = static_cast<const uint16_t *>(d);
    } else {
      device = upload(columns);
    }
  }
  ~Page() {
    if (host != nullptr) {
      cudaFreeHost(host);
    } else {
      cudaFree(const_cast<uint16_t *>(device));
    }
  }
  Page(const Page &) = delete;
  Page &operator=(const Page &) = delete;
};

void media_case(bool mapped) {
  const std::string label = mapped ? "the head's media rows (mapped host pages)" : "the head's media rows (VRAM pages)";
  // Entries 1, 2, 4 and 6 have an image placeholder next; the reference names the ids whose
  // embedding rows the columns are.
  const std::vector<int32_t> placed = {5, kPlaceholder, kPlaceholder, 17, kPlaceholder, 23, kPlaceholder};
  const std::vector<int32_t> stand_in = {5, 101, 202, 17, 303, 23, 404};
  const std::vector<int32_t> media_rows = {1, 2, 4, 6};
  const auto rows = static_cast<int32_t>(placed.size());
  const Head h = make_head(rows);
  const auto column_of = [&](int32_t id) {
    return std::vector<uint16_t>(h.table.begin() + static_cast<std::ptrdiff_t>(id) * kHidden,
                                 h.table.begin() + static_cast<std::ptrdiff_t>(id + 1) * kHidden);
  };
  // Two pages, a page's end between the second and third column: the first holds an unrelated
  // column before the run's two, the second the run's last two.
  std::vector<uint16_t> first_page;
  for (const int32_t id : {7, 101, 202}) {
    const auto c = column_of(id);
    first_page.insert(first_page.end(), c.begin(), c.end());
  }
  std::vector<uint16_t> second_page;
  for (const int32_t id : {303, 404}) {
    const auto c = column_of(id);
    second_page.insert(second_page.end(), c.begin(), c.end());
  }
  const Page page_a(first_page, mapped);
  const Page page_b(second_page, mapped);
  auto *d_rows = upload(media_rows);
  const std::vector<fnx::MediaRun> runs = {
      {page_a.device + kHidden, d_rows, 2},
      {page_b.device, d_rows + 2, 2},
  };

  const auto reference = combine(h, stand_in, nullptr, label + " (the stand-in ids)");
  const auto with_columns = combine(h, placed, &runs, label);
  const auto without = combine(h, placed, nullptr, label + " (no runs)");
  for (int32_t r = 0; r < rows; ++r) {
    check(same_row(with_columns, reference, static_cast<std::size_t>(r)),
          label + ": entry " + std::to_string(r) + " is not, bit for bit, the entry of the id its column is the row of");
  }
  for (int32_t r = 0; r < rows; ++r) {
    const bool named = r == 1 || r == 2 || r == 4 || r == 6;
    if (named) {
      check(!same_row(with_columns, without, static_cast<std::size_t>(r)),
            label + ": entry " + std::to_string(r) + " is the placeholder id's with its column too");
    } else {
      check(same_row(with_columns, without, static_cast<std::size_t>(r)),
            label + ": entry " + std::to_string(r) + ", which no run names, moved");
    }
  }
  cudaFree(d_rows);
}

// GitHub #833, #986: the chain's stop. chain_decide's answers are the rule's, worked by hand in float
// below at the prototype's costs (a row 0.2, past 8 rows 2.3 and 0.07 a row, a step 0.073): the lanes go
// on together while a longer window, each lane's later drafts taken as often as its last, commits more
// tokens a unit of the round's price than the best window they hold. One lane after 0.9: 1.9 / 1.2 =
// 1.583 held, 2.71 / 1.473 = 1.840 at two drafts, on; after 0.3: 1.083 held, falling, stops; after 0.9
// and 0.3: windows 1 and 2 held at 1.493 and 1.473, three at 1.289, stops; within 2 rows, stops. Two
// lanes after 0.9 and 0.3: 3.2 / 1.6 = 2.0 held, 1.978 at two drafts, and past 8 rows 1.715 to 1.847,
// both stop; after 0.95 each, 2.438 held, 2.752 at two, both on. Two lanes after three drafts of 0.9: 2.702
// held at 8 rows, 2.544 at 10, 2.731 at 12 rows, on, and within 8 rows they stop. Four lanes after 0.85:
// 3.083 held at 8 rows, 3.203 at 12, on, and within 8 rows they stop. The arm's threshold rule at 0.35
// goes on after 0.6 and stops after 0.3, a lane at a time. A lane that stops hands -1 and 0 past its
// drafts, keeps stopping, and appends nothing; a commit graph's conditional runs its body only where a
// lane goes on, and the eager calls hand on what the graph does. The price and the corrected chance
// hold the worked values crates/core/src/draft_length.rs holds their twins to.
std::vector<int32_t> decided(const fnx::mtp::MtpChain &rule, const std::vector<float> &chances, int32_t lanes,
                             int32_t width, int32_t drafted, std::vector<int32_t> &drafts, std::vector<float> &out,
                             int32_t *d_go) {
  float *d_chances = nullptr;
  int32_t *d_drafts = nullptr;
  cuda_ok(cudaMalloc(&d_chances, chances.size() * 4), "cudaMalloc chances");
  cuda_ok(cudaMalloc(&d_drafts, drafts.size() * 4), "cudaMalloc drafts");
  cuda_ok(cudaMemcpy(d_chances, chances.data(), chances.size() * 4, cudaMemcpyHostToDevice), "upload chances");
  cuda_ok(cudaMemcpy(d_drafts, drafts.data(), drafts.size() * 4, cudaMemcpyHostToDevice), "upload drafts");
  check(fnx::mtp::chain_decide(rule, d_chances, lanes, width, drafted, d_go, d_drafts, d_chances, 0, false, nullptr) == 0,
        "chain_decide runs");
  cuda_ok(cudaDeviceSynchronize(), "sync");
  std::vector<int32_t> go(static_cast<std::size_t>(lanes));
  out.assign(chances.size(), -1.0F);
  cuda_ok(cudaMemcpy(go.data(), d_go, go.size() * 4, cudaMemcpyDeviceToHost), "download go");
  cuda_ok(cudaMemcpy(drafts.data(), d_drafts, drafts.size() * 4, cudaMemcpyDeviceToHost), "download drafts");
  cuda_ok(cudaMemcpy(out.data(), d_chances, out.size() * 4, cudaMemcpyDeviceToHost), "download chances");
  cudaFree(d_chances);
  cudaFree(d_drafts);
  return go;
}

__global__ void mark_kernel(int32_t *flag) { *flag += 1; }

void price_case() {
  namespace ml = fnx::mtp_length;
  const ml::Price price{0.2F, 2.3F, 0.07F, 0.073F};
  const struct {
    int32_t rows, steps;
    float want;
  } rounds[] = {{1, 0, 1.0F},   {2, 0, 1.2F},        {8, 0, 2.4F},   {9, 0, 2.93F},
                {4, 2, 1.746F}, {12, 1, 3.2129998F}, {16, 6, 3.858F}, {32, 6, 4.978F}};
  for (const auto &r : rounds) {
    check(ml::round_price(price, r.rows, r.steps) == r.want,
          "a round of " + std::to_string(r.rows) + " rows after " + std::to_string(r.steps) + " steps costs " +
              std::to_string(r.want) + ": " + std::to_string(ml::round_price(price, r.rows, r.steps)));
  }
  const auto taken = [](double c) {
    const double x = std::min(std::max(c, static_cast<double>(1e-4F)), static_cast<double>(0.9995F));
    return 1.0 / (1.0 + std::exp(1.1 - 0.55 * std::log(x / (1.0 - x))));
  };
  for (const float c : {1e-6F, 1e-4F, 0.02F, 0.5F, 0.95F, 0.9995F, 1.0F}) {
    check(std::fabs(ml::taken(c) - taken(c)) <= 1e-6, "a chance of " + std::to_string(c) + " states " +
                                                            std::to_string(ml::taken(c)));
  }
  check(std::fabs(ml::taken(0.95F) - 0.62701) < 1e-4 && std::fabs(ml::taken(0.5F) - 0.24974) < 1e-4 &&
            std::fabs(ml::taken(1.0F) - 0.95607) < 1e-4 && ml::taken(0.0F) == 0.0F,
        "taken: 0.95 states 0.627, 0.5 0.250, 1 0.956, 0 none");
}

void chain_case() {
  const fnx::mtp::MtpChain costs{0.2F, 0.073F, 0.0F, 2.3F, 0.07F, 0};
  int32_t *d_go = nullptr;
  cuda_ok(cudaMalloc(&d_go, 4 * 4), "cudaMalloc go");
  std::vector<float> out;
  const auto one = [&](const fnx::mtp::MtpChain &rule, std::vector<float> chances, int32_t drafted, int32_t before) {
    std::vector<int32_t> drafts{1, 2, 3, 4, 5, 6, 7};
    cuda_ok(cudaMemcpy(d_go, &before, 4, cudaMemcpyHostToDevice), "go");
    chances.resize(7, 0.0F);
    const auto go = decided(rule, chances, 1, 7, drafted, drafts, out, d_go);
    return std::make_pair(go[0], drafts);
  };
  check(one(costs, {0.9F}, 1, 1).first == 1, "one lane after 0.9 goes on");
  check(one(costs, {0.3F}, 1, 1).first == 0, "one lane after 0.3 stops");
  const auto [stopped, kept] = one(costs, {0.9F, 0.3F}, 2, 1);
  check(stopped == 0 && kept == std::vector<int32_t>{1, 2, -1, -1, -1, -1, -1}, "after 0.9 and 0.3 it stops, its two drafts kept");
  check(out[1] == 0.3F && out[2] == 0.0F && out[6] == 0.0F, "and chance 0 past them, the rest kept");
  check(one(costs, {0.99F, 0.99F}, 2, 0).first == 0, "a lane stopped before stays stopped, however sure its drafts");
  fnx::mtp::MtpChain two_rows = costs;
  two_rows.rows = 2;
  check(one(two_rows, {0.9F}, 1, 1).first == 0, "within 2 rows a lane after one draft stops");
  // Lanes together.
  cuda_ok(cudaMemcpy(d_go, std::vector<int32_t>{1, 1, 1, 1}.data(), 16, cudaMemcpyHostToDevice), "go");
  std::vector<int32_t> drafts{11, 12, 13, 14, 15, 16, 17, 21, 22, 23, 24, 25, 26, 27};
  auto go = decided(costs, {0.9F, 0, 0, 0, 0, 0, 0, 0.3F, 0, 0, 0, 0, 0, 0}, 2, 7, 1, drafts, out, d_go);
  check(go == std::vector<int32_t>{0, 0}, "two lanes after 0.9 and 0.3 stop together");
  check(drafts == std::vector<int32_t>{11, -1, -1, -1, -1, -1, -1, 21, -1, -1, -1, -1, -1, -1}, "each hands its draft");
  drafts = {11, 12, 13, 14, 15, 16, 17, 21, 22, 23, 24, 25, 26, 27};
  go = decided(costs, {0.95F, 0, 0, 0, 0, 0, 0, 0.95F, 0, 0, 0, 0, 0, 0}, 2, 7, 1, drafts, out, d_go);
  check(go == std::vector<int32_t>{1, 1}, "two lanes after 0.95 each go on together");
  const std::vector<float> sure{0.9F, 0.9F, 0.9F, 0, 0, 0, 0, 0.9F, 0.9F, 0.9F, 0, 0, 0, 0};
  go = decided(costs, sure, 2, 7, 3, drafts, out, d_go);
  check(go == std::vector<int32_t>{1, 1}, "two lanes after three drafts of 0.9 go on past 8 rows, priced there");
  fnx::mtp::MtpChain eight = costs;
  eight.rows = 8;
  cuda_ok(cudaMemcpy(d_go, std::vector<int32_t>{1, 1}.data(), 8, cudaMemcpyHostToDevice), "go");
  go = decided(eight, sure, 2, 7, 3, drafts, out, d_go);
  check(go == std::vector<int32_t>{0, 0}, "within 8 rows they stop");
  std::vector<int32_t> four(28, 9);
  std::vector<float> sure4(28, 0.0F);
  for (int32_t l = 0; l < 4; ++l) sure4[static_cast<std::size_t>(l) * 7] = 0.85F;
  cuda_ok(cudaMemcpy(d_go, std::vector<int32_t>{1, 1, 1, 1}.data(), 16, cudaMemcpyHostToDevice), "go");
  check(decided(costs, sure4, 4, 7, 1, four, out, d_go) == std::vector<int32_t>{1, 1, 1, 1},
        "four lanes after 0.85 go on past 8 rows");
  check(decided(eight, sure4, 4, 7, 1, four, out, d_go) == std::vector<int32_t>{0, 0, 0, 0}, "within 8 rows they stop");
  // The arm: a threshold rule on the joint chance, at 0.35, a lane at a time.
  const fnx::mtp::MtpChain cut{0.0F, 0.0F, 0.35F};
  drafts = {11, 12, 21, 22};
  go = decided(cut, {0.6F, 0.0F, 0.3F, 0.0F}, 2, 2, 1, drafts, out, d_go);
  check(go == std::vector<int32_t>{1, 0}, "the threshold rule: 0.6 goes on, 0.3 stops");
  // append_drafts skips a stopped lane.
  {
    int32_t *d_tokens = nullptr, *d_drafts = nullptr;
    float *d_chain = nullptr, *d_out = nullptr;
    cuda_ok(cudaMalloc(&d_tokens, 8), "cudaMalloc");
    cuda_ok(cudaMalloc(&d_drafts, 6 * 4), "cudaMalloc");
    cuda_ok(cudaMalloc(&d_chain, 8), "cudaMalloc");
    cuda_ok(cudaMalloc(&d_out, 6 * 4), "cudaMalloc");
    const std::vector<int32_t> tokens{30, 40}, before{11, 12, -1, 21, 22, -1};
    const std::vector<float> chain{0.5F, 0.6F}, zero(6, 0.0F);
    cuda_ok(cudaMemcpy(d_tokens, tokens.data(), 8, cudaMemcpyHostToDevice), "upload");
    cuda_ok(cudaMemcpy(d_drafts, before.data(), 24, cudaMemcpyHostToDevice), "upload");
    cuda_ok(cudaMemcpy(d_chain, chain.data(), 8, cudaMemcpyHostToDevice), "upload");
    cuda_ok(cudaMemcpy(d_out, zero.data(), 24, cudaMemcpyHostToDevice), "upload");
    cuda_ok(cudaMemcpy(d_go, std::vector<int32_t>{0, 1}.data(), 8, cudaMemcpyHostToDevice), "go");
    check(fnx::mtp::append_drafts(d_tokens, 2, 3, 2, d_drafts, nullptr, d_chain, d_out, d_go) == 0, "append runs");
    std::vector<int32_t> after(6);
    cuda_ok(cudaMemcpy(after.data(), d_drafts, 24, cudaMemcpyDeviceToHost), "download");
    check(after == std::vector<int32_t>{11, 12, -1, 21, 22, 40}, "only the lane that went on appends its draft");
    cudaFree(d_tokens);
    cudaFree(d_drafts);
    cudaFree(d_chain);
    cudaFree(d_out);
  }
  // A graph: the decision, then a conditional node whose body marks a flag, captured as the commit does.
  for (const float first : {0.9F, 0.3F}) {
    cudaStream_t stream = nullptr, side = nullptr;
    cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    cuda_ok(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking), "side");
    float *d_chances = nullptr;
    int32_t *d_drafts = nullptr, *d_flag = nullptr;
    cuda_ok(cudaMalloc(&d_chances, 3 * 4), "cudaMalloc");
    cuda_ok(cudaMalloc(&d_drafts, 3 * 4), "cudaMalloc");
    cuda_ok(cudaMalloc(&d_flag, 4), "cudaMalloc");
    cuda_ok(cudaMemcpy(d_chances, std::vector<float>{first, 0.0F, 0.0F}.data(), 12, cudaMemcpyHostToDevice), "upload");
    cuda_ok(cudaMemcpy(d_drafts, std::vector<int32_t>{5, 6, 7}.data(), 12, cudaMemcpyHostToDevice), "upload");
    cuda_ok(cudaMemset(d_flag, 0, 4), "memset");
    cudaGraph_t graph = nullptr, body = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    cudaGraphConditionalHandle handle = 0;
    const cudaGraphNode_t *deps = nullptr;
    const cudaGraphEdgeData *edges = nullptr;
    std::size_t count = 0;
    cudaGraphNodeParams params{};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.type = cudaGraphCondTypeIf;
    params.conditional.size = 1;
    cudaGraphNode_t node = nullptr;
    bool ok = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess &&
              cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph) == cudaSuccess &&
              cudaGraphConditionalHandleCreate(&handle, graph, 0, cudaGraphCondAssignDefault) == cudaSuccess;
    ok = ok && fnx::mtp::chain_decide(costs, d_chances, 1, 3, 1, d_go, d_drafts, d_chances, handle, true, stream) == 0;
    params.conditional.handle = handle;
    ok = ok && cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph, &deps, &edges, &count) == cudaSuccess &&
         cudaGraphAddNode(&node, graph, deps, edges, count, &params) == cudaSuccess &&
         cudaStreamUpdateCaptureDependencies(stream, &node, nullptr, 1, cudaStreamSetCaptureDependencies) == cudaSuccess &&
         cudaStreamBeginCaptureToGraph(side, params.conditional.phGraph_out[0], nullptr, nullptr, 0,
                                       cudaStreamCaptureModeThreadLocal) == cudaSuccess;
    if (ok) mark_kernel<<<1, 1, 0, side>>>(d_flag);
    ok = ok && cudaStreamEndCapture(side, &body) == cudaSuccess;
    cudaGraph_t top = nullptr;
    ok = cudaStreamEndCapture(stream, &top) == cudaSuccess && ok;
    ok = ok && cudaGraphInstantiate(&exec, top, 0) == cudaSuccess;
    check(ok, std::string("the decision and its conditional step capture: ") + cudaGetErrorString(cudaGetLastError()));
    for (int replay = 0; ok && replay < 2; ++replay) cuda_ok(cudaGraphLaunch(exec, stream), "launch");
    cuda_ok(cudaStreamSynchronize(stream), "sync");
    int32_t flag = -1;
    cuda_ok(cudaMemcpy(&flag, d_flag, 4, cudaMemcpyDeviceToHost), "download");
    check(flag == (first == 0.9F ? 2 : 0),
          "the step ran on each replay where the lane went on and never where it stopped: " + std::to_string(flag));
    if (exec != nullptr) cudaGraphExecDestroy(exec);
    if (top != nullptr) cudaGraphDestroy(top);
    cudaFree(d_chances);
    cudaFree(d_drafts);
    cudaFree(d_flag);
    cudaStreamDestroy(stream);
    cudaStreamDestroy(side);
  }
  cudaFree(d_go);
}

}  // namespace

int main() {
  int devices = 0;
  cuda_ok(cudaGetDeviceCount(&devices), "cudaGetDeviceCount");
  if (devices == 0) {
    std::fprintf(stderr, "FATAL: no CUDA device\n");
    return 1;
  }
  media_case(false);
  media_case(true);
  price_case();
  chain_case();
  if (g_failed != 0) {
    std::fprintf(stderr, "flash-next MTP combine test: %d check(s) failed\n", g_failed);
    return 1;
  }
  std::printf("flash-next MTP combine test: ok\n");
  return 0;
}
