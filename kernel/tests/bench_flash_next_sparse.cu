// The QSA sparse attention of a decode or verify call (kernel/src/flash_next/qsa_sparse.cu) at one model's
// geometry: a tool, NOT a CTest (GitHub #831). What sparse::attend costs, its combine included, at 1 to 8 rows
// over 1 to 4 lanes, each row's list the checkpoint's selection shape at a context of 2K, 8K, 32K or 128K tokens,
// read from BF16 pages (the BF16 KV route) or by list index from the hq-e8-2b route's decoded rows. A sample
// from the pages is one call after the L2 cache is flushed, as a round finds a layer's pages after the rest of
// the model has streamed through it; one by index is a CUDA graph of kByIndexCalls calls, as a round runs
// them, replayed after its rows are written again, as the hq decode leaves them hot just before the attention
// reads them, timed together so that the card's event clock (it steps about 2 us on the RTX 5090) is a small
// part of the time and the host's launches none of it. Prints the call's
// splits, the median and the mean of the middle 80% of a call's time, and the 10th and 90th percentiles.
// GitHub #932, #949: `prompt` and `lists` time a Qwen4-35B-A3B prompt call's attention instead (prompt_main, below).
//   ignis_kernel_flash_next_sparse_bench [flash-next|qwen4-35b-a3b|prompt] [samples] [rows end share [form]]
//   ignis_kernel_flash_next_sparse_bench lists <file> [samples] [form] [hold]

#include "flash_next_sparse_test_common.h"
#include "flash_next_rows_ideal.cuh"

#include "ninfer/ops/gqa_attention.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <set>
#include <string>
#include <vector>

using namespace sparse_test;

namespace {

struct Model {
  const char *name;
  int32_t q_heads;
};
constexpr Model kModels[] = {{"flash-next", 24}, {"qwen4-35b-a3b", 16}};

constexpr int kLanes = 4;
constexpr int kRows = 8;
constexpr int kContexts[] = {2048, 8192, 32768, 131072};
constexpr int kBenchLogicalPages = (131072 + 64) / 64 + 1;  // a lane's pages at the widest context, its rows past it
constexpr std::size_t kFlushBytes = 256u << 20;             // past the RTX 5090's L2
constexpr int kByIndexCalls = 10;

struct Shape {
  int lanes, tokens;
};
// 1, 3 and 8 rows over 1 to 4 lanes, and the widths between.
constexpr Shape kShapes[] = {{1, 1}, {2, 1}, {1, 3}, {3, 1}, {4, 1}, {2, 3}, {3, 2}, {1, 8}, {2, 4}, {4, 2}};

__global__ void fill_bf16(__nv_bfloat16 *p, std::size_t n, uint32_t seed, float amplitude) {
  for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    uint32_t h = static_cast<uint32_t>(i) * 0x9E3779B1u ^ static_cast<uint32_t>(i >> 32) * 0x85EBCA77u ^ seed;
    h ^= h >> 16;
    h *= 0x7FEB352Du;
    h ^= h >> 15;
    h *= 0x846CA68Bu;
    h ^= h >> 16;
    p[i] = __float2bfloat16((static_cast<float>(h >> 8) * (2.0F / 16777216.0F) - 1.0F) * amplitude);
  }
}

void fill(DeviceBytes &d, uint32_t seed, float amplitude) {
  fill_bf16<<<1024, 256>>>(d.as<__nv_bfloat16>(), d.bytes / 2, seed, amplitude);
  MOE_CUDA(cudaGetLastError());
}

double percentile(std::vector<double> v, double q) {
  std::sort(v.begin(), v.end());
  return v[static_cast<std::size_t>(q * static_cast<double>(v.size() - 1))];
}

// The mean of the samples between the 10th and the 90th percentile.
double middle_mean(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const std::size_t lo = v.size() / 10, hi = v.size() - v.size() / 10;
  double sum = 0.0;
  for (std::size_t i = lo; i < hi; ++i) sum += v[i];
  return sum / static_cast<double>(hi - lo);
}

// GitHub #932, #949: a Qwen4-35B-A3B prompt call's attention on hq-e8-2b (sparse::attend_prompt on PromptRows, the
// rows its decode leaves, random), each form on the same call: the PerRow form and the Union form of 2 (#932's pair
// walk), 4 and 8 rows, and the Rows form of 4 and 8 rows (qsa_sparse.h, PromptForm). Synthetic lists: a listed chunk
// of 2,048 rows ending at 8,192 and 65,536 tokens and of 4,096, 8,192 and 16,384 rows (the solo widths) ending at
// 65,536, each row's 512 blocks sharing `share` of them with the other rows of its aligned group of 8 (0: the
// repo's selection shape, a hash a
// row; 256; 460; 512); and the first, dense chunk of 2,048 rows on the Dense and the PerRow form. Real lists:
// `lists <file>` reads the calls a prompt's indexer selected (the file's records, below) and times each the same
// way. A sample is one call, after the call before it (no flush: the decode before a call leaves what it wrote
// in L2). Prints each form's median and percentiles, the K/V bytes it gathers (a group's distinct (key, copy)
// entries), and, for the Union forms, the union's size in rows' lists.
// `only` (rows, end, share), when given, runs that synthetic listed cell alone (a profiler's capture); `form`,
// when given, the forms it names by comma (PerRow, Union2, Union4, Union8, Rows4, Rows8, and #949's probe arms, the
// Rows form's ideal: Ideal, Ideal32, Ideal1w, IdealNoX with H2, H3 or H4, or "Ideal" for all of them, each held
// against the PerRow form's output); `hold`, the Rows form's chunks a row holds (set_rows_hold).
//
// A lists file: records of the magic "QSALIST1", then int32 rows, width, first, layer, then int32 counts[rows],
// then int32 tokens[rows][width] (-1 past a row's count), as the indexer leaves them.
struct ListedCall {
  int rows = 0, width = 0, first = 0, layer = 0;
  std::vector<int32_t> counts, tokens;
};

std::vector<ListedCall> read_lists(const char *path) {
  std::vector<ListedCall> calls;
  FILE *f = std::fopen(path, "rb");
  if (f == nullptr) {
    std::fprintf(stderr, "cannot open %s\n", path);
    std::exit(EXIT_FAILURE);
  }
  char magic[8];
  while (std::fread(magic, 1, 8, f) == 8) {
    ListedCall c;
    int32_t head[4];
    if (std::string(magic, 8) != "QSALIST1" || std::fread(head, 4, 4, f) != 4) {
      std::fprintf(stderr, "%s: not a lists file\n", path);
      std::exit(EXIT_FAILURE);
    }
    c.rows = head[0];
    c.width = head[1];
    c.first = head[2];
    c.layer = head[3];
    c.counts.resize(c.rows);
    c.tokens.resize(static_cast<std::size_t>(c.rows) * c.width);
    if (std::fread(c.counts.data(), 4, c.counts.size(), f) != c.counts.size() ||
        std::fread(c.tokens.data(), 4, c.tokens.size(), f) != c.tokens.size()) {
      std::fprintf(stderr, "%s: a record is cut short\n", path);
      std::exit(EXIT_FAILURE);
    }
    calls.push_back(std::move(c));
  }
  std::fclose(f);
  return calls;
}

// GitHub #949, probe: the Rows form's ideal (flash_next_rows_ideal.cuh) reads, for each aligned group of 8 rows of a
// call, the union of its rows' entries, each a key and the copy a row reads it from (0 far, 1 window, 2 own, as
// stage_prompt_rows), in order of key and copy, as its source row and position; and each row's entries as indices
// into its group's union, in order. Computed here, before any timed call.
struct IdealLists {
  std::vector<int32_t> off;  // [groups + 1]
  std::vector<int2> ent;     // {source row << 2 | copy, position}
  std::vector<int32_t> row;  // [rows][width]: union index << 3 | position & 7
};

IdealLists ideal_lists(int first, int rows, int width, int window_row, const std::vector<int32_t> &tok,
                       const std::vector<int32_t> &cnt) {
  constexpr int kRecent = static_cast<int>(ninfer::ops::kGqaHqRecentKeys);
  constexpr int kGroup = rows_ideal::kRows;
  const int end = first + rows, window_first = std::max(0, first - kRecent);
  const int groups = ((end - 1) / kGroup) - (first / kGroup) + 1;
  IdealLists l;
  l.off.assign(static_cast<std::size_t>(groups) + 1, 0);
  l.row.assign(static_cast<std::size_t>(rows) * width, -1);
  std::vector<int64_t> keys;
  std::vector<int32_t> us;
  const auto key_of = [&](int x, int pos) {
    const int copy = pos == x ? 2 : pos >= x - kRecent ? 1 : 0;
    return static_cast<int64_t>(pos) * 4 + copy;
  };
  for (int gi = 0; gi < groups; ++gi) {
    const int q0 = (first / kGroup) * kGroup + kGroup * gi;
    const int lo = std::max(q0, first), hi = std::min(q0 + kGroup, end) - 1;
    keys.clear();
    for (int x = lo; x <= hi; ++x) {
      for (int j = 0; j < cnt[x - first]; ++j) keys.push_back(key_of(x, tok[static_cast<std::size_t>(x - first) * width + j]));
    }
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    for (const int64_t k : keys) {
      const int pos = static_cast<int>(k >> 2), copy = static_cast<int>(k & 3);
      const int src = copy == 0 ? pos : copy == 1 ? window_row + (pos - window_first) : pos - first;
      l.ent.push_back(make_int2(src << 2 | copy, pos));
    }
    for (int x = lo; x <= hi; ++x) {
      us.clear();
      for (int j = 0; j < cnt[x - first]; ++j) {
        const int pos = tok[static_cast<std::size_t>(x - first) * width + j];
        const int u = static_cast<int>(std::lower_bound(keys.begin(), keys.end(), key_of(x, pos)) - keys.begin());
        us.push_back(u << 3 | (pos & 7));
      }
      std::sort(us.begin(), us.end());
      std::copy(us.begin(), us.end(), l.row.begin() + static_cast<std::size_t>(x - first) * width);
    }
    l.off[gi + 1] = l.off[gi] + static_cast<int32_t>(keys.size());
  }
  return l;
}

int prompt_main(int samples, const std::vector<int> &only, const char *lists_path, const std::string &only_form) {
  constexpr int kRecent = static_cast<int>(ninfer::ops::kGqaHqRecentKeys);
  std::setvbuf(stdout, nullptr, _IONBF, 0);  // each line out as it is printed: a run killed by a timeout keeps them
  fn::Geometry g = geometry();
  g.q_heads = 16;
  SP_OK(sp::check_geometry(g));
  const int width = g.selection_width();
  struct Case {
    int rows, end;
  };
  constexpr Case kCases[] = {{2048, 8192}, {2048, 65536}, {4096, 65536}, {8192, 65536}, {16384, 65536}};
  constexpr int kShares[] = {0, 256, 460, 512};
  struct Form {
    const char *name;
    sp::PromptForm form;
    int group;  // the rows whose keys it gathers together
  };
  constexpr Form kForms[] = {{"PerRow", sp::PromptForm::PerRow, 1}, {"Union2", sp::PromptForm::Union, 2},
                             {"Union4", sp::PromptForm::Union, 4}, {"Union8", sp::PromptForm::Union, 8},
                             {"Rows4", sp::PromptForm::Rows, 4},   {"Rows8", sp::PromptForm::Rows, 8}};
  // GitHub #949, probe: the Rows form's ideal (flash_next_rows_ideal.cuh) on the real lists, at holds 2, 3 and 4 of
  // a ring of 5 chunks: Ideal (round 2's four causes removed), Ideal32 (cause 1 back: round 2's 32-byte copies),
  // Ideal1w (cause 3 back: one warp a row, 8 row warps an SM), IdealNoX (the halves' partial scores not exchanged:
  // wrong values, a bound on the exchange's cost). `form` names arms by comma; "Ideal" names every ideal arm.
  struct IdealVariant {
    const char *name;
    void (*kernel)(rows_ideal::Args);
    bool split, checked;
  };
  const IdealVariant kIdeal[] = {{"Ideal", rows_ideal::rows_ideal_kernel<true, true, true>, true, true},
                                 {"Ideal32", rows_ideal::rows_ideal_kernel<true, false, true>, true, true},
                                 {"Ideal1w", rows_ideal::rows_ideal_kernel<false, true, false>, false, true},
                                 {"IdealNoX", rows_ideal::rows_ideal_kernel<true, true, false>, true, false}};
  constexpr int kIdealRing = 5;
  constexpr int kIdealHolds[] = {2, 3, 4};
  const auto selected = [&](const std::string &name) {
    return only_form.empty() || ("," + only_form + ",").find("," + name + ",") != std::string::npos;
  };
  const auto ideal_selected = [&](const std::string &name) { return selected(name) || selected("Ideal"); };
  bool any_ideal = false;
  for (const IdealVariant &v : kIdeal) {
    for (const int hold : kIdealHolds) any_ideal |= ideal_selected(std::string(v.name) + "H" + std::to_string(hold));
  }
  const std::vector<ListedCall> real = lists_path != nullptr ? read_lists(lists_path) : std::vector<ListedCall>{};
  int max_rows = 0;
  std::size_t max_scratch = 0;
  for (const Case &c : kCases) {
    max_rows = std::max(max_rows, c.rows);
    max_scratch = std::max(max_scratch, sp::prompt_hq_bytes(g, c.rows, c.end));
  }
  for (const ListedCall &c : real) {
    if (c.width != width) {
      std::fprintf(stderr, "a lists record of width %d, not the geometry's %d\n", c.width, width);
      return 1;
    }
    max_rows = std::max(max_rows, c.rows);
    max_scratch = std::max(max_scratch, sp::prompt_hq_bytes(g, c.rows, c.first + c.rows));
  }
  DeviceBytes k(max_scratch), v(max_scratch), own_k(static_cast<std::size_t>(max_rows) * kKvHeads * kHd * 2),
      own_v(own_k.bytes);
  fill(k, 0x932A, 1.0F);
  fill(v, 0x932B, 1.0F);
  fill(own_k, 0x932C, 1.0F);
  fill(own_v, 0x932D, 1.0F);
  DeviceBytes q(static_cast<std::size_t>(max_rows) * g.q_heads * kHd * 2), out(q.bytes);
  fill(q, 0x932E, 3.0F);
  DeviceBytes tokens(static_cast<std::size_t>(max_rows) * width * 4), counts(static_cast<std::size_t>(max_rows) * 4),
      first(4), slot(4);
  upload(slot, std::vector<int32_t>{0});
  cudaStream_t stream = nullptr;
  MOE_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  cudaEvent_t start = nullptr, stop = nullptr;
  MOE_CUDA(cudaEventCreate(&start));
  MOE_CUDA(cudaEventCreate(&stop));
  int sms = 0;
  MOE_CUDA(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  std::printf("qwen4-35b-a3b prompt attention on PromptRows: %d SMs, %d samples a cell\n", sms, samples);
  if (any_ideal) {
    // Each ideal kernel's shape as compiled: a spill or fewer CTAs an SM than one would change what it measures.
    for (const IdealVariant &v : kIdeal) {
      cudaFuncAttributes at{};
      MOE_CUDA(cudaFuncGetAttributes(&at, v.kernel));
      const std::size_t smem = rows_ideal::smem_bytes(v.split, kIdealRing);
      MOE_CUDA(cudaFuncSetAttribute(v.kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
      int blocks = 0;
      MOE_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, v.kernel, rows_ideal::threads(v.split), smem));
      std::printf("  ideal %-8s %3d threads  %3d registers  %zu B local  %zu B shared  %d CTA an SM\n", v.name,
                  rows_ideal::threads(v.split), at.numRegs, static_cast<std::size_t>(at.localSizeBytes), smem, blocks);
    }
  }

  // Times `samples` calls of `launch` (after 3 untimed ones): median, p10, p90 in us.
  const auto time_launch = [&](const auto &launch) {
    std::vector<double> us;
    for (int i = 0; i < samples + 3; ++i) {
      MOE_CUDA(cudaEventRecord(start, stream));
      launch();
      MOE_CUDA(cudaEventRecord(stop, stream));
      MOE_CUDA(cudaEventSynchronize(stop));
      float ms = 0.0F;
      MOE_CUDA(cudaEventElapsedTime(&ms, start, stop));
      if (i >= 3) us.push_back(1000.0 * ms);
    }
    return std::vector<double>{percentile(us, 0.5), percentile(us, 0.1), percentile(us, 0.9)};
  };
  // Times `samples` calls of `form` (after 3 untimed ones): median, p10, p90 in us.
  const auto time_form = [&](const Form &form, const fn::Batch &b, const sp::PromptRows &pr, const fn::Selection &sel) {
    std::vector<double> us;
    for (int i = 0; i < samples + 3; ++i) {
      MOE_CUDA(cudaEventRecord(start, stream));
      SP_OK(sp::attend_prompt_form(form.form, g, pr, b, q.as<__nv_bfloat16>(), sel, out.as<__nv_bfloat16>(), stream,
                                   form.group));
      MOE_CUDA(cudaEventRecord(stop, stream));
      MOE_CUDA(cudaEventSynchronize(stop));
      float ms = 0.0F;
      MOE_CUDA(cudaEventElapsedTime(&ms, start, stop));
      if (i >= 3) us.push_back(1000.0 * ms);
    }
    return std::vector<double>{percentile(us, 0.5), percentile(us, 0.1), percentile(us, 0.9)};
  };
  const auto batch_of = [&](int rows, int end) {
    upload(first, std::vector<int32_t>{end - rows});
    fn::Batch b;
    b.lanes = 1;
    b.tokens = rows;
    b.slots = slot.as<int32_t>();
    b.positions = first.as<int32_t>();
    b.max_visible = end;
    return b;
  };
  const auto rows_of = [&](int end) {
    sp::PromptRows pr;
    pr.k = k.as<__nv_bfloat16>();
    pr.v = v.as<__nv_bfloat16>();
    pr.own_k = own_k.as<__nv_bfloat16>();
    pr.own_v = own_v.as<__nv_bfloat16>();
    pr.positions = first.as<int32_t>();
    pr.window_row = std::max(end - kRecent, 0);
    return pr;
  };
  // A K/V row of one KV head and role: 512 bytes; both heads, both roles.
  const double row_bytes = 2.0 * kKvHeads * kHd * 2;
  // The entries a form gathers on a call of `rows` lists from `first_pos`: a group's distinct (key, copy) pairs, the
  // copy the row at x reads key pos from (0 far, 1 window, 2 own); rows below union_first one at a time.
  const auto entries = [&](int group, int first_pos, int rows, const std::vector<int32_t> &tok,
                           const std::vector<int32_t> &cnt, bool below_alone) {
    double sum = 0.0;
    const int from = below_alone ? sp::union_first(g) : 0;
    for (int r = 0; r < rows;) {
      const int x = first_pos + r;
      const int g0 = x < from ? x : x & ~(group - 1);
      const int n = x < from ? 1 : std::min(g0 + group, first_pos + rows) - x;
      std::vector<int64_t> keys;
      for (int i = 0; i < n; ++i) {
        const int y = x + i;
        for (int j = 0; j < cnt[r + i]; ++j) {
          const int pos = tok[static_cast<std::size_t>(r + i) * width + j];
          const int copy = pos == y ? 2 : pos >= y - kRecent ? 1 : 0;
          keys.push_back(static_cast<int64_t>(pos) * 3 + copy);
        }
      }
      std::sort(keys.begin(), keys.end());
      sum += static_cast<double>(std::unique(keys.begin(), keys.end()) - keys.begin());
      r += n;
    }
    return sum;
  };
  // Every form on one listed call; `label` names it.
  const auto time_listed = [&](const std::string &label, int rows, int end, const std::vector<int32_t> &tok,
                               const std::vector<int32_t> &cnt) {
    upload(tokens, tok);
    upload(counts, cnt);
    const fn::Batch b = batch_of(rows, end);
    const sp::PromptRows pr = rows_of(end);
    const fn::Selection sel{tokens.as<int32_t>(), counts.as<int32_t>()};
    double listed = 0.0;
    for (int r = 0; r < rows; ++r) listed += cnt[r];
    // With the ideal arms: the PerRow form's output, the oracle each arm's is held against (largest difference).
    const std::size_t out_elems = static_cast<std::size_t>(rows) * g.q_heads * kHd;
    std::vector<uint16_t> oracle;
    if (any_ideal) {
      SP_OK(sp::attend_prompt_form(sp::PromptForm::PerRow, g, pr, b, q.as<__nv_bfloat16>(), sel,
                                   out.as<__nv_bfloat16>(), stream, 1));
      MOE_CUDA(cudaStreamSynchronize(stream));
      oracle = download<uint16_t>(out.p, out_elems);
    }
    const auto max_diff = [&]() {
      MOE_CUDA(cudaStreamSynchronize(stream));
      const std::vector<uint16_t> got = download<uint16_t>(out.p, out_elems);
      const auto f = [](uint16_t h) {
        const uint32_t bits = static_cast<uint32_t>(h) << 16;
        float x;
        std::memcpy(&x, &bits, 4);
        return x;
      };
      double worst = 0.0;
      for (std::size_t i = 0; i < out_elems; ++i) {
        const double d = std::fabs(static_cast<double>(f(got[i])) - f(oracle[i]));
        worst = d > worst || d != d ? d : worst;
      }
      return worst;
    };
    for (const Form &form : kForms) {
      if (!selected(form.name)) continue;
      const double gathered =
          form.group == 1 ? listed : entries(form.group, end - rows, rows, tok, cnt, form.form != sp::PromptForm::PerRow);
      const std::vector<double> t = time_form(form, b, pr, sel);
      std::printf("  %s  %-7s median %8.1f us  p10 %8.1f  p90 %8.1f  gathers %6.2f GB  %5.2f TB/s  U %.3f", label.c_str(),
                  form.name, t[0], t[1], t[2], gathered * row_bytes / 1e9, gathered * row_bytes / (t[0] * 1e-6) / 1e12,
                  gathered / listed * form.group);
      if (any_ideal) std::printf("  diff %.4f", max_diff());
      std::printf("\n");
    }
    if (!any_ideal) return;
    // The ideal arms: the host's lists first (outside the timed calls), then each arm as the forms above.
    const int first_pos = end - rows;
    if (first_pos % rows_ideal::kRows != 0 || first_pos < sp::union_first(g)) {
      std::fprintf(stderr, "the ideal arms take a call from a multiple of 8 at or past union_first\n");
      std::exit(EXIT_FAILURE);
    }
    const IdealLists il = ideal_lists(first_pos, rows, width, pr.window_row, tok, cnt);
    const double gathered = entries(rows_ideal::kRows, first_pos, rows, tok, cnt, true);
    if (static_cast<double>(il.off.back()) != gathered) {
      std::fprintf(stderr, "the ideal union holds %d entries, the Rows form of 8 gathers %.0f\n", il.off.back(), gathered);
      std::exit(EXIT_FAILURE);
    }
    DeviceBytes d_off(il.off.size() * 4), d_ent(il.ent.size() * sizeof(int2)), d_row(il.row.size() * 4);
    upload(d_off, il.off);
    upload(d_ent, il.ent);
    upload(d_row, il.row);
    const int groups = static_cast<int>(il.off.size()) - 1;
    for (const IdealVariant &v : kIdeal) {
      for (const int hold : kIdealHolds) {
        const std::string name = std::string(v.name) + "H" + std::to_string(hold);
        if (!ideal_selected(name)) continue;
        rows_ideal::Args args;
        args.q = q.as<__nv_bfloat16>();
        args.out = out.as<__nv_bfloat16>();
        args.k = pr.k;
        args.v = pr.v;
        args.own_k = pr.own_k;
        args.own_v = pr.own_v;
        args.union_off = d_off.as<int32_t>();
        args.union_ent = d_ent.as<int2>();
        args.row_ent = d_row.as<int32_t>();
        args.counts = counts.as<int32_t>();
        args.first = first_pos;
        args.end = end;
        args.width = width;
        args.kv_heads = kKvHeads;
        args.q_heads = g.q_heads;
        args.ring = kIdealRing;
        args.hold = std::min(hold, kIdealRing);
        const std::size_t smem = rows_ideal::smem_bytes(v.split, kIdealRing);
        MOE_CUDA(cudaMemsetAsync(out.p, 0, out_elems * 2, stream));
        const std::vector<double> t = time_launch([&] {
          // As the product's launch: its shared memory size set each call.
          MOE_CUDA(cudaFuncSetAttribute(v.kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
          v.kernel<<<groups * kKvHeads, rows_ideal::threads(v.split), smem, stream>>>(args);
          MOE_CUDA(cudaGetLastError());
        });
        std::printf("  %s  %-7s median %8.1f us  p10 %8.1f  p90 %8.1f  gathers %6.2f GB  %5.2f TB/s  U %.3f  diff %.4f%s\n",
                    label.c_str(), name.c_str(), t[0], t[1], t[2], gathered * row_bytes / 1e9,
                    gathered * row_bytes / (t[0] * 1e-6) / 1e12, gathered / listed * rows_ideal::kRows, max_diff(),
                    v.checked ? "" : " (not checked: a bound)");
      }
    }
  };

  // The first chunk, dense: the Dense form against the PerRow form.
  if (only.empty() && real.empty()) {
    const fn::Batch b = batch_of(2048, 2048);
    const sp::PromptRows pr = rows_of(2048);
    fn::Selection dense;
    dense.dense = true;
    for (const Form &form : {Form{"Dense", sp::PromptForm::Dense, 0}, Form{"PerRow", sp::PromptForm::PerRow, 0}}) {
      const std::vector<double> t = time_form(form, b, pr, dense);
      std::printf("  dense   rows %5d end %6d  %-7s median %8.1f us  p10 %8.1f  p90 %8.1f\n", 2048, 2048, form.name,
                  t[0], t[1], t[2]);
    }
  }
  for (const ListedCall &c : real) {
    char label[96];
    std::snprintf(label, sizeof(label), "real    rows %5d end %6d  layer %2d", c.rows, c.first + c.rows, c.layer);
    time_listed(label, c.rows, c.first + c.rows, c.tokens, c.counts);
  }
  for (const Case &c : kCases) {
    if (!real.empty() || (!only.empty() && (only[0] != c.rows || only[1] != c.end))) continue;
    const int first_pos = c.end - c.rows;
    for (const int share : kShares) {
      if (!only.empty() && only[2] != share) continue;
      std::vector<int32_t> tok(static_cast<std::size_t>(c.rows) * width, -1), cnt(c.rows);
      for (int r = 0; r < c.rows; ++r) {
        const int x = first_pos + r, q8 = x & ~7, blocks = (x + 1) / 4;
        std::vector<int32_t> list;
        if (share == 0) {
          list = make_list(x, 1);
        } else {
          std::set<int> picked;
          for (uint32_t i = 0; static_cast<int>(picked.size()) < share; ++i) {
            picked.insert(static_cast<int>(hash_u32(kPick + 0x949, static_cast<uint64_t>(q8) * 65536 + i) % blocks));
          }
          for (uint32_t i = 0; picked.size() < 512; ++i) {
            picked.insert(static_cast<int>(hash_u32(kPick + 0x933, static_cast<uint64_t>(x) * 65536 + i) % blocks));
          }
          for (const int bl : picked)
            for (int t = 0; t < 4; ++t) list.push_back(4 * bl + t);
          for (int t = blocks * 4; t <= x; ++t) list.push_back(t);
        }
        cnt[r] = static_cast<int32_t>(list.size());
        std::copy(list.begin(), list.end(), tok.begin() + static_cast<std::size_t>(r) * width);
      }
      char label[96];
      std::snprintf(label, sizeof(label), "listed  rows %5d end %6d  share %3d", c.rows, c.end, share);
      time_listed(label, c.rows, c.end, tok, cnt);
    }
  }
  MOE_CUDA(cudaEventDestroy(start));
  MOE_CUDA(cudaEventDestroy(stop));
  MOE_CUDA(cudaStreamDestroy(stream));
  return 0;
}

}  // namespace

int main(int argc, char **argv) {
  const std::string name = argc > 1 ? argv[1] : "qwen4-35b-a3b";
  if (name == "lists") {
    // lists <file> [samples] [form] [hold]
    if (argc < 3) {
      std::fprintf(stderr, "usage: %s lists <file> [samples] [form] [hold]\n", argv[0]);
      return 1;
    }
    if (argc > 5) sp::set_rows_hold(std::atoi(argv[5]));
    return prompt_main(argc > 3 ? std::atoi(argv[3]) : 20, {}, argv[2], argc > 4 ? argv[4] : "");
  }
  const int samples = argc > 2 ? std::atoi(argv[2]) : 200;
  if (name == "prompt") {
    std::vector<int> only;
    for (int i = 3; i < argc && i < 6; ++i) only.push_back(std::atoi(argv[i]));
    if (!only.empty() && only.size() != 3) {
      std::fprintf(stderr, "usage: %s prompt [samples] [rows end share [form]]\n", argv[0]);
      return 1;
    }
    return prompt_main(samples, only, nullptr, argc > 6 ? argv[6] : "");
  }
  const Model *model = nullptr;
  for (const Model &m : kModels) model = name == m.name ? &m : model;
  if (model == nullptr || samples <= 0) {
    std::fprintf(stderr, "usage: %s [flash-next|qwen4-35b-a3b|prompt] [samples]\n", argv[0]);
    return 1;
  }
  MOE_CUDA(cudaSetDevice(0));
  fn::Geometry g = geometry();
  g.q_heads = model->q_heads;
  SP_OK(sp::check_geometry(g));
  const int width = g.selection_width();

  // Every lane's pages at the widest context, permuted over the whole pool.
  const int pages = kLanes * kBenchLogicalPages;
  DeviceBytes pk(static_cast<std::size_t>(pages) * kKvHeads * 64 * kHd * 2), pv(pk.bytes);
  fill(pk, 0x831A, 1.0F);
  fill(pv, 0x831B, 1.0F);
  std::vector<int32_t> tables(pages);
  for (int i = 0; i < pages; ++i) tables[i] = static_cast<int32_t>((static_cast<int64_t>(i) * 7919 + 13) % pages);
  DeviceBytes d_tables(tables.size() * 4);
  upload(d_tables, tables);
  // The by-index source: [rows][width][kv_heads][head_dim], written again from `listed` before every sample.
  DeviceBytes listed(static_cast<std::size_t>(kRows) * width * kKvHeads * kHd * 2), bk(listed.bytes), bv(listed.bytes);
  fill(listed, 0x831C, 1.0F);
  DeviceBytes q(static_cast<std::size_t>(kRows) * g.q_heads * kHd * 2), out(q.bytes);
  fill(q, 0x831D, 3.0F);
  std::size_t partial = 256;
  for (int r = 1; r <= kRows; ++r) partial = std::max(partial, sp::partial_bytes(g, r));
  DeviceBytes partials(partial), flush(kFlushBytes);
  DeviceBytes tokens(static_cast<std::size_t>(kRows) * width * 4), counts(kRows * 4), slots(kLanes * 4);
  upload(slots, std::vector<int32_t>{0, 1, 2, 3});
  MOE_CUDA(cudaDeviceSynchronize());

  sp::KvSource paged;
  paged.k = pk.as<__nv_bfloat16>();
  paged.v = pv.as<__nv_bfloat16>();
  paged.block_tables = d_tables.as<int32_t>();
  paged.logical_pages = kBenchLogicalPages;
  paged.kv_heads = kKvHeads;
  sp::KvSource by_index;
  by_index.k = bk.as<__nv_bfloat16>();
  by_index.v = bv.as<__nv_bfloat16>();
  by_index.kv_heads = kKvHeads;
  by_index.mode = sp::KvSource::Mode::ByIndex;

  cudaStream_t stream = nullptr;
  MOE_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  cudaEvent_t start = nullptr, stop = nullptr;
  MOE_CUDA(cudaEventCreate(&start));
  MOE_CUDA(cudaEventCreate(&stop));
  std::printf("%s: %d query heads over 2 KV heads of 256, lists of up to %d tokens; %d samples a cell, L2 flushed\n",
              model->name, g.q_heads, width, samples);
  for (int context : kContexts) {
    for (const Shape &shape : kShapes) {
      const int rows = shape.lanes * shape.tokens;
      // Lane l's rows end at context - 1 - l: one lane's last row sees `context` tokens.
      std::vector<int32_t> tok(static_cast<std::size_t>(rows) * width, -1), cnt(rows);
      for (int r = 0; r < rows; ++r) {
        const int lane = r / shape.tokens;
        const int position = context - 1 - lane - (shape.tokens - 1 - r % shape.tokens);
        const std::vector<int32_t> list = make_list(position, static_cast<uint32_t>(lane + 1));
        cnt[r] = static_cast<int32_t>(list.size());
        std::copy(list.begin(), list.end(), tok.begin() + static_cast<std::size_t>(r) * width);
      }
      upload(tokens, tok);
      upload(counts, cnt);
      fn::Batch batch;
      batch.lanes = shape.lanes;
      batch.tokens = shape.tokens;
      batch.slots = slots.as<int32_t>();
      batch.max_visible = context;
      const fn::Selection selection{tokens.as<int32_t>(), counts.as<int32_t>()};
      for (int source = 0; source < 2; ++source) {
        const sp::KvSource &kv = source == 0 ? paged : by_index;
        const std::size_t rows_bytes = static_cast<std::size_t>(rows) * width * kKvHeads * kHd * 2;
        std::vector<double> us;
        cudaGraphExec_t calls_graph = nullptr;
        if (source == 1) {
          cudaGraph_t graph = nullptr;
          MOE_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
          for (int c = 0; c < kByIndexCalls; ++c) {
            SP_OK(sp::attend(g, kv, batch, q.as<__nv_bfloat16>(), selection, out.as<__nv_bfloat16>(), partials.p,
                             stream));
          }
          MOE_CUDA(cudaStreamEndCapture(stream, &graph));
          MOE_CUDA(cudaGraphInstantiate(&calls_graph, graph, 0));
          MOE_CUDA(cudaGraphDestroy(graph));
        }
        for (int i = 0; i < samples + 3; ++i) {
          MOE_CUDA(cudaMemsetAsync(flush.p, i & 0xFF, flush.bytes, stream));
          if (source == 1) {
            MOE_CUDA(cudaMemcpyAsync(bk.p, listed.p, rows_bytes, cudaMemcpyDeviceToDevice, stream));
            MOE_CUDA(cudaMemcpyAsync(bv.p, listed.p, rows_bytes, cudaMemcpyDeviceToDevice, stream));
          }
          const int calls = source == 0 ? 1 : kByIndexCalls;
          MOE_CUDA(cudaEventRecord(start, stream));
          if (source == 0) {
            SP_OK(sp::attend(g, kv, batch, q.as<__nv_bfloat16>(), selection, out.as<__nv_bfloat16>(), partials.p,
                             stream));
          } else {
            MOE_CUDA(cudaGraphLaunch(calls_graph, stream));
          }
          MOE_CUDA(cudaEventRecord(stop, stream));
          MOE_CUDA(cudaEventSynchronize(stop));
          float ms = 0.0F;
          MOE_CUDA(cudaEventElapsedTime(&ms, start, stop));
          if (i >= 3) us.push_back(1000.0 * ms / calls);
        }
        if (calls_graph != nullptr) MOE_CUDA(cudaGraphExecDestroy(calls_graph));
        std::printf("  %-14s %-12s ctx %6d  %d x %d = %d rows  splits %3d  median %7.2f us  mean %7.2f  p10 %7.2f  "
                    "p90 %7.2f\n",
                    model->name, source == 0 ? "bf16-pages" : "hq-by-index", context, shape.lanes, shape.tokens,
                    rows, sp::splits_for(g, rows), percentile(us, 0.5), middle_mean(us), percentile(us, 0.1),
                    percentile(us, 0.9));
      }
    }
  }
  MOE_CUDA(cudaEventDestroy(start));
  MOE_CUDA(cudaEventDestroy(stop));
  MOE_CUDA(cudaStreamDestroy(stream));
  return 0;
}
