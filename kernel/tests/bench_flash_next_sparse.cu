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
// GitHub #932: `prompt` times a Qwen4-35B-A3B prompt call's attention instead (prompt_main, below).
//   ignis_kernel_flash_next_sparse_bench [flash-next|qwen4-35b-a3b|prompt] [samples] [rows end share]

#include "flash_next_sparse_test_common.h"

#include "ninfer/ops/gqa_attention.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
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

// GitHub #932: a Qwen4-35B-A3B prompt call's attention on hq-e8-2b (sparse::attend_prompt on PromptRows, the
// rows its decode leaves, random), each form on the same call: a listed chunk of 2,048 rows ending at 8,192
// and 65,536 tokens and of 4,096 and 8,192 rows (the solo widths) ending at 65,536, on the PerRow and the
// Pairs form, each row's 512 blocks sharing `share` of them with its pair's other row (0: the repo's
// selection shape, a hash a row; 256; 460; 512); and the first, dense chunk of 2,048 rows on the Dense and
// the PerRow form. A sample is one call, after the call before it (no flush: the decode before a call
// leaves what it wrote in L2). Prints each form's median and percentiles, and the K/V bytes it gathers.
// `only` (rows, end, share), when given, runs that listed cell alone (a profiler's capture).
int prompt_main(int samples, const std::vector<int> &only) {
  constexpr int kRecent = static_cast<int>(ninfer::ops::kGqaHqRecentKeys);
  fn::Geometry g = geometry();
  g.q_heads = 16;
  SP_OK(sp::check_geometry(g));
  const int width = g.selection_width();
  struct Case {
    int rows, end;
  };
  constexpr Case kCases[] = {{2048, 8192}, {2048, 65536}, {4096, 65536}, {8192, 65536}};
  constexpr int kShares[] = {0, 256, 460, 512};
  int max_rows = 0;
  std::size_t max_scratch = 0;
  for (const Case &c : kCases) {
    max_rows = std::max(max_rows, c.rows);
    max_scratch = std::max(max_scratch, sp::prompt_hq_bytes(g, c.rows, c.end));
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

  // Times `samples` calls of `form` (after 3 untimed ones): median, p10, p90 in us.
  const auto time_form = [&](sp::PromptForm form, const fn::Batch &b, const sp::PromptRows &pr,
                             const fn::Selection &sel) {
    std::vector<double> us;
    for (int i = 0; i < samples + 3; ++i) {
      MOE_CUDA(cudaEventRecord(start, stream));
      SP_OK(sp::attend_prompt_form(form, g, pr, b, q.as<__nv_bfloat16>(), sel, out.as<__nv_bfloat16>(), stream));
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
  const auto rows_of = [&](int rows, int end) {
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

  // The first chunk, dense: the Dense form against the PerRow form.
  if (only.empty()) {
    const fn::Batch b = batch_of(2048, 2048);
    const sp::PromptRows pr = rows_of(2048, 2048);
    fn::Selection dense;
    dense.dense = true;
    for (const sp::PromptForm form : {sp::PromptForm::Dense, sp::PromptForm::PerRow}) {
      const std::vector<double> t = time_form(form, b, pr, dense);
      std::printf("  dense   rows %5d end %6d  %-7s median %8.1f us  p10 %8.1f  p90 %8.1f\n", 2048, 2048,
                  form == sp::PromptForm::Dense ? "Dense" : "PerRow", t[0], t[1], t[2]);
    }
  }
  for (const Case &c : kCases) {
    if (!only.empty() && (only[0] != c.rows || only[1] != c.end)) continue;
    const fn::Batch b = batch_of(c.rows, c.end);
    const sp::PromptRows pr = rows_of(c.rows, c.end);
    const int first_pos = c.end - c.rows;
    for (const int share : kShares) {
      if (!only.empty() && only[2] != share) continue;
      std::vector<int32_t> tok(static_cast<std::size_t>(c.rows) * width, -1), cnt(c.rows);
      double listed = 0.0, merged = 0.0;
      std::vector<int32_t> previous;
      for (int r = 0; r < c.rows; ++r) {
        const int x = first_pos + r, qa = x & ~1, blocks = (x + 1) / 4;
        std::vector<int32_t> list;
        if (share == 0) {
          list = make_list(x, 1);
        } else {
          std::set<int> picked;
          for (uint32_t i = 0; static_cast<int>(picked.size()) < share; ++i) {
            picked.insert(static_cast<int>(hash_u32(kPick + 0x932, static_cast<uint64_t>(qa) * 65536 + i) % blocks));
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
        listed += static_cast<double>(list.size());
        // The Pairs form's entries: a pair's union, plus the keys its rows read from different copies.
        if ((x & 1) == 0 && r + 1 < c.rows) {
          previous = list;
        } else if ((x & 1) == 1 && r > 0) {
          std::vector<int32_t> both;
          std::set_union(previous.begin(), previous.end(), list.begin(), list.end(), std::back_inserter(both));
          merged += static_cast<double>(both.size()) + 2.0;
        } else {
          merged += static_cast<double>(list.size());
        }
      }
      upload(tokens, tok);
      upload(counts, cnt);
      const fn::Selection sel{tokens.as<int32_t>(), counts.as<int32_t>()};
      for (const sp::PromptForm form : {sp::PromptForm::PerRow, sp::PromptForm::Pairs}) {
        const std::vector<double> t = time_form(form, b, pr, sel);
        const double bytes = (form == sp::PromptForm::PerRow ? listed : merged) * row_bytes;
        std::printf("  listed  rows %5d end %6d  share %3d  %-7s median %8.1f us  p10 %8.1f  p90 %8.1f  "
                    "gathers %6.2f GB  %5.2f TB/s\n",
                    c.rows, c.end, share, form == sp::PromptForm::PerRow ? "PerRow" : "Pairs", t[0], t[1], t[2],
                    bytes / 1e9, bytes / (t[0] * 1e-6) / 1e12);
      }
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
  const int samples = argc > 2 ? std::atoi(argv[2]) : 200;
  if (name == "prompt") {
    std::vector<int> only;
    for (int i = 3; i < argc && i < 6; ++i) only.push_back(std::atoi(argv[i]));
    if (!only.empty() && only.size() != 3) {
      std::fprintf(stderr, "usage: %s prompt [samples] [rows end share]\n", argv[0]);
      return 1;
    }
    return prompt_main(samples, only);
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
