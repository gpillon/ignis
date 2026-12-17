// The Flash-Next MoE ops' microbenchmark -- OURS (spec flash-next/02 Acceptance 6, GitHub #300).
//
// Achieved bandwidth (or throughput) per op against the device roofline, written as a report.
// One figure is a pass/fail, opt-in with --check-floor: the spec's decode floor, the
// routed-expert decode launch for one token reading its bytes at >= 50% of the DRAM roofline at
// the study's K mix. It is a tool, not a CTest, while that floor is an open criterion (2026-10-05:
// 33.5%), so the leaf's CTest stage stays usable; run it by hand on a free card:
//
//   kernel/build/tests/ignis_kernel_moe_bench.exe [--check-floor] [--decode-only] [--trace]
//       [--route registers|selected|tickets|clusters] [--pool <file>] [--tokens 1,2,3] [--shared <fraction>]
//       [--verify] [--router-prefill] [--prefill-only] [--chunks 2048] [--skew <sigma>] [--prefill-route f16|w8a8|w8a8split]
//
// ignis_kernel_moe_bench_qwen4 is the same tool at Qwen4-35B-A3B's sizes (moe_geometry.h).
//
// --decode-only measures the routed decode routes alone; --trace adds each route's phase trace
// (moe_trace.h): the 1- and 3-token launch from DRAM and from the L2, stamped per unit; --route
// keeps one route; --pool times the routes on one layer's real expert records instead of the
// synthetic pool (crates/artifact/examples/dump_expert_pool.rs writes the file; the diagnostics
// below keep their synthetic pools). --tokens names the decode widths timed (1..8; default 1,2,3);
// --shared f lets the rows of a call share experts as a verify round's do: a call of t rows routes
// to max(top_k, round((1 - f) * t * top_k)) distinct experts, each row top_k consecutive ones of
// them (0, the default: every row its own). --router-prefill (GitHub #837) times only the router at a
// prompt chunk's widths, each call on another layer's weight as a prompt's layers run it, and exits;
// GitHub #930: both routes, the prompt route's tensor cores (ignis_moe_router_prefill) and the FP32
// chain the decode rounds keep (ignis_moe_router, the prompt's route before #930), at widths up to a
// solo read of 8,192 tokens, against each unit's floor. --verify (GitHub #986,
// ignis_kernel_moe_bench_qwen4 alone) times only a verify call of 8 to 64 rows, in launches of 8 of
// the selected route and in ignis_moe_experts_verify's one, rows sharing experts as --shared says.
//
// --prefill-only times the routed experts' prefill alone, at each width of --chunks (tokens a call,
// default 2048), over the pool. Its routing: with --skew 0 (the default) the uniform pattern below;
// with --skew s every token picks top_k distinct experts with probability proportional to a
// popularity exp(s z_e), z_e standard normal per expert, so an expert's rows in a call vary as a
// real layer's do (s = 0.8 gives a coefficient of variation near 0.7). Each line gives the call's
// time, its TFLOP/s against the FP16 tensor peak with an fp32 accumulator, the weight bytes it reads
// (every expert with rows, once) at DRAM speed, and the experts' rows, for each prefill route
// (--prefill-route keeps one; w8a8split, GitHub #959, is W8A8's bits on its split kernels, in
// ignis_kernel_moe_bench_qwen4 alone).
//
// The roofline is the device's theoretical DRAM bandwidth (memory clock x bus width x 2, from
// the device attributes); a sustained read measured by a plain streaming kernel is printed beside
// it. Expert weights must come from DRAM, as they do in a real decode (each layer selects other
// experts): the bench holds a pool of 320 distinct experts (~480 MB, several times the L2) with
// the study's K mix -- run 8, layer 1: gate/up 221/114/165/12 and down 233/106/159/14 of 512 at
// K = 2/2.5/3/4 -- and every timed call routes to ten experts the previous 31 calls did not use.
//
// ADR 0006 / docs/agents/testing.md: run on a free GPU, alone; a contended card reads slow.

#include "ignis_moe.h"
#include "moe_experts_common.h"
#include "moe_fixture.h"

#include "../src/moe_trace.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

using namespace moe_test;

namespace {

constexpr int kPool = kE < 320 ? kE : 320;  // distinct experts of the synthetic pool
constexpr double kDecodeFloor = 0.50;

double theoretical_dram_gbs() {
  int device = 0, clock_khz = 0, bus_bits = 0;
  MOE_CUDA(cudaGetDevice(&device));
  MOE_CUDA(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrMemoryClockRate, device));
  MOE_CUDA(cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, device));
  return 2.0 * clock_khz * 1e3 * (bus_bits / 8.0) / 1e9;
}

__global__ void stream_read_kernel(const uint4 *p, std::size_t n, uint4 *sink) {
  uint4 acc{0, 0, 0, 0};
  for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const uint4 v = __ldcs(p + i);
    acc.x ^= v.x;
    acc.y ^= v.y;
    acc.z ^= v.z;
    acc.w ^= v.w;
  }
  if ((acc.x & acc.y & acc.z & acc.w) == 0xFFFFFFFFu) sink[0] = acc;
}

double measured_read_gbs() {
  const std::size_t bytes = std::size_t{1} << 30;
  DeviceBytes buf(bytes), sink(16);
  MOE_CUDA(cudaMemset(buf.p, 1, bytes));
  cudaEvent_t a, b;
  MOE_CUDA(cudaEventCreate(&a));
  MOE_CUDA(cudaEventCreate(&b));
  stream_read_kernel<<<4096, 256>>>(buf.as<uint4>(), bytes / 16, sink.as<uint4>());
  MOE_CUDA(cudaEventRecord(a));
  const int reps = 10;
  for (int i = 0; i < reps; ++i) stream_read_kernel<<<4096, 256>>>(buf.as<uint4>(), bytes / 16, sink.as<uint4>());
  MOE_CUDA(cudaEventRecord(b));
  MOE_CUDA(cudaEventSynchronize(b));
  float ms = 0.0f;
  MOE_CUDA(cudaEventElapsedTime(&ms, a, b));
  return static_cast<double>(bytes) * reps / (ms * 1e-3) / 1e9;
}

// K class (k2) of pool expert i at the study's mix, interleaved so any window of the pool sees it.
uint32_t mix_k2(int i, const int (&counts)[4]) {
  const uint32_t k2[] = {4, 5, 6, 8};
  const int slot = (i * 389) % 512;  // distinct for i < 512: a spread sample of the 512 experts
  int edge = 0;
  for (int c = 0; c < 4; ++c) {
    edge += counts[c];
    if (slot < edge) return k2[c];
  }
  return 8;
}

struct Pool {
  int size = 0;
  DeviceBytes buffer;
  std::vector<ignis_moe_slot> slots;
  std::vector<uint64_t> data_bytes;  // per pool expert: gate/up + down record data, no padding
  explicit Pool(std::size_t total) : buffer(total) {}
};

// A pool of `size` experts at the study's K mix, or every projection at `uniform_k2`.
std::unique_ptr<Pool> make_pool(int size, uint32_t uniform_k2) {
  const int gu_counts[4] = {221, 114, 165, 12};
  const int dn_counts[4] = {233, 106, 159, 14};
  std::vector<Record> gu, dn;
  std::size_t total = 0;
  std::vector<std::vector<uint8_t>> blobs;
  for (int i = 0; i < size; ++i) {
    Record g = make_record(70000 + 4 * i, kH, 2 * kI, uniform_k2 ? uniform_k2 : mix_k2(i, gu_counts), 0.03f, 0.3f);
    Record d = make_record(90000 + 4 * i, kI, kH, uniform_k2 ? uniform_k2 : mix_k2(i * 7 + 1, dn_counts), 0.05f, 0.1f);
    blobs.push_back(g.bytes());
    blobs.push_back(d.bytes());
    total += blobs[blobs.size() - 2].size() + blobs.back().size();
    gu.push_back(std::move(g));
    dn.push_back(std::move(d));
  }
  auto pool = std::make_unique<Pool>(total);
  pool->size = size;
  pool->slots.assign(static_cast<std::size_t>(kE) * 2, ignis_moe_slot{nullptr, 0, 0});
  std::size_t at = 0;
  for (int i = 0; i < size; ++i) {
    for (int p = 0; p < 2; ++p) {
      const auto &blob = blobs[2 * i + p];
      MOE_CUDA(cudaMemcpy(static_cast<char *>(pool->buffer.p) + at, blob.data(), blob.size(), cudaMemcpyHostToDevice));
      const Record &r = p == 0 ? gu[i] : dn[i];
      pool->slots[i * 2 + p] = {static_cast<char *>(pool->buffer.p) + at, r.k2, 0};
      at += blob.size();
    }
    pool->data_bytes.push_back(gu[i].words.size() * 2 + (gu[i].suh.size() + gu[i].svh.size()) * 2 +
                               dn[i].words.size() * 2 + (dn[i].suh.size() + dn[i].svh.size()) * 2);
  }
  return pool;
}

// A pool of real expert records, one layer of the artifact as dump_expert_pool wrote it
// (crates/artifact/examples/dump_expert_pool.rs): expert ids 0..n-1 at that layer's K mix.
std::unique_ptr<Pool> load_pool(const std::string &path, int *layer) {
  FILE *f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) {
    std::fprintf(stderr, "FATAL: cannot open the pool file %s\n", path.c_str());
    std::exit(EXIT_FAILURE);
  }
  auto read = [&](void *dst, std::size_t n) {
    if (std::fread(dst, 1, n, f) != n) {
      std::fprintf(stderr, "FATAL: %s is truncated\n", path.c_str());
      std::exit(EXIT_FAILURE);
    }
  };
  char magic[8];
  uint32_t lay = 0, n = 0;
  read(magic, 8);
  read(&lay, 4);
  read(&n, 4);
  if (std::memcmp(magic, "IGNMOEP1", 8) != 0 || n == 0 || n > static_cast<uint32_t>(kE)) {
    std::fprintf(stderr, "FATAL: %s is not an expert pool file\n", path.c_str());
    std::exit(EXIT_FAILURE);
  }
  struct Rec {
    uint32_t k2 = 0;
    std::vector<uint8_t> bytes;
  };
  std::vector<Rec> recs(2 * static_cast<std::size_t>(n));
  std::size_t total = 0;
  for (uint32_t e = 0; e < n; ++e) {
    uint32_t id = 0;
    read(&id, 4);
    if (id != e) {
      std::fprintf(stderr, "FATAL: %s lists expert %u at position %u\n", path.c_str(), id, e);
      std::exit(EXIT_FAILURE);
    }
    for (int p = 0; p < 2; ++p) {
      uint64_t bytes = 0;
      Rec &r = recs[2 * e + p];
      read(&r.k2, 4);
      read(&bytes, 8);
      r.bytes.resize(bytes);
      read(r.bytes.data(), bytes);
      total += (bytes + 15) / 16 * 16;
    }
  }
  std::fclose(f);
  auto pool = std::make_unique<Pool>(total);
  pool->size = static_cast<int>(n);
  pool->slots.assign(static_cast<std::size_t>(kE) * 2, ignis_moe_slot{nullptr, 0, 0});
  std::size_t at = 0;
  for (uint32_t e = 0; e < n; ++e) {
    uint64_t data = 0;
    for (int p = 0; p < 2; ++p) {
      const Rec &r = recs[2 * e + p];
      MOE_CUDA(cudaMemcpy(static_cast<char *>(pool->buffer.p) + at, r.bytes.data(), r.bytes.size(), cudaMemcpyHostToDevice));
      pool->slots[e * 2 + p] = {static_cast<char *>(pool->buffer.p) + at, r.k2, 0};
      at += (r.bytes.size() + 15) / 16 * 16;
      const uint64_t in = p == 0 ? kH : kI, out = p == 0 ? 2 * kI : kH;
      data += in * out / 16 * r.k2 + 2 * (in + out);  // trellis and channel scales, no padding
    }
    pool->data_bytes.push_back(data);
  }
  *layer = static_cast<int>(lay);
  return pool;
}

// `calls` routings of `tokens` tokens, each call's 10 * tokens experts distinct and taken from a
// window of the pool that the next several calls (well past the L2) do not touch; `windows` = 1
// routes every call to the same experts, which then live in the L2.
// `shared` > 0: the call's rows share experts (--shared), `distinct_of` of them in all.
int distinct_of(int tokens, double shared) {
  const int all = kTop * tokens;
  const int d = static_cast<int>(std::lround((1.0 - shared) * all));
  return std::min(all, std::max(kTop, d));
}

std::vector<int32_t> make_calls(int calls, int tokens, int pool_size, int windows = 0, double shared = 0.0) {
  const int width = kTop * tokens;
  const int distinct = distinct_of(tokens, shared);
  if (windows == 0) windows = pool_size / distinct;
  std::vector<int32_t> ids(static_cast<std::size_t>(calls) * width);
  for (int c = 0; c < calls; ++c) {
    for (int t = 0; t < tokens; ++t) {
      // Row t takes top_k consecutive experts of the call's `distinct`, its start spread so the rows
      // cover them all.
      const int start = tokens > 1 ? t * (distinct - kTop) / (tokens - 1) : 0;
      for (int r = 0; r < kTop; ++r) {
        ids[static_cast<std::size_t>(c) * width + t * kTop + r] = (c % windows) * distinct + (start + r) % distinct;
      }
    }
  }
  return ids;
}

// One traced call's records (moe_trace.h), reduced: the launch's span from the first CTA's entry,
// and per unit kind the phase lengths and when the units ran. Words 2-5 are the multiplying
// warps' (begin, ready, multiplied, end) under both kernels; `staged` reads the staged kernel's
// aux stamps (words 6, 8-11), the register kernel's word 6 is a down unit's h wait.
struct CallTrace {
  bool staged = false;
  double span = 0.0;           // first CTA entry to last CTA exit, us
  double setup = 0.0;          // median CTA: entry to its first ticket, us
  double entry_skew = 0.0;     // first to last CTA entry, us
  int units[2] = {0, 0};
  double ready[2] = {0, 0}, mma[2] = {0, 0}, post[2] = {0, 0};  // medians, us
  double prep[2] = {0, 0}, reduce[2] = {0, 0};                   // staged: the aux warps' medians, us
  // Staged: the producer's medians -- waiting for its in-flight limit, for ring space, issuing
  // the copies -- and the copies' landing (issued to the aux warps seeing the item, over items
  // the aux warps waited for), us.
  double prod_flight = 0.0, prod_ring = 0.0, prod_issue = 0.0, landing = 0.0, issue_kind[2] = {0, 0};
  double first_begin[2] = {0, 0}, last_end[2] = {0, 0};          // from the first entry, us
  double swiglu_post = 0.0;    // register kernel: median mma-to-end of the arrivals that ran the SwiGLU
  double wait_median = 0.0, wait_max = 0.0;  // register kernel: down units' h wait; staged: the aux warps' stage wait
  double mma_busy = 0.0;       // sum of units' multiply phases / (CTAs x span)
  double pre_share = 0.0;      // sum of units' begin-to-ready / (CTAs x span)
  double wait_share = 0.0;     // register kernel: h waits / (CTAs x span); staged: aux busy / (CTAs x span)
  // Per distinct expert (index u): first gate/up begin, last gate/up end, h complete (the last
  // gate/up end, the route's own arrival making h whole), first down begin, last down end.
  std::vector<std::array<double, 5>> chain;
  // 1-us bins from the first entry: mean units in each phase (0 pre, 1 multiply, 2 post, 3 the
  // register kernel's h wait or the staged kernel's aux work) and CTAs alive.
  std::vector<std::array<double, 5>> bins;
};

double median_of(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

CallTrace reduce_trace(const std::vector<unsigned long long> &r, bool staged) {
  constexpr int W = IGNIS_MOE_TRACE_WORDS;
  CallTrace c;
  c.staged = staged;
  unsigned long long t0 = ~0ull, t1 = 0, last_entry = 0;
  std::vector<double> setups;
  int ctas = 0;
  for (int i = 0; i < IGNIS_MOE_TRACE_CTAS; ++i) {
    const unsigned long long *e = &r[static_cast<std::size_t>(IGNIS_MOE_TRACE_UNITS + i) * W];
    if (e[0] == 0) continue;
    ++ctas;
    t0 = std::min(t0, e[0]);
    last_entry = std::max(last_entry, e[0]);
    t1 = std::max(t1, e[2]);
    setups.push_back((e[1] - e[0]) * 1e-3);
  }
  c.span = (t1 - t0) * 1e-3;
  c.setup = median_of(setups);
  c.entry_skew = (last_entry - t0) * 1e-3;
  const int nbins = static_cast<int>(c.span) + 1;
  c.bins.assign(nbins, {0, 0, 0, 0, 0});
  auto spread = [&](double a, double b, int col) {  // add interval [a, b) us to the bins
    for (int bin = std::max(0, static_cast<int>(a)); bin < nbins && bin < b; ++bin) {
      const double lo = std::max(a, static_cast<double>(bin)), hi = std::min(b, bin + 1.0);
      if (hi > lo) c.bins[bin][col] += hi - lo;
    }
  };
  for (int i = 0; i < IGNIS_MOE_TRACE_CTAS; ++i) {
    const unsigned long long *e = &r[static_cast<std::size_t>(IGNIS_MOE_TRACE_UNITS + i) * W];
    if (e[0] != 0) spread((e[0] - t0) * 1e-3, (e[2] - t0) * 1e-3, 4);
  }
  auto at = [&](unsigned long long v) { return (static_cast<double>(v) - static_cast<double>(t0)) * 1e-3; };
  std::vector<double> ready[2], mma[2], post[2], prep[2], reduce[2], swiglu, wait, flight, ring, issue, land, issue_by[2];
  double busy = 0.0, pre = 0.0, waited = 0.0;
  c.first_begin[0] = c.first_begin[1] = 1e30;
  for (int u = 0; u < IGNIS_MOE_TRACE_UNITS; ++u) {
    const unsigned long long *e = &r[static_cast<std::size_t>(u) * W];
    if (e[2] == 0) continue;
    const int kind = static_cast<int>(e[1] & 0xFF);
    const int expert = static_cast<int>(e[1] >> 8 & 0xFF);
    const double b = at(e[2]), rd = at(e[3]), m = at(e[4]), en = at(e[5]);
    ++c.units[kind];
    ready[kind].push_back(rd - b);
    mma[kind].push_back(m - rd);
    post[kind].push_back(en - m);
    busy += m - rd;
    pre += rd - b;
    if (static_cast<int>(c.chain.size()) <= expert) c.chain.resize(expert + 1, {1e30, 0.0, 0.0, 1e30, 0.0});
    std::array<double, 5> &ch = c.chain[expert];
    if (kind == 0) {
      ch[0] = std::min(ch[0], b);
      ch[1] = std::max(ch[1], en);
      ch[2] = std::max(ch[2], en);
    } else {
      ch[3] = std::min(ch[3], b);
      ch[4] = std::max(ch[4], en);
    }
    c.first_begin[kind] = std::min(c.first_begin[kind], b);
    c.last_end[kind] = std::max(c.last_end[kind], en);
    spread(b, rd, 0);
    spread(rd, m, 1);
    spread(m, en, 2);
    if (staged) {
      wait.push_back(e[6] * 1e-3);
      if (e[12] != 0) {
        flight.push_back(at(e[13]) - at(e[12]));
        ring.push_back(at(e[14]) - at(e[13]));
        issue.push_back(at(e[15]) - at(e[14]));
        issue_by[kind].push_back(at(e[15]) - at(e[14]));
        if (kind == 0 && e[6] * 1e-3 > 0.1 && e[8] != 0) land.push_back(at(e[8]) - at(e[15]));
      }
      if (e[8] != 0) {
        prep[kind].push_back(at(e[9]) - at(e[8]));
        spread(at(e[8]), at(e[9]), 3);
        waited += at(e[9]) - at(e[8]);
      }
      if (e[10] != 0) {
        reduce[kind].push_back(at(e[11]) - at(e[10]));
        spread(at(e[10]), at(e[11]), 3);
        waited += at(e[11]) - at(e[10]);
      }
    } else {
      if (kind == 0 && e[6] == 1) swiglu.push_back(en - m);
      if (kind == 1) {
        const double w = e[6] * 1e-3;
        waited += w;
        wait.push_back(w);
        spread(b, b + w, 3);
      }
    }
  }
  for (int k = 0; k < 2; ++k) {
    c.ready[k] = median_of(ready[k]);
    c.mma[k] = median_of(mma[k]);
    c.post[k] = median_of(post[k]);
    c.prep[k] = median_of(prep[k]);
    c.reduce[k] = median_of(reduce[k]);
  }
  {
    c.prod_flight = median_of(flight);
    c.prod_ring = median_of(ring);
    c.prod_issue = median_of(issue);
    c.issue_kind[0] = median_of(issue_by[0]);
    c.issue_kind[1] = median_of(issue_by[1]);
    c.landing = median_of(land);
  }
  c.swiglu_post = median_of(swiglu);
  c.wait_median = median_of(wait);
  c.wait_max = wait.empty() ? 0.0 : *std::max_element(wait.begin(), wait.end());
  c.mma_busy = ctas > 0 ? busy / (ctas * c.span) : 0.0;
  c.pre_share = ctas > 0 ? pre / (ctas * c.span) : 0.0;
  c.wait_share = ctas > 0 ? waited / (ctas * c.span) : 0.0;
  return c;
}

void print_trace(const char *what, int tokens, std::vector<CallTrace> calls) {
  std::sort(calls.begin(), calls.end(), [](const CallTrace &a, const CallTrace &b) { return a.span < b.span; });
  const CallTrace &m = calls[calls.size() / 2];
  std::printf("  trace, %d token(s), %s: median call of %zu: span %.1f us (spans %.1f..%.1f); CTA entry skew %.1f, "
              "entry to first ticket %.2f us\n",
              tokens, what, calls.size(), m.span, calls.front().span, calls.back().span, m.entry_skew, m.setup);
  const char *pre = m.staged ? "waiting for the operand" : "begin to ready";
  for (int k = 0; k < 2; ++k) {
    std::printf("    %s %d units: %s %.2f, multiply %.2f, to end %.2f us", k == 0 ? "gate/up" : "down", m.units[k], pre,
                m.ready[k], m.mma[k], m.post[k]);
    if (m.staged) std::printf("; aux prepare %.2f, reduce %.2f us", m.prep[k], m.reduce[k]);
    if (!m.staged && k == 0) std::printf(", SwiGLU arrivals to end %.2f", m.swiglu_post);
    std::printf(" (medians); first begins %.1f, last ends %.1f us\n", m.first_begin[k], m.last_end[k]);
  }
  if (m.staged) {
    std::printf("    aux warps' stage wait: median %.2f, max %.2f us; producer: in-flight wait %.2f, ring wait %.2f, issue "
                "%.2f (gate/up %.2f, down %.2f) us; copies issued to seen (gate/up items waited for) %.2f us (medians)\n",
                m.wait_median, m.wait_max, m.prod_flight, m.prod_ring, m.prod_issue, m.issue_kind[0], m.issue_kind[1],
                m.landing);
    std::printf("    CTA time: mma warps multiplying %.0f%%, waiting for an operand %.0f%%; aux warps busy %.0f%%\n",
                100.0 * m.mma_busy, 100.0 * m.pre_share, 100.0 * m.wait_share);
  } else {
    std::printf("    waiting (down units for h): median %.2f, max %.2f us\n", m.wait_median, m.wait_max);
    std::printf("    CTA time: multiplying %.0f%%, begin to ready %.0f%%, waiting for h %.0f%%\n", 100.0 * m.mma_busy,
                100.0 * m.pre_share, 100.0 * m.wait_share);
  }
  std::printf("    per expert (us from the first entry): gate/up first begin .. last end | down first begin .. last end\n");
  for (std::size_t u = 0; u < m.chain.size(); ++u) {
    std::printf("      u%-2zu %5.1f .. %5.1f | %5.1f .. %5.1f\n", u, m.chain[u][0], m.chain[u][1], m.chain[u][3], m.chain[u][4]);
  }
  std::printf("    us  | units: pre  multiply  post  %s | CTAs alive\n", m.staged ? "aux" : "h-wait");
  for (std::size_t b = 0; b < m.bins.size(); ++b) {
    std::printf("    %3zu | %10.1f %9.1f %5.1f %7.1f | %5.0f\n", b, m.bins[b][0], m.bins[b][1], m.bins[b][2], m.bins[b][3],
                m.bins[b][4]);
  }
}

}  // namespace

int main(int argc, char **argv) {
  bool check_floor = false, decode_only = false, traced = false, router_prefill = false, prefill_only = false, verify = false;
  std::vector<int> chunks = {2048};  // --chunks: the prefill leg's tokens a call
  double skew = 0.0;                 // --skew: the prefill routing's popularity spread
  std::string only_prefill_route;    // --prefill-route f16|w8a8: that prefill route alone
  std::string only_route;  // --route registers|selected|tickets|clusters: that decode route alone
  std::string pool_path;   // --pool <file>: real expert records (dump_expert_pool) for the routes
  std::vector<int> widths = {1, 2, 3};
  double shared = 0.0;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    check_floor = check_floor || a == "--check-floor";
    decode_only = decode_only || a == "--decode-only";
    prefill_only = prefill_only || a == "--prefill-only";
    if (a == "--skew" && i + 1 < argc) skew = std::atof(argv[++i]);
    if (a == "--prefill-route" && i + 1 < argc) only_prefill_route = argv[++i];
    if (a == "--chunks" && i + 1 < argc) {
      chunks.clear();
      for (const char *p = argv[++i]; *p != '\0';) {
        char *end = nullptr;
        const long t = std::strtol(p, &end, 10);
        if (end == p || t < 1 || t > 16384) {
          std::fprintf(stderr, "FATAL: --chunks takes widths 1..16384 separated by commas\n");
          return 2;
        }
        chunks.push_back(static_cast<int>(t));
        p = *end == ',' ? end + 1 : end;
      }
    }
    traced = traced || a == "--trace";
    router_prefill = router_prefill || a == "--router-prefill";
    verify = verify || a == "--verify";
    if (a == "--route" && i + 1 < argc) only_route = argv[++i];
    if (a == "--pool" && i + 1 < argc) pool_path = argv[++i];
    if (a == "--shared" && i + 1 < argc) shared = std::atof(argv[++i]);
    if (a == "--tokens" && i + 1 < argc) {
      widths.clear();
      for (const char *p = argv[++i]; *p != '\0';) {
        char *end = nullptr;
        const long t = std::strtol(p, &end, 10);
        if (end == p || t < 1 || t > IGNIS_MOE_DECODE_MAX_TOKENS) {
          std::fprintf(stderr, "FATAL: --tokens takes widths 1..%d separated by commas\n", IGNIS_MOE_DECODE_MAX_TOKENS);
          return 2;
        }
        widths.push_back(static_cast<int>(t));
        p = *end == ',' ? end + 1 : end;
      }
    }
  }
  std::setvbuf(stdout, nullptr, _IONBF, 0);  // every line out as it is printed, even if a launch dies
  int devices = 0;
  MOE_CUDA(cudaGetDeviceCount(&devices));
  cudaDeviceProp prop{};
  MOE_CUDA(cudaGetDeviceProperties(&prop, 0));
  const double roof = theoretical_dram_gbs();
  const double sustained = measured_read_gbs();
  std::printf("MoE microbenchmark on %s: DRAM roofline %.0f GB/s (theoretical), streaming read %.0f GB/s (%.0f%%), L2 %d MB\n",
              prop.name, roof, sustained, 100.0 * sustained / roof, prop.l2CacheSize >> 20);

  int real_layer = -1;
  const auto pool = pool_path.empty() ? make_pool(kPool, 0) : load_pool(pool_path, &real_layer);
  const int pool_size = pool->size;
  {
    double gk = 0.0, dk = 0.0;
    for (int i = 0; i < pool_size; ++i) {
      gk += pool->slots[i * 2 + IGNIS_MOE_PROJ_GATE_UP].k2 / 2.0;
      dk += pool->slots[i * 2 + IGNIS_MOE_PROJ_DOWN].k2 / 2.0;
    }
    if (real_layer >= 0) {
      std::printf("  pool: layer %d of the artifact, %d experts, mean K gate/up %.3f, down %.3f\n", real_layer, pool_size,
                  gk / pool_size, dk / pool_size);
    } else {
      std::printf("  pool: %d synthetic experts, mean K gate/up %.3f, down %.3f (study: 2.48 / 2.47)\n", pool_size,
                  gk / pool_size, dk / pool_size);
    }
  }
  DeviceBytes d_slots(pool->slots.size() * sizeof(ignis_moe_slot));
  upload(d_slots, pool->slots);
  DeviceBytes workspace(ignis_moe_workspace_bytes(&kGeometry, IGNIS_MOE_DECODE_MAX_TOKENS, 64)), acc(64 * kH * 8);
  const ignis_moe_workspace ws{workspace.p, IGNIS_MOE_DECODE_MAX_TOKENS, 64, IGNIS_MOE_DECODE_TICKETS, kGeometry};
  MOE_RC(ignis_moe_workspace_init(&ws, acc.as<int64_t>(), nullptr));
  const std::vector<uint16_t> x = make_tokens(8, 31, 2.0f);
  DeviceBytes dx(x.size() * 2);
  upload(dx, x);

  // Device time per call: `calls` launches captured in one CUDA graph and replayed, so WDDM's
  // per-launch submission cost (several us) is not measured -- the engine runs decode as graphs.
  cudaStream_t bench_stream;
  MOE_CUDA(cudaStreamCreateWithFlags(&bench_stream, cudaStreamNonBlocking));
  auto time_us = [&](int calls, const std::function<void(int, cudaStream_t)> &launch) {
    for (int c = 0; c < 4; ++c) launch(c, bench_stream);  // first-call setup outside the capture
    MOE_CUDA(cudaStreamSynchronize(bench_stream));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    MOE_CUDA(cudaStreamBeginCapture(bench_stream, cudaStreamCaptureModeGlobal));
    for (int c = 0; c < calls; ++c) launch(c, bench_stream);
    MOE_CUDA(cudaStreamEndCapture(bench_stream, &graph));
    MOE_CUDA(cudaGraphInstantiate(&exec, graph, 0));
    MOE_CUDA(cudaGraphLaunch(exec, bench_stream));  // warm-up, also cycles the L2
    cudaEvent_t a, b;
    MOE_CUDA(cudaEventCreate(&a));
    MOE_CUDA(cudaEventCreate(&b));
    const int replays = 3;
    MOE_CUDA(cudaEventRecord(a, bench_stream));
    for (int r = 0; r < replays; ++r) MOE_CUDA(cudaGraphLaunch(exec, bench_stream));
    MOE_CUDA(cudaEventRecord(b, bench_stream));
    MOE_CUDA(cudaEventSynchronize(b));
    float ms = 0.0f;
    MOE_CUDA(cudaEventElapsedTime(&ms, a, b));
    MOE_CUDA(cudaGraphExecDestroy(exec));
    MOE_CUDA(cudaGraphDestroy(graph));
    return 1e3 * ms / (calls * replays);
  };

  // GitHub #837: the router at a prompt chunk's widths, the selection with it and the logits alone,
  // each call on the next of 40 router weights (a prompt's layers), against the FP32 FMA floor;
  // GitHub #930: on both routes, the tensor cores' against the BF16 MMA floor.
  if (router_prefill) {
    MOE_RC(ignis_moe_prepare(&kGeometry));
    const int copies = 40, widest = 8192;
    const std::size_t wbytes = static_cast<std::size_t>(kE) * kH * 2;
    DeviceBytes rw(wbytes * copies), ids(static_cast<std::size_t>(widest) * kTop * 4),
        w(static_cast<std::size_t>(widest) * kTop * 4), logits(static_cast<std::size_t>(widest) * kE * 4);
    const std::vector<uint16_t> rx = make_tokens(widest, 33, 2.0f);
    DeviceBytes drx(rx.size() * 2);
    upload(drx, rx);
    std::vector<uint16_t> weights(wbytes / 2 * copies);
    for (std::size_t i = 0; i < weights.size(); ++i) weights[i] = f32_to_bf16(hash_uniform(34, i, 0.05f));
    upload(rw, weights);
    for (int tokens : {17, 512, 2048, 4096, 8192}) {
      const auto weight = [&](int c) { return static_cast<char *>(rw.p) + (c % copies) * wbytes; };
      const double us = time_us(copies, [&](int c, cudaStream_t st) {
        MOE_RC(ignis_moe_router(&kGeometry, drx.p, tokens, weight(c), ids.as<int32_t>(), w.as<float>(), logits.as<float>(), st));
      });
      const double only = time_us(copies, [&](int c, cudaStream_t st) {
        MOE_RC(ignis_moe_router_logits(&kGeometry, drx.p, tokens, weight(c), logits.as<float>(), st));
      });
      const double mma = time_us(copies, [&](int c, cudaStream_t st) {
        MOE_RC(ignis_moe_router_prefill(&kGeometry, drx.p, tokens, weight(c), ids.as<int32_t>(), w.as<float>(),
                                        logits.as<float>(), st));
      });
      const double mma_only = time_us(copies, [&](int c, cudaStream_t st) {
        MOE_RC(ignis_moe_router_logits_prefill(&kGeometry, drx.p, tokens, weight(c), logits.as<float>(), st));
      });
      // An FMA is 2 FLOP; 104.8 TFLOPS of FP32 and 209.5 of BF16 MMA with FP32 accumulate are the RTX
      // 5090's nominal rates.
      const double floor_us = 2.0 * tokens * kE * kH / 104.8e12 * 1e6;
      const double mma_floor_us = 2.0 * tokens * kE * kH / 209.5e12 * 1e6;
      std::printf("  router, %d tokens: FP32 chain %.1f us (logits alone %.1f us; FP32 floor %.1f us = %.1f%% of it); "
                  "tensor cores %.1f us (logits alone %.1f us; MMA floor %.1f us = %.1f%% of it); %.2fx\n",
                  tokens, us, only, floor_us, 100.0 * floor_us / only, mma, mma_only, mma_floor_us,
                  100.0 * mma_floor_us / mma_only, us / mma);
    }
    return 0;
  }

#ifdef IGNIS_TEST_QWEN4_35B_A3B
  if (verify) {
    const int most = IGNIS_MOE_VERIFY_MAX_TOKENS, calls = 64;
    const std::vector<uint16_t> rx = make_tokens(most, 35, 2.0f);
    DeviceBytes drx(rx.size() * 2);
    upload(drx, rx);
    ignis_moe_workspace wsv = ws;
    wsv.decode_route = IGNIS_MOE_DECODE_SELECTED;
    for (int rows : {8, 12, 16, 24, 32, 48, 64}) {
      if (distinct_of(rows, shared) > pool_size) continue;
      const std::vector<int32_t> ids = make_calls(calls, rows, pool_size, 0, shared);
      const std::vector<float> w(ids.size(), 0.1f);
      DeviceBytes dids(ids.size() * 4), dw(w.size() * 4);
      upload(dids, ids);
      upload(dw, w);
      const auto at = [&](int c, int row) { return (static_cast<std::size_t>(c) * rows + row) * kTop; };
      const double launches = time_us(calls, [&](int c, cudaStream_t st) {
        for (int row = 0; row < rows; row += 8) {
          MOE_RC(ignis_moe_experts_decode(drx.as<uint16_t>() + static_cast<std::size_t>(row) * kH, std::min(8, rows - row),
                                          dids.as<int32_t>() + at(c, row), dw.as<float>() + at(c, row),
                                          d_slots.as<ignis_moe_slot>(), &wsv, acc.as<int64_t>() + static_cast<std::size_t>(row) * kH, st));
        }
      });
      const double one = time_us(calls, [&](int c, cudaStream_t st) {
        MOE_RC(ignis_moe_experts_verify(drx.p, rows, dids.as<int32_t>() + at(c, 0), dw.as<float>() + at(c, 0),
                                        d_slots.as<ignis_moe_slot>(), &wsv, acc.as<int64_t>(), st));
      });
      std::printf("  verify, %d rows, %d distinct experts: launches of 8 %.1f us, one launch %.1f us, %.2fx\n", rows,
                  distinct_of(rows, shared), launches, one, launches / one);
    }
    return 0;
  }
#endif

  // Every decode route (the workspace's decode_route), in one process so they compare; the floor
  // counts as met if one meets it.
  bool floor_ok = false;
  std::vector<uint32_t> routes = {IGNIS_MOE_DECODE_REGISTERS, IGNIS_MOE_DECODE_SELECTED, IGNIS_MOE_DECODE_TICKETS};
  if (ignis_moe_decode_cluster_size(&kGeometry) > 0) {
    routes.push_back(IGNIS_MOE_DECODE_CLUSTERS);
  } else {
    std::printf("  (this device runs no decode cluster: the clusters route is not measured)\n");
  }
  for (const uint32_t route : routes) {
    const char *names[] = {"tickets", "clusters", "registers", "selected"};
    if (prefill_only || (!only_route.empty() && only_route != names[route])) continue;
    ignis_moe_workspace wsr = ws;
    wsr.decode_route = route;
    std::printf("  decode route: %s\n", decode_route_name(route).c_str());
    for (int tokens : widths) {
      const int calls = 320;
      const std::vector<int32_t> ids = make_calls(calls, tokens, pool_size, 0, shared);
      std::vector<float> w(ids.size(), 0.1f);
      DeviceBytes dids(ids.size() * 4), dw(w.size() * 4);
      upload(dids, ids);
      upload(dw, w);
      // Bytes one call reads: each distinct expert's two records (data, no padding) and x.
      double bytes = 0.0;
      for (int c = 0; c < calls; ++c) {
        std::vector<int32_t> u(ids.begin() + static_cast<std::ptrdiff_t>(c) * tokens * kTop,
                               ids.begin() + static_cast<std::ptrdiff_t>(c + 1) * tokens * kTop);
        std::sort(u.begin(), u.end());
        u.erase(std::unique(u.begin(), u.end()), u.end());
        for (int32_t e : u) bytes += static_cast<double>(pool->data_bytes[e]);
        bytes += tokens * kH * 2.0;
      }
      bytes /= calls;
      const double us = time_us(calls, [&](int c, cudaStream_t st) {
        MOE_RC(ignis_moe_experts_decode(dx.p, tokens, dids.as<int32_t>() + static_cast<std::size_t>(c) * tokens * kTop,
                                        dw.as<float>() + static_cast<std::size_t>(c) * tokens * kTop,
                                        d_slots.as<ignis_moe_slot>(), &wsr, acc.as<int64_t>(), st));
      });
      const double gbs = bytes / (us * 1e-6) / 1e9;
      std::printf("  routed decode, %d token(s), %d distinct experts: %.1f us per layer, %.2f MB read, %.0f GB/s = %.1f%% of roofline (%.1f%% of streaming read)\n",
                  tokens, distinct_of(tokens, shared), us, bytes / 1e6, gbs, 100.0 * gbs / roof, 100.0 * gbs / sustained);
      if (tokens == 1 && gbs >= kDecodeFloor * roof) floor_ok = true;
    }

    // Diagnostics for the 1-token decode: the same experts every call (weights in the L2, so the
    // DRAM is out of the picture), and pools of one K class (all K = 2 against all K = 4: twice the
    // bytes for the same weights -- time that follows the bytes is memory-bound, time that does not
    // is compute- or latency-bound).
    auto decode_us = [&](const Pool &pl, int windows, double *mb, int tokens = 1) {
      DeviceBytes slots(pl.slots.size() * sizeof(ignis_moe_slot));
      upload(slots, pl.slots);
      const int calls = 256;
      const std::vector<int32_t> ids = make_calls(calls, tokens, pl.size, windows, shared);
      std::vector<float> w(ids.size(), 0.1f);
      DeviceBytes dids(ids.size() * 4), dw(w.size() * 4);
      upload(dids, ids);
      upload(dw, w);
      double bytes = 0.0;
      for (int c = 0; c < calls; ++c) {
        std::vector<int32_t> u(ids.begin() + static_cast<std::ptrdiff_t>(c) * tokens * kTop,
                               ids.begin() + static_cast<std::ptrdiff_t>(c + 1) * tokens * kTop);
        std::sort(u.begin(), u.end());
        u.erase(std::unique(u.begin(), u.end()), u.end());
        for (int32_t e : u) bytes += static_cast<double>(pl.data_bytes[e]);
      }
      *mb = bytes / calls / 1e6;
      return time_us(calls, [&](int c, cudaStream_t st) {
        MOE_RC(ignis_moe_experts_decode(dx.p, tokens, dids.as<int32_t>() + static_cast<std::size_t>(c) * tokens * kTop,
                                        dw.as<float>() + static_cast<std::size_t>(c) * tokens * kTop, slots.as<ignis_moe_slot>(),
                                        &wsr, acc.as<int64_t>(), st));
      });
    };
    {
      double mb = 0.0;
      const double l2 = decode_us(*pool, 1, &mb);
      std::printf("  diagnostic: 1-token decode with its experts L2-resident: %.1f us (%.2f MB)\n", l2, mb);
      // The same at the other widths timed: what is left when the DRAM is out of the picture.
      for (int tokens : widths) {
        if (tokens == 1) continue;
        const double us = decode_us(*pool, 1, &mb, tokens);
        std::printf("  diagnostic: %d-token decode with its experts L2-resident: %.1f us (%.2f MB)\n", tokens, us, mb);
      }
      for (uint32_t k2 : {4u, 8u}) {
        const auto uniform = make_pool(128, k2);
        const double us = decode_us(*uniform, 0, &mb);
        std::printf("  diagnostic: 1-token decode, every projection at K = %g: %.1f us for %.2f MB = %.0f GB/s\n", k2 / 2.0, us, mb,
                    mb * 1e6 / (us * 1e-6) / 1e9);
      }
    }

    // The phase trace: a graph of 64 calls as the timing above runs them, eight of them traced
    // (each into its own buffer), replayed once to warm up and once more to read.
    if (traced && route != IGNIS_MOE_DECODE_CLUSTERS) {
      for (int tokens : {1, 3}) {
        for (int windows : {0, 1}) {
          const int calls = 64, first = 40, n_traced = 8;
          const std::vector<int32_t> ids = make_calls(calls, tokens, pool_size, windows, shared);
          std::vector<float> w(ids.size(), 0.1f);
          DeviceBytes dids(ids.size() * 4), dw(w.size() * 4), tr(static_cast<std::size_t>(n_traced) * IGNIS_MOE_TRACE_BYTES);
          upload(dids, ids);
          upload(dw, w);
          auto launch = [&](int c, cudaStream_t st) {
            const int32_t *i = dids.as<int32_t>() + static_cast<std::size_t>(c) * tokens * kTop;
            const float *wt = dw.as<float>() + static_cast<std::size_t>(c) * tokens * kTop;
            if (c >= first && c < first + n_traced) {
              auto *buf = reinterpret_cast<unsigned long long *>(static_cast<char *>(tr.p) +
                                                                 static_cast<std::size_t>(c - first) * IGNIS_MOE_TRACE_BYTES);
              MOE_CUDA(cudaMemsetAsync(buf, 0, IGNIS_MOE_TRACE_BYTES, st));
              MOE_RC(ignis_moe_experts_decode_trace(dx.p, tokens, i, wt, d_slots.as<ignis_moe_slot>(), &wsr, acc.as<int64_t>(),
                                                    buf, st));
            } else {
              MOE_RC(ignis_moe_experts_decode(dx.p, tokens, i, wt, d_slots.as<ignis_moe_slot>(), &wsr, acc.as<int64_t>(), st));
            }
          };
          for (int c = 0; c < 4; ++c) launch(c, bench_stream);
          MOE_CUDA(cudaStreamSynchronize(bench_stream));
          cudaGraph_t graph;
          cudaGraphExec_t exec;
          MOE_CUDA(cudaStreamBeginCapture(bench_stream, cudaStreamCaptureModeGlobal));
          for (int c = 0; c < calls; ++c) launch(c, bench_stream);
          MOE_CUDA(cudaStreamEndCapture(bench_stream, &graph));
          MOE_CUDA(cudaGraphInstantiate(&exec, graph, 0));
          MOE_CUDA(cudaGraphLaunch(exec, bench_stream));
          MOE_CUDA(cudaGraphLaunch(exec, bench_stream));
          MOE_CUDA(cudaStreamSynchronize(bench_stream));
          std::vector<CallTrace> reduced;
          for (int t = 0; t < n_traced; ++t) {
            reduced.push_back(reduce_trace(download<unsigned long long>(
                static_cast<char *>(tr.p) + static_cast<std::size_t>(t) * IGNIS_MOE_TRACE_BYTES, IGNIS_MOE_TRACE_BYTES / 8),
                route == IGNIS_MOE_DECODE_TICKETS && tokens <= 4));
          }
          print_trace(windows == 1 ? "experts in the L2" : "experts from DRAM", tokens, reduced);
          MOE_CUDA(cudaGraphExecDestroy(exec));
          MOE_CUDA(cudaGraphDestroy(graph));
        }
      }
    }
  }

  // The other ops, each over copies that together exceed the L2 so the weights come from DRAM.
  if (!decode_only && !prefill_only) {
    // Router at decode: 32 router weights (2.6 MB each).
    const int copies = 32;
    const std::size_t wbytes = static_cast<std::size_t>(kE) * kH * 2;
    DeviceBytes rw(wbytes * copies), ids(8 * kTop * 4), w(8 * kTop * 4), logits(8 * kE * 4);
    MOE_CUDA(cudaMemset(rw.p, 0x3c, wbytes * copies));
    for (int tokens : {1, 3}) {
      const double us = time_us(256, [&](int c, cudaStream_t st) {
        MOE_RC(ignis_moe_router(&kGeometry, dx.p, tokens, static_cast<char *>(rw.p) + (c % copies) * wbytes, ids.as<int32_t>(),
                                w.as<float>(), logits.as<float>(), st));
      });
      const double gbs = wbytes / (us * 1e-6) / 1e9;
      std::printf("  router, %d token(s): %.1f us, %.2f MB read, %.0f GB/s = %.1f%% of roofline\n", tokens, us, wbytes / 1e6, gbs,
                  100.0 * gbs / roof);
    }
  }
  if (!decode_only && !prefill_only) {
    // Shared expert at decode: 32 copies of its three FP8 matrices (4.9 MB a set).
    const int copies = 32;
    const std::size_t gu_bytes = static_cast<std::size_t>(kI) * kH + 256 + kI * 2;  // codes, pad, scales
    const std::size_t dn_bytes = static_cast<std::size_t>(kH) * kI + 256 + kH * 2;
    const std::size_t set = (2 * gu_bytes + dn_bytes + 255) / 256 * 256;
    DeviceBytes weights(set * copies), h(8 * kI * 2), shared(8 * kH * 4);
    MOE_CUDA(cudaMemset(weights.p, 0x22, set * copies));
    const double bytes = 2.0 * kI * kH + 1.0 * kH * kI;
    for (int tokens : {1, 3}) {
      const double us = time_us(256, [&](int c, cudaStream_t st) {
        const char *base = static_cast<const char *>(weights.p) + (c % copies) * set;
        MOE_RC(ignis_moe_shared_expert(&kGeometry, base, base + (gu_bytes + 15) / 16 * 16, base + 2 * ((gu_bytes + 15) / 16 * 16), dx.p, tokens,
                                       h.p, shared.as<float>(), st));
      });
      const double gbs = bytes / (us * 1e-6) / 1e9;
      std::printf("  shared expert (FP8), %d token(s): %.1f us, %.2f MB read, %.0f GB/s = %.1f%% of roofline\n", tokens, us,
                  bytes / 1e6, gbs, 100.0 * gbs / roof);
    }
    // Combine at decode.
    DeviceBytes wg(kH * 2), out(8 * kH * 2);
    MOE_CUDA(cudaMemset(wg.p, 0, kH * 2));
    const double us = time_us(256, [&](int, cudaStream_t st) {
      MOE_RC(ignis_moe_combine(kGeometry.hidden, acc.as<int64_t>(), shared.as<float>(), dx.p, wg.p, 1, out.p, st));
    });
    std::printf("  combine, 1 token: %.1f us\n", us);
  }
  if (!decode_only) {
    // Prefill: routed experts over the pool at each width of --chunks, and (not with
    // --prefill-only) the shared expert's FP8 linears at 2048; TFLOP/s against the FP16 tensor peak
    // with an fp32 accumulator.
    const double peak_tflops = 209.5;  // RTX 5090, dense FP16/BF16 tensor, fp32 accumulate (NVIDIA's figure)
    const int widest = *std::max_element(chunks.begin(), chunks.end());
    DeviceBytes pws(ignis_moe_workspace_bytes(&kGeometry, 1, widest)), pacc(static_cast<std::size_t>(widest) * kH * 8);
    const ignis_moe_workspace pdesc{pws.p, 1, static_cast<uint32_t>(widest), IGNIS_MOE_DECODE_TICKETS, kGeometry};
    MOE_RC(ignis_moe_workspace_init(&pdesc, pacc.as<int64_t>(), nullptr));
    // The popularity of each pool expert, exp(skew z), z a standard normal from the hash.
    std::vector<double> log_pop(pool_size);
    for (int e = 0; e < pool_size; ++e) {
      const double u1 = (hash_u32(7001, e) + 0.5) / 4294967296.0, u2 = (hash_u32(7002, e) + 0.5) / 4294967296.0;
      log_pop[e] = skew * std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
    std::printf("  routed prefill over %d experts, routing %s\n", pool_size,
                skew > 0.0 ? ("skewed (popularity exp(" + std::to_string(skew) + " z))").c_str() : "uniform (t * 37 + r * 32)");
    for (const int tokens : chunks) {
      const std::vector<uint16_t> px = make_tokens(tokens, 32, 2.0f);
      std::vector<int32_t> ids(static_cast<std::size_t>(tokens) * kTop);
      std::vector<double> key(pool_size);
      std::vector<int> order(pool_size);
      for (int t = 0; t < tokens; ++t) {
        int32_t *row = &ids[static_cast<std::size_t>(t) * kTop];
        if (skew <= 0.0) {
          for (int r = 0; r < kTop; ++r) row[r] = (t * 37 + r * 32) % pool_size;
          continue;
        }
        // Top k of log popularity + Gumbel noise: k distinct draws in proportion to the popularity.
        for (int e = 0; e < pool_size; ++e) {
          const double u = (hash_u32(7003 + t, e) + 0.5) / 4294967296.0;
          key[e] = log_pop[e] - std::log(-std::log(u));
        }
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + kTop, order.end(), [&](int a, int b) { return key[a] > key[b]; });
        for (int r = 0; r < kTop; ++r) row[r] = order[r];
      }
      std::vector<int> rows(pool_size, 0);
      for (int32_t e : ids) ++rows[e];
      double weight_bytes = 0.0, mean = 0.0, sq = 0.0;
      int used = 0, most = 0;
      for (int e = 0; e < pool_size; ++e) {
        if (rows[e] == 0) continue;
        ++used;
        weight_bytes += static_cast<double>(pool->data_bytes[e]);
        most = std::max(most, rows[e]);
      }
      for (int e = 0; e < pool_size; ++e) {
        mean += rows[e];
        sq += static_cast<double>(rows[e]) * rows[e];
      }
      mean /= pool_size;
      const double cv = mean > 0.0 ? std::sqrt(std::max(0.0, sq / pool_size - mean * mean)) / mean : 0.0;
      std::vector<float> w(ids.size(), 0.1f);
      DeviceBytes dpx(px.size() * 2), dids(ids.size() * 4), dw(w.size() * 4);
      upload(dpx, px);
      upload(dids, ids);
      upload(dw, w);
      const struct {
        const char *name;
        uint32_t route;
      } prefill_routes[] = {{"f16", IGNIS_MOE_PREFILL_F16},
                            {"w8a8", IGNIS_MOE_PREFILL_W8A8},
#if defined(IGNIS_TEST_QWEN4_35B_A3B)
                            {"w8a8split", IGNIS_MOE_PREFILL_W8A8_SPLIT},  // GitHub #959: W8A8's bits, its split kernels
#endif
      };
      for (const auto &pr : prefill_routes) {
        if (!only_prefill_route.empty() && only_prefill_route != pr.name) continue;
        ignis_moe_workspace prd = pdesc;
        prd.prefill_route = pr.route;
        const double us = time_us(8, [&](int, cudaStream_t st) {
          MOE_RC(ignis_moe_experts_prefill(dpx.p, tokens, dids.as<int32_t>(), dw.as<float>(), d_slots.as<ignis_moe_slot>(), &prd,
                                           pacc.as<int64_t>(), st));
        });
        // One call more on a cleared accumulator, its FNV-1a digest printed: two builds of one route
        // that should compute the same bits on these records compare it (GitHub #940).
        MOE_CUDA(cudaMemset(pacc.p, 0, static_cast<std::size_t>(tokens) * kH * 8));
        MOE_RC(ignis_moe_experts_prefill(dpx.p, tokens, dids.as<int32_t>(), dw.as<float>(), d_slots.as<ignis_moe_slot>(), &prd,
                                         pacc.as<int64_t>(), nullptr));
        MOE_CUDA(cudaDeviceSynchronize());
        uint64_t digest = 1469598103934665603ull;
        for (int64_t v : download<int64_t>(pacc.p, static_cast<std::size_t>(tokens) * kH)) {
          digest = (digest ^ static_cast<uint64_t>(v)) * 1099511628211ull;
        }
        const double flops = 2.0 * tokens * kTop * (static_cast<double>(kH) * 2 * kI + static_cast<double>(kI) * kH);
        std::printf("  routed prefill (%s), %d tokens: %.0f us per layer, %.1f TFLOP/s = %.1f%% of the %.1f FP16 tensor peak; "
                    "weights %.0f MB = %.0f GB/s (%.0f%% of roofline); %d experts with rows, %.1f rows mean (cv %.2f), %d most; "
                    "accumulator digest %016llx\n",
                    pr.name, tokens, us, flops / (us * 1e-6) / 1e12, 100.0 * flops / (us * 1e-6) / 1e12 / peak_tflops, peak_tflops,
                    weight_bytes / 1e6, weight_bytes / (us * 1e-6) / 1e9, 100.0 * weight_bytes / (us * 1e-6) / 1e9 / roof, used,
                    mean, cv, most, static_cast<unsigned long long>(digest));
      }
    }
    if (!prefill_only) {
      const int tokens = 2048;
      const std::vector<uint16_t> px = make_tokens(tokens, 32, 2.0f);
      DeviceBytes dpx(px.size() * 2);
      upload(dpx, px);
      const std::size_t gu_bytes = static_cast<std::size_t>(kI) * kH + 256 + kI * 2;
      DeviceBytes gw(gu_bytes), uw(gu_bytes), dn(static_cast<std::size_t>(kH) * kI + 256 + kH * 2), h(static_cast<std::size_t>(tokens) * kI * 2),
          shared(static_cast<std::size_t>(tokens) * kH * 4);
      MOE_CUDA(cudaMemset(gw.p, 0x22, gu_bytes));
      MOE_CUDA(cudaMemset(uw.p, 0x22, gu_bytes));
      MOE_CUDA(cudaMemset(dn.p, 0x22, dn.bytes));
      const double sus = time_us(8, [&](int, cudaStream_t st) {
        MOE_RC(ignis_moe_shared_expert(&kGeometry, gw.p, uw.p, dn.p, dpx.p, tokens, h.p, shared.as<float>(), st));
      });
      const double sflops = 2.0 * tokens * 3.0 * kH * kI;
      std::printf("  shared expert prefill, %d tokens: %.0f us, %.1f TFLOP/s = %.1f%% of peak\n", tokens, sus,
                  sflops / (sus * 1e-6) / 1e12, 100.0 * sflops / (sus * 1e-6) / 1e12 / peak_tflops);
    }
  }

  std::printf("bench_moe: decode floor (>= %.0f%% of roofline at 1 token, either route) %s\n", 100.0 * kDecodeFloor,
              floor_ok ? "met" : "NOT met");
  return check_floor && !floor_ok ? 1 : 0;
}
