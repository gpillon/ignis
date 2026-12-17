// GitHub #302 (spec flash-next/04, slice S2): OURS -- the Flash-Next QSA attention sublayer
// (kernel/src/flash_next/qsa.cu, qsa_dense.cu) at the real geometry (hidden 2560, 24 query heads,
// 2 KV heads of 256, rotary 64, FP8 projections), on paged K/V of both formats.
//
// Arms:
//   prepare     the norms and rope against a restatement of the checkpoint's BF16 arithmetic.
//   dense       the dense kernel alone, on the pages and on a by-position scratch (bit-identical),
//               against fp64 attention with the bound of its own roundings.
//   layer       qsa::run, three lanes in a paged store per format: one-shot and chunked prefill
//               (a chunk shorter than the hq ring on >= 1024 history, one longer than the ring
//               up to dense_threshold()), decode rounds on S3's sparse route -- the first eager,
//               two replaying captured graphs, the last with the lanes in another order -- and a
//               sparse prefill chunk past dense_threshold(). Every call's K/V rows in the pages
//               against K/V recomputed from x; every BF16 call against fp64 attention over those
//               recomputed K/V on sampled rows; every hq-e8-2b call bit-identical to BF16 while
//               every key it reads is the call's own, else against fp64 attention over the very
//               rows it reads (decoded beforehand from the same store state and the call's own
//               rows), and against the BF16 route within the difference the measured codec error
//               makes between the two fp64 references; the residual window's rows exact after a
//               chunk wider than the ring. GitHub #891: on Qwen4-35B-A3B an hq-e8-2b prompt call's
//               rows read as decode rows (qsa_sparse.h's PromptRows), never bit-identical to BF16:
//               held to fp64 over the rows each row reads.
//   entry       fn_qsa_attention itself on seq pools of both formats: bit-identical to qsa::run,
//               its K/V in its own attention layer's planes and window only, its refusals, and
//               a YaRN table (ADR 0059) reaching qsa::run with its attention factor.
//   fused       (GitHub #306) the grouped q/k/v projection and the gate in the split combine
//               against the unfused launches, bit for bit: output and store, both formats.
//   keys        (GitHub #837) qsa::run_keys leaves every plane of the store as qsa::run does, bit
//               for bit, in fewer kernels: decode rows of one lane and three, a ragged prefill
//               chunk, one wider than the ring and a sparse one past dense_threshold(), both
//               formats, fused and not; GitHub #956: past 8 rows fused, q, k and v in one launch
//               where the card holds the tiled route (qsa::run's tiled launches two fewer).
//   one-row     (GitHub #838) a verify call's rows against the one-row calls at their positions,
//               on two hq-e8-2b stores filled by the same calls: the listed rows each row decodes
//               and the layer's output, within 8 rows and past them. Qwen4-35B-A3B: bit for bit, past
//               8 rows with the projections in launches of 8; with them in one launch, where the card
//               runs the verify route (GitHub #983), within the tolerance, a row's bits the same at
//               12 rows and at 15. Flash-Next keeps its rule until #826 (a later column reads its round's earlier
//               columns as the call's plain rows). GitHub #986: Qwen4-35B-A3B's later columns read the keys
//               their first column decodes the same way from its rows (decode_listed_hq's index): the rows
//               each listed key is read from, through the index, the one-row call's bit for bit.
//   producers   (GitHub #960) prompt chunks on FP8 activations (Batch::fp8_activations) with their
//               producers' codes -- x's given as the mix writes them, the o projection's written by the
//               gate -- against the chunks quantizing them themselves (Batch::producer_codes off): a
//               dense chunk of 70 and a sparse one of 40 past dense_threshold(), both formats, the
//               output and every plane of the store bit for bit, from the same store; on a card with
//               the W8A8 GEMM's image (compute capability 12), the only cards that run them.
//   cuts        (GitHub #891) one lane's prompt in chunks cut three ways, on stores of both formats:
//               every output row and every plane of the store, and on hq-e8-2b the rows a prompt
//               call's rows read against the one-row decode calls' at their positions.
//               Qwen4-35B-A3B: bit for bit; Flash-Next's prompt keeps its rules (printed only).
//
// Bounds. Attention on the same q and K/V: the probabilities are rounded to BF16 for the value
// product while the normalizer is their fp32 sum, and the output is rounded once, so
// |o - o_ref| <= 3 * 2^-9 * A with A = sum_j p_j |v_j| (stated as 2^-7 A; 2^-6 A for the whole
// sublayer, which adds rare BF16 rounding flips of q against the restatement). The gate and
// o_proj propagate it elementwise: y's bound is sum_c |W_ic| B_c + 2^-8 |y_i|, B_c the gated
// element's. The hq route is held to the same bound against the fp64 attention over the rows it
// reads, and to the BF16 route within |y_ref(read rows) - y_ref(exact rows)| plus both bounds:
// the tolerance is the codec error measured on those rows, carried through the same fp64 path.
//
// K rows against the restatement: a projection value one BF16 flip apart (the FP8 linear's fp32
// sum against fp64) moves a rope output by one rounding of its larger product, which can be many
// ulps of a small output after cancellation: the check allows 2^-6 of the head row's largest
// value, and requires 99% of the values bit-exact.

#include "flash_next/fusion.h"
#include "flash_next/gdn.h"
#include "flash_next/heads.h"
#include "flash_next/qsa.h"

#include "flash_next_s2_test_common.h"
#include "flash_next_test_geometry.h"
#include "ignis_fp8_linear.h"
#include "ignis_image_gemm.h"
#include "ignis_seq.h"
#include "ignis_seq_internal.h"

#include "core/arena.h"
#include "ninfer/ops/rope.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace s2_test;
namespace fn = ignis::flash_next;
namespace qsa = ignis::flash_next::qsa;
namespace sparse = ignis::flash_next::sparse;

namespace {

void set_environment(const char *name, const char *value) {
#ifdef _WIN32
  _putenv_s(name, value != nullptr ? value : "");
#else
  if (value != nullptr) {
    setenv(name, value, 1);
  } else {
    unsetenv(name);
  }
#endif
}

constexpr int H = test_geometry::kHidden;
constexpr int QH = test_geometry::kQueryHeads;
constexpr int QPW = qsa::q_proj_width(QH);
constexpr int OW = qsa::out_width(QH);
constexpr int KVH = qsa::kKvHeads;
constexpr int D = qsa::kHeadDim;
constexpr int kSlots = 3;
constexpr int kLogicalPages = 40;  // 2560 tokens a lane
constexpr int kPages = 128;
constexpr int kWidth = 2051;       // dense_threshold() = selection_width()
constexpr int kSparseRows = 40;    // the sparse prefill chunk
constexpr double kScale = 1.0 / 16.0;
constexpr float kEps = 1e-6F;
constexpr int32_t kRecent = 512;  // kGqaHqRecentKeys
#ifdef IGNIS_TEST_QWEN4_35B_A3B
constexpr bool kPromptAsDecode = true;  // GitHub #891: a prompt call's hq rows read as decode rows
#else
constexpr bool kPromptAsDecode = false;  // Flash-Next keeps its rule
#endif

fn::Geometry geometry() {
  fn::Geometry g;
  g.hidden = H;
  g.q_heads = QH;
  g.kv_heads = KVH;
  g.head_dim = D;
  g.rotary_dim = qsa::kRotaryDim;
  g.compress_ratio = 4;
  g.indexer_budget = 2048;
  g.rms_norm_eps = kEps;
  return g;
}

struct Weights {
  Proj q, k, v, o;
  std::vector<uint16_t> q_norm, k_norm;
  std::unique_ptr<DeviceBytes> d_q_norm, d_k_norm;
  fn::QsaWeights view() const {
    fn::QsaWeights w;
    w.q_proj = linear(q);
    w.k_proj = linear(k);
    w.v_proj = linear(v);
    w.o_proj = linear(o);
    w.q_norm = d_q_norm->p;
    w.k_norm = d_k_norm->p;
    return w;
  }
};

void build(Weights &w) {
  const double x_rms = 1.0 / std::sqrt(3.0);
  make_proj(w.q, 201, QPW, H, x_rms, 1.0);
  make_proj(w.k, 203, qsa::kKvWidth, H, x_rms, 1.0);
  make_proj(w.v, 205, qsa::kKvWidth, H, x_rms, 1.0);
  make_proj(w.o, 207, H, OW, 0.3, 1.0);
  w.q_norm = bf16_vector(209, D, -0.25, 0.25);
  w.k_norm = bf16_vector(211, D, -0.25, 0.25);
  w.d_q_norm = device_copy(w.q_norm);
  w.d_k_norm = device_copy(w.k_norm);
}

// ---- the checkpoint's norm + rope, restated -------------------------------------------------

struct Rope {
  float inv_freq[32];
};

// (1 + w) RMSNorm rounded once, then rope on pairs (i, i + 32) of the first 64 in BF16 arithmetic.
std::vector<double> norm_rope(const double *x, const std::vector<uint16_t> &w, const Rope &rope, int32_t position) {
  double ss = 0.0;
  for (int d = 0; d < D; ++d) ss += x[d] * x[d];
  const double r = 1.0 / std::sqrt(ss / D + kEps);
  std::vector<double> n(D);
  for (int d = 0; d < D; ++d) n[d] = bf16r(x[d] * r * (1.0 + bf16_to_f32(w[d])));
  for (int i = 0; i < 32; ++i) {
    const float phi = static_cast<float>(position) * rope.inv_freq[i];
    const double c = bf16r(std::cos(static_cast<double>(phi)));
    const double s = bf16r(std::sin(static_cast<double>(phi)));
    const double x1 = n[i], x2 = n[i + 32];
    n[i] = bf16r(bf16r(x1 * c) + bf16r(-x2 * s));
    n[i + 32] = bf16r(bf16r(x2 * c) + bf16r(x1 * s));
  }
  return n;
}

// ---- inputs, the restated K/V and the paged stores ------------------------------------------

std::vector<uint16_t> token_input(int lane, int32_t position) {
  return bf16_vector(3000 + lane, H, -1.0, 1.0, static_cast<uint64_t>(position) * H);
}

// A lane's K and V rows recomputed from its inputs: [position][KVH][D] each, fp64 of BF16 values.
struct RefKv {
  std::vector<double> k, v;
  void append(const Weights &w, const Rope &rope, int lane, int32_t position) {
    const std::vector<uint16_t> xb = token_input(lane, position);
    const std::vector<double> x = as_double(xb.data(), xb.size());
    std::vector<double> kp = project(w.k, x), vp = project(w.v, x);
    for (double &e : kp) e = bf16r(e);
    for (int h = 0; h < KVH; ++h) {
      const std::vector<double> kr = norm_rope(&kp[static_cast<std::size_t>(h) * D], w.k_norm, rope, position);
      k.insert(k.end(), kr.begin(), kr.end());
    }
    for (double e : vp) v.push_back(bf16r(e));
  }
};

struct Store {
  int32_t format = IGNIS_KV_FORMAT_BF16;
  std::unique_ptr<DeviceBytes> k, v, k_meta, v_meta, res_k, res_v, ring;
  explicit Store(int32_t f) : format(f) {
    const std::size_t rows = static_cast<std::size_t>(kPages) * KVH * 64;
    const std::size_t row_bytes = f == IGNIS_KV_FORMAT_BF16 ? D * 2 : 64;
    for (auto *p : {&k, &v}) *p = std::make_unique<DeviceBytes>(rows * row_bytes);
    if (f == IGNIS_KV_FORMAT_HQ_E8_2B) {
      for (auto *p : {&k_meta, &v_meta}) *p = std::make_unique<DeviceBytes>(rows * 8);
      for (auto *p : {&res_k, &res_v}) *p = std::make_unique<DeviceBytes>(static_cast<std::size_t>(kSlots) * 544 * KVH * D * 2);
      ring = std::make_unique<DeviceBytes>(static_cast<std::size_t>(kSlots) * 16 * 4);
    }
    for (auto *p : {&k, &v, &k_meta, &v_meta, &res_k, &res_v, &ring}) {
      if (*p) MOE_CUDA(cudaMemset((*p)->p, 0, (*p)->bytes));
    }
  }
  qsa::Kv kv(const int32_t *tables) const {
    qsa::Kv out;
    out.kv_format = format;
    out.block_tables = tables;
    out.logical_pages = kLogicalPages;
    out.slots = kSlots;
    out.k = k->p;
    out.v = v->p;
    if (format == IGNIS_KV_FORMAT_HQ_E8_2B) {
      out.k_meta = k_meta->p;
      out.v_meta = v_meta->p;
      out.residual_k = res_k->as<__nv_bfloat16>();
      out.residual_v = res_v->as<__nv_bfloat16>();
      out.ring = ring->as<uint32_t>();
    }
    return out;
  }
  sparse::HqSource hq(const int32_t *tables) const {
    sparse::HqSource s;
    s.k_codes = k->as<uint8_t>();
    s.k_meta = k_meta->as<uint8_t>();
    s.v_codes = v->as<uint8_t>();
    s.v_meta = v_meta->as<uint8_t>();
    s.block_tables = tables;
    s.logical_pages = kLogicalPages;
    s.kv_heads = KVH;
    s.residual_k = res_k->as<__nv_bfloat16>();
    s.residual_v = res_v->as<__nv_bfloat16>();
    s.ring_valid = ring->as<uint32_t>();
    return s;
  }
};

// Rows [0, n) of the lane at block-table row `slot` of a BF16 plane, [n][KVH][D] in fp64.
std::vector<double> plane_rows(const void *plane_dev, std::size_t plane_pages, const std::vector<int32_t> &tables,
                               int logical_pages, int slot, int n) {
  const std::vector<uint16_t> plane = download<uint16_t>(plane_dev, plane_pages * KVH * 64 * D);
  std::vector<double> rows(static_cast<std::size_t>(n) * KVH * D);
  for (int j = 0; j < n; ++j) {
    const int page = tables[static_cast<std::size_t>(slot) * logical_pages + j / 64];
    for (int h = 0; h < KVH; ++h) {
      const std::size_t at = ((static_cast<std::size_t>(page) * KVH + h) * 64 + j % 64) * D;
      for (int d = 0; d < D; ++d) rows[(static_cast<std::size_t>(j) * KVH + h) * D + d] = bf16_to_f32(plane[at + d]);
    }
  }
  return rows;
}

std::vector<double> lane_rows(const Store &s, const std::vector<int32_t> &tables, int slot, int n, bool role_v) {
  return plane_rows((role_v ? s.v : s.k)->p, kPages, tables, kLogicalPages, slot, n);
}

// Rows [first, first + count) against the restated ones: every value within 2^-6 of its head
// row's largest (a flip moved through rope), 99% bit-exact.
void check_rows(const std::string &name, const std::vector<double> &got, const std::vector<double> &want,
                int32_t first, int32_t count) {
  long exact = 0, total = 0;
  bool within = true;
  for (std::size_t row = static_cast<std::size_t>(first) * KVH; row < static_cast<std::size_t>(first + count) * KVH; ++row) {
    double peak = 0.0;
    for (int d = 0; d < D; ++d) peak = std::max(peak, std::fabs(want[row * D + d]));
    for (int d = 0; d < D; ++d) {
      const double e = std::fabs(got[row * D + d] - want[row * D + d]);
      exact += e == 0.0;
      ++total;
      within = within && e <= std::ldexp(peak, -6);
    }
  }
  check(within, name + ": every value within 2^-6 of its head row's largest of the K/V recomputed from x");
  check(exact * 100 >= total * 99, name + ": 99% of the K/V values bit-exact");
}

// ---- the reference of one row and its bounds ------------------------------------------------

struct RowRef {
  std::vector<double> y;      // fp64, unrounded
  std::vector<double> bound;  // a route reading the same K/V rows, against y
};

// sum_c |W[i][c]| b[c] for every output i.
std::vector<double> project_abs(const Proj &p, const std::vector<double> &b) {
  const double *lut = e4m3_lut();
  std::vector<double> y(p.rows);
  for (int r = 0; r < p.rows; ++r) {
    const uint8_t *row = &p.payload[static_cast<std::size_t>(r) * p.cols];
    double s = 0.0;
    for (int c = 0; c < p.cols; ++c) s += std::fabs(lut[row[c]]) * b[c];
    y[r] = s * std::fabs(p.scale[r]);
  }
  return y;
}

// One query row at `position` attending `keys` (ascending) of the K/V rows k, v ([n][KVH][D],
// indexed by position): y in fp64 and the bound of a route that reads these rows against it.
RowRef reference_row(const Weights &w, const Rope &rope, const std::vector<uint16_t> &x_bf16, int32_t position,
                     const std::vector<int32_t> &keys, const std::vector<double> &k, const std::vector<double> &v) {
  const std::vector<double> x = as_double(x_bf16.data(), x_bf16.size());
  std::vector<double> qg = project(w.q, x);
  for (double &e : qg) e = bf16r(e);
  std::vector<double> gated(OW), b(OW);
  for (int h = 0; h < QH; ++h) {
    const std::vector<double> q = norm_rope(&qg[static_cast<std::size_t>(h) * 2 * D], w.q_norm, rope, position);
    const int kvh = h / (QH / KVH);
    std::vector<double> p(keys.size());
    double m = -1e300;
    for (std::size_t i = 0; i < keys.size(); ++i) {
      const std::size_t row = (static_cast<std::size_t>(keys[i]) * KVH + kvh) * D;
      double dot = 0.0;
      for (int d = 0; d < D; ++d) dot += q[d] * k[row + d];
      p[i] = dot * kScale;
      m = std::max(m, p[i]);
    }
    double l = 0.0;
    for (double &e : p) l += (e = std::exp(e - m));
    for (double &e : p) e /= l;
    for (int d = 0; d < D; ++d) {
      double o = 0.0, a = 0.0;
      for (std::size_t i = 0; i < keys.size(); ++i) {
        const std::size_t at = (static_cast<std::size_t>(keys[i]) * KVH + kvh) * D + d;
        o += p[i] * v[at];
        a += p[i] * std::fabs(v[at]);
      }
      const std::size_t c = static_cast<std::size_t>(h) * D + d;
      const double sg = bf16r(sigmoid(qg[static_cast<std::size_t>(h) * 2 * D + D + d]));
      gated[c] = bf16r(bf16r(o) * sg);
      b[c] = sg * std::ldexp(a, -6) + std::ldexp(std::fabs(gated[c]), -8);
    }
  }
  RowRef r;
  r.y = project(w.o, gated);
  r.bound = project_abs(w.o, b);
  for (int i = 0; i < H; ++i) r.bound[i] += std::ldexp(std::fabs(r.y[i]), -8) + 1e-6;
  return r;
}

// Elementwise |got - want| <= bound over rows; reports the worst ratio.
void check_bounded(const std::string &name, const std::vector<std::vector<double>> &got,
                   const std::vector<std::vector<double>> &want, const std::vector<std::vector<double>> &bound) {
  double worst = 0.0, num = 0.0, den = 0.0;
  bool ok = true;
  for (std::size_t r = 0; r < got.size(); ++r) {
    for (std::size_t i = 0; i < got[r].size(); ++i) {
      const double e = std::fabs(got[r][i] - want[r][i]);
      worst = std::max(worst, e / bound[r][i]);
      ok = ok && e <= bound[r][i];
      num += e * e;
      den += want[r][i] * want[r][i];
    }
  }
  std::printf("  %s: %zu rows, relative L2 %.3e, worst %.3f of the bound\n", name.c_str(), got.size(),
              std::sqrt(num / den), worst);
  check(ok, name + ": every element within its bound");
}

std::vector<double> row_of(const std::vector<uint16_t> &y, int row) {
  return as_double(&y[static_cast<std::size_t>(row) * H], H);
}

// The visible tokens a hand-made selection keeps at `position`: everything while at most kWidth
// are visible, else the first 64, every third and the last 48 (always the row's own token).
std::vector<int32_t> selection_at(int32_t position) {
  std::vector<int32_t> list;
  for (int32_t j = 0; j <= position; ++j) {
    if (position < kWidth || j < 64 || j % 3 == 0 || j > position - 48) list.push_back(j);
  }
  return list;
}

}  // namespace

int main() {
  MOE_CUDA(cudaSetDevice(0));
  if (ignis_fp8_linear_prepare() != 0) {
    std::fprintf(stderr, "FATAL: ignis_fp8_linear_prepare: %s\n", ignis_fp8_linear_last_error());
    return EXIT_FAILURE;
  }
  const fn::Geometry g = geometry();
  check(qsa::check_geometry(g) == nullptr, "the real geometry is accepted");
  {
    fn::Geometry other = g;
    other.kv_heads = 4;
    check(qsa::check_geometry(other) != nullptr, "another KV head count is refused");
  }
  const ninfer::ops::RopeFrequencies frequencies = ninfer::ops::rope_linear_frequencies(1e7F, 64);
  const fn::indexer::Rope ix_rope = fn::indexer::rope_from(frequencies);
  Rope rope;
  std::memcpy(rope.inv_freq, ix_rope.inv_freq, sizeof(rope.inv_freq));
  cudaStream_t stream;
  MOE_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  Weights w;
  build(w);
  const fn::QsaWeights wv = w.view();

  // Block tables: every lane's logical pages on distinct, scattered physical pages.
  std::vector<int32_t> tables(static_cast<std::size_t>(kSlots) * kLogicalPages);
  {
    std::vector<int32_t> perm(kPages);
    for (int i = 0; i < kPages; ++i) perm[i] = i;
    std::sort(perm.begin(), perm.end(), [](int32_t a, int32_t b) { return hash_u32(77, a) < hash_u32(77, b); });
    for (std::size_t i = 0; i < tables.size(); ++i) tables[i] = perm[i];
  }
  DeviceBytes d_tables(tables.size() * 4);
  upload(d_tables, tables);
  const int32_t *dt = d_tables.as<int32_t>();
  DeviceBytes d_slots(16 * 4), d_positions(16 * 4);

  // ---- prepare: five rows at scattered positions --------------------------------------------
  {
    const int rows = 5;
    const int32_t positions[rows] = {0, 1, 4097, 65535, 131071};
    std::vector<uint16_t> qg = bf16_vector(301, static_cast<std::size_t>(rows) * QPW, -2.0, 2.0);
    std::vector<uint16_t> k = bf16_vector(303, static_cast<std::size_t>(rows) * qsa::kKvWidth, -2.0, 2.0);
    auto d_qg = device_copy(qg);
    auto d_k = device_copy(k);
    DeviceBytes d_q(static_cast<std::size_t>(rows) * OW * 2);
    upload(d_positions, std::vector<int32_t>(positions, positions + rows));
    MOE_CUDA(cudaDeviceSynchronize());
    fn::Batch batch;
    batch.lanes = rows;
    batch.tokens = 1;
    batch.positions = d_positions.as<int32_t>();
    check(qsa::prepare(g, ix_rope, wv.q_norm, wv.k_norm, batch, d_qg->as<__nv_bfloat16>(), d_q.as<__nv_bfloat16>(),
                       d_k->as<__nv_bfloat16>(), stream) == nullptr,
          "prepare launches");
    MOE_CUDA(cudaStreamSynchronize(stream));
    const std::vector<uint16_t> q_out = download<uint16_t>(d_q.p, static_cast<std::size_t>(rows) * OW);
    const std::vector<uint16_t> k_out = download<uint16_t>(d_k->p, static_cast<std::size_t>(rows) * qsa::kKvWidth);
    long exact = 0, total = 0;
    bool within = true;
    auto compare = [&](const uint16_t *got, const std::vector<double> &want) {
      for (int d = 0; d < D; ++d) {
        const double e = std::fabs(bf16_to_f32(got[d]) - want[d]);
        exact += e == 0.0;
        ++total;
        within = within && e <= std::ldexp(std::fabs(want[d]), -6) + 1e-3;
      }
    };
    for (int r = 0; r < rows; ++r) {
      for (int h = 0; h < QH; ++h) {
        const std::vector<double> x = as_double(&qg[(static_cast<std::size_t>(r) * QH + h) * 2 * D], D);
        compare(&q_out[(static_cast<std::size_t>(r) * QH + h) * D], norm_rope(x.data(), w.q_norm, rope, positions[r]));
      }
      for (int h = 0; h < KVH; ++h) {
        const std::vector<double> x = as_double(&k[(static_cast<std::size_t>(r) * KVH + h) * D], D);
        compare(&k_out[(static_cast<std::size_t>(r) * KVH + h) * D], norm_rope(x.data(), w.k_norm, rope, positions[r]));
      }
    }
    std::printf("  prepare: %ld/%ld values bit-exact\n", exact, total);
    check(within, "prepare: every value within a BF16 rounding flip of the restatement");
    check(exact * 1000 >= total * 995, "prepare: 99.5% of the values bit-exact");
  }

  // ---- dense: the kernel alone, pages and by-position, against fp64 ------------------------
  {
    Store pages(IGNIS_KV_FORMAT_BF16);
    const int32_t n = kWidth;
    std::vector<uint16_t> k = bf16_vector(401, static_cast<std::size_t>(n) * qsa::kKvWidth, -1.0, 1.0);
    std::vector<uint16_t> v = bf16_vector(403, static_cast<std::size_t>(n) * qsa::kKvWidth, -1.0, 1.0);
    auto d_k = device_copy(k);
    auto d_v = device_copy(v);
    // All n rows into lane 1's pages, one append.
    upload(d_slots, std::vector<int32_t>{1});
    upload(d_positions, std::vector<int32_t>{0});
    MOE_CUDA(cudaDeviceSynchronize());
    fn::Batch fill;
    fill.lanes = 1;
    fill.tokens = n;
    fill.slots = d_slots.as<int32_t>();
    fill.positions = d_positions.as<int32_t>();
    check(qsa::append(g, pages.kv(dt), fill, d_k->as<__nv_bfloat16>(), d_v->as<__nv_bfloat16>(), stream) == nullptr,
          "dense: append launches");
    MOE_CUDA(cudaStreamSynchronize(stream));
    const std::vector<double> kh = as_double(k.data(), k.size()), vh = as_double(v.data(), v.size());
    check(lane_rows(pages, tables, 1, n, false) == kh && lane_rows(pages, tables, 1, n, true) == vh,
          "dense: the BF16 append stores every row bit for bit");
    sparse::KvSource paged{pages.k->as<__nv_bfloat16>(), pages.v->as<__nv_bfloat16>(), dt, kLogicalPages, KVH,
                           sparse::KvSource::Mode::Paged};
    sparse::KvSource by_position{d_k->as<__nv_bfloat16>(), d_v->as<__nv_bfloat16>(), nullptr, 0, KVH,
                                 sparse::KvSource::Mode::ByPosition};
    for (auto [first, tokens] : {std::pair{0, 1}, std::pair{0, 77}, std::pair{1000, 130}, std::pair{1900, 151}}) {
      std::vector<uint16_t> q = bf16_vector(405 + first, static_cast<std::size_t>(tokens) * OW, -3.0, 3.0);
      auto d_q = device_copy(q);
      DeviceBytes d_o1(q.size() * 2), d_o2(q.size() * 2);
      upload(d_positions, std::vector<int32_t>{first});
      MOE_CUDA(cudaDeviceSynchronize());
      fn::Batch batch;
      batch.lanes = 1;
      batch.tokens = tokens;
      batch.slots = d_slots.as<int32_t>();
      batch.positions = d_positions.as<int32_t>();
      batch.max_visible = first + tokens;
      check(qsa::attend_dense(g, paged, kSlots, batch, d_q->as<__nv_bfloat16>(), d_o1.as<__nv_bfloat16>(), stream) ==
                    nullptr &&
                qsa::attend_dense(g, by_position, kSlots, batch, d_q->as<__nv_bfloat16>(), d_o2.as<__nv_bfloat16>(),
                                  stream) == nullptr,
            "dense: launches");
      MOE_CUDA(cudaStreamSynchronize(stream));
      const std::vector<uint16_t> o1 = download<uint16_t>(d_o1.p, q.size());
      const std::vector<uint16_t> o2 = download<uint16_t>(d_o2.p, q.size());
      const std::string name = "dense P=" + std::to_string(first) + " T=" + std::to_string(tokens);
      check(o1 == o2, name + ": pages and by-position scratch bit-identical");
      bool ok = true;
      double worst = 0.0;
      for (int t = 0; t < tokens; ++t) {
        for (int h = 0; h < QH; ++h) {
          const int kvh = h / (QH / KVH);
          const uint16_t *qr = &q[(static_cast<std::size_t>(t) * QH + h) * D];
          const int keys = first + t + 1;
          std::vector<double> p(keys);
          double m = -1e300, l = 0.0;
          for (int j = 0; j < keys; ++j) {
            double dot = 0.0;
            for (int d = 0; d < D; ++d) dot += bf16_to_f32(qr[d]) * kh[(static_cast<std::size_t>(j) * KVH + kvh) * D + d];
            p[j] = dot * kScale;
            m = std::max(m, p[j]);
          }
          for (int j = 0; j < keys; ++j) l += (p[j] = std::exp(p[j] - m));
          for (int d = 0; d < D; ++d) {
            double o = 0.0, a = 0.0;
            for (int j = 0; j < keys; ++j) {
              const double vv = vh[(static_cast<std::size_t>(j) * KVH + kvh) * D + d];
              o += p[j] * vv;
              a += p[j] * std::fabs(vv);
            }
            const double e = std::fabs(bf16_to_f32(o1[(static_cast<std::size_t>(t) * QH + h) * D + d]) - o / l);
            const double bound = std::ldexp(a / l, -7) + 1e-30;
            worst = std::max(worst, e / bound);
            ok = ok && e <= bound;
          }
        }
      }
      std::printf("  %s: worst %.3f of the bound 2^-7 sum p|v|\n", name.c_str(), worst);
      check(ok, name + ": every output within 2^-7 sum_j p_j |v_j| of fp64");
    }
  }

  // ---- layer: three lanes, both formats -----------------------------------------------------
  Store bf16_store(IGNIS_KV_FORMAT_BF16), hq_store(IGNIS_KV_FORMAT_HQ_E8_2B);
  const qsa::Kv kv_bf16 = bf16_store.kv(dt), kv_hq = hq_store.kv(dt);
  constexpr int kMaxRows = 1200;
  // The widest call's line, and the one-row arm's verify calls' (up to 15 rows, in launches past 8).
  ninfer::DeviceArena arena(std::max(fn::fn_qsa_attention_scratch_bytes(g, kMaxRows, qsa::kMaxDecodeLanes),
                                     fn::fn_qsa_attention_scratch_bytes(g, 15, 15, fn::verify_launch_rows(g, 15))));
  DeviceBytes d_x(static_cast<std::size_t>(kMaxRows) * H * 2);
  DeviceBytes d_y_bf16(static_cast<std::size_t>(kMaxRows) * H * 2), d_y_hq(static_cast<std::size_t>(kMaxRows) * H * 2);
  DeviceBytes d_sel_tokens(static_cast<std::size_t>(kSparseRows) * kWidth * 4), d_sel_counts(kSparseRows * 4);
  const std::size_t decoded_bytes = std::max({sparse::listed_hq_bytes(g, kSparseRows), sparse::visible_hq_bytes(g, kWidth),
                                              sparse::prompt_hq_bytes(g, kMaxRows, 4096)});
  DeviceBytes d_dec_k(decoded_bytes), d_dec_v(decoded_bytes);
  DeviceBytes d_fresh_k(static_cast<std::size_t>(kMaxRows) * qsa::kKvWidth * 2);
  DeviceBytes d_fresh_v(static_cast<std::size_t>(kMaxRows) * qsa::kKvWidth * 2);
  const int slot_of[kSlots] = {2, 0, 1};
  int32_t frontier[kSlots] = {0, 0, 0};
  RefKv ref[kSlots];

  // One call of both formats. `lists` holds each row's selection, else the call is dense.
  // `check_at`: the call's rows checked against fp64; `same`: the formats must agree bit for bit.
  auto call = [&](const std::string &name, const std::vector<int> &lanes, int tokens,
                  const std::vector<std::vector<int32_t>> *lists, const std::vector<int> &check_at, bool same,
                  cudaGraphExec_t *graphs) {
    const int rows = static_cast<int>(lanes.size()) * tokens;
    // GitHub #891: a Qwen4-35B-A3B prompt call's hq rows read each key as the decode row at their
    // position does, an earlier key of the call through the ring's round trip: never BF16's bits.
    const bool prompt_rows = kPromptAsDecode && tokens > 1;
    same = same && !prompt_rows;
    sparse::PromptRows read_rows;
    std::vector<uint16_t> x(static_cast<std::size_t>(rows) * H);
    std::vector<int32_t> slots, firsts;
    for (std::size_t l = 0; l < lanes.size(); ++l) {
      slots.push_back(slot_of[lanes[l]]);
      firsts.push_back(frontier[lanes[l]]);
      for (int t = 0; t < tokens; ++t) {
        const std::vector<uint16_t> xt = token_input(lanes[l], frontier[lanes[l]] + t);
        std::copy(xt.begin(), xt.end(), x.begin() + (l * tokens + t) * static_cast<std::size_t>(H));
        ref[lanes[l]].append(w, rope, lanes[l], frontier[lanes[l]] + t);
      }
    }
    upload(d_x, x);
    upload(d_slots, slots);
    upload(d_positions, firsts);
    fn::Batch batch;
    batch.lanes = static_cast<int32_t>(lanes.size());
    batch.tokens = tokens;
    batch.slots = d_slots.as<int32_t>();
    batch.positions = d_positions.as<int32_t>();
    fn::Selection selection;
    selection.dense = lists == nullptr;
    batch.max_visible = 0;
    for (std::size_t l = 0; l < lanes.size(); ++l) batch.max_visible = std::max(batch.max_visible, firsts[l] + tokens);
    if (lists != nullptr) {
      std::vector<int32_t> tok(static_cast<std::size_t>(rows) * kWidth, -1), counts(rows);
      for (int r = 0; r < rows; ++r) {
        std::copy((*lists)[r].begin(), (*lists)[r].end(), tok.begin() + static_cast<std::size_t>(r) * kWidth);
        counts[r] = static_cast<int32_t>((*lists)[r].size());
      }
      upload(d_sel_tokens, tok);
      upload(d_sel_counts, counts);
      selection.tokens = d_sel_tokens.as<int32_t>();
      selection.counts = d_sel_counts.as<int32_t>();
    }
    MOE_CUDA(cudaDeviceSynchronize());  // pageable uploads may still be in flight for another stream
    // The hq call's rows, decoded before it runs from the same store state with its own K/V as
    // the fresh rows -- the BF16 call's, computed by the same kernels from the same inputs: exactly
    // what the hq call reads.
    std::vector<double> kd, vd;
    auto decode_before_hq = [&]() {
      std::vector<uint16_t> fk, fv;
      for (std::size_t l = 0; l < lanes.size(); ++l) {
        const int n = firsts[l] + tokens;
        for (auto [rows_of, out] : {std::pair{lane_rows(bf16_store, tables, slot_of[lanes[l]], n, false), &fk},
                                    std::pair{lane_rows(bf16_store, tables, slot_of[lanes[l]], n, true), &fv}}) {
          for (std::size_t i = static_cast<std::size_t>(firsts[l]) * qsa::kKvWidth; i < static_cast<std::size_t>(n) * qsa::kKvWidth; ++i) {
            out->push_back(f32_to_bf16(static_cast<float>(rows_of[i])));
          }
        }
      }
      upload(d_fresh_k, fk);
      upload(d_fresh_v, fv);
      MOE_CUDA(cudaDeviceSynchronize());
      sparse::HqSource src = hq_store.hq(dt);
      src.fresh_k = d_fresh_k.as<__nv_bfloat16>();
      src.fresh_v = d_fresh_v.as<__nv_bfloat16>();
      sparse::KvSource out;
      const bool listed = lists != nullptr && tokens == 1;
      const sparse::Status st =
          prompt_rows ? sparse::decode_prompt_window_hq(g, src, batch, d_dec_k.as<__nv_bfloat16>(),
                                                        d_dec_v.as<__nv_bfloat16>(), &read_rows, stream)
          : listed    ? sparse::decode_listed_hq(g, src, batch, selection, d_dec_k.as<__nv_bfloat16>(),
                                                 d_dec_v.as<__nv_bfloat16>(), &out, stream)
                      : sparse::decode_visible_hq(g, src, batch, d_dec_k.as<__nv_bfloat16>(), d_dec_v.as<__nv_bfloat16>(),
                                                  &out, stream);
      check(st == nullptr, name + ": decoding the hq call's rows launches");
      MOE_CUDA(cudaStreamSynchronize(stream));
      if (prompt_rows) return;  // the far rows follow the call's append (below)
      const std::size_t n = listed ? static_cast<std::size_t>(rows) * kWidth : static_cast<std::size_t>(batch.max_visible);
      kd = as_double(download<uint16_t>(d_dec_k.p, n * KVH * D).data(), n * KVH * D);
      vd = as_double(download<uint16_t>(d_dec_v.p, n * KVH * D).data(), n * KVH * D);
    };
    for (int f = 0; f < 2; ++f) {
      void *y = f == 0 ? d_y_bf16.p : d_y_hq.p;
      if (f == 1 && !same) decode_before_hq();
      if (graphs != nullptr) {
        MOE_CUDA(cudaGraphLaunch(graphs[f], stream));
        MOE_CUDA(cudaStreamSynchronize(stream));
      } else {
        arena.reset_peak();
        FN_RC(qsa::run(g, f == 0 ? kv_bf16 : kv_hq, ix_rope, wv, batch, d_x.p, selection, y, arena, stream));
        MOE_CUDA(cudaStreamSynchronize(stream));
        // A sparse prefill call under hq-e8-2b also decodes every visible row: S3's plan line.
        const bool s3_line = f == 1 && lists != nullptr && tokens > 1;
        const std::size_t allowed =
            fn::fn_qsa_attention_scratch_bytes(g, rows, std::min(rows, qsa::kMaxDecodeLanes)) +
            (s3_line ? 2 * ((sparse::prompt_hq_bytes(g, rows, batch.max_visible) + 255) / 256 * 256) : 0);
        check(arena.peak_used() <= allowed, name + ": scratch peak within its plan lines");
      }
      if (f == 1 && prompt_rows) {
        check(sparse::decode_prompt_far_hq(g, hq_store.hq(dt), batch, read_rows, stream) == nullptr,
              name + ": decoding the hq call's far rows launches");
        MOE_CUDA(cudaStreamSynchronize(stream));
        const std::size_t n = static_cast<std::size_t>(read_rows.window_row + kRecent + tokens) * KVH * D;
        kd = as_double(download<uint16_t>(d_dec_k.p, n).data(), n);
        vd = as_double(download<uint16_t>(d_dec_v.p, n).data(), n);
      }
    }
    const std::vector<uint16_t> y_bf16 = download<uint16_t>(d_y_bf16.p, static_cast<std::size_t>(rows) * H);
    const std::vector<uint16_t> y_hq = download<uint16_t>(d_y_hq.p, static_cast<std::size_t>(rows) * H);
    if (same) check(y_bf16 == y_hq, name + ": hq-e8-2b bit-identical to BF16 (every key read is the call's own)");

    std::vector<std::vector<double>> got, got_hq, want, bound, want_hq, bound_hq, codec_bound;
    for (std::size_t l = 0; l < lanes.size(); ++l) {
      const int lane = lanes[l];
      const int n = firsts[l] + tokens;
      const std::vector<double> k = lane_rows(bf16_store, tables, slot_of[lane], n, false);
      const std::vector<double> v = lane_rows(bf16_store, tables, slot_of[lane], n, true);
      check_rows(name + " lane " + std::to_string(lane) + " K", k, ref[lane].k, firsts[l], tokens);
      check_rows(name + " lane " + std::to_string(lane) + " V", v, ref[lane].v, firsts[l], tokens);
      for (int r : check_at) {
        if (r / tokens != static_cast<int>(l)) continue;
        const int32_t position = firsts[l] + r % tokens;
        std::vector<int32_t> keys;
        if (lists != nullptr) {
          keys = (*lists)[r];
        } else {
          for (int32_t j = 0; j <= position; ++j) keys.push_back(j);
        }
        const std::vector<uint16_t> xr = token_input(lane, position);
        const RowRef fp64 = reference_row(w, rope, xr, position, keys, ref[lane].k, ref[lane].v);
        got.push_back(row_of(y_bf16, r));
        got_hq.push_back(row_of(y_hq, r));
        want.push_back(fp64.y);
        bound.push_back(fp64.bound);
        if (!same) {
          std::vector<double> kdr = kd, vdr = vd;
          if (prompt_rows) {
            // Row r's keys from the rows it reads: its own plain, the window's within kRecent before
            // it, the far rows' past them.
            kdr.assign(k.size(), 0.0);
            vdr.assign(v.size(), 0.0);
            const int32_t window_first = std::max(0, firsts[l] - kRecent);
            for (int32_t p : keys) {
              const std::size_t to = static_cast<std::size_t>(p) * KVH * D;
              if (p == position) {
                std::copy_n(&k[to], KVH * D, &kdr[to]);
                std::copy_n(&v[to], KVH * D, &vdr[to]);
                continue;
              }
              const std::size_t from =
                  static_cast<std::size_t>(p >= position - kRecent ? read_rows.window_row + (p - window_first) : p) * KVH * D;
              std::copy_n(&kd[from], KVH * D, &kdr[to]);
              std::copy_n(&vd[from], KVH * D, &vdr[to]);
            }
          } else if (lists != nullptr && tokens == 1) {
            // The listed scratch holds row r's i-th listed key at r * width + i: re-index by position.
            kdr.assign(k.size(), 0.0);
            vdr.assign(v.size(), 0.0);
            for (std::size_t i = 0; i < keys.size(); ++i) {
              const std::size_t from = (static_cast<std::size_t>(r) * kWidth + i) * KVH * D;
              const std::size_t to = static_cast<std::size_t>(keys[i]) * KVH * D;
              std::copy_n(&kd[from], KVH * D, &kdr[to]);
              std::copy_n(&vd[from], KVH * D, &vdr[to]);
            }
          }
          const RowRef read = reference_row(w, rope, xr, position, keys, kdr, vdr);
          want_hq.push_back(read.y);
          bound_hq.push_back(read.bound);
          // hq against BF16: the two fp64 references' difference -- the measured codec error of
          // the rows read, carried through attention, gate and o_proj -- plus both routes' bounds.
          std::vector<double> tol(H);
          for (int i = 0; i < H; ++i) tol[i] = std::fabs(read.y[i] - fp64.y[i]) + read.bound[i] + fp64.bound[i];
          codec_bound.push_back(tol);
        }
      }
    }
    check_bounded(name + " (BF16 vs fp64)", got, want, bound);
    if (!same) {
      check_bounded(name + " (hq-e8-2b vs fp64 over the rows it read)", got_hq, want_hq, bound_hq);
      check_bounded(name + " (hq-e8-2b vs BF16, codec tolerance)", got_hq, got, codec_bound);
      double num = 0.0, den = 0.0;
      for (std::size_t r = 0; r < want.size(); ++r) {
        for (int i = 0; i < H; ++i) {
          num += (want_hq[r][i] - want[r][i]) * (want_hq[r][i] - want[r][i]);
          den += want[r][i] * want[r][i];
        }
      }
      std::printf("  %s: the codec's effect on the fp64 output, relative L2 %.3e\n", name.c_str(), std::sqrt(num / den));
    }
    for (std::size_t l = 0; l < lanes.size(); ++l) frontier[lanes[l]] += tokens;
  };

  call("lane A prefill P=0 T=1200 (one shot)", {0}, 1200, nullptr, {0, 1, 63, 64, 65, 600, 1137, 1199}, true, nullptr);
  call("lane A prefill P=1200 T=300 (shorter than the ring, on 1200 keys)", {0}, 300, nullptr, {0, 1, 150, 299}, false,
       nullptr);
  call("lane A prefill P=1500 T=551 (wider than the ring, to dense_threshold)", {0}, 551, nullptr, {0, 38, 39, 300, 550},
       false, nullptr);

  // The residual window after a chunk wider than the ring: sinks and the last 512 keys exact
  // (up to the rotation's round trip), the rest decoded by the codec.
  {
    fn::Batch m;
    m.lanes = 1;
    m.tokens = 1;
    upload(d_slots, std::vector<int32_t>{slot_of[0]});
    upload(d_positions, std::vector<int32_t>{frontier[0] - 1});
    MOE_CUDA(cudaDeviceSynchronize());
    m.slots = d_slots.as<int32_t>();
    m.positions = d_positions.as<int32_t>();
    m.max_visible = frontier[0];
    sparse::KvSource out;
    check(sparse::decode_visible_hq(g, hq_store.hq(dt), m, d_dec_k.as<__nv_bfloat16>(), d_dec_v.as<__nv_bfloat16>(),
                                    &out, stream) == nullptr,
          "window: decode launches");
    MOE_CUDA(cudaStreamSynchronize(stream));
    const int n = frontier[0];
    const std::vector<double> kd = as_double(download<uint16_t>(d_dec_k.p, static_cast<std::size_t>(n) * KVH * D).data(),
                                             static_cast<std::size_t>(n) * KVH * D);
    const std::vector<double> k = lane_rows(bf16_store, tables, slot_of[0], n, false);
    double window_worst = 0.0, codec_least = 1e300, codec_sum = 0.0;
    int codec_rows = 0;
    for (int j = 0; j < n; ++j) {
      for (int h = 0; h < KVH; ++h) {
        double num = 0.0, den = 0.0;
        for (int d = 0; d < D; ++d) {
          const std::size_t at = (static_cast<std::size_t>(j) * KVH + h) * D + d;
          num += (kd[at] - k[at]) * (kd[at] - k[at]);
          den += k[at] * k[at];
        }
        const double rel = std::sqrt(num / den);
        if (j < 32 || j >= n - 512) {
          window_worst = std::max(window_worst, rel);
        } else {
          codec_least = std::min(codec_least, rel);
          codec_sum += rel;
          ++codec_rows;
        }
      }
    }
    std::printf("  window: sink + recent rows worst relative L2 %.3e; codec rows mean %.3e, least %.3e\n",
                window_worst, codec_sum / codec_rows, codec_least);
    check(window_worst <= std::ldexp(1.0, -7), "window: every sink and recent row exact up to the rotation round trip");
    check(codec_least > std::ldexp(1.0, -6), "window: the rows outside it are codec rows");
  }

  call("lane B prefill P=0 T=700", {1}, 700, nullptr, {0, 699}, true, nullptr);
  call("lane C prefill P=0 T=40", {2}, 40, nullptr, {39}, true, nullptr);

  // Decode: S3's sparse route on hand-made selections, rows in the call's lane order.
  auto lists_for = [&](const std::vector<int> &lanes) {
    std::vector<std::vector<int32_t>> lists;
    for (int lane : lanes) lists.push_back(selection_at(frontier[lane]));
    return lists;
  };
  {
    const auto lists = lists_for({0, 1, 2});
    call("decode round 1, 3 lanes, eager", {0, 1, 2}, 1, &lists, {0, 1, 2}, false, nullptr);
  }
  cudaGraphExec_t graphs[2];
  cudaGraph_t captured[2];
  {
    fn::Batch batch;
    batch.lanes = 3;
    batch.tokens = 1;
    batch.slots = d_slots.as<int32_t>();
    batch.positions = d_positions.as<int32_t>();
    batch.max_visible = 4096;
    fn::Selection selection;
    selection.tokens = d_sel_tokens.as<int32_t>();
    selection.counts = d_sel_counts.as<int32_t>();
    for (int f = 0; f < 2; ++f) {
      MOE_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      const int32_t rc = qsa::run(g, f == 0 ? kv_bf16 : kv_hq, ix_rope, wv, batch, d_x.p, selection,
                                  f == 0 ? d_y_bf16.p : d_y_hq.p, arena, stream);
      MOE_CUDA(cudaStreamEndCapture(stream, &captured[f]));
      FN_RC(rc);
      MOE_CUDA(cudaGraphInstantiate(&graphs[f], captured[f], 0));
    }
  }
  {
    const auto lists = lists_for({0, 1, 2});
    call("decode round 2, graph replay", {0, 1, 2}, 1, &lists, {0, 1, 2}, false, graphs);
  }
  {
    const auto lists = lists_for({2, 0, 1});
    call("decode round 3, graph replay, lanes C A B", {2, 0, 1}, 1, &lists, {0, 1, 2}, false, graphs);
  }
  for (int f = 0; f < 2; ++f) {
    MOE_CUDA(cudaGraphExecDestroy(graphs[f]));
    MOE_CUDA(cudaGraphDestroy(captured[f]));
  }

  // GitHub #306, step 6 (fusion.h's Qsa): q, k and v in one grouped GEMV launch and the gate in
  // the split combine, against the three projections and the gate on their own: the output and
  // every plane of the store (pages, metadata, residual window, ring) bit for bit, both formats,
  // one lane and three, each run from the same store over a poisoned arena; 3 kernels fewer. The
  // store is put back after, so the calls below see it as the rounds above left it.
  {
    const auto planes_of = [](const Store &s) {
      std::vector<std::vector<uint8_t>> out;
      for (const auto *p : {&s.k, &s.v, &s.k_meta, &s.v_meta, &s.res_k, &s.res_v, &s.ring}) {
        out.push_back(*p ? download<uint8_t>((*p)->p, (*p)->bytes) : std::vector<uint8_t>{});
      }
      return out;
    };
    const auto put_back = [](const Store &s, const std::vector<std::vector<uint8_t>> &planes) {
      std::size_t i = 0;
      for (const auto *p : {&s.k, &s.v, &s.k_meta, &s.v_meta, &s.res_k, &s.res_v, &s.ring}) {
        if (*p) upload(**p, planes[i]);
        ++i;
      }
      MOE_CUDA(cudaDeviceSynchronize());
    };
    const auto kernels_of = [&](const auto &launch) {
      cudaGraph_t graph = nullptr;
      MOE_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      const int32_t rc = launch();
      MOE_CUDA(cudaStreamEndCapture(stream, &graph));
      std::size_t count = 0;
      MOE_CUDA(cudaGraphGetNodes(graph, nullptr, &count));
      std::vector<cudaGraphNode_t> nodes(count);
      MOE_CUDA(cudaGraphGetNodes(graph, nodes.data(), &count));
      int kernels = 0;
      for (cudaGraphNode_t node : nodes) {
        cudaGraphNodeType type;
        MOE_CUDA(cudaGraphNodeGetType(node, &type));
        kernels += type == cudaGraphNodeTypeKernel ? 1 : 0;
      }
      MOE_CUDA(cudaGraphDestroy(graph));
      return rc == 0 ? kernels : -1;
    };
    for (const std::vector<int> &lanes : {std::vector<int>{1}, std::vector<int>{2, 0, 1}}) {
      const int rows = static_cast<int>(lanes.size());
      const auto lists = lists_for(lanes);
      std::vector<uint16_t> x;
      std::vector<int32_t> slots, firsts, tok(static_cast<std::size_t>(rows) * kWidth, -1), counts(rows);
      for (int r = 0; r < rows; ++r) {
        const int lane = lanes[r];
        const std::vector<uint16_t> xt = token_input(lane, frontier[lane]);
        x.insert(x.end(), xt.begin(), xt.end());
        slots.push_back(slot_of[lane]);
        firsts.push_back(frontier[lane]);
        std::copy(lists[r].begin(), lists[r].end(), tok.begin() + static_cast<std::size_t>(r) * kWidth);
        counts[r] = static_cast<int32_t>(lists[r].size());
      }
      upload(d_x, x);
      upload(d_slots, slots);
      upload(d_positions, firsts);
      upload(d_sel_tokens, tok);
      upload(d_sel_counts, counts);
      MOE_CUDA(cudaDeviceSynchronize());
      fn::Batch batch;
      batch.lanes = rows;
      batch.tokens = 1;
      batch.slots = d_slots.as<int32_t>();
      batch.positions = d_positions.as<int32_t>();
      batch.max_visible = 4096;
      fn::Selection selection;
      selection.tokens = d_sel_tokens.as<int32_t>();
      selection.counts = d_sel_counts.as<int32_t>();
      for (int f = 0; f < 2; ++f) {
        const Store &store = f == 0 ? bf16_store : hq_store;
        const qsa::Kv &kv = f == 0 ? kv_bf16 : kv_hq;
        const std::string name = std::string("fused QSA (") + (f == 0 ? "bf16" : "hq-e8-2b") + "), " +
                                 std::to_string(rows) + " lane(s)";
        const auto before = planes_of(store);
        std::vector<uint16_t> y[2];
        std::vector<std::vector<uint8_t>> after[2];
        int kernels[2] = {};
        for (int fused = 0; fused < 2; ++fused) {
          fn::set_fused(fn::Fusion::Qsa, fused == 1);
          put_back(store, before);
          MOE_CUDA(cudaMemset(arena.base(), 0xFF, arena.capacity()));
          MOE_CUDA(cudaMemset(d_y_bf16.p, 0xFF, d_y_bf16.bytes));
          MOE_CUDA(cudaDeviceSynchronize());
          FN_RC(qsa::run(g, kv, ix_rope, wv, batch, d_x.p, selection, d_y_bf16.p, arena, stream));
          MOE_CUDA(cudaStreamSynchronize(stream));
          y[fused] = download<uint16_t>(d_y_bf16.p, static_cast<std::size_t>(rows) * H);
          after[fused] = planes_of(store);
          kernels[fused] = kernels_of([&] {
            return qsa::run(g, kv, ix_rope, wv, batch, d_x.p, selection, d_y_bf16.p, arena, stream);
          });
        }
        fn::set_fused(fn::Fusion::Qsa, true);
        put_back(store, before);
        const bool finite =
            std::all_of(y[0].begin(), y[0].end(), [](uint16_t v) { return (v & 0x7F80U) != 0x7F80U; });
        check(finite, name + ": the unfused output is finite (the comparison has power)");
        check(y[1] == y[0], name + ": the output is the unfused route's, bit for bit");
        check(after[1] == after[0] && after[0] != before, name + ": the store is the unfused route's, bit for bit");
        check(kernels[0] - kernels[1] == 3, name + ": 3 kernels fewer fused (got " + std::to_string(kernels[0]) +
                                                " and " + std::to_string(kernels[1]) + ")");
      }
    }

    // GitHub #837: the K/V alone. Each case from the same store, run's planes against run_keys',
    // the store put back after; the frontiers do not move.
    const auto keys_case = [&](const std::string &what, const std::vector<int> &lanes, int tokens, bool listed) {
      const int rows = static_cast<int>(lanes.size()) * tokens;
      std::vector<uint16_t> x;
      // The selection's buffers hold kSparseRows rows: a listed case has at most that many.
      std::vector<int32_t> slots, firsts, tok(listed ? static_cast<std::size_t>(rows) * kWidth : 0, -1),
          counts(listed ? rows : 0);
      if (listed && rows > kSparseRows) {
        check(false, what + ": a listed case of at most " + std::to_string(kSparseRows) + " rows");
        return;
      }
      int32_t max_visible = 0;
      for (std::size_t l = 0; l < lanes.size(); ++l) {
        const int lane = lanes[l];
        for (int t = 0; t < tokens; ++t) {
          const std::vector<uint16_t> xt = token_input(lane, frontier[lane] + t);
          x.insert(x.end(), xt.begin(), xt.end());
          if (listed) {
            const int r = static_cast<int>(l) * tokens + t;
            const std::vector<int32_t> list = selection_at(frontier[lane] + t);
            std::copy(list.begin(), list.end(), tok.begin() + static_cast<std::size_t>(r) * kWidth);
            counts[r] = static_cast<int32_t>(list.size());
          }
        }
        slots.push_back(slot_of[lane]);
        firsts.push_back(frontier[lane]);
        max_visible = std::max(max_visible, frontier[lane] + tokens);
      }
      upload(d_x, x);
      upload(d_slots, slots);
      upload(d_positions, firsts);
      if (listed) {
        upload(d_sel_tokens, tok);
        upload(d_sel_counts, counts);
      }
      MOE_CUDA(cudaDeviceSynchronize());
      fn::Batch batch;
      batch.lanes = static_cast<int32_t>(lanes.size());
      batch.tokens = tokens;
      batch.slots = d_slots.as<int32_t>();
      batch.positions = d_positions.as<int32_t>();
      batch.max_visible = tokens == 1 ? 4096 : max_visible;
      fn::Selection selection;
      selection.dense = !listed;
      if (listed) {
        selection.tokens = d_sel_tokens.as<int32_t>();
        selection.counts = d_sel_counts.as<int32_t>();
      }
      for (int f = 0; f < 2; ++f) {
        const Store &store = f == 0 ? bf16_store : hq_store;
        const qsa::Kv &kv = f == 0 ? kv_bf16 : kv_hq;
        const auto before = planes_of(store);
        uint64_t run_tiled[2] = {};  // GitHub #956: qsa::run's tiled launches, unfused and fused
        for (int fused = 0; fused < 2; ++fused) {
          const std::string name = "keys (" + std::string(f == 0 ? "bf16" : "hq-e8-2b") + (fused ? ", fused" : "") +
                                   "), " + what;
          fn::set_fused(fn::Fusion::Qsa, fused == 1);
          std::vector<std::vector<uint8_t>> after[2];
          int kernels[2] = {};
          for (int only_keys = 0; only_keys < 2; ++only_keys) {
            const auto launch = [&] {
              return only_keys ? qsa::run_keys(g, kv, ix_rope, wv, batch, d_x.p, arena, stream)
                               : qsa::run(g, kv, ix_rope, wv, batch, d_x.p, selection, d_y_bf16.p, arena, stream);
            };
            put_back(store, before);
            MOE_CUDA(cudaMemset(arena.base(), 0xFF, arena.capacity()));
            MOE_CUDA(cudaDeviceSynchronize());
            const uint64_t tiled_before = ignis_fp8_linear_tiled_launches();
            FN_RC(launch());
            MOE_CUDA(cudaStreamSynchronize(stream));
            if (only_keys == 0) run_tiled[fused] = ignis_fp8_linear_tiled_launches() - tiled_before;
            after[only_keys] = planes_of(store);
            put_back(store, before);
            kernels[only_keys] = kernels_of(launch);
          }
          check(after[0] != before, name + ": the call writes the store (the comparison has power)");
          check(after[1] == after[0], name + ": the store is run's, bit for bit");
          check(kernels[1] > 0 && kernels[1] < kernels[0], name + ": fewer kernels (got " + std::to_string(kernels[1]) +
                                                               " of run's " + std::to_string(kernels[0]) + ")");
        }
        if (rows > IGNIS_FP8_GEMV_MAX_TOKENS) {
          const uint64_t fewer = ignis_fp8_linear_tiled_here() != 0 ? 2 : 0;
          check(run_tiled[0] - run_tiled[1] == fewer,
                std::string("keys (") + (f == 0 ? "bf16" : "hq-e8-2b") + "), " + what + ": q, k and v in " +
                    (fewer != 0 ? "one launch fused" : "their own launches") + " (tiled launches " +
                    std::to_string(run_tiled[0]) + " and " + std::to_string(run_tiled[1]) + ")");
        }
        fn::set_fused(fn::Fusion::Qsa, true);
        put_back(store, before);
      }
    };
    keys_case("decode, 1 lane", {1}, 1, true);
    keys_case("decode, 3 lanes", {2, 0, 1}, 1, true);
    keys_case("lane C, a ragged prefill chunk of 5", {2}, 5, false);
    keys_case("lane B, a prefill chunk of 600 (wider than the ring)", {1}, 600, false);
    keys_case("lane A, a sparse prefill chunk of 40 past dense_threshold", {0}, kSparseRows, true);

    // GitHub #960: prompt chunks on FP8 activations, with their producers' codes and without. Arms: 0 the
    // route before (Batch::producer_codes off), 1 the codes (x's given, the o projection's by the gate),
    // 2 the gate's alone. Each from the same store, put back after.
    int device = 0, major = 0;
    MOE_CUDA(cudaGetDevice(&device));
    MOE_CUDA(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    if (major < 12 || ignis_image_gemm_prepare() != 0) {
      (void)cudaGetLastError();
      std::printf("  GitHub #960: no W8A8 GEMM image on this card (compute capability %d): its FP8 chunks not run\n", major);
    } else {
      ninfer::DeviceArena fp8_arena(arena.capacity() + fn::fp8_activation_bytes(70, OW) + 4096);
      DeviceBytes xc(static_cast<std::size_t>(70) * H), xs(70 * 4);
      const auto fp8_case = [&](const std::string &what, int lane, int tokens, bool listed) {
        std::vector<uint16_t> x;
        std::vector<int32_t> tok(listed ? static_cast<std::size_t>(tokens) * kWidth : 0, -1), counts(listed ? tokens : 0);
        for (int t = 0; t < tokens; ++t) {
          const std::vector<uint16_t> xt = token_input(lane, frontier[lane] + t);
          x.insert(x.end(), xt.begin(), xt.end());
          if (listed) {
            const std::vector<int32_t> list = selection_at(frontier[lane] + t);
            std::copy(list.begin(), list.end(), tok.begin() + static_cast<std::size_t>(t) * kWidth);
            counts[t] = static_cast<int32_t>(list.size());
          }
        }
        upload(d_x, x);
        upload(d_slots, std::vector<int32_t>{slot_of[lane]});
        upload(d_positions, std::vector<int32_t>{frontier[lane]});
        if (listed) {
          upload(d_sel_tokens, tok);
          upload(d_sel_counts, counts);
        }
        MOE_CUDA(cudaDeviceSynchronize());
        check(ignis_image_quantize_tokens(d_x.p, static_cast<uint32_t>(tokens), H, xc.p, xs.as<float>(), stream) == 0,
              what + ": x's codes by the pass");
        fn::Fp8Activations x_codes;
        x_codes.codes = xc.as<uint8_t>();
        x_codes.scales = xs.as<float>();
        x_codes.cols = H;
        fn::Batch batch;
        batch.lanes = 1;
        batch.tokens = tokens;
        batch.slots = d_slots.as<int32_t>();
        batch.positions = d_positions.as<int32_t>();
        batch.max_visible = frontier[lane] + tokens;
        batch.fp8_activations = true;
        fn::Selection selection;
        selection.dense = !listed;
        if (listed) {
          selection.tokens = d_sel_tokens.as<int32_t>();
          selection.counts = d_sel_counts.as<int32_t>();
        }
        for (int f = 0; f < 2; ++f) {
          const Store &store = f == 0 ? bf16_store : hq_store;
          const qsa::Kv &kv = f == 0 ? kv_bf16 : kv_hq;
          const std::string name = "GitHub #960: " + what + " (" + (f == 0 ? "bf16" : "hq-e8-2b") + ")";
          const auto before = planes_of(store);
          std::vector<uint16_t> y[3];
          std::vector<std::vector<uint8_t>> after[3];
          int kernels[3] = {};
          for (int arm = 0; arm < 3; ++arm) {
            batch.producer_codes = arm != 0;
            // The arm's launches, captured (not run): its passes counted.
            kernels[arm] = kernels_of([&] {
              return qsa::run(g, kv, ix_rope, wv, batch, d_x.p, selection, d_y_bf16.p, fp8_arena, stream,
                              arm == 1 ? &x_codes : nullptr);
            });
            put_back(store, before);
            MOE_CUDA(cudaMemset(fp8_arena.base(), 0xFF, fp8_arena.capacity()));
            MOE_CUDA(cudaMemset(d_y_bf16.p, 0xFF, d_y_bf16.bytes));
            MOE_CUDA(cudaDeviceSynchronize());
            FN_RC(qsa::run(g, kv, ix_rope, wv, batch, d_x.p, selection, d_y_bf16.p, fp8_arena, stream,
                           arm == 1 ? &x_codes : nullptr));
            MOE_CUDA(cudaStreamSynchronize(stream));
            y[arm] = download<uint16_t>(d_y_bf16.p, static_cast<std::size_t>(tokens) * H);
            after[arm] = planes_of(store);
          }
          put_back(store, before);
          const bool finite =
              std::all_of(y[0].begin(), y[0].end(), [](uint16_t v) { return (v & 0x7F80U) != 0x7F80U; });
          check(finite, name + ": the route before's output is finite (the comparison has power)");
          for (int arm : {1, 2}) {
            const std::string how = arm == 1 ? ", with its producers' codes" : ", with the gate's codes alone";
            check(y[arm] == y[0], name + how + ": the output is the route before's, bit for bit");
            check(after[arm] == after[0] && after[0] != before, name + how + ": the store is the route before's, bit for bit");
            // The passes gone (the comparison's power): the query's and the o projection's, or that one; a
            // call whose split combine takes the gate (qsa.cu's `gated`: a listed call not read as decode
            // rows) keeps the o projection's pass.
            const bool as_decode = f == 1 && sparse::prompt_reads_as_decode(g, kv.residual_k != nullptr, batch);
            const bool gate_writes = selection.dense || as_decode || !fn::fused(fn::Fusion::Qsa) ||
                                     sparse::splits_for(g, tokens) <= 1;
            const int fewer = (arm == 1 ? 1 : 0) + (gate_writes ? 1 : 0);
            check(kernels[0] > 0 && kernels[0] - kernels[arm] == fewer,
                  name + how + ": " + std::to_string(fewer) + " launches fewer (got " + std::to_string(kernels[0]) +
                      " and " + std::to_string(kernels[arm]) + ")");
          }
        }
      };
      fp8_case("lane C, a dense FP8 prefill chunk of 70", 2, 70, false);
      fp8_case("lane A, a sparse FP8 prefill chunk of 40 past dense_threshold", 0, kSparseRows, true);
    }
  }

  // A prefill chunk past dense_threshold: every row its own selection, on S3's sparse route.
  {
    std::vector<std::vector<int32_t>> lists;
    for (int t = 0; t < kSparseRows; ++t) lists.push_back(selection_at(frontier[0] + t));
    call("lane A sparse prefill T=40 past dense_threshold", {0}, kSparseRows, &lists, {0, 17, 39}, false, nullptr);
  }

  // ---- entry: fn_qsa_attention on seq pools -------------------------------------------------
  // Attention layer 1 of a three-layer pool, one sequence, dense prefill then a decode token:
  // bit-identical to qsa::run on stores of its own, its rows in layer 1's planes (and, under hq,
  // window) only.
  for (int32_t format : {IGNIS_KV_FORMAT_BF16, IGNIS_KV_FORMAT_HQ_E8_2B}) {
    const std::string fname = format == IGNIS_KV_FORMAT_BF16 ? "entry (bf16)" : "entry (hq-e8-2b)";
    ignis_seq_pool_spec spec{};
    spec.num_kv_heads = KVH;
    spec.head_dim = D;
    spec.kv_format = format;
    spec.kv_page_group_count = 8;
    spec.max_context_tokens = 256;
    spec.slot_count = 2;
    spec.gdn_num_layers = 1;
    spec.gdn_conv_channels = fn::gdn::conv_channels(test_geometry::kGdnValueHeads);
    spec.gdn_value_heads = test_geometry::kGdnValueHeads;
    spec.gdn_head_dim = 128;
    spec.vocab = 1024;
    spec.kv_num_layers = 3;
    ignis_seq_pool *pool = nullptr;
    ignis_seq *seq = nullptr;
    if (ignis_seq_pool_create(&spec, &pool) != 0 || ignis_seq_alloc(pool, 128, &seq) != 0) {
      std::fprintf(stderr, "FATAL: seq pool: %s\n", ignis_seq_last_error());
      return EXIT_FAILURE;
    }
    Store own(format);
    const qsa::Kv own_kv = own.kv(dt);
    fn::Context ctx;
    ctx.g = g;
    ctx.kv_format = format;
    ctx.rope = frequencies;
    ctx.pool = pool;
    bool same = true;
    int32_t first = 0;
    for (int tokens : {50, 1}) {
      std::vector<uint16_t> x;
      for (int t = 0; t < tokens; ++t) {
        const std::vector<uint16_t> xt = token_input(7, first + t);
        x.insert(x.end(), xt.begin(), xt.end());
      }
      upload(d_x, x);
      upload(d_slots, std::vector<int32_t>{seq->slot});
      upload(d_positions, std::vector<int32_t>{first});
      std::vector<int32_t> list(kWidth, -1);
      for (int32_t j = 0; j <= first; ++j) list[j] = j;
      upload(d_sel_tokens, list);
      upload(d_sel_counts, std::vector<int32_t>{first + 1});
      MOE_CUDA(cudaDeviceSynchronize());
      fn::Batch batch;
      batch.lanes = 1;
      batch.tokens = tokens;
      batch.slots = d_slots.as<int32_t>();
      batch.positions = d_positions.as<int32_t>();
      batch.max_visible = first + tokens;
      fn::Selection selection;
      selection.dense = tokens > 1;
      selection.tokens = d_sel_tokens.as<int32_t>();
      selection.counts = d_sel_counts.as<int32_t>();
      // The own store's slot of the same index: its block-table row differs, its values do not.
      FN_RC(fn::fn_qsa_attention(ctx, 1, wv, batch, d_x.p, selection, d_y_bf16.p, arena, stream));
      FN_RC(qsa::run(g, own_kv, ix_rope, wv, batch, d_x.p, selection, d_y_hq.p, arena, stream));
      MOE_CUDA(cudaStreamSynchronize(stream));
      same = same && download<uint16_t>(d_y_bf16.p, static_cast<std::size_t>(tokens) * H) ==
                         download<uint16_t>(d_y_hq.p, static_cast<std::size_t>(tokens) * H);
      first += tokens;
    }
    check(same, fname + ": prefill and decode outputs bit-identical to qsa::run");
    // The sequence's rows in each attention layer's K plane (codes under hq): layer 1 holds the
    // own store's rows, layers 0 and 2 nothing.
    const std::vector<int32_t> row = download<int32_t>(pool->kv_pool.block_table_row(seq->slot).data, 4);
    const std::size_t row_bytes = format == IGNIS_KV_FORMAT_BF16 ? D * 2 : 64;
    auto rows_of = [&](const void *plane, const std::vector<int32_t> &pages_of) {
      std::vector<uint8_t> out;
      for (int32_t j = 0; j < first; ++j) {
        for (int h = 0; h < KVH; ++h) {
          const std::size_t at = ((static_cast<std::size_t>(pages_of[j / 64]) * KVH + h) * 64 + j % 64) * row_bytes;
          const std::vector<uint8_t> r = download<uint8_t>(static_cast<const uint8_t *>(plane) + at, row_bytes);
          out.insert(out.end(), r.begin(), r.end());
        }
      }
      return out;
    };
    const std::vector<int32_t> own_pages(tables.begin() + static_cast<std::ptrdiff_t>(seq->slot) * kLogicalPages,
                                         tables.begin() + static_cast<std::ptrdiff_t>(seq->slot + 1) * kLogicalPages);
    const auto plane = [&](int32_t layer) {
      return pool->kv_pool.plane(ignis_kv_plane_index(format, layer, IGNIS_KV_PLANE_K)).data;
    };
    check(rows_of(plane(1), row) == rows_of(own.k->p, own_pages), fname + ": layer 1's K plane holds the call's rows");
    bool empty = true;
    for (int32_t layer : {0, 2}) {
      for (uint8_t b : rows_of(plane(layer), row)) empty = empty && b == 0;
    }
    check(empty, fname + ": attention layers 0 and 2 are untouched");
    if (format == IGNIS_KV_FORMAT_HQ_E8_2B) {
      const std::size_t window = static_cast<std::size_t>(544) * KVH * D * 2;
      const std::vector<uint8_t> w1 = download<uint8_t>(pool->hq_residual_plane(false, 1, seq->slot), window);
      const std::vector<uint8_t> own_w =
          download<uint8_t>(static_cast<const uint8_t *>(own.res_k->p) + seq->slot * window, window);
      check(w1 == own_w, fname + ": layer 1's residual window holds the call's rows");
      bool other_windows = true;
      for (int32_t layer : {0, 2}) {
        for (uint8_t b : download<uint8_t>(pool->hq_residual_plane(false, layer, seq->slot), window)) {
          other_windows = other_windows && b == 0;
        }
      }
      check(other_windows, fname + ": layers 0 and 2's residual windows are untouched");
    }
    // Refusals by name.
    fn::Batch one;
    one.lanes = 1;
    one.tokens = 1;
    one.slots = d_slots.as<int32_t>();
    one.positions = d_positions.as<int32_t>();
    one.max_visible = first + 1;
    fn::Selection dense;
    dense.dense = true;
    auto refused = [&](const fn::Context &c, int32_t ordinal, const char *needle) {
      return fn::fn_qsa_attention(c, ordinal, wv, one, d_x.p, dense, d_y_bf16.p, arena, stream) != 0 &&
             std::strstr(fn::fn_last_error(), needle) != nullptr;
    };
    check(refused(ctx, 3, "attention layer 3"), fname + ": an attention ordinal past the pool's layers is refused");
    fn::Context other = ctx;
    other.kv_format = format == IGNIS_KV_FORMAT_BF16 ? IGNIS_KV_FORMAT_HQ_E8_2B : IGNIS_KV_FORMAT_BF16;
    check(refused(other, 1, "format"), fname + ": a KV format other than the pool's is refused");
    other = ctx;
    other.pool = nullptr;
    check(refused(other, 1, "no seq pool"), fname + ": a context without a seq pool is refused");
    // ADR 0059: the entry rotates at its context's table, the YaRN attention factor included --
    // the next token under a factor-4 table gives what qsa::run gives at that table's rope_from.
    {
      fn::Context yarn = ctx;
      ignis::RopeScaling four;
      four.factor = 4.0F;
      yarn.rope = ignis::rope_yarn_frequencies(1e7F, 64, 262144, four);
      upload(d_x, token_input(7, first));
      upload(d_positions, std::vector<int32_t>{first});
      std::vector<int32_t> list(kWidth, -1);
      for (int32_t j = 0; j <= first; ++j) list[j] = j;
      upload(d_sel_tokens, list);
      upload(d_sel_counts, std::vector<int32_t>{first + 1});
      MOE_CUDA(cudaDeviceSynchronize());
      fn::Selection listed;
      listed.tokens = d_sel_tokens.as<int32_t>();
      listed.counts = d_sel_counts.as<int32_t>();
      FN_RC(fn::fn_qsa_attention(yarn, 1, wv, one, d_x.p, listed, d_y_bf16.p, arena, stream));
      FN_RC(qsa::run(g, own_kv, fn::indexer::rope_from(yarn.rope), wv, one, d_x.p, listed, d_y_hq.p, arena, stream));
      MOE_CUDA(cudaStreamSynchronize(stream));
      check(download<uint16_t>(d_y_bf16.p, H) == download<uint16_t>(d_y_hq.p, H),
            fname + ": a YaRN table, its attention factor with it, reaches qsa::run");
    }
    ignis_seq_release(pool, seq);
    ignis_seq_pool_free(pool);
  }

  // Refusals by name.
  {
    fn::Batch bad;
    bad.lanes = 2;
    bad.tokens = 4;
    bad.slots = d_slots.as<int32_t>();
    bad.positions = d_positions.as<int32_t>();
    bad.max_visible = 8;
    fn::Selection dense;
    dense.dense = true;
    check(qsa::run(g, kv_bf16, ix_rope, wv, bad, d_x.p, dense, d_y_bf16.p, arena, stream) != 0 &&
              std::strstr(fn::fn_last_error(), "one lane") != nullptr,
          "a dense call of two lanes is refused by name");
    fn::QsaWeights short_w = wv;
    short_w.k_proj.rows = 256;
    bad.lanes = 1;
    check(qsa::run(g, kv_bf16, ix_rope, short_w, bad, d_x.p, dense, d_y_bf16.p, arena, stream) != 0 &&
              std::strstr(fn::fn_last_error(), "wrong shape") != nullptr,
          "a wrongly shaped weight is refused by name");
    fn::Batch many;
    many.lanes = qsa::kMaxDecodeLanes + 1;
    many.tokens = 1;
    many.slots = d_slots.as<int32_t>();
    many.positions = d_positions.as<int32_t>();
    many.max_visible = 8;
    fn::Selection listed;
    listed.tokens = d_sel_tokens.as<int32_t>();
    listed.counts = d_sel_counts.as<int32_t>();
    check(qsa::run(g, kv_bf16, ix_rope, wv, many, d_x.p, listed, d_y_bf16.p, arena, stream) != 0 &&
              std::strstr(fn::fn_last_error(), "decode call is at most") != nullptr,
          "a decode call of more lanes than kMaxDecodeLanes is refused by name");
    // GitHub #329 item 5: a verify call is bounded by its records' rows, not by a decode round's
    // lanes; its listed hq rows are the scratch's to hold (the load sizes them by its widest round).
    fn::VerifyRecords records;
    records.rows = 8;
    fn::Batch wide;
    wide.lanes = 2;
    wide.tokens = 8;
    wide.slots = d_slots.as<int32_t>();
    wide.positions = d_positions.as<int32_t>();
    wide.max_visible = 8;
    wide.verify = &records;
    check(qsa::run(g, kv_bf16, ix_rope, wv, wide, d_x.p, listed, d_y_bf16.p, arena, stream) != 0 &&
              std::strstr(fn::fn_last_error(), "verify call of 16 rows overruns its records' 8") != nullptr,
          "a verify call wider than its records is refused by name");
    check(fn::fn_qsa_attention_scratch_bytes(g, 16, 16) >= 2 * sparse::listed_hq_bytes(g, 16) &&
              fn::fn_qsa_attention_scratch_bytes(g, 16, 8) < 2 * sparse::listed_hq_bytes(g, 16),
          "a verify round of 16 rows plans the listed hq rows of all 16");
  }
  // ---- one-row: a verify call's rows against the one-row calls at their positions (GitHub #838) --
  // Two hq-e8-2b stores filled by the same calls; then, on one, a verify call of the lanes' next
  // columns, and on the other the one-row decode calls at those positions in turn, each appending
  // its row before the next reads it back from the residual ring. Lanes at 300 tokens (every key
  // in the window), 1,100 (codec rows below the window) and 2,100 (past dense_threshold(), lists
  // with holes); every row lists its round's earlier columns.
  {
#ifdef IGNIS_TEST_QWEN4_35B_A3B
    constexpr bool kOneRowBits = true;
#else
    constexpr bool kOneRowBits = false;  // Flash-Next keeps its rule until #826
#endif
    Store va(IGNIS_KV_FORMAT_HQ_E8_2B), vb(IGNIS_KV_FORMAT_HQ_E8_2B);
    const qsa::Kv ka = va.kv(dt), kb = vb.kv(dt);
    const int lanes_all[kSlots] = {0, 1, 2};
    const int32_t prompt[kSlots] = {300, 1100, 2100};
    int32_t at[kSlots] = {0, 0, 0};
    fn::VerifyRecords records;
    records.rows = kSparseRows;
    // One call of `tokens` columns a lane from each lane's frontier on `kv`; a lane's rows list
    // selection_at(position) unless `dense`; `verify` sets the call's records.
    auto run_on = [&](const qsa::Kv &kv, const std::vector<int> &lanes, const std::vector<int32_t> &firsts, int tokens,
                      bool dense, bool verify, void *y) {
      const int rows = static_cast<int>(lanes.size()) * tokens;
      std::vector<uint16_t> x(static_cast<std::size_t>(rows) * H);
      std::vector<int32_t> slots, tok, counts;
      for (std::size_t l = 0; l < lanes.size(); ++l) {
        slots.push_back(slot_of[lanes[l]]);
        for (int t = 0; t < tokens; ++t) {
          const std::vector<uint16_t> xt = token_input(lanes[l], firsts[l] + t);
          std::copy(xt.begin(), xt.end(), x.begin() + (l * tokens + t) * static_cast<std::size_t>(H));
          if (!dense) {
            std::vector<int32_t> list = selection_at(firsts[l] + t);
            counts.push_back(static_cast<int32_t>(list.size()));
            list.resize(kWidth, -1);
            tok.insert(tok.end(), list.begin(), list.end());
          }
        }
      }
      upload(d_x, x);
      upload(d_slots, slots);
      upload(d_positions, firsts);
      fn::Selection selection;
      selection.dense = dense;
      if (!dense) {
        upload(d_sel_tokens, tok);
        upload(d_sel_counts, counts);
        selection.tokens = d_sel_tokens.as<int32_t>();
        selection.counts = d_sel_counts.as<int32_t>();
      }
      MOE_CUDA(cudaDeviceSynchronize());
      fn::Batch batch;
      batch.lanes = static_cast<int32_t>(lanes.size());
      batch.tokens = tokens;
      batch.slots = d_slots.as<int32_t>();
      batch.positions = d_positions.as<int32_t>();
      batch.max_visible = 0;
      for (int32_t f : firsts) batch.max_visible = std::max(batch.max_visible, f + tokens);
      batch.verify = verify ? &records : nullptr;
      arena.reset_peak();
      FN_RC(qsa::run(g, kv, ix_rope, wv, batch, d_x.p, selection, y, arena, stream));
      MOE_CUDA(cudaStreamSynchronize(stream));
      if (verify) {
        check(arena.peak_used() <= fn::fn_qsa_attention_scratch_bytes(g, rows, rows, fn::verify_launch_rows(g, rows)),
              "one-row: a verify call of " + std::to_string(rows) + " rows within its plan line");
      }
    };
    // The prompts, the same calls on both stores: dense chunks up to 2,040 tokens, then sparse
    // chunks of at most kSparseRows.
    for (int lane : lanes_all) {
      while (at[lane] < prompt[lane]) {
        const bool dense = at[lane] + 1 <= 2040;
        const int32_t end = dense ? std::min(prompt[lane], std::min(at[lane] + kMaxRows, 2040))
                                  : std::min(prompt[lane], at[lane] + kSparseRows);
        for (const qsa::Kv *kv : {&ka, &kb}) run_on(*kv, {lane}, {at[lane]}, end - at[lane], dense, false, d_y_hq.p);
        at[lane] = end;
      }
    }

    // The listed rows a verify call of 4 columns a lane decodes, against each one-row call's.
    {
      constexpr int T = 4;
      const int rows = kSlots * T;
      const std::vector<uint16_t> fk = bf16_vector(8381, static_cast<std::size_t>(rows) * qsa::kKvWidth, -2.0, 2.0);
      const std::vector<uint16_t> fv = bf16_vector(8383, static_cast<std::size_t>(rows) * qsa::kKvWidth, -2.0, 2.0);
      auto d_fk = device_copy(fk);
      auto d_fv = device_copy(fv);
      std::vector<int32_t> slots, firsts, tok, counts;
      for (int lane : lanes_all) {
        slots.push_back(slot_of[lane]);
        firsts.push_back(at[lane]);
        for (int t = 0; t < T; ++t) {
          std::vector<int32_t> list = selection_at(at[lane] + t);
          counts.push_back(static_cast<int32_t>(list.size()));
          list.resize(kWidth, -1);
          tok.insert(tok.end(), list.begin(), list.end());
        }
      }
      upload(d_slots, slots);
      upload(d_positions, firsts);
      upload(d_sel_tokens, tok);
      upload(d_sel_counts, counts);
      MOE_CUDA(cudaDeviceSynchronize());
      fn::Batch batch;
      batch.lanes = kSlots;
      batch.tokens = T;
      batch.slots = d_slots.as<int32_t>();
      batch.positions = d_positions.as<int32_t>();
      batch.max_visible = at[2] + T;
      batch.verify = &records;
      fn::Selection selection;
      selection.tokens = d_sel_tokens.as<int32_t>();
      selection.counts = d_sel_counts.as<int32_t>();
      sparse::HqSource src = va.hq(dt);
      src.fresh_k = d_fk->as<__nv_bfloat16>();
      src.fresh_v = d_fv->as<__nv_bfloat16>();
      sparse::KvSource out;
      // GitHub #986: with the call's index, a lane's later columns read the rows its first column decodes.
      DeviceBytes d_index(sparse::listed_index_bytes(g, rows) + 4);
      check(sparse::decode_listed_hq(g, src, batch, selection, d_dec_k.as<__nv_bfloat16>(), d_dec_v.as<__nv_bfloat16>(),
                                     &out, stream, d_index.as<int32_t>()) == nullptr,
            "one-row: the verify call's listed rows decode");
      MOE_CUDA(cudaStreamSynchronize(stream));
      const std::size_t per_row = static_cast<std::size_t>(kWidth) * qsa::kKvWidth;
      const std::vector<uint16_t> vk = download<uint16_t>(d_dec_k.p, rows * per_row);
      const std::vector<uint16_t> vv = download<uint16_t>(d_dec_v.p, rows * per_row);
      // Where row r's i-th key's K and V rows are: its own place, or the place the index names.
      std::vector<int32_t> where(static_cast<std::size_t>(rows) * kWidth);
      for (std::size_t i = 0; i < where.size(); ++i) where[i] = static_cast<int32_t>(i);
      int shared = 0;
      if (out.index != nullptr) {
        where = download<int32_t>(d_index.p, where.size());
        for (int row = 0; row < rows; ++row) {
          for (int i = 0; i < counts[row]; ++i) shared += where[static_cast<std::size_t>(row) * kWidth + i] != row * kWidth + i;
        }
      }
      // Qwen4-35B-A3B's verify calls share the rows (shares_listed_rows); Flash-Next's decode every row.
      check((out.index != nullptr) == kOneRowBits && (shared > 0) == kOneRowBits,
            "one-row: a Qwen4-35B-A3B verify call's later columns share their first column's rows, Flash-Next's none");
      check(qsa::append(g, ka, batch, d_fk->as<__nv_bfloat16>(), d_fv->as<__nv_bfloat16>(), stream) == nullptr,
            "one-row: the verify call's rows append");
      int moved_first = 0, moved_later = 0;
      for (int l = 0; l < kSlots; ++l) {
        for (int t = 0; t < T; ++t) {
          const int row = l * T + t;
          fn::Batch one;
          one.lanes = 1;
          one.tokens = 1;
          one.slots = d_slots.as<int32_t>() + l;
          one.positions = d_positions.as<int32_t>();
          one.max_visible = firsts[l] + t + 1;
          upload(d_positions, std::vector<int32_t>{firsts[l] + t});
          fn::Selection own;
          own.tokens = d_sel_tokens.as<int32_t>() + static_cast<std::size_t>(row) * kWidth;
          own.counts = d_sel_counts.as<int32_t>() + row;
          sparse::HqSource one_src = vb.hq(dt);
          one_src.fresh_k = d_fk->as<__nv_bfloat16>() + static_cast<std::size_t>(row) * qsa::kKvWidth;
          one_src.fresh_v = d_fv->as<__nv_bfloat16>() + static_cast<std::size_t>(row) * qsa::kKvWidth;
          MOE_CUDA(cudaDeviceSynchronize());
          check(sparse::decode_listed_hq(g, one_src, one, own, d_dec_k.as<__nv_bfloat16>(),
                                         d_dec_v.as<__nv_bfloat16>(), &out, stream) == nullptr,
                "one-row: a one-row call's listed rows decode");
          check(qsa::append(g, kb, one, one_src.fresh_k, one_src.fresh_v, stream) == nullptr,
                "one-row: a one-row call's row appends");
          MOE_CUDA(cudaStreamSynchronize(stream));
          const std::size_t n = static_cast<std::size_t>(counts[row]) * qsa::kKvWidth;
          const std::vector<uint16_t> ok = download<uint16_t>(d_dec_k.p, n), ov = download<uint16_t>(d_dec_v.p, n);
          // Each listed key's rows as the verify call's attention reads them.
          bool same = true;
          for (int i = 0; i < counts[row] && same; ++i) {
            const auto mine = static_cast<std::ptrdiff_t>(i) * qsa::kKvWidth;
            const auto at = static_cast<std::ptrdiff_t>(where[static_cast<std::size_t>(row) * kWidth + i]) * qsa::kKvWidth;
            same = std::equal(ok.begin() + mine, ok.begin() + mine + qsa::kKvWidth, vk.begin() + at) &&
                   std::equal(ov.begin() + mine, ov.begin() + mine + qsa::kKvWidth, vv.begin() + at);
          }
          (t == 0 ? moved_first : moved_later) += same ? 0 : 1;
        }
      }
      std::printf("  one-row: listed rows of a verify call of 3 lanes x %d columns: %d first-column and %d later rows "
                  "not the one-row call's; %d keys read from a first column's rows\n",
                  T, moved_first, moved_later, shared);
      check(moved_first == 0, "one-row: a round's first column decodes its one-row call's rows");
      if (kOneRowBits) {
        check(moved_later == 0, "one-row: every later column decodes its one-row call's rows, bit for bit");
      } else {
        check(moved_later > 0, "one-row: Flash-Next's later columns read the round's earlier columns plainly (#826)");
      }
      for (int lane : lanes_all) at[lane] += T;
    }

    // The layer: a verify call's output rows against the one-row calls', within 8 rows and past them.
    for (const int T : {2, 5}) {
      const std::vector<int> lanes(lanes_all, lanes_all + kSlots);
      const std::vector<int32_t> firsts(at, at + kSlots);
      const int rows = kSlots * T;
      // GitHub #983: the projections in one launch, here and at a column fewer, then in launches of 8, each
      // call from the store's bytes before it (its appends overwrite the residuals its first rows read).
      const bool one_launch = fn::takes_verify_launch(fn::WeightFormat::Fp8RowScale, H, rows) && fn::verify_launch_rows(g, rows) > 0;
      std::vector<uint16_t> tensor_cores;
      if (one_launch) {
        const std::vector<std::unique_ptr<DeviceBytes> *> planes = {&va.k, &va.v, &va.k_meta, &va.v_meta, &va.res_k, &va.res_v, &va.ring};
        std::vector<DeviceBytes> kept;
        for (const auto *plane : planes) {
          kept.emplace_back((*plane)->bytes);
          MOE_CUDA(cudaMemcpy(kept.back().p, (*plane)->p, (*plane)->bytes, cudaMemcpyDeviceToDevice));
        }
        const auto restore = [&]() {
          for (std::size_t i = 0; i < planes.size(); ++i) {
            MOE_CUDA(cudaMemcpy((*planes[i])->p, kept[i].p, kept[i].bytes, cudaMemcpyDeviceToDevice));
          }
          MOE_CUDA(cudaDeviceSynchronize());
        };
        const uint64_t before = ignis_fp8_linear_verify_launches();
        run_on(ka, lanes, firsts, T, false, true, d_y_bf16.p);
        check(ignis_fp8_linear_verify_launches() == before + 2, "one-row: the projections take one launch each");
        tensor_cores = download<uint16_t>(d_y_bf16.p, static_cast<std::size_t>(rows) * H);
        restore();
        run_on(ka, lanes, firsts, T - 1, false, true, d_y_bf16.p);
        const std::vector<uint16_t> fewer = download<uint16_t>(d_y_bf16.p, static_cast<std::size_t>(rows - kSlots) * H);
        for (int l = 0; l < kSlots; ++l) {
          const auto from = tensor_cores.begin() + static_cast<std::ptrdiff_t>(l * T) * H;
          check(std::equal(from, from + static_cast<std::ptrdiff_t>(T - 1) * H,
                           fewer.begin() + static_cast<std::ptrdiff_t>(l * (T - 1)) * H),
                "one-row: lane " + std::to_string(l) + "'s rows have the same bits in calls of " + std::to_string(rows) +
                    " rows and " + std::to_string(rows - kSlots));
        }
        restore();
        set_environment("IGNIS_SM120A_ROUTES", "0");
        FN_RC(ignis_fp8_linear_prepare());
      }
      run_on(ka, lanes, firsts, T, false, true, d_y_bf16.p);
      if (one_launch) {
        set_environment("IGNIS_SM120A_ROUTES", nullptr);
        FN_RC(ignis_fp8_linear_prepare());
      }
      const std::vector<uint16_t> wide = download<uint16_t>(d_y_bf16.p, static_cast<std::size_t>(rows) * H);
      int moved = 0;
      double drift = 0.0;
      for (int l = 0; l < kSlots; ++l) {
        for (int t = 0; t < T; ++t) {
          run_on(kb, {lanes_all[l]}, {at[l] + t}, 1, false, false, d_y_hq.p);
          const std::vector<uint16_t> one = download<uint16_t>(d_y_hq.p, H);
          const std::size_t row = static_cast<std::size_t>(l * T + t) * H;
          moved += std::equal(one.begin(), one.end(), wide.begin() + row) ? 0 : 1;
          if (one_launch) {
            double most = 0.0, off = 0.0;
            for (int i = 0; i < H; ++i) {
              most = std::max(most, std::fabs(static_cast<double>(bf16_to_f32(one[i]))));
              off = std::max(off, std::fabs(static_cast<double>(bf16_to_f32(one[i])) - bf16_to_f32(tensor_cores[row + i])));
            }
            drift = std::max(drift, off / most);
          }
        }
      }
      std::printf("  one-row: the layer's verify call of %d rows: %d rows not the one-row call's\n", rows, moved);
      if (kOneRowBits) {
        check(moved == 0, "one-row: a verify call of " + std::to_string(rows) +
                              " rows gives every row its one-row call's output, bit for bit");
      }
      if (one_launch) {
        std::printf("  one-row: with the projections in one launch, off by at most %.2e of the row's largest output\n", drift);
        check(drift <= 0x1p-6, "one-row: with the projections in one launch, within 2^-6 of the row's largest output");
      }
      for (int lane : lanes_all) at[lane] += T;
    }
  }

  // ---- cuts (GitHub #891): one lane's prompt in chunks cut three ways ---------------------------
  // 2,700 tokens of one lane's inputs at slot 0 of three stores of each format, on a block table of
  // their own: dense calls up to dense_threshold() (their chunks on the 64-row grid of the dense
  // kernel's CTAs), listed ones (selection_at) past it, each store's chunks ending elsewhere -- wider
  // and narrower than the ring, ending inside an earlier chunk's window, of 9 to 127 rows (which split
  // their rows' lists until #891). Every chunk is wider than the GEMV's 8 rows (a narrower one takes
  // other projections). Every output row and every plane of the stores against the first store's.
  // Then the reads: on two hq-e8-2b stores at the prompt's end, one prompt call of 560 rows (its last
  // rows reading its first as far keys) against 560 one-row calls in turn, each sampled row's listed
  // rows bit for bit.
  {
    constexpr int kLane = 6;
    constexpr int32_t kPrompt = 2700;
    constexpr int kCallRows = 700;  // the widest listed call
    constexpr int kReadRows = 560;
    constexpr int kCutPages = (kPrompt + kReadRows + 63) / 64;
    const std::vector<std::vector<int32_t>> cuts = {
        {1152, 2051, 2700},
        {320, 704, 1088, 1664, 2051, 2060, 2072, 2095, 2400, 2700},
        {64, 576, 1152, 1728, 1984, 2051, 2090, 2131, 2700},
    };
    std::vector<int32_t> cut_table(kCutPages);
    for (int i = 0; i < kCutPages; ++i) cut_table[i] = (i * 37 + 11) % kPages;
    DeviceBytes d_cut_table(cut_table.size() * 4);
    upload(d_cut_table, cut_table);
    const auto kv_of = [&](const Store &st) {
      qsa::Kv kv = st.kv(d_cut_table.as<int32_t>());
      kv.logical_pages = kCutPages;
      return kv;
    };
    const auto hq_of = [&](const Store &st) {
      sparse::HqSource src = st.hq(d_cut_table.as<int32_t>());
      src.logical_pages = kCutPages;
      return src;
    };
    DeviceBytes cut_tokens(static_cast<std::size_t>(kCallRows) * kWidth * 4), cut_counts(kCallRows * 4);
    const auto aligned = [](std::size_t b) { return (b + 255) / 256 * 256; };
    ninfer::DeviceArena cut_arena(fn::fn_qsa_attention_scratch_bytes(g, kMaxRows, qsa::kMaxDecodeLanes) +
                                  2 * aligned(sparse::prompt_hq_bytes(g, kMaxRows, kPrompt + kReadRows)) + (1 << 20));
    const auto lists_at = [&](int32_t first, int rows) {
      std::vector<int32_t> tok, counts;
      for (int t = 0; t < rows; ++t) {
        std::vector<int32_t> list = selection_at(first + t);
        counts.push_back(static_cast<int32_t>(list.size()));
        list.resize(kWidth, -1);
        tok.insert(tok.end(), list.begin(), list.end());
      }
      upload(cut_tokens, tok);
      upload(cut_counts, counts);
    };
    const auto planes_of = [](const Store &st) {
      std::vector<std::vector<uint8_t>> out;
      for (const auto *pl : {&st.k, &st.v, &st.k_meta, &st.v_meta, &st.res_k, &st.res_v, &st.ring}) {
        out.push_back(*pl ? download<uint8_t>((*pl)->p, (*pl)->bytes) : std::vector<uint8_t>{});
      }
      return out;
    };
    // The prompt on `store` in chunks ending at `ends`: every row's output, [kPrompt][H].
    const auto prompt_on = [&](const Store &store, const std::vector<int32_t> &ends) {
      const qsa::Kv kv = kv_of(store);
      std::vector<uint16_t> y_all;
      int32_t first = 0;
      for (int32_t end : ends) {
        const int tokens = end - first;
        const bool dense = end <= kWidth;
        std::vector<uint16_t> x;
        for (int t = 0; t < tokens; ++t) {
          const std::vector<uint16_t> xt = token_input(kLane, first + t);
          x.insert(x.end(), xt.begin(), xt.end());
        }
        upload(d_x, x);
        upload(d_slots, std::vector<int32_t>{0});
        upload(d_positions, std::vector<int32_t>{first});
        if (!dense) lists_at(first, tokens);
        fn::Batch batch;
        batch.lanes = 1;
        batch.tokens = tokens;
        batch.slots = d_slots.as<int32_t>();
        batch.positions = d_positions.as<int32_t>();
        batch.max_visible = end;
        fn::Selection selection;
        selection.dense = dense;
        if (!dense) {
          selection.tokens = cut_tokens.as<int32_t>();
          selection.counts = cut_counts.as<int32_t>();
        }
        FN_RC(qsa::run(g, kv, ix_rope, wv, batch, d_x.p, selection, d_y_hq.p, cut_arena, stream));
        MOE_CUDA(cudaStreamSynchronize(stream));
        const std::vector<uint16_t> y = download<uint16_t>(d_y_hq.p, static_cast<std::size_t>(tokens) * H);
        y_all.insert(y_all.end(), y.begin(), y.end());
        first = end;
      }
      return y_all;
    };
    Store first_store(IGNIS_KV_FORMAT_HQ_E8_2B);
    std::unique_ptr<Store> second;
    for (int32_t format : {IGNIS_KV_FORMAT_HQ_E8_2B, IGNIS_KV_FORMAT_BF16}) {
      const bool hq = format == IGNIS_KV_FORMAT_HQ_E8_2B;
      const char *fname = hq ? "hq-e8-2b" : "bf16";
      Store bf16_first(IGNIS_KV_FORMAT_BF16);
      Store &store_first = hq ? first_store : bf16_first;
      const std::vector<uint16_t> y_first = prompt_on(store_first, cuts[0]);
      const auto planes_first = planes_of(store_first);
      for (std::size_t c = 1; c < cuts.size(); ++c) {
        auto store = std::make_unique<Store>(format);
        const std::vector<uint16_t> y = prompt_on(*store, cuts[c]);
        int moved = 0;
        for (int32_t r = 0; r < kPrompt; ++r) {
          moved += std::equal(y.begin() + static_cast<std::size_t>(r) * H,
                              y.begin() + static_cast<std::size_t>(r + 1) * H, y_first.begin() + static_cast<std::size_t>(r) * H)
                       ? 0
                       : 1;
        }
        const bool planes = planes_of(*store) == planes_first;
        std::printf("  cuts (%s): cut %zu against cut 0: %d of %d output rows moved, the store's planes %s\n", fname, c,
                    moved, kPrompt, planes ? "the same" : "moved");
        const std::string name = std::string("cuts (") + fname + "): cut " + std::to_string(c);
        if (kPromptAsDecode) {
          check(moved == 0, name + " gives every row cut 0's output, bit for bit");
          check(planes, name + " leaves cut 0's store, bit for bit");
        }
        if (hq && c == 1) second = std::move(store);
      }
    }

    if (kPromptAsDecode) {
      const std::vector<uint16_t> fk = bf16_vector(8391, static_cast<std::size_t>(kReadRows) * qsa::kKvWidth, -2.0, 2.0);
      const std::vector<uint16_t> fv = bf16_vector(8393, static_cast<std::size_t>(kReadRows) * qsa::kKvWidth, -2.0, 2.0);
      auto d_fk = device_copy(fk);
      auto d_fv = device_copy(fv);
      lists_at(kPrompt, kReadRows);
      const std::vector<int32_t> tok = download<int32_t>(cut_tokens.p, static_cast<std::size_t>(kReadRows) * kWidth);
      const std::vector<int32_t> counts = download<int32_t>(cut_counts.p, kReadRows);
      upload(d_slots, std::vector<int32_t>{0});
      upload(d_positions, std::vector<int32_t>{kPrompt});
      fn::Batch batch;
      batch.lanes = 1;
      batch.tokens = kReadRows;
      batch.slots = d_slots.as<int32_t>();
      batch.positions = d_positions.as<int32_t>();
      batch.max_visible = kPrompt + kReadRows;
      const std::size_t region = sparse::prompt_hq_bytes(g, kReadRows, batch.max_visible);
      DeviceBytes rk(region), rv(region);
      sparse::HqSource src = hq_of(first_store);
      src.fresh_k = d_fk->as<__nv_bfloat16>();
      src.fresh_v = d_fv->as<__nv_bfloat16>();
      sparse::PromptRows rows;
      check(sparse::decode_prompt_window_hq(g, src, batch, rk.as<__nv_bfloat16>(), rv.as<__nv_bfloat16>(), &rows,
                                            stream) == nullptr &&
                qsa::append(g, kv_of(first_store), batch, src.fresh_k, src.fresh_v, stream) == nullptr &&
                sparse::decode_prompt_far_hq(g, hq_of(first_store), batch, rows, stream) == nullptr,
            "cuts: a prompt call's rows decode around its append");
      MOE_CUDA(cudaStreamSynchronize(stream));
      const std::vector<uint16_t> pk = download<uint16_t>(rk.p, region / 2), pv = download<uint16_t>(rv.p, region / 2);
      const int32_t window_first = std::max(0, kPrompt - kRecent);
      const qsa::Kv second_kv = kv_of(*second);
      int compared = 0, moved = 0;
      for (int t = 0; t < kReadRows; ++t) {
        const int32_t q = kPrompt + t;
        fn::Batch one;
        one.lanes = 1;
        one.tokens = 1;
        one.slots = d_slots.as<int32_t>();
        one.positions = d_positions.as<int32_t>();
        one.max_visible = q + 1;
        upload(d_positions, std::vector<int32_t>{q});
        fn::Selection own;
        own.tokens = cut_tokens.as<int32_t>() + static_cast<std::size_t>(t) * kWidth;
        own.counts = cut_counts.as<int32_t>() + t;
        sparse::HqSource one_src = hq_of(*second);
        one_src.fresh_k = d_fk->as<__nv_bfloat16>() + static_cast<std::size_t>(t) * qsa::kKvWidth;
        one_src.fresh_v = d_fv->as<__nv_bfloat16>() + static_cast<std::size_t>(t) * qsa::kKvWidth;
        sparse::KvSource out;
        check(sparse::decode_listed_hq(g, one_src, one, own, d_dec_k.as<__nv_bfloat16>(), d_dec_v.as<__nv_bfloat16>(),
                                       &out, stream) == nullptr &&
                  qsa::append(g, second_kv, one, one_src.fresh_k, one_src.fresh_v, stream) == nullptr,
              "cuts: a one-row call's listed rows decode and its row appends");
        MOE_CUDA(cudaStreamSynchronize(stream));
        if (t % 5 != 0 && t < kReadRows - 60) continue;
        const std::size_t n = static_cast<std::size_t>(counts[t]) * qsa::kKvWidth;
        const std::vector<uint16_t> ok = download<uint16_t>(d_dec_k.p, n), ov = download<uint16_t>(d_dec_v.p, n);
        bool same = true;
        for (int i = 0; i < counts[t]; ++i) {
          const int32_t p = tok[static_cast<std::size_t>(t) * kWidth + i];
          const uint16_t *want_k, *want_v;
          if (p == q) {
            want_k = &fk[static_cast<std::size_t>(t) * qsa::kKvWidth];
            want_v = &fv[static_cast<std::size_t>(t) * qsa::kKvWidth];
          } else {
            const std::size_t at =
                static_cast<std::size_t>(p >= q - kRecent ? rows.window_row + (p - window_first) : p) * qsa::kKvWidth;
            want_k = &pk[at];
            want_v = &pv[at];
          }
          same = same && std::equal(want_k, want_k + qsa::kKvWidth, &ok[static_cast<std::size_t>(i) * qsa::kKvWidth]) &&
                 std::equal(want_v, want_v + qsa::kKvWidth, &ov[static_cast<std::size_t>(i) * qsa::kKvWidth]);
        }
        ++compared;
        moved += same ? 0 : 1;
      }
      std::printf("  cuts: a prompt call of %d rows against its one-row calls: %d of %d sampled rows read other rows\n",
                  kReadRows, moved, compared);
      check(moved == 0, "cuts: every sampled row of a prompt call reads its one-row call's rows, bit for bit");
      check(planes_of(first_store) == planes_of(*second), "cuts: the prompt call leaves its one-row calls' store");
    }
  }

  MOE_CUDA(cudaStreamDestroy(stream));

  if (g_failed != 0) {
    std::fprintf(stderr, "flash_next qsa test: %d check(s) FAILED\n", g_failed);
    return EXIT_FAILURE;
  }
  std::printf("flash_next qsa test: ok\n");
  return EXIT_SUCCESS;
}
