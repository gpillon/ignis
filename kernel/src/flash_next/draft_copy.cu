// ignis kernel leaf -- the drafting head's four-bit copy of its draft vocabulary (GitHub #977; OURS,
// ADR 0043). See draft_copy.h.

#include "draft_copy.h"
#include "sampled_chain.cuh"

#include "../fp8_gemv_rows.cuh"
#include "draft_select.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <exception>
#include <string>

namespace ignis::flash_next::draft_vocab {

namespace {

constexpr int kMaxTokens = IGNIS_FP8_GEMV_MAX_TOKENS;
constexpr int kRowVectors = kCopyCols / 32;         // 16-byte vectors a row of codes
constexpr int kLaneVectors = kRowVectors / 32;      // of them, a lane's
constexpr int kScreenRows = 4;                      // copy rows a screen warp holds
constexpr int kScreenWarps = 4;                     // warps a screen block
constexpr int kPackThreads = 128;                   // threads a pack block
constexpr int kSteps = 24;                          // steps a row's scale is chosen from
constexpr int32_t kSliceRows = 512;                 // rows a select block reads
constexpr int kKept = 4;                            // of them, those it keeps
constexpr int kFinishWarps = 8;                     // warps a finish block, two candidates each
constexpr int32_t kMaxSlices = kFinishWarps * 32;   // slices a finish block joins
constexpr float kReach = 32.0F;                     // how far under the copy's best a candidate may be
constexpr int kCuts = 12;                           // halvings of it
static_assert(kFinishWarps * 2 == kCandidates);

std::size_t aligned(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

int32_t slices(int32_t listed) { return (listed + kSliceRows - 1) / kSliceRows; }

int32_t launched(const char *what) {
  const cudaError_t err = cudaGetLastError();
  if (err == cudaSuccess) return 0;
  fn_set_error(std::string("draft vocabulary's four-bit copy, ") + what + ": " + cudaGetErrorString(err));
  return -1;
}

// The sum of every thread's v, in a fixed order, on every thread. `warps` is shared, a float a warp.
__device__ __forceinline__ float block_sum(float v, float *warps, int n) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffU, v, offset));
  if (lane == 0) warps[threadIdx.x >> 5] = v;
  __syncthreads();
  float all = warps[0];
  for (int w = 1; w < n; ++w) all = __fadd_rn(all, warps[w]);
  __syncthreads();
  return all;
}

// Block b: listed row b's codes and scale. The step is the one of kSteps fractions of the row's
// root mean square whose codes, at their best scale, leave the least squared error.
__global__ void __launch_bounds__(kPackThreads)
    pack_kernel(const uint8_t *__restrict__ head, const __nv_bfloat16 *__restrict__ scales, const int32_t *__restrict__ ids,
                uint32_t *__restrict__ codes, float *__restrict__ out_scales) {
  constexpr int kMine = kCopyCols / kPackThreads;  // 16: two words of codes
  static_assert(kMine == 16);
  __shared__ float warps[kPackThreads / 32];
  const int32_t id = ids[blockIdx.x];
  const uint8_t *row = head + static_cast<std::size_t>(id) * kCopyCols + threadIdx.x * kMine;
  float w[kMine];
#pragma unroll
  for (int i = 0; i < kMine; i += 2) {
    const float2 f = ignis::fp8_rows::e4m3x2_to_float2(static_cast<uint32_t>(row[i]) | static_cast<uint32_t>(row[i + 1]) << 8);
    w[i] = f.x;
    w[i + 1] = f.y;
  }
  float square = 0.0F;
#pragma unroll
  for (int i = 0; i < kMine; ++i) square += w[i] * w[i];
  const float rms = sqrtf(block_sum(square, warps, kPackThreads / 32) / static_cast<float>(kCopyCols));
  const auto code_of = [](float v, float inverse) { return fminf(fmaxf(floorf(v * inverse), -8.0F), 7.0F) + 0.5F; };
  float best_gain = -1.0F, best_inverse = 0.0F, best_scale = 0.0F;
  if (rms > 0.0F) {
    for (int s = 0; s < kSteps; ++s) {
      const float inverse = 1.0F / (rms * (0.14F + 0.02F * static_cast<float>(s)));
      float wc = 0.0F, cc = 0.0F;
#pragma unroll
      for (int i = 0; i < kMine; ++i) {
        const float c = code_of(w[i], inverse);
        wc += w[i] * c;
        cc += c * c;
      }
      wc = block_sum(wc, warps, kPackThreads / 32);
      cc = block_sum(cc, warps, kPackThreads / 32);
      const float gain = wc * wc / cc;
      if (gain > best_gain) {
        best_gain = gain;
        best_inverse = inverse;
        best_scale = wc / cc;
      }
    }
  }
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    uint32_t word = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      word |= (static_cast<uint32_t>(static_cast<int>(code_of(w[8 * half + i], best_inverse) + 7.5F)) & 15U) << (4 * i);
    }
    codes[static_cast<std::size_t>(blockIdx.x) * (kCopyCols / 8) + threadIdx.x * 2 + half] = word;
  }
  if (threadIdx.x == 0) out_scales[blockIdx.x] = best_scale * __bfloat162float(scales[id]);
}

// A warp holds kScreenRows rows of the copy against the call's tokens; lane l reads the code vectors
// l and l + 32 of each, every load before the first product (fp8_gemv_rows.cuh's hold). A code's four
// bits become the top of a float's mantissa, f = 1 + code / 16, so a product takes a shift, a merge and a
// multiply-add, and sum((code - 7.5) x) = 16 sum(f x) - 23.5 sum(x).
template <int TOK>
__global__ void __launch_bounds__(kScreenWarps * 32)
    screen_kernel(const uint4 *__restrict__ codes, const float *__restrict__ scales, int32_t listed,
                  const uint4 *__restrict__ x, float *__restrict__ logits) {
  namespace fr = ignis::fp8_rows;
  const int lane = threadIdx.x & 31;
  const int32_t warp = static_cast<int32_t>(blockIdx.x) * kScreenWarps + static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t stride = static_cast<int32_t>(gridDim.x) * kScreenWarps * kScreenRows;
  for (int32_t j0 = warp * kScreenRows; j0 < listed; j0 += stride) {
    uint4 v[kScreenRows][kLaneVectors];
#pragma unroll
    for (int r = 0; r < kScreenRows; ++r) {
      const int32_t j = min(j0 + r, listed - 1);
#pragma unroll
      for (int u = 0; u < kLaneVectors; ++u) v[r][u] = __ldcs(codes + static_cast<std::size_t>(j) * kRowVectors + lane + 32 * u);
    }
    fr::hold();
    float acc[kScreenRows][TOK];
    float sum[TOK];
    fr::start(acc);
#pragma unroll
    for (int t = 0; t < TOK; ++t) sum[t] = 0.0F;
#pragma unroll
    for (int u = 0; u < kLaneVectors; ++u) {
#pragma unroll
      for (int q = 0; q < 4; ++q) {  // a word of codes, eight columns: one vector of x
        float f[kScreenRows][8];
#pragma unroll
        for (int r = 0; r < kScreenRows; ++r) {
          const uint32_t word = fr::word(v[r][u], q);
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const uint32_t bits = i < 5 ? word << (19 - 4 * i) : word >> (4 * i - 19);
            f[r][i] = __uint_as_float((bits & 0x00780000U) | 0x3F800000U);
          }
        }
#pragma unroll
        for (int t = 0; t < TOK; ++t) {
          const uint4 xv = __ldg(x + static_cast<std::size_t>(t) * (kCopyCols / 8) + (lane + 32 * u) * 4 + q);
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const uint32_t pair = fr::word(xv, i >> 1);
            const float a = __uint_as_float((i & 1) != 0 ? pair & 0xFFFF0000U : pair << 16);
            sum[t] += a;
#pragma unroll
            for (int r = 0; r < kScreenRows; ++r) acc[r][t] = fmaf(f[r][i], a, acc[r][t]);
          }
        }
      }
    }
#pragma unroll
    for (int r = 0; r < kScreenRows; ++r)
#pragma unroll
      for (int t = 0; t < TOK; ++t) acc[r][t] = fmaf(16.0F, acc[r][t], -23.5F * sum[t]);
    fr::finish(acc);
    if (lane < kScreenRows * TOK) {
      const int32_t j = j0 + lane / TOK;
      if (j < listed) logits[static_cast<std::size_t>(lane % TOK) * listed + j] = fr::pick(acc, lane) * scales[j];
    }
  }
}

// What a slice, every parts-th row of the list from its own number on (kSliceRows of them at most), leaves: its kKept best (Entry::id the row's place in the list) and
// the mass of its others.
struct Slice {
  Entry best[kKept];
  Mass rest;
};

// Block (s, t): slice s of row t. The slices stride over the list: its neighbours, the commonest tokens
// at its start among them, are often a step's best together, and one slice keeps kKept.
__global__ void __launch_bounds__(kTopThreads)
    select_kernel(const float *__restrict__ logits, int32_t listed, Slice *__restrict__ slices_out) {
  const int32_t slice = static_cast<int32_t>(blockIdx.x);
  const int32_t parts = static_cast<int32_t>(gridDim.x);
  const float *row = logits + static_cast<std::size_t>(blockIdx.y) * listed;
  __shared__ Entry out[kKept];
  __shared__ float warps[kTopThreads / 32];
  constexpr int kMine = kSliceRows / kTopThreads;
  Entry mine[kMine];
  Entry list[kKept];
#pragma unroll
  for (int i = 0; i < kKept; ++i) list[i] = sentinel();
#pragma unroll
  for (int i = 0; i < kMine; ++i) {
    const int32_t j = slice + (i * kTopThreads + static_cast<int32_t>(threadIdx.x)) * parts;
    mine[i] = sentinel();
    if (j < listed) mine[i] = Entry{row[j], j};
    insert(list, mine[i]);
  }
  drain(list, out);
  const Entry worst = out[kKept - 1];
  const float best = out[0].value;
  float sum = 0.0F;
#pragma unroll
  for (int i = 0; i < kMine; ++i) {
    if (mine[i].id != INT_MAX && better(worst, mine[i])) sum = __fadd_rn(sum, __expf(mine[i].value - best));
  }
  sum = block_sum(sum, warps, kTopThreads / 32);
  Slice &to = slices_out[blockIdx.y * gridDim.x + blockIdx.x];
  if (threadIdx.x < kKept) to.best[threadIdx.x] = out[threadIdx.x];
  if (threadIdx.x == 0) to.rest = Mass{best, sum};
}

// Block t: row t's candidates from its slices' kept rows, their logits from the FP8 head, the best and
// its chance. The candidates are the rows within a distance of the copy's best, the widest of kCuts
// halvings of kReach that takes at most kCandidates of them: a count a halving, where draining sorted
// lists to the kCandidates best took sixteen rounds of the block. Rows tied past kCandidates at
// distance 0 stay the copy's, the later in the list. GitHub #976: where lanes draw (`kDraws`), the
// candidates and those logits are what a sampling lane's draft is drawn from.
template <bool kDraws>
__global__ void __launch_bounds__(kFinishWarps * 32)
    finish_kernel(const Slice *__restrict__ slices_in, int32_t parts, const uint8_t *__restrict__ head,
                  const __nv_bfloat16 *__restrict__ scales, const int32_t *__restrict__ ids,
                  const __nv_bfloat16 *__restrict__ x, int32_t *__restrict__ out_ids, __nv_bfloat16 *__restrict__ values,
                  float *__restrict__ chances, const sampled_chain::Draw draw) {
  namespace fr = ignis::fp8_rows;
  constexpr int kThreads = kFinishWarps * 32;
  constexpr int kMine = kMaxSlices * kKept / kThreads;
  __shared__ float warps[kFinishWarps];
  __shared__ int counts[kMine][kFinishWarps];
  __shared__ int32_t picked[kCandidates];
  __shared__ float exact[kCandidates];
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  const int thread = static_cast<int>(threadIdx.x);
  const int lane = thread & 31;
  const int warp = thread >> 5;
  const float none = -__int_as_float(0x7f800000);
  const Slice *row = slices_in + static_cast<std::size_t>(t) * parts;
  Entry mine[kMine];
  float top = none;
#pragma unroll
  for (int i = 0; i < kMine; ++i) {
    const int32_t j = thread + i * kThreads;
    mine[i] = sentinel();
    if (j < parts * kKept) mine[i] = row[j / kKept].best[j % kKept];
    top = fmaxf(top, mine[i].value);
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffU, top, offset));
  if (lane == 0) warps[warp] = top;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < kFinishWarps; ++w) top = fmaxf(top, warps[w]);
  __syncthreads();
  const auto within = [&](int i, float reach) { return mine[i].id != INT_MAX && mine[i].value >= top - reach; };
  float reach = 0.0F;
  float half = kReach;
  for (int cut = 0; cut < kCuts; ++cut) {
    half *= 0.5F;
    int n = 0;
#pragma unroll
    for (int i = 0; i < kMine; ++i) n += __popc(__ballot_sync(0xffffffffU, within(i, reach + half)));
    if (lane == 0) counts[0][warp] = n;
    __syncthreads();
    n = 0;
#pragma unroll
    for (int w = 0; w < kFinishWarps; ++w) n += counts[0][w];
    __syncthreads();
    if (n <= kCandidates) reach += half;
  }
  // The candidates in a fixed order: the threads' i-th entries, by thread, then the next.
  uint32_t flags[kMine];
#pragma unroll
  for (int i = 0; i < kMine; ++i) {
    flags[i] = __ballot_sync(0xffffffffU, within(i, reach));
    if (lane == 0) counts[i][warp] = __popc(flags[i]);
  }
  if (thread < kCandidates) picked[thread] = -1;
  __syncthreads();
  bool mine_picked[kMine];
  int before = 0;
#pragma unroll
  for (int i = 0; i < kMine; ++i) {
    int at = before + __popc(flags[i] & ((1U << lane) - 1U));
#pragma unroll
    for (int w = 0; w < kFinishWarps; ++w) {
      if (w < warp) at += counts[i][w];
      before += counts[i][w];
    }
    mine_picked[i] = ((flags[i] >> lane) & 1U) != 0 && at < kCandidates;
    if (mine_picked[i]) picked[at] = mine[i].id;
  }
  __syncthreads();
  // The candidates' logits, a warp two of them, as draft_vocab.cu's score_kernel gives them.
  {
    constexpr int kChunks = kCopyCols / 512;
    const int32_t places[2] = {picked[warp * 2], picked[warp * 2 + 1]};
    int32_t id[2] = {0, 0};
    const uint8_t *rows_at[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      if (places[r] >= 0) id[r] = ids[places[r]];
      rows_at[r] = head + static_cast<std::size_t>(id[r]) * kCopyCols;
    }
    float acc[2][1];
    fr::start(acc);
    uint4 c[2][kChunks];
    fr::load_batch(rows_at, kCopyCols, lane, 0, c);
    fr::hold();
    fr::accumulate<true>(c, x + static_cast<std::size_t>(t) * kCopyCols, kCopyCols, lane, 0, acc);
    fr::finish(acc);
    if (lane < 2) {
      const float v = fr::pick(acc, lane) * __bfloat162float(scales[lane == 0 ? id[0] : id[1]]);
      exact[warp * 2 + lane] = (lane == 0 ? places[0] : places[1]) < 0 ? none : __bfloat162float(__float2bfloat16_rn(v));
    }
  }
  __syncthreads();
  Entry best = sentinel();
#pragma unroll
  for (int i = 0; i < kCandidates; ++i) {
    if (picked[i] < 0) continue;
    const Entry e{exact[i], ids[picked[i]]};
    if (better(e, best)) best = e;
  }
  // Every logit of the row a NaN: the list's first token at chance 0, for the next step embeds the id.
  if (best.id == INT_MAX) best = Entry{none, ids[0]};
  // The mass against the best: the candidates', the kept rows that are none, and every slice's rest.
  float sum = 0.0F;
  if (thread < kCandidates) sum = __expf(exact[thread] - best.value);
#pragma unroll
  for (int i = 0; i < kMine; ++i) {
    if (mine[i].id != INT_MAX && !mine_picked[i]) sum = __fadd_rn(sum, __expf(mine[i].value - best.value));
  }
  if (thread < parts) {
    const Mass rest = row[thread].rest;
    if (rest.sum > 0.0F) sum = __fadd_rn(sum, __fmul_rn(rest.sum, __expf(rest.max - best.value)));
  }
  sum = block_sum(sum, warps, kFinishWarps);
  if (thread == 0) {
    out_ids[t] = best.id;
    const float chance = sum > 0.0F && sum < __int_as_float(0x7f800000) ? 1.0F / sum : 0.0F;
    chances[t] = sampled_chain::stated(chance, false);
    if (values != nullptr) values[t] = __float2bfloat16_rn(best.value);
    if constexpr (kDraws) {
      int32_t tokens[kCandidates];
      for (int i = 0; i < kCandidates; ++i) tokens[i] = picked[i] < 0 ? -1 : ids[picked[i]];
      sampled_chain::draw_row(draw, t, chance, tokens, exact, out_ids, chances);
    }
  }
}

template <int TOK>
void launch_screen(const Copy &c, unsigned blocks, const void *x, float *logits, cudaStream_t stream) {
  screen_kernel<TOK><<<blocks, kScreenWarps * 32, 0, stream>>>(static_cast<const uint4 *>(c.codes->p),
                                                               static_cast<const float *>(c.scales->p), c.listed,
                                                               static_cast<const uint4 *>(x), logits);
}

unsigned screen_blocks(int32_t listed) {
  static int sms = 0;
  if (sms == 0) {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess || sms <= 0) {
      sms = 1;
      (void)cudaGetLastError();
    }
  }
  constexpr int32_t kBlockRows = kScreenWarps * kScreenRows;
  return static_cast<unsigned>(std::min((listed + kBlockRows - 1) / kBlockRows, sms * 16));
}

}  // namespace

bool copy_fits(const Linear &head, uint32_t listed) {
  return head.format == WeightFormat::Fp8RowScale && head.cols == kCopyCols &&
         static_cast<uint64_t>(listed) * 2 <= static_cast<uint64_t>(head.rows) &&
         slices(static_cast<int32_t>(listed)) <= kMaxSlices;
}

std::size_t copy_bytes(uint32_t listed) {
  return aligned(static_cast<std::size_t>(listed) * (kCopyCols / 2)) + aligned(static_cast<std::size_t>(listed) * sizeof(float));
}

std::size_t held_bytes(const Copy &c) { return c.codes->bytes + c.scales->bytes; }

std::size_t select_bytes(int32_t listed, int32_t rows) {
  return static_cast<std::size_t>(rows) * slices(listed) * sizeof(Slice);
}

std::unique_ptr<Copy> make_copy(const Linear &head, const int32_t *ids, int32_t listed, cudaStream_t stream,
                                std::string *error) {
  if (head.data == nullptr || listed <= 0 || !copy_fits(head, static_cast<uint32_t>(listed))) {
    *error = "the draft vocabulary's four-bit copy is of an FP8 row-scale head of " + std::to_string(kCopyCols) +
             " columns and at most half its rows";
    return nullptr;
  }
  auto c = std::make_unique<Copy>();
  c->listed = listed;
  try {
    c->codes = std::make_unique<ninfer::DeviceBuffer>(aligned(static_cast<std::size_t>(listed) * (kCopyCols / 2)));
    c->scales = std::make_unique<ninfer::DeviceBuffer>(aligned(static_cast<std::size_t>(listed) * sizeof(float)));
  } catch (const std::exception &e) {
    *error = std::string("the draft vocabulary's four-bit copy: ") + e.what();
    return nullptr;
  }
  const auto *codes = static_cast<const uint8_t *>(head.data);
  const auto *scales = reinterpret_cast<const __nv_bfloat16 *>(codes + aligned(static_cast<std::size_t>(head.rows) * head.cols));
  pack_kernel<<<static_cast<unsigned>(listed), kPackThreads, 0, stream>>>(codes, scales, ids, static_cast<uint32_t *>(c->codes->p),
                                                                         static_cast<float *>(c->scales->p));
  if (cudaStreamSynchronize(stream) != cudaSuccess || launched("made at load") != 0) {
    *error = fn_last_error();
    return nullptr;
  }
  return c;
}

int32_t copy_best(const Copy &c, const Linear &head, const int32_t *ids, const void *x, int32_t rows, void *logits,
                  void *partial, int32_t *out, void *values, float *chances, cudaStream_t stream,
                  const sampled_chain::Draw *draw) {
  auto *l = static_cast<float *>(logits);
  const unsigned blocks = screen_blocks(c.listed);
  for (int32_t t0 = 0; t0 < rows; t0 += kMaxTokens) {
    const void *xt = static_cast<const __nv_bfloat16 *>(x) + static_cast<std::size_t>(t0) * kCopyCols;
    float *lt = l + static_cast<std::size_t>(t0) * c.listed;
    switch (std::min(kMaxTokens, rows - t0)) {
      case 1: launch_screen<1>(c, blocks, xt, lt, stream); break;
      case 2: launch_screen<2>(c, blocks, xt, lt, stream); break;
      case 3: launch_screen<3>(c, blocks, xt, lt, stream); break;
      case 4: launch_screen<4>(c, blocks, xt, lt, stream); break;
      case 5: launch_screen<5>(c, blocks, xt, lt, stream); break;
      case 6: launch_screen<6>(c, blocks, xt, lt, stream); break;
      case 7: launch_screen<7>(c, blocks, xt, lt, stream); break;
      default: launch_screen<8>(c, blocks, xt, lt, stream); break;
    }
    if (launched("screen") != 0) return -1;
  }
  const int32_t parts = slices(c.listed);
  auto *lists = static_cast<Slice *>(partial);
  select_kernel<<<dim3(static_cast<unsigned>(parts), static_cast<unsigned>(rows)), kTopThreads, 0, stream>>>(l, c.listed, lists);
  const auto *codes = static_cast<const uint8_t *>(head.data);
  const auto *scales = reinterpret_cast<const __nv_bfloat16 *>(codes + aligned(static_cast<std::size_t>(head.rows) * head.cols));
  const auto finish = draw != nullptr ? finish_kernel<true> : finish_kernel<false>;
  finish<<<static_cast<unsigned>(rows), kFinishWarps * 32, 0, stream>>>(
      lists, parts, codes, scales, ids, static_cast<const __nv_bfloat16 *>(x), out, static_cast<__nv_bfloat16 *>(values),
      chances, draw != nullptr ? *draw : sampled_chain::Draw{});
  return launched("selection");
}

}  // namespace ignis::flash_next::draft_vocab
