// ignis kernel leaf -- the drafting head on a draft vocabulary (GitHub #829; OURS, ADR 0043). See
// draft_vocab.h.
//
// Three kernels:
//   score    a warp holds kRows rows of the head, read through the ids (or 0..vocab - 1 in the
//            whole mode), against the call's tokens, the sums of fp8_gemv_rows.cuh in its order;
//            the grid strides over the rows, so its size is fixed whatever the mode. GitHub #881:
//            score_f6 the same on a head in the six-bit form (f6_rows.cuh, the same sums).
//   top      grid (slices, rows): each block keeps its slice's k best, by k rounds of a block
//            argmax over its threads' sorted lists; then one block a row merges the slices' lists
//            the same way. An entry is (value, token id), better = larger value, then smaller id.
//   note     one thread, in order: what a list of notes leaves does not depend on a race.

#include "draft_vocab.h"

#include "../f6_rows.cuh"
#include "../fp8_gemv_rows.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <exception>
#include <string>

namespace ignis::flash_next::draft_vocab {

namespace {

constexpr int kRows = 2;           // head rows a warp holds
constexpr int kWarps = 4;          // warps a score block
constexpr int kTopThreads = 128;   // threads a top block
constexpr int32_t kSlice = 2048;   // entries a top block selects from
constexpr int kMaxTokens = IGNIS_FP8_GEMV_MAX_TOKENS;

std::size_t aligned(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

int32_t slices(int32_t vocab) { return (vocab + kSlice - 1) / kSlice; }

std::size_t partial_bytes(int32_t vocab, int32_t max_rows) {
  return static_cast<std::size_t>(std::max(max_rows, 1)) * slices(vocab) * kMaxTop * (sizeof(float) + sizeof(int32_t));
}

int32_t launched(const char *what) {
  const cudaError_t err = cudaGetLastError();
  if (err == cudaSuccess) return 0;
  fn_set_error(std::string("draft vocabulary ") + what + ": " + cudaGetErrorString(err));
  return -1;
}

// The 16-code chunks a lane walks for `cols` (fp8_linear.cu's sized form: 2, 5 or 8), 0 past 4096.
int32_t chunks_for(int32_t cols) {
  const int32_t need = (cols + 511) / 512;
  return need <= 2 ? 2 : need <= 5 ? 5 : need <= 8 ? 8 : 0;
}

template <int TOK, int CHUNKS>
__global__ void __launch_bounds__(kWarps * 32)
    score_kernel(const uint8_t *__restrict__ codes, const __nv_bfloat16 *__restrict__ scales, int32_t cols,
                 const int32_t *__restrict__ ids, int32_t listed_rows, int32_t vocab, const Control *__restrict__ control,
                 const __nv_bfloat16 *__restrict__ x, __nv_bfloat16 *__restrict__ logits) {
  namespace fr = ignis::fp8_rows;
  const bool whole = control->whole != 0;
  const int32_t n = whole ? vocab : listed_rows;
  const int lane = threadIdx.x & 31;
  const int32_t warp = static_cast<int32_t>(blockIdx.x) * kWarps + static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t stride = static_cast<int32_t>(gridDim.x) * kWarps * kRows;
  constexpr int kBatch = fr::batch_chunks(kRows, CHUNKS);
  for (int32_t j0 = warp * kRows; j0 < n; j0 += stride) {
    int32_t id[kRows];
    const uint8_t *rows_at[kRows];
#pragma unroll
    for (int i = 0; i < kRows; ++i) {
      const int32_t j = j0 + i;
      id[i] = j >= n ? -1 : whole ? j : ids[j];
      rows_at[i] = codes + static_cast<std::size_t>(id[i] < 0 ? 0 : id[i]) * cols;
    }
    float acc[kRows][TOK];
    fr::start(acc);
#pragma unroll
    for (int b = 0; b < CHUNKS; b += kBatch) {
      uint4 c[kRows][kBatch];
      fr::load_batch(rows_at, cols, lane, b, c);
      fr::hold();
      fr::accumulate<true>(c, x, cols, lane, b, acc);
    }
    fr::finish(acc);
    // Lane l stores row l / TOK's sum against token l % TOK, scaled and rounded as the head's
    // GEMV route stores it; an empty row stores -inf.
    if (lane < kRows * TOK) {
      const int r = lane / TOK;
      const int t = lane - r * TOK;
      const int32_t j = j0 + r;
      if (j < n) {
        int32_t at_id = -1;
#pragma unroll
        for (int i = 0; i < kRows; ++i) at_id = i == r ? id[i] : at_id;
        const float v = at_id < 0 ? -__int_as_float(0x7f800000) : fr::pick(acc, lane) * __bfloat162float(scales[at_id]);
        logits[static_cast<std::size_t>(t) * vocab + j] = __float2bfloat16_rn(v);
      }
    }
  }
}

// GitHub #881: score_kernel on a head in the six-bit form (ignis_f6_linear.h), CHUNKS 1, 2, 4 or 8.
template <int TOK, int CHUNKS>
__global__ void __launch_bounds__(kWarps * 32)
    score_f6_kernel(const uint8_t *__restrict__ form, const __nv_bfloat16 *__restrict__ scales, int32_t cols,
                    const int32_t *__restrict__ ids, int32_t listed_rows, int32_t vocab,
                    const Control *__restrict__ control, const __nv_bfloat16 *__restrict__ x,
                    __nv_bfloat16 *__restrict__ logits) {
  namespace fr = ignis::fp8_rows;
  namespace f6 = ignis::f6_rows;
  const bool whole = control->whole != 0;
  const int32_t n = whole ? vocab : listed_rows;
  const int lane = threadIdx.x & 31;
  const int32_t warp = static_cast<int32_t>(blockIdx.x) * kWarps + static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t stride = static_cast<int32_t>(gridDim.x) * kWarps * kRows;
  const std::size_t rb = f6::row_bytes(cols);
  constexpr int kBatch = fr::batch_chunks(kRows, CHUNKS);
  for (int32_t j0 = warp * kRows; j0 < n; j0 += stride) {
    int32_t id[kRows];
    const uint8_t *rows_at[kRows];
#pragma unroll
    for (int i = 0; i < kRows; ++i) {
      const int32_t j = j0 + i;
      id[i] = j >= n ? -1 : whole ? j : ids[j];
      rows_at[i] = form + static_cast<std::size_t>(id[i] < 0 ? 0 : id[i]) * rb;
    }
    float acc[kRows][TOK];
    fr::start(acc);
#pragma unroll
    for (int b = 0; b < CHUNKS; b += kBatch) {
      f6::Chunk c[kRows][kBatch];
      f6::load_batch(rows_at, cols, lane, b, c);
      fr::hold();
      f6::accumulate<true>(c, x, cols, lane, b, acc);
    }
    fr::finish(acc);
    if (lane < kRows * TOK) {
      const int r = lane / TOK;
      const int t = lane - r * TOK;
      const int32_t j = j0 + r;
      if (j < n) {
        int32_t at_id = -1;
#pragma unroll
        for (int i = 0; i < kRows; ++i) at_id = i == r ? id[i] : at_id;
        const float v = at_id < 0 ? -__int_as_float(0x7f800000) : fr::pick(acc, lane) * __bfloat162float(scales[at_id]);
        logits[static_cast<std::size_t>(t) * vocab + j] = __float2bfloat16_rn(v);
      }
    }
  }
}

struct Entry {
  float value;
  int32_t id;
};

__device__ __forceinline__ bool better(const Entry &a, const Entry &b) {
  return a.value > b.value || (a.value == b.value && a.id < b.id);
}

__device__ __forceinline__ Entry sentinel() { return Entry{-__int_as_float(0x7f800000), INT_MAX}; }

template <int K>
__device__ __forceinline__ void insert(Entry (&list)[K], Entry e) {
  if (!better(e, list[K - 1])) return;
#pragma unroll
  for (int i = K - 1; i > 0; --i) {
    // Shift down while the one above is worse than e.
    const bool shift = better(e, list[i - 1]);
    list[i] = shift ? list[i - 1] : (better(e, list[i]) ? e : list[i]);
  }
  if (better(e, list[0])) list[0] = e;
}

// The block's k best of its threads' sorted lists, best first, into out[0..K) (thread 0's view
// after the call; every thread calls it).
template <int K>
__device__ void drain(Entry (&list)[K], Entry *out) {
  __shared__ Entry heads[kTopThreads / 32];
  __shared__ int winner_lane[kTopThreads / 32];
  __shared__ int winner_thread;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  int cursor = 0;
  for (int round = 0; round < K; ++round) {
    Entry head = sentinel();
#pragma unroll
    for (int i = 0; i < K; ++i) head = i == cursor ? list[i] : head;
    Entry best = head;
    int from = lane;
    for (int offset = 16; offset > 0; offset >>= 1) {
      Entry other{__shfl_xor_sync(0xffffffffU, best.value, offset), __shfl_xor_sync(0xffffffffU, best.id, offset)};
      const int other_from = __shfl_xor_sync(0xffffffffU, from, offset);
      if (better(other, best) || (!better(best, other) && other_from < from)) {
        best = other;
        from = other_from;
      }
    }
    if (lane == 0) {
      heads[warp] = best;
      winner_lane[warp] = from;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int w = 0;
      for (int i = 1; i < kTopThreads / 32; ++i) {
        if (better(heads[i], heads[w])) w = i;
      }
      out[round] = heads[w];
      winner_thread = w * 32 + winner_lane[w];
    }
    __syncthreads();
    if (static_cast<int>(threadIdx.x) == winner_thread) ++cursor;
    __syncthreads();
  }
}

// Block (s, t): slice s's k best of row t into partial[t][s][0..k).
template <int K>
__global__ void __launch_bounds__(kTopThreads)
    top_partial_kernel(const __nv_bfloat16 *__restrict__ logits, const int32_t *__restrict__ ids, int32_t listed_rows,
                       int32_t vocab, const Control *__restrict__ control, Entry *__restrict__ partial) {
  const bool whole = control->whole != 0;
  const int32_t n = whole ? vocab : listed_rows;
  const int32_t s = static_cast<int32_t>(blockIdx.x);
  const int32_t t = static_cast<int32_t>(blockIdx.y);
  Entry list[K];
#pragma unroll
  for (int i = 0; i < K; ++i) list[i] = sentinel();
  const int32_t first = s * kSlice;
  const int32_t last = min(first + kSlice, n);
  const __nv_bfloat16 *row = logits + static_cast<std::size_t>(t) * vocab;
  for (int32_t j = first + static_cast<int32_t>(threadIdx.x); j < last; j += kTopThreads) {
    const int32_t id = whole ? j : ids[j];
    if (id < 0) continue;  // an empty context row
    insert(list, Entry{__bfloat162float(row[j]), id});
  }
  __shared__ Entry out[K];
  drain(list, out);
  if (threadIdx.x < K) {
    partial[(static_cast<std::size_t>(t) * gridDim.x + s) * K + threadIdx.x] = out[threadIdx.x];
  }
}

// GitHub #833: the softmax mass of entries against their best, (max, sum of exp(value - max)); an
// empty one is (-inf, 0). Two masses join as one whatever their order: max, a rounded multiply and
// a rounded add (no contraction) are commutative, and the reductions below run in a fixed order,
// so a row's chance has the same bits on every run.
struct Mass {
  float max;
  float sum;
};

__device__ __forceinline__ Mass join(const Mass &a, const Mass &b) {
  const float m = fmaxf(a.max, b.max);
  if (m == -__int_as_float(0x7f800000)) return Mass{m, 0.0F};
  return Mass{m, __fadd_rn(__fmul_rn(a.sum, expf(a.max - m)), __fmul_rn(b.sum, expf(b.max - m)))};
}

// Block (s, t): the mass of slice s of row t's scored entries into mass[t][s] (top's slices): its
// best, then the sum of exp(value - best) against it, each thread over its entries in order, the
// block's reductions in a fixed order.
__global__ void __launch_bounds__(kTopThreads)
    mass_partial_kernel(const __nv_bfloat16 *__restrict__ logits, const int32_t *__restrict__ ids, int32_t listed_rows,
                        int32_t vocab, const Control *__restrict__ control, Mass *__restrict__ mass) {
  const float kNone = -__int_as_float(0x7f800000);
  const bool whole = control->whole != 0;
  const int32_t n = whole ? vocab : listed_rows;
  const int32_t s = static_cast<int32_t>(blockIdx.x);
  const int32_t t = static_cast<int32_t>(blockIdx.y);
  const int32_t first = s * kSlice;
  const int32_t last = min(first + kSlice, n);
  const __nv_bfloat16 *row = logits + static_cast<std::size_t>(t) * vocab;
  __shared__ float warps[kTopThreads / 32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  float best = kNone;
  for (int32_t j = first + static_cast<int32_t>(threadIdx.x); j < last; j += kTopThreads) {
    if ((whole ? j : ids[j]) >= 0) best = fmaxf(best, __bfloat162float(row[j]));  // an empty context row: none
  }
  for (int offset = 16; offset > 0; offset >>= 1) best = fmaxf(best, __shfl_xor_sync(0xffffffffU, best, offset));
  if (lane == 0) warps[warp] = best;
  __syncthreads();
  best = warps[0];
  for (int w = 1; w < kTopThreads / 32; ++w) best = fmaxf(best, warps[w]);
  __syncthreads();
  float sum = 0.0F;
  if (best != kNone) {
    for (int32_t j = first + static_cast<int32_t>(threadIdx.x); j < last; j += kTopThreads) {
      if ((whole ? j : ids[j]) >= 0) sum = __fadd_rn(sum, __expf(__bfloat162float(row[j]) - best));
    }
  }
  for (int offset = 16; offset > 0; offset >>= 1) sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffU, sum, offset));
  if (lane == 0) warps[warp] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    float all = warps[0];
    for (int w = 1; w < kTopThreads / 32; ++w) all = __fadd_rn(all, warps[w]);
    mass[static_cast<std::size_t>(t) * gridDim.x + s] = Mass{best, all};
  }
}

// One warp a row: its slices' masses joined, a lane over every 32nd slice and the lanes in a fixed
// tree, and the chance of its best, exp(best - max) / sum = 1 / sum, into chances[t].
__global__ void chance_kernel(const Mass *__restrict__ mass, int32_t parts, float *__restrict__ chances) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  Mass all{-__int_as_float(0x7f800000), 0.0F};
  for (int32_t s = lane; s < parts; s += 32) all = join(all, mass[static_cast<std::size_t>(t) * parts + s]);
  for (int offset = 16; offset > 0; offset >>= 1) {
    all = join(all, Mass{__shfl_down_sync(0xffffffffU, all.max, offset), __shfl_down_sync(0xffffffffU, all.sum, offset)});
  }
  if (lane == 0) chances[t] = all.sum > 0.0F ? 1.0F / all.sum : 0.0F;
}

// One block a row: the slices' lists down to the row's k best, ids and values out.
template <int K>
__global__ void __launch_bounds__(kTopThreads)
    top_merge_kernel(const Entry *__restrict__ partial, int32_t parts, int32_t k, int32_t *__restrict__ ids_out,
                     __nv_bfloat16 *__restrict__ values_out) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  Entry list[K];
#pragma unroll
  for (int i = 0; i < K; ++i) list[i] = sentinel();
  const Entry *row = partial + static_cast<std::size_t>(t) * parts * K;
  for (int32_t j = static_cast<int32_t>(threadIdx.x); j < parts * K; j += kTopThreads) insert(list, row[j]);
  __shared__ Entry out[K];
  drain(list, out);
  if (static_cast<int32_t>(threadIdx.x) < k) {
    ids_out[static_cast<std::size_t>(t) * k + threadIdx.x] = out[threadIdx.x].id;
    if (values_out != nullptr) {
      values_out[static_cast<std::size_t>(t) * k + threadIdx.x] = __float2bfloat16_rn(out[threadIdx.x].value);
    }
  }
}

__device__ void note_one(int32_t token, int32_t *ids, int32_t listed, uint8_t *member, int32_t vocab, Control *c) {
  if (token < 0 || token >= vocab || member[token] != 0) return;
  const int32_t slot = c->next;
  c->next = slot + 1 == kContextRows ? 0 : slot + 1;
  const int32_t old = ids[listed + slot];
  if (old >= 0) member[old] = 0;
  ids[listed + slot] = token;
  member[token] = 2;
  ++c->noted;
}

__global__ void note_committed_kernel(const int32_t *__restrict__ licensed, const int32_t *__restrict__ commit,
                                      int32_t lanes, int32_t columns, int32_t *ids, int32_t listed, uint8_t *member,
                                      int32_t vocab, Control *c) {
  for (int32_t l = 0; l < lanes; ++l) {
    const int32_t n = min(max(commit[l], 0), columns);
    for (int32_t i = 0; i < n; ++i) {
      const int32_t token = licensed[l * columns + i];
      if (token < 0 || token >= vocab) continue;
      const float outside = member[token] == 1 ? 0.0F : 1.0F;
      c->rate += (outside - c->rate) / static_cast<float>(kRateTokens);
      note_one(token, ids, listed, member, vocab, c);
    }
  }
  c->whole = c->rate > kWholeHeadRate ? 1 : 0;
}

__global__ void note_prompt_kernel(const int32_t *__restrict__ tokens, int32_t count, int32_t *ids, int32_t listed,
                                   uint8_t *member, int32_t vocab, Control *c) {
  for (int32_t i = 0; i < count; ++i) note_one(tokens[i], ids, listed, member, vocab, c);
}

template <int TOK>
void launch_score(int32_t chunks, unsigned blocks, cudaStream_t stream, const uint8_t *codes,
                  const __nv_bfloat16 *scales, int32_t cols, const Vocab &v, const __nv_bfloat16 *x,
                  __nv_bfloat16 *logits) {
  const auto *ids = static_cast<const int32_t *>(v.ids->p);
  const auto *control = static_cast<const Control *>(v.control->p);
  const unsigned threads = kWarps * 32;
  if (chunks == 2) {
    score_kernel<TOK, 2><<<blocks, threads, 0, stream>>>(codes, scales, cols, ids, v.rows(), v.vocab, control, x, logits);
  } else if (chunks == 5) {
    score_kernel<TOK, 5><<<blocks, threads, 0, stream>>>(codes, scales, cols, ids, v.rows(), v.vocab, control, x, logits);
  } else {
    score_kernel<TOK, 8><<<blocks, threads, 0, stream>>>(codes, scales, cols, ids, v.rows(), v.vocab, control, x, logits);
  }
}

// GitHub #881: launch_score on the six-bit form, `chunks` 1, 2, 4 or 8.
template <int TOK>
void launch_score_f6(int32_t chunks, unsigned blocks, cudaStream_t stream, const uint8_t *form,
                     const __nv_bfloat16 *scales, int32_t cols, const Vocab &v, const __nv_bfloat16 *x,
                     __nv_bfloat16 *logits) {
  const auto *ids = static_cast<const int32_t *>(v.ids->p);
  const auto *control = static_cast<const Control *>(v.control->p);
  const unsigned threads = kWarps * 32;
  if (chunks == 1) {
    score_f6_kernel<TOK, 1><<<blocks, threads, 0, stream>>>(form, scales, cols, ids, v.rows(), v.vocab, control, x, logits);
  } else if (chunks == 2) {
    score_f6_kernel<TOK, 2><<<blocks, threads, 0, stream>>>(form, scales, cols, ids, v.rows(), v.vocab, control, x, logits);
  } else if (chunks == 4) {
    score_f6_kernel<TOK, 4><<<blocks, threads, 0, stream>>>(form, scales, cols, ids, v.rows(), v.vocab, control, x, logits);
  } else {
    score_f6_kernel<TOK, 8><<<blocks, threads, 0, stream>>>(form, scales, cols, ids, v.rows(), v.vocab, control, x, logits);
  }
}

unsigned score_blocks(int32_t vocab) {
  static int sms = 0;
  if (sms == 0) {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess || sms <= 0) {
      sms = 1;
      (void)cudaGetLastError();
    }
  }
  const int32_t need = (vocab + kWarps * kRows - 1) / (kWarps * kRows);
  return static_cast<unsigned>(std::min(need, sms * 16));
}

}  // namespace

Vocab::~Vocab() {
  if (staged_copy != nullptr) cudaEventDestroy(staged_copy);
}

std::string refusal(const int32_t *ids, uint32_t count, int32_t vocab) {
  if (ids == nullptr || count == 0) return "a draft vocabulary holds no token id";
  if (count < static_cast<uint32_t>(kMaxTop)) {
    return "a draft vocabulary of " + std::to_string(count) + " token ids holds fewer than the " +
           std::to_string(kMaxTop) + " a draft step's candidates take";
  }
  if (static_cast<int64_t>(count) + kContextRows > vocab) {
    return "a draft vocabulary of " + std::to_string(count) + " token ids and its " + std::to_string(kContextRows) +
           " context rows hold more rows than the model's head of " + std::to_string(vocab) + ": it saves nothing";
  }
  std::vector<uint8_t> seen(static_cast<std::size_t>(std::max(vocab, 0)), 0);
  for (uint32_t i = 0; i < count; ++i) {
    if (ids[i] < 0 || ids[i] >= vocab) {
      return "the draft vocabulary's token id " + std::to_string(ids[i]) + " (entry " + std::to_string(i) +
             ") is outside the model's vocabulary of " + std::to_string(vocab);
    }
    if (seen[static_cast<std::size_t>(ids[i])] != 0) {
      return "the draft vocabulary holds token id " + std::to_string(ids[i]) + " twice (entry " + std::to_string(i) + ")";
    }
    seen[static_cast<std::size_t>(ids[i])] = 1;
  }
  return {};
}

std::size_t device_bytes(uint32_t listed, int32_t vocab, int32_t max_rows, bool context) {
  return aligned((static_cast<std::size_t>(listed) + (context ? kContextRows : 0)) * sizeof(int32_t)) +
         aligned(static_cast<std::size_t>(vocab)) + aligned(sizeof(Control)) + aligned(partial_bytes(vocab, max_rows)) +
         aligned(static_cast<std::size_t>(kPromptRows) * sizeof(int32_t));
}

std::size_t held_bytes(const Vocab &v) {
  const auto bytes = [](const ninfer::DeviceBuffer *b) -> std::size_t { return b != nullptr ? b->bytes : 0; };
  return bytes(v.ids.get()) + bytes(v.member.get()) + bytes(v.control.get()) + bytes(v.partial.get()) +
         bytes(v.staged.get());
}

std::unique_ptr<Vocab> create(const int32_t *ids, uint32_t count, int32_t vocab, int32_t max_rows, bool context,
                              std::string *error) {
  if (const std::string why = refusal(ids, count, vocab); !why.empty()) {
    *error = why;
    return nullptr;
  }
  auto v = std::make_unique<Vocab>();
  v->listed = static_cast<int32_t>(count);
  v->vocab = vocab;
  v->max_rows = std::max(max_rows, 1);
  v->context = context;
  v->in_list.assign(static_cast<std::size_t>(vocab), 0);
  std::vector<int32_t> rows(ids, ids + count);
  rows.resize(static_cast<std::size_t>(v->rows()), -1);
  std::vector<uint8_t> member(static_cast<std::size_t>(vocab), 0);
  for (uint32_t i = 0; i < count; ++i) {
    member[static_cast<std::size_t>(ids[i])] = 1;
    v->in_list[static_cast<std::size_t>(ids[i])] = 1;
  }
  try {
    const auto buffer = [](std::size_t bytes) { return std::make_unique<ninfer::DeviceBuffer>(aligned(bytes)); };
    v->ids = buffer(rows.size() * sizeof(int32_t));
    v->member = buffer(member.size());
    v->control = buffer(sizeof(Control));
    v->partial = buffer(partial_bytes(vocab, v->max_rows));
    v->staged = buffer(static_cast<std::size_t>(kPromptRows) * sizeof(int32_t));
    v->staging = std::make_unique<ninfer::PinnedHostBuffer>(static_cast<std::size_t>(kPromptRows) * sizeof(int32_t));
    v->ids->copy_from_host(rows.data(), rows.size() * sizeof(int32_t));
    v->member->copy_from_host(member.data(), member.size());
    const Control off{};
    v->control->copy_from_host(&off, sizeof(off));
  } catch (const std::exception &e) {
    *error = std::string("the draft vocabulary's buffers: ") + e.what();
    return nullptr;
  }
  if (const cudaError_t err = cudaEventCreateWithFlags(&v->staged_copy, cudaEventDisableTiming); err != cudaSuccess) {
    *error = std::string("the draft vocabulary's staging event: ") + cudaGetErrorString(err);
    return nullptr;
  }
  return v;
}

int32_t top(const Vocab &v, const Linear &head, const void *x, int32_t rows, int32_t k, void *logits, int32_t *ids,
            void *values, cudaStream_t stream, float *chances) {
  const bool f6 = head.format == WeightFormat::F6RowScale;  // GitHub #881
  if ((head.format != WeightFormat::Fp8RowScale && !f6) || head.rows != v.vocab || head.data == nullptr) {
    fn_set_error("draft vocabulary: the head is not an FP8 row-scale head of " + std::to_string(v.vocab) + " rows");
    return -1;
  }
  const int32_t need = head.cols / 512;
  const int32_t chunks = f6 ? (need <= 1 ? 1 : need <= 2 ? 2 : need <= 4 ? 4 : 8) : chunks_for(head.cols);
  if (chunks == 0 || head.cols % 64 != 0 || (f6 && (head.cols % 512 != 0 || head.cols > 4096))) {
    fn_set_error("draft vocabulary: a head of " + std::to_string(head.cols) + " columns (at most 4096, a multiple of 64)");
    return -1;
  }
  if (rows <= 0 || rows > v.max_rows || k < 1 || k > kMaxTop || x == nullptr || logits == nullptr || ids == nullptr) {
    fn_set_error("draft vocabulary: " + std::to_string(rows) + " rows (1.." + std::to_string(v.max_rows) + "), k " +
                 std::to_string(k) + " (1.." + std::to_string(kMaxTop) + ") or a null operand");
    return -1;
  }
  if (chances != nullptr && k != 1) {
    fn_set_error("draft vocabulary: a chance is stated for a draft step's best alone (k 1), not k " + std::to_string(k));
    return -1;
  }
  const auto *codes = static_cast<const uint8_t *>(head.data);
  const std::size_t codes_bytes = static_cast<std::size_t>(head.rows) * head.cols;
  const auto *scales = reinterpret_cast<const __nv_bfloat16 *>(codes + (codes_bytes + 255) / 256 * 256);
  const unsigned blocks = score_blocks(v.vocab);
  // The tokens a launch at a time, eight at most, each against the rows' sums in one order.
  for (int32_t t0 = 0; t0 < rows; t0 += kMaxTokens) {
    const int32_t tokens = std::min(kMaxTokens, rows - t0);
    const auto *xt = static_cast<const __nv_bfloat16 *>(x) + static_cast<std::size_t>(t0) * head.cols;
    auto *lt = static_cast<__nv_bfloat16 *>(logits) + static_cast<std::size_t>(t0) * v.vocab;
    if (f6) {
      switch (tokens) {
        case 1: launch_score_f6<1>(chunks, blocks, stream, codes, scales, head.cols, v, xt, lt); break;
        case 2: launch_score_f6<2>(chunks, blocks, stream, codes, scales, head.cols, v, xt, lt); break;
        case 3: launch_score_f6<3>(chunks, blocks, stream, codes, scales, head.cols, v, xt, lt); break;
        case 4: launch_score_f6<4>(chunks, blocks, stream, codes, scales, head.cols, v, xt, lt); break;
        case 5: launch_score_f6<5>(chunks, blocks, stream, codes, scales, head.cols, v, xt, lt); break;
        case 6: launch_score_f6<6>(chunks, blocks, stream, codes, scales, head.cols, v, xt, lt); break;
        case 7: launch_score_f6<7>(chunks, blocks, stream, codes, scales, head.cols, v, xt, lt); break;
        default: launch_score_f6<8>(chunks, blocks, stream, codes, scales, head.cols, v, xt, lt); break;
      }
      if (launched("score") != 0) return -1;
      continue;
    }
    switch (tokens) {
      case 1: launch_score<1>(chunks, blocks, stream, codes, scales, head.cols, v, xt, lt); break;
      case 2: launch_score<2>(chunks, blocks, stream, codes, scales, head.cols, v, xt, lt); break;
      case 3: launch_score<3>(chunks, blocks, stream, codes, scales, head.cols, v, xt, lt); break;
      case 4: launch_score<4>(chunks, blocks, stream, codes, scales, head.cols, v, xt, lt); break;
      case 5: launch_score<5>(chunks, blocks, stream, codes, scales, head.cols, v, xt, lt); break;
      case 6: launch_score<6>(chunks, blocks, stream, codes, scales, head.cols, v, xt, lt); break;
      case 7: launch_score<7>(chunks, blocks, stream, codes, scales, head.cols, v, xt, lt); break;
      default: launch_score<8>(chunks, blocks, stream, codes, scales, head.cols, v, xt, lt); break;
    }
    if (launched("score") != 0) return -1;
  }
  const dim3 grid(static_cast<unsigned>(slices(v.vocab)), static_cast<unsigned>(rows));
  const auto *row_ids = static_cast<const int32_t *>(v.ids->p);
  const auto *control = static_cast<const Control *>(v.control->p);
  auto *partial = static_cast<Entry *>(v.partial->p);
  const auto *l = static_cast<const __nv_bfloat16 *>(logits);
  auto *vals = static_cast<__nv_bfloat16 *>(values);
  if (k == 1) {
    top_partial_kernel<1><<<grid, kTopThreads, 0, stream>>>(l, row_ids, v.rows(), v.vocab, control, partial);
    top_merge_kernel<1><<<rows, kTopThreads, 0, stream>>>(partial, slices(v.vocab), 1, ids, vals);
    if (chances != nullptr) {
      // GitHub #833: the masses ride the partial buffer past the k = 1 lists, which take a sixteenth of it.
      auto *mass = reinterpret_cast<Mass *>(partial + static_cast<std::size_t>(rows) * slices(v.vocab));
      if (launched("top") != 0) return -1;
      mass_partial_kernel<<<grid, kTopThreads, 0, stream>>>(l, row_ids, v.rows(), v.vocab, control, mass);
      chance_kernel<<<static_cast<unsigned>(rows), 32, 0, stream>>>(mass, slices(v.vocab), chances);
    }
  } else {
    top_partial_kernel<kMaxTop><<<grid, kTopThreads, 0, stream>>>(l, row_ids, v.rows(), v.vocab, control, partial);
    top_merge_kernel<kMaxTop><<<rows, kTopThreads, 0, stream>>>(partial, slices(v.vocab), k, ids, vals);
  }
  return launched("top");
}

int32_t note_committed(const Vocab &v, const int32_t *licensed, const int32_t *commit, int32_t lanes,
                       int32_t columns, cudaStream_t stream) {
  if (licensed == nullptr || commit == nullptr || lanes <= 0 || columns <= 0) {
    fn_set_error("draft vocabulary: a round's committed tokens are null or empty");
    return -1;
  }
  if (!v.context) return 0;
  note_committed_kernel<<<1, 1, 0, stream>>>(licensed, commit, lanes, columns, static_cast<int32_t *>(v.ids->p),
                                             v.listed, static_cast<uint8_t *>(v.member->p), v.vocab,
                                             static_cast<Control *>(v.control->p));
  return launched("committed tokens");
}

int32_t note_prompt(Vocab &v, const int32_t *tokens, uint64_t count, cudaStream_t stream) {
  if (!v.context || tokens == nullptr || count == 0) return 0;
  // The prompt's latest kPromptRows distinct tokens outside the list, then in the prompt's order.
  std::vector<int32_t> latest;
  std::vector<uint8_t> seen(static_cast<std::size_t>(v.vocab), 0);
  for (uint64_t i = count; i-- > 0 && static_cast<int32_t>(latest.size()) < kPromptRows;) {
    const int32_t t = tokens[i];
    if (t < 0 || t >= v.vocab || v.in_list[static_cast<std::size_t>(t)] != 0 || seen[static_cast<std::size_t>(t)] != 0) {
      continue;
    }
    seen[static_cast<std::size_t>(t)] = 1;
    latest.push_back(t);
  }
  if (latest.empty()) return 0;
  std::reverse(latest.begin(), latest.end());
  // The pinned staging is rewritten only once its last copy has left it.
  if (const cudaError_t err = cudaEventSynchronize(v.staged_copy); err != cudaSuccess) {
    fn_set_error(std::string("draft vocabulary: the prompt's staging: ") + cudaGetErrorString(err));
    return -1;
  }
  std::copy(latest.begin(), latest.end(), static_cast<int32_t *>(v.staging->data()));
  const std::size_t bytes = latest.size() * sizeof(int32_t);
  if (cudaMemcpyAsync(v.staged->p, v.staging->data(), bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
      cudaEventRecord(v.staged_copy, stream) != cudaSuccess) {
    return launched("prompt staging");
  }
  note_prompt_kernel<<<1, 1, 0, stream>>>(static_cast<const int32_t *>(v.staged->p), static_cast<int32_t>(latest.size()),
                                          static_cast<int32_t *>(v.ids->p), v.listed,
                                          static_cast<uint8_t *>(v.member->p), v.vocab,
                                          static_cast<Control *>(v.control->p));
  return launched("prompt tokens");
}

int32_t read_control(const Vocab &v, Control *out, cudaStream_t stream) {
  if (cudaMemcpyAsync(out, v.control->p, sizeof(Control), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
      cudaStreamSynchronize(stream) != cudaSuccess) {
    return launched("control readout");
  }
  return 0;
}

}  // namespace ignis::flash_next::draft_vocab
