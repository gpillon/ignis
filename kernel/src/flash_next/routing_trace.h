// ignis kernel leaf -- the decode rounds' routing, recorded to a file (OURS, ADR 0043; GitHub #855).
//
// The measurement switch IGNIS_ROUTING_TRACE=<dir> (program.cu): a Flash-Next program's load writes
// every plain decode round's routing to a file of its own in <dir>, for the expert residency's
// replay (crates/core/tests/support/routing_record.rs reads it and cuts it into the converter's
// trace layout). Per lane of a round and per layer: the router's top-k, and the lookahead's ranking
// -- the next layer's router on this layer's MoE input, ranked as the prefetch ranks it (rank_lookahead,
// kernel/src/residency.cu), its first `width` experts. The round's forward copies each layer's
// selection and lookahead logits into a page-locked block (`ids`, `logits`); after the round's
// synchronize, round() ranks them and appends the rows. Nothing here touches the card: a host test
// runs it on plain memory (kernel/tests/test_flash_next_routing_trace.cpp, against
// fixtures/routing_trace/v1.rtr).
//
// The file, little-endian:
//   header, 32 bytes: "IGRT", u32 version (1), u32 layers, u32 experts, u32 top_k, u32 width, u32 0,
//     u32 0;
//   then one row per lane of each round, in the round's lane order: u32 round (from 0), u32 sequence,
//     u32 position (the position of the token the round fed the lane), i16 ids[layers][top_k] (the
//     selection as the router wrote it), i16 ranking[layers][width] (the highest logit first by its
//     BF16 value, a tie to the lower id; -1 past the experts, and the whole last layer's, which has no
//     next layer).
// A sequence is the recorder's own number, from 0: a lane's rounds belong to one while its positions
// follow one another and no prompt span was prefilled on its slot in between. Rows are flushed at
// each round, so a process stopped hard leaves every whole round on disk; a stop inside a write
// leaves a partial row at the end, which the reader drops.

#pragma once

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ignis::flash_next::routing_trace {

// The file is little-endian, and the rows are the host's words copied as they are.
static_assert(std::endian::native == std::endian::little, "the routing trace writes little-endian words");

inline constexpr uint32_t kVersion = 1;
inline constexpr std::size_t kHeaderBytes = 32;
// The lookahead's width as served: the prefetch ranks the top 16 a lane (crates/core's
// DEFAULT_PREFETCH_WIDTH, the load's LOOKAHEAD_WIDTH; crates/core/tests/core_cpu/routing_recorder.rs
// holds the three equal).
inline constexpr uint32_t kWidth = 16;

// What a load records: its layers, its experts a layer, the router's top-k, the stored ranking's
// width, and the rows of its widest round (each layer's slice of the block holds that many).
struct Shape {
  uint32_t layers = 0;
  uint32_t experts = 0;
  uint32_t top_k = 0;
  uint32_t width = kWidth;
  uint32_t rows = 0;
};

// The ordering key of a logit, as the router's (moe_router_select.cuh's pick_key) and the prefetch's
// (residency.cu's rank_key): its value rounded to BF16 (to nearest, ties to even, as
// __float2bfloat16_rn), a NaN read as -inf and -0 as +0, mapped monotonically onto an unsigned
// number, so a larger key is a larger value and two values of one BF16 bucket tie.
inline uint32_t rank_key(float logit) {
  float v = std::isnan(logit) ? -std::numeric_limits<float>::infinity() : logit;
  if (v == 0.0f) v = 0.0f;
  uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  const uint32_t b = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
  return (b & 0x8000u) ? (~b & 0xFFFFu) : (b | 0x8000u);
}

// The first `width` experts of `logits` (`experts` of them) ranked as the prefetch ranks them: by
// rank_key, the highest first, a tie (one BF16 value, or NaN and -inf) to the lower id; -1 past
// `experts`.
inline void rank(const float *logits, uint32_t experts, uint32_t width, int16_t *out) {
  std::vector<uint32_t> key(experts);
  for (uint32_t e = 0; e < experts; ++e) key[e] = rank_key(logits[e]);
  std::vector<uint32_t> order(experts);
  for (uint32_t e = 0; e < experts; ++e) order[e] = e;
  const uint32_t n = std::min(width, experts);
  std::partial_sort(order.begin(), order.begin() + n, order.end(), [&](uint32_t a, uint32_t b) {
    return key[a] > key[b] || (key[a] == key[b] && a < b);
  });
  for (uint32_t i = 0; i < width; ++i) out[i] = i < n ? static_cast<int16_t>(order[i]) : int16_t{-1};
}

// The bytes of a row of `shape`.
inline std::size_t row_bytes(const Shape &shape) {
  return 3 * sizeof(uint32_t) +
         sizeof(int16_t) * static_cast<std::size_t>(shape.layers) * (shape.top_k + shape.width);
}

// The page-locked block a round's copies land in: ids I32 [layers][rows][top_k], then logits F32
// [layers][rows][experts].
inline std::size_t block_bytes(const Shape &shape) {
  const std::size_t cells = static_cast<std::size_t>(shape.layers) * shape.rows;
  return cells * shape.top_k * sizeof(int32_t) + cells * shape.experts * sizeof(float);
}

class Recorder {
 public:
  // A recorder of `shape` writing to `file` (owned, closed with the recorder) from `block`
  // (block_bytes(shape), borrowed); the header is written here.
  Recorder(std::FILE *file, std::string path, const Shape &shape, void *block, std::string *error)
      : file_(file), path_(std::move(path)), shape_(shape), block_(static_cast<unsigned char *>(block)) {
    unsigned char header[kHeaderBytes] = {'I', 'G', 'R', 'T'};
    const uint32_t words[7] = {kVersion, shape.layers, shape.experts, shape.top_k, shape.width, 0, 0};
    std::memcpy(header + 4, words, sizeof(words));
    (void)write(header, sizeof(header), error);
  }
  ~Recorder() {
    if (file_ != nullptr) std::fclose(file_);
  }
  Recorder(const Recorder &) = delete;
  Recorder &operator=(const Recorder &) = delete;

  // A recorder writing a new file in the directory `dir`, which must exist, named by the time and a
  // count this process keeps, so two loads, or two processes, never write one file. Null and *error
  // on failure.
  static std::unique_ptr<Recorder> open(const std::string &dir, const Shape &shape, void *block, std::string *error) {
    if (shape.layers == 0 || shape.experts == 0 || shape.top_k == 0 || shape.rows == 0 ||
        shape.experts > static_cast<uint32_t>(std::numeric_limits<int16_t>::max())) {
      *error = "a routing trace of " + std::to_string(shape.layers) + " layers, " + std::to_string(shape.experts) +
               " experts, top " + std::to_string(shape.top_k) + " and " + std::to_string(shape.rows) +
               " rows a round is not one this file can hold";
      return nullptr;
    }
    static std::atomic<uint64_t> count{0};
    const auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(
                           std::chrono::system_clock::now().time_since_epoch())
                           .count();
    std::string path = dir;
    while (!path.empty() && (path.back() == '/' || path.back() == '\\')) path.pop_back();
    path += "/routing-" + std::to_string(nanos) + "-" + std::to_string(count.fetch_add(1)) + ".rtr";
    std::FILE *file = std::fopen(path.c_str(), "wb");
    if (file == nullptr) {
      *error = "cannot create " + path + " (the directory must exist)";
      return nullptr;
    }
    auto recorder = std::make_unique<Recorder>(file, path, shape, block, error);
    if (recorder->failed_) return nullptr;
    return recorder;
  }

  const std::string &path() const { return path_; }
  const Shape &shape() const { return shape_; }

  // Where layer `layer`'s selection, I32 [rows][top_k], and its lookahead logits, F32
  // [rows][experts], are copied in a round.
  int32_t *ids(uint32_t layer) const {
    return reinterpret_cast<int32_t *>(block_) + static_cast<std::size_t>(layer) * shape_.rows * shape_.top_k;
  }
  float *logits(uint32_t layer) const {
    const std::size_t ids_bytes =
        static_cast<std::size_t>(shape_.layers) * shape_.rows * shape_.top_k * sizeof(int32_t);
    return reinterpret_cast<float *>(block_ + ids_bytes) + static_cast<std::size_t>(layer) * shape_.rows * shape_.experts;
  }

  // A prompt span was prefilled on `slot`: its next round starts a sequence.
  void prefill(int32_t slot) { lanes_.erase(slot); }

  // A round of `rows` lanes, lane i on `slots[i]` fed the token at `positions[i]`, its copies done:
  // its rows appended and flushed. False and *error when the file takes them not, and for every
  // round after a write that failed, which may have left a partial row the next would follow.
  bool round(uint32_t rows, const int32_t *slots, const int32_t *positions, std::string *error) {
    if (failed_) {
      *error = "writing " + path_ + " failed before: no round is appended after it";
      return false;
    }
    if (rows > shape_.rows) {
      *error = "a round of " + std::to_string(rows) + " lanes past the " + std::to_string(shape_.rows) + " recorded";
      return false;
    }
    const std::size_t bytes = row_bytes(shape_);
    std::vector<unsigned char> out(bytes * rows);
    std::vector<int16_t> ranking(shape_.width);
    for (uint32_t r = 0; r < rows; ++r) {
      Lane &lane = lane_of(slots[r], positions[r]);
      unsigned char *row = out.data() + bytes * r;
      const uint32_t head[3] = {round_, lane.sequence, static_cast<uint32_t>(positions[r])};
      std::memcpy(row, head, sizeof(head));
      unsigned char *ids_out = row + sizeof(head);
      unsigned char *rank_out = ids_out + sizeof(int16_t) * static_cast<std::size_t>(shape_.layers) * shape_.top_k;
      for (uint32_t l = 0; l < shape_.layers; ++l) {
        const int32_t *selected = ids(l) + static_cast<std::size_t>(r) * shape_.top_k;
        for (uint32_t k = 0; k < shape_.top_k; ++k) {
          const auto id = static_cast<int16_t>(selected[k]);
          std::memcpy(ids_out + sizeof(int16_t) * (static_cast<std::size_t>(l) * shape_.top_k + k), &id, sizeof(id));
        }
        if (l + 1 < shape_.layers) {
          rank(logits(l) + static_cast<std::size_t>(r) * shape_.experts, shape_.experts, shape_.width, ranking.data());
        } else {
          std::fill(ranking.begin(), ranking.end(), int16_t{-1});
        }
        std::memcpy(rank_out + sizeof(int16_t) * static_cast<std::size_t>(l) * shape_.width, ranking.data(),
                    sizeof(int16_t) * shape_.width);
      }
      lane.next = positions[r] + 1;
    }
    ++round_;
    return write(out.data(), out.size(), error);
  }

 private:
  struct Lane {
    uint32_t sequence = 0;
    int64_t next = 0;
  };

  // The lane `slot` is, a new sequence where none runs on it or `position` does not follow its last.
  Lane &lane_of(int32_t slot, int32_t position) {
    auto found = lanes_.find(slot);
    if (found == lanes_.end() || found->second.next != position) {
      Lane lane;
      lane.sequence = next_sequence_++;
      lane.next = position;
      found = lanes_.insert_or_assign(slot, lane).first;
    }
    return found->second;
  }

  // Latches failed_ on a short write or a failed flush.
  bool write(const void *bytes, std::size_t size, std::string *error) {
    if (std::fwrite(bytes, 1, size, file_) != size || std::fflush(file_) != 0) {
      failed_ = true;
      *error = "writing " + path_ + " failed";
      return false;
    }
    return true;
  }

  std::FILE *file_ = nullptr;
  std::string path_;
  Shape shape_;
  unsigned char *block_ = nullptr;
  std::unordered_map<int32_t, Lane> lanes_;
  uint32_t next_sequence_ = 0;
  uint32_t round_ = 0;
  bool failed_ = false;
};

}  // namespace ignis::flash_next::routing_trace
