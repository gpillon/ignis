// Qwen4-35B-A3B's routed experts in NVFP4, on the host -- OURS (GitHub #848, spec #842).
//
// The record (docs/formats/flash-next-layout.md §15.1), restated from the layout: synthetic
// records at the model's shapes, the real file's records of one layer, and the arithmetic
// kernel/include/ignis_moe.h defines for prompt rows, as the reference a kernel is held to. The
// reference rounds where the header says a kernel rounds (the activation quantizer, the BF16 h,
// the products' scaling, the fixed-point word) and sums each product exactly, in double, so the
// tensor cores' FP32 order is what it leaves the kernel to differ by.
#ifndef IGNIS_MOE_NVFP4_HOST_H
#define IGNIS_MOE_NVFP4_HOST_H

#include "moe_experts_common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace moe_test::nvfp4 {

static_assert(kH == 2048 && kI == 512 && kE == 256 && kTop == 8, "Qwen4-35B-A3B's geometry");

constexpr uint64_t round256(uint64_t v) { return (v + 255) / 256 * 256; }

// A [rows][cols] record's planes: codes, the swizzled E4M3 block scales, the FP32 divisor and the
// FP32 weight scale 4 bytes after it.
struct Shape {
  int rows, cols;
  uint64_t scales() const { return round256(static_cast<uint64_t>(rows) * cols / 2); }
  uint64_t divisor() const { return scales() + static_cast<uint64_t>(rows) * cols / 16; }
  uint64_t weight_scale() const { return divisor() + 4; }
  uint64_t bytes() const { return round256(divisor() + 8); }
  uint64_t scale_byte(int row, int group) const {
    return ((((static_cast<uint64_t>(row) / 128) * (cols / 64) + group / 4) * 32 + row % 32) * 4 + (row % 128) / 32) * 4 +
           group % 4;
  }
};
constexpr Shape kGateUp{2 * kI, kH};
constexpr Shape kDown{kH, kI};

inline float weight_scale(const uint8_t *record, const Shape &s) {
  float v;
  std::memcpy(&v, record + s.weight_scale(), 4);
  return v;
}

inline const float *e2m1_values() {
  static const float v[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                              -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  return v;
}

inline const float *e4m3_values() {
  static float v[256];
  static bool ready = false;
  if (!ready) {
    for (int c = 0; c < 256; ++c) v[c] = e4m3_to_f32(static_cast<uint8_t>(c));
    ready = true;
  }
  return v;
}

// The E4M3FN code nearest `v` >= 0, ties to the even code, saturated to 448 (cvt.rn.satfinite).
inline uint8_t e4m3_code(float v) {
  const float *val = e4m3_values();
  if (!(v > 0.0f)) return 0;
  if (v >= 448.0f) return 0x7E;
  int lo = 0, hi = 0x7E;  // val[lo] <= v < val[hi]
  while (hi - lo > 1) {
    const int mid = (lo + hi) / 2;
    if (val[mid] <= v) lo = mid; else hi = mid;
  }
  const float dl = v - val[lo], dh = val[hi] - v;
  if (dl < dh) return static_cast<uint8_t>(lo);
  if (dh < dl) return static_cast<uint8_t>(hi);
  return static_cast<uint8_t>(lo % 2 == 0 ? lo : hi);
}

// The E2M1 code of `v`, nearest, ties to the even code, saturated to +-6; the sign in bit 3.
inline uint8_t e2m1_code(float v) {
  const float a = std::fabs(v);
  uint8_t best = 7;
  if (a < 6.0f) {
    float gap = std::numeric_limits<float>::infinity();
    for (uint8_t c = 0; c < 8; ++c) {
      const float d = std::fabs(a - e2m1_values()[c]);
      if (d < gap || (d == gap && c % 2 == 0)) {
        gap = d;
        best = c;
      }
    }
  }
  return static_cast<uint8_t>(best | (std::signbit(v) ? 8 : 0));
}

// What a quantizer made of its blocks: how many there were, how many asked for a scale past
// e4m3's 448 (clipped), and of their codes how many are not zero. A comparison whose h is mostly
// clipped or zero proves little, so the test reports these and bounds them.
struct Stats {
  uint64_t blocks = 0, clipped = 0, codes = 0, nonzero = 0;
  double clipped_share() const { return blocks > 0 ? static_cast<double>(clipped) / blocks : 0.0; }
  double nonzero_share() const { return codes > 0 ? static_cast<double>(nonzero) / codes : 0.0; }
};

// `n` values quantized by the static scale `s` in blocks of 16 and read back without `s`: each
// e2m1 x b (ignis_moe.h's quantizer).
inline void quantize_row(const float *v, int n, float s, float *out, Stats *stats = nullptr) {
  for (int b0 = 0; b0 < n; b0 += 16) {
    float amax = 0.0f;
    for (int i = 0; i < 16; ++i) amax = std::max(amax, std::fabs(v[b0 + i]));
    const uint8_t b = e4m3_code((amax / 6.0f) / s);
    if (stats != nullptr) {
      ++stats->blocks;
      stats->clipped += (amax / 6.0f) / s > 448.0f;
      stats->codes += 16;
    }
    if (b == 0) {
      for (int i = 0; i < 16; ++i) out[b0 + i] = 0.0f;
      continue;
    }
    const float scale = e4m3_values()[b];
    const float d = scale * s;
    for (int i = 0; i < 16; ++i) {
      const uint8_t code = e2m1_code(v[b0 + i] / d);
      out[b0 + i] = e2m1_values()[code] * scale;
      if (stats != nullptr) stats->nonzero += (code & 7) != 0;
    }
  }
}

// Row `row` of a record times `a` (cols values), each product exact, summed in double; without
// the weight scale.
inline double row_dot(const uint8_t *record, const Shape &s, int row, const float *a) {
  const uint8_t *codes = record + static_cast<uint64_t>(row) * s.cols / 2;
  double sum = 0.0;
  for (int g = 0; g < s.cols / 16; ++g) {
    const double scale = e4m3_values()[record[s.scales() + s.scale_byte(row, g)]];
    double part = 0.0;
    for (int i = 0; i < 8; ++i) {
      const uint8_t byte = codes[g * 8 + i];
      part += static_cast<double>(e2m1_values()[byte & 15]) * a[g * 16 + 2 * i] +
              static_cast<double>(e2m1_values()[byte >> 4]) * a[g * 16 + 2 * i + 1];
    }
    sum += part * scale;
  }
  return sum;
}

inline float silu_f(float v) { return v / (1.0f + std::exp(-v)); }
inline float bf16_round(float v) { return bf16_to_f32(f32_to_bf16(v)); }
inline int64_t fixed_word(float v) { return std::llrint(static_cast<double>(v) * 4294967296.0); }

// A layer: 256 experts' records, each gate/up's then down's, on the host and the device, the
// slot table that points at them, and the layer's two activation scales.
struct Layer {
  std::vector<uint8_t> host;
  DeviceBytes records;
  DeviceBytes slots;
  ignis_moe_nvfp4_scales scales{0.0f, 0.0f};
  static uint64_t expert_bytes() { return kGateUp.bytes() + kDown.bytes(); }
  const uint8_t *gate_up(int e) const { return host.data() + static_cast<uint64_t>(e) * expert_bytes(); }
  const uint8_t *down(int e) const { return gate_up(e) + kGateUp.bytes(); }

  void place() {
    records = DeviceBytes(host.size());
    upload(records, host);
    std::vector<ignis_moe_slot> table(2 * kE);
    for (int e = 0; e < kE; ++e) {
      const uint8_t *base = records.as<uint8_t>() + static_cast<uint64_t>(e) * expert_bytes();
      table[2 * e + IGNIS_MOE_PROJ_GATE_UP] = ignis_moe_slot{base, IGNIS_MOE_SLOT_NVFP4, 0};
      table[2 * e + IGNIS_MOE_PROJ_DOWN] = ignis_moe_slot{base + kGateUp.bytes(), IGNIS_MOE_SLOT_NVFP4, 0};
    }
    slots = DeviceBytes(table.size() * sizeof(ignis_moe_slot));
    upload(slots, table);
  }
};

// 256 distinct synthetic records: hashed codes, block scales 2^-3 .. 2^4, a weight scale of
// about 1e-3, and a divisor no scale of the arithmetic is (a kernel that read it would fail).
inline void synthetic_layer(Layer &layer, uint32_t stream) {
  layer.host.assign(Layer::expert_bytes() * kE, 0);
  for (int e = 0; e < kE; ++e) {
    for (int p = 0; p < 2; ++p) {
      const Shape &s = p == 0 ? kGateUp : kDown;
      uint8_t *rec = layer.host.data() + static_cast<uint64_t>(e) * Layer::expert_bytes() + (p == 0 ? 0 : kGateUp.bytes());
      const uint32_t salt = stream + static_cast<uint32_t>(e * 2 + p) * 7919u;
      const uint64_t code_bytes = static_cast<uint64_t>(s.rows) * s.cols / 2;
      for (uint64_t i = 0; i < code_bytes; i += 4) {
        const uint32_t w = hash_u32(salt, i / 4);
        std::memcpy(rec + i, &w, 4);
      }
      const uint64_t scale_bytes = static_cast<uint64_t>(s.rows) * s.cols / 16;
      for (uint64_t i = 0; i < scale_bytes; ++i) {
        rec[s.scales() + i] = static_cast<uint8_t>(0x20 + hash_u32(salt + 1, i) % 0x39);  // 0.125 .. 16
      }
      const float divisor = 777.0f;
      const float ws = 5e-4f + 1.5e-3f * static_cast<float>(hash_u32(salt + 2, 0) % 1000) / 1000.0f;
      std::memcpy(rec + s.divisor(), &divisor, 4);
      std::memcpy(rec + s.weight_scale(), &ws, 4);
    }
  }
}

// ---- the real file (the .ignis container: a 32-byte prefix, the card, the JSON index, the
// objects from `payload`) ------------------------------------------------------------------------

inline int seek64(std::FILE *f, uint64_t at) {
#ifdef _WIN32
  return _fseeki64(f, static_cast<long long>(at), SEEK_SET);
#else
  return fseeko(f, static_cast<off_t>(at), SEEK_SET);
#endif
}

struct IgnisFile {
  std::FILE *f = nullptr;
  std::string index;
  uint64_t payload = 0;
  ~IgnisFile() {
    if (f != nullptr) std::fclose(f);
  }
  bool open(const std::string &path) {
    f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    uint8_t prefix[32];
    if (std::fread(prefix, 1, 32, f) != 32 || std::memcmp(prefix, "IGNISMDL", 8) != 0) return false;
    uint32_t card = 0;
    uint64_t index_bytes = 0;
    std::memcpy(&card, prefix + 12, 4);
    std::memcpy(&index_bytes, prefix + 16, 8);
    std::memcpy(&payload, prefix + 24, 8);
    index.resize(index_bytes);
    return seek64(f, 32 + static_cast<uint64_t>(card)) == 0 && std::fread(index.data(), 1, index_bytes, f) == index_bytes;
  }
  // The object `name`'s place in the file and its size, or false.
  bool find(const std::string &name, uint64_t *at, uint64_t *bytes) const {
    const std::size_t i = index.find("\"name\":\"" + name + "\"");
    if (i == std::string::npos) return false;
    const std::size_t open = index.rfind('{', i), close = index.find('}', i);
    const std::string entry = index.substr(open, close - open);
    auto number = [&](const char *key) -> uint64_t {
      const std::size_t k = entry.find(std::string("\"") + key + "\":");
      return k == std::string::npos ? UINT64_MAX : std::strtoull(entry.c_str() + k + std::strlen(key) + 3, nullptr, 10);
    };
    *at = number("offset");
    *bytes = number("bytes");
    if (*at == UINT64_MAX || *bytes == UINT64_MAX) return false;
    *at += payload;
    return true;
  }
  bool read(const std::string &name, uint64_t want, void *out) const {
    uint64_t at = 0, bytes = 0;
    if (!find(name, &at, &bytes) || bytes != want) return false;
    return seek64(f, at) == 0 && std::fread(out, 1, want, f) == want;
  }
};

// Layer `l`'s 256 experts and activation scales from the file, and its row of record/expert_traffic
// (how many of the calibration's assignments each expert took). False with `why`.
inline bool real_layer(const IgnisFile &file, int l, Layer &layer, std::vector<int64_t> &traffic, std::string &why) {
  layer.host.assign(Layer::expert_bytes() * kE, 0);
  const std::string prefix = "layers." + std::to_string(l) + ".mlp.experts.";
  for (int e = 0; e < kE; ++e) {
    uint8_t *gu = layer.host.data() + static_cast<uint64_t>(e) * Layer::expert_bytes();
    if (!file.read(prefix + std::to_string(e) + ".gate_up_proj", kGateUp.bytes(), gu) ||
        !file.read(prefix + std::to_string(e) + ".down_proj", kDown.bytes(), gu + kGateUp.bytes())) {
      why = "no NVFP4 record of " + prefix + std::to_string(e) + " the size of the layout's";
      return false;
    }
  }
  if (!file.read(prefix + "gate_up_proj.input_scale", 4, &layer.scales.gate_up) ||
      !file.read(prefix + "down_proj.input_scale", 4, &layer.scales.down)) {
    why = "no input_scale of " + prefix;
    return false;
  }
  std::vector<int64_t> all(40 * kE);
  if (!file.read("record/expert_traffic", all.size() * 8, all.data())) {
    why = "no record/expert_traffic [40, 256]";
    return false;
  }
  traffic.assign(all.begin() + static_cast<std::ptrdiff_t>(l) * kE, all.begin() + static_cast<std::ptrdiff_t>(l + 1) * kE);
  return true;
}

// ---- the reference ------------------------------------------------------------------------------

// Token t's h for each of its kTop assignments, [kTop][kI]: x quantized by the gate/up scale,
// h = bf16(silu(g x a) x (u x a)), a = s_w x s.
inline std::vector<float> token_h(const Layer &layer, const uint16_t *x, const int32_t *ids, Stats *stats = nullptr) {
  std::vector<float> xf(kH), xq(kH), h(static_cast<std::size_t>(kTop) * kI);
  for (int k = 0; k < kH; ++k) xf[k] = bf16_to_f32(x[k]);
  quantize_row(xf.data(), kH, layer.scales.gate_up, xq.data(), stats);
  for (int r = 0; r < kTop; ++r) {
    const uint8_t *rec = layer.gate_up(ids[r]);
    const float a = weight_scale(rec, kGateUp) * layer.scales.gate_up;
    for (int j = 0; j < kI; ++j) {
      const float g = static_cast<float>(row_dot(rec, kGateUp, j, xq.data()));
      const float u = static_cast<float>(row_dot(rec, kGateUp, kI + j, xq.data()));
      h[static_cast<std::size_t>(r) * kI + j] = bf16_round(silu_f(g * a) * (u * a));
    }
  }
  return h;
}

// Token t's fixed-point output, [kH], from its h: each h quantized by the down scale, each output
// y x a times the routing weight, one fixed-point word each, summed.
inline std::vector<int64_t> token_out(const Layer &layer, const std::vector<float> &h, const int32_t *ids,
                                      const float *weights, Stats *stats = nullptr) {
  std::vector<int64_t> out(kH, 0);
  std::vector<float> hq(kI);
  for (int r = 0; r < kTop; ++r) {
    quantize_row(h.data() + static_cast<std::size_t>(r) * kI, kI, layer.scales.down, hq.data(), stats);
    const uint8_t *rec = layer.down(ids[r]);
    const float a = weight_scale(rec, kDown) * layer.scales.down;
    for (int n = 0; n < kH; ++n) {
      const float y = static_cast<float>(row_dot(rec, kDown, n, hq.data()));
      out[n] += fixed_word(weights[r] * (y * a));
    }
  }
  return out;
}

}  // namespace moe_test::nvfp4

#endif  // IGNIS_MOE_NVFP4_HOST_H
