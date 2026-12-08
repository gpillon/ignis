// GitHub #855: the decode rounds' routing recorder of IGNIS_ROUTING_TRACE
// (kernel/src/flash_next/routing_trace.h) -- OURS.
//
// A fixed scenario on plain memory -- two lanes on slots 5 and 9, a prompt prefilled on slot 9 between
// rounds, a lane whose position skips, a NaN among the lookahead logits, ties among them -- writes
// fixtures/routing_trace/v1.rtr byte for byte. That file was written from the format's text alone
// (not from this writer), and crates/core's reader (tests/support/routing_record.rs) is held to the
// same file, so the writer and the reader agree through it. Then: a missing directory refused by
// name, two recorders in one directory writing two files, a round wider than the shape refused, a
// ranking past the experts padded with -1.
//
// ADR 0006 / docs/agents/testing.md: no SKIP_RETURN_CODE -- but nothing here needs a GPU.

#include "flash_next/routing_trace.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

#ifndef IGNIS_ROUTING_TRACE_FIXTURE
#error "IGNIS_ROUTING_TRACE_FIXTURE must name fixtures/routing_trace/v1.rtr"
#endif

namespace {

namespace rt = ignis::flash_next::routing_trace;

int g_failed = 0;

void check(bool ok, const std::string &what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++g_failed;
}

std::vector<unsigned char> read_all(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  return std::vector<unsigned char>(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

// The fixture's shape and inputs (routing_fixture.py wrote the file from the same rule).
constexpr uint32_t kLayers = 3, kExperts = 8, kTopK = 2, kWidth = 4, kRows = 2;

int32_t id_of(uint32_t round, uint32_t row, uint32_t layer, uint32_t k) {
  return static_cast<int32_t>((round + 2 * row + 3 * layer + 5 * k) % 8);
}

float logit_of(uint32_t round, uint32_t row, uint32_t layer, uint32_t expert) {
  if (round == 1 && row == 0 && layer == 0 && expert == 6) return std::numeric_limits<float>::quiet_NaN();
  return static_cast<float>((3 * expert + round + row + layer) % 5);
}

// What a round's copies leave in the block.
void fill(rt::Recorder &recorder, uint32_t round) {
  for (uint32_t l = 0; l < kLayers; ++l) {
    for (uint32_t r = 0; r < kRows; ++r) {
      for (uint32_t k = 0; k < kTopK; ++k) recorder.ids(l)[r * kTopK + k] = id_of(round, r, l, k);
      for (uint32_t e = 0; e < kExperts; ++e) recorder.logits(l)[r * kExperts + e] = logit_of(round, r, l, e);
    }
  }
}

std::filesystem::path fresh_dir(const char *name) {
  const auto dir = std::filesystem::temp_directory_path() / name;
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

void check_scenario() {
  const auto dir = fresh_dir("ignis_routing_trace_test");
  const rt::Shape shape{kLayers, kExperts, kTopK, kWidth, kRows};
  check(rt::row_bytes(shape) == 48, "a row is 12 bytes of head, 6 ids and 12 ranks");
  std::vector<unsigned char> block(rt::block_bytes(shape));
  check(block.size() == kLayers * kRows * (kTopK * 4 + kExperts * 4), "the block holds every layer's ids and logits");
  std::string error;
  std::string path;
  {
    auto recorder = rt::Recorder::open(dir.string(), shape, block.data(), &error);
    check(recorder != nullptr, "the recorder opens: " + error);
    if (recorder == nullptr) return;
    path = recorder->path();
    recorder->prefill(5);
    recorder->prefill(9);
    const int32_t slots0[] = {5, 9}, positions0[] = {10, 3};
    fill(*recorder, 0);
    {
      const bool done = recorder->round(2, slots0, positions0, &error);
      check(done, "round 0: " + error);
    }
    const int32_t positions1[] = {11, 4};
    fill(*recorder, 1);
    {
      const bool done = recorder->round(2, slots0, positions1, &error);
      check(done, "round 1: " + error);
    }
    recorder->prefill(9);
    const int32_t slots2[] = {9, 5}, positions2[] = {20, 12};
    fill(*recorder, 2);
    {
      const bool done = recorder->round(2, slots2, positions2, &error);
      check(done, "round 2: " + error);
    }
    const int32_t slots3[] = {5}, positions3[] = {14};
    fill(*recorder, 3);
    {
      const bool done = recorder->round(1, slots3, positions3, &error);
      check(done, "round 3: " + error);
    }
    const int32_t slots4[] = {5, 9, 1}, positions4[] = {15, 21, 0};
    const bool wider = recorder->round(3, slots4, positions4, &error);
    check(!wider, "a round wider than the shape is refused: " + error);
  }
  const auto written = read_all(path);
  const auto expected = read_all(IGNIS_ROUTING_TRACE_FIXTURE);
  check(expected.size() == 368, "the fixture holds a header and 7 rows");
  check(written == expected, "the scenario writes fixtures/routing_trace/v1.rtr byte for byte (" +
                                 std::to_string(written.size()) + " bytes written)");
  std::filesystem::remove_all(dir);
}

void check_files_and_refusals() {
  const rt::Shape shape{kLayers, kExperts, kTopK, kWidth, kRows};
  std::vector<unsigned char> block(rt::block_bytes(shape));
  std::string error;
  const auto missing = std::filesystem::temp_directory_path() / "ignis_routing_trace_missing" / "below";
  std::filesystem::remove_all(missing.parent_path());
  const bool opened = rt::Recorder::open(missing.string(), shape, block.data(), &error) != nullptr;
  check(!opened && error.find("ignis_routing_trace_missing") != std::string::npos,
        "a missing directory is refused by name: " + error);
  const auto dir = fresh_dir("ignis_routing_trace_two");
  {
    auto a = rt::Recorder::open(dir.string(), shape, block.data(), &error);
    auto b = rt::Recorder::open(dir.string() + "/", shape, block.data(), &error);
    check(a != nullptr && b != nullptr && a->path() != b->path(), "two recorders in one directory write two files");
  }
  std::size_t files = 0;
  for (const auto &entry : std::filesystem::directory_iterator(dir)) {
    files += entry.path().extension() == ".rtr" && std::filesystem::file_size(entry.path()) == rt::kHeaderBytes;
  }
  check(files == 2, "each file holds its header alone");
  std::filesystem::remove_all(dir);
  const rt::Shape none{kLayers, kExperts, kTopK, kWidth, 0};
  const bool none_opened = rt::Recorder::open(std::filesystem::temp_directory_path().string(), none, block.data(), &error) != nullptr;
  check(!none_opened && error.find("0 rows") != std::string::npos, "a shape of no rows is refused: " + error);
  const float logits[3] = {0.5f, 2.0f, 0.5f};
  int16_t ranked[5] = {};
  rt::rank(logits, 3, 5, ranked);
  check(ranked[0] == 1 && ranked[1] == 0 && ranked[2] == 2 && ranked[3] == -1 && ranked[4] == -1,
        "a ranking past the experts is padded with -1, a tie to the lower id");
}

}  // namespace

int main() {
  check_scenario();
  check_files_and_refusals();
  std::printf("%s (%d failed)\n", g_failed == 0 ? "PASS" : "FAIL", g_failed);
  return g_failed == 0 ? 0 : 1;
}
