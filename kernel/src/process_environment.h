// ignis kernel leaf: the process environment as the operating system holds it -- OURS.
//
// The leaf's measurement switches (IGNIS_GDN_PREFILL, IGNIS_HQ_DECODE_ATTENTION) are read at each
// model load from here, not with std::getenv: on Windows the C runtime's getenv holds a copy taken
// at start, which a later SetEnvironmentVariable (Rust's std::env::set_var, as a test that loads
// under both routes does) does not reach.
#pragma once

#include <atomic>
#include <cstddef>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <utility>

namespace ignis {

// `name` in the operating system's environment block, empty when unset.
std::string process_environment(const char *name);

// What the measurement switch `name` names in the operating system's environment
// (`process_environment`), read at each call: the one parse of every switch of the leaf. `unset`
// when it is unset or empty, else the value paired with the spelling it equals. Throws
// std::invalid_argument, naming the variable and the spellings, on any other value.
template <class Value>
Value named_switch(const char *name, Value unset,
                   std::initializer_list<std::pair<const char *, Value>> spellings) {
  const std::string named = process_environment(name);
  if (named.empty()) return unset;
  for (const auto &spelling : spellings) {
    if (named == spelling.first) return spelling.second;
  }
  std::string expected;
  std::size_t i = 0;
  for (const auto &spelling : spellings) {
    expected += i == 0 ? "" : i + 1 == spellings.size() ? " or " : ", ";
    expected += std::string("`") + spelling.first + "`";
    ++i;
  }
  throw std::invalid_argument(std::string(name) + " is " + expected + ", not `" + named + "`");
}

// The review of spec #954: a measurement switch read at a load and kept, so no launch reads the
// environment. `get` the value the last read kept (an atomic load; a first get before any read reads
// it then); `read` parses the environment again (`parse`, a named_switch) and keeps its value, throwing
// as it does, the value kept before left as it was. A model load reads its switches, and so does a test
// that changes one between its calls.
template <class Value>
class KeptSwitch {
 public:
  using Parse = Value (*)();
  explicit KeptSwitch(Parse parse) : parse_(parse) {}
  Value get() {
    if (!kept_.load(std::memory_order_acquire)) return read();
    return value_.load(std::memory_order_relaxed);
  }
  Value read() {
    const Value value = parse_();
    value_.store(value, std::memory_order_relaxed);
    kept_.store(true, std::memory_order_release);
    return value;
  }

 private:
  Parse parse_;
  std::atomic<Value> value_{};
  std::atomic<bool> kept_{false};
};

// What a measurement switch of the leaf names at a load: unset (or empty), `ours` or `vendored`.
enum class RouteSwitch { Unset, Ours, Vendored };

// The switch `name` (`named_switch`): `ours` or `vendored`. Throws std::invalid_argument, naming
// the variable, on any other value.
RouteSwitch route_switch(const char *name);

// GitHub #862: whether a load takes the routes only the sm_120a set's image holds, by the switch
// IGNIS_SM120A_ROUTES: unset (or empty) or `1`, the card's own; `0`, none of those an older card
// replaces, as on a card without that image (an RTX 30 or RTX 40), so the RTX 5090 runs the routes
// those cards run. The NVFP4 decode kernel stays prepared: an NVFP4 file loads on Blackwell alone
// and its decode has no other route. Throws std::invalid_argument, naming the variable, on any
// other value.
bool sm120a_routes();

// GitHub #986: whether a verify call past 8 rows takes the dense FP8 matrices and the mixes in one launch a
// product, by the switch IGNIS_FP8_VERIFY: unset (or empty) or `1`, yes; `0`, in launches of 8 rows. Throws
// std::invalid_argument, naming the variable, on any other value.
bool fp8_verify_route();

} // namespace ignis
