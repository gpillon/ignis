// ignis kernel leaf -- what the execs of the prompt chunks' graphs may take of the card (OURS;
// GitHub #1024, from #951's line in prefill_graph.h).
//
// The VRAM plan holds a line for the execs a load keeps. An exec's own bytes are not something CUDA
// tells: what an instantiation takes of the card's free memory is the driver's for the whole
// process, and the card's free memory is every process's -- on the RTX 5090 a browser or the desktop
// moved it by 14 to 182 MiB beside an exec of 6, so a budget that summed those drops filled up at
// some starts and not at others, and a load ran one more chunk of every prompt eagerly for good.
//
// So an exec is planned by its node count: the nodes times a node's planned bytes
// (`vram.prefill_graph_node_bytes`), in the driver's 2 MiB pages, and one page more, which is what
// the execs of few nodes took past that rate. The same graphs take the same bytes of the line at
// every start. The card's free memory answers one question only, whether the
// card holds what the driver would have to ask it for: a destroyed exec's memory stays the
// driver's, so only what passes the most the execs were planned at before.
//
// Host-only, and linked against nothing: kernel/tests/test_flash_next_graph_budget.cpp holds it.
#pragma once

#include <cstddef>
#include <cstdint>

namespace ignis::flash_next {

struct GraphBudget {
  // The plan's line for the execs alive at once, in bytes; 0, none.
  uint64_t line = 0;
  // What a node of an exec is planned to take.
  uint64_t node_bytes = 0;

  // What an exec of `nodes` nodes takes of the line, in the driver's pages.
  constexpr uint64_t exec_bytes(std::size_t nodes) const {
    constexpr uint64_t kPage = 2ull << 20;
    return nodes == 0 ? 0 : (node_bytes * nodes + kPage - 1) / kPage * kPage + kPage;
  }

  // Whether an exec of `nodes` nodes may be instantiated beside execs planned at `kept` bytes, where
  // the driver holds `held` for the most that were alive at once before and the card has `free`
  // bytes free. One alone may whatever its size: the line is the most there is.
  constexpr bool fits(uint64_t kept, std::size_t nodes, uint64_t held, uint64_t free) const {
    if (line == 0 || kept == 0) return true;
    const uint64_t bytes = kept + exec_bytes(nodes);
    return bytes <= line && (bytes <= held || bytes - held <= free);
  }
};

}  // namespace ignis::flash_next
