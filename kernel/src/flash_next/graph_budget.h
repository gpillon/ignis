// ignis kernel leaf -- what the execs of the prompt chunks' graphs may take of the card (OURS;
// GitHub #1024, from #951's line in prefill_graph.h).
//
// The VRAM plan holds a line for the execs a load keeps. An exec's own bytes are not something CUDA
// tells: what an instantiation takes of the card's free memory is the driver's for the whole
// process, and the card's free memory is every process's -- on the RTX 5090 it moved by 14 and by 56
// MiB while the server's process took nothing, beside execs of 4 and 6 MiB, so a budget that summed
// those drops filled up at some starts and not at others, and a load ran one more chunk of every
// prompt eagerly for good.
//
// So the execs alive at once are planned by their node counts: all their nodes times a node's planned
// bytes (`vram.prefill_graph_node_bytes`), and one margin for them together
// (`vram.prefill_graph_margin_bytes`), in the driver's 2 MiB pages. One margin, not one an exec: the
// same 1,217 nodes took 4 MiB at some starts and 10 at others, and the exec beside them the same 6 at
// both. The same graphs take the same bytes of the line at every start. The line is held by that plan
// alone: nothing here reads what an instantiation took. The card's free memory answers one question only, whether the
// card holds what the driver would have to ask it for: a destroyed exec's memory stays the
// driver's, so only what passes the most the execs were planned at before.
//
// Host-only, and linked against nothing: kernel/tests/test_flash_next_graph_budget.cpp holds it.
#pragma once

#include <cstddef>
#include <cstdint>

namespace ignis::flash_next {

// The driver's page, which the VRAM plan counts the line in too: crates/core/src/vram.rs's
// PREFILL_GRAPHS_PAGE_BYTES, whose test reads this line as text.
inline constexpr uint64_t kGraphPageBytes = 2ull << 20;

struct GraphBudget {
  // The plan's line for the execs alive at once, in bytes; 0, none.
  uint64_t line = 0;
  // What a node of an exec is planned to take.
  uint64_t node_bytes = 0;
  // What the execs alive at once are planned to take past their nodes, together.
  uint64_t margin_bytes = 0;

  // What the execs alive at once, of `nodes` nodes in all, take of the line together, in the driver's pages.
  constexpr uint64_t planned_bytes(std::size_t nodes) const {
    if (nodes == 0) return 0;
    return (node_bytes * nodes + margin_bytes + kGraphPageBytes - 1) / kGraphPageBytes * kGraphPageBytes;
  }

  // Whether an exec of `nodes` nodes may be instantiated beside execs of `kept_nodes` nodes in all, where
  // the driver holds `held` for the most that were alive at once before and the card has `free`
  // bytes free. One alone may whatever its size: the line is the most there is.
  constexpr bool fits(std::size_t kept_nodes, std::size_t nodes, uint64_t held, uint64_t free) const {
    if (line == 0 || kept_nodes == 0) return true;
    const uint64_t bytes = planned_bytes(kept_nodes + nodes);
    return bytes <= line && (bytes <= held || bytes - held <= free);
  }
};

}  // namespace ignis::flash_next
