---
status: accepted
---

# A catalog entry states the smallest card class it loads on; aliases resolve within a family; a switch refuses before teardown

A model the card cannot hold was found out only after the loaded one was torn down, and clients are configured
with a family's id, whose entry may not fit a small card. So the catalog (ADR 0047) says first what a card loads.

- **An entry states the smallest card class it loads on** (ADR 0063) and the oldest GPU generation (ADR 0079), and
  fits a card by both. Either is optional: an entry that states none is never refused by it, the VRAM plan still
  guarding, so an older operator catalog starts. A number that is no class refuses the catalog.
- **Aliases.** An entry may answer to its family's own id, or to another entry's served id of its family; an alias
  resolves only within one family, and only to an entry the card loads.
- **One resolve step, which every caller takes** (start, switch, request, download, the lists). An id stands when
  its own entry fits; else the entry of its family that lists it and fits answers, the largest class where several
  do (ADR 0098), never the catalog's order; else it is refused, naming what the entry needs and the card.
- **A family's name**, a family's own id no entry has, is answered on every card by the entries listing it: the
  largest class that fits (the smallest on shared memory) and, within it, the **class
  default**, the one stating `default: true`. So a model takes
  any number of files, one entry each, named by format (ADR 0108). A request naming it is served by the loaded
  model when that model is one of its entries, so a file started by its id stays.
- **A variant's name** (`qwen4-35b-a3b-abliterated`), an id no entry has that the files of one variant of a family
  share, is answered as a family's name is, so a client names the variant and each card loads its file.
- **Refused before anything moves.** An entry the card cannot load, with none answering for it, is refused before
  anything is prepared, torn down or fetched: `409 model_above_card_class` (or ADR 0079's code), `422` on
  `/v1/decide`. The lists keep it as unavailable, the reason naming the entry answering here, if any. The loaded
  model's own id is served whatever its class, and a card of no known class refuses nothing.
- **The class is the catalog entry's, whoever names its id**, `switch.known_models` included; a path named for
  the load is the operator's word, guarded by the VRAM plan alone.
- **The artifact's header is the authority on the family** (ADR 0047). The catalog tells it from an entry's id or
  aliases, else the entry states `family`, and must where an alias involves it. The entry answering an alias must
  hold an artifact of the alias's family, checked before anything stops; else the id is refused, naming both.
- **Who may claim an alias.** The catalog is refused for an alias of another family, and for entries of one class
  sharing an alias within a layer unless exactly one is the class default. An operator entry claims no alias a
  built-in one claims. A name no entry has, a family's own id apart, is its entries' on purpose: each states
  `default: true`, so a misspelt served id is still refused, and they are of one family.
- **An alias rewrites the request's `model`** to the serving entry's id, which the answer and a start name.

## Considered Options

- **One served id for a family's artifacts.** The served id is what tells them apart (ADR 0047).
- **A distinct id and nothing else.** Every client configured with the family's id would break on a smaller card.
- **The catalog's order among entries of one class.** A reordering would change what a family's name loads.
- **Refusing after teardown.** A reload per request.
- **An entry's family read off its id's prefix.** A coincidence.
