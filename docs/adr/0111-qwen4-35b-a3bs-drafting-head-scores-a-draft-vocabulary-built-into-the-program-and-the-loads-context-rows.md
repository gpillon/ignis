---
status: proposed
---

# Qwen4-35B-A3B's drafting head scores a draft vocabulary built into the program, and the load's context rows

A draft step of Qwen4-35B-A3B's MTP head or DFlash2 drafter scores the target's head rows of its draft vocabulary
and of the load's context rows, not all 248,320 (#829). The verify round still reads the whole head, so the text is
the text without it, held to ADR 0056 on both drafters.

- **The list is made at the conversion and built into the program.** It is every token id of the MTP head's
  conversion corpus and every added token of the model's tokenizer (`tools/flash-next-mtp/draft_vocab.py`), kept as
  text in `crates/core/data/` and found by the model's id (`crates/core/src/draft_vocab.rs`). No file is
  downloaded or added beside the artifact, and the same build serves every copy of the model. A list that cannot
  be read is refused by name at the start; a model without one (Flash-Next, the 27B) drafts over the whole head.
- **Context rows are the load's.** A ring of rows beside the list (`draft_vocab::kContextRows`) takes each round's
  committed tokens outside the list and a prompt's latest ones (`kPromptRows`), oldest replaced first, on the
  device: a name, an identifier or a word the corpus lacks is drafted from its second use on. The rows are shared
  by the lanes and outlive a request, so a draft can differ between a conversation moved and one never moved, or
  between two runs of one request; the text cannot.
- **A text the list does not hold drafts over the whole head.** Past a share of committed tokens outside the list
  (`kWholeHeadRate`, a running mean over about `kRateTokens`) the head is scored whole, with the bits and the
  drafts of a load without a list, until the share falls back.
- **The rows are read in place and scored exactly.** Each row's logit is the whole head's at that id, bit for bit
  up to eight rows a call, and ties go to the smaller id, so where the rows hold the whole head's best the draft is
  the whole head's.

## Considered Options

- **The list in the artifact**, a part of the `.ignis` file or a companion beside the `.ninfer`: the place a
  model's data belongs, but every existing copy would need a new file before drafting got cheaper. It stays the
  way to carry a list made for another model's conversion.
- **Context rows per conversation, in the pool's state**: a moved conversation would draft exactly as one never
  moved, at the cost of a state section and a head pass per lane over its own rows. A context row only adds a
  candidate, and the text is the verify round's either way.
- **A screen of the whole head through a low-bit copy, rescoring its best rows**: cheaper again, but not exact, and
  a copy of the head besides the list.
- **No whole-head mode**: on German and Japanese text the corpus's list holds about 80% of the tokens, and the
  drafts it loses would cost more than the rows it saves.
