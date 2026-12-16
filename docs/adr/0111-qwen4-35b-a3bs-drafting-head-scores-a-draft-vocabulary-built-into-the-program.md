---
status: accepted
---

# Qwen4-35B-A3B's drafting head scores a draft vocabulary built into the program

A draft step of Qwen4-35B-A3B's MTP head or DFlash2 drafter scores the target's head rows of its draft vocabulary,
not all 248,320 (#829). The verify round still reads the whole head, so the text is the text without it, held to
ADR 0056 on both drafters.

- **The list is made at the conversion and built into the program.** It is every token id of the MTP head's
  conversion corpus, the tokenizer's first ids, which its merges number most frequent first, and every added token
  of the model's tokenizer (`tools/flash-next-mtp/draft_vocab.py`), kept as
  text in `crates/core/data/` and found by the model's id (`crates/core/src/draft_vocab.rs`). No file is
  downloaded or added beside the artifact, and the same build serves every copy of the model. A list that cannot
  be read is refused by name at the start; a model without one (Flash-Next, the 27B) drafts over the whole head,
  and so does a load that turns the list off (`spec.draft_vocab`, on by default, #869), so that its cost on text
  it holds least, such as Japanese, is measured served.
- **A draft reads the list and its own lane alone.** Nothing a draft step scores is shared state another
  conversation writes, so a conversation drafts the same whatever runs beside it and wherever it was moved
  (ADR 0110).
- **A draft is named by the head's own logits.** DFlash2's pass scores the list's rows in place, each logit the
  whole head's bit for bit up to eight rows a call, ties to the smaller id. The MTP head's steps rank the list on a
  four-bit copy of its rows, made at load and counted on the plan's drafter line, and score its best rows, 16 at
  most, on the FP8 ones, which name the draft and carry its chance (#977): the copy alone moves one pick in twelve
  and skews the chance the draft length reads (ADR 0112). The copy has no field: it follows the list.

## Considered Options

- **The list in the artifact**, a part of the `.ignis` file or a companion beside the `.ninfer`: the place a
  model's data belongs, but every existing copy would need a new file before drafting got cheaper. It stays the
  way to carry a list made for another model's conversion.
- **Context rows and a whole-head mode for the load** (a ring of the tokens outside the list that its
  conversations wrote, and the whole head while their share is high): built as a measurement's arm
  (`ignis_model_load_options::draft_vocab_context`), never named by the server. Both are the load's, so a draft
  would depend on the other conversations and a moved conversation would draft otherwise than one never moved.
  Per conversation they would be a state section of the pool, or rows the server stages a round.
- **The conversion corpus's ids alone** (a list of 15% of the head): about a tenth of the tokens the model writes
  fall outside it, and its drafts lost more tokens a round than the head it saves was worth.
- **A screen of the whole head through a low-bit copy, rescoring its best rows**: not exact, and a copy of the whole
  head besides the list. The MTP head's steps do it on the list alone
  ([finding](../findings/2026-12-16-qwen4-35b-a3bs-mtp-head-drafts-from-a-four-bit-copy-of-its-draft-vocabulary.md)).
