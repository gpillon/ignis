# Flash-Next holds an answer to its schema with its MTP head: on the RTX 5090 a held JSON answer writes at 1.096 of the same prompt answered free, 1.031 beside three requests, which keep their drafts

- Kind: experiment
- Status: current
- Observed: 2026-12-23
- Last verified: 2026-12-23
- Scope: serving / structured output (`response_format`, `text.format`) on Flash-Next, its trellis file on the RTX 5090
  with its MTP head; kernel / the Flash-Next program's verify round under the n-gram gate (the deferred cut); tests /
  `qwen4_structured_output_gpu`'s Flash-Next arm
- Topic: structured-output
- Related: [GitHub #994](https://github.com/gpillon/ignis/issues/994), [GitHub #581](https://github.com/gpillon/ignis/issues/581), [GitHub #997](https://github.com/gpillon/ignis/issues/997), [Qwen4-35B-A3B holds an answer to its schema](2026-12-22-qwen4-35b-a3b-holds-an-answer-to-its-schema-with-its-drafts-kept.md), [ADR 0089](../adr/0089-a-grammar-checks-each-sampled-token-and-repairs-a-miss-and-the-model-is-told-the-schema.md)
- Superseded by: none
- Summary: RTX 5090, Flash-Next with its MTP head, one prompt free and held: a held JSON answer writes at 1.096 of the free one alone and 1.031 beside three requests, which keep their drafts; structured output is served there.

## Question

Flash-Next runs the program Qwen4-35B-A3B serves structured output from
(#994): the verify round shows the host a held lane's run, commits the prefix
the grammar passes and keeps the miss's scores for its repair. Does it hold
on a Flash-Next load with no work of its own, the switch that names the model
aside? The bar, the ticket's, written before the run: with the MTP head, a
held JSON answer at 0.90 or more of the speed of the same answer free, the
requests beside a held one keep their drafts, and the held answers parse and
fit their schema; a request with no grammar keeps its bits. Below it, or if
opening it needs engine work, Flash-Next stays refused (#581).

## Evidence

The code first. The switch is `ModelFamily::serves_structured_output`; what
reads it gives Flash-Next a grammar vocabulary over its own logits row
(`load.rs`'s `logits_width` already reads a Flash-Next program file's
vocabulary, `FlashNextGeometry::vocab`). The leaf's verify round
(`flash_next_leaf.rs`) takes the host's cut on both of its n-gram paths, the
table whole in RAM and the rows partly on disk (`step::decode_flash_next_verify_cut`
and `..._deferred_cut`); the repair (`FlashNextLeaf::repair`,
`step::repair_program`) and the kernel's cut and kept-scores copy
(`kernel/src/flash_next/speculative.cu`) branch on the program, never on the
model. Nothing on the path names Qwen4-35B-A3B. On the RTX 5090 at the
server's default of 1 GiB of hot n-gram rows Flash-Next's table is not whole
(`ignis.ngram.hot_rows`, `whole_table: false`), so its rounds run the
deferred cut, which Qwen4-35B-A3B's runs need not have.

The scenario of #1005, `ignis-bench structured`, against this branch's
release server with the switch, 2026-12-23, RTX 5090, Windows, the trellis
file `qwen3_8_flash_next_trellis_a25-v2.ninfer`, one server start, an empty
config file (no operator's file read), 44 GB of host RAM free before it:

```sh
make build CUDA=1
make start MODEL=flash-next SPEC=mtp LANES=4 ARGS='--config <a file holding {}>'
make bench-structured STRUCTURED_LABEL=fn-mtp STRUCTURED_ARGS='--out <structured.json>'
make stop
```

Four lanes, one past the model's default three, so the measured request runs
beside its three neighbours instead of waiting for one. The MTP head drafts
with Flash-Next's settings (`draft_length_rows` 8, the decode route's row
budget). Three requests a cell of up to 512 tokens, greedy, thinking off,
free and held over one prompt; columns as in
[Qwen4-35B-A3B's finding](2026-12-22-qwen4-35b-a3b-holds-an-answer-to-its-schema-with-its-drafts-kept.md).
The raw tables and logs are in the main checkout's
`.scratch/997/wt-1005/994-flash-next/`.

| Placement | Tokens an answer, free / held | Parsed, free / held | Free tok/s | Held tok/s | Held over free | Misses a 100 tokens | Drafted a token, free / held cell | Accepted, free / held cell | Neighbours' tok/s beside free / held |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| alone | 153.0 / 221.0 | 3 / 3 | 138.9 | 152.2 | **1.096** | 0.45 | 0.693 / 0.688 | 94.3% / 94.7% | |
| beside three | 152.0 / 220.0 | 3 / 3 | 39.6 | 40.9 | **1.031** | 0.45 | 0.380 / 0.479 | 84.6% / 82.3% | 36.3 / 37.4 |

Drafts kept beside the held request: 1.26 of beside the free one. The
counters over the alone cells: the free answers ran 162 verify rounds for 459
tokens, the held ones 231 for 663, 1.85 and 1.87 drafts accepted a round;
three misses in the held tokens, three repairs. The scenario's tool-call rows
are no hold here: Flash-Next serves `strict` inert, so its held cell is the
free call sent again.

The routes, once, on a load as `main` makes one with the MTP head
(`qwen4_structured_output_gpu`'s Flash-Next arm, a 16,384-token context, no
KV-RAM or KV-disk tier):

```sh
make gpu-profile GPU_PROFILE_ARGS='-Test flash_next_serves_answers_held_to_a_format_with_its_mtp_head_and_keeps_its_drafts'
```

Green in 47 s on a load that found 44 GB of host RAM free: `json_object` and
a strict `json_schema` on chat completions and on the Responses API, and three
of the grammar corpus's schemas on chat completions, every answer parsing as
an object and the schema ones valid under their schema
(`ignis_grammar::validate`); the seven held answers ran 183 verify rounds,
drafted 352 tokens and accepted 287. The two surfaces gave the same answer to
the same question, token for token (63 tokens under the schema, 68 under
`json_object`).

A request with no grammar: a round with no held lane hands the leaf no host
cut, copies no row and stamps as before
(`kernel/src/flash_next/kept_scores.h`), and the switch changes nothing on
that path; the Flash-Next tests of spec #997's build tier hold its bits. None
was run again for this check.

## Finding

Observed: with its MTP head a held JSON answer on Flash-Next writes at 1.096
of the same prompt answered free at one lane and 1.031 beside three other
requests, its held answers parse, fit their schema and ran verify rounds, and
the requests beside it draft 1.26 of what they draft beside a free one, their
own rate 37.4 against 36.3 tok/s. The bar holds, and structured output is
served on Flash-Next with no engine work of its own: the switch, its tests
and its documentation.

Inferred: the ratios over 1 are the two texts', not a gain from the hold. The
held answer is another text than the free one (221 tokens against 153, both
parsing as a JSON object; the bench keeps no text, so how they differ is not
read), and the head accepts as many drafts a round on either. Three misses in
663 held tokens cost three rounds' tails at most.

## Implications

- `ModelFamily::serves_structured_output` names Flash-Next; every text model
  serves structured output, and `model_unsupported` on `response_format` or
  `text.format` is no text model's answer any more.
- Flash-Next's strict tools stay inert (`serves_held_tools`, the 27B and
  Qwen4-35B-A3B): a held tool's call is not part of this check, and is the
  part of #581 still open.
- The tool calls' metric `ignis_tool_strict_outside_subset_total` now counts
  on Flash-Next too, which has the grammar's vocabulary to read a strict
  tool's schema by.

## Limits and unknowns

- One run, one start, three requests a cell, greedy, one prompt; the trellis
  file is the only one Flash-Next has.
- Flash-Next has no DFlash2 drafter. Without a drafter, the RTX 5090's
  default for this model, a held lane runs the plain rounds the program has
  kept scores for since #1006: one more start (2026-12-23, `SPEC=off`, four
  lanes, an empty config file, the same scenario) read the held JSON answer
  at 1.124 of the free one alone (139.1 against 123.7 tok/s) and 1.014
  beside three other requests (42.0 against 41.4), every held answer parsed
  (3 of 3 in both cells), 0.46 misses a hundred tokens, each repaired. The
  bench reads "a JSON object", not the fit to the schema, on that load.
- The Flash-Next arm of the GPU test asks one load, the head's: it holds the
  answers to parse and fit and to run verify rounds, not to equal the answers
  of a load without a drafter, which a second load of about 34 GB of host RAM
  would read.
- A card holding the n-gram table whole in RAM runs the whole-table cut,
  which Qwen4-35B-A3B's tests hold; Flash-Next was not read there.

## Follow-ups

- [GitHub #581](https://github.com/gpillon/ignis/issues/581): held tools on
  Flash-Next (its `strict`), the part of it this check leaves.
