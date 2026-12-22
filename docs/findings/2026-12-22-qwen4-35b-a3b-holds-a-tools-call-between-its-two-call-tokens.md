# Qwen4-35B-A3B holds a tool's call to its schema between its two call tokens: on the RTX 5090 every call of the 27B's agent corpus parses and fits on both files with each drafter, and a held call writes at 1.00 of a free one's speed beside other requests with the MTP head

- Kind: experiment
- Status: corrected
- Observed: 2026-12-22
- Last verified: 2026-12-22
- Scope: serving / held tools (`strict: true`, the Responses API's default, `--model-tool-arguments held`) on
  Qwen4-35B-A3B, both files on the RTX 5090; grammar / the tool calls' grammar between two call tokens;
  tests / `qwen4_held_tools_gpu`, `qwen4_held_tools_http`
- Topic: structured-output
- Related: [GitHub #1008](https://github.com/gpillon/ignis/issues/1008), [GitHub #997](https://github.com/gpillon/ignis/issues/997), [GitHub #994](https://github.com/gpillon/ignis/issues/994), [GitHub #1005](https://github.com/gpillon/ignis/issues/1005), [GitHub #581](https://github.com/gpillon/ignis/issues/581), [ADR 0094](../adr/0094-a-held-tools-call-is-checked-as-the-model-writes-it-in-its-own-order-and-a-value-ends-only-where-the-call-continues.md), [the answer held on this model](2026-12-22-qwen4-35b-a3b-holds-an-answer-to-its-schema-with-its-drafts-kept.md), [held tools on the 27B](2026-11-15-held-tools-served-on-the-27b.md)
- Superseded by: none
- Corrected by: [GitHub #1005](https://github.com/gpillon/ignis/issues/1005)
- Summary: RTX 5090, Qwen4-35B-A3B: the 27B's agent corpus held between the model's call tokens, both files, MTP and DFlash2: 77 calls a load, all valid, every miss repaired; a held call at 1.004 and 0.994 of a free one beside three requests, MTP.

## Question

Qwen4-35B-A3B writes a call as the text between two tokens of its own, and
its parser finds the call by them, not by the text: `<tool_call>` written as
text opens nothing, and a value runs to its first `</parameter>` line. The
27B's tool calls' grammar reads the tags as text and ends a value where the
call goes on (ADR 0094), so until #1008 this model refused every tool held to
its schema. With a grammar that opens and ends a call on the two tokens alone
and holds the text between them to the template's form, does every held call
the model writes on the routes parse and fit its schema, with either drafter,
on both files, and what does holding a call cost against the same call free?

## Evidence

The correctness leg, `qwen4_held_tools_gpu`, on branch `997-1008` (commit
`cb67c8585`), RTX 5090, Windows, each file loaded as `main` loads it under
`--profile rtx5090`, once with the MTP head and once with DFlash2 at 7 drafts,
greedy, thinking off:

```sh
make gpu-profile GPU_PROFILE_ARGS='-Test qwen4_holds_a_strict_tools_call_to_its_schema_with_each_drafter_and_keeps_its_drafts'
IGNIS_TEST_QWEN4_EXPERTS=nvfp4 make gpu-profile GPU_PROFILE_ARGS='-Test qwen4_holds_a_strict_tools_call_to_its_schema_with_each_drafter_and_keeps_its_drafts'
```

Each load serves the 27B's corpus of agent requests (`support/held_tools_corpus.rs`)
with thinking left out: 26 on chat completions (strict tools, `tool_choice`
`"required"` and named, `response_format` beside the tools, and the cases
built against the model's prior: values outside an enum, a bound or a
pattern, a word for a number, a day that is no date, required parameters the
prompt gives nothing for, parameters the tool does not declare), 18 on the
Responses API over HTTP and the same 18 over the WebSocket mode (strict tools,
and the Responses default: a tool sent without `strict`, normalized), then
the 13 cases built to miss again on chat completions with every tool sent
`strict: false` and the operator's switch patched to `held`.

| File / drafter | Held requests | Calls delivered | Misses, all repaired | Verify rounds | Drafted | Accepted | Wall time of the load's requests |
|---|---:|---:|---:|---:|---:|---:|---:|
| trellis / MTP head | 75 | 77 | 12 + 2 | 2,874 | 4,414 | 3,684 | 29 s |
| trellis / DFlash2 | 75 | 77 | 12 + 2 | 2,763 | 15,687 | 3,795 | 34 s |
| NVFP4 / MTP head | 75 | 77 | 8 + 3 | 3,121 | 4,867 | 4,075 | 30 s |
| NVFP4 / DFlash2 | 75 | 77 | 8 + 3 | 2,874 | 16,213 | 4,322 | 37 s |

(The rounds and drafts are the 62 requests of the default's pass; the misses
are that pass's, then the switch's.) Every call names a declared tool (the
named one under a named `tool_choice`), every held call's arguments are valid
under their tool's `parameters` as sent (#608's validator), no call block is
dropped unparsed (`ignis_tool_calls_total{outcome="dropped"}` 0), every
request is counted held once, and `response_format` beside the tools gave an
answer valid under its schema where the model did not call. The room the
prompt calls `B12`, against `^R[0-9]{3}$`, comes back `R123` on every wire,
its misses repaired. One turn the corpus does not force answers without a
call on the NVFP4 file, on both wires: the Responses default's "open typed
edit", where the model writes that it cannot read the file; the 27B's corpus
expects a call there, which the leg prints and does not fail (a forced turn
without a call fails it). The leg's wall time: 93 s on the trellis file, 102 s
on the NVFP4 one.

The speed, the scenario of #1005, `ignis-bench structured`, against this
tree's release server, RTX 5090, the NVFP4 file `qwen4_35b_a3b_nvfp4.ignis`
(content hash `a090c0140040e45d`), the MTP head, one server start:

```sh
make build CUDA=1
make start MODEL=qwen4-35b-a3b ARTIFACT=<qwen4_35b_a3b_nvfp4.ignis> SPEC=mtp
make bench-structured STRUCTURED_LABEL=nvfp4-mtp STRUCTURED_ARGS='--out .scratch/1008/nvfp4-mtp.json'
make stop
```

Three requests a cell, greedy, thinking off; a tool call's rate runs over the
whole request, prefill included, as the call arrives whole. The card is
shared, so only the ratios within the run count. The raw table and record
are in `.scratch/1008/`.

| Kind | Placement | Free tok/s | Held tok/s | Held over free | Misses a 100 tokens | Drafts kept, free cell | Drafts kept, held cell | Neighbours' tok/s beside free / held |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| tool call | alone | 289.7 | 322.7 | 1.114 | 0.00 | 79.5% | 79.1% | |
| tool call | beside three | 188.9 | 189.7 | **1.004** | 0.00 | 67.8% | 67.9% | 262.2 / 264.3 |
| JSON answer | alone | 543.8 | 511.8 | 0.941 | 1.10 | 83.5% | 83.2% | |
| JSON answer | beside three | 262.2 | 268.5 | 1.024 | 1.10 | 71.0% | 69.9% | 259.9 / 264.8 |

The held and the free call are the same 60 tokens a request, written in 69
verify rounds each when alone (102 and 105 drafts accepted) and in 1,470
against 1,472 rounds beside three.

> **Corrected 2026-12-22 (#1005).** The JSON answer's two rows compared two
> prompts, as #994's first read did: the held request carried the server's
> schema block, the free one did not
> ([the correction](2026-12-22-qwen4-35b-a3b-holds-an-answer-to-its-schema-with-its-drafts-kept.md)).
> The tool call's free and held requests were one prompt already, and its
> held over free stands. The drafts columns above are the share the server
> accepted over the whole cell, the neighbours' entry gap and tail in it, and
> the neighbours' rate is pooled over the same span; the corrected bench reads
> both over the measured requests alone, and its run follows.

The corrected bench's run, 2026-12-22, spec #997's integration tree at
`6251472a7`, the same NVFP4 file, one server start for each drafter (DFlash2
at 7 drafts), each started with an empty config file, the loads in one hold
of the card; three requests a cell, the same 60 tokens a request held and
free in every cell, no miss. `Drafted a token` is the tokens the server
drafted over every token written in the measured requests' window; beside
three, the held cell's over the free cell's is what the requests beside a
held call keep of their drafts. The raw tables and records are in the main
checkout's `.scratch/997/wt-1006/final/cells/`.

| Drafter | Placement | Free tok/s | Held tok/s | Held over free | Drafted a token, free / held cell | Accepted, free / held cell | Neighbours' tok/s beside free / held |
|---|---|---:|---:|---:|---:|---:|---:|
| MTP head | alone | 291.7 | 330.4 | 1.133 | 0.733 / 0.717 | 79.5% / 79.1% | |
| MTP head | beside three | 200.6 | 199.4 | **0.994** | 0.774 / 0.809 | 77.2% / 72.5% | 181.8 / 175.6 |
| DFlash2, 7 drafts | alone | 237.8 | 268.8 | 1.130 | 2.517 / 2.517 | 21.9% / 21.9% | |
| DFlash2, 7 drafts | beside three | 167.3 | 174.5 | 1.043 | 0.749 / 0.760 | 60.9% / 62.1% | 178.1 / 179.5 |

Drafts kept beside a held call: 1.04 of beside a free one with the MTP head,
1.02 with DFlash2. Alone, the held and the free call ran 69 verify rounds
each with the MTP head (102 and 105 drafts accepted), 72 and 75 with DFlash2
(99 each). The JSON answer of the same runs, over one prompt, writes at 0.978
of the free one alone and 0.988 beside three with the MTP head.

The suite over the mock engine with this model's identity and call form
(`qwen4_held_tools_http::`, the 27B's 34 held tools tests) and the grammar's
own tests between two tokens hold the rest: misses repaired into the form,
the switch, the refusals, the echo, the cut call.

## Finding

Observed: on both files and with either drafter every call Qwen4-35B-A3B made
to a held tool, 77 a load, parsed and fit its schema on chat completions and
on the Responses API, over HTTP and the WebSocket mode, and under the
operator's switch; each of its 11 to 14 misses a load was repaired; the held
requests kept their drafts (the MTP head accepted 83% of its drafts on the
trellis file and 84% on the NVFP4 one). A held call writes at 1.004 of the
same call free beside three other requests, which keep their drafts and their
rate, and at 1.114 alone. The held JSON answer's figures repeat #994's (0.941
and 1.024 against 0.935 and 1.020).

> **Corrected 2026-12-22 (#1005).** On the corrected bench a held call writes
> at 0.994 of the same call free beside three other requests and 1.133 alone
> with the MTP head, and at 1.043 and 1.130 with DFlash2; the requests beside
> it draft 1.04 and 1.02 of what they draft beside a free one. The JSON
> answer's 0.941 and 1.024 were two prompts' figures, as #994's were: over one
> prompt it reads 0.978 and 0.988.

Inferred: the call is the same text held and free, so the grammar costs it
nothing measurable; the alone ratio above 1 is the request-level timing,
prefill in it, which the 27B's recorded run reads the same way (1.13 alone,
1.01 beside, with the MTP head), not a faster hold.

## Implications

- `ModelFamily::serves_held_tools` names Qwen4-35B-A3B: strict tools, the
  Responses API's default and the switch at `held` are served on it with the
  27B's API, its refusals and its metrics.
- The grammar is the 27B's with the call's form a property of the tokenizer's
  cache (`GrammarCache::with_call_tokens`), set where the chat format names
  call tokens: a model that writes its calls between tokens is held in that
  form, and its parser reads a held call by the same rule.
- Flash-Next still holds no call (#581).

## Limits and unknowns

- One prompt set (the 27B's corpus, thinking off), greedy; thinking on is held
  over the mock engine only.
- The speed is one run on a shared card, three requests a cell, one file and
  one drafter (the NVFP4 file, the MTP head); DFlash2's cost on a held call
  was not timed. *Corrected 2026-12-22 (#1005): the corrected bench's run
  times it, 1.043 beside three and 1.130 alone; two runs in all, one file.*
- The corpus's cases are the 27B's; a case built against this model's own
  habits may miss more.

## Follow-ups

- [GitHub #581](https://github.com/gpillon/ignis/issues/581): structured output
  and held tools on Flash-Next.
