# Qwen4-35B-A3B holds an answer to its schema with its drafts kept: on the RTX 5090 a held JSON answer writes at 0.978 of the same prompt answered free with the MTP head and 1.020 with DFlash2, and the requests beside it keep their drafts

- Kind: experiment
- Status: corrected
- Observed: 2026-12-22
- Last verified: 2026-12-22
- Scope: serving / structured output (`response_format`, `text.format`) on Qwen4-35B-A3B, its NVFP4 file on the RTX 5090; kernel / the Flash-Next program's verify round (the host's cut, the kept scores); tests / `qwen4_verify_cut_gpu`, `qwen4_structured_output_gpu`
- Topic: structured-output
- Related: [GitHub #994](https://github.com/gpillon/ignis/issues/994), [GitHub #997](https://github.com/gpillon/ignis/issues/997), [GitHub #1006](https://github.com/gpillon/ignis/issues/1006), [GitHub #1005](https://github.com/gpillon/ignis/issues/1005), [GitHub #581](https://github.com/gpillon/ignis/issues/581), [GitHub #1008](https://github.com/gpillon/ignis/issues/1008), [ADR 0089](../adr/0089-a-grammar-checks-each-sampled-token-and-repairs-a-miss-and-the-model-is-told-the-schema.md), [structured output served on the 27B](2026-11-13-structured-output-served-on-the-27b.md)
- Superseded by: none
- Corrected by: [GitHub #1005](https://github.com/gpillon/ignis/issues/1005)
- Summary: RTX 5090, Qwen4-35B-A3B NVFP4, one request, one prompt free and held: a held JSON answer writes at 0.978 of the free one with the MTP head, 1.020 with DFlash2; beside three requests 0.988 and 1.026, theirs keeping their drafts.

## Question

Until #994 a lane of Qwen4-35B-A3B held to a grammar made every round it
rode a plain step, for itself and for the lanes beside it: the program kept no
verify round's scores, so a miss inside a verified run could not be repaired.
Without drafts this model writes about a quarter of what it writes with them,
so structured output was not served. With the verify round showing the host a
held lane's run, committing the prefix the grammar passes and keeping the
miss's scores, does a held JSON answer keep the model's speed, and do the
requests beside it keep their drafts? The bar, written before the run: a held
JSON answer at 0.90 or more of the same request free with the MTP head, and a
request beside a held one keeps its drafts, both read by `make
bench-structured`. Below it structured output stays refused.

## Evidence

> **Corrected 2026-12-22 (#1005).** The first read below did not measure the
> hold. Its free and its held request rendered two prompts: the server adds
> the schema's description after the conversation to every held
> `json_schema` request (ADR 0089, `ignis_describe_schema`, on by default),
> and the bench sent the free one without it. The model wrote two answers,
> 348 tokens a request free against 181 held, so the 0.935 the bar was read
> at is the ratio of two texts' rates, not what holding one answer costs.
> The review of spec #997 found it (its finding F1): the bench said the two
> answers were one text and did not render one. The bench now sends the held
> request with `ignis_describe_schema: false`, the schema already in its
> prompt, so the two render one prompt (`server_cpu`'s
> `the_benchs_free_and_held_json_answers_render_the_same_prompt`); it gives
> each answer's tokens, and reads the server's counters and the neighbours'
> tokens over the measured requests alone, not the whole cell. The corrected
> read, below the first, replaces its figures.

### The first read: two prompts

The scenario of #1005, `ignis-bench structured`, against this tree's release
server on 2026-12-22 (branch `997-994` after merging `997-integration`),
RTX 5090, Windows, the NVFP4 file `qwen4_35b_a3b_nvfp4.ignis` (content hash
`a090c0140040e45d`), one server start for each drafter:

```sh
make build CUDA=1
make start MODEL=qwen4-35b-a3b ARTIFACT=<qwen4_35b_a3b_nvfp4.ignis> SPEC=mtp          # then SPEC=dflash2 DRAFT_TOKENS=7
make bench-structured STRUCTURED_LABEL=nvfp4-mtp STRUCTURED_ARGS='--out .scratch/994/structured-nvfp4-mtp.json'
make stop
```

Each cell is three requests of up to 512 tokens, greedy, thinking off: the
same prompt (the schema in its text) free, and held under
`response_format` `json_schema`, `strict: true`, alone at one lane and beside
three free chat streams. The card was shared with other work between the runs,
so only the ratios within a run count. The raw tables and records are in
`.scratch/994/`.

| Drafter | Placement | Free tok/s | Held tok/s | Held over free | Misses a 100 tokens | Drafts kept, free cell | Drafts kept, held cell | Neighbours' tok/s beside free / held |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| MTP head | alone | 541.5 | 506.3 | **0.935** | 1.10 | 83.5% | 83.2% | |
| MTP head | beside three | 263.2 | 268.5 | **1.020** | 1.10 | 71.8% | 69.9% | 259.5 / 263.2 |
| DFlash2, 7 drafts | alone | 784.2 | 575.8 | 0.734 | 1.10 | 64.4% | 47.3% | |
| DFlash2, 7 drafts | beside three | 256.4 | 251.8 | 0.982 | 1.10 | 64.8% | 63.6% | 254.7 / 255.2 |

The tool call's row is not served: a strict tool on this model is still
refused (`model_unsupported`, #1008).

The counters over the alone cells (`ignis_speculative_*`): with the MTP head
the free answers ran 456 verify rounds for 1,044 tokens and the held ones 261
for 543, 1.30 and 1.08 drafts committed a round; with DFlash2 234 rounds for
1,044 tokens and 171 for 543, 3.47 and 2.18 committed a round. Six misses in
the 543 held tokens, all repaired.

### The corrected read: one prompt

The same scenario on the corrected bench, 2026-12-22, spec #997's
integration tree at `6251472a7`, RTX 5090, Windows, the same NVFP4 file, one
server start for each drafter, each started with an empty config file (no
operator's file read), the three loads of the run (the 27B's with them) in
one hold of the card:

```sh
make build CUDA=1
make start MODEL=qwen4-35b-a3b ARTIFACT=<qwen4_35b_a3b_nvfp4.ignis> SPEC=mtp ARGS='--config <an empty file>'   # then SPEC=dflash2 DRAFT_TOKENS=7
make bench-structured STRUCTURED_LABEL=nvfp4-mtp STRUCTURED_ARGS='--out <structured-nvfp4-mtp.json>'
make stop
```

Three requests a cell of up to 512 tokens, greedy, thinking off, free and
held over one prompt. `Drafted a token` is the tokens the server drafted over
every token written in the measured requests' window, theirs and the
neighbours'; beside three, the held cell's over the free cell's is what the
requests beside a held one keep of their drafts (the bench flags a run under
0.5). The raw tables and records are in the main checkout's
`.scratch/997/wt-1006/final/cells/`.

| Drafter | Placement | Tokens an answer, free / held | Free tok/s | Held tok/s | Held over free | Misses a 100 tokens | Drafted a token, free / held cell | Accepted, free / held cell | Neighbours' tok/s beside free / held |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MTP head | alone | 467.0 / 453.0 | 570.0 | 557.2 | **0.978** | 0.88 | 0.687 / 0.678 | 85.7% / 85.0% | |
| MTP head | beside three | 400.0 / 448.7 | 269.2 | 265.9 | **0.988** | 0.89 | 0.562 / 0.619 | 75.1% / 72.5% | 230.8 / 226.9 |
| DFlash2, 7 drafts | alone | 467.0 / 453.0 | 766.5 | 781.6 | 1.020 | 0.88 | 1.203 / 1.254 | 64.6% / 62.5% | |
| DFlash2, 7 drafts | beside three | 467.0 / 453.0 | 254.4 | 260.9 | 1.026 | 0.88 | 0.616 / 0.640 | 66.1% / 67.0% | 219.9 / 217.3 |

Drafts kept beside the held request: 1.10 of beside the free one with the
MTP head, 1.04 with DFlash2. No free answer parses as a bare JSON object (0
of 3 in every free cell), every held one does; at one lane the free answer
is 467.0 tokens and the held one 453.0.

The counters over the alone cells: with the MTP head the free answers ran 579
verify rounds for 1,401 tokens and the held ones 576 for 1,359, 1.42 and 1.36
drafts accepted a round; with DFlash2 315 and 294 rounds for the same
tokens, 3.46 and 3.62 accepted a round. Twelve misses in the 1,359 held
tokens under each drafter, all repaired. The tool call's cells of the same
runs are in [its finding](2026-12-22-qwen4-35b-a3b-holds-a-tools-call-between-its-two-call-tokens.md).

### Correctness and a request with no grammar

The correctness legs, on the merged tree, each once:

- `qwen4_verify_cut_gpu` (the leaf seam, trellis file, two lanes a round): on
  an MTP load with the held lane in lane 0, whose cut column the head's commit
  writes again and the leaf keeps elsewhere, 10 runs cut inside in 16 rounds
  and repaired; in lane 1, 3; on a DFlash2 load, 6. Every repair is the draw
  a twin makes under the same set in one-token rounds over the same text, and
  the neighbour's commits and drafts are the ones it makes beside a free lane,
  round for round on the MTP load.
- `qwen4_structured_output_gpu` (the routes, a load as `main` makes one, each
  drafter, both files): `json_object` and a strict `json_schema` on chat
  completions and on the Responses API parse and fit; the four held answers
  ran 198 verify rounds with the MTP head and 162 with DFlash2 on the trellis
  file, 156 and 114 on the NVFP4 one.
- `qwen4_fixed_slots_gpu`, the program's digest of every chunk's and round's
  logits, the MTP head's verify rounds among them: green.

A request with no grammar does the device work it did before: a round
with no held lane hands the leaf no host cut, copies no row and replays its
graphs, and its stamps are the host's (`kernel/src/flash_next/kept_scores.h`).
The digest above holds its bits. Its speed, this build against the base the
spec's branches started from (main `76305c733` and the scenario of #1005),
two starts each, the MTP head, NVFP4 file:

```sh
ignis-bench qwen4-compare --baseline <base ignis-server> --candidate <this ignis-server> \
  --artifact <qwen4_35b_a3b_nvfp4.ignis> --agent-trace <reuse-191-trace.jsonl> --drafting mtp --starts 2 \
  --exact-only --no-kernels --longest-tokens 0 --read-tokens 0 --samples 2 --agent-requests 2
```

The run is void as a measurement: other work compiled on the host beside
both builds. Every writing figure reads the candidate 0.1 to 2.2% under the
base (code -1.4%, JSON -2.2%, conversation -1.0%, prose -1.5%, four at once
-0.1%, agent requests -0.2%), the JSON one past its starts' spread of 1.6%;
the time a written token takes on the GPU is 1.97 ms in both builds and the
host's work between rounds 0.02 ms in both, the difference sitting in the
time the host takes to wake after the GPU (0.04 against 0.06 ms) while
compiles ran. Every answer sent alone at temperature 0 is the base's, 28 of
28, and the drafts each position committed are the base's on every single
request.

## Finding

Observed: with the MTP head a held JSON answer writes at 0.935 of the same
request free at one lane and 1.020 beside three other requests, and the
requests beside it keep their drafts (69.9% of drafts kept against 71.8%
beside a free one, their own rate 263.2 against 259.5 tok/s). The bar holds,
and structured output is served on Qwen4-35B-A3B. With DFlash2 the held
answer writes at 0.734 alone and 0.982 beside three.

> **Corrected 2026-12-22 (#1005).** Those figures compared two prompts. Over
> one prompt, a held JSON answer writes at 0.978 of the same answer free with
> the MTP head at one lane and 0.988 beside three other requests, and at
> 1.020 and 1.026 with DFlash2. Against the same bar, 0.90 with the MTP head,
> it holds at 0.978, and structured output stays served on Qwen4-35B-A3B. The
> requests beside a held answer draft 1.10 (MTP head) and 1.04 (DFlash2) of
> what they draft beside a free one, their own rate 226.9 against 230.8 tok/s
> and 217.3 against 219.9: they keep their drafts.

Inferred: the free and the held answer are not the same text. The free one is
about twice as long (348 tokens against 181 a request), and the held request's
prompt carries the schema's description after the conversation as every held
`json_schema` request does; its keys follow the schema's order. DFlash2's
drafts commit fewer tokens a round on the held answer (2.18 against 3.47)
while its misses cut at most six of its 171 rounds, so the drafter's lower
figure is the text it drafts, not the cut: a run that passes the grammar is
committed as it would be free.

> **Corrected 2026-12-22 (#1005).** The two texts were the two prompts'. Over
> one prompt the answers are 467 tokens free and 453 held at one lane, and
> DFlash2 accepts 3.62 drafts a round on the held one against 3.46 free, its
> held answer at 1.020 of the free one: the cut costs DFlash2 nothing
> measurable, and the MTP head about 2% at one lane.

## Implications

- `ModelFamily::serves_structured_output` names Qwen4-35B-A3B; a held answer
  keeps the model's drafters, and the requests beside it lose nothing.
- Held tools are a separate opening (#1008), served once a grammar holds this
  model's call form
  ([its finding](2026-12-22-qwen4-35b-a3b-holds-a-tools-call-between-its-two-call-tokens.md)).
- Flash-Next runs the same program, so the engine path is shared; whether a
  held answer holds on a Flash-Next load is the short check still owed, and it
  stays refused until that check is read (#581).

## Limits and unknowns

- One file benched, the NVFP4 one the RTX 5090 serves; the trellis file is
  held to correctness by the GPU tests, not timed.
- The speed of a request with no grammar against the base was read in a void
  run, compiles beside it: the same device and host work a token, and
  figures 0.1 to 2.2% under the base that a quiet card has not confirmed or
  refuted.
- Three requests a cell, greedy, one prompt: a figure of this scenario, not of
  every schema.
- The corrected read is one run. Over one prompt the grammar still makes the
  held answer another text than the free one, which parses as no bare JSON
  object (467 tokens against 453 at one lane, 400 against 448.7 beside three
  with the MTP head).
- The short check on a Flash-Next load was not run: it needs about 46 GB of
  free host RAM, which the shared box did not have.

## Follow-ups

- [GitHub #1008](https://github.com/gpillon/ignis/issues/1008): held tools on
  Qwen4-35B-A3B.
- [GitHub #581](https://github.com/gpillon/ignis/issues/581): structured output
  on Flash-Next.
