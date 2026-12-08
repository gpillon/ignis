# Qwen4-35B-A3B's NVFP4 file served on the RTX 5090 against the trellis file: a prompt's first token 15-18% sooner, writing within -3 to +4%, the written tokens 16% nearer BF16 and the prompt's 13% further, half the room

- Kind: experiment
- Status: current
- Observed: 2026-12-08
- Last verified: 2026-12-08
- Scope: Qwen4-35B-A3B served on the RTX 5090 (PCIe Gen 3 host), 842-integration at `851354c5` (its executables
  built at `759e1f76`: the commit between them changes one GPU test), on the NVFP4 file with its DFlash2 part (the
  file published at the catalog's revision), against 0.11.3 on the trellis file (`d3144f02`) and against the same build
  on the trellis file; its KLD against BF16 under hq-e8-2b
- Topic: flash-next
- Related: https://github.com/gpillon/ignis/issues/850, https://github.com/gpillon/ignis/issues/842,
  https://github.com/gpillon/ignis/issues/848, https://github.com/gpillon/ignis/issues/849,
  https://github.com/gpillon/ignis/issues/891,
  [the reference kernels' KLD](2026-12-08-qwen4-35b-a3bs-nvfp4-experts-against-bf16-on-the-reference-kernels.md),
  [the trellis file's prompt route](2026-12-08-qwen4-35b-a3bs-prompt-rows-read-as-decode-rows-on-hq-e8-2b.md),
  [0.11.3's release check](2026-12-07-qwen4-35b-a3bs-0-11-3-release-check-on-the-rtx-5090.md)
- Superseded by: none
- Summary: RTX 5090, Qwen4-35B-A3B, NVFP4 file against trellis: first token -15 to -18% (65K 4.60 -> 3.78 s), writing -3 to +4%, KLD writing 0.053 (0.84x), prompt 0.072 (1.13x), KV at the default context 2.55M -> 1.04M tokens

## Question

#850's: on a Blackwell card of 32 GB, which file should the family name `qwen4-35b-a3b` answer with? Its acceptance
asks for the first token at 8,192 and 65,536 tokens, writing at one and four requests with drafting off, the MTP head
and DFlash2, the room for conversations each file leaves, and the KLD on both routes, on the fast kernels (#848's W4A4
prompt chunks, #849's A16 written rows).

## Evidence

**Served** (`ignis-bench qwen4-compare --exact-only`, two starts a build, mirrored, the whole card, under the GPU lock,
18:25-18:59Z): (a) the tip on the NVFP4 file against 0.11.3 on the trellis file, in the three drafting arms; (b) the
tip on the NVFP4 file against the tip on the trellis file, drafting off. "Sooner", "faster" and "slower" are outside
the spread of a build's starts; "within" gives that spread.

| NVFP4 file against | 0.11.3, no drafting | 0.11.3, MTP head | 0.11.3, DFlash2 | same build, no drafting |
|---|--:|--:|--:|--:|
| writing, 1 request: code / JSON / conversation / prose | +1.4 / +1.1 / +1.3 / +1.6% | +2.8 / +0.5 / +4.4 / -0.6% | -0.8 / -0.1 / +2.0 / -1.3% | +3.7 / +1.9 / +1.4 / +1.2% |
| writing, 4 requests at once, temperature 0 / 1 | -2.7 / -3.0% | -0.4 / -3.9% | -1.3 / +1.9% | -2.1 / -2.0% |
| first token, 8,192 tokens, 1 request / 4 at once | -15.6 / -16.5% | -16.8 / -16.3% | -13.5 / -13.6% | -16.9 / -17.0% |
| first token, 65,536 tokens | 4.60 -> 3.76 s | 4.64 -> 3.81 s | 4.80 -> 4.10 s | 4.60 -> 3.78 s |
| agent requests: first token / sent again, prompts reused | -16.8 / -16.1% | -16.9% / within 13.3% | -14.6 / -12.6% | -17.3 / -14.8% |
| agent requests: writing, temperature 0 | within 1.8% | -1.8% | within 0.9% | within 2.4% |
| a short request while 65,536 tokens are read: first token / longest wait between its tokens | +38.2 / -10.5% | +23.4% / within 1.8% | -15.7 / -13.8% | +44.5 / -12.8% |
| KV pool the load planned, tokens | 3,357,632 -> 1,650,368 | 2,936,320 -> 1,387,008 | 3,230,336 -> 1,525,760 | 3,381,120 -> 1,665,216 |

The expert cache holds every expert in both files: 12.13 GB trellis, 18.12 GB NVFP4. At the default context, each file
loaded alone as served (its MTP head on), the trellis file plans 2,551,616 tokens of KV at 1,048,576 tokens of
context; the NVFP4 file lowers the context one step, to 983,040, so every expert fits beside one full sequence, and
plans 1,038,080. A written token costs the GPU 2.15 ms on 0.11.3's trellis file and 2.11 ms on the NVFP4 file; an
8,192-token prompt 543.6 and 448.0 ms. Drafting is alike on both files: the MTP head commits its first draft in
0.97-0.98 of code rounds and 0.76-0.79 of conversation rounds, and a verify round costs +1.614 and +1.601 ms over a
plain one.

**Answers**, each request alone at temperature 0: the NVFP4 file's differ from the trellis file's on every request
(another file); on each file, the MTP head and DFlash2 commit no drafting's text, 50 of 50.

**KLD against BF16** (`qwen4_kld`, 197,440 positions, hq-e8-2b, `--expert-cache-gib 17`), the trellis figures
from the findings linked above (same tool, same text):

| route | trellis | NVFP4 | NVFP4 against trellis |
|---|--:|--:|--:|
| written tokens (decode, 4 lanes) | 0.063671 | 0.053384 (top-1 91.2%) | 0.838x |
| a prompt's tokens (prompt chunks) | 0.063446 | 0.071957 (top-1 89.9%) | 1.134x |

The prompt route's figure is the reference kernels' to the digit (#848's kernel keeps their bits); the written
route's moves from 0.053925 by the A16 kernel's order of sums. By text, written tokens: chat 0.024, code 0.042,
Python 0.045, English 0.066, Italian 0.067, Chinese 0.065, math 0.075, German 0.079, Japanese 0.081; a prompt's
tokens: chat 0.030, code 0.057, Python 0.059, English 0.096, Italian 0.107, Chinese 0.095, math 0.106, German
0.123, Japanese 0.117.

**Tests** at the tip, the same run: the kernel leaf's tests 73 of 74 (the 74th is #913, older than #842); on the
NVFP4 file the 34 names of the NVFP4, bits, tiers and DFlash2 suites, one of them after a fix of its premise
(`851354c5`: under hq-e8-2b the long prompt beside g1[1] finished with it, nothing wrong in the text or the state);
on the trellis file the near-tie rule's two routes and #891's prompt cuts; the DFlash2 residual tap, 2 of 2.

## Finding

On the RTX 5090 the NVFP4 file reads a prompt 15-18% sooner than the trellis file at every length from 8,192 tokens
and in every drafting arm, and writes within -3 to +4% of it: one request 1-4% faster without drafting, four at once
2-3% slower without drafting and the same with the MTP head at temperature 0. Its written tokens are 16% nearer BF16
and its prompt's tokens 13% further, the 4-bit activations of the prompt chunks. It leaves half the KV pool or less:
1.04 million tokens at the default context, a context of 983,040 tokens instead of 1,048,576. The same build on the
trellis file times as 0.11.3 does (first token at 65,536 tokens 4.602 against 4.600 s), so #891's fix costs nothing
served.

The short request beside a long prompt is not a slower path: its first token moves by -16 to +45% with the arm, the
sign flipping, while the longest wait between its tokens is 10-14% shorter. Its first token waits for the chunk under
way when it arrives, and the faster chunks move where it lands.

## Implications

- The family name answers with the NVFP4 file on Blackwell cards of 32 GB and more (ADR 0108), the trellis file
  staying loadable by its id: the data favours it on the first token, ties on writing, and splits the quality.
- Writing is bound by the bytes it reads, and the NVFP4 experts are 4.5 bits a weight against 3: the FP4 tensor cores
  win the prompt, not the written token. 16-bit written rows are not slower than trellis, so ADR 0108's FP8 or 8-bit
  integer activations for them are not called for.
- ADR 0108 made an NVFP4 MTP head only if NVFP4 writing measured faster than trellis writing: one request without
  drafting is 1.2-3.7% faster on the same build, and the owner left the head unmade (2026-12-08).

## Limits and unknowns

One card, one host. Two starts a build. `--exact-only`: the speed options are off in every arm. The trellis KLD is not
measured again in this run. The four-requests-at-once rows carry the MTP head's acceptance, which moves with the
answers.

## Follow-ups

- https://github.com/gpillon/ignis/issues/913: the slot-trap test that runs past the Windows watchdog.
- https://github.com/gpillon/ignis/issues/914: the last millisecond of #891 on short prompt chunks.
