# Qwen4-35B-A3B's prompt chunk of 2,048 tokens against 4,096 and 8,192 on the NVFP4 file: 2-4% on the first token at best, other requests' waits 1.8 to 3.4 times longer

- Kind: experiment
- Status: current
- Observed: 2026-12-08
- Last verified: 2026-12-08
- Scope: Qwen4-35B-A3B served on the RTX 5090 (PCIe Gen 3 host), 842-integration at `851354c5` on the NVFP4 file (#848's
  W4A4 prompt experts, #822's dense prompt matrices), drafting off, the default chunk of 2,048 tokens against
  `--model-prefill-chunk` and `--model-prefill-chunk-solo` at 4,096 and at 8,192
- Topic: prefill
- Related: https://github.com/gpillon/ignis/issues/832, https://github.com/gpillon/ignis/issues/842,
  [the NVFP4 file served](2026-12-08-qwen4-35b-a3bs-nvfp4-file-served-on-the-rtx-5090-against-the-trellis-file.md)
- Superseded by: none
- Summary: RTX 5090, Qwen4-35B-A3B NVFP4, drafting off: chunk 4,096 / 8,192 against 2,048: first token -1 to -4% / -3 to +22%; a short request's longest wait beside a 65K prompt 0.147 -> 0.265 / 0.506 s; 2,048 kept

## Question

#832's: with the prompt's dense matrices (#822) and experts (#848) now cheaper, does a wider prompt chunk than 2,048
tokens buy the 10-20% on the first token at which the owner's choice of 2,048 is to be looked at again, and what does
it cost the requests that wait while a long prompt is read?

## Evidence

`ignis-bench qwen4-compare --exact-only`, drafting off, the same executable on both sides, two starts a side,
mirrored, the whole card, under the GPU lock, 19:09-19:21Z. "Faster" and "slower" are outside the spread of the
starts.

| chunk against 2,048 | 4,096 | 8,192 |
|---|--:|--:|
| first token, 8,192 tokens, 1 request | within 1.4% | +2.4% |
| first token, 8,192 tokens, 4 requests at once | -2.5% | +21.6% |
| first token, 65,536 tokens | within 2.9% (3.80 -> 3.72 s) | +1.5% (3.76 -> 3.82 s) |
| first token, agent requests / sent again, prompts reused | -4.4 / -3.2% | -3.1 / -3.0% |
| a short request while 65,536 tokens are read: first token | +67.5% (0.144 -> 0.241 s) | +227% (0.149 -> 0.487 s) |
| a short request while 65,536 tokens are read: longest wait between its tokens | +80.9% (0.147 -> 0.265 s) | +243% (0.147 -> 0.506 s) |
| writing, 1 request and 4 at once | within 0.6-6.7% | within 0.4-1.1% |

## Finding

On the NVFP4 file a chunk of 4,096 tokens takes 2-4% off the first token of agent requests and of four 8,192-token
prompts at once and nothing measurable off one prompt of 8,192 or 65,536 tokens; one of 8,192 is slower on most
prompts. Both make the other requests wait longer while a long prompt is read: a short request's longest wait between
two of its tokens grows from 0.147 s to 0.265 s at 4,096 and 0.506 s at 8,192. The gain stays below the 10-20% at
which the choice is to be looked at again, so the chunk stays 2,048.

## Implications

- `profile.rs` keeps 2,048 for Qwen4-35B-A3B: no default changes.
- A chunk's fixed cost is not what bounds a long prompt's first token on this file: a wider chunk only moves the wait
  onto the other requests.

## Limits and unknowns

One card, drafting off only, two starts a side. A short request's first token beside a long prompt depends on where in
a chunk it arrives, so its spread is wide (15-20% at 2,048 and 4,096); its longest wait between tokens is the steadier
figure.

## Follow-ups

None.
