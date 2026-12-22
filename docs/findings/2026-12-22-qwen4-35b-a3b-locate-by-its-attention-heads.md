# Qwen4-35B-A3B's attention heads held to the 27B's `locate` bars

- Kind: experiment
- Status: current
- Observed: 2026-12-22
- Last verified: 2026-12-22
- Scope: `/v1/decide` `locate` on Qwen4-35B-A3B, both files (trellis and NVFP4): the attention-score tap of GitHub
    #1010 at a prefill's last position, the copy scaffold less its content-free twin, hq-e8-2b, chunk 2,048, RTX
    5090; the 27B's vote and shortlist bars on fresh sets; the bars registered here before the first run
- Topic: decide-locate
- Related: [GitHub #992](https://github.com/gpillon/ignis/issues/992) (spec
    [#997](https://github.com/gpillon/ignis/issues/997)); the tap,
    [#1010](https://github.com/gpillon/ignis/issues/1010); [ADR 0041](../adr/0041-the-readout-reads-a-text-span.md),
    [ADR 0042](../adr/0042-locate-copies-over-a-folded-state.md); the 27B's admissions:
    [the vote's go](2026-09-27-locate-by-head-vote-go.md), [through `/v1/decide`](2026-09-27-locate-through-decide.md),
    [the shortlist's acceptance](2026-09-28-locate-shortlist-acceptance-partial.md),
    [the end heads](2026-09-28-zero-decode-locate-exploration.md); the procedure,
    [`tools/locate-sets/calibrate.py`](../../tools/locate-sets/calibrate.py)
- Superseded by: none
- Summary: Bars registered before any run: Qwen4-35B-A3B's heads held to the 27B's vote and shortlist admissions on fresh sets, both files, both captures, below and above 2,051 keys to 190K; results follow here.

## Question

On the 27B a `locate` is answered by calibrated heads: a vote of heads over a
short text (ADR 0041), or heads that narrow a long text to 16 candidates a
labelled `choice` decides (ADR 0042). On Qwen4-35B-A3B a `locate` is refused
today, and its labelled `choice` alone can answer one up to a number of
segments. Do its heads find a segment well enough to pass the bars the 27B's
vote and shortlist were admitted on: on fresh sets from the same makers,
against this model's own labelled `choice`, on both files, with both
captures, below and above the 2,051 keys past which its attention reads only
the keys its indexer lists?

## The bars (registered before the first run)

Written and committed before any dump of these sets was made; they do not
move after this commit. Each **arm** -- a file (trellis, NVFP4) and a capture
(`read`, `every`) -- is calibrated on its own and judged on its own.

**The captures.** The tap scores every head at the last position (`q . k /
16`, before the softmax) over the state's keys. Up to 2,051 visible keys the
attention reads every key, and `read` and `every` are the same bits. Past
it, the attention reads the keys its indexer lists, 2,048 a layer (the
indexer's 512 blocks of 4) and the query's own incomplete block: `read`
holds the scores of those, `-inf` on the rest, so a softmax over the span
weighs what the attention weighed; `every` scores every key. `read` is what
the program computes anyway; `every` past 2,051 is what it does not -- a
served path reading it would pay one more `q . k` per head at the last
position over every key of the span, decoded from the codec under hq-e8-2b.

**The vote** passes on an arm when, on the fresh short set Q4fresh:

1. **V1** (spec 18's rule 2): on the present questions with at most 256
   segments, its top-1 is within **5 points** of this model's labelled
   `choice` over every segment (`labelled.py` through `/v1/decide`, the same
   file) overall, and within **10 points** on the paraphrase half;
2. **V2** (spec 18's rule 4, the floors phase B's acceptance was judged at):
   on the present questions within its ceiling, each family at or above the
   27B's set-D floor rate -- logs **41/43** (95.3%), records **43/45**
   (95.6%), prose **58/67** (86.6%).

Its **ceiling** (spec 18's rule 3: the longest of the set's three lengths
whose top-1 is within 5 points of the shortest's) is reported, not a bar:
it says up to where a pass would serve.

**The shortlist** passes on an arm when:

1. **S1** (spec 22's rule 2, the heads' part): on Q4fresh's present
   questions with at most 256 segments, the labelled `choice` over the
   heads' first 16 is right **at least as often** as the labelled `choice`
   alone over every segment;
2. **S2** (spec 22's rule 11, short states): on Q4fresh's present
   questions, right per family at least logs **39/43** (90.7%), records
   **44/46** (95.7%), prose **56/67** (83.6%);
3. **S3** (spec 22's rule 4 and spec 23's HP3, prose): on Q4P's present
   questions (16K to 190K tokens), right on at least **85%**, a gold
   sentence among the heads' first 16 on at least **95%**, and the
   paragraph pointers' (the candidates the `choice` gives 0.05 or more)
   mean F1 at least **0.75**;
4. **S4** (spec 22's rule 5, records): on Q4J's present questions (arrays of
   1,000 and 3,300 records), right on at least **90%**;
5. **S5** (spec 22's rule 1, logs): on Q4L's present questions (logs of
   3,000 and 10,500 lines), right on at least **85%**.

**Right** is the pick naming the target -- for prose a gold sentence -- as
the pick alone, without `found`.

**Not judged, and why.** Spec 22's rule 3 (latency: nothing here is a
timing), rules 6-8 (`found`: the last `choice`'s "none" option and its
yes/no, which are the `choice`'s and not the heads'), rule 9 (`auto`) and
rule 10 (the 27B's vote unchanged). Rule 1's set was a real cluster capture
with questions written by hand, which no seed remakes: the logs here are the
synthetic long-log maker's, read without a fold (`compression: none`, the
heads over the whole log, their hardest narrowing); a fold's levels are
short texts, which Q4fresh measures. Arrays of 10,000 records and prose past
200K tokens pass the 27B's window of 200,000 keys, the longest evidence one
of its readings serves, and are out of scope.

**The verdict.** A method passes on a file when it passes on one capture;
each capture's verdict is reported. A miss stops the method here, and the
finding says what in it looked worth another look.

**What is reported beside the bars**: every figure by family, by length and
by side of 2,051 keys (a prompt of at most 2,051 tokens is read densely);
the vote and each reading's top-1 on the long sets; the heads' first-16
recall everywhere; the labelled `choice` on Q4fresh (on the long sets it
cannot be asked: they hold more than 256 segments).

## The procedure

`tools/locate-sets/calibrate.py`, written before the first run (its
docstring states the rules): the copy scaffold and its twin only
(`IGNIS_LOCATE_VARIANTS=s2,s2-na`); the vote's heads ranked by one-head
training hits, K in {1, 3, 5, 8, 16, 32} by 5-fold cross-validated hits; the
end heads ranked by their best one-head hits at a segment's last key, its
separator or the next segment's first key, K in {8, 16, 32} by 5-fold
cross-validated hits of the end reading; prose shortlisted by the vote's
heads' sum reading, logs and records by the end heads' end reading. Every
choice is made on Q4cal alone.

## The sets

| Set | Command (`tools/locate-sets/`) | Role | Manifest sha256 |
|---|---|---|---|
| Q4cal | `generate.py --seed 20261222 --exclude A B C D F` | calibration: every choice | `43f5dd688bf68544065e21dca58c256e3139e9fd2483d21cfa1d1c12a2838804` |
| Q4fresh | `generate.py --seed 20261223 --exclude A B C D F Q4cal` | fresh, short: the vote, S1, S2 | `223acb208daf4cc065331cc35a1dc3bfdcf4fe8744c31bdbc1926ce3b24f2513` |
| Q4P | `prosehay.py --seed 20261224 --tiers 16000 64000 128000 190000 --windows 2 --per-window 6`, excluding A-F, P, P2, P3, Q4cal, Q4fresh | fresh, prose: S3 | `67b1ee1c543678e1966f79d12d30070e06359ae76826ccf1f06135af178add61` |
| Q4J | `zd_records.py build --seed 20261225 --lengths 1000 3300 --targets 4 --absent 1` | fresh, records: S4 | `a4cd6e363365adaba28fa2556938de7c516ad200a0c07677588bb10b858f2d66` |
| Q4L | `long.py generate --seed 20261226 --lengths 3000 10500 --per 18` | fresh, logs: S5 | `c572ad95d36dd74afd6487e79c4f5fce34bd72161403fe2ca1cbf32fbd8f0f5f` |

Q4cal and Q4fresh are 240 questions each (80 per family, 13 absent), logs
of 60, 250 and 1,000 lines and arrays of 20, 80 and 300 records (about 1K,
4K and 18K tokens), prose of about 1.4K. Q4P holds 48 questions in two
windows per tier, Q4J 48 present and 12 absent in three arrays per length,
Q4L 30 present and 6 absent. The window budgets were counted with the 27B's
tokenizer; the keys this model reads are the dumps' own. The sets stay in
`.scratch/` (never committed: HotpotQA's text and the synthetic states).

## Evidence

To follow.

## Finding

To follow.

## Implications

To follow.

## Limits and unknowns

To follow.

## Follow-ups

To follow.
