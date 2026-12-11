---
title: "Flash-Next n-gram startup cache"
description: "The n-gram hot rows: where they are kept and what a start costs without them."
sidebar:
  order: 8
---

| Flag | Env | Default | Meaning |
|---|---|---|---|
| `--ngram-hot-bytes <bytes\|auto>` | `IGNIS_NGRAM_HOT_BYTES` | `1G` | The Flash-Next n-gram rows held in RAM, index included (accepts `K`/`M`/`G`; `0` holds none). Every other row is read from the artifact on NVMe when a step needs it. `auto`: what the host plan leaves after its other lines and its margin (below). The 27B has no n-gram table and refuses the flag; Qwen4-35B-A3B has one of its own and takes it: every built-in profile sets it to `auto` for that model, which holds the whole table (11.5 GB) when the host has the RAM. (`make` knob `NGRAM_HOT_BYTES`.) |
| `--ngram-persist <true\|false>` | `IGNIS_NGRAM_PERSIST` | `true` | Keep a compact copy of the selected Flash-Next hot rows on disk. `false` reads and writes no persistent n-gram cache. |
| `--ngram-persist-path <model\|auto\|dir>` | `IGNIS_NGRAM_PERSIST_PATH` | `model` | Cache directory. `model` is the artifact's own directory, on the disk that already holds the model. An explicit relative directory is relative to the server's working directory. |
| `--ngram-read-timeout <seconds>` | `IGNIS_NGRAM_READ_TIMEOUT` | `30` | How long a step waits for n-gram rows from a disk that answers none of its reads, `1` to `3600`. Past it the round, or the prompt being read in, fails with an error naming the disk, and the model serves on ([below](#the-rows-of-a-decode-round)). |

The table is 28.8 GB (320,001,536 rows of 90 bytes); the artifact ranks its
15,642,665 most frequent rows (1.37 GiB with their index), and the hot rows
are the head of that ranking that fits the budget. What a budget holds:

- **Up to 1.37 GiB:** that many ranked rows. The default 1 GiB holds 11.4M of
  them.
- **Past the ranking and short of the whole table:** the whole ranking and no
  more. Nothing says which other rows are worth the RAM, so `4G` holds what
  `2G` holds; the start warns that it does (`ignis.runtime.ngram_hot_budget`)
  and the plan charges the ranking, not the size named.
- **The whole table (`27G` or more: 28.8 GB is 26.8 GiB):** every row, loaded
  at start by one sequential read of the table, and no step reads the NVMe again
  (`ignis_ngram_reads_total` stays at 0). It takes as long as reading 28.8 GB
  from the artifact's disk, and that load is never written to a cache file:
  the artifact already is its copy on disk.

`auto` picks among those, from what the host plan leaves after its other
lines held while serving and its margin (a device-only load's layer buffers
are freed before the rows are read, and take none of it), less 256 MiB for
the load's own reads: the whole
table when that holds it, otherwise the whole ranking when it fits, otherwise
the rest rounded down to whole GiB and never below the 1 GiB default, which
the plan then refuses exactly where it would refuse the default. So `auto` never refuses a start the
default would make, and the rows it picks, which key the cache file, change
only when free RAM crosses one of those steps rather than at every start. The
host plan (`ignis.runtime.flash_next_host_plan`) logs the budget as named
(`ngram_hot_budget`), as resolved (`ngram_hot_budget_bytes`) and its plan
line (`ngram_hot_rows_bytes`: the budget, capped at what the table can hold at
it, so `4G` is charged as the 1.37 GiB ranking);
`ignis.ngram.hot_rows` logs the rows loaded and how long the load took
(`duration_ms`).

`model` writes `<artifact stem>.ngram-<key>.bin` beside the artifact. `auto`
uses `%LOCALAPPDATA%\ignis\cache\ngram` on Windows, and
`$XDG_CACHE_HOME/ignis/ngram` on Linux (when XDG_CACHE_HOME is absolute),
otherwise `$HOME/.cache/ignis/ngram`. The directory is created on a cache miss.
A read-only model directory falls back to the normal load each time: name
`auto` or a directory there.

The first load gathers the normal hot rows and saves them; subsequent loads
read the compact file and validate its SHA-256 checksum. Loading still closes
the artifact mapping before any hot-row reads, even with persistence disabled.
A changed artifact path, file stamp, table layout, selected row order/count,
or cache format produces a different key. New packs also record a content
identity assembled from the n-gram source files' verified SHA-256 digests.
Legacy artifacts work without repacking: they use the filesystem stamp and
descriptors. Deliberately changing source bytes while preserving those stamps
and the source digest requires separate artifact verification.

Corruption, an unavailable cache directory, a concurrent writer or a failed
write falls back to the normal artifact load. Publication is atomic and uses
an OS lock; interrupted writes are never accepted as complete cache files.
The cache is disposable and does not change the model artifact. With the
default 1 GiB hot-row RAM budget a compact file is about 980 MiB. Saving a new
key removes the same artifact's older cache files in that directory, so one
file per artifact remains. This cache is separate from prompt/KV reuse.

## The rows of a decode round

With part of the table in RAM, a Flash-Next or Qwen4-35B-A3B
decode round starts on the card before its n-gram rows are in: the server
sends the reads of the rows not held in RAM before the round, and gathers the
rows while the card runs the embedding and the first layer; the second layer,
where the rows are first used, waits for them on the card. The rows are the
same bytes as before, so the output does not change. With the whole table in
RAM (`auto` on a host with the room for it) a round gathers its
rows in microseconds, before it starts: the wait on the card
would only cost there, so the load leaves it out.

A prompt chunk gathers its rows the same way, whatever the table's share in
RAM: while the card runs the embedding and the first layer, the second layer
waiting for them on the card, whether the chunk runs as one captured graph or
kernel by kernel. From 0.12.0 a graphed chunk does too (GitHub #951), but the
first of a new graph shape (a load's first long prompt), whose first launch
takes tens of milliseconds, which gathers them before it; before, every graphed
chunk gathered them before it started, the card idle meanwhile, about 1 µs a
prompt token with the whole table in RAM.

A disk that stops answering for a while (something else saturating it, a
drive that stalls) makes the round wait for its rows as long as the disk
takes, and the answer goes on once they come: the request pauses. A round
that started on the card waits there in slices of 100 ms, well under the 2 s
after which Windows resets a display card. The wait has a bound,
`--ngram-read-timeout` (30 s): once the artifact's disk has answered none of
the n-gram reads for that long, the round, or the prompt being read in, fails,
the server log's error naming the artifact's file and its disk (`no n-gram read
from <artifact> came back for 30s: the disk holding it stopped answering`): the
requests in that round end with the engine's error, which names no cause and
points to the log, and the model serves on. A disk that answers other reads within the bound is slow, not stalled,
and the round keeps waiting. A read that fails outright ends the requests
decoding in that round with an error, as a failed read always did
([troubleshooting](../troubleshooting.md#a-flash-next-answer-pauses-then-goes-on)).
