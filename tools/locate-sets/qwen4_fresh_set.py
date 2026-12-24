"""The fresh questions of Qwen4-35B-A3B's served `locate` GPU test (GitHub #1012).

    python tools/locate-sets/qwen4_fresh_set.py --out crates/server/tests/fixtures/locate/qwen4-fresh.json.gz

`crates/server/tests/qwen4_locate_gpu.rs` holds the served route to GitHub
#1019's floors on questions no study read, made here with this tool's makers
and seeds no study used, for the kinds the model serves: short logs and
records (`generate.py`'s makers, `logs.generate` and `records.generate`,
seeded per family as `generate.py` seeds them), long logs
(`locate_found.log_hosts`: two of 3,000 lines, two of 10,500 and one of
30,000, six asked events each, their removed twins and three written-absent
questions each) and records arrays (`zd_records.build`: arrays of 1,000 and
3,300 records of each kind, four targets and two absent values each). It
writes one gzip JSON fixture, each state once and each question naming its
state; a removed twin is kept as the lines it changes.

The committed fixture holds the second run's seeds, the defaults here
(20261243, 20261244, 20261245); the first run's (20261240 to 20261242) were
read once, with the host's retained slots off, and are not read again. The
GPU test's verdicts were read on the committed bytes: regenerate it only for
a new run, registered first, with new seeds.

`--kinds records` makes GitHub #1022's set, the NVFP4 file's records alone
(`crates/server/tests/fixtures/locate/qwen4-records-fresh.json.gz`): 160 short
records states (seed 20261246) and arrays of 1,000 and 3,300 records of each
kind, eight targets and two absent values each (seed 20261247), the sizes of
GitHub #1019's records sets or more:

    python tools/locate-sets/qwen4_fresh_set.py --kinds records --out crates/server/tests/fixtures/locate/qwen4-records-fresh.json.gz

`--kinds trellis-records` makes GitHub #1028's set, the trellis file's records
(`crates/server/tests/fixtures/locate/qwen4-trellis-records-fresh.json.gz`), at
GitHub #1022's sizes with seeds of its own (short 20261250, arrays 20261251);
read once, for that ticket's verdict, a miss.

`--kinds logs` makes GitHub #1029's set, logs alone
(`crates/server/tests/fixtures/locate/qwen4-logs-fresh.json.gz`): 80 short log
states (seed 20261248) and thirteen logs of 3,000 lines, thirteen of 10,500 and
four of 30,000, six asked events each, their removed twins and two
written-absent questions each (seed 20261249), so that the logs read whole, to
10,500 lines, are as many questions as GitHub #1019's long set (156 present).

`--tokenizer` is the 27B's
tokenizer file (`IGNIS_27B_TOKENIZER`), which counts a records array's
tokens; `--locate` the 27B's study directory the makers read at import
(`common.LOC`, the clone's `.scratch/locate` by default; read only).
"""

import argparse
import dataclasses
import gzip
import hashlib
import json
import os
import random
import tempfile
import types

import common

TOOL = "tools/locate-sets/qwen4_fresh_set.py"


@dataclasses.dataclass(frozen=True)
class FreshSet:
    """One `--kinds`' set: who made it, its default seeds by the part each
    seeds, and the sizes of each part it holds."""
    made_by: str
    seeds: dict
    # Short states by family, in the order they are made.
    short: dict
    # {lines: logs}, and the written-absent questions of each log; no long log where empty.
    hosts: dict = dataclasses.field(default_factory=dict)
    authored: int = 0
    # The present targets of each records array; no array where 0.
    targets: int = 0


# Every seed one no study and no other set of the GPU test used.
SETS = {
    "all": FreshSet(f"{TOOL} (GitHub #1012)", {"short": 20261243, "logs": 20261244, "records": 20261245},
                    {"logs": 80, "records": 80}, {3000: 2, 10500: 2, 30000: 1}, 3, 4),
    # The NVFP4 file's records, a second arm's.
    "records": FreshSet(f"{TOOL} --kinds records (GitHub #1022)", {"short": 20261246, "records": 20261247},
                        {"records": 160}, targets=8),
    # The trellis file's records, `found` read apart, at #1022's sizes.
    "trellis-records": FreshSet(f"{TOOL} --kinds trellis-records (GitHub #1028)", {"short": 20261250, "records": 20261251},
                                {"records": 160}, targets=8),
    # Logs, at GitHub #1019's long-set size or more.
    "logs": FreshSet(f"{TOOL} --kinds logs (GitHub #1029)", {"short": 20261248, "logs": 20261249},
                     {"logs": 80}, {3000: 13, 10500: 13, 30000: 4}, 2),
}
# The seeds of GitHub #1012's first run, read once and not kept.
FIRST_RUN_SEEDS = (20261240, 20261241, 20261242)


class Fixture:
    """The states and questions as they are written: each state once, a
    removed twin as the lines it changes from its present log."""

    def __init__(self):
        self.states, self.questions = [], []
        self._index, self._present = {}, {}

    def state_id(self, state, like=None):
        key = json.dumps(state, ensure_ascii=False, sort_keys=False)
        if key not in self._index:
            self._index[key] = len(self.states)
            base = self.states[like] if like is not None else None
            if isinstance(state, str) and isinstance(base, str):
                mine, theirs = state.split("\n"), base.split("\n")
                if len(mine) == len(theirs):
                    state = {"twin": like, "lines": {str(i): line for i, (line, other) in enumerate(zip(mine, theirs)) if line != other}}
            self.states.append(state)
        return self._index[key]

    def add(self, q, set_name, variant):
        like = self._present.get(q.get("window")) if variant == "removed" else None
        sid = self.state_id(q["state"], like)
        if set_name == "logs" and variant == "present":
            self._present[q["window"]] = sid
        self.questions.append({"set": set_name, "id": q["id"], "family": q["family"], "variant": variant,
                               "absent": bool(q["absent"]), "segments": q.get("segments"), "state": sid,
                               "instruction": q["instruction"], "targets": q["targets"]})


def build(fresh, seeds, tokenizer):
    """The questions of `fresh` (a `FreshSet`) made with `seeds`, by part:
    its short states, its long logs, its records arrays (`tokenizer` counts
    their tokens, unread where the set holds none)."""
    # The makers read the 27B's study files at import, from `common.LOC`.
    import locate_found
    import logs
    import records
    import zd_records

    makers = {"logs": logs, "records": records}
    fixture = Fixture()
    for family, states in fresh.short.items():
        for q in makers[family].generate(random.Random(f"{seeds['short']}/{family}"), states):
            fixture.add(q, "short", "absent" if q["absent"] else "present")
    if fresh.hosts:
        for q in locate_found.log_hosts(seeds["logs"], sorted(fresh.hosts), fresh.hosts, 6, fresh.authored):
            fixture.add(q, "logs", q["variant"])
    if fresh.targets:
        with tempfile.TemporaryDirectory() as work:
            zd_records.build(types.SimpleNamespace(out=work, seed=seeds["records"], lengths=[1000, 3300],
                                                   targets=fresh.targets, absent=2, tokenizer=tokenizer))
            with open(os.path.join(work, "manifest.json"), encoding="utf-8") as f:
                for q in json.load(f)["questions"]:
                    fixture.add(q, "records", "absent" if q["absent"] else "present")
    return fixture


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--kinds", choices=tuple(SETS), default="all",
                    help="GitHub #1012's set; records alone, GitHub #1022's or #1028's; logs alone, GitHub #1029's")
    ap.add_argument("--seeds", type=int, nargs="+", metavar="SEED",
                    help="; ".join(f"{kinds}: {' '.join(fresh.seeds).upper()} (default {' '.join(map(str, fresh.seeds.values()))})"
                                   for kinds, fresh in SETS.items()))
    ap.add_argument("--tokenizer", default=os.environ.get("IGNIS_27B_TOKENIZER"), help="required where the set holds records")
    ap.add_argument("--locate", default=common.LOC, help="the 27B's study directory (read only)")
    args = ap.parse_args()
    common.LOC = args.locate
    fresh = SETS[args.kinds]
    if fresh.targets and not args.tokenizer:
        ap.error("--tokenizer (or IGNIS_27B_TOKENIZER) is required where the set holds records")
    if args.seeds and len(args.seeds) != len(fresh.seeds):
        ap.error(f"--kinds {args.kinds} takes {len(fresh.seeds)} seeds")
    seeds = dict(zip(fresh.seeds, args.seeds or fresh.seeds.values()))
    fixture = build(fresh, seeds, args.tokenizer)
    doc = {"made_by": fresh.made_by, "seeds": seeds, "states": fixture.states, "questions": fixture.questions}
    raw = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    with gzip.GzipFile(args.out, "wb", compresslevel=9, mtime=0) as f:
        f.write(raw)
    counts = {}
    for q in fixture.questions:
        k = (q["set"], q["family"], q["variant"])
        counts[k] = counts.get(k, 0) + 1
    for k in sorted(counts):
        print(k, counts[k])
    print("states", len(fixture.states), "raw bytes", len(raw), "gz bytes", os.path.getsize(args.out),
          "sha256", hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
