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
a new run, registered first, with new seeds. `--tokenizer` is the 27B's
tokenizer file (`IGNIS_27B_TOKENIZER`), which counts a records array's
tokens; `--locate` the 27B's study directory the makers read at import
(`common.LOC`, the clone's `.scratch/locate` by default; read only).
"""

import argparse
import gzip
import hashlib
import json
import os
import random
import tempfile
import types

import common

MADE_BY = "tools/locate-sets/qwen4_fresh_set.py (GitHub #1012)"
SEEDS = (20261243, 20261244, 20261245)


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


def build(short, long_logs, record_seed, tokenizer):
    # The makers read the 27B's study files at import, from `common.LOC`.
    import locate_found
    import logs
    import records
    import zd_records

    fixture = Fixture()
    for q in logs.generate(random.Random(f"{short}/logs"), 80) + records.generate(random.Random(f"{short}/records"), 80):
        fixture.add(q, "short", "absent" if q["absent"] else "present")
    for q in locate_found.log_hosts(long_logs, [3000, 10500, 30000], {3000: 2, 10500: 2, 30000: 1}, 6, 3):
        fixture.add(q, "logs", q["variant"])
    with tempfile.TemporaryDirectory() as work:
        zd_records.build(types.SimpleNamespace(out=work, seed=record_seed, lengths=[1000, 3300], targets=4, absent=2,
                                               tokenizer=tokenizer))
        with open(os.path.join(work, "manifest.json"), encoding="utf-8") as f:
            for q in json.load(f)["questions"]:
                fixture.add(q, "records", "absent" if q["absent"] else "present")
    return fixture


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs=3, default=SEEDS, metavar=("SHORT", "LOGS", "RECORDS"))
    ap.add_argument("--tokenizer", **common.from_env("IGNIS_27B_TOKENIZER"))
    ap.add_argument("--locate", default=common.LOC, help="the 27B's study directory (read only)")
    args = ap.parse_args()
    common.LOC = args.locate
    short, long_logs, record_seed = args.seeds
    fixture = build(short, long_logs, record_seed, args.tokenizer)
    doc = {"made_by": MADE_BY, "seeds": {"short": short, "logs": long_logs, "records": record_seed},
           "states": fixture.states, "questions": fixture.questions}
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
