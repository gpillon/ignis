"""The `locate` questions of the decisions scenario (GitHub #1021, spec #1017).

    python tools/locate-sets/acceptance_set.py --out crates/server/tests/fixtures/locate/acceptance.json

`ignis-bench decisions --sets locate` asks these through `/v1/decide`: logs of
60, 250 and 1,000 lines and records arrays of 20, 80 and 300, each length once
with a present target and once with its target removed (the same generators
and word checks as the study sets, so a present question is lexical or
paraphrase as the tool says), and the prose state `fixtures/locate/shortlist.json`
holds (hand-written, 29 lines), one present question and one absent. The seed
is its own, not any study set's, and no study's fresh or calibration set is
read: the scenario detects errors, the GPU tests are the floors.

Each case is `{id, family, split, absent, segments, instruction, state,
targets}` as `generate.py` writes a question; `targets` is empty where absent.
Deterministic per `--seed`.
"""

import argparse
import json
import os
import random

import logs
import records

SEED = 20261223
LOG_LENGTHS = (60, 250, 1000)
RECORD_LENGTHS = (20, 80, 300)
HERE = os.path.dirname(os.path.abspath(__file__))
SHORTLIST = os.path.join(HERE, "..", "..", "crates", "server", "tests", "fixtures", "locate", "shortlist.json")


def _draw(make, rng, *args):
    for _ in range(100):
        row = make(rng, *args)
        if row is not None:
            return row
    raise SystemExit(f"{args}: failed its word checks 100 times")


def cases(seed=SEED, shortlist=SHORTLIST):
    out = []
    log_rng = random.Random(f"{seed}/logs")
    rec_rng = random.Random(f"{seed}/records")
    for i, length in enumerate(LOG_LENGTHS):
        split = ("lexical", "paraphrase")[i % 2]
        event = log_rng.choice(sorted(logs.EVENTS))
        for absent in (False, True):
            row = _draw(logs.one_log, log_rng, length, event, split, absent)
            out.append({"id": f"logs-{length}-{'absent' if absent else 'present'}", "family": "logs", "split": split,
                        "absent": absent, "segments": length, **row})
    kinds = ("employees", "tickets", "products")
    for i, length in enumerate(RECORD_LENGTHS):
        split = ("lexical", "paraphrase")[i % 2]
        for absent in (False, True):
            row = _draw(records.one_array, rec_rng, length, kinds[i], split, absent)
            out.append({"id": f"records-{length}-{'absent' if absent else 'present'}", "family": "records",
                        "split": split, "absent": absent, "segments": length, **row})
    with open(shortlist, encoding="utf-8") as f:
        held = json.load(f)
    lines = held["states"]["prose"]
    for q in held["questions"]:
        if q["state"] != "prose":
            continue
        absent = q["target"] is None
        targets = [] if absent else [i for i, line in enumerate(lines) if q["target"] in line]
        out.append({"id": f"prose-{len(lines)}-{'absent' if absent else 'present'}", "family": "prose",
                    "split": "paraphrase", "absent": absent, "segments": len(lines),
                    "instruction": q["instruction"], "state": "\n".join(lines), "targets": targets})
    return out


def text(seed=SEED):
    """The file `--out` writes for `seed`, as written."""
    body = {"source": f"tools/locate-sets/acceptance_set.py --seed {seed}: logs and records by the study "
                      "generators under a seed of their own, prose from fixtures/locate/shortlist.json",
            "seed": seed, "cases": cases(seed)}
    return json.dumps(body, ensure_ascii=False, indent=0) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    written = text(args.seed)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(written)
    print(f"wrote {len(json.loads(written)['cases'])} cases to {args.out}")


if __name__ == "__main__":
    main()
