"""What a served `locate`'s kept answers give at any cut on `found`, with no
request asked (GitHub #1028, #1029).

    python tools/locate-sets/answers_at_cuts.py <answers.jsonl> --kind log --compression none 0.00299 0.9929
    python tools/locate-sets/answers_at_cuts.py <answers.jsonl> --kind log --compression none --first-logs 14 0.9929

`answers.jsonl` is what `crates/server/tests/qwen4_locate_gpu.rs` appends
under `IGNIS_QWEN4_LOCATE_ANSWERS`: one line a question, with its pick and its
`found`. For each cut, a line: the long present questions right (the pick
names a target and `found` reaches the cut), the short ones, the right picks
kept, and each kind of absent question flagged. A cut of 0 names every pick,
as a route with no `found` does. `--first-logs` reads the short logs and the
first so many long ones in the file's order, as that test does with its
regression logs. The verdict on a set is the GPU test's, at the cut registered
before its run: this reads the same answers otherwise and chooses nothing.
"""

import argparse
import json


def log_of(id):
    """The log a long question is over (`l10500-00` of `l10500-00-pool~removed`)."""
    return "-".join(id.split("-")[:2])


def of_first_logs(rows, n):
    """The short states' rows and those of the first `n` long logs, in `rows`' order."""
    logs = list(dict.fromkeys(log_of(r["id"]) for r in rows if r["set"] != "short"))[:n]
    return [r for r in rows if r["set"] == "short" or log_of(r["id"]) in logs]


def figures(rows, cut):
    """`{floor: (hits, questions)}` of one kind's `rows` at `cut`."""
    def named(r):
        return r["found"] is None or r["found"] >= cut

    def picked(r):
        return r["pick"] in r["targets"]

    long = [r for r in rows if r["set"] != "short"]
    present = [r for r in long if r["variant"] == "present"]
    short = [r for r in rows if r["set"] == "short" and r["variant"] == "present"]
    right = [r for r in present if picked(r)]
    kept = sum(map(named, right))
    out = {"right": (kept, len(present)), "short": (sum(picked(r) and named(r) for r in short), len(short)),
           "kept": (kept, len(right))}
    for variant in ("removed", "authored", "absent"):
        absent = [r for r in long if r["variant"] == variant]
        if absent:
            out[variant] = (sum(not named(r) for r in absent), len(absent))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("answers")
    ap.add_argument("--kind", choices=("log", "records"), required=True)
    ap.add_argument("--compression", choices=("none", "template_fold"), default="none")
    ap.add_argument("--first-logs", type=int, metavar="N", help="the first N long logs alone, beside the short ones")
    ap.add_argument("cuts", type=float, nargs="+")
    args = ap.parse_args()
    with open(args.answers, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    rows = [r for r in rows if (r["kind"], r["compression"]) == (args.kind, args.compression)]
    if args.first_logs is not None:
        rows = of_first_logs(rows, args.first_logs)
    for cut in args.cuts:
        print(f"cut {cut:.6g}: " + ", ".join(f"{name} {hits}/{n}" for name, (hits, n) in figures(rows, cut).items()))


if __name__ == "__main__":
    main()
