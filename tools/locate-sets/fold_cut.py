"""GitHub #1031: a folded log's rows with their ids whole, judged against the
build before it on the same fresh questions.

  python fold_cut.py sets fresh --real <manifest.json> --out DIR
  python fold_cut.py run DIR/fresh.json --file 27b --artifact PATH --before EXE --new EXE --out DIR
  python fold_cut.py judge DIR/fresh.json --out DIR
  python fold_cut.py refit DIR/calibration.json --file trellis --out DIR

**The sets** (`make`), each kept as its states and its questions:

- `ids`: `id_lookups.py`'s logs, six questions each whose id one line holds
  and two whose id no line does;
- `real`: a manifest of `r3set.py build` over windows of real logs, whose
  asked lines are often in a template of more than sixteen rows. The first
  five present questions of a window are asked again of the window without
  their five lines (`removed`);
- `logs`: the absent questions of `locate_found.log_hosts`' synthetic logs, as
  `qwen4_fresh_set.py --kinds logs` makes them. Their present ones are left
  out: no asked line is in a template of more than sixteen rows, so the last
  `choice` is given the same lines by either build.

`fresh` is the set of the verdict. `calibration` holds seeds a verdict has
read, for a new `found` cut only, and `second` seeds and windows of its own for
the one run that judges such a cut. A verdict is never read twice on one set.

**`run`** starts each build's server in turn on one file and asks what
`asked_of` says of that file, eight questions a request, resumed after a
crash. `--server` is both servers' other flags, `--server-new` the new one's
alone (a new `found` cut's).

**The bars** (`bars_of`), per file, registered before any run. A bar with no
question is an error, never a pass. A refused question is neither right nor
flagged, on the build that refused it.

- ids: right on 90% of the questions whose id is in the log and on 85% of
  those in sequence; 75% of the absent ids flagged;
- the other logs, `logs` and `real` as one pool, against the build before
  question by question: those it had right and the new one has not, less the
  reverse, at most `allowed(n)`; the same for the absent questions flagged;
- the floors the served files are held to, over the same pool: `found` keeping
  95% of the right picks, and each kind of absent question flagged at its rate
  (`FLOORS`). A floor the build before misses too on these questions says
  nothing of the change: there the new build is held to `allowed(n)` alone,
  and the bar is named `under before too`, which is no pass.

**`allowed(n)`** is the net loss that a change that does nothing, but flips 3%
of the answers each way, passes at most one time in ten. `sets` prints it for
each pool with how often such a change misses and a loss of five points is
caught.

**The verdict** of a file: `holds`; `holds, under a floor the build before
misses too`; `found alone misses`, when every bar missed is on what `found`
keeps or flags, or would be held by the picks before `found`, and the new build
refused none of its questions; or `misses`. `refit` answers the third: the cut
on `found` that the calibration set, read again through the new rows, gives
(`refit`), or that no cut holds the bars there. It is then served and judged
once, on `second`.
"""
import argparse
import dataclasses
import functools
import hashlib
import json
import math
import os
import shlex
import subprocess
import time
import urllib.request

import found_rules as R
import id_lookups

HOSTS = {3000: 5, 10500: 4, 30000: 1}


@dataclasses.dataclass(frozen=True)
class Seeds:
    ids: range
    logs: int
    # The seed its real logs' windows were drawn with.
    real: int


SETS = {
    "fresh": Seeds(range(2031, 2033), 20261257, 20261256),
    # The diagnosis's (GitHub #1031), GitHub #1019's long logs and set R3, read before.
    "calibration": Seeds(range(1031, 1033), 20261230, 20261050),
    "second": Seeds(range(3031, 3033), 20261258, 20261259),
}

# The floors each file's folded logs are served at, by kind of absent question:
# the 27B's, and the ones GitHub #1029 raised for the Qwen4-35B-A3B files.
RAISED = {"removed": 0.80, "authored": 0.75}
FLOORS = {"27b": R.FLAG_RATES["logs"], "trellis": RAISED, "nvfp4": RAISED}
IDS_RIGHT, SEQUENCE_RIGHT, IDS_FLAGGED = 0.90, 0.85, 0.75
# A change that does nothing: the share of the answers it flips each way, and
# how often a paired bar may miss it.
FLIPS, BY_CHANCE = 0.03, 0.10
A_REQUEST = 8
REAL_TIER = 100_000
REMOVED = 5
QUESTION = {"type": "locate", "kind": "log", "compression": "template_fold"}


# ── the sets ──────────────────────────────────────────────────────────────

def make(which, real):
    """The set `which` with the `real` manifest's questions."""
    import locate_found

    seeds, states, index, questions = SETS[which], [], {}, []
    if real["seed"] != seeds.real:
        raise SystemExit(f"{which} takes the real logs drawn with seed {seeds.real}, not {real['seed']}")

    def add(part, id, state, variant, instruction, targets, ids=None):
        at = index.setdefault(state, len(states))
        if at == len(states):
            states.append(state)
        questions.append({"set": part, "id": id, "state": at, "variant": variant, "ids": ids,
                          "instruction": instruction, "targets": targets})

    for kind in id_lookups.IDS:
        for rows in id_lookups.ROWS:
            for seed in seeds.ids:
                one = id_lookups.log(seed, rows, kind, questions=6, absent=2)
                for q in one["questions"]:
                    here = q["target"] is not None
                    add("ids", q["id"], "\n".join(one["lines"]), "present" if here else "absent", q["instructions"],
                        [q["target"]] if here else [], kind)
    for q in locate_found.log_hosts(seeds.logs, sorted(HOSTS), HOSTS, 6, 2):
        if q["variant"] != "present":
            add("logs", q["id"], q["state"], q["variant"], q["instruction"], q["targets"])
    windows = {}
    for q in real["questions"]:
        if q["tier"] <= REAL_TIER:
            windows.setdefault(q["window"], []).append(q)
    for window, asked in windows.items():
        lines = real["windows"][window]
        twins = [q for q in asked if q["variant"] == "removed"][:REMOVED]
        gone = {q["remove"] for q in twins}
        without = [line for i, line in enumerate(lines) if i not in gone]
        for q in [q for q in asked if q["variant"] != "removed"] + twins:
            add("real", q["id"], "\n".join(without if q["variant"] == "removed" else lines), q["variant"], q["instruction"], q["targets"])
    return {"which": which, "states": states, "questions": questions}


def asked_of(file, doc):
    """The questions put to `file`: its ids and the real logs, and on the
    Qwen4-35B-A3B files, whose floors were read on them, the synthetic logs in
    place of the real ones' removed twins."""
    return [q for q in doc["questions"]
            if (q["set"] != "logs" if file == "27b" else (q["set"], q["variant"]) != ("real", "removed"))]


# ── the run ───────────────────────────────────────────────────────────────

def requests_of(questions):
    """The questions of each state together, `A_REQUEST` a request."""
    by_state = {}
    for q in questions:
        by_state.setdefault(q["state"], []).append(q)
    return [qs[i:i + A_REQUEST] for qs in by_state.values() for i in range(0, len(qs), A_REQUEST)]


def row_of(status, payload, id):
    """What the judge reads of one question's answer."""
    answer = (payload.get("answers") or {}).get(id) or {}
    if status != 200 or "ranking" not in answer:
        return {"id": id, "refused": answer.get("code") or (payload.get("error") or {}).get("code") or str(status)}
    ranking = answer["ranking"]
    named = answer["segment"]
    return {"id": id, "named": named, "pick": ranking[0]["segment"] if named is None else named,
            "found": answer.get("found"), "shortlist": answer.get("shortlist")}


def ask(doc, questions, url, kept, save):
    """Every question of `questions` whose answer `kept` does not hold."""
    from accept22 import post

    for batch in requests_of([q for q in questions if q["id"] not in kept]):
        body = {"state": doc["states"][batch[0]["state"]],
                "questions": {q["id"]: {**QUESTION, "instructions": q["instruction"]} for q in batch}}
        status, payload, ms = post(url, body, 900)
        for q in batch:
            kept[q["id"]] = {**row_of(status, payload, q["id"]), "ms": ms / len(batch)}
        save()


def served(exe, args, flags, log):
    """A server of `exe` started with `flags`, its URL answering."""
    config = os.path.join(args.out, "empty.yaml")
    with open(config, "w", encoding="utf-8") as f:
        f.write("{}\n")
    command = [exe, "--server-bind", args.bind, "--model-artifact", args.artifact, "--config", config, *shlex.split(flags)]
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(600):
        time.sleep(1)
        if process.poll() is not None:
            raise SystemExit(f"{exe} ended while it loaded: {log.name}")
        try:
            urllib.request.urlopen(f"http://{args.bind}/v1/models", timeout=5)
            return process
        except OSError:
            pass
    process.kill()
    raise SystemExit(f"{exe} did not answer in 600 s: {log.name}")


def answers_path(out, which, file, build):
    return os.path.join(out, f"{which}-{file}-{build}.json")


def run(args):
    doc = read(args.set)
    questions = asked_of(args.file, doc)
    for build, exe in (("before", args.before), ("new", args.new)):
        if exe is None:
            continue
        path = answers_path(args.out, doc["which"], args.file, build)
        saved = read(path) if os.path.exists(path) else {"answers": {}}
        if any(saved.get(key, sha256(file)) != sha256(file) for key, file in (("set_sha256", args.set), ("exe_sha256", exe))):
            raise SystemExit(f"{path}: answers of another set or build: move them away first")
        kept = saved["answers"]
        if len(kept) == len(questions):
            continue
        watts = subprocess.run(["nvidia-smi", "--query-gpu=power.limit", "--format=csv,noheader"], capture_output=True, text=True)
        flags = f"{args.server} {args.server_new}" if build == "new" else args.server
        about = {"set_sha256": sha256(args.set), "exe_sha256": sha256(exe), "server": flags, "power_limit": watts.stdout.strip()}

        def save():
            write(path, {**about, "answers": kept})
        began = time.time()
        with open(path[:-5] + ".log", "a", encoding="utf-8") as log:
            process = served(exe, args, flags, log)
            try:
                loaded = time.time()
                ask(doc, questions, f"http://{args.bind}", kept, save)
            finally:
                process.kill()
                process.wait()
        print(f"{args.file} {build}: {len(kept)} answers, load {loaded - began:.0f} s, asked {time.time() - loaded:.0f} s, {about['power_limit']}")


# ── the judge ─────────────────────────────────────────────────────────────

def over(n, net, lost, gained):
    """The chance that `n` questions, each lost with chance `lost` and gained
    with chance `gained`, lose more than `net` of them on balance."""
    chance = [1.0]
    for _ in range(n):
        longer = [0.0] * (len(chance) + 2)
        for i, p in enumerate(chance):
            longer[i] += p * gained
            longer[i + 1] += p * (1 - lost - gained)
            longer[i + 2] += p * lost
        chance = longer
    return sum(chance[n + net + 1:])


@functools.cache
def allowed(n):
    """The most questions of `n` a build may lose on balance to the one before."""
    return next(net for net in range(n + 1) if over(n, net, FLIPS, FLIPS) <= BY_CHANCE)


def picked(q, a):
    return a.get("pick") in q["targets"]


def right(q, a):
    return a.get("named") in q["targets"]


def flagged(q, a):
    return "refused" not in a and a["named"] is None


def others(*variants):
    """The questions of the pool of logs that ask for no id."""
    return lambda q: q["set"] in ("logs", "real") and q["variant"] in variants


def bars_of(file, questions, before, new):
    """Every registered bar of `file`: what the new build's answers give,
    beside the build before's."""
    out = []

    def reached(rows, answers, hit, share):
        return sum(hit(q, answers[q["id"]]) for q in rows) >= math.ceil(share * len(rows) - 1e-9)

    def as_before(rows, hit):
        return sum(hit(q, before[q["id"]]) - hit(q, new[q["id"]]) for q in rows) <= allowed(len(rows))

    def bar(name, rows, hit, holds, needs, was=None, also=None):
        """`holds(hit)` over `rows`, the build before's own `was` where they
        differ; `also` says a floor missed was missed before too."""
        if not rows:
            raise SystemExit(f"{file}: no question for the bar '{name}', which would hold nothing")
        was = rows if was is None else was
        state = "holds" if holds(hit) else "under before too" if also and also() else "misses"
        # Missed by the pick, or by `found` over a pick that would hold it? A
        # refusal has neither.
        served = not any("refused" in new[q["id"]] for q in rows)
        out.append({"bar": name, "state": state, "needs": needs, "on_found": served and (hit is flagged or holds(picked)),
                    "hits": sum(hit(q, new[q["id"]]) for q in rows), "n": len(rows),
                    "before": sum(hit(q, before[q["id"]]) for q in was), "before_n": len(was)})

    def rate(name, keep, hit, share):
        rows = [q for q in questions if keep(q)]
        bar(name, rows, hit, lambda hit: reached(rows, new, hit, share), f"{share:.0%}")

    def paired(name, keep, hit):
        rows = [q for q in questions if keep(q)]
        bar(name, rows, hit, lambda hit: as_before(rows, hit), f"at most {allowed(len(rows))} lost net")

    def floor(name, keep, hit, share, given=lambda q, a: True):
        """Over the questions `given` says of each build's own answers."""
        rows, was = ([q for q in questions if keep(q) and given(q, answers[q["id"]])] for answers in (new, before))
        both = [q for q in rows if q in was]
        bar(name, rows, hit, lambda hit: reached(rows, new, hit, share), f"{share:.0%}", was,
            lambda: not reached(was, before, hit, share) and as_before(both, hit))

    rate("ids right", lambda q: q["set"] == "ids" and q["variant"] == "present", right, IDS_RIGHT)
    rate("ids in sequence right", lambda q: q["ids"] == "sequence" and q["variant"] == "present", right, SEQUENCE_RIGHT)
    rate("ids absent flagged", lambda q: q["set"] == "ids" and q["variant"] == "absent", flagged, IDS_FLAGGED)
    paired("other logs right", others("present"), right)
    paired("other logs absent flagged", others(*FLOORS[file]), flagged)
    floor("other logs right picks kept", others("present"), right, R.KEPT_RATE, picked)
    for variant, share in FLOORS[file].items():
        floor(f"other logs {variant} flagged", others(variant), flagged, share)
    return out


def verdict(bars):
    missed = [b for b in bars if b["state"] == "misses"]
    if missed:
        return "found alone misses" if all(b["on_found"] for b in missed) else "misses"
    return "holds" if all(b["state"] == "holds" for b in bars) else "holds, under a floor the build before misses too"


def judge(args):
    doc = read(args.set)
    for file in FLOORS:
        paths = [answers_path(args.out, doc["which"], file, build) for build in ("before", "new")]
        if not all(map(os.path.exists, paths)):
            print(f"{file}: not asked of both builds")
            continue
        questions, both = asked_of(file, doc), [read(path) for path in paths]
        for kept, path in zip(both, paths):
            if kept["set_sha256"] != sha256(args.set) or any(q["id"] not in kept["answers"] for q in questions):
                raise SystemExit(f"{path}: not every answer of this set")
        before, new = (kept["answers"] for kept in both)
        bars = bars_of(file, questions, before, new)
        print(f"{file}: {verdict(bars)}")
        for b in bars:
            print(f"  {b['state'].upper() if b['state'] != 'holds' else 'holds'} {b['bar']}: {b['hits']}/{b['n']}, "
                  f"needs {b['needs']}; before {b['before']}/{b['before_n']}")
        print("  its parts, not judged:")
        for part, rows in parts(questions).items():
            hits = (("right", right), ("picked right", picked)) if part.endswith("present") else (("flagged", flagged),)
            print(f"    {part}: " + ", ".join(
                f"{name} {sum(hit(q, new[q['id']]) for q in rows)}/{len(rows)} (before {sum(hit(q, before[q['id']]) for q in rows)}, "
                f"{sum(hit(q, before[q['id']]) and not hit(q, new[q['id']]) for q in rows)} lost)" for name, hit in hits))
        for build, answers in (("before", before), ("new", new)):
            refused = [a["refused"] for a in answers.values() if "refused" in a]
            if refused:
                print(f"  {build}: {len(refused)} refused: {sorted(set(refused))}")


def parts(questions):
    """The questions by the set and the variant they are of."""
    out = {}
    for q in questions:
        out.setdefault(f"{q['set']} {q['variant']}", []).append(q)
    return out


# ── a new cut on `found` ──────────────────────────────────────────────────

def refit(file, questions, answers):
    """The cut on `found` the calibration answers of the new rows give: the
    one that keeps every right pick (`found_rules.keep_all_cut`, as the
    Qwen4-35B-A3B files' logs are served) where it flags every kind of absent
    question at its floor; else the smallest that flags them so, where it
    keeps the served share of the right picks, of the ids' and of the other
    logs'; else none."""
    present, absent = {}, {}
    rates = {"ids absent": IDS_FLAGGED, **{f"other logs {variant}": rate for variant, rate in FLOORS[file].items()}}
    for q in questions:
        a, pool = answers[q["id"]], "ids" if q["set"] == "ids" else "other logs"
        if a.get("found") is None:
            continue
        if q["variant"] != "present":
            absent.setdefault(f"{pool} {q['variant']}", []).append(a["found"])
        elif picked(q, a):
            present.setdefault(pool, []).append(a["found"])
    every = [v for values in present.values() for v in values]
    all_kept, lowest = R.keep_all_cut(every, absent), R.choose_cut(every, absent, rates)[0]

    def figures(cut):
        return {"cut": cut, "kept": {k: [sum(v >= cut for v in vs), len(vs)] for k, vs in present.items()},
                "flagged": {k: [sum(v < cut for v in vs), len(vs)] for k, vs in absent.items()}}

    def holds(cut):
        return (all(sum(v >= cut for v in vs) >= math.ceil(R.KEPT_RATE * len(vs) - 1e-9) for vs in present.values())
                and all(sum(v < cut for v in vs) >= math.ceil(rates[k] * len(vs) - 1e-9) for k, vs in absent.items()))
    chosen = next((cut for cut in (all_kept, lowest) if holds(cut)), None)
    return {"chosen": chosen, "keeps_every_right_pick": figures(all_kept), "flags_at_the_floors": figures(lowest)}


# ── the command ───────────────────────────────────────────────────────────

def read(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write(path, doc):
    with open(path + ".part", "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, ensure_ascii=False)
    os.replace(path + ".part", path)


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sets")
    s.add_argument("which", choices=tuple(SETS))
    s.add_argument("--real", required=True, help="a manifest of `r3set.py build`, of the set's own seed")
    r = sub.add_parser("run")
    r.add_argument("--artifact", required=True)
    r.add_argument("--before", help="the build before the change; not asked where left out")
    r.add_argument("--new", required=True)
    r.add_argument("--bind", default="127.0.0.1:8131")
    r.add_argument("--server", default="", help="both servers' other flags, one string")
    r.add_argument("--server-new", default="", help="the new build's alone")
    j = sub.add_parser("judge")
    f = sub.add_parser("refit")
    for one in (r, j, f):
        one.add_argument("set")
    for one in (r, f):
        one.add_argument("--file", choices=tuple(FLOORS), required=True)
    for one in (s, r, j, f):
        one.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.command == "sets":
        doc, path = make(args.which, read(args.real)), os.path.join(args.out, f"{args.which}.json")
        write(path, doc)
        for file in FLOORS:
            asked = asked_of(file, doc)
            print(file, len(asked), {part: len(rows) for part, rows in parts(asked).items()})
            for pool, variants in (("right", ("present",)), ("absent flagged", tuple(FLOORS[file]))):
                n = sum(map(others(*variants), asked))
                print(f"  other logs {pool}: at most {allowed(n)} of {n} lost net; a change that does nothing misses it "
                      f"{over(n, allowed(n), FLIPS, FLIPS):.1%} of the time, a loss of five points is caught "
                      f"{over(n, allowed(n), FLIPS + 0.05, FLIPS):.1%} ({over(n, allowed(n), 0.05, 0):.1%} where nothing is flipped beside it)")
        print(path, "sha256", sha256(path))
    elif args.command == "refit":
        doc = read(args.set)
        kept = read(answers_path(args.out, doc["which"], args.file, "new"))
        print(json.dumps(refit(args.file, asked_of(args.file, doc), kept["answers"]), indent=1))
    else:
        {"run": run, "judge": judge}[args.command](args)


if __name__ == "__main__":
    main()
