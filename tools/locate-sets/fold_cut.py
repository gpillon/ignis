"""GitHub #1031: a folded log's rows with their ids whole, judged against the
build before it on the same fresh questions.

  python fold_cut.py sets fresh --real <manifest.json> --out DIR
  python fold_cut.py run DIR/fresh.json --file 27b --artifact PATH --today EXE --new EXE --out DIR
  python fold_cut.py judge DIR/fresh.json --out DIR
  python fold_cut.py refit DIR/calibration.json --file trellis --out DIR

**The sets** (`make`), each kept as its states and its questions:

- `ids`: `id_lookups.py`'s logs, four questions each whose id one line holds
  and one whose id no line does;
- `logs`: `locate_found.log_hosts`' synthetic logs, as `qwen4_fresh_set.py
  --kinds logs` makes them. No asked line of theirs is in a template of more
  than sixteen rows, so the cut cannot move which row the heads keep of it;
- `real`: a manifest of `r3set.py build` over windows of real logs, whose
  asked lines are often in one. Every second question's removed twin is kept.

`fresh` is the set of the verdict. `calibration` holds seeds a verdict has
read, for a new `found` cut only, and `second` seeds of its own for the one
run that judges such a cut. A verdict is never read twice on one set.

**`run`** starts each build's server in turn on one file and asks what
`asked_of` says of that file, eight questions a request, resumed after a
crash. `--server` is both servers' other flags, `--server-new` the new one's
alone (a new `found` cut's).

**The bars** (`bars_of`), per file, registered before any run:

- ids: right on 90% of the questions whose id is in the log and on 85% of
  those in sequence; 75% of the absent ids flagged;
- `logs` and `real`: right not under the build before by more than two points;
  `found` keeping 95% of the right picks; absent questions flagged at the rate
  the file is served at (`FLOORS`). A rate the build before misses too on
  these questions says nothing of the change: such a bar is read against that
  build instead, by the same two points.

**The verdict** of a file: `holds`; `found alone misses`, when every bar
missed is on what `found` keeps or flags, or is held by the picks before
`found`; or `misses`. `refit` answers the second: the cut on `found` that the
calibration set, read again through the new rows, gives (`refit`), or that no
cut holds the bars there. It is then served and judged once, on `second`.
"""
import argparse
import dataclasses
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


SETS = {
    "fresh": Seeds(range(2031, 2035), 20261257),
    # The diagnosis's (GitHub #1031) and GitHub #1019's long logs, read before.
    "calibration": Seeds(range(1031, 1035), 20261230),
    "second": Seeds(range(3031, 3035), 20261258),
}

# The floors each file's folded logs are served at, by kind of absent question.
FLOORS = {
    "27b": {"removed": 0.60, "authored": 0.65},
    "trellis": {"removed": 0.80, "authored": 0.75},
    "nvfp4": {"removed": 0.80, "authored": 0.75},
}
IDS_RIGHT, SEQUENCE_RIGHT, IDS_FLAGGED, KEPT = 0.90, 0.85, 0.75, 0.95
POINTS = 0.02
A_REQUEST = 8
REAL_TIER = 100_000
QUESTION = {"type": "locate", "kind": "log", "compression": "template_fold"}


# ── the sets ──────────────────────────────────────────────────────────────

def make(which, real=None):
    """The set `which` with the `real` manifest's questions, if any."""
    import locate_found

    seeds, states, index, questions = SETS[which], [], {}, []

    def add(part, id, state, variant, instruction, targets, ids=None):
        at = index.setdefault(state, len(states))
        if at == len(states):
            states.append(state)
        questions.append({"set": part, "id": id, "state": at, "variant": variant, "ids": ids,
                          "instruction": instruction, "targets": targets})

    for kind in id_lookups.IDS:
        for rows in id_lookups.ROWS:
            for seed in seeds.ids:
                one = id_lookups.log(seed, rows, kind, questions=4, absent=1)
                for q in one["questions"]:
                    here = q["target"] is not None
                    add("ids", q["id"], "\n".join(one["lines"]), "present" if here else "absent", q["instructions"],
                        [q["target"]] if here else [], kind)
    for q in locate_found.log_hosts(seeds.logs, sorted(HOSTS), HOSTS, 6, 2):
        add("logs", q["id"], q["state"], q["variant"], q["instruction"], q["targets"])
    removed = 0
    for q in real["questions"] if real else ():
        if q["tier"] > REAL_TIER:
            continue
        lines = real["windows"][q["window"]]
        if q["variant"] == "removed":
            removed += 1
            if removed % 2 == 0:
                continue
            lines = lines[:q["remove"]] + lines[q["remove"] + 1:]
        add("real", q["id"], "\n".join(lines), q["variant"], q["instruction"], q["targets"])
    return {"which": which, "states": states, "questions": questions}


def asked_of(file, doc):
    """The questions put to `file`: its ids; the 27B's real logs, with their
    removed twins; and on the Qwen4-35B-A3B files, whose floors were read on
    them, the synthetic logs, with the real ones and no removed twin of those.
    A set with no real logs asks the 27B the synthetic ones."""
    real = any(q["set"] == "real" for q in doc["questions"])

    def asked(q):
        if file == "27b":
            return q["set"] != "logs" or not real
        return (q["set"], q["variant"]) != ("real", "removed")
    return [q for q in doc["questions"] if asked(q)]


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
    for build, exe in (("today", args.today), ("new", args.new)):
        if exe is None:
            continue
        path = answers_path(args.out, doc["which"], args.file, build)
        before = read(path) if os.path.exists(path) else {"answers": {}}
        if any(before.get(key, sha256(file)) != sha256(file) for key, file in (("set_sha256", args.set), ("exe_sha256", exe))):
            raise SystemExit(f"{path}: answers of another set or build: move them away first")
        kept = before["answers"]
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

def tally(questions, answers, keep, hit):
    """(hits, questions) of the questions `keep` takes."""
    rows = [(q, answers[q["id"]]) for q in questions if keep(q)]
    return sum(hit(q, a) for q, a in rows), len(rows)


def picked(q, a):
    return a.get("pick") in q["targets"]


def right(q, a):
    return a.get("named") in q["targets"]


def flagged(q, a):
    return "refused" not in a and a["named"] is None


def bars_of(file, questions, today, new):
    """Every registered bar of `file`: what the new build's answers give,
    beside the build before's."""
    out = []

    def bar(name, keep, hit, rate, *, on_found=False, paired=False):
        (mine, n), (theirs, before) = tally(questions, new, keep, hit), tally(questions, today, keep, hit)
        if not n:
            return
        out.append({"bar": name, "hits": mine, "n": n, "rate": rate, "today": theirs, "today_n": before,
                    "on_found": on_found, **held(mine, n, theirs, before, rate, paired)})
        if hit is right and not out[-1]["pass"]:
            # Missed by the pick, or by `found` over a pick that would hold it?
            (mine, _), (theirs, _) = tally(questions, new, keep, picked), tally(questions, today, keep, right)
            out[-1]["on_found"] = held(mine, n, theirs, before, rate, paired)["pass"]

    def present(part, ids=None):
        return lambda q: q["set"] == part and q["variant"] == "present" and ids in (None, q["ids"])

    bar("ids right", present("ids"), right, IDS_RIGHT)
    bar("ids in sequence right", present("ids", "sequence"), right, SEQUENCE_RIGHT)
    bar("ids absent flagged", lambda q: q["set"] == "ids" and q["variant"] == "absent", flagged, IDS_FLAGGED, on_found=True)
    for part in ("logs", "real"):
        bar(f"{part} right", present(part), right, None, paired=True)
        # Of each build's own right picks, so over two counts.
        kept = [tally([q for q in questions if picked(q, answers[q["id"]])], answers, present(part), right) for answers in (new, today)]
        if kept[0][1]:
            (mine, n), (theirs, before) = kept
            out.append({"bar": f"{part} right picks kept", "hits": mine, "n": n, "rate": KEPT, "today": theirs, "today_n": before,
                        "on_found": True, **held(mine, n, theirs, before, KEPT, True)})
        for variant, rate in FLOORS[file].items():
            bar(f"{part} {variant} flagged", lambda q: (q["set"], q["variant"]) == (part, variant), flagged, rate,
                on_found=True, paired=True)
    return out


def held(mine, n, theirs, before, rate, paired):
    """Whether `mine` of `n` holds `rate`; `paired`, a bar with no rate of its
    own, or whose rate the build before misses on these questions, is held at
    `POINTS` under that build."""
    if paired and (rate is None or theirs < rate * before - 1e-9):
        return {"pass": not before or mine / n >= theirs / before - POINTS - 1e-9, "against": "today"}
    return {"pass": mine >= rate * n - 1e-9, "against": "rate"}


def verdict(bars):
    missed = [b for b in bars if not b["pass"]]
    return "holds" if not missed else "found alone misses" if all(b["on_found"] for b in missed) else "misses"


def judge(args):
    doc = read(args.set)
    for file in FLOORS:
        paths = [answers_path(args.out, doc["which"], file, build) for build in ("today", "new")]
        if not all(map(os.path.exists, paths)):
            print(f"{file}: not asked of both builds")
            continue
        questions, both = asked_of(file, doc), [read(path) for path in paths]
        for kept, path in zip(both, paths):
            if kept["set_sha256"] != sha256(args.set) or any(q["id"] not in kept["answers"] for q in questions):
                raise SystemExit(f"{path}: not every answer of this set")
        today, new = (kept["answers"] for kept in both)
        bars = bars_of(file, questions, today, new)
        print(f"{file}: {verdict(bars)}")
        for b in bars:
            need = f"today's {b['today']}/{b['today_n']} less two points" if b["against"] == "today" else f"{b['rate']:.0%}"
            print(f"  {'holds ' if b['pass'] else 'MISSES'} {b['bar']}: {b['hits']}/{b['n']}, needs {need}; today {b['today']}/{b['today_n']}")
        for part in ("ids", "logs", "real"):
            asked = [q for q in questions if q["set"] == part and q["variant"] == "present"]
            gained = sum(right(q, new[q["id"]]) and not right(q, today[q["id"]]) for q in asked)
            lost = sum(right(q, today[q["id"]]) and not right(q, new[q["id"]]) for q in asked)
            if asked:
                print(f"  {part}: of {len(asked)} present, {gained} right only on the new build, {lost} only on today's")
        for build, answers in (("today", today), ("new", new)):
            refused = [a["refused"] for a in answers.values() if "refused" in a]
            if refused:
                print(f"  {build}: {len(refused)} refused: {sorted(set(refused))}")


# ── a new cut on `found` ──────────────────────────────────────────────────

def refit(file, questions, answers):
    """The cut on `found` the calibration answers of the new rows give: the
    one that keeps every right pick (`found_rules.keep_all_cut`, as the
    Qwen4-35B-A3B files' logs are served) where it flags every kind of absent
    question at its floor; else the smallest that flags them so, where it
    keeps `KEPT` of each set's right picks; else none."""
    present, absent, rates = {}, {}, {}
    for q in questions:
        a = answers[q["id"]]
        if a.get("found") is None:
            continue
        if q["variant"] == "present":
            if picked(q, a):
                present.setdefault(q["set"], []).append(a["found"])
        else:
            kind = (q["set"], q["variant"])
            absent.setdefault(kind, []).append(a["found"])
            rates[kind] = IDS_FLAGGED if q["set"] == "ids" else FLOORS[file][q["variant"]]
    every = [v for values in present.values() for v in values]
    all_kept, lowest = R.keep_all_cut(every, absent), R.choose_cut(every, absent, rates)[0]

    def figures(cut):
        return {"cut": cut, "kept": {k: [sum(v >= cut for v in vs), len(vs)] for k, vs in present.items()},
                "flagged": {" ".join(k): [sum(v < cut for v in vs), len(vs)] for k, vs in absent.items()}}

    def holds(cut):
        return (all(sum(v >= cut for v in vs) >= math.ceil(KEPT * len(vs) - 1e-9) for vs in present.values())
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
    s.add_argument("--real", help="a manifest of `r3set.py build`")
    r = sub.add_parser("run")
    r.add_argument("--artifact", required=True)
    r.add_argument("--today", help="the build before the change; not asked where left out")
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
        doc, path = make(args.which, read(args.real) if args.real else None), os.path.join(args.out, f"{args.which}.json")
        write(path, doc)
        for file in FLOORS:
            count = {}
            for q in asked_of(file, doc):
                count[f"{q['set']} {q['variant']}"] = count.get(f"{q['set']} {q['variant']}", 0) + 1
            print(file, sum(count.values()), count)
        print(path, "sha256", sha256(path))
    elif args.command == "refit":
        doc = read(args.set)
        kept = read(answers_path(args.out, doc["which"], args.file, "new"))
        print(json.dumps(refit(args.file, asked_of(args.file, doc), kept["answers"]), indent=1))
    else:
        {"run": run, "judge": judge}[args.command](args)


if __name__ == "__main__":
    main()
