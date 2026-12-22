"""GitHub #1009: how often a `locate` answered by a labelled `choice` over
every segment is right, by the number of segments it chooses among, on the
sets the 27B's `locate` was admitted on -- set F (spec 18 phase B, and spec
22's rule 11), R3, P3 with its absent questions, and J3 (spec 22) -- judged
by spec 22's scoring against its floors (rules 1, 4-8 and 11). The finding
(`docs/findings/2026-12-22-qwen4-35b-a3b-locate-by-labelled-choice.md`)
states the floors and the rule before any figure.

**The ladder.** A rung is a number of candidates `n`: the segments a
`locate` by `choice` labels -- the target's lines or elements with content,
and for prose not its `# ` titles. At each rung every question whose state
holds at least `n` candidates is asked over a **window** of `n` consecutive
candidates of its state, cut so that it holds the question's target at a
position drawn uniformly (a target drawn among a prose question's gold
sentences), or, for an absent question, around a candidate drawn uniformly
-- around the removed line for R3's `removed` questions, at the position its
present twin's window put the target. The draws are seeded per question and
rung. A window of text runs from the first line with content after the
previous candidate (a prose paragraph's title with it) to its last
candidate; a window of an array is its `n` elements.

The request is what a caller sends: the window as the `state` and one
`locate` with the instruction as written, no other field.

    python choice_ladder.py build --sets F=<F>/manifest.json R3=<R3>/manifest.json \\
        P3=<P3>/manifest.json P3abs=<P3abs>/manifest.json J3=<J3>/manifest.json --out <ladder>
    (qwen4_locate_choice_ladder_gpu.rs, on branch prototype/997-1009-choice-unserved, asks <ladder>/rung-<n>.jsonl,
     writing <answers>/rung-<n>.answers.jsonl)
    python choice_ladder.py judge --ladder <ladder> --answers <answers> --out <judge.json>

Each rung is judged alone; the rungs are asked from the smallest up and the
first rung that fails ends the climb, since the limit is the largest rung
at which every rung up to it holds.
"""

import argparse
import bisect
import hashlib
import json
import os
import random
import statistics

SEED = 1009
RUNGS = [4, 8, 16, 32, 64, 128, 256, 623]
FOUND = 0.5
# A rule is judged at a rung only on at least this many questions.
LEAST = 10
# The fork: a limit under this many segments is no useful `locate` -- the
# 27B's shortlist already hands its last `choice` sixteen candidates.
USEFUL = 16

# Spec 22's rules as this ladder judges them: (name, set, which rows, the
# measure, the floor). "right": names a target and keeps `found` >= 0.5;
# "kept": of the present questions whose pick is a target, `found` >= 0.5;
# "flagged": an absent question's `found` < 0.5.
RULES = [
    ("1 logs: R3 right", "R3", "present", "right", 0.85),
    ("4 prose: P3 right", "P3", "present", "right", 0.85),
    ("5 records: J3 right", "J3", "present", "right", 0.90),
    ("6 logs: R3 kept", "R3", "present", "kept", 0.95),
    ("6 logs: R3 target-removed flagged", "R3", "removed", "flagged", 0.60),
    ("6 logs: R3 authored flagged", "R3", "authored", "flagged", 0.65),
    ("7 prose: P3 kept", "P3", "present", "kept", 0.95),
    ("7 prose: P3 gold-removed flagged", "P3abs", "deleted", "flagged", 0.50),
    ("7 prose: P3 other-window flagged", "P3abs", "cross", "flagged", 0.90),
    ("8 records: J3 kept", "J3", "present", "kept", 0.95),
    ("8 records: J3 absent flagged", "J3", "absent", "flagged", 0.90),
    ("11 F logs right", "F/logs", "present", "right", 39 / 43),
    ("11 F records right", "F/records", "present", "right", 44 / 46),
    ("11 F prose right", "F/prose", "present", "right", 56 / 67),
]


def family_of(set_name, q):
    if set_name == "R3":
        return "logs"
    if set_name in ("P3", "P3abs"):
        return "prose"
    if set_name == "J3":
        return "records"
    return q["family"]


def variant_of(set_name, q):
    """`present`, or the kind of absent question the rules tell apart."""
    if not q.get("absent"):
        return "present"
    if set_name in ("R3", "P3abs"):
        return q["variant"]
    return "absent"


def state_of(set_name, q, manifest):
    if set_name == "R3":
        lines = manifest["windows"][q["window"]]
        if q.get("remove") is not None:
            lines = lines[:q["remove"]] + lines[q["remove"] + 1:]
        return "\n".join(lines)
    return q["state"]


def segments_of(state):
    """The state's segments as the server cuts them: a string's lines, an
    array's elements."""
    return state.split("\n") if isinstance(state, str) else list(state)


def candidates_of(segments, prose):
    """The segments a `choice` labels: those with content
    (`crate::locate::content_flags`), and for prose not a `# ` title."""
    out = []
    for i, s in enumerate(segments):
        if isinstance(s, str):
            if not s.strip() or (prose and s.startswith("# ")):
                continue
        out.append(i)
    return out


def window(segments, text, candidates, n, anchor, position):
    """The window of `n` candidates holding candidate `anchor` (an index into
    `candidates`) at `position`, moved in where the state's edges cut it:
    (state, first segment, last segment). A text's window starts at the
    first line with content after the previous candidate."""
    s = max(0, min(anchor - position, len(candidates) - n))
    first, last = candidates[s], candidates[s + n - 1]
    if not text:
        return segments[first:last + 1], first, last
    lo = candidates[s - 1] + 1 if s > 0 else 0
    while lo < first and not segments[lo].strip():
        lo += 1
    return "\n".join(segments[lo:last + 1]), lo, last


def cut(set_name, q, state, n, seed=SEED):
    """One question at rung `n`: (state, targets in the window) or `None`
    where its state holds fewer than `n` candidates."""
    segments = segments_of(state)
    prose = family_of(set_name, q) == "prose"
    candidates = candidates_of(segments, prose)
    if len(candidates) < n:
        return None
    base = q["id"].split("~")[0]
    rng = random.Random(f"{seed}:{set_name}:{base}:{n}")
    position = rng.randrange(n)
    targets = [t for t in q.get("targets") or [] if t in set(candidates)]
    if targets:
        anchor = candidates.index(rng.choice(targets))
    elif q.get("remove") is not None:
        anchor = min(bisect.bisect_left(candidates, q["remove"]), len(candidates) - 1)
    else:
        anchor = rng.randrange(len(candidates))
    windowed, lo, last = window(segments, isinstance(state, str), candidates, n, anchor, position)
    local = [t - lo for t in targets if lo <= t <= last]
    return windowed, local


def build(args):
    os.makedirs(args.out, exist_ok=True)
    sets = dict(spec.split("=", 1) for spec in args.sets)
    rungs = args.rungs
    out = {n: [] for n in rungs}
    hashes = {}
    for set_name, path in sets.items():
        with open(path, encoding="utf-8") as f:
            text = f.read()
        hashes[set_name] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        manifest = json.loads(text)
        for q in manifest["questions"]:
            state = state_of(set_name, q, manifest)
            family = family_of(set_name, q)
            sub = f"F/{family}" if set_name == "F" else set_name
            for n in rungs:
                cutting = cut(set_name, q, state, n)
                if cutting is None:
                    continue
                windowed, local = cutting
                key = f"{set_name}/{q['id']}"
                body = {"state": windowed, "questions": {key: {"type": "locate", "instructions": q["instruction"]}}}
                out[n].append({"key": key, "set": sub, "family": family, "variant": variant_of(set_name, q),
                               "split": q.get("split") or q.get("kind"), "rung": n, "targets": local,
                               "body": json.dumps(body, ensure_ascii=False)})
    for n in rungs:
        with open(os.path.join(args.out, f"rung-{n}.jsonl"), "w", encoding="utf-8", newline="\n") as f:
            for row in out[n]:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {"seed": SEED, "rungs": rungs, "sets": hashes,
               "questions": {n: len(out[n]) for n in rungs}}
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary["questions"]))


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def score(question, reply):
    """What one reply says of its question: right, the pick a target,
    `found`, flagged; an error is no answer."""
    answer = reply.get("answer") if reply and reply.get("status") == 200 else None
    if not answer or answer.get("type") != "locate":
        return {"answered": False, "right": False, "pick": False, "found": None, "flagged": False}
    found = answer.get("found")
    ranking = answer.get("ranking") or []
    pick = answer.get("segment")
    if pick is None and ranking:
        pick = ranking[0]["segment"]
    targets = question["targets"]
    pick_right = pick in targets
    kept = found is None or found >= FOUND
    return {"answered": True, "right": pick_right and kept and answer.get("segment") is not None, "pick": pick_right,
            "found": found, "flagged": found is not None and found < FOUND, "kind": answer.get("kind")}


def judge_rung(questions, replies):
    by_key = {r["key"]: r for r in replies}
    scored = [(q, score(q, by_key.get(q["key"]))) for q in questions]
    rules = []
    for name, set_name, variant, measure, floor in RULES:
        rows = [(q, s) for q, s in scored if q["set"] == set_name and q["variant"] == variant]
        if measure == "kept":
            rows = [(q, s) for q, s in rows if s["pick"]]
            hits = sum(1 for _, s in rows if s["found"] is None or s["found"] >= FOUND)
        else:
            hits = sum(1 for _, s in rows if s[measure])
        judged = len(rows) >= LEAST
        rules.append({"rule": name, "hits": hits, "of": len(rows), "floor": floor, "judged": judged,
                      "pass": (not judged) or hits >= floor * len(rows) - 1e-9})
    sets = {}
    for q, s in scored:
        entry = sets.setdefault(f"{q['set']} {q['variant']}", {"of": 0, "right": 0, "pick": 0, "flagged": 0, "unanswered": 0})
        entry["of"] += 1
        entry["right"] += s["right"]
        entry["pick"] += s["pick"]
        entry["flagged"] += s["flagged"]
        entry["unanswered"] += not s["answered"]
    kinds = {}
    for q, s in scored:
        if s["answered"]:
            kinds.setdefault(q["family"], {}).setdefault(s["kind"], 0)
            kinds[q["family"]][s["kind"]] += 1
    ms = [r["ms"] for r in replies if "ms" in r]
    tokens = [r["input_tokens"] for r in replies if r.get("input_tokens")]
    return {"pass": all(r["pass"] for r in rules), "rules": rules, "sets": sets, "kinds": kinds,
            "asked": len(questions), "answered": sum(1 for _, s in scored if s["answered"]),
            "median_ms": statistics.median(ms) if ms else None,
            "median_input_tokens": statistics.median(tokens) if tokens else None}


def limit(rungs):
    """The largest rung at which every rung asked up to it passes; `None`
    when the smallest fails. `rungs` is {n: judged}, the rungs asked."""
    supported = None
    for n in sorted(rungs):
        if not rungs[n]["pass"]:
            break
        supported = n
    return supported


def judge(args):
    rungs = {}
    for name in sorted(os.listdir(args.answers)):
        if not (name.startswith("rung-") and name.endswith(".answers.jsonl")):
            continue
        n = int(name[len("rung-"):-len(".answers.jsonl")])
        questions = read_jsonl(os.path.join(args.ladder, f"rung-{n}.jsonl"))
        replies = read_jsonl(os.path.join(args.answers, name))
        if len(replies) < len(questions):
            print(f"rung {n}: {len(replies)} of {len(questions)} answered, not judged")
            continue
        rungs[n] = judge_rung(questions, replies)
    supported = limit(rungs)
    report = {"rungs": rungs, "limit": supported, "useful": supported is not None and supported >= USEFUL}
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=1)
    for n in sorted(rungs):
        r = rungs[n]
        print(f"rung {n}: {'pass' if r['pass'] else 'FAIL'}  ({r['answered']}/{r['asked']} answered, "
              f"median {r['median_ms']} ms, {r['median_input_tokens']} tokens)")
        for rule in r["rules"]:
            mark = "  " if not rule["judged"] else ("ok" if rule["pass"] else "NO")
            print(f"   {mark} {rule['rule']:36s} {rule['hits']}/{rule['of']}  floor {rule['floor']:.3f}")
    print(f"limit: {supported}  useful (>= {USEFUL}): {report['useful']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--sets", nargs="+", required=True, help="NAME=manifest.json, NAME one of F R3 P3 P3abs J3")
    b.add_argument("--rungs", nargs="+", type=int, default=RUNGS)
    b.add_argument("--out", required=True)
    j = sub.add_parser("judge")
    j.add_argument("--ladder", required=True)
    j.add_argument("--answers", required=True)
    j.add_argument("--out", required=True)
    args = parser.parse_args()
    {"build": build, "judge": judge}[args.command](args)


if __name__ == "__main__":
    main()
