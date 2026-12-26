"""GitHub #1031: how often a `locate` over a log keeps the line an exact id names.

A log whose lines of one template differ in an id, a user, an amount and a
time, and questions that name one line by its id: "Which line is the payment
request r4024?". Every target is in the log; no answer is "absent".

  python id_lookups.py write OUT            the set, one JSON file
  python id_lookups.py ask SET ARM OUT URL  its questions, eight a request
  python id_lookups.py judge SET ASKED...   the registered reading

`ask`'s arms: `fold` (the default), `none` (the log read whole), and the
fold's level-2 text sent as a log of its own and read whole, which is the
reading the fold's second level does, over five renders of a row: `cut` (the
fold's as this set was asked of it, the shared prefix and suffix cut wherever
the values stop agreeing), `full` (the slots' values with no shared prefix
cut), `last` (those, the id at the row's end), `lines` (the template's lines
as sent) and `whole` (the shared prefix cut at `=`, never inside a value;
added after the first four were read, and what the fold writes since).

`fold_cut.py` asks other seeds of it, with questions whose id no line holds.
"""
import json
import math
import os
import random
import sys
import urllib.request

import compress

SEEDS = range(1031, 1036)
ROWS = (30, 120, 480)
IDS = ("sequence", "digits", "hex")
QUESTIONS = 8
# What the shortlist's acceptance (set R3) kept of the targets whose template
# level 1 had right and whose template has more than sixteen rows.
RECORDED = (34, 37)
RENDERS = ("cut", "full", "last", "lines", "whole")


def ids_of(kind, n, rng):
    if kind == "sequence":
        first = rng.randrange(1000, 9000)
        return [f"r{first + i}" for i in range(n)]
    draw = (lambda: f"r{rng.randrange(10**5, 10**6)}") if kind == "digits" else (lambda: f"r{rng.randrange(16**8):08x}")
    out = []
    while len(out) < n:
        one = draw()
        if one not in out:
            out.append(one)
    return out


def log(seed, rows, kind, questions=QUESTIONS, absent=0):
    """One log and its questions: `rows` payments, a login or a ledger entry
    after every fourth; `questions` of them asked, and `absent` ids no line
    holds, drawn with the others (in sequence, a gap between the first and the
    last), whose `target` is None."""
    rng = random.Random(f"{seed}/{rows}/{kind}")
    ids, lines, targets, tick = ids_of(kind, rows + absent, rng), [], [], 0
    missing = [ids.pop(i) for i in sorted(rng.sample(range(1, rows + absent - 1), absent), reverse=True)] if absent else []
    def stamp():
        nonlocal tick
        tick += rng.randrange(1, 4)
        return f"2026-09-28T{9 + tick // 3600:02}:{tick // 60 % 60:02}:{tick % 60:02}Z"
    for i, one in enumerate(ids):
        targets.append(len(lines))
        lines.append(f"{stamp()} INFO payments request={one} user=u{rng.randrange(1, 100)} "
                     f"amount={rng.randrange(10, 100)}.{rng.randrange(100):02} status=200")
        if i % 8 == 3:
            lines.append(f"{stamp()} INFO auth login ok user=u{rng.randrange(1, 100)} session=s{900 + i}")
        if i % 8 == 7:
            lines.append(f"{stamp()} INFO ledger posted entry=e{300 + i} account=a{rng.randrange(1, 100)}")
    asked = sorted(rng.sample(range(rows), questions))
    name = f"{kind}-{rows}-{seed}"
    wording = "Which line is the payment request {}?".format
    return {"name": name, "ids": kind, "rows": rows, "lines": lines,
            "questions": [{"id": f"{name}-{i}", "row": i, "target": targets[i], "instructions": wording(ids[i])} for i in asked]
            + [{"id": f"{name}-absent{n}", "row": None, "target": None, "instructions": wording(one)} for n, one in enumerate(missing)]}


def make():
    return [log(seed, rows, kind) for kind in IDS for rows in ROWS for seed in SEEDS]


def payments(one):
    """The payments' template: the fold's lines and rows of it, each row one line."""
    folded = compress.fold(one["lines"], compress.SIM, values=True)
    at = next(k for k, c in enumerate(folded.clusters) if one["questions"][0]["target"] in c.members)
    texts, members = compress.level2(folded, at)
    assert all(len(m) == 1 for m in members) and len(texts) == one["rows"], one["name"]
    return texts, [one["lines"][m[0]] for m in members]


def affixes_off(column):
    """A slot's values with every character they all share at their start, and
    then at their end, cut; one that nothing would be left of stays whole."""
    pre = len(os.path.commonprefix(column))
    suf = len(os.path.commonprefix([value[pre:][::-1] for value in column]))
    return [value[pre:len(value) - suf] if len(value) > pre + suf else value for value in column]


def rendered(one, render):
    _, lines = payments(one)
    if render == "cut":
        slots = [affixes_off(column) for column in zip(*(line.split(" ")[3:6] for line in lines))]
        return [" | ".join(row) + f" @ {line.split(' ')[0]}" for line, row in zip(lines, zip(*slots))]
    if render == "lines":
        return lines
    out = []
    for line in lines:
        time, _, _, request, user, amount, _ = line.split(" ")
        values = [request, user, amount]
        if render == "whole":
            values = [v.split("=")[1] for v in values]
            out.append(" | ".join(values) + f" @ {time}")
            continue
        out.append(" | ".join(values) + f" @ {time}" if render == "full" else " | ".join([user, amount]) + f" @ {time} | {request}")
    return out


def body(one, arm):
    lines = rendered(one, arm) if arm in RENDERS else one["lines"]
    fields = {"kind": "log", "compression": "template_fold" if arm == "fold" else "none"}
    return {"state": "\n".join(lines),
            "questions": {q["id"]: {"type": "locate", "instructions": q["instructions"], **fields} for q in one["questions"]}}


def ask(logs, arm, url):
    out = {}
    for one in logs:
        request = urllib.request.Request(url + "/v1/decide", json.dumps(body(one, arm)).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=600) as reply:
            answers = json.load(reply)["answers"]
        for q in one["questions"]:
            out[q["id"]] = {**answers[q["id"]], "right": answers[q["id"]].get("segment") == q["row" if arm in RENDERS else "target"]}
    return {"arm": arm, "answers": out}


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return mid - half, mid + half


def verdict(k, n):
    """The registered reading of the fold's rate against R3's."""
    low, high = wilson(k, n)
    recorded = RECORDED[0] / RECORDED[1]
    return "worse than recorded" if high < recorded else "better than recorded" if low > recorded else "as recorded"


def judge(logs, asked):
    for one in asked:
        cells = {}
        for l in logs:
            for q in l["questions"]:
                a = one["answers"][q["id"]]
                for key in ("all", l["ids"], l["rows"], (l["ids"], l["rows"])):
                    cells.setdefault(key, []).append((a["right"], a.get("segment") is None))
        for key, got in cells.items():
            right, n = sum(r for r, _ in got), len(got)
            low, high = wilson(right, n)
            print(f"{one['arm']:6} {str(key):18} right {right}/{n} = {right / n:.3f} [{low:.3f}, {high:.3f}], named absent {sum(a for _, a in got)}")
        if one["arm"] == "fold":
            print("fold against R3's 34/37:", verdict(sum(a["right"] for a in one["answers"].values()), len(one["answers"])))


if __name__ == "__main__":
    command, *rest = sys.argv[1:]
    read = lambda path: json.load(open(path, encoding="utf-8"))
    if command == "write":
        json.dump(make(), open(rest[0], "w", encoding="utf-8", newline="\n"))
    elif command == "ask":
        json.dump(ask(read(rest[0]), rest[1], rest[3]), open(rest[2], "w", encoding="utf-8", newline="\n"))
    else:
        judge(read(rest[0]), [read(path) for path in rest[1:]])
