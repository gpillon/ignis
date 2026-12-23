"""GitHub #1019: Qwen4-35B-A3B's `locate` with a `found` rule measured on
this model, prose's last step and the records' narrowing chosen on the
sets the earlier studies read, then two arms judged on fresh sets: the
heads' **shortlist** and the labelled **`choice` alone** over every segment.

The finding registers every rule before the first run
(`docs/findings/2026-12-23-qwen4-35b-a3b-locate-with-a-found-rule-measured-on-it.md`);
the rules are `found_rules.py`'s, held by `test_found_rules.py`. This tool
does the I/O around them:

    sets       write the fresh sets and the calibration's new questions
    fold       a log's level-1 texts, as sets the harness dumps
    narrowing  choose the records' narrowing on the calibration features
    rank       features + heads (+ narrowing) -> each question's shortlist
    run        ask a running server every request the routes need, until
               none is missing (a fold's level 2 past 16 rows waits on a dump)
    calibrate  choose prose's last step, then each route's `found` and cut
    verdict    judge each kind, arm and route on the fresh sets
    climb      the labelled `choice` alone's next rung for each kind still holding

**Routes.** `shortlist/read` (the heads' first 16 of a log, records or
prose, read whole), `shortlist/fold` (a log folded: the end heads keep five
templates, a labelled `choice` picks one, past 16 rows the end heads keep
16 of its level 2, the last request over those rows' first lines),
`choice/read` (a window of `n` segments, every one labelled) and
`choice/fold` (every template labelled, then every row). Each route's last
request is asked as a caller would: the labelled text as the `state`, one
`choice` (`undetermined: off`) and, as a `found` candidate needs, that
`choice` with the "none" option, a log's yes/no, the `choice` under
`hidden`, and the yes/no on the picked segment.
"""

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
import urllib.error
import urllib.request

import numpy as np

import calibrate as C
import choice_ladder as L
import compress
import found_rules as R

NONE_LINE = "No line of the evidence answers the criterion"
NONE_SENTENCE = "No sentence of the evidence answers the criterion"
FOUND_QUESTION = "Is there a line in the evidence that answers this question: "
# The yes/no on the picked segment (`picked`), registered before the run.
PICKED_QUESTION = "Does the {unit} labelled {label} answer this question: {instruction}"
SHORTLIST_TEMPLATES = 5
SHORTLIST_LEN = 16
POINTER_SHARE = 0.05


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, value):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(value, f)


def digest(*parts):
    return hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()[:24]


def one_line(text):
    return text.replace("\n", " ")


# ---------------------------------------------------------------------------
# sets
# ---------------------------------------------------------------------------

def variant_of(q):
    """`present`, or the kind of absent question the floors tell apart."""
    if not q.get("absent"):
        return "present"
    if q.get("variant") and q["variant"] != "present":
        return q["variant"]
    return {"logs": "removed", "prose": "deleted", "records": "absent"}[q["family"]]


def write_manifest(directory, questions, **meta):
    os.makedirs(directory, exist_ok=True)
    write_json(os.path.join(directory, "manifest.json"), {**meta, "questions": questions})


def log_hosts(seed, lengths, logs_per, per_log, authored_per):
    """Synthetic service logs (`logs.py`'s events and traffic, `long.py`'s
    lengths), each hosting `per_log` present questions -- one ERROR line per
    asked event, the other asked events its distractors with 0 to 3 more,
    so a question sees 5 to 8 other ERROR lines as `logs.py`'s do -- its
    **removed** twin, every asked event's line replaced by an ERROR line of
    an event nobody asks of it (each question asked over it, at its line),
    and `authored_per` **authored** questions over the present log, of
    events it does not hold."""
    import logs
    from common import paraphrase_clean, rare_shared
    r = random.Random(seed)
    events = sorted(logs.EVENTS)
    out = []
    for length in lengths:
        for n in range(logs_per[length]):
            wid = f"l{length:05d}-{n:02d}"
            for _ in range(100):
                pool = list(events)
                r.shuffle(pool)
                asked, extra = pool[:per_log], pool[per_log:per_log + r.randint(0, 3)]
                rest = pool[per_log + len(extra):]
                swaps, authored = rest[:per_log], rest[per_log:per_log + authored_per]
                slots = r.sample(range(length), per_log + len(extra))
                at = dict(zip(slots, asked + extra))
                clock = r.randint(0, 86399)
                lines, stamps, services = [], [], []
                for i in range(length):
                    clock += r.randint(0, 20)
                    if i in at:
                        level, message = "ERROR", logs.EVENTS[at[i]][0](r)
                    else:
                        level, message = logs._routine(r)
                    service = r.choice(logs.SERVICES)
                    stamps.append(logs._stamp(clock))
                    services.append(service)
                    lines.append(f"{stamps[-1]} {level} {service}: {message}")
                qs, ok = [], True
                for k, event in enumerate(asked):
                    i = slots[k]
                    split = ("lexical", "paraphrase")[(n + k) % 2]
                    question = logs.EVENTS[event][1 if split == "lexical" else 2]
                    rest_lines = lines[:i] + lines[i + 1:]
                    if split == "lexical" and not rare_shared(question, lines[i], rest_lines):
                        ok = False
                        break
                    if split == "paraphrase" and not paraphrase_clean(question, lines[i]):
                        ok = False
                        break
                    qs.append((event, split, question, i))
                if ok:
                    break
            else:
                raise SystemExit(f"{wid}: the word checks failed 100 times")
            removed = list(lines)
            for (event, split, question, i), swap in zip(qs, swaps):
                removed[i] = f"{stamps[i]} ERROR {services[i]}: {logs.EVENTS[swap][0](r)}"
            base = {"family": "logs", "segments": length, "window": wid}
            for event, split, question, i in qs:
                out.append({**base, "id": f"{wid}-{event}", "split": split, "absent": False, "variant": "present",
                            "state": "\n".join(lines), "instruction": question, "targets": [i], "event": event})
            for k, event in enumerate(authored):
                split = ("lexical", "paraphrase")[(n + k) % 2]
                out.append({**base, "id": f"{wid}-{event}~authored", "split": split, "absent": True,
                            "variant": "authored", "state": "\n".join(lines),
                            "instruction": logs.EVENTS[event][1 if split == "lexical" else 2], "targets": [],
                            "event": event})
            for event, split, question, i in qs:
                out.append({**base, "id": f"{wid}-{event}~removed", "split": split, "absent": True,
                            "variant": "removed", "state": "\n".join(removed), "instruction": question,
                            "targets": [], "remove_at": i, "event": event})
    return out


def prose_windows(seed, tiers, windows, per_window, exclude, tokenizer, hotpot):
    """Long prose, `prosehay.py`'s windows (each its hosted questions' ten
    paragraphs among fillers to the tier's budget) with, per window, its
    **deleted** twin -- the gold paragraphs of every question it hosts
    removed, each asked over it -- and one **cross** question: a question of
    the next window of its tier, none of whose gold titles the window
    holds, asked over it."""
    from tokenizers import Tokenizer

    from common import nfc
    from prose import INSTRUCTION, classify, load
    tok = Tokenizer.from_file(tokenizer)
    r = random.Random(seed)
    examples = load(hotpot)
    used = set()
    for path in exclude:
        used |= {q.get("event") for q in read_json(path)["questions"]}
    pool = [e for e in examples if e["_id"] not in used and e["supporting_facts"]]
    r.shuffle(pool)
    hosted_n = len(tiers) * windows * per_window
    fillers = [(t, s) for e in pool[hosted_n:] for t, s in e["context"]]
    r.shuffle(fillers)
    cost = lambda lines: len(tok.encode(json.dumps("\n".join(lines), ensure_ascii=False)[1:-1]).ids)
    para = lambda t, s: [f"# {nfc(t)}"] + [nfc(" ".join(x.split())) for x in s if x.strip()]
    host = iter(pool)
    fi = 0
    built = []
    for tier in tiers:
        for w in range(windows):
            wid = f"p{tier // 1000:04}k-{w}"
            hosted, paras, titles = [], [], set()
            while len(hosted) < per_window:
                e = next(host)
                if any(t in titles for t, _ in e["context"]):
                    continue
                hosted.append(e)
                for t, s in e["context"]:
                    titles.add(t)
                    paras.append((t, s))
            total = sum(cost(para(t, s)) + 2 for t, s in paras)
            while total < tier:
                t, s = fillers[fi % len(fillers)]
                fi += 1
                if t in titles:
                    continue
                titles.add(t)
                paras.append((t, s))
                total += cost(para(t, s)) + 2
            r.shuffle(paras)
            built.append({"wid": wid, "tier": tier, "hosted": hosted, "paras": paras, "titles": titles})

    def render(paras):
        lines, where = [], {}
        for t, s in paras:
            if lines:
                lines.append("")
            lines.append(f"# {nfc(t)}")
            for i, sentence in enumerate(s):
                if sentence.strip():
                    where[(t, i)] = len(lines)
                    lines.append(nfc(" ".join(sentence.split())))
        return lines, where

    out = []
    for k, b in enumerate(built):
        lines, where = render(b["paras"])
        state = "\n".join(lines)
        golds = set()
        base = {"family": "prose", "window": b["wid"], "segments": b["tier"]}
        for n, e in enumerate(b["hosted"]):
            gold = sorted({where[(t, i)] for t, i in e["supporting_facts"] if (t, i) in where})
            if not gold:
                continue
            golds |= {t for t, _ in e["supporting_facts"]}
            question = nfc(e["question"])
            out.append({**base, "id": f"{b['wid']}-{n}", "kind": classify(question, lines, gold), "split": "present",
                        "absent": False, "variant": "present", "state": state,
                        "instruction": INSTRUCTION.format(question=question), "question": question,
                        "targets": gold, "event": e["_id"]})
        same_tier = [x for x in built if x["tier"] == b["tier"]]
        other = same_tier[(same_tier.index(b) + 1) % len(same_tier)]
        for n, e in enumerate(other["hosted"]):
            gold_titles = {t for t, _ in e["supporting_facts"]}
            if gold_titles & b["titles"]:
                continue
            question = nfc(e["question"])
            out.append({**base, "id": f"{b['wid']}-x{other['wid']}-{n}", "kind": "cross", "split": "cross",
                        "absent": True, "variant": "cross", "state": state,
                        "instruction": INSTRUCTION.format(question=question), "question": question,
                        "targets": [], "event": e["_id"]})
            break
        kept = [(t, s) for t, s in b["paras"] if t not in golds]
        dlines, _ = render(kept)
        for n, e in enumerate(b["hosted"]):
            question = nfc(e["question"])
            out.append({**base, "id": f"{b['wid']}-{n}~deleted", "kind": "deleted", "split": "deleted",
                        "absent": True, "variant": "deleted", "state": "\n".join(dlines),
                        "instruction": INSTRUCTION.format(question=question), "question": question,
                        "targets": [], "event": e["_id"]})
    return out


def q4p_extras(q4p_dirs, seed):
    """The calibration's long absent prose, from #992's Q4P windows: each
    window's deleted twin (every hosted question's gold paragraphs removed,
    each asked over it) and two cross questions per window, from the other
    window of its tier, none of whose gold titles it holds."""
    by_window = {}
    for d in q4p_dirs:
        for q in read_json(os.path.join(d, "manifest.json"))["questions"]:
            by_window.setdefault(q["window"], []).append(q)
    r = random.Random(seed)
    deleted, cross = [], []
    windows = sorted(by_window)
    for wid in windows:
        qs = by_window[wid]
        lines = qs[0]["state"].split("\n")
        spans = R.paragraphs_of(lines)
        gold = {p for q in qs for p, (a, b) in enumerate(spans) for t in q["targets"] if a <= t <= b}
        keep = [p for p in range(len(spans)) if p not in gold]
        out = []
        for p in keep:
            a, b = spans[p]
            if out:
                out.append("")
            out += lines[a:b + 1]
        for q in qs:
            deleted.append({**q, "id": q["id"] + "~deleted", "absent": True, "variant": "deleted", "state": "\n".join(out),
                            "targets": [], "kind": "deleted"})
        tier = wid.split("-")[0]
        others = [w for w in windows if w.startswith(tier) and w != wid]
        titles = {lines[a] for a, _ in spans}
        cands = []
        for w in others:
            for q in by_window[w]:
                olines = q["state"].split("\n")
                ospans = R.paragraphs_of(olines)
                gold_titles = {olines[a] for p, (a, b) in enumerate(ospans) for t in q["targets"] if a <= t <= b}
                if not gold_titles & titles:
                    cands.append(q)
        r.shuffle(cands)
        for q in cands[:2]:
            cross.append({**q, "id": f"{wid}-x{q['id']}", "absent": True, "variant": "cross", "state": qs[0]["state"],
                          "window": wid, "targets": [], "kind": "cross"})
    return deleted, cross


def authored_short(sets, per_set, seed):
    """The calibration's written-absent logs: over the logs of present log
    questions of #992's short sets, a question of an event the log does not
    hold."""
    import logs
    r = random.Random(seed)
    out = []
    for path in sets:
        qs = [q for q in read_json(os.path.join(path, "manifest.json"))["questions"]
              if q["family"] == "logs" and not q["absent"]]
        r.shuffle(qs)
        for k, q in enumerate(qs[:per_set]):
            text = q["state"]
            missing = [e for e in sorted(logs.EVENTS)
                       if e != q.get("event") and not any(_holds(e, line) for line in text.split("\n"))]
            event = r.choice(missing)
            split = ("lexical", "paraphrase")[k % 2]
            out.append({**q, "id": f"{q['id']}~authored-{event}", "absent": True, "variant": "authored",
                        "instruction": logs.EVENTS[event][1 if split == "lexical" else 2], "split": split,
                        "targets": [], "event": event})
    return out


def _holds(event, line):
    """Whether `line` is an ERROR line of `event` (its message's fixed
    words), as `logs.EVENTS` writes them."""
    import logs
    if " ERROR " not in line:
        return False
    probe = logs.EVENTS[event][0](random.Random(0))
    words = [w for w in probe.split() if w.isalpha() and len(w) > 3][:2]
    return all(w in line for w in words)


def sets(args):
    import common
    out = args.out
    tok, hot, main = args.tokenizer, args.hotpot, args.locate
    # the makers read the 27B's research files at import (`common.LOC`)
    common.LOC = main
    earlier = [os.path.join(main, s) for s in "ABCDF"] + args.exclude
    if "short" in args.which:
        subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "generate.py"), "--seed", "20261227",
                        "--out", os.path.join(out, "Q5short"), "--cache", hot, "--exclude", *earlier], check=True)
    if "prose" in args.which:
        exclude = [os.path.join(p, "manifest.json") for p in earlier]
        exclude += [os.path.join(main, "zd", s, "manifest.json") for s in ("P", "P2", "P3")]
        exclude += [os.path.join(d, "manifest.json") for d in args.q4p]
        exclude.append(os.path.join(out, "Q5short", "manifest.json"))
        qs = prose_windows(20261228, [16000, 64000, 128000, 190000], 5, 6, exclude, tok, hot)
        write_manifest(os.path.join(out, "Q5P"), qs, seed=20261228)
        for wid in sorted({q["window"] for q in qs}):
            write_manifest(os.path.join(out, f"Q5P-{wid}"), [q for q in qs if q["window"] == wid], seed=20261228)
    if "records" in args.which:
        import types

        import zd_records
        zd_records.build(types.SimpleNamespace(out=os.path.join(out, "Q5J"), seed=20261229, lengths=[1000, 3300],
                                               targets=8, absent=2, tokenizer=tok))
        qs = read_json(os.path.join(out, "Q5J", "manifest.json"))["questions"]
        for q in qs:
            q["variant"] = "absent" if q["absent"] else "present"
        write_manifest(os.path.join(out, "Q5J"), qs, seed=20261229)
        for wid in sorted({q["window"] for q in qs}):
            write_manifest(os.path.join(out, f"Q5J-{wid}"), [q for q in qs if q["window"] == wid], seed=20261229)
    if "logs" in args.which:
        qs = log_hosts(20261230, [3000, 10500, 30000], {3000: 11, 10500: 11, 30000: 4}, 6, 2)
        write_manifest(os.path.join(out, "Q5L"), qs, seed=20261230)
        for wid in sorted({q["window"] for q in qs if q["segments"] <= 10500}):
            write_manifest(os.path.join(out, f"Q5L-{wid}"), [q for q in qs if q["window"] == wid], seed=20261230)
    if "calibration" in args.which:
        deleted, cross = q4p_extras(args.q4p, 20261231)
        for wid in sorted({q["window"] for q in deleted}):
            write_manifest(os.path.join(out, f"Q4Px-{wid}"),
                           [q for q in cross if q["window"] == wid] + [q for q in deleted if q["window"] == wid],
                           seed=20261231)
        write_manifest(os.path.join(out, "Q4auth"), authored_short(args.q4short, 21, 20261232), seed=20261232)
    for name in sorted(os.listdir(out)):
        path = os.path.join(out, name, "manifest.json")
        if os.path.exists(path):
            with open(path, "rb") as f:
                data = f.read()
            print(f"{name}: {len(json.loads(data)['questions'])} questions, sha256 {hashlib.sha256(data).hexdigest()}")


# ---------------------------------------------------------------------------
# fold
# ---------------------------------------------------------------------------

_FOLDS = {}


def fold_of(state):
    """A log's fold as the endpoint folds it: its lines with content,
    `compress.fold(values=True)`, and each folded line's segment."""
    key = digest(state)
    if key not in _FOLDS:
        _FOLDS[key] = _fold(state)
    return _FOLDS[key]


def _fold(state):
    texts = state.split("\n")
    segment = [i for i, t in enumerate(texts) if t.strip()]
    folded = compress.fold([texts[i] for i in segment], compress.SIM, values=True)
    return folded, segment


def template_of(folded, segment, line):
    """The template holding segment `line`."""
    at = segment.index(line)
    for t, c in enumerate(folded.clusters):
        if at in c.members:
            return t
    raise ValueError(line)


def fold_sets(args):
    """Each log question's level-1 text as a question of a set the harness
    dumps (a log of more than five templates only: under that the end heads
    are not asked), its target the template its line is in."""
    for path in args.sets:
        qs = [q for q in read_json(os.path.join(path, "manifest.json"))["questions"] if q["family"] == "logs"]
        out = []
        cache = {}
        for q in qs:
            key = digest(q["state"])
            if key not in cache:
                cache[key] = fold_of(q["state"])
            folded, segment = cache[key]
            if len(folded.clusters) <= SHORTLIST_TEMPLATES:
                continue
            targets = sorted({template_of(folded, segment, t) for t in q["targets"]})
            out.append({**q, "id": q["id"], "state": "\n".join(one_line(x) for x in folded.level1), "targets": targets,
                        "level": 1})
        name = os.path.basename(os.path.normpath(path))
        write_manifest(os.path.join(args.out, f"{name}-fold1"), out)
        print(f"{name}: {len(out)} of {len(qs)} log questions read at level 1")


# ---------------------------------------------------------------------------
# rank
# ---------------------------------------------------------------------------

def readings_of(row, choice):
    """A question's readings over its segments: the sum heads' sum reading
    and the end heads' end reading."""
    return C.reading(row, choice["vote"]["heads"], "sum"), C.reading(row, choice["end"]["heads"], "end")


def narrowing_recall(args):
    choice = read_json(args.choice)
    rows = [r for r in C.load(args.features) if r["family"] == "records" and not r["absent"]]
    recall = {}
    for name in R.NARROWINGS:
        hits = 0
        for row in rows:
            total, end = readings_of(row, choice)
            s = list(end) if name == "end" else R.end_plus_sum(list(end), list(total), row["candidate"])
            hits += bool(set(C.first_k(s, row["candidate"], SHORTLIST_LEN)) & set(row["targets"]))
        recall[name] = hits
    chosen = R.choose_narrowing(recall)
    write_json(args.out, {"recall": recall, "questions": len(rows), "chosen": chosen, "features": args.features})
    print(json.dumps({"recall": recall, "of": len(rows), "chosen": chosen}))
    C.close_all()


def rank(args):
    """Each question's shortlist, the reading it was ranked by over its
    candidates (the heads' share reads it), and for prose every sentence's
    sum reading in the shortlisted sentences' paragraphs (the
    paragraph-heads step reads it); a fold's level 1 keeps five."""
    choice = read_json(args.choice)
    narrowing = read_json(args.narrowing)["chosen"] if args.narrowing else "end"
    out = []
    for path in args.features:
        rows = C.load([path])
        for row in rows:
            total, end = readings_of(row, choice)
            cand = row["candidate"]
            if row["family"] == "prose":
                s = list(total)
            elif row["family"] == "records" and narrowing == "end+sum":
                s = R.end_plus_sum(list(end), list(total), cand)
            else:
                s = list(end)
            k = SHORTLIST_TEMPLATES if args.level == 1 else SHORTLIST_LEN
            listed = C.first_k(s, cand, k)
            ranked = [int(j) for j in np.argsort(-np.asarray(s), kind="stable") if cand[j]]
            target_rank = min((ranked.index(t) + 1 for t in row["targets"] if t in ranked), default=None)
            entry = {"id": row["id"], "set": row["src"].header["set"], "family": row["family"],
                     "absent": row["absent"], "targets": row["targets"], "segments": row["segments"],
                     "span": row["span"], "shortlist": listed, "target_rank": target_rank,
                     "recall": (not row["absent"]) and bool(set(listed) & set(row["targets"])),
                     "scores": {str(j): round(float(s[j]), 5) for j in listed}}
            if args.level == 1:
                entry["scores"] = {str(j): round(float(s[j]), 5) for j in range(len(s)) if cand[j]}
            out.append(entry)
        C.close_all()
    write_json(args.out, {"choice": args.choice, "narrowing": narrowing, "level": args.level, "questions": out})
    present = [r for r in out if not r["absent"]]
    print(f"{len(out)} questions, first {SHORTLIST_LEN if args.level != 1 else SHORTLIST_TEMPLATES} hold a target on "
          f"{sum(r['recall'] for r in present)} of {len(present)}")


def sentence_scores(args_features, choice, ids):
    """Prose: every sentence's sum reading, for the paragraph-heads step."""
    out = {}
    for path in args_features:
        for row in C.load([path]):
            key = f"{row['src'].header['set']}:{row['id']}"
            if row["family"] == "prose" and key in ids:
                total = C.reading(row, choice["vote"]["heads"], "sum")
                out[key] = [round(float(x), 5) for x in total]
        C.close_all()
    return out


# ---------------------------------------------------------------------------
# requests
# ---------------------------------------------------------------------------

def choice_body(text, labels, instruction, none=None, undetermined="off"):
    criteria = {label: None for label in labels}
    if none:
        criteria["none"] = none
    return {"state": text, "questions": {"q": {"type": "choice", "instructions": instruction, "criteria": criteria,
                                               "undetermined": undetermined}}}


def noul_body(text, question):
    return {"state": text, "questions": {"q": {"type": "noul", "instructions": question, "undetermined": "off"}}}


class Answers:
    """Every answer asked, by request key, kept between runs (a request is
    never asked twice)."""

    def __init__(self, path):
        self.path = path
        self.rows = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        self.rows[row["key"]] = row

    def get(self, key):
        return self.rows.get(key)

    def add(self, row):
        self.rows[row["key"]] = row
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(row) + "\n")


def parse(payload):
    a = payload["answers"]["q"]
    if a.get("type") == "choice":
        return {"type": "choice", "p": a["probabilities"], "choice": a.get("choice"), "undetermined": a.get("undetermined")}
    if a.get("type") == "noul":
        return {"type": "noul", "yes": a["noul"]}
    return {"type": "error", "error": a}


class View:
    """A labelled text a last request (or a fold's level-1 `choice`) is asked
    over: its labels and the segment each names."""

    def __init__(self, text, labels, segments, instruction, unit):
        self.text, self.labels, self.segments = text, labels, segments
        self.instruction, self.unit = instruction, unit
        self.key = digest(text, instruction)

    def requests(self, kinds):
        out = {}
        for kind in kinds:
            if kind == "plain":
                body = choice_body(self.text, self.labels, self.instruction)
            elif kind == "none":
                body = choice_body(self.text, self.labels, self.instruction,
                                   none=NONE_SENTENCE if self.unit == "sentence" else NONE_LINE)
            elif kind == "hidden":
                body = choice_body(self.text, self.labels, self.instruction, undetermined="hidden")
            elif kind == "yesno":
                body = noul_body(self.text, FOUND_QUESTION + self.instruction)
            elif kind.startswith("picked:"):
                label = kind.split(":", 1)[1]
                body = noul_body(self.text, PICKED_QUESTION.format(unit=self.unit, label=label,
                                                                   instruction=self.instruction))
            else:
                raise ValueError(kind)
            out[f"{self.key}|{kind}"] = body
        return out


def probabilities(answer, view):
    """Each label's probability in a `choice` answer, in label order."""
    return [float(answer["p"].get(label, 0.0)) for label in view.labels]


def argmax(p):
    best = 0
    for i, x in enumerate(p):
        if x > p[best]:
            best = i
    return best


class Refused(Exception):
    """A request the server answered with an error: the question is neither
    right nor flagged."""


class Need(Exception):
    """A route waits on answers (or on a dump) it does not have yet."""

    def __init__(self, requests=None, dump=None):
        super().__init__("need")
        self.requests = requests or {}
        self.dump = dump


def ask_or_need(answers, view, kinds):
    missing = {k: b for k, b in view.requests(kinds).items() if answers.get(k) is None}
    if missing:
        raise Need(missing)
    got = {kind: answers.get(f"{view.key}|{kind}")["answer"] for kind in kinds}
    for kind, answer in got.items():
        if answer.get("type") == "error":
            raise Refused(f"{kind}: {answer.get('error')}")
    return got


def view_of(question, segments, alphabet, family):
    """The last request's view over `segments` of `question`'s state:
    prose inside its paragraphs, every other kind a labelled line each."""
    texts = C.texts_of(question["state"])
    labels = alphabet[:len(segments)]
    if family == "prose":
        text, named = C.in_paragraphs(texts, segments, labels)
        return View(text, labels, named, question["instruction"], "sentence")
    named = sorted(segments)
    return View(C.labelled([one_line(texts[s]) for s in named], labels), labels, named, question["instruction"], "line")


def last_outcomes(question, view, family, want, answers, heads=None):
    """What one last request says under each `found` candidate in `want`:
    the pick, whether it is right, `found`, the pointers and their segments.
    `heads` maps a segment to its reading score (the heads' share)."""
    kinds = set()
    if want & {"none", "picked", "pick", "heads"}:
        kinds.add("plain")
    if "none" in want:
        kinds.add("none")
        if family == "logs":
            kinds.add("yesno")
    if "undetermined" in want:
        kinds.add("hidden")
    got = ask_or_need(answers, view, sorted(kinds))
    plain_pick = None
    if "plain" in got:
        p = probabilities(got["plain"], view)
        plain_pick = argmax(p)
    if "picked" in want:
        got.update(ask_or_need(answers, view, [f"picked:{view.labels[plain_pick]}"]))
    out = {}
    targets = set(question["targets"])
    for c in want:
        # every candidate's `found` is `found_rules.found_of`'s, from what
        # its own requests answered
        request = "hidden" if c == "undetermined" else "plain"
        p = probabilities(got[request], view)
        at = argmax(p)
        pick = view.segments[at]
        read = {"pick_p": p[at]}
        if c == "undetermined":
            read["undetermined"] = float(got["hidden"].get("undetermined") or 0.0)
        elif c == "none":
            read["p_none"] = float(got["none"]["p"].get("none", 0.0))
            read["p_yes"] = got["yesno"]["yes"] if "yesno" in got else None
        elif c == "picked":
            read["picked"] = {str(pick): float(got[f"picked:{view.labels[at]}"]["yes"])}
        elif c == "heads":
            read["heads_z"] = R.heads_z({s: heads[s] for s in view.segments})
        pointers = [view.segments[i] for i in range(len(p)) if i == at or p[i] >= POINTER_SHARE]
        out[c] = {"pick": pick, "pick_right": pick in targets, "found": R.found_of(c, family, read, pick),
                  "pointers": pointers, "prefills": R.prefills(c, family)}
    return out

# ---------------------------------------------------------------------------
# routes
# ---------------------------------------------------------------------------

def shortlist_read(q, r, alphabet, want, steps, answers, sentence_scores=None):
    """The shortlist read whole: the heads' first 16, then the last request
    -- and for prose each last step in `steps`."""
    family = q["family"]
    heads = {int(s): v for s, v in r["scores"].items()}
    view = view_of(q, r["shortlist"], alphabet, family)
    out = {"plain": last_outcomes(q, view, family, want, answers, heads)}
    if family != "prose" or steps == {"plain"}:
        return out
    lines = q["state"].split("\n")
    spans = R.paragraphs_of(lines)
    of = {i: p for p, (a, b) in enumerate(spans) for i in range(a, b + 1)}
    paras = sorted({of[s] for s in r["shortlist"]})
    plabels = alphabet[:len(paras)]
    ptext = []
    for label, p in zip(plabels, paras):
        a, b = spans[p]
        ptext.append(f"{label}: {lines[a]}")
        ptext += [f"   {lines[i]}" for i in range(a + 1, b + 1)]
        ptext.append("")
    pview = View("\n".join(ptext).rstrip("\n"), plabels, paras, q["instruction"], "paragraph")
    pp = probabilities(ask_or_need(answers, pview, ["plain"])["plain"], pview)
    at = argmax(pp)
    para = paras[at]
    a, b = spans[para]
    pointed = [paras[i] for i in range(len(pp)) if i == at or pp[i] >= POINTER_SHARE]
    scores = sentence_scores[q["key"]]
    best_in = lambda p: max((i for i in range(spans[p][0], spans[p][1] + 1) if not lines[i].startswith("# ")),
                            key=lambda i: scores[i])
    sentences = [i for i in range(a, b + 1) if not lines[i].startswith("# ")]
    targets = set(q["targets"])
    mu = sum(heads.values()) / len(heads)
    sd = math.sqrt(sum((v - mu) ** 2 for v in heads.values()) / len(heads)) + 1e-12
    # the picked paragraph's sentences, each labelled, its title shown unlabelled
    slabels = alphabet[:len(sentences)]
    sview = View("\n".join(f"   {lines[i]}" if lines[i].startswith("# ") else f"{slabels[sentences.index(i)]}: {lines[i]}"
                           for i in range(a, b + 1)), slabels, sentences, q["instruction"], "sentence")
    for step in steps - {"plain"}:
        if step == "paragraph-choice":
            sp = probabilities(ask_or_need(answers, sview, ["plain"])["plain"], sview)
            pick = sentences[argmax(sp)]
            pick_p = pp[at] * sp[argmax(sp)]
        else:
            pick = best_in(para)
            pick_p = pp[at]
        # each pointed paragraph names its sentence: the picked one, the rest
        # their heads' first shortlisted sentence
        pointers = [pick] + [max((s for s in r["shortlist"] if of[s] == p), key=lambda s: heads[s])
                             for p in pointed if p != para]
        results = {}
        for c in want:
            if c in ("none", "undetermined"):
                found = out["plain"][c]["found"]       # read over the 16 inside their paragraphs
            else:
                read = {"pick_p": pick_p, "heads_z": {str(pick): (scores[pick] - mu) / sd}}
                if c == "picked":
                    label = sview.labels[sview.segments.index(pick)]
                    read["picked"] = {str(pick): float(ask_or_need(answers, sview, [f"picked:{label}"])[f"picked:{label}"]["yes"])}
                found = R.found_of(c, "prose", read, pick)
            results[c] = {"pick": pick, "pick_right": pick in targets, "found": found, "pointers": pointers,
                          "prefills": R.prefills(c, "prose", step)}
        out[step] = results
    return out


def fold_route(q, arm, alphabet, want, answers, level1=None, level2=None):
    """A folded log: the level-1 `choice` (over the end heads' five
    templates on the shortlist, over every template alone), the chosen
    template's level 2 (past 16 rows the end heads' 16 on the shortlist;
    every row alone), the last request over the rows' first lines."""
    folded, segment = fold_of(q["state"])
    templates = len(folded.clusters)
    if arm == "shortlist" and templates > SHORTLIST_TEMPLATES:
        if level1 is None:
            raise Need(dump=("level1", q["key"]))
        kept = level1["shortlist"]
    else:
        kept = list(range(templates))
    if len(kept) + 1 > len(alphabet):
        return {"refused": f"{len(kept)} templates"}
    if len(kept) >= 2:
        labels = alphabet[:len(kept)]
        view = View(C.labelled([one_line(folded.level1[t]) for t in kept], labels), labels, kept,
                    q["instruction"], "line")
        p = probabilities(ask_or_need(answers, view, ["plain"])["plain"], view)
        chosen = kept[argmax(p)]
    else:
        chosen = kept[0]
    texts, members = compress.level2(folded, chosen)
    if arm == "shortlist" and len(texts) > SHORTLIST_LEN:
        if level2 is None:
            raise Need(dump=("level2", q["key"], chosen, texts))
        rows = level2["shortlist"]
    else:
        rows = list(range(len(texts)))
    firsts = sorted(members[row][0] for row in rows)
    lines = [segment[i] for i in firsts]
    if len(lines) + 2 > len(alphabet):
        return {"refused": f"{len(lines)} rows"}
    out = last_outcomes(q, view_of(q, lines, alphabet, "logs"), "logs", want, answers)
    for v in out.values():
        v["template"], v["templates"], v["rows"] = chosen, templates, len(texts)
    return {"plain": out}


def choice_read(q, alphabet, want, answers, limit=None):
    """The labelled `choice` alone over every segment of `q`'s state (a
    window, or a whole short state up to `limit` segments)."""
    texts = C.texts_of(q["state"])
    prose = q["family"] == "prose"
    cands = [i for i, t in enumerate(texts) if (t.strip() if isinstance(t, str) else True)
             and not (prose and t.startswith("# "))]
    if len(cands) + 2 > len(alphabet) or (limit is not None and len(cands) > limit):
        return {"refused": f"{len(cands)} segments"}
    return {"plain": last_outcomes(q, view_of(q, cands, alphabet, q["family"]), q["family"], want, answers)}


# ---------------------------------------------------------------------------
# the plan: which questions each route reads
# ---------------------------------------------------------------------------

def load_questions(dirs):
    out = {}
    for d in dirs:
        for q in read_json(os.path.join(d, "manifest.json"))["questions"]:
            q.setdefault("family", "logs")
            q["variant"] = variant_of(q)
            q["set"] = os.path.basename(os.path.normpath(d))
            q["key"] = f"{q['set']}:{q['id']}"
            out[q["key"]] = q
    return out


def ladder_questions(sets, rungs, seed_tag, fold_only=None):
    """Windows of every question of `sets` ({name: dir}) at each rung: logs
    and records `choice_ladder.cut`'s (a removed line's window at its twin's
    position), prose `found_rules.paragraph_window`'s, its gold paragraphs
    whole."""
    out = []
    for name, d in sets.items():
        manifest = read_json(os.path.join(d, "manifest.json"))
        for q in manifest["questions"]:
            if fold_only and name in fold_only and (q.get("segments") or 0) >= fold_only[name]:
                continue                  # a length registered for the fold alone
            family = L.family_of(name, q) if name in ("R3", "P3", "P3abs", "J3") else q.get("family", "logs")
            state = L.state_of(name, q, manifest) if name == "R3" else q["state"]
            variant = L.variant_of(name, q) if name in ("R3", "P3abs") else variant_of({**q, "family": family})
            if name == "R3" and variant == "removed":
                q = {**q, "remove": q.get("remove")}
            for n in rungs:
                if family == "prose":
                    lines = state.split("\n")
                    seed = f"{seed_tag}:{name}:{q['id']}:{n}"
                    cut = R.paragraph_window(lines, q.get("targets") or [], n, seed)
                    if cut is None:
                        continue
                    window, targets = "\n".join(cut[0]), cut[1]
                else:
                    qq = dict(q)
                    if q.get("remove_at") is not None:
                        qq["remove"] = q["remove_at"]
                    cut = L.cut(name, qq, state, n, seed=seed_tag)
                    if cut is None:
                        continue
                    window, targets = cut
                out.append({"id": f"{name}/{q['id']}@{n}", "key": f"{name}/{q['id']}@{n}", "base": q["id"],
                            "set": name, "family": family,
                            "variant": variant, "rung": n, "absent": variant != "present", "state": window,
                            "targets": targets, "instruction": q["instruction"], "segments": q.get("segments")})
    return out


def route_results(plan, answers, alphabet, ranks, level1, level2, sentence, want, steps):
    """Every question of every route in `plan`, as far as the answers go:
    (results {route: {id: outcome}}, missing requests, dumps needed)."""
    results, missing, dumps = {}, {}, []
    for route, questions in plan.items():
        arm, how = route.split("/")[:2]
        got = results.setdefault(route, {})
        for q in questions:
            family = q["family"]
            w = set(want.get((route, family), want.get(route, ())))
            try:
                if route == "shortlist/read":
                    got[q["key"]] = shortlist_read(q, ranks[q["key"]], alphabet, w & set(R.candidates_for(arm, how)),
                                                   steps.get(family, {"plain"}), answers, sentence)
                elif how == "fold":
                    got[q["key"]] = fold_route(q, arm, alphabet, w, answers, level1.get(q["key"]),
                                               level2.get(q["key"]))
                else:
                    got[q["key"]] = choice_read(q, alphabet, w, answers, 256 if how == "whole" else None)
            except Need as need:
                missing.update(need.requests)
                if need.dump:
                    dumps.append(need.dump)
            except Refused as refused:
                got[q["key"]] = {"refused": str(refused)}
    return results, missing, dumps


def post(url, body, timeout):
    request = urllib.request.Request(url + "/v1/decide", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.load(response)
            status = response.status
    except urllib.error.HTTPError as e:
        payload, status = json.loads(e.read() or b"null"), e.code
    return status, payload, (time.perf_counter() - started) * 1e3


def ask_all(url, answers, missing, timeout, workers=4, deadline=None):
    """Every missing request, `workers` at a time, each answer kept as it
    comes; past `deadline` (a `time.monotonic()`) no new batch starts."""
    from concurrent.futures import ThreadPoolExecutor

    def one(item):
        key, body = item
        status, payload, ms = post(url, body, timeout)
        if status != 200:
            answer = {"type": "error", "status": status, "error": (payload or {}).get("error")}
        else:
            answer = parse(payload)
        return {"key": key, "answer": answer, "ms": round(ms, 1),
                "input_tokens": (payload or {}).get("usage", {}).get("input_tokens")}

    done = 0
    items = list(missing.items())
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(items), 200):
            if deadline is not None and time.monotonic() > deadline:
                print(f"  the leg's time is up: {done}/{len(items)} asked", flush=True)
                return False
            for row in pool.map(one, items[start:start + 200]):
                answers.add(row)
                done += 1
            print(f"  {done}/{len(items)} asked", flush=True)
    return True


# ---------------------------------------------------------------------------
# a study's configuration
# ---------------------------------------------------------------------------

def load_plan(config):
    """The questions of each route a configuration names, the ranks, the
    level texts' ranks and the sentence scores."""
    plan, ranks, level1, level2, sentence = {}, {}, {}, {}, {}
    for path in config.get("ranks", []):
        for r in read_json(path)["questions"]:
            ranks[f"{r['set']}:{r['id']}"] = r
    for route, dirs in config["routes"].items():
        if route.startswith("choice/read"):
            rungs = config["rungs"][route]
            qs = ladder_questions(dirs, sorted({n for ns in rungs.values() for n in ns}), config.get("seed", "1019"),
                                  config.get("fold_only"))
            plan[route] = [q for q in qs if q["rung"] in rungs.get(q["family"], [])]
            continue
        qs = list(load_questions(dirs).values())
        if route.endswith("/fold"):
            qs = [q for q in qs if q["family"] == "logs"]
        if route == "shortlist/read":
            qs = [q for q in qs if q["key"] in ranks]
        plan[route] = qs
    # an uncensored file reads only the kinds its standard file passed on a route
    for route, families in config.get("only", {}).items():
        if route in plan:
            plan[route] = [q for q in plan[route] if q["family"] in families]
    for path in config.get("level1", []):
        for r in read_json(path)["questions"]:
            level1[f"{r['set'].rsplit('-fold1', 1)[0]}:{r['id']}"] = r
    for path in config.get("level2", []):
        for r in read_json(path)["questions"]:
            level2[r["id"]] = r
    for path in config.get("sentences", []):
        sentence.update(read_json(path))
    return plan, ranks, level1, level2, sentence


def wants_of(config):
    """The `found` candidates and last steps each route asks: every one on
    the calibration sets, the chosen one alone on the fresh ones."""
    want, steps = {}, {}
    if config.get("chosen"):
        chosen = read_json(config["chosen"])
        for key, c in chosen["found"].items():
            route, family = key.rsplit(":", 1)
            want[(route, family)] = (c["candidate"],)
            if route == "choice/read":
                # the short states' comparison asks the labelled choice alone's own rule
                want[("choice/whole", family)] = (c["candidate"],)
        for family, step in chosen.get("last_step", {}).items():
            steps[family] = {step}
    else:
        for route in config["routes"]:
            arm, how = route.split("/")[:2]
            want[route] = R.candidates_for(arm, how)
        steps["prose"] = set(R.LAST_STEPS)
    return want, steps


def run(args):
    config = read_json(args.config)
    alphabet = read_json(config["alphabet"])["alphabet"]
    answers = Answers(args.answers)
    want, steps = wants_of(config)
    plan, ranks, level1, level2, sentence = load_plan(config)
    deadline = time.monotonic() + args.budget if args.budget else None
    for _ in range(12):
        results, missing, dumps = route_results(plan, answers, alphabet, ranks, level1, level2, sentence, want, steps)
        print(f"{len(missing)} requests to ask, {len(dumps)} questions wait on a dump", flush=True)
        if not missing:
            break
        if args.dry:
            break
        if not ask_all(args.url, answers, missing, args.timeout, args.workers, deadline):
            write_json(args.results, results)
            sys.exit(3)
    level2_out = [d for d in dumps if d[0] == "level2"]
    if level2_out and args.level2_set:
        questions = load_questions_all(plan)
        rows = []
        for _, qid, chosen, texts in level2_out:
            q = questions[qid]
            folded, segment = fold_of(q["state"])
            texts2, members = compress.level2(folded, chosen)
            hit = [k for k, m in enumerate(members) if any(segment[i] in q["targets"] for i in m)]
            rows.append({**q, "id": q["key"], "state": "\n".join(one_line(t) for t in texts2), "targets": hit,
                         "level": 2, "template": chosen})
        write_manifest(args.level2_set, rows)
        print(f"{len(rows)} level-2 texts to dump -> {args.level2_set}")
    write_json(args.results, results)


def load_questions_all(plan):
    return {q["key"]: q for qs in plan.values() for q in qs}


# ---------------------------------------------------------------------------
# calibrate and judge
# ---------------------------------------------------------------------------

def outcome_rows(results, plan, route, family, step, candidate):
    """Per question of `route` and `family`, the rows the rules read."""
    out = []
    for q in plan[route]:
        if q["family"] != family:
            continue
        got = results[route].get(q["key"])
        if got is None or "refused" in got:
            out.append({"absent": None if q["variant"] == "present" else q["variant"], "pick_right": False,
                        "found": None, "f1": 0.0, "id": q["key"], "set": q.get("set"), "rung": q.get("rung"),
                        "segments": q.get("segments"), "unanswered": True})
            continue
        o = got.get(step, {}).get(candidate)
        if o is None:
            continue
        lines = q["state"].split("\n") if isinstance(q["state"], str) else None
        f1 = R.paragraph_f1(o["pointers"], q["targets"], lines) if family == "prose" and q["targets"] else 0.0
        out.append({"absent": None if q["variant"] == "present" else q["variant"], "pick_right": o["pick_right"],
                    "found": o["found"], "f1": f1, "id": q["key"], "set": q.get("set"), "rung": q.get("rung"),
                    "segments": q.get("segments"), "prefills": o["prefills"]})
    return out


def calibrate(args):
    """Prose's last step, then each route's `found` candidate and cut, on the
    calibration answers."""
    config = read_json(args.config)
    plan, *_ = load_plan(config)
    results = read_json(args.results)
    chosen = {"found": {}, "last_step": {}, "tables": {}}
    # prose's last step: the most gold sentences picked (by the plain pick)
    rows = {}
    for step in R.LAST_STEPS:
        rs = outcome_rows(results, plan, "shortlist/read", "prose", step, "pick")
        rows[step] = [{"gold": r["pick_right"], "f1": r["f1"]} for r in rs if r["absent"] is None]
    chosen["last_step"]["prose"] = R.choose_last_step(rows)
    chosen["tables"]["last_step"] = {s: {"gold": sum(x["gold"] for x in v), "n": len(v),
                                         "f1": round(sum(x["f1"] for x in v) / max(1, len(v)), 4)}
                                     for s, v in rows.items()}
    for route in plan:
        arm, how = route.split("/")[:2]
        for family in sorted({q["family"] for q in plan[route]}):
            step = chosen["last_step"]["prose"] if (family == "prose" and route == "shortlist/read") else "plain"
            by, costs = {}, {}
            for c in R.candidates_for(arm, how):
                rs = [r for r in outcome_rows(results, plan, route, family, step, c) if not r.get("unanswered")]
                if not rs:
                    continue
                by[c] = rs
                costs[c] = rs[0]["prefills"]
            best, cut, table = R.choose_found(by, R.FLAG_RATES[family], costs)
            key = f"{route.split('@')[0]}:{family}"
            chosen["found"][key] = {"candidate": best, "cut": cut, "step": step}
            chosen["tables"][key] = table
    write_json(args.out, chosen)
    print(json.dumps({"last_step": chosen["last_step"], "found": chosen["found"]}, indent=1))


def by_length(family, rows, cut):
    """Each floor's figure at each length of the long set (its tier,
    lines or records), the way the floors pool them."""
    out = {}
    for n in sorted({r.get("segments") or 0 for r in rows}):
        sub = [r for r in rows if (r.get("segments") or 0) == n]
        present = [r for r in sub if r["absent"] is None]
        right = [r for r in present if r["pick_right"] and r["found"] is not None and r["found"] >= cut]
        picked = [r for r in present if r["pick_right"]]
        entry = {"present": len(present), "right": len(right), "pick_right": len(picked),
                 "kept": sum(1 for r in picked if r["found"] is not None and r["found"] >= cut)}
        for kind in R.FLAG_RATES[family]:
            absent = [r for r in sub if r["absent"] == kind]
            entry[f"{kind} flagged"] = [sum(1 for r in absent if r["found"] is not None and r["found"] < cut), len(absent)]
        if family == "prose" and present:
            named = [r for r in present if r["found"] is not None and r["found"] >= cut]
            entry["f1"] = round(sum(r["f1"] for r in named) / len(present), 4)
        out[str(n)] = entry
    return out


def short_compare(results, plan, chosen, family, rows, rule, short_set, with_found=True):
    """The short set's present questions of at most 256 segments: right by
    the shortlist, against right by the labelled `choice` alone over every
    segment (each with its own `found`)."""
    alone_rule = chosen["found"].get(f"choice/read:{family}")
    if alone_rule is None:
        return None
    alone = {r["id"]: r for r in outcome_rows(results, plan, "choice/whole", family, "plain", alone_rule["candidate"])}
    mine = {r["id"]: r for r in rows if r["set"] == short_set and r["absent"] is None}
    both = [i for i, r in alone.items() if r["absent"] is None and not r.get("unanswered") and i in mine]
    right = lambda r, cut: r["pick_right"] and r["found"] is not None and r["found"] >= cut
    mine_cut = rule["cut"] if with_found else -math.inf
    return (sum(right(mine[i], mine_cut) for i in both), sum(right(alone[i], alone_rule["cut"]) for i in both))


def verdict(args):
    """Every floor of each kind, arm and route on the fresh answers, the
    fallback where the shortlist missed, and the ladder's limits."""
    config = read_json(args.config)
    plan, ranks, *_ = load_plan(config)
    results = read_json(args.results)
    chosen = read_json(config["chosen"])
    short_set = config["short_set"]
    report = {}
    for route in plan:
        arm, how = route.split("/")[:2]
        if how == "whole":
            continue                      # the short states' comparison, read inside the shortlist's verdict
        for family in sorted({q["family"] for q in plan[route]}):
            key = f"{route.split('@')[0]}:{family}"
            rule = chosen["found"][key]
            step = rule["step"]
            rows = outcome_rows(results, plan, route, family, step, rule["candidate"])
            if route.startswith("choice/read"):
                by_rung = {}
                for n in sorted({r["rung"] for r in rows}):
                    rr = [r for r in rows if r["rung"] == n]
                    long_rows = [r for r in rr if r["set"] != short_set]
                    short_rows = [r for r in rr if r["set"] == short_set and r["absent"] is None]
                    by_rung[n] = R.judge_route(family, long_rows, short_rows, rule["cut"])
                    by_rung[n]["by_length"] = by_length(family, long_rows, rule["cut"])
                limit = R.ladder_limit({n: v["pass"] for n, v in by_rung.items()})
                report[key] = {"rungs": by_rung, "limit": limit, "pass": limit is not None and limit >= R.USEFUL,
                               "rule": rule}
                continue
            long_rows = [r for r in rows if r["set"] != short_set]
            short_rows = [r for r in rows if r["set"] == short_set and r["absent"] is None]
            recall = None
            if family == "prose" and arm == "shortlist" and how == "read":
                rs = [ranks[r["id"]] for r in long_rows if r["absent"] is None and r["id"] in ranks]
                recall = (sum(x["recall"] for x in rs), len(rs))
            compare = None
            if arm == "shortlist" and how == "read" and "choice/whole" in plan:
                compare = short_compare(results, plan, chosen, family, rows, rule, short_set)
            v = R.judge_route(family, long_rows, short_rows, rule["cut"], recall=recall, compare=compare)
            entry = {"verdict": v, "rule": rule, "served_length": max(((r.get("segments") or 0) for r in long_rows), default=0),
                     "by_length": by_length(family, long_rows, rule["cut"])}
            if how == "fold":
                sizes = [o for qid, got in results[route].items() for o in got.get("plain", {}).values()
                         if isinstance(o, dict) and "templates" in o]
                entry["fold_size"] = {"templates": max((o["templates"] for o in sizes), default=0),
                                      "rows": max((o["rows"] for o in sizes), default=0)}
            if arm == "shortlist" and not v["pass"]:
                fallback_compare = None
                if how == "read" and "choice/whole" in plan:
                    fallback_compare = short_compare(results, plan, chosen, family, rows, rule, short_set, False)
                entry["fallback"] = R.judge_route(family, long_rows, short_rows, rule["cut"], with_found=False,
                                                  recall=recall, compare=fallback_compare)
                entry["fallback_by_length"] = by_length(family, long_rows, -math.inf)
            report[key] = entry
    write_json(args.out, report)
    for key, entry in report.items():
        if "rungs" in entry:
            print(f"{key}: limit {entry['limit']} -> {'PASS' if entry['pass'] else 'MISS'}")
            continue
        v = entry["verdict"]
        line = "; ".join(f"{f['floor']} {f.get('hits', f.get('value'))}/{f.get('n', '')} ({f.get('held_by')})"
                         + ("" if f["pass"] else " MISS") for f in v["floors"])
        print(f"{key}: {'PASS' if v['pass'] else 'MISS'}  {line}")
        if "fallback" in entry:
            print(f"   fallback: {'PASS' if entry['fallback']['pass'] else 'MISS'}")


def climb(args):
    """After a verdict, the next rung of each kind of the labelled `choice`
    alone whose every rung asked held, written into the configuration; exit
    0 when a kind climbs, 1 when none does."""
    config, v = read_json(args.config), read_json(args.verdict)
    more = False
    for family, asked in config["rungs"]["choice/read"].items():
        entry = v.get(f"choice/read:{family}")
        if not entry or not asked:
            continue
        top = max(asked)
        if entry["limit"] == top and top != R.RUNGS[-1]:
            asked.append(R.RUNGS[R.RUNGS.index(top) + 1])
            more = True
    write_json(args.config, config)
    print("more" if more else "done", config["rungs"]["choice/read"])
    sys.exit(0 if more else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sets")
    s.add_argument("--out", required=True)
    s.add_argument("--which", nargs="+", required=True, help="short prose records logs calibration")
    s.add_argument("--locate", required=True, help="the 27B's sets A-F and zd/ (read only)")
    s.add_argument("--exclude", nargs="*", default=[], help="more set directories nobody may reuse")
    s.add_argument("--q4p", nargs="*", default=[], help="#992's Q4P sub-set directories")
    s.add_argument("--q4short", nargs="*", default=[], help="#992's Q4cal and Q4fresh directories")
    s.add_argument("--tokenizer", default=os.environ.get("IGNIS_27B_TOKENIZER"))
    s.add_argument("--hotpot", required=False, help="the HotpotQA cache directory")
    f = sub.add_parser("fold")
    f.add_argument("--sets", nargs="+", required=True)
    f.add_argument("--out", required=True)
    n = sub.add_parser("narrowing")
    n.add_argument("--choice", required=True)
    n.add_argument("--features", nargs="+", required=True)
    n.add_argument("--out", required=True)
    r = sub.add_parser("rank")
    r.add_argument("--choice", required=True)
    r.add_argument("--features", nargs="+", required=True)
    r.add_argument("--narrowing")
    r.add_argument("--level", type=int, default=0)
    r.add_argument("--out", required=True)
    r.add_argument("--sentences", help="also write prose's sentence scores here")
    u = sub.add_parser("run")
    u.add_argument("--config", required=True)
    u.add_argument("--answers", required=True)
    u.add_argument("--results", required=True)
    u.add_argument("--url", default="http://127.0.0.1:8000")
    u.add_argument("--timeout", type=float, default=900)
    u.add_argument("--level2-set")
    u.add_argument("--workers", type=int, default=4)
    u.add_argument("--budget", type=float, help="seconds: past them no new batch is asked (exit 3, resumable)")
    u.add_argument("--dry", action="store_true")
    c = sub.add_parser("calibrate")
    c.add_argument("--config", required=True)
    c.add_argument("--results", required=True)
    c.add_argument("--out", required=True)
    v = sub.add_parser("verdict")
    v.add_argument("--config", required=True)
    v.add_argument("--results", required=True)
    v.add_argument("--out", required=True)
    k = sub.add_parser("climb", help="the labelled choice's next rung for each kind whose rungs all held")
    k.add_argument("--config", required=True)
    k.add_argument("--verdict", required=True)
    args = ap.parse_args()
    if args.cmd == "rank" and args.sentences:
        rank(args)
        choice = read_json(args.choice)
        ids = {f"{q['set']}:{q['id']}" for q in read_json(args.out)["questions"] if q["family"] == "prose"}
        write_json(args.sentences, sentence_scores(args.features, choice, ids))
        return
    {"sets": sets, "fold": fold_sets, "narrowing": narrowing_recall, "rank": rank, "run": run,
     "calibrate": calibrate, "verdict": verdict, "climb": climb}[args.cmd](args)


if __name__ == "__main__":
    main()
