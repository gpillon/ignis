"""GitHub #1019: the rules Qwen4-35B-A3B's `locate` study registers before
its first run, as code (`docs/findings/2026-12-23-qwen4-35b-a3b-locate-with-a-found-rule-measured-on-it.md`).

Pure functions, no I/O: `locate_found.py` reads the answers and calls them,
`test_found_rules.py` holds them on synthetic inputs.

- **`found`'s candidates** (`found_of`): what one question's answers say of
  whether its pick answers, higher meaning found, each with the prefills it
  costs (`prefills`).
- **The cut** (`choose_cut`): the smallest one that flags every kind of
  absent question at the 27B's rate; what it keeps follows.
- **The choice** of a candidate (`choose_found`), of prose's last step
  (`choose_last_step`) and of the records' narrowing (`choose_narrowing`).
- **The floors** (`judge_route`): the 27B's, as proportions, each with the
  number of questions it held by.
- **The ladder** (`ladder_limit`), and a prose window that keeps its gold
  paragraphs whole (`paragraph_window`).
"""

import math
import random

# ---------------------------------------------------------------------------
# found
# ---------------------------------------------------------------------------

# In the order registered; a tie goes to the fewer prefills, then the earlier.
CANDIDATES = ("none", "undetermined", "picked", "pick", "heads")

# Which candidates a route can read: the heads' share needs the heads.
def candidates_for(arm, route):
    if arm == "shortlist" and route == "read":
        return CANDIDATES
    return tuple(c for c in CANDIDATES if c != "heads")


def prefills(candidate, family, step="plain"):
    """The prefills one question's last request costs under `candidate`
    and prose's last step `step` (`plain`: the choice over the candidates;
    `paragraph-choice` and `paragraph-heads`: a paragraph `choice` first).
    The plain `choice` is asked by every candidate but `undetermined`, which
    reads its pick from its own request."""
    before = {"plain": 0, "paragraph-choice": 2, "paragraph-heads": 1}[step]
    if candidate == "undetermined":
        return before + 1
    extra = {"none": 2 if family == "logs" else 1, "picked": 1, "pick": 0, "heads": 0}[candidate]
    return (1 if before == 0 else before) + extra


def found_of(candidate, family, answers, pick):
    """`found` for one question under `candidate`, from its answers:

    - `none`: the 27B's -- `1 - p_none` of the `choice` asked again with the
      "none" option, and for a log averaged with the yes/no's `p_yes`
      (`ignis_core::locate::found_log`, `found_by_none`);
    - `undetermined`: `1 -` the undetermined option's share in the `choice`
      asked under `hidden`;
    - `picked`: the yes/no "does the picked segment answer" -- its `p_yes`;
    - `pick`: the pick's own probability (`answers["pick_p"]`);
    - `heads`: the pick's heads' reading standardized over the candidates
      (`answers["heads_z"][pick]`).

    `None` when an answer it needs is missing."""
    a = answers
    if candidate == "none":
        if a.get("p_none") is None:
            return None
        if family == "logs":
            if a.get("p_yes") is None:
                return None
            return (1.0 - a["p_none"] + a["p_yes"]) / 2.0
        return 1.0 - a["p_none"]
    if candidate == "undetermined":
        u = a.get("undetermined")
        return None if u is None else 1.0 - u
    if candidate == "picked":
        return (a.get("picked") or {}).get(str(pick))
    if candidate == "pick":
        return a.get("pick_p")
    if candidate == "heads":
        z = a.get("heads_z")
        return None if z is None else z.get(str(pick))
    raise ValueError(candidate)


def heads_z(scores):
    """Each candidate's reading score standardized over the candidates
    (`{segment: z}`), what the heads' share reads at the pick."""
    values = list(scores.values())
    mu = sum(values) / len(values)
    sd = math.sqrt(sum((v - mu) ** 2 for v in values) / len(values)) + 1e-12
    return {str(s): (v - mu) / sd for s, v in scores.items()}


# The 27B's rates for the absent questions `found` must flag: spec 22's
# rules 6-8 (logs: target removed, written absent; prose: gold removed,
# another window; records).
FLAG_RATES = {
    "logs": {"removed": 0.60, "authored": 0.65},
    "prose": {"deleted": 0.50, "cross": 0.90},
    "records": {"absent": 0.90},
}
KEPT_RATE = 0.95


def choose_cut(present, absent, rates):
    """The cut on one candidate's calibration values: the smallest that
    flags (`found < cut`) each kind of absent question at its rate.
    `present` are the values of the questions whose pick is right,
    `absent` {kind: values}; a kind with no question constrains nothing.
    Returns (cut, kept): the cut halfway between the value it must exceed
    and the next value above it, and the right picks it keeps
    (`found >= cut`)."""
    floor = -math.inf
    for kind, values in absent.items():
        if not values:
            continue
        need = math.ceil(rates[kind] * len(values) - 1e-9)
        if need <= 0:
            continue
        floor = max(floor, sorted(values)[need - 1])
    if floor == -math.inf:
        cut = -math.inf
    else:
        above = sorted(v for vs in (present, *absent.values()) for v in vs if v > floor)
        cut = (floor + above[0]) / 2.0 if above else floor + 1e-9 * (1.0 + abs(floor))
    kept = sum(1 for v in present if v >= cut)
    return cut, kept


def right_count(rows, cut):
    """Right questions: the pick names a target and `found >= cut`."""
    return sum(1 for r in rows if r["pick_right"] and r["found"] is not None and r["found"] >= cut)


def found_values(rows):
    """Calibration rows' `found`: the right picks', and each kind of absent
    question's."""
    present = [r["found"] for r in rows if not r.get("absent") and r["pick_right"]]
    absent = {}
    for r in rows:
        if r.get("absent"):
            absent.setdefault(r["absent"], []).append(r["found"])
    return present, absent


def cut_figures(rows, rates):
    """One candidate's cut on its calibration rows -- present ones
    `{"pick_right", "found"}`, absent ones `{"absent": kind, "found"}`, every
    `found` read -- and what it keeps: the right questions (the pick names a
    target, `found >= cut`), the right picks it keeps, the right picks, the
    present questions and each kind's flagged."""
    present, absent = found_values(rows)
    return figures_at(choose_cut(present, absent, rates)[0], rows, present, absent)


def figures_at(cut, rows, present, absent):
    """What `cut` keeps and flags on calibration rows (`cut_figures`), whose
    right picks' values are `present` and absent ones' `absent`."""
    return {"cut": cut, "right": right_count(rows, cut), "kept": sum(1 for v in present if v >= cut),
            "right_picks": len(present),
            "present": sum(1 for r in rows if not r.get("absent")),
            "flagged": {k: {"hits": sum(1 for v in vs if v < cut), "n": len(vs)} for k, vs in absent.items()}}


def choose_found(by_candidate, rates, costs):
    """One candidate and its cut for a route of a kind and file.
    `by_candidate[c]` holds its calibration rows -- present ones
    `{"pick_right", "found"}`, absent ones `{"absent": kind, "found"}` --
    and `costs[c]` its prefills. The candidate whose cut keeps the most
    right picks (right questions) goes; a tie to the fewer prefills, then
    to the earlier registered. A candidate missing an answer on any row is
    out. Returns (candidate, cut, table of every candidate's figures)."""
    table = {}
    for c, rows in by_candidate.items():
        if any(r["found"] is None for r in rows):
            table[c] = {"eligible": False}
            continue
        table[c] = {"eligible": True, **cut_figures(rows, rates), "prefills": costs[c]}
    eligible = [c for c in CANDIDATES if c in table and table[c]["eligible"]]
    if not eligible:
        return None, None, table
    best = min(eligible, key=lambda c: (-table[c]["right"], table[c]["prefills"], CANDIDATES.index(c)))
    return best, table[best]["cut"], table


# ---------------------------------------------------------------------------
# prose's last step, records' narrowing
# ---------------------------------------------------------------------------

LAST_STEPS = ("plain", "paragraph-choice", "paragraph-heads")


def choose_last_step(rows):
    """`rows[step]` = [{"gold": bool, "f1": float}] over the present
    calibration questions: the step with the most gold sentences picked,
    a tie to the higher mean pointer F1, then the earlier registered."""
    def key(step):
        r = rows[step]
        return (-sum(x["gold"] for x in r), -(sum(x["f1"] for x in r) / max(1, len(r))), LAST_STEPS.index(step))
    return min((s for s in LAST_STEPS if s in rows), key=key)


NARROWINGS = ("end", "end+sum")


def choose_narrowing(recall):
    """`recall[reading]` = targets among the first 16 on the calibration
    sets: the most, a tie to the control (`end`)."""
    return min((n for n in NARROWINGS if n in recall), key=lambda n: (-recall[n], NARROWINGS.index(n)))


def standardized(scores, candidate):
    """A reading's scores standardized over the candidates (others -inf)."""
    xs = [s for s, c in zip(scores, candidate) if c]
    mu = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / len(xs)) + 1e-12
    return [(s - mu) / sd if c else -math.inf for s, c in zip(scores, candidate)]


def end_plus_sum(end, total, candidate):
    """Records' second narrowing: the end reading and the sum reading, each
    standardized over the candidates, summed."""
    a, b = standardized(end, candidate), standardized(total, candidate)
    return [x + y if c else -math.inf for x, y, c in zip(a, b, candidate)]


# ---------------------------------------------------------------------------
# the floors
# ---------------------------------------------------------------------------

RIGHT_RATES = {"logs": 0.85, "prose": 0.85, "records": 0.90}
SHORT_RATES = {"logs": 39 / 43, "records": 44 / 46, "prose": 56 / 67}
RECALL_RATE = 0.95          # prose, the shortlist: a gold sentence among the first 16
F1_FLOOR = 0.75             # prose: the served pointers' mean paragraph F1
LEAST = 10                  # a floor is judged on at least this many questions


def held_by(hits, n, rate):
    """How many questions a rate floor held by (negative: missed by)."""
    return hits - math.ceil(rate * n - 1e-9)


def rate_floor(name, hits, n, rate):
    judged = n >= LEAST
    return {"floor": name, "hits": hits, "n": n, "rate": rate, "judged": judged,
            "held_by": held_by(hits, n, rate) if n else None,
            "pass": (not judged) or hits >= rate * n - 1e-9}


def paragraph_of(lines):
    out, p = [], 0
    for i, line in enumerate(lines):
        if line == "" and i > 0:
            p += 1
        out.append(p)
    return out


def paragraph_f1(pointers, targets, lines):
    """The pointers' paragraphs against the gold sentences' paragraphs
    (`r3_judge.paragraph_f1`); no pointer is 0."""
    if not pointers:
        return 0.0
    of = paragraph_of(lines)
    got, gold = {of[s] for s in pointers}, {of[t] for t in targets}
    both = len(got & gold)
    if not both:
        return 0.0
    p, r = both / len(got), both / len(gold)
    return 2 * p * r / (p + r)


def judge_route(family, rows, short_rows, cut, *, with_found=True, recall=None, compare=None):
    """Every floor of one kind on one route of one arm and file.

    `rows`: the long fresh set's questions, each `{"absent": kind or None,
    "pick_right", "found", "f1"}` (`f1` for prose, from the served
    pointers); `short_rows`: the short fresh set's present questions of the
    family; `cut`: `found`'s cut (ignored `with_found=False`, the fallback:
    a right pick is right, nothing is flagged); `recall`: prose's gold in
    the first 16 (hits, n), the shortlist only; `compare`: the short set's
    (right, labelled-alone right) where the shortlist must be right at
    least as often as the labelled `choice` alone.
    """
    def right(r):
        return r["pick_right"] and (not with_found or (r["found"] is not None and r["found"] >= cut))

    present = [r for r in rows if not r.get("absent")]
    floors = [rate_floor(f"{family} right", sum(right(r) for r in present), len(present), RIGHT_RATES[family])]
    floors.append(rate_floor(f"{family} short states right", sum(right(r) for r in short_rows), len(short_rows),
                             SHORT_RATES[family]))
    if with_found:
        picked = [r for r in present if r["pick_right"]]
        floors.append(rate_floor(f"{family} found kept", sum(right(r) for r in picked), len(picked), KEPT_RATE))
        for kind, rate in FLAG_RATES[family].items():
            absent = [r for r in rows if r.get("absent") == kind]
            flagged = sum(1 for r in absent if r["found"] is not None and r["found"] < cut)
            floors.append(rate_floor(f"{family} {kind} flagged", flagged, len(absent), rate))
    if family == "prose":
        # the served pointers: an answer below the cut names none
        named = lambda r: not with_found or (r["found"] is not None and r["found"] >= cut)
        f1 = [r["f1"] if named(r) else 0.0 for r in present]
        mean = sum(f1) / len(f1) if f1 else 0.0
        floors.append({"floor": "prose pointers' paragraph F1", "value": round(mean, 4), "n": len(f1),
                       "rate": F1_FLOOR, "judged": len(f1) >= LEAST, "pass": len(f1) < LEAST or mean >= F1_FLOOR})
        if recall is not None:
            floors.append(rate_floor("prose gold in the first 16", recall[0], recall[1], RECALL_RATE))
    if compare is not None:
        mine, alone = compare
        floors.append({"floor": f"{family} short states: right at least as often as the labelled choice alone",
                       "hits": mine, "alone": alone, "held_by": mine - alone, "judged": True, "pass": mine >= alone})
    return {"pass": all(f["pass"] for f in floors), "floors": floors}


# ---------------------------------------------------------------------------
# the labelled `choice` alone: the ladder and its windows
# ---------------------------------------------------------------------------

RUNGS = (4, 8, 16, 32, 64, 128, 256)
USEFUL = 16


def ladder_limit(passed):
    """`passed` = {rung: bool} over the rungs asked: the largest rung at
    which it and every smaller one asked passed; `None` when the smallest
    failed. A limit under `USEFUL` is a miss."""
    supported = None
    for n in sorted(passed):
        if not passed[n]:
            break
        supported = n
    return supported


def paragraphs_of(lines):
    """Each paragraph's (first, last) line, between empty lines."""
    spans, start = [], None
    for i, line in enumerate(list(lines) + [""]):
        if line != "" and start is None:
            start = i
        if line == "" and start is not None:
            spans.append((start, i - 1))
            start = None
    return spans


def paragraph_window(lines, targets, n, seed):
    """A prose window of at most `n` candidates (sentences, not `# ` titles)
    that keeps each gold paragraph whole: the paragraphs holding a target
    first, then the state's other paragraphs in a seeded random order, each
    whole, while they fit; the paragraphs in document order, one empty line
    apart. Returns (window lines, targets in it) or `None` when the gold
    paragraphs alone pass `n`, or fewer than 2 candidates fit."""
    spans = paragraphs_of(lines)
    count = [sum(1 for i in range(a, b + 1) if lines[i].strip() and not lines[i].startswith("# "))
             for a, b in spans]
    gold = sorted({p for p, (a, b) in enumerate(spans) for t in targets if a <= t <= b})
    total = sum(count[p] for p in gold)
    if total > n:
        return None
    rng = random.Random(seed)
    others = [p for p in range(len(spans)) if p not in gold and count[p] > 0]
    rng.shuffle(others)
    chosen = list(gold)
    for p in others:
        if total + count[p] <= n:
            chosen.append(p)
            total += count[p]
        if total == n:
            break
    if total < 2:
        return None
    out, local = [], []
    for p in sorted(chosen):
        a, b = spans[p]
        if out:
            out.append("")
        for i in range(a, b + 1):
            if i in targets:
                local.append(len(out))
            out.append(lines[i])
    return out, local


# ---------------------------------------------------------------------------
# GitHub #1022: a second arm for the NVFP4 file's records
# ---------------------------------------------------------------------------

# The pick made by the plain labelled `choice` over the shortlist, as the
# trellis file's records are picked, and `found` read apart from it: one minus
# the undetermined option's share in the same `choice` asked once more under
# `hidden` over the same labelled text. Not one of GitHub #1019's candidates,
# whose registered choice stays as it was.
APART = "undetermined-apart"


def apart_rows(plain, hidden):
    """One route's rows for `APART`: each question's pick from `plain` (the
    rows a candidate read from the plain `choice`, `{"id", "absent",
    "pick_right", "found"}`) and its `found` from `hidden` (the
    `undetermined` candidate's rows of the same questions), matched by `id`.
    A question either leaves unanswered is unanswered, as `locate_found`
    marks one."""
    by_id = {r["id"]: r for r in hidden}
    out = []
    for r in plain:
        h = by_id.get(r["id"])
        unanswered = bool(r.get("unanswered") or h is None or h.get("unanswered"))
        out.append({"id": r["id"], "absent": r["absent"], "pick_right": bool(r["pick_right"]) and not unanswered,
                    "found": None if unanswered else h["found"], "unanswered": unanswered})
    return out


def apart_cut(rows, rates):
    """The arm's cut on its calibration rows (`apart_rows`), chosen as
    GitHub #1019 chose every candidate's (`cut_figures`, an unanswered row
    left out): the smallest that flags each kind of absent question at its
    rate in `rates`. Returns the cut and what it keeps, as `cut_figures`."""
    return cut_figures([r for r in rows if not r.get("unanswered")], rates)


# ---------------------------------------------------------------------------
# GitHub #1029: a higher cut for logs
# ---------------------------------------------------------------------------

def keep_all_cut(present, absent):
    """The cut that flags the most absent calibration questions while it keeps
    every right pick: halfway between the lowest of `present` and the next
    absent value below it, as `choose_cut` sits between two values, or that
    pick's own value where no absent question is below it."""
    lowest = min(present)
    below = [v for vs in absent.values() for v in vs if v < lowest]
    return (lowest + max(below)) / 2.0 if below else lowest


def keep_all_figures(rows):
    """`keep_all_cut` on a route's calibration rows and what it keeps, as
    `cut_figures`."""
    present, absent = found_values(rows)
    return figures_at(keep_all_cut(present, absent), rows, present, absent)
