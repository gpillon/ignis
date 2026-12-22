"""A `locate` calibration for a new file, step by step (GitHub #992): the
vote's heads and the shortlist's end heads, chosen on calibration dumps, read
on fresh ones, and judged by bars a finding registers before the first run.

The 27B's vote was chosen by spec 19 phase 0's procedure (`profiles.py`,
README "Recalibrating for a new artifact"); its end heads came from
exploratory scripts with no written step. This is both, as one tool, on the
reading the endpoint serves: the copy scaffold `s2`, less its content-free
twin `s2-na`. A dump needs those two prefills only
(`IGNIS_LOCATE_VARIANTS=s2,s2-na`).

    extract  a harness dump (+ its manifest) -> every head's per-segment
             features, so the dump's scores can be deleted
    choose   calibration features -> the vote (its K and heads) and the end
             heads (their K and heads)
    rank     fresh features + the choice -> each question's vote and shortlist
    ask      the shortlist's last labelled `choice` through a running
             server's `/v1/decide`
    judge    rank + labelled route + asks -> the registered rules

Per question, every head, per segment, on the span softmax
(`key_features`): `share`, the copy scaffold's mass on the segment;
`sum`, that mass less the twin's (the lift); `last`, `sep` and `next1`, the
lift at the segment's last key, at its separator keys and at the next
segment's first key. A head whose row read no key of the span (past 2,051
keys, the `read` capture of a layer whose indexer listed none of it) has no
features there: it abstains.

The choices (written before the study's first run, GitHub #992):

- **The vote**: heads ranked by their training hits as one-head readings
  (the segment with the largest `sum` lift; ties to the larger mean `share`
  on the target), K in `VOTE_KS` by 5-fold cross-validated hits of the vote
  (`score.vote_reading`'s rule: each head names its winner, the most-voted
  segment wins, a tie to the best-ranked head), ties to the fewer heads;
  then the K best on every calibration question.
- **The end heads**: heads ranked by their best one-head training hits at
  one closing position -- the largest `last`, `sep` or `next1` lift -- ties
  to the larger sum of the three's hits, then the lower head; K in
  `END_KS` by 5-fold cross-validated hits of the end reading
  (`golden22.reading_scores`: `last + sep + next1` lifts standardized per
  head over the segments, summed), ties to the fewer heads.
- **The shortlist** (ADR 0042): prose by the sum reading of the vote's heads
  (the sum heads), logs and records by the end reading of the end heads;
  candidates are the segments that own keys, less a prose title line; the
  first `SHORTLIST_LEN` by score, in document order (`golden22.shortlist`),
  go to a labelled `choice` rendered as the endpoint renders its last
  request (`crates/core/src/locate/render.rs`).
"""

import argparse
import hashlib
import json
import os
import time
import urllib.request

import numpy as np

import score

VOTE_KS = (1, 3, 5, 8, 16, 32)
END_KS = (8, 16, 32)
FOLDS = 5
SHORTLIST_LEN = 16
POINTER_SHARE = 0.05
DENSE_KEYS = 2051          # the attention reads every key up to here, a list past it
FEATURES = ("share", "sum", "last", "sep", "next1")


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, value):
    with open(path, "w", encoding="utf-8", newline="") as f:
        json.dump(value, f, indent=1)


# ---------------------------------------------------------------------------
# The research's arithmetic, as the served port reads it: `zd_cache.key_features`,
# `zd_offline.zsum` and `golden22.shortlist`, copied here because those modules
# read the 27B's research files when imported; held to the golden cases
# `crates/core/src/locate/reading.rs` is held to (test_calibrate.py).
# ---------------------------------------------------------------------------

def key_features(q, keys, span):
    """Per-segment features of rows `q` [H, span] (pre-softmax scores): the
    softmax mass on its keys (`sum`), on its last key (`last`), on the keys
    between it and the next owned segment (`sep`) and on that segment's first
    key (`next1`); nan for a segment that owns none."""
    e = np.exp(q - q.max(axis=1, keepdims=True))
    p = e / e.sum(axis=1, keepdims=True)
    cum = np.concatenate([np.zeros((p.shape[0], 1)), np.cumsum(p, axis=1)], axis=1)
    owned = [(j, k) for j, k in enumerate(keys) if k is not None]
    out = {name: np.full((p.shape[0], len(keys)), np.nan) for name in ("sum", "last", "sep", "next1")}
    for n, (j, (a, b)) in enumerate(owned):
        nxt = owned[n + 1][1][0] if n + 1 < len(owned) else span
        out["sum"][:, j] = cum[:, b] - cum[:, a]
        out["last"][:, j] = p[:, b - 1]
        out["sep"][:, j] = cum[:, nxt] - cum[:, b]
        out["next1"][:, j] = p[:, nxt] if nxt < span else 0.0
    return out


def zsum(lift):
    """Each head's lift standardized over the segments; nan -> -1e3."""
    mu = np.nanmean(lift, axis=1, keepdims=True)
    sd = np.nanstd(lift, axis=1, keepdims=True) + 1e-12
    return np.nan_to_num((lift - mu) / sd, nan=-1e3)


def first_k(scores, candidate, k):
    """The first `k` candidates by score (a tie keeps the earlier segment),
    in document order."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    return sorted(int(i) for i in [i for i in order if candidate[i]][:k])


# ---------------------------------------------------------------------------
# extract
# ---------------------------------------------------------------------------

def texts_of(state):
    """Each segment's text as the endpoint shows it in a labelled line: a
    string's lines; an array's elements, a string as itself and anything
    else as its spaced JSON."""
    if isinstance(state, str):
        return state.split("\n")
    return [item if isinstance(item, str) else json.dumps(item, ensure_ascii=False) for item in state]


def question_features(s2, na, keys, span):
    """[H, span] scores of the copy scaffold and its twin -> the features."""
    fq, fn = key_features(s2, keys, span), key_features(na, keys, span)
    out = {"share": fq["sum"]}
    for name in ("sum", "last", "sep", "next1"):
        out[name] = fq[name] - fn[name]
    return {k: v.astype(np.float32) for k, v in out.items()}


def extract(args):
    meta = read_json(args.dump)
    score.set_geometry(meta)
    if not {"s2", "s2-na"} <= set(score.VARIANTS):
        raise SystemExit(f"{args.dump}: the dump holds {score.VARIANTS}, not s2 and s2-na")
    base = os.path.dirname(args.dump)
    with open(os.path.join(base, meta["rows_file"]), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    questions = {q["id"]: q for q in read_json(os.path.join(args.set, "manifest.json"))["questions"]}
    raw = np.memmap(os.path.join(base, meta["bin_file"]), dtype="<f2", mode="r")
    arrays, out_rows = {}, []
    for i, row in enumerate(rows):
        span = row["span"][1]
        keys = [None if k is None else (k[0], k[1]) for k in row["keys"]]

        def block(variant):
            off = row["variants"][variant]["offset"]
            b = np.asarray(raw[off:off + score.N_HEADS * span], dtype=np.float64).reshape(score.N_HEADS, span)
            # a row with no key read: no softmax, the head abstains
            return np.where(np.isneginf(b).all(axis=1, keepdims=True), np.nan, b)

        with np.errstate(invalid="ignore"):
            feats = question_features(block("s2"), block("s2-na"), keys, span)
        for name, value in feats.items():
            arrays[f"{i}/{name}"] = value
        q = questions[row["id"]]
        texts = texts_of(q["state"])
        prose = row["family"] == "prose"
        out_rows.append({
            "id": row["id"], "family": row["family"], "split": row["split"], "kind": row.get("kind"),
            "absent": row["absent"], "targets": row["targets"], "segments": len(keys),
            "owned": [k is not None for k in keys],
            "candidate": [k is not None and not (prose and texts[j].startswith("# ")) for j, k in enumerate(keys)],
            "span": span, "tier": q.get("segments"), "window": q.get("window"),
            "prompt_tokens": row["variants"]["s2"]["prompt_tokens"],
            "read_keys": row["variants"]["s2"]["read_keys"],
            "na_reused": bool(row["variants"]["s2-na"].get("reused")),
            "unread_heads": int(np.isnan(feats["share"]).all(axis=1).sum()),
        })
        if (i + 1) % 20 == 0:
            print(f"  {meta['set']}: {i + 1}/{len(rows)}", flush=True)
    header = {"set": meta["set"], "reading": meta.get("reading", "read"), "artifact": meta.get("artifact"),
              "kv": meta.get("kv"), "layers": score.LAYER_NAMES, "q_heads": score.HEADS,
              "alphabet": meta.get("alphabet"), "rows": out_rows}
    np.savez_compressed(args.out, header=np.array(json.dumps(header)), **arrays)
    print(f"{meta['set']} ({header['reading']}): {len(out_rows)} questions -> {args.out}")


OPEN = []


class Features:
    """One extract: its header, rows and per-question arrays (read lazily;
    `close_all` lets the files go)."""

    def __init__(self, path):
        self.npz = np.load(path)
        OPEN.append(self.npz)
        self.header = json.loads(str(self.npz["header"]))
        self.rows = self.header["rows"]
        for i, row in enumerate(self.rows):
            row["i"], row["src"] = i, self

    def get(self, row, name):
        return self.npz[f"{row['i']}/{name}"]


def close_all():
    while OPEN:
        OPEN.pop().close()


def load(paths):
    feats = [Features(p) for p in paths]
    shapes = {(tuple(f.header["layers"]), f.header["q_heads"]) for f in feats}
    if len(shapes) != 1:
        raise SystemExit(f"the extracts have {len(shapes)} geometries")
    readings = {f.header["reading"] for f in feats}
    if len(readings) != 1:
        raise SystemExit(f"the extracts mix the readings {sorted(readings)}")
    layers, heads = shapes.pop()
    score.set_geometry({"layers": list(layers), "q_heads": heads})
    return [row for f in feats for row in f.rows]


# ---------------------------------------------------------------------------
# readings
# ---------------------------------------------------------------------------

def finite(x):
    return np.where(np.isfinite(x), x, -np.inf)


def winners(lift, owned):
    """Each head's segment with the largest lift among the owned ones, -1
    for a head that read none."""
    x = np.where(np.asarray(owned)[None, :], finite(lift), -np.inf)
    w = x.argmax(axis=1)
    return np.where(np.isfinite(x.max(axis=1)), w, -1)


def vote(lift, owned, heads):
    """`score.vote_reading` on the lifts of `heads` (best first): the
    most-voted segment, a tie to the one the best-ranked head names; the
    winner, its share of the votes and the ranking of the voted segments."""
    w = winners(lift[heads], owned)
    votes, best = {}, {}
    for rank, s in enumerate(int(x) for x in w):
        if s < 0:
            continue
        votes[s] = votes.get(s, 0) + 1
        best.setdefault(s, rank)
    if not votes:
        return -1, 0.0, []
    order = sorted(votes, key=lambda s: (-votes[s], best[s]))
    return order[0], votes[order[0]] / len(heads), order


def reading(row, heads, kind):
    """The shortlist's reading over the segments (`golden22.reading_scores`
    on the extracted lifts): each head's lift standardized over the
    segments, summed over `heads`."""
    if kind == "end":
        lift = row["src"].get(row, "last")[heads] + row["src"].get(row, "sep")[heads] + row["src"].get(row, "next1")[heads]
    else:
        lift = row["src"].get(row, "sum")[heads]
    lift = lift.astype(np.float64)
    live = np.isfinite(lift).any(axis=1)
    if not live.any():
        return np.full(lift.shape[1], -1e9)
    return zsum(lift[live]).sum(axis=0)


def kind_of(row):
    return "sum" if row["family"] == "prose" else "end"


def hit_of(segment, row):
    return (not row["absent"]) and segment in row["targets"]


# ---------------------------------------------------------------------------
# choose
# ---------------------------------------------------------------------------

def fold_of(row):
    return int(hashlib.sha256(row["id"].encode() + row["src"].header["set"].encode()).hexdigest(), 16) % FOLDS


def vote_order(rows):
    """Every head, best first, as one-head readings of the `sum` lift."""
    hits = np.zeros(score.N_HEADS)
    share = np.zeros(score.N_HEADS)
    for row in rows:
        w = winners(row["src"].get(row, "sum"), row["owned"])
        hits += np.isin(w, row["targets"])
        share += np.nan_to_num(row["src"].get(row, "share")[:, row["targets"]].sum(axis=1))
    return [int(h) for h in np.lexsort((np.arange(score.N_HEADS), -share / max(1, len(rows)), -hits))]


def end_order(rows):
    """Every head, best first, by its best one-head hits at one closing
    position, then the sum of the three's, then the lower head."""
    hits = {p: np.zeros(score.N_HEADS) for p in ("last", "sep", "next1")}
    for row in rows:
        for p in hits:
            hits[p] += np.isin(winners(row["src"].get(row, p), row["owned"]), row["targets"])
    best = np.max([hits[p] for p in hits], axis=0)
    total = sum(hits.values())
    return [int(h) for h in np.lexsort((np.arange(score.N_HEADS), -total, -best))], best


def vote_hits(rows, heads):
    return sum(hit_of(vote(row["src"].get(row, "sum"), row["owned"], heads)[0], row) for row in rows)


def end_hits(rows, heads):
    return sum(hit_of(int(np.argmax(np.where(row["owned"], reading(row, heads, "end"), -np.inf))), row)
               for row in rows)


def cross_validate(rows, order_of, hits_of, ks):
    """Hits of each K over 5 folds, the heads ordered on the training folds."""
    out = {k: 0 for k in ks}
    for fold in range(FOLDS):
        train = [r for r in rows if fold_of(r) != fold]
        test = [r for r in rows if fold_of(r) == fold]
        order = order_of(train)
        for k in ks:
            out[k] += hits_of(test, order[:k])
    return out


def choose(args):
    rows = [r for r in load(args.cal) if not r["absent"]]
    vote_cv = cross_validate(rows, vote_order, vote_hits, VOTE_KS)
    k_vote = min(VOTE_KS, key=lambda k: (-vote_cv[k], k))
    vote_heads = vote_order(rows)[:k_vote]
    end_cv = cross_validate(rows, lambda t: end_order(t)[0], end_hits, END_KS)
    k_end = min(END_KS, key=lambda k: (-end_cv[k], k))
    order, best = end_order(rows)
    end_heads = order[:k_end]
    sets = sorted({r["src"].header["set"] for r in rows})
    choice = {
        "fitted_on": sets, "reading": rows[0]["src"].header["reading"], "artifact": rows[0]["src"].header["artifact"],
        "layers": score.LAYER_NAMES, "q_heads": score.HEADS, "present": len(rows),
        "vote": {"k": k_vote, "cv_hits": vote_cv, "heads": vote_heads, "names": [score.head_name(h) for h in vote_heads]},
        "end": {"k": k_end, "cv_hits": end_cv, "heads": end_heads, "names": [score.head_name(h) for h in end_heads],
                "one_head_hits": [int(best[h]) for h in end_heads]},
    }
    write_json(args.out, choice)
    print(f"{'+'.join(sets)} ({choice['reading']}), {len(rows)} present questions")
    print(f"  vote: K={k_vote} (cv hits {vote_cv})  {' '.join(choice['vote']['names'])}")
    print(f"  end:  K={k_end} (cv hits {end_cv})  {' '.join(choice['end']['names'])}")


# ---------------------------------------------------------------------------
# rank
# ---------------------------------------------------------------------------

def rank(args):
    choice = read_json(args.choice)
    rows = load(args.features)
    if rows[0]["src"].header["reading"] != choice["reading"]:
        raise SystemExit(f"the choice reads {choice['reading']}, the features {rows[0]['src'].header['reading']}")
    vote_heads, end_heads = choice["vote"]["heads"], choice["end"]["heads"]
    out = []
    for row in rows:
        w, conf, order = vote(row["src"].get(row, "sum"), row["owned"], vote_heads)
        kind = kind_of(row)
        s = reading(row, vote_heads if kind == "sum" else end_heads, kind)
        cand = row["candidate"]
        listed = first_k(s, cand, SHORTLIST_LEN)
        ranked = [int(j) for j in np.argsort(-s, kind="stable") if cand[j]]
        target_rank = min((ranked.index(t) + 1 for t in row["targets"] if t in ranked), default=None)
        out.append({
            "id": row["id"], "set": row["src"].header["set"], "family": row["family"], "split": row["split"],
            "kind": row["kind"], "absent": row["absent"], "targets": row["targets"], "segments": row["segments"],
            "candidates": int(sum(cand)), "tier": row["tier"], "window": row["window"], "span": row["span"],
            "prompt_tokens": row["prompt_tokens"], "dense": row["prompt_tokens"] <= DENSE_KEYS,
            "unread_heads": row["unread_heads"],
            "vote": {"winner": w, "hit": hit_of(w, row), "top3": order[:3], "confidence": conf,
                     "hit3": (not row["absent"]) and bool(set(order[:3]) & set(row["targets"]))},
            "reading": {"kind": kind, "top1": ranked[0] if ranked else None,
                        "hit": bool(ranked) and hit_of(ranked[0], row), "target_rank": target_rank},
            "shortlist": listed, "recall": (not row["absent"]) and bool(set(listed) & set(row["targets"])),
        })
    meta = {"choice": args.choice, "reading": choice["reading"], "artifact": choice["artifact"],
            "sets": sorted({r["set"] for r in out})}
    write_json(args.out, {"meta": meta, "questions": out})
    present = [r for r in out if not r["absent"]]
    print(f"{'+'.join(meta['sets'])} ({meta['reading']}): vote {sum(r['vote']['hit'] for r in present)}/{len(present)}, "
          f"reading {sum(r['reading']['hit'] for r in present)}, first {SHORTLIST_LEN} {sum(r['recall'] for r in present)}")


# ---------------------------------------------------------------------------
# ask
# ---------------------------------------------------------------------------

def labelled(lines, labels):
    """`render::labelled`: `label: line`, one per candidate."""
    return "\n".join(f"{label}: {line}" for label, line in zip(labels, lines))


def in_paragraphs(lines, candidates, labels):
    """`render::in_paragraphs`: each candidate inside its paragraph, the
    paragraphs in document order one blank line apart, the candidates
    labelled and every other line indented three spaces. Returns the text
    and the line each label names."""
    chosen = sorted(set(candidates))
    paragraphs = []
    for c in chosen:
        a = c
        while a > 0 and lines[a - 1] != "":
            a -= 1
        b = c
        while b + 1 < len(lines) and lines[b + 1] != "":
            b += 1
        if not paragraphs or paragraphs[-1][1] < a:
            paragraphs.append((a, b))
    out, named = [], []
    for a, b in paragraphs:
        if out:
            out.append("")
        for i in range(a, b + 1):
            if i in chosen:
                out.append(f"{labels[len(named)]}: {lines[i]}")
                named.append(i)
            else:
                out.append(f"   {lines[i]}")
    return "\n".join(out), named


def last_request(question, candidates, alphabet):
    """The shortlist's last `choice` as the endpoint asks it: its state, its
    labels and the segment each names."""
    texts = texts_of(question["state"])
    labels = alphabet[:len(candidates)]
    if question["family"] == "prose":
        text, named = in_paragraphs(texts, candidates, labels)
    else:
        named = sorted(candidates)
        text = labelled([texts[s].replace("\n", " ") for s in named], labels)
    body = {"state": text, "questions": {"q": {"type": "choice", "instructions": question["instruction"],
                                               "criteria": {label: None for label in labels}}}}
    return body, dict(zip(labels, named))


def post(url, body, timeout):
    request = urllib.request.Request(url + "/v1/decide", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.load(response)
    return payload, (time.perf_counter() - started) * 1e3


def ask(args):
    alphabet = read_json(args.alphabet)["alphabet"]
    asked = read_json(args.out) if os.path.exists(args.out) else {"answers": {}}
    manifests = {}
    for path in args.set:
        for q in read_json(os.path.join(path, "manifest.json"))["questions"]:
            manifests[q["id"]] = q
    n = 0
    for path in args.rank:
        for r in read_json(path)["questions"]:
            if r["absent"]:
                continue
            key = f"{r['id']}|{','.join(map(str, r['shortlist']))}"
            if key in asked["answers"]:
                continue
            q = manifests[r["id"]]
            body, names = last_request(q, r["shortlist"], alphabet)
            payload, ms = post(args.url, body, args.timeout)
            a = payload["answers"]["q"]
            if a.get("type") != "choice":
                raise SystemExit(f"{r['id']}: {a}")
            probabilities = {str(names[label]): p for label, p in a["probabilities"].items() if label in names}
            pick = names[a["choice"]]
            asked["answers"][key] = {"pick": pick, "probabilities": probabilities, "ms": ms,
                                     "input_tokens": payload["usage"]["input_tokens"]}
            n += 1
            print(f"  {r['id']:16} {len(names):2} candidates -> {pick} {'hit' if pick in r['targets'] else '   '} "
                  f"targets {r['targets']} ({ms:.0f} ms)", flush=True)
            if n % 20 == 0:
                write_json(args.out, asked)
    write_json(args.out, asked)
    print(f"{n} asked, {len(asked['answers'])} in {args.out}")


# ---------------------------------------------------------------------------
# judge
# ---------------------------------------------------------------------------

# The bars, registered before the first run (GitHub #992's finding): the 27B's
# vote (spec 18 rules 2-4, its floors as fixed on set D) and shortlist (spec 22
# rules 1, 2, 4, 5 and 11, spec 23's HP3).
VOTE_GAP_OVERALL, VOTE_GAP_PARAPHRASE = 5.0, 10.0
CEILING_POINTS = 5.0
VOTE_FLOORS = {"logs": (41, 43), "records": (43, 45), "prose": (58, 67)}
SHORT_FLOORS = {"logs": (39, 43), "records": (44, 46), "prose": (56, 67)}
LONG_BARS = {"logs": 0.85, "prose": 0.85, "records": 0.90}
RECALL_BAR = 0.95          # prose: a gold sentence among the heads' first 16
F1_BAR = 0.75              # prose: the paragraph pointers' mean F1
MAX_LABELLED = 256
LONG_TIERS = {"logs": {60: 0, 250: 1, 1000: 2}, "records": {20: 0, 80: 1, 300: 2}}


def pct(h, n):
    return 100.0 * h / n if n else float("nan")


def rate(h, n):
    return {"hits": int(h), "n": int(n), "pct": round(pct(h, n), 1)}


def paragraph_of(lines):
    out, p = [], 0
    for i, line in enumerate(lines):
        if line == "" and i > 0:
            p += 1
        out.append(p)
    return out


def paragraph_f1(pointers, targets, lines):
    """`r3_judge.paragraph_f1`: the pointers' paragraphs against the gold
    sentences' paragraphs."""
    if not pointers:
        return 0.0
    of = paragraph_of(lines)
    got, gold = {of[s] for s in pointers}, {of[t] for t in targets}
    both = len(got & gold)
    if not both:
        return 0.0
    precision, recall = both / len(got), both / len(gold)
    return 2 * precision * recall / (precision + recall)


def attach(questions, answers):
    for r in questions:
        a = answers.get(f"{r['id']}|{','.join(map(str, r['shortlist']))}")
        r["pick"] = a["pick"] if a else None
        r["right"] = a is not None and (not r["absent"]) and a["pick"] in r["targets"]
        r["pointers"] = sorted(int(s) for s, p in a["probabilities"].items() if p >= POINTER_SHARE) if a else []


def judge_short(questions, labelled):
    """The vote's rules and the shortlist's on short states, on one fresh
    `generate.py` set."""
    present = [r for r in questions if not r["absent"]]
    lab = {q["id"]: q for q in labelled["questions"]}
    both = [r for r in present if r["candidates"] <= MAX_LABELLED and r["id"] in lab]
    missing = [r["id"] for r in both if r["pick"] is None]

    def compare(rows, key):
        h, l = sum(key(r) for r in rows), sum(lab[r["id"]]["hit"] for r in rows)
        return {"n": len(rows), "reading": int(h), "labelled": int(l), "gap": round(pct(l, len(rows)) - pct(h, len(rows)), 2)}

    tiers = {}
    for t in (0, 1, 2):
        sub = [r for r in present if LONG_TIERS.get(r["family"], {}).get(r["segments"], 0) == t]
        tiers[t] = {**rate(sum(r["vote"]["hit"] for r in sub), len(sub)),
                    "max_span": max((r["span"] for r in questions
                                     if LONG_TIERS.get(r["family"], {}).get(r["segments"], 0) == t), default=0)}
    ceiling = 0
    for t in (1, 2):
        if tiers[t]["n"] and tiers[t]["pct"] >= tiers[0]["pct"] - CEILING_POINTS:
            ceiling = t
    max_keys = tiers[ceiling]["max_span"]
    floors = {}
    for f, (h0, n0) in VOTE_FLOORS.items():
        sub = [r for r in present if r["family"] == f and r["span"] <= max_keys]
        h = sum(r["vote"]["hit"] for r in sub)
        floors[f] = {**rate(h, len(sub)), "bar": f"{h0}/{n0}", "pass": bool(sub) and h * n0 >= h0 * len(sub)}
    overall = compare(both, lambda r: r["vote"]["hit"])
    paraphrase = compare([r for r in both if r["split"] == "paraphrase"], lambda r: r["vote"]["hit"])
    vote = {"rule2": {"overall": overall, "paraphrase": paraphrase,
                      "pass": overall["gap"] <= VOTE_GAP_OVERALL and paraphrase["gap"] <= VOTE_GAP_PARAPHRASE},
            "rule3": {"tiers": tiers, "ceiling_tier": ceiling, "max_keys": max_keys},
            "floors": floors}
    vote["pass"] = vote["rule2"]["pass"] and all(f["pass"] for f in floors.values())

    heads_part = compare(both, lambda r: r["right"])
    short = {}
    for f, (h0, n0) in SHORT_FLOORS.items():
        sub = [r for r in present if r["family"] == f]
        h = sum(r["right"] for r in sub)
        short[f] = {**rate(h, len(sub)), "bar": f"{h0}/{n0}", "pass": bool(sub) and h * n0 >= h0 * len(sub)}
    shortlist = {"heads_part": {**heads_part, "pass": heads_part["reading"] >= heads_part["labelled"]},
                 "short_states": short, "unasked": missing}
    shortlist["pass"] = shortlist["heads_part"]["pass"] and all(f["pass"] for f in short.values()) and not missing
    return {"vote": vote, "shortlist": shortlist}


def judge_long(questions, states):
    """The shortlist's rules on long fresh sets, per family."""
    present = [r for r in questions if not r["absent"]]
    out = {}
    for f, bar in LONG_BARS.items():
        sub = [r for r in present if r["family"] == f]
        if not sub:
            continue
        right = sum(r["right"] for r in sub)
        block = {"right": rate(right, len(sub)), "bar": bar, "pass": right >= bar * len(sub),
                 "recall16": rate(sum(r["recall"] for r in sub), len(sub)),
                 "unasked": [r["id"] for r in sub if r["pick"] is None]}
        if f == "prose":
            f1 = [paragraph_f1(r["pointers"], r["targets"], states[r["id"]]) for r in sub]
            block["paragraph_f1"] = round(float(np.mean(f1)), 4)
            block["pass"] = (block["pass"] and block["recall16"]["hits"] >= RECALL_BAR * len(sub)
                             and block["paragraph_f1"] >= F1_BAR)
        block["pass"] = block["pass"] and not block["unasked"]
        out[f] = block
    return out


def breakdown(questions):
    """Every figure by family, by length (`tier`) and by side of 2,051 keys."""
    present = [r for r in questions if not r["absent"]]
    out = {}
    for key in ("family", "tier", "dense", "split"):
        for value in sorted({str(r[key]) for r in present}):
            sub = [r for r in present if str(r[key]) == value]
            out[f"{key}={value}"] = {
                "n": len(sub), "vote": int(sum(r["vote"]["hit"] for r in sub)),
                "reading": int(sum(r["reading"]["hit"] for r in sub)),
                "recall16": int(sum(r["recall"] for r in sub)), "right": int(sum(r["right"] for r in sub)),
                "max_keys": max(r["span"] for r in sub)}
    return out


def judge(args):
    answers = read_json(args.asks)["answers"] if args.asks else {}
    report = {}
    if args.short:
        data = read_json(args.short)
        attach(data["questions"], answers)
        report["short"] = {"meta": data["meta"], **judge_short(data["questions"], read_json(args.labelled)),
                           "by": breakdown(data["questions"])}
    if args.long:
        questions, states, sets = [], {}, []
        for path in args.long:
            data = read_json(path)
            attach(data["questions"], answers)
            questions += data["questions"]
            sets += data["meta"]["sets"]
        for path in args.set:
            for q in read_json(os.path.join(path, "manifest.json"))["questions"]:
                if isinstance(q["state"], str):
                    states[q["id"]] = q["state"].split("\n")
        report["long"] = {"sets": sets, **judge_long(questions, states), "by": breakdown(questions)}
    write_json(args.out, report)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "by"} for k, v in report.items()}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract", help="a harness dump -> per-question features of every head")
    e.add_argument("--dump", required=True, help="the dump's .json (or -every.json)")
    e.add_argument("--set", required=True, help="the set directory the dump read (manifest.json)")
    e.add_argument("--out", required=True, help="the features' .npz")
    c = sub.add_parser("choose", help="calibration features -> the vote and the end heads")
    c.add_argument("--cal", nargs="+", required=True)
    c.add_argument("--out", required=True)
    r = sub.add_parser("rank", help="fresh features + the choice -> each question's vote and shortlist")
    r.add_argument("--choice", required=True)
    r.add_argument("--features", nargs="+", required=True)
    r.add_argument("--out", required=True)
    a = sub.add_parser("ask", help="the shortlist's last labelled choice through a running server")
    a.add_argument("--rank", nargs="+", required=True)
    a.add_argument("--set", nargs="+", required=True, help="the sets' directories (manifest.json)")
    a.add_argument("--alphabet", required=True, help="a dump's .json (its `alphabet`)")
    a.add_argument("--url", default="http://127.0.0.1:8000")
    a.add_argument("--timeout", type=float, default=600)
    a.add_argument("--out", required=True, help="the answers, kept between runs (a question asked is not asked again)")
    j = sub.add_parser("judge", help="the registered rules")
    j.add_argument("--short", help="rank of the fresh generate.py set")
    j.add_argument("--labelled", help="labelled.py on the same set")
    j.add_argument("--long", nargs="*", help="ranks of the long fresh sets")
    j.add_argument("--set", nargs="*", default=[], help="the long sets' directories (prose's paragraphs)")
    j.add_argument("--asks", help="ask's answers")
    j.add_argument("--out", required=True)
    args = ap.parse_args()
    {"extract": extract, "choose": choose, "rank": rank, "ask": ask, "judge": judge}[args.cmd](args)


if __name__ == "__main__":
    main()
