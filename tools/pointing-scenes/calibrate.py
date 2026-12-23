"""Calibrate a file's pointing heads from harness dumps, and read fresh scenes with them.

The 27B's head (spec 13) and head set (specs 14, 15) were chosen with
`engine_score.py` and `ensemble_score.py select` over dumps that fitted in
memory. This is the same procedure for any file, written for dumps of
Qwen4-35B-A3B's harness (`crates/server/tests/qwen4_attention_head_point_gpu.rs`,
GitHub #993) whose 4,096 px parts do not: each dump part is reduced once to
compact **features**, and everything after reads the features, so the dumps
can be deleted as soon as they are reduced. The geometry (`layers`, `q_heads`,
`grid`) is read from each dump's `.json`.

  features   one dump (or part) -> per scene and head: TAG's region point and
             share, the region's cells, the head's six highest cells with their
             scores and neighbours, the mass on the target and on the
             distractors; the scene's chain, box and reasoning.
               calibrate.py features <dump.json> <scene dir> --out <f.npz>
  fallback   blank priors' features -> the cells at least 5% of every head's
             peaks land on when there is nothing to find (plus the first and
             the last), per grid.
               calibrate.py fallback <blank f.npz> ... --out fallback.json
  choose     calibration features -> the pointing head (the region rule's
             inside rate on buttons, cross-validated) and the head set (the
             selection rule's thresholds, cross-validated on the anchored
             reading's points and boxes over buttons and rectangles).
               calibrate.py choose --buttons <f.npz> ... --rects <f.npz> ...
                   --fallback fallback.json --out heads.json
  read       fresh features -> per scene: the head's point and share, the
             set's point and extent, the chain's answer; and the tallies
             against the bars written before the run (`FLOORS`, `floors_at`).
               calibrate.py read --heads heads.json --set <name>
                   --points <f.npz> ... [--boxes <f.npz> ...] [--box-from point] --out <r.json>
  ladder     one file's `read` reports, a size each -> each reading's verdict
             by size, the sizes it is served from, and the size to read next
             (GitHub #1018: largest first, the first miss ends the ladder).
               calibrate.py ladder <r.json> ... --out <ladder.json>
  record     a calibration and a file's ladder -> the record the server reads
             (GitHub #1011), keyed to the file's content hash, with each
             reading's served size in image cells.
               calibrate.py record --heads heads.json --ladder <ladder.json> --out <record.json>

GitHub #1018 calibrates over every size at once: `choose` takes feature files
of several grids, pools their scenes (one pointing head, one set) and keeps
each grid's fallback cells and held-out counts apart.

Reading `read` dumps past 2,051 keys, a score of `-inf` (a key the attention
did not read) carries no mass: TAG's rule, the share and the argmax see only
the keys the attention read. Needs NumPy.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

import ensemble_score as es

TOP = 6                      # cells kept per head, best first: room for the fallback cells
FOLDS = 5
# The selection rule's thresholds the cross-validation chooses among (the 27B's
# rule is min layer 31 of 64, selectivity 0.8, mass 0.3: ensemble_score.py).
SELECTIVITY_GRID = (0.5, 0.6, 0.7, 0.8, 0.9)
MASS_GRID = (0.05, 0.1, 0.2, 0.3)
# The 27B's rule read at Qwen4-35B-A3B's depth, reported beside the chosen set:
# its layer 31 of 64 is 19.4 of 40, the attention layer 19 (six of ten
# attention layers, where the 27B's kept nine of sixteen).
REFERENCE_MIN_LAYER = 19

# The bars of GitHub #993, written before its first run
# (docs/findings/2026-12-22-qwen4-35b-a3bs-attention-heads-held-to-the-27bs-pointing-bars.md):
# the 27B's admission floors as rates of a set (spec 15's for the head set's
# point and box, spec 13's for the head alone), a count being the rate times
# the set's size, rounded up. Keyed by (regime, side).
FLOORS = {
    ("buttons", 1024): {"set_point": (225, 240), "set_box": (180, 240), "head_point": (221, 240)},
    ("buttons", 4096): {"set_point": (230, 240), "set_box": (230, 240), "head_point": (230, 240)},
    ("rectangles", 1024): {"set_point": (108, 120), "set_box": (108, 120)},
    ("rectangles", 4096): {"set_point": (54, 60), "set_box": (48, 60)},
}
TELLS_AUC = 0.80             # the 27B's region share told its misses at 0.80 (1,024 px) and 0.95 (4,096 px)
TELLS_MIN_MISSES = 5         # fewer misses than this and the share's AUC is not read

# GitHub #1018 (docs/findings/2026-12-23-qwen4-35b-a3bs-pointing-heads-by-image-size.md),
# written before its first run: the sizes it reads, in the order it reads
# them, largest first, a reading's ladder on a file ending at its first miss.
SIDES = (4096, 3072, 2560, 2048, 1536, 1280)
# The ends the 27B's floors were measured at; at a size between them a floor
# is the higher of the two ends' rates, for each set and reading.
FLOOR_ENDS = (1024, 4096)
# Qwen4-35B-A3B's image cell: 16 px patches merged 2x2.
CELL_PX = 32
# The readings a `read` can judge, by their names on the command line.
READINGS = {"set-point": "set point", "set-box": "set box", "pass-box": "set box in the point's pass",
            "head-point": "head point (buttons)"}


def floors_at(regime, side):
    """The floors of a set at `side`: the 27B's at either end (`FLOORS`), and at
    a size between, the higher of the two ends' rates for each reading."""
    if (regime, side) in FLOORS:
        return FLOORS[(regime, side)]
    lo, hi = FLOOR_ENDS
    assert lo < side < hi, f"no floor at {side} px: the 27B's floors span {lo} to {hi} px"
    a, b = FLOORS[(regime, lo)], FLOORS[(regime, hi)]
    return {k: max(a[k], b[k], key=lambda rate: rate[0] / rate[1]) for k in a if k in b}


def plain(o):
    """NumPy scalars as JSON's numbers."""
    return o.item() if hasattr(o, "item") else str(o)


def floor_count(rate, n):
    return math.ceil(rate[0] * n / rate[1] - 1e-9)


# ---------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------

def tag_region(scores, rows, cols):
    """TAG's rule as `read_head_map` (crates/core/src/pointing.rs) reads it,
    -inf carrying no mass: (x, y) in grid units, the share, the region's cells."""
    s = np.asarray(scores, dtype=np.float64)
    mass = np.exp(s - s.max())
    total = mass.sum()
    lo, hi = mass.min(), mass.max()
    if hi <= lo:
        return 0.5, 0.5, float(mass[0] / total), np.array([0])
    norm = (mass - lo) / (hi - lo)
    on = np.flatnonzero(norm >= es.REGION_THRESHOLD)
    onset = set(on.tolist())
    seen = set()
    best = None
    for start in on.tolist():
        if start in seen:
            continue
        seen.add(start)
        stack, region = [start], []
        while stack:
            k = stack.pop()
            region.append(k)
            r, c = divmod(k, cols)
            for n in ((k + cols) if r + 1 < rows else -1, (k - cols) if r > 0 else -1,
                      (k + 1) if c + 1 < cols else -1, (k - 1) if c > 0 else -1):
                if n >= 0 and n in onset and n not in seen:
                    seen.add(n)
                    stack.append(n)
        mean = norm[region].mean()
        if best is None or mean > best[0]:   # strictly greater: the first in raster order keeps a tie
            best = (mean, region)
    region = np.array(sorted(best[1]))
    w = norm[region]
    x = float((((region % cols) + 0.5) * w).sum() / w.sum())
    y = float((((region // cols) + 0.5) * w).sum() / w.sum())
    return x, y, float(mass[region].sum() / total), region


def finite_or_nan(v):
    return float(v) if v is not None and np.isfinite(v) else float("nan")


def scene_features(S, rows, cols, box, others, width, height):
    """S [heads, P] -> one scene's per-head features."""
    H = S.shape[0]
    f = {"tag": np.zeros((H, 2)), "share": np.zeros(H), "region": np.zeros((H, 4), np.int32),
         "region_cells": np.zeros(H, np.int32), "top": np.zeros((H, TOP), np.int32),
         "peak": np.zeros((H, TOP)), "nb": np.zeros((H, TOP, 4)),
         "mass_target": np.zeros(H), "mass_others": np.full(H, np.nan)}
    target = es.box_mask(box, rows, cols, width, height)
    other = None
    if others:
        other = np.zeros(rows * cols, bool)
        for o in others:
            other |= es.box_mask(o, rows, cols, width, height)
    for h in range(H):
        s = S[h].astype(np.float64)
        x, y, share, region = tag_region(s, rows, cols)
        f["tag"][h] = (x, y)
        f["share"][h] = share
        rr, cc = region // cols, region % cols
        f["region"][h] = (cc.min(), rr.min(), cc.max() + 1, rr.max() + 1)
        f["region_cells"][h] = len(region)
        # best first, the lower index first on a tie
        top = np.lexsort((np.arange(len(s)), -np.where(np.isfinite(s), s, -np.inf)))[:TOP]
        f["top"][h] = top
        f["peak"][h] = s[top]
        for t, k in enumerate(top):
            f["nb"][h, t] = [finite_or_nan(v) for v in es.neighbours(s, int(k), rows, cols)]
        p = np.exp(s - s.max())
        p /= p.sum()
        f["mass_target"][h] = p[target].sum()
        if other is not None:
            f["mass_others"][h] = p[other].sum()
    return f


def features(args):
    """One dump's features; with `--chain-only` its scenes' chains alone, read
    from its `.json` (GitHub #1018: the box question is asked for the chain's
    box, its heads are not read)."""
    meta = json.loads(Path(args.dump).read_text())
    rows, cols = meta["grid"]
    n, L, Hq, P = meta["shape"]
    assert P == rows * cols, f"shape {meta['shape']} against grid {meta['grid']}"
    man = json.loads((Path(args.scene_dir) / "manifest.json").read_text())
    by_id = {s["id"]: s for s in man["scenes"]}
    out = {k: [] for k in ("tag", "share", "region", "region_cells", "top", "peak", "nb", "mass_target", "mass_others")}
    if args.chain_only:
        out = {}
    else:
        raw = np.memmap(Path(args.dump).with_suffix(".bin"), dtype="<f2", mode="r")
        assert raw.size >= n * L * Hq * P, f"{args.dump}: the .bin holds {raw.size} scores, the .json names {n} scenes"
        raw = raw[: n * L * Hq * P].reshape(n, L * Hq, P)
    sizes = []
    for i, row in enumerate(meta["rows"]):
        sc = by_id[row["id"]]
        w, h = es.scene_size(sc, man["side"])
        sizes.append((w, h))
        if args.chain_only:
            continue
        study = sc.get("study") or {}
        others = [o for o in (study.get("others") or []) if o]
        f = scene_features(np.asarray(raw[i], dtype=np.float32), rows, cols, row["box"], others, w, h)
        for k in out:
            out[k].append(f[k])
    reasoning = [r.get("reasoning") or {} for r in meta["rows"]]
    np.savez_compressed(
        args.out,
        **{k: np.stack(v) for k, v in out.items()},
        content_hash=np.array(meta.get("content_hash") or ""),
        artifact=np.array(meta.get("artifact") or ""),
        ids=np.array([r["id"] for r in meta["rows"]]),
        kinds=np.array([str(r.get("kind")) for r in meta["rows"]]),
        boxes=np.array([r["box"] for r in meta["rows"]], dtype=np.float64),
        chain=np.array([r["chain"] for r in meta["rows"]], dtype=np.float64),
        first_p=np.array([r["first_digit_p"] for r in meta["rows"]], dtype=np.float64),
        reasoned=np.array([r.get("tokens", -1) for r in reasoning]),
        at_budget=np.array([bool(r.get("at_budget", False)) for r in reasoning]),
        sizes=np.array(sizes, dtype=np.float64),
        grid=np.array([rows, cols]),
        layers=np.array(meta["layers"]),
        q_heads=np.array(meta["q_heads"]),
        reading=np.array(meta.get("reading", "read")),
        ask=np.array(meta.get("ask", "point")),
        source=np.array(str(Path(args.dump).name)),
    )
    print(f"{Path(args.dump).name}: {n} scenes, grid {rows}x{cols}, "
          f"{'chains only' if args.chain_only else f'{L * Hq} heads'} -> {args.out}")


def load_features(paths):
    """Several feature files of one geometry, concatenated scene-wise."""
    parts = [dict(np.load(p, allow_pickle=False)) for p in paths]
    first = parts[0]
    for p, path in zip(parts[1:], paths[1:]):
        for k in ("grid", "layers", "q_heads", "reading", "ask"):
            assert np.array_equal(p[k], first[k]), f"{path}: {k} differs from {paths[0]}"
    out = {}
    for k, v in first.items():
        if v.ndim == 0 or k in ("grid", "layers", "q_heads"):
            out[k] = v
        else:
            out[k] = np.concatenate([p[k] for p in parts])
    return out


def load_pool(paths):
    """Feature files of one or more grids (GitHub #1018: one calibration over
    the scenes of every size): each grid's files joined scene-wise, the grids
    kept apart, in the order their first file came."""
    groups = {}
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            groups.setdefault(tuple(int(v) for v in z["grid"]), []).append(path)
    parts = [load_features(g) for g in groups.values()]
    for p in parts[1:]:
        for k in ("layers", "q_heads", "reading", "ask"):
            assert np.array_equal(p[k], parts[0][k]), f"{k} differs between the grids pooled"
    return parts


def offsets(parts):
    """Where each part's scenes start in the pool, and the pool's size last."""
    return np.cumsum([0] + [len(p["ids"]) for p in parts])


def split(scenes, offs):
    """Pooled scene indices -> each part's own."""
    scenes = np.asarray(scenes, dtype=int)
    return [scenes[(scenes >= a) & (scenes < b)] - a for a, b in zip(offs[:-1], offs[1:])]


def grid_name(F):
    rows, cols = (int(v) for v in F["grid"])
    return f"{rows}x{cols}"


def side_of(F):
    return int(round(F["sizes"][:, 0].max()))


def head_names(F):
    return [f"L{layer}.h{h}" for layer in F["layers"].tolist() for h in range(int(F["q_heads"]))]


# ---------------------------------------------------------------------------
# reading a scene: the head alone, the anchored set
# ---------------------------------------------------------------------------

def inside(p, b):
    return b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3]


def head_point(F, n, h):
    rows, cols = F["grid"]
    w, hh = F["sizes"][n]
    return F["tag"][n, h, 0] * w / cols, F["tag"][n, h, 1] * hh / rows


def set_cells(F, n, heads, excluded):
    """Each set head's best cell outside `excluded`, its peak and neighbours."""
    idx, peak, nb = [], [], []
    for h in heads:
        top = F["top"][n, h]
        t = next((t for t, k in enumerate(top) if int(k) not in excluded), len(top) - 1)
        idx.append(int(top[t]))
        peak.append(F["peak"][n, h, t])
        nb.append([None if np.isnan(v) else float(v) for v in F["nb"][n, h, t]])
    return idx, peak, nb


def read_set(F, n, anchor, heads, excluded):
    """Spec 15's anchored reading (`ensemble_score.read_anchored`), from features:
    (point, extent) in pixels; with no set head, the anchor's point and no extent."""
    rows, cols = (int(v) for v in F["grid"])
    w, hh = F["sizes"][n]
    cw, ch = w / cols, hh / rows
    ax, ay = F["tag"][n, anchor]
    a = np.array([ax * cw, ay * ch])
    if not heads:
        return (float(a[0]), float(a[1])), None
    idx, peak, nb = set_cells(F, n, heads, excluded)
    idx = np.asarray(idx)
    dx = np.array([es.sub_cell_offset(v[0], p, v[1]) for p, v in zip(peak, nb)])
    dy = np.array([es.sub_cell_offset(v[2], p, v[3]) for p, v in zip(peak, nb)])
    cells = np.stack([(idx % cols + 0.5 + dx) * cw, (idx // cols + 0.5 + dy) * ch], 1)
    d = np.hypot(*(cells - a).T)
    scale = max(float(np.median(d)), max(cw, ch))
    keep = d <= es.KEEP_RADIUS * scale
    kept = cells[keep]
    k = max(len(set(idx[keep].tolist())), es.ALLOWANCE_MIN_CELLS)
    g = es.ALLOWANCE_FLAT + es.ALLOWANCE_PER_N / k
    q = es.EXTENT_QUANTILE
    x0 = np.quantile(kept[:, 0], q) - g * cw
    y0 = np.quantile(kept[:, 1], q) - g * ch
    x1 = np.quantile(kept[:, 0], 1 - q) + g * cw
    y1 = np.quantile(kept[:, 1], 1 - q) + g * ch
    extent = (max(0.0, x0), max(0.0, y0), min(float(w), x1), min(float(hh), y1))
    return ((extent[0] + extent[2]) / 2, (extent[1] + extent[3]) / 2), extent


def excluded_cells(fallback, F):
    rows, cols = (int(v) for v in F["grid"])
    return set(fallback.get(f"{rows}x{cols}", [])) | {0, rows * cols - 1}


# ---------------------------------------------------------------------------
# fallback cells
# ---------------------------------------------------------------------------

def fallback(args):
    out = {}
    for path in args.blanks:
        F = load_features([path])
        rows, cols = (int(v) for v in F["grid"])
        counts = np.bincount(F["top"][:, :, 0].ravel(), minlength=rows * cols)
        cells = set(np.flatnonzero(counts >= es.FALLBACK_SHARE * counts.sum()).tolist()) | {0, rows * cols - 1}
        out[f"{rows}x{cols}"] = sorted(int(c) for c in cells)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"fallback cells {out} -> {args.out}")


# ---------------------------------------------------------------------------
# choosing the head and the set
# ---------------------------------------------------------------------------

def region_hits(F):
    """[heads, scenes]: TAG's point inside the target."""
    rows, cols = (int(v) for v in F["grid"])
    N, H = F["share"].shape
    w, h = F["sizes"][:, 0], F["sizes"][:, 1]
    x = F["tag"][:, :, 0] * (w / cols)[:, None]
    y = F["tag"][:, :, 1] * (h / rows)[:, None]
    b = F["boxes"]
    ok = (b[:, None, 0] <= x) & (x <= b[:, None, 2]) & (b[:, None, 1] <= y) & (y <= b[:, None, 3])
    return ok.T


def folds_of(n, folds, seed):
    order = np.random.default_rng(seed).permutation(n)
    return [order[f::folds] for f in range(folds)]


def pick_head(ok, scenes):
    """The head with the most region hits over `scenes`; the first on a tie."""
    return int(np.argmax(ok[:, scenes].sum(axis=1)))


def selection_stats(Rs, rect_scenes):
    """Per head, the median mass on the asked rectangle and on the others, over
    the pooled rectangles of every part of `Rs`."""
    asked = np.median(np.concatenate([R["mass_target"] for R in Rs])[rect_scenes], axis=0)
    other = np.median(np.concatenate([R["mass_others"] for R in Rs])[rect_scenes], axis=0)
    return asked, other


def select_heads(asked, other, layers, q_heads, min_layer, min_sel, min_mass):
    heads = []
    for i, (a, o) in enumerate(zip(asked, other)):
        if layers[i // q_heads] < min_layer:
            continue
        if a + o >= min_mass and a / max(a + o, 1e-12) >= min_sel:
            heads.append(i)
    return heads


def set_scores(Fs, scene_lists, anchor, heads, fallback):
    """Point hits + box hits (IoU >= 0.5) of the anchored reading, per part."""
    totals = []
    for F, scenes in zip(Fs, scene_lists):
        ex = excluded_cells(fallback, F)
        total = 0
        for n in scenes:
            point, extent = read_set(F, n, anchor, heads, ex)
            b = F["boxes"][n]
            total += inside(point, b)
            total += extent is not None and es.iou(extent, b) >= 0.5
        totals.append(total)
    return totals


def set_score(Fs, scene_lists, anchor, heads, fallback):
    """Point hits + box hits (IoU >= 0.5) of the anchored reading over the scenes."""
    return sum(set_scores(Fs, scene_lists, anchor, heads, fallback))


def choose_set(Bs, Rs, b_train, r_train, anchor, fallback):
    """The thresholds with the most point and box hits on the training scenes
    (pooled indices over the parts of `Bs` and `Rs`), the selection statistics
    taken from the training rectangles alone."""
    layers, q_heads = Rs[0]["layers"].tolist(), int(Rs[0]["q_heads"])
    asked, other = selection_stats(Rs, r_train)
    parts = Bs + Rs
    lists = split(b_train, offsets(Bs)) + split(r_train, offsets(Rs))
    best = None
    tried = set()
    for min_layer in layers:
        for min_sel in SELECTIVITY_GRID:
            for min_mass in MASS_GRID:
                heads = select_heads(asked, other, layers, q_heads, min_layer, min_sel, min_mass)
                key = tuple(heads)
                if key in tried:
                    continue
                tried.add(key)
                score = set_score(parts, lists, anchor, heads, fallback)
                if best is None or score > best[0]:
                    best = (score, (min_layer, min_sel, min_mass), heads)
    return best


def choose(args):
    """One pointing head and one head set over every grid given (GitHub #1018:
    the calibration scenes of every size pooled; one grid, as #993 ran it),
    each grid's fallback cells its own, and the held-out counts per grid."""
    Bs, Rs = load_pool(args.buttons), load_pool(args.rects)
    B = Bs[0]
    fb = json.loads(Path(args.fallback).read_text())
    names = head_names(B)
    okB = np.concatenate([region_hits(F) for F in Bs], axis=1)
    offB, offR = offsets(Bs), offsets(Rs)
    nB, nR = int(offB[-1]), int(offR[-1])
    fB, fR = folds_of(nB, args.folds, 0), folds_of(nR, args.folds, 1)
    grids = [grid_name(F) for F in Bs]
    by_grid = {g: {"side": side_of(F), "buttons": len(F["ids"]), "rects": 0, "head_held_out_hits": 0,
                   "set_held_out_hits": 0} for g, F in zip(grids, Bs)}
    for R in Rs:
        by_grid.setdefault(grid_name(R), {"side": side_of(R), "buttons": 0, "rects": 0, "head_held_out_hits": 0,
                                          "set_held_out_hits": 0})["rects"] = len(R["ids"])

    # the pointing head, cross-validated on the buttons
    picks, cv_hits = [], 0
    for f in range(args.folds):
        train = np.setdiff1d(np.arange(nB), fB[f])
        h = pick_head(okB, train)
        picks.append(names[h])
        cv_hits += int(okB[h, fB[f]].sum())
        for g, start, held in zip(grids, offB[:-1], split(fB[f], offB)):
            by_grid[g]["head_held_out_hits"] += int(okB[h, held + start].sum())
    anchor = pick_head(okB, np.arange(nB))
    best5 = np.argsort(-okB.sum(axis=1), kind="stable")[:5]
    print(f"pointing head: CV picks {picks} -> {cv_hits}/{nB} on held-out buttons; "
          f"on all: {names[anchor]} ({int(okB[anchor].sum())}/{nB})")
    print("  best heads on the calibration buttons:", ", ".join(f"{names[h]} ({int(okB[h].sum())})" for h in best5))

    # the head set, cross-validated on buttons and rectangles
    cv_set = []
    for f in range(args.folds):
        b_train = np.setdiff1d(np.arange(nB), fB[f])
        r_train = np.setdiff1d(np.arange(nR), fR[f])
        a = pick_head(okB, b_train)
        score, params, heads = choose_set(Bs, Rs, b_train, r_train, a, fb)
        held = set_scores(Bs + Rs, split(fB[f], offB) + split(fR[f], offR), a, heads, fb)
        for F, hits in zip(Bs + Rs, held):
            by_grid[grid_name(F)]["set_held_out_hits"] += hits
        cv_set.append({"fold": f, "anchor": names[a], "params": params, "heads": len(heads),
                       "held_out_hits": sum(held)})
    held_total = sum(c["held_out_hits"] for c in cv_set)
    score, params, heads = choose_set(Bs, Rs, np.arange(nB), np.arange(nR), anchor, fb)
    print(f"head set: CV folds {[(c['params'], c['heads']) for c in cv_set]} -> {held_total}/{2 * (nB + nR)} "
          f"held-out point + box hits; on all: thresholds {params}, {len(heads)} heads")
    for g, c in by_grid.items():
        c["set_held_out_of"] = 2 * (c["buttons"] + c["rects"])
        print(f"  {g} ({c['side']} px): head {c['head_held_out_hits']}/{c['buttons']} held-out buttons, "
              f"set {c['set_held_out_hits']}/{c['set_held_out_of']} held-out point + box hits")

    # the 27B's rule, its first layer at this model's depth, for reference
    layers, q_heads = Rs[0]["layers"].tolist(), int(Rs[0]["q_heads"])
    asked, other = selection_stats(Rs, np.arange(nR))
    half = REFERENCE_MIN_LAYER
    ref = select_heads(asked, other, layers, q_heads, half, es.SELECT_MIN_SELECTIVITY, es.SELECT_MIN_MASS)
    hashes = {str(F.get("content_hash", "")) for F in Bs + Rs}
    assert len(hashes) == 1, f"the calibration scenes come from several files: {hashes}"
    out = {
        "anchor": [int(B["layers"][anchor // q_heads]), int(anchor % q_heads)],
        "anchor_index": anchor,
        "heads": [[int(B["layers"][h // q_heads]), int(h % q_heads)] for h in heads],
        "head_indices": heads,
        "thresholds": {"min_layer": params[0], "min_selectivity": params[1], "min_mass": params[2]},
        "fallback_cells": fb,
        "artifact": str(B.get("artifact", "")),
        "artifact_content_hash": hashes.pop(),
        "cv": {"head_picks": picks, "head_held_out_hits": cv_hits, "buttons": nB,
               "set_folds": cv_set, "set_held_out_hits": held_total, "set_held_out_of": 2 * (nB + nR),
               "by_grid": by_grid},
        "reference_27b_rule": {"min_layer": half, "heads": [[int(B["layers"][h // q_heads]), int(h % q_heads)] for h in ref],
                               "head_indices": ref},
        "calibrated_on": {"buttons": [str(p) for p in args.buttons], "rects": [str(p) for p in args.rects],
                          "grids": list(by_grid), "reading": str(B["reading"])},
    }
    Path(args.out).write_text(json.dumps(out, indent=1, default=plain))
    print(f"-> {args.out}")


# ---------------------------------------------------------------------------
# reading fresh scenes, and the bars
# ---------------------------------------------------------------------------

def auc(scores, positive):
    """P(score of a positive > score of a negative), ties counted half."""
    s, y = np.asarray(scores, float), np.asarray(positive, bool)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return None
    greater = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(greater / (len(pos) * len(neg)))


def regime_of(F):
    kinds = set(F["kinds"].tolist())
    return "rectangles" if kinds == {"rectangle"} else "buttons"


def read_points(F, cal, heads):
    a, ex = cal["anchor_index"], excluded_cells(cal["fallback_cells"], F)
    rows = []
    w = F["sizes"]
    for n in range(len(F["ids"])):
        b = F["boxes"][n]
        diag = math.hypot(b[2] - b[0], b[3] - b[1])
        c = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
        hp = head_point(F, n, a)
        sp, extent = read_set(F, n, a, heads, ex)
        ch = (F["chain"][n, 0] / 999 * w[n, 0], F["chain"][n, 1] / 999 * w[n, 1])
        rows.append({"id": str(F["ids"][n]), "head": hp, "set": sp, "extent": extent, "chain": ch,
                     "share": float(F["share"][n, a]), "chain_p": float(F["first_p"][n].min()),
                     "inside": {"head": inside(hp, b), "set": inside(sp, b), "chain": inside(ch, b)},
                     "distance": {m: math.hypot(p[0] - c[0], p[1] - c[1]) / diag
                                  for m, p in (("head", hp), ("set", sp), ("chain", ch))},
                     "reasoned": int(F["reasoned"][n]), "at_budget": bool(F["at_budget"][n])})
    return rows


def chain_box(F, n):
    """The chain's box of a box question's scene, in pixels."""
    w = F["sizes"]
    cb = F["chain"][n] / 999 * np.array([w[n, 0], w[n, 1], w[n, 0], w[n, 1]])
    return (min(cb[0], cb[2]), min(cb[1], cb[3]), max(cb[0], cb[2]), max(cb[1], cb[3]))


def read_boxes(F, cal, heads):
    a, ex = cal["anchor_index"], excluded_cells(cal["fallback_cells"], F)
    rows = []
    for n in range(len(F["ids"])):
        b = F["boxes"][n]
        _, extent = read_set(F, n, a, heads, ex)
        cb = chain_box(F, n)
        rows.append({"id": str(F["ids"][n]), "extent": extent, "chain": cb, "share": float(F["share"][n, a]),
                     "chain_p": float(F["first_p"][n].min()),
                     "iou": {"set": es.iou(extent, b) if extent else 0.0, "chain": es.iou(cb, b)},
                     "reasoned": int(F["reasoned"][n]), "at_budget": bool(F["at_budget"][n])})
    return rows


def read_pass_boxes(P, C, cal, heads):
    """GitHub #1018's registered box: the set's extent read in the point's own
    pass (`P`, the point question's features), as the 27B serves a head `box`,
    against the chain's box from the box question's own prompt (`C`, whose
    chains alone are read)."""
    a, ex = cal["anchor_index"], excluded_cells(cal["fallback_cells"], P)
    rows = []
    for n in range(len(P["ids"])):
        b = P["boxes"][n]
        _, extent = read_set(P, n, a, heads, ex)
        cb = chain_box(C, n)
        rows.append({"id": str(P["ids"][n]), "extent": extent, "chain": cb, "share": float(P["share"][n, a]),
                     "chain_p": float(C["first_p"][n].min()),
                     "iou": {"pass": es.iou(extent, b) if extent else 0.0, "chain": es.iou(cb, b)},
                     "reasoned": int(P["reasoned"][n]), "at_budget": bool(P["at_budget"][n])})
    return rows


def tally(points, boxes, regime, side, pass_boxes=None):
    n = len(points)
    fl = floors_at(regime, side)
    t = {"regime": regime, "side": side, "n": n}
    for m in ("set", "head", "chain"):
        t[f"{m}_point"] = sum(r["inside"][m] for r in points)
        t[f"{m}_median_distance"] = float(np.median([r["distance"][m] for r in points]))
    t["floor_set_point"] = floor_count(fl["set_point"], n)
    if "head_point" in fl:
        t["floor_head_point"] = floor_count(fl["head_point"], n)
    for m in ("set", "head"):
        hit = [r["inside"][m] for r in points]
        t[f"{m}_point_share_auc"] = auc([r["share"] for r in points], hit) if n - sum(hit) else None
    hit = [r["inside"]["chain"] for r in points]
    t["chain_point_p_auc"] = auc([r["chain_p"] for r in points], hit) if n - sum(hit) else None
    if boxes is not None:
        nb = len(boxes)
        t["n_box"] = nb
        t["set_box"] = sum(r["iou"]["set"] >= 0.5 for r in boxes)
        t["chain_box"] = sum(r["iou"]["chain"] >= 0.5 for r in boxes)
        t["floor_set_box"] = floor_count(fl["set_box"], nb)
        t["set_box_median_iou"] = float(np.median([r["iou"]["set"] for r in boxes]))
        t["chain_box_median_iou"] = float(np.median([r["iou"]["chain"] for r in boxes]))
        hit = [r["iou"]["set"] >= 0.5 for r in boxes]
        t["set_box_share_auc"] = auc([r["share"] for r in boxes], hit) if nb - sum(hit) else None
        hit = [r["iou"]["chain"] >= 0.5 for r in boxes]
        t["chain_box_p_auc"] = auc([r["chain_p"] for r in boxes], hit) if nb - sum(hit) else None
    if pass_boxes is not None:
        nb = len(pass_boxes)
        t["n_box"] = nb
        t["pass_box"] = sum(r["iou"]["pass"] >= 0.5 for r in pass_boxes)
        t["chain_box"] = sum(r["iou"]["chain"] >= 0.5 for r in pass_boxes)
        t["floor_pass_box"] = floor_count(fl["set_box"], nb)
        t["pass_box_median_iou"] = float(np.median([r["iou"]["pass"] for r in pass_boxes]))
        t["chain_box_median_iou"] = float(np.median([r["iou"]["chain"] for r in pass_boxes]))
        hit = [r["iou"]["pass"] >= 0.5 for r in pass_boxes]
        t["pass_box_share_auc"] = auc([r["share"] for r in pass_boxes], hit) if nb - sum(hit) else None
        hit = [r["iou"]["chain"] >= 0.5 for r in pass_boxes]
        t["chain_box_p_auc"] = auc([r["chain_p"] for r in pass_boxes], hit) if nb - sum(hit) else None
    reasoned = [r["reasoned"] for r in points if r["reasoned"] >= 0]
    if reasoned:
        t["reasoned_tokens_median"] = float(np.median(reasoned))
        t["reasoned_at_budget"] = sum(r["at_budget"] for r in points)
    return t


def tells(rows_hit, rows_share):
    """The share tells a miss from a hit: AUC >= TELLS_AUC with at least TELLS_MIN_MISSES misses."""
    misses = len(rows_hit) - sum(rows_hit)
    if misses < TELLS_MIN_MISSES:
        return None
    a = auc(rows_share, rows_hit)
    return a is not None and a >= TELLS_AUC


def verdict(tallies, point_rows, box_rows, what, pass_rows=(), readings=None):
    """The rule written before the run, over one size's regimes: each reading
    of `readings` (`READINGS`' values; every one the tallies hold when None)."""
    out = {}
    wanted = (lambda name: True) if readings is None else (lambda name: name in readings)
    # the set's point and box, every regime of the size
    for name, hit_key, floor_key, chain_key in (
            ("set point", "set_point", "floor_set_point", "chain_point"),
            ("set box", "set_box", "floor_set_box", "chain_box"),
            ("set box in the point's pass", "pass_box", "floor_pass_box", "chain_box")):
        if not wanted(name) or any(hit_key not in t for t in tallies):
            continue
        floors = all(t[hit_key] >= t[floor_key] for t in tallies)
        beats = all(t[hit_key] >= t[chain_key] for t in tallies) and \
            sum(t[hit_key] for t in tallies) > sum(t[chain_key] for t in tallies)
        if hit_key == "set_point":
            hit = [r["inside"]["set"] for rows in point_rows for r in rows]
            share = [r["share"] for rows in point_rows for r in rows]
        elif hit_key == "set_box":
            hit = [r["iou"]["set"] >= 0.5 for rows in box_rows for r in rows]
            share = [r["share"] for rows in box_rows for r in rows]
        else:
            hit = [r["iou"]["pass"] >= 0.5 for rows in pass_rows for r in rows]
            share = [r["share"] for rows in pass_rows for r in rows]
        told = tells(hit, share)
        if floors and beats:
            v = "PASS: beats the chain"
        elif floors and told:
            v = "PASS: tells a miss from a hit (method head only, the default stays the chain)"
        else:
            v = "MISS"
        out[name] = {"verdict": v, "floors": floors, "beats_chain": beats, "tells": told}
    # the head alone, on buttons (spec 13's admission)
    bt = [(t, rows) for t, rows in zip(tallies, point_rows) if t["regime"] == "buttons"]
    if bt and wanted("head point (buttons)"):
        t, rows = bt[0]
        floors = t["head_point"] >= t["floor_head_point"]
        beats = t["head_point"] > t["chain_point"]
        told = tells([r["inside"]["head"] for r in rows], [r["share"] for r in rows])
        v = "PASS: beats the chain" if floors and beats else (
            "PASS: tells a miss from a hit (method head only, the default stays the chain)" if floors and told else "MISS")
        out["head point (buttons)"] = {"verdict": v, "floors": floors, "beats_chain": beats, "tells": told}
    return out


def ladder(verdicts, sides=SIDES):
    """One reading on one file (GitHub #1018's rule, written before the run):
    `verdicts` maps each size read so far to its verdict. The sizes are read
    largest first, and the first miss ends the ladder. A file's served size is
    the smallest size at which the reading and every larger size pass: with no
    `method` where each beat the chain (`default`), by name where each passed
    either way (`named`); None where the largest misses. `next` is the size to
    read next, None once the ladder ended (`ended`, the size that missed) or
    every size passed."""
    default, named, still_default = None, None, True
    for side in sides:
        v = verdicts.get(side)
        if v is None:
            return {"default": default, "named": named, "next": side, "ended": None}
        if not v.startswith("PASS"):
            return {"default": default, "named": named, "next": None, "ended": side}
        named = side
        still_default = still_default and v.startswith("PASS: beats")
        if still_default:
            default = side
    return {"default": default, "named": named, "next": None, "ended": None}


def read(args):
    cal = json.loads(Path(args.heads).read_text())
    heads = cal["head_indices"] if args.which == "set" else cal["reference_27b_rule"]["head_indices"]
    readings = None if args.readings is None else [READINGS[r] for r in args.readings.split(",")]
    tallies, prows, brows, passrows = [], [], [], []
    report = {"heads": args.heads, "set": args.set, "which": args.which, "box_from": args.box_from,
              "artifact_content_hash": cal.get("artifact_content_hash")}
    groups = [p.split(",") for p in args.points]
    bgroups = [p.split(",") for p in args.boxes] if args.boxes else [None] * len(groups)
    for g, bg in zip(groups, bgroups):
        F = load_features(g)
        side = side_of(F)
        regime = regime_of(F)
        points = read_points(F, cal, heads)
        boxes = pass_boxes = None
        if bg:
            C = load_features(bg)
            assert C["ids"].tolist() == F["ids"].tolist(), "the point and box dumps' scenes differ"
            if args.box_from == "box":
                boxes = read_boxes(C, cal, heads)
            else:
                pass_boxes = read_pass_boxes(F, C, cal, heads)
        t = tally(points, boxes, regime, side, pass_boxes)
        t["reading"] = str(F["reading"])
        t["content_hash"] = str(F.get("content_hash", ""))
        tallies.append(t)
        prows.append(points)
        brows.append(boxes or [])
        passrows.append(pass_boxes or [])
        report.setdefault("scenes", {})[f"{regime}-{side}"] = {"points": points, "boxes": boxes,
                                                               "pass_boxes": pass_boxes}
        line = (f"{args.set} {regime:10s} {side}px n={t['n']:3d}: point set {t['set_point']}/{t['n']} "
                f"(floor {t['floor_set_point']}), head {t['head_point']}, chain {t['chain_point']}; "
                f"median distance/diagonal set {t['set_median_distance']:.3f} head {t['head_median_distance']:.3f} "
                f"chain {t['chain_median_distance']:.3f}")
        if boxes is not None:
            line += (f"; box set {t['set_box']}/{t['n_box']} (floor {t['floor_set_box']}), chain {t['chain_box']}, "
                     f"median IoU {t['set_box_median_iou']:.2f}/{t['chain_box_median_iou']:.2f}")
        if pass_boxes is not None:
            line += (f"; box in the point's pass {t['pass_box']}/{t['n_box']} (floor {t['floor_pass_box']}), "
                     f"chain {t['chain_box']}, median IoU {t['pass_box_median_iou']:.2f}/{t['chain_box_median_iou']:.2f}")
        print(line)
        print(f"   share AUC: set point {t['set_point_share_auc']}, head point {t['head_point_share_auc']}"
              + (f", set box {t['set_box_share_auc']}" if boxes is not None else "")
              + (f", box in the point's pass {t['pass_box_share_auc']}" if pass_boxes is not None else "")
              + f"; chain first-digit p AUC: point {t['chain_point_p_auc']}"
              + (f", box {t['chain_box_p_auc']}" if bg else ""))
        if "reasoned_tokens_median" in t:
            print(f"   reasoning: median {t['reasoned_tokens_median']:.0f} tokens, {t['reasoned_at_budget']} closed at the budget")
    report["tallies"] = tallies
    report["verdict"] = verdict(tallies, prows, [b for b in brows if b], args.set,
                                pass_rows=[b for b in passrows if b], readings=readings)
    for k, v in report["verdict"].items():
        print(f"   VERDICT {args.set} {k}: {v['verdict']} (floors {v['floors']}, beats the chain {v['beats_chain']}, tells {v['tells']})")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1, default=plain))


def ladder_cmd(args):
    """The ladders of one file: each reading's verdicts by size, from `read`'s
    reports, its served sizes and the size to read next."""
    by_reading = {}
    for path in args.reports:
        report = json.loads(Path(path).read_text())
        sides = {t["side"] for t in report["tallies"]}
        assert len(sides) == 1, f"{path}: a report of one size, not {sorted(sides)}"
        side = sides.pop()
        for name, v in report["verdict"].items():
            assert side not in by_reading.setdefault(name, {}), f"{name} at {side} px read twice"
            by_reading[name][side] = v["verdict"]
    out = {}
    for name, verdicts in by_reading.items():
        out[name] = {"verdicts": {str(s): v for s, v in sorted(verdicts.items(), reverse=True)}, **ladder(verdicts)}
        o = out[name]
        print(f"{name}: " + ", ".join(f"{s} px {v.split(':')[0]}" for s, v in o["verdicts"].items())
              + f" -> served with no method from {o['default'] or 'none'}, by name from {o['named'] or 'none'}; "
              + (f"next {o['next']} px" if o["next"] else f"ended at {o['ended']} px" if o["ended"] else "every size read"))
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1))


def cells_of(side):
    """An image `side` px square, in image cells (Qwen4-35B-A3B's 16 px patches merged 2x2: 32 px a cell)."""
    return None if side is None else (int(side) // CELL_PX) ** 2


def record(args):
    """The calibration as it is recorded for the server (GitHub #1011): `choose`'s
    output, keyed to a file's content hash (its own, or with `--content-hash` a
    variant's that shares it), and the sizes its ladder served each reading
    from, in image cells: with no `method`, by name, and the largest measured."""
    cal = json.loads(Path(args.heads).read_text())
    ladder = json.loads(Path(args.ladder).read_text())

    def served(name):
        rung = ladder.get(name)
        if rung is None or rung["named"] is None:
            return None
        return {"default_cells": cells_of(rung["default"]), "named_cells": cells_of(rung["named"]),
                "largest_cells": cells_of(max(int(side) for side in rung["verdicts"]))}

    def scratch(path):
        return path[path.index(".scratch/"):] if ".scratch/" in path else Path(path).name

    out = {
        "anchor": cal["anchor"],
        "heads": cal["heads"],
        "fallback_cells": cal["fallback_cells"],
        "fallback_default": "the first and the last image cell on any grid not listed",
        "artifact": args.artifact or cal.get("artifact", ""),
        "artifact_content_hash": args.content_hash or cal.get("artifact_content_hash", ""),
        "served": {"point": served(READINGS["set-point"]), "box": served(READINGS["pass-box"])},
        "rule": {**cal["thresholds"], "fallback_share": es.FALLBACK_SHARE},
        "spec": args.spec,
        "selected_on": {"buttons": [scratch(p) for p in cal["calibrated_on"]["buttons"]],
                        "rects": [scratch(p) for p in cal["calibrated_on"]["rects"]],
                        "reading": cal["calibrated_on"]["reading"],
                        "note": args.note},
        "held_out": cal["cv"],
    }
    if args.content_hash:
        out["calibrated_on_content_hash"] = cal.get("artifact_content_hash", "")
    Path(args.out).write_bytes((json.dumps(out, indent=1, default=plain) + "\n").encode("utf-8"))
    print(f"{out['artifact']} ({out['artifact_content_hash'][:8]}): point {out['served']['point']}, "
          f"box {out['served']['box']} -> {args.out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features")
    f.add_argument("dump")
    f.add_argument("scene_dir")
    f.add_argument("--out", required=True)
    f.add_argument("--chain-only", action="store_true",
                   help="the scenes' chains alone, from the .json (the .bin is not read)")
    f.set_defaults(fn=features)
    b = sub.add_parser("fallback")
    b.add_argument("blanks", nargs="+")
    b.add_argument("--out", required=True)
    b.set_defaults(fn=fallback)
    c = sub.add_parser("choose")
    c.add_argument("--buttons", nargs="+", required=True)
    c.add_argument("--rects", nargs="+", required=True)
    c.add_argument("--fallback", required=True)
    c.add_argument("--folds", type=int, default=FOLDS)
    c.add_argument("--out", required=True)
    c.set_defaults(fn=choose)
    r = sub.add_parser("read")
    r.add_argument("--heads", required=True)
    r.add_argument("--set", required=True, help="a name for the report")
    r.add_argument("--points", nargs="+", required=True,
                   help="one group per regime: its feature files joined by commas")
    r.add_argument("--boxes", nargs="*", help="the box dumps' features, a group per --points group, same scenes")
    r.add_argument("--which", choices=("set", "reference"), default="set",
                   help="the chosen set, or the 27B's rule at half depth (for reference)")
    r.add_argument("--box-from", choices=("box", "point"), default="box",
                   help="the set's box read from the box question's prefill (GitHub #993's registration), or in the "
                        "point's own pass against the box question's chain (#1018's, as the 27B serves it)")
    r.add_argument("--readings", help="the verdicts to give, comma-separated among " + ", ".join(READINGS)
                   + "; every one the dumps can give when unset")
    r.add_argument("--out")
    r.set_defaults(fn=read)
    d = sub.add_parser("ladder")
    d.add_argument("reports", nargs="+", help="read's reports of one file, one size each")
    d.add_argument("--out")
    d.set_defaults(fn=ladder_cmd)
    e = sub.add_parser("record")
    e.add_argument("--heads", required=True, help="choose's output")
    e.add_argument("--ladder", required=True, help="ladder's output for the file the record is for")
    e.add_argument("--content-hash", help="a variant's content hash, sharing the calibration (the chooser's otherwise)")
    e.add_argument("--artifact", help="that variant's file name")
    e.add_argument("--spec", default="", help="the issue the calibration was chosen for")
    e.add_argument("--note", default="", help="what the selection scenes were")
    e.add_argument("--out", required=True)
    e.set_defaults(fn=record)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
