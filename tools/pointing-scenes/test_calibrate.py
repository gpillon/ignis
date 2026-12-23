"""`calibrate.py` on synthetic dumps of Qwen4-35B-A3B's geometry (GitHub #993):
10 attention layers (backbone 3, 7, ..., 39) of 16 heads over a 16x16 grid.
A pointing head (L27.h5) is planted on the target, two set heads (L31.h2,
L35.h7) on the target's cells, a head (L39.h0) on the distractor, and every
blank prior's heads on one cell; every other head is noise. The calibration
finds the planted head and set, leaves out the distractor's head, lists the
blanks' cell among the fallback cells; the anchored reading from features is
`ensemble_score.read_anchored`'s; a `-inf` key carries no mass; and the
verdict follows the rule written before the run.

    python tools/pointing-scenes/test_calibrate.py
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

import numpy as np

import calibrate
import ensemble_score as es

SIDE, G, LAYERS, HEADS = 1024, 16, 10, 16
CELL = SIDE // G
ANCHOR, SET, DISTRACTED = (6, 5), [(7, 2), (8, 7)], (9, 0)   # layer ordinal, head
BLANK_CELL = 37


def flat(layer, head):
    return layer * HEADS + head


def write_dump(directory, name, side, grid, scenes, scores, chains, ask="point"):
    """A scene dir and its dump (`<name>-qwen4-served-hq.json/.bin`) in the
    harness's format: `scenes` with their id, kind, box and distractors,
    `scores` [scene, layer, head, cell], `chains` a chain per scene."""
    manifest, rows = [], []
    for sc, chain in zip(scenes, chains):
        box = sc["box"]
        study = {"others": sc["others"]} if sc["others"] else {}
        manifest.append({"id": sc["id"], "image": f"{sc['id']}.png", "blue_box": box,
                         "blue_centre": [(box[0] + box[2]) // 2, (box[1] + box[3]) // 2], "kind": sc["kind"],
                         "study": study})
        rows.append({"id": sc["id"], "kind": sc["kind"], "box": box, "centre": manifest[-1]["blue_centre"],
                     "chain": chain, "first_digit_p": [0.9] * len(chain), "reasoning": None})
    os.makedirs(os.path.join(directory, name), exist_ok=True)
    with open(os.path.join(directory, name, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"side": side, "scenes": manifest}, f)
    meta = {"rows": rows, "grid": [grid, grid], "side": side, "layers": [4 * o + 3 for o in range(LAYERS)],
            "q_heads": HEADS, "shape": [len(scenes), LAYERS, HEADS, grid * grid], "reading": "read", "ask": ask,
            "content_hash": "ab" * 32, "artifact": "synthetic.ignis"}
    dump = os.path.join(directory, f"{name}-qwen4-served-hq.json")
    with open(dump, "w", encoding="utf-8") as f:
        json.dump(meta, f)
    np.asarray(scores, dtype="<f2").ravel().tofile(dump[:-5] + ".bin")
    return dump, os.path.join(directory, name)


def write_set(directory, name, n, seed, kind, side=SIDE, grid=G, blank_cell=BLANK_CELL, decoy=None,
              set_heads=SET, rect_span=2):
    """Scenes with the planted heads of the module's docstring, on a `grid`
    by `grid` image of `side` px; `decoy`, a head planted on the target too,
    on this set alone; `set_heads` planted on the target's cells in turn, of
    a rectangle `rect_span` cells on a side."""
    rng = np.random.default_rng(seed)
    cell = side // grid
    # the distractor past the target, wherever the target sits
    room, gap = (grid - 4, 3) if rect_span == 2 else (grid - rect_span - 4, rect_span + 2)
    scenes, chains, blocks = [], [], []
    for i in range(n):
        s = rng.normal(0, 1, size=(LAYERS, HEADS, grid * grid)).astype(np.float32)
        if kind == "blank":
            box, others = [0, 0, 1, 1], []
            s[:, :, blank_cell] += 12.0
        else:
            span = 1 if kind == "button" else rect_span
            r, c = int(rng.integers(1, room)), int(rng.integers(1, room))
            box = [c * cell, r * cell, (c + span) * cell, (r + span) * cell]
            cells = [(r + a) * grid + (c + b) for a in range(span) for b in range(span)]
            s[ANCHOR][cells[0]] += 12.0
            if decoy is not None:
                s[decoy][cells[0]] += 12.0
            for k, (layer, head) in enumerate(set_heads):
                s[layer, head, cells[k % len(cells)]] += 12.0
            other = (r + gap) * grid + (c + gap)
            others = [[(c + gap) * cell, (r + gap) * cell, (c + gap + 1) * cell, (r + gap + 1) * cell]] \
                if kind == "rectangle" else []
            s[DISTRACTED][other] += 12.0
        scenes.append({"id": f"{kind}{i:03d}", "kind": kind, "box": box, "others": others})
        chains.append([int((box[0] + box[2]) / 2 / side * 999), int((box[1] + box[3]) / 2 / side * 999)])
        blocks.append(s)
    return write_dump(directory, name, side, grid, scenes, np.stack(blocks), chains)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def run(*argv):
    out = io.StringIO()
    saved = sys.argv
    try:
        sys.argv = ["calibrate.py", *argv]
        with contextlib.redirect_stdout(out):
            calibrate.main()
    finally:
        sys.argv = saved
    return out.getvalue()


class CalibrateTest(unittest.TestCase):
    def test_the_planted_head_and_set_are_chosen_and_read_on_fresh_scenes(self):
        with tempfile.TemporaryDirectory() as d:
            features = {}
            for name, n, seed, kind in (("cb", 30, 1, "button"), ("cr", 30, 2, "rectangle"), ("bl", 5, 3, "blank"),
                                        ("fb", 20, 4, "button"), ("fr", 20, 5, "rectangle")):
                dump, scenes = write_set(d, name, n, seed, kind)
                features[name] = os.path.join(d, f"{name}.npz")
                run("features", dump, scenes, "--out", features[name])
            fallback = os.path.join(d, "fallback.json")
            run("fallback", features["bl"], "--out", fallback)
            self.assertIn(BLANK_CELL, read_json(fallback)[f"{G}x{G}"])
            heads = os.path.join(d, "heads.json")
            run("choose", "--buttons", features["cb"], "--rects", features["cr"], "--fallback", fallback, "--out", heads)
            cal = read_json(heads)
            self.assertEqual(cal["anchor"], [27, 5])
            chosen = [tuple(h) for h in cal["heads"]]
            self.assertIn((31, 2), chosen)
            self.assertIn((35, 7), chosen)
            self.assertNotIn((39, 0), chosen)
            report = os.path.join(d, "read.json")
            printed = run("read", "--heads", heads, "--set", "fresh", "--points", features["fb"], features["fr"],
                          "--out", report)
            tallies = read_json(report)["tallies"]
            self.assertEqual([t["set_point"] for t in tallies], [20, 20], printed)
            self.assertEqual([t["head_point"] for t in tallies], [20, 20], printed)

    def test_the_anchored_reading_from_features_is_the_reference_rule(self):
        with tempfile.TemporaryDirectory() as d:
            dump, scenes = write_set(d, "cr", 6, 7, "rectangle")
            path = os.path.join(d, "cr.npz")
            run("features", dump, scenes, "--out", path)
            F = calibrate.load_features([path])
            meta, S = es.load(dump)
            excluded = {0, G * G - 1}
            heads = [flat(*h) for h in SET] + [flat(2, 3), flat(4, 9)]
            for n in range(6):
                maps = [S[n, h // HEADS, h % HEADS] for h in heads]
                argmax = [es.argmax_excluding(m, excluded) for m in maps]
                peak = [float(m[k]) for m, k in zip(maps, argmax)]
                around = [es.neighbours(m, k, G, G) for m, k in zip(maps, argmax)]
                _, point, extent = es.read_anchored(S[n, ANCHOR[0], ANCHOR[1]], argmax, peak, around, G, G, SIDE, SIDE)
                ours, our_extent = calibrate.read_set(F, n, flat(*ANCHOR), heads, excluded)
                np.testing.assert_allclose(ours, point, atol=0.05)    # f16 peaks against f32 maps
                np.testing.assert_allclose(our_extent, extent, atol=0.05)

    def test_a_key_the_attention_did_not_read_carries_no_mass(self):
        rng = np.random.default_rng(9)
        s = rng.normal(0, 1, G * G)
        s[100] += 12.0
        unread = s.copy()
        unread[np.arange(G * G) % 3 == 0] = -np.inf
        unread[100] = s[100]
        x, y, share, region = calibrate.tag_region(unread, G, G)
        self.assertEqual(region.tolist(), [100])
        self.assertAlmostEqual(x, 100 % G + 0.5)
        self.assertAlmostEqual(y, 100 // G + 0.5)
        listed = unread[np.isfinite(unread)]
        self.assertAlmostEqual(share, 1.0 / np.exp(listed - listed.max()).sum(), places=9)

    def test_the_verdict_is_the_rule_written_before_the_run(self):
        self.assertEqual(calibrate.floor_count((225, 240), 120), 113)
        self.assertEqual(calibrate.floor_count((230, 240), 120), 115)
        self.assertEqual(calibrate.floor_count((54, 60), 30), 27)
        self.assertEqual(calibrate.floor_count((48, 60), 30), 24)

        def rows(hits, shares):
            return [{"inside": {"set": h, "head": h, "chain": True}, "share": s} for h, s in zip(hits, shares)]

        def tallies(set_hits, chain_hits, n):
            return [{"regime": "buttons", "n": n, "set_point": set_hits, "floor_set_point": 225, "chain_point": chain_hits,
                     "head_point": set_hits, "floor_head_point": 221}]
        beats = calibrate.verdict(tallies(230, 220, 240), [rows([True] * 230 + [False] * 10, [0.5] * 240)], [], "t")
        self.assertTrue(beats["set point"]["verdict"].startswith("PASS: beats"))
        # floors met, not above the chain, and the share separates its misses: method head only
        told = calibrate.verdict(tallies(230, 235, 240),
                                 [rows([True] * 230 + [False] * 10, [0.5] * 230 + [0.1] * 10)], [], "t")
        self.assertTrue(told["set point"]["verdict"].startswith("PASS: tells"))
        # the same with a share that does not separate them
        blind = calibrate.verdict(tallies(230, 235, 240),
                                  [rows([True] * 230 + [False] * 10, [0.5] * 240)], [], "t")
        self.assertEqual(blind["set point"]["verdict"], "MISS")
        # under the floor, whatever the chain
        under = calibrate.verdict(tallies(200, 150, 240), [rows([True] * 200 + [False] * 40, [0.5] * 240)], [], "t")
        self.assertEqual(under["set point"]["verdict"], "MISS")


class SizesStudyTest(unittest.TestCase):
    """GitHub #1018's rules, written before its first run: one calibration
    over every size, the floors at the sizes between, the box read in the
    point's pass, and a file's served size by its ladder."""

    def test_one_calibration_is_chosen_on_the_scenes_of_every_size_pooled(self):
        # Two grids: 16x16 at 1,024 px and 24x24 at 1,536 px. On the first a
        # decoy head (L27.h1) lands inside every button beside the pointing
        # head and comes first on a tie, so a calibration of that grid alone
        # would choose it; pooled, the head that points on both grids wins.
        # Sixteen set heads (L31.h0-7, L35.h0-7) cover 4x4-cell rectangles,
        # one cell each: only the whole set's extent boxes them.
        decoy = (6, 1)
        set_heads = [(7, h) for h in range(8)] + [(8, h) for h in range(8)]
        with tempfile.TemporaryDirectory() as d:
            f = {}
            for name, n, seed, kind, side, grid, blank, dec in (
                    ("cb16", 30, 11, "button", 1024, 16, 37, decoy), ("cr16", 20, 12, "rectangle", 1024, 16, 37, None),
                    ("bl16", 5, 13, "blank", 1024, 16, 37, None),
                    ("cb24", 30, 14, "button", 1536, 24, 300, None), ("cr24", 20, 15, "rectangle", 1536, 24, 300, None),
                    ("bl24", 5, 16, "blank", 1536, 24, 300, None),
                    ("fb24", 20, 17, "button", 1536, 24, 300, None), ("fr24", 20, 18, "rectangle", 1536, 24, 300, None)):
                dump, scenes = write_set(d, name, n, seed, kind, side=side, grid=grid, blank_cell=blank, decoy=dec,
                                         set_heads=set_heads, rect_span=4)
                f[name] = os.path.join(d, f"{name}.npz")
                run("features", dump, scenes, "--out", f[name])
            fallback = os.path.join(d, "fallback.json")
            run("fallback", f["bl16"], f["bl24"], "--out", fallback)
            self.assertEqual(read_json(fallback), {"16x16": [0, 37, 255], "24x24": [0, 300, 575]})
            heads = os.path.join(d, "heads.json")
            printed = run("choose", "--buttons", f["cb16"], f["cb24"], "--rects", f["cr16"], f["cr24"],
                          "--fallback", fallback, "--out", heads)
            cal = read_json(heads)
            self.assertEqual(cal["anchor"], [27, 5], printed)
            chosen = [tuple(h) for h in cal["heads"]]
            for layer in (31, 35):
                for h in range(8):
                    self.assertIn((layer, h), chosen, printed)
            self.assertNotIn((39, 0), chosen)
            self.assertEqual(cal["fallback_cells"], {"16x16": [0, 37, 255], "24x24": [0, 300, 575]})
            self.assertEqual(cal["artifact_content_hash"], "ab" * 32)
            by_grid = cal["cv"]["by_grid"]
            self.assertEqual({g: (c["side"], c["buttons"], c["rects"]) for g, c in by_grid.items()},
                             {"16x16": (1024, 30, 20), "24x24": (1536, 30, 20)})
            self.assertEqual(sum(c["head_held_out_hits"] for c in by_grid.values()), cal["cv"]["head_held_out_hits"])
            self.assertEqual(sum(c["set_held_out_hits"] for c in by_grid.values()), cal["cv"]["set_held_out_hits"])
            self.assertEqual(cal["cv"]["head_held_out_hits"], 60, printed)
            report = os.path.join(d, "read.json")
            printed = run("read", "--heads", heads, "--set", "fresh", "--points", f["fb24"], f["fr24"], "--out", report)
            self.assertEqual([t["set_point"] for t in read_json(report)["tallies"]], [20, 20], printed)

    def test_a_floor_between_the_ends_is_the_higher_of_the_two_ends_rates(self):
        count = calibrate.floor_count
        # the 27B's, at the ends: 1,024 px and 4,096 px unchanged
        self.assertEqual(count(calibrate.floors_at("buttons", 1024)["set_point"], 240), 225)
        self.assertEqual(count(calibrate.floors_at("buttons", 4096)["set_point"], 240), 230)
        self.assertEqual(count(calibrate.floors_at("rectangles", 4096)["set_box"], 240), 192)
        # between, on sets of 240: buttons 230 for the point and the box (4,096 px's
        # 230/240 above 1,024 px's 225/240 and 180/240), rectangles 216 for both
        # (0.9 at both ends for the point; 1,024 px's 0.9 above 4,096 px's 0.8 for the box)
        for side in (1280, 1536, 2048, 2560, 3072):
            self.assertEqual(count(calibrate.floors_at("buttons", side)["set_point"], 240), 230, side)
            self.assertEqual(count(calibrate.floors_at("buttons", side)["set_box"], 240), 230, side)
            self.assertEqual(count(calibrate.floors_at("rectangles", side)["set_point"], 240), 216, side)
            self.assertEqual(count(calibrate.floors_at("rectangles", side)["set_box"], 240), 216, side)
        with self.assertRaises(AssertionError):
            calibrate.floors_at("buttons", 5120)

    def test_the_box_read_in_the_points_pass_is_judged_against_the_chains_own_box(self):
        # 4x4-cell targets at 2,048 px on a 16x16 grid; in the point's pass the
        # pointing head on one target cell and sixteen set heads one on each,
        # so the set's extent covers the target; the box question's own pass
        # holds noise. The chain's box is the target on half the scenes and
        # three cells off on the rest, or the target on every scene.
        side, grid = 2048, 16
        cell = side // grid
        set_heads = [(7, h) for h in range(8)] + [(8, h) for h in range(8)]
        rng = np.random.default_rng(21)
        with tempfile.TemporaryDirectory() as d:
            groups = {}
            for kind in ("button", "rectangle"):
                n = 20
                scenes, points, scores = [], [], []
                for i in range(n):
                    r, c = int(rng.integers(1, grid - 6)), int(rng.integers(1, grid - 6))
                    box = [c * cell, r * cell, (c + 4) * cell, (r + 4) * cell]
                    s = rng.normal(0, 1, size=(LAYERS, HEADS, grid * grid))
                    s[ANCHOR][(r + 1) * grid + c + 1] += 12.0
                    for k, (layer, head) in enumerate(set_heads):
                        s[layer, head, (r + k // 4) * grid + c + k % 4] += 12.0
                    scenes.append({"id": f"{kind}{i:03d}", "kind": kind, "box": box, "others": []})
                    points.append([int((box[0] + box[2]) / 2 / side * 999), int((box[1] + box[3]) / 2 / side * 999)])
                    scores.append(s)
                exact = [[int(v / side * 999) for v in sc["box"]] for sc in scenes]
                off = [[int((v + 3 * cell) / side * 999) for v in sc["box"]] if i % 2 else e
                       for i, (sc, e) in enumerate(zip(scenes, exact))]
                noise = rng.normal(0, 1, size=(n, LAYERS, HEADS, grid * grid))
                pdump, pdir = write_dump(d, f"p{kind}", side, grid, scenes, np.stack(scores), points)
                groups[kind] = {"point": os.path.join(d, f"p{kind}.npz")}
                run("features", pdump, pdir, "--out", groups[kind]["point"])
                for chains, label in ((off, "half"), (exact, "exact")):
                    bdump, bdir = write_dump(d, f"b{kind}{label}", side, grid, scenes, noise, chains, ask="box")
                    groups[kind][label] = os.path.join(d, f"b{kind}{label}.npz")
                    run("features", bdump, bdir, "--out", groups[kind][label], "--chain-only")
                groups[kind]["full"] = os.path.join(d, f"b{kind}full.npz")
                run("features", bdump, bdir, "--out", groups[kind]["full"])
            heads = os.path.join(d, "heads.json")
            with open(heads, "w", encoding="utf-8") as f:
                json.dump({"anchor_index": flat(*ANCHOR), "head_indices": [flat(*h) for h in set_heads],
                           "fallback_cells": {}, "reference_27b_rule": {"head_indices": []}}, f)

            def judged(label, box_from):
                out = os.path.join(d, f"read-{label}-{box_from}.json")
                printed = run("read", "--heads", heads, "--set", label, "--box-from", box_from,
                              "--readings", "set-point,pass-box" if box_from == "point" else "set-box",
                              "--points", groups["button"]["point"], groups["rectangle"]["point"],
                              "--boxes", groups["button"][label], groups["rectangle"][label], "--out", out)
                return read_json(out), printed

            report, printed = judged("half", "point")
            tallies = report["tallies"]
            self.assertEqual([t["side"] for t in tallies], [2048, 2048])
            self.assertEqual([t["pass_box"] for t in tallies], [20, 20], printed)
            self.assertEqual([t["chain_box"] for t in tallies], [10, 10], printed)
            # at 2,048 px the floors are the higher rate: 230/240 of buttons, 216/240 of rectangles
            self.assertEqual([t["floor_pass_box"] for t in tallies], [20, 18])
            self.assertEqual(set(report["verdict"]), {"set point", "set box in the point's pass"})
            self.assertTrue(report["verdict"]["set box in the point's pass"]["verdict"].startswith("PASS: beats"))
            # a box as good as the chain's, scene for scene, does not beat it
            report, printed = judged("exact", "point")
            self.assertEqual([t["chain_box"] for t in report["tallies"]], [20, 20], printed)
            self.assertEqual(report["verdict"]["set box in the point's pass"]["verdict"], "MISS")
            # GitHub #993's registration reads the box question's own pass: here, noise
            report, printed = judged("full", "box")
            self.assertTrue(all(t["set_box"] < 10 for t in report["tallies"]), printed)
            self.assertEqual(report["verdict"]["set box"]["verdict"], "MISS")

    def test_a_files_served_size_is_the_smallest_from_which_every_larger_size_passes(self):
        beats, tells, miss = "PASS: beats the chain", "PASS: tells a miss from a hit", "MISS"
        ladder = calibrate.ladder
        self.assertEqual(calibrate.SIDES, (4096, 3072, 2560, 2048, 1536, 1280))
        self.assertEqual(ladder({}), {"default": None, "named": None, "next": 4096, "ended": None})
        self.assertEqual(ladder({4096: beats}), {"default": 4096, "named": 4096, "next": 3072, "ended": None})
        # the first miss ends the ladder: no smaller size is read
        self.assertEqual(ladder({4096: beats, 3072: beats, 2560: miss}),
                         {"default": 3072, "named": 3072, "next": None, "ended": 2560})
        self.assertEqual(ladder({4096: miss}), {"default": None, "named": None, "next": None, "ended": 4096})
        # a size passed by its share alone serves by name, and the default stops above it
        self.assertEqual(ladder({4096: beats, 3072: tells}), {"default": 4096, "named": 3072, "next": 2560, "ended": None})
        self.assertEqual(ladder({4096: tells, 3072: beats}), {"default": None, "named": 3072, "next": 2560, "ended": None})
        every = {side: beats for side in (4096, 3072, 2560, 2048, 1536, 1280)}
        self.assertEqual(ladder(every), {"default": 1280, "named": 1280, "next": None, "ended": None})

    def test_the_record_keys_the_calibration_to_a_file_and_gives_its_served_sizes_in_image_cells(self):
        heads = {"anchor": [19, 4], "anchor_index": 68, "heads": [[19, 4], [23, 1]], "head_indices": [68, 81],
                 "thresholds": {"min_layer": 3, "min_selectivity": 0.7, "min_mass": 0.3},
                 "fallback_cells": {"128x128": [0, 127, 16383]}, "artifact": "standard.ignis",
                 "artifact_content_hash": "cd" * 32, "cv": {"head_held_out_hits": 5},
                 "calibrated_on": {"buttons": ["H:/w/.scratch/1018/features/t/C4096B.npz"], "rects": [], "reading": "read"}}
        # the point passed from 4,096 down to 2,560 px, missed at 2,048; the box missed at 4,096
        ladder = {"set point": {"verdicts": {"4096": "PASS", "3072": "PASS", "2560": "PASS", "2048": "MISS"},
                                "default": 2560, "named": 2560, "next": None, "ended": 2048},
                  "set box in the point's pass": {"verdicts": {"4096": "MISS"}, "default": None, "named": None,
                                                  "next": None, "ended": 4096}}
        with tempfile.TemporaryDirectory() as d:
            paths = {}
            for name, value in (("heads", heads), ("ladder", ladder)):
                paths[name] = os.path.join(d, f"{name}.json")
                with open(paths[name], "w", encoding="utf-8") as f:
                    json.dump(value, f)
            out = os.path.join(d, "record.json")
            run("record", "--heads", paths["heads"], "--ladder", paths["ladder"], "--spec", "GitHub #1018", "--out", out)
            rec = read_json(out)
            self.assertEqual(rec["artifact_content_hash"], "cd" * 32)
            self.assertEqual(rec["anchor"], [19, 4])
            self.assertEqual(rec["fallback_cells"], {"128x128": [0, 127, 16383]})
            # 2,560 px is 80x80 cells, 4,096 px 128x128
            self.assertEqual(rec["served"]["point"], {"default_cells": 6400, "named_cells": 6400, "largest_cells": 16384})
            self.assertIsNone(rec["served"]["box"])
            self.assertEqual(rec["selected_on"]["buttons"], [".scratch/1018/features/t/C4096B.npz"])
            # a variant shares the calibration under its own hash, its own ladder giving its sizes
            run("record", "--heads", paths["heads"], "--ladder", paths["ladder"], "--content-hash", "ef" * 32,
                "--artifact", "variant.ignis", "--out", out)
            rec = read_json(out)
            self.assertEqual((rec["artifact"], rec["artifact_content_hash"]), ("variant.ignis", "ef" * 32))
            self.assertEqual(rec["calibrated_on_content_hash"], "cd" * 32)


if __name__ == "__main__":
    unittest.main()
