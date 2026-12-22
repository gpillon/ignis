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


def write_set(directory, name, n, seed, kind):
    """A scene dir and its dump (`<name>-qwen4-served-hq.json/.bin`) in the harness's format."""
    rng = np.random.default_rng(seed)
    scenes, rows, blocks = [], [], []
    for i in range(n):
        s = rng.normal(0, 1, size=(LAYERS, HEADS, G * G)).astype(np.float32)
        if kind == "blank":
            box, others = [0, 0, 1, 1], []
            s[:, :, BLANK_CELL] += 12.0
        else:
            span = 1 if kind == "button" else 2
            r, c = int(rng.integers(1, G - 4)), int(rng.integers(1, G - 4))
            box = [c * CELL, r * CELL, (c + span) * CELL, (r + span) * CELL]
            cells = [(r + a) * G + (c + b) for a in range(span) for b in range(span)]
            s[ANCHOR][cells[0]] += 12.0
            for k, (layer, head) in enumerate(SET):
                s[layer, head, cells[k % len(cells)]] += 12.0
            other = (r + 3) * G + (c + 3)
            others = [[(c + 3) * CELL, (r + 3) * CELL, (c + 4) * CELL, (r + 4) * CELL]] if kind == "rectangle" else []
            s[DISTRACTED][other] += 12.0
        sid = f"{kind}{i:03d}"
        study = {"others": others} if others else {}
        scenes.append({"id": sid, "image": f"{sid}.png", "blue_box": box,
                       "blue_centre": [(box[0] + box[2]) // 2, (box[1] + box[3]) // 2], "kind": kind, "study": study})
        chain = [int((box[0] + box[2]) / 2 / SIDE * 999), int((box[1] + box[3]) / 2 / SIDE * 999)]
        rows.append({"id": sid, "kind": kind, "box": box, "centre": scenes[-1]["blue_centre"],
                     "chain": chain, "first_digit_p": [0.9, 0.8], "reasoning": None})
        blocks.append(s.astype("<f2").ravel())
    os.makedirs(os.path.join(directory, name), exist_ok=True)
    with open(os.path.join(directory, name, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"side": SIDE, "scenes": scenes}, f)
    meta = {"rows": rows, "grid": [G, G], "side": SIDE, "layers": [4 * o + 3 for o in range(LAYERS)],
            "q_heads": HEADS, "shape": [n, LAYERS, HEADS, G * G], "reading": "read", "ask": "point"}
    dump = os.path.join(directory, f"{name}-qwen4-served-hq.json")
    with open(dump, "w", encoding="utf-8") as f:
        json.dump(meta, f)
    np.concatenate(blocks).tofile(dump[:-5] + ".bin")
    return dump, os.path.join(directory, name)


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


if __name__ == "__main__":
    unittest.main()
