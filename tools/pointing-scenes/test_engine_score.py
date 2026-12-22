"""`engine_score.py` on a synthetic dump of Qwen4-35B-A3B's geometry (GitHub
#1010): 10 attention layers (backbone 3, 7, ..., 39) of 16 heads, one head
(L27.h5) planted on each scene's target cell, every other head noise. The
dump is read with the geometry its `.json` names, and the head the folds pick
is the planted one, named by its layer.

    python tools/pointing-scenes/test_engine_score.py
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

import numpy as np

import engine_score

SIDE, GH, GW, LAYERS, HEADS, SCENES = 1024, 8, 8, 10, 16, 6


def write_dump(directory):
    rng = np.random.default_rng(0)
    rows, blocks = [], []
    for n in range(SCENES):
        bx, by = int(rng.integers(0, GW)), int(rng.integers(0, GH))
        box = [bx * SIDE // GW, by * SIDE // GH, (bx + 1) * SIDE // GW, (by + 1) * SIDE // GH]
        s = rng.normal(0, 1, size=(LAYERS, HEADS, GH * GW)).astype(np.float32)
        s[6, 5, by * GW + bx] += 12.0            # L27.h5: layer 6 is backbone 27
        blocks.append(s.astype("<f2").ravel())
        rows.append({"id": f"s{n}", "box": box, "centre": [(box[0] + box[2]) // 2, (box[1] + box[3]) // 2],
                     "chain": [500, 500], "kind": "blue"})
    meta = {"rows": rows, "grid": [GH, GW], "side": SIDE, "layers": [4 * o + 3 for o in range(LAYERS)],
            "q_heads": HEADS, "render": "served", "kv": "hq"}
    path = os.path.join(directory, "qwen4.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f)
    np.concatenate(blocks).tofile(os.path.join(directory, "qwen4.bin"))
    return path


class EngineScoreTest(unittest.TestCase):
    def test_a_qwen4_dump_is_read_with_its_own_geometry_and_its_head_found(self):
        with tempfile.TemporaryDirectory() as d:
            path = write_dump(d)
            meta, scores = engine_score.load(path)
            self.assertEqual(scores.shape, (SCENES, LAYERS, HEADS, GH * GW))
            out = io.StringIO()
            argv = sys.argv
            try:
                sys.argv = ["engine_score.py", path]
                with contextlib.redirect_stdout(out):
                    engine_score.main()
            finally:
                sys.argv = argv
            report = out.getvalue()
            self.assertIn("head read: L27.h5 (the set's best head", report)
            self.assertIn("CV top-1 head per fold: ['L27.h5', 'L27.h5', 'L27.h5', 'L27.h5', 'L27.h5']", report)


if __name__ == "__main__":
    unittest.main()
