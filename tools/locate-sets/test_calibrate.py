"""`calibrate.py` on synthetic dumps whose heads are known (GitHub #992).

Head 37 (L11.h5) puts its attention on the target segment's keys but its
last at the copy scaffold (a sum head), head 90 (L23.h10) a little on the
target's last key (an end head); every other
head is noise, and the content-free twin is noise everywhere. The procedure
must choose head 37 first for the vote and head 90 first among the end
heads, find every target, and judge the registered rules as written. The
readings and the last request's renders are held to the golden cases the
served port is held to (`crates/core/tests/fixtures/`).

    python tools/locate-sets/test_calibrate.py
"""

import json
import os
import tempfile
import types
import unittest

import numpy as np

import calibrate as C
import score

QWEN4 = {"layers": [4 * o + 3 for o in range(10)], "q_heads": 16}
SUM_HEAD, END_HEAD = 37, 90
FIXTURES = os.path.join(os.path.dirname(__file__), "..", "..", "crates", "core", "tests", "fixtures")


def state_of(family, segments, rng):
    if family == "records":
        return [{"id": j, "v": int(rng.integers(0, 99))} for j in range(segments)]
    lines = []
    for j in range(segments):
        lines.append(f"# Title {j}" if family == "prose" and j % 4 == 0 else f"line {j}")
    return "\n".join(lines)


def write_set(directory, name, n, seed, family="logs", unread=None):
    """A set (manifest.json) and its dump as the harness writes it with
    IGNIS_LOCATE_VARIANTS=s2,s2-na: the second question's twin reuses the
    first's offset, as a shared state's would. `unread` = (question, head)
    gives that head a row of -inf there."""
    rng = np.random.default_rng(seed)
    H = 160
    questions, rows, blocks, end = [], [], [], 0
    for i in range(n):
        segments = int(rng.integers(8, 30))
        keys, at = [], 0
        for j in range(segments):
            width = int(rng.integers(2, 7))
            keys.append([at, at + width])
            at += width + 1
        span = at - 1
        st = state_of(family, segments, rng)
        absent = i % 6 == 5
        owned = [j for j in range(segments) if not (family == "prose" and j % 4 == 0)]
        target = int(rng.choice(owned))
        variants = {}
        for v in ("s2", "s2-na"):
            if v == "s2-na" and i == 1:
                variants[v] = dict(rows[0]["variants"]["s2-na"], reused=True)
                continue
            s = rng.normal(0, 1, size=(H, span)).astype(np.float32)
            if v == "s2" and not absent:
                a, b = keys[target]
                s[SUM_HEAD, a:max(a + 1, b - 1)] += 8.0
                s[END_HEAD, b - 1] += 6.0
            if unread and unread[0] == i:
                s[unread[1], :] = -np.inf
            variants[v] = {"offset": end, "prompt_tokens": span + 60, "read_keys": [span] * 10}
            blocks.append(s.astype("<f2").ravel())
            end += s.size
        qid = f"{family}-{i:03}"
        questions.append({"id": qid, "family": family, "split": ("lexical", "paraphrase")[i % 2],
                          "absent": absent, "segments": segments, "state": st, "instruction": f"which {target}?",
                          "targets": [] if absent else [target]})
        rows.append({"id": qid, "family": family, "split": ("lexical", "paraphrase")[i % 2], "absent": absent,
                     "segments": segments, "span": [10, span], "targets": [] if absent else [target], "keys": keys,
                     "variants": variants})
    set_dir = os.path.join(directory, name)
    os.makedirs(set_dir)
    with open(os.path.join(set_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"seed": seed, "questions": questions}, f)
    np.concatenate(blocks).tofile(os.path.join(directory, f"{name}.bin"))
    with open(os.path.join(directory, f"{name}.jsonl"), "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    meta = {"set": name, "rows_file": f"{name}.jsonl", "bin_file": f"{name}.bin", "alphabet": [chr(65 + k) for k in range(26)],
            "variants": ["s2", "s2-na"], "reading": "read", "artifact": "synthetic", **QWEN4}
    path = os.path.join(directory, f"{name}.json")
    score.write_json(path, meta)
    return path, set_dir


def extract(directory, name, n, seed, family="logs", unread=None):
    dump, set_dir = write_set(directory, name, n, seed, family, unread)
    out = os.path.join(directory, f"{name}.npz")
    C.extract(types.SimpleNamespace(dump=dump, set=set_dir, out=out))
    return out, set_dir


class CalibrateTest(unittest.TestCase):
    def tearDown(self):
        C.close_all()
        score.set_geometry({})

    def test_the_procedure_finds_the_planted_heads_and_every_target(self):
        d = self.enterContext(tempfile.TemporaryDirectory())
        cal = [extract(d, name, 30, seed, family)[0]
               for name, seed, family in (("A", 1, "logs"), ("B", 2, "prose"), ("R", 3, "records"))]
        choice_path = os.path.join(d, "choice.json")
        C.choose(types.SimpleNamespace(cal=cal, out=choice_path))
        choice = C.read_json(choice_path)
        self.assertEqual(choice["vote"]["heads"][0], SUM_HEAD)
        self.assertEqual(choice["vote"]["names"][0], "L11.h5")
        self.assertEqual(choice["vote"]["k"], 1, "one head finds every target: the fewest heads win the tie")
        self.assertEqual(choice["end"]["heads"][0], END_HEAD)
        self.assertEqual(choice["end"]["k"], 8)
        fresh, fresh_dir = extract(d, "F", 24, 9, "prose")
        rank_path = os.path.join(d, "rank.json")
        C.rank(types.SimpleNamespace(choice=choice_path, features=[fresh], out=rank_path))
        ranked = C.read_json(rank_path)["questions"]
        present = [r for r in ranked if not r["absent"]]
        self.assertTrue(all(r["vote"]["hit"] and r["reading"]["hit"] and r["recall"] for r in present))
        # prose: a title line is never a candidate
        texts = {q["id"]: q["state"].split("\n") for q in C.read_json(os.path.join(fresh_dir, "manifest.json"))["questions"]}
        for r in ranked:
            self.assertFalse(any(texts[r["id"]][s].startswith("# ") for s in r["shortlist"]))
            self.assertEqual(r["shortlist"], sorted(r["shortlist"]))
            self.assertLessEqual(len(r["shortlist"]), C.SHORTLIST_LEN)
            self.assertEqual(r["reading"]["kind"], "sum")

    def test_a_reused_twin_is_read_from_its_offset_and_an_unread_head_abstains(self):
        d = self.enterContext(tempfile.TemporaryDirectory())
        path, _ = extract(d, "U", 4, 5, "logs", unread=(2, 12))
        rows = C.load([path])
        self.assertEqual([r["na_reused"] for r in rows], [False, True, False, False])
        self.assertEqual([r["unread_heads"] for r in rows], [0, 0, 1, 0])
        share = rows[2]["src"].get(rows[2], "share")
        self.assertTrue(np.isnan(share[12]).all())
        # the abstaining head names no segment, and the vote stands without it
        self.assertEqual(C.winners(rows[2]["src"].get(rows[2], "sum"), rows[2]["owned"])[12], -1)
        w, conf, _ = C.vote(rows[2]["src"].get(rows[2], "sum"), rows[2]["owned"], [12, SUM_HEAD])
        self.assertIn(w, rows[2]["targets"])
        self.assertEqual(conf, 0.5)

    def test_the_readings_are_the_served_ones(self):
        # golden22's readings, which crates/core/src/locate/reading.rs is held to
        with open(os.path.join(FIXTURES, "locate_readings.json"), encoding="utf-8") as f:
            cases = json.load(f)["readings"]
        for case in cases:
            q = np.array(case["q"], dtype=np.float64).reshape(case["heads"], case["span"])
            na = np.array(case["na"], dtype=np.float64).reshape(case["heads"], case["span"])
            keys = [None if k is None else tuple(k) for k in case["keys"]]
            feats = C.question_features(q, na, keys, case["span"])
            src = types.SimpleNamespace(get=lambda row, name: feats[name])
            row = {"src": src}
            heads = list(range(case["heads"]))
            for kind in ("end", "sum"):
                np.testing.assert_allclose(C.reading(row, heads, kind), case[kind], rtol=1e-4, atol=1e-3,
                                           err_msg=f"{case['name']} {kind}")

    def test_the_last_request_is_rendered_as_the_endpoint_renders_it(self):
        with open(os.path.join(FIXTURES, "locate_renders.json"), encoding="utf-8") as f:
            fixture = json.load(f)
        labels = fixture["labels"]
        for case in fixture["renders"]:
            if case["kind"] == "prose":
                text, named = C.in_paragraphs(case["lines"], case["candidates"], labels)
                self.assertEqual(text, case["text"], case["name"])
                self.assertEqual(dict(zip(labels, named)), case["labels"], case["name"])
            elif case["kind"] == "labelled":
                self.assertEqual(C.labelled(case["lines"], labels), case["text"])
        records = fixture["records"]
        question = {"family": "records", "state": [json.loads(r) for r in records["records"]], "instruction": "which?"}
        body, names = C.last_request(question, records["candidates"], labels)
        self.assertEqual(body["state"], records["text"])
        self.assertEqual(names, {"A": 0, "B": 2, "C": 3})
        self.assertEqual(list(body["questions"]["q"]["criteria"]), ["A", "B", "C"])

    def test_the_rules_are_judged_as_registered(self):
        def row(i, family, hit, right, segments, span, split="lexical", absent=False):
            return {"id": f"{family}-{i}", "family": family, "split": split, "absent": absent, "targets": [1],
                    "segments": segments, "candidates": segments, "span": span, "tier": segments, "dense": span < 2051,
                    "vote": {"hit": hit}, "reading": {"hit": hit}, "recall": True, "shortlist": [1],
                    "pick": 1 if right else 0, "right": right, "pointers": [1] if right else [0]}
        # logs: 43 short ones, 41 voted right -- the floor exactly; records 45, 43; prose 67, 58
        rows, n = [], 0
        for family, segments, hits, total in (("logs", 60, 41, 43), ("records", 20, 43, 45), ("prose", 40, 58, 67)):
            for k in range(total):
                rows.append(row(n, family, k < hits, True, segments, 900, ("lexical", "paraphrase")[k % 2]))
                n += 1
        labelled = {"questions": [{"id": r["id"], "hit": True} for r in rows]}
        out = C.judge_short(rows, labelled)
        self.assertTrue(all(f["pass"] for f in out["vote"]["floors"].values()))
        gap = 100.0 - 100.0 * 142 / 155
        self.assertAlmostEqual(out["vote"]["rule2"]["overall"]["gap"], round(gap, 2))
        self.assertFalse(out["vote"]["rule2"]["pass"], "8.4 points behind the labels: past the 5-point bar")
        self.assertFalse(out["vote"]["pass"])
        self.assertTrue(out["shortlist"]["heads_part"]["pass"])
        self.assertTrue(out["shortlist"]["pass"])
        # one logs hit fewer: under the floor
        rows[0]["vote"]["hit"] = False
        self.assertFalse(C.judge_short(rows, labelled)["vote"]["floors"]["logs"]["pass"])
        # long prose: right, recall and the paragraph F1 each a bar
        lines = ["# T", "a", "b", "", "# U", "c"]
        prose = [dict(row(k, "prose", True, True, 6, 90_000), targets=[1, 5], pointers=[1, 2]) for k in range(20)]
        states = {r["id"]: lines for r in prose}
        self.assertAlmostEqual(C.paragraph_f1([1, 2], [1, 5], lines), 2 / 3)
        long = C.judge_long(prose, states)["prose"]
        self.assertFalse(long["pass"], "a paragraph F1 of 0.67 is under 0.75")
        for r in prose:
            r["pointers"] = [2, 5]
        self.assertTrue(C.judge_long(prose, states)["prose"]["pass"])
        prose[0]["recall"] = prose[1]["recall"] = False
        self.assertFalse(C.judge_long(prose, states)["prose"]["pass"], "18 of 20 in the first 16: under 95%")


if __name__ == "__main__":
    unittest.main()
