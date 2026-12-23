"""`locate_found.py`: its fresh logs, and its routes asked of a scripted
server whose answers are known (GitHub #1019).

    python tools/locate-sets/test_locate_found.py
"""

import json
import re
import unittest

import found_rules as R
import locate_found as LF

ALPHABET = [chr(c) for c in range(ord("A"), ord("Z") + 1)] + [chr(c) for c in range(ord("a"), ord("z") + 1)]


class Oracle:
    """A server that knows the targets: a `choice` puts 0.9 on the label
    naming a target (spread evenly otherwise), "none" takes 0.8 where no
    label names one, `hidden` leaves 0.7 undetermined there, and a yes/no
    says yes at 0.9 where a target is labelled (0.2 otherwise)."""

    def __init__(self):
        self.rows = {}
        self.asked = []

    def get(self, key):
        return self.rows.get(key)

    def answer(self, missing, targets_text):
        for key, body in missing.items():
            self.asked.append(key)
            q = body["questions"]["q"]
            blocks, label = {}, None
            for line in body["state"].split("\n"):
                m = re.match(r"^(\w+): (.*)$", line)
                if m:
                    label = m.group(1)
                    blocks[label] = m.group(2)
                elif line.startswith("   ") and label is not None:
                    blocks[label] += " " + line.strip()
                else:
                    label = None
            hit = {k for k, text in blocks.items() if any(t in text for t in targets_text)}
            if q["type"] == "noul":
                self.rows[key] = {"answer": {"type": "noul", "yes": 0.9 if hit else 0.2}}
                continue
            labels = [k for k in q["criteria"] if k != "none"]
            p = {label: (0.9 if label in hit else 0.1 / len(labels)) for label in labels}
            u = None
            if "none" in q["criteria"]:
                p["none"] = 0.05 if hit else 0.8
            if q["undetermined"] == "hidden":
                u = 0.05 if hit else 0.7
            self.rows[key] = {"answer": {"type": "choice", "p": p, "undetermined": u}}


def settle(route, oracle, targets_text):
    for _ in range(10):
        try:
            return route()
        except LF.Need as need:
            assert need.requests, need.dump
            oracle.answer(need.requests, targets_text)
    raise AssertionError("never settled")


class FreshLogs(unittest.TestCase):
    def test_a_log_hosts_its_questions_its_removed_twin_and_written_absent_ones(self):
        qs = LF.log_hosts(7, [300], {300: 2}, 6, 2)
        self.assertEqual(len(qs), 2 * (6 + 2 + 6))
        for q in qs:
            lines = q["state"].split("\n")
            holding = [i for i, line in enumerate(lines) if LF._holds(q["event"], line)]
            if q["variant"] == "present":
                self.assertEqual(holding, q["targets"])
            else:
                self.assertEqual(holding, [], q["id"])
                self.assertEqual(q["targets"], [])
        by_log = {}
        for q in qs:
            by_log.setdefault((q["window"], q["variant"] == "removed"), q["state"])
        for (wid, removed), state in by_log.items():
            if not removed:
                twin = by_log[(wid, True)]
                errors = lambda s: sum(" ERROR " in line for line in s.split("\n"))
                self.assertEqual(errors(state), errors(twin), "the removed twin keeps its ERROR lines' count")


class Routes(unittest.TestCase):
    def test_the_last_request_reads_every_candidate_from_its_own_answers(self):
        lines = [f"10:{i:02d} INFO svc: routine {i}" for i in range(20)]
        lines[7] = "10:07 ERROR svc: checksum mismatch on block 9"
        q = {"id": "q", "family": "logs", "state": "\n".join(lines), "instruction": "Which line reports a checksum?",
             "targets": [7]}
        r = {"shortlist": [1, 3, 7, 9], "scores": {"1": 0.0, "3": 0.5, "7": 4.0, "9": 0.1}}
        oracle = Oracle()
        out = settle(lambda: LF.shortlist_read(q, r, ALPHABET, set(R.CANDIDATES), {"plain"}, oracle),
                     oracle, ["checksum"])["plain"]
        for c in R.CANDIDATES:
            self.assertEqual(out[c]["pick"], 7, c)
            self.assertTrue(out[c]["pick_right"])
        self.assertAlmostEqual(out["none"]["found"], (0.95 + 0.9) / 2)
        self.assertAlmostEqual(out["undetermined"]["found"], 0.95)
        self.assertAlmostEqual(out["picked"]["found"], 0.9)
        self.assertGreater(out["heads"]["found"], 1.0)
        kinds = sorted(k.split("|")[1] for k in oracle.asked)
        self.assertEqual(kinds, ["hidden", "none", "picked:C", "plain", "yesno"])

    def test_an_absent_question_is_asked_the_same_and_its_found_falls(self):
        lines = [f"10:{i:02d} INFO svc: routine {i}" for i in range(20)]
        q = {"id": "q", "family": "records", "state": "\n".join(lines), "instruction": "Which?", "targets": []}
        r = {"shortlist": [1, 3], "scores": {"1": 0.0, "3": 0.5}}
        oracle = Oracle()
        out = settle(lambda: LF.shortlist_read(q, r, ALPHABET, {"none", "undetermined"}, {"plain"}, oracle),
                     oracle, ["checksum"])["plain"]
        self.assertAlmostEqual(out["none"]["found"], 0.2)
        self.assertAlmostEqual(out["undetermined"]["found"], 0.3)
        self.assertNotIn("yesno", " ".join(oracle.asked), "a record array asks no yes/no")

    def test_prose_asks_its_paragraph_steps_and_names_the_sentence_inside(self):
        paras = [["# Alpha", "Alpha one.", "Alpha gold two."], ["# Beta", "Beta one.", "Beta two."],
                 ["# Gamma", "Gamma one."]]
        lines = []
        for p in paras:
            if lines:
                lines.append("")
            lines += p
        gold = lines.index("Alpha gold two.")
        q = {"id": "p", "key": "p", "family": "prose", "state": "\n".join(lines), "instruction": "Which?", "targets": [gold]}
        short = [lines.index("Alpha one."), lines.index("Beta one."), lines.index("Gamma one.")]
        r = {"shortlist": short, "scores": {str(s): float(i) for i, s in enumerate(short)}}
        scores = {"p": [0.0] * len(lines)}
        scores["p"][gold] = 5.0
        oracle = Oracle()
        out = settle(lambda: LF.shortlist_read(q, r, ALPHABET, set(R.CANDIDATES), set(R.LAST_STEPS), oracle,
                                               scores), oracle, ["gold"])
        self.assertFalse(out["plain"]["pick"]["pick_right"], "the plain step's candidates miss the gold sentence")
        self.assertTrue(out["paragraph-choice"]["pick"]["pick_right"])
        self.assertTrue(out["paragraph-heads"]["pick"]["pick_right"])
        self.assertAlmostEqual(out["paragraph-choice"]["pick"]["found"], 0.9 * 0.9, places=6)
        self.assertEqual(out["paragraph-choice"]["pick"]["prefills"], 2)

    def test_the_fold_alone_labels_every_template_then_every_row(self):
        lines = [f"10:{i % 60:02d} INFO svc: user {i} logged in" for i in range(30)]
        lines += [f"10:{i % 60:02d} DEBUG cache: hit ratio {i}" for i in range(30)]
        lines[40] = "10:40 ERROR db: deadlock detected on table orders"
        q = {"id": "f", "key": "f", "family": "logs", "state": "\n".join(lines), "instruction": "Which line reports a deadlock?",
             "targets": [40]}
        oracle = Oracle()
        out = settle(lambda: LF.fold_route(q, "choice", ALPHABET, {"pick", "none"}, oracle), oracle, ["deadlock"])
        self.assertEqual(out["plain"]["pick"]["pick"], 40)
        self.assertTrue(out["plain"]["none"]["pick_right"])
        with self.assertRaises(LF.Need) as need:
            LF.fold_route(q, "shortlist", ALPHABET, {"pick"}, Oracle())
        self.assertEqual(need.exception.dump, None if len(LF.fold_of(q["state"])[0].clusters) <= 5 else
                         ("level1", "f"))

    def test_a_refused_request_leaves_the_question_unanswered(self):
        q = {"id": "q", "family": "records", "state": "a\nb\nc", "instruction": "Which?", "targets": [1]}
        oracle = Oracle()
        view = LF.view_of(q, [0, 1, 2], ALPHABET, "records")
        oracle.rows[f"{view.key}|hidden"] = {"answer": {"type": "error", "status": 422, "error": {"code": "x"}}}
        with self.assertRaises(LF.Refused):
            LF.choice_read(q, ALPHABET, {"undetermined"}, oracle)


if __name__ == "__main__":
    unittest.main()
