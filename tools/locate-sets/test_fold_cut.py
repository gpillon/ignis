"""The fold's cut judged against the build before it (GitHub #1031):
`python tools/locate-sets/test_fold_cut.py`."""

import contextlib
import io
import os
import subprocess
import tempfile
import types
import unittest
from unittest import mock

import accept22
import fold_cut as F
import qwen4_fresh_set

REAL = {
    "windows": {"w": ["a one", "b two", "c three"], "long": ["x", "y"]},
    "questions": [
        *({"id": f"p{t}", "window": "w", "tier": 100_000, "variant": "present", "instruction": f"which {t}", "targets": [t], "remove": None}
          for t in range(3)),
        *({"id": f"p{t}~removed", "window": "w", "tier": 100_000, "variant": "removed", "instruction": f"which {t}", "targets": [], "remove": t}
          for t in range(3)),
        {"id": "a0", "window": "w", "tier": 100_000, "variant": "authored", "instruction": "which none", "targets": [], "remove": None},
        {"id": "l0", "window": "long", "tier": 200_000, "variant": "present", "instruction": "which", "targets": [0], "remove": None},
    ],
}


class Sets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = {which: F.make(which, REAL if which == "fresh" else None) for which in F.SETS}

    def test_a_set_is_the_same_each_time_and_no_two_share_a_question(self):
        self.assertEqual(self.docs["fresh"], F.make("fresh", REAL))
        states = [set(doc["states"]) for doc in self.docs.values()]
        self.assertFalse(states[0] & states[1] or states[0] & states[2] or states[1] & states[2])

    def test_the_seeds_a_verdict_is_read_on_are_in_no_other_set(self):
        used = {seed for fresh in qwen4_fresh_set.SETS.values() for seed in fresh.seeds.values()} | set(range(20261222, 20261233))
        for which in ("fresh", "second"):
            self.assertNotIn(F.SETS[which].logs, used)
            self.assertFalse(set(F.SETS[which].ids) & set(F.id_lookups.SEEDS))

    def test_a_target_is_a_line_of_its_state_and_an_absent_question_has_none(self):
        doc = self.docs["fresh"]
        for q in doc["questions"]:
            self.assertEqual(q["variant"] == "present", bool(q["targets"]), q)
            self.assertTrue(all(t < len(doc["states"][q["state"]].split("\n")) for t in q["targets"]))
        self.assertEqual(len({q["id"] for q in doc["questions"]}), len(doc["questions"]))

    def test_a_real_manifest_keeps_every_second_removed_twin_and_no_longer_window(self):
        doc = self.docs["fresh"]
        real = {q["id"]: doc["states"][q["state"]] for q in doc["questions"] if q["set"] == "real"}
        self.assertEqual(sorted(real), ["a0", "p0", "p0~removed", "p1", "p2", "p2~removed"])
        self.assertEqual(real["p2~removed"], "a one\nb two")

    def test_each_file_is_asked_its_own_part(self):
        asked = {(which, file): {(q["set"], q["variant"]) for q in F.asked_of(file, doc)}
                 for which, doc in self.docs.items() for file in F.FLOORS}
        ids = {("ids", "present"), ("ids", "absent")}
        logs = {("logs", "present"), ("logs", "removed"), ("logs", "authored")}
        real = {("real", "present"), ("real", "authored")}
        self.assertEqual(asked["fresh", "27b"], ids | real | {("real", "removed")})
        self.assertEqual(asked["fresh", "trellis"], ids | logs | real)
        self.assertEqual(asked["second", "27b"], ids | logs, "with no real log, the synthetic ones")


class Asking(unittest.TestCase):
    def test_a_states_questions_go_together_eight_a_request_and_none_twice(self):
        questions = [{"id": f"{s}{n}", "state": s, "instruction": "which"} for n in range(10) for s in (0, 1)]
        self.assertEqual([[q["id"] for q in batch] for batch in F.requests_of(questions)],
                         [[f"{s}{n}" for n in part] for s in ("0", "1") for part in (range(8), range(8, 10))])
        sent = []

        def post(url, body, timeout):
            sent.append(body)
            return 200, {"answers": {id: {"segment": None, "ranking": [{"segment": 3}], "found": 0.1} for id in body["questions"]}}, 80.0
        kept, was = {"01": {"id": "01"}}, accept22.post
        accept22.post = post
        try:
            F.ask({"states": ["zero", "one"]}, questions, "url", kept, lambda: None)
        finally:
            accept22.post = was
        self.assertEqual([body["state"] for body in sent], ["zero", "zero", "one", "one"])
        self.assertNotIn("01", sent[0]["questions"], "an answer kept is not asked again")
        self.assertEqual(len(kept), 20)
        self.assertEqual({q["type"] + q["kind"] + q["compression"] for q in sent[0]["questions"].values()}, {"locatelogtemplate_fold"})

    def test_a_run_asks_each_build_the_whole_set_once_and_is_judged(self):
        started = []

        def served(exe, args, flags, log):
            started.append((os.path.basename(exe), flags))
            return mock.Mock(spec=subprocess.Popen)

        def post(url, body, timeout):
            return 200, {"answers": {id: {"segment": 1, "ranking": [{"segment": 1}], "found": 0.9} for id in body["questions"]}}, 8.0
        with tempfile.TemporaryDirectory() as out, mock.patch.object(F, "served", served), mock.patch.object(accept22, "post", post):
            path = {name: os.path.join(out, name) for name in ("old.exe", "new.exe", "fresh.json")}
            F.write(path["old.exe"], 0), F.write(path["new.exe"], 1), F.write(path["fresh.json"], F.make("fresh", REAL))
            args = types.SimpleNamespace(set=path["fresh.json"], file="nvfp4", today=path["old.exe"], new=path["new.exe"], out=out,
                                         bind="127.0.0.1:1", server="--both 1", server_new="--one 2")
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                F.run(args), F.run(args), F.judge(args)
            self.assertEqual(started, [("old.exe", "--both 1"), ("new.exe", "--both 1 --one 2")], "a complete build is not asked again")
            self.assertIn("nvfp4: misses", said.getvalue())
            self.assertIn("27b: not asked of both builds", said.getvalue())
            self.assertIn("MISSES ids absent flagged: 0/36, needs 75%; today 0/36", said.getvalue())
            F.write(path["fresh.json"], F.make("fresh"))
            with self.assertRaises(SystemExit, msg="answers of another set are not judged"):
                F.judge(args)

    def test_an_answers_pick_is_its_segment_or_its_rankings_first(self):
        answers = {"a": {"segment": 4, "ranking": [{"segment": 4}], "found": 0.9}, "b": {"segment": None, "ranking": [{"segment": 7}], "found": 0.1},
                   "c": {"error": "too long", "code": "locate_too_long"}}
        rows = {id: F.row_of(200, {"answers": answers}, id) for id in answers}
        self.assertEqual([(rows[id]["named"], rows[id]["pick"]) for id in "ab"], [(4, 4), (None, 7)])
        self.assertEqual(rows["c"]["refused"], "locate_too_long")
        self.assertEqual(F.row_of(422, {"error": {"code": "bad"}}, "a")["refused"], "bad")


def question(part, variant, n, ids=None):
    return {"set": part, "id": f"{part}-{variant}-{ids}-{n}", "variant": variant, "ids": ids, "targets": [1] if variant == "present" else []}


QUESTIONS = [question("ids", "present", n, ids) for ids in ("sequence", "digits", "hex") for n in range(40)]
QUESTIONS += [question("ids", "absent", n, "hex") for n in range(40)]
QUESTIONS += [question("logs", variant, n) for variant in ("present", "removed", "authored") for n in range(100)]


def answers(wrong=None, unnamed=None):
    """Each question answered right, but the first `wrong[group]` picking
    another line and the first `unnamed[group]` not named (absent questions
    are unnamed unless in `wrong`); a group is a set, a variant and an id kind."""
    out = {}
    for q in QUESTIONS:
        group, n = (q["set"], q["variant"], q["ids"]), int(q["id"].rsplit("-", 1)[1])
        missed = n < (wrong or {}).get(group, 0)
        here = q["variant"] == "present"
        pick = 1 if here and not missed else 2
        low = n < (unnamed or {}).get(group, 0) if here else not missed
        out[q["id"]] = {"id": q["id"], "named": None if low else pick, "pick": pick, "found": 0.2 if low else 0.9}
    return out


class Judging(unittest.TestCase):
    sequence, removed, present = ("ids", "present", "sequence"), ("logs", "removed", None), ("logs", "present", None)
    # Today's fold loses the ids in sequence.
    today = answers(wrong={("ids", "present", "sequence"): 30})

    def missed(self, new, today=None):
        bars = F.bars_of("trellis", QUESTIONS, today or self.today, new)
        return F.verdict(bars), [b["bar"] for b in bars if not b["pass"]]

    def test_whole_ids_and_the_rest_as_today_hold_every_bar(self):
        self.assertEqual(self.missed(answers()), ("holds", []))
        self.assertEqual(len(F.bars_of("trellis", QUESTIONS, self.today, answers())), 7, "no real log was asked")

    def test_the_build_before_misses_the_ids_in_sequence(self):
        self.assertEqual(self.missed(self.today), ("misses", ["ids right", "ids in sequence right"]))

    def test_an_id_the_heads_lose_is_a_miss_no_cut_mends(self):
        self.assertEqual(self.missed(answers(wrong={self.sequence: 7})), ("misses", ["ids in sequence right"]))

    def test_an_id_found_does_not_name_is_the_cuts(self):
        self.assertEqual(self.missed(answers(unnamed={self.sequence: 7})), ("found alone misses", ["ids in sequence right"]))
        self.assertEqual(self.missed(answers(wrong={("ids", "absent", "hex"): 11})), ("found alone misses", ["ids absent flagged"]))

    def test_other_logs_are_held_two_points_under_today(self):
        self.assertEqual(self.missed(answers(wrong={self.present: 2}))[0], "holds")
        self.assertEqual(self.missed(answers(wrong={self.present: 3})), ("misses", ["logs right"]))
        both = answers(wrong={self.sequence: 30, self.present: 40})
        self.assertEqual(self.missed(answers(wrong={self.present: 42}), both)[0], "holds", "against today's, whatever its rate")

    def test_a_floor_today_misses_too_is_read_against_today(self):
        self.assertEqual(self.missed(answers(wrong={self.removed: 21})), ("found alone misses", ["logs removed flagged"]))
        both = answers(wrong={self.sequence: 30, self.removed: 25})
        self.assertEqual(self.missed(answers(wrong={self.removed: 27}), both)[0], "holds")
        self.assertEqual(self.missed(answers(wrong={self.removed: 28}), both), ("found alone misses", ["logs removed flagged"]))

    def test_a_refused_question_is_neither_right_nor_flagged(self):
        new = answers()
        for q in QUESTIONS:
            if q["variant"] == "absent" or q["ids"] == "hex":
                new[q["id"]] = {"id": q["id"], "refused": "locate_too_long"}
        self.assertEqual(self.missed(new), ("misses", ["ids right", "ids absent flagged"]))


class Refit(unittest.TestCase):
    questions = [question("ids", "present", n, "hex") for n in range(40)] + [question("ids", "absent", n, "hex") for n in range(20)]

    def found(self, present, absent):
        values = dict(zip([q["id"] for q in self.questions], present + absent))
        return F.refit("nvfp4", self.questions, {q["id"]: {"id": q["id"], "named": 1, "pick": 1, "found": values[q["id"]]} for q in self.questions})

    def test_the_cut_that_keeps_every_right_pick_where_it_flags_enough(self):
        cut = self.found([0.6] * 40, [0.1] * 16 + [0.4] + [0.7] * 3)
        self.assertEqual((cut["chosen"], cut["keeps_every_right_pick"]["flagged"]), (0.5, {"ids absent": [17, 20]}))

    def test_else_the_smallest_that_flags_enough_where_it_keeps_enough(self):
        cut = self.found([0.05] * 2 + [0.6] * 38, [0.1] * 15 + [0.7] * 5)
        self.assertEqual(cut["chosen"], 0.35)
        self.assertEqual(cut["flags_at_the_floors"]["kept"], {"ids": [38, 40]})

    def test_else_none(self):
        self.assertIsNone(self.found([0.05] * 3 + [0.6] * 37, [0.1] * 15 + [0.7] * 5)["chosen"])


if __name__ == "__main__":
    unittest.main()
