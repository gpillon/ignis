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
import found_rules as R
import fold_cut as F
import qwen4_fresh_set
import r3set
import test_records_prefix



def real(which):
    """A manifest of real logs of the set's seed: a window of eight lines with
    seven asked, and one past the length that is asked."""
    row = {"window": "w", "tier": 100_000, "remove": None}
    return {
        "seed": F.SETS[which].real,
        "windows": {"w": [f"{which} {n}" for n in range(8)], "long": ["x", "y"]},
        "questions": [
            *({**row, "id": f"p{t}", "variant": "present", "instruction": f"which {t}", "targets": [t]} for t in range(7)),
            *({**row, "id": f"p{t}~removed", "variant": "removed", "instruction": f"which {t}", "targets": [], "remove": t} for t in range(7)),
            {**row, "id": "a0", "variant": "authored", "instruction": "which none", "targets": []},
            {**row, "id": "l0", "window": "long", "tier": 200_000, "variant": "present", "instruction": "which", "targets": [0]},
        ],
    }


class Sets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = {which: F.make(which, real(which)) for which in F.SETS}

    def test_a_set_is_the_same_each_time_and_no_two_share_a_question(self):
        self.assertEqual(self.docs["fresh"], F.make("fresh", real("fresh")))
        states = [set(doc["states"]) for doc in self.docs.values()]
        self.assertFalse(states[0] & states[1] or states[0] & states[2] or states[1] & states[2])

    def test_the_seeds_a_verdict_is_read_on_are_in_no_other_set(self):
        used = {seed for fresh in qwen4_fresh_set.SETS.values() for seed in fresh.seeds.values()} | set(range(20261222, 20261233))
        for which in ("fresh", "second"):
            self.assertNotIn(F.SETS[which].logs, used)
            self.assertFalse(set(F.SETS[which].ids) & set(F.id_lookups.SEEDS))
            self.assertNotEqual(F.SETS[which].real, r3set.SEED)

    def test_a_set_takes_the_real_logs_drawn_for_it_alone(self):
        with self.assertRaisesRegex(SystemExit, "second takes the real logs drawn with seed"):
            F.make("second", real("fresh"))

    def test_a_target_is_a_line_of_its_state_and_an_absent_question_has_none(self):
        doc = self.docs["fresh"]
        for q in doc["questions"]:
            self.assertEqual(q["variant"] == "present", bool(q["targets"]), q)
            self.assertTrue(all(t < len(doc["states"][q["state"]].split("\n")) for t in q["targets"]))
        self.assertEqual(len({q["id"] for q in doc["questions"]}), len(doc["questions"]))

    def test_a_windows_first_five_present_questions_are_asked_again_without_their_lines(self):
        doc = self.docs["fresh"]
        asked = {q["id"]: doc["states"][q["state"]] for q in doc["questions"] if q["set"] == "real"}
        self.assertEqual(sorted(asked), sorted(["a0", *(f"p{n}" for n in range(7)), *(f"p{n}~removed" for n in range(5))]))
        self.assertEqual({asked[f"p{n}~removed"] for n in range(5)}, {"fresh 5\nfresh 6\nfresh 7"})
        self.assertEqual(asked["a0"], asked["p0"])

    def test_each_file_is_asked_its_own_part_of_every_set(self):
        ids = {"ids present", "ids absent"}
        present = {"real present", "real authored"}
        for doc in self.docs.values():
            asked = {file: set(F.parts(F.asked_of(file, doc))) for file in F.FLOORS}
            self.assertEqual(asked["27b"], ids | present | {"real removed"})
            self.assertEqual(asked["trellis"], ids | present | {"logs removed", "logs authored"})
            self.assertEqual(asked["nvfp4"], asked["trellis"])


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
            F.write(path["old.exe"], 0), F.write(path["new.exe"], 1), F.write(path["fresh.json"], F.make("fresh", real("fresh")))
            args = types.SimpleNamespace(set=path["fresh.json"], file="nvfp4", before=path["old.exe"], new=path["new.exe"], out=out,
                                         bind="127.0.0.1:1", server="--both 1", server_new="--one 2")
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                F.run(args), F.run(args), F.judge(args)
            self.assertEqual(started, [("old.exe", "--both 1"), ("new.exe", "--both 1 --one 2")], "a complete build is not asked again")
            self.assertIn("nvfp4: misses", said.getvalue())
            self.assertIn("27b: not asked of both builds", said.getvalue())
            self.assertIn("MISSES ids absent flagged: 0/36, needs 75%; before 0/36", said.getvalue())
            self.assertIn("real present: right 1/7 (before 1, 0 lost), picked right 1/7", said.getvalue())
            F.write(path["fresh.json"], {**F.read(path["fresh.json"]), "other": 1})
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
QUESTIONS += [question("real", "present", n) for n in range(100)]
QUESTIONS += [question("logs", variant, n) for variant in ("removed", "authored") for n in range(60)]


def answers(wrong=None, unnamed=None, refused=None):
    """Each question answered right, but the first `wrong[group]` picking
    another line, the first `unnamed[group]` not named (absent questions are
    unnamed unless in `wrong`) and the first `refused[group]` refused; a group
    is a set, a variant and an id kind."""
    out = {}
    for q in QUESTIONS:
        group, n = (q["set"], q["variant"], q["ids"]), int(q["id"].rsplit("-", 1)[1])
        missed = n < (wrong or {}).get(group, 0)
        here = q["variant"] == "present"
        pick = 1 if here and not missed else 2
        low = n < (unnamed or {}).get(group, 0) if here else not missed
        out[q["id"]] = {"id": q["id"], "named": None if low else pick, "pick": pick, "found": 0.2 if low else 0.9}
        if n < (refused or {}).get(group, 0):
            out[q["id"]] = {"id": q["id"], "refused": "locate_too_long"}
    return out


class Chance(unittest.TestCase):
    """What a pool's size resolves, as the finding registers it."""

    def test_the_chance_of_a_net_loss_is_exact(self):
        # One of two lost and none gained, or both lost.
        self.assertAlmostEqual(F.over(2, 0, 0.1, 0.2), 2 * 0.1 * 0.7 + 0.1 ** 2)
        self.assertEqual(F.over(5, 5, 0.5, 0.5), 0)

    def test_a_pool_of_125_allows_three_and_what_that_tells_apart(self):
        self.assertEqual([F.allowed(n) for n in (0, 1, 25, 60, 77, 125, 130)], [0, 0, 1, 2, 3, 3, 4])
        self.assertAlmostEqual(F.over(125, 3, F.FLIPS, F.FLIPS), 0.098, places=3)
        self.assertAlmostEqual(F.over(125, 3, F.FLIPS + 0.05, F.FLIPS), 0.773, places=3)
        self.assertAlmostEqual(F.over(125, 3, 0.05, 0), 0.876, places=3)


class Judging(unittest.TestCase):
    sequence, removed, present = ("ids", "present", "sequence"), ("logs", "removed", None), ("real", "present", None)
    # The fold before loses the ids in sequence.
    before = answers(wrong={sequence: 30})
    under = "holds, under a floor the build before misses too"

    def missed(self, new, before=None):
        bars = F.bars_of("trellis", QUESTIONS, before or self.before, new)
        return F.verdict(bars), [b["bar"] for b in bars if b["state"] != "holds"]

    def test_the_floors_are_the_served_ones(self):
        self.assertEqual(F.FLOORS["27b"], R.FLAG_RATES["logs"])
        for file in ("trellis", "nvfp4"):
            self.assertEqual(F.FLOORS[file], {"removed": test_records_prefix.rust("FLAGGED_REMOVED"),
                                              "authored": test_records_prefix.rust("FLAGGED_AUTHORED")})
        self.assertEqual(R.KEPT_RATE, test_records_prefix.rust("KEPT"))

    def test_whole_ids_and_the_rest_as_before_hold_every_bar(self):
        self.assertEqual(self.missed(answers()), ("holds", []))

    def test_the_build_before_misses_the_ids_in_sequence(self):
        self.assertEqual(self.missed(self.before), ("misses", ["ids right", "ids in sequence right"]))

    def test_a_bar_with_no_question_is_an_error_by_its_name(self):
        for part, name in ((("real", "present"), "other logs right"), (("logs", "removed"), "other logs removed flagged"),
                           (("ids", "absent"), "ids absent flagged")):
            asked = [q for q in QUESTIONS if (q["set"], q["variant"]) != part]
            with self.assertRaisesRegex(SystemExit, f"trellis: no question for the bar '{name}'"):
                F.bars_of("trellis", asked, self.before, answers())

    def test_an_id_the_heads_lose_is_a_miss_no_cut_mends(self):
        self.assertEqual(self.missed(answers(wrong={self.sequence: 7})), ("misses", ["ids in sequence right"]))

    def test_an_id_found_does_not_name_is_the_cuts(self):
        self.assertEqual(self.missed(answers(unnamed={self.sequence: 7})), ("found alone misses", ["ids in sequence right"]))
        self.assertEqual(self.missed(answers(wrong={("ids", "absent", "hex"): 11})), ("found alone misses", ["ids absent flagged"]))

    def test_the_other_logs_are_held_to_the_loss_a_change_that_does_nothing_passes(self):
        self.assertEqual(self.missed(answers(wrong={self.present: 3}))[0], "holds")
        self.assertEqual(self.missed(answers(wrong={self.present: 4})), ("misses", ["other logs right"]))
        both = answers(wrong={self.sequence: 30, self.present: 40})
        self.assertEqual(self.missed(answers(wrong={self.present: 43}), both)[0], "holds", "against the build before, whatever its rate")
        # Four lost and one gained, on another question.
        apart = {**answers(), "real-present-None-99": {"named": 2, "pick": 2}}
        self.assertEqual(self.missed(answers(wrong={self.present: 4}), apart)[0], "holds")

    def test_picks_are_held_to_picks_so_what_the_heads_lose_is_never_founds(self):
        # 64 right picks become 59, of which the builds name 61 and 57.
        before = answers(wrong={self.sequence: 30, self.present: 36}, unnamed={self.present: 39})
        new = answers(wrong={self.present: 41}, unnamed={self.present: 43})
        self.assertEqual(self.missed(new, before), ("misses", ["other logs right"]))
        self.assertEqual(self.missed(answers(unnamed={self.present: 4})), ("found alone misses", ["other logs right"]))

    def test_a_refusal_is_a_miss_of_the_build_that_gave_it(self):
        self.assertEqual(self.missed(answers(refused={self.present: 4})), ("misses", ["other logs right"]))
        # Three refused, and one more that `found` alone does not name.
        self.assertEqual(self.missed(answers(refused={self.present: 3}, unnamed={self.present: 4})), ("misses", ["other logs right"]))
        self.assertEqual(self.missed(answers(refused={("ids", "absent", "hex"): 11})), ("misses", ["ids absent flagged"]))
        self.assertEqual(self.missed(answers(), answers(refused={self.present: 60}))[0], "holds", "the build before's own")

    def test_the_absent_questions_are_held_to_the_build_before_in_one_pool(self):
        authored = ("logs", "authored", None)
        self.assertEqual(self.missed(answers(wrong={self.removed: 2, authored: 1}))[0], "holds")
        self.assertEqual(self.missed(answers(wrong={self.removed: 2, authored: 2})), ("found alone misses", ["other logs absent flagged"]))

    def test_a_floor_the_build_before_misses_too_has_a_verdict_of_its_own(self):
        floor = "other logs removed flagged"
        # Twelve of sixty may be named; the pool allows three more than before.
        before = answers(wrong={self.sequence: 30, self.removed: 11})
        self.assertEqual(self.missed(answers(wrong={self.removed: 12}), before), ("holds", []))
        self.assertEqual(self.missed(answers(wrong={self.removed: 13}), before), ("found alone misses", [floor]))
        before = answers(wrong={self.sequence: 30, self.removed: 13})
        self.assertEqual(self.missed(answers(wrong={self.removed: 15}), before), (self.under, [floor]))
        self.assertEqual(self.missed(answers(wrong={self.removed: 16}), before), ("found alone misses", [floor]))
        self.assertEqual(self.missed(answers(wrong={self.removed: 15, self.present: 4}), before)[0], "misses", "a miss is no less one beside it")

    def test_the_right_picks_kept_are_each_builds_own(self):
        kept = "other logs right picks kept"
        before = answers(wrong={self.sequence: 30}, unnamed={self.present: 5})
        self.assertEqual(self.missed(answers(unnamed={self.present: 6}), before), ("found alone misses", [kept]))
        before = answers(wrong={self.sequence: 30}, unnamed={self.present: 6})
        self.assertEqual(self.missed(answers(unnamed={self.present: 9}), before), (self.under, [kept]))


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
