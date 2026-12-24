"""`found_rules.py` on synthetic inputs whose answers are known (GitHub #1019).

    python tools/locate-sets/test_found_rules.py
"""

import math
import unittest

import found_rules as R


class Found(unittest.TestCase):
    def test_each_candidate_reads_its_own_answer(self):
        answers = {"p_none": 0.2, "p_yes": 0.9, "undetermined": 0.3, "picked": {"7": 0.8}, "pick_p": 0.6,
                   "heads_z": {"7": 2.5, "3": -0.1}}
        self.assertAlmostEqual(R.found_of("none", "records", answers, 7), 0.8)
        self.assertAlmostEqual(R.found_of("none", "logs", answers, 7), (0.8 + 0.9) / 2)
        self.assertAlmostEqual(R.found_of("undetermined", "prose", answers, 7), 0.7)
        self.assertAlmostEqual(R.found_of("picked", "prose", answers, 7), 0.8)
        self.assertAlmostEqual(R.found_of("pick", "prose", answers, 7), 0.6)
        self.assertAlmostEqual(R.found_of("heads", "prose", answers, 7), 2.5)
        self.assertIsNone(R.found_of("picked", "prose", answers, 3), "no yes/no asked of that pick")
        self.assertIsNone(R.found_of("none", "logs", {"p_none": 0.1}, 7), "a log's control needs its yes/no")

    def test_prefills_count_the_requests_each_candidate_asks(self):
        self.assertEqual(R.prefills("undetermined", "records"), 1, "one request, not two")
        self.assertEqual(R.prefills("pick", "records"), 1)
        self.assertEqual(R.prefills("heads", "records"), 1)
        self.assertEqual(R.prefills("picked", "records"), 2)
        self.assertEqual(R.prefills("none", "records"), 2)
        self.assertEqual(R.prefills("none", "logs"), 3)
        self.assertEqual(R.prefills("pick", "prose", "paragraph-choice"), 2)
        self.assertEqual(R.prefills("undetermined", "prose", "paragraph-heads"), 2)

    def test_the_heads_share_is_the_picks_reading_standardized(self):
        z = R.heads_z({1: 0.0, 2: 0.0, 3: 3.0})
        self.assertGreater(z["3"], 1.0)
        self.assertAlmostEqual(sum(z.values()), 0.0, places=9)
        self.assertEqual(R.candidates_for("choice", "read"), ("none", "undetermined", "picked", "pick"))
        self.assertIn("heads", R.candidates_for("shortlist", "read"))
        self.assertNotIn("heads", R.candidates_for("shortlist", "fold"))


class Cut(unittest.TestCase):
    def test_the_cut_is_the_smallest_that_flags_each_kind_at_its_rate(self):
        present = [0.9, 0.8, 0.7, 0.35]
        absent = {"removed": [0.1, 0.2, 0.3, 0.4, 0.5], "authored": [0.05, 0.6]}
        cut, kept = R.choose_cut(present, absent, {"removed": 0.60, "authored": 0.50})
        # removed needs 3 of 5 below: above 0.3; authored needs 1 of 2: above 0.05
        self.assertGreater(cut, 0.3)
        self.assertLess(cut, 0.35, "halfway to the next value above")
        self.assertEqual(kept, 4)

    def test_a_kind_with_no_question_constrains_nothing(self):
        cut, kept = R.choose_cut([0.1, 0.9], {"absent": []}, {"absent": 0.9})
        self.assertEqual(cut, -math.inf)
        self.assertEqual(kept, 2)

    def test_the_candidate_keeping_the_most_right_picks_goes_ties_to_fewer_prefills(self):
        def rows(present, absent):
            return [{"pick_right": True, "found": v} for v in present] + \
                   [{"absent": "absent", "found": v, "pick_right": False} for v in absent]
        by = {
            "none": rows([0.9, 0.8, 0.2], [0.1] * 8 + [0.3, 0.5]),
            "pick": rows([0.9, 0.8, 0.7], [0.1] * 9 + [0.6]),
            "undetermined": rows([0.9, 0.8, 0.7], [0.1] * 9 + [0.6]),
            "picked": rows([0.9, 0.8, None], [0.1] * 10),
        }
        costs = {"none": 2, "pick": 1, "undetermined": 1, "picked": 2}
        best, cut, table = R.choose_found(by, {"absent": 0.9}, costs)
        self.assertEqual(best, "undetermined", "pick and undetermined tie at 3 kept and 1 prefill; registered order")
        self.assertFalse(table["picked"]["eligible"], "a candidate missing an answer is out")
        self.assertEqual(table["none"]["right"], 2)
        self.assertEqual(table["pick"]["flagged"]["absent"], {"hits": 9, "n": 10})


class Choices(unittest.TestCase):
    def test_the_last_step_with_most_gold_picks_goes_ties_to_f1(self):
        rows = {"plain": [{"gold": True, "f1": 0.5}, {"gold": False, "f1": 0.5}],
                "paragraph-choice": [{"gold": True, "f1": 0.9}, {"gold": False, "f1": 0.6}],
                "paragraph-heads": [{"gold": False, "f1": 1.0}, {"gold": False, "f1": 1.0}]}
        self.assertEqual(R.choose_last_step(rows), "paragraph-choice")

    def test_the_narrowing_with_most_targets_in_its_first_16_goes_ties_to_the_control(self):
        self.assertEqual(R.choose_narrowing({"end": 40, "end+sum": 44}), "end+sum")
        self.assertEqual(R.choose_narrowing({"end": 44, "end+sum": 44}), "end")

    def test_end_plus_sum_standardizes_each_reading_over_the_candidates(self):
        out = R.end_plus_sum([1.0, 2.0, 3.0, 100.0], [30.0, 20.0, 10.0, 0.0], [True, True, True, False])
        self.assertEqual(out[3], -math.inf)
        self.assertAlmostEqual(out[0], 0.0, places=6)
        self.assertAlmostEqual(out[1], 0.0, places=6)


class Floors(unittest.TestCase):
    def rows(self, right, n, flagged, m, kind="absent"):
        out = [{"pick_right": i < right, "found": 0.9, "f1": 1.0} for i in range(n)]
        out += [{"absent": kind, "pick_right": False, "found": 0.1 if i < flagged else 0.9} for i in range(m)]
        return out

    def test_a_route_passes_when_every_floor_holds_and_says_by_how_many(self):
        short = [{"pick_right": True, "found": 0.9}] * 46
        v = R.judge_route("records", self.rows(90, 96, 22, 24), short, 0.5)
        self.assertTrue(v["pass"], v)
        right = v["floors"][0]
        self.assertEqual((right["hits"], right["n"], right["held_by"]), (90, 96, 90 - math.ceil(0.9 * 96)))

    def test_a_found_that_flags_too_few_misses_and_the_fallback_ignores_it(self):
        short = [{"pick_right": True, "found": 0.9}] * 46
        rows = self.rows(90, 96, 10, 24)
        self.assertFalse(R.judge_route("records", rows, short, 0.5)["pass"])
        self.assertTrue(R.judge_route("records", rows, short, 0.5, with_found=False)["pass"])

    def test_a_cut_that_rejects_right_picks_misses_kept(self):
        short = [{"pick_right": True, "found": 0.9}] * 46
        rows = self.rows(96, 96, 24, 24)
        for r in rows[:10]:
            r["found"] = 0.2
        v = R.judge_route("records", rows, short, 0.5)
        kept = [f for f in v["floors"] if f["floor"] == "records found kept"][0]
        self.assertFalse(kept["pass"])
        self.assertEqual(kept["held_by"], 86 - math.ceil(0.95 * 96))

    def test_prose_reads_its_pointers_and_a_rejected_pick_names_none(self):
        rows = [{"pick_right": True, "found": 0.9, "f1": 0.8} for _ in range(20)]
        rows += [{"absent": "deleted", "found": 0.1, "pick_right": False}] * 12
        rows += [{"absent": "cross", "found": 0.1, "pick_right": False}] * 12
        short = [{"pick_right": True, "found": 0.9}] * 67
        v = R.judge_route("prose", rows, short, 0.5, recall=(20, 20), compare=(67, 60))
        self.assertTrue(v["pass"], v)
        for r in rows[:6]:
            r["found"] = 0.1
        f1 = [f for f in R.judge_route("prose", rows, short, 0.5)["floors"] if "F1" in f["floor"]][0]
        self.assertAlmostEqual(f1["value"], 0.8 * 14 / 20)
        # a wrong pick above the cut is named, and its pointers count
        rows[0].update(found=0.9, pick_right=False, f1=0.5)
        f1 = [f for f in R.judge_route("prose", rows, short, 0.5)["floors"] if "F1" in f["floor"]][0]
        self.assertAlmostEqual(f1["value"], (0.8 * 14 + 0.5) / 20)

    def test_a_floor_on_fewer_than_ten_questions_is_not_judged(self):
        f = R.rate_floor("x", 0, 9, 0.9)
        self.assertFalse(f["judged"])
        self.assertTrue(f["pass"])


class Ladder(unittest.TestCase):
    def test_the_limit_is_the_largest_rung_every_smaller_one_held(self):
        self.assertEqual(R.ladder_limit({4: True, 8: True, 16: True, 32: False, 64: True}), 16)
        self.assertIsNone(R.ladder_limit({4: False, 8: True}))

    def test_a_prose_window_keeps_its_gold_paragraphs_whole(self):
        lines = []
        for p in range(10):
            if lines:
                lines.append("")
            lines.append(f"# P{p}")
            lines += [f"p{p} s{s}." for s in range(3)]
        gold = [lines.index("p2 s1."), lines.index("p7 s0.")]
        for seed in range(20):
            window, targets = R.paragraph_window(lines, gold, 12, seed)
            text = "\n".join(window)
            for s in range(3):
                self.assertIn(f"p2 s{s}.", text)
                self.assertIn(f"p7 s{s}.", text)
            self.assertEqual(sorted(window[t] for t in targets), ["p2 s1.", "p7 s0."])
            self.assertLessEqual(sum(1 for l in window if l and not l.startswith("# ")), 12)
            self.assertEqual([l for l in window if l.startswith("# ")], sorted(
                [l for l in window if l.startswith("# ")], key=lambda t: int(t[3:])), "document order")
        self.assertIsNone(R.paragraph_window(lines, gold, 5, 0), "the gold paragraphs alone pass 5")


class Apart(unittest.TestCase):
    """GitHub #1022: the plain `choice`'s pick, `found` from the `choice` asked under `hidden`."""

    def test_the_pick_is_the_plain_choices_and_found_the_hidden_ones(self):
        plain = [{"id": "a", "absent": None, "pick_right": True, "found": 0.99},
                 {"id": "b", "absent": None, "pick_right": False, "found": 0.98},
                 {"id": "c", "absent": "absent", "pick_right": False, "found": 0.97}]
        hidden = [{"id": "b", "absent": None, "pick_right": True, "found": 0.6},
                  {"id": "a", "absent": None, "pick_right": False, "found": 0.7},
                  {"id": "c", "absent": "absent", "pick_right": False, "found": 0.05}]
        rows = R.apart_rows(plain, hidden)
        self.assertEqual([(r["id"], r["pick_right"], r["found"]) for r in rows],
                         [("a", True, 0.7), ("b", False, 0.6), ("c", False, 0.05)])

    def test_a_question_either_request_left_unanswered_is_unanswered(self):
        plain = [{"id": "a", "absent": None, "pick_right": True, "found": 0.9},
                 {"id": "b", "absent": None, "pick_right": True, "found": 0.9}]
        hidden = [{"id": "a", "absent": None, "pick_right": False, "found": None, "unanswered": True}]
        rows = R.apart_rows(plain, hidden)
        self.assertEqual([(r["unanswered"], r["pick_right"], r["found"]) for r in rows],
                         [(True, False, None), (True, False, None)])

    def test_its_cut_flags_the_absent_at_their_rate_and_keeps_what_it_keeps(self):
        rows = [{"id": f"p{i}", "absent": None, "pick_right": i < 9, "found": 0.5 + i / 100} for i in range(10)]
        rows += [{"id": f"x{i}", "absent": "absent", "pick_right": False, "found": i / 10} for i in range(10)]
        rows.append({"id": "u", "absent": "absent", "pick_right": False, "found": None, "unanswered": True})
        got = R.apart_cut(rows, {"absent": 0.90})
        # 9 of the 10 answered absent below the cut: above 0.8, halfway to the next value above (0.9)
        self.assertAlmostEqual(got["cut"], 0.85)
        self.assertEqual((got["right"], got["right_picks"], got["present"]), (0, 9, 10))
        self.assertEqual(got["flagged"], {"absent": {"hits": 9, "n": 10}})
        self.assertEqual(R.apart_cut(rows, {"absent": 0.90})["cut"],
                         R.choose_cut([r["found"] for r in rows[:9]], {"absent": [r["found"] for r in rows[10:20]]},
                                      {"absent": 0.90})[0], "the cut every candidate of GitHub #1019 got")
        self.assertNotIn(R.APART, R.CANDIDATES, "GitHub #1019's registered choice is not re-run with it")
        _, _, table = R.choose_found({"undetermined": rows[:20]}, {"absent": 0.90}, {"undetermined": 1})
        self.assertEqual({k: v for k, v in table["undetermined"].items() if k not in ("eligible", "prefills")}, got,
                         "the figures every candidate of GitHub #1019 got, on the same rows")


class KeepAll(unittest.TestCase):
    """GitHub #1029: the largest cut that keeps every right calibration pick."""

    def test_it_sits_halfway_between_the_lowest_right_pick_and_the_absent_value_below_it(self):
        self.assertAlmostEqual(R.keep_all_cut([0.9, 0.4, 0.95], {"removed": [0.1, 0.3, 0.5], "authored": [0.2]}), 0.35)

    def test_with_no_absent_value_below_the_lowest_right_pick_it_is_that_pick(self):
        self.assertEqual(R.keep_all_cut([0.4, 0.9], {"removed": [0.6]}), 0.4)

    def test_its_figures_keep_every_right_pick_and_a_wrong_pick_moves_nothing(self):
        rows = [{"absent": None, "pick_right": True, "found": v} for v in (0.4, 0.9)]
        rows += [{"absent": None, "pick_right": False, "found": 0.35}]
        rows += [{"absent": "removed", "pick_right": False, "found": v} for v in (0.1, 0.3, 0.5)]
        got = R.keep_all_figures(rows)
        self.assertAlmostEqual(got["cut"], 0.35)
        self.assertEqual((got["kept"], got["right_picks"], got["present"]), (2, 2, 3))
        self.assertEqual(got["flagged"], {"removed": {"hits": 2, "n": 3}})


if __name__ == "__main__":
    unittest.main()
