"""The measurement's requests and its judge, on rows whose verdict is known
(`python tools/decide-repeats/test_decide_repeats.py`; no server)."""

import copy
import unittest

import decide_repeats as dr


def row(kind, name, ms, answer, **more):
    return {"kind": kind, "id": name, "ms": ms, "answer": answer, **more}


def one_pass(scale=1.0, share=0.75, wrong=0):
    """Ten text twins with the answer, `wrong` of them answered wrong, and one array."""
    rows = [row("twin noul", f"t{i}", 50 * scale, {"noul": share}, settled=True, right=i >= wrong) for i in range(10)]
    return rows + [row("records", "3/0/q", 100 * scale, {"type": "choice", "choice": "red"})]


def legs(today=None, new=None, pairs=3):
    return {"today": {p: copy.deepcopy(today or [one_pass(), one_pass()]) for p in range(pairs)},
            "new": {p: copy.deepcopy(new or [one_pass(), one_pass()]) for p in range(pairs)}}


def whole(wrong=0):
    return [row("located record", f"l{i}", 600, {"segment": i}, right=i >= wrong) for i in range(20)]


def judge(legs, wrong=0):
    return dr.judge_file(legs, {"today": whole(), "new": whole(wrong)})


class Requests(unittest.TestCase):
    def test_the_arrays_ask_eighteen_choices_whose_named_record_is_there(self):
        asks = dr.records_asks()
        self.assertEqual(len(asks), 18)
        for _, name, body in asks:
            question = body["questions"]["q"]
            self.assertEqual(len(body["state"]), int(name.split("/")[0]))
            self.assertTrue(any(f"is {r['name']} in" in question["instructions"] for r in body["state"]))
            self.assertEqual(set(question["criteria"]), {"red", "blue", "green"})

    def test_the_folded_logs_ask_every_question_of_three_logs_in_one_request_each(self):
        asks = dr.folded_asks()
        self.assertEqual(len(asks), 3)
        for _, _, body, targets in asks:
            self.assertEqual(set(targets), set(body["questions"]))
            self.assertEqual(body["state"].count("\n") + 1, 3000)
            self.assertGreater(len(body["questions"]), 1)
            self.assertEqual({q["compression"] for q in body["questions"].values()}, {"template_fold"})


    def test_each_file_is_asked_records_it_was_not_asked_before_and_the_logs_read_whole(self):
        kinds = {file: [(kind, len(body["questions"])) for kind, _, body, _ in dr.whole_asks(file)] for file in dr.FILES}
        count = lambda file, kind: sum(n for k, n in kinds[file] if k == kind)
        self.assertEqual([count(f, "located record") for f in ("nvfp4", "trellis", "27b")], [280, 280, 160])
        self.assertEqual([len([k for k, _ in kinds[f] if k == "log read whole"]) for f in ("nvfp4", "trellis", "27b")], [3, 3, 0])

    def test_a_locate_is_right_where_it_names_a_target_or_names_nothing_without_one(self):
        self.assertTrue(dr.right({"segment": 4}, [3, 4]))
        self.assertFalse(dr.right({"segment": 5}, [3, 4]))
        self.assertFalse(dr.right({}, [3, 4]))
        self.assertTrue(dr.right({}, None))
        self.assertFalse(dr.right({"segment": 5}, None))


class Judge(unittest.TestCase):
    def test_the_same_answers_as_fast_hold_every_bar(self):
        verdicts, _ = judge(legs())
        self.assertEqual(set(verdicts.values()), {"held"}, verdicts)

    def test_one_answer_in_other_bits_between_two_passes_misses(self):
        verdicts, _ = judge(legs(new=[one_pass(), one_pass(share=0.7500001)]))
        self.assertEqual(verdicts["no answer moves between passes"], "missed")

    def test_todays_build_may_move_its_answers(self):
        verdicts, notes = judge(legs(today=[one_pass(), one_pass(share=0.5)]))
        self.assertEqual(verdicts["no answer moves between passes"], "held")
        self.assertIn("answers moved between passes: today [10, 10, 10], new [0, 0, 0]", notes)

    def test_one_twin_fewer_right_than_todays_median_pass_misses(self):
        self.assertEqual(judge(legs(new=[one_pass(wrong=1)] * 2))[0]["text twins right on no fewer than today"], "missed")
        same = judge(legs(today=[one_pass(wrong=1)] * 2, new=[one_pass(wrong=1)] * 2))[0]
        self.assertEqual(same["text twins right on no fewer than today"], "held")

    def test_three_locates_fewer_right_hold_and_four_miss(self):
        name = "locates right on no fewer than today less 3"
        self.assertEqual([judge(legs(), wrong)[0][name] for wrong in (3, 4)], ["held", "missed"])

    def test_a_kind_slower_by_more_than_the_bar_in_every_pair_misses_and_a_split_one_is_open(self):
        slower = judge(legs(new=[one_pass(scale=1.2)] * 2))[0]
        self.assertEqual((slower["time, twin noul"], slower["time, records"]), ("missed", "missed"))
        split = legs()
        split["new"][1] = [one_pass(scale=1.2)] * 2
        self.assertEqual(judge(split)[0]["time, records"], "open")

    def test_a_question_without_an_answer_misses_on_either_build(self):
        broken = one_pass()
        broken[0]["answer"] = {"outcome": "void", "message": "refused"}
        self.assertEqual(judge(legs(today=[broken, broken]))[0]["every question answered"], "missed")
        failed = one_pass()
        failed[-1]["answer"] = {"error": "a refusal"}
        self.assertEqual(judge(legs(new=[failed, failed]))[0]["every question answered"], "missed")

    def test_the_benchs_twins_become_rows(self):
        def record(which, medium, outcome):
            return {"set": "twins", "id": f"age/{which}", "setting": "hidden", "kind": "number", "ms": 9.0, "expected": 34,
                    "twin": {"pair": "age", "part": "numeric", "medium": medium, "which": which}, "outcome": outcome}
        answered = {"outcome": "answered", "read": {"given": {"number": 34}, "confidence": 0.9, "undetermined": None}, "right": True}
        rows = dr.twin_rows({"records": [record("having", "text", answered), record("lacking", "text", answered),
                                         record("having", "image", answered), {"set": "authored"}]})
        self.assertEqual([(r["kind"], r["settled"]) for r in rows], [("twin number", True), ("twin number", False), ("twin number", False)])
        self.assertEqual(dr.rights(rows), {("twin number", "age/having hidden")})
        self.assertEqual(dr.unanswered(rows), [])


class Temperature(unittest.TestCase):
    def grid(self, at_proposed):
        read = {"outcome": "answered", "right": True, "read": {"probabilities": {"a": 0.9, "b": 0.1}}}
        return {"records": [{"set": s, "expected": "a", "outcome": read} for s in ("authored", "twins")],
                "fits": [{"setting": "hidden", "temperature": 2.4, "log_loss": 0.40, "log_loss_at_1": 0.60}],
                "tempered": [{"setting": "hidden", "set": s, "temperature": t, "log_loss": loss}
                             for s in ("authored", "twins") for t, loss in ((1.0, 0.60), (2.5, at_proposed))]}

    def test_the_proposed_temperature_holds_within_the_margin_of_the_best_fit(self):
        self.assertEqual(dr.judge_temperature(self.grid(0.41), 2.5)[0], "held")
        self.assertEqual(dr.judge_temperature(self.grid(0.43), 2.5)[0], "missed")


if __name__ == "__main__":
    unittest.main()
