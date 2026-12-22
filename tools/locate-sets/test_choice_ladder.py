"""`choice_ladder.py`: the windows it cuts and the limit its judge reads.

    python tools/locate-sets/test_choice_ladder.py
"""

import unittest

import choice_ladder as ladder


def log_question(i, target):
    return {"id": f"q{i}", "family": "logs", "absent": False, "targets": [target], "instruction": "which"}


class Cut(unittest.TestCase):
    def test_a_window_holds_n_candidates_and_its_target_where_it_was(self):
        lines = [f"line {i}" for i in range(100)]
        for n in (4, 16, 64):
            state, targets = ladder.cut("F", log_question(1, 70), "\n".join(lines), n)
            window = state.split("\n")
            self.assertEqual(len(window), n)
            self.assertEqual(len(targets), 1)
            self.assertEqual(window[targets[0]], "line 70")

    def test_a_state_shorter_than_the_rung_is_not_asked(self):
        self.assertIsNone(ladder.cut("F", log_question(1, 3), "a\nb\nc\nd\ne", 8))

    def test_blank_lines_and_titles_are_no_candidates_and_a_paragraph_keeps_its_title(self):
        lines = ["# One", "a1.", "a2.", "", "# Two", "b1.", "b2.", "b3.", "", "# Three", "c1."]
        q = {"id": "p", "family": "prose", "absent": False, "targets": [6], "instruction": "which"}
        self.assertEqual(ladder.candidates_of(lines, prose=True), [1, 2, 5, 6, 7, 10])
        # Three candidates around b2: a window starting at b1 opens on its title.
        for seed in range(40):
            state, targets = ladder.cut("F", q, "\n".join(lines), 3, seed=seed)
            window = state.split("\n")
            self.assertEqual(window[targets[0]], "b2.")
            self.assertEqual(sum(1 for line in window if line.strip() and not line.startswith("# ")), 3)
            if window[1] == "b1.":
                self.assertEqual(window[0], "# Two", "the paragraph's title, not the blank line before it")

    def test_an_array_window_is_its_elements(self):
        records = [{"id": i} for i in range(30)]
        q = {"id": "r", "family": "records", "absent": False, "targets": [20], "instruction": "which"}
        state, targets = ladder.cut("F", q, records, 8)
        self.assertEqual(len(state), 8)
        self.assertEqual(state[targets[0]], {"id": 20})

    def test_a_removed_lines_window_is_its_present_twins_less_the_line(self):
        lines = [f"line {i}" for i in range(200)]
        present = {"id": "r3-w-120", "absent": False, "targets": [120], "instruction": "which"}
        removed = {"id": "r3-w-120~removed", "absent": True, "targets": [], "remove": 120, "variant": "removed",
                   "instruction": "which"}
        twin, _ = ladder.cut("R3", present, "\n".join(lines), 32)
        state, targets = ladder.cut("R3", removed, "\n".join(lines[:120] + lines[121:]), 32)
        self.assertEqual(targets, [])
        kept = [line for line in twin.split("\n") if line != "line 120"]
        self.assertEqual(state.split("\n")[:len(kept)], kept)


def reply(key, segment, found):
    return {"key": key, "status": 200, "ms": 10.0, "input_tokens": 100,
            "answer": {"type": "locate", "kind": "log", "segment": segment if found >= 0.5 else None, "found": found,
                       "ranking": [{"segment": segment, "share": 0.9}]}}


class Judge(unittest.TestCase):
    def rung(self, right, of, absent_flagged=0, absent_of=0):
        questions, replies = [], []
        for i in range(of):
            key = f"R3/q{i}"
            questions.append({"key": key, "set": "R3", "family": "logs", "variant": "present", "targets": [2]})
            replies.append(reply(key, 2 if i < right else 5, 0.9))
        for i in range(absent_of):
            key = f"R3/a{i}"
            questions.append({"key": key, "set": "R3", "family": "logs", "variant": "authored", "targets": []})
            replies.append(reply(key, 1, 0.2 if i < absent_flagged else 0.8))
        return ladder.judge_rung(questions, replies)

    def test_a_rule_holds_at_its_floor_and_fails_under_it(self):
        self.assertTrue(self.rung(right=17, of=20)["pass"], "17/20 is 0.85")
        self.assertFalse(self.rung(right=16, of=20)["pass"])

    def test_a_rule_on_fewer_than_ten_questions_is_not_judged(self):
        judged = self.rung(right=20, of=20, absent_flagged=0, absent_of=9)
        authored = next(r for r in judged["rules"] if r["rule"] == "6 logs: R3 authored flagged")
        self.assertFalse(authored["judged"])
        self.assertTrue(judged["pass"])
        judged = self.rung(right=20, of=20, absent_flagged=6, absent_of=10)
        self.assertFalse(judged["pass"], "6/10 flagged is under 0.65")

    def test_a_present_answer_not_found_is_a_miss_and_its_pick_is_not_kept(self):
        questions = [{"key": f"R3/q{i}", "set": "R3", "family": "logs", "variant": "present", "targets": [2]}
                     for i in range(10)]
        replies = [reply(q["key"], 2, 0.3 if i == 0 else 0.9) for i, q in enumerate(questions)]
        judged = ladder.judge_rung(questions, replies)
        right = next(r for r in judged["rules"] if r["rule"] == "1 logs: R3 right")
        kept = next(r for r in judged["rules"] if r["rule"] == "6 logs: R3 kept")
        self.assertEqual((right["hits"], right["of"]), (9, 10))
        self.assertEqual((kept["hits"], kept["of"]), (9, 10))

    def test_an_error_is_a_miss(self):
        questions = [{"key": "R3/q0", "set": "R3", "family": "logs", "variant": "present", "targets": [2]}]
        replies = [{"key": "R3/q0", "status": 422, "code": "context_exceeded"}]
        self.assertEqual(ladder.judge_rung(questions, replies)["sets"]["R3 present"]["unanswered"], 1)

    def test_the_limit_is_the_largest_rung_every_rung_up_to_holds(self):
        passes = lambda *ok: {n: {"pass": p} for n, p in zip([4, 8, 16, 32, 64], ok)}
        self.assertEqual(ladder.limit(passes(True, True, True, False, True)), 16)
        self.assertEqual(ladder.limit(passes(True, True, True, True, True)), 64)
        self.assertIsNone(ladder.limit(passes(False, True, True)))


if __name__ == "__main__":
    unittest.main()
