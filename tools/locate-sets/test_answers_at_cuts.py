"""The figures of a served `locate`'s kept answers at any cut (`python tools/locate-sets/test_answers_at_cuts.py`)."""

import unittest

import answers_at_cuts as A


def answer(id, variant, found, pick=1, targets=(1,), set="logs"):
    return {"id": id, "set": set, "variant": variant, "found": found, "pick": pick, "targets": list(targets)}


ROWS = [
    answer("l03000-00-a", "present", 0.9),
    answer("l03000-00-b", "present", 0.4),
    answer("l03000-00-a~removed", "removed", 0.5, targets=()),
    answer("l03000-00-c~authored", "authored", 0.1, targets=()),
    answer("l10500-00-a", "present", 0.99, pick=2),
    answer("l10500-00-a~removed", "removed", 0.2, targets=()),
    answer("logs-000", "present", 0.6, set="short"),
]


class AnswersAtCuts(unittest.TestCase):
    def test_a_cut_names_what_reaches_it_and_flags_the_rest(self):
        self.assertEqual(A.figures(ROWS, 0.45), {"right": (1, 3), "short": (1, 1), "kept": (1, 2),
                                                 "removed": (1, 2), "authored": (1, 1)})

    def test_a_cut_of_zero_names_every_pick(self):
        self.assertEqual(A.figures(ROWS, 0.0), {"right": (2, 3), "short": (1, 1), "kept": (2, 2),
                                                "removed": (0, 2), "authored": (0, 1)})

    def test_an_answer_with_no_found_is_always_named(self):
        self.assertEqual(A.figures([answer("r-0", "present", None, set="records")], 0.5)["right"], (1, 1))

    def test_the_first_logs_are_whole_logs_in_the_files_order_with_every_short_one(self):
        self.assertEqual([r["id"] for r in A.of_first_logs(ROWS, 1)],
                         ["l03000-00-a", "l03000-00-b", "l03000-00-a~removed", "l03000-00-c~authored", "logs-000"])
        self.assertEqual(A.of_first_logs(ROWS, 2), ROWS)


if __name__ == "__main__":
    unittest.main()
