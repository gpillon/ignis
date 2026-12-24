"""The regression size of a records set (`python tools/locate-sets/test_records_prefix.py`)."""

import unittest

import records_prefix as P


def row(id, variant, right=True, named=True, set="records"):
    return {"id": id, "set": set, "variant": variant, "pick": 1 if right else 2, "targets": [1] if variant == "present" else [],
            "named": named}


def rounds(n, present=48, absent=24, named_absent=0):
    """`n` rounds, every present question right and named, `named_absent` absent ones of each named."""
    return [r for k in range(n)
            for r in [row(f"r{k:02d}-a-{i}", "present") for i in range(present)]
            + [row(f"r{k:02d}-b-{i}", "absent", named=i < named_absent) for i in range(absent)]]


def shorts(n, wrong=(), unnamed=()):
    return [row(f"records-{i:03}", "present", i not in wrong, i not in unnamed, "short") for i in range(n)]


class RecordsPrefix(unittest.TestCase):
    def test_the_floors_are_the_gpu_tests(self):
        rows = rounds(1, named_absent=3) + shorts(100, wrong={0}, unnamed={1, 2})
        self.assertEqual(P.held(rows, "nvfp4", 1, 100), {"right": (48, 48, 4), "short": (97, 100, 1), "kept": (48, 48, 2), "absent": (21, 24, -1)})
        self.assertEqual(P.held(rows, "trellis-found", 1, 100),
                         {"right": (48, 48, 4), "kept long and short": (145, 147, 5), "absent": (21, 24, 3)})
        self.assertEqual(P.held(rows, "trellis-picks", 1, 100), {"right": (48, 48, 4), "short": (99, 100, 3)}, "every pick named")

    def test_the_first_part_is_whole_rounds_then_short_states_in_the_files_order(self):
        rows = rounds(3) + shorts(90)
        # 48 right picks kept hold 95% by 2, 96 by 4; the short floor allows 3 misses from 69 states on.
        self.assertEqual(P.choose(rows, "nvfp4"), (2, 69, True))
        self.assertEqual(P.held(rows, "nvfp4", 1, 68)["short"], (68, 68, 2))

    def test_with_no_first_part_at_the_margin_the_widest_is_kept(self):
        rows = rounds(2, named_absent=2) + shorts(100)
        rounds_, shorts_, reached = P.choose(rows, "nvfp4")
        self.assertFalse(reached)
        self.assertEqual(P.narrowest(P.held(rows, "nvfp4", rounds_, shorts_)), 0)
        self.assertEqual(rounds_, 1)

    def test_a_floor_under_ten_questions_is_not_judged_and_so_not_chosen(self):
        self.assertEqual(P.narrowest({"right": (9, 9, 0)}), float("-inf"))


if __name__ == "__main__":
    unittest.main()
