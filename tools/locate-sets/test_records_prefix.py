"""The regression size of a records set (`python tools/locate-sets/test_records_prefix.py`)."""

import re
import unittest
from pathlib import Path

import found_rules as R
import records_prefix as P

FLOORS = Path(__file__).parents[2] / "crates/server/tests/support/locate_floors.rs"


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


def rust(name):
    """The constant `name` of the GPU test's floors."""
    value = re.search(rf"^pub const {name}: (?:f64|usize) = ([\d./ ]+);", FLOORS.read_text(encoding="utf-8"), re.M).group(1)
    over = [float(n) for n in value.split("/")]
    return over[0] / over[1] if len(over) == 2 else over[0]


class RecordsPrefix(unittest.TestCase):
    def test_the_rates_and_the_least_questions_are_the_studys_and_the_gpu_tests(self):
        right, short, kept = rust("RIGHT_RECORDS"), rust("SHORT_RECORDS"), rust("KEPT")
        self.assertEqual(P.BARS, {
            "nvfp4": {"right": right, "short": short, "kept": kept, "absent": rust("FLAGGED_RECORDS")},
            "trellis-found": {"right": right, "short by the pick": short, "kept long and short": kept,
                              "absent": rust("FLAGGED_TRELLIS_RECORDS")},
            "trellis-picks": {"right": right, "short": short},
        })
        self.assertEqual((P.LEAST, P.LEAST), (rust("LEAST"), R.LEAST))
        self.assertEqual((right, short, kept, rust("FLAGGED_RECORDS")),
                         (R.RIGHT_RATES["records"], R.SHORT_RATES["records"], R.KEPT_RATE, R.FLAG_RATES["records"]["absent"]))

    def test_the_floors_are_the_gpu_tests(self):
        rows = rounds(1, named_absent=3) + shorts(100, wrong={0}, unnamed={1, 2})
        self.assertEqual(P.held(rows, "nvfp4", 1, 100), {"right": (48, 48, 4), "short": (97, 100, 1), "kept": (48, 48, 2), "absent": (21, 24, -1)})
        self.assertEqual(P.held(rows, "trellis-found", 1, 100),
                         {"right": (48, 48, 4), "short by the pick": (99, 100, 3), "kept long and short": (145, 147, 5), "absent": (21, 24, 3)})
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
