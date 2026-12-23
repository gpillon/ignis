"""The decisions scenario's `locate` set promises what it says, and the committed file is its output (`python tools/locate-sets/test_acceptance_set.py`)."""

import os
import unittest

import acceptance_set

COMMITTED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "crates", "server", "tests", "fixtures",
                         "locate", "acceptance.json")


class AcceptanceSetTest(unittest.TestCase):
    def setUp(self):
        self.cases = acceptance_set.cases()

    def test_each_length_is_asked_present_and_absent(self):
        keys = {(c["family"], c["segments"], c["absent"]) for c in self.cases}
        for family, lengths in (("logs", acceptance_set.LOG_LENGTHS), ("records", acceptance_set.RECORD_LENGTHS)):
            for length in lengths:
                self.assertIn((family, length, False), keys)
                self.assertIn((family, length, True), keys)
        self.assertEqual({c["family"] for c in self.cases}, {"logs", "records", "prose"})

    def test_a_present_target_is_a_segment_of_its_state_and_an_absent_one_has_none(self):
        for c in self.cases:
            n = len(c["state"]) if isinstance(c["state"], list) else len(c["state"].split("\n"))
            self.assertEqual(n, c["segments"], c["id"])
            self.assertEqual(c["targets"] == [], c["absent"], c["id"])
            self.assertTrue(all(0 <= t < n for t in c["targets"]), c["id"])

    def test_the_committed_file_is_what_the_generator_writes(self):
        with open(COMMITTED, encoding="utf-8", newline="") as f:
            committed = f.read()
        self.assertEqual(committed, acceptance_set.text(), "write it again: acceptance_set.py --out " + COMMITTED)

    def test_the_same_seed_writes_the_same_cases(self):
        self.assertEqual(self.cases, acceptance_set.cases())
        self.assertNotEqual(self.cases[0]["state"], acceptance_set.cases(seed=1)[0]["state"])


if __name__ == "__main__":
    unittest.main()
