"""The served `locate` GPU test's fixture names its maker, and the maker keeps a removed twin as the lines it changes
(`python tools/locate-sets/test_qwen4_fresh_set.py`; no tokenizer, no study directory)."""

import gzip
import json
import os
import unittest

import qwen4_fresh_set

FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "crates", "server", "tests", "fixtures",
                       "locate", "qwen4-fresh.json.gz")


class Qwen4FreshSetTest(unittest.TestCase):
    def test_the_committed_fixture_names_this_maker_and_its_seeds(self):
        with gzip.open(FIXTURE) as f:
            doc = json.load(f)
        self.assertEqual(doc["made_by"], qwen4_fresh_set.MADE_BY)
        self.assertEqual(tuple(doc["seeds"].values()), qwen4_fresh_set.SEEDS)
        self.assertEqual(len(doc["questions"]), 307)

    def test_a_removed_twin_is_kept_as_the_lines_it_changes(self):
        fixture = qwen4_fresh_set.Fixture()
        fixture.add({"id": "a", "family": "logs", "absent": False, "state": "x\ny\nz", "instruction": "i",
                     "targets": [1], "window": 0}, "logs", "present")
        fixture.add({"id": "b", "family": "logs", "absent": True, "state": "x\nq\nz", "instruction": "i",
                     "targets": [], "window": 0}, "logs", "removed")
        fixture.add({"id": "c", "family": "logs", "absent": False, "state": "x\ny\nz", "instruction": "j",
                     "targets": [1], "window": 0}, "logs", "present")
        self.assertEqual(fixture.states, ["x\ny\nz", {"twin": 0, "lines": {"1": "q"}}])
        self.assertEqual([q["state"] for q in fixture.questions], [0, 1, 0])


if __name__ == "__main__":
    unittest.main()
