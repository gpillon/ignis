"""The served `locate` GPU test's fixture names its maker, and the maker keeps a removed twin as the lines it changes
(`python tools/locate-sets/test_qwen4_fresh_set.py`; no tokenizer, no study directory)."""

import gzip
import json
import os
import unittest

import qwen4_fresh_set

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "crates", "server", "tests", "fixtures",
                        "locate")
FIXTURE = os.path.join(FIXTURES, "qwen4-fresh.json.gz")
RECORDS_FIXTURE = os.path.join(FIXTURES, "qwen4-records-fresh.json.gz")
TRELLIS_RECORDS_FIXTURE = os.path.join(FIXTURES, "qwen4-trellis-records-fresh.json.gz")

LOGS_FIXTURE = os.path.join(FIXTURES, "qwen4-logs-fresh.json.gz")


class Qwen4FreshSetTest(unittest.TestCase):
    def test_the_committed_fixture_names_this_maker_and_its_seeds(self):
        with gzip.open(FIXTURE) as f:
            doc = json.load(f)
        self.assertEqual(doc["made_by"], qwen4_fresh_set.MADE_BY)
        self.assertEqual(tuple(doc["seeds"].values()), qwen4_fresh_set.SEEDS)
        self.assertEqual(len(doc["questions"]), 307)

    def test_the_records_fixture_names_this_maker_its_seeds_and_holds_records_alone(self):
        """GitHub #1022's fresh questions: short records and records arrays, at its sizes."""
        with gzip.open(RECORDS_FIXTURE) as f:
            doc = json.load(f)
        self.assertEqual(doc["made_by"], qwen4_fresh_set.RECORDS_MADE_BY)
        self.assertEqual(tuple(doc["seeds"].values()), qwen4_fresh_set.RECORDS_SEEDS)
        counts = {}
        for q in doc["questions"]:
            self.assertEqual(q["family"], "records")
            counts[(q["set"], q["variant"])] = counts.get((q["set"], q["variant"]), 0) + 1
        self.assertEqual(counts, {("short", "present"): 133, ("short", "absent"): 27,
                                  ("records", "present"): 96, ("records", "absent"): 24})
        self.assertEqual(sum(counts[("short", v)] for v in ("present", "absent")), qwen4_fresh_set.RECORDS_SHORT_STATES)
        self.assertTrue(set(qwen4_fresh_set.RECORDS_SEEDS).isdisjoint(qwen4_fresh_set.SEEDS + (20261240, 20261241, 20261242)),
                        "no seed another set of the GPU test used")

    def test_the_trellis_records_fixture_names_this_maker_its_seeds_and_holds_records_alone(self):
        """GitHub #1028's fresh questions: GitHub #1022's kinds and sizes, no question of that set."""
        with gzip.open(TRELLIS_RECORDS_FIXTURE) as f:
            doc = json.load(f)
        self.assertEqual(doc["made_by"], qwen4_fresh_set.TRELLIS_RECORDS_MADE_BY)
        self.assertEqual(tuple(doc["seeds"].values()), qwen4_fresh_set.TRELLIS_RECORDS_SEEDS)
        counts = {}
        for q in doc["questions"]:
            self.assertEqual(q["family"], "records")
            counts[(q["set"], q["variant"])] = counts.get((q["set"], q["variant"]), 0) + 1
        self.assertEqual((counts[("records", "present")], counts[("records", "absent")]), (96, 24))
        self.assertEqual(counts[("short", "present")] + counts[("short", "absent")], qwen4_fresh_set.RECORDS_SHORT_STATES)
        used = qwen4_fresh_set.SEEDS + qwen4_fresh_set.RECORDS_SEEDS + (20261240, 20261241, 20261242)
        self.assertTrue(set(qwen4_fresh_set.TRELLIS_RECORDS_SEEDS).isdisjoint(used), "no seed another set of the GPU test used")
        with gzip.open(RECORDS_FIXTURE) as f:
            read = {json.dumps(state) for state in json.load(f)["states"]}
        self.assertTrue(read.isdisjoint(json.dumps(state) for state in doc["states"]), "no state another set holds")

    def test_the_logs_fixture_names_this_maker_its_seeds_and_holds_logs_at_its_studys_size(self):
        """GitHub #1029's fresh questions: as many as GitHub #1019's long set over the logs read whole."""
        with gzip.open(LOGS_FIXTURE) as f:
            doc = json.load(f)
        self.assertEqual(doc["made_by"], qwen4_fresh_set.LOGS_MADE_BY)
        self.assertEqual(tuple(doc["seeds"].values()), qwen4_fresh_set.LOGS_SEEDS)
        whole, folded = {}, {}
        for q in doc["questions"]:
            self.assertEqual(q["family"], "logs")
            if q["set"] == "logs":
                folded[q["variant"]] = folded.get(q["variant"], 0) + 1
                if q["segments"] <= 10500:
                    whole[q["variant"]] = whole.get(q["variant"], 0) + 1
        self.assertEqual(whole, {"present": 156, "removed": 156, "authored": 52})
        self.assertEqual(folded, {"present": 180, "removed": 180, "authored": 60})
        used = qwen4_fresh_set.SEEDS + qwen4_fresh_set.RECORDS_SEEDS + qwen4_fresh_set.TRELLIS_RECORDS_SEEDS
        self.assertTrue(set(qwen4_fresh_set.LOGS_SEEDS).isdisjoint(used + (20261240, 20261241, 20261242)),
                        "no seed another set of the GPU test used")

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
