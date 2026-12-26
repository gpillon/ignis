"""The served `locate` GPU test's fixture names its maker, and the maker keeps a removed twin as the lines it changes
(`python tools/locate-sets/test_qwen4_fresh_set.py`; no tokenizer, no study directory)."""

import collections
import gzip
import json
import os
import unittest

import qwen4_fresh_set

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(HERE, "..", "..", "crates", "server", "tests", "fixtures", "locate")
# Each `--kinds`' committed fixture.
COMMITTED = {"all": "qwen4-fresh.json.gz", "records": "qwen4-records-fresh.json.gz",
             "trellis-records": "qwen4-trellis-records-fresh.json.gz", "logs": "qwen4-logs-fresh.json.gz",
             "trellis-records-found": "qwen4-trellis-records-found.json.gz",
             "nvfp4-records-margin": "qwen4-nvfp4-records-margin.json.gz",
             "repeated-logs": os.path.join(HERE, "..", "decide-repeats", "logs.json.gz")}


def committed(kinds):
    with gzip.open(os.path.join(FIXTURES, COMMITTED[kinds])) as f:
        return json.load(f)


def counted(questions):
    """The questions by set and variant."""
    return dict(collections.Counter((q["set"], q["variant"]) for q in questions))


class Qwen4FreshSetTest(unittest.TestCase):
    def test_each_committed_fixture_names_this_maker_and_its_seeds(self):
        self.assertEqual(set(COMMITTED), set(qwen4_fresh_set.SETS))
        for kinds, fresh in qwen4_fresh_set.SETS.items():
            with self.subTest(kinds):
                doc = committed(kinds)
                self.assertEqual((doc["made_by"], doc["seeds"]), (fresh.made_by, fresh.seeds))
                families = set(fresh.short) | ({"logs"} if fresh.hosts else set())
                self.assertEqual({q["family"] for q in doc["questions"]}, families)

    def test_no_two_sets_share_a_seed(self):
        seeds = [seed for fresh in qwen4_fresh_set.SETS.values() for seed in fresh.seeds.values()]
        seeds += qwen4_fresh_set.FIRST_RUN_SEEDS
        self.assertEqual(len(seeds), len(set(seeds)))

    def test_the_served_routes_set_holds_its_questions(self):
        self.assertEqual(len(committed("all")["questions"]), 307)

    def test_the_records_fixture_holds_its_studys_sizes(self):
        """GitHub #1022's fresh questions: 160 short states, arrays of 96 present and 24 absent."""
        self.assertEqual(counted(committed("records")["questions"]),
                         {("short", "present"): 133, ("short", "absent"): 27,
                          ("records", "present"): 96, ("records", "absent"): 24})

    def test_the_trellis_records_fixture_holds_github_1022s_sizes_and_no_state_of_it(self):
        """GitHub #1028's fresh questions."""
        doc = committed("trellis-records")
        self.assertEqual(counted(doc["questions"]), {("short", "present"): 133, ("short", "absent"): 27,
                                                     ("records", "present"): 96, ("records", "absent"): 24})
        read = {json.dumps(state) for state in committed("records")["states"]}
        self.assertTrue(read.isdisjoint(json.dumps(state) for state in doc["states"]), "no state another set holds")

    def test_the_sets_of_rounds_hold_96_absent_questions_a_quarter_a_round_and_no_state_of_another(self):
        """GitHub #1028's second set and GitHub #1033's."""
        read = {json.dumps(state) for kinds in ("all", "records", "trellis-records") for state in committed(kinds)["states"]}
        for kinds in ("trellis-records-found", "nvfp4-records-margin"):
            with self.subTest(kinds):
                doc = committed(kinds)
                self.assertEqual(counted(doc["questions"]), {("short", "present"): 500, ("short", "absent"): 100,
                                                             ("records", "present"): 192, ("records", "absent"): 96})
                self.assertEqual(len({q["id"] for q in doc["questions"]}), len(doc["questions"]), "no id twice")
                rounds = collections.Counter((q["id"].split("-")[0], q["variant"]) for q in doc["questions"] if q["set"] == "records")
                self.assertEqual(rounds, {(f"r{n:02d}", variant): size for n in range(4)
                                          for variant, size in (("present", 48), ("absent", 24))})
                states = {json.dumps(state) for state in doc["states"]}
                self.assertTrue(read.isdisjoint(states), "no state another set holds")
                read |= states

    def test_a_set_with_no_rounds_keeps_its_one_seed_and_its_ids(self):
        sets = qwen4_fresh_set.SETS
        self.assertEqual(qwen4_fresh_set.array_rounds(sets["records"], {"records": 7}), [("", 7)])
        self.assertEqual(qwen4_fresh_set.array_rounds(sets["logs"], {}), [])
        self.assertEqual(qwen4_fresh_set.array_rounds(sets["nvfp4-records-margin"], {"records": 7})[:2], [("r00-", "7/0"), ("r01-", "7/1")])

    def test_the_logs_fixture_holds_its_studys_size(self):
        """GitHub #1029's fresh questions: as many as GitHub #1019's long set over the logs read whole."""
        long = [q for q in committed("logs")["questions"] if q["set"] == "logs"]
        self.assertEqual(counted(q for q in long if q["segments"] <= 10500),
                         {("logs", "present"): 156, ("logs", "removed"): 156, ("logs", "authored"): 52})
        self.assertEqual(counted(long), {("logs", "present"): 180, ("logs", "removed"): 180, ("logs", "authored"): 60})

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
