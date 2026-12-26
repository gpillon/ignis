"""The measurement's requests, its judge on rows whose verdict is known, and a whole run against stand-ins for the server
and the bench (`python tools/decide-repeats/test_decide_repeats.py`; no model, no card)."""

import contextlib
import copy
import io
import json
import os
import shutil
import socket
import tempfile
import unittest
from unittest import mock

import decide_repeats as dr


def row(kind, medium, name, ms, answer, **more):
    return {"kind": kind, "medium": medium, "id": name, "ms": ms, "answer": answer, "tokens": 100, **more}


def one_pass(scale=1.0, share=0.75, wrong=0, picture=1.0):
    """Ten text twins with the answer, `wrong` of them answered wrong, five over a picture, one array and a folded log."""
    rows = [row("twin noul", "text", f"t{i}", 50 * scale, {"noul": share}, settled=True, right=i >= wrong) for i in range(10)]
    rows += [row("twin noul", "picture", f"p{i}", 50 * scale * picture, {"noul": share}, settled=False, right=True) for i in range(5)]
    rows.append(row("array choice", "text", "3/0/q", 100 * scale, {"type": "choice", "choice": "red"}))
    return rows + [row("folded log", "text", "0/a", 900 * scale, {"type": "locate", "segment": 4}, right=True)]


def legs(today=None, new=None, pairs=dr.PAIRS):
    return {"today": {p: copy.deepcopy(today or [one_pass(), one_pass()]) for p in range(pairs)},
            "new": {p: copy.deepcopy(new or [one_pass(), one_pass()]) for p in range(pairs)}}


def judge(legs, about=("c",), file="27b"):
    return dr.judge_file(legs, set(about), file)


class Requests(unittest.TestCase):
    def test_the_arrays_ask_eighteen_choices_whose_named_record_is_there(self):
        asks = dr.arrays()
        self.assertEqual(len(asks), 18)
        for _, _, name, body in asks:
            question = body["questions"]["q"]
            self.assertEqual(len(body["state"]), int(name.split("/")[0]))
            self.assertTrue(any(f"is {r['name']} in" in question["instructions"] for r in body["state"]))
            self.assertEqual(set(question["criteria"]), {"red", "blue", "green"})

    def test_every_kind_is_asked_short_questions_over_a_picture_of_4000_tokens(self):
        asks = dr.large_pictures(0)
        kinds = [next(iter(body["questions"].values()))["type"] for _, _, _, body, _ in asks]
        self.assertEqual({k: kinds.count(k) for k in kinds}, {"noul": 4, "choice": 2, "number": 3, "scalar": 2, "point": 2})
        self.assertEqual(len(asks[-1][3]["questions"]), 4)
        url = asks[0][3]["state"][0]["image_url"]["url"]
        self.assertTrue(url.startswith("data:image/png;base64,"))
        self.assertTrue(all(body["state"][0]["image_url"]["url"] == url for _, _, _, body, _ in asks))
        self.assertNotEqual(dr.picture(1), url)
        self.assertTrue(all(len(q["instructions"]) < 60 for _, _, _, body, _ in asks for q in body["questions"].values()))

    def test_what_the_picture_shows_is_what_its_answers_are_scored_by(self):
        for seed in range(dr.PAIRS):
            drawn, shown = dr.squares(seed), dr.seen(seed)
            self.assertEqual(len({at[:2] for at in drawn}), len(drawn))
            self.assertEqual(shown["How many are blue?"] + sum(at[2] == "red" for at in drawn), shown["How many squares are there?"])
            self.assertGreater(2 * shown["How many are blue?"], len(drawn))
            scored = [q for *_, right in dr.large_pictures(seed) for q in right]
            self.assertEqual(len(scored), 10)
        for answer, value, is_right in (({"type": "noul", "noul": 0.9}, True, True), ({"type": "noul", "noul": 0.1}, True, False),
                                        ({"type": "number", "number": 9}, 9, True), ({"type": "number", "number": None}, 9, False),
                                        ({"type": "choice", "choice": "blue"}, "red", False), ({"type": "error"}, True, False)):
            self.assertEqual(dr.right(answer, dr.Is(value)), is_right, answer)

    def test_each_pair_asks_logs_and_records_of_its_own_and_the_extension_the_same_again(self):
        for file in dr.FILES:
            of = lambda pair, kind: [name for k, _, name, *_ in dr.asks(file, pair) if k == kind]
            self.assertEqual([len(of(p, "folded log")) for p in range(4)], [1] * 4)
            self.assertEqual(len({of(p, "folded log")[0] for p in range(4)}), 4)
            self.assertEqual(len({n for p in range(4) for n in of(p, "located record")}), 4 * dr.STATES)
            self.assertEqual([len(of(p, "log read whole")) for p in range(4)], [0 if file == "27b" else 1] * 4)
            self.assertEqual(dr.expected(file, 1), dr.expected(file, 1 + dr.PAIRS))

    def test_the_folded_logs_ask_every_question_of_a_log_of_3000_lines(self):
        for _, _, _, body, targets in dr.located(dr.LOGS, "folded log", "log", "template_fold"):
            self.assertEqual(set(targets), set(body["questions"]))
            self.assertEqual((body["state"].count("\n") + 1, len(targets)), (3000, 8))
            self.assertEqual({q["compression"] for q in body["questions"].values()}, {"template_fold"})

    def test_the_logs_are_of_a_seed_no_other_set_has(self):
        import gzip
        import sys
        sys.path.insert(0, os.path.join(dr.HERE, "..", "locate-sets"))
        import qwen4_fresh_set
        with gzip.open(dr.LOGS) as f:
            seeds = json.load(f)["seeds"]
        self.assertEqual(seeds, qwen4_fresh_set.SETS["repeated-logs"].seeds)
        others = [s for name, made in qwen4_fresh_set.SETS.items() if name != "repeated-logs" for s in made.seeds.values()]
        self.assertNotIn(seeds["logs"], others)

    def test_a_locate_is_right_where_it_names_a_target_or_names_nothing_without_one_and_an_error_never_is(self):
        self.assertTrue(dr.right({"segment": 4}, [3, 4]))
        self.assertFalse(dr.right({"segment": 5}, [3, 4]))
        self.assertFalse(dr.right({}, [3, 4]))
        self.assertTrue(dr.right({}, None))
        self.assertFalse(dr.right({"segment": 5}, None))
        self.assertFalse(dr.right({"type": "error", "code": "locate_prefix_lost"}, None))
        self.assertFalse(dr.right({"error": "a refusal"}, None))


class Judge(unittest.TestCase):
    def test_the_same_answers_as_fast_hold_every_bar(self):
        verdicts, _ = judge(legs())
        self.assertEqual(set(verdicts.values()), {"held"}, verdicts)
        self.assertEqual({name for name in verdicts if name.startswith("time")},
                         {"time, twin noul, text", "time, twin noul, picture", "time, array choice, text", "time, folded log, text"})

    def test_one_answer_in_other_bits_between_two_passes_misses(self):
        verdicts, _ = judge(legs(new=[one_pass(), one_pass(share=0.7500001)]))
        self.assertEqual(verdicts["no answer of the new build moves between passes"], "missed")

    def test_the_27bs_long_prompts_and_its_pictures_of_any_size_are_not_promised(self):
        name = "no answer of the new build moves between passes"
        for kind, medium, tokens, on_the_27b in (("folded log", "text", 481, "held"), ("folded log", "text", 480, "missed"),
                                                 ("noul", "large picture", 4100, "held"), ("number", "large picture", 4100, "held"), ("twin point", "picture", 316, "held")):
            asked = [row(kind, medium, "0/q", 50, {"noul": share}, right=True) | {"tokens": tokens} for share in (0.5, 0.6)]
            some = legs(today=[one_pass()[:-1] + asked[:1]] * 2, new=[one_pass()[:-1] + asked[:1], one_pass()[:-1] + asked[1:]])
            verdicts, notes = judge(some)
            self.assertEqual(verdicts[name], on_the_27b, (kind, tokens))
            self.assertTrue(any(note.startswith("moved") and kind in note for note in notes))
            self.assertEqual(judge(some, file="nvfp4")[0][name], "missed")

    def test_the_27bs_first_answers_over_a_picture_are_to_be_todays(self):
        name = "the first answers over a picture are today's"
        self.assertEqual(judge(legs())[0][name], "held")
        other = one_pass()
        other[12] |= {"answer": {"noul": 0.7500001}}
        verdicts, notes = judge(legs(new=[other, one_pass()]))
        self.assertEqual(verdicts[name], "missed")
        self.assertIn("first answers over a picture in other bits than today's: 4 of 20", notes)
        self.assertIn("not today's, pair 3: ('twin noul', 'picture', 'p2')", notes)
        # A repeat of one may move, a text's answer may be another than today's, and no other file is held to today's.
        self.assertEqual(judge(legs(new=[one_pass(), other]))[0][name], "held")
        text = one_pass()
        text[0] |= {"answer": {"noul": 0.5}}
        self.assertEqual(judge(legs(new=[text, text]))[0][name], "held")
        self.assertNotIn(name, judge(legs(new=[other, other]), file="nvfp4")[0])

    def test_todays_build_may_move_its_answers(self):
        verdicts, notes = judge(legs(today=[one_pass(), one_pass(share=0.5)]))
        self.assertEqual(verdicts["no answer of the new build moves between passes"], "held")
        self.assertIn("answers moved between the passes of a start: today [15, 15, 15, 15], new [0, 0, 0, 0]", notes)

    def test_one_twin_fewer_right_than_todays_median_pass_misses(self):
        self.assertEqual(judge(legs(new=[one_pass(wrong=1)] * 2))[0]["text twins right on no fewer than today"], "missed")
        same = judge(legs(today=[one_pass(wrong=1)] * 2, new=[one_pass(wrong=1)] * 2))[0]
        self.assertEqual(same["text twins right on no fewer than today"], "held")

    def test_a_kind_slower_over_pictures_alone_misses_there_alone(self):
        verdicts, _ = judge(legs(new=[one_pass(picture=1.2)] * 2))
        self.assertEqual((verdicts["time, twin noul, picture"], verdicts["time, twin noul, text"]), ("missed", "held"))

    def test_a_question_slower_when_asked_again_alone_misses(self):
        self.assertEqual(judge(legs(new=[one_pass(), one_pass(scale=1.2)]))[0]["time, array choice, text"], "missed")

    def spread(self, scales):
        some = legs(pairs=len(scales))
        for pair, scale in enumerate(scales):
            some["new"][pair] = [one_pass(scale=scale)] * 2
        return judge(some)[0]["time, array choice, text"]

    def test_pairs_too_far_apart_to_tell_five_percent_are_open_and_twice_as_many_tell(self):
        # The spread recorded between two starts of one build, 5% over the twins.
        starts = [0.95, 1.05, 0.95, 1.05]
        self.assertEqual(self.spread(starts), "open")
        self.assertEqual(self.spread(starts * 2), "held")
        self.assertEqual(self.spread([s * 1.15 for s in starts * 2]), "missed")
        # A build faster by what the diagnosis read is held at once.
        self.assertEqual(self.spread([s * 0.8 for s in starts]), "held")

    def test_an_error_is_the_builds_that_gave_it(self):
        broken = one_pass()
        broken[-1] |= {"answer": {"type": "error", "code": "locate_prefix_lost"}, "right": False}
        broken[0] |= {"answer": {"outcome": "void", "message": "refused"}, "right": False}
        name = "the new build answers every question"
        with self.assertRaisesRegex(dr.Incomplete, "time, folded log, text: no question both builds answered in 4 of 4 pairs"):
            judge(legs(today=[broken, broken]))
        broken[-1] = one_pass()[-1]
        verdicts, notes = judge(legs(today=[broken, broken]))
        self.assertEqual(verdicts[name], "held")
        self.assertIn("not answered by today's build: ('twin noul', 'text', 't0')", notes)
        self.assertEqual(judge(legs(new=[broken, broken]))[0][name], "missed")

    def test_starts_at_two_power_limits_are_an_error(self):
        with self.assertRaisesRegex(dr.Incomplete, "context or power limit"):
            judge(legs(), about=("450 W", "575 W"))

    def test_the_benchs_twins_become_rows(self):
        def record(which, medium, outcome):
            return {"set": "twins", "id": f"age/{which}", "setting": "hidden", "kind": "number", "ms": 9.0, "expected": 34, "input_tokens": 80,
                    "twin": {"pair": "age", "part": "numeric", "medium": medium, "which": which}, "outcome": outcome}
        answered = {"outcome": "answered", "read": {"given": {"number": 34}, "confidence": 0.9, "undetermined": None}, "right": True}
        rows = dr.twin_rows({"records": [record("having", "text", answered), record("lacking", "text", {"outcome": "void", "message": "refused"}),
                                         record("having", "image", answered), {"set": "authored"}]})
        self.assertEqual([(r["kind"], r["medium"], r["settled"], r["right"]) for r in rows],
                         [("twin number", "text", True, True), ("twin number", "text", False, False), ("twin number", "picture", False, True)])
        self.assertEqual(dr.rights(rows), {("twin number", "text", "age/having")})


class Temperature(unittest.TestCase):
    def test_the_proposed_temperature_is_read_beside_the_best_fit(self):
        read = {"outcome": "answered", "right": True, "read": {"probabilities": {"a": 0.9, "b": 0.1}}}
        grid = {"records": [{"set": s, "expected": "a", "outcome": read} for s in ("authored", "twins")],
                "fits": [{"setting": "hidden", "temperature": 2.4, "log_loss": 0.40, "log_loss_at_1": 0.60}],
                "tempered": [{"setting": "hidden", "set": s, "temperature": 2.5, "log_loss": 0.43} for s in ("authored", "twins")]}
        self.assertEqual(dr.temperature(grid, 2.5), "temperature: 2.40 fits best (log loss 0.400, 0.600 at 1); at 2.5: 0.430")
        with self.assertRaises(dr.Incomplete):
            dr.temperature(grid, 0.75)


SERVER = '''
import http.server, json, sys
host, port = sys.argv[sys.argv.index("--server-bind") + 1].split(":")
class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_): pass
    def answer(self, body):
        body = json.dumps(body).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self): self.answer({"data": [{"id": "m", "max_model_len": 262144}]})
    def do_POST(self):
        asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.answer({"answers": {q: {"type": body["type"], "segment": 1} for q, body in asked["questions"].items()}, "usage": {"input_tokens": 100}})
http.server.ThreadingHTTPServer((host, int(port)), Handler).serve_forever()
'''

BENCH = '''
import json, sys
out, sets = (sys.argv[sys.argv.index(flag) + 1] for flag in ("--out", "--sets"))
twins = json.load(open(TWINS, encoding="utf8"))["pairs"]
answered = {"outcome": "answered", "right": True, "read": {"given": {"yes": True}, "probabilities": {"yes": 1.0}}}
records = [{"set": "twins", "id": p["id"] + "/" + which, "setting": "hidden", "kind": p["question"]["type"], "ms": 9.0, "expected": "yes",
            "input_tokens": 80, "twin": {"medium": p["medium"], "which": which}, "outcome": answered} for p in twins for which in ("lacking", "having")]
fits = [{"setting": "hidden", "temperature": 1.0, "log_loss": 0.4, "log_loss_at_1": 0.4}]
json.dump({"records": records, "fits": fits, "tempered": [{"setting": "hidden", "set": "twins", "temperature": 0.75, "log_loss": 0.4}]}, open(out, "w"))
'''


class Run(unittest.TestCase):
    """The run and its judge end to end on one file, a stand-in for each program."""

    @classmethod
    def setUpClass(cls):
        cls.work = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.work, ignore_errors=True)
        paths = {}
        for name, text in (("server", SERVER), ("bench", f"TWINS = {os.path.join(dr.FIXTURES, 'twins', 'twins.json')!r}\n" + BENCH)):
            paths[name] = os.path.join(cls.work, f"{name}.py")
            with open(paths[name], "w", encoding="utf8") as f:
                f.write(text)
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        cls.out = os.path.join(cls.work, "out")
        cls.run_flags = ["run", "--today", paths["server"], "--new", paths["server"], "--bench", paths["bench"], "--models", cls.work,
                         "--out", cls.out, "--files", "27b", "--bind", f"127.0.0.1:{port}"]
        with mock.patch.object(dr, "power_limit", lambda: "450.00 W"), contextlib.redirect_stdout(io.StringIO()):
            dr.main(cls.run_flags)

    def judge(self, out):
        with contextlib.redirect_stdout(io.StringIO()) as said:
            return dr.main(["judge", "--out", out, "--files", "27b"]), said.getvalue()

    def test_a_whole_run_is_judged_and_one_short_of_anything_is_an_error_by_name(self):
        end, said = self.judge(self.out)
        self.assertIn(end, (0, 1, 3), said)
        self.assertIn("## 27b, 4 pairs", said)
        self.assertIn("HELD    no answer of the new build moves between passes", said)
        for gone in ("today-3/leg.json", "new-1/twins-2.json", "new-0/grid.json", "today-0/asks-1.json"):
            with tempfile.TemporaryDirectory() as work:
                short = os.path.join(work, "out")
                shutil.copytree(self.out, short)
                os.remove(os.path.join(short, "27b", gone))
                end, said = self.judge(short)
                self.assertEqual(end, 2, said)
                self.assertIn(gone.replace("/", os.sep).split(os.sep)[-1] + " is missing", said)
                self.assertNotIn("HELD", said)

    def test_a_run_gone_on_with_another_build_is_an_error_by_name(self):
        with tempfile.TemporaryDirectory() as work:
            mixed = os.path.join(work, "out")
            shutil.copytree(self.out, mixed)
            at = os.path.join(mixed, "27b", "new-2", "leg.json")
            with open(at) as f:
                said = json.load(f)
            with open(at, "w") as f:
                json.dump(said | {"exe_sha256": "0" * 64}, f)
            end, said = self.judge(mixed)
            self.assertEqual(end, 2)
            self.assertIn("2 builds were asked as new's", said)
            self.assertIn("today's build: ", self.judge(self.out)[1])

    def test_a_pass_short_of_a_question_and_an_extension_begun_are_errors(self):
        with tempfile.TemporaryDirectory() as work:
            short = os.path.join(work, "out")
            shutil.copytree(self.out, short)
            at = os.path.join(short, "27b", "new-2", "asks-2.json")
            with open(at) as f:
                rows = json.load(f)
            with open(at, "w") as f:
                json.dump(rows[1:], f)
            end, said = self.judge(short)
            self.assertEqual(end, 2)
            self.assertIn("new-2, pass 2: not the registered questions", said)
            shutil.copyfile(os.path.join(self.out, "27b", "new-2", "asks-2.json"), at)
            os.makedirs(os.path.join(short, "27b", "today-4"))
            end, said = self.judge(short)
            self.assertEqual(end, 2)
            self.assertIn(os.path.join("today-4", "leg.json") + " is missing", said)

    def test_a_run_gone_on_with_asks_no_whole_pair_again_and_both_starts_of_a_broken_one(self):
        with tempfile.TemporaryDirectory() as work:
            short = os.path.join(work, "out")
            shutil.copytree(self.out, short)
            os.remove(os.path.join(short, "27b", "today-3", "leg.json"))
            flags = [short if flag == self.out else flag for flag in self.run_flags]
            with mock.patch.object(dr, "leg") as leg, contextlib.redirect_stdout(io.StringIO()):
                dr.main(flags)
            self.assertEqual([call.args[1:] for call in leg.call_args_list], [("27b", "new", 3), ("27b", "today", 3)])
            with mock.patch.object(dr, "leg") as leg, self.assertRaisesRegex(SystemExit, "minutes are up"):
                dr.main([*flags, "--minutes=-1"])
            leg.assert_not_called()

    def test_the_extension_is_refused_unless_a_time_is_open_and_nothing_missed(self):
        for verdicts, runs in (({"a": "held"}, False), ({"a": "open", "b": "missed"}, False), ({"a": "open", "b": "held"}, True)):
            with mock.patch.object(dr, "judge_file", lambda *_: (verdicts, [])), mock.patch.object(dr, "leg") as leg, \
                    contextlib.redirect_stdout(io.StringIO()):
                if runs:
                    dr.main([*self.run_flags, "--extension"])
                    self.assertEqual([call.args[1:] for call in leg.call_args_list][:3], [("27b", "today", 4), ("27b", "new", 4), ("27b", "new", 5)])
                    self.assertEqual(leg.call_count, 2 * dr.PAIRS)
                else:
                    with self.assertRaisesRegex(SystemExit, "the extension is not run"):
                        dr.main([*self.run_flags, "--extension"])


if __name__ == "__main__":
    unittest.main()
