"""GitHub #1032: does a decision asked again answer in the same bits, as right as before and as fast?

Two builds of the server, today's and the new one, asked the same questions in the same order on each served file.
Registered in docs/findings/2026-12-26-a-decision-asked-again-answers-in-the-same-bits.md, which holds the bars.

  python tools/decide-repeats/decide_repeats.py run --today <ignis-server> --new <ignis-server> --bench <ignis-bench> \
      --models <directory of the files> --out <directory>
  python tools/decide-repeats/decide_repeats.py judge --out <directory>
  python tools/decide-repeats/decide_repeats.py run --extension ... (the same options)

`run` starts one server at a time and stops the one it started; it holds the card, so it runs under `make gpu-run`. The
builds alternate in pairs (today new, new today, ...), and every start is asked its questions twice over: the twin set
under `hidden`, by `ignis-bench decisions`, and `asks`. The new build's first start is then asked the authored
decisions, the entailment set and the twins at two temperatures, to read which one fits.

`judge` asks nothing: it reads what `run` wrote, all of it. A start that is missing, a file of it, or a kind with no
question timed is an error by name, and no bar is read. It ends 0 where every bar holds, 1 on a miss, 2 on an error, 3
where a time is open. `run --extension` then asks as many pairs again on the files that read open and missed nothing,
and refuses where there is none; a time still open after it is the answer: this set cannot tell."""

import argparse
import base64
import collections
import functools
import gzip
import hashlib
import json
import math
import os
import statistics
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(HERE, "..", "..", "crates", "server", "tests", "fixtures")
# Each file: its name in --models, the id it is served under, the temperature the guide proposes for its model.
FILES = {"nvfp4": ("qwen4_35b_a3b_nvfp4.ignis", "qwen4-35b-a3b", 2.5),
         "trellis": ("qwen4_35b_a3b.ignis", "qwen4-35b-a3b", 2.5),
         "27b": ("qwen3_8_27b_nvfp4full-v2.ninfer", "qwen3.8-27b", 0.75)}
# Each file's short states of records, from a set it was not asked before.
RECORDS = {"nvfp4": "qwen4-trellis-records-fresh.json.gz", "trellis": "qwen4-records-fresh.json.gz",
           "27b": "qwen4-trellis-records-fresh.json.gz"}
# Four logs of 3,000 lines under a seed no set had (tools/locate-sets/qwen4_fresh_set.py --kinds repeated-logs).
LOGS = os.path.join(HERE, "logs.json.gz")
# The 27B reads a longer prompt otherwise from another place it resumes at, and repeats it from the same one alone
# (the finding's third point): its bar on moved answers stops there.
ANY_CUT_ON_THE_27B = 480
# Where a question over a picture is cut and kept as on today's build: its first answers are to be today's, bit for bit.
AS_TODAY_OVER_PICTURES = ("27b",)
BUILDS = ("today", "new")
# The pairs of the registered run, and of its one extension.
PAIRS = 4
PASSES = 2
STATES = 6
BIND = "127.0.0.1:8000"
# Named: a context fitted to the free memory differs from start to start, and the 27B's rope factor, so every answer,
# follows it. The host's arena is smaller than the default, which these questions do not fill.
SETTINGS = ["--model-max-context", "262144", "--reuse-kv-host-pool-bytes", "512M", "--model-idle-unload", "0"]
# The registered bar of a kind's time, and Student's t at 95% one-sided by the pairs read.
TIME_RATIO = 1.05
T95 = {PAIRS: 2.353, 2 * PAIRS: 1.895}


class Incomplete(Exception):
    """What a bar needs is not there: named, and no bar is read."""


# ── what is asked ───────────────────────────────────────────────────────────


def arrays():
    """A `choice` over arrays of six sizes, three questions each."""
    names = "Ana Bo Cy Dana Eli Finn Gus Hana Ivo Jun Kai".split()
    teams = ["red", "blue", "green"]
    asks = []
    for n in (3, 5, 8, 12, 16, 20):
        for shift in range(3):
            state = [{"id": i + 1, "name": f"{names[(i * 7 + shift) % 11]} {i + 1}", "team": teams[(i + shift) % 3]} for i in range(n)]
            question = {"type": "choice", "instructions": f"Which team is {state[shift % n]['name']} in?",
                        "criteria": {team: f"the {team} team" for team in teams}}
            asks.append(("array choice", "text", f"{n}/{shift}", {"state": state, "questions": {"q": question}}))
    return asks


RGB = {"red": (200, 30, 30), "blue": (30, 60, 200)}


def squares(seed):
    """The squares of [`picture`], none touching another: column of twelve, row of seven, colour."""
    return [((n * 7 + seed) % 12, (n * 5 + seed * 3) % 7, "blue" if n % 3 else "red") for n in range(9 + seed % 4)]


@functools.lru_cache(maxsize=None)
def picture(seed):
    """A PNG of 2,560 by 1,600 pixels, 4,000 tokens, as a data URI: [`squares`] over a graded ground."""
    width, height, side = 2560, 1600, 200
    drawn = [(column * 210 + 5, row * 225 + 5, bytes(RGB[colour])) for column, row, colour in squares(seed)]

    @functools.lru_cache(maxsize=None)
    def row(band, crossed):
        pixels = bytearray(b"".join(bytes((235 - x // 40, 235 - band, 200 + x // 100)) for x in range(width)))
        for left, colour in crossed:
            pixels[3 * left:3 * (left + side)] = colour * side
        return b"\0" + bytes(pixels)
    rows = [row(y // 40, tuple((left, colour) for left, top, colour in drawn if top <= y < top + side)) for y in range(height)]

    def chunk(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(b"".join(rows))) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode()


# Short questions, as asked of a picture: most are under 64 tokens with the template's own.
OVER_A_PICTURE = {
    "noul": [{"instructions": "Is any square red?"}, {"instructions": "Do two squares touch?"}, {"instructions": "Yellow?"}],
    "choice": [{"instructions": "Which colour has the most squares?", "criteria": {"red": None, "blue": None, "green": None}},
               {"instructions": "What is at the top left?", "criteria": {"a square": None, "the ground": None}}],
    "number": [{"instructions": "How many squares are there?"}, {"instructions": "How many are blue?"}, {"instructions": "How many colours do the squares have?"}],
    "scalar": [{"instructions": "How much of the picture do the squares cover?"}, {"instructions": "How dark is the ground?"}],
    "point": [{"instructions": "the red square nearest the top"}, {"instructions": "the blue square nearest the left"}],
}


def seen(seed):
    """What [`picture`] shows, by the instructions of the questions one answer is right for."""
    drawn = squares(seed)
    return {"Is any square red?": True, "Do two squares touch?": False, "Yellow?": False, "Is the largest group of squares red?": False, "Green?": False,
            "Which colour has the most squares?": "blue", "How many squares are there?": len(drawn),
            "What is at the top left?": "a square" if any(at[:2] == (0, 0) for at in drawn) else "the ground",
            "How many are blue?": sum(at[2] == "blue" for at in drawn), "How many colours do the squares have?": 2}


def large_pictures(pair):
    """Each kind asked alone over one large picture, then four short `noul` questions of it in one request; with what is
    right, where one answer is."""
    state = [{"type": "image_url", "image_url": {"url": picture(pair % PAIRS)}}]
    asks = [(kind, "large picture", f"{pair % PAIRS}/{n}", {"state": state, "questions": {"q": {"type": kind, **question}}})
            for kind, questions in OVER_A_PICTURE.items() for n, question in enumerate(questions)]
    together = ["Is the largest group of squares red?", "Green?", "Is there a square at the bottom right?", "Is the ground one colour?"]
    asks.append(("noul, four in a request", "large picture", f"{pair % PAIRS}/together",
                 {"state": state, "questions": {f"q{n}": {"type": "noul", "instructions": text} for n, text in enumerate(together)}}))
    shown = seen(pair % PAIRS)
    return [(*asked, {q: Is(shown[of["instructions"]]) for q, of in asked[3]["questions"].items() if of["instructions"] in shown}) for asked in asks]


def located(path, label, kind, compression, of="logs", asked=None):
    """The `locate`s over each state of the fixture at `path`'s set `of`, one request a state, `asked` questions each at
    most."""
    with gzip.open(path) as f:
        doc = json.load(f)
    by_state = collections.OrderedDict()
    for q in doc["questions"]:
        if q["set"] == of and "twin" not in doc["states"][q["state"]]:
            by_state.setdefault(q["state"], []).append(q)
    asks = []
    for state, questions in by_state.items():
        questions = questions[:asked]
        asks.append((label, "text", str(state),
                     {"state": doc["states"][state],
                      "questions": {q["id"]: {"type": "locate", "kind": kind, "compression": compression, "instructions": q["instruction"]} for q in questions}},
                     {q["id"]: q["targets"] if q["variant"] == "present" else None for q in questions}))
    return asks


def records(file, pair):
    """Six short states of records, others in each pair of the run."""
    at = pair % PAIRS * STATES
    return located(os.path.join(FIXTURES, "locate", RECORDS[file]), "located record", "records", "none", of="short")[at:at + STATES]


def asks(file, pair):
    """What a start of `pair` on `file` is asked besides the twins, in order; the extension's pairs ask the first ones'
    questions again. A log whole is not asked of the 27B."""
    at = pair % PAIRS
    out = arrays() + large_pictures(pair) + records(file, pair) + located(LOGS, "folded log", "log", "template_fold")[at:at + 1]
    return out + (located(LOGS, "log read whole", "log", "none", asked=2)[at:at + 1] if file != "27b" else [])


def twin_keys():
    """The twin set as its rows are named: each pair's two sides."""
    with open(os.path.join(FIXTURES, "twins", "twins.json"), encoding="utf8") as f:
        return {(f"twin {p['question']['type']}", MEDIUM[p["medium"]], f"{p['id']}/{which}") for p in json.load(f)["pairs"] for which in ("lacking", "having")}


MEDIUM = {"text": "text", "image": "picture"}


def expected(file, pair):
    """Every question a pass of `pair` on `file` answers, as its rows are named."""
    return twin_keys() | {(kind, medium, f"{name}/{q}") for kind, medium, name, body, *_ in asks(file, pair) for q in body["questions"]}


# ── the run ─────────────────────────────────────────────────────────────────


def failed(answer):
    """Whether this is no answer: a request refused, a question's own error, a bench outcome that is none."""
    return "error" in answer or answer.get("type") == "error" or "read" not in answer and answer.get("outcome") in ("failed", "void", "not_served")


Is = collections.namedtuple("Is", "value")


def right(answer, targets):
    """Whether a `locate` names a target, or names nothing where there is none; whether another kind's answer [`Is`] the
    one. An error is neither."""
    if failed(answer):
        return False
    if isinstance(targets, Is):
        given = answer.get(answer["type"])
        return given is not None and (given > 0.5 if answer["type"] == "noul" else given) == targets.value
    return answer.get("segment") is None if targets is None else answer.get("segment") in targets


def post(bind, body):
    request = urllib.request.Request(f"http://{bind}/v1/decide", json.dumps(body).encode(), {"Content-Type": "application/json"})
    began = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            answer = json.load(response)
    except urllib.error.HTTPError as error:
        answer = {"error": error.read().decode(errors="replace")}
    return answer, (time.perf_counter() - began) * 1000


def ask(bind, asked):
    """One row a question: its answer, whether it is right where that is known, its request's prompt tokens and its share of the
    request's time."""
    rows = []
    for kind, medium, name, body, *targets in asked:
        answer, ms = post(bind, body)
        answers = answer.get("answers") or {q: answer for q in body["questions"]}
        for q, a in answers.items():
            row = {"kind": kind, "medium": medium, "id": f"{name}/{q}", "ms": ms / len(answers), "answer": a,
                   "tokens": answer.get("usage", {}).get("input_tokens")}
            rows.append(row | {"right": right(a, targets[0][q])} if targets and q in targets[0] else row)
    return rows


def answering(bind):
    """The models the server at `bind` lists, or nothing where none answers."""
    try:
        with urllib.request.urlopen(f"http://{bind}/v1/models", timeout=5) as response:
            return json.load(response)["data"]
    except (urllib.error.URLError, OSError):
        return None


def ready(process, bind):
    for _ in range(240):
        if process.poll() is not None:
            raise SystemExit(f"the server ended while it loaded: exit {process.returncode}")
        if models := answering(bind):
            return models
        time.sleep(1)
    raise SystemExit("the server was not ready in 240 s")


def power_limit():
    return subprocess.run(["nvidia-smi", "--query-gpu=power.limit", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()


def program(path):
    """How `path` is started: a Python file, as the test's stand-ins are, by this Python."""
    return [sys.executable, path] if path.endswith(".py") else [path]


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def leg(args, file, build, pair):
    """One start of `build` on `file`, asked everything; its answers under <out>/<file>/<build>-<pair>/, `leg.json` last."""
    name, model, proposed = FILES[file]
    out = os.path.join(args.out, file, f"{build}-{pair}")
    os.makedirs(out, exist_ok=True)
    # An empty configuration: the machine's own is read otherwise.
    config = os.path.join(out, "config.yaml")
    with open(config, "w") as f:
        f.write("{}\n")
    command = [*program(getattr(args, build)), "--server-bind", args.bind, "--model-artifact", os.path.join(args.models, name),
               "--model-id", model, "--config", config, *SETTINGS]
    if answering(args.bind):
        raise SystemExit(f"a server answers at {args.bind} already: it is not this run's to stop")
    asked = asks(file, pair)
    with open(os.path.join(out, "server.log"), "w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            models = ready(process, args.bind)
            watts = power_limit()

            def bench(to, *flags):
                subprocess.run([*program(args.bench), "decisions", "--endpoint", f"http://{args.bind}", "--label", f"{file}-{build}-{pair}",
                                "--efforts", "none", "--out", os.path.join(out, to), *flags], check=True, stdout=subprocess.DEVNULL)

            for n in range(1, PASSES + 1):
                bench(f"twins-{n}.json", "--sets", "twins", "--undetermined", "hidden")
                with open(os.path.join(out, f"asks-{n}.json"), "w") as f:
                    json.dump(ask(args.bind, asked), f)
            if pair == 0 and build == "new":
                bench("grid.json", "--sets", "authored,entailment,twins", "--undetermined", "hidden", "--temperatures", f"1,{proposed}")
            with open(os.path.join(out, "leg.json"), "w") as f:
                json.dump({"file": file, "build": build, "pair": pair, "models": models, "power_limit": watts,
                           "exe": os.path.abspath(getattr(args, build)), "exe_sha256": sha256(getattr(args, build))}, f)
        finally:
            process.terminate()
            process.wait()


def run(args):
    files, pairs = args.files.split(","), range(PAIRS)
    if args.extension:
        verdicts = {file: judge_file(*load(args.out, file, PAIRS), file)[0].values() for file in files}
        files, pairs = [file for file, read in verdicts.items() if "open" in read and "missed" not in read], range(PAIRS, 2 * PAIRS)
        if not files:
            raise SystemExit("no file reads open and misses nothing: the extension is not run")
    began = time.monotonic()
    for pair in pairs:
        for file in files:
            # A pair asked whole stays as it is: a run stopped by its minutes goes on from the next one.
            if all(os.path.exists(os.path.join(args.out, file, f"{build}-{pair}", "leg.json")) for build in BUILDS):
                continue
            for build in BUILDS if pair % 2 == 0 else BUILDS[::-1]:
                if time.monotonic() - began > args.minutes * 60:
                    raise SystemExit(f"stopped before {file}, {build}, pair {pair}: {args.minutes} minutes are up; judge refuses a run cut short, and the same command goes on with it")
                leg(args, file, build, pair)
                print(f"{file} {build} {pair}: {(time.monotonic() - began) / 60:.1f} min in all", flush=True)
    return 0


# ── the judge ───────────────────────────────────────────────────────────────


def twin_rows(report):
    """The rows of a bench report's twins, as `ask`'s are."""
    rows = []
    for r in report["records"]:
        if r["set"] != "twins":
            continue
        outcome = r["outcome"]
        rows.append({"kind": f"twin {r['kind']}", "medium": MEDIUM[r["twin"]["medium"]], "id": r["id"], "ms": r["ms"],
                     "tokens": r.get("input_tokens"), "answer": outcome.get("read") or outcome,
                     "right": not failed(outcome) and outcome.get("right", False),
                     "settled": r["twin"]["medium"] == "text" and r["twin"]["which"] == "having"})
    return rows


def key(row):
    return row["kind"], row["medium"], row["id"]


def moved(first, again):
    """The questions the two passes answer in other bits."""
    first = {key(r): r["answer"] for r in first}
    return [key(r) for r in again if first[key(r)] != r["answer"]]


def promised(row, file):
    """Whether `row` is to answer the same whatever is kept: on the 27B a prompt of few tokens over text."""
    return file != "27b" or row["medium"] == "text" and (row["tokens"] or 0) <= ANY_CUT_ON_THE_27B


def rights(rows):
    """The text twins whose evidence holds the answer, answered right."""
    return {key(r) for r in rows if r.get("settled") and r["right"]}


def log_ratios(today, new):
    """A pair's time by (kind, medium): the median, over the questions both builds answered every time, of the log of the
    new build's time over today's, a question's time being that of its asks in `today` and `new` together. A repeat that
    costs more can hide behind a faster first ask, so the judge prints each ask's beside the bar's."""
    def by_question(passes):
        out = {k for rows in passes for k in map(key, filter(lambda r: failed(r["answer"]), rows))}
        ms = collections.Counter()
        for rows in passes:
            for r in rows:
                ms[key(r)] += r["ms"]
        return {k: v for k, v in ms.items() if k not in out}
    a, b = by_question(today), by_question(new)
    ratios = collections.defaultdict(list)
    for k in a.keys() & b.keys():
        ratios[k[:2]].append(math.log(b[k] / a[k]))
    return {group: statistics.median(v) for group, v in ratios.items()}


def interval(by_pair):
    """The mean of the pairs' log ratios and how far a one-sided 95% bound lies from it on either side."""
    return statistics.mean(by_pair), T95[len(by_pair)] * statistics.stdev(by_pair) / math.sqrt(len(by_pair))


def judge_file(legs, about, file):
    """`legs[build][pair]` is that start's passes, each a list of rows; `about` what the starts say of themselves. The
    bars' verdicts, by name: held, missed or, a time's, open; and what is read beside them."""
    if len(about) != 1:
        raise Incomplete(f"{file}: the starts differ in context or power limit: {sorted(about)}")
    verdicts, notes = {}, []
    errors = {build: sorted({key(r) for passes in legs[build].values() for rows in passes for r in rows if failed(r["answer"])}) for build in BUILDS}
    verdicts["the new build answers every question"] = "missed" if errors["new"] else "held"
    notes += [f"not answered by {build}'s build: {k}" for build in BUILDS for k in errors[build]]

    counts = {build: [len(moved(passes[0], rows)) for passes in legs[build].values() for rows in passes[1:]] for build in BUILDS}
    notes.append(f"answers moved between the passes of a start: today {counts['today']}, new {counts['new']}")
    again = {k for passes in legs["new"].values() for rows in passes[1:] for k in moved(passes[0], rows)}
    held = {key(r) for passes in legs["new"].values() for r in passes[0] if promised(r, file)}
    verdicts["no answer of the new build moves between passes"] = "missed" if again & held else "held"
    notes += [f"moved{'' if k in held else ', over a picture or past the length the 27B repeats at from any cut'}: {k}" for k in sorted(again)]

    if file in AS_TODAY_OVER_PICTURES:
        firsts = [[[r for r in legs[build][pair][0] if r["medium"] != "text"] for build in BUILDS] for pair in sorted(legs["new"])]
        others = [(pair, k) for pair, (today, new) in enumerate(firsts) for k in moved(today, new)]
        verdicts["the first answers over a picture are today's"] = "missed" if others else "held"
        notes.append(f"first answers over a picture in other bits than today's: {len(others)} of {sum(len(new) for _, new in firsts)}")
        notes += [f"not today's, pair {pair}: {k}" for pair, k in others]

    settled = {key(r) for r in legs["new"][0][0] if r.get("settled")}
    if not settled:
        raise Incomplete(f"{file}: no text twin whose evidence holds the answer")
    right = {build: [rights(rows) for passes in legs[build].values() for rows in passes] for build in BUILDS}
    today, new = (sorted(len(r) for r in right[build]) for build in BUILDS)
    notes.append(f"text twins with the answer, right by pass, of {len(settled)}: today {today}, new {new}")
    verdicts["text twins right on no fewer than today"] = "held" if new[0] >= statistics.median_low(today) else "missed"
    always = {build: set.intersection(*right[build]) for build in BUILDS}
    ever = {build: set.union(*right[build]) for build in BUILDS}
    notes.append(f"right only today {sorted(always['today'] - ever['new'])}, right only now {sorted(always['new'] - ever['today'])}")

    # Read, no bar's: the new build is the joint one, and a folded log's ids stay whole on it (GitHub #1031).
    first = {build: [r for passes in legs[build].values() for r in passes[0]] for build in BUILDS}
    for kind, medium in sorted({key(r)[:2] for r in first["new"] if "right" in r and "settled" not in r}):
        of = {build: [r for r in first[build] if key(r)[:2] == (kind, medium) and "right" in r] for build in BUILDS}
        notes.append(f"{kind}, {medium}, first asks: right today {sum(r['right'] for r in of['today'])}, new {sum(r['right'] for r in of['new'])}, of {len(of['new'])}; "
                     f"prompt tokens today {sum(r['tokens'] or 0 for r in of['today'])}, new {sum(r['tokens'] or 0 for r in of['new'])}")

    def by_pairs(asked=slice(None)):
        return [log_ratios(legs["today"][pair][asked], legs["new"][pair][asked]) for pair in sorted(legs["new"])]
    ratios = by_pairs()
    alone = [by_pairs(slice(n, n + 1)) for n in range(PASSES)]
    for group in sorted({key(r)[:2] for passes in legs["new"].values() for r in passes[0]}):
        by_pair = [r[group] for r in ratios if group in r]
        name = f"time, {group[0]}, {group[1]}"
        if len(by_pair) != len(ratios):
            raise Incomplete(f"{file}: {name}: no question both builds answered in {len(ratios) - len(by_pair)} of {len(ratios)} pairs")
        mean, off = interval(by_pair)
        bar = math.log(TIME_RATIO)
        verdicts[name] = "held" if mean + off <= bar else "missed" if mean - off > bar else "open"
        notes.append(f"{name}: new over today {math.exp(mean):.3f}, {math.exp(mean - off):.3f} to {math.exp(mean + off):.3f}; "
                     f"by pair {[round(math.exp(r), 3) for r in by_pair]}; "
                     f"by ask {[round(math.exp(statistics.mean(r[group] for r in ask)), 3) for ask in alone]}")
    return verdicts, notes


def temperature(grid, proposed):
    """How the guide's proposed temperature fits the file beside the best one, from a bench report with `tempered` rows at
    it: a reading, no bar."""
    fit = next(f for f in grid["fits"] if f["setting"] == "hidden")
    counts = collections.Counter(r["set"] for r in grid["records"]
                                 if r["outcome"].get("read", {}).get("probabilities") and r["expected"] is not None)
    rows = [t for t in grid["tempered"] if t["setting"] == "hidden" and abs(t["temperature"] - proposed) < 1e-9 and t["log_loss"] is not None]
    if not rows:
        raise Incomplete(f"the temperature grid has no log loss at {proposed}")
    loss = sum(t["log_loss"] * counts[t["set"]] for t in rows) / sum(counts[t["set"]] for t in rows)
    return f"temperature: {fit['temperature']:.2f} fits best (log loss {fit['log_loss']:.3f}, {fit['log_loss_at_1']:.3f} at 1); at {proposed}: {loss:.3f}"


def read(out, *path):
    path = os.path.join(out, *path)
    if not os.path.exists(path):
        raise Incomplete(f"{path} is missing: the run was cut short, or a file of it is gone")
    with open(path, encoding="utf8") as f:
        return json.load(f)


def load(out, file, pairs):
    """The starts of `file`, every one of `pairs` pairs with every question of it, or [`Incomplete`]."""
    legs, about = {build: {} for build in BUILDS}, set()
    for build in BUILDS:
        exes = {read(out, file, f"{build}-{pair}", "leg.json")["exe_sha256"] for pair in range(pairs)}
        if len(exes) != 1:
            raise Incomplete(f"{file}: {len(exes)} builds were asked as {build}'s: {sorted(e[:12] for e in exes)}")
        for pair in range(pairs):
            at = f"{build}-{pair}"
            said = read(out, file, at, "leg.json")
            about.add((json.dumps([m.get("max_model_len") for m in said["models"]]), said["power_limit"]))
            legs[build][pair] = []
            for n in range(1, PASSES + 1):
                rows = twin_rows(read(out, file, at, f"twins-{n}.json")) + read(out, file, at, f"asks-{n}.json")
                if len(rows) != len({key(r) for r in rows}) or {key(r) for r in rows} != expected(file, pair):
                    raise Incomplete(f"{file}, {at}, pass {n}: not the registered questions: {len(rows)} rows of {len(expected(file, pair))}")
                legs[build][pair].append(rows)
    return legs, about


def judge(args):
    ends = set()
    for file in args.files.split(","):
        # An extension that was begun is read whole or not at all.
        extended = any(os.path.exists(os.path.join(args.out, file, f"{build}-{PAIRS}")) for build in BUILDS)
        pairs = 2 * PAIRS if extended else PAIRS
        try:
            legs, about = load(args.out, file, pairs)
            verdicts, notes = judge_file(legs, about, file)
            for build in BUILDS:
                said = read(args.out, file, f"{build}-0", "leg.json")
                notes.append(f"{build}'s build: {said['exe']}, sha256 {said['exe_sha256'][:12]}")
            notes.append(temperature(read(args.out, file, "new-0", "grid.json"), FILES[file][2]))
        except Incomplete as error:
            print(f"## {file}: ERROR, no bar is read: {error}")
            ends.add("error")
            continue
        print(f"## {file}, {pairs} pairs (context, power limit: {sorted(about)})")
        for name, verdict in verdicts.items():
            print(f"{verdict.upper():7} {name}")
        for note in notes:
            print(f"        {note}")
        ends |= set(verdicts.values())
    return 2 if "error" in ends else 1 if "missed" in ends else 3 if "open" in ends else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("run", "judge"):
        sub = commands.add_parser(command)
        sub.add_argument("--out", required=True)
        sub.add_argument("--files", default=",".join(FILES))
        if command == "run":
            for flag in ("--today", "--new", "--bench", "--models"):
                sub.add_argument(flag, required=True)
            sub.add_argument("--extension", action="store_true", help=f"{PAIRS} pairs more, on the files whose first run reads open")
            sub.add_argument("--minutes", type=float, default=45, help="no start begins past it, and the run is then to be gone on with")
            sub.add_argument("--bind", default=BIND)
    args = parser.parse_args(argv)
    return run(args) if args.command == "run" else judge(args)


if __name__ == "__main__":
    sys.exit(main())
