"""GitHub #1032: does a decision asked again answer in the same bits, as right as before and as fast?

Two builds of the server, today's and the new one, asked the same questions in the same order on each served file.
Registered in docs/findings/2026-12-26-a-decision-asked-again-answers-in-the-same-bits.md, which holds the bars.

  python tools/decide-repeats/decide_repeats.py run --today <ignis-server> --new <ignis-server> --bench <ignis-bench> \
      --models <directory of the files> --out <directory>
  python tools/decide-repeats/decide_repeats.py judge --out <directory>

`run` starts one server at a time and stops the one it started; it holds the card, so it runs under `make gpu-run`. The
builds alternate in pairs (today new, new today, today new), and every start is asked everything twice:

- the twin set under `hidden`, by `ignis-bench decisions`, a `choice`'s options written as it writes them;
- a `choice` over arrays of 3 to 20 records;
- the `locate`s of three folded logs of 3,000 lines, one request a log.

The first pair's starts are then asked once the `locate`s that a prompt read whole answered worse before (records, and
logs read whole), and the new build's the authored decisions, the entailment set and the twins, for the temperature that
fits. `judge` asks nothing: it reads what `run` wrote."""

import argparse
import collections
import gzip
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "crates", "server", "tests", "fixtures")
# Each file: its name in --models, the id it is served under, the temperature the guide proposes for its model.
FILES = {"nvfp4": ("qwen4_35b_a3b_nvfp4.ignis", "qwen4-35b-a3b", 2.5),
         "trellis": ("qwen4_35b_a3b.ignis", "qwen4-35b-a3b", 2.5),
         "27b": ("qwen3_8_27b_nvfp4full-v2.ninfer", "qwen3.8-27b", 0.75)}
# Each file's records, a set it was not asked before (each Qwen4-35B-A3B file takes the one made for the other), and
# which of them: the 27B's short states alone, the time there is.
RECORDS = {"nvfp4": ("qwen4-trellis-records-fresh.json.gz", ("short", "records")),
           "trellis": ("qwen4-records-fresh.json.gz", ("short", "records")),
           "27b": ("qwen4-trellis-records-fresh.json.gz", ("short",))}
BUILDS = ("today", "new")
PASSES = 2
LOGS = 3
BIND = "127.0.0.1:8000"
# Named: a context fitted to the free memory differs from start to start, and the 27B's rope factor, so every answer,
# follows it. The host's arena is smaller than the default, which these questions do not fill.
SETTINGS = ["--model-max-context", "262144", "--reuse-kv-host-pool-bytes", "512M", "--model-idle-unload", "0"]
# The registered bars.
TIME_RATIO = 1.05
LOG_LOSS_MARGIN = 0.02
# The margin the served `locate` test's floors are held by (GitHub #1033), in questions.
LOCATES_LOST = 3


def records_asks():
    """A `choice` over arrays of six sizes, three questions each."""
    names = "Ana Bo Cy Dana Eli Finn Gus Hana Ivo Jun Kai".split()
    teams = ["red", "blue", "green"]
    asks = []
    for n in (3, 5, 8, 12, 16, 20):
        for shift in range(3):
            state = [{"id": i + 1, "name": f"{names[(i * 7 + shift) % 11]} {i + 1}", "team": teams[(i + shift) % 3]} for i in range(n)]
            question = {"type": "choice", "instructions": f"Which team is {state[shift % n]['name']} in?",
                        "criteria": {team: f"the {team} team" for team in teams}}
            asks.append(("records", f"{n}/{shift}", {"state": state, "questions": {"q": question}}))
    return asks


def located(name, kind, compression, sets, segments=None, states=None):
    """The `locate`s of the fixture `name` in `sets`, one request a state: `segments` long, `states` states at most."""
    with gzip.open(os.path.join(FIXTURES, "locate", name)) as f:
        doc = json.load(f)
    by_state = collections.OrderedDict()
    for q in doc["questions"]:
        if q["set"] in sets and (segments is None or q["segments"] == segments) and "twin" not in doc["states"][q["state"]]:
            by_state.setdefault(q["state"], []).append(q)
    label = {"template_fold": "folded log", "none": "log read whole"}[compression] if kind == "log" else "located record"
    asks = []
    for state, asked in list(by_state.items())[:states]:
        questions = {q["id"]: {"type": "locate", "kind": kind, "compression": compression, "instructions": q["instruction"]} for q in asked}
        asks.append((label, str(state), {"state": doc["states"][state], "questions": questions},
                     {q["id"]: q["targets"] if q["variant"] == "present" else None for q in asked}))
    return asks


def folded_asks():
    return located("qwen4-logs-fresh.json.gz", "log", "template_fold", ("logs",), segments=3000, states=LOGS)


def whole_asks(file):
    """What the first pair is asked once: `file`'s records and the same logs read whole."""
    name, sets = RECORDS[file]
    logs = located("qwen4-logs-fresh.json.gz", "log", "none", ("logs",), segments=3000, states=LOGS)
    return located(name, "records", "none", sets) + (logs if file != "27b" else [])


def right(answer, targets):
    """Whether a `locate` names a target, or names nothing where there is none."""
    return answer.get("segment") is None if targets is None else answer.get("segment") in targets


def post(body):
    request = urllib.request.Request(f"http://{BIND}/v1/decide", json.dumps(body).encode(), {"Content-Type": "application/json"})
    began = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            answer = json.load(response)
    except urllib.error.HTTPError as error:
        answer = {"error": error.read().decode(errors="replace")}
    return answer, (time.perf_counter() - began) * 1000


def ask(asks):
    """One row a question: its answer, whether a `locate` is right, and its share of its request's time."""
    rows = []
    for kind, request, body, *targets in asks:
        answer, ms = post(body)
        answers = answer.get("answers") or {q: answer for q in body["questions"]}
        for q, a in answers.items():
            row = {"kind": kind, "id": f"{request}/{q}", "ms": ms / len(answers), "answer": a}
            rows.append(row | {"right": right(a, targets[0][q])} if targets else row)
    return rows


def answering():
    """The models the server at BIND lists, or nothing where none answers."""
    try:
        with urllib.request.urlopen(f"http://{BIND}/v1/models", timeout=5) as response:
            return json.load(response)["data"]
    except (urllib.error.URLError, OSError):
        return None


def ready(process):
    for _ in range(240):
        if process.poll() is not None:
            raise SystemExit(f"the server ended while it loaded: exit {process.returncode}")
        if models := answering():
            return models
        time.sleep(1)
    raise SystemExit("the server was not ready in 240 s")


def leg(args, file, build, pair):
    """One start of `build` on `file`, asked everything; its answers under <out>/<file>/<build>-<pair>/."""
    name, model, proposed = FILES[file]
    out = os.path.join(args.out, file, f"{build}-{pair}")
    os.makedirs(out, exist_ok=True)
    # An empty configuration: the machine's own is read otherwise.
    config = os.path.join(out, "config.yaml")
    with open(config, "w") as f:
        f.write("{}\n")
    command = [getattr(args, build), "--server-bind", BIND, "--model-artifact", os.path.join(args.models, name),
               "--model-id", model, "--config", config, *SETTINGS]
    if answering():
        raise SystemExit(f"a server answers at {BIND} already: it is not this run's to stop")
    with open(os.path.join(out, "server.log"), "w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            models = ready(process)
            watts = subprocess.run(["nvidia-smi", "--query-gpu=power.limit", "--format=csv,noheader"],
                                   capture_output=True, text=True).stdout.strip()

            def bench(to, *flags):
                subprocess.run([args.bench, "decisions", "--endpoint", f"http://{BIND}", "--label", f"{file}-{build}-{pair}",
                                "--efforts", "none", "--out", os.path.join(out, to), *flags], check=True, stdout=subprocess.DEVNULL)

            asks = records_asks() + folded_asks()
            for n in range(1, PASSES + 1):
                bench(f"twins-{n}.json", "--sets", "twins", "--undetermined", "hidden")
                with open(os.path.join(out, f"asks-{n}.json"), "w") as f:
                    json.dump(ask(asks), f)
            if pair == 0:
                with open(os.path.join(out, "whole.json"), "w") as f:
                    json.dump(ask(whole_asks(file)), f)
            if pair == 0 and build == "new":
                bench("grid.json", "--sets", "authored,entailment,twins", "--undetermined", "hidden", "--temperatures", f"1,{proposed}")
            with open(os.path.join(out, "leg.json"), "w") as f:
                json.dump({"file": file, "build": build, "pair": pair, "models": models, "power_limit": watts}, f)
        finally:
            process.terminate()
            process.wait()


def run(args):
    began = time.monotonic()
    for pair in range(args.pairs):
        for file in args.files.split(","):
            if time.monotonic() - began > args.minutes * 60:
                raise SystemExit(f"stopped before pair {pair} of {file}: {args.minutes} minutes are up; judge reads what ran")
            for build in BUILDS if pair % 2 == 0 else BUILDS[::-1]:
                leg(args, file, build, pair)
                print(f"{file} {build} {pair}: {(time.monotonic() - began) / 60:.1f} min in all", flush=True)


# ── the judge ───────────────────────────────────────────────────────────────


def twin_rows(report):
    """The rows of a bench report's twins, as `ask`'s are."""
    rows = []
    for r in report["records"]:
        if r["set"] != "twins":
            continue
        outcome = r["outcome"]
        rows.append({"kind": f"twin {r['kind']}", "id": f"{r['id']} {r['setting']}", "ms": r["ms"],
                     "answer": outcome.get("read") or outcome, "right": outcome.get("right", False),
                     "settled": r["twin"]["medium"] == "text" and r["twin"]["which"] == "having"})
    return rows


def key(row):
    return row["kind"], row["id"]


def moved(first, again):
    """The questions the two passes answer in other bits."""
    first = {key(r): r["answer"] for r in first}
    return [key(r) for r in again if first.get(key(r)) != r["answer"]]


def rights(rows):
    """The text twins whose evidence holds the answer, answered right."""
    return {key(r) for r in rows if r.get("settled") and r["right"]}


def unanswered(rows):
    """Questions with no answer: a request refused or a question's own error, which no bar may read as an answer."""
    def bad(answer):
        return "error" in answer or answer.get("type") == "error" or "read" not in answer and answer.get("outcome") in ("failed", "void", "not_served")
    return [key(r) for r in rows if bad(r["answer"])]


def time_ratio(today, new):
    """A pair's time ratio, new over today, by kind: the median over its questions, each at the median of its passes."""
    def by_question(passes):
        ms = collections.defaultdict(list)
        for rows in passes:
            for r in rows:
                ms[key(r)].append(r["ms"])
        return {k: statistics.median(v) for k, v in ms.items()}
    a, b = by_question(today), by_question(new)
    ratios = collections.defaultdict(list)
    for k in a.keys() & b.keys():
        ratios[k[0]].append(b[k] / a[k])
    return {kind: statistics.median(v) for kind, v in ratios.items()}


def judge_file(legs, whole):
    """`legs[build][pair]` is that start's passes and `whole[build]` its first start's `locate`s asked once, each a list of
    rows. The bars' verdicts, by name: held, missed, or open where the pairs lie on both sides of the bar."""
    verdicts, notes = {}, []
    lost = [k for build in BUILDS for passes in legs[build].values() for rows in passes for k in unanswered(rows)]
    lost += [k for build in BUILDS for k in unanswered(whole[build])]
    verdicts["every question answered"] = "missed" if lost else "held"
    notes += [f"not answered: {k}" for k in sorted(set(lost))]

    counts = {build: [len(moved(passes[0], rows)) for passes in legs[build].values() for rows in passes[1:]] for build in BUILDS}
    notes.append(f"answers moved between passes: today {counts['today']}, new {counts['new']}")
    verdicts["no answer moves between passes"] = "held" if not any(counts["new"]) else "missed"
    starts = {build: [len(moved(legs[build][min(legs[build])][0], passes[0])) for pair, passes in sorted(legs[build].items())[1:]] for build in BUILDS}
    notes.append(f"answers moved between starts, first passes: today {starts['today']}, new {starts['new']}")

    right = {build: [rights(rows) for passes in legs[build].values() for rows in passes] for build in BUILDS}
    today, new = (sorted(len(r) for r in right[build]) for build in BUILDS)
    bar = statistics.median_low(today)
    notes.append(f"text twins with the answer, right by pass: today {today}, new {new}")
    verdicts["text twins right on no fewer than today"] = "held" if new[0] >= bar else "missed"
    always = {build: set.intersection(*right[build]) for build in BUILDS}
    ever = {build: set.union(*right[build]) for build in BUILDS}
    notes.append(f"right only today {sorted(always['today'] - ever['new'])}, right only now {sorted(always['new'] - ever['today'])}")

    asked = {build: legs[build][min(legs[build])][0] + whole[build] for build in BUILDS}
    named = {build: {key(r): r["right"] for r in rows if "right" in r and "settled" not in r} for build, rows in asked.items()}
    gained = sorted(k for k in named["new"] if named["new"][k] and not named["today"].get(k))
    dropped = sorted(k for k in named["today"] if named["today"][k] and not named["new"].get(k))
    verdicts[f"locates right on no fewer than today less {LOCATES_LOST}"] = "held" if len(dropped) - len(gained) <= LOCATES_LOST else "missed"
    for kind in sorted({k for k, _ in named["today"]}):
        of = {build: [v for k, v in named[build].items() if k[0] == kind] for build in BUILDS}
        notes.append(f"{kind}: right today {sum(of['today'])}, new {sum(of['new'])}, of {len(of['today'])}")
    notes.append(f"locates right only today {dropped}, only now {gained}")

    pairs = sorted(legs["today"].keys() & legs["new"].keys())
    ratios = [time_ratio(legs["today"][p], legs["new"][p]) for p in pairs]
    for kind in sorted({k for r in ratios for k in r}):
        by_pair = [r[kind] for r in ratios if kind in r]
        middle = statistics.median(by_pair)
        settled = max(by_pair) <= TIME_RATIO or min(by_pair) > TIME_RATIO
        verdicts[f"time, {kind}"] = "open" if not settled else "held" if middle <= TIME_RATIO else "missed"
        notes.append(f"time, {kind}: new over today {middle:.3f}, by pair {[round(r, 3) for r in by_pair]}")
    return verdicts, notes


def judge_temperature(grid, proposed):
    """Whether the guide's proposed temperature still fits the file, from a bench report with `tempered` rows at it."""
    fit = next(f for f in grid["fits"] if f["setting"] == "hidden")
    counts = collections.Counter(r["set"] for r in grid["records"]
                                 if r["outcome"].get("read", {}).get("probabilities") and r["expected"] is not None)
    rows = [t for t in grid["tempered"] if t["setting"] == "hidden" and abs(t["temperature"] - proposed) < 1e-9 and t["log_loss"] is not None]
    loss = sum(t["log_loss"] * counts[t["set"]] for t in rows) / sum(counts[t["set"]] for t in rows)
    verdict = "held" if loss <= fit["log_loss"] + LOG_LOSS_MARGIN else "missed"
    return verdict, f"fits at {fit['temperature']:.2f} (log loss {fit['log_loss']:.3f}, {fit['log_loss_at_1']:.3f} at 1); at {proposed}: {loss:.3f}"


def load(out, file):
    legs = {build: {} for build in BUILDS}
    contexts, grids, whole = set(), {}, {build: [] for build in BUILDS}
    for build in BUILDS:
        for pair in range(64):
            at = os.path.join(out, file, f"{build}-{pair}")
            if not os.path.exists(os.path.join(at, "leg.json")):
                continue
            def read(name):
                with open(os.path.join(at, name), encoding="utf8") as f:
                    return json.load(f)
            legs[build][pair] = [twin_rows(read(f"twins-{n}.json")) + read(f"asks-{n}.json") for n in range(1, PASSES + 1)]
            about = read("leg.json")
            contexts.add((json.dumps([m.get("max_model_len") for m in about["models"]]), about["power_limit"]))
            if os.path.exists(os.path.join(at, "whole.json")):
                whole[build] = read("whole.json")
            if os.path.exists(os.path.join(at, "grid.json")):
                grids[build] = read("grid.json")
    return legs, whole, contexts, grids


def judge(args):
    failed = False
    for file in args.files.split(","):
        legs, whole, contexts, grids = load(args.out, file)
        if not all(legs[build] for build in BUILDS):
            print(f"## {file}: not run")
            failed = True
            continue
        verdicts, notes = judge_file(legs, whole)
        if len(contexts) != 1:
            verdicts["one context and one power limit"] = "missed"
        if "new" in grids:
            verdicts["the proposed temperature still fits"], note = judge_temperature(grids["new"], FILES[file][2])
            notes.append(f"temperature: {note}")
        print(f"## {file} (context, power limit: {sorted(contexts)})")
        for name, verdict in verdicts.items():
            print(f"{verdict.upper():7} {name}")
            failed |= verdict != "held"
        for note in notes:
            print(f"        {note}")
    return 1 if failed else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("run", "judge"):
        sub = commands.add_parser(command)
        sub.add_argument("--out", required=True)
        sub.add_argument("--files", default=",".join(FILES))
        if command == "run":
            for flag in ("--today", "--new", "--bench", "--models"):
                sub.add_argument(flag, required=True)
            sub.add_argument("--pairs", type=int, default=3)
            sub.add_argument("--minutes", type=float, default=36, help="no pair starts past it")
    args = parser.parse_args()
    return run(args) if args.command == "run" else judge(args)


if __name__ == "__main__":
    sys.exit(main())
