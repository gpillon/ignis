"""The smallest first part of a fresh records set at which every floor of a
file's records holds by a margin, read on the saved answers of the whole
set's run with no request asked (GitHub #1033).

    python tools/locate-sets/records_prefix.py <answers.jsonl> --bars nvfp4
    python tools/locate-sets/records_prefix.py <answers.jsonl> --bars trellis-found --at 3 207

`answers.jsonl` is what `crates/server/tests/qwen4_locate_gpu.rs` appends
under `IGNIS_QWEN4_LOCATE_ANSWERS` over a set of
`qwen4_fresh_set.py`'s with rounds (`r00-` begins the ids of round 0). `--bars`
names the floors, at `found_rules.py`'s rates, which
`test_records_prefix.py` holds to that test's `support/locate_floors.rs`:

- `nvfp4`: GitHub #1012's for a route with `found`;
- `trellis-found`: GitHub #1028's second registration, for `found` read apart
  on the trellis file, and beside them GitHub #1012's on the short states,
  read on their picks alone, whatever their `found`;
- `trellis-picks`: GitHub #1012's for a route with no `found`, the picks alone
  (so any answers over the same picks give it, whatever their `found`).

A first part is the first so many whole rounds of arrays and the first so many
present short states, in the file's order. Chosen, before any set was read:
the fewest rounds, then the fewest short states, at which every floor holds by
`--margin` answers or more (3). Where none does, the one whose narrowest floor
holds by the most, the fewest rounds and short states among equals, and the
floors under the margin on the whole set are named: a floor whose rate sits at
its bar. A choice made on these answers is a regression check's size and no
measurement.
"""

import argparse
import json
import math

from found_rules import FLAG_RATES, KEPT_RATE, LEAST, RIGHT_RATES, SHORT_RATES

RIGHT, SHORT, KEPT = RIGHT_RATES["records"], SHORT_RATES["records"], KEPT_RATE
BARS = {
    "nvfp4": {"right": RIGHT, "short": SHORT, "kept": KEPT, "absent": FLAG_RATES["records"]["absent"]},
    "trellis-found": {"right": RIGHT, "short by the pick": SHORT, "kept long and short": KEPT, "absent": 0.75},
    "trellis-picks": {"right": RIGHT, "short": SHORT},
}


def round_of(id):
    return id.split("-")[0]


def parts(rows):
    """The rounds' names in order, and the present short states' rows."""
    rounds = list(dict.fromkeys(round_of(r["id"]) for r in rows if r["set"] != "short"))
    return rounds, [r for r in rows if r["set"] == "short" and r["variant"] == "present"]


def held(rows, bars, rounds, shorts):
    """`{floor: (hits, questions, held by)}` over the first `rounds` rounds and
    `shorts` short states."""
    names, short = parts(rows)
    long, short = [r for r in rows if r["set"] != "short" and round_of(r["id"]) in names[:rounds]], short[:shorts]
    picks_alone = "absent" not in BARS[bars]

    def named(r):
        return picks_alone or r["named"]

    def picked(r):
        return r["pick"] in r["targets"]

    present = [r for r in long if r["variant"] == "present"]
    hits = {
        "right": [picked(r) and named(r) for r in present],
        "short": [picked(r) and named(r) for r in short],
        "short by the pick": [picked(r) for r in short],
        "kept": [named(r) for r in present if picked(r)],
        "kept long and short": [named(r) for r in present + short if picked(r)],
        "absent": [not named(r) for r in long if r["variant"] == "absent"],
    }
    return {name: (sum(hits[name]), len(hits[name]), sum(hits[name]) - math.ceil(rate * len(hits[name]) - 1e-9))
            for name, rate in BARS[bars].items()}


def narrowest(floors):
    """The margin of the narrowest floor; none is judged under `LEAST` questions."""
    return -math.inf if any(n < LEAST for _, n, _ in floors.values()) else min(by for _, _, by in floors.values())


def choose(rows, bars, margin=3):
    """`(rounds, shorts, reached)`: the first part chosen, and whether it reaches the margin."""
    names, short = parts(rows)
    best = None
    for rounds in range(1, len(names) + 1):
        for shorts in range(LEAST, len(short) + 1):
            by = narrowest(held(rows, bars, rounds, shorts))
            if by >= margin:
                return rounds, shorts, True
            if best is None or by > best[0]:
                best = (by, rounds, shorts)
    return best[1], best[2], False


def line(floors):
    return ", ".join(f"{name} {hits}/{n} ({by:+d})" for name, (hits, n, by) in floors.items())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("answers")
    ap.add_argument("--bars", choices=tuple(BARS), required=True)
    ap.add_argument("--margin", type=int, default=3)
    ap.add_argument("--at", type=int, nargs=2, metavar=("ROUNDS", "SHORTS"), help="the floors at this first part, choosing none")
    args = ap.parse_args()
    with open(args.answers, encoding="utf-8") as f:
        rows = [r for r in map(json.loads, f) if r["kind"] == "records"]
    names, short = parts(rows)
    whole = held(rows, args.bars, len(names), len(short))
    print(f"whole set, {len(names)} rounds, {len(short)} short: {line(whole)}")
    if args.at:
        print(f"{args.at[0]} rounds, {args.at[1]} short: {line(held(rows, args.bars, *args.at))}")
        return
    rounds, shorts, reached = choose(rows, args.bars, args.margin)
    print(f"chosen {rounds} rounds, {shorts} short: {line(held(rows, args.bars, rounds, shorts))}")
    if not reached:
        under = [name for name, (_, _, by) in whole.items() if by < args.margin]
        print(f"no first part holds every floor by {args.margin}; under it on the whole set: {', '.join(under) or 'none'}")


if __name__ == "__main__":
    main()
