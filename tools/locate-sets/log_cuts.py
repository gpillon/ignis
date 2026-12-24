"""GitHub #1029: a higher `found` cut for Qwen4-35B-A3B's logs, chosen on the
calibration GitHub #1019 read.

    python tools/locate-sets/log_cuts.py --config <#1019's cal.json> --results <#1019's results-cal.json> --chosen <#1019's chosen.json> --out <cuts.json>

For a log read whole and a folded one, the `found` rule GitHub #1019 chose on
the file stays, and its cut moves from the smallest that flags the absent
questions at the 27B's rates to the largest that keeps every right pick
(`found_rules.keep_all_cut`). Read from #1019's results with no request asked.
No fresh set is read here: the verdict is the served route's GPU test
(`crates/server/tests/qwen4_locate_gpu.rs`) on its own fresh questions
(`qwen4_fresh_set.py --kinds logs`).
"""

import argparse
import json

import found_rules as R
import locate_found as F

ROUTES, FAMILY = ("shortlist/read", "shortlist/fold"), "logs"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True, help="GitHub #1019's calibration configuration of the file")
    ap.add_argument("--results", required=True, help="its calibration results (`locate_found.py run`)")
    ap.add_argument("--chosen", required=True, help="the rules and cuts it chose (`locate_found.py calibrate`)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    plan, *_ = F.load_plan(F.read_json(args.config))
    results, chosen = F.read_json(args.results), F.read_json(args.chosen)["found"]
    out = {}
    for route in ROUTES:
        rule = chosen[f"{route}:{FAMILY}"]
        rows = [r for r in F.outcome_rows(results, plan, route, FAMILY, rule["step"], rule["candidate"])
                if not r.get("unanswered")]
        served = R.cut_figures(rows, R.FLAG_RATES[FAMILY])
        assert served["cut"] == rule["cut"], f"{route}: these rows give another cut than GitHub #1019 chose"
        out[f"{route}:{FAMILY}"] = {"candidate": rule["candidate"], "served": served, "keep_all": R.keep_all_figures(rows)}
    F.write_json(args.out, out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
