"""GitHub #1022: a second arm for Qwen4-35B-A3B's NVFP4 records, its cut
chosen on the calibration GitHub #1019 read.

    python tools/locate-sets/records_apart.py --config <#1019's cal.json> --results <#1019's results-cal.json> --out <chosen.json>

The arm (`found_rules.APART`): the shortlist's last step picks by the plain
labelled `choice`, and `found` is one minus the undetermined option's share
in the same `choice` asked once more under `hidden` over the same labelled
text. Both requests were asked of every calibration question of
`shortlist/read` by GitHub #1019 (its `pick` and `undetermined` candidates
read them), so the arm's rows are read from #1019's results with no request
asked, and its cut is chosen as #1019 chose every candidate's
(`found_rules.apart_cut`). No fresh set is read here: the verdict is the
served route's GPU test (`crates/server/tests/qwen4_locate_gpu.rs`) on its
own fresh questions (`qwen4_fresh_set.py --kinds records`).
"""

import argparse
import json

import found_rules as R
import locate_found as F

ROUTE, FAMILY = "shortlist/read", "records"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True, help="GitHub #1019's calibration configuration of the file")
    ap.add_argument("--results", required=True, help="its calibration results (`locate_found.py run`)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    plan, *_ = F.load_plan(F.read_json(args.config))
    results = F.read_json(args.results)
    plain = F.outcome_rows(results, plan, ROUTE, FAMILY, "plain", "pick")
    hidden = F.outcome_rows(results, plan, ROUTE, FAMILY, "plain", "undetermined")
    arm = R.apart_cut(R.apart_rows(plain, hidden), R.FLAG_RATES[FAMILY])
    # GitHub #1019's arm on the same rows, beside it: its pick and `found` both the hidden request's.
    served = R.apart_cut(R.apart_rows(hidden, hidden), R.FLAG_RATES[FAMILY])
    out = {"route": f"{ROUTE}:{FAMILY}", "candidate": R.APART, "arm": arm, "undetermined": served}
    F.write_json(args.out, out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
