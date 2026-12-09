"""GitHub #854: the step's budget a token, traced arm X against the traced C of the same count and start.
On-path kernels = every kernel but the branch's (prefetch copy, placement, ranking, lookahead router) and the
n-gram gate's spin (gate_slice). usage: python -I budget.py <leg dir> <count> <start>"""
import os, re, sys, importlib.util
spec = importlib.util.spec_from_file_location("bk", os.path.join(os.path.dirname(__file__), "bykernel.py"))
root, n, s = sys.argv[1], sys.argv[2], sys.argv[3]
sys.argv = [sys.argv[0], root]  # bykernel's module body reads argv
src = open(os.path.join(os.path.dirname(__file__), "bykernel.py")).read().split("runs = {")[0]
ns = {}; exec(src, ns); load = ns["load"]
def parts(d):
    out = {}
    for line in open(os.path.join(d, "step-parts.md"), encoding="utf-8"):
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) >= 3 and re.match(r"^[0-9.]+$", c[2]): out[c[0]] = float(c[2])
    return out
BRANCH = ["copy_jobs", "resolve_prefetch", "rank_lookahead"]
def onpath(arm):
    d = os.path.join(root, f"{arm}-n{n}-s{s}-traced")
    k, _ = load(d); p = parts(d) if os.path.exists(os.path.join(d, "step-parts.md")) else {}
    look = p.get("the lookahead's router", 0.0)
    on = sum(v for kk, v in k.items() if kk not in BRANCH + ["gate_slice"]) - look
    return k, p, on
kc, _, onc = onpath("C")
for arm in ["A", "B"]:
    k, p, on = onpath(arm)
    wait = p.get("the round waiting on the previous layer's prefetch copy", 0.0)
    res = k.get("resolve_demand_routed", 0) - kc.get("router_select_kernel", 0)
    dem = k.get("copy_jobs_timed", 0)
    other = on - onc - k.get("resolve_demand_routed", 0) + kc.get("router_select_kernel", 0) - dem
    print(f"{arm} n{n} s{s}: resolve net {res:.3f} | demand copy {dem:.3f} | other on-path kernels {other:+.3f} "
          f"| on-path kernels vs C {on - onc:.3f} | wait {wait:.3f} | total {on - onc + wait:.3f}")
