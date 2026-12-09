"""GitHub #854: device time a token by kernel name across traced runs (after the warm-up rounds)."""
import csv, json, sys, collections, os, glob
def load(d):
    t = sum(json.load(open(f))["summary"]["tokens"] for f in glob.glob(os.path.join(d, "drive-*.json")))
    w = json.load(open(os.path.join(d, "warm.json")))["usage"]["completion_tokens"]
    by = collections.defaultdict(list)
    with open(os.path.join(d, "capture_cuda_gpu_trace.csv"), newline='') as f:
        for x in csv.DictReader(f):
            if x['Name'].startswith('['): continue
            by[int(x['CorrId'])].append((int(x['Start (ns)']), int(x['Duration (ns)']), x['Name']))
    rounds = sorted([v for v in by.values() if len(v) > 1 and any('sampling' in k[2] for k in v)], key=lambda v: min(k[0] for k in v))[w:]
    tot = collections.Counter()
    for r in rounds:
        for s, d_, n in r: tot[n.replace("<unnamed>::", "").replace("void ", "").split("(")[0].split("<")[0].split("::")[-1][:60]] += d_
    return {k: v / t / 1e6 for k, v in tot.items()}, len(rounds)
runs = {name: load(os.path.join(sys.argv[1], name)) for name in sys.argv[2:]}
keys = sorted({k for r, _ in runs.values() for k in r}, key=lambda k: -max(r.get(k, 0) for r, _ in runs.values()))
print("rounds:", {n: c for n, (_, c) in runs.items()})
print(f"{'kernel':60s} " + " ".join(f"{n[:14]:>14s}" for n in runs))
for k in keys[:40]:
    print(f"{k:60s} " + " ".join(f"{r.get(k, 0):14.4f}" for r, _ in runs.values()))
print(f"{'TOTAL':60s} " + " ".join(f"{sum(r.values()):14.4f}" for r, _ in runs.values()))
