"""GitHub #854: what the step's scripts share. load(d): device time a token by kernel name over a traced leg's starts
in `d` (after the warm-up rounds), and the rounds counted."""
import collections, csv, glob, json, os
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
