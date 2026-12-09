"""GitHub #860: the time a resolve ran beside the previous layer's still-running prefetch copy (the join split's
gain, before the resolve's own lengthening), ms a token.  usage: python -I hidden.py <csv> <skip rounds> <tokens>"""
import csv, sys, collections
path, skip, tokens = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
by = collections.defaultdict(list)
with open(path, newline='') as f:
    for x in csv.DictReader(f):
        n = x['Name']
        if n.startswith('['): continue
        s = int(x['Start (ns)']); d = int(x['Duration (ns)'])
        if d == 0: continue
        by[int(x['CorrId'])].append((s, s + d, n))
rounds = sorted([v for v in by.values() if len(v) > 1 and any('sampling' in k[2] for k in v)],
                key=lambda v: min(k[0] for k in v))[skip:]
hidden = 0; beside = 0; total = 0
for r in rounds:
    res = sorted((s, e) for s, e, n in r if 'resolve_demand' in n)
    cps = sorted((s, e) for s, e, n in r if 'copy_jobs' in n and 'copy_jobs_timed' not in n)
    for s, e in res:
        prev = [c for c in cps if c[0] < s]
        if not prev: continue
        total += 1
        c = prev[-1]
        if c[1] > s:
            beside += 1
            hidden += min(c[1], e) - s
print(f"{len(rounds)} rounds; {beside}/{total} resolves start beside a running copy; hidden {hidden / 1e6 / tokens:.3f} ms a token")
