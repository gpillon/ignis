"""GitHub #854: per layer, the join wait and what is left of it if the branch's ranking and
placement (and the lookahead router) took no time, or the copy moved half the bytes."""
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
rounds = sorted([v for v in by.values() if len(v) > 1 and any('sampling' in k[2] for k in v)], key=lambda v: min(k[0] for k in v))[skip:]
def kind(n):
    for k in ['resolve_prefetch', 'resolve_demand', 'rank_lookahead', 'copy_jobs_timed', 'copy_jobs', 'router']:
        if k in n: return k
    return None
tot = collections.Counter(); waits = []
for r in rounds:
    r.sort()
    ks = [(s, e, kind(n)) for s, e, n in r]
    res = [k for k in ks if k[2] == 'resolve_demand']
    ranks = [k for k in ks if k[2] == 'rank_lookahead']
    places = [k for k in ks if k[2] == 'resolve_prefetch']
    copies = [k for k in ks if k[2] == 'copy_jobs']
    routers = [k for k in ks if k[2] == 'router']
    look = set()
    for rk in ranks:
        fork = max([x[0] for x in res if x[0] < rk[0]], default=None)
        if fork is None: continue
        for q in routers:
            if fork < q[0] < rk[0]: look.add(q)
    for i in range(1, len(res)):
        at = res[i][0]
        own = max([q for q in routers if q not in look and q[0] < at], key=lambda q: q[0], default=None)
        cp = max([c for c in copies if c[0] < at], key=lambda c: c[0], default=None)
        if own is None or cp is None: continue
        w = max(0, min(at, cp[1]) - own[1])
        prev = res[i - 1][0]
        rk = [x for x in ranks if prev < x[0] < at]; pl = [x for x in places if prev < x[0] < at]
        lq = [q for q in look if prev < q[0] < at]
        d = sum(x[1] - x[0] for x in rk + pl + lq)
        cdur = cp[1] - cp[0]
        tot['wait'] += w
        tot['wait_no_rank_place'] += max(0, w - d)
        tot['wait_half_copy'] += max(0, w - cdur / 2)
        tot['wait_no_copy'] += max(0, w - cdur)
        tot['layers_waiting'] += w > 2000
        tot['layers'] += 1
        waits.append(w)
for k in ['wait', 'wait_no_rank_place', 'wait_half_copy', 'wait_no_copy']:
    print(f"{k:22s} {tot[k] / tokens / 1e6:.3f} ms a token")
print(f"layers waiting > 2 us: {tot['layers_waiting']} of {tot['layers']} ({100 * tot['layers_waiting'] / tot['layers']:.0f}%)")
waits.sort(); n = len(waits)
print('wait per layer us: p50 %.1f p90 %.1f p99 %.1f max %.1f' % (waits[n // 2] / 1e3, waits[int(n * .9)] / 1e3, waits[int(n * .99)] / 1e3, waits[-1] / 1e3))
