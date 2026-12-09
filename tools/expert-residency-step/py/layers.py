"""GitHub #860: a traced decode round per layer -- the branch's parts and gaps, the wait, and what-ifs.

usage: python -I layers.py <capture_cuda_gpu_trace.csv> <skip rounds> <tokens>
Per layer L (with a lookahead): fork = L's resolve end; the branch's lookahead router, ranking,
placement and copy; the next resolve's start and the main path's router end before it.
What-ifs (each layer's wait shortened by the time removed ahead of the copy, the rest unmoved):
  rank_fast   the ranking at R us        place_fast  the placement at P us
  both        both                       join_split  the resolve off the wait (P3: it waits for the
                                                     placement only, its demand copy for the copy)
  all         both + join_split
"""
import csv, sys, collections, statistics
path, skip, tokens = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
R_US = float(sys.argv[4]) if len(sys.argv) > 4 else 1.5
P_US = float(sys.argv[5]) if len(sys.argv) > 5 else 4.0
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
def kind(n):
    for k in ['resolve_prefetch', 'resolve_demand', 'rank_lookahead', 'copy_jobs_timed', 'copy_jobs', 'router', 'experts_decode']:
        if k in n: return k
    return None
tot = collections.Counter(); dur = collections.defaultdict(list); gaps = collections.defaultdict(list)
for r in rounds:
    r.sort()
    ks = [(s, e, kind(n)) for s, e, n in r]
    res = [k for k in ks if k[2] == 'resolve_demand']
    ranks = [k for k in ks if k[2] == 'rank_lookahead']
    places = [k for k in ks if k[2] == 'resolve_prefetch']
    copies = [k for k in ks if k[2] == 'copy_jobs']
    timed = [k for k in ks if k[2] == 'copy_jobs_timed']
    routers = [k for k in ks if k[2] == 'router']
    look = set()
    for rk in ranks:
        fork = max([x[0] for x in res if x[0] < rk[0]], default=None)
        if fork is None: continue
        for q in routers:
            if fork < q[0] < rk[0]: look.add(q)
    for i in range(len(res) - 1):
        a, b = res[i], res[i + 1]
        rk = [x for x in ranks if a[0] < x[0] < b[0]]
        pl = [x for x in places if a[0] < x[0] < b[0]]
        cp = [x for x in copies if a[0] < x[0] < b[0]]
        lq = [q for q in look if a[0] < q[0] < b[0]]
        own = [q for q in routers if q not in look and a[0] < q[0] < b[0]]
        tm = [x for x in timed if a[0] < x[0] < b[0]]
        if not (rk and pl and cp and lq and own): continue
        rk, pl, cp, lq, own = rk[0], pl[0], cp[-1], lq[0], own[-1]
        w = max(0, min(b[0], cp[1]) - own[1])
        dur['resolve'].append(a[1] - a[0]); dur['rank'].append(rk[1] - rk[0]); dur['place'].append(pl[1] - pl[0])
        dur['copy'].append(cp[1] - cp[0]); dur['lrouter'].append(lq[1] - lq[0])
        dur['demand'].append(sum(x[1] - x[0] for x in tm))
        gaps['fork->lrouter'].append(lq[0] - a[1]); gaps['lrouter->rank'].append(rk[0] - lq[1])
        gaps['rank->place'].append(pl[0] - rk[1]); gaps['place->copy'].append(cp[0] - pl[1])
        gaps['copy end->next resolve'].append(b[0] - cp[1]); gaps['router end->next resolve'].append(b[0] - own[1])
        gaps['fork->copy start'].append(cp[0] - a[1]); gaps['fork->own router end'].append(own[1] - a[1])
        tm_end = max([x[1] for x in tm], default=a[1])
        gaps['demand end->copy start'].append(cp[0] - tm_end)
        saved_rank = max(0, (rk[1] - rk[0]) - R_US * 1000); saved_place = max(0, (pl[1] - pl[0]) - P_US * 1000)
        nres = b[1] - b[0]
        tot['wait'] += w
        tot['rank_fast'] += max(0, w - saved_rank)
        tot['place_fast'] += max(0, w - saved_place)
        tot['both'] += max(0, w - saved_rank - saved_place)
        tot['join_split'] += max(0, w - nres)
        tot['all'] += max(0, w - saved_rank - saved_place - nres)
        tot['no_prefix'] += max(0, w - (rk[1] - rk[0]) - (pl[1] - pl[0]) - (lq[1] - lq[0]))
        tot['layers'] += 1; tot['waiting'] += w > 2000
        dur['wait'].append(w)
print(f"{len(rounds)} rounds, {tot['layers']} layers with a lookahead, {100 * tot['waiting'] / max(1, tot['layers']):.0f}% wait > 2 us")
for k in ['wait', 'rank_fast', 'place_fast', 'both', 'join_split', 'all', 'no_prefix']:
    print(f"  {k:12s} {tot[k] / tokens / 1e6:.3f} ms a token")
def q(v):
    v = sorted(v); n = len(v)
    return f"mean {statistics.mean(v)/1e3:6.1f}  p10 {v[n//10]/1e3:6.1f}  p50 {v[n//2]/1e3:6.1f}  p90 {v[int(n*.9)]/1e3:6.1f}  max {v[-1]/1e3:6.1f} us"
print("durations per layer:")
for k, v in dur.items(): print(f"  {k:26s} {q(v)}")
print("gaps per layer:")
for k, v in gaps.items(): print(f"  {k:26s} {q(v)}")
