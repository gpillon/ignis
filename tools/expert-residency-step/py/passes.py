"""GitHub #854: per pass ms a token and counters a token, untraced and traced."""
import glob, json, os, re, sys, collections
sys.path.insert(0, os.path.dirname(__file__))
root = sys.argv[1]
def metrics(path):
    out = collections.Counter()
    for line in open(path, encoding="utf-8"):
        m = re.match(r'(ignis_expert_\w+)(\{[^}]*\})? ([0-9.eE+-]+)', line)
        if not m or 'phase="prefill"' in (m.group(2) or "") or m.group(1) == "ignis_expert_cache_slots": continue
        out[m.group(1)] += float(m.group(3))
    return out
for d in sorted(glob.glob(os.path.join(root, "*"))):
    if not os.path.isdir(d): continue
    for f in sorted(glob.glob(os.path.join(d, "drive-n*-*.json"))):
        n, p = re.search(r"drive-n(\d+)-(\d+)\.json", f).groups()
        s = json.load(open(f))["summary"]
        b = metrics(os.path.join(d, f"metrics-n{n}-{p}-before.txt")); a = metrics(os.path.join(d, f"metrics-n{n}-{p}-after.txt"))
        t = s["tokens"]
        g = lambda k: (a[k] - b[k]) / t
        print(f"{os.path.basename(d):18s} n{n} p{p}: {s['ms_a_token']:.3f} ms | stall {g('ignis_expert_residency_stall_seconds_total')*1e3:.3f} ms, misses {g('ignis_expert_cache_misses_total'):.2f}, pf {g('ignis_expert_prefetches_issued_total'):.1f}/{g('ignis_expert_prefetches_used_total'):.1f}, MB {g('ignis_expert_bytes_moved_total')/1e6:.2f}")
