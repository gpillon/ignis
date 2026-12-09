"""GitHub #854: summarize a leg's runs. usage: python -I summarize.py <leg dir>"""
import glob, json, os, re, statistics as st, sys, collections

root = sys.argv[1]


def metrics(path):
    out = collections.Counter()
    for line in open(path, encoding="utf-8"):
        if line.startswith("#"):
            continue
        m = re.match(r'(ignis_expert_\w+)(\{[^}]*\})? ([0-9.eE+-]+)', line)
        if not m:
            continue
        name, labels, v = m.group(1), m.group(2) or "", float(m.group(3))
        if 'phase="prefill"' in labels:
            continue
        if name == "ignis_expert_cache_slots":
            continue
        out[name] += v
    return out


runs = collections.defaultdict(list)  # (arm, n) -> list of (start, ms, deltas per token)
for d in sorted(glob.glob(os.path.join(root, "*"))):
    base = os.path.basename(d)
    if "traced" in base or not os.path.isdir(d):
        continue
    arm, start = base.rsplit("-s", 1)
    for f in sorted(glob.glob(os.path.join(d, "drive-n*-*.json"))):
        n, p = re.search(r"drive-n(\d+)-(\d+)\.json", f).groups()
        s = json.load(open(f))["summary"]
        b = metrics(os.path.join(d, f"metrics-n{n}-{p}-before.txt"))
        a = metrics(os.path.join(d, f"metrics-n{n}-{p}-after.txt"))
        delta = {k: (a[k] - b[k]) / s["tokens"] for k in a}
        runs[(arm, int(n))].append((start, s["ms_a_token"], delta))

print("## untraced: ms a token (window), per start the mean of its passes; counters a token")
for (arm, n), rows in sorted(runs.items()):
    by_start = collections.defaultdict(list)
    for start, ms, delta in rows:
        by_start[start].append((ms, delta))
    means = {s: st.mean(m for m, _ in v) for s, v in by_start.items()}
    allm = list(means.values())
    mean = st.mean(allm)
    spread = (max(allm) - min(allm)) / mean * 100 if len(allm) > 1 else 0
    deltas = [d for _, _, d in rows]
    def avg(k):
        return st.mean(d.get(k, 0) for d in deltas)
    print(f"{arm} n={n}: {mean:.3f} ms/token (starts {', '.join(f'{v:.3f}' for v in allm)}; spread {spread:.1f}%), "
          f"{1000 / mean * 1:.1f} tok/s | stall {avg('ignis_expert_residency_stall_seconds_total') * 1000:.3f} ms, "
          f"misses {avg('ignis_expert_cache_misses_total'):.2f}, hits {avg('ignis_expert_cache_hits_total'):.1f}, "
          f"pf issued {avg('ignis_expert_prefetches_issued_total'):.2f}, used {avg('ignis_expert_prefetches_used_total'):.2f}, "
          f"MB moved {avg('ignis_expert_bytes_moved_total') / 1e6:.2f}")

print("\n## traced parts (ms a token)")
rows = collections.defaultdict(dict)
for f in sorted(glob.glob(os.path.join(root, "*traced", "step-parts.md"))):
    name = os.path.basename(os.path.dirname(f))
    for line in open(f, encoding="utf-8"):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 3 and re.match(r"^[0-9.]+$", cells[2] or "x"):
            rows[cells[0]][name] = (cells[2], cells[3] if len(cells) > 3 else "")
names = sorted({n for r in rows.values() for n in r})
print("| part | " + " | ".join(names) + " |")
for part, r in rows.items():
    print(f"| {part[:60]} | " + " | ".join(f"{r.get(n, ('', ''))[0]}/{r.get(n, ('', ''))[1]}" for n in names) + " |")
