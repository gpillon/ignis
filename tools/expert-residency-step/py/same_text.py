"""GitHub #860: arm A's texts against arm C's, pass by pass (same build, same start order).

usage: python -I same_text.py <leg dir>   (after/A-s1, after/C-s1, ...)
"""
import glob, json, os, sys
root = sys.argv[1]
for s in ("1", "2"):
    for f in sorted(glob.glob(os.path.join(root, f"A-s{s}", "drive-*.json"))):
        g = os.path.join(root, f"C-s{s}", os.path.basename(f))
        if not os.path.exists(g):
            continue
        a, c = json.load(open(f))["texts"], json.load(open(g))["texts"]
        same = [x == y for x, y in zip(a, c)]
        first = [next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y))) for x, y in zip(a, c)]
        print(f"s{s} {os.path.basename(f)}: {sum(same)}/{len(same)} identical; first difference at chars {first} of {[len(x) for x in a]}")
