"""GitHub #854: device time a token by kernel name across traced runs (after the warm-up rounds)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I puts no script directory on the path
from common import load
runs = {name: load(os.path.join(sys.argv[1], name)) for name in sys.argv[2:]}
keys = sorted({k for r, _ in runs.values() for k in r}, key=lambda k: -max(r.get(k, 0) for r, _ in runs.values()))
print("rounds:", {n: c for n, (_, c) in runs.items()})
print(f"{'kernel':60s} " + " ".join(f"{n[:14]:>14s}" for n in runs))
for k in keys[:40]:
    print(f"{k:60s} " + " ".join(f"{r.get(k, 0):14.4f}" for r, _ in runs.values()))
print(f"{'TOTAL':60s} " + " ".join(f"{sum(r.values()):14.4f}" for r, _ in runs.values()))
