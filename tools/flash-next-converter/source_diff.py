"""Which tensors of a checkpoint are not the bytes of the checkpoint it was derived from, on the CPU.

An abliteration states the tensors it changes: the four projections that write to the residual stream, in a range
of layers. Before the GPU pass this reads every tensor of both checkpoints at their pinned revisions and compares
the bytes: a changed tensor outside what was stated stops the work (GitHub #962).

    python source_diff.py --derived qwen4-35b-a3b-abliterated --base qwen4-35b-a3b --layers 3-31 --state <dir>

Nothing is kept but `<dir>/tensors.jsonl` (one line per compared tensor: a run that stopped goes on from it) and
`<dir>/report.json`. Exit 0 when every difference is a stated one, 3 when one is not.

A file of either revision that somebody downloaded (`--derived-dir`, `--base-dir`) is read in place of the
download once it is whole, its size and SHA-256 the hub's. `--only <file>` compares the tensors of one file of
the checkpoint and writes no report, so that the two downloaded copies of it can go before the next one comes.
"""
import argparse
import hashlib
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

LAYER = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.+)$")
# the projections that write to the residual stream, by the name the checkpoint gives each inside a layer
KINDS = {"self_attn.o_proj.weight": "attention output", "linear_attn.out_proj.weight": "GDN output",
         "mlp.shared_expert.down_proj.weight": "shared expert down", "mlp.experts.down_proj": "routed experts down"}


def place(name):
    """(layer, kind) of a tensor an abliteration may change, or None for any other tensor."""
    m = LAYER.match(name)
    return (int(m.group(1)), KINDS[m.group(2)]) if m and m.group(2) in KINDS else None


def judge(changed, layers, names):
    """What a set of changed tensors says against the stated one: the layers changed by kind, the changed tensors
    outside the stated kinds and layers (`other`), and the stated tensors that did not change (`unchanged`)."""
    by_kind, other = {kind: [] for kind in KINDS.values()}, []
    for name in sorted(changed):
        at = place(name)
        if at and at[0] in layers:
            by_kind[at[1]].append(at[0])
        else:
            other.append(name)
    stated = {n for n in names if (at := place(n)) and at[0] in layers}
    return {"by_kind": {kind: sorted(found) for kind, found in by_kind.items()}, "other": other,
            "unchanged": sorted(stated - set(changed))}


def frontend_differences(derived, base, read_derived, read_base):
    """The frontend files of `derived` that are not `base`'s bytes, each read from where its checkpoint keeps it."""
    import checkpoint
    return [name for name in checkpoint.FRONTEND
            if read_derived(derived.source(name)) != read_base(base.source(name))]


def raw(tensor):
    """A tensor's bytes, whatever its type: a comparison of values would call two NaNs different."""
    import torch
    return tensor.reshape(-1).view(torch.uint8)


def layer_range(text):
    first, last = text.split("-")
    return range(int(first), int(last) + 1)


def main():
    import torch
    import checkpoint
    import fetch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--derived", required=True, choices=sorted(checkpoint.CHECKPOINTS))
    ap.add_argument("--base", required=True, choices=sorted(checkpoint.CHECKPOINTS))
    ap.add_argument("--layers", required=True, type=layer_range, help="the layers stated as changed, from 0: 3-31")
    ap.add_argument("--state", required=True, help="the directory of the run's two small files and the header caches")
    ap.add_argument("--base-dir", default=None, help="files of the base's revision somebody downloaded")
    ap.add_argument("--derived-dir", default=None, help="files of the derived checkpoint's revision somebody downloaded")
    ap.add_argument("--only", default=None, help="one file of the checkpoint: compare its tensors and write no report")
    ap.add_argument("--tensors", type=int, default=3, help="tensors compared at once")
    a = ap.parse_args()
    derived, base = checkpoint.CHECKPOINTS[a.derived], checkpoint.CHECKPOINTS[a.base]
    os.makedirs(a.state, exist_ok=True)
    theirs = fetch.Source(os.path.join(a.state, "derived"), derived.repo, derived.revision, weights_dir=a.derived_dir)
    ours = fetch.Source(os.path.join(a.state, "base"), base.repo, base.revision, weights_dir=a.base_dir)
    if theirs.index != ours.index:
        sys.exit("the two checkpoints do not store the same tensors in the same files")
    names = sorted(theirs.index, key=lambda n: (theirs.index[n], theirs.meta(n)["data_offsets"][0]))
    for name in names:
        if theirs.meta(name) != ours.meta(name):
            sys.exit(f"{name}: {theirs.meta(name)} against the base's {ours.meta(name)}")

    done_path, done = os.path.join(a.state, "tensors.jsonl"), {}
    if os.path.exists(done_path):
        with open(done_path, encoding="utf-8") as f:
            done = {row["name"]: row for row in map(json.loads, f)}
    total, seen = sum(theirs.size(n) for n in names), sum(theirs.size(n) for n in done)

    def compare(name):
        with ThreadPoolExecutor(2) as both:
            mine, his = both.submit(ours.get, name), both.submit(theirs.get, name)
            mine, his = raw(mine.result()), raw(his.result())
        row = {"name": name, "bytes": his.numel(), "equal": torch.equal(mine, his)}
        if not row["equal"]:
            row["sha256"] = hashlib.sha256(his.numpy()).hexdigest()
        return row

    if a.only and a.only not in theirs.headers:
        sys.exit(f"{a.only} is no file of the checkpoint")
    todo = [n for n in names if n not in done and a.only in (None, theirs.index[n])]
    with open(done_path, "a", encoding="utf-8") as log, ThreadPoolExecutor(a.tensors) as pool:
        for row in pool.map(compare, todo):
            done[row["name"]] = row
            log.write(json.dumps(row) + "\n")
            log.flush()
            seen += row["bytes"]
            if not row["equal"] or row["bytes"] > 1 << 28:
                print(f"{seen / total:6.1%}  {'equal  ' if row['equal'] else 'CHANGED'}  {row['name']}", flush=True)

    if a.only:
        return
    changed = [n for n in names if not done[n]["equal"]]
    report = judge(changed, a.layers, names)
    report.update(derived=f"{derived.repo}@{derived.revision}", base=f"{base.repo}@{base.revision}",
                  tensors=len(names), changed=len(changed), bytes=total,
                  changed_bytes=sum(done[n]["bytes"] for n in changed),
                  frontend=frontend_differences(derived, base, theirs.file_bytes, ours.file_bytes))
    with open(os.path.join(a.state, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "unchanged"} | {"unchanged": len(report["unchanged"])}))
    sys.exit(3 if report["other"] or report["frontend"] else 0)


if __name__ == "__main__":
    main()
