"""Download the published NVFP4 checkpoint of Qwen4-35B-A3B at its pinned revision, its listing read first (GitHub #845).

The hub's listing of the repository at the revision comes before anything else: a file in it that is not one of the
kinds this checkpoint publishes stops the run before a byte is downloaded, and so does a shard count that is not
eleven. Only the safetensors shards and the JSON files at the root are downloaded, each from the pinned revision,
never the Python files; each shard is held to the SHA-256 of its LFS object in the listing. No token is sent: the
repository is public. A file already there with its listed size and SHA-256 is kept.

Last, `ignis-source.json` is written beside them: the repository, the revision, and each file's bytes and SHA-256,
which the converter reads (`ignis-artifact-experts convert`).

Usage: python -I fetch.py --dest DIR [--list-only]

Standard library only; run it with `-I`, from outside DIR.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import urllib.request

REPOSITORY = "RadixArk/Qwen4-35B-A3B-NVFP4"
REVISION = "7d83fac3c8f038eebf69d6373e332853fb5001a7"
SHARDS = 11
HUB = "https://huggingface.co"
SOURCE = "ignis-source.json"
AGENT = "ignis-fetch"

SHARD = re.compile(r"^model-(\d{5})-of-(\d{5})\.safetensors$")
# What the repository publishes besides the shards: none of it is downloaded but the JSON at the root.
OTHER = [
    re.compile(r"^[A-Za-z0-9_.-]+\.json$"),
    re.compile(r"^[A-Za-z0-9_-]+\.py$"),
    re.compile(r"^README[A-Za-z0-9_-]*\.md$"),
    re.compile(r"^\.gitattributes$"),
    re.compile(r"^tiktoken\.model$"),
    re.compile(r"^tokenizer-compat/(chat_template\.jinja|merges\.txt|tokenizer\.json|tokenizer_config\.json|vocab\.json)$"),
]


class Refused(Exception):
    """The listing is not the checkpoint's, or a file is not what it lists."""


def plan(entries):
    """The files to download from the listing `entries` (the hub's tree API answer), each `(path, bytes, sha256)`
    with `sha256` the LFS object's for a shard and `None` for a JSON file. Refuses anything unexpected by name."""
    shards, files = [], []
    for entry in entries:
        kind, path = entry.get("type"), entry.get("path", "")
        if kind == "directory" and path == "tokenizer-compat":
            continue
        if kind != "file":
            raise Refused(f"{path} is a {kind}, which the checkpoint does not publish")
        match = SHARD.match(path)
        if match:
            oid = (entry.get("lfs") or {}).get("oid", "")
            if int(match.group(2)) != SHARDS or not re.fullmatch(r"[0-9a-f]{64}", oid):
                raise Refused(f"{path} is not one of {SHARDS} shards with an LFS SHA-256")
            shards.append((path, int(entry["size"]), oid))
        elif any(pattern.match(path) for pattern in OTHER):
            if path.endswith(".json") and "/" not in path:
                files.append((path, int(entry["size"]), None))
        else:
            raise Refused(f"{path} is not a file the checkpoint publishes: stopped before any download")
    numbers = sorted(int(SHARD.match(path).group(1)) for path, _, _ in shards)
    if numbers != list(range(1, SHARDS + 1)):
        raise Refused(f"the listing has shards {numbers}, not 1 to {SHARDS}")
    if not any(path == "model.safetensors.index.json" for path, _, _ in files):
        raise Refused("the listing has no model.safetensors.index.json")
    return sorted(shards) + sorted(files)


def url(path, what="resolve"):
    """The pinned revision's URL of `path`."""
    if what == "tree":
        return f"{HUB}/api/models/{REPOSITORY}/tree/{REVISION}?recursive=true"
    return f"{HUB}/{REPOSITORY}/resolve/{REVISION}/{path}"


def get(address):
    return urllib.request.urlopen(urllib.request.Request(address, headers={"User-Agent": AGENT}), timeout=60)


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(dest, entries, opener=get, say=print):
    """Download the files `entries` lists into `dest` and write the source record. Returns it."""
    os.makedirs(dest, exist_ok=True)
    record = {"repository": REPOSITORY, "revision": REVISION, "files": {}}
    for path, size, oid in plan(entries):
        target = os.path.join(dest, path)
        if not (os.path.exists(target) and os.path.getsize(target) == size and (oid is None or sha256_of(target) == oid)):
            partial = target + ".partial"
            say(f"get {path} ({size} bytes)")
            with opener(url(path)) as answer, open(partial, "wb") as out:
                for chunk in iter(lambda: answer.read(8 << 20), b""):
                    out.write(chunk)
            os.replace(partial, target)
        digest, got = sha256_of(target), os.path.getsize(target)
        if got != size or (oid is not None and digest != oid):
            raise Refused(f"{path} is {got} bytes of SHA-256 {digest}; the listing says {size} bytes of {oid}")
        record["files"][path] = {"bytes": size, "sha256": digest}
        say(f"{path}: {size} bytes, SHA-256 {digest}")
    with open(os.path.join(dest, SOURCE), "w", encoding="utf-8", newline="\n") as f:
        json.dump(record, f, indent=1)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dest", required=True)
    parser.add_argument("--list-only", action="store_true", help="read and check the listing, download nothing")
    args = parser.parse_args(argv)
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(key, None)
    with get(url("", "tree")) as answer:
        entries = json.load(answer)
    try:
        files = plan(entries)
        if args.list_only:
            for path, size, oid in files:
                print(path, size, oid or "")
            return 0
        fetch(args.dest, entries)
    except Refused as refused:
        print(f"refused: {refused}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
