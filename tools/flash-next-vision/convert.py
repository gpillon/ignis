"""The vision companion container of Flash-Next and of Qwen4-35B-A3B (ADR 0087, docs/formats/flash-next-layout.md
§14).

    python tools/flash-next-vision/convert.py build --main <main .ninfer> --work <absent or empty dir>
                                                   --source <cache dir> [--weights-dir <dir>] [--out <companion>]
                                                   [--packer <exe>]
    python tools/flash-next-vision/convert.py fetch --source <cache dir> [--geometry <model>] [--weights-dir <dir>]

`build` is the one command, and the model is the one `--main` names. It reads the pinned revision's 333
`model.visual.*` tensors, one contiguous byte range of each file that holds any (Flash-Next's first shard; four of
Qwen4-35B-A3B's 33): the index and `config.json`, each such shard's header by HTTP range, then the ranges
themselves. No other byte of the checkpoint is read, and a whole file somebody downloaded to `--weights-dir`, held
to the hub's size and SHA-256, is read instead. The ranges are cached in `--source` (`visual.bin`, their record
`visual.json`) and held to their pin, the SHA-256 of all of them; a later run reads the cache and nothing from the
hub. The tower is encoded in Flash-Next's own recipe (GitHub #556, the owner's decision on #560's alarm): the 27B
served tower's objects under their names, at the model's widths, where the merger writes the text model's hidden
width (2,560 columns on Flash-Next, 2,048 on Qwen4-35B-A3B), every matrix W8G32_F16S and the norms, biases and
position table BF16 (`flash_next_objects`), through the 27B converter's routes and encoders
(`tools/27b-nvfp4-converter`, unchanged), into the work tree's one unit `vision/`; `converter.json` records the
source ranges, the pair with `--main` (its whole-file SHA-256) and the tool's commit. Then the packer
(`ignis-artifact-pack --family flash-next-vision`) assembles the companion, pins it to `--main` and merges
the record into `<companion>.conversion.json`; the build reads the companion back against the bytes it
encoded and writes `<companion>.sha256`.

A second run gives the same bytes: the companion, its sidecar and its checksum. Nothing in the record
depends on the clock or on a local path (`converter.command` names `--main` and `--out` by file name and
the directories by placeholders), and the sidecar carries measured values only.

`fetch` fills the cache alone: the BF16 tower, for anything that compares against it.

Exit status: 0 done, 2 refused (nothing written to `--work` or `--out`), 1 the packer failed.
"""
import argparse
import dataclasses
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RECIPE_TOOL = os.path.join(REPO_ROOT, "tools", "27b-nvfp4-converter")
sys.path.insert(1, RECIPE_TOOL)
sys.path.append(os.path.join(REPO_ROOT, "tools", "flash-next-converter"))     # last: its modules' names are theirs too

import torch  # noqa: E402

import container  # noqa: E402  (the 27B NVFP4 converter's modules, flat files)
import encode  # noqa: E402
import inventory  # noqa: E402
import recipe  # noqa: E402
import work  # noqa: E402
from local_files import LocalFiles  # noqa: E402  (the Flash-Next converter's)

PREFIX = "model.visual."
SCHEMA = "flash-next-vision-converter-v1"
PART = 32 << 20
WORKERS = 8
DTYPE = {"BF16": torch.bfloat16}
WORD = {"BF16": 2}
# A tower's recipe: Flash-Next's own (every matrix W8, `flash_next_objects`), or the 27B's grouped one (its
# inventory's formats: Q6 patch embedding, Q4 qkv and fc1, Q5 output and fc2, W8 merger), which
# `tower_check.py` reads the 27B's served tower by.
FLASH_NEXT_W8, GROUPED_27B = "flash-next-w8", "27b-grouped"
RECIPE_OF = {FLASH_NEXT_W8: "Flash-Next's own: every matrix W8G32_F16S, the rest BF16; "
                            "tools/27b-nvfp4-converter's routes and encoders",
             GROUPED_27B: "the 27B tower's: tools/27b-nvfp4-converter's inventory, routes and encoders"}


@dataclasses.dataclass(frozen=True)
class Model:
    """A text model with a vision companion: its checkpoint, at the revision its main container is from, the
    companion's identity and its name beside the main container (`ignis_artifact::flash_next::vision::Companion`)."""
    repo: str
    revision: str
    identity: dict
    file_name: str


FLASH_NEXT, QWEN4_35B_A3B = "qwen3.8-flash-next", "qwen4-35b-a3b"
MODELS = {
    FLASH_NEXT: Model("Qwen/Qwen3.8-Flash-Next", "de4b8e4d43b917e7706784d8bb445c9af86a3540",
                      {"model_id": "qwen3.8-flash-next-vision", "weights_id": "vision-w8-bf16-de4b8e4"},
                      "qwen3_8_flash_next_vision-v2.ninfer"),
    QWEN4_35B_A3B: Model("Qwen/Qwen4-35B-A3B", "849378c8db0d4537b7c6731738147378729d8920",
                         {"model_id": "qwen4-35b-a3b-vision", "weights_id": "vision-w8-bf16-849378c"},
                         "qwen4_35b_a3b_vision-v2.ninfer"),
}
REPO, REVISION = MODELS[FLASH_NEXT].repo, MODELS[FLASH_NEXT].revision


@dataclasses.dataclass(frozen=True)
class Tower:
    """A tower's widths (the packer's `--geometry`), its recipe and, for a real one, the pin of its source
    ranges: the one shard that holds them where there is one, their bytes and their SHA-256."""
    name: str
    hidden: int
    intermediate: int
    patch_size: int
    positions: int
    out_hidden: int
    shard: str = None
    span_bytes: int = None
    span_sha256: str = None
    recipe: str = FLASH_NEXT_W8

    def config(self):
        """The `vision_config` members the checkpoint must state."""
        return {"depth": inventory.VISION_LAYERS, "hidden_size": self.hidden, "intermediate_size": self.intermediate,
                "in_channels": 3, "patch_size": self.patch_size, "temporal_patch_size": 2, "spatial_merge_size": 2,
                "num_position_embeddings": self.positions, "out_hidden_size": self.out_hidden}

    def geometry(self):
        """The 27B converter's geometry with this tower: its routes, and under the 27B's recipe its objects."""
        return dataclasses.replace(inventory.Geometry.qwen3_8_27b(), name=self.name, hidden=self.out_hidden,
                                   vision_hidden=self.hidden, vision_intermediate=self.intermediate,
                                   vision_patch_size=self.patch_size, vision_positions=self.positions)


GEOMETRIES = {
    FLASH_NEXT: Tower(FLASH_NEXT, 1152, 4304, 16, 48 * 48, 2560,
                      shard="model-00001-of-00131.safetensors", span_bytes=897_862_112,
                      span_sha256="665127beaa6d168ab9ff4e22c6c3df3ea012bf0097550e6fb52d0a84103d4eb0"),
    QWEN4_35B_A3B: Tower(QWEN4_35B_A3B, 1152, 4304, 16, 48 * 48, 2048, span_bytes=893_142_496,
                         span_sha256="f4a49a203a1bb0ae01a6ed1a23f151b533f19787a7c7c3f0ba4d7e7e38d9b964"),
    "fixture": Tower("fixture", 32, 64, 4, 4 * 4, 64),
}


class Refused(Exception):
    """A check failed before anything was written to the work tree or the companion."""


def log(message):
    print(message, flush=True)


# ---------------------------------------------------------------------------------------------- the hub
class HttpHub:
    """The checkpoint's files at one revision on the Hugging Face hub: small files whole, shards by range."""

    def __init__(self, repo=REPO, revision=REVISION):
        import httpx
        self.base = f"https://huggingface.co/{repo}/resolve/{revision}/"
        self.client = httpx.Client(timeout=120, follow_redirects=True)

    def _get(self, name, headers, want):
        last = None
        for attempt in range(8):
            try:
                r = self.client.get(self.base + name, headers=headers)
                if r.status_code in (200, 206) and (want is None or len(r.content) == want):
                    return r.content
                last = IOError(f"{name}: status {r.status_code}, {len(r.content)} bytes")
            except Exception as e:  # network errors of any kind: retry with backoff
                last = e
            time.sleep(2 + 3 * attempt)
        raise IOError(f"{name}: {last!r}")

    def file(self, name):
        return self._get(name, {}, None)

    def range(self, name, start, end):
        return self._get(name, {"Range": f"bytes={start}-{end - 1}"}, end - start)

    def stated(self, name):
        """The size and SHA-256 the hub gives for a file of the revision."""
        h = self.client.head(self.base + name, follow_redirects=False).headers
        return int(h["x-linked-size"]), h["x-linked-etag"].strip('"')


class Downloaded:
    """`hub`'s files, a whole one that somebody downloaded to `folder` read from there."""

    def __init__(self, hub, folder):
        self.hub, self.local = hub, LocalFiles(folder, hub.stated, log)

    def file(self, name):
        return self.hub.file(name)

    def range(self, name, start, end):
        path = self.local.path(name)
        if path is None:
            return self.hub.range(name, start, end)
        with open(path, "rb") as f:
            f.seek(start)
            return f.read(end - start)


# ---------------------------------------------------------------------------------------------- the tower
def tower_objects(tower):
    """The companion's objects, in container order, at `tower`'s widths and in its recipe's formats."""
    if tower.recipe == GROUPED_27B:
        return [o for o in inventory.objects(tower.geometry()) if o.unit == "vision"]
    return flash_next_objects(tower)


def flash_next_objects(tower):
    """Flash-Next's own tower: the 27B served tower's objects under the same names, the patch embedding, the
    27 blocks' attention input and output and MLP linears and the 2 x 2 merger's linears W8G32_F16S, the
    biases, norms and position table BF16 (`ignis_artifact::flash_next::vision::entries`)."""
    Obj, W8, BF16 = inventory.Obj, inventory.W8, inventory.BF16
    vh, vi, merged = tower.hidden, tower.intermediate, 4 * tower.hidden
    out = [Obj("vision/patch_embedding", W8, (vh, 3 * 2 * tower.patch_size ** 2)),
           Obj("vision/patch_embedding_bias", BF16, (vh,)),
           Obj("vision/position_embedding", BF16, (tower.positions, vh))]
    for b in range(inventory.VISION_LAYERS):
        p = f"vision/layers/{b}/"
        out += [Obj(p + "attention/qkv", W8, (3 * vh, vh)), Obj(p + "attention/qkv_bias", BF16, (3 * vh,)),
                Obj(p + "attention/output", W8, (vh, vh)), Obj(p + "attention/output_bias", BF16, (vh,)),
                Obj(p + "mlp/fc1", W8, (vi, vh)), Obj(p + "mlp/fc1_bias", BF16, (vi,)),
                Obj(p + "mlp/fc2", W8, (vh, vi)), Obj(p + "mlp/fc2_bias", BF16, (vh,))]
        out += [Obj(p + n, BF16, (vh,)) for n in ("norm1/weight", "norm1/bias", "norm2/weight", "norm2/bias")]
    out += [Obj("vision/merger/fc1", W8, (merged, merged)), Obj("vision/merger/fc1_bias", BF16, (merged,)),
            Obj("vision/merger/fc2", W8, (tower.out_hidden, merged)),
            Obj("vision/merger/fc2_bias", BF16, (tower.out_hidden,)),
            Obj("vision/merger/norm/weight", BF16, (vh,)), Obj("vision/merger/norm/bias", BF16, (vh,))]
    return out


def tower_routes(tower):
    """object name -> (source tensor, its shape in the checkpoint, the recipe's transform)."""
    g = tower.geometry()
    table = recipe.recipes(g)
    out = {}
    for o in tower_objects(tower):
        r = table[o.name]
        (name, rows), = r.parts
        if r.route != "official" or rows is not None:
            raise Refused(f"{o.name}: the 27B converter routes it {r.route}, not straight from one checkpoint tensor")
        shape = (g.vision_hidden, 3, 2, g.vision_patch_size, g.vision_patch_size) if r.transform == "flatten" else o.shape
        out[o.name] = (name, shape, r.transform)
    return out


def check_config(cfg, tower):
    """Refuses a checkpoint whose `vision_config` is not the tower's, naming the first member that differs."""
    vision = cfg.get("vision_config") or {}
    for key, want in tower.config().items():
        if vision.get(key) != want:
            raise Refused(f"config.json's vision_config.{key} is {vision.get(key)!r}, the {tower.name} tower's is {want}")


def locate(index, header_of, tower):
    """The visual tensors' ranges, `[(shard, start, end)]` in the shards' order, and `{tensor: (dtype, shape, start,
    end)}`, where a tensor's bytes are in the ranges one after another, refusing a set that is not the recipe's (a
    missing, extra, mis-shaped or non-BF16 tensor), a tower outside its pinned shard or a range with another tensor
    inside it."""
    routes = tower_routes(tower)
    want = {name: shape for name, shape, _ in routes.values()}
    found = sorted(n for n in index if n.startswith(PREFIX))
    missing, extra = sorted(set(want) - set(found)), sorted(set(found) - set(want))
    if missing or extra:
        raise Refused("the checkpoint's visual tensors are not the tower's: "
                      + "; ".join([f"missing {n}" for n in missing] + [f"extra {n}" for n in extra]))
    shards = sorted({index[n] for n in found})
    if tower.shard is not None and shards != [tower.shard]:
        raise Refused(f"the visual tensors are in {', '.join(shards)}, the pin's are in {tower.shard}")
    spans, tensors = [], {}
    for shard in shards:
        lo, hi, inside = span(shard, header_of, [n for n in found if index[n] == shard], want, tower)
        at = sum(end - start for _, start, end in spans)
        spans.append((shard, lo, hi))
        tensors.update({name: (dtype, shape, at + start - lo, at + end - lo)
                        for name, (dtype, shape, start, end) in inside.items()})
    total = sum(end - start for _, start, end in spans)
    if tower.span_bytes is not None and total != tower.span_bytes:
        raise Refused(f"the visual range of {', '.join(shards)} is {total} bytes, the pin's {tower.span_bytes}")
    return spans, tensors


def span(shard, header_of, names, want, tower):
    """(start, end, {tensor: (dtype, shape, start, end)}) of one shard's visual tensors, at their bytes in it."""
    base, header = header_of(shard)
    tensors = {}
    for name in names:
        meta = header.get(name)
        if meta is None:
            raise Refused(f"{shard}'s header has no {name}, which the index puts there")
        if meta["dtype"] != "BF16":
            raise Refused(f"{name} is {meta['dtype']}, not BF16")
        if tuple(meta["shape"]) != tuple(want[name]):
            raise Refused(f"{name} is {list(meta['shape'])} in {shard}, the {tower.name} tower's is {list(want[name])}")
        start, end = meta["data_offsets"]
        tensors[name] = ("BF16", tuple(meta["shape"]), base + start, base + end)
    lo = min(t[2] for t in tensors.values())
    hi = max(t[3] for t in tensors.values())
    inside = [n for n, meta in header.items() if n not in tensors and base + meta["data_offsets"][0] < hi
              and base + meta["data_offsets"][1] > lo]
    if inside or sum(t[3] - t[2] for t in tensors.values()) != hi - lo:
        raise Refused(f"the visual tensors are not one contiguous range of {shard}: {', '.join(inside) or 'gaps'}")
    return lo, hi, tensors


def shard_header(hub, shard):
    """(the byte the shard's data starts at, its header without `__metadata__`), read by range."""
    n = int.from_bytes(hub.range(shard, 0, 8), "little")
    header = json.loads(hub.range(shard, 8, 8 + n))
    header.pop("__metadata__", None)
    return 8 + n, header


# ---------------------------------------------------------------------------------------------- the source cache
def fetch(hub, source, tower, repo=REPO, revision=REVISION):
    """The visual ranges as bytes, one after another, and their record, from the cache or (once) from the hub, held
    to the record and the pin. The cache is `visual.bin` and `visual.json` (the revision, the shards and their
    ranges, the SHA-256 of all of them and every tensor's place among them). `repo` and `revision` name the
    checkpoint `hub` reads: Flash-Next's pin by default; `tower_check.py` caches the 27B's tower the same way, as
    the bar its check sets."""
    os.makedirs(source, exist_ok=True)
    data_path, record_path = os.path.join(source, "visual.bin"), os.path.join(source, "visual.json")
    if os.path.isfile(record_path):
        record = json.load(open(record_path, encoding="utf-8"))
        if (record["repo"], record["revision"]) != (repo, revision):
            raise Refused(f"{record_path} caches {record['repo']}@{record['revision']}, not {repo}@{revision}")
        data = open(data_path, "rb").read() if os.path.isfile(data_path) else b""
        digest = hashlib.sha256(data).hexdigest()
        if len(data) != record["bytes"] or digest != record["sha256"]:
            raise Refused(f"{data_path} is {len(data)} bytes with sha256 {digest}; {record_path} records "
                          f"{record['bytes']} bytes with sha256 {record['sha256']}")
        check_config(record["config"], tower)
        routes = tower_routes(tower)
        want = {name: list(shape) for name, shape, _ in routes.values()}
        got = {name: t["shape"] for name, t in record["tensors"].items()}
        if got != want:
            raise Refused(f"{record_path} caches another tower than the {tower.name} one")
    else:
        cfg = json.loads(hub.file("config.json"))
        check_config(cfg, tower)
        index = json.loads(hub.file("model.safetensors.index.json"))["weight_map"]
        headers = {}

        def header_of(shard):
            headers[shard] = shard_header(hub, shard)
            return headers[shard]
        spans, tensors = locate(index, header_of, tower)
        parts = [(shard, a, min(a + PART, hi)) for shard, lo, hi in spans for a in range(lo, hi, PART)]
        with ThreadPoolExecutor(WORKERS) as pool:
            data = b"".join(pool.map(lambda p: hub.range(*p), parts))
        digest = hashlib.sha256(data).hexdigest()
        record = {"repo": repo, "revision": revision, **place(spans), "bytes": len(data), "sha256": digest,
                  "config": {"vision_config": cfg["vision_config"]},
                  "tensors": {name: {"dtype": t[0], "shape": list(t[1]), "start": t[2], "end": t[3]}
                              for name, t in sorted(tensors.items())}}
        with open(data_path + ".tmp", "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(data_path + ".tmp", data_path)
        work.write_json_atomic(record_path, record)
        log(f"fetched {len(data)} bytes of {', '.join(shard for shard, _, _ in spans)}: sha256 {digest}")
    if tower.span_sha256 is not None and record["sha256"] != tower.span_sha256:
        raise Refused(f"the visual range's sha256 is {record['sha256']}, the pin's {tower.span_sha256}")
    return data, record


def place(spans):
    """Where a tower's bytes are, as its record says it: its one range, or a range per file."""
    files = [{"file": shard, "offset": lo, "bytes": hi - lo} for shard, lo, hi in spans]
    return {"file": files[0]["file"], "offset": files[0]["offset"]} if len(files) == 1 else {"files": files}


def source_tensors(data, record):
    """name -> BF16 tensor, each a view of its bytes in the cached range."""
    buffer = bytearray(data)
    return {name: torch.frombuffer(buffer, dtype=DTYPE[t["dtype"]], offset=t["start"],
                                   count=(t["end"] - t["start"]) // WORD[t["dtype"]]).reshape(t["shape"])
            for name, t in record["tensors"].items()}


# ---------------------------------------------------------------------------------------------- the build
def tool_commit():
    """(commit, dirty): the commit the tool ran from, and whether the files that make the companion (this
    tool, the 27B converter's routes and encoders it runs, the packer's crate) differed from it."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    try:
        dirty = git("status", "--porcelain", "--", "tools/flash-next-vision", "tools/27b-nvfp4-converter",
                    "crates/artifact")
        return git("rev-parse", "HEAD"), bool(dirty)
    except (OSError, subprocess.CalledProcessError):
        return None, None


def command(args):
    """The command as run, with no local path: the containers by file name, the directories by placeholder."""
    out = ["tools/flash-next-vision/convert.py", "build", "--geometry", args.geometry,
           "--main", os.path.basename(args.main), "--work", "<work>", "--source", "<source>",
           "--out", os.path.basename(args.out), "--packer", "<packer>"]
    return " ".join(out)


def versions():
    import numpy
    return {"python": platform.python_version(), "torch": torch.__version__, "numpy": numpy.__version__}


def default_packer():
    """IGNIS_ARTIFACT_PACK, else this checkout's release build of the packer, else its debug build."""
    if os.environ.get("IGNIS_ARTIFACT_PACK"):
        return os.environ["IGNIS_ARTIFACT_PACK"]
    for build in ("release", "debug"):
        for target in (os.path.join("x86_64-pc-windows-msvc", build), build):
            for exe in ("ignis-artifact-pack.exe", "ignis-artifact-pack"):
                path = os.path.join(REPO_ROOT, "target", target, exe)
                if os.path.isfile(path):
                    return path
    return None


def check_outputs(args):
    if os.path.exists(args.work) and (not os.path.isdir(args.work) or os.listdir(args.work)):
        raise Refused(f"--work {args.work} is not empty")
    for path in (args.out, args.out + ".conversion.json", args.out + ".pack-state.json"):
        if os.path.exists(path):
            raise Refused(f"{path} exists: the build writes a new companion")
    if args.packer is None or not os.path.isfile(args.packer):
        raise Refused("no packer: pass --packer, set IGNIS_ARTIFACT_PACK or build it "
                      "(cargo build --release -p ignis-artifact --bin ignis-artifact-pack)")


def encode_tower(tensors, tower):
    """(object, payload) of every companion object, in container order: the 27B converter's encoders on the
    CPU, each matrix's group scales computed on the host (`encode.grouped`)."""
    routes = tower_routes(tower)
    for o in tower_objects(tower):
        name, _, transform = routes[o.name]
        t = tensors[name]
        if transform == "flatten":
            t = t.reshape(o.shape)
        payload, _ = encode.encode(o, t, "cpu")
        yield o, payload


def write_unit(directory, encoded):
    """The unit's files, its `tensors.json` and its DONE last; returns {object: payload sha256}."""
    os.makedirs(directory)
    entries, digests, by_object = [], {}, {}
    for o, payload in encoded:
        file = o.name[len("vision/"):].replace("/", ".") + ".bin"
        with open(os.path.join(directory, file), "wb") as f:
            f.write(payload)
        digests[file] = by_object[o.name] = hashlib.sha256(payload).hexdigest()
        entries.append({"name": o.name, "file": file, "format": o.format, "layout": o.layout,
                        "shape": list(o.shape), "bytes": len(payload)})
    work.write_json_atomic(os.path.join(directory, "tensors.json"), {"tensors": entries})
    work.mark_done(directory, digests)
    return by_object


def read_back(path, digests, identity):
    """The packed companion against what was encoded: its identity, its objects in order, every payload."""
    c = container.Container(path)
    if c.identity != identity:
        raise RuntimeError(f"{path} has identity {c.identity}, not {identity}")
    names = [o["name"] for o in c.objects]
    if names != list(digests):
        raise RuntimeError(f"{path}'s objects are not the ones encoded")
    for name, digest in digests.items():
        if hashlib.sha256(c.read(name)).hexdigest() != digest:
            raise RuntimeError(f"{path}: {name}'s payload is not the one encoded")


def model_of(main):
    """The model a main container is of, by its identity."""
    if not os.path.isfile(main):
        raise Refused(f"--main {main} is not a file")
    name = container.Container(main).identity["model_id"]
    if name not in MODELS:
        raise Refused(f"--main {os.path.basename(main)} is {name}, which has no vision companion here")
    return name


def run_build(args, hub):
    name = model_of(args.main)
    model, args.geometry = MODELS[name], args.geometry or name
    hub = hub or hub_of(args, name)
    tower = GEOMETRIES[args.geometry]
    args.out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.main)), model.file_name)
    # absolute: Windows does not start a relative path with forward slashes
    args.packer = os.path.abspath(args.packer) if args.packer else default_packer()
    check_outputs(args)
    t0 = time.time()
    data, record = fetch(hub, args.source, tower, model.repo, model.revision)
    tensors = source_tensors(data, record)
    log(f"source: {len(tensors)} tensors, {record['bytes']} bytes, {time.time() - t0:.0f} s")
    t1 = time.time()
    main_sha256 = work.file_digest(args.main)
    log(f"--main {os.path.basename(args.main)}: sha256 {main_sha256}, {time.time() - t1:.0f} s")

    t1 = time.time()
    os.makedirs(args.work, exist_ok=True)
    digests = write_unit(os.path.join(args.work, "vision"), encode_tower(tensors, tower))
    objs = tower_objects(tower)
    formats = {}
    for o in objs:
        formats[o.format] = formats.get(o.format, 0) + 1
    commit, dirty = tool_commit()
    converter = {
        "schema": SCHEMA,
        "status": "complete",
        "source": {"repo": model.repo, "revision": model.revision, "prefix": PREFIX,
                   **{key: record[key] for key in ("file", "offset", "files") if key in record},
                   "tensors": len(record["tensors"]), "bytes": record["bytes"], "sha256": record["sha256"]},
        "pair": {"main": {"file": os.path.basename(args.main), "file_sha256": main_sha256}},
        "tower": {"layers": inventory.VISION_LAYERS, "hidden": tower.hidden, "intermediate": tower.intermediate,
                  "patch": tower.geometry().vision_patch, "positions": tower.positions,
                  "out_hidden": tower.out_hidden},
        "recipe": {"of": RECIPE_OF[tower.recipe], "objects": len(objs), "formats": dict(sorted(formats.items())),
                   "payload_bytes": sum(inventory.encoded_size(o) for o in objs)},
        "converter": {"commit": commit, "dirty": dirty, "command": command(args)},
        "versions": versions(),
    }
    work.write_json_atomic(os.path.join(args.work, "converter.json"), converter)
    log(f"work tree: {len(digests)} objects encoded, {time.time() - t1:.0f} s")

    cmd = [args.packer, "--family", "flash-next-vision", "--work", args.work, "--pair-main", args.main,
           "--out", args.out, "--geometry", args.geometry]
    done = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(done.stdout)
    sys.stderr.write(done.stderr)
    if done.returncode != 0:
        log(f"the packer exited {done.returncode}")
        return 1
    read_back(args.out, digests, model.identity)
    digest = work.file_digest(args.out)
    with open(args.out + ".sha256", "w", encoding="utf-8", newline="\n") as f:
        f.write(f"{digest}  {os.path.basename(args.out)}\n")
    log(f"{os.path.basename(args.out)}: {os.path.getsize(args.out)} bytes, sha256 {digest}, "
        f"{time.time() - t0:.0f} s in all")
    return 0


def run_fetch(args, hub):
    name = args.geometry or FLASH_NEXT
    model = MODELS.get(name, MODELS[FLASH_NEXT])
    _, record = fetch(hub or hub_of(args, name), args.source, GEOMETRIES[name], model.repo, model.revision)
    files = record.get("files") or [record]
    log(f"{', '.join(f['file'] for f in files)}: {record['bytes']} bytes, sha256 {record['sha256']}")
    return 0


def hub_of(args, name):
    """The checkpoint's files on the hub, or those of them that are whole in `--weights-dir`."""
    model = MODELS.get(name, MODELS[FLASH_NEXT])
    hub = HttpHub(model.repo, model.revision)
    return Downloaded(hub, args.weights_dir) if args.weights_dir else hub


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="the companion and its sidecar, from the pinned revision's visual tensors")
    b.add_argument("--main", required=True, help="the main container the companion is pinned to")
    b.add_argument("--work", required=True, help="the work tree (absent or empty); the packer consumes its unit")
    b.add_argument("--out", help="the companion (default: beside --main, under its fixed name)")
    b.add_argument("--packer", help="ignis-artifact-pack (default: IGNIS_ARTIFACT_PACK, else this checkout's build)")
    f = sub.add_parser("fetch", help="the visual range into the cache, alone")
    for s in (b, f):
        s.add_argument("--source", required=True, help="the cache of the visual ranges (visual.bin, visual.json)")
        s.add_argument("--weights-dir", help="a folder of the checkpoint's files somebody downloaded: a whole one is "
                                             "read instead of the hub's")
        s.add_argument("--geometry", choices=sorted(GEOMETRIES),
                       help="the tower's widths (build: --main's own model; fetch: qwen3.8-flash-next)")
    b.set_defaults(fn=run_build)
    f.set_defaults(fn=run_fetch)
    return ap


def main(argv=None, hub=None):
    args = parser().parse_args(argv)
    try:
        return args.fn(args, hub)
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
