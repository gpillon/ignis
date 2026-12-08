"""fetch.py offline: the listing decides what is downloaded, and anything unexpected stops it first."""
import hashlib
import io
import json
import os

import pytest

import fetch


def listing(extra=()):
    shard = lambda n, data: {"type": "file", "path": f"model-{n:05d}-of-00011.safetensors", "size": len(data),
                             "lfs": {"oid": hashlib.sha256(data).hexdigest(), "size": len(data)}}
    entries = [shard(n, bytes([n]) * n) for n in range(1, 12)]
    entries += [
        {"type": "directory", "path": "tokenizer-compat", "size": 0},
        {"type": "file", "path": "model.safetensors.index.json", "size": 2},
        {"type": "file", "path": "config.json", "size": 2},
        {"type": "file", "path": "encoding_qwen4.py", "size": 9},
        {"type": "file", "path": "README.md", "size": 9},
        {"type": "file", "path": "tokenizer-compat/vocab.json", "size": 9},
        {"type": "file", "path": ".gitattributes", "size": 9},
    ]
    return entries + list(extra)


def test_only_the_shards_and_the_root_json_are_planned_each_shard_with_its_lfs_hash():
    files = fetch.plan(listing())
    assert [path for path, _, _ in files] == [f"model-{n:05d}-of-00011.safetensors" for n in range(1, 12)] + [
        "config.json", "model.safetensors.index.json"]
    assert files[2][2] == hashlib.sha256(b"\x03\x03\x03").hexdigest()
    assert fetch.url("config.json") == f"https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/resolve/{fetch.REVISION}/config.json"


@pytest.mark.parametrize("extra, named", [
    ({"type": "file", "path": "weights.zip", "size": 1}, "weights.zip"),
    ({"type": "file", "path": "tools/run.sh", "size": 1}, "tools/run.sh"),
    ({"type": "file", "path": "model-00012-of-00012.safetensors", "size": 1, "lfs": {"oid": "0" * 64}}, "model-00012"),
])
def test_an_unexpected_file_stops_the_run_by_name(extra, named):
    with pytest.raises(fetch.Refused, match=named):
        fetch.plan(listing([extra]))


def test_a_missing_shard_stops_the_run():
    with pytest.raises(fetch.Refused, match="not 1 to 11"):
        fetch.plan([e for e in listing() if "00004" not in e["path"]])


def test_the_files_are_downloaded_held_to_their_hashes_and_recorded(tmp_path):
    data = {e["path"]: bytes([int(e["path"][6:11])]) * int(e["path"][6:11]) for e in listing() if "safetensors" in e["path"] and "index" not in e["path"]}
    data.update({"config.json": b"{}", "model.safetensors.index.json": b"{}"})
    asked = []

    def opener(address):
        path = address.split(f"/resolve/{fetch.REVISION}/", 1)[1]
        asked.append(path)
        return io.BytesIO(data[path])

    record = fetch.fetch(str(tmp_path), listing(), opener=opener, say=lambda _: None)
    assert sorted(asked) == sorted(data)
    assert json.loads((tmp_path / fetch.SOURCE).read_text())["revision"] == fetch.REVISION
    assert record["files"]["model-00005-of-00011.safetensors"] == {"bytes": 5, "sha256": hashlib.sha256(b"\x05" * 5).hexdigest()}

    # A second run downloads nothing; a shard that is not its LFS object is refused by name.
    asked.clear()
    fetch.fetch(str(tmp_path), listing(), opener=opener, say=lambda _: None)
    assert asked == []
    data["model-00007-of-00011.safetensors"] = b"\x00" * 7
    os.remove(tmp_path / "model-00007-of-00011.safetensors")
    with pytest.raises(fetch.Refused, match="model-00007-of-00011.safetensors is 7 bytes"):
        fetch.fetch(str(tmp_path), listing(), opener=opener, say=lambda _: None)
