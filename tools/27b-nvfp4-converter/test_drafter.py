"""Qwen4-35B-A3B's DFlash2 drafter, converted to NVFP4 for a container of its own (GitHub #813)."""
import json
import os

import pytest
import torch
from safetensors.torch import load_file

import convert
import drafter
import drafter_fixture
from conftest import decode_nvfp4

TREE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "crates", "artifact", "tests", "fixtures",
                    "qwen4_35b_a3b_work_dflash2")


def args(source, work):
    return ["drafter", "--model", "fixture", "--dflash2", source, "--work", work, "--device", "cpu"]


def test_the_sizes_are_the_published_drafters():
    """The shapes the published file's header holds, from its config's members alone."""
    d = drafter.sizes({
        "hidden_size": 2048, "intermediate_size": 6144, "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 128,
        "num_hidden_layers": 5, "vocab_size": 248320,
        "dflash_config": {"target_layer_ids": [19, 23, 27, 31, 35], "conv_kernel_size": 2, "conv_group_size": 16,
                          "selector_rank": 256}})
    import checkpoint
    import inventory
    tensors = checkpoint.drafter_tensors(d)
    assert len(tensors) == 81
    assert tensors["fc.weight"] == (2048, 10240)
    assert tensors["layers.4.self_attn.k_proj.weight"] == (256, 2048)
    assert tensors["layers.0.mlp_conv.kernel_projection.weight"] == (512, 2048)
    objects = {o.name: o.shape for o in inventory.drafter_objects(d)}
    assert len(objects) == 66
    assert objects["dflash2/layers/0/attention/query_key_value"] == (2560, 2048)
    assert objects["dflash2/layers/4/mlp/gate_up"] == (12288, 2048)


def test_the_drafter_is_encoded_beside_its_own_config(tmp_path):
    source = drafter_fixture.make_source(str(tmp_path / "source"))
    work = str(tmp_path / "work")
    assert convert.main(args(source, work)) == 0
    unit = os.path.join(work, "dflash2")
    with open(os.path.join(source, "config.json"), "rb") as a, open(os.path.join(unit, "config.json"), "rb") as b:
        assert a.read() == b.read()
    with open(os.path.join(unit, "tensors.json"), encoding="utf-8") as f:
        entries = {e["name"]: e for e in json.load(f)["tensors"]}
    assert len(entries) == 2 + 12 * 2 + 4
    assert {e["format"] for e in entries.values()} == {"NVFP4", "BF16"}
    weights = load_file(os.path.join(source, "model.safetensors"))
    p = "layers.1.self_attn."
    fused = torch.cat([weights[p + f"{x}_proj.weight"] for x in "qkv"]).float()
    entry = entries["dflash2/layers/1/attention/query_key_value"]
    with open(os.path.join(unit, entry["file"]), "rb") as f:
        values, _ = decode_nvfp4(f.read(), *entry["shape"])
    assert ((values - fused).norm() / fused.norm()).item() < 0.15
    with open(os.path.join(work, "converter.json"), encoding="utf-8") as f:
        record = json.load(f)
    assert record["status"] == "fixture"
    assert record["source"]["revision"] == "d1f1a5b2d1f1a5b2d1f1a5b2d1f1a5b2d1f1a5b2"
    assert record["source"]["files"]["model.safetensors"]["bytes"] == os.path.getsize(os.path.join(source, "model.safetensors"))
    assert "license" not in json.dumps(record) and str(tmp_path) not in json.dumps(record)


@pytest.mark.parametrize("edit, named", [
    (lambda c: c.pop("head_dim"), "head_dim"),
    (lambda c: c["dflash_config"].pop("target_layer_ids"), "target_layer_ids"),
    (lambda c: c.update(intermediate_size=256), "mlp.gate_proj.weight"),
])
def test_a_config_that_is_not_the_weights_is_refused_by_name(tmp_path, capsys, edit, named):
    config = json.loads(json.dumps(drafter_fixture.CONFIG))
    edit(config)
    source = drafter_fixture.make_source(str(tmp_path / "source"), config)
    work = tmp_path / "work"
    assert convert.main(args(source, str(work))) == convert.EXIT_REFUSED
    assert named in capsys.readouterr().out
    assert not work.exists()


def files(root):
    return {os.path.relpath(os.path.join(d, f), root).replace("\\", "/"): os.path.join(d, f)
            for d, _, names in os.walk(root) for f in names if f != ".gitattributes"}


def test_the_committed_drafter_is_what_the_converter_writes(tmp_path):
    drafter_fixture.make(str(tmp_path / "work"), str(tmp_path / "source"))
    made, committed = files(tmp_path / "work"), files(TREE)
    assert sorted(made) == sorted(committed) and len(made) == 2 + 12 * 2 + 4 + 4
    for name, path in made.items():
        with open(path, "rb") as a, open(committed[name], "rb") as b:
            assert a.read() == b.read(), name
