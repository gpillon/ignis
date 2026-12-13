"""The CPU check of a derived checkpoint against its base: which changed tensors are the stated ones."""
import json
import sys

import pytest
import torch

import checkpoint
import source_diff

L = "model.language_model.layers."
NAMES = [f"{L}{n}.{t}" for n in range(6) for t in
         ("mlp.experts.down_proj", "mlp.experts.gate_up_proj", "mlp.shared_expert.down_proj.weight",
          "mlp.gate.weight", "self_attn.o_proj.weight", "linear_attn.out_proj.weight")] + \
        ["lm_head.weight", "mtp.layers.0.mlp.experts.down_proj", "model.visual.blocks.0.attn.proj.weight"]


def test_only_the_four_projections_that_write_to_the_residual_stream_have_a_place():
    assert source_diff.place(f"{L}7.self_attn.o_proj.weight") == (7, "attention output")
    assert source_diff.place(f"{L}12.linear_attn.out_proj.weight") == (12, "GDN output")
    assert source_diff.place(f"{L}3.mlp.shared_expert.down_proj.weight") == (3, "shared expert down")
    assert source_diff.place(f"{L}31.mlp.experts.down_proj") == (31, "routed experts down")
    for other in (f"{L}3.mlp.experts.gate_up_proj", f"{L}3.self_attn.q_proj.weight", "lm_head.weight",
                  "mtp.layers.0.mlp.experts.down_proj", "mtp.layers.0.self_attn.o_proj.weight",
                  "model.visual.blocks.0.attn.proj.weight"):
        assert source_diff.place(other) is None


def test_changed_tensors_are_counted_by_kind_and_layer():
    changed = [f"{L}{n}.mlp.experts.down_proj" for n in (2, 3, 4)] + [f"{L}3.self_attn.o_proj.weight",
                                                                      f"{L}4.linear_attn.out_proj.weight"]
    said = source_diff.judge(changed, range(2, 5), NAMES)
    assert said["by_kind"] == {"attention output": [3], "GDN output": [4], "shared expert down": [],
                               "routed experts down": [2, 3, 4]}
    assert said["other"] == []
    # what was stated and did not change is listed too
    assert f"{L}2.mlp.shared_expert.down_proj.weight" in said["unchanged"] and len(said["unchanged"]) == 12 - 5


def test_a_change_outside_the_stated_kinds_and_layers_is_named():
    changed = [f"{L}3.mlp.experts.down_proj", f"{L}5.mlp.experts.down_proj", f"{L}3.mlp.experts.gate_up_proj",
               "mtp.layers.0.mlp.experts.down_proj", "lm_head.weight"]
    said = source_diff.judge(changed, range(2, 5), NAMES)
    assert said["by_kind"]["routed experts down"] == [3]
    assert said["other"] == sorted(changed[1:])


def test_frontend_files_are_compared_from_where_each_checkpoint_keeps_them():
    base, derived = checkpoint.QWEN4_35B_A3B, checkpoint.QWEN4_35B_A3B_ABLITERATED
    published = {"tokenizer-compat/tokenizer.json": b"tok", "tokenizer-compat/chat_template.jinja": b"tpl"}
    theirs = {"tokenizer.json": b"tok", "chat_template.jinja": b"another template"}
    differ = source_diff.frontend_differences(derived, base, lambda p: theirs.get(p, b"same"),
                                              lambda p: published.get(p, b"same"))
    assert differ == ["chat_template.jinja"]


def test_a_range_of_layers_holds_both_its_ends():
    assert list(source_diff.layer_range("3-31")) == list(range(3, 32))


def test_tensors_are_compared_by_their_bytes_whatever_their_type():
    a = torch.tensor([1.5, float("nan"), -0.0], dtype=torch.bfloat16)
    assert torch.equal(source_diff.raw(a), source_diff.raw(a.clone()))            # a NaN is its own bytes
    assert not torch.equal(source_diff.raw(a), source_diff.raw(torch.tensor([1.5, float("nan"), 0.0], dtype=torch.bfloat16)))
    assert source_diff.raw(torch.zeros(3, 4, dtype=torch.float32)).numel() == 48
    assert source_diff.raw(torch.empty(0, dtype=torch.bfloat16)).numel() == 0


DOWN, GATE_UP, MTP, HEAD = f"{L}3.mlp.experts.down_proj", f"{L}3.mlp.experts.gate_up_proj", \
    "mtp.layers.0.mlp.experts.down_proj", "lm_head.weight"


class Checkpoint:
    """Four tensors in two files, where `fetch.Source` reads a checkpoint from the hub."""

    def __init__(self, changed=(), frontend=b"same", rows=4):
        self.tensors = {name: torch.full((rows, 4), float(name in changed), dtype=torch.bfloat16)
                        for name in (DOWN, GATE_UP, MTP, HEAD)}
        self.index = {name: f"model-0000{at // 2 + 1}-of-00002.safetensors" for at, name in enumerate(self.tensors)}
        self.headers, self.frontend, self.read = dict.fromkeys(self.index.values()), frontend, []

    def meta(self, name):
        at = list(self.tensors).index(name) % 2 * 64
        return {"dtype": "BF16", "shape": list(self.tensors[name].shape), "data_offsets": [at, at + self.size(name)]}

    def size(self, name):
        return self.tensors[name].numel() * 2

    def get(self, name):
        self.read.append(name)
        return self.tensors[name]

    def file_bytes(self, path):
        return self.frontend


def check(monkeypatch, state, derived, base, *more):
    """`source_diff.py`'s run on two checkpoints: what it exits with, or None where it returns."""
    import fetch
    both = {checkpoint.QWEN4_35B_A3B_ABLITERATED.repo: derived, checkpoint.QWEN4_35B_A3B.repo: base}
    monkeypatch.setattr(fetch, "Source", lambda cache, repo, revision, weights_dir=None: both[repo])
    monkeypatch.setattr(sys, "argv", ["source_diff.py", "--derived", "qwen4-35b-a3b-abliterated", "--base",
                                      "qwen4-35b-a3b", "--layers", "3-31", "--state", str(state), *more])
    try:
        source_diff.main()
    except SystemExit as stopped:
        return stopped.code


def test_the_check_passes_a_checkpoint_whose_changes_are_the_stated_ones(monkeypatch, tmp_path):
    assert check(monkeypatch, tmp_path, Checkpoint(changed=[DOWN]), Checkpoint()) == 0
    with open(tmp_path / "report.json", encoding="utf-8") as f:
        report = json.load(f)
    assert (report["tensors"], report["changed"], report["changed_bytes"], report["bytes"]) == (4, 1, 32, 128)
    assert report["by_kind"]["routed experts down"] == [3] and report["other"] == [] and report["frontend"] == []
    assert report["derived"] == "huihui-ai/Huihui-Qwen4-35B-A3B-abliterated@ab982bc91941d8fb1404683ba9e8d3baef3ebe39"
    assert report["base"] == "Qwen/Qwen4-35B-A3B@849378c8db0d4537b7c6731738147378729d8920"


def test_the_check_stops_at_a_change_nobody_stated(monkeypatch, tmp_path):
    # an MTP head that is not the base's, as huihui-ai's is not (Qwen's later one), stops it by name
    assert check(monkeypatch, tmp_path / "mtp", Checkpoint(changed=[DOWN, MTP]), Checkpoint()) == 3
    with open(tmp_path / "mtp" / "report.json", encoding="utf-8") as f:
        assert json.load(f)["other"] == [MTP]
    assert check(monkeypatch, tmp_path / "frontend", Checkpoint(changed=[DOWN], frontend=b"other"), Checkpoint()) == 3
    with open(tmp_path / "frontend" / "report.json", encoding="utf-8") as f:
        assert json.load(f)["frontend"] == list(checkpoint.FRONTEND)
    # a tensor of another shape is no tensor to compare: nothing is read
    reshaped = Checkpoint(rows=8)
    said = check(monkeypatch, tmp_path / "shape", reshaped, Checkpoint())
    assert DOWN in said and "[8, 4]" in said and "[4, 4]" in said and reshaped.read == []


def test_one_files_tensors_are_compared_alone_and_the_run_goes_on_from_them(monkeypatch, tmp_path):
    derived, base = Checkpoint(changed=[DOWN]), Checkpoint()
    first = "model-00001-of-00002.safetensors"
    assert check(monkeypatch, tmp_path, derived, base, "--only", first) is None
    assert sorted(derived.read) == sorted([DOWN, GATE_UP]) and not (tmp_path / "report.json").exists()
    assert "is no file of the checkpoint" in check(monkeypatch, tmp_path, derived, base, "--only", "model.safetensors")
    derived.read.clear()
    assert check(monkeypatch, tmp_path, derived, base) == 0                 # the first file's tensors are not read again
    assert sorted(derived.read) == sorted([MTP, HEAD])
    with open(tmp_path / "report.json", encoding="utf-8") as f:
        assert json.load(f)["by_kind"]["routed experts down"] == [3]
