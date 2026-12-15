"""The command's guards that need no GPU: one work tree, one configuration."""
import os

import pytest

import convert


class Stub:
    def __init__(self, work, **run):
        self.work = work
        self.run = run

    def run_record(self):
        return dict(self.run)


def test_a_work_tree_of_another_configuration_is_refused(tmp_path):
    os.makedirs(tmp_path / "state")
    first = Stub(str(tmp_path), layers=48, table_shards=128, budget=2.5)
    assert convert.check_run_record(first) is None                       # recorded
    assert convert.check_run_record(Stub(str(tmp_path), layers=48, table_shards=128, budget=2.5)) is None
    why = convert.check_run_record(Stub(str(tmp_path), layers=2, table_shards=4, budget=2.5))
    assert "layers" in why and "table_shards" in why and "budget" not in why
    assert "budget" in convert.check_run_record(Stub(str(tmp_path), layers=48, table_shards=128, budget=3.0))


def test_the_disk_estimate_is_the_readme_figure():
    assert 73e9 < convert.expected_output_bytes(48, 128) < 75e9


def test_the_output_drive_is_checked_against_the_rest_of_the_run(tmp_path):
    import argparse
    a = argparse.Namespace(out=str(tmp_path), layers=48, table_shards=128, disk_floor_gb=5.0, ckpt=None)
    rest = convert.expected_output_bytes(48, 128)
    assert convert.output_space(a, free=lambda p: rest + 6e9) is None
    why = convert.output_space(a, free=lambda p: rest + 4e9)
    assert why and "floor" in why
    (tmp_path / "written.bin").write_bytes(b"x" * 10 ** 6)       # what is written no longer counts
    assert convert.output_space(a, free=lambda p: rest + 5e9 - 10 ** 6 + 1) is None


def test_a_run_takes_its_defaults_from_the_model_it_converts(monkeypatch):
    import argparse
    monkeypatch.setenv("IGNIS_QWEN4_DIR", "models/q4")
    monkeypatch.delenv("IGNIS_FLASH_NEXT_DIR", raising=False)
    a = argparse.Namespace(model="qwen4-35b-a3b", out=None, layers=None, table_shards=None, budget=None,
                           table_cache=None)
    convert.resolve_model(a)
    assert (a.out, a.layers, a.table_shards, a.budget) == ("models/q4", 40, 128, 3.0)
    assert 24e9 < convert.expected_output_bytes(a.layers, a.table_shards, a.ckpt) < 32e9
    b = argparse.Namespace(model="qwen3.8-flash-next", out=None, layers=2, table_shards=4, budget=3.0, table_cache="t")
    convert.resolve_model(b)
    assert (b.out, b.layers, b.table_shards, b.budget) == ("<IGNIS_FLASH_NEXT_DIR unset>", 2, 4, 3.0)


def test_the_table_cache_is_flash_nexts_alone():
    import argparse
    for model, cache in (("qwen4-35b-a3b", "t"), ("qwen3.8-flash-next", None)):
        with pytest.raises(SystemExit, match="--table-cache"):
            convert.resolve_model(argparse.Namespace(model=model, table_cache=cache))


def test_the_abliterated_checkpoints_run_names_its_own_output(monkeypatch):
    import argparse
    monkeypatch.setenv("IGNIS_QWEN4_DIR", "models/q4")
    asked = dict(model="qwen4-35b-a3b-abliterated", layers=None, table_shards=None, budget=None, table_cache=None)
    with pytest.raises(SystemExit, match="--out"):            # never the standard model's directory
        convert.resolve_model(argparse.Namespace(out=None, **asked))
    a = argparse.Namespace(out="models/q4-abliterated", **asked)
    convert.resolve_model(a)
    assert (a.out, a.layers, a.table_shards, a.budget) == ("models/q4-abliterated", 40, 128, 3.0)
    assert a.ckpt.repo == "huihui-ai/Huihui-Qwen4-35B-A3B-abliterated"
    with pytest.raises(SystemExit):                           # a model the converter does not take
        convert.main(["run", "--model", "qwen4-35b-a3b-other", "--ood-dir", "o", "--windows-dir", "w", "--ckpt-dir", "c"])
