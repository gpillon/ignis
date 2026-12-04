"""The conversion pass at another model's dimensions (the quantizer itself needs the GPU)."""
import os
import types
from collections import defaultdict
from dataclasses import replace

import numpy as np
import pytest
import torch

import checkpoint
import layout
import pipeline
import trellis


def test_the_expert_step_writes_the_records_of_the_models_own_experts(tmp_path, monkeypatch):
    # Qwen4-35B-A3B's expert projections, with 32 experts of them
    g = replace(checkpoint.QWEN4_35B_A3B.geometry, experts=32, experts_per_token=2)
    torch.manual_seed(0)
    tokens = 64
    X = torch.randn(tokens, g.hidden).bfloat16()
    ridx = torch.stack([torch.randperm(g.experts)[:2] for _ in range(tokens)])
    rw = torch.full((tokens, 2), 0.5)
    cal = torch.arange(tokens) < 48

    class Experts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = torch.nn.Parameter(torch.randn(32, 1024, 2048).bfloat16() * 0.02)
            self.down_proj = torch.nn.Parameter(torch.randn(32, 2048, 512).bfloat16() * 0.02)

        def forward(self, x, idx, w):
            return x * 0.1

    def quantize(W, hds, k2, seeds, debug_dir, device):
        o, i = W.shape[1:]
        return [{"trellis": np.zeros((i // 16, o // 16, 8 * k2), np.int16), "suh": np.ones(i, np.float16),
                 "svh": np.ones(o, np.float16)} for _ in W]

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(trellis, "quantize_batch", quantize)
    monkeypatch.setattr(trellis, "decode", lambda rec, k2, proj, dev: torch.zeros(len(rec["svh"]), len(rec["suh"])))
    conv = types.SimpleNamespace(g=g, dev="cpu", tmask=~cal, cal_mask=cal, test_kind=torch.zeros(16, dtype=torch.long),
                                 kind_names=["code"], exl3_debug=str(tmp_path), args=types.SimpleNamespace(budget=3.1))
    conv._fallback_hessians = types.MethodType(pipeline.Conversion._fallback_hessians, conv)
    rec = {}
    pipeline.Conversion._convert_experts(conv, 5, types.SimpleNamespace(mlp=types.SimpleNamespace(experts=Experts())),
                                         X, ridx, rw, str(tmp_path), rec, defaultdict(float))
    index = layout.read_index(tmp_path / "experts.idx", g.shapes)
    assert len(index) == 64
    for e in index:
        got = layout.read_record(tmp_path / "experts.bin", e, g.shapes)
        assert got["suh"].size == (2048 if e.proj == "gu" else 512)
    assert len(rec["rates"]) == 2 and max(rec["rates"].values()) <= 3.1


FRONTEND = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "crates", "artifact", "tests", "fixtures",
                        "qwen4_35b_a3b_work", "frontend")


def test_qwen4_35b_a3bs_published_config_is_the_text_config_of_the_pass():
    cfg = pipeline.text_config(FRONTEND, checkpoint.QWEN4_35B_A3B)
    assert (cfg.hidden_size, cfg.num_experts_per_tok, cfg.ple_embed_dim) == (128, 3, 256)
    assert cfg.layer_types[-1] != "linear_attention"


def test_qwen4_35b_a3bs_canary_question_is_laid_out_without_its_chat_template():
    tok = pipeline.load_tokenizer(FRONTEND, checkpoint.QWEN4_35B_A3B)
    ids, how = pipeline.canary_prompt(tok, "Write a Python function to merge two sorted linked lists.",
                                      checkpoint.QWEN4_35B_A3B)
    # as the model's README prints its ids, with its "off" sentence and an empty think block
    assert ids == [248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846, 198,
                   7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13,
                   248046, 198, 248045, 74455, 198, 248068, 248069]
    assert how["reasoning_effort"] == "off"


def test_without_a_cache_a_part_of_the_table_is_read_from_the_checkpoint():
    read = []
    conv = types.SimpleNamespace(args=types.SimpleNamespace(table_cache=None), g=checkpoint.QWEN4_35B_A3B.geometry,
                                 src=types.SimpleNamespace(get=read.append))
    pipeline.Conversion.table_shard(conv, 127)
    assert read == ["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_127.weight"]
