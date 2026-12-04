"""Qwen4-35B-A3B's MTP head at the small sizes of the trunk's reduced fixture (`fixture.reduced_qwen4_config`),
from the HF modeling code on CPU, through the head converter's own writers: the 29 non-expert tensors, and
one record of each K class per projection. The trellis words are random: this checks layout, not decode.

`converter.json` names no main container: the packer's test packs the trunk's fixture and fills it in.
"""
import os

import numpy as np
import torch

import convert_head as ch  # puts the trunk converter on the path
import checkpoint
import fixture
import layout
import mtp


def make(work, seed=0):
    from transformers.models.qwen4_exp import modeling_qwen4_exp as hf
    text = fixture.reduced_qwen4_config().to_dict()
    cfg = mtp.layer_config(text)
    g = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    layer, mixer = hf.Qwen4ExpTextDecoderLayer(cfg, 0), hf.Qwen4ExpTextGatedResidual(cfg, use_combine=False)
    H, S = cfg.hidden_size, cfg.hc_count
    weights = {"layers.0." + k: t for k, t in layer.state_dict().items()}
    weights.update({"hyper_connection_mixer." + k: t for k, t in mixer.state_dict().items()})
    weights.update({"fc_hidden.weight": torch.empty(H, H), "fc_embedding.weight": torch.empty(H, H),
                    "pre_fc_norm_hidden.weight": torch.empty(S * H), "pre_fc_norm_embedding.weight": torch.empty(H)})
    weights = {k: torch.randn(t.shape, generator=g) * 0.05 for k, t in sorted(weights.items())}

    d = os.path.join(work, "mtp")
    os.makedirs(d, exist_ok=True)
    ch.write_tensors(d, weights)
    shapes = layout.shapes(H, cfg.moe_intermediate_size)

    def record(e, p):
        k2 = layout.K2_SET[(e + (p == "dn")) % len(layout.K2_SET)]
        i, o = shapes[p]
        return k2, {"trellis": rng.integers(-2 ** 15, 2 ** 15, (i // 16, o // 16, 8 * k2), dtype=np.int16),
                    "suh": rng.standard_normal(i).astype(np.float16), "svh": rng.standard_normal(o).astype(np.float16)}
    layout.write_experts(d, cfg.num_experts, record, shapes)
    layout.mark_done(d)
    experts = os.path.join(d, "experts.bin")
    layout.write_json_atomic(os.path.join(work, "converter.json"), {
        "schema": ch.SCHEMA, "status": "fixture", "model": checkpoint.QWEN4_35B_A3B.name,
        "experts_bin": {"bytes": os.path.getsize(experts), "sha256": layout.file_digest(experts)}})
    return work
