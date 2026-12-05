"""Qwen4-35B-A3B's DFlash2 drafter at the small sizes of the model's reduced fixture
(`crates/artifact/tests/fixtures/qwen4_35b_a3b_work`), random BF16 weights, converted by the drafter's own
command: the committed tree `crates/artifact/tests/fixtures/qwen4_35b_a3b_work_dflash2`, which the packer's
test packs beside that model (`test_drafter.py` holds it to this).

Its `config.json` states other values than the 27B's drafter and than Qwen4's wherever the tensors' shapes do
not tell, so that a value assumed instead of read shows.
"""
import json
import os
import shutil

import torch
from safetensors.torch import save_file

import checkpoint
import drafter
import work as work_files

CONFIG = {
    "architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "hidden_size": 128, "intermediate_size": 192,
    "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32, "num_hidden_layers": 2, "vocab_size": 512,
    "hidden_act": "silu", "attention_bias": False, "is_causal": True, "layer_types": ["sliding_attention"] * 2,
    "sliding_window": 64, "rms_norm_eps": 1e-05,
    "rope_parameters": {"rope_theta": 20000, "rope_type": "default", "partial_rotary_factor": 1.0},
    "dflash_config": {"block_size": 4, "target_layer_ids": [0, 1, 2], "mask_token_id": 509, "conv_kernel_size": 2,
                      "conv_group_size": 4, "selector_rank": 128, "selector_top_k": 8, "output_multiplier": 1.0,
                      "final_logit_softcapping": None},
}


def make_source(root, config=None, seed=813):
    """The published drafter's two files at the small sizes, with the download records of the fixture's pin."""
    from conftest import download_records  # the records a Hugging Face download leaves

    os.makedirs(root)
    rng = torch.Generator().manual_seed(seed)
    tensors = {name: (0.08 * torch.randn(shape, generator=rng)).to(torch.bfloat16)
               for name, shape in sorted(checkpoint.drafter_tensors(drafter.sizes(CONFIG)).items())}
    save_file(tensors, os.path.join(root, checkpoint.DRAFTER_FILE))
    with open(os.path.join(root, checkpoint.CONFIG), "w", encoding="utf-8", newline="\n") as f:
        json.dump(config or CONFIG, f, indent=1)
    download_records(root, [checkpoint.CONFIG, checkpoint.DRAFTER_FILE], checkpoint.PINNED["fixture"]["drafter"][1])
    return root


def make(work, scratch):
    """The committed tree, written to `work`; its sources go to the absent directory `scratch`."""
    make_source(scratch)
    drafter.run(scratch, "fixture", work, torch.device("cpu"))
    shutil.rmtree(scratch)
    # What names this machine and this checkout is left out, so that a second run writes the same bytes.
    record = os.path.join(work, "converter.json")
    with open(record, encoding="utf-8") as f:
        kept = {k: v for k, v in json.load(f).items() if k not in ("device", "converter", "versions")}
    work_files.write_json_atomic(record, kept)
    return work
