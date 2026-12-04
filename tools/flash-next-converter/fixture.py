"""A reduced work tree in the exact layout of flash-next-layout.md, from synthetic data, CPU only.

For the packer's end-to-end tests: 2 layers of 8 experts spread over at least three K
classes (records at the real projection shapes, so the size table holds), a few FP8 and
BF16 tensors, a 1,000-row table shard, the hash buffers, a hot-row list and DONE markers.
The trellis words are random: this checks layout, not decode.
"""
import json
import os

import numpy as np
import torch

import checkpoint
import fp8
import layout
import table

K2_CYCLE = (4, 5, 6, 8, 5, 4, 6, 4)


def _tensor(d, name, t, prefix=""):
    enc = layout.encoding_of(name, tuple(t.shape))
    if enc == "fp8":
        payload, fmt, lay = fp8.encode(t), "FP8_E4M3FN_ROW_BF16S", "row-scale-v1"
    else:
        payload = t.to(torch.bfloat16).contiguous().view(torch.int16).numpy().tobytes()
        fmt, lay = "BF16", "contiguous-le-v1"
    with open(os.path.join(d, name + ".bin"), "wb") as f:
        f.write(payload)
    return {"name": prefix + name, "file": name + ".bin", "format": fmt, "layout": lay, "shape": list(t.shape),
            "bytes": len(payload)}


def make(out, n_layers=2, n_experts=8, table_rows=1000, seed=0):
    g = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    work = os.path.join(out, "work")
    for L in range(n_layers):
        d = os.path.join(work, "layers", f"L{L:02d}")
        os.makedirs(d, exist_ok=True)

        def record(e, p, L=L):
            k2 = K2_CYCLE[(2 * e + (p == "dn") + L) % len(K2_CYCLE)]
            i, o = layout.SHAPES[p]
            return k2, {"trellis": rng.integers(-2 ** 15, 2 ** 15, (i // 16, o // 16, 8 * k2), dtype=np.int16),
                        "suh": rng.standard_normal(i).astype(np.float16),
                        "svh": rng.standard_normal(o).astype(np.float16)}
        layout.write_experts(d, n_experts, record)
        tensors = [_tensor(d, "linear_attn.in_proj_qkv.weight", torch.randn(64, 128, generator=g), f"layers.{L}."),
                   _tensor(d, "mlp.gate.weight", torch.randn(n_experts, 128, generator=g), f"layers.{L}."),
                   _tensor(d, "attn_hyper_connection.hc_norm.weight", torch.randn(512, generator=g), f"layers.{L}.")]
        layout.write_json_atomic(os.path.join(d, "tensors.json"), {"tensors": tensors})
        layout.mark_done(d)
    d = os.path.join(work, "global")
    os.makedirs(d, exist_ok=True)
    tensors = [_tensor(d, "embed_tokens.weight", torch.randn(100, 128, generator=g)),
               _tensor(d, "lm_head.weight", torch.randn(100, 128, generator=g))]
    layout.write_json_atomic(os.path.join(d, "tensors.json"), {"tensors": tensors})
    layout.mark_done(d)
    d = os.path.join(work, "ngram")
    os.makedirs(os.path.join(d, "table"), exist_ok=True)
    rows = (torch.randn(table_rows, checkpoint.FLASH_NEXT.geometry.row_dim, generator=g) * 0.05).to(torch.bfloat16)
    table.encode_rows(rows).tofile(os.path.join(d, "table", "shard_000.int4"))
    layout.mark_done(os.path.join(d, "table"))
    np.array([23703573157769, 20109073645365, 8052911324071], dtype="<i8").tofile(os.path.join(d, "layer_multipliers.i64"))
    np.arange(16, dtype="<i8").tofile(os.path.join(d, "ngram_heads_vocab_sizes.i64"))
    np.arange(16, dtype="<i8").tofile(os.path.join(d, "ngram_heads_offsets.i64"))
    table.hot_rows(rng.integers(0, table_rows, 5000), 100).astype("<u4").tofile(os.path.join(d, "hot_rows.u32"))
    layout.write_json_atomic(os.path.join(d, "hot_rows.json"), {"rows": 100, "table_rows": table_rows, "row_bytes": 90,
                                                                  "shards": 1, "complete": True})
    layout.mark_done(d)
    d = os.path.join(work, "frontend")
    os.makedirs(d, exist_ok=True)
    for name in checkpoint.FRONTEND:
        with open(os.path.join(d, name), "w") as f:
            f.write("{}\n")
    layout.mark_done(d)
    layout.write_json_atomic(os.path.join(work, "converter.json"),
                             {"schema": "flash-next-converter-v1", "status": "fixture", "layers": n_layers,
                              "experts": n_experts, "table_rows": table_rows})
    return work


# ---------------------------------------------------------------- the reduced-geometry trees

PLE_LAYER = 1

# What the reduced tokenizer keeps the published ids of: the example of Qwen4's README-tokenizer.md and
# the text of its first system block. A test that needs more adds its texts and writes the tree again.
TOKENIZER_TEXTS = [
    "system\n", "user\n", "assistant\n", "tool\n", "\n",
    "Write a Python function to merge two sorted linked lists. <think>",
    "Reasoning effort is set to xhigh.", "Reasoning effort is set to high.",
    "Reasoning effort is set to low.", "Reasoning effort is set to off.",
]


def reduce_tokenizer(raw, texts):
    """The bytes of a `tokenizer.json` that encodes `texts` as the published one (`raw`) does, with the
    published ids: the single bytes, every token a word of the texts can hold, the merges between those,
    and the named special tokens."""
    from tokenizers import Tokenizer
    words = {word for text in texts for word, _ in Tokenizer.from_str(raw.decode()).pre_tokenizer.pre_tokenize_str(text)}
    parts = {w[i:j] for w in words for i in range(len(w)) for j in range(i + 1, len(w) + 1)}
    out = json.loads(raw)
    special = {t["content"]: t["id"] for t in out["added_tokens"]}
    model = out["model"]
    model["vocab"] = {t: i for t, i in model["vocab"].items() if len(t) == 1 or t in parts}
    model["merges"] = [m for m in model["merges"] if m.replace(" ", "") in model["vocab"]]
    # the tokenizer numbers an added token after the vocabulary, unless the vocabulary names it
    model["vocab"].update(special)
    return (json.dumps(out, ensure_ascii=False, indent=1) + "\n").encode()


def reduced_qwen4_config():
    """One block of Qwen4-35B-A3B (3 GDN layers, then attention, the n-gram block on layer 1) at small
    sizes: hidden 128, 4 experts of 128, 512 rows of the model's own 128 values. Every tensor has the
    format it has in the full model."""
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
    return Qwen4ExpTextConfig(
        vocab_size=512, hidden_size=128, num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"], full_attention_interval=4, hc_count=4, hc_lowrank=16,
        linear_num_key_heads=8, linear_num_value_heads=16, linear_key_head_dim=8, linear_value_head_dim=8,
        linear_conv_kernel_dim=4, num_attention_heads=8, num_key_value_heads=1, head_dim=32,
        indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=64, indexer_compress_ratio=4,
        num_experts=4, num_experts_per_tok=3, moe_intermediate_size=128, shared_expert_intermediate_size=128,
        ple_layer_ids=[2], ple_embed_dim=256, ple_conv_kernel_size=4, ngram_size=3, heads_per_ngram=1,
        ngram_vocab_size_base=250, make_ngram_vocab_size_divisible_by=512, split_ngram_parts=2,
        max_position_embeddings=1_048_576, eos_token_id=500, partial_rotary_factor=0.25,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25,
                         "mrope_section": [2, 1, 1], "mrope_interleaved": True})


def reduced_config():
    """The packer's FlashNextGeometry::fixture() as a Qwen4Exp text config: 2 layers (GDN, then
    attention), hidden 256, 8 experts of 128, a 1,000-row table. The PLE sits on layer 1 as in the
    real model, but layer 1 is attention here, which transformers' config refuses: the config
    carries no PLE layer and make_reduced builds layer 1's PLE module beside it."""
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
    return Qwen4ExpTextConfig(
        vocab_size=512, hidden_size=256, num_hidden_layers=2, layer_types=["linear_attention", "full_attention"],
        full_attention_interval=2, hc_count=4, hc_lowrank=32,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=32, linear_value_head_dim=32,
        linear_conv_kernel_dim=4, num_attention_heads=2, num_key_value_heads=1, head_dim=64,
        indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=32, indexer_budget=64, indexer_compress_ratio=4,
        num_experts=8, num_experts_per_tok=2,
        moe_intermediate_size=128, shared_expert_intermediate_size=128, ple_layer_ids=[], ple_embed_dim=320,
        ple_conv_kernel_size=4, ngram_size=3, heads_per_ngram=1, ngram_vocab_size_base=490,
        make_ngram_vocab_size_divisible_by=1000, split_ngram_parts=2, partial_rotary_factor=0.25,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25,
                         "mrope_section": [3, 3, 2], "mrope_interleaved": True})


def _randomize(module, g):
    for p in module.parameters():
        p.data = torch.randn(p.shape, generator=g) * 0.05


def make_reduced(work, ckpt=checkpoint.FLASH_NEXT, read=None, seed=0):
    """A complete work tree at `ckpt`'s reduced geometry, from the HF modeling code on CPU, through
    the converter's own writers (nonexpert.write_tensor, layout.write_experts, table.encode_rows):
    every per-layer tensor of the real inventory at reduced shapes, records in all 8 K classes.
    Qwen4-35B-A3B's carries its published frontend (`read(path)` gives a published file), the
    tokenizer reduced to TOKENIZER_TEXTS; Flash-Next's has empty files in its place."""
    import nonexpert
    from transformers.models.qwen4_exp import modeling_qwen4_exp as mq
    qwen4 = ckpt is checkpoint.QWEN4_35B_A3B
    cfg = reduced_qwen4_config() if qwen4 else reduced_config()
    shapes = layout.shapes(cfg.hidden_size, cfg.moe_intermediate_size)
    g = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    k_map = []
    table_weight = bufs = None
    for L in range(cfg.num_hidden_layers):
        d = os.path.join(work, "layers", f"L{L:02d}")
        os.makedirs(d, exist_ok=True)
        layer = mq.Qwen4ExpTextDecoderLayer(cfg, L)
        _randomize(layer, g)
        sd = layer.state_dict()
        if L == PLE_LAYER:
            ple = layer.ple
            if ple is None:      # Flash-Next's reduced config names no n-gram layer (reduced_config)
                ple = mq.Qwen4ExpTextPLELayer(cfg, L, 0)
                _randomize(ple, g)
                sd.update({"ple." + k: v for k, v in ple.state_dict().items()})
            emb = ple.ple_embedding
            bufs = {k: getattr(emb, k) for k in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")}
            table_weight = emb.ngram_embedding.weight.data
        entries = [nonexpert.write_tensor(d, name, t, prefix=f"layers.{L}.") for name, t in sd.items()
                   if layout.encoding_of(name, tuple(t.shape)) not in ("expert",)
                   and not name.startswith("ple.ple_embedding.")]
        layout.write_json_atomic(os.path.join(d, "tensors.json"), {"tensors": entries})
        picks = {"gu": [], "dn": []}

        def record(e, p, L=L):
            k2 = layout.K2_SET[(e + (p == "dn") + L) % len(layout.K2_SET)]
            picks[p].append(k2)
            i, o = shapes[p]
            return k2, {"trellis": rng.integers(-2 ** 15, 2 ** 15, (i // 16, o // 16, 8 * k2), dtype=np.int16),
                        "suh": rng.standard_normal(i).astype(np.float16),
                        "svh": rng.standard_normal(o).astype(np.float16)}
        layout.write_experts(d, cfg.num_experts, record, shapes)
        k_map.append({"layer": L, "gu": picks["gu"], "dn": picks["dn"]})
        layout.mark_done(d)
    d = os.path.join(work, "global")
    os.makedirs(d, exist_ok=True)
    mixer = mq.Qwen4ExpTextGatedResidual(cfg, use_combine=False)
    _randomize(mixer, g)
    tensors = [nonexpert.write_tensor(d, "embed_tokens.weight", torch.randn(cfg.vocab_size, cfg.hidden_size, generator=g)),
               nonexpert.write_tensor(d, "lm_head.weight", torch.randn(cfg.vocab_size, cfg.hidden_size, generator=g))]
    tensors += [nonexpert.write_tensor(d, "hyper_connection_mixer." + k, t) for k, t in mixer.state_dict().items()]
    layout.write_json_atomic(os.path.join(d, "tensors.json"), {"tensors": tensors})
    layout.mark_done(d)
    d = os.path.join(work, "ngram")
    os.makedirs(os.path.join(d, "table"), exist_ok=True)
    rows = table_weight.shape[0]
    half = rows // 2
    for n in range(2):
        table.encode_rows(table_weight[n * half:(n + 1) * half]).tofile(os.path.join(d, "table", f"shard_{n:03d}.int4"))
    layout.mark_done(os.path.join(d, "table"))
    for k, v in bufs.items():
        v.numpy().astype("<i8").tofile(os.path.join(d, f"{k}.i64"))
    hot = table.hot_rows(rng.integers(0, rows, 5000), 100)
    hot.astype("<u4").tofile(os.path.join(d, "hot_rows.u32"))
    row_bytes = table.row_bytes(table_weight.shape[1])
    layout.write_json_atomic(os.path.join(d, "hot_rows.json"), {
        "rows": int(hot.size), "bytes": int(hot.size * row_bytes), "table_rows": rows, "row_bytes": row_bytes,
        "shards": 2, "complete": True})
    layout.mark_done(d)
    d = os.path.join(work, "frontend")
    os.makedirs(d, exist_ok=True)
    if qwen4:
        checkpoint.write_frontend(d, ckpt, read)
        with open(os.path.join(d, "tokenizer.json"), "rb+") as f:
            small = reduce_tokenizer(f.read(), TOKENIZER_TEXTS)
            f.seek(0)
            f.write(small)
            f.truncate()
    else:
        for name in checkpoint.FRONTEND[:-1]:
            with open(os.path.join(d, name), "w", newline="\n") as f:
                f.write("{}\n")
    text = cfg.to_dict()
    text["ple_layer_ids"] = [PLE_LAYER + 1]
    with open(os.path.join(d, "config.json"), "w", newline="\n") as f:
        json.dump({"text_config": text}, f, indent=1, default=str)
    layout.mark_done(d)
    record = {"schema": "flash-next-converter-v1", "status": "fixture", "layers": cfg.num_hidden_layers,
              "experts": cfg.num_experts, "table_rows": rows, "geometry": "fixture", "k_map": {"layers": k_map}}
    if qwen4:
        record["model"] = ckpt.name
    layout.write_json_atomic(os.path.join(work, "converter.json"), record)
    return work
