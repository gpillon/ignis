"""The n-gram table in INT4 groups of 32: fixed-size rows, the shard files, the hot-row list
(flash-next-layout.md §7).

A row is `dim` values, 160 on Flash-Next and 128 on Qwen4-35B-A3B: the first dim/2 bytes hold
the 4-bit codes (byte j: value 2j in the low nibble, 2j+1 in the high one), the rest the fp16
group scales, dim/32 of them. A value decodes to (nibble - 8) * scale. The scale is amax/7 rounded to the nearest fp16 and the codes are
computed against that fp16 scale, so quantizing a gathered row reproduces the stored row.
"""
import numpy as np
import torch

GROUP = 32


def row_bytes(dim):
    """The stored bytes of a row of `dim` values."""
    return dim // 2 + 2 * (dim // GROUP)


def _scales_and_codes(x):
    """x (n, dim) any float -> fp16 scales (n, dim/32) as float32 values, int codes (n, dim/32, 32)."""
    xs = x.float().reshape(x.shape[0], -1, GROUP)
    s = (xs.abs().amax(-1) / 7.0).to(torch.float16).float()
    safe = torch.where(s > 0, s, torch.ones_like(s))
    q = torch.round(xs / safe[..., None]).clamp_(-7, 7)
    q = torch.where(s[..., None] > 0, q, torch.zeros_like(q))
    return s, q


def encode_rows(x):
    """(n, dim) rows -> (n, row_bytes(dim)) uint8."""
    n, dim = x.shape
    s, q = _scales_and_codes(x)
    nib = (q.reshape(n, dim) + 8).to(torch.uint8)
    out = np.empty((n, row_bytes(dim)), dtype=np.uint8)
    out[:, :dim // 2] = (nib[:, 0::2] | (nib[:, 1::2] << 4)).numpy()
    out[:, dim // 2:] = s.to(torch.float16).numpy().view(np.uint8).reshape(n, -1)
    return out


def decode_rows(raw):
    """(n, row_bytes(dim)) uint8 -> (n, dim) float32 values."""
    raw = np.ascontiguousarray(raw)
    n = raw.shape[0]
    dim = raw.shape[1] * GROUP // row_bytes(GROUP)
    b = torch.from_numpy(raw[:, :dim // 2].astype(np.int16))
    q = torch.empty(n, dim)
    q[:, 0::2] = (b & 0xF) - 8
    q[:, 1::2] = (b >> 4) - 8
    s = torch.from_numpy(raw[:, dim // 2:].copy().view(np.float16).astype(np.float32))
    return (q.view(n, -1, GROUP) * s[..., None]).view(n, dim)


def fake_quant(emb, dim):
    """Gathered embeddings (..., 16 * dim) as the INT4 table stores them, in bf16."""
    shp = emb.shape
    s, q = _scales_and_codes(emb.reshape(-1, dim))
    return (q * s[..., None]).reshape(shp).to(torch.bfloat16)


def hot_rows(ids, cap_rows):
    """Row ids ranked by lookup count (descending), ties by row id (ascending), capped."""
    u, c = np.unique(np.asarray(ids).ravel(), return_counts=True)
    order = np.lexsort((u, -c))
    return u[order][:cap_rows].astype(np.uint32)
