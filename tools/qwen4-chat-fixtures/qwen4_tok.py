"""Qwen4's reference tokenizer rebuilt from the published files, without transformers.

Loads `tiktoken.model` (ranks) and the special names from `tokenizer_config.json`, as
`tokenization_qwen4.py` (revision 849378c8) does: base ranks 0..248043, then 276 special/reserved slots.
`tokenize_segment(text, allow_special=)` and `decode` are the two methods `encoding_qwen4.py` needs.
"""
import base64, json, os
import tiktoken

PAT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
       r"|\s*[\r\n]+|\s+(?!\S)|\s+")


class Tok:
    def __init__(self, d):
        ranks = {}
        for line in open(os.path.join(d, "tiktoken.model"), "rb"):
            if line.strip():
                t, r = line.split()
                ranks[base64.b64decode(t)] = int(r)
        cfg = json.load(open(os.path.join(d, "tokenizer_config.json"), encoding="utf-8"))
        assert cfg["pretokenize_regex"] == PAT
        known = {int(i): t["content"] for i, t in cfg["added_tokens_decoder"].items()}
        n = len(ranks)
        self.special = {known.get(i, f"<|reserved_token_{i}|>"): i for i in range(n, n + 276)}
        self.model = tiktoken.Encoding("qwen4", pat_str=PAT, mergeable_ranks=ranks, special_tokens=self.special)
        assert self.model.n_vocab == 248320, self.model.n_vocab

    def tokenize_segment(self, text, *, allow_special=False):
        return self.model.encode(text, allowed_special="all") if allow_special else \
            self.model.encode(text, disallowed_special=())

    def decode(self, ids, **kw):
        return self.model.decode([ids] if isinstance(ids, int) else list(ids))
