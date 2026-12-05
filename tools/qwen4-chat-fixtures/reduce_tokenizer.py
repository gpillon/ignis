"""Reduce Qwen4's published tokenizer to what the recorded conversations can need (#802).

  python reduce_tokenizer.py <tokenizer-compat/tokenizer.json> <fixture dir>

The texts are the cases' own, and each case's whole rendered prompt as well: a prompt tokenized whole, by
mistake, must find the tokens it would find in the published file, and so fail on its ids.
"""
import json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "flash-next-converter"))
from fixture import reduce_tokenizer
from tokenizers import Tokenizer

published, d = sys.argv[1], sys.argv[2]


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, (list, dict)):
        for v in value.values() if isinstance(value, dict) else value:
            yield from strings(v)


with open(os.path.join(d, "cases.json"), encoding="utf-8") as f:
    cases = json.load(f)
recorded = [case for group in ("chat", "tools", "images", "parse") for case in cases[group]]
texts = [s for case in recorded for s in strings(case)]
full = Tokenizer.from_file(published)
texts += [full.decode(case["ids"], skip_special_tokens=False) for case in recorded if "ids" in case]
texts += ["system\n", "user\n", "assistant\n", "tool\n", "\n", "\n\n"]
with open(published, "rb") as f:
    small = reduce_tokenizer(f.read(), ["\n".join(texts)])  # joined, so the published file is parsed once
with open(os.path.join(d, "tokenizer.json"), "wb") as f:
    f.write(small)
print(len(texts), "texts,", len(small), "bytes")
