"""The draft vocabulary of a model the MTP head was converted for (GitHub #829): every token id of the
conversion's calibration corpus, the tokenizer's first ids (`--ids-below`: a byte-level BPE numbers its
tokens in the order it learned their merges, the most frequent first) and every added token of the
model's tokenizer (its chat markup, the tool call's among them), in id order, written as the text ignis
reads (crates/core/src/draft_vocab.rs): each number is its id's gap from the one before (the first, the
id itself).

The corpus is the one `convert_head.py` calibrated and tested the head on: its chunks' token files
(`<calib>/c*.tokens.u32`, `<calib>/chunks.json`), the corpus of
tools/flash-next-converter/corpus_manifest.json tokenized by the model's own tokenizer. Nothing is
downloaded and no weight is read.

    python tools/flash-next-mtp/draft_vocab.py --calib <work>/state/calib --vocab 248320 \\
        --tokenizer <frontend>/tokenizer.json --ids-below 65536 --model Qwen4-35B-A3B \\
        --out crates/core/data/qwen4_35b_a3b.draft-vocab.txt
"""
import argparse
import array
import json
import os

PER_LINE = 32


def corpus_ids(calib):
    """Each chunk's tokens (kind, test, ids), in the index's order."""
    with open(os.path.join(calib, "chunks.json")) as f:
        index = json.load(f)
    for chunk in index["chunks"]:
        ids = array.array("I")
        with open(os.path.join(calib, chunk["name"] + ".tokens.u32"), "rb") as f:
            ids.frombytes(f.read())
        yield chunk["kind"], bool(chunk["test"]), ids


def added_tokens(tokenizer):
    """The ids of a tokenizer.json's added tokens."""
    with open(tokenizer, encoding="utf-8") as f:
        return [t["id"] for t in json.load(f)["added_tokens"]]


def vocabulary(chunks, vocab, added=()):
    """The distinct ids of every chunk and `added`, sorted; an id past the vocabulary is refused."""
    seen = set(added)
    for _, _, ids in chunks:
        seen.update(ids)
    bad = sorted(t for t in seen if t >= vocab)
    if bad:
        raise ValueError(f"the corpus holds token ids past the vocabulary of {vocab}: {bad[:5]}")
    return sorted(seen)


def render(ids, vocab, model, tokens, chunks, added=0, below=0):
    lines = [
        f"# The draft vocabulary of {model}: the token ids a draft step scores (GitHub #829).",
        f"# Every id of the MTP head's conversion corpus ({chunks} chunks, {tokens} tokens), the tokenizer's ids below {below}",
        f"# and its {added} added tokens, in id order, made by tools/flash-next-mtp/draft_vocab.py; read by",
        "# crates/core/src/draft_vocab.rs.",
        "# Each number is its id's gap from the one before (the first, the id itself).",
        f"vocab {vocab}",
    ]
    gaps = [b - a for a, b in zip([0] + ids[:-1], ids)]
    for at in range(0, len(gaps), PER_LINE):
        lines.append(" ".join(str(g) for g in gaps[at:at + PER_LINE]))
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--calib", required=True)
    p.add_argument("--vocab", type=int, required=True)
    p.add_argument("--tokenizer", help="a tokenizer.json whose added tokens join the list")
    p.add_argument("--ids-below", type=int, default=0, help="the tokenizer's ids below this one join the list")
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    chunks = list(corpus_ids(a.calib))
    added = added_tokens(a.tokenizer) if a.tokenizer else []
    ids = vocabulary(chunks, a.vocab, list(added) + list(range(a.ids_below)))
    tokens = sum(len(c[2]) for c in chunks)
    with open(a.out, "w", newline="\n") as f:
        f.write(render(ids, a.vocab, a.model, tokens, len(chunks), len(added), a.ids_below))
    print(f"{len(ids)} token ids of {a.vocab} from {len(chunks)} chunks ({tokens} tokens) -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
