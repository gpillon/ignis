"""The reduced work trees the packer's tests read (crates/artifact/tests/fixtures): each is what the
converter's own writers write today."""
import json
import os

import pytest

import checkpoint
import fixture
import layout
import table

TREES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "crates", "artifact", "tests", "fixtures")


def files(root):
    return {os.path.relpath(os.path.join(d, f), root).replace("\\", "/"): os.path.join(d, f)
            for d, _, names in os.walk(root) for f in names if f != ".gitattributes"}


def published(tree):
    """The published frontend, from the tree's own copy of it."""
    def read(path):
        with open(os.path.join(TREES, tree, "frontend", os.path.basename(path)), "rb") as f:
            return f.read()
    return read


@pytest.mark.parametrize("ckpt,tree", [(checkpoint.FLASH_NEXT, "flash_next_work"),
                                       (checkpoint.QWEN4_35B_A3B, "qwen4_35b_a3b_work")])
def test_the_committed_tree_is_what_the_writers_write(tmp_path, ckpt, tree):
    fixture.make_reduced(str(tmp_path), ckpt, published(tree))
    made, committed = files(tmp_path), files(os.path.join(TREES, tree))
    assert sorted(made) == sorted(committed)
    for name, path in made.items():
        with open(path, "rb") as a, open(committed[name], "rb") as b:
            assert a.read() == b.read(), name


def test_the_reduced_qwen4_35b_a3b_is_one_block_of_the_model_at_small_sizes(tmp_path):
    fixture.make_reduced(str(tmp_path), checkpoint.QWEN4_35B_A3B, published("qwen4_35b_a3b_work"))
    text = json.loads((tmp_path / "frontend" / "config.json").read_text())["text_config"]
    g = checkpoint.Geometry.of(text)
    assert [kind == "linear_attention" for kind in text["layer_types"]] == [True] * 3 + [False]
    classes = set()
    for L in range(g.layers):
        d = tmp_path / "layers" / f"L{L:02d}"
        assert layout.verify_done(d)
        classes |= {(e.proj, e.k2) for e in layout.read_index(d / "experts.idx", g.shapes)}
    assert len(classes) == 8
    # 512 rows of the model's own width, in two parts
    assert [(tmp_path / "ngram" / "table" / f"shard_00{n}.int4").stat().st_size for n in (0, 1)] == [256 * 72] * 2
    assert g.row_dim == 128 and table.row_bytes(g.row_dim) == 72


def test_a_reduced_tokenizer_gives_the_published_ids_on_its_texts():
    from tokenizers import Tokenizer
    with open(os.path.join(TREES, "qwen4_35b_a3b_work", "frontend", "tokenizer.json"), "rb") as f:
        raw = f.read()
    small = Tokenizer.from_str(raw.decode())
    # the ids README-tokenizer.md prints for its example, at the pinned revision
    assert small.encode("Write a Python function to merge two sorted linked lists.").ids == \
        [7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13]
    assert small.encode("Reasoning effort is set to high.").ids == [24342, 286, 4879, 369, 716, 310, 1496, 13]
    assert small.encode("<|im_start|>assistant\n<think>").ids == [248045, 74455, 198, 248068]
    # reducing it again for the same texts changes nothing
    assert fixture.reduce_tokenizer(raw, fixture.TOKENIZER_TEXTS) == raw
