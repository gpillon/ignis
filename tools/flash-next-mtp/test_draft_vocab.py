"""The draft vocabulary's list from a calibration corpus (CPU, no weights)."""
import array
import json
import os

import pytest

import draft_vocab


def write_corpus(root, chunks):
    os.makedirs(root, exist_ok=True)
    index = []
    for i, (kind, test, ids) in enumerate(chunks):
        name = f"c{i:03d}"
        with open(os.path.join(root, name + ".tokens.u32"), "wb") as f:
            array.array("I", ids).tofile(f)
        index.append({"name": name, "tokens": len(ids), "kind": kind, "cal": not test, "test": test})
    with open(os.path.join(root, "chunks.json"), "w") as f:
        json.dump({"chunks": index}, f)


def test_every_id_of_every_chunk_once_in_id_order(tmp_path):
    write_corpus(str(tmp_path), [("code", False, [7, 3, 7, 99]), ("de", True, [3, 12, 0])])
    out = tmp_path / "list.txt"
    assert draft_vocab.main(["--calib", str(tmp_path), "--vocab", "100", "--model", "m", "--out", str(out)]) == 0
    lines = out.read_text().splitlines()
    assert lines[5] == "vocab 100"
    gaps = [int(t) for line in lines[6:] for t in line.split()]
    assert gaps == [0, 3, 4, 5, 87], "ids 0, 3, 7, 12, 99 as gaps"
    assert all(line.startswith("#") for line in lines[:5])
    assert "2 chunks, 7 tokens" in lines[1]


def test_the_tokenizers_added_tokens_join_the_list(tmp_path):
    write_corpus(str(tmp_path), [("code", False, [5, 1])])
    tok = tmp_path / "tokenizer.json"
    tok.write_text(json.dumps({"added_tokens": [{"id": 90, "content": "<tool_call>"}, {"id": 5, "content": "x"}]}))
    out = tmp_path / "list.txt"
    assert draft_vocab.main(["--calib", str(tmp_path), "--vocab", "100", "--tokenizer", str(tok), "--model", "m",
                             "--out", str(out)]) == 0
    lines = out.read_text().splitlines()
    assert [int(t) for line in lines[6:] for t in line.split()] == [1, 4, 85]
    assert "its 2" in lines[2]


def test_the_tokenizers_first_ids_join_the_list(tmp_path):
    write_corpus(str(tmp_path), [("code", False, [50, 2])])
    out = tmp_path / "list.txt"
    assert draft_vocab.main(["--calib", str(tmp_path), "--vocab", "100", "--ids-below", "4", "--model", "m",
                             "--out", str(out)]) == 0
    lines = out.read_text().splitlines()
    assert [int(t) for line in lines[6:] for t in line.split()] == [0, 1, 1, 1, 47], "ids 0, 1, 2, 3, 50"
    assert "ids below 4" in lines[1]


def test_thirty_two_gaps_a_line():
    text = draft_vocab.render(list(range(70)), 100, "m", 70, 1)
    rows = text.splitlines()[6:]
    assert [len(r.split()) for r in rows] == [32, 32, 6]


def test_an_id_past_the_vocabulary_is_refused(tmp_path):
    write_corpus(str(tmp_path), [("code", False, [1, 2, 100])])
    with pytest.raises(ValueError, match="past the vocabulary of 100"):
        draft_vocab.main(["--calib", str(tmp_path), "--vocab", "100", "--model", "m", "--out", str(tmp_path / "x")])
