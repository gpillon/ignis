"""The reduced head the packer's tests read (crates/artifact/tests/fixtures/qwen4_35b_a3b_work_mtp) is what
the head converter's own writers write today."""
import os

import head_fixture
import layout

TREE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "crates", "artifact", "tests", "fixtures",
                    "qwen4_35b_a3b_work_mtp")


def files(root):
    return {os.path.relpath(os.path.join(d, f), root).replace("\\", "/"): os.path.join(d, f)
            for d, _, names in os.walk(root) for f in names if f != ".gitattributes"}


def test_the_committed_head_is_what_the_writers_write(tmp_path):
    head_fixture.make(str(tmp_path))
    assert layout.verify_done(tmp_path / "mtp")
    made, committed = files(tmp_path), files(TREE)
    assert sorted(made) == sorted(committed) and len(made) > 30
    for name, path in made.items():
        with open(path, "rb") as a, open(committed[name], "rb") as b:
            assert a.read() == b.read(), name
