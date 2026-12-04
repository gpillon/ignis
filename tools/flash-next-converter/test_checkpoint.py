"""The checkpoints the converter takes: where they are published and the dimensions their configs state."""
import json
import os

import pytest

import checkpoint

CONFIGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "crates", "artifact", "tests",
                       "fixtures", "configs")


def config(name):
    with open(os.path.join(CONFIGS, name), encoding="utf-8") as f:
        return json.load(f)["text_config"]


def test_the_published_configs_give_each_checkpoints_own_dimensions():
    g = checkpoint.Geometry.of(config("qwen4_35b_a3b.json"))
    assert (g.layers, g.hidden, g.streams, g.ngram_layer) == (40, 2048, 4, 1)
    assert (g.experts, g.experts_per_token, g.expert_width) == (256, 8, 512)
    assert (g.row_dim, g.table_shards) == (128, 128)
    assert g.shapes == {"gu": (2048, 1024), "dn": (512, 2048)}          # (in, out), as exllamav3 takes them
    assert g == checkpoint.QWEN4_35B_A3B.geometry
    assert checkpoint.Geometry.of(config("qwen3_8_flash_next.json")) == checkpoint.FLASH_NEXT.geometry


def test_a_config_of_other_dimensions_is_named_by_the_ones_that_differ():
    other = checkpoint.Geometry.of(config("qwen3_8_flash_next.json"))
    said = checkpoint.QWEN4_35B_A3B.geometry.differences(other)
    assert "hidden 2560, not 2048" in said and "experts 512, not 256" in said
    assert "streams" not in said
    assert checkpoint.FLASH_NEXT.geometry.differences(other) == ""


def test_a_config_without_a_dimension_is_refused_by_its_name():
    for field in ("hidden_size", "num_experts", "num_experts_per_tok", "moe_intermediate_size", "ple_embed_dim",
                  "split_ngram_parts"):
        text = config("qwen4_35b_a3b.json")
        del text[field]
        with pytest.raises(ValueError, match=field):
            checkpoint.Geometry.of(text)


def test_qwen4_35b_a3bs_tokenizer_and_template_come_from_where_the_published_model_keeps_them(tmp_path):
    asked = []

    def read(path):
        asked.append(path)
        return path.encode()
    checkpoint.write_frontend(str(tmp_path), checkpoint.QWEN4_35B_A3B, read)
    # the container's names are the reader's, whichever checkpoint they come from
    assert (tmp_path / "tokenizer.json").read_bytes() == b"tokenizer-compat/tokenizer.json"
    assert (tmp_path / "chat_template.jinja").read_bytes() == b"tokenizer-compat/chat_template.jinja"
    assert (tmp_path / "tokenizer_config.json").read_bytes() == b"tokenizer-compat/tokenizer_config.json"
    assert (tmp_path / "generation_config.json").read_bytes() == b"generation_config.json"
    assert len(asked) == 7
    asked.clear()
    checkpoint.write_frontend(str(tmp_path), checkpoint.FLASH_NEXT, read)
    assert not [p for p in asked if "/" in p]
