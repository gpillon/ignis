"""The CPU check of a derived checkpoint against its base: which changed tensors are the stated ones."""
import torch

import checkpoint
import source_diff

L = "model.language_model.layers."
NAMES = [f"{L}{n}.{t}" for n in range(6) for t in
         ("mlp.experts.down_proj", "mlp.experts.gate_up_proj", "mlp.shared_expert.down_proj.weight",
          "mlp.gate.weight", "self_attn.o_proj.weight", "linear_attn.out_proj.weight")] + \
        ["lm_head.weight", "mtp.layers.0.mlp.experts.down_proj", "model.visual.blocks.0.attn.proj.weight"]


def test_only_the_four_projections_that_write_to_the_residual_stream_have_a_place():
    assert source_diff.place(f"{L}7.self_attn.o_proj.weight") == (7, "attention output")
    assert source_diff.place(f"{L}12.linear_attn.out_proj.weight") == (12, "GDN output")
    assert source_diff.place(f"{L}3.mlp.shared_expert.down_proj.weight") == (3, "shared expert down")
    assert source_diff.place(f"{L}31.mlp.experts.down_proj") == (31, "routed experts down")
    for other in (f"{L}3.mlp.experts.gate_up_proj", f"{L}3.self_attn.q_proj.weight", "lm_head.weight",
                  "mtp.layers.0.mlp.experts.down_proj", "mtp.layers.0.self_attn.o_proj.weight",
                  "model.visual.blocks.0.attn.proj.weight"):
        assert source_diff.place(other) is None


def test_changed_tensors_are_counted_by_kind_and_layer():
    changed = [f"{L}{n}.mlp.experts.down_proj" for n in (2, 3, 4)] + [f"{L}3.self_attn.o_proj.weight",
                                                                      f"{L}4.linear_attn.out_proj.weight"]
    said = source_diff.judge(changed, range(2, 5), NAMES)
    assert said["by_kind"] == {"attention output": [3], "GDN output": [4], "shared expert down": [],
                               "routed experts down": [2, 3, 4]}
    assert said["other"] == []
    # what was stated and did not change is listed too
    assert f"{L}2.mlp.shared_expert.down_proj.weight" in said["unchanged"] and len(said["unchanged"]) == 12 - 5


def test_a_change_outside_the_stated_kinds_and_layers_is_named():
    changed = [f"{L}3.mlp.experts.down_proj", f"{L}5.mlp.experts.down_proj", f"{L}3.mlp.experts.gate_up_proj",
               "mtp.layers.0.mlp.experts.down_proj", "lm_head.weight"]
    said = source_diff.judge(changed, range(2, 5), NAMES)
    assert said["by_kind"]["routed experts down"] == [3]
    assert said["other"] == sorted(changed[1:])


def test_frontend_files_are_compared_from_where_each_checkpoint_keeps_them():
    base, derived = checkpoint.QWEN4_35B_A3B, checkpoint.QWEN4_35B_A3B_ABLITERATED
    published = {"tokenizer-compat/tokenizer.json": b"tok", "tokenizer-compat/chat_template.jinja": b"tpl"}
    theirs = {"tokenizer.json": b"tok", "chat_template.jinja": b"another template"}
    differ = source_diff.frontend_differences(derived, base, lambda p: theirs.get(p, b"same"),
                                              lambda p: published.get(p, b"same"))
    assert differ == ["chat_template.jinja"]


def test_a_range_of_layers_holds_both_its_ends():
    assert list(source_diff.layer_range("3-31")) == list(range(3, 32))


def test_tensors_are_compared_by_their_bytes_whatever_their_type():
    a = torch.tensor([1.5, float("nan"), -0.0], dtype=torch.bfloat16)
    assert torch.equal(source_diff.raw(a), source_diff.raw(a.clone()))            # a NaN is its own bytes
    assert not torch.equal(source_diff.raw(a), source_diff.raw(torch.tensor([1.5, float("nan"), 0.0], dtype=torch.bfloat16)))
    assert source_diff.raw(torch.zeros(3, 4, dtype=torch.float32)).numel() == 48
    assert source_diff.raw(torch.empty(0, dtype=torch.bfloat16)).numel() == 0
