"""CPU tests of publisher_reference.py's own logic (GitHub #813, #814), without torch or the publisher's code:
the config it hands SpecForge's decoder and the round trip it requires, the names it loads by, the tensors an
object of ignis's container stands for, the counts it prints, and the file it writes.

python -m pytest tools/dflash2-publisher-reference      or, without pytest:      python tools/dflash2-publisher-reference/test_publisher_reference.py
"""
import publisher_reference as pr

PUBLISHED = {
    "hidden_size": 8, "use_gemma_norm": False, "num_target_layers": None, "specforge_artifact": {"format": "sglang"},
    "rope_parameters": {"rope_theta": 10, "rope_type": "default", "use_fope": False},
    "dflash_config": {"block_size": 8, "mask_token": "<|MASK|>", "selector_rank": 4},
    "torch_dtype": "bfloat16", "dtype": "bfloat16",
}


def test_the_decoder_reads_the_published_config_without_the_fields_only_the_export_writes():
    payload, aside = pr.decoder_payload(PUBLISHED, {"hidden_size", "num_target_layers", "rope_parameters", "dflash_config",
                                                    "torch_dtype", "dtype"}, {"block_size", "selector_rank"})
    assert payload == {"hidden_size": 8, "rope_parameters": {"rope_theta": 10, "rope_type": "default"},
                       "dflash_config": {"block_size": 8, "selector_rank": 4}, "torch_dtype": "bfloat16", "dtype": "bfloat16"}
    assert sorted(aside) == ["dflash_config.mask_token", "num_target_layers", "rope_parameters.use_fope", "specforge_artifact",
                             "use_gemma_norm"]
    # A number of target layers the config states, or fope on, is read, not set aside.
    payload, _ = pr.decoder_payload(dict(PUBLISHED, num_target_layers=40, rope_parameters={"use_fope": True}),
                                    {"num_target_layers", "rope_parameters"}, set())
    assert payload["num_target_layers"] == 40 and payload["rope_parameters"] == {"use_fope": True}


def test_the_export_must_write_the_published_config_back():
    artifact = {"format": "sglang"}
    exported = {k: v for k, v in PUBLISHED.items() if k not in ("specforge_artifact", "torch_dtype", "dtype")}
    assert pr.round_trip_differences(dict(exported, quantization_config=None), PUBLISHED, artifact) == []
    assert pr.round_trip_differences(dict(exported, hidden_size=16), PUBLISHED, artifact) == ["hidden_size"]
    assert pr.round_trip_differences(exported, PUBLISHED, {"format": "other"}) == ["specforge_artifact"]
    assert pr.round_trip_differences(dict(exported, is_causal=True), PUBLISHED, artifact) == ["is_causal"]
    assert pr.round_trip_differences(exported, PUBLISHED, artifact, dtype="float32") == ["dtype", "torch_dtype"]
    # A quantization the export states is no absent one.
    assert pr.round_trip_differences(dict(exported, quantization_config={"q": 4}), PUBLISHED, artifact) == ["quantization_config"]


def test_the_file_loads_by_the_exports_renames_and_nothing_else():
    renamed = {"layers.0.w": "backbone.layers.0.w", "norm.weight": "backbone.final_norm.weight", "fc.weight": "fusion.fc.weight"}
    assert pr.model_names(renamed, ["fc.weight", "norm.weight", "layers.0.w"]) == {
        "fc.weight": "fusion.fc.weight", "norm.weight": "backbone.final_norm.weight", "layers.0.w": "backbone.layers.0.w"}
    for names in (["fc.weight", "norm.weight"], ["fc.weight", "norm.weight", "layers.0.w", "extra"]):
        try:
            pr.model_names(renamed, names)
        except ValueError as e:
            assert "not the model's" in str(e)
        else:
            raise AssertionError(f"{names} loaded")


def test_an_object_of_the_container_is_the_publishers_tensors_stacked_by_rows():
    assert pr.object_sources("dflash2/feature_projection") == ["fc.weight"]
    assert pr.object_sources("dflash2/selector/successor") == ["candidate_selector.successor_codebook"]
    assert pr.object_sources("dflash2/layers/3/attention/query_key_value") == [
        "layers.3.self_attn.q_proj.weight", "layers.3.self_attn.k_proj.weight", "layers.3.self_attn.v_proj.weight"]
    assert pr.object_sources("dflash2/layers/0/mlp/gate_up") == ["layers.0.mlp.gate_proj.weight", "layers.0.mlp.up_proj.weight"]
    assert pr.object_sources("dflash2/layers/4/mlp/conv_base") == ["layers.4.mlp_conv.base_kernel"]
    for name in ("dflash2/layers/0/attention/unknown", "dflash2/other", "embed_tokens.weight"):
        try:
            pr.object_sources(name)
        except ValueError as e:
            assert name in str(e)
        else:
            raise AssertionError(f"{name} has sources")
    # Qwen4's q, k, v: 2048 + 256 + 256 rows.
    assert pr.row_spans([2048, 256, 256]) == [(0, 2048), (2048, 2304), (2304, 2560)]


def test_the_target_picks_accept_the_leading_drafts_along_the_text():
    # crates/core/src/dflash2_reference.rs's own cases.
    tokens, picks = [10, 11, 12, 13, 14, 15], [11, 12, 13, 99, 15, 16]
    assert pr.accepted_by_picks([12, 13, 7], 1, tokens, picks) == 2
    assert pr.accepted_by_picks([5, 13, 99], 1, tokens, picks) == 0
    assert pr.accepted_by_picks([12, 13, 99], 1, tokens, picks) == 3
    assert pr.accepted_by_picks([12, 13, 99, 15], 1, tokens, picks) is None
    assert pr.accepted_by_picks([16, 17], 5, tokens, picks) is None
    assert pr.accepted_by_picks([0, 17], 5, tokens, picks) == 0
    assert pr.confirmed([1, 2, 3], [1, 2, 4, 5]) == 2 and pr.confirmed([1], []) == 0


def test_runners_up_follow_the_heads_order_past_the_candidates():
    assert pr.runners_up([5, 1, 9, 2, 7, 3], [1, 2], count=3) == [5, 9, 7]
    try:
        pr.runners_up([1, 2, 3], [1], count=3)
    except ValueError as e:
        assert "2 runners-up" in str(e)
    else:
        raise AssertionError("too short an order")
    assert pr.first_difference([1, 2, 3], [1, 2, 3]) is None and pr.first_difference([1, 2, 3], [1, 4, 3]) == 1


def test_the_file_lists_every_columns_logits_and_runners_up_and_groups_by_text():
    record = {"text": "t", "position": 9, "anchor": 5, "drafts": [1, 2], "candidates": [[1] * 16] * 2, "scores": [[0.0] * 16] * 2,
              "logits": [[0.0] * 16] * 2, "runners_up": [[[3, 0.0, 0.0]] * 16] * 2}
    file = pr.reference({"producer": "p", "publisher": True, "drafter": {}, "target": {}, "taps": "x"}, 2, [record])
    assert file["format"] == "ignis-dflash2-reference-v1" and file["window"] == 2 and file["publisher"] is True
    try:
        pr.reference({}, 2, [dict(record, runners_up=[])])
    except ValueError as e:
        assert "runners_up" in str(e)
    else:
        raise AssertionError("a record without runners-up")
    records = [{"text": "b", "position": 9}, {"text": "a", "position": 4}, {"text": "b", "position": 2}]
    assert pr.by_text(records) == {"b": [2, 0], "a": [1]}


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
    print(f"{len(tests)} passed")
