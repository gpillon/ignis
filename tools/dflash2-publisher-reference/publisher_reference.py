"""Reference drafts of Qwen4-35B-A3B's DFlash2 drafter from the drafter's publisher's code (GitHub #813, #814).

The drafter's model card names the publisher's code, SpecForge at a pinned commit; this tool runs its DFlash2
model (`specforge/modeling/draft/models/dflash2.py`, eager attention, in BF16 on the CPU) and its candidate
selector (`heads/candidate_selector.py`: the head's top 16, `greedy_path`) on ignis's recorded taps, and writes
what it proposes in `ignis-dflash2-reference-v1` (`crates/core/src/dflash2_reference.rs`), the file #814's GPU
test holds ignis to. The publisher's code is not installed: its checkout is an argument, and its commit is
checked. Nothing here is the publisher's code; what it runs of it is named in the file's `producer`.

    python -I -B publisher_reference.py --specforge <checkout> --weights converted|original --out <file.json>
        [--taps H:/qwen4-dflash2/taps] [--anchors-from H:/qwen4-dflash2/reference/fp64-oracle.json]
        [--source H:/qwen4-dflash2/source] [--qwen4-dir F:/ai/models/Qwen4-35B-A3B-ignis] [--threads 4]

- **Config.** The published `config.json` is SpecForge's serving export, which its loader refuses; SpecForge's
  own decoder of such configs (`scripts/legacy_checkpoint`) reads it once the fields only the export writes are
  set aside, and the run goes on only if SpecForge's exporter writes the published file back from the result.
- **Weights.** `original`: the publisher's BF16 file (its sha256 checked). `converted`: ignis's drafter
  container, its NVFP4 matrices decoded by the converter's own reader (`tools/27b-nvfp4-converter`'s
  `nvfp4_unlayout` and `nvfp4_dequantize`, FP32) and rounded to BF16, split back into the publisher's tensors
  (q, k and v stacked by rows, gate and up too); its BF16 objects must be the publisher's bytes, and each NVFP4
  one as far from the publisher's as the conversion recorded. Either way the names are SpecForge's serving
  renames, reversed, and the load is strict.
- **Target.** The embedding and the head are the main container's FP8 rows, decoded to BF16 by
  `tools/flash-next-converter/fp8.py`, as ignis serves them.
- **Inputs.** At each record of `--anchors-from` (its text, position and anchor) the block is the anchor and
  seven mask tokens, and the context the text's taps before the position, laid out as SpecForge's training
  does (`algorithms/objectives/inputs.py`, `prepare_blocks`): one forward a text, every anchor a block, at
  absolute positions, the window the config's own.

It prints how many records propose what `--anchors-from` proposed, and the drafts the target's greedy picks
accept, a proposal. Bounded host work: `--threads` (default 4). No GPU, no network, no secret.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

SPECFORGE_COMMIT = "9d585d675ad21c83adb2a33b15d74dc0aba17d85"
SOURCE_SHA256 = "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"
FORMAT = "ignis-dflash2-reference-v1"
CANDIDATES = 16
QWEN4_DIR = "F:/ai/models/Qwen4-35B-A3B-ignis"
MAIN_FILE = "qwen4_35b_a3b_trellis_3p0-v2.ninfer"
DRAFTER_FILE = "qwen4_35b_a3b_dflash2_nvfp4-v2.ninfer"
TOOLS = Path(__file__).resolve().parent.parent

# What only SpecForge's serving export writes, which its decoder of such configs does not read. The
# exporter writes each back (the round trip checks it).
EXPORT_ONLY = {"use_fope": False, "num_target_layers": None}


def decoder_payload(published, top_fields, method_fields):
    """The published config as SpecForge's decoder reads it, and what was set aside: top-level and
    `dflash_config` fields the decoder does not know, a rope's `use_fope` false, a null `num_target_layers`."""
    payload, aside = {}, []
    for name, value in published.items():
        if name not in top_fields or (name in EXPORT_ONLY and value == EXPORT_ONLY[name]):
            aside.append(name)
        else:
            payload[name] = value
    method = published.get("dflash_config") or {}
    payload["dflash_config"] = {k: v for k, v in method.items() if k in method_fields}
    aside += [f"dflash_config.{k}" for k in method if k not in method_fields]
    for rope in ("rope_parameters", "rope_scaling"):
        if isinstance(payload.get(rope), dict) and payload[rope].get("use_fope") is False:
            payload[rope] = {k: v for k, v in payload[rope].items() if k != "use_fope"}
            aside.append(f"{rope}.use_fope")
    return payload, aside


def round_trip_differences(exported, published, artifact, dtype="bfloat16"):
    """Where SpecForge's export of the decoded config is not the published file. The writer adds the
    artifact's metadata and the weights' dtype; the export's null `quantization_config` stands for an absent
    one."""
    written = dict(exported)
    written["specforge_artifact"] = artifact
    written["torch_dtype"] = written["dtype"] = dtype
    if written.get("quantization_config", 0) is None and "quantization_config" not in published:
        del written["quantization_config"]
    return sorted(k for k in set(written) | set(published) if written.get(k, "<absent>") != published.get(k, "<absent>"))


def model_names(renamed, names):
    """The model's parameter of each of the file's tensor `names`. `renamed` is SpecForge's export renaming
    (`serving_weights`, which refuses a collision) applied to the model's own names: serving name -> model
    name. Refused where the file's names are not exactly the export's."""
    missing, extra = sorted(set(names) - set(renamed)), sorted(set(renamed) - set(names))
    if missing or extra:
        raise ValueError(f"the file's tensors are not the model's: none for {missing}, none in the file for {extra}")
    return {name: renamed[name] for name in names}


def object_sources(name):
    """The publisher's tensors an object of ignis's drafter container is made of, stacked by rows in this
    order (`tools/27b-nvfp4-converter/recipe.py`, `drafter_recipes`)."""
    whole = {
        "dflash2/feature_projection": "fc.weight",
        "dflash2/context_norm": "hidden_norm.weight",
        "dflash2/final_norm": "norm.weight",
        "dflash2/selector/hidden": "candidate_selector.hidden_projection.weight",
        "dflash2/selector/predecessor": "candidate_selector.predecessor_codebook",
        "dflash2/selector/successor": "candidate_selector.successor_codebook",
    }
    if name in whole:
        return [whole[name]]
    rest = name.removeprefix("dflash2/layers/")
    if rest == name or "/" not in rest:
        raise ValueError(f"{name}: no tensor of the publisher's stands for it")
    layer, what = rest.split("/", 1)
    parts = {
        "input_norm": ["input_layernorm.weight"],
        "attention/query_key_value": ["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"],
        "attention/query_norm": ["self_attn.q_norm.weight"],
        "attention/key_norm": ["self_attn.k_norm.weight"],
        "attention/output": ["self_attn.o_proj.weight"],
        "attention/conv_base": ["attention_conv.base_kernel"],
        "attention/conv_proj": ["attention_conv.kernel_projection.weight"],
        "post_attention_norm": ["post_attention_layernorm.weight"],
        "mlp/gate_up": ["mlp.gate_proj.weight", "mlp.up_proj.weight"],
        "mlp/down": ["mlp.down_proj.weight"],
        "mlp/conv_base": ["mlp_conv.base_kernel"],
        "mlp/conv_proj": ["mlp_conv.kernel_projection.weight"],
    }.get(what)
    if parts is None:
        raise ValueError(f"{name}: no tensor of the publisher's stands for it")
    return [f"layers.{layer}.{part}" for part in parts]


def row_spans(rows):
    """(first, end) rows of each of `rows`' tensors in their stack."""
    spans, at = [], 0
    for count in rows:
        spans.append((at, at + count))
        at += count
    return spans


def accepted_by_picks(drafts, position, tokens, picks):
    """`crates/core/src/dflash2_reference.rs`'s: the leading drafts the target's greedy picks accept along
    the text, or None where the text leaves the drafts' path, or ends, before one is refused."""
    for j, draft in enumerate(drafts):
        if j > 0 and (position + j >= len(tokens) or tokens[position + j] != drafts[j - 1]):
            return None
        if position + j >= len(picks):
            return None
        if draft != picks[position + j]:
            return j
    return len(drafts)


def confirmed(drafts, following):
    """The leading drafts the text itself goes on with (#814's GPU test's)."""
    count = 0
    for draft, token in zip(drafts, following):
        if draft != token:
            break
        count += 1
    return count


def runners_up(order, candidates, count=CANDIDATES):
    """The first `count` tokens of the head's `order` that are not among the `candidates`."""
    chosen = set(candidates)
    out = [token for token in order if token not in chosen][:count]
    if len(out) < count:
        raise ValueError(f"the head's order lists {len(out)} runners-up, not {count}")
    return out


def first_difference(ours, theirs):
    """The first column where two proposals differ, or None."""
    return next((i for i, (a, b) in enumerate(zip(ours, theirs)) if a != b), None)


def reference(provenance, window, records):
    """The `ignis-dflash2-reference-v1` object; every column of every record lists its logits and runners-up."""
    for r in records:
        for field in ("candidates", "scores", "logits", "runners_up"):
            if len(r[field]) != window:
                raise ValueError(f"{r['text']} at {r['position']}: {len(r[field])} columns of {field}, not {window}")
    return {"format": FORMAT, **provenance, "window": window, "records": records}


def by_text(records):
    """The records' indices grouped by text, in the order texts first appear, positions ascending."""
    groups = {}
    for i, r in enumerate(records):
        groups.setdefault(r["text"], []).append(i)
    return {text: sorted(ids, key=lambda i: records[i]["position"]) for text, ids in groups.items()}


# ---- the run (torch from here on) ----

def load_file_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def specforge_commit(src):
    head = (Path(src) / ".git" / "HEAD").read_text().strip()
    if head != SPECFORGE_COMMIT:
        raise SystemExit(f"{src} is at {head}, not the pinned SpecForge {SPECFORGE_COMMIT}")
    return head


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def bf16_tensor(raw, shape):
    import torch
    return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(shape).clone()


def draft_config(published, target_text_config):
    """SpecForge's DraftConfig of the published config, checked by writing it back."""
    from scripts.legacy_checkpoint.codec import decode_legacy_config
    from scripts.legacy_checkpoint.codec.context import _COMMON_FIELDS, _TOP_FIELDS
    from scripts.legacy_checkpoint.codec.dflash import _DFLASH2_FIELDS
    from specforge.checkpoint.formats.sglang import artifact_metadata, convert_config

    payload, aside = decoder_payload(published, _TOP_FIELDS, _COMMON_FIELDS | _DFLASH2_FIELDS)
    config = decode_legacy_config(payload, target_config=target_text_config)
    differences = round_trip_differences(convert_config(config), published, artifact_metadata())
    if differences:
        raise SystemExit(f"SpecForge's export of the decoded config differs from the published one at {differences}")
    print(f"config: decoded with {aside} set aside; SpecForge's export writes the published config.json back", file=sys.stderr)
    return config


def publisher_tensors(source):
    from safetensors.torch import load_file
    path = Path(source) / "model.safetensors"
    digest = sha256(path)
    if digest != SOURCE_SHA256:
        raise SystemExit(f"{path}: sha256 {digest}, not the pinned revision's {SOURCE_SHA256}")
    return load_file(str(path)), digest


def converted_tensors(drafter, publisher, recorded_errors):
    """The publisher's tensors as ignis's converted container holds them, in BF16."""
    import torch
    encode = sys.modules["encode"]
    out = {}
    for o in drafter.objects:
        if o["kind"] != "tensor":
            continue
        name, shape = o["name"], tuple(o["shape"])
        sources = object_sources(name)
        stacked = torch.cat([publisher[s].reshape(publisher[s].shape[0], -1) for s in sources]).reshape(shape)
        raw = drafter.read(name)
        if o["format"] == "BF16":
            value = bf16_tensor(raw, shape)
            if not torch.equal(value.view(torch.int16), stacked.view(torch.int16)):
                raise SystemExit(f"{name}: the container's BF16 bytes are not the publisher's")
        elif o["format"] == "NVFP4":
            packed, scales, divisor = encode.nvfp4_unlayout(raw, shape)
            decoded = encode.nvfp4_dequantize(packed, scales, divisor)
            reference = stacked.double()
            error = ((decoded.double() - reference).norm() / reference.norm()).item()
            recorded = recorded_errors[name]
            if abs(error - recorded) > 1e-5 * recorded:
                raise SystemExit(f"{name}: {error:.7f} off the publisher's, the conversion recorded {recorded:.7f}")
            value = decoded.to(torch.bfloat16)
        else:
            raise SystemExit(f"{name}: {o['format']} is no format of the drafter's")
        rows = [publisher[s].shape[0] for s in sources]
        for s, (first, end) in zip(sources, row_spans(rows)):
            out[s] = value.reshape(sum(rows), -1)[first:end].reshape(publisher[s].shape).contiguous()
    if set(out) != set(publisher):
        raise SystemExit(f"the container's objects do not make the publisher's tensors: {sorted(set(out) ^ set(publisher))}")
    return out


def target_tables(main):
    fp8 = load_file_module("ignis_fp8_rows", TOOLS / "flash-next-converter" / "fp8.py")
    tables = {}
    for name in ("embed_tokens.weight", "lm_head.weight"):
        o = main.by_name[name]
        if (o["format"], o["layout"]) != ("FP8_E4M3FN_ROW_BF16S", "row-scale-v1"):
            raise SystemExit(f"{name} is {o['format']} / {o['layout']}, not the FP8 rows fp8.py decodes")
        tables[name] = fp8.decode(main.read(name), tuple(o["shape"]))
    return tables


def read_u32(path):
    import numpy as np
    return np.fromfile(path, dtype="<u4").tolist()


def propose(model, config, taps_dir, text, records):
    """The publisher's model's proposals at `records` (one text's, positions ascending), one forward."""
    import torch
    from specforge.modeling.draft.layers.attention.masks import AttentionLayout, ContextBlocks
    from specforge.modeling.draft.layers.inputs import LayerInputs

    spec = config.spec_config
    block = spec.block.num_model_slots
    window = config.attention_configs[config.layer_types[0]].sliding_window
    width = len(spec.target_features.target_layer_ids) * spec.target_features.hidden_size
    positions = [r["position"] for r in records]
    first, last = max(0, positions[0] - window), positions[-1]
    taps = Path(taps_dir) / f"{text}.taps.bf16"
    with open(taps, "rb") as f:
        f.seek(first * width * 2)
        raw = f.read((last - first) * width * 2)
    features = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(1, last - first, width)
    n = len(records)
    ids = torch.full((1, n * block), spec.target_features.mask_token_id, dtype=torch.long)
    ids[0, ::block] = torch.tensor([r["anchor"] for r in records])
    query = (torch.tensor(positions)[:, None] + torch.arange(block)).reshape(1, -1)
    keys = torch.cat((torch.arange(first, last)[None], query), dim=1)
    layout = AttentionLayout(
        query_positions=query,
        key_positions=keys,
        context_blocks=ContextBlocks(
            block_size=block,
            context_lengths=torch.tensor([[p - first for p in positions]]),
            context_valid=torch.ones(1, last - first, dtype=torch.bool),
            active_blocks=torch.ones(1, n, dtype=torch.bool),
        ),
    )
    inputs = tuple(LayerInputs(position_ids=keys, attention_layout=layout) for _ in config.layer_types)
    out = model(ids, features, inputs)
    hidden = out.hidden_states.reshape(n, block, -1)[:, 1:]
    logits = out.logits.reshape(n, block, -1)[:, 1:]
    # The candidates as SpecForge takes them (`algorithms/metrics/dflash.py`): the head's top k.
    values, candidates = logits.topk(spec.selector_top_k, dim=-1)
    _, wide = logits.topk(3 * CANDIDATES, dim=-1)
    anchors = torch.tensor([r["anchor"] for r in records])
    selector = model.candidate_selector
    drafts = selector.greedy_path(candidate_ids=candidates, unary_logits=values, hidden_states=hidden, anchor_token_ids=anchors)
    runner_ids = torch.tensor([[runners_up(wide[i, s].tolist(), candidates[i, s].tolist()) for s in range(block - 1)] for i in range(n)])
    runner_logits = logits.gather(-1, runner_ids)
    scores, runner_scores = [], []
    for s in range(block - 1):
        # greedy_path's own call at this column (the same shapes, so the same numbers), and the runners-up's.
        predecessor = anchors if s == 0 else drafts[:, s - 1]
        score = lambda ids_, unary: selector.score_candidates(
            candidate_ids=ids_, unary_logits=unary, hidden_states=hidden[:, s], predecessor_ids=predecessor).float()
        column = score(candidates[:, s], values[:, s])
        if not torch.equal(candidates[:, s].gather(1, column.argmax(-1, keepdim=True))[:, 0], drafts[:, s]):
            raise SystemExit(f"{text} column {s}: greedy_path's picks are not its scores' best")
        scores.append(column)
        runner_scores.append(score(runner_ids[:, s], runner_logits[:, s]))
    proposals = []
    for i, r in enumerate(records):
        proposals.append({
            "text": text, "position": r["position"], "anchor": r["anchor"],
            "drafts": [int(x) for x in drafts[i]],
            "candidates": [[int(x) for x in column] for column in candidates[i]],
            "scores": [[float(x) for x in scores[s][i]] for s in range(block - 1)],
            "logits": [[float(x) for x in column] for column in values[i]],
            "runners_up": [[[int(t), float(l), float(sc)] for t, l, sc in zip(runner_ids[i, s], runner_logits[i, s], runner_scores[s][i])]
                           for s in range(block - 1)],
        })
    return proposals


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--specforge", required=True, help="the SpecForge checkout at the pinned commit")
    parser.add_argument("--weights", required=True, choices=("converted", "original"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--taps", default="H:/qwen4-dflash2/taps")
    parser.add_argument("--anchors-from", default="H:/qwen4-dflash2/reference/fp64-oracle.json")
    parser.add_argument("--source", default="H:/qwen4-dflash2/source", help="the publisher's config.json and model.safetensors")
    parser.add_argument("--qwen4-dir", default=QWEN4_DIR)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)

    commit = specforge_commit(args.specforge)
    # The checkout last, so that nothing installed is shadowed by it.
    sys.path.append(str(Path(args.specforge)))
    sys.path.insert(0, str(TOOLS / "27b-nvfp4-converter"))
    import container
    import encode  # noqa: F401 (converted_tensors reads it from sys.modules)
    import torch
    import transformers
    from specforge.checkpoint.formats.sglang.converters import serving_weights
    from specforge.modeling import build_draft_model

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    started = time.time()
    qwen4 = Path(args.qwen4_dir)
    main_container = container.Container(qwen4 / MAIN_FILE)
    drafter = container.Container(qwen4 / DRAFTER_FILE)
    published = json.loads((Path(args.source) / "config.json").read_text())
    if json.loads(drafter.read("dflash2/config.json")) != published:
        raise SystemExit("the drafter container's config.json is not the publisher's")
    target_text = json.loads(main_container.read("frontend/config.json"))["text_config"]
    config = draft_config(published, target_text)

    publisher, digest = publisher_tensors(args.source)
    if args.weights == "original":
        tensors = publisher
        weights = f"the publisher's BF16 drafter, {Path(args.source) / 'model.safetensors'} (sha256 {digest})"
    else:
        recorded = json.loads((qwen4 / f"{DRAFTER_FILE}.conversion.json").read_text())["nvfp4"]["relative_frobenius_error"]
        tensors = converted_tensors(drafter, publisher, recorded)
        weights = (f"ignis's converted container {DRAFTER_FILE}: its NVFP4 matrices decoded by tools/27b-nvfp4-converter/"
                   "encode.py's nvfp4_unlayout and nvfp4_dequantize and rounded to BF16, its BF16 objects as stored")
    del publisher

    model = build_draft_model(config, backend="eager", dtype=torch.bfloat16).eval()
    names = model.state_dict().keys()
    model_of = model_names(serving_weights(config, {k: k for k in names}), tensors.keys())
    model.load_state_dict({model_of[s]: t for s, t in tensors.items()}, strict=True)
    exported = serving_weights(config, model.state_dict())
    if any(not torch.equal(exported[s].view(torch.int16), t.view(torch.int16)) for s, t in tensors.items()):
        raise SystemExit("SpecForge's export of the loaded model is not the weights loaded")
    tables = target_tables(main_container)
    model.embed_tokens.load_target_weight(tables.pop("embed_tokens.weight"))
    model.lm_head.load_target_weight(tables.pop("lm_head.weight"))
    print(f"loaded in {time.time() - started:.0f} s: {len(tensors)} tensors, {args.weights}", file=sys.stderr)

    given = json.loads(Path(args.anchors_from).read_text())
    if given.get("format") != FORMAT:
        raise SystemExit(f"{args.anchors_from} is not {FORMAT}")
    groups = by_text(given["records"])
    records, same, columns = [None] * len(given["records"]), 0, {}
    accepted = judged = unknown = 0
    with torch.inference_mode():
        for text, at in groups.items():
            t0 = time.time()
            tokens = read_u32(Path(args.taps) / f"{text}.tokens.u32")
            picks = read_u32(Path(args.taps) / f"{text}.argmax.u32")
            wanted = [given["records"][i] for i in at]
            for r in wanted:
                if tokens[r["position"]] != r["anchor"]:
                    raise SystemExit(f"{text} at {r['position']}: the anchor {r['anchor']} is not the text's token")
            for i, proposal in zip(at, propose(model, config, args.taps, text, wanted)):
                records[i] = proposal
                p = proposal["position"]
                column = first_difference(proposal["drafts"], given["records"][i]["drafts"])
                same += column is None
                if column is not None:
                    columns[column] = columns.get(column, 0) + 1
                taken = accepted_by_picks(proposal["drafts"], p, tokens, picks)
                if taken is None:
                    unknown += 1
                else:
                    accepted, judged = accepted + taken, judged + 1
                print(f"{text} at {p}: drafts {proposal['drafts']}, text {tokens[p + 1:p + 8]}, "
                      f"{'as' if column is None else f'apart at column {column} from'} {args.anchors_from}'s, "
                      f"the target's picks accept {taken}", file=sys.stderr)
            print(f"{text}: {len(at)} proposals in {time.time() - t0:.0f} s", file=sys.stderr)
    print(f"{len(records)} proposals: {same} as {args.anchors_from} proposed, the others apart first at columns {dict(sorted(columns.items()))}")
    print(f"drafts the target's greedy picks accept, a proposal: {accepted / max(judged, 1):.4f} over {judged} proposals "
          f"({unknown} more unknown: the text leaves the picks first)")

    main_id = main_container.identity
    provenance = {
        "producer": (f"the drafter's publisher's code: SpecForge @ {commit} (specforge/modeling/draft/models/dflash2.py's "
                     "DFlash2DraftModel, backend eager, BF16 on the CPU; heads/candidate_selector.py: the head's top 16, "
                     f"greedy_path), torch {torch.__version__}, transformers {transformers.__version__}; its config the "
                     "published config.json, decoded by SpecForge and written back by its exporter; run by "
                     "tools/dflash2-publisher-reference/publisher_reference.py"),
        "publisher": True,
        "drafter": ({"model_id": drafter.identity["model_id"], "weights_id": drafter.identity["weights_id"], "weights": weights}
                    if args.weights == "converted" else {"model_id": drafter.identity["model_id"], "weights": weights}),
        "target": {"model_id": main_id["model_id"], "weights_id": main_id["weights_id"],
                   "embedding_and_head": f"{MAIN_FILE}'s FP8 rows, decoded to BF16 by tools/flash-next-converter/fp8.py"},
        "taps": f"{args.taps} ({len(groups)} texts), at the records of {args.anchors_from}",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(reference(provenance, spec_window(config), records), indent=1) + "\n")
    print(f"wrote {out} in {time.time() - started:.0f} s", file=sys.stderr)


def spec_window(config):
    return config.spec_config.block.num_model_slots - 1


if __name__ == "__main__":
    main()
