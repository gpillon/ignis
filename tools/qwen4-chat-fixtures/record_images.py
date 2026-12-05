"""Record what Qwen4-35B-A3B's processor makes of the recorded conversations with pictures (#827).

  <venv>/python -I -B record_images.py <preprocessor_config.json> <fixture dir> <images dir>

`record.py` has the encoder's ids, where each picture is one `<|image_pad|>`. Here the pictures are read by the
image processor the repository's preprocessor_config.json names, as the installed transformers implements it, each
pad becomes as many as its picture has merged tokens (`processing_qwen4.py`, `_expand_pad_ids`: read, not run), and
the positions are the ones transformers' own model code gives those ids. Nothing of the repository is run here.

Qwen4-35B-A3B's model code is Flash-Next's (`qwen4_exp`) at other sizes, and `get_rope_index` reads none of them.
"""
import hashlib, json, os, sys, types

import numpy as np
import torch
import transformers
from PIL import Image
from transformers.models.qwen4_exp import modeling_qwen4_exp as model

config_path, fixture, pictures = sys.argv[1:4]
IMAGE_PAD = 248056
config = json.load(open(config_path, encoding="utf-8"))
named = config.pop("image_processor_type")
for key in ("processor_class", "auto_map"):
    config.pop(key)
processor = getattr(transformers, named)(**config)
merge = config["merge_size"]
cases = json.load(open(os.path.join(fixture, "cases.json"), encoding="utf-8"))["images"]
# The ids the processor expands are the encoder's: the order its pads stand in is the order of the pictures, and an
# assistant turn's tool results stand in the order of the calls they answer.
stand_in = types.SimpleNamespace(config=types.SimpleNamespace(
    vision_config=types.SimpleNamespace(spatial_merge_size=merge)))
stand_in.get_vision_position_ids = types.MethodType(model.Qwen4ExpModel.get_vision_position_ids, stand_in)


def pictures_of(case):
    """The case's pictures in the order the encoder writes them."""
    order, calls, run = [], [], []

    def names(message):
        content = message["content"]
        return [p["image_url"]["url"] for p in content if p["type"] == "image_url"] if isinstance(content, list) else []

    def flush():
        run.sort(key=lambda m: calls.index(m["tool_call_id"]))
        order.extend(n for m in run for n in names(m))
        run.clear()
    for message in case["messages"]:
        if message["role"] == "tool":
            run.append(message)
            continue
        flush()
        calls = [c["id"] for c in message.get("tool_calls", [])]
        order.extend(names(message))
    flush()
    return order


read = {}


def prepared(name):
    """The picture's grid, and the digest of its patch rows as the model's BF16 would hold them."""
    if name not in read:
        out = processor(images=[Image.open(os.path.join(pictures, name)).convert("RGB")], return_tensors="pt")
        rows = out["pixel_values"].to(torch.bfloat16).contiguous().view(torch.int16).numpy().astype("<i2").tobytes()
        read[name] = {"grid": out["image_grid_thw"][0].tolist(), "patches_sha256": hashlib.sha256(rows).hexdigest()}
    return read[name]


recorded = []
for case in cases:
    grids = [prepared(name)["grid"] for name in pictures_of(case)]
    left, ids = iter(grids), []
    for token in case["ids"]:
        ids += [token] * (int(np.prod(next(left))) // merge ** 2) if token == IMAGE_PAD else [token]
    assert next(left, None) is None, case["name"]
    row = torch.tensor([ids])
    positions, delta = model.Qwen4ExpModel.get_rope_index(
        stand_in, input_ids=row, mm_token_type_ids=(row == IMAGE_PAD).int(), image_grid_thw=torch.tensor(grids))
    recorded.append({"name": case["name"], "images": pictures_of(case), "ids": ids,
                     "positions": positions[:, 0].tolist(), "rope_delta": int(delta)})
doc = {"reference": {"image_processor": named, "transformers": transformers.__version__, "positions": "Qwen4ExpModel.get_rope_index"},
       "images": read, "cases": recorded}
with open(os.path.join(fixture, "images.json"), "w", encoding="utf-8", newline="\n") as f:
    # A line per image and per case: the numbers of one prompt are read together.
    f.write('{\n"reference": %s,\n"images": {\n%s\n},\n"cases": [\n%s\n]\n}\n' % (
        json.dumps(doc["reference"]), ",\n".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in sorted(read.items())),
        ",\n".join(json.dumps(c) for c in recorded)))
print(len(recorded), "cases,", len(read), "images")
