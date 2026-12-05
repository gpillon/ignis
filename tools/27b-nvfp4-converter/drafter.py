"""A DFlash2 drafter converted on its own, to the work tree of a container that holds nothing else (GitHub #813):
Qwen4-35B-A3B's, which loads beside the model when it is asked for.

  python convert.py drafter --model qwen4-35b-a3b --dflash2 DIR --work DIR [--device cuda]

The same objects, routes and encoder as the 27B's drafter (`inventory.drafter_objects`,
`recipe.drafter_recipes`, `encode.py`), at the sizes the drafter's own `config.json` states. That file goes
into the container byte for byte, as `dflash2/config.json`: what the load reads of the drafter, its sizes and
what no shape tells (which layers it reads, whether its block is causal, its mask token), comes from there.
"""
import os
import time

import checkpoint
import convert
import encode
import inventory
import recipe
import shards
import work
from checkpoint import Refused

SCHEMA = "dflash2-nvfp4-converter-v1"


def sizes(config):
    """The `inventory.Drafter` a drafter's `config.json` states; a member it lacks is refused by name."""
    def member(name, scope=config, where=""):
        value = scope.get(name)
        if value is None:
            raise Refused(f"the drafter's config.json states no {where}{name}")
        return value

    dflash = member("dflash_config")
    of = lambda name: member(name, dflash, "dflash_config.")  # noqa: E731
    hidden = member("hidden_size")
    return inventory.Drafter(
        layers=member("num_hidden_layers"), hidden=hidden, vocab=member("vocab_size"),
        intermediate=member("intermediate_size"), heads=member("num_attention_heads"),
        kv_heads=member("num_key_value_heads"), head_dim=member("head_dim"), taps=len(of("target_layer_ids")),
        conv_rows=2 * of("conv_kernel_size") * hidden // of("conv_group_size"), selector_rank=of("selector_rank"))


def check(root, model):
    """(sizes, name -> etag) of the drafter's files under `root`: the pinned revision's, the tensors the config's."""
    repo, revision = checkpoint.PINNED[model]["drafter"]
    names = [checkpoint.CONFIG, checkpoint.DRAFTER_FILE]
    _, etags = checkpoint.records(root, names, {checkpoint.DRAFTER_FILE}, f"the drafter ({repo})", revision)
    d = sizes(checkpoint.read_json(os.path.join(root, checkpoint.CONFIG), "the drafter's config.json"))
    checkpoint.refuse_if(
        checkpoint.signature_problems(shards.header(os.path.join(root, checkpoint.DRAFTER_FILE)),
                                      checkpoint.drafter_tensors(d), "the drafter", "its config.json's"),
        "the drafter's tensors are not the ones its config.json states")
    return d, etags


def produce(root, d, device):
    """(object, payload, NVFP4 record or None): the config, then every object of the drafter in its order."""
    with open(os.path.join(root, checkpoint.CONFIG), "rb") as f:
        yield inventory.Obj("dflash2/config.json"), f.read(), None
    table = recipe.drafter_recipes(d.layers)
    with shards.ShardReader.single(os.path.join(root, checkpoint.DRAFTER_FILE)) as reader:
        for o in inventory.drafter_objects(d):
            yield (o, *encode.encode(o, recipe.materialize(table[o.name], o, reader), device))


def run(root, model, work_dir, device):
    if not convert.is_empty(work_dir):
        raise Refused(f"{work_dir} is not empty: the converter writes a new work tree")
    d, etags = check(root, model)
    files = checkpoint.hash_pins(root, etags, "the drafter")
    t0 = time.time()
    parents = convert.write_tree(work_dir, produce(root, d, device))
    errors = {name: p["relative_frobenius_error"] for name, p in parents.items()}
    repo, revision = checkpoint.PINNED[model]["drafter"]
    work.write_json_atomic(os.path.join(work_dir, "converter.json"), {
        "schema": SCHEMA,
        "status": "fixture" if model == "fixture" else "complete",
        "model": model,
        "source": {"repo": repo, "revision": revision, "files": files},
        "nvfp4": {"encoder_profile": encode.ENCODER_PROFILE, "relative_frobenius_error": errors,
                  "relative_frobenius_error_max": max(errors.values())},
        "device": str(device),
        "converter": convert.tool_commit(),
        "versions": convert.versions(),
    })
    convert.log_step(f"the drafter: {len(parents)} NVFP4 matrices", time.time() - t0, convert.peaks(device))
