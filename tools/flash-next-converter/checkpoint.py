"""The checkpoints of Flash-Next's architecture the converter takes: where each is published, which of
its files are the container's frontend, and the dimensions its config states.

Nothing here falls back on another checkpoint's value: a field the config lacks is refused by its name.
"""
import os
from dataclasses import dataclass, fields, replace

import layout

# the container's frontend (flash-next-layout.md §8), under the names its reader looks up
FRONTEND = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json",
            "preprocessor_config.json", "video_preprocessor_config.json", "config.json")


@dataclass(frozen=True)
class Geometry:
    """The dimensions the work files are shaped by."""
    layers: int
    hidden: int
    streams: int              # hyper-connection streams
    experts: int
    experts_per_token: int
    expert_width: int
    ngram_layer: int          # the layer (from 0) that holds the n-gram block
    row_dim: int              # an n-gram table row's width
    table_shards: int         # the parts the checkpoint stores the table in

    def differences(self, stated):
        """Where `stated` (a config's dimensions) is not this: "hidden 2560, not 2048; ..."."""
        return "; ".join(f"{f.name} {getattr(stated, f.name)}, not {getattr(self, f.name)}" for f in fields(self)
                         if getattr(stated, f.name) != getattr(self, f.name))

    @classmethod
    def of(cls, text):
        """The geometry a checkpoint's `text_config` states."""
        def field(name):
            value = text.get(name)
            if not value:
                raise ValueError(f"the checkpoint's config states no {name}")
            return value
        heads = (field("ngram_size") - 1) * field("heads_per_ngram")
        if field("ple_embed_dim") % heads:
            raise ValueError(f"ple_embed_dim {text['ple_embed_dim']} does not split over {heads} n-gram heads")
        ids = field("ple_layer_ids")
        if len(ids) != 1:
            raise ValueError(f"ple_layer_ids {ids} names no single layer")
        return cls(layers=field("num_hidden_layers"), hidden=field("hidden_size"), streams=field("hc_count"),
                   experts=field("num_experts"), experts_per_token=field("num_experts_per_tok"),
                   expert_width=field("moe_intermediate_size"), ngram_layer=ids[0] - 1,
                   row_dim=text["ple_embed_dim"] // heads, table_shards=field("split_ngram_parts"))

    @property
    def shapes(self):
        """(in, out) of each expert projection as exllamav3 takes them (flash-next-layout.md §3)."""
        return layout.shapes(self.hidden, self.expert_width)


@dataclass(frozen=True)
class Checkpoint:
    slug: str                 # the same name as file names spell it
    name: str                 # the model family's id, the container's `model_id`
    repo: str
    revision: str
    geometry: Geometry        # the published config's, for what is planned before it is read
    shard_rows: int           # the rows of one part of the n-gram table
    budget: float             # the mean bits per weight its experts are allocated
    directory: str            # the environment variable that names its converted model's directory
    compat: str = ""          # the folder the tokenizer and the chat template are published in
    variant: str = ""         # what tells a checkpoint derived from the family's published one from it
    head_revision: str = ""   # the revision the MTP head is read at, where the head changed after `revision`

    @property
    def head_at(self):
        """The revision the MTP head's `mtp.*` tensors are read at: `revision`, but where the repository updated
        the head alone after it (GitHub #972)."""
        return self.head_revision or self.revision

    @property
    def key(self):
        """The name a run asks for it by: the family's, and the variant's after it."""
        return f"{self.name}-{self.variant}" if self.variant else self.name

    def out_dir(self):
        """The converted model's directory: the one `directory` names (local.mk.example, GitHub #894),
        or a path that names the variable and holds nothing. A variant has none: its run names its own, so
        that it never writes into the directory of the model it derives from."""
        if not self.directory:
            raise SystemExit(f"{self.key} has no directory of its own: name one with --out")
        return os.environ.get(self.directory) or f"<{self.directory} unset>"

    def source(self, name):
        """The published path of the frontend file `name`."""
        return self.compat + name if name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja") else name


FLASH_NEXT = Checkpoint(
    slug="flash_next", name="qwen3.8-flash-next", repo="Qwen/Qwen3.8-Flash-Next", revision="de4b8e4d43b917e7706784d8bb445c9af86a3540",
    geometry=Geometry(layers=48, hidden=2560, streams=4, experts=512, experts_per_token=10, expert_width=640,
                      ngram_layer=1, row_dim=160, table_shards=128),
    shard_rows=2_500_012, budget=2.5, directory="IGNIS_FLASH_NEXT_DIR")

# At its root this model publishes its own tokenizer code and no tokenizer.json: `tokenizer-compat/` holds
# the one the `tokenizers` crate reads, its config and the chat template.
QWEN4_35B_A3B = Checkpoint(
    slug="qwen4_35b_a3b", name="qwen4-35b-a3b", repo="Qwen/Qwen4-35B-A3B", revision="849378c8db0d4537b7c6731738147378729d8920",
    geometry=Geometry(layers=40, hidden=2048, streams=4, experts=256, experts_per_token=8, expert_width=512,
                      ngram_layer=1, row_dim=128, table_shards=128),
    shard_rows=1_250_028, budget=3.0, directory="IGNIS_QWEN4_DIR", compat="tokenizer-compat/",
    # "Update MTP weights (1207)": the 31 `mtp.*` tensors changed, the trunk's and every other file did not
    # (GitHub #972), so the trunk stays converted from `revision` and the head is read here.
    head_revision="c93e56b88723044caa5fb44d752795e41f7a0cc8")

# huihui-ai's abliteration of it (GitHub #962): the same config, shard index and frontend bytes, with the
# tokenizer and the chat template at the root. Its full shards are read, never its `abliterated-patch-all/`.
# The container is the family's (`name`, `slug`): what tells its weights from the published model's is the
# weights id it is packed under.
QWEN4_35B_A3B_ABLITERATED = replace(
    QWEN4_35B_A3B, repo="huihui-ai/Huihui-Qwen4-35B-A3B-abliterated", revision="ab982bc91941d8fb1404683ba9e8d3baef3ebe39",
    directory="", compat="", variant="abliterated", head_revision="")

CHECKPOINTS = {c.key: c for c in (FLASH_NEXT, QWEN4_35B_A3B, QWEN4_35B_A3B_ABLITERATED)}


def write_frontend(directory, checkpoint, read):
    """Writes the checkpoint's frontend files into `directory`; `read(path)` gives a published file's bytes."""
    for name in FRONTEND:
        with open(os.path.join(directory, name), "wb") as out:
            out.write(read(checkpoint.source(name)))
