# `.ignis` file

A `.ignis` model holds its parts (the text model, the MTP head, the vision
encoder, the n-gram table) and what a load must know of them behind one index,
in one file or in several ([ADR 0109](../adr/0109-a-model-ships-as-one-ignis-file-that-says-what-it-is.md)).
A part loaded on its own can come later, in a [file of added parts](#a-file-of-added-parts)
beside the model's.
`crates/artifact/src/ignis.rs` reads it and `ignis/pack.rs` writes it. A
`.ninfer` container is told from it by the magic, never by the file's name.

## A file

Every file of a model starts with the same header. Integers are little-endian.

| Offset | Bytes | Field |
|---:|---:|---|
| 0 | 8 | magic, `IGNISMDL` |
| 8 | 4 | format version, 1 |
| 12 | 4 | length of the card |
| 16 | 8 | length of the index, 0 in every file but the first |
| 24 | 8 | where the objects start, a multiple of 4096 |
| 32 | | the card, then the index, both JSON; zeros up to the objects |

The objects follow, each at the alignment its layout has in a `.ninfer` (256
bytes, or 4096 for what is read straight from the file). An object is never cut
between two files. The header keeps free room (1 MiB in the first file), so the
metadata can grow without moving an object.

## The card

What a file says of itself, in every file of the model:

```json
{"model": {"model_id": "...", "weights_id": "...", "hash": "<64 hex>"},
 "piece": 2,
 "files": [{"name": "model-00001-of-00003.ignis", "bytes": 4294967296}]}
```

`model` is the model the file belongs to, `piece` which of `files` it is, from
1, and `files` every file of the model in order, with its size. A file is named
by its plain name, never by a path: the others are beside the one that was
given. A file that is given may have been renamed; the others are looked for
under the names here.

## The index

In the first file, after its card:

| Key | What it holds |
|---|---|
| `requires` | features a reader must have; a reader that does not know one refuses the file by the feature's name. Version 1 defines `added-parts`, below. Compression can come this way. |
| `metadata` | what the model says of itself. `smallest_card_gb` is needed by every load; anything else is free, and ignored by a reader that does not know it. |
| `parts` | the parts, below |
| `objects` | every object: its name, kind, shape, format, layout and size as in a `.ninfer`'s directory, its `part`, its `file` (from 1), and its `offset` from where that file's objects start |

A key the reader does not know is ignored, in an object's entry too. The
dimensions are not repeated in the index: they are read from the model's own
`frontend/config.json`, one of its objects, so there is one value of each.

A part:

| Key | What it holds |
|---|---|
| `name` | `text`, `ngram`, `mtp`, `vision`, `record`, ... |
| `version`, `date` | which version of the part this is, from 1, and the day it is from (`YYYY-MM-DD`) |
| `model` | the model it belongs to, as in the card |
| `identity` | `model_id` and `weights_id` of a part that is loaded on its own, when it is asked for. A part without one is the model's own and is always loaded with it. |
| `bytes` | the size of its objects together |
| `sha256` | the hash of its objects, below |

`version`, `date` and `model` leave room for a newer part to take the place of
an older one, such as an MTP head downloaded alone. Nothing chooses between
parts by them yet.

## The hashes

A part's `sha256` is over its objects, in the index's order: for each, a JSON
array of its description without spaces (a tensor's
`[name, format, layout, shape, bytes]`, a resource's `[name, encoding, bytes]`),
then its bytes.

The model's `hash` is the SHA-256 of the JSON array
`["ignis-model-v1", model_id, weights_id, [[part, sha256], ...]]`, without
spaces, over the parts that are the model's own. It is what retained state names
the model by. It does not depend on the files a model is in, on its metadata, or
on the parts loaded on their own.

## A file of added parts

A part loaded on its own that a model's files do not hold, such as
Qwen4-35B-A3B's DFlash2 drafter, can come later in a file of its own, so that
whoever has the model downloads that file alone and the model's files stay as
they are, their hash and the state it names included. Its name is the model's
first file's, as its card names it, with the part's before `.ignis`:
`qwen4_35b_a3b.dflash2.ignis` beside `qwen4_35b_a3b.ignis`. It is a `.ignis`
file of its own as above, but for this:

- its index `requires` `added-parts`, so a reader that does not know such
  files refuses it by that name;
- its card's `model` is the model it is added to, hash included, and its card's
  `files` are its own;
- each of its parts is one loaded on its own, with its `identity`, and the
  `record` part holds what that part's conversion recorded,
  `record/<part>.json`;
- its `metadata` is free: it is not a model, and a load needs none of it.

A reader looks for it when a part is asked for that the model's index does not
list, and refuses by the file's name one that is not there, is another
model's, or holds no such part. Given in place of the model, it is refused:
it is not the model. The model's own index wins: a part it lists is never
looked for beside it.

## What is in the `record` part

What ignis reads from files beside a `.ninfer`: `record/expert_traffic`, the
experts' calibration traffic, an I64 tensor `[layers, experts]`, when the
conversion recorded it; and the conversions' own records, `record/model.json`
and one for each companion.

## What a reader refuses

A start reads the headers, the index and the files' sizes, and nothing of the
weights. It refuses, by name:

- a missing file that holds any of a part every load reads: the model's own
  parts and the `record`. Any other file may be absent, and a part it holds is
  refused, naming the file, when it is asked for;
- a file that is shorter than its size in the card, or of another model;
- a version or a required feature it does not know;
- metadata that a load needs and the index does not state;
- a part that belongs to another model, or whose objects are not all in the
  index.

`ignis-artifact-file check` reads every byte against the hashes, of a model or
of a file of added parts, and says which parts it could not check because a file
is missing.

## The command

`ignis-artifact-file` writes these files: `repack` (a `.ninfer` model into a
`.ignis`, every object as it is), `join`, `split`, `add` (a companion `.ninfer`
as a file of added parts), `check` and `set` (the metadata). `add` holds the
companion to the `.ninfer` main container its sidecar pins it to, and that
container to the model, by the hashes of the parts it repacks into, which
reads every byte of it. `replace` (GitHub #972) writes a model again with one
part loaded on its own from a later conversion of it: the other parts keep
their bytes and `sha256`, which the write holds them to, so the model keeps
its `hash` and every pin to it; the part takes the companion's objects and
`identity`, the next `version` unless one is given, and the day given; the
`record` part's `record/<part>.json` is the companion's sidecar. It holds the
companion to the `.ninfer` main container its sidecar pins it to, which must be
of the model's family (its `model_id`), not of its weights: an abliteration's
file carries the published model's head, and takes the published model's next
one. It refuses a part the model does not hold as one loaded on its own, a
companion whose `model_id` is not the part's, and the `identity` the part has
already. Its flags are in its usage text.
