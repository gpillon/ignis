# `.ignis` file

A `.ignis` model holds its parts (the text model, the MTP head, the vision
encoder, the n-gram table) and what a load must know of them behind one index,
in one file or in several ([ADR 0109](../adr/0109-a-model-ships-as-one-ignis-file-that-says-what-it-is.md)).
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
| `requires` | features a reader must have. Version 1 defines none; a reader that does not know one refuses the file by the feature's name. Compression can come this way. |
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

`ignis-artifact-file check` reads every byte against the hashes, and says which
parts it could not check because a file is missing.

## The command

`ignis-artifact-file` writes these files: `repack` (a `.ninfer` model into a
`.ignis`, every object as it is), `join`, `split`, `check` and `set` (the
metadata). Its flags are in its usage text.
