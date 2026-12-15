---
title: "Your own models: an operator catalog"
description: "Add models to the catalog with a YAML or JSON file in the built-in catalog's format."
sidebar:
  order: 2
---

`--download-catalog` names a YAML or JSON file in the built-in catalog's own
format. Its entries are added after the built-in ones, fetched and verified the
same way, and listed as `operator`:

```yaml
models:
  - id: acme-qwen3.8-27b-ft          # the served id
    repo: acme/qwen-ft-ninfer          # <owner>/<name>
    revision: v1                       # commit, tag or branch; required
    artifact: acme_ft.ninfer           # the file the server loads
    # kind: speech                     # optional: "speech" or "diarizer" (see below); a text or image model states none
    card_class: 32                     # optional: the smallest card class it loads on, in GB: 12, 16, 24, 32, 96 or 128
    # generation: blackwell            # optional: the oldest GPU generation it loads on: ampere, ada or blackwell
    # family: qwen3.8-27b              # optional: its model family, by the family's own id (see below)
    # aliases: [acme-27b-ft]           # optional: the ids it answers to on a smaller card: another entry's of its family, or its family's default id where no built-in entry answers to it
    # default: true                   # optional, needs aliases: this entry is its card class's default for the ids it answers to (see below)
    # license: { id: acme-1.0, url: "https://acme.example/LICENSE" }   # optional: the license its weights are published under (see below)
    files:                             # every file, all pinned
      - { name: acme_ft.ninfer.graft.json, bytes: 48211,       sha256: 9c1e… }
      - { name: acme_ft.ninfer,            bytes: 19406942468, sha256: abb1… }
```

The whole file is refused — the start, and every `model` command — when it
cannot be read, or when an entry has an unknown key, an empty or duplicate id
(case-insensitive), **an id the built-in catalog already has**, a `repo` not of
the form `<owner>/<name>`, an empty `revision`, an `artifact` not among its
`files`, no sidecar (the artifact's name plus `.graft.json` or
`.conversion.json`; an `artifact` named `*.ignis`, a
[`.ignis` model](../concepts/models-and-artifacts.md#a-ignis-model), takes
none: its index records what a sidecar would), a `sha256` that is not 64 lowercase hex digits, a `bytes`
of 0, a file name that is not a plain name (a path separator, `..`, an
absolute path), a `card_class` that is not 12, 16, 24, 32, 96 or 128, a `generation`
that is not `ampere`, `ada` or `blackwell` (lowercase), a `family` that is
not a model family's default id (`qwen3.8-27b`, `qwen3.8-flash-next`,
`ignis-image-2.1-turbo`, `nemotron-3-diarization`, `qwen4-35b-a3b`) or that contradicts what
the entry's id or an alias says, no `family` where one is required (below), or
an alias that is neither a model family's default id nor another entry's id
(matched exactly), is the entry's own id, names another family than the
entry's, names an entry whose family nothing states, or is already a built-in
entry's or another entry's of the same `card_class` in your file (two of
different classes may answer to one id, and where both fit the card the one
of the larger class does). A relative `--download-catalog` set in a config file is read
from that file's directory; from a flag or an env var, from the working
directory. An entry with no `card_class` states no class: it is never refused
by class, so a catalog written before card classes still starts, and only the
VRAM plan says it does not fit. An entry with no `generation` loads on every
GPU generation the build runs on; one that states it is refused on an older
card, `409 model_above_gpu_generation`, and its alias may serve its id there
([ADR 0079](../../adr/0079-a-catalog-entry-states-the-oldest-gpu-generation-it-loads-on.md)):
state `blackwell` on an NVFP4 artifact, which runs only on Blackwell, and on
a trellis build until you have checked it on an older card.

`kind: speech` is the one kind a catalog states: it makes the entry a
[speech model](../api/transcriptions.md) (a Qwen3-ASR decoder and its audio
encoder), which is never switched to. Such an entry takes no sidecar; instead
its `artifact` is the decoder, a `.gguf`, and its `files` hold the encoder, a
`mmproj-*.gguf` beside it — the catalog is refused without one. `kind: diarizer` makes the entry the
[diarizer](../configuration/speech.md#the-diarizer) that gives a live session its
speakers: one GGUF, the `artifact`, and nothing else in `files` (no sidecar,
no card class), which is never switched to and is loaded beside the speech model.
`diarizer.model: auto` is the catalog's one diarizer entry. Any other
`kind` is refused: a text or an image model's kind is read from its artifact.

A built-in id cannot be re-pinned by a file: a mirror of the owner's models is
an endpoint, a variant of them a new id. Your entry may list as an alias a
built-in entry's id that no built-in entry already answers to — your own build
of Flash-Next for a smaller class answering to `qwen3.8-flash-next` — since the
built-in entry keeps its id and pins and still serves it wherever it fits:
the alias is consulted only on a card below its class, and the answer names
your entry.

## An entry's license

`license` says which license an entry's weights are published under
([ADR 0078](../../adr/0078-the-built-in-catalog-names-each-entrys-license-and-may-ship-restricted-weights.md)).
It has two parts, both required once `license` is there:

- `id`: the license's identifier as Hugging Face cards name it (`apache-2.0`,
  `qwen-community-1.0`, `openmdw-1.1`...);
- `url`: a link to its text, the license file in the entry's repo at its
  pinned revision when the repo holds one, otherwise the license's canonical
  text.

The built-in entries all state one. Yours may: an entry with no `license`
loads as before, and a catalog written before the field existed is unchanged.
A `license` that is not a map of `id` and `url`, or lacks either, or names
another key, is refused with the entry named. The [Server
view](../playground/server.md#models), `model list` and `model download` show
what you state, and `GET /v1/models/catalog` reports it as `license`, absent
on an entry that states none. Nothing asks the user to accept it: whoever
downloads is bound by the license, as with any download from the hub.

## An entry's family, and an alias of your own

An alias resolves only within one model family, so the catalog must know the
family of every entry an alias involves: the entry that lists it, and the
entry whose id it is. An id or an alias that is a family's default id says it:
`qwen3.8-27b-16g`'s alias `qwen3.8-27b` makes it a Qwen3.8-27B. For any other,
the entry states `family`, the family's default id
([ADR 0064](../../adr/0064-a-catalog-entry-states-its-card-class.md)).
That is how an alias can name another entry's id: your own fine-tune and its
16 GB build answer to one id on every card, as `qwen3.8-27b-16g` answers to
`qwen3.8-27b`.

```yaml
models:
  - id: acme-27b-ft                    # names no family: the 16 GB build's alias needs it to state one
    repo: acme/qwen-ft-ninfer
    revision: v1
    artifact: acme_ft.ninfer
    card_class: 32
    family: qwen3.8-27b
    files: [ … ]
  - id: acme-27b-ft-16g
    repo: acme/qwen-ft-16g-ninfer
    revision: v1
    artifact: acme_ft_16g.ninfer
    card_class: 16
    family: qwen3.8-27b                # its id and its alias name no family either
    aliases: [acme-27b-ft]             # answers to acme-27b-ft on a card below 32 GB
    files: [ … ]
```

On a 16 GB card a start, a switch and a request naming `acme-27b-ft` are
served by `acme-27b-ft-16g`, under its own id; on a 32 GB card or larger, and
on a card whose class is not known, by `acme-27b-ft` itself. `GET /v1/models`
and `GET /v1/models/catalog` list `acme-27b-ft` as unavailable on the 16 GB
card, the reason naming the entry that serves it there. The built-in `qwen3.8-27b-abliterated` and
`qwen3.8-27b-abliterated-16g` are such a pair: both state `family: qwen3.8-27b`,
and the 16 GB one answers to the other's id, as
`qwen3.8-27b-abliterated-12g` does on a 12 GB card ([the uncensored variant](uncensored.md));
so are `swift-1.5-27b` and `swift-1.5-27b-16g` ([fine-tunes](fine-tunes.md)).

- Two entries of one card class never answer to one id on their catalog's
  order. From 0.12.0 any number of entries of one class may list the same
  alias where exactly one of them states `default: true`, the class's
  default; the catalog is refused otherwise, naming the entry and the alias,
  as it is for a `default` on an entry that lists no alias. In 0.11.3 one
  entry of each class at most listed an alias, and no entry stated `default`.
  The built-in catalog does so for Qwen4-35B-A3B: its files are listed by
  expert format (`qwen4-35b-a3b-trellis-3bpw`, the 12 GB class's default,
  and `qwen4-35b-a3b-nvfp4`, the 32 GB class's), and the family's name,
  `qwen4-35b-a3b`, no entry's id, answers with the largest class that fits
  the card and in it the default. A request
  naming it is served by the loaded model when that model is one of the
  entries that list it.
- From 0.12.0 the files of one variant may share a name of their own the same
  way, one that is no entry's id and no family's default id: every entry that
  lists it states `default: true` and its `family`, the same one, and the
  name answers as a family's name does, with the largest class that fits the
  card. The built-in catalog does so for `qwen4-35b-a3b-abliterated`
  ([Qwen4-35B-A3B's uncensored files](uncensored.md#qwen4-35b-a3b)). An alias
  that is no entry's id and no family's default id on an entry
  that states no `default: true` is refused, so a misspelt id still is.
- `family` is required only where an alias involves the entry and neither its
  id nor its aliases is a family's default id. An entry no alias involves
  needs none, so a catalog written before `family` existed loads unchanged.
- Stated, it must agree with the entry's id and its aliases when they name a
  family, and an alias must name an entry of the same family: the catalog is
  refused otherwise, naming the entry.
- `family` is the catalog's word, and the artifact's header stays the
  authority. The entry that answers to an alias must hold an artifact whose
  header names the alias's family, read before anything stops once the
  artifact is on disk. One whose header names another family does not answer:
  the switch or the request is refused `409 model_above_card_class` (or
  `409 model_above_gpu_generation` when the id's own entry is above the
  card's generation), naming both families, and a start is refused before the
  load. Named by its own id,
  the entry is served as it is.

The family the catalog knows of an entry also gives it its model kind before
it is downloaded: `GET /v1/models/catalog` reports `kind`, and the
[Server view](../playground/server.md#models) its **Type**, from the
catalog until the artifact is on disk, whose header then wins. An entry whose
family nothing states has no kind until it is downloaded; stating `family`
gives it one at once.
