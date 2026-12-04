---
status: accepted
---

# Rope scaling is `auto` by default: the YaRN factor follows the context

A model is trained over so many positions (`max_position_embeddings`), and a context past them needs the YaRN table at
the factor `max_context / trained positions`: YaRN's own `s = L'/L`, and what Qwen3-Next's card uses. The trained
positions are the model's own (`ModelFamily::trained_positions`): a family trained over more runs unscaled over more.
A profile that raised `max_context` would otherwise have to spell the matching `yarn:F` per family, since the models
sit at different contexts on the same card, and a mismatch is silent: a lower factor leaves positions extrapolated, a
higher one degrades short contexts for nothing. So `model.rope_scaling` accepts `auto`, the default for every text
model (Flash-Next applies the table as ADR 0059 says): the table is resolved at load, per model, from that model's
effective `model.max_context` and trained positions.

- **Within the trained positions `auto` is no scaling**: `RopeScaling::NONE`, the table the engine has always used, not
  "YaRN at 1".
- **Past them `auto` is YaRN at the exact ratio**, with the default temperature and ramp.
- **Past the widest factor a load takes** (`MAX_YARN_FACTOR` times the trained positions) `auto` has no table, and the
  start is refused naming the context.
- **`none` and `yarn:F[,...]` still override it** from any source, a model's own section included.
- **The built-in profiles spell no factor**, so each model runs the factor of its own context.
- **The setting stays as set, and identity follows the table.** `GET /v1/config` and `config print` show the
  configured value. The table every identity keys on (KV-disk, retained pages, the switch's reload check) is the
  resolved one, so `auto` and the same factor spelled out are the same load, and a `PATCH` between them applies with no
  reload. A switch, or a `PATCH` of a model's `max_context`, resolves `auto` again for that model.
- **The server resolves before the artifact opens, so a load holds the artifact to it.** A Flash-Next artifact whose
  `max_position_embeddings` is not its family's is refused by name (`ModelConfig::flash_next_to_load`).

## Considered Options

- **Keep the profiles' explicit `yarn:4`, with `none` still the default**: rejected. A factor per profile that each
  model's `max_context` has to match by hand is the silent mismatch above, and the owner asked for the context to
  decide it.
- **`auto` rounds the ratio up to a whole factor**: rejected. The exact ratio covers the context, and a rounded-up
  factor scales past what it needs, which degrades short contexts for nothing. No measurement favours whole factors.

## Consequences

- A start that raises a model's `max_context` past its trained positions gets YaRN without a second flag.
- Each factor is the smallest that covers the context, which is what the owner asked for, and none is a measured
  optimum.
