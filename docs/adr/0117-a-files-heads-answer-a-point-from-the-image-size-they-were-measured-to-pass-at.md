---
status: proposed
---

# A file's heads answer a point from the image size they were measured to pass at

A `point` with no `method` is read off a calibrated file's attention heads only on an image of at least that file's
**head size**, in image cells (merged image tokens once the image is prepared), and at most the largest image its
heads were measured on; on any other image the digit chain answers, and its answer says so. `"method": "head"` on
such an image is refused before any prefill (`image_outside_head_size`), naming the size and the image's cells; a
`box` follows its own size, and a calibration that admitted no head box serves none. The sizes are part of the
calibration, keyed to the file's content hash with its heads (`point_served`, `box_served` in
`crates/core/src/pointing.rs`, recorded by `tools/pointing-scenes/calibrate.py record`), and the load's
`model.point_head_cells` and `model.box_head_cells` move them. The 27B's calibration has no size: its heads answer
every image, as before.

The rule is new with Qwen4-35B-A3B, whose heads lose to its own chain on small images and win on large ones. On fresh
scenes held to the 27B's admission floors they pass from 2,560 px (6,400 cells) on its trellis file and from 2,048 px
(4,096 cells) on its NVFP4 file up to 4,096 px, and below those sizes still land inside more scenes than the chain
but miss the buttons' floor; their box missed it at 4,096 px on both files
([finding](../findings/2026-12-23-qwen4-35b-a3bs-pointing-heads-by-image-size.md)). Counted in cells after the image
is prepared, the size is what the heads read, whatever the submitted pixels and shape. A file's served size is the
smallest size from which every larger measured size passed, so no measured size between it and the largest is
served unmeasured; a size between two measured ones takes the smaller one's rule.

Qwen4-35B-A3B's heads are read over the keys its attention read: past 2,051 keys its indexer lists the keys it
attends, and the served readout gives a key it did not list `-inf`, which the calibration reads as no mass
(`UnreadKeys::NoMass`), the reading the study chose and judged on. The 27B's reading still refuses a map with a score
that is not finite.

## Considered Options

- **The heads on every image, as the 27B.** On Qwen4-35B-A3B the chain lands inside more buttons at 1,024 px.
- **The heads wherever they beat the chain alone.** At 2,048 px (trellis) and 1,536 px (NVFP4) they do, and miss
  the floor the 27B's heads were admitted on; the floor stays, and the owner may move it.
- **A size by prompt tokens or pixels.** Tokens count the text beside the image, and pixels count what the processor
  resizes away.

## Consequences

- A caller reads the method in every answer, and the guide's table gives each file's size, so a client can size its
  images for the heads.
- An uncensored file serves its standard file's heads from the size its own check passed at, which may be larger.
- The Playground's Decide tab shrinks an image to 1,568 px, under every Qwen4-35B-A3B file's size, so a point it
  sends on that model is the chain's.
