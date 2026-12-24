---
status: proposed
---

# A file's heads answer a point from the image size they were measured to pass at

A `point` with no `method` is read off a calibrated file's attention heads only on an image of at least that file's
**head size**, in image cells (merged image tokens once the image is prepared), and at most the largest image its
heads were measured on. A smaller image, from the file's **enlarging floor** up, is enlarged to the head size for
that question alone, and the heads answer it in the pixels of the image sent. On any other image the digit chain
answers, and its answer says so. `"method": "head"` on such an image is refused before any prefill
(`image_outside_head_size`), naming the sizes and the image's cells; a
`box` follows its own size, and a calibration that admitted no head box serves none. The sizes are part of the
calibration, keyed to the file's content hash with its heads (`point_served`, `box_served` in
`crates/core/src/pointing.rs`, recorded by `tools/pointing-scenes/calibrate.py record`). The load's
`model.point_head_cells` and `model.box_head_cells` move a size the calibration serves and nothing else: a reading it
does not serve from the heads stays unserved, so no field serves a box nobody measured, and the largest image stays
the calibration's, a field set past it refusing the load. The 27B's calibration has no size: its heads answer every
image, as before.

The rule is new with Qwen4-35B-A3B, whose heads lose to its own chain on small images and win on large ones. On fresh
scenes held to the 27B's admission floors they pass from a size of their own on each file up to the largest image
measured, and below it still land inside more scenes than the chain but miss the buttons' floor; their box missed it
at the largest size on both files ([finding](../findings/2026-12-23-qwen4-35b-a3bs-pointing-heads-by-image-size.md),
which gives each file's size). Counted in cells after the image is prepared, the size is what the heads read,
whatever the submitted pixels and shape. A file's head size is the smallest size from which every larger measured
size passed, so no measured size between it and the largest is served unmeasured; a size between two measured ones
takes the smaller one's rule. The largest is a measurement too, which is why no field moves it.

The enlarging floor is a measurement of its own, the smallest size at which the heads passed on scenes the server
enlarged ([finding](../findings/2026-12-24-qwen4-35b-a3bs-heads-answer-a-point-on-an-image-the-server-enlarges.md)).
`model.point_enlarge_cells` only raises it. Enlarging is the default because its answer measured better, at more
time a question; the chain is one request field away.

Qwen4-35B-A3B's heads are read over the keys its attention read: past the length where its indexer starts listing the
keys it attends, the served readout gives a key it did not list `-inf`, which the calibration reads as no mass
(`UnreadKeys::NoMass`), the reading the study chose and judged on. The 27B's reading still refuses a map with a score
that is not finite.

## Considered Options

- **The heads on every image, as the 27B.** On Qwen4-35B-A3B the chain lands inside more buttons at 1,024 px.
- **The heads wherever they beat the chain alone.** One size under each file's head size they do, and miss the
  floor the 27B's heads were admitted on; the floor stays, and the owner may move it.
- **A field that moves the largest size, or serves a box.** Either would serve an image or a reading nobody measured
  to pass.
- **A size by prompt tokens or pixels.** Tokens count the text beside the image, and pixels count what the processor
  resizes away.
- **One enlarged image for the whole request.** Its questions would share one prefill, the others answered on an image
  the caller did not send, which nobody measured.
- **Enlarging to any size but the calibrated head size.** Not measured.

## Consequences

- A caller reads the method in every answer, and the guide's table gives each file's size, so a client can size its
  images for the heads.
- An uncensored file serves its standard file's heads from the size its own check passed at, which may be larger.
- A `point` on an enlarged image holds the head size's tokens and shares no prefill with questions on the image as
  sent.
- A `point` with no `method` that asks for the undetermined option itself, which the heads do not read, is the chain's
  under the head size.
- The Playground's Decide tab shrinks an image under every Qwen4-35B-A3B file's head size, so its points there are the
  heads' only where enlarged.
