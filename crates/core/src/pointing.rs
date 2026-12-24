//! Pointing in one pass: the **attention readout**, the **pointing head** and
//! the **head set** (specs 13, 14 and 15 of `/v1/decide`: GitHub #260, #263 and #264,
//! ADR 0038).
//!
//! One attention head of the served model, read at the position after the
//! forced `{"x":`, names the object the question asked for; 96 heads of the
//! layers after it each mark a part of that object, and the extent of the
//! parts near the first head's point is the object's box. Four things live
//! here, and they are the host's whole part of it:
//!
//! - **What a job asks the leaf to read** ([`AttentionQuery`]): one query
//!   head of one GQA layer, dotted with the keys of one span of the prompt,
//!   and optionally a head set read beside it. What comes back across the
//!   `Compute` seam ([`AttentionScores`]) is one pre-softmax score per key of
//!   that span for the pointing head, one key index per head of the set with
//!   the four scores around it, and nothing else — never a full attention
//!   row, never a logits row.
//! - **Which heads point** ([`calibration`]): constants chosen with labelled
//!   scenes, keyed to the artifact's content hash. Unlike the answer
//!   alphabet they cannot be computed at load, and like the alphabet they
//!   are refused against any other load.
//! - **How a map becomes a point** ([`read_head_map`]): TAG's region rule,
//!   the one every number in the findings was measured with.
//! - **How a map and a head set become a box** ([`read_anchored`]): the
//!   anchored reading, ported from `tools/pointing-scenes/ensemble_score.py`
//!   — spec 14's, reading inside the cell and with spec 15's allowance.

use std::sync::Arc;

use crate::identity::ArtifactHash;

/// One head of one GQA layer: the head `/v1/decide` reads to answer a
/// `point` in one pass.
///
/// `gqa_ordinal` counts GQA layers only (0..16 on the 27B: backbone layer
/// `4 * ordinal + 3`), and `query_head` is a query head of that layer
/// (0..24), not a KV head — six query heads share each KV head.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PointingHead {
    /// The GQA layer, counted among GQA layers only.
    pub gqa_ordinal: u32,
    /// The query head within that layer.
    pub query_head: u32,
}

impl std::fmt::Display for PointingHead {
    /// The findings' name for a head: `L39.h10` is GQA ordinal 9's backbone
    /// layer 39, query head 10.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "L{}.h{}", 4 * self.gqa_ordinal + 3, self.query_head)
    }
}

/// The served NVFP4 27B artifact (`qwen3_8_27b_nvfp4full-v2.ninfer`)'s
/// content hash, as [`ignis_artifact::Reader::content_hash`] computes it.
///
/// Structural, not a digest of the weights (see [`ArtifactHash`]): a
/// re-quantization that kept every name, format and offset would match it.
/// That is the proxy the whole engine keys retained state on, and it is the
/// right strength here too — a *different* artifact cannot match.
pub(crate) const SERVED_NVFP4_27B: [u8; 32] = [
    0x4b, 0xdc, 0x7b, 0x13, 0x03, 0x17, 0x29, 0x52, 0xcf, 0x50, 0xad, 0x0b, 0xb3, 0x74, 0x8d, 0xd9,
    0xc3, 0x2d, 0x2f, 0xae, 0x30, 0xda, 0x8b, 0x09, 0xd8, 0x45, 0x0e, 0x83, 0xb6, 0x54, 0x25, 0x13,
];

/// Qwen4-35B-A3B's trellis file (`qwen4_35b_a3b.ignis`)'s content hash
/// (GitHub #1018), as [`SERVED_NVFP4_27B`] is the 27B's. This and the next
/// three are the one place the four files' hashes are written: the `locate`
/// table keys them too ([`crate::locate::calibration`]).
pub(crate) const QWEN4_TRELLIS: [u8; 32] = [
    0xc6, 0xe6, 0x45, 0x47, 0x4d, 0x9e, 0x5c, 0x20, 0xc1, 0x27, 0xcb, 0x49, 0x7c, 0x43, 0xd7, 0x0d,
    0xab, 0x47, 0xae, 0x52, 0x11, 0x75, 0x22, 0x97, 0xb6, 0x54, 0x6b, 0xe6, 0x83, 0xd4, 0x05, 0x08,
];

/// Qwen4-35B-A3B's NVFP4 file (`qwen4_35b_a3b_nvfp4.ignis`)'s content hash.
pub(crate) const QWEN4_NVFP4: [u8; 32] = [
    0xa0, 0x90, 0xc0, 0x14, 0x00, 0x40, 0xe4, 0x5d, 0x09, 0x9b, 0xf6, 0x68, 0x77, 0x2e, 0x6a, 0x74,
    0x2d, 0xb3, 0x4b, 0xbd, 0xcb, 0xd5, 0x31, 0x2d, 0xce, 0x57, 0xd9, 0xa3, 0xb8, 0xb9, 0x57, 0xe5,
];

/// Qwen4-35B-A3B's uncensored trellis file
/// (`qwen4_35b_a3b_abliterated.ignis`)'s content hash.
pub(crate) const QWEN4_UNCENSORED_TRELLIS: [u8; 32] = [
    0xc0, 0x5f, 0xa6, 0x15, 0xd8, 0xe3, 0x60, 0xac, 0x80, 0xba, 0x7a, 0x65, 0xf4, 0x89, 0xce, 0x5c,
    0x6e, 0xea, 0x96, 0xf8, 0xe9, 0xf4, 0x94, 0xe9, 0x06, 0x33, 0xf4, 0x09, 0xf8, 0x34, 0x65, 0x4e,
];

/// Qwen4-35B-A3B's uncensored NVFP4 file
/// (`qwen4_35b_a3b_abliterated_nvfp4.ignis`)'s content hash.
pub(crate) const QWEN4_UNCENSORED_NVFP4: [u8; 32] = [
    0x6a, 0xa9, 0x21, 0x6c, 0x2d, 0xa8, 0x1e, 0xa1, 0x3c, 0x19, 0x68, 0xc9, 0x30, 0xb6, 0x2f, 0x18,
    0x81, 0x93, 0x51, 0xab, 0xa7, 0xbe, 0x4a, 0xa8, 0xff, 0x7d, 0xa3, 0x94, 0xa2, 0x00, 0x45, 0x3f,
];

/// A **head set** (spec 14, ADR 0038): the heads read together beside the
/// pointing head, one cell each, and the **fallback cells** their argmax
/// skips.
///
/// Every head of a set reads a different *part* of the object the question
/// asked for (`docs/findings/2026-09-22-the-heads-outline-the-object.md`);
/// the anchored reading ([`read_anchored`]) keeps the cells near the pointing
/// head's point and spans them into the object's extent.
#[derive(Debug, PartialEq, Eq)]
pub struct HeadSet {
    /// The heads, in the set's order — the order the leaf's argmax indices
    /// come back in.
    pub heads: &'static [PointingHead],
    /// The fallback cells measured on particular grids, beyond the first and
    /// the last image cell every grid excludes.
    pub fallback: &'static [GridCells],
}

/// Cells of one image grid, row-major.
#[derive(Debug, PartialEq, Eq)]
pub struct GridCells {
    /// The grid's rows.
    pub rows: u32,
    /// The grid's columns.
    pub cols: u32,
    /// The cells, as row-major indices into the grid.
    pub cells: &'static [u32],
}

impl HeadSet {
    /// The **fallback cells** of a `rows` by `cols` grid, ascending: the
    /// image cells heads peak on when nothing matches. Always the first and
    /// the last, and on a grid the calibration measured, the cells it found
    /// there too.
    ///
    /// Spec 14 § Fallback cells: excluding only the first and the last on
    /// the 32x32 grid costs one large object in 60; the extra cells are
    /// measured, not guessed, which is why they are listed per grid.
    pub fn fallback_cells(&self, rows: u32, cols: u32) -> Vec<u32> {
        let last = (rows * cols).saturating_sub(1);
        let mut cells = vec![0, last];
        if let Some(measured) = self.fallback.iter().find(|grid| (grid.rows, grid.cols) == (rows, cols)) {
            cells.extend(measured.cells.iter().copied().filter(|&cell| cell <= last));
        }
        cells.sort_unstable();
        cells.dedup();
        cells
    }
}

/// A head at backbone layer `layer`, query head `head` — the findings'
/// `L<layer>.h<head>`, which is how the head set was recorded. A layer that
/// is not a GQA layer (`4k + 3`) fails the build rather than rounding to a
/// neighbour. Qwen4-35B-A3B's attention layers sit where the 27B's GQA
/// layers do, so its ordinal is counted the same way (GitHub #1020).
pub(crate) const fn layer_head(layer: u32, head: u32) -> PointingHead {
    assert!(layer % 4 == 3, "the 27B's GQA layers are 3, 7, ..., 63, Qwen4-35B-A3B's attention layers 3, 7, ..., 39");
    PointingHead {
        gqa_ordinal: (layer - 3) / 4,
        query_head: head,
    }
}

/// The served NVFP4 27B's head set: 96 heads of GQA layers 31 to 63, chosen
/// by `tools/pointing-scenes/ensemble_score.py select` (spec 14's selection
/// rule: layer 31 or deeper, at least 0.3 of the softmax mass over the boxes
/// of distractor scenes and at least 0.8 of that on the asked box) and
/// recorded in `tools/pointing-scenes/pointing-heads-4bdc7b13.json`.
const SERVED_NVFP4_27B_SET: HeadSet = HeadSet {
    heads: &[
        layer_head(31, 1),
        layer_head(31, 10),
        layer_head(31, 12),
        layer_head(31, 17),
        layer_head(31, 23),
        layer_head(35, 2),
        layer_head(35, 4),
        layer_head(35, 6),
        layer_head(35, 8),
        layer_head(35, 16),
        layer_head(35, 17),
        layer_head(35, 18),
        layer_head(35, 22),
        layer_head(35, 23),
        layer_head(39, 0),
        layer_head(39, 2),
        layer_head(39, 7),
        layer_head(39, 8),
        layer_head(39, 10),
        layer_head(39, 11),
        layer_head(39, 12),
        layer_head(39, 15),
        layer_head(39, 16),
        layer_head(39, 17),
        layer_head(39, 22),
        layer_head(39, 23),
        layer_head(43, 1),
        layer_head(43, 3),
        layer_head(43, 5),
        layer_head(43, 6),
        layer_head(43, 7),
        layer_head(43, 9),
        layer_head(43, 14),
        layer_head(43, 15),
        layer_head(43, 17),
        layer_head(43, 18),
        layer_head(43, 19),
        layer_head(43, 20),
        layer_head(43, 22),
        layer_head(43, 23),
        layer_head(47, 0),
        layer_head(47, 1),
        layer_head(47, 2),
        layer_head(47, 3),
        layer_head(47, 4),
        layer_head(47, 5),
        layer_head(47, 9),
        layer_head(47, 10),
        layer_head(47, 13),
        layer_head(47, 14),
        layer_head(47, 16),
        layer_head(47, 17),
        layer_head(47, 18),
        layer_head(47, 20),
        layer_head(47, 21),
        layer_head(47, 23),
        layer_head(51, 0),
        layer_head(51, 2),
        layer_head(51, 4),
        layer_head(51, 6),
        layer_head(51, 12),
        layer_head(51, 13),
        layer_head(51, 14),
        layer_head(51, 15),
        layer_head(51, 16),
        layer_head(51, 17),
        layer_head(51, 18),
        layer_head(51, 19),
        layer_head(51, 20),
        layer_head(51, 21),
        layer_head(51, 22),
        layer_head(51, 23),
        layer_head(55, 0),
        layer_head(55, 2),
        layer_head(55, 4),
        layer_head(55, 6),
        layer_head(55, 7),
        layer_head(55, 8),
        layer_head(55, 9),
        layer_head(55, 10),
        layer_head(55, 11),
        layer_head(55, 13),
        layer_head(55, 16),
        layer_head(55, 18),
        layer_head(55, 20),
        layer_head(55, 22),
        layer_head(55, 23),
        layer_head(59, 0),
        layer_head(59, 1),
        layer_head(59, 2),
        layer_head(59, 3),
        layer_head(59, 4),
        layer_head(59, 5),
        layer_head(59, 8),
        layer_head(59, 14),
        layer_head(63, 18),
    ],
    // (0,0), (0,1), (6,31) and (31,31): measured on the 32x32 grid's blank
    // priors (spec 14 § Calibration).
    fallback: &[GridCells {
        rows: 32,
        cols: 32,
        cells: &[0, 1, 223, 1023],
    }],
};

/// Qwen4-35B-A3B's trellis file's head set (GitHub #1018): 60 heads of
/// attention layers 15 to 35, chosen by the 27B's selection rule and its
/// folds on the calibration scenes of six sizes pooled (`calibrate.py
/// choose`), and recorded with their fallback cells per grid in
/// `tools/pointing-scenes/pointing-heads-qwen4-c6e64547.json`. Its
/// uncensored file reads the same set.
const QWEN4_TRELLIS_SET: HeadSet = HeadSet {
    heads: &[
        layer_head(15, 1),
        layer_head(15, 3),
        layer_head(15, 4),
        layer_head(15, 5),
        layer_head(15, 9),
        layer_head(15, 10),
        layer_head(19, 4),
        layer_head(19, 10),
        layer_head(19, 12),
        layer_head(19, 13),
        layer_head(19, 14),
        layer_head(19, 15),
        layer_head(23, 0),
        layer_head(23, 1),
        layer_head(23, 2),
        layer_head(23, 3),
        layer_head(23, 4),
        layer_head(23, 5),
        layer_head(23, 6),
        layer_head(23, 7),
        layer_head(23, 8),
        layer_head(23, 9),
        layer_head(23, 10),
        layer_head(23, 13),
        layer_head(23, 14),
        layer_head(23, 15),
        layer_head(27, 0),
        layer_head(27, 1),
        layer_head(27, 2),
        layer_head(27, 3),
        layer_head(27, 4),
        layer_head(27, 5),
        layer_head(27, 6),
        layer_head(27, 7),
        layer_head(27, 8),
        layer_head(27, 9),
        layer_head(27, 10),
        layer_head(27, 11),
        layer_head(27, 12),
        layer_head(27, 13),
        layer_head(27, 14),
        layer_head(27, 15),
        layer_head(31, 0),
        layer_head(31, 1),
        layer_head(31, 2),
        layer_head(31, 3),
        layer_head(31, 4),
        layer_head(31, 5),
        layer_head(31, 6),
        layer_head(31, 7),
        layer_head(31, 9),
        layer_head(31, 10),
        layer_head(31, 11),
        layer_head(31, 13),
        layer_head(31, 14),
        layer_head(31, 15),
        layer_head(35, 1),
        layer_head(35, 5),
        layer_head(35, 7),
        layer_head(35, 8),
    ],
    // The first and the last cell of each grid the calibration read, and
    // the cells its blank priors put at least 5% of every head's peaks on.
    fallback: &[
        GridCells {
            rows: 128,
            cols: 128,
            cells: &[0, 127, 16383],
        },
        GridCells {
            rows: 96,
            cols: 96,
            cells: &[0, 1, 95, 9215],
        },
        GridCells {
            rows: 80,
            cols: 80,
            cells: &[0, 1, 79, 6399],
        },
        GridCells {
            rows: 64,
            cols: 64,
            cells: &[0, 1, 63, 4095],
        },
        GridCells {
            rows: 48,
            cols: 48,
            cells: &[0, 1, 40, 47, 2303],
        },
        GridCells {
            rows: 40,
            cols: 40,
            cells: &[0, 1, 33, 39, 1599],
        },
    ],
};

/// Qwen4-35B-A3B's NVFP4 file's head set (GitHub #1018): 45 heads of
/// attention layers 15 to 35, chosen as the trellis file's were, recorded in
/// `tools/pointing-scenes/pointing-heads-qwen4-a090c014.json`. Its
/// uncensored file reads the same set.
const QWEN4_NVFP4_SET: HeadSet = HeadSet {
    heads: &[
        layer_head(15, 3),
        layer_head(15, 9),
        layer_head(15, 10),
        layer_head(15, 12),
        layer_head(19, 14),
        layer_head(23, 0),
        layer_head(23, 2),
        layer_head(23, 3),
        layer_head(23, 4),
        layer_head(23, 5),
        layer_head(23, 6),
        layer_head(23, 7),
        layer_head(23, 8),
        layer_head(23, 10),
        layer_head(23, 13),
        layer_head(27, 0),
        layer_head(27, 1),
        layer_head(27, 2),
        layer_head(27, 3),
        layer_head(27, 4),
        layer_head(27, 5),
        layer_head(27, 6),
        layer_head(27, 7),
        layer_head(27, 8),
        layer_head(27, 9),
        layer_head(27, 10),
        layer_head(27, 11),
        layer_head(27, 12),
        layer_head(27, 13),
        layer_head(27, 15),
        layer_head(31, 0),
        layer_head(31, 1),
        layer_head(31, 2),
        layer_head(31, 3),
        layer_head(31, 4),
        layer_head(31, 5),
        layer_head(31, 6),
        layer_head(31, 7),
        layer_head(31, 9),
        layer_head(31, 13),
        layer_head(31, 14),
        layer_head(31, 15),
        layer_head(35, 5),
        layer_head(35, 7),
        layer_head(35, 8),
    ],
    fallback: &[
        GridCells {
            rows: 128,
            cols: 128,
            cells: &[0, 127, 16383],
        },
        GridCells {
            rows: 96,
            cols: 96,
            cells: &[0, 95, 9215],
        },
        GridCells {
            rows: 80,
            cols: 80,
            cells: &[0, 1, 79, 6399],
        },
        GridCells {
            rows: 64,
            cols: 64,
            cells: &[0, 1, 63, 4095],
        },
        GridCells {
            rows: 48,
            cols: 48,
            cells: &[0, 1, 47, 2303],
        },
        GridCells {
            rows: 40,
            cols: 40,
            cells: &[0, 1, 39, 1599],
        },
    ],
};

/// What one artifact is calibrated with: the pointing head, and the head set
/// read beside it when one was chosen (spec 14).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Calibration {
    /// The pointing head: which object, and the answer's confidence.
    pub head: PointingHead,
    /// The head set, or `None` on a load calibrated with a pointing head
    /// only — spec 13's reading, unchanged.
    pub set: Option<&'static HeadSet>,
    /// Whether a head `point` is served after a reasoning (GitHub #1003):
    /// the heads were chosen reading right after the question, so this is
    /// `true` only where the scenes the `point` was admitted on, asked again
    /// with a reasoning, held the floors it was admitted on. `false` refuses
    /// a `point` asked of the heads by name with a reasoning, and answers one
    /// with no `method` by the digit chain.
    pub point_after_reasoning: bool,
    /// The same for a head `box`, on the floors its box was admitted on.
    pub box_after_reasoning: bool,
    /// The images a `point` is read off the heads on (GitHub #1011), or
    /// `None` where it never is: a `point` then answers by the digit chain,
    /// and one asked of the heads by name is refused.
    pub point_served: Option<Served>,
    /// The same for a head `box`, read in the `point`'s pass; `None` on a
    /// load with no head set, and where the box missed its floors.
    pub box_served: Option<Served>,
    /// How a key the attention did not read is read (GitHub #1011, #1020).
    pub unread: UnreadKeys,
}

impl Calibration {
    /// This calibration with its sizes moved by the load's configuration
    /// (GitHub #1011, `model.point_head_cells` and `model.box_head_cells`):
    /// a field set is the size a reading the calibration serves is answered
    /// from, by default and by name, in place of the calibrated one; unset,
    /// the calibrated size stays. A field moves only what the calibration
    /// already serves: a reading served by name alone stays so, and one it
    /// does not serve from the heads stays unserved whatever its field says
    /// (no Qwen4-35B-A3B file serves a head `box`, so there a `box` stays
    /// the chain's), so no field serves a reading nobody measured.
    ///
    /// The largest image a reading answers on is its calibration's, the
    /// largest it was measured on, and no field moves it: a size set past
    /// it is refused ([`HeadCellsUnmeasured`]).
    pub fn with_head_cells(self, point: Option<u32>, boxed: Option<u32>) -> Result<Self, HeadCellsUnmeasured> {
        let moved = |reading: &'static str, served: Option<Served>, cells: Option<u32>| match (served, cells) {
            (Some(served), Some(cells)) => match served.largest_cells {
                Some(largest_cells) if cells > largest_cells => Err(HeadCellsUnmeasured { reading, cells, largest_cells }),
                _ => Ok(Some(Served { default_cells: served.default_cells.map(|_| cells), named_cells: cells, ..served })),
            },
            (served, _) => Ok(served),
        };
        Ok(Self {
            point_served: moved("point", self.point_served, point)?,
            box_served: moved("box", self.box_served, boxed)?,
            ..self
        })
    }

    /// This calibration with the size a `point`'s image is enlarged from
    /// moved by the load's configuration (GitHub #1027,
    /// `model.point_enlarge_cells`): set, that many image cells in place of
    /// the calibrated floor; unset, the calibrated one. It only raises the
    /// floor: a size under the calibrated one is refused
    /// ([`EnlargeCellsUnmeasured`]), since the heads were not measured to
    /// pass on an image that small enlarged. At the head size or over, no
    /// image is enlarged. A calibration that enlarges nothing ignores it.
    pub fn with_point_enlarge_cells(self, cells: Option<u32>) -> Result<Self, EnlargeCellsUnmeasured> {
        let (Some(served), Some(cells)) = (self.point_served, cells) else {
            return Ok(self);
        };
        let Some(enlarged) = served.enlarged else {
            return Ok(self);
        };
        if cells < enlarged.from_cells {
            return Err(EnlargeCellsUnmeasured { cells, smallest_cells: enlarged.from_cells });
        }
        let enlarged = Some(CalibratedEnlargement { from_cells: cells, ..enlarged });
        Ok(Self { point_served: Some(Served { enlarged, ..served }), ..self })
    }
}

/// `model.point_enlarge_cells` set under the smallest image the loaded
/// file's heads were measured to pass on enlarged (GitHub #1027): the load
/// is refused, since the field would serve a size nobody measured to pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EnlargeCellsUnmeasured {
    /// The size the field set, in image cells.
    pub cells: u32,
    /// The calibrated floor, in image cells.
    pub smallest_cells: u32,
}

/// A size field set past the largest image its reading was measured on
/// (GitHub #1011): the load is refused, since the field would serve a size
/// nobody measured.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeadCellsUnmeasured {
    /// The reading the field sizes: `point` or `box`.
    pub reading: &'static str,
    /// The size the field set, in image cells.
    pub cells: u32,
    /// The largest image the reading was measured on, in image cells.
    pub largest_cells: u32,
}

/// The images a reading of the heads answers on (GitHub #1011), in **image
/// cells**: the merged image tokens of the image's grid, `rows * cols` once
/// the image is prepared — a 2,560 px square is 80 x 80 = 6,400. As a
/// calibration records them (`served` in
/// `tools/pointing-scenes/pointing-heads-*.json`): the size a reading is
/// answered from, by default and by name, and the largest image measured.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Served {
    /// The fewest image cells a question with no `method` is answered from
    /// the heads on: the smallest size from which the reading beat the
    /// digit chain at every size measured (GitHub #1018's rule). `None`
    /// where such a question always takes the chain.
    pub default_cells: Option<u32>,
    /// The fewest image cells a question that names the heads is answered
    /// on: the smallest size from which the reading passed at every size,
    /// by beating the chain or by its share alone.
    pub named_cells: u32,
    /// The most image cells either is answered on: the largest image the
    /// reading was measured on. `None` where no size bounds it (the 27B's,
    /// admitted at 1,024 px and 4,096 px alike).
    pub largest_cells: Option<u32>,
    /// The smaller images the reading answers on once the server has
    /// enlarged them (GitHub #1027), or `None` where it enlarges none.
    pub enlarged: Option<CalibratedEnlargement>,
}

/// The images under a reading's size it answers on enlarged (GitHub #1027),
/// in image cells: calibration data, measured through the route
/// (`docs/findings/2026-12-24-qwen4-35b-a3bs-heads-answer-a-point-on-an-image-the-server-enlarges.md`)
/// and recorded beside the sizes (`enlarged_point` in
/// `tools/pointing-scenes/pointing-heads-qwen4-*.json`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CalibratedEnlargement {
    /// The fewest image cells enlarged: the smallest size measured to pass.
    pub from_cells: u32,
    /// The size an image is enlarged to: the file's calibrated head size,
    /// the only one the enlargement was measured at, so a head size the
    /// configuration moves does not move it.
    pub to_cells: u32,
}

/// The enlargement a load serves a question with (GitHub #1027,
/// [`Served::enlargement`]): an image of `from_cells` image cells or more
/// and under `below_cells` is enlarged to at least `to_cells`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Enlargement {
    /// The fewest image cells enlarged, inclusive.
    pub from_cells: u32,
    /// The size the heads read an image as it is from, exclusive here.
    pub below_cells: u32,
    /// The fewest image cells an enlarged image has.
    pub to_cells: u32,
}

impl Enlargement {
    /// Whether an image of `cells` image cells is enlarged.
    pub fn takes(&self, cells: u64) -> bool {
        (u64::from(self.from_cells)..u64::from(self.below_cells)).contains(&cells)
    }
}

impl Served {
    /// Every image, by default and by name: the 27B's `point`.
    pub const EVERY_IMAGE: Self = Self {
        default_cells: Some(0),
        named_cells: 0,
        largest_cells: None,
        enlarged: None,
    };

    /// Whether the heads answer an image of `cells` image cells, for a
    /// question that `named` them or one with no `method`: from its size,
    /// inclusive, up to the largest image measured, inclusive.
    pub fn answers(&self, cells: u32, named: bool) -> bool {
        let from = match named {
            true => Some(self.named_cells),
            false => self.default_cells,
        };
        from.is_some_and(|from| cells >= from) && self.largest_cells.is_none_or(|largest| cells <= largest)
    }

    /// The enlargement a question gets (GitHub #1027), one that `named` the
    /// heads or one with no `method`: `None` where the calibration enlarges
    /// nothing, where its floor is at the head size or over, and where the
    /// head size the load serves is past the size an image is enlarged to,
    /// which the heads then do not answer.
    pub fn enlargement(&self, named: bool) -> Option<Enlargement> {
        let CalibratedEnlargement { from_cells, to_cells } = self.enlarged?;
        let below_cells = match named {
            true => self.named_cells,
            false => self.default_cells?,
        };
        (from_cells < below_cells && self.answers(to_cells, named)).then_some(Enlargement { from_cells, below_cells, to_cells })
    }

    /// Whether an image's size decides this reading at all: not where the
    /// heads answer every image they answer, whatever its size (the 27B's
    /// `point`, and its `box` by name).
    pub fn is_sized(&self) -> bool {
        self.named_cells > 0 || self.default_cells.is_some_and(|cells| cells > 0) || self.largest_cells.is_some()
    }
}

/// How a calibration's maps read a key the attention did not read (GitHub
/// #1011, #1020).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnreadKeys {
    /// There is none to read: the 27B's attention reads every key, so a map
    /// holding a score that is not finite is one the leaf did not produce
    /// whole, and no answer.
    Refused,
    /// Past 2,051 keys, Qwen4-35B-A3B's attention reads only the keys its
    /// indexer lists, and the readout gives a key it did not list `-inf`.
    /// That key carries no mass: the reading over the keys the attention
    /// read, the one its calibration was chosen and judged on (GitHub
    /// #1018). A score that is not a number or is `+inf`, or a map with no
    /// key read, is still no map.
    NoMass,
}

/// The calibration table: artifact content hash → the heads that point.
///
/// The 27B's first: L39.h10 was chosen on the served artifact by
/// cross-validation over labelled synthetic scenes (every fold of every arm
/// picked it) and checked on sets it was never chosen on
/// (`docs/findings/2026-09-21-one-attention-head-points.md`,
/// `2026-09-21-the-head-points-in-the-engine.md`); its head set by spec 14's
/// selection rule (`docs/findings/2026-09-23-an-anchored-head-set-points-and-boxes.md`).
/// Recalibrating for a new artifact is the procedure in
/// `tools/pointing-scenes/README.md`, run with
/// `crates/server/tests/attention_head_point_gpu.rs`.
///
/// Then Qwen4-35B-A3B's four files (GitHub #1018,
/// `docs/findings/2026-12-23-qwen4-35b-a3bs-pointing-heads-by-image-size.md`),
/// each as its record in `tools/pointing-scenes/pointing-heads-qwen4-*.json`
/// says: its pointing head and head set, the sizes its `point` passed from,
/// no `box` (the head box missed the buttons' floor on every file), and no
/// reading after a reasoning (GitHub #993: the heads miss there). Each
/// uncensored file reads its standard file's heads, from the size its own
/// check passed from.
const CALIBRATED: &[([u8; 32], Calibration)] = &[
    (
        SERVED_NVFP4_27B,
        Calibration {
            head: PointingHead {
                gqa_ordinal: 9,
                query_head: 10,
            },
            set: Some(&SERVED_NVFP4_27B_SET),
            // GitHub #1003: measured on spec 15's scenes F1-F4 at `medium`
            // (`docs/findings/2026-12-22-the-27b-heads-after-a-reasoning.md`):
            // the point held every floor; the head box fell short on F1.
            point_after_reasoning: true,
            box_after_reasoning: false,
            // Admitted at 1,024 px and 4,096 px alike: every image. Its box
            // by name alone, the chain by default (spec 14 § Acceptance 6,
            // decided by a rule written before the measurement: `head` only
            // if the head box's IoU >= 0.5 rate is at least the chain box's
            // on every acceptance set; it was not on 1,024 px buttons, 43%
            // against 79%,
            // `docs/findings/2026-09-23-the-head-set-holds-through-decide.md`).
            point_served: Some(Served::EVERY_IMAGE),
            box_served: Some(Served {
                default_cells: None,
                ..Served::EVERY_IMAGE
            }),
            unread: UnreadKeys::Refused,
        },
    ),
    (QWEN4_TRELLIS, qwen4(layer_head(19, 4), &QWEN4_TRELLIS_SET, 6_400, Some(2_304))),
    (QWEN4_NVFP4, qwen4(layer_head(15, 3), &QWEN4_NVFP4_SET, 4_096, Some(2_040))),
    (QWEN4_UNCENSORED_TRELLIS, qwen4(layer_head(19, 4), &QWEN4_TRELLIS_SET, 6_400, Some(2_304))),
    // Its own check missed at 2,048 px (228 of 240 buttons against 230),
    // so it serves one size above its standard file.
    (QWEN4_UNCENSORED_NVFP4, qwen4(layer_head(15, 3), &QWEN4_NVFP4_SET, 6_400, Some(2_040))),
];

/// The largest image Qwen4-35B-A3B's heads were measured on: 4,096 px
/// square, 128 x 128 image cells (GitHub #1018). Calibration data, as the
/// heads are, and no configuration field: a field raising it would serve
/// sizes nobody measured, so `model.point_head_cells` set past it refuses
/// the load ([`Calibration::with_head_cells`]).
const QWEN4_LARGEST_CELLS: u32 = 16_384;

/// A Qwen4-35B-A3B calibration (GitHub #1018): `head` and `set`, a `point`
/// served from `cells` image cells by default and by name up to
/// [`QWEN4_LARGEST_CELLS`], and on a smaller image of `enlarged_from` cells
/// or more enlarged to `cells` (GitHub #1027), no `box`, nothing after a reasoning, and a key
/// the attention did not read carrying no mass.
const fn qwen4(head: PointingHead, set: &'static HeadSet, cells: u32, enlarged_from: Option<u32>) -> Calibration {
    let enlarged = match enlarged_from {
        Some(from_cells) => Some(CalibratedEnlargement { from_cells, to_cells: cells }),
        None => None,
    };
    Calibration {
        head,
        set: Some(set),
        point_after_reasoning: false,
        box_after_reasoning: false,
        point_served: Some(Served {
            default_cells: Some(cells),
            named_cells: cells,
            largest_cells: Some(QWEN4_LARGEST_CELLS),
            enlarged,
        }),
        box_served: None,
        unread: UnreadKeys::NoMass,
    }
}

/// The calibration recorded for `artifact`, or `None` when nobody
/// calibrated it — and then `point` answers with the digit chain.
///
/// Looked up by the full 32-byte hash: heads chosen for one model are never
/// read on another, however alike their names.
pub fn calibration(artifact: ArtifactHash) -> Option<Calibration> {
    CALIBRATED
        .iter()
        .find(|(hash, _)| hash == artifact.as_bytes())
        .map(|&(_, calibration)| calibration)
}

/// The pointing head calibrated for `artifact`, or `None` when nobody
/// calibrated one for it.
pub fn calibrated_head(artifact: ArtifactHash) -> Option<PointingHead> {
    calibration(artifact).map(|calibration| calibration.head)
}

/// Every artifact hash the table names — for the test that fails when the
/// served artifact changes without a recalibration.
pub fn calibrated_artifacts() -> impl Iterator<Item = ArtifactHash> {
    CALIBRATED.iter().map(|(hash, _)| ArtifactHash::from_bytes(*hash))
}

/// What one prefill job asks the leaf to read out of one layer's attention:
/// `head`'s query at the job's **last position**, dotted with the keys at
/// prompt positions `[key_begin, key_begin + key_count)`.
///
/// The third thing the `Compute` seam carries (ADR 0038), shaped like the
/// answer-token readout (ADR 0034): the job names what to read, the outcome
/// carries back exactly that — one `q · k / sqrt(head_dim)` per key, before
/// any softmax — and the full row never crosses.
///
/// The keys are the ones the layer's attention read, as it read them: the
/// cache's pages under BF16, the prompt route's materialized planes under
/// hq-e8-2b (codec decodes, with the residual window's rows exact). A leaf
/// that cannot read them says so, and the question fails; it never answers
/// from some other copy of the keys.
///
/// With a [`SetQuery`] (spec 14, ADR 0038) the job also names a head set:
/// every GQA layer holding one of its heads is read the same way, and one
/// argmax key index per head comes back beside the pointing head's scores,
/// with the four scores around it (spec 15, ADR 0038) — enough to read the
/// peak's position *inside* its image cell ([`AttentionScores`]) — or, over
/// a text span (GitHub #275, ADR 0041), every head's whole row. A read any
/// armed layer cannot make leaves the whole readout unread — never a partial
/// set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttentionQuery {
    /// The layer and query head read.
    pub head: PointingHead,
    /// The absolute prompt position of the first key read.
    pub key_begin: u32,
    /// How many consecutive keys are read — one score comes back for each.
    pub key_count: u32,
    /// The head set read beside the pointing head, or `None` for the
    /// pointing head alone — which then costs what it cost before spec 14:
    /// one armed layer.
    pub set: Option<SetQuery>,
}

/// The head set half of an [`AttentionQuery`] (spec 14, ADR 0038).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SetQuery {
    /// The heads, at most [`MAX_SET_HEADS`] — at most [`MAX_ROW_HEADS`] read
    /// in rows; whatever comes back per head comes back in this order.
    pub heads: Arc<[PointingHead]>,
    /// What is read of each head.
    pub read: SetRead,
}

/// What a [`SetQuery`] reads of each of its heads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SetRead {
    /// An image's head set (spec 14 and 15, ADR 0038): each head's
    /// argmax key, its score there and the four scores around it in the
    /// image grid.
    Peaks {
        /// Span-relative key indices no head's argmax may land on — the
        /// **fallback cells** ([`HeadSet::fallback_cells`]), at most
        /// [`MAX_EXCLUDED_KEYS`]. The pointing head's own scores still cover
        /// every key: its region rule reads the whole map.
        excluded: Arc<[u32]>,
        /// The image grid's columns (spec 15, ADR 0038). The span is a
        /// row-major grid, and the leaf walks it to find each peak's four
        /// in-line neighbours: the left neighbour of a cell in column 0 does
        /// not exist, and is never the previous row's last cell.
        grid_cols: u32,
    },
    /// A text span's head vote (GitHub #275, ADR 0041): every head's whole
    /// row, one pre-softmax score per key. A text span is no grid, and the
    /// vote reads each head's softmax mass per segment, which one key a
    /// head cannot say.
    Rows,
}

impl SetQuery {
    /// The query for `set` over a `rows` by `cols` image grid.
    pub fn for_grid(set: &HeadSet, rows: u32, cols: u32) -> Self {
        Self {
            heads: Arc::from(set.heads),
            read: SetRead::Peaks {
                excluded: Arc::from(set.fallback_cells(rows, cols)),
                grid_cols: cols,
            },
        }
    }

    /// The query for `heads` read in whole rows (GitHub #275).
    pub fn rows(heads: impl Into<Arc<[PointingHead]>>) -> Self {
        Self {
            heads: heads.into(),
            read: SetRead::Rows,
        }
    }

    /// The keys no head's argmax may land on: an image set's fallback cells,
    /// and none for rows.
    pub fn excluded(&self) -> &[u32] {
        match &self.read {
            SetRead::Peaks { excluded, .. } => excluded,
            SetRead::Rows => &[],
        }
    }
}

/// The most heads a [`SetQuery`] may name: every query head of every GQA
/// layer (16 x 24). What the leaf reserves its per-head results for.
pub const MAX_SET_HEADS: usize = 16 * 24;

/// The most heads a readout may bring **whole rows** back for (GitHub #275,
/// ADR 0041): a `locate`'s vote reads every key of every head, where a
/// `point`'s set reads one key a head. The served vote has 32 heads, and the
/// load reserves the rows' room for this many.
pub const MAX_ROW_HEADS: usize = 32;

/// The most keys a [`SetQuery`] may exclude. The leaf carries them as
/// launch arguments, not memory; the served calibration excludes four.
pub const MAX_EXCLUDED_KEYS: usize = 32;

/// What an [`AttentionQuery`] reads back across the `Compute` seam (ADR 0038,
/// ADR 0041): the pointing head's scores, and one key
/// index per head of the set with the four scores around it when it named an
/// image's set — at 4096 px that is 64 KB, 384 bytes and 1.5 KB, where every
/// head's row would be 6.3 MB — or every head's row when it named a text
/// span's: 32 heads over the vote's 4,554 keys, 583 KB, and over a
/// shortlist's window of up to 200,000 keys (GitHub #278), 25.6 MB. Nothing
/// else crosses.
#[derive(Debug, Clone, PartialEq)]
pub struct AttentionScores {
    /// The pointing head's `q · k / sqrt(head_dim)`, one per key of the
    /// span, in order, before any softmax.
    pub scores: Arc<[f32]>,
    /// One span-relative key index per head of the query's set, in the
    /// set's order: where that head's score peaks over the span minus the
    /// excluded keys (the larger index on a tie). `None` when the query
    /// named no set.
    pub set_argmax: Option<Arc<[u32]>>,
    /// Each head's score **at** its [`AttentionScores::set_argmax`] cell, in
    /// the set's order (spec 15, ADR 0038). It costs the leaf nothing: it is
    /// the high half of the packed value the argmax was reduced with.
    pub set_peak: Option<Arc<[f32]>>,
    /// Four scores per head of the set, in the set's order (spec 15,
    /// ADR 0038): the argmax's **left, right, up and down** neighbours in
    /// the image grid, in that order. `None` for a neighbour off the grid —
    /// a peak on the image's border has no score beyond it. The excluded
    /// keys are ordinary neighbours: a head may not *peak* on a fallback
    /// cell, but the score there is still the attention's.
    ///
    /// `None` when the query named no set, or one read in rows; otherwise
    /// `4 * heads` long.
    pub set_neighbours: Option<Arc<[Option<f32>]>>,
    /// Every head's row (GitHub #275, ADR 0041), row-major `[heads][span]`
    /// in the set's order: the same pre-softmax scores the pointing head's
    /// row carries, for each head. `None` unless the query read its set in
    /// [`SetRead::Rows`].
    pub set_rows: Option<Arc<[f32]>>,
}

impl AttentionScores {
    /// The pointing head's scores alone, as a query with no set reads them.
    pub fn pointing(scores: impl Into<Arc<[f32]>>) -> Self {
        Self {
            scores: scores.into(),
            set_argmax: None,
            set_peak: None,
            set_neighbours: None,
            set_rows: None,
        }
    }
}

/// The fewest tokens the chunk carrying an [`AttentionQuery`] may hold.
///
/// The leaf reads the keys where the layer's attention read them, and under
/// hq-e8-2b only the prompt attention says where (GitHub #335): a chunk of 8
/// tokens or fewer takes the small-T route, which decodes keys in registers
/// and leaves nothing to read. The scheduler keeps an attention readout's
/// last chunk above that, and the leaf fails the question if it ever meets
/// one that is not — a readout is a failed question, never a wrong point.
pub const ATTENTION_MIN_CHUNK_TOKENS: u32 = 9;

/// The threshold of TAG's region rule, on the min-max normalized map.
pub const REGION_THRESHOLD: f64 = 0.5;

/// One head's map, read into a point by [`read_head_map`].
///
/// `x` and `y` are in **grid units**: the cell in row `r`, column `c` has its
/// centre at `(c + 0.5, r + 0.5)`, so a reading spans `[0, cols]` by
/// `[0, rows]` and maps to any image the grid covers by its own side on each
/// axis ([`HeadReading::pixels`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeadReading {
    /// The region's weighted centre along the grid's columns.
    pub x: f64,
    /// The region's weighted centre along the grid's rows.
    pub y: f64,
    /// The grid's rows (merged image tokens down the image).
    pub rows: usize,
    /// The grid's columns (merged image tokens across the image).
    pub cols: usize,
    /// How many cells the region holds — one on most real maps: the head's
    /// map is peaked enough that TAG's rule is an argmax with a little
    /// smoothing.
    pub cells: usize,
    /// The region's share of the softmax over the span, in `[0, 1]`.
    ///
    /// The confidence spec 13 exposes: it separates hits from misses on the
    /// synthetic sets (AUC 0.65-0.84), where the region's spread does not.
    /// Not a calibrated probability.
    pub share: f64,
}

impl HeadReading {
    /// The point in pixels of an image `width` by `height` that the grid
    /// covers: each axis scaled by its own side, which is the processor's
    /// own grid-to-pixel scale (it resizes the whole image onto the grid,
    /// neither cropping nor padding).
    pub fn pixels(&self, width: u32, height: u32) -> (f64, f64) {
        (
            self.x * f64::from(width) / self.cols as f64,
            self.y * f64::from(height) / self.rows as f64,
        )
    }

    /// One grid cell in pixels of that image, per axis: the map's
    /// resolution, which is what a head point's `uncertainty` is.
    pub fn cell_pixels(&self, width: u32, height: u32) -> (f64, f64) {
        (
            f64::from(width) / self.cols as f64,
            f64::from(height) / self.rows as f64,
        )
    }

    /// The point on a `0..=scale` axis each way — the question's own scale
    /// (0-999 at three digits), rounded to the nearest unit.
    pub fn normalized(&self, scale: u64) -> (u64, u64) {
        let on = |fraction: f64| (fraction * scale as f64).round().clamp(0.0, scale as f64) as u64;
        (on(self.x / self.cols as f64), on(self.y / self.rows as f64))
    }
}

/// Read one head's `scores` over an image span into a point: TAG's region
/// rule over a `rows` by `cols` grid, row-major.
///
/// The map is `m = exp(s - max s)` — the softmax over the span, up to one
/// positive factor — min-max normalized; the cells at or above
/// [`REGION_THRESHOLD`] form 4-connected regions, the one with the highest
/// mean wins (the first in raster order on a tie), and the answer is its
/// centre weighted by the normalized map. A flat map, which min-max cannot
/// normalize, reads as its first cell, as the rule every finding used does;
/// its share, one cell's part of a uniform softmax, says what that is worth.
///
/// `None` when `scores` is not the grid's size, is empty, or holds a
/// non-finite score: a map the leaf did not produce whole is not a map.
pub fn read_head_map(scores: &[f32], rows: usize, cols: usize) -> Option<HeadReading> {
    read_head_map_with(scores, rows, cols, UnreadKeys::Refused)
}

/// [`read_head_map`], a key the attention did not read taken as `unread`
/// says (GitHub #1011): under [`UnreadKeys::NoMass`] a `-inf` score is a
/// key whose mass is zero — it is never in the region, and the share is the
/// region's part of the softmax over the keys read — and the map needs one
/// key read.
pub fn read_head_map_with(scores: &[f32], rows: usize, cols: usize, unread: UnreadKeys) -> Option<HeadReading> {
    if scores.is_empty() || rows.checked_mul(cols)? != scores.len() {
        return None;
    }
    let whole = match unread {
        UnreadKeys::Refused => scores.iter().all(|s| s.is_finite()),
        UnreadKeys::NoMass => {
            scores.iter().all(|&s| s.is_finite() || s == f32::NEG_INFINITY) && scores.iter().any(|s| s.is_finite())
        }
    };
    if !whole {
        return None;
    }
    let top = scores.iter().fold(f64::NEG_INFINITY, |a, &s| a.max(f64::from(s)));
    let mass: Vec<f64> = scores.iter().map(|&s| (f64::from(s) - top).exp()).collect();
    let total: f64 = mass.iter().sum();
    let lo = mass.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = mass.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let reading = |cells: &[usize], weights: &dyn Fn(usize) -> f64| {
        let weight: f64 = cells.iter().map(|&k| weights(k)).sum();
        let (mut x, mut y) = (0.0, 0.0);
        for &k in cells {
            x += ((k % cols) as f64 + 0.5) * weights(k) / weight;
            y += ((k / cols) as f64 + 0.5) * weights(k) / weight;
        }
        HeadReading {
            x,
            y,
            rows,
            cols,
            cells: cells.len(),
            share: (cells.iter().map(|&k| mass[k]).sum::<f64>() / total).clamp(0.0, 1.0),
        }
    };
    if hi <= lo {
        return Some(reading(&[0], &|_| 1.0));
    }
    let normalized: Vec<f64> = mass.iter().map(|&m| (m - lo) / (hi - lo)).collect();
    let on: Vec<bool> = normalized.iter().map(|&v| v >= REGION_THRESHOLD).collect();
    let mut seen = vec![false; normalized.len()];
    let mut best: Option<(f64, Vec<usize>)> = None;
    for start in 0..normalized.len() {
        if !on[start] || seen[start] {
            continue;
        }
        seen[start] = true;
        let mut stack = vec![start];
        let mut region = Vec::new();
        while let Some(k) = stack.pop() {
            region.push(k);
            let (row, col) = (k / cols, k % cols);
            let neighbours = [
                (row + 1 < rows).then(|| k + cols),
                (row > 0).then(|| k - cols),
                (col + 1 < cols).then(|| k + 1),
                (col > 0).then(|| k - 1),
            ];
            for n in neighbours.into_iter().flatten() {
                if on[n] && !seen[n] {
                    seen[n] = true;
                    stack.push(n);
                }
            }
        }
        let mean = region.iter().map(|&k| normalized[k]).sum::<f64>() / region.len() as f64;
        // Strictly greater: the region met first in raster order keeps a tie.
        if best.as_ref().is_none_or(|(high, _)| mean > *high) {
            best = Some((mean, region));
        }
    }
    let (_, region) = best?;
    Some(reading(&region, &|k| normalized[k]))
}

/// How far from the pointing head's point a head set's cell is kept: this
/// many times the median distance of the set's cells (spec 15; spec 14 kept
/// 2.0).
pub const KEEP_RADIUS: f64 = 3.0;

/// The extent spans the [`EXTENT_QUANTILE`] to `1 - EXTENT_QUANTILE`
/// quantiles of the kept positions on each axis (spec 15; spec 14 used 0.1).
pub const EXTENT_QUANTILE: f64 = 0.15;

/// The **allowance** the span is grown by on each side, in cells:
/// `ALLOWANCE_FLAT + ALLOWANCE_PER_N / n`, where `n` is the number of
/// distinct image cells the kept heads occupy (spec 15).
///
/// The span is a *lower bound* on the object — it reaches only the parts the
/// heads actually hit — and what one part leaves unobserved falls like
/// `1 / n`: on a synthetic scene the set tiles the object (17-56 distinct
/// cells, span ≈ the object), on a photograph it piles onto one distinctive
/// part (6-13, span ≈ half of it). Spec 14 grew a flat half cell, which
/// happened to pay for that on screenshots while overpaying by a whole cell
/// on 1024 px buttons — the one cell of its acceptance the head box lost
/// (`docs/findings/2026-09-23-the-head-box-is-quantised-to-the-cell.md`).
pub const ALLOWANCE_FLAT: f64 = 0.05;

/// The part of the [`ALLOWANCE_FLAT`] allowance that falls with the distinct
/// cells the kept heads occupy (spec 15).
pub const ALLOWANCE_PER_N: f64 = 4.5;

/// The fewest distinct cells the allowance is evaluated at (spec 15).
///
/// Three is the fewest any of the 783 scenes behind the rule reached, so
/// clamping here changes no measured answer; it stops a degenerate readout —
/// every head on one cell — from extrapolating the allowance to 4.55 cells
/// on evidence nothing was ever measured at. The rule is bounded to the
/// range it was chosen on rather than trusted outside it.
pub const ALLOWANCE_MIN_CELLS: usize = 3;

/// A box in pixels of the submitted image: `(x0, y0)` its top-left corner,
/// `(x1, y1)` its bottom-right.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Extent {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
}

impl Extent {
    /// The extent's centre: the anchored reading's point.
    pub fn centre(&self) -> (f64, f64) {
        ((self.x0 + self.x1) / 2.0, (self.y0 + self.y1) / 2.0)
    }
}

/// The **anchored reading** of a head set (spec 14): what [`read_anchored`]
/// returns.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnchoredReading {
    /// The pointing head's own reading — the anchor that names which
    /// object, and whose `cells` and `share` stay the answer's confidence.
    pub anchor: HeadReading,
    /// The **extent**: the object's box, clamped to the image.
    pub extent: Extent,
    /// How many of the set's heads the extent was spanned over.
    pub kept: usize,
    /// How many **distinct** image cells those heads peak on — what the
    /// allowance is read off (spec 15). Never zero when `kept` is not.
    pub distinct_cells: usize,
}

impl AnchoredReading {
    /// The point: the extent's centre.
    pub fn point(&self) -> (f64, f64) {
        self.extent.centre()
    }
}

/// Where a head's peak sits **inside** its image cell, along one axis (spec
/// 15): parabolic interpolation over the peak's score `b` and its two
/// in-line neighbours `a` (before) and `c` (after) — the standard
/// sub-sample peak estimator, in cells, clamped to `[-0.5, 0.5]`.
///
/// Zero when either neighbour is off the grid (`None`), or when the triple
/// is not a strict peak: a flat or non-concave triple has no sub-cell
/// position to read, and extrapolating one would move the box off the
/// object. The argmax makes `b < a` impossible for a head that peaked here,
/// but the rule survives it rather than trusting it.
pub fn sub_cell_offset(before: Option<f32>, peak: f32, after: Option<f32>) -> f64 {
    let (Some(a), Some(c)) = (before, after) else {
        return 0.0;
    };
    let (a, b, c) = (f64::from(a), f64::from(peak), f64::from(c));
    let curvature = a - 2.0 * b + c;
    if !(curvature < 0.0) {
        return 0.0; // flat, non-concave, or not a number
    }
    (0.5 * (a - c) / curvature).clamp(-0.5, 0.5)
}

/// Read a head set anchored on the pointing head into a box and its centre:
/// `anchor_scores` is the pointing head's map over a `rows` by `cols` grid,
/// row-major, `set_argmax` one cell per head of the set, `set_peak` that
/// head's score there, `set_neighbours` the four scores around it (left,
/// right, up, down — [`AttentionScores::set_neighbours`]), and the image
/// `width` by `height` pixels the grid covers.
///
/// The rule every number in spec 15 was measured with,
/// `tools/pointing-scenes/ensemble_score.py read_anchored`, in the same
/// arithmetic:
///
/// 1. the anchor is [`read_head_map`]'s point, in pixels;
/// 2. each head sits at its cell's centre plus its [`sub_cell_offset`] on
///    each axis, and is kept when its distance to the anchor is at most
///    [`KEEP_RADIUS`] times the larger of the positions' median distance and
///    one cell's longer side — so at least half of them always are;
/// 3. the extent is the [`EXTENT_QUANTILE`] and `1 - EXTENT_QUANTILE`
///    quantiles of the kept positions on each axis (NumPy's default linear
///    interpolation at position `(n - 1) * q`), grown by the allowance
///    [`ALLOWANCE_FLAT`] `+` [`ALLOWANCE_PER_N`] `/ n` cells on each side —
///    `n` the distinct cells the kept heads occupy, never under
///    [`ALLOWANCE_MIN_CELLS`] — and clamped to the image; the point is its
///    centre.
///
/// `None` when the anchor's map does not read ([`read_head_map`]), the set
/// is empty, a cell is outside the grid, or the peaks and neighbours are not
/// one and four per head: a set the leaf did not read whole is not a set.
pub fn read_anchored(
    anchor_scores: &[f32],
    set_argmax: &[u32],
    set_peak: &[f32],
    set_neighbours: &[Option<f32>],
    rows: usize,
    cols: usize,
    width: u32,
    height: u32,
) -> Option<AnchoredReading> {
    read_anchored_with(anchor_scores, set_argmax, set_peak, set_neighbours, rows, cols, width, height, UnreadKeys::Refused)
}

/// [`read_anchored`], the anchor's map read as [`read_head_map_with`] reads
/// it under `unread` (GitHub #1011). The set's peaks need nothing more: the
/// leaf never peaks a head on a key the attention did not read, and gives
/// such a key as a neighbour `None`, which [`sub_cell_offset`] reads as no
/// offset on that axis.
#[allow(clippy::too_many_arguments)]
pub fn read_anchored_with(
    anchor_scores: &[f32],
    set_argmax: &[u32],
    set_peak: &[f32],
    set_neighbours: &[Option<f32>],
    rows: usize,
    cols: usize,
    width: u32,
    height: u32,
    unread: UnreadKeys,
) -> Option<AnchoredReading> {
    let anchor = read_head_map_with(anchor_scores, rows, cols, unread)?;
    if set_argmax.is_empty() || set_argmax.iter().any(|&cell| cell as usize >= rows * cols) {
        return None;
    }
    if set_peak.len() != set_argmax.len() || set_neighbours.len() != 4 * set_argmax.len() {
        return None;
    }
    let (width, height) = (f64::from(width), f64::from(height));
    let (cw, ch) = (width / cols as f64, height / rows as f64);
    let (ax, ay) = (anchor.x * cw, anchor.y * ch);
    let positions: Vec<(f64, f64)> = set_argmax
        .iter()
        .zip(set_peak)
        .zip(set_neighbours.chunks_exact(4))
        .map(|((&cell, &peak), around)| {
            let cell = cell as usize;
            let dx = sub_cell_offset(around[0], peak, around[1]);
            let dy = sub_cell_offset(around[2], peak, around[3]);
            (
                ((cell % cols) as f64 + 0.5 + dx) * cw,
                ((cell / cols) as f64 + 0.5 + dy) * ch,
            )
        })
        .collect();
    let distances: Vec<f64> = positions.iter().map(|&(x, y)| (x - ax).hypot(y - ay)).collect();
    let scale = median(&distances).max(cw.max(ch));
    let kept: Vec<usize> = (0..positions.len())
        .filter(|&i| distances[i] <= KEEP_RADIUS * scale)
        .collect();
    let mut distinct: Vec<u32> = kept.iter().map(|&i| set_argmax[i]).collect();
    distinct.sort_unstable();
    distinct.dedup();
    let allowance =
        ALLOWANCE_FLAT + ALLOWANCE_PER_N / distinct.len().max(ALLOWANCE_MIN_CELLS) as f64;
    let (mut xs, mut ys): (Vec<f64>, Vec<f64>) = kept.iter().map(|&i| positions[i]).unzip();
    xs.sort_by(f64::total_cmp);
    ys.sort_by(f64::total_cmp);
    let (gx, gy) = (allowance * cw, allowance * ch);
    let extent = Extent {
        x0: (quantile(&xs, EXTENT_QUANTILE) - gx).max(0.0),
        y0: (quantile(&ys, EXTENT_QUANTILE) - gy).max(0.0),
        x1: (quantile(&xs, 1.0 - EXTENT_QUANTILE) + gx).min(width),
        y1: (quantile(&ys, 1.0 - EXTENT_QUANTILE) + gy).min(height),
    };
    Some(AnchoredReading {
        anchor,
        extent,
        kept: xs.len(),
        distinct_cells: distinct.len(),
    })
}

/// `numpy.median`: the middle value, or the mean of the two middle values.
fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    match n % 2 {
        1 => sorted[n / 2],
        _ => (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0,
    }
}

/// `numpy.quantile(sorted, q)` with its default linear method: the virtual
/// index `(n - 1) * q`, interpolated between its two order statistics the
/// way NumPy's `_lerp` does — from below under half the gap, from above at
/// or past it — so the port agrees with the reference to the last bit.
fn quantile(sorted: &[f64], q: f64) -> f64 {
    let position = (sorted.len() - 1) as f64 * q;
    let below = position.floor() as usize;
    let above = (below + 1).min(sorted.len() - 1);
    let t = position - below as f64;
    let (a, b) = (sorted[below], sorted[above]);
    let gap = b - a;
    match t >= 0.5 {
        true => b - gap * (1.0 - t),
        false => a + gap * t,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// GitHub #248: `--vision-max-tokens` resizes an image onto a smaller
    /// grid, and a point still lands where the full-size grid puts it —
    /// the same fraction of the *source* image, whatever the grid.
    #[test]
    fn a_point_maps_to_source_pixels_whatever_scale_the_image_was_resized_to() {
        // A single hot cell at (column 3 of 4, row 1 of 3) on the shrunk
        // grid, and the same place (12..16 of 16, 4..8 of 12) on the full one.
        let spike = |rows: usize, cols: usize, row: usize, col: usize| {
            let mut scores = vec![0.0f32; rows * cols];
            scores[row * cols + col] = 100.0;
            read_head_map(&scores, rows, cols).expect("a finite map").pixels(1024, 768)
        };
        let (shrunk_x, shrunk_y) = spike(3, 4, 1, 3);
        // Cell centres: (3 + 0.5) / 4 and (1 + 0.5) / 3 of the source.
        assert!((shrunk_x - 1024.0 * 3.5 / 4.0).abs() < 1.0, "{shrunk_x}");
        assert!((shrunk_y - 768.0 * 1.5 / 3.0).abs() < 1.0, "{shrunk_y}");
        let (full_x, full_y) = spike(12, 16, 6, 14);
        assert!((full_x - shrunk_x).abs() < 1024.0 / 16.0, "{full_x} vs {shrunk_x}");
        assert!((full_y - shrunk_y).abs() < 768.0 / 12.0, "{full_y} vs {shrunk_y}");
    }

    #[test]
    fn the_served_artifact_is_calibrated_to_l39_h10() {
        let head = calibrated_head(ArtifactHash::from_bytes(SERVED_NVFP4_27B));
        assert_eq!(
            head,
            Some(PointingHead {
                gqa_ordinal: 9,
                query_head: 10
            })
        );
        assert_eq!(head.unwrap().to_string(), "L39.h10");
    }

    /// Keyed by the whole hash: an artifact that differs in its last byte —
    /// or one nobody measured — has no head, and `point` answers by chain.
    #[test]
    fn any_other_artifact_has_no_pointing_head() {
        let mut other = SERVED_NVFP4_27B;
        other[31] ^= 1;
        assert_eq!(calibrated_head(ArtifactHash::from_bytes(other)), None);
        assert_eq!(calibrated_head(ArtifactHash::UNKNOWN), None);
        assert_eq!(calibration(ArtifactHash::from_bytes(other)), None);
    }

    /// Spec 14 § Calibration: the served artifact's set is the table the
    /// spec records — 96 heads over GQA layers 31 to 63, per layer as
    /// listed, the pointing head among them.
    #[test]
    fn the_served_artifact_carries_the_recorded_head_set() {
        let calibration = calibration(ArtifactHash::from_bytes(SERVED_NVFP4_27B)).expect("calibrated");
        let set = calibration.set.expect("the served artifact has a head set");
        assert_eq!(set.heads.len(), 96);
        assert!(set.heads.len() <= MAX_SET_HEADS);
        assert!(set.heads.contains(&calibration.head), "the pointing head is one of the set");
        let per_layer: Vec<(u32, usize)> = (7..16)
            .map(|ordinal| (4 * ordinal + 3, set.heads.iter().filter(|h| h.gqa_ordinal == ordinal).count()))
            .collect();
        assert_eq!(
            per_layer,
            [(31, 5), (35, 9), (39, 12), (43, 14), (47, 16), (51, 16), (55, 15), (59, 8), (63, 1)]
        );
        assert!(set.heads.iter().all(|h| h.gqa_ordinal >= 7 && h.query_head < 24), "layer 31 or deeper");
        let mut unique = set.heads.to_vec();
        unique.sort_by_key(|h| (h.gqa_ordinal, h.query_head));
        unique.dedup();
        assert_eq!(unique.len(), set.heads.len(), "no head twice");
    }

    /// The fallback cells: the first and the last on every grid, and the
    /// measured ones only on the grid they were measured on.
    #[test]
    fn fallback_cells_are_per_grid() {
        let set = &SERVED_NVFP4_27B_SET;
        assert_eq!(set.fallback_cells(32, 32), [0, 1, 223, 1023]);
        assert_eq!(set.fallback_cells(15, 27), [0, 404]);
        assert_eq!(set.fallback_cells(32, 31), [0, 991], "a grid of the same area is another grid");
        assert_eq!(set.fallback_cells(1, 1), [0], "one cell is both the first and the last");
        // What the leaf is handed: the measured cells with the first and the
        // last added — past MAX_EXCLUDED_KEYS the whole prefill is refused.
        for grid in set.fallback {
            assert!(set.fallback_cells(grid.rows, grid.cols).len() <= MAX_EXCLUDED_KEYS);
        }
        let query = SetQuery::for_grid(set, 32, 32);
        assert_eq!(query.heads.len(), 96);
        assert_eq!(query.excluded(), &[0, 1, 223, 1023]);
    }
}
