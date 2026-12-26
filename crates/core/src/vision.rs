//! Vision as a load option (GitHub #177, spec
//! of GitHub #174).
//!
//! Like speculation, vision is engine residency, chosen at load and frozen for
//! the life of that load: with a [`Vision`], the `vision/*` objects are bound
//! in their stored formats and the leaf reserves the encoder workspace for one
//! item (inside the prefill scratch, GitHub #212) and the embedding pool for
//! the envelope, before the sequence pool exists.
//! `None` is today's engine — nothing vision-related is bound or allocated.
//!
//! GitHub #178 adds what a multimodal request carries through the scheduler
//! ([`Multimodal`]), the chunk rule over its media items, and the per-item
//! encoder control the leaf's media encode step takes
//! ([`VisionItemControl`], the reference's `build_vision_control`).

pub use ignis_artifact::vision::{Grid, MediaItem, PreparedPrompt, TokenSpan};
pub use ignis_artifact::VisionResidency;

use ignis_artifact::InventoryEntry;

use crate::compute::ModelConfig;
use crate::types::TokenId;

/// The default vision envelope, in merged vision tokens per request (131,072
/// raw patches): the reference's own frontend limit.
pub const DEFAULT_VISION_MAX_TOKENS: u32 = 32_768;

/// The widest envelope a load accepts (`IGNIS_VISION_MAX_TOKENS_LIMIT`,
/// `kernel/include/ignis_model.h`).
pub const VISION_MAX_TOKENS_LIMIT: u32 = 1 << 20;

/// The artifact's `vision/*` object count: three patch/position globals, 27
/// blocks of twelve, and the merger's six.
pub const VISION_OBJECTS: usize = 3 + 27 * 12 + 6;

/// The leaf's vision allocation alignment (`kVisionWorkspaceAlignment`).
const VISION_ALIGN: u64 = 256;

/// The leaf's `IGNIS_MEDIA_ENCODE_POOL_FULL` (GitHub #243): the embedding
/// pool cannot take another item until one is released.
///
/// The one encode refusal a caller acts on rather than reports — every other
/// is -1 and means the call can never work. It lives here, and not beside
/// the rest of the step ABI, because the policy that clears it
/// (`RuntimeCompute`'s cache) is built without the `cuda` feature.
pub const MEDIA_ENCODE_POOL_FULL: i32 = -2;

/// Merged columns per embedding pool page (`IGNIS_MEDIA_EMBEDDING_PAGE_COLUMNS`,
/// GitHub #243): a page is [`EmbeddingWidth::page_bytes`], 1,280 KiB on the
/// 27B.
pub const EMBEDDING_PAGE_COLUMNS: u64 = 128;

/// The merger object whose rows are a media embedding's width, and its bias.
const MERGER_OUTPUT: [&str; 2] = ignis_artifact::nvfp4_27b::VISION_MERGER_OUTPUT;

/// How wide a media embedding is (GitHub #562): the rows the vision tower's
/// merger writes, which are the hidden width of the text model it feeds --
/// 5,120 on the 27B, 2,560 on Flash-Next (ADR 0087). Read off the `vision/*`
/// objects a load binds and checked against the model they are bound to
/// ([`Self::from_inventory`]), so the plans size the embedding pool the way
/// the leaf does, from the model's hidden width, and never from one family's
/// constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmbeddingWidth {
    hidden: u64,
}

/// Vision objects bound to a text model whose hidden width their merger does
/// not write, or that hold no merger at all (GitHub #562).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionWidthMismatch {
    /// The merger object that disagrees, or that the objects lack.
    pub object: &'static str,
    /// The rows it writes; `None` when the objects hold no such object.
    pub width: Option<u64>,
    /// The hidden width of the text model they are bound to.
    pub model_hidden: u64,
}

impl std::fmt::Display for VisionWidthMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self { object, width, model_hidden } = self;
        match width {
            Some(width) => write!(
                f,
                "vision object `{object}` is {width} wide, but the text model it is bound to is {model_hidden} wide"
            ),
            None => write!(
                f,
                "the vision objects have no `{object}`, which must write the {model_hidden}-wide hidden of the text model they are bound to"
            ),
        }
    }
}

impl std::error::Error for VisionWidthMismatch {}

impl EmbeddingWidth {
    /// The width `objects` (the inventory a load binds its vision tower by)
    /// write into a text model `model_hidden` wide ([`ModelConfig::hidden`]):
    /// the merger's `fc2` rows, refused unless they and its bias's are the
    /// model's.
    pub fn from_inventory(objects: &[InventoryEntry], model_hidden: u64) -> Result<Self, VisionWidthMismatch> {
        for object in MERGER_OUTPUT {
            let width = objects.iter().find(|entry| entry.name == object).and_then(|entry| entry.shape.first().copied());
            if width != Some(model_hidden) {
                return Err(VisionWidthMismatch { object, width, model_hidden });
            }
        }
        Ok(Self { hidden: model_hidden })
    }

    /// The 27B's: the vision objects it binds
    /// ([`ignis_artifact::vision_scope_27b`]) on its text model.
    pub fn qwen38_27b() -> Self {
        Self::from_inventory(&ignis_artifact::vision_scope_27b(), ModelConfig::qwen38_27b().hidden)
            .expect("the 27B's vision objects write its hidden width")
    }

    /// The rows of one merged column: the bound model's hidden width.
    pub fn hidden(self) -> u64 {
        self.hidden
    }

    /// One merged column, in BF16 bytes.
    fn column_bytes(self) -> u64 {
        self.hidden * 2
    }

    /// One embedding pool page, in bytes.
    pub fn page_bytes(self) -> u64 {
        self.column_bytes() * EMBEDDING_PAGE_COLUMNS
    }
}

/// The embedding pool a load that names none asks for (GitHub #243): zero,
/// which [`Vision::pool_bytes`] raises to its floor — one envelope-wide
/// item, at *this* load's envelope. Exactly what GitHub #177 always
/// reserved, so a load that says nothing does not move the VRAM plan, and a
/// short-context load does not suddenly reserve for a context it cannot
/// serve.
pub const DEFAULT_EMBEDDING_POOL_BYTES: u64 = 0;

/// The vision envelope a load reserves for, and the embedding pool it holds
/// encoded items in (GitHub #243).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Vision {
    max_tokens: u32,
    pool_bytes: u64,
    /// The most merged tokens one item may hold; 0 = none named, which the
    /// leaf reads as the envelope.
    item_max_tokens: u32,
    /// Where the load keeps the tower (ADR 0075, GitHub #414).
    residency: VisionResidency,
}

/// A vision envelope outside `1..=VISION_MAX_TOKENS_LIMIT`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionEnvelopeOutOfRange(pub u32);

impl std::fmt::Display for VisionEnvelopeOutOfRange {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "vision max tokens must be in 1..={VISION_MAX_TOKENS_LIMIT}, got {}",
            self.0
        )
    }
}

impl std::error::Error for VisionEnvelopeOutOfRange {}

impl Default for Vision {
    fn default() -> Self {
        Self {
            max_tokens: DEFAULT_VISION_MAX_TOKENS,
            pool_bytes: DEFAULT_EMBEDDING_POOL_BYTES,
            item_max_tokens: 0,
            residency: VisionResidency::default(),
        }
    }
}

impl Vision {
    /// An envelope of `max_tokens` merged vision tokens per request, with the
    /// default embedding pool.
    pub fn new(max_tokens: u32) -> Result<Self, VisionEnvelopeOutOfRange> {
        if max_tokens == 0 || max_tokens > VISION_MAX_TOKENS_LIMIT {
            return Err(VisionEnvelopeOutOfRange(max_tokens));
        }
        Ok(Self {
            max_tokens,
            pool_bytes: DEFAULT_EMBEDDING_POOL_BYTES,
            item_max_tokens: 0,
            residency: VisionResidency::default(),
        })
    }

    /// The same envelope holding encoded items in a `pool_bytes` pool
    /// (GitHub #243).
    ///
    /// The value is what the operator asked for; the leaf rounds it up to
    /// whole pages and floors it at the envelope's own output, because an
    /// item that fits the envelope has to fit the pool once everything else
    /// is released — a caller told "release something and retry" must be able
    /// to make progress. [`Self::pool_bytes`] reports the floored, rounded
    /// number, which is what the VRAM plan carries.
    pub fn with_pool_bytes(self, pool_bytes: u64) -> Self {
        Self { pool_bytes, ..self }
    }

    /// The same envelope with one item bounded at `item_max_tokens` merged
    /// tokens — the processor's own bound
    /// (`ProcessorOptions::max_item_tokens`), which it refuses any item past.
    /// The encoder only ever holds one item, so the leaf sizes its workspace
    /// for one of these rather than for the whole envelope; the embedding
    /// pool, which holds a request's items, keeps the envelope's floor.
    pub fn with_item_max_tokens(self, item_max_tokens: u32) -> Self {
        Self { item_max_tokens, ..self }
    }

    /// The item bound the load option carries; 0 when none was named.
    pub fn item_max_tokens(&self) -> u32 {
        self.item_max_tokens
    }

    /// The same envelope with the tower kept where `residency` says (ADR
    /// 0075): on the device, or in pinned host memory, staged into the
    /// prefill scratch for each media encode. The binder places the tower by
    /// it ([`crate::model_load::model_scope`]) and the leaf sizes the
    /// staging ring by it.
    pub fn with_residency(self, residency: VisionResidency) -> Self {
        Self { residency, ..self }
    }

    /// Where the load keeps the tower.
    pub fn residency(&self) -> VisionResidency {
        self.residency
    }

    /// The configured envelope, in merged vision tokens.
    pub fn max_tokens(&self) -> u32 {
        self.max_tokens
    }

    /// The embedding pool the leaf reserves, in bytes: whole pages, never
    /// below one envelope-wide item (GitHub #243), of embeddings `width`
    /// wide (GitHub #562).
    pub fn pool_bytes(&self, max_context_tokens: u32, width: EmbeddingWidth) -> u64 {
        let floor = self.output_transient_bytes(max_context_tokens, width);
        let want = self.pool_bytes.max(floor);
        want.div_ceil(width.page_bytes()) * width.page_bytes()
    }

    /// The pool's pages at `max_context_tokens`.
    pub fn pool_pages(&self, max_context_tokens: u32, width: EmbeddingWidth) -> u64 {
        self.pool_bytes(max_context_tokens, width) / width.page_bytes()
    }

    /// What the operator asked for, before the floor and the rounding — what
    /// the load option carries across the ABI.
    pub fn requested_pool_bytes(&self) -> u64 {
        self.pool_bytes
    }

    /// The envelope the leaf actually reserves for: no request can carry more
    /// vision tokens than its context holds.
    pub fn envelope_tokens(&self, max_context_tokens: u32) -> u32 {
        self.max_tokens.min(max_context_tokens)
    }

    /// One item's `[hidden, V]` BF16 encoder output at the envelope, `width`
    /// wide, rounded to the leaf's alignment — the widest single embedding,
    /// and so (GitHub #243) the floor under [`Self::pool_bytes`].
    pub fn output_transient_bytes(&self, max_context_tokens: u32, width: EmbeddingWidth) -> u64 {
        let bytes = width.column_bytes() * u64::from(self.envelope_tokens(max_context_tokens));
        bytes.div_ceil(VISION_ALIGN) * VISION_ALIGN
    }
}

/// The multimodal part of a request (GitHub #178): the prompt's three-axis
/// rope positions, its `rope_delta` and its media items, as the processor
/// prepared them. A text-only request carries none and takes today's path.
///
/// Invariant: `positions` is `3 * prompt tokens` long and every media item's
/// token span lies inside the prompt — [`Multimodal::from_prepared`] checks
/// it at the seam where a prepared prompt becomes a request, so the scheduler
/// and the leaf can index it without asking.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Multimodal {
    /// Axis-major `[3, T]`: temporal, height, width, over the whole prompt.
    pub positions: Vec<i32>,
    /// Decode rotates at `position + rope_delta`.
    pub rope_delta: i32,
    /// The media items in prompt order, their token spans ascending.
    pub media: Vec<MediaItem>,
}

/// The part of one media item a prefill chunk covers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkMedia {
    /// The item's index in [`Multimodal::media`].
    pub item: usize,
    /// The encoder output column of the first covered placeholder.
    pub first_column: u32,
    /// Chunk-relative positions of the covered placeholder columns.
    pub scatter_indices: Vec<i32>,
    /// Whether this chunk covers the item's last placeholder.
    pub completes_item: bool,
}

impl Multimodal {
    /// Split a prepared prompt into the tokens the scheduler submits and the
    /// multimodal part the request carries beside them.
    ///
    /// Panics when the prompt breaks the type's invariant (positions three
    /// per token, every span inside the prompt) — a logic error in whoever
    /// built it, caught here rather than indexing out of bounds on the model
    /// thread. The processor's own output always satisfies it.
    pub fn from_prepared(prompt: PreparedPrompt) -> (Vec<TokenId>, Self) {
        let tokens = prompt.token_ids.len();
        assert_eq!(
            prompt.positions.len(),
            3 * tokens,
            "a prepared prompt carries three positions per token"
        );
        assert!(
            prompt
                .media
                .iter()
                .all(|item| item.token_span.begin + item.token_span.count <= tokens),
            "a prepared prompt's media spans lie inside it"
        );
        let multimodal = Self {
            positions: prompt.positions,
            rope_delta: prompt.rope_delta,
            media: prompt.media,
        };
        (prompt.token_ids, multimodal)
    }

    /// Prompt tokens the positions cover.
    pub fn prompt_tokens(&self) -> usize {
        self.positions.len() / 3
    }

    /// Extend the prompt by `count` **text** tokens appended after it
    /// (GitHub #242), continuing its MRoPE positions and recomputing
    /// `rope_delta`. `false` when this prompt cannot be extended.
    ///
    /// A **constrained decode** forces a literal prefix — spec 06's `{"x":` — by
    /// putting it in the prompt rather than spending a constrained round per
    /// token on it. For a text prompt that is a `Vec::extend` and nothing
    /// else; for a multimodal one the positions have to grow with the
    /// tokens, or the leaf refuses the chunk outright (it checks
    /// `positions.len() == 3 * tokens`). The measured test
    /// (`classify_pointing_gpu.rs`) never met this: it forced its literal
    /// through a *second, text* prefill call after the multimodal one, which
    /// the server's chunker does not do.
    ///
    /// The rule is `assign_positions`' own, read off it rather than guessed:
    /// a run of text tokens takes consecutive positions on all three axes,
    /// continuing from where the run before it left off. The last token of a
    /// rendered prompt is the generation opener, which is text, so its
    /// position — identical on all three axes — is what the appended run
    /// continues from. `rope_delta` is `maximum + 1 - length`, and both
    /// terms move: the appended tokens may or may not raise the maximum
    /// (after a wide image they do not), so it is recomputed rather than
    /// left alone.
    ///
    /// Refuses when the prompt is empty or its last token is a media
    /// placeholder — then the last position is a *grid* coordinate, the
    /// three axes disagree, and continuing from any one of them would be a
    /// guess. Nothing renders such a prompt today (a template always ends in
    /// text), and a refusal is what an impossible prompt deserves rather
    /// than positions nobody can check.
    pub fn append_text(&mut self, count: usize) -> bool {
        let tokens = self.prompt_tokens();
        if tokens == 0 || count == 0 {
            return tokens > 0;
        }
        let last = tokens - 1;
        let axes: [i32; 3] = [
            self.positions[last],
            self.positions[tokens + last],
            self.positions[2 * tokens + last],
        ];
        if axes[0] != axes[1] || axes[1] != axes[2] {
            return false;
        }
        let maximum = self.rope_delta + tokens as i32;
        let appended: Vec<i32> = (1..=count as i32).map(|step| axes[0] + step).collect();
        let grown = tokens + count;
        let mut positions = Vec::with_capacity(3 * grown);
        for axis in 0..3 {
            positions.extend_from_slice(&self.positions[axis * tokens..(axis + 1) * tokens]);
            positions.extend_from_slice(&appended);
        }
        self.positions = positions;
        self.rope_delta =
            maximum.max(*appended.last().expect("count > 0")) + 1 - grown as i32;
        true
    }

    /// Axis-major `[3, len]` positions of the span `[start, start + len)`.
    pub fn span_positions(&self, start: usize, len: usize) -> Vec<i32> {
        let tokens = self.prompt_tokens();
        (0..3)
            .flat_map(|axis| &self.positions[axis * tokens + start..axis * tokens + start + len])
            .copied()
            .collect()
    }

    /// The three axes (temporal, height, width) of the prompt position
    /// before `start`, or `None` at the prompt's first (GitHub #624): what a
    /// span from `start` passes the leaf, whose MTP head rotates its row
    /// there where the target's hidden at that position rotated.
    pub fn axes_before(&self, start: usize) -> Option<[i32; 3]> {
        let tokens = self.prompt_tokens();
        (start > 0).then(|| std::array::from_fn(|axis| self.positions[axis * tokens + start - 1]))
    }

    fn item_end(item: &MediaItem) -> usize {
        item.token_span.begin + item.token_span.count
    }

    /// How many of `take` tokens from `start` one prefill chunk may carry: a
    /// chunk holds at most one media item's placeholders, so it stops where
    /// a second item would begin. A media item may still span several
    /// chunks.
    pub fn cap_chunk(&self, start: u32, take: u32) -> u32 {
        let (start, end) = (start as usize, start as usize + take as usize);
        let mut overlapping = self
            .media
            .iter()
            .filter(|item| Self::item_end(item) > start && item.token_span.begin < end);
        match (overlapping.next(), overlapping.next()) {
            (Some(_), Some(second)) => (second.token_span.begin - start) as u32,
            _ => take,
        }
    }

    /// The last whole-page boundary at or before `at` that does not fall
    /// **inside** a media item's placeholder span (GitHub #193), or 0.
    ///
    /// Retained state — a shared prefix, a retained prefix — is cut at whole
    /// KV pages, and a page floor lands mid-image whenever an image straddles
    /// a page boundary, which a picture hundreds of tokens long almost always
    /// does. The boundary walks back to the page holding the item's first
    /// placeholder rather than being refused: the head before the image is
    /// still the history every sibling shares, whatever picture it sent. A
    /// boundary exactly at an item's first placeholder is outside it. A
    /// question's state is kept inside an item too (GitHub #1032,
    /// [`crate::question_cuts::QuestionCuts`]): the text after its picture is
    /// usually too short to keep any outside it.
    pub fn floor_outside_media(&self, at: u32, page_tokens: u32) -> u32 {
        if page_tokens == 0 {
            return 0;
        }
        let mut floor = (at / page_tokens) * page_tokens;
        // Walking back past one item can land inside the one before it; the
        // items are ascending, so one pass from the last item down settles it.
        for item in self.media.iter().rev() {
            let begin = item.token_span.begin as u32;
            if begin < floor && floor < begin + item.token_span.count as u32 {
                floor = (begin / page_tokens) * page_tokens;
            }
        }
        floor
    }

    /// The media item the chunk `[start, start + len)` covers, if any. The
    /// chunk must already be capped by [`Self::cap_chunk`].
    pub fn chunk_media(&self, start: u32, len: u32) -> Option<ChunkMedia> {
        let (start, end) = (start as usize, start as usize + len as usize);
        let item = self
            .media
            .iter()
            .position(|item| Self::item_end(item) > start && item.token_span.begin < end)?;
        let span = self.media[item].token_span;
        let (from, to) = (span.begin.max(start), Self::item_end(&self.media[item]).min(end));
        Some(ChunkMedia {
            item,
            first_column: (from - span.begin) as u32,
            scatter_indices: (from - start..to - start).map(|i| i as i32).collect(),
            completes_item: to == Self::item_end(&self.media[item]),
        })
    }
}

/// The side of the 2-D position-embedding table the encoder interpolates
/// (48 x 48).
const POSITION_SIDE: i32 = 48;

/// One media item's encoder control (the reference's `VisionItemControl`,
/// `impl/vision/control.cpp`): computed on the host and handed to the media
/// encode step with the item's patch rows.
#[derive(Debug, Clone, PartialEq)]
pub struct VisionItemControl {
    /// Raw patches (patch rows) the item carries.
    pub patches: u32,
    /// Merged tokens the encoder emits (`patches / 4`).
    pub merged_tokens: u32,
    /// Attention segments: one per temporal frame.
    pub segment_count: u32,
    /// Axis-major `[P, 2]` vision RoPE positions: every patch's row, then
    /// every patch's column, in 2x2 merge-block order.
    pub position_ids: Vec<i32>,
    /// `[segments + 1]` segment bounds over the patches.
    pub cu_seqlens: Vec<i32>,
    /// `[4, P]` bilinear position-table corners, four per patch.
    pub position_table_indices: Vec<i32>,
    /// `[4, P]` their weights, four per patch.
    pub position_table_weights: Vec<f32>,
}

fn table_coordinate(index: i32, size: i32) -> f32 {
    if size <= 1 {
        0.0
    } else {
        index as f32 * (POSITION_SIDE - 1) as f32 / (size - 1) as f32
    }
}

/// The encoder control of an item on `grid`, step for step the reference's.
/// The grid's height and width are merge-aligned by construction (the
/// processor's smart resize).
pub fn vision_item_control(grid: Grid) -> VisionItemControl {
    const MERGE: i32 = 2;
    let (t, h, w) = (grid.t as i32, grid.h as i32, grid.w as i32);
    let patches = (t * h * w) as usize;
    let mut control = VisionItemControl {
        patches: patches as u32,
        merged_tokens: (patches / 4) as u32,
        segment_count: t as u32,
        position_ids: vec![0; patches * 2],
        cu_seqlens: vec![0],
        position_table_indices: Vec::with_capacity(patches * 4),
        position_table_weights: Vec::with_capacity(patches * 4),
    };
    let mut cursor = 0;
    for _ in 0..t {
        control.cu_seqlens.push(control.cu_seqlens.last().unwrap() + h * w);
        for block_y in 0..h / MERGE {
            for block_x in 0..w / MERGE {
                for inner_y in 0..MERGE {
                    for inner_x in 0..MERGE {
                        let (y, x) = (block_y * MERGE + inner_y, block_x * MERGE + inner_x);
                        control.position_ids[cursor] = y;
                        control.position_ids[patches + cursor] = x;
                        cursor += 1;
                        let (yf, xf) = (table_coordinate(y, h), table_coordinate(x, w));
                        let (y0, x0) = (yf as i32, xf as i32);
                        let (y1, x1) = ((y0 + 1).min(POSITION_SIDE - 1), (x0 + 1).min(POSITION_SIDE - 1));
                        let (wy, wx) = (yf - y0 as f32, xf - x0 as f32);
                        control.position_table_indices.extend([
                            y0 * POSITION_SIDE + x0,
                            y0 * POSITION_SIDE + x1,
                            y1 * POSITION_SIDE + x0,
                            y1 * POSITION_SIDE + x1,
                        ]);
                        control.position_table_weights.extend([
                            (1.0 - wy) * (1.0 - wx),
                            (1.0 - wy) * wx,
                            wy * (1.0 - wx),
                            wy * wx,
                        ]);
                    }
                }
            }
        }
    }
    control
}

#[cfg(test)]
mod tests {
    use super::*;
    use ignis_artifact::flash_next::vision as flash_next_vision;

    /// The objects a Flash-Next load binds its tower by, its merger 2,560 wide.
    fn flash_next_tower() -> Vec<InventoryEntry> {
        flash_next_vision::scope(&flash_next_vision::geometry())
    }

    fn item(begin: usize, count: usize) -> MediaItem {
        // A grid of `count` merged tokens laid out in one row.
        MediaItem {
            grid: Grid { t: 1, h: 2, w: 2 * count as u32 },
            token_span: TokenSpan { begin, count },
            patches: Vec::new(),
            content_digest: [0; 32],
        }
    }

    fn multimodal(tokens: usize, media: Vec<MediaItem>) -> Multimodal {
        let positions = (0..3).flat_map(|axis| (0..tokens).map(move |t| (axis * 1000 + t) as i32)).collect();
        Multimodal { positions, rope_delta: -3, media }
    }

    /// GitHub #242: appending a forced literal must produce exactly the
    /// positions the processor would have produced had the literal been part
    /// of the render.
    ///
    /// The oracle is `assign_positions` itself, run over the longer prompt —
    /// not a restatement of its rule here. A prompt with an image in it is
    /// where the two could disagree: after a wide image `current` and
    /// `maximum` have parted company, and continuing from the wrong one
    /// shifts every appended token.
    #[test]
    fn appended_text_takes_the_positions_the_processor_would_have_given_it() {
        use ignis_artifact::vision::layout::{IMAGE, TEXT, assign_positions};

        // A 4x6 merged grid: `maximum` runs ahead of `current` on the width
        // axis, which is the case a naive `maximum + 1` gets wrong.
        let grid = Grid { t: 1, h: 4 * 2, w: 6 * 2 };
        let placeholders = 4 * 6;
        let build = |tail: usize| {
            let mut types = vec![TEXT; 3];
            types.extend(std::iter::repeat_n(IMAGE, placeholders));
            types.extend(std::iter::repeat_n(TEXT, tail));
            let (positions, spans, rope_delta) =
                assign_positions(&types, &[grid]).expect("a legal layout");
            Multimodal {
                positions,
                rope_delta,
                media: vec![MediaItem {
                    grid,
                    token_span: spans[0],
                    patches: Vec::new(),
                    content_digest: [0; 32],
                }],
            }
        };

        for appended in [1, 5, 9] {
            let mut grown = build(2);
            assert!(grown.append_text(appended), "a prompt ending in text extends");
            assert_eq!(
                grown,
                build(2 + appended),
                "appending {appended} token(s) must give the render's own positions"
            );
        }

        // A prompt whose last token is a placeholder has no single position
        // to continue from, and says so rather than guessing one.
        let mut ends_in_media = build(0);
        assert!(!ends_in_media.append_text(1));
    }

    #[test]
    fn a_chunk_holds_at_most_one_media_item() {
        let prompt = multimodal(100, vec![item(10, 20), item(40, 20), item(70, 5)]);
        // From the start, the chunk runs up to the second item's first
        // placeholder.
        assert_eq!(prompt.cap_chunk(0, 64), 40);
        // A chunk inside one item and ending before the next is untouched.
        assert_eq!(prompt.cap_chunk(15, 20), 20);
        // Starting inside the second item, it stops where the third begins.
        assert_eq!(prompt.cap_chunk(45, 55), 25);
        // Text alone, or one item, is never cut.
        assert_eq!(prompt.cap_chunk(75, 25), 25);
        assert_eq!(multimodal(10, Vec::new()).cap_chunk(0, 10), 10);
    }

    #[test]
    fn a_chunk_names_the_item_columns_it_covers() {
        let prompt = multimodal(100, vec![item(10, 20), item(40, 20)]);
        assert_eq!(prompt.chunk_media(0, 5), None);
        // The item's first 8 placeholders, at chunk columns 10..18.
        let head = prompt.chunk_media(0, 18).unwrap();
        assert_eq!((head.item, head.first_column, head.completes_item), (0, 0, false));
        assert_eq!(head.scatter_indices, (10..18).collect::<Vec<i32>>());
        // The rest of the item from column 8, and text after it.
        let tail = prompt.chunk_media(18, 22).unwrap();
        assert_eq!((tail.item, tail.first_column, tail.completes_item), (0, 8, true));
        assert_eq!(tail.scatter_indices, (0..12).collect::<Vec<i32>>());
        let second = prompt.chunk_media(40, 60).unwrap();
        assert_eq!((second.item, second.first_column, second.completes_item), (1, 0, true));
    }

    #[test]
    fn a_page_floor_never_lands_inside_an_image() {
        let prompt = multimodal(200, vec![item(20, 30), item(60, 50)]);
        // Text before any image, and a floor exactly at an image's first
        // placeholder, stand.
        assert_eq!(prompt.floor_outside_media(19, 16), 16);
        assert_eq!(prompt.floor_outside_media(20, 4), 20);
        // 48 is inside 20..50: back to the page holding placeholder 20.
        assert_eq!(prompt.floor_outside_media(50, 16), 16);
        // 96 is inside 60..110, and its first placeholder's page (48) is
        // inside 20..50 in turn: both walk back.
        assert_eq!(prompt.floor_outside_media(100, 16), 16);
        // Past both images, the plain floor.
        assert_eq!(prompt.floor_outside_media(130, 16), 128);
        assert_eq!(prompt.floor_outside_media(130, 0), 0);
        assert_eq!(multimodal(64, Vec::new()).floor_outside_media(63, 16), 48);
    }

    #[test]
    fn span_positions_are_axis_major_slices() {
        let prompt = multimodal(5, Vec::new());
        assert_eq!(prompt.span_positions(1, 2), [1, 2, 1001, 1002, 2001, 2002]);
    }

    /// GitHub #624: the axes of the position before a span, the column the
    /// prompt's positions hold there; none before the prompt's first.
    #[test]
    fn the_axes_before_a_span_are_the_prompts_column_before_it() {
        let prompt = multimodal(5, Vec::new());
        assert_eq!(prompt.axes_before(0), None);
        assert_eq!(prompt.axes_before(1), Some([0, 1000, 2000]));
        assert_eq!(prompt.axes_before(4), Some([3, 1003, 2003]));
    }

    #[test]
    fn a_prepared_prompt_splits_into_tokens_and_its_multimodal_part() {
        let prompt = PreparedPrompt {
            token_ids: vec![7, 8],
            token_types: vec![0, 0],
            positions: vec![0, 1, 0, 1, 0, 1],
            rope_delta: 0,
            media: vec![item(0, 1)],
            frontiers: Vec::new(),
        };
        let (tokens, multimodal) = Multimodal::from_prepared(prompt);
        assert_eq!(tokens, [7, 8]);
        assert_eq!(multimodal.prompt_tokens(), 2);
        assert_eq!(multimodal.media.len(), 1);
    }

    #[test]
    fn item_control_follows_the_merge_block_order() {
        let control = vision_item_control(Grid { t: 1, h: 4, w: 4 });
        assert_eq!((control.patches, control.merged_tokens, control.segment_count), (16, 4, 1));
        assert_eq!(control.cu_seqlens, [0, 16]);
        // Block (0,0) then block (0,1): rows 0,0,1,1 and columns 0,1,0,1 / 2,3,2,3.
        assert_eq!(&control.position_ids[..8], [0, 0, 1, 1, 0, 0, 1, 1]);
        assert_eq!(&control.position_ids[16..24], [0, 1, 0, 1, 2, 3, 2, 3]);
        // Patch 1 is (y 0, x 1): x lands 47/3 of the way along the table.
        let xf = 47.0f32 / 3.0;
        let wx = xf - 15.0;
        assert_eq!(&control.position_table_indices[4..8], [15, 16, 48 + 15, 48 + 16]);
        assert_eq!(&control.position_table_weights[4..8], [1.0 - wx, wx, 0.0, 0.0]);
        // The last patch sits on the table's far corner.
        assert_eq!(&control.position_table_indices[60..64], [47 * 48 + 47; 4]);
        assert_eq!(control.position_table_weights[60], 1.0);
    }

    #[test]
    fn a_video_grid_gets_one_segment_per_frame() {
        let control = vision_item_control(Grid { t: 2, h: 2, w: 2 });
        assert_eq!(control.cu_seqlens, [0, 4, 8]);
        assert_eq!(control.segment_count, 2);
        // A two-patch axis spans the table end to end: patch (0,0) reads the
        // first corner cell, patch (1,1) the last.
        assert_eq!(&control.position_table_indices[..4], [0, 1, 48, 49]);
        assert_eq!(&control.position_table_weights[..4], [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(&control.position_table_indices[12..16], [47 * 48 + 47; 4]);
    }

    #[test]
    fn the_default_envelope_is_the_references() {
        assert_eq!(Vision::default().max_tokens(), 32_768);
    }

    #[test]
    fn an_envelope_outside_the_range_is_refused() {
        assert_eq!(Vision::new(0), Err(VisionEnvelopeOutOfRange(0)));
        assert!(Vision::new(VISION_MAX_TOKENS_LIMIT + 1).is_err());
        assert_eq!(Vision::new(1).unwrap().max_tokens(), 1);
        assert_eq!(
            Vision::new(VISION_MAX_TOKENS_LIMIT).unwrap().max_tokens(),
            VISION_MAX_TOKENS_LIMIT
        );
    }

    #[test]
    fn the_envelope_is_capped_by_the_context() {
        let vision = Vision::default();
        assert_eq!(vision.envelope_tokens(40_960), 32_768);
        assert_eq!(vision.envelope_tokens(1024), 1024);
    }

    #[test]
    fn the_output_transient_is_one_items_bf16_hidden_columns() {
        // 5120 x 32768 x 2 bytes, already a multiple of 256.
        let width = EmbeddingWidth::qwen38_27b();
        assert_eq!(Vision::default().output_transient_bytes(262_144, width), 335_544_320);
        assert_eq!(Vision::new(1).unwrap().output_transient_bytes(4096, width), 10_240);
    }

    #[test]
    fn the_vision_object_count_is_the_artifacts() {
        assert_eq!(VISION_OBJECTS, 333);
    }

    #[test]
    fn a_page_is_a_whole_number_of_columns_and_of_alignment_units() {
        // A column is 5120 x 2 = 10,240 bytes = 40 x 256, so every page
        // boundary is a 256-aligned address whatever the page width is —
        // which is what lets the encoder write and the prefill read at a
        // page pointer with the same ops they used on one flat buffer.
        let width = EmbeddingWidth::qwen38_27b();
        assert_eq!(width.hidden(), 5120, "the 27B's merger writes its hidden");
        assert_eq!(width.page_bytes(), 1_310_720);
        assert_eq!(width.page_bytes() % VISION_ALIGN, 0);
        assert_eq!(width.hidden() * 2 % VISION_ALIGN, 0);
    }

    #[test]
    fn the_default_pool_is_exactly_what_the_output_transient_always_was() {
        // GitHub #243 must not move the VRAM plan for a load that asks for
        // nothing: the default pool is one envelope-wide embedding, which is
        // the reservation GitHub #177 took.
        let vision = Vision::default();
        let width = EmbeddingWidth::qwen38_27b();
        assert_eq!(DEFAULT_EMBEDDING_POOL_BYTES, 0, "zero asks for the floor");
        assert_eq!(vision.pool_bytes(262_144, width), vision.output_transient_bytes(262_144, width));
        assert_eq!(vision.pool_bytes(262_144, width), 335_544_320);
        assert_eq!(vision.pool_pages(262_144, width), 256);
        // And at a short context the floor moves with the envelope, rather
        // than reserving 320 MiB for tokens this load can never carry.
        assert_eq!(vision.pool_bytes(2048, width), vision.output_transient_bytes(2048, width));
        assert_eq!(vision.pool_bytes(2048, width), 16 * width.page_bytes());
    }

    #[test]
    fn a_pool_is_floored_at_one_envelope_wide_item_and_rounded_to_pages() {
        // The floor is the termination argument for the caller's eviction
        // loop: an item that fits the envelope has to fit the pool once
        // everything else is released, or "release something and retry"
        // never ends. Asking for less is raised, not refused.
        let vision = Vision::default().with_pool_bytes(1024);
        let width = EmbeddingWidth::qwen38_27b();
        assert_eq!(vision.requested_pool_bytes(), 1024);
        assert_eq!(vision.pool_bytes(262_144, width), 335_544_320);

        // Above the floor it is the request, rounded up to whole pages.
        let big = Vision::default().with_pool_bytes(335_544_320 + 1);
        assert_eq!(big.pool_bytes(262_144, width), 335_544_320 + width.page_bytes());
        assert_eq!(big.pool_pages(262_144, width), 257);
    }

    #[test]
    fn an_item_bound_sizes_the_encoder_and_leaves_the_pool_alone() {
        assert_eq!(Vision::default().item_max_tokens(), 0, "no bound named: the leaf reads the envelope");
        let bounded = Vision::default().with_item_max_tokens(16_384);
        assert_eq!(bounded.item_max_tokens(), 16_384);
        assert_eq!(bounded.max_tokens(), 32_768, "the request's envelope does not move");
        // The pool holds a request's items, so its floor stays one
        // envelope-wide item whatever one item may be.
        let width = EmbeddingWidth::qwen38_27b();
        assert_eq!(bounded.pool_bytes(262_144, width), Vision::default().pool_bytes(262_144, width));
    }

    #[test]
    fn a_small_context_lowers_the_floor_with_the_envelope() {
        // The envelope is capped by the context, so a short-context load
        // floors the pool far lower — and a pool asked for in bytes is then
        // as many items as fit, not one.
        let vision = Vision::new(1024).unwrap().with_pool_bytes(0);
        let width = EmbeddingWidth::qwen38_27b();
        assert_eq!(vision.pool_bytes(4096, width), 8 * width.page_bytes());
        assert_eq!(vision.output_transient_bytes(4096, width), 1024 * 5120 * 2);
        assert_eq!(vision.pool_bytes(4096, width), vision.output_transient_bytes(4096, width));
    }

    /// GitHub #562: the pool's page is as wide as the vision objects a load
    /// binds write. Flash-Next's tower, its merger 2,560 wide (ADR 0087),
    /// plans pages of half the 27B's 1,280 KiB, and at the default envelope a
    /// pool of 2,560 x 32,768 BF16 = 160 MiB (#555).
    #[test]
    fn a_2560_wide_inventory_plans_a_pool_of_half_the_27bs_page_bytes() {
        let width = EmbeddingWidth::from_inventory(&flash_next_tower(), 2560).expect("the merger writes the model's hidden");
        assert_eq!(width.hidden(), 2560);
        assert_eq!(width.page_bytes(), 655_360);
        assert_eq!(2 * width.page_bytes(), EmbeddingWidth::qwen38_27b().page_bytes());
        assert_eq!(width.page_bytes() % VISION_ALIGN, 0, "a page boundary stays a 256-aligned address");

        let vision = Vision::default();
        assert_eq!(vision.output_transient_bytes(262_144, width), 160 << 20);
        assert_eq!(vision.pool_bytes(262_144, width), 160 << 20);
        assert_eq!(vision.pool_pages(262_144, width), 256);
        // A named pool is rounded up to the narrower pages.
        let named = Vision::default().with_pool_bytes((160 << 20) + 1);
        assert_eq!(named.pool_bytes(262_144, width), (160 << 20) + 655_360);
        assert_eq!(named.pool_pages(262_144, width), 257);
    }

    /// GitHub #562: an inventory is bound to a text model only when its
    /// merger writes that model's hidden width, both the projection and its
    /// bias; otherwise the load is refused naming the object and both widths.
    #[test]
    fn an_inventory_whose_widths_disagree_with_its_model_is_refused() {
        let refusal = EmbeddingWidth::from_inventory(&flash_next_tower(), 5120).expect_err("Flash-Next's tower on the 27B");
        assert_eq!(refusal, VisionWidthMismatch { object: "vision/merger/fc2", width: Some(2560), model_hidden: 5120 });
        let message = refusal.to_string();
        assert!(message.contains("vision/merger/fc2") && message.contains("2560") && message.contains("5120"), "{message}");
        let refusal = EmbeddingWidth::from_inventory(&ignis_artifact::vision_scope_27b(), 2560).expect_err("the 27B's tower on Flash-Next");
        assert_eq!(refusal, VisionWidthMismatch { object: "vision/merger/fc2", width: Some(5120), model_hidden: 2560 });

        // A bias as wide as another model is refused though the projection agrees.
        let mut torn = flash_next_tower();
        torn.iter_mut().find(|e| e.name == "vision/merger/fc2_bias").expect("the bias").shape = &[5120];
        let refusal = EmbeddingWidth::from_inventory(&torn, 2560).expect_err("the bias disagrees");
        assert_eq!(refusal, VisionWidthMismatch { object: "vision/merger/fc2_bias", width: Some(5120), model_hidden: 2560 });

        // Objects with no merger name no width at all.
        let text = ignis_artifact::text_scope_27b();
        let refusal = EmbeddingWidth::from_inventory(&text, 5120).expect_err("no vision objects");
        assert_eq!(refusal, VisionWidthMismatch { object: "vision/merger/fc2", width: None, model_hidden: 5120 });
        assert!(refusal.to_string().contains("vision/merger/fc2"), "{refusal}");
    }

    /// ADR 0075 (GitHub #414): the residency rides the load option beside the
    /// envelope, the pool and the item bound, and moves none of them.
    #[test]
    fn a_residency_rides_the_option_and_moves_nothing_else() {
        assert_eq!(Vision::default().residency(), VisionResidency::Host);
        assert_eq!(Vision::new(4096).unwrap().residency(), VisionResidency::Host);
        let host = Vision::new(4096).unwrap().with_pool_bytes(640 << 20).with_item_max_tokens(1024)
            .with_residency(VisionResidency::Host);
        assert_eq!(host.residency(), VisionResidency::Host);
        assert_eq!((host.max_tokens(), host.requested_pool_bytes(), host.item_max_tokens()), (4096, 640 << 20, 1024));
        assert_eq!(host.with_residency(VisionResidency::Device).residency(), VisionResidency::Device);
    }
}
