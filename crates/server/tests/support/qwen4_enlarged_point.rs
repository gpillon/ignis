//! GitHub #1023's study of Qwen4-35B-A3B's attention heads asked a `point`
//! on a small image enlarged to its file's head size: the rule, the mapping,
//! the median and the enlargement. The hand-run harness
//! (`tests/qwen4_enlarged_point_gpu.rs`) reads them, and the server's CPU
//! suite holds them on CI (`tests/server_cpu/qwen4_enlarged_point.rs`). The
//! finding (`docs/findings/2026-12-23-qwen4-35b-a3bs-pointing-heads-on-an-enlarged-image.md`)
//! wrote the rule before the first run.

// Each binary that includes this file uses a subset of it.
#![allow(dead_code)]

use std::time::{Duration, Instant};

use ignis_artifact::vision::{decode_image, resize_bicubic, Size};

// ── the rule, written before the first run ──────────────────────────────

/// What a set's scenes ask for: a button (`scenes.py --varied`) or a
/// rectangle (`rectangles.py`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Buttons,
    Rectangles,
}

/// The floor a set of `scenes` is held to: GitHub #1018's floor for the head
/// set's point at the size the heads read, the file's head size, between
/// 1,024 and 4,096 px — the higher of the 27B's two rates, buttons 230 of
/// 240 and rectangles 216 of 240 — rounded up.
pub fn floor(kind: Kind, scenes: usize) -> usize {
    let (inside, of) = match kind {
        Kind::Rectangles => (216, 240),
        Kind::Buttons => (230, 240),
    };
    (inside * scenes).div_ceil(of)
}

/// How far under its floor each set must fall for a size to be a clear miss,
/// which ends the file's ladder: 5% of a set of 240.
pub const CLEAR_MISS_SCENES: usize = 12;

/// One set's count: the enlarged heads' and the chain's points inside.
#[derive(Debug, Clone, Copy)]
pub struct Tally {
    pub scenes: usize,
    pub kind: Kind,
    pub heads: usize,
    pub chain: usize,
}

impl Tally {
    pub fn floor(&self) -> usize {
        floor(self.kind, self.scenes)
    }
}

/// A native size's verdict, by the rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Verdict {
    /// Both sets at their floors.
    pub floors: bool,
    /// At least the chain's count on each set, and more over the two.
    pub beats: bool,
    /// Both sets [`CLEAR_MISS_SCENES`] or more under their floors.
    pub clear_miss: bool,
}

impl Verdict {
    pub fn pass(&self) -> bool {
        self.floors && self.beats
    }

    pub fn word(&self) -> &'static str {
        match (self.floors, self.beats) {
            (true, true) => "PASS",
            (false, true) => "MISS (floors)",
            (true, false) => "MISS (the chain)",
            (false, false) => "MISS (floors and the chain)",
        }
    }
}

pub fn verdict(buttons: &Tally, rectangles: &Tally) -> Verdict {
    let sets = [buttons, rectangles];
    let floors = sets.iter().all(|t| t.heads >= t.floor());
    let beats = sets.iter().all(|t| t.heads >= t.chain) && buttons.heads + rectangles.heads > buttons.chain + rectangles.chain;
    let clear_miss = sets.iter().all(|t| t.heads + CLEAR_MISS_SCENES <= t.floor());
    Verdict { floors, beats, clear_miss }
}

/// A point in the enlarged image's pixels, in the native image's: the scale
/// both sides share.
pub fn native_point((x, y): (f64, f64), enlarged: u32, native: u32) -> (f64, f64) {
    let scale = f64::from(native) / f64::from(enlarged);
    (x * scale, y * scale)
}

/// Whether `point` falls inside `target` (`[left, top, right, bottom]`),
/// edges included (#1018's and #1011's `inside`).
pub fn inside(point: Option<(f64, f64)>, [left, top, right, bottom]: [f64; 4]) -> bool {
    matches!(point, Some((x, y)) if x >= left && x <= right && y >= top && y <= bottom)
}

/// The median, in milliseconds; the mean of the middle two of an even count.
pub fn median_ms(times: &[Duration]) -> f64 {
    let mut ms: Vec<f64> = times.iter().map(|t| t.as_secs_f64() * 1e3).collect();
    ms.sort_by(f64::total_cmp);
    match ms.len() {
        0 => f64::NAN,
        n if n % 2 == 1 => ms[n / 2],
        n => (ms[n / 2 - 1] + ms[n / 2]) / 2.0,
    }
}

// ── the enlargement: the server's image processor's resize ──────────────

/// `png` decoded and enlarged to `side` x `side` with the resize the
/// server's image processor applies to an image off its grid
/// (`ignis_artifact::vision::resize_bicubic`, the reference processor's
/// antialiased bicubic). Returns the enlarged PNG ([`rgb_png`], lossless)
/// and the time of the decode and the resize, not of the PNG encode, which
/// a served enlargement would not do.
pub fn enlarge(png: &[u8], side: u32) -> (Vec<u8>, Duration) {
    let started = Instant::now();
    let image = decode_image(png, u64::MAX).unwrap_or_else(|e| panic!("a scene decodes: {e:?}"));
    let enlarged = resize_bicubic(image, Size { height: side, width: side });
    let resized = started.elapsed();
    (rgb_png(enlarged.width, enlarged.height, &enlarged.rgb), resized)
}

/// An 8-bit RGB PNG of `rgb`, `width` x `height`, under the encoder's fast
/// compression: lossless, as every PNG is.
pub fn rgb_png(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, width, height);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        let mut writer = encoder.write_header().expect("a PNG header");
        writer.write_image_data(rgb).expect("the PNG's pixels");
    }
    out
}
