//! GitHub #814: reference drafts of Qwen4-35B-A3B's DFlash2 drafter from ignis's
//! FP64 oracle of the published architecture -- **not the drafter's
//! publisher's code**, whose run waits on the owner's yes -- in the file
//! format [`ignis_core::dflash2_reference`] defines.
//!
//! ```text
//! qwen4_dflash2_reference <taps-dir> <out.json> [--per-text N] [--threads T]
//! ```
//!
//! `<taps-dir>` is #813's dump (`qwen4_dflash2_taps`: each text's attention
//! inputs of the drafter's layers, BF16 `[tokens][5][2048]`, its tokens and
//! the engine's greedy picks). For each text, `N` anchor positions (default
//! 4) where the text continues as the engine's greedy pick (so a served
//! prefill to there draws the anchor), from its end back: the drafter's
//! window holds the text's taps at the last 2,048 positions before the
//! anchor, and its block is the anchor and seven mask tokens.
//!
//! The oracle is #812's (`kernel/tests/test_dflash2_forward.cu`) on the real
//! weights: the converted drafter's NVFP4 matrices and BF16 gains from its
//! container, the target's embedding and lm_head from the main container,
//! every product summed in FP64 and rounded to BF16 where the drafter's
//! operations store BF16; its rotation at the FP64 angle, its attention a
//! causal block over the window as the file's `is_causal` states, the top-16
//! of the head's BF16 logits with ties toward the smaller id, and the
//! selector's walk. Bounded host work: `T` threads (default 4).
//!
//! Machine-local: `F:/ai/models/Qwen4-35B-A3B-ignis/` or `IGNIS_QWEN4_DIR`,
//! the drafter's container beside the main one. No GPU.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use ignis_artifact::flash_next::{dflash2, FlashNextGeometry};
use ignis_artifact::{block_scale_geometry, NumericFormat, Object, Reader, StorageLayout};
use ignis_core::dflash2_reference::{Provenance, Record, Reference, CANDIDATES};
use ignis_core::flash_next::artifact_in;
use serde_json::json;

const QWEN4_DIR: &str = "F:/ai/models/Qwen4-35B-A3B-ignis";
const SCALE: f64 = 0.08838834764831845; // 1 / sqrt(head_dim)

fn bf16_to_f64(bits: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(bits) << 16))
}

/// Round to BF16 (nearest even), as a store of the drafter's operations does.
fn r(x: f64) -> f64 {
    let f = x as f32;
    let bits = f.to_bits();
    let rounded = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff_0000;
    f64::from(f32::from_bits(rounded))
}

fn e2m1(code: u8) -> f64 {
    const VALUES: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = VALUES[(code & 7) as usize];
    if code & 8 != 0 { -v } else { v }
}

fn e4m3(code: u8) -> f64 {
    f64::from(ignis_artifact::fp8::e4m3_to_f32(code))
}

/// A stored matrix `[rows, cols]` read in place: NVFP4 (blockscale), FP8 row-scale or BF16.
struct Matrix<'a> {
    rows: usize,
    cols: usize,
    payload: &'a [u8],
    kind: Kind,
}

enum Kind {
    Nvfp4 { scales: usize, divisor: f64 },
    Fp8Rows { scales: usize },
    Bf16,
}

impl<'a> Matrix<'a> {
    fn of(reader: &'a Reader, name: &str) -> Result<Self, String> {
        let Some(Object::Tensor(entry)) = reader.find(name) else {
            return Err(format!("{name}: no tensor of the container"));
        };
        let (format, layout, shape) = (entry.format, entry.layout, entry.shape.clone());
        let payload = reader.payload(name).map_err(|e| format!("{name}: {e}"))?.data;
        let (rows, cols) = (shape[0] as usize, shape.get(1).copied().unwrap_or(1) as usize);
        let kind = match (format, layout) {
            (NumericFormat::Nvfp4, StorageLayout::BlockScaleK16M128x4V1) => {
                let g = block_scale_geometry(NumericFormat::Nvfp4, &shape).map_err(|e| e.to_string())?;
                let at = g.weight_divisor_offset as usize;
                let divisor = f64::from(f32::from_le_bytes(payload[at..at + 4].try_into().unwrap()));
                Kind::Nvfp4 { scales: g.scale_plane_offset as usize, divisor }
            }
            (NumericFormat::Bf16, _) => Kind::Bf16,
            (NumericFormat::Fp8E4M3FnRowBf16S, _) => Kind::Fp8Rows { scales: (rows * cols).div_ceil(256) * 256 },
            other => return Err(format!("{name}: the oracle reads no {other:?}")),
        };
        Ok(Self { rows, cols, payload, kind })
    }

    /// Row `row`, decoded.
    fn row(&self, row: usize, out: &mut [f64]) {
        match self.kind {
            Kind::Nvfp4 { scales, divisor } => {
                let codes = &self.payload[row * self.cols / 2..(row + 1) * self.cols / 2];
                let (tiles, inner, tile) = (self.cols / 64, row % 128, row / 128);
                for group in 0..self.cols / 16 {
                    let at = (tile * tiles + group / 4) * 512 + (inner % 32) * 16 + (inner / 32) * 4 + group % 4;
                    let scale = e4m3(self.payload[scales + at]) / divisor;
                    for within in 0..16 {
                        let col = group * 16 + within;
                        let byte = codes[col / 2];
                        out[col] = e2m1(if col & 1 == 0 { byte & 15 } else { byte >> 4 }) * scale;
                    }
                }
            }
            Kind::Fp8Rows { scales } => {
                let scale = bf16_to_f64(u16::from_le_bytes([self.payload[scales + 2 * row], self.payload[scales + 2 * row + 1]]));
                for (col, v) in out.iter_mut().enumerate() {
                    *v = e4m3(self.payload[row * self.cols + col]) * scale;
                }
            }
            Kind::Bf16 => {
                for (col, v) in out.iter_mut().enumerate() {
                    let at = 2 * (row * self.cols + col);
                    *v = bf16_to_f64(u16::from_le_bytes([self.payload[at], self.payload[at + 1]]));
                }
            }
        }
    }

    /// Rows `first..first + count` times each of `inputs` (each `cols` wide), every row decoded once,
    /// over `threads` threads: `[input][row]`, rounded to BF16 when `round`.
    fn product(&self, first: usize, count: usize, inputs: &[Vec<f64>], threads: usize, round: bool) -> Vec<Vec<f64>> {
        let mut out = vec![vec![0.0; count]; inputs.len()];
        let per = count.div_ceil(threads.max(1));
        let parts: Vec<Vec<(usize, Vec<f64>)>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..threads.max(1))
                .map(|t| {
                    scope.spawn(move || {
                        let mut w = vec![0.0; self.cols];
                        let mut part = Vec::new();
                        for row in (t * per)..((t + 1) * per).min(count) {
                            self.row(first + row, &mut w);
                            let sums = inputs.iter().map(|x| w.iter().zip(x).map(|(a, b)| a * b).sum::<f64>()).collect();
                            part.push((row, sums));
                        }
                        part
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().expect("a product thread")).collect()
        });
        for (row, sums) in parts.into_iter().flatten() {
            for (i, s) in sums.into_iter().enumerate() {
                out[i][row] = if round { r(s) } else { s };
            }
        }
        out
    }
}

fn vector(reader: &Reader, name: &str) -> Result<Vec<f64>, String> {
    let m = Matrix::of(reader, name)?;
    // Every element, whatever the rank (a conv base is [2, 2, hidden]).
    let mut out = vec![0.0; m.payload.len() / 2];
    match m.kind {
        Kind::Bf16 => {
            for (i, v) in out.iter_mut().enumerate() {
                *v = bf16_to_f64(u16::from_le_bytes([m.payload[2 * i], m.payload[2 * i + 1]]));
            }
            Ok(out)
        }
        _ => Err(format!("{name} is not a BF16 vector")),
    }
}

/// Each `d`-wide row of `x` normalized and scaled by `gain`, rounded.
fn rmsnorm(x: &[f64], d: usize, gain: &[f64], eps: f64) -> Vec<f64> {
    let mut out = vec![0.0; x.len()];
    for row in 0..x.len() / d {
        let s: f64 = x[row * d..(row + 1) * d].iter().map(|v| v * v).sum();
        let inv = 1.0 / (s / d as f64 + eps).sqrt();
        for i in 0..d {
            out[row * d + i] = r(x[row * d + i] * inv * gain[i]);
        }
    }
    out
}

/// Every `heads` x 128 vector of `x` rotated at `position`, rounded.
fn rotate(x: &mut [f64], heads: usize, head_dim: usize, position: usize, theta: f64) {
    for h in 0..heads {
        let v = &mut x[h * head_dim..(h + 1) * head_dim];
        for i in 0..head_dim / 2 {
            let angle = position as f64 * theta.powf(-2.0 * i as f64 / head_dim as f64);
            let (a, b) = (v[i], v[i + head_dim / 2]);
            v[i] = r(a * angle.cos() - b * angle.sin());
            v[i + head_dim / 2] = r(b * angle.cos() + a * angle.sin());
        }
    }
}

struct Drafter<'a> {
    reader: &'a Reader,
    g: dflash2::Dflash2Geometry,
    threads: usize,
}

struct Layer<'a> {
    input_norm: Vec<f64>,
    post_norm: Vec<f64>,
    q_norm: Vec<f64>,
    k_norm: Vec<f64>,
    attention_base: Vec<f64>,
    mlp_base: Vec<f64>,
    qkv: Matrix<'a>,
    output: Matrix<'a>,
    attention_conv: Matrix<'a>,
    mlp_conv: Matrix<'a>,
    gate_up: Matrix<'a>,
    down: Matrix<'a>,
}

impl<'a> Drafter<'a> {
    fn layer(&self, l: usize) -> Result<Layer<'a>, String> {
        let p = |name: &str| format!("dflash2/layers/{l}/{name}");
        Ok(Layer {
            input_norm: vector(self.reader, &p("input_norm"))?,
            post_norm: vector(self.reader, &p("post_attention_norm"))?,
            q_norm: vector(self.reader, &p("attention/query_norm"))?,
            k_norm: vector(self.reader, &p("attention/key_norm"))?,
            attention_base: vector(self.reader, &p("attention/conv_base"))?,
            mlp_base: vector(self.reader, &p("mlp/conv_base"))?,
            qkv: Matrix::of(self.reader, &p("attention/query_key_value"))?,
            output: Matrix::of(self.reader, &p("attention/output"))?,
            attention_conv: Matrix::of(self.reader, &p("attention/conv_proj"))?,
            mlp_conv: Matrix::of(self.reader, &p("mlp/conv_proj"))?,
            gate_up: Matrix::of(self.reader, &p("mlp/gate_up"))?,
            down: Matrix::of(self.reader, &p("mlp/down"))?,
        })
    }
}

/// The two-tap dynamic convolution of a block of `columns`, rounded.
fn conv(x: &[f64], dynamic: &[f64], base: &[f64], side: usize, hidden: usize, group: usize) -> Vec<f64> {
    let groups = hidden / group;
    let rows = 4 * groups;
    let columns = x.len() / hidden;
    let mut out = vec![0.0; x.len()];
    for t in 0..columns {
        for c in 0..hidden {
            let mut sum = 0.0;
            for k in 0..2 {
                let w = dynamic[t * rows + c / group + groups * k + 2 * groups * side] + base[(side * 2 + k) * hidden + c];
                if t >= k {
                    sum += w * x[(t - k) * hidden + c];
                }
            }
            out[t * hidden + c] = r(sum);
        }
    }
    out
}

fn flat(rows: Vec<Vec<f64>>) -> Vec<f64> {
    rows.into_iter().flatten().collect()
}

fn columns(x: &[f64], width: usize) -> Vec<Vec<f64>> {
    x.chunks_exact(width).map(<[f64]>::to_vec).collect()
}

/// One text's window keys and values: `[position][layer][kv width]` for `positions`.
struct Window {
    first: usize,
    keys: Vec<Vec<Vec<f64>>>,
    values: Vec<Vec<Vec<f64>>>,
}

fn read_taps(path: &Path, first: usize, count: usize, width: usize) -> Result<Vec<Vec<f64>>, String> {
    let mut file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    file.seek(SeekFrom::Start((first * width * 2) as u64)).map_err(|e| e.to_string())?;
    let mut bytes = vec![0u8; count * width * 2];
    file.read_exact(&mut bytes).map_err(|e| format!("read {}: {e}", path.display()))?;
    Ok(bytes.chunks_exact(width * 2).map(|row| row.chunks_exact(2).map(|b| bf16_to_f64(u16::from_le_bytes([b[0], b[1]]))).collect()).collect())
}

fn window(d: &Drafter, layers: &[Layer], taps: &[Vec<f64>], first: usize) -> Result<Window, String> {
    let g = &d.g;
    let (hidden, hd) = (g.hidden as usize, g.head_dim as usize);
    let (qw, kvw) = (g.attention_heads as usize * hd, g.kv_heads as usize * hd);
    let fc = Matrix::of(d.reader, "dflash2/feature_projection")?;
    let context_norm = vector(d.reader, "dflash2/context_norm")?;
    let projected = fc.product(0, hidden, taps, d.threads, true);
    let context: Vec<Vec<f64>> = projected.iter().map(|p| rmsnorm(p, hidden, &context_norm, f64::from(g.rms_norm_eps))).collect();
    let mut keys = vec![Vec::new(); taps.len()];
    let mut values = vec![Vec::new(); taps.len()];
    for layer in layers {
        let kv = layer.qkv.product(qw, 2 * kvw, &context, d.threads, true);
        for (i, row) in kv.into_iter().enumerate() {
            let mut key = rmsnorm(&row[..kvw], hd, &layer.k_norm, f64::from(g.rms_norm_eps));
            rotate(&mut key, g.kv_heads as usize, hd, first + i, g.rope_theta);
            keys[i].push(key);
            values[i].push(row[kvw..].to_vec());
        }
    }
    Ok(Window { first, keys, values })
}

/// The draft columns' normalized hidden `[7][hidden]` for `anchor` at `position` over `win`.
fn forward(d: &Drafter, layers: &[Layer], win: &Window, embed: &Matrix, anchor: u32, position: usize) -> Vec<f64> {
    let g = &d.g;
    let eps = f64::from(g.rms_norm_eps);
    let (hidden, hd, qh, kvh) = (g.hidden as usize, g.head_dim as usize, g.attention_heads as usize, g.kv_heads as usize);
    let (qw, kvw) = (qh * hd, kvh * hd);
    let block = g.block_size as usize;
    let window = g.sliding_window as usize;
    let mut residual = Vec::with_capacity(block * hidden);
    let mut row = vec![0.0; hidden];
    for t in 0..block {
        embed.row(if t == 0 { anchor } else { g.mask_token_id } as usize, &mut row);
        residual.extend(row.iter().map(|&v| r(v)));
    }
    for (l, w) in layers.iter().enumerate() {
        let normed = rmsnorm(&residual, hidden, &w.input_norm, eps);
        let dynamic = flat(w.attention_conv.product(0, w.attention_conv.rows, &columns(&normed, hidden), d.threads, true));
        let conv_hidden = conv(&normed, &dynamic, &w.attention_base, 0, hidden, g.conv_group as usize);
        let qkv = w.qkv.product(0, w.qkv.rows, &columns(&conv_hidden, hidden), d.threads, true);
        let (mut q, mut k, mut v) = (Vec::new(), Vec::new(), Vec::new());
        for (t, row) in qkv.iter().enumerate() {
            let mut qt = rmsnorm(&row[..qw], hd, &w.q_norm, eps);
            let mut kt = rmsnorm(&row[qw..qw + kvw], hd, &w.k_norm, eps);
            rotate(&mut qt, qh, hd, position + t, g.rope_theta);
            rotate(&mut kt, kvh, hd, position + t, g.rope_theta);
            q.push(qt);
            k.push(kt);
            v.push(row[qw + kvw..].to_vec());
        }
        let mut attention = vec![0.0; block * qw];
        for t in 0..block {
            for head in 0..qh {
                let kv = head / (qh / kvh);
                let query = &q[t][head * hd..(head + 1) * hd];
                let mut keys: Vec<&[f64]> = Vec::new();
                let mut vals: Vec<&[f64]> = Vec::new();
                for p in (position + t + 1).saturating_sub(window).max(win.first)..position {
                    let i = p - win.first;
                    keys.push(&win.keys[i][l][kv * hd..(kv + 1) * hd]);
                    vals.push(&win.values[i][l][kv * hd..(kv + 1) * hd]);
                }
                for s in 0..block {
                    if g.causal && s > t {
                        continue;
                    }
                    keys.push(&k[s][kv * hd..(kv + 1) * hd]);
                    vals.push(&v[s][kv * hd..(kv + 1) * hd]);
                }
                let scores: Vec<f64> = keys.iter().map(|key| key.iter().zip(query).map(|(a, b)| a * b).sum::<f64>() * SCALE).collect();
                let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
                let total: f64 = weights.iter().sum();
                let out = &mut attention[(t * qh + head) * hd..(t * qh + head + 1) * hd];
                for (weight, val) in weights.iter().zip(&vals) {
                    for e in 0..hd {
                        out[e] += weight / total * val[e];
                    }
                }
                for e in out.iter_mut() {
                    *e = r(*e);
                }
            }
        }
        let projected = flat(w.output.product(0, hidden, &columns(&attention, qw), d.threads, true));
        let attended = conv(&projected, &dynamic, &w.attention_base, 1, hidden, g.conv_group as usize);
        for (x, a) in residual.iter_mut().zip(&attended) {
            *x = r(*x + a);
        }
        let normed = rmsnorm(&residual, hidden, &w.post_norm, eps);
        let mlp_dynamic = flat(w.mlp_conv.product(0, w.mlp_conv.rows, &columns(&normed, hidden), d.threads, true));
        let conv_hidden = conv(&normed, &mlp_dynamic, &w.mlp_base, 0, hidden, g.conv_group as usize);
        let inter = g.intermediate as usize;
        let gate_up = w.gate_up.product(0, 2 * inter, &columns(&conv_hidden, hidden), d.threads, true);
        let product: Vec<Vec<f64>> =
            gate_up.iter().map(|gu| (0..inter).map(|i| r(gu[i] / (1.0 + (-gu[i]).exp()) * gu[inter + i])).collect()).collect();
        let mlp = conv(&flat(w.down.product(0, hidden, &product, d.threads, true)), &mlp_dynamic, &w.mlp_base, 1, hidden, g.conv_group as usize);
        for (x, m) in residual.iter_mut().zip(&mlp) {
            *x = r(*x + m);
        }
    }
    let final_norm = vector(d.reader, "dflash2/final_norm").expect("the final norm");
    rmsnorm(&residual[hidden..], hidden, &final_norm, eps)
}

/// What the selector chose for one proposal, per draft column: its draft, its candidates with
/// their scores after its predecessor and their head logits, and the head's next 16 tokens with
/// their logits and scores.
struct Selection {
    drafts: Vec<u32>,
    candidates: Vec<Vec<u32>>,
    scores: Vec<Vec<f32>>,
    logits: Vec<Vec<f32>>,
    runners_up: Vec<Vec<(u32, f32, f32)>>,
}

/// The selector over the head's top-16 of each draft column, and its walk.
fn select(d: &Drafter, head: &Matrix, hidden: &[f64], anchor: u32) -> Result<Selection, String> {
    let g = &d.g;
    let h = g.hidden as usize;
    let cols = columns(hidden, h);
    let logits = head.product(0, head.rows, &cols, d.threads, true);
    let selector = Matrix::of(d.reader, "dflash2/selector/hidden")?;
    let projected = selector.product(0, selector.rows, &cols, d.threads, true);
    let successor = Matrix::of(d.reader, "dflash2/selector/successor")?;
    let predecessor = Matrix::of(d.reader, "dflash2/selector/predecessor")?;
    let rank = g.selector_rank as usize;
    let code = |m: &Matrix, token: u32| {
        let mut row = vec![0.0; rank];
        m.row(token as usize, &mut row);
        row
    };
    let mut out = Selection { drafts: Vec::new(), candidates: Vec::new(), scores: Vec::new(), logits: Vec::new(), runners_up: Vec::new() };
    let mut previous: Vec<u32> = vec![anchor; CANDIDATES];
    let mut pred = 0usize;
    for (s, column) in logits.iter().enumerate() {
        let mut order: Vec<u32> = (0..column.len() as u32).collect();
        order.sort_by(|&a, &b| column[b as usize].total_cmp(&column[a as usize]).then(a.cmp(&b)));
        let top: Vec<u32> = order[..CANDIDATES].to_vec();
        let pred_code = code(&predecessor, previous[pred]);
        let score = |token: u32| {
            let succ = code(&successor, token);
            column[token as usize] + (0..rank).map(|e| succ[e] * pred_code[e] * projected[s][e]).sum::<f64>()
        };
        let scores: Vec<f64> = top.iter().map(|&token| score(token)).collect();
        let best = (0..CANDIDATES).fold(0, |best, i| if scores[i] > scores[best] { i } else { best });
        out.drafts.push(top[best]);
        out.scores.push(scores.iter().map(|&x| x as f32).collect());
        out.logits.push(top.iter().map(|&t| column[t as usize] as f32).collect());
        out.runners_up.push(
            order[CANDIDATES..2 * CANDIDATES].iter().map(|&t| (t, column[t as usize] as f32, score(t) as f32)).collect(),
        );
        out.candidates.push(top.clone());
        previous = top;
        pred = best;
    }
    Ok(out)
}

fn read_u32s(path: &Path) -> Result<Vec<u32>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    Ok(bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn run(taps_dir: &Path, out: &Path, per_text: usize, threads: usize) -> Result<(), String> {
    let dir = std::env::var_os("IGNIS_QWEN4_DIR").map_or_else(|| PathBuf::from(QWEN4_DIR), PathBuf::from);
    let main_path = artifact_in(&dir);
    let main = Reader::open(&main_path).map_err(|e| e.to_string())?;
    let target = FlashNextGeometry::of(&main).map_err(|e| e.to_string())?;
    let opened = dflash2::open(&main_path, &main, &target).map_err(|e| e.to_string())?;
    let d = Drafter { reader: &opened.reader, g: opened.geometry.clone(), threads };
    let layers: Vec<Layer> = (0..d.g.layers).map(|l| d.layer(l)).collect::<Result<_, _>>()?;
    let embed = Matrix::of(&main, "embed_tokens.weight")?;
    let head = Matrix::of(&main, "lm_head.weight")?;
    let manifest: serde_json::Value = serde_json::from_slice(
        &std::fs::read(taps_dir.join("manifest.json")).map_err(|e| format!("read the dump's manifest: {e}"))?,
    )
    .map_err(|e| e.to_string())?;
    let width = d.g.target_layer_ids.len() * d.g.hidden as usize;
    let window_tokens = d.g.sliding_window as usize;
    let block = d.g.block_size as usize;
    let mut records = Vec::new();
    for text in manifest["texts"].as_array().ok_or("the dump lists no texts")? {
        let name = text["name"].as_str().ok_or("a text without a name")?;
        let tokens = read_u32s(&taps_dir.join(format!("{name}.tokens.u32")))?;
        let argmax = read_u32s(&taps_dir.join(format!("{name}.argmax.u32")))?;
        // Anchors the engine's own greedy pick draws, from the end back, a block apart at least.
        let mut positions = Vec::new();
        let mut p = tokens.len().saturating_sub(block);
        while positions.len() < per_text && p > 1 {
            if tokens[p] == argmax[p - 1] {
                positions.push(p);
                p = p.saturating_sub(61);
            } else {
                p -= 1;
            }
        }
        positions.reverse();
        let Some(&lowest) = positions.first() else { continue };
        let first = lowest.saturating_sub(window_tokens);
        let last = *positions.last().unwrap();
        let started = std::time::Instant::now();
        let taps = read_taps(&taps_dir.join(format!("{name}.taps.bf16")), first, last - first, width)?;
        let win = window(&d, &layers, &taps, first)?;
        for &position in &positions {
            let anchor = tokens[position];
            let hidden = forward(&d, &layers, &win, &embed, anchor, position);
            let s = select(&d, &head, &hidden, anchor)?;
            eprintln!("{name} at {position}: anchor {anchor}, drafts {:?}, text {:?}", s.drafts, &tokens[position + 1..(position + 1 + s.drafts.len()).min(tokens.len())]);
            records.push(Record {
                text: name.to_owned(),
                position: position as u64,
                anchor,
                drafts: s.drafts,
                candidates: s.candidates,
                scores: s.scores,
                logits: s.logits,
                runners_up: s.runners_up,
            });
        }
        eprintln!("{name}: {} positions in {:.0} s", positions.len(), started.elapsed().as_secs_f64());
    }
    let reference = Reference {
        provenance: Provenance {
            producer: "ignis's FP64 oracle of the published architecture (crates/core/examples/qwen4_dflash2_reference.rs, \
                       kernel/tests/test_dflash2_forward.cu's on the real weights): NOT the drafter's publisher's code"
                .to_owned(),
            publisher: false,
            drafter: json!({"model_id": opened.reader.identity().model_id, "weights_id": opened.reader.identity().weights_id}),
            target: json!({"model_id": main.identity().model_id, "weights_id": main.identity().weights_id}),
            taps: format!("{} ({} texts)", taps_dir.display(), manifest["texts"].as_array().map_or(0, Vec::len)),
        },
        window: (block - 1) as u32,
        records,
    };
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    std::fs::write(out, reference.to_json()).map_err(|e| format!("write {}: {e}", out.display()))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str, default: usize| {
        args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
    };
    let mut positional = Vec::new();
    let mut at = 0;
    while at < args.len() {
        if args[at].starts_with("--") {
            at += 2;
        } else {
            positional.push(&args[at]);
            at += 1;
        }
    }
    let [taps, out] = positional.as_slice() else {
        eprintln!("usage: qwen4_dflash2_reference <taps-dir> <out.json> [--per-text N] [--threads T]");
        std::process::exit(2);
    };
    if let Err(e) = run(Path::new(taps.as_str()), Path::new(out.as_str()), flag("--per-text", 4), flag("--threads", 4)) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
