//! The routing recorder's files read and cut into the converter's trace
//! layout (GitHub #855): what `IGNIS_ROUTING_TRACE=<dir>` writes
//! (`kernel/src/flash_next/routing_trace.h`, one `.rtr` file a load) becomes
//! a tree [`crate::routing_traces`] loads and the residency's replay replays,
//! with the `work/converter.json` beside it ([`converter_json`]).
//!
//! A file, little-endian: a 32-byte header (`IGRT`, the version, the layers,
//! the experts, the router's top-k, the lookahead's stored width, two zero
//! words), then one row a lane of each plain decode round: the round, the
//! recorder's sequence, the position the round fed, the selection `[layers]
//! [top_k]` and the lookahead's ranking `[layers][width]` (i16, `-1` past a
//! ranking and for the whole last layer). The recorder flushes each round,
//! so a process stopped hard leaves at most a partial row at the end, which
//! [`parse`] drops and counts. `kernel/tests/fixtures/routing_trace/v1.rtr`,
//! written from that text alone, holds the writer and this reader to it.
//!
//! [`cut`] makes each sequence a chunk (a lane's rounds from a prompt to the
//! next, its positions consecutive) and each recording a domain
//! (`traces/<domain>/`), the chunks numbered in the order their sequences
//! started across the recordings, so a replay's chunk order is the serving
//! order.

#![allow(dead_code)] // each test that includes it uses its own part of it

use std::path::Path;

use ignis_core::residency::{ExpertCatalog, KClass, Projection, ProjectionId};

pub const MAGIC: &[u8; 4] = b"IGRT";
pub const VERSION: u32 = 1;
pub const HEADER_BYTES: usize = 32;

/// One lane of one recorded round.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Row {
    pub round: u32,
    pub sequence: u32,
    pub position: u32,
    /// `[layers][top_k]`, as the router wrote it.
    pub ids: Vec<i16>,
    /// `[layers][width]`, the highest logit first as the prefetch ranks it
    /// (its BF16 value, a NaN as -inf, a tie to the lower id), `-1` past the
    /// ranking.
    pub ranking: Vec<i16>,
}

/// A recorder's file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Recording {
    pub layers: usize,
    pub experts: usize,
    pub top_k: usize,
    pub width: usize,
    pub rows: Vec<Row>,
    /// The bytes of a partial last row, dropped.
    pub dropped_bytes: usize,
}

fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"))
}

fn halves(bytes: &[u8]) -> Vec<i16> {
    bytes.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect()
}

/// A recorder's file from its bytes, every row held to the format: the
/// selection `top_k` distinct experts of the layer, the ranking distinct
/// experts then `-1`s, the last layer's all `-1`. Refused, naming the row
/// and what it breaks, otherwise.
pub fn parse(bytes: &[u8]) -> Result<Recording, String> {
    if bytes.len() < HEADER_BYTES || &bytes[..4] != MAGIC {
        return Err("not a routing recorder's file: no IGRT header".to_owned());
    }
    let version = word(bytes, 4);
    if version != VERSION {
        return Err(format!("the file's version is {version}, this reader reads {VERSION}"));
    }
    let [layers, experts, top_k, width] = [8, 12, 16, 20].map(|at| word(bytes, at) as usize);
    if layers == 0 || experts == 0 || top_k == 0 || top_k > experts || experts > i16::MAX as usize {
        return Err(format!("a header of {layers} layers, {experts} experts, top {top_k}: not a recording"));
    }
    let row_bytes = 12 + 2 * layers * (top_k + width);
    let body = &bytes[HEADER_BYTES..];
    let whole = body.len() / row_bytes;
    let mut rows = Vec::with_capacity(whole);
    for (r, raw) in body.chunks_exact(row_bytes).enumerate() {
        let ids = halves(&raw[12..12 + 2 * layers * top_k]);
        let ranking = halves(&raw[12 + 2 * layers * top_k..]);
        let row = Row { round: word(raw, 0), sequence: word(raw, 4), position: word(raw, 8), ids, ranking };
        check_row(&row, r, layers, experts, top_k, width)?;
        rows.push(row);
    }
    Ok(Recording { layers, experts, top_k, width, rows, dropped_bytes: body.len() - whole * row_bytes })
}

fn check_row(row: &Row, r: usize, layers: usize, experts: usize, top_k: usize, width: usize) -> Result<(), String> {
    let at = |layer: usize| format!("row {r} (round {}, sequence {}) layer {layer}", row.round, row.sequence);
    for layer in 0..layers {
        let ids = &row.ids[layer * top_k..(layer + 1) * top_k];
        if let Some(id) = ids.iter().find(|&&id| id < 0 || id as usize >= experts) {
            return Err(format!("{}: expert {id} of {experts}", at(layer)));
        }
        if distinct(ids) != top_k {
            return Err(format!("{}: the selection {ids:?} repeats an expert", at(layer)));
        }
        let ranked = &row.ranking[layer * width..(layer + 1) * width];
        let held = ranked.iter().take_while(|&&id| id >= 0).count();
        if ranked[held..].iter().any(|&id| id != -1) {
            return Err(format!("{}: the ranking {ranked:?} holds an expert after its end", at(layer)));
        }
        if layer + 1 == layers && held != 0 {
            return Err(format!("{}: the last layer has no next layer to rank, and ranks {ranked:?}", at(layer)));
        }
        if layer + 1 < layers && held != width.min(experts) {
            return Err(format!("{}: the ranking {ranked:?} ends before {} experts", at(layer), width.min(experts)));
        }
        if ranked[..held].iter().any(|&id| id as usize >= experts) || distinct(&ranked[..held]) != held {
            return Err(format!("{}: the ranking {ranked:?} is not distinct experts of {experts}", at(layer)));
        }
    }
    Ok(())
}

fn distinct(ids: &[i16]) -> usize {
    ids.iter().collect::<std::collections::BTreeSet<_>>().len()
}

/// A recorder's file at `path`.
pub fn read(path: &Path) -> Result<Recording, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

impl Recording {
    /// Each sequence's rows (indices into [`Self::rows`]), the sequences in
    /// the order they started; refused when a sequence's positions skip or
    /// its rounds do not grow, which a recorder never writes.
    pub fn sequences(&self) -> Result<Vec<Vec<usize>>, String> {
        let mut order: Vec<u32> = Vec::new();
        let mut of = std::collections::HashMap::<u32, Vec<usize>>::new();
        for (i, row) in self.rows.iter().enumerate() {
            let rows = of.entry(row.sequence).or_insert_with(|| {
                order.push(row.sequence);
                Vec::new()
            });
            if let Some(&last) = rows.last() {
                let last: &Row = &self.rows[last];
                if row.position != last.position + 1 || row.round <= last.round {
                    return Err(format!(
                        "sequence {}: round {} at position {} follows round {} at position {}",
                        row.sequence, row.round, row.position, last.round, last.position
                    ));
                }
            }
            rows.push(i);
        }
        Ok(order.into_iter().map(|s| of.remove(&s).expect("a started sequence")).collect())
    }

    /// The decode rounds recorded.
    pub fn rounds(&self) -> usize {
        self.rows.iter().map(|r| r.round).collect::<std::collections::BTreeSet<_>>().len()
    }
}

/// What [`cut`] wrote.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cut {
    pub chunks: usize,
    pub tokens: usize,
    /// Sequences shorter than the cut's minimum, left out.
    pub short: usize,
}

/// `recordings` (each a domain's name and its recording) written under
/// `root/traces/<domain>/` in the converter's layout, every one in the set
/// `set`: each sequence of `min_tokens` tokens or more a chunk, numbered
/// across the recordings in the order they started. Refused when the
/// recordings differ in their layers, top-k or width.
pub fn cut(recordings: &[(String, Recording)], root: &Path, set: &str, min_tokens: usize) -> Result<Cut, String> {
    let first = &recordings.first().ok_or("no recording to cut")?.1;
    let shape = (first.layers, first.experts, first.top_k, first.width);
    let mut next_id = 0u64;
    let mut out = Cut { chunks: 0, tokens: 0, short: 0 };
    for (domain, recording) in recordings {
        let this = (recording.layers, recording.experts, recording.top_k, recording.width);
        if this != shape {
            return Err(format!("{domain}: (layers, experts, top-k, width) {this:?}, the first recording's {shape:?}"));
        }
        let mut experts = Vec::new();
        let mut lookahead = Vec::new();
        let (mut chunks, mut valid) = (Vec::new(), Vec::new());
        for rows in recording.sequences().map_err(|e| format!("{domain}: {e}"))? {
            if rows.len() < min_tokens {
                out.short += 1;
                continue;
            }
            for &r in &rows {
                experts.extend_from_slice(&recording.rows[r].ids);
                lookahead.extend_from_slice(&recording.rows[r].ranking);
            }
            chunks.push(next_id);
            valid.push(rows.len());
            next_id += 1;
        }
        let tokens: usize = valid.iter().sum();
        if tokens == 0 {
            continue;
        }
        let dir = root.join("traces").join(domain);
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let manifest = serde_json::json!({
            "tokens": tokens,
            "layers": recording.layers,
            "set": set,
            "chunks": chunks,
            "valid": valid,
        });
        let write = |name: &str, bytes: Vec<u8>| {
            let path = dir.join(name);
            std::fs::write(&path, bytes).map_err(|e| format!("{}: {e}", path.display()))
        };
        write("manifest.json", serde_json::to_vec_pretty(&manifest).expect("json"))?;
        write("experts.i16", experts.iter().flat_map(|v| v.to_le_bytes()).collect())?;
        write("lookahead.i16", lookahead.iter().flat_map(|v| v.to_le_bytes()).collect())?;
        out.chunks += chunks.len();
        out.tokens += tokens;
    }
    Ok(out)
}

/// `work/converter.json` for `catalog` and its calibration selections
/// `counts` (`layers x experts`, layer-major): the keys
/// [`crate::routing_traces`] reads (each expert's K as twice its bits, each
/// trellis class's record bytes, the counts per layer), so a replay of a
/// recording gets back the catalog and the traffic the load split its cache
/// by.
pub fn converter_json(catalog: &ExpertCatalog, counts: &[u64]) -> serde_json::Value {
    let experts = usize::from(catalog.experts());
    let k2 = |layer: u16, expert: u16, projection| {
        let class = catalog.class_of(ProjectionId::new(layer, expert, projection));
        class.k().expect("a trellis catalog").half_bits()
    };
    let layers: Vec<serde_json::Value> = (0..catalog.layers())
        .map(|l| {
            let gu: Vec<u32> = (0..catalog.experts()).map(|e| k2(l, e, Projection::GateUp)).collect();
            let dn: Vec<u32> = (0..catalog.experts()).map(|e| k2(l, e, Projection::Down)).collect();
            serde_json::json!({ "gu": gu, "dn": dn })
        })
        .collect();
    let classes: Vec<serde_json::Value> = KClass::ALL
        .iter()
        .map(|&class| {
            let k = class.k().expect("a trellis class").half_bits();
            let name = format!("{}-{}", if class.projection == Projection::GateUp { "gu" } else { "dn" }, f64::from(k) / 2.0);
            serde_json::json!({ "class": name, "k2": k, "record_bytes": catalog.slot_bytes(class) })
        })
        .collect();
    let traffic: Vec<serde_json::Value> = counts
        .chunks(experts)
        .enumerate()
        .map(|(layer, counts)| serde_json::json!({ "layer": layer, "counts": counts }))
        .collect();
    serde_json::json!({
        "k_map": { "layers": layers },
        "k_classes": classes,
        "expert_traffic": { "layers": traffic },
    })
}
