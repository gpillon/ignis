//! Recorded routing traces in the converter's layout: the loader the
//! residency replays share (`expert_residency_study_replay.rs`,
//! `expert_residency_rebalance.rs`, `residency_replay.rs`). Each test finds
//! its own trace directory.
//!
//! The layout, for any model with experts (Flash-Next's converter writes it,
//! `docs/formats/flash-next-layout.md` §9 and §12; a recording of another
//! family writes the same, GitHub #855):
//! - `work/converter.json`: `k_map.layers[l].gu` and `.dn`, each expert's K
//!   as twice its bits; `k_classes[]`, each `{class: "gu-<K>" | "dn-<K>",
//!   record_bytes}`; `expert_traffic.layers[l].counts`, the calibration
//!   selections per expert (the warm start's and the fixed part's order).
//!   Other keys are not read.
//! - `traces/<domain>/manifest.json`: `{tokens, layers, set, chunks:
//!   [index...], valid: [tokens...]}`, each chunk's valid tokens in order;
//!   `experts.i16`, the router's selection, and `lookahead.i16`, the next
//!   layer's router ranked on this layer's MoE input, both token-major
//!   `(tokens, layers, k)` little-endian, -1 past a ranking (the last
//!   layer's whole ranking).
//!
//! The router's top-k and the lookahead's stored width are each file's
//! length over its tokens and layers: Flash-Next's converter writes
//! [`TOP_K`] and [`LOOKAHEAD`], a Qwen4-35B-A3B recording its top 8 and the
//! lookahead's 16.

#![allow(dead_code)] // each replay that includes it uses its own part of it

use std::path::Path;

use ignis_core::residency::{ExpertCatalog, ExpertTraffic, KBits, KClass, Projection};

/// Flash-Next's router selection and the lookahead ranking its converter
/// stores per token and layer (flash-next-layout.md §12).
pub const TOP_K: usize = 10;
pub const LOOKAHEAD: usize = 20;

#[derive(Clone)]
pub struct Chunk {
    /// The chunk's index within its set (unique there, not across sets).
    pub id: u64,
    pub domain: String,
    pub layers: usize,
    /// The router's selection per token and layer, and the lookahead's
    /// stored width.
    pub top_k: usize,
    pub width: usize,
    /// Token-major: `[token][layer][rank]`.
    pub experts: Vec<i16>,
    pub lookahead: Vec<i16>,
    pub tokens: usize,
}

impl Chunk {
    pub fn selected(&self, token: usize, layer: usize) -> Vec<u16> {
        let at = (token * self.layers + layer) * self.top_k;
        self.experts[at..at + self.top_k].iter().map(|&e| e as u16).collect()
    }

    pub fn lookahead(&self, token: usize, layer: usize, width: usize) -> Vec<u16> {
        let at = (token * self.layers + layer) * self.width;
        self.lookahead[at..at + width.min(self.width)]
            .iter()
            .filter(|&&e| e >= 0)
            .map(|&e| e as u16)
            .collect()
    }
}

pub struct Study {
    pub catalog: ExpertCatalog,
    pub traffic: ExpertTraffic,
    /// The router's top-k and the lookahead's stored width, the same in
    /// every chunk.
    pub top_k: usize,
    pub lookahead: usize,
    /// The chunks of the sets read, every domain, in index order.
    pub chunks: Vec<Chunk>,
}

pub fn read_i16(path: &Path) -> Vec<i16> {
    i16s(&std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())))
}

/// Little-endian i16 words, the layout's and a recording's, from their
/// bytes (an odd last byte dropped).
pub fn i16s(bytes: &[u8]) -> Vec<i16> {
    bytes.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect()
}

/// One set's directory in the converter's trace layout (`traces/<domain>/`,
/// what [`load_sets`] reads), each file's name and bytes: the `manifest`'s
/// bytes as given, and the selection and the lookahead, token-major
/// `[token][layer][rank]`, as little-endian i16 (`-1` a hole).
pub fn trace_files(manifest: Vec<u8>, experts: &[i16], lookahead: &[i16]) -> [(&'static str, Vec<u8>); 3] {
    let bytes = |v: &[i16]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    [("manifest.json", manifest), ("experts.i16", bytes(experts)), ("lookahead.i16", bytes(lookahead))]
}

fn k_of(k2: &serde_json::Value) -> KBits {
    let k2 = k2.as_u64().expect("k2 is an integer");
    KBits::from_half_bits(k2 as u32).unwrap_or_else(|| panic!("k2 {k2} is not a K class"))
}

/// `work/converter.json` and every `traces/<domain>/` of the test set; the
/// `long` set (`long8192`) is not replayed, as the study's simulation
/// replayed the test chunks only.
pub fn load(root: &Path) -> Study {
    load_sets(root, |set| set == "test")
}

/// `work/converter.json` alone: the model's experts and their calibration
/// traffic, what a load's plan reads of them (GitHub #858).
pub fn read_converter(root: &Path) -> (ExpertCatalog, ExpertTraffic) {
    let text = std::fs::read_to_string(root.join("work/converter.json")).expect("converter.json");
    let json: serde_json::Value = serde_json::from_str(&text).expect("json");
    let k_layers = json["k_map"]["layers"].as_array().expect("k_map");
    let mut map = Vec::new();
    for layer in k_layers {
        let gu = layer["gu"].as_array().expect("gu");
        let dn = layer["dn"].as_array().expect("dn");
        assert_eq!(gu.len(), dn.len());
        map.extend(gu.iter().zip(dn).map(|(g, d)| (k_of(g), k_of(d))));
    }
    let layers = k_layers.len();
    let experts = map.len() / layers;
    let mut slot_bytes = [0u64; KClass::COUNT];
    for class in json["k_classes"].as_array().expect("k_classes") {
        let name = class["class"].as_str().expect("class");
        let (proj, k) = name.split_once('-').expect("gu-K or dn-K");
        let projection = if proj == "gu" { Projection::GateUp } else { Projection::Down };
        let k: f64 = k.parse().expect("K");
        let k = KBits::from_half_bits((2.0 * k) as u32).expect("a K class");
        slot_bytes[KClass::new(projection, k).index()] =
            class["record_bytes"].as_u64().expect("record_bytes");
    }
    let catalog = ExpertCatalog::new(layers as u16, experts as u16, map, slot_bytes).expect("catalog");
    let counts = json["expert_traffic"]["layers"]
        .as_array()
        .expect("expert_traffic")
        .iter()
        .flat_map(|l| l["counts"].as_array().expect("counts").iter().map(|c| c.as_u64().expect("count")))
        .collect();
    let traffic = ExpertTraffic::new(&catalog, counts).expect("expert_traffic covers the K map");
    (catalog, traffic)
}

/// `work/converter.json` and every `traces/<domain>/` whose manifest's set
/// `keep` keeps.
pub fn load_sets(root: &Path, keep: impl Fn(&str) -> bool) -> Study {
    let (catalog, traffic) = read_converter(root);
    let layers = usize::from(catalog.layers());

    let mut chunks = Vec::new();
    let mut widths: Option<(usize, usize)> = None;
    for entry in std::fs::read_dir(root.join("traces")).expect("traces") {
        let dir = entry.expect("entry").path();
        let manifest: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("manifest.json")).expect("manifest"),
        )
        .expect("manifest json");
        if !manifest["set"].as_str().is_some_and(&keep) {
            continue;
        }
        assert_eq!(manifest["layers"].as_u64(), Some(layers as u64), "{}", dir.display());
        let domain = dir.file_name().expect("name").to_string_lossy().into_owned();
        let all_experts = read_i16(&dir.join("experts.i16"));
        let all_lookahead = read_i16(&dir.join("lookahead.i16"));
        let rows = manifest["tokens"].as_u64().expect("tokens") as usize * layers;
        assert!(rows > 0 && all_experts.len() % rows == 0 && all_lookahead.len() % rows == 0, "{}", dir.display());
        let (top_k, width) = (all_experts.len() / rows, all_lookahead.len() / rows);
        let widths = *widths.get_or_insert((top_k, width));
        assert_eq!(widths, (top_k, width), "{}: another top-k or lookahead width", dir.display());
        let ids = manifest["chunks"].as_array().expect("chunks");
        let valid = manifest["valid"].as_array().expect("valid");
        assert_eq!(ids.len(), valid.len());
        let mut start = 0usize;
        for (id, valid) in ids.iter().zip(valid) {
            let tokens = valid.as_u64().expect("valid") as usize;
            let span = |per: usize, all: &[i16]| {
                all[start * layers * per..(start + tokens) * layers * per].to_vec()
            };
            chunks.push(Chunk {
                id: id.as_u64().expect("chunk index"),
                domain: domain.clone(),
                layers,
                top_k,
                width,
                experts: span(top_k, &all_experts),
                lookahead: span(width, &all_lookahead),
                tokens,
            });
            start += tokens;
        }
        assert_eq!(Some(start as u64), manifest["tokens"].as_u64(), "{}", dir.display());
    }
    chunks.sort_by_key(|c| c.id);
    let (top_k, lookahead) = widths.expect("a trace set the filter keeps");
    Study {
        catalog,
        traffic,
        top_k,
        lookahead,
        chunks,
    }
}
