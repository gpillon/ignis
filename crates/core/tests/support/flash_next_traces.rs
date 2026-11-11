//! The converter's routing traces in the artifact's layout
//! (`docs/formats/flash-next-layout.md` §9 and §12: `work/converter.json` with
//! the K map, the class record bytes and the calibration traffic, and
//! `traces/<domain>/` as the converter writes them): the loader the
//! residency replays share (`expert_residency_study_replay.rs`,
//! `expert_residency_rebalance.rs`). Each test finds its own trace directory.

use std::path::Path;

use ignis_core::residency::{ExpertCatalog, ExpertTraffic, KBits, KClass, Projection};

/// The router's selection and the lookahead's ranking per token and layer
/// (flash-next-layout.md §12).
pub const TOP_K: usize = 10;
pub const LOOKAHEAD: usize = 20;

pub struct Chunk {
    /// The chunk's index within the test set (unique there, not across sets).
    pub id: u64,
    pub domain: String,
    pub layers: usize,
    /// Token-major: `[token][layer][rank]`.
    pub experts: Vec<i16>,
    pub lookahead: Vec<i16>,
    pub tokens: usize,
}

impl Chunk {
    pub fn selected(&self, token: usize, layer: usize) -> Vec<u16> {
        let at = (token * self.layers + layer) * TOP_K;
        self.experts[at..at + TOP_K].iter().map(|&e| e as u16).collect()
    }

    pub fn lookahead(&self, token: usize, layer: usize, width: usize) -> Vec<u16> {
        let at = (token * self.layers + layer) * LOOKAHEAD;
        self.lookahead[at..at + width.min(LOOKAHEAD)]
            .iter()
            .filter(|&&e| e >= 0)
            .map(|&e| e as u16)
            .collect()
    }
}

pub struct Study {
    pub catalog: ExpertCatalog,
    pub traffic: ExpertTraffic,
    /// The test set's chunks, every domain, in index order.
    pub chunks: Vec<Chunk>,
}

fn read_i16(path: &Path) -> Vec<i16> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    bytes.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect()
}

fn k_of(k2: &serde_json::Value) -> KBits {
    let k2 = k2.as_u64().expect("k2 is an integer");
    KBits::from_half_bits(k2 as u32).unwrap_or_else(|| panic!("k2 {k2} is not a K class"))
}

/// `work/converter.json` and every `traces/<domain>/` of the test set. A
/// manifest is `{"tokens", "layers", "set", "chunks": [index...], "valid":
/// [tokens...]}`; the `long` set (`long8192`) is not replayed, as the study's
/// simulation replayed the test chunks only.
pub fn load(root: &Path) -> Study {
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

    let mut chunks = Vec::new();
    for entry in std::fs::read_dir(root.join("traces")).expect("traces") {
        let dir = entry.expect("entry").path();
        let manifest: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("manifest.json")).expect("manifest"),
        )
        .expect("manifest json");
        if manifest["set"].as_str() != Some("test") {
            continue;
        }
        assert_eq!(manifest["layers"].as_u64(), Some(layers as u64), "{}", dir.display());
        let domain = dir.file_name().expect("name").to_string_lossy().into_owned();
        let all_experts = read_i16(&dir.join("experts.i16"));
        let all_lookahead = read_i16(&dir.join("lookahead.i16"));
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
                experts: span(TOP_K, &all_experts),
                lookahead: span(LOOKAHEAD, &all_lookahead),
                tokens,
            });
            start += tokens;
        }
        assert_eq!(Some(start as u64), manifest["tokens"].as_u64(), "{}", dir.display());
        assert_eq!(all_experts.len(), start * layers * TOP_K, "{}", dir.display());
    }
    chunks.sort_by_key(|c| c.id);
    Study {
        catalog,
        traffic,
        chunks,
    }
}
