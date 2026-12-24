//! What the GPU tests of Qwen4-35B-A3B's pointing heads share (GitHub
//! #1026): a registered set of scenes and its manifest, the standard files
//! with the calibration GitHub #1018 recorded for each, `main`'s load of a
//! file, and a request through the route. `qwen4_decide_heads_gpu.rs` holds
//! the served heads with it, and `qwen4_enlarged_point_gpu.rs` is the study
//! of the enlarged image (GitHub #1023); `qwen4_decide_enlarged_gpu.rs` holds
//! the image the server enlarges (GitHub #1027).
//!
//! The rule a set is held to (the floors, the edge rule, the verdict, the
//! median) is [`rule`], which the server's CPU suite holds on CI.

// Each binary that includes this file uses a subset of it.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use axum::body::{Body, to_bytes};
use axum::http::Request;
use ignis_artifact::packer::QWEN4_35B_A3B_NVFP4_ARTIFACT_FILE_NAME;
use ignis_core::ArtifactHash;
use ignis_core::compute::ModelFamily;
use ignis_core::gpu_profile;
use ignis_core::pointing::{Calibration, PointingHead};
use serde::Deserialize;
use serde_json::Value as JsonValue;
use tower::ServiceExt;

#[path = "media.rs"]
pub mod media;
#[path = "qwen4_enlarged_point.rs"]
pub mod rule;

use rule::Kind;

pub fn model() -> &'static str {
    ModelFamily::Qwen4_35bA3b.model_id()
}

// ── the scenes ──────────────────────────────────────────────────────────

/// One pre-registered set of scenes.
#[derive(Debug, Clone, Copy)]
pub struct Set {
    /// The ticket that registered it, which its directory's name begins with.
    pub ticket: u32,
    pub name: &'static str,
    pub width: u32,
    pub height: u32,
    pub seed: u64,
    pub scenes: usize,
    pub kind: Kind,
}

impl Set {
    /// Its directory under `IGNIS_QWEN4_POINT_SCENES`.
    pub fn dir(&self) -> PathBuf {
        ignis_artifact::machine_path("IGNIS_QWEN4_POINT_SCENES").join(format!("{}-{}", self.ticket, self.name))
    }

    /// The command that makes it, run from the repository's root.
    pub fn command(&self) -> String {
        let maker = match self.kind {
            Kind::Rectangles => "rectangles.py",
            Kind::Buttons => "scenes.py --varied",
        };
        let size = match self.width == self.height {
            true => format!("--side {}", self.width),
            false => format!("--width {} --height {}", self.width, self.height),
        };
        format!(
            "python tools/pointing-scenes/{maker} {size} --seed {} --n {} --out <IGNIS_QWEN4_POINT_SCENES>/{}-{}",
            self.seed, self.scenes, self.ticket, self.name
        )
    }

    /// Its scenes, `None` where the profile allows a skip; a manifest that
    /// is not the registered set's (another side, seed, size or maker) is
    /// refused rather than read.
    pub fn scenes(&self) -> Option<Vec<Scene>> {
        let path = self.dir().join("manifest.json");
        let Ok(text) = std::fs::read_to_string(&path) else {
            gpu_profile::skip_or_fail(&format!("scenes absent: {}; make them with `{}`", path.display(), self.command()));
            return None;
        };
        let manifest: Manifest = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let kind = match manifest.source.as_deref().is_some_and(|source| source.starts_with("rectangles.py")) {
            true => Kind::Rectangles,
            false => Kind::Buttons,
        };
        assert_eq!(
            (manifest.width.unwrap_or(manifest.side), manifest.height.unwrap_or(manifest.side), manifest.seed, manifest.scenes.len(), kind),
            (self.width, self.height, Some(self.seed), self.scenes, self.kind),
            "{} is not the registered set {}: make it with `{}`",
            path.display(),
            self.name,
            self.command()
        );
        Some(manifest.scenes)
    }

    /// `scene`'s PNG.
    pub fn png(&self, scene: &Scene) -> Vec<u8> {
        std::fs::read(self.dir().join(&scene.image)).unwrap_or_else(|e| panic!("{}: {e}", scene.image))
    }
}

#[derive(Deserialize)]
struct Manifest {
    side: u32,
    /// A scene that is not square's own sides, `side` then the square's of
    /// its area.
    width: Option<u32>,
    height: Option<u32>,
    seed: Option<u64>,
    #[serde(default)]
    source: Option<String>,
    scenes: Vec<Scene>,
}

#[derive(Deserialize)]
pub struct Scene {
    pub id: String,
    image: String,
    /// The target's `[left, top, right, bottom]`, whatever its colour.
    pub blue_box: [f64; 4],
    pub instruction: String,
}

// ── the files ───────────────────────────────────────────────────────────

/// One file and its calibration as GitHub #1018 recorded it.
#[derive(Debug, Clone, Copy)]
pub struct File {
    pub name: &'static str,
    path: fn() -> PathBuf,
    pub head: PointingHead,
    /// Its head size, in image cells.
    pub head_cells: u32,
    /// Its content hash.
    pub hash: &'static str,
}

/// The served trellis file, the catalog's `qwen4_35b_a3b.ignis`: the
/// container the study calibrated and keyed, not the `.ninfer` source in
/// `IGNIS_QWEN4_DIR` it was converted from, whose content hash is another.
/// It is read beside the NVFP4 file, where the model's two served files sit.
pub const TRELLIS: File = File {
    name: "trellis",
    path: || ignis_core::flash_next::qwen4_nvfp4_dir().join("qwen4_35b_a3b.ignis"),
    head: PointingHead { gqa_ordinal: 4, query_head: 4 },
    head_cells: 6_400,
    hash: "c6e645474d9e5c20c127cb497c43d70dab47ae5211752297b6546be683d40508",
};

pub const NVFP4: File = File {
    name: "nvfp4",
    path: || ignis_core::flash_next::qwen4_nvfp4_dir().join(QWEN4_35B_A3B_NVFP4_ARTIFACT_FILE_NAME),
    head: PointingHead { gqa_ordinal: 3, query_head: 3 },
    head_cells: 4_096,
    hash: "a090c0140040e45d099bf668772e6a742db34bbdcbd5312dce57d9a3b8b957e5",
};

/// The uncensored trellis file, read by hand at the trellis file's path: a
/// hard link under its name in a directory of its own, which
/// `IGNIS_QWEN4_NVFP4_DIR` names for the run, removed after.
pub const UNCENSORED_TRELLIS: File = File {
    name: "uncensored trellis",
    hash: "c05fa615d8e360ac80ba7a65f489ce5c6eea96f8e9f494e90633f409f834654e",
    ..TRELLIS
};

/// The uncensored NVFP4 file, read at the NVFP4 file's path the same way.
/// Its own check passed from one size above its standard file's.
pub const UNCENSORED_NVFP4: File = File {
    name: "uncensored nvfp4",
    head_cells: 6_400,
    hash: "6aa9216c2da81ea13c1968c930b62f18819351aba7be4aa8ff7da394a200453f",
    ..NVFP4
};

impl File {
    fn artifact(&self) -> ArtifactHash {
        ArtifactHash::from_hex(self.hash).expect("a content hash")
    }

    /// Whether the file at this one's path is this one, by its content hash,
    /// read from the container's header; false where the path has none.
    pub fn is_on_disk(&self) -> bool {
        let path = (self.path)();
        path.exists() && {
            let reader = ignis_artifact::Reader::open(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            ArtifactHash::from_bytes(reader.content_hash()) == self.artifact()
        }
    }

    /// [`load`] of this file, its calibration checked against the record's:
    /// the pointing head and the head size.
    pub fn load(&self) -> Option<(Loaded, Calibration)> {
        let (loaded, calibration, hash) = load(&(self.path)())?;
        assert_eq!(hash, self.artifact(), "{}: the file loaded", self.name);
        println!("{}: loaded, content hash {}", self.name, self.hash);
        let calibration = calibration.unwrap_or_else(|| panic!("{}: the file's content hash has no calibration", self.name));
        assert_eq!(calibration.head, self.head, "{}: the pointing head #1018 chose", self.name);
        assert_eq!(
            calibration.point_served.and_then(|served| served.default_cells),
            Some(self.head_cells),
            "{}: the head size #1018 served",
            self.name
        );
        Some((loaded, calibration))
    }
}

/// The model loaded; dropping it shuts it down, which releases the card.
pub struct Loaded {
    app: Option<axum::Router>,
    model: Option<ignis_server::ActiveModel>,
}

impl Loaded {
    pub fn app(&self) -> &axum::Router {
        self.app.as_ref().expect("the app is only taken by Drop")
    }
}

impl Drop for Loaded {
    fn drop(&mut self) {
        drop(self.app.take());
        if let Some(model) = self.model.take() {
            model.shut_down();
        }
    }
}

/// `main`'s load of `path` under `--profile rtx5090`, no config file read;
/// `None` where the profile allows a skip.
fn load(path: &Path) -> Option<(Loaded, Option<Calibration>, ArtifactHash)> {
    if !path.exists() && gpu_profile::skip_or_fail(&format!("artifact absent: {}", path.display())) {
        return None;
    }
    let args: Vec<String> =
        ["--profile", "rtx5090", "--reuse-retained-host", "0", "--model-idle-unload", "0", "--model-loop-guard", "off"]
            .map(String::from)
            .to_vec();
    let ignis_server::config::ConfigOutcome::Config(config) =
        ignis_server::config::resolve(&args, |_| None).expect("the options resolve")
    else {
        unreachable!("flags without --help are a config")
    };
    let config = ignis_server::config::Config { model: model().to_owned(), model_named: true, ..config };
    let loaded = match ignis_server::load::prepare_model(&config, path).and_then(ignis_server::load::load_model) {
        Ok(loaded) => loaded,
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("load {}: {e}", path.display()));
            return None;
        }
    };
    let server = ignis_server::Server::from_active(loaded.model.clone()).with_request_timeout(Duration::from_secs(180));
    let calibration = server.active().calibration;
    let hash = server.active().text_engine().artifact();
    Some((Loaded { app: Some(server.app()), model: Some(loaded.model) }, calibration, hash))
}

// ── the requests ────────────────────────────────────────────────────────

pub fn quoted(value: &str) -> String {
    serde_json::to_string(value).expect("a string serializes")
}

/// `questions`, a JSON object's fields, over `png`, the image the whole
/// `state`.
pub fn body(png: &[u8], questions: &str) -> String {
    format!(
        r#"{{"model":{},"state":[{{"type":"image_url","image_url":{{"url":{}}}}}],"questions":{{{questions}}}}}"#,
        quoted(model()),
        quoted(&media::data_uri(png)),
    )
}

/// `body` through the route in process: the status, the response, and the
/// time from the built body to the parsed answer.
pub async fn decide(app: &axum::Router, body: String) -> (u16, JsonValue, Duration) {
    let started = Instant::now();
    let request = Request::builder().method("POST").uri("/v1/decide").header("content-type", "application/json");
    let response = app.clone().oneshot(request.body(Body::from(body)).expect("a request")).await.expect("an answer");
    let status = response.status().as_u16();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.expect("a body");
    let text = String::from_utf8_lossy(&bytes).into_owned();
    let response: JsonValue = serde_json::from_str(&text).unwrap_or_else(|e| panic!("the response is JSON: {e}\n{text}"));
    (status, response, started.elapsed())
}

/// The point an answer names, in the pixels of the image sent.
pub fn pixels(answer: &JsonValue) -> Option<(f64, f64)> {
    Some((answer["pixels"]["x"].as_f64()?, answer["pixels"]["y"].as_f64()?))
}
