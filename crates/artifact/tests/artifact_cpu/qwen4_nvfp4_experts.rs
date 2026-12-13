//! Qwen4-35B-A3B's routed experts in NVFP4 (GitHub #845) on CI: the reduced
//! Qwen4 of `qwen4_converter_fixture`, repacked as a `.ignis` with its trellis
//! MTP head, is the trellis file; a reduced checkpoint in the published NVFP4
//! layout is converted, packed into its place through the command, and the
//! file binds with its experts in NVFP4 and its head's in trellis. The
//! reduced DFlash2 drafter of `qwen4_dflash2`, added beside the trellis file,
//! is carried into the NVFP4 file as its own part (GitHub #851). An
//! abliteration's tree keeps the NVFP4 file's records but the changed down
//! projections, which ignis encodes from BF16 weights (GitHub #963).

use std::path::{Path, PathBuf};
use std::process::Command;

use ignis_artifact::flash_next::nvfp4::quantize::{quantize, quantize_on, quantize_with, squared_error};
use ignis_artifact::flash_next::nvfp4::{self, fixture as checkpoint};
use ignis_artifact::flash_next::{self, dflash2, mtp, ExpertFormat, FlashNextGeometry, Projection, QWEN4_35B_A3B_MODEL_ID};
use ignis_artifact::ignis::pack::{add, repack, Add, Layout, Repack};
use ignis_artifact::packer::sidecar_path;
use ignis_artifact::writer::ContainerWriter;
use ignis_artifact::{tensor_encoded_size, NumericFormat, Object, Reader, StorageLayout};
use sha2::{Digest, Sha256};

use crate::qwen4_converter_fixture::{head_work, packed, Scratch};
use crate::qwen4_dflash2::drafter_beside;

/// The reduced Qwen4 as a trellis `.ignis` with its MTP head, the reduced
/// checkpoint beside it, and the scratch directory that holds them.
struct Trellis {
    scratch: Scratch,
    base: PathBuf,
    main: PathBuf,
}

impl Trellis {
    fn new(name: &str) -> Self {
        let (scratch, main) = packed(name);
        let main_path = scratch.0.join("reduced-v2.ninfer");
        let work = scratch.0.join("work-mtp");
        head_work(&main_path, &work);
        let done = Command::new(env!("CARGO_BIN_EXE_ignis-artifact-pack"))
            .arg("--work")
            .arg(&work)
            .args(["--family", "mtp", "--accept-status", "fixture", "--pair-main"])
            .arg(&main_path)
            .output()
            .unwrap();
        assert!(done.status.success(), "{}", String::from_utf8_lossy(&done.stderr));
        let head = mtp::companion_path(&main_path, &main).unwrap();
        let options = Repack {
            main: main_path.clone(),
            companions: vec![("mtp".into(), head)],
            smallest_card_gb: 16,
            version: 1,
            date: "2026-12-05".into(),
        };
        let base = repack(&options, &scratch.0.join("qwen4_35b_a3b.ignis"), Layout::One, &mut |_| {}).unwrap();
        let geometry = FlashNextGeometry::of(&main).unwrap();
        checkpoint::write(&scratch.0.join("checkpoint"), &geometry, &serde_json::json!({})).unwrap();
        Self { scratch, base, main: main_path }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.scratch.0.join(name)
    }

    /// Run the command with `args`; its standard output, or the failure.
    fn experts(&self, args: &[&str]) -> Result<String, String> {
        let done = Command::new(env!("CARGO_BIN_EXE_ignis-artifact-experts")).args(args).output().unwrap();
        let (out, err) = (String::from_utf8_lossy(&done.stdout).into_owned(), String::from_utf8_lossy(&done.stderr).into_owned());
        if done.status.success() { Ok(out) } else { Err(format!("{out}{err}")) }
    }

    /// The checkpoint converted and packed into the trellis file's place.
    fn converted(&self) -> PathBuf {
        let s = |path: &Path| path.to_str().unwrap().to_owned();
        let (checkpoint, work, out) = (s(&self.path("checkpoint")), s(&self.path("work")), self.path("qwen4_35b_a3b_nvfp4.ignis"));
        self.experts(&["convert", "--checkpoint", &checkpoint, "--base", &s(&self.base), "--work", &work, "--threads", "2"]).unwrap();
        let packed = self.pack(&out, &[]).unwrap();
        assert!(packed.contains("32 NVFP4 records; 16 activation divisors and scales; parts text, ngram, mtp, record"), "{packed}");
        out
    }

    /// The work tree packed as `out` with `more` arguments: the command's
    /// standard output, or the failure.
    fn pack(&self, out: &Path, more: &[&str]) -> Result<String, String> {
        let s = |path: &Path| path.to_str().unwrap().to_owned();
        let (base, work, out) = (s(&self.base), s(&self.path("work")), s(out));
        let mut args = vec!["pack", "--base", &base, "--work", &work, "--weights-id", "nvfp4-fixture", "--date", "2026-12-08", "--smallest-card", "32"];
        args.extend(more);
        args.extend(["--out", &out]);
        self.experts(&args)
    }

    /// The reduced drafter added beside the trellis file, as #818 added the
    /// real one: the drafter's container, and the file of added parts.
    fn drafter_added(&self) -> (PathBuf, PathBuf) {
        let drafter = drafter_beside(&self.main);
        let options = Add {
            model: self.base.clone(),
            main: self.main.clone(),
            part: dflash2::PART.into(),
            companion: drafter.clone(),
            version: 1,
            date: "2026-12-06".into(),
        };
        let added = add(&options, &mut |_| {}).unwrap();
        (drafter, added)
    }
}

/// The reduced file binds: every routed expert NVFP4, on 256-byte offsets,
/// each layer's records one run, its activation divisors on the host; the
/// MTP head beside it in the same file binds with its trellis experts.
#[test]
fn the_converted_file_binds_with_nvfp4_experts_and_a_trellis_head() {
    let trellis = Trellis::new("nvfp4-bind");
    let file = trellis.converted();
    let reader = Reader::open(&file).unwrap();
    let geometry = FlashNextGeometry::of(&reader).unwrap();
    let bound = flash_next::bind_as(&reader, QWEN4_35B_A3B_MODEL_ID, &geometry).expect("the NVFP4 file binds");
    assert_eq!(bound.plan.object_count, reader.objects().len());
    let counts = bound.experts.class_counts();
    assert_eq!(counts.len(), 2, "{counts:?}");
    assert_eq!((counts[&(Projection::GateUp, ExpertFormat::Nvfp4)], counts[&(Projection::Down, ExpertFormat::Nvfp4)]), (16, 16));
    for layer in 0..geometry.layers {
        let (_, bytes) = bound.experts.layer_range(layer).expect("a layer's records are one run");
        assert_eq!(bytes, 4 * (18_688 + 9_472));
        let record = bound.experts.get(layer, 1, Projection::Down).unwrap();
        assert_eq!((record.bytes, record.file_offset % 256), (9_472, 0));
        for projection in Projection::ALL {
            let divisor = reader.payload(&nvfp4::divisor_name(layer, projection)).unwrap().data.to_vec();
            let scale = reader.payload(&nvfp4::scale_name(layer, projection)).unwrap().data.to_vec();
            let [divisor, scale] = [divisor, scale].map(|b| f32::from_le_bytes(b.try_into().unwrap()));
            assert_eq!(divisor.to_bits(), (1.0f32 / scale).to_bits());
            assert_eq!(scale, checkpoint::input_scales(layer)[usize::from(projection == Projection::Down)]);
            assert!(bound.handles.contains_key(&nvfp4::divisor_name(layer, projection)));
        }
    }
    let record = bound.experts.get(2, 3, Projection::GateUp).unwrap();
    let words = nvfp4::decode(reader.payload(&flash_next::expert_name(2, 3, Projection::GateUp)).unwrap().data, [256, 128]).unwrap();
    assert_eq!(record.format, ExpertFormat::Nvfp4);
    assert_eq!(words.codes[..8192], checkpoint::codes(2, 3, 0, 128, 128)[..], "gate's rows first");

    let (head, plan) = mtp::open(&file, &reader, &geometry).expect("the trellis head opens from the NVFP4 file");
    assert_eq!(head.identity().model_id, "qwen4-35b-a3b-mtp");
    assert_eq!(plan.experts.len(), 2 * 4);
    let model = reader.model().unwrap();
    for part in model.parts() {
        assert_eq!(part.model, *model.name(), "the {} part is pinned to the new model", part.name);
    }
    assert_eq!(model.smallest_card_gb(), 32);
}

/// GitHub #847: the bound file carries each layer's two activation scales,
/// gate/up's then down's, as the checkpoint stores them: the factors the
/// expert kernels multiply by, never the divisors beside them. Layer 0's
/// down scale is the reciprocal of no binary32, so its divisor's reciprocal
/// is one unit in the last place from it. A trellis file carries none.
#[test]
fn the_bound_file_carries_each_layers_activation_scales_not_their_divisors() {
    let trellis = Trellis::new("nvfp4-scales");
    let file = trellis.converted();
    let reader = Reader::open(&file).unwrap();
    let geometry = FlashNextGeometry::of(&reader).unwrap();
    let bound = flash_next::bind_as(&reader, QWEN4_35B_A3B_MODEL_ID, &geometry).expect("the NVFP4 file binds");
    let scales: Vec<[u32; 2]> = bound.activation_scales.iter().map(|pair| pair.map(f32::to_bits)).collect();
    let checkpoint: Vec<[u32; 2]> = (0..geometry.layers).map(|layer| checkpoint::input_scales(layer).map(f32::to_bits)).collect();
    assert_eq!(scales, checkpoint);
    assert_eq!(scales[0], [0x3AD6_DB6E, 0x3BF5_5556]);
    let divisor = reader.payload(&nvfp4::divisor_name(0, Projection::Down)).unwrap().data;
    let divisor = f32::from_le_bytes(divisor.try_into().unwrap());
    assert_eq!((1.0f32 / divisor).to_bits(), 0x3BF5_5555, "layer 0's down divisor is not its scale's binary32 reciprocal");

    let base = Reader::open(&trellis.base).unwrap();
    let trellis_file = flash_next::bind_as(&base, QWEN4_35B_A3B_MODEL_ID, &geometry).expect("the trellis file binds");
    assert!(trellis_file.activation_scales.is_empty(), "a trellis file has no activation scale");
}

/// What the file keeps of the trellis one is found by the check as it is;
/// a byte of it changed is not.
#[test]
fn every_object_but_the_experts_is_the_trellis_files() {
    let trellis = Trellis::new("nvfp4-kept");
    let file = trellis.converted();
    let base = Reader::open(&trellis.base).unwrap();
    let new = Reader::open(&file).unwrap();
    let experts = 4 * 4 * 2;
    let count = |r: &Reader| r.objects().len() + ["mtp", "record"].map(|p| r.part(p).unwrap().objects().len()).iter().sum::<usize>();
    let kept = count(&base) - experts;
    let check = nvfp4::pack::check(&trellis.base, &file, &trellis.path("work"), &mut |_| {}).unwrap();
    assert_eq!((check.kept, check.records, check.scalars), (kept, experts, 16));
    assert_eq!(count(&new), kept + experts + 16 + 1);
    for (part, base_part) in new.model().unwrap().parts().iter().zip(base.model().unwrap().parts()) {
        if part.name != "text" && part.name != "record" {
            assert_eq!(part.sha256, base_part.sha256, "{}", part.name);
        }
    }

    // A byte of a kept object changed in the trellis file is told by name.
    let name = base.objects().iter().map(Object::name).find(|name| name.starts_with("layers.2.") && !name.contains(".experts.")).unwrap().to_owned();
    let at = base.payload(&name).unwrap().absolute_offset as usize;
    drop((base, new));
    let mut bytes = std::fs::read(&trellis.base).unwrap();
    bytes[at] ^= 1;
    std::fs::write(&trellis.base, bytes).unwrap();
    let err = nvfp4::pack::check(&trellis.base, &file, &trellis.path("work"), &mut |_| {}).unwrap_err().to_string();
    assert!(err.contains(&format!("{name} is not the trellis file's")), "{err}");
}

/// GitHub #851: the drafter added beside the trellis file (#818) goes into the
/// NVFP4 file as its `dflash2` part, its bytes and its record as they are and
/// the part pinned to the new model, whose hash, which names its state, is the
/// file's without it: a load that drafts with DFlash2 opens it from the file
/// alone. Beside the NVFP4 file, the trellis file's drafter is another model's.
#[test]
fn the_drafter_added_beside_the_trellis_file_is_carried_into_the_nvfp4_file() {
    let trellis = Trellis::new("nvfp4-drafter");
    let (drafter, added) = trellis.drafter_added();
    let without = trellis.converted();
    let file = trellis.path("carried.ignis");
    let packed = trellis.pack(&file, &["--added-part", "dflash2"]).unwrap();
    assert!(packed.contains("parts text, ngram, mtp, record, dflash2"), "{packed}");

    let reader = Reader::open(&file).unwrap();
    let model = reader.model().unwrap();
    assert_eq!(model.name(), Reader::open(&without).unwrap().model().unwrap().name(), "the drafter is no part of the model's hash");
    let base = Reader::open(&trellis.base).unwrap();
    let beside = base.part(dflash2::PART).unwrap();
    let theirs = beside.model().unwrap().parts().iter().find(|part| part.name == "dflash2").unwrap();
    let ours = model.parts().iter().find(|part| part.name == "dflash2").expect("the NVFP4 file has a dflash2 part");
    assert_eq!((&ours.identity, &ours.sha256, ours.bytes), (&theirs.identity, &theirs.sha256, theirs.bytes));
    assert_eq!((ours.version, ours.date.as_str()), (1, "2026-12-06"));
    assert_eq!(ours.model, *model.name(), "pinned to the NVFP4 model");
    assert_ne!(theirs.model, *model.name());
    let record = reader.part("record").unwrap();
    assert_eq!(record.payload("record/dflash2.json").unwrap().data, &std::fs::read(sidecar_path(&drafter)).unwrap()[..]);

    let geometry = FlashNextGeometry::of(&reader).unwrap();
    let opened = dflash2::open(&file, &reader, &geometry).expect("the drafter opens from the NVFP4 file's own part");
    assert!(!file.with_file_name("carried.dflash2.ignis").exists());
    let own = dflash2::open(&trellis.base, &base, &geometry).unwrap();
    assert_eq!((opened.reader.identity(), &opened.geometry), (own.reader.identity(), &own.geometry));
    assert_eq!(opened.device_bytes(), own.device_bytes());
    let checked = nvfp4::pack::check(&trellis.base, &file, &trellis.path("work"), &mut |_| {}).unwrap();
    assert_eq!(checked.parts, ["text", "ngram", "mtp", "record", "dflash2"]);
    assert_eq!(checked.added, beside.objects().len() + 1, "the drafter's objects and its record");

    std::fs::copy(&added, without.with_file_name("qwen4_35b_a3b_nvfp4.dflash2.ignis")).unwrap();
    let alone = Reader::open(&without).unwrap();
    let err = dflash2::open(&without, &alone, &geometry).err().expect("refused").to_string();
    assert!(err.contains("qwen4_35b_a3b_nvfp4.dflash2.ignis belongs to another model"), "{err}");
}

/// What is carried is the trellis file's own added part: none beside it, a
/// part the trellis file holds already, and the drafter added to another model
/// are refused by name, and nothing is written.
#[test]
fn a_missing_held_or_foreign_added_part_is_refused_by_name() {
    let trellis = Trellis::new("nvfp4-carry-refused");
    let out = trellis.path("x.ignis");
    let err = trellis.pack(&out, &["--added-part", "dflash2"]).unwrap_err();
    assert!(err.contains("qwen4_35b_a3b.dflash2.ignis is not beside it"), "{err}");
    let err = trellis.pack(&out, &["--added-part", "mtp"]).unwrap_err();
    assert!(err.contains("holds its mtp part already"), "{err}");

    // The drafter added to another model: its file's header names another
    // model's hash, in its card and in each of its parts.
    let (_, added) = trellis.drafter_added();
    let hash = Reader::open(&trellis.base).unwrap().model().unwrap().name().hash.clone();
    let mut bytes = std::fs::read(&added).unwrap();
    let header = u64::from_le_bytes(bytes[24..32].try_into().unwrap()) as usize;
    let mut found = 0;
    for at in 0..header - hash.len() {
        if bytes[at..at + hash.len()] == *hash.as_bytes() {
            bytes[at..at + hash.len()].copy_from_slice(&[b'0'; 64]);
            found += 1;
        }
    }
    assert_eq!(found, 3);
    std::fs::write(&added, bytes).unwrap();
    let err = trellis.pack(&out, &["--added-part", "dflash2"]).unwrap_err();
    assert!(err.contains("qwen4_35b_a3b.dflash2.ignis belongs to another model"), "{err}");
    assert!(!out.exists());
}

/// The objects of `from` written as the `.ninfer` at `to`, the routed expert
/// `name` in `format` and `layout` instead, its bytes zeros. Returns its reader.
fn rewritten(from: &Reader, to: &Path, name: &str, format: NumericFormat, layout: StorageLayout) -> Reader {
    let mut writer = ContainerWriter::create(to, from.identity().clone(), 1 << 20).unwrap();
    for object in from.objects() {
        let data = from.payload_at(object).unwrap().data;
        match object {
            Object::Tensor(t) if t.name == name => {
                let zeros = vec![0u8; tensor_encoded_size(layout, format, &t.shape).unwrap() as usize];
                writer.append_tensor(&t.name, format, layout, &t.shape, &mut &zeros[..]).unwrap();
            }
            Object::Tensor(t) => writer.append_tensor(&t.name, t.format, t.layout, &t.shape, &mut &data[..]).unwrap(),
            Object::Resource(r) => writer.append_resource(&r.name, r.encoding, r.bytes, &mut &data[..]).unwrap(),
        }
    }
    writer.finish().unwrap();
    Reader::open(to).unwrap()
}

/// Why the bind refuses `reader`.
fn bound(reader: &Reader) -> String {
    let geometry = FlashNextGeometry::of(reader).unwrap();
    flash_next::bind_as(reader, QWEN4_35B_A3B_MODEL_ID, &geometry).unwrap_err().to_string()
}

/// A file's routed experts are in one expert format: an NVFP4 file with one
/// trellis record is refused, naming it.
#[test]
fn experts_in_two_formats_are_refused_by_name() {
    let trellis = Trellis::new("nvfp4-mixed");
    let file = trellis.converted();
    let nvfp4 = Reader::open(&file).unwrap();
    let err = bound(&rewritten(&nvfp4, &trellis.path("mixed-v2.ninfer"), "layers.3.mlp.experts.0.gate_up_proj", NumericFormat::TrellisMul1K3, StorageLayout::TrellisTile16V1));
    assert!(err.contains("layers.3.mlp.experts.0.gate_up_proj is Trellis(K3) and layers.0.mlp.experts.0.gate_up_proj is not"), "{err}");
}

/// The artifact crate reads the expert format from the file: a routed
/// expert stored in a format that is none is refused by its name and its
/// format, and so is a work tree entry whose tag is not NVFP4's.
#[test]
fn an_expert_in_an_unknown_format_is_refused_by_name() {
    let trellis = Trellis::new("nvfp4-unknown");
    let main = Reader::open(&trellis.main).unwrap();
    let path = trellis.path("unknown-v2.ninfer");
    let err = bound(&rewritten(&main, &path, "layers.1.mlp.experts.2.down_proj", NumericFormat::Bf16, StorageLayout::ContiguousLeV1));
    assert!(err.contains("routed expert layers.1.mlp.experts.2.down_proj is BF16 in contiguous-le-v1, which is no expert format"), "{err}");

    let s = |path: &Path| path.to_str().unwrap().to_owned();
    let work = trellis.path("work");
    trellis.experts(&["convert", "--checkpoint", &s(&trellis.path("checkpoint")), "--base", &s(&trellis.base), "--work", &s(&work)]).unwrap();
    // The entry's tag a trellis record of K = 3 would have, its DONE
    // rewritten to match: the packer reads the tag, and refuses it by value.
    let layer = nvfp4::convert::layer_dir(&work, 3);
    let mut entries = std::fs::read(layer.join("experts.idx")).unwrap();
    entries[16 * 5 + 3] = 6;
    std::fs::write(layer.join("experts.idx"), &entries).unwrap();
    let mut done: serde_json::Value = serde_json::from_slice(&std::fs::read(layer.join("DONE")).unwrap()).unwrap();
    done["files"]["experts.idx"]["sha256"] = Sha256::digest(&entries).iter().map(|b| format!("{b:02x}")).collect::<String>().into();
    std::fs::write(layer.join("DONE"), done.to_string()).unwrap();
    let err = trellis
        .experts(&["pack", "--base", &s(&trellis.base), "--work", &s(&work), "--weights-id", "x", "--date", "2026-12-08", "--out", &s(&trellis.path("x.ignis"))])
        .unwrap_err();
    assert!(err.contains("experts.idx entry 5: expert format tag 0x06 is not NVFP4's, 0x80"), "{err}");
}

/// GitHub #963: the layers of the reduced abliteration whose down
/// projections change.
const CHANGED: [usize; 2] = [1, 2];

/// The reduced model's NVFP4 file made as the published one is, its records
/// Model Optimizer's encoding of BF16 weights (on the maxima's block scales, or
/// on `swept` ones of least weight error, a stand-in for a calibration's),
/// beside the BF16 checkpoint of an abliteration of it: the same weights but
/// for the down projections of [`CHANGED`]. There expert 0's weights take a
/// small rank-one change, expert 1's a group grown past the record's range
/// (to ±1.0, where the largest weight is about 0.4), and experts 2 and 3 are
/// weights of another draw.
struct Abliterated {
    trellis: Trellis,
    geometry: FlashNextGeometry,
    standard: PathBuf,
}

impl Abliterated {
    fn new(name: &str) -> Self {
        Self::made(name, false)
    }

    /// The NVFP4 file's block scales those of least weight error.
    fn swept(name: &str) -> Self {
        Self::made(name, true)
    }

    fn made(name: &str, swept: bool) -> Self {
        let trellis = Trellis::new(name);
        let geometry = FlashNextGeometry::of(&Reader::open(&trellis.base).unwrap()).unwrap();
        let words = |layer: usize, expert: u64| {
            Projection::ALL.map(|projection| {
                let [rows, columns] = geometry.projection_shape(projection);
                let weights = Self::expert(&geometry, layer, projection, expert, false);
                if swept { checkpoint::swept(&weights, rows, columns) } else { quantize(&weights, rows, columns) }.unwrap()
            })
        };
        checkpoint::write_with(&trellis.path("rule-checkpoint"), &geometry, &serde_json::json!({}), &words).unwrap();
        let s = |path: &Path| path.to_str().unwrap().to_owned();
        let (base, standard) = (s(&trellis.base), trellis.path("qwen4_35b_a3b_nvfp4.ignis"));
        let (rule_checkpoint, rule_work) = (s(&trellis.path("rule-checkpoint")), s(&trellis.path("rule-work")));
        trellis.experts(&["convert", "--checkpoint", &rule_checkpoint, "--base", &base, "--work", &rule_work]).unwrap();
        let pack = ["pack", "--base", &base, "--work", &rule_work, "--weights-id", "nvfp4-fixture", "--date", "2026-12-08", "--smallest-card", "32"];
        trellis.experts(&[&pack[..], &["--out", &s(&standard)]].concat()).unwrap();
        checkpoint::write_bf16(&trellis.path("abliterated"), &geometry, &|layer, projection| {
            (0..geometry.experts).flat_map(|expert| Self::expert(&geometry, layer, projection, expert, true)).collect()
        })
        .unwrap();
        Self { trellis, geometry, standard }
    }

    /// Expert `expert`'s BF16 weights of `layer`'s `projection`, the
    /// abliteration's when `abliterated`.
    fn expert(geometry: &FlashNextGeometry, layer: usize, projection: Projection, expert: u64, abliterated: bool) -> Vec<u16> {
        let [rows, columns] = geometry.projection_shape(projection);
        let changed = abliterated && CHANGED.contains(&layer) && projection == Projection::Down;
        let each = (rows * columns) as usize;
        let of = |seed: u64| checkpoint::bf16_weights(geometry, layer, projection, seed)[expert as usize * each..(expert as usize + 1) * each].to_vec();
        let widen = |w: u16| f32::from_bits(u32::from(w) << 16);
        let sign = |x: usize| if (x / 3) % 2 == 0 { 1.0f32 } else { -1.0 };
        match (changed, expert) {
            (false, _) => of(0),
            (true, 0) => of(0).iter().enumerate().map(|(at, &w)| nvfp4::bf16_bits(widen(w) + 0.003 * sign(at / columns as usize) * sign(at % columns as usize))).collect(),
            (true, 1) => {
                let mut grown = of(0);
                for (at, w) in grown[3 * columns as usize + 32..3 * columns as usize + 48].iter_mut().enumerate() {
                    *w = nvfp4::bf16_bits(if at % 2 == 0 { 1.0 } else { -1.0 });
                }
                grown
            }
            (true, _) => of(1),
        }
    }

    /// `reencode` of the abliteration with `more` arguments into `work`.
    fn reencode(&self, work: &str, more: &[&str]) -> Result<String, String> {
        let s = |path: &Path| path.to_str().unwrap().to_owned();
        let (standard, checkpoint, work) = (s(&self.standard), s(&self.trellis.path("abliterated")), s(&self.trellis.path(work)));
        let args = ["reencode", "--nvfp4", &standard, "--checkpoint", &checkpoint, "--work", &work];
        self.trellis.experts(&[&args[..], more].concat())
    }
}

/// The work tree holds the NVFP4 file's records and scalars byte for byte,
/// but the down records of the changed layers, which are the rule's encoding
/// of the abliterated weights; the oracle finds every other record the rule's
/// encoding of the weights it was made from; `pack` and `check` take the
/// tree, and the comparison of the packed file with the NVFP4 file finds only
/// the re-encoded records and the converter's record differ.
#[test]
fn the_reencoded_tree_is_the_nvfp4_files_but_the_changed_down_records() {
    let abliterated = Abliterated::new("nvfp4-reencode");
    let (trellis, geometry) = (&abliterated.trellis, &abliterated.geometry);
    let said = abliterated.reencode("reencoded", &["--layers", "1-2", "--oracle", "--threads", "3"]).unwrap();
    assert!(said.contains("re-encoded 8 records (0 on the published scales, 8 by the maxima), kept 24 as the NVFP4 file's"), "{said}");

    let standard = Reader::open(&abliterated.standard).unwrap();
    let work = trellis.path("reencoded");
    for layer in 0..geometry.layers {
        let dir = nvfp4::convert::layer_dir(&work, layer);
        let bin = std::fs::read(dir.join("experts.bin")).unwrap();
        let mut at = 0;
        for expert in 0..geometry.experts {
            for projection in Projection::ALL {
                let theirs = standard.payload(&flash_next::expert_name(layer, expert, projection)).unwrap().data;
                let ours = &bin[at..at + theirs.len()];
                at += theirs.len();
                if CHANGED.contains(&layer) && projection == Projection::Down {
                    let [rows, columns] = geometry.projection_shape(projection);
                    let weights = Abliterated::expert(geometry, layer, projection, expert, true);
                    assert_eq!(ours, &nvfp4::encode(&quantize(&weights, rows, columns).unwrap()).unwrap()[..], "layer {layer} expert {expert}");
                    assert_ne!(ours, theirs, "layer {layer} expert {expert}: the abliteration changed it");
                } else {
                    assert!(ours == theirs, "layer {layer} expert {expert} {projection:?} is the NVFP4 file's");
                }
            }
        }
        assert_eq!(at, bin.len());
        let scalars: Vec<u8> = Projection::ALL
            .iter()
            .flat_map(|&p| [nvfp4::divisor_name(layer, p), nvfp4::scale_name(layer, p)])
            .flat_map(|name| standard.payload(&name).unwrap().data.to_vec())
            .collect();
        assert_eq!(std::fs::read(dir.join("input_scales.bin")).unwrap(), scalars, "layer {layer}'s activation scalars are the NVFP4 file's");
    }
    let record: serde_json::Value = serde_json::from_slice(&std::fs::read(work.join("converter.json")).unwrap()).unwrap();
    assert_eq!(record["reencoded"]["layers"], serde_json::json!(CHANGED));
    assert_eq!(record["reencoded"]["records"], 8);
    assert_eq!(record["reencoded"]["scales"], "maxima", "the maxima are the default");
    assert_eq!(record["records_from"]["weights_id"], "nvfp4-fixture");
    assert_eq!(record["records_from"]["hash"], standard.model().unwrap().name().hash.as_str());
    assert_eq!(record["records_from"]["converter"]["source"]["revision"], "fixture");
    assert_eq!(record["source"]["repository"], "fixture");
    let oracle = &record["oracle"];
    let blocks = 4 * 4 * 256 * 128 / 16 + 2 * 4 * 128 * 128 / 16;
    let expected = serde_json::json!({
        "records": 24, "weight_scales_rule": 24, "codes_rule_under_own_block_scales": 24,
        "code_elements": 16 * blocks, "code_elements_differing": 0, "blocks": blocks, "blocks_max_rule": blocks,
        "records_identical": 24, "records_identical_on_published_scales": 24, "records_not_on_disk": 0, "first_difference": null,
    });
    assert_eq!(*oracle, expected);
    assert_eq!(record["geometry"]["layers"], 4);

    // The tree packs onto the abliteration's trellis file (here the reduced
    // trellis file itself), and the check holds the file to it.
    let s = |path: &Path| path.to_str().unwrap().to_owned();
    let out = trellis.path("abliterated_nvfp4.ignis");
    let args = ["pack", "--base", &s(&trellis.base), "--work", &s(&work), "--weights-id", "nvfp4-abliterated-fixture", "--date", "2026-12-13"];
    let packed = trellis.experts(&[&args[..], &["--smallest-card", "32", "--out", &s(&out)]].concat()).unwrap();
    assert!(packed.contains("32 NVFP4 records; 16 activation divisors and scales"), "{packed}");
    let file = Reader::open(&out).unwrap();
    assert_eq!(file.part("record").unwrap().payload("record/experts.json").unwrap().data, &std::fs::read(work.join("converter.json")).unwrap()[..]);

    let compared = Command::new(env!("CARGO_BIN_EXE_ignis-artifact-file")).arg("compare").arg(&abliterated.standard).arg(&out).output().unwrap();
    let report = String::from_utf8_lossy(&compared.stdout);
    assert!(compared.status.success(), "{report}{}", String::from_utf8_lossy(&compared.stderr));
    let groups: Vec<&str> = report.lines().filter(|line| line.starts_with("  ")).collect();
    let expected = ["  8 other bytes: layers.N.mlp.experts.N.down_proj [1-2]", "  1 another description: record/experts.json"];
    assert_eq!(groups, expected, "the converter's record is of another size: {report}");
    assert!(report.contains("part text: another recorded hash") && report.contains("part mtp: the same recorded hash"), "{report}");
}

/// What the command refuses: a layer the model does not have, a changed
/// layer whose weights are not on disk, a source record that does not list
/// the shard; the oracle counts the records whose weights are not there, and
/// a record that is not the rule's is counted and told where.
#[test]
fn the_reencode_refuses_by_name_and_the_oracle_counts_what_it_cannot_hold() {
    let abliterated = Abliterated::new("nvfp4-reencode-refused");
    let err = abliterated.reencode("a", &["--layers", "4"]).unwrap_err();
    assert!(err.contains("layer 4 is not one of the model's 4"), "{err}");
    let err = abliterated.reencode("a", &["--layers", "2-x"]).unwrap_err();
    assert!(err.contains("--layers takes numbers and ranges"), "{err}");

    // A record of the NVFP4 file that is not the rule's: the oracle finds it.
    let changed = abliterated.trellis.path("changed.ignis");
    std::fs::copy(&abliterated.standard, &changed).unwrap();
    let reader = Reader::open(&changed).unwrap();
    let at = reader.payload(&flash_next::expert_name(3, 1, Projection::Down)).unwrap().absolute_offset as usize;
    drop(reader);
    let mut bytes = std::fs::read(&changed).unwrap();
    bytes[at + 100] ^= 0x01;
    std::fs::write(&changed, bytes).unwrap();
    let s = |path: &Path| path.to_str().unwrap().to_owned();
    let (checkpoint_dir, work) = (abliterated.trellis.path("abliterated"), abliterated.trellis.path("b"));
    let args = ["reencode", "--nvfp4", &s(&changed), "--checkpoint", &s(&checkpoint_dir), "--work", &s(&work), "--layers", "1-2", "--oracle"];
    abliterated.trellis.experts(&args).unwrap();
    let record: serde_json::Value = serde_json::from_slice(&std::fs::read(work.join("converter.json")).unwrap()).unwrap();
    let oracle = &record["oracle"];
    assert_eq!((oracle["records"].as_u64(), oracle["codes_rule_under_own_block_scales"].as_u64(), oracle["records_identical"].as_u64()), (Some(24), Some(23), Some(23)));
    assert_eq!(oracle["records_identical_on_published_scales"], 23);
    assert_eq!(oracle["code_elements_differing"], 1);
    let first = oracle["first_difference"].as_str().unwrap();
    assert!(first.starts_with("layers.3.mlp.experts.1.down_proj: element (1, 72)"), "{first}");

    // The second shard (layers 2 and 3) gone: layer 2's down is needed, and
    // the oracle counts the eight records whose weights it held.
    std::fs::remove_file(checkpoint_dir.join("model-00002-of-00002.safetensors")).unwrap();
    let err = abliterated.reencode("c", &["--layers", "1-2"]).unwrap_err();
    assert!(err.contains("layers.2.mlp.experts.down_proj is in model-00002-of-00002.safetensors, which is not in"), "{err}");
    abliterated.reencode("c", &["--layers", "1", "--oracle"]).unwrap();
    let record: serde_json::Value = serde_json::from_slice(&std::fs::read(abliterated.trellis.path("c").join("converter.json")).unwrap()).unwrap();
    assert_eq!((record["oracle"]["records"].as_u64(), record["oracle"]["records_not_on_disk"].as_u64()), (Some(12), Some(16)));
    assert_eq!(record["source"]["shards"].as_object().unwrap().keys().collect::<Vec<_>>(), ["model-00001-of-00002.safetensors"]);

    // A source record that does not list the shard read.
    let source = abliterated.trellis.path("source.json");
    std::fs::write(&source, r#"{"repository": "r", "revision": "v", "files": {}}"#).unwrap();
    let err = abliterated.reencode("d", &["--layers", "1", "--source", &s(&source)]).unwrap_err();
    assert!(err.contains("source.json does not list model-00001-of-00002.safetensors"), "{err}");
}

/// `--scales published`, record by record, on a file whose block scales are
/// not the maxima's: a changed record keeps the published record's weight
/// scale, divisor and block scales, its codes rounded again from the
/// abliterated weights, where that gives no larger squared weight error than
/// the maxima rule, and is the maxima rule's otherwise. Expert 0's small
/// change keeps the published scales; expert 1's group grown past the record's
/// range (its weight scale caps it at the base's largest weight) falls to the
/// maxima. On weights the abliteration did not change (layers 0 and 3) the
/// record is the published one byte for byte. converter.json and each layer
/// count the ways; a layer done on the other scales is written again.
#[test]
fn the_published_scales_are_kept_where_they_fit_the_changed_weights_no_worse_than_the_maxima() {
    let abliterated = Abliterated::swept("nvfp4-reencode-published");
    let geometry = &abliterated.geometry;
    let said = abliterated.reencode("kept", &["--layers", "0-3", "--scales", "published", "--oracle"]).unwrap();
    let standard = Reader::open(&abliterated.standard).unwrap();
    let work = abliterated.trellis.path("kept");
    let [gate_up, down] = Projection::ALL.map(|p| nvfp4::record_bytes(geometry, p).unwrap() as usize);
    let record_of = |layer: usize, expert: u64| {
        let bin = std::fs::read(nvfp4::convert::layer_dir(&work, layer).join("experts.bin")).unwrap();
        let at = expert as usize * (gate_up + down) + gate_up;
        bin[at..at + down].to_vec()
    };
    let [rows, columns] = geometry.projection_shape(Projection::Down);
    let mut kept_count = 0;
    for layer in 0..geometry.layers {
        for expert in 0..geometry.experts {
            let theirs = standard.payload(&flash_next::expert_name(layer, expert, Projection::Down)).unwrap().data;
            let ours = record_of(layer, expert);
            let weights = Abliterated::expert(geometry, layer, Projection::Down, expert, true);
            let maxima = quantize(&weights, rows, columns).unwrap();
            if !CHANGED.contains(&layer) {
                assert!(ours == theirs, "layer {layer} expert {expert}: unchanged weights on the published scales are the published record");
                assert_ne!(ours, nvfp4::encode(&maxima).unwrap(), "layer {layer} expert {expert}: the published block scales are not the maxima's");
                kept_count += 1;
                continue;
            }
            let published = nvfp4::decode(theirs, [rows, columns]).unwrap();
            let kept = quantize_on(&weights, &published).unwrap();
            assert_eq!(kept.codes, quantize_with(&weights, rows, columns, &published.scales, published.scale).unwrap().codes);
            assert_eq!((kept.scale.to_bits(), kept.divisor.to_bits(), &kept.scales), (published.scale.to_bits(), published.divisor.to_bits(), &published.scales));
            let (on_kept, on_maxima) = (squared_error(&weights, &kept), squared_error(&weights, &maxima));
            let chosen = if on_kept <= on_maxima { &kept } else { &maxima };
            assert_eq!(ours, nvfp4::encode(chosen).unwrap(), "layer {layer} expert {expert}");
            kept_count += usize::from(on_kept <= on_maxima);
            match expert {
                0 => assert!(on_kept < on_maxima, "layer {layer}: a small change keeps the published scales: {on_kept} {on_maxima}"),
                1 => {
                    let range = 6.0 * 448.0 * published.scale;
                    assert!(weights.iter().any(|&w| f32::from_bits(u32::from(w) << 16).abs() > range), "the group grew past the record's range");
                    assert!(on_kept > on_maxima, "layer {layer}: a group past the record's range falls to the maxima: {on_kept} {on_maxima}");
                }
                _ => {}
            }
        }
    }
    let record: serde_json::Value = serde_json::from_slice(&std::fs::read(work.join("converter.json")).unwrap()).unwrap();
    let reencoded = &record["reencoded"];
    assert_eq!((reencoded["scales"].as_str(), reencoded["records"].as_u64()), (Some("published"), Some(16)));
    let ways = (reencoded["ways"]["on_published_scales"].as_u64().unwrap(), reencoded["ways"]["on_maxima"].as_u64().unwrap());
    assert_eq!(ways, (kept_count as u64, 16 - kept_count as u64));
    assert!(said.contains(&format!("re-encoded 16 records ({} on the published scales, {} by the maxima)", ways.0, ways.1)), "{said}");
    assert_eq!(reencoded["criterion"], nvfp4::reencode::CRITERION);
    assert!(reencoded["rule"].as_str().unwrap().starts_with("on the published record's scales, code = "));
    assert_eq!((record["oracle"]["records"].as_u64(), record["oracle"]["records_identical_on_published_scales"].as_u64()), (Some(16), Some(16)));
    let layer: serde_json::Value = serde_json::from_slice(&std::fs::read(nvfp4::convert::layer_dir(&work, 1).join("reencode.json")).unwrap()).unwrap();
    assert_eq!(layer["scales"], "published");
    let in_layer = layer["ways"]["on_published_scales"].as_u64().unwrap() + layer["ways"]["on_maxima"].as_u64().unwrap();
    assert_eq!(in_layer, 4);

    // The same tree asked on the maxima: the re-encoded layers are written
    // again, every record the maxima's.
    abliterated.reencode("kept", &["--layers", "0-3", "--oracle"]).unwrap();
    let weights = Abliterated::expert(geometry, 1, Projection::Down, 0, true);
    assert_eq!(record_of(1, 0), nvfp4::encode(&quantize(&weights, rows, columns).unwrap()).unwrap());
    let record: serde_json::Value = serde_json::from_slice(&std::fs::read(work.join("converter.json")).unwrap()).unwrap();
    assert_eq!(record["reencoded"]["ways"], serde_json::json!({"on_published_scales": 0, "on_maxima": 16}));
    assert!(record["reencoded"]["criterion"].is_null());
    let err = abliterated.reencode("kept", &["--layers", "1", "--scales", "kept"]).unwrap_err();
    assert!(err.contains("--scales takes maxima or published: kept"), "{err}");
}

/// GitHub #963's criterion on the layout: encoding the dequantized values of
/// a record in the published checkpoint's layout, under its own block scales
/// and weight scale, gives back its codes, but for two cases: a negative code
/// of zero (code 8) dequantizes to -0.0, which is not below zero, so it comes
/// back code 0; and a group whose block scale is zero dequantizes to zeros,
/// whose codes are 0 whatever the record's were. A record the rule made from
/// BF16 weights comes back whole from its dequantized values, scales and all,
/// but for its codes 8.
#[test]
fn encoding_a_records_dequantized_values_gives_it_back_but_its_negative_zeros() {
    let dir = Scratch(std::env::temp_dir().join(format!("ignis-nvfp4-dequantized-{}", std::process::id())));
    let geometry = checkpoint::reduced_geometry();
    checkpoint::write(&dir.0, &geometry, &serde_json::json!({})).unwrap();
    let mut published = nvfp4::checkpoint::Checkpoint::open(&dir.0, &geometry).unwrap();
    let dequantized = |words: &nvfp4::Words| -> Vec<u16> {
        (0..words.rows).flat_map(|r| (0..words.columns).map(move |c| (r, c))).map(|(r, c)| words.dequantized(r, c)).collect()
    };
    let nibbles = |codes: &[u8]| codes.iter().flat_map(|b| [b & 15, b >> 4]).collect::<Vec<u8>>();
    let (mut eights, mut unscaled, mut records) = (0usize, 0usize, 0usize);
    for layer in 0..geometry.layers {
        for expert in 0..geometry.experts {
            for words in published.expert(layer, expert).unwrap() {
                let again = quantize_with(&dequantized(&words), words.rows, words.columns, &words.scales, words.scale).unwrap();
                let pairs = nibbles(&again.codes).into_iter().zip(nibbles(&words.codes));
                for (at, (ours, theirs)) in pairs.enumerate() {
                    if words.scales[at / 16] == 0 {
                        assert_eq!(ours, 0, "element {at}: its group's block scale is zero");
                        unscaled += 1;
                    } else if theirs == 8 {
                        assert_eq!(ours, 0, "element {at}: a negative zero");
                        eights += 1;
                    } else {
                        assert_eq!(ours, theirs, "element {at}");
                    }
                }
                records += 1;
            }
        }
    }
    assert_eq!(records, 32);
    assert!(eights > 1000 && unscaled > 100, "{eights} {unscaled}");

    for projection in Projection::ALL {
        let [rows, columns] = geometry.projection_shape(projection);
        let weights = Abliterated::expert(&geometry, 1, projection, 2, false);
        let words = quantize(&weights, rows, columns).unwrap();
        let again = quantize(&dequantized(&words), rows, columns).unwrap();
        assert_eq!((again.scale, again.divisor, &again.scales), (words.scale, words.divisor, &words.scales), "{projection:?}");
        let fixed: Vec<u8> = words.codes.iter().map(|&b| (if b & 15 == 8 { 0 } else { b & 15 }) | (if b >> 4 == 8 { 0 } else { b & 0xF0 })).collect();
        assert_eq!(again.codes, fixed, "{projection:?}");
        assert!(words.codes != fixed, "{projection:?}: the weights have negatives that round to zero");
    }
}
