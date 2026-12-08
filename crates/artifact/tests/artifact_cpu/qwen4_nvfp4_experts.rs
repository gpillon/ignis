//! Qwen4-35B-A3B's routed experts in NVFP4 (GitHub #845) on CI: the reduced
//! Qwen4 of `qwen4_converter_fixture`, repacked as a `.ignis` with its trellis
//! MTP head, is the trellis file; a reduced checkpoint in the published NVFP4
//! layout is converted, packed into its place through the command, and the
//! file binds with its experts in NVFP4 and its head's in trellis. The
//! reduced DFlash2 drafter of `qwen4_dflash2`, added beside the trellis file,
//! is carried into the NVFP4 file as its own part (GitHub #851).

use std::path::{Path, PathBuf};
use std::process::Command;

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
