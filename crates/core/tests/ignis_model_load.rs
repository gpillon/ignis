//! A model kept as `.ignis` (GitHub #809) loads as its `.ninfer` does: on the
//! reduced Flash-Next fixture, in one file, in a file for each part and in
//! pieces, what reads the weights itself by offset -- the expert pool's fill,
//! a resident load's stream, the pinned records, the n-gram table -- gets the
//! same bytes, whichever file of the model it is given.

use std::path::{Path, PathBuf};

use ignis_artifact::flash_next::{self, fixture, mtp, vision, FlashNextGeometry};
use ignis_artifact::ignis::pack::Layout;
use ignis_artifact::{materialize, CpuDevice, Device, Reader, VisionResidency};
use ignis_core::compute::{ModelConfig, ModelFamily};
use ignis_core::flash_next_vision::{Companion, CompanionRefused};
use ignis_core::ngram_table::{NgramTable, NgramTableOptions};
use ignis_core::residency::load::{
    catalog, fill_expert_pool, pool_layout, recorded_traffic, stream_expert_layers, stream_pinned_records,
};

/// Each file of the fixture model, in each of the three layouts.
fn files(artifact: &fixture::FixtureArtifact) -> Vec<PathBuf> {
    let layouts = [("one", Layout::One), ("parts", Layout::Parts), ("pieces", Layout::Pieces { bytes: 4 << 20 })];
    let mut files = Vec::new();
    for (name, layout) in layouts {
        let first = artifact.as_ignis(name, layout).expect("repack");
        for entry in std::fs::read_dir(first.parent().unwrap()).unwrap() {
            files.push(entry.unwrap().path());
        }
    }
    files
}

/// What the loaders that read by offset get from the artifact at `path`: the
/// expert pool, the layers of a resident load, the records of two pinned
/// projections, and the n-gram rows of a prompt.
fn loaded(path: &Path) -> (Vec<u8>, Vec<(usize, Vec<u8>)>, Vec<u8>, Vec<u8>) {
    let reader = Reader::open(path).expect("open");
    let geometry = FlashNextGeometry::of(&reader).expect("the dimensions are the model's own");
    let bound = flash_next::bind(&reader, &geometry).expect("bind");
    let index = &bound.experts;
    let mut pool = vec![0u8; pool_layout(index).bytes as usize];
    fill_expert_pool(path, index, &mut pool).expect("fill");

    let mut layers = Vec::new();
    stream_expert_layers(path, index, |layer| {
        layers.push((layer.layer, layer.bytes));
        Ok(())
    })
    .expect("stream");
    layers.sort();

    let mut pinned = vec![false; index.layers() * index.experts_per_layer() * 2];
    pinned[1] = true;
    *pinned.last_mut().unwrap() = true;
    let mut records = Vec::new();
    stream_pinned_records(path, index, &pinned, |layer| {
        records.extend(layer.bytes);
        Ok(())
    })
    .expect("pinned");
    records.sort();

    let config = ModelConfig::flash_next_from(ModelFamily::FlashNext, &geometry);
    let options = NgramTableOptions::default();
    let table = NgramTable::from_artifact(path, &reader, &bound, config.ngram.expect("a table"), options).expect("table");
    let prompt = [5, 9, 200, 31, 5, 9, 77];
    let mut rows = vec![0u8; prompt.len() * table.token_bytes()];
    table.stage(&mut table.new_context(), &prompt, &mut rows).expect("stage");
    (pool, layers, records, rows)
}

#[test]
fn what_is_read_by_offset_is_the_ninfers_from_every_file_of_the_model() {
    let artifact = fixture::build("ignis-load").expect("fixture artifact");
    let expected = loaded(&artifact.path);
    let files = files(&artifact);
    assert!(files.len() >= 1 + 4 + 2, "{files:?}");
    for file in files {
        assert!(loaded(&file) == expected, "{}", file.display());
    }
}

/// What a load places, its weights on the device and its resources in host
/// memory, is the `.ninfer`'s byte for byte, read from several files at once;
/// the MTP head and the vision encoder are in the files and in no plan.
#[test]
fn a_load_places_the_ninfers_bytes_and_nothing_of_a_part_that_is_off() {
    let artifact = fixture::build("ignis-load-device").expect("fixture artifact");
    let placed = |path: &Path| {
        let reader = Reader::open(path).unwrap();
        let plan = flash_next::bind(&reader, &FlashNextGeometry::of(&reader).unwrap()).unwrap().plan;
        let names: Vec<_> = plan.device_objects.iter().map(|o| reader.objects()[o.handle.index].name().to_owned()).collect();
        assert!(!names.iter().any(|name| name.starts_with("mtp") || name.starts_with("vision")), "{names:?}");
        let mut device = CpuDevice::new();
        let mut model = materialize(&reader, &plan, &mut device, None).unwrap();
        let arena = model.arena().expect("it places weights");
        let mut bytes = vec![0u8; plan.device_capacity_bytes as usize];
        device.copy_d2h(arena, 0, &mut bytes).unwrap();
        let resources: Vec<Vec<u8>> = plan.host_objects.iter().map(|o| model.take_resource_bytes(o.handle).unwrap()).collect();
        (names, bytes, resources)
    };
    let expected = placed(&artifact.path);
    assert!(expected.1.iter().any(|&byte| byte != 0));
    for file in files(&artifact) {
        assert!(placed(&file) == expected, "{}", file.display());
    }
}

/// The MTP head and the vision encoder are parts of the model's own file: each
/// binds when it is asked for, placing what its companion container's bind
/// places, and the model bound without them takes no VRAM for them.
#[test]
fn a_part_binds_when_it_is_asked_for_and_is_refused_by_name_when_the_model_has_none() {
    let artifact = fixture::build("ignis-load-parts").expect("fixture artifact");
    let ninfer = Reader::open(&artifact.path).unwrap();
    let geometry = FlashNextGeometry::of(&ninfer).unwrap();
    let ignis = artifact.as_ignis("one", Layout::One).unwrap();
    let main = Reader::open(&ignis).unwrap();
    let alone = |reader: &Reader| flash_next::bind(reader, &geometry).unwrap().plan.device_capacity_bytes;
    assert_eq!(alone(&main), alone(&ninfer));

    let head = |path: &Path, reader: &Reader| {
        let (head, plan) = mtp::open(path, reader, &geometry).unwrap();
        let bytes: Vec<Vec<u8>> = plan.experts.iter().map(|e| head.payload_at(&head.objects()[e.handle.index]).unwrap().data.to_vec()).collect();
        (plan.plan.device_capacity_bytes, bytes)
    };
    // The companion's own name, beside the main container, is the one a load reads.
    let beside = artifact.path.with_file_name(ignis_artifact::packer::MTP_ARTIFACT_FILE_NAME);
    let packed = artifact.tree.mtp_artifact_path();
    std::fs::copy(&packed, &beside).unwrap();
    std::fs::copy(ignis_artifact::packer::sidecar_path(&packed), ignis_artifact::packer::sidecar_path(&beside)).unwrap();
    assert_eq!(head(&ignis, &main), head(&artifact.path, &ninfer));

    // The fixture's encoder writes rows of its own width.
    let hidden = vision::fixture_geometry().out_hidden;
    let own = vision::Companion::of(&main.identity().model_id).unwrap();
    let tower = |path: &Path, reader: &Reader| {
        let companion = Companion::open(path, reader, hidden).unwrap();
        let plan = vision::bind(companion.reader(), &own, &vision::fixture_geometry(), VisionResidency::Device).unwrap().plan;
        let bytes: Vec<Vec<u8>> = companion.reader().objects().iter().map(|o| companion.reader().payload_at(o).unwrap().data.to_vec()).collect();
        (companion.width(), plan.device_capacity_bytes, bytes)
    };
    assert_eq!(tower(&ignis, &main), tower(&artifact.path, &ninfer));

    // A model whose file has neither part.
    let options = ignis_artifact::ignis::pack::Repack {
        main: artifact.path.clone(),
        companions: Vec::new(),
        smallest_card_gb: 32,
        version: 1,
        date: "2026-12-04".into(),
    };
    let plain = ignis_artifact::ignis::pack::repack(&options, &ignis.with_file_name("plain.ignis"), Layout::One, &mut |_| {}).unwrap();
    let reader = Reader::open(&plain).unwrap();
    let refused = mtp::open(&plain, &reader, &geometry).err().unwrap().to_string();
    assert!(refused.contains("has no mtp part"), "{refused}");
    let refused = Companion::open(&plain, &reader, hidden).err().unwrap();
    assert!(matches!(refused, CompanionRefused::NoPart { .. }) && refused.to_string().contains("plain.ignis"), "{refused}");
}

/// A model whose MTP head and vision encoder were never downloaded loads as the
/// whole one does; each is refused by its file's name when it is asked for.
#[test]
fn a_part_kept_in_a_file_of_its_own_is_needed_only_when_it_is_on() {
    let artifact = fixture::build("ignis-load-text").expect("fixture artifact");
    let expected = loaded(&artifact.path);
    let first = artifact.as_ignis("text", Layout::Parts).unwrap();
    for part in ["mtp", "vision"] {
        std::fs::remove_file(first.with_file_name(format!("text.{part}.ignis"))).unwrap();
    }
    for file in [&first, &first.with_file_name("text.ngram.ignis")] {
        assert!(loaded(file) == expected, "{}", file.display());
    }

    let main = Reader::open(&first).unwrap();
    let geometry = FlashNextGeometry::of(&main).unwrap();
    let refused = mtp::open(&first, &main, &geometry).err().expect("no head").to_string();
    assert!(refused.contains("text.mtp.ignis") && refused.contains("is missing"), "{refused}");
    let refused = Companion::open(&first, &main, vision::fixture_geometry().out_hidden).err().expect("no encoder");
    assert!(matches!(refused, CompanionRefused::NoPart { .. }), "{refused:?}");
    let refused = refused.to_string();
    assert!(refused.contains("text.vision.ignis") && refused.contains("--vision-enabled false"), "{refused}");
}

/// The experts' calibration traffic comes from the model's own file, and one
/// recorded for other experts is refused: it would split the cache wrongly.
#[test]
fn the_calibration_traffic_is_the_files_own_and_another_models_is_refused() {
    let artifact = fixture::build("ignis-load-traffic").expect("fixture artifact");
    let reader = Reader::open(&artifact.path).unwrap();
    let experts = catalog(&flash_next::bind(&reader, &FlashNextGeometry::fixture()).unwrap().experts).unwrap();
    let traffic = |name: &str, per_layer: usize| {
        let sidecar = ignis_artifact::packer::sidecar_path(&artifact.path);
        let mut record: serde_json::Value = serde_json::from_slice(&std::fs::read(&sidecar).unwrap()).unwrap();
        let layers: Vec<_> = (0..usize::from(experts.layers()))
            .map(|layer| serde_json::json!({"layer": layer, "counts": (0..per_layer).map(|e| 10 * layer + e).collect::<Vec<_>>()}))
            .collect();
        record["expert_traffic"] = serde_json::json!({ "layers": layers });
        std::fs::write(&sidecar, record.to_string()).unwrap();
        recorded_traffic(&Reader::open(&artifact.as_ignis(name, Layout::Parts).unwrap()).unwrap(), &experts)
    };
    let own = traffic("own", usize::from(experts.experts())).unwrap().expect("recorded");
    assert_eq!((own.len(), own[0], own[usize::from(experts.experts())]), (usize::from(experts.layers() * experts.experts()), 0, 10));
    let refused = traffic("other", usize::from(experts.experts()) + 1).unwrap_err();
    assert!(refused.contains("and the model has"), "{refused}");
}

/// GitHub #827: Qwen4-35B-A3B's vision tower is the part `vision` of its
/// `.ignis` file: a load with vision on opens it there, held to the model and
/// its width, and a file of the model without the part is refused by its name.
#[test]
fn qwen4_35b_a3bs_vision_tower_is_the_vision_part_of_its_ignis_file() {
    let work = Path::new(env!("CARGO_MANIFEST_DIR")).join("../artifact/tests/fixtures/qwen4_35b_a3b_work");
    let dir = std::env::temp_dir().join(format!("ignis-qwen4-vision-part-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let config = serde_json::from_slice(&std::fs::read(work.join("frontend/config.json")).unwrap()).unwrap();
    let geometry = FlashNextGeometry::from_config(&config, 512).unwrap();
    let main = dir.join("reduced-v2.ninfer");
    let options = ignis_artifact::packer::PackOptions::qwen4_35b_a3b(work, main.clone(), geometry);
    let options = ignis_artifact::packer::PackOptions {
        keep_work: true,
        accept_status: vec!["fixture".into()],
        header_bytes: 1 << 20,
        ..options
    };
    ignis_artifact::packer::pack(&options, &mut |_| {}).unwrap();
    let hidden = FlashNextGeometry::of(&Reader::open(&main).unwrap()).unwrap().hidden;
    let tower = fixture::vision_companion_beside(&main, hidden).unwrap();
    let repack = |name: &str, companions: Vec<(String, PathBuf)>| {
        let options = ignis_artifact::ignis::pack::Repack { main: main.clone(), companions, smallest_card_gb: 32, version: 1, date: "2026-12-05".into() };
        ignis_artifact::ignis::pack::repack(&options, &dir.join(name), Layout::One, &mut |_| {}).unwrap()
    };

    let with = repack("with.ignis", vec![("vision".into(), tower)]);
    let reader = Reader::open(&with).unwrap();
    assert_eq!(reader.identity().model_id, "qwen4-35b-a3b");
    let companion = Companion::open(&with, &reader, hidden).unwrap_or_else(|refused| panic!("{refused}"));
    assert_eq!(companion.width().hidden(), hidden);
    assert_eq!(companion.reader().identity().model_id, "qwen4-35b-a3b-vision");
    // The fixture's tower, at the model's width.
    let own = vision::Companion::of("qwen4-35b-a3b").unwrap();
    let tower = ignis_artifact::nvfp4_27b::VisionTower { out_hidden: hidden, ..vision::fixture_geometry() };
    let plan = vision::bind(companion.reader(), &own, &tower, VisionResidency::Host).expect("the part binds");
    assert_eq!(plan.handles.len(), 333);

    let without = repack("plain.ignis", Vec::new());
    let reader = Reader::open(&without).unwrap();
    let refused = Companion::open(&without, &reader, hidden).err().expect("no tower");
    assert!(matches!(refused, CompanionRefused::NoPart { .. }) && refused.to_string().contains("plain.ignis"), "{refused}");
    let _ = std::fs::remove_dir_all(&dir);
}
