//! The `.ignis` container (GitHub #809, `docs/formats/ignis-file.md`), on the
//! reduced Flash-Next fixture: a `.ninfer` main container repacked with its
//! MTP head and vision companions, opened by the same [`Reader`].

use std::path::{Path, PathBuf};
use std::process::Command;

use ignis_artifact::flash_next::fixture::{self, FixtureArtifact};
use ignis_artifact::ignis::expert_traffic;
use ignis_artifact::ignis::pack::{add, repack, repack_carrying, replace, rewrite, set_metadata, verify, Add, Layout, Repack, Replace};
use ignis_artifact::{Object, Reader};
use serde_json::{json, Value};

/// The fixture model as `.ninfer` files -- its main container, its MTP head's
/// and its vision companion -- and a folder of its own for `.ignis` files.
struct Model {
    main: FixtureArtifact,
    mtp: PathBuf,
    vision: PathBuf,
    out: PathBuf,
}

impl Model {
    fn new(tag: &str) -> Self {
        let main = fixture::build(tag).unwrap();
        let vision = main.with_vision_companion().unwrap();
        main.tree.write_mtp(&main.path).unwrap();
        ignis_artifact::packer::pack(&main.tree.mtp_pack_options(main.path.clone()), &mut |_| {}).unwrap();
        let out = main.path.with_file_name("ignis");
        std::fs::create_dir_all(&out).unwrap();
        Self { mtp: main.tree.mtp_artifact_path(), vision, out, main }
    }

    /// The model repacked as `name`, in `layout`. Returns its first file.
    fn repacked(&self, name: &str, layout: Layout) -> PathBuf {
        self.repacked_with(name, layout, &["mtp", "vision"])
    }

    /// [`Model::repacked`] with the companions `parts` names alone.
    fn repacked_with(&self, name: &str, layout: Layout, parts: &[&str]) -> PathBuf {
        self.try_repacked(name, layout, parts).unwrap()
    }

    fn try_repacked(&self, name: &str, layout: Layout, parts: &[&str]) -> Result<PathBuf, ignis_artifact::ArtifactError> {
        let companions = [("mtp", &self.mtp), ("vision", &self.vision)];
        let options = Repack {
            main: self.main.path.clone(),
            companions: companions.iter().filter(|(part, _)| parts.contains(part)).map(|(part, path)| (part.to_string(), path.to_path_buf())).collect(),
            smallest_card_gb: 32,
            version: 1,
            date: "2026-12-04".into(),
        };
        repack(&options, &self.out.join(name), layout, &mut |_| {})
    }
}

/// What a bind reads of every object: its name, its description and its bytes.
fn contents(reader: &Reader) -> Vec<(String, String, Vec<u8>)> {
    reader
        .objects()
        .iter()
        .map(|object| {
            let shape = match object {
                Object::Tensor(t) => format!("{} {} {:?}", t.format.name(), t.layout.name(), t.shape),
                Object::Resource(r) => r.encoding.name().to_owned(),
            };
            (object.name().to_owned(), shape, reader.payload_at(object).unwrap().data.to_vec())
        })
        .collect()
}

fn open(path: &Path) -> Reader {
    Reader::open(path).unwrap()
}

#[test]
fn a_model_repacked_as_one_file_holds_the_objects_of_its_ninfer_files() {
    let model = Model::new("ignis-one");
    let file = open(&model.repacked("model.ignis", Layout::One));

    assert_eq!(file.identity(), open(&model.main.path).identity());
    assert_eq!(contents(&file), contents(&open(&model.main.path)));
    for (part, companion) in [("mtp", &model.mtp), ("vision", &model.vision)] {
        let part = file.part(part).unwrap();
        assert_eq!(part.identity(), open(companion).identity());
        assert_eq!(contents(&part), contents(&open(companion)));
    }
}

/// A part loaded on its own, and the model's own parts, all of `reader`'s.
fn everything(reader: &Reader) -> Vec<Vec<(String, String, Vec<u8>)>> {
    vec![contents(reader), contents(&reader.part("mtp").unwrap()), contents(&reader.part("vision").unwrap())]
}

/// The `.ignis` files in `dir`, by name.
fn files_in(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> =
        std::fs::read_dir(dir).unwrap().map(|entry| entry.unwrap().file_name().into_string().unwrap()).collect();
    names.sort();
    names
}

/// The pieces of the fixture model cut at 4 MiB, in a folder of their own.
fn pieces(model: &Model) -> PathBuf {
    let dir = model.out.join("pieces");
    std::fs::create_dir(&dir).unwrap();
    let one = model.repacked("whole.ignis", Layout::One);
    rewrite(&one, &dir.join("model.ignis"), Layout::Pieces { bytes: 4 << 20 }, &mut |_| {}).unwrap();
    dir
}

#[test]
fn a_model_is_the_same_from_one_file_from_its_parts_and_from_whichever_piece_is_given() {
    let model = Model::new("ignis-layouts");
    let one = open(&model.repacked("one.ignis", Layout::One));
    let (objects, hash) = (everything(&one), one.content_hash());

    let parts = open(&model.repacked("parts.ignis", Layout::Parts));
    assert_eq!(files_in(&model.out), ["one.ignis", "parts.ignis", "parts.mtp.ignis", "parts.ngram.ignis", "parts.vision.ignis"]);
    assert_eq!((everything(&parts), parts.content_hash()), (objects.clone(), hash));

    let dir = pieces(&model);
    let names = files_in(&dir);
    assert!(names.len() > 1 && names[0] == format!("model-00001-of-{:05}.ignis", names.len()), "{names:?}");
    for name in &names {
        let path = dir.join(name);
        assert!(std::fs::metadata(&path).unwrap().len() <= 4 << 20, "{name}");
        let reader = open(&path);
        assert_eq!((everything(&reader), reader.content_hash()), (objects.clone(), hash), "from {name}");
    }

    // And joined again: the file it was cut from, byte for byte.
    let joined = rewrite(&dir.join(&names[1]), &dir.join("whole.ignis"), Layout::One, &mut |_| {}).unwrap();
    assert!(std::fs::read(joined).unwrap() == std::fs::read(model.out.join("whole.ignis")).unwrap());
}

/// What `Reader::open` refuses the file at `path` with.
fn refusal(path: &Path) -> String {
    Reader::open(path).err().expect("it is refused").to_string()
}

/// Change the card (`"card"`) or the index (`"index"`) of the `.ignis` file at
/// `path`, as `docs/formats/ignis-file.md` lays its header out.
fn edit(path: &Path, what: &str, change: impl FnOnce(&mut Value)) {
    let mut file = std::fs::read(path).unwrap();
    let word = |at: usize| u64::from_le_bytes(file[at..at + 8].try_into().unwrap()) as usize;
    let card_bytes = u32::from_le_bytes(file[12..16].try_into().unwrap()) as usize;
    let (index_bytes, payload) = (word(16), word(24));
    let mut card: Value = serde_json::from_slice(&file[32..32 + card_bytes]).unwrap();
    let mut index: Value = match index_bytes {
        0 => Value::Null,
        _ => serde_json::from_slice(&file[32 + card_bytes..32 + card_bytes + index_bytes]).unwrap(),
    };
    change(if what == "card" { &mut card } else { &mut index });
    let card = card.to_string();
    let index = if index_bytes == 0 { String::new() } else { index.to_string() };
    let mut header = file[..12].to_vec();
    header.extend((card.len() as u32).to_le_bytes());
    header.extend((index.len() as u64).to_le_bytes());
    header.extend((payload as u64).to_le_bytes());
    header.extend(card.as_bytes());
    header.extend(index.as_bytes());
    header.resize(payload, 0);
    file[..payload].copy_from_slice(&header);
    std::fs::write(path, file).unwrap();
}

#[test]
fn a_missing_an_incomplete_and_a_foreign_piece_are_refused_by_name() {
    let model = Model::new("ignis-pieces");
    let dir = pieces(&model);
    let names = files_in(&dir);
    let (first, last) = (dir.join(&names[0]), dir.join(&names[names.len() - 1]));
    let away = dir.join("away");

    for (missing, given) in [(&last, &first), (&first, &last)] {
        std::fs::rename(missing, &away).unwrap();
        let name = missing.file_name().unwrap().to_str().unwrap();
        let message = refusal(given);
        assert!(message.contains(name) && message.contains("is missing"), "{message}");
        std::fs::rename(&away, missing).unwrap();
    }

    let bytes = std::fs::read(&last).unwrap();
    for keep in [bytes.len() - 1, 100] {
        std::fs::write(&last, &bytes[..keep]).unwrap();
        let message = refusal(&first);
        assert!(message.contains(&names[names.len() - 1]) && message.contains("is incomplete"), "{keep}: {message}");
    }
    std::fs::write(&last, &bytes).unwrap();

    // Another model's piece under this one's name.
    edit(&last, "card", |card| card["model"]["weights_id"] = json!("another"));
    let message = refusal(&first);
    assert!(message.contains(&names[names.len() - 1]) && message.contains("belongs to another model"), "{message}");
    std::fs::write(&last, &bytes).unwrap();

    // A piece in another's place.
    std::fs::copy(&first, &last).unwrap();
    let message = refusal(&first);
    assert!(message.contains("it says it is piece 1"), "{message}");
}

#[test]
fn a_file_may_be_missing_while_no_part_it_holds_is_asked_for() {
    let model = Model::new("ignis-absent");
    let first = model.repacked("model.ignis", Layout::Parts);
    let whole = open(&first);
    let (own, vision, hash) = (contents(&whole), contents(&whole.part("vision").unwrap()), whole.content_hash());
    drop(whole);
    std::fs::remove_file(model.out.join("model.mtp.ignis")).unwrap();
    let names_it = |message: String| assert!(message.contains("model.mtp.ignis") && message.contains("is missing"), "{message}");

    let reader = open(&model.out.join("model.vision.ignis"));
    assert_eq!((contents(&reader), contents(&reader.part("vision").unwrap()), reader.content_hash()), (own, vision, hash));
    names_it(reader.part("mtp").err().expect("it is not there").to_string());
    drop(reader);

    // The check reads what is there, and says what is not; a join needs it all.
    let mut said = Vec::new();
    assert_eq!(verify(&first, &mut |line| said.push(line.to_owned())).unwrap(), Vec::<String>::new());
    names_it(said.into_iter().find(|line| line.starts_with("mtp: ")).unwrap());
    names_it(rewrite(&first, &model.out.join("joined.ignis"), Layout::One, &mut |_| {}).unwrap_err().to_string());

    // A part of the model's own is in every load.
    std::fs::remove_file(model.out.join("model.ngram.ignis")).unwrap();
    let message = refusal(&first);
    assert!(message.contains("model.ngram.ignis") && message.contains("is missing"), "{message}");
}

#[test]
fn what_a_load_needs_is_refused_by_name_and_what_ignis_does_not_know_is_ignored() {
    let model = Model::new("ignis-metadata");
    let path = model.repacked("model.ignis", Layout::One);
    let original = std::fs::read(&path).unwrap();
    let refused = |what: &str, change: fn(&mut Value), named: &str| {
        std::fs::write(&path, &original).unwrap();
        edit(&path, what, change);
        let message = refusal(&path);
        assert!(message.contains(named), "{named} in {message}");
    };
    refused("index", |index| index["requires"] = json!(["zstd-objects"]), "zstd-objects");
    refused("index", |index| index["requires"] = json!("zstd-objects"), "requires is no list");
    refused("index", |index| drop(index["metadata"].as_object_mut().unwrap().remove("smallest_card_gb")), "smallest_card_gb");
    refused("card", |card| drop(card["model"].as_object_mut().unwrap().remove("model_id")), "model_id");
    // A path, as Windows and Linux spell one.
    refused("card", |card| card["files"][0]["name"] = json!("../model.ignis"), "not beside it");
    refused("card", |card| card["files"][0]["name"] = json!("sub\\model.ignis"), "not beside it");
    refused("card", |card| card["files"][0]["name"] = json!("C:model.ignis"), "not beside it");
    refused("card", |card| card["files"][0]["name"] = json!("/model.ignis"), "not beside it");
    refused("card", |card| card["files"][0]["name"] = json!(".."), "not beside it");
    refused("index", |index| index["parts"][1]["model"]["weights_id"] = json!("another"), "the ngram part belongs to another model");
    refused("index", |index| index["parts"][0]["sha256"] = json!("0".repeat(64)), "hash is not its parts'");
    refused("index", |index| drop(index["objects"].as_array_mut().unwrap().pop()), "the record part is incomplete");

    // A newer format than this ignis's.
    let mut newer = original.clone();
    newer[8] = 2;
    std::fs::write(&path, newer).unwrap();
    assert!(refusal(&path).contains("version 2"));

    std::fs::write(&path, &original).unwrap();
    let known = open(&path).content_hash();
    edit(&path, "index", |index| {
        index["later"] = json!(1);
        index["metadata"]["note"] = json!("anything");
        index["parts"][0]["later"] = json!(1);
        index["objects"][0]["later"] = json!(1);
    });
    edit(&path, "card", |card| card["later"] = json!(1));
    let reader = open(&path);
    assert_eq!((reader.content_hash(), &reader.model().unwrap().metadata()["note"]), (known, &json!("anything")));
}

#[test]
fn a_flipped_byte_is_found_by_the_check_and_by_a_join_never_by_a_start() {
    let model = Model::new("ignis-verify");
    let path = model.repacked("model.ignis", Layout::One);
    assert_eq!(verify(&path, &mut |_| {}).unwrap(), Vec::<String>::new());

    let head = open(&path).part("mtp").unwrap();
    let at = head.payload_at(&head.objects()[3]).unwrap().absolute_offset as usize;
    drop(head);
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[at] ^= 1;
    std::fs::write(&path, bytes).unwrap();

    open(&path);
    assert_eq!(verify(&path, &mut |_| {}).unwrap(), ["mtp"]);
    let error = rewrite(&path, &model.out.join("again.ignis"), Layout::Parts, &mut |_| {}).unwrap_err().to_string();
    assert!(error.contains("the mtp part is damaged"), "{error}");
    assert_eq!(files_in(&model.out), ["model.ignis"], "nothing is left of a join that failed");
}

#[test]
fn the_metadata_is_edited_in_place() {
    let model = Model::new("ignis-edit");
    let dir = pieces(&model);
    let names = files_in(&dir);
    let before = open(&dir.join(&names[0]));
    let (hash, objects, bytes) = (before.content_hash(), everything(&before), before.file_bytes());
    let placed: Vec<u64> = before.objects().iter().map(|o| before.payload_at(o).unwrap().absolute_offset).collect();
    drop(before);

    // From any piece: the card this model fits is now a smaller one.
    set_metadata(&dir.join(&names[1]), "smallest_card_gb", Some(json!(16))).unwrap();
    set_metadata(&dir.join(&names[0]), "note", Some(json!("edited"))).unwrap();
    let after = open(&dir.join(&names[0]));
    assert_eq!((after.model().unwrap().smallest_card_gb(), &after.model().unwrap().metadata()["note"]), (16, &json!("edited")));
    assert_eq!((after.content_hash(), everything(&after), after.file_bytes()), (hash, objects, bytes));
    assert_eq!(after.objects().iter().map(|o| after.payload_at(o).unwrap().absolute_offset).collect::<Vec<_>>(), placed);
    drop(after);

    let error = set_metadata(&dir.join(&names[0]), "smallest_card_gb", None).unwrap_err().to_string();
    assert!(error.contains("smallest_card_gb"), "{error}");
    let error = set_metadata(&dir.join(&names[0]), "long", Some(json!("x".repeat(2 << 20)))).unwrap_err().to_string();
    assert!(error.contains("no room"), "{error}");
    assert_eq!(open(&dir.join(&names[0])).model().unwrap().smallest_card_gb(), 16, "a refused edit changes nothing");
}

#[test]
fn each_part_says_its_version_its_date_and_the_model_it_belongs_to() {
    let model = Model::new("ignis-parts");
    let reader = open(&model.repacked("model.ignis", Layout::Parts));
    let described = reader.model().unwrap();
    let parts: Vec<_> = described.parts().iter().map(|part| (part.name.as_str(), part.version, part.date.as_str())).collect();
    let of = |name| (name, 1, "2026-12-04");
    assert_eq!(parts, ["text", "ngram", "mtp", "vision", "record"].map(of));
    assert!(described.parts().iter().all(|part| part.model == *described.name()));
    assert_eq!(described.name().model_id, reader.identity().model_id);

    // The hash the state of a conversation names the model by is of its own
    // parts: another version of its MTP head would leave it as it is.
    let without_head = model.repacked_with("no-head.ignis", Layout::One, &["vision"]);
    assert_eq!(open(&without_head).content_hash(), reader.content_hash());
}

#[test]
fn the_experts_calibration_traffic_is_in_the_file() {
    let model = Model::new("ignis-traffic");
    let sidecar = ignis_artifact::packer::sidecar_path(&model.main.path);
    let mut record: Value = serde_json::from_slice(&std::fs::read(&sidecar).unwrap()).unwrap();
    assert_eq!(expert_traffic(&open(&model.repacked("none.ignis", Layout::One))).unwrap(), None);

    record["expert_traffic"] = json!({"layers": [{"layer": 0, "counts": [5, 6, 7]}, {"layer": 1, "counts": [8, 9, 10]}]});
    std::fs::write(&sidecar, record.to_string()).unwrap();
    let reader = open(&model.repacked("some.ignis", Layout::Parts));
    assert_eq!(expert_traffic(&reader).unwrap(), Some(([2, 3], vec![5, 6, 7, 8, 9, 10])));

    record["expert_traffic"]["layers"][1]["counts"] = json!([8, 9]);
    std::fs::write(&sidecar, record.to_string()).unwrap();
    let error = model.try_repacked("bad.ignis", Layout::One, &["mtp"]).unwrap_err().to_string();
    assert!(error.contains("expert_traffic"), "{error}");
}

impl Model {
    /// The companion `part` added to the model whose file is `model`, in a
    /// file of its own beside it (GitHub #818).
    fn added(&self, model: &Path, part: &str) -> Result<PathBuf, ignis_artifact::ArtifactError> {
        let companion = if part == "mtp" { &self.mtp } else { &self.vision };
        let options = Add {
            model: model.to_path_buf(),
            main: self.main.path.clone(),
            part: part.into(),
            companion: companion.clone(),
            version: 1,
            date: "2026-12-06".into(),
        };
        add(&options, &mut |_| {})
    }
}

/// GitHub #818 (ADR 0109): a part loaded on its own comes later in a file of
/// its own, `<model>.<part>.ignis` beside the model's, so that whoever has the
/// model downloads that file alone. The model's file stays as it was, byte for
/// byte, and so does the hash its state is named by; the part reads as it
/// would from the model's own file, under the model's first name too.
#[test]
fn a_part_loaded_on_its_own_comes_later_in_a_file_of_its_own_beside_the_model() {
    let model = Model::new("ignis-added");
    let first = model.repacked_with("model.ignis", Layout::One, &["mtp"]);
    let (before, hash) = (std::fs::read(&first).unwrap(), open(&first).content_hash());
    assert!(open(&first).part("vision").is_err(), "the model's file has no vision encoder");

    let added = model.added(&first, "vision").unwrap();
    assert_eq!(added, model.out.join("model.vision.ignis"));
    assert!(std::fs::read(&first).unwrap() == before, "the model's file is as it was");
    let reader = open(&first);
    assert_eq!(reader.content_hash(), hash);
    let part = reader.part("vision").unwrap();
    assert_eq!(part.identity(), open(&model.vision).identity());
    assert_eq!(contents(&part), contents(&open(&model.vision)));
    drop((part, reader));

    // The check reads its bytes; given alone, it is no model.
    let mut said = Vec::new();
    assert_eq!(verify(&added, &mut |line| said.push(line.to_owned())).unwrap(), Vec::<String>::new());
    assert!(said.iter().any(|line| line.starts_with("vision: ") && line.ends_with("intact")), "{said:?}");
    let message = refusal(&added);
    assert!(message.contains("model.vision.ignis") && message.contains("not the model"), "{message}");

    // The model's file renamed is still found by it: it is looked for under the model's own name.
    let renamed = model.out.join("renamed.ignis");
    std::fs::rename(&first, &renamed).unwrap();
    assert_eq!(contents(&open(&renamed).part("vision").unwrap()), contents(&open(&model.vision)));
    std::fs::rename(&renamed, &first).unwrap();

    // What the model holds already, and what is there already, is not added.
    let error = model.added(&first, "mtp").unwrap_err().to_string();
    assert!(error.contains("holds its mtp part already"), "{error}");
    let error = model.added(&first, "vision").unwrap_err().to_string();
    assert!(error.contains("there already"), "{error}");
}

/// What is beside the model under an added part's name and is not that part
/// of this model is refused by the file's name, and nothing of the model's
/// changes: a file that is not there, another model's, a piece of a model in
/// its place. A companion pinned to another main container, or a main
/// container that is not the model's, is never added.
#[test]
fn an_added_part_that_is_missing_or_another_models_is_refused_by_name() {
    let model = Model::new("ignis-added-refused");
    let first = model.repacked_with("model.ignis", Layout::One, &["mtp"]);
    let added = model.added(&first, "vision").unwrap();
    let bytes = std::fs::read(&added).unwrap();
    let asked = || open(&first).part("vision").err().expect("it is refused").to_string();

    std::fs::remove_file(&added).unwrap();
    let message = asked();
    assert!(message.contains("no vision part") && message.contains("model.vision.ignis is not beside it"), "{message}");

    std::fs::write(&added, &bytes).unwrap();
    let another = json!("0".repeat(64));
    edit(&added, "card", |card| card["model"]["hash"] = another.clone());
    let message = asked();
    assert!(message.contains("model.vision.ignis") && message.contains("belongs to another model"), "{message}");
    edit(&added, "index", |index| index["parts"].as_array_mut().unwrap().iter_mut().for_each(|part| part["model"]["hash"] = another.clone()));
    let message = asked();
    assert!(message.contains("model.vision.ignis belongs to another model"), "{message}");
    assert_eq!(contents(&open(&first)), contents(&open(&model.main.path)), "the model loads as it did");

    // A model's own file under the name, as a split into parts writes it.
    std::fs::copy(&first, &added).unwrap();
    let message = asked();
    assert!(message.contains("model.vision.ignis is not a file of parts added to a model"), "{message}");
    std::fs::remove_file(&added).unwrap();

    // An added file requires its feature, so that an ignis that does not
    // know such files refuses it by the feature's name.
    std::fs::write(&added, &bytes).unwrap();
    edit(&added, "index", |index| assert_eq!(index["requires"], json!(["added-parts"])));
    std::fs::remove_file(&added).unwrap();

    let sidecar = ignis_artifact::packer::sidecar_path(&model.vision);
    let pinned = std::fs::read(&sidecar).unwrap();
    let mut record: Value = serde_json::from_slice(&pinned).unwrap();
    record["pair"]["main"]["content_hash"] = json!("00");
    std::fs::write(&sidecar, record.to_string()).unwrap();
    let error = model.added(&first, "vision").unwrap_err().to_string();
    assert!(error.contains("pair.main.content_hash"), "{error}");
    std::fs::write(&sidecar, &pinned).unwrap();
    assert!(!added.exists(), "nothing is written of a part refused");
}

/// The fixture model's main container under `identity`, with no companion: the
/// family's weights from another source. Its work tree owns the folder.
fn main_under(tag: &str, identity: ignis_artifact::ArtifactIdentity) -> (fixture::WorkTree, PathBuf) {
    let tree = fixture::WorkTree::new(tag).unwrap();
    tree.write_all().unwrap();
    let options = ignis_artifact::packer::PackOptions { identity, ..tree.pack_options() };
    ignis_artifact::packer::pack(&options, &mut |_| {}).unwrap();
    let path = tree.artifact_path();
    (tree, path)
}

/// GitHub #962: a main container of a published model's family and other
/// weights, an abliteration's, is repacked with that model's parts loaded on
/// their own: its MTP head and its vision encoder as they are, byte for byte,
/// with what their conversions recorded, pinned to the new model.
#[test]
fn a_model_of_other_weights_carries_the_parts_loaded_on_their_own_of_its_familys_file() {
    let model = Model::new("ignis-carry");
    let published = model.repacked("model.ignis", Layout::Parts);
    let family = open(&model.main.path).identity().clone();
    let other = ignis_artifact::ArtifactIdentity { weights_id: "other-weights".into(), ..family.clone() };
    let (tree, main) = main_under("ignis-carry-other", other.clone());
    let options = Repack { main: main.clone(), companions: Vec::new(), smallest_card_gb: 16, version: 2, date: "2026-12-13".into() };
    let file = repack_carrying(&options, &published, &model.out.join("other.ignis"), Layout::One, &mut |_| {}).unwrap();

    let (reader, theirs) = (open(&file), open(&published));
    assert_eq!(reader.identity(), &other);
    assert_eq!(contents(&reader), contents(&open(&main)), "its own parts are its main container's");
    let (described, before) = (reader.model().unwrap(), theirs.model().unwrap());
    assert_ne!(described.name().hash, before.name().hash);
    assert_eq!(described.parts().iter().map(|part| part.name.as_str()).collect::<Vec<_>>(), ["text", "ngram", "mtp", "vision", "record"]);
    assert_eq!(described.smallest_card_gb(), 16);
    for name in ["mtp", "vision"] {
        let part = |model: &ignis_artifact::ignis::Model| model.parts().iter().find(|part| part.name == name).unwrap().clone();
        let (new, old) = (part(described), part(before));
        // as it is: its bytes, its version and its date, not this repack's
        assert_eq!((&new.identity, &new.sha256, new.bytes, new.version, new.date.as_str()), (&old.identity, &old.sha256, old.bytes, 1, "2026-12-04"));
        assert_eq!(new.model, *described.name(), "pinned to the model that carries it");
        assert_eq!(contents(&reader.part(name).unwrap()), contents(&theirs.part(name).unwrap()));
        let record = format!("record/{name}.json");
        let (new, old) = (reader.part("record").unwrap(), theirs.part("record").unwrap());
        assert!(new.payload(&record).unwrap().data == old.payload(&record).unwrap().data, "{record}");
    }
    let own = |model: &ignis_artifact::ignis::Model, name: &str| model.parts().iter().find(|part| part.name == name).unwrap().clone();
    assert_eq!((own(described, "text").version, own(described, "text").date.as_str()), (2, "2026-12-13"));
    drop((reader, theirs));
    assert_eq!(verify(&file, &mut |_| {}).unwrap(), Vec::<String>::new());

    // The same weights, a part named twice, a file that is no .ignis and another model's are refused by name.
    let carry = |options: &Repack, carried: &Path, name: &str| {
        repack_carrying(options, carried, &model.out.join(name), Layout::One, &mut |_| {}).unwrap_err().to_string()
    };
    let same = Repack { main: model.main.path.clone(), ..options.clone() };
    let error = carry(&same, &published, "same.ignis");
    assert!(error.contains("model.ignis has the weights id") && error.contains("needs one of its own"), "{error}");
    tree.write_mtp(&main).unwrap();
    ignis_artifact::packer::pack(&tree.mtp_pack_options(main.clone()), &mut |_| {}).unwrap();
    let twice = Repack { companions: vec![("mtp".into(), tree.mtp_artifact_path())], ..options.clone() };
    let error = carry(&twice, &published, "twice.ignis");
    assert!(error.contains("the mtp part is named twice: a companion, and model.ignis's"), "{error}");
    let error = carry(&options, &model.main.path, "ninfer.ignis");
    assert!(error.contains("is not a .ignis file"), "{error}");
    let stranger = ignis_artifact::ArtifactIdentity { model_id: "another-model".into(), ..other };
    let (_tree, foreign) = main_under("ignis-carry-foreign", stranger);
    let error = carry(&Repack { main: foreign, ..options.clone() }, &published, "foreign.ignis");
    assert!(error.contains("model.ignis is another model") && error.contains("another-model"), "{error}");
    assert_eq!(files_in(&model.out).iter().filter(|name| !name.starts_with("model")).collect::<Vec<_>>(), ["other.ignis"]);
}

/// A later conversion of the fixture's MTP head: one byte of a tensor of it
/// changed and its identity another, pinned to the model's main container as
/// the first head is. Returns the companion.
fn newer_head(model: &Model, weights_id: &str) -> PathBuf {
    let tree = &model.main.tree;
    tree.write_mtp(&model.main.path).unwrap();
    let unit = tree.mtp_work_dir().join("mtp");
    let tensor = files_in(&unit).into_iter().find(|name| name.starts_with("mtp.") && name.ends_with(".bin")).unwrap();
    let mut bytes = std::fs::read(unit.join(&tensor)).unwrap();
    bytes[0] ^= 0x5a;
    std::fs::write(unit.join(&tensor), bytes).unwrap();
    tree.mark_mtp_done().unwrap();
    let mut options = tree.mtp_pack_options(model.main.path.clone());
    options.identity.weights_id = weights_id.into();
    options.artifact = model.out.join(format!("{weights_id}.ninfer"));
    ignis_artifact::packer::pack(&options, &mut |_| {}).unwrap();
    options.artifact
}

/// GitHub #972: a part loaded on its own of a `.ignis` model, its MTP head,
/// is written again from a later conversion: every other part as it is, byte
/// for byte, the model's name the same, the head and what its conversion
/// recorded the new companion's. A file that carries the family's head, an
/// abliteration's, takes it the same way.
#[test]
fn a_part_loaded_on_its_own_is_replaced_by_a_later_conversion_of_it() {
    let model = Model::new("ignis-replace");
    let published = model.repacked("model.ignis", Layout::Parts);
    let newer = newer_head(&model, "mtp-newer");
    let options = Replace {
        model: published.clone(),
        main: model.main.path.clone(),
        part: "mtp".into(),
        companion: newer.clone(),
        version: None,
        date: "2026-12-14".into(),
    };
    let file = replace(&options, &model.out.join("newer.ignis"), Layout::One, &mut |_| {}).unwrap();

    let (reader, before) = (open(&file), open(&published));
    let (described, old) = (reader.model().unwrap(), before.model().unwrap());
    assert_eq!(described.name(), old.name(), "the model's own parts, and so its name, are the same");
    assert_eq!(described.metadata(), old.metadata());
    let names = |model: &ignis_artifact::ignis::Model| model.parts().iter().map(|part| part.name.clone()).collect::<Vec<_>>();
    assert_eq!(names(described), names(old));
    let part = |model: &ignis_artifact::ignis::Model, name: &str| model.parts().iter().find(|part| part.name == name).unwrap().clone();
    for name in ["text", "ngram", "vision"] {
        let (new, was) = (part(described, name), part(old, name));
        assert_eq!((&new.identity, &new.sha256, new.bytes, new.version, &new.date), (&was.identity, &was.sha256, was.bytes, was.version, &was.date), "{name}");
    }
    assert_eq!(contents(&reader), contents(&before), "the model's own parts are the same objects");
    assert_eq!(contents(&reader.part("vision").unwrap()), contents(&before.part("vision").unwrap()));
    let head = part(described, "mtp");
    assert_eq!((head.identity.as_ref(), head.version, head.date.as_str()), (Some(open(&newer).identity()), 2, "2026-12-14"));
    assert_ne!(head.sha256, part(old, "mtp").sha256);
    assert_eq!(contents(&reader.part("mtp").unwrap()), contents(&open(&newer)), "the head is the new companion's");
    let (record, was) = (reader.part("record").unwrap(), before.part("record").unwrap());
    let sidecar = std::fs::read(newer.with_file_name("mtp-newer.ninfer.conversion.json")).unwrap();
    assert!(record.payload("record/mtp.json").unwrap().data == &sidecar[..], "the head's record is the new conversion's");
    for kept in ["record/model.json", "record/vision.json"] {
        assert!(record.payload(kept).unwrap().data == was.payload(kept).unwrap().data, "{kept}");
    }
    drop((record, was, reader, before));
    assert_eq!(verify(&file, &mut |_| {}).unwrap(), Vec::<String>::new());

    // An abliteration's file, which carries the published model's head, takes the new one too.
    let other = ignis_artifact::ArtifactIdentity { weights_id: "other-weights".into(), ..open(&model.main.path).identity().clone() };
    let (_tree, other_main) = main_under("ignis-replace-other", other);
    let carrying = Repack { main: other_main, companions: Vec::new(), smallest_card_gb: 16, version: 1, date: "2026-12-13".into() };
    let carried = repack_carrying(&carrying, &published, &model.out.join("other.ignis"), Layout::One, &mut |_| {}).unwrap();
    let replaced = replace(&Replace { model: carried.clone(), ..options.clone() }, &model.out.join("other-newer.ignis"), Layout::One, &mut |_| {}).unwrap();
    let (new, was) = (open(&replaced), open(&carried));
    assert_eq!(new.model().unwrap().name(), was.model().unwrap().name());
    assert_eq!(contents(&new.part("mtp").unwrap()), contents(&open(&newer)));
    assert_eq!(contents(&new), contents(&was));
    drop((new, was));

    // A part the model does not hold, its own part, the head it holds already, another model's
    // companion and a companion pinned to another main container are refused by name.
    let refused = |options: &Replace, name: &str| replace(options, &model.out.join(name), Layout::One, &mut |_| {}).unwrap_err().to_string();
    let error = refused(&Replace { part: "dflash2".into(), ..options.clone() }, "none.ignis");
    assert!(error.contains("model.ignis holds no dflash2 part loaded on its own"), "{error}");
    let error = refused(&Replace { part: "text".into(), ..options.clone() }, "own.ignis");
    assert!(error.contains("model.ignis holds no text part loaded on its own"), "{error}");
    let error = refused(&Replace { model: file.clone(), ..options.clone() }, "again.ignis");
    assert!(error.contains("newer.ignis holds that mtp already") && error.contains("mtp-newer"), "{error}");
    let error = refused(&Replace { part: "vision".into(), ..options.clone() }, "vision.ignis");
    assert!(error.contains("is no vision part"), "{error}");
    let error = refused(&Replace { main: carrying.main.clone(), ..options.clone() }, "unpinned.ignis");
    assert!(error.contains("pinned to another main container"), "{error}");
    let stranger = ignis_artifact::ArtifactIdentity { model_id: "another-model".into(), weights_id: "x".into() };
    let (_tree, foreign) = main_under("ignis-replace-foreign", stranger);
    let error = refused(&Replace { main: foreign, ..options.clone() }, "foreign.ignis");
    assert!(error.contains("another-model") && error.contains("not the family of model.ignis"), "{error}");
    let left: Vec<String> = files_in(&model.out).into_iter().filter(|name| name.ends_with(".ignis")).collect();
    assert_eq!(left, ["model.ignis", "model.mtp.ignis", "model.ngram.ignis", "model.vision.ignis", "newer.ignis", "other-newer.ignis", "other.ignis"]);
}

#[test]
fn the_command_repacks_splits_joins_adds_and_checks_a_model() {
    let model = Model::new("ignis-command");
    let run = |args: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_ignis-artifact-file")).args(args).current_dir(&model.out).output().unwrap();
        (output.status.code().unwrap(), String::from_utf8(output.stdout).unwrap() + &String::from_utf8(output.stderr).unwrap())
    };
    let of = |part: &str, path: &Path| format!("{part}={}", path.display());
    let main = model.main.path.to_str().unwrap();
    let (mtp, vision) = (of("mtp", &model.mtp), of("vision", &model.vision));
    let repack = ["repack", "--main", main, "--part", &mtp, "--part", &vision, "--smallest-card", "32", "--date", "2026-12-04"];
    let (code, said) = run(&[&repack[..], &["--out", "model.ignis"]].concat());
    assert_eq!(code, 0, "{said}");
    assert_eq!(run(&["split", "model.ignis", "--out", "cut.ignis", "--piece-mib", "4"]).0, 0);
    assert!(files_in(&model.out).iter().any(|name| name.starts_with("cut-00002-of-")));
    assert_eq!(run(&["join", "cut-00001-of-00002.ignis", "--out", "joined.ignis"]), (0, "finished joined.ignis\n".into()));
    assert_eq!(run(&["check", "joined.ignis"]).0, 0);
    assert_eq!(run(&["set", "joined.ignis", "smallest_card_gb", "16"]).0, 0);
    assert_eq!(open(&model.out.join("joined.ignis")).model().unwrap().smallest_card_gb(), 16);

    let inspect = Command::new(env!("CARGO_BIN_EXE_ignis-artifact-inspect")).arg(model.out.join("joined.ignis")).output().unwrap();
    let said = String::from_utf8(inspect.stdout).unwrap();
    assert!(said.contains("smallest card: 16 GB") && said.contains("part mtp: version 1 of 2026-12-04"), "{said}");

    // A model's file without its vision encoder gets it beside it.
    let head = ["repack", "--main", main, "--part", &mtp, "--smallest-card", "32", "--date", "2026-12-04", "--out", "head.ignis"];
    assert_eq!(run(&head).0, 0);
    let (code, said) = run(&["add", "head.ignis", "--part", &vision, "--main", main, "--date", "2026-12-06"]);
    assert!(code == 0 && said.contains("finished") && said.contains("head.vision.ignis"), "{said}");
    let (code, said) = run(&["check", "head.vision.ignis"]);
    assert!(code == 0 && said.contains("vision: ") && said.contains("intact"), "{said}");
    assert_eq!(run(&["add", "head.ignis", "--part", &vision, "--date", "2026-12-06"]).0, 2, "no --main");

    // A main container of other weights takes the model's parts loaded on their own (GitHub #962).
    let other = ignis_artifact::ArtifactIdentity { weights_id: "other-weights".into(), ..open(&model.main.path).identity().clone() };
    let (_tree, other) = main_under("ignis-command-other", other);
    let carried = ["repack", "--main", other.to_str().unwrap(), "--parts-of", "model.ignis", "--smallest-card", "16", "--date", "2026-12-13"];
    let (code, said) = run(&[&carried[..], &["--out", "other.ignis"]].concat());
    assert!(code == 0 && said.contains("finished other.ignis"), "{said}");
    let (code, said) = run(&["check", "other.ignis"]);
    assert!(code == 0 && said.contains("mtp: ") && said.contains("vision: "), "{said}");
    assert_eq!(run(&["repack", "--main", other.to_str().unwrap(), "--parts-of"]).0, 2, "no file");

    // A later head replaces the one the model's file holds (GitHub #972).
    let newer = of("mtp", &newer_head(&model, "mtp-newer"));
    let replaced = ["replace", "model.ignis", "--part", &newer, "--main", main, "--date", "2026-12-14", "--out", "newer.ignis"];
    let (code, said) = run(&replaced);
    assert!(code == 0 && said.contains("finished newer.ignis"), "{said}");
    let (code, said) = run(&["check", "newer.ignis"]);
    assert!(code == 0 && said.contains("mtp: ") && said.contains("intact"), "{said}");
    assert_eq!(run(&["replace", "model.ignis", "--part", &newer, "--date", "2026-12-14", "--out", "x.ignis"]).0, 2, "no --main");

    assert_eq!(run(&["split", "model.ignis", "--out", "cut2.ignis"]).0, 2, "no layout");
    let (code, said) = run(&[&repack[..], &["--out", "model.ignis"]].concat());
    assert!(code == 1 && said.contains("there already"), "{said}");
}

/// GitHub #963: two models compared object by object. The model without its
/// vision part, one byte of its MTP head changed: the head's object is told
/// as other bytes, the vision objects and their record as one side's alone,
/// grouped by name with their numbers as N; the parts' hashes are compared; it
/// exits 0.
#[test]
fn the_command_compares_two_models_object_by_object() {
    let model = Model::new("ignis-compare");
    let (a, b) = (model.repacked("a.ignis", Layout::One), model.repacked_with("b.ignis", Layout::One, &["mtp"]));
    let head = open(&b).part("mtp").unwrap();
    let flipped = head.objects()[3].clone();
    let at = head.payload_at(&flipped).unwrap().absolute_offset as usize;
    drop(head);
    let mut bytes = std::fs::read(&b).unwrap();
    bytes[at] ^= 1;
    std::fs::write(&b, bytes).unwrap();

    let output = Command::new(env!("CARGO_BIN_EXE_ignis-artifact-file")).arg("compare").arg(&a).arg(&b).output().unwrap();
    let said = String::from_utf8(output.stdout).unwrap();
    assert_eq!(output.status.code(), Some(0), "{said}{}", String::from_utf8_lossy(&output.stderr));
    let vision = open(&a).part("vision").unwrap();
    let total = |reader: &Reader| reader.objects().len() + ["ngram", "mtp", "record"].iter().filter_map(|p| reader.part(p).ok()).map(|p| p.objects().len()).sum::<usize>();
    let (in_a, in_b) = (total(&open(&a)) + vision.objects().len(), total(&open(&b)));
    let groups: Vec<&str> = said.lines().filter(|line| line.starts_with("  ")).collect();
    let (mut pattern, mut digits) = (String::new(), false);
    for c in flipped.name().chars() {
        if !c.is_ascii_digit() {
            pattern.push(c);
        } else if !digits {
            pattern.push('N');
        }
        digits = c.is_ascii_digit();
    }
    assert!(groups.iter().any(|g| g.starts_with(&format!("  1 other bytes: {pattern}"))), "{pattern}\n{said}");
    let alone: usize = groups.iter().filter(|g| g.contains("only in a: ")).map(|g| g.trim().split(' ').next().unwrap().parse::<usize>().unwrap()).sum();
    assert_eq!(alone, vision.objects().len() + 1, "the vision part's objects and its record: {said}");
    assert!(groups.contains(&"  1 only in a: record/vision.json") && groups.contains(&"  27 only in a: vision/layers/N/attention/qkv [0-26]"), "{said}");
    assert!(!said.contains("only in b"), "{said}");
    assert!(said.contains(&format!("objects: {in_a} in a, {in_b} in b; {} the same", in_b - 1)), "{said}");
    // The parts are compared by the hashes their indexes record: the byte
    // changed after the write leaves the head's as it was.
    assert!(said.contains("part vision: on one side only") && said.contains("part mtp: the same recorded hash"), "{said}");

    let output = Command::new(env!("CARGO_BIN_EXE_ignis-artifact-file")).args(["compare", "x.ignis"]).output().unwrap();
    assert_eq!(output.status.code(), Some(2));
}
